"""Hyperball optimization: MuonH, NorMuonH and AdamH.

Implements the Hyperball wrapper from Wen, Dang, Lyu, Ma & Liang, "Fantastic
Pretraining Optimizers and Where to Find Them II: Hyperball Optimization" (2026),
https://arxiv.org/abs/2606.16899. Each weight matrix is held on the Frobenius sphere
of its initial radius ``R = ||W_0||_F``: the base update is normalized to unit norm,
applied with step ``lr * R``, and the result projected back to radius ``R``
(Algorithm 1 in the paper). The paper applies it to attention/MLP weight matrices
only; embeddings, norm gains and scalars stay on plain Adam.
"""

from typing import Any, ClassVar, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from muonium.kernels.adamh import adam_moments
from muonium.orthogonalize import NsCoefficients, OrthogonalizationStrategy

from .base import (
    AdjustLrFn,
    BufferSpec,
    MuonAlgorithm,
    _foreach_lerp_,
    _local_dtensor_momentum_step,
    _shared_local_split_range,
    _wrap_local_split,
    orthogonalize_batch,
    orthogonalize_single,
    register_muon_algorithm,
)
from .normuon import NorMuon, _normuon_normalize


def _matrix_sum(x: Tensor) -> Tensor:
    # Per-dim sums rather than sum(dim=(-2, -1)): the fused 2-dim reduction hits an
    # Inductor CPU codegen KeyError on 3D inputs when the result is written back
    # into the reduced param in place.
    return x.sum(dim=-1, keepdim=True).sum(dim=-2, keepdim=True)


def _hyperball_step(
    p: Tensor,
    u: Tensor,
    lr: Tensor,
    split_sizes: tuple[int, ...] | None = None,
    *,
    stats: tuple[Tensor, ...] | None = None,
) -> Tensor:
    """Step ``p`` by ``lr * R`` along unit-Frobenius ``u``, then project back to radius R.

    The Hyperball step from Algorithm 1 of https://arxiv.org/abs/2606.16899.

    Both inputs are shaped like the (possibly flattened) grad, so norms are per
    trailing matrix. With ``split_sizes``, each row block is projected onto its
    own Frobenius sphere, matching separate per-block parameters. Returns the
    new parameter out-of-place.
    """
    if split_sizes is not None:
        if (owned := _shared_local_split_range((p, u), split_sizes)) is not None:
            p_dt, u_dt = cast(DTensor, p), cast(DTensor, u)
            local_p, local_u = p_dt.to_local(), u_dt.to_local()
            local_sizes = split_sizes[owned]
            if not local_sizes:
                return _wrap_local_split(local_p, p_dt)
            local_out = torch.cat(
                [
                    _hyperball_step(p_block, u_block, lr)
                    for p_block, u_block in zip(
                        local_p.split(list(local_sizes), dim=-2),
                        local_u.split(list(local_sizes), dim=-2),
                        strict=True,
                    )
                ],
                dim=-2,
            )
            return _wrap_local_split(local_out, p_dt)
        return torch.cat(
            [
                _hyperball_step(p_block, u_block, lr)
                for p_block, u_block in zip(
                    p.split(list(split_sizes), dim=-2),
                    u.split(list(split_sizes), dim=-2),
                    strict=True,
                )
            ],
            dim=-2,
        )
    # ponytail: R is re-read from the current weights instead of stored at init;
    # the projection keeps ||W|| == R, so this only drifts by rounding (bf16 params).
    u = u.to(p.dtype)
    radius_sq = _matrix_sum(p * p) if stats is None else stats[0]
    radius = radius_sq.sqrt()
    u_sq = _matrix_sum(u * u) if stats is None else stats[1]
    u_norm = u_sq.sqrt()
    # Zero updates must leave p untouched rather than shrinking by 1/sqrt(1 + lr^2).
    inv_u_norm = torch.where(u_norm > 1e-8, 1.0 / u_norm.clamp(min=1e-8), 0.0)
    u_hat_norm_sq = (u_norm * inv_u_norm).square()
    # ||p - lr R u_hat||^2 expanded without materializing normalized u_hat.
    dot = (_matrix_sum(p * u) if stats is None else stats[2]) * inv_u_norm
    w_norm = (
        (radius_sq * (1.0 + lr * lr * u_hat_norm_sq) - 2.0 * lr * radius * dot)
        .clamp(min=1e-16)
        .sqrt()
    )
    p_scale = radius / w_norm
    u_scale = p_scale * lr * radius * inv_u_norm
    return p * p_scale - u * u_scale


@register_muon_algorithm
class MuonHyperball(MuonAlgorithm):
    """MuonH: Muon wrapped in Hyperball (https://arxiv.org/abs/2606.16899).

    Each weight matrix stays on its initial-norm sphere.

    The orthogonalized update is normalized to unit Frobenius norm, applied with
    step ``lr * ||W||_F``, and the result rescaled back to ``||W||_F``. ``lr`` is
    therefore an angular step size; ``lr_ratio`` cancels in the normalization, and
    ``wd`` / ``use_cautious_wd`` are ignored (the projection replaces weight decay).
    Zero-initialized weights have radius 0 and never move: route them elsewhere.
    """

    name = "muonh"
    supports_pipelined_ortho = True

    def direction(
        self,
        u: Tensor,
        state: dict[str, Tensor],
        split_sizes: tuple[int, ...] | None,
        **opts: Any,
    ) -> Tensor:
        """Hook between orthogonalization and the Hyperball step; identity for MuonH."""
        return u

    def update(
        self,
        param: Tensor,
        grad: Tensor,
        state: dict[str, Tensor],
        lr_ratio: Tensor,
        *,
        lr: Tensor,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        momentum: float | Tensor,
        nesterov: bool,
        maximize: bool,
        ns_steps: int,
        orthogonalization_strategy: OrthogonalizationStrategy,
        split_sizes: tuple[int, ...] | None,
        ns_coefficients: NsCoefficients | None = None,
        **opts: Any,
    ) -> None:
        momentum_buffer = state["momentum_buffer"]
        if maximize:
            grad = -grad

        grad_fp32 = grad.to(torch.float32)
        # Out-of-place until state copy-back (see MuonBaseline.update).
        momentum_buffer_fp32 = torch.lerp(
            momentum_buffer.to(torch.float32), grad_fp32, 1.0 - momentum
        )
        momentum_buffer.copy_(momentum_buffer_fp32)

        if nesterov:
            grad_fp32 = torch.lerp(grad_fp32, momentum_buffer_fp32, momentum)
        else:
            grad_fp32 = momentum_buffer_fp32

        u = orthogonalize_single(
            grad_fp32,
            ns_steps=ns_steps,
            strategy=orthogonalization_strategy,
            split_sizes=split_sizes,
            apply_lr_scales=False,
            ns_coefficients=ns_coefficients,
        )
        u = self.direction(u, state, split_sizes, **opts)
        p = param.to(torch.float32).view_as(grad)
        param.copy_(_hyperball_step(p, u, lr, split_sizes=split_sizes).view_as(param))

    def prepare_ortho(
        self,
        params: list[Tensor],
        grads: list[Tensor],
        state: dict[str, list[Tensor]],
        lr_ratios: list[Tensor],
        *,
        lr: Tensor,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        momentum: float | Tensor,
        nesterov: bool,
        maximize: bool,
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> tuple[list[Tensor], None]:
        g = _local_dtensor_momentum_step(
            state["momentum_buffer"],
            grads,
            momentum=momentum,
            nesterov=nesterov,
            maximize=maximize,
        )
        return g, None

    def apply_ortho(
        self,
        params: list[Tensor],
        ortho_outputs: list[Tensor],
        state: dict[str, list[Tensor]],
        ctx: None,
        *,
        lr: Tensor,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        adjust_lr_fn: AdjustLrFn = "original",
        apply_wd: bool | None = None,
        split_sizes: tuple[int, ...] | None = None,
        **opts: Any,
    ) -> None:
        for i, (p, u_) in enumerate(zip(params, ortho_outputs, strict=True)):
            u_ = self.direction(
                u_, {key: buffers[i] for key, buffers in state.items()}, split_sizes, **opts
            )
            p.copy_(
                _hyperball_step(
                    p.to(torch.float32).view_as(u_), u_, lr, split_sizes=split_sizes
                ).view_as(p)
            )

    def foreach_update(
        self,
        params: list[Tensor],
        grads: list[Tensor],
        state: dict[str, list[Tensor]],
        lr_ratios: list[Tensor],
        *,
        lr: Tensor,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        momentum: float | Tensor,
        nesterov: bool,
        maximize: bool,
        ns_steps: int,
        orthogonalization_strategy: OrthogonalizationStrategy,
        split_sizes: tuple[int, ...] | None,
        ns_coefficients: NsCoefficients | None = None,
        **opts: Any,
    ) -> None:
        """Batched MuonH update. Assumes all tensors are same shape and device."""
        g, ctx = self.prepare_ortho(
            params,
            grads,
            state,
            lr_ratios,
            lr=lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            momentum=momentum,
            nesterov=nesterov,
            maximize=maximize,
            **opts,
        )
        u = orthogonalize_batch(
            g,
            ns_steps=ns_steps,
            strategy=orthogonalization_strategy,
            split_sizes=split_sizes,
            apply_lr_scales=False,
            ns_coefficients=ns_coefficients,
        )
        self.apply_ortho(
            params,
            u,
            state,
            ctx,
            lr=lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            split_sizes=split_sizes,
            **opts,
        )


@register_muon_algorithm
class NorMuonHyperball(MuonHyperball):
    """NorMuonH: NorMuon wrapped in Hyperball.

    The NorMuon direction (https://arxiv.org/abs/2510.05491: orthogonalize, then
    normalize each row by a per-neuron second-moment EMA) followed by the Hyperball
    step (https://arxiv.org/abs/2606.16899). NorMuon's Frobenius-norm rescale is
    cancelled by Hyperball's unit normalization, so only the row reweighting
    survives. Same caveats as :class:`MuonHyperball`.
    """

    name = "normuonh"
    options = NorMuon.options
    state_spec = NorMuon.state_spec

    def direction(
        self,
        u: Tensor,
        state: dict[str, Tensor],
        split_sizes: tuple[int, ...] | None,
        muon_beta2: float | Tensor = 0.95,
        **opts: Any,
    ) -> Tensor:
        variance_neuron = state["variance_neuron"]
        u, v_new = _normuon_normalize(
            u,
            variance_neuron.to(torch.float32),
            muon_beta2,
            split_sizes,
            preserve_norm=False,
        )
        variance_neuron.copy_(v_new)
        return u


@register_muon_algorithm
class AdamHyperball(MuonAlgorithm):
    """AdamH: Adam wrapped in Hyperball (https://arxiv.org/abs/2606.16899).

    Applies the Hyperball projection to the Adam direction ``m / (sqrt(v) + eps)``.
    Same caveats as :class:`MuonHyperball`; ``momentum`` is Adam's beta1.
    Bias correction is skipped: it rescales the direction by a scalar, which the
    unit-norm normalization cancels, leaving only an ``eps * sqrt(1 - beta2^t)``
    shift in the effective epsilon. The default per-tensor foreach loop is kept since
    there is no orthogonalization to batch.
    """

    name = "adamh"
    options: ClassVar[dict[str, Any]] = {"beta2": 0.95, "eps": 1e-8}
    state_spec: ClassVar[dict[str, BufferSpec]] = {
        "exp_avg": BufferSpec(like="grad", signed=True),
        "exp_avg_sq": BufferSpec(like="grad", signed=False, dtype=torch.float32),
    }

    def update(
        self,
        param: Tensor,
        grad: Tensor,
        state: dict[str, Tensor],
        lr_ratio: Tensor,
        *,
        lr: Tensor,
        momentum: float | Tensor,
        maximize: bool,
        split_sizes: tuple[int, ...] | None = None,
        beta2: float | Tensor = 0.95,
        eps: float | Tensor = 1e-8,
        **opts: Any,
    ) -> None:
        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]
        if maximize:
            grad = -grad

        grad_fp32 = grad.to(torch.float32)
        # Out-of-place until state copy-back (see MuonBaseline.update).
        m = torch.lerp(exp_avg.to(torch.float32), grad_fp32, 1.0 - momentum)
        v = torch.lerp(exp_avg_sq.to(torch.float32), grad_fp32 * grad_fp32, 1.0 - beta2)
        exp_avg.copy_(m)
        exp_avg_sq.copy_(v)

        p = param.to(torch.float32).view_as(grad)
        param.copy_(
            _hyperball_step(p, m / (v.sqrt() + eps), lr, split_sizes=split_sizes).view_as(param)
        )

    def foreach_update(
        self,
        params: list[Tensor],
        grads: list[Tensor],
        state: dict[str, list[Tensor]],
        lr_ratios: list[Tensor],
        *,
        lr: Tensor,
        momentum: float | Tensor,
        maximize: bool,
        split_sizes: tuple[int, ...] | None = None,
        beta2: float | Tensor = 0.95,
        eps: float | Tensor = 1e-8,
        **opts: Any,
    ) -> None:
        """Batched AdamH update. Assumes all tensors are same shape and device."""
        # The fused moment/reduction pass amortizes its launches on large matrices.
        if (
            split_sizes is None
            and grads[0].ndim >= 2
            and grads[0].numel() >= 2**20
            and grads[0].is_cuda
            and all(
                t.is_cuda
                and type(t) in (Tensor, torch.nn.Parameter)
                and t.dtype in (torch.float32, torch.bfloat16, torch.float16)
                and t.is_contiguous()
                for tensors in (params, grads, state["exp_avg"], state["exp_avg_sq"])
                for t in tensors
            )
        ):
            for p, g, m, v in zip(
                params, grads, state["exp_avg"], state["exp_avg_sq"], strict=True
            ):
                u, stats = adam_moments(p, g, m, v, momentum, beta2, eps, maximize)
                p.copy_(
                    _hyperball_step(
                        p.to(torch.float32).view_as(g), u, lr, stats=stats
                    ).view_as(p)
                )
            return

        g = [g_.to(torch.float32) for g_ in grads]
        if maximize:
            g = list(torch._foreach_neg(g))

        m = state["exp_avg"]
        v = state["exp_avg_sq"]
        if m[0].dtype is torch.float32:
            _foreach_lerp_(m, g, 1.0 - momentum)
            m_fp32 = m
        else:
            # Per-tensor lerp + copy_ avoids an Inductor _foreach_copy_ miscompile.
            m_fp32 = []
            for m_, g_ in zip(m, g, strict=True):
                m_new = torch.lerp(m_.to(torch.float32), g_, 1.0 - momentum)
                m_.copy_(m_new)
                m_fp32.append(m_new)

        g_sq = torch._foreach_mul(g, g)
        if v[0].dtype is torch.float32:
            _foreach_lerp_(v, g_sq, 1.0 - beta2)
            v_fp32 = v
        else:
            v_fp32 = []
            for v_, g_sq_ in zip(v, g_sq, strict=True):
                v_new = torch.lerp(v_.to(torch.float32), g_sq_, 1.0 - beta2)
                v_.copy_(v_new)
                v_fp32.append(v_new)

        denom = list(torch._foreach_sqrt(v_fp32))
        torch._foreach_add_(denom, eps)
        u = torch._foreach_div(m_fp32, denom)

        for p, g_, u_ in zip(params, g, u, strict=True):
            p.copy_(
                _hyperball_step(
                    p.to(torch.float32).view_as(g_), u_, lr, split_sizes=split_sizes
                ).view_as(p)
            )
