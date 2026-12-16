# NorMuon: Muon with neuron-wise update normalization (arxiv.org/abs/2510.05491).
from typing import Any, ClassVar, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from muonium.orthogonalize import NsCoefficients, OrthogonalizationStrategy

from .base import (
    AdjustLrFn,
    BufferSpec,
    MuonAlgorithm,
    _apply_foreach_scaled_update,
    _local_dtensor_momentum_step,
    _shared_local_split_range,
    _wrap_local_split,
    orthogonalize_batch,
    orthogonalize_single,
    register_muon_algorithm,
    split_lr_scales,
)


def _apply_split_scales(
    u: Tensor,
    split_sizes: tuple[int, ...],
    adjust_lr_fn: AdjustLrFn = "original",
) -> Tensor:
    scales = split_lr_scales(u.shape, split_sizes, adjust_lr_fn)
    if (owned := _shared_local_split_range((u,), split_sizes)) is not None:
        u_dt = cast(DTensor, u)
        local_u = u_dt.to_local()
        local_sizes = split_sizes[owned]
        if not local_sizes:
            return _wrap_local_split(local_u, u_dt)
        scaled = torch.cat(
            [
                block * scale
                for block, scale in zip(
                    local_u.split(list(local_sizes), dim=-2), scales[owned], strict=True
                )
            ],
            dim=-2,
        )
        return _wrap_local_split(scaled, u_dt)
    return torch.cat(
        [
            block * scale
            for block, scale in zip(u.split(list(split_sizes), dim=-2), scales, strict=True)
        ],
        dim=-2,
    )


def _normuon_normalize(
    u: Tensor,
    v: Tensor,
    muon_beta2: float | Tensor,
    split_sizes: tuple[int, ...] | None = None,
    *,
    preserve_norm: bool = True,
) -> tuple[Tensor, Tensor]:
    """Neuron-wise normalization of an orthogonalized update.

    Maintains a per-row (neuron) second-moment EMA ``v``, divides the update by
    its square root, and optionally rescales to preserve the update's Frobenius
    norm. Returns ``(normalized_u, new_v)`` out-of-place; the caller copies
    ``new_v`` back into optimizer state. With ``split_sizes``, each row block is
    normalized independently, matching the update separate per-block parameters
    would get.
    """
    if split_sizes is not None:
        if (owned := _shared_local_split_range((u, v), split_sizes)) is not None:
            u_dt, v_dt = cast(DTensor, u), cast(DTensor, v)
            local_u, local_v = u_dt.to_local(), v_dt.to_local()
            local_sizes = split_sizes[owned]
            if not local_sizes:
                return (
                    _wrap_local_split(local_u.to(local_v.dtype), u_dt),
                    _wrap_local_split(local_v, v_dt),
                )
            local_results = [
                _normuon_normalize(
                    u_block, v_block, muon_beta2, preserve_norm=preserve_norm
                )
                for u_block, v_block in zip(
                    local_u.split(list(local_sizes), dim=-2),
                    local_v.split(list(local_sizes), dim=-2),
                    strict=True,
                )
            ]
            return (
                _wrap_local_split(torch.cat([r[0] for r in local_results], dim=-2), u_dt),
                _wrap_local_split(torch.cat([r[1] for r in local_results], dim=-2), v_dt),
            )
        results = [
            _normuon_normalize(u_block, v_block, muon_beta2, preserve_norm=preserve_norm)
            for u_block, v_block in zip(
                u.split(list(split_sizes), dim=-2),
                v.split(list(split_sizes), dim=-2),
                strict=True,
            )
        ]
        return (
            torch.cat([r[0] for r in results], dim=-2),
            torch.cat([r[1] for r in results], dim=-2),
        )

    u = u.to(v.dtype)

    # Neuron-wise second moment: mean of squares along the input dimension.
    neuron_norms = (u * u).mean(dim=-1, keepdim=True)
    v_new = torch.lerp(v, neuron_norms, 1.0 - muon_beta2)
    inv_std = 1.0 / (v_new.sqrt() + 1e-8)

    if not preserve_norm:
        return u * inv_std, v_new

    # Algebraically fuse the Frobenius-norm rescaling over the tiny (..., M, 1)
    # neuron_norms vector instead of scanning the full matrix twice more.
    cols = u.size(-1)
    norm_u = (neuron_norms.sum(dim=-2, keepdim=True) * cols).sqrt()
    norm_u_new = (
        ((neuron_norms * inv_std * inv_std).sum(dim=-2, keepdim=True) * cols)
        .clamp(min=1e-16)
        .sqrt()
    )
    return u * (inv_std * (norm_u / norm_u_new)), v_new


@register_muon_algorithm
class NorMuon(MuonAlgorithm):
    """Muon plus a neuron-wise second-moment normalization of the update.

    Identical to baseline Muon except the orthogonalized update is normalized
    row-wise by an EMA of per-neuron squared magnitudes (decay ``muon_beta2``)
    and rescaled to keep its Frobenius norm.
    """

    name = "normuon"
    supports_pipelined_ortho = True
    options: ClassVar[dict[str, Any]] = {"muon_beta2": 0.95}
    state_spec: ClassVar[dict[str, BufferSpec]] = {
        "momentum_buffer": BufferSpec(like="grad", signed=True),
        "variance_neuron": BufferSpec(like="grad_rows", signed=False, dtype=torch.float32),
    }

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
        adjust_lr_fn: AdjustLrFn = "original",
        ns_coefficients: NsCoefficients | None = None,
        muon_beta2: float | Tensor = 0.95,
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> None:
        momentum_buffer = state["momentum_buffer"]
        variance_neuron = state["variance_neuron"]
        if maximize:
            grad = -grad

        param_fp32 = param.to(torch.float32)
        grad_fp32 = grad.to(torch.float32)
        momentum_buffer_fp32 = momentum_buffer.to(torch.float32)

        # Out-of-place until state copy-back (see MuonBaseline.update).
        momentum_buffer_fp32 = torch.lerp(momentum_buffer_fp32, grad_fp32, 1.0 - momentum)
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

        # Neuron-wise normalization on the unscaled grad-shaped update, so rows
        # align with the variance buffer under flatten and split_sizes.
        u, v_new = _normuon_normalize(
            u, variance_neuron.to(torch.float32), muon_beta2, split_sizes
        )
        variance_neuron.copy_(v_new)
        if split_sizes is not None:
            u = _apply_split_scales(u, split_sizes, adjust_lr_fn)

        u = u.view_as(param_fp32)

        adjusted_lr = lr_ratio * lr
        update = adjusted_lr * u
        use_wd = (
            apply_wd
            if apply_wd is not None
            else (True if isinstance(weight_decay, Tensor) else weight_decay != 0)
        )
        if use_wd:
            if cautious_wd:
                update = update + (lr * weight_decay) * param_fp32 * (u * param_fp32 > 0)
            else:
                update = update + (lr * weight_decay) * param_fp32

        param.copy_(param_fp32 - update)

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
    ) -> tuple[list[Tensor], list[Tensor]]:
        buf = state["momentum_buffer"]
        g = _local_dtensor_momentum_step(
            buf, grads, momentum=momentum, nesterov=nesterov, maximize=maximize
        )
        adjusted_lr = list(torch._foreach_mul(lr_ratios, lr))
        return g, adjusted_lr

    def apply_ortho(
        self,
        params: list[Tensor],
        ortho_outputs: list[Tensor],
        state: dict[str, list[Tensor]],
        ctx: list[Tensor],
        *,
        lr: Tensor,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        adjust_lr_fn: AdjustLrFn = "original",
        apply_wd: bool | None = None,
        split_sizes: tuple[int, ...] | None = None,
        muon_beta2: float | Tensor = 0.95,
        **opts: Any,
    ) -> None:
        normalized = []
        for u_, v in zip(ortho_outputs, state["variance_neuron"], strict=True):
            u_, v_new = _normuon_normalize(u_, v.to(torch.float32), muon_beta2, split_sizes)
            v.copy_(v_new)
            if split_sizes is not None:
                u_ = _apply_split_scales(u_, split_sizes, adjust_lr_fn)
            normalized.append(u_)

        _apply_foreach_scaled_update(
            params,
            normalized,
            adjusted_lr=ctx,
            lr=lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            apply_wd=apply_wd,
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
        adjust_lr_fn: AdjustLrFn = "original",
        ns_coefficients: NsCoefficients | None = None,
        muon_beta2: float | Tensor = 0.95,
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> None:
        """Batched NorMuon update. Assumes all tensors are same shape and device."""
        g, adjusted_lr = self.prepare_ortho(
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
            apply_wd=apply_wd,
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
            adjusted_lr,
            lr=lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            adjust_lr_fn=adjust_lr_fn,
            apply_wd=apply_wd,
            split_sizes=split_sizes,
            muon_beta2=muon_beta2,
            **opts,
        )
