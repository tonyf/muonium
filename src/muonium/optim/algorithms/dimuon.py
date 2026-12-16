"""Dimuon: Muon with two-sided diagonal preconditioning of the momentum.

Port of the update rule in https://github.com/catid/dimuon (``dimuon.py``). Per
weight matrix, row and column conditioners ``L = (e_row / max(e_row) + damping)^-1/4``
(and likewise ``R`` for columns) are built from the *previous* step's momentum energy.
The new EMA momentum is preconditioned to ``L M R``, orthogonalized, mapped back with
the same conditioners to ``L O R``, normalized to unit Frobenius norm, and applied with
step ``lr * sqrt(r) * (r / 32)^0.175`` where ``r = min(rows, cols)``.
"""

import math
from typing import Any, ClassVar, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from muonium.orthogonalize import NsCoefficients, OrthogonalizationStrategy

from .base import (
    AdjustLrFn,
    MuonAlgorithm,
    _foreach_lerp_,
    _shared_local_split_range,
    _wrap_local_split,
    orthogonalize_batch,
    orthogonalize_single,
    register_muon_algorithm,
)
from .hyperball import _matrix_sum


def _conditioner(
    energy: Tensor, dim: int, damping: float | Tensor, *, peak: Tensor | None = None
) -> Tensor:
    """``(energy / max(energy) + damping)^-1/4`` along ``dim``; identity when all zero."""
    if peak is None:
        peak = energy.amax(dim=dim, keepdim=True)
    cond = (energy / peak.clamp(min=torch.finfo(energy.dtype).tiny) + damping) ** -0.25
    return torch.where(peak > 0, cond, torch.ones_like(cond))


def _dimuon_conditioners(m: Tensor, damping: float | Tensor) -> tuple[Tensor, Tensor]:
    """Row (``[..., rows, 1]``) and column (``[..., 1, cols]``) conditioners of ``m``."""
    energy = m * m
    left = _conditioner(energy.sum(dim=-1, keepdim=True), -2, damping)
    right = _conditioner(energy.sum(dim=-2, keepdim=True), -1, damping)
    return left, right


def _dimuon_scale(u: Tensor, left: Tensor, right: Tensor) -> Tensor:
    """Map orthogonalized ``u`` back through the conditioners and apply the rank step size.

    Zero momentum orthogonalizes to zero and stays zero through the clamped norm.
    """
    d = left * u.to(left.dtype) * right
    return _rank_normalize(d, min(d.shape[-2:]), _matrix_sum(d * d))


def _rank_normalize(d: Tensor, rank: int, norm_sq: Tensor) -> Tensor:
    """Scale using the compact matrix rank and possibly distributed norm."""
    target = math.sqrt(rank) * (rank / 32) ** 0.175
    return d * (target / norm_sq.sqrt().clamp(min=1e-30))


def _dimuon_direction(
    old: Tensor,
    m_new: Tensor,
    damping: float | Tensor,
    *,
    ns_steps: int,
    strategy: OrthogonalizationStrategy,
    split_sizes: tuple[int, ...] | None = None,
    ns_coefficients: NsCoefficients | None = None,
) -> Tensor:
    """Per-tensor Dimuon update direction (before ``lr`` and weight decay).

    With ``split_sizes``, each row block is conditioned, orthogonalized and
    rank-scaled on its own, matching the update separate parameters would get.
    """
    if split_sizes is not None:
        if (owned := _shared_local_split_range((old, m_new), split_sizes)) is not None:
            old_dt, m_dt = cast(DTensor, old), cast(DTensor, m_new)
            local_old, local_m = old_dt.to_local(), m_dt.to_local()
            local_sizes = split_sizes[owned]
            if not local_sizes:
                return _wrap_local_split(local_old, old_dt)
            local_out = torch.cat(
                [
                    _dimuon_direction(
                        o,
                        m,
                        damping,
                        ns_steps=ns_steps,
                        strategy=strategy,
                        ns_coefficients=ns_coefficients,
                    )
                    for o, m in zip(
                        local_old.split(list(local_sizes), dim=-2),
                        local_m.split(list(local_sizes), dim=-2),
                        strict=True,
                    )
                ],
                dim=-2,
            )
            return _wrap_local_split(local_out, old_dt)
        return torch.cat(
            [
                _dimuon_direction(
                    o,
                    m,
                    damping,
                    ns_steps=ns_steps,
                    strategy=strategy,
                    ns_coefficients=ns_coefficients,
                )
                for o, m in zip(
                    old.split(list(split_sizes), dim=-2),
                    m_new.split(list(split_sizes), dim=-2),
                    strict=True,
                )
            ],
            dim=-2,
        )
    left, right = _dimuon_conditioners(old, damping)
    u = orthogonalize_single(
        left * m_new * right,
        ns_steps=ns_steps,
        strategy=strategy,
        ns_coefficients=ns_coefficients,
    )
    return _dimuon_scale(u, left, right)


def _apply(
    param: Tensor,
    d: Tensor,
    lr: Tensor,
    weight_decay: float | Tensor,
    cautious_wd: bool,
    apply_wd: bool | None = None,
) -> None:
    p = param.to(torch.float32)
    d = d.view_as(p)
    use_wd = (
        apply_wd
        if apply_wd is not None
        else (True if isinstance(weight_decay, Tensor) else weight_decay != 0)
    )
    if use_wd:
        d = d + weight_decay * p * (d * p > 0) if cautious_wd else d + weight_decay * p
    param.copy_(p - lr * d)


@register_muon_algorithm
class Dimuon(MuonAlgorithm):
    """Dimuon (https://github.com/catid/dimuon): diagonally preconditioned Muon.

    ``momentum`` is the EMA coefficient (beta1; the reference uses 0.9) and
    ``nesterov`` is ignored. The step size ``lr * sqrt(r) * (r / 32)^0.175``
    replaces the shape-based ``lr_ratio``. ``dimuon_damping`` floors the
    normalized row/column energies before the ``-1/4`` power. Weight decay is not
    part of the reference; it is applied as in Muon (``lr * wd * p``) and can be
    disabled with ``wd=0``.
    """

    name = "dimuon"
    supports_pipelined_ortho = True
    options: ClassVar[dict[str, Any]] = {"dimuon_damping": 1e-4}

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
        maximize: bool,
        ns_steps: int,
        orthogonalization_strategy: OrthogonalizationStrategy,
        split_sizes: tuple[int, ...] | None,
        ns_coefficients: NsCoefficients | None = None,
        dimuon_damping: float | Tensor = 1e-4,
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> None:
        momentum_buffer = state["momentum_buffer"]
        if maximize:
            grad = -grad

        # Out-of-place until state copy-back (see MuonBaseline.update). ``old`` aliases
        # an fp32 buffer, so copy back only after the conditioners have read it.
        old = momentum_buffer.to(torch.float32)
        m_new = torch.lerp(old, grad.to(torch.float32), 1.0 - momentum)
        d = _dimuon_direction(
            old,
            m_new,
            dimuon_damping,
            ns_steps=ns_steps,
            strategy=orthogonalization_strategy,
            split_sizes=split_sizes,
            ns_coefficients=ns_coefficients,
        )
        momentum_buffer.copy_(m_new)
        _apply(param, d, lr, weight_decay, cautious_wd, apply_wd=apply_wd)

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
        dimuon_damping: float | Tensor = 1e-4,
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> tuple[list[Tensor], list[tuple[Tensor, Tensor]]]:
        g = grads
        buf = state["momentum_buffer"]
        if maximize:
            g = list(torch._foreach_neg(g))

        # Conditioners come from the momentum *before* this step's EMA update.
        # Compute conditioners and EMA in fp32 so low-precision buffers don't
        # underflow/overflow m^2 or lose precision in energy^-1/4 and _dimuon_scale.
        if buf[0].dtype is torch.float32 and g[0].dtype is torch.float32:
            conds = [_dimuon_conditioners(b, dimuon_damping) for b in buf]
            _foreach_lerp_(buf, g, 1.0 - momentum)
            m_new = buf
        else:
            # Per-tensor lerp + copy_ avoids an Inductor _foreach_copy_ miscompile.
            conds = []
            m_new = []
            for b, g_ in zip(buf, g, strict=True):
                old = b.to(torch.float32)
                conds.append(_dimuon_conditioners(old, dimuon_damping))
                m_ = torch.lerp(old, g_.to(torch.float32), 1.0 - momentum)
                b.copy_(m_)
                m_new.append(m_)

        ortho_in = [left * m * right for m, (left, right) in zip(m_new, conds, strict=True)]
        return ortho_in, conds

    def apply_ortho(
        self,
        params: list[Tensor],
        ortho_outputs: list[Tensor],
        state: dict[str, list[Tensor]],
        ctx: list[tuple[Tensor, Tensor]],
        *,
        lr: Tensor,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        adjust_lr_fn: AdjustLrFn = "original",
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> None:
        for p, u_, (left, right) in zip(params, ortho_outputs, ctx, strict=True):
            _apply(
                p,
                _dimuon_scale(u_, left, right),
                lr,
                weight_decay,
                cautious_wd,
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
        ns_coefficients: NsCoefficients | None = None,
        dimuon_damping: float | Tensor = 1e-4,
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> None:
        """Batched Dimuon update. Assumes all tensors are same shape and device."""
        if split_sizes is not None:
            # Per-block conditioning doesn't batch; use the per-tensor reference.
            return super().foreach_update(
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
                ns_steps=ns_steps,
                orthogonalization_strategy=orthogonalization_strategy,
                split_sizes=split_sizes,
                ns_coefficients=ns_coefficients,
                dimuon_damping=dimuon_damping,
                apply_wd=apply_wd,
                **opts,
            )

        ortho_in, conds = self.prepare_ortho(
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
            dimuon_damping=dimuon_damping,
            apply_wd=apply_wd,
            **opts,
        )
        u = orthogonalize_batch(
            ortho_in,
            ns_steps=ns_steps,
            strategy=orthogonalization_strategy,
            ns_coefficients=ns_coefficients,
        )
        self.apply_ortho(
            params,
            u,
            state,
            conds,
            lr=lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            apply_wd=apply_wd,
            **opts,
        )
