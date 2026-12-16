# Baseline Muon update rule (Keller Jordan's Muon), per-tensor and foreach forms.
import importlib.metadata
import math
from typing import Any, ClassVar

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from muonium.kernels._cute import get_configured_backend, is_cutedsl_available
from muonium.kernels.bookend import packed_momentum
from muonium.kernels.gemm_update import (
    cute_apply_,
    cute_residual_,
    gemm_apply_update_,
    gemm_residual_,
)
from muonium.kernels.gram import gram_
from muonium.orthogonalize import NsCoefficients, OrthogonalizationStrategy
from muonium.orthogonalize.orthogonalize import _FP16_STRATEGIES
from muonium.orthogonalize.polar_express import POLAR_EXPRESS_COEFFS

from .base import (
    AdjustLrFn,
    MuonAlgorithm,
    _apply_foreach_scaled_update,
    _can_use_fused_bookend,
    _can_use_local_momentum,
    _local_dtensor_momentum_step,
    orthogonalize_batch,
    orthogonalize_single,
    register_muon_algorithm,
)


@torch.compiler.assume_constant_result
def _has_quack_epilogue() -> bool:
    try:
        return is_cutedsl_available() and importlib.metadata.version("quack-kernels") == "0.6.5"
    except importlib.metadata.PackageNotFoundError:
        return False


def _gemm_backend(params: list[Tensor], cautious_decay: bool) -> str | None:
    """Select a fused residual and update epilogue for one local foreach batch."""
    if not params:
        return None
    first = params[0]
    if first.ndim < 2 or not all(
        type(p) in (Tensor, torch.nn.Parameter)
        and p.is_cuda
        and p.device == first.device
        and p.is_contiguous()
        and p.dtype == torch.float32
        and p.shape == first.shape
        for p in params
    ):
        return None
    m, n = first.shape[-2:]
    total_batch = len(params) * math.prod(first.shape[:-2])
    if min(m, n) == 0 or m % 128 or n % 128 or not 0 < total_batch <= 65535:
        return None

    cc = torch.cuda.get_device_capability(first.device)
    if cc == (12, 0):
        return "triton"
    if cc not in ((9, 0), (10, 0)):
        return None
    if min(m, n) <= 512:
        return "triton"
    # Large Hopper dense updates still diverge on the first compiled step.
    if cc == (9, 0) and first.ndim == 2 and min(m, n) >= 1024:
        return None
    if cautious_decay and get_configured_backend() != "triton" and _has_quack_epilogue():
        return "cute"
    return None


def _apply_polar_gemms(
    params: list[Tensor],
    directions: list[Tensor],
    adjusted_lr: list[Tensor],
    wd_scale: Tensor | None,
    cautious_wd: bool,
    backend: str,
) -> None:
    """Run the five standard iterations, writing the last one directly to parameters."""
    # Keep stack, transpose and norm in the compiled graph to preserve the
    # incumbent reduction order and FP32 intermediates before the first Gram.
    x = torch.stack(directions).bfloat16()
    if x.size(-2) > x.size(-1):
        x = x.mT.contiguous()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.02).clamp_min(1e-6)
    m, n = x.shape[-2:]
    x = x.reshape(-1, m, n)
    count = x.size(0) // len(params)
    a = x.new_empty((x.size(0), m, m))
    b = torch.empty_like(a)
    for j, (beta, linear, quadratic) in enumerate(POLAR_EXPRESS_COEFFS):
        gram_(x, a)
        gram_(a, b, polynomial=(linear, quadratic))
        if j == len(POLAR_EXPRESS_COEFFS) - 1:
            for i, p in enumerate(params):
                sl = slice(i * count, (i + 1) * count)
                if backend == "cute":
                    assert wd_scale is not None and cautious_wd
                    cute_apply_(b[sl], x[sl], p, beta, adjusted_lr[i], wd_scale)
                else:
                    gemm_apply_update_(
                        b[sl], x[sl], p, beta, adjusted_lr[i], wd_scale, cautious_wd
                    )
        else:
            # Inductor can recycle the previous input after this launch.
            y = torch.empty_like(x)
            if backend == "cute":
                cute_residual_(b, x, y, beta)
            else:
                gemm_residual_(b, x, y, beta)
            x = y


@register_muon_algorithm
class MuonBaseline(MuonAlgorithm):
    """The original Muon update: momentum, orthogonalize, shape-scaled apply."""

    name = "muon"
    options: ClassVar[dict[str, Any]] = {"fused_gemm": False}
    supports_pipelined_ortho = True

    def weight_decay_scale(self, lr: Tensor, **opts: Any) -> Tensor | None:
        """Extra multiplier on ``weight_decay`` (``None`` = 1); see :class:`MuonC`."""
        return None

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
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> None:
        momentum_buffer = state["momentum_buffer"]
        if maximize:
            grad = -grad

        param_fp32 = param.to(torch.float32)
        grad_fp32 = grad.to(torch.float32)
        momentum_buffer_fp32 = momentum_buffer.to(torch.float32)

        # Keep the compiled math out-of-place until copying state back. This
        # avoids functionalization aliasing the fp32 views with fp32 inputs.
        momentum_buffer_fp32 = torch.lerp(momentum_buffer_fp32, grad_fp32, 1.0 - momentum)
        momentum_buffer.copy_(momentum_buffer_fp32)

        # Update gradient
        if nesterov:
            grad_fp32 = torch.lerp(grad_fp32, momentum_buffer_fp32, momentum)
        else:
            grad_fp32 = momentum_buffer_fp32

        # Zero power via orthogonalization (Newton-Schulz or Polar Express)
        u = orthogonalize_single(
            grad_fp32,
            ns_steps=ns_steps,
            strategy=orthogonalization_strategy,
            split_sizes=split_sizes,
            adjust_lr_fn=adjust_lr_fn,
            ns_coefficients=ns_coefficients,
        )
        u = u.view_as(param_fp32)

        # Scale update by shape-adjusted LR; decoupled weight decay uses raw lr
        # so tall matrices and split_sizes blocks are not over-decayed.
        adjusted_lr = lr_ratio * lr
        update = adjusted_lr * u
        use_wd = (
            apply_wd
            if apply_wd is not None
            else (True if isinstance(weight_decay, Tensor) else weight_decay != 0)
        )
        if use_wd:
            scale = self.weight_decay_scale(lr, **opts)
            wd_lr = lr * weight_decay if scale is None else lr * weight_decay * scale
            if cautious_wd:
                update = update + wd_lr * param_fp32 * (u * param_fp32 > 0)
            else:
                update = update + wd_lr * param_fp32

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
        pack: bool = False,
        allow_transpose: bool = False,
        **opts: Any,
    ) -> tuple[list[Tensor] | Tensor, tuple[list[Tensor], Tensor | None]]:
        buf = state["momentum_buffer"]
        adjusted_lr = list(torch._foreach_mul(lr_ratios, lr))
        ctx = (adjusted_lr, self.weight_decay_scale(lr, **opts))
        if pack:
            local_g, local_b = grads, buf
            if _can_use_local_momentum(buf, grads):
                local_g = [t.to_local() for t in grads if isinstance(t, DTensor)]
                local_b = [t.to_local() for t in buf if isinstance(t, DTensor)]
            if all(
                _can_use_fused_bookend(b)
                and _can_use_fused_bookend(g)
                and b.shape == g.shape == local_g[0].shape
                and b.device == g.device == local_g[0].device
                for b, g in zip(local_b, local_g, strict=True)
            ):
                return packed_momentum(
                    local_b,
                    local_g,
                    momentum=momentum,
                    nesterov=nesterov,
                    maximize=maximize,
                    allow_transpose=allow_transpose,
                ), ctx
        g = _local_dtensor_momentum_step(
            buf, grads, momentum=momentum, nesterov=nesterov, maximize=maximize
        )
        return g, ctx

    def apply_ortho(
        self,
        params: list[Tensor],
        ortho_outputs: list[Tensor],
        state: dict[str, list[Tensor]],
        ctx: tuple[list[Tensor], Tensor | None],
        *,
        lr: Tensor,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        adjust_lr_fn: AdjustLrFn = "original",
        apply_wd: bool | None = None,
        **opts: Any,
    ) -> None:
        adjusted_lr, scale = ctx
        _apply_foreach_scaled_update(
            params,
            ortho_outputs,
            adjusted_lr=adjusted_lr,
            lr=lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            apply_wd=apply_wd,
            wd_scale_multiplier=scale,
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
        apply_wd: bool | None = None,
        fused_gemm: bool = False,
        **opts: Any,
    ) -> None:
        """Batched Muon update. Assumes all tensors are same shape and device."""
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
            apply_wd=apply_wd,
            # Packing stores BF16. FP16 strategies normalize the FP32 directions
            # first, and compiled foreach can also fuse normalization into the stack.
            pack=split_sizes is None
            and orthogonalization_strategy not in _FP16_STRATEGIES
            and not torch.compiler.is_compiling()
            and not isinstance(grads[0], DTensor),
            allow_transpose=True,
            **opts,
        )
        if (
            fused_gemm
            and torch.compiler.is_compiling()
            and type(self) is MuonBaseline
            and orthogonalization_strategy == "polar_express"
            and ns_steps == 5
            and ns_coefficients is None
            and split_sizes is None
            and isinstance(g, list)
            and all(type(t) is Tensor and t.shape == params[0].shape for t in g)
        ):
            use_wd = (
                apply_wd
                if apply_wd is not None
                else isinstance(weight_decay, Tensor) or weight_decay != 0
            )
            backend = _gemm_backend(params, use_wd and cautious_wd)
            if backend is not None:
                _apply_polar_gemms(
                    params,
                    list(g),
                    ctx[0],
                    lr * weight_decay if use_wd else None,
                    cautious_wd,
                    backend,
                )
                return
        u = orthogonalize_batch(
            g,
            ns_steps=ns_steps,
            strategy=orthogonalization_strategy,
            split_sizes=split_sizes,
            adjust_lr_fn=adjust_lr_fn,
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
            adjust_lr_fn=adjust_lr_fn,
            apply_wd=apply_wd,
            **opts,
        )


@register_muon_algorithm
class MuonC(MuonBaseline):
    """Muon with corrected weight decay, from https://arxiv.org/abs/2506.02285.

    Weight decay is scaled by ``lr / max_lr``, so the per-step decay is
    ``lr^2 / max_lr * wd`` instead of ``lr * wd`` (Algorithm 1's "corrected weight
    decay", the AdamC rule applied to Muon). With a decaying schedule this keeps the
    steady-state weight norm of normalized layers from collapsing toward the end of
    training. ``max_lr`` defaults to the group's ``lr`` at construction; set it to the
    schedule's peak if the initial ``lr`` is not the maximum.
    """

    name = "muonc"
    options: ClassVar[dict[str, Any]] = {"max_lr": None}

    def resolve_options(self, group: dict) -> None:
        if group["max_lr"] is None:
            group["max_lr"] = float(group["lr"])
        if not group["max_lr"] > 0:
            raise ValueError(f"muonc requires max_lr > 0, got {group['max_lr']}")

    def weight_decay_scale(
        self, lr: Tensor, max_lr: float | Tensor | None = 1.0, **opts: Any
    ) -> Tensor:
        if max_lr is None:
            max_lr = 1.0
        return lr / max_lr
