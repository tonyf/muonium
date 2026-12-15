# Base class, registry, and shared helpers for pluggable Muon algorithm variants.
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, ClassVar, Literal, NamedTuple, TypeVar, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard

from muonium.kernels.bookend import muon_apply_update, muon_momentum_step

from muonium.orthogonalize import (
    NsCoefficients,
    OrthogonalizationStrategy,
    foreach_zeropower,
    zeropower,
)
from muonium.orthogonalize.orthogonalize import _reshard_replicated_to_placements

AdjustLrFn = Literal["original", "spectral_unclamped", "match_rms_adamw"]
_VALID_ADJUST_LR_FNS = frozenset({"original", "spectral_unclamped", "match_rms_adamw"})

# The optimizer owns these options, shared by all six orthogonalizing variants.
SELECTION_DEFAULTS: dict[str, Any] = {
    "select_fraction": None,
    "select_method": "topk",
    "select_dim": "auto",
    "select_align": 64,
    "select_scope": "local",
    "select_wd_scope": "all",
}

# Group keys owned by the optimizer itself; algorithm options may not shadow them.
RESERVED_GROUP_KEYS = frozenset(
    {
        "params",
        "algorithm",
        "use_muon",
        "lr",
        "wd",
        "use_cautious_wd",
        "momentum",
        "nesterov",
        "ns_steps",
        "ns_coefficients",
        "orthogonalization_strategy",
        "adjust_lr_fn",
        "maximize",
        "flatten",
        "foreach",
        "split_sizes",
        "capturable",
        *SELECTION_DEFAULTS,
    }
)

# Algorithm names routed to the Adam path in Muon.__init__, never to this registry.
ADAM_ALGORITHMS = ("adam", "adamw", "adamc")


@dataclass(frozen=True)
class BufferSpec:
    """Shape/signedness/dtype declaration for one per-parameter state buffer.

    ``like="grad"`` allocates a buffer shaped like the (possibly flattened)
    gradient; ``like="grad_rows"`` shapes it like ``grad[..., :1]`` (one value per
    row/neuron). ``dtype=None`` (default) matches ``grad.dtype``; set an explicit
    dtype (e.g. ``torch.float32``) for small or second-moment buffers that need
    full precision. ``signed`` is consumed by quantized-state optimizers
    (``MuonLP``).
    """

    like: Literal["grad", "grad_rows"]
    signed: bool = True
    dtype: torch.dtype | None = None


def _foreach_lerp_(
    self_tensors: Sequence[Tensor],
    other_tensors: Sequence[Tensor],
    weight: float | Tensor,
) -> None:
    """In-place foreach lerp without scalar-output graph breaks on 0-D tensor weights."""
    targets = list(self_tensors)
    others = list(other_tensors)
    if isinstance(weight, Tensor):
        torch._foreach_lerp_(targets, others, [weight] * len(targets))
    else:
        torch._foreach_lerp_(targets, others, weight)


def _is_local_pointwise_dtensor_batch(tensors: Sequence[Tensor]) -> bool:
    """Return True when all tensors are DTensors on the same mesh without Partial placements."""
    if not tensors or not isinstance(tensors[0], DTensor):
        return False
    mesh = tensors[0].device_mesh
    device = tensors[0].device
    if device.type != mesh.device_type:
        return False
    placements = tensors[0].placements
    if not all(isinstance(pl, (Shard, Replicate)) for pl in placements):
        return False
    return all(
        isinstance(t, DTensor)
        and t.device == device
        and t.device_mesh == mesh
        and t.placements == placements
        for t in tensors
    )


def _can_use_fused_bookend(tensor: Tensor) -> bool:
    """Return True when ``tensor`` is a plain contiguous CUDA float tensor."""
    return (
        type(tensor) is torch.Tensor
        and tensor.is_cuda
        and tensor.is_contiguous()
        and tensor.numel() > 0
        and tensor.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )


def _can_use_local_momentum(buf: list[Tensor], grads: list[Tensor]) -> bool:
    return (
        bool(grads)
        and bool(buf)
        and isinstance(grads[0], DTensor)
        and isinstance(buf[0], DTensor)
        and _is_local_pointwise_dtensor_batch(grads)
        and _is_local_pointwise_dtensor_batch(buf)
        and grads[0].device_mesh == buf[0].device_mesh
        and grads[0].placements == buf[0].placements
    )


def _local_dtensor_momentum_step(
    buf: list[Tensor],
    grads: list[Tensor],
    *,
    momentum: float | Tensor,
    nesterov: bool,
    maximize: bool,
) -> list[Tensor]:
    """Run maximize + EMA/Nesterov momentum step, unwrapping homogeneous DTensors locally."""
    if _can_use_local_momentum(buf, grads):
        g_dt = [t for t in grads if isinstance(t, DTensor)]
        buf_dt = [t for t in buf if isinstance(t, DTensor)]
        mesh, placements = g_dt[0].device_mesh, g_dt[0].placements
        g_meta = [(t.shape, t.stride()) for t in g_dt]
        g_work = [t.to_local() for t in g_dt]
        buf_work = [t.to_local() for t in buf_dt]
        g_work = foreach_momentum_step(
            buf_work, g_work, momentum=momentum, nesterov=nesterov, maximize=maximize
        )
        return [
            DTensor.from_local(
                t,
                mesh,
                placements,
                run_check=False,
                shape=sh,
                stride=st,
            )
            for t, (sh, st) in zip(g_work, g_meta, strict=True)
        ]

    return foreach_momentum_step(buf, grads, momentum=momentum, nesterov=nesterov, maximize=maximize)


def _apply_foreach_scaled_update(
    params: list[Tensor],
    updates: list[Tensor],
    *,
    adjusted_lr: Sequence[Tensor],
    lr: Tensor,
    weight_decay: float | Tensor,
    cautious_wd: bool,
    apply_wd: bool | None = None,
    wd_scale_multiplier: Tensor | None = None,
) -> None:
    """Apply scaled updates and decoupled/cautious weight decay, unwrapping homogeneous DTensors."""
    local_post = (
        _is_local_pointwise_dtensor_batch(updates)
        and _is_local_pointwise_dtensor_batch(params)
        and updates[0].device_mesh == params[0].device_mesh  # ty: ignore[unresolved-attribute]
        and updates[0].placements == params[0].placements  # ty: ignore[unresolved-attribute]
    )
    if local_post:
        p_work = [t.to_local() for t in params if isinstance(t, DTensor)]
        u_raw = [t.to_local() for t in updates if isinstance(t, DTensor)]
    else:
        p_work = params
        u_raw = updates

    use_wd = (
        apply_wd
        if apply_wd is not None
        else (True if isinstance(weight_decay, Tensor) else weight_decay != 0)
    )
    wd_scale = (
        (
            lr * weight_decay
            if wd_scale_multiplier is None
            else lr * weight_decay * wd_scale_multiplier
        )
        if use_wd
        else None
    )

    if all(
        _can_use_fused_bookend(p_)
        and type(u_) is torch.Tensor
        and u_.is_cuda
        and u_.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and u_.numel() == p_.numel()
        for p_, u_ in zip(p_work, u_raw, strict=True)
    ):
        for p_, u_, adj_lr in zip(p_work, u_raw, adjusted_lr, strict=True):
            muon_apply_update(
                p_,
                u_.contiguous().view_as(p_),
                adjusted_lr=adj_lr,
                wd_scale=wd_scale,
                cautious_wd=cautious_wd,
            )
        return

    u = [u_.to(torch.float32).view_as(p_) for u_, p_ in zip(u_raw, p_work, strict=True)]
    if use_wd:
        assert wd_scale is not None
        if cautious_wd:
            mask = [(u_ * p_ > 0).to(torch.float32) for u_, p_ in zip(u, p_work, strict=True)]
            torch._foreach_mul_(u, list(adjusted_lr))
            wd_term = torch._foreach_mul(p_work, mask)
            torch._foreach_mul_(wd_term, wd_scale)
            torch._foreach_add_(u, wd_term)
        else:
            torch._foreach_mul_(u, list(adjusted_lr))
            wd_term = torch._foreach_mul(p_work, wd_scale)
            torch._foreach_add_(u, wd_term)
    else:
        torch._foreach_mul_(u, list(adjusted_lr))

    torch._foreach_add_(p_work, u, alpha=-1)


def foreach_momentum_step(
    buf: list[Tensor],
    grads: list[Tensor],
    *,
    momentum: float | Tensor,
    nesterov: bool,
    maximize: bool = False,
) -> list[Tensor]:
    """Update ``buf`` in place via ``lerp`` and return the pre-NS grads.

    Uses the ``(1 - momentum)``-scaled EMA recurrence matching DistMuon:
    ``buf = lerp(buf, grad, 1 - momentum)`` and, with Nesterov,
    ``lerp(grad, buf, momentum)`` (``0.0975 * g`` on step 1 at ``m = 0.95``).

    When ``buf`` and ``grads`` are contiguous plain CUDA tensors, uses the fused
    1-pass :func:`muon_momentum_step` Triton kernel; otherwise falls back to
    PyTorch ``_foreach_*`` / per-tensor ops.
    """
    if all(
        _can_use_fused_bookend(b) and _can_use_fused_bookend(g) and b.shape == g.shape
        for b, g in zip(buf, grads, strict=True)
    ):
        return [
            muon_momentum_step(b, g, momentum=momentum, nesterov=nesterov, maximize=maximize)
            for b, g in zip(buf, grads, strict=True)
        ]

    g_work = list(torch._foreach_neg(grads)) if maximize else grads
    if buf[0].dtype is torch.float32 and g_work[0].dtype is torch.float32:
        _foreach_lerp_(buf, g_work, 1.0 - momentum)
        if nesterov:
            if isinstance(momentum, Tensor):
                return list(torch._foreach_lerp(g_work, buf, [momentum] * len(g_work)))
            return list(torch._foreach_lerp(g_work, buf, momentum))
        return buf

    # Per-tensor lerp + copy_: avoids a PyTorch Inductor miscompile when
    # combining _foreach_lerp with _foreach_copy_ across dtypes; Inductor
    # still fuses the per-tensor ops horizontally.
    out: list[Tensor] = []
    for b, g in zip(buf, g_work, strict=True):
        g_fp32 = g.to(torch.float32)
        b_fp32 = torch.lerp(b.to(torch.float32), g_fp32, 1.0 - momentum)
        b.copy_(b_fp32)
        out.append(torch.lerp(g_fp32, b_fp32, momentum) if nesterov else b_fp32)
    return out


def resolve_adjust_lr_fn(adjust_lr_fn: AdjustLrFn | None) -> AdjustLrFn:
    """Validate and normalize ``adjust_lr_fn`` (``None`` maps to ``"original"``)."""
    if adjust_lr_fn is None:
        return "original"
    if adjust_lr_fn not in _VALID_ADJUST_LR_FNS:
        raise ValueError(
            f"Unknown adjust_lr_fn: {adjust_lr_fn!r}. "
            f"Expected one of {sorted(_VALID_ADJUST_LR_FNS)}."
        )
    return adjust_lr_fn


def compute_lr_ratio(
    rows: int, cols: int, adjust_lr_fn: AdjustLrFn = "original"
) -> float:
    """Compute the shape-based LR multiplier for a ``(rows, cols)`` weight matrix.

    - ``"original"``: ``sqrt(max(1, rows / cols))`` (Keller Jordan's Muon).
    - ``"spectral_unclamped"``: ``sqrt(rows / cols)`` (unclamped spectral scaling).
    - ``"match_rms_adamw"``: ``0.2 * sqrt(max(rows, cols))`` (Moonshot AI / Kimi).
    """
    if adjust_lr_fn == "original":
        return math.sqrt(max(1.0, rows / cols))
    if adjust_lr_fn == "spectral_unclamped":
        return math.sqrt(rows / cols)
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(max(rows, cols))
    raise ValueError(
        f"Unknown adjust_lr_fn: {adjust_lr_fn!r}. "
        f"Expected one of {sorted(_VALID_ADJUST_LR_FNS)}."
    )


def split_lr_scales(
    shape: torch.Size | tuple[int, ...],
    split_sizes: tuple[int, ...],
    adjust_lr_fn: AdjustLrFn = "original",
) -> tuple[float, ...]:
    """Per-row-block LR corrections for a fused 2D weight split via ``split_sizes``.

    The optimizer scales the whole update by the full matrix's cached
    ``lr_ratio``. Each independently orthogonalized row block should instead see
    the adjustment its own shape would receive as a separate parameter, so each
    block is pre-scaled by ``ratio(block) / ratio(full)``.
    """
    rows, cols = shape[-2], shape[-1]
    full_ratio = compute_lr_ratio(rows, cols, adjust_lr_fn)
    return tuple(
        compute_lr_ratio(block_rows, cols, adjust_lr_fn) / full_ratio
        for block_rows in split_sizes
    )


def _split_orthogonalize_full(
    g: Tensor,
    split_sizes: tuple[int, ...],
    scales: tuple[float, ...] | None,
    *,
    ns_steps: int,
    strategy: OrthogonalizationStrategy,
    ns_coefficients: NsCoefficients | None = None,
) -> Tensor:
    """Orthogonalize row blocks of a regular (non-DTensor) 2D tensor independently.

    Equal-height blocks (e.g. K and V of a fused QKV weight under GQA) share one
    batched ``foreach_zeropower`` call, mirroring microsoft/dion.
    """
    blocks = list(g.split(list(split_sizes), dim=-2))

    by_height: dict[int, list[int]] = {}
    for i, block in enumerate(blocks):
        by_height.setdefault(block.size(-2), []).append(i)

    out: list[Tensor | None] = [None] * len(blocks)
    for indices in by_height.values():
        ortho = foreach_zeropower(
            [blocks[i] for i in indices],
            steps=ns_steps,
            strategy=strategy,
            coefficients=ns_coefficients,
        )
        for i, u in zip(indices, ortho, strict=True):
            out[i] = u * scales[i] if scales is not None else u
    return torch.cat([u for u in out if u is not None], dim=-2)


def _bf16_rounding_barrier(x: Tensor) -> Tensor:
    local = x.bfloat16()
    if torch.compiler.is_compiling():
        # The gather materializes BF16 before the norm. Keep that rounding
        # point when Inductor fuses the preceding FP32 momentum update.
        bits = local.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        local = (bits << 16).to(torch.int32).view(torch.float32).bfloat16()
    return local


def _local_split_range(g: DTensor, split_sizes: tuple[int, ...]) -> slice | None:
    """Return owned blocks only when every shard boundary is also a block boundary."""
    if g.ndim != 2:
        return None
    if torch.is_grad_enabled() and g.requires_grad:
        return None
    axes = [i for i, placement in enumerate(g.placements) if not placement.is_replicate()]
    if len(axes) != 1:
        return None
    axis = axes[0]
    placement = g.placements[axis]
    if placement != Shard(0):
        return None

    rows = sum(split_sizes)
    if g.shape[0] != rows:
        return None
    ranks = g.device_mesh.size(axis)
    chunk = (rows + ranks - 1) // ranks
    coordinate = g.device_mesh.get_coordinate()
    rank = coordinate[axis] if coordinate is not None else ranks
    start = stop = offset = 0
    for i, size in enumerate(split_sizes):
        owner = offset // chunk
        offset += size
        # Check all blocks on all ranks so the fallback collectives stay in lockstep.
        if (offset - 1) // chunk != owner:
            return None
        if owner < rank:
            start = i + 1
        if owner <= rank:
            stop = i + 1
    owned = slice(start, stop)
    local = g.to_local()
    if (
        local.ndim != 2
        or local.shape[0] != sum(split_sizes[owned])
        or local.shape[1] != g.shape[1]
    ):
        return None
    return owned


def _shared_local_split_range(
    tensors: Sequence[Tensor], split_sizes: tuple[int, ...]
) -> slice | None:
    """Return shared owned block slice if all tensors are compatible aligned DTensors."""
    if not tensors or not all(isinstance(t, DTensor) for t in tensors):
        return None
    dtensors = cast(Sequence[DTensor], tensors)
    first = dtensors[0]
    if any(
        t.device_mesh != first.device_mesh or t.placements != first.placements
        for t in dtensors[1:]
    ):
        return None
    owned = _local_split_range(first, split_sizes)
    if owned is None:
        return None
    if any(_local_split_range(t, split_sizes) != owned for t in dtensors[1:]):
        return None
    return owned


def _wrap_local_split(local: Tensor, template: DTensor) -> DTensor:
    """Wrap a local 2D shard tensor back into ``template``'s DTensor metadata."""
    return DTensor.from_local(
        local.contiguous(),
        template.device_mesh,
        template.placements,
        shape=template.shape,
        stride=(template.shape[1], 1),
    )


def _split_orthogonalize_batch_local(
    tensors: list[Tensor],
    split_sizes: tuple[int, ...],
    scales: tuple[float, ...] | None,
    *,
    ns_steps: int,
    strategy: OrthogonalizationStrategy,
    ns_coefficients: NsCoefficients | None = None,
) -> list[Tensor]:
    """Batch-orthogonalize split row blocks across layers by block height."""
    if not split_sizes:
        return [t.contiguous() for t in tensors]

    all_blocks = [list(t.split(list(split_sizes), dim=-2)) for t in tensors]
    by_height: dict[int, list[tuple[int, int]]] = {}
    for layer_idx, blocks in enumerate(all_blocks):
        for block_idx, block in enumerate(blocks):
            by_height.setdefault(block.size(-2), []).append((layer_idx, block_idx))

    out: list[list[Tensor | None]] = [[None] * len(split_sizes) for _ in tensors]
    for pairs in by_height.values():
        ortho = foreach_zeropower(
            [all_blocks[layer_idx][block_idx] for layer_idx, block_idx in pairs],
            steps=ns_steps,
            strategy=strategy,
            coefficients=ns_coefficients,
        )
        for (layer_idx, block_idx), u in zip(pairs, ortho, strict=True):
            out[layer_idx][block_idx] = (
                u * scales[block_idx] if scales is not None else u
            )
    return [
        torch.cat([u for u in layer_out if u is not None], dim=-2) for layer_out in out
    ]


def orthogonalize_single(
    g: Tensor,
    *,
    ns_steps: int,
    strategy: OrthogonalizationStrategy,
    split_sizes: tuple[int, ...] | None = None,
    apply_lr_scales: bool = True,
    adjust_lr_fn: AdjustLrFn = "original",
    ns_coefficients: NsCoefficients | None = None,
):
    """Orthogonalize one tensor. DTensor handling lives inside ``zeropower``.

    With ``split_sizes``, row blocks of a fused 2D weight are orthogonalized
    independently and (when ``apply_lr_scales=True``) rescaled so the whole-matrix
    ``lr_ratio`` applied later matches the per-block adjustment separate
    parameters would receive. Row shards containing whole blocks can run locally.
    Other DTensor layouts gather the full input before orthogonalization.
    """
    if split_sizes is None:
        return zeropower(g, steps=ns_steps, strategy=strategy, coefficients=ns_coefficients)

    scales = split_lr_scales(g.shape, split_sizes, adjust_lr_fn) if apply_lr_scales else None
    if isinstance(g, DTensor):
        owned = _local_split_range(g, split_sizes)
        if owned is not None:
            local = _bf16_rounding_barrier(g.to_local())
            sizes = split_sizes[owned]
            u = (
                _split_orthogonalize_full(
                    local,
                    sizes,
                    scales[owned] if scales is not None else None,
                    ns_steps=ns_steps,
                    strategy=strategy,
                    ns_coefficients=ns_coefficients,
                )
                if sizes
                else local
            )
            return _wrap_local_split(u, g)
        u = _split_orthogonalize_full(
            cast(DTensor, g.bfloat16()).full_tensor(),
            split_sizes,
            scales,
            ns_steps=ns_steps,
            strategy=strategy,
            ns_coefficients=ns_coefficients,
        )
        return _reshard_replicated_to_placements(u, g)
    return _split_orthogonalize_full(
        g,
        split_sizes,
        scales,
        ns_steps=ns_steps,
        strategy=strategy,
        ns_coefficients=ns_coefficients,
    )


def orthogonalize_batch(
    gs: list[Tensor] | Tensor,
    *,
    ns_steps: int,
    strategy: OrthogonalizationStrategy,
    split_sizes: tuple[int, ...] | None = None,
    apply_lr_scales: bool = True,
    adjust_lr_fn: AdjustLrFn = "original",
    ns_coefficients: NsCoefficients | None = None,
) -> list[Tensor]:
    """Orthogonalize a same-shape batch, preferring the FSDP local-shard fast path.

    This is the one place algorithms touch distributed logic; variants call this
    helper and stay placement-agnostic. ``split_sizes`` (2D fused weights only)
    orthogonalizes row blocks independently; see :func:`orthogonalize_single`.
    """
    if isinstance(gs, Tensor):
        # Already packed by the eager CUDA momentum kernel.
        assert split_sizes is None
        result = zeropower(gs, steps=ns_steps, strategy=strategy, coefficients=ns_coefficients)
        return list(result.unbind(0))
    if split_sizes is not None:
        scales = (
            split_lr_scales(gs[0].shape, split_sizes, adjust_lr_fn)
            if apply_lr_scales
            else None
        )
        if isinstance(gs[0], DTensor):
            d_gs = cast(list[DTensor], gs)
            homogeneous = all(
                isinstance(g, DTensor)
                and g.device_mesh == d_gs[0].device_mesh
                and g.placements == d_gs[0].placements
                and g.shape == d_gs[0].shape
                for g in d_gs[1:]
            )
            if not homogeneous:
                return [
                    orthogonalize_single(
                        g,
                        ns_steps=ns_steps,
                        strategy=strategy,
                        split_sizes=split_sizes,
                        apply_lr_scales=apply_lr_scales,
                        adjust_lr_fn=adjust_lr_fn,
                        ns_coefficients=ns_coefficients,
                    )
                    for g in gs
                ]
            owned = _shared_local_split_range(d_gs, split_sizes)
            if owned is not None:
                locals_bf16 = [_bf16_rounding_barrier(g.to_local()) for g in d_gs]
                local_us = _split_orthogonalize_batch_local(
                    locals_bf16,
                    split_sizes[owned],
                    scales[owned] if scales is not None else None,
                    ns_steps=ns_steps,
                    strategy=strategy,
                    ns_coefficients=ns_coefficients,
                )
                return [_wrap_local_split(u, g) for g, u in zip(d_gs, local_us, strict=True)]
            fulls = [cast(DTensor, g.bfloat16()).full_tensor() for g in d_gs]
            full_us = _split_orthogonalize_batch_local(
                fulls,
                split_sizes,
                scales,
                ns_steps=ns_steps,
                strategy=strategy,
                ns_coefficients=ns_coefficients,
            )
            return [
                _reshard_replicated_to_placements(u, g)
                for g, u in zip(d_gs, full_us, strict=True)
            ]
        return _split_orthogonalize_batch_local(
            gs,
            split_sizes,
            scales,
            ns_steps=ns_steps,
            strategy=strategy,
            ns_coefficients=ns_coefficients,
        )
    return cast(
        list[Tensor],
        foreach_zeropower(
            gs, steps=ns_steps, strategy=strategy, coefficients=ns_coefficients
        ),
    )


class PackedDTensorBatch(NamedTuple):
    """A packed batch whose global shape differs from the original gradients."""

    tensors: list[DTensor]
    local: Tensor


class MuonAlgorithm(ABC):
    """A Muon-family update rule, selected per param group via ``"algorithm"``.

    Subclasses own only the math. The optimizer classes own everything around it:
    group building, state allocation (``state_spec``), batching, CPU offload, state
    quantization, and torch.compile. Register subclasses with
    :func:`register_muon_algorithm` and select them by name in a param-group dict.
    """

    name: ClassVar[str]
    # Variant-specific hyperparameters and their defaults. Overridable per param
    # group; resolved by ``Muon._build_muon_group`` and passed to ``update`` /
    # ``foreach_update`` as keyword arguments.
    options: ClassVar[dict[str, Any]] = {}
    # Per-parameter state buffers (beyond the shared ``step`` / ``lr_ratio``).
    state_spec: ClassVar[dict[str, BufferSpec]] = {
        "momentum_buffer": BufferSpec(like="grad", signed=True),
    }
    # Opt-in flag for algorithms that split foreach_update into prepare_ortho -> ortho -> apply_ortho.
    supports_pipelined_ortho: ClassVar[bool] = False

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
        **opts,
    ) -> tuple[list[Tensor] | Tensor, Any]:
        """Run pre-orthogonalization momentum/conditioning and return ``(ortho_inputs, ctx)``."""
        raise NotImplementedError(
            f"{type(self).__qualname__} does not implement prepare_ortho"
        )

    def apply_ortho(
        self,
        params: list[Tensor],
        ortho_outputs: list[Tensor],
        state: dict[str, list[Tensor]],
        ctx: Any,
        *,
        lr: Tensor,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        adjust_lr_fn: AdjustLrFn = "original",
        apply_wd: bool | None = None,
        **opts,
    ) -> None:
        """Apply post-orthogonalization scaling/normalization and parameter update."""
        raise NotImplementedError(
            f"{type(self).__qualname__} does not implement apply_ortho"
        )

    def resolve_options(self, group: dict) -> None:
        """Fill or check options in a built group dict whose defaults depend on the
        group (e.g. MuonC's ``max_lr`` defaults to its ``lr``). Called after the
        generic option resolution at construction and on checkpoint load."""

    def validate_param(self, p: Tensor) -> None:
        """Reject parameters this algorithm cannot handle (called at group build)."""
        if p.ndim < 2:
            raise ValueError(
                "Muon only supports 2D+ parameters; found a 1D tensor in a Muon group"
            )
        if torch.is_complex(p):
            raise NotImplementedError(
                "Complex parameters are not supported in Muon. Add these parameters "
                "to the Adam group or use a different optimizer."
            )

    @abstractmethod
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
        **opts,
    ) -> None:
        """Per-tensor fp32 reference update; mutates ``param`` and ``state`` in place.

        Keep compiled math out-of-place until copying back into state (see the
        aliasing note in ``MuonBaseline.update``).
        """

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
        **opts,
    ) -> None:
        """Batched update over same-(device, dtype, shape) tensors.

        Default falls back to the per-tensor reference; override with
        ``torch._foreach_*`` ops for performance.
        """
        for i, (param, grad, lr_ratio) in enumerate(
            zip(params, grads, lr_ratios, strict=True)
        ):
            self.update(
                param,
                grad,
                {key: buffers[i] for key, buffers in state.items()},
                lr_ratio,
                lr=lr,
                weight_decay=weight_decay,
                cautious_wd=cautious_wd,
                momentum=momentum,
                nesterov=nesterov,
                maximize=maximize,
                ns_steps=ns_steps,
                orthogonalization_strategy=orthogonalization_strategy,
                split_sizes=split_sizes,
                adjust_lr_fn=adjust_lr_fn,
                ns_coefficients=ns_coefficients,
                **opts,
            )


_REGISTRY: dict[str, MuonAlgorithm] = {}


_AlgorithmT = TypeVar("_AlgorithmT", bound=MuonAlgorithm)


def register_muon_algorithm(cls: type[_AlgorithmT]) -> type[_AlgorithmT]:
    """Register a :class:`MuonAlgorithm` subclass under ``cls.name``.

    Usable as a class decorator. Third-party packages can register their own
    variants and select them via ``{"params": ..., "algorithm": "<name>"}``.
    """
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{cls.__qualname__} must define a non-empty string `name`")
    name = name.lower()
    if name in ADAM_ALGORITHMS:
        raise ValueError(f"'{name}' is reserved for the Adam path")
    if name in _REGISTRY and type(_REGISTRY[name]).__qualname__ != cls.__qualname__:
        raise ValueError(f"Muon algorithm '{name}' is already registered")
    shadowed = RESERVED_GROUP_KEYS.intersection(cls.options)
    if shadowed:
        raise ValueError(
            f"{cls.__qualname__}.options shadow reserved group keys: {sorted(shadowed)}"
        )
    _REGISTRY[name] = cls()
    return cls


def get_algorithm(name: str) -> MuonAlgorithm:
    """Look up a registered algorithm by name (case-insensitive)."""
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown algorithm '{name}'. Registered Muon algorithms: "
            f"{sorted(_REGISTRY)}; 'adam', 'adamw' and 'adamc' select the Adam path."
        ) from None


def registered_algorithms() -> tuple[str, ...]:
    """Names of all registered Muon algorithms (excludes the Adam-path names)."""
    return tuple(sorted(_REGISTRY))
