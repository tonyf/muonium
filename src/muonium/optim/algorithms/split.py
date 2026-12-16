"""Shape-based LR scaling and split-block orthogonalization helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard

from muonium.orthogonalize import (
    NsCoefficients,
    OrthogonalizationStrategy,
    foreach_zeropower,
    zeropower,
)
from muonium.orthogonalize.dispatch import _reshard_replicated_to_placements

AdjustLrFn = Literal["original", "spectral_unclamped", "match_rms_adamw"]
_VALID_ADJUST_LR_FNS = frozenset({"original", "spectral_unclamped", "match_rms_adamw"})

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
) -> Tensor:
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
