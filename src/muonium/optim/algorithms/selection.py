"""Optional compact orthogonalization and additive FP32 error feedback.

These functions replace the update stages only for groups that opt in. They
share the optimizer's batching, compilation and distributed owner pipeline.
"""

import math
from typing import Any, Literal, NamedTuple, cast

import torch
import torch.distributed._functional_collectives as funcol
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard

from muonium.kernels.selection import (
    selection_apply_,
    selection_energies,
    selection_neuron_,
    selection_pack_,
    selection_read,
    selection_score_,
)
from muonium.orthogonalize import NsCoefficients, OrthogonalizationStrategy
from muonium.orthogonalize.orthogonalize import (
    _FP16_STRATEGIES,
    _contiguous_stride,
    plan_dtensor_batch_comm,
)

from .base import MuonAlgorithm, PackedDTensorBatch, _bf16_rounding_barrier, orthogonalize_batch
from .dimuon import Dimuon, _conditioner, _dimuon_conditioners, _rank_normalize
from .hyperball import MuonHyperball, _hyperball_step, _matrix_sum
from .muon import MuonBaseline, MuonC


def validate_options(group: dict, algorithm: MuonAlgorithm, opts: dict) -> None:
    fraction, align = opts["select_fraction"], opts["select_align"]
    if type(align) is not int or align < 1:
        raise ValueError("select_align must be a positive integer")
    for name, choices in (
        ("select_method", ("topk", "cyclic", "random")),
        ("select_dim", ("auto", "row", "col")),
        ("select_scope", ("local", "global")),
        ("select_wd_scope", ("all", "selected")),
    ):
        if opts[name] not in choices:
            raise ValueError(f"{name} must be one of {choices}")
    if fraction is None:
        return
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("select_fraction must be None or a number in (0, 1]")
    if algorithm.name not in ("muon", "muonc", "normuon", "muonh", "normuonh", "dimuon"):
        raise ValueError(f"select_fraction is incompatible with {algorithm.name}")
    if group.get("split_sizes") is not None:
        raise ValueError("select_fraction cannot be combined with split_sizes")
    for p in group["params"]:
        if isinstance(p, DTensor) and not all(
            isinstance(pl, (Shard, Replicate)) for pl in p.placements
        ):
            raise ValueError("select_fraction requires Shard or Replicate placements")


def _local(x: Tensor) -> Tensor:
    return x.to_local() if isinstance(x, DTensor) else x


def _shards(x: Tensor, dim: int) -> tuple[int, ...]:
    if not isinstance(x, DTensor):
        return ()
    return tuple(
        axis
        for axis, p in enumerate(x.placements)
        if isinstance(p, Shard)
        and p.dim % x.ndim == dim % x.ndim
        and x.device_mesh.size(axis) > 1
    )


def requires_post_reduce(algorithm: MuonAlgorithm, x: DTensor) -> bool:
    """Joint NorMuon, Hyperball and Dimuon need full-matrix statistics."""
    return not isinstance(algorithm, MuonBaseline) and bool(_shards(x, -2) or _shards(x, -1))


def _reduce(v: Tensor, x: Tensor, dim: int, op: str = "sum") -> Tensor:
    """Reduce partial scores/statistics across the sharded reduction dimension."""
    if isinstance(x, DTensor):
        for axis in _shards(x, dim):
            v = funcol.wait_tensor(funcol.all_reduce(v, op, x.device_mesh.get_group(axis)))
    return v


def axis_for(x: Tensor, select_dim: Literal["auto", "row", "col"]) -> int:
    if select_dim == "auto":
        if isinstance(x, DTensor) and any(
            isinstance(p, Shard) and p.dim % x.ndim == 0 for p in x.placements
        ):
            return -2
        return -2 if x.shape[-2] <= x.shape[-1] else -1
    return -2 if select_dim == "row" else -1


def _count(size: int, fraction: float, align: int) -> int:
    return min(size, max(1, math.ceil(size * fraction / align)) * align)


def selected_shape(
    x: Tensor,
    select_dim: Literal["row", "col", "auto"],
    select_fraction: float,
    select_align: int,
    **opts: Any,
) -> tuple[int, ...]:
    """Global shape after selecting the same quota on each matrix shard.

    Keep the original shape on a full selection. Otherwise short trailing
    shards pad their compact slots with zeros for collective compatibility.
    """
    dim = axis_for(x, select_dim)
    shards = 1
    if isinstance(x, DTensor):
        for axis in _shards(x, dim):
            shards *= x.device_mesh.size(axis)
    shape = list(x.shape)
    capacity = (shape[dim] + shards - 1) // shards
    shape[dim] = min(shape[dim], shards * _count(capacity, select_fraction, select_align))
    return tuple(shape)


def _cyclic_indices(step: Tensor, size: int, r: int, leading: tuple[int, ...]) -> Tensor:
    # Only the reference and strided paths need explicit cyclic indices.
    window = torch.arange(r, device=step.device) + (step.long() - 1) * r
    return (window % size).expand(*leading, r).contiguous()


def _random_indices(
    steps: list[Tensor], seeds: list[Tensor], size: int, r: int, leading: tuple[int, ...]
) -> Tensor:
    # Stateless integer permutation. TP peers agree even with unrelated RNG
    # calls. Batch all keys to avoid a separate top-k launch per parameter.
    offsets = torch.stack(steps).long() * 0x9E3779B9 + torch.stack(seeds) * 0x85EBCA6B
    keys = torch.arange(math.prod(leading) * size, device=offsets.device)
    keys = (keys + offsets[:, None]) & 0xFFFFFFFF
    keys = ((keys ^ (keys >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    keys = ((keys ^ (keys >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    keys = (keys ^ (keys >> 16)).view(len(steps), *leading, size)
    return keys.topk(r, dim=-1, sorted=False).indices


def _expand(index: Tensor, dim: int, shape: tuple[int, ...]) -> Tensor:
    return index.unsqueeze(-2 if dim == -1 else -1).expand(shape)


def _inverse(index: Tensor, size: int) -> Tensor:
    # Streaming the whole matrix needs a compact slot, or -1, for each vector.
    slots = torch.arange(index.shape[-1], device=index.device).expand_as(index)
    return index.new_full((*index.shape[:-1], size), -1).scatter_(-1, index, slots)


class _Selection(NamedTuple):
    """Metadata retained across redistribution, without the packed matrix."""

    indices: list[Tensor | None]
    steps: list[Tensor | None]
    dim: int
    count: int
    matrix_shape: tuple[int, int]
    joint: bool
    reference: bool
    rates: list[Tensor]
    conditioners: tuple[Tensor, Tensor] | None


def _read(
    x: Tensor, dim: int, r: int, index: Tensor | None, step: Tensor | None, reference: bool
) -> Tensor:
    if step is None and index is None:
        return x.float()
    if not reference and x.is_cuda and x.is_contiguous() and x.numel():
        return selection_read(x, index, step, r, dim == -1)
    if step is not None:
        index = _cyclic_indices(step, x.size(dim), r, x.shape[:-2])
    assert index is not None
    shape = list(x.shape)
    shape[dim] = r
    return x.gather(dim, _expand(index, dim, tuple(shape))).float()


def _conditioners(
    old: Tensor, original: Tensor, joint: bool, damping: float | Tensor
) -> tuple[Tensor, Tensor]:
    if old.is_cuda and old.numel():
        rows, cols = selection_energies(old.contiguous())
    elif not joint and old.numel():
        return _dimuon_conditioners(old, damping)
    else:
        energy = old.square()
        rows, cols = energy.sum(-1, keepdim=True), energy.sum(-2, keepdim=True)

    def along(values: Tensor, dim: int, other: int) -> Tensor:
        if joint:
            values = _reduce(values, original, other)
        # The last participant can own an empty shard. It must contribute a
        # zero peak to the same reductions as every other participant.
        peak = (
            values.amax(dim, keepdim=True)
            if values.size(dim)
            else values.sum(dim, keepdim=True)
        )
        if joint:
            peak = _reduce(peak, original, dim, "max")
        return _conditioner(values, dim, damping, peak=peak)

    return along(rows, -2, -1), along(cols, -1, -2)


def _choose(
    bufs: list[Tensor],
    grads: list[Tensor],
    state: dict[str, list[Tensor]],
    original: Tensor,
    dim: int,
    r: int,
    method: str,
    joint: bool,
    maximize: bool,
    fused: bool,
    dimuon: bool,
) -> tuple[list[Tensor | None], list[Tensor | None], bool]:
    """Return compact indices, arithmetic windows and whether scores wrote momentum."""
    indices: list[Tensor | None] = [None] * len(bufs)
    steps: list[Tensor | None] = [None] * len(bufs)
    size = grads[0].size(dim)
    if r == size:
        return indices, steps, False
    leading = grads[0].shape[:-2]
    if method == "cyclic":
        if fused:
            steps = list(state["step"])
        else:
            indices = [_cyclic_indices(t, size, r, leading) for t in state["step"]]
        return indices, steps, False
    if method == "random":
        choice = _random_indices(state["step"], state["selection_seed"], size, r, leading)
        return list(choice.unbind(0)), steps, False

    other = -2 if dim == -1 else -1
    if fused:
        scores = torch.stack(
            [
                selection_score_(b, g, dim == -1, maximize, not dimuon)
                for b, g in zip(bufs, grads, strict=True)
            ]
        )
    else:
        scores = torch.stack(
            [
                b.add(g.float(), alpha=-1 if maximize else 1).square().sum(other)
                for b, g in zip(bufs, grads, strict=True)
            ]
        )
    if joint:
        scores = _reduce(scores, original, other)
    choice = scores.topk(r, dim=-1, sorted=False).indices
    return list(choice.unbind(0)), steps, fused and not dimuon


def _pack_selected_batch(
    bufs: list[Tensor],
    gs: list[Tensor],
    indices: list[Tensor | None],
    steps: list[Tensor | None],
    *,
    shape: list[int],
    size: int,
    dim: int,
    col: bool,
    momentum: Tensor,
    maximize: bool,
    fused: bool,
    accumulated: bool,
    dtype: torch.dtype,
) -> Tensor:
    packed = gs[0].new_empty((len(gs), *shape), dtype=dtype)
    for i, (b, g) in enumerate(zip(bufs, gs, strict=True)):
        index = indices[i]
        if fused:
            slots = _inverse(index, size) if not accumulated and index is not None else index
            selection_pack_(
                b,
                None if accumulated else g,
                packed,
                slots,
                steps[i],
                momentum,
                col,
                maximize,
                i,
            )
            continue
        b.add_(g.float(), alpha=-1 if maximize else 1)
        if index is None:
            packed[i].copy_(b)
            b.mul_(momentum)
        else:
            ix = _expand(index, dim, tuple(shape))
            signal = b.gather(dim, ix)
            packed[i].copy_(signal)
            b.scatter_(dim, ix, signal * momentum)
    return packed


def prepare_ortho(
    algorithm: MuonAlgorithm,
    params: list[Tensor],
    grads: list[Tensor],
    state: dict[str, list[Tensor]],
    lr_ratios: list[Tensor],
    *,
    lr: Tensor,
    momentum: float | Tensor,
    maximize: bool,
    select_dim: Literal["auto", "row", "col"],
    select_fraction: float,
    select_method: Literal["topk", "cyclic", "random"],
    select_align: int,
    select_scope: Literal["local", "global"],
    dimuon_damping: float | Tensor = 1e-4,
    fp16: bool = False,
    reference: bool = False,
    **opts: Any,
) -> tuple[Tensor | PackedDTensorBatch, _Selection]:
    original = grads[0]
    dim = axis_for(original, select_dim)
    col = dim == -1
    dimuon = isinstance(algorithm, Dimuon)
    joint = isinstance(original, DTensor) and select_scope == "global"
    gs = [_local(g) for g in grads]
    bufs = [_local(b) for b in state["momentum_buffer"]]
    sample = gs[0]
    # Optimizer.load_state_dict matches parameters by position. An incompatible
    # checkpoint (or a changed selection axis) must not give the indexed
    # kernels a shorter allocation than the gradient's shape implies.
    if any(b.shape != sample.shape for b in bufs):
        raise ValueError("selection requires matching gradient and momentum_buffer shapes")
    if "variance_neuron" in state:
        expected = list(sample.shape)
        expected[-2 if col else -1] = 1
        if any(_local(v).shape != tuple(expected) for v in state["variance_neuron"]):
            raise ValueError("variance_neuron shape is incompatible with select_dim")
    size = sample.shape[dim]
    target = _count(size, select_fraction, select_align)
    global_shape = selected_shape(original, select_dim, select_fraction, select_align)
    if joint and isinstance(original, DTensor):
        target = global_shape[dim]
        coord = original.device_mesh.get_coordinate()
        assert coord is not None
        for axis in _shards(original, dim):
            target = Shard.local_shard_size_and_offset(
                target, original.device_mesh.size(axis), coord[axis]
            )[0]
    r = min(size, target)
    shape = list(sample.shape)
    shape[dim] = r
    fused = (
        not reference
        and sample.is_cuda
        and sample.numel() > 0
        and all(t.is_contiguous() for t in gs + bufs)
    )
    transfers = (
        joint
        and isinstance(original, DTensor)
        and plan_dtensor_batch_comm(original, len(gs))[0]
    )
    dtype = torch.float32 if fp16 and not transfers else torch.bfloat16
    indices, steps, accumulated = _choose(
        bufs, gs, state, original, dim, r, select_method, joint, maximize, fused, dimuon
    )
    conditioners = None
    if dimuon:
        # Score the new signal but condition it using the previous feedback,
        # before adding this gradient. Only the compact history is read.
        old = torch.stack(
            [_read(b, dim, r, indices[i], steps[i], reference) for i, b in enumerate(bufs)]
        )
        conditioners = _conditioners(old, original, joint, dimuon_damping)

    if not isinstance(momentum, Tensor):
        momentum = sample.new_tensor(momentum, dtype=torch.float32)
    packed = _pack_selected_batch(
        bufs,
        gs,
        indices,
        steps,
        shape=shape,
        size=size,
        dim=dim,
        col=col,
        momentum=momentum,
        maximize=maximize,
        fused=fused,
        accumulated=accumulated,
        dtype=torch.float32 if dimuon else dtype,
    )

    if conditioners is not None:
        left, right = conditioners
        packed = (left * packed * right).to(dtype)
    if dtype == torch.bfloat16 and (not fused or dimuon):
        packed = _bf16_rounding_barrier(packed)
    matrix = global_shape if joint else shape
    ctx = _Selection(
        indices,
        steps,
        dim,
        r,
        (matrix[-2], matrix[-1]),
        joint,
        reference,
        [lr] * len(gs)
        if dimuon or isinstance(algorithm, MuonHyperball)
        else list(torch._foreach_mul(lr_ratios, lr)),
        conditioners,
    )
    if joint and isinstance(original, DTensor):
        if target > r:
            padding = (0, target - r) if col else (0, 0, 0, target - r)
            packed = torch.nn.functional.pad(packed, padding)
        reduced = [
            DTensor.from_local(
                t,
                original.device_mesh,
                original.placements,
                shape=torch.Size(global_shape),
                stride=_contiguous_stride(global_shape),
                run_check=False,
            )
            for t in packed.unbind(0)
        ]
        return PackedDTensorBatch(reduced, packed), ctx
    return packed, ctx


def _neuron_scales(
    updates: list[Tensor],
    variances: list[Tensor],
    original: Tensor,
    ctx: _Selection,
    beta2: float | Tensor,
    preserve_norm: bool,
) -> Tensor:
    """Apply NorMuon along the selected axis, including partial TP vectors."""
    col = ctx.dim == -1
    other = -2 if col else -1
    split = ctx.joint and bool(_shards(original, other))
    length = max(1, ctx.matrix_shape[other])
    inputs = [u.mT for u in updates] if col else updates
    if split:
        partial = torch.stack([u.float().square().sum(-1, keepdim=True) for u in inputs])
        inputs = list(_reduce(partial, original, other).unbind(0))
    if not isinstance(beta2, Tensor):
        beta2 = inputs[0].new_tensor(beta2, dtype=torch.float32)
    stats = []
    for u, v, index, step in zip(inputs, variances, ctx.indices, ctx.steps, strict=True):
        v = _local(v).mT if col else _local(v)
        if not ctx.reference and u.is_cuda and u.numel() and v.is_contiguous():
            stats.append(
                selection_neuron_(u.contiguous(), v, index, step, length, split, beta2)
            )
            continue
        if step is not None:
            index = _cyclic_indices(step, v.size(-2), u.size(-2), v.shape[:-2])
        sums = u if split else u.float().square().sum(-1, keepdim=True)
        old = v if index is None else v.gather(-2, index.unsqueeze(-1))
        new = torch.lerp(old, sums / length, 1 - beta2)
        if index is None:
            v.copy_(new)
        else:
            v.scatter_(-2, index.unsqueeze(-1), new)
        inv = (new.sqrt() + 1e-8).reciprocal()
        stats.append(torch.cat([sums, sums * inv.square(), inv], -1).mT)
    stacked = torch.stack(stats)
    scale = stacked[..., 2, :]
    if preserve_norm:
        norms = stacked[..., :2, :].sum(-1)
        if ctx.joint:
            norms = _reduce(norms, original, ctx.dim)
        scale = scale * (norms[..., :1] / norms[..., 1:].clamp_min(1e-16)).sqrt()
    return scale.unsqueeze(other).contiguous()


def _matrix_totals(stats: Tensor, original: Tensor, joint: bool) -> Tensor:
    if joint:
        stats = _reduce(_reduce(stats, original, -2), original, -1)
    return stats


def _project(
    params: list[Tensor],
    updates: list[Tensor],
    scales: Tensor | None,
    original: Tensor,
    ctx: _Selection,
    lr: Tensor,
) -> list[Tensor]:
    """Project each selected slice to its old radius, preserving the rest exactly."""
    old = [
        _read(p, ctx.dim, ctx.count, ctx.indices[i], ctx.steps[i], ctx.reference)
        for i, p in enumerate(params)
    ]
    directions = [
        u.float() if scales is None else u.float() * scales[i] for i, u in enumerate(updates)
    ]
    if not ctx.joint:
        return [_hyperball_step(p, u, lr) for p, u in zip(old, directions, strict=True)]
    partial = torch.stack(
        [
            torch.stack([_matrix_sum(p * p), _matrix_sum(u * u), _matrix_sum(p * u)])
            for p, u in zip(old, directions, strict=True)
        ]
    )
    stats = _matrix_totals(partial, original, True)
    return [
        _hyperball_step(p, u, lr, stats=stats[i].unbind(0))
        for i, (p, u) in enumerate(zip(old, directions, strict=True))
    ]


def _apply_single_selected(
    p: Tensor,
    u: Tensor,
    *,
    index: Tensor | None,
    step: Tensor | None,
    scale: Tensor | None,
    rate: Tensor,
    wd: float | Tensor | None,
    dim: int,
    r: int,
    dense: bool,
    cautious_wd: bool,
    hyperball: bool,
    reference: bool,
) -> None:
    size = p.size(dim)
    if not reference and p.is_cuda and p.is_contiguous() and p.numel():
        slots = _inverse(index, size) if dense and index is not None else index
        selection_apply_(
            p,
            u.contiguous(),
            slots,
            step,
            scale,
            rate,
            wd,
            dim == -1,
            dense,
            cautious_wd,
            hyperball,
        )
        return
    if step is not None:
        index = _cyclic_indices(step, size, r, p.shape[:-2])
    ix = _expand(index, dim, u.shape) if index is not None else None
    if hyperball:
        value = u.to(p.dtype)
    else:
        old = (p if ix is None else p.gather(dim, ix)).float()
        direction = u.float()
        if scale is not None:
            direction = direction * scale
        delta = rate * direction
        if wd is not None:
            decay = wd * old
            if cautious_wd:
                decay = decay * (direction * old > 0)
            delta = delta + decay
            if dense and ix is not None:
                p.mul_(1 - wd)
        value = (old - delta).to(p.dtype)
    if ix is None:
        p.copy_(value)
    else:
        p.scatter_(dim, ix, value)


def apply_ortho(
    algorithm: MuonAlgorithm,
    params: list[Tensor],
    ortho_outputs: list[Tensor],
    state: dict[str, list[Tensor]],
    ctx: _Selection,
    *,
    lr: Tensor,
    weight_decay: float | Tensor,
    cautious_wd: bool,
    apply_wd: bool | None = None,
    select_wd_scope: Literal["all", "selected"],
    muon_beta2: float | Tensor = 0.95,
    **opts: Any,
) -> None:
    dim, r = ctx.dim, ctx.count
    hyperball = isinstance(algorithm, MuonHyperball)
    if apply_wd is None:
        apply_wd = isinstance(weight_decay, Tensor) or weight_decay != 0
    wd = lr * weight_decay if apply_wd and not hyperball else None
    if wd is not None and isinstance(algorithm, MuonC):
        wd = wd * algorithm.weight_decay_scale(lr, **opts)
    dense = wd is not None and not cautious_wd and select_wd_scope == "all"
    buffers = state["momentum_buffer"]
    original = buffers[0]
    ps = [_local(p).reshape(_local(b).shape) for p, b in zip(params, buffers, strict=True)]
    updates = [_local(u).narrow(dim, 0, r) for u in ortho_outputs]
    scales = None
    if "variance_neuron" in state:
        scales = _neuron_scales(
            updates, state["variance_neuron"], original, ctx, muon_beta2, not hyperball
        )
    if hyperball:
        updates = _project(ps, updates, scales, original, ctx, lr)
        scales = None
    elif ctx.conditioners is not None:
        left, right = ctx.conditioners
        direction = left * torch.stack(updates).float() * right
        total = _matrix_totals(_matrix_sum(direction.square()), original, ctx.joint)
        updates = list(_rank_normalize(direction, min(ctx.matrix_shape), total).unbind(0))

    for i, (p, u) in enumerate(zip(ps, updates, strict=True)):
        _apply_single_selected(
            p,
            u,
            index=ctx.indices[i],
            step=ctx.steps[i],
            scale=scales[i] if scales is not None else None,
            rate=ctx.rates[i],
            wd=wd,
            dim=dim,
            r=r,
            dense=dense,
            cautious_wd=cautious_wd,
            hyperball=hyperball,
            reference=ctx.reference,
        )
        p_orig = _local(params[i])
        if p_orig.shape != p.shape and not p_orig.is_contiguous():
            p_orig.copy_(p.view_as(p_orig))


def foreach_update(
    algorithm: MuonAlgorithm,
    params: list[Tensor],
    grads: list[Tensor],
    state: dict[str, list[Tensor]],
    lr_ratios: list[Tensor],
    *,
    ns_steps: int,
    orthogonalization_strategy: OrthogonalizationStrategy,
    ns_coefficients: NsCoefficients | None = None,
    reference: bool = False,
    **opts: Any,
) -> None:
    packed, ctx = prepare_ortho(
        algorithm,
        params,
        grads,
        state,
        lr_ratios,
        reference=reference,
        fp16=orthogonalization_strategy in _FP16_STRATEGIES,
        **opts,
    )
    if isinstance(packed, Tensor) and packed.numel() == 0:
        return
    outputs = orthogonalize_batch(
        cast(list[Tensor], packed.tensors)
        if isinstance(packed, PackedDTensorBatch)
        else packed,
        ns_steps=ns_steps,
        strategy=orthogonalization_strategy,
        ns_coefficients=ns_coefficients,
    )
    apply_ortho(algorithm, params, outputs, state, ctx, **opts)


def update(
    algorithm: MuonAlgorithm,
    param: Tensor,
    grad: Tensor,
    state: dict[str, Tensor],
    lr_ratio: Tensor,
    **opts: Any,
) -> None:
    # Per-parameter PyTorch gather/scatter reference. Both CUDA drivers
    # share the FP32 Dimuon reduction order before the low-precision polar map.
    foreach_update(
        algorithm,
        [param],
        [grad],
        {k: [v] for k, v in state.items()},
        [lr_ratio],
        reference=True,
        **opts,
    )
