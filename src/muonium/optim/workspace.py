"""Memory workspace estimation, automatic batch chunking, and wave scheduling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard

from muonium.orthogonalize import NsCoefficients, OrthogonalizationStrategy
from muonium.orthogonalize.distributed import plan_dtensor_batch_comm

from .algorithms import AdjustLrFn, MuonAlgorithm

_DEFAULT_AUTO_BATCH_BYTES = 256 * 1024 * 1024
_DEFAULT_WORKSPACE_BYTES = 128 * 1024 * 1024
# Leave room for previous reverse, current compute and next forward.
_PIPELINE_SLOTS = 3
_DEFAULT_PIPELINE_BYTES = _PIPELINE_SLOTS * 192 * 1024 * 1024


def _max_local_shape(tensor: Tensor, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Largest local extent of a (possibly reduced) input across all ranks."""
    if isinstance(tensor, DTensor) and all(
        isinstance(pl, (Shard, Replicate)) for pl in tensor.placements
    ):
        sizes = list(shape)
        mesh = tensor.device_mesh
        for axis, placement in enumerate(tensor.placements):
            if isinstance(placement, Shard):
                s = mesh.size(axis)
                if s > 1:
                    sizes[placement.dim] = (sizes[placement.dim] + s - 1) // s
        return tuple(sizes)
    return shape


def _max_local_bf16_bytes(tensor: Tensor, shape: tuple[int, ...] | None = None) -> int:
    return math.prod(_max_local_shape(tensor, shape or tuple(tensor.shape))) * 2


def _ortho_compute_bytes(
    shape: tuple[int, ...], matrices: int, fp32_input: bool = False
) -> int:
    # Retained input, normalized iterate, next iterate and two square Gram buffers.
    m, n = shape[-2:]
    input_bytes = 4 if fp32_input else 2
    return matrices * ((input_bytes + 4) * m * n + 4 * min(m, n) ** 2)


def _batch_workspace_bytes(
    sample: Tensor,
    count: int,
    shape: tuple[int, ...] | None = None,
    local: bool = False,
    fp32_input: bool = False,
) -> int:
    """Estimate peak workspace on the busiest rank, independent of rank ID."""
    resolved_shape = shape or tuple(sample.shape)
    if local:
        local_shape = _max_local_shape(sample, resolved_shape)
        return _ortho_compute_bytes(
            local_shape, count * math.prod(local_shape[:-2]), fp32_input
        )
    matrices = count * math.prod(resolved_shape[:-2])
    if isinstance(sample, DTensor) and all(
        isinstance(pl, (Shard, Replicate)) for pl in sample.placements
    ):
        has_comm, owners, total, _ = plan_dtensor_batch_comm(sample, count)
        fp32_input = fp32_input and not has_comm
        matrices = (total + owners - 1) // owners
    # Redistribution can start with a larger local stack (e.g. Replicate).
    return max(
        _ortho_compute_bytes(resolved_shape, matrices, fp32_input),
        2 * count * _max_local_bf16_bytes(sample, resolved_shape),
    )


def _align_chunk_to_mesh(
    count: int, max_chunk: int, plan: tuple[bool, int, int, bool] | None
) -> int:
    """Align chunk size to mesh ownership multiples when possible."""
    if plan is not None:
        has_comm, active_mesh_size, g_total, uniform_e = plan
        if has_comm and uniform_e and active_mesh_size > 1:
            e_loc = max(1, g_total // count)
            align = active_mesh_size // math.gcd(active_mesh_size, e_loc)
            if align > 1 and max_chunk >= align:
                aligned_max = (max_chunk // align) * align
                if count % align == 0:
                    n_chunks = (count + aligned_max - 1) // aligned_max
                    chunks_of_align = (count // align + n_chunks - 1) // n_chunks
                    return chunks_of_align * align
                return aligned_max
    n_chunks = (count + max_chunk - 1) // max_chunk
    return (count + n_chunks - 1) // n_chunks


def _resolve_batch_size(
    batch_size: int | Literal["auto"] | None,
    sample: Tensor,
    count: int,
    max_batch_bytes: int | None = None,
    max_workspace_bytes: int | None = None,
    *,
    ortho_shape: tuple[int, ...] | None = None,
    local: bool = False,
    fp32_input: bool = False,
) -> int:
    """Resolve effective foreach batch size, auto-chunking distributed DTensor batches."""
    if count <= 1:
        return count
    if isinstance(batch_size, int) and not isinstance(batch_size, bool):
        return min(count, batch_size)
    is_distributed_dtensor = isinstance(sample, DTensor) and sample.device_mesh.size() > 1
    if batch_size is None and not is_distributed_dtensor and max_workspace_bytes is None:
        return count

    budget = _DEFAULT_AUTO_BATCH_BYTES if max_batch_bytes is None else max_batch_bytes
    per_tensor_bytes = _max_local_bf16_bytes(sample, ortho_shape)

    def workspace(n: int) -> int:
        return _batch_workspace_bytes(sample, n, ortho_shape, local, fp32_input)

    limit = _DEFAULT_WORKSPACE_BYTES if max_workspace_bytes is None else max_workspace_bytes
    plan = None
    if (
        is_distributed_dtensor
        and not local
        and all(isinstance(pl, (Shard, Replicate)) for pl in sample.placements)
    ):
        plan = plan_dtensor_batch_comm(sample, count)
        if plan[0]:
            window = max_workspace_bytes or _DEFAULT_PIPELINE_BYTES
            # Preserve a whole matrix per owner even under a tight target.
            limit = min(window, max(window // _PIPELINE_SLOTS, workspace(1)))
    if fp32_input and (plan is None or not plan[0]):
        per_tensor_bytes *= 2
    max_chunk = min(count, max(1, budget // max(1, per_tensor_bytes)))
    if workspace(max_chunk) > limit:
        # Matrix ownership changes in whole units. One tensor is the minimum
        # batch even when it exceeds the target.
        low, high = 1, max_chunk
        while low < high:
            mid = (low + high + 1) // 2
            if workspace(mid) <= limit:
                low = mid
            else:
                high = mid - 1
        max_chunk = low
    if max_chunk >= count:
        return count
    return _align_chunk_to_mesh(count, max_chunk, plan)


@dataclass
class _PipelinedBatch:
    """Deferred multi-rank CUDA DTensor batch scheduled across param groups."""

    algorithm: MuonAlgorithm
    params: list[Tensor]
    grads: list[Tensor]
    state: dict[str, list[Tensor]]
    lr_ratios: list[Tensor]
    cache_key: tuple[Any, ...]
    lr: Tensor
    weight_decay: Tensor
    momentum: Tensor
    cautious_wd: bool
    nesterov: bool
    maximize: bool
    ns_steps: int
    orthogonalization_strategy: OrthogonalizationStrategy
    adjust_lr_fn: AdjustLrFn
    ns_coefficients: NsCoefficients | None
    resolved_steps: int
    resolved_eps: float
    schedule: NsCoefficients | None
    apply_wd: bool
    resolved_opts: dict[str, Any]
    mesh: Any
    has_comm: bool
    active_mesh_size: int
    g_total: int
    uniform_e: bool
    compute_bytes: int = 0
    staging_bytes: int = 0
    apply_has_collective: bool = False


def _wave_workspace_bytes(wave: list[tuple[_PipelinedBatch, int]]) -> tuple[int, int]:
    """Return the peak during orthogonalization and the staging retained during comm."""
    # Packed batches have disjoint owners. Every rank stages all the transfers.
    staging = sum(b.staging_bytes for b, _ in wave)
    return max(b.compute_bytes for b, _ in wave) + staging, staging


def _interleave_waves(
    local_waves: list[list[tuple[_PipelinedBatch, int]]],
    comm_waves: list[list[tuple[_PipelinedBatch, int]]],
) -> list[list[tuple[_PipelinedBatch, int]]]:
    if not local_waves:
        return comm_waves
    if not comm_waves:
        return local_waves
    waves: list[list[tuple[_PipelinedBatch, int]]] = []
    for i in range(max(len(local_waves), len(comm_waves))):
        if i < len(local_waves):
            waves.append(local_waves[i])
        if i < len(comm_waves):
            waves.append(comm_waves[i])
    return waves


def _build_pipelined_waves(
    batches: list[_PipelinedBatch],
    max_wave_batches: int = 8,
    *,
    workspace_limit: int | None = None,
) -> list[list[tuple[_PipelinedBatch, int]]]:
    """Group underfilled batches into rotating-owner waves and interleave local compute."""
    local_waves: list[list[tuple[_PipelinedBatch, int]]] = []
    comm_waves: list[list[tuple[_PipelinedBatch, int]]] = []
    mesh_offsets: dict[tuple[int, int], int] = {}
    open_wave: dict[tuple[int, int], tuple[list[tuple[_PipelinedBatch, int]], int]] = {}

    for b in batches:
        if not b.has_comm:
            local_waves.append([(b, 0)])
            continue
        key = (id(b.mesh), b.active_mesh_size)
        if b.uniform_e and b.g_total < b.active_mesh_size:
            offset = mesh_offsets.get(key, 0)
            cur_wave, used = open_wave.get(key, ([], 0))
            if cur_wave and (
                used + b.g_total > b.active_mesh_size
                or len(cur_wave) >= max_wave_batches
                or (
                    workspace_limit is not None
                    and _wave_workspace_bytes([*cur_wave, (b, offset)])[0] > workspace_limit
                )
            ):
                comm_waves.append(cur_wave)
                cur_wave, used = [], 0
            cur_wave.append((b, offset))
            open_wave[key] = (cur_wave, used + b.g_total)
            mesh_offsets[key] = (offset + b.g_total) % b.active_mesh_size
        elif b.uniform_e and b.g_total % b.active_mesh_size != 0:
            if key in open_wave:
                comm_waves.append(open_wave.pop(key)[0])
            offset = mesh_offsets.get(key, 0)
            comm_waves.append([(b, offset)])
            mesh_offsets[key] = (offset + b.g_total) % b.active_mesh_size
        else:
            if key in open_wave:
                comm_waves.append(open_wave.pop(key)[0])
            comm_waves.append([(b, 0)])

    for cur_wave, _ in open_wave.values():
        comm_waves.append(cur_wave)
    return _interleave_waves(local_waves, comm_waves)
