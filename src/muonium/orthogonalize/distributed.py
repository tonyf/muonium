"""Multi-axis all_to_all DTensor orthogonalization and async pipeline handles."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.distributed._functional_collectives as funcol
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard

from .dispatch import (
    _FP16_STRATEGIES,
    NsCoefficients,
    OrthogonalizationStrategy,
    _contiguous_stride,
    _run_orthogonalize,
    get_dtensor_metadata,
)


def _pad_and_roll_dim0(X: Tensor, g_pad: int, lead: int) -> Tensor:
    """Pad dim 0 to ``g_pad`` and shift entries by ``lead`` (wrapping modulo ``g_pad``)."""
    G, M_cur, N_cur = X.shape
    if g_pad == G and lead == 0:
        return X
    if lead == 0:
        return torch.cat([X, X.new_zeros((g_pad - G, M_cur, N_cur))], dim=0)
    if lead + G <= g_pad:
        parts = [X.new_zeros((lead, M_cur, N_cur)), X]
        tail = g_pad - lead - G
        if tail > 0:
            parts.append(X.new_zeros((tail, M_cur, N_cur)))
        return torch.cat(parts, dim=0)
    first = g_pad - lead
    wrap = G - first
    parts = [X[first:]]
    if lead - wrap > 0:
        parts.append(X.new_zeros((lead - wrap, M_cur, N_cur)))
    parts.append(X[:first])
    return torch.cat(parts, dim=0)


def _unroll_and_unpad_dim0(U: Tensor, g_prev: int, lead: int) -> Tensor:
    """Inverse of ``_pad_and_roll_dim0``: unshift by ``lead`` and slice to ``g_prev``."""
    g_pad = U.shape[0]
    if lead == 0:
        return U[:g_prev] if g_pad > g_prev else U
    if lead + g_prev <= g_pad:
        return U[lead : lead + g_prev]
    first = g_pad - lead
    wrap = g_prev - first
    return torch.cat([U[lead:], U[:wrap]], dim=0)


def _all_to_all_forward_start(
    X: Tensor,
    mat_dim: int,
    shard_sizes: list[int],
    rank_coord: int,
    shift: int,
    group: Any,
) -> tuple[Tensor, tuple[Any, ...]]:
    """Launch async ``all_to_all_single`` swapping dim 0 with sharded ``mat_dim``."""
    s = len(shard_sizes)
    G, M_cur, N_cur = X.shape
    G_next = (G + s - 1) // s
    G_pad = G_next * s
    lead = (shift % s) * G_next
    X = _pad_and_roll_dim0(X, G_pad, lead)

    if all(sz == shard_sizes[0] for sz in shard_sizes):
        async_recv = funcol.all_to_all_single(X.contiguous(), None, None, group)
        return async_recv, (True, mat_dim, s, G_next, M_cur, N_cur, None, None)

    d_other = N_cur if mat_dim == 1 else M_cur
    d_loc = shard_sizes[rank_coord]
    send = X.contiguous().reshape(-1)
    in_splits = [G_next * d_loc * d_other] * s
    out_splits = [G_next * sz * d_other for sz in shard_sizes]
    async_recv = funcol.all_to_all_single(send, out_splits, in_splits, group)
    return async_recv, (False, mat_dim, s, G_next, M_cur, N_cur, out_splits, shard_sizes)


def _all_to_all_forward_finish(async_recv: Tensor, meta: tuple[Any, ...]) -> Tensor:
    """Complete async forward ``all_to_all_single`` and assemble full matrix dim."""
    is_even, mat_dim, s, G_next, M_cur, N_cur, out_splits, shard_sizes = meta
    recv = funcol.wait_tensor(async_recv)
    if is_even:
        recv = recv.view(s, G_next, M_cur, N_cur)
        if mat_dim == 1:
            return recv.transpose(0, 1).contiguous().view(G_next, s * M_cur, N_cur)
        return recv.permute(1, 2, 0, 3).contiguous().view(G_next, M_cur, s * N_cur)

    chunks = recv.split(out_splits, dim=0)
    if mat_dim == 1:
        return torch.cat(
            [c.view(G_next, sz, N_cur) for c, sz in zip(chunks, shard_sizes, strict=True)],
            dim=1,
        )
    return torch.cat(
        [c.view(G_next, M_cur, sz) for c, sz in zip(chunks, shard_sizes, strict=True)],
        dim=2,
    )


def _all_to_all_reverse_start(
    U: Tensor,
    mat_dim: int,
    shard_sizes: list[int],
    rank_coord: int,
    g_prev: int,
    shift: int,
    group: Any,
) -> tuple[Tensor, tuple[Any, ...]]:
    """Launch async reverse ``all_to_all_single`` resharding ``mat_dim`` into dim 0."""
    s = len(shard_sizes)
    G_next, M_after, N_after = U.shape
    lead = (shift % s) * G_next

    if all(sz == shard_sizes[0] for sz in shard_sizes):
        d_loc = shard_sizes[0]
        # unflatten avoids .view() on non-contiguous .mT outputs from orthogonalization.
        if mat_dim == 1:
            send = (
                U.unflatten(1, (s, d_loc))
                .transpose(0, 1)
                .contiguous()
                .view(s * G_next, d_loc, N_after)
            )
        else:
            send = (
                U.unflatten(2, (s, d_loc))
                .permute(2, 0, 1, 3)
                .contiguous()
                .view(s * G_next, M_after, d_loc)
            )
        async_recv = funcol.all_to_all_single(send, None, None, group)
        return async_recv, (True, g_prev, lead, s * G_next, 0, 0)

    d_other = N_after if mat_dim == 1 else M_after
    d_loc = shard_sizes[rank_coord]
    chunks = U.split(shard_sizes, dim=mat_dim)
    send = torch.cat([c.contiguous().reshape(-1) for c in chunks], dim=0)
    in_splits = [G_next * sz * d_other for sz in shard_sizes]
    out_splits = [G_next * d_loc * d_other] * s
    async_recv = funcol.all_to_all_single(send, out_splits, in_splits, group)
    m_before = d_loc if mat_dim == 1 else M_after
    n_before = d_loc if mat_dim == 2 else N_after
    return async_recv, (False, g_prev, lead, s * G_next, m_before, n_before)


def _all_to_all_reverse_finish(async_recv: Tensor, meta: tuple[Any, ...]) -> Tensor:
    """Complete async reverse ``all_to_all_single`` and unshift/unpad dim 0."""
    is_even, g_prev, lead, g_pad, m_before, n_before = meta
    recv = funcol.wait_tensor(async_recv)
    out = recv if is_even else recv.view(g_pad, m_before, n_before)
    return _unroll_and_unpad_dim0(out, g_prev, lead)


def plan_dtensor_batch_comm(tensor: DTensor, batch_size: int) -> tuple[bool, int, int, bool]:
    """Return ``(has_comm, active_mesh_size, g_total, uniform_e)`` without GPU work."""
    ndim = tensor.ndim
    mesh = tensor.device_mesh
    placements = tensor.placements
    cur_shape = list(tensor.shape)
    uniform_e = True
    for a, p in enumerate(placements):
        if isinstance(p, Shard):
            d = p.dim + ndim if p.dim < 0 else p.dim
            if d < ndim - 2:
                s = mesh.size(a)
                if cur_shape[d] % s != 0:
                    uniform_e = False
                cur_shape[d] = (cur_shape[d] + s - 1) // s
    e_loc = math.prod(cur_shape[:-2]) if ndim > 2 else 1
    g_total = batch_size * e_loc

    active_mesh_size = 1
    g_cur = g_total
    for a, p in enumerate(placements):
        s = mesh.size(a)
        if s > 1 and p.is_replicate() and g_cur > 1:
            active_mesh_size *= s
            g_cur = (g_cur + s - 1) // s
    for a in reversed(range(mesh.ndim)):
        p = placements[a]
        s = mesh.size(a)
        if s > 1 and isinstance(p, Shard):
            d = p.dim + ndim if p.dim < 0 else p.dim
            if d >= ndim - 2:
                active_mesh_size *= s
    return active_mesh_size > 1, active_mesh_size, g_total, uniform_e


@dataclass
class _AsyncOrthoHandle:
    """In-flight multi-axis orthogonalization state across async comm/compute phases."""

    fallback: bool = False
    gs: list[DTensor] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    mesh: Any = None
    placements: tuple[Any, ...] = ()
    global_shape: torch.Size = field(default_factory=lambda: torch.Size(()))
    local_shape: tuple[int, ...] = ()
    B: int = 0
    X: Tensor | None = None
    U: Tensor | None = None
    g_cur: int = 0
    valid_count: int = 0
    total_active_axes: int = 0
    reverse_ops: list[tuple[Any, ...]] = field(default_factory=list)
    pending_fwd: tuple[Tensor, tuple[Any, ...]] | None = None
    pending_rev: tuple[Any, ...] | None = None
    remaining_rev_ops: list[tuple[Any, ...]] = field(default_factory=list)
    fallback_result: list[DTensor] = field(default_factory=list)


def _count_active_axes(mesh: Any, placements: tuple[Any, ...], g_cur: int, ndim: int) -> int:
    g_plan = g_cur
    total_active_axes = 0
    for a, p in enumerate(placements):
        s = mesh.size(a)
        if s > 1 and p.is_replicate() and g_plan > 1:
            total_active_axes += 1
            g_plan = (g_plan + s - 1) // s
    for a in reversed(range(mesh.ndim)):
        p = placements[a]
        s = mesh.size(a)
        if s > 1 and isinstance(p, Shard):
            d = p.dim + ndim if p.dim < 0 else p.dim
            if d >= ndim - 2:
                total_active_axes += 1
    return total_active_axes


def _slice_replicate_axes(
    X: Tensor,
    mesh: Any,
    placements: tuple[Any, ...],
    coord: list[int],
    g_cur: int,
    valid_count: int,
    rem_offset: int,
    reverse_ops: list[tuple[Any, ...]],
) -> tuple[Tensor, int, int, int]:
    """Slice dim 0 locally across Replicate() mesh axes (zero forward comm)."""
    for a, p in enumerate(placements):
        s = mesh.size(a)
        if s <= 1 or not p.is_replicate() or g_cur <= 1 or valid_count == 0:
            continue
        r = coord[a]
        shift = (rem_offset % s) if (g_cur % s != 0) else 0
        rem_offset = (rem_offset // s) + (1 if shift > 0 and r < shift else 0)
        chunk = (g_cur + s - 1) // s
        src_chunk = (r - shift) % s
        start = src_chunk * chunk
        end = min(start + chunk, g_cur)
        if start >= g_cur:
            X = X.new_zeros((chunk, X.shape[1], X.shape[2]))
        elif end - start < chunk:
            pad = X.new_zeros((chunk - (end - start), X.shape[1], X.shape[2]))
            X = torch.cat([X[start:end], pad], dim=0)
        else:
            X = X[start:end]
        reverse_ops.append(("replicate", a, g_cur, shift * chunk))
        valid_count = max(0, min(valid_count - start, chunk))
        g_cur = chunk
    return X, g_cur, valid_count, rem_offset


def _exchange_shard_axes(
    X: Tensor,
    mesh: Any,
    placements: tuple[Any, ...],
    coord: list[int],
    axis_shard_sizes: dict[int, list[int]],
    ndim: int,
    g_cur: int,
    valid_count: int,
    rem_offset: int,
    reverse_ops: list[tuple[Any, ...]],
) -> tuple[Tensor | None, tuple[Tensor, tuple[Any, ...]] | None, int, int]:
    """Run all_to_all exchanges across matrix-dim Shard(d) axes in descending order."""
    active_shard_axes: list[tuple[int, int, list[int], int, int]] = []
    for a in reversed(range(mesh.ndim)):
        p = placements[a]
        s = mesh.size(a)
        if s <= 1 or not isinstance(p, Shard):
            continue
        d = p.dim + ndim if p.dim < 0 else p.dim
        if d < ndim - 2:
            continue
        mat_dim = 1 if d == ndim - 2 else 2
        active_shard_axes.append((a, mat_dim, axis_shard_sizes[a], s, coord[a]))

    pending_fwd: tuple[Tensor, tuple[Any, ...]] | None = None
    X_out: Tensor | None = X
    for idx, (a, mat_dim, shard_sizes, s, r) in enumerate(active_shard_axes):
        if valid_count == 0:
            break
        assert X_out is not None
        shift = (rem_offset % s) if (g_cur % s != 0) else 0
        rem_offset = (rem_offset // s) + (1 if shift > 0 and r < shift else 0)
        g_prev = g_cur
        g_next = (g_cur + s - 1) // s
        src_chunk = (r - shift) % s
        next_valid = max(0, min(valid_count - src_chunk * g_next, g_next))
        reverse_ops.append(("shard", a, mat_dim, shard_sizes, r, g_prev, shift))

        started = _all_to_all_forward_start(
            X_out, mat_dim, shard_sizes, r, shift, mesh.get_group(a)
        )
        if idx == len(active_shard_axes) - 1:
            pending_fwd = started
            X_out = None
        else:
            X_out = _all_to_all_forward_finish(*started)
        valid_count = next_valid
        g_cur = g_next
    return X_out, pending_fwd, g_cur, valid_count


def start_forward_ortho(
    Gs: list[DTensor],
    *,
    owner_offset: int = 0,
    packed: Tensor | None = None,
    strategy: OrthogonalizationStrategy = "newton_schulz",
) -> _AsyncOrthoHandle:
    """Launch the forward redistribution, accepting a prepacked local BF16 batch.

    When packed is provided Gs supplies layout metadata only. Fallback must
    redistribute the prepared updates as well, never the original gradients.
    """
    metadata = get_dtensor_metadata(Gs)
    mesh = metadata["device_mesh"]
    placements = metadata["placements"]
    global_shape = metadata["shape"]
    ndim = len(global_shape)
    coord = mesh.get_coordinate()

    def fallback() -> _AsyncOrthoHandle:
        updates = (
            Gs
            if packed is None
            else [
                DTensor.from_local(part, **metadata, run_check=False)
                for part in packed.unbind(0)
            ]
        )
        return _AsyncOrthoHandle(fallback=True, gs=updates, metadata=metadata)

    if (
        coord is None
        or ndim < 2
        or not all(isinstance(p, (Shard, Replicate)) for p in placements)
    ):
        return fallback()

    cur_shape = list(global_shape)
    axis_shard_sizes: dict[int, list[int]] = {}
    for a, p in enumerate(placements):
        if isinstance(p, Shard):
            d = p.dim + ndim if p.dim < 0 else p.dim
            s = mesh.size(a)
            sizes = [Shard.local_shard_size_and_offset(cur_shape[d], s, r)[0] for r in range(s)]
            axis_shard_sizes[a] = sizes
            cur_shape[d] = sizes[coord[a]]

    local_shape = tuple(cur_shape)
    if local_shape != tuple(Gs[0].to_local().shape):
        return fallback()

    B = len(Gs)
    m_loc, n_loc = local_shape[-2], local_shape[-1]
    e_loc = math.prod(local_shape[:-2]) if ndim > 2 else 1
    g_cur = B * e_loc
    total_active_axes = _count_active_axes(mesh, placements, g_cur, ndim)

    if packed is None:
        if total_active_axes == 0 and strategy in _FP16_STRATEGIES:
            packed = torch.stack([g.to_local() for g in Gs])
        else:
            packed = torch.stack([g.to_local().bfloat16() for g in Gs])
    X = packed.view(B * e_loc, m_loc, n_loc)

    reverse_ops: list[tuple[Any, ...]] = []
    X, g_cur, valid_count, rem_offset = _slice_replicate_axes(
        X, mesh, placements, coord, g_cur, g_cur, owner_offset, reverse_ops
    )
    X_out, pending_fwd, g_cur, valid_count = _exchange_shard_axes(
        X,
        mesh,
        placements,
        coord,
        axis_shard_sizes,
        ndim,
        g_cur,
        valid_count,
        rem_offset,
        reverse_ops,
    )

    return _AsyncOrthoHandle(
        fallback=False,
        metadata=metadata,
        mesh=mesh,
        placements=placements,
        global_shape=global_shape,
        local_shape=local_shape,
        B=B,
        X=X_out,
        g_cur=g_cur,
        valid_count=valid_count,
        total_active_axes=total_active_axes,
        reverse_ops=reverse_ops,
        pending_fwd=pending_fwd,
    )


def finish_forward_and_compute_ortho(
    handle: _AsyncOrthoHandle,
    *,
    strategy: OrthogonalizationStrategy,
    steps: int,
    eps: float,
    use_triton: bool,
    schedule: NsCoefficients | None,
) -> None:
    """Finish pending forward collective and run orthogonalization on owned slices."""
    if handle.fallback:
        assert handle.gs is not None
        handle.fallback_result = _foreach_zeropower_dtensor_fallback(
            handle.gs,
            handle.metadata,
            strategy=strategy,
            steps=steps,
            eps=eps,
            use_triton=use_triton,
            schedule=schedule,
        )
        handle.gs = None
        return

    if handle.pending_fwd is not None:
        X = _all_to_all_forward_finish(*handle.pending_fwd)
        handle.pending_fwd = None
    else:
        assert handle.X is not None
        X = handle.X
        handle.X = None

    if handle.valid_count == 0:
        # Even padding-only ranks must use the same reverse collective dtype.
        U = X.half() if strategy in _FP16_STRATEGIES else X
    elif handle.valid_count == handle.g_cur:
        U = _run_orthogonalize(
            X,
            strategy=strategy,
            steps=steps,
            eps=eps,
            use_triton=use_triton,
            schedule=schedule,
        )
    else:
        U_valid = _run_orthogonalize(
            X[: handle.valid_count],
            strategy=strategy,
            steps=steps,
            eps=eps,
            use_triton=use_triton,
            schedule=schedule,
        )
        U = torch.cat(
            [
                U_valid,
                U_valid.new_zeros(
                    (handle.g_cur - handle.valid_count, U_valid.shape[1], U_valid.shape[2])
                ),
            ],
            dim=0,
        )
    handle.U = U


def start_reverse_ortho(handle: _AsyncOrthoHandle) -> None:
    """Launch the first reverse collective asynchronously if any reverse ops exist."""
    if handle.fallback or not handle.reverse_ops:
        return
    if len(handle.reverse_ops) < handle.total_active_axes:
        # Rank became idle before the innermost active axis; defer outer-axis collectives
        # to finish_reverse_ortho so all ranks execute them in lockstep order.
        handle.remaining_rev_ops = list(reversed(handle.reverse_ops))
        return
    assert handle.U is not None
    U = handle.U
    handle.U = None
    first_rev = handle.reverse_ops[-1]
    handle.remaining_rev_ops = list(reversed(handle.reverse_ops[:-1]))
    if first_rev[0] == "shard":
        _, a, mat_dim, shard_sizes, r, g_prev, shift = first_rev
        started = _all_to_all_reverse_start(
            U, mat_dim, shard_sizes, r, g_prev, shift, handle.mesh.get_group(a)
        )
        handle.pending_rev = ("shard", *started)
    else:
        _, a, g_prev, lead = first_rev
        async_recv = funcol.all_gather_tensor(
            U.contiguous(), gather_dim=0, group=handle.mesh.get_group(a)
        )
        handle.pending_rev = ("replicate", async_recv, g_prev, lead)


def finish_reverse_ortho(handle: _AsyncOrthoHandle) -> list[DTensor]:
    """Wait for reverse collectives, unpad/unroll, reshape, and wrap as DTensors."""
    if handle.fallback:
        res = handle.fallback_result
        handle.fallback_result = []
        return res

    if handle.pending_rev is not None:
        if handle.pending_rev[0] == "shard":
            _, async_recv, meta = handle.pending_rev
            U = _all_to_all_reverse_finish(async_recv, meta)
        else:
            _, async_recv, g_prev, lead = handle.pending_rev
            U = _unroll_and_unpad_dim0(funcol.wait_tensor(async_recv), g_prev, lead)
        handle.pending_rev = None
    else:
        assert handle.U is not None
        U = handle.U
        handle.U = None

    for op in handle.remaining_rev_ops:
        if op[0] == "shard":
            _, a, mat_dim, shard_sizes, r, g_prev, shift = op
            started = _all_to_all_reverse_start(
                U, mat_dim, shard_sizes, r, g_prev, shift, handle.mesh.get_group(a)
            )
            U = _all_to_all_reverse_finish(*started)
        else:
            _, a, g_prev, lead = op
            U = funcol.wait_tensor(
                funcol.all_gather_tensor(
                    U.contiguous(), gather_dim=0, group=handle.mesh.get_group(a)
                )
            )
            U = _unroll_and_unpad_dim0(U, g_prev, lead)
    handle.remaining_rev_ops = []

    out_stride = _contiguous_stride(handle.global_shape)
    U_local = U.contiguous().view(handle.B, *handle.local_shape)
    return [
        DTensor.from_local(
            u,
            device_mesh=handle.mesh,
            placements=handle.placements,
            run_check=False,
            shape=handle.global_shape,
            stride=out_stride,
        )
        for u in U_local.unbind(0)
    ]


def _foreach_zeropower_dtensor_fallback(
    Gs: list[DTensor],
    metadata: dict[str, Any],
    *,
    strategy: OrthogonalizationStrategy,
    steps: int,
    eps: float,
    use_triton: bool,
    schedule: NsCoefficients | None,
) -> list[DTensor]:
    """General DTensor fallback via ``redistribute`` for non-(Shard, Replicate) layouts."""
    shard_0_pl = (Shard(0), *[Replicate()] * (metadata["device_mesh"].ndim - 1))
    X = cast(DTensor, torch.stack(list(Gs), dim=0).bfloat16())
    X_dist = X.redistribute(placements=shard_0_pl, async_op=True)
    U_dist = _run_orthogonalize(
        X_dist.to_local(),
        strategy=strategy,
        steps=steps,
        eps=eps,
        use_triton=use_triton,
        schedule=schedule,
    )
    U_dist = DTensor.from_local(U_dist, **get_dtensor_metadata(X_dist))
    U = U_dist.redistribute(placements=X.placements, async_op=True)
    Us_local = list(U.to_local().unbind(0))
    return [DTensor.from_local(u, **metadata) for u in Us_local]


def _foreach_zeropower_dtensor(
    Gs: list[DTensor],
    *,
    strategy: OrthogonalizationStrategy,
    steps: int,
    eps: float,
    use_triton: bool,
    schedule: NsCoefficients | None,
    owner_offset: int = 0,
) -> list[DTensor]:
    """Unified placement-driven multi-axis ``all_to_all`` orthogonalization."""
    handle = start_forward_ortho(Gs, owner_offset=owner_offset, strategy=strategy)
    finish_forward_and_compute_ortho(
        handle,
        strategy=strategy,
        steps=steps,
        eps=eps,
        use_triton=use_triton,
        schedule=schedule,
    )
    start_reverse_ortho(handle)
    return finish_reverse_ortho(handle)
