"""Fused Triton kernels for row/column selection with FP32 error feedback."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton


# Subspace selection. Score one row per program, or a tile of adjacent columns so the
# column pass also reads contiguous memory. Only partial column sums spill.
@triton.jit
def _selection_score_kernel(
    buf,
    grad,
    scores,
    M: tl.constexpr,
    N: tl.constexpr,
    COL: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    WRITE_BACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if COL:
        tile = pid // tl.cdiv(N, 32)
        col = pid % tl.cdiv(N, 32) * 32 + tl.arange(0, 32)
        # Stream all tiles for compact Dimuon statistics so the reduction
        # order is independent of Inductor and no partials need to spill.
        count = tl.cdiv(M, 128) if grad is None else 1
        acc = tl.zeros((32,), dtype=tl.float32)
        for i in range(count):
            block = tile * count + i
            row = block % tl.cdiv(M, 128) * 128 + tl.arange(0, 128)
            off = block // tl.cdiv(M, 128) * M * N + row[:, None] * N + col[None, :]
            mask = (row[:, None] < M) & (col[None, :] < N)
            v = tl.load(buf + off, mask, 0.0)
            if grad is not None:
                g = tl.load(grad + off, mask, 0.0).to(tl.float32)
                v += -g if MAXIMIZE else g
            if WRITE_BACK:
                tl.store(buf + off, v, mask)
            acc += tl.sum(v * v, 0)
        tl.store(scores + tile * N + col, acc, col < N)
    else:
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in range(tl.cdiv(N, BLOCK)):
            j = i * BLOCK + tl.arange(0, BLOCK)
            off = pid * N + j
            v = tl.load(buf + off, j < N, 0.0)
            if grad is not None:
                g = tl.load(grad + off, j < N, 0.0).to(tl.float32)
                v += -g if MAXIMIZE else g
            if WRITE_BACK:
                tl.store(buf + off, v, j < N)
            acc += v * v
        tl.store(scores + pid, tl.sum(acc, 0))


@triton_op("muonium::selection_score", mutates_args={"buf"})
def selection_score_(
    buf: Tensor, grad: Tensor, col: bool, maximize: bool, write_back: bool
) -> Tensor:
    """Accumulate FP32 feedback and rank the updated vectors without a full stack."""
    m, n = buf.shape[-2:]
    block = min(4096, triton.next_power_of_2(n))
    if col:
        partial = buf.new_empty((*buf.shape[:-2], triton.cdiv(m, 128), n))
        grid = (partial.numel() // n * triton.cdiv(n, 32),)
    else:
        partial = buf.new_empty(buf.shape[:-1])
        grid = (partial.numel(),)
    with torch.cuda.device(buf.device):
        wrap_triton(_selection_score_kernel)[grid](
            buf,
            grad,
            partial,
            m,
            n,
            col,
            maximize,
            write_back,
            block,
            num_warps=8 if col or block >= 2048 else 4,
        )
    return partial.sum(-2) if col else partial


@triton_op("muonium::selection_energies", mutates_args={})
def selection_energies(old: Tensor) -> tuple[Tensor, Tensor]:
    """Dimuon row and column energies without allocating a squared matrix."""
    m, n = old.shape[-2:]
    rows = old.new_empty((*old.shape[:-2], m, 1))
    cols = old.new_empty((*old.shape[:-2], 1, n))
    block = min(4096, triton.next_power_of_2(n))
    with torch.cuda.device(old.device):
        wrap_triton(_selection_score_kernel)[(rows.numel(),)](
            old,
            None,
            rows,
            m,
            n,
            False,
            False,
            False,
            block,
            num_warps=8 if block >= 2048 else 4,
        )
        wrap_triton(_selection_score_kernel)[(cols.numel() // n * triton.cdiv(n, 32),)](
            old,
            None,
            cols,
            m,
            n,
            True,
            False,
            False,
            block,
            num_warps=8,
        )
    return rows, cols


@triton.jit
def _selection_index_offset(
    i, M: tl.constexpr, N: tl.constexpr, R: tl.constexpr, COL: tl.constexpr, DENSE: tl.constexpr
):
    if COL:
        d: tl.constexpr = N if DENSE else R
        return i // (M * d) * d + i % d
    return i // N


@triton.jit
def _selection_offsets(
    i,
    index,
    step,
    M: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    COL: tl.constexpr,
    DENSE: tl.constexpr,
):
    # DENSE visits the entire parameter. Otherwise visit only the compact
    # submatrix. All offsets support a leading stack of independent experts.
    D: tl.constexpr = N if COL else M
    S: tl.constexpr = M if COL else N
    COUNT: tl.constexpr = D if DENSE else R
    b = i // (COUNT * S)
    pos = i % COUNT if COL else i // N % COUNT
    other = i // COUNT % M if COL else i % N
    if index is not None:
        mapped = index
    elif step is not None:
        start = ((step.to(tl.int64) - 1) * R) % D
        mapped = (pos + D - start) % D if DENSE else (pos + start) % D
    else:
        mapped = pos
    dest = pos if DENSE else mapped
    src = mapped if DENSE else pos
    full = b * M * N + (other * N + dest if COL else dest * N + other)
    small = b * S * R + (other * R + src if COL else src * N + other)
    vector = b * R + src
    return full, small, vector, (src >= 0) & (src < R)


@triton.jit
def _selection_read_kernel(
    x,
    out,
    index,
    step,
    count,
    M: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    COL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < count
    idx = (
        tl.load(index + _selection_index_offset(i, M, N, R, COL, False), valid, 0)
        if index is not None
        else None
    )
    t = tl.load(step) if step is not None else None
    full, _, _, _ = _selection_offsets(i, idx, t, M, N, R, COL, False)
    tl.store(out + i, tl.load(x + full, valid, 0.0), valid)


@triton_op("muonium::selection_read", mutates_args={})
def selection_read(
    x: Tensor, index: Tensor | None, step: Tensor | None, r: int, col: bool
) -> Tensor:
    """Read selected old momentum (Dimuon) or weights (Hyperball) in FP32."""
    m, n = x.shape[-2:]
    shape = (*x.shape[:-2], m if col else r, r if col else n)
    out = x.new_empty(shape, dtype=torch.float32)
    with torch.cuda.device(x.device):
        wrap_triton(_selection_read_kernel)[(triton.cdiv(out.numel(), 1024),)](
            x, out, index, step, out.numel(), m, n, r, col, 1024
        )
    return out


@triton.jit
def _selection_pack_kernel(
    buf,
    grad,
    out,
    index,
    step,
    momentum,
    count,
    offset,
    M: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    COL: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Top-k normally accumulates in the score pass. Dimuon must read the
    # previous buffer first, so it accumulates here like cyclic and random.
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < count
    # Load before the helper call. Inductor otherwise infers that the
    # index/step pointers are written through the helper's return values.
    idx = (
        tl.load(index + _selection_index_offset(i, M, N, R, COL, grad is not None), valid, 0)
        if index is not None
        else None
    )
    t = tl.load(step) if step is not None else None
    full, small, _, chosen = _selection_offsets(i, idx, t, M, N, R, COL, grad is not None)
    v = tl.load(buf + full, valid, 0.0)
    if grad is not None:
        g = tl.load(grad + full, valid, 0.0).to(tl.float32)
        v += -g if MAXIMIZE else g
    tl.store(out + offset + small, v, valid & chosen)
    tl.store(buf + full, tl.where(chosen, v * tl.load(momentum), v), valid)


@triton_op("muonium::selection_pack", mutates_args={"buf", "out"})
def selection_pack_(
    buf: Tensor,
    grad: Tensor | None,
    out: Tensor,
    index: Tensor | None,
    step: Tensor | None,
    momentum: Tensor,
    col: bool,
    maximize: bool,
    slot: int,
) -> None:
    """Write the unscaled selected signal to a slice of the packed batch."""
    m, n = buf.shape[-2:]
    r = out.shape[-1 if col else -2]
    per_slot = out.numel() // out.shape[0]
    count = buf.numel() if grad is not None else per_slot
    with torch.cuda.device(buf.device):
        wrap_triton(_selection_pack_kernel)[(triton.cdiv(count, 1024),)](
            buf,
            grad,
            out,
            index,
            step,
            momentum,
            count,
            slot * per_slot,
            m,
            n,
            r,
            col,
            maximize,
            1024,
        )


@triton.jit
def _selection_apply_kernel(
    p,
    u,
    index,
    step,
    scale,
    lr,
    wd,
    count,
    M: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    COL: tl.constexpr,
    DENSE: tl.constexpr,
    CAUTIOUS: tl.constexpr,
    REPLACE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < count
    idx = (
        tl.load(index + _selection_index_offset(i, M, N, R, COL, DENSE), valid, 0)
        if index is not None
        else None
    )
    t = tl.load(step) if step is not None else None
    full, small, vector, chosen = _selection_offsets(i, idx, t, M, N, R, COL, DENSE)
    if REPLACE:
        # Hyperball has already projected the new selected weights.
        tl.store(p + full, tl.load(u + small, valid, 0.0), valid)
        return
    value = tl.load(p + full, valid, 0.0).to(tl.float32)
    direction = tl.load(u + small, valid & chosen, 0.0).to(tl.float32)
    if scale is not None:
        direction *= tl.load(scale + vector, valid & chosen, 0.0)
    update = tl.load(lr) * direction
    if wd is not None:
        decay = tl.load(wd) * value
        if CAUTIOUS:
            decay = tl.where(value * direction > 0.0, decay, 0.0)
        update += decay
    tl.store(p + full, value - update, valid)


@triton_op("muonium::selection_apply", mutates_args={"p"})
def selection_apply_(
    p: Tensor,
    u: Tensor,
    index: Tensor | None,
    step: Tensor | None,
    scale: Tensor | None,
    lr: Tensor,
    wd: Tensor | None,
    col: bool,
    dense: bool,
    cautious: bool,
    replace: bool,
) -> None:
    """Apply an indexed orthogonal update and raw-LR decay in a single pass."""
    m, n = p.shape[-2:]
    r = u.shape[-1 if col else -2]
    count = p.numel() if dense else u.numel()
    with torch.cuda.device(p.device):
        wrap_triton(_selection_apply_kernel)[(triton.cdiv(count, 1024),)](
            p,
            u,
            index,
            step,
            scale,
            lr,
            wd,
            count,
            m,
            n,
            r,
            col,
            dense,
            cautious,
            replace,
            1024,
        )


@triton.jit
def _selection_neuron_kernel(
    u,
    variance,
    index,
    step,
    stats,
    beta2,
    M: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    COLS: tl.constexpr,
    PRECOMPUTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One selected row per program. Only three FP32 statistics per row
    # survive until the per-matrix Frobenius correction.
    pid = tl.program_id(0).to(tl.int64)
    batch, row = pid // R, pid % R
    dest = row
    if index is not None:
        dest = tl.load(index + pid)
    elif step is not None:
        dest = (row + (tl.load(step).to(tl.int64) - 1) * R) % M
    if PRECOMPUTED:
        total = tl.load(u + pid)
    else:
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in range(tl.cdiv(N, BLOCK)):
            j = i * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(u + pid * N + j, j < N, 0.0).to(tl.float32)
            acc += x * x
        total = tl.sum(acc, 0)
    v = variance + batch * M + dest
    old = tl.load(v)
    new = old + (1.0 - tl.load(beta2)) * (total / COLS - old)
    tl.store(v, new)
    inv = 1.0 / (tl.sqrt(new) + 1e-8)
    offset = batch * 3 * R + row
    tl.store(stats + offset, total)
    tl.store(stats + offset + R, total * inv * inv)
    tl.store(stats + offset + 2 * R, inv)


@triton_op("muonium::selection_neuron", mutates_args={"variance"})
def selection_neuron_(
    u: Tensor,
    variance: Tensor,
    index: Tensor | None,
    step: Tensor | None,
    cols: int,
    precomputed: bool,
    beta2: Tensor,
) -> Tensor:
    """Update selected EMA slots from an iterate or TP-reduced row sums."""
    r, n = u.shape[-2:]
    block = min(4096, triton.next_power_of_2(n))
    stats = variance.new_empty((*u.shape[:-2], 3, r))
    with torch.cuda.device(u.device):
        wrap_triton(_selection_neuron_kernel)[(u.numel() // n,)](
            u,
            variance,
            index,
            step,
            stats,
            beta2,
            variance.size(-2),
            r,
            n,
            cols,
            precomputed,
            block,
            num_warps=1 if precomputed else 4,
        )
    return stats
