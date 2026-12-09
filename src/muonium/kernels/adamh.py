"""Adam moments and partial Frobenius reductions for large matrices."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _adam_moments(
    p,
    g,
    m,
    v,
    u,
    stats,
    N,
    TILES,
    W1,
    W2,
    EPS,
    W1_LT_HALF: tl.constexpr,
    W2_LT_HALF: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0) % TILES
    matrix = (tl.program_id(0) // TILES).to(tl.int64)
    offset = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    index = matrix * N + offset
    mask = offset < N
    weight = tl.load(p + index, mask, other=0).to(tl.float32)
    grad = tl.load(g + index, mask, other=0).to(tl.float32)
    if MAXIMIZE:
        grad = -grad
    old_m = tl.load(m + index, mask, other=0).to(tl.float32)
    old_v = tl.load(v + index, mask, other=0).to(tl.float32)
    grad_sq = grad * grad
    w1 = W1.to(tl.float32)
    w2 = W2.to(tl.float32)
    eps = EPS.to(tl.float32)
    # torch.lerp chooses its endpoint to reduce cancellation.
    if W1_LT_HALF:
        new_m = tl.fma(w1, grad - old_m, old_m)
    else:
        new_m = tl.fma(w1 - 1.0, grad - old_m, grad)
    if W2_LT_HALF:
        new_v = tl.fma(w2, grad_sq - old_v, old_v)
    else:
        new_v = tl.fma(w2 - 1.0, grad_sq - old_v, grad_sq)
    direction = tl.div_rn(new_m, tl.sqrt_rn(new_v) + eps)
    tl.store(m + index, new_m.to(m.dtype.element_ty), mask)
    tl.store(v + index, new_v.to(v.dtype.element_ty), mask)
    tl.store(u + index, direction, mask)

    # Padding must contribute zero even when eps=0 gives a NaN in an unused lane.
    direction = tl.where(mask, direction, 0.0)
    dst = stats + matrix * 3 * TILES + tile
    tl.store(dst, tl.sum(weight * weight, 0))
    tl.store(dst + TILES, tl.sum(direction * direction, 0))
    tl.store(dst + 2 * TILES, tl.sum(weight * direction, 0))


def adam_moments(p, g, m, v, momentum, beta2, eps, maximize):
    """Update contiguous state and return FP32 direction and per-matrix statistics."""
    n = g.shape[-2] * g.shape[-1]
    tiles = triton.cdiv(n, 1024)
    u = torch.empty(g.shape, dtype=torch.float32, device=g.device)
    parts = torch.empty((*g.shape[:-2], 3, tiles), dtype=torch.float32, device=g.device)
    w1 = float(1 - momentum)
    w2 = float(1 - beta2)
    with torch.cuda.device(g.device):
        _adam_moments[(tiles * math.prod(g.shape[:-2]),)](
            p,
            g,
            m,
            v,
            u,
            parts,
            n,
            tiles,
            w1,
            w2,
            float(eps),
            w1 < 0.5,  # ty: ignore[invalid-argument-type]
            w2 < 0.5,  # ty: ignore[invalid-argument-type]
            maximize,
            1024,  # ty: ignore[invalid-argument-type]  # Triton specializes this integer.
        )
    return u, parts.sum(-1, keepdim=True).split(1, dim=-2)
