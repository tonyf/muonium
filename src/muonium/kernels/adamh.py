"""Adam moments and partial Frobenius reductions for large FP32 matrices."""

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
    N: tl.constexpr,
    TILES: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    EPS: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0) % TILES
    matrix = (tl.program_id(0) // TILES).to(tl.int64)
    offset = tile * BLOCK + tl.arange(0, BLOCK)
    index = matrix * N + offset
    mask = offset < N
    weight = tl.load(p + index, mask, other=0)
    grad = tl.load(g + index, mask, other=0)
    if MAXIMIZE:
        grad = -grad
    old_m = tl.load(m + index, mask, other=0)
    old_v = tl.load(v + index, mask, other=0)
    grad_sq = grad * grad
    # torch.lerp chooses its endpoint to reduce cancellation.
    if W1 < 0.5:
        new_m = tl.fma(W1, grad - old_m, old_m)
    else:
        new_m = tl.fma(W1 - 1, grad - old_m, grad)
    if W2 < 0.5:
        new_v = tl.fma(W2, grad_sq - old_v, old_v)
    else:
        new_v = tl.fma(W2 - 1, grad_sq - old_v, grad_sq)
    direction = tl.div_rn(new_m, tl.sqrt_rn(new_v) + EPS)
    tl.store(m + index, new_m, mask)
    tl.store(v + index, new_v, mask)
    tl.store(u + index, direction, mask)

    # Padding must contribute zero even when eps=0 gives a NaN in an unused lane.
    direction = tl.where(mask, direction, 0.0)
    dst = stats + matrix * 3 * TILES + tile
    tl.store(dst, tl.sum(weight * weight, 0))
    tl.store(dst + TILES, tl.sum(direction * direction, 0))
    tl.store(dst + 2 * TILES, tl.sum(weight * direction, 0))


def adam_moments(p, g, m, v, momentum, beta2, eps, maximize):
    """Update contiguous FP32 state and return direction and per-matrix statistics."""
    n = g.shape[-2] * g.shape[-1]
    tiles = triton.cdiv(n, 1024)
    u = torch.empty_like(g)
    parts = g.new_empty((*g.shape[:-2], 3, tiles))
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
            1 - momentum,
            1 - beta2,
            eps,
            maximize,
            1024,  # ty: ignore[invalid-argument-type]  # Triton specializes this integer.
        )
    return u, parts.sum(-1, keepdim=True).split(1, dim=-2)
