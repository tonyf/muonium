"""Adam moments and partial Frobenius reductions for large matrices."""

import math

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton


@triton.jit
def _adam_moments(
    p,
    g,
    m,
    v,
    u,
    stats,
    scalars,
    N,
    TILES,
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
    w1 = tl.load(scalars)
    w2 = tl.load(scalars + 1)
    eps = tl.load(scalars + 2)
    # torch.lerp chooses its endpoint to reduce cancellation.
    new_m = tl.where(
        w1 < 0.5,
        tl.fma(w1, grad - old_m, old_m),
        tl.fma(w1 - 1.0, grad - old_m, grad),
    )
    new_v = tl.where(
        w2 < 0.5,
        tl.fma(w2, grad_sq - old_v, old_v),
        tl.fma(w2 - 1.0, grad_sq - old_v, grad_sq),
    )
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


def _to_scalar_float32(val: float | Tensor, device: torch.device) -> Tensor:
    if isinstance(val, Tensor):
        return val.to(device=device, dtype=torch.float32).reshape(())
    return torch.tensor(float(val), dtype=torch.float32, device=device)


@triton_op("muonium::adam_moments", mutates_args={"m", "v"})
def _adam_moments_op(
    p: Tensor,
    g: Tensor,
    m: Tensor,
    v: Tensor,
    scalars: Tensor,
    maximize: bool,
) -> tuple[Tensor, Tensor]:
    n = g.shape[-2] * g.shape[-1]
    tiles = (n + 1023) // 1024
    u = torch.empty(g.shape, dtype=torch.float32, device=g.device)
    parts = torch.empty((*g.shape[:-2], 3, tiles), dtype=torch.float32, device=g.device)
    wrap_triton(_adam_moments)[(tiles * math.prod(g.shape[:-2]),)](
        p,
        g,
        m,
        v,
        u,
        parts,
        scalars,
        n,
        tiles,
        maximize,
        1024,  # Triton specializes this integer.
    )
    return u, parts


def adam_moments(
    p: Tensor,
    g: Tensor,
    m: Tensor,
    v: Tensor,
    momentum: float | Tensor,
    beta2: float | Tensor,
    eps: float | Tensor,
    maximize: bool,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Update contiguous state and return FP32 direction and per-matrix statistics."""
    if (
        isinstance(momentum, Tensor)
        or isinstance(beta2, Tensor)
        or isinstance(eps, Tensor)
    ):
        scalars = torch.stack(
            (
                1.0 - _to_scalar_float32(momentum, g.device),
                1.0 - _to_scalar_float32(beta2, g.device),
                _to_scalar_float32(eps, g.device),
            )
        )
    else:
        scalars = torch.tensor(
            [1.0 - float(momentum), 1.0 - float(beta2), float(eps)],
            dtype=torch.float32,
            device=g.device,
        )
    with torch.cuda.device(g.device):
        u, parts = _adam_moments_op(p, g, m, v, scalars, maximize)
    return u, parts.sum(-1, keepdim=True).split(1, dim=-2)
