"""
Polar Express orthogonalization algorithm for Muon optimizer.

Reference: "Polar Express Sign Method for orthogonalization"
https://arxiv.org/pdf/2505.16932 by Noah Amsel et al.

Adapted from nanochat implementation by Karpathy:
https://github.com/karpathy/nanochat/blob/542beb0c8c175af2d52ec7065345dcd8f0162368/nanochat/optim.py#L78
"""

from typing import Annotated

import torch
from torch import Tensor

from muonium.kernels.gram import gram_

from .newton_schulz import _fused_addmm

# Polar Express coefficients from https://arxiv.org/pdf/2505.16932
POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


@torch.compile(dynamic=True)
def pe_loop(
    X: Annotated[Tensor, "B N M"],
    steps: int = 5,
    *,
    eps: float = 1e-6,
    coefficients: tuple[tuple[float, float, float], ...] | None = None,
    norm_factor: float = 1.02,
) -> Annotated[Tensor, "B N M"]:
    """
    Polar Express (or custom-schedule) orthogonalization algorithm.

    Computes the matrix sign function (zero-power) using a per-step
    coefficient schedule ``(a, b, c)``.

    Args:
        X: Input tensor of shape (B, N, M) where B is batch size
        steps: Number of iteration steps
        eps: Small constant for numerical stability
        coefficients: Optional per-step ``(a, b, c)`` schedule; defaults to
            ``POLAR_EXPRESS_COEFFS``
        norm_factor: Pre-iteration safety divisor on the Frobenius norm
            (``1.02`` for built-in Polar Express; ``1.0`` for custom schedules)

    Returns:
        Orthogonalized tensor of same shape as input
    """
    if X.size(0) == 0:
        return X

    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.transpose(-2, -1)

    denom = X.norm(dim=(-2, -1), keepdim=True)
    if norm_factor != 1.0:
        denom = denom * norm_factor
    X = X / denom.clamp_min(eps)

    schedule = POLAR_EXPRESS_COEFFS if coefficients is None else coefficients
    for a, b, c in schedule[:steps]:
        A = torch.matmul(X, X.transpose(-1, -2))
        B = _fused_addmm(A, A, A, beta=b, alpha=c)
        X = _fused_addmm(X, B, X, beta=a)

    if transpose:
        X = X.transpose(-2, -1)

    return X


@torch.compile(dynamic=False)
def pe_loop_triton(
    X: Tensor,
    steps: int = 5,
    *,
    eps: float = 1e-6,
    coefficients: tuple[tuple[float, float, float], ...] | None = None,
    norm_factor: float = 1.02,
) -> Tensor:
    """
    Polar Express (or custom-schedule) orthogonalization algorithm using Triton ``gram_``.
    """
    assert X.ndim >= 2
    if X.size(0) == 0:
        return X

    transpose = X.size(-2) > X.size(-1)
    if transpose:
        # Materialize the transposed layout once before the loop so gram_() does
        # not copy X on every iteration and B @ X sees contiguous operands.
        X = X.mT.contiguous()

    denom = X.norm(dim=(-2, -1), keepdim=True)
    if norm_factor != 1.0:
        denom = denom * norm_factor
    X = X / denom.clamp_min(eps)

    M = X.size(-2)
    buf_shape = (*X.shape[:-2], M, M)
    A = torch.empty(buf_shape, dtype=X.dtype, device=X.device)
    B = torch.empty_like(A)

    schedule = POLAR_EXPRESS_COEFFS if coefficients is None else coefficients
    for a, b, c in schedule[:steps]:
        # A = X X^T
        gram_(X, A)

        gram_(A, B, polynomial=(b, c))
        X = _fused_addmm(X, B, X, beta=a)

    if transpose:
        X = X.mT

    return X


def fp16_polar(x: Tensor, *, steps: int, eps: float, use_triton: bool, restart: bool) -> Tensor:
    """Normalize in FP32 before FP16 iteration. Restart Gram after step two.

    The Gram variant follows Dion3 Algorithm 3 with Muonium's PE scaling.
    Keep the identity contribution implicit in the residual GEMMs.
    """
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT.contiguous()
    x = x.float()
    scale = (x.norm(dim=(-2, -1), keepdim=True) * 1.02).clamp_min(eps)
    x = (x / scale).half()
    if x.numel() == 0 or steps == 0:
        return x.mT if tall else x

    if use_triton:
        gram_buf = x.new_empty((*x.shape[:-1], x.shape[-2]))
        poly_buf = torch.empty_like(gram_buf)

    def gram(v: Tensor, polynomial: tuple[float, float] | None = None) -> Tensor:
        if use_triton:
            # The polynomial consumes R, so it must always write a separate Z.
            out = gram_buf if polynomial is None else poly_buf
            gram_(v, out, polynomial=polynomial)
            return out
        if polynomial is None:
            return v @ v.mT
        b, c = polynomial
        return _fused_addmm(v, v, v.mT, beta=b, alpha=c)

    schedule = POLAR_EXPRESS_COEFFS[:steps]
    if not restart:
        for a, b, c in schedule:
            z = gram(gram(x), (b, c))
            x = _fused_addmm(x, z, x, beta=a)
    else:
        for segment in (schedule[:2], schedule[2:]):
            if not segment:
                continue
            r = gram(x)
            q = None
            for i, (a, b, c) in enumerate(segment):
                z = gram(r, (b, c))
                if len(segment) == 1:
                    x = _fused_addmm(x, z, x, beta=a)
                    break
                if q is None:
                    # Q starts at I, so the first multiplication is just Z.
                    q = z.clone()
                    q.diagonal(dim1=-2, dim2=-1).add_(a)
                else:
                    q = _fused_addmm(q, q, z, beta=a)
                if i + 1 == len(segment):
                    x = q @ x
                else:
                    rz = _fused_addmm(r, r, z, beta=a)
                    r = _fused_addmm(rz, z, rz, beta=a).float()
                    del rz
                    # The next polynomial needs symmetric input. Cast once
                    # before averaging and let Inductor reuse the temporary.
                    r = (r + r.mT).mul_(0.5).half()
    return x.mT if tall else x
