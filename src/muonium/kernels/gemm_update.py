"""BF16 residual GEMM with optional FP32 Muon application for aligned local batches."""

import torch
from torch import Tensor
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gemm_epilogue(
    b,
    x,
    dest,
    beta,
    lr,
    wd,
    M: tl.constexpr,
    N: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    CAUTIOUS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    rows = tile // (N // BN) * BM + tl.arange(0, BM)
    cols = tile % (N // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    b += batch * M * M
    x += batch * M * N
    dest += batch * M * N
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for j in range(M // BK):
        a = tl.load(b + rows[:, None] * M + j * BK + k[None, :])
        v = tl.load(x + (j * BK + k[:, None]) * N + cols[None, :])
        acc = tl.dot(a, v, acc)
    off = rows[:, None] * N + cols[None, :]
    old = tl.load(x + off).to(tl.float32)
    # Match the separate FP32 residual multiply and BF16 baddbmm boundary.
    u = (libdevice.mul_rn(old, beta.to(tl.float32)) + acc).to(tl.bfloat16)
    if lr is None:
        tl.store(dest + off, u)
    else:
        if TRANSPOSE:
            off = cols[:, None] * M + rows[None, :]
            u = tl.trans(u)
        p = tl.load(dest + off)
        rate = tl.load(lr)
        if wd is None:
            value = tl.fma(-rate, u.to(tl.float32), p)
        elif CAUTIOUS:
            decay = tl.where(p * u.to(tl.float32) > 0, tl.load(wd) * p, 0.0)
            value = p - (rate * u.to(tl.float32) + decay)
        else:
            value = p - tl.fma(tl.load(wd), p, rate * u.to(tl.float32))
        tl.store(dest + off, value)


def _launch(b, x, dest, beta, lr, wd, transpose, cautious=False):
    batch, m, n = x.shape
    assert b.shape == (batch, m, m) and b.dtype == x.dtype == torch.bfloat16
    assert m % 128 == n % 128 == 0 and 0 < batch <= 65535
    assert b.is_contiguous() and x.is_contiguous() and dest.is_contiguous()
    assert b.device == x.device == dest.device and dest.numel() == x.numel()
    with torch.cuda.device(x.device):
        wrap_triton(_gemm_epilogue)[(m // 128 * (n // 128), batch)](
            b,
            x,
            dest,
            beta,
            lr,
            wd,
            m,
            n,
            transpose,
            cautious,
            128,
            128,
            32,
            num_warps=4,
            num_stages=4,
        )


@triton_op("muonium::gemm_residual", mutates_args={"out"})
def gemm_residual_(b: Tensor, x: Tensor, out: Tensor, beta: float) -> None:
    """Write to a distinct buffer. X must stay live until all tiles have read it."""
    assert out.dtype == x.dtype and out.shape == x.shape
    _launch(b, x, out, beta, None, None, False)


@triton_op("muonium::gemm_apply_update", mutates_args={"param"})
def gemm_apply_update_(
    b: Tensor,
    x: Tensor,
    param: Tensor,
    beta: float,
    lr: Tensor,
    wd: Tensor | None,
    cautious: bool,
) -> None:
    assert (
        param.dtype == lr.dtype == torch.float32 and lr.numel() == 1 and lr.device == x.device
    )
    assert wd is None or (
        wd.numel() == 1 and wd.dtype == torch.float32 and wd.device == x.device
    )
    transpose = param.size(-2) > param.size(-1)
    assert param.shape[-2:] == (x.mT if transpose else x).shape[-2:]
    _launch(b, x, param, beta, lr, wd, transpose, cautious)


@torch.library.custom_op("muonium::cute_residual", mutates_args={"out"})
def cute_residual_(b: Tensor, x: Tensor, out: Tensor, beta: float) -> None:
    from .gemm_update_cute import _residual

    with torch.cuda.device(x.device):
        _residual(b, x, x, out={"D": out}, beta=beta, tuned=False)


@torch.library.custom_op("muonium::cute_apply", mutates_args={"p"})
def cute_apply_(b: Tensor, x: Tensor, p: Tensor, beta: float, lr: Tensor, wd: Tensor) -> None:
    from .gemm_update_cute import _apply

    with torch.cuda.device(x.device):
        # Contiguous slices can still have a non-aligned storage offset. Quack
        # uses TMA for C and D, so stage that uncommon case before issuing the GEMM.
        target = p if p.data_ptr() % 16 == 0 else p.clone()
        view = target.view(-1, *p.shape[-2:])
        if view.size(-2) > view.size(-1):
            view = view.mT
        _apply(b, x, view, out={"D": view}, x=x, beta=beta, lr=lr, wd=wd, tuned=False)
        if target is not p:
            p.copy_(target)
