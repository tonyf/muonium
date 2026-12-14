"""Fused elementwise bookend Triton kernels for Muon (momentum + scaled/decayed apply)."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl

_BLOCK = 4096


@triton.jit
def _lerp(a, b, w):
    """Exact ``torch.lerp(a, b, w)`` endpoint selection to minimize cancellation."""
    return tl.where(
        w < 0.5,
        tl.fma(w, b - a, a),
        tl.fma(w - 1.0, b - a, b),
    )


@triton.jit
def _muon_momentum_kernel(
    buf_ptr,
    grad_ptr,
    out_ptr,
    scalars_ptr,
    n_elems,
    out_start,
    MAXIMIZE: tl.constexpr,
    NESTEROV: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if ROWS:
        # Whole 32x32 tiles, including all leading batch dimensions.
        row = pid // (COLS // 32) * 32
        col = pid % (COLS // 32) * 32
        lane = tl.arange(0, 32)
        offset = (row + lane[:, None]) * COLS + col + lane[None, :]
    else:
        offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n_elems

    m = tl.load(scalars_ptr)
    one_minus_m = tl.load(scalars_ptr + 1)

    b = tl.load(buf_ptr + offset, mask, other=0.0).to(tl.float32)
    g = tl.load(grad_ptr + offset, mask, other=0.0).to(tl.float32)
    if MAXIMIZE:
        g = -g

    new_b = _lerp(b, g, one_minus_m)
    tl.store(buf_ptr + offset, new_b.to(buf_ptr.dtype.element_ty), mask)

    if WRITE_OUT:
        out_ptr = out_ptr + out_start
        out = _lerp(g, new_b, m) if NESTEROV else new_b
        if ROWS:
            base = row // ROWS * ROWS * COLS
            dest = base + (col + lane[:, None]) * ROWS + row % ROWS + lane[None, :]
            tl.store(out_ptr + dest, tl.trans(out))
        else:
            tl.store(out_ptr + offset, out, mask)


@triton.jit
def _muon_apply_update_kernel(
    p_ptr,
    u_ptr,
    scalars_ptr,
    n_elems,
    USE_WD: tl.constexpr,
    CAUTIOUS_WD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n_elems

    adj_lr = tl.load(scalars_ptr)
    p = tl.load(p_ptr + offset, mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offset, mask, other=0.0).to(tl.float32)

    upd = adj_lr * u
    if USE_WD:
        wd_scale = tl.load(scalars_ptr + 1)
        if CAUTIOUS_WD:
            upd = upd + tl.where(u * p > 0.0, wd_scale * p, 0.0)
        else:
            upd = upd + wd_scale * p

    tl.store(p_ptr + offset, (p - upd).to(p_ptr.dtype.element_ty), mask)


def _to_scalar_float32(val: float | Tensor, device: torch.device) -> Tensor:
    if isinstance(val, Tensor):
        return val.to(device=device, dtype=torch.float32).reshape(())
    return torch.tensor(float(val), dtype=torch.float32, device=device)


@triton_op("muonium::muon_momentum_inplace", mutates_args={"buf"})
def _muon_momentum_inplace_op(
    buf: Tensor,
    grad: Tensor,
    scalars: Tensor,
    maximize: bool,
) -> None:
    n_elems = buf.numel()
    grid = ((n_elems + _BLOCK - 1) // _BLOCK,)
    wrap_triton(_muon_momentum_kernel)[grid](
        buf,
        grad,
        buf,
        scalars,
        n_elems,
        0,
        MAXIMIZE=maximize,
        NESTEROV=False,
        WRITE_OUT=False,
        ROWS=0,
        COLS=0,
        BLOCK=_BLOCK,
        num_warps=8,
    )


@triton_op("muonium::muon_momentum_step", mutates_args={"buf"})
def _muon_momentum_out_op(
    buf: Tensor,
    grad: Tensor,
    scalars: Tensor,
    maximize: bool,
    nesterov: bool,
) -> Tensor:
    n_elems = buf.numel()
    out = torch.empty(buf.shape, dtype=torch.float32, device=buf.device)
    grid = ((n_elems + _BLOCK - 1) // _BLOCK,)
    wrap_triton(_muon_momentum_kernel)[grid](
        buf,
        grad,
        out,
        scalars,
        n_elems,
        0,
        MAXIMIZE=maximize,
        NESTEROV=nesterov,
        WRITE_OUT=True,
        ROWS=0,
        COLS=0,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    return out


def _momentum_scalars(momentum: float | Tensor, device: torch.device) -> Tensor:
    if isinstance(momentum, Tensor):
        m = _to_scalar_float32(momentum, device)
        scalars = torch.stack((m, 1.0 - m))
    else:
        mf = float(momentum)
        scalars = torch.tensor([mf, 1.0 - mf], dtype=torch.float32, device=device)
    return scalars


@triton_op("muonium::muon_momentum_into", mutates_args={"buf", "out"})
def _muon_momentum_into(
    buf: Tensor,
    grad: Tensor,
    out: Tensor,
    scalars: Tensor,
    maximize: bool,
    nesterov: bool,
    transpose: bool,
    index: int,
) -> None:
    n = buf.numel()
    block = 1024 if transpose else _BLOCK
    wrap_triton(_muon_momentum_kernel)[((n + block - 1) // block,)](
        buf,
        grad,
        out,
        scalars,
        n,
        index * n,
        MAXIMIZE=maximize,
        NESTEROV=nesterov,
        WRITE_OUT=True,
        BLOCK=block,
        ROWS=buf.size(-2) if transpose else 0,
        COLS=buf.size(-1) if transpose else 0,
        num_warps=4 if transpose else 8,
    )


def packed_momentum(
    buffers: list[Tensor],
    grads: list[Tensor],
    *,
    momentum: float | Tensor,
    nesterov: bool,
    maximize: bool,
    allow_transpose: bool,
) -> Tensor:
    """Write contiguous local updates directly into one BF16 orthogonalization batch."""
    first = grads[0]
    rows, cols = first.shape[-2:]
    transpose = allow_transpose and rows > cols and rows % 32 == cols % 32 == 0
    shape = (*first.shape[:-2], cols, rows) if transpose else first.shape
    out = torch.empty((len(grads), *shape), device=first.device, dtype=torch.bfloat16)
    scalars = _momentum_scalars(momentum, first.device)
    with torch.cuda.device(first.device):
        for i, (buf, grad) in enumerate(zip(buffers, grads, strict=True)):
            # Pass the whole buffer. Mutating out[i] makes Inductor functionalize
            # each view with a growing series of copy/scatter temporaries.
            _muon_momentum_into(buf, grad, out, scalars, maximize, nesterov, transpose, i)
    return out.mT if transpose else out


def muon_momentum_step(
    buf: Tensor,
    grad: Tensor,
    *,
    momentum: float | Tensor,
    nesterov: bool,
    maximize: bool = False,
) -> Tensor:
    """Fused 1-pass maximize + EMA + optional Nesterov step returning FP32 ortho input."""
    assert buf.is_cuda and grad.is_cuda
    assert buf.is_contiguous() and grad.is_contiguous()
    assert buf.shape == grad.shape

    scalars = _momentum_scalars(momentum, buf.device)
    with torch.cuda.device(buf.device):
        if not nesterov and buf.dtype is torch.float32:
            _muon_momentum_inplace_op(buf, grad, scalars, maximize)
            return buf
        return _muon_momentum_out_op(buf, grad, scalars, maximize, nesterov)


@triton_op("muonium::muon_apply_update", mutates_args={"param"})
def _muon_apply_update_op(
    param: Tensor,
    update: Tensor,
    scalars: Tensor,
    use_wd: bool,
    cautious_wd: bool,
) -> None:
    n_elems = param.numel()
    grid = ((n_elems + _BLOCK - 1) // _BLOCK,)
    wrap_triton(_muon_apply_update_kernel)[grid](
        param,
        update,
        scalars,
        n_elems,
        USE_WD=use_wd,
        CAUTIOUS_WD=cautious_wd,
        BLOCK=_BLOCK,
        num_warps=8,
    )


def muon_apply_update(
    param: Tensor,
    update: Tensor,
    *,
    adjusted_lr: float | Tensor,
    wd_scale: float | Tensor | None = None,
    cautious_wd: bool = False,
) -> None:
    """Fused 1-pass LR scale + decoupled/cautious weight decay + in-place parameter update."""
    assert param.is_cuda and update.is_cuda
    assert param.is_contiguous() and update.is_contiguous()
    assert param.numel() == update.numel()

    use_wd = wd_scale is not None
    if use_wd:
        assert wd_scale is not None
        if isinstance(adjusted_lr, Tensor) or isinstance(wd_scale, Tensor):
            scalars = torch.stack(
                (
                    _to_scalar_float32(adjusted_lr, param.device),
                    _to_scalar_float32(wd_scale, param.device),
                )
            )
        else:
            scalars = torch.tensor(
                [float(adjusted_lr), float(wd_scale)],
                dtype=torch.float32,
                device=param.device,
            )
    else:
        if isinstance(adjusted_lr, Tensor):
            scalars = _to_scalar_float32(adjusted_lr, param.device).reshape(1)
        else:
            scalars = torch.tensor(
                [float(adjusted_lr)], dtype=torch.float32, device=param.device
            )

    with torch.cuda.device(param.device):
        _muon_apply_update_op(param, update, scalars, use_wd, cautious_wd)
