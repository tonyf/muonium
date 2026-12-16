"""Experimental local Muon kernels for aligned FP32 batches with BF16 iterates."""

import torch
from torch import Tensor
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl
from muonium.kernels.gemm_update import (
    gemm_apply_update_,
    gemm_residual_,
    cute_apply_,
    cute_residual_,
)

from muonium.kernels.bookend import _lerp, _momentum_scalars, _muon_momentum_into
from muonium.kernels.gram import gram_
from muonium.optim.algorithms.muon import MuonBaseline
from muonium.orthogonalize.polar_express import POLAR_EXPRESS_COEFFS


@triton.jit
def _momentum_pack_norm(
    g,
    buf,
    out,
    sums,
    momentum,
    start,
    R: tl.constexpr,
    C: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    NESTEROV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // (C // 32) * 32
    col = pid % (C // 32) * 32
    i = tl.arange(0, 32)
    ix = (row + i[:, None]) * C + col + i[None, :]
    grad = tl.load(g + ix)
    if MAXIMIZE:
        grad = -grad
    m = tl.load(momentum)
    new = _lerp(tl.load(buf + ix), grad, 1.0 - m)
    tl.store(buf + ix, new)
    y = _lerp(grad, new, m) if NESTEROV else new
    base = start.to(tl.int64)
    if R > C:
        dst = row // R * R * C + (col + i[:, None]) * R + row % R + i[None, :]
        tl.store(out + base + dst, tl.trans(y))
    else:
        tl.store(out + base + ix, y)
    tl.store(sums + base // 1024 + pid, tl.sum(y * y))


@triton_op("muonium_bench::momentum_pack_norm", mutates_args={"buf", "out", "sums"})
def momentum_pack_norm_(
    g: Tensor,
    buf: Tensor,
    out: Tensor,
    sums: Tensor,
    momentum: Tensor,
    index: int,
    maximize: bool,
    nesterov: bool,
) -> None:
    r, c = g.shape[-2:]
    assert g.is_contiguous() and buf.is_contiguous() and g.shape == buf.shape
    assert g.dtype == buf.dtype == momentum.dtype == sums.dtype == torch.float32
    assert out.dtype == torch.float32 and out.is_contiguous() and sums.is_contiguous()
    assert r % 32 == c % 32 == 0 and 0 <= index and momentum.numel() == 1
    assert (index + 1) * g.numel() <= out.numel() == sums.numel() * 1024
    assert g.device == buf.device == out.device == sums.device == momentum.device
    wrap_triton(_momentum_pack_norm)[(g.numel() // 1024,)](
        g, buf, out, sums, momentum, index * g.numel(), r, c, maximize, nesterov
    )


class FusionTrial(MuonBaseline):
    """Ablate kernels in the real compiled foreach driver, outside production dispatch."""

    name = "fusion_trial"
    supports_pipelined_ortho = False
    options = {"fusion": "all"}

    def foreach_update(
        self,
        params,
        grads,
        state,
        lr_ratios,
        *,
        lr,
        weight_decay,
        cautious_wd,
        momentum,
        nesterov,
        maximize,
        ns_steps,
        orthogonalization_strategy,
        split_sizes,
        ns_coefficients=None,
        apply_wd=None,
        fusion="all",
        **opts,
    ):
        assert split_sizes is None and ns_coefficients is None and ns_steps == 5
        assert orthogonalization_strategy in ("polar_express", "newton_schulz")
        assert all(
            type(p) is Tensor and p.is_contiguous() and p.dtype == torch.float32 for p in params
        )
        assert fusion in ("pack", "residual", "apply", "gemms", "all", "direct", "cute")
        r, c = grads[0].shape[-2:]
        m, n = min(r, c), max(r, c)
        count = grads[0].numel() // (m * n)
        shape = (count * len(grads), m, n)
        pe = orthogonalization_strategy == "polar_express"
        if fusion == "cute":
            assert apply_wd and cautious_wd
        if fusion == "direct":
            # Keep norm reduction in Inductor with the same logical layout.
            packed = grads[0].new_empty((len(grads), *grads[0].shape))
            scalars = _momentum_scalars(momentum, packed.device)
            for i, g in enumerate(grads):
                _muon_momentum_into(
                    state["momentum_buffer"][i],
                    g,
                    packed,
                    scalars,
                    maximize,
                    nesterov,
                    False,
                    i,
                )
            x = packed.bfloat16()
            if r > c:
                x = x.mT.contiguous()
            denom = x.norm(dim=(-2, -1), keepdim=True)
            ctx = (list(torch._foreach_mul(lr_ratios, lr)), None)
        elif fusion in ("pack", "all"):
            x = grads[0].new_empty(shape, dtype=torch.float32)
            partial = grads[0].new_empty((shape[0], m * n // 1024))
            for i, g in enumerate(grads):
                momentum_pack_norm_(
                    g, state["momentum_buffer"][i], x, partial, momentum, i, maximize, nesterov
                )
            denom = partial.sum(-1).sqrt().view(-1, 1, 1).to(x.dtype)
            ctx = (list(torch._foreach_mul(lr_ratios, lr)), None)
        else:
            gs, ctx = self.prepare_ortho(
                params,
                grads,
                state,
                lr_ratios,
                lr=lr,
                weight_decay=weight_decay,
                cautious_wd=cautious_wd,
                momentum=momentum,
                nesterov=nesterov,
                maximize=maximize,
                apply_wd=apply_wd,
            )
            assert isinstance(gs, list)
            x = torch.stack(list(gs)).bfloat16()
            if r > c:
                x = x.mT.contiguous()
            denom = x.norm(dim=(-2, -1), keepdim=True)
        if pe:
            denom = denom * 1.02
        x = (x / denom.clamp_min(1e-6 if pe else 1e-7)).bfloat16().reshape(shape)
        a = x.new_empty((shape[0], m, m))
        b = torch.empty_like(a)
        schedule = POLAR_EXPRESS_COEFFS if pe else ((3.4445, -4.775, 2.0315),) * 5
        for j, (beta, linear, quadratic) in enumerate(schedule):
            gram_(x, a)
            gram_(a, b, polynomial=(linear, quadratic))
            if j == 4 and fusion in ("apply", "gemms", "all", "direct", "cute"):
                wd = lr * weight_decay if apply_wd else None
                for i, p in enumerate(params):
                    sl = slice(i * count, (i + 1) * count)
                    if fusion == "cute":
                        assert wd is not None
                        cute_apply_(b[sl], x[sl], p, beta, ctx[0][i], wd)
                    else:
                        gemm_apply_update_(b[sl], x[sl], p, beta, ctx[0][i], wd, cautious_wd)
                return
            if fusion in ("residual", "gemms", "all", "direct", "cute"):
                y = torch.empty_like(x)
                if fusion == "cute":
                    cute_residual_(b, x, y, beta)
                else:
                    gemm_residual_(b, x, y, beta)
                x = y
            else:
                x = torch.baddbmm(x, b, x, beta=beta)
        u = (x.mT if r > c else x).reshape(len(params), *params[0].shape)
        self.apply_ortho(
            params,
            list(u.unbind()),
            state,
            ctx,
            lr=lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            apply_wd=apply_wd,
        )
