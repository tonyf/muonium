"""Parity and torch.compile tests for fused Muon bookend Triton kernels."""

from __future__ import annotations

import pytest
import torch
import torch._dynamo.testing

from muonium.kernels import muon_apply_update, muon_momentum_step

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _ref_momentum(
    buf: torch.Tensor,
    grad: torch.Tensor,
    *,
    momentum: float | torch.Tensor,
    nesterov: bool,
    maximize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = -grad if maximize else grad
    g_fp32 = g.to(torch.float32)
    b_fp32 = torch.lerp(buf.to(torch.float32), g_fp32, 1.0 - momentum)
    new_buf = b_fp32.to(buf.dtype)
    out = torch.lerp(g_fp32, b_fp32, momentum) if nesterov else b_fp32
    return new_buf, out


def _ref_apply_update(
    param: torch.Tensor,
    update: torch.Tensor,
    *,
    adjusted_lr: float | torch.Tensor,
    wd_scale: float | torch.Tensor | None,
    cautious_wd: bool,
) -> torch.Tensor:
    p = param.to(torch.float32)
    u = update.to(torch.float32).view_as(p)
    upd = adjusted_lr * u
    if wd_scale is not None:
        if cautious_wd:
            upd = upd + wd_scale * p * (u * p > 0).to(torch.float32)
        else:
            upd = upd + wd_scale * p
    return (p - upd).to(param.dtype)


@requires_cuda
@pytest.mark.parametrize("shape", [(130, 70), (4, 300, 130)])
@pytest.mark.parametrize(
    ("buf_dtype", "grad_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float16),
    ],
)
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
def test_muon_momentum_step_parity(
    shape: tuple[int, ...],
    buf_dtype: torch.dtype,
    grad_dtype: torch.dtype,
    nesterov: bool,
    maximize: bool,
) -> None:
    torch.manual_seed(0)
    buf = torch.randn(shape, device="cuda", dtype=buf_dtype)
    grad = torch.randn(shape, device="cuda", dtype=grad_dtype)
    buf_ref = buf.clone()

    for mom in (0.95, torch.tensor(0.8, device="cuda")):
        b_ref, out_ref = _ref_momentum(
            buf_ref, grad, momentum=mom, nesterov=nesterov, maximize=maximize
        )
        out = muon_momentum_step(buf, grad, momentum=mom, nesterov=nesterov, maximize=maximize)
        buf_ref.copy_(b_ref)

        assert out.dtype is torch.float32
        torch.testing.assert_close(buf, b_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(out, out_ref, rtol=1e-6, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("shape", [(130, 70), (4, 300, 130)])
@pytest.mark.parametrize(
    ("param_dtype", "upd_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("cautious_wd", [False, True])
@pytest.mark.parametrize("wd_scale", [None, 0.01])
def test_muon_apply_update_parity(
    shape: tuple[int, ...],
    param_dtype: torch.dtype,
    upd_dtype: torch.dtype,
    cautious_wd: bool,
    wd_scale: float | None,
) -> None:
    torch.manual_seed(1)
    param = torch.randn(shape, device="cuda", dtype=param_dtype)
    upd = torch.randn(shape, device="cuda", dtype=upd_dtype)
    lr = 0.02

    ref = _ref_apply_update(
        param, upd, adjusted_lr=lr, wd_scale=wd_scale, cautious_wd=cautious_wd
    )
    muon_apply_update(
        param,
        upd,
        adjusted_lr=torch.tensor(lr, device="cuda"),
        wd_scale=torch.tensor(wd_scale, device="cuda") if wd_scale is not None else None,
        cautious_wd=cautious_wd,
    )
    if param_dtype is torch.float32:
        torch.testing.assert_close(param, ref, rtol=1e-6, atol=1e-6)
    else:
        torch.testing.assert_close(param, ref)


@requires_cuda
def test_bookend_ops_compile_fullgraph_zero_recompiles() -> None:
    torch._dynamo.reset()
    cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")

    @torch.compile(backend=cnt, fullgraph=True, dynamic=True)
    def compiled_step(
        param: torch.Tensor,
        buf: torch.Tensor,
        grad: torch.Tensor,
        mom: torch.Tensor,
        adj_lr: torch.Tensor,
        wd_scale: torch.Tensor,
    ) -> torch.Tensor:
        out = muon_momentum_step(buf, grad, momentum=mom, nesterov=True, maximize=False)
        muon_apply_update(param, out, adjusted_lr=adj_lr, wd_scale=wd_scale, cautious_wd=True)
        return out

    p = torch.randn(4, 256, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(p)
    g = torch.randn_like(p)
    mom = torch.tensor(0.95, device="cuda")
    adj_lr = torch.tensor(0.02, device="cuda")
    wd = torch.tensor(0.002, device="cuda")

    for step_idx in range(4):
        mom.fill_(0.9 + 0.01 * step_idx)
        adj_lr.fill_(0.01 * (step_idx + 1))
        wd.fill_(0.001 * (step_idx + 1))
        compiled_step(p, b, g, mom, adj_lr, wd)

    torch.cuda.synchronize()
    assert cnt.frame_count == 1


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(2, 96, 32), (33, 17), (32, 96)])
@pytest.mark.parametrize("nesterov,maximize", [(True, True), (False, False)])
def test_packed_momentum(shape, dtype, nesterov, maximize):
    from muonium.kernels.bookend import packed_momentum

    torch.manual_seed(17)
    grads = [torch.randn(*shape, device="cuda", dtype=dtype) for _ in range(3)]
    bufs = [torch.randn_like(g) for g in grads]
    old_grads = [g.clone() for g in grads]
    ref = [b.clone() for b in bufs]
    for m in (0.95, torch.tensor(0.35, device="cuda")):
        expected = torch.stack(
            [
                muon_momentum_step(
                    b, g, momentum=m, nesterov=nesterov, maximize=maximize
                ).bfloat16()
                for b, g in zip(ref, grads, strict=True)
            ]
        )
        actual = packed_momentum(
            bufs, grads, allow_transpose=True, momentum=m, nesterov=nesterov, maximize=maximize
        )
        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual, expected)
        assert (actual.mT if shape == (2, 96, 32) else actual).is_contiguous()
        for g, old, b, r in zip(grads, old_grads, bufs, ref, strict=True):
            assert torch.equal(g, old) and torch.equal(b, r)


@requires_cuda
def test_packed_momentum_compiled_fullgraph():
    from muonium.kernels.bookend import packed_momentum

    @torch.compile(fullgraph=True, dynamic=False)
    def run(bufs, grads, m):
        return packed_momentum(
            bufs, grads, momentum=m, nesterov=True, maximize=False, allow_transpose=True
        )

    grads = [torch.randn(2, 128, 64, device="cuda") for _ in range(8)]
    bufs = [torch.zeros_like(g) for g in grads]
    ref = [b.clone() for b in bufs]
    for weight in (0.95, 0.5):
        m = torch.tensor(weight, device="cuda")
        expected = torch.stack(
            [
                muon_momentum_step(b, g, momentum=m, nesterov=True).bfloat16()
                for b, g in zip(ref, grads, strict=True)
            ]
        )
        assert torch.equal(run(bufs, grads, m), expected)
        assert all(torch.equal(b, r) for b, r in zip(bufs, ref, strict=True))
