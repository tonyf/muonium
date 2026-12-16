"""Check local Muon GEMM fusion and the experimental partial norm."""

import pytest
import torch

from benchmark.fusion import momentum_pack_norm_
from muonium.kernels.bookend import muon_apply_update, muon_momentum_step
from muonium.kernels.gemm_update import gemm_apply_update_, gemm_residual_

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("shape", [(2, 256, 128), (2, 128, 256)])
@pytest.mark.parametrize("nesterov,maximize", [(True, False), (False, True)])
def test_pack_norm(shape, nesterov, maximize):
    torch.manual_seed(321)
    g = torch.randn(shape, device="cuda")
    original = g.clone()
    b = torch.randn_like(g)
    ref = b.clone()
    m = torch.tensor(0.95, device="cuda")
    expected = muon_momentum_step(ref, g, momentum=m, nesterov=nesterov, maximize=maximize)
    out = torch.full((2, 2, 128, 256), float("nan"), device="cuda")
    sums = out.new_full((2, 2, 32), float("nan"))
    momentum_pack_norm_(g, b, out, sums, m, 1, maximize, nesterov)
    assert torch.equal(g, original) and torch.equal(b, ref)
    assert out[0].isnan().all() and sums[0].isnan().all()
    assert torch.equal(out[1], expected.mT if shape[1] > shape[2] else expected)
    torch.testing.assert_close(
        sums[1].sum(-1), expected.square().sum((-2, -1)), rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("tall", [True, False])
@pytest.mark.parametrize("cautious,use_wd", [(False, False), (False, True), (True, True)])
def test_gemm_epilogues(tall, cautious, use_wd):
    torch.manual_seed(2026)
    x = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(2, 128, 128, device="cuda", dtype=x.dtype)
    before = x.clone()
    # Binary-exact residual coefficient isolates the BF16 rounding boundary.
    expected = torch.baddbmm(x, b, x, beta=2.0)
    y = torch.empty_like(x)
    gemm_residual_(b, x, y, 2.0)
    assert torch.equal(y, expected)
    y = (y.mT if tall else y).contiguous()
    p = torch.randn_like(y, dtype=torch.float32)
    q = p.clone()
    lr = p.new_tensor(0.014)
    wd = p.new_tensor(0.001) if use_wd else None
    muon_apply_update(q, y, adjusted_lr=lr, wd_scale=wd, cautious_wd=cautious)
    gemm_apply_update_(b, x, p, 2.0, lr, wd, cautious)
    torch.testing.assert_close(p, q, atol=2e-7, rtol=1e-6)
    assert torch.equal(before, x)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("backend", ["triton", "cute"])
def test_gemm_epilogues_noncurrent_device(backend):
    from muonium.kernels.gemm_update import cute_apply_, cute_residual_
    from muonium.optim.algorithms.muon import _has_quack_epilogue

    if backend == "cute" and (
        not _has_quack_epilogue()
        or torch.cuda.get_device_capability(1) not in ((9, 0), (10, 0), (12, 0))
    ):
        pytest.skip("needs Quack and a supported architecture")

    with torch.cuda.device(0):
        x = torch.randn(2, 256, 512, device="cuda:1", dtype=torch.bfloat16)
        b = torch.eye(256, device=x.device, dtype=x.dtype).repeat(2, 1, 1)
        out = torch.empty_like(x)
        p = torch.randn(2, 512, 256, device=x.device)
        lr, wd = p.new_tensor(0.01), p.new_tensor(0.001)
        expected = torch.baddbmm(x, b, x, beta=2.0)
        u = expected.mT.float()
        target = p - (lr * u + wd * p * (p * u > 0))
        assert torch.cuda.current_device() == 0
        if backend == "triton":
            gemm_residual_(b, x, out, 2.0)
            assert torch.cuda.current_device() == 0
            gemm_apply_update_(b, x, p, 2.0, lr, wd, True)
        else:
            cute_residual_(b, x, out, 2.0)
            assert torch.cuda.current_device() == 0
            cute_apply_(b, x, p, 2.0, lr, wd)
        torch.cuda.synchronize(1)
        assert torch.cuda.current_device() == 0
        assert torch.equal(out, expected)
        torch.testing.assert_close(p, target, rtol=1e-6, atol=3e-7)


@pytest.mark.parametrize("shape", [(2048, 512), (512, 1536), (1024, 2048)])
def test_local_fusion_compiled_step(shape):
    from muonium.optim import Muon

    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 dispatch")
    torch.manual_seed(120)
    p = torch.nn.Parameter(torch.randn(shape, device="cuda"))
    q = torch.nn.Parameter(p.detach().clone())
    base = Muon([p], foreach=True, lr=0.01)
    fused = Muon([{"params": [q], "fused_gemm": True}], foreach=True, lr=0.01)
    for _ in range(3):
        grad = torch.randn_like(p)
        p.grad = grad
        q.grad = grad.clone()
        base.step()
        fused.step()
        assert torch.equal(p, q)
        assert torch.equal(base.state[p]["momentum_buffer"], fused.state[q]["momentum_buffer"])
        assert torch.equal(grad, q.grad)
    with torch.profiler.profile() as prof:
        fused.step()
        torch.cuda.synchronize()
    assert (
        sum(
            "_gemm_epilogue" in e.name
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        )
        == 5
    )


def _distributed_fallback(rank, world_size):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    from muonium.optim import Muon

    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(42)
    for shape in [(512, 512), (4, 512, 512)]:
        weight = torch.randn(shape, device="cuda")
        grad = torch.randn_like(weight)
        p = distribute_tensor(weight, mesh, [Shard(0)])
        q = p.clone()
        assert isinstance(q, DTensor)
        p.grad = distribute_tensor(grad, mesh, [Shard(0)])
        q.grad = p.grad.clone()
        base = Muon([p], foreach=True, lr=0.01)
        candidate = Muon([{"params": [q], "fused_gemm": True}], foreach=True, lr=0.01)
        base.step()
        candidate.step()
        assert torch.equal(p.full_tensor(), q.full_tensor())
        assert torch.equal(
            base.state[p]["momentum_buffer"].to_local(),
            candidate.state[q]["momentum_buffer"].to_local(),
        )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_fusion_preserves_distributed_path():
    from testkit import run_distributed

    run_distributed(_distributed_fallback, world_size=2, backend="nccl", device_type="cuda")


@pytest.mark.parametrize("cc", [(9, 0), (10, 0)])
def test_datacenter_fusion_selection(monkeypatch, cc):
    from muonium.optim.algorithms import muon

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: cc)
    monkeypatch.setattr(muon, "_has_quack_epilogue", lambda: True)
    monkeypatch.setenv("MUONIUM_GRAM_BACKEND", "auto")
    p = torch.empty(8, 2048, 1024, device="cuda")
    small = torch.empty(512, 1536, device="cuda")
    assert muon._gemm_backend([small] * 4, True) == "triton"
    assert muon._gemm_backend([small] * 2, False) == "triton"
    assert muon._gemm_backend([torch.empty(256, 768, device="cuda")], True) == "triton"
    assert muon._gemm_backend([p] * 8, True) == "cute"
    for shape, count in [((2048, 2048), 12), ((1024, 2048), 3), ((4096, 14336), 32)]:
        large = torch.empty(shape, device="cuda")
        expected = "cute" if cc == (10, 0) else None
        assert muon._gemm_backend([large] * count, True) == expected
    assert muon._gemm_backend([torch.empty(768, 1024, device="cuda")], True) == "cute"
    experts = torch.empty(2, 1024, 2048, device="cuda")
    assert muon._gemm_backend([experts] * 3, True) == "cute"
    assert muon._gemm_backend([p] * 8, False) is None
    assert muon._gemm_backend([p.mT] * 8, True) is None
    monkeypatch.setenv("MUONIUM_GRAM_BACKEND", "triton")
    assert muon._gemm_backend([p] * 8, True) is None
    monkeypatch.setenv("MUONIUM_GRAM_BACKEND", "auto")
    monkeypatch.setattr(muon, "_has_quack_epilogue", lambda: False)
    assert muon._gemm_backend([p] * 8, True) is None


def test_fusion_alignment_and_batch_bounds(monkeypatch):
    from muonium.optim.algorithms import muon

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    monkeypatch.setattr(muon, "_has_quack_epilogue", lambda: False)
    aligned = torch.empty(1024, 2048, device="cuda:0")
    assert muon._gemm_backend([aligned] * 7, True) == "triton"
    assert muon._gemm_backend([torch.empty(3, 5, 128, 128, device="cuda")], False) == "triton"
    assert (
        muon._gemm_backend([torch.empty(255, 128, 128, device="cuda")] * 257, True) == "triton"
    )
    assert muon._gemm_backend([torch.empty(256, 128, 128, device="cuda")] * 256, True) is None
    for shape in [(0, 128, 128), (0, 128), (512, 0), (128,), (192, 512), (256, 385)]:
        assert muon._gemm_backend([torch.empty(shape, device="cuda")], True) is None
    assert muon._gemm_backend([], True) is None
    assert muon._gemm_backend([aligned, aligned[:512]], True) is None
    assert muon._gemm_backend([aligned.mT], True) is None
    assert muon._gemm_backend([aligned.half()], True) is None
    assert muon._gemm_backend([torch.empty(128, 128)], True) is None
    if torch.cuda.device_count() >= 2:
        other = torch.empty_like(aligned, device="cuda:1")
        assert muon._gemm_backend([aligned, other], True) is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    assert muon._gemm_backend([aligned], True) is None


@pytest.mark.parametrize("offset", [0, 1])
def test_optional_cute_update(offset):
    from muonium.kernels.gemm_update import cute_apply_, cute_residual_
    from muonium.optim.algorithms.muon import _has_quack_epilogue

    if not _has_quack_epilogue() or torch.cuda.get_device_capability() not in (
        (9, 0),
        (10, 0),
        (12, 0),
    ):
        pytest.skip("needs Quack and a supported architecture")
    torch.manual_seed(779)
    x = torch.randn(2, 256, 512, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(2, 256, 256, device="cuda", dtype=x.dtype)
    beta = 3.4445
    expected = torch.baddbmm(x, b, x, beta=beta)
    y = torch.empty_like(x)
    cute_residual_(b, x, y, beta)
    torch.testing.assert_close(y, expected, rtol=0.008, atol=1e-4)
    p = torch.randn(x.numel() + offset, device="cuda")[offset:].view(2, 512, 256)
    q = p.clone()
    lr = p.new_tensor(0.01)
    wd = p.new_tensor(0.001)
    muon_apply_update(q, y.mT.contiguous(), adjusted_lr=lr, wd_scale=wd, cautious_wd=True)
    cute_apply_(b, x, p, beta, lr, wd)
    torch.testing.assert_close(p, q, rtol=1e-6, atol=3e-7)
