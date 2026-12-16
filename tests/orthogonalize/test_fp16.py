import pytest
import torch

from muonium.orthogonalize import foreach_zeropower, zeropower
from muonium.orthogonalize.polar_express import POLAR_EXPRESS_COEFFS


def reference(x, steps):
    tall = x.size(-2) > x.size(-1)
    x = x.mT if tall else x
    x = x / (torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True) * 1.02).clamp_min(1e-6)
    for a, b, c in POLAR_EXPRESS_COEFFS[:steps]:
        r = x @ x.mT
        x = a * x + (b * r + c * (r @ r)) @ x
    return x.mT if tall else x


@pytest.mark.parametrize("strategy", ["polar_express_fp16", "gram_restart_fp16"])
@pytest.mark.parametrize("steps", range(6))
@pytest.mark.parametrize("shape", [(32, 96), (3, 64, 32), (2, 2, 32, 32)])
def test_fp16_iteration(strategy, steps, shape):
    torch.manual_seed(42)
    x = torch.randn(shape) * 1e5
    x[..., 0, :] = 0
    original = x.clone()
    out = zeropower(x, steps=steps, strategy=strategy)
    ref = reference(x, steps)
    assert torch.equal(x, original)
    assert out.shape == x.shape and out.dtype == torch.float16
    assert (out.float() - ref).norm() / ref.norm() < 0.025


@pytest.mark.parametrize("strategy", ["polar_express_fp16", "gram_restart_fp16"])
def test_fp16_limits(strategy):
    x = torch.zeros(32, 64)
    assert not any(u.count_nonzero() for u in foreach_zeropower([x, x], strategy=strategy))
    with pytest.raises(ValueError, match="schedule"):
        zeropower(x, strategy=strategy, coefficients=[(1, 2, 3)])
    with pytest.raises(ValueError, match="schedule"):
        zeropower(x, strategy=strategy, steps=6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("strategy", ["polar_express_fp16", "gram_restart_fp16"])
def test_fast_fp16(strategy):
    torch.manual_seed(42)
    x = torch.randn(2, 1024, 2048, device="cuda")
    out = torch.compile(lambda v: zeropower(v, strategy=strategy), fullgraph=True)(x)
    ref = reference(x.cpu(), 5)
    assert (out.cpu().float() - ref).norm() / ref.norm() < 0.025


def _padding_worker(rank, world_size):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(3)
    full = torch.randn(32, 64)
    shard = distribute_tensor(full, mesh, [Shard(0)])
    for strategy in ("polar_express_fp16", "gram_restart_fp16"):
        # One matrix leaves an owner with padding only during the reverse exchange.
        (result,) = foreach_zeropower([shard], strategy=strategy)
        assert isinstance(result, DTensor)
        assert result.dtype == torch.float16
        ref = reference(full.bfloat16().float(), 5)
        assert (result.full_tensor().float() - ref).norm() / ref.norm() < 0.025


def test_padding_rank_fp16():
    from testkit import run_distributed

    run_distributed(_padding_worker, world_size=2)


def test_low_rank_rounding():
    # A rank-one input has many near-zero singular values. Tiny perturbations
    # along those directions can grow rapidly under the PE polynomials.
    from muonium.orthogonalize.polar_express import pe_loop

    torch.manual_seed(99)
    x = torch.randn(128, 1) @ torch.randn(1, 512)
    ref = reference(x, 5)
    bf16 = getattr(pe_loop, "__wrapped__", pe_loop)(x.bfloat16())
    baseline = (bf16.float() - ref).norm()
    for strategy in ("polar_express_fp16", "gram_restart_fp16"):
        out = zeropower(x, strategy=strategy)
        assert (out.float() - ref).norm() < baseline


@pytest.mark.parametrize("restart", [False, True])
def test_fp16_gram_scratch_is_reused(monkeypatch, restart):
    from muonium.orthogonalize import polar_express

    # Keep every output alive so transient allocations cannot recycle addresses.
    writes = {False: [], True: []}

    def record_gram(v, out, *, polynomial=None):
        assert v.data_ptr() != out.data_ptr()
        writes[polynomial is not None].append(out)
        if polynomial is None:
            out.copy_(v @ v.mT)
        else:
            b, c = polynomial
            out.copy_(torch.baddbmm(v, v, v.mT, beta=b, alpha=c))

    monkeypatch.setattr(polar_express, "gram_", record_gram)
    torch.manual_seed(41)
    x = torch.randn(2, 16, 32)
    result = polar_express.fp16_polar(x, use_triton=True, steps=5, eps=1e-6, restart=restart)
    expected = polar_express.fp16_polar(x, use_triton=False, steps=5, eps=1e-6, restart=restart)
    assert torch.equal(result, expected)
    assert len(writes[False]) == (2 if restart else 5)
    assert len(writes[True]) == 5
    for outputs in writes.values():
        assert all(t is outputs[0] for t in outputs)
    assert writes[False][0].data_ptr() != writes[True][0].data_ptr()


def _precision_gradients():
    # These values are distinct in FP16 after normalization, but both round to
    # the same BF16 value before normalization. The second scale exceeds FP16.
    eye = torch.eye(128, device="cuda")
    grad = torch.cat([eye * (1 + 2**-9), eye * (1 - 2**-9)], dim=1)
    return torch.stack([grad, grad * 2**22])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("strategy", ["polar_express_fp16", "gram_restart_fp16"])
def test_fp16_foreach_normalizes_before_rounding(strategy):
    from muonium import Muon

    grads = _precision_gradients()
    # Unit effective LR and zero initial weights expose the first update directly.
    updates = []
    for compile_step in (False, True):
        params = [torch.zeros_like(g) for g in grads]
        opt = Muon(
            params,
            lr=1.0,
            wd=0.0,
            momentum=0.5,
            nesterov=False,
            foreach=True,
            compile=compile_step,
            orthogonalization_strategy=strategy,
        )
        for p, g in zip(params, grads, strict=True):
            p.grad = g.clone()
        opt.step()
        updates.append(-torch.stack(params))
        for p, g in zip(params, grads, strict=True):
            assert torch.equal(opt.state[p]["momentum_buffer"], g * 0.5)
    assert torch.equal(updates[0], updates[1])
    ref = reference(grads * 0.5, 5)
    rounded = reference((grads * 0.5).bfloat16().float(), 5)
    for u, expected, truncated in zip(updates[0], ref, rounded, strict=True):
        assert torch.isfinite(u).all()
        assert not torch.equal(u[:, :128], u[:, 128:])
        assert (u - expected).norm() < (u - truncated).norm()


def _local_fp16_worker(rank, world_size):
    from itertools import product

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    from muonium import Muon

    mesh = init_device_mesh("cuda", (world_size,))
    grads = _precision_gradients()
    strategies = ("polar_express_fp16", "gram_restart_fp16")
    for strategy, compile_step in product(strategies, (False, True)):
        p = distribute_tensor(torch.zeros_like(grads), mesh, [Shard(0)])
        p.grad = distribute_tensor(grads, mesh, [Shard(0)])
        opt = Muon(
            [p],
            lr=1.0,
            wd=0.0,
            momentum=0.5,
            nesterov=False,
            foreach=True,
            compile=compile_step,
            orthogonalization_strategy=strategy,
        )
        opt.step()
        local = grads[rank : rank + 1] * 0.5
        expected = zeropower(local, strategy=strategy)
        assert not torch.equal(expected[..., :128], expected[..., 128:])
        assert torch.equal(-p.to_local(), expected.float())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_local_expert_waves_keep_fp32_directions():
    from testkit import run_distributed

    run_distributed(_local_fp16_worker, world_size=2, backend="nccl", device_type="cuda")
