"""Equivalence tests for the foreach driver against the per-parameter reference.

The batched driver lives on ``Muon`` itself behind the per-group ``foreach``
flag: the shell
does device/shape grouping and CPU offload and delegates the math to the
group's algorithm's ``foreach_update``. The batched update must produce the
*same* parameter trajectory as the per-parameter reference loop
(``foreach=False``) for the same config and inputs.

This pins the weight-decay semantics in particular: the foreach path must apply
``weight_decay`` (with cautious masking) into the update direction exactly as the
reference does, not a decoupled ``1 - lr*lr`` shrink that ignores ``weight_decay``
and ``cautious_wd``.

Both paths orthogonalize via the CUDA-only Triton kernel, so these are
``@requires_cuda``.
"""

from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from testkit import run_distributed
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

import muonium.optim.algorithms.base as algo_base
import muonium.optim.optim as optim_module
from muonium.optim.algorithms import get_algorithm
from muonium.optim.optim import Muon
from muonium.orthogonalize import OrthogonalizationStrategy

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
requires_2_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires >= 2 CUDA devices"
)


def assert_close(actual, expected, *, rtol, atol, max_mismatch_pct, msg=None):
    """float32 closeness check tolerating a small fraction of mismatched elements
    (bf16 orthogonalization produces a few near-zero outliers)."""
    actual = actual.detach().to(torch.float32)
    expected = expected.detach().to(torch.float32)
    mismatched = ~torch.isclose(actual, expected, rtol=rtol, atol=atol)
    pct = 100.0 * mismatched.sum().item() / max(mismatched.numel(), 1)
    if pct > max_mismatch_pct:
        raise AssertionError(
            (msg or "")
            + f"\n{pct:.4f}% of elements mismatched (allowed {max_mismatch_pct:.4f}%) "
            f"at rtol={rtol}, atol={atol}"
        )


# Includes a duplicated shape so the foreach path actually batches two tensors
# into one ``foreach_zeropower`` call (the interesting case vs. the per-param ref).
SHAPES = [(32, 16), (32, 16), (16, 32), (24, 24)]

# bf16 orthogonalization accumulated over a few steps: loose elementwise budget.
# The cautious-WD mask is discrete, so a few mask bits near ``u*p == 0`` flip when
# the batched kernel differs from the per-param one at the bf16 level — hence the
# few-percent budget. The buggy ``1 - lr*lr`` decay diverges on ~all elements, well
# above this.
RTOL = 1e-2
ATOL = 3e-2
MAX_MISMATCH_PCT = 5.0


def _make_params(shapes, device, seed=0):
    gen = torch.Generator(device=device).manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, device=device, generator=gen)) for s in shapes]


def test_foreach_batch_size_chunks_same_shape_group(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        optim_module,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )

    def fake_foreach_update(p, g, state, lr_ratios, **kwargs):
        calls.append((len(p), [tuple(t.shape) for t in g]))

    monkeypatch.setattr(get_algorithm("muon"), "foreach_update", fake_foreach_update)
    params = [nn.Parameter(torch.ones(2, 2)) for _ in range(5)]
    for p in params:
        p.grad = torch.full_like(p, 0.5)

    Muon(params, foreach=True, batch_size=2).step()

    assert calls == [
        (2, [(2, 2), (2, 2)]),
        (2, [(2, 2), (2, 2)]),
        (1, [(2, 2)]),
    ]


def test_foreach_step_with_all_none_grads_is_noop(monkeypatch) -> None:
    def fail_foreach_update(*args, **kwargs):
        raise AssertionError("foreach_update should not be called")

    monkeypatch.setattr(get_algorithm("muon"), "foreach_update", fail_foreach_update)
    params = [nn.Parameter(torch.ones(2, 2)) for _ in range(2)]
    before = [p.detach().clone() for p in params]
    optimizer = Muon(params, foreach=True)

    optimizer.step()

    for p, expected in zip(params, before, strict=True):
        torch.testing.assert_close(p, expected)
        assert p not in optimizer.state


def test_foreach_mixed_dtype_params_are_grouped_separately(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        optim_module,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )

    def fake_foreach_update(p, g, state, lr_ratios, **kwargs):
        calls.append((p[0].dtype, g[0].dtype, state["momentum_buffer"][0].dtype, len(p)))

    monkeypatch.setattr(get_algorithm("muon"), "foreach_update", fake_foreach_update)
    fp32 = nn.Parameter(torch.ones(2, 2, dtype=torch.float32))
    bf16 = nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
    fp32.grad = torch.full_like(fp32, 0.5)
    bf16.grad = torch.full_like(bf16, 0.5)

    Muon([fp32, bf16], foreach=True).step()

    assert sorted(calls, key=lambda call: str(call[0])) == [
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, 1),
        (torch.float32, torch.float32, torch.float32, 1),
    ]


def test_external_torch_compile_captures_heterogeneous_foreach_groups(monkeypatch) -> None:
    monkeypatch.setattr(
        optim_module,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )
    kernel_groups = []
    baseline = get_algorithm("muon")
    original_foreach_update = baseline.foreach_update

    def stack_identity(grads, **_kwargs):
        return list(torch.stack(grads).unbind())

    def recording_foreach_update(params, *args, **kwargs):
        kernel_groups.append((tuple(params[0].shape), params[0].dtype, len(params)))
        return original_foreach_update(params, *args, **kwargs)

    monkeypatch.setattr(algo_base, "foreach_zeropower", stack_identity)
    monkeypatch.setattr(baseline, "foreach_update", recording_foreach_update)
    params = [
        nn.Parameter(torch.ones(2, 2)),
        nn.Parameter(torch.ones(3, 2)),
        nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16)),
    ]
    optimizer = Muon(params, foreach=True, lr=0.1, wd=0.0, momentum=0.0, nesterov=False)
    graphs = []

    def fail_nested_compile(*args, **kwargs):
        raise AssertionError("external compilation must use the raw foreach kernel")

    def recording_backend(graph_module, _example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    optimizer._muon_impls["muon"] = fail_nested_compile

    @torch.compile(backend=recording_backend)
    def compiled_step():
        optimizer.step()

    for p in params:
        p.grad = torch.full_like(p, 0.5)
    compiled_step()

    assert graphs
    assert sorted(kernel_groups, key=lambda group: (str(group[1]), group[0])) == [
        ((2, 2), torch.bfloat16, 1),
        ((2, 2), torch.float32, 1),
        ((3, 2), torch.float32, 1),
    ]
    for p in params:
        assert not torch.equal(p, torch.ones_like(p))


@requires_cuda
def test_external_torch_compile_runs_real_foreach_kernel_on_cuda() -> None:
    params = _make_params([(32, 16), (32, 16)], "cuda")
    before = [p.detach().clone() for p in params]
    for p in params:
        p.grad = torch.randn_like(p)
    optimizer = Muon(
        params,
        foreach=True,
        lr=0.1,
        wd=0.0,
        momentum=0.0,
        nesterov=False,
        orthogonalization_strategy="newton_schulz",
    )

    def fail_nested_compile(*args, **kwargs):
        raise AssertionError("external compilation must use the raw foreach kernel")

    optimizer._muon_impls["muon"] = fail_nested_compile

    @torch.compile
    def compiled_step():
        optimizer.step()

    compiled_step()

    for p, old_p in zip(params, before, strict=True):
        assert not torch.equal(p, old_p)


def test_register_dtensor_foreach_ops_is_idempotent() -> None:
    optim_module._register_dtensor_foreach_ops()
    optim_module._register_dtensor_foreach_ops()

    assert getattr(torch.ops.aten._foreach_sign_.default, "_dtensor_registered") is True


def _foreach_sign_dtensor_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    fulls = [
        torch.linspace(-4, 3, steps=8).view(4, 2),
        torch.linspace(3, -4, steps=8).view(4, 2),
    ]
    ds = [distribute_tensor(f.clone(), mesh, [Shard(0)]) for f in fulls]

    torch._foreach_sign_(cast(list[torch.Tensor], ds))

    for d, full in zip(ds, fulls, strict=True):
        torch.testing.assert_close(d.full_tensor(), full.sign())


def test_registered_dtensor_foreach_sign_smoke() -> None:
    run_distributed(_foreach_sign_dtensor_worker, world_size=2)


@requires_cuda
@pytest.mark.parametrize("strategy", ["newton_schulz", "polar_express"])
@pytest.mark.parametrize("cautious", [True, False])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("wd", [0.0, 0.3])
def test_foreach_matches_base_muon(
    wd: float,
    nesterov: bool,
    cautious: bool,
    strategy: OrthogonalizationStrategy,
) -> None:
    device = "cuda"

    ref_params = _make_params(SHAPES, device, seed=0)
    fe_params = _make_params(SHAPES, device, seed=0)
    for r, f in zip(ref_params, fe_params, strict=True):
        assert torch.equal(r, f), "optimizers must start from identical parameters"

    # lr and wd are deliberately distinct so the buggy decoupled shrink (which used
    # ``1 - lr*lr``) cannot coincide with the correct ``lr_ratio*lr*wd`` term.
    kwargs: dict[str, Any] = dict(
        lr=0.2,
        wd=wd,
        nesterov=nesterov,
        use_cautious_wd=cautious,
        orthogonalization_strategy=strategy,
    )
    ref = Muon(ref_params, foreach=False, **kwargs)
    fe = Muon(fe_params, foreach=True, **kwargs)

    grad_gen = torch.Generator(device=device).manual_seed(123)
    for _ in range(3):
        # Identical gradients for both optimizers each step. Both paths mutate the
        # grad tensor in place, so each optimizer gets its own clone.
        grads = [torch.randn(s, device=device, generator=grad_gen) for s in SHAPES]
        for p, g in zip(ref_params, grads, strict=True):
            p.grad = g.clone()
        for p, g in zip(fe_params, grads, strict=True):
            p.grad = g.clone()

        ref.step()
        fe.step()

    for i, (r, f) in enumerate(zip(ref_params, fe_params, strict=True)):
        assert_close(
            f,
            r,
            rtol=RTOL,
            atol=ATOL,
            max_mismatch_pct=MAX_MISMATCH_PCT,
            msg=f"foreach driver diverged from reference for param {i} (shape {tuple(r.shape)})",
        )


# --- distributed: the foreach driver on DTensor parameters -------------------------
#
# Spawns an nccl world (one rank per GPU) and runs a foreach-driver step on parameters
# sharded across the mesh, checking the result matches a single-process foreach
# step on the equivalent full tensors. This exercises the batched foreach DTensor
# path (``foreach_zeropower`` with its ``redistribute``/``from_local`` round-trips).
# GPU-only: the foreach path moves tensors to CUDA and orthogonalizes via Triton.
#
# NOTE: ``full_tensor()`` is a collective — every rank must call it (never guard the
# comparison behind ``if rank == 0``, or the ranks desync and deadlock).

DIST_SHAPES = [(8, 16), (8, 16), (16, 8)]  # per-rank-dim-0 size is scaled by world_size


def _muon_foreach_dtensor_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(0)
    fulls = [torch.randn(n * world_size, m, device="cuda") for n, m in DIST_SHAPES]
    grads = [torch.randn_like(f) for f in fulls]

    # Distributed: params + grads sharded on dim 0 across the mesh.
    dparams = [nn.Parameter(distribute_tensor(f.clone(), mesh, [Shard(0)])) for f in fulls]
    for p, g in zip(dparams, grads, strict=True):
        p.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
    Muon(dparams, foreach=True, lr=0.1, wd=0.0).step()

    # Reference: identical step on full tensors (runs the same on every rank).
    rparams = [nn.Parameter(f.clone()) for f in fulls]
    for p, g in zip(rparams, grads, strict=True):
        p.grad = g.clone()
    Muon(rparams, foreach=True, lr=0.1, wd=0.0).step()

    for dp, rp in zip(dparams, rparams, strict=True):
        dparam = dp.data
        assert isinstance(dparam, DTensor)
        assert_close(
            dparam.full_tensor(),
            rp,
            rtol=RTOL,
            atol=ATOL,
            max_mismatch_pct=MAX_MISMATCH_PCT,
        )


def _muon_foreach_3d_fsdp_uses_fast_path_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(0)
    called_fast_path = False
    original_fast_path = algo_base.foreach_zeropower_3d_fsdp

    def recording_fast_path(*args, **kwargs):
        nonlocal called_fast_path
        called_fast_path = True
        return original_fast_path(*args, **kwargs)

    cast(Any, algo_base).foreach_zeropower_3d_fsdp = recording_fast_path
    fulls = [torch.randn(4 * world_size, 16, 8, device="cuda") for _ in range(2)]
    grads = [torch.randn_like(f) for f in fulls]
    dparams = [nn.Parameter(distribute_tensor(f.clone(), mesh, [Shard(0)])) for f in fulls]
    for p, g in zip(dparams, grads, strict=True):
        p.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])

    Muon(
        [{"params": dparams, "flatten": False}],
        foreach=True,
        lr=0.01,
        wd=0.0,
        orthogonalization_strategy="newton_schulz",
    ).step()

    assert called_fast_path


def _dtensor_nesterov_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(913)
    refs = _make_params([(4, 32, 16)] * 2, "cuda")
    params = [
        nn.Parameter(distribute_tensor(p.detach().clone(), mesh, [Shard(0)])) for p in refs
    ]
    opt = Muon(params, foreach=True, nesterov=True, lr=0.1, wd=0.0)
    ref_opt = Muon(refs, foreach=True, nesterov=True, lr=0.1, wd=0.0)
    moments = [torch.zeros_like(p) for p in refs]

    for _ in range(3):
        grads = [torch.randn_like(p) for p in refs]
        before = [p.detach().clone() for p in refs]
        distributed_before = [cast(DTensor, p.detach()).full_tensor().clone() for p in params]
        for p, ref, g, m in zip(params, refs, grads, moments, strict=True):
            p.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
            ref.grad = g.clone()
            m.lerp_(g, 0.05)
        opt.step()
        ref_opt.step()
        for p, ref, old, d_old, g, m in zip(
            params, refs, before, distributed_before, grads, moments, strict=True
        ):
            state = opt.state[p]["momentum_buffer"]
            assert isinstance(state, DTensor) and state.placements == (Shard(0),)
            torch.testing.assert_close(state.full_tensor(), m)
            torch.testing.assert_close(p.grad.full_tensor(), g, rtol=0, atol=0)
            torch.testing.assert_close(
                cast(DTensor, p.detach()).full_tensor() - d_old, ref - old, rtol=1e-2, atol=2e-3
            )


@requires_cuda
def test_foreach_dtensor_nesterov_step() -> None:
    run_distributed(_dtensor_nesterov_worker, world_size=1, backend="nccl", device_type="cuda")


@requires_2_gpus
def test_foreach_dtensor_matches_single_process() -> None:
    run_distributed(
        _muon_foreach_dtensor_worker, world_size=2, backend="nccl", device_type="cuda"
    )


@requires_2_gpus
def test_foreach_dtensor_3d_fsdp_uses_fast_path() -> None:
    run_distributed(
        _muon_foreach_3d_fsdp_uses_fast_path_worker,
        world_size=2,
        backend="nccl",
        device_type="cuda",
    )


@requires_cuda
def test_foreach_cpu_offload_matches_cuda_step() -> None:
    shape = (32, 16)
    torch.manual_seed(0)
    cpu_param = nn.Parameter(torch.randn(shape))
    cuda_param = nn.Parameter(cpu_param.detach().clone().cuda())
    grad = torch.randn(shape)
    cpu_param.grad = grad.clone()
    cuda_param.grad = grad.clone().cuda()

    kwargs: dict[str, Any] = dict(lr=0.1, wd=0.0, orthogonalization_strategy="newton_schulz")
    Muon([cpu_param], foreach=True, **kwargs).step()
    Muon([cuda_param], foreach=True, **kwargs).step()

    assert cpu_param.device.type == "cpu"
    assert cpu_param.grad.device.type == "cpu"
    assert_close(
        cpu_param,
        cuda_param.cpu(),
        rtol=RTOL,
        atol=ATOL,
        max_mismatch_pct=MAX_MISMATCH_PCT,
    )


@requires_cuda
def test_foreach_maximize_reused_grad_keeps_maximize_direction(monkeypatch) -> None:
    monkeypatch.setattr(algo_base, "foreach_zeropower", lambda g, **_: g)
    p = nn.Parameter(torch.ones(2, 2, device="cuda"))
    grad = torch.full_like(p, 0.5)
    p.grad = grad
    optimizer = Muon(
        [p], foreach=True, lr=0.1, wd=0.0, momentum=0.0, nesterov=False, maximize=True
    )

    optimizer.step()
    after_first = p.detach().clone()
    optimizer.step()

    torch.testing.assert_close(grad, torch.full_like(grad, 0.5))
    torch.testing.assert_close(after_first, torch.full_like(after_first, 1.05))
    torch.testing.assert_close(p, torch.full_like(p, 1.10))


@pytest.mark.parametrize("algorithm", ["muon", "normuon", "muonh"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_foreach_nesterov_does_not_mutate_grad(
    monkeypatch, algorithm: str, dtype: torch.dtype
) -> None:
    monkeypatch.setattr(
        optim_module,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )
    monkeypatch.setattr(algo_base, "foreach_zeropower", lambda gs, **_: [g.clone() for g in gs])
    p = nn.Parameter(torch.randn(4, 4, dtype=dtype))
    grad = torch.randn(4, 4, dtype=dtype)
    expected_grad = grad.clone()
    p.grad = grad

    Muon(
        [{"params": [p], "algorithm": algorithm}],
        foreach=True,
        lr=0.1,
        wd=0.0,
        momentum=0.9,
        nesterov=True,
    ).step()

    torch.testing.assert_close(p.grad, expected_grad, rtol=0, atol=0)


def test_foreach_muon_runs_wd_and_lr_scaling_in_fp32(monkeypatch) -> None:
    monkeypatch.setattr(
        optim_module,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )
    monkeypatch.setattr(algo_base, "zeropower", lambda g, **_: g.bfloat16())
    monkeypatch.setattr(
        algo_base, "foreach_zeropower", lambda gs, **_: [g.bfloat16() for g in gs]
    )
    torch.manual_seed(0)
    ref_p = nn.Parameter(torch.randn(8, 4, dtype=torch.float32))
    fe_p = nn.Parameter(ref_p.detach().clone())
    grad = torch.randn(8, 4, dtype=torch.float32)
    ref_p.grad = grad.clone()
    fe_p.grad = grad.clone()

    Muon([ref_p], foreach=False, lr=1e-4, wd=0.1, momentum=0.0, nesterov=False).step()
    Muon([fe_p], foreach=True, lr=1e-4, wd=0.1, momentum=0.0, nesterov=False).step()

    torch.testing.assert_close(fe_p.detach(), ref_p.detach(), rtol=1e-6, atol=1e-7)


def _group_muon_tensors_dtensor_placements_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    p0 = nn.Parameter(distribute_tensor(torch.ones(8, 8), mesh, [Shard(0)]))
    p1 = nn.Parameter(distribute_tensor(torch.ones(8, 8), mesh, [Shard(1)]))
    g0 = distribute_tensor(torch.ones(8, 8), mesh, [Shard(0)])
    g1 = distribute_tensor(torch.ones(8, 8), mesh, [Shard(1)])
    plain_p = nn.Parameter(torch.ones(8, 8))
    plain_g = torch.ones(8, 8)

    groups = optim_module._group_muon_tensors(
        [p0, p1, plain_p],
        [g0, g1, plain_g],
        {"momentum_buffer": [g0.clone(), g1.clone(), plain_g.clone()]},
        [torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0)],
    )

    assert len(groups) == 3
    for _, gp, _, _, _ in groups:
        assert len(gp) == 1


def test_group_muon_tensors_partitions_dtensor_placements() -> None:
    run_distributed(_group_muon_tensors_dtensor_placements_worker, world_size=2)


@requires_cuda
@pytest.mark.parametrize("shared_storage", [False, True])
def test_cpu_offload_copy_back_ready_on_return(monkeypatch, shared_storage):
    import copy

    torch.manual_seed(17)
    # Pinned destinations on a non-default stream exercise the copy completion fence.
    starts = [torch.randn(32, 64) for _ in range(3)]

    def build():
        tensors = torch.stack(starts).pin_memory().unbind() if shared_storage else starts
        params = [nn.Parameter(x.pin_memory()) for x in tensors]
        opt = Muon(params, foreach=True, batch_size=2)
        return params, opt

    def old_copy(destinations, sources):
        for dst, src in zip(destinations, sources, strict=True):
            dst.copy_(src.to(dst.device))

    expected, reference = build()
    actual, optimizer = build()
    with torch.cuda.stream(torch.cuda.Stream()):
        for step in range(3):
            if step == 1:
                actual, optimizer = build()
                with torch.no_grad():
                    for dst, src in zip(actual, expected, strict=True):
                        dst.copy_(src)
                optimizer.load_state_dict(copy.deepcopy(reference.state_dict()))
                for opt in (optimizer, reference):
                    opt.param_groups[0]["lr"].fill_(0.005)
            for a, e in zip(actual, expected, strict=True):
                e.grad = torch.randn_like(e)
                a.grad = e.grad.clone()
            with monkeypatch.context() as patch:
                patch.setattr(optim_module, "_offload_copy_back_", old_copy)
                reference.step()
            optimizer.step()
            for a, e in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, e, rtol=0, atol=0)
                torch.testing.assert_close(optimizer.state[a], reference.state[e], rtol=0, atol=0)


@requires_cuda
def test_cpu_offload_uses_fallback_copy_for_strided_layouts(monkeypatch):
    def unexpected(*args):
        raise AssertionError("strided batch used the contiguous copy-back path")

    monkeypatch.setattr(optim_module, "_offload_copy_back_", unexpected)
    weight = torch.randn(16, 32, dtype=torch.float32)
    p = nn.Parameter(weight.T)
    p.grad = torch.randn_like(p)
    Muon([{"params": [p], "algorithm": "muon"}], foreach=True).step()


@requires_cuda
@pytest.mark.parametrize(
    ("algorithm", "dtype"),
    [
        ("muon", torch.bfloat16),
        ("muon", torch.float16),
        ("muonc", torch.float32),
        ("normuon", torch.bfloat16),
        ("muonh", torch.bfloat16),
        ("normuonh", torch.float32),
        ("dimuon", torch.float32),
        ("adamh", torch.bfloat16),
    ],
)
def test_cpu_offload_uses_batched_copy_back_for_all_dtypes_and_variants(
    monkeypatch, algorithm, dtype
):
    torch.manual_seed(17)
    weight = torch.randn(16, 32, dtype=dtype)
    grad = torch.randn(16, 32, dtype=dtype)

    p_ref = nn.Parameter(weight.clone())
    p_ref.grad = grad.clone()
    ref_opt = Muon([{"params": [p_ref], "algorithm": algorithm}], foreach=True)

    p_act = nn.Parameter(weight.clone())
    p_act.grad = grad.clone()
    act_opt = Muon([{"params": [p_act], "algorithm": algorithm}], foreach=True)

    def old_copy(destinations, sources):
        for dst, src in zip(destinations, sources, strict=True):
            dst.copy_(src.to(dst.device))

    with monkeypatch.context() as patch:
        patch.setattr(optim_module, "_offload_copy_back_", old_copy)
        ref_opt.step()

    calls = 0
    real_copy_back = optim_module._offload_copy_back_

    def spy_copy_back(destinations, sources):
        nonlocal calls
        calls += 1
        return real_copy_back(destinations, sources)

    with monkeypatch.context() as patch:
        patch.setattr(optim_module, "_offload_copy_back_", spy_copy_back)
        act_opt.step()

    assert calls >= 1
    assert all(t.is_pinned() for t in act_opt.state[p_act].values())
    torch.testing.assert_close(p_act, p_ref, rtol=0, atol=0)
    torch.testing.assert_close(act_opt.state[p_act], ref_opt.state[p_ref], rtol=0, atol=0)


def test_offload_copy_back_handles_empty_and_mismatched_lists():
    assert optim_module._offload_copy_back_([], []) is None
    with pytest.raises(ValueError, match="same length"):
        optim_module._offload_copy_back_([torch.zeros(2)], [])
    with pytest.raises(ValueError, match="same length"):
        optim_module._offload_copy_back_([], [torch.zeros(2)])


@requires_cuda
@pytest.mark.parametrize(
    ("algorithm", "dtype", "strided"),
    [
        ("muon", torch.float32, False),
        ("muon", torch.float32, True),
        ("normuon", torch.bfloat16, False),
        ("normuon", torch.bfloat16, True),
    ],
)
def test_offload_pins_state_and_every_transfer_after_reload(tmp_path, algorithm, dtype, strided):
    import io
    import json

    storage = torch.randn(2, 32, 16, dtype=dtype)
    p = nn.Parameter(storage[1].T if strided else storage[1])
    ptr = p.data_ptr()
    opt = Muon([{"params": [p], "algorithm": algorithm}], foreach=True)
    assert opt.param_groups[0]["lr"].is_pinned()
    with torch.cuda.stream(torch.cuda.Stream()):
        p.grad = torch.randn_like(p)
        opt.step()
        assert all(t.is_pinned() for t in opt.state[p].values())

        # Real serialization restores pageable storage. Exercise the public loader.
        checkpoint = io.BytesIO()
        torch.save(opt.state_dict(), checkpoint)
        checkpoint.seek(0)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        # Even environments whose serializer preserves pinning must exercise a
        # legacy pageable checkpoint.
        for values in [*state["state"].values(), *state["param_groups"]]:
            for name, tensor in values.items():
                if isinstance(tensor, torch.Tensor):
                    values[name] = torch.empty_like(tensor, pin_memory=False).copy_(tensor)
        opt.load_state_dict(state)
        assert all(t.is_pinned() for t in opt.state[p].values())
        assert opt.param_groups[0]["lr"].is_pinned()
        grad = torch.randn_like(p)
        p.grad = grad
        opt.step()  # Warm any post-load compilation before collecting copy events.
        before = storage.clone()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            opt.step()
        trace = tmp_path / "offload.json"
        prof.export_chrome_trace(str(trace))
        names = {
            e["name"] for e in json.loads(trace.read_text())["traceEvents"]
            if e.get("cat") == "gpu_memcpy"
        }
        assert any("Pinned -> Device" in name for name in names), names
        assert any("Device -> Pinned" in name for name in names), names
        assert all("Pageable" not in name for name in names), names
        assert p.data_ptr() == ptr and p.grad is grad
        assert torch.equal(storage[0], before[0])
        assert not torch.equal(storage[1], before[1])


@requires_cuda
def test_outer_compile_offload_initializes_pinned_state():
    p = nn.Parameter(torch.randn(32, 16))
    p.grad = torch.randn_like(p)
    optimizer = Muon([p], foreach=True)
    step = torch.compile(optimizer.step)
    step()
    step()
    assert all(t.is_pinned() for t in optimizer.state[p].values())
