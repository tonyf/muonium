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
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
from testkit import run_distributed
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

import muonium.optim.algorithms.base as algo_base
import muonium.optim.algorithms.split as algo_split
import muonium.optim.driver as optim_driver
import muonium.optim.optim as optim_module
import muonium.optim.pipeline as optim_pipeline
import muonium.optim.workspace as optim_workspace
import muonium.orthogonalize.distributed as orth_dist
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
        optim_driver,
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
        optim_driver,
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
        optim_driver,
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

    monkeypatch.setattr(algo_split, "foreach_zeropower", stack_identity)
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

    assert cast(Any, torch.ops.aten._foreach_sign_.default)._dtensor_registered is True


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
    kwargs: dict[str, Any] = {
        "lr": 0.2,
        "wd": wd,
        "nesterov": nesterov,
        "use_cautious_wd": cautious,
        "orthogonalization_strategy": strategy,
    }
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
            msg=(
                f"foreach driver diverged from reference for param {i} "
                f"(shape {tuple(r.shape)})"
            ),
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
    fulls = [torch.randn(4 * world_size, 16, 8, device="cuda") for _ in range(2)]
    grads = [torch.randn_like(f) for f in fulls]

    orig_a2a = funcol.all_to_all_single
    orig_ag = funcol.all_gather_tensor
    orig_redist = DTensor.redistribute

    for compile_flag in (False, True):
        a2a_calls = 0
        ag_calls = 0
        redist_calls = 0

        def spy_a2a(*args, **kwargs):
            nonlocal a2a_calls
            a2a_calls += 1
            return orig_a2a(*args, **kwargs)

        def spy_ag(*args, **kwargs):
            nonlocal ag_calls
            ag_calls += 1
            return orig_ag(*args, **kwargs)

        def spy_redist(self, *args, **kwargs):
            nonlocal redist_calls
            redist_calls += 1
            return orig_redist(self, *args, **kwargs)

        dparams = [nn.Parameter(distribute_tensor(f.clone(), mesh, [Shard(0)])) for f in fulls]
        rparams = [nn.Parameter(f.clone()) for f in fulls]
        for p, rp, g in zip(dparams, rparams, grads, strict=True):
            p.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
            rp.grad = g.clone()

        cast(Any, funcol).all_to_all_single = spy_a2a
        cast(Any, funcol).all_gather_tensor = spy_ag
        cast(Any, DTensor).redistribute = spy_redist
        try:
            Muon(
                [{"params": dparams, "flatten": False}],
                foreach=True,
                compile=compile_flag,
                lr=0.01,
                wd=0.0,
                orthogonalization_strategy="newton_schulz",
            ).step()
        finally:
            cast(Any, funcol).all_to_all_single = orig_a2a
            cast(Any, funcol).all_gather_tensor = orig_ag
            cast(Any, DTensor).redistribute = orig_redist

        assert a2a_calls == 0
        assert ag_calls == 0
        assert redist_calls == 0

        Muon(
            [{"params": rparams, "flatten": False}],
            foreach=True,
            compile=compile_flag,
            lr=0.01,
            wd=0.0,
            orthogonalization_strategy="newton_schulz",
        ).step()
        for dp, rp in zip(dparams, rparams, strict=True):
            assert_close(
                cast(DTensor, dp.detach()).full_tensor(),
                rp,
                rtol=RTOL,
                atol=ATOL,
                max_mismatch_pct=MAX_MISMATCH_PCT,
            )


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

    kwargs: dict[str, Any] = {
        "lr": 0.1,
        "wd": 0.0,
        "orthogonalization_strategy": "newton_schulz",
    }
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
    monkeypatch.setattr(algo_split, "foreach_zeropower", lambda g, **_: g)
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
        optim_driver,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g.clone() for g in gs]
    )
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
        optim_driver,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g.bfloat16())
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g.bfloat16() for g in gs]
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

    groups = optim_driver._group_muon_tensors(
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
                patch.setattr(optim_pipeline, "_offload_copy_back_", old_copy)
                reference.step()
            optimizer.step()
            for a, e in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, e, rtol=0, atol=0)
                torch.testing.assert_close(
                    optimizer.state[a], reference.state[e], rtol=0, atol=0
                )


@requires_cuda
def test_cpu_offload_uses_fallback_copy_for_strided_layouts(monkeypatch):
    def unexpected(*args):
        raise AssertionError("strided batch used the contiguous copy-back path")

    monkeypatch.setattr(optim_pipeline, "_offload_copy_back_", unexpected)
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
        patch.setattr(optim_pipeline, "_offload_copy_back_", old_copy)
        ref_opt.step()

    calls = 0
    real_copy_back = optim_pipeline._offload_copy_back_

    def spy_copy_back(destinations, sources):
        nonlocal calls
        calls += 1
        return real_copy_back(destinations, sources)

    with monkeypatch.context() as patch:
        patch.setattr(optim_pipeline, "_offload_copy_back_", spy_copy_back)
        act_opt.step()

    assert calls >= 1
    assert all(t.is_pinned() for t in act_opt.state[p_act].values())
    torch.testing.assert_close(p_act, p_ref, rtol=0, atol=0)
    torch.testing.assert_close(act_opt.state[p_act], ref_opt.state[p_ref], rtol=0, atol=0)


def test_offload_copy_back_handles_empty_and_mismatched_lists():
    assert optim_pipeline._offload_copy_back_([], []) is None
    with pytest.raises(ValueError, match="same length"):
        optim_pipeline._offload_copy_back_([torch.zeros(2)], [])
    with pytest.raises(ValueError, match="same length"):
        optim_pipeline._offload_copy_back_([], [torch.zeros(2)])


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
def test_offload_pins_state_and_every_transfer_after_reload(
    tmp_path, algorithm, dtype, strided
):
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
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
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


def test_build_pipelined_waves_rotating_owner_and_interleaving() -> None:
    from muonium.optim.optim import _build_pipelined_waves, _PipelinedBatch

    algo = get_algorithm("muon")
    mesh_a = object()
    mesh_b = object()
    dummy_scalar = torch.tensor(0.0)

    def make_batch(
        mesh: Any, has_comm: bool, active_mesh_size: int, g_total: int, uniform_e: bool = True
    ) -> _PipelinedBatch:
        return _PipelinedBatch(
            algorithm=algo,
            params=[],
            grads=[],
            state={},
            lr_ratios=[],
            cache_key=(),
            lr=dummy_scalar,
            weight_decay=dummy_scalar,
            momentum=dummy_scalar,
            cautious_wd=True,
            nesterov=True,
            maximize=False,
            ns_steps=5,
            orthogonalization_strategy="polar_express",
            adjust_lr_fn="original",
            ns_coefficients=None,
            resolved_steps=5,
            resolved_eps=1e-6,
            schedule=None,
            apply_wd=False,
            resolved_opts={},
            mesh=mesh,
            has_comm=has_comm,
            active_mesh_size=active_mesh_size,
            g_total=g_total,
            uniform_e=uniform_e,
        )

    # 4 B=1 dense groups on world_size=8 pack into 1 rotating wave (0, 1, 2, 3)
    # interleaved with 2 local 3D expert batches as [L0, W_dense, L1].
    l0 = make_batch(mesh_a, False, 1, 8)
    l1 = make_batch(mesh_a, False, 1, 8)
    d0 = make_batch(mesh_a, True, 8, 1)
    d1 = make_batch(mesh_a, True, 8, 1)
    d2 = make_batch(mesh_a, True, 8, 1)
    d3 = make_batch(mesh_a, True, 8, 1)
    waves = _build_pipelined_waves([d0, d1, l0, d2, d3, l1])
    assert len(waves) == 3
    assert waves[0] == [(l0, 0)]
    assert waves[1] == [(d0, 0), (d1, 1), (d2, 2), (d3, 3)]
    assert waves[2] == [(l1, 0)]

    # B=2 groups advance offsets by 2: (0, 2, 4, 6).
    b2_batches = [make_batch(mesh_a, True, 8, 2) for _ in range(4)]
    waves_b2 = _build_pipelined_waves(b2_batches)
    assert len(waves_b2) == 1
    assert [off for _, off in waves_b2[0]] == [0, 2, 4, 6]

    for batch in (d0, d1, d2, d3):
        batch.compute_bytes = 8
        batch.staging_bytes = 4
    bounded = _build_pipelined_waves([d0, d1, d2, d3], workspace_limit=16)
    assert bounded == [[(d0, 0), (d1, 1)], [(d2, 2), (d3, 3)]]

    # Different meshes stay in separate waves.
    m_batches = [make_batch(mesh_a, True, 8, 1), make_batch(mesh_b, True, 8, 1)]
    waves_m = _build_pipelined_waves(m_batches)
    assert len(waves_m) == 2
    assert waves_m[0] == [(m_batches[0], 0)]
    assert waves_m[1] == [(m_batches[1], 0)]


def _pipelined_cross_group_worker(rank: int, world_size: int) -> None:
    from muonium.optim.algorithms import MuonAlgorithm, register_muon_algorithm

    assert world_size == 2
    mesh = init_device_mesh("cuda", (world_size,))
    dev = f"cuda:{rank}"

    # 1. Verify cross-group rotating owner & multi-algorithm parity across 2 steps.
    algorithms: list[tuple[str, dict[str, Any]]] = [
        ("muon", {}),
        ("muonc", {"max_lr": 0.05}),
        ("normuon", {"muon_beta2": 0.9}),
        ("muonh", {}),
        ("normuonh", {"muon_beta2": 0.9}),
        ("dimuon", {"dimuon_damping": 1e-4}),
    ]
    dense_shapes = [(16, 8), (8, 16), (12, 12), (24, 8)]
    expert_shape = (4, 16, 8)
    orig_run = orth_dist._run_orthogonalize
    ortho_batch_sizes: list[tuple[int, ...]] = []

    for algo_idx, (algo_name, extra) in enumerate(algorithms):
        torch.manual_seed(2000 + algo_idx)
        full_dense = [torch.randn(s, device=dev) for s in dense_shapes]
        # Two same-shape 2D params in separate groups with distinct lrs test scalar isolation.
        full_same_a = torch.randn(16, 8, device=dev)
        full_same_b = torch.randn(16, 8, device=dev)
        full_experts = [torch.randn(expert_shape, device=dev) for _ in range(2)]
        all_fulls = [*full_dense, full_same_a, full_same_b, *full_experts]

        dparams = [
            nn.Parameter(distribute_tensor(w.clone(), mesh, [Shard(0)])) for w in all_fulls
        ]
        rparams = [nn.Parameter(w.clone()) for w in all_fulls]

        # Shape-grouped param groups (mirroring 1T FSDP) + distinct-lr same-shape groups.
        d_groups: list[dict[str, Any]] = [
            {"params": [dparams[i]], "algorithm": algo_name, "lr": 0.02, **extra}
            for i in range(4)
        ] + [
            {"params": [dparams[4]], "algorithm": algo_name, "lr": 0.01, **extra},
            {"params": [dparams[5]], "algorithm": algo_name, "lr": 0.04, **extra},
            {"params": dparams[6:], "algorithm": algo_name, "lr": 0.02, **extra},
        ]
        r_groups: list[dict[str, Any]] = [
            {"params": [rparams[i]], "algorithm": algo_name, "lr": 0.02, **extra}
            for i in range(4)
        ] + [
            {"params": [rparams[4]], "algorithm": algo_name, "lr": 0.01, **extra},
            {"params": [rparams[5]], "algorithm": algo_name, "lr": 0.04, **extra},
            {"params": rparams[6:], "algorithm": algo_name, "lr": 0.02, **extra},
        ]

        d_opt = Muon(
            d_groups,
            lr=0.02,
            wd=0.05,
            foreach=True,
            compile=True,
            orthogonalization_strategy="newton_schulz",
        )
        r_opt = Muon(
            r_groups,
            lr=0.02,
            wd=0.05,
            foreach=True,
            compile=False,
            orthogonalization_strategy="newton_schulz",
        )

        for step in range(2):
            for dp, rp in zip(dparams, rparams, strict=True):
                g = torch.randn_like(rp)
                dp.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
                rp.grad = g.clone()

            if algo_name == "muon" and step == 0:
                ortho_batch_sizes.clear()

                def spy_run(X, *args, **kwargs):
                    ortho_batch_sizes.append(tuple(X.shape))
                    return orig_run(X, *args, **kwargs)

                cast(Any, orth_dist)._run_orthogonalize = spy_run
                try:
                    d_opt.step()
                finally:
                    cast(Any, orth_dist)._run_orthogonalize = orig_run

                # 6 B=1 2D groups across 2 ranks -> 3 each, plus 1 local 3D batch -> 4 calls.
                assert len(ortho_batch_sizes) == 4, (rank, ortho_batch_sizes)
            else:
                d_opt.step()

            r_opt.step()

        for dp, rp in zip(dparams, rparams, strict=True):
            assert_close(
                cast(DTensor, dp.detach()).full_tensor(),
                rp,
                rtol=2e-2,
                atol=1e-2,
                max_mismatch_pct=MAX_MISMATCH_PCT,
                msg=f"pipelined mismatch for {algo_name} shape={tuple(rp.shape)}",
            )

    # 2. Verify custom non-pipelined MuonAlgorithm still falls back cleanly to foreach_update.
    @register_muon_algorithm
    class _CustomNonPipelinedMuon(MuonAlgorithm):
        name = "_test_custom_non_pipelined_muon"

        def update(
            self,
            param,
            grad,
            state,
            lr_ratio,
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
            adjust_lr_fn="original",
            ns_coefficients=None,
            **opts,
        ):
            buf = state["momentum_buffer"]
            buf.lerp_(grad, 1.0 - momentum)
            u = algo_base.orthogonalize_single(
                buf, ns_steps=ns_steps, strategy=orthogonalization_strategy
            )
            param.add_(u.to(param.dtype), alpha=-lr)

    torch.manual_seed(3000)
    w_custom = torch.randn(16, 8, device=dev)
    g_custom = torch.randn(16, 8, device=dev)
    dp_c = nn.Parameter(distribute_tensor(w_custom.clone(), mesh, [Shard(0)]))
    rp_c = nn.Parameter(w_custom.clone())
    dp_c.grad = distribute_tensor(g_custom.clone(), mesh, [Shard(0)])
    rp_c.grad = g_custom.clone()
    Muon(
        [{"params": [dp_c], "algorithm": "_test_custom_non_pipelined_muon"}],
        lr=0.02,
        foreach=True,
        compile=False,
        orthogonalization_strategy="newton_schulz",
    ).step()
    Muon(
        [{"params": [rp_c], "algorithm": "_test_custom_non_pipelined_muon"}],
        lr=0.02,
        foreach=True,
        compile=False,
        orthogonalization_strategy="newton_schulz",
    ).step()
    assert_close(
        cast(DTensor, dp_c.detach()).full_tensor(),
        rp_c,
        rtol=2e-2,
        atol=1e-2,
        max_mismatch_pct=MAX_MISMATCH_PCT,
    )


@requires_2_gpus
def test_pipelined_cross_group_rotating_owner_and_algorithms() -> None:
    run_distributed(
        _pipelined_cross_group_worker,
        world_size=2,
        backend="nccl",
        device_type="cuda",
    )


@requires_cuda
def test_eager_packed_momentum_matches_unpacked_steps(monkeypatch) -> None:
    params = _make_params([(2, 128, 64)] * 3, "cuda")
    refs = [nn.Parameter(p.detach().clone()) for p in params]
    actual = Muon(
        params, foreach=True, compile=False, orthogonalization_strategy="polar_express"
    )
    expected = Muon(
        refs, foreach=True, compile=False, orthogonalization_strategy="polar_express"
    )
    algorithm = get_algorithm("muon")
    prepare = algorithm.prepare_ortho

    def unpacked(*args, **kwargs):
        assert kwargs["pack"]
        kwargs["pack"] = False
        return prepare(*args, **kwargs)

    for _ in range(3):
        grads = [torch.randn_like(p) for p in params]
        for p, ref, g in zip(params, refs, grads, strict=True):
            p.grad, ref.grad = g.clone(), g.clone()
        actual.step()
        with monkeypatch.context() as patch:
            patch.setattr(algorithm, "prepare_ortho", unpacked)
            expected.step()
        for p, ref, g in zip(params, refs, grads, strict=True):
            assert torch.equal(p, ref)
            assert torch.equal(p.grad, g)
            assert torch.equal(
                actual.state[p]["momentum_buffer"], expected.state[ref]["momentum_buffer"]
            )


def test_workspace_budget_and_minimum_batch() -> None:
    from muonium.optim.optim import _batch_workspace_bytes, _resolve_batch_size

    for bad in (0, -1, True, "auto", 1.5):
        with pytest.raises(ValueError, match="max_workspace_bytes"):
            Muon([nn.Parameter(torch.randn(4, 8))], max_workspace_bytes=cast(Any, bad))
    sample = torch.empty((8, 2048, 1024), device="meta")
    mib = 1024**2
    assert _batch_workspace_bytes(sample, 1) == 128 * mib
    assert _resolve_batch_size(None, sample, 8) == 8
    assert _resolve_batch_size("auto", sample, 8) == 1
    assert _resolve_batch_size(None, sample, 8, max_workspace_bytes=256 * mib) == 2
    assert _resolve_batch_size("auto", sample.mT, 8, max_workspace_bytes=512 * mib) == 4
    assert _resolve_batch_size("auto", sample, 8, max_workspace_bytes=1) == 1
    assert _resolve_batch_size(6, sample, 8, max_workspace_bytes=1) == 6


def test_resolve_batch_size_auto_chunking_and_validation(monkeypatch) -> None:
    from muonium.optim.optim import _resolve_batch_size

    p = nn.Parameter(torch.randn(32, 16))
    for bad in (0, -1, True, "bogus"):
        with pytest.raises(ValueError, match="batch_size"):
            Muon([p], batch_size=cast(Any, bad))

    # Plain tensor: None stays unbounded, "auto" respects budget, int caps directly.
    sample = torch.empty(32, 16)  # 1024 bytes in BF16
    assert _resolve_batch_size(None, sample, 24, max_batch_bytes=4096) == 24
    assert _resolve_batch_size(6, sample, 24, max_batch_bytes=4096) == 6
    assert _resolve_batch_size("auto", sample, 24, max_batch_bytes=4096) == 4
    assert _resolve_batch_size("auto", sample, 24, max_batch_bytes=8192) == 8
    assert _resolve_batch_size("auto", sample, 76, max_batch_bytes=512) == 1

    if not torch.cuda.is_available():
        return

    # batch_size="auto" on CUDA splits a homogeneous batch and matches unchunked Muon.
    torch.manual_seed(4001)
    params = [nn.Parameter(torch.randn(32, 16, device="cuda")) for _ in range(6)]
    ref_params = [nn.Parameter(p.detach().clone()) for p in params]
    for param, ref in zip(params, ref_params, strict=True):
        g = torch.randn_like(param)
        param.grad = g.clone()
        ref.grad = g.clone()

    seen_batches: list[int] = []
    orig_fz = algo_split.foreach_zeropower

    def spy_fz(gs, **kwargs):
        seen_batches.append(len(gs))
        return orig_fz(gs, **kwargs)

    monkeypatch.setattr(algo_split, "foreach_zeropower", spy_fz)
    monkeypatch.setattr(
        optim_workspace, "_DEFAULT_AUTO_BATCH_BYTES", 2048
    )  # 2 tensors per chunk
    Muon(params, foreach=True, batch_size="auto", lr=0.02, wd=0.05).step()
    assert seen_batches == [2, 2, 2]

    monkeypatch.undo()
    Muon(ref_params, foreach=True, batch_size=None, lr=0.02, wd=0.05).step()
    for param, ref in zip(params, ref_params, strict=True):
        assert_close(param, ref, rtol=1e-2, atol=2e-3, max_mismatch_pct=MAX_MISMATCH_PCT)


def _auto_chunking_dtensor_worker(rank: int, world_size: int) -> None:
    assert world_size == 2
    mesh = init_device_mesh("cuda", (world_size,))
    dev = f"cuda:{rank}"

    # The busiest owner reconstructs full matrices even on the shorter rank.
    uneven = distribute_tensor(torch.ones(33, 16, device=dev), mesh, [Shard(0)])
    one = 2 * (3 * 33 * 16 + 2 * 16 * 16)
    assert optim_module._batch_workspace_bytes(uneven, 2) == one
    assert optim_module._batch_workspace_bytes(uneven, 3) == 2 * one
    assert optim_module._resolve_batch_size(None, uneven, 6, max_workspace_bytes=one) == 2
    # A window with three matrix slots can overlap three two-owner chunks.
    assert optim_module._resolve_batch_size(None, uneven, 6, max_workspace_bytes=3 * one) == 2
    assert optim_module._resolve_batch_size(None, uneven, 6, max_workspace_bytes=9 * one) == 6
    experts = distribute_tensor(torch.ones(5, 64, 32, device=dev), mesh, [Shard(0)])
    expected_expert_bytes = 6 * 2 * (3 * 64 * 32 + 2 * 32 * 32)
    assert optim_module._batch_workspace_bytes(experts, 2) == expected_expert_bytes
    # Leading-only shards have no redistribution and get the full local target.
    local_pair = optim_module._batch_workspace_bytes(experts, 2)
    assert (
        optim_module._resolve_batch_size(None, experts, 8, max_workspace_bytes=local_pair) == 2
    )
    orig_budget = optim_workspace._DEFAULT_AUTO_BATCH_BYTES
    orig_start = optim_pipeline.start_forward_ortho
    chunk_sizes: list[int] = []
    for shape, budget in (((32, 16), 1536), ((33, 16), 1536)):
        torch.manual_seed(5000 + shape[0])
        full_ws = [torch.randn(shape, device=dev) for _ in range(6)]
        full_gs = [torch.randn(shape, device=dev) for _ in range(6)]
        dparams = [
            nn.Parameter(distribute_tensor(w.clone(), mesh, [Shard(0)])) for w in full_ws
        ]
        rparams = [nn.Parameter(w.clone()) for w in full_ws]
        for dp, rp, g in zip(dparams, rparams, full_gs, strict=True):
            dp.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
            rp.grad = g.clone()

        chunk_sizes.clear()

        def spy_start(gs, *, owner_offset=0, packed=None):
            assert packed is not None and packed.dtype == torch.bfloat16
            assert packed.shape == (len(gs), *gs[0].to_local().shape)
            chunk_sizes.append(len(gs))
            return orig_start(gs, owner_offset=owner_offset, packed=packed)

        cast(Any, optim_workspace)._DEFAULT_AUTO_BATCH_BYTES = budget
        cast(Any, optim_pipeline).start_forward_ortho = spy_start
        try:
            # Default batch_size=None auto-chunks DTensor batches aligned to mesh size 2.
            Muon(
                dparams,
                lr=0.02,
                wd=0.05,
                foreach=True,
                compile=True,
                orthogonalization_strategy="newton_schulz",
            ).step()
        finally:
            cast(Any, optim_workspace)._DEFAULT_AUTO_BATCH_BYTES = orig_budget
            cast(Any, optim_pipeline).start_forward_ortho = orig_start

        assert chunk_sizes == [2, 2, 2], (rank, shape, chunk_sizes)
        Muon(
            rparams,
            lr=0.02,
            wd=0.05,
            foreach=True,
            compile=False,
            orthogonalization_strategy="newton_schulz",
        ).step()
        for dp, rp in zip(dparams, rparams, strict=True):
            assert_close(
                cast(DTensor, dp.detach()).full_tensor(),
                rp,
                rtol=2e-2,
                atol=1e-2,
                max_mismatch_pct=MAX_MISMATCH_PCT,
            )


@requires_2_gpus
def test_auto_chunking_dtensor_default_and_alignment() -> None:
    run_distributed(
        _auto_chunking_dtensor_worker,
        world_size=2,
        backend="nccl",
        device_type="cuda",
    )


@pytest.fixture
def pipeline_trace(monkeypatch):
    from muonium.optim.optim import _PipelinedBatch

    events: list[str] = []

    class _StubAlgo:
        supports_pipelined_ortho = True

        def prepare_ortho(self, params, grads, state, lr_ratios, **opts):
            events.append(f"prepare:{params[0]}")
            return grads, None

        def apply_ortho(self, params, ortho_outputs, state, ctx, **opts):
            events.append(f"apply:{params[0]}")

    stub_algo = cast(Any, _StubAlgo())
    dummy_scalar = torch.tensor(0.0)

    def make_batch(tag: str, has_comm: bool) -> _PipelinedBatch:
        return _PipelinedBatch(
            algorithm=stub_algo,
            params=cast(Any, [tag]),
            grads=cast(Any, [tag]),
            state={},
            lr_ratios=[],
            cache_key=(),
            lr=dummy_scalar,
            weight_decay=dummy_scalar,
            momentum=dummy_scalar,
            cautious_wd=True,
            nesterov=True,
            maximize=False,
            ns_steps=5,
            orthogonalization_strategy="polar_express",
            adjust_lr_fn="original",
            ns_coefficients=None,
            resolved_steps=5,
            resolved_eps=1e-6,
            schedule=None,
            apply_wd=False,
            resolved_opts={},
            mesh=object(),
            has_comm=has_comm,
            active_mesh_size=2 if has_comm else 1,
            g_total=1 if has_comm else 8,
            uniform_e=True,
        )

    monkeypatch.setattr(
        optim_pipeline,
        "start_forward_ortho",
        lambda gs, **kwargs: (events.append(f"fwd:{gs[0]}"), gs[0])[1],
    )
    monkeypatch.setattr(
        optim_pipeline,
        "finish_forward_and_compute_ortho",
        lambda h, **kw: events.append(f"ortho:{h}"),
    )
    monkeypatch.setattr(
        optim_pipeline, "start_reverse_ortho", lambda h: events.append(f"rev_start:{h}")
    )
    monkeypatch.setattr(
        optim_pipeline,
        "finish_reverse_ortho",
        lambda h: (events.append(f"rev_finish:{h}"), [h])[1],
    )

    return events, make_batch


def test_pipelined_zero_comm_wave_defers_prepare_and_frees_early(pipeline_trace) -> None:
    events, make_batch = pipeline_trace
    opt = Muon([nn.Parameter(torch.zeros(2, 2))], compile=False)
    opt._run_pipelined_dtensor_batches(
        [make_batch("L0", False), make_batch("C0", True), make_batch("L1", False)]
    )

    # L0 applies before C0 ortho; L1 prepare waits until after C0 start_reverse_ortho.
    assert events.index("apply:L0") < events.index("ortho:C0"), events
    assert events.index("rev_start:C0") < events.index("prepare:L1"), events
    assert events.index("prepare:C0") < events.index("ortho:L0"), events

    events.clear()
    first, second = make_batch("C1", True), make_batch("C2", True)
    first.compute_bytes = second.compute_bytes = 2
    first.staging_bytes = second.staging_bytes = 8
    opt.max_workspace_bytes = 15
    opt._run_pipelined_dtensor_batches([first, second])
    assert events.index("apply:C1") < events.index("prepare:C2"), events


@pytest.mark.parametrize(
    "shapes, compute_mib, staging_mib",
    [
        (
            [(24576, 8192), (8192, 8192), (32768, 8192), (8192, 16384)],
            [1408, 640, 1792, 1024],
            [96, 32, 128, 64],
        ),
        (
            [(12288, 4096), (4096, 4096), (32768, 4096), (4096, 16384)],
            [352, 160, 832, 448],
            [24, 8, 64, 32],
        ),
    ],
    ids=["1T", "10B_dense"],
)
def test_large_dense_owner_packing_and_overlap(
    monkeypatch, pipeline_trace, shapes, compute_mib, staging_mib
):
    from unittest.mock import Mock

    # Exercise the real batch planner using only global metadata, without
    # allocating a model or initializing an eight-rank process group.
    mesh = Mock(ndim=1)
    mesh.size.return_value = 8
    mesh.get_coordinate.return_value = [0]
    tensors = cast(
        list[torch.Tensor],
        [
            Mock(
                spec=DTensor,
                shape=torch.Size(shape),
                ndim=2,
                placements=(Shard(0),),
                device_mesh=mesh,
                dtype=torch.float32,
                device=torch.device("cuda", 0),
            )
            for shape in shapes
        ],
    )
    opt = Muon([nn.Parameter(torch.zeros(2, 2))], compile=False)
    scalar = torch.tensor(0.0)
    monkeypatch.setattr(opt, "_resolve_scalar_tensor", lambda *args: scalar)
    batches: list[optim_module._PipelinedBatch] = []
    opt.muon(
        get_algorithm("muon"),
        tensors,
        tensors,
        {},
        [scalar] * len(shapes),
        foreach=True,
        nesterov=True,
        lr=0.01,
        weight_decay=0,
        cautious_wd=False,
        momentum=0.95,
        ns_steps=5,
        orthogonalization_strategy="polar_express",
        maximize=False,
        pipelined_batches=batches,
    )
    mib = 1024**2
    assert [b.compute_bytes for b in batches] == [v * mib for v in compute_mib]
    assert [b.staging_bytes for b in batches] == [v * mib for v in staging_mib]
    waves = optim_module._build_pipelined_waves(batches)
    assert len(waves) == 1
    assert [offset for _, offset in waves[0]] == [0, 1, 2, 3]
    peak = (max(compute_mib) + sum(staging_mib)) * mib
    assert optim_workspace._wave_workspace_bytes(waves[0]) == (peak, sum(staging_mib) * mib)
    # A limit exactly at the wave peak admits all four owners. One byte
    # less must split the last batch without losing the rotating offset.
    assert len(optim_module._build_pipelined_waves(batches, workspace_limit=peak)) == 1
    split = optim_module._build_pipelined_waves(batches, workspace_limit=peak - 1)
    assert [[off for _, off in w] for w in split] == [[0, 1, 2], [3]]

    events, make_batch = pipeline_trace
    # Three independent meshes keep these groups in separate communication waves.
    work = []
    for group in "ABC":
        mesh = object()
        for i, b in enumerate(batches):
            item = make_batch(f"{group}{i}", True)
            item.mesh = mesh
            item.active_mesh_size = 8
            item.compute_bytes = b.compute_bytes
            item.staging_bytes = b.staging_bytes
            work.append(item)
    opt._run_pipelined_dtensor_batches(work)
    assert events.index("prepare:B3") < events.index("ortho:A0")
    assert events.index("rev_start:A3") < events.index("prepare:C0")
    assert events.index("prepare:C3") < events.index("ortho:B0")
    assert events.index("rev_start:B3") < events.index("apply:A0")
    assert sum(e.startswith("apply:") for e in events) == len(work)

    events.clear()
    # An explicit limit never grows to accommodate neighboring waves. Each
    # wave still fits as a unit, but its compute must run alone.
    opt.max_workspace_bytes = peak
    opt._run_pipelined_dtensor_batches(work)
    for a, b in ("AB", "BC"):
        assert events.index(f"rev_start:{a}3") < events.index(f"prepare:{b}0")
        assert events.index(f"apply:{a}3") < events.index(f"ortho:{b}0")

    events.clear()
    opt.max_workspace_bytes = 1
    opt._run_pipelined_dtensor_batches(work[:4])
    for i in range(3):
        assert events.index(f"apply:A{i}") < events.index(f"prepare:A{i + 1}")


def test_pipeline_budget_counts_only_live_stages(pipeline_trace):
    events, make_batch = pipeline_trace
    batches = [make_batch(tag, True) for tag in ("A", "B", "C")]
    for b in batches:
        b.compute_bytes = 80
        b.staging_bytes = 10
    opt = Muon([nn.Parameter(torch.zeros(2, 2))], compile=False, max_workspace_bytes=110)
    opt._run_pipelined_dtensor_batches(batches)
    # Three live stages fit exactly (10 reverse + 90 peak + 10 forward).
    assert events.index("prepare:C") < events.index("ortho:B") < events.index("apply:A")

    events.clear()
    opt.max_workspace_bytes = 109
    opt._run_pipelined_dtensor_batches(batches)
    assert events.index("prepare:B") < events.index("ortho:A")
    assert events.index("ortho:B") < events.index("apply:A") < events.index("prepare:C")

    events.clear()
    opt.max_workspace_bytes = 99
    opt._run_pipelined_dtensor_batches(batches)
    # Two transfers can overlap, but the earlier reverse must be drained
    # before the next wave starts its compute.
    assert events.index("rev_start:A") < events.index("prepare:B")
    assert events.index("prepare:B") < events.index("apply:A") < events.index("ortho:B")

    # Local neighbors have no transfer to defer their compute allocation.
    local = make_batch("L1", False)
    local.compute_bytes = 90
    mixed = [make_batch("L0", False), batches[0], local]
    events.clear()
    opt._run_pipelined_dtensor_batches(mixed)
    assert events.index("apply:A") < events.index("prepare:L1")

    events.clear()
    opt.max_workspace_bytes = 100
    opt._run_pipelined_dtensor_batches(mixed)
    assert events.index("rev_start:A") < events.index("prepare:L1")
    assert events.index("ortho:L1") < events.index("apply:A")


def _pipelined_conv4d_flatten_true_worker(rank: int, world_size: int) -> None:
    from muonium.orthogonalize.orthogonalize import plan_dtensor_batch_comm

    assert world_size == 2
    mesh = init_device_mesh("cuda", (world_size,))
    dev = f"cuda:{rank}"
    torch.manual_seed(6001)

    w = torch.randn(8, 4, 3, 3, device=dev)
    dp = nn.Parameter(distribute_tensor(w.clone(), mesh, [Shard(0)]))
    rp = nn.Parameter(w.clone())
    d_opt = Muon(
        [{"params": [dp], "flatten": True}],
        lr=0.02,
        wd=0.05,
        foreach=True,
        compile=True,
        orthogonalization_strategy="newton_schulz",
    )
    r_opt = Muon(
        [{"params": [rp], "flatten": True}],
        lr=0.02,
        wd=0.05,
        foreach=True,
        compile=False,
        orthogonalization_strategy="newton_schulz",
    )

    # Verify plan_dtensor_batch_comm on the reshaped 2D grad classifies comm correctly.
    g0 = torch.randn_like(w)
    dg0 = distribute_tensor(g0.clone(), mesh, [Shard(0)])
    reshaped_dg0 = d_opt._reshape_muon_tensor(dg0, flatten=True)
    assert isinstance(reshaped_dg0, DTensor) and reshaped_dg0.ndim == 2
    assert plan_dtensor_batch_comm(reshaped_dg0, 1) == (True, 2, 1, True)

    for step in range(2):
        g = g0 if step == 0 else torch.randn_like(w)
        dp.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
        rp.grad = g.clone()
        d_opt.step()
        r_opt.step()

    assert_close(
        cast(DTensor, dp.detach()).full_tensor(),
        rp,
        rtol=2e-2,
        atol=1e-2,
        max_mismatch_pct=MAX_MISMATCH_PCT,
    )


@requires_2_gpus
def test_pipelined_conv4d_flatten_true_dtensor() -> None:
    run_distributed(
        _pipelined_conv4d_flatten_true_worker,
        world_size=2,
        backend="nccl",
        device_type="cuda",
    )
