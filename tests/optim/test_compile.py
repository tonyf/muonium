"""Compile-friendliness tests for Muon and its orthogonalization helpers."""

from contextlib import contextmanager
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from testkit import run_distributed
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Placement, Replicate, Shard, distribute_tensor

import muonium.optim.optim as optim_module
from muonium.optim import Muon

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
requires_2_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires >= 2 CUDA devices"
)


@contextmanager
def _default_dynamo_limits():
    prev_cache = torch._dynamo.config.cache_size_limit
    prev_acc = torch._dynamo.config.accumulated_cache_size_limit
    prev_recompile = torch._dynamo.config.recompile_limit
    torch._dynamo.config.cache_size_limit = 8
    torch._dynamo.config.accumulated_cache_size_limit = 8
    torch._dynamo.config.recompile_limit = 8
    torch._dynamo.reset()
    try:
        yield
    finally:
        torch._dynamo.config.cache_size_limit = prev_cache
        torch._dynamo.config.accumulated_cache_size_limit = prev_acc
        torch._dynamo.config.recompile_limit = prev_recompile


def _mixed_shape_dtensor_worker(rank: int, world_size: int, device_type: str) -> None:
    mesh = init_device_mesh(device_type, (world_size,))
    shapes = [(4, 8), (8, 4), (4, 12), (2, 4, 8), (4, 6, 4)]
    torch.manual_seed(404)
    refs = [nn.Parameter(torch.randn(s, device=device_type)) for s in shapes]
    params = [
        nn.Parameter(distribute_tensor(r.detach().clone(), mesh, [Shard(0)])) for r in refs
    ]
    # Single mixed-shape param group exercises _group_muon_tensors + per-bucket compile
    # on CUDA (foreach=True) and per-tensor compile on gloo CPU (foreach=False).
    strategy = "newton_schulz" if device_type == "cpu" else "polar_express"
    opt = Muon(params, lr=0.02, wd=0.05, orthogonalization_strategy=strategy)
    ref_opt = Muon(
        [{"params": [r]} for r in refs],
        lr=0.02,
        wd=0.05,
        orthogonalization_strategy=strategy,
    )

    for step in range(3):
        for p, r in zip(params, refs, strict=True):
            g = torch.randn_like(r)
            p.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
            r.grad = g.clone()
        opt.step()
        ref_opt.step()
        if step == 1:
            cache_after_warmup = len(opt._muon_impls)
        elif step == 2:
            assert len(opt._muon_impls) == cache_after_warmup
        for p, r in zip(params, refs, strict=True):
            torch.testing.assert_close(
                cast(DTensor, p.detach()).full_tensor(),
                r.detach(),
                rtol=1e-2,
                atol=2e-3,
            )


def test_mixed_shape_dtensors_single_group_gloo() -> None:
    run_distributed(
        _mixed_shape_dtensor_worker,
        world_size=2,
        args=("cpu",),
        backend="gloo",
        device_type="cpu",
    )


@requires_2_gpus
def test_mixed_shape_dtensors_single_group_cuda() -> None:
    run_distributed(
        _mixed_shape_dtensor_worker,
        world_size=2,
        args=("cuda",),
        backend="nccl",
        device_type="cuda",
    )


@requires_cuda
def test_many_shapes_and_groups_stay_within_default_recompile_limit(monkeypatch) -> None:
    compile_calls = 0
    real_compile = torch.compile

    def counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(*args, **kwargs)

    with _default_dynamo_limits():
        monkeypatch.setattr(optim_module.torch, "compile", counting_compile)
        shapes = [(16 + 2 * i, 16 + 4 * (i % 5)) for i in range(12)]
        params_list = [nn.Parameter(torch.randn(s, device="cuda")) for s in shapes]
        groups: list[dict[str, Any]] = [
            {"params": [p], "ns_steps": 2 + (i % 3)} for i, p in enumerate(params_list)
        ]
        opt = Muon(groups, lr=0.01, orthogonalization_strategy="newton_schulz")

        for _ in range(3):
            for p in params_list:
                p.grad = torch.randn_like(p)
            opt.step()

        assert len(opt._muon_impls) == len(shapes)
        assert compile_calls == len(shapes)


@requires_cuda
def test_none_grad_and_foreach_false_compile_caching(monkeypatch) -> None:
    compile_calls = 0
    real_compile = torch.compile

    def counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(optim_module.torch, "compile", counting_compile)

    # foreach=True: dropping one shape's grad does not recompile the remaining shape bucket.
    p1 = nn.Parameter(torch.randn(8, 8, device="cuda"))
    p2 = nn.Parameter(torch.randn(16, 8, device="cuda"))
    opt_fe = Muon([p1, p2], lr=0.01, foreach=True, orthogonalization_strategy="newton_schulz")
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    opt_fe.step()
    assert compile_calls == 2

    p1.grad = torch.randn_like(p1)
    p2.grad = None
    opt_fe.step()
    assert compile_calls == 2

    # foreach=False: multiple same-shape params share one compiled per-tensor entry.
    compile_calls = 0
    same_shape_params = [nn.Parameter(torch.randn(8, 8, device="cuda")) for _ in range(4)]
    opt_single = Muon(
        same_shape_params, lr=0.01, foreach=False, orthogonalization_strategy="newton_schulz"
    )
    for p in same_shape_params:
        p.grad = torch.randn_like(p)
    opt_single.step()
    assert len(opt_single._muon_impls) == 1
    assert compile_calls == 1


@requires_cuda
@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_cosine_lr_scheduler_causes_zero_recompiles(monkeypatch, device: str) -> None:
    compile_calls = 0
    real_compile = torch.compile

    def counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(*args, **kwargs)

    torch.manual_seed(77)
    p = nn.Parameter(torch.randn(16, 16, device=device))
    ref = nn.Parameter(p.detach().clone())

    with _default_dynamo_limits():
        opt = Muon([p], lr=0.05, wd=0.1, orthogonalization_strategy="newton_schulz")
        ref_opt = Muon([ref], lr=0.05, wd=0.1, orthogonalization_strategy="newton_schulz")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-4)

        torch._dynamo.utils.counters.clear()
        frames_after_step_0 = None
        for step in range(15):
            g = torch.randn_like(p)
            p.grad = g.clone()
            ref.grad = g.clone()
            ref_opt.param_groups[0]["lr"] = opt.param_groups[0]["lr"]

            with monkeypatch.context() as patch:
                patch.setattr(optim_module.torch, "compile", counting_compile)
                opt.step()
            with torch.compiler.set_stance("force_eager"):
                ref_opt.step()

            if step == 0:
                frames_after_step_0 = torch._dynamo.utils.counters["frames"]["total"]
            else:
                assert torch._dynamo.utils.counters["frames"]["total"] == frames_after_step_0
            assert compile_calls == 1
            assert len(opt._muon_impls) == 1
            torch.testing.assert_close(p, ref, rtol=1e-2, atol=2e-3)

            scheduler.step()
            # Exercise both scheduler in-place tensor updates and Python-float overwrites.
            if step % 2 == 1:
                opt.param_groups[0]["lr"] = float(opt.param_groups[0]["lr"])


@requires_cuda
@pytest.mark.parametrize(
    ("algorithm", "shape", "extra"),
    [
        ("muon", (16, 16), {}),
        ("muonc", (16, 16), {"max_lr": 0.05}),
        ("normuon", (16, 16), {"muon_beta2": 0.9}),
        ("dimuon", (16, 16), {"dimuon_damping": 1e-4}),
        ("adamh", (16, 16), {"beta2": 0.9, "eps": 1e-8}),
        # exercises Triton adam_moments
        ("adamh", (2, 1024, 1024), {"beta2": 0.9, "eps": 1e-8}),
    ],
)
def test_scheduled_momentum_wd_and_variant_floats_do_not_recompile(
    monkeypatch, algorithm: str, shape: tuple[int, ...], extra: dict[str, float]
) -> None:
    compile_calls = 0
    real_compile = torch.compile

    def counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(*args, **kwargs)

    torch.manual_seed(99)
    p = nn.Parameter(torch.randn(shape, device="cuda"))
    ref = nn.Parameter(p.detach().clone())

    with _default_dynamo_limits():
        opt = Muon(
            [{"params": [p], "algorithm": algorithm, **extra}],
            lr=0.02,
            wd=0.1,
            momentum=0.85,
            orthogonalization_strategy="newton_schulz",
        )
        ref_opt = Muon(
            [{"params": [ref], "algorithm": algorithm, **extra}],
            lr=0.02,
            wd=0.1,
            momentum=0.85,
            orthogonalization_strategy="newton_schulz",
        )

        torch._dynamo.utils.counters.clear()
        frames_after_step_0 = None
        for step in range(15):
            g = torch.randn_like(p)
            p.grad = g.clone()
            ref.grad = g.clone()

            # Mutate every scalar hyperparameter across steps (including crossing 0.5).
            momentum = 0.4 + 0.035 * step
            wd = 0.1 / (1.0 + 0.2 * step)
            for group in (opt.param_groups[0], ref_opt.param_groups[0]):
                group["lr"] = 0.02 * (0.9**step)
                group["momentum"] = momentum
                group["wd"] = wd
                if "muon_beta2" in group:
                    group["muon_beta2"] = 0.85 + 0.008 * step
                if "max_lr" in group:
                    group["max_lr"] = 0.05 + 0.01 * step
                if "dimuon_damping" in group:
                    group["dimuon_damping"] = 1e-4 * (1.5**step)
                if "beta2" in group:
                    group["beta2"] = 0.4 + 0.035 * step
                if "eps" in group:
                    group["eps"] = 1e-8 * (2.0**step)

            with monkeypatch.context() as patch:
                patch.setattr(optim_module.torch, "compile", counting_compile)
                opt.step()
            with torch.compiler.set_stance("force_eager"):
                ref_opt.step()

            if step == 0:
                frames_after_step_0 = torch._dynamo.utils.counters["frames"]["total"]
            else:
                assert torch._dynamo.utils.counters["frames"]["total"] == frames_after_step_0
            assert compile_calls == 1
            assert len(opt._muon_impls) == 1
            torch.testing.assert_close(p, ref, rtol=1e-2, atol=2e-3)


@pytest.mark.parametrize("strategy", ["newton_schulz", "polar_express"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_zeropower_and_foreach_zeropower_12_shapes_default_limit(
    strategy: str, device: str
) -> None:
    from muonium.orthogonalize import OrthogonalizationStrategy, foreach_zeropower, zeropower

    strat = cast(OrthogonalizationStrategy, strategy)
    shapes = [(16 + 2 * i, 16 + 4 * (i % 5)) for i in range(12)]
    with _default_dynamo_limits():
        import muonium.orthogonalize.dispatch as orth_dispatch

        orth_dispatch._TRITON_LOOP_CACHE.clear()
        for shape in shapes:
            g = torch.randn(shape, device=device, dtype=torch.bfloat16)
            out_single = zeropower(g, steps=2, strategy=strat)
            out_batch = foreach_zeropower([g, g.clone()], steps=2, strategy=strat)
            assert out_single.shape == shape
            assert len(out_batch) == 2 and out_batch[0].shape == shape


@requires_cuda
def test_wrapped_orthogonalize_loops_compile_fullgraph() -> None:
    from muonium.orthogonalize.newton_schulz import ns_loop, ns_loop_triton
    from muonium.orthogonalize.polar_express import pe_loop, pe_loop_triton

    x_cpu = torch.randn(4, 16, 16, dtype=torch.bfloat16)
    x_cuda = x_cpu.to("cuda")
    for fn, x in [
        (ns_loop, x_cpu),
        (pe_loop, x_cpu),
        (ns_loop_triton, x_cuda),
        (pe_loop_triton, x_cuda),
    ]:
        compiled = torch.compile(getattr(fn, "__wrapped__", fn), fullgraph=True)
        out = compiled(x, steps=2)
        assert out.shape == x.shape


def test_run_orthogonalize_unwraps_when_compiling(monkeypatch) -> None:
    import muonium.orthogonalize.dispatch as orth_dispatch

    wrapper_called = False
    unwrapped_called = False

    def fake_unwrapped(X, *, steps, eps):
        nonlocal unwrapped_called
        unwrapped_called = True
        return X

    def fake_wrapper(*args, **kwargs):
        nonlocal wrapper_called
        wrapper_called = True
        raise AssertionError("_run_orthogonalize must call __wrapped__ when compiling")

    cast(Any, fake_wrapper).__wrapped__ = fake_unwrapped
    monkeypatch.setattr(orth_dispatch, "_get_orthogonalization_fn", lambda *_: fake_wrapper)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    out = orth_dispatch._run_orthogonalize(
        torch.randn(4, 4, dtype=torch.bfloat16),
        strategy="newton_schulz",
        steps=2,
        eps=1e-7,
        use_triton=False,
        schedule=None,
    )
    assert unwrapped_called and not wrapper_called
    assert out.shape == (4, 4)


@requires_cuda
def test_triton_op_kernels_compile_fullgraph_dynamic() -> None:
    from muonium.kernels.adamh import adam_moments
    from muonium.kernels.gram import gram_

    @torch.compile(fullgraph=True, dynamic=True)
    def run_gram(x: torch.Tensor, poly: bool) -> torch.Tensor:
        out = torch.empty(
            (*x.shape[:-2], x.shape[-2], x.shape[-2]),
            device=x.device,
            dtype=x.dtype,
        )
        gram_(x, out, polynomial=(1.5, -0.5) if poly else None)
        return out

    x = torch.randn(4, 32, 64, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        run_gram(x, False), x @ x.mT, rtol=2e-2, atol=2e-2
    )
    sq = torch.randn(2, 32, 32, device="cuda", dtype=torch.bfloat16)
    sq_sym = (sq + sq.mT) * 0.5
    torch.testing.assert_close(
        run_gram(sq_sym, True),
        1.5 * sq_sym - 0.5 * (sq_sym @ sq_sym.mT),
        rtol=2e-2,
        atol=2e-2,
    )

    @torch.compile(fullgraph=True, dynamic=True)
    def run_adam_moments(
        p: torch.Tensor,
        g: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
    ):
        return adam_moments(p, g, m, v, 0.9, 0.95, 1e-8, False)

    p = torch.randn(2, 32, 64, device="cuda", dtype=torch.bfloat16)
    g = torch.randn_like(p)
    m = torch.zeros_like(p, dtype=torch.float32)
    v = torch.zeros_like(p, dtype=torch.float32)
    u, stats = run_adam_moments(p, g, m, v)
    assert u.shape == p.shape
    assert len(stats) == 3 and all(s.shape == (2, 1, 1) for s in stats)


@requires_cuda
@pytest.mark.parametrize(
    "algorithm",
    ["muon", "normuon", "muonc", "muonh", "dimuon", "adamh", "adamw", "adamc"],
)
def test_init_state_and_outer_compile_single_graph_all_algorithms(
    algorithm: str,
) -> None:
    torch.manual_seed(11)
    p = torch.nn.Parameter(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16))
    ref = torch.nn.Parameter(p.detach().clone())

    group_opt: dict[str, Any] = {"params": [p], "algorithm": algorithm}
    group_ref: dict[str, Any] = {"params": [ref], "algorithm": algorithm}
    if algorithm == "adamc":
        group_opt["lr"] = torch.tensor(0.01, dtype=torch.float32, device="cuda")
        group_opt["max_lr"] = 0.05
        group_opt["fused"] = False
        group_ref["lr"] = torch.tensor(0.01, dtype=torch.float32, device="cuda")
        group_ref["max_lr"] = 0.05
        group_ref["fused"] = False

    opt = Muon(
        [group_opt],
        lr=0.01,
        wd=0.1,
        orthogonalization_strategy="newton_schulz",
        capturable=True,
    )
    ref_opt = Muon(
        [group_ref],
        lr=0.01,
        wd=0.1,
        orthogonalization_strategy="newton_schulz",
        capturable=False,
    )
    opt.init_state()
    state = opt.state[p]
    assert len(state) > 0
    assert state["step"].device == p.device
    assert float(state["step"]) == 0.0
    if "lr_ratio" in state:
        assert state["lr_ratio"].device == p.device

    # Verify explain on a freshly initialized throwaway parameter so state stays at step 0.
    p_exp = torch.nn.Parameter(p.detach().clone())
    p_exp.grad = torch.randn_like(p_exp)
    g_exp: dict[str, Any] = {"params": [p_exp], "algorithm": algorithm}
    if algorithm == "adamc":
        g_exp["lr"] = torch.tensor(0.01, dtype=torch.float32, device="cuda")
        g_exp["max_lr"] = 0.05
        g_exp["fused"] = False
    exp_opt = Muon(
        [g_exp],
        lr=0.01,
        wd=0.1,
        orthogonalization_strategy="newton_schulz",
        capturable=True,
    )
    exp_opt.init_state()
    torch._dynamo.reset()
    exp = torch._dynamo.explain(exp_opt.step)()
    assert exp.graph_count == 1
    assert exp.graph_break_count == 0

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled_step = torch.compile(opt.step)
    frames_after_step_0 = None

    for step in range(3):
        g = torch.randn_like(p)
        p.grad = g.clone()
        ref.grad = g.clone()
        if step > 0 and torch.is_tensor(opt.param_groups[0]["lr"]):
            new_lr = 0.01 * (0.5**step)
            opt.param_groups[0]["lr"].fill_(new_lr)
            if torch.is_tensor(ref_opt.param_groups[0]["lr"]):
                ref_opt.param_groups[0]["lr"].fill_(new_lr)
            else:
                ref_opt.param_groups[0]["lr"] = new_lr

        compiled_step()
        if step == 0:
            frames_after_step_0 = torch._dynamo.utils.counters["frames"]["total"]
        else:
            assert torch._dynamo.utils.counters["frames"]["total"] == frames_after_step_0

        with torch.compiler.set_stance("force_eager"):
            ref_opt.step()

    assert float(opt.state[p]["step"]) == 3.0
    torch.testing.assert_close(p, ref, rtol=2e-2, atol=1e-2)


@requires_cuda
def test_cuda_graph_capture_and_replay_with_lr_mutation() -> None:
    torch.manual_seed(42)
    w_muon = torch.nn.Parameter(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16))
    w_adamw = torch.nn.Parameter(torch.randn(32, device="cuda", dtype=torch.float32))
    w_adamc = torch.nn.Parameter(torch.randn(32, device="cuda", dtype=torch.float32))

    ref_muon = torch.nn.Parameter(w_muon.detach().clone())
    ref_adamw = torch.nn.Parameter(w_adamw.detach().clone())
    ref_adamc = torch.nn.Parameter(w_adamc.detach().clone())

    opt = Muon(
        [
            {"params": [w_muon], "algorithm": "muon"},
            {"params": [w_adamw], "algorithm": "adamw", "fused": False},
            {"params": [w_adamc], "algorithm": "adamc", "max_lr": 0.05, "fused": False},
        ],
        lr=0.02,
        wd=0.1,
        orthogonalization_strategy="newton_schulz",
        capturable=True,
    )
    ref_opt = Muon(
        [
            {"params": [ref_muon], "algorithm": "muon"},
            {"params": [ref_adamw], "algorithm": "adamw", "fused": False},
            {"params": [ref_adamc], "algorithm": "adamc", "max_lr": 0.05, "fused": False},
        ],
        lr=0.02,
        wd=0.1,
        orthogonalization_strategy="newton_schulz",
        capturable=False,
    )

    opt.init_state()
    for p, ref in ((w_muon, ref_muon), (w_adamw, ref_adamw), (w_adamc, ref_adamc)):
        p.grad = torch.zeros_like(p)
        ref.grad = torch.zeros_like(ref)

    # Warmup on a side stream (including compile + static scalar buffers).
    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        opt.step()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    ref_opt.step()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        opt.step()

    for step in range(3):
        g_m = torch.randn_like(w_muon)
        g_w = torch.randn_like(w_adamw)
        g_c = torch.randn_like(w_adamc)
        assert (
            w_muon.grad is not None
            and w_adamw.grad is not None
            and w_adamc.grad is not None
            and ref_muon.grad is not None
            and ref_adamw.grad is not None
            and ref_adamc.grad is not None
        )
        w_muon.grad.copy_(g_m)
        w_adamw.grad.copy_(g_w)
        w_adamc.grad.copy_(g_c)
        ref_muon.grad.copy_(g_m)
        ref_adamw.grad.copy_(g_w)
        ref_adamc.grad.copy_(g_c)

        new_lr = 0.02 * (0.5 ** (step + 1))
        for group, ref_group in zip(opt.param_groups, ref_opt.param_groups, strict=True):
            group["lr"].fill_(new_lr)
            if torch.is_tensor(ref_group["lr"]):
                ref_group["lr"].fill_(new_lr)
            else:
                ref_group["lr"] = new_lr

        graph.replay()
        ref_opt.step()

    torch.cuda.synchronize()
    torch.testing.assert_close(w_muon, ref_muon, rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(w_adamw, ref_adamw, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w_adamc, ref_adamc, rtol=1e-4, atol=1e-4)


def test_compile_false_skips_torch_compile_and_matches_compiled(monkeypatch) -> None:
    torch.manual_seed(7)
    p_eager = torch.nn.Parameter(torch.randn(16, 16))
    p_comp = torch.nn.Parameter(p_eager.detach().clone())
    g = torch.randn_like(p_eager)
    p_eager.grad = g.clone()
    p_comp.grad = g.clone()

    calls = 0
    real_compile = optim_module.torch.compile

    def spy_compile(fn=None, *args, **kwargs):
        nonlocal calls
        calls += 1
        return real_compile(fn, *args, **kwargs)

    monkeypatch.setattr(optim_module.torch, "compile", spy_compile)

    opt_eager = Muon([p_eager], lr=0.01, wd=0.1, compile=False)
    opt_eager.step()
    assert calls == 0
    assert opt_eager._muon_impls == {}

    opt_comp = Muon([p_comp], lr=0.01, wd=0.1, compile=True)
    opt_comp.step()
    assert calls == 1
    torch.testing.assert_close(p_eager, p_comp, rtol=1e-2, atol=2e-3)


def test_compile_options_forwarded_to_torch_compile(monkeypatch) -> None:
    torch.manual_seed(8)
    p = torch.nn.Parameter(torch.randn(16, 16))
    p.grad = torch.randn_like(p)

    seen_kwargs: list[dict[str, Any]] = []
    real_compile = optim_module.torch.compile

    def spy_compile(fn=None, *args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return real_compile(fn, *args, **kwargs)

    monkeypatch.setattr(optim_module.torch, "compile", spy_compile)

    opt = Muon([p], lr=0.01, wd=0.1, compile_options={"mode": "default"})
    opt.step()
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0].get("mode") == "default"
    assert seen_kwargs[0].get("dynamic") is False


def _homogeneous_dtensor_local_pointwise_worker(
    rank: int, world_size: int, device_type: str
) -> None:
    mesh = init_device_mesh(device_type, (world_size,))
    dev = f"cuda:{rank}" if device_type == "cuda" else "cpu"
    for algorithm in ("muon", "normuon"):
        torch.manual_seed(101)
        w1 = torch.randn(8, 16, device=dev)
        w2 = torch.randn(8, 16, device=dev)
        g1 = torch.randn(8, 16, device=dev)
        g2 = torch.randn(8, 16, device=dev)

        ref1 = torch.nn.Parameter(w1.clone())
        ref2 = torch.nn.Parameter(w2.clone())
        ref_opt = Muon(
            [{"params": [ref1, ref2], "algorithm": algorithm}],
            lr=0.01,
            wd=0.1,
            foreach=device_type == "cuda",
            orthogonalization_strategy="newton_schulz",
        )

        dt1 = torch.nn.Parameter(distribute_tensor(w1.clone(), mesh, [Shard(0)]))
        dt2 = torch.nn.Parameter(distribute_tensor(w2.clone(), mesh, [Shard(0)]))
        dt_opt = Muon(
            [{"params": [dt1, dt2], "algorithm": algorithm}],
            lr=0.01,
            wd=0.1,
            foreach=device_type == "cuda",
            orthogonalization_strategy="newton_schulz",
        )

        for _ in range(3):
            ref1.grad = g1.clone()
            ref2.grad = g2.clone()
            dt1.grad = distribute_tensor(g1.clone(), mesh, [Shard(0)])
            dt2.grad = distribute_tensor(g2.clone(), mesh, [Shard(0)])
            ref_opt.step()
            dt_opt.step()

        torch.testing.assert_close(
            cast(DTensor, dt1.detach()).full_tensor(), ref1, rtol=1e-2, atol=5e-3
        )
        torch.testing.assert_close(
            cast(DTensor, dt2.detach()).full_tensor(), ref2, rtol=1e-2, atol=5e-3
        )


def _homogeneous_dtensor_cpu_worker(rank: int, world_size: int) -> None:
    _homogeneous_dtensor_local_pointwise_worker(rank, world_size, "cpu")


def _homogeneous_dtensor_cuda_worker(rank: int, world_size: int) -> None:
    _homogeneous_dtensor_local_pointwise_worker(rank, world_size, "cuda")


def test_homogeneous_dtensor_local_pointwise_parity_cpu() -> None:
    run_distributed(_homogeneous_dtensor_cpu_worker, world_size=2)


@requires_2_gpus
def test_homogeneous_dtensor_local_pointwise_parity_cuda() -> None:
    run_distributed(
        _homogeneous_dtensor_cuda_worker, world_size=2, backend="nccl", device_type="cuda"
    )


def _dtensor_foreach_compile_nccl_worker(rank: int, world_size: int) -> None:
    from muonium.orthogonalize import foreach_zeropower

    mesh = init_device_mesh("cuda", (world_size,))
    dev = f"cuda:{rank}"
    cases: list[tuple[tuple[int, ...], Placement, int]] = [
        ((16, 8), Shard(0), 1),
        ((16, 8), Shard(0), 3),
        ((8, 16), Shard(1), 3),
        ((4, 16, 8), Shard(0), 2),
        ((4, 16, 8), Shard(1), 2),
        ((16, 8), Replicate(), 3),
    ]

    for idx, (shape, placement, batch) in enumerate(cases):
        torch.manual_seed(1000 + idx)
        full_ws = [torch.randn(shape, device=dev) for _ in range(batch)]
        full_gs = [torch.randn(shape, device=dev) for _ in range(batch)]

        d_gs = [distribute_tensor(g.clone(), mesh, [placement]) for g in full_gs]
        torch._dynamo.reset()
        exp = torch._dynamo.explain(
            lambda gs: foreach_zeropower(
                gs, steps=2, use_triton=False, strategy="newton_schulz"
            )
        )(d_gs)
        assert exp.graph_break_count == 0, (shape, placement, batch, exp.break_reasons)
        assert exp.graph_count == 1, (shape, placement, batch, exp.graph_count)

        dparams = [
            nn.Parameter(distribute_tensor(w.clone(), mesh, [placement])) for w in full_ws
        ]
        rparams = [nn.Parameter(w.clone()) for w in full_ws]
        for dp, rp, g in zip(dparams, rparams, full_gs, strict=True):
            dp.grad = distribute_tensor(g.clone(), mesh, [placement])
            rp.grad = g.clone()

        opt = Muon(
            dparams,
            lr=0.02,
            wd=0.05,
            foreach=True,
            compile=True,
            orthogonalization_strategy="polar_express",
        )
        ref_opt = Muon(
            rparams,
            lr=0.02,
            wd=0.05,
            foreach=True,
            compile=False,
            orthogonalization_strategy="polar_express",
        )
        opt.step()
        ref_opt.step()
        for dp, rp in zip(dparams, rparams, strict=True):
            torch.testing.assert_close(
                cast(DTensor, dp.detach()).full_tensor(), rp, rtol=2e-2, atol=1e-2
            )


@requires_2_gpus
def test_dtensor_foreach_compile_fullgraph_nccl() -> None:
    run_distributed(
        _dtensor_foreach_compile_nccl_worker,
        world_size=2,
        backend="nccl",
        device_type="cuda",
    )




