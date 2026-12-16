"""Check local and quota-based global subspaces against dense math."""

import math
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from testkit import run_distributed
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from muonium import Muon
from muonium.optim import pipeline as optim_pipeline
from muonium.optim.algorithms.selection import selected_shape
from muonium.orthogonalize import zeropower

VARIANTS = ("muon", "muonc", "normuon", "muonh", "normuonh", "dimuon")

two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")


def _shard(fulls, grads, mesh, placements):
    params = [nn.Parameter(distribute_tensor(x, mesh, placements)) for x in fulls]
    for p, g in zip(params, grads, strict=True):
        p.grad = distribute_tensor(g, mesh, placements)
    return params


def _collective_ops(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        fn()
    return [
        e.key
        for e in trace.key_averages()
        if e.key.startswith(("c10d::", "_c10d_functional::", "nccl:"))
    ]


def _local_worker(rank, world_size):
    mesh = init_device_mesh("cuda", (world_size,))
    # Verify the counter on a real NCCL operation before relying on a
    # zero count. The profiler does not change the optimizer dispatch path.
    probe = torch.ones(1, device="cuda")
    assert _collective_ops(lambda: dist.all_reduce(probe))
    torch.manual_seed(33)
    for shape in [(256, 96), (4, 96, 64)]:
        fulls = [torch.randn(shape, device="cuda") for _ in range(2)]
        grads = [torch.randn_like(x) for x in fulls]
        for algorithm in VARIANTS:
            params = _shard(fulls, grads, mesh, [Shard(0)])
            ref = [nn.Parameter(x.chunk(world_size)[rank].clone()) for x in fulls]
            for p, g in zip(ref, grads, strict=True):
                p.grad = g.chunk(world_size)[rank].clone()
            # Auto on FSDP must select rows even when columns are shorter.
            opts = {"algorithm": algorithm, "select_fraction": 0.25, "select_align": 1}
            opt = Muon([dict(params=params, **opts)], compile=False, foreach=True)
            baseline = Muon(
                [dict(params=ref, select_dim="row", **opts)], compile=False, foreach=False
            )
            # A local reference only knows its shard's dimensions. Rate scaling
            # always uses the full parameter, including for local selection.
            baseline.init_state()
            for q in ref:
                baseline.state[q]["lr_ratio"].fill_(math.sqrt(max(1, shape[-2] / shape[-1])))
            for _ in range(2):
                baseline.step()
                opt.step()
                for p, q in zip(params, ref, strict=True):
                    torch.testing.assert_close(p.to_local(), q, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(
                        opt.state[p]["momentum_buffer"].to_local(),
                        baseline.state[q]["momentum_buffer"],
                    )
            assert _collective_ops(opt.step) == []

    # An inner expert dimension shards unevenly as 3/2, but complete
    # matrices belong to each rank, even with joint orthogonalization.
    shape = (2, 5, 80, 48)
    weight = torch.randn(shape, device="cuda")
    grad = torch.randn_like(weight)
    for scope in ("local", "global"):
        p = _shard([weight], [grad], mesh, [Shard(1)])[0]
        q = nn.Parameter(p.to_local().clone())
        q.grad = p.grad.to_local().clone()
        opts = {"algorithm": "normuon", "select_fraction": 0.25, "select_align": 1}
        opt = Muon([dict(params=[p], select_scope=scope, **opts)], compile=False)
        ref = Muon([dict(params=[q], select_dim="col", **opts)], compile=False, foreach=False)
        opt.init_state()
        assert _collective_ops(opt.step) == []
        ref.step()
        for name in ("momentum_buffer", "variance_neuron"):
            assert opt.state[p][name].placements == (Shard(1),)
            torch.testing.assert_close(opt.state[p][name].to_local(), ref.state[q][name])
        assert opt.state[p]["variance_neuron"].shape == (2, 5, 1, 48)
        torch.testing.assert_close(p.to_local(), q)


@two_gpus
def test_zero_collectives_for_local_shards():
    run_distributed(_local_worker, backend="nccl", device_type="cuda")


def _reference(g, shards, *, norm=False):
    # A separate quota on each rank is intentional. Rank zero can have all
    # the highest scores without monopolizing the global orthogonalization.
    chunks = g.chunk(shards, -2)
    r = g.size(-2) // shards // 4
    indices = [
        part.square().sum(-1).topk(r, sorted=False).indices + j * chunks[0].size(-2)
        for j, part in enumerate(chunks)
    ]
    ix = torch.cat(indices, -1).unsqueeze(-1).expand(*g.shape[:-2], -1, g.size(-1))
    signal = g.gather(-2, ix)
    buf = g.clone().scatter_(-2, ix, signal * 0.75)
    u = zeropower(signal.bfloat16(), steps=2, strategy="polar_express").float()
    if norm:
        inv = 1 / ((0.05 * u.square().mean(-1, keepdim=True)).sqrt() + 1e-8)
        scaled = u * inv
        u = scaled * (
            u.norm(dim=(-2, -1), keepdim=True) / scaled.norm(dim=(-2, -1), keepdim=True)
        )
    rate = 0.125 * math.sqrt(max(1, g.size(-2) / g.size(-1)))
    return buf, torch.zeros_like(g).scatter_(-2, ix, -rate * u)


def _check_global_pipelined_case(mesh, world_size, shape, shard_dim):
    grads = [torch.randn(shape, device="cuda") for _ in range(6)]
    for g in grads:
        g[..., :64, :] *= 8
    params = _shard([torch.zeros_like(g) for g in grads], grads, mesh, [Shard(shard_dim)])
    # Shard(0) selects rows. A 3D tensor sharded on dimension 1
    # defaults to its shorter matrix dimension (columns here).
    auto = selected_shape(params[0], "auto", 0.25, 1)
    assert auto == ((32, 96) if shard_dim == 0 else (2, 128, 24))
    group = {
        "params": params,
        "algorithm": "normuon",
        "select_scope": "global",
        "select_dim": "row",
        "select_align": 1,
        "select_fraction": 0.25,
    }
    opt = Muon(
        [group],
        lr=0.125,
        wd=0,
        momentum=0.75,
        ns_steps=2,
        batch_size=2,
        foreach=True,
        compile=False,
    )
    events, payloads, reductions = [], [], []
    orig_a2a = funcol.all_to_all_single
    orig_sum = funcol.all_reduce
    orig_fwd = optim_pipeline.start_forward_ortho
    orig_compute = optim_pipeline.finish_forward_and_compute_ortho
    orig_rev = optim_pipeline.start_reverse_ortho

    def exchange(tensor, *args, **kwargs):
        payloads.append(tensor.numel() * tensor.element_size())
        return orig_a2a(tensor, *args, **kwargs)

    def reduce_stats(tensor, *args, **kwargs):
        events.append("correct")
        reductions.append(tensor.numel())
        return orig_sum(tensor, *args, **kwargs)

    def forward(batch, **kwargs):
        assert all(t.shape[-2:] == (32, 96) for t in batch)
        assert kwargs["packed"].shape[-2:] == (16, 96)
        events.append("forward")
        return orig_fwd(batch, **kwargs)

    def compute(*args, **kwargs):
        events.append("compute")
        return orig_compute(*args, **kwargs)

    def reverse(*args, **kwargs):
        events.append("reverse")
        return orig_rev(*args, **kwargs)

    with (
        patch.object(funcol, "all_to_all_single", exchange),
        patch.object(funcol, "all_reduce", reduce_stats),
        patch.object(optim_pipeline, "start_forward_ortho", forward),
        patch.object(optim_pipeline, "finish_forward_and_compute_ortho", compute),
        patch.object(optim_pipeline, "start_reverse_ortho", reverse),
    ):
        opt.step()
    # Enqueue each pending norm correction before the next reverse, so
    # the next compute needn't wait for both on the same communicator.
    assert events == [
        "forward",
        "forward",
        "compute",
        "reverse",
        "forward",
        "compute",
        "correct",
        "reverse",
        "compute",
        "correct",
        "reverse",
        "correct",
    ]
    # Six exchanges (three waves, two directions). Each carries two
    # matrices per rank, at one quarter of their full BF16 payload.
    assert payloads == [2 * math.prod(shape) // world_size // 4 * 2] * 6
    assert reductions == [2 * math.prod(shape[:-2]) * 2] * 3
    for p, grad in zip(params, grads, strict=True):
        buf, update = _reference(grad, world_size, norm=True)
        assert opt.state[p]["variance_neuron"].placements == (Shard(shard_dim),)
        torch.testing.assert_close(opt.state[p]["momentum_buffer"].full_tensor(), buf)
        torch.testing.assert_close(p.full_tensor(), update, atol=1e-4, rtol=1e-3)


def _global_worker(rank, world_size):
    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(75)
    for shape, shard_dim in [((128, 96), 0), ((2, 128, 96), 1)]:
        _check_global_pipelined_case(mesh, world_size, shape, shard_dim)

    # On TP column shards, squared scores and variance need all columns.
    # Different process seeds must not change a random row selection.
    for method in ("random", "topk"):
        g = torch.randn(64, 128, device="cuda")
        p = _shard([torch.zeros_like(g)], [g], mesh, [Shard(1)])[0]
        group = {
            "params": [p],
            "algorithm": "normuon",
            "select_scope": "global",
            "select_dim": "row",
            "select_method": method,
            "select_align": 1,
            "select_fraction": 0.25,
        }
        opt = Muon(
            [group],
            lr=0.125,
            wd=0,
            momentum=0.75,
            ns_steps=2,
            foreach=True,
            compile=method == "random",
            compile_options={"fullgraph": True},
        )
        torch.manual_seed(91 + rank)
        opt.step()
        buf = opt.state[p]["momentum_buffer"].full_tensor()
        actual = p.full_tensor()
        # distribute_tensor sources the gradient from rank zero.
        assert opt.state[p]["variance_neuron"].placements == (Replicate(),)
        g = p.grad.full_tensor()
        selected = buf != g
        assert torch.equal(selected.any(-1), selected.all(-1))
        assert selected[:, 0].sum() == 16
        if method == "topk":
            expected_buf, expected_update = _reference(g, 1, norm=True)
            torch.testing.assert_close(buf, expected_buf)
            torch.testing.assert_close(actual, expected_update, atol=1e-4, rtol=1e-3)
        else:
            assert (actual[~selected] == 0).all()
            assert torch.isfinite(actual).all()


@two_gpus
def test_global_quota_reduces_bytes_and_pipelines():
    run_distributed(_global_worker, backend="nccl", device_type="cuda")


def _column_worker(rank, world_size):
    # Exercise the entire distributed step in one graph, including the
    # wraparound step. Each shard owns its selected column statistics.
    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(136)
    shape = (2, 64, 128)
    expected = torch.randn(shape, device="cuda")
    buf = torch.zeros_like(expected)
    variance = torch.zeros_like(expected[..., :1, :])
    p = _shard([expected.clone()], [buf], mesh, [Shard(2)])[0]
    group = {
        "params": [p],
        "algorithm": "normuon",
        "select_scope": "global",
        "select_dim": "col",
        "select_method": "cyclic",
        "select_fraction": 0.375,
        "select_align": 8,
    }
    opt = Muon(
        [group],
        lr=0.125,
        wd=0.25,
        use_cautious_wd=False,
        momentum=0.75,
        orthogonalization_strategy="gram_restart_fp16",
        capturable=True,
        foreach=True,
    )
    opt.init_state()
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return torch._inductor.compile(gm, inputs)

    def step():
        opt.step()

    compiled = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
    for t in range(4):
        grad = torch.randn_like(expected)
        p.grad = distribute_tensor(grad, mesh, [Shard(2)])
        compiled()
        # Explicit union of two cyclic windows, with separate FP32 feedback.
        local = (torch.arange(24, device="cuda") + 24 * t) % 64
        ix = torch.cat([local, local + 64])
        buf += grad
        signal = buf[..., ix]
        buf[..., ix] *= 0.75
        u = zeropower(signal.bfloat16(), strategy="gram_restart_fp16").float()
        variance[..., ix] = variance[..., ix].lerp(u.square().mean(-2, keepdim=True), 0.05)
        direction = u / (variance[..., ix].sqrt() + 1e-8)
        direction *= u.norm(dim=(-2, -1), keepdim=True) / direction.norm(
            dim=(-2, -1), keepdim=True
        )
        expected *= 1 - 0.125 * 0.25
        expected[..., ix] -= 0.125 * direction
        state = opt.state[p]
        torch.testing.assert_close(state["momentum_buffer"].full_tensor(), buf)
        torch.testing.assert_close(state["variance_neuron"].full_tensor(), variance)
        torch.testing.assert_close(p.full_tensor(), expected, rtol=1e-3, atol=1e-4)
    assert len(graphs) == 1


@two_gpus
def test_global_expert_columns_single_fullgraph():
    run_distributed(_column_worker, backend="nccl", device_type="cuda")


def _tp_worker(rank, world_size):
    # A real 2x2 CPU process group exercises both sharded matrix dimensions
    # independently, even on a two-GPU workstation.
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp", "tp"))
    torch.manual_seed(88)
    g = torch.randn(32, 16)
    g[:16].mul_(5)
    for method in ("topk", "random", "cyclic"):
        p = _shard([torch.zeros_like(g)], [g], mesh, [Shard(0), Shard(1)])[0]
        group = {
            "params": [p],
            "algorithm": "normuon",
            "select_scope": "global",
            "select_dim": "row",
            "select_method": method,
            "select_align": 1,
            "select_fraction": 0.25,
        }
        opt = Muon(
            [group], lr=0.125, wd=0, momentum=0.75, ns_steps=2, foreach=False, compile=False
        )
        torch.manual_seed(109 + rank)
        opt.step()
        buf = opt.state[p]["momentum_buffer"].full_tensor()
        actual = p.full_tensor()
        if method == "topk":
            expected_buf, expected_update = _reference(g, 2, norm=True)
            torch.testing.assert_close(buf, expected_buf)
            torch.testing.assert_close(actual, expected_update, atol=1e-5, rtol=1e-4)
        else:
            selected = buf != g
            assert torch.equal(selected.any(-1), selected.all(-1))
            assert selected[:, 0].reshape(2, 16).sum(-1).tolist() == [4, 4]
            if method == "cyclic":
                assert selected[:, 0].nonzero().flatten().tolist() == [
                    0,
                    1,
                    2,
                    3,
                    16,
                    17,
                    18,
                    19,
                ]
            torch.testing.assert_close(buf, torch.where(selected, 0.75 * g, g))
            assert (actual[~selected] == 0).all()
            assert torch.isfinite(actual).all()

    # Reorder a dense reference so each consecutive cyclic window is the
    # union of two shard quotas. This compares all variant-specific transforms
    # across both matrix axes, including conditioning after the first step.
    generator = torch.Generator().manual_seed(2026)
    for axis, dim in [(-2, "row"), (-1, "col")]:
        order = torch.arange(g.shape[axis]).view(2, 4, -1).transpose(0, 1).flatten()
        for algorithm in VARIANTS:
            initial = torch.randn(g.shape, generator=generator)
            p = _shard([initial], [g], mesh, [Shard(0), Shard(1)])[0]
            q = nn.Parameter(initial.index_select(axis, order))
            config = {
                "algorithm": algorithm,
                "select_dim": dim,
                "select_fraction": 0.25,
                "select_align": 1,
                "select_method": "cyclic",
                "muon_beta2": 0.8,
                "max_lr": 0.125,
                "dimuon_damping": 0.02,
            }
            make_optimizer = partial(
                Muon,
                lr=0.0625,
                wd=0.1,
                use_cautious_wd=False,
                ns_steps=2,
                foreach=False,
                compile=False,
            )
            opt = make_optimizer([dict(params=[p], select_scope="global", **config)])
            ref = make_optimizer([dict(params=[q], **config)])
            for _ in range(5):
                grad = torch.randn(g.shape, generator=generator)
                p.grad = distribute_tensor(grad, mesh, [Shard(0), Shard(1)])
                q.grad = grad.index_select(axis, order)
                opt.step()
                ref.step()
            actual = p.full_tensor().index_select(axis, order)
            torch.testing.assert_close(actual, q, atol=1e-4, rtol=1e-3)
            for name in ("momentum_buffer", "variance_neuron"):
                if name in ref.state[q]:
                    actual = opt.state[p][name].full_tensor().index_select(axis, order)
                    torch.testing.assert_close(actual, ref.state[q][name], atol=1e-6, rtol=1e-4)

    # A 5-row weight shards as 2/2/1/0 on four ranks. The last participant
    # still sends its zero slot and must never index an empty local buffer.
    mesh = init_device_mesh("cpu", (world_size,))
    g = torch.arange(40, dtype=torch.float32).reshape(5, 8)
    p = _shard([torch.zeros_like(g)], [g], mesh, [Shard(0)])[0]
    group = {
        "params": [p],
        "select_fraction": 0.25,
        "select_scope": "global",
        "select_align": 1,
    }
    opt = Muon([group], lr=0.125, wd=0, momentum=0.75, ns_steps=2, foreach=False, compile=False)
    opt.step()
    indices = [1, 3, 4]
    signal = torch.cat([g[indices], torch.zeros(1, 8)])
    update = zeropower(signal.bfloat16(), steps=2, strategy="polar_express").float()
    expected = torch.zeros_like(g)
    expected[indices] = -0.125 * update[:3]
    torch.testing.assert_close(p.full_tensor(), expected)
    buf = g.clone()
    buf[indices] *= 0.75
    torch.testing.assert_close(opt.state[p]["momentum_buffer"].full_tensor(), buf)


def test_multi_axis_tp_and_fsdp():
    run_distributed(_tp_worker, world_size=4)


def _mixed_global_worker(rank, world_size):
    # Each parameter has only one matrix, so adjacent groups share an owner
    # wave even when their prepare and apply stages need different reductions.
    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(731)
    weights = [torch.randn(64, 96, device="cuda") for _ in VARIANTS]
    params = [nn.Parameter(distribute_tensor(w, mesh, [Shard(0)])) for w in weights]
    # Concatenating one cyclic quarter from each shard must produce the
    # same updates as taking a whole quarter after this row permutation.
    order = torch.arange(64, device="cuda").view(world_size, 4, -1).transpose(0, 1).flatten()
    dense = [nn.Parameter(w.index_select(0, order)) for w in weights]

    def make_optimizer(xs, sharded):
        return Muon(
            [
                {
                    "params": [p],
                    "algorithm": name,
                    "max_lr": 0.125,
                    "muon_beta2": 0.8,
                    "dimuon_damping": 0.01,
                }
                for name, p in zip(VARIANTS, xs, strict=True)
            ],
            lr=0.03125,
            wd=0.125,
            use_cautious_wd=False,
            momentum=0.75,
            select_scope="global" if sharded else "local",
            select_fraction=0.25,
            select_dim="row",
            select_method="cyclic",
            select_align=1,
            ns_steps=2,
            foreach=sharded,
            compile=sharded,
            compile_options={"fullgraph": True},
        )

    opt = make_optimizer(params, True)
    ref = make_optimizer(dense, False)
    start = optim_pipeline.start_forward_ortho
    owners = []

    def record(*args, **kwargs):
        owners.append(kwargs["owner_offset"])
        return start(*args, **kwargs)

    for _ in range(5):
        for p, q in zip(params, dense, strict=True):
            grad = torch.randn_like(q)
            p.grad = distribute_tensor(grad, mesh, [Shard(0)])
            q.grad = grad.index_select(0, order)
        owners.clear()
        with patch.object(optim_pipeline, "start_forward_ortho", record):
            opt.step()
        assert owners == [0, 1] * 3
        ref.step()
        for p, q in zip(params, dense, strict=True):
            assert isinstance(p, DTensor)
            torch.testing.assert_close(
                p.full_tensor().index_select(0, order), q, atol=2e-6, rtol=1e-5
            )
            for key in ("momentum_buffer", "variance_neuron"):
                if key in ref.state[q]:
                    actual = opt.state[p][key].full_tensor().index_select(0, order)
                    torch.testing.assert_close(actual, ref.state[q][key])


@two_gpus
def test_compiled_global_mixed_variants_rotate_owners():
    run_distributed(_mixed_global_worker, backend="nccl", device_type="cuda")
