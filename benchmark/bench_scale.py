"""Multi-scale, multi-parallelism optimizer-step benchmark (Muonium vs. TorchTitan DistMuon).

Covers 1B, 10B, and 1T parameter scales across ``fsdp``, ``ep+fsdp``, ``tp+fsdp``, and
``ep+tp+fsdp`` topologies, designed for 8x H100 NVLink and multi-node 8x H100 InfiniBand.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Placement, Shard

from muonium import Muon


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    n_layers: int
    d_model: int
    ffn_shared: int
    n_experts: int
    moe_inter: int

    def layer_param_shapes(self) -> list[tuple[str, tuple[int, ...], str]]:
        """Return ``(suffix, global_shape, tp_role)`` for one transformer layer.

        ``tp_role`` is ``"col"`` (row-split output dim 0 under TP) or ``"row"``
        (column-split input dim 1 under TP; dim 2 for 3D experts).
        """
        d = self.d_model
        ffn = self.ffn_shared
        specs: list[tuple[str, tuple[int, ...], str]] = [
            ("attn.qkv.weight", (3 * d, d), "col"),
            ("attn.out.weight", (d, d), "row"),
            ("shared.w13.weight", (2 * ffn, d), "col"),
            ("shared.w2.weight", (d, ffn), "row"),
        ]
        if self.n_experts > 0:
            e = self.n_experts
            m = self.moe_inter
            specs.extend(
                [
                    ("experts.w13.weight", (e, 2 * m, d), "col"),
                    ("experts.w2.weight", (e, d, m), "row"),
                ]
            )
        return specs

    @property
    def params_per_layer(self) -> int:
        return sum(math.prod(shape) for _, shape, _ in self.layer_param_shapes())

    @property
    def total_params(self) -> int:
        return self.n_layers * self.params_per_layer


MODEL_SPECS: dict[str, ModelSpec] = {
    "1b": ModelSpec(
        name="1b",
        n_layers=16,
        d_model=1024,
        ffn_shared=2048,
        n_experts=16,
        moe_inter=1024,
    ),
    "10b": ModelSpec(
        name="10b",
        n_layers=24,
        d_model=2048,
        ffn_shared=4096,
        n_experts=32,
        moe_inter=2048,
    ),
    "1t": ModelSpec(
        name="1t",
        n_layers=76,
        d_model=8192,
        ffn_shared=16384,
        n_experts=256,
        moe_inter=2048,
    ),
    "1b_dense": ModelSpec(
        name="1b_dense",
        n_layers=16,
        d_model=2048,
        ffn_shared=8192,
        n_experts=0,
        moe_inter=0,
    ),
    "10b_dense": ModelSpec(
        name="10b_dense",
        n_layers=40,
        d_model=4096,
        ffn_shared=16384,
        n_experts=0,
        moe_inter=0,
    ),
}

PARALLELISMS = ("fsdp", "ep+fsdp", "tp+fsdp", "ep+tp+fsdp")
VARIANTS = ("distmuon", "distmuon_triton", "muonium_ns", "muonium_pe")


@dataclass(frozen=True, slots=True)
class ParallelismConfig:
    mode: str
    world_size: int
    dp_dense: int
    tp: int
    ep: int
    edp: int


def resolve_parallelism(
    mode: str,
    world_size: int,
    n_experts: int,
    *,
    tp_override: int | None = None,
    ep_override: int | None = None,
) -> ParallelismConfig:
    if mode not in PARALLELISMS:
        raise ValueError(f"Unknown parallelism {mode!r}; expected one of {PARALLELISMS}")
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    if mode == "fsdp":
        return ParallelismConfig(
            mode=mode, world_size=world_size, dp_dense=world_size, tp=1, ep=1, edp=1
        )

    if mode == "tp+fsdp":
        tp = tp_override if tp_override is not None else (8 if world_size >= 16 else min(4, max(1, world_size // 2)))
        if tp < 1 or world_size % tp != 0:
            raise ValueError(f"world_size={world_size} must be divisible by tp={tp}")
        return ParallelismConfig(
            mode=mode,
            world_size=world_size,
            dp_dense=world_size // tp,
            tp=tp,
            ep=1,
            edp=1,
        )

    if n_experts <= 0:
        raise ValueError(f"Parallelism {mode!r} requires n_experts > 0")

    if mode == "ep+fsdp":
        if ep_override is not None:
            ep = ep_override
        else:
            target = 8 if world_size >= 16 else min(4, max(1, world_size // 2))
            ep = math.gcd(n_experts, min(target, world_size))
        if ep < 1 or world_size % ep != 0 or n_experts % ep != 0:
            raise ValueError(
                f"Invalid ep={ep} for world_size={world_size}, n_experts={n_experts}"
            )
        return ParallelismConfig(
            mode=mode,
            world_size=world_size,
            dp_dense=world_size,
            tp=1,
            ep=ep,
            edp=world_size // ep,
        )

    # ep+tp+fsdp
    if tp_override is not None and ep_override is not None:
        tp, ep = tp_override, ep_override
    elif world_size == 8:
        tp, ep = 2, 2
    elif world_size == 16:
        tp, ep = 2, 4
    elif world_size == 32:
        tp, ep = 4, 4
    else:
        tp = tp_override if tp_override is not None else min(8, world_size)
        ep_budget = world_size // tp
        ep = ep_override if ep_override is not None else math.gcd(n_experts, min(8, ep_budget))
    if tp < 1 or ep < 1 or world_size % (tp * ep) != 0 or n_experts % ep != 0:
        raise ValueError(
            f"Invalid (tp={tp}, ep={ep}) for world_size={world_size}, n_experts={n_experts}"
        )
    return ParallelismConfig(
        mode=mode,
        world_size=world_size,
        dp_dense=world_size // tp,
        tp=tp,
        ep=ep,
        edp=world_size // (tp * ep),
    )


def choose_measured_layers(
    spec: ModelSpec,
    world_size: int,
    param_dtype: torch.dtype,
    *,
    requested_layers: int | None = None,
    hbm_bytes: int = 80 * 1024**3,
    max_hbm_fraction: float = 0.55,
) -> int:
    """Return how many layers fit safely per rank on HBM without OOMing."""
    if requested_layers is not None:
        if not 1 <= requested_layers <= spec.n_layers:
            raise ValueError(
                f"--layers={requested_layers} must be in [1, {spec.n_layers}] for {spec.name}"
            )
        return requested_layers
    elem_bytes = torch.empty((), dtype=param_dtype).element_size()
    # Persistent per-rank storage: param + grad + momentum_buffer = 3 * elem_bytes,
    # plus ~1.5 * elem_bytes headroom for per-bucket BF16 staging & NS scratch.
    bytes_per_param = 4.5 * elem_bytes
    per_layer_per_rank_bytes = (spec.params_per_layer / world_size) * bytes_per_param
    budget_bytes = hbm_bytes * max_hbm_fraction
    fit = max(1, int(budget_bytes // per_layer_per_rank_bytes))
    return min(spec.n_layers, fit)


def load_distmuon(checkout: Path):
    path = checkout / "torchtitan/distributed/flex_shard/__init__.py"
    spec = importlib.util.spec_from_file_location("benchmark_flex_shard", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load flex_shard package from {path}")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return package


def _build_meshes(cfg: ParallelismConfig) -> dict[str, Any]:
    """Build DeviceMeshes and 1D transport meshes for ``cfg`` collectively on all ranks."""
    meshes: dict[str, Any] = {}
    world_ranks = list(range(cfg.world_size))

    if cfg.mode == "fsdp":
        meshes["dense"] = init_device_mesh(
            "cuda", (cfg.world_size,), mesh_dim_names=("dp_shard",)
        )
        meshes["experts"] = meshes["dense"]
        meshes["transport"] = ()
        return meshes

    if cfg.mode == "tp+fsdp":
        dense_mesh = init_device_mesh(
            "cuda", (cfg.dp_dense, cfg.tp), mesh_dim_names=("dp_shard", "tp")
        )
        flat_mesh = DeviceMesh.from_group(
            dist.new_group(world_ranks),
            "cuda",
            mesh=torch.tensor(world_ranks),
            mesh_dim_names=("dp_shard_tp",),
        )
        meshes["dense"] = dense_mesh
        meshes["experts"] = dense_mesh
        meshes["transport"] = (flat_mesh,)
        return meshes

    if cfg.mode == "ep+fsdp":
        meshes["dense"] = init_device_mesh(
            "cuda", (cfg.world_size,), mesh_dim_names=("dp_shard",)
        )
        meshes["experts"] = init_device_mesh(
            "cuda", (cfg.edp, cfg.ep), mesh_dim_names=("edp_shard", "ep")
        )
        meshes["transport"] = ()
        return meshes

    # ep+tp+fsdp
    dense_mesh = init_device_mesh(
        "cuda", (cfg.dp_dense, cfg.tp), mesh_dim_names=("dp_shard", "tp")
    )
    expert_mesh = init_device_mesh(
        "cuda", (cfg.edp, cfg.ep, cfg.tp), mesh_dim_names=("edp_shard", "ep", "tp")
    )
    flat_mesh = DeviceMesh.from_group(
        dist.new_group(world_ranks),
        "cuda",
        mesh=torch.tensor(world_ranks),
        mesh_dim_names=("dp_shard_tp",),
    )
    # Build one 1D transport mesh per EP slice (covering (edp_shard, tp)).
    # Every rank must enter dist.new_group in the exact same order.
    rank_tensor = expert_mesh.mesh  # shape (edp, ep, tp)
    rank = dist.get_rank()
    my_ep_slice_mesh: DeviceMesh | None = None
    for ep_idx in range(cfg.ep):
        slice_ranks = rank_tensor[:, ep_idx, :].reshape(-1).tolist()
        pg = dist.new_group(slice_ranks)
        if rank in slice_ranks:
            my_ep_slice_mesh = DeviceMesh.from_group(
                pg,
                "cuda",
                mesh=torch.tensor(slice_ranks),
                mesh_dim_names=("edp_shard_tp",),
            )
    transport: list[DeviceMesh] = [flat_mesh]
    if my_ep_slice_mesh is not None and my_ep_slice_mesh.size() != flat_mesh.size():
        transport.append(my_ep_slice_mesh)
    meshes["dense"] = dense_mesh
    meshes["experts"] = expert_mesh
    meshes["transport"] = tuple(transport)
    return meshes


def _storage_and_compute_spec(
    name: str,
    shape: tuple[int, ...],
    tp_role: str,
    cfg: ParallelismConfig,
    meshes: dict[str, Any],
    upstream: Any | None,
) -> tuple[DeviceMesh, tuple[Placement, ...], Any | None]:
    """Return ``(mesh, storage_placements, DistMuon ComputeLayout | None)``."""
    is_expert = len(shape) == 3

    if cfg.mode == "fsdp":
        mesh = meshes["experts"] if is_expert else meshes["dense"]
        if is_expert:
            shard_dim = 0 if shape[0] >= cfg.world_size and shape[0] % cfg.world_size == 0 else 1
            placements: tuple[Placement, ...] = (Shard(shard_dim),)
            layout = (
                upstream.ComputeLayout(
                    shardings_by_mesh_axis={"dp_shard": Shard(0)},
                    compute_dtype=torch.bfloat16,
                )
                if upstream is not None
                else None
            )
        else:
            placements = (Shard(0),)
            layout = (
                upstream.ComputeLayout(
                    shardings_by_mesh_axis={"dp_shard": upstream.Owned()},
                    compute_dtype=torch.bfloat16,
                )
                if upstream is not None
                else None
            )
        return mesh, placements, layout

    if cfg.mode == "tp+fsdp":
        mesh = meshes["dense"]
        if is_expert:
            if shape[0] >= cfg.dp_dense and shape[0] % cfg.dp_dense == 0:
                placements = (Shard(0), Shard(1)) if tp_role == "col" else (Shard(0), Shard(2))
            else:
                placements = (Shard(2), Shard(1)) if tp_role == "col" else (Shard(1), Shard(2))
            layout = (
                upstream.ComputeLayout(
                    shardings_by_mesh_axis={
                        "dp_shard": Shard(0),
                        "tp": Shard(0),
                    },
                    compute_dtype=torch.bfloat16,
                )
                if upstream is not None
                else None
            )
        else:
            placements = (Shard(1), Shard(0)) if tp_role == "col" else (Shard(0), Shard(1))
            layout = (
                upstream.ComputeLayout(
                    shardings_by_mesh_axis={
                        "dp_shard": upstream.Owned(),
                        "tp": upstream.Owned(),
                    },
                    compute_dtype=torch.bfloat16,
                )
                if upstream is not None
                else None
            )
        return mesh, placements, layout

    if cfg.mode == "ep+fsdp":
        if is_expert:
            mesh = meshes["experts"]
            placements = (Shard(1), Shard(0))
            layout = (
                upstream.ComputeLayout(
                    shardings_by_mesh_axis={"edp_shard": Shard(0), "ep": Shard(0)},
                    shard_order_by_tensor_dim={0: ("ep", "edp_shard")},
                    compute_dtype=torch.bfloat16,
                )
                if upstream is not None
                else None
            )
        else:
            mesh = meshes["dense"]
            placements = (Shard(0),)
            layout = (
                upstream.ComputeLayout(
                    shardings_by_mesh_axis={"dp_shard": upstream.Owned()},
                    compute_dtype=torch.bfloat16,
                )
                if upstream is not None
                else None
            )
        return mesh, placements, layout

    # ep+tp+fsdp
    if is_expert:
        mesh = meshes["experts"]
        placements = (
            (Shard(1), Shard(0), Shard(2))
            if tp_role == "col"
            else (Shard(2), Shard(0), Shard(1))
        )
        layout = (
            upstream.ComputeLayout(
                shardings_by_mesh_axis={
                    "edp_shard": Shard(0),
                    "ep": Shard(0),
                    "tp": Shard(0),
                },
                shard_order_by_tensor_dim={0: ("ep", "edp_shard", "tp")},
                compute_dtype=torch.bfloat16,
            )
            if upstream is not None
            else None
        )
    else:
        mesh = meshes["dense"]
        placements = (Shard(1), Shard(0)) if tp_role == "col" else (Shard(0), Shard(1))
        layout = (
            upstream.ComputeLayout(
                shardings_by_mesh_axis={
                    "dp_shard": upstream.Owned(),
                    "tp": upstream.Owned(),
                },
                compute_dtype=torch.bfloat16,
            )
            if upstream is not None
            else None
        )
    return mesh, placements, layout


def _local_shard_shape(
    global_shape: tuple[int, ...], mesh: DeviceMesh, placements: tuple[Placement, ...]
) -> tuple[int, ...]:
    shape = list(global_shape)
    for axis, placement in enumerate(placements):
        if isinstance(placement, Shard):
            dim = placement.dim
            size = mesh.size(axis)
            if shape[dim] % size != 0:
                raise ValueError(
                    f"Global shape {global_shape} dim {dim} not divisible by mesh axis {axis} size {size}"
                )
            shape[dim] //= size
    return tuple(shape)


def _make_workload_tensors(
    spec: ModelSpec,
    n_layers: int,
    cfg: ParallelismConfig,
    meshes: dict[str, Any],
    param_dtype: torch.dtype,
    upstream: Any | None,
    seed: int,
) -> tuple[
    list[str],
    list[torch.nn.Parameter],
    list[torch.Tensor],
    dict[str, Any],
]:
    """Allocate local shard DTensors for one optimizer variant."""
    torch.manual_seed(seed)
    names: list[str] = []
    params: list[torch.nn.Parameter] = []
    masters: list[torch.Tensor] = []
    compute_layouts: dict[str, Any] = {}

    for layer_idx in range(n_layers):
        for suffix, global_shape, tp_role in spec.layer_param_shapes():
            fqn = f"layers.{layer_idx}.{suffix}"
            mesh, placements, layout = _storage_and_compute_spec(
                fqn, global_shape, tp_role, cfg, meshes, upstream
            )
            local_shape = _local_shard_shape(global_shape, mesh, placements)
            local_p = torch.randn(local_shape, device="cuda", dtype=param_dtype)
            local_g = torch.randn(local_shape, device="cuda", dtype=param_dtype)
            dt_p = DTensor.from_local(local_p, mesh, placements, run_check=False)
            dt_g = DTensor.from_local(local_g.clone(), mesh, placements, run_check=False)
            p = torch.nn.Parameter(dt_p)
            p.grad = dt_g
            names.append(fqn)
            params.append(p)
            masters.append(local_g)
            if layout is not None:
                compute_layouts[fqn] = layout
    return names, params, masters, compute_layouts


def _build_optimizer(
    kind: str,
    params: list[torch.nn.Parameter],
    names: list[str],
    compute_layouts: dict[str, Any],
    meshes: dict[str, Any],
    upstream: Any | None,
    bucket_mode: str,
):
    if kind.startswith("distmuon"):
        if upstream is None:
            raise ValueError(f"Variant {kind!r} requires --torchtitan")
        ctor = getattr(upstream, "DistMuon", None) or upstream.build_dist_muon
        bucket_configs = (
            [upstream.BucketConfig(patterns=("*",), name="all")]
            if bucket_mode == "all"
            else [
                upstream.BucketConfig(patterns=(f"layers.{i}.*",), name=f"layer{i}")
                for i in sorted({int(n.split(".")[1]) for n in names})
            ]
        )
        opt = ctor(
            [{"params": params, "param_names": names}],
            compute_sharding_by_fqn=compute_layouts,
            bucket_configs=bucket_configs,
            transport_meshes=meshes["transport"],
            lr=0.01,
            weight_decay=0.0,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
        )
        if kind == "distmuon_triton":
            opt._set_kernels("triton")
        return opt

    # Group Muonium parameters by (shape, placements, device_mesh) via public param groups.
    groups: dict[tuple, list[torch.nn.Parameter]] = {}
    for p in params:
        dt = p.data
        assert isinstance(dt, DTensor)
        key = (tuple(p.shape), dt.placements, id(dt.device_mesh))
        groups.setdefault(key, []).append(p)
    return Muon(
        [{"params": group} for group in groups.values()],
        lr=0.01,
        wd=0.0,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        foreach=True,
        use_cautious_wd=False,
        orthogonalization_strategy=(
            "newton_schulz" if kind == "muonium_ns" else "polar_express"
        ),
    )


def _validate_topology(
    cfg: ParallelismConfig,
    meshes: dict[str, Any],
    upstream: Any,
    param_dtype: torch.dtype,
) -> list[dict[str, Any]]:
    """Run a small 2-step directional parity sanity check between DistMuon and Muonium."""
    tiny_spec = ModelSpec(
        name="tiny_check",
        n_layers=1,
        d_model=64,
        ffn_shared=64,
        n_experts=max(8, cfg.ep * 2),
        moe_inter=32,
    )
    rank = dist.get_rank()
    records = []
    _, p_dist, masters, layouts = _make_workload_tensors(
        tiny_spec, 1, cfg, meshes, param_dtype, upstream, seed=1701 + rank
    )
    names = [f"layers.0.{suffix}" for suffix, _, _ in tiny_spec.layer_param_shapes()]
    opt_dist = _build_optimizer("distmuon", p_dist, names, layouts, meshes, upstream, "layer")

    _, p_muon, _, _ = _make_workload_tensors(
        tiny_spec, 1, cfg, meshes, param_dtype, None, seed=1701 + rank
    )
    opt_muon = _build_optimizer("muonium_ns", p_muon, names, {}, meshes, None, "layer")

    for step in range(2):
        before_d = [cast(DTensor, p.detach()).to_local().clone() for p in p_dist]
        before_m = [cast(DTensor, p.detach()).to_local().clone() for p in p_muon]
        torch._foreach_copy_([cast(DTensor, p.grad).to_local() for p in p_dist], masters)
        torch._foreach_copy_([cast(DTensor, p.grad).to_local() for p in p_muon], masters)
        opt_dist.step()
        opt_muon.step()
        totals = torch.zeros(4, device="cuda", dtype=torch.float64)
        for bd, pd, bm, pm in zip(before_d, p_dist, before_m, p_muon, strict=True):
            a = (bd - cast(DTensor, pd.detach()).to_local()).float()
            b = (bm - cast(DTensor, pm.detach()).to_local()).float()
            totals[0] += (a - b).square().sum()
            totals[1] += a.square().sum()
            totals[2] += b.square().sum()
            totals[3] += (a * b).sum()
        dist.all_reduce(totals)
        err2, na, nb, dot = totals.tolist()
        rel_l2 = math.sqrt(err2 / na)
        cosine = dot / math.sqrt(na * nb)
        assert rel_l2 < 0.1 and cosine > 0.995, (cfg.mode, step, rel_l2, cosine)
        records.append(dict(mode=cfg.mode, step=step + 1, relative_l2=rel_l2, cosine=cosine))

    del opt_dist, opt_muon, p_dist, p_muon, masters
    gc.collect()
    torch.cuda.empty_cache()
    return records


def _benchmark_variant(
    kind: str,
    spec: ModelSpec,
    n_layers: int,
    cfg: ParallelismConfig,
    meshes: dict[str, Any],
    param_dtype: torch.dtype,
    upstream: Any | None,
    *,
    bucket_mode: str,
    warmup: int,
    reps: int,
    trials: int,
    do_profile: bool,
) -> dict[str, Any]:
    rank = dist.get_rank()
    names, params, masters, layouts = _make_workload_tensors(
        spec, n_layers, cfg, meshes, param_dtype, upstream, seed=2200 + rank
    )
    opt = _build_optimizer(kind, params, names, layouts, meshes, upstream, bucket_mode)

    for _ in range(warmup):
        torch._foreach_copy_([cast(DTensor, p.grad).to_local() for p in params], masters)
        opt.step()
    torch.cuda.synchronize()
    dist.barrier()

    trial_samples: list[list[float]] = []
    peak_extra = 0
    for _ in range(trials):
        local_samples: list[float] = []
        for _ in range(reps):
            torch._foreach_copy_([cast(DTensor, p.grad).to_local() for p in params], masters)
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            opt.step()
            torch.cuda.synchronize()
            local_samples.append((time.perf_counter() - start) * 1000)
            peak_extra = max(peak_extra, torch.cuda.max_memory_allocated() - allocated)
        values = torch.tensor(local_samples, device="cuda", dtype=torch.float64)
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        trial_samples.append(values.tolist())

    extra_t = torch.tensor(peak_extra, device="cuda", dtype=torch.int64)
    dist.all_reduce(extra_t, op=dist.ReduceOp.MAX)
    trial_medians = [statistics.median(s) for s in trial_samples]
    median_ms = statistics.median(trial_medians)

    profile_summary: list[dict[str, Any]] | None = None
    if do_profile:
        torch._foreach_copy_([cast(DTensor, p.grad).to_local() for p in params], masters)
        torch.cuda.synchronize()
        dist.barrier()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile:
            opt.step()
            torch.cuda.synchronize()
        profile_summary = [
            dict(name=e.key, count=e.count)
            for e in profile.key_averages()
            if any(
                part in e.key.lower()
                for part in ("nccl", "c10d", "aten::mm", "aten::bmm", "addmm", "baddbmm", "gram")
            )
        ]

    del opt, params, masters
    gc.collect()
    torch.cuda.empty_cache()

    per_layer_ms = median_ms / n_layers
    record: dict[str, Any] = dict(
        model=spec.name,
        parallelism=cfg.mode,
        variant=kind,
        tp=cfg.tp,
        ep=cfg.ep,
        dp_dense=cfg.dp_dense,
        edp=cfg.edp,
        full_model_layers=spec.n_layers,
        measured_layers=n_layers,
        is_full_model=(n_layers == spec.n_layers),
        full_model_params=spec.total_params,
        measured_params=n_layers * spec.params_per_layer,
        median_ms=median_ms,
        per_layer_ms=per_layer_ms,
        projected_full_model_ms=per_layer_ms * spec.n_layers,
        trial_medians_ms=trial_medians,
        samples_ms=trial_samples,
        peak_step_extra_mib=extra_t.item() / 2**20,
    )
    if profile_summary is not None:
        record["profile_rank0"] = profile_summary
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torchtitan", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", default=["1b", "10b", "1t"], choices=list(MODEL_SPECS)
    )
    parser.add_argument(
        "--parallelisms", nargs="+", default=list(PARALLELISMS), choices=list(PARALLELISMS)
    )
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument(
        "--param-dtype", default="float32", choices=["float32", "bfloat16"]
    )
    parser.add_argument("--bucket-mode", default="layer", choices=["layer", "all"])
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument("--ep", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--max-hbm-fraction", type=float, default=0.55)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--muonium-commit", default=None)
    parser.add_argument("--torchtitan-commit", default=None)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    torch._dynamo.config.recompile_limit = 256  # ty: ignore[invalid-assignment]
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    upstream = load_distmuon(args.torchtitan) if args.torchtitan is not None else None
    param_dtype = torch.float32 if args.param_dtype == "float32" else torch.bfloat16
    hbm_bytes = torch.cuda.get_device_properties(local_rank).total_memory

    muonium_commit = args.muonium_commit
    if muonium_commit is None:
        try:
            muonium_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip()
        except (subprocess.SubprocessError, FileNotFoundError):
            muonium_commit = "unknown"

    torchtitan_commit = args.torchtitan_commit
    if torchtitan_commit is None and args.torchtitan is not None:
        try:
            torchtitan_commit = subprocess.check_output(
                ["git", "-C", str(args.torchtitan), "rev-parse", "HEAD"], text=True
            ).strip()
        except (subprocess.SubprocessError, FileNotFoundError):
            torchtitan_commit = "unknown"

    active_variants = [
        v for v in args.variants if not (v.startswith("distmuon") and upstream is None)
    ]

    output: dict[str, Any] = dict(
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(local_rank),
        hbm_gib=hbm_bytes / 2**30,
        world_size=world_size,
        muonium_commit=muonium_commit,
        torchtitan_commit=torchtitan_commit,
        settings=dict(
            param_dtype=args.param_dtype,
            bucket_mode=args.bucket_mode,
            warmup=args.warmup,
            reps=args.reps,
            trials=args.trials,
            max_hbm_fraction=args.max_hbm_fraction,
        ),
        validation=[],
        results=[],
    )

    validated_modes: set[str] = set()
    for model_name in args.models:
        spec = MODEL_SPECS[model_name]
        n_layers = choose_measured_layers(
            spec,
            world_size,
            param_dtype,
            requested_layers=args.layers,
            hbm_bytes=hbm_bytes,
            max_hbm_fraction=args.max_hbm_fraction,
        )
        for mode in args.parallelisms:
            if spec.n_experts == 0 and "ep" in mode:
                continue
            cfg = resolve_parallelism(
                mode,
                world_size,
                spec.n_experts,
                tp_override=args.tp,
                ep_override=args.ep,
            )
            meshes = _build_meshes(cfg)
            if (
                not args.skip_validation
                and upstream is not None
                and mode not in validated_modes
            ):
                output["validation"].extend(
                    _validate_topology(cfg, meshes, upstream, param_dtype)
                )
                validated_modes.add(mode)

            for kind in active_variants:
                if rank == 0:
                    print(
                        f"Running model={spec.name} ({n_layers}/{spec.n_layers} layers) "
                        f"parallelism={mode} (tp={cfg.tp}, ep={cfg.ep}) variant={kind}",
                        flush=True,
                    )
                rec = _benchmark_variant(
                    kind,
                    spec,
                    n_layers,
                    cfg,
                    meshes,
                    param_dtype,
                    upstream,
                    bucket_mode=args.bucket_mode,
                    warmup=args.warmup,
                    reps=args.reps,
                    trials=args.trials,
                    do_profile=args.profile,
                )
                output["results"].append(rec)
                if rank == 0:
                    print(
                        f"  -> median={rec['median_ms']:.3f} ms "
                        f"(projected_full={rec['projected_full_model_ms']:.2f} ms, "
                        f"extra={rec['peak_step_extra_mib']:.1f} MiB)",
                        flush=True,
                    )
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(output, indent=2) + "\n")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
