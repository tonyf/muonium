"""Matched optimizer-step benchmark against TorchTitan PR #4250 and Microsoft Dion3.

Run with torchrun. See DISTMUON.md and DION3.md for checkouts and methodology.
Only the standalone upstream flex_shard package is imported, unchanged, avoiding
TorchTitan's unrelated model/training dependencies. No training is performed.
"""

import argparse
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
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from muonium import Muon
from muonium.orthogonalize import OrthogonalizationStrategy


# Keep the selected fraction, row axis and global spectral LR identical to
# Microsoft's settings. Its "local" scope still exchanges selected rows.
SELECTION_VARIANTS: dict[str, dict] = {}
for _algorithm in ("muon", "normuon"):
    for _scope in ("local", "global"):
        for _strategy in ("polar_express", "gram_restart_fp16"):
            _name = f"muonium_{_algorithm}_25"
            if _scope == "global":
                _name += "_global"
            if _strategy == "gram_restart_fp16":
                _name += "_restart"
            SELECTION_VARIANTS[_name] = dict(
                algorithm=_algorithm,
                select_fraction=0.25,
                select_method="topk",
                select_dim="row",
                select_align=64,
                select_scope=_scope,
                adjust_lr_fn="spectral_unclamped",
                orthogonalization_strategy=_strategy,
            )
for _method in ("cyclic", "random"):
    SELECTION_VARIANTS[f"muonium_normuon_25_{_method}"] = dict(
        SELECTION_VARIANTS["muonium_normuon_25"], select_method=_method
    )
UPSTREAM_DION3 = ("dion3", "dion3_triton_post")


def load_distmuon(checkout):
    path = checkout / "torchtitan/distributed/flex_shard/__init__.py"
    spec = importlib.util.spec_from_file_location("benchmark_flex_shard", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return package


def workload(case):
    if case == "experts":
        return [(f"layers.{i}.experts", (16, 2048, 1024)) for i in range(8)]
    layers, width = (4, 512) if case == "small" else (12, 2048)
    return [
        (f"layers.{i}.{name}", shape)
        for i in range(layers)
        for name, shape in [
            ("qkv", (width, 3 * width)),
            ("out", (width, width)),
            ("up", (width, 4 * width)),
            ("down", (4 * width, width)),
        ]
    ]


def build(
    kind,
    params,
    names,
    upstream,
    bucket_mode="layer",
    muonium_groups="shape",
    max_workspace_bytes=None,
):
    if kind in UPSTREAM_DION3:
        from dion import Dion3  # ty: ignore[unresolved-import]  # optional upstream checkout

        return Dion3(
            params,
            distributed_mesh=params[0].device_mesh,
            lr=0.01,
            weight_decay=0.0,
            fraction=0.25,
            use_triton=True,
            triton_post_ortho=kind == "dion3_triton_post",
        )
    if kind.startswith("distmuon"):
        dist_muon_ctor = getattr(upstream, "DistMuon", None) or upstream.build_dist_muon
        opt = dist_muon_ctor(
            [{"params": params, "param_names": names}],
            compute_sharding_by_fqn={
                name: upstream.ComputeLayout(
                    shardings_by_mesh_axis={
                        "dp_shard": Shard(0) if p.ndim == 3 else upstream.Owned()
                    },
                    compute_dtype=torch.bfloat16,
                )
                for name, p in zip(names, params, strict=True)
            },
            bucket_configs=[upstream.BucketConfig(patterns=("*",), name="all")]
            if bucket_mode == "all"
            else [
                upstream.BucketConfig(patterns=(f"layers.{i}.*",), name=f"layer{i}")
                for i in sorted({int(name.split(".")[1]) for name in names})
            ],
            lr=0.01,
            weight_decay=0.0,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
        )
        if kind == "distmuon_triton":
            opt._set_kernels("triton")
        return opt
    # Explicit homogeneous groups avoid a PyTorch 2.12.1 DTensor/Dynamo stride
    # SymInt assertion in Muonium's mixed-shape compiled group. This uses the
    # public optimizer API and leaves both implementations' source unchanged.
    by_shape = {}
    for p in params:
        by_shape.setdefault(tuple(p.shape), []).append(p)
    strategies: dict[str, OrthogonalizationStrategy] = {
        "muonium_ns": "newton_schulz",
        "muonium_pe": "polar_express",
        "muonium_fp16": "polar_express_fp16",
        "muonium_restart": "gram_restart_fp16",
    }
    if kind in SELECTION_VARIANTS:
        groups = [params] if muonium_groups == "mixed" else list(by_shape.values())
        return Muon(
            [dict(params=group, **SELECTION_VARIANTS[kind]) for group in groups],
            lr=0.01,
            wd=0.0,
            momentum=0.95,
            ns_steps=5,
            foreach=True,
            use_cautious_wd=False,
            max_workspace_bytes=max_workspace_bytes,
        )
    return Muon(
        params
        if muonium_groups == "mixed"
        else [{"params": group} for group in by_shape.values()],
        lr=0.01,
        wd=0.0,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        foreach=True,
        max_workspace_bytes=max_workspace_bytes,
        use_cautious_wd=False,
        orthogonalization_strategy=strategies[kind],
    )


def validate(mesh, upstream, ref_kinds, workspace_mib):
    """Check update directions, not mostly unchanged parameters, over 3 steps."""
    records = []
    for ref_kind in ref_kinds:
        for shape in [(64, 128), (128, 64), (4, 64, 128)]:
            torch.manual_seed(1701)
            initial = torch.randn(shape, device="cuda")
            params = [
                torch.nn.Parameter(distribute_tensor(initial.clone(), mesh, [Shard(0)]))
                for _ in range(2)
            ]
            optimizers = [
                build(
                    kind,
                    [p],
                    ["layers.0.weight"],
                    upstream,
                    max_workspace_bytes=workspace_mib * 2**20 if workspace_mib else None,
                )
                for kind, p in zip([ref_kind, "muonium_ns"], params, strict=True)
            ]
            for step in range(3):
                grad = distribute_tensor(torch.randn_like(initial), mesh, [Shard(0)])
                before = [cast(DTensor, p).to_local().detach().clone() for p in params]
                for opt, p in zip(optimizers, params, strict=True):
                    p.grad = grad.clone()
                    opt.step()
                updates = [
                    (b - cast(DTensor, p).to_local()).float() for b, p in zip(before, params)
                ]
                a, b = updates
                totals = torch.stack(
                    [(a - b).square().sum(), a.square().sum(), b.square().sum(), (a * b).sum()]
                )
                dist.all_reduce(totals)
                error2, norm_a, norm_b, dot = totals.tolist()
                relative_l2 = math.sqrt(error2 / norm_a)
                cosine = dot / math.sqrt(norm_a * norm_b)
                # Different BF16 normalization, momentum scaling and GEMM schedules
                # are not bitwise equivalent. Reject material direction disagreement.
                assert relative_l2 < 0.1 and cosine > 0.995, (
                    ref_kind,
                    shape,
                    step,
                    relative_l2,
                    cosine,
                )
                records.append(
                    dict(
                        variant=ref_kind,
                        workspace_mib=workspace_mib,
                        shape=shape,
                        step=step + 1,
                        relative_l2=relative_l2,
                        cosine=cosine,
                    )
                )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torchtitan", type=Path)
    parser.add_argument(
        "--workspace-mib",
        type=int,
        nargs="+",
        help="Interleave these per-rank workspace targets for each Muonium variant",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["small", "dense", "experts"],
        choices=["small", "dense", "experts"],
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["distmuon", "distmuon_triton", "muonium_ns", "muonium_pe"],
        choices=[
            "distmuon",
            "distmuon_triton",
            "muonium_ns",
            "muonium_pe",
            "muonium_fp16",
            "muonium_restart",
            *SELECTION_VARIANTS,
            *UPSTREAM_DION3,
        ],
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--bucket-mode", choices=["layer", "all"], default="layer")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--muonium-groups", choices=["shape", "mixed"], default="shape")
    parser.add_argument("--muonium-commit", default=None)
    parser.add_argument("--torchtitan-commit", default=None)
    args = parser.parse_args()
    if not args.skip_validation or any(v.startswith("distmuon") for v in args.variants):
        if args.torchtitan is None:
            parser.error("--torchtitan is required for DistMuon comparisons and validation")
    if set(UPSTREAM_DION3).intersection(args.variants) and "experts" in args.cases:
        parser.error("The upstream Microsoft Dion3 comparison requires 2D dense matrices")
    if args.workspace_mib and min(args.workspace_mib) <= 0:
        parser.error("--workspace-mib values must be positive")
    variants = {}
    for kind in args.variants:
        if args.workspace_mib and kind.startswith("muonium"):
            for mib in args.workspace_mib:
                variants[f"{kind}_{mib}MiB"] = (kind, mib * 2**20)
        else:
            variants[kind] = (kind, None)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    # Each validation shape and algorithm needs its own specialization. Avoid
    # benchmark order pushing later variants into Dynamo's eager fallback.
    torch._dynamo.config.recompile_limit = 64  # ty: ignore[invalid-assignment]
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("dp_shard",))
    upstream = load_distmuon(args.torchtitan) if args.torchtitan else None
    if args.muonium_commit is not None:
        muonium_commit = args.muonium_commit
    else:
        try:
            muonium_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip()
        except (subprocess.SubprocessError, FileNotFoundError):
            muonium_commit = "unknown"
    if args.torchtitan is None:
        torchtitan_commit = None
    elif args.torchtitan_commit is not None:
        torchtitan_commit = args.torchtitan_commit
    else:
        try:
            torchtitan_commit = subprocess.check_output(
                ["git", "-C", str(args.torchtitan), "rev-parse", "HEAD"], text=True
            ).strip()
        except (subprocess.SubprocessError, FileNotFoundError):
            torchtitan_commit = "unknown"
    nesterov = {
        k: k not in SELECTION_VARIANTS and k not in UPSTREAM_DION3 for k in args.variants
    }
    output: dict[str, Any] = dict(
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        world_size=dist.get_world_size(),
        muonium_commit=muonium_commit,
        torchtitan_commit=torchtitan_commit,
        settings=dict(
            warmup=args.warmup,
            reps=args.reps,
            trials=args.trials,
            dtype="float32",
            ns_steps=5,
            lr=0.01,
            weight_decay=0.0,
            momentum=0.95,
            nesterov=next(iter(nesterov.values()))
            if len(set(nesterov.values())) == 1
            else nesterov,
            bucket=args.bucket_mode,
            dynamo_recompile_limit=64,
            dion3_fraction=0.25 if any(k in UPSTREAM_DION3 for k in args.variants) else None,
            selection_variants={
                k: SELECTION_VARIANTS[k] for k in args.variants if k in SELECTION_VARIANTS
            },
            muonium_groups=args.muonium_groups,
            workspace_mib=args.workspace_mib,
        ),
        validation=[]
        if args.skip_validation
        else [
            record
            for mib in args.workspace_mib or [None]
            for record in validate(
                mesh,
                upstream,
                [k for k in args.variants if k.startswith("distmuon")] or ["distmuon"],
                mib,
            )
        ],
        results=[],
    )
    if rank == 0:
        print(
            "Validation skipped" if args.skip_validation else "Validation complete", flush=True
        )
    for case in args.cases:
        specs = workload(case)
        names = [name for name, _ in specs]
        # Create identical local shards for all implementations. Full parameters
        # are unnecessary for timing; seeded shards describe one valid DTensor.
        torch.manual_seed(2200 + rank)
        masters = [
            torch.randn((shape[0] // dist.get_world_size(), *shape[1:]), device="cuda")
            for _, shape in specs
        ]
        bundles = {}
        labels = list(variants)
        for kind in labels:
            params = [
                torch.nn.Parameter(
                    DTensor.from_local(g.clone(), mesh, [Shard(0)], run_check=False)
                )
                for g in masters
            ]
            for p, g in zip(params, masters):
                p.grad = DTensor.from_local(g.clone(), mesh, [Shard(0)], run_check=False)
            variant, budget = variants[kind]
            opt = build(
                variant, params, names, upstream, args.bucket_mode, args.muonium_groups, budget
            )
            bundles[kind] = (opt, params)
            if rank == 0:
                print(f"Warmup {case} / {kind}", flush=True)
            for _ in range(args.warmup):
                torch._foreach_copy_(
                    [cast(DTensor, p.grad).to_local() for p in params], masters
                )
                opt.step()
            torch.cuda.synchronize()
            dist.barrier()
        samples = {kind: [] for kind in labels}
        peak_extra = {kind: 0 for kind in labels}
        for trial in range(args.trials):
            order = labels[trial % len(labels) :] + labels[: trial % len(labels)]
            for kind in order:
                opt, params = bundles[kind]
                local_samples = []
                for _ in range(args.reps):
                    # Restore identical inputs outside timing without changing pointers.
                    torch._foreach_copy_(
                        [cast(DTensor, p.grad).to_local() for p in params], masters
                    )
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    allocated = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    opt.step()
                    torch.cuda.synchronize()
                    local_samples.append((time.perf_counter() - start) * 1000)
                    peak_extra[kind] = max(
                        peak_extra[kind], torch.cuda.max_memory_allocated() - allocated
                    )
                values = torch.tensor(local_samples, device="cuda", dtype=torch.float64)
                dist.all_reduce(values, op=dist.ReduceOp.MAX)
                samples[kind].append(values.tolist())
                if rank == 0:
                    print(
                        f"{case} {kind} trial {trial + 1}: {statistics.median(values.tolist()):.3f} ms",
                        flush=True,
                    )
        for kind in labels:
            extra = torch.tensor(peak_extra[kind], device="cuda", dtype=torch.int64)
            dist.all_reduce(extra, op=dist.ReduceOp.MAX)
            trial_medians = [statistics.median(s) for s in samples[kind]]
            record = dict(
                case=case,
                variant=kind,
                specs=specs,
                global_numel=sum(math.prod(shape) for _, shape in specs),
                median_ms=statistics.median(trial_medians),
                trial_medians_ms=trial_medians,
                samples_ms=samples[kind],
                peak_step_extra_mib=extra.item() / 2**20,
            )
            if args.profile:
                opt, params = bundles[kind]
                torch._foreach_copy_(
                    [cast(DTensor, p.grad).to_local() for p in params], masters
                )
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
                record["profile_rank0"] = [
                    dict(name=event.key, count=event.count, device_us=event.device_time_total)
                    for event in profile.key_averages()
                    if any(
                        part in event.key.lower()
                        for part in (
                            "nccl",
                            "c10d",
                            "copy_",
                            "aten::mm",
                            "aten::bmm",
                            "addmm",
                            "baddbmm",
                            "gram",
                            "muon_momentum",
                            "selection",
                            "dion2",
                            "dion3",
                            "topk",
                            "aten::stack",
                        )
                    )
                ]
            output["results"].append(record)
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(output, indent=2) + "\n")
        del bundles, opt, params, masters, g, p
        gc.collect()
        torch.cuda.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
