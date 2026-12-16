"""Time warmed full optimizer steps. Change PYTHONPATH to compare source trees."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch

import muonium
from benchmark.bench_optim import _FULL, _QUICK, _shapes
from muonium.optim import Muon


def compare_sources(args):
    # Each optimizer keeps its own warmed compiler, allocator, RNG and state.
    # Only the selected worker executes GPU work during a trial.
    candidate = Path(muonium.__file__).parents[1]
    with ExitStack() as stack:
        workers = []
        for label, path in (
            ("base", args.baseline_src or candidate),
            ("candidate", candidate),
        ):
            if not (path / "muonium" / "__init__.py").is_file():
                raise ValueError(f"Missing optimizer source under {path}")
            output = args.output.with_suffix(f".{label}.json")
            env = dict(
                os.environ, PYTHONPATH=os.pathsep.join([str(path.resolve()), os.getcwd()])
            )
            if args.baseline_backend and label == "base":
                env["MUONIUM_GRAM_BACKEND"] = args.baseline_backend
            cmd = [
                sys.executable,
                "-m",
                "benchmark.bench_kernel_steps",
                "--case",
                args.case,
                "--strategy",
                args.strategy,
                "--algorithm",
                args.algorithm,
                "--trials",
                str(args.trials),
                "--steps",
                str(args.steps),
                "--output",
                str(output),
                "--controlled",
            ]
            if args.profile_kernels:
                cmd.append("--profile-kernels")
            worker = stack.enter_context(
                subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
                )
            )
            stack.callback(worker.kill)
            assert worker.stdout is not None
            if worker.stdout.readline().strip() != "ready":
                raise RuntimeError(f"{label} failed during warmup")
            workers.append((worker, output))
        for trial in range(args.trials):
            for worker, _ in workers if trial % 2 == 0 else reversed(workers):
                assert worker.stdin is not None and worker.stdout is not None
                worker.stdin.write("go\n")
                worker.stdin.flush()
                if worker.stdout.readline().strip() != "measured":
                    raise RuntimeError("benchmark worker failed during measurement")
        if args.profile_kernels:
            for worker, _ in workers:
                assert worker.stdin is not None and worker.stdout is not None
                worker.stdin.write("profile\n")
                worker.stdin.flush()
                if worker.stdout.readline().strip() != "profiled":
                    raise RuntimeError("benchmark worker failed during profiling")
        for worker, _ in workers:
            if worker.wait() != 0:
                raise RuntimeError("benchmark worker failed")
    results = [json.loads(out.read_text()) for _, out in workers]
    deltas = [torch.load(out.with_suffix(".pt")) for _, out in workers]
    relative_errors = [
        (x - y).norm().item() / x.norm().item() for x, y in zip(*deltas, strict=True)
    ]
    if len(relative_errors) != 3 or not all(map(math.isfinite, relative_errors)):
        raise RuntimeError(f"Invalid sampled deltas: {relative_errors}")
    args.output.write_text(
        json.dumps(
            {
                "case": args.case,
                "strategy": args.strategy,
                "algorithm": args.algorithm,
                "baseline": results[0],
                "candidate": results[1],
                "sampled_delta_relative_l2": relative_errors,
            },
            indent=2,
        )
    )
    print(args.output, [r["medians_ms"] for r in results], relative_errors, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("dense", "large", "experts"), required=True)
    parser.add_argument("--strategy", default="polar_express")
    parser.add_argument("--algorithm", default="muon")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument(
        "--baseline-src", type=Path, help="Interleave warmed trials against this source root"
    )
    parser.add_argument(
        "--baseline-backend",
        choices=("auto", "triton", "cute"),
        help="Override only the baseline worker's Gram backend. Defaults to comparing the same source.",
    )
    parser.add_argument(
        "--profile-kernels",
        action="store_true",
        help="Record device kernel counts on an extra untimed step",
    )
    parser.add_argument("--controlled", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if min(args.steps, args.trials) < 1:
        parser.error("steps and trials must be positive")
    if args.baseline_src or args.baseline_backend:
        return compare_sources(args)
    torch.manual_seed(123)
    shapes = {
        "dense": _shapes(_QUICK),
        "large": _shapes(_FULL),
        "experts": [(8, 2048, 1024)] * 8,
    }[args.case]
    params = [torch.randn(s, device="cuda") for s in shapes]
    opt = Muon(
        [{"params": params, "algorithm": args.algorithm}],
        lr=0.01,
        foreach=True,
        orthogonalization_strategy=args.strategy,
    )
    print(muonium.__file__, args, file=sys.stderr, flush=True)
    warmup_ms = []
    samples = []
    directions = []
    for i in range(5 + args.trials * args.steps):
        if args.controlled and i >= 5 and (i - 5) % args.steps == 0:
            print("ready" if i == 5 else "measured", flush=True)
            if input() != "go":
                raise RuntimeError("unexpected benchmark command")
        if i == 5:
            torch.cuda.reset_peak_memory_stats()
        for p in params:
            if p.grad is None:
                p.grad = torch.empty_like(p)
            p.grad.normal_()
        # Deterministic, evenly spaced coordinates from every parameter.
        if i < 3:
            before = [p.flatten()[:: max(1, p.numel() // 16384)].clone() for p in params]
        torch.cuda.synchronize()
        start = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        if i < 3:
            directions.append(
                torch.cat(
                    [
                        p.flatten()[:: max(1, p.numel() // 16384)] - old
                        for p, old in zip(params, before, strict=True)
                    ]
                ).cpu()
            )
        if i >= 5:
            samples.append(elapsed)
        else:
            warmup_ms.append(elapsed)
    medians = [
        statistics.median(samples[i : i + args.steps])
        for i in range(0, len(samples), args.steps)
    ]
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    kernels = {}
    duration_us = {}
    if args.profile_kernels:
        # Finish both workers' timed trials before profiling either worker.
        if args.controlled:
            print("measured", flush=True)
            if input() != "profile":
                raise RuntimeError("unexpected profiling command")
        with torch.profiler.profile() as prof:
            opt.step()
            torch.cuda.synchronize()
        for event in prof.events():
            if (
                event.device_type == torch.autograd.DeviceType.CUDA
                and not event.is_user_annotation
            ):
                kernels[event.name] = kernels.get(event.name, 0) + 1
                duration_us[event.name] = (
                    duration_us.get(event.name, 0.0) + event.device_time_total
                )
        if not kernels:
            raise RuntimeError("No GPU kernels captured. Check CUPTI availability.")
    torch.save(directions, args.output.with_suffix(".pt"))
    args.output.write_text(
        json.dumps(
            {
                "medians_ms": medians,
                "samples_ms": samples,
                "source": muonium.__file__,
                "peak_allocated_mib": peak_mib,
                "gram_backend": os.getenv("MUONIUM_GRAM_BACKEND", "auto"),
                "warmup_ms": warmup_ms,
                "kernel_counts": kernels,
                "kernel_total_us": duration_us,
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
            }
        )
    )
    print(
        ("profiled" if args.profile_kernels else "measured") if args.controlled else medians,
        flush=True,
    )


if __name__ == "__main__":
    main()
