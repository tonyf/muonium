"""Compare the compiled public split-weight step with and without shard-local dispatch."""

import argparse
import copy
import json
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from muonium import Muon
from muonium.optim.algorithms import base


def gather_only(*args):
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == 2
    mesh = init_device_mesh("cuda", (2,))
    torch.manual_seed(1200 + rank)
    initial = [torch.randn(2048, 2048, device=device) for _ in range(12)]

    def build():
        p = [
            torch.nn.Parameter(DTensor.from_local(t.clone(), mesh, [Shard(0)])) for t in initial
        ]
        opt = Muon(
            [{"params": p, "split_sizes": (2048, 1024, 1024)}],
            lr=0.01,
            wd=0,
            foreach=True,
            ns_steps=5,
            orthogonalization_strategy="newton_schulz",
        )
        return p, opt

    variants = {"gather": gather_only, "local": base._local_split_range}
    bundles = {k: build() for k in variants}
    times = {k: [] for k in variants}
    peaks = {k: 0 for k in variants}
    equality = []
    args.output.mkdir(parents=True, exist_ok=True)
    for trial in range(7):
        if trial == 1:
            # Resume the candidate from a real reference optimizer checkpoint.
            starts, ref = bundles["gather"]
            params, opt = build()
            with torch.no_grad():
                for p, r in zip(params, starts, strict=True):
                    p.copy_(r)
            opt.load_state_dict(copy.deepcopy(ref.state_dict()))
            bundles["local"] = (params, opt)
            for _, opt in bundles.values():
                opt.param_groups[0]["lr"].fill_(0.005)
            # Warm the newly constructed local optimizer outside the timed loop.
            warmup_grads = [
                DTensor.from_local(torch.randn_like(t), mesh, [Shard(0)]) for t in initial
            ]
            for k in variants:
                params, opt = bundles[k]
                for p, g in zip(params, warmup_grads, strict=True):
                    p.grad = g
                with patch.object(base, "_local_split_range", variants[k]):
                    opt.step()
                    torch.cuda.synchronize()
        samples = {k: [] for k in variants}
        for i in range(8):
            grads = [DTensor.from_local(torch.randn_like(t), mesh, [Shard(0)]) for t in initial]
            for k in list(variants)[:: 1 if (trial + i) % 2 == 0 else -1]:
                params, opt = bundles[k]
                for p, g in zip(params, grads, strict=True):
                    p.grad = g
                with patch.object(base, "_local_split_range", variants[k]):
                    dist.barrier()
                    torch.cuda.synchronize()
                    start_mem = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    opt.step()
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - start) * 1000
                    if trial:
                        peaks[k] = max(peaks[k], torch.cuda.max_memory_allocated() - start_mem)
                value = torch.tensor(elapsed, device=device)
                dist.all_reduce(value, op=dist.ReduceOp.MAX)
                samples[k].append(value.item())
            if (trial in (0, 1) and i < 2) or (trial == 6 and i == 7):
                p1, o1 = bundles["gather"]
                p2, o2 = bundles["local"]
                err = torch.zeros(2, device=device)
                for a, b in zip(p1, p2, strict=True):
                    err[0] = torch.maximum(
                        err[0], (a.to_local() - b.to_local()).detach().abs().max()
                    )
                    err[1] = torch.maximum(
                        err[1],
                        (
                            o1.state[a]["momentum_buffer"].to_local()
                            - o2.state[b]["momentum_buffer"].to_local()
                        )
                        .abs()
                        .max(),
                    )
                dist.all_reduce(err, op=dist.ReduceOp.MAX)
                equality.append(err.tolist())
        if trial:
            for k in variants:
                times[k].append(samples[k])
        if rank == 0:
            print(
                "trial",
                trial,
                {k: statistics.median(v) for k, v in samples.items()},
                equality[-1],
                flush=True,
            )
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "max_abs_parameter_momentum": equality,
        "variants": {},
    }
    for k in variants:
        with (
            patch.object(base, "_local_split_range", variants[k]),
            torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof,
        ):
            bundles[k][1].step()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(args.output / f"{k}-rank{rank}.json.gz"))
        gather_count = sum(
            event.count
            for event in prof.key_averages()
            if event.key == "_c10d_functional::all_gather_into_tensor"
        )
        v = torch.tensor(peaks[k], device=device)
        dist.all_reduce(v, op=dist.ReduceOp.MAX)
        result["variants"][k] = {
            "all_gathers_per_step": gather_count,
            "samples_ms": times[k],
            "median_ms": statistics.median(map(statistics.median, times[k])),
            "peak_extra_bytes": v.item(),
        }
    if rank == 0:
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    assert result["variants"]["gather"]["all_gathers_per_step"] == len(initial)
    assert result["variants"]["local"]["all_gathers_per_step"] == 0
    assert all(p_err < 1e-4 and m_err == 0.0 for p_err, m_err in equality), equality
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
