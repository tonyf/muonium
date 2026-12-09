"""Two-rank controlled Muon step experiment. Run via torchrun or modal_comm.py.

Packed same-shape buckets isolate scheduling. The serial and lookahead paths
share memory layout, BF16 wire dtype, local kernels and parameter update math.
"""

import argparse
import io
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from muonium import Muon
from muonium.orthogonalize.newton_schulz import ns_loop, ns_loop_triton
from muonium.optim.algorithms.base import split_lr_scales


def exchange(x):
    out = torch.empty_like(x)
    work = dist.all_to_all_single(out, x, async_op=True)
    return out, work


def step(weights, grads, moments, mode, lr, polar):
    def start(i):
        moment = moments[i].lerp_(grads[i], 0.05)
        x = torch.lerp(grads[i], moment, 0.95).bfloat16()
        return exchange(x)

    if mode.startswith("split"):
        rank = dist.get_rank()
        for w, g, m in zip(weights, grads, moments, strict=True):
            x = torch.lerp(g, m.lerp_(g, 0.05), 0.95).bfloat16()
            h = x.size(1)
            sizes = (h, h // 2, h // 2)
            scales = split_lr_scales((2 * h, x.size(2)), sizes)
            if mode == "split_gather":
                parts = [torch.empty_like(x) for _ in range(2)]
                dist.all_gather(parts, x)
                x = torch.cat(parts, dim=1)
            else:
                owned = slice(0, 1) if rank == 0 else slice(1, 3)
                sizes, scales = sizes[owned], scales[owned]
            u = torch.cat(
                [
                    polar(b.contiguous()) * s
                    for b, s in zip(x.split(sizes, dim=1), scales, strict=True)
                ],
                dim=1,
            )
            if mode == "split_gather":
                u = u.narrow(1, rank * h, h)
            w.add_(u.float() * (lr * max(1, 2 * h / x.size(2)) ** 0.5), alpha=-1)
        return

    pending = start(0)
    for i, w in enumerate(weights):
        shards, ready = pending
        # Queue the next input exchange before waiting for this bucket.
        if mode == "lookahead" and i + 1 < len(weights):
            pending = start(i + 1)
        ready.wait()
        count, h, cols = w.shape
        whole = (
            shards.reshape(2, count // 2, h, cols)
            .transpose(0, 1)
            .reshape(count // 2, 2 * h, cols)
        )
        u = polar(whole)
        packed = u.reshape(count // 2, 2, h, cols).transpose(0, 1).contiguous()
        update, returned = exchange(packed)
        returned.wait()
        w.add_(update.reshape_as(w).float() * (lr * max(1, 2 * h / cols) ** 0.5), alpha=-1)
        if mode == "serial" and i + 1 < len(weights):
            pending = start(i + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--public", action="store_true", help="Include compiled Muon.step in each GPU trial"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = "cpu" if args.smoke else f"cuda:{rank}"
    if not args.smoke:
        torch.cuda.set_device(rank)
    dist.init_process_group("gloo" if args.smoke else "nccl")
    assert dist.get_world_size() == 2
    mesh = init_device_mesh("cuda", (2,)) if args.public else None
    torch._dynamo.config.recompile_limit = 128
    polar = ns_loop if args.smoke else ns_loop_triton
    sync = (lambda: None) if args.smoke else torch.cuda.synchronize
    width, count = (16, 2) if args.smoke else (2048, 12)
    torch.manual_seed(1200 + rank)
    result = {
        "torch": torch.__version__,
        "device": device if args.smoke else torch.cuda.get_device_name(),
        "cases": {},
    }
    args.output.mkdir(exist_ok=True, parents=True)
    for case, modes in [
        ("dense", ("serial", "lookahead")),
        ("split", ("split_gather", "split_local")),
    ]:
        shapes = (
            [(width, 3 * width), (width, width), (width, 4 * width), (4 * width, width)]
            if case == "dense"
            else [(2 * width, width)]
        )
        initial = [torch.randn(count, r // 2, c, device=device) for r, c in shapes]
        states = {
            mode: ([w.clone() for w in initial], [torch.zeros_like(w) for w in initial])
            for mode in modes
        }
        production = "public_" + case
        if args.public:

            def wrap(t):
                return DTensor.from_local(t, mesh, [Shard(0)], run_check=False)

            groups = [
                {"params": [torch.nn.Parameter(wrap(t.clone())) for t in bucket]}
                for bucket in initial
            ]
            if case == "split":
                groups[0]["split_sizes"] = (width, width // 2, width // 2)
            opt = Muon(
                groups,
                lr=0.01,
                wd=0.0,
                foreach=True,
                nesterov=True,
                momentum=0.95,
                orthogonalization_strategy="newton_schulz",
                ns_steps=5,
            )
            modes = (*modes, production)
        records = {mode: [] for mode in modes}
        peaks = {mode: 0 for mode in modes}
        for trial in range(3 if args.smoke else 7):
            if trial == 1:
                # Resume the candidate from the serial implementation's state before the LR change.
                checkpoint = io.BytesIO()
                torch.save(tuple([t.cpu() for t in ts] for ts in states[modes[0]]), checkpoint)
                checkpoint.seek(0)
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                for destination, tensors in zip(states[modes[1]], saved, strict=True):
                    for t, restored in zip(destination, tensors, strict=True):
                        t.copy_(restored)
                del saved, checkpoint, restored
            times = {mode: [] for mode in modes}
            for rep in range(2 if args.smoke else 8):
                grads = [torch.randn_like(w) for w in initial]
                lr = 0.01 if trial == 0 else 0.005
                if args.public:
                    for group, bucket in zip(opt.param_groups, grads, strict=True):
                        group["lr"].fill_(lr)
                        for param, grad in zip(group["params"], bucket, strict=True):
                            param.grad = wrap(grad)
                check_public = args.public and trial <= 1 and rep < 2
                if check_public:
                    before_ref = [w.clone() for w in states[modes[0]][0]]
                    before_public = [
                        torch.stack([p.to_local().detach() for p in group["params"]])
                        for group in opt.param_groups
                    ]
                offset = (trial + rep) % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    if mode != production:
                        w, m = states[mode]
                    sync()
                    dist.barrier()
                    sync()
                    if not args.smoke:
                        allocated = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                    t = time.perf_counter()
                    if mode == production:
                        opt.step()
                    else:
                        step(w, grads, m, mode, lr, polar)
                    sync()
                    elapsed = torch.tensor((time.perf_counter() - t) * 1000, device=device)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    times[mode].append(elapsed.item())
                    if not args.smoke and trial:
                        peaks[mode] = max(
                            peaks[mode], torch.cuda.max_memory_allocated() - allocated
                        )
                if (trial <= 1 and rep < 2) or (
                    trial == (2 if args.smoke else 6) and rep == (1 if args.smoke else 7)
                ):
                    for a, b in zip(
                        sum(states[modes[0]], []), sum(states[modes[1]], []), strict=True
                    ):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                if check_public:
                    sums = torch.zeros(3, device=device, dtype=torch.float64)
                    for i, group in enumerate(opt.param_groups):
                        delta = (
                            torch.stack([p.to_local().detach() for p in group["params"]])
                            - before_public[i]
                        )
                        reference = states[modes[0]][0][i] - before_ref[i]
                        sums[0] += (delta - reference).square().sum()
                        sums[1] += delta.square().sum()
                        actual_m = torch.stack(
                            [
                                opt.state[p]["momentum_buffer"].to_local()
                                for p in group["params"]
                            ]
                        )
                        sums[2] += (actual_m - states[modes[0]][1][i]).square().sum()
                    dist.all_reduce(sums)
                    error = (sums[0] / sums[1]).sqrt().item()
                    result.setdefault("public_parity", {}).setdefault(case, []).append(
                        {"delta_rel_l2": error, "moment_error_l2": sums[2].sqrt().item()}
                    )
                    del before_ref, before_public, actual_m, delta, reference
            if trial:
                for mode in modes:
                    records[mode].append(times[mode])
        for mode in modes:
            if not args.smoke:
                if mode != production:
                    w, m = states[mode]
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as prof:
                    if mode == production:
                        opt.step()
                    else:
                        step(w, grads, m, mode, lr, polar)
                    sync()
                prof.export_chrome_trace(str(args.output / f"{mode}-rank{rank}.json.gz"))
            peak = torch.tensor(peaks[mode], device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            result["cases"][mode] = {
                "samples_ms": records[mode],
                "median_ms": statistics.median(map(statistics.median, records[mode])),
                "peak_extra_bytes": peak.item(),
            }
        del states, initial, grads, w, m, a, b
    if rank == 0:
        (args.output / "results.json").write_text(json.dumps(result, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
