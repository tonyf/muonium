"""Compare experimental fusions with the production compiled Muon step."""

import argparse
import json
from pathlib import Path
from statistics import median
import time
import torch
from benchmark.bench_optim import _FULL, _QUICK, _shapes
from benchmark.fusion import FusionTrial
from muonium.optim import Muon
from muonium.optim.algorithms.base import register_muon_algorithm

CASES = {
    "experts": [(8, 2048, 1024)] * 8,
    "dense": _shapes(_QUICK),
    "large": _shapes(_FULL),
    "smoke": [(2, 512, 256)] * 2,
}
FP16 = ("polar_express_fp16", "gram_restart_fp16")
MODES = ("baseline", "pack", "residual", "apply", "gemms", "all")


def compare(case, strategy, trials, steps, modes):
    register_muon_algorithm(FusionTrial)
    workers = {}
    results: dict[str, dict] = {}
    for mode in modes:
        torch.manual_seed(123)
        params = [torch.randn(shape, device="cuda") for shape in CASES[case]]
        for p in params:
            p.grad = torch.empty_like(p)
        group = {"params": params, "algorithm": "muon"}
        if mode == "native":
            group.update(fused_gemm=True)
        elif mode != "baseline" and mode not in FP16:
            group.update(algorithm=FusionTrial.name, fusion=mode)
        opt = Muon(
            [group],
            lr=0.01,
            foreach=True,
            orthogonalization_strategy=mode if mode in FP16 else strategy,
        )
        workers[mode] = (params, opt)
        results[mode] = dict(
            ms=[], scratch_mib=[], delta_l2=[], momentum_equal=[], warmup_ms=[]
        )

    def step(mode, seed, check=False):
        params, opt = workers[mode]
        torch.cuda.manual_seed(seed)
        for p in params:
            assert p.grad is not None
            p.grad.normal_()
        before = [p.clone() for p in params] if check else []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        start = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        scratch = (torch.cuda.max_memory_allocated() - initial) / 2**20
        if check:
            for old, p in zip(before, params, strict=True):
                old.sub_(p)
        return elapsed, scratch, before

    for i in range(5):
        for mode in modes:
            ms, _, delta = step(mode, 223 + i, i < 3)
            row = results[mode]
            row["warmup_ms"].append(ms)
            if i == 0:
                print(case, mode, "cold ms", round(ms, 2), flush=True)
            if i >= 3:
                continue
            if mode == "baseline":
                ref = delta
                base_params, base_opt = workers[mode]
                continue
            params, opt = workers[mode]
            num = sum((a - b).norm().square() for a, b in zip(delta, ref, strict=True))
            den = sum(a.norm().square() for a in ref)
            row["delta_l2"].append(float((num / den).sqrt()))
            equal = all(
                torch.equal(
                    opt.state[p]["momentum_buffer"], base_opt.state[q]["momentum_buffer"]
                )
                for p, q in zip(params, base_params, strict=True)
            )
            row["momentum_equal"].append(equal)
            print(case, mode, "error", row["delta_l2"][-1], equal, flush=True)
            del delta
    for trial in range(trials):
        # Rotate positions and reverse direction to balance ordering effects.
        offset = (trial // 2) % len(modes)
        order = modes[offset:] + modes[:offset]
        for mode in order if trial % 2 == 0 else reversed(order):
            measurements = [step(mode, 1000 + trial * steps + j) for j in range(steps)]
            results[mode]["ms"].append(median(x[0] for x in measurements))
            results[mode]["scratch_mib"].append(max(x[1] for x in measurements))
    for mode in modes:
        params, opt = workers[mode]
        with torch.profiler.profile() as prof:
            opt.step()
            torch.cuda.synchronize()
        events = {}
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA and not e.is_user_annotation:
                item = events.setdefault(e.name, [0, 0.0])
                item[0] += 1
                item[1] += e.device_time_total
        assert events
        row = results[mode]
        row["profile"] = events
        if mode == "native":
            if any(row["delta_l2"]) or not all(row["momentum_equal"]):
                raise RuntimeError(f"Optimizer parity failed: {row['delta_l2']}")

        print(
            case,
            mode,
            round(median(row["ms"]), 4),
            max(row["scratch_mib"]),
            sum(x[0] for x in events.values()),
            flush=True,
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument(
        "--strategy", default="polar_express", choices=["polar_express", "newton_schulz"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=(*MODES[1:], "direct", "cute", "native", *FP16),
        default=MODES[1:],
    )
    args = parser.parse_args()
    if min(args.steps, args.trials) < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("Use positive trial and step counts and unique variants")
    if args.strategy != "polar_express" and set(args.variants).intersection(FP16):
        parser.error("FP16 variants require the polar_express baseline")
    if "cute" in args.variants:
        import muonium.kernels.gemm_update_cute  # noqa: F401
    modes = ("baseline", *args.variants)
    torch.set_num_threads(1)
    data = dict(
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        strategy=args.strategy,
        case=args.case,
        steps=args.steps,
        trials=args.trials,
    )
    data["results"] = compare(args.case, args.strategy, args.trials, args.steps, modes)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
