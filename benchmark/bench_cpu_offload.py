"""Compare compiled CPU offload against an earlier optim.py on the same CUDA device.

Extract a baseline with git show 099bae1:src/muonium/optim/optim.py > /tmp/oldoptim.py,
then run python benchmark/bench_cpu_offload.py --baseline /tmp/oldoptim.py.
"""

import argparse
import copy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import torch

from muonium import Muon


def profile_step(optimizer, stream):
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory) / "trace.json"
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profiler:
            optimizer.step()
            stream.synchronize()
        extra = torch.cuda.max_memory_allocated() - allocated
        profiler.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    copies = {}
    for event in events:
        if event.get("cat") == "gpu_memcpy":
            name = event["name"]
            copies[name] = copies.get(name, 0) + event["args"]["bytes"]
    return {
        "copy_bytes": copies,
        "stream_syncs_including_timer": sum(
            e["name"] == "cudaStreamSynchronize" for e in events
        ),
        "peak_extra_cuda_bytes": extra,
    }


def compare(reference, width, pinned, dtype, count=8, batch_size=4):
    initial = [torch.randn(width, width, dtype=dtype) for _ in range(count)]

    def build(cls):
        params = [torch.nn.Parameter(x.pin_memory() if pinned else x.clone()) for x in initial]
        optimizer = cls(
            params,
            foreach=True,
            batch_size=batch_size,
            lr=0.013,
            wd=0.1,
            orthogonalization_strategy="newton_schulz",
        )
        return params, optimizer

    bundles = [build(reference), build(Muon)]
    samples = [[], []]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for step in range(16):
            if step == 2:
                ref_params, ref_opt = bundles[0]
                checkpoint = copy.deepcopy(ref_opt.state_dict())
                for k, cls in enumerate((reference, Muon)):
                    params, optimizer = build(cls)
                    with torch.no_grad():
                        for p, r in zip(params, ref_params, strict=True):
                            p.copy_(r)
                    optimizer.load_state_dict(copy.deepcopy(checkpoint))
                    bundles[k] = params, optimizer
                for _, opt in bundles:
                    opt.param_groups[0]["lr"].fill_(0.006)

            grads = [torch.randn_like(x) for x in initial]
            if pinned:
                grads = [g.pin_memory() for g in grads]
            for k in (step % 2, 1 - step % 2):
                params, opt = bundles[k]
                for p, g in zip(params, grads, strict=True):
                    p.grad = g
                # Wall time includes CPU work and transfer completion at step return.
                stream.synchronize()
                start = time.perf_counter()
                opt.step()
                elapsed = (time.perf_counter() - start) * 1000
                if step >= 4:
                    samples[k].append(elapsed)
            a, baseline = bundles[0]
            b, candidate = bundles[1]
            p_rtol, p_atol = (1e-2, 1e-2)
            s_rtol, s_atol = (1e-2, 5e-3) if dtype is torch.bfloat16 else (1e-4, 1e-4)
            for p, q in zip(a, b, strict=True):
                torch.testing.assert_close(p, q, atol=p_atol, rtol=p_rtol)
                torch.testing.assert_close(
                    baseline.state[p], candidate.state[q], atol=s_atol, rtol=s_rtol
                )
        profiles = [profile_step(opt, stream) for _, opt in bundles]
    return {
        "shape": [width, width],
        "count": count,
        "batch_size": batch_size,
        "dtype": str(dtype),
        "pinned_params_and_grads": pinned,
        "exact_steps": 16,
        "variants": {
            name: {"median_ms": statistics.median(times), "samples_ms": times, **profile}
            for name, times, profile in zip(
                ("baseline", "candidate"), samples, profiles, strict=True
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = spec_from_file_location("muonium.optim.offload_reference", args.baseline)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    def _baseline_move(tensors, device_in, device_out):
        if device_in.type == device_out.type:
            return tensors
        return [t.to(device_out, non_blocking=True) if t is not None else None for t in tensors]

    module.move_tensors_to_device = _baseline_move
    torch.manual_seed(123)
    torch.set_num_threads(4)
    torch._dynamo.config.recompile_limit = 128  # ty: ignore[invalid-assignment]
    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cases": []}
    for width, pinned, dtype in [
        (1024, False, torch.float32),
        (1024, True, torch.float32),
        (256, False, torch.float32),
        (1024, False, torch.bfloat16),
        (1024, True, torch.bfloat16),
    ]:
        case = compare(module.Muon, width, pinned, dtype)
        result["cases"].append(case)
        print(
            width,
            dtype,
            pinned,
            [v["median_ms"] for v in case["variants"].values()],
            flush=True,
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
