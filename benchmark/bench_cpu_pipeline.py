"""Two in-flight CPU offload batches. Run on one idle GPU with --output results.json."""

import argparse
import copy
import json
from pathlib import Path
import statistics
import tempfile
import time
from typing import Any

import torch

from muonium import Muon


class PipelineMuon(Muon):
    """Benchmark-only driver for disjoint contiguous FP32 weights of a single shape."""

    def __init__(self, *args, staged=False, slots=2, prefetch=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.staged = staged
        self.streams = [torch.cuda.Stream() for _ in range(slots)]
        self.staging = {}
        self.compute = None
        self.prefetch = prefetch
        if prefetch:
            self.upload = torch.cuda.Stream()
            self.download = torch.cuda.Stream()

    def _get_muon_impl(self, algorithm):
        if self.compute is None:

            def update(params, grads, momentum, ratios, options):
                def upload(tensors):
                    return [t.to("cuda", non_blocking=True) for t in tensors]

                p = upload(params)
                m = upload(momentum)
                algorithm.foreach_update(
                    p, upload(grads), {"momentum_buffer": m}, upload(ratios), **options
                )
                return p, m

            self.compute = torch.compile(update, dynamic=True)

        compute = self.compute
        assert compute is not None

        def dispatch(params, grads, state, ratios, *, foreach, **options):
            batch_size = self.batch_size
            assert isinstance(batch_size, int) and batch_size > 0
            ready = torch.cuda.current_stream().record_event()
            pending = {}

            def finish(slot):
                if slot in pending:
                    self.streams[slot].synchronize()
                    outputs = pending.pop(slot)
                    for dest, staging in outputs:
                        torch._foreach_copy_(dest, staging)

            try:
                for index, start in enumerate(range(0, len(params), batch_size)):
                    slot = index % len(self.streams)
                    finish(slot)
                    stream = self.streams[slot]
                    indices = slice(start, start + batch_size)
                    p, g, m = params[indices], grads[indices], state["momentum_buffer"][indices]
                    with torch.cuda.stream(stream):
                        stream.wait_event(ready)
                        inputs = [p, g, m]
                        if self.staged:
                            if slot not in self.staging:
                                self.staging[slot] = [
                                    [torch.empty_like(t, pin_memory=True) for t in row]
                                    for row in inputs
                                ]
                                self.staging[slot][0] = [
                                    torch.nn.Parameter(t) for t in self.staging[slot][0]
                                ]
                            inputs = [row[: len(p)] for row in self.staging[slot]]
                            for dst, src in zip(inputs, (p, g, m), strict=True):
                                torch._foreach_copy_(dst, src)
                        pending[slot] = []
                        updated = compute(
                            inputs[0], inputs[1], inputs[2], ratios[indices], options
                        )
                        for dst, src in zip((inputs[0], inputs[2]), updated, strict=True):
                            for host, gpu in zip(dst, src, strict=True):
                                host.copy_(gpu, non_blocking=True)
                        if self.staged:
                            pending[slot] = [(p, inputs[0]), (m, inputs[2])]
            finally:
                for slot in list(pending):
                    finish(slot)

        if self.prefetch:

            def prefetch_batches(params, grads, state, ratios, *, foreach, **options):
                size = self.batch_size
                assert isinstance(size, int) and size > 0
                work = torch.cuda.current_stream()
                self.upload.wait_stream(work)
                pending = {}

                def finish(slot):
                    if slot in pending:
                        event, _, copies = pending.pop(slot)
                        event.synchronize()
                        for dest, staging in copies:
                            torch._foreach_copy_(dest, staging)

                def queue_upload(slot, start):
                    sl = slice(start, start + size)
                    original = [params[sl], grads[sl], state["momentum_buffer"][sl]]
                    host = original
                    if self.staged:
                        if slot not in self.staging:
                            self.staging[slot] = [
                                [torch.empty_like(t, pin_memory=True) for t in row]
                                for row in original
                            ]
                        host = [row[: len(original[0])] for row in self.staging[slot]]
                        for dst, src in zip(host, original, strict=True):
                            torch._foreach_copy_(dst, src)
                    with torch.cuda.stream(self.upload):
                        device = [
                            [t.to("cuda", non_blocking=True) for t in row]
                            for row in [*host, ratios[sl]]
                        ]
                        uploaded = self.upload.record_event()
                    return original, host, device, uploaded

                waiting = {}
                starts = range(0, len(params), size)
                try:
                    # Submit both uploads before the first batch's GEMMs. Each
                    # compute wait only covers its own batch's upload event.
                    for index, start in enumerate(starts[:2]):
                        waiting[index] = queue_upload(index, start)
                    for index, start in enumerate(starts):
                        slot = index % 2
                        original, host, device, uploaded = waiting.pop(slot)
                        work.wait_event(uploaded)
                        updated = compute(device[0], device[1], device[2], device[3], options)
                        computed = work.record_event()
                        with torch.cuda.stream(self.download):
                            self.download.wait_event(computed)
                            for dst, src in zip((host[0], host[2]), updated, strict=True):
                                for cpu, gpu in zip(dst, src, strict=True):
                                    cpu.copy_(gpu, non_blocking=True)
                            done = self.download.record_event()
                        copies = (
                            [(original[0], host[0]), (original[2], host[2])]
                            if self.staged
                            else []
                        )
                        pending[slot] = done, (device, updated), copies
                        if index >= 1 and index + 1 < len(starts):
                            refill = (index + 1) % 2
                            finish(refill)
                            waiting[refill] = queue_upload(refill, starts[index + 1])
                finally:
                    # Keep cross-stream allocations live through every output copy.
                    for slot in list(pending):
                        finish(slot)
                    self.upload.synchronize()
                    work.synchronize()
                    self.download.synchronize()

            return prefetch_batches

        return dispatch


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def trace_step(opt):
    begin = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        opt.step()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    kernels = union((e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") == "kernel")
    dma = [
        e
        for e in events
        if e.get("cat") == "gpu_memcpy" and ("HtoD" in e["name"] or "DtoH" in e["name"])
    ]
    transfers = union((e["ts"], e["ts"] + e["dur"]) for e in dma)
    return dict(
        host_device_bytes=sum(e["args"]["bytes"] for e in dma),
        copy_kernel_overlap_ms=sum(
            max(0, min(b, d) - max(a, c)) for a, b in transfers for c, d in kernels
        )
        / 1000,
        kernel_ms=sum(b - a for a, b in kernels) / 1000,
        peak_extra_cuda_bytes=torch.cuda.max_memory_allocated() - begin,
        pinned_staging_bytes=sum(
            t.nbytes
            for slot in getattr(opt, "staging", {}).values()
            for row in slot
            for t in row
        ),
    )


def compare(width, count, pinned, batch_size):
    starts = [torch.randn(width, width) for _ in range(count)]
    modes = (
        "baseline",
        "serial-slot",
        "two-slot",
        "serial-slot-staged",
        "two-slot-staged",
        "prefetch-staged",
    )

    def build(mode):
        p = [torch.nn.Parameter(x.pin_memory() if pinned else x.clone()) for x in starts]
        kwargs: dict[str, Any] = dict(
            foreach=True,
            batch_size=batch_size,
            wd=0.1,
            lr=0.013,
            orthogonalization_strategy="newton_schulz",
        )
        opt = (
            Muon(p, **kwargs)
            if mode == "baseline"
            else PipelineMuon(
                p,
                slots=1 if mode.startswith("serial") else 2,
                staged=mode.endswith("staged"),
                prefetch=mode.startswith("prefetch"),
                **kwargs,
            )
        )
        return p, opt

    bundles = {m: build(m) for m in modes}
    samples = {m: [] for m in modes}
    errors = {m: {"parameter": 0.0, "state": 0.0} for m in modes}
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for step in range(19):
            if step == 2:
                ref, base = bundles["baseline"]
                checkpoint = copy.deepcopy(base.state_dict())
                for m in modes:
                    p, opt = build(m)
                    for a, b in zip(p, ref, strict=True):
                        a.detach().copy_(b.detach())
                    opt.load_state_dict(copy.deepcopy(checkpoint))
                    opt.param_groups[0]["lr"].fill_(0.006)
                    bundles[m] = p, opt
            grads = [torch.randn_like(x) for x in starts]
            if pinned:
                grads = [g.pin_memory() for g in grads]
            for j in range(len(modes)):
                m = modes[(step + j) % len(modes)]
                p, opt = bundles[m]
                for a, g in zip(p, grads, strict=True):
                    a.grad = g
                start = time.perf_counter()
                opt.step()
                elapsed = (time.perf_counter() - start) * 1000
                if step >= 4:
                    samples[m].append(elapsed)
            ref, base = bundles["baseline"]
            for m in modes[1:]:
                p, opt = bundles[m]
                for a, b in zip(p, ref, strict=True):
                    errors[m]["parameter"] = max(
                        errors[m]["parameter"], (a.detach() - b.detach()).abs().max().item()
                    )
                    assert opt.state[a].keys() == base.state[b].keys()
                    for key, value in opt.state[a].items():
                        errors[m]["state"] = max(
                            errors[m]["state"], (value - base.state[b][key]).abs().max().item()
                        )
        profiles = {m: trace_step(opt) for m, (_, opt) in bundles.items()}
    return dict(
        width=width,
        count=count,
        pinned=pinned,
        batch_size=batch_size,
        steps_checked=19,
        modes={
            m: dict(
                max_abs_error=errors[m],
                median_ms=statistics.median(samples[m]),
                samples_ms=samples[m],
                **profiles[m],
            )
            for m in modes
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(123)
    torch._dynamo.config.recompile_limit = 128  # ty: ignore[invalid-assignment]
    out: dict[str, Any] = dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cases=[]
    )
    for w, n, p, b in [
        (1024, 8, False, 4),
        (1024, 8, True, 4),
        (1024, 9, True, 2),
        (256, 8, False, 4),
    ]:
        case = compare(w, n, p, b)
        out["cases"].append(case)
        print(
            w,
            n,
            p,
            b,
            {k: round(v["median_ms"], 2) for k, v in case["modes"].items()},
            flush=True,
        )
        args.output.write_text(json.dumps(out, indent=2) + "\n")
