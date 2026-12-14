"""Compare compiled CPU foreach Muon with orthogonalization-only CUDA offload.

Run with `python -m benchmark.bench_orthogonalization_offload --output results.json`.
The default pins optimizer state and every transfer endpoint. Pass
`--no-fully-pinned` to include pageable caller inputs and pageable experimental transfers.
For the CPU fused-multiply-add comparison, set
`TORCHINDUCTOR_CPP_ENABLE_FLOATING_POINT_CONTRACT_FLAG=fast` before starting Python.
"""

import argparse
import copy
import json
from pathlib import Path
import platform
import statistics
import time
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import patch

import torch

if __package__:
    from .bench_cpu_offload import profile_step
else:
    from bench_cpu_offload import profile_step  # ty: ignore[unresolved-import]
from muonium import Muon
from muonium.optim.algorithms import muon as muon_algorithm
from muonium.orthogonalize.orthogonalize import _resolve_eps, _run_orthogonalize


@torch.compile(dynamic=True)
def gpu_orthogonalize(packed, steps):
    return _run_orthogonalize(
        packed.bfloat16(),
        strategy="newton_schulz",
        steps=steps,
        eps=_resolve_eps("newton_schulz", None),
        use_triton=True,
        schedule=None,
    )


@torch.library.custom_op("muonium_bench::orthogonalize_on_cuda", mutates_args=())
def round_trip(packed: torch.Tensor, steps: int, pin_transfers: bool) -> torch.Tensor:
    # Keep the transfer boundary observable and return a CPU-ready tensor.
    if pin_transfers:
        packed = packed.pin_memory()
    result = gpu_orthogonalize(packed.to("cuda", non_blocking=True), steps)
    assert result.dtype == torch.bfloat16
    if pin_transfers:
        output = torch.empty(result.shape, dtype=result.dtype, pin_memory=True)
        output.copy_(result, non_blocking=True)
        torch.cuda.current_stream(result.device).synchronize()
        return output
    return result.contiguous().cpu()


@round_trip.register_fake
def _(packed, steps, pin_transfers):
    return torch.empty_like(packed, dtype=torch.bfloat16, memory_format=torch.contiguous_format)


class OrthogonalizationOnly(Muon):
    """Experiment restricted to ordinary CPU FP32 matrices and Newton-Schulz."""

    def __init__(self, params, *, transfer_dtype, pin_transfers=False, **kwargs):
        super().__init__(params, **kwargs)
        self.transfer_dtype = transfer_dtype
        self.pin_transfers = pin_transfers

    def _get_muon_impl(self, algorithm):
        assert algorithm.name == "muon"
        if algorithm.name not in self._muon_impls:
            self._muon_impls[algorithm.name] = torch.compile(
                algorithm.foreach_update, dynamic=True
            )
        compute = cast(Callable[..., None], self._muon_impls[algorithm.name])

        def on_cuda(grads, *, ns_steps, strategy, split_sizes, ns_coefficients, **kwargs):
            assert (
                strategy == "newton_schulz" and ns_coefficients is None and split_sizes is None
            )
            packed = torch.stack(grads).to(self.transfer_dtype)
            return list(round_trip(packed, ns_steps, self.pin_transfers).unbind())

        def dispatch(params, grads, state, ratios, *, foreach, **options):
            batch_size = self.batch_size
            assert (
                foreach
                and isinstance(batch_size, int)
                and batch_size > 0
                and params[0].device.type == "cpu"
            )
            # Reuse Muon's actual momentum, cautious decay, and parameter update.
            # Only the orthogonalization call is replaced in this isolated benchmark.
            with patch.object(muon_algorithm, "orthogonalize_batch", on_cuda):
                for start in range(0, len(params), batch_size):
                    sl = slice(start, start + batch_size)
                    compute(
                        params[sl],
                        grads[sl],
                        {k: v[sl] for k, v in state.items()},
                        ratios[sl],
                        **options,
                    )

        return dispatch


def compare(width, count, batch_size, pinned, fully_pinned=False):
    initial = [torch.randn(width, width) for _ in range(count)]
    modes = ("current", "bf16_input", "fp32_input")

    def build(mode):
        params = [torch.nn.Parameter(x.pin_memory() if pinned else x.clone()) for x in initial]
        kwargs: dict[str, Any] = dict(
            foreach=True,
            batch_size=batch_size,
            lr=0.013,
            wd=0.1,
            orthogonalization_strategy="newton_schulz",
        )
        opt = (
            Muon(params, **kwargs)
            if mode == "current"
            else OrthogonalizationOnly(
                params,
                pin_transfers=fully_pinned,
                transfer_dtype=torch.bfloat16 if mode == "bf16_input" else torch.float32,
                **kwargs,
            )
        )
        return params, opt

    bundles = {m: build(m) for m in modes}
    samples = {m: [] for m in modes}
    errors = {m: {"parameter": 0.0, "momentum_buffer": 0.0} for m in modes}
    first_difference = {m: None for m in modes}
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for step in range(16):
            if step == 2:
                ref, base = bundles["current"]
                checkpoint = copy.deepcopy(base.state_dict())
                for m in modes:
                    p, opt = build(m)
                    for a, b in zip(p, ref, strict=True):
                        a.detach().copy_(b.detach())
                    opt.load_state_dict(copy.deepcopy(checkpoint))
                    opt.param_groups[0]["lr"].fill_(0.006)
                    bundles[m] = p, opt
            grads = [torch.randn_like(x) for x in initial]
            if pinned:
                grads = [g.pin_memory() for g in grads]
            for j in range(len(modes)):
                m = modes[(step + j) % len(modes)]
                p, opt = bundles[m]
                for a, g in zip(p, grads, strict=True):
                    a.grad = g
                stream.synchronize()
                start = time.perf_counter()
                opt.step()
                elapsed = (time.perf_counter() - start) * 1000
                if step >= 4:
                    samples[m].append(elapsed)
            ref, base = bundles["current"]
            for m in modes[1:]:
                p, opt = bundles[m]
                for a, b in zip(p, ref, strict=True):
                    for key, x, y in [
                        ("parameter", a.detach(), b.detach()),
                        (
                            "momentum_buffer",
                            opt.state[a]["momentum_buffer"],
                            base.state[b]["momentum_buffer"],
                        ),
                    ]:
                        err = (x - y).abs().max().item()
                        if not (0 <= err < float("inf")):
                            raise ValueError("nonfinite error")
                        errors[m][key] = max(errors[m][key], err)
                        if err and first_difference[m] is None:
                            first_difference[m] = dict(step=step + 1, key=key)
                    for key in ("step", "lr_ratio"):
                        torch.testing.assert_close(
                            opt.state[a][key], base.state[b][key], rtol=0, atol=0
                        )
        profiles = {m: profile_step(opt, stream) for m, (_, opt) in bundles.items()}
    if fully_pinned:
        for mode, stats in profiles.items():
            assert not any(
                "Pageable" in name and n for name, n in stats["copy_bytes"].items()
            ), (mode, stats)
            assert any("Pinned -> Device" in name for name in stats["copy_bytes"])
            assert any("Device -> Pinned" in name for name in stats["copy_bytes"])
    for m, size in [("bf16_input", 2), ("fp32_input", 4)]:
        copies = profiles[m]["copy_bytes"]
        for direction, bpe in [("HtoD", size), ("DtoH", 2)]:
            transferred = sum(v for k, v in copies.items() if direction in k)
            assert transferred == count * width * width * bpe, (m, direction, transferred)
    return dict(
        width=width,
        count=count,
        batch_size=batch_size,
        pinned=pinned,
        fully_pinned=fully_pinned,
        cpu_threads=torch.get_num_threads(),
        steps_checked=16,
        modes={
            m: dict(
                median_ms=statistics.median(samples[m]),
                samples_ms=samples[m],
                max_abs_error=errors[m],
                first_difference=first_difference[m],
                **profiles[m],
            )
            for m in modes
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--fully-pinned",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pin optimizer state and every host transfer endpoint.",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(123)
    torch._dynamo.config.recompile_limit = 128  # ty: ignore[invalid-assignment]
    results = []
    cases = (
        [(1024, 8, 4, True), (256, 9, 4, True)]
        if args.fully_pinned
        else [(1024, 8, 4, False), (1024, 8, 4, True), (256, 9, 4, False)]
    )
    for case in cases:
        row = compare(*case, fully_pinned=args.fully_pinned)
        results.append(row)
        print(
            case,
            [
                (m, round(v["median_ms"], 2), v["max_abs_error"])
                for m, v in row["modes"].items()
            ],
            flush=True,
        )
        args.output.write_text(
            json.dumps(
                dict(
                    gpu=torch.cuda.get_device_name(),
                    torch=torch.__version__,
                    platform=platform.platform(),
                    cases=results,
                ),
                indent=2,
            )
            + "\n"
        )
