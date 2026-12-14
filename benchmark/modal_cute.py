"""Single-GPU Modal parity and benchmark runner for Hopper (SM90) & Blackwell (SM100) CuTeDSL kernels."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import modal

APP_NAME = "muonium-cute-kernels"
REMOTE_BENCH = "/bench"

image = modal.Image.from_registry(
    "nvidia/cuda:13.0.0-devel-ubuntu24.04",
    add_python="3.12",
).pip_install(
    "torch==2.12.1",
    "numpy",
    "pytest",
    "nvidia-cutlass-dsl[cu13]>=4.9",
    "apache-tvm-ffi>=0.1.6,<0.2",
    "torch-c-dlpack-ext",
    extra_index_url="https://download.pytorch.org/whl/cu130",
)

if os.environ.get("MUONIUM_FUSION"):
    image = image.pip_install("quack-kernels==0.6.5", "einops==0.8.2")

image = (
    image.add_local_dir("src", remote_path=f"{REMOTE_BENCH}/src", ignore=["**/__pycache__/**"])
    .add_local_dir(
        "tests", remote_path=f"{REMOTE_BENCH}/tests", ignore=["**/__pycache__/**", "**/*.json"]
    )
    .add_local_dir(
        "benchmark",
        remote_path=f"{REMOTE_BENCH}/benchmark",
        ignore=["**/__pycache__/**", "**/*.json"],
    )
    .add_local_dir(
        "test_support",
        remote_path=f"{REMOTE_BENCH}/test_support",
        ignore=["**/__pycache__/**", "**/*.json"],
    )
)

if os.environ.get("MUONIUM_CUTE_BASELINE_SRC"):
    image = image.add_local_dir(
        os.environ["MUONIUM_CUTE_BASELINE_SRC"],
        remote_path="/prior",
        ignore=["**/__pycache__/**"],
    )

app = modal.App(APP_NAME)


def _setup_env(arch: str) -> None:
    os.environ["PYTHONPATH"] = (
        f"{REMOTE_BENCH}/src:{REMOTE_BENCH}:{REMOTE_BENCH}/tests:{os.environ.get('PYTHONPATH', '')}"
    )
    os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/{arch}/triton")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/{arch}/inductor")
    # Short-lived benchmark workers can otherwise hang while joining compiler pools.
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
    os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)
    sys.path.insert(0, f"{REMOTE_BENCH}/src")
    sys.path.insert(0, f"{REMOTE_BENCH}/test_support")
    sys.path.insert(0, f"{REMOTE_BENCH}/benchmark")


def _verify_cute(expected_arch: str, *, focused: bool = False) -> dict:
    import torch

    from muonium.kernels import cute_status, gram_
    from muonium.kernels._cute import ENV_GRAM_BACKEND, clear_cute_cache
    from muonium.orthogonalize.polar_express import pe_loop_triton
    from muonium.orthogonalize.newton_schulz import ns_loop_triton

    torch.manual_seed(42)
    status = cute_status()
    print(f"CuTeDSL status: {json.dumps(status)}")
    assert status["cutedsl_available"] is True, status
    assert status["cute_arch"] == expected_arch, status
    assert status["resolved_backend"] == expected_arch, status

    parity_shapes = [
        (4, 1032, 512),
        (64, 1024, 2048),
        (12, 2048, 2048),
        (12, 2048, 6144),
        (1, 4096, 8192),
        (2, 4096, 4096),
        (1, 8192, 8192),
    ]
    if focused:
        parity_shapes = [(4, 1032, 512), (2, 2048, 2048)]
    tile_modes = ["128", "256"] if expected_arch == "sm100" else ["default"]
    parity_rows = []
    for shape in parity_shapes:
        poly_cases = [None, (-1.8, 0.45)] if shape[-2] == shape[-1] else [None]
        for poly in poly_cases:
            x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
            if poly is not None:
                x = ((x + x.mT) * 0.5).contiguous()
            M = shape[-2]
            out_triton = torch.empty(*shape[:-2], M, M, device="cuda", dtype=x.dtype)
            out_cute = torch.empty_like(out_triton)

            os.environ[ENV_GRAM_BACKEND] = "triton"
            clear_cute_cache()
            gram_(x, out_triton, polynomial=poly)

            for tile_mode in tile_modes:
                if expected_arch == "sm100":
                    os.environ["MUONIUM_SM100_TILE"] = tile_mode
                os.environ[ENV_GRAM_BACKEND] = "cute"
                clear_cute_cache()
                gram_(x, out_cute, polynomial=poly)
                torch.cuda.synchronize()
                torch.testing.assert_close(out_cute, out_cute.mT, rtol=0, atol=0)
                rel_l2 = float(
                    (out_cute.float() - out_triton.float()).norm()
                    / out_triton.float().norm().clamp_min(1e-8)
                )
                assert rel_l2 < 1.5e-2, (
                    f"Parity failure {shape=} {poly=} {tile_mode=}: {rel_l2=}"
                )
                print(
                    f"PASS gram parity shape={shape} poly={poly is not None} "
                    f"tile={tile_mode} rel_l2={rel_l2:.3e}"
                )
                parity_rows.append(
                    {
                        "shape": list(shape),
                        "poly": poly is not None,
                        "tile_mode": tile_mode,
                        "rel_l2": rel_l2,
                    }
                )

    os.environ[ENV_GRAM_BACKEND] = "auto"
    os.environ.pop("MUONIUM_SM100_TILE", None)
    clear_cute_cache()

    # Five 1024 matrices supply 180 tiles. Auto uses CuTe on B200 and Triton on H100.
    sample = torch.randn(5, 1024, 2048, device="cuda", dtype=torch.bfloat16)
    loops = {}
    for fn in (pe_loop_triton, ns_loop_triton):
        outputs = {}
        for backend in ("triton", "cute", "auto"):
            os.environ[ENV_GRAM_BACKEND] = backend
            torch._dynamo.reset()
            compiled = torch.compile(
                getattr(fn, "__wrapped__", fn), fullgraph=True, dynamic=False
            )
            outputs[backend] = compiled(sample).float().clone()
        ref = outputs["triton"]
        errors = {
            key: float((value - ref).norm() / ref.norm()) for key, value in outputs.items()
        }
        print(f"Five-step {fn.__name__} relative L2 {errors}")
        if not all(error < 0.015 for error in errors.values()):
            raise RuntimeError(f"Five-step comparison failed for {fn.__name__}: {errors}")
        loops[fn.__name__] = errors

    pytest_cmds = [
        [
            sys.executable,
            "-m",
            "pytest",
            f"{REMOTE_BENCH}/tests/kernels/test_cute_dispatch.py",
            f"{REMOTE_BENCH}/tests/kernels/test_gram.py",
            f"{REMOTE_BENCH}/tests/kernels/test_sym_mm.py",
            "-v",
        ],
    ]
    for cmd in pytest_cmds:
        if focused:
            cmd.extend(
                [
                    "-x",
                    "-k",
                    "polynomial_rounds or forced_cute_sym_mm or compiled_cute_mutation "
                    "or runtime_fallback or test_sym_mm_matches_reference",
                ]
            )
        subprocess.run(cmd, check=True, cwd=REMOTE_BENCH)

    return {"status": status, "parity": parity_rows, "five_step_relative_l2": loops}


def _bench_gram_shapes(expected_arch: str) -> list[dict]:
    """Compare pre-bound executors, registered ops, and public calls separately."""
    from functools import partial
    import importlib
    from statistics import median
    from unittest.mock import patch

    import torch
    import triton.testing

    from muonium.kernels import cute_status, gram_, sym_mm_
    from muonium.kernels._cute import ENV_GRAM_BACKEND
    from muonium.kernels._cute_common import make_gram_3d_views, make_sym_mm_3d_views
    from muonium.kernels.sym_mm import _symmetrize_cute_diagonal

    status = cute_status()
    assert status["resolved_backend"] == expected_arch, status
    sms = status["num_sms"]
    assert isinstance(sms, int)
    module = importlib.import_module(f"muonium.kernels.gram_cute_{expected_arch}")
    configs = {"128-1x1": ()}
    if expected_arch != "sm90":
        from muonium.kernels.gram_cute_sm100 import SM100_CONFIGS

        configs = SM100_CONFIGS

    torch.manual_seed(42)
    results = []
    for shape in [
        (2, 2048, 2048),
        (4, 1032, 512),
        (64, 1024, 2048),
        (64, 1024, 1024),
        (12, 2048, 2048),
        (12, 2048, 6144),
        (12, 2048, 8192),
        (1, 4096, 8192),
        (1, 8192, 8192),
    ]:
        batch, m, k = shape
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        if m == k:
            x = ((x + x.mT) * 0.5).contiguous()
        y = x.new_empty((batch, m, m))
        operations = ["gram"]
        if m == k:
            operations.append("polynomial")
        if shape in ((2, 2048, 2048), (4, 1032, 512), (64, 1024, 2048)):
            operations.append("sym_mm")
        for op in operations:
            sym = op == "sym_mm"
            poly = op == "polynomial"
            coeff = (-1.8, 0.45) if poly else (0.0, 0.0)
            compile_fn = getattr(
                module, f"compile_{'sym_mm' if sym else 'gram'}_{expected_arch}"
            )
            if sym:
                b = 0.5 * x
                public = partial(sym_mm_, x, b, y, transpose_b=True)
                registered = partial(module._sym_mm_cute_op, x, b, y, True)
                views = make_sym_mm_3d_views(x, b, y, True)
                dense = partial(torch.bmm, x, b.mT, out=y)
            else:
                public = partial(gram_, x, y, polynomial=coeff if poly else None)
                registered = partial(module._gram_cute_op, x, y, *coeff, poly)
                a, upper, lower = make_gram_3d_views(x, y)
                views = a, a, upper, lower
                dense = partial(torch.bmm, x, x.mT, out=y)
            calls = {("triton", "public"): public}
            if not poly:
                calls["cublas", "public"] = dense
            metadata = {}
            for mode, config in configs.items():
                tile = int(mode.split("-")[0])
                cluster_m, cluster_n, _ = config[1] if config else (1, 1, 1)
                macro = 128 * cluster_m
                n = (m + macro - 1) // macro
                jobs = batch * n * (n + 1) // 2
                workers = sms // (cluster_m * cluster_n)
                waves = (jobs + workers - 1) // workers
                side = (m + tile - 1) // tile
                issued = batch * side * (side + 1) // 2
                padded_k = (k + 63) // 64 * 64
                metadata[mode] = {
                    "wave_fill": jobs / (waves * workers),
                    "scheduled_flops": 2 * jobs * macro**2 * padded_k,
                    "mma_flops": 2 * issued * tile**2 * padded_k,
                }
                executor = compile_fn(x.dtype, sym or poly, *config)
                calls[mode, "executor"] = partial(executor, *views, *coeff, sms)
                calls[mode, "registered"] = registered
                calls[mode, "public"] = public
                if sym and tile == 256:
                    calls[mode, "diagonal"] = partial(_symmetrize_cute_diagonal, y, tile)

            # Override outside timed sections. The runtime gate must never quietly
            # replace a measured CuTe kernel with the fallback.
            samples = {key: [] for key in calls}
            errors = {}
            with (
                patch.dict(os.environ),
                patch.object(
                    module,
                    "_sym_mm_op" if sym else "_gram_op",
                    side_effect=RuntimeError("unexpected fallback during CuTe timing"),
                ),
            ):
                keys = list(calls)
                for trial in range(5):
                    for key in keys if trial % 2 == 0 else reversed(keys):
                        mode, layer = key
                        os.environ[ENV_GRAM_BACKEND] = "triton" if mode == "triton" else "cute"
                        os.environ["MUONIUM_SM100_TILE"] = mode
                        fn = calls[key]
                        if trial == 0:
                            fn()
                            if mode == "triton":
                                ref = y.float()
                            if layer == "public":
                                error = float((y.float() - ref).norm() / ref.norm())
                                if not error < 0.015:
                                    raise RuntimeError(f"{shape} {op} {mode}: {error}")
                                errors[mode] = error
                        else:
                            ms = triton.testing.do_bench(
                                fn, warmup=5, rep=15, return_mode="median"
                            )
                            samples[key].append(ms)
            row = {
                "shape": shape,
                "op": op,
                "geometry": metadata,
                "dense_flops": 2 * batch * m * m * k,
                "relative_l2": errors,
                "samples_ms": {f"{mode}/{layer}": v for (mode, layer), v in samples.items()},
            }
            print(
                "BENCH",
                shape,
                op,
                {key: median(v) for key, v in row["samples_ms"].items()},
                flush=True,
            )
            results.append(row)
    return results


def _bench_pe() -> list[dict]:
    import torch
    import triton.testing

    from muonium.kernels._cute import ENV_GRAM_BACKEND, clear_cute_cache
    from muonium.orthogonalize.polar_express import pe_loop, pe_loop_triton

    pe_rows = []
    for shape in [
        (4, 512, 512),
        (4, 1024, 1024),
        (64, 1024, 2048),
        (12, 2048, 2048),
        (1, 4096, 8192),
    ]:
        x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
        torch._dynamo.reset()
        t_cublas = triton.testing.do_bench(lambda: pe_loop(x))

        os.environ[ENV_GRAM_BACKEND] = "triton"
        clear_cute_cache()
        torch._dynamo.reset()
        pe_loop_triton(x)
        t_triton = triton.testing.do_bench(lambda: pe_loop_triton(x))

        os.environ[ENV_GRAM_BACKEND] = "auto"
        clear_cute_cache()
        torch._dynamo.reset()
        pe_loop_triton(x)
        t_auto = triton.testing.do_bench(lambda: pe_loop_triton(x))

        row = {
            "shape": list(shape),
            "cublas_ms": t_cublas,
            "triton_ms": t_triton,
            "auto_ms": t_auto,
        }
        print(f"BENCH pe5 shape={shape}: {row}")
        pe_rows.append(row)

    return pe_rows


def _bench_muon() -> dict:
    from muonium.kernels._cute import ENV_GRAM_BACKEND

    # The two workers alternate first position each trial and compare sampled updates.
    step_rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for workload in ("dense", "experts", "large"):
            output = Path(tmp) / f"{workload}.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmark.bench_kernel_steps",
                    "--case",
                    workload,
                    "--trials",
                    "6",
                    "--steps",
                    "12",
                    "--baseline-backend",
                    "triton",
                    "--profile-kernels",
                    "--output",
                    str(output),
                ],
                cwd=REMOTE_BENCH,
                env={**os.environ, ENV_GRAM_BACKEND: "auto"},
                check=True,
            )
            row = json.loads(output.read_text())
            errors = row["sampled_delta_relative_l2"]
            if max(errors) >= 0.015:
                raise RuntimeError(f"Sampled {workload} update mismatch: {errors}")
            step_rows[workload] = row

    return step_rows


def _revision(expected_arch: str) -> dict:
    """Run paired comparisons in isolated workers on one allocation."""
    result = {}
    started = time.monotonic()
    for case in (
        "kernels",
        "verify",
        "experts",
        "large",
        "dense",
        "auto_large",
        "auto_experts",
    ):
        remaining = 1500 - (time.monotonic() - started)
        if remaining < 60:
            result[case] = {"error": "time limit"}
            break
        output = Path(f"/tmp/{case}.json")
        env = dict(os.environ, MUONIUM_GRAM_BACKEND="auto")
        if case == "kernels":
            cmd = [
                "-m",
                "benchmark.bench_cute_revision",
                "--arch",
                expected_arch,
                "--baseline-src",
                "/prior",
                "--output",
                str(output),
            ]
        elif case != "verify":
            env["MUONIUM_GRAM_BACKEND"] = "auto" if case.startswith("auto_") else "cute"
            cmd = [
                "-m",
                "benchmark.bench_kernel_steps",
                "--case",
                case.removeprefix("auto_"),
                "--baseline-src",
                "/prior",
                "--profile-kernels",
                "--trials",
                "6",
                "--steps",
                "12",
                "--output",
                str(output),
            ]
        print(f"Starting {expected_arch} {case}", flush=True)
        try:
            if case == "verify":
                result[case] = _verify_cute(expected_arch, focused=True)
                continue
            subprocess.run(
                [sys.executable, *cmd],
                cwd=REMOTE_BENCH,
                env=env,
                check=True,
                timeout=min(remaining, 350),
            )
            data = json.loads(output.read_text())
            if case != "kernels":
                print(
                    case,
                    data["baseline"]["medians_ms"],
                    data["candidate"]["medians_ms"],
                    data["sampled_delta_relative_l2"],
                    flush=True,
                )
                assert max(data["sampled_delta_relative_l2"]) < 0.015
            result[case] = data
        except Exception as exc:
            import traceback

            traceback.print_exc()
            result[case] = {"error": str(exc)}
    return result


def _fusion() -> dict:
    """Isolate compiler caches by process, retaining partial results on a worker error."""
    started = time.monotonic()
    result = {}
    for task in (
        "test",
        "experts",
        "extra_experts",
        "dense",
        "large",
        "extra_dense",
        "extra_large",
        "ns_experts",
    ):
        remaining = 1510 - (time.monotonic() - started)
        if remaining < 60:
            result[task] = {"error": "time limit"}
            break
        print("Starting", task, flush=True)
        output = Path(f"/tmp/{task}.json")
        if task == "test":
            cmd = ["pytest", "-q", "tests/kernels/test_fusion.py"]
        else:
            cmd = [
                "benchmark.bench_fusion",
                "--case",
                task.split("_")[-1],
                "--output",
                str(output),
            ]
            if task.startswith("extra_"):
                cmd.extend(["--variants", "direct", "cute"])
            if task.startswith("ns_"):
                cmd.extend(["--strategy", "newton_schulz", "--variants", "gemms", "direct"])
        try:
            subprocess.run(
                [sys.executable, "-m", *cmd],
                cwd=REMOTE_BENCH,
                timeout=min(remaining, 410),
                check=True,
            )
            result[task] = True if task == "test" else json.loads(output.read_text())
        except subprocess.SubprocessError as exc:
            result[task] = {"error": str(exc)}
    return result


def _run_remote(expected_arch: str, mode: str) -> dict:
    start = time.monotonic()
    _setup_env(expected_arch)
    out: dict[str, object] = {"arch": expected_arch, "mode": mode}
    if mode == "fusion":
        out["fusion"] = _fusion()
    if mode == "revision":
        out["revision"] = _revision(expected_arch)
    if mode in ("verify", "full", "screen"):
        out["verify"] = _verify_cute(expected_arch, focused=mode == "screen")
    if mode in ("bench", "full", "screen"):
        out["e2e_bench"] = {"pe_loop_5step": _bench_pe(), "muon_step": _bench_muon()}
    if mode == "steps":
        out["e2e_bench"] = {"muon_step": _bench_muon()}
    if mode in ("bench", "full", "screen", "kernels"):
        out["gram_bench"] = _bench_gram_shapes(expected_arch)
    out["elapsed_seconds"] = time.monotonic() - start
    return out


@app.function(
    image=image,
    gpu="H100",
    timeout=1620,
    max_containers=1,
    scaledown_window=2,
)
def run_h100(mode: str = "verify") -> dict:
    return _run_remote("sm90", mode)


@app.function(
    image=image,
    gpu="B200",
    timeout=1620,
    max_containers=1,
    scaledown_window=2,
)
def run_b200(mode: str = "verify") -> dict:
    return _run_remote("sm100", mode)


@app.local_entrypoint()
def main(gpu: str = "h100", mode: str = "verify") -> None:
    if gpu not in ("h100", "b200") or mode not in (
        "verify",
        "bench",
        "full",
        "screen",
        "steps",
        "kernels",
        "revision",
        "fusion",
    ):
        raise ValueError(
            "Expected gpu=h100|b200 and mode=verify|bench|full|screen|steps|kernels|revision|fusion"
        )
    if mode == "fusion" and not os.environ.get("MUONIUM_FUSION"):
        raise ValueError("Set MUONIUM_FUSION=1 to include the experimental dependencies")
    if mode == "revision" and not os.environ.get("MUONIUM_CUTE_BASELINE_SRC"):
        raise ValueError("Set MUONIUM_CUTE_BASELINE_SRC to the incumbent src tree")
    fn = run_h100 if gpu == "h100" else run_b200
    res = fn.remote(mode)
    out_path = Path("benchmark") / f"cute_results_{gpu}_{mode}.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved results to {out_path}")
