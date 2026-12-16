"""Unit, dispatch, cross-compile, and SM120 GPU schedule tests for CuTeDSL Gram."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

import pytest
import torch

from muonium.kernels import _cute as cute_mod
from muonium.kernels import cute_status, gram_

gram_mod = importlib.import_module("muonium.kernels.gram")


def _reset_dispatch_state(monkeypatch: pytest.MonkeyPatch, backend: str = "auto") -> None:
    monkeypatch.setenv(cute_mod.ENV_GRAM_BACKEND, backend)
    cute_mod.clear_cute_cache()
    gram_mod._CUTE_GRAM_OPS.clear()


def test_cute_arch_gating_map() -> None:
    assert cute_mod.get_cute_arch((9, 0)) == "sm90"
    assert cute_mod.get_cute_arch((10, 0)) == "sm100"
    assert cute_mod.get_cute_arch((10, 3)) == "sm100"
    assert cute_mod.get_cute_arch((10, 7)) == "sm107"
    assert cute_mod.get_cute_arch((11, 0)) == "sm100"
    assert cute_mod.get_cute_arch((12, 0)) is None
    assert cute_mod.get_cute_arch((12, 1)) is None
    assert cute_mod.get_cute_arch((8, 9)) is None
    assert cute_mod.get_cute_arch(None) is None


@pytest.mark.parametrize(
    ("cc", "expected"),
    [
        ((9, 0), "sm90"),
        ((10, 0), "sm100"),
        ((10, 3), "sm100"),
        ((10, 7), "sm107"),
        ((12, 0), "triton"),
        ((8, 9), "triton"),
    ],
)
def test_auto_arch_gating_with_cutedsl(
    monkeypatch: pytest.MonkeyPatch,
    cc: tuple[int, int],
    expected: str,
) -> None:
    _reset_dispatch_state(monkeypatch, "auto")
    monkeypatch.setattr(cute_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cute_mod, "is_cutedsl_available", lambda: True)
    monkeypatch.setattr(cute_mod, "get_compute_capability", lambda _dev: cc)

    resolved = cute_mod.resolve_gram_backend(
        torch.device("cuda", 0), has_kernel=lambda _a: True
    )
    assert resolved == expected


def test_auto_excludes_sm120_even_with_cutedsl(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_dispatch_state(monkeypatch, "auto")
    monkeypatch.setattr(cute_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        cute_mod, "is_cutedsl_available", lambda: pytest.fail("SM120 probed CuTeDSL")
    )
    monkeypatch.setattr(cute_mod, "get_compute_capability", lambda _dev: (12, 0))

    assert (
        cute_mod.resolve_gram_backend(torch.device("cuda", 0), has_kernel=lambda _a: True)
        == "triton"
    )


def test_env_triton_forces_stock_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_dispatch_state(monkeypatch, "triton")
    monkeypatch.setattr(cute_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cute_mod, "is_cutedsl_available", lambda: True)
    monkeypatch.setattr(cute_mod, "get_compute_capability", lambda _dev: (10, 0))

    assert (
        cute_mod.resolve_gram_backend(torch.device("cuda", 0), has_kernel=lambda _a: True)
        == "triton"
    )


def test_env_cute_errors_when_missing_or_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_dispatch_state(monkeypatch, "cute")
    monkeypatch.setattr(cute_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cute_mod, "is_cutedsl_available", lambda: False)
    with pytest.raises(ImportError, match="MUONIUM_GRAM_BACKEND='cute'"):
        cute_mod.resolve_gram_backend(torch.device("cuda", 0), has_kernel=lambda _a: True)

    monkeypatch.setattr(cute_mod, "is_cutedsl_available", lambda: True)
    monkeypatch.setattr(cute_mod, "get_compute_capability", lambda _dev: (12, 0))
    with pytest.raises(RuntimeError, match="SM120"):
        cute_mod.resolve_gram_backend(torch.device("cuda", 0), has_kernel=lambda _a: True)


def test_invalid_env_backend_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_dispatch_state(monkeypatch, "bogus")
    with pytest.raises(ValueError, match="MUONIUM_GRAM_BACKEND"):
        cute_mod.get_configured_backend()


def test_cute_status_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_dispatch_state(monkeypatch, "auto")
    st = cute_status()
    for key in (
        "configured_backend",
        "cutedsl_available",
        "cutlass_version",
        "cuda_available",
        "compute_capability",
        "cute_arch",
        "resolved_backend",
    ):
        assert key in st


def test_auto_mode_skips_cute_below_1024_or_undersaturated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not cute_mod.meets_cute_gram_constraints(4, 512, 512, torch.bfloat16, min_m=1024)
    assert not cute_mod.meets_cute_gram_constraints(
        1, 1024, 1024, torch.bfloat16, min_m=1024, min_tiles=132
    )
    assert cute_mod.meets_cute_gram_constraints(
        8, 2048, 1024, torch.bfloat16, min_m=1024, min_tiles=132
    )
    # Native 3D TMA handles M % 128 != 0 cleanly as long as M % 8 == 0 and K % 8 == 0
    assert cute_mod.meets_cute_gram_constraints(
        4, 1032, 1024, torch.bfloat16, min_m=1024, min_tiles=132
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gram_ dispatch test")

    _reset_dispatch_state(monkeypatch, "auto")
    calls: list[str] = []

    def fake_triton_op(x, y, linear, quadratic, polynomial):
        del x, linear, quadratic, polynomial
        calls.append("triton")
        y.zero_()

    def fake_cute_op(x, y, linear, quadratic, polynomial):
        del x, linear, quadratic, polynomial
        calls.append("cute")
        y.fill_(1.0)

    monkeypatch.setattr(
        gram_mod, "_select_gram_backend", lambda _idx, _cuda: ("sm90", "auto", 132)
    )
    monkeypatch.setattr(gram_mod, "_gram_op", fake_triton_op)
    gram_mod._CUTE_GRAM_OPS["sm90"] = fake_cute_op

    # Small aligned BF16 in auto mode routes to cuBLAS without Triton/CuTeDSL
    small_x = torch.randn(4, 256, 256, device="cuda", dtype=torch.bfloat16)
    small_y = torch.empty(4, 256, 256, device="cuda", dtype=torch.bfloat16)
    gram_(small_x, small_y)
    assert calls == []
    torch.testing.assert_close(small_y, small_x @ small_x.mT, rtol=1e-2, atol=1e-2)
    assert torch.equal(small_y, small_y.mT)

    # The measured Hopper BF16 workloads use Triton even when saturated.
    for m in (512, 1024, 2048):
        x = torch.randn(5, m, m, device="cuda", dtype=torch.bfloat16)
        gram_(x, torch.empty_like(x))
        gram_(x, torch.empty_like(x), polynomial=(-1.8, 0.45))
    assert calls == ["triton"] * 6
    calls.clear()

    assert cute_mod.prefer_triton_gram("sm100", 512, 2048, torch.bfloat16)
    assert not cute_mod.prefer_triton_gram("sm100", 2048, 8192, torch.bfloat16)
    assert not cute_mod.prefer_triton_gram("sm107", 512, 2048, torch.bfloat16)
    assert not cute_mod.prefer_triton_gram("sm90", 1024, 1024, torch.float16)

    # Undersaturated (B=1, M=1024 -> 36 tiles < 132 SMs) must skip CuTeDSL to Triton
    med_x = torch.randn(1, 1024, 1024, device="cuda", dtype=torch.bfloat16)
    med_y = torch.empty(1, 1024, 1024, device="cuda", dtype=torch.bfloat16)
    gram_(med_x, med_y)
    assert calls == ["triton"]

    # Saturated large shape dispatches to CuTeDSL
    big_x = torch.randn(8, 2048, 1024, device="cuda", dtype=torch.bfloat16)
    big_y = torch.empty(8, 2048, 2048, device="cuda", dtype=torch.bfloat16)
    gram_(big_x, big_y)
    assert calls == ["triton", "cute"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("group_size", [1, 2, 4, 8])
def test_cute_tri_tile_coords_gpu_bijection(group_size: int) -> None:
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("tvm_ffi")
    from muonium.kernels._cute_common import eval_tri_tile_coords_gpu

    for tri_m in (1, 2, 5, 16, 32, 65, 127):
        tri_tiles = tri_m * (tri_m + 1) // 2
        batch = 3 if tri_m <= 16 else 2
        total_tiles = batch * tri_tiles
        buf = eval_tri_tile_coords_gpu(batch, tri_m, group_size)
        coords = [(int(b), int(m), int(n)) for b, m, n in buf.tolist()]
        # A bijection alone misses changes to the persistent L2 traversal.
        expected = []
        for b in range(batch):
            for start in range(0, tri_m, group_size):
                end = min(start + group_size, tri_m)
                expected.extend((b, i, j) for i in range(start, end) for j in range(i, end))
                expected.extend((b, i, j) for j in range(end, tri_m) for i in range(start, end))
        assert len(coords) == total_tiles
        assert coords == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gram_compile_fullgraph_no_breaks(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_dispatch_state(monkeypatch, "auto")
    torch._dynamo.reset()

    @torch.compile(fullgraph=True, dynamic=False)
    def run_gram(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(*x.shape[:-2], x.size(-2), x.size(-2), device=x.device, dtype=x.dtype)
        gram_(x, out)
        return out

    x = torch.randn(4, 256, 256, device="cuda", dtype=torch.bfloat16)
    out = run_gram(x)
    torch.testing.assert_close(out, out.mT, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_small_shape_cublas_tier_compiles_fullgraph(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_dispatch_state(monkeypatch, "auto")
    torch._dynamo.reset()

    @torch.compile(fullgraph=True, dynamic=False)
    def run_gram_pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out_plain = torch.empty(
            *x.shape[:-2], x.size(-2), x.size(-2), device=x.device, dtype=x.dtype
        )
        out_poly = torch.empty_like(out_plain)
        gram_(x, out_plain)
        gram_(out_plain, out_poly, polynomial=(-0.5, 1.25))
        return out_plain, out_poly

    x = torch.randn(4, 512, 512, device="cuda", dtype=torch.bfloat16)
    out_plain, out_poly = run_gram_pair(x)

    ref_plain = x @ x.mT
    ref_poly = -0.5 * ref_plain + 1.25 * (ref_plain @ ref_plain.mT)
    torch.testing.assert_close(out_plain, ref_plain, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_poly, ref_poly, rtol=5e-2, atol=5e-2)
    assert torch.equal(out_plain, out_plain.mT)
    assert torch.equal(out_poly, out_poly.mT)

    # Explicit MUONIUM_GRAM_BACKEND=triton must still force Triton gram_nd
    _reset_dispatch_state(monkeypatch, "triton")
    triton_calls: list[str] = []
    orig_gram_op = gram_mod._gram_op

    def spy_triton_op(tx, ty, linear, quadratic, polynomial):
        triton_calls.append("triton")
        return orig_gram_op(tx, ty, linear, quadratic, polynomial)

    monkeypatch.setattr(gram_mod, "_gram_op", spy_triton_op)
    forced_y = torch.empty(4, 512, 512, device="cuda", dtype=torch.bfloat16)
    gram_(x, forced_y)
    assert triton_calls == ["triton"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("num_workers", "total_work"),
    [
        (8, 1),
        (8, 5),
        (132, 132),
        (132, 133),
        (17, 100),
        (148, 2003),
    ],
)
def test_contiguous_work_range_gpu_partition(num_workers: int, total_work: int) -> None:
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("tvm_ffi")
    from muonium.kernels._cute_common import eval_contiguous_work_range_gpu

    ranges = eval_contiguous_work_range_gpu(num_workers, total_work).tolist()
    assert len(ranges) == num_workers
    expected_cursor = 0
    counts: list[int] = []
    for start, end in ranges:
        assert start == expected_cursor
        assert end >= start
        counts.append(end - start)
        expected_cursor = end
    assert expected_cursor == total_work
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("arch", ["sm_90a", "sm_100a", "sm_107a"])
def test_cross_compile_sm90_sm100_sm107(arch: str) -> None:
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("tvm_ffi")
    expr = """
import importlib, os, torch
arch = os.environ["CUTE_DSL_ARCH"].replace("_", "").removesuffix("a")
module = importlib.import_module(f"muonium.kernels.gram_cute_{arch}")
configs = [()]
if arch != "sm90":
    from muonium.kernels.gram_cute_sm100 import SM100_CONFIGS
    configs = list(SM100_CONFIGS.values())
for config in configs:
    for dtype in (torch.bfloat16, torch.float16):
        for flag in (False, True):
            getattr(module, f"compile_gram_{arch}")(dtype, flag, *config)
            getattr(module, f"compile_sym_mm_{arch}")(dtype, flag, *config)
"""
    env = os.environ.copy()
    env["CUTE_DSL_ARCH"] = arch
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-c", expr], env=env, capture_output=True, text=True
    )
    assert res.returncode == 0, f"{arch} cross-compile failed:\n{res.stdout}\n{res.stderr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m", [128, 1024])
def test_polynomial_rounds_before_scaling(monkeypatch, dtype, m):
    # (1+eps)^2 rounds down by eps^2. Fusing the unrounded product gives zero.
    eps = torch.finfo(dtype).eps
    x = torch.eye(m, device="cuda", dtype=dtype) * (1 + eps)
    out = torch.empty_like(x)
    if m == 128:
        # Exercise the small auto tier on SM120 too.
        monkeypatch.setattr(gram_mod, "_select_gram_backend", lambda *_: ("sm90", "auto", 132))
    else:
        arch = cute_mod.get_cute_arch(cute_mod.get_compute_capability())
        if arch and cute_mod.is_cutedsl_available():
            _reset_dispatch_state(monkeypatch, "cute")
            module = importlib.import_module(f"muonium.kernels.gram_cute_{arch}")
            monkeypatch.setattr(
                module, "_gram_op", lambda *args: pytest.fail("unexpected fallback")
            )
    gram_(x, out, polynomial=(-(1 + eps), 1.0))
    expected = torch.eye(m, device="cuda", dtype=dtype) * -(eps**2)
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("arch", ["sm90", "sm100", "sm107"])
def test_compiled_cute_mutation_and_version(monkeypatch, arch):
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("tvm_ffi")
    module = importlib.import_module(f"muonium.kernels.gram_cute_{arch}")
    _reset_dispatch_state(monkeypatch, "cute")
    calls = []

    def launch(a, b, upper, lower, linear, quadratic, sms):
        # Model a raw FFI write with a separate version counter.
        calls.append((linear, quadratic))
        upper.data.copy_(a * linear + quadratic)

    monkeypatch.setattr(module, f"compile_gram_{arch}", lambda *args: launch)
    monkeypatch.setattr(module, "_gram_op", lambda *args: pytest.fail("unexpected fallback"))
    x = torch.randn(1, 1024, 1024, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    version = y._version
    module._gram_cute_op(x, y, 2.0, 1.0, True)
    assert y._version == version + 1
    assert torch.equal(y, x * 2 + 1)

    @torch.compile(fullgraph=True, dynamic=False)
    def twice(x):
        a = torch.empty_like(x)
        b = torch.empty_like(x)
        module._gram_cute_op(x, a, 2.0, 1.0, True)
        module._gram_cute_op(a, b, 1.0, 0.0, False)
        return b + a

    assert torch.equal(twice(x), y * 2)
    assert calls == [(2.0, 1.0), (2.0, 1.0), (1.0, 0.0)]


def test_b200_cluster_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("tvm_ffi")
    from muonium.kernels.gram_cute_sm100 import SM100_CONFIGS, _select_sm100_config

    monkeypatch.delenv("MUONIUM_SM100_TILE", raising=False)
    for batch, m in ((2, 2048), (12, 2048), (1, 4096), (1, 8192)):
        assert _select_sm100_config(batch, m, 148, b200_bf16=True) == SM100_CONFIGS["256-2x1"]
    assert _select_sm100_config(4, 1032, 148, b200_bf16=True) == SM100_CONFIGS["128-1x1"]
    # Other targets keep the original heuristic, and overrides always win.
    assert _select_sm100_config(12, 2048, 148) == SM100_CONFIGS["256-4x2"]
    assert _select_sm100_config(12, 2048, 132, b200_bf16=True) == SM100_CONFIGS["256-4x2"]
    for mode, config in SM100_CONFIGS.items():
        monkeypatch.setenv("MUONIUM_SM100_TILE", mode)
        assert _select_sm100_config(12, 2048, 148, b200_bf16=True) == config
