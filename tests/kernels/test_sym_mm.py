"""Parity, dispatch, symmetry, and torch.compile tests for ``sym_mm`` / ``sym_mm_``."""

from __future__ import annotations

import importlib

import pytest
import torch

from muonium.kernels import _cute as cute_mod
from muonium.kernels import sym_mm, sym_mm_

sym_mm_mod = importlib.import_module("muonium.kernels.sym_mm")

torch.set_float32_matmul_precision("high")
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _make_symmetric_product_pair(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    transpose_b: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(a, b)`` whose product is symmetric for any leading/M/K shape."""
    m, k = shape[-2], shape[-1]
    scale = (k**-0.25) * (m**-0.125)
    x = torch.randn(shape, device="cuda", dtype=torch.float32) * scale
    xxt = x @ x.mT
    a = (xxt @ x).to(dtype).contiguous()
    b_src = x if transpose_b else x.mT
    b = b_src.to(dtype).contiguous()
    return a, b


def _reset_sym_mm_state(monkeypatch: pytest.MonkeyPatch, backend: str = "auto") -> None:
    monkeypatch.setenv(cute_mod.ENV_GRAM_BACKEND, backend)
    cute_mod.clear_cute_cache()
    sym_mm_mod._CUTE_SYM_MM_OPS.clear()


@requires_cuda
@pytest.mark.parametrize("transpose_b", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (128, 128),
        (4, 512, 512),
        (4, 1024, 512),
        (2, 4, 256, 256),
        (4, 300, 128),
    ],
)
def test_sym_mm_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    transpose_b: bool,
) -> None:
    _reset_sym_mm_state(monkeypatch, "auto")
    torch.manual_seed(0)
    a, b = _make_symmetric_product_pair(shape, dtype, transpose_b)
    ref = a @ (b.mT if transpose_b else b)
    out = sym_mm(a, b, transpose_b=transpose_b)

    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    rtol = 2e-2
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)

    m, k = shape[-2], shape[-1]
    uses_triton_tier = not (
        dtype == torch.bfloat16 and m < 1024 and m % 64 == 0 and k % 64 == 0
    )
    if uses_triton_tier:
        assert torch.equal(out, out.mT)
    else:
        sym_err = (out - out.mT).abs().max().item()
        ref_err = (ref - ref.mT).abs().max().item()
        assert sym_err <= ref_err + 2e-2


@requires_cuda
def test_sym_mm_triton_override_and_fullgraph_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(1)
    # Force Triton on small aligned BF16 shape
    _reset_sym_mm_state(monkeypatch, "triton")
    triton_calls: list[bool] = []
    orig_op = sym_mm_mod._sym_mm_op

    def spy_op(a, b, y, transpose_b):
        triton_calls.append(transpose_b)
        return orig_op(a, b, y, transpose_b)

    monkeypatch.setattr(sym_mm_mod, "_sym_mm_op", spy_op)
    a_small, b_small = _make_symmetric_product_pair(
        (4, 512, 512), torch.bfloat16, transpose_b=True
    )
    out_small = torch.empty(4, 512, 512, device="cuda", dtype=torch.bfloat16)
    sym_mm_(a_small, b_small, out_small, transpose_b=True)
    assert triton_calls == [True]
    assert torch.equal(out_small, out_small.mT)

    # Restore auto mode and verify fullgraph compile (0 breaks) on cuBLAS and Triton tiers
    monkeypatch.undo()
    _reset_sym_mm_state(monkeypatch, "auto")
    torch._dynamo.reset()

    @torch.compile(fullgraph=True, dynamic=False)
    def compiled_sym_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = torch.empty(*a.shape[:-2], a.size(-2), a.size(-2), device=a.device, dtype=a.dtype)
        sym_mm_(a, b, out, transpose_b=False)
        return out

    for test_shape in ((4, 512, 512), (2, 1024, 512)):
        a_c, b_c = _make_symmetric_product_pair(test_shape, torch.bfloat16, transpose_b=False)
        res = compiled_sym_mm(a_c, b_c)
        ref = a_c @ b_c
        torch.testing.assert_close(res, ref, rtol=2e-2, atol=5e-2)


@requires_cuda
@pytest.mark.parametrize("tile", [128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cute_diagonal_pairs(tile, dtype):
    m = 1032
    y = torch.randn(2, m, m, device="cuda", dtype=dtype)
    expected = y.clone()
    for start in range(0, m, tile):
        block = expected[:, start : start + tile, start : start + tile]
        block.copy_((block.float() + block.mT.float()) * 0.5)
    sym_mm_mod._symmetrize_cute_diagonal(y, tile)
    assert torch.equal(y, expected)


@requires_cuda
@pytest.mark.parametrize("arch", ["sm90", "sm100", "sm107"])
def test_cute_sym_mm_runtime_fallback(monkeypatch, arch):
    pytest.importorskip("cutlass.cute")
    pytest.importorskip("tvm_ffi")
    mod = importlib.import_module(f"muonium.kernels.gram_cute_{arch}")
    _reset_sym_mm_state(monkeypatch, "cute")
    calls = []

    def fallback(a, b, y, transpose_b):
        calls.append(transpose_b)
        y.fill_(1)

    monkeypatch.setattr(mod, "_sym_mm_op", fallback)
    monkeypatch.setattr(
        mod, f"compile_sym_mm_{arch}", lambda *args: pytest.fail("unexpected CuTe")
    )
    for m, dtype in (
        (512, torch.float16),
        (1025, torch.bfloat16),
        (1024, torch.float32),
        (1024, torch.bfloat16),
    ):
        a = torch.empty(1, m, 64, device="cuda", dtype=dtype)
        b = torch.empty_like(a)
        if dtype == torch.bfloat16 and m == 1024:
            b = b.mT.contiguous().mT
        y = a.new_zeros(1, m, m)
        mod._sym_mm_cute_op(a, b, y, True)
        assert torch.all(y == 1)
    for index in range(3):
        inputs = [a, torch.empty_like(a), y]
        arg = inputs[index]
        inputs[index] = arg.new_empty(arg.numel() + 1)[1:].view_as(arg)
        assert inputs[index].is_contiguous() and inputs[index].data_ptr() % 16
        mod._sym_mm_cute_op(*inputs, True)
        assert torch.all(inputs[-1] == 1)
    assert calls == [True] * 7

    @torch.compile(backend="eager", dynamic=True, fullgraph=True)
    def run(a, b, y):
        mod._sym_mm_cute_op(a, b, y, False)
        return y

    for m in (300, 1031):
        a = torch.empty(1, m, 64, device="cuda", dtype=torch.bfloat16)
        y = run(a, a.mT.contiguous(), a.new_zeros(1, m, m))
        assert torch.all(y == 1)
    assert calls[7:] == [False, False]


@requires_cuda
@pytest.mark.parametrize("tile", [128, 256])
@pytest.mark.parametrize("transpose_b", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_forced_cute_sym_mm(monkeypatch, tile, transpose_b, dtype):
    arch = cute_mod.get_cute_arch(cute_mod.get_compute_capability())
    if arch is None or not cute_mod.is_cutedsl_available() or (arch == "sm90" and tile == 256):
        pytest.skip("requires a supported CuTe device and tile")
    _reset_sym_mm_state(monkeypatch, "cute")
    monkeypatch.setenv("MUONIUM_SM100_TILE", str(tile))
    mod = importlib.import_module(f"muonium.kernels.gram_cute_{arch}")
    monkeypatch.setattr(mod, "_sym_mm_op", lambda *args: pytest.fail("unexpected fallback"))
    torch.manual_seed(0)
    a, b = _make_symmetric_product_pair((2, 1032, 128), dtype, transpose_b)
    ref = a @ (b.mT if transpose_b else b)
    assert not torch.equal(ref, ref.mT)
    out = sym_mm(a, b, transpose_b=transpose_b)
    assert torch.equal(out, out.mT)
    # Rounded operands make the two halves disagree. CuTe owns upper tiles
    # and averages the rounded product within each diagonal tile.
    blocks = torch.arange(ref.size(-1), device=ref.device) // tile
    expected = torch.where(blocks[:, None] < blocks, ref, ref.mT)
    expected = torch.where(
        blocks[:, None] == blocks,
        ((ref.float() + ref.mT.float()) * 0.5).to(ref.dtype),
        expected,
    )
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=5e-2)
