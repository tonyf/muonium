"""Symmetric-output matrix product ``sym_mm`` / ``sym_mm_`` (cuBLAS / CuTeDSL / Triton)."""

from __future__ import annotations

import importlib
import importlib.util
import math
from collections.abc import Callable

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from ._cute import (
    CuteArch,
    GramBackendConfig,
    ResolvedGramBackend,
    get_configured_backend,
    get_num_sms,
    meets_cute_gram_constraints,
    resolve_gram_backend,
)
from .gram import get_autotune_config


@triton.autotune(
    configs=get_autotune_config(),
    key=["M", "K", "TRANSPOSE_B"],
)
@triton.jit
def sym_mm_nd(
    a_ptr,
    b_ptr,
    y_ptr,
    M,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_yb,
    stride_ym,
    stride_yn,
    TRANSPOSE_B: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
) -> None:
    """Compute symmetric ``y[b] = a[b] @ b[b]`` (or ``@ b[b].T``) over upper-tri tiles."""
    pid = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)

    a_ptr = a_ptr + pid_b * stride_ab
    b_ptr = b_ptr + pid_b * stride_bb
    y_ptr = y_ptr + pid_b * stride_yb

    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    total_blocks = num_pid_m * (num_pid_m + 1) // 2
    inv_pid = total_blocks - 1 - pid
    k_idx = tl.floor((tl.sqrt(8.0 * inv_pid.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
    tri = k_idx * (k_idx + 1) // 2
    k_idx = tl.where(tri > inv_pid, k_idx - 1, k_idx)
    tri = k_idx * (k_idx + 1) // 2
    k_idx = tl.where(tri + k_idx + 1 <= inv_pid, k_idx + 1, k_idx)
    tri = k_idx * (k_idx + 1) // 2

    pid_m = num_pid_m - 1 - k_idx
    pid_n = num_pid_m - 1 - (inv_pid - tri)

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_M), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_remaining = K - k * BLOCK_SIZE_K
        a_tile = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
        b_tile = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if pid_m == pid_n:
        acc = 0.5 * (acc + tl.permute(acc, (1, 0)))
    c = acc.to(y_ptr.dtype.element_ty)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    c_ptrs = y_ptr + stride_ym * offs_cm[:, None] + stride_yn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    tl.store(c_ptrs, c, mask=c_mask)

    if pid_m < pid_n:
        ct_ptrs = y_ptr + stride_ym * offs_cn[:, None] + stride_yn * offs_cm[None, :]
        ct_mask = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
        tl.store(ct_ptrs, tl.permute(c, (1, 0)), mask=ct_mask)


@triton.jit
def _average_diagonal_pairs(y, M, TILE: tl.constexpr):
    # Schedule only the upper triangle of 32x32 subtiles. Transpose in
    # registers so both halves of a pair use contiguous rows in global memory.
    n: tl.constexpr = TILE // 32
    pairs: tl.constexpr = n * (n + 1) // 2
    pid = tl.program_id(0)
    start = pid // pairs * TILE
    idx = pid % pairs
    j = ((tl.sqrt(8.0 * idx + 1.0) - 1.0) * 0.5).to(tl.int32)
    i = idx - j * (j + 1) // 2
    row = start + i * 32 + tl.arange(0, 32)
    col = start + j * 32 + tl.arange(0, 32)
    valid = (row[:, None] < col[None, :]) & (col[None, :] < M)
    base = y + tl.program_id(1).to(tl.int64) * M * M
    upper = base + row[:, None] * M + col[None, :]
    lower = base + col[:, None] * M + row[None, :]
    upper_val = tl.load(upper, valid, other=0.0).to(tl.float32)
    lower_val = tl.load(lower, tl.trans(valid), other=0.0).to(tl.float32)
    mean = (upper_val + tl.trans(lower_val)) * 0.5
    tl.store(upper, mean, valid)
    tl.store(lower, tl.trans(mean), tl.trans(valid))


def _symmetrize_cute_diagonal(y: torch.Tensor, tile: int) -> None:
    batch, m, _ = y.shape
    n = tile // 32
    grid = (triton.cdiv(m, tile) * n * (n + 1) // 2, batch)
    _average_diagonal_pairs[grid](y, m, tl.constexpr(tile))


@triton_op("muonium::sym_mm_op", mutates_args={"y"})
def _sym_mm_op(
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    transpose_b: bool,
) -> None:
    B, M, K = a.shape
    stride_bk = b.stride(2) if transpose_b else b.stride(1)
    stride_bn = b.stride(1) if transpose_b else b.stride(2)

    def grid(meta):
        num_pid_m = triton.cdiv(M, meta["BLOCK_SIZE_M"])
        return (num_pid_m * (num_pid_m + 1) // 2, B)

    wrap_triton(sym_mm_nd)[grid](
        a,
        b,
        y,
        M,
        K,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        stride_bk,
        stride_bn,
        y.stride(0),
        y.stride(1),
        y.stride(2),
        TRANSPOSE_B=transpose_b,
    )


_CUTE_SYM_MM_MODULES: dict[CuteArch, str] = {
    "sm90": "muonium.kernels.gram_cute_sm90",
    "sm100": "muonium.kernels.gram_cute_sm100",
    "sm107": "muonium.kernels.gram_cute_sm107",
}
_CUTE_SYM_MM_OPS: dict[
    CuteArch, Callable[[torch.Tensor, torch.Tensor, torch.Tensor, bool], None]
] = {}


def _has_cute_sym_mm_kernel(arch: CuteArch) -> bool:
    if arch in _CUTE_SYM_MM_OPS:
        return True
    module_name = _CUTE_SYM_MM_MODULES.get(arch)
    if module_name is None:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, OSError):
        return False


def _load_cute_sym_mm_op(
    arch: CuteArch,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, bool], None] | None:
    cached = _CUTE_SYM_MM_OPS.get(arch)
    if cached is not None:
        return cached
    module_name = _CUTE_SYM_MM_MODULES.get(arch)
    if module_name is None:
        return None
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return None
        raise
    op = getattr(mod, "_sym_mm_cute_op", None)
    if op is not None:
        _CUTE_SYM_MM_OPS[arch] = op
    return op


@torch.compiler.assume_constant_result
def _select_sym_mm_backend(
    device_index: int | None, is_cuda: bool
) -> tuple[ResolvedGramBackend, GramBackendConfig, int]:
    if not is_cuda:
        device = torch.device("cpu")
    elif device_index is None:
        device = torch.device("cuda")
    else:
        device = torch.device("cuda", device_index)
    selected = resolve_gram_backend(device, has_kernel=_has_cute_sym_mm_kernel)
    configured = get_configured_backend()
    num_sms = 0
    if selected != "triton":
        _load_cute_sym_mm_op(selected)
        if configured == "auto" and is_cuda:
            num_sms = get_num_sms(0 if device_index is None else device_index)
    return selected, configured, num_sms


def _validate_sym_mm_inputs(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    transpose_b: bool,
) -> tuple[int, int, tuple[int, int]]:
    assert a.is_cuda and b.is_cuda and out.is_cuda
    assert a.device == b.device == out.device
    assert a.dtype == b.dtype == out.dtype
    assert a.ndim >= 2 and b.ndim >= 2 and out.ndim >= 2
    assert a.shape[:-2] == b.shape[:-2] == out.shape[:-2]

    M, K = a.shape[-2], a.shape[-1]
    expected_b = (M, K) if transpose_b else (K, M)
    assert b.shape[-2:] == expected_b, (
        f"Expected b trailing shape {expected_b}, got {b.shape[-2:]}"
    )
    assert out.shape[-2:] == (M, M), (
        f"Expected out trailing shape {(M, M)}, got {out.shape[-2:]}"
    )
    assert out.is_contiguous(), (
        "out must be contiguous (or write into a contiguous temp and copy_ back)"
    )
    return M, K, expected_b


def sym_mm_(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    transpose_b: bool = False,
) -> None:
    """Compute symmetric-output ``out = a @ b`` (or ``a @ b.mT`` if ``transpose_b``) in place.

    Triton and CuTeDSL mirror off-diagonal tiles and average diagonal pairs in FP32.
    CuTeDSL averages after conversion to the output dtype. The small cuBLAS tier
    retains ordinary GEMM rounding and may be slightly asymmetric.
    """
    M, K, expected_b = _validate_sym_mm_inputs(a, b, out, transpose_b)

    selected, configured, num_sms = _select_sym_mm_backend(a.device.index, a.is_cuda)
    use_cublas_small = (
        configured == "auto"
        and selected != "triton"
        and a.dtype in (torch.bfloat16, torch.float16)
        and isinstance(M, int)
        and isinstance(K, int)
        and M < 1024
        and M % 64 == 0
        and K % 64 == 0
    )
    forced_cute = configured == "cute"
    if (
        not use_cublas_small
        and selected != "triton"
        and not forced_cute
        and isinstance(M, int)
        and isinstance(K, int)
        and all(isinstance(dim, int) for dim in a.shape[:-2])
    ):
        batch = 1 if a.ndim == 2 else math.prod(a.shape[:-2])
        if not meets_cute_gram_constraints(batch, M, K, a.dtype, min_m=1024, min_tiles=num_sms):
            selected = "triton"

    a_3d = a.contiguous().view(-1, M, K)
    b_3d = b.contiguous().view(-1, expected_b[0], expected_b[1])
    y = out.view(-1, M, M)

    with torch.cuda.device(a.device.index):
        if use_cublas_small:
            b_rhs = b_3d.mT if transpose_b else b_3d
            torch.bmm(a_3d, b_rhs, out=y)
        elif selected == "triton":
            _sym_mm_op(a_3d, b_3d, y, transpose_b)
        else:
            cute_op = _CUTE_SYM_MM_OPS.get(selected) or _load_cute_sym_mm_op(selected)
            if cute_op is None:
                raise NotImplementedError(
                    f"CuTeDSL sym_mm_ kernel for {selected} is not available."
                )
            cute_op(a_3d, b_3d, y, transpose_b)


def sym_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    transpose_b: bool = False,
) -> torch.Tensor:
    """Allocate and return symmetric-output ``a @ b`` (or ``a @ b.mT`` if ``transpose_b``)."""
    M = a.shape[-2]
    out = torch.empty(*a.shape[:-2], M, M, dtype=a.dtype, device=a.device)
    sym_mm_(a, b, out, transpose_b=transpose_b)
    return out
