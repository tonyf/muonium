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
    prefer_triton_gram,
    resolve_gram_backend,
)


def get_autotune_config() -> list[triton.Config]:
    return [
        triton.Config(
            {"BLOCK_SIZE_M": blk_m, "BLOCK_SIZE_K": blk_k},
            num_stages=n_stages,
            num_warps=n_warps,
        )
        for blk_m in [32, 64, 128]
        for blk_k in [32, 64]
        for n_stages in [3, 4, 5]
        for n_warps in [4, 8]
    ]


@triton.autotune(
    configs=get_autotune_config(),
    key=["M", "K", "POLYNOMIAL"],
)
@triton.jit
def gram_nd(
    x,
    y,
    M,
    K,
    stride_xb,
    stride_xm,
    stride_xk,
    stride_yb,
    stride_ym,
    stride_yn,
    linear,
    quadratic,
    POLYNOMIAL: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
) -> None:
    """
    Computes (per batch): y[b] = x[b] @ x[b].T
    where x has shape (B, M, K) and y has shape (B, M, M).

    Launches only upper-triangular blocks (including diagonal) and mirrors them
    into the lower triangle.
    """
    # 2D launch grid:
    pid = tl.program_id(axis=0)  # upper-triangular tile index over (M, M)
    pid_b = tl.program_id(axis=1)  # batch index (flattened leading dims)

    # Move base pointers to this batch
    x = x + pid_b * stride_xb
    y = y + pid_b * stride_yb

    # Map linear pid in [0, T*(T+1)//2) directly to upper-triangular (pid_m, pid_n).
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

    offs_xm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_xn = (pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = x + (offs_xm[:, None] * stride_xm + offs_k[None, :] * stride_xk)
    b_ptrs = x + (offs_xn[:, None] * stride_xm + offs_k[None, :] * stride_xk)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_M), dtype=tl.float32)

    # K loop
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # mask only on K (M handled via %M wrap + store mask)
        k_remaining = K - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)

        # b^T via permute
        acc = tl.dot(a, tl.permute(b, (1, 0)), acc)

        a_ptrs += BLOCK_SIZE_K * stride_xk
        b_ptrs += BLOCK_SIZE_K * stride_xk

    c = acc.to(x.dtype.element_ty)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    c_ptrs = y + stride_ym * offs_cm[:, None] + stride_yn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    if POLYNOMIAL:
        # Here x is the symmetric Gram matrix. Apply the polynomial once,
        # then mirror the finished tile. Retain the Gram output dtype boundary.
        residual = tl.load(
            x + stride_xm * offs_cm[:, None] + stride_xk * offs_cn[None, :],
            mask=c_mask,
            other=0,
        ).to(tl.float32)
        scaled = quadratic.to(tl.float32) * c.to(tl.float32)
        c = tl.fma(residual, linear.to(tl.float32), scaled).to(x.dtype.element_ty)
    tl.store(c_ptrs, c, mask=c_mask)

    # transpose+copy to lower triangle block
    if pid_m < pid_n:
        ct_ptrs = y + stride_ym * offs_cn[:, None] + stride_yn * offs_cm[None, :]
        ct_mask = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
        tl.store(ct_ptrs, tl.permute(c, (1, 0)), mask=ct_mask)


@triton_op("muonium::gram_", mutates_args={"y"})
def _gram_op(
    x: torch.Tensor,
    y: torch.Tensor,
    linear: float,
    quadratic: float,
    polynomial: bool,
) -> None:
    M, K = x.shape[-2], x.shape[-1]
    B = x.shape[0]

    def grid(META):
        num_pid_m = triton.cdiv(M, META["BLOCK_SIZE_M"])
        return (num_pid_m * (num_pid_m + 1) // 2, B)

    wrap_triton(gram_nd)[grid](
        x,
        y,
        M,
        K,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        y.stride(0),
        y.stride(1),
        y.stride(2),
        linear,
        quadratic,
        POLYNOMIAL=polynomial,
    )


_CUTE_GRAM_MODULES: dict[CuteArch, str] = {
    "sm90": "muonium.kernels.gram_cute_sm90",
    "sm100": "muonium.kernels.gram_cute_sm100",
    "sm107": "muonium.kernels.gram_cute_sm107",
}
_CUTE_GRAM_OPS: dict[
    CuteArch, Callable[[torch.Tensor, torch.Tensor, float, float, bool], None]
] = {}


def _has_cute_gram_kernel(arch: CuteArch) -> bool:
    if arch in _CUTE_GRAM_OPS:
        return True
    module_name = _CUTE_GRAM_MODULES.get(arch)
    if module_name is None:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, OSError):
        return False


def _load_cute_gram_op(
    arch: CuteArch,
) -> Callable[[torch.Tensor, torch.Tensor, float, float, bool], None] | None:
    cached = _CUTE_GRAM_OPS.get(arch)
    if cached is not None:
        return cached
    module_name = _CUTE_GRAM_MODULES.get(arch)
    if module_name is None:
        return None
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return None
        raise
    op = getattr(mod, "_gram_cute_op", None)
    if op is not None:
        _CUTE_GRAM_OPS[arch] = op
    return op


@torch.compiler.assume_constant_result
def _select_gram_backend(
    device_index: int | None, is_cuda: bool
) -> tuple[ResolvedGramBackend, GramBackendConfig, int]:
    if not is_cuda:
        device = torch.device("cpu")
    elif device_index is None:
        device = torch.device("cuda")
    else:
        device = torch.device("cuda", device_index)
    selected = resolve_gram_backend(device, has_kernel=_has_cute_gram_kernel)
    configured = get_configured_backend()
    num_sms = 0
    if selected != "triton":
        # Pre-load at trace time outside symbolic tracing so gram_() avoids graph breaks.
        _load_cute_gram_op(selected)
        if configured == "auto" and is_cuda:
            num_sms = get_num_sms(0 if device_index is None else device_index)
    return selected, configured, num_sms


def _validate_gram_inputs(
    d_in: torch.Tensor,
    d_out: torch.Tensor,
    polynomial: tuple[float, float] | None,
) -> tuple[int, int]:
    assert d_in.is_cuda and d_out.is_cuda
    assert d_in.device == d_out.device
    assert d_in.dtype == d_out.dtype
    assert d_in.ndim >= 2 and d_out.ndim >= 2
    assert d_in.shape[:-2] == d_out.shape[:-2]
    M, K = d_in.shape[-2], d_in.shape[-1]
    assert d_out.shape[-2:] == (M, M)
    if polynomial is not None:
        assert M == K
    return M, K


def gram_(
    d_in: torch.Tensor,
    d_out: torch.Tensor,
    *,
    polynomial: tuple[float, float] | None = None,
) -> None:
    """
    d_in:  (..., M, K)
    d_out: (..., M, M)
    For symmetric square input A, polynomial=(b, c) computes b*A + c*(A @ A.T).
    """
    M, K = _validate_gram_inputs(d_in, d_out, polynomial)

    selected, configured, num_sms = _select_gram_backend(d_in.device.index, d_in.is_cuda)
    if (
        selected != "triton"
        and configured == "auto"
        and isinstance(M, int)
        and isinstance(K, int)
        and prefer_triton_gram(selected, M, K, d_in.dtype)
    ):
        selected = "triton"
    use_cublas_small = (
        configured == "auto"
        and selected != "triton"
        # baddbmm would skip the low-precision Gram rounding boundary.
        and polynomial is None
        and d_in.dtype in (torch.bfloat16, torch.float16)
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
        and all(isinstance(dim, int) for dim in d_in.shape[:-2])
    ):
        batch = 1 if d_in.ndim == 2 else math.prod(d_in.shape[:-2])
        if not meets_cute_gram_constraints(
            batch, M, K, d_in.dtype, min_m=1024, min_tiles=num_sms
        ):
            selected = "triton"

    # We need a view as (B, M, K) and (B, M, M). Output must be viewable (no copies).
    # Input we can safely make contiguous (if it was transposed etc).
    x = d_in.contiguous().view(-1, M, K)

    # For correctness, don't allow reshape() to silently copy the output.
    assert d_out.is_contiguous(), (
        "d_out must be contiguous "
        "(or you must write into a contiguous temp and copy_ back)"
    )
    y = d_out.view(-1, M, M)

    linear, quadratic = polynomial if polynomial is not None else (0.0, 0.0)
    with torch.cuda.device(d_in.device.index):
        if use_cublas_small:
            torch.bmm(x, x.mT, out=y)
        elif selected == "triton":
            _gram_op(x, y, float(linear), float(quadratic), polynomial is not None)
        else:
            cute_op = _CUTE_GRAM_OPS.get(selected) or _load_cute_gram_op(selected)
            if cute_op is None:
                raise NotImplementedError(
                    f"CuTeDSL gram_ kernel for {selected} is not available."
                )
            cute_op(x, y, float(linear), float(quadratic), polynomial is not None)


def gram(d_in: torch.Tensor) -> torch.Tensor:
    """
    Returns y = d_in @ d_in^T over the last 2 dims.
    d_in: (..., M, K) -> y: (..., M, M)
    """
    assert d_in.ndim >= 2
    M = d_in.size(-2)
    out_shape = (*d_in.shape[:-2], M, M)
    d_out = torch.empty(out_shape, device=d_in.device, dtype=d_in.dtype)
    gram_(d_in, d_out)
    return d_out
