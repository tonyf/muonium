"""CuTeDSL capability detection, architecture gating, and configuration for ``gram_``."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
from collections.abc import Callable
from functools import lru_cache
from typing import Literal

import torch

ENV_GRAM_BACKEND = "MUONIUM_GRAM_BACKEND"

GramBackendConfig = Literal["auto", "cute", "triton"]
CuteArch = Literal["sm90", "sm100", "sm107"]
ResolvedGramBackend = Literal["triton", "sm90", "sm100", "sm107"]

_CUTE_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def get_configured_backend() -> GramBackendConfig:
    """Read and validate ``MUONIUM_GRAM_BACKEND`` (default ``'auto'``)."""
    raw = os.environ.get(ENV_GRAM_BACKEND, "auto").strip().lower()
    if raw in ("auto", ""):
        return "auto"
    if raw == "cute":
        return "cute"
    if raw == "triton":
        return "triton"
    raise ValueError(
        f"Invalid {ENV_GRAM_BACKEND}={raw!r}; expected one of 'auto', 'cute', or 'triton'."
    )


def get_cute_arch(cc: tuple[int, int] | None) -> CuteArch | None:
    """Map CUDA compute capability to a CuTeDSL kernel target, or ``None``.

    - ``(9, 0)`` -> ``'sm90'`` (Hopper WGMMA + TMA)
    - ``major == 10 and minor >= 7`` -> ``'sm107'`` (Vera Rubin TMEM + tcgen05)
    - ``10 <= major < 12`` -> ``'sm100'`` (Datacenter Blackwell TMEM + tcgen05)
    - Workstation Blackwell (``major >= 12``, e.g. SM120) and SM8x -> ``None``
    """
    if cc is None:
        return None
    major, minor = cc
    if (major, minor) == (9, 0):
        return "sm90"
    if major == 10 and minor >= 7:
        return "sm107"
    if 10 <= major < 12:
        return "sm100"
    return None


@lru_cache(maxsize=1)
def is_cutedsl_available() -> bool:
    """Return ``True`` when both ``cutlass.cute`` and ``tvm_ffi`` are importable."""
    try:
        return (
            importlib.util.find_spec("cutlass.cute") is not None
            and importlib.util.find_spec("tvm_ffi") is not None
        )
    except (ImportError, ValueError, OSError):
        return False


def clear_cute_cache() -> None:
    """Reset cached CuTeDSL capability probe results (intended for testing)."""
    is_cutedsl_available.cache_clear()
    get_num_sms.cache_clear()


def _normalize_cuda_device(device: torch.device | str | int | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, int):
        return torch.device("cuda", device)
    if isinstance(device, str):
        return torch.device(device)
    return device


def get_compute_capability(
    device: torch.device | str | int | None = None,
) -> tuple[int, int] | None:
    """Return ``(major, minor)`` for ``device`` or ``None`` if non-CUDA."""
    dev = _normalize_cuda_device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = 0 if dev.index is None else dev.index
    return torch.cuda.get_device_capability(idx)


@lru_cache(maxsize=16)
def get_num_sms(device_index: int) -> int:
    """Return cached SM multiprocessor count for ``cuda:<device_index>``."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def prefer_triton_gram(arch: ResolvedGramBackend, m: int, k: int, dtype: torch.dtype) -> bool:
    """Keep measured BF16 optimizer regressions on Triton. See benchmark/CUTE.md."""
    if dtype != torch.bfloat16 or k < m:
        return False
    if arch == "sm100":
        return m == 512
    return arch == "sm90" and m in (512, 1024, 2048, 4096, 8192)


def meets_cute_gram_constraints(
    batch: int,
    m: int,
    k: int,
    dtype: torch.dtype,
    *,
    block_m: int = 128,
    block_k: int = 64,
    min_m: int = 1024,
    min_tiles: int = 0,
) -> bool:
    """Check static shape, dtype, 16B TMA alignment, and SM saturation constraints."""
    if dtype not in _CUTE_SUPPORTED_DTYPES:
        return False
    if m < max(min_m, block_m) or k < block_k:
        return False
    if m % 8 != 0 or k % 8 != 0:
        return False
    if min_tiles > 0:
        num_pid_m = (m + block_m - 1) // block_m
        total_tiles = batch * (num_pid_m * (num_pid_m + 1) // 2)
        if total_tiles < min_tiles:
            return False
    return True


def can_use_cute_gram(
    x: torch.Tensor,
    *operands: torch.Tensor,
    block_m: int = 128,
    block_k: int = 64,
    min_m: int = 1024,
    min_tiles: int = 0,
) -> bool:
    """Check whether ``x`` (contiguous 3D ``(B, M, K)`` CUDA tensor) fits CuTeDSL TMA/MMA."""
    if not x.is_cuda or x.ndim != 3 or not x.is_contiguous():
        return False
    # A contiguous slice may start at an element offset. All TMA descriptors
    # promise 16-byte alignment, including the output and the second input.
    if x.data_ptr() % 16:
        return False
    for operand in operands:
        if (
            operand.ndim != 3
            or operand.dtype != x.dtype
            or operand.device != x.device
            or not operand.is_contiguous()
            or operand.data_ptr() % 16
        ):
            return False
    batch, m, k = x.shape
    return meets_cute_gram_constraints(
        batch, m, k, x.dtype, block_m=block_m, block_k=block_k, min_m=min_m, min_tiles=min_tiles
    )


def resolve_gram_backend(
    device: torch.device | str | int | None = None,
    *,
    has_kernel: Callable[[CuteArch], bool] | None = None,
) -> ResolvedGramBackend:
    """Resolve which ``gram_`` backend to run for ``device``."""
    configured = get_configured_backend()
    if configured == "triton":
        return "triton"

    dev = _normalize_cuda_device(device)
    cc = get_compute_capability(dev)
    arch = get_cute_arch(cc)
    if configured == "auto" and arch is None:
        return "triton"
    has_provider = is_cutedsl_available()
    kernel_ok = arch is not None and (has_kernel(arch) if has_kernel is not None else True)

    if configured == "cute":
        if not has_provider:
            raise ImportError(
                f"{ENV_GRAM_BACKEND}='cute' requires nvidia-cutlass-dsl and apache-tvm-ffi."
            )
        if not torch.cuda.is_available() or dev.type != "cuda":
            raise RuntimeError(f"{ENV_GRAM_BACKEND}='cute' requires a CUDA device.")
        if arch is None:
            raise RuntimeError(
                f"{ENV_GRAM_BACKEND}='cute' is unsupported on compute capability {cc}. "
                "CuTeDSL gram_ kernels require Hopper (SM90), Datacenter Blackwell (SM100), "
                "or Vera Rubin (SM107); Workstation Blackwell (SM120+) uses Triton/cuBLAS."
            )
        if not kernel_ok:
            raise RuntimeError(f"No CuTeDSL gram_ kernel registered for architecture {arch}.")
        return arch

    if dev.type == "cuda" and has_provider and arch is not None and kernel_ok:
        return arch
    return "triton"


def cute_status(device: torch.device | str | int | None = None) -> dict[str, object]:
    """Return a structured diagnostic dict describing CuTeDSL runtime & backend selection."""
    gram_mod = importlib.import_module("muonium.kernels.gram")

    configured = get_configured_backend()
    available = is_cutedsl_available()
    cutlass_version: str | None = None
    if available:
        try:
            cutlass_version = importlib.metadata.version("nvidia-cutlass-dsl")
        except importlib.metadata.PackageNotFoundError:
            cutlass_version = None

    cuda_ok = torch.cuda.is_available()
    dev = _normalize_cuda_device(device)
    cc = get_compute_capability(dev) if cuda_ok else None
    arch = get_cute_arch(cc)
    try:
        resolved: str = resolve_gram_backend(dev, has_kernel=gram_mod._has_cute_gram_kernel)
    except Exception as exc:
        resolved = f"error:{type(exc).__name__}"

    return {
        "configured_backend": configured,
        "cutedsl_available": available,
        "cutlass_version": cutlass_version,
        "cuda_available": cuda_ok,
        "compute_capability": cc,
        "cute_arch": arch,
        "resolved_backend": resolved,
        "num_sms": get_num_sms(0 if dev.index is None else dev.index)
        if cuda_ok and dev.type == "cuda"
        else 0,
    }
