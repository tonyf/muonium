"""Shared CuTeDSL helpers, tile scheduling, and TVM-FFI fake-tensor builders."""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

_CUTE_LIB = torch.library.Library("muonium", "FRAGMENT")


def register_cute_op(name: str, impl: Callable[..., None]) -> Callable[..., None]:
    """Register an opaque CUDA out-kernel with a lightweight dispatcher entry."""
    schema = torch.library.infer_schema(impl, mutates_args={"y"})
    _CUTE_LIB.define(name + schema)
    _CUTE_LIB.impl(name, impl, "CUDA")
    _CUTE_LIB.impl(name, lambda *args: None, "Meta")
    return getattr(torch.ops.muonium, name).default


_TORCH_TO_CUTLASS_DTYPE: dict[torch.dtype, type[cutlass.Numeric]] = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
}


def torch_to_cutlass_dtype(dtype: torch.dtype) -> type[cutlass.Numeric]:
    """Convert a supported PyTorch floating dtype to its CuTeDSL Numeric type."""
    cutlass_dtype = _TORCH_TO_CUTLASS_DTYPE.get(dtype)
    if cutlass_dtype is None:
        raise ValueError(f"Unsupported CuTeDSL gram dtype: {dtype}")
    return cutlass_dtype


def make_gram_3d_views(
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return zero-copy ``(M, K, B)``, ``(M, M, B)`` upper, and ``(M, M, B)`` mirror views."""
    x_mkb = x.permute(1, 2, 0)
    y_upper = y.permute(1, 2, 0)
    y_lower = y.permute(2, 1, 0)
    return x_mkb, y_upper, y_lower


def make_gram_fake_tensors(dtype: type[cutlass.Numeric]):
    """Build dynamic TVM-FFI fake 3D tensors matching :func:`make_gram_3d_views`."""
    m = cute.sym_int32(divisibility=8)
    k = cute.sym_int32(divisibility=8)
    b = cute.sym_int32()
    x_fake = cute.runtime.make_fake_tensor(
        dtype, (m, k, b), stride=(k, 1, m * k), assumed_align=16
    )
    y_upper_fake = cute.runtime.make_fake_tensor(
        dtype, (m, m, b), stride=(m, 1, m * m), assumed_align=16
    )
    y_lower_fake = cute.runtime.make_fake_tensor(
        dtype, (m, m, b), stride=(1, m, m * m), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return x_fake, y_upper_fake, y_lower_fake, stream_fake


def make_sym_mm_3d_views(
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    transpose_b: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return zero-copy ``(M, K, B)`` operands and mirrored ``(M, M, B)`` output views."""
    a_mkb = a.permute(1, 2, 0)
    b_nkb = b.permute(1, 2, 0) if transpose_b else b.permute(2, 1, 0)
    y_upper = y.permute(1, 2, 0)
    y_lower = y.permute(2, 1, 0)
    return a_mkb, b_nkb, y_upper, y_lower


def make_sym_mm_fake_tensors(dtype: type[cutlass.Numeric], transpose_b: bool):
    """Build dynamic TVM-FFI fake 3D tensors matching :func:`make_sym_mm_3d_views`."""
    m = cute.sym_int32(divisibility=8)
    k = cute.sym_int32(divisibility=8)
    b = cute.sym_int32()
    a_fake = cute.runtime.make_fake_tensor(
        dtype, (m, k, b), stride=(k, 1, m * k), assumed_align=16
    )
    b_stride = (k, 1, m * k) if transpose_b else (1, m, k * m)
    b_fake = cute.runtime.make_fake_tensor(
        dtype, (m, k, b), stride=b_stride, assumed_align=16
    )
    y_upper_fake = cute.runtime.make_fake_tensor(
        dtype, (m, m, b), stride=(m, 1, m * m), assumed_align=16
    )
    y_lower_fake = cute.runtime.make_fake_tensor(
        dtype, (m, m, b), stride=(1, m, m * m), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return a_fake, b_fake, y_upper_fake, y_lower_fake, stream_fake


@cute.jit
def contiguous_work_range(
    worker_id: cutlass.Int32,
    num_workers: cutlass.Int32,
    total_work: cutlass.Int32,
):
    """Partition ``[0, total_work)`` contiguously and evenly across ``num_workers``."""
    base = total_work // num_workers
    rem = total_work % num_workers
    start = cutlass.Int32(0)
    end = cutlass.Int32(0)
    if worker_id < rem:
        start = worker_id * (base + 1)
        end = start + base + 1
    else:
        start = rem * (base + 1) + (worker_id - rem) * base
        end = start + base
    return start, end


@cute.jit
def _tri_tile_coords_linear(
    tile_id: cutlass.Int32,
    num_pid_m: cutlass.Int32,
    tri_tiles: cutlass.Int32,
):
    """Map linear tile index to closed-form upper-triangular ``(pid_b, pid_m, pid_n)``."""
    pid_b = tile_id // tri_tiles
    rem = tile_id % tri_tiles
    inv_pid = tri_tiles - 1 - rem
    discriminant = cutlass.Float32(8.0) * cutlass.Float32(inv_pid) + cutlass.Float32(1.0)
    k_idx = cutlass.Int32(
        cute.math.floor(
            (cute.math.sqrt(discriminant) - cutlass.Float32(1.0)) * cutlass.Float32(0.5)
        )
    )
    tri = k_idx * (k_idx + 1) // 2
    if tri > inv_pid:
        k_idx = k_idx - 1
    tri = k_idx * (k_idx + 1) // 2
    if tri + k_idx + 1 <= inv_pid:
        k_idx = k_idx + 1
    tri = k_idx * (k_idx + 1) // 2
    pid_m = num_pid_m - 1 - k_idx
    pid_n = num_pid_m - 1 - (inv_pid - tri)
    return pid_b, pid_m, pid_n


@cute.jit
def _tri_tile_coords_swizzled(
    tile_id: cutlass.Int32,
    num_pid_m: cutlass.Int32,
    tri_tiles: cutlass.Int32,
    group_size: cutlass.Constexpr[int],
):
    """Map linear tile index to L2-swizzled upper-triangular ``(pid_b, pid_m, pid_n)``."""
    # Swizzling only permutes tiles within a strip, so the ordinary
    # triangular inverse identifies its first row without a linear scan.
    pid_b, row, _ = _tri_tile_coords_linear(tile_id, num_pid_m, tri_tiles)
    r0 = row // group_size * group_size
    remaining = num_pid_m - r0
    rem = tile_id % tri_tiles - (tri_tiles - remaining * (remaining + 1) // 2)
    h = remaining
    if group_size < h:
        h = cutlass.Int32(group_size)
    diag_tiles = h * (h + 1) // 2
    pid_m = cutlass.Int32(0)
    pid_n = cutlass.Int32(0)
    if rem < diag_tiles:
        _, lm, ln = _tri_tile_coords_linear(rem, h, diag_tiles)
        pid_m = r0 + lm
        pid_n = r0 + ln
    else:
        # The final short strip has no rectangular part.
        rect_id = rem - diag_tiles
        pid_m = r0 + (rect_id % group_size)
        pid_n = r0 + group_size + (rect_id // group_size)
    return pid_b, pid_m, pid_n


@cute.jit
def tri_tile_coords(
    tile_id: cutlass.Int32,
    num_pid_m: cutlass.Int32,
    tri_tiles: cutlass.Int32,
    group_size: cutlass.Constexpr[int],
):
    """Dispatch between linear and L2-swizzled upper-triangular tile coordinates."""
    if cutlass.const_expr(group_size <= 1):
        return _tri_tile_coords_linear(tile_id, num_pid_m, tri_tiles)
    return _tri_tile_coords_swizzled(tile_id, num_pid_m, tri_tiles, group_size)


@cute.kernel
def _eval_tri_coords_kernel(
    out_mnb: cute.Tensor,
    tri_m: cutlass.Int32,
    tri_tiles: cutlass.Int32,
    total_tiles: cutlass.Int32,
    group_size: cutlass.Constexpr[int],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdimx, _, _ = cute.arch.block_dim()
    tid = bidx * bdimx + tidx
    if tid < total_tiles:
        pid_b, pid_m, pid_n = tri_tile_coords(tid, tri_m, tri_tiles, group_size)
        out_mnb[tid, 0] = pid_b
        out_mnb[tid, 1] = pid_m
        out_mnb[tid, 2] = pid_n


@cute.jit
def _eval_tri_coords_host(
    out_mnb: cute.Tensor,
    tri_m: cutlass.Int32,
    tri_tiles: cutlass.Int32,
    total_tiles: cutlass.Int32,
    group_size: cutlass.Constexpr[int],
    stream: cuda.CUstream,
):
    grid_x = (total_tiles + 127) // 128
    _eval_tri_coords_kernel(out_mnb, tri_m, tri_tiles, total_tiles, group_size).launch(
        grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream
    )


_TRI_COORDS_EVAL_CACHE: dict[int, Callable[..., None]] = {}


def eval_tri_tile_coords_gpu(
    batch: int,
    tri_m: int,
    group_size: int,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Evaluate :func:`tri_tile_coords` on GPU for testing upper-triangular bijections."""
    tri_tiles = tri_m * (tri_m + 1) // 2
    total_tiles = batch * tri_tiles
    fn = _TRI_COORDS_EVAL_CACHE.get(group_size)
    if fn is None:
        n_sym = cute.sym_int32()
        out_fake = cute.runtime.make_fake_tensor(
            cutlass.Int32, (n_sym, 3), stride=(3, 1), assumed_align=4
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _eval_tri_coords_host,
            out_fake,
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            group_size,
            stream_fake,
            options="--enable-tvm-ffi --divmod-semantics=python",
        )
        _TRI_COORDS_EVAL_CACHE[group_size] = fn
    out = torch.empty((total_tiles, 3), device=device, dtype=torch.int32)
    fn(out, tri_m, tri_tiles, total_tiles)  # type: ignore[operator]
    torch.cuda.synchronize()
    return out


@cute.kernel
def _eval_contiguous_range_kernel(
    out_ranges: cute.Tensor,
    num_workers: cutlass.Int32,
    total_work: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdimx, _, _ = cute.arch.block_dim()
    wid = bidx * bdimx + tidx
    if wid < num_workers:
        start, end = contiguous_work_range(wid, num_workers, total_work)
        out_ranges[wid, 0] = start
        out_ranges[wid, 1] = end


@cute.jit
def _eval_contiguous_range_host(
    out_ranges: cute.Tensor,
    num_workers: cutlass.Int32,
    total_work: cutlass.Int32,
    stream: cuda.CUstream,
):
    grid_x = (num_workers + 127) // 128
    _eval_contiguous_range_kernel(out_ranges, num_workers, total_work).launch(
        grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream
    )


_CONTIG_RANGE_EVAL_FN: Callable[..., None] | None = None


def eval_contiguous_work_range_gpu(
    num_workers: int,
    total_work: int,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Evaluate :func:`contiguous_work_range` on GPU for partition verification."""
    global _CONTIG_RANGE_EVAL_FN
    if _CONTIG_RANGE_EVAL_FN is None:
        w_sym = cute.sym_int32()
        out_fake = cute.runtime.make_fake_tensor(
            cutlass.Int32, (w_sym, 2), stride=(2, 1), assumed_align=4
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        _CONTIG_RANGE_EVAL_FN = cute.compile(
            _eval_contiguous_range_host,
            out_fake,
            cutlass.Int32(0),
            cutlass.Int32(0),
            stream_fake,
            options="--enable-tvm-ffi --divmod-semantics=python",
        )
    out = torch.empty((num_workers, 2), device=device, dtype=torch.int32)
    _CONTIG_RANGE_EVAL_FN(out, num_workers, total_work)  # type: ignore[operator]
    torch.cuda.synchronize()
    return out
