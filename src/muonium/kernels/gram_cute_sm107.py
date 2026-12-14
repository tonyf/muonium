"""Vera Rubin (SM107) CuTeDSL ``tcgen05`` + TMEM persistent Gram and sym_mm kernels.

Notes on CUTLASS 4.9 SM107 capabilities:
- Uses Rubin's expanded SMEM (328 KB -> 8 AB stages) and TMEM (576 cols -> 4 acc stages on 128x128).
- ``cutlass.utils.rubin_helpers.make_trivial_tiled_mma`` for BF16/FP16 (``MmaF16BF16Op``) does not yet
  expose early-A ``CollectorOp`` parameters (only ``SM107MmaFP8Op`` supports collector ops in 4.9).
"""

from __future__ import annotations

from collections.abc import Callable

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode
import cutlass.utils.rubin_helpers as rh
from cutlass.tensor_utils import LayoutEnum
import torch

from ._cute import can_use_cute_gram, get_configured_backend, get_num_sms
from ._cute_common import (
    make_gram_3d_views,
    make_gram_fake_tensors,
    make_sym_mm_3d_views,
    make_sym_mm_fake_tensors,
    register_cute_op,
    torch_to_cutlass_dtype,
)
from .gram import _gram_op
from .gram_cute_sm100 import GramSm100Kernel, _select_sm100_config
from .sym_mm import _sym_mm_op, _symmetrize_cute_diagonal

_RUBIN_NUM_AB_STAGE = 8
_RUBIN_NUM_ACC_STAGE_1CTA = 4
_RUBIN_NUM_ACC_STAGE_2CTA = 2


class GramSm107Kernel(GramSm100Kernel):
    """Vera Rubin SM107 persistent ``Gram`` / ``sym_mm`` kernel with 8-stage AB & 4-stage TMEM."""

    def __init__(
        self,
        ab_dtype: type[cutlass.Numeric],
        polynomial: bool,
        use_2cta: bool,
        cluster_shape_mnk: tuple[int, int, int] | None = None,
        *,
        is_sym_mm: bool = False,
        transpose_b: bool = True,
    ) -> None:
        num_acc_stage = (
            _RUBIN_NUM_ACC_STAGE_2CTA if use_2cta else _RUBIN_NUM_ACC_STAGE_1CTA
        )
        super().__init__(
            ab_dtype,
            polynomial,
            use_2cta,
            cluster_shape_mnk,
            num_ab_stage=_RUBIN_NUM_AB_STAGE,
            num_acc_stage=num_acc_stage,
            is_sym_mm=is_sym_mm,
            transpose_b=transpose_b,
        )

    def _make_tiled_mma(self, b_major: OperandMajorMode) -> cute.TiledMma:
        return rh.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            OperandMajorMode.K,
            b_major,
            self.acc_dtype,
            self.cta_group,
            (*self.mma_tiler_mnk[:2], 16),
        )

    def _compute_epi_tile(self, tiled_mma: cute.TiledMma):
        return rh.compute_epilogue_tile_shape(
            tiled_mma.op,  # type: ignore[arg-type]
            self.mma_tiler_mnk,
            self.use_2cta,
            LayoutEnum.COL_MAJOR,
            self.c_dtype,
        )


_COMPILED_SM107: dict[
    tuple[torch.dtype, bool, bool, tuple[int, int, int]], Callable[..., None]
] = {}
_COMPILED_SYM_MM_SM107: dict[
    tuple[torch.dtype, bool, bool, tuple[int, int, int]], Callable[..., None]
] = {}


def compile_gram_sm107(
    dtype: torch.dtype,
    polynomial: bool,
    use_2cta: bool,
    cluster_shape: tuple[int, int, int] | None = None,
) -> Callable[..., None]:
    """Compile and cache the TVM-FFI Vera Rubin SM107 ``gram_`` kernel."""
    if cluster_shape is None:
        cluster_shape = (2, 1, 1) if use_2cta else (1, 1, 1)
    key = (dtype, polynomial, use_2cta, cluster_shape)
    cached = _COMPILED_SM107.get(key)
    if cached is not None:
        return cached

    cutlass_dtype = torch_to_cutlass_dtype(dtype)
    kernel_obj = GramSm107Kernel(
        cutlass_dtype, polynomial, use_2cta, cluster_shape, is_sym_mm=False, transpose_b=True
    )
    x_fake, y_u_fake, y_l_fake, stream_fake = make_gram_fake_tensors(cutlass_dtype)
    compiled = cute.compile(
        kernel_obj,
        x_fake,
        x_fake,
        y_u_fake,
        y_l_fake,
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Int32(148),
        stream_fake,
        options="--enable-tvm-ffi --divmod-semantics=python",
    )
    _COMPILED_SM107[key] = compiled
    return compiled


def compile_sym_mm_sm107(
    dtype: torch.dtype,
    transpose_b: bool,
    use_2cta: bool,
    cluster_shape: tuple[int, int, int] | None = None,
) -> Callable[..., None]:
    """Compile and cache the TVM-FFI Vera Rubin SM107 ``sym_mm_`` kernel."""
    if cluster_shape is None:
        cluster_shape = (2, 1, 1) if use_2cta else (1, 1, 1)
    key = (dtype, transpose_b, use_2cta, cluster_shape)
    cached = _COMPILED_SYM_MM_SM107.get(key)
    if cached is not None:
        return cached

    cutlass_dtype = torch_to_cutlass_dtype(dtype)
    kernel_obj = GramSm107Kernel(
        cutlass_dtype, False, use_2cta, cluster_shape, is_sym_mm=True, transpose_b=transpose_b
    )
    a_fake, b_fake, y_u_fake, y_l_fake, stream_fake = make_sym_mm_fake_tensors(
        cutlass_dtype, transpose_b
    )
    compiled = cute.compile(
        kernel_obj,
        a_fake,
        b_fake,
        y_u_fake,
        y_l_fake,
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Int32(148),
        stream_fake,
        options="--enable-tvm-ffi --divmod-semantics=python",
    )
    _COMPILED_SYM_MM_SM107[key] = compiled
    return compiled


def _gram_cute_impl(
    x: torch.Tensor,
    y: torch.Tensor,
    linear: float,
    quadratic: float,
    polynomial: bool,
) -> None:
    dev_idx = 0 if x.device.index is None else x.device.index
    num_sms = get_num_sms(dev_idx)
    min_tiles = 0 if get_configured_backend() == "cute" else num_sms
    if not can_use_cute_gram(x, y, min_tiles=min_tiles):
        _gram_op(x, y, linear, quadratic, polynomial)
        return

    B, M, _K = x.shape
    use_2cta, cluster_shape = _select_sm100_config(B, M, num_sms)
    fn = compile_gram_sm107(x.dtype, polynomial, use_2cta, cluster_shape)
    x_mkb, y_upper, y_lower = make_gram_3d_views(x, y)
    fn(x_mkb, x_mkb, y_upper, y_lower, float(linear), float(quadratic), num_sms)
    # TVM-FFI writes through a raw pointer, outside PyTorch's in-place ops.
    torch.autograd.graph.increment_version(y)


_gram_cute_op = register_cute_op("gram_cute_sm107_", _gram_cute_impl)


def _sym_mm_cute_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    transpose_b: bool,
) -> None:
    dev_idx = 0 if a.device.index is None else a.device.index
    num_sms = get_num_sms(dev_idx)
    min_tiles = 0 if get_configured_backend() == "cute" else num_sms
    if not can_use_cute_gram(a, b, y, min_tiles=min_tiles):
        _sym_mm_op(a, b, y, transpose_b)
        return

    B, M, _K = a.shape
    use_2cta, cluster_shape = _select_sm100_config(B, M, num_sms)
    fn = compile_sym_mm_sm107(a.dtype, transpose_b, use_2cta, cluster_shape)
    a_mkb, b_nkb, y_upper, y_lower = make_sym_mm_3d_views(a, b, y, transpose_b)
    fn(a_mkb, b_nkb, y_upper, y_lower, 0.0, 0.0, num_sms)
    if use_2cta:
        _symmetrize_cute_diagonal(y, 256)
    # TVM-FFI writes through a raw pointer, outside PyTorch's in-place ops.
    torch.autograd.graph.increment_version(y)


_sym_mm_cute_op = register_cute_op("sym_mm_cute_sm107_", _sym_mm_cute_impl)
