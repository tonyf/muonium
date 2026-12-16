"""Blackwell (SM100) CuTeDSL ``tcgen05`` + TMEM persistent Gram and sym_mm kernels."""

from __future__ import annotations

import os
from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as bh
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.memory import SmemAllocator, TmemAllocator
from cutlass.tensor_utils import LayoutEnum

from ._cute import can_use_cute_gram, get_configured_backend, get_num_sms
from ._cute_common import (
    contiguous_work_range,
    make_gram_3d_views,
    make_gram_fake_tensors,
    make_sym_mm_3d_views,
    make_sym_mm_fake_tensors,
    register_cute_op,
    torch_to_cutlass_dtype,
    tri_tile_coords,
)
from .gram import _gram_op
from .sym_mm import _sym_mm_op, _symmetrize_cute_diagonal

ENV_SM100_TILE = "MUONIUM_SM100_TILE"
# Explicit tile/cluster combinations for independent measurements on SM100/107.
SM100_CONFIGS = {
    "128-1x1": (False, (1, 1, 1)),
    "128-2x2": (False, (2, 2, 1)),
    "256-2x1": (True, (2, 1, 1)),
    "256-4x2": (True, (4, 2, 1)),
}

_NUM_AB_STAGE_1CTA = 6
_NUM_AB_STAGE_2CTA = 5
_NUM_ACC_STAGE = 2
_EPI_STAGE = 2
_EPI_THREADS = 128
_MMA_WARP_ID = 4
_TMA_WARP_ID = 5
_TOTAL_THREADS = 192


def _unnest_first_mode(tensor: cute.Tensor) -> cute.Tensor:
    """Flatten ``((M, N), *rest)`` partitioned by ``tiled_mma`` to ``(M, N, *rest)``."""
    s0, s1 = tensor.shape[0][0], tensor.shape[0][1]
    d0, d1 = tensor.stride[0][0], tensor.stride[0][1]
    rest_shape = tuple(tensor.shape[1:])
    rest_stride = tuple(tensor.stride[1:])
    return cute.make_tensor(
        tensor.iterator,
        cute.make_layout((s0, s1, *rest_shape), stride=(d0, d1, *rest_stride)),
    )


class GramSm100Kernel:
    """Warp-specialized SM100 ``tcgen05`` + TMEM + cluster TMA multicast Gram/sym_mm kernel."""

    def __init__(
        self,
        ab_dtype: type[cutlass.Numeric],
        polynomial: bool,
        use_2cta: bool,
        cluster_shape_mnk: tuple[int, int, int] | None = None,
        *,
        num_ab_stage: int | None = None,
        num_acc_stage: int | None = None,
        is_sym_mm: bool = False,
        transpose_b: bool = True,
    ) -> None:
        self.ab_dtype = ab_dtype
        self.acc_dtype = cutlass.Float32
        self.c_dtype = ab_dtype
        self.polynomial = polynomial and (not is_sym_mm)
        self.use_2cta = use_2cta
        self.is_sym_mm = is_sym_mm
        self.transpose_b = True if not is_sym_mm else transpose_b
        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta else tcgen05.CtaGroup.ONE
        self.mma_tiler_mnk = (256, 256, 64) if use_2cta else (128, 128, 64)
        if cluster_shape_mnk is None:
            cluster_shape_mnk = (2, 1, 1) if use_2cta else (1, 1, 1)
        cta_group_cnt = 2 if use_2cta else 1
        cm, cn, ck = cluster_shape_mnk
        if ck != 1 or cm % cta_group_cnt != 0 or (cm // cta_group_cnt) != cn:
            raise ValueError(
                f"Expected square macro-tile cluster_shape_mnk for use_2cta={use_2cta}, "
                f"got {cluster_shape_mnk}"
            )
        self.cluster_shape_mnk = cluster_shape_mnk
        if num_ab_stage is None:
            num_ab_stage = _NUM_AB_STAGE_2CTA if use_2cta else _NUM_AB_STAGE_1CTA
        # A single CTA can transpose the entire diagonal locally. Trade one
        # operand stage for a padded square tile; paired CTAs share neither.
        self.fuse_diagonal = is_sym_mm and not use_2cta
        self.num_ab_stage = num_ab_stage - int(self.fuse_diagonal)
        self.num_acc_stage = _NUM_ACC_STAGE if num_acc_stage is None else num_acc_stage
        self.epi_stage = _EPI_STAGE

    def _make_tiled_mma(self, b_major: OperandMajorMode) -> cute.TiledMma:
        return bh.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            OperandMajorMode.K,
            b_major,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mnk[:2],
        )

    def _compute_epi_tile(self, tiled_mma: cute.TiledMma):
        del tiled_mma
        return bh.compute_epilogue_tile_shape(
            self.mma_tiler_mnk, self.use_2cta, LayoutEnum.COL_MAJOR, self.c_dtype
        )

    @cute.jit
    def __call__(
        self,
        a_mkb: cute.Tensor,
        b_nkb: cute.Tensor,
        y_upper: cute.Tensor,
        y_lower: cute.Tensor,
        linear: cutlass.Float32,
        quadratic: cutlass.Float32,
        num_sms: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        tile_m = self.mma_tiler_mnk[0]
        cm, cn, _ = self.cluster_shape_mnk
        cta_group_cnt = 2 if cutlass.const_expr(self.use_2cta) else 1
        m_tiles_per_cl = cm // cta_group_cnt
        cluster_ctas = cm * cn

        m_dim = a_mkb.shape[0]
        macro_tile_m = tile_m * m_tiles_per_cl
        macro_m = cute.ceil_div(m_dim, macro_tile_m)
        macro_tri_tiles = macro_m * (macro_m + 1) // 2
        total_clusters = a_mkb.shape[2] * macro_tri_tiles
        max_clusters = num_sms // cluster_ctas
        if max_clusters < 1:
            max_clusters = cutlass.Int32(1)
        num_clusters = total_clusters if total_clusters < max_clusters else max_clusters

        b_major = OperandMajorMode.K if self.transpose_b else OperandMajorMode.MN
        tiled_mma = self._make_tiled_mma(b_major)
        cluster_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma.thr_id.shape,)
        )

        a_smem_layout = bh.make_smem_layout_a(
            tiled_mma, self.mma_tiler_mnk, self.ab_dtype, self.num_ab_stage
        )
        b_smem_layout = bh.make_smem_layout_b(
            tiled_mma, self.mma_tiler_mnk, self.ab_dtype, self.num_ab_stage
        )
        tma_op_a = bh.cluster_shape_to_tma_atom_A(self.cluster_shape_mnk, tiled_mma.thr_id)
        tma_op_b = bh.cluster_shape_to_tma_atom_B(self.cluster_shape_mnk, tiled_mma.thr_id)
        b_src = b_nkb if cutlass.const_expr(self.is_sym_mm) else a_mkb
        tma_a, tma_x_a = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op_a,
            a_mkb,
            cute.slice_(a_smem_layout, (None, None, None, 0)),
            self.mma_tiler_mnk,
            tiled_mma,
            cluster_vmnk.shape,
        )
        tma_b, tma_x_b = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op_b,
            b_src,
            cute.slice_(b_smem_layout, (None, None, None, 0)),
            self.mma_tiler_mnk,
            tiled_mma,
            cluster_vmnk.shape,
        )

        epi_tile = self._compute_epi_tile(tiled_mma)
        epi_smem_u = bh.make_smem_layout_epi(
            self.c_dtype, LayoutEnum.ROW_MAJOR, epi_tile, self.epi_stage
        )
        epi_smem_l = bh.make_smem_layout_epi(
            self.c_dtype, LayoutEnum.COL_MAJOR, epi_tile, self.epi_stage
        )
        tma_c_u, tma_y_u = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            y_upper,
            cute.slice_(epi_smem_u, (None, None, 0)),
            epi_tile,
            1,
        )
        tma_c_l, tma_y_l = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            y_lower,
            cute.slice_(epi_smem_l, (None, None, 0)),
            epi_tile,
            1,
        )
        tma_res, tma_x_res = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            a_mkb,
            cute.slice_(epi_smem_u, (None, None, 0)),
            epi_tile,
            1,
        )

        if num_clusters > 0:
            self.kernel(
                tiled_mma,
                tma_a,
                tma_x_a,
                tma_b,
                tma_x_b,
                tma_c_u,
                tma_y_u,
                tma_c_l,
                tma_y_l,
                tma_res,
                tma_x_res,
                a_smem_layout,
                b_smem_layout,
                epi_smem_u,
                epi_smem_l,
                cluster_vmnk,
                linear,
                quadratic,
                num_clusters,
            ).launch(
                grid=(cm, cn, num_clusters),
                block=(_TOTAL_THREADS, 1, 1),
                cluster=self.cluster_shape_mnk,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA_mkb: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB_nkb: cute.Tensor,
        tma_c_u: cute.CopyAtom,
        mC_u_mnb: cute.Tensor,
        tma_c_l: cute.CopyAtom,
        mC_l_mnb: cute.Tensor,
        tma_res: cute.CopyAtom,
        mRes_mnb: cute.Tensor,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        epi_smem_u: cute.ComposedLayout,
        epi_smem_l: cute.ComposedLayout,
        cluster_vmnk: cute.Layout,
        linear: cutlass.Float32,
        quadratic: cutlass.Float32,
        num_clusters: cutlass.Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord_vmnk = cluster_vmnk.get_flat_coord(cta_rank_in_cluster)
        v_in_cl = cta_coord_vmnk[0]
        m_in_cl = cta_coord_vmnk[1]
        n_in_cl = cta_coord_vmnk[2]

        if warp_idx == _TMA_WARP_ID:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
            cpasync.prefetch_descriptor(tma_c_u)
            cpasync.prefetch_descriptor(tma_c_l)
            if cutlass.const_expr(self.polynomial):
                cpasync.prefetch_descriptor(tma_res)

        smem = SmemAllocator()
        ab_stages = self.num_ab_stage
        acc_stages = self.num_acc_stage
        epi_stages = self.epi_stage

        @cute.struct
        class SharedStorage:
            ab_bars: cute.struct.MemRange[cutlass.Int64, ab_stages * 2]
            acc_bars: cute.struct.MemRange[cutlass.Int64, acc_stages * 2]
            bar_res: cute.struct.MemRange[cutlass.Int64, epi_stages]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(a_smem_layout)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(b_smem_layout)], 1024
            ]
            sC_u: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(epi_smem_u)], 1024
            ]
            sC_l: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(epi_smem_l)], 1024
            ]

        storage = smem.allocate(SharedStorage)
        if cutlass.const_expr(self.fuse_diagonal):
            diag = smem.allocate_tensor(
                self.c_dtype, cute.make_layout((128, 128), stride=(132, 1)), byte_alignment=16
            )
            diag_t = cute.make_tensor(
                diag.iterator, cute.make_layout((128, 128), stride=(1, 132))
            )
        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sC_u = storage.sC_u.get_tensor(epi_smem_u.outer, swizzle=epi_smem_u.inner)
        sC_l = storage.sC_l.get_tensor(epi_smem_l.outer, swizzle=epi_smem_l.inner)

        cta_group_cnt = 2 if cutlass.const_expr(self.use_2cta) else 1
        cm, cn, _ = self.cluster_shape_mnk
        m_tiles_per_cl = cm // cta_group_cnt
        n_tiles_per_cl = cn
        num_mcast_a = cn
        num_mcast_b = cm // cta_group_cnt
        has_multicast = (num_mcast_a > 1) or (num_mcast_b > 1)
        mcast_arrive_cnt = num_mcast_a + num_mcast_b - 1
        if cutlass.const_expr(has_multicast):
            mcast_mode_mn = (1 if num_mcast_a > 1 else 0, 1 if num_mcast_b > 1 else 0)
        else:
            mcast_mode_mn = (1, 1)

        tx_a = (
            cute.size_in_bytes(self.ab_dtype, cute.slice_(a_smem_layout, (None, None, None, 0)))
            * cta_group_cnt
        )
        tx_b = (
            cute.size_in_bytes(self.ab_dtype, cute.slice_(b_smem_layout, (None, None, None, 0)))
            * cta_group_cnt
        )

        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_bars.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, mcast_arrive_cnt),
            tx_count=tx_a + tx_b,
            cta_layout_vmnk=cluster_vmnk,
            mcast_mode_mn=mcast_mode_mn,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_bars.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, cta_group_cnt),
            cta_layout_vmnk=cluster_vmnk,
            defer_sync=True,
        )

        epi_tile = self._compute_epi_tile(tiled_mma)
        bytes_epi = cute.size_in_bytes(self.c_dtype, cute.slice_(epi_smem_u, (None, None, 0)))
        if cutlass.const_expr(self.polynomial):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(self.epi_stage):
                        cute.arch.mbarrier_init(storage.bar_res.data_ptr() + i, 1)

        tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=_TOTAL_THREADS)
        tmem_alloc = TmemAllocator(
            barrier_for_retrieve=tmem_alloc_bar,
            allocator_warp_id=_MMA_WARP_ID,
            is_two_cta=self.use_2cta,
        )
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(cta_group_cnt > 1 or has_multicast):
            pipeline.agent_sync(pipeline.Agent.ThreadBlockCluster, is_relaxed=True)
        else:
            cute.arch.barrier()

        acc_shape_staged = tiled_mma.partition_shape_C(
            (*self.mma_tiler_mnk[:2], self.num_acc_stage)
        )
        cta_mma = tiled_mma.get_slice(v_in_cl)
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape_staged)
        num_tmem_cols = bh.get_num_tmem_alloc_cols(tCtAcc_fake)

        tmem_alloc.allocate(num_tmem_cols)
        tmem_alloc.wait_for_alloc()
        tmem_ptr = tmem_alloc.retrieve_ptr(self.acc_dtype)
        tmem_alloc.relinquish_alloc_permit()
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        tile_m = self.mma_tiler_mnk[0]
        m_dim = mA_mkb.shape[0]
        k_dim = mA_mkb.shape[1]
        b_dim = mA_mkb.shape[2]
        tri_m = cute.ceil_div(m_dim, tile_m)
        macro_tile_m = tile_m * m_tiles_per_cl
        macro_m = cute.ceil_div(m_dim, macro_tile_m)
        macro_tri_tiles = macro_m * (macro_m + 1) // 2
        total_clusters = b_dim * macro_tri_tiles
        k_tile_cnt = cute.ceil_div(k_dim, self.mma_tiler_mnk[2])

        tile_start, tile_end = contiguous_work_range(bidz, num_clusters, total_clusters)
        is_leader_cta = v_in_cl == 0
        no_diag_reuse = cutlass.const_expr(has_multicast or self.is_sym_mm)

        if warp_idx == _TMA_WARP_ID:
            gA = cute.local_tile(
                mA_mkb,
                cute.slice_(self.mma_tiler_mnk, (None, 0, None)),
                (None, None, None),
            )
            gB = cute.local_tile(
                mB_nkb,
                cute.slice_(self.mma_tiler_mnk, (0, None, None)),
                (None, None, None),
            )
            cta_gA = cta_mma.partition_A(gA)
            cta_gB = cta_mma.partition_B(gB)
            tAsA, tAgA = cpasync.tma_partition(
                tma_a,
                n_in_cl,
                cute.make_layout(num_mcast_a),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(cta_gA, 0, 3),
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_b,
                m_in_cl,
                cute.make_layout(num_mcast_b),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(cta_gB, 0, 3),
            )
            a_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_vmnk, cta_coord_vmnk, mcast_mode=2
            )
            b_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_vmnk, cta_coord_vmnk, mcast_mode=1
            )

            # CuTe elects a lane inside each TMA or MMA operation. Enter as a full warp.
            ab_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            cluster_tile_id = tile_start
            while cluster_tile_id < tile_end:
                macro_b, macro_m_id, macro_n_id = tri_tile_coords(
                    cluster_tile_id, macro_m, macro_tri_tiles, 4
                )
                pid_b = macro_b
                pid_m = macro_m_id * m_tiles_per_cl + m_in_cl
                pid_n = macro_n_id * n_tiles_per_cl + n_in_cl
                skip_b_load = (pid_m == pid_n) and (not no_diag_reuse)
                for k_idx in cutlass.range(k_tile_cnt, unroll=1):
                    if cutlass.const_expr(not no_diag_reuse):
                        if skip_b_load:
                            ab_pipeline.producer_acquire(ab_state, expected_tx=tx_a)
                            cute.copy(
                                tma_a,
                                tAgA[(None, pid_m, k_idx, pid_b)],
                                tAsA[(None, ab_state.index)],
                                tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_state),
                            )
                        else:
                            ab_pipeline.producer_acquire(ab_state)
                            bar_ptr = ab_pipeline.producer_get_barrier(ab_state)
                            cute.copy(
                                tma_a,
                                tAgA[(None, pid_m, k_idx, pid_b)],
                                tAsA[(None, ab_state.index)],
                                tma_bar_ptr=bar_ptr,
                            )
                            cute.copy(
                                tma_b,
                                tBgB[(None, pid_n, k_idx, pid_b)],
                                tBsB[(None, ab_state.index)],
                                tma_bar_ptr=bar_ptr,
                            )
                    else:
                        ab_pipeline.producer_acquire(ab_state)
                        bar_ptr = ab_pipeline.producer_get_barrier(ab_state)
                        if cutlass.const_expr(num_mcast_a > 1):
                            cute.copy(
                                tma_a,
                                tAgA[(None, pid_m, k_idx, pid_b)],
                                tAsA[(None, ab_state.index)],
                                tma_bar_ptr=bar_ptr,
                                mcast_mask=a_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_a,
                                tAgA[(None, pid_m, k_idx, pid_b)],
                                tAsA[(None, ab_state.index)],
                                tma_bar_ptr=bar_ptr,
                            )
                        if cutlass.const_expr(num_mcast_b > 1):
                            cute.copy(
                                tma_b,
                                tBgB[(None, pid_n, k_idx, pid_b)],
                                tBsB[(None, ab_state.index)],
                                tma_bar_ptr=bar_ptr,
                                mcast_mask=b_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_b,
                                tBgB[(None, pid_n, k_idx, pid_b)],
                                tBsB[(None, ab_state.index)],
                                tma_bar_ptr=bar_ptr,
                            )
                    ab_state.advance()
                cluster_tile_id = cluster_tile_id + 1
            ab_pipeline.producer_tail(ab_state)

        elif warp_idx == _MMA_WARP_ID:
            if is_leader_cta:
                b_major = OperandMajorMode.K if self.transpose_b else OperandMajorMode.MN
                # CuTe elects a lane inside each TMA or MMA operation. Enter as a full warp.
                mma_no_acc = self._make_tiled_mma(b_major)
                mma_no_acc.set(tcgen05.Field.ACCUMULATE, False)
                mma_acc = self._make_tiled_mma(b_major)
                mma_acc.set(tcgen05.Field.ACCUMULATE, True)

                tCrA = mma_acc.make_fragment_A(sA)
                tCrB = mma_acc.make_fragment_B(sB)
                if cutlass.const_expr(not no_diag_reuse):
                    tCrB_diag = mma_acc.make_fragment_B(sA)
                else:
                    tCrB_diag = tCrB
                num_k_blocks = cute.size(tCrA, mode=[2])

                ab_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_ab_stage
                )
                acc_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                cluster_tile_id = tile_start
                while cluster_tile_id < tile_end:
                    _macro_b, macro_m_id, macro_n_id = tri_tile_coords(
                        cluster_tile_id, macro_m, macro_tri_tiles, 4
                    )
                    pid_m = macro_m_id * m_tiles_per_cl + m_in_cl
                    pid_n = macro_n_id * n_tiles_per_cl + n_in_cl
                    skip_b_load = (pid_m == pid_n) and (not no_diag_reuse)
                    issue_mma = (pid_m <= pid_n) and (pid_m < tri_m) and (pid_n < tri_m)
                    acc_pipeline.producer_acquire(acc_state)
                    tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]

                    for k_idx in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipeline.consumer_wait(ab_state)
                        # Multicast peers must still participate in every AB barrier.
                        if issue_mma:
                            if k_idx == 0:
                                for k_block in cutlass.range_constexpr(num_k_blocks):
                                    step_mma = mma_no_acc if k_block == 0 else mma_acc
                                    if skip_b_load:
                                        cute.gemm(
                                            step_mma,
                                            tCtAcc,
                                            tCrA[(None, None, k_block, ab_state.index)],
                                            tCrB_diag[(None, None, k_block, ab_state.index)],
                                            tCtAcc,
                                        )
                                    else:
                                        cute.gemm(
                                            step_mma,
                                            tCtAcc,
                                            tCrA[(None, None, k_block, ab_state.index)],
                                            tCrB[(None, None, k_block, ab_state.index)],
                                            tCtAcc,
                                        )
                            else:
                                for k_block in cutlass.range_constexpr(num_k_blocks):
                                    if skip_b_load:
                                        cute.gemm(
                                            mma_acc,
                                            tCtAcc,
                                            tCrA[(None, None, k_block, ab_state.index)],
                                            tCrB_diag[(None, None, k_block, ab_state.index)],
                                            tCtAcc,
                                        )
                                    else:
                                        cute.gemm(
                                            mma_acc,
                                            tCtAcc,
                                            tCrA[(None, None, k_block, ab_state.index)],
                                            tCrB[(None, None, k_block, ab_state.index)],
                                            tCtAcc,
                                        )
                        ab_pipeline.consumer_release(ab_state)
                        ab_state.advance()

                    acc_pipeline.producer_commit(acc_state)
                    acc_state.advance()
                    cluster_tile_id = cluster_tile_id + 1
                acc_pipeline.producer_tail(acc_state)

        else:
            epi_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=_EPI_THREADS)
            tma_store_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.epi_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _EPI_THREADS),
            )
            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )

            tCtAcc_tile_staged = _unnest_first_mode(tCtAcc_base[(None, 0, 0, None)])
            tAcc_epi = cute.flat_divide(tCtAcc_tile_staged, epi_tile)
            tmem_load_op = bh.get_tmem_load_op(
                self.mma_tiler_mnk,
                LayoutEnum.COL_MAJOR,
                self.c_dtype,
                self.acc_dtype,
                epi_tile,
                self.use_2cta,
            )
            tiled_t2r = tcgen05.make_tmem_copy(
                tmem_load_op, tAcc_epi[(None, None, 0, 0, 0)]
            )
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_tAcc_all = cute.group_modes(thr_t2r.partition_S(tAcc_epi), 3, 5)

            gC_u = cute.local_tile(mC_u_mnb, self.mma_tiler_mnk[:2], (None, None, None))
            gC_l = cute.local_tile(mC_l_mnb, self.mma_tiler_mnk[:2], (None, None, None))
            tCgC_u = _unnest_first_mode(
                cta_mma.partition_C(gC_u)[(None, 0, 0, None, None, None)]
            )
            tCgC_l = _unnest_first_mode(
                cta_mma.partition_C(gC_l)[(None, 0, 0, None, None, None)]
            )
            tCgC_u_epi = cute.flat_divide(tCgC_u, epi_tile)
            tCgC_l_epi = cute.flat_divide(tCgC_l, epi_tile)

            tTR_gC_u_dummy = thr_t2r.partition_D(tCgC_u_epi)
            tTR_rAcc = cute.make_rmem_tensor(
                tTR_gC_u_dummy[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
            )
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tTR_rRes = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)

            smem_op_u = bh.get_smem_store_op(
                LayoutEnum.ROW_MAJOR, self.c_dtype, self.acc_dtype, tiled_t2r
            )
            smem_op_l = bh.get_smem_store_op(
                LayoutEnum.COL_MAJOR, self.c_dtype, self.acc_dtype, tiled_t2r
            )
            tiled_r2s_u = cute.make_tiled_copy_D(smem_op_u, tiled_t2r)
            tiled_r2s_l = cute.make_tiled_copy_D(smem_op_l, tiled_t2r)
            thr_r2s_u = tiled_r2s_u.get_slice(tidx)
            thr_r2s_l = tiled_r2s_l.get_slice(tidx)
            tRS_sC_u = thr_r2s_u.partition_D(sC_u)
            tRS_sC_l = thr_r2s_l.partition_D(sC_l)
            tRS_rC_u = tiled_r2s_u.retile(tTR_rC)
            tRS_rC_l = tiled_r2s_l.retile(tTR_rC)
            # Load each thread's accumulator coordinates. The destination of
            # stmatrix has different lane ownership and cannot be read as registers.
            tTR_sRes = thr_t2r.partition_D(sC_u)

            bSG_sC_u, bSG_gC_u = cpasync.tma_partition(
                tma_c_u,
                0,
                cute.make_layout(1),
                cute.group_modes(sC_u, 0, 2),
                cute.group_modes(tCgC_u_epi, 0, 2),
            )
            bSG_sC_l, bSG_gC_l = cpasync.tma_partition(
                tma_c_l,
                0,
                cute.make_layout(1),
                cute.group_modes(sC_l, 0, 2),
                cute.group_modes(tCgC_l_epi, 0, 2),
            )
            bSG_gC_u = cute.group_modes(bSG_gC_u, 1, 3)
            bSG_gC_l = cute.group_modes(bSG_gC_l, 1, 3)

            if cutlass.const_expr(self.polynomial):
                gRes = cute.local_tile(mRes_mnb, self.mma_tiler_mnk[:2], (None, None, None))
                tCgRes = _unnest_first_mode(
                    cta_mma.partition_C(gRes)[(None, 0, 0, None, None, None)]
                )
                tCgRes_epi = cute.flat_divide(tCgRes, epi_tile)
                _, bSG_gRes = cpasync.tma_partition(
                    tma_res,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC_u, 0, 2),
                    cute.group_modes(tCgRes_epi, 0, 2),
                )
                bSG_gRes = cute.group_modes(bSG_gRes, 1, 3)

            if cutlass.const_expr(self.fuse_diagonal):
                diag_dst = cute.group_modes(
                    thr_t2r.partition_D(cute.flat_divide(diag, epi_tile)), 3, 5
                )
                diag_src = cute.group_modes(
                    thr_t2r.partition_D(cute.flat_divide(diag_t, epi_tile)), 3, 5
                )

            subtile_cnt = cute.size(tTR_tAcc_all, mode=[3])
            cluster_tile_id = tile_start
            res_step = cutlass.Int32(0)
            while cluster_tile_id < tile_end:
                macro_b, macro_m_id, macro_n_id = tri_tile_coords(
                    cluster_tile_id, macro_m, macro_tri_tiles, 4
                )
                pid_b = macro_b
                pid_m = macro_m_id * m_tiles_per_cl + m_in_cl
                pid_n = macro_n_id * n_tiles_per_cl + n_in_cl
                is_diag = pid_m == pid_n
                is_valid_tile = (pid_m <= pid_n) and (pid_m < tri_m) and (pid_n < tri_m)

                acc_pipeline.consumer_wait(acc_state)
                if not is_valid_tile:
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_state)
                else:
                    tTR_tAcc_tile = tTR_tAcc_all[(None, None, None, None, acc_state.index)]

                    if cutlass.const_expr(self.fuse_diagonal):
                        if is_diag:
                            for sub in cutlass.range(subtile_cnt, unroll=1):
                                cute.copy(
                                    tiled_t2r,
                                    tTR_tAcc_tile[(None, None, None, sub)],
                                    tTR_rAcc,
                                )
                                tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))
                                cute.autovec_copy(tTR_rC, diag_dst[(None, None, None, sub)])
                            epi_barrier.arrive_and_wait()

                    for subtile_idx in cutlass.range(subtile_cnt, unroll=1):
                        cute.copy(
                            tiled_t2r,
                            tTR_tAcc_tile[(None, None, None, subtile_idx)],
                            tTR_rAcc,
                        )
                        if subtile_idx == subtile_cnt - 1:
                            cute.arch.fence_view_async_tmem_load()
                            epi_barrier.arrive_and_wait()
                            if warp_idx == 0:
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_state)

                        c_buf = res_step % self.epi_stage
                        if warp_idx == 0:
                            tma_store_pipe.producer_acquire()
                        epi_barrier.arrive_and_wait()

                        if cutlass.const_expr(self.polynomial):
                            res_phase = (res_step // self.epi_stage) & 1
                            bar_ptr = storage.bar_res.data_ptr() + c_buf
                            if warp_idx == 0:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(bar_ptr, bytes_epi)
                                cute.copy(
                                    tma_res,
                                    bSG_gRes[(None, subtile_idx, pid_m, pid_n, pid_b)],
                                    bSG_sC_u[(None, c_buf)],
                                    tma_bar_ptr=bar_ptr,
                                )
                            cute.arch.mbarrier_wait(bar_ptr, res_phase)
                            cute.autovec_copy(tTR_sRes[(None, None, None, c_buf)], tTR_rRes)
                            epi_barrier.arrive_and_wait()
                            # Match gram_nd: round Gram before scaling, then fuse residual.
                            rounded = tTR_rAcc.load().to(self.c_dtype).to(self.acc_dtype)
                            residual = tTR_rRes.load().to(self.acc_dtype)
                            coeff = cute.full_like(residual, linear)
                            tTR_rAcc.store(cute.math.fma(residual, coeff, quadratic * rounded))

                        if cutlass.const_expr(self.fuse_diagonal):
                            if is_diag:
                                cute.autovec_copy(
                                    diag_src[(None, None, None, subtile_idx)], tTR_rRes
                                )
                                current = tTR_rAcc.load().to(self.c_dtype).to(self.acc_dtype)
                                avg = (current + tTR_rRes.load().to(self.acc_dtype)) * 0.5
                                tTR_rAcc.store(avg)
                        tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))
                        cute.copy(tiled_r2s_u, tRS_rC_u, tRS_sC_u[(None, None, None, c_buf)])
                        if not is_diag:
                            cute.copy(
                                tiled_r2s_l, tRS_rC_l, tRS_sC_l[(None, None, None, c_buf)]
                            )
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_barrier.arrive_and_wait()

                        if warp_idx == 0:
                            cute.copy(
                                tma_c_u,
                                bSG_sC_u[(None, c_buf)],
                                bSG_gC_u[(None, subtile_idx, pid_m, pid_n, pid_b)],
                            )
                            if not is_diag:
                                cute.copy(
                                    tma_c_l,
                                    bSG_sC_l[(None, c_buf)],
                                    bSG_gC_l[(None, subtile_idx, pid_m, pid_n, pid_b)],
                                )
                            tma_store_pipe.producer_commit()
                        res_step = res_step + 1

                acc_state.advance()
                cluster_tile_id = cluster_tile_id + 1

            if warp_idx == 0:
                tma_store_pipe.producer_tail()

        if cutlass.const_expr(cta_group_cnt > 1 or has_multicast):
            pipeline.agent_sync(pipeline.Agent.ThreadBlockCluster)
        else:
            cute.arch.barrier()
        tmem_alloc.free(tmem_ptr)


def _select_sm100_config(
    B: int, M: int, num_sms: int, *, b200_bf16: bool = False
) -> tuple[bool, tuple[int, int, int]]:
    """Choose ``(use_2cta, cluster_shape_mnk)`` based on env override and SM saturation."""
    mode = os.environ.get(ENV_SM100_TILE, "auto").strip().lower()
    if mode in SM100_CONFIGS:
        return SM100_CONFIGS[mode]
    if mode == "128":
        macro_tiles = B * (
            ((M + 255) // 256) * (((M + 255) // 256) + 1) // 2
        )
        if macro_tiles >= max(1, num_sms // 4):
            return False, (2, 2, 1)
        return False, (1, 1, 1)

    if mode == "256":
        macro_512 = B * (((M + 511) // 512) * (((M + 511) // 512) + 1) // 2)
        if M >= 2048 and macro_512 >= max(1, num_sms // 8):
            return True, (4, 2, 1)
        return True, (2, 1, 1)

    # B200 BF16 sweep (benchmark/CUTE.md). Multicast did not recover
    # the extra diagonal work and wave tails of the larger clusters.
    if b200_bf16 and num_sms == 148:
        if M % 256 and M % 256 <= 128:
            return SM100_CONFIGS["128-1x1"]
        if M >= 2048 and M % 256 == 0:
            return SM100_CONFIGS["256-2x1"]

    macro_512 = B * (((M + 511) // 512) * (((M + 511) // 512) + 1) // 2)
    if M >= 2048 and macro_512 >= max(1, num_sms // 8):
        return True, (4, 2, 1)
    macro_256 = B * (((M + 255) // 256) * (((M + 255) // 256) + 1) // 2)
    if M >= 1024 and macro_256 >= max(1, num_sms // 2):
        return True, (2, 1, 1)
    if macro_256 >= max(1, num_sms // 4):
        return False, (2, 2, 1)
    return False, (1, 1, 1)


_COMPILED_SM100: dict[
    tuple[torch.dtype, bool, bool, tuple[int, int, int]], Callable[..., None]
] = {}
_COMPILED_SYM_MM_SM100: dict[
    tuple[torch.dtype, bool, bool, tuple[int, int, int]], Callable[..., None]
] = {}


def compile_gram_sm100(
    dtype: torch.dtype,
    polynomial: bool,
    use_2cta: bool,
    cluster_shape: tuple[int, int, int] | None = None,
) -> Callable[..., None]:
    """Compile and cache the TVM-FFI Datacenter Blackwell SM100 ``gram_`` kernel."""
    if cluster_shape is None:
        cluster_shape = (2, 1, 1) if use_2cta else (1, 1, 1)
    key = (dtype, polynomial, use_2cta, cluster_shape)
    cached = _COMPILED_SM100.get(key)
    if cached is not None:
        return cached

    cutlass_dtype = torch_to_cutlass_dtype(dtype)
    kernel_obj = GramSm100Kernel(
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
    _COMPILED_SM100[key] = compiled
    return compiled


def compile_sym_mm_sm100(
    dtype: torch.dtype,
    transpose_b: bool,
    use_2cta: bool,
    cluster_shape: tuple[int, int, int] | None = None,
) -> Callable[..., None]:
    """Compile and cache the TVM-FFI Datacenter Blackwell SM100 ``sym_mm_`` kernel."""
    if cluster_shape is None:
        cluster_shape = (2, 1, 1) if use_2cta else (1, 1, 1)
    key = (dtype, transpose_b, use_2cta, cluster_shape)
    cached = _COMPILED_SYM_MM_SM100.get(key)
    if cached is not None:
        return cached

    cutlass_dtype = torch_to_cutlass_dtype(dtype)
    kernel_obj = GramSm100Kernel(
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
    _COMPILED_SYM_MM_SM100[key] = compiled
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
    use_2cta, cluster_shape = _select_sm100_config(
        B, M, num_sms, b200_bf16=x.dtype == torch.bfloat16
    )
    fn = compile_gram_sm100(x.dtype, polynomial, use_2cta, cluster_shape)
    x_mkb, y_upper, y_lower = make_gram_3d_views(x, y)
    fn(x_mkb, x_mkb, y_upper, y_lower, float(linear), float(quadratic), num_sms)
    # TVM-FFI writes through a raw pointer, outside PyTorch's in-place ops.
    torch.autograd.graph.increment_version(y)


_gram_cute_op = register_cute_op("gram_cute_sm100_", _gram_cute_impl)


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
    use_2cta, cluster_shape = _select_sm100_config(
        B, M, num_sms, b200_bf16=a.dtype == torch.bfloat16
    )
    fn = compile_sym_mm_sm100(a.dtype, transpose_b, use_2cta, cluster_shape)
    a_mkb, b_nkb, y_upper, y_lower = make_sym_mm_3d_views(a, b, y, transpose_b)
    fn(a_mkb, b_nkb, y_upper, y_lower, 0.0, 0.0, num_sms)
    if use_2cta:
        _symmetrize_cute_diagonal(y, 256)
    # TVM-FFI writes through a raw pointer, outside PyTorch's in-place ops.
    torch.autograd.graph.increment_version(y)


_sym_mm_cute_op = register_cute_op("sym_mm_cute_sm100_", _sym_mm_cute_impl)
