"""Hopper (SM90) CuTeDSL persistent warp-specialized WGMMA + TMA Gram and sym_mm kernels."""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as hh
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warp, warpgroup
from cutlass.memory import SmemAllocator
from cutlass.tensor_utils import LayoutEnum

from ._cute import can_use_cute_gram, get_configured_backend, get_num_sms, prefer_triton_gram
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
from .sym_mm import _sym_mm_op

_TILE_M = 128
_TILE_N = 128
_TILE_K = 64
_EPI_TILE_N = 64
_NUM_STAGES = 4
_EPI_STAGE = 2
_THREADS_PER_WG = 128
_NUM_CONSUMER_THREADS = 256
_TOTAL_THREADS = 384


class GramSm90Kernel:
    """Cooperative 3-warpgroup SM90 WGMMA + TMA persistent kernel for gram_ and sym_mm_."""

    def __init__(
        self,
        ab_dtype: type[cutlass.Numeric],
        polynomial: bool,
        *,
        is_sym_mm: bool = False,
        transpose_b: bool = True,
    ) -> None:
        self.ab_dtype = ab_dtype
        self.acc_dtype = cutlass.Float32
        self.c_dtype = ab_dtype
        self.polynomial = polynomial and (not is_sym_mm)
        self.is_sym_mm = is_sym_mm
        self.transpose_b = True if not is_sym_mm else transpose_b
        self.mma_tiler = (_TILE_M, _TILE_N, _TILE_K)
        self.num_stages = _NUM_STAGES
        self.epi_stage = _EPI_STAGE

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
        m_dim = a_mkb.shape[0]
        tri_m = cute.ceil_div(m_dim, _TILE_M)
        tri_tiles = tri_m * (tri_m + 1) // 2
        total_tiles = a_mkb.shape[2] * tri_tiles
        grid_x = total_tiles if total_tiles < num_sms else num_sms

        b_major = OperandMajorMode.K if self.transpose_b else OperandMajorMode.MN
        b_smem_layout_enum = (
            LayoutEnum.ROW_MAJOR if self.transpose_b else LayoutEnum.COL_MAJOR
        )

        tiled_mma = hh.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            OperandMajorMode.K,
            b_major,
            self.acc_dtype,
            (2, 1, 1),
            (64, _TILE_N),
            warpgroup.OperandSource.SMEM,
        )
        tiled_mma_epi = hh.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            OperandMajorMode.K,
            b_major,
            self.acc_dtype,
            (2, 1, 1),
            (64, _EPI_TILE_N),
            warpgroup.OperandSource.SMEM,
        )

        a_smem_layout = hh.make_smem_layout_a(
            LayoutEnum.ROW_MAJOR, self.mma_tiler, self.ab_dtype, self.num_stages
        )
        b_smem_layout = hh.make_smem_layout_b(
            b_smem_layout_enum, self.mma_tiler, self.ab_dtype, self.num_stages
        )
        a_smem_one = cute.slice_(a_smem_layout, (None, None, 0))
        b_smem_one = cute.slice_(b_smem_layout, (None, None, 0))

        b_src = b_nkb if cutlass.const_expr(self.is_sym_mm) else a_mkb
        tma_a, tma_x_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            a_mkb,
            a_smem_one,
            (_TILE_M, _TILE_K),
            1,
        )
        tma_b, tma_x_b = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            b_src,
            b_smem_one,
            (_TILE_N, _TILE_K),
            1,
        )

        epi_tile = (_TILE_M, _EPI_TILE_N)
        epi_smem_u = hh.make_smem_layout_epi(
            self.c_dtype, LayoutEnum.ROW_MAJOR, epi_tile, self.epi_stage
        )
        epi_smem_l = hh.make_smem_layout_epi(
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

        if grid_x > 0:
            self.kernel(
                tiled_mma,
                tiled_mma_epi,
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
                linear,
                quadratic,
                epi_tile,
                grid_x,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(_TOTAL_THREADS, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_epi: cute.TiledMma,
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
        linear: cutlass.Float32,
        quadratic: cutlass.Float32,
        epi_tile: cutlass.Constexpr[tuple[int, int]],
        grid_x: cutlass.Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = cute.arch.make_warp_uniform(tidx // _THREADS_PER_WG)

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b)
            cpasync.prefetch_descriptor(tma_c_u)
            cpasync.prefetch_descriptor(tma_c_l)
            if cutlass.const_expr(self.polynomial):
                cpasync.prefetch_descriptor(tma_res)

        smem = SmemAllocator()

        @cute.struct
        class SharedStorage:
            bar_a: cute.struct.MemRange[cutlass.Int64, _NUM_STAGES * 2]
            bar_b: cute.struct.MemRange[cutlass.Int64, _NUM_STAGES * 2]
            bar_res: cute.struct.MemRange[cutlass.Int64, _EPI_STAGE]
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
        if cutlass.const_expr(self.is_sym_mm):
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

        bytes_a = _TILE_M * _TILE_K * (self.ab_dtype.width // 8)
        bytes_b = _TILE_N * _TILE_K * (self.ab_dtype.width // 8)
        bytes_epi = _TILE_M * _EPI_TILE_N * (self.c_dtype.width // 8)
        cluster_vmnk = cute.make_layout((1, 1, 1, 1))
        pipe_a = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.bar_a.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            tx_count=bytes_a,
            cta_layout_vmnk=cluster_vmnk,
            defer_sync=True,
        )
        pipe_b = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.bar_b.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            tx_count=bytes_b,
            cta_layout_vmnk=cluster_vmnk,
            defer_sync=True,
        )
        if cutlass.const_expr(self.polynomial):
            if warp_idx == 0:
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(self.epi_stage):
                        cute.arch.mbarrier_init(storage.bar_res.data_ptr() + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        m_dim = mA_mkb.shape[0]
        k_dim = mA_mkb.shape[1]
        b_dim = mA_mkb.shape[2]
        tri_m = cute.ceil_div(m_dim, _TILE_M)
        tri_tiles = tri_m * (tri_m + 1) // 2
        total_tiles = b_dim * tri_tiles
        k_tile_cnt = cute.ceil_div(k_dim, _TILE_K)
        tile_start, tile_end = contiguous_work_range(bidx, grid_x, total_tiles)

        gA = cute.local_tile(
            mA_mkb, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB = cute.local_tile(
            mB_nkb, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )

        if wg_idx == 2:
            cute.arch.setmaxregister_decrease(40)
            if warp_idx == 8:
                # CuTe elects a lane inside each TMA or MMA operation. Enter as a full warp.
                state_a = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_stages
                )
                state_b = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_stages
                )
                tile_id = tile_start
                while tile_id < tile_end:
                    pid_b, pid_m, pid_n = tri_tile_coords(tile_id, tri_m, tri_tiles, 4)
                    skip_b_load = (pid_m == pid_n) and (not cutlass.const_expr(self.is_sym_mm))
                    for k_idx in cutlass.range(k_tile_cnt, unroll=1):
                        pipe_a.producer_acquire(state_a)
                        cute.copy(
                            tma_a,
                            tAgA[(None, pid_m, k_idx, pid_b)],
                            tAsA[(None, state_a.index)],
                            tma_bar_ptr=pipe_a.producer_get_barrier(state_a),
                        )
                        state_a.advance()
                        if not skip_b_load:
                            pipe_b.producer_acquire(state_b)
                            cute.copy(
                                tma_b,
                                tBgB[(None, pid_n, k_idx, pid_b)],
                                tBsB[(None, state_b.index)],
                                tma_bar_ptr=pipe_b.producer_get_barrier(state_b),
                            )
                            state_b.advance()
                    tile_id = tile_id + 1
                pipe_a.producer_tail(state_a)
                pipe_b.producer_tail(state_b)
        else:
            state_a = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages
            )
            rel_a = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages
            )
            state_b = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages
            )
            rel_b = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_stages
            )
            cute.arch.setmaxregister_increase(232)
            epi_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=_NUM_CONSUMER_THREADS)
            tma_store_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.epi_stage,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, _NUM_CONSUMER_THREADS
                ),
            )

            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = tiled_mma.make_fragment_A(tCsA)
            tCrB = tiled_mma.make_fragment_B(tCsB)
            if cutlass.const_expr(not self.is_sym_mm):
                tCsB_diag = thr_mma.partition_B(sA)
                tCrB_diag = tiled_mma.make_fragment_B(tCsB_diag)
            else:
                tCrB_diag = tCrB

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            acc = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
            acc_sub_views = cute.make_tensor(
                acc.iterator, cute.make_layout(((2, 2, 8), 1, 1, 2))
            )
            rC_sub = cute.make_rmem_tensor(((2, 2, 8), 1, 1), self.c_dtype)
            rRes_sub = cute.make_rmem_tensor(((2, 2, 8), 1, 1), self.c_dtype)
            if cutlass.const_expr(self.is_sym_mm):
                # Both 128x64 stores must see the opposite half of the tile.
                diag_dst = thr_mma.partition_C(diag)
                diag_src = thr_mma.partition_C(diag_t)
                diag_reg = cute.make_rmem_tensor(acc_shape, self.c_dtype)
            num_k_blocks = cute.size(tCrA, mode=[2])

            smem_copy_u = hh.get_smem_store_op(
                LayoutEnum.ROW_MAJOR, self.c_dtype, self.acc_dtype
            )
            smem_copy_l = hh.get_smem_store_op(
                LayoutEnum.COL_MAJOR, self.c_dtype, self.acc_dtype
            )
            tiled_r2s_u = cute.make_tiled_copy_C(smem_copy_u, tiled_mma_epi)
            tiled_r2s_l = cute.make_tiled_copy_C(smem_copy_l, tiled_mma_epi)
            thr_r2s_u = tiled_r2s_u.get_slice(tidx)
            thr_r2s_l = tiled_r2s_l.get_slice(tidx)

            tRS_sC_u = thr_r2s_u.partition_D(sC_u)
            tRS_sC_l = thr_r2s_l.partition_D(sC_l)
            tRS_rC_u = thr_r2s_u.retile(rC_sub)
            tRS_rC_l = thr_r2s_l.retile(rC_sub)

            s2r_atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(False, 4), self.c_dtype
            )
            tiled_s2r = cute.make_tiled_copy_C(s2r_atom, tiled_mma_epi)
            thr_s2r = tiled_s2r.get_slice(tidx)
            tSR_sC_u = thr_s2r.partition_S(sC_u)
            tSR_rRes = thr_s2r.retile(rRes_sub)

            gC_u = cute.local_tile(mC_u_mnb, epi_tile, (None, None, None))
            gC_l = cute.local_tile(mC_l_mnb, epi_tile, (None, None, None))
            bSG_sC_u, bSG_gC_u = cpasync.tma_partition(
                tma_c_u,
                0,
                cute.make_layout(1),
                cute.group_modes(sC_u, 0, 2),
                cute.group_modes(gC_u, 0, 2),
            )
            bSG_sC_l, bSG_gC_l = cpasync.tma_partition(
                tma_c_l,
                0,
                cute.make_layout(1),
                cute.group_modes(sC_l, 0, 2),
                cute.group_modes(gC_l, 0, 2),
            )
            if cutlass.const_expr(self.polynomial):
                gRes = cute.local_tile(mRes_mnb, epi_tile, (None, None, None))
                _, bSG_gRes = cpasync.tma_partition(
                    tma_res,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC_u, 0, 2),
                    cute.group_modes(gRes, 0, 2),
                )

            tile_id = tile_start
            num_subtiles_done = cutlass.Int32(0)
            while tile_id < tile_end:
                pid_b, pid_m, pid_n = tri_tile_coords(tile_id, tri_m, tri_tiles, 4)
                is_diag = pid_m == pid_n
                skip_b_load = is_diag and (not cutlass.const_expr(self.is_sym_mm))

                for k_idx in cutlass.range(k_tile_cnt, unroll=1):
                    pipe_a.consumer_wait(state_a)
                    if not skip_b_load:
                        pipe_b.consumer_wait(state_b)
                    tiled_mma.set(warpgroup.Field.ACCUMULATE, k_idx > 0)
                    warpgroup.fence()
                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        if skip_b_load:
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA[(None, None, k_block, state_a.index)],
                                tCrB_diag[(None, None, k_block, state_a.index)],
                                acc,
                            )
                        else:
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA[(None, None, k_block, state_a.index)],
                                tCrB[(None, None, k_block, state_b.index)],
                                acc,
                            )
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                    warpgroup.commit_group()
                    state_a.advance()
                    if not skip_b_load:
                        state_b.advance()
                    if k_idx > 0:
                        warpgroup.wait_group(1)
                        pipe_a.consumer_release(rel_a)
                        rel_a.advance()
                        if not skip_b_load:
                            pipe_b.consumer_release(rel_b)
                            rel_b.advance()

                warpgroup.wait_group(0)
                if k_tile_cnt > 0:
                    pipe_a.consumer_release(rel_a)
                    rel_a.advance()
                    if not skip_b_load:
                        pipe_b.consumer_release(rel_b)
                        rel_b.advance()

                if cutlass.const_expr(self.is_sym_mm):
                    if is_diag:
                        diag_reg.store(acc.load().to(self.c_dtype))
                        cute.autovec_copy(diag_reg, diag_dst)
                        epi_barrier.arrive_and_wait()
                        cute.autovec_copy(diag_src, diag_reg)
                        current = acc.load().to(self.c_dtype).to(self.acc_dtype)
                        acc.store((current + diag_reg.load().to(self.acc_dtype)) * 0.5)
                        epi_barrier.arrive_and_wait()

                for subtile_idx in cutlass.range_constexpr(2):
                    acc_sub = acc_sub_views[(None, None, None, subtile_idx)]
                    c_buf = (num_subtiles_done + subtile_idx) % self.epi_stage
                    pid_n_sub = pid_n * 2 + subtile_idx

                    if warp_idx == 0:
                        tma_store_pipe.producer_acquire()
                    epi_barrier.arrive_and_wait()

                    if cutlass.const_expr(self.polynomial):
                        res_step = num_subtiles_done + subtile_idx
                        res_phase = (res_step // self.epi_stage) & 1
                        bar_ptr = storage.bar_res.data_ptr() + c_buf
                        if warp_idx == 0:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(bar_ptr, bytes_epi)
                            cute.copy(
                                tma_res,
                                bSG_gRes[(None, pid_m, pid_n_sub, pid_b)],
                                bSG_sC_u[(None, c_buf)],
                                tma_bar_ptr=bar_ptr,
                            )
                        cute.arch.mbarrier_wait(bar_ptr, res_phase)
                        cute.copy(
                            tiled_s2r,
                            tSR_sC_u[(None, None, None, (0, c_buf))],
                            tSR_rRes,
                        )
                        epi_barrier.arrive_and_wait()
                        # Match gram_nd: round the Gram before scaling, then fuse the residual.
                        rounded = acc_sub.load().to(self.c_dtype).to(self.acc_dtype)
                        residual = rRes_sub.load().to(self.acc_dtype)
                        coeff = cute.full_like(residual, linear)
                        acc_sub.store(cute.math.fma(residual, coeff, quadratic * rounded))

                    rC_sub.store(acc_sub.load().to(self.c_dtype))
                    cute.copy(
                        tiled_r2s_u,
                        tRS_rC_u,
                        tRS_sC_u[(None, None, None, (0, c_buf))],
                    )
                    if not is_diag:
                        cute.copy(
                            tiled_r2s_l,
                            tRS_rC_l,
                            tRS_sC_l[(None, None, None, (0, c_buf))],
                        )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    epi_barrier.arrive_and_wait()
                    if warp_idx == 0:
                        cute.copy(
                            tma_c_u,
                            bSG_sC_u[(None, c_buf)],
                            bSG_gC_u[(None, pid_m, pid_n_sub, pid_b)],
                        )
                        if not is_diag:
                            cute.copy(
                                tma_c_l,
                                bSG_sC_l[(None, c_buf)],
                                bSG_gC_l[(None, pid_m, pid_n_sub, pid_b)],
                            )
                        tma_store_pipe.producer_commit()

                num_subtiles_done = num_subtiles_done + 2
                tile_id = tile_id + 1

            if warp_idx == 0:
                tma_store_pipe.producer_tail()


_COMPILED_SM90: dict[tuple[torch.dtype, bool], Callable[..., None]] = {}
_COMPILED_SYM_MM_SM90: dict[tuple[torch.dtype, bool], Callable[..., None]] = {}


def compile_gram_sm90(dtype: torch.dtype, polynomial: bool) -> Callable[..., None]:
    """Compile and cache the TVM-FFI Hopper SM90 ``gram_`` kernel."""
    key = (dtype, polynomial)
    cached = _COMPILED_SM90.get(key)
    if cached is not None:
        return cached

    cutlass_dtype = torch_to_cutlass_dtype(dtype)
    kernel_obj = GramSm90Kernel(cutlass_dtype, polynomial, is_sym_mm=False, transpose_b=True)
    x_fake, y_u_fake, y_l_fake, stream_fake = make_gram_fake_tensors(cutlass_dtype)
    compiled = cute.compile(
        kernel_obj,
        x_fake,
        x_fake,
        y_u_fake,
        y_l_fake,
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Int32(132),
        stream_fake,
        options="--enable-tvm-ffi --divmod-semantics=python",
    )
    _COMPILED_SM90[key] = compiled
    return compiled


def compile_sym_mm_sm90(dtype: torch.dtype, transpose_b: bool) -> Callable[..., None]:
    """Compile and cache the TVM-FFI Hopper SM90 ``sym_mm_`` kernel."""
    key = (dtype, transpose_b)
    cached = _COMPILED_SYM_MM_SM90.get(key)
    if cached is not None:
        return cached

    cutlass_dtype = torch_to_cutlass_dtype(dtype)
    kernel_obj = GramSm90Kernel(
        cutlass_dtype, False, is_sym_mm=True, transpose_b=transpose_b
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
        cutlass.Int32(132),
        stream_fake,
        options="--enable-tvm-ffi --divmod-semantics=python",
    )
    _COMPILED_SYM_MM_SM90[key] = compiled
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
    if not can_use_cute_gram(x, y, min_tiles=min_tiles) or (
        min_tiles and prefer_triton_gram("sm90", x.size(1), x.size(2), x.dtype)
    ):
        _gram_op(x, y, linear, quadratic, polynomial)
        return

    fn = compile_gram_sm90(x.dtype, polynomial)
    x_mkb, y_upper, y_lower = make_gram_3d_views(x, y)
    fn(x_mkb, x_mkb, y_upper, y_lower, float(linear), float(quadratic), num_sms)
    # TVM-FFI writes through a raw pointer, outside PyTorch's in-place ops.
    torch.autograd.graph.increment_version(y)


_gram_cute_op = register_cute_op("gram_cute_sm90_", _gram_cute_impl)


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

    fn = compile_sym_mm_sm90(a.dtype, transpose_b)
    a_mkb, b_nkb, y_upper, y_lower = make_sym_mm_3d_views(a, b, y, transpose_b)
    fn(a_mkb, b_nkb, y_upper, y_lower, 0.0, 0.0, num_sms)
    # TVM-FFI writes through a raw pointer, outside PyTorch's in-place ops.
    torch.autograd.graph.increment_version(y)


_sym_mm_cute_op = register_cute_op("sym_mm_cute_sm90_", _sym_mm_cute_impl)
