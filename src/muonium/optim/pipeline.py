"""Batch compilation, homogeneous tensor grouping, CPU copy-back, and DTensor pipelining."""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any, Literal, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from muonium.orthogonalize.dispatch import _FP16_STRATEGIES
from muonium.orthogonalize.distributed import (
    finish_forward_and_compute_ortho,
    finish_reverse_ortho,
    start_forward_ortho,
    start_reverse_ortho,
)
from muonium.utils.foreach import (
    _copy_after_sync_,
    _offload_copy_back_,
    group_tensors_by_shape,
    to_pinned_cpu,
)

from .algorithms import MuonAlgorithm, MuonBaseline, MuonC
from .algorithms.base import PackedDTensorBatch
from .workspace import (
    _DEFAULT_PIPELINE_BYTES,
    _build_pipelined_waves,
    _PipelinedBatch,
    _wave_workspace_bytes,
)

PhaseGetter = Callable[
    [MuonAlgorithm, Literal["prepare", "apply"], tuple[Any, ...], bool],
    Callable[..., Any],
]


def _dtensor_key(param: Tensor) -> tuple[Any, ...]:
    if isinstance(param, DTensor):
        return (True, param.device_mesh, param.placements)
    return (False, None, None)


def _freeze_cache_value(value: Any) -> Any:
    if isinstance(value, Tensor):
        return (Tensor, value.device.type, value.dtype, tuple(value.shape))
    if isinstance(value, list):
        return tuple(_freeze_cache_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_cache_value(v)) for k, v in value.items()))
    return value


def _make_compiled_kernel(
    fn: Callable[..., Any],
    *,
    dynamic: bool = False,
    compile_options: dict[str, Any] | None = None,
) -> Callable[..., Any]:
    """Compile ``fn`` with a fresh code object so distinct batches avoid cache collisions."""

    def _compiled_entry(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    code = _compiled_entry.__code__.replace(co_name="_compiled_entry")
    unique_entry = types.FunctionType(
        code,
        _compiled_entry.__globals__,
        _compiled_entry.__name__,
        _compiled_entry.__defaults__,
        _compiled_entry.__closure__,
    )
    if compile_options:
        return torch.compile(unique_entry, dynamic=dynamic, **compile_options)
    return torch.compile(unique_entry, dynamic=dynamic)


def _group_muon_tensors(
    params: list[Tensor],
    grads: list[Tensor],
    state_lists: dict[str, list[Tensor]],
    lr_ratios: list[Tensor],
) -> list[
    tuple[torch.device, list[Tensor], list[Tensor], dict[str, list[Tensor]], list[Tensor]]
]:
    """Build static homogeneous batches that are safe to stack during compilation."""
    groups: dict[tuple[Any, ...], list[int]] = {}
    for idx, (param, grad) in enumerate(zip(params, grads, strict=True)):
        dt_key = (_dtensor_key(param), _dtensor_key(grad))
        state_dtypes = tuple(state_lists[key][idx].dtype for key in state_lists)
        groups.setdefault(
            (param.device, param.dtype, grad.dtype, state_dtypes, dt_key), []
        ).append(idx)

    homogeneous_groups: list[
        tuple[torch.device, list[Tensor], list[Tensor], dict[str, list[Tensor]], list[Tensor]]
    ] = []
    for (device, *_), group_indices in groups.items():
        group_grads = [grads[i] for i in group_indices]
        for _, (_, shape_indices) in group_tensors_by_shape(group_grads).items():
            indices = [group_indices[i] for i in shape_indices]
            homogeneous_groups.append(
                (
                    device,
                    [params[i] for i in indices],
                    [grads[i] for i in indices],
                    {key: [ts[i] for i in indices] for key, ts in state_lists.items()},
                    [lr_ratios[i] for i in indices],
                )
            )
    return homogeneous_groups


def copy_back_offloaded_batch(
    device: torch.device,
    batch_p_orig: list[Tensor],
    batch_p: list[Tensor | None],
    batch_state_orig: dict[str, list[Tensor]],
    batch_state: dict[str, list[Tensor | None]],
) -> None:
    """Copy mutated CUDA offload copies back to original host/device tensors."""
    moved_pairs: list[tuple[list[Tensor], list[Tensor | None]]] = [(batch_p_orig, batch_p)]
    moved_pairs.extend((batch_state_orig[key], batch_state[key]) for key in batch_state_orig)
    if (
        device.type == "cpu"
        and batch_p_orig is not batch_p
        and all(
            type(t) in (Tensor, torch.nn.Parameter) and t.is_contiguous()
            for originals, moved in moved_pairs
            for t in (*originals, *cast(list[Tensor], moved))
        )
    ):
        _offload_copy_back_(
            [t for originals, _ in moved_pairs for t in originals],
            cast(list[Tensor], [t for _, moved in moved_pairs for t in moved]),
        )
        return

    for originals, moved in moved_pairs:
        if originals is moved:
            continue
        for original, value in zip(originals, moved, strict=True):
            if original is None or value is None:
                continue
            if original.device.type != "cpu":
                original.copy_(value)
            elif type(original) in (Tensor, torch.nn.Parameter) and type(value) in (
                Tensor,
                torch.nn.Parameter,
            ):
                if torch.compiler.is_compiling():
                    host = value.contiguous().to("cpu", non_blocking=True)
                else:
                    contiguous = value.contiguous()
                    host = torch.empty_like(contiguous, device="cpu", pin_memory=True)
                    host.copy_(contiguous, non_blocking=True)
                _copy_after_sync_(original, host, value.device)
            else:
                original.copy_(to_pinned_cpu(value))


def _launch_wave_fwd(
    wave: list[tuple[_PipelinedBatch, int]],
    get_phase_impl: PhaseGetter,
) -> list[tuple[_PipelinedBatch, Any, Any]]:
    items: list[tuple[_PipelinedBatch, Any, Any]] = []
    for b, owner_offset in wave:
        selected = "select_fraction" in b.resolved_opts
        prepare_fn = get_phase_impl(b.algorithm, "prepare", b.cache_key, selected)
        pack_opts = (
            {
                "pack": b.has_comm or b.orthogonalization_strategy not in _FP16_STRATEGIES,
                "allow_transpose": not b.has_comm,
            }
            if not selected and type(b.algorithm) in (MuonBaseline, MuonC)
            else {}
        )
        ortho_in, ctx = prepare_fn(
            b.params,
            b.grads,
            b.state,
            b.lr_ratios,
            lr=b.lr,
            weight_decay=b.weight_decay,
            cautious_wd=b.cautious_wd,
            momentum=b.momentum,
            nesterov=b.nesterov,
            maximize=b.maximize,
            apply_wd=b.apply_wd,
            **pack_opts,
            **b.resolved_opts,
        )
        if isinstance(ortho_in, PackedDTensorBatch):
            handle = start_forward_ortho(
                ortho_in.tensors, owner_offset=owner_offset, packed=ortho_in.local
            )
        elif isinstance(ortho_in, Tensor):
            handle = start_forward_ortho(
                cast(list[DTensor], b.grads), owner_offset=owner_offset, packed=ortho_in
            )
        else:
            handle = start_forward_ortho(
                cast(list[DTensor], ortho_in),
                owner_offset=owner_offset,
                strategy=b.orthogonalization_strategy,
            )
        items.append((b, ctx, handle))
    return items


def _compute_wave(items: list[tuple[_PipelinedBatch, Any, Any]]) -> None:
    for b, _ctx, handle in items:
        finish_forward_and_compute_ortho(
            handle,
            strategy=b.orthogonalization_strategy,
            steps=b.resolved_steps,
            eps=b.resolved_eps,
            use_triton=True,
            schedule=b.schedule,
        )


def _finish_wave_rev_and_apply(
    items: list[tuple[_PipelinedBatch, Any, Any]],
    get_phase_impl: PhaseGetter,
) -> None:
    for b, ctx, handle in items:
        ortho_out = finish_reverse_ortho(handle)
        apply_fn = get_phase_impl(
            b.algorithm, "apply", b.cache_key, "select_fraction" in b.resolved_opts
        )
        apply_fn(
            b.params,
            cast(list[Tensor], ortho_out),
            b.state,
            ctx,
            lr=b.lr,
            weight_decay=b.weight_decay,
            cautious_wd=b.cautious_wd,
            adjust_lr_fn=b.adjust_lr_fn,
            apply_wd=b.apply_wd,
            **b.resolved_opts,
        )


def run_pipelined_dtensor_batches(
    batches: list[_PipelinedBatch],
    *,
    get_phase_impl: PhaseGetter,
    max_workspace_bytes: int | None,
) -> None:
    """Execute multi-rank CUDA DTensor batches with rotating owners & depth-2 overlap."""
    if not batches:
        return
    limit = max_workspace_bytes
    waves = _build_pipelined_waves(batches, workspace_limit=limit)
    peaks, staging = zip(*(_wave_workspace_bytes(wave) for wave in waves), strict=True)
    if limit is None:
        # Keep room for one compute wave and its two neighbors even for
        # indivisible large matrices. Never expand an explicit budget.
        limit = max(_DEFAULT_PIPELINE_BYTES, max(peaks) + 2 * max(staging))

    cur = None
    prev = None
    for i, wave in enumerate(waves):
        if cur is None:
            cur = _launch_wave_fwd(wave, get_phase_impl)
        # A forward transfer can fit alongside the previous reverse even
        # when we must finish that reverse before starting computation.
        if prev is not None and staging[i - 1] + peaks[i] > limit:
            _finish_wave_rev_and_apply(prev, get_phase_impl)
            prev = None
        live = peaks[i] + (staging[i - 1] if prev is not None else 0)
        nxt = None
        overlap_reverse = False
        if i + 1 < len(waves):
            next_wave = waves[i + 1]
            next_comm = any(b.has_comm for b, _ in next_wave)
            if next_comm and live + staging[i + 1] <= limit:
                nxt = _launch_wave_fwd(next_wave, get_phase_impl)
            # A local neighbor holds its input as soon as we prepare it.
            # A communicating neighbor needs only its staging until compute.
            next_bytes = staging[i + 1] if next_comm else peaks[i + 1]
            overlap_reverse = (
                any(b.has_comm for b, _ in wave) and staging[i] + next_bytes <= limit
            )

        _compute_wave(cur)
        # A global normalization reduction queued behind cur's reverse
        # would also stall the next compute on that unrelated exchange.
        if prev is not None and any(b.apply_has_collective for b, _, _ in prev):
            _finish_wave_rev_and_apply(prev, get_phase_impl)
            prev = None
        for _b, _ctx, handle in cur:
            start_reverse_ortho(handle)
        if prev is not None:
            _finish_wave_rev_and_apply(prev, get_phase_impl)
        if overlap_reverse:
            prev = cur
        else:
            _finish_wave_rev_and_apply(cur, get_phase_impl)
            prev = None
        cur = nxt
