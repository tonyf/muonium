"""Single-parameter and batched foreach execution drivers for Muon-family algorithms."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard

from muonium.orthogonalize import NsCoefficients, OrthogonalizationStrategy
from muonium.orthogonalize.dispatch import (
    _FP16_STRATEGIES,
    _resolve_eps,
    _resolve_steps_and_coefficients,
)
from muonium.orthogonalize.distributed import plan_dtensor_batch_comm
from muonium.utils.foreach import move_tensors_to_device

from .algorithms import AdjustLrFn, MuonAlgorithm, selection
from .pipeline import (
    _dtensor_key,
    _freeze_cache_value,
    _group_muon_tensors,
    copy_back_offloaded_batch,
)
from .workspace import (
    _max_local_bf16_bytes,
    _ortho_compute_bytes,
    _PipelinedBatch,
    _resolve_batch_size,
)

if TYPE_CHECKING:
    from .optim import Muon


@dataclass(frozen=True)
class _DriverConfig:
    """Immutable per-call configuration shared across batches in one ``muon()`` call."""

    algorithm: MuonAlgorithm
    selected: bool
    has_wd: bool
    opts_key: tuple[tuple[str, Any], ...]
    numeric_opt_names: set[str]
    lr: Tensor | float
    weight_decay: float | Tensor
    cautious_wd: bool
    momentum: float | Tensor
    nesterov: bool
    maximize: bool
    ns_steps: int
    orthogonalization_strategy: OrthogonalizationStrategy
    split_sizes: tuple[int, ...] | None
    adjust_lr_fn: AdjustLrFn
    ns_coefficients: NsCoefficients | None
    resolved_steps: int
    resolved_eps: float
    schedule: NsCoefficients | None
    group_idx: int | None
    opts: dict[str, Any]


def _partition_opts(opts: dict[str, Any]) -> tuple[tuple[tuple[str, Any], ...], set[str]]:
    """Split algorithm options into static cache-key entries and tensor-resolved numerics."""
    static_opts: list[tuple[str, Any]] = []
    numeric_opt_names: set[str] = set()
    for k in sorted(opts):
        v = opts[k]
        if (
            k not in ("select_fraction", "select_align")
            and isinstance(v, (int, float, Tensor))
            and not isinstance(v, bool)
        ):
            numeric_opt_names.add(k)
            if isinstance(v, Tensor):
                static_opts.append((k, (Tensor, v.dtype, v.ndim)))
            else:
                static_opts.append((k, "scalar"))
        else:
            static_opts.append((k, _freeze_cache_value(v)))
    return tuple(static_opts), numeric_opt_names


def _resolve_scalars(
    optimizer: Muon,
    cache_key: tuple[Any, ...],
    device: torch.device,
    cfg: _DriverConfig,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
    resolved_lr = optimizer._resolve_scalar_tensor((cache_key, "lr", device), cfg.lr, device)
    resolved_momentum = optimizer._resolve_scalar_tensor(
        (cache_key, "momentum", device), cfg.momentum, device
    )
    resolved_wd = optimizer._resolve_scalar_tensor(
        (cache_key, "wd", device), cfg.weight_decay, device
    )
    resolved_opts = {
        k: (
            optimizer._resolve_scalar_tensor((cache_key, k, device), v, device)
            if k in cfg.numeric_opt_names
            else v
        )
        for k, v in cfg.opts.items()
    }
    return resolved_lr, resolved_momentum, resolved_wd, resolved_opts


def _run_single_param_updates(
    optimizer: Muon,
    params: list[Tensor],
    grads: list[Tensor],
    state: dict[str, list[Tensor]],
    lr_ratios: list[Tensor],
    cfg: _DriverConfig,
) -> None:
    for i, (param, grad, lr_ratio) in enumerate(zip(params, grads, lr_ratios, strict=True)):
        param_state = {key: buffers[i] for key, buffers in state.items()}
        state_dtypes = tuple((k, buf.dtype) for k, buf in param_state.items())
        cache_key = (
            cfg.algorithm.name,
            "single",
            param.device.type,
            param.dtype,
            grad.dtype,
            state_dtypes,
            tuple(param.shape),
            tuple(grad.shape),
            _dtensor_key(param),
            cfg.nesterov,
            cfg.cautious_wd,
            cfg.maximize,
            cfg.ns_steps,
            cfg.orthogonalization_strategy,
            cfg.split_sizes,
            cfg.adjust_lr_fn,
            cfg.ns_coefficients,
            cfg.has_wd,
            cfg.opts_key,
        )
        resolved_lr, resolved_momentum, resolved_wd, resolved_opts = _resolve_scalars(
            optimizer, cache_key, param.device, cfg
        )
        resolved_lr_ratio = (
            optimizer._resolve_scalar_tensor(
                (cache_key, "lr_ratio", i, param.device), lr_ratio, param.device
            )
            if lr_ratio.device != param.device
            else lr_ratio
        )
        impl = optimizer._get_batch_impl(cfg.algorithm, "single", cache_key, cfg.selected)
        impl(
            param,
            grad,
            param_state,
            resolved_lr_ratio,
            lr=resolved_lr,
            weight_decay=resolved_wd,
            cautious_wd=cfg.cautious_wd,
            momentum=resolved_momentum,
            nesterov=cfg.nesterov,
            maximize=cfg.maximize,
            ns_steps=cfg.ns_steps,
            orthogonalization_strategy=cfg.orthogonalization_strategy,
            split_sizes=cfg.split_sizes,
            adjust_lr_fn=cfg.adjust_lr_fn,
            ns_coefficients=cfg.ns_coefficients,
            apply_wd=cfg.has_wd,
            **resolved_opts,
        )


def _is_pipelined_dtensor_batch(
    first_p: Tensor,
    first_g: Tensor,
    cfg: _DriverConfig,
    *,
    pipelined_batches: list[_PipelinedBatch] | None,
    local_selection: bool,
) -> bool:
    return (
        pipelined_batches is not None
        and cfg.split_sizes is None
        and cfg.algorithm.supports_pipelined_ortho
        and not local_selection
        and isinstance(first_p, DTensor)
        and isinstance(first_g, DTensor)
        and first_g.device.type == "cuda"
        and first_g.device_mesh.size() > 1
        and first_g.device_mesh.get_coordinate() is not None
        and all(isinstance(pl, (Shard, Replicate)) for pl in first_p.placements)
        and all(isinstance(pl, (Shard, Replicate)) for pl in first_g.placements)
    )


def _make_pipelined_batch(
    first_g: DTensor,
    batch_p: list[Tensor],
    batch_g: list[Tensor],
    batch_state: dict[str, list[Tensor]],
    resolved_lr_ratios: list[Tensor],
    *,
    cache_key: tuple[Any, ...],
    resolved_lr: Tensor,
    resolved_wd: Tensor,
    resolved_momentum: Tensor,
    resolved_opts: dict[str, Any],
    ortho_shape: tuple[int, ...],
    fp32_input: bool,
    cfg: _DriverConfig,
) -> _PipelinedBatch:
    has_comm, active_mesh_size, g_total, uniform_e = plan_dtensor_batch_comm(
        first_g, len(batch_g)
    )
    if cfg.selected:
        resolved_opts["fp16"] = cfg.orthogonalization_strategy in _FP16_STRATEGIES
    return _PipelinedBatch(
        algorithm=cfg.algorithm,
        params=batch_p,
        grads=batch_g,
        state=batch_state,
        lr_ratios=resolved_lr_ratios,
        cache_key=cache_key,
        lr=resolved_lr,
        weight_decay=resolved_wd,
        momentum=resolved_momentum,
        cautious_wd=cfg.cautious_wd,
        nesterov=cfg.nesterov,
        maximize=cfg.maximize,
        ns_steps=cfg.ns_steps,
        orthogonalization_strategy=cfg.orthogonalization_strategy,
        adjust_lr_fn=cfg.adjust_lr_fn,
        ns_coefficients=cfg.ns_coefficients,
        resolved_steps=cfg.resolved_steps,
        resolved_eps=cfg.resolved_eps,
        schedule=cfg.schedule,
        apply_wd=cfg.has_wd,
        resolved_opts=resolved_opts,
        mesh=first_g.device_mesh,
        has_comm=has_comm,
        active_mesh_size=active_mesh_size,
        g_total=g_total,
        uniform_e=uniform_e,
        apply_has_collective=(
            cfg.selected
            and has_comm
            and selection.requires_post_reduce(cfg.algorithm, first_g)
        ),
        compute_bytes=_ortho_compute_bytes(
            ortho_shape,
            (g_total + active_mesh_size - 1) // active_mesh_size,
            fp32_input and not has_comm,
        ),
        staging_bytes=(
            2 * len(batch_p) * _max_local_bf16_bytes(first_g, ortho_shape) if has_comm else 0
        ),
    )


def _run_foreach_device_group(
    optimizer: Muon,
    device: torch.device,
    device_p: list[Tensor],
    device_g: list[Tensor],
    device_state: dict[str, list[Tensor]],
    device_lr: list[Tensor],
    *,
    cpu_inputs_pinned: bool,
    pipelined_batches: list[_PipelinedBatch] | None,
    cfg: _DriverConfig,
) -> None:
    move = (
        functools.partial(move_tensors_to_device, already_pinned=True)
        if cpu_inputs_pinned
        else move_tensors_to_device
    )
    indices = list(range(len(device_g)))
    local_selection = cfg.selected and cfg.opts["select_scope"] == "local"
    fp32_input = cfg.selected and cfg.orthogonalization_strategy in _FP16_STRATEGIES
    ortho_shape = (
        selection.selected_shape(device_g[0], **cfg.opts)
        if cfg.selected
        else tuple(device_g[0].shape)
    )
    eff_batch_size = _resolve_batch_size(
        optimizer.batch_size,
        device_g[0],
        len(indices),
        max_workspace_bytes=optimizer.max_workspace_bytes,
        ortho_shape=ortho_shape,
        local=local_selection,
        fp32_input=fp32_input,
    )
    batches = (
        [indices[i : i + eff_batch_size] for i in range(0, len(indices), eff_batch_size)]
        if len(indices) > eff_batch_size
        else [indices]
    )

    cuda = torch.device("cuda")
    for batch_idx in batches:
        batch_p_orig = [device_p[i] for i in batch_idx]
        batch_g_orig = [device_g[i] for i in batch_idx]
        batch_state_orig = {
            key: [ts[i] for i in batch_idx] for key, ts in device_state.items()
        }
        batch_lr_orig = [device_lr[i] for i in batch_idx]

        batch_p = move(batch_p_orig, device, cuda)
        batch_g = move(batch_g_orig, device, cuda)
        batch_state = {key: move(ts, device, cuda) for key, ts in batch_state_orig.items()}
        batch_lr = move(batch_lr_orig, device, cuda)

        first_p = cast(Tensor, batch_p[0])
        first_g = cast(Tensor, batch_g[0])
        state_dtypes = tuple((k, cast(Tensor, ts[0]).dtype) for k, ts in batch_state.items())
        cache_key = (
            cfg.algorithm.name,
            "foreach",
            first_p.device.type,
            len(batch_p),
            first_p.dtype,
            first_g.dtype,
            state_dtypes,
            tuple(first_p.shape),
            tuple(first_g.shape),
            (_dtensor_key(first_p), _dtensor_key(first_g)),
            cfg.nesterov,
            cfg.cautious_wd,
            cfg.maximize,
            cfg.ns_steps,
            cfg.orthogonalization_strategy,
            cfg.split_sizes,
            cfg.adjust_lr_fn,
            cfg.ns_coefficients,
            cfg.has_wd,
            cfg.opts_key,
        )
        is_pipelined_dtensor = pipelined_batches is not None and _is_pipelined_dtensor_batch(
            first_p,
            first_g,
            cfg,
            pipelined_batches=pipelined_batches,
            local_selection=local_selection,
        )
        scalar_key: tuple[Any, ...] = (
            (cfg.group_idx, cache_key) if is_pipelined_dtensor else cache_key
        )
        resolved_lr, resolved_momentum, resolved_wd, resolved_opts = _resolve_scalars(
            optimizer, scalar_key, first_p.device, cfg
        )
        resolved_lr_ratios = [
            (
                optimizer._resolve_scalar_tensor(
                    (scalar_key, "lr_ratio", j, first_p.device), r, first_p.device
                )
                if r is not None and r.device != first_p.device
                else r
            )
            for j, r in enumerate(batch_lr)
        ]
        if is_pipelined_dtensor:
            assert pipelined_batches is not None
            assert isinstance(first_g, DTensor)
            pipelined_batches.append(
                _make_pipelined_batch(
                    first_g,
                    cast(list[Tensor], batch_p),
                    cast(list[Tensor], batch_g),
                    cast(dict[str, list[Tensor]], batch_state),
                    cast(list[Tensor], resolved_lr_ratios),
                    cache_key=cache_key,
                    resolved_lr=resolved_lr,
                    resolved_wd=resolved_wd,
                    resolved_momentum=resolved_momentum,
                    resolved_opts=resolved_opts,
                    ortho_shape=ortho_shape,
                    fp32_input=fp32_input,
                    cfg=cfg,
                )
            )
            continue

        impl = optimizer._get_batch_impl(cfg.algorithm, "foreach", cache_key, cfg.selected)
        impl(
            cast(list[Tensor], batch_p),
            cast(list[Tensor], batch_g),
            cast(dict[str, list[Tensor]], batch_state),
            cast(list[Tensor], resolved_lr_ratios),
            nesterov=cfg.nesterov,
            lr=resolved_lr,
            weight_decay=resolved_wd,
            cautious_wd=cfg.cautious_wd,
            momentum=resolved_momentum,
            maximize=cfg.maximize,
            ns_steps=cfg.ns_steps,
            orthogonalization_strategy=cfg.orthogonalization_strategy,
            split_sizes=cfg.split_sizes,
            adjust_lr_fn=cfg.adjust_lr_fn,
            ns_coefficients=cfg.ns_coefficients,
            apply_wd=cfg.has_wd,
            **resolved_opts,
        )
        copy_back_offloaded_batch(device, batch_p_orig, batch_p, batch_state_orig, batch_state)


def run_muon_driver(
    optimizer: Muon,
    algorithm: MuonAlgorithm,
    params: list[Tensor],
    grads: list[Tensor],
    state: dict[str, list[Tensor]],
    lr_ratios: list[Tensor],
    *,
    foreach: bool,
    cpu_inputs_pinned: bool,
    nesterov: bool,
    lr: Tensor | float,
    weight_decay: float | Tensor,
    cautious_wd: bool,
    momentum: float | Tensor,
    ns_steps: int,
    orthogonalization_strategy: OrthogonalizationStrategy,
    maximize: bool,
    split_sizes: tuple[int, ...] | None,
    adjust_lr_fn: AdjustLrFn,
    ns_coefficients: NsCoefficients | None,
    group_idx: int | None,
    pipelined_batches: list[_PipelinedBatch] | None,
    opts: dict[str, Any],
) -> None:
    """Dispatch Muon-family updates via single-param or batched foreach execution."""
    if len(params) == 0:
        return
    has_wd = True if isinstance(weight_decay, Tensor) else weight_decay != 0
    selected = opts.get("select_fraction") is not None
    opts_key, numeric_opt_names = _partition_opts(opts)

    if (
        foreach
        and pipelined_batches is not None
        and split_sizes is None
        and algorithm.supports_pipelined_ortho
    ):
        resolved_steps, schedule = _resolve_steps_and_coefficients(
            orthogonalization_strategy, ns_steps, ns_coefficients
        )
        resolved_eps = _resolve_eps(orthogonalization_strategy, None)
    else:
        resolved_steps, schedule, resolved_eps = ns_steps, ns_coefficients, 1e-7

    cfg = _DriverConfig(
        algorithm=algorithm,
        selected=selected,
        has_wd=has_wd,
        opts_key=opts_key,
        numeric_opt_names=numeric_opt_names,
        lr=lr,
        weight_decay=weight_decay,
        cautious_wd=cautious_wd,
        momentum=momentum,
        nesterov=nesterov,
        maximize=maximize,
        ns_steps=ns_steps,
        orthogonalization_strategy=orthogonalization_strategy,
        split_sizes=split_sizes,
        adjust_lr_fn=adjust_lr_fn,
        ns_coefficients=ns_coefficients,
        resolved_steps=resolved_steps,
        resolved_eps=resolved_eps,
        schedule=schedule,
        group_idx=group_idx,
        opts=opts,
    )
    if not foreach:
        _run_single_param_updates(optimizer, params, grads, state, lr_ratios, cfg)
        return

    for device, device_p, device_g, device_state, device_lr in _group_muon_tensors(
        params, grads, state, lr_ratios
    ):
        _run_foreach_device_group(
            optimizer,
            device,
            device_p,
            device_g,
            device_state,
            device_lr,
            cpu_inputs_pinned=cpu_inputs_pinned,
            pipelined_batches=pipelined_batches,
            cfg=cfg,
        )
