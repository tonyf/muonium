"""DTensor foreach op registration, state/checkpoint normalization, and group helpers."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.optim.optimizer import _get_scalar_dtype

from muonium.orthogonalize.dispatch import _contiguous_stride, normalize_ns_coefficients
from muonium.utils.foreach import pin_host_tensor

from .algorithms import get_algorithm, selection
from .algorithms.base import SELECTION_DEFAULTS, resolve_adjust_lr_fn


def _register_dtensor_foreach_ops() -> None:
    """Register missing foreach DTensor strategies."""
    from torch.distributed.tensor._op_schema import (
        OpSpec,
        OpStrategy,
        RuntimeSchemaInfo,
        TupleStrategy,
    )
    from torch.distributed.tensor._ops._pointwise_ops import _register_single_dim_pointwise
    from torch.distributed.tensor._ops.utils import register_op_strategy

    op = torch.ops.aten._foreach_sign_.default
    if not hasattr(op, "_dtensor_registered"):

        @register_op_strategy(op, schema_info=RuntimeSchemaInfo(needs_pytree=True))
        def _foreach_sign_strategy(op_schema: Any) -> TupleStrategy:
            arg = op_schema.args_schema[0]
            return TupleStrategy(
                [
                    OpStrategy(
                        [OpSpec(s.output_specs, (s.output_specs,)) for s in c.strategies]
                    )
                    for c in arg.children
                ]
            )

        cast(Any, op)._dtensor_registered = True

    sp = DTensor._op_dispatcher.sharding_propagator
    for lerp_op in (
        torch.ops.aten._foreach_lerp.Scalar,
        torch.ops.aten._foreach_lerp_.Scalar,
        torch.ops.aten._foreach_lerp.List,
        torch.ops.aten._foreach_lerp_.List,
    ):
        if (
            lerp_op not in sp.op_strategy_funcs
            and lerp_op not in sp.op_single_dim_strategy_funcs
            and not hasattr(lerp_op, "_dtensor_registered")
        ):
            _register_single_dim_pointwise(lerp_op)


def _needs_device_step(group: dict[str, Any]) -> bool:
    # Cyclic and random selection consume the counter on the parameter's
    # device even when the optimizer isn't captured in a CUDA graph.
    return bool(group.get("capturable", False)) or (
        group.get("select_fraction") is not None and group["select_method"] != "topk"
    )


def _single_cuda_device(params: list[Tensor]) -> torch.device | None:
    devs = {p.device for p in params}
    if len(devs) == 1:
        dev = next(iter(devs))
        if dev.type == "cuda":
            return dev
    return None


def _cpu_offload_group(group: dict[str, Any]) -> bool:
    return (
        bool(group["foreach"])
        and any(p.device.type == "cpu" for p in group["params"])
        and torch.cuda.is_available()
    )


def _validate_split_sizes(group: dict[str, Any]) -> tuple[int, ...] | None:
    """Validate the optional ``split_sizes`` group option (2D fused weights)."""
    split_sizes = group.get("split_sizes")
    if split_sizes is None:
        return None
    if not isinstance(split_sizes, (tuple, list)) or len(split_sizes) < 2:
        raise ValueError(
            f"split_sizes must be a tuple or list of at least 2 block sizes, "
            f"got {split_sizes!r}."
        )
    if not all(isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in split_sizes):
        raise ValueError(
            f"split_sizes entries must be positive integers, got {split_sizes!r}."
        )
    for p in group["params"]:
        if p.ndim != 2:
            raise ValueError(
                f"split_sizes is only supported for 2D parameters, got shape "
                f"{tuple(p.shape)}."
            )
        if sum(split_sizes) != p.shape[0]:
            raise ValueError(
                f"split_sizes {tuple(split_sizes)} must sum to dim 0 of the "
                f"parameter shape {tuple(p.shape)}."
            )
    return tuple(split_sizes)


def _new_selection_variance(grad: Tensor, group: dict[str, Any]) -> Tensor:
    """One EMA per selected vector, preserving the axis for checkpointing."""
    dim = selection.axis_for(grad, group["select_dim"])
    reduced = -1 if dim == -2 else -2
    local = grad.to_local() if isinstance(grad, DTensor) else grad
    shape = list(local.shape)
    shape[reduced] = 1
    stats = local.new_zeros(shape, dtype=torch.float32)
    if not isinstance(grad, DTensor):
        return stats

    # Only joint orthogonalization shares an EMA across the vector's pieces.
    # Otherwise keep each rank's independent statistic in its own shard.
    placements = list(grad.placements)
    shape = list(grad.shape)
    shape[reduced] = 1
    for axis, pl in enumerate(placements):
        if isinstance(pl, Shard) and pl.dim % grad.ndim == reduced % grad.ndim:
            if group["select_scope"] == "global":
                placements[axis] = Replicate()
            else:
                shape[reduced] *= grad.device_mesh.size(axis)
    return DTensor.from_local(
        stats,
        grad.device_mesh,
        placements,
        shape=torch.Size(shape),
        stride=_contiguous_stride(tuple(shape)),
        run_check=False,
    )


def restore_selection_state_dtypes(
    state_dict: dict[str, Any],
    param_groups: list[dict[str, Any]],
    state: MutableMapping[Tensor, dict[str, Any]],
) -> None:
    """Keep selection feedback in FP32 and prevent aliasing after ``load_state_dict``."""
    # Optimizer.load_state_dict casts all state except step to the weight
    # dtype, including integer seeds. Recover the original values, since
    # upcasting the rounded tensors would lose deferred gradient signal.
    for saved, group in zip(state_dict["param_groups"], param_groups, strict=True):
        if group.get("select_fraction") is None:
            continue
        for key, p in zip(saved["params"], group["params"], strict=True):
            for name, value in state_dict["state"].get(key, {}).items():
                if not isinstance(value, Tensor):
                    continue
                current = state[p][name]
                # PyTorch can reuse same-device tensors, including the
                # in-place step counter, which may live on the CPU.
                if current is value:
                    value = current.clone()
                elif name != "step" and current.dtype != value.dtype:
                    value = value.to(device=p.device, copy=True)
                else:
                    continue
                if _cpu_offload_group(group) and p.device.type == "cpu":
                    value = pin_host_tensor(value)
                state[p][name] = value


def _normalize_step_tensor(
    p_state: dict[str, Any],
    p: Tensor,
    *,
    on_device: bool,
    is_fused: bool | None = None,
) -> None:
    if not p_state:
        return
    if not torch.is_tensor(p_state["step"]):
        step_val = float(p_state["step"])
        dtype = (
            _get_scalar_dtype() if is_fused is None else _get_scalar_dtype(is_fused=is_fused)
        )
        p_state["step"] = (
            torch.tensor(step_val, dtype=dtype, device=p.device)
            if on_device
            else torch.tensor(step_val, dtype=_get_scalar_dtype())
        )
    elif on_device and p_state["step"].device != p.device:
        p_state["step"] = p_state["step"].to(p.device)


def normalize_loaded_muon_group(
    group: dict[str, Any],
    state: MutableMapping[Tensor, dict[str, Any]],
) -> None:
    """Backfill defaults and device placement on a Muon param group after unpickling."""
    group.setdefault("algorithm", "muon")
    algorithm = get_algorithm(group["algorithm"])
    group["ns_coefficients"] = normalize_ns_coefficients(group.get("ns_coefficients"))
    group.setdefault(
        "ns_steps",
        len(group["ns_coefficients"]) if group["ns_coefficients"] is not None else 5,
    )
    group.setdefault("nesterov", True)
    group.setdefault("flatten", False)
    group.setdefault("use_cautious_wd", True)
    group.setdefault("orthogonalization_strategy", "polar_express")
    group["adjust_lr_fn"] = resolve_adjust_lr_fn(group.get("adjust_lr_fn", "original"))
    group.setdefault("maximize", False)
    group.setdefault("split_sizes", None)
    if "foreach" not in group:
        group["foreach"] = all(p.is_cuda for p in group["params"])
    for key, default in algorithm.options.items():
        group.setdefault(key, default)
    if not torch.is_tensor(group["lr"]):
        group["lr"] = torch.tensor(float(group["lr"]))
    capturable = bool(group.setdefault("capturable", False))
    target_dev = _single_cuda_device(group["params"]) if capturable else None
    if target_dev is not None and group["lr"].device != target_dev:
        group["lr"] = group["lr"].to(device=target_dev, dtype=torch.float32).reshape(())
    for key, default in SELECTION_DEFAULTS.items():
        group.setdefault(key, default)
    selection.validate_options(group, algorithm, group)
    device_step = _needs_device_step(group)
    algorithm.resolve_options(group)

    offload = _cpu_offload_group(group)
    if offload and group["lr"].device.type == "cpu":
        group["lr"] = group["lr"].pin_memory()
    for p in group["params"]:
        _normalize_step_tensor(state.get(p, {}), p, on_device=device_step)
        if offload and p.device.type == "cpu":
            for key, value in state.get(p, {}).items():
                if isinstance(value, Tensor) and value.device.type == "cpu":
                    state[p][key] = pin_host_tensor(value)


def normalize_loaded_adam_group(
    group: dict[str, Any],
    state: MutableMapping[Tensor, dict[str, Any]],
) -> None:
    """Backfill defaults and device placement on an Adam param group after unpickling."""
    group.setdefault("amsgrad", False)
    group.setdefault("maximize", False)
    group.setdefault("foreach", None)
    capturable = bool(group.setdefault("capturable", False))
    group.setdefault("decoupled_weight_decay", False)
    if torch.is_tensor(group["wd"]):
        group["wd"] = float(group["wd"])
    fused = group.setdefault("fused", None)
    target_dev = _single_cuda_device(group["params"]) if capturable else None
    if target_dev is not None and (
        not torch.is_tensor(group["lr"]) or group["lr"].device != target_dev
    ):
        lr_val = group["lr"]
        group["lr"] = (
            lr_val.to(device=target_dev, dtype=torch.float32).reshape(())
            if torch.is_tensor(lr_val)
            else torch.tensor(float(lr_val), dtype=torch.float32, device=target_dev)
        )
    on_device = bool(group["fused"] or capturable)
    for p in group["params"]:
        _normalize_step_tensor(state.get(p, {}), p, on_device=on_device, is_fused=fused)
