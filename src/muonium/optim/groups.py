"""Parameter-group validation and construction for Muon and Adam groups."""

from __future__ import annotations

from typing import Any, Literal, cast

import torch
from torch import Tensor

from muonium.orthogonalize import OrthogonalizationStrategy
from muonium.orthogonalize.dispatch import (
    _resolve_steps_and_coefficients,
    normalize_ns_coefficients,
)

from .algorithms import AdjustLrFn, MuonAlgorithm, selection
from .algorithms.base import SELECTION_DEFAULTS, resolve_adjust_lr_fn
from .state import _cpu_offload_group, _single_cuda_device, _validate_split_sizes


def validate_muon_init_args(
    *,
    lr: float,
    adam_eps: float,
    adam_betas: tuple[float, float],
    batch_size: int | Literal["auto"] | None,
    max_workspace_bytes: int | None,
) -> None:
    """Validate constructor-level scalar and batching arguments for :class:`Muon`."""
    if (
        batch_size is not None
        and batch_size != "auto"
        and (not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0)
    ):
        raise ValueError(
            f"batch_size must be a positive int, 'auto', or None, got {batch_size!r}."
        )
    if max_workspace_bytes is not None and (
        type(max_workspace_bytes) is not int or max_workspace_bytes <= 0
    ):
        raise ValueError("max_workspace_bytes must be a positive integer or None")
    if not lr >= 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")
    if not adam_eps >= 0.0:
        raise ValueError(f"Invalid epsilon value: {adam_eps}")
    if not 0.0 <= adam_betas[0] < 1.0:
        raise ValueError(f"Invalid beta parameter at index 0: {adam_betas[0]}")
    if not 0.0 <= adam_betas[1] < 1.0:
        raise ValueError(f"Invalid beta parameter at index 1: {adam_betas[1]}")


def _resolve_lr_for_group(
    lr_val: Any, params: list[Tensor], *, capturable: bool, wrap_cpu: bool
) -> Any:
    target_dev = _single_cuda_device(params) if capturable else None
    if target_dev is not None:
        return (
            lr_val.to(device=target_dev, dtype=torch.float32).reshape(())
            if torch.is_tensor(lr_val)
            else torch.tensor(float(lr_val), dtype=torch.float32, device=target_dev)
        )
    return torch.tensor(lr_val) if wrap_cpu else lr_val


def build_muon_group(
    group: dict[str, Any],
    algorithm: MuonAlgorithm,
    *,
    defaults: dict[str, Any],
    ns_steps_explicit: bool,
) -> dict[str, Any]:
    """Validate and normalize a Muon-family parameter group dictionary."""
    selection_opts = {k: group.get(k, defaults[k]) for k in SELECTION_DEFAULTS}
    selection.validate_options(group, algorithm, selection_opts)
    for p in group["params"]:
        algorithm.validate_param(p)

    foreach = group.get("foreach", defaults["foreach"])
    if foreach is None:
        foreach = all(p.is_cuda for p in group["params"])

    strategy: OrthogonalizationStrategy = group.get(
        "orthogonalization_strategy", defaults["orthogonalization_strategy"]
    )
    ns_coefficients = normalize_ns_coefficients(
        group.get("ns_coefficients", defaults["ns_coefficients"])
    )
    if "ns_steps" in group:
        ns_steps = group["ns_steps"]
    elif "ns_coefficients" in group and ns_coefficients is not None and not ns_steps_explicit:
        ns_steps = len(ns_coefficients)
    else:
        ns_steps = defaults["ns_steps"]
    if ns_coefficients is not None:
        _resolve_steps_and_coefficients(strategy, ns_steps, ns_coefficients)

    capturable = bool(group.get("capturable", defaults["capturable"]))
    lr_tensor = _resolve_lr_for_group(
        group.get("lr", defaults["lr"]),
        group["params"],
        capturable=capturable,
        wrap_cpu=True,
    )
    adjust_lr_fn: AdjustLrFn = resolve_adjust_lr_fn(
        group.get("adjust_lr_fn", defaults["adjust_lr_fn"])
    )
    built: dict[str, Any] = {
        "params": group["params"],
        "algorithm": algorithm.name,
        "use_muon": True,
        "lr": lr_tensor,
        "wd": group.get("wd", defaults["wd"]),
        "use_cautious_wd": group.get("use_cautious_wd", defaults["use_cautious_wd"]),
        "momentum": group.get("momentum", defaults["momentum"]),
        "nesterov": group.get("nesterov", defaults["nesterov"]),
        "ns_steps": ns_steps,
        "ns_coefficients": ns_coefficients,
        "orthogonalization_strategy": strategy,
        "adjust_lr_fn": adjust_lr_fn,
        "maximize": group.get("maximize", defaults["maximize"]),
        "flatten": group.get("flatten", False),
        "split_sizes": _validate_split_sizes(group),
        **selection_opts,
        "foreach": foreach,
        "capturable": capturable,
    }
    for key, default in algorithm.options.items():
        built[key] = group.get(key, default)
    if built["select_fraction"] is not None and "fused_gemm" in built:
        built["fused_gemm"] = False
    algorithm.resolve_options(built)
    if _cpu_offload_group(built) and built["lr"].device.type == "cpu":
        built["lr"] = built["lr"].pin_memory()
    return built


def build_adam_group(group: dict[str, Any], *, defaults: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize an Adam/AdamW/AdamC parameter group dictionary."""
    algorithm = cast(str, group.get("algorithm", "adamw")).lower()
    if group.get("select_fraction", defaults["select_fraction"]) is not None:
        raise ValueError(f"select_fraction is incompatible with {algorithm}")
    capturable = bool(group.get("capturable", defaults["capturable"]))
    lr_val = group.get("lr", defaults["lr"])
    lr_resolved = _resolve_lr_for_group(
        lr_val, group["params"], capturable=capturable, wrap_cpu=False
    )
    built: dict[str, Any] = {
        "params": group["params"],
        "algorithm": algorithm,
        "use_muon": False,
        "lr": lr_resolved,
        "wd": group.get("wd", defaults["wd"]),
        "betas": group.get("betas", defaults["adam_betas"]),
        "eps": group.get("eps", defaults["adam_eps"]),
        "amsgrad": group.get("amsgrad", defaults["amsgrad"]),
        "maximize": group.get("maximize", defaults["maximize"]),
        "has_complex": any(torch.is_complex(p) for p in group["params"]),
        "decoupled_weight_decay": group.get(
            "decoupled_weight_decay", defaults["is_adamw"] and algorithm == "adamw"
        ),
        "fused": group.get("fused", defaults["fused_adam"]),
        "foreach": group.get("foreach", defaults["foreach_adam"]),
        "capturable": capturable,
    }
    if algorithm == "adamc":
        # Corrected weight decay is defined on top of decoupled (AdamW) decay.
        if not group.get("decoupled_weight_decay", True):
            raise ValueError("adamc requires decoupled_weight_decay=True")
        built["decoupled_weight_decay"] = True
        built["max_lr"] = float(group.get("max_lr", lr_val))
        if not built["max_lr"] > 0:
            raise ValueError(f"adamc requires max_lr > 0, got {built['max_lr']}")
    return built
