"""Unified Muon + Adam optimizer built on PyTorch DTensor."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, cast

import torch
from torch import Tensor
from torch.optim.adam import adam
from torch.optim.optimizer import _device_dtype_check_for_fused, _get_scalar_dtype

from muonium.orthogonalize import NsCoefficients, OrthogonalizationStrategy
from muonium.orthogonalize.dispatch import (
    _resolve_steps_and_coefficients,
    normalize_ns_coefficients,
)
from muonium.utils.foreach import pin_host_tensor

from .algorithms import (
    AdjustLrFn,
    BufferSpec,
    MuonAlgorithm,
    compute_lr_ratio,
    get_algorithm,
    selection,
)
from .algorithms.base import ADAM_ALGORITHMS, SELECTION_DEFAULTS, resolve_adjust_lr_fn
from .driver import run_muon_driver
from .groups import build_adam_group, build_muon_group, validate_muon_init_args
from .pipeline import _make_compiled_kernel, run_pipelined_dtensor_batches
from .state import (
    _needs_device_step,
    _new_selection_variance,
    _register_dtensor_foreach_ops,
    normalize_loaded_adam_group,
    normalize_loaded_muon_group,
    restore_selection_state_dtypes,
)
from .workspace import (
    _batch_workspace_bytes,
    _build_pipelined_waves,
    _PipelinedBatch,
    _resolve_batch_size,
)

__all__ = [
    "Muon",
    "_PipelinedBatch",
    "_batch_workspace_bytes",
    "_build_pipelined_waves",
    "_resolve_batch_size",
]

_register_dtensor_foreach_ops()


class Muon(torch.optim.Optimizer):
    """Unified Muon + Adam optimizer built on PyTorch DTensor."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        wd: float = 0.1,
        use_cautious_wd: bool = True,
        maximize: bool = False,
        # Muon defaults
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int | None = None,
        ns_coefficients: Sequence[Sequence[float]] | None = None,
        orthogonalization_strategy: OrthogonalizationStrategy = "polar_express",
        adjust_lr_fn: AdjustLrFn | None = "original",
        # Adam defaults
        amsgrad: bool = False,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        is_adamw: bool = True,
        fused_adam: bool | None = None,
        foreach_adam: bool | None = None,
        # Execution strategy
        foreach: bool | None = None,
        batch_size: int | Literal["auto"] | None = None,
        capturable: bool = False,
        compile: bool = True,
        compile_options: dict[str, Any] | None = None,
        *,
        max_workspace_bytes: int | None = None,
        select_fraction: float | None = None,
        select_method: Literal["topk", "cyclic", "random"] = "topk",
        select_dim: Literal["auto", "row", "col"] = "auto",
        select_align: int = 64,
        select_scope: Literal["local", "global"] = "local",
        select_wd_scope: Literal["all", "selected"] = "all",
    ) -> None:
        """Initialize a unified Muon + Adam optimizer.

        Param-group dicts accept an ``"algorithm"`` key (``"muon"`` by default,
        any registered Muon variant, or ``"adam"``/``"adamw"``/``"adamc"``).
        Selection options default to disabled (``select_fraction=None``) and can
        be enabled globally or per Muon-family group.
        """
        validate_muon_init_args(
            lr=lr,
            adam_eps=adam_eps,
            adam_betas=adam_betas,
            batch_size=batch_size,
            max_workspace_bytes=max_workspace_bytes,
        )
        self.lr = lr
        self.wd = wd
        self.use_cautious_wd = use_cautious_wd
        self.momentum = momentum
        self.nesterov = nesterov
        self.ns_coefficients = normalize_ns_coefficients(ns_coefficients)
        self._ns_steps_explicit = ns_steps is not None
        self.ns_steps = (
            (len(self.ns_coefficients) if self.ns_coefficients is not None else 5)
            if ns_steps is None
            else ns_steps
        )
        if self.ns_coefficients is not None:
            _resolve_steps_and_coefficients(
                orthogonalization_strategy, self.ns_steps, self.ns_coefficients
            )
        self.orthogonalization_strategy = orthogonalization_strategy
        self.adjust_lr_fn = resolve_adjust_lr_fn(adjust_lr_fn)
        self.select_fraction = select_fraction
        self.select_method = select_method
        self.select_dim = select_dim
        self.select_align = select_align
        self.select_scope = select_scope
        self.select_wd_scope = select_wd_scope
        self.amsgrad = amsgrad
        self.adam_betas = adam_betas
        self.adam_eps = adam_eps
        self.is_adamw = is_adamw
        self.fused_adam = fused_adam
        self.foreach_adam = foreach_adam
        self.maximize = maximize
        self.foreach = foreach
        self.max_workspace_bytes = max_workspace_bytes
        self.batch_size = batch_size
        self.capturable = capturable
        self._compile = compile
        self._compile_options = (
            dict(compile_options) if compile_options is not None else None
        )

        if isinstance(params, dict):
            raise TypeError(
                "params must be an iterable of parameters or "
                "an iterable of param-group dicts, not a single dict."
            )
        param_list = list(params)
        if len(param_list) == 0:
            raise ValueError("optimizer got an empty parameter list")
        raw_groups: list[dict[str, Any]] = (
            [{"params": param_list}]
            if not isinstance(param_list[0], dict)
            else cast(list[dict[str, Any]], param_list)
        )

        defaults = self._group_defaults()
        param_groups: list[dict[str, Any]] = []
        for group in raw_groups:
            algorithm = cast(str, group.get("algorithm", "muon")).lower()
            if "params" not in group:
                raise ValueError("Param group dict must have a 'params' key")
            group["params"] = list(group["params"])
            if len(group["params"]) == 0:
                continue
            if algorithm in ADAM_ALGORITHMS:
                param_groups.append(build_adam_group(group, defaults=defaults))
            else:
                param_groups.append(
                    build_muon_group(
                        group,
                        get_algorithm(algorithm),
                        defaults=defaults,
                        ns_steps_explicit=self._ns_steps_explicit,
                    )
                )

        super().__init__(param_groups, {"differentiable": False})
        self._compile = getattr(self, "_compile", True)
        self._compile_options = getattr(self, "_compile_options", None)
        self._init_muon_impl()

    def _group_defaults(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "wd": self.wd,
            "use_cautious_wd": self.use_cautious_wd,
            "momentum": self.momentum,
            "nesterov": self.nesterov,
            "ns_steps": self.ns_steps,
            "ns_coefficients": self.ns_coefficients,
            "orthogonalization_strategy": self.orthogonalization_strategy,
            "adjust_lr_fn": self.adjust_lr_fn,
            "maximize": self.maximize,
            "foreach": self.foreach,
            "capturable": self.capturable,
            "amsgrad": self.amsgrad,
            "adam_betas": self.adam_betas,
            "adam_eps": self.adam_eps,
            "is_adamw": self.is_adamw,
            "fused_adam": self.fused_adam,
            "foreach_adam": self.foreach_adam,
            **{k: getattr(self, k) for k in SELECTION_DEFAULTS},
        }

    def _init_muon_impl(self) -> None:
        """Reset cached compiled per-batch kernels and reusable scalar buffers."""
        self._muon_impls: dict[Any, Any] = {}
        self._scalar_tensors: dict[tuple[Any, ...], Tensor] = {}

    def _resolve_scalar_tensor(
        self,
        key: tuple[Any, ...],
        value: int | float | Tensor,
        device: torch.device,
    ) -> Tensor:
        if isinstance(value, Tensor):
            if value.device == device and value.dtype is torch.float32 and value.ndim == 0:
                return value
            if torch.compiler.is_compiling():
                return value.to(device=device, dtype=torch.float32).reshape(())
            cached = self._scalar_tensors.get(key)
            if cached is None or cached.device != device:
                cached = torch.empty((), dtype=torch.float32, device=device)
                self._scalar_tensors[key] = cached
            if value.device.type == "cpu" and device.type == "cuda" and not value.is_pinned():
                # A blocking copy of a pageable LR scalar synchronizes every
                # preceding batch. Enqueue the host value on the same stream.
                cached.fill_(float(value))
            else:
                cached.copy_(value.reshape(()), non_blocking=value.is_pinned())
            return cached
        if torch.compiler.is_compiling():
            return torch.tensor(float(value), dtype=torch.float32, device=device)
        cached = self._scalar_tensors.get(key)
        if cached is None or cached.device != device:
            cached = torch.empty((), dtype=torch.float32, device=device)
            self._scalar_tensors[key] = cached
        cached.fill_(float(value))
        return cached

    def _raw_muon_impl(self, algorithm: MuonAlgorithm) -> Callable[..., None]:
        """Return the uncompiled update entry point with ``algorithm`` bound."""
        return functools.partial(self.muon, algorithm)

    def _get_muon_impl(self, algorithm: MuonAlgorithm) -> Callable[..., None]:
        return self._raw_muon_impl(algorithm)

    def _get_batch_impl(
        self,
        algorithm: MuonAlgorithm,
        mode: str,
        cache_key: tuple[Any, ...],
        selected: bool,
    ) -> Callable[..., Any]:
        if selected:
            fn = selection.foreach_update if mode == "foreach" else selection.update
            raw: Callable[..., Any] = functools.partial(fn, algorithm)
        else:
            raw = algorithm.foreach_update if mode == "foreach" else algorithm.update
        if not getattr(self, "_compile", True) or torch.compiler.is_compiling():
            return raw
        impl = self._muon_impls.get(cache_key)
        if impl is None:
            impl = _make_compiled_kernel(
                raw, dynamic=False, compile_options=self._compile_options
            )
            self._muon_impls[cache_key] = impl
        return impl

    def _get_phase_impl(
        self,
        algorithm: MuonAlgorithm,
        phase: Literal["prepare", "apply"],
        cache_key: tuple[Any, ...],
        selected: bool,
    ) -> Callable[..., Any]:
        if selected:
            fn = selection.prepare_ortho if phase == "prepare" else selection.apply_ortho
            raw: Callable[..., Any] = functools.partial(fn, algorithm)
        else:
            raw = algorithm.prepare_ortho if phase == "prepare" else algorithm.apply_ortho
        if not getattr(self, "_compile", True) or torch.compiler.is_compiling():
            return raw
        full_key = (cache_key, phase)
        impl = self._muon_impls.get(full_key)
        if impl is None:
            impl = _make_compiled_kernel(
                raw, dynamic=False, compile_options=self._compile_options
            )
            self._muon_impls[full_key] = impl
        return impl

    def _run_pipelined_dtensor_batches(self, batches: list[_PipelinedBatch]) -> None:
        run_pipelined_dtensor_batches(
            batches,
            get_phase_impl=self._get_phase_impl,
            max_workspace_bytes=self.max_workspace_bytes,
        )

    @staticmethod
    def _reshape_muon_tensor(
        tensor: Tensor, flatten: bool, *, preserve_batch_dims: bool = False
    ) -> Tensor:
        if tensor.ndim > 2:
            if flatten:
                return tensor.reshape(tensor.size(0), -1)
            if tensor.ndim > 3 and not preserve_batch_dims:
                return tensor.flatten(end_dim=-3)
        return tensor

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Keep selection feedback in FP32 even when restoring BF16/FP16 weights."""
        super().load_state_dict(state_dict)
        restore_selection_state_dtypes(state_dict, self.param_groups, self.state)

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        for group in self.param_groups:
            if group["use_muon"]:
                normalize_loaded_muon_group(group, self.state)
            else:
                normalize_loaded_adam_group(group, self.state)
        self._compile = getattr(self, "_compile", True)
        self._compile_options = getattr(self, "_compile_options", None)
        self._init_muon_impl()

    def _new_state_buffer(self, p: Tensor, grad: Tensor, spec: BufferSpec) -> Tensor:
        """Allocate one per-parameter state buffer declared by ``state_spec``."""
        reference = grad if spec.like == "grad" else grad[..., :1]
        dtype = grad.dtype if spec.dtype is None else spec.dtype
        return torch.zeros_like(reference, dtype=dtype, memory_format=torch.preserve_format)

    def _init_muon_param_state(
        self,
        p: Tensor,
        like_grad: Tensor,
        group: dict[str, Any],
        algorithm: MuonAlgorithm,
        ordinal: int = 0,
    ) -> dict[str, Any]:
        state = self.state[p]
        selected = group.get("select_fraction") is not None
        device_step = _needs_device_step(group)
        if len(state) == 0:
            pin = group["foreach"] and p.device.type == "cpu" and torch.cuda.is_available()
            state["step"] = (
                torch.zeros((), dtype=_get_scalar_dtype(), device=p.device)
                if device_step
                else torch.tensor(0.0, dtype=_get_scalar_dtype())
            )
            for key, spec in algorithm.state_spec.items():
                if selected and key == "variance_neuron":
                    state[key] = _new_selection_variance(like_grad, group)
                elif selected and key == "momentum_buffer":
                    state[key] = torch.zeros_like(like_grad, dtype=torch.float32)
                else:
                    state[key] = self._new_state_buffer(p, like_grad, spec)
            if selected and group["select_method"] == "random":
                state["selection_seed"] = torch.tensor(
                    ordinal, device=p.device, dtype=torch.int64
                )
            state["lr_ratio"] = torch.tensor(
                compute_lr_ratio(
                    like_grad.shape[-2], like_grad.shape[-1], group["adjust_lr_fn"]
                ),
                dtype=torch.float32,
                device=p.device,
            )
            if pin:
                for key, value in state.items():
                    state[key] = pin_host_tensor(value)
        elif device_step and state["step"].device != p.device:
            state["step"] = state["step"].to(p.device)
        return state

    def _init_adam_param_state(
        self, p: Tensor, group: dict[str, Any], capturable: bool
    ) -> dict[str, Any]:
        state = self.state[p]
        if len(state) == 0:
            if group["fused"]:
                _device_dtype_check_for_fused(p)
            state["step"] = (
                torch.zeros(
                    (),
                    dtype=_get_scalar_dtype(is_fused=group["fused"]),
                    device=p.device,
                )
                if capturable or group["fused"]
                else torch.tensor(0.0, dtype=_get_scalar_dtype())
            )
            state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            if group["amsgrad"]:
                state["max_exp_avg_sq"] = torch.zeros_like(
                    p, memory_format=torch.preserve_format
                )
        elif (capturable or group["fused"]) and state["step"].device != p.device:
            state["step"] = state["step"].to(p.device)
        return state

    def init_state(self) -> None:
        """Eagerly allocate optimizer state for all parameters before stepping."""
        for group in self.param_groups:
            if group["use_muon"]:
                algorithm = get_algorithm(group.get("algorithm", "muon"))
                flatten = group.get("flatten", False)
                selected = group.get("select_fraction") is not None
                for ordinal, p in enumerate(group["params"]):
                    like_grad = self._reshape_muon_tensor(
                        p.detach(), flatten, preserve_batch_dims=selected
                    )
                    self._init_muon_param_state(p, like_grad, group, algorithm, ordinal)
            else:
                capturable = bool(group.get("capturable", False))
                for p in group["params"]:
                    self._init_adam_param_state(p, group, capturable)

    def _init_muon_group(
        self,
        group: dict[str, Any],
        algorithm: MuonAlgorithm,
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        state_lists: dict[str, list[Tensor]],
        lr_ratios: list[Tensor],
        state_steps: list[Tensor],
    ) -> None:
        flatten = group["flatten"]
        selected = group.get("select_fraction") is not None
        for ordinal, p in enumerate(group["params"]):
            grad = p.grad
            if grad is None:
                continue
            assert not grad.is_sparse, "Muon does not support sparse gradients"
            params_with_grad.append(p)
            grad = self._reshape_muon_tensor(grad, flatten, preserve_batch_dims=selected)
            grads.append(grad)
            state = self._init_muon_param_state(p, grad, group, algorithm, ordinal)
            state["step"] += 1
            for key in state_lists:
                state_lists[key].append(state[key])
            lr_ratios.append(state["lr_ratio"])
            state_steps.append(state["step"])

    def _init_adam_group(
        self,
        group: dict[str, Any],
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        exp_avgs: list[Tensor],
        exp_avg_sqs: list[Tensor],
        max_exp_avg_sqs: list[Tensor],
        state_steps: list[Tensor],
        capturable: bool,
    ) -> None:
        for p in group["params"]:
            if p.grad is None:
                continue
            assert not p.grad.is_sparse, (
                "Adam does not support sparse gradients, please consider SparseAdam instead"
            )
            params_with_grad.append(p)
            grads.append(p.grad)
            state = self._init_adam_param_state(p, group, capturable)
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
            if group["amsgrad"]:
                max_exp_avg_sqs.append(state["max_exp_avg_sq"])
            state_steps.append(state["step"])

    def muon(
        self,
        algorithm: MuonAlgorithm,
        params: list[Tensor],
        grads: list[Tensor],
        state: dict[str, list[Tensor]],
        lr_ratios: list[Tensor],
        *,
        foreach: bool = False,
        cpu_inputs_pinned: bool = False,
        nesterov: bool,
        lr: Tensor | float,
        weight_decay: float | Tensor,
        cautious_wd: bool,
        momentum: float | Tensor,
        ns_steps: int,
        orthogonalization_strategy: OrthogonalizationStrategy,
        maximize: bool,
        split_sizes: tuple[int, ...] | None = None,
        adjust_lr_fn: AdjustLrFn = "original",
        ns_coefficients: NsCoefficients | None = None,
        group_idx: int | None = None,
        pipelined_batches: list[_PipelinedBatch] | None = None,
        **opts: Any,
    ) -> None:
        """Muon-family update for a list of parameters (single-param or foreach driver)."""
        run_muon_driver(
            self,
            algorithm,
            params,
            grads,
            state,
            lr_ratios,
            foreach=foreach,
            cpu_inputs_pinned=cpu_inputs_pinned,
            nesterov=nesterov,
            lr=lr,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            momentum=momentum,
            ns_steps=ns_steps,
            orthogonalization_strategy=orthogonalization_strategy,
            maximize=maximize,
            split_sizes=split_sizes,
            adjust_lr_fn=adjust_lr_fn,
            ns_coefficients=ns_coefficients,
            group_idx=group_idx,
            pipelined_batches=pipelined_batches,
            opts=opts,
        )

    def _step_muon_group(
        self,
        group: dict[str, Any],
        *,
        group_idx: int = 0,
        pipelined_batches: list[_PipelinedBatch] | None = None,
    ) -> None:
        """Process a single Muon param group."""
        algorithm = get_algorithm(group.get("algorithm", "muon"))
        params_with_grad: list[Tensor] = []
        grads: list[Tensor] = []
        state_steps: list[Tensor] = []
        state_lists: dict[str, list[Tensor]] = {key: [] for key in algorithm.state_spec}
        selected = group.get("select_fraction") is not None
        if selected and group["select_method"] != "topk":
            state_lists["step"] = []
            if group["select_method"] == "random":
                state_lists["selection_seed"] = []
        lr_ratios: list[Tensor] = []

        self._init_muon_group(
            group,
            algorithm,
            params_with_grad,
            grads,
            state_lists,
            lr_ratios,
            state_steps,
        )

        muon_impl = (
            self._raw_muon_impl(algorithm)
            if torch.compiler.is_compiling()
            else self._get_muon_impl(algorithm)
        )
        cpu_inputs_pinned = (
            not torch.compiler.is_compiling()
            and group["foreach"]
            and bool(params_with_grad)
            and params_with_grad[0].device.type == "cpu"
            and all(
                type(t) in (Tensor, torch.nn.Parameter) and t.is_pinned()
                for tensors in (params_with_grad, grads, *state_lists.values(), lr_ratios)
                for t in tensors
            )
        )
        extra_kwargs: dict[str, Any] = (
            {"group_idx": group_idx, "pipelined_batches": pipelined_batches}
            if pipelined_batches is not None
            else {}
        )
        if selected:
            extra_kwargs.update({k: group[k] for k in SELECTION_DEFAULTS})
        muon_impl(
            params_with_grad,
            grads,
            state_lists,
            lr_ratios,
            foreach=group["foreach"],
            cpu_inputs_pinned=cpu_inputs_pinned,
            nesterov=group["nesterov"],
            lr=group["lr"],
            weight_decay=group["wd"],
            cautious_wd=group["use_cautious_wd"],
            momentum=group["momentum"],
            ns_steps=group["ns_steps"],
            ns_coefficients=group["ns_coefficients"],
            orthogonalization_strategy=group["orthogonalization_strategy"],
            maximize=group["maximize"],
            split_sizes=group["split_sizes"],
            adjust_lr_fn=group["adjust_lr_fn"],
            **extra_kwargs,
            **{key: group[key] for key in algorithm.options},
        )

    def _apply_adamc_decay(
        self,
        group: dict[str, Any],
        params_with_grad: list[Tensor],
        lr: Any,
        weight_decay: Any,
        capturable: bool,
    ) -> Any:
        """Apply AdamC corrected weight decay (lr^2 / max_lr * wd)."""
        if not (torch.is_tensor(lr) or capturable):
            return weight_decay * lr / group["max_lr"]
        if params_with_grad and (torch.is_tensor(weight_decay) or weight_decay != 0):
            by_device: dict[torch.device, list[Tensor]] = {}
            for p in params_with_grad:
                by_device.setdefault(p.device, []).append(p)
            max_lr = float(group["max_lr"])
            for dev, dev_params in by_device.items():
                lr_dev = self._resolve_scalar_tensor(("adamc_lr", dev), lr, dev)
                if torch.is_tensor(weight_decay):
                    wd_dev = self._resolve_scalar_tensor(("adamc_wd", dev), weight_decay, dev)
                    decay_factor = 1.0 - (lr_dev * lr_dev) * (wd_dev / max_lr)
                else:
                    decay_factor = 1.0 - (lr_dev * lr_dev) * (float(weight_decay) / max_lr)
                for p in dev_params:
                    p.mul_(decay_factor)
        return 0.0

    def _step_adam_group(self, group: dict[str, Any]) -> None:
        """Process a single Adam/AdamW/AdamC param group."""
        params_with_grad: list[Tensor] = []
        grads: list[Tensor] = []
        state_steps: list[Tensor] = []
        exp_avgs: list[Tensor] = []
        exp_avg_sqs: list[Tensor] = []
        max_exp_avg_sqs: list[Tensor] = []
        beta1, beta2 = group["betas"]
        capturable = bool(group.get("capturable", False)) or torch.compiler.is_compiling()

        self._init_adam_group(
            group,
            params_with_grad,
            grads,
            exp_avgs,
            exp_avg_sqs,
            max_exp_avg_sqs,
            state_steps,
            capturable,
        )

        lr = group["lr"]
        weight_decay = group["wd"]
        if group.get("algorithm") == "adamc":
            weight_decay = self._apply_adamc_decay(
                group, params_with_grad, lr, weight_decay, capturable
            )
        if not group["fused"] and not capturable:
            lr = float(lr) if torch.is_tensor(lr) else lr
            weight_decay = (
                float(weight_decay) if torch.is_tensor(weight_decay) else weight_decay
            )

        adam(
            params_with_grad,
            grads,
            exp_avgs,
            exp_avg_sqs,
            max_exp_avg_sqs,
            state_steps,
            amsgrad=group["amsgrad"],
            has_complex=group["has_complex"],
            beta1=beta1,
            beta2=beta2,
            lr=lr,
            weight_decay=weight_decay,
            eps=group["eps"],
            maximize=group["maximize"],
            capturable=capturable,
            differentiable=False,
            fused=group["fused"],
            foreach=group["foreach"],
            grad_scale=getattr(self, "grad_scale", None),
            found_inf=getattr(self, "found_inf", None),
            decoupled_weight_decay=group["decoupled_weight_decay"],
        )

    # Muon always runs non-differentiable updates. The PyTorch helper for
    # toggling differentiability forces two Dynamo graph breaks per step.
    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        pipelined_batches: list[_PipelinedBatch] | None = (
            None if torch.compiler.is_compiling() else []
        )
        for group_idx, group in enumerate(self.param_groups):
            if group["use_muon"]:
                self._step_muon_group(
                    group, group_idx=group_idx, pipelined_batches=pipelined_batches
                )
            else:
                self._step_adam_group(group)

        if pipelined_batches:
            self._run_pipelined_dtensor_batches(pipelined_batches)

        return loss
