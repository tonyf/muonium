from collections.abc import Sequence
from dataclasses import dataclass
import functools
import math
import types
from typing import Any, Literal, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.optim.adam import adam
from torch.optim.optimizer import (
    _device_dtype_check_for_fused,
    _get_scalar_dtype,
)

from muonium.orthogonalize import (
    NsCoefficients,
    OrthogonalizationStrategy,
    normalize_ns_coefficients,
)
from muonium.orthogonalize.orthogonalize import (
    _FP16_STRATEGIES,
    _contiguous_stride,
    _resolve_eps,
    _resolve_steps_and_coefficients,
    finish_forward_and_compute_ortho,
    finish_reverse_ortho,
    plan_dtensor_batch_comm,
    start_forward_ortho,
    start_reverse_ortho,
)
from muonium.utils import group_tensors_by_shape, move_tensors_to_device
from muonium.utils.foreach import (
    _copy_after_sync_,
    _offload_copy_back_,
    pin_host_tensor,
    to_pinned_cpu,
)

from .algorithms import (
    AdjustLrFn,
    BufferSpec,
    MuonAlgorithm,
    MuonBaseline,
    MuonC,
    compute_lr_ratio,
    get_algorithm,
    selection,
)
from .algorithms.base import (
    ADAM_ALGORITHMS,
    SELECTION_DEFAULTS,
    PackedDTensorBatch,
    resolve_adjust_lr_fn,
)


def _register_dtensor_foreach_ops():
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
        def _(op_schema):
            arg = op_schema.args_schema[0]
            return TupleStrategy(
                [
                    OpStrategy(
                        [OpSpec(s.output_specs, (s.output_specs,)) for s in c.strategies]
                    )
                    for c in arg.children
                ]
            )

        setattr(op, "_dtensor_registered", True)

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
            setattr(lerp_op, "_dtensor_registered", True)


_register_dtensor_foreach_ops()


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
    fn,
    *,
    dynamic: bool = False,
    compile_options: dict[str, Any] | None = None,
):
    """Compile ``fn`` with a fresh code object so distinct batches avoid cache collisions."""

    def _compiled_entry(*args, **kwargs):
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
    groups: dict[tuple, list[int]] = {}
    for idx, (param, grad) in enumerate(zip(params, grads, strict=True)):
        dt_key = (_dtensor_key(param), _dtensor_key(grad))
        state_dtypes = tuple(state_lists[key][idx].dtype for key in state_lists)
        groups.setdefault(
            (param.device, param.dtype, grad.dtype, state_dtypes, dt_key), []
        ).append(idx)

    homogeneous_groups = []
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


_DEFAULT_AUTO_BATCH_BYTES = 256 * 1024 * 1024
_DEFAULT_WORKSPACE_BYTES = 128 * 1024 * 1024
# Leave room for previous reverse, current compute and next forward.
_PIPELINE_SLOTS = 3
_DEFAULT_PIPELINE_BYTES = _PIPELINE_SLOTS * 192 * 1024 * 1024


def _needs_device_step(group: dict) -> bool:
    # Cyclic and random selection consume the counter on the parameter's
    # device even when the optimizer isn't captured in a CUDA graph.
    return group.get("capturable", False) or (
        group.get("select_fraction") is not None and group["select_method"] != "topk"
    )


def _new_selection_variance(grad: Tensor, group: dict) -> Tensor:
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


def _max_local_shape(tensor: Tensor, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Largest local extent of a (possibly reduced) input across all ranks."""
    if isinstance(tensor, DTensor) and all(
        isinstance(pl, (Shard, Replicate)) for pl in tensor.placements
    ):
        sizes = list(shape)
        mesh = tensor.device_mesh
        for axis, placement in enumerate(tensor.placements):
            if isinstance(placement, Shard):
                s = mesh.size(axis)
                if s > 1:
                    sizes[placement.dim] = (sizes[placement.dim] + s - 1) // s
        return tuple(sizes)
    return shape


def _max_local_bf16_bytes(tensor: Tensor, shape: tuple[int, ...] | None = None) -> int:
    return math.prod(_max_local_shape(tensor, shape or tensor.shape)) * 2


def _ortho_compute_bytes(
    shape: tuple[int, ...], matrices: int, fp32_input: bool = False
) -> int:
    # Retained input, normalized iterate, next iterate and two square Gram buffers.
    m, n = shape[-2:]
    input_bytes = 4 if fp32_input else 2
    return matrices * ((input_bytes + 4) * m * n + 4 * min(m, n) ** 2)


def _batch_workspace_bytes(
    sample: Tensor,
    count: int,
    shape: tuple[int, ...] | None = None,
    local: bool = False,
    fp32_input: bool = False,
) -> int:
    """Estimate peak workspace on the busiest rank, independent of rank ID."""
    shape = shape or sample.shape
    if local:
        local_shape = _max_local_shape(sample, shape)
        return _ortho_compute_bytes(
            local_shape, count * math.prod(local_shape[:-2]), fp32_input
        )
    matrices = count * math.prod(shape[:-2])
    if isinstance(sample, DTensor) and all(
        isinstance(pl, (Shard, Replicate)) for pl in sample.placements
    ):
        has_comm, owners, total, _ = plan_dtensor_batch_comm(sample, count)
        fp32_input = fp32_input and not has_comm
        matrices = (total + owners - 1) // owners
    # Redistribution can start with a larger local stack (e.g. Replicate).
    return max(
        _ortho_compute_bytes(shape, matrices, fp32_input),
        2 * count * _max_local_bf16_bytes(sample, shape),
    )


def _resolve_batch_size(
    batch_size: int | Literal["auto"] | None,
    sample: Tensor,
    count: int,
    max_batch_bytes: int | None = None,
    max_workspace_bytes: int | None = None,
    *,
    ortho_shape: tuple[int, ...] | None = None,
    local: bool = False,
    fp32_input: bool = False,
) -> int:
    """Resolve effective foreach batch size, auto-chunking distributed DTensor batches."""
    if count <= 1:
        return count
    if isinstance(batch_size, int) and not isinstance(batch_size, bool):
        return min(count, batch_size)
    is_distributed_dtensor = isinstance(sample, DTensor) and sample.device_mesh.size() > 1
    if batch_size is None and not is_distributed_dtensor and max_workspace_bytes is None:
        return count

    budget = _DEFAULT_AUTO_BATCH_BYTES if max_batch_bytes is None else max_batch_bytes
    per_tensor_bytes = _max_local_bf16_bytes(sample, ortho_shape)

    def workspace(n: int) -> int:
        return _batch_workspace_bytes(sample, n, ortho_shape, local, fp32_input)

    limit = _DEFAULT_WORKSPACE_BYTES if max_workspace_bytes is None else max_workspace_bytes
    plan = None
    if (
        is_distributed_dtensor
        and not local
        and all(isinstance(pl, (Shard, Replicate)) for pl in sample.placements)
    ):
        plan = plan_dtensor_batch_comm(sample, count)
        if plan[0]:
            window = max_workspace_bytes or _DEFAULT_PIPELINE_BYTES
            # Preserve a whole matrix per owner even under a tight target.
            limit = min(window, max(window // _PIPELINE_SLOTS, workspace(1)))
    if fp32_input and (plan is None or not plan[0]):
        per_tensor_bytes *= 2
    max_chunk = min(count, max(1, budget // max(1, per_tensor_bytes)))
    if workspace(max_chunk) > limit:
        # Matrix ownership changes in whole units. One tensor is the minimum
        # batch even when it exceeds the target.
        low, high = 1, max_chunk
        while low < high:
            mid = (low + high + 1) // 2
            if workspace(mid) <= limit:
                low = mid
            else:
                high = mid - 1
        max_chunk = low
    if max_chunk >= count:
        return count

    if plan is not None:
        has_comm, active_mesh_size, g_total, uniform_e = plan
        if has_comm and uniform_e and active_mesh_size > 1:
            e_loc = max(1, g_total // count)
            align = active_mesh_size // math.gcd(active_mesh_size, e_loc)
            if align > 1 and max_chunk >= align:
                aligned_max = (max_chunk // align) * align
                if count % align == 0:
                    n_chunks = (count + aligned_max - 1) // aligned_max
                    chunks_of_align = (count // align + n_chunks - 1) // n_chunks
                    return chunks_of_align * align
                return aligned_max

    n_chunks = (count + max_chunk - 1) // max_chunk
    return (count + n_chunks - 1) // n_chunks


@dataclass
class _PipelinedBatch:
    """Deferred multi-rank CUDA DTensor batch scheduled across param groups."""

    algorithm: MuonAlgorithm
    params: list[Tensor]
    grads: list[Tensor]
    state: dict[str, list[Tensor]]
    lr_ratios: list[Tensor]
    cache_key: tuple[Any, ...]
    lr: Tensor
    weight_decay: Tensor
    momentum: Tensor
    cautious_wd: bool
    nesterov: bool
    maximize: bool
    ns_steps: int
    orthogonalization_strategy: OrthogonalizationStrategy
    adjust_lr_fn: AdjustLrFn
    ns_coefficients: NsCoefficients | None
    resolved_steps: int
    resolved_eps: float
    schedule: NsCoefficients | None
    apply_wd: bool
    resolved_opts: dict[str, Any]
    mesh: Any
    has_comm: bool
    active_mesh_size: int
    g_total: int
    uniform_e: bool
    compute_bytes: int = 0
    staging_bytes: int = 0
    apply_has_collective: bool = False


def _wave_workspace_bytes(wave: list[tuple[_PipelinedBatch, int]]) -> tuple[int, int]:
    """Return the peak during orthogonalization and the staging retained during comm."""
    # Packed batches have disjoint owners. Every rank stages all the transfers.
    staging = sum(b.staging_bytes for b, _ in wave)
    return max(b.compute_bytes for b, _ in wave) + staging, staging


def _build_pipelined_waves(
    batches: list[_PipelinedBatch],
    max_wave_batches: int = 8,
    *,
    workspace_limit: int | None = None,
) -> list[list[tuple[_PipelinedBatch, int]]]:
    """Group underfilled batches into rotating-owner waves and interleave local compute."""
    local_waves: list[list[tuple[_PipelinedBatch, int]]] = []
    comm_waves: list[list[tuple[_PipelinedBatch, int]]] = []
    mesh_offsets: dict[tuple[int, int], int] = {}
    open_wave: dict[tuple[int, int], tuple[list[tuple[_PipelinedBatch, int]], int]] = {}

    for b in batches:
        if not b.has_comm:
            local_waves.append([(b, 0)])
            continue
        key = (id(b.mesh), b.active_mesh_size)
        if b.uniform_e and b.g_total < b.active_mesh_size:
            offset = mesh_offsets.get(key, 0)
            cur_wave, used = open_wave.get(key, ([], 0))
            if cur_wave and (
                used + b.g_total > b.active_mesh_size
                or len(cur_wave) >= max_wave_batches
                or (
                    workspace_limit is not None
                    and _wave_workspace_bytes([*cur_wave, (b, offset)])[0] > workspace_limit
                )
            ):
                comm_waves.append(cur_wave)
                cur_wave, used = [], 0
            cur_wave.append((b, offset))
            open_wave[key] = (cur_wave, used + b.g_total)
            mesh_offsets[key] = (offset + b.g_total) % b.active_mesh_size
        elif b.uniform_e and b.g_total % b.active_mesh_size != 0:
            if key in open_wave:
                comm_waves.append(open_wave.pop(key)[0])
            offset = mesh_offsets.get(key, 0)
            comm_waves.append([(b, offset)])
            mesh_offsets[key] = (offset + b.g_total) % b.active_mesh_size
        else:
            if key in open_wave:
                comm_waves.append(open_wave.pop(key)[0])
            comm_waves.append([(b, 0)])

    for cur_wave, _ in open_wave.values():
        comm_waves.append(cur_wave)

    if not local_waves:
        return comm_waves
    if not comm_waves:
        return local_waves

    waves: list[list[tuple[_PipelinedBatch, int]]] = []
    n_max = max(len(local_waves), len(comm_waves))
    for i in range(n_max):
        if i < len(local_waves):
            waves.append(local_waves[i])
        if i < len(comm_waves):
            waves.append(comm_waves[i])
    return waves


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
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
    ):
        """
        Unified Muon + Adam optimizer.

        Args:
            params: An iterable of parameters or an iterable of param-group dicts.
                Each param-group dict can have an optional "algorithm" key:
                - "adamw" or "adam": Use Adam/AdamW for this group
                - "adamc": AdamW with corrected weight decay
                  (https://arxiv.org/abs/2506.02285): decay scaled by
                  ``lr / max_lr``; ``max_lr`` defaults to the group's ``lr``
                - "muon" or omitted: Use Muon for this group (default)
                - any registered Muon variant name (e.g. "normuon"); see
                  ``muonium.register_muon_algorithm``. Variant-specific
                  hyperparameters (e.g. NorMuon's ``muon_beta2``) are set in the
                  group dict alongside ``algorithm``.
                Muon-family groups may also set:
                - ``flatten`` (default False): whether to flatten 3D+ tensors to
                  2D for the Muon update. False treats them as batches of 2D
                  matrices, each orthogonalized independently (leading dims fold
                  into the batch); True collapses them to one ``(dim0, -1)``
                  matrix — use this for convolutional layers.
                - ``split_sizes`` (2D params only): orthogonalize row blocks of
                  a fused weight (e.g. QKV) independently, as separate
                  parameters would be.
            lr: Default learning rate
            wd: Default weight decay
            use_cautious_wd: Use cautious weight decay for Muon groups. When enabled,
                weight decay is only applied when the update and parameter have the
                same sign (i.e., when u * p > 0). This is an addition to the original
                Muon, which has no cautious variant; set to False for plain
                (non-cautious) decoupled weight decay.
            momentum: Muon momentum
            nesterov: Use Nesterov momentum for Muon
            ns_steps: Number of orthogonalization steps for Muon (defaults to
                ``len(ns_coefficients)`` when custom ``ns_coefficients`` are
                provided, otherwise ``5``)
            ns_coefficients: Optional custom ``(a, b, c)`` coefficient schedule
                for orthogonalization (e.g. an 8-step Polar Express schedule).
                A 1-entry schedule repeats for ``ns_steps`` iterations;
                multi-entry schedules supply per-step coefficients with no
                implicit 1.02 norm factor.
            orthogonalization_strategy: Algorithm for computing zero-power/sign of gradients:
                - "newton_schulz": Classic Newton-Schulz iteration
                - "polar_express": Polar Express algorithm (arxiv.org/pdf/2505.16932) (default)
                - "polar_express_fp16": FP32 normalization and FP16 iteration
                - "gram_restart_fp16": FP16 Gram iteration with restart after step two
            adjust_lr_fn: Shape-based LR scaling rule for Muon groups (``None`` maps to
                ``"original"``):
                - "original": ``sqrt(max(1, M / N))`` (default)
                - "spectral_unclamped": ``sqrt(M / N)``
                - "match_rms_adamw": ``0.2 * sqrt(max(M, N))``
            select_fraction: Default None disables selection and preserves the
                algorithm's ordinary update. A fraction in (0, 1] enables FP32
                additive error feedback on muon, muonc, normuon, muonh, normuonh
                and dimuon. Only selected entries decay by momentum. Selection
                bypasses Nesterov and fused_gemm and cannot use split_sizes.
                Override any selection option per group. Use None for Adam groups.
            select_method: Rank by squared L2 norm ("topk"), rotate a fixed window
                ("cyclic"), or draw a reproducible subset shared by TP peers ("random").
            select_dim: "row" or "col". "auto" chooses rows on Shard(0) and the
                shorter matrix axis otherwise. Each expert is selected separately.
            select_align: Round the selected count up to a multiple of this positive
                integer, capped at the available extent. The default is 64.
            select_scope: "local" selects and orthogonalizes each shard independently.
                "global" joins fixed per-shard quotas for distributed orthogonalization.
            select_wd_scope: Apply weight decay to "all" or only "selected" entries.
                Cautious decay skips zero directions. Hyperball ignores decay.
            amsgrad: Use AMSGrad for Adam
            adam_betas: Beta parameters for Adam
            adam_eps: Epsilon for Adam
            is_adamw: Use decoupled weight decay (AdamW) vs coupled (Adam)
            fused_adam: Use fused Adam kernel
            maximize: Maximize instead of minimize
            foreach: Batch the Muon-family update with ``torch._foreach_*`` ops,
                grouping params by (device, dtype, shape). ``None`` (default)
                enables it per group when every param lives on CUDA. Explicit
                ``True`` also opts CPU(-offloaded) groups into a CUDA round trip
                per batch; requires CUDA. Overridable per param group (the group
                key also controls foreach ``zero_grad``, as in torch.optim).
            batch_size: Maximum tensors per foreach batch. An integer sets an exact
                cap; ``"auto"`` bounds per-rank BF16 staging memory (~256 MiB);
                ``None`` (default) auto-chunks multi-rank DTensor batches and leaves
                single-device batches unbounded.
            max_workspace_bytes: Per-rank BF16 workspace target for automatic batching
                (default 128 MiB locally, 576 MiB for the pipeline, expanding
                for large waves). Setting this enables automatic batching on a single device.
                Integer batch_size takes precedence. A single tensor,
                allocator overhead and algorithm-specific temporaries may exceed it.
            capturable: Keep optimizer state ``step`` and single-device CUDA
                ``lr`` tensors on CUDA so ``step()`` is safe under CUDA Graphs
                and outer ``torch.compile(optimizer.step)``.
            compile: Enable internal ``torch.compile`` on homogeneous Muon
                batches (default ``True``). Set to ``False`` to run eager
                without compiling internal kernels.
            compile_options: Optional keyword arguments forwarded to
                ``torch.compile`` when compiling internal Muon batches (e.g.
                ``{"mode": "reduce-overhead"}``).
        """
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
        if batch_size is not None and batch_size != "auto":
            if (
                not isinstance(batch_size, int)
                or isinstance(batch_size, bool)
                or batch_size <= 0
            ):
                raise ValueError(
                    f"batch_size must be a positive int, 'auto', or None, got {batch_size!r}."
                )
        self.foreach = foreach
        if max_workspace_bytes is not None and (
            type(max_workspace_bytes) is not int or max_workspace_bytes <= 0
        ):
            raise ValueError("max_workspace_bytes must be a positive integer or None")
        self.max_workspace_bytes = max_workspace_bytes
        self.batch_size = batch_size
        self.capturable = capturable
        self._compile = compile
        self._compile_options = (
            dict(compile_options) if compile_options is not None else None
        )

        param_groups: list[dict] = []

        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= adam_eps:
            raise ValueError(f"Invalid epsilon value: {adam_eps}")
        if not 0.0 <= adam_betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {adam_betas[0]}")
        if not 0.0 <= adam_betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {adam_betas[1]}")

        if isinstance(params, dict):
            raise TypeError(
                "params must be an iterable of parameters or "
                "an iterable of param-group dicts, not a single dict."
            )

        params = list(params)
        if len(params) == 0:
            raise ValueError("optimizer got an empty parameter list")

        if not isinstance(params[0], dict):
            params = [{"params": params}]

        for group in params:
            algorithm = cast(str, group.get("algorithm", "muon")).lower()
            if "params" not in group:
                raise ValueError("Param group dict must have a 'params' key")

            group["params"] = list(group["params"])
            if len(group["params"]) == 0:
                continue

            if algorithm in ADAM_ALGORITHMS:
                param_groups.append(self._build_adam_group(group))
            else:
                param_groups.append(self._build_muon_group(group, get_algorithm(algorithm)))

        super().__init__(param_groups, {"differentiable": False})
        self._compile = getattr(self, "_compile", True)
        self._compile_options = getattr(self, "_compile_options", None)
        self._init_muon_impl()

    def _init_muon_impl(self) -> None:
        """Reset the cache of compiled per-batch / per-tensor Muon kernels.

        Kernels are compiled lazily on first use so groups added after
        construction — or loaded from checkpoints — get fresh compiled entries.
        """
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

    def _raw_muon_impl(self, algorithm: MuonAlgorithm):
        """The uncompiled update entry point with the algorithm bound."""
        return functools.partial(self.muon, algorithm)

    def _get_muon_impl(self, algorithm: MuonAlgorithm):
        return self._raw_muon_impl(algorithm)

    def _get_batch_impl(
        self, algorithm: MuonAlgorithm, mode: str, cache_key: tuple[Any, ...], selected: bool
    ):
        if selected:
            fn = selection.foreach_update if mode == "foreach" else selection.update
            raw = functools.partial(fn, algorithm)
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
    ):
        if selected:
            fn = selection.prepare_ortho if phase == "prepare" else selection.apply_ortho
            raw = functools.partial(fn, algorithm)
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
        """Execute multi-rank CUDA DTensor batches with rotating owners & depth-2 overlap."""
        if not batches:
            return
        limit = self.max_workspace_bytes
        waves = _build_pipelined_waves(batches, workspace_limit=limit)
        peaks, staging = zip(*(_wave_workspace_bytes(wave) for wave in waves), strict=True)
        if limit is None:
            # Keep room for one compute wave and its two neighbors even for
            # indivisible large matrices. Never expand an explicit budget.
            limit = max(_DEFAULT_PIPELINE_BYTES, max(peaks) + 2 * max(staging))

        def launch_wave_fwd(
            wave: list[tuple[_PipelinedBatch, int]],
        ) -> list[tuple[_PipelinedBatch, Any, Any]]:
            items: list[tuple[_PipelinedBatch, Any, Any]] = []
            for b, owner_offset in wave:
                selected = "select_fraction" in b.resolved_opts
                prepare_fn = self._get_phase_impl(b.algorithm, "prepare", b.cache_key, selected)
                pack_opts = (
                    {
                        "pack": b.has_comm
                        or b.orthogonalization_strategy not in _FP16_STRATEGIES,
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

        def compute_wave(
            items: list[tuple[_PipelinedBatch, Any, Any]],
        ) -> None:
            for b, _ctx, handle in items:
                finish_forward_and_compute_ortho(
                    handle,
                    strategy=b.orthogonalization_strategy,
                    steps=b.resolved_steps,
                    eps=b.resolved_eps,
                    use_triton=True,
                    schedule=b.schedule,
                )

        def finish_wave_rev_and_apply(
            items: list[tuple[_PipelinedBatch, Any, Any]],
        ) -> None:
            for b, ctx, handle in items:
                ortho_out = finish_reverse_ortho(handle)
                apply_fn = self._get_phase_impl(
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

        def wave_has_comm(wave: list[tuple[_PipelinedBatch, int]]) -> bool:
            return any(b.has_comm for b, _ in wave)

        cur = None
        prev = None
        for i, wave in enumerate(waves):
            if cur is None:
                cur = launch_wave_fwd(wave)
            # A forward transfer can fit alongside the previous reverse even
            # when we must finish that reverse before starting computation.
            if prev is not None and staging[i - 1] + peaks[i] > limit:
                finish_wave_rev_and_apply(prev)
                prev = None
            live = peaks[i] + (staging[i - 1] if prev is not None else 0)
            nxt = None
            overlap_reverse = False
            if i + 1 < len(waves):
                next_wave = waves[i + 1]
                next_comm = wave_has_comm(next_wave)
                if next_comm and live + staging[i + 1] <= limit:
                    nxt = launch_wave_fwd(next_wave)
                # A local neighbor holds its input as soon as we prepare it.
                # A communicating neighbor needs only its staging until compute.
                next_bytes = staging[i + 1] if next_comm else peaks[i + 1]
                overlap_reverse = wave_has_comm(wave) and staging[i] + next_bytes <= limit

            compute_wave(cur)
            # A global normalization reduction queued behind cur's reverse
            # would also stall the next compute on that unrelated exchange.
            if prev is not None and any(b.apply_has_collective for b, _, _ in prev):
                finish_wave_rev_and_apply(prev)
                prev = None
            for _b, _ctx, handle in cur:
                start_reverse_ortho(handle)
            if prev is not None:
                finish_wave_rev_and_apply(prev)
            if overlap_reverse:
                prev = cur
            else:
                finish_wave_rev_and_apply(cur)
                prev = None
            cur = nxt

    @staticmethod
    def _validate_split_sizes(group: dict) -> tuple[int, ...] | None:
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

    def _build_muon_group(self, group: dict, algorithm: MuonAlgorithm):
        selection_opts = {k: group.get(k, getattr(self, k)) for k in SELECTION_DEFAULTS}
        selection.validate_options(group, algorithm, selection_opts)
        for p in group["params"]:
            algorithm.validate_param(p)

        # Resolve the execution strategy to a concrete bool at build time. Auto
        # (None) matches torch.optim: batch only when every param already lives
        # on CUDA — explicit foreach=True opts CPU(-offloaded) params into the
        # per-batch CUDA round trip.
        foreach = group.get("foreach", self.foreach)
        if foreach is None:
            foreach = all(p.is_cuda for p in group["params"])

        strategy = group.get(
            "orthogonalization_strategy", self.orthogonalization_strategy
        )
        ns_coefficients = normalize_ns_coefficients(
            group.get("ns_coefficients", self.ns_coefficients)
        )
        if "ns_steps" in group:
            ns_steps = group["ns_steps"]
        elif (
            "ns_coefficients" in group
            and ns_coefficients is not None
            and not self._ns_steps_explicit
        ):
            ns_steps = len(ns_coefficients)
        else:
            ns_steps = self.ns_steps
        if ns_coefficients is not None:
            _resolve_steps_and_coefficients(strategy, ns_steps, ns_coefficients)

        capturable = bool(group.get("capturable", self.capturable))
        target_dev = self._single_cuda_device(group["params"]) if capturable else None
        lr_val = group.get("lr", self.lr)
        if target_dev is not None:
            lr_tensor = (
                lr_val.to(device=target_dev, dtype=torch.float32).reshape(())
                if torch.is_tensor(lr_val)
                else torch.tensor(float(lr_val), dtype=torch.float32, device=target_dev)
            )
        else:
            lr_tensor = torch.tensor(lr_val)

        built = {
            "params": group["params"],
            "algorithm": algorithm.name,
            "use_muon": True,
            "lr": lr_tensor,
            "wd": group.get("wd", self.wd),
            "use_cautious_wd": group.get("use_cautious_wd", self.use_cautious_wd),
            "momentum": group.get("momentum", self.momentum),
            "nesterov": group.get("nesterov", self.nesterov),
            "ns_steps": ns_steps,
            "ns_coefficients": ns_coefficients,
            "orthogonalization_strategy": strategy,
            "adjust_lr_fn": resolve_adjust_lr_fn(
                group.get("adjust_lr_fn", self.adjust_lr_fn)
            ),
            "maximize": group.get("maximize", self.maximize),
            "flatten": group.get("flatten", False),
            "split_sizes": self._validate_split_sizes(group),
            **selection_opts,
            # Selects the batched foreach driver in muon(); also consumed by the
            # base Optimizer's foreach zero_grad, as in torch.optim.
            "foreach": foreach,
            "capturable": capturable,
        }
        # Variant-specific hyperparameters travel in the group dict; unset ones
        # fall back to the algorithm's declared defaults.
        for key, default in algorithm.options.items():
            built[key] = group.get(key, default)
        if built["select_fraction"] is not None and "fused_gemm" in built:
            built["fused_gemm"] = False
        algorithm.resolve_options(built)
        if self._cpu_offload_group(built) and built["lr"].device.type == "cpu":
            built["lr"] = built["lr"].pin_memory()
        return built

    @staticmethod
    def _single_cuda_device(params: list[Tensor]) -> torch.device | None:
        devs = {p.device for p in params}
        if len(devs) == 1:
            dev = next(iter(devs))
            if dev.type == "cuda":
                return dev
        return None

    @staticmethod
    def _reshape_muon_tensor(
        tensor: Tensor, flatten: bool, *, preserve_batch_dims: bool = False
    ) -> Tensor:
        if tensor.ndim > 2:
            if flatten:
                # Opt-in (e.g. conv weights): collapse to a single 2D matrix.
                return tensor.reshape(tensor.size(0), -1)
            if tensor.ndim > 3 and not preserve_batch_dims:
                # Batches of 2D matrices: fold leading dims into one batch dim.
                return tensor.flatten(end_dim=-3)
        return tensor

    @staticmethod
    def _cpu_offload_group(group: dict) -> bool:
        return (
            group["foreach"]
            and any(p.device.type == "cpu" for p in group["params"])
            and torch.cuda.is_available()
        )

    def _build_adam_group(self, group: dict):
        algorithm = cast(str, group.get("algorithm", "adamw")).lower()
        if group.get("select_fraction", self.select_fraction) is not None:
            raise ValueError(f"select_fraction is incompatible with {algorithm}")
        capturable = bool(group.get("capturable", self.capturable))
        target_dev = self._single_cuda_device(group["params"]) if capturable else None
        lr_val = group.get("lr", self.lr)
        if target_dev is not None:
            lr_entry: Any = (
                lr_val.to(device=target_dev, dtype=torch.float32).reshape(())
                if torch.is_tensor(lr_val)
                else torch.tensor(float(lr_val), dtype=torch.float32, device=target_dev)
            )
        else:
            lr_entry = lr_val

        built = {
            "params": group["params"],
            "algorithm": algorithm,
            "use_muon": False,
            "lr": lr_entry,
            "wd": group.get("wd", self.wd),
            "amsgrad": group.get("amsgrad", self.amsgrad),
            "betas": group.get("betas", self.adam_betas),
            "eps": group.get("eps", self.adam_eps),
            "decoupled_weight_decay": group.get(
                "decoupled_weight_decay", self.is_adamw and algorithm == "adamw"
            ),
            "fused": group.get("fused", self.fused_adam),
            "foreach": group.get("foreach", self.foreach_adam),
            "capturable": capturable,
            "maximize": group.get("maximize", self.maximize),
            "has_complex": any(torch.is_complex(p) for p in group["params"]),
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

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Keep selection feedback in FP32 even when restoring BF16/FP16 weights."""
        super().load_state_dict(state_dict)
        # Optimizer.load_state_dict casts all state except step to the weight
        # dtype, including integer seeds. Recover the original values, since
        # upcasting the rounded tensors would lose deferred gradient signal.
        for saved, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            if group.get("select_fraction") is None:
                continue
            for key, p in zip(saved["params"], group["params"], strict=True):
                for name, value in state_dict["state"].get(key, {}).items():
                    if not isinstance(value, Tensor):
                        continue
                    current = self.state[p][name]
                    # PyTorch can reuse same-device tensors, including the
                    # in-place step counter, which may live on the CPU.
                    if current is value:
                        value = current.clone()
                    elif name != "step" and current.dtype != value.dtype:
                        value = value.to(device=p.device, copy=True)
                    else:
                        continue
                    if self._cpu_offload_group(group) and p.device.type == "cpu":
                        value = pin_host_tensor(value)
                    self.state[p][name] = value

    def __setstate__(self, state):
        super().__setstate__(state)

        for group in self.param_groups:
            # Muon state initialization
            if group["use_muon"]:
                group.setdefault("algorithm", "muon")
                algorithm = get_algorithm(group["algorithm"])
                group["ns_coefficients"] = normalize_ns_coefficients(
                    group.get("ns_coefficients")
                )
                group.setdefault(
                    "ns_steps",
                    len(group["ns_coefficients"])
                    if group["ns_coefficients"] is not None
                    else 5,
                )
                group.setdefault("nesterov", True)
                group.setdefault("flatten", False)
                group.setdefault("use_cautious_wd", True)
                group.setdefault("orthogonalization_strategy", "polar_express")
                group["adjust_lr_fn"] = resolve_adjust_lr_fn(
                    group.get("adjust_lr_fn", "original")
                )
                group.setdefault("maximize", False)
                group.setdefault("split_sizes", None)
                if "foreach" not in group:
                    group["foreach"] = all(p.is_cuda for p in group["params"])
                for key, default in algorithm.options.items():
                    group.setdefault(key, default)
                if not torch.is_tensor(group["lr"]):
                    group["lr"] = torch.tensor(float(group["lr"]))
                capturable = bool(group.setdefault("capturable", False))
                target_dev = (
                    self._single_cuda_device(group["params"]) if capturable else None
                )
                if target_dev is not None and group["lr"].device != target_dev:
                    group["lr"] = (
                        group["lr"]
                        .to(device=target_dev, dtype=torch.float32)
                        .reshape(())
                    )
                for key, default in SELECTION_DEFAULTS.items():
                    group.setdefault(key, default)
                selection.validate_options(group, algorithm, group)
                device_step = _needs_device_step(group)
                algorithm.resolve_options(group)

                offload = self._cpu_offload_group(group)
                if offload and group["lr"].device.type == "cpu":
                    group["lr"] = group["lr"].pin_memory()
                for p in group["params"]:
                    p_state = self.state.get(p, [])
                    if len(p_state) != 0:
                        if not torch.is_tensor(p_state["step"]):
                            step_val = float(p_state["step"])
                            p_state["step"] = (
                                torch.tensor(
                                    step_val,
                                    dtype=_get_scalar_dtype(),
                                    device=p.device,
                                )
                                if device_step
                                else torch.tensor(step_val)
                            )
                        elif device_step and p_state["step"].device != p.device:
                            p_state["step"] = p_state["step"].to(p.device)

                    if offload and p.device.type == "cpu":
                        for key, value in self.state.get(p, {}).items():
                            if isinstance(value, Tensor) and value.device.type == "cpu":
                                self.state[p][key] = pin_host_tensor(value)

            # Adam state initialization
            else:
                group.setdefault("amsgrad", False)
                group.setdefault("maximize", False)
                group.setdefault("foreach", None)
                capturable = bool(group.setdefault("capturable", False))
                group.setdefault("decoupled_weight_decay", False)
                if torch.is_tensor(group["wd"]):
                    group["wd"] = float(group["wd"])
                fused = group.setdefault("fused", None)
                target_dev = (
                    self._single_cuda_device(group["params"]) if capturable else None
                )
                if target_dev is not None and (
                    not torch.is_tensor(group["lr"]) or group["lr"].device != target_dev
                ):
                    lr_val = group["lr"]
                    group["lr"] = (
                        lr_val.to(device=target_dev, dtype=torch.float32).reshape(())
                        if torch.is_tensor(lr_val)
                        else torch.tensor(
                            float(lr_val), dtype=torch.float32, device=target_dev
                        )
                    )

                for p in group["params"]:
                    p_state = self.state.get(p, [])
                    if len(p_state) != 0:
                        if not torch.is_tensor(p_state["step"]):
                            step_val = float(p_state["step"])
                            p_state["step"] = (
                                torch.tensor(
                                    step_val,
                                    dtype=_get_scalar_dtype(is_fused=fused),
                                    device=p.device,
                                )
                                if group["fused"] or capturable
                                else torch.tensor(step_val, dtype=_get_scalar_dtype())
                            )
                        elif (
                            group["fused"] or capturable
                        ) and p_state["step"].device != p.device:
                            p_state["step"] = p_state["step"].to(p.device)

        self._compile = getattr(self, "_compile", True)
        self._compile_options = getattr(self, "_compile_options", None)
        self._init_muon_impl()

    def _new_state_buffer(self, p: Tensor, grad: Tensor, spec: BufferSpec) -> Tensor:
        """Allocate one per-parameter state buffer declared by an algorithm's
        ``state_spec``. Overridden by low-precision optimizers to quantize."""
        reference = grad if spec.like == "grad" else grad[..., :1]
        dtype = grad.dtype if spec.dtype is None else spec.dtype
        return torch.zeros_like(reference, dtype=dtype, memory_format=torch.preserve_format)

    def _init_muon_param_state(
        self,
        p: Tensor,
        like_grad: Tensor,
        group: dict,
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
                    # Quantizing the accumulated residual would lose feedback.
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
        self, p: Tensor, group: dict, capturable: bool
    ) -> dict[str, Any]:
        state = self.state[p]
        if len(state) == 0:
            if group["fused"]:
                _device_dtype_check_for_fused(p)

            # note(crcrpar): [special device hosting for step]
            # Deliberately host `step` on CPU if both capturable and fused are off.
            # This is because kernel launches are costly on CUDA and XLA.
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
        """Eagerly allocate optimizer state for all parameters before stepping.

        Call this once after creating the optimizer so a subsequent CUDA Graph
        capture or ``torch.compile(optimizer.step)`` sees already-populated
        state dictionaries without lazy allocation or host-to-device scalar
        transfers (yielding a single compiled graph with zero internal graph
        breaks). Leaves ``state["step"]`` at zero.
        """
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
        group,
        algorithm: MuonAlgorithm,
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        state_lists: dict[str, list[Tensor]],
        lr_ratios: list[Tensor],
        state_steps: list[Tensor],
    ) -> None:
        flatten = group["flatten"]
        # Selection supports arbitrary leading dimensions. Folding them can
        # turn an ordinary expert Shard into a strided placement and force a
        # redistribution even when every matrix is already local.
        selected = group.get("select_fraction") is not None
        for ordinal, p in enumerate(group["params"]):
            grad = p.grad
            if grad is None:
                continue

            params_with_grad.append(p)
            assert not grad.is_sparse, "Muon does not support sparse gradients"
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
        group,
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        exp_avgs: list[Tensor],
        exp_avg_sqs: list[Tensor],
        max_exp_avg_sqs: list[Tensor],
        state_steps: list[Tensor],
        capturable: bool,
    ):
        for p in group["params"]:
            if p.grad is None:
                continue

            params_with_grad.append(p)
            assert not p.grad.is_sparse, (
                "Adam does not support sparse gradients, please consider SparseAdam instead"
            )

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
        **opts,
    ) -> None:
        """
        Muon-family update for a list of parameters.

        Two drivers, selected by ``foreach``: the per-parameter reference loop
        (``algorithm.update`` per tensor), or the batched shell — group tensors
        by (device, dtype, shape), chunk by ``batch_size``, move CPU-offloaded
        batches to CUDA and back — delegating to ``algorithm.foreach_update``.
        The math itself lives on the :class:`MuonAlgorithm` either way.
        """
        if len(params) == 0:
            return

        has_wd = True if isinstance(weight_decay, Tensor) else weight_decay != 0
        selected = opts.get("select_fraction") is not None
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
        opts_key = tuple(static_opts)

        def resolve_scalars(
            cache_key: tuple[Any, ...], device: torch.device
        ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
            resolved_lr = self._resolve_scalar_tensor((cache_key, "lr", device), lr, device)
            resolved_momentum = self._resolve_scalar_tensor(
                (cache_key, "momentum", device), momentum, device
            )
            resolved_wd = self._resolve_scalar_tensor(
                (cache_key, "wd", device), weight_decay, device
            )
            resolved_opts = {
                k: (
                    self._resolve_scalar_tensor((cache_key, k, device), v, device)
                    if k in numeric_opt_names
                    else v
                )
                for k, v in opts.items()
            }
            return resolved_lr, resolved_momentum, resolved_wd, resolved_opts

        if not foreach:
            for i, (param, grad, lr_ratio) in enumerate(
                zip(params, grads, lr_ratios, strict=True)
            ):
                param_state = {key: buffers[i] for key, buffers in state.items()}
                state_dtypes = tuple((k, buf.dtype) for k, buf in param_state.items())
                cache_key = (
                    algorithm.name,
                    "single",
                    param.device.type,
                    param.dtype,
                    grad.dtype,
                    state_dtypes,
                    tuple(param.shape),
                    tuple(grad.shape),
                    _dtensor_key(param),
                    nesterov,
                    cautious_wd,
                    maximize,
                    ns_steps,
                    orthogonalization_strategy,
                    split_sizes,
                    adjust_lr_fn,
                    ns_coefficients,
                    has_wd,
                    opts_key,
                )
                resolved_lr, resolved_momentum, resolved_wd, resolved_opts = resolve_scalars(
                    cache_key, param.device
                )
                resolved_lr_ratio = (
                    self._resolve_scalar_tensor(
                        (cache_key, "lr_ratio", i, param.device), lr_ratio, param.device
                    )
                    if lr_ratio.device != param.device
                    else lr_ratio
                )
                impl = self._get_batch_impl(algorithm, "single", cache_key, selected)
                impl(
                    param,
                    grad,
                    param_state,
                    resolved_lr_ratio,
                    lr=resolved_lr,
                    weight_decay=resolved_wd,
                    cautious_wd=cautious_wd,
                    momentum=resolved_momentum,
                    nesterov=nesterov,
                    maximize=maximize,
                    ns_steps=ns_steps,
                    orthogonalization_strategy=orthogonalization_strategy,
                    split_sizes=split_sizes,
                    adjust_lr_fn=adjust_lr_fn,
                    ns_coefficients=ns_coefficients,
                    apply_wd=has_wd,
                    **resolved_opts,
                )
            return

        if pipelined_batches is not None and split_sizes is None and algorithm.supports_pipelined_ortho:
            resolved_steps, schedule = _resolve_steps_and_coefficients(
                orthogonalization_strategy, ns_steps, ns_coefficients
            )
            resolved_eps = _resolve_eps(orthogonalization_strategy, None)
        else:
            resolved_steps, schedule, resolved_eps = ns_steps, ns_coefficients, 1e-7

        move = (
            functools.partial(move_tensors_to_device, already_pinned=True)
            if cpu_inputs_pinned
            else move_tensors_to_device
        )
        for device, device_p, device_g, device_state, device_lr in _group_muon_tensors(
            params, grads, state, lr_ratios
        ):
            indices = list(range(len(device_g)))
            # A local subspace does not need an owner exchange. Plan its
            # scratch on the largest shard, using only the selected extent.
            local_selection = selected and opts["select_scope"] == "local"
            fp32_input = selected and orthogonalization_strategy in _FP16_STRATEGIES
            ortho_shape = (
                selection.selected_shape(device_g[0], **opts) if selected else device_g[0].shape
            )
            eff_batch_size = _resolve_batch_size(
                self.batch_size,
                device_g[0],
                len(indices),
                max_workspace_bytes=self.max_workspace_bytes,
                ortho_shape=ortho_shape,
                local=local_selection,
                fp32_input=fp32_input,
            )
            batches = (
                [
                    indices[i : i + eff_batch_size]
                    for i in range(0, len(indices), eff_batch_size)
                ]
                if len(indices) > eff_batch_size
                else [indices]
            )

            for batch_idx in batches:
                batch_p_orig = [device_p[i] for i in batch_idx]
                batch_g_orig = [device_g[i] for i in batch_idx]
                batch_state_orig = {
                    key: [ts[i] for i in batch_idx] for key, ts in device_state.items()
                }
                batch_lr_orig = [device_lr[i] for i in batch_idx]

                # Move to CUDA for processing (handles CPU offload)
                cuda = torch.device("cuda")
                batch_p = move(batch_p_orig, device, cuda)
                batch_g = move(batch_g_orig, device, cuda)
                batch_state = {
                    key: move(ts, device, cuda)
                    for key, ts in batch_state_orig.items()
                }
                batch_lr = move(batch_lr_orig, device, cuda)

                first_p = cast(Tensor, batch_p[0])
                first_g = cast(Tensor, batch_g[0])
                state_dtypes = tuple(
                    (k, cast(Tensor, ts[0]).dtype) for k, ts in batch_state.items()
                )
                cache_key = (
                    algorithm.name,
                    "foreach",
                    first_p.device.type,
                    len(batch_p),
                    first_p.dtype,
                    first_g.dtype,
                    state_dtypes,
                    tuple(first_p.shape),
                    tuple(first_g.shape),
                    (_dtensor_key(first_p), _dtensor_key(first_g)),
                    nesterov,
                    cautious_wd,
                    maximize,
                    ns_steps,
                    orthogonalization_strategy,
                    split_sizes,
                    adjust_lr_fn,
                    ns_coefficients,
                    has_wd,
                    opts_key,
                )
                is_pipelined_dtensor = (
                    pipelined_batches is not None
                    and split_sizes is None
                    and algorithm.supports_pipelined_ortho
                    and not local_selection
                    and isinstance(first_p, DTensor)
                    and isinstance(first_g, DTensor)
                    and first_g.device.type == "cuda"
                    and first_g.device_mesh.size() > 1
                    and first_g.device_mesh.get_coordinate() is not None
                    and all(isinstance(pl, (Shard, Replicate)) for pl in first_p.placements)
                    and all(isinstance(pl, (Shard, Replicate)) for pl in first_g.placements)
                )
                scalar_key: tuple[Any, ...] = (
                    (group_idx, cache_key) if is_pipelined_dtensor else cache_key
                )
                resolved_lr, resolved_momentum, resolved_wd, resolved_opts = resolve_scalars(
                    scalar_key, first_p.device
                )
                resolved_lr_ratios = [
                    (
                        self._resolve_scalar_tensor(
                            (scalar_key, "lr_ratio", idx, first_p.device), r, first_p.device
                        )
                        if r is not None and r.device != first_p.device
                        else r
                    )
                    for idx, r in enumerate(batch_lr)
                ]
                if is_pipelined_dtensor:
                    assert pipelined_batches is not None
                    assert isinstance(first_g, DTensor)
                    has_comm, active_mesh_size, g_total, uniform_e = (
                        plan_dtensor_batch_comm(first_g, len(batch_g))
                    )
                    if selected:
                        resolved_opts["fp16"] = orthogonalization_strategy in _FP16_STRATEGIES
                    pipelined_batches.append(
                        _PipelinedBatch(
                            algorithm=algorithm,
                            params=cast(list[Tensor], batch_p),
                            grads=cast(list[Tensor], batch_g),
                            state=cast(dict[str, list[Tensor]], batch_state),
                            lr_ratios=cast(list[Tensor], resolved_lr_ratios),
                            cache_key=cache_key,
                            lr=resolved_lr,
                            weight_decay=resolved_wd,
                            momentum=resolved_momentum,
                            cautious_wd=cautious_wd,
                            nesterov=nesterov,
                            maximize=maximize,
                            ns_steps=ns_steps,
                            orthogonalization_strategy=orthogonalization_strategy,
                            adjust_lr_fn=adjust_lr_fn,
                            ns_coefficients=ns_coefficients,
                            resolved_steps=resolved_steps,
                            resolved_eps=resolved_eps,
                            schedule=schedule,
                            apply_wd=has_wd,
                            resolved_opts=resolved_opts,
                            mesh=first_g.device_mesh,
                            has_comm=has_comm,
                            active_mesh_size=active_mesh_size,
                            g_total=g_total,
                            uniform_e=uniform_e,
                            apply_has_collective=(
                                selected
                                and has_comm
                                and selection.requires_post_reduce(algorithm, first_g)
                            ),
                            compute_bytes=_ortho_compute_bytes(
                                ortho_shape,
                                (g_total + active_mesh_size - 1) // active_mesh_size,
                                fp32_input and not has_comm,
                            ),
                            staging_bytes=(
                                2 * len(batch_p) * _max_local_bf16_bytes(first_g, ortho_shape)
                                if has_comm
                                else 0
                            ),
                        )
                    )
                    continue
                impl = self._get_batch_impl(algorithm, "foreach", cache_key, selected)
                impl(
                    cast(list[Tensor], batch_p),
                    cast(list[Tensor], batch_g),
                    cast(dict[str, list[Tensor]], batch_state),
                    cast(list[Tensor], resolved_lr_ratios),
                    nesterov=nesterov,
                    lr=resolved_lr,
                    weight_decay=resolved_wd,
                    cautious_wd=cautious_wd,
                    momentum=resolved_momentum,
                    maximize=maximize,
                    ns_steps=ns_steps,
                    orthogonalization_strategy=orthogonalization_strategy,
                    split_sizes=split_sizes,
                    adjust_lr_fn=adjust_lr_fn,
                    ns_coefficients=ns_coefficients,
                    apply_wd=has_wd,
                    **resolved_opts,
                )

                # CPU offload mutates CUDA copies of params and state; copy those
                # back to the original tensors. Grads and lr_ratios are read-only,
                # and same-device batches alias and need no copy.
                moved_pairs = [(batch_p_orig, batch_p)]
                moved_pairs.extend(
                    (batch_state_orig[key], batch_state[key]) for key in batch_state_orig
                )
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
                    continue
                for originals, moved in moved_pairs:
                    if originals is not moved:
                        for original, value in zip(originals, moved, strict=True):
                            if original is not None and value is not None:
                                if original.device.type == "cpu":
                                    if type(original) in (
                                        Tensor,
                                        torch.nn.Parameter,
                                    ) and type(value) in (Tensor, torch.nn.Parameter):
                                        if torch.compiler.is_compiling():
                                            host = value.contiguous().to(
                                                "cpu", non_blocking=True
                                            )
                                        else:
                                            contiguous = value.contiguous()
                                            host = torch.empty_like(
                                                contiguous, device="cpu", pin_memory=True
                                            )
                                            host.copy_(contiguous, non_blocking=True)
                                        _copy_after_sync_(original, host, value.device)
                                    else:
                                        original.copy_(to_pinned_cpu(value))
                                else:
                                    original.copy_(value)

    def _step_muon_group(
        self,
        group: dict,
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

        # Standalone steps use the regional compiled kernel for performance. If an
        # outer torch.compile is tracing step(), use the raw method so the update is
        # captured in that optimizer graph instead of entering a nested compiler.
        muon_impl = (
            self._raw_muon_impl(algorithm)
            if torch.compiler.is_compiling()
            else self._get_muon_impl(algorithm)
        )
        # is_pinned is runtime storage metadata that Dynamo cannot guard. An
        # outer compile uses the conservative staged path for host inputs.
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
        extra_kwargs = (
            {
                "group_idx": group_idx,
                "pipelined_batches": pipelined_batches,
            }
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

    def _step_adam_group(self, group: dict) -> None:
        """Process a single Adam/AdamW param group."""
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
            # Corrected weight decay (https://arxiv.org/abs/2506.02285): the
            # decoupled decay lr * wd becomes lr^2 / max_lr * wd.
            if torch.is_tensor(lr) or capturable:
                if params_with_grad and (
                    torch.is_tensor(weight_decay) or weight_decay != 0
                ):
                    by_device: dict[torch.device, list[Tensor]] = {}
                    for p in params_with_grad:
                        by_device.setdefault(p.device, []).append(p)
                    max_lr = float(group["max_lr"])
                    for dev, dev_params in by_device.items():
                        lr_dev = self._resolve_scalar_tensor(("adamc_lr", dev), lr, dev)
                        if torch.is_tensor(weight_decay):
                            wd_dev = self._resolve_scalar_tensor(
                                ("adamc_wd", dev), weight_decay, dev
                            )
                            decay_factor = 1.0 - (lr_dev * lr_dev) * (wd_dev / max_lr)
                        else:
                            wd_scale = float(weight_decay) / max_lr
                            decay_factor = 1.0 - (lr_dev * lr_dev) * wd_scale
                        for p in dev_params:
                            p.mul_(decay_factor)
                weight_decay = 0.0
            else:
                weight_decay = weight_decay * lr / group["max_lr"]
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
    def step(self, closure=None):
        """Perform a single optimization step.

        Parameter groups with ``use_muon=True`` use their registered Muon-family
        algorithm; the remaining groups use PyTorch's functional Adam/AdamW
        implementation.

        Args:
            closure (Callable, optional): A closure that reevaluates the model and
                returns the loss.
        """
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
