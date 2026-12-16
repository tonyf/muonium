"""Schedule resolution, Triton loop compilation, and single-tensor dispatch."""

from __future__ import annotations

import math
import types
from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard

from .newton_schulz import ns_loop, ns_loop_triton
from .polar_express import POLAR_EXPRESS_COEFFS, fp16_polar, pe_loop, pe_loop_triton

OrthogonalizationStrategy = Literal[
    "newton_schulz", "polar_express", "polar_express_fp16", "gram_restart_fp16"
]
_FP16_STRATEGIES = ("polar_express_fp16", "gram_restart_fp16")
NsCoefficients = tuple[tuple[float, float, float], ...]


def get_dtensor_metadata(
    dtensors: DTensor | list[DTensor], run_check: bool = True
) -> dict[str, Any]:
    """Extract metadata from DTensor(s) for reconstruction after operations."""
    tensor = dtensors if isinstance(dtensors, DTensor) else dtensors[0]
    metadata = {
        "device_mesh": tensor.device_mesh,
        "placements": tensor.placements,
        "shape": tensor.shape,
        "stride": tensor.stride(),
    }

    # The consistency check builds dicts of stride SymInts, which Dynamo cannot
    # represent when this runs inside a compiled region under dynamic shapes —
    # skip the purely defensive check there.
    if run_check and isinstance(dtensors, list) and not torch.compiler.is_compiling():
        assert all(
            metadata
            == {
                "device_mesh": dtensor.device_mesh,
                "placements": dtensor.placements,
                "shape": dtensor.shape,
                "stride": dtensor.stride(),
            }
            for dtensor in dtensors
        )

    return metadata


def _get_orthogonalization_fn(
    strategy: OrthogonalizationStrategy, use_triton: bool
) -> Callable[..., Tensor]:
    """Get the orthogonalization function based on strategy."""
    if strategy == "newton_schulz":
        return ns_loop_triton if use_triton else ns_loop
    elif strategy in _FP16_STRATEGIES:
        return fp16_polar
    elif strategy == "polar_express":
        return pe_loop_triton if use_triton else pe_loop
    else:
        raise ValueError(f"Unknown orthogonalization strategy: {strategy}")


def normalize_ns_coefficients(
    coefficients: Sequence[Sequence[float]] | None,
) -> NsCoefficients | None:
    """Validate and normalize a custom ``(a, b, c)`` coefficient schedule."""
    if coefficients is None:
        return None
    if isinstance(coefficients, (str, bytes)) or not isinstance(coefficients, Sequence):
        raise ValueError(
            "ns_coefficients must be a non-empty sequence of (a, b, c) float triples."
        )
    if len(coefficients) == 0:
        raise ValueError("ns_coefficients must be non-empty.")
    normalized: list[tuple[float, float, float]] = []
    for entry in coefficients:
        if (
            isinstance(entry, (str, bytes))
            or not isinstance(entry, Sequence)
            or len(entry) != 3
        ):
            raise ValueError(
                f"Each ns_coefficients entry must be a 3-tuple of floats, got {entry!r}."
            )
        triple: list[float] = []
        for value in entry:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"ns_coefficients values must be finite numbers, got {value!r}."
                )
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(
                    f"ns_coefficients values must be finite numbers, got {value!r}."
                )
            triple.append(fval)
        normalized.append((triple[0], triple[1], triple[2]))
    return tuple(normalized)


def _resolve_steps_and_coefficients(
    strategy: OrthogonalizationStrategy,
    steps: int | None,
    coefficients: Sequence[Sequence[float]] | None,
) -> tuple[int, NsCoefficients | None]:
    norm_coeffs = normalize_ns_coefficients(coefficients)
    if strategy in _FP16_STRATEGIES and (
        norm_coeffs is not None or (steps is not None and not 0 <= steps <= 5)
    ):
        raise ValueError("FP16 strategies require the built-in schedule and 0 to 5 steps")
    if norm_coeffs is None:
        resolved_steps = 5 if steps is None else steps
        if strategy == "polar_express":
            assert resolved_steps <= len(POLAR_EXPRESS_COEFFS), (
                f"polar express orthogonalization only supports up to "
                f"{len(POLAR_EXPRESS_COEFFS)} optimization steps without custom coefficients."
            )
        return resolved_steps, None

    resolved_steps = len(norm_coeffs) if steps is None else steps
    if resolved_steps < 0:
        raise ValueError(f"steps must be non-negative, got {resolved_steps}")
    if len(norm_coeffs) == 1:
        schedule = norm_coeffs * resolved_steps
    else:
        if resolved_steps > len(norm_coeffs):
            raise ValueError(
                f"steps ({resolved_steps}) exceeds length of custom coefficients "
                f"({len(norm_coeffs)})."
            )
        schedule = norm_coeffs[:resolved_steps]
    return resolved_steps, schedule


def _resolve_eps(strategy: OrthogonalizationStrategy, eps: float | None) -> float:
    if eps is not None:
        return eps
    return 1e-7 if strategy == "newton_schulz" else 1e-6


def _contiguous_stride(shape: torch.Size | tuple[int, ...]) -> tuple[int, ...]:
    stride: list[int] = []
    acc = 1
    for dim in reversed(shape):
        stride.append(acc)
        acc *= dim
    return tuple(reversed(stride))


def _reshard_replicated_to_placements(u: Tensor, template: DTensor) -> DTensor:
    """Shard a full local tensor according to ``template.placements`` on each rank."""
    mesh = template.device_mesh
    coord = mesh.get_coordinate()
    if coord is not None and all(
        isinstance(p, Shard) or p.is_replicate() for p in template.placements
    ):
        local = u
        for axis, placement in enumerate(template.placements):
            if isinstance(placement, Shard):
                dim = placement.dim
                size, offset = Shard.local_shard_size_and_offset(
                    local.shape[dim], mesh.size(axis), coord[axis]
                )
                local = local.narrow(dim, offset, size)
        return DTensor.from_local(
            local.contiguous(),
            device_mesh=mesh,
            placements=template.placements,
            shape=template.shape,
            stride=_contiguous_stride(template.shape),
        )
    u_replicated = DTensor.from_local(
        u, device_mesh=mesh, placements=(Replicate(),) * mesh.ndim
    )
    return u_replicated.redistribute(placements=template.placements, async_op=True)


_TRITON_LOOP_CACHE: dict[tuple[Any, ...], Callable[..., Tensor]] = {}


def _get_compiled_triton_loop(
    fn: Callable[..., Tensor], key: tuple[Any, ...]
) -> Callable[..., Tensor]:
    """Compile a static-shape Triton ortho loop with its own code object per shape."""
    cached = _TRITON_LOOP_CACHE.get(key)
    if cached is not None:
        return cached
    raw = getattr(fn, "__wrapped__", fn)

    def _triton_loop_entry(*args: Any, **kwargs: Any) -> Tensor:
        return raw(*args, **kwargs)

    code = _triton_loop_entry.__code__.replace(co_name="_triton_loop_entry")
    unique_entry = types.FunctionType(
        code,
        _triton_loop_entry.__globals__,
        _triton_loop_entry.__name__,
        _triton_loop_entry.__defaults__,
        _triton_loop_entry.__closure__,
    )
    compiled = torch.compile(unique_entry, dynamic=False)
    _TRITON_LOOP_CACHE[key] = compiled
    return compiled


def _run_orthogonalize(
    X: Tensor,
    *,
    strategy: OrthogonalizationStrategy,
    steps: int,
    eps: float,
    use_triton: bool,
    schedule: NsCoefficients | None,
) -> Tensor:
    if strategy in _FP16_STRATEGIES:
        fn = fp16_polar
        if use_triton and not torch.compiler.is_compiling():
            fn = _get_compiled_triton_loop(
                fn, (strategy, X.device.type, X.dtype, tuple(X.shape), steps, eps)
            )
        return fn(
            X,
            steps=steps,
            eps=eps,
            use_triton=use_triton,
            restart=strategy == "gram_restart_fp16",
        )
    if schedule is not None:
        fn = pe_loop_triton if use_triton else pe_loop
        if torch.compiler.is_compiling():
            fn = getattr(fn, "__wrapped__", fn)
        elif use_triton:
            fn = _get_compiled_triton_loop(
                fn,
                ("schedule", X.device.type, X.dtype, tuple(X.shape), steps, eps, schedule),
            )
        return fn(X, steps=steps, eps=eps, coefficients=schedule, norm_factor=1.0)
    orthogonalize_fn = _get_orthogonalization_fn(strategy, use_triton)
    if torch.compiler.is_compiling():
        orthogonalize_fn = getattr(orthogonalize_fn, "__wrapped__", orthogonalize_fn)
    elif use_triton and orthogonalize_fn in (ns_loop_triton, pe_loop_triton):
        orthogonalize_fn = _get_compiled_triton_loop(
            orthogonalize_fn,
            (strategy, X.device.type, X.dtype, tuple(X.shape), steps, eps),
        )
    return orthogonalize_fn(X, steps=steps, eps=eps)
