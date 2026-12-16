"""Public orthogonalization entrypoints for Muon (single-tensor and batched DTensor)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, cast

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard

from .dispatch import (
    _FP16_STRATEGIES,
    NsCoefficients,
    OrthogonalizationStrategy,
    _contiguous_stride,
    _get_orthogonalization_fn,
    _reshard_replicated_to_placements,
    _resolve_eps,
    _resolve_steps_and_coefficients,
    _run_orthogonalize,
    get_dtensor_metadata,
    normalize_ns_coefficients,
)
from .distributed import (
    _AsyncOrthoHandle,
    _foreach_zeropower_dtensor,
    finish_forward_and_compute_ortho,
    finish_reverse_ortho,
    plan_dtensor_batch_comm,
    start_forward_ortho,
    start_reverse_ortho,
)

__all__ = [
    "_FP16_STRATEGIES",
    "NsCoefficients",
    "OrthogonalizationStrategy",
    "_AsyncOrthoHandle",
    "_contiguous_stride",
    "_foreach_zeropower_dtensor",
    "_get_orthogonalization_fn",
    "_reshard_replicated_to_placements",
    "_resolve_eps",
    "_resolve_steps_and_coefficients",
    "_run_orthogonalize",
    "finish_forward_and_compute_ortho",
    "finish_reverse_ortho",
    "foreach_zeropower",
    "foreach_zeropower_3d_fsdp",
    "get_dtensor_metadata",
    "is_fsdp_3d_sharded",
    "normalize_ns_coefficients",
    "plan_dtensor_batch_comm",
    "start_forward_ortho",
    "start_reverse_ortho",
    "zeropower",
]

def zeropower(
    G: Annotated[Tensor, "N M"] | Annotated[DTensor, "N M"],
    steps: int | None = None,
    eps: float | None = None,
    use_triton: bool = True,
    strategy: OrthogonalizationStrategy = "newton_schulz",
    coefficients: Sequence[Sequence[float]] | None = None,
) -> Annotated[Tensor, "N M"] | Annotated[DTensor, "N M"]:
    """
    Compute zero-power (sign) of a single gradient tensor using orthogonalization.

    Args:
        G: Gradient tensor (2D, regular or DTensor)
        steps: Number of iteration steps (defaults to ``len(coefficients)`` when
            custom ``coefficients`` are provided, otherwise 5)
        eps: Small constant for numerical stability (defaults to 1e-7 for
            newton_schulz and 1e-6 for polar_express)
        strategy: Orthogonalization algorithm to use:
            - "newton_schulz": Classic Newton-Schulz iteration (default)
            - "polar_express": Polar Express algorithm (arxiv.org/pdf/2505.16932)
            - "polar_express_fp16": FP32 normalization and FP16 iteration
            - "gram_restart_fp16": FP16 Gram iteration with restart after step two
        coefficients: Optional custom ``(a, b, c)`` schedule. A single-entry
            schedule repeats for ``steps`` iterations; multi-entry schedules
            supply per-step coefficients (no implicit 1.02 norm factor).

    Returns:
        Orthogonalized tensor with same structure as input
    """
    # Validate strategy before running even when custom coefficients are given.
    _get_orthogonalization_fn(strategy, False)
    resolved_steps, schedule = _resolve_steps_and_coefficients(strategy, steps, coefficients)
    resolved_eps = _resolve_eps(strategy, eps)
    triton_enabled = use_triton and G.is_cuda

    if isinstance(G, DTensor):
        X = cast(DTensor, G.bfloat16()).full_tensor()
        U = _run_orthogonalize(
            X,
            strategy=strategy,
            steps=resolved_steps,
            eps=resolved_eps,
            use_triton=triton_enabled,
            schedule=schedule,
        )
        return _reshard_replicated_to_placements(U, G)
    else:
        return _run_orthogonalize(
            G if strategy in _FP16_STRATEGIES else G.bfloat16(),
            strategy=strategy,
            steps=resolved_steps,
            eps=resolved_eps,
            use_triton=triton_enabled,
            schedule=schedule,
        )


def foreach_zeropower(
    Gs: list[Annotated[Tensor, "N M"]]
    | list[Annotated[DTensor, "N M"]]
    | list[Annotated[Tensor, "G N M"]]
    | list[Annotated[DTensor, "G N M"]],
    steps: int | None = None,
    eps: float | None = None,
    use_triton: bool = True,
    strategy: OrthogonalizationStrategy = "newton_schulz",
    coefficients: Sequence[Sequence[float]] | None = None,
    owner_offset: int = 0,
) -> (
    list[Annotated[Tensor, "N M"]]
    | list[Annotated[DTensor, "N M"]]
    | list[Annotated[Tensor, "G N M"]]
    | list[Annotated[DTensor, "G N M"]]
):
    """
    Compute zero-power (sign) of gradients using orthogonalization.

    Args:
        Gs: List of gradient tensors (2D or 3D, regular or DTensor)
        steps: Number of iteration steps (defaults to ``len(coefficients)`` when
            custom ``coefficients`` are provided, otherwise 5)
        eps: Small constant for numerical stability (defaults to 1e-7 for
            newton_schulz and 1e-6 for polar_express)
        use_triton: Whether to use triton kernel on CUDA
        strategy: Orthogonalization algorithm to use:
            - "newton_schulz": Classic Newton-Schulz iteration (default)
            - "polar_express": Polar Express algorithm (arxiv.org/pdf/2505.16932)
            - "polar_express_fp16": FP32 normalization and FP16 iteration
            - "gram_restart_fp16": FP16 Gram iteration with restart after step two
        coefficients: Optional custom ``(a, b, c)`` schedule.
        owner_offset: Rotating rank offset for underfilled DTensor batches.

    Returns:
        List of orthogonalized tensors with same structure as input
    """
    # Validate strategy before indexing Gs so bogus strategies always raise ValueError
    _get_orthogonalization_fn(strategy, False)
    resolved_steps, schedule = _resolve_steps_and_coefficients(strategy, steps, coefficients)
    resolved_eps = _resolve_eps(strategy, eps)
    triton_enabled = use_triton and Gs[0].is_cuda

    if isinstance(Gs[0], DTensor):
        return _foreach_zeropower_dtensor(
            cast(list[DTensor], Gs),
            strategy=strategy,
            steps=resolved_steps,
            eps=resolved_eps,
            use_triton=triton_enabled,
            schedule=schedule,
            owner_offset=owner_offset,
        )

    X = torch.stack(list(Gs))
    Us = _run_orthogonalize(
        X if strategy in _FP16_STRATEGIES else X.bfloat16(),
        strategy=strategy,
        steps=resolved_steps,
        eps=resolved_eps,
        use_triton=triton_enabled,
        schedule=schedule,
    )
    return list(Us.unbind(0))


def is_fsdp_3d_sharded(xs: list[DTensor] | list[Tensor]) -> bool:
    return all(
        (
            isinstance(x, DTensor)
            and x.ndim == 3
            and sum(p == Shard(0) for p in x.placements) == 1
            and sum(p == Replicate() for p in x.placements) == len(x.placements) - 1
        )
        for x in xs
    )


def foreach_zeropower_3d_fsdp(
    Gs: list[Annotated[DTensor, "G N M"]],
    steps: int | None = None,
    eps: float | None = None,
    use_triton: bool = True,
    strategy: OrthogonalizationStrategy = "newton_schulz",
    coefficients: Sequence[Sequence[float]] | None = None,
) -> (
    list[Annotated[Tensor, "N M"]]
    | list[Annotated[DTensor, "N M"]]
    | list[Annotated[Tensor, "G N M"]]
    | list[Annotated[DTensor, "G N M"]]
):
    _get_orthogonalization_fn(strategy, False)
    _resolve_steps_and_coefficients(strategy, steps, coefficients)
    assert is_fsdp_3d_sharded(Gs), (
        "foreach_zeropower_3d_fsdp only works for DTensors that are *only* "
        "sharded along the first dimension"
    )
    return foreach_zeropower(
        Gs,
        steps=steps,
        eps=eps,
        use_triton=use_triton,
        strategy=strategy,
        coefficients=coefficients,
    )
