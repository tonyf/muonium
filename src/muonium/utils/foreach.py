from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
from torch import Tensor
from torch.distributed.tensor._op_schema import RuntimeSchemaInfo
from torch.distributed.tensor._ops.utils import register_op_strategy
from torch.utils._foreach_utils import Indices
from torch.utils._python_dispatch import is_traceable_wrapper_subclass, transform_subclass


def group_tensors_by_shape(
    tensorlist: list[Tensor],
) -> dict[tuple[int, ...], tuple[list[Tensor], Indices]]:
    """Group a list of tensors by their shape.

    Returns a dict mapping each shape (as a tuple of ints) to a pair:
    (list_of_tensors_with_that_shape, list_of_original_indices).

    Shape grouping is retained while compiling because callers may stack each group,
    which requires every tensor in a group to have the same shape.
    """
    groups: dict[tuple[int, ...], tuple[list[Tensor], Indices]] = {}

    for idx, t in enumerate(tensorlist):
        shape_key = tuple(t.shape)  # Scalars will use an empty tuple ()
        if shape_key in groups:
            tensors, indices = groups[shape_key]
            tensors.append(t)
            indices.append(idx)
        else:
            groups[shape_key] = ([t], [idx])

    return groups


def _map_storage(t: Tensor, copy: Callable[[Tensor], Tensor]) -> Tensor:
    # DTensor and torchao wrappers own their storage in the inner tensors.
    if is_traceable_wrapper_subclass(t):
        return transform_subclass(
            t, lambda _, leaf: _map_storage(leaf, copy) if isinstance(leaf, Tensor) else leaf
        )
    return copy(t)


@torch.library.custom_op("muonium::pinned_host_copy", mutates_args=())
def _pinned_host_copy(host: Tensor, wait_for: torch.device | None = None) -> Tensor:
    """Materialize pinned CPU storage, optionally waiting for an incoming CUDA copy."""
    if wait_for is not None:
        torch.cuda.current_stream(wait_for).synchronize()
    return torch.empty_like(host, pin_memory=True).copy_(host)


@_pinned_host_copy.register_fake
def _pinned_host_copy_fake(host: Tensor, wait_for: torch.device | None = None) -> Tensor:
    return torch.empty_like(host)


@register_op_strategy(
    torch.ops.muonium.pinned_host_copy.default, schema_info=RuntimeSchemaInfo(1)
)
def _host_copy_strategy(op_schema: Any) -> Any:
    return op_schema.args_schema[0]


def pin_host_tensor(t: Tensor) -> Tensor:
    if torch.compiler.is_compiling():
        # aten._pin_memory has no FakeTensor implementation.
        return _map_storage(t, _pinned_host_copy)
    return _map_storage(t, lambda leaf: leaf.pin_memory())


def to_pinned_cpu(t: Tensor) -> Tensor:
    # Keep the native device-copy op in the compiled graph so moving the
    # transfer boundary doesn't change the preceding update's rounding.
    # Normalize the layout on CUDA so Inductor never restrides the async
    # result on the CPU before the stream fence.
    host = t.contiguous().to("cpu", non_blocking=True)
    return _map_storage(host, lambda leaf: _pinned_host_copy(leaf, t.device))


@torch.library.custom_op("muonium::offload_copy_back_", mutates_args=("destinations",))
def _offload_copy_back_(destinations: list[Tensor], sources: list[Tensor]) -> None:
    """Copy a CUDA batch directly to CPU, making every destination ready on return."""
    # Keep copies and their stream fence together under Inductor. Tracing copy_
    # individually can materialize CPU temporaries and synchronize each tensor.
    if len(destinations) != len(sources):
        raise ValueError(
            f"destinations and sources must have the same length, "
            f"got {len(destinations)} and {len(sources)}"
        )
    if not sources:
        return
    staged = []
    try:
        for dst, src in zip(destinations, sources, strict=True):
            host = dst
            if not dst.is_pinned():
                host = torch.empty_like(dst, pin_memory=True)
                staged.append((dst, host))
            host.copy_(src, non_blocking=True)
    finally:
        torch.cuda.current_stream(sources[0].device).synchronize()
    for dst, host in staged:
        dst.copy_(host)


@_offload_copy_back_.register_fake
def _offload_copy_back_fake(destinations: list[Tensor], sources: list[Tensor]) -> None:
    return None


@torch.library.custom_op("muonium::copy_after_sync_", mutates_args=("dst",))
def _copy_after_sync_(dst: Tensor, host: Tensor, wait_for: torch.device) -> None:
    """Wait for an async D2H copy into ``host`` before copying into ``dst``."""
    torch.cuda.current_stream(wait_for).synchronize()
    dst.copy_(host)


@_copy_after_sync_.register_fake
def _copy_after_sync_fake(dst: Tensor, host: Tensor, wait_for: torch.device) -> None:
    return None


def move_tensors_to_device(
    tensors: Sequence[Tensor | None],
    device_in: torch.device,
    device_out: torch.device,
    *,
    already_pinned: bool = False,
) -> list[Tensor | None]:
    if device_in.type == device_out.type:
        return cast(list[Tensor | None], tensors)
    if device_in.type == "cpu" and device_out.type == "cuda" and not already_pinned:
        tensors = [pin_host_tensor(t) if t is not None else None for t in tensors]
    non_blocking = device_out.type != "cpu"
    return [
        t.to(device_out, non_blocking=non_blocking) if t is not None else None
        for t in tensors
    ]
