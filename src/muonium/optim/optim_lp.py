# Low-precision Muon optimizer with quantized optimizer states
try:
    import torchao  # noqa: F401  # ty: ignore[unresolved-import]
except ImportError as err:
    raise ImportError(
        "Please install `torchao` package to use low-precision optimizers"
    ) from err

import warnings
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torchao.optim.subclass_4bit import OptimState4bit  # ty: ignore[unresolved-import]
from torchao.optim.subclass_8bit import OptimState8bit  # ty: ignore[unresolved-import]
from torchao.optim.subclass_fp8 import OptimStateFp8  # ty: ignore[unresolved-import]

from muonium.orthogonalize import OrthogonalizationStrategy
from muonium.utils import to_local

from .algorithms import AdjustLrFn, BufferSpec
from .optim import Muon


class MuonLP(Muon):
    """Low-precision Muon with quantized optimizer states.

    Selection options match Muon. Groups with selection enabled keep their
    error-feedback buffer in FP32, including on the low-precision optimizers.
    """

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
        foreach_adam: bool | None = None,
        fused_adam: bool | None = None,
        # Execution strategy. Defaults to the per-param driver: the quantized
        # torchao state subclasses do not implement the torch._foreach_* ops the
        # batched driver uses.
        foreach: bool | None = False,
        batch_size: int | Literal["auto"] | None = None,
        capturable: bool = False,
        compile: bool = True,
        compile_options: dict[str, Any] | None = None,
        # Low-precision
        block_size: int = 2048,
        bf16_stochastic_round: bool = False,
        *,
        max_workspace_bytes: int | None = None,
        select_fraction: float | None = None,
        select_method: Literal["topk", "cyclic", "random"] = "topk",
        select_dim: Literal["auto", "row", "col"] = "auto",
        select_align: int = 64,
        select_scope: Literal["local", "global"] = "local",
        select_wd_scope: Literal["all", "selected"] = "all",
    ) -> None:
        super().__init__(
            params=params,
            lr=lr,
            wd=wd,
            use_cautious_wd=use_cautious_wd,
            maximize=maximize,
            #
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            ns_coefficients=ns_coefficients,
            orthogonalization_strategy=orthogonalization_strategy,
            adjust_lr_fn=adjust_lr_fn,
            #
            amsgrad=amsgrad,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            is_adamw=is_adamw,
            fused_adam=fused_adam,
            foreach_adam=foreach_adam,
            foreach=foreach,
            batch_size=batch_size,
            max_workspace_bytes=max_workspace_bytes,
            select_fraction=select_fraction,
            select_method=select_method,
            select_dim=select_dim,
            select_align=select_align,
            select_scope=select_scope,
            select_wd_scope=select_wd_scope,
            capturable=capturable,
            compile=compile,
            compile_options=compile_options,
        )
        self.block_size = block_size
        self.bf16_stochastic_round = bf16_stochastic_round
        if bf16_stochastic_round:
            warnings.warn(
                "bf16_stochastic_round is not yet implemented in MuonLP and has no effect.",
                UserWarning,
                stacklevel=2,
            )

    @staticmethod
    def _subclass_zeros(p: Tensor, signed: bool, block_size: int) -> Tensor:
        """Override in subclasses to use quantized storage."""
        return torch.zeros_like(p, dtype=torch.float32)

    def _new_buffer(self, p: Tensor, signed: bool) -> Tensor:
        """Create a buffer, potentially quantized and DTensor-wrapped."""
        local_p = to_local(p)

        # Follow bitsandbytes: only quantize tensors >= 4096 values
        if local_p.numel() >= 4096 and local_p.numel() % self.block_size == 0:
            out = self._subclass_zeros(local_p, signed, self.block_size)
        else:
            out = torch.zeros_like(local_p, dtype=torch.float32)

        # Wrap in DTensor if needed
        if isinstance(p, DTensor):
            out = DTensor.from_local(
                local_tensor=out,
                device_mesh=p.device_mesh,
                placements=p.placements,
                run_check=False,
                shape=p.shape,
                stride=p.stride(),
            )

        return out.to(p.device)

    def _new_state_buffer(self, p: Tensor, grad: Tensor, spec: BufferSpec) -> Tensor:
        """Allocate algorithm state through the quantizing ``_new_buffer`` path.

        Grad-shaped buffers (e.g. the momentum buffer) are built from the
        (possibly reshaped) gradient via ``_new_buffer`` — quantized when
        eligible and re-wrapped as DTensors. Row-shaped buffers
        (``like="grad_rows"``) are tiny (one value per neuron), far below the
        quantization threshold, so they use the plain fp32 allocation.
        """
        if spec.like == "grad":
            return self._new_buffer(grad, signed=spec.signed)
        return super()._new_state_buffer(p, grad, spec)


class Muon8bit(MuonLP):
    @staticmethod
    def _subclass_zeros(p: Tensor, signed: bool, block_size: int) -> Tensor:
        return OptimState8bit.zeros(p.shape, signed, block_size, p.device)


class Muon4bit(MuonLP):
    @staticmethod
    def _subclass_zeros(p: Tensor, signed: bool, block_size: int) -> Tensor:
        return OptimState4bit.zeros(p.shape, signed, block_size, p.device)


class MuonFp8(MuonLP):
    @staticmethod
    def _subclass_zeros(p: Tensor, signed: bool, block_size: int) -> Tensor:
        return OptimStateFp8.zeros(p.shape, block_size, p.device)
