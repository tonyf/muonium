"""Correctness tests for the orthogonalization dispatch layer.

Exercises the public ``zeropower`` / ``foreach_zeropower`` entry points on plain
(non-DTensor) tensors, checking that the Triton path (``use_triton=True``)
matches the repository's PyTorch iteration run *uncompiled* (the eager original,
used as a stable, compile-independent ground truth). The distributed DTensor
paths need a process group and are not covered here.
"""

from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from testkit import assert_close, run_distributed, run_example
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from muonium.orthogonalize import OrthogonalizationStrategy
from muonium.orthogonalize.newton_schulz import ns_loop, ns_loop_triton
from muonium.orthogonalize.orthogonalize import (
    _get_orthogonalization_fn,
    _resolve_eps,
    foreach_zeropower,
    foreach_zeropower_3d_fsdp,
    is_fsdp_3d_sharded,
    zeropower,
)
from muonium.orthogonalize.polar_express import pe_loop, pe_loop_triton

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

STRATEGIES: tuple[OrthogonalizationStrategy, ...] = ("newton_schulz", "polar_express")
# zeropower / foreach_zeropower defaults.
STEPS = 5
EPS = 1e-7

RTOL = 1e-2
ATOL = 2e-2
MAX_MISMATCH_PCT = 0.5
PE_FOREACH_MISMATCH_PCT = 5.0


def eager(fn: Callable) -> Callable:
    """The original, uncompiled function behind a ``@torch.compile`` wrapper."""
    return getattr(fn, "__wrapped__", fn)


# Uncompiled iteration matching what zeropower dispatches to internally; the eager
# original is used as a stable, compile-independent ground truth.
_REF = {"newton_schulz": ns_loop, "polar_express": pe_loop}


def test_get_orthogonalization_fn_dispatch_table() -> None:
    # The use_triton=False branch returns the compiled in-repo loop directly (the
    # 2D miscompile that previously forced an eager unwrap has been fixed).
    assert _get_orthogonalization_fn("newton_schulz", True) is ns_loop_triton
    assert _get_orthogonalization_fn("newton_schulz", False) is ns_loop
    assert _get_orthogonalization_fn("polar_express", True) is pe_loop_triton
    assert _get_orthogonalization_fn("polar_express", False) is pe_loop


def test_unknown_strategy_raises() -> None:
    G = torch.randn(16, 8)

    with pytest.raises(ValueError, match="Unknown orthogonalization strategy"):
        _get_orthogonalization_fn(cast(Any, "bogus"), False)
    with pytest.raises(ValueError, match="Unknown orthogonalization strategy"):
        zeropower(G, use_triton=False, strategy=cast(Any, "bogus"))
    with pytest.raises(ValueError, match="Unknown orthogonalization strategy"):
        foreach_zeropower([G], use_triton=False, strategy=cast(Any, "bogus"))


def test_zeropower_polar_express_rejects_more_than_five_steps() -> None:
    G = torch.randn(16, 8)

    with pytest.raises(
        AssertionError,
        match="only supports up to 5 optimization steps",
    ):
        zeropower(G, steps=6, use_triton=False, strategy="polar_express")
    with pytest.raises(
        AssertionError,
        match="only supports up to 5 optimization steps",
    ):
        foreach_zeropower_3d_fsdp(
            cast(Any, [G]), steps=6, use_triton=False, strategy="polar_express"
        )


def test_resolve_eps_respects_strategy_defaults() -> None:
    assert _resolve_eps("newton_schulz", None) == 1e-7
    assert _resolve_eps("polar_express", None) == 1e-6
    assert _resolve_eps("polar_express", 1e-5) == 1e-5


def _zeropower_dtensor_bf16_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    full = torch.randn(16 * world_size, 8, dtype=torch.float32)
    d = distribute_tensor(full.clone(), mesh, [Shard(0)])

    out = zeropower(d, steps=5, use_triton=False, strategy="newton_schulz")
    ref = zeropower(full, steps=5, use_triton=False, strategy="newton_schulz")

    assert isinstance(out, DTensor)
    assert out.dtype is torch.bfloat16
    assert out.placements == d.placements
    torch.testing.assert_close(out.full_tensor(), ref)


def test_zeropower_dtensor_fp32_casts_before_gather() -> None:
    run_distributed(_zeropower_dtensor_bf16_worker, world_size=2)


@requires_cuda
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("shape", [(256, 128), (128, 256), (512, 512)])
def test_zeropower_triton_matches_torch(
    strategy: OrthogonalizationStrategy, shape: tuple[int, int]
) -> None:
    torch.manual_seed(0)
    G = torch.randn(*shape, device="cuda")
    ref = eager(_REF[strategy])
    run_example(
        lambda g: zeropower(g, use_triton=True, strategy=strategy),
        lambda g: ref(g.bfloat16(), STEPS, eps=EPS),
        (G,),
        kernel_name="triton",
        baseline_name="torch",
        rtol=RTOL,
        atol=ATOL,
        max_mismatch_pct=MAX_MISMATCH_PCT,
        benchmark=False,
    )


@requires_cuda
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zeropower_non_triton_dispatch_matches_triton(
    strategy: OrthogonalizationStrategy,
) -> None:
    torch.manual_seed(4)
    G = torch.randn(128, 64, device="cuda")

    out = zeropower(G, use_triton=False, strategy=strategy)
    triton = zeropower(G, use_triton=True, strategy=strategy)

    assert_close(
        out.float(),
        triton.float(),
        rtol=RTOL,
        atol=ATOL,
        max_mismatch_pct=MAX_MISMATCH_PCT,
    )


def test_zeropower_non_triton_polar_express_correct_on_2d() -> None:
    # The non-Triton path dispatches to the compiled pe_loop (the 2D miscompile is
    # fixed), so on a bare 2D matrix it matches the eager reference within bf16
    # tolerance — it is no longer bit-identical, since compile reorders fp ops.
    torch.manual_seed(0)
    G = torch.randn(64, 32)

    out = zeropower(G, use_triton=False, strategy="polar_express")
    ref = eager(pe_loop)(G.bfloat16(), STEPS, eps=EPS)

    assert_close(
        out.float(), ref.float(), rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_foreach_zeropower_returns_same_length_and_order(
    strategy: OrthogonalizationStrategy,
) -> None:
    torch.manual_seed(1)
    Gs = [torch.randn(32, 16) + i for i in range(3)]

    outs = foreach_zeropower(Gs, use_triton=False, strategy=strategy)

    assert isinstance(outs, list)
    assert len(outs) == len(Gs)
    # Each output corresponds (in order) to its own input. foreach stacks into a
    # batched (3D) compiled graph while single zeropower uses a 2D graph, so the
    # match is within bf16 tolerance, not bit-exact.
    for out, g in zip(outs, Gs, strict=True):
        ref = zeropower(g, use_triton=False, strategy=strategy)
        assert_close(
            out.float(),
            ref.float(),
            rtol=RTOL,
            atol=ATOL,
            max_mismatch_pct=(
                PE_FOREACH_MISMATCH_PCT
                if strategy == "polar_express"
                else MAX_MISMATCH_PCT
            ),
        )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_foreach_zeropower_single_element_matches_zeropower(
    strategy: OrthogonalizationStrategy,
) -> None:
    torch.manual_seed(2)
    G = torch.randn(32, 16)

    out = foreach_zeropower([G], use_triton=False, strategy=strategy)[0]
    ref = zeropower(G, use_triton=False, strategy=strategy)

    # Batched (3D) vs single (2D) compiled graphs differ at the bf16 level.
    assert_close(
        out.float(),
        ref.float(),
        rtol=RTOL,
        atol=ATOL,
        max_mismatch_pct=(
            PE_FOREACH_MISMATCH_PCT if strategy == "polar_express" else MAX_MISMATCH_PCT
        ),
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zeropower_returns_bfloat16(strategy: OrthogonalizationStrategy) -> None:
    G = torch.randn(32, 16, dtype=torch.float32)

    out = zeropower(G, use_triton=False, strategy=strategy)

    assert out.dtype is torch.bfloat16


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zeropower_and_foreach_default_use_triton_falls_back_on_cpu(
    strategy: OrthogonalizationStrategy,
) -> None:
    G = torch.randn(16, 8, dtype=torch.float32)

    out_single = zeropower(G, strategy=strategy)
    out_batch = foreach_zeropower([G], strategy=strategy)

    assert out_single.device.type == "cpu"
    assert out_single.dtype is torch.bfloat16
    assert len(out_batch) == 1
    assert out_batch[0].device.type == "cpu"
    assert out_batch[0].dtype is torch.bfloat16


def test_foreach_zeropower_mixed_shapes_raise() -> None:
    with pytest.raises(RuntimeError, match="stack"):
        foreach_zeropower(
            [torch.randn(32, 16), torch.randn(16, 32)],
            use_triton=False,
        )


def test_foreach_zeropower_empty_list_raises() -> None:
    with pytest.raises(IndexError):
        foreach_zeropower([], use_triton=False)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_foreach_zeropower_plain_3d_inputs(strategy: OrthogonalizationStrategy) -> None:
    torch.manual_seed(3)
    Gs = [torch.randn(2, 32, 16) + i for i in range(3)]

    outs = foreach_zeropower(Gs, use_triton=False, strategy=strategy)

    assert len(outs) == len(Gs)
    for out, g in zip(outs, Gs, strict=True):
        ref = zeropower(g, use_triton=False, strategy=strategy)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_is_fsdp_3d_sharded_rejects_plain_tensors() -> None:
    plain = torch.randn(2, 32, 16)

    assert not is_fsdp_3d_sharded([plain])


@requires_cuda
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_foreach_zeropower_triton_matches_torch(strategy: OrthogonalizationStrategy) -> None:
    torch.manual_seed(0)
    Gs = [torch.randn(256, 128, device="cuda") for _ in range(4)]
    ref = eager(_REF[strategy])

    def baseline(gs: list[torch.Tensor]) -> list[torch.Tensor]:
        stacked = torch.stack(gs).bfloat16()
        return list(ref(stacked, steps=STEPS, eps=EPS).unbind(0))

    run_example(
        lambda gs: cast(
            list[torch.Tensor],
            foreach_zeropower(gs, use_triton=True, strategy=strategy),
        ),
        baseline,
        (Gs,),
        kernel_name="triton",
        baseline_name="torch",
        rtol=RTOL,
        atol=ATOL,
        max_mismatch_pct=MAX_MISMATCH_PCT,
        benchmark=False,
    )


def test_zeropower_custom_coefficients_eight_steps_and_single_repeat() -> None:
    torch.manual_seed(12)
    G = torch.randn(32, 16, dtype=torch.float32)
    ns_triple = (3.4445, -4.7750, 2.0315)
    eight_step = (ns_triple,) * 8

    # 8-step custom schedule lifts the 5-step PE cap and defaults steps=len(coefficients).
    out_pe = zeropower(
        G, use_triton=False, strategy="polar_express", coefficients=eight_step, eps=1e-7
    )
    ref_ns = zeropower(G, steps=8, use_triton=False, strategy="newton_schulz", eps=1e-7)
    torch.testing.assert_close(out_pe, ref_ns, rtol=0, atol=0)

    # Single-entry schedule repeats for `steps` iterations.
    out_repeat = zeropower(
        G,
        steps=6,
        use_triton=False,
        strategy="polar_express",
        coefficients=[ns_triple],
        eps=1e-7,
    )
    ref_6 = zeropower(G, steps=6, use_triton=False, strategy="newton_schulz", eps=1e-7)
    torch.testing.assert_close(out_repeat, ref_6, rtol=0, atol=0)

    # foreach_zeropower forwards custom coefficients too.
    outs_batch = foreach_zeropower(
        [G, G * 2.0],
        use_triton=False,
        strategy="polar_express",
        coefficients=eight_step,
        eps=1e-7,
    )
    assert len(outs_batch) == 2
    assert outs_batch[0].shape == G.shape


@pytest.mark.parametrize(
    ("coeffs", "steps", "match"),
    [
        ([], None, "non-empty"),
        ([(1.0, 2.0)], None, "3-tuple"),
        ([(1.0, float("nan"), 0.0)], None, "finite"),
        ([(True, 1.0, 0.0)], None, "finite"),
        ([(1.0, 2.0, 3.0), (1.0, 2.0, 3.0)], 3, "exceeds length"),
    ],
)
def test_zeropower_invalid_coefficients_raise(coeffs, steps, match: str) -> None:
    G = torch.randn(8, 4)
    with pytest.raises(ValueError, match=match):
        zeropower(G, steps=steps, use_triton=False, coefficients=coeffs)
