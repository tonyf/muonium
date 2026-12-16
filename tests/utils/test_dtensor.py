"""Distributed correctness tests for the DTensor code paths.

These exercise the DTensor branches of ``to_local`` / ``zeropower`` /
``foreach_zeropower`` which need a real process group and device mesh. We spawn a
small gloo world on CPU via :func:`run_distributed`, so the tests run anywhere
(no GPUs required) and verify the *distribution plumbing* — sharding,
``full_tensor``, ``redistribute``, ``from_local`` round-trips — matches the plain
single-process result. The Triton kernels are CUDA-only, so every worker uses the
pure-PyTorch iteration (``use_triton=False``).

Each worker seeds RNG identically per rank, so every rank materializes the same
full tensor before sharding; the orthogonalized output (after ``full_tensor``) is
compared against the non-distributed ``zeropower`` of the same input.
"""

from typing import Any, cast

import pytest
import torch
import torch.distributed._functional_collectives as funcol
from testkit import assert_close, run_distributed
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

import muonium.orthogonalize.distributed as orth_dist
import muonium.orthogonalize.orthogonalize as orth_mod
from muonium.orthogonalize import OrthogonalizationStrategy
from muonium.orthogonalize.orthogonalize import (
    foreach_zeropower,
    foreach_zeropower_3d_fsdp,
    get_dtensor_metadata,
    is_fsdp_3d_sharded,
    zeropower,
)
from muonium.utils.dtensor import to_local

STEPS = 5
# bfloat16 orthogonalization; distributed and reference run the identical kernel on
# identical data, so differences come only from redistribution ordering.
RTOL = 1e-2
ATOL = 2e-2
MAX_MISMATCH_PCT = 1.0


# --- workers (must be module-level so torch.multiprocessing.spawn can pickle them) ---


def _to_local_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    full = torch.randn(8 * world_size, 4)
    d = distribute_tensor(full, mesh, [Shard(0)])

    # to_local() returns just this rank's shard...
    local = to_local(d)
    assert not isinstance(local, DTensor)
    assert local.shape[0] == full.shape[0] // world_size
    assert_close(local, full.chunk(world_size, dim=0)[rank], rtol=0, atol=0)
    # ...full_tensor=True gathers the whole thing on every rank.
    gathered = to_local(d, full_tensor=True)
    assert_close(gathered, full, rtol=0, atol=0)
    # Plain tensors pass straight through unchanged.
    plain = torch.randn(3, 3)
    assert to_local(plain) is plain


def _zeropower_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    full = torch.randn(64, 32)
    d = distribute_tensor(full, mesh, [Shard(0)])

    out = zeropower(d, steps=STEPS, use_triton=False, strategy="newton_schulz")
    assert isinstance(out, DTensor)
    # Distributed result, gathered, must match the single-process computation.
    ref = zeropower(full, steps=STEPS, use_triton=False, strategy="newton_schulz")
    assert_close(
        out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
    )
    assert out.placements == d.placements


def _foreach_zeropower_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    fulls = [torch.randn(32, 16) for _ in range(4)]
    ds = [distribute_tensor(f, mesh, [Shard(0)]) for f in fulls]

    outs = foreach_zeropower(ds, steps=STEPS, use_triton=False, strategy="newton_schulz")
    refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False, strategy="newton_schulz")
    assert len(outs) == len(refs)
    for out, ref in zip(outs, refs, strict=True):
        assert isinstance(out, DTensor)
        assert out.placements == ds[0].placements
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def _foreach_zeropower_3d_fsdp_worker(
    rank: int,
    world_size: int,
    strategy: OrthogonalizationStrategy = "newton_schulz",
) -> None:
    # 3D tensors sharded only on dim 0 (FSDP layout): the fast path operates purely
    # on local shards, then rewraps via DTensor.from_local.
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    fulls = [torch.randn(4 * world_size, 16, 8) for _ in range(3)]
    ds = [distribute_tensor(f, mesh, [Shard(0)]) for f in fulls]
    assert is_fsdp_3d_sharded(ds)

    outs = foreach_zeropower_3d_fsdp(ds, steps=STEPS, use_triton=False, strategy=strategy)
    refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False, strategy=strategy)
    assert len(outs) == len(refs)
    for out, ref in zip(outs, refs, strict=True):
        assert isinstance(out, DTensor)
        assert out.placements == ds[0].placements
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def _two_dim_mesh_worker(rank: int, world_size: int) -> None:
    assert world_size == 4
    mesh = init_device_mesh("cpu", (2, 2))
    torch.manual_seed(0)

    full_3d = torch.randn(8, 16, 8)
    fsdp = distribute_tensor(full_3d, mesh, [Shard(0), Replicate()])
    assert is_fsdp_3d_sharded([fsdp])

    replicated_3d = distribute_tensor(full_3d, mesh, [Replicate(), Replicate()])
    assert not is_fsdp_3d_sharded([replicated_3d])

    full = torch.randn(64, 32)
    d = distribute_tensor(full, mesh, [Shard(0), Replicate()])
    out = zeropower(d, steps=STEPS, use_triton=False, strategy="newton_schulz")
    ref = zeropower(full, steps=STEPS, use_triton=False, strategy="newton_schulz")

    assert isinstance(out, DTensor)
    assert out.placements == d.placements
    assert_close(
        out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
    )


def _is_fsdp_3d_sharded_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    # Sharded on dim 0 -> FSDP layout.
    sharded = distribute_tensor(torch.randn(4 * world_size, 8, 8), mesh, [Shard(0)])
    assert is_fsdp_3d_sharded([sharded])
    # Replicated -> not FSDP-sharded.
    replicated = distribute_tensor(torch.randn(8, 8, 8), mesh, [Replicate()])
    assert not is_fsdp_3d_sharded([replicated])
    # 2D shard -> wrong rank, not the 3D FSDP layout.
    two_d = distribute_tensor(torch.randn(4 * world_size, 8), mesh, [Shard(0)])
    assert not is_fsdp_3d_sharded([two_d])
    # 3D tensor sharded along a non-FSDP dimension is not the fast-path layout.
    wrong_dim = distribute_tensor(torch.randn(8, 8 * world_size, 8), mesh, [Shard(1)])
    assert not is_fsdp_3d_sharded([wrong_dim])
    # Plain tensors are never DTensor-sharded.
    plain = torch.randn(8, 8, 8)
    assert not is_fsdp_3d_sharded([plain])
    assert not is_fsdp_3d_sharded([sharded, plain])


def _zeropower_layout_worker(
    rank: int,
    world_size: int,
    placement_kind: str,
    strategy: OrthogonalizationStrategy,
) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    if placement_kind == "replicate":
        placement = Replicate()
        full = torch.randn(64, 32)
    elif placement_kind == "shard0_uneven":
        placement = Shard(0)
        full = torch.randn(65, 32)
    elif placement_kind == "shard1":
        placement = Shard(1)
        full = torch.randn(64, 32)
    else:
        raise AssertionError(f"unknown placement kind {placement_kind}")

    d = distribute_tensor(full, mesh, [placement])
    out = zeropower(d, steps=STEPS, use_triton=False, strategy=strategy)
    ref = zeropower(full, steps=STEPS, use_triton=False, strategy=strategy)

    assert isinstance(out, DTensor)
    assert out.placements == d.placements
    assert_close(
        out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
    )


def _foreach_layout_worker(
    rank: int,
    world_size: int,
    placement_kind: str,
    strategy: OrthogonalizationStrategy,
) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    placement = Replicate() if placement_kind == "replicate" else Shard(1)
    fulls = [torch.randn(64, 32) + i for i in range(3)]
    ds = [distribute_tensor(f, mesh, [placement]) for f in fulls]

    outs = foreach_zeropower(ds, steps=STEPS, use_triton=False, strategy=strategy)
    refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False, strategy=strategy)

    assert len(outs) == len(refs)
    for out, ref, d in zip(outs, refs, ds, strict=True):
        assert isinstance(out, DTensor)
        assert out.placements == d.placements
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def _metadata_and_rejection_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    a = distribute_tensor(torch.randn(8, 8), mesh, [Shard(0)])
    b = distribute_tensor(torch.randn(8, 8), mesh, [Replicate()])
    with pytest.raises(AssertionError):
        get_dtensor_metadata([a, b])

    c = distribute_tensor(torch.randn(16, 8), mesh, [Shard(0)])
    with pytest.raises(AssertionError):
        get_dtensor_metadata([a, c])

    base = torch.randn(8, 8)
    d = distribute_tensor(base.t(), mesh, [Shard(0)])
    with pytest.raises(AssertionError):
        get_dtensor_metadata([a, d])

    two_d = distribute_tensor(torch.randn(8, 8), mesh, [Shard(0)])
    with pytest.raises(AssertionError, match="only works for DTensors"):
        foreach_zeropower_3d_fsdp([two_d], use_triton=False)

    wrong_dim_3d = distribute_tensor(torch.randn(8, 8 * world_size, 8), mesh, [Shard(1)])
    with pytest.raises(AssertionError, match="only works for DTensors"):
        foreach_zeropower_3d_fsdp([wrong_dim_3d], use_triton=False)


# --- tests ---


def test_to_local_distributed() -> None:
    run_distributed(_to_local_worker, world_size=2)


def test_zeropower_dtensor_matches_single_process() -> None:
    run_distributed(_zeropower_worker, world_size=2)


def test_zeropower_dtensor_matches_single_process_world_size_one() -> None:
    run_distributed(_zeropower_worker, world_size=1)


def test_foreach_zeropower_dtensor_matches_single_process() -> None:
    run_distributed(_foreach_zeropower_worker, world_size=2)


@pytest.mark.parametrize("strategy", ["newton_schulz", "polar_express"])
def test_foreach_zeropower_3d_fsdp_matches_single_process(
    strategy: OrthogonalizationStrategy,
) -> None:
    run_distributed(_foreach_zeropower_3d_fsdp_worker, world_size=2, args=(strategy,))


def test_dtensor_two_dim_mesh_layout_round_trip() -> None:
    run_distributed(_two_dim_mesh_worker, world_size=4)


def test_is_fsdp_3d_sharded_classification() -> None:
    run_distributed(_is_fsdp_3d_sharded_worker, world_size=2)


@pytest.mark.parametrize("strategy", ["newton_schulz", "polar_express"])
@pytest.mark.parametrize("placement_kind", ["replicate", "shard0_uneven", "shard1"])
def test_zeropower_dtensor_layouts_match_single_process(
    placement_kind: str, strategy: OrthogonalizationStrategy
) -> None:
    run_distributed(
        _zeropower_layout_worker,
        world_size=2,
        args=(placement_kind, strategy),
    )


@pytest.mark.parametrize("strategy", ["newton_schulz", "polar_express"])
@pytest.mark.parametrize("placement_kind", ["replicate", "shard1"])
def test_foreach_zeropower_dtensor_layouts_match_single_process(
    placement_kind: str, strategy: OrthogonalizationStrategy
) -> None:
    run_distributed(
        _foreach_layout_worker,
        world_size=2,
        args=(placement_kind, strategy),
    )


def test_metadata_consistency_and_fsdp_fast_path_rejection() -> None:
    run_distributed(_metadata_and_rejection_worker, world_size=2)


def _fsdp_3d_zero_collectives_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(11)
    fulls = [torch.randn(4 * world_size, 16, 8) + i for i in range(3)]
    ds = [distribute_tensor(f, mesh, [Shard(0)]) for f in fulls]

    a2a_calls = 0
    ag_calls = 0
    redist_calls = 0
    orig_a2a = funcol.all_to_all_single
    orig_ag = funcol.all_gather_tensor
    orig_redist = DTensor.redistribute

    def spy_a2a(*args, **kwargs):
        nonlocal a2a_calls
        a2a_calls += 1
        return orig_a2a(*args, **kwargs)

    def spy_ag(*args, **kwargs):
        nonlocal ag_calls
        ag_calls += 1
        return orig_ag(*args, **kwargs)

    def spy_redist(self, *args, **kwargs):
        nonlocal redist_calls
        redist_calls += 1
        return orig_redist(self, *args, **kwargs)

    cast(Any, funcol).all_to_all_single = spy_a2a
    cast(Any, funcol).all_gather_tensor = spy_ag
    cast(Any, DTensor).redistribute = spy_redist
    try:
        outs = foreach_zeropower(ds, steps=STEPS, use_triton=False, strategy="newton_schulz")
    finally:
        cast(Any, funcol).all_to_all_single = orig_a2a
        cast(Any, funcol).all_gather_tensor = orig_ag
        cast(Any, DTensor).redistribute = orig_redist

    assert a2a_calls == 0
    assert ag_calls == 0
    assert redist_calls == 0
    refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False, strategy="newton_schulz")
    for out, ref in zip(outs, refs, strict=True):
        assert isinstance(out, DTensor)
        assert out.placements == ds[0].placements
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def _ep_fsdp_3d_worker(
    rank: int,
    world_size: int,
    e_count: int,
    batch: int,
    tall: bool,
    strategy: OrthogonalizationStrategy,
) -> None:
    assert world_size == 4
    mesh = init_device_mesh("cpu", (2, 2))
    torch.manual_seed(21)
    shape = (e_count, 32, 16) if tall else (e_count, 16, 32)
    fulls = [torch.randn(shape) + i for i in range(batch)]
    ds = [distribute_tensor(f, mesh, [Shard(1), Shard(0)]) for f in fulls]

    a2a_groups: list[object] = []
    ag_calls = 0
    orig_a2a = funcol.all_to_all_single
    orig_ag = funcol.all_gather_tensor

    def spy_a2a(tensor, out_s, in_s, group, *args, **kwargs):
        a2a_groups.append(group)
        return orig_a2a(tensor, out_s, in_s, group, *args, **kwargs)

    def spy_ag(*args, **kwargs):
        nonlocal ag_calls
        ag_calls += 1
        return orig_ag(*args, **kwargs)

    cast(Any, funcol).all_to_all_single = spy_a2a
    cast(Any, funcol).all_gather_tensor = spy_ag
    try:
        outs = foreach_zeropower(ds, steps=STEPS, use_triton=False, strategy=strategy)
    finally:
        cast(Any, funcol).all_to_all_single = orig_a2a
        cast(Any, funcol).all_gather_tensor = orig_ag

    edp_group = mesh.get_group(0)
    ep_group = mesh.get_group(1)
    assert len(a2a_groups) == 2
    assert all(g == edp_group for g in a2a_groups)
    assert ep_group not in a2a_groups
    assert ag_calls == 0

    refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False, strategy=strategy)
    for out, ref in zip(outs, refs, strict=True):
        assert isinstance(out, DTensor)
        assert out.placements == ds[0].placements
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def _tp_fsdp_3d_worker(
    rank: int,
    world_size: int,
    shard_dim_tp: int,
    tall: bool,
    strategy: OrthogonalizationStrategy,
) -> None:
    assert world_size == 4
    mesh = init_device_mesh("cpu", (2, 2))
    torch.manual_seed(31)
    shape = (4, 32, 16) if tall else (4, 16, 32)
    fulls = [torch.randn(shape) + i for i in range(2)]
    ds = [distribute_tensor(f, mesh, [Shard(0), Shard(shard_dim_tp)]) for f in fulls]

    a2a_groups: list[object] = []
    ag_calls = 0
    orig_a2a = funcol.all_to_all_single
    orig_ag = funcol.all_gather_tensor

    def spy_a2a(tensor, out_s, in_s, group, *args, **kwargs):
        a2a_groups.append(group)
        return orig_a2a(tensor, out_s, in_s, group, *args, **kwargs)

    def spy_ag(*args, **kwargs):
        nonlocal ag_calls
        ag_calls += 1
        return orig_ag(*args, **kwargs)

    cast(Any, funcol).all_to_all_single = spy_a2a
    cast(Any, funcol).all_gather_tensor = spy_ag
    try:
        outs = foreach_zeropower(ds, steps=STEPS, use_triton=False, strategy=strategy)
    finally:
        cast(Any, funcol).all_to_all_single = orig_a2a
        cast(Any, funcol).all_gather_tensor = orig_ag

    dp_group = mesh.get_group(0)
    tp_group = mesh.get_group(1)
    assert len(a2a_groups) == 2
    assert all(g == tp_group for g in a2a_groups)
    assert dp_group not in a2a_groups
    assert ag_calls == 0

    refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False, strategy=strategy)
    for out, ref in zip(outs, refs, strict=True):
        assert isinstance(out, DTensor)
        assert out.placements == ds[0].placements
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def _ep_tp_fsdp_3d_worker(
    rank: int,
    world_size: int,
    placements: tuple[Shard, Shard, Shard],
    strategy: OrthogonalizationStrategy,
) -> None:
    assert world_size == 8
    mesh = init_device_mesh("cpu", (2, 2, 2))
    torch.manual_seed(41)
    fulls = [torch.randn(4, 16, 8) + i for i in range(2)]
    ds = [distribute_tensor(f, mesh, list(placements)) for f in fulls]

    a2a_groups: list[object] = []
    orig_a2a = funcol.all_to_all_single

    def spy_a2a(tensor, out_s, in_s, group, *args, **kwargs):
        a2a_groups.append(group)
        return orig_a2a(tensor, out_s, in_s, group, *args, **kwargs)

    cast(Any, funcol).all_to_all_single = spy_a2a
    try:
        outs = foreach_zeropower(ds, steps=STEPS, use_triton=False, strategy=strategy)
    finally:
        cast(Any, funcol).all_to_all_single = orig_a2a

    ep_group = mesh.get_group(0)
    assert ep_group not in a2a_groups
    assert len(a2a_groups) == 4

    refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False, strategy=strategy)
    for out, ref in zip(outs, refs, strict=True):
        assert isinstance(out, DTensor)
        assert out.placements == ds[0].placements
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def _two_dim_mesh_foreach_worker(rank: int, world_size: int) -> None:
    assert world_size == 4
    mesh = init_device_mesh("cpu", (2, 2))
    coord = mesh.get_coordinate()
    assert coord is not None
    torch.manual_seed(51)

    # 1. Cross-dim 2D dense sharding with B=1 (idle ranks skip _run_orthogonalize), B=3, B=4.
    orig_run = orth_dist._run_orthogonalize
    ortho_shapes: list[tuple[int, ...]] = []
    for placements in ([Shard(0), Shard(1)], [Shard(1), Shard(0)]):
        for batch in (1, 3, 4):
            fulls = [torch.randn(16, 8) + i for i in range(batch)]
            ds = [distribute_tensor(f, mesh, placements) for f in fulls]
            ortho_shapes.clear()

            def spy_run(X, *args, **kwargs):
                ortho_shapes.append(tuple(X.shape))
                return orig_run(X, *args, **kwargs)

            cast(Any, orth_dist)._run_orthogonalize = spy_run
            try:
                outs = foreach_zeropower(ds, steps=STEPS, use_triton=False)
            finally:
                cast(Any, orth_dist)._run_orthogonalize = orig_run

            if batch == 1:
                if tuple(coord) == (0, 0):
                    assert ortho_shapes == [(1, 16, 8)]
                else:
                    assert ortho_shapes == []
            elif batch == 3:
                if tuple(coord) == (1, 1):
                    assert ortho_shapes == []
                else:
                    assert ortho_shapes == [(1, 16, 8)]
            else:
                assert ortho_shapes == [(1, 16, 8)]

            refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False)
            for out, ref in zip(outs, refs, strict=True):
                assert isinstance(out, DTensor)
                assert out.placements == ds[0].placements
                assert_close(
                    out.full_tensor(),
                    ref,
                    rtol=RTOL,
                    atol=ATOL,
                    max_mismatch_pct=MAX_MISMATCH_PCT,
                )

    # 2. Same-dim double sharding (Shard(0), Shard(0)) and (Shard(1), Shard(1)), even & uneven.
    for placements, shape in [
        ([Shard(0), Shard(0)], (16, 8)),
        ([Shard(0), Shard(0)], (11, 8)),
        ([Shard(1), Shard(1)], (8, 16)),
        ([Shard(1), Shard(1)], (8, 11)),
    ]:
        fulls = [torch.randn(shape) + i for i in range(4)]
        ds = [distribute_tensor(f, mesh, placements) for f in fulls]
        outs = foreach_zeropower(ds, steps=STEPS, use_triton=False)
        refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False)
        for out, ref in zip(outs, refs, strict=True):
            assert isinstance(out, DTensor)
            assert out.placements == ds[0].placements
            assert_close(
                out.full_tensor(),
                ref,
                rtol=RTOL,
                atol=ATOL,
                max_mismatch_pct=MAX_MISMATCH_PCT,
            )

    # 3. HSDP (Replicate(), Shard(0)) on 2D weights and 3D experts.
    orig_ag = funcol.all_gather_tensor
    for batch in (1, 3, 4):
        fulls = [torch.randn(16, 8) + i for i in range(batch)]
        ds = [distribute_tensor(f, mesh, [Replicate(), Shard(0)]) for f in fulls]
        ag_calls = 0

        def spy_ag(*args, **kwargs):
            nonlocal ag_calls
            ag_calls += 1
            return orig_ag(*args, **kwargs)

        cast(Any, funcol).all_gather_tensor = spy_ag
        try:
            outs = foreach_zeropower(ds, steps=STEPS, use_triton=False)
        finally:
            cast(Any, funcol).all_gather_tensor = orig_ag

        # Replicate runs first on B=1, so batch == 1 skips all_gather_tensor.
        if batch == 1:
            assert ag_calls == 0
        else:
            assert ag_calls == 1
        refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False)
        for out, ref in zip(outs, refs, strict=True):
            assert isinstance(out, DTensor)
            assert out.placements == ds[0].placements
            assert_close(
                out.full_tensor(),
                ref,
                rtol=RTOL,
                atol=ATOL,
                max_mismatch_pct=MAX_MISMATCH_PCT,
            )

    # HSDP 3D experts: (Replicate(), Shard(0)) -> 0 all_to_all, 1 all_gather.
    fulls_3d = [torch.randn(4, 16, 8) + i for i in range(2)]
    ds_3d = [distribute_tensor(f, mesh, [Replicate(), Shard(0)]) for f in fulls_3d]
    a2a_calls = 0
    ag_calls = 0
    orig_a2a = funcol.all_to_all_single
    orig_ag = funcol.all_gather_tensor

    def spy_a2a(*args, **kwargs):
        nonlocal a2a_calls
        a2a_calls += 1
        return orig_a2a(*args, **kwargs)

    def spy_ag2(*args, **kwargs):
        nonlocal ag_calls
        ag_calls += 1
        return orig_ag(*args, **kwargs)

    cast(Any, funcol).all_to_all_single = spy_a2a
    cast(Any, funcol).all_gather_tensor = spy_ag2
    try:
        outs_3d = foreach_zeropower(ds_3d, steps=STEPS, use_triton=False)
    finally:
        cast(Any, funcol).all_to_all_single = orig_a2a
        cast(Any, funcol).all_gather_tensor = orig_ag
    assert a2a_calls == 0
    assert ag_calls == 1
    refs_3d = foreach_zeropower(fulls_3d, steps=STEPS, use_triton=False)
    for out, ref in zip(outs_3d, refs_3d, strict=True):
        assert isinstance(out, DTensor)
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )

    # 4. 4D tensor (2, 4, 16, 8) with (Shard(0), Shard(2)) on (2, 2) mesh.
    fulls_4d = [torch.randn(2, 4, 16, 8) + i for i in range(2)]
    ds_4d = [distribute_tensor(f, mesh, [Shard(0), Shard(2)]) for f in fulls_4d]
    outs_4d = foreach_zeropower(ds_4d, steps=STEPS, use_triton=False)
    refs_4d = foreach_zeropower(fulls_4d, steps=STEPS, use_triton=False)
    for out, ref in zip(outs_4d, refs_4d, strict=True):
        assert isinstance(out, DTensor)
        assert out.placements == ds_4d[0].placements
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def _replicate_uneven_empty_worker(rank: int, world_size: int) -> None:
    assert world_size == 2
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(61)

    # 1. Replicate() with B=1 (0 collectives) and B=3 (1 all_gather).
    orig_ag = funcol.all_gather_tensor
    for batch in (1, 3):
        fulls = [torch.randn(16, 8) + i for i in range(batch)]
        ds = [distribute_tensor(f, mesh, [Replicate()]) for f in fulls]
        ag_calls = 0

        def spy_ag(*args, **kwargs):
            nonlocal ag_calls
            ag_calls += 1
            return orig_ag(*args, **kwargs)

        cast(Any, funcol).all_gather_tensor = spy_ag
        try:
            outs = foreach_zeropower(ds, steps=STEPS, use_triton=False)
        finally:
            cast(Any, funcol).all_gather_tensor = orig_ag
        assert ag_calls == (0 if batch == 1 else 1)
        refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False)
        for out, ref in zip(outs, refs, strict=True):
            assert isinstance(out, DTensor)
            assert_close(
                out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
            )

    # 2. Uneven shards (2D & 3D) and empty local shards (M=1 on 2 ranks, E=1 on 2 ranks).
    cases: list[tuple[tuple[int, ...], list[Shard], int]] = [
        ((65, 32), [Shard(0)], 3),
        ((32, 65), [Shard(1)], 3),
        ((5, 16, 8), [Shard(1)], 2),
        ((5, 16, 8), [Shard(0)], 2),
        ((1, 16), [Shard(0)], 2),
        ((1, 16, 8), [Shard(0)], 2),
    ]
    for shape, placements, batch in cases:
        fulls = [torch.randn(shape) + i for i in range(batch)]
        ds = [distribute_tensor(f, mesh, placements) for f in fulls]
        outs = foreach_zeropower(ds, steps=STEPS, use_triton=False)
        refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False)
        for out, ref in zip(outs, refs, strict=True):
            assert isinstance(out, DTensor)
            assert out.placements == ds[0].placements
            assert_close(
                out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
            )


def test_fsdp_3d_zero_collectives() -> None:
    run_distributed(_fsdp_3d_zero_collectives_worker, world_size=2)


@pytest.mark.parametrize("strategy", ["newton_schulz", "polar_express"])
@pytest.mark.parametrize(
    ("e_count", "batch", "tall"),
    [(4, 2, True), (6, 1, False), (6, 3, True)],
)
def test_ep_fsdp_3d_zero_cross_ep_comm(
    e_count: int, batch: int, tall: bool, strategy: OrthogonalizationStrategy
) -> None:
    run_distributed(
        _ep_fsdp_3d_worker,
        world_size=4,
        args=(e_count, batch, tall, strategy),
    )


@pytest.mark.parametrize("strategy", ["newton_schulz", "polar_express"])
@pytest.mark.parametrize(("shard_dim_tp", "tall"), [(1, True), (2, False)])
def test_tp_fsdp_3d_zero_cross_dp_comm(
    shard_dim_tp: int, tall: bool, strategy: OrthogonalizationStrategy
) -> None:
    run_distributed(
        _tp_fsdp_3d_worker,
        world_size=4,
        args=(shard_dim_tp, tall, strategy),
    )


@pytest.mark.parametrize("strategy", ["newton_schulz", "polar_express"])
@pytest.mark.parametrize(
    "placements",
    [
        (Shard(0), Shard(1), Shard(2)),
        (Shard(0), Shard(2), Shard(1)),
    ],
)
def test_ep_tp_fsdp_3d_zero_cross_ep_comm(
    placements: tuple[Shard, Shard, Shard], strategy: OrthogonalizationStrategy
) -> None:
    run_distributed(
        _ep_tp_fsdp_3d_worker,
        world_size=8,
        args=(placements, strategy),
    )


def test_two_dim_mesh_foreach_multi_axis() -> None:
    run_distributed(_two_dim_mesh_foreach_worker, world_size=4)


def test_replicate_uneven_and_empty_shards() -> None:
    run_distributed(_replicate_uneven_empty_worker, world_size=2)


def _rotating_owner_offset_worker(rank: int, world_size: int) -> None:
    assert world_size == 4
    torch.manual_seed(71)
    mesh_1d = init_device_mesh("cpu", (world_size,))
    mesh_2d = init_device_mesh("cpu", (2, 2))
    coord_2d = mesh_2d.get_coordinate()
    assert coord_2d is not None

    # 1. 1D mesh (4,): B=1 with owner_offset=0..3 routes to ranks 0..3 respectively.
    orig_run = orth_dist._run_orthogonalize
    full_1 = [torch.randn(16, 8)]
    ds_1 = [distribute_tensor(full_1[0], mesh_1d, [Shard(0)])]
    ref_1 = foreach_zeropower(full_1, steps=STEPS, use_triton=False)
    for offset in range(4):
        ortho_calls = 0

        def spy_run(X, *args, **kwargs):
            nonlocal ortho_calls
            ortho_calls += 1
            return orig_run(X, *args, **kwargs)

        cast(Any, orth_dist)._run_orthogonalize = spy_run
        try:
            outs = foreach_zeropower(
                ds_1, steps=STEPS, use_triton=False, owner_offset=offset
            )
        finally:
            cast(Any, orth_dist)._run_orthogonalize = orig_run

        assert ortho_calls == (1 if rank == offset else 0)
        assert isinstance(outs[0], DTensor)
        assert_close(
            outs[0].full_tensor(),
            ref_1[0],
            rtol=RTOL,
            atol=ATOL,
            max_mismatch_pct=MAX_MISMATCH_PCT,
        )

    # 2. 2D mesh (2, 2): B=1 on (Shard(0), Shard(1)) with owner_offset=0..3 routes all coords.
    expected_coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
    ds_2d = [distribute_tensor(full_1[0], mesh_2d, [Shard(0), Shard(1)])]
    for offset, expected_coord in enumerate(expected_coords):
        ortho_calls = 0

        def spy_run_2d(X, *args, **kwargs):
            nonlocal ortho_calls
            ortho_calls += 1
            return orig_run(X, *args, **kwargs)

        cast(Any, orth_dist)._run_orthogonalize = spy_run_2d
        try:
            outs_2d = foreach_zeropower(
                ds_2d, steps=STEPS, use_triton=False, owner_offset=offset
            )
        finally:
            cast(Any, orth_dist)._run_orthogonalize = orig_run

        assert ortho_calls == (1 if tuple(coord_2d) == expected_coord else 0)
        assert isinstance(outs_2d[0], DTensor)
        assert_close(
            outs_2d[0].full_tensor(),
            ref_1[0],
            rtol=RTOL,
            atol=ATOL,
            max_mismatch_pct=MAX_MISMATCH_PCT,
        )

    # 3. Wrap-around B=3 with owner_offset=2 -> ranks 2, 3, 0 active (rank 1 idle).
    full_3 = [torch.randn(16, 8) + i for i in range(3)]
    ds_3 = [distribute_tensor(f, mesh_1d, [Shard(0)]) for f in full_3]
    ortho_calls = 0

    def spy_run_3(X, *args, **kwargs):
        nonlocal ortho_calls
        ortho_calls += 1
        return orig_run(X, *args, **kwargs)

    cast(Any, orth_dist)._run_orthogonalize = spy_run_3
    try:
        outs_3 = foreach_zeropower(ds_3, steps=STEPS, use_triton=False, owner_offset=2)
    finally:
        cast(Any, orth_dist)._run_orthogonalize = orig_run
    assert ortho_calls == (0 if rank == 1 else 1)
    refs_3 = foreach_zeropower(full_3, steps=STEPS, use_triton=False)
    for out, ref in zip(outs_3, refs_3, strict=True):
        assert isinstance(out, DTensor)
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )

    # 4. Partial chunk wrap-around B=5 with owner_offset=3 (G_next=2).
    full_5 = [torch.randn(16, 8) + i for i in range(5)]
    ds_5 = [distribute_tensor(f, mesh_1d, [Shard(0)]) for f in full_5]
    outs_5 = foreach_zeropower(ds_5, steps=STEPS, use_triton=False, owner_offset=3)
    refs_5 = foreach_zeropower(full_5, steps=STEPS, use_triton=False)
    for out, ref in zip(outs_5, refs_5, strict=True):
        assert isinstance(out, DTensor)
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )

    # 5. Replicate() with owner_offset=1 and B=3.
    ds_rep = [distribute_tensor(f, mesh_1d, [Replicate()]) for f in full_3]
    outs_rep = foreach_zeropower(ds_rep, steps=STEPS, use_triton=False, owner_offset=1)
    for out, ref in zip(outs_rep, refs_3, strict=True):
        assert isinstance(out, DTensor)
        assert_close(
            out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
        )


def test_foreach_zeropower_rotating_owner_offset() -> None:
    run_distributed(_rotating_owner_offset_worker, world_size=4)


def _run_depth2_waves_async(
    waves: list[list[tuple[list[DTensor], int]]],
) -> list[list[list[DTensor]]]:
    """Run waves through the exact Layer 2 depth-2 start/finish pipeline."""

    def launch_fwd(wave):
        return [
            orth_mod.start_forward_ortho(gs, owner_offset=offset) for gs, offset in wave
        ]

    def compute_and_start_rev(handles):
        for h in handles:
            orth_mod.finish_forward_and_compute_ortho(
                h,
                strategy="newton_schulz",
                steps=STEPS,
                eps=1e-7,
                use_triton=False,
                schedule=None,
            )
        for h in handles:
            orth_mod.start_reverse_ortho(h)

    def finish_rev(handles):
        return [orth_mod.finish_reverse_ortho(h) for h in handles]

    results: list[list[list[DTensor]]] = []
    cur = launch_fwd(waves[0])
    prev = None
    for i in range(len(waves)):
        nxt = launch_fwd(waves[i + 1]) if i + 1 < len(waves) else None
        compute_and_start_rev(cur)
        if prev is not None:
            results.append(finish_rev(prev))
        prev = cur
        cur = nxt
    if prev is not None:
        results.append(finish_rev(prev))
    return results


def _multi_axis_packed_wave_and_depth2_worker(rank: int, world_size: int) -> None:
    assert world_size == 4
    torch.manual_seed(81)
    mesh = init_device_mesh("cpu", (2, 2))

    # 1. Packed rotating-owner repro: two B=1 different shapes on (Shard(0), Shard(1))
    # with owner_offset=0, 1.
    full_a = [torch.randn(16, 8)]
    full_b = [torch.randn(32, 8)]
    ds_a = [distribute_tensor(full_a[0], mesh, [Shard(0), Shard(1)])]
    ds_b = [distribute_tensor(full_b[0], mesh, [Shard(0), Shard(1)])]
    h0 = orth_mod.start_forward_ortho(ds_a, owner_offset=0)
    h1 = orth_mod.start_forward_ortho(ds_b, owner_offset=1)
    for h in (h0, h1):
        orth_mod.finish_forward_and_compute_ortho(
            h,
            strategy="newton_schulz",
            steps=STEPS,
            eps=1e-7,
            use_triton=False,
            schedule=None,
        )
    for h in (h0, h1):
        orth_mod.start_reverse_ortho(h)
    out_a = orth_mod.finish_reverse_ortho(h0)
    out_b = orth_mod.finish_reverse_ortho(h1)
    ref_a = foreach_zeropower(full_a, steps=STEPS, use_triton=False)
    ref_b = foreach_zeropower(full_b, steps=STEPS, use_triton=False)
    assert_close(
        out_a[0].full_tensor(),
        ref_a[0],
        rtol=RTOL,
        atol=ATOL,
        max_mismatch_pct=MAX_MISMATCH_PCT,
    )
    assert_close(
        out_b[0].full_tensor(),
        ref_b[0],
        rtol=RTOL,
        atol=ATOL,
        max_mismatch_pct=MAX_MISMATCH_PCT,
    )

    # 2. 3-wave depth-2 pipelined sequence across multi-axis layouts.
    full_c = [torch.randn(8, 24)]
    ds_c = [distribute_tensor(full_c[0], mesh, [Shard(0), Shard(1)])]
    full_d = [torch.randn(16, 8) + i for i in range(3)]
    ds_d = [distribute_tensor(f, mesh, [Shard(0), Shard(1)]) for f in full_d]
    waves_shard = [
        [(ds_a, 0), (ds_b, 1)],
        [(ds_c, 2)],
        [(ds_d, 3)],
    ]
    res_shard = _run_depth2_waves_async(waves_shard)
    expected_shard = [
        [ref_a, ref_b],
        [foreach_zeropower(full_c, steps=STEPS, use_triton=False)],
        [foreach_zeropower(full_d, steps=STEPS, use_triton=False)],
    ]
    for w_outs, w_refs in zip(res_shard, expected_shard, strict=True):
        for outs, refs in zip(w_outs, w_refs, strict=True):
            for out, ref in zip(outs, refs, strict=True):
                assert_close(
                    out.full_tensor(),
                    ref,
                    rtol=RTOL,
                    atol=ATOL,
                    max_mismatch_pct=MAX_MISMATCH_PCT,
                )

    for placements, batches in [
        ([Replicate(), Replicate()], (2, 3, 5)),
        ([Replicate(), Shard(0)], (1, 3, 4)),
    ]:
        full_groups = [
            [torch.randn(16, 8) + (10 * wi + i) for i in range(b)]
            for wi, b in enumerate(batches)
        ]
        waves = [
            [([distribute_tensor(f, mesh, placements) for f in fg], wi)]
            for wi, fg in enumerate(full_groups)
        ]
        res = _run_depth2_waves_async(waves)
        for w_outs, fg in zip(res, full_groups, strict=True):
            refs = foreach_zeropower(fg, steps=STEPS, use_triton=False)
            for out, ref in zip(w_outs[0], refs, strict=True):
                assert_close(
                    out.full_tensor(),
                    ref,
                    rtol=RTOL,
                    atol=ATOL,
                    max_mismatch_pct=MAX_MISMATCH_PCT,
                )


def test_multi_axis_packed_wave_and_depth2_pipeline() -> None:
    run_distributed(_multi_axis_packed_wave_and_depth2_worker, world_size=4)


def _2d_owner_rotation_carry_worker(rank: int, world_size: int) -> None:
    assert world_size == 8
    torch.manual_seed(91)
    mesh = init_device_mesh("cpu", (2, 4))
    coord = mesh.get_coordinate()
    assert coord is not None

    fulls = [torch.randn(16, 8) + i for i in range(3)]
    ds = [distribute_tensor(f, mesh, [Shard(0), Shard(1)]) for f in fulls]
    refs = foreach_zeropower(fulls, steps=STEPS, use_triton=False)

    orig_run = orth_dist._run_orthogonalize
    for offset, expected_coords in [
        (0, {(0, 0), (0, 1), (0, 2)}),
        (3, {(0, 3), (1, 0), (1, 1)}),
    ]:
        ortho_calls = 0

        def spy_run(X, *args, **kwargs):
            nonlocal ortho_calls
            ortho_calls += 1
            return orig_run(X, *args, **kwargs)

        cast(Any, orth_dist)._run_orthogonalize = spy_run
        try:
            outs = foreach_zeropower(ds, steps=STEPS, use_triton=False, owner_offset=offset)
        finally:
            cast(Any, orth_dist)._run_orthogonalize = orig_run

        assert ortho_calls == (1 if tuple(coord) in expected_coords else 0), (
            offset,
            coord,
            ortho_calls,
        )
        for out, ref in zip(outs, refs, strict=True):
            assert isinstance(out, DTensor)
            assert_close(
                out.full_tensor(), ref, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT
            )


def test_2d_owner_rotation_carry_non_divisor() -> None:
    run_distributed(_2d_owner_rotation_carry_worker, world_size=8)
