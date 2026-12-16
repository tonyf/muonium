"""Tests for the pluggable Muon algorithm registry, NorMuon, and split_sizes.

The registry/API tests run on CPU with ``zeropower`` stubbed to identity (the
same seam existing optim tests use), so they check the framework wiring and the
algorithm math without paying for real orthogonalization. Real-kernel parity
and DTensor coverage are CUDA-gated, mirroring test_optim_foreach.py.
"""

import math
from typing import Any, ClassVar, cast

import pytest
import torch
import torch.nn as nn
from testkit import run_distributed
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

import muonium.optim.algorithms.base as algo_base
import muonium.optim.algorithms.split as algo_split
import muonium.optim.driver as optim_driver
from muonium import (
    Muon,
    MuonAlgorithm,
    get_algorithm,
    register_muon_algorithm,
    registered_algorithms,
)
from muonium.optim.algorithms import split_lr_scales

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
requires_2_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires >= 2 CUDA devices"
)

# Tolerances for CUDA tests running real bf16 orthogonalization; see
# test_optim_foreach.py for the rationale.
RTOL = 1e-2
ATOL = 3e-2
MAX_MISMATCH_PCT = 5.0


def assert_close_pct(actual, expected, *, rtol, atol, max_mismatch_pct, msg=None):
    actual = actual.detach().to(torch.float32)
    expected = expected.detach().to(torch.float32)
    mismatched = ~torch.isclose(actual, expected, rtol=rtol, atol=atol)
    pct = 100.0 * mismatched.sum().item() / max(mismatched.numel(), 1)
    if pct > max_mismatch_pct:
        raise AssertionError(
            (msg or "")
            + f"\n{pct:.4f}% of elements mismatched (allowed {max_mismatch_pct:.4f}%) "
            f"at rtol={rtol}, atol={atol}"
        )


# --- registry -----------------------------------------------------------------------


@register_muon_algorithm
class _SignDescent(MuonAlgorithm):
    """Toy third-party algorithm: sign of the raw gradient, no orthogonalization."""

    name = "test-signsgd"
    options: ClassVar[dict[str, Any]] = {"scale": 1.0}

    # Lax keyword signature (everything else lands in **kwargs) is the supported
    # pattern for third-party algorithms; options always arrive as keywords.
    def update(self, param, grad, state, lr_ratio, *, lr, scale, **kwargs):  # ty: ignore[invalid-method-override]
        state["momentum_buffer"].copy_(grad)
        param.copy_(param - lr * scale * grad.sign())


def test_builtin_algorithms_are_registered():
    builtins = {"muon", "muonc", "normuon", "muonh", "normuonh", "adamh", "dimuon"}
    assert builtins.issubset(set(registered_algorithms()))


def test_get_algorithm_unknown_name_raises_with_known_names():
    with pytest.raises(ValueError, match="Unknown algorithm 'nope'") as excinfo:
        get_algorithm("nope")
    assert "muon" in str(excinfo.value)


def test_constructor_rejects_unknown_algorithm_via_group():
    p = nn.Parameter(torch.randn(2, 2))
    with pytest.raises(ValueError, match="Unknown algorithm"):
        Muon([{"params": [p], "algorithm": "rmsprop"}])


def test_register_rejects_reserved_and_duplicate_names_and_shadowed_options():
    class ReservedName(MuonAlgorithm):
        name = "adam"

        def update(self, *args, **kwargs):
            pass

    with pytest.raises(ValueError, match="reserved for the Adam path"):
        register_muon_algorithm(ReservedName)

    class DuplicateName(MuonAlgorithm):
        name = "muon"

        def update(self, *args, **kwargs):
            pass

    with pytest.raises(ValueError, match="already registered"):
        register_muon_algorithm(DuplicateName)

    class ShadowedOption(MuonAlgorithm):
        name = "test-shadowed"
        options: ClassVar[dict[str, Any]] = {"momentum": 0.5}

        def update(self, *args, **kwargs):
            pass

    with pytest.raises(ValueError, match="reserved group keys"):
        register_muon_algorithm(ShadowedOption)


def test_custom_registered_algorithm_steps_end_to_end():
    p = nn.Parameter(torch.ones(2, 3))
    grad = torch.tensor([[1.0, -2.0, 0.5], [-0.25, 3.0, -1.0]])
    p.grad = grad.clone()
    optimizer = Muon([{"params": [p], "algorithm": "test-signsgd", "scale": 2.0}], lr=0.1)

    assert optimizer.param_groups[0]["scale"] == 2.0

    optimizer.step()

    torch.testing.assert_close(p, torch.ones(2, 3) - 0.1 * 2.0 * grad.sign())
    torch.testing.assert_close(optimizer.state[p]["momentum_buffer"], grad)


def test_custom_algorithm_option_falls_back_to_declared_default():
    p = nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([{"params": [p], "algorithm": "test-signsgd"}])
    assert optimizer.param_groups[0]["scale"] == 1.0


# --- group mixing ------------------------------------------------------------------


def test_mixed_muon_normuon_and_adam_groups_step(monkeypatch):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    muon_p = nn.Parameter(torch.randn(4, 3))
    normuon_p = nn.Parameter(torch.randn(4, 3))
    adam_p = nn.Parameter(torch.randn(5))
    optimizer = Muon(
        [
            {"params": [muon_p]},
            {"params": [normuon_p], "algorithm": "normuon", "muon_beta2": 0.9},
            {"params": [adam_p], "algorithm": "adamw", "fused": False},
        ]
    )
    before = [t.detach().clone() for t in (muon_p, normuon_p, adam_p)]
    for t in (muon_p, normuon_p, adam_p):
        t.grad = torch.randn_like(t)

    optimizer.step()

    for t, old in zip((muon_p, normuon_p, adam_p), before, strict=True):
        assert not torch.equal(t, old)
    assert "variance_neuron" not in optimizer.state[muon_p]
    assert set(optimizer.state[normuon_p]) == {
        "step",
        "momentum_buffer",
        "variance_neuron",
        "lr_ratio",
    }
    assert optimizer.state[normuon_p]["variance_neuron"].shape == (4, 1)
    assert optimizer.param_groups[1]["muon_beta2"] == 0.9


# --- NorMuon numerics ----------------------------------------------------------------


def _normuon_reference_step(p, g, buf, v, *, lr, wd, cautious, momentum, nesterov, beta2):
    """Straight-line transcription of the NorMuon math with identity zeropower.

    flatten defaults to False, so 3D tensors stay batches of matrices: all norms
    are per-matrix (keepdim over the last two dims) and lr_ratio comes from the
    matrix dims.
    """
    buf.lerp_(g, 1 - momentum)
    u = torch.lerp(g, buf, momentum) if nesterov else buf.clone()

    norm_u = u.norm(p=2, dim=(-2, -1), keepdim=True)
    v.lerp_((u * u).mean(dim=-1, keepdim=True), 1 - beta2)
    u = u / (v.sqrt() + 1e-8)
    u = u * (norm_u / u.norm(p=2, dim=(-2, -1), keepdim=True).clamp(min=1e-8))

    lr_ratio = math.sqrt(max(1.0, p.shape[-2] / p.shape[-1]))
    update = lr_ratio * lr * u
    if wd != 0:
        decay = wd * p * (u * p > 0) if cautious else wd * p
        update = update + lr * decay
    p.sub_(update)


@pytest.mark.parametrize("shape", [(4, 3), (3, 4), (2, 3, 4)])
def test_normuon_matches_reference_transcription(monkeypatch, shape):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(shape))
    ref_p = p.detach().clone()
    ref_buf = torch.zeros_like(ref_p)
    ref_v = torch.zeros_like(ref_p[..., :1])
    kwargs: dict[str, Any] = {"lr": 0.1, "wd": 0.1, "momentum": 0.5, "nesterov": True}
    optimizer = Muon(
        [{"params": [p], "algorithm": "normuon", "muon_beta2": 0.9}], **kwargs
    )

    for step in range(3):
        grad = torch.randn(shape, generator=torch.Generator().manual_seed(100 + step))
        p.grad = grad.clone()
        optimizer.step()
        _normuon_reference_step(
            ref_p,
            grad.clone(),
            ref_buf,
            ref_v,
            lr=0.1,
            wd=0.1,
            cautious=True,
            momentum=0.5,
            nesterov=True,
            beta2=0.9,
        )

    torch.testing.assert_close(p.detach(), ref_p, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        optimizer.state[p]["variance_neuron"], ref_v, rtol=1e-5, atol=1e-7
    )


def test_normuon_foreach_matches_per_param_on_cpu(monkeypatch):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g.clone() for g in gs]
    )
    torch.manual_seed(1)
    shapes = [(4, 3), (4, 3), (3, 4)]
    ref_params = [nn.Parameter(torch.randn(s)) for s in shapes]
    fe_params = [nn.Parameter(r.detach().clone()) for r in ref_params]
    kwargs: dict[str, Any] = {"lr": 0.2, "wd": 0.1, "momentum": 0.5}
    ref = Muon([{"params": ref_params, "algorithm": "normuon"}], **kwargs)
    fe = Muon([{"params": fe_params, "algorithm": "normuon"}], foreach=True, **kwargs)

    for step in range(3):
        grads = [
            torch.randn(s, generator=torch.Generator().manual_seed(7 * step + i))
            for i, s in enumerate(shapes)
        ]
        for p, g in zip(ref_params, grads, strict=True):
            p.grad = g.clone()
        for p, g in zip(fe_params, grads, strict=True):
            p.grad = g.clone()
        ref.step()
        fe.step()

    for r, f in zip(ref_params, fe_params, strict=True):
        torch.testing.assert_close(f.detach(), r.detach(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            fe.state[f]["variance_neuron"], ref.state[r]["variance_neuron"],
            rtol=1e-5, atol=1e-7,
        )


@requires_cuda
def test_normuon_foreach_matches_per_param_on_cuda_real_kernels():
    torch.manual_seed(0)
    shapes = [(32, 16), (32, 16), (16, 32)]
    gen = torch.Generator(device="cuda").manual_seed(0)
    ref_params = [
        nn.Parameter(torch.randn(s, device="cuda", generator=gen)) for s in shapes
    ]
    fe_params = [nn.Parameter(r.detach().clone()) for r in ref_params]
    kwargs: dict[str, Any] = {
        "lr": 0.2,
        "wd": 0.1,
        "orthogonalization_strategy": "newton_schulz",
    }
    ref = Muon([{"params": ref_params, "algorithm": "normuon"}], foreach=False, **kwargs)
    fe = Muon([{"params": fe_params, "algorithm": "normuon"}], foreach=True, **kwargs)

    grad_gen = torch.Generator(device="cuda").manual_seed(123)
    for _ in range(3):
        grads = [torch.randn(s, device="cuda", generator=grad_gen) for s in shapes]
        for p, g in zip(ref_params, grads, strict=True):
            p.grad = g.clone()
        for p, g in zip(fe_params, grads, strict=True):
            p.grad = g.clone()
        ref.step()
        fe.step()

    for i, (r, f) in enumerate(zip(ref_params, fe_params, strict=True)):
        assert_close_pct(
            f, r, rtol=RTOL, atol=ATOL, max_mismatch_pct=MAX_MISMATCH_PCT,
            msg=f"NorMuon foreach diverged from reference for param {i}",
        )


# --- split_sizes ---------------------------------------------------------------------


def test_split_sizes_validation_errors():
    p2d = nn.Parameter(torch.randn(6, 4))
    p3d = nn.Parameter(torch.randn(2, 3, 4))

    with pytest.raises(ValueError, match="at least 2 block sizes"):
        Muon([{"params": [p2d], "split_sizes": (6,)}])
    with pytest.raises(ValueError, match="positive integers"):
        Muon([{"params": [p2d], "split_sizes": (4, -2)}])
    with pytest.raises(ValueError, match="only supported for 2D"):
        Muon([{"params": [p3d], "split_sizes": (1, 1)}])
    with pytest.raises(ValueError, match="must sum to dim 0"):
        Muon([{"params": [p2d], "split_sizes": (2, 2)}])


def test_split_sizes_normalizes_to_tuple():
    p = nn.Parameter(torch.randn(6, 4))
    optimizer = Muon([{"params": [p], "split_sizes": [2, 4]}])
    assert optimizer.param_groups[0]["split_sizes"] == (2, 4)


def test_split_sizes_orthogonalizes_row_blocks_independently(monkeypatch):
    # Norm-dependent fake: distinguishes per-block from whole-matrix processing.
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g / g.norm() for g in gs]
    )
    p = nn.Parameter(torch.ones(6, 4))
    grad = torch.randn(6, 4, generator=torch.Generator().manual_seed(3))
    p.grad = grad.clone()
    optimizer = Muon(
        [{"params": [p], "split_sizes": (2, 4)}],
        lr=0.1,
        wd=0.0,
        momentum=0.0,
        nesterov=False,
    )

    optimizer.step()

    scales = split_lr_scales((6, 4), (2, 4))
    expected_u = torch.cat(
        [
            scale * block / block.norm()
            for block, scale in zip(grad.split([2, 4], dim=0), scales, strict=True)
        ],
        dim=0,
    )
    lr_ratio = math.sqrt(6 / 4)
    torch.testing.assert_close(
        p.detach(), torch.ones(6, 4) - lr_ratio * 0.1 * expected_u, rtol=1e-5, atol=1e-6
    )


def test_split_sizes_with_weight_decay_matches_separate_params(monkeypatch):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g / g.norm())
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g / g.norm() for g in gs]
    )
    torch.manual_seed(11)
    fused_p = nn.Parameter(torch.randn(12, 4))
    grad = torch.randn(12, 4)
    fused_p.grad = grad.clone()

    sep_ps = [nn.Parameter(b.detach().clone()) for b in fused_p.split([4, 4, 4], dim=0)]
    for sp, sg in zip(sep_ps, grad.split([4, 4, 4], dim=0), strict=True):
        sp.grad = sg.clone()

    Muon(
        [{"params": [fused_p], "split_sizes": (4, 4, 4)}],
        lr=0.1,
        wd=0.2,
        momentum=0.0,
        nesterov=False,
        use_cautious_wd=True,
    ).step()
    Muon(
        sep_ps,
        lr=0.1,
        wd=0.2,
        momentum=0.0,
        nesterov=False,
        use_cautious_wd=True,
    ).step()

    torch.testing.assert_close(
        fused_p.detach(), torch.cat([sp.detach() for sp in sep_ps], dim=0), rtol=1e-5, atol=1e-6
    )


def test_split_lr_scales_match_per_block_ratio_rule():
    scales = split_lr_scales((6, 4), (2, 4))
    full = math.sqrt(max(1.0, 6 / 4))
    assert scales == pytest.approx(
        (math.sqrt(max(1.0, 2 / 4)) / full, math.sqrt(max(1.0, 4 / 4)) / full)
    )


def test_normuon_split_sizes_normalizes_per_block(monkeypatch):
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g.clone() for g in gs]
    )
    torch.manual_seed(5)
    p = nn.Parameter(torch.randn(6, 4))
    ref_p = p.detach().clone()
    grad = torch.randn(6, 4)
    p.grad = grad.clone()
    optimizer = Muon(
        [{"params": [p], "algorithm": "normuon", "split_sizes": (2, 4), "muon_beta2": 0.9}],
        lr=0.1,
        wd=0.0,
        momentum=0.0,
        nesterov=False,
    )

    optimizer.step()

    scales = split_lr_scales((6, 4), (2, 4))
    v_blocks, u_blocks = [], []
    for block, scale in zip(grad.split([2, 4], dim=0), scales, strict=True):
        u = block
        norm_u = u.norm()
        v = (1 - 0.9) * (u * u).mean(dim=-1, keepdim=True)
        u = u / (v.sqrt() + 1e-8)
        u = u * (norm_u / u.norm().clamp(min=1e-8))
        u_blocks.append(scale * u)
        v_blocks.append(v)
    expected_u = torch.cat(u_blocks, dim=0)
    lr_ratio = math.sqrt(6 / 4)

    torch.testing.assert_close(
        p.detach(), ref_p - lr_ratio * 0.1 * expected_u, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        optimizer.state[p]["variance_neuron"], torch.cat(v_blocks, dim=0),
        rtol=1e-5, atol=1e-7,
    )


@pytest.mark.parametrize("algorithm", ["normuon", "muonh", "normuonh", "adamh"])
def test_split_sizes_matches_separate_params_across_algorithms(monkeypatch, algorithm: str):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g / g.norm())
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g / g.norm() for g in gs]
    )
    torch.manual_seed(17)
    fused_p = nn.Parameter(torch.randn(10, 4))
    grad = torch.randn(10, 4)
    fused_p.grad = grad.clone()

    sep_ps = [nn.Parameter(b.detach().clone()) for b in fused_p.split([6, 2, 2], dim=0)]
    for sp, sg in zip(sep_ps, grad.split([6, 2, 2], dim=0), strict=True):
        sp.grad = sg.clone()

    fused_opt = Muon(
        [{"params": [fused_p], "algorithm": algorithm, "split_sizes": (6, 2, 2)}],
        lr=0.1,
        wd=0.1,
        momentum=0.5,
        nesterov=True,
        foreach=False,
    )
    sep_opt = Muon(
        [{"params": sep_ps, "algorithm": algorithm}],
        lr=0.1,
        wd=0.1,
        momentum=0.5,
        nesterov=True,
        foreach=False,
    )

    fused_opt.step()
    sep_opt.step()

    torch.testing.assert_close(
        fused_p.detach(), torch.cat([sp.detach() for sp in sep_ps], dim=0), rtol=1e-5, atol=1e-6
    )
    if "variance_neuron" in fused_opt.state[fused_p]:
        torch.testing.assert_close(
            fused_opt.state[fused_p]["variance_neuron"],
            torch.cat([sep_opt.state[sp]["variance_neuron"] for sp in sep_ps], dim=0),
            rtol=1e-5,
            atol=1e-7,
        )


def test_orthogonalize_batch_split_sizes_batches_across_layers(monkeypatch):
    call_sizes: list[tuple[int, int]] = []

    def recording_foreach_zeropower(gs, **_kwargs):
        call_sizes.append((len(gs), gs[0].size(-2)))
        return [g / g.norm() for g in gs]

    monkeypatch.setattr(algo_split, "foreach_zeropower", recording_foreach_zeropower)
    torch.manual_seed(0)
    gs = [torch.randn(8, 4) for _ in range(3)]

    outs = algo_base.orthogonalize_batch(
        gs, ns_steps=5, strategy="newton_schulz", split_sizes=(4, 2, 2)
    )

    assert sorted(call_sizes) == [(3, 4), (6, 2)]
    assert len(outs) == 3
    for g, out in zip(gs, outs, strict=True):
        expected = algo_base.orthogonalize_single(
            g, ns_steps=5, strategy="newton_schulz", split_sizes=(4, 2, 2)
        )
        torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adamh_foreach_matches_per_param(monkeypatch, dtype: torch.dtype):
    monkeypatch.setattr(
        optim_driver,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )
    torch.manual_seed(0)
    ref_ps = [nn.Parameter(torch.randn(8, 4, dtype=dtype)) for _ in range(2)]
    fe_ps = [nn.Parameter(p.detach().clone()) for p in ref_ps]
    ref_opt = Muon([{"params": ref_ps, "algorithm": "adamh"}], lr=0.1, foreach=False)
    fe_opt = Muon([{"params": fe_ps, "algorithm": "adamh"}], lr=0.1, foreach=True)

    for step in range(2):
        grads = [
            torch.randn(
                8, 4, dtype=dtype, generator=torch.Generator().manual_seed(10 * step + i)
            )
            for i in range(2)
        ]
        for p, g in zip(ref_ps, grads, strict=True):
            p.grad = g.clone()
        for p, g in zip(fe_ps, grads, strict=True):
            p.grad = g.clone()
        ref_opt.step()
        fe_opt.step()

    for r, f in zip(ref_ps, fe_ps, strict=True):
        torch.testing.assert_close(f.detach(), r.detach(), rtol=1e-5, atol=1e-6)


# --- checkpointing -------------------------------------------------------------------


def test_normuon_state_dict_round_trip_preserves_training_continuity(monkeypatch):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    p = nn.Parameter(torch.ones(4, 2))
    uninterrupted_p = nn.Parameter(p.detach().clone())
    loaded_p = nn.Parameter(p.detach().clone())

    def group(param):
        return [{"params": [param], "algorithm": "normuon", "muon_beta2": 0.9}]
    kwargs: dict[str, Any] = {"lr": 0.1, "wd": 0.0, "momentum": 0.5, "nesterov": False}
    uninterrupted = Muon(group(uninterrupted_p), **kwargs)
    to_save = Muon(group(p), **kwargs)
    loaded = Muon(group(loaded_p), **kwargs)

    first_grad = torch.full_like(p, 0.5)
    for param in (uninterrupted_p, p):
        param.grad = first_grad.clone()
    uninterrupted.step()
    to_save.step()
    loaded_p.data.copy_(p.data)
    loaded.load_state_dict(to_save.state_dict())

    assert loaded.param_groups[0]["algorithm"] == "normuon"
    assert loaded.param_groups[0]["muon_beta2"] == 0.9

    second_grad = torch.full_like(p, 0.25)
    for param in (uninterrupted_p, loaded_p):
        param.grad = second_grad.clone()
    uninterrupted.step()
    loaded.step()

    torch.testing.assert_close(loaded_p, uninterrupted_p)
    for key in ["step", "momentum_buffer", "variance_neuron", "lr_ratio"]:
        torch.testing.assert_close(
            loaded.state[loaded_p][key], uninterrupted.state[uninterrupted_p][key]
        )


def test_legacy_checkpoint_without_algorithm_key_loads_as_muon(monkeypatch):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    p = nn.Parameter(torch.ones(4, 2))
    p.grad = torch.full_like(p, 0.5)
    optimizer = Muon([p], lr=0.1, wd=0.0)
    optimizer.step()
    state_dict = optimizer.state_dict()
    for saved_group in state_dict["param_groups"]:
        saved_group.pop("algorithm", None)
        saved_group.pop("split_sizes", None)

    fresh_p = nn.Parameter(torch.ones(4, 2))
    fresh = Muon([fresh_p], lr=0.1, wd=0.0)
    fresh.load_state_dict(state_dict)

    assert fresh.param_groups[0]["algorithm"] == "muon"
    assert fresh.param_groups[0]["split_sizes"] is None
    fresh_p.grad = torch.full_like(fresh_p, 0.5)
    fresh.step()


# --- DTensor -------------------------------------------------------------------------
#
# Mirrors _muon_foreach_dtensor_worker in test_optim_foreach.py: an nccl world,
# NorMuon groups on Shard(0) DTensors, compared against a single-process run on
# the equivalent full tensors. NOTE: full_tensor() is a collective — every rank
# must call it.

DIST_SHAPES = [(8, 16), (8, 16), (16, 8)]


def _normuon_foreach_dtensor_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(0)
    fulls = [torch.randn(n * world_size, m, device="cuda") for n, m in DIST_SHAPES]
    grads = [torch.randn_like(f) for f in fulls]

    dparams = [nn.Parameter(distribute_tensor(f.clone(), mesh, [Shard(0)])) for f in fulls]
    for p, g in zip(dparams, grads, strict=True):
        p.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
    dopt = Muon([{"params": dparams, "algorithm": "normuon"}], foreach=True, lr=0.1, wd=0.0)
    dopt.step()

    rparams = [nn.Parameter(f.clone()) for f in fulls]
    for p, g in zip(rparams, grads, strict=True):
        p.grad = g.clone()
    Muon(
        [{"params": rparams, "algorithm": "normuon"}], foreach=True, lr=0.1, wd=0.0
    ).step()

    for dp, rp in zip(dparams, rparams, strict=True):
        dparam = dp.data
        variance = dopt.state[dp]["variance_neuron"]
        assert isinstance(dparam, DTensor)
        assert isinstance(variance, DTensor)
        assert variance.placements == dparam.placements
        assert variance.shape == (dparam.shape[0], 1)
        assert_close_pct(
            dparam.full_tensor(),
            rp,
            rtol=RTOL,
            atol=ATOL,
            max_mismatch_pct=MAX_MISMATCH_PCT,
        )


@requires_2_gpus
def test_normuon_foreach_dtensor_matches_single_process() -> None:
    run_distributed(
        _normuon_foreach_dtensor_worker, world_size=2, backend="nccl", device_type="cuda"
    )


# --- Hyperball (MuonH / AdamH) numerics -------------------------------------------------------


def _muonh_reference_step(p, g, buf, *, lr, momentum, nesterov):
    """Transcribe MuonH (arxiv.org/abs/2606.16899, Algorithm 1) with identity zeropower."""
    buf.lerp_(g, 1 - momentum)
    u = torch.lerp(g, buf, momentum) if nesterov else buf.clone()
    radius = p.norm(dim=(-2, -1), keepdim=True)
    w = p - lr * radius * u / u.norm(dim=(-2, -1), keepdim=True)
    p.copy_(radius * w / w.norm(dim=(-2, -1), keepdim=True))


@pytest.mark.parametrize("foreach", [False, True])
@pytest.mark.parametrize("shape", [(4, 3), (2, 3, 4)])
def test_muonh_matches_reference_and_keeps_norm(monkeypatch, shape, foreach):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g.clone() for g in gs]
    )
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(shape))
    ref_p = p.detach().clone()
    ref_buf = torch.zeros_like(ref_p)
    init_norm = ref_p.norm(dim=(-2, -1))
    optimizer = Muon(
        [{"params": [p], "algorithm": "muonh"}],
        lr=0.1, wd=0.1, momentum=0.5, nesterov=True, foreach=foreach,
    )

    for step in range(3):
        grad = torch.randn(shape, generator=torch.Generator().manual_seed(100 + step))
        p.grad = grad.clone()
        optimizer.step()
        _muonh_reference_step(ref_p, grad.clone(), ref_buf, lr=0.1, momentum=0.5,
                                  nesterov=True)

    torch.testing.assert_close(p.detach(), ref_p, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(p.detach().norm(dim=(-2, -1)), init_norm)


def test_muonh_foreach_bf16_matches_per_param_fp32_step(monkeypatch):
    monkeypatch.setattr(
        optim_driver,
        "move_tensors_to_device",
        lambda tensors, _src, _dst: tensors,
    )
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g.bfloat16())
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g.bfloat16() for g in gs]
    )
    torch.manual_seed(0)
    ref_p = nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
    fe_p = nn.Parameter(ref_p.detach().clone())
    grad = torch.randn(16, 8, dtype=torch.bfloat16)
    ref_p.grad = grad.clone()
    fe_p.grad = grad.clone()

    Muon([{"params": [ref_p], "algorithm": "muonh"}], lr=1e-2, foreach=False).step()
    Muon([{"params": [fe_p], "algorithm": "muonh"}], lr=1e-2, foreach=True).step()

    torch.testing.assert_close(fe_p.detach(), ref_p.detach(), rtol=0, atol=0)


@pytest.mark.parametrize("algorithm", ["muonh", "normuonh", "adamh"])
def test_hyperball_zero_grad_preserves_param_and_norm(monkeypatch, algorithm: str):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(4, 3))
    before = p.detach().clone()
    p.grad = torch.zeros_like(p)

    Muon([{"params": [p], "algorithm": algorithm}], lr=0.5, foreach=False).step()

    torch.testing.assert_close(p.detach(), before, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shape", [(4, 3), (2, 3, 4)])
def test_adamh_matches_bias_corrected_reference_and_keeps_norm(shape):
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(shape))
    ref_p = p.detach().clone()
    m, v = torch.zeros_like(ref_p), torch.zeros_like(ref_p)
    init_norm = ref_p.norm(dim=(-2, -1))
    beta1, beta2, lr = 0.9, 0.99, 0.1
    optimizer = Muon(
        [{"params": [p], "algorithm": "adamh", "beta2": beta2}],
        lr=lr, wd=0.1, momentum=beta1, foreach=False,
    )

    for step in range(1, 4):
        grad = torch.randn(shape, generator=torch.Generator().manual_seed(100 + step))
        p.grad = grad.clone()
        optimizer.step()
        # Textbook bias-corrected Adam direction; the optimizer skips the correction.
        m.lerp_(grad, 1 - beta1)
        v.lerp_(grad * grad, 1 - beta2)
        u = (m / (1 - beta1**step)) / ((v / (1 - beta2**step)).sqrt() + 1e-8)
        radius = ref_p.norm(dim=(-2, -1), keepdim=True)
        w = ref_p - lr * radius * u / u.norm(dim=(-2, -1), keepdim=True)
        ref_p.copy_(radius * w / w.norm(dim=(-2, -1), keepdim=True))

    torch.testing.assert_close(p.detach(), ref_p, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(p.detach().norm(dim=(-2, -1)), init_norm)
    assert set(optimizer.state[p]) == {"step", "lr_ratio", "exp_avg", "exp_avg_sq"}


@pytest.mark.parametrize("shape", [(4, 3), (2, 3, 4)])
def test_normuonh_matches_reference_and_keeps_norm(monkeypatch, shape):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(shape))
    ref_p = p.detach().clone()
    buf, v = torch.zeros_like(ref_p), torch.zeros_like(ref_p[..., :1])
    init_norm = ref_p.norm(dim=(-2, -1))
    lr, momentum, beta2 = 0.1, 0.5, 0.9
    optimizer = Muon(
        [{"params": [p], "algorithm": "normuonh", "muon_beta2": beta2}],
        lr=lr, wd=0.1, momentum=momentum, nesterov=False, foreach=False,
    )

    for step in range(3):
        grad = torch.randn(shape, generator=torch.Generator().manual_seed(100 + step))
        p.grad = grad.clone()
        optimizer.step()
        # NorMuon direction (identity zeropower), then the Hyperball step.
        buf.lerp_(grad, 1 - momentum)
        v.lerp_((buf * buf).mean(dim=-1, keepdim=True), 1 - beta2)
        u = buf / (v.sqrt() + 1e-8)
        radius = ref_p.norm(dim=(-2, -1), keepdim=True)
        w = ref_p - lr * radius * u / u.norm(dim=(-2, -1), keepdim=True)
        ref_p.copy_(radius * w / w.norm(dim=(-2, -1), keepdim=True))

    torch.testing.assert_close(p.detach(), ref_p, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(p.detach().norm(dim=(-2, -1)), init_norm)
    torch.testing.assert_close(optimizer.state[p]["variance_neuron"], v, rtol=1e-5, atol=1e-7)


# --- Dimuon numerics -----------------------------------------------------------------


def _dimuon_reference_step(p, g, buf, *, lr, beta1, damping, wd=0.0):
    """Transcription of catid/dimuon's ``Dimuon.step`` with identity Polar Express.

    Conditioners come from the momentum before the EMA update; ``p`` is a single
    matrix or a batch of matrices (the reference's expert axis). ``wd`` is
    muonium's (non-cautious) addition and is 0 in the reference.
    """

    def conditioner(energy):
        peak = energy.amax(dim=-1, keepdim=True)
        cond = (energy / peak.clamp_min(torch.finfo(energy.dtype).tiny) + damping) ** -0.25
        return torch.where(peak > 0, cond, torch.ones_like(cond))

    left = conditioner((buf * buf).sum(dim=-1))
    right = conditioner((buf * buf).sum(dim=-2))
    buf.mul_(beta1).add_((1 - beta1) * g)
    inner = left[..., :, None] * buf * right[..., None, :]
    d = left[..., :, None] * inner * right[..., None, :]
    rank = min(d.shape[-2], d.shape[-1])
    target = lr * math.sqrt(rank) * (rank / 32) ** 0.175
    p.sub_(target * d / d.norm(dim=(-2, -1), keepdim=True) + lr * wd * p)


def _stub_zeropower(monkeypatch):
    monkeypatch.setattr(algo_split, "zeropower", lambda g, **_: g)
    monkeypatch.setattr(
        algo_split, "foreach_zeropower", lambda gs, **_: [g.clone() for g in gs]
    )


@pytest.mark.parametrize("foreach", [False, pytest.param(True, marks=requires_cuda)])
@pytest.mark.parametrize("shape", [(4, 3), (3, 4), (2, 3, 4)])
def test_dimuon_matches_reference_transcription(monkeypatch, shape, foreach):
    _stub_zeropower(monkeypatch)
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(shape))
    ref_p = p.detach().clone()
    ref_buf = torch.zeros_like(ref_p)
    lr, beta1, damping, wd = 0.1, 0.9, 1e-2, 0.05
    optimizer = Muon(
        [{"params": [p], "algorithm": "dimuon", "dimuon_damping": damping}],
        lr=lr, wd=wd, use_cautious_wd=False, momentum=beta1, foreach=foreach,
    )

    for step in range(4):
        grad = torch.randn(shape, generator=torch.Generator().manual_seed(100 + step))
        p.grad = grad.clone()
        optimizer.step()
        _dimuon_reference_step(ref_p, grad, ref_buf, lr=lr, beta1=beta1, damping=damping,
                               wd=wd)

    torch.testing.assert_close(p.detach(), ref_p, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(optimizer.state[p]["momentum_buffer"], ref_buf)
    assert set(optimizer.state[p]) == {"step", "lr_ratio", "momentum_buffer"}


@requires_cuda
@pytest.mark.parametrize("foreach", [False, True])
def test_dimuon_step_norm_follows_rank_rule(foreach):
    # Real orthogonalization: the update norm is lr * sqrt(r) * (r / 32)^0.175 per
    # matrix regardless of the gradient scale, and zero gradients leave params alone.
    torch.manual_seed(0)
    shapes = [(8, 32), (48, 16), (2, 8, 12)]
    params = [nn.Parameter(torch.randn(s, device="cuda")) for s in shapes]
    idle = nn.Parameter(torch.randn(8, 32, device="cuda"))
    lr = 0.01
    optimizer = Muon(
        [{"params": [*params, idle], "algorithm": "dimuon"}], lr=lr, wd=0.0, foreach=foreach
    )
    for step in range(2):
        before = [p.detach().clone() for p in (*params, idle)]
        for i, p in enumerate(params):
            gen = torch.Generator().manual_seed(step + 10 * i)
            p.grad = 1e3 * torch.randn(p.shape, generator=gen).cuda()
        idle.grad = torch.zeros_like(idle)
        optimizer.step()
        for p, old in zip(params, before[:-1], strict=True):
            rank = min(p.shape[-2:])
            expected = lr * math.sqrt(rank) * (rank / 32) ** 0.175
            torch.testing.assert_close(
                (p.detach() - old).norm(dim=(-2, -1)),
                torch.full(p.shape[:-2], expected, device="cuda"),
                rtol=1e-4, atol=0.0,
            )
        torch.testing.assert_close(idle.detach(), before[-1])


def test_dimuon_split_sizes_match_separate_params(monkeypatch):
    _stub_zeropower(monkeypatch)
    torch.manual_seed(0)
    fused = nn.Parameter(torch.randn(7, 4))
    parts = [nn.Parameter(t.clone()) for t in fused.detach().split([4, 3])]
    kwargs: dict[str, Any] = {"lr": 0.1, "wd": 0.0, "momentum": 0.9}
    fused_opt = Muon(
        [{"params": [fused], "algorithm": "dimuon", "split_sizes": (4, 3)}], **kwargs
    )
    parts_opt = Muon([{"params": parts, "algorithm": "dimuon"}], **kwargs)

    for step in range(3):
        grad = torch.randn(7, 4, generator=torch.Generator().manual_seed(step))
        fused.grad = grad.clone()
        for p, g in zip(parts, grad.split([4, 3]), strict=True):
            p.grad = g.clone()
        fused_opt.step()
        parts_opt.step()

    torch.testing.assert_close(fused.detach(), torch.cat([p.detach() for p in parts]))


def _dimuon_dtensor_worker(rank: int, world_size: int) -> None:
    # Gloo/CPU with identity zeropower: exercises the conditioner reductions and
    # normalization on sharded DTensors. CPU groups resolve to the per-tensor path;
    # foreach (and with it the 3D FSDP fast path) needs CUDA.
    cast(Any, algo_split).zeropower = lambda g, **_: g
    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(0)
    cases = [((8, 6), Shard(0)), ((8, 6), Shard(1)), ((4, 6, 5), Shard(0))]
    for shape, placement in cases:
        full = torch.randn(shape)
        dp = nn.Parameter(distribute_tensor(full.clone(), mesh, [placement]))
        rp = nn.Parameter(full.clone())
        dopt = Muon([{"params": [dp], "algorithm": "dimuon"}], lr=0.1)
        ropt = Muon([{"params": [rp], "algorithm": "dimuon"}], lr=0.1)
        for step in range(2):
            grad = torch.randn(shape, generator=torch.Generator().manual_seed(step))
            dp.grad = distribute_tensor(grad.clone(), mesh, [placement])
            rp.grad = grad.clone()
            dopt.step()
            ropt.step()
        assert isinstance(dp.data, DTensor)
        assert dp.data.placements == (placement,)
        torch.testing.assert_close(dp.data.full_tensor(), rp.detach(), rtol=1e-5, atol=1e-6)


def test_dimuon_dtensor_matches_single_process() -> None:
    run_distributed(_dimuon_dtensor_worker, world_size=2, backend="gloo", device_type="cpu")


# --- Corrected weight decay (MuonC / AdamC) ------------------------------------------


LR_SCHEDULE = [0.1, 0.05, 0.02, 0.01]


@pytest.mark.parametrize("foreach", [False, pytest.param(True, marks=requires_cuda)])
@pytest.mark.parametrize("cautious", [False, True])
def test_muonc_matches_muon_with_lr_scaled_wd(monkeypatch, foreach, cautious):
    # MuonC under a decaying schedule == Muon with wd rescaled by lr / max_lr each step.
    _stub_zeropower(monkeypatch)
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(6, 4))
    ref = nn.Parameter(p.detach().clone())
    wd = 0.5
    kwargs: dict[str, Any] = {"wd": wd, "use_cautious_wd": cautious, "foreach": foreach}
    opt = Muon([{"params": [p], "algorithm": "muonc"}], lr=LR_SCHEDULE[0], **kwargs)
    ref_opt = Muon([{"params": [ref]}], lr=LR_SCHEDULE[0], **kwargs)
    assert opt.param_groups[0]["max_lr"] == pytest.approx(LR_SCHEDULE[0])

    for step, lr in enumerate(LR_SCHEDULE):
        opt.param_groups[0]["lr"].fill_(lr)
        ref_opt.param_groups[0]["lr"].fill_(lr)
        ref_opt.param_groups[0]["wd"] = wd * lr / LR_SCHEDULE[0]
        grad = torch.randn(6, 4, generator=torch.Generator().manual_seed(step))
        p.grad, ref.grad = grad.clone(), grad.clone()
        opt.step()
        ref_opt.step()

    torch.testing.assert_close(p.detach(), ref.detach(), rtol=1e-5, atol=1e-6)


def test_muonc_max_lr_option_and_validation(monkeypatch):
    _stub_zeropower(monkeypatch)
    p = nn.Parameter(torch.randn(4, 3))
    opt = Muon([{"params": [p], "algorithm": "muonc", "lr": 0.01, "max_lr": 0.04}], wd=0.1)
    assert opt.param_groups[0]["max_lr"] == pytest.approx(0.04)
    with pytest.raises(ValueError, match="max_lr > 0"):
        Muon([{"params": [p], "algorithm": "muonc", "max_lr": 0.0}])

    # max_lr survives a checkpoint round trip into a fresh optimizer.
    p.grad = torch.randn_like(p)
    opt.step()
    fresh = Muon([{"params": [p], "algorithm": "muonc", "lr": 0.01}], wd=0.1)
    fresh.load_state_dict(opt.state_dict())
    assert fresh.param_groups[0]["max_lr"] == pytest.approx(0.04)


def test_adamc_matches_adamw_with_lr_scaled_wd():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(5, 3))
    ref = nn.Parameter(p.detach().clone())
    wd, max_lr = 0.5, 0.2
    opt = Muon(
        [{"params": [p], "algorithm": "adamc", "max_lr": max_lr, "fused": False}],
        lr=LR_SCHEDULE[0], wd=wd,
    )
    ref_opt = torch.optim.AdamW([ref], lr=LR_SCHEDULE[0], betas=(0.9, 0.95), eps=1e-8)
    assert opt.param_groups[0]["decoupled_weight_decay"]

    for step, lr in enumerate(LR_SCHEDULE):
        opt.param_groups[0]["lr"] = lr
        ref_opt.param_groups[0]["lr"] = lr
        ref_opt.param_groups[0]["weight_decay"] = wd * lr / max_lr
        grad = torch.randn(5, 3, generator=torch.Generator().manual_seed(step))
        p.grad, ref.grad = grad.clone(), grad.clone()
        opt.step()
        ref_opt.step()

    torch.testing.assert_close(p.detach(), ref.detach())


def test_adamc_defaults_and_validation():
    p = nn.Parameter(torch.randn(5))
    opt = Muon([{"params": [p], "algorithm": "adamc"}], lr=0.03, is_adamw=False)
    group = opt.param_groups[0]
    assert group["max_lr"] == 0.03
    assert group["decoupled_weight_decay"]
    with pytest.raises(ValueError, match="decoupled_weight_decay=True"):
        Muon([{"params": [p], "algorithm": "adamc", "decoupled_weight_decay": False}])
    with pytest.raises(ValueError, match="max_lr > 0"):
        Muon([{"params": [p], "algorithm": "adamc", "max_lr": -1.0}])


# --- adjust_lr_fn + split_sizes ------------------------------------------------------


@pytest.mark.parametrize("algorithm", ["muon", "normuon"])
@pytest.mark.parametrize(
    "adjust_lr_fn", ["original", "spectral_unclamped", "match_rms_adamw"]
)
@pytest.mark.parametrize("foreach", [False, pytest.param(True, marks=requires_cuda)])
def test_split_sizes_matches_separate_params_for_all_adjust_lr_fns(
    monkeypatch, algorithm, adjust_lr_fn, foreach
):
    _stub_zeropower(monkeypatch)
    torch.manual_seed(0)
    split_sizes = (4, 2, 2)
    cols = 12
    blocks = [torch.randn(rows, cols) for rows in split_sizes]
    grads = [torch.randn(rows, cols) for rows in split_sizes]

    fused_p = nn.Parameter(torch.cat(blocks, dim=0).clone())
    sep_ps = [nn.Parameter(b.clone()) for b in blocks]
    fused_p.grad = torch.cat(grads, dim=0).clone()
    for p, g in zip(sep_ps, grads, strict=True):
        p.grad = g.clone()

    common: dict[str, Any] = {
        "lr": 0.05,
        "wd": 0.1,
        "momentum": 0.9,
        "nesterov": True,
        "adjust_lr_fn": adjust_lr_fn,
        "foreach": foreach,
    }
    fused_opt = Muon(
        [{"params": [fused_p], "algorithm": algorithm, "split_sizes": split_sizes}],
        **common,
    )
    sep_opt = Muon(
        [{"params": sep_ps, "algorithm": algorithm}],
        **common,
    )

    fused_opt.step()
    sep_opt.step()

    torch.testing.assert_close(
        fused_p.detach(),
        torch.cat([p.detach() for p in sep_ps], dim=0),
        rtol=1e-5,
        atol=1e-6,
    )


def test_split_lr_scales_respects_adjust_lr_fn():
    shape = (10, 12)
    splits = (6, 2, 2)

    # spectral_unclamped: sqrt(block_rows / cols) / sqrt(rows / cols) = sqrt(block_rows / rows)
    spec = split_lr_scales(shape, splits, "spectral_unclamped")
    assert spec == pytest.approx(tuple(math.sqrt(r / 10) for r in splits))

    # match_rms_adamw: all blocks and full have max(r, 12) = 12, so ratios are all 1.0
    rms_wide = split_lr_scales((10, 12), (6, 2, 2), "match_rms_adamw")
    assert rms_wide == pytest.approx((1.0, 1.0, 1.0))

    # match_rms_adamw when full is tall (20, 8) and blocks are (12, 4, 4):
    # full = 0.2*sqrt(20), blocks = 0.2*sqrt(12), 0.2*sqrt(8), 0.2*sqrt(8)
    rms_tall = split_lr_scales((20, 8), (12, 4, 4), "match_rms_adamw")
    assert rms_tall == pytest.approx(
        (math.sqrt(12 / 20), math.sqrt(8 / 20), math.sqrt(8 / 20))
    )


# --- Low-precision state dtypes & fp32 accumulation -----------------------------------


@pytest.mark.parametrize(
    "algorithm", ["muon", "muonc", "normuon", "muonh", "normuonh", "adamh", "dimuon"]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("foreach", [False, pytest.param(True, marks=requires_cuda)])
def test_low_precision_state_dtypes_and_foreach_parity(
    monkeypatch, algorithm, dtype, foreach
):
    """Momentum/first-moment buffers match grad.dtype; second-moment buffers stay fp32,
    and foreach_update matches per-tensor update() with fp32 accumulation."""
    _stub_zeropower(monkeypatch)
    device = "cuda" if foreach else "cpu"
    torch.manual_seed(0)
    init = torch.randn(8, 6, device=device, dtype=dtype)
    p = nn.Parameter(init.clone())
    ref = nn.Parameter(init.clone())

    opt = Muon(
        [{"params": [p], "algorithm": algorithm}],
        lr=0.05,
        wd=0.1,
        momentum=0.95,
        nesterov=True,
        foreach=foreach,
    )
    ref_opt = Muon(
        [{"params": [ref], "algorithm": algorithm}],
        lr=0.05,
        wd=0.1,
        momentum=0.95,
        nesterov=True,
        foreach=False,
    )

    for _ in range(3):
        g = torch.randn(8, 6, device=device, dtype=dtype) * 0.1
        p.grad = g.clone()
        ref.grad = g.clone()
        opt.step()
        ref_opt.step()

    state = opt.state[p]
    if "momentum_buffer" in state:
        assert state["momentum_buffer"].dtype is dtype
    if "exp_avg" in state:
        assert state["exp_avg"].dtype is dtype
    if "variance_neuron" in state:
        assert state["variance_neuron"].dtype is torch.float32
    if "exp_avg_sq" in state:
        assert state["exp_avg_sq"].dtype is torch.float32

    assert torch.isfinite(p).all()
    torch.testing.assert_close(p.detach().float(), ref.detach().float(), rtol=1e-3, atol=1e-3)


def _split_shard_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    # The uneven row shards have 4, 4, and 2 rows. In the crossing case rank 0
    # owns whole blocks but must participate in the gather for its peers.
    for sizes, dim, local in [
        ((4, 2, 2, 2), 0, True),
        ((4, 3, 3), 0, False),
        ((4, 2, 2, 2), 1, False),
        ((1, 1), 0, True),  # last rank owns no rows
    ]:
        torch.manual_seed(701)
        full = torch.randn(6, sum(sizes)).T
        g = distribute_tensor(full, mesh, [Shard(dim)])
        with torch.compiler.set_stance("force_eager"):
            expected = algo_base.orthogonalize_single(
                full,
                ns_steps=2,
                strategy="polar_express",
                split_sizes=sizes,
                adjust_lr_fn="spectral_unclamped",
            )
        # split_sizes is a dynamic argument in the compiled public optimiser.
        compiled = torch.compile(
            algo_base.orthogonalize_single, fullgraph=True, dynamic=True, backend="eager"
        )
        kwargs: dict[str, Any] = {
            "ns_steps": 2,
            "strategy": "polar_express",
            "split_sizes": sizes,
            "adjust_lr_fn": "spectral_unclamped",
        }
        compiled(g, **kwargs)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile:
            actual = compiled(g, **kwargs)
        gathered = any("all_gather" in e.key for e in profile.key_averages())
        assert gathered == (not local)
        assert isinstance(actual, DTensor) and actual.placements == g.placements
        assert actual.shape == full.shape
        torch.testing.assert_close(actual.full_tensor(), expected, rtol=0, atol=0)


def test_split_dtensor_only_gathers_when_a_block_crosses_shards() -> None:
    run_distributed(_split_shard_worker, world_size=3)


def _compiled_split_step_worker(rank: int, world_size: int) -> None:
    from unittest.mock import patch

    mesh = init_device_mesh("cuda", (world_size,))
    torch.manual_seed(1200 + rank)
    local = torch.randn(64, 64, device="cuda")
    params = [
        nn.Parameter(DTensor.from_local(local.clone(), mesh, [Shard(0)])) for _ in range(2)
    ]
    optimizers = [
        Muon(
            [{"params": [p], "split_sizes": (64, 32, 32)}],
            lr=0.01,
            wd=0.0,
            foreach=True,
            orthogonalization_strategy="newton_schulz",
        )
        for p in params
    ]
    baseline, candidate = optimizers
    for _ in range(3):
        grad = DTensor.from_local(torch.randn_like(local), mesh, [Shard(0)])
        for p in params:
            p.grad = grad.clone()
        with patch.object(algo_split, "_local_split_range", lambda g, sizes: None):
            baseline.step()
        candidate.step()
        a, b = (cast(DTensor, p.detach()).to_local() for p in params)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(
            baseline.state[params[0]]["momentum_buffer"].to_local(),
            candidate.state[params[1]]["momentum_buffer"].to_local(),
            atol=0,
            rtol=0,
        )


@requires_2_gpus
def test_compiled_aligned_split_preserves_bf16_rounding() -> None:
    run_distributed(
        _compiled_split_step_worker, world_size=2, backend="nccl", device_type="cuda"
    )


def _split_batch_and_variants_worker(rank: int, world_size: int) -> None:
    from unittest.mock import patch

    mesh = init_device_mesh("cpu", (world_size,))
    torch.manual_seed(901)

    # 1) Cross-layer batching on DTensor local split path: 3 layers with split (4, 2, 2).
    fulls = [torch.randn(8, 6) for _ in range(3)]
    d_gs: list[torch.Tensor] = [distribute_tensor(t, mesh, [Shard(0)]) for t in fulls]

    calls: list[int] = []
    real_foreach_zp = algo_split.foreach_zeropower

    def spy_foreach_zp(gs, **kwargs):
        calls.append(len(gs))
        return real_foreach_zp(gs, **kwargs)

    with patch.object(algo_split, "foreach_zeropower", side_effect=spy_foreach_zp):
        batched = algo_base.orthogonalize_batch(
            d_gs,
            ns_steps=2,
            strategy="polar_express",
            split_sizes=(4, 2, 2),
        )
    # Rank 0 owns [4]; rank 1 owns [2, 2] -> 1 call per local height across all 3 layers.
    assert calls == [3] if rank == 0 else calls == [6]

    singles = [
        algo_base.orthogonalize_single(
            g, ns_steps=2, strategy="polar_express", split_sizes=(4, 2, 2)
        )
        for g in d_gs
    ]
    for b, s in zip(batched, singles, strict=True):
        torch.testing.assert_close(
            cast(DTensor, b).full_tensor(), cast(DTensor, s).full_tensor(), rtol=0, atol=0
        )

    # 2) Defensive shape/local guards in _local_split_range.
    dt_3d = distribute_tensor(torch.randn(2, 8, 6), mesh, [Shard(0)])
    assert algo_base._local_split_range(dt_3d, (4, 2, 2)) is None
    assert algo_base._local_split_range(cast(DTensor, d_gs[0]), (4, 2)) is None
    bad_local = DTensor.from_local(
        torch.randn(3, 6), mesh, [Shard(0)], shape=torch.Size((8, 6)), stride=(6, 1)
    )
    assert algo_base._local_split_range(bad_local, (4, 2, 2)) is None

    # 3) Downstream variants stay local (no all_gather) and match non-DTensor reference.
    for alg in ("normuon", "muonh", "normuonh", "dimuon", "adamh"):
        torch.manual_seed(902)
        w = torch.randn(8, 6)
        g = torch.randn(8, 6)

        p_ref = nn.Parameter(w.clone())
        p_ref.grad = g.clone()
        opt_ref = Muon([{"params": [p_ref], "algorithm": alg, "split_sizes": (4, 2, 2)}])

        p_dt = nn.Parameter(distribute_tensor(w.clone(), mesh, [Shard(0)]))
        p_dt.grad = distribute_tensor(g.clone(), mesh, [Shard(0)])
        opt_dt = Muon([{"params": [p_dt], "algorithm": alg, "split_sizes": (4, 2, 2)}])

        opt_ref.step()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile:
            opt_dt.step()

        assert not any("all_gather" in e.key for e in profile.key_averages()), alg
        torch.testing.assert_close(
            cast(DTensor, p_dt.detach()).full_tensor(), p_ref.detach(), rtol=1e-3, atol=1e-3
        )


def test_split_dtensor_batching_guards_and_downstream_variants() -> None:
    run_distributed(_split_batch_and_variants_worker, world_size=2)
