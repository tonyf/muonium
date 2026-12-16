"""Independent checks of the selection recurrence, optimizer wiring and CUDA paths."""

import copy
import math
from typing import Any, ClassVar

import pytest
import torch
from torch import nn

from muonium import Muon, get_algorithm
from muonium.kernels.selection import selection_energies
from muonium.optim.algorithms import base, split
from muonium.optim.algorithms.selection import selected_shape

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _optimizer(params, **options):
    options.setdefault("select_fraction", 0.25)
    return Muon([dict(params=params, **options)], compile=False)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("select_fraction", 0),
        ("select_fraction", -1.0),
        ("select_fraction", 1.01),
        ("select_fraction", float("nan")),
        ("select_fraction", True),
        ("select_align", 0),
        ("select_align", False),
        ("select_align", 1.5),
        ("select_method", "sorted"),
        ("select_dim", "columns"),
        ("select_scope", "tp"),
        ("select_wd_scope", "none"),
    ],
)
def test_validate_options(key, value):
    with pytest.raises(ValueError, match=key):
        _optimizer([nn.Parameter(torch.randn(4, 6))], **{key: value})


VARIANTS = ("muon", "muonc", "normuon", "muonh", "normuonh", "dimuon")


@pytest.mark.parametrize("algorithm", ["adam", "adamw", "adamc", "adamh"])
def test_reject_non_orthogonalizing_groups(algorithm):
    p = nn.Parameter(torch.randn(4, 8))
    with pytest.raises(ValueError, match=f"select_fraction.*{algorithm}"):
        Muon([{"params": [p], "algorithm": algorithm}], select_fraction=0.25)
    with pytest.raises(ValueError, match=f"select_fraction.*{algorithm}"):
        _optimizer([p], algorithm=algorithm)


def test_constructor_defaults_overrides_and_reserved_options():
    p, q, w, a = [nn.Parameter(torch.randn(16, 24)) for _ in range(4)]
    with pytest.raises(ValueError, match=r"select_fraction.*split_sizes"):
        _optimizer([p], split_sizes=[8, 8])
    with pytest.raises(ValueError, match=r"reserved.*select_fraction"):

        class Custom(base.MuonAlgorithm):
            name = "test_reserved_fraction"
            options: ClassVar[dict[str, Any]] = {"select_fraction": 0.25}

        base.register_muon_algorithm(Custom)

    opt = Muon(
        [
            {"params": [p], "fused_gemm": True},
            {
                "params": [q],
                "algorithm": "normuon",
                "select_dim": "row",
                "select_fraction": 0.5,
            },
            {"params": [w], "select_fraction": None, "fused_gemm": True},
            {"params": [a], "algorithm": "adamw", "select_fraction": None},
        ],
        select_fraction=0.25,
        select_dim="col",
        select_method="cyclic",
        select_align=1,
        select_scope="global",
        select_wd_scope="selected",
        compile=False,
    )
    first, second, full, _ = opt.param_groups
    assert not first["fused_gemm"] and full["fused_gemm"]
    assert first["select_method"] == second["select_method"] == "cyclic"
    assert first["select_wd_scope"] == "selected" and first["select_scope"] == "global"
    assert selected_shape(p, **first) == (16, 6)
    assert selected_shape(q, **second) == (8, 24)
    assert full["select_fraction"] is None


@pytest.mark.parametrize("algorithm", VARIANTS)
def test_disabled_selection_preserves_original_path(monkeypatch, algorithm):
    from muonium.optim.algorithms import selection

    def unexpected(*args, **kwargs):
        pytest.fail("disabled groups must bypass selection")

    monkeypatch.setattr(selection, "prepare_ortho", unexpected)
    monkeypatch.setattr(selection, "selected_shape", unexpected)
    p = nn.Parameter(torch.randn(2, 16, 24))
    q = nn.Parameter(p.detach().clone())
    a = Muon([{"params": [p], "algorithm": algorithm}], compile=False)
    b = Muon(
        [{"params": [q], "algorithm": algorithm, "select_fraction": None}],
        select_fraction=0.25,
        select_method="random",
        compile=False,
    )
    assert a.param_groups[0]["select_fraction"] is None
    for _ in range(2):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        a.step()
        b.step()
        assert torch.equal(p, q)
        assert "selection_seed" not in a.state[p]
        torch.testing.assert_close(a.state[p], b.state[q], atol=0, rtol=0)


@pytest.mark.parametrize("algorithm", VARIANTS)
@pytest.mark.parametrize("axis", [-2, -1])
def test_variant_math_on_selected_experts(monkeypatch, algorithm, axis):
    # An identity polar map isolates the two sides of the update. This
    # reference uses slices and direct norms, independent of fused kernels.
    monkeypatch.setattr(split, "zeropower", lambda x, **kwargs: x)
    torch.manual_seed(101)
    p = nn.Parameter(torch.randn(2, 12, 8))
    lr, wd, momentum, beta2 = 0.125, 0.375, 0.75, 0.8
    params = {
        "params": [p],
        "algorithm": algorithm,
        "muon_beta2": beta2,
        "max_lr": 2 * lr,
        "dimuon_damping": 0.02,
    }
    opt = Muon(
        [params],
        lr=lr,
        wd=wd,
        momentum=momentum,
        use_cautious_wd=False,
        select_fraction=0.25,
        select_method="cyclic",
        select_align=1,
        select_dim="row" if axis == -2 else "col",
        compile=False,
    )
    expected = p.detach().clone()
    buf = torch.zeros_like(p)
    r = p.size(axis) // 4
    other = -1 if axis == -2 else -2
    variance = torch.zeros_like(p.narrow(other, 0, 1))

    def condition(m, dim):
        energy = m.square().sum(dim, keepdim=True)
        peak = energy.amax((-2, -1), keepdim=True)
        return torch.where(peak > 0, (energy / peak + 0.02) ** -0.25, 1.0)

    def norm(m):
        return torch.linalg.vector_norm(m, dim=(-2, -1), keepdim=True)

    for t in range(6):
        p.grad = torch.randn_like(p)
        start = t * r % p.size(axis)
        prev = buf.narrow(axis, start, r).clone()
        buf += p.grad
        signal = buf.narrow(axis, start, r).clone()
        buf.narrow(axis, start, r).mul_(momentum)
        direction = signal.bfloat16().float()
        if algorithm == "dimuon":
            left, right = condition(prev, -1), condition(prev, -2)
            inner = (left * signal * right).bfloat16().float()
            direction = left * inner * right
            rank = min(direction.shape[-2:])
            direction *= math.sqrt(rank) * (rank / 32) ** 0.175 / norm(direction)
        elif algorithm in ("normuon", "normuonh"):
            v = variance.narrow(axis, start, r)
            v.lerp_(direction.square().mean(other, keepdim=True), 1 - beta2)
            raw = direction / (v.sqrt() + 1e-8)
            direction = raw * (norm(direction) / norm(raw))

        selected = expected.narrow(axis, start, r)
        if algorithm in ("muonh", "normuonh"):
            radius = norm(selected)
            step = selected - lr * radius * direction / norm(direction)
            selected.copy_(step * (radius / norm(step)))
        else:
            expected.mul_(1 - lr * wd * (0.5 if algorithm == "muonc" else 1.0))
            ratio = 1.0 if algorithm == "dimuon" else math.sqrt(12 / 8)
            selected.sub_(lr * ratio * direction)
        opt.step()
        torch.testing.assert_close(p, expected, atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(opt.state[p]["momentum_buffer"], buf, atol=0, rtol=0)
        if algorithm in ("normuon", "normuonh"):
            torch.testing.assert_close(opt.state[p]["variance_neuron"], variance)


@cuda
def test_muon_lp_selection_is_fp32():
    pytest.importorskip("torchao")
    from muonium.optim.optim_lp import Muon8bit

    p = nn.Parameter(torch.randn(64, 128, device="cuda"))
    p.grad = torch.randn_like(p)
    opt = Muon8bit(
        [{"params": [p], "algorithm": "normuon"}],
        select_fraction=0.25,
        select_dim="col",
        select_align=1,
        select_method="cyclic",
        select_scope="local",
        select_wd_scope="selected",
        compile=False,
    )
    opt.step()
    assert type(opt.state[p]["momentum_buffer"]) is torch.Tensor
    assert opt.state[p]["momentum_buffer"].dtype == torch.float32
    assert opt.state[p]["variance_neuron"].shape == (1, 128)
    torch.testing.assert_close(opt.state[p]["momentum_buffer"][:, 32:], p.grad[:, 32:])


def test_mixed_groups_and_static_shapes():
    q, p = (nn.Parameter(torch.randn(140, 80)) for _ in range(2))
    opt = Muon(
        [{"params": [q]}, {"params": [p], "algorithm": "normuon", "select_fraction": 0.25}],
        compile=False,
    )
    with pytest.raises(ValueError, match="Unknown algorithm"):
        get_algorithm("dion3")
    assert opt.param_groups[0]["select_fraction"] is None
    group = opt.param_groups[1]
    assert selected_shape(p, **group) == (140, 64)
    assert selected_shape(torch.empty(2, 7, 8), **group) == (2, 7, 8)
    assert selected_shape(torch.empty(260, 512), **group) == (128, 512)
    q.grad, p.grad = torch.ones_like(q), torch.randn_like(p)
    opt.step()
    assert q.grad is not None
    torch.testing.assert_close(opt.state[q]["momentum_buffer"], q.grad * 0.05)
    assert (opt.state[p]["momentum_buffer"] == p.grad).all(0).sum() == 16


@pytest.mark.parametrize("dim", ["row", "col"])
@pytest.mark.parametrize("scope,cautious", [("all", False), ("selected", False), ("all", True)])
@pytest.mark.parametrize("fraction", [0.25, 1.0])
def test_recurrence_and_decay(monkeypatch, dim, scope, cautious, fraction):
    # Isolate selection and optimizer math from the polar iteration. L2
    # prefers [7,0,0] to [3,3,3], the reverse of the upstream L1 ranking.
    monkeypatch.setattr(split, "zeropower", lambda x, **kwargs: x)
    rows = torch.tensor([[3.0, 3.0, 3.0], [7.0, 0.0, 0.0], [1.0, 2.0, 1.0], [-1.0, 1.0, 1.0]])
    g = rows if dim == "row" else rows.T.contiguous()
    p = nn.Parameter(torch.linspace(-1, 1, 12).reshape_as(g))
    group = {
        "params": [p],
        "select_dim": dim,
        "select_fraction": fraction,
        "select_wd_scope": scope,
        "select_align": 1,
    }
    opt = Muon(
        [group],
        lr=0.125,
        momentum=0.75,
        wd=0.25,
        maximize=True,
        compile=False,
        use_cautious_wd=cautious,
        adjust_lr_fn="spectral_unclamped",
    )
    expected, buf = p.detach().clone(), torch.zeros_like(p)
    total, removed = torch.zeros_like(p), torch.zeros_like(p)
    for grad in [g, g.flip((0, 1)), 2 * g, torch.zeros_like(g)]:
        p.grad = grad.clone()
        total -= grad
        buf -= grad
        scores = buf.square().sum(1 if dim == "row" else 0)
        selected = scores.topk(int(4 * fraction)).indices
        mask = torch.zeros_like(buf, dtype=torch.bool)
        mask.index_fill_(0 if dim == "row" else 1, selected, True)
        signal = torch.where(mask, buf, 0.0)
        removed += 0.25 * signal
        buf[mask] *= 0.75
        decay = expected * 0.25
        if scope == "selected":
            decay *= mask
        if cautious:
            decay *= signal * expected > 0
        expected -= 0.125 * (
            math.sqrt(g.size(0) / g.size(1)) * signal.bfloat16().float() + decay
        )
        opt.step()
        torch.testing.assert_close(p.grad, grad)
        torch.testing.assert_close(p, expected)
        actual = opt.state[p]["momentum_buffer"]
        torch.testing.assert_close(actual, buf)
        torch.testing.assert_close(actual + removed, total)


@pytest.mark.parametrize("method", ["cyclic", "random"])
def test_coverage_and_resume(monkeypatch, method):
    monkeypatch.setattr(split, "zeropower", lambda x, **kwargs: x)
    p = nn.Parameter(torch.zeros(3, 10, 7, dtype=torch.bfloat16))
    opt = _optimizer(
        [p],
        select_dim="row",
        select_align=1,
        select_method=method,
        algorithm="normuon",
        momentum=0.91,
        wd=0,
    )
    selected = []
    for i in range(5):
        p.grad = torch.ones_like(p)
        before = opt.state[p].get("momentum_buffer", torch.zeros_like(p).float()) + 1
        opt.step()
        buf = opt.state[p]["momentum_buffer"]
        assert buf.dtype == torch.float32
        mask = (buf != before).all(-1)
        assert (mask.sum(-1) == 3).all()
        torch.testing.assert_close(buf, torch.where(mask[..., None], before * 0.91, before))
        if method == "cyclic":
            assert mask[0].nonzero().flatten().tolist() == sorted(
                (i * 3 + j) % 10 for j in range(3)
            )
        selected.append(mask)
    assert not torch.equal(selected[0], selected[1])
    if method == "random":
        assert not torch.equal(selected[0][0], selected[0][1])
    q = nn.Parameter(p.detach().clone())
    resumed = _optimizer([q])
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for key, value in opt.state[p].items():
        torch.testing.assert_close(resumed.state[q][key], value, atol=0, rtol=0)
    q.grad = p.grad
    opt.step()
    torch.manual_seed(999)
    resumed.step()
    torch.testing.assert_close(p, q)
    torch.testing.assert_close(
        opt.state[p]["momentum_buffer"], resumed.state[q]["momentum_buffer"]
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_bf16_resume_preserves_in_memory_feedback(device):
    p = nn.Parameter(torch.zeros(16, 32, device=device, dtype=torch.bfloat16))
    opt = _optimizer([p], select_align=1, select_method="cyclic")
    p.grad = torch.ones_like(p)
    opt.step()
    saved = opt.state_dict()
    state = saved["state"][0]
    before = {name: value.clone() for name, value in state.items()}

    q = nn.Parameter(p.detach().clone())
    resumed = _optimizer([q])
    resumed.load_state_dict(saved)
    restored = resumed.state[q]["momentum_buffer"]
    assert restored.dtype == torch.float32
    assert restored.data_ptr() != state["momentum_buffer"].data_ptr()
    torch.testing.assert_close(resumed.state[q], before, atol=0, rtol=0)
    q.grad = torch.ones_like(q)
    resumed.step()
    assert not torch.equal(restored, before["momentum_buffer"])
    torch.testing.assert_close(state, before, atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("method", ["cyclic", "random"])
def test_restore_host_checkpoint_before_capture(method):
    # Simulate torch.load(..., map_location="cpu"). Both the step counter and
    # the seed are device inputs to a static graph, even with capturable=False.
    torch.manual_seed(526)
    p = nn.Parameter(torch.randn(64, 96, device="cuda", dtype=torch.bfloat16))
    opt = _optimizer(
        [p], select_method=method, select_align=1, algorithm="normuon", momentum=0.91
    )
    p.grad = torch.randn_like(p)
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    for state in saved["state"].values():
        for name, t in state.items():
            state[name] = t.cpu()
    q = nn.Parameter(p.detach().clone())
    resumed = Muon([q], compile=False)
    resumed.load_state_dict(saved)
    torch.testing.assert_close(resumed.state[q], opt.state[p], atol=0, rtol=0)
    q.grad = p.grad = torch.randn_like(p)
    resumed.step()
    opt.step()
    torch.testing.assert_close(p, q, atol=0, rtol=0)
    torch.testing.assert_close(resumed.state[q], opt.state[p], atol=0, rtol=0)


@pytest.mark.parametrize("mismatch", ["momentum_buffer", "variance_neuron"])
def test_incompatible_checkpoint_is_rejected_before_selection(mismatch):
    p = nn.Parameter(torch.randn(16, 48))
    opt = _optimizer([p], algorithm="normuon", select_dim="row", select_align=1)
    opt.init_state()
    saved = opt.state_dict()
    if mismatch == "variance_neuron":
        # Row EMA slots cannot index the new column selection.
        saved["param_groups"][0]["select_dim"] = "col"
        q = nn.Parameter(torch.randn_like(p))
    else:
        q = nn.Parameter(torch.randn(32, 48))
    q.grad = torch.ones_like(q)
    resumed = _optimizer([q])
    resumed.load_state_dict(saved)
    with pytest.raises(ValueError, match=mismatch):
        resumed.step()
    assert not resumed.state[q]["momentum_buffer"].count_nonzero()


def test_neuron_normalization(monkeypatch):
    monkeypatch.setattr(split, "zeropower", lambda x, **kwargs: x)
    p = nn.Parameter(torch.zeros(4, 2))
    opt = _optimizer(
        [p],
        select_align=1,
        select_dim="row",
        select_fraction=0.5,
        algorithm="normuon",
        momentum=0,
        lr=0.5,
        wd=0,
    )
    old = torch.zeros(4, 1)
    for step in range(2):
        p.grad = torch.tensor([[3.0, 4.0], [0.0, 0.0], [-2.0, 6.0], [0.0, 0.0]]).roll(step, 0)
        signal = p.grad[[step, step + 2]]
        ix = torch.tensor([step, step + 2])
        old[ix] = 0.95 * old[ix] + 0.05 * signal.square().mean(-1, keepdim=True)
        normalized = signal / (old[ix].sqrt() + 1e-8)
        expected = normalized * (signal.norm() / normalized.norm())
        before = p.detach().clone()
        opt.step()
        torch.testing.assert_close((before - p)[ix], 0.5 * math.sqrt(2) * expected)
        torch.testing.assert_close(opt.state[p]["variance_neuron"], old)


@cuda
@pytest.mark.parametrize(
    ("shape", "method", "dim", "strategy", "cautious", "scope", "algorithm"),
    [
        ((65, 137), "topk", "row", "polar_express", True, "all", "normuon"),
        ((2, 128, 80), "topk", "auto", "newton_schulz", False, "all", "normuon"),
        ((3, 80, 144), "cyclic", "row", "polar_express_fp16", False, "selected", "muon"),
        ((130, 78), "cyclic", "col", "gram_restart_fp16", False, "all", "normuon"),
        ((2, 2, 64, 96), "random", "auto", "polar_express", True, "selected", "normuon"),
        ((160, 96), "random", "col", "newton_schulz", False, "all", "muon"),
        ((2, 80, 96), "random", "col", "polar_express", False, "all", "muonc"),
        ((96, 128), "cyclic", "row", "newton_schulz", False, "all", "muonh"),
        ((2, 72, 96), "topk", "col", "gram_restart_fp16", True, "selected", "normuonh"),
        ((2, 64, 128), "topk", "row", "polar_express", False, "all", "dimuon"),
        ((80, 144), "cyclic", "col", "polar_express_fp16", True, "selected", "dimuon"),
    ],
)
def test_cuda_paths(shape, method, dim, strategy, cautious, scope, algorithm):
    # More than two parameters exercises offsets into shared pack and
    # top-k index storage under Inductor functionalization.
    torch.manual_seed(311)
    initial = [torch.randn(shape, device="cuda") for _ in range(4)]
    cases = []
    paths = [(False, False), (True, False), (True, True)]
    if method == "topk" and dim == "row":
        paths.append((False, True))
    for foreach, compile in paths:
        params = [nn.Parameter(v.clone()) for v in initial]
        group = {
            "params": params,
            "algorithm": algorithm,
            "max_lr": 0.025,
            "muon_beta2": 0.8,
            "dimuon_damping": 0.02,
            "select_fraction": 0.25,
            "select_method": method,
            "select_dim": dim,
            "select_align": 8,
            "select_wd_scope": scope,
        }
        opt = Muon(
            [group],
            lr=0.01,
            momentum=0.85,
            wd=0.03,
            maximize=True,
            use_cautious_wd=cautious,
            foreach=foreach,
            compile=compile,
            compile_options={"fullgraph": True},
            orthogonalization_strategy=strategy,
        )
        cases.append((opt, params))
    for _ in range(4):
        grads = [torch.randn_like(v) for v in initial]
        for opt, params in cases:
            for p, g in zip(params, grads, strict=True):
                p.grad = g.clone()
            opt.step()
        ref, refs = cases[0]
        for opt, params in cases[1:]:
            for p, q, g in zip(params, refs, grads, strict=True):
                torch.testing.assert_close(p.grad, g)
                torch.testing.assert_close(
                    opt.state[p]["momentum_buffer"], ref.state[q]["momentum_buffer"]
                )
                torch.testing.assert_close(p, q, atol=6e-5, rtol=2e-5)
                if algorithm in ("normuon", "normuonh"):
                    torch.testing.assert_close(
                        opt.state[p]["variance_neuron"],
                        ref.state[q]["variance_neuron"],
                        atol=2e-5,
                        rtol=2e-2,
                    )


@cuda
@pytest.mark.parametrize("shape", [(2, 273, 81), (2, 65, 4103)])
def test_compact_dimuon_energies(shape):
    # Both orientations have masked tails. The wide case also needs more
    # than one iteration of the 4096-element row reduction.
    torch.manual_seed(211)
    old = torch.randn(shape, device="cuda")
    rows, cols = selection_energies(old)
    torch.testing.assert_close(rows, old.square().sum(-1, keepdim=True))
    torch.testing.assert_close(cols, old.square().sum(-2, keepdim=True))


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_long_rows_keep_fp32_feedback(monkeypatch, dtype):
    # Only the tail beyond the 4096-wide score block identifies the
    # winning rows. The retained residual is smaller than a BF16 ULP.
    monkeypatch.setattr(split, "zeropower", lambda x, **kwargs: x)
    p = nn.Parameter(torch.zeros(2, 20, 4103, dtype=dtype, device="cuda"))
    p.grad = torch.ones_like(p)
    p.grad[..., 2::4, -1] = 128
    opt = _optimizer([p], foreach=True, lr=0.125, momentum=0.75, wd=0, select_align=1)
    opt.init_state()
    buf = opt.state[p]["momentum_buffer"]
    assert buf.dtype == torch.float32
    buf.fill_(0.00031)
    expected = buf + p.grad.float()
    update = torch.zeros_like(p)
    update[..., 2::4, :] = -0.125 * expected[..., 2::4, :].bfloat16()
    expected[..., 2::4, :] *= 0.75
    opt.step()
    assert torch.equal(p, update)
    assert torch.equal(buf, expected)


@cuda
@pytest.mark.parametrize(
    ("algorithm", "method"),
    [
        ("muon", "topk"),
        ("muonc", "random"),
        ("normuon", "cyclic"),
        ("muonh", "topk"),
        ("normuonh", "random"),
        ("dimuon", "cyclic"),
    ],
)
def test_single_fullgraph_across_steps(algorithm, method):
    torch._dynamo.reset()
    torch.manual_seed(19)
    params = [nn.Parameter(torch.randn(2, 80, 112, device="cuda")) for _ in range(2)]
    opt = Muon(
        [
            {
                "params": params,
                "algorithm": algorithm,
                "select_fraction": 0.25,
                "select_method": method,
                "select_dim": "col",
                "select_align": 8,
            }
        ],
        foreach=True,
        capturable=True,
        use_cautious_wd=False,
    )
    opt.init_state()
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    def step():
        opt.step()

    try:
        compiled = torch.compile(step, fullgraph=True, dynamic=False, backend=backend)
        for _ in range(7):
            for p in params:
                p.grad = torch.randn_like(p)
            compiled()
        assert len(graphs) == 1
        assert opt.state[params[0]]["step"].item() == 7
    finally:
        torch._dynamo.reset()


@cuda
def test_workspace_chunking_and_mixed_groups(monkeypatch):
    calls = []
    original = split.zeropower

    def record(batch, **kwargs):
        calls.append(tuple(batch.shape))
        return original(batch, **kwargs)

    monkeypatch.setattr(split, "zeropower", record)
    params = [nn.Parameter(torch.randn(256, 512, device="cuda")) for _ in range(5)]
    q = nn.Parameter(torch.randn(32, 64, device="cuda"))
    for p in [*params, q]:
        p.grad = torch.randn_like(p)
    one = 2 * (3 * 64 * 512 + 2 * 64 * 64)
    opt = Muon(
        [{"params": params, "select_fraction": 0.25}, {"params": [q], "algorithm": "muon"}],
        foreach=True,
        compile=False,
        max_workspace_bytes=2 * one,
    )
    opt.step()
    assert [shape for shape in calls if shape[-2:] == (64, 512)] == [
        (2, 64, 512),
        (2, 64, 512),
        (1, 64, 512),
    ]
    assert "variance_neuron" not in opt.state[params[0]]
    assert q.grad is not None
    torch.testing.assert_close(opt.state[q]["momentum_buffer"], q.grad * 0.05)


@cuda
def test_workspace_includes_fp32_pack_before_fp16_norm(monkeypatch):
    batches = []

    def check_input(batch, **kwargs):
        batches.append(tuple(batch.shape))
        assert batch.dtype == torch.float32
        # These low bits would disappear at a BF16 packing boundary.
        assert (batch == 1.003).all()
        return batch.half()

    monkeypatch.setattr(split, "zeropower", check_input)
    params = [nn.Parameter(torch.randn(256, 512, device="cuda")) for _ in range(3)]
    for p in params:
        p.grad = torch.full_like(p, 1.003)
    # Two BF16 input batches fit, but the same budget holds only one FP32 input.
    bf16_matrix = 2 * (3 * 64 * 512 + 2 * 64 * 64)
    opt = Muon(
        [{"params": params, "select_fraction": 0.25}],
        orthogonalization_strategy="gram_restart_fp16",
        foreach=True,
        compile=False,
        max_workspace_bytes=2 * bf16_matrix,
    )
    opt.step()
    assert batches == [(1, 64, 512)] * 3


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
@pytest.mark.parametrize("fraction", [0.25, 1.0])
def test_non_current_device(fraction):
    with torch.cuda.device(0):
        p = nn.Parameter(torch.randn(2, 40, 80, device="cuda:1"))
        p.grad = torch.randn_like(p)
        opt = _optimizer(
            [p], foreach=True, select_align=1, select_fraction=fraction, algorithm="normuon"
        )
        opt.step()
        torch.cuda.synchronize(1)
        assert torch.cuda.current_device() == 0
        unchanged = (opt.state[p]["momentum_buffer"] == p.grad).all(-1)
        assert (unchanged.sum(-1) == 40 * (1 - fraction)).all()


@cuda
def test_strided_expert_gradient_cyclic_wrap():
    # A strided gradient takes the PyTorch prepare path. A contiguous
    # parameter can still use the CUDA neuron and scatter kernels.
    torch.manual_seed(784)
    p = nn.Parameter(torch.randn(3, 40, 24, device="cuda"))
    q = nn.Parameter(p.detach().clone())
    options = {
        "select_dim": "row",
        "select_fraction": 0.4,
        "select_align": 1,
        "algorithm": "normuon",
        "select_method": "cyclic",
        "wd": 0,
    }
    opt, ref = (_optimizer([x], foreach=x is p, **options) for x in (p, q))
    for _ in range(3):
        p.grad = torch.randn(3, 24, 40, device=p.device).mT
        q.grad = p.grad.contiguous()
        ref.step()
        opt.step()
        torch.testing.assert_close(
            opt.state[p]["momentum_buffer"], ref.state[q]["momentum_buffer"]
        )
        torch.testing.assert_close(
            opt.state[p]["variance_neuron"], ref.state[q]["variance_neuron"]
        )
        torch.testing.assert_close(p, q, atol=2e-6, rtol=1e-5)
