import pytest
import torch

from muonium.kernels.adamh import _adam_moments, adam_moments


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(17, 61), (2, 17, 61)])
@pytest.mark.parametrize(
    ("maximize", "momentum", "beta2"), [(False, 0.95, 0.95), (True, 0.1, 0.25)]
)
def test_adam_moments_and_projection_statistics(shape, dtype, maximize, momentum, beta2):
    # 1037 elements per matrix exercises a partial tile in every batch.
    torch.manual_seed(42)
    p, g, m, v = [torch.randn(*shape, device="cuda", dtype=dtype) for _ in range(4)]
    v = v.float().square()
    m_ref, v_ref = m.float().clone(), v.clone()
    atol_m, rtol_m = (0.0, 0.0) if dtype is torch.float32 else (2e-2, 2e-2)
    for _ in range(3):
        g.normal_()
        signed = -g.float() if maximize else g.float()
        m_ref.lerp_(signed, 1 - momentum)
        v_ref.lerp_(signed.square(), 1 - beta2)
        m_expected = m_ref.to(dtype)
        ref = m_expected.float() / (v_ref.sqrt() + 1e-8)

        u, (p2, u2, pu) = adam_moments(p, g, m, v, momentum, beta2, 1e-8, maximize)
        torch.testing.assert_close(m, m_expected, atol=atol_m, rtol=rtol_m)
        torch.testing.assert_close(v, v_ref)
        torch.testing.assert_close(
            u,
            ref,
            atol=2e-2 if dtype is torch.bfloat16 else 1e-5,
            rtol=2e-2 if dtype is torch.bfloat16 else 1e-5,
        )
        for statistic, elements in (
            (p2, p.float().square()),
            (u2, u.float().square()),
            (pu, p.float() * u.float()),
        ):
            expected = elements.double().sum((-2, -1), keepdim=True).float()
            torch.testing.assert_close(statistic, expected, atol=2e-5, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_adam_moments_runtime_args_do_not_recompile():
    constexpr_names = [_adam_moments.arg_names[i] for i in _adam_moments.constexprs]
    assert constexpr_names == ["W1_LT_HALF", "W2_LT_HALF", "MAXIMIZE", "BLOCK"]

    dev = torch.cuda.current_device()
    p1, g1, m1, v1 = [torch.randn(2, 17, 61, device="cuda") for _ in range(4)]
    v1.square_()
    adam_moments(p1, g1, m1, v1, 0.95, 0.95, 1e-8, False)
    count_after_first = len(_adam_moments.device_caches[dev][0])

    p2, g2, m2, v2 = [torch.randn(3, 33, 97, device="cuda") for _ in range(4)]
    v2.square_()
    adam_moments(p2, g2, m2, v2, 0.90, 0.99, 1e-6, False)
    assert len(_adam_moments.device_caches[dev][0]) == count_after_first


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_adamh_large_expert_step_matches_direct_projection():
    from muonium.optim import Muon

    torch.manual_seed(27)
    param = torch.nn.Parameter(torch.randn(8, 1024, 2048, device="cuda"))
    ref = param.detach().clone()
    m, v = torch.zeros_like(ref), torch.zeros_like(ref)
    opt = Muon(
        [{"algorithm": "adamh", "params": [param]}],
        foreach=True,
        maximize=True,
        lr=0.01,
        momentum=0.95,
    )

    for _ in range(3):
        grad = torch.randn_like(ref)
        grad[0].zero_()  # one entire expert has a zero direction
        param.grad = grad
        m.lerp_(-grad, 0.05)
        v.lerp_(grad.square(), 0.05)
        u = m / (v.sqrt() + 1e-8)
        # Independent oracle: take the update and explicitly project onto the sphere.
        radius = ref.norm(dim=(-2, -1), keepdim=True)
        proposal = (
            ref - (0.01 * radius / u.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8)) * u
        )
        ref = proposal * (radius / proposal.norm(dim=(-2, -1), keepdim=True))
        opt.step()
        torch.testing.assert_close(opt.state[param]["exp_avg"], m)
        torch.testing.assert_close(opt.state[param]["exp_avg_sq"], v)
        torch.testing.assert_close(param, ref, rtol=3e-5, atol=5e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_adamh_2d_bfloat16_dispatches_adam_moments(monkeypatch):
    import muonium.optim.algorithms.hyperball as hyperball_mod
    from muonium.optim import Muon

    calls = 0
    real_adam_moments = hyperball_mod.adam_moments

    def spy_adam_moments(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_adam_moments(*args, **kwargs)

    monkeypatch.setattr(hyperball_mod, "adam_moments", spy_adam_moments)

    torch.manual_seed(27)
    param = torch.nn.Parameter(torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16))
    ref = param.detach().float().clone()
    m, v = torch.zeros_like(ref), torch.zeros_like(ref)
    opt = Muon(
        [{"algorithm": "adamh", "params": [param]}],
        foreach=True,
        lr=0.01,
        momentum=0.95,
    )

    grad = torch.randn_like(param)
    param.grad = grad
    m.lerp_(grad.float(), 0.05)
    v.lerp_(grad.float().square(), 0.05)
    u = m.bfloat16().float() / (v.sqrt() + 1e-8)
    radius = ref.norm(dim=(-2, -1), keepdim=True)
    proposal = ref - (0.01 * radius / u.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-8)) * u
    ref = (proposal * (radius / proposal.norm(dim=(-2, -1), keepdim=True))).bfloat16()

    opt.step()
    assert calls >= 1
    torch.testing.assert_close(param, ref, rtol=2e-2, atol=2e-2)
