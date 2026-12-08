import pytest
import torch

from muonium.kernels.adamh import adam_moments


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("maximize", "momentum", "beta2"), [(False, 0.95, 0.95), (True, 0.1, 0.25)]
)
def test_adam_moments_and_projection_statistics(maximize, momentum, beta2):
    # 1037 elements per matrix exercises a partial tile in every batch.
    torch.manual_seed(42)
    p, g, m, v = [torch.randn(2, 17, 61, device="cuda") for _ in range(4)]
    v.square_()
    m_ref, v_ref = m.clone(), v.clone()
    for _ in range(3):
        g.normal_()
        signed = -g if maximize else g
        m_ref.lerp_(signed, 1 - momentum)
        v_ref.lerp_(signed.square(), 1 - beta2)
        ref = m_ref / (v_ref.sqrt() + 1e-8)

        u, (p2, u2, pu) = adam_moments(p, g, m, v, momentum, beta2, 1e-8, maximize)
        torch.testing.assert_close(m, m_ref)
        torch.testing.assert_close(v, v_ref)
        torch.testing.assert_close(u, ref)
        for statistic, elements in ((p2, p.square()), (u2, ref.square()), (pu, p * ref)):
            expected = elements.double().sum((-2, -1), keepdim=True).float()
            torch.testing.assert_close(statistic, expected, atol=2e-5, rtol=2e-6)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="large expert dispatch targets SM120",
)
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
