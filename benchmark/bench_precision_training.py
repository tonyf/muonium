"""Short teacher-student regression check for orthogonalization strategies."""

import argparse
import json
from pathlib import Path

import torch

from muonium import Muon, OrthogonalizationStrategy


# Exact quarters even on the 128-row output layer. The 100% controls keep
# feedback, LR scaling, precision and decay fixed while varying coverage.
SELECTED: dict[str, tuple[str, OrthogonalizationStrategy, float]] = {
    "muonium_muon_25": ("muon", "polar_express", 0.25),
    "muonium_normuon_25": ("normuon", "polar_express", 0.25),
    "muonium_muon_25_restart": ("muon", "gram_restart_fp16", 0.25),
    "muonium_normuon_25_restart": ("normuon", "gram_restart_fp16", 0.25),
    "muonium_muon_100_restart": ("muon", "gram_restart_fp16", 1.0),
    "muonium_normuon_100_restart": ("normuon", "gram_restart_fp16", 1.0),
}


def train(strategy, seed, steps):
    torch.manual_seed(seed)

    # Fixed teacher, initialization and minibatches across optimizer variants.
    def model():
        return torch.nn.Sequential(
            torch.nn.Linear(128, 512, bias=False),
            torch.nn.GELU(),
            torch.nn.Linear(512, 128, bias=False),
        ).cuda()

    teacher = model().requires_grad_(False)
    student = model()
    inputs = torch.randn(steps, 256, 128, device="cuda")
    targets = teacher(inputs)
    validation = torch.randn(1024, 128, device="cuda")
    labels = teacher(validation)
    if strategy == "dion3":
        from dion import Dion3  # ty: ignore[unresolved-import]  # optional upstream checkout

        opt = Dion3(
            student.parameters(), lr=0.003, weight_decay=0.01, fraction=0.25, use_triton=True
        )
    elif strategy in SELECTED:
        algorithm, ortho, fraction = SELECTED[strategy]
        opt = Muon(
            [dict(params=list(student.parameters()), algorithm=algorithm)],
            lr=0.003,
            wd=0.01,
            foreach=True,
            use_cautious_wd=False,
            select_fraction=fraction,
            select_dim="row",
            select_align=1,
            adjust_lr_fn="spectral_unclamped",
            orthogonalization_strategy=ortho,
        )
    else:
        opt = Muon(
            student.parameters(),
            lr=0.003,
            wd=0.01,
            foreach=True,
            orthogonalization_strategy=strategy,
        )
    losses = []
    for i in range(steps + 1):
        if i % 20 == 0 or i == steps:
            with torch.no_grad():
                losses.append((student(validation) - labels).square().mean().item())
        if i == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = (student(inputs[i]) - targets[i]).square().mean()
        loss.backward()
        opt.step()
    if not torch.isfinite(torch.tensor(losses)).all():
        raise RuntimeError(f"non-finite validation error for {strategy}")
    return losses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--dion3",
        action="store_true",
        help="Include 25%% and 100%% feedback controls for Muon and NorMuon plus upstream Dion3",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    variants = ["polar_express", "polar_express_fp16", "gram_restart_fp16"]
    if args.dion3:
        variants.extend((*SELECTED, "dion3"))
    results = {}
    for variant in variants:
        results[variant] = [train(variant, seed, args.steps) for seed in range(args.seeds)]
        print(variant, results[variant], flush=True)
        args.output.write_text(
            json.dumps(
                dict(gpu=torch.cuda.get_device_name(), steps=args.steps, results=results),
                indent=2,
            )
        )
