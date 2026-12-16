"""Trace compiled Gram operands and replay the dense update on identical inputs."""

import argparse
import json
import linecache
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from benchmark.bench_fusion import CASES, FusionTrial, register_muon_algorithm, Muon
from muonium.kernels.gemm_update import cute_residual_
from muonium.orthogonalize.polar_express import POLAR_EXPRESS_COEFFS


def metrics(a, b):
    if torch.equal(a, b):
        return [0, 0]
    x = a.float()
    return [int((a != b).sum()), float((x - b.float()).norm() / x.norm())]


def main(output, plain):
    print(torch.__version__, torch.cuda.get_device_name(), torch.get_float32_matmul_precision())
    register_muon_algorithm(FusionTrial)
    torch.set_num_threads(1)
    groups = CASES["large"]
    width = 12

    def worker(cute):
        torch.manual_seed(123)
        ps = [torch.randn(shape, device="cuda") for shape in groups]
        group = {"params": ps}
        if cute:
            group.update(algorithm="fusion_trial", fusion="cute")
        opt = Muon([group], lr=0.01, foreach=True, orthogonalization_strategy="polar_express")
        for p in ps:
            p.grad = torch.empty_like(p)
        return ps, opt

    base, candidate = worker(False), worker(True)

    def step(w, seed):
        ps, opt = w
        torch.cuda.manual_seed(seed)
        for p in ps:
            p.grad.normal_()
        opt.step()
        torch.cuda.synchronize()

    init = [p.clone() for p in base[0]]

    def reset(w):
        ps, opt = w
        for p, original in zip(ps, init, strict=True):
            p.copy_(original)
            opt.state[p]["momentum_buffer"].zero_()
            opt.state[p]["step"].zero_()

    def trace(w, seed):
        seen = []
        orig = CachingAutotuner.run

        def intercept(self, *args, **kwargs):
            frame = sys._getframe(1)
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
            if "gram_nd_" not in line:
                return orig(self, *args, **kwargs)
            x, y = args[:2]
            value = orig(self, *args, **kwargs)
            seen.append((x.clone() if len(seen) % 2 == 0 else None, y.clone()))
            return value

        with patch.object(CachingAutotuner, "run", intercept):
            step(w, seed)
        print("captured", len(seen), flush=True)
        if len(seen) != 40:
            raise RuntimeError(f"Expected 40 Triton Gram launches on Hopper, saw {len(seen)}")
        return seen

    rows = []
    for phase in ("cold", "warm"):
        if phase == "warm":
            reset(base)
            reset(candidate)
        if plain:
            step(base, 223)
            step(candidate, 223)
        else:
            ref = trace(base, 223)
            alt = trace(candidate, 223)
        for p, q in zip(base[0], candidate[0], strict=True):
            if not torch.equal(
                base[1].state[p]["momentum_buffer"], candidate[1].state[q]["momentum_buffer"]
            ):
                raise RuntimeError("Momentum differs before orthogonalization")
        for i in range(4):
            sl = slice(i * width, (i + 1) * width)
            p = torch.stack(init[sl])
            a = p - torch.stack(base[0][sl])
            b = p - torch.stack(candidate[0][sl])
            row = dict(
                phase=phase,
                shape=groups[sl.start],
                delta=metrics(a, b),
                den=a.norm().item() ** 2,
                err=(a - b).norm().item() ** 2,
            )
            if not plain:
                expected = (width, *sorted(groups[sl.start]))
                if ref[i * 10][0].shape != expected or alt[i * 10][0].shape != expected:
                    raise RuntimeError("Unexpected compiled shape order")
                row["trace"] = []
                for j, (beta, _, _) in enumerate(POLAR_EXPRESS_COEFFS):
                    k = i * 10 + 2 * j
                    x, g = ref[k]
                    y, h = alt[k]
                    r, t = ref[k + 1][1], alt[k + 1][1]
                    c = torch.baddbmm(x, r, x, beta=beta)
                    v = torch.empty_like(y)
                    cute_residual_(r, x, v, beta)
                    match = metrics(c, v)
                    cute_residual_(t, y, v, beta)
                    row["trace"].append(
                        dict(
                            x=metrics(x, y),
                            gram=metrics(g, h),
                            poly=metrics(r, t),
                            same=match,
                            residual=metrics(c, v),
                        )
                    )
                if p.shape != c.shape:
                    c, v = c.mT, v.mT
                m1, m2 = c * p > 0, v * p > 0
                row.update(
                    flips=int((m1 != m2).sum()),
                    corrected=(a - b - 0.001 * p * (m1.float() - m2.float())).norm().item()
                    ** 2,
                )
            rows.append(row)
            print(json.dumps(row), flush=True)
        if not plain:
            del ref, alt
    output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), rows=rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plain", action="store_true")
    main(**vars(parser.parse_args()))
