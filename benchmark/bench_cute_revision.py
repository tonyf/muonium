"""Matched CuTeDSL measurements against a pre-change source tree."""

import argparse
from functools import partial
import importlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import triton

from muonium.kernels import _cute_common as common
from muonium.kernels import cute_status
from muonium.kernels.sym_mm import _symmetrize_cute_diagonal


def _load_prior(directory, name, tag="prior"):
    spec = importlib.util.spec_from_file_location(
        f"muonium.kernels.{tag}_{name}", directory / f"{name}.py"
    )
    if not spec or not spec.loader:
        raise ImportError(name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compare(src: Path, arch: str):
    status = cute_status()
    assert status["cute_arch"] == arch
    sms = status["num_sms"]
    module = importlib.import_module(f"muonium.kernels.gram_cute_{arch}")
    assert module.__file__ is not None
    directory = src / "muonium/kernels"
    # Keep the incumbent's tile scheduler, without registering duplicate operators.
    old_common = _load_prior(directory, "_cute_common")
    with (
        patch.object(common, "register_cute_op", lambda name, fn: fn),
        patch.object(common, "tri_tile_coords", old_common.tri_tile_coords),
    ):
        prior = _load_prior(directory, f"gram_cute_{arch}")
        kernel_only = _load_prior(
            Path(module.__file__).parent, f"gram_cute_{arch}", "old_order"
        )
    configs = {"128-1x1": ()} if arch == "sm90" else module.SM100_CONFIGS
    torch.manual_seed(2026)
    rows = []
    for shape in [
        (4, 1032, 512),
        (2, 2048, 2048),
        (64, 1024, 2048),
        (12, 2048, 8192),
        (1, 8192, 8192),
    ]:
        batch, m, k = shape
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        rhs = torch.randn_like(x)
        if m == k:
            x = ((x + x.mT) * 0.5).contiguous()
        y = x.new_empty((batch, m, m))
        for op in ["sym_mm", "gram"] + (["polynomial"] if m == k else []):
            sym = op == "sym_mm"
            poly = op == "polynomial"
            if sym:
                views = common.make_sym_mm_3d_views(x, rhs, y, True)
            else:
                a, upper, lower = common.make_gram_3d_views(x, y)
                views = a, a, upper, lower
            coeff = (-1.8, 0.45) if poly else (0.0, 0.0)
            for mode, config in configs.items():
                os.environ["MUONIUM_SM100_TILE"] = mode
                tile = int(mode.split("-")[0])
                calls = {}
                for label, mod in [
                    ("before", prior),
                    ("old_order", kernel_only),
                    ("after", module),
                ]:
                    compile_op = getattr(mod, f"compile_{'sym_mm' if sym else 'gram'}_{arch}")
                    execute = compile_op(x.dtype, sym or poly, *config)
                    run = partial(execute, *views, *coeff, sms)
                    if sym and (label == "before" or tile == 256):

                        def diagonal_pass(run=run, tile=tile):
                            run()
                            _symmetrize_cute_diagonal(y, tile)

                        calls[label] = diagonal_pass
                    else:
                        calls[label] = run
                calls["before"]()
                expected = y.clone()
                for name in ("old_order", "after"):
                    y.fill_(float("nan"))
                    calls[name]()
                    torch.cuda.synchronize()
                    assert torch.equal(y, expected), (
                        name,
                        shape,
                        mode,
                        op,
                        (y != expected).sum().item(),
                    )
                    assert torch.equal(y, y.mT), (name, shape, mode, op)
                del expected
                times = {name: [] for name in calls}
                for trial in range(6):
                    for name in calls if trial % 2 == 0 else reversed(calls):
                        times[name].append(
                            triton.testing.do_bench(
                                calls[name], warmup=8, rep=25, return_mode="median"
                            )
                        )
                row = dict(shape=shape, op=op, mode=mode, ms=times)
                print(
                    "MATCH",
                    shape,
                    op,
                    mode,
                    {k: median(v) for k, v in times.items()},
                    flush=True,
                )
                rows.append(row)
    os.environ.pop("MUONIUM_SM100_TILE", None)
    return dict(
        status=status, torch=torch.__version__, gpu=torch.cuda.get_device_name(), rows=rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--arch", choices=["sm90", "sm100"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.baseline_src, args.arch), indent=2) + "\n")
