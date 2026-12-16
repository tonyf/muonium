"""Modal runner for 1B/10B/1T scale benchmarks on 8x H100 NVLink and multi-node IB.

Examples (do not run unless intended — bills 8+ H100 GPUs):
  Single-node 8x H100 NVLink:
    modal run benchmark/modal_scale.py --mode single

  Multi-node (e.g. 2x 8x H100 RDMA/IB = 16 GPUs):
    MUONIUM_MODAL_NODES=2 modal run benchmark/modal_scale.py --mode multinode
"""

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

import modal

ROOT = Path(__file__).resolve().parent.parent
N_GPUS_PER_NODE = 8
N_NODES = int(os.environ.get("MUONIUM_MODAL_NODES", "2"))

app = modal.App("muonium-scale-benchmarks")
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("build-essential", "libibverbs1", "ibverbs-providers", "ibverbs-utils")
    .uv_pip_install("torch==2.12.1", "numpy")
    .add_local_dir(ROOT / "src/muonium", "/bench/muonium", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "benchmark/bench_scale.py", "/bench/bench_scale.py")
)


def _fetch_torchtitan(dest: Path, torchtitan_commit: str) -> Path:
    import tarfile

    tar_path = dest / "torchtitan.tar.gz"
    urllib.request.urlretrieve(
        f"https://codeload.github.com/pytorch/torchtitan/tar.gz/{torchtitan_commit}",
        tar_path,
    )
    with tarfile.open(tar_path) as archive:
        archive.extractall(dest, filter="data")
    return dest / f"torchtitan-{torchtitan_commit}"


def _capture_host_info(dest: Path) -> None:
    (dest / "topology.txt").write_text(
        subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ).stdout
    )
    try:
        ib_proc = subprocess.run(
            ["ibv_devinfo"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        (dest / "ibv_devinfo.txt").write_text(ib_proc.stdout)
    except FileNotFoundError:
        (dest / "ibv_devinfo.txt").write_text("ibv_devinfo not installed\n")


def _bench_env() -> dict[str, str]:
    pythonpath = os.environ.get("PYTHONPATH", "")
    return {
        **os.environ,
        "PYTHONPATH": f"/bench:{pythonpath}" if pythonpath else "/bench",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "NCCL_IB_DISABLE": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }


def _common_cli_args(
    *,
    torchtitan_dir: Path,
    out_json: Path,
    muonium_commit: str,
    torchtitan_commit: str,
    models: list[str],
    parallelisms: list[str],
    variants: list[str],
    param_dtype: str,
    layers: int,
    profile: bool,
) -> list[str]:
    cli = [
        "/bench/bench_scale.py",
        "--torchtitan",
        str(torchtitan_dir),
        "--output",
        str(out_json),
        "--models",
        *models,
        "--parallelisms",
        *parallelisms,
        "--variants",
        *variants,
        "--param-dtype",
        param_dtype,
        "--muonium-commit",
        muonium_commit,
        "--torchtitan-commit",
        torchtitan_commit,
    ]
    if layers > 0:
        cli.extend(["--layers", str(layers)])
    if profile:
        cli.append("--profile")
    return cli


def _zip_outputs(paths: list[Path]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            if path.exists():
                archive.write(path, path.name)
    return buf.getvalue()


@app.function(image=image, gpu=f"H100!:{N_GPUS_PER_NODE}", timeout=3600, cpu=32, memory=131072)
def run_single_node_8x_h100(
    muonium_commit: str,
    torchtitan_commit: str,
    models: list[str],
    parallelisms: list[str],
    variants: list[str],
    param_dtype: str,
    layers: int,
    profile: bool,
) -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        _capture_host_info(dest)
        torchtitan_dir = _fetch_torchtitan(dest, torchtitan_commit)
        out_json = dest / "results.json"
        for model in models:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc-per-node={N_GPUS_PER_NODE}",
                    *_common_cli_args(
                        torchtitan_dir=torchtitan_dir,
                        out_json=out_json,
                        muonium_commit=muonium_commit,
                        torchtitan_commit=torchtitan_commit,
                        models=[model],
                        parallelisms=parallelisms,
                        variants=variants,
                        param_dtype=param_dtype,
                        layers=layers,
                        profile=profile,
                    ),
                    "--resume",
                ],
                env=_bench_env(),
                check=True,
            )
        return _zip_outputs([out_json, dest / "topology.txt", dest / "ibv_devinfo.txt"])


@app.function(image=image, gpu=f"H100!:{N_GPUS_PER_NODE}", timeout=3600, cpu=32, memory=131072)
@modal.clustered(size=N_NODES, rdma=True)
def run_multinode_8x_h100_ib(
    muonium_commit: str,
    torchtitan_commit: str,
    models: list[str],
    parallelisms: list[str],
    variants: list[str],
    param_dtype: str,
    layers: int,
    profile: bool,
) -> bytes:
    import tempfile

    cluster = modal.Cluster.from_context()
    node_rank = cluster.container_rank()
    master_addr = cluster.container_ips()[0]

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        _capture_host_info(dest)
        torchtitan_dir = _fetch_torchtitan(dest, torchtitan_commit)
        out_json = dest / "results.json"
        for model_idx, model in enumerate(models):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    f"--nnodes={N_NODES}",
                    f"--nproc-per-node={N_GPUS_PER_NODE}",
                    f"--node-rank={node_rank}",
                    f"--master-addr={master_addr}",
                    f"--master-port={29500 + model_idx}",
                    *_common_cli_args(
                        torchtitan_dir=torchtitan_dir,
                        out_json=out_json,
                        muonium_commit=muonium_commit,
                        torchtitan_commit=torchtitan_commit,
                        models=[model],
                        parallelisms=parallelisms,
                        variants=variants,
                        param_dtype=param_dtype,
                        layers=layers,
                        profile=profile,
                    ),
                    "--resume",
                ],
                env=_bench_env(),
                check=True,
            )
        if node_rank == 0:
            return _zip_outputs([out_json, dest / "topology.txt", dest / "ibv_devinfo.txt"])
        return b""


def _resolve_latest_torchtitan_commit() -> str:
    req = urllib.request.Request(
        "https://api.github.com/repos/pytorch/torchtitan/commits/main",
        headers={"User-Agent": "muonium-scale-benchmark"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["sha"]


@app.local_entrypoint()
def main(
    mode: str = "single",
    models: str = "1b,10b,1t",
    parallelisms: str = "fsdp,ep+fsdp,tp+fsdp,ep+tp+fsdp",
    variants: str = "distmuon,distmuon_triton,muonium_ns,muonium_pe",
    param_dtype: str = "float32",
    layers: int = 0,
    profile: bool = False,
    torchtitan_commit: str = "",
    output: str = "",
):
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    par_list = [p.strip() for p in parallelisms.split(",") if p.strip()]
    var_list = [v.strip() for v in variants.split(",") if v.strip()]

    muonium_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    tt_commit = torchtitan_commit or _resolve_latest_torchtitan_commit()

    if mode == "single":
        payload = run_single_node_8x_h100.remote(
            muonium_commit,
            tt_commit,
            model_list,
            par_list,
            var_list,
            param_dtype,
            layers,
            profile,
        )
        stem = "scale_8xh100_nvlink"
    elif mode == "multinode":
        payload = run_multinode_8x_h100_ib.remote(
            muonium_commit,
            tt_commit,
            model_list,
            par_list,
            var_list,
            param_dtype,
            layers,
            profile,
        )
        stem = f"scale_{N_NODES}x8xh100_ib"
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'single' or 'multinode'")

    out_dir = Path(output) if output else ROOT / "benchmark/scale_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in archive.namelist():
            target = f"{stem}_{name}" if name != "results.json" else f"{stem}.json"
            (out_dir / target).write_bytes(archive.read(name))
