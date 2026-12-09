"""Run representative H100 benchmarks on Modal (DistMuon, aligned split, CPU offload)."""

import io
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import modal

ROOT = Path(__file__).resolve().parent.parent
app = modal.App("muonium-h100-benchmarks")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .uv_pip_install("torch==2.12.1", "numpy")
    .add_local_dir(ROOT / "src/muonium", "/bench/muonium", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "benchmark/bench_distmuon.py", "/bench/bench_distmuon.py")
    .add_local_file(ROOT / "benchmark/bench_aligned_split.py", "/bench/bench_aligned_split.py")
    .add_local_file(ROOT / "benchmark/bench_cpu_offload.py", "/bench/bench_cpu_offload.py")
    .add_local_file(Path("/tmp/oldoptim.py"), "/bench/oldoptim.py")
)


def _bench_env() -> dict[str, str]:
    pythonpath = os.environ.get("PYTHONPATH", "")
    return {
        **os.environ,
        "PYTHONPATH": f"/bench:{pythonpath}" if pythonpath else "/bench",
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
    }


def _capture_topology(dest: Path) -> None:
    (dest / "topology.txt").write_text(
        subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ).stdout
    )


def _zip_files(paths: list[Path]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.name)
    return buf.getvalue()


@app.function(image=image, gpu="H100!:2", timeout=2400, cpu=8, memory=32768)
def run_distmuon(muonium_commit: str) -> bytes:
    import json
    import tarfile
    import tempfile
    import urllib.request

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        _capture_topology(dest)
        req = urllib.request.Request(
            "https://api.github.com/repos/pytorch/torchtitan/commits/main",
            headers={"User-Agent": "muonium-benchmark"},
        )
        with urllib.request.urlopen(req) as resp:
            torchtitan_commit = json.loads(resp.read())["sha"]
        tar_path = dest / "torchtitan.tar.gz"
        urllib.request.urlretrieve(
            f"https://codeload.github.com/pytorch/torchtitan/tar.gz/{torchtitan_commit}",
            tar_path,
        )
        with tarfile.open(tar_path) as archive:
            archive.extractall(dest, filter="data")
        torchtitan = dest / f"torchtitan-{torchtitan_commit}"
        env = _bench_env()
        primary = dest / "distmuon_h100.json"
        bucket = dest / "distmuon_bucket_h100.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                "/bench/bench_distmuon.py",
                "--torchtitan",
                str(torchtitan),
                "--output",
                str(primary),
                "--muonium-commit",
                muonium_commit,
                "--torchtitan-commit",
                torchtitan_commit,
                "--profile",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                "/bench/bench_distmuon.py",
                "--torchtitan",
                str(torchtitan),
                "--output",
                str(bucket),
                "--muonium-commit",
                muonium_commit,
                "--torchtitan-commit",
                torchtitan_commit,
                "--bucket-mode",
                "all",
                "--cases",
                "small",
                "dense",
                "--variants",
                "distmuon",
                "distmuon_triton",
                "--skip-validation",
            ],
            env=env,
            check=True,
        )
        return _zip_files([primary, bucket, dest / "topology.txt"])


@app.function(image=image, gpu="H100!:2", timeout=1800, cpu=8, memory=32768)
def run_aligned_split() -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        _capture_topology(dest)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                "/bench/bench_aligned_split.py",
                "--output",
                str(dest),
            ],
            env=_bench_env(),
            check=True,
        )
        return _zip_files([dest / "results.json", dest / "topology.txt"])


@app.function(image=image, gpu="H100!", timeout=1800, cpu=8, memory=32768)
def run_cpu_offload() -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cpu_offload_h100.json"
        subprocess.run(
            [
                sys.executable,
                "/bench/bench_cpu_offload.py",
                "--baseline",
                "/bench/oldoptim.py",
                "--output",
                str(out),
            ],
            env=_bench_env(),
            check=True,
        )
        return out.read_bytes()


@app.local_entrypoint()
def main(suites: str = "all"):
    selected = (
        {"distmuon", "aligned_split", "cpu_offload"}
        if suites == "all"
        else {s.strip() for s in suites.split(",") if s.strip()}
    )
    muonium_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    out_dir = ROOT / "benchmark/comm_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    handles = {}
    if "distmuon" in selected:
        handles["distmuon"] = run_distmuon.spawn(muonium_commit)
    if "aligned_split" in selected:
        handles["aligned_split"] = run_aligned_split.spawn()
    if "cpu_offload" in selected:
        handles["cpu_offload"] = run_cpu_offload.spawn()

    if "distmuon" in handles:
        with zipfile.ZipFile(io.BytesIO(handles["distmuon"].get())) as archive:
            (out_dir / "distmuon_h100.json").write_bytes(archive.read("distmuon_h100.json"))
            (out_dir / "distmuon_bucket_h100.json").write_bytes(
                archive.read("distmuon_bucket_h100.json")
            )
            (out_dir / "distmuon_h100_topology.txt").write_bytes(archive.read("topology.txt"))

    if "aligned_split" in handles:
        with zipfile.ZipFile(io.BytesIO(handles["aligned_split"].get())) as archive:
            (out_dir / "aligned_split_h100.json").write_bytes(archive.read("results.json"))
            (out_dir / "aligned_split_h100_topology.txt").write_bytes(
                archive.read("topology.txt")
            )

    if "cpu_offload" in handles:
        (out_dir / "cpu_offload_h100.json").write_bytes(handles["cpu_offload"].get())
