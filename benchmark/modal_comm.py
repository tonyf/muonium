"""Run with modal run benchmark/modal_comm.py from the repository root."""

import io
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import modal

ROOT = Path(__file__).resolve().parent.parent
app = modal.App("muonium-comm-benchmark")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .uv_pip_install("torch==2.12.1", "numpy")
    .add_local_dir(ROOT / "src/muonium", "/bench/muonium", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "benchmark/bench_comm_schedule.py", "/bench/run.py")
    .add_local_file(ROOT / "benchmark/bench_aligned_split.py", "/bench/split.py")
)


@app.function(image=image, gpu="H100!:2", timeout=1800, cpu=8, memory=32768)
def run(aligned_split: bool = False):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        (dest / "topology.txt").write_text(
            subprocess.run(
                ["nvidia-smi", "topo", "-m"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ).stdout
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=2",
                *(["/bench/split.py"] if aligned_split else ["/bench/run.py", "--public"]),
                "--output",
                tmp,
            ],
            env={
                **os.environ,
                "TORCHINDUCTOR_COMPILE_THREADS": "2",
                "NCCL_DEBUG": "INFO",
                "NCCL_DEBUG_SUBSYS": "INIT,GRAPH",
                "NCCL_DEBUG_FILE": str(dest / "nccl-%p.log"),
                "NCCL_TOPO_DUMP_FILE": str(dest / "nccl-topology.xml"),
            },
            check=True,
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in dest.iterdir():
                archive.write(path, path.name)
        return buf.getvalue()


@app.local_entrypoint()
def main(output: str = "benchmark/h100-comm.zip", aligned_split: bool = False):
    Path(output).write_bytes(run.remote(aligned_split))
