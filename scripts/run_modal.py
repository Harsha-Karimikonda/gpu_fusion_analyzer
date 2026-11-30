"""Run the fusion benchmark on ephemeral Modal A100s."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import modal

BENCHMARK = Path(__file__).with_name("benchmark.py")
PAIR_GPUS = os.environ.get("FUSION_NCCL_GPUS", "A100-40GB:2,A100-80GB:2,L4:2").split(",")
EVIDENCE_FILES = ("raw.csv", "metadata.json", "nccl_topology.xml", "run.log")
app = modal.App("collective-fusion-analyzer")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .add_local_file(BENCHMARK, "/root/benchmark.py")
)


def run(mode, smoke):
    with tempfile.TemporaryDirectory(prefix="fusion-") as tmp:
        output = Path(tmp)
        command = [sys.executable]
        env = os.environ.copy()
        if mode == "nccl":
            env["NCCL_TOPO_DUMP_FILE"] = str(output / "nccl_topology.xml")
            command += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
        command += ["/root/benchmark.py", "--mode", mode, "--output", tmp]
        if smoke:
            command.append("--smoke")
        log = output / "run.log"
        with log.open("w") as stream:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                status = process.wait()
        archive = output / "evidence.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name in EVIDENCE_FILES:
                if (output / name).is_file():
                    bundle.write(output / name, name)
        payload = archive.read_bytes()
        return status, payload, hashlib.sha256(payload).hexdigest()


@app.function(image=image, gpu=PAIR_GPUS, cpu=8, memory=16384, timeout=1800)
def nccl(smoke: bool):
    return run("nccl", smoke)


@app.function(image=image, gpu="A100-40GB", cpu=8, memory=16384, timeout=1800)
def h2d(smoke: bool):
    return run("h2d", smoke)


@app.local_entrypoint()
def main(stage: str = "smoke", output: str = ""):
    if stage not in ("smoke", "benchmark", "h2d", "h2d-smoke"):
        raise ValueError("Choose smoke, benchmark, h2d, or h2d-smoke")
    destination = Path(output or f"results/{stage}").resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    function = h2d if stage.startswith("h2d") else nccl
    status, payload, checksum = function.remote(stage.endswith("smoke"))
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("Evidence archive checksum mismatch")
    destination.mkdir(parents=True)
    (destination / "evidence.zip").write_bytes(payload)
    (destination / "archive.json").write_text(json.dumps({"sha256": checksum, "returncode": status}) + "\n")
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        for name in EVIDENCE_FILES:
            if name in bundle.namelist():
                (destination / name).write_bytes(bundle.read(name))
    print(f"Evidence saved to {destination}")
    if status:
        raise SystemExit(status)
