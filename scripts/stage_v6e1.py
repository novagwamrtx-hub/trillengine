"""Acquire tpu-v6e1, deploy trill-engine, and stage Muse 1.5 + DFlash-2 + Mistral 5 Nano."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.pop("PYTHONHOME", None)  # set by this project's .venv; it crashes the `colab` tool's own Python

ROOT = Path(__file__).resolve().parent.parent

STAGE_REMOTE_PY = r"""
import os, shutil, time, jax
from huggingface_hub import snapshot_download

print("JAX:", jax.__version__, "DEVICES:", jax.devices(), flush=True)
du0 = shutil.disk_usage("/content")
print(f"DISK_BEFORE: free={du0.free / 1e9:.1f} GB / total={du0.total / 1e9:.1f} GB", flush=True)
os.makedirs("/content/models", exist_ok=True)

repos = [
    ("meta-models/Muse-Glimmer-1.5-30B-INT4", "/content/models/Muse-Glimmer-1.5-30B-INT4"),
    ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "/content/models/Muse-Glimmer-1.5-30B-NVFP4-assistant"),
    ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "/content/models/NemoChonk-Nano-95B-A7B-Preview"),
]
for repo, dst in repos:
    t0 = time.time()
    print(f"Downloading {repo} -> {dst} ...", flush=True)
    snapshot_download(repo, local_dir=dst, ignore_patterns=["*.pt", "*.bin", "*.gguf"])
    print(f"DONE {repo} in {time.time() - t0:.1f}s", flush=True)

du1 = shutil.disk_usage("/content")
print(f"DISK_AFTER: free={du1.free / 1e9:.1f} GB / total={du1.total / 1e9:.1f} GB", flush=True)
print("ALL_MODELS_STAGED_OK", flush=True)
"""


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"[{time.strftime('%H:%M:%S')}] RUN: {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(ROOT), **kwargs)


def main() -> int:
    r = run([
        sys.executable,
        "scripts/hunt_tpu_v6e1.py",
        "--session", "tpu-v6e1",
        "--max-cycles", "200",
        "--wait", "25",
        "--max-wait", "60",
        "--request-timeout", "300",
    ])
    if r.returncode != 0:
        print(f"HUNT_FAILED rc={r.returncode}", flush=True)
        return r.returncode

    help_out = subprocess.run(
        [sys.executable, "scripts/colab_deploy.py", "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    ).stdout
    deploy_cmd = [sys.executable, "scripts/colab_deploy.py", "--session", "tpu-v6e1"]
    for flg in (
        "--skip-pytest", "--no-pytest",
        "--skip-tests", "--no-tests",
        "--skip-bench", "--no-bench",
        "--skip-probe", "--no-probe",
        "--deploy-only",
    ):
        if flg in help_out:
            deploy_cmd.append(flg)
    r2 = run(deploy_cmd)
    if r2.returncode != 0:
        print(f"DEPLOY_WARN rc={r2.returncode}", flush=True)

    r3 = run(["colab", "exec", "-s", "tpu-v6e1", "--timeout", "1800"], input=STAGE_REMOTE_PY, text=True)
    print(f"STAGE_RC={r3.returncode}", flush=True)
    run(["colab", "status", "-s", "tpu-v6e1"])
    return r3.returncode


if __name__ == "__main__":
    raise SystemExit(main())
