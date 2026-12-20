"""One-command helper to run `trill serve --turbo` on a Colab TPU v6e-1 and print tunnel info.

Usage on Colab VM (after `python scripts/colab_deploy.py -s tpu-v6e1`):
    trill serve --turbo --model /content/models/qwen4-35b --drafter-dir /content/models/qwen4-dflash2 --port 8000

Then forward port 8000 to your local machine (for OpenCode & Hermes @ http://127.0.0.1:8000/v1):
    colab ssh -s tpu-v6e1 -- -N -L 8000:127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch TrillEngine --turbo server on Colab TPU v6e-1")
    ap.add_argument("-s", "--session", default="tpu-v6e1")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--drafter-dir", default="RadixArk/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    cmd_parts = [
        "trill", "serve", "--turbo",
        "--model", args.model,
        "--port", str(args.port),
    ]
    if args.drafter_dir:
        cmd_parts.extend(["--drafter-dir", args.drafter_dir])
    remote_cmd = " ".join(cmd_parts)
    print(f"[colab_serve] Launching on `{args.session}`: {remote_cmd}")
    print(f"[colab_serve] In another terminal, tunnel to localhost:{args.port} for OpenCode & Hermes:")
    print(f"    colab ssh -s {args.session} -- -N -L {args.port}:127.0.0.1:{args.port}")
    return subprocess.call(["colab", "ssh", "-s", args.session, "--", remote_cmd])


if __name__ == "__main__":
    raise SystemExit(main())
