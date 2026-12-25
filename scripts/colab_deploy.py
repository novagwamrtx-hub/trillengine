"""Package, upload, install, test, and benchmark TrillEngine on a live Colab TPU v6e-1 session."""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

os.environ.pop("PYTHONHOME", None)  # set by this project's .venv; it crashes the `colab` tool's own Python

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_PARTS = {"__pycache__", ".venv", ".pytest_cache", ".git"}


def should_include(path: Path) -> bool:
    if any(part in EXCLUDE_PARTS for part in path.parts):
        return False
    if path.suffix in {".pyc", ".pyo"}:
        return False
    return True


def build_bundle(out_tar: Path) -> int:
    """Create a compressed tarball containing `src/`, `tests/`, `scripts/`, and `pyproject.toml`."""
    count = 0
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in ("pyproject.toml", "README.md", "src", "tests", "scripts"):
            target = ROOT / rel
            if not target.exists():
                continue
            if target.is_file():
                tf.add(target, arcname=rel)
                count += 1
            else:
                for p in sorted(target.rglob("*")):
                    if p.is_file() and should_include(p.relative_to(ROOT)):
                        tf.add(p, arcname=p.relative_to(ROOT).as_posix())
                        count += 1
    return count


def run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"+ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check, text=True)


def colab_exec_python(session: str, code: str) -> None:
    """Execute Python code on the remote Colab session via `colab exec -s <session> -f ...`."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)
    try:
        run_cmd(["colab", "exec", "-s", session, "-f", str(tmp_path)])
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deploy & test TrillEngine on Colab TPU v6e-1")
    parser.add_argument("-s", "--session", default="tpu-v6e1", help="Colab session name")
    parser.add_argument("--remote-dir", default="/content/trill-engine")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--bench-model", default=None, help="Optional model ID for trill bench")
    parser.add_argument("--package-only", default=None, help="Write tarball here and exit")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(args.package_only) if args.package_only else Path(td) / "trill-engine.tar.gz"
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        n_files = build_bundle(tar_path)
        size_kb = tar_path.stat().st_size / 1024.0
        print(f"Packaged {n_files} files -> {tar_path} ({size_kb:.1f} KiB)", flush=True)

        if args.package_only:
            return 0

        remote_tar = "/content/trill-engine.tar.gz"
        run_cmd(["colab", "upload", "-s", args.session, str(tar_path), remote_tar])

        setup_script = f"""
import os, subprocess, sys, tarfile, shutil
from pathlib import Path

os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(8 * 1024**3))
os.environ.setdefault("LIBTPU_INIT_ARGS", "--xla_tpu_scoped_vmem_limit_kib=65536")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/content/xla_cache")
Path("/content/xla_cache").mkdir(parents=True, exist_ok=True)

remote_dir = Path({args.remote_dir!r})
remote_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open({remote_tar!r}, "r:gz") as tf:
    tf.extractall(remote_dir)
print("Extracted TrillEngine to", remote_dir)

def sh(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(remote_dir), check=True)

if not {args.skip_install!r}:
    # Editable install without overwriting Colab's preinstalled TPU JAX/libtpu
    sh([sys.executable, "-m", "pip", "install", "--no-deps", "-e", "."])
    sh([sys.executable, "-m", "pip", "install", "-q",
        "fastapi>=0.111", "uvicorn>=0.30", "httpx>=0.27", "pytest>=8.0",
        "safetensors>=0.4.3", "huggingface_hub>=0.24", "pydantic>=2.7", "tokenizers>=0.20",
        "jinja2>=3.1", "tiktoken>=0.7"])  # chat template of Muse, tokenizer of Mistral

sh([sys.executable, "-m", "trill.cli", "doctor"])

if not {args.skip_tests!r}:
    sh([sys.executable, "-m", "pytest", "-v", "tests/"])

if not {args.skip_bench!r}:
    probe = remote_dir / "scripts" / "probe_v6e1.py"
    if probe.exists():
        sh([sys.executable, str(probe)])
    bench_model = {args.bench_model!r}
    if bench_model:
        sh([sys.executable, "-m", "trill.cli", "bench", "--model", bench_model, "--format", "markdown"])
"""
        colab_exec_python(args.session, setup_script)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
