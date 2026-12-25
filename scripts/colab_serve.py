"""One-command helper to run `trill serve --turbo`, `llama-server` (GGUF CUDA), or `vllm` on Colab.

Colab runtimes only allow 1 concurrent SSH session (`sshd: 0 of 1-1 startups`). Running
the inference server over `colab exec` (the Jupyter WebSocket kernel) keeps that single SSH
slot exclusively free for the port-forward tunnel:
    ssh -o "ProxyCommand=colab ssh --proxy-mode -s <session>" -N -L 8000:127.0.0.1:8000 root@<session>

Supports tri-backend serving:
  - `trill`:    TrillEngine JAX/XLA turbo server (`trill serve --turbo`, TPU v6e/v5e + GPU)
  - `llamacpp`: llama.cpp CUDA `llama-server` (GGUF Q4/Q5/Q6_K/Q8_0 + DFlash-2 on NVIDIA GPU)
  - `vllm`:     vLLM OpenAI-compatible server (`vllm.entrypoints.openai.api_server`, NVIDIA GPU)

The remote server is launched detached (`start_new_session=True`) so the Jupyter kernel
stays IDLE and responsive for future deploys, while this script polls the remote log and
process status until exit.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.pop("PYTHONHOME", None)  # set by this project's .venv; it crashes the `colab` tool's own Python

POLL_MARKER = "__TRILL_POLL__:"
POLL_INTERVAL_S = 3.0
MAX_CONSECUTIVE_POLL_ERRORS = 5
EXEC_TIMEOUT_S = 45.0


def _colab_exec_json(session: str, code: str, *, timeout: float = EXEC_TIMEOUT_S) -> dict:
    """Run a short Python snippet via `colab exec` and parse its marked JSON line."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            ["colab", "exec", "-s", session, "-f", str(tmp_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    for line in reversed(combined.splitlines()):
        if line.startswith(POLL_MARKER):
            return json.loads(line[len(POLL_MARKER):])

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = detail[-1] if detail else f"exit code {proc.returncode}"
        raise RuntimeError(f"colab exec failed ({proc.returncode}): {msg}")
    raise RuntimeError(f"colab exec returned no {POLL_MARKER} marker")


def _build_launch_code(
    backend: str,
    cmd_args: list[str],
    port: int,
    *,
    allow_restart_probe: bool = True,
) -> str:
    pid_file = f"/tmp/trill_serve_{port}.pid"
    log_file = f"/tmp/trill_serve_{port}.log"
    rc_file = f"/tmp/trill_serve_{port}.rc"
    wrapper_file = f"/tmp/trill_serve_{port}_wrap.py"
    return f"""
import json, os, signal, subprocess, sys, time
from pathlib import Path

backend = {backend!r}
pid_file = Path({pid_file!r})
log_file = Path({log_file!r})
rc_file = Path({rc_file!r})
wrapper_file = Path({wrapper_file!r})

def _pid_is_server(pid: int) -> bool:
    try:
        cmd = Path(f"/proc/{{pid}}/cmdline").read_bytes().decode("utf-8", "replace")
        return any(k in cmd for k in ("trill", "vllm", "llama-server", "trill_serve_"))
    except Exception:
        return False

def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{{pid}}/stat").read_text()
        if stat.split()[2] == "Z":
            return False
    except Exception:
        pass
    return True

def _kernel_gpu_vram_mib() -> int:
    if not Path("/dev/nvidia0").exists():
        return 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        me = os.getpid()
        total = 0
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == me:
                try:
                    total += int(float(parts[1]))
                except ValueError:
                    pass
        return total
    except Exception:
        return 0

if {allow_restart_probe!r}:
    leaked_mib = _kernel_gpu_vram_mib()
    if leaked_mib >= 256:
        print({POLL_MARKER!r} + json.dumps({{"needs_kernel_restart": True, "kernel_vram_mib": leaked_mib}}), flush=True)
        sys.exit(0)

if backend in ("vllm", "llamacpp") and not Path("/dev/nvidia0").exists():
    print({POLL_MARKER!r} + json.dumps({{"error": f"{{backend}} backend requires an NVIDIA GPU runtime (no /dev/nvidia0 found)"}}), flush=True)
    sys.exit(0)

# Cleanly replace any prior detached server on the same port so Relaunch never collides.
if pid_file.exists():
    try:
        old_pid = int(pid_file.read_text().strip())
        if _pid_alive(old_pid) and _pid_is_server(old_pid):
            try:
                os.killpg(old_pid, signal.SIGTERM)
            except Exception:
                os.kill(old_pid, signal.SIGTERM)
            for _ in range(25):
                if not _pid_alive(old_pid):
                    break
                time.sleep(0.2)
            if _pid_alive(old_pid):
                try:
                    os.killpg(old_pid, signal.SIGKILL)
                except Exception:
                    os.kill(old_pid, signal.SIGKILL)
    except Exception:
        pass

for f in (log_file, rc_file, pid_file):
    try:
        f.unlink(missing_ok=True)
    except Exception:
        pass

if backend == "llamacpp":
    bootstrap = f'''import json, os, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path

llama_dir = Path("/content/llama_cpp_bin")
llama_dir.mkdir(parents=True, exist_ok=True)

def find_server():
    for cand in [llama_dir / "llama-server", *llama_dir.rglob("llama-server")]:
        if cand.is_file():
            return cand
    found = shutil.which("llama-server")
    return Path(found) if found else None

srv = find_server()
if srv is None:
    print("[colab_serve] Downloading latest prebuilt llama.cpp CUDA binary...", flush=True)
    rels = json.loads(urllib.request.urlopen(
        urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
            headers={{"User-Agent": "TrillEngine/1.1"}},
        ),
        timeout=30,
    ).read())
    bin_url = None
    cudart_url = None
    tag = None
    for rel in rels:
        assets = rel.get("assets") or []
        b12 = next((a["browser_download_url"] for a in assets if a["name"].startswith("llama-") and "bin-ubuntu-cuda-12" in a["name"] and "x64.tar.gz" in a["name"]), None)
        c12 = next((a["browser_download_url"] for a in assets if a["name"].startswith("cudart-llama-") and "bin-ubuntu-cuda-12" in a["name"] and "x64.tar.gz" in a["name"]), None)
        if b12:
            bin_url, cudart_url, tag = b12, c12, rel.get("tag_name")
            break
    if not bin_url:
        print("[colab_serve] ERROR: Could not locate prebuilt Ubuntu CUDA llama.cpp release", flush=True)
        Path({str(rc_file)!r}).write_text("1")
        sys.exit(1)
    for label, url in [("llama.cpp " + str(tag), bin_url)] + ([("CUDA runtime libs", cudart_url)] if cudart_url else []):
        print(f"[colab_serve] Fetching {{label}}...", flush=True)
        tgz = llama_dir / Path(url).name
        urllib.request.urlretrieve(url, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(llama_dir)
        tgz.unlink(missing_ok=True)
    srv = find_server()
    if srv is None:
        print("[colab_serve] ERROR: llama-server binary missing after extract", flush=True)
        Path({str(rc_file)!r}).write_text("1")
        sys.exit(1)
    os.chmod(srv, 0o755)
    print(f"[colab_serve] Installed llama-server at {{srv}}", flush=True)

env = os.environ.copy()
lib_dirs = [str(srv.parent), str(llama_dir), str(llama_dir / "build" / "bin")]
for d in llama_dir.rglob("*.so*"):
    p = str(d.parent)
    if p not in lib_dirs:
        lib_dirs.append(p)
prev_ld = env.get("LD_LIBRARY_PATH", "")
env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev_ld] if prev_ld else []))

cmd = [str(srv)] + {cmd_args!r}
print("[colab_serve] Exec:", " ".join(cmd), flush=True)
rc = subprocess.call(cmd, env=env)
Path({str(rc_file)!r}).write_text(str(rc))
sys.exit(rc)
'''
elif backend == "vllm":
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"] + {cmd_args!r}
    bootstrap = (
        "import importlib.util, shutil, subprocess, sys\\n"
        "from pathlib import Path\\n"
        "if importlib.util.find_spec('vllm') is None:\\n"
        "    print('[colab_serve] vLLM not installed on this runtime; installing vllm...', flush=True)\\n"
        "    if shutil.which('uv'):\\n"
        "        rc_i = subprocess.call(['uv', 'pip', 'install', '--system', 'vllm'])\\n"
        "    else:\\n"
        "        rc_i = subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'vllm'])\\n"
        "    if rc_i != 0:\\n"
        f"        Path({{str(rc_file)!r}}).write_text(str(rc_i))\\n"
        "        sys.exit(rc_i)\\n"
        "    print('[colab_serve] vLLM installed successfully', flush=True)\\n"
        f"rc = subprocess.call({{cmd!r}})\\n"
        f"Path({{str(rc_file)!r}}).write_text(str(rc))\\n"
        "sys.exit(rc)\\n"
    )
else:
    cmd = [sys.executable, "-m", "trill.cli", "serve"] + {cmd_args!r}
    Path("/content/xla_cache").mkdir(parents=True, exist_ok=True)
    bootstrap = (
        "import subprocess, sys\\n"
        "from pathlib import Path\\n"
        f"rc = subprocess.call({{cmd!r}})\\n"
        f"Path({{str(rc_file)!r}}).write_text(str(rc))\\n"
        "sys.exit(rc)\\n"
    )

wrapper_file.write_text(bootstrap, encoding="utf-8")

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
if backend == "trill":
    env.setdefault("JAX_COMPILATION_CACHE_DIR", "/content/xla_cache")
    if Path("/dev/nvidia0").exists():
        env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
elif backend == "vllm":
    env.setdefault("VLLM_USAGE_SOURCE", "trill-engine")
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

log_f = open(log_file, "ab", buffering=0)
proc = subprocess.Popen(
    [sys.executable, str(wrapper_file)],
    cwd="/content",
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
log_f.close()
pid_file.write_text(str(proc.pid), encoding="utf-8")
print({POLL_MARKER!r} + json.dumps({{"pid": proc.pid, "log": str(log_file), "backend": backend}}), flush=True)
"""


def _build_poll_code(port: int, pid: int, offset: int) -> str:
    log_file = f"/tmp/trill_serve_{port}.log"
    rc_file = f"/tmp/trill_serve_{port}.rc"
    return f"""
import base64, json, os
from pathlib import Path

log_file = Path({log_file!r})
rc_file = Path({rc_file!r})
pid = {pid!r}
offset = {offset!r}

chunk = b""
new_offset = offset
if log_file.exists():
    size = log_file.stat().st_size
    if size > offset:
        with open(log_file, "rb") as f:
            f.seek(offset)
            chunk = f.read(min(size - offset, 262144))
        new_offset = offset + len(chunk)

alive = False
try:
    os.kill(pid, 0)
    alive = True
    try:
        if Path(f"/proc/{{pid}}/stat").read_text().split()[2] == "Z":
            alive = False
    except Exception:
        pass
except OSError:
    alive = False

rc = None
if rc_file.exists():
    try:
        rc = int(rc_file.read_text().strip())
    except Exception:
        rc = None

payload = {{
    "alive": alive,
    "rc": rc,
    "offset": new_offset,
    "data": base64.b64encode(chunk).decode("ascii"),
}}
print({POLL_MARKER!r} + json.dumps(payload), flush=True)
"""


def _resolve_backend(backend: str, model: str) -> str:
    if backend in ("trill", "vllm", "llamacpp"):
        return backend
    low = model.lower()
    if "gguf" in low or ":" in model:
        return "llamacpp"
    if any(k in low for k in ("muse-glimmer-1.5-30b-int4", "qwen4-35b", "nemochonk")):
        return "trill"
    return "vllm"


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch TrillEngine, llama.cpp, or vLLM server on a Colab VM")
    ap.add_argument("-s", "--session", default="tpu-v6e1")
    ap.add_argument("--backend", choices=("auto", "trill", "vllm", "llamacpp"), default="trill")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--drafter-dir", default="RadixArk/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--max-model-len", type=int, default=524288)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--vllm-arg", action="append", default=[], help="Extra argument forwarded to vLLM or llama-server")
    args = ap.parse_args()

    backend = _resolve_backend(args.backend, args.model)

    if backend == "llamacpp":
        cmd_args = [
            "-hf", args.model,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "-np", "1",
            "-ngl", "99",
            "-ngld", "99",
            "-fa", "on",
            "-c", str(args.max_model_len),
            "--jinja",
            "--metrics",
        ]
        if args.vllm_arg:
            cmd_args.extend(args.vllm_arg)
        launch_desc = f"llama-server {' '.join(cmd_args)}"
    elif backend == "vllm":
        cmd_args = [
            "--model", args.model,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--max-model-len", str(args.max_model_len),
            "--gpu-memory-utilization", f"{args.gpu_memory_utilization:.2f}",
            "--trust-remote-code",
        ]
        if args.vllm_arg:
            cmd_args.extend(args.vllm_arg)
        launch_desc = f"vllm serve {' '.join(cmd_args)}"
    else:
        cmd_args = [
            "--turbo",
            "--model", args.model,
            "--max-model-len", str(args.max_model_len),
            "--port", str(args.port),
        ]
        if args.drafter_dir:
            cmd_args.extend(["--drafter-dir", args.drafter_dir])
        launch_desc = f"trill serve {' '.join(cmd_args)}"

    print(
        f"[colab_serve] Launching ({backend}) on `{args.session}` via colab exec "
        f"(SSH slot reserved for tunnel): {launch_desc}",
        flush=True,
    )
    print(
        f"[colab_serve] Tunnel command for localhost:{args.port}: "
        f'ssh -o "ProxyCommand=colab ssh --proxy-mode -s {args.session}" '
        f"-N -L {args.port}:127.0.0.1:{args.port} root@{args.session}",
        flush=True,
    )

    try:
        info = _colab_exec_json(args.session, _build_launch_code(backend, cmd_args, args.port))
        if info.get("needs_kernel_restart"):
            leaked = info.get("kernel_vram_mib", 0)
            print(
                f"[colab_serve] Jupyter kernel is holding {leaked} MiB GPU VRAM; "
                f"restarting kernel on `{args.session}` to free VRAM...",
                flush=True,
            )
            subprocess.run(
                ["colab", "restart-kernel", "-s", args.session],
                check=True,
                timeout=EXEC_TIMEOUT_S,
            )
            info = _colab_exec_json(
                args.session,
                _build_launch_code(backend, cmd_args, args.port, allow_restart_probe=False),
            )
    except Exception as exc:
        print(f"[colab_serve] ERROR: failed to launch remote server: {exc}", flush=True)
        return 1

    if info.get("error"):
        print(f"[colab_serve] ERROR: {info['error']}", flush=True)
        return 1

    pid = int(info["pid"])
    print(f"[colab_serve] Remote {backend} server started (pid={pid})", flush=True)

    offset = 0
    consecutive_errors = 0
    pending_line = ""
    while True:
        time.sleep(POLL_INTERVAL_S)
        try:
            state = _colab_exec_json(args.session, _build_poll_code(args.port, pid, offset))
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            print(
                f"[colab_serve] WARN: poll failed ({consecutive_errors}/{MAX_CONSECUTIVE_POLL_ERRORS}): {exc}",
                flush=True,
            )
            if consecutive_errors >= MAX_CONSECUTIVE_POLL_ERRORS:
                return 1
            continue

        raw_b64 = state.get("data") or ""
        if raw_b64:
            text = base64.b64decode(raw_b64).decode("utf-8", errors="replace")
            pending_line += text
            if "\n" in pending_line:
                lines = pending_line.split("\n")
                pending_line = lines.pop()
                for line in lines:
                    print(line, flush=True)
        offset = int(state.get("offset", offset))

        alive = bool(state.get("alive", False))
        rc = state.get("rc")
        if not alive or rc is not None:
            # Flush any trailing log bytes produced right before exit.
            if pending_line:
                print(pending_line, flush=True)
                pending_line = ""
            exit_code = int(rc) if rc is not None else 1
            print(f"[colab_serve] Remote {backend} server exited with code {exit_code}", flush=True)
            return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
