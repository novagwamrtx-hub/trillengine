#!/usr/bin/env python3
"""TrillEngine Hunt — a minimal desktop GUI for the Colab TPU/GPU hunter & serving workflow.

Wraps the existing scripts without changing them:
  * ``hunt_tpu_v6e1.py``  dedicated, polite TPU v6e-1 hunter (single v6e-1 target)
  * ``hunt_apex.py``      parallel race hunter for ``v6e1, g4, a100, v5e1``
  * ``colab_deploy.py``   packages + installs trill-engine onto a live session
  * ``colab_serve.py``    launches ``trill serve --turbo`` remotely
  * OpenSSH ``--proxy-mode`` tunnel forwarding ``127.0.0.1:8000``

Usage:
    python scripts/trill_gui.py [--port 8765] [--no-browser]

The backend is FastAPI; the frontend is ``scripts/gui_assets/index.html``. By default the
GUI opens as a standalone app window through Microsoft Edge / Chrome ``--app=`` mode.
Child processes (hunters, deploy, serve, tunnel) run in their own process groups and are
torn down as whole trees on Stop or on exit. Processes this GUI did not start are never
touched.
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

SCRIPTS_DIR = Path(__file__).resolve().parent
ASSETS_DIR = SCRIPTS_DIR / "gui_assets"
ROOT_DIR = SCRIPTS_DIR.parent
IS_WINDOWS = os.name == "nt"
APP_ID = "trill-gui"
DEFAULT_PORT = 8765
SERVE_PORT = 8000
WINDOW_SIZE = (1120, 700)

CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

# --------------------------------------------------------------------------------------
# Static catalogue
# --------------------------------------------------------------------------------------

# Priority order mirrors hunt_apex.TARGETS (lower rank wins).
ACCELERATORS: dict[str, dict[str, Any]] = {
    "v6e1": {"label": "TPU v6e-1", "kind": "tpu", "rank": 0, "session": "tpu-v6e1",
             "memory": "31.25 GiB HBM", "spec": "918 TFLOP/s bf16"},
    "v5e1": {"label": "TPU v5e-1", "kind": "tpu", "rank": 3, "session": "tpu-v5e1",
             "memory": "15.75 GiB HBM", "spec": "197 TFLOP/s bf16"},
    "g4": {"label": "GPU G4", "kind": "gpu", "rank": 1, "session": "gpu-g4",
           "memory": "96 GB GDDR7", "spec": "RTX PRO 6000 Blackwell"},
    "a100": {"label": "GPU A100", "kind": "gpu", "rank": 2, "session": "gpu-a100",
             "memory": "40–80 GB HBM2e", "spec": "312 TFLOP/s bf16"},
}
UI_ORDER = ["v6e1", "v5e1", "g4", "a100"]

# `colab sessions` prints accelerator enum values (V6E1, G4, ...); map them back to keys.
OTHER_HARDWARE = {
    "T4": ("GPU T4", "16 GB GDDR6", "65 TFLOP/s fp16"),
    "L4": ("GPU L4", "24 GB GDDR6", "121 TFLOP/s bf16"),
    "H100": ("GPU H100", "80 GB HBM3", "989 TFLOP/s bf16"),
    "CPU": ("CPU", "High-RAM host", "—"),
}

MODEL_PRESETS: list[dict[str, Any]] = [
    {"id": "muse", "label": "Muse Glimmer 1.5 (30B INT4 · 512K)",
     "model": "meta-models/Muse-Glimmer-1.5-30B-INT4",
     "drafter": "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", "max_model_len": 524288},
    {"id": "qwen4", "label": "Qwen4-35B-A3B + DFlash-2",
     "model": "Qwen/Qwen4-35B-A3B-FP8",
     "drafter": "RadixArk/Qwen4-35B-A3B-Dflash2", "max_model_len": 524288},
    {"id": "mistral5", "label": "Mistral 5 Nano (95B-A7B)",
     "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
     "drafter": "", "max_model_len": 131072},
]
PRESETS_BY_ID = {p["id"]: p for p in MODEL_PRESETS}

DEFAULT_SETTINGS: dict[str, int] = {
    "max_cycles": 120,
    "wait": 45,
    "max_wait": 90,
    "request_timeout": 285,
    "grace_seconds": 25,
}

# --------------------------------------------------------------------------------------
# Environment resolution (system Python + colab CLI, never the 3.12 venv)
# --------------------------------------------------------------------------------------

_VENV_ENV_KEYS = ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "__PYVENV_LAUNCHER__", "CONDA_PREFIX")


def _is_venv_dir(directory: str) -> bool:
    """True when ``directory`` is the bin/Scripts folder of a virtualenv."""
    if not directory:
        return False
    try:
        return (Path(directory).parent / "pyvenv.cfg").is_file()
    except OSError:
        return False


def scrubbed_path(path_value: Optional[str] = None) -> str:
    raw = os.environ.get("PATH", "") if path_value is None else path_value
    return os.pathsep.join(p for p in raw.split(os.pathsep) if p and not _is_venv_dir(p))


def child_env(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Environment for children: no venv leakage (avoids the SRE module mismatch), UTF-8 I/O."""
    env = os.environ.copy()
    for key in _VENV_ENV_KEYS:
        env.pop(key, None)
    env["PATH"] = scrubbed_path(env.get("PATH", ""))
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.setdefault("NO_COLOR", "1")
    if extra:
        env.update(extra)
    return env


def resolve_system_python(path_value: Optional[str] = None) -> str:
    """First non-venv ``python`` on PATH, then the venv's base interpreter, then ourselves."""
    names = ("python.exe",) if IS_WINDOWS else ("python3", "python")
    raw = os.environ.get("PATH", "") if path_value is None else path_value
    for directory in raw.split(os.pathsep):
        if not directory or _is_venv_dir(directory) or "WindowsApps" in directory:
            continue
        for name in names:
            cand = Path(directory) / name
            if cand.is_file():
                return str(cand)
    base = getattr(sys, "_base_executable", None)
    if base and Path(base).is_file():
        return str(base)
    return sys.executable


def resolve_colab() -> str:
    found = shutil.which("colab", path=scrubbed_path())
    if found:
        return found
    for cand in (Path.home() / ".local" / "bin" / "colab.exe", Path.home() / ".local" / "bin" / "colab"):
        if cand.is_file():
            return str(cand)
    return "colab"


def resolve_ssh() -> str:
    """Prefer Windows' built-in OpenSSH (NUL known-hosts, native ProxyCommand) over msys/Git ssh."""
    if IS_WINDOWS:
        win = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH" / "ssh.exe"
        if win.is_file():
            return str(win)
    return shutil.which("ssh") or "ssh"


# --------------------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------------------

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TS_RE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s?")
KEY_PREFIX_RE = re.compile(r"^\s*\[(v6e1|v5e1|g4|a100)\]\s*", re.I)
CYCLE_RE = re.compile(r"\bCycle\s+(\d+)\s*/\s*(\d+)", re.I)
HTTP_RE = re.compile(r"(?<![\d.])(50[234]|429)(?![\d.]*\d)")
HTTP_WORDS_RE = re.compile(r"service unavailable|bad gateway|gateway time-?out|too many requests", re.I)
APEX_LOCKED_RE = re.compile(r"APEX_LOCKED\s+(\{.*\})")
TPU_READY_RE = re.compile(r"TPU_READY:(\S+)")
SINGLE_FAIL_RE = re.compile(r"^\s*(v6e1|v5e1):\s+(.*)$", re.I)
EXHAUSTED_RE = re.compile(r"NO_\w+_AFTER_(\d+)_CYCLES|APEX HUNT FINISHED: no accelerator", re.I)
INIT_RE = re.compile(r"APEX HUNT START|DETECTED EXISTING|Using existing session|ADOPTED|Existing Colab session", re.I)

SOURCE_TAGS = {"hunt": "HUNT", "deploy": "DEPLOY", "serve": "SERVE", "tunnel": "TUNNEL", "system": "SYS"}


def parse_log_line(raw: str, source: str = "hunt") -> Optional[dict[str, Any]]:
    """Classify one child-process line into a timeline entry.

    Returns ``None`` for blank lines. ``event`` drives the hunt tracker:
    ``cycle`` · ``fail`` · ``timeout`` · ``http`` · ``alloc`` · ``lock`` · ``jax_ok`` · ``exhausted``.
    """
    line = ANSI_RE.sub("", raw or "").rstrip()
    if not line.strip():
        return None
    ts = time.strftime("%H:%M:%S")
    m = TS_RE.match(line)
    if m:
        ts = m.group(1)
        line = line[m.end():]
    entry: dict[str, Any] = {
        "ts": ts, "t": time.time(), "source": source, "text": line.strip(),
        "tag": SOURCE_TAGS.get(source, "SYS"), "level": "info", "event": None,
        "key": None, "cycle": None, "max_cycles": None, "session": None,
    }
    km = KEY_PREFIX_RE.match(line)
    if km:
        entry["key"] = km.group(1).lower()

    def mark(tag: str, level: str, event: Optional[str] = None) -> dict[str, Any]:
        entry["tag"], entry["level"], entry["event"] = tag, level, event
        return entry

    if source != "hunt":
        if re.search(r"traceback|\berror\b|exception|\bfailed\b|permission denied|connection refused|"
                     r"could not resolve", line, re.I):
            return mark("ERR", "error")
        ok = re.search(r"\b(ok|ready|listening|uvicorn running|complete|extracted)\b", line, re.I)
        return mark(entry["tag"], "ok" if ok else "info")

    lm = APEX_LOCKED_RE.search(line)
    if lm:
        try:
            payload = json.loads(lm.group(1))
        except json.JSONDecodeError:
            payload = {}
        entry["session"] = payload.get("winner_session")
        entry["key"] = payload.get("winner_key") or entry["key"]
        return mark("OK", "ok", "lock")
    rm = TPU_READY_RE.search(line)
    if rm:
        entry["session"] = rm.group(1)
        return mark("OK", "ok", "lock")
    if "JAX_TPU_OK" in line:
        return mark("OK", "ok", "jax_ok")
    if re.search(r">>> ALLOCATED|SUCCESS! Allocated", line):
        return mark("OK", "ok", "alloc")
    if EXHAUSTED_RE.search(line):
        return mark("WARN", "warn", "exhausted")
    if re.search(r"auth error|invalid_grant|\b401 unauthorized|\b403 forbidden|traceback", line, re.I):
        return mark("ERR", "error")

    cm = CYCLE_RE.search(line)
    if cm:
        entry["cycle"], entry["max_cycles"] = int(cm.group(1)), int(cm.group(2))
        return mark("HUNT", "info", "cycle")

    is_fail = bool(re.search(r"\bfailed rc=", line)) or bool(SINGLE_FAIL_RE.match(line))
    if is_fail:
        sm = SINGLE_FAIL_RE.match(line)
        if sm and not entry["key"]:
            entry["key"] = sm.group(1).lower()
        timeout = bool(re.search(r"client timeout|TIMEOUT after", line, re.I))
        hm = HTTP_RE.search(line)
        if hm:
            return mark(hm.group(1), "warn", "fail")
        if HTTP_WORDS_RE.search(line):
            return mark("503", "warn", "fail")
        return mark("RETRY", "warn", "timeout" if timeout else "fail")
    hm = HTTP_RE.search(line) if re.search(r"\bHTTP\b|status|error", line, re.I) else None
    if hm or HTTP_WORDS_RE.search(line):
        return mark(hm.group(1) if hm else "503", "warn", "http")
    if INIT_RE.search(line):
        return mark("INIT", "info")
    if re.search(r"Stopping duplicate|Grace window", line):
        return mark("HUNT", "warn")
    if re.search(r"WARNING", line):
        return mark("WARN", "warn")
    return mark("HUNT", "muted")


USAGE_BAL_RE = re.compile(r"Current balance:\s*([\d,]+(?:\.\d+)?)", re.I)
USAGE_RATE_RE = re.compile(r"Usage rate:\s*([\d,]+(?:\.\d+)?)\s*/\s*hr", re.I)
USAGE_ACTIVE_RE = re.compile(r"Active assignments:\s*(\d+)", re.I)


def parse_usage(text: str) -> dict[str, Any]:
    """Parse ``colab usage`` output (balance, CU/hr rate, active assignments)."""
    text = ANSI_RE.sub("", text or "")

    def num(rx: re.Pattern[str]) -> Optional[float]:
        m = rx.search(text)
        return float(m.group(1).replace(",", "")) if m else None

    balance = num(USAGE_BAL_RE)
    active = USAGE_ACTIVE_RE.search(text)
    return {
        "ok": balance is not None,
        "balance": balance,
        "rate": num(USAGE_RATE_RE),
        "assignments": int(active.group(1)) if active else None,
    }


SESSION_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(\S+)\s*(.*)$")


def hardware_key(hardware: str) -> Optional[str]:
    norm = (hardware or "").upper().replace("-", "").replace(" ", "")
    for key in ACCELERATORS:
        if norm == key.upper():
            return key
    return None


def describe_hardware(hardware: str) -> dict[str, str]:
    key = hardware_key(hardware)
    if key:
        acc = ACCELERATORS[key]
        return {"key": key, "label": acc["label"], "memory": acc["memory"], "spec": acc["spec"]}
    norm = (hardware or "").upper()
    if norm in OTHER_HARDWARE:
        label, mem, spec = OTHER_HARDWARE[norm]
        return {"key": norm.lower(), "label": label, "memory": mem, "spec": spec}
    return {"key": norm.lower() or "unknown", "label": hardware or "Unknown", "memory": "—", "spec": "—"}


def parse_sessions(text: str) -> list[dict[str, Any]]:
    """Parse ``colab sessions`` (``[name] endpoint | Hardware: X | Shape: Y | Variant: Z``)."""
    out: list[dict[str, Any]] = []
    for raw in ANSI_RE.sub("", text or "").splitlines():
        line = raw.strip()
        m = SESSION_LINE_RE.match(line)
        if not m or m.group(1).lower() == "colab":
            continue
        fields: dict[str, str] = {}
        for part in m.group(3).split("|"):
            if ":" in part:
                k, v = part.split(":", 1)
                fields[k.strip().lower()] = v.strip()
        hw = fields.get("hardware", "")
        name = m.group(1).strip()
        out.append({
            "name": name,
            "endpoint": m.group(2),
            "hardware": hw,
            "shape": fields.get("shape", ""),
            "variant": fields.get("variant", ""),
            "status": fields.get("status", ""),
            "orphan": name == "?",
            **{f"hw_{k}": v for k, v in describe_hardware(hw).items()},
        })
    return out


# --------------------------------------------------------------------------------------
# Command builders
# --------------------------------------------------------------------------------------

def normalize_settings(raw: Optional[dict[str, Any]]) -> dict[str, int]:
    s = dict(DEFAULT_SETTINGS)
    for k, v in (raw or {}).items():
        if k in s and v is not None:
            try:
                s[k] = max(1, int(v))
            except (TypeError, ValueError):
                pass
    s["max_wait"] = max(s["max_wait"], s["wait"])
    return s


def order_targets(targets: Iterable[str]) -> list[str]:
    seen = []
    for t in targets:
        t = str(t).lower().replace("-", "")
        if t not in ACCELERATORS:
            raise ValueError(f"unknown accelerator target: {t}")
        if t not in seen:
            seen.append(t)
    return sorted(seen, key=lambda k: ACCELERATORS[k]["rank"])


def build_hunt_command(python: str, targets: list[str], parallel: bool,
                       settings: dict[str, int]) -> tuple[list[str], str, list[str]]:
    """Return ``(argv, mode, targets)``; mode is ``v6e1`` (dedicated hunter) or ``apex``."""
    ordered = order_targets(targets)
    if not ordered:
        raise ValueError("select at least one accelerator")
    if not parallel:
        ordered = ordered[:1] if len(targets) == 1 else [order_targets([targets[0]])[0]]
    common = ["--max-cycles", str(settings["max_cycles"]), "--wait", str(settings["wait"]),
              "--max-wait", str(settings["max_wait"]), "--request-timeout", str(settings["request_timeout"])]
    if ordered == ["v6e1"]:
        cmd = [python, "-u", str(SCRIPTS_DIR / "hunt_tpu_v6e1.py"),
               "--session", ACCELERATORS["v6e1"]["session"], "--tpu", "v6e1", *common]
        return cmd, "v6e1", ordered
    cmd = [python, "-u", str(SCRIPTS_DIR / "hunt_apex.py"), "--targets", ",".join(ordered), *common,
           "--grace-seconds", str(settings["grace_seconds"])]
    return cmd, "apex", ordered


def build_deploy_command(python: str, session: str) -> list[str]:
    return [python, "-u", str(SCRIPTS_DIR / "colab_deploy.py"), "-s", session, "--skip-tests", "--skip-bench"]


def build_serve_command(python: str, session: str, preset: dict[str, Any], port: int = SERVE_PORT) -> list[str]:
    return [python, "-u", str(SCRIPTS_DIR / "colab_serve.py"), "-s", session,
            "--model", preset["model"], "--drafter-dir", preset.get("drafter") or "",
            "--max-model-len", str(preset["max_model_len"]), "--port", str(port)]


def build_tunnel_command(ssh: str, colab: str, session: str, port: int = SERVE_PORT,
                         key_path: Optional[Path] = None) -> list[str]:
    # A bare `colab` keeps ProxyCommand tokenization trivial when it is on PATH.
    colab_cmd = "colab" if shutil.which("colab", path=scrubbed_path()) else colab.replace("\\", "/")
    if " " in colab_cmd:
        colab_cmd = f'"{colab_cmd}"'
    key = key_path if key_path is not None else Path.home() / ".ssh" / "id_ed25519"
    cmd = [ssh,
           "-o", f"ProxyCommand={colab_cmd} ssh --proxy-mode -s {session}",
           "-o", "StrictHostKeyChecking=no",
           "-o", f"UserKnownHostsFile={'NUL' if IS_WINDOWS else '/dev/null'}",
           "-o", "ServerAliveInterval=30",
           "-o", "ExitOnForwardFailure=yes"]
    if key and Path(key).is_file():
        cmd += ["-i", str(key)]
    cmd += ["-N", "-L", f"{port}:127.0.0.1:{port}", f"root@{session}"]
    return cmd


# --------------------------------------------------------------------------------------
# Process plumbing
# --------------------------------------------------------------------------------------

class Runner:
    """Indirection over subprocess so tests can inject fakes (never touching live Colab)."""

    def popen(self, cmd: list[str], **kw: Any) -> Any:
        return subprocess.Popen(cmd, **kw)

    def run(self, cmd: list[str], timeout: float = 60, env: Optional[dict[str, str]] = None) -> subprocess.CompletedProcess:
        kw: dict[str, Any] = {}
        if IS_WINDOWS:
            kw["creationflags"] = CREATE_NO_WINDOW
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env=env, stdin=subprocess.DEVNULL, **kw)


class ManagedProcess:
    """A child process in its own group with a line-reader thread and tree-kill stop()."""

    def __init__(self, name: str, cmd: list[str], runner: Runner,
                 on_line: Callable[[str], None], on_exit: Callable[[int, bool], None],
                 env: Optional[dict[str, str]] = None, cwd: Optional[Path] = None) -> None:
        self.name, self.cmd, self.runner = name, cmd, runner
        self.on_line, self.on_exit = on_line, on_exit
        self.env, self.cwd = env, cwd
        self.proc: Any = None
        self.stopped = False
        self.returncode: Optional[int] = None
        self.started_at = 0.0
        self._done = threading.Event()

    @property
    def pid(self) -> Optional[int]:
        return getattr(self.proc, "pid", None)

    def start(self) -> "ManagedProcess":
        kw: dict[str, Any] = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1,
                                  env=self.env, cwd=str(self.cwd) if self.cwd else None)
        if IS_WINDOWS:
            kw["creationflags"] = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        else:
            kw["start_new_session"] = True
        self.started_at = time.time()
        self.proc = self.runner.popen(self.cmd, **kw)
        threading.Thread(target=self._pump, name=f"pump-{self.name}", daemon=True).start()
        return self

    def _pump(self) -> None:
        try:
            for line in iter(self.proc.stdout.readline, ""):
                try:
                    self.on_line(line.rstrip("\r\n"))
                except Exception:  # never let a UI callback kill the reader
                    pass
        except (OSError, ValueError):
            pass
        try:
            rc = self.proc.wait()
        except Exception:
            rc = -1
        self.returncode = rc
        self._done.set()
        try:
            self.on_exit(rc, self.stopped)
        except Exception:
            pass

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def wait(self, timeout: Optional[float] = None) -> Optional[int]:
        self._done.wait(timeout)
        return self.returncode

    def stop(self, timeout: float = 6.0) -> None:
        """Kill the whole process tree (hunter + its `colab new` children)."""
        if self.proc is None:
            return
        self.stopped = True
        if self.proc.poll() is not None:
            return
        if IS_WINDOWS:
            try:
                self.runner.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], timeout=15)
            except Exception:
                pass
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
        try:
            self.proc.wait(timeout=timeout)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def find_external_hunters(runner: Runner, own_pids: Iterable[int] = ()) -> list[dict[str, Any]]:
    """List hunter processes started outside this GUI (read-only — they are never touched)."""
    own = set(p for p in own_pids if p)
    try:
        if IS_WINDOWS:
            ps = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
                  "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
            cp = runner.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=20)
            data = json.loads(cp.stdout or "[]") if (cp.stdout or "").strip() else []
            rows = data if isinstance(data, list) else [data]
            procs = [(int(r.get("ProcessId") or 0), r.get("CommandLine") or "") for r in rows]
        else:
            cp = runner.run(["ps", "-eo", "pid=,args="], timeout=10)
            procs = []
            for ln in (cp.stdout or "").splitlines():
                parts = ln.strip().split(None, 1)
                if len(parts) == 2 and parts[0].isdigit():
                    procs.append((int(parts[0]), parts[1]))
    except Exception:
        return []
    found = []
    for pid, cmdline in procs:
        if pid in own:
            continue
        for script in ("hunt_tpu_v6e1.py", "hunt_apex.py"):
            if script in cmdline:
                found.append({"pid": pid, "script": script, "cmdline": cmdline[:240]})
                break
    return found


def http_health(url: str = f"http://127.0.0.1:{SERVE_PORT}/health", timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (loopback only)
            return 200 <= resp.status < 300
    except Exception:
        return False


# --------------------------------------------------------------------------------------
# Event bus + hunt tracker
# --------------------------------------------------------------------------------------

@dataclass
class Event:
    id: int
    type: str
    data: Any


class EventBus:
    """Thread-safe ring of events; SSE clients read by cursor (supports Last-Event-ID)."""

    def __init__(self, maxlen: int = 2000) -> None:
        self._events: deque[Event] = deque(maxlen=maxlen)
        self._next = 1
        self._lock = threading.Lock()

    def publish(self, type_: str, data: Any) -> int:
        with self._lock:
            ev = Event(self._next, type_, data)
            self._next += 1
            self._events.append(ev)
            return ev.id

    @property
    def latest_id(self) -> int:
        with self._lock:
            return self._next - 1

    def has(self, event_id: int) -> bool:
        """True when every event after ``event_id`` is still buffered (resumable cursor)."""
        with self._lock:
            latest = self._next - 1
            if event_id < 0 or event_id > latest:
                return False
            first = self._events[0].id if self._events else self._next
            return event_id >= first - 1

    def since(self, cursor: int) -> list[Event]:
        with self._lock:
            return [e for e in self._events if e.id > cursor]


@dataclass
class HuntTracker:
    """Mirrors the hunters' backoff so the UI can show `Cycle 14 / 120 · Waiting 24s`."""

    mode: str
    targets: list[str]
    settings: dict[str, int]
    status: str = "running"  # running | locked | exhausted | stopped | failed | idle
    phase: str = "starting"  # starting | requesting | waiting | verifying | done
    cycles: dict[str, int] = field(default_factory=dict)
    waits: dict[str, int] = field(default_factory=dict)
    wait_until: Optional[float] = None
    active_key: Optional[str] = None
    locked_session: Optional[str] = None
    locked_key: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    returncode: Optional[int] = None
    last_http: Optional[str] = None
    max_cycles: int = 0
    exhausted: bool = False

    def __post_init__(self) -> None:
        self.max_cycles = self.settings["max_cycles"]
        for t in self.targets:
            self.waits[t] = self.settings["wait"]

    def _key(self, entry: dict[str, Any]) -> str:
        return entry.get("key") or (self.targets[0] if self.targets else "v6e1")

    def observe(self, entry: dict[str, Any], now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        ev = entry.get("event")
        if not ev:
            return
        key = self._key(entry)
        if ev == "cycle":
            self.cycles[key] = entry["cycle"]
            if entry.get("max_cycles"):
                self.max_cycles = entry["max_cycles"]
            self.active_key, self.phase, self.wait_until = key, "requesting", None
        elif ev in ("fail", "timeout"):
            if entry["tag"] not in ("RETRY", "WARN"):
                self.last_http = entry["tag"]
            cycle = self.cycles.get(key, 1)
            if ev == "timeout" and self.mode == "v6e1":
                delay = 10
            else:
                delay = self.waits.get(key, self.settings["wait"])
                if self.mode == "v6e1":
                    if cycle % 3 == 0:
                        self.waits[key] = min(self.settings["max_wait"], int(delay * 1.15))
                else:
                    self.waits[key] = min(self.settings["max_wait"], int(delay * 1.25) + 1)
            told = re.search(r"next at (\d\d):(\d\d):(\d\d)", entry.get("text", ""))
            if told:  # the hunter says when it goes on
                h, m, s = map(int, told.groups())
                t = time.localtime(now)
                delay = (h * 3600 + m * 60 + s - t.tm_hour * 3600 - t.tm_min * 60 - t.tm_sec) % 86400
            self.phase, self.active_key = "waiting", key
            self.wait_until = now + delay
        elif ev == "http":
            self.last_http = entry["tag"]
        elif ev in ("alloc", "jax_ok"):
            self.phase = "verifying"
            if ev == "alloc":
                self.locked_key = key
        elif ev == "lock":
            self.status, self.phase, self.wait_until = "locked", "done", None
            self.locked_session = entry.get("session")
            self.locked_key = entry.get("key") or self.locked_key or key
        elif ev == "exhausted":
            self.phase, self.exhausted = "done", True

    def finish(self, rc: int, stopped: bool) -> None:
        self.returncode, self.ended_at, self.wait_until = rc, time.time(), None
        self.phase = "done"
        if self.status == "locked":
            return
        if stopped:
            self.status = "stopped"
        elif rc == 0:
            self.status = "locked" if self.locked_session else "done"
        else:
            self.status = "exhausted" if self.exhausted else "failed"

    def snapshot(self) -> dict[str, Any]:
        cycle = max(self.cycles.values()) if self.cycles else 0
        return {
            "status": self.status, "phase": self.phase, "mode": self.mode, "targets": self.targets,
            "cycle": cycle, "cycles": dict(self.cycles), "max_cycles": self.max_cycles,
            "wait_until": self.wait_until, "active_key": self.active_key,
            "locked_session": self.locked_session, "locked_key": self.locked_key,
            "started_at": self.started_at, "ended_at": self.ended_at,
            "returncode": self.returncode, "last_http": self.last_http,
            "progress": (min(1.0, cycle / self.max_cycles) if self.max_cycles else 0.0)
            if self.status != "locked" else 1.0,
        }


IDLE_HUNT = {"status": "idle", "phase": "idle", "mode": None, "targets": [], "cycle": 0, "cycles": {},
             "max_cycles": DEFAULT_SETTINGS["max_cycles"], "wait_until": None, "active_key": None,
             "locked_session": None, "locked_key": None, "started_at": None, "ended_at": None,
             "returncode": None, "last_http": None, "progress": 0.0}


# --------------------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------------------

class Conflict(Exception):
    def __init__(self, detail: Any) -> None:
        super().__init__(str(detail))
        self.detail = detail


class TrillController:
    def __init__(self, runner: Optional[Runner] = None, python: Optional[str] = None,
                 colab: Optional[str] = None, ssh: Optional[str] = None,
                 poll_interval: Optional[float] = 30.0,
                 health_probe: Optional[Callable[[], bool]] = None,
                 detect_external: bool = True) -> None:
        self.runner = runner or Runner()
        self.python = python or resolve_system_python()
        self.colab = colab or resolve_colab()
        self.ssh = ssh or resolve_ssh()
        self.poll_interval = poll_interval
        self.health_probe = health_probe or http_health
        self.detect_external = detect_external
        self.bus = EventBus()
        self.logs: deque[dict[str, Any]] = deque(maxlen=600)
        self._lock = threading.RLock()
        self._log_seq = 0
        self.hunt_proc: Optional[ManagedProcess] = None
        self.tracker: Optional[HuntTracker] = None
        self.usage: dict[str, Any] = {"ok": False, "balance": None, "rate": None, "assignments": None,
                                      "updated_at": None, "error": None}
        self.sessions: list[dict[str, Any]] = []
        self.sessions_updated_at: Optional[float] = None
        self.sessions_error: Optional[str] = None
        self.refreshing = False
        self._refresh_lock = threading.Lock()
        self.serve: dict[str, Any] = {"phase": "idle", "session": None, "preset": None, "error": None,
                                      "endpoint": f"127.0.0.1:{SERVE_PORT}", "live": False, "tunnel": False}
        self.deploy_proc: Optional[ManagedProcess] = None
        self.serve_proc: Optional[ManagedProcess] = None
        self.tunnel_proc: Optional[ManagedProcess] = None
        self._serve_cancel = threading.Event()
        self._stop = threading.Event()
        self._poller: Optional[threading.Thread] = None
        self.session_action: Optional[str] = None

    # ---- events -------------------------------------------------------------------
    def log(self, text: str, source: str = "system", tag: Optional[str] = None,
            level: Optional[str] = None) -> dict[str, Any]:
        entry = parse_log_line(text, source) or {"ts": time.strftime("%H:%M:%S"), "t": time.time(),
                                                  "source": source, "text": text, "tag": "SYS",
                                                  "level": "info", "event": None, "key": None}
        if tag:
            entry["tag"] = tag
        if level:
            entry["level"] = level
        return self._push_log(entry)

    def _push_log(self, entry: dict[str, Any], with_hunt: bool = False) -> dict[str, Any]:
        with self._lock:
            self._log_seq += 1
            entry["id"] = self._log_seq
            self.logs.append(entry)
            payload: dict[str, Any] = {"entry": entry}
            if with_hunt:
                payload["hunt"] = self.hunt_snapshot()
        self.bus.publish("log", payload)
        return entry

    def emit_state(self) -> None:
        self.bus.publish("state", self.snapshot())

    def hunt_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = self.tracker.snapshot() if self.tracker else dict(IDLE_HUNT)
            snap["running"] = bool(self.hunt_proc and self.hunt_proc.alive())
            return snap

    def snapshot(self, include_logs: bool = False) -> dict[str, Any]:
        with self._lock:
            data = {
                "app": APP_ID,
                "server_time": time.time(),
                "hunt": self.hunt_snapshot(),
                "usage": dict(self.usage),
                "sessions": list(self.sessions),
                "sessions_updated_at": self.sessions_updated_at,
                "sessions_error": self.sessions_error,
                "refreshing": self.refreshing,
                "serve": dict(self.serve),
                "session_action": self.session_action,
                "accelerators": {k: ACCELERATORS[k] for k in UI_ORDER},
                "accelerator_order": UI_ORDER,
                "presets": MODEL_PRESETS,
                "defaults": DEFAULT_SETTINGS,
                "telemetry_url": f"http://127.0.0.1:{SERVE_PORT}/dashboard",
                "tools": {"python": self.python, "colab": self.colab, "ssh": self.ssh},
            }
            if include_logs:
                data["logs"] = list(self.logs)
            return data

    # ---- hunting ------------------------------------------------------------------
    def start_hunt(self, targets: list[str], parallel: bool, settings: Optional[dict[str, Any]] = None,
                   force: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.hunt_proc and self.hunt_proc.alive():
                raise Conflict({"code": "hunt_running", "message": "A hunt is already running."})
        s = normalize_settings(settings)
        cmd, mode, ordered = build_hunt_command(self.python, targets, parallel, s)
        if self.detect_external and not force:
            external = find_external_hunters(self.runner, [self.hunt_proc.pid] if self.hunt_proc else [])
            if external:
                raise Conflict({"code": "external_hunter",
                                "message": f"Another hunter is already running (PID {external[0]['pid']}). "
                                           "It will be left untouched.",
                                "processes": external})
        with self._lock:
            self.tracker = HuntTracker(mode=mode, targets=ordered, settings=s)
            label = " + ".join(ACCELERATORS[t]["label"] for t in ordered)
            script = "hunt_tpu_v6e1.py" if mode == "v6e1" else "hunt_apex.py"
            self.log(f"Starting {script} · {label} · {s['max_cycles']} cycles", tag="INIT")
            proc = ManagedProcess("hunt", cmd, self.runner, self._on_hunt_line, self._on_hunt_exit,
                                  env=child_env(), cwd=ROOT_DIR)
            self.hunt_proc = proc
            try:
                proc.start()
            except Exception as exc:
                self.hunt_proc = None
                self.tracker.finish(-1, False)
                self.log(f"Failed to launch hunter: {exc}", tag="ERR", level="error")
                self.emit_state()
                raise
        self.emit_state()
        return self.hunt_snapshot()

    def _on_hunt_line(self, line: str) -> None:
        entry = parse_log_line(line, "hunt")
        if entry is None:
            return
        with self._lock:
            if self.tracker:
                self.tracker.observe(entry)
        self._push_log(entry, with_hunt=True)
        if entry.get("event") == "lock":
            threading.Thread(target=self.refresh_status, daemon=True).start()

    def _on_hunt_exit(self, rc: int, stopped: bool) -> None:
        with self._lock:
            if self.tracker:
                self.tracker.finish(rc, stopped)
            status = self.tracker.status if self.tracker else "idle"
        if stopped:
            self.log("Hunt stopped · process tree terminated", tag="SYS", level="muted")
        elif status == "locked":
            sess = self.tracker.locked_session if self.tracker else None
            self.log(f"Locked · {sess or 'session'} ready", tag="OK", level="ok")
        elif status == "exhausted":
            self.log(f"No capacity after {self.tracker.max_cycles if self.tracker else '?'} cycles", tag="WARN", level="warn")
        else:
            self.log(f"Hunter exited (rc {rc})", tag="ERR" if rc else "SYS", level="error" if rc else "info")
        self.emit_state()
        if not self._stop.is_set():
            threading.Thread(target=self.refresh_status, daemon=True).start()

    def stop_hunt(self) -> dict[str, Any]:
        proc = self.hunt_proc
        if not proc or not proc.alive():
            raise Conflict({"code": "not_running", "message": "No hunt is running."})
        self.log("Stopping hunter…", tag="SYS", level="muted")
        proc.stop()
        proc.wait(timeout=8)
        self.emit_state()
        return self.hunt_snapshot()

    # ---- status polling -----------------------------------------------------------
    def refresh_status(self) -> dict[str, Any]:
        if not self._refresh_lock.acquire(blocking=False):
            # A refresh is already in flight: wait for its result instead of returning stale data.
            with self._refresh_lock:
                return self.snapshot()
        try:
            return self._refresh_status()
        finally:
            self._refresh_lock.release()

    def _refresh_status(self) -> dict[str, Any]:
        with self._lock:
            self.refreshing = True
        self.emit_state()
        results: dict[str, Any] = {}

        def run(name: str, args: list[str]) -> None:
            try:
                cp = self.runner.run([self.colab, *args], timeout=45, env=child_env())
                results[name] = (cp.returncode, (cp.stdout or "") + (cp.stderr or ""))
            except Exception as exc:
                results[name] = (-1, f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=run, args=("usage", ["usage"]), daemon=True),
                   threading.Thread(target=run, args=("sessions", ["sessions"]), daemon=True)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=60)
        now = time.time()
        with self._lock:
            rc, out = results.get("usage", (-1, "timeout"))
            usage = parse_usage(out)
            if usage["ok"]:
                self.usage = {**usage, "updated_at": now, "error": None}
            else:
                self.usage = {**self.usage, "ok": False, "error": (out.strip().splitlines() or ["unavailable"])[-1][:160]}
            rc, out = results.get("sessions", (-1, "timeout"))
            if rc == 0:
                self.sessions = parse_sessions(out)
                self.sessions_error = None
            else:
                self.sessions_error = (out.strip().splitlines() or ["unavailable"])[-1][:160]
            self.sessions_updated_at = now
            self.refreshing = False
        self.emit_state()
        return self.snapshot()

    def _probe_endpoint(self) -> None:
        live = bool(self.health_probe())
        with self._lock:
            changed = live != self.serve.get("live")
            self.serve["live"] = live
            if live and self.serve["phase"] == "launching":
                self.serve["phase"] = "serving"
                changed = True
        if changed:
            if live:
                self.log(f"Endpoint live · http://127.0.0.1:{SERVE_PORT}/v1", tag="OK", level="ok")
            self.emit_state()

    def start_poller(self) -> None:
        if self.poll_interval is None or self._poller:
            return

        def loop() -> None:
            next_refresh = 0.0
            while not self._stop.is_set():
                now = time.time()
                if now >= next_refresh:
                    try:
                        self.refresh_status()
                    except Exception:
                        pass
                    next_refresh = time.time() + float(self.poll_interval or 30)
                try:
                    self._probe_endpoint()
                except Exception:
                    pass
                self._stop.wait(5.0)

        self._poller = threading.Thread(target=loop, name="trill-poller", daemon=True)
        self._poller.start()

    # ---- sessions -----------------------------------------------------------------
    def stop_session(self, session: str) -> dict[str, Any]:
        if not session or session == "?":
            raise ValueError("a named session is required")
        with self._lock:
            if self.session_action:
                raise Conflict({"code": "busy", "message": "A session action is already in progress."})
            self.session_action = f"stopping:{session}"
        if self.serve.get("session") == session and self.serve["phase"] != "idle":
            self.stop_serve()
        self.emit_state()
        self.log(f"colab stop -s {session}", tag="SYS")
        try:
            cp = self.runner.run([self.colab, "stop", "-s", session], timeout=90, env=child_env())
            out = ((cp.stdout or "") + (cp.stderr or "")).strip()
            for ln in out.splitlines()[-4:]:
                self.log(ln, tag="SYS", level="muted")
            ok = cp.returncode == 0
            self.log(f"Session {session} stopped" if ok else f"colab stop failed (rc {cp.returncode})",
                     tag="OK" if ok else "ERR", level="ok" if ok else "error")
        finally:
            with self._lock:
                self.session_action = None
        return self.refresh_status()

    # ---- deploy & serve -----------------------------------------------------------
    def start_serve(self, session: str, preset_id: str, skip_deploy: bool = False) -> dict[str, Any]:
        if not session or session == "?":
            raise ValueError("an adopted, named session is required")
        preset = PRESETS_BY_ID.get(preset_id)
        if not preset:
            raise ValueError(f"unknown model preset: {preset_id}")
        with self._lock:
            if self.serve["phase"] not in ("idle", "failed", "stopped"):
                raise Conflict({"code": "serve_running", "message": "Deploy & Serve is already active."})
            self._serve_cancel.clear()
            self.serve.update(phase="deploying" if not skip_deploy else "launching", session=session,
                              preset=preset_id, error=None, live=False, tunnel=False)
        self.emit_state()
        threading.Thread(target=self._serve_pipeline, args=(session, preset, skip_deploy),
                         name="serve-pipeline", daemon=True).start()
        return dict(self.serve)

    def _spawn(self, name: str, cmd: list[str], source: str,
               on_exit: Optional[Callable[[int, bool], None]] = None) -> ManagedProcess:
        def on_line(line: str) -> None:
            entry = parse_log_line(line, source)
            if entry:
                self._push_log(entry)

        return ManagedProcess(name, cmd, self.runner, on_line, on_exit or (lambda rc, st: None),
                              env=child_env(), cwd=ROOT_DIR).start()

    def _serve_fail(self, msg: str) -> None:
        with self._lock:
            self.serve.update(phase="failed", error=msg, live=False)
        self.log(msg, tag="ERR", level="error")
        self.emit_state()

    def _serve_pipeline(self, session: str, preset: dict[str, Any], skip_deploy: bool) -> None:
        if not skip_deploy:
            self.log(f"Deploying trill-engine → {session}", tag="DEPLOY")
            self.deploy_proc = self._spawn("deploy", build_deploy_command(self.python, session), "deploy")
            rc = self.deploy_proc.wait()
            if self._serve_cancel.is_set():
                return
            if rc != 0:
                self._serve_fail(f"Deploy failed (rc {rc})")
                return
            self.log("Deploy complete", tag="DEPLOY", level="ok")
        with self._lock:
            self.serve["phase"] = "launching"
        self.emit_state()
        self.log(f"trill serve --turbo · {preset['label']}", tag="SERVE")

        def serve_exit(rc: int, stopped: bool) -> None:
            if stopped or self._serve_cancel.is_set():
                return
            self._serve_fail(f"Remote server exited (rc {rc})")
            self._kill_serve_procs()

        self.serve_proc = self._spawn("serve", build_serve_command(self.python, session, preset), "serve", serve_exit)
        self._start_tunnel(session, attempt=1)

    def _start_tunnel(self, session: str, attempt: int) -> None:
        if self._serve_cancel.is_set():
            return
        self.log(f"OpenSSH --proxy-mode tunnel :{SERVE_PORT} → {session}" + (f" (retry {attempt - 1})" if attempt > 1 else ""),
                 tag="TUNNEL")

        def tunnel_exit(rc: int, stopped: bool) -> None:
            with self._lock:
                self.serve["tunnel"] = False
            if stopped or self._serve_cancel.is_set():
                return
            if attempt < 4:
                self.log(f"Tunnel dropped (rc {rc}) · reconnecting in 5s", tag="TUNNEL", level="warn")
                self.emit_state()
                if not self._serve_cancel.wait(5):
                    self._start_tunnel(session, attempt + 1)
            else:
                self._serve_fail("Tunnel failed repeatedly")

        self.tunnel_proc = self._spawn("tunnel", build_tunnel_command(self.ssh, self.colab, session), "tunnel", tunnel_exit)
        with self._lock:
            self.serve["tunnel"] = True
        self.emit_state()

    def _kill_serve_procs(self) -> None:
        for proc in (self.tunnel_proc, self.serve_proc, self.deploy_proc):
            if proc and proc.alive():
                proc.stop()

    def stop_serve(self) -> dict[str, Any]:
        self._serve_cancel.set()
        self._kill_serve_procs()
        with self._lock:
            was = self.serve["phase"]
            self.serve.update(phase="idle", live=False, tunnel=False, error=None)
        if was != "idle":
            self.log("Serving stopped · tunnel closed", tag="TUNNEL", level="muted")
        self.emit_state()
        return dict(self.serve)

    def clear_logs(self) -> None:
        with self._lock:
            self.logs.clear()
        self.bus.publish("clear", {})

    # ---- lifecycle ----------------------------------------------------------------
    def owned_processes(self) -> list[ManagedProcess]:
        return [p for p in (self.hunt_proc, self.deploy_proc, self.serve_proc, self.tunnel_proc) if p]

    def shutdown(self) -> None:
        """Stop the poller and every process tree *this GUI* spawned. Nothing else."""
        if self._stop.is_set():
            return
        self._stop.set()
        self._serve_cancel.set()
        for proc in self.owned_processes():
            try:
                if proc.alive():
                    proc.stop(timeout=4)
            except Exception:
                pass


# --------------------------------------------------------------------------------------
# FastAPI app
# --------------------------------------------------------------------------------------

def sse_format(event_type: str, data: Any, event_id: Optional[int] = None) -> str:
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event_type}\ndata: {json.dumps(data, separators=(',', ':'), default=str)}\n\n"


async def sse_stream(controller: TrillController, last_id: Optional[int],
                     is_disconnected: Callable[[], Awaitable[bool]], follow: bool = True,
                     heartbeat: float = 15.0, poll: float = 0.2) -> AsyncIterator[str]:
    bus = controller.bus
    yield "retry: 1500\n\n"
    if last_id is None or not bus.has(last_id):
        cursor = bus.latest_id
        yield sse_format("snapshot", controller.snapshot(include_logs=True), cursor)
    else:
        cursor = last_id
    if not follow:
        return
    last_beat = time.monotonic()
    while True:
        if await is_disconnected():
            break
        events = bus.since(cursor)
        for ev in events:
            cursor = ev.id
            yield sse_format(ev.type, ev.data, ev.id)
        if events:
            last_beat = time.monotonic()
        else:
            if time.monotonic() - last_beat >= heartbeat:
                last_beat = time.monotonic()
                yield ": ping\n\n"
            await asyncio.sleep(poll)


class HuntStart(BaseModel):
    targets: list[str] = ["v6e1"]
    parallel: bool = False
    settings: dict[str, Any] = {}
    force: bool = False


class SessionReq(BaseModel):
    session: str


class ServeReq(BaseModel):
    session: str
    preset: str = "muse"
    skip_deploy: bool = False


def create_app(controller: Optional[TrillController] = None) -> FastAPI:
    ctrl = controller or TrillController()

    @asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        ctrl.start_poller()
        try:
            yield
        finally:
            ctrl.shutdown()

    app = FastAPI(title="TrillEngine Hunt", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.controller = ctrl

    def conflict(exc: Conflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": exc.detail})

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> Any:
        return FileResponse(ASSETS_DIR / "index.html", media_type="text/html",
                            headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Any:
        return FileResponse(ASSETS_DIR / "trill_emblem.jpg", media_type="image/jpeg")

    @app.get("/assets/{name}", include_in_schema=False)
    def asset(name: str) -> Any:
        target = (ASSETS_DIR / name).resolve()
        if target.parent != ASSETS_DIR.resolve() or not target.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(target, headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/ping")
    def ping() -> dict[str, Any]:
        return {"app": APP_ID, "ok": True}

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return ctrl.snapshot(include_logs=True)

    @app.get("/api/events")
    async def events(request: Request, follow: bool = True) -> Any:
        raw = request.headers.get("last-event-id")
        last_id = int(raw) if raw and raw.isdigit() else None
        return StreamingResponse(sse_stream(ctrl, last_id, request.is_disconnected, follow=follow),
                                 media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/hunt/start")
    def hunt_start(req: HuntStart) -> Any:
        try:
            return ctrl.start_hunt(req.targets, req.parallel, req.settings, req.force)
        except Conflict as exc:
            return conflict(exc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/hunt/stop")
    def hunt_stop() -> Any:
        try:
            return ctrl.stop_hunt()
        except Conflict as exc:
            return conflict(exc)

    @app.post("/api/refresh")
    def refresh() -> Any:
        return ctrl.refresh_status()

    @app.post("/api/session/stop")
    def session_stop(req: SessionReq) -> Any:
        try:
            return ctrl.stop_session(req.session)
        except Conflict as exc:
            return conflict(exc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/serve/start")
    def serve_start(req: ServeReq) -> Any:
        try:
            return ctrl.start_serve(req.session, req.preset, req.skip_deploy)
        except Conflict as exc:
            return conflict(exc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/serve/stop")
    def serve_stop() -> Any:
        return ctrl.stop_serve()

    @app.post("/api/logs/clear")
    def logs_clear() -> dict[str, bool]:
        ctrl.clear_logs()
        return {"ok": True}

    return app


# --------------------------------------------------------------------------------------
# Desktop launcher
# --------------------------------------------------------------------------------------

def port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def pick_port(preferred: int, host: str = "127.0.0.1", span: int = 20) -> int:
    for port in range(preferred, preferred + span):
        if port_free(port, host):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def existing_instance(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=1.0) as resp:  # noqa: S310
            return json.loads(resp.read().decode()).get("app") == APP_ID
    except Exception:
        return False


def find_app_browser() -> Optional[str]:
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    if local:
        candidates.append(Path(local) / "Google" / "Chrome" / "Application" / "chrome.exe")
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    for name in ("msedge", "google-chrome", "chromium", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def build_browser_command(browser: str, url: str, profile_dir: Optional[Path] = None) -> list[str]:
    cmd = [browser, f"--app={url}", f"--window-size={WINDOW_SIZE[0]},{WINDOW_SIZE[1]}",
           "--no-first-run", "--no-default-browser-check"]
    if profile_dir is not None:
        cmd.append(f"--user-data-dir={profile_dir}")
    return cmd


def app_profile_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache")
    return base / "TrillEngine" / "gui-profile"


def open_app_window(url: str, on_closed: Optional[Callable[[], None]] = None) -> None:
    """Open a chromeless app window; fall back to the default browser."""
    browser = find_app_browser()
    if not browser:
        webbrowser.open(url)
        return
    profile = app_profile_dir()
    try:
        profile.mkdir(parents=True, exist_ok=True)
        kw: dict[str, Any] = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        proc = subprocess.Popen(build_browser_command(browser, url, profile), **kw)
    except OSError:
        webbrowser.open(url)
        return
    if on_closed is None:
        return

    def watch() -> None:
        t0 = time.time()
        proc.wait()
        # A near-instant exit means the window was handed to an existing browser process.
        if time.time() - t0 > 5:
            on_closed()

    threading.Thread(target=watch, daemon=True).start()


def _redirect_stdio_if_windowless() -> None:
    if sys.stdout is not None and sys.stderr is not None:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(errors="replace")  # cp1252 consoles must never crash us
            except (AttributeError, ValueError):
                pass
        return
    log_dir = app_profile_dir().parent
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = open(log_dir / "trill_gui.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stdout = sys.stdout or fh
    sys.stderr = sys.stderr or fh


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="TrillEngine Hunt desktop GUI")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default {DEFAULT_PORT}; auto-picks if busy)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true", help="Do not open an app window")
    ap.add_argument("--poll", type=float, default=30.0, help="Colab usage/sessions poll interval (s)")
    args = ap.parse_args(argv)
    _redirect_stdio_if_windowless()

    if not port_free(args.port, args.host) and existing_instance(args.port):
        url = f"http://127.0.0.1:{args.port}"
        print(f"[trill-gui] Already running at {url}", flush=True)
        if not args.no_browser:
            open_app_window(url)
        return 0
    port = pick_port(args.port, args.host)
    url = f"http://127.0.0.1:{port}"

    import uvicorn

    controller = TrillController(poll_interval=args.poll)
    app = create_app(controller)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=port, log_level="warning",
                                           access_log=False))
    atexit.register(controller.shutdown)

    def launch_when_ready() -> None:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        print(f"[trill-gui] TrillEngine Hunt -> {url}", flush=True)
        print(f"[trill-gui] python={controller.python}  colab={controller.colab}", flush=True)
        if not args.no_browser:
            open_app_window(url, on_closed=lambda: setattr(server, "should_exit", True))

    threading.Thread(target=launch_when_ready, daemon=True).start()
    try:
        server.run()
    finally:
        controller.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
