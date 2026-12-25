"""Tests for scripts/trill_gui.py — the TrillEngine Hunt desktop GUI.

Every subprocess is faked: nothing here runs `colab new`, `colab stop`, taskkill or a real
hunter, and no live Colab session is touched.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import trill_gui as g  # noqa: E402

USAGE_TXT = "Current balance: 594.43 compute units\nUsage rate: 12.40/hr\nActive assignments: 1\n"
SESSIONS_TXT = (
    "[tpu-v6e1] gpu-tpu-v6e1-s-abc123 | Hardware: V6E1 | Shape: STANDARD | Variant: TPU\n"
    "[?] gpu-g4-s-zzz | Hardware: G4 | Shape: HIGHMEM | Variant: GPU\n"
)
PY = r"C:\Python314\python.exe"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeStdout:
    def __init__(self) -> None:
        self.q: "queue.Queue[str]" = queue.Queue()

    def readline(self) -> str:
        return self.q.get(timeout=10)

    def close(self) -> None:
        pass


class FakeProc:
    _next_pid = 41000

    def __init__(self, cmd: list[str], lines=(), rc: int = 0, block: bool = False) -> None:
        FakeProc._next_pid += 1
        self.pid = FakeProc._next_pid
        self.args = cmd
        self.stdout = FakeStdout()
        self.returncode: int | None = None
        self.killed = False
        self._done = threading.Event()
        for ln in lines:
            self.stdout.q.put(ln + "\n")
        if not block:
            self._finish(rc)

    def emit(self, line: str) -> None:
        self.stdout.q.put(line + "\n")

    def _finish(self, rc: int) -> None:
        if self._done.is_set():
            return
        self.returncode = rc
        self._done.set()
        self.stdout.q.put("")

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode  # type: ignore[return-value]

    def terminate(self) -> None:
        self.killed = True
        self._finish(-15)

    def kill(self) -> None:
        self.killed = True
        self._finish(-9)


class FakeRunner(g.Runner):
    def __init__(self, scripts: dict[str, dict[str, Any]] | None = None,
                 external: list[dict[str, Any]] | None = None,
                 usage: str = USAGE_TXT, sessions: str = SESSIONS_TXT) -> None:
        self.scripts = scripts or {}
        self.external = external or []
        self.usage, self.sessions = usage, sessions
        self.popen_calls: list[tuple[list[str], dict[str, Any]]] = []
        self.run_calls: list[list[str]] = []
        self.procs: list[FakeProc] = []
        self._lock = threading.Lock()

    def popen(self, cmd, **kw):
        joined = " ".join(map(str, cmd))
        assert "colab new" not in joined and " stop " not in f" {joined} "
        spec = next((v for k, v in self.scripts.items() if k in joined), {"block": True})
        proc = FakeProc(list(map(str, cmd)), spec.get("lines", ()), spec.get("rc", 0), spec.get("block", False))
        with self._lock:
            self.popen_calls.append((list(map(str, cmd)), kw))
            self.procs.append(proc)
        return proc

    def run(self, cmd, timeout=60, env=None):
        cmd = [str(c) for c in cmd]
        with self._lock:
            self.run_calls.append(cmd)
        name = Path(cmd[0]).name.lower()
        cp = lambda out, rc=0: subprocess.CompletedProcess(cmd, rc, out, "")  # noqa: E731
        if name.startswith("taskkill"):
            pid = int(cmd[cmd.index("/PID") + 1])
            for p in self.procs:
                if p.pid == pid:
                    p.kill()
            return cp("SUCCESS")
        if name.startswith("powershell"):
            return cp(json.dumps(self.external))
        if cmd[1:] == ["usage"]:
            return cp(self.usage)
        if cmd[1:] == ["sessions"]:
            return cp(self.sessions)
        if cmd[1:2] == ["stop"]:
            return cp(f"[colab] Session {cmd[-1]} stopped.")
        raise AssertionError(f"unexpected command: {cmd}")


def wait_for(pred: Callable[[], bool], timeout: float = 5.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


@pytest.fixture(autouse=True)
def windows_semantics(monkeypatch):
    """Force the taskkill code path so stop() always goes through the (fake) runner."""
    monkeypatch.setattr(g, "IS_WINDOWS", True)


@pytest.fixture
def make_ctrl():
    made: list[g.TrillController] = []

    def _make(runner: FakeRunner | None = None, **kw) -> g.TrillController:
        ctrl = g.TrillController(runner=runner or FakeRunner(), python=PY, colab="colab", ssh="ssh",
                                 poll_interval=None, health_probe=lambda: False, **kw)
        made.append(ctrl)
        return ctrl

    yield _make
    for c in made:
        c.shutdown()


@pytest.fixture
def client_for():
    clients: list[TestClient] = []

    def _client(ctrl: g.TrillController) -> TestClient:
        c = TestClient(g.create_app(ctrl))
        c.__enter__()
        clients.append(c)
        return c

    yield _client
    for c in clients:
        c.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# Static routes & state
# ---------------------------------------------------------------------------

def test_index_served(make_ctrl, client_for):
    client = client_for(make_ctrl())
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    body = r.text
    assert "TrillEngine" in body
    assert "/assets/trill_emblem.jpg" in body
    assert "EventSource" in body and "/api/events" in body
    for label in ("Live Activity", "Session Status", "Deploy &amp; Serve :8000", "Start Hunt", "Parallel"):
        assert label in body


def test_emblem_asset_and_favicon(make_ctrl, client_for):
    client = client_for(make_ctrl())
    r = client.get("/assets/trill_emblem.jpg")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"
    assert client.get("/favicon.ico").status_code == 200


def test_asset_traversal_and_missing_rejected(make_ctrl, client_for):
    client = client_for(make_ctrl())
    assert client.get("/assets/..%2Ftrill_gui.py").status_code == 404
    assert client.get("/assets/nope.png").status_code == 404


def test_state_endpoint_idle(make_ctrl, client_for):
    client = client_for(make_ctrl())
    st = client.get("/api/state").json()
    assert st["app"] == "trill-gui"
    assert st["hunt"]["status"] == "idle" and st["hunt"]["running"] is False
    assert st["accelerator_order"] == ["v6e1", "v5e1", "g4", "a100"]
    assert st["accelerators"]["v6e1"]["label"] == "TPU v6e-1"
    labels = [p["label"] for p in st["presets"]]
    assert labels == ["Muse Glimmer 1.5 (30B INT4 · 512K)", "Qwen4-35B-A3B + DFlash-2", "Mistral 5 Nano (95B-A7B)"]
    assert st["serve"]["phase"] == "idle"
    assert st["logs"] == []
    assert client.get("/api/ping").json() == {"app": "trill-gui", "ok": True}


def test_refresh_parses_usage_and_sessions(make_ctrl, client_for):
    ctrl = make_ctrl()
    client = client_for(ctrl)
    st = client.post("/api/refresh").json()
    assert st["usage"]["balance"] == pytest.approx(594.43)
    assert st["usage"]["rate"] == pytest.approx(12.4)
    assert st["usage"]["ok"] is True
    assert [s["name"] for s in st["sessions"]] == ["tpu-v6e1", "?"]
    assert st["sessions"][0]["hw_label"] == "TPU v6e-1"
    assert ["colab", "usage"] in ctrl.runner.run_calls and ["colab", "sessions"] in ctrl.runner.run_calls


def test_refresh_failure_keeps_last_balance(make_ctrl):
    runner = FakeRunner()
    ctrl = make_ctrl(runner)
    ctrl.refresh_status()
    runner.usage = "[colab] Error: network unreachable"
    st = ctrl.refresh_status()
    assert st["usage"]["balance"] == pytest.approx(594.43)
    assert st["usage"]["ok"] is False and "network unreachable" in st["usage"]["error"]


# ---------------------------------------------------------------------------
# Hunt start / stop (mocked subprocesses)
# ---------------------------------------------------------------------------

def test_hunt_start_v6e1_stream_and_stop(make_ctrl, client_for, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", r"C:\venv")
    runner = FakeRunner(scripts={"hunt_tpu_v6e1.py": {"block": True}})
    ctrl = make_ctrl(runner)
    client = client_for(ctrl)

    r = client.post("/api/hunt/start", json={"targets": ["v6e1"], "settings": {"max_cycles": 120, "wait": 30}})
    assert r.status_code == 200, r.text
    assert r.json()["running"] is True

    cmd, kw = runner.popen_calls[0]
    assert cmd[0] == PY
    assert cmd[2].endswith("hunt_tpu_v6e1.py")
    assert cmd[cmd.index("--max-cycles") + 1] == "120" and cmd[cmd.index("--wait") + 1] == "30"
    assert cmd[cmd.index("--session") + 1] == "tpu-v6e1"
    assert kw["creationflags"] & g.CREATE_NEW_PROCESS_GROUP
    assert "VIRTUAL_ENV" not in kw["env"] and kw["env"]["PYTHONUNBUFFERED"] == "1"

    proc = runner.procs[0]
    proc.emit("[14:32:01] Cycle 14/120: trying --tpu v6e1 (session=tpu-v6e1)...")
    wait_for(lambda: ctrl.hunt_snapshot()["cycle"] == 14)
    proc.emit("[14:32:40]   v6e1: HTTP 503 Service Unavailable")
    wait_for(lambda: ctrl.hunt_snapshot()["phase"] == "waiting")

    st = client.get("/api/state").json()
    h = st["hunt"]
    assert h["running"] and h["cycle"] == 14 and h["max_cycles"] == 120
    assert h["last_http"] == "503" and h["wait_until"] > time.time() + 20
    assert h["progress"] == pytest.approx(14 / 120)
    assert [e["tag"] for e in st["logs"]][-2:] == ["HUNT", "503"]

    assert client.post("/api/hunt/start", json={"targets": ["v6e1"]}).status_code == 409

    r = client.post("/api/hunt/stop")
    assert r.status_code == 200
    kills = [c for c in runner.run_calls if Path(c[0]).name.lower().startswith("taskkill")]
    assert kills == [["taskkill", "/PID", str(proc.pid), "/T", "/F"]]
    wait_for(lambda: ctrl.hunt_snapshot()["status"] == "stopped")
    assert ctrl.hunt_snapshot()["running"] is False
    assert client.post("/api/hunt/stop").status_code == 409


def test_hunt_parallel_apex_locks_winner(make_ctrl, client_for):
    lines = [
        "[10:00:00] APEX HUNT START: targets=['v6e1', 'g4'], max_cycles=40, grace=25s",
        "[10:00:01]   [v6e1] Cycle 1/40: colab new --tpu v6e1 -s tpu-v6e1",
        "[10:00:01]   [g4] Cycle 1/40: colab new --gpu G4 -s gpu-g4",
        "[10:00:05]   [v6e1] failed rc=1 (4.0s): HTTP 502 Bad Gateway",
        "[10:00:09]   [g4] >>> ALLOCATED in 8.0s! (ok)",
        '[10:00:40] APEX_LOCKED {"winner_key": "g4", "winner_session": "gpu-g4", "stopped_losers": []}',
    ]
    runner = FakeRunner(scripts={"hunt_apex.py": {"lines": lines, "rc": 0}})
    ctrl = make_ctrl(runner)
    client = client_for(ctrl)
    r = client.post("/api/hunt/start", json={"targets": ["g4", "v6e1"], "parallel": True})
    assert r.status_code == 200, r.text
    cmd, _ = runner.popen_calls[0]
    assert cmd[2].endswith("hunt_apex.py")
    assert cmd[cmd.index("--targets") + 1] == "v6e1,g4"  # priority order
    assert "--grace-seconds" in cmd
    wait_for(lambda: ctrl.hunt_snapshot()["status"] == "locked")
    h = ctrl.hunt_snapshot()
    assert h["locked_session"] == "gpu-g4" and h["locked_key"] == "g4" and h["progress"] == 1.0
    wait_for(lambda: ctrl.usage.get("balance") is not None)  # lock triggers a status refresh
    tags = [e["tag"] for e in ctrl.logs]
    assert "INIT" in tags and "502" in tags and tags.count("OK") >= 2


def test_hunt_single_non_v6e1_uses_apex(make_ctrl, client_for):
    runner = FakeRunner(scripts={"hunt_apex.py": {"lines": [], "rc": 1}})
    ctrl = make_ctrl(runner)
    client = client_for(ctrl)
    assert client.post("/api/hunt/start", json={"targets": ["a100"]}).status_code == 200
    cmd, _ = runner.popen_calls[0]
    assert cmd[2].endswith("hunt_apex.py") and cmd[cmd.index("--targets") + 1] == "a100"
    wait_for(lambda: ctrl.hunt_snapshot()["status"] == "failed")


def test_hunt_exhausted_status(make_ctrl):
    runner = FakeRunner(scripts={"hunt_tpu_v6e1.py": {"lines": ["NO_V6E1_AFTER_3_CYCLES"], "rc": 2}})
    ctrl = make_ctrl(runner)
    ctrl.start_hunt(["v6e1"], False, {"max_cycles": 3})
    wait_for(lambda: ctrl.hunt_snapshot()["status"] == "exhausted")


def test_hunt_rejects_unknown_target(make_ctrl, client_for):
    client = client_for(make_ctrl())
    r = client.post("/api/hunt/start", json={"targets": ["h200"]})
    assert r.status_code == 400 and "h200" in r.json()["detail"]
    assert client.post("/api/hunt/start", json={"targets": []}).status_code == 400


def test_external_hunter_is_detected_and_never_touched(make_ctrl, client_for):
    ext = [{"ProcessId": 1234, "CommandLine": r"C:\Python314\python.exe scripts\hunt_tpu_v6e1.py --session tpu-v6e1"},
           {"ProcessId": 999, "CommandLine": "python unrelated.py"}]
    runner = FakeRunner(external=ext)
    ctrl = make_ctrl(runner)
    client = client_for(ctrl)
    r = client.post("/api/hunt/start", json={"targets": ["v6e1"]})
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["code"] == "external_hunter" and detail["processes"][0]["pid"] == 1234
    assert runner.popen_calls == []
    assert client.post("/api/hunt/start", json={"targets": ["v6e1"], "force": True}).status_code == 200
    client.post("/api/hunt/stop")
    ctrl.shutdown()
    assert not any("1234" in c for c in runner.run_calls if c[0] == "taskkill")


def test_shutdown_kills_only_owned_trees(make_ctrl):
    runner = FakeRunner()
    ctrl = make_ctrl(runner)
    ctrl.start_hunt(["v6e1"], False, {})
    proc = runner.procs[0]
    ctrl.shutdown()
    assert proc.killed
    kills = [c for c in runner.run_calls if c[0] == "taskkill"]
    assert kills == [["taskkill", "/PID", str(proc.pid), "/T", "/F"]]


# ---------------------------------------------------------------------------
# Deploy & serve, session stop (mocked)
# ---------------------------------------------------------------------------

def test_deploy_serve_tunnel_pipeline(make_ctrl, client_for, monkeypatch):
    monkeypatch.setattr(g.shutil, "which", lambda name, path=None: r"C:\bin\colab.exe" if name == "colab" else None)
    runner = FakeRunner(scripts={
        "colab_deploy.py": {"lines": ["Packaged 42 files -> x.tar.gz (10.0 KiB)", "Extracted TrillEngine to /content"], "rc": 0},
        "colab_serve.py": {"block": True},
        "ProxyCommand": {"block": True},
    })
    ctrl = make_ctrl(runner)
    client = client_for(ctrl)
    r = client.post("/api/serve/start", json={"session": "tpu-v6e1", "preset": "qwen4"})
    assert r.status_code == 200, r.text
    wait_for(lambda: len(runner.popen_calls) == 3 and ctrl.serve["tunnel"])
    deploy, serve, tunnel = (c for c, _ in runner.popen_calls)
    assert deploy[2].endswith("colab_deploy.py") and deploy[3:] == ["-s", "tpu-v6e1", "--skip-tests", "--skip-bench"]
    assert serve[2].endswith("colab_serve.py")
    assert serve[serve.index("--model") + 1] == "Qwen/Qwen4-35B-A3B-FP8"
    assert serve[serve.index("--drafter-dir") + 1] == "RadixArk/Qwen4-35B-A3B-Dflash2"
    assert serve[serve.index("--port") + 1] == "8000"
    assert "ProxyCommand=colab ssh --proxy-mode -s tpu-v6e1" in tunnel
    for opt in ("StrictHostKeyChecking=no", "UserKnownHostsFile=NUL", "ServerAliveInterval=30"):
        assert opt in tunnel
    assert tunnel[-4:] == ["-N", "-L", "8000:127.0.0.1:8000", "root@tpu-v6e1"]
    assert ctrl.serve["phase"] == "launching"

    ctrl.health_probe = lambda: True
    ctrl._probe_endpoint()
    st = client.get("/api/state").json()
    assert st["serve"]["phase"] == "serving" and st["serve"]["live"] is True
    assert {"DEPLOY", "SERVE", "TUNNEL", "OK"} <= {e["tag"] for e in st["logs"]}

    assert client.post("/api/serve/start", json={"session": "tpu-v6e1"}).status_code == 409
    r = client.post("/api/serve/stop")
    assert r.json()["phase"] == "idle"
    assert all(p.killed for p in runner.procs[1:])


def test_deploy_failure_marks_failed(make_ctrl):
    runner = FakeRunner(scripts={"colab_deploy.py": {"lines": ["ERROR: upload failed"], "rc": 1}})
    ctrl = make_ctrl(runner)
    ctrl.start_serve("tpu-v6e1", "muse")
    wait_for(lambda: ctrl.serve["phase"] == "failed")
    assert len(runner.popen_calls) == 1
    assert any(e["tag"] == "ERR" for e in ctrl.logs)


def test_serve_validation(make_ctrl, client_for):
    client = client_for(make_ctrl())
    assert client.post("/api/serve/start", json={"session": "?"}).status_code == 400
    assert client.post("/api/serve/start", json={"session": "tpu-v6e1", "preset": "nope"}).status_code == 400


def test_stop_session_runs_mocked_colab_stop(make_ctrl, client_for):
    ctrl = make_ctrl()
    client = client_for(ctrl)
    r = client.post("/api/session/stop", json={"session": "tpu-v6e1"})
    assert r.status_code == 200
    assert ["colab", "stop", "-s", "tpu-v6e1"] in ctrl.runner.run_calls
    assert not any(c[1:2] == ["new"] for c in ctrl.runner.run_calls)
    assert client.post("/api/session/stop", json={"session": "?"}).status_code == 400


def test_clear_logs(make_ctrl, client_for):
    ctrl = make_ctrl()
    client = client_for(ctrl)
    ctrl.log("hello", tag="INIT")
    assert client.post("/api/logs/clear").json() == {"ok": True}
    assert client.get("/api/state").json()["logs"] == []
    assert ctrl.bus.since(0)[-1].type == "clear"


# ---------------------------------------------------------------------------
# Log line parser
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("line,tag,event,extra", [
    ("[14:32:01] Cycle 14/120: trying --tpu v6e1 (session=tpu-v6e1)...", "HUNT", "cycle", {"cycle": 14, "max_cycles": 120, "ts": "14:32:01"}),
    ("[14:32:01]   [g4] Cycle 3/40: colab new --gpu G4 -s gpu-g4", "HUNT", "cycle", {"cycle": 3, "max_cycles": 40, "key": "g4"}),
    ("[14:32:02]   v6e1: HTTP 503 Service Unavailable", "503", "fail", {"key": "v6e1"}),
    ("[14:32:02]   [a100] failed rc=1 (12.0s): 502 Bad Gateway", "502", "fail", {"key": "a100"}),
    ("[14:32:02]   [a100] failed rc=1 (503.2s): quota exceeded", "RETRY", "fail", {}),
    ("[14:32:02]   v6e1: client timeout after 210s (checking sessions next)", "RETRY", "timeout", {}),
    ("[14:32:02]   [g4] failed rc=1 (3.1s): Service Unavailable", "503", "fail", {}),
    ('[10:00:40] APEX_LOCKED {"winner_key": "g4", "winner_session": "gpu-g4", "stopped_losers": []}', "OK", "lock", {"session": "gpu-g4", "key": "g4"}),
    ("TPU_READY:tpu-v6e1", "OK", "lock", {"session": "tpu-v6e1"}),
    ("JAX_TPU_OK", "OK", "jax_ok", {}),
    ("[10:00:09]   [g4] >>> ALLOCATED in 8.0s! (ok)", "OK", "alloc", {}),
    ("[10:00:09] SUCCESS! Allocated v6e1 as tpu-v6e1!", "OK", "alloc", {}),
    ("NO_V6E1_AFTER_60_CYCLES", "WARN", "exhausted", {}),
    ("[10:00:00] APEX HUNT FINISHED: no accelerator allocated within max_cycles.", "WARN", "exhausted", {}),
    ("[10:00:00] Auth error detected; aborting hunter.", "ERR", None, {"level": "error"}),
    ("[10:00:00] APEX HUNT START: targets=['v6e1'], max_cycles=40, grace=25s", "INIT", None, {}),
    ("[10:00:00] DETECTED EXISTING V6E1: [?] ep | Hardware: V6E1", "INIT", None, {}),
    ("JAX_DEVICES: [(0, 'tpu', 'TPU v6 lite')]", "HUNT", None, {"level": "muted"}),
])
def test_parse_log_line_hunt(line, tag, event, extra):
    e = g.parse_log_line(line, "hunt")
    assert e is not None
    assert e["tag"] == tag and e["event"] == event
    for k, v in extra.items():
        assert e[k] == v, (k, e[k])


def test_parse_log_line_other_sources():
    assert g.parse_log_line("   ", "hunt") is None
    assert g.parse_log_line("\x1b[32mPackaged 3 files\x1b[0m", "deploy")["text"] == "Packaged 3 files"
    assert g.parse_log_line("Packaged 3 files", "deploy")["tag"] == "DEPLOY"
    assert g.parse_log_line("ERROR: pip failed", "deploy")["tag"] == "ERR"
    assert g.parse_log_line("debug1: Local forwarding listening on 127.0.0.1 port 8000.", "tunnel")["tag"] == "TUNNEL"
    assert g.parse_log_line("Uvicorn running on http://0.0.0.0:8000", "serve")["level"] == "ok"


# ---------------------------------------------------------------------------
# colab usage / sessions parsers
# ---------------------------------------------------------------------------

def test_parse_usage():
    u = g.parse_usage(USAGE_TXT)
    assert u == {"ok": True, "balance": pytest.approx(594.43), "rate": pytest.approx(12.4), "assignments": 1}
    assert g.parse_usage("Current balance: 1,204.5 compute units\nUsage rate: 0.00/hr")["balance"] == 1204.5
    bad = g.parse_usage("[colab] Error: not authenticated")
    assert bad["ok"] is False and bad["balance"] is None


def test_parse_sessions():
    rows = g.parse_sessions(SESSIONS_TXT)
    assert len(rows) == 2
    a, b = rows
    assert a["name"] == "tpu-v6e1" and a["endpoint"] == "gpu-tpu-v6e1-s-abc123" and not a["orphan"]
    assert a["hardware"] == "V6E1" and a["hw_key"] == "v6e1" and a["hw_memory"].startswith("31.25")
    assert a["shape"] == "STANDARD" and a["variant"] == "TPU"
    assert b["orphan"] and b["hw_label"] == "GPU G4"
    assert g.parse_sessions("[colab] No active sessions found on server.") == []
    status = g.parse_sessions("[s] ep | Hardware: T4 | Shape: STANDARD | Variant: GPU | Status: IDLE")[0]
    assert status["status"] == "IDLE" and status["hw_label"] == "GPU T4"


# ---------------------------------------------------------------------------
# Tracker, bus, SSE
# ---------------------------------------------------------------------------

def _fail(key=None):
    return {"event": "fail", "tag": "503", "key": key}


def test_tracker_backoff_matches_v6e1_hunter():
    s = g.normalize_settings({"wait": 45, "max_wait": 90})
    t = g.HuntTracker(mode="v6e1", targets=["v6e1"], settings=s)
    seen = []
    for c in range(1, 5):
        t.observe({"event": "cycle", "cycle": c, "max_cycles": 60, "key": None}, now=0)
        t.observe(_fail(), now=0)
        seen.append(t.wait_until)
    assert seen == [45, 45, 45, 51]
    t.observe({"event": "timeout", "tag": "RETRY", "key": None}, now=100)
    assert t.wait_until == 110


def test_tracker_believes_the_hunter_about_the_next_try():
    now = time.mktime((2026, 12, 25, 23, 59, 30, 0, 0, -1))
    t = g.HuntTracker(mode="v6e1", targets=["v6e1"], settings=g.normalize_settings({"wait": 45}))
    t.observe(g.parse_log_line("[23:59:30]   v6e1: HTTP 502 Bad Gateway (241s); next at 00:00:30", "hunt"), now=now)
    assert t.wait_until == now + 60


def test_tracker_backoff_matches_apex_hunter():
    s = g.normalize_settings({"wait": 15, "max_wait": 45})
    t = g.HuntTracker(mode="apex", targets=["v6e1", "g4"], settings=s)
    seen = []
    for _ in range(5):
        t.observe(_fail("g4"), now=0)
        seen.append(t.wait_until)
    assert seen == [15, 19, 24, 31, 39]
    t.observe(_fail("v6e1"), now=0)
    assert t.wait_until == 15  # independent per-target backoff


def test_tracker_finish_states():
    s = g.normalize_settings({})
    t = g.HuntTracker(mode="v6e1", targets=["v6e1"], settings=s)
    t.finish(-9, stopped=True)
    assert t.status == "stopped"
    t = g.HuntTracker(mode="v6e1", targets=["v6e1"], settings=s)
    t.finish(3, stopped=False)
    assert t.status == "failed"
    t = g.HuntTracker(mode="apex", targets=["g4"], settings=s)
    t.observe({"event": "lock", "tag": "OK", "key": "g4", "session": "gpu-g4"})
    t.finish(0, stopped=False)
    assert t.status == "locked" and t.snapshot()["locked_session"] == "gpu-g4"


def test_event_bus_cursor():
    bus = g.EventBus(maxlen=3)
    ids = [bus.publish("log", i) for i in range(5)]
    assert ids == [1, 2, 3, 4, 5] and bus.latest_id == 5
    assert [e.data for e in bus.since(3)] == [3, 4]
    assert bus.has(5) and bus.has(2) and not bus.has(1) and not bus.has(9)


def test_sse_snapshot_endpoint(make_ctrl, client_for):
    ctrl = make_ctrl()
    ctrl.log("Connecting TPU v6e-1…", tag="INIT")
    client = client_for(ctrl)
    r = client.get("/api/events?follow=false")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "retry: 1500" in r.text and "event: snapshot" in r.text
    data = json.loads(r.text.split("event: snapshot\ndata: ", 1)[1].split("\n", 1)[0])
    assert data["logs"][0]["text"] == "Connecting TPU v6e-1…" and data["hunt"]["status"] == "idle"


def test_sse_stream_follows_live_events(make_ctrl):
    ctrl = make_ctrl()

    async def scenario() -> list[str]:
        disconnected = asyncio.Event()

        async def is_disc() -> bool:
            return disconnected.is_set()

        agen = g.sse_stream(ctrl, None, is_disc, follow=True, poll=0.01, heartbeat=0.05)
        out = [await agen.__anext__(), await agen.__anext__()]
        ctrl.log("[14:32:20] [SYNC] tunnel up", source="tunnel")
        out.append(await asyncio.wait_for(agen.__anext__(), 2))
        out.append(await asyncio.wait_for(agen.__anext__(), 2))  # heartbeat
        disconnected.set()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(agen.__anext__(), 2)
        return out

    retry, snap, live, beat = asyncio.run(scenario())
    assert retry.startswith("retry:")
    assert "event: snapshot" in snap
    assert "event: log" in live and "tunnel up" in live and live.startswith("id: ")
    assert beat == ": ping\n\n"


def test_sse_resumes_from_last_event_id(make_ctrl):
    ctrl = make_ctrl()
    ctrl.log("one")
    cursor = ctrl.bus.latest_id
    ctrl.log("two")

    async def scenario() -> list[str]:
        async def never() -> bool:
            return False
        agen = g.sse_stream(ctrl, cursor, never, follow=True, poll=0.01)
        res = [await agen.__anext__(), await asyncio.wait_for(agen.__anext__(), 2)]
        await agen.aclose()
        return res

    _, nxt = asyncio.run(scenario())
    assert "event: log" in nxt and '"two"' in nxt and "snapshot" not in nxt


# ---------------------------------------------------------------------------
# Environment, commands, process plumbing, launcher
# ---------------------------------------------------------------------------

def test_resolve_system_python_skips_venv(tmp_path):
    venv = tmp_path / "venv"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = x")
    (venv / "Scripts" / "python.exe").write_text("")
    sysdir = tmp_path / "Python314"
    sysdir.mkdir()
    (sysdir / "python.exe").write_text("")
    path = os.pathsep.join([str(venv / "Scripts"), str(sysdir)])
    assert g.resolve_system_python(path) == str(sysdir / "python.exe")


def test_child_env_strips_venv(monkeypatch, tmp_path):
    venv = tmp_path / "v"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("")
    monkeypatch.setenv("VIRTUAL_ENV", str(venv))
    monkeypatch.setenv("PYTHONPATH", "x")
    monkeypatch.setenv("PATH", os.pathsep.join([str(venv / "Scripts"), str(tmp_path)]))
    env = g.child_env()
    assert "VIRTUAL_ENV" not in env and "PYTHONPATH" not in env
    assert str(venv / "Scripts") not in env["PATH"] and str(tmp_path) in env["PATH"]
    assert env["PYTHONIOENCODING"] == "utf-8" and env["PYTHONUNBUFFERED"] == "1"


def test_build_hunt_command_variants():
    s = g.normalize_settings({"max_cycles": 7, "wait": 100, "max_wait": 10})
    assert s["max_wait"] == 100  # never below wait
    cmd, mode, t = g.build_hunt_command(PY, ["v6e1"], False, s)
    assert mode == "v6e1" and cmd[2].endswith("hunt_tpu_v6e1.py") and "--tpu" in cmd
    cmd, mode, t = g.build_hunt_command(PY, ["a100", "v5e1", "v6e1", "g4"], True, s)
    assert mode == "apex" and t == ["v6e1", "g4", "a100", "v5e1"]
    cmd, mode, t = g.build_hunt_command(PY, ["g4", "v6e1"], False, s)  # not parallel → first pick only
    assert t == ["g4"] and mode == "apex"
    with pytest.raises(ValueError):
        g.build_hunt_command(PY, [], True, s)


def test_tunnel_command_with_key(tmp_path, monkeypatch):
    monkeypatch.setattr(g.shutil, "which", lambda name, path=None: None)
    key = tmp_path / "id_ed25519"
    key.write_text("k")
    cmd = g.build_tunnel_command("ssh", r"C:\Users\me\.local\bin\colab.exe", "tpu-v6e1", key_path=key)
    assert "ProxyCommand=C:/Users/me/.local/bin/colab.exe ssh --proxy-mode -s tpu-v6e1" in cmd
    assert cmd[cmd.index("-i") + 1] == str(key)
    assert "ExitOnForwardFailure=yes" in cmd


def test_managed_process_posix_stop_uses_process_group(monkeypatch):
    monkeypatch.setattr(g, "IS_WINDOWS", False)
    sent = []
    monkeypatch.setattr(g.os, "killpg", lambda pid, sig: sent.append(pid), raising=False)
    runner = FakeRunner()
    lines: list[str] = []
    mp = g.ManagedProcess("x", ["python", "x.py"], runner, lines.append, lambda rc, st: None).start()
    assert runner.popen_calls[0][1]["start_new_session"] is True
    runner.procs[0].emit("hello")
    wait_for(lambda: lines == ["hello"])
    mp.stop(timeout=0.05)  # fake ignores the signal → falls back to kill()
    assert sent == [mp.pid] and runner.procs[0].killed and mp.stopped


def test_pick_port_skips_busy():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        busy = s.getsockname()[1]
        assert not g.port_free(busy)
        chosen = g.pick_port(busy)
        assert chosen != busy and g.port_free(chosen)


def test_browser_app_command():
    cmd = g.build_browser_command("msedge.exe", "http://127.0.0.1:8765", Path("C:/p"))
    assert cmd[0] == "msedge.exe"
    assert "--app=http://127.0.0.1:8765" in cmd and "--window-size=1120,700" in cmd
    assert any(c.startswith("--user-data-dir=") for c in cmd)


def test_main_reuses_running_instance(monkeypatch):
    opened = []
    monkeypatch.setattr(g, "port_free", lambda port, host="127.0.0.1": False)
    monkeypatch.setattr(g, "existing_instance", lambda port: True)
    monkeypatch.setattr(g, "open_app_window", lambda url, on_closed=None: opened.append(url))
    assert g.main(["--port", "8765"]) == 0
    assert opened == ["http://127.0.0.1:8765"]
    opened.clear()
    assert g.main(["--port", "8765", "--no-browser"]) == 0 and opened == []
