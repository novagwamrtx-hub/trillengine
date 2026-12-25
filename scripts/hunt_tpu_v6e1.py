"""Polite Colab TPU v6e-1 hunter with browser-session adoption & hardware verification.

Upgraded to run on top of the unified `hunt_apex` engine (CU budget guardrails,
decorrelated jittered backoff, error-class circuit breakers, auth_expired fast-fail
with exact gcloud/colab recovery command, post-lock chip/HBM verification, structured
JSONL telemetry, graceful SIGINT/SIGTERM teardown, and offline simulator mode).

Usage:
    python hunt_tpu_v6e1.py [--session tpu-v6e1] [--max-cycles 40] [--wait 45]
    python hunt_tpu_v6e1.py --adopt-only --session tpu-v6e1
    python hunt_tpu_v6e1.py --simulate --sim-scenario happy --jsonl

Preserves all existing CLI flags, helper functions, and compatibility markers:
    TPU_READY:<session>, JAX_TPU_OK, NO_<TPU>_AFTER_<N>_CYCLES
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import hunt_apex as _apex  # noqa: E402

COLAB_PY_CANDIDATES = _apex.COLAB_PY_CANDIDATES
ADOPT_CODE = _apex.ADOPT_CODE


def find_colab_python() -> Optional[str]:
    return _apex.find_colab_python()


def make_env(request_timeout: int = 180) -> dict[str, str]:
    return _apex.make_colab_env(request_timeout)


def ts() -> str:
    return time.strftime("%H:%M:%S")


def adopt_existing(session_name: str, accelerator: str = "V6E1") -> bool:
    py = find_colab_python() or sys.executable
    cmd = [py, "-c", ADOPT_CODE, session_name, accelerator]
    try:
        ap = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception as exc:
        print(f"[{ts()}] adopt error: {exc}", flush=True)
        return False
    out = (ap.stdout or "").strip()
    err = (ap.stderr or "").strip()
    if out:
        print(f"[{ts()}] {out}", flush=True)
    if err and ap.returncode != 0:
        print(f"[{ts()}] adopt stderr: {err[:300]}", flush=True)
    return ap.returncode == 0


def check_existing_tpu(session_name: str, accelerator: str = "V6E1") -> Optional[str]:
    """Return active session name if a matching TPU exists (adopting orphans if needed)."""
    try:
        p = subprocess.run(["colab", "sessions"], capture_output=True, text=True, timeout=30)
    except Exception as exc:
        print(f"[{ts()}] sessions check error: {exc}", flush=True)
        return None
    norm_pat = re.escape(accelerator).replace("V6E1", r"V6E-?1").replace("V5E1", r"V5E-?1")
    acc_re = re.compile(rf"\b{norm_pat}\b", re.IGNORECASE)
    for raw_line in (p.stdout or "").splitlines():
        line = raw_line.strip()
        if not line or not acc_re.search(line):
            continue
        print(f"[{ts()}] DETECTED EXISTING {accelerator}: {line}", flush=True)
        if line.startswith("[?]"):
            if adopt_existing(session_name, accelerator):
                return session_name
            continue
        m = re.match(r"^\[([^\]]+)\]", line)
        if m:
            found_name = m.group(1).strip()
            if found_name and found_name != "?":
                return found_name
        if session_name in line:
            return session_name
        return session_name
    return None


def verify_jax_tpu(session_name: str) -> bool:
    code = (
        "import jax\n"
        "devs = jax.devices()\n"
        "print('JAX_DEVICES:', [(d.id, d.platform, getattr(d, 'device_kind', '?')) for d in devs])\n"
        "assert any(d.platform == 'tpu' for d in devs), f'Expected TPU, got {devs}'\n"
        "print('JAX_TPU_OK')\n"
    )
    try:
        p = subprocess.run(
            ["colab", "exec", "-s", session_name],
            input=code,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        print(f"[{ts()}] JAX verification timed out on {session_name}", flush=True)
        return False
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()
    if out:
        print(out, flush=True)
    if err and p.returncode != 0:
        print(err[:500], flush=True)
    return p.returncode == 0 and "JAX_TPU_OK" in out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Polite Colab TPU v6e-1 hunter & adopter")
    parser.add_argument("--session", "-s", default="tpu-v6e1", help="Session name (default: tpu-v6e1)")
    parser.add_argument("--tpu", default="v6e1", help="TPU variant for colab new (default: v6e1)")
    parser.add_argument("--max-cycles", type=int, default=60, help="Max polite assign attempts")
    parser.add_argument("--wait", type=int, default=45, help="Base seconds to wait between attempts")
    parser.add_argument("--max-wait", type=int, default=90, help="Max backoff wait seconds")
    parser.add_argument("--request-timeout", type=int, default=180, help="COLAB_CLI_REQUEST_TIMEOUT seconds")
    parser.add_argument("--adopt-only", action="store_true", help="Only adopt an existing session; do not allocate")
    parser.add_argument("--no-verify", action="store_true", help="Skip hardware & JAX verification")
    # Upgraded flags forwarded cleanly to hunt_apex
    parser.add_argument("--strategy", choices=tuple(_apex.STRATEGY_PRESETS.keys()), default="polite")
    parser.add_argument("--max-units", type=float, default=None, help="Hard CU spend cap")
    parser.add_argument("--min-reserve-units", type=float, default=0.0, help="Hard CU balance reserve floor")
    parser.add_argument("--events", action="store_true", help="Emit __TRILL_EVENT__ JSONL lines alongside logs")
    parser.add_argument("--jsonl", action="store_true", help="Emit pure JSONL events only")
    parser.add_argument("--events-file", type=Path, default=None, help="Append JSONL events to this file")
    parser.add_argument("--ledger-file", type=Path, default=None, help="Override hunts.jsonl ledger path")
    parser.add_argument("--no-ledger", action="store_true", help="Skip writing hunt history ledger")
    parser.add_argument("--keep-on-verify-fail", action="store_true", help="Do not stop VM on failed verification")
    parser.add_argument("--on-lock-hook", default=None, help="Post-lock hook: deploy|serve|train|notify|<cmd>")
    parser.add_argument("--notify-webhook", default=None, help="Optional HTTP(S) webhook URL on lock")
    parser.add_argument("--simulate", action="store_true", help="100%% offline fault-injection simulator mode")
    parser.add_argument("--sim-scenario", default="happy", help="Simulator scenario name or JSON path")
    parser.add_argument("--sim-seed", type=int, default=42)
    parser.add_argument("--sim-balance", type=float, default=200.0)
    parser.add_argument("--sim-speed", type=float, default=0.0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    target_key = _apex.normalize_target_key(args.tpu)
    if target_key not in _apex.ACCELERATOR_CATALOG:
        print(f"[{ts()}] Unknown target: {args.tpu}", flush=True)
        return _apex.EXIT_EXHAUSTED

    mode = "jsonl" if args.jsonl else ("events" if args.events else "human")
    backend = _apex._make_backend_from_args(args)
    emitter = _apex.HuntEventEmitter(mode=mode, events_file=args.events_file, clock=backend.now)

    stop_event = threading.Event()
    if threading.current_thread() is threading.main_thread():
        def _handle_sig(signum: int, _frame: object) -> None:
            stop_event.set()
            if isinstance(backend, _apex.LiveColabBackend):
                backend.kill_all_active()

        for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
            if sig is not None:
                try:
                    signal.signal(sig, _handle_sig)
                except (ValueError, OSError):
                    pass

    cfg = _apex.HuntConfig(
        targets=[target_key],
        strategy=args.strategy,
        session_override=args.session,
        max_cycles=max(1, args.max_cycles),
        wait=max(1, args.wait),
        max_wait=max(args.wait, args.max_wait),
        request_timeout=max(5, args.request_timeout),
        max_units=args.max_units,
        min_reserve_units=max(0.0, args.min_reserve_units),
        adopt_only=args.adopt_only,
        verify_hw=not args.no_verify,
        keep_on_verify_fail=args.keep_on_verify_fail,
        ledger_file=args.ledger_file,
        save_ledger=(not args.no_ledger and not args.simulate),
        on_lock_hook=args.on_lock_hook,
        notify_webhook=args.notify_webhook,
        seed=args.sim_seed if args.simulate else None,
        single_compat=True,
    )
    result = _apex.run_hunt_session(cfg, backend=backend, emitter=emitter, stop_event=stop_event)
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
