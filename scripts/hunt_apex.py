#!/usr/bin/env python3
"""Apex Parallel Colab Accelerator Hunter (`v6e1`, `G4`, `A100`, `v5e1`).

Races all requested Colab accelerators in parallel threads with zero wasted CU:
  - Priority order: `v6e1` (0) > `g4` (1) > `a100` (2) > `v5e1` (3)
  - If a lower-priority target (`v5e1`) lands first while higher-priority targets
    are still mid-flight on their attempt, grants a short grace window (default 25s)
    so a 96GB G4 / 80GB A100 / TPU v6e-1 isn't missed by seconds!
  - Automatically terminates losing threads and stops any duplicate allocated sessions
    so you NEVER burn double Compute Units.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple


TARGETS: Dict[str, Tuple[int, str, List[str]]] = {
    # key: (priority_rank_lower_is_better, session_name, colab_new_flags)
    "v6e1": (0, "tpu-v6e1", ["--tpu", "v6e1"]),
    "g4":   (1, "gpu-g4",   ["--gpu", "G4"]),
    "a100": (2, "gpu-a100", ["--gpu", "A100"]),
    "v5e1": (3, "tpu-v5e1", ["--tpu", "v5e1"]),
}


def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


def run_cmd(cmd: List[str], timeout: int = 300) -> Tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return p.returncode, (p.stdout or "").strip()
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout}s"
    except Exception as exc:
        return 1, f"ERROR: {exc}"


def probe_winner(key: str, session: str) -> str:
    probe_code = (
        "import os, shutil, subprocess\n"
        "print('HOST_FREE:', subprocess.getoutput('free -h | sed -n 2p'))\n"
        "print('DISK_CONTENT:', subprocess.getoutput('df -h /content | tail -n 1'))\n"
        "smi = subprocess.getoutput('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null')\n"
        "if smi and 'not found' not in smi and 'failed' not in smi.lower(): print('GPU:', smi)\n"
        "try:\n"
        "  import jax\n"
        "  print('JAX_DEVICES:', jax.devices(), 'BACKEND:', jax.default_backend())\n"
        "except Exception as e:\n"
        "  print('JAX_ERR:', e)\n"
    )
    rc, out = run_cmd(["colab", "exec", "-s", session, probe_code], timeout=90)
    return f"rc={rc}\n{out}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Apex Parallel Colab Accelerator Hunter")
    ap.add_argument(
        "--targets",
        default="v6e1,g4,a100,v5e1",
        help="Comma-separated targets from v6e1,g4,a100,v5e1",
    )
    ap.add_argument("--max-cycles", type=int, default=40)
    ap.add_argument("--wait", type=int, default=15)
    ap.add_argument("--max-wait", type=int, default=45)
    ap.add_argument("--request-timeout", type=int, default=280)
    ap.add_argument("--grace-seconds", type=int, default=25)
    args = ap.parse_args()

    wanted = [t.strip().lower() for t in args.targets.split(",") if t.strip()]
    for t in wanted:
        if t not in TARGETS:
            log(f"Unknown target: {t}")
            return 2

    log(f"APEX HUNT START: targets={wanted}, max_cycles={args.max_cycles}, grace={args.grace_seconds}s")

    # Quick existing-session check first
    rc, sess_out = run_cmd(["colab", "sessions"], timeout=30)
    if rc == 0 and "No active sessions" not in sess_out and sess_out.strip():
        log(f"Existing Colab session(s) detected:\n{sess_out}")

    stop_event = threading.Event()
    lock = threading.Lock()
    wins: Dict[str, str] = {}  # key -> session_name
    first_win_time: List[Optional[float]] = [None]
    active_procs: List[subprocess.Popen] = []

    def worker(key: str) -> None:
        rank, session, flags = TARGETS[key]
        wait_s = args.wait
        for cycle in range(1, args.max_cycles + 1):
            if stop_event.is_set():
                return
            log(f"  [{key}] Cycle {cycle}/{args.max_cycles}: colab new {' '.join(flags)} -s {session}")
            cmd = ["colab", "new", *flags, "-s", session]
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except Exception as exc:
                log(f"  [{key}] spawn error: {exc}")
                return

            with lock:
                if stop_event.is_set():
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    return
                active_procs.append(proc)

            t0 = time.time()
            try:
                out, _ = proc.communicate(timeout=args.request_timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
                out, _ = proc.communicate()
                rc = 124
            elapsed = time.time() - t0

            with lock:
                if proc in active_procs:
                    active_procs.remove(proc)

            line = " | ".join(
                ln.strip() for ln in (out or "").splitlines()
                if ln.strip() and "starship::print" not in ln
            )

            if rc == 0:
                log(f"  [{key}] >>> ALLOCATED in {elapsed:.1f}s! ({line[:180]})")
                with lock:
                    wins[key] = session
                    if first_win_time[0] is None:
                        first_win_time[0] = time.time()
                    # If top-priority target (rank 0) won, stop immediately!
                    if rank == 0:
                        stop_event.set()
                return

            if stop_event.is_set():
                return

            log(f"  [{key}] failed rc={rc} ({elapsed:.1f}s): {line[:180]}")

            # Sleep in small chunks so stop_event interrupts promptly
            end_sleep = time.time() + wait_s
            while time.time() < end_sleep and not stop_event.is_set():
                time.sleep(0.5)
            wait_s = min(args.max_wait, int(wait_s * 1.25) + 1)

    threads = [threading.Thread(target=worker, args=(k,), daemon=True) for k in wanted]
    for th in threads:
        th.start()

    # Coordinator watch loop: honor grace window if lower-priority target wins first
    best_possible_rank = min(TARGETS[k][0] for k in wanted)
    while any(th.is_alive() for th in threads):
        with lock:
            if wins:
                cur_best = min(TARGETS[k][0] for k in wins)
                if cur_best == best_possible_rank:
                    stop_event.set()
                    break
                if first_win_time[0] is not None and (time.time() - first_win_time[0]) >= args.grace_seconds:
                    log(f"Grace window ({args.grace_seconds}s) elapsed with wins={list(wins.keys())} — locking best!")
                    stop_event.set()
                    break
        time.sleep(0.5)

    stop_event.set()
    with lock:
        procs_to_kill = list(active_procs)
    for p in procs_to_kill:
        try:
            p.kill()
        except Exception:
            pass

    for th in threads:
        th.join(timeout=5)

    if not wins:
        log("APEX HUNT FINISHED: no accelerator allocated within max_cycles.")
        return 1

    # Pick highest-priority winner and IMMEDIATELY stop any duplicate losers!
    ordered = sorted(wins.keys(), key=lambda k: TARGETS[k][0])
    winner_key = ordered[0]
    winner_session = wins[winner_key]
    losers = ordered[1:]

    for lk in losers:
        ls = wins[lk]
        log(f"Stopping duplicate lower-priority session '{ls}' ({lk}) to save CU...")
        run_cmd(["colab", "stop", "-s", ls], timeout=45)

    # Double-check server sessions for any stray session from a killed in-flight call
    rc_s, sess_txt = run_cmd(["colab", "sessions"], timeout=30)
    log(f"Active sessions after cleanup:\n{sess_txt}")

    log(f"Probing winner '{winner_session}' ({winner_key})...")
    probe = probe_winner(winner_key, winner_session)
    log(f"WINNER PROBE:\n{probe}")

    _, usage_txt = run_cmd(["colab", "usage"], timeout=30)
    log(f"COLAB USAGE:\n{usage_txt}")

    result = {
        "winner_key": winner_key,
        "winner_session": winner_session,
        "stopped_losers": losers,
    }
    log(f"APEX_LOCKED {json.dumps(result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
