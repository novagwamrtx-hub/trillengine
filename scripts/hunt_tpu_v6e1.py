"""Hunts for one TPU v6e-1 on Colab, or attaches one that was started elsewhere.

A thin wrapper around `hunt_apex.py`, which explains how the hunt works. One request goes out every five
minutes and is held for up to four, because that is all Google works on.

Usage:
    python hunt_tpu_v6e1.py                       # 60 requests, about five hours
    python hunt_tpu_v6e1.py --max-cycles 0        # until one arrives
    python hunt_tpu_v6e1.py --adopt-only          # only attach one that is running
    python hunt_tpu_v6e1.py --simulate --jsonl    # offline

Prints these markers for other programs: TPU_READY:<session>, JAX_TPU_OK, NO_<TPU>_AFTER_<N>_CYCLES
"""
from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path
from typing import Optional, Sequence

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import hunt_apex as _apex  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Polite Colab TPU v6e-1 hunter & adopter")
    parser.add_argument("--session", "-s", default="tpu-v6e1", help="Session name (default: tpu-v6e1)")
    parser.add_argument("--tpu", default="v6e1", help="TPU variant for colab new (default: v6e1)")
    parser.add_argument("--max-cycles", type=int, default=60, help="Requests, one every 5 minutes; 0 = until one arrives")
    parser.add_argument("--wait", type=int, default=45, help="Seconds between GPU requests; TPU requests go out every 5 minutes")
    parser.add_argument("--max-wait", type=int, default=90, help="Longest wait between GPU requests")
    parser.add_argument("--request-timeout", type=int, default=285, help="Seconds to wait for an answer; at least 285 for a TPU")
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
    parser.add_argument("--hook-timeout", type=int, default=300, help="Seconds the hook may run; 0 = no limit")
    parser.add_argument("--notify-webhook", default=None, help="Optional HTTP(S) webhook URL on lock")
    parser.add_argument("--simulate", action="store_true", help="100%% offline fault-injection simulator mode")
    parser.add_argument("--sim-scenario", default="happy", help="Simulator scenario name or JSON path")
    parser.add_argument("--sim-seed", type=int, default=42)
    parser.add_argument("--sim-balance", type=float, default=200.0)
    parser.add_argument("--sim-speed", type=float, default=0.0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    target_key = _apex.normalize_target_key(args.tpu)
    if target_key not in _apex.ACCELERATOR_CATALOG:
        print(f"Unknown target: {args.tpu}", flush=True)
        return _apex.EXIT_EXHAUSTED

    mode = "jsonl" if args.jsonl else ("events" if args.events else "human")
    backend = _apex._make_backend_from_args(args)
    emitter = _apex.HuntEventEmitter(mode=mode, events_file=args.events_file, clock=backend.now)

    problem = None if args.simulate else _apex.hook_problem(args.on_lock_hook)
    if problem:
        emitter.emit("hunt_error", error_class="bad_hook", summary=problem)
        emitter.log(f"Not starting: {problem}")
        return _apex.EXIT_FAIL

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
        max_cycles=max(0, args.max_cycles),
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
        pace_file=None if args.simulate else _apex.default_pace_path(),
        on_lock_hook=args.on_lock_hook,
        hook_timeout=max(5, args.hook_timeout) if args.hook_timeout > 0 else 0,
        notify_webhook=args.notify_webhook,
        seed=args.sim_seed if args.simulate else None,
        single_compat=True,
    )
    try:
        result = _apex.run_hunt_session(cfg, backend=backend, emitter=emitter, stop_event=stop_event)
    finally:
        backend.close()
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
