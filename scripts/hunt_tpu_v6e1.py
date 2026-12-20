"""Polite Colab TPU v6e-1 hunter with browser-session adoption and JAX verification.

Usage:
    python hunt_tpu_v6e1.py [--session tpu-v6e1] [--max-cycles 40] [--wait 60]
    python hunt_tpu_v6e1.py --adopt-only --session tpu-v6e1

Sets COLAB_CLI_ASSIGN_RETRIES=0 so each cycle makes at most one polite assign attempt.
If a browser-allocated `[?]` v6e1 session appears in `colab sessions`, it adopts it
into colab-cli's local session store using colab-cli's Python environment.
Once acquired, it NEVER stops the session; it only verifies `jax.devices()` on it.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

COLAB_PY_CANDIDATES = [
    r"C:\Users\novag\AppData\Roaming\uv\tools\google-colab-cli\Scripts\python.exe",
    os.path.expanduser("~/.local/share/uv/tools/google-colab-cli/bin/python"),
]

ADOPT_CODE = r"""
import sys
from colab_cli.common import state, _apply_proxy_info
from colab_cli.state import SessionState

name = sys.argv[1]
target = sys.argv[2].upper().replace("-", "")
assignments = state.client.list_assignments()
matches = [a for a in assignments if target in (a.accelerator or "").upper().replace("-", "")]
if not matches:
    print("NO_MATCHING_ASSIGNMENTS")
    for a in assignments:
        print(f"  existing: {a.endpoint} acc={a.accelerator} shape={a.machine_shape} variant={a.variant}")
    sys.exit(1)

chosen = matches[0]
acc = getattr(chosen.accelerator, "value", str(chosen.accelerator))
var = getattr(chosen.variant, "name", str(chosen.variant))
shp = getattr(chosen.machine_shape, "name", str(chosen.machine_shape))
sess = SessionState(
    name=name,
    token="",
    url="",
    endpoint=chosen.endpoint,
    variant=var,
    accelerator=acc,
    machine_shape=shp,
)
_apply_proxy_info(sess, chosen.runtime_proxy_info)
state.store.add(sess)
print(f"ADOPTED name={name} endpoint={chosen.endpoint} accelerator={acc} shape={shp}")
"""


def find_colab_python() -> str | None:
    for cand in COLAB_PY_CANDIDATES:
        if os.path.exists(cand):
            return cand
    return None


def make_env(request_timeout: int = 180) -> dict[str, str]:
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(request_timeout)
    return env


def adopt_existing(session_name: str, accelerator: str = "V6E1") -> bool:
    py = find_colab_python()
    if py:
        cmd = [py, "-c", ADOPT_CODE, session_name, accelerator]
    else:
        cmd = [sys.executable, "-c", ADOPT_CODE, session_name, accelerator]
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


def check_existing_tpu(session_name: str, accelerator: str = "V6E1") -> str | None:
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
        # Try extracting the session name from `[name]` or first token
        m = re.match(r"^\[([^\]]+)\]", line)
        if m:
            found_name = m.group(1).strip()
            if found_name and found_name != "?":
                return found_name
        # Check if target session_name appears in the line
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


def ts() -> str:
    return time.strftime("%H:%M:%S")


def main() -> int:
    parser = argparse.ArgumentParser(description="Polite Colab TPU v6e-1 hunter & adopter")
    parser.add_argument("--session", "-s", default="tpu-v6e1", help="Session name (default: tpu-v6e1)")
    parser.add_argument("--tpu", default="v6e1", help="TPU variant for colab new (default: v6e1)")
    parser.add_argument("--max-cycles", type=int, default=60, help="Max polite assign attempts")
    parser.add_argument("--wait", type=int, default=45, help="Base seconds to wait between attempts (poll orphans every 10s)")
    parser.add_argument("--max-wait", type=int, default=90, help="Max backoff wait seconds")
    parser.add_argument("--request-timeout", type=int, default=180, help="COLAB_CLI_REQUEST_TIMEOUT seconds (default: 180)")
    parser.add_argument("--adopt-only", action="store_true", help="Only adopt an existing session; do not allocate")
    parser.add_argument("--no-verify", action="store_true", help="Skip jax.devices() verification")
    args = parser.parse_args()

    acc_upper = args.tpu.upper().replace("-", "")
    env = make_env(args.request_timeout)

    existing = check_existing_tpu(args.session, acc_upper)
    if existing:
        print(f"[{ts()}] Using existing session: {existing}", flush=True)
        if not args.no_verify and not verify_jax_tpu(existing):
            print(f"[{ts()}] WARNING: JAX verification failed on {existing}", flush=True)
            return 1
        print(f"TPU_READY:{existing}", flush=True)
        return 0

    if args.adopt_only:
        print(f"[{ts()}] NO_EXISTING_{acc_upper}_TO_ADOPT", flush=True)
        return 2

    wait_sec = args.wait
    for cycle in range(1, args.max_cycles + 1):
        existing = check_existing_tpu(args.session, acc_upper)
        if existing:
            if not args.no_verify and not verify_jax_tpu(existing):
                return 1
            print(f"TPU_READY:{existing}", flush=True)
            return 0

        print(f"[{ts()}] Cycle {cycle}/{args.max_cycles}: trying --tpu {args.tpu} (session={args.session})...", flush=True)
        try:
            p = subprocess.run(
                ["colab", "new", "-s", args.session, "--tpu", args.tpu],
                env=env,
                capture_output=True,
                text=True,
                timeout=args.request_timeout + 30,
            )
        except subprocess.TimeoutExpired:
            print(f"[{ts()}]   {args.tpu}: client timeout after {args.request_timeout + 30}s (checking sessions next)", flush=True)
            time.sleep(10)
            continue

        if p.returncode == 0:
            print(f"[{ts()}] SUCCESS! Allocated {args.tpu} as {args.session}!", flush=True)
            if p.stdout:
                print(p.stdout.strip(), flush=True)
            subprocess.run(["colab", "status", "-s", args.session])
            if not args.no_verify and not verify_jax_tpu(args.session):
                print(f"[{ts()}] WARNING: JAX verification failed on newly allocated {args.session}", flush=True)
                return 1
            print(f"TPU_READY:{args.session}", flush=True)
            return 0

        lines = ((p.stdout or "") + "\n" + (p.stderr or "")).strip().splitlines()
        summary = lines[-1] if lines else f"rc={p.returncode}"
        print(f"[{ts()}]   {args.tpu}: {summary[:180]}", flush=True)

        # Fatal entitlement/auth errors shouldn't loop forever
        joined = "\n".join(lines).lower()
        if any(tok in joined for tok in ("401 unauthorized", "403 forbidden", "invalid_grant")):
            print(f"[{ts()}] Auth error detected; aborting hunter.", flush=True)
            return 3

        # Polite sleep while still checking for manually/browser-allocated TPUs
        remaining = wait_sec
        while remaining > 0:
            step = min(10, remaining)
            time.sleep(step)
            remaining -= step
            existing = check_existing_tpu(args.session, acc_upper)
            if existing:
                if not args.no_verify and not verify_jax_tpu(existing):
                    return 1
                print(f"TPU_READY:{existing}", flush=True)
                return 0
        wait_sec = min(args.max_wait, int(wait_sec * 1.15) if cycle % 3 == 0 else wait_sec)

    print(f"NO_{acc_upper}_AFTER_{args.max_cycles}_CYCLES", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
