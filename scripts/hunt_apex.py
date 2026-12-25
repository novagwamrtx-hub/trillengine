#!/usr/bin/env python3
"""Hunts for TPUs and GPUs on Google Colab, one polite request at a time.

What three weeks of logged requests show (docs/research/09-colab-hunting.md):
  - Google works on a TPU request for up to four minutes. Machines arrived after 193 to 220 s, so giving up
    earlier throws them away.
  - It works on 6 TPU requests per half hour, v5e-1 and v6e-1 together, and refuses the others at once.
    One request every five minutes is therefore the most that counts, and it is never refused.
  - A machine can arrive although its request is gone. Only the account's list of machines tells.
  - While the account holds a TPU, Google gives it no second one (HTTP 412).
So the hunter sends a TPU request every five minutes, holds it to the end and looks at the account every
15 seconds. GPU requests run next to that, a minute apart; they do not count against the TPU limit.

Around the hunt: live balance and hard budget caps (--max-units, --min-reserve-units), cost ranking, a check
of the chip that arrived, release of a lesser machine when a better one came too, hooks and webhooks,
structured events (--events, --jsonl, --events-file), a history file, a reaper for idle machines, and an
offline simulator (--simulate; --sim-scenario measured behaves like the real Colab did).

Needs only Python's standard library and the official `colab` command line tool.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import itertools
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants, Exit Codes & Accelerator Catalog
# ---------------------------------------------------------------------------

EVENT_SCHEMA_VERSION = 1
EVENT_PREFIX = "__TRILL_EVENT__:"
HW_PROBE_MARKER = "__TRILL_HW_PROBE__:"

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_EXHAUSTED = 2
EXIT_AUTH = 3
EXIT_BUDGET = 4
EXIT_INTERRUPTED = 130

AUTH_RECOVERY_CMD = (
    "gcloud auth login && gcloud auth application-default login && colab auth login"
)

COLAB_PY_CANDIDATES = [
    os.path.join(os.environ.get("APPDATA", ""), "uv", "tools", "google-colab-cli", "Scripts", "python.exe"),
    os.path.expanduser("~/.local/share/uv/tools/google-colab-cli/bin/python"),
]

ADOPT_CODE = r"""
import sys
from colab_cli.common import state, _apply_proxy_info
from colab_cli.state import SessionState

name = sys.argv[1]
target = sys.argv[2].upper().replace("-", "")
assignments = state.client.list_assignments()
endpoint = sys.argv[3] if len(sys.argv) > 3 else ""
matches = [a for a in assignments if target in (a.accelerator or "").upper().replace("-", "") and endpoint in ("", a.endpoint)]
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


@dataclass(frozen=True)
class AcceleratorSpec:
    key: str
    label: str
    kind: str  # "tpu" | "gpu"
    rank: int  # lower wins a race
    session: str
    colab_flags: Tuple[str, ...]
    memory_gib: float
    min_healthy_gib: float
    memory_label: str
    bf16_tflops: float
    est_cu_per_hr: float
    expected_tok_s: float  # reference ~30B-class decode estimate for tok/s/CU ranking
    match_tokens: Tuple[str, ...]
    reject_tokens: Tuple[str, ...] = ()

    @property
    def tflops_per_cu(self) -> float:
        return self.bf16_tflops / max(self.est_cu_per_hr, 1e-6)

    @property
    def tok_s_per_cu(self) -> float:
        return self.expected_tok_s / max(self.est_cu_per_hr, 1e-6)


# Units per hour: v6e1, v5e1, a100 (standard memory) and l4 as Colab billed them on one account in December
# 2026; h100, g4 and t4 are estimates. The live rate from `colab usage` counts once a machine runs.
ACCELERATOR_CATALOG: Dict[str, AcceleratorSpec] = {
    "v6e1": AcceleratorSpec(
        key="v6e1",
        label="TPU v6e-1",
        kind="tpu",
        rank=0,
        session="tpu-v6e1",
        colab_flags=("--tpu", "v6e1"),
        memory_gib=31.25,
        min_healthy_gib=27.5,
        memory_label="31.25 GiB HBM2e",
        bf16_tflops=918.0,
        est_cu_per_hr=7.1,
        expected_tok_s=148.0,
        match_tokens=("v6e", "v6 lite", "trillium"),
        reject_tokens=("v5e", "v5 lite", "v2", "v4"),
    ),
    "h100": AcceleratorSpec(
        key="h100",
        label="GPU H100",
        kind="gpu",
        rank=1,
        session="gpu-h100",
        colab_flags=("--gpu", "H100"),
        memory_gib=74.5,
        min_healthy_gib=70.0,
        memory_label="80 GB HBM3",
        bf16_tflops=989.0,
        est_cu_per_hr=11.6,
        expected_tok_s=195.0,
        match_tokens=("h100",),
        reject_tokens=("a100", "l4", "t4", "v100"),
    ),
    "g4": AcceleratorSpec(
        key="g4",
        label="GPU G4",
        kind="gpu",
        rank=2,
        session="gpu-g4",
        colab_flags=("--gpu", "G4"),
        memory_gib=89.4,
        min_healthy_gib=84.0,
        memory_label="96 GB GDDR7",
        bf16_tflops=504.0,
        est_cu_per_hr=12.4,
        expected_tok_s=210.0,
        match_tokens=("rtx pro 6000", "blackwell", "g4"),
        reject_tokens=("t4", "l4", "v100"),
    ),
    "a100": AcceleratorSpec(
        key="a100",
        label="GPU A100",
        kind="gpu",
        rank=3,
        session="gpu-a100",
        colab_flags=("--gpu", "A100"),
        memory_gib=37.2,
        min_healthy_gib=35.0,
        memory_label="40-80 GB HBM2e",
        bf16_tflops=312.0,
        est_cu_per_hr=9.59,
        expected_tok_s=92.0,
        match_tokens=("a100",),
        reject_tokens=("t4", "l4", "v100"),
    ),
    "l4": AcceleratorSpec(
        key="l4",
        label="GPU L4",
        kind="gpu",
        rank=4,
        session="gpu-l4",
        colab_flags=("--gpu", "L4"),
        memory_gib=22.4,
        min_healthy_gib=20.0,
        memory_label="24 GB GDDR6",
        bf16_tflops=121.0,
        est_cu_per_hr=2.73,
        expected_tok_s=42.0,
        match_tokens=("l4",),
        reject_tokens=("t4", "k80"),
    ),
    "v5e1": AcceleratorSpec(
        key="v5e1",
        label="TPU v5e-1",
        kind="tpu",
        rank=5,
        session="tpu-v5e1",
        colab_flags=("--tpu", "v5e1"),
        memory_gib=15.75,
        min_healthy_gib=14.0,
        memory_label="15.75 GiB HBM",
        bf16_tflops=197.0,
        est_cu_per_hr=3.43,
        expected_tok_s=58.0,
        match_tokens=("v5e", "v5 lite"),
        reject_tokens=("v6e", "v6 lite", "v2"),
    ),
    "t4": AcceleratorSpec(
        key="t4",
        label="GPU T4",
        kind="gpu",
        rank=6,
        session="gpu-t4",
        colab_flags=("--gpu", "T4"),
        memory_gib=14.8,
        min_healthy_gib=13.0,
        memory_label="16 GB GDDR6",
        bf16_tflops=65.0,
        est_cu_per_hr=1.2,
        expected_tok_s=22.0,
        match_tokens=("t4",),
        reject_tokens=("k80",),
    ),
}

# Backward-compatible TARGETS view: key -> (priority_rank, session_name, colab_new_flags)
TARGETS: Dict[str, Tuple[int, str, List[str]]] = {
    k: (s.rank, s.session, list(s.colab_flags)) for k, s in ACCELERATOR_CATALOG.items()
}


@dataclass(frozen=True)
class StrategyPreset:
    name: str
    description: str
    wait: int
    max_wait: int
    grace_seconds: int
    use_thompson: bool
    cost_weight: float  # 0.0 = pure availability/priority, >0 favors TFLOPS/CU
    default_targets: Tuple[str, ...]


STRATEGY_PRESETS: Dict[str, StrategyPreset] = {
    "polite": StrategyPreset(
        name="polite",
        description="Gentle backoff, single-target friendly, minimal API pressure",
        wait=45,
        max_wait=90,
        grace_seconds=25,
        use_thompson=False,
        cost_weight=0.0,
        default_targets=("v6e1",),
    ),
    "balanced": StrategyPreset(
        name="balanced",
        description="Adaptive Thompson Sampling with decorrelated jitter & priority grace",
        wait=18,
        max_wait=60,
        grace_seconds=25,
        use_thompson=True,
        cost_weight=0.2,
        default_targets=("v6e1", "g4", "a100", "v5e1"),
    ),
    "aggressive": StrategyPreset(
        name="aggressive",
        description="Fastest polite floor, parallel multi-target racing with quick upgrade grace",
        wait=10,
        max_wait=35,
        grace_seconds=18,
        use_thompson=True,
        cost_weight=0.0,
        default_targets=("v6e1", "h100", "g4", "a100", "v5e1"),
    ),
    "cheapest": StrategyPreset(
        name="cheapest",
        description="Ranks targets by TFLOPS/CU efficiency and enforces tight CU discipline",
        wait=20,
        max_wait=60,
        grace_seconds=30,
        use_thompson=True,
        cost_weight=0.85,
        default_targets=("v6e1", "v5e1", "l4", "t4", "a100"),
    ),
    "tpu-first": StrategyPreset(
        name="tpu-first",
        description="Prefers TPU v6e-1 then v5e-1, falls back to GPU only if requested",
        wait=20,
        max_wait=65,
        grace_seconds=30,
        use_thompson=True,
        cost_weight=0.15,
        default_targets=("v6e1", "v5e1"),
    ),
    "gpu-first": StrategyPreset(
        name="gpu-first",
        description="Prioritizes high-VRAM GPUs (H100 -> G4 -> A100 -> L4)",
        wait=18,
        max_wait=60,
        grace_seconds=25,
        use_thompson=True,
        cost_weight=0.1,
        default_targets=("h100", "g4", "a100", "l4"),
    ),
}


def default_ledger_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return base / "TrillEngine" / "hunts.jsonl"


def default_pace_path() -> Path:
    """When the last requests went out, for all hunters on this computer."""
    return default_ledger_path().with_name("colab_requests.json")


def normalize_target_key(raw: str) -> str:
    return raw.strip().lower().replace("-", "").replace("_", "")


def ts_hms(epoch: Optional[float] = None) -> str:
    if epoch is None:
        return datetime.now().strftime("%H:%M:%S")
    return datetime.fromtimestamp(epoch).strftime("%H:%M:%S")


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text)


def find_colab_python() -> Optional[str]:
    """The Python that the `colab` tool runs in."""
    for cand in COLAB_PY_CANDIDATES:
        if os.path.exists(cand):
            return cand
    tool = shutil.which("colab")
    if tool:
        try:
            with open(tool, "rb") as f:
                first = f.readline(300)
        except OSError:
            return None
        if first.startswith(b"#!"):
            cand = first[2:].decode("utf-8", "replace").strip()
            return cand if os.path.exists(cand) else None
    return None


def tool_env(**extra: str) -> Dict[str, str]:
    """Environment for the `colab` tool. This project's Python sets PYTHONHOME, which crashes the tool's Python."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV")}
    env.update(extra)
    return env


def make_colab_env(request_timeout: int = 285) -> Dict[str, str]:
    return tool_env(COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT=str(request_timeout))


# ---------------------------------------------------------------------------
# Structured Telemetry Emitter
# ---------------------------------------------------------------------------

class HuntEventEmitter:
    """Thread-safe human log + structured JSONL event emitter."""

    def __init__(
        self,
        *,
        mode: str = "human",  # "human" | "events" | "jsonl"
        events_file: Optional[Path] = None,
        stream: Any = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if mode not in ("human", "events", "jsonl"):
            raise ValueError(f"Unknown emitter mode: {mode}")
        self.mode = mode
        self.events_file = Path(events_file) if events_file else None
        self.stream = stream if stream is not None else sys.stdout
        self.clock = clock
        self._lock = threading.Lock()
        self.events: List[Dict[str, Any]] = []

    def _write_line(self, line: str) -> None:
        try:
            self.stream.write(line + "\n")
        except UnicodeEncodeError:  # a character that this console or log file cannot show
            code = getattr(self.stream, "encoding", None) or "ascii"
            self.stream.write(line.encode(code, "replace").decode(code) + "\n")
        self.stream.flush()

    def log(self, message: str, *, epoch: Optional[float] = None) -> None:
        if self.mode == "jsonl":
            return
        t = epoch if epoch is not None else self.clock()
        with self._lock:
            self._write_line(f"[{ts_hms(t)}] {message}")

    def raw(self, line: str) -> None:
        """Emit an unprefixed compatibility marker line in human/events modes."""
        if self.mode == "jsonl":
            return
        with self._lock:
            self._write_line(line)

    def emit(self, event_type: str, **payload: Any) -> Dict[str, Any]:
        epoch = float(payload.pop("epoch", self.clock()))
        evt: Dict[str, Any] = {
            "v": EVENT_SCHEMA_VERSION,
            "ts": ts_hms(epoch),
            "epoch": round(epoch, 3),
            "type": event_type,
        }
        evt.update(payload)
        line = json.dumps(evt, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self.events.append(evt)
            if self.mode == "jsonl":
                self._write_line(line)
            elif self.mode == "events":
                self._write_line(EVENT_PREFIX + line)
            if self.events_file is not None:
                try:
                    self.events_file.parent.mkdir(parents=True, exist_ok=True)
                    with self.events_file.open("a", encoding="utf-8") as f:
                        f.write(line + "\n")
                except OSError:
                    pass
        return evt


# ---------------------------------------------------------------------------
# Compute-Unit Intelligence & Cost Guardrails
# ---------------------------------------------------------------------------

@dataclass
class UsageSnapshot:
    ok: bool = False
    balance: Optional[float] = None
    rate_per_hr: Optional[float] = None
    active_assignments: Optional[int] = None
    error: Optional[str] = None

    @property
    def runway_hours(self) -> Optional[float]:
        if self.balance is None or self.rate_per_hr is None or self.rate_per_hr <= 0.0:
            return None
        return max(0.0, self.balance / self.rate_per_hr)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "balance": self.balance,
            "rate_per_hr": self.rate_per_hr,
            "active_assignments": self.active_assignments,
            "runway_hours": round(self.runway_hours, 2) if self.runway_hours is not None else None,
            "error": self.error,
        }


_RE_BAL = re.compile(r"(?i)Current balance:\s*([\d,]+(?:\.\d+)?)")
_RE_RATE = re.compile(r"(?i)Usage rate:\s*([\d,]+(?:\.\d+)?)\s*/\s*hr")
_RE_ACTIVE = re.compile(r"(?i)Active assignments:\s*(\d+)")


def parse_usage_text(text: str) -> UsageSnapshot:
    cleaned = strip_ansi(text)
    mb = _RE_BAL.search(cleaned)
    mr = _RE_RATE.search(cleaned)
    ma = _RE_ACTIVE.search(cleaned)
    balance = float(mb.group(1).replace(",", "")) if mb else None
    rate = float(mr.group(1).replace(",", "")) if mr else None
    active = int(ma.group(1)) if ma else None
    ok = balance is not None
    err = None if ok else (cleaned.strip().splitlines()[-1][:200] if cleaned.strip() else "no balance")
    return UsageSnapshot(
        ok=ok,
        balance=balance,
        rate_per_hr=rate,
        active_assignments=active,
        error=err,
    )


@dataclass
class SessionEntry:
    name: str
    endpoint: str
    hardware: str
    shape: str = ""
    variant: str = ""
    status: str = ""
    orphan: bool = False
    hw_key: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


_RE_SESS = re.compile(r"^\[([^\]]+)\]\s+(\S+)\s*(.*)$")


def parse_sessions_text(text: str) -> List[SessionEntry]:
    cleaned = strip_ansi(text)
    out: List[SessionEntry] = []
    for raw in cleaned.splitlines():
        line = raw.strip()
        m = _RE_SESS.match(line)
        if not m:
            continue
        name = m.group(1).strip()
        if name.lower() == "colab":
            continue
        endpoint = m.group(2).strip()
        fields: Dict[str, str] = {}
        for part in m.group(3).split("|"):
            if ":" in part:
                k, v = part.split(":", 1)
                fields[k.strip().lower()] = v.strip()
        hw = fields.get("hardware", "")
        hw_key = normalize_target_key(hw)
        out.append(
            SessionEntry(
                name=name,
                endpoint=endpoint,
                hardware=hw,
                shape=fields.get("shape", ""),
                variant=fields.get("variant", ""),
                status=fields.get("status", ""),
                orphan=(name == "?"),
                hw_key=hw_key,
            )
        )
    return out


def rank_cost_efficiency(
    targets: Optional[Sequence[str]] = None,
    *,
    model_tok_s: Optional[Dict[str, float]] = None,
    sort_by: str = "tflops_per_cu",
) -> List[Dict[str, Any]]:
    keys = [normalize_target_key(t) for t in targets] if targets else list(ACCELERATOR_CATALOG.keys())
    rows: List[Dict[str, Any]] = []
    for k in keys:
        spec = ACCELERATOR_CATALOG.get(k)
        if spec is None:
            continue
        tok_s = float(model_tok_s[k]) if (model_tok_s and k in model_tok_s) else spec.expected_tok_s
        rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "kind": spec.kind,
                "memory_gib": spec.memory_gib,
                "bf16_tflops": spec.bf16_tflops,
                "est_cu_per_hr": spec.est_cu_per_hr,
                "tflops_per_cu": round(spec.tflops_per_cu, 2),
                "expected_tok_s": round(tok_s, 1),
                "tok_s_per_cu": round(tok_s / max(spec.est_cu_per_hr, 1e-6), 2),
                "estimate": True,
            }
        )
    key_field = "tok_s_per_cu" if sort_by == "tok_s_per_cu" else "tflops_per_cu"
    rows.sort(key=lambda r: r[key_field], reverse=True)
    return rows


@dataclass(frozen=True)
class BudgetPolicy:
    max_units: Optional[float] = None
    min_reserve_units: float = 0.0
    min_bill_hours: float = 0.25  # require enough CU for at least 15 min
    warn_runway_hours: float = 2.0

    def spendable(self, balance: Optional[float]) -> Optional[float]:
        if balance is None:
            return self.max_units
        avail = max(0.0, balance - max(0.0, self.min_reserve_units))
        if self.max_units is None:
            return avail
        return min(avail, max(0.0, self.max_units))


@dataclass
class BudgetDecision:
    allowed: bool
    allowed_targets: List[str]
    blocked_targets: Dict[str, str]
    spendable_units: Optional[float]
    projected_runway_hours: Dict[str, Optional[float]]
    warnings: List[str]
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def check_budget(
    targets: Sequence[str],
    usage: UsageSnapshot,
    policy: BudgetPolicy,
) -> BudgetDecision:
    warnings: List[str] = []
    if policy.max_units is not None and policy.max_units <= 0:
        return BudgetDecision(
            allowed=False,
            allowed_targets=[],
            blocked_targets={t: "max_units <= 0" for t in targets},
            spendable_units=0.0,
            projected_runway_hours={},
            warnings=[],
            reason=f"Budget cap --max-units={policy.max_units:.2f} permits no allocation.",
        )

    if usage.balance is not None and usage.balance <= policy.min_reserve_units:
        return BudgetDecision(
            allowed=False,
            allowed_targets=[],
            blocked_targets={
                t: f"balance {usage.balance:.2f} <= reserve {policy.min_reserve_units:.2f}"
                for t in targets
            },
            spendable_units=0.0,
            projected_runway_hours={},
            warnings=[],
            reason=(
                f"CU balance ({usage.balance:.2f}) is at or below reserve floor "
                f"({policy.min_reserve_units:.2f})."
            ),
        )

    spendable = policy.spendable(usage.balance)
    if usage.runway_hours is not None and usage.runway_hours < policy.warn_runway_hours:
        warnings.append(
            f"Active CU runway is low: {usage.runway_hours:.2f}h remaining "
            f"(balance={usage.balance:.2f}, rate={usage.rate_per_hr:.2f}/hr)."
        )

    allowed_targets: List[str] = []
    blocked_targets: Dict[str, str] = {}
    runway_map: Dict[str, Optional[float]] = {}

    for t in targets:
        spec = ACCELERATOR_CATALOG[t]
        min_needed = spec.est_cu_per_hr * policy.min_bill_hours
        if spendable is None:
            allowed_targets.append(t)
            runway_map[t] = None
            continue
        runway_map[t] = round(spendable / spec.est_cu_per_hr, 2)
        if spendable < min_needed:
            blocked_targets[t] = (
                f"need >= {min_needed:.2f} CU for {policy.min_bill_hours * 60:.0f}m "
                f"on {spec.label}, spendable={spendable:.2f} CU"
            )
        else:
            allowed_targets.append(t)
            if runway_map[t] is not None and runway_map[t] < policy.warn_runway_hours:
                warnings.append(
                    f"{spec.label} projected runway is {runway_map[t]:.2f}h "
                    f"at ~{spec.est_cu_per_hr:.1f} CU/hr (est.)."
                )

    if not allowed_targets:
        reason = (
            f"No target fits inside spendable budget ({spendable:.2f} CU; "
            f"max_units={policy.max_units}, reserve={policy.min_reserve_units:.2f})."
        )
        return BudgetDecision(
            allowed=False,
            allowed_targets=[],
            blocked_targets=blocked_targets,
            spendable_units=spendable,
            projected_runway_hours=runway_map,
            warnings=warnings,
            reason=reason,
        )

    return BudgetDecision(
        allowed=True,
        allowed_targets=allowed_targets,
        blocked_targets=blocked_targets,
        spendable_units=spendable,
        projected_runway_hours=runway_map,
        warnings=warnings,
        reason=None,
    )


# ---------------------------------------------------------------------------
# Error Classification, Circuit Breakers & Decorrelated Jittered Backoff
# ---------------------------------------------------------------------------

class ErrorClass(str, Enum):
    AUTH_EXPIRED = "auth_expired"
    QUOTA_EXHAUSTED = "quota_exhausted"
    RATE_LIMITED = "rate_limited"
    CAPACITY_DENIED = "capacity_denied"
    TRANSIENT = "transient"
    CLIENT_TIMEOUT = "client_timeout"
    ALREADY_HOLDING = "already_holding"  # HTTP 412: the account holds a TPU, or too many machines
    ACCOUNT_BLOCKED = "account_blocked"  # Colab's result code 5: stop asking
    UNKNOWN = "unknown"


_RE_HTTP_STATUS = re.compile(r"(?:^|[^\d.])(401|403|412|429|502|503|504)(?:$|[^\d])")
_RE_RETRY_AFTER = re.compile(r"(?i)retry[-_ ]after\s*[:=]\s*(\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class ClassifiedError:
    error_class: ErrorClass
    http_status: Optional[str] = None
    retry_after_s: Optional[float] = None
    remediation: Optional[str] = None
    summary: str = ""


def classify_error(rc: int, output: str) -> ClassifiedError:
    cleaned = strip_ansi(output or "")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip() and "starship::print" not in ln]
    summary = lines[-1][:220] if lines else f"rc={rc}"
    low = cleaned.lower()

    mh = _RE_HTTP_STATUS.search(cleaned)
    http_code = mh.group(1) if mh else None
    mra = _RE_RETRY_AFTER.search(cleaned)
    retry_after = float(mra.group(1)) if mra else None

    if (
        http_code in ("401", "403")
        or any(
            tok in low
            for tok in (
                "invalid_grant",
                "401 unauthorized",
                "403 forbidden",
                "unauthenticated",
                "not authenticated",
                "token expired",
                "re-authenticate",
                "authentication required",
                "login required",
                "credentials expired",
            )
        )
    ):
        return ClassifiedError(
            error_class=ErrorClass.AUTH_EXPIRED,
            http_status=http_code,
            remediation=AUTH_RECOVERY_CMD,
            summary=summary,
        )

    if http_code == "412" or "precondition failed" in low or "too many active sessions" in low:
        return ClassifiedError(
            error_class=ErrorClass.ALREADY_HOLDING,
            http_status="412",
            summary=summary,
        )

    if rc == 124 or any(tok in low for tok in ("client timeout", "timeout after", "timed out")):
        return ClassifiedError(
            error_class=ErrorClass.CLIENT_TIMEOUT,
            http_status=http_code,
            summary=summary,
        )

    if http_code == "429" or any(
        tok in low for tok in ("too many requests", "rate limit", "throttl")
    ):
        return ClassifiedError(
            error_class=ErrorClass.RATE_LIMITED,
            http_status=http_code or "429",
            retry_after_s=retry_after,
            summary=summary,
        )

    if any(
        tok in low
        for tok in (
            "quota exceeded",
            "quota_exhausted",
            "resource exhausted",
            "resource_exhausted",
            "usage limit",
            "insufficient compute units",
            "out of compute units",
            "billing account",
        )
    ):
        return ClassifiedError(
            error_class=ErrorClass.QUOTA_EXHAUSTED,
            http_status=http_code,
            summary=summary,
        )

    if http_code in ("502", "503", "504") or any(
        tok in low
        for tok in (
            "service unavailable",
            "bad gateway",
            "gateway timeout",
            "gateway time-out",
            "no capacity",
            "out of capacity",
            "cannot allocate",
            "temporarily unavailable",
            "backend unavailable",
        )
    ):
        return ClassifiedError(
            error_class=ErrorClass.CAPACITY_DENIED,
            http_status=http_code or "503",
            summary=summary,
        )

    if any(
        tok in low
        for tok in (
            "connection reset",
            "connection refused",
            "connection aborted",
            "broken pipe",
            "temporary failure",
            "name resolution",
            "ssl error",
            "unexpected eof",
            "network is unreachable",
        )
    ):
        return ClassifiedError(
            error_class=ErrorClass.TRANSIENT,
            http_status=http_code,
            summary=summary,
        )

    return ClassifiedError(
        error_class=ErrorClass.UNKNOWN,
        http_status=http_code,
        summary=summary,
    )


@dataclass
class Answer:
    """How a request for a machine ended."""

    rc: int
    out: str
    elapsed: float
    status: Optional[int] = None  # HTTP status, when known
    outcome: Optional[int] = None  # Colab's own result code, when the answer had one
    endpoint: Optional[str] = None
    session: Optional[str] = None
    sent: bool = True  # False: it failed before the request itself, so Google never got one


# Google needs 30 s to turn a GPU request down and 240 s for a TPU. Anything faster was never tried.
QUICK_ANSWER_S = 10.0


def classify_answer(ans: Answer) -> ClassifiedError:
    """What an unsuccessful request means, including what only its timing and Colab's result code show."""
    if ans.outcome == 5:
        return ClassifiedError(
            error_class=ErrorClass.ACCOUNT_BLOCKED,
            http_status=str(ans.status) if ans.status else None,
            remediation="open https://colab.research.google.com in a browser and see what it says about the account",
            summary="Colab has blocked this account from getting machines",
        )
    if ans.outcome in (1, 2):
        what = "this accelerator is not in the account's quota" if ans.outcome == 1 else "the account's usage time is used up"
        return ClassifiedError(ErrorClass.QUOTA_EXHAUSTED, str(ans.status) if ans.status else None, summary=what)
    err = classify_error(ans.rc, ans.out)
    if err.error_class == ErrorClass.CAPACITY_DENIED and err.http_status == "503" and ans.elapsed < QUICK_ANSWER_S:
        return ClassifiedError(ErrorClass.RATE_LIMITED, "503", summary="refused at once: too many requests in the last half hour")
    return err


class RequestPacer:
    """Keeps requests inside what Google accepts, also across restarts and between several hunters.

    TPU: a half-hour window starts with the first request (or the first after ten quiet minutes), and Google
    works on 6 requests in each, v5e1 and v6e1 together. That fits all 713 logged requests. Requests
    301 s apart can never exceed it, wherever the window starts. Refused requests do not count.
    GPU: refusals came in waves with no exact rule, so requests are a minute apart and refusals lengthen the pause.
    """

    GAP_S = {"tpu": 301.0, "gpu": 60.0}
    PAUSE_S = {"tpu": 120.0, "gpu": 180.0}
    LONGEST_PAUSE_S = {"tpu": 120.0, "gpu": 720.0}

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self._state: Dict[str, Dict[str, float]] = {}

    def _load(self) -> Dict[str, Dict[str, float]]:
        """What this process knows, and what other hunters have written since."""
        if self.path is not None:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                others = {k: {a: float(b) for a, b in v.items()} for k, v in data.items()}
            except (OSError, ValueError, TypeError, AttributeError):
                others = {}  # not there yet, or unreadable
            for kind, theirs in others.items():
                mine = self._state.setdefault(kind, {})
                for name in ("last", "pause_until"):
                    mine[name] = max(mine.get(name, 0.0), theirs.get(name, 0.0))
        return self._state

    def _set(self, kind: str, **values: float) -> None:
        self._load().setdefault(kind, {}).update(values)
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self._state), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass

    def next_start(self, kind: str, now: float) -> float:
        """When the next request may start. In the past means now."""
        s = self._load().get(kind, {})
        after_last = s.get("last", 0.0) + self.GAP_S[kind]
        after_pause = s.get("pause_until", 0.0)
        # A time further ahead than any rule allows comes from a clock that was changed.
        return max(
            after_last if after_last <= now + self.GAP_S[kind] else 0.0,
            after_pause if after_pause <= now + self.LONGEST_PAUSE_S[kind] else 0.0,
        )

    def started(self, kind: str, now: float) -> None:
        self._set(kind, last=now)

    def refused(self, kind: str, now: float) -> None:
        """Turned down within a second: others have used up the window."""
        n = self._load().get(kind, {}).get("refusals", 0.0) + 1
        pause = min(self.LONGEST_PAUSE_S[kind], self.PAUSE_S[kind] * 2 ** (n - 1))
        self._set(kind, last=0.0, refusals=n, pause_until=now + pause)

    def not_counted(self, kind: str) -> None:
        """Turned down because the account holds a machine; that uses up nothing."""
        self._set(kind, last=0.0)

    def worked_on(self, kind: str) -> None:
        self._set(kind, refusals=0.0)


def decorrelated_jitter_wait(
    prev_wait: float,
    base_wait: float,
    max_wait: float,
    rng: Optional[random.Random] = None,
    *,
    min_wait: float = 1.0,
) -> float:
    """AWS-style decorrelated jitter backoff bounded within [min_wait, max_wait]."""
    r = rng if rng is not None else random
    low = max(min_wait, min(base_wait, max_wait))
    high = max(low, min(max_wait, max(prev_wait, base_wait) * 3.0))
    return round(min(max_wait, r.uniform(low, high)), 3)


class CircuitBreaker:
    """Per-target error-class circuit breaker (CLOSED -> OPEN -> HALF_OPEN)."""

    def __init__(
        self,
        *,
        quota_cooldown_s: float = 300.0,
        rate_limit_floor_s: float = 60.0,
        transient_fast_retries: int = 3,
    ) -> None:
        self.quota_cooldown_s = max(1.0, quota_cooldown_s)
        self.rate_limit_floor_s = max(1.0, rate_limit_floor_s)
        self.transient_fast_retries = max(0, transient_fast_retries)
        self.state: str = "closed"  # "closed" | "open" | "half_open"
        self.open_until: float = 0.0
        self.open_count: int = 0
        self.consecutive_transients: int = 0
        self.consecutive_denials: int = 0
        self.last_error_class: Optional[ErrorClass] = None

    def allow_request(self, now: float) -> Tuple[bool, Optional[str], float]:
        if self.state == "open":
            if now >= self.open_until:
                self.state = "half_open"
                return True, "half_open", 0.0
            return False, None, max(0.0, self.open_until - now)
        return True, None, 0.0

    def record_success(self) -> Optional[str]:
        changed = "closed" if self.state != "closed" else None
        self.state = "closed"
        self.open_until = 0.0
        self.open_count = 0
        self.consecutive_transients = 0
        self.consecutive_denials = 0
        self.last_error_class = None
        return changed

    def record_failure(
        self,
        classified: ClassifiedError,
        now: float,
        prev_wait: float,
        base_wait: float,
        max_wait: float,
        rng: Optional[random.Random] = None,
    ) -> Tuple[float, Optional[str]]:
        """Update breaker state and return (next_wait_seconds, state_transition)."""
        self.last_error_class = classified.error_class
        ec = classified.error_class
        transition: Optional[str] = None

        if ec == ErrorClass.QUOTA_EXHAUSTED:
            self.open_count += 1
            self.consecutive_transients = 0
            cooldown = min(1800.0, self.quota_cooldown_s * (2 ** min(self.open_count - 1, 3)))
            self.state = "open"
            self.open_until = now + cooldown
            transition = "open"
            return cooldown, transition

        if ec == ErrorClass.RATE_LIMITED:
            self.open_count += 1
            self.consecutive_transients = 0
            floor = classified.retry_after_s if classified.retry_after_s is not None else max(
                self.rate_limit_floor_s, prev_wait * 2.0
            )
            delay = min(1800.0, max(1.0, max(floor, base_wait) if classified.retry_after_s is None else classified.retry_after_s))
            self.state = "open"
            self.open_until = now + delay
            transition = "open"
            return round(delay, 3), transition

        if ec == ErrorClass.TRANSIENT:
            self.consecutive_transients += 1
            if self.state == "half_open":
                self.state = "open"
                self.open_until = now + base_wait
                return round(base_wait, 3), "open"
            if self.consecutive_transients <= self.transient_fast_retries:
                fast = max(1.0, min(base_wait * 0.4, 8.0))
                r = rng if rng is not None else random
                return round(r.uniform(max(0.5, fast * 0.5), fast), 3), None
            return decorrelated_jitter_wait(prev_wait, base_wait, max_wait, rng), None

        if ec == ErrorClass.CLIENT_TIMEOUT:
            self.consecutive_transients = 0
            return min(10.0, max(2.0, base_wait)), None

        # CAPACITY_DENIED or UNKNOWN
        self.consecutive_transients = 0
        self.consecutive_denials += 1
        if self.state == "half_open":
            self.state = "closed"
            transition = "closed"
        return decorrelated_jitter_wait(prev_wait, base_wait, max_wait, rng), transition


# ---------------------------------------------------------------------------
# Online Bayesian / Thompson-Sampling Availability Model
# ---------------------------------------------------------------------------

def _beta_ci_approx(alpha: float, beta: float, z: float = 1.6449) -> Tuple[float, float]:
    """90% credible interval approximation using exact Beta mean/variance clamped to [0, 1]."""
    total = alpha + beta
    mean = alpha / total
    var = (alpha * beta) / (total * total * (total + 1.0))
    half = z * math.sqrt(max(0.0, var))
    return (max(0.0, round(mean - half, 4)), min(1.0, round(mean + half, 4)))


class BayesianAvailabilityModel:
    """Hierarchical Beta-Binomial model over (target, weekday, hour) with exponential decay."""

    def __init__(
        self,
        *,
        prior_alpha: float = 1.0,
        prior_beta: float = 2.0,
        hour_shrinkage: float = 3.0,
        dow_shrinkage: float = 2.0,
        half_life_days: float = 7.0,
    ) -> None:
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.hour_shrinkage = hour_shrinkage
        self.dow_shrinkage = dow_shrinkage
        self.half_life_days = max(0.1, half_life_days)
        # Weighted (successes, failures)
        self._global: Dict[str, List[float]] = {}
        self._by_hour: Dict[Tuple[str, int], List[float]] = {}
        self._by_dow_hour: Dict[Tuple[str, int, int], List[float]] = {}

    def _decay_weight(self, obs_epoch: Optional[float], now_epoch: float) -> float:
        if obs_epoch is None or obs_epoch <= 0:
            return 0.5  # gentle fallback weight for legacy records without epoch
        age_days = max(0.0, (now_epoch - obs_epoch) / 86400.0)
        return math.exp(-math.log(2.0) * age_days / self.half_life_days)

    def update(
        self,
        target: str,
        hour: int,
        successes: float,
        failures: float,
        *,
        weekday: Optional[int] = None,
        weight: float = 1.0,
    ) -> None:
        t = normalize_target_key(target)
        h = int(hour) % 24
        s = max(0.0, float(successes)) * max(0.0, float(weight))
        f = max(0.0, float(failures)) * max(0.0, float(weight))
        if s == 0.0 and f == 0.0:
            return
        g = self._global.setdefault(t, [0.0, 0.0])
        g[0] += s
        g[1] += f
        bh = self._by_hour.setdefault((t, h), [0.0, 0.0])
        bh[0] += s
        bh[1] += f
        if weekday is not None:
            d = int(weekday) % 7
            bdh = self._by_dow_hour.setdefault((t, d, h), [0.0, 0.0])
            bdh[0] += s
            bdh[1] += f

    def ingest_history_records(
        self,
        records: Iterable[Dict[str, Any]],
        *,
        now_epoch: Optional[float] = None,
    ) -> int:
        now = now_epoch if now_epoch is not None else time.time()
        ingested = 0
        for rec in records:
            if not isinstance(rec, dict):
                continue
            obs_epoch = rec.get("epoch") or rec.get("ts_epoch")
            try:
                obs_f = float(obs_epoch) if obs_epoch is not None else None
            except (TypeError, ValueError):
                obs_f = None
            weight = self._decay_weight(obs_f, now)
            weekday = rec.get("weekday")
            if weekday is None and obs_f is not None:
                weekday = datetime.fromtimestamp(obs_f).weekday()

            # Rich hunter format: {"by_target_hour": [[target, dow, hour, tries, locks], ...]}
            rich = rec.get("by_target_hour")
            if isinstance(rich, list) and rich:
                for row in rich:
                    if isinstance(row, (list, tuple)) and len(row) >= 5:
                        tk, d, h, tries, locks = row[:5]
                        self.update(
                            str(tk),
                            int(h),
                            float(locks),
                            max(0.0, float(tries) - float(locks)),
                            weekday=int(d) if d is not None else None,
                            weight=weight,
                        )
                        ingested += 1
                continue

            # Legacy Rust GUI HuntRecord format: {"targets": [...], "by_hour": [[h, tries, locks], ...]}
            by_hour = rec.get("by_hour")
            targets = rec.get("targets") or []
            locked_key = rec.get("locked_key")
            if not isinstance(by_hour, list) or not targets:
                continue
            per_target = 1.0 / max(1, len(targets))
            for slot in by_hour:
                if not (isinstance(slot, (list, tuple)) and len(slot) >= 3):
                    continue
                h, tries, locks = int(slot[0]), float(slot[1]), float(slot[2])
                for tk in targets:
                    t_locks = float(locks) if (locked_key and normalize_target_key(str(tk)) == normalize_target_key(str(locked_key))) else (float(locks) * per_target if not locked_key else 0.0)
                    t_tries = tries * per_target
                    t_fails = max(0.0, t_tries - t_locks)
                    self.update(
                        str(tk),
                        h,
                        t_locks,
                        t_fails,
                        weekday=int(weekday) if weekday is not None else None,
                        weight=weight,
                    )
                    ingested += 1
        return ingested

    def posterior(
        self,
        target: str,
        *,
        hour: Optional[int] = None,
        weekday: Optional[int] = None,
    ) -> Tuple[float, float, float]:
        """Return (alpha_post, beta_post, effective_sample_size)."""
        t = normalize_target_key(target)
        gs, gf = self._global.get(t, [0.0, 0.0])
        a = self.prior_alpha + gs
        b = self.prior_beta + gf
        eff_n = gs + gf

        if hour is not None:
            h = int(hour) % 24
            g_mean = a / (a + b)
            hs, hf = self._by_hour.get((t, h), [0.0, 0.0])
            a = g_mean * self.hour_shrinkage + hs
            b = (1.0 - g_mean) * self.hour_shrinkage + hf
            eff_n = hs + hf

            if weekday is not None:
                d = int(weekday) % 7
                h_mean = a / (a + b)
                ds, df = self._by_dow_hour.get((t, d, h), [0.0, 0.0])
                a = h_mean * self.dow_shrinkage + ds
                b = (1.0 - h_mean) * self.dow_shrinkage + df
                eff_n = ds + df

        return max(1e-3, a), max(1e-3, b), eff_n

    def posterior_stats(
        self,
        target: str,
        *,
        hour: Optional[int] = None,
        weekday: Optional[int] = None,
    ) -> Dict[str, Any]:
        a, b, eff_n = self.posterior(target, hour=hour, weekday=weekday)
        mean = a / (a + b)
        lo, hi = _beta_ci_approx(a, b)
        return {
            "target": normalize_target_key(target),
            "weekday": weekday,
            "hour": hour,
            "mean": round(mean, 4),
            "ci_low": lo,
            "ci_high": hi,
            "alpha": round(a, 3),
            "beta": round(b, 3),
            "eff_n": round(eff_n, 2),
        }

    def sample_score(
        self,
        target: str,
        *,
        hour: int,
        weekday: int,
        rng: Optional[random.Random] = None,
        cost_weight: float = 0.0,
        max_tflops_per_cu: Optional[float] = None,
    ) -> float:
        r = rng if rng is not None else random
        a, b, _ = self.posterior(target, hour=hour, weekday=weekday)
        p_avail = r.betavariate(a, b)
        if cost_weight <= 0.0:
            return p_avail
        spec = ACCELERATOR_CATALOG.get(normalize_target_key(target))
        if spec is None:
            return p_avail
        denom = max_tflops_per_cu or max(s.tflops_per_cu for s in ACCELERATOR_CATALOG.values())
        eff_norm = min(1.0, spec.tflops_per_cu / max(denom, 1e-6))
        return p_avail * ((1.0 - cost_weight) + cost_weight * eff_norm)

    def rank_targets(
        self,
        targets: Sequence[str],
        *,
        when_epoch: Optional[float] = None,
        use_thompson: bool = True,
        cost_weight: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> List[Tuple[str, float]]:
        dt = datetime.fromtimestamp(when_epoch) if when_epoch is not None else datetime.now()
        max_eff = max(
            (ACCELERATOR_CATALOG[t].tflops_per_cu for t in targets if t in ACCELERATOR_CATALOG),
            default=1.0,
        )
        scored: List[Tuple[str, float]] = []
        for t in targets:
            if use_thompson:
                sc = self.sample_score(
                    t,
                    hour=dt.hour,
                    weekday=dt.weekday(),
                    rng=rng,
                    cost_weight=cost_weight,
                    max_tflops_per_cu=max_eff,
                )
            else:
                st = self.posterior_stats(t, hour=dt.hour, weekday=dt.weekday())
                spec = ACCELERATOR_CATALOG[t]
                eff_norm = spec.tflops_per_cu / max(max_eff, 1e-6)
                sc = st["mean"] * ((1.0 - cost_weight) + cost_weight * eff_norm)
            scored.append((t, round(sc, 4)))
        scored.sort(key=lambda pair: (-pair[1], ACCELERATOR_CATALOG[pair[0]].rank))
        return scored

    def best_windows(self, target: str, *, top_k: int = 5) -> List[Dict[str, Any]]:
        rows = [
            self.posterior_stats(target, hour=h)
            for h in range(24)
        ]
        rows.sort(key=lambda r: (r["mean"], r["eff_n"]), reverse=True)
        return rows[: max(1, top_k)]

    def heatmap(self, target: str) -> List[List[float]]:
        """Return 7x24 matrix (weekday Mon=0..Sun=6 x hour 0..23) of posterior means."""
        return [
            [
                round(self.posterior(target, hour=h, weekday=d)[0] / sum(self.posterior(target, hour=h, weekday=d)[:2]), 4)
                for h in range(24)
            ]
            for d in range(7)
        ]


def load_ledger(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return out


def append_ledger(path: Path, record: Dict[str, Any]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Post-Lock Hardware Verification
# ---------------------------------------------------------------------------

HW_PROBE_CODE = r"""
import json, subprocess

info = {"ok": True, "platform": "unknown", "device_kind": "", "device_count": 0,
        "memory_gib": 0.0, "tensor_ok": False, "host_free": "", "disk_content": "", "errors": []}

info["host_free"] = subprocess.getoutput("free -h | sed -n 2p").strip()
info["disk_content"] = subprocess.getoutput("df -h /content | tail -n 1").strip()

smi = subprocess.getoutput(
    "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null"
).strip()
if smi and "not found" not in smi.lower() and "failed" not in smi.lower():
    first = smi.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    info["platform"] = "gpu"
    info["device_kind"] = parts[0] if parts else ""
    info["device_count"] = len(smi.splitlines())
    if len(parts) >= 2:
        try:
            info["memory_gib"] = round(float(parts[1]) / 1024.0, 2)
        except ValueError:
            pass
    if len(parts) >= 3:
        info["driver"] = parts[2]
    try:
        import torch
        x = torch.ones((64, 64), device="cuda", dtype=torch.float16)
        y = (x @ x).sum().item()
        info["tensor_ok"] = abs(y - 64.0 * 64.0 * 64.0) < 1e-1
        del x, y
    except Exception as e:
        info["errors"].append(f"torch_probe:{e}")

try:
    import jax
    import jax.numpy as jnp
    devs = jax.devices()
    if devs:
        d0 = devs[0]
        if info["platform"] == "unknown" or d0.platform == "tpu":
            info["platform"] = d0.platform
            info["device_kind"] = str(getattr(d0, "device_kind", d0.platform))
            info["device_count"] = len(devs)
        ms = d0.memory_stats() if hasattr(d0, "memory_stats") else None
        if isinstance(ms, dict) and ms.get("bytes_limit"):
            info["memory_gib"] = round(float(ms["bytes_limit"]) / (1024.0 ** 3), 2)
        if not info["tensor_ok"]:
            a = jnp.ones((64, 64), dtype=jnp.bfloat16)
            val = float((a @ a).sum())
            info["tensor_ok"] = abs(val - 64.0 * 64.0 * 64.0) < 16.0
except Exception as e:
    info["errors"].append(f"jax_probe:{e}")

print("__TRILL_HW_PROBE__:" + json.dumps(info))
"""

# JAX keeps a TPU for as long as its process lives. In a process of its own the check leaves the chip free
# for whatever starts next.
HW_PROBE_RUNNER = (
    "import subprocess, sys\n"
    f"p = subprocess.run([sys.executable, '-c', {HW_PROBE_CODE!r}], capture_output=True, text=True, timeout=100)\n"
    f"print(p.stdout[-8000:] if {HW_PROBE_MARKER!r} in p.stdout else p.stderr[-1500:])\n"
)


@dataclass
class HardwareProbeResult:
    ok: bool
    platform: str = "unknown"
    device_kind: str = ""
    device_count: int = 0
    memory_gib: float = 0.0
    tensor_ok: bool = False
    reason: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    # False: not certainly the wrong chip. None was seen, or the right one failed the test calculation, and
    # either can be the check's own fault. Such a machine is kept.
    conclusive: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def evaluate_hardware_probe(
    target_key: str,
    probe: Dict[str, Any],
    *,
    min_memory_gib_override: Optional[float] = None,
) -> HardwareProbeResult:
    spec = ACCELERATOR_CATALOG[normalize_target_key(target_key)]
    platform = str(probe.get("platform", "unknown")).lower()
    kind = str(probe.get("device_kind", ""))
    kind_low = kind.lower()
    count = int(probe.get("device_count", 0) or 0)
    mem_gib = float(probe.get("memory_gib", 0.0) or 0.0)
    tensor_ok = bool(probe.get("tensor_ok", False))
    min_mem = min_memory_gib_override if min_memory_gib_override is not None else spec.min_healthy_gib

    if count <= 0 or platform == "cpu" or platform == "unknown":
        return HardwareProbeResult(
            ok=False,
            platform=platform,
            device_kind=kind,
            device_count=count,
            memory_gib=mem_gib,
            tensor_ok=tensor_ok,
            reason=f"Expected {spec.label} ({spec.kind}), got platform={platform} kind={kind!r} count={count}",
            raw=probe,
            conclusive=False,
        )

    if platform != spec.kind:
        return HardwareProbeResult(
            ok=False,
            platform=platform,
            device_kind=kind,
            device_count=count,
            memory_gib=mem_gib,
            tensor_ok=tensor_ok,
            reason=f"Platform mismatch: expected {spec.kind} ({spec.label}), got {platform} ({kind!r})",
            raw=probe,
        )

    if any(tok in kind_low for tok in spec.reject_tokens):
        return HardwareProbeResult(
            ok=False,
            platform=platform,
            device_kind=kind,
            device_count=count,
            memory_gib=mem_gib,
            tensor_ok=tensor_ok,
            reason=f"Downgraded chip detected: expected {spec.label}, got {kind!r}",
            raw=probe,
        )

    if not any(tok in kind_low for tok in spec.match_tokens):
        return HardwareProbeResult(
            ok=False,
            platform=platform,
            device_kind=kind,
            device_count=count,
            memory_gib=mem_gib,
            tensor_ok=tensor_ok,
            reason=f"Unexpected chip: expected {spec.label}, got {kind!r}",
            raw=probe,
        )

    if mem_gib > 0.0 and mem_gib < min_mem:
        return HardwareProbeResult(
            ok=False,
            platform=platform,
            device_kind=kind,
            device_count=count,
            memory_gib=mem_gib,
            tensor_ok=tensor_ok,
            reason=f"Insufficient HBM/VRAM: got {mem_gib:.2f} GiB, need >= {min_mem:.2f} GiB for {spec.label}",
            raw=probe,
        )

    if not tensor_ok:
        return HardwareProbeResult(
            ok=False,
            platform=platform,
            device_kind=kind,
            device_count=count,
            memory_gib=mem_gib,
            tensor_ok=False,
            reason=f"Tensor sanity probe failed on {kind!r} (errors={probe.get('errors')})",
            raw=probe,
            conclusive=False,
        )

    return HardwareProbeResult(
        ok=True,
        platform=platform,
        device_kind=kind,
        device_count=count,
        memory_gib=mem_gib,
        tensor_ok=True,
        raw=probe,
    )


def verify_attached_hardware(
    backend: "ColabBackend",
    target_key: str,
    session_name: str,
    *,
    min_memory_gib_override: Optional[float] = None,
) -> HardwareProbeResult:
    """Probe and validate an attached Colab runtime's chip identity, HBM floor & tensor health."""
    raw = backend.probe_hardware(session_name, target_key)
    return evaluate_hardware_probe(
        target_key,
        raw,
        min_memory_gib_override=min_memory_gib_override,
    )


# ---------------------------------------------------------------------------
# Backend Protocol: Live Colab CLI & Offline Fault-Injection Simulator
# ---------------------------------------------------------------------------

class PendingRequest(Protocol):
    """A request for a machine that Google is working on."""

    def poll(self) -> Optional[Answer]: ...  # None while there is no answer


class ColabBackend(Protocol):
    tick_s: float  # how long the hunt sleeps between two steps

    def now(self) -> float: ...
    def sleep(self, seconds: float, stop_event: threading.Event) -> None: ...
    def usage(self) -> UsageSnapshot: ...
    def look(self) -> Optional[List[SessionEntry]]: ...  # the account's machines; None if that could not be read
    def list_sessions(self) -> List[SessionEntry]: ...
    def adopt_session(self, target_key: str, session_name: str, endpoint: str = "") -> Tuple[bool, str]: ...
    def begin_request(self, target_key: str, session_name: str, limit_s: float) -> PendingRequest: ...
    def close(self) -> None: ...
    def allocate(
        self,
        target_key: str,
        session_name: str,
        request_timeout: int,
        stop_event: threading.Event,
    ) -> Tuple[int, str, float]: ...
    def stop_session(self, session_name: str) -> Tuple[bool, str]: ...
    def probe_hardware(self, session_name: str, target_key: str) -> Dict[str, Any]: ...
    def run_hook(
        self,
        cmd: str,
        timeout: int,
        env: Dict[str, str],
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Tuple[int, str]: ...
    def send_webhook(self, url: str, payload: Dict[str, Any]) -> Tuple[bool, str]: ...


def _own_process_group() -> Dict[str, Any]:
    """Popen arguments that keep Ctrl-C in the terminal away from a child."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


class ColabBridge:
    """The hunter's end of colab_bridge.py: one process that talks to Colab with the `colab` tool's own code."""

    def __init__(self, python: str, script: Optional[Path] = None) -> None:
        script = script or Path(__file__).resolve().with_name("colab_bridge.py")
        self._proc = subprocess.Popen(
            [python, "-u", str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=tool_env(PYTHONUTF8="1"),
            **_own_process_group(),
        )
        self._ids = itertools.count(1)
        self._answers: Dict[Any, Dict[str, Any]] = {}
        self._changed = threading.Condition()
        self._messages: collections.deque[str] = collections.deque(maxlen=20)
        threading.Thread(target=self._read_answers, daemon=True).start()
        threading.Thread(target=self._read_messages, daemon=True).start()
        if self.wait(0, 30.0) is None:
            self.close()
            raise RuntimeError(" ".join(self._messages)[-300:] or "it did not start")

    def _read_answers(self) -> None:
        for line in self._proc.stdout or ():
            try:
                answer = json.loads(line)
            except ValueError:
                continue
            with self._changed:
                self._answers[answer.get("id")] = answer
                self._changed.notify_all()
        self._proc.wait()
        with self._changed:
            self._changed.notify_all()

    def _read_messages(self) -> None:
        for line in self._proc.stderr or ():
            self._messages.append(line.strip())

    @property
    def alive(self) -> bool:
        return self._proc.poll() is None

    def send(self, do: str, **args: Any) -> int:
        n = next(self._ids)
        try:
            self._proc.stdin.write(json.dumps({"id": n, "do": do, **args}) + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError):
            pass  # it has ended; whoever waits for the answer finds out
        return n

    def take(self, n: int) -> Optional[Dict[str, Any]]:
        with self._changed:
            return self._answers.pop(n, None)

    def wait(self, n: int, timeout: float) -> Optional[Dict[str, Any]]:
        with self._changed:
            self._changed.wait_for(lambda: n in self._answers or not self.alive, timeout)
            return self._answers.pop(n, None)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._proc.stdin.close()
        try:
            self._proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._proc.kill()


class _BridgeRequest:
    def __init__(self, bridge: ColabBridge, target_key: str, session_name: str, limit_s: float) -> None:
        self._bridge, self._limit_s, self._t0 = bridge, limit_s, time.monotonic()
        self._id = bridge.send("ask", accelerator=target_key.upper(), session=session_name)

    def poll(self) -> Optional[Answer]:
        alive = self._bridge.alive  # before looking, so that a last answer is not missed
        got, waited = self._bridge.take(self._id), time.monotonic() - self._t0
        if got is None:
            if not alive:
                return Answer(1, "connection aborted: the line to Colab has ended", waited)
            return Answer(124, f"TIMEOUT after {self._limit_s:.0f}s", waited) if waited >= self._limit_s else None
        seconds = float(got.get("seconds", waited))
        if "endpoint" in got:
            return Answer(0, f"Allocated {got['endpoint']}", seconds, 200, None, got["endpoint"], got["session"])
        return Answer(1, str(got.get("error", "no answer")), seconds, got.get("status"), got.get("outcome"), sent=got.get("sent", True))


class _CommandRequest:
    """The same with `colab new`, for a version of the tool that the bridge cannot use."""

    def __init__(self, backend: "LiveColabBackend", target_key: str, session_name: str, limit_s: float) -> None:
        self._answer: Optional[Answer] = None

        def ask() -> None:
            rc, out, elapsed = backend.allocate(target_key, session_name, int(limit_s), threading.Event())
            self._answer = Answer(rc, out, elapsed)

        threading.Thread(target=ask, daemon=True).start()

    def poll(self) -> Optional[Answer]:
        return self._answer


class LiveColabBackend:
    """The real Colab: over the bridge, or with the `colab` commands where the bridge does not work."""

    tick_s = 0.5

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_procs: List[subprocess.Popen[str]] = []
        self._bridge: Optional[ColabBridge] = None
        self._no_bridge_before = 0.0
        self.bridge_problem: Optional[str] = None

    def _line(self) -> Optional[ColabBridge]:
        """The bridge, started again if it has ended; None while it does not work here."""
        if self._bridge is not None and self._bridge.alive:
            return self._bridge
        if time.monotonic() < self._no_bridge_before:
            return None
        try:
            python = find_colab_python()
            if python is None:
                raise RuntimeError("the Python of the `colab` tool was not found")
            self._bridge = ColabBridge(python)
            self.bridge_problem = None
        except (OSError, RuntimeError) as exc:
            self._bridge = None
            self._no_bridge_before = time.monotonic() + 300.0
            self.bridge_problem = str(exc)[-200:]
        return self._bridge

    def close(self) -> None:
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None

    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float, stop_event: threading.Event) -> None:
        end = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < end and not stop_event.is_set():
            step = min(0.25, max(0.01, end - time.monotonic()))
            stop_event.wait(step)

    def _run(self, cmd: List[str], timeout: int = 45, env: Optional[Dict[str, str]] = None, stdin_text: Optional[str] = None) -> Tuple[int, str]:
        try:
            p = subprocess.run(
                cmd,
                input=stdin_text,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env if env is not None else tool_env(),
            )
            return p.returncode, (p.stdout or "").strip()
        except subprocess.TimeoutExpired:
            return 124, f"TIMEOUT after {timeout}s"
        except Exception as exc:
            return 1, f"ERROR: {exc}"

    def _kill_proc_tree(self, proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def kill_all_active(self) -> None:
        with self._lock:
            procs = list(self._active_procs)
        for p in procs:
            self._kill_proc_tree(p)

    def usage(self) -> UsageSnapshot:
        rc, out = self._run(["colab", "usage"], timeout=30)
        if rc != 0:
            snap = parse_usage_text(out)
            if not snap.ok:
                snap.error = out.splitlines()[-1][:200] if out.strip() else f"rc={rc}"
            return snap
        return parse_usage_text(out)

    def look(self) -> Optional[List[SessionEntry]]:
        bridge = self._line()
        if bridge is None:
            rc, out = self._run(["colab", "sessions"], timeout=30)
            return parse_sessions_text(out) if rc == 0 else None
        got = bridge.wait(bridge.send("list"), 45.0)
        if got is None or "machines" not in got:
            return None
        return [
            SessionEntry(
                name=m["name"],
                endpoint=m["endpoint"],
                hardware=m["accelerator"],
                shape=m["shape"],
                variant=m["variant"],
                orphan=m["name"] == "?",
                hw_key=normalize_target_key(m["accelerator"]),
            )
            for m in got["machines"]
        ]

    def list_sessions(self) -> List[SessionEntry]:
        return self.look() or []

    def adopt_session(self, target_key: str, session_name: str, endpoint: str = "") -> Tuple[bool, str]:
        bridge = self._line()
        if bridge is None or not endpoint:
            py = find_colab_python() or sys.executable
            rc, out = self._run([py, "-c", ADOPT_CODE, session_name, target_key.upper(), endpoint], timeout=30)
            return rc == 0, out
        got = bridge.wait(bridge.send("adopt", endpoint=endpoint, session=session_name), 45.0) or {}
        if "session" not in got:
            return False, str(got.get("error", "no answer"))
        return True, f"ADOPTED name={got['session']} endpoint={endpoint} accelerator={target_key.upper()}"

    def begin_request(self, target_key: str, session_name: str, limit_s: float) -> PendingRequest:
        bridge = self._line()
        if bridge is None:
            return _CommandRequest(self, target_key, session_name, limit_s)
        return _BridgeRequest(bridge, target_key, session_name, limit_s + 10.0)

    def allocate(
        self,
        target_key: str,
        session_name: str,
        request_timeout: int,
        stop_event: threading.Event,
    ) -> Tuple[int, str, float]:
        spec = ACCELERATOR_CATALOG[target_key]
        cmd = ["colab", "new", *spec.colab_flags, "-s", session_name]
        env = make_colab_env(request_timeout)
        kwargs: Dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
            **_own_process_group(),
        }

        t0 = time.monotonic()
        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except Exception as exc:
            return 1, f"spawn error: {exc}", time.monotonic() - t0

        with self._lock:
            if stop_event.is_set():
                self._kill_proc_tree(proc)
                return 130, "cancelled before start", time.monotonic() - t0
            self._active_procs.append(proc)

        try:
            out_buf: List[str] = []

            def reader() -> None:
                try:
                    data, _ = proc.communicate()
                    out_buf.append(data or "")
                except Exception:
                    out_buf.append("")

            rth = threading.Thread(target=reader, daemon=True)
            rth.start()
            deadline = t0 + request_timeout
            while rth.is_alive():
                if stop_event.is_set():
                    self._kill_proc_tree(proc)
                    rth.join(timeout=3)
                    return 130, "cancelled by coordinator", time.monotonic() - t0
                if time.monotonic() >= deadline:
                    self._kill_proc_tree(proc)
                    rth.join(timeout=3)
                    return 124, f"TIMEOUT after {request_timeout}s", time.monotonic() - t0
                time.sleep(0.2)
            rth.join(timeout=1)
            rc = proc.returncode if proc.returncode is not None else 1
            return rc, "".join(out_buf), time.monotonic() - t0
        finally:
            with self._lock:
                if proc in self._active_procs:
                    self._active_procs.remove(proc)

    def stop_session(self, session_name: str) -> Tuple[bool, str]:
        rc, out = self._run(["colab", "stop", "-s", session_name], timeout=45)
        return rc == 0, out

    def probe_hardware(self, session_name: str, target_key: str) -> Dict[str, Any]:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(HW_PROBE_RUNNER)
            tmp_path = Path(tmp.name)
        try:
            # The check is silent until it is done, and `colab exec` gives up after 30 silent seconds.
            rc, out = self._run(["colab", "exec", "-s", session_name, "-f", str(tmp_path), "--timeout", "110"], timeout=120)
        finally:
            tmp_path.unlink(missing_ok=True)
        for line in reversed(out.splitlines()):
            if HW_PROBE_MARKER in line:
                line = line[line.index(HW_PROBE_MARKER):]
                try:
                    return json.loads(line[len(HW_PROBE_MARKER):])
                except json.JSONDecodeError:
                    break
        return {"ok": False, "platform": "unknown", "device_count": 0, "errors": [f"probe_rc={rc}:{out[:240]}"]}

    def run_hook(
        self,
        cmd: str,
        timeout: int,
        env: Dict[str, str],
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Tuple[int, str]:
        """Run a command to its end and pass its output on line by line. A timeout of 0 means no limit."""
        try:
            proc = subprocess.Popen(
                cmd if os.name == "nt" else split_hook_argv(cmd),  # Windows takes the whole line and splits it itself
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        except (OSError, ValueError) as exc:
            return 1, f"hook ERROR: {exc}"
        tail: collections.deque[str] = collections.deque(maxlen=200)

        def pass_on() -> None:
            for line in proc.stdout or ():
                tail.append(line.rstrip())
                if on_line is not None:
                    on_line(line.rstrip())

        reader = threading.Thread(target=pass_on, daemon=True)
        reader.start()
        try:
            rc = proc.wait(timeout or None)
        except subprocess.TimeoutExpired:
            self._kill_proc_tree(proc)
            return 124, f"hook TIMEOUT after {timeout}s"
        reader.join(5.0)  # something the hook left running may hold the pipe open for good
        return rc, "\n".join(tail).strip()

    def send_webhook(self, url: str, payload: Dict[str, Any]) -> Tuple[bool, str]:
        if not (url.startswith("http://") or url.startswith("https://")):
            return False, "webhook URL must be http(s)"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "TrillHunter/2.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return 200 <= resp.status < 300, f"HTTP {resp.status}"
        except Exception as exc:
            return False, str(exc)


class _SimulatedRequest:
    def __init__(self, backend: Any, answer_at: float, answer: Answer) -> None:
        self._backend, self._answer_at, self._answer = backend, answer_at, answer

    def poll(self) -> Optional[Answer]:
        return self._answer if self._backend.now() >= self._answer_at else None


class SimulatedColabBackend:
    """100% offline deterministic fault-injection simulator for Colab APIs."""

    tick_s = 1.0

    def __init__(
        self,
        *,
        scenario: str = "happy",
        seed: int = 42,
        balance: float = 200.0,
        rate_per_hr: float = 0.0,
        speed: float = 0.0,
        initial_sessions: Optional[List[SessionEntry]] = None,
        custom_spec: Optional[Dict[str, Any]] = None,
        start_epoch: float = 1735140000.0,
    ) -> None:
        self.scenario = scenario
        self.rng = random.Random(seed)
        self.balance = balance
        self.rate_per_hr = rate_per_hr
        self.speed = speed
        self._epoch = start_epoch
        self._lock = threading.Lock()
        self.sessions: Dict[str, SessionEntry] = {}
        for s in (initial_sessions or []):
            self.sessions[s.endpoint] = s
        self.custom_spec = custom_spec or {}
        self.attempt_counts: Dict[str, int] = {}
        self.stopped_sessions: List[str] = []
        self.adopted_sessions: List[str] = []
        self.hook_calls: List[str] = []
        self.webhook_calls: List[Tuple[str, Dict[str, Any]]] = []
        self.events_log: List[str] = []
        self._ep_seq = 1

    def now(self) -> float:
        with self._lock:
            return self._epoch

    def sleep(self, seconds: float, stop_event: threading.Event) -> None:
        with self._lock:
            self._epoch += max(0.0, seconds)
        if self.speed > 0 and seconds > 0 and not stop_event.is_set():
            stop_event.wait(min(0.25, seconds * self.speed))

    def usage(self) -> UsageSnapshot:
        with self._lock:
            active_rate = sum(
                ACCELERATOR_CATALOG[s.hw_key].est_cu_per_hr
                for s in self.sessions.values()
                if s.hw_key in ACCELERATOR_CATALOG
            )
            return UsageSnapshot(
                ok=True,
                balance=self.balance,
                rate_per_hr=max(self.rate_per_hr, active_rate),
                active_assignments=len(self.sessions),
            )

    def look(self) -> Optional[List[SessionEntry]]:
        with self._lock:
            return [dataclasses.replace(s) for s in self.sessions.values()]

    def list_sessions(self) -> List[SessionEntry]:
        return self.look() or []

    def begin_request(self, target_key: str, session_name: str, limit_s: float) -> PendingRequest:
        started = self.now()
        rc, out, elapsed = self.allocate(target_key, session_name, int(limit_s), threading.Event())
        return _SimulatedRequest(self, started + elapsed, Answer(rc, out, elapsed))

    def close(self) -> None:
        pass

    def adopt_session(self, target_key: str, session_name: str, endpoint: str = "") -> Tuple[bool, str]:
        with self._lock:
            for ep, s in self.sessions.items():
                if s.orphan and s.hw_key == target_key and endpoint in ("", ep):
                    self.sessions[ep] = dataclasses.replace(s, name=session_name, orphan=False)
                    self.adopted_sessions.append(session_name)
                    return True, f"ADOPTED name={session_name} endpoint={ep} accelerator={target_key.upper()}"
        return False, "NO_MATCHING_ASSIGNMENTS"

    def _register_session(self, target_key: str, session_name: str, orphan: bool = False) -> SessionEntry:
        ep = f"sim-ep-{target_key}-{self._ep_seq}"
        self._ep_seq += 1
        spec = ACCELERATOR_CATALOG[target_key]
        entry = SessionEntry(
            name="?" if orphan else session_name,
            endpoint=ep,
            hardware=target_key.upper(),
            shape="HIGH_RAM",
            variant="TPU" if spec.kind == "tpu" else "GPU",
            status="ACTIVE",
            orphan=orphan,
            hw_key=target_key,
        )
        self.sessions[ep] = entry
        return entry

    def allocate(
        self,
        target_key: str,
        session_name: str,
        request_timeout: int,
        stop_event: threading.Event,
    ) -> Tuple[int, str, float]:
        with self._lock:
            n = self.attempt_counts.get(target_key, 0) + 1
            self.attempt_counts[target_key] = n
            self._epoch += 1.0

        sc = self.scenario
        denied_after = 240.6 if ACCELERATOR_CATALOG[target_key].kind == "tpu" else 30.6
        if stop_event.is_set():
            return 130, "cancelled", 0.1

        # Custom JSON scenario script
        if sc == "custom" and target_key in self.custom_spec:
            seq = self.custom_spec[target_key]
            outcome = seq[min(n - 1, len(seq) - 1)]
            if outcome == "ok":
                with self._lock:
                    ep = self._register_session(target_key, session_name).endpoint
                return 0, f"Allocated {target_key} endpoint={ep}", 0.5
            return int(outcome.get("rc", 1)), str(outcome.get("out", "503 Service Unavailable")), float(outcome.get("elapsed", 0.5))

        if sc == "auth_expired":
            return 1, "HTTP 401 Unauthorized: invalid_grant token expired", 0.2

        if sc == "quota_exhausted":
            if n <= 2:
                return 1, "ERROR: quota exceeded for this accelerator", 0.3
            with self._lock:
                self._register_session(target_key, session_name)
            return 0, f"Allocated {target_key}", 0.5

        if sc == "rate_limited":
            if n == 1:
                return 1, "HTTP 429 Too Many Requests; Retry-After: 2", 0.2
            with self._lock:
                self._register_session(target_key, session_name)
            return 0, f"Allocated {target_key}", 0.4

        if sc == "timeout_orphan":
            if n == 1:
                with self._lock:
                    self._register_session(target_key, session_name, orphan=True)
                return 124, f"TIMEOUT after {request_timeout}s", float(request_timeout)
            return 1, "HTTP 503 Service Unavailable", denied_after

        if sc == "downgraded_chip":
            with self._lock:
                self._register_session(target_key, session_name)
            return 0, f"Allocated {target_key}", 0.3

        if sc == "all_denied":
            return 1, "HTTP 503 Service Unavailable: no capacity", denied_after

        if sc == "capacity_then_win":
            if n < 3:
                return 1, "HTTP 503 Service Unavailable: no capacity", denied_after
            with self._lock:
                self._register_session(target_key, session_name)
            return 0, f"Allocated {target_key}", 0.6

        if sc == "race_upgrade":
            # Lower-priority target wins on cycle 1; v6e1 wins on cycle 1 shortly after
            # so coordinator picks v6e1 and cancels/stops the duplicate loser!
            if target_key == "v6e1":
                if self.speed > 0:
                    stop_event.wait(0.15)
                with self._lock:
                    self._register_session(target_key, session_name)
                return 0, f"Allocated {target_key}", 0.8
            with self._lock:
                self._register_session(target_key, session_name)
            return 0, f"Allocated {target_key}", 0.2

        if sc == "budget_exceeded":
            self.balance = 0.0
            return 1, "HTTP 503 Service Unavailable", denied_after

        # default: "happy"
        with self._lock:
            self._register_session(target_key, session_name)
        return 0, f"Allocated {target_key}", 0.3

    def stop_session(self, session_name: str) -> Tuple[bool, str]:
        with self._lock:
            self.stopped_sessions.append(session_name)
            to_del = [ep for ep, s in self.sessions.items() if s.name == session_name or ep == session_name]
            for ep in to_del:
                del self.sessions[ep]
        return True, f"Stopped {session_name}"

    def probe_hardware(self, session_name: str, target_key: str) -> Dict[str, Any]:
        if self.scenario == "downgraded_chip":
            return {
                "ok": True,
                "platform": "gpu" if ACCELERATOR_CATALOG[target_key].kind == "gpu" else "tpu",
                "device_kind": "Tesla T4" if ACCELERATOR_CATALOG[target_key].kind == "gpu" else "TPU v5 lite",
                "device_count": 1,
                "memory_gib": 14.8,
                "tensor_ok": True,
            }
        spec = ACCELERATOR_CATALOG[target_key]
        kind_name = {
            "v6e1": "TPU v6 lite",
            "v5e1": "TPU v5 lite",
            "h100": "NVIDIA H100 80GB HBM3",
            "g4": "NVIDIA RTX PRO 6000 Blackwell",
            "a100": "NVIDIA A100-SXM4-40GB",
            "l4": "NVIDIA L4",
            "t4": "Tesla T4",
        }.get(target_key, spec.label)
        return {
            "ok": True,
            "platform": spec.kind,
            "device_kind": kind_name,
            "device_count": 1,
            "memory_gib": spec.memory_gib,
            "tensor_ok": True,
        }

    def run_hook(
        self,
        cmd: str,
        timeout: int,
        env: Dict[str, str],
        on_line: Optional[Callable[[str], None]] = None,
    ) -> Tuple[int, str]:
        with self._lock:
            self.hook_calls.append(cmd)
        return 0, f"[sim] hook ran ok: {cmd}"

    def send_webhook(self, url: str, payload: Dict[str, Any]) -> Tuple[bool, str]:
        with self._lock:
            self.webhook_calls.append((url, payload))
        return True, "[sim] webhook 200 OK"


# ---------------------------------------------------------------------------
# Idle Session Watchdog & Auto-Reaper
# ---------------------------------------------------------------------------

def reap_idle_sessions(
    backend: ColabBackend,
    *,
    idle_minutes: float = 20.0,
    confirm: bool = False,
    protected_sessions: Sequence[str] = (),
    session_idle_ages_min: Optional[Dict[str, float]] = None,
    emitter: Optional[HuntEventEmitter] = None,
) -> Dict[str, Any]:
    """Inspect active/orphan sessions and optionally stop verified idle ones."""
    sessions = backend.list_sessions()
    usage = backend.usage()
    protected = set(protected_sessions)
    ages = session_idle_ages_min or {}

    flagged: List[Dict[str, Any]] = []
    stopped: List[str] = []
    wasted_cu_hr = 0.0

    for s in sessions:
        if s.name in protected or s.endpoint in protected:
            continue
        spec = ACCELERATOR_CATALOG.get(s.hw_key)
        cu_hr = spec.est_cu_per_hr if spec else 0.0
        status_idle = s.status.upper() == "IDLE"
        age_min = ages.get(s.name, ages.get(s.endpoint, 0.0))
        is_idle = s.orphan or status_idle or (idle_minutes > 0 and age_min >= idle_minutes)
        if not is_idle:
            continue
        reason = "orphan" if s.orphan else (f"status={s.status}" if status_idle else f"idle {age_min:.0f}m >= {idle_minutes:.0f}m")
        wasted_cu_hr += cu_hr
        flagged.append(
            {
                "name": s.name,
                "endpoint": s.endpoint,
                "hardware": s.hardware,
                "hw_key": s.hw_key,
                "orphan": s.orphan,
                "est_cu_per_hr": cu_hr,
                "reason": reason,
            }
        )

    if emitter:
        emitter.emit(
            "reap_report",
            flagged=flagged,
            wasted_cu_per_hr=round(wasted_cu_hr, 2),
            confirm=confirm,
            balance=usage.balance,
        )
        if not flagged:
            emitter.log("Reaper: no idle or orphan sessions found.")
        else:
            emitter.log(
                f"Reaper: found {len(flagged)} idle/orphan session(s) burning ~{wasted_cu_hr:.1f} CU/hr (est.)."
            )

    if confirm:
        for item in flagged:
            target_id = item["endpoint"] if item["orphan"] else item["name"]
            ok, out = backend.stop_session(target_id)
            if ok:
                stopped.append(target_id)
            if emitter:
                emitter.emit("reap_stopped", target=target_id, ok=ok, detail=out[:180])
                emitter.log(f"Reaper: stop {target_id} -> {'OK' if ok else 'FAILED'} ({out[:100]})")

    return {
        "flagged": flagged,
        "stopped": stopped,
        "wasted_cu_per_hr": round(wasted_cu_hr, 2),
        "confirm": confirm,
    }


def run_post_lock_watchdog(
    backend: ColabBackend,
    session_name: str,
    target_key: str,
    *,
    max_runtime_minutes: Optional[float] = None,
    idle_minutes: Optional[float] = None,
    poll_interval_s: float = 30.0,
    stop_event: Optional[threading.Event] = None,
    idle_probe: Optional[Callable[[], float]] = None,
    emitter: Optional[HuntEventEmitter] = None,
) -> Dict[str, Any]:
    """Optional post-lock watchdog that auto-stops on max runtime or sustained idle."""
    ev = stop_event or threading.Event()
    t0 = backend.now()
    reason: Optional[str] = None
    while not ev.is_set():
        elapsed_min = (backend.now() - t0) / 60.0
        if max_runtime_minutes is not None and elapsed_min >= max_runtime_minutes:
            reason = f"max_runtime ({elapsed_min:.1f}m >= {max_runtime_minutes:.1f}m)"
            break
        if idle_minutes is not None and idle_minutes > 0 and idle_probe is not None:
            quiet_min = idle_probe()
            if quiet_min >= idle_minutes:
                reason = f"idle ({quiet_min:.1f}m >= {idle_minutes:.1f}m)"
                break
        backend.sleep(poll_interval_s, ev)

    stopped = False
    if reason is not None:
        if emitter:
            emitter.emit("watchdog_alert", session=session_name, target=target_key, reason=reason)
            emitter.log(f"Watchdog triggering auto-stop on {session_name}: {reason}")
        ok, out = backend.stop_session(session_name)
        stopped = ok
        if emitter:
            emitter.emit("watchdog_stopped", session=session_name, ok=ok, detail=out[:180])
    return {"session": session_name, "reason": reason, "stopped": stopped}


# ---------------------------------------------------------------------------
# Post-Lock Hook Builder
# ---------------------------------------------------------------------------

def split_hook_argv(cmd: str, *, is_windows: Optional[bool] = None) -> List[str]:
    """Split a hook command into argv tokens without leaving literal quotes on Windows."""
    win = (os.name == "nt") if is_windows is None else is_windows
    tokens = shlex.split(cmd, posix=not win)
    if win:
        cleaned: List[str] = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                cleaned.append(tok[1:-1])
            else:
                cleaned.append(tok)
        return cleaned
    return tokens


def resolve_hook_command(hook_spec: str, *, session: str, target: str, endpoint: str, memory_gib: float) -> Optional[str]:
    if not hook_spec or hook_spec.lower() in ("none", "off"):
        return None
    scripts_dir = Path(__file__).resolve().parent
    py = sys.executable
    spec = hook_spec.strip()
    if spec == "deploy":
        return f'"{py}" "{scripts_dir / "colab_deploy.py"}" -s {session} --skip-tests --skip-bench'
    if spec == "serve":
        return f'"{py}" "{scripts_dir / "colab_serve.py"}" -s {session}'
    if spec == "train":
        return f'"{py}" -m trill.cli train --help'
    if spec == "notify":
        return None  # handled via webhook/emitter event
    if spec.startswith("cmd:"):
        spec = spec[4:].strip()
    values = {"session": session, "target": target, "endpoint": endpoint, "memory_gib": f"{memory_gib:.2f}"}
    for name, value in values.items():  # str.format would trip over any other brace in the command
        spec = spec.replace("{" + name + "}", value)
    return spec


def hook_problem(hook_spec: Optional[str]) -> Optional[str]:
    """What is wrong with a hook command, if anything. Hours into a hunt is too late to find out."""
    if not hook_spec or not hook_spec.strip() or hook_spec.strip().lower() in ("none", "off", "deploy", "serve", "train", "notify"):
        return None
    cmd = resolve_hook_command(hook_spec, session="s", target="t", endpoint="e", memory_gib=1.0) or ""
    unknown = re.search(r"(?<!\$)\{(\w+)\}", cmd)
    if unknown:
        return f"the hook uses {{{unknown[1]}}}, but only {{session}}, {{target}}, {{endpoint}} and {{memory_gib}} are filled in"
    try:
        argv = split_hook_argv(cmd)
    except ValueError as exc:
        return f"the hook cannot be read: {exc}"
    if not argv or shutil.which(argv[0]) is None:
        return f"the hook's program was not found: {argv[0] if argv else '(none)'}"
    return None


# ---------------------------------------------------------------------------
# Main Hunting Engine
# ---------------------------------------------------------------------------

@dataclass
class HuntConfig:
    targets: List[str] = field(default_factory=lambda: ["v6e1", "g4", "a100"])
    strategy: str = "balanced"
    session_override: Optional[str] = None
    max_cycles: int = 40  # requests per target; 0 = until one arrives
    wait: int = 15  # pause between GPU requests; TPU requests have their own pace
    max_wait: int = 60
    request_timeout: int = 285  # raised to what an answer needs, see ANSWER_LIMIT_S
    pace_file: Optional[Path] = None  # remembers the last requests across restarts
    grace_seconds: int = 25
    max_units: Optional[float] = None
    min_reserve_units: float = 0.0
    min_bill_hours: float = 0.25
    max_runtime_minutes: Optional[float] = None
    watchdog_idle_minutes: Optional[float] = None
    watchdog_interval_s: float = 30.0
    quota_cooldown_s: float = 300.0
    adopt_only: bool = False
    verify_hw: bool = True
    keep_on_verify_fail: bool = False
    retry_on_verify_fail: bool = False
    min_memory_gib_override: Optional[float] = None
    ledger_file: Optional[Path] = None
    save_ledger: bool = True
    on_lock_hook: Optional[str] = None
    hook_timeout: int = 300  # 0 = no limit
    notify_webhook: Optional[str] = None
    seed: Optional[int] = None
    half_life_days: float = 7.0
    single_compat: bool = False  # True when invoked via hunt_tpu_v6e1.py
    # Optional Colab Unit Economy Auto-Pilot ROI guidance
    auto_target: bool = False
    workload: str = "inference"
    model_params_b: float = 30.0
    active_params_b: Optional[float] = None
    context_len: int = 8192
    batch_size: int = 1
    quant_mode: str = "w4a8"
    objective: str = "max_roi_per_cu"
    use_turbo_kv: bool = True
    use_adaptive_spec: bool = True

    def normalized_targets(self) -> List[str]:
        out: List[str] = []
        for raw in self.targets:
            k = normalize_target_key(raw)
            if k not in ACCELERATOR_CATALOG:
                raise ValueError(f"Unknown target: {raw!r} (valid: {', '.join(ACCELERATOR_CATALOG)})")
            if k not in out:
                out.append(k)
        if not out:
            raise ValueError("At least one accelerator target is required")
        out.sort(key=lambda k: ACCELERATOR_CATALOG[k].rank)
        return out


@dataclass
class HuntResult:
    status: str  # "locked" | "exhausted" | "stopped" | "failed" | "auth_expired" | "budget_blocked"
    exit_code: int
    winner_key: Optional[str] = None
    winner_session: Optional[str] = None
    winner_endpoint: Optional[str] = None
    adopted: bool = False
    stopped_losers: List[str] = field(default_factory=list)
    reconciled_orphans: List[str] = field(default_factory=list)
    leaked_sessions: List[str] = field(default_factory=list)
    tries: int = 0
    refused: int = 0
    timeouts: int = 0
    error_counts: Dict[str, int] = field(default_factory=dict)
    duration_s: float = 0.0
    usage: Optional[UsageSnapshot] = None
    budget: Optional[BudgetDecision] = None
    probe: Optional[HardwareProbeResult] = None
    hook_rc: Optional[int] = None
    reason: Optional[str] = None
    ledger_record: Optional[Dict[str, Any]] = None
    roi_metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "status": self.status,
            "exit_code": self.exit_code,
            "winner_key": self.winner_key,
            "winner_session": self.winner_session,
            "winner_endpoint": self.winner_endpoint,
            "adopted": self.adopted,
            "stopped_losers": self.stopped_losers,
            "reconciled_orphans": self.reconciled_orphans,
            "leaked_sessions": self.leaked_sessions,
            "tries": self.tries,
            "refused": self.refused,
            "timeouts": self.timeouts,
            "error_counts": self.error_counts,
            "duration_s": round(self.duration_s, 2),
            "reason": self.reason,
            "hook_rc": self.hook_rc,
            "probe": self.probe.to_dict() if self.probe else None,
        }
        if self.roi_metadata is not None:
            out["roi_metadata"] = self.roi_metadata
        return out


def _session_name_for(cfg: HuntConfig, key: str) -> str:
    if cfg.session_override and len(cfg.targets) == 1:
        return cfg.session_override
    return ACCELERATOR_CATALOG[key].session


def _run_verify(
    backend: ColabBackend,
    key: str,
    session: str,
    cfg: HuntConfig,
    emitter: HuntEventEmitter,
) -> HardwareProbeResult:
    emitter.emit("verify_start", key=key, session=session)
    for attempt in range(1, 4):
        probe_raw = backend.probe_hardware(session, key)
        res = evaluate_hardware_probe(
            key,
            probe_raw,
            min_memory_gib_override=cfg.min_memory_gib_override,
        )
        if res.ok or res.conclusive:
            break
        if attempt < 3:
            emitter.log(f"The chip could not be checked yet ({res.reason}); trying again")
            backend.sleep(10.0, threading.Event())
    if res.ok:
        emitter.emit(
            "verify_ok",
            key=key,
            session=session,
            platform=res.platform,
            device_kind=res.device_kind,
            device_count=res.device_count,
            memory_gib=res.memory_gib,
        )
        emitter.log(
            f"VERIFIED {session}: {res.device_kind} x{res.device_count} ({res.memory_gib:.2f} GiB)"
        )
        if cfg.single_compat and res.platform == "tpu":
            emitter.raw("JAX_TPU_OK")
    elif not res.conclusive:
        emitter.emit("verify_inconclusive", key=key, session=session, reason=res.reason, probe=res.raw)
        emitter.log(
            f"WARNING: the check of the chip in {session} did not succeed ({res.reason}). "
            f"Keeping the machine, because Google lists it as a {ACCELERATOR_CATALOG[key].label}."
        )
    else:
        emitter.emit("verify_failed", key=key, session=session, reason=res.reason, probe=res.raw)
        emitter.log(f"WARNING: hardware verification FAILED on {session}: {res.reason}")
    return res


def _build_ledger_record(
    *,
    start_epoch: float,
    duration_s: float,
    targets: List[str],
    status: str,
    winner_key: Optional[str],
    tries: int,
    refused: int,
    timeouts: int,
    by_hour: Dict[int, List[int]],
    by_target_hour: Dict[Tuple[str, int, int], List[int]],
    strategy: str,
    error_counts: Dict[str, int],
    usage: Optional[UsageSnapshot],
) -> Dict[str, Any]:
    dt = datetime.fromtimestamp(start_epoch)
    return {
        "when": dt.strftime("%b %d, %H:%M").replace(" 0", " "),
        "epoch": round(start_epoch, 3),
        "weekday": dt.weekday(),
        "duration_s": round(max(0.0, duration_s), 2),
        "targets": list(targets),
        "outcome": status if status in ("locked", "exhausted", "stopped", "failed") else "failed",
        "status_detail": status,
        "locked_key": winner_key if status == "locked" else None,
        "tries": tries,
        "refused": refused,
        "timeouts": timeouts,
        "by_hour": [[h, c[0], c[1]] for h, c in sorted(by_hour.items()) if c[0] > 0],
        "by_target_hour": [
            [tk, d, h, c[0], c[1]]
            for (tk, d, h), c in sorted(by_target_hour.items())
            if c[0] > 0
        ],
        "strategy": strategy,
        "error_counts": dict(error_counts),
        "cu_balance_start": usage.balance if usage else None,
        "cu_burn_rate_start": usage.rate_per_hr if usage else None,
    }


def _stop_with_retry(
    backend: ColabBackend,
    target_id: str,
    *,
    retries: int = 1,
) -> Tuple[bool, str]:
    ok, out = backend.stop_session(target_id)
    attempts = 0
    while not ok and attempts < retries:
        attempts += 1
        ok, out = backend.stop_session(target_id)
    return ok, out


def _resolve_autopilot_roi(
    targets: Sequence[str],
    cfg: HuntConfig,
    bayes: BayesianAvailabilityModel,
    now_epoch: float,
) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """Compute ROI-guided target ordering via ``trill.autopilot`` (graceful fallback)."""
    try:
        # Support running `scripts/hunt_apex.py` directly even without installed package
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        if repo_src not in sys.path and Path(repo_src, "trill", "autopilot.py").is_file():
            sys.path.insert(0, repo_src)
        from trill.autopilot import AutoPilotRequest, recommend_best_accelerator
    except Exception:
        fallback_order = sorted(
            targets,
            key=lambda k: (-ACCELERATOR_CATALOG[k].tok_s_per_cu, ACCELERATOR_CATALOG[k].rank),
        )
        return fallback_order, {
            "source": "builtin_fallback",
            "recommended_target": fallback_order[0] if fallback_order else None,
            "target_order": fallback_order,
            "workload": cfg.workload,
            "objective": cfg.objective,
            "model_params_b": cfg.model_params_b,
            "context_len": cfg.context_len,
            "units": {
                k: {
                    "tok_s_per_cu": round(ACCELERATOR_CATALOG[k].tok_s_per_cu, 2),
                    "est_cu_per_hr": ACCELERATOR_CATALOG[k].est_cu_per_hr,
                    "fits": True,
                }
                for k in fallback_order
            },
        }

    dt = datetime.fromtimestamp(now_epoch)
    heatmaps = {k: bayes.heatmap(k) for k in targets}
    req = AutoPilotRequest(
        task=cfg.workload,
        model_params_b=cfg.model_params_b,
        active_params_b=cfg.active_params_b,
        context_len=cfg.context_len,
        batch_size=cfg.batch_size,
        quant_mode=cfg.quant_mode,
        use_turbo_kv=cfg.use_turbo_kv,
        use_adaptive_spec=cfg.use_adaptive_spec,
        objective=cfg.objective,
        candidate_targets=tuple(targets),
        heatmaps=heatmaps,
        weekday=dt.weekday(),
        hour=dt.hour,
    )
    plan = recommend_best_accelerator(req)
    fitting = [r.key for r in plan.rankings if r.fits and r.is_colab and r.key in targets]
    ordered = fitting if fitting else [r.key for r in plan.rankings if r.key in targets]
    if not ordered:
        ordered = list(targets)
    units_meta = {
        r.key: {
            "fits": r.fits,
            "est_cu_per_hr": r.est_cu_per_hr,
            "tok_per_sec": round(r.tok_per_sec, 2),
            "tok_s_per_cu": round(r.tok_s_per_cu, 2) if r.tok_s_per_cu is not None else None,
            "tok_per_cu": round(r.tok_per_cu, 1) if r.tok_per_cu is not None else None,
            "train_tokens_per_sec": round(r.train_tokens_per_sec, 2),
            "train_tokens_per_cu": round(r.train_tokens_per_cu, 1) if r.train_tokens_per_cu is not None else None,
            "max_context_with_turbo_kv": r.max_context_with_turbo_kv,
            "availability_prob": round(r.availability_prob, 4),
            "regime": r.regime,
        }
        for r in plan.rankings
    }
    return ordered, {
        "source": "trill.autopilot",
        "estimates_mode": "analytical_roofline_modelled",
        "recommended_target": plan.recommended.key if plan.recommended else ordered[0],
        "target_order": ordered,
        "workload": plan.task,
        "objective": plan.objective,
        "model_params_b": plan.model_params_b,
        "context_len": plan.context_len,
        "units": units_meta,
    }


def _try_existing_or_orphan(
    backend: ColabBackend,
    sessions: Sequence[SessionEntry],
    targets: Sequence[str],
    session_names: Dict[str, str],
    emitter: HuntEventEmitter,
) -> Optional[Tuple[str, str, str, bool]]:
    """Return (key, session_name, endpoint, was_adopted) if a live matching session exists."""
    for key in targets:
        for s in sessions:
            if s.hw_key != key:
                continue
            emitter.emit(
                "session_detected",
                key=key,
                session=s.name,
                endpoint=s.endpoint,
                orphan=s.orphan,
            )
            emitter.log(f"DETECTED EXISTING {key.upper()}: [{s.name}] {s.endpoint} | Hardware: {s.hardware}")
            if s.orphan:
                desired = session_names[key]
                ok, out = backend.adopt_session(key, desired, s.endpoint)
                emitter.emit("session_adopted", key=key, session=desired, endpoint=s.endpoint, ok=ok, detail=out[:160])
                if ok:
                    named = re.search(r"\bname=(\S+)", out)
                    desired = named[1] if named else desired
                    emitter.log(f"ADOPTED orphan {s.endpoint} as {desired}")
                    return key, desired, s.endpoint, True
                continue
            return key, s.name, s.endpoint, False
    return None


# What the hunt goes by. The numbers come from docs/research/09-colab-hunting.md.
ANSWER_LIMIT_S = {"tpu": 285, "gpu": 60}  # wait at least this long for an answer; Google needs 240 s and 30 s
LOOK_EVERY_S = 15.0
DELIVERY_S = 300.0  # a request whose answer was lost can still bring a machine this long after it was sent
UNUSED_S = 1260.0  # Colab takes a machine back that nobody has used for this long
SETTLE_S = 45.0  # how long the winner waits for a lesser request that is still open


@dataclass
class _Lane:
    """One accelerator that is being hunted."""

    key: str
    session: str
    breaker: CircuitBreaker
    wait_s: float
    rng: random.Random
    tries: int = 0
    skipped: int = 0  # turns that passed while another TPU was running
    blocked_since: float = 0.0
    held_up: int = 0  # HTTP 412 in a row
    done: bool = False
    next_at: float = 0.0
    asked_at: float = 0.0
    request: Optional[PendingRequest] = None
    lost: Optional[Tuple[float, ErrorClass]] = None  # the last request ended without an answer; it may still deliver

    @property
    def spec(self) -> AcceleratorSpec:
        return ACCELERATOR_CATALOG[self.key]


@dataclass
class _Win:
    key: str
    session: str
    endpoint: Optional[str]
    ours: bool  # this hunt's own request was answered with it, so the hunt may also give it back
    adopted: bool = False

    @property
    def rank(self) -> int:
        return ACCELERATOR_CATALOG[self.key].rank


@dataclass
class _Stats:
    tries: int = 0
    refused: int = 0
    timeouts: int = 0
    error_counts: Dict[str, int] = field(default_factory=dict)
    by_hour: Dict[int, List[int]] = field(default_factory=dict)
    by_target_hour: Dict[Tuple[str, int, int], List[int]] = field(default_factory=dict)

    def count(self, key: str, epoch: float, error: Optional[ErrorClass]) -> None:
        self.tries += 1
        if error is not None:
            self.timeouts += error == ErrorClass.CLIENT_TIMEOUT
            self.refused += error != ErrorClass.CLIENT_TIMEOUT
            self.error_counts[error.value] = self.error_counts.get(error.value, 0) + 1
            if error in (ErrorClass.RATE_LIMITED, ErrorClass.ALREADY_HOLDING):
                return  # Google never looked for a machine, so this says nothing about when there are some
        for row in self._rows(key, epoch):
            row[0] += 1
            row[1] += error is None

    def redeem(self, key: str, epoch: float, error: ErrorClass) -> None:
        """A request that was counted as lost has brought a machine after all."""
        self.timeouts -= error == ErrorClass.CLIENT_TIMEOUT
        self.refused -= error != ErrorClass.CLIENT_TIMEOUT
        self.error_counts[error.value] -= 1
        if not self.error_counts[error.value]:
            del self.error_counts[error.value]
        for row in self._rows(key, epoch):
            row[1] += 1

    def _rows(self, key: str, epoch: float) -> List[List[int]]:
        at = datetime.fromtimestamp(epoch)
        return [
            self.by_hour.setdefault(at.hour, [0, 0]),
            self.by_target_hour.setdefault((key, at.weekday(), at.hour), [0, 0]),
        ]


class _Hunt:
    """Asks for machines at the pace Google accepts and watches the account the whole time.

    Everything happens in one thread, one step after the other: look at the account, read answers, ask. Only
    the open requests themselves live elsewhere. There is at most one for a TPU and one for a GPU.
    """

    def __init__(
        self,
        be: ColabBackend,
        em: HuntEventEmitter,
        cfg: HuntConfig,
        targets: Sequence[str],
        sessions: Dict[str, str],
        baseline: Iterable[str],
        stats: _Stats,
        stop: threading.Event,
        rng: random.Random,
    ) -> None:
        self.be, self.em, self.cfg, self.stats, self.stop = be, em, cfg, stats, stop
        self.pacer = RequestPacer(cfg.pace_file)
        self.lanes = [
            _Lane(k, sessions[k], CircuitBreaker(quota_cooldown_s=cfg.quota_cooldown_s), float(cfg.wait), random.Random(rng.random()))
            for k in sorted(targets, key=lambda k: ACCELERATOR_CATALOG[k].rank)
        ]
        self.baseline = set(baseline)
        self.wins: Dict[str, _Win] = {}
        self.first_win = 0.0
        self.fatal: Optional[ClassifiedError] = None
        self.machines: List[SessionEntry] = []
        self.look_at = 0.0
        self.looked_at = 0.0  # the last time the list could be read
        self.failed_looks = 0
        self.unattached: Optional[str] = None  # a machine that has arrived but could not be attached yet
        self.deliverable_until = 0.0
        self.blocker: Optional[str] = None
        self.login_works = False
        self.login_errors = 0

    # -- the hunt ------------------------------------------------------------------------------------------

    def run(self) -> None:
        while not self.over():
            self.look()
            self.read_answers()
            if not self.over():
                self.ask()
                self.be.sleep(self.be.tick_s, self.stop)

    @staticmethod
    def ahead(at: float, now: float) -> bool:
        """Is that time still to come? Nothing here waits for more than half an hour, so a time further ahead
        comes from a clock that was set back."""
        return now < at <= now + 1860.0

    @property
    def best(self) -> _Win:
        return min(self.wins.values(), key=lambda w: w.rank)

    def over(self) -> bool:
        if self.stop.is_set():
            return True
        if self.wins:
            return not any(
                lane.request is not None or self.may_still_arrive(lane) or self.may_still_ask(lane) for lane in self.better_lanes()
            )
        if self.fatal is None and not all(lane.done for lane in self.lanes):
            return False
        return all(lane.request is None for lane in self.lanes) and self.nothing_can_arrive()

    def nothing_can_arrive(self) -> bool:
        """No lost request can deliver any more, and the list has been read after the last moment it could."""
        now = self.be.now()
        if now < self.deliverable_until:
            return False
        seen = self.looked_at >= self.deliverable_until and self.unattached is None
        return seen or self.fatal is not None or now >= self.deliverable_until + UNUSED_S

    def better_lanes(self) -> List[_Lane]:
        return [lane for lane in self.lanes if lane.spec.rank < self.best.rank] if self.wins else self.lanes

    def may_still_arrive(self, lane: _Lane) -> bool:
        """Its request got lost, but Google may have gone on working on it."""
        return lane.lost is not None and self.be.now() < lane.asked_at + DELIVERY_S

    def may_still_ask(self, lane: _Lane) -> bool:
        """With a lesser machine in hand, is there time for another request for this one?"""
        until = self.first_win + self.cfg.grace_seconds
        now = self.be.now()
        return self.fatal is None and not lane.done and now < until and max(lane.next_at, self.pacer.next_start(lane.spec.kind, now)) < until

    # -- the account's machines: the only sure sign of an arrival --------------------------------------------

    def look(self, at_once: bool = False) -> None:
        now = self.be.now()
        if self.ahead(self.look_at, now) and not at_once:
            return
        self.look_at = now + LOOK_EVERY_S
        machines = self.be.look()
        if machines is None:
            self.failed_looks += 1
            if self.failed_looks % 20 == 4:
                self.em.log("The account's machines cannot be read at the moment; the hunt goes on and keeps trying.")
            return
        self.failed_looks = 0
        self.looked_at = now
        self.unattached = None
        self.machines = machines
        for lane in self.lanes:
            arrived = next((m for m in machines if m.hw_key == lane.key and m.endpoint not in self.baseline), None)
            if arrived is not None and lane.key not in self.wins:
                self.take(lane, arrived)

    def take(self, lane: _Lane, m: SessionEntry) -> None:
        """A machine is in the list, whether or not its request was ever answered."""
        session = m.name
        self.em.emit("session_detected", key=lane.key, session=m.name, endpoint=m.endpoint, orphan=m.orphan)
        if m.orphan:
            ok, text = self.be.adopt_session(lane.key, lane.session, m.endpoint)
            self.em.emit("session_adopted", key=lane.key, session=lane.session, endpoint=m.endpoint, ok=ok, detail=text[:160])
            if not ok:
                self.unattached = m.endpoint
                self.em.log(f"  [{lane.key}] a {lane.spec.label} has arrived but could not be attached yet ({text[:120]}); trying again")
                return
            named = re.search(r"\bname=(\S+)", text)
            session = named[1] if named else lane.session
            self.em.log(f"ADOPTED {m.endpoint} as {session}")
        self.won(lane, _Win(lane.key, session, m.endpoint, ours=False, adopted=m.orphan), self.be.now() - lane.asked_at)

    def won(self, lane: _Lane, win: _Win, seconds: float) -> None:
        now = self.be.now()
        self.wins[lane.key] = win
        self.first_win = self.first_win or now
        if win.ours or lane.request is not None:
            self.stats.count(lane.key, now, None)
        elif lane.lost is not None:
            self.stats.redeem(lane.key, *lane.lost)
        self.em.emit("attempt_result", key=lane.key, cycle=lane.tries, ok=True, rc=0, session=win.session, elapsed_s=round(seconds, 2))
        if self.cfg.single_compat:
            self.em.log(f"SUCCESS! Allocated {lane.key} as {win.session}!")
        else:
            self.em.log(f"  [{lane.key}] >>> ALLOCATED in {seconds:.1f}s! ({win.session})")
        for better in self.better_lanes():
            if better.request is not None:
                left = max(0.0, better.asked_at + 240.0 - now)
                self.em.log(f"  Google is still working on the {better.spec.label}. Waiting up to {left:.0f}s for it, then taking the best.")

    # -- answers -------------------------------------------------------------------------------------------

    def read_answers(self) -> None:
        for lane in self.lanes:
            answer = lane.request.poll() if lane.request is not None else None
            if answer is None:
                continue
            lane.request = None
            if answer.rc != 0:
                if lane.key not in self.wins:
                    self.failed(lane, answer)
                continue
            ours = _Win(lane.key, answer.session or lane.session, answer.endpoint, ours=True)
            there = self.wins.get(lane.key)
            if there is None:
                self.pacer.worked_on(lane.spec.kind)
                self.won(lane, ours, answer.elapsed)
            elif answer.endpoint in (None, there.endpoint):  # the look at the account was faster
                there.ours = True
            else:  # another machine of this type had come from elsewhere; this one is the hunt's own
                self.leave_running(there)
                self.wins[lane.key] = ours

    def failed(self, lane: _Lane, answer: Answer) -> None:
        now, kind = self.be.now(), lane.spec.kind
        err = classify_answer(answer)
        ec = err.error_class
        self.stats.count(lane.key, now, ec)
        if ec in (ErrorClass.CLIENT_TIMEOUT, ErrorClass.TRANSIENT) and answer.sent:
            lane.lost = (now, ec)
            self.deliverable_until = max(self.deliverable_until, lane.asked_at + DELIVERY_S)
        lane.done = 0 < self.cfg.max_cycles <= lane.tries + lane.skipped
        self.em.emit(
            "attempt_result",
            key=lane.key,
            cycle=lane.tries,
            ok=False,
            rc=answer.rc,
            elapsed_s=round(answer.elapsed, 2),
            error_class=ec.value,
            http_status=err.http_status,
            summary=err.summary,
        )
        self.login_errors = self.login_errors + 1 if ec == ErrorClass.AUTH_EXPIRED else 0
        self.login_works |= ec in (ErrorClass.CAPACITY_DENIED, ErrorClass.RATE_LIMITED, ErrorClass.ALREADY_HOLDING)
        # After hours of hunting a single 401 is a hiccup; three in a row are an expired login.
        expired = self.login_errors >= (3 if self.login_works else 1)
        if expired or ec == ErrorClass.ACCOUNT_BLOCKED:
            self.em.log(f"  [{lane.key}] {'AUTH EXPIRED' if ec == ErrorClass.AUTH_EXPIRED else 'STOPPING'}: {err.summary}")
            self.em.log(f"  To fix it: {err.remediation}")
            self.em.emit("hunt_error", error_class=ec.value, key=lane.key, summary=err.summary, remediation=err.remediation)
            self.fatal = err
            waiting = [other.spec.label for other in self.lanes if other.request is not None]
            if waiting:
                self.em.log(f"  No more requests. Waiting for the open one ({', '.join(waiting)}), which can still bring a machine.")
            return

        change: Optional[str] = None
        if ec == ErrorClass.RATE_LIMITED and err.retry_after_s is None:
            self.pacer.refused(kind, now)
            wait = 0.0
        else:
            wait, change = lane.breaker.record_failure(err, now, lane.wait_s, float(self.cfg.wait), float(self.cfg.max_wait), lane.rng)
            lane.held_up = lane.held_up + 1 if ec == ErrorClass.ALREADY_HOLDING else 0
            if ec == ErrorClass.ALREADY_HOLDING:
                self.pacer.not_counted(kind)
                self.look_at = now  # what holds the place may be the very machine we want
                wait = min(300.0, 60.0 * lane.held_up)
            elif ec in (ErrorClass.CLIENT_TIMEOUT, ErrorClass.TRANSIENT, ErrorClass.AUTH_EXPIRED):
                if not answer.sent:  # no network, say. The turn is not used up
                    self.pacer.not_counted(kind)
                    wait = max(wait, 30.0)
            else:
                self.pacer.worked_on(kind)
            if ec in (ErrorClass.CAPACITY_DENIED, ErrorClass.UNKNOWN, ErrorClass.CLIENT_TIMEOUT):
                lane.wait_s = min(float(self.cfg.max_wait), wait)
                if kind == "tpu":
                    wait = 0.0  # the pace alone decides
        if change:
            self.em.emit("circuit_state", key=lane.key, state=change, error_class=ec.value)
        lane.next_at = max(now + wait, self.pacer.next_start(kind, now))

        then = "" if lane.done else f"; next at {ts_hms(lane.next_at)}"
        if self.cfg.single_compat:
            self.em.log(f"  {lane.key}: {err.summary[:180]} ({answer.elapsed:.0f}s){then}")
        else:
            self.em.log(f"  [{lane.key}] failed rc={answer.rc} ({answer.elapsed:.1f}s) [{ec.value}]: {err.summary[:160]}{then}")
        if not lane.done:
            self.em.emit("backoff", key=lane.key, cycle=lane.tries, wait_s=round(lane.next_at - now, 2), error_class=ec.value)

    # -- requests ------------------------------------------------------------------------------------------

    def ask(self) -> None:
        if self.fatal is not None:
            return
        now = self.be.now()
        for kind in ("tpu", "gpu"):
            lanes = [lane for lane in self.lanes if lane.spec.kind == kind]
            if any(lane.request is not None for lane in lanes):
                continue
            ready = [lane for lane in lanes if not lane.done and lane.key not in self.wins and not self.ahead(lane.next_at, now)]
            if self.wins:
                better = self.better_lanes()
                ready = [lane for lane in ready if lane in better and self.may_still_ask(lane)]
            if not ready:
                continue
            lane = self.whose_turn(kind, ready)
            if kind == "tpu" and self.other_tpu_runs(lane, now):
                continue
            start = self.pacer.next_start(kind, now)
            if start > now:
                first = not any(each.tries for each in lanes)
                for each in ready:
                    each.next_at = start
                    if first:
                        self.em.emit("backoff", key=each.key, cycle=0, wait_s=round(start - now, 2), reason="pace")
                if first:
                    self.em.log(f"  [{lane.key}] next request at {ts_hms(start)}, {start - now:.0f}s from now, to stay inside Colab's limit")
                continue
            allowed, change, left = lane.breaker.allow_request(now)
            if change:
                self.em.emit("circuit_state", key=lane.key, state=change)
            if not allowed:
                lane.next_at = now + left
                continue
            self.send(lane, now)

    @staticmethod
    def whose_turn(kind: str, ready: List[_Lane]) -> _Lane:
        if kind == "tpu":
            # All TPUs share one allowance. The better one gets five of six requests.
            best, *rest = ready
            return rest[0] if rest and best.tries >= 5 * (rest[0].tries + 1) else best
        return min(ready, key=lambda lane: (lane.asked_at, lane.spec.rank))

    def other_tpu_runs(self, lane: _Lane, now: float) -> bool:
        """Google gives an account one TPU at a time, so asking for a second is pointless."""
        tpu = next((m for m in self.machines if m.hw_key in ("v5e1", "v6e1") or m.variant.upper() == "TPU"), None)
        if tpu is None:
            self.blocker = None
            lane.blocked_since = 0.0
            return False
        lane.next_at = now + LOOK_EVERY_S
        lane.blocked_since = lane.blocked_since or now
        if now - lane.blocked_since >= RequestPacer.GAP_S["tpu"]:
            lane.blocked_since = now
            lane.skipped += 1
            lane.done = 0 < self.cfg.max_cycles <= lane.tries + lane.skipped
        if self.blocker != tpu.endpoint:
            self.blocker = tpu.endpoint
            name = tpu.endpoint if tpu.orphan else tpu.name
            self.em.emit("blocked", key=lane.key, session=tpu.name, endpoint=tpu.endpoint, hardware=tpu.hardware)
            self.em.log(
                f"  [{lane.key}] waiting: a TPU {tpu.hardware} is running, and Google gives an account no second one. "
                f"If you do not need it: colab stop -s {name}"
            )
        return True

    def send(self, lane: _Lane, now: float) -> None:
        lane.tries += 1
        lane.asked_at = now
        lane.lost = None
        most = self.cfg.max_cycles
        cycle = f"Cycle {lane.tries}/{most}" if most else f"Cycle {lane.tries}"
        self.em.emit("attempt_start", key=lane.key, cycle=lane.tries, max_cycles=most, session=lane.session)
        if self.cfg.single_compat:
            self.em.log(f"{cycle}: trying --tpu {lane.key} (session={lane.session})...")
        else:
            self.em.log(f"  [{lane.key}] {cycle}: asking Google for a {lane.spec.label}")
        self.pacer.started(lane.spec.kind, now)
        limit = max(self.cfg.request_timeout, ANSWER_LIMIT_S[lane.spec.kind])
        lane.request = self.be.begin_request(lane.key, lane.session, float(limit))

    # -- afterwards ----------------------------------------------------------------------------------------

    def leave_running(self, win: _Win) -> None:
        """It came without an answer to a request of this hunt, so it may as well belong to an open notebook."""
        self.em.log(f"NOTE: a {ACCELERATOR_CATALOG[win.key].label} is running too (session {win.session}). If you do not need it: colab stop -s {win.session}")

    def release(self, lesser: Iterable[_Win]) -> Tuple[List[str], List[str]]:
        """Give back machines that this hunt was granted. Returns (released targets, sessions still running)."""
        released: List[str] = []
        leaked: List[str] = []
        for win in sorted(lesser, key=lambda w: w.rank):
            if not win.ours:
                self.leave_running(win)
                continue
            self.em.log(f"Stopping duplicate lower-priority session '{win.session}' ({win.key}) to save CU...")
            ok, out = _stop_with_retry(self.be, win.session, retries=1)
            self.em.emit("loser_stopped" if ok else "loser_stop_failed", target=win.session, key=win.key, orphan=False, ok=ok, detail=out[:160])
            if ok:
                released.append(win.key)
            else:
                leaked.append(win.session)
                self.em.log(
                    f"CRITICAL WARNING: failed to stop duplicate loser '{win.session}' ({win.key}); "
                    f"stop manually to prevent double billing! ({out[:140]})"
                )
        return released, leaked

    def settle(self, winner: _Win) -> List[_Win]:
        """Read what else was granted, and wait a moment for lesser requests that are still open."""
        extra: List[_Win] = []
        while True:
            for lane in self.lanes:
                answer = lane.request.poll() if lane.request is not None else None
                if answer is None:
                    continue
                lane.request = None
                if answer.rc == 0 and (lane.key != winner.key or answer.endpoint not in (None, winner.endpoint)):
                    extra.append(_Win(lane.key, answer.session or lane.session, answer.endpoint, ours=True))
            waiting = any(lane.request is not None for lane in self.lanes if lane.key != winner.key)
            if not waiting or self.stop.is_set() or self.be.now() >= self.first_win + SETTLE_S:
                break
            self.be.sleep(self.be.tick_s, self.stop)
        self.warn_of_open_requests()
        return extra

    def warn_of_open_requests(self) -> None:
        for lane in self.lanes:
            if (lane.request is not None or self.may_still_arrive(lane)) and lane.key not in self.wins:
                self.em.log(
                    f"NOTE: Google may still be working on a request for a {lane.spec.label}. It can arrive until "
                    f"{ts_hms(lane.asked_at + DELIVERY_S)}. See `colab sessions`; stop it if you do not need it."
                )


@contextlib.contextmanager
def _keep_awake(be: ColabBackend) -> Iterable[None]:
    """A hunt can take all night: keep Windows from going to sleep meanwhile. The screen may still turn off."""
    keep = os.name == "nt" and isinstance(be, LiveColabBackend)
    if keep:
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # continuous | system required
    try:
        yield
    finally:
        if keep:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def run_hunt_session(
    cfg: HuntConfig,
    *,
    backend: Optional[ColabBackend] = None,
    emitter: Optional[HuntEventEmitter] = None,
    stop_event: Optional[threading.Event] = None,
) -> HuntResult:
    """One hunt from the budget check to a checked machine."""
    be: ColabBackend = backend if backend is not None else LiveColabBackend()
    em: HuntEventEmitter = emitter if emitter is not None else HuntEventEmitter(clock=be.now)
    external_stop = stop_event or threading.Event()
    rng_master = random.Random(cfg.seed) if cfg.seed is not None else random.Random()

    t_start = be.now()
    wanted = cfg.normalized_targets()
    preset = STRATEGY_PRESETS.get(cfg.strategy, STRATEGY_PRESETS["balanced"])
    ledger_path = Path(cfg.ledger_file) if cfg.ledger_file else default_ledger_path()

    # Ingest historical ledger into online Bayesian availability model
    bayes = BayesianAvailabilityModel(half_life_days=cfg.half_life_days)
    hist_records = load_ledger(ledger_path) if cfg.save_ledger or cfg.ledger_file else []
    n_ingested = bayes.ingest_history_records(hist_records, now_epoch=t_start)

    # Initial CU usage & budget guardrails
    usage = be.usage()
    em.emit("usage", **usage.to_dict())
    policy = BudgetPolicy(
        max_units=cfg.max_units,
        min_reserve_units=cfg.min_reserve_units,
        min_bill_hours=cfg.min_bill_hours,
    )
    budget = check_budget(wanted, usage, policy)
    for w in budget.warnings:
        em.emit("budget_warning", message=w)
        em.log(f"WARNING: {w}")

    if not budget.allowed and not cfg.adopt_only:
        em.emit("budget_blocked", reason=budget.reason, budget=budget.to_dict())
        em.log(f"BUDGET BLOCKED: {budget.reason}")
        return HuntResult(
            status="budget_blocked",
            exit_code=EXIT_BUDGET,
            duration_s=be.now() - t_start,
            usage=usage,
            budget=budget,
            reason=budget.reason,
        )

    active_targets = budget.allowed_targets if not cfg.adopt_only else wanted
    roi_metadata: Optional[Dict[str, Any]] = None
    if cfg.auto_target and active_targets:
        ordered_roi, roi_metadata = _resolve_autopilot_roi(active_targets, cfg, bayes, t_start)
        active_targets = ordered_roi
    session_names = {k: _session_name_for(cfg, k) for k in active_targets}

    # Thompson-sampled initial priority ordering & cost-efficiency plan
    sampled_plan = bayes.rank_targets(
        active_targets,
        when_epoch=t_start,
        use_thompson=preset.use_thompson,
        cost_weight=preset.cost_weight,
        rng=rng_master,
    )
    if cfg.auto_target and roi_metadata is not None:
        # Preserve Auto-Pilot ROI ordering ahead of raw Thompson ordering
        roi_rank = {k: idx for idx, k in enumerate(active_targets)}
        sampled_plan.sort(key=lambda pair: roi_rank.get(pair[0], len(roi_rank)))
    eff_ranking = rank_cost_efficiency(active_targets)
    plan_payload: Dict[str, Any] = {
        "strategy": cfg.strategy,
        "targets": active_targets,
        "sampled_order": [k for k, _ in sampled_plan],
        "sampled_scores": {k: sc for k, sc in sampled_plan},
        "efficiency": eff_ranking,
        "history_records": len(hist_records),
        "history_slots": n_ingested,
    }
    if roi_metadata is not None:
        plan_payload["roi_metadata"] = roi_metadata
    em.emit("strategy_plan", **plan_payload)
    em.emit(
        "hunt_start",
        targets=active_targets,
        max_cycles=cfg.max_cycles,
        wait=cfg.wait,
        max_wait=cfg.max_wait,
        grace_seconds=cfg.grace_seconds,
        strategy=cfg.strategy,
        balance=usage.balance,
        spendable=budget.spendable_units,
    )
    em.log(
        f"APEX HUNT START: targets={active_targets}, strategy={cfg.strategy}, "
        f"max_cycles={cfg.max_cycles}, grace={cfg.grace_seconds}s"
    )
    if budget.blocked_targets:
        for tk, why in budget.blocked_targets.items():
            em.log(f"  Skipped {tk} (budget): {why}")

    stats = _Stats()

    def ledger(status: str, winner_key: Optional[str] = None) -> Dict[str, Any]:
        rec = _build_ledger_record(
            start_epoch=t_start,
            duration_s=be.now() - t_start,
            targets=active_targets,
            status=status,
            winner_key=winner_key,
            tries=stats.tries,
            refused=stats.refused,
            timeouts=stats.timeouts,
            by_hour=stats.by_hour,
            by_target_hour=stats.by_target_hour,
            strategy=cfg.strategy,
            error_counts=stats.error_counts,
            usage=usage,
        )
        if cfg.save_ledger:
            append_ledger(ledger_path, rec)
        return rec

    def result(status: str, exit_code: int, **more: Any) -> HuntResult:
        return HuntResult(
            status=status,
            exit_code=exit_code,
            tries=stats.tries,
            refused=stats.refused,
            timeouts=stats.timeouts,
            error_counts=stats.error_counts,
            duration_s=max(0.0, be.now() - t_start),
            usage=usage,
            budget=budget,
            **more,
        )

    def lock(
        win: _Win,
        probe: Optional[HardwareProbeResult],
        stopped_losers: Sequence[str] = (),
        leaked: Sequence[str] = (),
    ) -> HuntResult:
        payload: Dict[str, Any] = {
            "winner_key": win.key,
            "winner_session": win.session,
            "winner_endpoint": win.endpoint,
            "adopted": win.adopted,
            "stopped_losers": list(stopped_losers),
            "reconciled_orphans": [],
            "leaked_sessions": list(leaked),
            "tries": stats.tries,
            "duration_s": round(max(0.0, be.now() - t_start), 2),
        }
        if roi_metadata is not None:
            payload["roi_metadata"] = {
                "source": roi_metadata.get("source"),
                "recommended_target": roi_metadata.get("recommended_target"),
                "workload": roi_metadata.get("workload"),
                "objective": roi_metadata.get("objective"),
                "model_params_b": roi_metadata.get("model_params_b"),
                "context_len": roi_metadata.get("context_len"),
                "winner_roi": (roi_metadata.get("units") or {}).get(win.key, {}),
            }
        if cfg.notify_webhook:
            ok_wh, detail_wh = be.send_webhook(cfg.notify_webhook, {"event": "hunt_locked", **payload})
            em.emit("webhook_result", ok=ok_wh, detail=detail_wh[:120])
        em.emit("hunt_locked", **payload)
        if cfg.single_compat:
            em.raw(f"TPU_READY:{win.session}")
        else:
            em.log(f"APEX_LOCKED {json.dumps(payload)}")
        rec = ledger("locked", win.key)

        hook_rc: Optional[int] = None
        hook_cmd = None
        if cfg.on_lock_hook:
            hook_cmd = resolve_hook_command(
                cfg.on_lock_hook,
                session=win.session,
                target=win.key,
                endpoint=win.endpoint or "",
                memory_gib=(probe.memory_gib if probe and probe.ok else ACCELERATOR_CATALOG[win.key].memory_gib),
            )
        if hook_cmd:
            em.emit("hook_start", hook=cfg.on_lock_hook, cmd=hook_cmd, session=win.session)
            em.log(f"Running post-lock hook: {hook_cmd}")
            hook_env = {k: v for k, v in os.environ.items() if k != "PYTHONHOME"}  # see tool_env
            hook_env.update(TRILL_LOCKED_SESSION=win.session, TRILL_LOCKED_TARGET=win.key, PYTHONUTF8="1")
            hook_rc, hook_out = be.run_hook(hook_cmd, cfg.hook_timeout, hook_env, on_line=lambda line: em.log(f"  | {line}"))
            em.emit("hook_result", hook=cfg.on_lock_hook, rc=hook_rc, detail=hook_out[-240:])
            em.log(f"Hook finished rc={hook_rc}")
        else:
            em.log("Colab takes an unused machine back after about 20 minutes, so put it to work now.")

        return result(
            "locked",
            EXIT_OK,
            winner_key=win.key,
            winner_session=win.session,
            winner_endpoint=win.endpoint,
            adopted=win.adopted,
            stopped_losers=list(stopped_losers),
            leaked_sessions=list(leaked),
            probe=probe,
            hook_rc=hook_rc,
            ledger_record=rec,
            roi_metadata=roi_metadata,
        )

    # Step 1: take a machine that is already there
    seen: Optional[List[SessionEntry]] = None
    for pause in (0.0, 2.0, 4.0, 8.0):
        be.sleep(pause, external_stop)
        seen = be.look()
        if seen is not None:
            break
    else:
        em.log("The account's machines cannot be read at the moment; the hunt starts anyway and keeps trying.")
    existing = _try_existing_or_orphan(be, seen or [], sorted(active_targets, key=lambda k: ACCELERATOR_CATALOG[k].rank), session_names, em)
    # The hunt leaves alone what was there before. Only a nameless machine of a wanted type may be a late arrival.
    baseline = {m.endpoint for m in seen or [] if not (m.orphan and m.hw_key in active_targets)}
    if existing is not None:
        there = _Win(existing[0], existing[1], existing[2], ours=False, adopted=existing[3])
        baseline.add(existing[2])
        better = [k for k in active_targets if ACCELERATOR_CATALOG[k].rank < there.rank]
        if ACCELERATOR_CATALOG[there.key].kind == "tpu":
            better = []  # while a TPU runs, Google gives no better one
        if better and not cfg.adopt_only:
            em.log(f"There is a {ACCELERATOR_CATALOG[there.key].label} already (session {there.session}); hunting for something better: {', '.join(better)}")
            active_targets = better
        else:
            em.log(f"Using existing session: {there.session}")
            probe_res = _run_verify(be, there.key, there.session, cfg, em) if cfg.verify_hw else None
            if probe_res is not None and not probe_res.ok and probe_res.conclusive:
                # Never auto-stop a pre-existing session we did not allocate!
                em.log(
                    f"WARNING: leaving pre-existing session '{there.session}' running after verify failure "
                    f"(never auto-stops sessions not allocated by this run)."
                )
                return result(
                    "failed",
                    EXIT_FAIL,
                    winner_key=there.key,
                    winner_session=there.session,
                    winner_endpoint=there.endpoint,
                    adopted=there.adopted,
                    probe=probe_res,
                    reason=f"pre-existing session failed verify (left running): {probe_res.reason}",
                )
            return lock(there, probe_res)

    if cfg.adopt_only:
        em.emit("hunt_exhausted", reason="adopt_only_none_found")
        em.raw(f"NO_EXISTING_{active_targets[0].upper()}_TO_ADOPT")
        return result("exhausted", EXIT_EXHAUSTED, reason="no existing session to adopt")

    # Step 2: hunt
    if any(ACCELERATOR_CATALOG[k].kind == "tpu" for k in active_targets):
        em.log(
            "Pace: one TPU request every 5 minutes. Google works on 6 per half hour and refuses the rest at once; "
            "each request may take 4 minutes. A v6e-1 is rare: about 1 or 2 in 100 requests brought one."
        )
    hunt = _Hunt(be, em, cfg, active_targets, session_names, baseline, stats, external_stop, rng_master)
    with _keep_awake(be):
        hunt.run()
    if external_stop.is_set() and not hunt.wins:
        hunt.look(at_once=True)  # one may have arrived this very moment

    if not hunt.wins:
        hunt.warn_of_open_requests()
        if hunt.unattached:
            em.log(f"A machine has arrived but could not be attached: {hunt.unattached}. See `colab sessions`.")
        if hunt.fatal is not None:
            err = hunt.fatal
            auth = err.error_class == ErrorClass.AUTH_EXPIRED
            return result(
                "auth_expired" if auth else "failed",
                EXIT_AUTH if auth else EXIT_FAIL,
                reason=f"{err.summary} | Fix: {err.remediation}",
                ledger_record=ledger("failed"),
            )
        if external_stop.is_set():
            em.emit("hunt_stopped", tries=stats.tries, reconciled_orphans=[], leaked_sessions=[])
            em.log(f"Hunt interrupted after {stats.tries} tries.")
            return result("stopped", EXIT_INTERRUPTED, ledger_record=ledger("stopped"))
        skipped = max(lane.skipped for lane in hunt.lanes)
        em.emit("hunt_exhausted", tries=stats.tries, max_cycles=cfg.max_cycles, leaked_sessions=[], skipped=skipped)
        if skipped:
            em.log(f"{skipped} turns passed without a request, because another TPU was running.")
        if cfg.single_compat:
            em.raw(f"NO_{active_targets[0].upper()}_AFTER_{cfg.max_cycles}_CYCLES")
        else:
            em.log("APEX HUNT FINISHED: no accelerator allocated within max_cycles.")
        return result("exhausted", EXIT_EXHAUSTED, ledger_record=ledger("exhausted"))

    # Step 3: keep the best machine, check it, give back what else this hunt was granted
    winner = hunt.best
    em.emit("alloc_won", key=winner.key, session=winner.session, all_wins=sorted(hunt.wins, key=lambda k: ACCELERATOR_CATALOG[k].rank))
    stopped_losers, leaked = hunt.release([w for w in hunt.wins.values() if w is not winner])
    probe_res = _run_verify(be, winner.key, winner.session, cfg, em) if cfg.verify_hw else None
    more_stopped, more_leaked = hunt.release(hunt.settle(winner))
    stopped_losers += more_stopped
    leaked += more_leaked
    em.emit(
        "reconcile",
        winner_session=winner.session,
        winner_endpoint=winner.endpoint,
        stopped_losers=stopped_losers,
        reconciled_orphans=[],
        leaked_sessions=leaked,
    )

    if probe_res is not None and not probe_res.ok and probe_res.conclusive:
        give_back = winner.ours and not cfg.keep_on_verify_fail
        if give_back:
            em.log(f"Stopping rejected session '{winner.session}' to prevent wasted CU...")
            be.stop_session(winner.session)
        else:
            em.log(f"WARNING: '{winner.session}' failed the check and keeps running. If you do not need it: colab stop -s {winner.session}")
        left = cfg.max_cycles - max(1, stats.tries) if cfg.max_cycles else 0
        if give_back and cfg.retry_on_verify_fail and (left > 0 or not cfg.max_cycles) and not external_stop.is_set():
            em.emit("verify_retry", key=winner.key, session=winner.session, remaining_cycles=left)
            em.log(f"Retrying hunt after rejecting {winner.session}...")
            ledger("failed")
            retry = dataclasses.replace(cfg, max_cycles=left, retry_on_verify_fail=False)
            again = run_hunt_session(retry, backend=be, emitter=em, stop_event=external_stop)
            again.tries += stats.tries
            again.refused += stats.refused
            again.timeouts += stats.timeouts
            return again
        return result(
            "failed",
            EXIT_FAIL,
            winner_key=winner.key,
            winner_session=winner.session,
            winner_endpoint=winner.endpoint,
            stopped_losers=stopped_losers,
            leaked_sessions=leaked,
            probe=probe_res,
            reason=probe_res.reason,
            ledger_record=ledger("failed"),
        )

    post_usage = be.usage()
    if post_usage.ok:
        em.emit("usage", **post_usage.to_dict())
    return lock(winner, probe_res, stopped_losers, leaked)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Apex Adaptive Colab Accelerator Hunter & Compute-Unit Intelligence Engine"
    )
    ap.add_argument(
        "--targets",
        default="v6e1,g4,a100",
        help=f"Comma-separated targets from {','.join(ACCELERATOR_CATALOG)}. "
        "A v5e1 next to v6e1 takes one of six TPU requests, and while it runs Google gives no v6e1",
    )
    ap.add_argument(
        "--strategy",
        choices=tuple(STRATEGY_PRESETS.keys()),
        default="balanced",
        help="Hunting strategy preset (default: balanced)",
    )
    ap.add_argument("--session", "-s", default=None, help="Optional session name override (single target)")
    ap.add_argument("--max-cycles", type=int, default=40, help="Requests per target; 0 = until one arrives")
    ap.add_argument("--wait", type=int, default=None, help="Seconds between GPU requests (default: strategy preset). TPU requests go out every 5 minutes")
    ap.add_argument("--max-wait", type=int, default=None, help="Longest wait between GPU requests")
    ap.add_argument("--request-timeout", type=int, default=285, help="Seconds to wait for an answer; at least 285 for a TPU, 60 for a GPU")
    ap.add_argument("--grace-seconds", type=int, default=None)
    ap.add_argument("--max-units", type=float, default=None, help="Hard cap on spendable Compute Units")
    ap.add_argument("--min-reserve-units", type=float, default=0.0, help="Hard CU reserve floor never to spend below")
    ap.add_argument("--min-bill-hours", type=float, default=0.25, help="Minimum session hours required per target")
    ap.add_argument("--max-runtime-minutes", type=float, default=None, help="Post-lock watchdog max runtime cap")
    ap.add_argument("--idle-minutes", type=float, default=20.0, help="Idle threshold for --reap-idle")
    ap.add_argument("--watchdog-idle-minutes", type=float, default=None, help="Post-lock watchdog idle cap")
    ap.add_argument("--watchdog-interval", type=float, default=30.0)
    ap.add_argument("--quota-cooldown", type=float, default=300.0)
    ap.add_argument("--ledger-file", type=Path, default=None, help="Override hunts.jsonl ledger path")
    ap.add_argument("--no-ledger", action="store_true", help="Do not write hunt results to hunts.jsonl")
    ap.add_argument("--events", action="store_true", help="Emit __TRILL_EVENT__ JSONL lines alongside human logs")
    ap.add_argument("--jsonl", action="store_true", help="Emit pure JSONL events only on stdout")
    ap.add_argument("--events-file", type=Path, default=None, help="Also append JSONL events to this file")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-lock hardware chip & HBM verification")
    ap.add_argument("--keep-on-verify-fail", action="store_true", help="Keep VM running if hardware verification fails")
    ap.add_argument("--retry-on-verify-fail", action="store_true", help="Stop downgraded/broken VM and continue hunting")
    ap.add_argument("--adopt-only", action="store_true", help="Only adopt an existing live session; never allocate")
    ap.add_argument("--recommend", action="store_true", help="Print CU efficiency ranking & Bayesian best windows")
    ap.add_argument("--plan", action="store_true", help="Inspect CU usage, budget guardrails, and strategy plan without allocating")
    ap.add_argument("--reap-idle", action="store_true", help="Detect idle/orphan Colab sessions burning CU")
    ap.add_argument("--reap-confirm", action="store_true", help="Actually stop flagged idle/orphan sessions (with --reap-idle)")
    ap.add_argument("--on-lock-hook", default=None, help="Post-lock hook: deploy|serve|train|notify|<cmd>")
    ap.add_argument("--hook-timeout", type=int, default=300, help="Seconds the hook may run; 0 = no limit")
    ap.add_argument("--notify-webhook", default=None, help="Optional HTTP(S) webhook POST on lock")
    ap.add_argument("--simulate", action="store_true", help="Offline fault-injection simulator")
    ap.add_argument("--sim-scenario", default="happy", help="Simulator scenario name, path to JSON file, or 'measured' for a Colab that behaves like the real one")
    ap.add_argument("--sim-seed", type=int, default=42)
    ap.add_argument("--sim-balance", type=float, default=200.0)
    ap.add_argument("--sim-speed", type=float, default=0.0, help="Simulator real-time factor (0 = instant)")
    # Optional Colab Unit Economy Auto-Pilot ROI guidance
    ap.add_argument("--auto-target", action="store_true", help="Order & filter targets using trill.autopilot ROI")
    ap.add_argument("--workload", default="inference", help="Auto-Pilot workload: inference|pretrain|sft_full|lora|dora|qlora|dpo|grpo|spec_grpo")
    ap.add_argument("--model-params-b", type=float, default=30.0, help="Model size in billions for Auto-Pilot ROI")
    ap.add_argument("--active-params-b", type=float, default=None, help="Active params in billions for MoE models")
    ap.add_argument("--context-len", type=int, default=8192, help="Target context length for Auto-Pilot ROI")
    ap.add_argument("--batch-size", type=int, default=1, help="Batch size for Auto-Pilot ROI")
    ap.add_argument("--quant-mode", default="w4a8", help="Quantization scheme for Auto-Pilot ROI")
    ap.add_argument("--objective", default="max_roi_per_cu", help="Auto-Pilot objective: max_roi_per_cu|max_throughput|min_cost|min_wait_adjusted_roi")
    ap.add_argument("--no-turbo-kv", action="store_true", help="Disable TurboQuant-WH KV modeling in Auto-Pilot")
    ap.add_argument("--no-adaptive-spec", action="store_true", help="Disable adaptive spec-tree modeling in Auto-Pilot")
    return ap


def _make_backend_from_args(args: argparse.Namespace) -> ColabBackend:
    if not args.simulate:
        return LiveColabBackend()
    custom_spec = None
    scenario = args.sim_scenario
    if scenario == "measured":
        from colab_sim import MeasuredColab

        return MeasuredColab(seed=args.sim_seed, balance=args.sim_balance, chance={"v6e1": 0.017, "g4": 0.02, "a100": 0.02})
    scen_path = Path(scenario)
    if scen_path.is_file():
        custom_spec = json.loads(scen_path.read_text(encoding="utf-8"))
        scenario = "custom"
    return SimulatedColabBackend(
        scenario=scenario,
        seed=args.sim_seed,
        balance=args.sim_balance,
        speed=args.sim_speed,
        custom_spec=custom_spec,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    mode = "jsonl" if args.jsonl else ("events" if args.events else "human")
    backend = _make_backend_from_args(args)
    emitter = HuntEventEmitter(mode=mode, events_file=args.events_file, clock=backend.now)

    try:
        targets = [normalize_target_key(t) for t in args.targets.split(",") if t.strip()]
        for t in targets:
            if t not in ACCELERATOR_CATALOG:
                emitter.emit("hunt_error", error_class="invalid_target", summary=f"Unknown target: {t}")
                emitter.log(f"Unknown target: {t} (valid: {', '.join(ACCELERATOR_CATALOG)})")
                return EXIT_EXHAUSTED
    except Exception as exc:
        emitter.log(str(exc))
        return EXIT_EXHAUSTED

    # Mode: --recommend
    if args.recommend:
        ledger = args.ledger_file or default_ledger_path()
        bayes = BayesianAvailabilityModel()
        hist = load_ledger(ledger)
        bayes.ingest_history_records(hist, now_epoch=backend.now())
        ranking = rank_cost_efficiency(targets)
        windows = {t: bayes.best_windows(t, top_k=3) for t in targets}
        payload = {"efficiency": ranking, "best_windows": windows, "history_records": len(hist)}
        emitter.emit("recommend", **payload)
        if mode != "jsonl":
            emitter.log("=== Cost Efficiency Ranking (est. CU/hr) ===")
            for r in ranking:
                emitter.log(
                    f"  {r['label']:10s} | {r['memory_gib']:5.1f} GiB | {r['bf16_tflops']:6.0f} TFLOP/s | "
                    f"~{r['est_cu_per_hr']:4.1f} CU/hr | {r['tflops_per_cu']:5.1f} TF/CU | {r['tok_s_per_cu']:4.1f} tok/s/CU"
                )
            emitter.log("=== Best Historical Windows (Bayesian Posterior) ===")
            for t, ws in windows.items():
                top = ", ".join(f"{w['hour']:02d}:00 ({w['mean']*100:.0f}%)" for w in ws)
                emitter.log(f"  {t:6s}: {top}")
        return EXIT_OK

    # Mode: --reap-idle
    if args.reap_idle:
        reap_idle_sessions(
            backend,
            idle_minutes=args.idle_minutes,
            confirm=args.reap_confirm,
            emitter=emitter,
        )
        return EXIT_OK

    preset = STRATEGY_PRESETS[args.strategy]
    wait = args.wait if args.wait is not None else preset.wait
    max_wait = args.max_wait if args.max_wait is not None else max(preset.max_wait, wait)
    grace = args.grace_seconds if args.grace_seconds is not None else preset.grace_seconds

    # Mode: --plan
    if args.plan:
        usage = backend.usage()
        policy = BudgetPolicy(
            max_units=args.max_units,
            min_reserve_units=args.min_reserve_units,
            min_bill_hours=args.min_bill_hours,
        )
        decision = check_budget(targets, usage, policy)
        ranking = rank_cost_efficiency(targets)
        emitter.emit("usage", **usage.to_dict())
        emitter.emit("strategy_plan", strategy=args.strategy, budget=decision.to_dict(), efficiency=ranking)
        if mode != "jsonl":
            emitter.log(
                f"PLAN ({args.strategy}): balance={usage.balance} rate={usage.rate_per_hr}/hr "
                f"allowed={decision.allowed_targets} blocked={decision.blocked_targets}"
            )
        return EXIT_OK if decision.allowed else EXIT_BUDGET

    problem = None if args.simulate else hook_problem(args.on_lock_hook)
    if problem:
        emitter.emit("hunt_error", error_class="bad_hook", summary=problem)
        emitter.log(f"Not starting: {problem}")
        return EXIT_FAIL

    # Install graceful SIGINT/SIGTERM teardown handler
    stop_event = threading.Event()
    if threading.current_thread() is threading.main_thread():
        def _handle_sig(signum: int, _frame: Any) -> None:
            stop_event.set()
            if isinstance(backend, LiveColabBackend):
                backend.kill_all_active()

        for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
            if sig is not None:
                try:
                    signal.signal(sig, _handle_sig)
                except (ValueError, OSError):
                    pass

    cfg = HuntConfig(
        targets=targets,
        strategy=args.strategy,
        session_override=args.session,
        max_cycles=max(0, args.max_cycles),
        wait=max(1, wait),
        max_wait=max(wait, max_wait),
        request_timeout=max(5, args.request_timeout),
        grace_seconds=max(1, grace),
        max_units=args.max_units,
        min_reserve_units=max(0.0, args.min_reserve_units),
        min_bill_hours=max(0.01, args.min_bill_hours),
        max_runtime_minutes=args.max_runtime_minutes,
        watchdog_idle_minutes=args.watchdog_idle_minutes,
        watchdog_interval_s=max(1.0, args.watchdog_interval),
        quota_cooldown_s=max(1.0, args.quota_cooldown),
        adopt_only=args.adopt_only,
        verify_hw=not args.no_verify,
        keep_on_verify_fail=args.keep_on_verify_fail,
        retry_on_verify_fail=args.retry_on_verify_fail,
        ledger_file=args.ledger_file,
        save_ledger=(not args.no_ledger and not args.simulate),
        pace_file=None if args.simulate else default_pace_path(),
        on_lock_hook=args.on_lock_hook,
        hook_timeout=max(5, args.hook_timeout) if args.hook_timeout > 0 else 0,
        notify_webhook=args.notify_webhook,
        seed=args.sim_seed if args.simulate else None,
        auto_target=bool(args.auto_target),
        workload=str(args.workload),
        model_params_b=float(args.model_params_b),
        active_params_b=float(args.active_params_b) if args.active_params_b is not None else None,
        context_len=int(args.context_len),
        batch_size=int(args.batch_size),
        quant_mode=str(args.quant_mode),
        objective=str(args.objective),
        use_turbo_kv=not bool(args.no_turbo_kv),
        use_adaptive_spec=not bool(args.no_adaptive_spec),
    )

    try:
        result = run_hunt_session(cfg, backend=backend, emitter=emitter, stop_event=stop_event)
    finally:
        backend.close()

    # Optional post-lock watchdog loop (CLI mode only)
    if (
        result.status == "locked"
        and result.winner_session
        and (cfg.max_runtime_minutes is not None or cfg.watchdog_idle_minutes is not None)
    ):
        run_post_lock_watchdog(
            backend,
            result.winner_session,
            result.winner_key or targets[0],
            max_runtime_minutes=cfg.max_runtime_minutes,
            idle_minutes=cfg.watchdog_idle_minutes,
            poll_interval_s=cfg.watchdog_interval_s,
            stop_event=stop_event,
            emitter=emitter,
        )

    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
