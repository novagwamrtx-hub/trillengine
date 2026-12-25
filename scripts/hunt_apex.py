#!/usr/bin/env python3
"""Apex Adaptive Colab Accelerator Hunter & Compute-Unit Intelligence Engine.

Legitimate, polite, zero-waste accelerator hunting across Google Colab TPUs and GPUs:
  - Targets: v6e1, h100, g4, a100, l4, v5e1, t4
  - Compute-Unit Intelligence: live CU balance & burn rate, runway forecast, hard budget
    caps (--max-units, --min-reserve-units), cost-efficiency ranking (TFLOPS/CU & tok/s/CU),
    idle/orphan session detection & explicit reaper hooks.
  - Adaptive Hunting Engine: online hierarchical Beta-Binomial / Thompson-Sampling
    time-of-day x weekday x target availability model with exponential recency decay,
    decorrelated jittered backoff, error-class circuit breakers (auth_expired fast-fail
    with exact gcloud/colab recovery command, quota_exhausted cooldown, rate_limited
    Retry-After, capacity_denied adaptive probe, transient fast retry), priority-tiered
    racing with atomic winner-takes-all loser cancellation + server-side reconciliation
    sweep (zero double-billing!), and orphan session reconciliation/adoption.
  - Post-Lock Hardware Verification & Automation: verifies attached chip identity, HBM
    health, and tiny tensor sanity check (rejecting downgraded/broken VMs cleanly),
    graceful SIGINT/SIGTERM teardown, structured JSONL telemetry (--events / --jsonl /
    --events-file), offline fault-injection simulator (--simulate), and pluggable
    post-lock hooks (deploy, serve, train, notify, custom command, webhook).

Zero external dependencies beyond Python's standard library.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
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


# Estimated CU/hr figures reflect typical Google Colab pricing tiers and are clearly
# labeled as estimates whenever live `colab usage` rate is not active.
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
        est_cu_per_hr=4.8,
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
        est_cu_per_hr=6.8,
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
        est_cu_per_hr=2.4,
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
        est_cu_per_hr=2.9,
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


def normalize_target_key(raw: str) -> str:
    return raw.strip().lower().replace("-", "").replace("_", "")


def ts_hms(epoch: Optional[float] = None) -> str:
    if epoch is None:
        return datetime.now().strftime("%H:%M:%S")
    return datetime.fromtimestamp(epoch).strftime("%H:%M:%S")


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text)


def find_colab_python() -> Optional[str]:
    for cand in COLAB_PY_CANDIDATES:
        if os.path.exists(cand):
            return cand
    return None


def make_colab_env(request_timeout: int = 180) -> Dict[str, str]:
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(request_timeout)
    return env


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
        self.stream.write(line + "\n")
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
    UNKNOWN = "unknown"


_RE_HTTP_STATUS = re.compile(r"(?:^|[^\d.])(401|403|429|502|503|504)(?:$|[^\d])")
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

class ColabBackend(Protocol):
    def now(self) -> float: ...
    def sleep(self, seconds: float, stop_event: threading.Event) -> None: ...
    def usage(self) -> UsageSnapshot: ...
    def list_sessions(self) -> List[SessionEntry]: ...
    def adopt_session(self, target_key: str, session_name: str) -> Tuple[bool, str]: ...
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
    ) -> Tuple[int, str]: ...
    def send_webhook(self, url: str, payload: Dict[str, Any]) -> Tuple[bool, str]: ...


class LiveColabBackend:
    """Real Colab CLI backend using subprocess with safe process-group teardown."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_procs: List[subprocess.Popen[str]] = []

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
                env=env,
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

    def list_sessions(self) -> List[SessionEntry]:
        rc, out = self._run(["colab", "sessions"], timeout=30)
        if rc != 0:
            return []
        return parse_sessions_text(out)

    def adopt_session(self, target_key: str, session_name: str) -> Tuple[bool, str]:
        py = find_colab_python() or sys.executable
        rc, out = self._run([py, "-c", ADOPT_CODE, session_name, target_key.upper()], timeout=30)
        return rc == 0, out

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
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        else:
            kwargs["start_new_session"] = True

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
            tmp.write(HW_PROBE_CODE)
            tmp_path = Path(tmp.name)
        try:
            rc, out = self._run(["colab", "exec", "-s", session_name, "-f", str(tmp_path)], timeout=120)
        finally:
            tmp_path.unlink(missing_ok=True)
        for line in reversed(out.splitlines()):
            if line.startswith(HW_PROBE_MARKER):
                try:
                    return json.loads(line[len(HW_PROBE_MARKER):])
                except json.JSONDecodeError:
                    break
        return {"ok": False, "platform": "unknown", "device_count": 0, "errors": [f"probe_rc={rc}:{out[:240]}"]}

    def run_hook(self, cmd: str, timeout: int, env: Dict[str, str]) -> Tuple[int, str]:
        try:
            argv = split_hook_argv(cmd)
            p = subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
            )
            return p.returncode, (p.stdout or "").strip()
        except subprocess.TimeoutExpired:
            return 124, f"hook TIMEOUT after {timeout}s"
        except Exception as exc:
            return 1, f"hook ERROR: {exc}"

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


class SimulatedColabBackend:
    """100% offline deterministic fault-injection simulator for Colab APIs."""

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

    def list_sessions(self) -> List[SessionEntry]:
        with self._lock:
            return [dataclasses.replace(s) for s in self.sessions.values()]

    def adopt_session(self, target_key: str, session_name: str) -> Tuple[bool, str]:
        with self._lock:
            for ep, s in self.sessions.items():
                if s.orphan and s.hw_key == target_key:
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
            return 1, "HTTP 503 Service Unavailable", 0.3

        if sc == "downgraded_chip":
            with self._lock:
                self._register_session(target_key, session_name)
            return 0, f"Allocated {target_key}", 0.3

        if sc == "all_denied":
            return 1, "HTTP 503 Service Unavailable: no capacity", 0.3

        if sc == "capacity_then_win":
            if n < 3:
                return 1, "HTTP 503 Service Unavailable: no capacity", 0.4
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
            return 1, "HTTP 503 Service Unavailable", 0.2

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

    def run_hook(self, cmd: str, timeout: int, env: Dict[str, str]) -> Tuple[int, str]:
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
    return spec.format(
        session=session,
        target=target,
        endpoint=endpoint,
        memory_gib=f"{memory_gib:.2f}",
    )


# ---------------------------------------------------------------------------
# Main Hunting Engine
# ---------------------------------------------------------------------------

@dataclass
class HuntConfig:
    targets: List[str] = field(default_factory=lambda: ["v6e1", "g4", "a100", "v5e1"])
    strategy: str = "balanced"
    session_override: Optional[str] = None
    max_cycles: int = 40
    wait: int = 15
    max_wait: int = 60
    request_timeout: int = 280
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
    hook_timeout: int = 300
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
    probe_raw = backend.probe_hardware(session, key)
    res = evaluate_hardware_probe(
        key,
        probe_raw,
        min_memory_gib_override=cfg.min_memory_gib_override,
    )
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


def _reconcile_duplicates(
    backend: ColabBackend,
    *,
    wanted_keys: Sequence[str],
    winner_session: str,
    winner_endpoint: Optional[str],
    baseline_endpoints: set[str],
    session_names: Dict[str, str],
    emitter: HuntEventEmitter,
) -> Tuple[List[str], List[str]]:
    """Stop any duplicate or newly spawned orphan sessions created during this hunt.

    Returns ``(stopped_ids, leaked_ids)``.
    """
    stopped: List[str] = []
    leaked: List[str] = []
    tracked_names = set(session_names.values())
    wanted_set = set(wanted_keys)
    sessions = backend.list_sessions()
    for s in sessions:
        if s.endpoint == winner_endpoint or (not s.orphan and s.name == winner_session):
            continue
        is_new_orphan = s.orphan and s.endpoint not in baseline_endpoints and s.hw_key in wanted_set
        is_duplicate_named = (not s.orphan) and s.name in tracked_names and s.endpoint not in baseline_endpoints
        if not (is_new_orphan or is_duplicate_named):
            continue
        target_id = s.endpoint if s.orphan else s.name
        ok, out = _stop_with_retry(backend, target_id, retries=1)
        if ok:
            stopped.append(target_id)
            emitter.emit(
                "loser_stopped",
                target=target_id,
                key=s.hw_key,
                orphan=s.orphan,
                ok=True,
                detail=out[:160],
            )
            emitter.log(f"Reconcile: stopped duplicate session '{target_id}' ({s.hw_key}) -> OK")
        else:
            leaked.append(target_id)
            emitter.emit(
                "loser_stop_failed",
                target=target_id,
                key=s.hw_key,
                orphan=s.orphan,
                ok=False,
                detail=out[:160],
            )
            emitter.log(
                f"CRITICAL WARNING: failed to stop duplicate session '{target_id}' ({s.hw_key}); "
                f"stop manually to avoid double billing! ({out[:140]})"
            )
    return stopped, leaked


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
    targets: Sequence[str],
    cfg: HuntConfig,
    session_names: Dict[str, str],
    emitter: HuntEventEmitter,
) -> Optional[Tuple[str, str, str, bool]]:
    """Return (key, session_name, endpoint, was_adopted) if a live matching session exists."""
    sessions = backend.list_sessions()
    if not sessions:
        return None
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
                ok, out = backend.adopt_session(key, desired)
                emitter.emit("session_adopted", key=key, session=desired, endpoint=s.endpoint, ok=ok, detail=out[:160])
                if ok:
                    emitter.log(f"ADOPTED orphan {s.endpoint} as {desired}")
                    return key, desired, s.endpoint, True
                continue
            return key, s.name, s.endpoint, False
    return None


def run_hunt_session(
    cfg: HuntConfig,
    *,
    backend: Optional[ColabBackend] = None,
    emitter: Optional[HuntEventEmitter] = None,
    stop_event: Optional[threading.Event] = None,
) -> HuntResult:
    """Execute one full adaptive hunting session with guardrails, racing & verification."""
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

    # Baseline sessions snapshot so reconciliation never stops a user's pre-existing VM
    baseline_sessions = be.list_sessions()
    baseline_endpoints = {s.endpoint for s in baseline_sessions}

    def finalize_lock(
        w_key: str,
        w_session: str,
        w_endpoint: Optional[str],
        *,
        adopted: bool,
        stopped_losers: List[str],
        reconciled_orphans: List[str],
        leaked_sessions: Optional[List[str]] = None,
        tries: int,
        refused: int,
        timeouts: int,
        error_counts: Dict[str, int],
        by_hour: Dict[int, List[int]],
        by_target_hour: Dict[Tuple[str, int, int], List[int]],
        probe: Optional[HardwareProbeResult],
    ) -> HuntResult:
        leaked = list(leaked_sessions or [])
        dur = max(0.0, be.now() - t_start)
        hook_rc: Optional[int] = None
        if cfg.on_lock_hook:
            hook_cmd = resolve_hook_command(
                cfg.on_lock_hook,
                session=w_session,
                target=w_key,
                endpoint=w_endpoint or "",
                memory_gib=(probe.memory_gib if probe else ACCELERATOR_CATALOG[w_key].memory_gib),
            )
            if hook_cmd:
                em.emit("hook_start", hook=cfg.on_lock_hook, cmd=hook_cmd, session=w_session)
                em.log(f"Running post-lock hook: {hook_cmd}")
                hook_env = os.environ.copy()
                hook_env["TRILL_LOCKED_SESSION"] = w_session
                hook_env["TRILL_LOCKED_TARGET"] = w_key
                hook_rc, hook_out = be.run_hook(hook_cmd, cfg.hook_timeout, hook_env)
                em.emit("hook_result", hook=cfg.on_lock_hook, rc=hook_rc, detail=hook_out[:240])
                em.log(f"Hook finished rc={hook_rc}: {hook_out[:120]}")

        lock_payload: Dict[str, Any] = {
            "winner_key": w_key,
            "winner_session": w_session,
            "winner_endpoint": w_endpoint,
            "adopted": adopted,
            "stopped_losers": stopped_losers,
            "reconciled_orphans": reconciled_orphans,
            "leaked_sessions": leaked,
            "tries": tries,
            "duration_s": round(dur, 2),
        }
        if roi_metadata is not None:
            w_meta = (roi_metadata.get("units") or {}).get(w_key, {})
            lock_payload["roi_metadata"] = {
                "source": roi_metadata.get("source"),
                "recommended_target": roi_metadata.get("recommended_target"),
                "workload": roi_metadata.get("workload"),
                "objective": roi_metadata.get("objective"),
                "model_params_b": roi_metadata.get("model_params_b"),
                "context_len": roi_metadata.get("context_len"),
                "winner_roi": w_meta,
            }
        if cfg.notify_webhook:
            ok_wh, detail_wh = be.send_webhook(cfg.notify_webhook, {"event": "hunt_locked", **lock_payload})
            em.emit("webhook_result", ok=ok_wh, detail=detail_wh[:120])

        em.emit("hunt_locked", **lock_payload)
        if cfg.single_compat:
            em.raw(f"TPU_READY:{w_session}")
        else:
            em.log(f"APEX_LOCKED {json.dumps(lock_payload)}")

        rec = _build_ledger_record(
            start_epoch=t_start,
            duration_s=dur,
            targets=active_targets,
            status="locked",
            winner_key=w_key,
            tries=tries,
            refused=refused,
            timeouts=timeouts,
            by_hour=by_hour,
            by_target_hour=by_target_hour,
            strategy=cfg.strategy,
            error_counts=error_counts,
            usage=usage,
        )
        if cfg.save_ledger:
            append_ledger(ledger_path, rec)

        return HuntResult(
            status="locked",
            exit_code=EXIT_OK,
            winner_key=w_key,
            winner_session=w_session,
            winner_endpoint=w_endpoint,
            adopted=adopted,
            stopped_losers=stopped_losers,
            reconciled_orphans=reconciled_orphans,
            leaked_sessions=leaked,
            tries=tries,
            refused=refused,
            timeouts=timeouts,
            error_counts=error_counts,
            duration_s=dur,
            usage=usage,
            budget=budget,
            probe=probe,
            hook_rc=hook_rc,
            ledger_record=rec,
            roi_metadata=roi_metadata,
        )

    # Step 1: check for existing live session or adoptable orphan before allocating
    existing = _try_existing_or_orphan(be, active_targets, cfg, session_names, em)
    if existing is not None:
        ekey, esess, eep, adopted = existing
        em.log(f"Using existing session: {esess}")
        probe_res: Optional[HardwareProbeResult] = None
        if cfg.verify_hw:
            probe_res = _run_verify(be, ekey, esess, cfg, em)
            if not probe_res.ok:
                # Never auto-stop a pre-existing session we did not allocate!
                em.log(
                    f"WARNING: leaving pre-existing session '{esess}' running after verify failure "
                    f"(never auto-stops sessions not allocated by this run)."
                )
                return HuntResult(
                    status="failed",
                    exit_code=EXIT_FAIL,
                    winner_key=ekey,
                    winner_session=esess,
                    winner_endpoint=eep,
                    adopted=adopted,
                    probe=probe_res,
                    duration_s=be.now() - t_start,
                    reason=f"pre-existing session failed verify (left running): {probe_res.reason}",
                )
            else:
                return finalize_lock(
                    ekey, esess, eep,
                    adopted=adopted,
                    stopped_losers=[],
                    reconciled_orphans=[],
                    tries=0, refused=0, timeouts=0,
                    error_counts={}, by_hour={}, by_target_hour={},
                    probe=probe_res,
                )
        else:
            return finalize_lock(
                ekey, esess, eep,
                adopted=adopted,
                stopped_losers=[],
                reconciled_orphans=[],
                tries=0, refused=0, timeouts=0,
                error_counts={}, by_hour={}, by_target_hour={},
                probe=None,
            )

    if cfg.adopt_only:
        tag = f"NO_EXISTING_{active_targets[0].upper()}_TO_ADOPT"
        em.emit("hunt_exhausted", reason="adopt_only_none_found")
        em.raw(tag)
        return HuntResult(
            status="exhausted",
            exit_code=EXIT_EXHAUSTED,
            duration_s=be.now() - t_start,
            usage=usage,
            budget=budget,
            reason="no existing session to adopt",
        )

    # Step 2: Priority-tiered parallel racing with atomic winner-takes-all coordination
    stop_event = threading.Event()
    lock = threading.Lock()
    wins: Dict[str, str] = {}  # key -> session_name
    first_win_time: List[Optional[float]] = [None]
    auth_error: List[Optional[ClassifiedError]] = [None]
    stats_tries = [0]
    stats_refused = [0]
    stats_timeouts = [0]
    error_counts: Dict[str, int] = {}
    by_hour: Dict[int, List[int]] = {}
    by_target_hour: Dict[Tuple[str, int, int], List[int]] = {}
    breakers: Dict[str, CircuitBreaker] = {
        k: CircuitBreaker(quota_cooldown_s=cfg.quota_cooldown_s) for k in active_targets
    }
    in_flight: Dict[str, bool] = {k: False for k in active_targets}

    def combined_stopped() -> bool:
        return stop_event.is_set() or external_stop.is_set()

    def record_obs(key: str, outcome_ok: bool, is_timeout: bool, ec: Optional[ErrorClass], epoch: float) -> None:
        dt = datetime.fromtimestamp(epoch)
        with lock:
            stats_tries[0] += 1
            if not outcome_ok:
                if is_timeout:
                    stats_timeouts[0] += 1
                else:
                    stats_refused[0] += 1
            if ec is not None:
                error_counts[ec.value] = error_counts.get(ec.value, 0) + 1
            bh = by_hour.setdefault(dt.hour, [0, 0])
            bh[0] += 1
            bh[1] += int(outcome_ok)
            bth = by_target_hour.setdefault((key, dt.weekday(), dt.hour), [0, 0])
            bth[0] += 1
            bth[1] += int(outcome_ok)
            bayes.update(key, dt.hour, 1.0 if outcome_ok else 0.0, 0.0 if outcome_ok else 1.0, weekday=dt.weekday())

    best_possible_rank = min(ACCELERATOR_CATALOG[k].rank for k in active_targets)

    # Worker launch order informed by Thompson Sampling (still honors priority rank for winner pick)
    launch_order = [k for k, _ in sampled_plan]

    def worker(key: str) -> None:
        spec = ACCELERATOR_CATALOG[key]
        session = session_names[key]
        local_rng = random.Random(rng_master.randint(0, 2**32 - 1))
        breaker = breakers[key]
        wait_s = float(cfg.wait)

        for cycle in range(1, cfg.max_cycles + 1):
            if combined_stopped():
                return

            # Honor circuit breaker state
            now_chk = be.now()
            allowed, cb_trans, wait_cb = breaker.allow_request(now_chk)
            if cb_trans:
                em.emit("circuit_state", key=key, state=cb_trans)
            if not allowed:
                em.emit("backoff", key=key, cycle=cycle, wait_s=round(wait_cb, 2), reason="circuit_open")
                be.sleep(wait_cb, stop_event)
                if combined_stopped():
                    return
                allowed, cb_trans2, _ = breaker.allow_request(be.now())
                if cb_trans2:
                    em.emit("circuit_state", key=key, state=cb_trans2)
                if not allowed:
                    continue

            # Check if a matching session appeared externally before allocating
            live_match = _try_existing_or_orphan(be, [key], cfg, session_names, em)
            if live_match is not None:
                lk, ls, _lep, _lad = live_match
                with lock:
                    if lk not in wins:
                        wins[lk] = ls
                        if first_win_time[0] is None:
                            first_win_time[0] = be.now()
                        if spec.rank == best_possible_rank:
                            stop_event.set()
                return

            with lock:
                in_flight[key] = True
            em.emit(
                "attempt_start",
                key=key,
                cycle=cycle,
                max_cycles=cfg.max_cycles,
                session=session,
            )
            if cfg.single_compat:
                em.log(f"Cycle {cycle}/{cfg.max_cycles}: trying --tpu {key} (session={session})...")
            else:
                em.log(f"  [{key}] Cycle {cycle}/{cfg.max_cycles}: colab new {' '.join(spec.colab_flags)} -s {session}")

            rc, out, elapsed = be.allocate(key, session, cfg.request_timeout, stop_event)
            with lock:
                in_flight[key] = False

            if combined_stopped() and rc != 0:
                return

            obs_now = be.now()
            if rc == 0:
                cb_reset = breaker.record_success()
                if cb_reset:
                    em.emit("circuit_state", key=key, state=cb_reset)
                record_obs(key, True, False, None, obs_now)
                em.emit(
                    "attempt_result",
                    key=key,
                    cycle=cycle,
                    ok=True,
                    rc=0,
                    elapsed_s=round(elapsed, 2),
                )
                if cfg.single_compat:
                    em.log(f"SUCCESS! Allocated {key} as {session}!")
                else:
                    em.log(f"  [{key}] >>> ALLOCATED in {elapsed:.1f}s! ({out.splitlines()[-1][:120] if out.strip() else 'ok'})")
                with lock:
                    wins[key] = session
                    if first_win_time[0] is None:
                        first_win_time[0] = obs_now
                    if spec.rank == best_possible_rank:
                        stop_event.set()
                return

            classified = classify_error(rc, out)
            is_timeout = classified.error_class == ErrorClass.CLIENT_TIMEOUT
            record_obs(key, False, is_timeout, classified.error_class, obs_now)
            em.emit(
                "attempt_result",
                key=key,
                cycle=cycle,
                ok=False,
                rc=rc,
                elapsed_s=round(elapsed, 2),
                error_class=classified.error_class.value,
                http_status=classified.http_status,
                summary=classified.summary,
            )

            # AUTH_EXPIRED: fast-fail entire hunt with exact recovery command!
            if classified.error_class == ErrorClass.AUTH_EXPIRED:
                em.log(f"  [{key}] AUTH EXPIRED: {classified.summary}")
                em.log(f"  Run to re-authenticate: {classified.remediation}")
                em.emit(
                    "hunt_error",
                    error_class="auth_expired",
                    key=key,
                    summary=classified.summary,
                    remediation=classified.remediation,
                )
                with lock:
                    if auth_error[0] is None:
                        auth_error[0] = classified
                    stop_event.set()
                return

            # CLIENT_TIMEOUT: immediately reconcile in case server DID allocate!
            if is_timeout:
                orphan_match = _try_existing_or_orphan(be, [key], cfg, session_names, em)
                if orphan_match is not None:
                    lk, ls, _lep, _lad = orphan_match
                    em.log(f"  [{key}] Client timed out, BUT session '{ls}' was created server-side — adopting!")
                    with lock:
                        wins[lk] = ls
                        if first_win_time[0] is None:
                            first_win_time[0] = be.now()
                        if spec.rank == best_possible_rank:
                            stop_event.set()
                    return

            next_wait, cb_trans = breaker.record_failure(
                classified,
                obs_now,
                wait_s,
                float(cfg.wait),
                float(cfg.max_wait),
                local_rng,
            )
            if cb_trans:
                em.emit("circuit_state", key=key, state=cb_trans, error_class=classified.error_class.value)
            wait_s = min(float(cfg.max_wait), next_wait) if classified.error_class not in (
                ErrorClass.QUOTA_EXHAUSTED, ErrorClass.RATE_LIMITED
            ) else float(cfg.wait)

            if cfg.single_compat:
                em.log(f"  {key}: {classified.summary[:180]}")
            else:
                em.log(
                    f"  [{key}] failed rc={rc} ({elapsed:.1f}s) [{classified.error_class.value}]: {classified.summary[:160]}"
                )

            if cycle < cfg.max_cycles and not combined_stopped():
                em.emit(
                    "backoff",
                    key=key,
                    cycle=cycle,
                    wait_s=round(next_wait, 2),
                    error_class=classified.error_class.value,
                )
                be.sleep(next_wait, stop_event)

    threads = [threading.Thread(target=worker, args=(k,), daemon=True, name=f"hunt-{k}") for k in launch_order]
    for th in threads:
        th.start()

    # Coordinator loop: atomic winner selection with priority grace window
    while any(th.is_alive() for th in threads):
        if external_stop.is_set():
            stop_event.set()
            break
        with lock:
            if auth_error[0] is not None:
                stop_event.set()
                break
            if wins:
                cur_best = min(ACCELERATOR_CATALOG[k].rank for k in wins)
                if cur_best == best_possible_rank:
                    stop_event.set()
                    break
                # Check if any higher-priority target is still actively running
                any_better_alive = any(
                    ACCELERATOR_CATALOG[k].rank < cur_best and th.is_alive()
                    for k, th in zip(launch_order, threads)
                )
                if not any_better_alive:
                    stop_event.set()
                    break
                if first_win_time[0] is not None and (be.now() - first_win_time[0]) >= cfg.grace_seconds:
                    em.log(
                        f"Grace window ({cfg.grace_seconds}s) elapsed with wins={list(wins.keys())} — locking best!"
                    )
                    stop_event.set()
                    break
        be.sleep(0.2, stop_event)

    stop_event.set()
    if isinstance(be, LiveColabBackend):
        be.kill_all_active()
    for th in threads:
        th.join(timeout=5.0)

    dur = max(0.0, be.now() - t_start)

    # Handle auth expired fast-fail
    if auth_error[0] is not None and not wins:
        ae = auth_error[0]
        rec = _build_ledger_record(
            start_epoch=t_start,
            duration_s=dur,
            targets=active_targets,
            status="failed",
            winner_key=None,
            tries=stats_tries[0],
            refused=stats_refused[0],
            timeouts=stats_timeouts[0],
            by_hour=by_hour,
            by_target_hour=by_target_hour,
            strategy=cfg.strategy,
            error_counts=error_counts,
            usage=usage,
        )
        if cfg.save_ledger:
            append_ledger(ledger_path, rec)
        return HuntResult(
            status="auth_expired",
            exit_code=EXIT_AUTH,
            tries=stats_tries[0],
            refused=stats_refused[0],
            timeouts=stats_timeouts[0],
            error_counts=error_counts,
            duration_s=dur,
            usage=usage,
            budget=budget,
            reason=f"{ae.summary} | Fix: {ae.remediation}",
            ledger_record=rec,
        )

    # Handle external SIGINT/SIGTERM stop before winning
    if external_stop.is_set() and not wins:
        reconciled, leaked_stop = _reconcile_duplicates(
            be,
            wanted_keys=active_targets,
            winner_session="",
            winner_endpoint=None,
            baseline_endpoints=baseline_endpoints,
            session_names=session_names,
            emitter=em,
        )
        em.emit("hunt_stopped", tries=stats_tries[0], reconciled_orphans=reconciled, leaked_sessions=leaked_stop)
        em.log(f"Hunt interrupted after {stats_tries[0]} tries; cleaned {len(reconciled)} stray session(s).")
        rec = _build_ledger_record(
            start_epoch=t_start,
            duration_s=dur,
            targets=active_targets,
            status="stopped",
            winner_key=None,
            tries=stats_tries[0],
            refused=stats_refused[0],
            timeouts=stats_timeouts[0],
            by_hour=by_hour,
            by_target_hour=by_target_hour,
            strategy=cfg.strategy,
            error_counts=error_counts,
            usage=usage,
        )
        if cfg.save_ledger:
            append_ledger(ledger_path, rec)
        return HuntResult(
            status="stopped",
            exit_code=EXIT_INTERRUPTED,
            reconciled_orphans=reconciled,
            leaked_sessions=leaked_stop,
            tries=stats_tries[0],
            refused=stats_refused[0],
            timeouts=stats_timeouts[0],
            error_counts=error_counts,
            duration_s=dur,
            usage=usage,
            budget=budget,
            ledger_record=rec,
        )

    # Exhausted all cycles with no wins
    if not wins:
        reconciled, leaked_ex = _reconcile_duplicates(
            be,
            wanted_keys=active_targets,
            winner_session="",
            winner_endpoint=None,
            baseline_endpoints=baseline_endpoints,
            session_names=session_names,
            emitter=em,
        )
        em.emit("hunt_exhausted", tries=stats_tries[0], max_cycles=cfg.max_cycles, leaked_sessions=leaked_ex)
        if cfg.single_compat:
            em.raw(f"NO_{active_targets[0].upper()}_AFTER_{cfg.max_cycles}_CYCLES")
        else:
            em.log("APEX HUNT FINISHED: no accelerator allocated within max_cycles.")
        rec = _build_ledger_record(
            start_epoch=t_start,
            duration_s=dur,
            targets=active_targets,
            status="exhausted",
            winner_key=None,
            tries=stats_tries[0],
            refused=stats_refused[0],
            timeouts=stats_timeouts[0],
            by_hour=by_hour,
            by_target_hour=by_target_hour,
            strategy=cfg.strategy,
            error_counts=error_counts,
            usage=usage,
        )
        if cfg.save_ledger:
            append_ledger(ledger_path, rec)
        return HuntResult(
            status="exhausted",
            exit_code=EXIT_EXHAUSTED,
            reconciled_orphans=reconciled,
            leaked_sessions=leaked_ex,
            tries=stats_tries[0],
            refused=stats_refused[0],
            timeouts=stats_timeouts[0],
            error_counts=error_counts,
            duration_s=dur,
            usage=usage,
            budget=budget,
            ledger_record=rec,
        )

    # Atomic winner selection & ZERO-LEAK loser cancellation!
    ordered_wins = sorted(wins.keys(), key=lambda k: ACCELERATOR_CATALOG[k].rank)
    winner_key = ordered_wins[0]
    winner_session = wins[winner_key]
    losers = ordered_wins[1:]
    stopped_losers: List[str] = []
    leaked_sessions: List[str] = []

    em.emit("alloc_won", key=winner_key, session=winner_session, all_wins=ordered_wins)
    for lk in losers:
        ls = wins[lk]
        em.log(f"Stopping duplicate lower-priority session '{ls}' ({lk}) to save CU...")
        ok, out = _stop_with_retry(be, ls, retries=1)
        if ok:
            stopped_losers.append(lk)
            em.emit("loser_stopped", target=ls, key=lk, orphan=False, ok=True, detail=out[:160])
        else:
            leaked_sessions.append(ls)
            em.emit("loser_stop_failed", target=ls, key=lk, orphan=False, ok=False, detail=out[:160])
            em.log(
                f"CRITICAL WARNING: failed to stop duplicate loser '{ls}' ({lk}); "
                f"stop manually to prevent double billing! ({out[:140]})"
            )

    # Server-side reconciliation sweep for any killed-in-flight orphan session
    after_sessions = be.list_sessions()
    winner_ep = next(
        (s.endpoint for s in after_sessions if s.name == winner_session or (s.hw_key == winner_key and s.endpoint not in baseline_endpoints)),
        None,
    )
    reconciled_orphans, leaked_rec = _reconcile_duplicates(
        be,
        wanted_keys=active_targets,
        winner_session=winner_session,
        winner_endpoint=winner_ep,
        baseline_endpoints=baseline_endpoints,
        session_names=session_names,
        emitter=em,
    )
    for lr in leaked_rec:
        if lr not in leaked_sessions:
            leaked_sessions.append(lr)
    em.emit(
        "reconcile",
        winner_session=winner_session,
        winner_endpoint=winner_ep,
        stopped_losers=stopped_losers,
        reconciled_orphans=reconciled_orphans,
        leaked_sessions=leaked_sessions,
    )

    # Post-lock hardware verification
    probe_res: Optional[HardwareProbeResult] = None
    if cfg.verify_hw:
        probe_res = _run_verify(be, winner_key, winner_session, cfg, em)
        if not probe_res.ok:
            if not cfg.keep_on_verify_fail:
                em.log(f"Stopping rejected session '{winner_session}' to prevent wasted CU...")
                be.stop_session(winner_session)
            if cfg.retry_on_verify_fail and cfg.max_cycles > 1:
                # Re-run remaining cycle budget once after rejecting a bad/downgraded VM
                remaining_cycles = max(1, cfg.max_cycles - max(1, stats_tries[0]))
                if remaining_cycles > 0 and not external_stop.is_set():
                    em.emit(
                        "verify_retry",
                        key=winner_key,
                        session=winner_session,
                        remaining_cycles=remaining_cycles,
                    )
                    em.log(f"Retrying hunt with {remaining_cycles} cycle(s) remaining after rejecting {winner_session}...")
                    retry_cfg = dataclasses.replace(
                        cfg,
                        max_cycles=remaining_cycles,
                        retry_on_verify_fail=False,
                    )
                    return run_hunt_session(retry_cfg, backend=be, emitter=em, stop_event=external_stop)
            rec = _build_ledger_record(
                start_epoch=t_start,
                duration_s=be.now() - t_start,
                targets=active_targets,
                status="failed",
                winner_key=None,
                tries=stats_tries[0],
                refused=stats_refused[0],
                timeouts=stats_timeouts[0],
                by_hour=by_hour,
                by_target_hour=by_target_hour,
                strategy=cfg.strategy,
                error_counts=error_counts,
                usage=usage,
            )
            if cfg.save_ledger:
                append_ledger(ledger_path, rec)
            return HuntResult(
                status="failed",
                exit_code=EXIT_FAIL,
                winner_key=winner_key,
                winner_session=winner_session,
                winner_endpoint=winner_ep,
                stopped_losers=stopped_losers,
                reconciled_orphans=reconciled_orphans,
                leaked_sessions=leaked_sessions,
                tries=stats_tries[0],
                refused=stats_refused[0],
                timeouts=stats_timeouts[0],
                error_counts=error_counts,
                duration_s=be.now() - t_start,
                usage=usage,
                budget=budget,
                probe=probe_res,
                reason=probe_res.reason,
                ledger_record=rec,
            )

    # Re-read live usage after locking
    post_usage = be.usage()
    if post_usage.ok:
        em.emit("usage", **post_usage.to_dict())

    return finalize_lock(
        winner_key,
        winner_session,
        winner_ep,
        adopted=False,
        stopped_losers=stopped_losers,
        reconciled_orphans=reconciled_orphans,
        leaked_sessions=leaked_sessions,
        tries=stats_tries[0],
        refused=stats_refused[0],
        timeouts=stats_timeouts[0],
        error_counts=error_counts,
        by_hour=by_hour,
        by_target_hour=by_target_hour,
        probe=probe_res,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Apex Adaptive Colab Accelerator Hunter & Compute-Unit Intelligence Engine"
    )
    ap.add_argument(
        "--targets",
        default="v6e1,g4,a100,v5e1",
        help=f"Comma-separated targets from {','.join(ACCELERATOR_CATALOG)}",
    )
    ap.add_argument(
        "--strategy",
        choices=tuple(STRATEGY_PRESETS.keys()),
        default="balanced",
        help="Hunting strategy preset (default: balanced)",
    )
    ap.add_argument("--session", "-s", default=None, help="Optional session name override (single target)")
    ap.add_argument("--max-cycles", type=int, default=40)
    ap.add_argument("--wait", type=int, default=None, help="Initial wait seconds (defaults to strategy preset)")
    ap.add_argument("--max-wait", type=int, default=None, help="Max backoff wait seconds")
    ap.add_argument("--request-timeout", type=int, default=280)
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
    ap.add_argument("--hook-timeout", type=int, default=300)
    ap.add_argument("--notify-webhook", default=None, help="Optional HTTP(S) webhook POST on lock")
    ap.add_argument("--simulate", action="store_true", help="100% offline fault-injection simulator mode")
    ap.add_argument("--sim-scenario", default="happy", help="Simulator scenario name or path to JSON file")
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
        max_cycles=max(1, args.max_cycles),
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
        on_lock_hook=args.on_lock_hook,
        hook_timeout=max(5, args.hook_timeout),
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

    result = run_hunt_session(cfg, backend=backend, emitter=emitter, stop_event=stop_event)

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
