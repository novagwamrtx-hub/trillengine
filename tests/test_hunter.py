"""Comprehensive offline unit & fault-injection simulation tests for the Colab hunter.

ZERO live Colab calls, ZERO spent compute units, 100% deterministic & mocked.
Covers:
  1. Compute-unit intelligence: usage parsing, runway forecast, cost-efficiency ranking,
     hard budget caps (--max-units, --min-reserve-units), partial target filtering.
  2. Adaptive hunting engine: Bayesian hierarchical Beta-Binomial model with exponential
     recency decay, Thompson Sampling ranking, 7x24 heatmap, decorrelated jittered backoff.
  3. Error-class circuit breakers: auth_expired fast-fail + gcloud remediation command,
     quota_exhausted cooldown & half-open recovery, rate_limited Retry-After, transient
     fast retry, capacity_denied adaptive probe, timeout reconciliation.
  4. Multi-target priority racing: atomic winner-takes-all loser cancellation, server-side
     orphan reconciliation sweep (zero double-billing!), pre-existing session adoption.
  5. Post-lock hardware verification: chip match, downgraded-chip rejection & cleanup,
     HBM floor check, tensor sanity failure rejection, retry-on-verify-fail.
  6. Idle-session reaper & post-lock watchdog auto-stop.
  7. Structured JSONL telemetry schema, events file, CLI --simulate/--recommend/--plan/
     --reap-idle, and hunt_tpu_v6e1 backward compatibility.
"""
from __future__ import annotations

import io
import json
import random
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import hunt_apex as ha  # noqa: E402
import hunt_tpu_v6e1 as h6  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Compute-Unit Intelligence & Cost Guardrails
# ---------------------------------------------------------------------------

def test_parse_usage_and_runway():
    raw = "\x1b[32mCurrent balance: 1,234.50 compute units\x1b[0m\nUsage rate: 12.50 / hr\nActive assignments: 2\n"
    u = ha.parse_usage_text(raw)
    assert u.ok is True
    assert u.balance == pytest.approx(1234.5)
    assert u.rate_per_hr == pytest.approx(12.5)
    assert u.active_assignments == 2
    assert u.runway_hours == pytest.approx(1234.5 / 12.5)

    idle = ha.parse_usage_text("Current balance: 50.0\nUsage rate: 0/hr\n")
    assert idle.ok is True and idle.runway_hours is None

    bad = ha.parse_usage_text("Error: not authenticated")
    assert bad.ok is False and bad.balance is None


def test_parse_sessions_named_and_orphan():
    raw = (
        "[colab] Connecting...\n"
        "[?] ep-orph-1 | Hardware: G4 | Shape: DEFAULT | Variant: GPU\n"
        "[tpu-v6e1] ep-live-1 | Hardware: V6E1 | Shape: HIGH_RAM | Variant: TPU | Status: ACTIVE\n"
        "[gpu-h100] ep-idle-1 | Hardware: H100 | Shape: HIGH_RAM | Variant: GPU | Status: IDLE\n"
    )
    rows = ha.parse_sessions_text(raw)
    assert len(rows) == 3
    assert rows[0].orphan is True and rows[0].hw_key == "g4"
    assert rows[1].name == "tpu-v6e1" and rows[1].hw_key == "v6e1" and rows[1].status == "ACTIVE"
    assert rows[2].name == "gpu-h100" and rows[2].hw_key == "h100" and rows[2].status == "IDLE"


def test_cost_efficiency_ranking():
    rows = ha.rank_cost_efficiency(["v6e1", "h100", "g4", "a100", "l4", "v5e1", "t4"])
    assert len(rows) == 7
    assert rows[0]["key"] == "v6e1"  # 918 / 7.1 ~= 129 TF/CU
    assert all(rows[i]["tflops_per_cu"] >= rows[i + 1]["tflops_per_cu"] for i in range(len(rows) - 1))

    tok_rows = ha.rank_cost_efficiency(
        ["v6e1", "h100", "t4"],
        model_tok_s={"v6e1": 100.0, "h100": 400.0, "t4": 10.0},
        sort_by="tok_s_per_cu",
    )
    assert tok_rows[0]["key"] == "h100"  # 400 / 11.6 > 100 / 7.1


def test_budget_guardrails_block_and_filter():
    usage = ha.UsageSnapshot(ok=True, balance=12.0, rate_per_hr=0.0)

    # Reserve floor blocks everything when balance <= reserve
    dec_res = ha.check_budget(["v6e1", "h100"], usage, ha.BudgetPolicy(min_reserve_units=12.0))
    assert not dec_res.allowed
    assert "reserve" in (dec_res.reason or "").lower()

    # Reserve 10 CU leaves 2.0 CU spendable -> allows v6e1 (needs 1.8 CU for 15m), blocks h100 (needs 2.9 CU)
    dec_part = ha.check_budget(["v6e1", "h100", "g4"], usage, ha.BudgetPolicy(min_reserve_units=10.0))
    assert dec_part.allowed
    assert dec_part.allowed_targets == ["v6e1"]
    assert "h100" in dec_part.blocked_targets and "g4" in dec_part.blocked_targets

    # Explicit max_units <= 0 blocks immediately
    dec_zero = ha.check_budget(["t4"], usage, ha.BudgetPolicy(max_units=0.0))
    assert not dec_zero.allowed


# ---------------------------------------------------------------------------
# 2. Bayesian / Thompson-Sampling Availability Model & Jitter Backoff
# ---------------------------------------------------------------------------

def test_bayesian_model_recency_decay_and_thompson_sampling():
    now = 1_735_140_000.0
    model = ha.BayesianAvailabilityModel(half_life_days=7.0)

    # Stale failures 30 days ago on v6e1 at hour 2 vs fresh successes today
    stale_rec = {
        "epoch": now - 30 * 86400,
        "weekday": 1,
        "by_target_hour": [["v6e1", 1, 2, 10, 0]],
    }
    fresh_rec = {
        "epoch": now - 3600,
        "weekday": 1,
        "by_target_hour": [["v6e1", 1, 2, 8, 8], ["v6e1", 1, 18, 8, 0]],
    }
    ingested = model.ingest_history_records([stale_rec, fresh_rec], now_epoch=now)
    assert ingested == 3

    st_good = model.posterior_stats("v6e1", hour=2, weekday=1)
    st_bad = model.posterior_stats("v6e1", hour=18, weekday=1)
    assert st_good["mean"] > 0.70
    assert st_bad["mean"] < 0.20
    assert 0.0 <= st_good["ci_low"] <= st_good["mean"] <= st_good["ci_high"] <= 1.0

    # Heatmap is 7x24
    hm = model.heatmap("v6e1")
    assert len(hm) == 7 and all(len(r) == 24 for r in hm)
    assert hm[1][2] > hm[1][18]

    # Legacy GUI HuntRecord ingestion works seamlessly
    legacy = {
        "targets": ["g4"],
        "locked_key": "g4",
        "by_hour": [[9, 4, 3]],
    }
    model.ingest_history_records([legacy], now_epoch=now)
    assert model.posterior_stats("g4", hour=9)["eff_n"] > 0

    # Thompson sampling is reproducible with fixed seed
    rng1, rng2 = random.Random(7), random.Random(7)
    r1 = model.rank_targets(["v6e1", "g4", "a100"], when_epoch=now, use_thompson=True, rng=rng1)
    r2 = model.rank_targets(["v6e1", "g4", "a100"], when_epoch=now, use_thompson=True, rng=rng2)
    assert r1 == r2

    best = model.best_windows("v6e1", top_k=3)
    assert best[0]["hour"] == 2


def test_decorrelated_jitter_wait_bounds():
    rng = random.Random(123)
    waits = [
        ha.decorrelated_jitter_wait(prev_wait=20.0, base_wait=15.0, max_wait=60.0, rng=rng)
        for _ in range(100)
    ]
    assert all(15.0 <= w <= 60.0 for w in waits)
    assert len(set(waits)) > 10  # genuinely jittered


# ---------------------------------------------------------------------------
# 3. Error Classification & Circuit Breakers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rc,out,expected_class",
    [
        (1, "HTTP 401 Unauthorized: invalid_grant", ha.ErrorClass.AUTH_EXPIRED),
        (1, "403 Forbidden: credentials expired", ha.ErrorClass.AUTH_EXPIRED),
        (1, "ERROR: quota exceeded for TPU v6e1", ha.ErrorClass.QUOTA_EXHAUSTED),
        (1, "HTTP 429 Too Many Requests\nRetry-After: 42", ha.ErrorClass.RATE_LIMITED),
        (1, "503 Service Unavailable: no capacity", ha.ErrorClass.CAPACITY_DENIED),
        (1, "502 Bad Gateway", ha.ErrorClass.CAPACITY_DENIED),
        (1, "Connection reset by peer", ha.ErrorClass.TRANSIENT),
        (124, "TIMEOUT after 180s", ha.ErrorClass.CLIENT_TIMEOUT),
        (1, "something mysterious happened in 3.503 seconds", ha.ErrorClass.UNKNOWN),
    ],
)
def test_classify_error_all_classes(rc, out, expected_class):
    c = ha.classify_error(rc, out)
    assert c.error_class == expected_class
    if expected_class == ha.ErrorClass.AUTH_EXPIRED:
        assert "gcloud auth login" in (c.remediation or "")
    if expected_class == ha.ErrorClass.RATE_LIMITED:
        assert c.retry_after_s == pytest.approx(42.0)


def test_circuit_breaker_lifecycle():
    cb = ha.CircuitBreaker(quota_cooldown_s=100.0, rate_limit_floor_s=60.0, transient_fast_retries=2)
    rng = random.Random(1)

    # Transient fast retry stays closed
    d1, tr1 = cb.record_failure(ha.classify_error(1, "connection reset"), 0.0, 30.0, 30.0, 90.0, rng)
    assert tr1 is None and cb.state == "closed" and d1 <= 8.0

    # Quota opens circuit immediately
    d_q, tr_q = cb.record_failure(ha.classify_error(1, "quota exceeded"), 10.0, 30.0, 30.0, 90.0, rng)
    assert tr_q == "open" and cb.state == "open" and d_q == pytest.approx(100.0)
    ok_now, _, rem = cb.allow_request(50.0)
    assert not ok_now and rem == pytest.approx(60.0)

    # After cooldown -> half_open probe allowed -> success closes circuit
    ok_after, trans_after, _ = cb.allow_request(111.0)
    assert ok_after and trans_after == "half_open"
    assert cb.record_success() == "closed"
    assert cb.state == "closed"

    # Rate limit honors Retry-After
    d_rl, tr_rl = cb.record_failure(ha.classify_error(1, "429 Retry-After: 17"), 200.0, 20.0, 20.0, 90.0, rng)
    assert tr_rl == "open" and d_rl == pytest.approx(17.0)


# ---------------------------------------------------------------------------
# 4. End-to-End Simulated Hunts: Racing, Cancellation, Adoption, Verification
# ---------------------------------------------------------------------------

def _make_emitter():
    buf = io.StringIO()
    em = ha.HuntEventEmitter(mode="jsonl", stream=buf)
    return em, buf


def test_sim_happy_and_jsonl_events(tmp_path):
    events_file = tmp_path / "events.jsonl"
    em = ha.HuntEventEmitter(mode="jsonl", stream=io.StringIO(), events_file=events_file)
    be = ha.SimulatedColabBackend(scenario="happy", balance=100.0, seed=42)
    cfg = ha.HuntConfig(
        targets=["v6e1"],
        max_cycles=5,
        save_ledger=False,
        on_lock_hook="cmd:echo locked {session} {target}",
        notify_webhook="https://example.invalid/hook",
    )
    res = ha.run_hunt_session(cfg, backend=be, emitter=em)
    assert res.status == "locked"
    assert res.exit_code == ha.EXIT_OK
    assert res.winner_key == "v6e1"
    assert res.probe is not None and res.probe.ok
    assert res.hook_rc == 0
    assert be.hook_calls == ["echo locked tpu-v6e1 v6e1"]
    assert len(be.webhook_calls) == 1

    lines = events_file.read_text(encoding="utf-8").splitlines()
    parsed = [json.loads(ln) for ln in lines]
    types = {e["type"] for e in parsed}
    assert {"hunt_start", "usage", "strategy_plan", "attempt_start", "attempt_result", "verify_ok", "hunt_locked"} <= types
    assert all(e["v"] == 1 for e in parsed)


def test_sim_auth_expired_fast_fails():
    em, _ = _make_emitter()
    be = ha.SimulatedColabBackend(scenario="auth_expired", balance=100.0)
    cfg = ha.HuntConfig(targets=["v6e1"], max_cycles=10, save_ledger=False)
    res = ha.run_hunt_session(cfg, backend=be, emitter=em)
    assert res.status == "auth_expired"
    assert res.exit_code == ha.EXIT_AUTH
    assert res.tries == 1  # fast-failed immediately on cycle 1!
    assert "gcloud auth login" in (res.reason or "")


def test_sim_budget_blocks_before_any_allocation():
    em, _ = _make_emitter()
    be = ha.SimulatedColabBackend(scenario="happy", balance=5.0)
    cfg = ha.HuntConfig(targets=["h100", "g4"], min_reserve_units=10.0, save_ledger=False)
    res = ha.run_hunt_session(cfg, backend=be, emitter=em)
    assert res.status == "budget_blocked"
    assert res.exit_code == ha.EXIT_BUDGET
    assert sum(be.attempt_counts.values()) == 0


def test_sim_race_winner_cancels_losers_and_prevents_double_billing():
    em, _ = _make_emitter()
    be = ha.SimulatedColabBackend(scenario="race_upgrade", balance=200.0, speed=0.05)
    cfg = ha.HuntConfig(
        targets=["v6e1", "g4", "a100"],
        max_cycles=3,
        grace_seconds=5,
        save_ledger=False,
    )
    res = ha.run_hunt_session(cfg, backend=be, emitter=em)
    assert res.status == "locked"
    assert res.winner_key == "v6e1"
    # At most 1 active session remains after loser cleanup & reconciliation!
    remaining = be.list_sessions()
    assert len(remaining) == 1
    assert remaining[0].hw_key == "v6e1"


def test_sim_timeout_reconciles_server_created_orphan():
    em, _ = _make_emitter()
    be = ha.SimulatedColabBackend(scenario="timeout_orphan", balance=200.0)
    cfg = ha.HuntConfig(targets=["v6e1"], max_cycles=3, save_ledger=False)
    res = ha.run_hunt_session(cfg, backend=be, emitter=em)
    assert res.status == "locked"
    assert res.winner_key == "v6e1"
    assert "tpu-v6e1" in be.adopted_sessions
    assert len(be.list_sessions()) == 1


def test_sim_preexisting_orphan_adopted_with_zero_allocs():
    orphan = ha.SessionEntry(
        name="?",
        endpoint="ep-existing-v6",
        hardware="V6E1",
        shape="HIGH_RAM",
        variant="TPU",
        orphan=True,
        hw_key="v6e1",
    )
    be = ha.SimulatedColabBackend(scenario="all_denied", initial_sessions=[orphan], balance=100.0)
    em, _ = _make_emitter()
    cfg = ha.HuntConfig(targets=["v6e1"], adopt_only=True, save_ledger=False)
    res = ha.run_hunt_session(cfg, backend=be, emitter=em)
    assert res.status == "locked"
    assert res.adopted is True
    assert res.tries == 0
    assert sum(be.attempt_counts.values()) == 0


def test_sim_downgraded_chip_rejected_and_stopped():
    em, _ = _make_emitter()
    be = ha.SimulatedColabBackend(scenario="downgraded_chip", balance=200.0)
    cfg = ha.HuntConfig(targets=["h100"], max_cycles=3, save_ledger=False)
    res = ha.run_hunt_session(cfg, backend=be, emitter=em)
    assert res.status == "failed"
    assert res.exit_code == ha.EXIT_FAIL
    assert res.probe is not None and not res.probe.ok
    assert "gpu-h100" in be.stopped_sessions  # stopped to save CU!
    assert len(be.list_sessions()) == 0


def test_sim_rate_limited_and_quota_recover():
    em1, _ = _make_emitter()
    be1 = ha.SimulatedColabBackend(scenario="rate_limited", balance=200.0)
    r1 = ha.run_hunt_session(ha.HuntConfig(targets=["v6e1"], max_cycles=4, save_ledger=False), backend=be1, emitter=em1)
    assert r1.status == "locked" and r1.tries == 2
    assert r1.error_counts.get("rate_limited") == 1

    em2, _ = _make_emitter()
    be2 = ha.SimulatedColabBackend(scenario="quota_exhausted", balance=200.0)
    r2 = ha.run_hunt_session(
        ha.HuntConfig(targets=["v6e1"], max_cycles=4, quota_cooldown_s=1.0, save_ledger=False),
        backend=be2,
        emitter=em2,
    )
    assert r2.status == "locked" and r2.tries == 3
    assert r2.error_counts.get("quota_exhausted") == 2


def test_sim_interrupted_graceful_teardown():
    stop = threading.Event()
    stop.set()
    be = ha.SimulatedColabBackend(scenario="happy", balance=100.0)
    em, _ = _make_emitter()
    res = ha.run_hunt_session(
        ha.HuntConfig(targets=["v6e1"], max_cycles=5, save_ledger=False),
        backend=be,
        emitter=em,
        stop_event=stop,
    )
    assert res.status == "stopped"
    assert res.exit_code == ha.EXIT_INTERRUPTED


# ---------------------------------------------------------------------------
# 5. Idle-Session Reaper & Post-Lock Watchdog
# ---------------------------------------------------------------------------

def test_reap_idle_sessions_dry_run_and_confirm():
    sessions = [
        ha.SessionEntry(name="?", endpoint="ep-orph", hardware="G4", orphan=True, hw_key="g4"),
        ha.SessionEntry(name="busy-tpu", endpoint="ep-busy", hardware="V6E1", status="ACTIVE", hw_key="v6e1"),
        ha.SessionEntry(name="stale-a100", endpoint="ep-stale", hardware="A100", status="IDLE", hw_key="a100"),
    ]
    be = ha.SimulatedColabBackend(initial_sessions=sessions, balance=100.0)
    em, _ = _make_emitter()

    rep_dry = ha.reap_idle_sessions(be, idle_minutes=20, confirm=False, emitter=em)
    assert len(rep_dry["flagged"]) == 2
    assert rep_dry["stopped"] == []
    assert rep_dry["wasted_cu_per_hr"] == pytest.approx(12.4 + 9.59)
    assert len(be.list_sessions()) == 3

    rep_real = ha.reap_idle_sessions(be, idle_minutes=20, confirm=True, emitter=em)
    assert set(rep_real["stopped"]) == {"ep-orph", "stale-a100"}
    assert [s.name for s in be.list_sessions()] == ["busy-tpu"]


def test_post_lock_watchdog_stops_on_max_runtime():
    be = ha.SimulatedColabBackend(
        initial_sessions=[ha.SessionEntry(name="tpu-v6e1", endpoint="ep-1", hardware="V6E1", hw_key="v6e1")]
    )
    em, _ = _make_emitter()
    out = ha.run_post_lock_watchdog(
        be,
        "tpu-v6e1",
        "v6e1",
        max_runtime_minutes=1.0,
        poll_interval_s=30.0,
        emitter=em,
    )
    assert out["stopped"] is True
    assert "max_runtime" in (out["reason"] or "")
    assert len(be.list_sessions()) == 0


# ---------------------------------------------------------------------------
# 6. CLI Entry Points (hunt_apex.py & hunt_tpu_v6e1.py compatibility)
# ---------------------------------------------------------------------------

def test_cli_simulate_recommend_plan_and_compat(capsys):
    rc = ha.main(["--targets", "v6e1,h100,g4", "--simulate", "--sim-scenario", "happy", "--jsonl"])
    assert rc == ha.EXIT_OK
    out = capsys.readouterr().out.strip().splitlines()
    events = [json.loads(ln) for ln in out]
    assert events[-1]["type"] == "hunt_locked"

    rc_rec = ha.main(["--recommend", "--targets", "v6e1,g4,t4", "--simulate", "--jsonl"])
    assert rc_rec == ha.EXIT_OK
    rec_evt = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rec_evt["type"] == "recommend" and len(rec_evt["efficiency"]) == 3

    rc_plan = ha.main(["--plan", "--targets", "h100", "--min-reserve-units", "500", "--simulate", "--sim-balance", "50", "--jsonl"])
    assert rc_plan == ha.EXIT_BUDGET

    rc_reap = ha.main(["--reap-idle", "--simulate", "--jsonl"])
    assert rc_reap == ha.EXIT_OK

    # Backward-compatible hunt_tpu_v6e1.py emits TPU_READY marker in human mode
    rc_v6 = h6.main(["--simulate", "--sim-scenario", "capacity_then_win", "--max-cycles", "5", "--wait", "1"])
    assert rc_v6 == ha.EXIT_OK
    v6_out = capsys.readouterr().out
    assert "JAX_TPU_OK" in v6_out
    assert "TPU_READY:tpu-v6e1" in v6_out


def test_hardware_probe_evaluator_edge_cases():
    # Wrong platform
    r1 = ha.evaluate_hardware_probe("v6e1", {"platform": "gpu", "device_kind": "Tesla T4", "device_count": 1, "memory_gib": 15.0, "tensor_ok": True})
    assert not r1.ok and "Platform mismatch" in (r1.reason or "")

    # Low HBM
    r2 = ha.evaluate_hardware_probe("v6e1", {"platform": "tpu", "device_kind": "TPU v6 lite", "device_count": 1, "memory_gib": 15.75, "tensor_ok": True})
    assert not r2.ok and "Insufficient HBM" in (r2.reason or "")

    # Tensor sanity failed
    r3 = ha.evaluate_hardware_probe("a100", {"platform": "gpu", "device_kind": "NVIDIA A100-SXM4-40GB", "device_count": 1, "memory_gib": 40.0, "tensor_ok": False, "errors": ["ECC"]})
    assert not r3.ok and "Tensor sanity probe failed" in (r3.reason or "")

    # Healthy G4
    r4 = ha.evaluate_hardware_probe("g4", {"platform": "gpu", "device_kind": "NVIDIA RTX PRO 6000 Blackwell", "device_count": 1, "memory_gib": 95.6, "tensor_ok": True})
    assert r4.ok


# ---------------------------------------------------------------------------
# 7. Verifier Audit Regression Tests
# ---------------------------------------------------------------------------

def test_preexisting_session_not_killed_on_verify_fail():
    existing = ha.SessionEntry(
        name="my-existing-tpu",
        endpoint="ep-user-1",
        hardware="V6E1",
        shape="HIGH_RAM",
        variant="TPU",
        status="ACTIVE",
        hw_key="v6e1",
    )
    be = ha.SimulatedColabBackend(scenario="downgraded_chip", initial_sessions=[existing], balance=100.0)
    em, _ = _make_emitter()
    res = ha.run_hunt_session(ha.HuntConfig(targets=["v6e1"], max_cycles=2, save_ledger=False), backend=be, emitter=em)
    assert res.status == "failed"
    assert res.winner_session == "my-existing-tpu"
    # Pre-existing user VM must NEVER be stopped on verify failure!
    assert "my-existing-tpu" not in be.stopped_sessions
    assert len(be.list_sessions()) == 1


def test_split_hook_argv_strips_windows_quotes():
    cmd = r'"C:\Program Files\Python312\python.exe" "C:\my repo\scripts\colab_deploy.py" -s tpu-v6e1 --skip-tests'
    argv_win = ha.split_hook_argv(cmd, is_windows=True)
    assert argv_win[0] == r"C:\Program Files\Python312\python.exe"
    assert argv_win[1] == r"C:\my repo\scripts\colab_deploy.py"
    assert argv_win[2:] == ["-s", "tpu-v6e1", "--skip-tests"]

    argv_posix = ha.split_hook_argv('"/usr/bin/python3" "/opt/my app/deploy.py" -s tpu-v6e1', is_windows=False)
    assert argv_posix == ["/usr/bin/python3", "/opt/my app/deploy.py", "-s", "tpu-v6e1"]


def test_retry_after_clamped_to_ceiling():
    cb = ha.CircuitBreaker()
    rng = random.Random(0)
    delay, trans = cb.record_failure(
        ha.classify_error(1, "HTTP 429 Retry-After: 999999"),
        now=10.0,
        prev_wait=15.0,
        base_wait=15.0,
        max_wait=60.0,
        rng=rng,
    )
    assert trans == "open"
    assert delay == pytest.approx(1800.0)


def test_failed_loser_stop_retries_and_surfaces_leaked_sessions():
    class FlakyStopBackend(ha.SimulatedColabBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.stop_attempts: dict[str, int] = {}

        def stop_session(self, session_name: str):
            self.stop_attempts[session_name] = self.stop_attempts.get(session_name, 0) + 1
            if "gpu-g4" in session_name or "g4" in session_name:
                return False, "simulated API error"
            return super().stop_session(session_name)

    be = FlakyStopBackend(scenario="race_upgrade", balance=200.0, speed=0.05)
    em, buf = _make_emitter()
    res = ha.run_hunt_session(
        ha.HuntConfig(targets=["v6e1", "g4"], max_cycles=3, grace_seconds=5, save_ledger=False),
        backend=be,
        emitter=em,
    )
    assert res.status == "locked"
    assert res.winner_key == "v6e1"
    assert res.leaked_sessions, "failed loser stop must surface in leaked_sessions"
    assert any(cnt >= 2 for k, cnt in be.stop_attempts.items() if "g4" in k), f"expected retry, got {be.stop_attempts}"
    events = [json.loads(ln) for ln in buf.getvalue().splitlines() if ln.strip()]
    assert any(e["type"] == "loser_stop_failed" for e in events)


def test_auto_target_roi_ordering_and_metadata():
    be = ha.SimulatedColabBackend(scenario="happy", balance=200.0, seed=7)
    em, buf = _make_emitter()
    cfg = ha.HuntConfig(
        targets=["t4", "l4", "v6e1", "h100"],
        max_cycles=3,
        save_ledger=False,
        auto_target=True,
        workload="inference",
        model_params_b=30.0,
        context_len=8192,
        objective="max_roi_per_cu",
    )
    res = ha.run_hunt_session(cfg, backend=be, emitter=em)
    assert res.status == "locked"
    assert res.roi_metadata is not None
    assert res.roi_metadata["source"] == "trill.autopilot"
    assert res.roi_metadata["recommended_target"] == res.roi_metadata["target_order"][0]
    events = [json.loads(ln) for ln in buf.getvalue().splitlines() if ln.strip()]
    plan_evt = next(e for e in events if e["type"] == "strategy_plan")
    lock_evt = next(e for e in events if e["type"] == "hunt_locked")
    assert "roi_metadata" in plan_evt
    assert "roi_metadata" in lock_evt
    assert lock_evt["roi_metadata"]["recommended_target"] == res.roi_metadata["recommended_target"]

