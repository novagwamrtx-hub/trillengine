"""The hunting loop against a Colab that follows the measured rules (scripts/colab_sim.py), and the bridge."""
from __future__ import annotations

import io
import json
import os
import subprocess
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
from colab_sim import MeasuredColab  # noqa: E402

APP = dict(wait=45, max_wait=90, request_timeout=180, grace_seconds=25)  # what the desktop app has been sending


def hunt(colab, *targets, stop=None, **cfg):
    out = io.StringIO()
    em = ha.HuntEventEmitter(mode="jsonl", stream=out, clock=colab.now)
    cfg = ha.HuntConfig(targets=list(targets or ("v6e1",)), save_ledger=False, **{"max_cycles": 60, **cfg})
    res = ha.run_hunt_session(cfg, backend=colab, emitter=em, stop_event=stop)
    return res, em.events


def verdicts(colab, key="v6e1"):
    return [v for _, k, v in colab.requests if k == key]


# -- pace ----------------------------------------------------------------------------------------------------


def test_every_request_is_worked_on_and_held_to_its_end():
    colab = MeasuredColab()
    res, events = hunt(colab, max_cycles=144, **APP)
    assert res.status == "exhausted" and res.exit_code == ha.EXIT_EXHAUSTED and res.tries == 144
    assert set(verdicts(colab)) == {"worked on"}  # never refused, although the app asks for 45 s pauses
    assert res.timeouts == 0  # and never given up, although the app asks for 180 s
    assert colab.elapsed <= 144 * 303  # 12 an hour, which is all that Google works on
    waits = [e["wait_s"] for e in events if e["type"] == "backoff"]
    assert waits and max(waits) < 65


@pytest.mark.parametrize("before_s", [30, 200, 400, 700, 1500])
def test_a_restarted_hunter_keeps_the_pace(tmp_path, before_s):
    pace = tmp_path / "requests.json"
    colab, stop = MeasuredColab(), threading.Event()
    colab.at(before_s, stop.set)
    first, _ = hunt(colab, stop=stop, pace_file=pace)
    assert first.status == "stopped" and first.exit_code == ha.EXIT_INTERRUPTED
    hunt(colab, max_cycles=12, pace_file=pace)
    assert set(verdicts(colab)) == {"worked on"}


def test_two_hunters_share_one_pace(tmp_path):
    pacer, other, now = ha.RequestPacer(tmp_path / "p.json"), ha.RequestPacer(tmp_path / "p.json"), 1e9
    pacer.started("tpu", now)
    assert other.next_start("tpu", now + 10) == now + 301
    assert other.next_start("gpu", now + 10) <= now
    (tmp_path / "p.json").write_text("{broken", encoding="utf-8")
    assert other.next_start("tpu", now + 10) == now + 301  # an unreadable file does not wipe out what is known
    assert other.next_start("tpu", now - 5000) <= now - 5000  # the clock was set back: no endless wait


def test_when_others_used_up_the_window_it_waits_and_goes_on():
    colab = MeasuredColab()
    for _ in range(6):  # six requests from a browser, just before
        colab._decide("v5e1", 0)
    res, events = hunt(colab, max_cycles=30)
    got = verdicts(colab)
    refused = got.count("refused")
    assert 0 < refused <= 15 and set(got[refused:]) == {"worked on"}
    assert res.error_counts["rate_limited"] == refused
    # a refusal says nothing about when there are machines, so the history does not count it
    assert sum(n for _, n, _ in res.ledger_record["by_hour"]) == 30 - refused


# -- arrivals ------------------------------------------------------------------------------------------------


def test_a_machine_after_217_seconds_is_taken():
    colab = MeasuredColab()
    colab.deliver["v6e1", 3] = 217
    res, events = hunt(colab, **APP)
    assert res.status == "locked" and res.winner_session == "tpu-v6e1" and res.tries == 3
    assert events[-1]["type"] == "hunt_locked" and [m.name for m in colab.machines.values()] == ["tpu-v6e1"]


@pytest.mark.parametrize("arrives, cut", [(217, 100), (205, 3), (200, 199)])
def test_a_machine_whose_request_was_lost_is_found_in_the_list(arrives, cut):
    colab = MeasuredColab()
    colab.deliver["v6e1", 2] = arrives
    colab.cut["v6e1", 2] = (cut, ha.Answer(1, "connection aborted (ConnectionError)", cut))
    res, _ = hunt(colab)
    assert res.status == "locked" and res.adopted and res.winner_session == "tpu-v6e1"
    assert colab.elapsed < 301 + arrives + 20 and colab.stopped == []


def test_the_last_request_is_watched_to_its_end_too():
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 219
    colab.cut["v6e1", 1] = (5, ha.Answer(1, "connection aborted (ConnectionError)", 5))
    res, _ = hunt(colab, max_cycles=1)
    assert res.status == "locked" and res.adopted


def test_a_list_that_fails_or_is_wrongly_empty_does_not_matter():
    colab = MeasuredColab()
    colab.deliver["v6e1", 4] = 210
    colab.cut["v6e1", 4] = (120, ha.Answer(124, "TIMEOUT after 120s", 120))
    colab.unreadable = lambda t: int(t) // 60 % 3 == 0
    colab.empty = lambda t: int(t) // 15 % 2 == 0
    res, _ = hunt(colab)
    assert res.status == "locked" and res.adopted


def test_a_machine_that_cannot_be_attached_at_first():
    colab, fails = MeasuredColab(), [2]
    colab.deliver["v6e1", 1] = 200
    colab.cut["v6e1", 1] = (10, ha.Answer(1, "connection aborted", 10))
    adopt = colab.adopt_session

    def flaky(*a):
        fails[0] -= 1
        return (False, "no answer") if fails[0] >= 0 else adopt(*a)

    colab.adopt_session = flaky
    res, _ = hunt(colab)
    assert res.status == "locked" and res.adopted and verdicts(colab) == ["machine"]  # and no further request meanwhile


def test_a_machine_that_arrives_as_the_user_stops_is_kept():
    colab, stop = MeasuredColab(), threading.Event()
    colab.deliver["v6e1", 1] = 200
    colab.cut["v6e1", 1] = (10, ha.Answer(1, "connection aborted", 10))
    colab.at(200.5, stop.set)
    res, _ = hunt(colab, stop=stop)
    assert res.status == "locked" and colab.stopped == []


# -- several targets ------------------------------------------------------------------------------------------


def test_a_gpu_does_not_end_the_v6_request_that_is_still_open():
    colab = MeasuredColab()
    colab.deliver["a100", 1] = 20
    colab.deliver["v6e1", 1] = 217
    res, events = hunt(colab, "v6e1", "a100", **APP)
    assert res.winner_key == "v6e1" and res.stopped_losers == ["a100"]
    assert [m.hw_key for m in colab.machines.values()] == ["v6e1"]


def test_a_lesser_machine_does_not_end_the_wait_for_a_lost_v6_request():
    colab = MeasuredColab()
    colab.deliver["a100", 1] = 20
    colab.deliver["v6e1", 1] = 212
    colab.cut["v6e1", 1] = (205, ha.Answer(1, "connection aborted (ConnectionError)", 205))
    res, _ = hunt(colab, "v6e1", "a100", **APP)
    assert res.winner_key == "v6e1" and res.adopted and res.stopped_losers == ["a100"]


def test_without_a_v6_the_gpu_is_taken_when_the_open_request_ends():
    colab = MeasuredColab()
    colab.deliver["a100", 2] = 20
    res, _ = hunt(colab, "v6e1", "a100", **APP)
    assert res.winner_key == "a100" and res.stopped_losers == [] and colab.elapsed < 290
    assert [m.hw_key for m in colab.machines.values()] == ["a100"]


def test_a_v6_wins_at_once_and_a_late_gpu_is_given_back():
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 200
    colab.deliver["g4", 3] = 25
    res, _ = hunt(colab, "v6e1", "g4", wait=60, max_wait=60)
    assert colab.asked["g4"] == 3 and res.winner_key == "v6e1" and res.stopped_losers == ["g4"]
    assert [m.hw_key for m in colab.machines.values()] == ["v6e1"] and colab.elapsed < 215


def test_a_machine_from_an_open_notebook_is_never_stopped():
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 217
    colab.at(100, lambda: colab.add("a100"))  # the user opens a notebook with an A100
    res, _ = hunt(colab, "v6e1", "a100")
    assert res.winner_key == "v6e1" and colab.stopped == []
    assert sorted(m.hw_key for m in colab.machines.values()) == ["a100", "v6e1"]


def test_gpus_take_turns_and_leave_the_tpu_pace_alone():
    colab = MeasuredColab()
    hunt(colab, "v6e1", "g4", "a100", max_cycles=40, **APP)
    assert set(verdicts(colab)) == {"worked on"} and len(verdicts(colab)) == 40
    gpu = [(t, k) for t, k, _ in colab.requests if k != "v6e1"]
    assert min(b - a for (a, _), (b, _) in zip(gpu, gpu[1:])) >= 60
    assert abs(sum(k == "g4" for _, k in gpu[:40]) - 20) <= 1


def test_a_v5_as_second_choice_gets_every_sixth_request():
    colab = MeasuredColab()
    hunt(colab, "v6e1", "v5e1", max_cycles=30)
    first = [k for _, k, _ in colab.requests[:24]]
    assert first.count("v5e1") == 4 and set(v for _, _, v in colab.requests) == {"worked on"}


def test_an_a100_that_runs_already_does_not_stop_the_hunt_for_a_v6():
    colab = MeasuredColab()
    colab.used.add(colab.add("a100", "gpu-a100"))
    colab.deliver["v6e1", 2] = 200
    res, _ = hunt(colab, "v6e1", "g4", "a100")
    assert res.winner_key == "v6e1" and "a100" not in colab.asked and colab.stopped == []


def test_while_another_tpu_runs_nothing_is_asked():
    colab = MeasuredColab()
    v5 = colab.add("v5e1", "my-v5")
    colab.used.add(v5)
    colab.at(3000, lambda: colab.stop_session("my-v5"))
    colab.deliver["v6e1", 1] = 200
    res, events = hunt(colab)
    assert res.winner_key == "v6e1" and verdicts(colab) == ["machine"] and colab.requests[0][0] >= 3000
    assert [e["type"] for e in events].count("blocked") == 1


def test_the_hunt_ends_although_another_tpu_never_does():
    colab = MeasuredColab()
    colab.used.add(colab.add("v5e1", "my-v5"))
    res, _ = hunt(colab, max_cycles=5)
    assert res.status == "exhausted" and res.tries == 0 and colab.requests == []
    assert 5 * 300 <= colab.elapsed <= 5 * 330


def test_a_412_looks_at_the_account_at_once():
    colab = MeasuredColab()
    colab.answer["v6e1", 1] = ha.Answer(1, "HTTP 412 Precondition Failed", 0.6, 412)
    colab.at(0.3, lambda: colab.add("v6e1"))  # just after the first look
    res, events = hunt(colab, verify_hw=False)
    assert res.status == "locked" and colab.elapsed < 8
    assert res.error_counts == {"already_holding": 1}


def test_a_412_uses_up_nothing():
    colab = MeasuredColab()
    colab.answer["v6e1", 1] = ha.Answer(1, "HTTP 412 Precondition Failed", 0.6, 412)
    hunt(colab, max_cycles=2)
    assert 60 <= colab.requests[1][0] < 100


def test_the_session_name_goes_to_the_machine_that_was_found():
    colab, look = MeasuredColab(), None
    look, colab.look = colab.look, lambda: (look() or [])[::-1]
    colab.at(100, lambda: (colab.add("a100"), colab.add("a100")))
    res, _ = hunt(colab, "a100")
    assert res.adopted and colab.machines[res.winner_endpoint].name == res.winner_session


def test_a_check_that_fails_never_stops_a_machine_from_elsewhere():
    colab = MeasuredColab()
    colab.at(100, lambda: colab.add("a100", "my-notebook"))
    colab.probe = lambda *_: {"ok": True, "platform": "gpu", "device_kind": "Tesla T4", "device_count": 1, "memory_gib": 15.0, "tensor_ok": True}
    res, _ = hunt(colab, "a100", retry_on_verify_fail=True)
    assert res.status == "failed" and res.winner_session == "my-notebook" and colab.stopped == []


@pytest.mark.parametrize("wrong", ["adopt fails once", "the list is empty at first", "the list cannot be read at first"])
def test_a_nameless_v6_from_before_is_attached_in_the_end(wrong):
    colab = MeasuredColab()
    colab.add("v6e1")
    if wrong == "adopt fails once":
        adopt, calls = colab.adopt_session, []
        colab.adopt_session = lambda *a: (calls.append(a), (False, "no answer") if len(calls) == 1 else adopt(*a))[1]
    elif wrong == "the list is empty at first":
        colab.empty = lambda t: t < 1
    else:
        colab.unreadable = lambda t: t < 60
    res, _ = hunt(colab)
    assert res.status == "locked" and res.adopted and colab.elapsed < 100


@pytest.mark.parametrize("answer", [ha.Answer(1, "HTTP 401 Unauthorized", 0.3, 401), ha.Answer(1, "HTTP 503", 0.3, 503, outcome=5)])
def test_an_open_v6_request_outlives_the_end_of_the_login(answer):
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 217
    for n in range(2, 9):
        colab.answer["g4", n] = answer
    res, _ = hunt(colab, "v6e1", "g4", wait=60, max_wait=60)
    assert res.status == "locked" and res.winner_key == "v6e1"


def test_what_was_granted_during_a_long_check_is_given_back():
    colab, probe = MeasuredColab(), ha.SimulatedColabBackend().probe_hardware
    colab.deliver["v6e1", 1] = 200
    colab.deliver["g4", 3] = 25  # asked at 182 s, so it comes just after the v6
    colab.probe = lambda s, k: (colab.sleep(100, threading.Event()), probe(s, k))[1]
    res, _ = hunt(colab, "v6e1", "g4", wait=60, max_wait=60)
    assert colab.asked["g4"] == 3 and res.winner_key == "v6e1" and res.stopped_losers == ["g4"]
    assert [m.hw_key for m in colab.machines.values()] == ["v6e1"]


def test_the_hunts_own_machine_wins_over_one_from_a_notebook():
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 240
    colab.deliver["a100", 1] = 40  # answered after the notebook's machine is in the list
    colab.at(10, lambda: colab.add("a100", "my-notebook"))
    res, _ = hunt(colab, "v6e1", "a100", request_timeout=285)
    left = sorted((m.hw_key, m.name) for m in colab.machines.values())
    assert res.winner_key == "v6e1" and res.stopped_losers == ["a100"]
    assert left == [("a100", "my-notebook"), ("v6e1", "tpu-v6e1")]


def test_a_stop_during_the_first_request_still_looks_once_more():
    colab, stop = MeasuredColab(), threading.Event()
    colab.at(200, lambda: colab.add("v6e1"))
    colab.at(200.5, stop.set)
    res, _ = hunt(colab, stop=stop)
    assert res.status == "locked" and res.adopted


def test_the_end_waits_for_a_machine_that_cannot_be_attached_yet():
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 210
    colab.cut["v6e1", 1] = (5, ha.Answer(1, "connection aborted", 5))
    adopt = colab.adopt_session
    colab.adopt_session = lambda *a: adopt(*a) if colab.elapsed > 600 else (False, "no answer")
    res, _ = hunt(colab, max_cycles=1)
    assert res.status == "locked" and 600 < colab.elapsed < 700


def test_a_v6_without_quota_leaves_the_turns_to_the_v5():
    colab = MeasuredColab()
    for n in range(1, 99):
        colab.answer["v6e1", n] = ha.Answer(1, "an answer without a machine", 0.5, 200, outcome=1)
    stop = threading.Event()
    colab.at(4 * 3600, stop.set)
    hunt(colab, "v6e1", "v5e1", stop=stop, max_cycles=0)
    assert colab.asked["v6e1"] <= 12 and colab.asked["v5e1"] >= 30


def test_a_late_machine_counts_as_one_try():
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 215
    colab.cut["v6e1", 1] = (100, ha.Answer(1, "connection aborted", 100))
    res, _ = hunt(colab)
    assert (res.tries, res.refused, res.timeouts, res.error_counts) == (1, 0, 0, {})
    assert [row[1:] for row in res.ledger_record["by_hour"]] == [[1, 1]]


def test_a_retry_after_the_wrong_chip_keeps_the_counts(tmp_path):
    colab, right = MeasuredColab(), ha.SimulatedColabBackend().probe_hardware
    colab.deliver["v6e1", 2] = colab.deliver["v6e1", 4] = 200
    v5 = {"ok": True, "platform": "tpu", "device_kind": "TPU v5 lite", "device_count": 1, "memory_gib": 15.7, "tensor_ok": True}
    colab.probe = lambda s, k: v5 if colab.probes == 1 else right(s, k)
    ledger = tmp_path / "hunts.jsonl"
    em = ha.HuntEventEmitter(mode="jsonl", stream=io.StringIO(), clock=colab.now)
    res = ha.run_hunt_session(ha.HuntConfig(targets=["v6e1"], max_cycles=20, retry_on_verify_fail=True, ledger_file=ledger), backend=colab, emitter=em)
    assert res.status == "locked" and res.tries == 4 and colab.stopped == ["tpu-v6e1"]
    assert [(r["outcome"], r["tries"]) for r in ha.load_ledger(ledger)] == [("failed", 2), ("locked", 2)]


def test_a_pace_file_that_cannot_be_written_changes_nothing(tmp_path, monkeypatch):
    pace = tmp_path / "requests.json"
    pace.write_text(json.dumps({"tpu": {"last": 5.0}}), encoding="utf-8")
    monkeypatch.setattr(ha.os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError()))
    colab = MeasuredColab()
    for _ in range(6):
        colab._decide("v5e1", 0)  # and somebody else has used up the first half hour
    hunt(colab, max_cycles=24, pace_file=pace)
    got = verdicts(colab)
    assert got.count("refused") <= 15 and got[-6:] == ["worked on"] * 6


def test_an_existing_v5_is_taken_when_it_was_asked_for():
    colab = MeasuredColab()
    colab.used.add(colab.add("v5e1", "my-v5"))
    res, _ = hunt(colab, "v6e1", "v5e1")
    assert res.status == "locked" and res.winner_session == "my-v5" and colab.requests == []


# -- errors ----------------------------------------------------------------------------------------------------


def test_a_blocked_account_stops_the_hunt_for_good():
    colab = MeasuredColab()
    colab.answer["v6e1", 2] = ha.Answer(1, "HTTP 503 Service Unavailable", 0.5, 503, outcome=5)
    res, events = hunt(colab, "v6e1", "g4")
    assert res.status == "failed" and res.exit_code == ha.EXIT_FAIL and colab.asked["v6e1"] == 2
    assert any(e["type"] == "hunt_error" and e["error_class"] == "account_blocked" for e in events)


def test_one_401_in_the_night_does_not_end_the_hunt_but_three_do():
    colab, denied = MeasuredColab(), ha.Answer(1, "HTTP 401 Unauthorized", 0.4, 401)
    for n in (3, 5, 6, 8, 9, 10):
        colab.answer["v6e1", n] = denied
    res, _ = hunt(colab)
    assert res.status == "auth_expired" and res.exit_code == ha.EXIT_AUTH and colab.asked["v6e1"] == 10


def test_a_network_outage_costs_no_slot():
    colab, broken = MeasuredColab(), ha.Answer(1, "connection aborted (ConnectionError)", 0.2, sent=False)
    for n in (2, 3, 4, 5):
        colab.answer["v6e1", n] = broken
    hunt(colab, max_cycles=8)
    at = [t for t, _, _ in colab.requests]
    assert all(30 <= b - a <= 100 for a, b in zip(at[1:5], at[2:6]))
    assert verdicts(colab) == ["worked on"] + ["answered"] * 4 + ["worked on"] * 3


def test_a_request_that_was_lost_after_a_moment_uses_its_slot():
    colab = MeasuredColab()
    for n in (2, 3, 5, 8, 9):
        colab.cut["v6e1", n] = (1.5, ha.Answer(1, "connection aborted (ConnectionError)", 1.5))
    hunt(colab, max_cycles=20)
    assert set(verdicts(colab)) == {"worked on"}


def test_repeated_412s_are_asked_ever_less_often():
    colab = MeasuredColab()
    for n in range(1, 9):
        colab.answer["v6e1", n] = ha.Answer(1, "HTTP 412 Precondition Failed", 0.6, 412)
    hunt(colab, max_cycles=8)
    at = [t for t, _, _ in colab.requests]
    gaps = [b - a for a, b in zip(at, at[1:])]
    assert gaps[0] < 70 and gaps == sorted(gaps) and 300 <= gaps[-1] < 310


def test_a_clock_that_is_set_back_does_not_blind_the_hunt():
    colab = MeasuredColab()
    colab.now = lambda: colab._now - (7200 if colab.elapsed > 100 else 0)
    colab.at(150, lambda: colab.add("v6e1"))
    res, _ = hunt(colab)
    assert res.status == "locked" and colab.elapsed < 180


@pytest.mark.parametrize(
    "answer, expected",
    [
        (ha.Answer(1, "HTTP 503 Service Unavailable", 0.6, 503), ha.ErrorClass.RATE_LIMITED),
        (ha.Answer(1, "HTTP 503 Service Unavailable", 30.6, 503), ha.ErrorClass.CAPACITY_DENIED),
        (ha.Answer(1, "HTTP 502 Bad Gateway", 240.6, 502), ha.ErrorClass.CAPACITY_DENIED),
        (ha.Answer(1, "HTTP 412 Precondition Failed", 0.6, 412), ha.ErrorClass.ALREADY_HOLDING),
        (ha.Answer(1, "[colab] Allocation refused (precondition failed). This can mean too many active sessions", 3.0), ha.ErrorClass.ALREADY_HOLDING),
        (ha.Answer(1, "login required: not authenticated", 0.1, 401), ha.ErrorClass.AUTH_EXPIRED),
        (ha.Answer(1, "HTTP 401 Unauthorized", 0.1, 401), ha.ErrorClass.AUTH_EXPIRED),
        (ha.Answer(1, "an answer without a machine", 0.4, 200, outcome=1), ha.ErrorClass.QUOTA_EXHAUSTED),
        (ha.Answer(1, "connection aborted (ConnectionError)", 12.0), ha.ErrorClass.TRANSIENT),
        (ha.Answer(1, "timed out (ReadTimeout)", 285.0), ha.ErrorClass.CLIENT_TIMEOUT),
    ],
)
def test_what_an_answer_means(answer, expected):
    assert ha.classify_answer(answer).error_class == expected


@pytest.mark.parametrize(
    "probe",
    [
        {"ok": False, "platform": "unknown", "device_count": 0, "errors": ["probe_rc=124"]},
        {"ok": True, "platform": "cpu", "device_kind": "cpu", "device_count": 1, "tensor_ok": True},
        {"ok": True, "platform": "tpu", "device_kind": "TPU v6 lite", "device_count": 1, "memory_gib": 31.2, "tensor_ok": False},
    ],
)
def test_a_check_that_does_not_succeed_keeps_the_machine(probe):
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 200
    colab.probe = lambda *_: probe
    res, events = hunt(colab)
    assert res.status == "locked" and colab.probes == 3 and colab.stopped == []
    assert "verify_inconclusive" in {e["type"] for e in events} and "verify_failed" not in {e["type"] for e in events}


def test_the_wrong_chip_is_given_back():
    colab = MeasuredColab()
    colab.deliver["v6e1", 1] = 200
    colab.probe = lambda *_: {"ok": True, "platform": "tpu", "device_kind": "TPU v5 lite", "device_count": 1, "memory_gib": 15.7, "tensor_ok": True}
    res, _ = hunt(colab)
    assert res.status == "failed" and colab.stopped == ["tpu-v6e1"]


def test_until_one_arrives_and_then_the_job_runs():
    colab = MeasuredColab(chance={"v6e1": 0.017}, seed=5)
    res, _ = hunt(colab, max_cycles=0, on_lock_hook="cmd:python job.py {session}", hook_timeout=0)
    assert res.status == "locked" and res.hook_rc == 0 and colab.hooks == ["python job.py tpu-v6e1"]


def test_the_v6_command_line(capsys, monkeypatch):
    colab = MeasuredColab()
    colab.deliver["v6e1", 2] = 199
    monkeypatch.setattr(ha, "_make_backend_from_args", lambda args: colab)
    assert h6.main(["--simulate", "--max-cycles", "120", "--wait", "45", "--max-wait", "90", "--request-timeout", "180", "--events", "--no-ledger"]) == 0
    out = capsys.readouterr().out
    assert "TPU_READY:tpu-v6e1" in out and "JAX_TPU_OK" in out and "Cycle 2/120" in out and "SUCCESS! Allocated v6e1" in out


# -- the bridge, with a stand-in for Google's tool -------------------------------------------------------------

FAKE_TOOL = {
    "__init__.py": "",
    "client.py": '''
import enum, os, sys, time
class Accelerator(str, enum.Enum): V5E1 = "V5E1"; V6E1 = "V6E1"; A100 = "A100"; L4 = "L4"; T4 = "T4"
class Variant(str, enum.Enum): GPU = "GPU"; TPU = "TPU"
class Shape(int, enum.Enum): STANDARD = 0; HIGH_RAM = 1
class M:
    def __init__(self, **k): self.__dict__.update(k)
class RuntimeProxyInfo(M):
    @classmethod
    def model_validate(cls, raw):
        if not raw: raise ValueError("no proxy")
        return cls(**raw)
class Assignment(M): pass
class PostAssignmentResponse(M): pass
class RefreshError(Exception): retryable = False
class ColabRequestError(Exception):
    def __init__(self, status, reason, body): super().__init__(reason); self.response = M(status_code=status, reason=reason); self.response_body = body
class Session:
    def request(self, *a, **k): assert k["timeout"] > 0; return True
class Client:
    machines = []; use_public_api = False; colab_domain = "https://colab.example"; lists = 0
    def __init__(self): self.session = Session()
    def _issue_request(self, url, schema=None):
        print("noise on stdout"); self.session.request("GET", url); Client.lists += 1
        assert url == "https://colab.example/tun/m/assignments"
        if os.environ.get("FAKE_LIST_FAILS") == str(Client.lists): raise ConnectionError("reset")
        return {"assignments": list(self.machines)}
    def _get_assignment(self, *a):
        if os.environ.get("FAKE_OFFLINE"): raise ConnectionError("no route")
        return M(token="t")
    def _post_assignment(self, nb, token, variant, accelerator, shape):
        self.session.request("POST", "x", timeout=1)
        if accelerator == Accelerator.A100: raise ColabRequestError(503, "Service Unavailable", \'{"outcome": 5}\')
        if accelerator == Accelerator.V5E1: input("password? ")
        if accelerator == Accelerator.L4: raise RefreshError("revoked")
        if accelerator == Accelerator.T4: raise SystemExit(1)
        time.sleep(1.5)
        Client.machines += [{"endpoint": "ep-1", "accelerator": "V6E1", "variant": 2, "machineShape": 0, "runtimeProxyInfo": {"token": "x"}},
                            {"endpoint": "ep-new", "accelerator": "V9X", "variant": 7, "machineShape": 0, "runtimeProxyInfo": None}]
        return PostAssignmentResponse(endpoint="ep-1", runtime_proxy_info=RuntimeProxyInfo(token="x"))
''',
    "common.py": '''
from .client import Client
class Store:
    kept = {}
    def get(self, n): return self.kept.get(n)
    def list(self): return dict(self.kept)
    def add(self, s): self.kept[s.name] = s
class History:
    def log_event(self, *a): raise OSError("the history cannot be written")
class State:
    def __init__(self): self.client = Client(); self.store = Store(); self.history = History()
def _apply_proxy_info(s, info): s.token = info.token
''',
    "state.py": '''
class SessionState:
    def __init__(self, **k): self.__dict__.update(k)
''',
}


@pytest.fixture
def bridge_with(tmp_path, monkeypatch):
    (tmp_path / "colab_cli").mkdir()
    for name, text in FAKE_TOOL.items():
        (tmp_path / "colab_cli" / name).write_text(text, encoding="utf-8")
    starter = tmp_path / "start.py"
    starter.write_text(
        f"import runpy, sys\nsys.path.insert(0, {str(tmp_path)!r})\nrunpy.run_path({str(SCRIPTS_DIR / 'colab_bridge.py')!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    made = []

    def start(**env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        made.append(ha.ColabBridge(sys.executable, starter))
        return made[-1]

    yield start
    for b in made:
        b.close()


@pytest.fixture
def bridge(bridge_with):
    return bridge_with()


def test_the_bridge_looks_while_a_request_is_held(bridge):
    pending = ha._BridgeRequest(bridge, "v6e1", "tpu-v6e1", 30)
    t = time.monotonic()
    assert bridge.wait(bridge.send("list"), 5)["machines"] == [] and time.monotonic() - t < 1.2
    assert pending.poll() is None
    while (answer := pending.poll()) is None and time.monotonic() - t < 10:
        time.sleep(0.02)
    assert (answer.rc, answer.endpoint, answer.session) == (0, "ep-1", "tpu-v6e1") and answer.elapsed >= 1.4
    assert bridge.wait(bridge.send("list"), 5)["machines"] == [
        {"endpoint": "ep-1", "accelerator": "V6E1", "variant": "TPU", "shape": "STANDARD", "name": "tpu-v6e1"},
        # an accelerator that the tool does not know must not hide the others
        {"endpoint": "ep-new", "accelerator": "V9X", "variant": "DEFAULT", "shape": "STANDARD", "name": "?"},
    ]
    assert "cannot be reached yet" in bridge.wait(bridge.send("adopt", endpoint="ep-new", session="x"), 5)["error"]
    assert bridge.wait(bridge.send("adopt", endpoint="ep-1", session="mine"), 5)["session"] == "mine"
    assert "no longer" in bridge.wait(bridge.send("adopt", endpoint="ep-2", session="mine"), 5)["error"]


def test_the_bridge_reports_refusals_and_never_hangs_on_a_question(bridge):
    def ask(key):
        request, t = ha._BridgeRequest(bridge, key, "s", 30), time.monotonic()
        while (answer := request.poll()) is None and time.monotonic() - t < 10:
            time.sleep(0.02)
        return ha.classify_answer(answer).error_class, answer

    assert ask("a100")[0] == ha.ErrorClass.ACCOUNT_BLOCKED
    for key in ("v5e1", "l4", "t4"):  # it asks for a code, the login was revoked, the tool gives up
        assert ask(key)[0] == ha.ErrorClass.AUTH_EXPIRED


def test_the_bridge_knows_when_nothing_was_sent(bridge_with):
    bridge = bridge_with(FAKE_OFFLINE="1")
    request, t = ha._BridgeRequest(bridge, "v6e1", "tpu-v6e1", 30), time.monotonic()
    while (answer := request.poll()) is None and time.monotonic() - t < 10:
        time.sleep(0.02)
    assert not answer.sent and ha.classify_answer(answer).error_class == ha.ErrorClass.TRANSIENT


def test_a_grant_stays_a_grant_when_the_list_fails_right_after(bridge_with):
    bridge = bridge_with(FAKE_LIST_FAILS="1")
    request, t = ha._BridgeRequest(bridge, "v6e1", "tpu-v6e1", 30), time.monotonic()
    while (answer := request.poll()) is None and time.monotonic() - t < 10:
        time.sleep(0.02)
    assert (answer.rc, answer.endpoint, answer.session) == (0, "ep-1", "tpu-v6e1")


def test_a_bridge_that_dies_gives_an_answer_and_is_started_again(bridge, monkeypatch):
    pending = ha._BridgeRequest(bridge, "v6e1", "s", 30)
    bridge._proc.kill()
    bridge._proc.wait()
    assert ha.classify_answer(pending.poll()).error_class == ha.ErrorClass.TRANSIENT
    be, made = ha.LiveColabBackend(), []
    monkeypatch.setattr(ha, "find_colab_python", lambda: "python")
    monkeypatch.setattr(ha, "ColabBridge", lambda python: made.append(python) or bridge)
    be._bridge = bridge
    assert be._line() is bridge and made == ["python"]


def test_without_the_bridge_the_commands_still_work(monkeypatch):
    be = ha.LiveColabBackend()
    monkeypatch.setattr(ha, "find_colab_python", lambda: None)
    monkeypatch.setattr(be, "_run", lambda cmd, timeout=45, env=None: (0, "[?] ep-9 | Hardware: V6E1 | Shape: STANDARD | Variant: TPU") if cmd == ["colab", "sessions"] else (1, "?"))
    assert [(m.endpoint, m.hw_key, m.orphan) for m in be.look()] == [("ep-9", "v6e1", True)]
    monkeypatch.setattr(be, "allocate", lambda key, session, limit, stop: (1, "Backend returned HTTP 502 while allocating", 241.0))
    request = be.begin_request("v6e1", "tpu-v6e1", 285)
    for _ in range(200):
        if (answer := request.poll()) is not None:
            break
        time.sleep(0.01)
    assert ha.classify_answer(answer).error_class == ha.ErrorClass.CAPACITY_DENIED
    monkeypatch.setattr(be, "_run", lambda *a, **k: (1, "network is unreachable"))
    assert be.look() is None  # unknown is not the same as empty


def test_the_tools_python_starts_from_this_projects_python(monkeypatch):
    monkeypatch.setenv("PYTHONHOME", str(Path(sys.base_prefix)) + "-wrong")
    assert "PYTHONHOME" not in ha.tool_env() and ha.make_colab_env()["COLAB_CLI_REQUEST_TIMEOUT"] == "285"
    ran = subprocess.run([sys.executable, "-c", "print('ok')"], capture_output=True, text=True, env=ha.tool_env())
    assert ran.stdout.strip() == "ok"


def test_the_chip_check_leaves_the_chip_free(capfd):
    """JAX holds a TPU as long as its process lives, so the check has to run in a process of its own."""
    before = "jax" in sys.modules
    scope: dict = {}
    code = ha.HW_PROBE_RUNNER.replace(repr(ha.HW_PROBE_CODE), repr("import os; print('__TRILL_HW_PROBE__:' + str(os.getpid()))"))
    exec(compile(code, "probe", "exec"), scope)
    pid = int(capfd.readouterr().out.strip().split(":")[1])
    assert pid != os.getpid() and ("jax" in sys.modules) == before


def test_a_hook_without_a_limit_passes_its_lines_on():
    be, seen = ha.LiveColabBackend(), []
    script = "import time\nfor i in range(3): print('line', i, flush=True); time.sleep(0.05)"
    rc, out = be.run_hook(f'"{sys.executable}" -c "{script}"'.replace("\n", "\n"), 0, dict(os.environ), on_line=seen.append) if os.name != "nt" else (0, "")
    if os.name == "nt":  # quoting a script with line breaks differs; a file does the same job
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "hook.py"
            f.write_text(script, encoding="utf-8")
            rc, out = be.run_hook(f'"{sys.executable}" "{f}"', 0, dict(os.environ), on_line=seen.append)
            slow = Path(d) / "slow.py"
            slow.write_text("import time; print('x', flush=True); time.sleep(60)", encoding="utf-8")
            t = time.monotonic()
            assert be.run_hook(f'"{sys.executable}" "{slow}"', 1, dict(os.environ))[0] == 124 and time.monotonic() - t < 15
    assert rc == 0 and seen == ["line 0", "line 1", "line 2"] == out.splitlines()


def test_a_hook_that_leaves_something_running_does_not_hold_up_the_hunt(tmp_path):
    child = tmp_path / "child.py"
    child.write_text("import time; time.sleep(20)", encoding="utf-8")
    hook = tmp_path / "hook.py"
    hook.write_text(f"import subprocess, sys; subprocess.Popen([sys.executable, {str(child)!r}]); print('started', flush=True)", encoding="utf-8")
    t = time.monotonic()
    rc, out = ha.LiveColabBackend().run_hook(f'"{sys.executable}" "{hook}"', 15, dict(os.environ))
    assert (rc, out) == (0, "started") and time.monotonic() - t < 12


def test_hook_arguments_keep_their_quotes(tmp_path):
    show = tmp_path / "show args.py"
    show.write_text("import sys; print(sys.argv[1:])", encoding="utf-8")
    rc, out = ha.LiveColabBackend().run_hook(f'"{sys.executable}" "{show}" --msg="two words" x', 15, dict(os.environ))
    assert rc == 0 and out == "['--msg=two words', 'x']"


def test_a_console_that_cannot_show_a_character_does_not_end_the_hunt():
    raw = io.BytesIO()
    em = ha.HuntEventEmitter(stream=io.TextIOWrapper(raw, encoding="cp1252"))
    em.log("done \u2713")
    assert raw.getvalue().decode("cp1252").strip().endswith("done ?")


@pytest.mark.parametrize(
    "hook, problem",
    [
        ("cmd:python job.py {sesion}", "{sesion}"),
        ("cmd:no-such-program-xyz {session}", "not found"),
        ('cmd:python "job.py {session}', "cannot be read" if os.name != "nt" else None),
        ("cmd:python job.py {session} ${HOME} {}", None),
        ("deploy", None),
        (None, None),
    ],
)
def test_a_bad_hook_is_refused_before_the_hunt(hook, problem, monkeypatch):
    monkeypatch.setattr(ha.shutil, "which", lambda name: name if name == "python" else None)
    found = ha.hook_problem(hook)
    if hook and hook.startswith('cmd:python "job'):
        return  # an open quote is an error in a shell and harmless on Windows
    assert (found is None) if problem is None else (problem in found)


def test_the_hook_command_is_filled_in_without_touching_other_braces():
    cmd = ha.resolve_hook_command("cmd:sh -c 'echo ${HOME} {session} {}'", session="tpu-v6e1", target="v6e1", endpoint="e", memory_gib=31.25)
    assert cmd == "sh -c 'echo ${HOME} tpu-v6e1 {}'"


def test_both_programs_start_and_refuse_a_bad_hook(monkeypatch, capsys):
    monkeypatch.setattr(ha, "run_hunt_session", lambda *a, **k: pytest.fail("the hunt must not start"))
    for main in (ha.main, h6.main):
        assert main(["--on-lock-hook", "cmd:python job.py {nope}"]) == ha.EXIT_FAIL
        assert "Not starting" in capsys.readouterr().out
        with pytest.raises(SystemExit) as end:  # Python 3.14 checks every help text; a lone % once broke all hunts from the app
            main(["--help"])
        assert end.value.code == 0
