"""Comprehensive tests for TrillEngine parsers, FastAPI server, dashboard, CLI, and deploy bundler."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from trill.cli import format_doctor_table, main as cli_main, run_benchmark, run_doctor_checks
from trill.server.api import create_app
from trill.server.parsers import (
    Mistral5StreamParser,
    MuseStreamParser,
    Qwen4StreamParser,
    make_parser,
    map_reasoning_effort,
)


# ---------------------------------------------------------------------------
# Helpers & Mock Engine
# ---------------------------------------------------------------------------

def _feed_chunks(parser, chunks: list[str]):
    events = []
    for ch in chunks:
        events.extend(parser.feed(ch))
    events.extend(parser.finish())
    return events


def _collect_text(events, kind: str) -> str:
    return "".join(ev.text for ev in events if ev.kind == kind)


def _collect_tools(events):
    return [ev.tool_call for ev in events if ev.kind == "tool_call" and ev.tool_call is not None]


def _parse_sse(body: str) -> list[tuple[str | None, str]]:
    frames: list[tuple[str | None, str]] = []
    for raw in body.strip().split("\n\n"):
        if not raw.strip():
            continue
        ev_name: str | None = None
        data_lines: list[str] = []
        for line in raw.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            frames.append((ev_name, "\n".join(data_lines)))
    return frames


class MockEngine:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen4-35B-A3B-FP8",
        model_arch: str = "qwen4",
        chunks: list[Any] | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.model_id = model_id
        self.model_arch = model_arch
        self.chunks = chunks or ["Hello", " world!"]
        self.delay_s = delay_s
        self.last_prompt: str = ""
        self.paused = False
        self.unloaded = False
        self.cache_cleared = 0
        self.prompts_seen: list[str] = []
        self._lock = threading.Lock()
        self.concurrent_now = 0
        self.max_concurrent = 0

    def generate_stream(self, prompt: str, *, return_progress: bool = False, **kwargs: Any):
        with self._lock:
            self.last_prompt = prompt
            self.prompts_seen.append(prompt)
            self.concurrent_now += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent_now)
        try:
            if return_progress:
                yield {"prompt_processed": 16, "prompt_total": 32}
                yield {"prompt_processed": 32, "prompt_total": 32}
            for ch in self.chunks:
                if self.delay_s > 0:
                    time.sleep(self.delay_s)
                yield ch
        finally:
            with self._lock:
                self.concurrent_now -= 1

    def get_metrics(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_arch": self.model_arch,
            "hbm_used_bytes": int(18.5 * 1024**3),
            "hbm_limit_bytes": int(31.25 * 1024**3),
            "decode_tok_s": 412.5,
            "prefill_tok_s": 8900.0,
            "hbm_mbu_pct": 74.2,
            "spec_accept_rate": 0.81,
            "spec_draft_depth": 4,
            "expert_hit_rate": 0.96,
            "expert_swaps": 12,
            "expert_misses": 3,
            "ple_cache_hit_rate": 0.91,
            "ple_host_bytes": int(19.07 * 1024**3),
            "prefix_cache_hit_rate": 0.63,
        }

    def pause(self, *, unload: bool = False) -> None:
        self.paused = True
        if unload:
            self.unloaded = True

    def wake(self) -> None:
        self.paused = False
        self.unloaded = False

    def clear_prefix_cache(self) -> dict[str, Any]:
        self.cache_cleared += 1
        return {"evicted_blocks": 42}


# ---------------------------------------------------------------------------
# 1. Streaming Parser Tests (including tricky mid-tag & 1-char splits!)
# ---------------------------------------------------------------------------

def test_reasoning_effort_mapping():
    assert map_reasoning_effort("muse", "low") == 8
    assert map_reasoning_effort("muse", "medium") == 32
    assert map_reasoning_effort("muse", "high") == 256
    assert map_reasoning_effort("muse", "xhigh") == 512
    assert map_reasoning_effort("muse_glimmer", None) == 512
    assert map_reasoning_effort("qwen4", "off") == "off"
    assert map_reasoning_effort("qwen4", "xhigh") == "xhigh"
    assert map_reasoning_effort("mistral5", "max") == "max"
    with pytest.raises(ValueError):
        map_reasoning_effort("muse", "max")
    with pytest.raises(ValueError):
        map_reasoning_effort("mistral5", "medium")


def test_qwen4_parser_split_chunks_char_by_char():
    sample = (
        "<think>Plan: call weather tool.</think>"
        "Sure! "
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\nTokyo\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "<parameter=opts>\n{\"unit\": \"c\"}\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
        " Done."
    )
    # Feed 1 character at a time (worst-case tag boundary splitting!)
    ev_char = _feed_chunks(Qwen4StreamParser(), list(sample))
    assert _collect_text(ev_char, "reasoning") == "Plan: call weather tool."
    assert _collect_text(ev_char, "content") == "Sure!  Done."
    tools = _collect_tools(ev_char)
    assert len(tools) == 1
    assert tools[0].name == "get_weather"
    assert tools[0].arguments == {"city": "Tokyo", "days": 3, "opts": {"unit": "c"}}

    # Also test deliberate mid-tag splits
    chunks = [
        "<thi", "nk>step ", "1</th", "ink>ok ",
        "<tool_c", "all><func", "tion=add><para", "meter=a>2</par",
        "ameter><parameter=b>5</parameter></func", "tion></tool_c", "all>",
    ]
    ev_split = _feed_chunks(make_parser("qwen4"), chunks)
    assert _collect_text(ev_split, "reasoning") == "step 1"
    assert _collect_text(ev_split, "content") == "ok "
    t2 = _collect_tools(ev_split)
    assert len(t2) == 1 and t2[0].name == "add" and t2[0].arguments == {"a": 2, "b": 5}


def test_muse_parser_channels_and_atem_xml_splits():
    sample = (
        "<|start|>assistant to=self<|message|>Thinking deeply.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking files.<|eom|>"
        "<|start|>assistant to=read_file<|message|>"
        '<atem:function_calls>\n'
        '<atem:invoke name="read_file">\n'
        '<atem:parameter name="path"> src/a.py </atem:parameter>\n'
        '<atem:parameter name="lines">[1, 20]</atem:parameter>\n'
        '<atem:parameter name="verbose">true</atem:parameter>\n'
        '</atem:invoke>\n'
        '</atem:function_calls><|eom|>'
        "<|start|>assistant to=user<|message|>All set.<|eot|>"
    )
    ev = _feed_chunks(MuseStreamParser(reasoning_effort="high"), list(sample))
    assert _collect_text(ev, "reasoning") == "Thinking deeply."
    assert _collect_text(ev, "content") == "Checking files.All set."
    tools = _collect_tools(ev)
    assert len(tools) == 1
    assert tools[0].name == "read_file"
    # Muse template guarantees spaces in string values are NOT stripped
    assert tools[0].arguments["path"] == " src/a.py "
    assert tools[0].arguments["lines"] == [1, 20]
    assert tools[0].arguments["verbose"] is True

    # Verify effort stored properly
    p = MuseStreamParser(reasoning_effort="medium")
    assert p.reasoning_strength == 32


def test_mistral5_parser_think_and_tool_calls_splits():
    sample_json = (
        "[THINK]Analyze query.[/THINK]"
        "Calling tool: "
        '[TOOL_CALLS] [{"id": "c1", "name": "search", "arguments": {"q": "tpu v6e", "limit": 5}}]'
        " Finished."
    )
    ev = _feed_chunks(Mistral5StreamParser(reasoning_effort="max"), list(sample_json))
    assert _collect_text(ev, "reasoning") == "Analyze query."
    assert _collect_text(ev, "content") == "Calling tool:  Finished."
    tools = _collect_tools(ev)
    assert len(tools) == 1
    assert tools[0].id == "c1"
    assert tools[0].name == "search"
    assert tools[0].arguments == {"q": "tpu v6e", "limit": 5}

    # Compact v11/n4 `[ARGS]` form with mid-tag splits
    compact_chunks = [
        "<th", "ink>hmm</th", "ink>[TOOL_", "CALLS]calc[AR", 'GS]{"x": 42}', " done",
    ]
    ev2 = _feed_chunks(make_parser("mistral5"), compact_chunks)
    assert _collect_text(ev2, "reasoning") == "hmm"
    assert _collect_text(ev2, "content") == " done"
    t2 = _collect_tools(ev2)
    assert len(t2) == 1 and t2[0].name == "calc" and t2[0].arguments == {"x": 42}


# ---------------------------------------------------------------------------
# 2. FastAPI Endpoint Tests
# ---------------------------------------------------------------------------

def test_dashboard_and_health_and_models():
    client = TestClient(create_app(MockEngine()))
    for path in ("/", "/dashboard"):
        r = client.get(path)
        assert r.status_code == 200
        assert "TrillEngine" in r.text
        assert "31.25" in r.text
        assert "https://" not in r.text and "http://" not in r.text  # zero CDN!

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    m = client.get("/v1/models")
    assert m.status_code == 200
    assert m.json()["data"][0]["id"] == "Qwen/Qwen4-35B-A3B-FP8"


def test_metrics_json_and_prometheus():
    client = TestClient(create_app(MockEngine()))
    rj = client.get("/metrics")
    assert rj.status_code == 200
    data = rj.json()
    assert data["hbm_mbu_pct"] == pytest.approx(74.2)
    assert data["expert_hit_rate"] == pytest.approx(0.96)
    assert data["ple_cache_hit_rate"] == pytest.approx(0.91)
    assert data["spec_draft_depth"] == 4

    rp = client.get("/metrics?format=prometheus")
    assert rp.status_code == 200
    assert "trill_hbm_used_bytes" in rp.text
    assert "trill_decode_tokens_per_second 412.5000" in rp.text
    assert "trill_expert_tier_hit_rate" in rp.text


def test_openai_chat_non_stream_and_stream_with_progress():
    engine = MockEngine(
        model_id="Qwen/Qwen4-35B-A3B-FP8",
        model_arch="qwen4",
        chunks=[
            "<thi", "nk>Think step</th", "ink>",
            "Answer ",
            "<tool_call>\n<function=ping>\n<parameter=host>\n127.0.0.1\n</parameter>\n</function>\n</tool_call>",
        ],
    )
    client = TestClient(create_app(engine))

    # Non-streaming
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high"},
    )
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["reasoning_content"] == "Think step"
    assert choice["message"]["content"] == "Answer "
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "ping"

    # Streaming SSE + return_progress
    rs = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "return_progress": True,
        },
    )
    assert rs.status_code == 200
    frames = _parse_sse(rs.text)
    assert frames[-1][1] == "[DONE]"
    payloads = [json.loads(d) for _, d in frames if d != "[DONE]"]
    assert any("progress" in p for p in payloads)
    assert any(
        p["choices"] and p["choices"][0]["delta"].get("reasoning_content") for p in payloads
    )
    assert any(
        p["choices"] and p["choices"][0]["delta"].get("tool_calls") for p in payloads
    )


def test_openai_completions_and_responses_store():
    engine = MockEngine(chunks=["Part ", "one."])
    client = TestClient(create_app(engine))

    # Legacy completions non-SSE & SSE
    rc = client.post("/v1/completions", json={"prompt": "Hello"})
    assert rc.status_code == 200
    assert rc.json()["choices"][0]["text"] == "Part one."

    rcs = client.post("/v1/completions", json={"prompt": "Hello", "stream": True})
    assert rcs.status_code == 200
    frames = _parse_sse(rcs.text)
    assert frames[-1][1] == "[DONE]"
    assert "".join(
        json.loads(d)["choices"][0]["text"] for _, d in frames if d != "[DONE]"
    ) == "Part one."

    # Responses API non-streaming + previous_response_id. A Qwen4 reply starts inside its think block.
    engine.chunks = ["</think>Part ", "one."]
    r1 = client.post("/v1/responses", json={"input": "First question", "store": True})
    assert r1.status_code == 200
    id1 = r1.json()["id"]
    assert r1.json()["output_text"] == "Part one."

    r2 = client.post(
        "/v1/responses",
        json={"input": "Follow up", "previous_response_id": id1},
    )
    assert r2.status_code == 200
    assert "First question" in engine.last_prompt
    assert "Part one." in engine.last_prompt
    assert "Follow up" in engine.last_prompt

    # Responses API streaming
    r3 = client.post("/v1/responses", json={"input": "Stream me", "stream": True})
    assert r3.status_code == 200
    ev_names = [ev for ev, _ in _parse_sse(r3.text)]
    assert "response.created" in ev_names
    assert "response.output_text.delta" in ev_names
    assert "response.completed" in ev_names


def test_anthropic_messages_and_count_tokens():
    engine = MockEngine(
        model_id="meta-models/Muse-Glimmer-1.5-30B-INT4",
        model_arch="muse",
        chunks=[
            "<|start|>assistant to=self<|message|>plan<|eom|>",
            "<|start|>assistant to=user<|message|>Hello ",
            '<atem:function_calls><atem:invoke name="ls"><atem:parameter name="dir">.</atem:parameter></atem:invoke></atem:function_calls><|eot|>',
        ],
    )
    client = TestClient(create_app(engine))

    ct = client.post(
        "/v1/messages/count_tokens",
        json={"system": "You are helpful.", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert ct.status_code == 200
    assert ct.json()["input_tokens"] > 0

    # Non-streaming
    r = client.post(
        "/v1/messages",
        json={
            "system": "sys",
            "messages": [{"role": "user", "content": "list files"}],
            "max_tokens": 128,
            "thinking": {"type": "enabled", "budget_tokens": 64},
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["stop_reason"] == "tool_use"
    block_types = [b["type"] for b in body["content"]]
    assert block_types == ["thinking", "text", "tool_use"]
    assert body["content"][2]["name"] == "ls"
    assert body["content"][2]["input"] == {"dir": "."}

    # Streaming SSE lifecycle
    rs = client.post(
        "/v1/messages",
        json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert rs.status_code == 200
    events = [ev for ev, _ in _parse_sse(rs.text)]
    assert events[0] == "message_start"
    assert "content_block_start" in events
    assert "content_block_delta" in events
    assert "content_block_stop" in events
    assert "message_delta" in events
    assert events[-1] == "message_stop"


def test_pause_503_wake_and_busy_unload_guard_and_cache_clear():
    engine = MockEngine()
    app = create_app(engine)
    client = TestClient(app)

    # Pause -> 503 + Retry-After
    rp = client.post("/pause")
    assert rp.status_code == 200 and rp.json()["paused"] is True
    for ep, payload in (
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/completions", {"prompt": "hi"}),
        ("/v1/responses", {"input": "hi"}),
        ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}]}),
    ):
        resp = client.post(ep, json=payload)
        assert resp.status_code == 503
        assert resp.headers.get("retry-after") == "5"

    # Busy-drain guard on unload=true
    app.state.bridge.active_requests = 1
    rb = client.post("/pause", json={"unload": True})
    assert rb.status_code == 409
    assert rb.json()["status"] == "busy"
    app.state.bridge.active_requests = 0

    ru = client.post("/pause", json={"unload": True})
    assert ru.status_code == 200 and ru.json()["unloaded"] is True

    # Wake -> 200 again
    rw = client.post("/wake")
    assert rw.status_code == 200 and rw.json()["paused"] is False
    ok = client.post("/v1/completions", json={"prompt": "back online"})
    assert ok.status_code == 200

    # Cache clear
    rc = client.post("/v1/cache/clear")
    assert rc.status_code == 200 and rc.json()["evicted_blocks"] == 42
    assert engine.cache_cleared == 1


def test_session_conversations_header_serializes():
    engine = MockEngine(chunks=["ok"], delay_s=0.05)
    app = create_app(engine, max_workers=4)
    client = TestClient(app)

    import concurrent.futures

    def _call():
        return client.post(
            "/v1/chat/completions",
            headers={"x-session-conversations": "1", "x-session-id": "conv-abc"},
            json={"messages": [{"role": "user", "content": "turn"}]},
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_call) for _ in range(3)]
        statuses = [f.result().status_code for f in futs]

    assert statuses == [200, 200, 200]
    assert engine.max_concurrent == 1


# ---------------------------------------------------------------------------
# 3. CLI (`doctor`, `bench`) & Colab Deploy Bundler Smoke Tests
# ---------------------------------------------------------------------------

def test_cli_doctor_and_bench_mock(capsys):
    checks = run_doctor_checks()
    assert len(checks) >= 4
    table = format_doctor_table(checks)
    assert "TrillEngine" in table
    assert "Summary:" in table

    rc = cli_main(["bench", "--model", "mock/qwen4", "--mock", "--prefill-tokens", "32", "--decode-tokens", "8", "--concurrencies", "1,4", "--format", "json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "prefill" in out and "decode_c1" in out and "c=4" in out["swarm"]


def test_colab_deploy_bundler():
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import colab_deploy

    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "bundle.tar.gz"
        n = colab_deploy.build_bundle(tar_path)
        assert n > 0
        assert tar_path.exists() and tar_path.stat().st_size > 1000


def test_hardware_and_autopilot_rest_endpoints():
    client = TestClient(create_app(MockEngine()))

    rh = client.get("/v1/hardware?override=v6e1&model_params_b=35&context_len=8192")
    assert rh.status_code == 200
    hw = rh.json()
    assert hw["detected_via"] == "override"
    assert hw["estimates_mode"] == "analytical_roofline_modelled"
    assert hw["serving_wired"] is False
    assert hw["status"] == "module_ready_not_wired_in_engine"
    assert hw["profile"]["key"] == "v6e1"
    assert hw["profile"]["peak_fp8_tflops"] == pytest.approx(918.0)
    assert "execution_plan" in hw
    assert len(hw["available_profiles"]) >= 12

    rh_bad = client.get("/v1/hardware?override=nonexistent_gpu")
    assert rh_bad.status_code == 400

    ra = client.post(
        "/v1/autopilot/plan",
        json={
            "task": "inference",
            "model_params_b": 35.0,
            "active_params_b": 3.0,
            "context_len": 16384,
            "objective": "max_roi_per_cu",
        },
    )
    assert ra.status_code == 200
    plan = ra.json()
    assert plan["recommended"] is not None
    assert len(plan["rankings"]) == 7
    assert plan["config"]["backend"]["hardware_key"] == plan["recommended"]["key"]

    ra_bad = client.post("/v1/autopilot/plan", json={"task": "invalid_task"})
    assert ra_bad.status_code == 400
