"""TrillEngine OpenAPI 3.1 FastAPI server (Maya + Basalt + vLLM synthesis).

Strictly decoupled from the JAX/TPU execution thread via an async queue bridge.
Provides:
- OpenAI API: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`
- Anthropic Messages API: `/v1/messages`, `/v1/messages/count_tokens`
- Basalt/Maya Ops: `/health`, `/metrics` (JSON + Prometheus), `/pause`, `/wake`,
  `/v1/cache/clear`, `x-session-conversations: 1` per-conversation serialization
- Embedded live telemetry dashboard: `/` and `/dashboard`
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterable, Literal, Optional, Protocol

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from trill import __version__
from trill.server.dashboard import get_dashboard_html
from trill.server.parsers import (
    ParsedToolCall,
    ParseEvent,
    make_parser,
    map_reasoning_effort,
)

HBM_USABLE_DEFAULT_BYTES = int(31.25 * (1024**3))


# ---------------------------------------------------------------------------
# Engine Protocol & Decoupled Async Bridge
# ---------------------------------------------------------------------------

class EngineProtocol(Protocol):
    model_id: str
    model_arch: str

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        return_progress: bool = False,
        reasoning_effort: str | None = None,
        **kwargs: Any,
    ) -> Iterable[Any]: ...

    def get_metrics(self) -> dict[str, Any]: ...


@dataclass
class NormalizedChunk:
    """Internal normalized item crossing the JAX worker thread -> asyncio queue boundary."""

    text: str = ""
    finish_reason: str | None = None
    prompt_processed: int | None = None
    prompt_total: int | None = None
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    error: str | None = None
    done: bool = False


def _normalize_engine_chunk(item: Any) -> NormalizedChunk:
    if item is None:
        return NormalizedChunk(done=True)
    if isinstance(item, NormalizedChunk):
        return item
    if isinstance(item, str):
        return NormalizedChunk(text=item)
    if isinstance(item, dict):
        if "error" in item and item["error"]:
            return NormalizedChunk(error=str(item["error"]), done=True)
        return NormalizedChunk(
            text=str(item.get("text", item.get("token_text", ""))),
            finish_reason=item.get("finish_reason"),
            prompt_processed=item.get("prompt_processed"),
            prompt_total=item.get("prompt_total"),
            completion_tokens=item.get("completion_tokens"),
            prompt_tokens=item.get("prompt_tokens"),
            done=bool(item.get("done", False)),
        )
    # Duck-typed dataclass / SimpleNamespace from TrillEngine
    text = getattr(item, "text", None)
    if text is None:
        text = getattr(item, "token_text", "")
    return NormalizedChunk(
        text=str(text or ""),
        finish_reason=getattr(item, "finish_reason", None),
        prompt_processed=getattr(item, "prompt_processed", None),
        prompt_total=getattr(item, "prompt_total", None),
        completion_tokens=getattr(item, "completion_tokens", None),
        prompt_tokens=getattr(item, "prompt_tokens", None),
        done=bool(getattr(item, "done", False)),
    )


def _approx_token_count(text: str) -> int:
    """Fast fallback token estimator (~4 chars/token) when no tokenizer is attached."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class _ResponseRecord:
    response_id: str
    created_at: int
    model: str
    messages: list[dict[str, Any]]
    output_text: str
    reasoning_text: str = ""
    tool_calls: list[ParsedToolCall] = field(default_factory=list)


class EngineBridge:
    """Decouples async FastAPI request handlers from the synchronous JAX/TPU engine thread."""

    def __init__(
        self,
        engine: Any,
        *,
        max_workers: int = 1,
        max_stored_responses: int = 512,
    ) -> None:
        self.engine = engine
        self.model_id: str = str(getattr(engine, "model_id", "trill-model"))
        self.model_arch: str = str(getattr(engine, "model_arch", "qwen4"))
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers), thread_name_prefix="trill-jax-worker"
        )
        self._state_lock = threading.Lock()
        self.paused: bool = False
        self.unloaded: bool = False
        self.active_requests: int = 0
        self.queued_requests: int = 0
        self.total_requests: int = 0
        self.total_generated_tokens: int = 0
        self.last_decode_tok_s: float = 0.0
        self.last_prefill_tok_s: float = 0.0
        self._conv_locks: dict[str, threading.Lock] = {}
        self._responses: OrderedDict[str, _ResponseRecord] = OrderedDict()
        self._max_stored_responses = max_stored_responses

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

    def get_conversation_lock(self, key: str) -> threading.Lock:
        with self._state_lock:
            lock = self._conv_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._conv_locks[key] = lock
            return lock

    def store_response(self, record: _ResponseRecord) -> None:
        self._responses[record.response_id] = record
        self._responses.move_to_end(record.response_id)
        while len(self._responses) > self._max_stored_responses:
            self._responses.popitem(last=False)

    def get_response(self, response_id: str) -> _ResponseRecord | None:
        return self._responses.get(response_id)

    def count_tokens(self, text: str) -> int:
        fn = getattr(self.engine, "count_tokens", None)
        if callable(fn):
            try:
                return int(fn(text))
            except Exception:
                pass
        enc = getattr(self.engine, "encode", None)
        if callable(enc):
            try:
                return len(enc(text))
            except Exception:
                pass
        return _approx_token_count(text)

    def pause(self, *, unload: bool = False) -> tuple[int, dict[str, Any]]:
        with self._state_lock:
            if unload and (self.active_requests > 0 or self.queued_requests > 0):
                return 409, {
                    "status": "busy",
                    "paused": self.paused,
                    "unloaded": self.unloaded,
                    "active_requests": self.active_requests,
                    "queued_requests": self.queued_requests,
                    "detail": "Cannot unload while requests are active or queued.",
                }
            self.paused = True
            if unload:
                self.unloaded = True
        fn = getattr(self.engine, "pause", None)
        if callable(fn):
            try:
                fn(unload=unload)
            except TypeError:
                fn()
        return 200, {
            "status": "unloaded" if unload else "paused",
            "paused": self.paused,
            "unloaded": self.unloaded,
            "active_requests": self.active_requests,
            "queued_requests": self.queued_requests,
        }

    def wake(self) -> dict[str, Any]:
        fn = getattr(self.engine, "wake", None)
        if callable(fn):
            fn()
        with self._state_lock:
            self.paused = False
            self.unloaded = False
        return {"status": "ready", "paused": False, "unloaded": False}

    def clear_cache(self) -> dict[str, Any]:
        for name in ("clear_prefix_cache", "clear_cache"):
            fn = getattr(self.engine, name, None)
            if callable(fn):
                res = fn()
                if isinstance(res, dict):
                    return {"status": "cleared", **res}
                return {"status": "cleared"}
        return {"status": "cleared", "note": "engine has no clear_prefix_cache hook"}

    def metrics(self) -> dict[str, Any]:
        raw: dict[str, Any] = {}
        fn = getattr(self.engine, "get_metrics", None)
        if callable(fn):
            try:
                raw = dict(fn() or {})
            except Exception:
                raw = {}
        hbm_d = raw.get("hbm") if isinstance(raw.get("hbm"), dict) else {}
        exp_d = raw.get("expert_tier") if isinstance(raw.get("expert_tier"), dict) else {}
        ple_d = raw.get("ple_cache") if isinstance(raw.get("ple_cache"), dict) else {}
        sched_d = raw.get("scheduler") if isinstance(raw.get("scheduler"), dict) else {}
        dp_d = raw.get("draft_policy") if isinstance(raw.get("draft_policy"), dict) else {}

        with self._state_lock:
            active = self.active_requests
            queued = self.queued_requests
            total_req = self.total_requests
            total_tok = self.total_generated_tokens
            paused = self.paused
            unloaded = self.unloaded
            fallback_dec = self.last_decode_tok_s
            fallback_pre = self.last_prefill_tok_s
        return {
            "model_id": raw.get("model_id", self.model_id),
            "model_arch": raw.get("model_arch", raw.get("arch", self.model_arch)),
            "paused": paused,
            "unloaded": unloaded,
            "hbm_used_bytes": int(raw.get("hbm_used_bytes", hbm_d.get("bytes_in_use", 0))),
            "hbm_limit_bytes": int(
                raw.get("hbm_limit_bytes", hbm_d.get("bytes_limit") or HBM_USABLE_DEFAULT_BYTES)
            ),
            "decode_tok_s": float(raw.get("decode_tok_s", raw.get("decode_tok_per_sec", fallback_dec))),
            "prefill_tok_s": float(raw.get("prefill_tok_s", raw.get("prefill_tok_per_sec", fallback_pre))),
            "hbm_mbu_pct": float(raw.get("hbm_mbu_pct", 0.0)),
            "spec_accept_rate": float(raw.get("spec_accept_rate", 0.0)),
            "spec_draft_depth": int(raw.get("spec_draft_depth", dp_d.get("current_max_draft", 0))),
            "expert_hit_rate": float(raw.get("expert_hit_rate", exp_d.get("hit_rate", 1.0))),
            "expert_swaps": int(raw.get("expert_swaps", exp_d.get("promotions", 0))),
            "expert_misses": int(raw.get("expert_misses", exp_d.get("misses", 0))),
            "ple_cache_hit_rate": float(raw.get("ple_cache_hit_rate", ple_d.get("hit_rate", 1.0))),
            "ple_host_bytes": int(raw.get("ple_host_bytes", ple_d.get("host_bytes", 0))),
            "prefix_cache_hit_rate": float(
                raw.get("prefix_cache_hit_rate", sched_d.get("prefix_cache_hit_rate", 0.0))
            ),
            "active_requests": int(raw.get("active_requests", sched_d.get("running", active))),
            "queued_requests": int(raw.get("queued_requests", sched_d.get("waiting", queued))),
            "total_requests": int(raw.get("total_requests", total_req)),
            "total_generated_tokens": int(
                raw.get("total_generated_tokens", raw.get("decode_tokens_total", total_tok))
            ),
        }

    def format_prometheus(self) -> str:
        m = self.metrics()
        lines = [
            "# HELP trill_paused Whether serving is paused (1=paused, 0=ready).",
            "# TYPE trill_paused gauge",
            f"trill_paused {1 if m['paused'] else 0}",
            "# HELP trill_hbm_used_bytes HBM bytes currently used on TPU v6e-1.",
            "# TYPE trill_hbm_used_bytes gauge",
            f"trill_hbm_used_bytes {m['hbm_used_bytes']}",
            "# HELP trill_hbm_limit_bytes Usable HBM byte limit on TPU v6e-1.",
            "# TYPE trill_hbm_limit_bytes gauge",
            f"trill_hbm_limit_bytes {m['hbm_limit_bytes']}",
            "# HELP trill_decode_tokens_per_second Decode throughput.",
            "# TYPE trill_decode_tokens_per_second gauge",
            f"trill_decode_tokens_per_second {m['decode_tok_s']:.4f}",
            "# HELP trill_prefill_tokens_per_second Prefill throughput.",
            "# TYPE trill_prefill_tokens_per_second gauge",
            f"trill_prefill_tokens_per_second {m['prefill_tok_s']:.4f}",
            "# HELP trill_hbm_mbu_percent HBM memory bandwidth utilization percent.",
            "# TYPE trill_hbm_mbu_percent gauge",
            f"trill_hbm_mbu_percent {m['hbm_mbu_pct']:.4f}",
            "# HELP trill_spec_accept_rate Speculative decoding acceptance rate.",
            "# TYPE trill_spec_accept_rate gauge",
            f"trill_spec_accept_rate {m['spec_accept_rate']:.6f}",
            "# HELP trill_spec_draft_depth Active speculative draft depth K.",
            "# TYPE trill_spec_draft_depth gauge",
            f"trill_spec_draft_depth {m['spec_draft_depth']}",
            "# HELP trill_expert_tier_hit_rate Maya HBM expert cache hit rate.",
            "# TYPE trill_expert_tier_hit_rate gauge",
            f"trill_expert_tier_hit_rate {m['expert_hit_rate']:.6f}",
            "# HELP trill_expert_tier_swaps Total Maya expert cache swaps.",
            "# TYPE trill_expert_tier_swaps counter",
            f"trill_expert_tier_swaps {m['expert_swaps']}",
            "# HELP trill_expert_tier_misses Total Maya expert cache misses.",
            "# TYPE trill_expert_tier_misses counter",
            f"trill_expert_tier_misses {m['expert_misses']}",
            "# HELP trill_ple_cache_hit_rate Host PLE 8-way LRU RowCache hit rate.",
            "# TYPE trill_ple_cache_hit_rate gauge",
            f"trill_ple_cache_hit_rate {m['ple_cache_hit_rate']:.6f}",
            "# HELP trill_prefix_cache_hit_rate APC v1 Merkle prefix cache hit rate.",
            "# TYPE trill_prefix_cache_hit_rate gauge",
            f"trill_prefix_cache_hit_rate {m['prefix_cache_hit_rate']:.6f}",
            "# HELP trill_active_requests Currently executing requests.",
            "# TYPE trill_active_requests gauge",
            f"trill_active_requests {m['active_requests']}",
            "# HELP trill_queued_requests Requests waiting on worker queue.",
            "# TYPE trill_queued_requests gauge",
            f"trill_queued_requests {m['queued_requests']}",
            "# HELP trill_total_requests Total requests processed.",
            "# TYPE trill_total_requests counter",
            f"trill_total_requests {m['total_requests']}",
            "# HELP trill_total_generated_tokens Total generated tokens.",
            "# TYPE trill_total_generated_tokens counter",
            f"trill_total_generated_tokens {m['total_generated_tokens']}",
        ]
        return "\n".join(lines) + "\n"

    async def stream_generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        return_progress: bool = False,
        reasoning_effort: str | None = None,
        conversation_key: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> AsyncIterator[NormalizedChunk]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[NormalizedChunk] = asyncio.Queue()
        conv_lock = self.get_conversation_lock(conversation_key) if conversation_key else None

        with self._state_lock:
            self.queued_requests += 1
            self.total_requests += 1

        def _worker() -> None:
            t_start = time.perf_counter()
            t_first_tok: float | None = None
            gen_chunks = 0
            started = False
            if conv_lock is not None:
                conv_lock.acquire()
            try:
                with self._state_lock:
                    self.queued_requests = max(0, self.queued_requests - 1)
                    self.active_requests += 1
                    started = True
                kwargs: dict[str, Any] = {
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "min_p": min_p,
                    "presence_penalty": presence_penalty,
                    "stop": stop,
                    "return_progress": return_progress,
                    "reasoning_effort": reasoning_effort,
                }
                if extra:
                    kwargs.update(extra)

                gen_sync = getattr(self.engine, "generate_stream_sync", None)
                encode_fn = getattr(self.engine, "encode", None)
                if callable(gen_sync) and callable(encode_fn):
                    from trill.runtime.sampler import SamplingParams

                    prompt_ids = list(encode_fn(prompt))
                    sp = SamplingParams(
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        min_p=float(min_p),
                        presence_penalty=float(presence_penalty),
                        max_tokens=int(max_tokens),
                    )
                    accum = ""
                    stop_list = list(stop) if stop else []
                    for raw_item in gen_sync(prompt_ids, sp):
                        nc = _normalize_engine_chunk(raw_item)
                        if nc.text:
                            accum += nc.text
                            hit_stop = False
                            for s_seq in stop_list:
                                if s_seq and s_seq in accum:
                                    idx = accum.find(s_seq)
                                    # Trim delta to text before stop sequence.
                                    prev_len = len(accum) - len(nc.text)
                                    cut = max(0, idx - prev_len)
                                    nc = NormalizedChunk(
                                        text=nc.text[:cut],
                                        finish_reason="stop",
                                        completion_tokens=nc.completion_tokens,
                                        prompt_tokens=nc.prompt_tokens,
                                        done=True,
                                    )
                                    hit_stop = True
                                    break
                            if nc.text and t_first_tok is None:
                                t_first_tok = time.perf_counter()
                            if nc.text:
                                gen_chunks += 1
                            loop.call_soon_threadsafe(queue.put_nowait, nc)
                            if hit_stop or nc.done:
                                return
                        else:
                            loop.call_soon_threadsafe(queue.put_nowait, nc)
                            if nc.done:
                                return
                elif callable(getattr(self.engine, "generate_stream", None)):
                    for raw_item in self.engine.generate_stream(prompt, **kwargs):
                        nc = _normalize_engine_chunk(raw_item)
                        if nc.text and t_first_tok is None:
                            t_first_tok = time.perf_counter()
                        if nc.text:
                            gen_chunks += 1
                        loop.call_soon_threadsafe(queue.put_nowait, nc)
                        if nc.done:
                            return
                else:
                    gen = getattr(self.engine, "generate")
                    out = gen(prompt, **kwargs)
                    nc = _normalize_engine_chunk(out)
                    if nc.text:
                        gen_chunks += 1
                    loop.call_soon_threadsafe(queue.put_nowait, nc)
                loop.call_soon_threadsafe(queue.put_nowait, NormalizedChunk(done=True))
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait, NormalizedChunk(error=str(exc), done=True)
                )
            finally:
                if conv_lock is not None:
                    conv_lock.release()
                t_end = time.perf_counter()
                with self._state_lock:
                    if started:
                        self.active_requests = max(0, self.active_requests - 1)
                    else:
                        self.queued_requests = max(0, self.queued_requests - 1)
                    self.total_generated_tokens += gen_chunks
                    if t_first_tok is not None and t_end > t_first_tok and gen_chunks > 0:
                        self.last_decode_tok_s = gen_chunks / max(1e-6, t_end - t_first_tok)
                    prompt_toks = _approx_token_count(prompt)
                    if t_first_tok is not None and t_first_tok > t_start:
                        self.last_prefill_tok_s = prompt_toks / max(1e-6, t_first_tok - t_start)

        future = loop.run_in_executor(self._executor, _worker)
        try:
            while True:
                item = await queue.get()
                if item.error:
                    raise RuntimeError(item.error)
                yield item
                if item.done:
                    break
        finally:
            await asyncio.shield(future)


# ---------------------------------------------------------------------------
# Prompt Formatting Helpers
# ---------------------------------------------------------------------------

def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("type", "")
                if t in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
                elif t in ("image", "image_url", "input_image"):
                    parts.append("<image>")
                elif t in ("video", "video_url", "input_video"):
                    parts.append("<video>")
        return "".join(parts)
    return str(content)


def _render_chat_prompt(
    arch: str,
    messages: list[dict[str, Any]],
    *,
    system: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
) -> str:
    if arch == "qwen4":
        chunks: list[str] = []
        sys_parts: list[str] = []
        if system:
            sys_parts.append(system)
        if reasoning_effort and reasoning_effort not in ("off", "none"):
            sys_parts.append(f"Reasoning effort: {reasoning_effort}")
        if tools:
            sys_parts.append(f"Available tools (JSON schema):\n{json.dumps(tools, ensure_ascii=False)}")
        if sys_parts:
            chunks.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")
        for msg in messages:
            role = msg.get("role", "user")
            content = _flatten_content(msg.get("content"))
            chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if reasoning_effort in ("off", "none"):
            chunks.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        else:
            chunks.append("<|im_start|>assistant\n")
        return "".join(chunks)

    if arch in ("muse", "muse_glimmer"):
        effort_label = (reasoning_effort or "high").lower()
        chunks = ["<|begin_of_text|>"]
        sys_body = system or ""
        if tools:
            sys_body = (sys_body + "\n\n" if sys_body else "") + f"Available tools:\n{json.dumps(tools, ensure_ascii=False)}"
        chunks.append(f"<|start|>system<|message|>Reasoning: {effort_label}\n{sys_body}<|eom|>")
        for msg in messages:
            role = msg.get("role", "user")
            content = _flatten_content(msg.get("content"))
            chunks.append(f"<|start|>{role}<|message|>{content}<|eom|>")
        chunks.append("<|start|>assistant")
        return "".join(chunks)

    if arch == "mistral5":
        chunks = ["<s>"]
        if system:
            chunks.append(f"[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]")
        if tools:
            chunks.append(f"[AVAILABLE_TOOLS]{json.dumps(tools, ensure_ascii=False)}[/AVAILABLE_TOOLS]")
        for msg in messages:
            role = msg.get("role", "user")
            content = _flatten_content(msg.get("content"))
            if role == "user":
                chunks.append(f"[INST]{content}[/INST]")
            elif role == "assistant":
                chunks.append(f"{content}</s>")
            elif role == "system" and not system:
                chunks.append(f"[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]")
            else:
                chunks.append(f"[TOOL_RESULTS]{content}[/TOOL_RESULTS]")
        return "".join(chunks)

    parts: list[str] = []
    if system:
        parts.append(f"system: {system}")
    if reasoning_effort:
        mapped = map_reasoning_effort(arch, reasoning_effort)
        parts.append(f"[reasoning_effort={mapped}]")
    if tools:
        parts.append(f"[tools={json.dumps(tools, ensure_ascii=False)}]")
    for msg in messages:
        role = msg.get("role", "user")
        content = _flatten_content(msg.get("content"))
        parts.append(f"{role}: {content}")
    parts.append("assistant:")
    return "\n".join(parts)


def _parser_seed_prefix(arch: str) -> str:
    """Opening header already emitted by `_render_chat_prompt` so stream parsers align cleanly (Astra P1.9)."""
    if arch in ("muse", "muse_glimmer"):
        return "<|start|>assistant"
    return ""


def _derive_conversation_key(
    request: Request,
    messages: list[dict[str, Any]] | None = None,
    body_hint: str | None = None,
) -> str:
    for hdr in ("x-session-id", "x-conversation-id", "x-request-session"):
        val = request.headers.get(hdr)
        if val:
            return val
    if body_hint:
        return body_hint
    if messages:
        seed = json.dumps(messages[0], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return "default"


def _sse_event(data: Any, *, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"{prefix}data: {payload}\n\n"


# ---------------------------------------------------------------------------
# Pydantic Request Schemas (OpenAPI 3.1)
# ---------------------------------------------------------------------------

class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: list[dict[str, Any]]
    stream: bool = False
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[str | list[str]] = None
    tools: Optional[list[dict[str, Any]]] = None
    reasoning_effort: Optional[str] = None
    return_progress: bool = False


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    prompt: str | list[str]
    stream: bool = False
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[str | list[str]] = None
    return_progress: bool = False


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    input: str | list[dict[str, Any]]
    instructions: Optional[str] = None
    previous_response_id: Optional[str] = None
    store: bool = True
    stream: bool = False
    max_output_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    tools: Optional[list[dict[str, Any]]] = None
    reasoning: Optional[dict[str, Any]] = None
    return_progress: bool = False


class AnthropicMessagesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: list[dict[str, Any]]
    system: Optional[str | list[dict[str, Any]]] = None
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    stop_sequences: Optional[list[str]] = None
    stream: bool = False
    tools: Optional[list[dict[str, Any]]] = None
    thinking: Optional[dict[str, Any]] = None
    metadata: Optional[dict[str, Any]] = None


class AnthropicCountTokensRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    system: Optional[str | list[dict[str, Any]]] = None
    tools: Optional[list[dict[str, Any]]] = None


class PauseRequest(BaseModel):
    unload: bool = False


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------

def create_app(
    engine: Any,
    *,
    cors_origins: list[str] | None = None,
    max_workers: int = 1,
) -> FastAPI:
    """Create the TrillEngine OpenAPI 3.1 FastAPI application."""
    bridge = EngineBridge(engine, max_workers=max_workers)

    app = FastAPI(
        title="TrillEngine API",
        version=__version__,
        description=(
            "TPU v6e-1 (Trillium) inference server synthesizing Project Maya, "
            "Basalt, and vLLM-TPU. OpenAI, Responses, and Anthropic compatible."
        ),
    )
    app.openapi_version = "3.1.0"
    app.state.bridge = bridge

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _check_not_paused() -> None:
        if bridge.paused:
            raise HTTPException(
                status_code=503,
                detail="Engine is paused. POST /wake to resume serving.",
                headers={"Retry-After": "5"},
            )

    def _normalize_stop(stop: str | list[str] | None) -> list[str] | None:
        if stop is None:
            return None
        return [stop] if isinstance(stop, str) else list(stop)

    # ---- Dashboard ----
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=get_dashboard_html())

    # ---- Health / Metrics / Production Controls ----
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "paused" if bridge.paused else "ok",
            "model_id": bridge.model_id,
            "model_arch": bridge.model_arch,
            "paused": bridge.paused,
            "unloaded": bridge.unloaded,
            "version": __version__,
        }

    @app.get("/metrics")
    async def metrics(request: Request, format: Optional[str] = None) -> Response:
        accept = request.headers.get("accept", "")
        if format == "prometheus" or (
            "text/plain" in accept and "application/json" not in accept
        ):
            return PlainTextResponse(
                content=bridge.format_prometheus(),
                media_type="text/plain; version=0.0.4; charset=utf-8",
            )
        return JSONResponse(content=bridge.metrics())

    @app.post("/pause")
    async def pause(req: PauseRequest | None = None) -> JSONResponse:
        unload = bool(req.unload) if req is not None else False
        code, payload = bridge.pause(unload=unload)
        return JSONResponse(status_code=code, content=payload)

    @app.post("/wake")
    async def wake() -> dict[str, Any]:
        return bridge.wake()

    @app.post("/v1/cache/clear")
    async def clear_cache() -> dict[str, Any]:
        return bridge.clear_cache()

    # ---- OpenAI Models ----
    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": bridge.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "trill-engine",
                    "metadata": {"arch": bridge.model_arch},
                }
            ],
        }

    # ---- OpenAI Chat Completions ----
    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: ChatCompletionRequest,
        request: Request,
        x_session_conversations: Optional[str] = Header(default=None),
    ) -> Response:
        _check_not_paused()
        model_name = req.model or bridge.model_id
        max_tokens = req.max_completion_tokens or req.max_tokens or 512
        stop = _normalize_stop(req.stop)
        try:
            if req.reasoning_effort is not None:
                map_reasoning_effort(bridge.model_arch, req.reasoning_effort)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        prompt = _render_chat_prompt(
            bridge.model_arch,
            req.messages,
            tools=req.tools,
            reasoning_effort=req.reasoning_effort,
        )
        prompt_tokens = bridge.count_tokens(prompt)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        serialize = x_session_conversations == "1"
        conv_key = _derive_conversation_key(request, req.messages) if serialize else None

        if req.stream:
            async def _event_gen() -> AsyncIterator[str]:
                parser = make_parser(bridge.model_arch, reasoning_effort=req.reasoning_effort)
                seed = _parser_seed_prefix(bridge.model_arch)
                if seed:
                    parser.feed(seed)
                tool_idx = 0
                finish_reason = "stop"
                sent_role = False

                async for nc in bridge.stream_generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    min_p=req.min_p,
                    presence_penalty=req.presence_penalty,
                    stop=stop,
                    return_progress=req.return_progress,
                    reasoning_effort=req.reasoning_effort,
                    conversation_key=conv_key,
                ):
                    if req.return_progress and nc.prompt_processed is not None:
                        yield _sse_event(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [],
                                "progress": {
                                    "prompt_processed": nc.prompt_processed,
                                    "prompt_total": nc.prompt_total or prompt_tokens,
                                },
                            }
                        )
                    if nc.text:
                        for ev in parser.feed(nc.text):
                            delta: dict[str, Any] = {}
                            if not sent_role:
                                delta["role"] = "assistant"
                                sent_role = True
                            if ev.kind == "reasoning":
                                delta["reasoning_content"] = ev.text
                            elif ev.kind == "content":
                                delta["content"] = ev.text
                            elif ev.kind == "tool_call" and ev.tool_call is not None:
                                delta["tool_calls"] = [
                                    ev.tool_call.to_openai_dict(index=tool_idx)
                                ]
                                tool_idx += 1
                                finish_reason = "tool_calls"
                            yield _sse_event(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [
                                        {"index": 0, "delta": delta, "finish_reason": None}
                                    ],
                                }
                            )
                    if nc.finish_reason:
                        finish_reason = (
                            "tool_calls" if tool_idx > 0 else nc.finish_reason
                        )

                for ev in parser.finish():
                    delta = {}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    if ev.kind == "reasoning":
                        delta["reasoning_content"] = ev.text
                    elif ev.kind == "content":
                        delta["content"] = ev.text
                    elif ev.kind == "tool_call" and ev.tool_call is not None:
                        delta["tool_calls"] = [
                            ev.tool_call.to_openai_dict(index=tool_idx)
                        ]
                        tool_idx += 1
                        finish_reason = "tool_calls"
                    yield _sse_event(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {"index": 0, "delta": delta, "finish_reason": None}
                            ],
                        }
                    )

                yield _sse_event(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": finish_reason}
                        ],
                    }
                )
                yield "data: [DONE]\n\n"

            return StreamingResponse(_event_gen(), media_type="text/event-stream")

        # Non-streaming
        parser = make_parser(bridge.model_arch, reasoning_effort=req.reasoning_effort)
        seed = _parser_seed_prefix(bridge.model_arch)
        if seed:
            parser.feed(seed)
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[ParsedToolCall] = []
        finish_reason = "stop"
        comp_tokens = 0
        async for nc in bridge.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            presence_penalty=req.presence_penalty,
            stop=stop,
            return_progress=req.return_progress,
            reasoning_effort=req.reasoning_effort,
            conversation_key=conv_key,
        ):
            if nc.text:
                comp_tokens += 1
                for ev in parser.feed(nc.text):
                    _append_event(ev, reasoning_parts, content_parts, tool_calls)
            if nc.completion_tokens is not None:
                comp_tokens = nc.completion_tokens
            if nc.finish_reason:
                finish_reason = nc.finish_reason
        for ev in parser.finish():
            _append_event(ev, reasoning_parts, content_parts, tool_calls)
        if tool_calls:
            finish_reason = "tool_calls"
        reasoning_txt = "".join(reasoning_parts)
        content_txt = "".join(content_parts)
        comp_tokens = comp_tokens or bridge.count_tokens(content_txt)

        message: dict[str, Any] = {
            "role": "assistant",
            "content": content_txt if (content_txt or not tool_calls) else None,
        }
        if reasoning_txt:
            message["reasoning_content"] = reasoning_txt
        if tool_calls:
            message["tool_calls"] = [tc.to_openai_dict() for tc in tool_calls]

        return JSONResponse(
            content={
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                },
            }
        )

    # ---- OpenAI Legacy Completions ----
    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> Response:
        _check_not_paused()
        model_name = req.model or bridge.model_id
        prompt_text = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
        stop = _normalize_stop(req.stop)
        prompt_tokens = bridge.count_tokens(prompt_text)
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if req.stream:
            async def _gen() -> AsyncIterator[str]:
                finish_reason = "stop"
                async for nc in bridge.stream_generate(
                    prompt_text,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    min_p=req.min_p,
                    presence_penalty=req.presence_penalty,
                    stop=stop,
                    return_progress=req.return_progress,
                ):
                    if nc.text:
                        yield _sse_event(
                            {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [
                                    {"index": 0, "text": nc.text, "finish_reason": None}
                                ],
                            }
                        )
                    if nc.finish_reason:
                        finish_reason = nc.finish_reason
                yield _sse_event(
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                    }
                )
                yield "data: [DONE]\n\n"

            return StreamingResponse(_gen(), media_type="text/event-stream")

        chunks: list[str] = []
        finish_reason = "stop"
        comp_tokens = 0
        async for nc in bridge.stream_generate(
            prompt_text,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            presence_penalty=req.presence_penalty,
            stop=stop,
            return_progress=req.return_progress,
        ):
            if nc.text:
                chunks.append(nc.text)
                comp_tokens += 1
            if nc.finish_reason:
                finish_reason = nc.finish_reason
        out_text = "".join(chunks)
        return JSONResponse(
            content={
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": out_text, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens or bridge.count_tokens(out_text),
                    "total_tokens": prompt_tokens + (comp_tokens or bridge.count_tokens(out_text)),
                },
            }
        )

    # ---- OpenAI Responses API ----
    @app.post("/v1/responses")
    async def responses_api(
        req: ResponsesRequest,
        request: Request,
        x_session_conversations: Optional[str] = Header(default=None),
    ) -> Response:
        _check_not_paused()
        model_name = req.model or bridge.model_id
        messages: list[dict[str, Any]] = []
        if req.previous_response_id:
            prev = bridge.get_response(req.previous_response_id)
            if prev is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"previous_response_id {req.previous_response_id!r} not found.",
                )
            messages.extend(prev.messages)
            if prev.output_text:
                messages.append({"role": "assistant", "content": prev.output_text})

        if isinstance(req.input, str):
            messages.append({"role": "user", "content": req.input})
        else:
            for item in req.input:
                if isinstance(item, dict):
                    role = item.get("role", "user")
                    content = item.get("content", item.get("text", ""))
                    messages.append({"role": role, "content": content})

        effort = (req.reasoning or {}).get("effort") if isinstance(req.reasoning, dict) else None
        prompt = _render_chat_prompt(
            bridge.model_arch,
            messages,
            system=req.instructions,
            tools=req.tools,
            reasoning_effort=effort,
        )
        prompt_tokens = bridge.count_tokens(prompt)
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        conv_key = (
            _derive_conversation_key(request, messages, body_hint=req.previous_response_id)
            if x_session_conversations == "1"
            else None
        )

        if req.stream:
            async def _gen() -> AsyncIterator[str]:
                parser = make_parser(bridge.model_arch, reasoning_effort=effort)
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                tool_calls: list[ParsedToolCall] = []

                yield _sse_event(
                    {
                        "type": "response.created",
                        "response": {
                            "id": resp_id,
                            "object": "response",
                            "created_at": created,
                            "status": "in_progress",
                            "model": model_name,
                            "output": [],
                        },
                    },
                    event="response.created",
                )
                async for nc in bridge.stream_generate(
                    prompt,
                    max_tokens=req.max_output_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    return_progress=req.return_progress,
                    reasoning_effort=effort,
                    conversation_key=conv_key,
                ):
                    if nc.text:
                        for ev in parser.feed(nc.text):
                            _append_event(ev, reasoning_parts, content_parts, tool_calls)
                            if ev.kind == "content":
                                yield _sse_event(
                                    {
                                        "type": "response.output_text.delta",
                                        "response_id": resp_id,
                                        "item_id": msg_id,
                                        "delta": ev.text,
                                    },
                                    event="response.output_text.delta",
                                )
                            elif ev.kind == "reasoning":
                                yield _sse_event(
                                    {
                                        "type": "response.reasoning_summary_text.delta",
                                        "response_id": resp_id,
                                        "delta": ev.text,
                                    },
                                    event="response.reasoning_summary_text.delta",
                                )
                for ev in parser.finish():
                    _append_event(ev, reasoning_parts, content_parts, tool_calls)
                    if ev.kind == "content":
                        yield _sse_event(
                            {
                                "type": "response.output_text.delta",
                                "response_id": resp_id,
                                "item_id": msg_id,
                                "delta": ev.text,
                            },
                            event="response.output_text.delta",
                        )

                out_text = "".join(content_parts)
                reas_text = "".join(reasoning_parts)
                if req.store:
                    bridge.store_response(
                        _ResponseRecord(
                            response_id=resp_id,
                            created_at=created,
                            model=model_name,
                            messages=messages,
                            output_text=out_text,
                            reasoning_text=reas_text,
                            tool_calls=tool_calls,
                        )
                    )
                output_items = _build_responses_output_items(msg_id, out_text, reas_text, tool_calls)
                yield _sse_event(
                    {
                        "type": "response.completed",
                        "response": {
                            "id": resp_id,
                            "object": "response",
                            "created_at": created,
                            "status": "completed",
                            "model": model_name,
                            "previous_response_id": req.previous_response_id,
                            "output": output_items,
                            "output_text": out_text,
                            "usage": {
                                "input_tokens": prompt_tokens,
                                "output_tokens": bridge.count_tokens(out_text),
                                "total_tokens": prompt_tokens + bridge.count_tokens(out_text),
                            },
                        },
                    },
                    event="response.completed",
                )

            return StreamingResponse(_gen(), media_type="text/event-stream")

        parser = make_parser(bridge.model_arch, reasoning_effort=effort)
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[ParsedToolCall] = []
        comp_tokens = 0
        async for nc in bridge.stream_generate(
            prompt,
            max_tokens=req.max_output_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            return_progress=req.return_progress,
            reasoning_effort=effort,
            conversation_key=conv_key,
        ):
            if nc.text:
                comp_tokens += 1
                for ev in parser.feed(nc.text):
                    _append_event(ev, reasoning_parts, content_parts, tool_calls)
        for ev in parser.finish():
            _append_event(ev, reasoning_parts, content_parts, tool_calls)

        out_text = "".join(content_parts)
        reas_text = "".join(reasoning_parts)
        if req.store:
            bridge.store_response(
                _ResponseRecord(
                    response_id=resp_id,
                    created_at=created,
                    model=model_name,
                    messages=messages,
                    output_text=out_text,
                    reasoning_text=reas_text,
                    tool_calls=tool_calls,
                )
            )
        output_items = _build_responses_output_items(msg_id, out_text, reas_text, tool_calls)
        out_tok_count = comp_tokens or bridge.count_tokens(out_text)
        return JSONResponse(
            content={
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": "completed",
                "model": model_name,
                "previous_response_id": req.previous_response_id,
                "output": output_items,
                "output_text": out_text,
                "usage": {
                    "input_tokens": prompt_tokens,
                    "output_tokens": out_tok_count,
                    "total_tokens": prompt_tokens + out_tok_count,
                },
            }
        )

    # ---- Anthropic Messages API (Claude Code compatible) ----
    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(req: AnthropicCountTokensRequest) -> dict[str, Any]:
        sys_text = _flatten_content(req.system)
        prompt = _render_chat_prompt(
            bridge.model_arch,
            req.messages,
            system=sys_text or None,
            tools=req.tools,
        )
        return {"input_tokens": bridge.count_tokens(prompt)}

    @app.post("/v1/messages")
    async def anthropic_messages(
        req: AnthropicMessagesRequest,
        request: Request,
        x_session_conversations: Optional[str] = Header(default=None),
    ) -> Response:
        _check_not_paused()
        model_name = req.model or bridge.model_id
        sys_text = _flatten_content(req.system)
        prompt = _render_chat_prompt(
            bridge.model_arch,
            req.messages,
            system=sys_text or None,
            tools=req.tools,
        )
        input_tokens = bridge.count_tokens(prompt)
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        serialize = x_session_conversations == "1"
        user_hint = (req.metadata or {}).get("user_id") if isinstance(req.metadata, dict) else None
        conv_key = (
            _derive_conversation_key(request, req.messages, body_hint=user_hint)
            if serialize
            else None
        )

        if req.stream:
            async def _gen() -> AsyncIterator[str]:
                parser = make_parser(bridge.model_arch)
                block_idx = -1
                open_block_type: str | None = None
                stop_reason = "end_turn"
                out_tokens = 0

                def _close_block() -> list[str]:
                    nonlocal open_block_type
                    if open_block_type is None:
                        return []
                    out = [
                        _sse_event(
                            {"type": "content_block_stop", "index": block_idx},
                            event="content_block_stop",
                        )
                    ]
                    open_block_type = None
                    return out

                def _emit_event(ev: ParseEvent) -> list[str]:
                    nonlocal block_idx, open_block_type, stop_reason
                    frames: list[str] = []
                    if ev.kind == "reasoning":
                        if open_block_type != "thinking":
                            frames.extend(_close_block())
                            block_idx += 1
                            open_block_type = "thinking"
                            frames.append(
                                _sse_event(
                                    {
                                        "type": "content_block_start",
                                        "index": block_idx,
                                        "content_block": {"type": "thinking", "thinking": ""},
                                    },
                                    event="content_block_start",
                                )
                            )
                        frames.append(
                            _sse_event(
                                {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {"type": "thinking_delta", "thinking": ev.text},
                                },
                                event="content_block_delta",
                            )
                        )
                    elif ev.kind == "content":
                        if open_block_type != "text":
                            frames.extend(_close_block())
                            block_idx += 1
                            open_block_type = "text"
                            frames.append(
                                _sse_event(
                                    {
                                        "type": "content_block_start",
                                        "index": block_idx,
                                        "content_block": {"type": "text", "text": ""},
                                    },
                                    event="content_block_start",
                                )
                            )
                        frames.append(
                            _sse_event(
                                {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {"type": "text_delta", "text": ev.text},
                                },
                                event="content_block_delta",
                            )
                        )
                    elif ev.kind == "tool_call" and ev.tool_call is not None:
                        frames.extend(_close_block())
                        block_idx += 1
                        stop_reason = "tool_use"
                        frames.append(
                            _sse_event(
                                {
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": ev.tool_call.id,
                                        "name": ev.tool_call.name,
                                        "input": {},
                                    },
                                },
                                event="content_block_start",
                            )
                        )
                        frames.append(
                            _sse_event(
                                {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": ev.tool_call.arguments_json,
                                    },
                                },
                                event="content_block_delta",
                            )
                        )
                        frames.append(
                            _sse_event(
                                {"type": "content_block_stop", "index": block_idx},
                                event="content_block_stop",
                            )
                        )
                        open_block_type = None
                    return frames

                yield _sse_event(
                    {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": model_name,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                        },
                    },
                    event="message_start",
                )
                async for nc in bridge.stream_generate(
                    prompt,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    stop=req.stop_sequences,
                    conversation_key=conv_key,
                ):
                    if nc.text:
                        out_tokens += 1
                        for ev in parser.feed(nc.text):
                            for frame in _emit_event(ev):
                                yield frame
                for ev in parser.finish():
                    for frame in _emit_event(ev):
                        yield frame
                for frame in _close_block():
                    yield frame
                yield _sse_event(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                        "usage": {"output_tokens": out_tokens},
                    },
                    event="message_delta",
                )
                yield _sse_event({"type": "message_stop"}, event="message_stop")

            return StreamingResponse(_gen(), media_type="text/event-stream")

        # Non-streaming Anthropic response
        parser = make_parser(bridge.model_arch)
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[ParsedToolCall] = []
        out_tokens = 0
        async for nc in bridge.stream_generate(
            prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            stop=req.stop_sequences,
            conversation_key=conv_key,
        ):
            if nc.text:
                out_tokens += 1
                for ev in parser.feed(nc.text):
                    _append_event(ev, reasoning_parts, content_parts, tool_calls)
        for ev in parser.finish():
            _append_event(ev, reasoning_parts, content_parts, tool_calls)

        blocks: list[dict[str, Any]] = []
        if reasoning_parts:
            blocks.append({"type": "thinking", "thinking": "".join(reasoning_parts)})
        if content_parts:
            blocks.append({"type": "text", "text": "".join(content_parts)})
        for tc in tool_calls:
            blocks.append(tc.to_anthropic_dict())
        stop_reason = "tool_use" if tool_calls else "end_turn"

        return JSONResponse(
            content={
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": out_tokens,
                },
            }
        )

    return app


def _append_event(
    ev: ParseEvent,
    reasoning_parts: list[str],
    content_parts: list[str],
    tool_calls: list[ParsedToolCall],
) -> None:
    if ev.kind == "reasoning":
        reasoning_parts.append(ev.text)
    elif ev.kind == "content":
        content_parts.append(ev.text)
    elif ev.kind == "tool_call" and ev.tool_call is not None:
        tool_calls.append(ev.tool_call)


def _build_responses_output_items(
    msg_id: str,
    out_text: str,
    reas_text: str,
    tool_calls: list[ParsedToolCall],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if reas_text:
        items.append(
            {
                "type": "reasoning",
                "id": f"rs_{uuid.uuid4().hex[:10]}",
                "summary": [{"type": "summary_text", "text": reas_text}],
            }
        )
    if out_text or not tool_calls:
        items.append(
            {
                "type": "message",
                "id": msg_id,
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": out_text, "annotations": []}],
            }
        )
    for tc in tool_calls:
        items.append(
            {
                "type": "function_call",
                "id": f"fc_{uuid.uuid4().hex[:10]}",
                "call_id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments_json,
                "status": "completed",
            }
        )
    return items
