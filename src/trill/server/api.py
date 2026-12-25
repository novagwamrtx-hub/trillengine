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
import contextlib
import hashlib
import inspect
import json
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, AsyncIterator, Coroutine, Iterable, Optional, Protocol

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from trill import __version__
from trill.server.chat_format import (
    ChatFormat,
    ChatFormatError,
    ChatPrompt,
    assistant_message,
    flat_tools,
    from_anthropic,
    from_openai,
    from_responses,
    nearest_effort,
    to_schema,
    to_tools,
)
from trill.server.dashboard import get_dashboard_html
from trill.server.parsers import (
    ParsedToolCall,
    ParseEvent,
    StreamParser,
    make_parser,
)
from trill.server.training_jobs import SUPPORTED_TRAINING_TASKS, TrainingControlPlane
from trill.weights.lora_registry import AdapterRegistry

HBM_USABLE_DEFAULT_BYTES = int(31.25 * (1024**3))
# For requests that set no limit. Thinking alone can take thousands of tokens; the engine stops at its context anyway.
DEFAULT_OUTPUT_TOKENS = 32768
SSE_HEARTBEAT_S = 15.0
DISCONNECT_POLL_S = 1.0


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
    cached_tokens: int | None = None  # prompt tokens reused from an earlier request
    stop_sequence: str | None = None  # the requested stop string that ended the reply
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
            cached_tokens=item.get("cached_tokens"),
            stop_sequence=item.get("stop_sequence"),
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
        cached_tokens=getattr(item, "prefix_hit_tokens", None),
        done=bool(getattr(item, "done", False)),
    )


def _approx_token_count(text: str) -> int:
    """Fast fallback token estimator (~4 chars/token) when no tokenizer is attached."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class _ResponseRecord:
    """A conversation that a later request can continue with `previous_response_id`."""

    response_id: str
    created_at: int
    model: str
    messages: list[dict[str, Any]]  # up to and including the reply, without the request's `instructions`


class EngineBridge:
    """Decouples async FastAPI request handlers from the synchronous JAX/TPU engine thread."""

    def __init__(
        self,
        engine: Any,
        *,
        max_workers: int = 1,
        max_stored_responses: int = 512,
        max_conv_locks: int = 1024,
        max_adapters: int = 16,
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
        self._conv_locks: OrderedDict[str, threading.Lock] = OrderedDict()
        self._max_conv_locks = max(16, int(max_conv_locks))
        self._responses: OrderedDict[str, _ResponseRecord] = OrderedDict()
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_stored_responses = max_stored_responses
        self.adapter_registry: AdapterRegistry = getattr(
            engine, "adapter_registry", None
        ) or AdapterRegistry(max_adapters=max_adapters)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

    def get_conversation_lock(self, key: str) -> threading.Lock:
        with self._state_lock:
            lock = self._conv_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._conv_locks[key] = lock
                while len(self._conv_locks) > self._max_conv_locks:
                    # Only evict unlocked oldest entries
                    evict_k = next(
                        (k for k, lk in self._conv_locks.items() if k != key and not lk.locked()),
                        None,
                    )
                    if evict_k is None:
                        break
                    self._conv_locks.pop(evict_k, None)
            else:
                self._conv_locks.move_to_end(key)
            return lock

    def store_response(self, record: _ResponseRecord) -> None:
        with self._state_lock:
            self._responses[record.response_id] = record
            self._responses.move_to_end(record.response_id)
            while len(self._responses) > self._max_stored_responses:
                self._responses.popitem(last=False)

    def store_items(self, items: Iterable[dict[str, Any]]) -> None:
        """Remember output items, which later requests may refer to by id."""
        with self._state_lock:
            for item in items:
                self._items[item["id"]] = item
            while len(self._items) > 16 * self._max_stored_responses:
                self._items.popitem(last=False)

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        with self._state_lock:
            return self._items.get(item_id)

    def get_response(self, response_id: str) -> _ResponseRecord | None:
        with self._state_lock:
            return self._responses.get(response_id)

    def list_adapters(self) -> list[dict[str, Any]]:
        fn = getattr(self.engine, "list_adapters", None)
        if callable(fn):
            try:
                return list(fn())
            except Exception:
                pass
        return [s.to_dict() for s in self.adapter_registry.list()]

    def load_adapter(
        self,
        name: str,
        path: str,
        *,
        alpha: float | None = None,
        use_rslora: bool | None = None,
        weight_scale: float = 1.0,
        merge: bool = False,
        replace: bool = True,
    ) -> dict[str, Any]:
        fn = getattr(self.engine, "load_adapter", None)
        if callable(fn):
            return dict(
                fn(
                    name,
                    path,
                    alpha=alpha,
                    use_rslora=use_rslora,
                    weight_scale=weight_scale,
                    merge=merge,
                    replace=replace,
                )
            )
        self._require_adapters()
        spec = self.adapter_registry.load(
            name,
            path,
            alpha=alpha,
            use_rslora=use_rslora,
            weight_scale=weight_scale,
            replace=replace,
        )
        return spec.to_dict()

    def unload_adapter(self, name: str) -> bool:
        fn = getattr(self.engine, "unload_adapter", None)
        if callable(fn):
            return bool(fn(name))
        return bool(self.adapter_registry.unload(name, params=getattr(self.engine, "params", None)))

    def activate_adapter(self, name: str | None) -> dict[str, Any]:
        fn = getattr(self.engine, "activate_adapter", None)
        if callable(fn):
            return dict(fn(name))
        self._require_adapters()
        if name is None:
            params = getattr(self.engine, "params", None)
            restored = self.adapter_registry.unmerge_from_params(params) if params is not None else 0
            return {"active_adapter": None, "restored_modules": restored}
        if not self.adapter_registry.has(name):
            raise KeyError(f"Adapter {name!r} is not loaded")
        params = getattr(self.engine, "params", None)
        if params is not None:
            matched = self.adapter_registry.merge_into_params(params, name)
            return {"active_adapter": name, "merged_modules": matched}
        return {"active_adapter": name, "merged_modules": 0}

    def _require_adapters(self) -> None:
        if not getattr(self.engine, "supports_adapters", True):
            raise ValueError("This engine cannot apply adapters. Serve without --turbo, or merge the adapter into the checkpoint first.")

    def adapter_problem(self, name: str) -> str | None:
        """Why a request cannot use this adapter right now, or None if it can."""
        per_request = getattr(self.engine, "generate_stream", None)
        if callable(per_request) and "adapter" in inspect.signature(per_request).parameters:
            return None  # the engine picks the adapter for each request
        registry = getattr(self.engine, "adapter_registry", self.adapter_registry)
        if registry.active_adapter == name:
            return None
        # Running requests share the weights, so one request cannot change them for itself.
        return f"Adapter {name!r} is loaded but not active. Activate it first: POST /v1/adapters/{name}/activate"

    def has_adapter(self, name: str) -> bool:
        if self.adapter_registry.has(name):
            return True
        return any(a.get("name") == name for a in self.list_adapters())

    def count_tokens(self, text: str | list[int]) -> int:
        if not isinstance(text, str):
            return len(text)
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
        prompt: str | list[int],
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
        cancelled = threading.Event()  # set when the client is gone

        with self._state_lock:
            self.queued_requests += 1
            self.total_requests += 1

        def _chunks() -> Iterable[NormalizedChunk]:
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
                from trill.runtime.turbo_serve import StopStreamBuffer

                sp = SamplingParams(  # clients write "off" as 0, -1 or 1, depending on their habits
                    temperature=max(0.0, float(temperature)),
                    top_p=min(1.0, max(1e-6, float(top_p))),
                    top_k=max(0, int(top_k)),
                    min_p=min(1.0, max(0.0, float(min_p))),
                    presence_penalty=float(presence_penalty),
                    max_tokens=max(1, int(max_tokens)),
                    seed=kwargs.get("seed"),
                )
                stops = StopStreamBuffer(stop)
                ids = list(encode_fn(prompt) if isinstance(prompt, str) else prompt)
                with contextlib.closing(gen_sync(ids, sp)) as stream:
                    for raw_item in stream:
                        nc = _normalize_engine_chunk(raw_item)
                        nc.text = stops.push(nc.text)
                        if stops.stopped:
                            nc.finish_reason, nc.stop_sequence, nc.done = "stop", stops.matched, True
                        elif nc.finish_reason:
                            nc.text += stops.flush()
                        yield nc
                        if nc.done:
                            return
            elif callable(getattr(self.engine, "generate_stream", None)):
                if getattr(self.engine, "supports_cancel", False):
                    kwargs["cancelled"] = cancelled.is_set
                stream = self.engine.generate_stream(prompt, **kwargs)
                try:
                    for raw_item in stream:
                        yield _normalize_engine_chunk(raw_item)
                finally:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        close()
            else:
                yield _normalize_engine_chunk(self.engine.generate(prompt, **kwargs))

        def _worker() -> None:
            t_start = time.perf_counter()
            t_first_tok: float | None = None
            n_tokens = n_chunks = 0
            started = False
            if conv_lock is not None:
                conv_lock.acquire()
            try:
                with self._state_lock:
                    self.queued_requests = max(0, self.queued_requests - 1)
                    self.active_requests += 1
                    started = True
                done = False
                if not cancelled.is_set():
                    with contextlib.closing(_chunks()) as chunks:
                        for nc in chunks:
                            if nc.text:
                                n_chunks += 1
                                t_first_tok = t_first_tok or time.perf_counter()
                            n_tokens = max(n_tokens, nc.completion_tokens or 0)
                            loop.call_soon_threadsafe(queue.put_nowait, nc)
                            done = nc.done
                            if done or cancelled.is_set():
                                break
                if not done:
                    loop.call_soon_threadsafe(queue.put_nowait, NormalizedChunk(done=True))
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait, NormalizedChunk(error=str(exc) or type(exc).__name__, done=True)
                )
            finally:
                if conv_lock is not None:
                    conv_lock.release()
                t_end = time.perf_counter()
                generated = n_tokens or n_chunks  # engines that do not report tokens send one per chunk
                prompt_toks = self.count_tokens(prompt)
                with self._state_lock:
                    if started:
                        self.active_requests = max(0, self.active_requests - 1)
                    else:
                        self.queued_requests = max(0, self.queued_requests - 1)
                    self.total_generated_tokens += generated
                    if t_first_tok is not None and t_end > t_first_tok and generated > 0:
                        self.last_decode_tok_s = generated / max(1e-6, t_end - t_first_tok)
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
            cancelled.set()
            await asyncio.shield(future)


# ---------------------------------------------------------------------------
# Request Helpers
# ---------------------------------------------------------------------------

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


def _engine_options(req: BaseModel) -> dict[str, Any] | None:
    """Per-request options that only some engines understand."""
    given = {name: getattr(req, name, None) for name in ("adapter", "seed")}
    return {k: v for k, v in given.items() if v not in (None, "")} or None


def _usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int | None) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return usage


def _anthropic_usage(prompt_tokens: int, output_tokens: int, cached: int | None) -> dict[str, Any]:
    """Anthropic counts reused prompt tokens apart from `input_tokens`; clients add them up to track the context."""
    reused = min(cached or 0, max(0, prompt_tokens - 1))
    return {
        "input_tokens": prompt_tokens - reused,
        "cache_read_input_tokens": reused,
        "cache_creation_input_tokens": 0,
        "output_tokens": output_tokens,
    }


class ContextLengthError(Exception):
    """The prompt alone does not fit the model's context."""


def _error_body(message: str, *, kind: str, code: str | None = None) -> dict[str, Any]:
    """One body that both OpenAI (`error.message`, `error.code`) and Anthropic (`type: error`) clients read."""
    return {"type": "error", "error": {"type": kind, "message": message, "code": code}}


async def _while_connected(request: Request, work: Coroutine[Any, Any, JSONResponse]) -> JSONResponse:
    """Produce a whole reply, but stop when the client hangs up: nobody would read it, and others wait for the device."""
    task = asyncio.ensure_future(work)
    try:
        while not (await asyncio.wait({task}, timeout=DISCONNECT_POLL_S))[0]:
            if await request.is_disconnected():
                return JSONResponse(status_code=499, content=_error_body("The client closed the connection.", kind="api_error"))
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.wait({task})


async def _event_stream(events: AsyncIterator[str]) -> AsyncIterator[str]:
    """What goes over the wire of a streamed reply.

    Once streaming has begun the status code is gone, so a failure must arrive as an event, not as a cut line. And
    while a long prompt is read nothing is sent for minutes; proxies and tunnels then close the connection, unless
    they see a comment line now and then.
    """
    step: Optional[asyncio.Future[str]] = None
    try:
        while True:
            step = asyncio.ensure_future(events.__anext__())
            while not (await asyncio.wait({step}, timeout=SSE_HEARTBEAT_S))[0]:
                yield ": keep-alive\n\n"
            try:
                yield step.result()
            except StopAsyncIteration:
                return
    except RuntimeError as exc:
        yield _sse_event(_error_body(str(exc), kind="api_error"), event="error")
    finally:
        if step is not None and not step.done():  # the client left: stop the engine too
            step.cancel()
            await asyncio.wait({step})
        await events.aclose()


def _sse_event(data: Any, *, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"{prefix}data: {payload}\n\n"


# ---------------------------------------------------------------------------
# Pydantic Request Schemas (OpenAPI 3.1)
# ---------------------------------------------------------------------------

class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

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
    seed: Optional[int] = None
    stream_options: Optional[dict[str, Any]] = None
    response_format: Optional[dict[str, Any]] = None
    chat_template_kwargs: Optional[dict[str, Any]] = None  # how vLLM and SGLang clients switch thinking off
    adapter: Optional[str] = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    model: Optional[str] = None
    prompt: str | list[int] | list[str] | list[list[int]]
    stream: bool = False
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[str | list[str]] = None
    return_progress: bool = False
    seed: Optional[int] = None
    adapter: Optional[str] = None


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    model: Optional[str] = None
    input: str | list[dict[str, Any]]
    instructions: Optional[str] = None
    previous_response_id: Optional[str] = None
    store: bool = True
    stream: bool = False
    max_output_tokens: Optional[int] = None
    temperature: float = 0.7
    top_p: float = 0.95
    tools: Optional[list[dict[str, Any]]] = None
    reasoning: Optional[dict[str, Any]] = None
    text: Optional[dict[str, Any]] = None
    return_progress: bool = False
    adapter: Optional[str] = None


class AnthropicMessagesRequest(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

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
    output_config: Optional[dict[str, Any]] = None
    metadata: Optional[dict[str, Any]] = None
    adapter: Optional[str] = None


class AdapterLoadRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    path: str
    alpha: Optional[float] = None
    use_rslora: Optional[bool] = None
    weight_scale: float = 1.0
    merge: bool = False
    replace: bool = True


class TrainingJobRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    task: str
    config: dict[str, Any] = Field(default_factory=dict)
    job_id: Optional[str] = None
    run_async: bool = True


class AnthropicCountTokensRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    system: Optional[str | list[dict[str, Any]]] = None
    tools: Optional[list[dict[str, Any]]] = None
    thinking: Optional[dict[str, Any]] = None
    output_config: Optional[dict[str, Any]] = None


class PauseRequest(BaseModel):
    unload: bool = False


class AutoPilotPlanRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    task: str = "inference"
    model_params_b: float = 30.0
    active_params_b: Optional[float] = None
    context_len: int = 8192
    prefill_len: Optional[int] = None
    batch_size: int = 1
    quant_mode: str = "w4a8"
    kv_dtype: str = "int8"
    use_turbo_kv: bool = True
    turbo_kv_mode: str = "int4_wh"
    use_adaptive_spec: bool = True
    spec_accept_rate: float = 0.72
    objective: str = "max_roi_per_cu"
    lora_rank: int = 16
    optimizer: str = "auto"
    galore_rank: int = 128
    remat: bool = True
    grpo_group_size: int = 8
    grpo_gen_tokens: int = 256
    grad_accum_steps: int = 4
    target_tokens: Optional[float] = None
    candidate_targets: Optional[list[str]] = None
    include_local: bool = False
    allow_host_offload: bool = True
    max_units: Optional[float] = None
    min_reserve_units: float = 0.0
    cu_balance: Optional[float] = None
    availability_priors: Optional[dict[str, float]] = None
    heatmaps: Optional[dict[str, list[list[float]]]] = None
    weekday: Optional[int] = None
    hour: Optional[int] = None
    use_thompson_sampling: bool = False
    seed: Optional[int] = None


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------

def create_app(
    engine: Any,
    *,
    cors_origins: list[str] | None = None,
    max_workers: int | None = None,
    training_control_plane: TrainingControlPlane | None = None,
    max_adapters: int = 16,
) -> FastAPI:
    """Create the TrillEngine OpenAPI 3.1 FastAPI application.

    `max_workers` defaults to the number of requests the engine says it can run at once (`max_concurrency`).
    """
    workers = max_workers if max_workers is not None else int(getattr(engine, "max_concurrency", 1) or 1)
    bridge = EngineBridge(engine, max_workers=workers, max_adapters=max_adapters)
    training_cp = training_control_plane or TrainingControlPlane()

    app = FastAPI(
        title="TrillEngine API",
        version=__version__,
        description=(
            "TPU v6e-1 (Trillium) inference & training server synthesizing Project Maya, "
            "Basalt, and vLLM-TPU. OpenAI, Responses, and Anthropic compatible."
        ),
    )
    app.openapi_version = "3.1.0"
    app.state.bridge = bridge
    chat = ChatFormat(bridge.model_arch, tokenizer=getattr(engine, "tokenizer", None), model_dir=getattr(engine, "model_dir", None))
    app.state.training = training_cp

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ContextLengthError)
    async def _context_length(_: Request, exc: ContextLengthError) -> JSONResponse:
        return JSONResponse(status_code=400, content=_error_body(str(exc), kind="invalid_request_error", code="context_length_exceeded"))

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default reply quotes the offending input, and fails if that is NaN.
        problems = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
        summary = "; ".join(f"{'.'.join(map(str, p['loc'][1:]))}: {p['msg']}" for p in problems)
        return JSONResponse(status_code=422, content={**_error_body(summary, kind="invalid_request_error"), "detail": problems})

    @app.exception_handler(ChatFormatError)
    async def _bad_chat(_: Request, exc: ChatFormatError) -> JSONResponse:
        return JSONResponse(status_code=400, content=_error_body(str(exc), kind="invalid_request_error"))

    def _reply_parser(prompt: ChatPrompt, tools: list[dict[str, Any]] | None, effort: str | None = None) -> StreamParser:
        parser = make_parser(bridge.model_arch, reasoning_effort=nearest_effort(bridge.model_arch, effort), tools=flat_tools(to_tools(tools)))
        parser.feed(prompt.opening)
        return parser

    def _thinks(req: AnthropicMessagesRequest | AnthropicCountTokensRequest) -> bool:
        """In this API a model only thinks when asked to, and clients that do not ask cannot handle such blocks."""
        return (req.thinking or {}).get("type") in ("enabled", "adaptive")

    def _anthropic_prompt(req: AnthropicMessagesRequest | AnthropicCountTokensRequest) -> ChatPrompt:
        config = req.output_config or {}
        effort = config.get("effort") if _thinks(req) else "off"
        schema = to_schema(config.get("format"))
        return chat.render(from_anthropic(req.system, req.messages), to_tools(req.tools), effort, schema, continue_last=True)

    def _count_prompt(prompt: str | list[int]) -> int:
        """Count tokens and refuse prompts the engine cannot hold. Agents read this error and compact their history."""
        n = bridge.count_tokens(prompt)
        limit = getattr(engine, "max_context", None)
        if isinstance(limit, int) and n >= limit:
            raise ContextLengthError(f"prompt is too long: {n} tokens > {limit - 1} maximum")
        return n

    def _check_adapter(name: str | None) -> None:
        if not name:
            return
        if not bridge.has_adapter(name):
            raise HTTPException(status_code=404, detail=f"Adapter {name!r} is not loaded.")
        problem = bridge.adapter_problem(name)
        if problem:
            raise HTTPException(status_code=400, detail=problem)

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

    # ---- Hardware Profile & Colab Unit Economy Auto-Pilot ----
    @app.get("/v1/hardware")
    async def get_hardware_info(
        override: Optional[str] = None,
        model_params_b: float = 30.0,
        active_params_b: Optional[float] = None,
        context_len: int = 8192,
        batch_size: int = 1,
        quant_mode: str = "w4a8",
    ) -> dict[str, Any]:
        from trill.backends import (
            HARDWARE_PROFILES,
            WorkloadSpec,
            compile_execution_plan,
            detect_hardware,
            get_hardware_profile,
        )

        try:
            if override:
                profile = get_hardware_profile(override)
                detected_via = "override"
            else:
                profile = detect_hardware(allow_subprocess=False)
                detected_via = "auto"
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        workload = WorkloadSpec(
            model_params_b=float(model_params_b),
            active_params_b=float(active_params_b) if active_params_b is not None else None,
            batch_size=max(1, int(batch_size)),
            context_len=max(1, int(context_len)),
            precision=quant_mode,
        )
        plan = compile_execution_plan(workload, profile=profile)
        return {
            "detected_via": detected_via,
            "estimates_mode": "analytical_roofline_modelled",
            "serving_wired": False,
            "status": "module_ready_not_wired_in_engine",
            "profile": profile.to_dict(),
            "execution_plan": plan.to_dict(),
            "available_profiles": list(HARDWARE_PROFILES.keys()),
        }

    @app.post("/v1/autopilot/plan")
    async def autopilot_plan(req: AutoPilotPlanRequest) -> JSONResponse:
        from trill.autopilot import AutoPilotRequest, recommend_best_accelerator

        ap_req = AutoPilotRequest(
            task=req.task,
            model_params_b=req.model_params_b,
            active_params_b=req.active_params_b,
            context_len=req.context_len,
            prefill_len=req.prefill_len,
            batch_size=req.batch_size,
            quant_mode=req.quant_mode,
            kv_dtype=req.kv_dtype,
            use_turbo_kv=req.use_turbo_kv,
            turbo_kv_mode=req.turbo_kv_mode,
            use_adaptive_spec=req.use_adaptive_spec,
            spec_accept_rate=req.spec_accept_rate,
            objective=req.objective,
            lora_rank=req.lora_rank,
            optimizer=req.optimizer,
            galore_rank=req.galore_rank,
            remat=req.remat,
            grpo_group_size=req.grpo_group_size,
            grpo_gen_tokens=req.grpo_gen_tokens,
            grad_accum_steps=req.grad_accum_steps,
            target_tokens=req.target_tokens,
            candidate_targets=tuple(req.candidate_targets) if req.candidate_targets else None,
            include_local=req.include_local,
            allow_host_offload=req.allow_host_offload,
            max_units=req.max_units,
            min_reserve_units=req.min_reserve_units,
            cu_balance=req.cu_balance,
            availability_priors=req.availability_priors,
            heatmaps=req.heatmaps,
            weekday=req.weekday,
            hour=req.hour,
            use_thompson_sampling=req.use_thompson_sampling,
            seed=req.seed,
        )
        try:
            plan = recommend_best_accelerator(ap_req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=plan.to_dict())

    # ---- Runtime LoRA / Adapter Registry & Hot-Swapping ----
    @app.get("/v1/adapters")
    async def list_adapters() -> dict[str, Any]:
        items = bridge.list_adapters()
        return {
            "object": "list",
            "data": items,
            "active_adapter": bridge.adapter_registry.active_adapter,
            "stats": bridge.adapter_registry.stats(),
        }

    @app.post("/v1/adapters/load")
    async def load_adapter(req: AdapterLoadRequest) -> JSONResponse:
        try:
            spec = bridge.load_adapter(
                req.name,
                req.path,
                alpha=req.alpha,
                use_rslora=req.use_rslora,
                weight_scale=req.weight_scale,
                merge=req.merge,
                replace=req.replace,
            )
            return JSONResponse(status_code=200, content={"status": "loaded", "adapter": spec})
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/adapters/{name}/activate")
    async def activate_adapter(name: str) -> dict[str, Any]:
        try:
            target = None if name == "__base__" else name
            return bridge.activate_adapter(target)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/v1/adapters/{name}")
    async def delete_adapter(name: str) -> dict[str, Any]:
        try:
            removed = bridge.unload_adapter(name)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not removed:
            raise HTTPException(status_code=404, detail=f"Adapter {name!r} not found.")
        return {"status": "unloaded", "name": name}

    # ---- Training Job Control Plane ----
    @app.post("/v1/training/jobs")
    async def create_training_job(req: TrainingJobRequest) -> JSONResponse:
        try:
            rec = training_cp.submit_job(
                req.task,
                req.config,
                job_id=req.job_id,
                run_async=req.run_async,
            )
            return JSONResponse(status_code=201, content=rec.to_dict())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/training/jobs")
    async def list_training_jobs() -> dict[str, Any]:
        return {
            "object": "list",
            "data": training_cp.list_jobs(),
            "summary": training_cp.summary(),
            "supported_tasks": list(SUPPORTED_TRAINING_TASKS),
        }

    @app.get("/v1/training/jobs/{job_id}")
    async def get_training_job(job_id: str) -> dict[str, Any]:
        rec = training_cp.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Training job {job_id!r} not found.")
        return rec.to_dict()

    @app.post("/v1/training/jobs/{job_id}/cancel")
    async def cancel_training_job(job_id: str) -> dict[str, Any]:
        res = training_cp.cancel_job(job_id)
        if res is None:
            raise HTTPException(status_code=404, detail=f"Training job {job_id!r} not found.")
        return res

    @app.get("/v1/training/jobs/{job_id}/metrics")
    async def get_training_job_metrics(job_id: str, since_step: int = 0) -> dict[str, Any]:
        res = training_cp.get_metrics(job_id, since_step=since_step)
        if res is None:
            raise HTTPException(status_code=404, detail=f"Training job {job_id!r} not found.")
        return res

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
        max_tokens = req.max_completion_tokens or req.max_tokens or DEFAULT_OUTPUT_TOKENS
        stop = _normalize_stop(req.stop)
        effort = req.reasoning_effort
        if effort is None and (req.chat_template_kwargs or {}).get("enable_thinking") is False:
            effort = "off"
        prompt = chat.render(from_openai(req.messages), to_tools(req.tools), effort, to_schema(req.response_format))
        prompt_tokens = _count_prompt(prompt.payload)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        serialize = x_session_conversations == "1"
        conv_key = _derive_conversation_key(request, req.messages) if serialize else None
        extra_kwargs = _engine_options(req)
        _check_adapter(req.adapter)

        if req.stream:
            async def _event_gen() -> AsyncIterator[str]:
                parser = _reply_parser(prompt, req.tools, effort)
                tool_idx = 0
                finish_reason = "stop"
                sent_role = False
                comp_tokens, cached = 0, None

                async for nc in bridge.stream_generate(
                    prompt.payload,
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
                    extra=extra_kwargs,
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
                    comp_tokens = max(comp_tokens, nc.completion_tokens or 0)
                    cached = nc.cached_tokens if nc.cached_tokens is not None else cached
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
                if (req.stream_options or {}).get("include_usage"):
                    yield _sse_event(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": _usage(prompt_tokens, comp_tokens, cached),
                        }
                    )
                yield "data: [DONE]\n\n"

            return StreamingResponse(_event_stream(_event_gen()), media_type="text/event-stream")

        async def _whole() -> JSONResponse:
            parser = _reply_parser(prompt, req.tools, effort)
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls: list[ParsedToolCall] = []
            finish_reason = "stop"
            comp_tokens = 0
            cached = None
            async for nc in bridge.stream_generate(
                prompt.payload,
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
                extra=extra_kwargs,
            ):
                if nc.text:
                    comp_tokens += 1
                    for ev in parser.feed(nc.text):
                        _append_event(ev, reasoning_parts, content_parts, tool_calls)
                if nc.completion_tokens is not None:
                    comp_tokens = nc.completion_tokens
                cached = nc.cached_tokens if nc.cached_tokens is not None else cached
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
                    "usage": _usage(prompt_tokens, comp_tokens, cached),
                }
            )

        return await _while_connected(request, _whole())

    # ---- OpenAI Legacy Completions ----
    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, request: Request) -> Response:
        _check_not_paused()
        model_name = req.model or bridge.model_id
        prompt_text = req.prompt
        if isinstance(prompt_text, list) and not (prompt_text and isinstance(prompt_text[0], int)):
            if len(prompt_text) != 1:
                raise ChatFormatError(f"Send one prompt per request, not {len(prompt_text)}.")
            prompt_text = prompt_text[0]
        stop = _normalize_stop(req.stop)
        prompt_tokens = _count_prompt(prompt_text)
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        extra_kwargs = _engine_options(req)
        _check_adapter(req.adapter)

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
                    extra=extra_kwargs,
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

            return StreamingResponse(_event_stream(_gen()), media_type="text/event-stream")

        async def _whole() -> JSONResponse:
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
                extra=extra_kwargs,
            ):
                if nc.text:
                    chunks.append(nc.text)
                    comp_tokens += 1
                if nc.completion_tokens is not None:
                    comp_tokens = nc.completion_tokens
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

        return await _while_connected(request, _whole())

    # ---- OpenAI Responses API ----
    @app.post("/v1/responses")
    async def responses_api(
        req: ResponsesRequest,
        request: Request,
        x_session_conversations: Optional[str] = Header(default=None),
    ) -> Response:
        _check_not_paused()
        model_name = req.model or bridge.model_id
        earlier: list[dict[str, Any]] = []
        if req.previous_response_id:
            prev = bridge.get_response(req.previous_response_id)
            if prev is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"previous_response_id {req.previous_response_id!r} not found.",
                )
            earlier = prev.messages
        messages = from_responses(req.input, earlier=earlier, lookup=bridge.get_item)
        namespaces = [str(t["name"]) for t in to_tools(req.tools) or () if t.get("type") == "namespace"]
        # Like the original API, a follow-up brings its own instructions; those of the earlier request are not kept.
        system = [{"role": "system", "content": req.instructions}] if req.instructions else []
        effort = (req.reasoning or {}).get("effort")
        prompt = chat.render([*system, *messages], to_tools(req.tools), effort, to_schema((req.text or {}).get("format")))
        prompt_tokens = _count_prompt(prompt.payload)
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        conv_key = (
            _derive_conversation_key(request, messages, body_hint=req.previous_response_id)
            if x_session_conversations == "1"
            else None
        )
        extra_kwargs = _engine_options(req)
        _check_adapter(req.adapter)

        def _response(status: str, reply: _ResponseItems) -> dict[str, Any]:
            body: dict[str, Any] = {
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": status,
                "model": model_name,
                "previous_response_id": req.previous_response_id,
                "output": reply.items,
                "output_text": reply.text("message"),
                "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
            }
            if status != "in_progress":
                body["usage"] = {
                    "input_tokens": prompt_tokens,
                    "input_tokens_details": {"cached_tokens": reply.cached_tokens},
                    "output_tokens": reply.output_tokens,
                    "total_tokens": prompt_tokens + reply.output_tokens,
                }
            return body

        async def _events() -> AsyncIterator[dict[str, Any]]:
            """The whole reply as Responses events; the last one carries the finished response."""
            reply, parser = _ResponseItems(namespaces), _reply_parser(prompt, req.tools, effort)
            yield {"type": "response.created", "response": _response("in_progress", reply)}
            async for nc in bridge.stream_generate(
                prompt.payload,
                max_tokens=req.max_output_tokens or DEFAULT_OUTPUT_TOKENS,
                temperature=req.temperature,
                top_p=req.top_p,
                return_progress=req.return_progress,
                reasoning_effort=effort,
                conversation_key=conv_key,
                extra=extra_kwargs,
            ):
                reply.count(nc)
                for ev in parser.feed(nc.text):
                    for event in reply.add(ev):
                        yield event
            for ev in parser.finish():
                for event in reply.add(ev):
                    yield event
            for event in reply.close():
                yield event
            if req.store:
                answer = assistant_message(reply.text("message"), reply.text("reasoning"), reply.calls)
                bridge.store_response(_ResponseRecord(resp_id, created, model_name, [*messages, answer]))
                bridge.store_items(reply.items)
            status = "incomplete" if reply.truncated else "completed"
            yield {"type": f"response.{status}", "response": _response(status, reply)}

        if req.stream:
            async def _gen() -> AsyncIterator[str]:
                number = 0
                async for event in _events():
                    yield _sse_event({**event, "sequence_number": number}, event=event["type"])
                    number += 1

            return StreamingResponse(_event_stream(_gen()), media_type="text/event-stream")

        async def _whole() -> JSONResponse:
            async for event in _events():
                pass
            return JSONResponse(content=event["response"])

        return await _while_connected(request, _whole())

    # ---- Anthropic Messages API (Claude Code compatible) ----
    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(req: AnthropicCountTokensRequest) -> dict[str, Any]:
        return {"input_tokens": bridge.count_tokens(_anthropic_prompt(req).payload)}

    @app.post("/v1/messages")
    async def anthropic_messages(
        req: AnthropicMessagesRequest,
        request: Request,
        x_session_conversations: Optional[str] = Header(default=None),
    ) -> Response:
        _check_not_paused()
        model_name = req.model or bridge.model_id
        prompt = _anthropic_prompt(req)
        input_tokens = _count_prompt(prompt.payload)
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        serialize = x_session_conversations == "1"
        user_hint = (req.metadata or {}).get("user_id") if isinstance(req.metadata, dict) else None
        conv_key = (
            _derive_conversation_key(request, req.messages, body_hint=user_hint)
            if serialize
            else None
        )
        extra_kwargs = _engine_options(req)
        _check_adapter(req.adapter)

        if req.stream:
            async def _gen() -> AsyncIterator[str]:
                parser = _reply_parser(prompt, req.tools)
                block_idx = -1
                open_block_type: str | None = None
                stop_reason, stop_sequence = "end_turn", None
                out_tokens = 0
                cached: int | None = None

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
                        if not _thinks(req):
                            return frames
                        if open_block_type != "thinking":
                            frames.extend(_close_block())
                            block_idx += 1
                            open_block_type = "thinking"
                            frames.append(
                                _sse_event(
                                    {
                                        "type": "content_block_start",
                                        "index": block_idx,
                                        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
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
                    prompt.payload,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    stop=req.stop_sequences,
                    conversation_key=conv_key,
                    extra=extra_kwargs,
                ):
                    out_tokens = nc.completion_tokens or out_tokens + bool(nc.text)
                    cached = nc.cached_tokens if nc.cached_tokens is not None else cached
                    if nc.finish_reason == "length":
                        stop_reason = "max_tokens"
                    elif nc.stop_sequence:
                        stop_reason, stop_sequence = "stop_sequence", nc.stop_sequence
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
                        "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence if stop_reason == "stop_sequence" else None},
                        "usage": _anthropic_usage(input_tokens, out_tokens, cached),
                    },
                    event="message_delta",
                )
                yield _sse_event({"type": "message_stop"}, event="message_stop")

            return StreamingResponse(_event_stream(_gen()), media_type="text/event-stream")

        async def _whole() -> JSONResponse:
            parser = _reply_parser(prompt, req.tools)
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls: list[ParsedToolCall] = []
            stop_reason, stop_sequence = "end_turn", None
            out_tokens = 0
            cached = None
            async for nc in bridge.stream_generate(
                prompt.payload,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                stop=req.stop_sequences,
                conversation_key=conv_key,
                extra=extra_kwargs,
            ):
                out_tokens = nc.completion_tokens or out_tokens + bool(nc.text)
                cached = nc.cached_tokens if nc.cached_tokens is not None else cached
                if nc.finish_reason == "length":
                    stop_reason = "max_tokens"
                elif nc.stop_sequence:
                    stop_reason, stop_sequence = "stop_sequence", nc.stop_sequence
                for ev in parser.feed(nc.text):
                    _append_event(ev, reasoning_parts, content_parts, tool_calls)
            for ev in parser.finish():
                _append_event(ev, reasoning_parts, content_parts, tool_calls)

            blocks: list[dict[str, Any]] = []
            if reasoning_parts and _thinks(req):
                blocks.append({"type": "thinking", "thinking": "".join(reasoning_parts), "signature": ""})
            if content_parts:
                blocks.append({"type": "text", "text": "".join(content_parts)})
            for tc in tool_calls:
                blocks.append(tc.to_anthropic_dict())
            stop_reason = "tool_use" if tool_calls else stop_reason

            return JSONResponse(
                content={
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_sequence if stop_reason == "stop_sequence" else None,
                    "usage": _anthropic_usage(input_tokens, out_tokens, cached),
                }
            )

        return await _while_connected(request, _whole())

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


class _ResponseItems:
    """The output items of a Responses reply, and the events that announce them while they grow."""

    def __init__(self, namespaces: Iterable[str] = ()) -> None:
        self.items: list[dict[str, Any]] = []
        self.calls: list[tuple[str, str, str]] = []  # `(id, full name, arguments)` of each tool call
        self._namespaces = tuple(namespaces)
        self.output_tokens = self.cached_tokens = 0
        self.truncated = False
        self._open = False  # may the last item still grow?

    def count(self, nc: NormalizedChunk) -> None:
        self.output_tokens = nc.completion_tokens or self.output_tokens + bool(nc.text)
        self.cached_tokens = nc.cached_tokens or self.cached_tokens
        self.truncated = self.truncated or nc.finish_reason == "length"

    def text(self, kind: str) -> str:
        """All text of the `message` or `reasoning` items."""
        field = "content" if kind == "message" else "summary"
        return "".join(part["text"] for item in self.items if item["type"] == kind for part in item[field])

    def _start(self, item: dict[str, Any]) -> list[dict[str, Any]]:
        events = self.close()
        self.items.append(item)
        self._open = True
        # The item goes on to grow, so the event needs a copy of what it is now.
        return [*events, {"type": "response.output_item.added", "output_index": len(self.items) - 1, "item": json.loads(json.dumps(item))}]

    def _at(self, **fields: Any) -> dict[str, Any]:
        return {"item_id": self.items[-1]["id"], "output_index": len(self.items) - 1, **fields}

    def add(self, ev: ParseEvent) -> list[dict[str, Any]]:
        """Take in what the model produced next and return the events for it."""
        if ev.kind == "tool_call":
            call = ev.tool_call
            if call is None:
                return []
            space = next((n for n in self._namespaces if call.name.startswith(f"{n}.")), None)
            item = {
                "type": "function_call", "id": f"fc_{uuid.uuid4().hex[:10]}", "call_id": call.id,
                "name": call.name.removeprefix(f"{space}.") if space else call.name, "arguments": "", "status": "in_progress",
                **({"namespace": space} if space else {}),
            }
            self.calls.append((call.id, call.name, call.arguments_json))
            events = self._start(item)
            item["arguments"] = call.arguments_json
            events.append({"type": "response.function_call_arguments.delta", **self._at(delta=call.arguments_json)})
            return events + self.close()
        kind = "message" if ev.kind == "content" else "reasoning"
        events = []
        if not self._open or self.items[-1]["type"] != kind:
            if kind == "message":
                part: dict[str, Any] = {"type": "output_text", "text": "", "annotations": []}
                events = self._start({"type": kind, "id": f"msg_{uuid.uuid4().hex[:12]}", "role": "assistant", "status": "in_progress", "content": []})
                self.items[-1]["content"].append(part)
                events.append({"type": "response.content_part.added", **self._at(content_index=0, part=dict(part))})
            else:
                part = {"type": "summary_text", "text": ""}
                events = self._start({"type": kind, "id": f"rs_{uuid.uuid4().hex[:10]}", "summary": []})
                self.items[-1]["summary"].append(part)
                events.append({"type": "response.reasoning_summary_part.added", **self._at(summary_index=0, part=dict(part))})
        item = self.items[-1]
        if kind == "message":
            item["content"][0]["text"] += ev.text
            events.append({"type": "response.output_text.delta", **self._at(content_index=0, delta=ev.text)})
        else:
            item["summary"][0]["text"] += ev.text
            events.append({"type": "response.reasoning_summary_text.delta", **self._at(summary_index=0, delta=ev.text)})
        return events

    def close(self) -> list[dict[str, Any]]:
        """Finish the item that is still growing, if any."""
        if not self._open:
            return []
        self._open = False
        item = self.items[-1]
        if item["type"] == "message":
            part = item["content"][0]
            events = [
                {"type": "response.output_text.done", **self._at(content_index=0, text=part["text"])},
                {"type": "response.content_part.done", **self._at(content_index=0, part=part)},
            ]
        elif item["type"] == "reasoning":
            part = item["summary"][0]
            events = [
                {"type": "response.reasoning_summary_text.done", **self._at(summary_index=0, text=part["text"])},
                {"type": "response.reasoning_summary_part.done", **self._at(summary_index=0, part=part)},
            ]
        else:
            events = [{"type": "response.function_call_arguments.done", **self._at(arguments=item["arguments"])}]
        if "status" in item:
            item["status"] = "completed"
        return [*events, {"type": "response.output_item.done", "output_index": len(self.items) - 1, "item": item}]
