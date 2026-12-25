"""High-throughput turbo serving engine (`trill serve --turbo`).

`TurboServeEngine` runs the OpenAI, Responses and Anthropic endpoints on the fused kernels of
`trill.models.*_turbo` / `qwen4_hadamard`. The model-specific parts live in `trill.runtime.turbo_backends`;
this module handles requests:

  - **Prefix reuse** (`prefix_sessions`): a chat turn only prefills what is new, and conversations with the
    same system prompt share it. Works for recurrent (Qwen4, Mistral 5) and sliding-window (Muse) models.
  - **Speculation at any temperature** (`device_sampling`): sampling happens on the device and is lossless, and
    a `seed` gives the same text with and without speculation.
  - **Several requests at once**: up to `max_concurrency` streams. Whoever holds the device advances every
    waiting stream of the same cache size in one batched pass, each on its own cache, so streams join and leave
    freely. Prompt chunks take turns with these passes, so a long prompt does not stall running answers.
  - Stop strings never leak, text is detokenised incrementally at constant cost per step, and all configured
    EOS ids are honoured.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import jax
import numpy as np

from trill.runtime.detokenize import IncrementalDecoder
from trill.runtime.device_sampling import make_sampler_state
from trill.runtime.fair_gate import FairGate
from trill.runtime.prefix_sessions import BRANCH, TURN, Lease, PrefixStore, out_of_memory
from trill.runtime.turbo_backends import Mistral5Backend, MuseBackend, Qwen4Backend, Stream, TurboBackend
from trill.weights.adapter import load_tokenizer

logger = logging.getLogger(__name__)

# Device memory kept free for temporaries, on top of what batched passes need.
_HEADROOM_BYTES = int(1.5 * 1024**3)


def _resolve_local_dir(model_id_or_path: str) -> Path:
    p = Path(model_id_or_path)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id_or_path))


def _bucket_prefill_len(n: int) -> int:
    for b in (64, 128, 256, 512, 1024, 2048):
        if n <= b:
            return b
    return 2048


def _bucket_kv_cap(n: int, max_cap: int) -> int:
    """Bucket total KV cache capacity cleanly up to `max_cap` (supports up to 512K / 1M!)."""
    for b in (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576):
        if n <= b:
            return min(b, max_cap)
    return max_cap


def sample_from_logits(
    logits_1d: np.ndarray,
    *,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    seen_token_ids: Optional[set[int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Exact token sampler with fixed nucleus top-p (`(cumsum - p) < top_p`), min-p, and presence penalty."""
    x = logits_1d.astype(np.float64, copy=True)
    if presence_penalty and seen_token_ids:
        for tid in seen_token_ids:
            if 0 <= tid < x.shape[0]:
                x[tid] -= float(presence_penalty)

    if temperature is None or temperature <= 1e-4:
        return int(np.argmax(x))

    x /= float(temperature)
    if top_k > 0 and top_k < x.shape[0]:
        idx = np.argpartition(x, -top_k)[-top_k:]
        vals = x[idx]
    else:
        idx = np.arange(x.shape[0])
        vals = x

    vals = vals - np.max(vals)
    probs = np.exp(vals)
    probs /= np.sum(probs)

    if min_p and min_p > 0.0:
        thresh = float(min_p) * float(np.max(probs))
        m_keep = probs >= thresh
        if np.any(m_keep):
            idx = idx[m_keep]
            probs = probs[m_keep]
            probs /= np.sum(probs)

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        ordered = probs[order]
        # Include the token that crosses the top_p cumulative threshold (Astra P1.6).
        keep = (np.cumsum(ordered) - ordered) < float(top_p)
        keep[0] = True
        idx = idx[order[keep]]
        probs = ordered[keep]
        probs /= np.sum(probs)

    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(idx, p=probs))


class StopStreamBuffer:
    """Zero-leakage incremental stop-string holdback buffer (Astra P1.8)."""

    def __init__(self, stops: Optional[Sequence[str]] = None) -> None:
        self.stops: List[str] = [s for s in (stops or []) if s]
        self._pending: str = ""
        self.stopped: bool = False
        self.matched: Optional[str] = None  # the stop string that ended the reply

    def push(self, delta: str) -> str:
        if self.stopped or not delta:
            return ""
        if not self.stops:
            return delta
        self._pending += delta
        hits = [(self._pending.find(s), s) for s in self.stops if s in self._pending]
        if hits:
            at, self.matched = min(hits)
            out = self._pending[:at]
            self._pending = ""
            self.stopped = True
            return out
        hold = max(
            (k for s in self.stops for k in range(1, len(s)) if self._pending.endswith(s[:k])),
            default=0,
        )
        cut = len(self._pending) - hold
        out, self._pending = self._pending[:cut], self._pending[cut:]
        return out

    def flush(self) -> str:
        if self.stopped or not self._pending:
            return ""
        out = self._pending
        self._pending = ""
        return out


@dataclasses.dataclass(eq=False)
class _Ticket:
    """One stream waiting for its next step."""

    stream: Stream
    limit: int
    tokens: List[int] = dataclasses.field(default_factory=list)
    error: Optional[BaseException] = None
    done: bool = False


def _device_memory() -> Tuple[int, int]:
    """`(bytes in use, bytes limit)`; the limit is 0 when the backend does not report it (CPU)."""
    try:
        stats = jax.devices()[0].memory_stats() or {}
    except Exception:
        stats = {}
    return int(stats.get("bytes_in_use", 0)), int(stats.get("bytes_limit", 0))


class TurboServeEngine:
    """`EngineProtocol`-compatible engine over the turbo backends. Thread-safe."""

    supports_cancel = True  # `generate_stream(cancelled=...)` is polled between steps and prompt chunks
    supports_adapters = False  # its packed weights cannot take a LoRA merge

    def __init__(
        self,
        model_id: str,
        *,
        model_arch: str = "auto",
        drafter_dir: Optional[str] = None,
        max_kv_len: int = 1 << 20,
        hot_slots_per_layer: int = 224,
        spec_method: str = "auto",
        max_concurrency: int = 4,
        prefix_cache_gib: Optional[float] = None,
        host_prefix_cache_gib: float = 0.0,
    ) -> None:
        model_dir = _resolve_local_dir(model_id)
        drafter = _resolve_local_dir(drafter_dir) if drafter_dir and spec_method != "none" else None
        arch = self._guess_arch(model_id) if model_arch == "auto" else model_arch
        if arch == "qwen4":
            from trill.models.qwen4_hadamard import load_qwen4_dflash2_from_hf, load_qwen4_hadamard_from_hf

            cfg, params, ple_table = load_qwen4_hadamard_from_hf(model_dir)
            backend: TurboBackend = Qwen4Backend(cfg, params, ple_table, load_qwen4_dflash2_from_hf(drafter) if drafter else None)
        elif arch == "muse_glimmer":
            from trill.models.muse_turbo import load_muse_turbo_from_hf

            backend = MuseBackend(*load_muse_turbo_from_hf(model_dir, drafter))
        elif arch == "mistral5":
            from trill.models.mistral5_turbo import Mistral5TurboEngine, load_mistral5_turbo_from_hf

            cfg, params, tier = load_mistral5_turbo_from_hf(model_dir, hot_slots_per_layer=hot_slots_per_layer)
            engine = Mistral5TurboEngine(cfg, params, tier)
            engine.warmup_scatter_kernels()
            backend = Mistral5Backend(cfg, engine, use_mtp=spec_method != "none" and "mtp" in params)
        else:
            raise ValueError(f"Unsupported turbo model_arch={arch!r}")
        self._setup(
            backend, load_tokenizer(model_dir), model_id=model_id, model_dir=model_dir, max_kv_len=max_kv_len,
            max_concurrency=max_concurrency, prefix_cache_gib=prefix_cache_gib, host_prefix_cache_gib=host_prefix_cache_gib,
        )

    @classmethod
    def from_backend(cls, backend: TurboBackend, tokenizer: Any, *, model_id: str = "local", **options: Any) -> "TurboServeEngine":
        """Serve an already constructed backend."""
        self = cls.__new__(cls)
        self._setup(backend, tokenizer, model_id=model_id, **options)
        return self

    @staticmethod
    def _guess_arch(model_id: str) -> str:
        low = model_id.lower()
        if "muse" in low or "glimmer" in low:
            return "muse_glimmer"
        return "mistral5" if "mistral" in low or "nemochonk" in low else "qwen4"

    def _setup(
        self,
        backend: TurboBackend,
        tokenizer: Any,
        *,
        model_id: str,
        model_dir: Optional[Path] = None,
        max_kv_len: int = 1 << 20,
        max_concurrency: int = 4,
        prefix_cache_gib: Optional[float] = None,
        host_prefix_cache_gib: float = 0.0,
        max_sessions: int = 16,
        min_reuse: int = 64,
        min_branch: int = 128,
        lookahead: int = 4096,
    ) -> None:
        self.model_id, self.model_arch, self.model_dir = model_id, backend.arch, model_dir
        self.backend, self.tokenizer = backend, tokenizer
        self.max_concurrency = max(1, int(max_concurrency))
        backend.gang_sizes = tuple(n for n in backend.gang_sizes if n <= self.max_concurrency)
        self.min_reuse = max(1, int(min_reuse))
        self.lookahead = max(1, int(lookahead))  # reply tokens to make room for in advance, see `_extend`
        self.max_context = self._fit_context(int(max_kv_len))
        if prefix_cache_gib is None:
            free = self._free_bytes()
            prefix_bytes = free if free is not None else 2 << 30  # idle sessions make room when a request needs it
        else:
            prefix_bytes = int(prefix_cache_gib * 1024**3)
        self.sessions = PrefixStore(
            backend, max_bytes=prefix_bytes, max_sessions=max_sessions,
            host_bytes=int(host_prefix_cache_gib * 1024**3), min_branch=min_branch,
        )
        self._eos_ids = self._build_eos_ids()
        backend.stop_ids = np.asarray(sorted(self._eos_ids) or [-1], np.int32)
        self._rng = np.random.default_rng()
        self._slots = FairGate(self.max_concurrency)    # requests being served
        self._door = FairGate()                         # the next request to get device memory waits here
        self._turn = FairGate()                         # guards the device, the backend and the session store
        self._closed: Deque[Tuple[Stream, bool]] = collections.deque()  # finished streams, see `_collect`
        self._holding = 0                               # streams that own device memory
        self._cramped = 0                               # those of them that wait for more of it
        self._posted = threading.Condition(threading.RLock())  # guards the next two
        self._tickets: List[_Ticket] = []               # streams waiting for a step
        self._decoding = 0                              # streams that will ask for further steps
        self._decode_tok_s = self._prefill_tok_s = self._spec_accept_rate = self._ttft_ms = 0.0

    def _free_bytes(self) -> Optional[int]:
        """Device memory available for states, or None if the device does not say (CPU)."""
        used, limit = _device_memory()
        reserve = _HEADROOM_BYTES + self.backend.gang_sizes[-1] * self.backend.gang_bytes
        return max(0, limit - used - reserve) if limit else None

    def _fit_context(self, wanted: int) -> int:
        """Keep the cache sizes needed for `wanted` tokens, dropping those the device has no memory for."""
        every = self.backend.caps
        if wanted > 2048 and len(every) > 1 and every[0] == 2048:
            every = every[1:]  # this size only pays off when nothing longer is ever served
        caps = [c for c in every if c < wanted] + [next((c for c in every if c >= wanted), every[-1])]
        caps = sorted(set(caps))
        free = self._free_bytes()
        while free is not None and len(caps) > 1 and self.backend.state_bytes(caps[-1]) > free:
            caps.pop()
        self.backend.caps = tuple(caps)
        return min(wanted, caps[-1])

    # -- tokens ----------------------------------------------------------------------------------------------
    def _encode(self, prompt: str | Sequence[int]) -> List[int]:
        if isinstance(prompt, str):
            if not hasattr(self.tokenizer, "encode"):
                return [ord(c) % 256 for c in prompt]
            prompt = self.tokenizer.encode(prompt)
        return [int(t) for t in getattr(prompt, "ids", prompt)]

    def count_tokens(self, text: str) -> int:
        return len(self._encode(text))

    def _decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        if hasattr(self.tokenizer, "decode"):
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=False))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))
        return "".join(chr(i) for i in ids if 0 <= i < 128)

    def _build_eos_ids(self) -> set[int]:
        """Every configured terminator, including plural `eos_token_ids` and `generation_config.json`."""
        result: set[int] = set()

        def _add(val: Any) -> None:
            if isinstance(val, (int, np.integer)):
                result.add(int(val))
            elif isinstance(val, (list, tuple)):
                result.update(int(x) for x in val)

        for attr in ("eos_token_ids", "eos_token_id", "im_end_token_id"):
            _add(getattr(self.backend.cfg, attr, None))
        gen_cfg = self.model_dir / "generation_config.json" if self.model_dir else None
        if gen_cfg is not None and gen_cfg.is_file():
            try:
                _add(json.loads(gen_cfg.read_text(encoding="utf-8")).get("eos_token_id"))
            except (OSError, ValueError):
                pass
        return result

    # -- request lifecycle -------------------------------------------------------------------------------------
    def _collect(self) -> None:
        """Take back the streams that ended. Call with the turn held.

        Streams are only queued when they end, because their last act may run inside a finaliser, which must not wait
        for a lock its own thread may be holding.
        """
        while self._closed:
            stream, healthy = self._closed.popleft()
            self._holding -= 1
            if healthy and stream.length >= self.min_reuse:
                try:
                    self.sessions.release(stream.fed, stream.state, stream.checkpoints, stream.cap)
                except Exception as exc:  # e.g. no host memory left. Its reply is complete, so nobody should see an error.
                    logger.warning("a finished conversation could not be kept: %s", exc)

    def _retire(self, stream: Stream, healthy: bool) -> None:
        """End a stream without ever blocking."""
        self._closed.append((stream, healthy))
        if self._turn.try_acquire():
            try:
                self._collect()
            finally:
                self._turn.release()

    def _has_room(self, cap: int) -> bool:
        """Can a state of this size be allocated once every idle session is evicted?"""
        free = self._free_bytes()
        return free is None or free + self.sessions.device_bytes() >= self.backend.state_bytes(cap)

    def _open(self, prompt: List[int], max_tokens: int, sampler: Any) -> Optional[Stream]:
        """Resume the best stored prefix, or start empty. None means: wait for a running stream to finish."""
        self._collect()
        cap = self.backend.pick_cap(len(prompt) + min(max_tokens, self.lookahead) + self.backend.spec_width)
        if self._holding and (self._cramped or not self._has_room(cap)):  # running streams come first
            return None
        lease = Lease()
        try:
            lease = self.sessions.acquire(prompt, self._free_bytes)
            state, reused, size = lease.state, lease.reused, self.backend.state_bytes(cap)
            if state is not None and lease.cap < cap:
                state = self.sessions.allocate(lambda: self.backend.grow(lease.state, cap), size, self._free_bytes)
            if state is None:  # nothing stored, or it cannot be extended
                state, reused = self.sessions.allocate(lambda: self.backend.init_state(cap), size, self._free_bytes), 0
        except Exception as exc:
            if lease.state is not None:
                self.sessions.release(prompt[: lease.reused], lease.state, lease.checkpoints, lease.cap)
            if self._holding and out_of_memory(exc):
                return None
            raise
        self._holding += 1
        return Stream(
            state=state, cap=max(cap, lease.cap) if reused else cap, fed=list(prompt[:reused]), sampler=sampler,
            checkpoints=lease.checkpoints if reused else [], branch_at=lease.branch_at,
        )

    def _extend(self, stream: Stream, wanted: int, cancelled: Callable[[], bool]) -> int:
        """Move a stream whose cache is nearly full to a larger one. Returns how many more tokens it can produce.

        Agents ask for tens of thousands of output tokens and use a few hundred. Reserving them all would give most
        requests a cache several times larger than they need, and leave room for fewer of them.
        """
        room = min(wanted, stream.cap - stream.length)
        if room == wanted or stream.cap >= self.backend.caps[-1]:
            return room
        cap = self.backend.pick_cap(stream.length + min(wanted, self.lookahead) + self.backend.spec_width)
        with self._turn:
            self._cramped += 1
        with self._posted:
            self._decoding -= 1  # the others need not hold their passes for this stream
        try:
            while not cancelled():
                with self._turn:
                    self._collect()
                    # If every stream that holds memory waits here, nobody will free any: try, or end the reply early.
                    if self._has_room(cap) or self._cramped >= self._holding:
                        size = self.backend.state_bytes(cap)
                        try:
                            state = self.sessions.allocate(lambda: self.backend.grow(stream.state, cap), size, self._free_bytes)
                        except Exception as exc:
                            if not out_of_memory(exc):
                                raise
                            return room
                        if state is None:
                            return room
                        stream.state, stream.cap = state, cap
                        return wanted
                time.sleep(0.02)
            return room
        finally:
            with self._posted:
                self._decoding += 1
            with self._turn:
                self._cramped -= 1

    def _prefill(self, stream: Stream, prompt: List[int], cancelled: Callable[[], bool]) -> bool:
        """Feed the rest of the prompt chunk by chunk, letting other streams run in between.

        Returns False if the client left on the way; `stream` is then a valid, shorter session.
        """
        stops = sorted({b for b in (stream.branch_at, len(prompt)) if b is not None and b > stream.length})
        for stop in stops:
            while stream.length < stop:
                if cancelled():
                    return False
                with self._turn:
                    n = self.backend.next_chunk(stop - stream.length)
                    self.backend.prefill(stream, prompt[stream.length : stream.length + n])
                    if self._holding > 1:
                        self.backend.sync(stream)  # otherwise the whole prompt would queue up on the device at once
            if stop != len(prompt):
                self._checkpoint(stream, stop, BRANCH)
        if len(prompt) >= self.min_reuse and stops:
            self._checkpoint(stream, len(prompt), TURN)
        return True

    def _checkpoint(self, stream: Stream, length: int, kind: str) -> None:
        with self._turn:
            try:
                stream.checkpoints.append(
                    self.sessions.checkpoint(stream.state, length, kind, has_logits=True, free_bytes=self._free_bytes)
                )
            except Exception as exc:
                if not out_of_memory(exc):
                    raise
                logger.warning("no memory for a checkpoint at %d tokens, a later request will read them again", length)

    def _step(self, stream: Stream, limit: int) -> List[int]:
        """Advance one stream. The thread that gets the device also advances whoever else is waiting."""
        mine = _Ticket(stream, limit)
        with self._posted:
            self._tickets.append(mine)
            self._posted.notify_all()
        if self._turn.acquire(give_up=lambda: mine.done):
            try:
                if not mine.done:
                    self._run_gang(mine)
            finally:
                self._turn.release()
        if mine.error is not None:
            raise RuntimeError(str(mine.error) or type(mine.error).__name__) from mine.error
        return mine.tokens

    def _run_gang(self, mine: _Ticket) -> None:
        """Pick the streams that can share a pass with `mine` and run it. Call with the turn held."""
        sizes, joins = self.backend.gang_sizes, self.backend.can_gang
        with self._posted:
            wanted = min(self._decoding, sizes[-1])
            if joins(mine.stream) and len(self._tickets) < wanted:
                # The others are handing their last tokens to their clients. A moment later they fill the pass.
                self._posted.wait_for(lambda: len(self._tickets) >= wanted, timeout=0.002)
            company = [
                t for t in self._tickets if t is not mine and t.stream.cap == mine.stream.cap and joins(t.stream) and joins(mine.stream)
            ]
            size = max(n for n in sizes if n <= 1 + len(company))
            gang = [mine, *company[: size - 1]]
            self._tickets = [t for t in self._tickets if t not in gang]
        try:
            for ticket, tokens in zip(gang, self.backend.step_many([t.stream for t in gang], [t.limit for t in gang])):
                ticket.tokens = tokens
        except BaseException as exc:  # every stream of the pass has lost its buffers
            for ticket in gang:
                ticket.error = exc
        for ticket in gang:
            ticket.done = True

    def generate_stream(
        self,
        prompt: str | Sequence[int],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        stop: Optional[List[str]] = None,
        seed: Optional[int] = None,
        cancelled: Callable[[], bool] = lambda: False,
        **_: Any,
    ) -> Iterator[Dict[str, Any]]:
        """Yield `{"text", "prompt_tokens", "completion_tokens", ...}` chunks, then one with `done=True`.

        `prompt` is a text or, as chat prompts are, already a list of token ids.
        `cancelled` lets a caller on another thread end the request between two steps.
        """
        ids = self._encode(prompt) or [int(getattr(self.backend.cfg, "bos_token_id", 0))]
        limit = self.max_context
        if len(ids) >= limit:
            raise ValueError(f"Prompt length {len(ids)} exceeds the supported {self.model_arch} context ({limit})")
        max_tokens = min(max(1, int(max_tokens)), limit - len(ids))
        sampler = make_sampler_state(
            self.backend.vocab_size,
            seed=int(self._rng.integers(1 << 31)) if seed is None else int(seed),
            temperature=0.0 if temperature is None or temperature <= 1e-4 else float(temperature),
            top_k=top_k, top_p=top_p, min_p=min_p, presence_penalty=presence_penalty,
        )

        t_arrival = time.perf_counter()
        if not self._slots.acquire(give_up=cancelled):
            return
        stream: Optional[Stream] = None
        healthy = decoding = False
        try:
            # One at a time, or small requests would keep taking the memory a large one is waiting for.
            if not self._door.acquire(give_up=cancelled):
                return
            try:
                while stream is None:
                    if cancelled():
                        return
                    with self._turn:
                        stream = self._open(ids, max_tokens, sampler)
                    if stream is None:
                        time.sleep(0.02)
            finally:
                self._door.release()
            reused, t0 = stream.length, time.perf_counter()
            if not self._prefill(stream, ids, cancelled):
                healthy = True
                return
            with self._turn:
                first = self.backend.first_token(stream)
            now = time.perf_counter()
            self._ttft_ms = 1000.0 * (now - t_arrival)
            if len(ids) > reused:
                self._prefill_tok_s = (len(ids) - reused) / max(1e-6, now - t0)
            healthy = True
            with self._posted:
                self._decoding += 1
                decoding = True

            usage = {"prompt_tokens": len(ids), "cached_tokens": reused}
            text, stops = IncrementalDecoder(self._decode), StopStreamBuffer(stop)
            emitted, count, reason, t_dec = [first], 0, None, time.perf_counter()
            while True:
                fresh: List[int] = []
                for tok in emitted:
                    if tok in self._eos_ids:
                        reason = "stop"
                        break
                    fresh.append(tok)
                    if count + len(fresh) >= max_tokens:
                        reason = "length"
                        break
                count += len(fresh)
                out = stops.push(text.push(fresh))
                if stops.stopped:
                    reason = "stop"
                if out:
                    yield {"text": out, "completion_tokens": count, **usage}
                if reason:
                    break
                if cancelled():
                    return
                if stream.cap - stream.length < self.backend.spec_width:
                    max_tokens = count + self._extend(stream, max_tokens - count, cancelled)
                    if max_tokens == count:
                        reason = "length"
                        break
                healthy = False  # the step donates the state's buffers
                emitted = self._step(stream, max_tokens - count)
                healthy = True
                if self.backend.spec_width > 1:
                    rate = (len(emitted) - 1) / (self.backend.spec_width - 1)
                    self._spec_accept_rate += 0.2 * (min(1.0, rate) - self._spec_accept_rate)
                self._decode_tok_s = (count + len(emitted) - 1) / max(1e-6, time.perf_counter() - t_dec)

            tail = stops.push(text.flush()) + stops.flush()
            if tail:
                yield {"text": tail, "completion_tokens": count, **usage}
            yield {"text": "", "finish_reason": reason, "stop_sequence": stops.matched, "completion_tokens": count, "done": True, **usage}
        finally:
            # This may run in a finaliser, in any thread: nothing here may block.
            if decoding:
                with self._posted:
                    self._decoding -= 1
            try:
                if stream is not None:
                    self._retire(stream, healthy)
            finally:
                self._slots.release()

    # -- operations --------------------------------------------------------------------------------------------
    def warmup(self) -> float:
        """Compile everything requests can need, smallest cache size first. Returns the seconds it took.

        Safe next to live requests: compiling does not occupy the device, and only the smallest size is tried out.
        """
        start = time.perf_counter()
        caps = self.backend.caps
        self.backend.compile_ahead(caps[0])
        for width in self.backend.chunks:
            self._try_out(caps[0], width)
        for cap in caps[1:]:
            self.backend.compile_ahead(cap)
        return time.perf_counter() - start

    def _try_out(self, cap: int, width: int) -> None:
        """Run each kind of step once on a throw-away state."""
        with self._turn:
            self._collect()
            state = self.sessions.allocate(lambda: self.backend.init_state(cap), self.backend.state_bytes(cap), self._free_bytes)
            stream = Stream(state, cap, [], make_sampler_state(self.backend.vocab_size, temperature=1.0))
            self.backend.prefill(stream, [0] * width)
            self.backend.first_token(stream)
            self.backend.step(stream, 1)

    def clear_prefix_cache(self) -> Dict[str, int]:
        with self._turn:
            self._collect()
            return {"sessions_cleared": self.sessions.clear()}

    def get_metrics(self) -> Dict[str, Any]:
        used, limit = _device_memory()
        tier = getattr(getattr(self.backend, "engine", None), "tier", None)
        hits, misses = (int(tier.total_hits), int(tier.total_misses)) if tier is not None else (0, 0)
        prefix = self.sessions.stats()
        return {
            "model_id": self.model_id,
            "model_arch": self.model_arch,
            "hbm_used_bytes": used,
            "hbm_limit_bytes": limit or int(31.24 * 1024**3),
            "decode_tok_s": round(self._decode_tok_s, 2),
            "prefill_tok_s": round(self._prefill_tok_s, 2),
            "ttft_ms": round(self._ttft_ms, 1),
            "hbm_mbu_pct": 0.0,
            "spec_accept_rate": round(self._spec_accept_rate, 3),
            "spec_draft_depth": self.backend.spec_width - 1,
            "expert_hit_rate": round(hits / (hits + misses), 4) if hits + misses else 1.0,
            "expert_swaps": misses,
            "expert_misses": misses,
            "ple_cache_hit_rate": 1.0 if self.model_arch == "qwen4" else 0.0,
            "prefix_cache_hit_rate": round(prefix["hit_rate"], 4),
            "prefix_cache": prefix,
            "max_context": self.max_context,
            "max_concurrency": self.max_concurrency,
            "active_streams": self.max_concurrency - self._slots.free,
        }
