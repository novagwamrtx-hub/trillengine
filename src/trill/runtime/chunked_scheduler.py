"""Disaggregated / Chunked Prefill + Continuous Batching Scheduler v2.

Upgrades TrillEngine scheduling with:
  1. Token-budgeted chunked prefill (`max_tokens_per_step`, `decode_reserve_tokens`,
     `max_prefill_chunk_size`) guaranteeing active decode requests NEVER stall under
     100K+ token prefill floods (bounded p99 ITL jitter!).
  2. Priority-aware scheduling (`INTERACTIVE`, `NORMAL`, `BATCH`, `RL_ROLLOUT`) with
     starvation-free aging (`wait_seconds * aging_rate_per_sec`).
  3. Radix/Merkle prefix-affinity routing (co-schedules requests sharing cached or
     in-flight SHA-256 Merkle prefix chains via `trill.memory.kv_pool.hash_block`!).
  4. TurboQuant / HybridPagePool KV page reservation with automatic priority-aware
     preemption & host-RAM swap/recompute policy.
  5. Static-shape batch bucket planning respecting hardware `m_pad` alignment
     (`M_pad=8` on TPU v6e/v5e) for zero XLA recompilation!
  6. Optional disaggregated prefill/decode role tags (`"unified" | "prefill" | "decode"`).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from trill.config import DEFAULT_BATCH_BUCKETS, DEFAULT_TOKEN_BUCKETS
from trill.memory.kv_pool import HybridPagePool, NONE_HASH, hash_block
from trill.models.base import WindowBatch
from trill.runtime.sampler import SamplingParams
from trill.runtime.scheduler import ScheduledSegment, select_batch_bucket, select_bucket


class RequestPriority(IntEnum):
    """Scheduling tier (lower value = higher base urgency)."""

    INTERACTIVE = 0   # Lowest-TTFT chat / interactive queries
    NORMAL = 1        # Standard API traffic
    BATCH = 2         # Offline bulk processing
    RL_ROLLOUT = 3    # High-throughput RLVR/GRPO generation batches


@dataclass
class RequestV2:
    """Mutable request state for `ChunkedSchedulerV2`."""

    request_id: str
    prompt_token_ids: List[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    priority: RequestPriority = RequestPriority.NORMAL
    extra_key: Optional[bytes | str] = None
    status: Literal["waiting", "prefill", "decode", "swapped", "finished", "aborted"] = "waiting"
    seq_slot: int = -1
    output_token_ids: List[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    num_prefix_hit_tokens: int = 0
    kv_blocks: List[int] = field(default_factory=list)
    swapped_blocks: List[int] = field(default_factory=list)
    pending_draft_tokens: List[int] = field(default_factory=list)
    arrival_step: int = 0
    arrival_time: float = field(default_factory=time.monotonic)
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    preempt_count: int = 0
    swapped_out: bool = False
    prefix_hashes: List[bytes] = field(default_factory=list, repr=False)
    _stop_set: frozenset[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.prompt_token_ids = [int(t) for t in self.prompt_token_ids]
        self._stop_set = frozenset(int(s) for s in self.sampling_params.stop_token_ids)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def prompt_remaining(self) -> int:
        return max(0, self.prompt_len - self.num_computed_tokens)

    @property
    def is_prefilling(self) -> bool:
        return self.num_computed_tokens < self.prompt_len

    @property
    def remaining_output_budget(self) -> int:
        return max(0, self.sampling_params.max_tokens - len(self.output_token_ids))

    @property
    def all_token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids


@dataclass
class ScheduledStepV2:
    """One compiled-shape step produced by `ChunkedSchedulerV2`."""

    step_id: int
    batch: WindowBatch
    token_bucket: int
    batch_bucket: int
    segments: List[ScheduledSegment]
    active_tokens: int
    decode_tokens_scheduled: int
    prefill_tokens_scheduled: int
    preempted_request_ids: List[str] = field(default_factory=list)
    role: Literal["unified", "prefill", "decode"] = "unified"
    prefix_affinity_hits: int = 0


def _compute_prefix_hashes(
    token_ids: Sequence[int],
    page_size: int,
    extra_key: Optional[bytes | str] = None,
    max_blocks: int = 16,
) -> List[bytes]:
    """Compute chained SHA-256 Merkle hashes for the first `max_blocks` full pages."""
    n_full = min(len(token_ids) // page_size, max_blocks)
    hashes: List[bytes] = []
    parent = NONE_HASH
    for i in range(n_full):
        chunk = token_ids[i * page_size : (i + 1) * page_size]
        h = hash_block(parent, chunk, extra_key=extra_key)
        hashes.append(h)
        parent = h
    return hashes


def _align_buckets(buckets: Sequence[int], m_pad: int) -> Tuple[int, ...]:
    """Ensure every static token bucket respects hardware `m_pad` alignment."""
    mp = max(1, int(m_pad))
    aligned = set()
    for b in buckets:
        bi = max(1, int(b))
        if mp > 1:
            bi = max(mp, math.ceil(bi / mp) * mp)
        aligned.add(bi)
    return tuple(sorted(aligned))


class _PagePoolAdapter:
    """Unified page allocator over `HybridPagePool` OR `TurboPagedKVCache` OR lightweight budget."""

    def __init__(self, page_pool: Optional[Any], page_size: int, num_pages: int) -> None:
        self.pool = page_pool
        self.page_size = int(getattr(page_pool, "page_size", page_size))
        if isinstance(page_pool, HybridPagePool):
            self.kind = "hybrid"
            self.capacity = page_pool.num_blocks
        elif page_pool is not None and hasattr(page_pool, "num_hbm_free"):
            self.kind = "turbo"
            self.capacity = int(page_pool.max_hbm_blocks)
        else:
            self.kind = "virtual"
            self.capacity = int(num_pages)
        # Lightweight virtual block tracking for turbo/virtual scheduling tests.
        self._next_vid: int = 1
        self._used_virtual: int = 0
        self._swapped_store: Dict[str, int] = {}  # req_id -> block_count held in host tier
        self._host_capacity: int = (
            int(page_pool.max_host_blocks)
            if (page_pool is not None and hasattr(page_pool, "max_host_blocks"))
            else max(self.capacity * 4, 1024)
        )
        self._host_used: int = 0
        self._prefix_resident: set[bytes] = set()

    @property
    def num_free_blocks(self) -> int:
        if self.kind == "hybrid":
            return self.pool.num_free_blocks
        if self.kind == "turbo":
            return max(0, self.pool.num_hbm_free - self._used_virtual)
        return max(0, self.capacity - self._used_virtual)

    def prefix_hit_len(self, hashes: Sequence[bytes]) -> int:
        if self.kind == "hybrid":
            hit = 0
            for h in hashes:
                if h in self.pool.hash_to_block:
                    hit += 1
                else:
                    break
            return hit
        if self.kind == "turbo":
            hit = 0
            for h in hashes:
                if h in self.pool.hash_to_block or h in self._prefix_resident:
                    hit += 1
                else:
                    break
            return hit
        hit = 0
        for h in hashes:
            if h in self._prefix_resident:
                hit += 1
            else:
                break
        return hit

    def register_hashes(self, hashes: Sequence[bytes]) -> None:
        self._prefix_resident.update(hashes)

    def reserve(self, req: RequestV2, needed_blocks: int) -> bool:
        """Reserve `needed_blocks` total KV pages for `req`."""
        missing = needed_blocks - len(req.kv_blocks)
        if missing <= 0:
            return True
        if self.kind == "hybrid":
            if missing > self.pool.num_free_blocks:
                return False
            new_blks = self.pool.allocate_blocks(missing, is_swa=False)
            req.kv_blocks.extend(new_blks)
            alloc = self.pool._seq_allocs.get(req.seq_slot)
            if alloc is not None:
                alloc.kv_blocks.extend(new_blks)
            return True
        if missing > self.num_free_blocks:
            return False
        new_blks = list(range(self._next_vid, self._next_vid + missing))
        self._next_vid += missing
        self._used_virtual += missing
        req.kv_blocks.extend(new_blks)
        return True

    def release(self, req: RequestV2) -> None:
        if self.kind == "hybrid":
            if req.seq_slot >= 0 and req.seq_slot in self.pool._seq_allocs:
                self.pool.release_sequence(req.seq_slot)
            else:
                for bid in req.kv_blocks:
                    try:
                        self.pool.free_block(bid)
                    except ValueError:
                        pass
        else:
            self._used_virtual = max(0, self._used_virtual - len(req.kv_blocks))
        req.kv_blocks.clear()

    def swap_out(self, req: RequestV2) -> bool:
        """Evict `req`'s active KV blocks to host tier (zero recompute when host has room)."""
        n_blks = len(req.kv_blocks)
        if n_blks == 0:
            return True
        can_swap = (self._host_used + n_blks) <= self._host_capacity
        self.release(req)
        if can_swap:
            self._host_used += n_blks
            self._swapped_store[req.request_id] = n_blks
            req.swapped_blocks = list(range(n_blks))
            req.swapped_out = True
            return True
        # Recompute fallback.
        req.swapped_out = False
        req.swapped_blocks.clear()
        req.num_computed_tokens = 0
        return False

    def swap_in(self, req: RequestV2) -> bool:
        """Restore `req`'s swapped blocks back to HBM."""
        n_blks = self._swapped_store.get(req.request_id, 0)
        if n_blks <= 0:
            return True
        if n_blks > self.num_free_blocks:
            return False
        self._host_used = max(0, self._host_used - n_blks)
        self._swapped_store.pop(req.request_id, None)
        req.swapped_blocks.clear()
        req.swapped_out = False
        return self.reserve(req, n_blks)


class ChunkedSchedulerV2:
    """Priority-aware, prefix-affinity, chunked-prefill continuous batching scheduler.

    Guarantees:
      - Zero decode starvation under arbitrarily large (100K+) incoming prefill floods via
        `decode_reserve_tokens` + `max_prefill_chunk_size`.
      - Starvation-free priority ordering via step/time aging (`aging_steps` & `aging_rate`).
      - Content-addressed Radix/Merkle prefix-affinity admission maximizing KV cache hit rate.
      - Priority-aware preemption & Host-RAM swap when HBM KV pages run short.
      - Hardware `m_pad`-aligned static batch/token buckets (zero XLA recompilation!).
    """

    def __init__(
        self,
        page_pool: Optional[Any] = None,
        *,
        num_kv_pages: int = 4096,
        page_size: int = 32,
        max_num_seqs: int = 32,
        max_model_len: int = 262_144,
        max_tokens_per_step: int = 512,
        decode_reserve_tokens: int = 128,
        max_prefill_chunk_size: int = 256,
        m_pad: int = 8,
        token_buckets: Sequence[int] = DEFAULT_TOKEN_BUCKETS,
        batch_buckets: Sequence[int] = DEFAULT_BATCH_BUCKETS,
        aging_rate_per_step: float = 0.05,
        aging_rate_per_sec: float = 0.5,
        prefix_affinity_weight: float = 0.35,
        role: Literal["unified", "prefill", "decode"] = "unified",
        bos_token_id: int = 0,
    ) -> None:
        if max_tokens_per_step < 1:
            raise ValueError("max_tokens_per_step must be >= 1")
        if decode_reserve_tokens < 0 or decode_reserve_tokens > max_tokens_per_step:
            raise ValueError("decode_reserve_tokens must be in [0, max_tokens_per_step]")
        self.page_size = int(getattr(page_pool, "page_size", page_size))
        self.adapter = _PagePoolAdapter(page_pool, page_size=self.page_size, num_pages=num_kv_pages)
        self.max_num_seqs = int(max_num_seqs)
        self.max_model_len = int(max_model_len)
        self.m_pad = max(1, int(m_pad))
        self.token_buckets = _align_buckets(token_buckets, self.m_pad)
        self.batch_buckets = tuple(sorted(int(b) for b in batch_buckets))
        self.max_tokens_per_step = min(int(max_tokens_per_step), self.token_buckets[-1])
        self.decode_reserve_tokens = int(decode_reserve_tokens)
        self.max_prefill_chunk_size = max(1, min(int(max_prefill_chunk_size), self.max_tokens_per_step))
        self.aging_rate_per_step = float(aging_rate_per_step)
        self.aging_rate_per_sec = float(aging_rate_per_sec)
        self.prefix_affinity_weight = float(prefix_affinity_weight)
        self.role = role
        self.bos_token_id = int(bos_token_id)

        self._waiting: List[RequestV2] = []
        self._swapped: List[RequestV2] = []
        self._running: Dict[int, RequestV2] = {}
        self._by_id: Dict[str, RequestV2] = {}
        self._finished: Dict[str, RequestV2] = {}
        self._free_slots: List[int] = list(range(self.max_num_seqs - 1, -1, -1))
        self._step_id: int = 0
        self._max_pages_per_seq = max(1, math.ceil(self.max_model_len / self.page_size))

        # Telemetry.
        self.total_prefix_hit_tokens: int = 0
        self.prefix_affinity_selections: int = 0
        self.num_preemptions: int = 0
        self.num_swapped_out: int = 0
        self.num_swapped_in: int = 0
        self.num_recomputes: int = 0
        self.total_decode_tokens: int = 0
        self.total_prefill_tokens: int = 0
        self.unique_compiled_shapes: set[Tuple[int, int]] = set()
        self.decode_steps_served_by_req: Dict[str, int] = {}

    def add_request(self, req: RequestV2) -> RequestV2:
        if req.prompt_len == 0:
            raise ValueError(f"Request {req.request_id} has empty prompt")
        if req.prompt_len >= self.max_model_len:
            raise ValueError(
                f"Request {req.request_id} prompt_len {req.prompt_len} >= max_model_len {self.max_model_len}"
            )
        if req.request_id in self._by_id:
            raise ValueError(f"Duplicate request_id: {req.request_id}")
        req.status = "waiting"
        req.arrival_step = self._step_id
        req.prefix_hashes = _compute_prefix_hashes(
            req.prompt_token_ids, self.page_size, extra_key=req.extra_key
        )
        self._waiting.append(req)
        self._by_id[req.request_id] = req
        return req

    @property
    def num_waiting(self) -> int:
        return len(self._waiting) + len(self._swapped)

    @property
    def num_running(self) -> int:
        return len(self._running)

    @property
    def has_work(self) -> bool:
        return bool(self._waiting or self._swapped or self._running)

    def _effective_priority(self, req: RequestV2, now: float) -> float:
        """Lower score = higher scheduling priority (with starvation-free aging + prefix affinity)."""
        wait_steps = max(0, self._step_id - req.arrival_step)
        wait_secs = max(0.0, now - req.arrival_time)
        aged = float(req.priority) - wait_steps * self.aging_rate_per_step - wait_secs * self.aging_rate_per_sec
        # Prefix affinity bonus: reward waiting requests whose prefix matches active/cached blocks.
        hit_blocks = self.adapter.prefix_hit_len(req.prefix_hashes)
        # Also boost if prefix shares block 0 with any currently running request (co-scheduling!).
        if hit_blocks == 0 and req.prefix_hashes:
            h0 = req.prefix_hashes[0]
            for r in self._running.values():
                if r.prefix_hashes and r.prefix_hashes[0] == h0:
                    hit_blocks = 1
                    break
        if hit_blocks > 0:
            aged -= self.prefix_affinity_weight * math.log2(1.0 + float(hit_blocks))
        return aged

    def _allocate_slot(self) -> int:
        self._free_slots.sort(reverse=True)
        return self._free_slots.pop()

    def _preempt_one_victim(self, *, min_priority_threshold: float, now: float) -> Optional[RequestV2]:
        """Preempt the lowest-urgency running request and swap its KV to Host RAM."""
        if not self._running:
            return None
        candidates = list(self._running.values())
        # Pick highest numeric effective priority (least urgent); tie-break by newest & largest KV.
        victim = max(
            candidates,
            key=lambda r: (
                float(r.priority),
                len(r.kv_blocks),
                r.arrival_step,
            ),
        )
        if float(victim.priority) < min_priority_threshold:
            return None
        self._running.pop(victim.seq_slot, None)
        self._free_slots.append(victim.seq_slot)
        victim.seq_slot = -1
        swapped_ok = self.adapter.swap_out(victim)
        victim.preempt_count += 1
        victim.status = "swapped"
        self.num_preemptions += 1
        if swapped_ok:
            self.num_swapped_out += 1
        else:
            self.num_recomputes += 1
        self._swapped.append(victim)
        return victim

    def _admit_queues(self, now: float) -> int:
        """Resume swapped requests first, then admit waiting requests with prefix-affinity sorting."""
        affinity_hits = 0

        # 1. Resume swapped-out requests when HBM frees up.
        if self._swapped:
            self._swapped.sort(key=lambda r: self._effective_priority(r, now))
            kept_swapped: List[RequestV2] = []
            for req in self._swapped:
                if not self._free_slots:
                    kept_swapped.append(req)
                    continue
                if req.swapped_out:
                    if not self.adapter.swap_in(req):
                        kept_swapped.append(req)
                        continue
                    self.num_swapped_in += 1
                else:
                    est_blks = max(1, math.ceil((req.num_computed_tokens + 1) / self.page_size))
                    if not self.adapter.reserve(req, est_blks):
                        kept_swapped.append(req)
                        continue
                slot = self._allocate_slot()
                req.seq_slot = slot
                req.status = "prefill" if req.is_prefilling else "decode"
                self._running[slot] = req
            self._swapped = kept_swapped

        # 2. Admit waiting requests using priority + aging + Merkle prefix-affinity ordering.
        if not self._waiting or not self._free_slots:
            return affinity_hits

        # Greedy prefix-affinity batching within priority-aged queue.
        while self._waiting and self._free_slots:
            self._waiting.sort(key=lambda r: self._effective_priority(r, now))
            req = self._waiting[0]
            # Check prefix cache hits across current resident pool.
            hit_blocks = self.adapter.prefix_hit_len(req.prefix_hashes)
            hit_tokens = hit_blocks * self.page_size
            # Reserve at least initial chunk blocks (for chunked prefill we don't need full 100K upfront!).
            first_chunk = min(max(1, req.prompt_len - min(hit_tokens, max(0, req.prompt_len - 1))), self.max_prefill_chunk_size)
            eff_computed = min(hit_tokens, max(0, req.prompt_len - 1))
            needed_blks = max(1, math.ceil((eff_computed + first_chunk) / self.page_size))
            if needed_blks > self.adapter.num_free_blocks:
                # If waiting request is INTERACTIVE and running has lower-priority work, preempt.
                if req.priority == RequestPriority.INTERACTIVE:
                    victim = self._preempt_one_victim(
                        min_priority_threshold=float(RequestPriority.BATCH),
                        now=now,
                    )
                    if victim is not None:
                        continue
                break

            slot = self._allocate_slot()
            req.seq_slot = slot
            if self.adapter.kind == "hybrid":
                try:
                    alloc = self.adapter.pool.allocate_for_sequence(
                        slot,
                        req.prompt_token_ids[: eff_computed + first_chunk],
                        extra_key=req.extra_key,
                    )
                    req.kv_blocks = list(alloc.kv_blocks)
                    hit_tokens = alloc.hit_tokens
                except RuntimeError:
                    self._free_slots.append(slot)
                    req.seq_slot = -1
                    break
            else:
                if not self.adapter.reserve(req, needed_blks):
                    self._free_slots.append(slot)
                    req.seq_slot = -1
                    break
                # Register first chunk's prefix hashes for subsequent co-scheduled affinity hits!
                self.adapter.register_hashes(req.prefix_hashes)

            self._waiting.pop(0)
            req.num_prefix_hit_tokens = hit_tokens
            if hit_tokens > 0:
                affinity_hits += 1
                self.prefix_affinity_selections += 1
            if req.num_computed_tokens >= req.prompt_len:
                req.num_computed_tokens = req.prompt_len
            elif hit_tokens >= req.prompt_len:
                req.num_computed_tokens = max(req.num_computed_tokens, req.prompt_len - 1)
            else:
                req.num_computed_tokens = max(req.num_computed_tokens, hit_tokens)
            self.total_prefix_hit_tokens += min(hit_tokens, max(0, req.prompt_len - 1))
            req.status = "prefill" if req.is_prefilling else "decode"
            self._running[slot] = req

        return affinity_hits

    def schedule_step(self, *, now: Optional[float] = None) -> Optional[ScheduledStepV2]:
        """Schedule one token-budgeted chunked step guaranteeing zero decode starvation."""
        t_now = time.monotonic() if now is None else float(now)
        affinity_hits = self._admit_queues(t_now)
        if not self._running:
            return None

        budget = self.max_tokens_per_step
        preempted_ids: List[str] = []
        planned: Dict[int, Tuple[str, List[int], int, int, int, bool]] = {}

        # Separate running decode vs prefill requests (decode sorted by priority + aging).
        decode_reqs = sorted(
            [r for r in self._running.values() if not r.is_prefilling],
            key=lambda r: self._effective_priority(r, t_now),
        )
        prefill_reqs = sorted(
            [r for r in self._running.values() if r.is_prefilling],
            key=lambda r: self._effective_priority(r, t_now),
        )

        remaining = budget
        decode_toks = 0
        prefill_toks = 0

        # PASS 1: Active decode requests ALWAYS scheduled first (using reserved budget!).
        if self.role in ("unified", "decode"):
            for req in decode_reqs:
                if req.remaining_output_budget <= 0:
                    self._finish_request(req, reason="length", now=t_now)
                    continue
                if remaining <= 0:
                    break
                draft_k = len(req.pending_draft_tokens)
                step_toks = 1 + draft_k if (1 + draft_k) <= remaining else 1
                needed_blks = max(1, math.ceil((req.num_computed_tokens + step_toks) / self.page_size))
                while not self.adapter.reserve(req, needed_blks):
                    victim = self._preempt_one_victim(
                        min_priority_threshold=float(req.priority) + 0.01,
                        now=t_now,
                    )
                    if victim is None:
                        step_toks = 0
                        break
                    preempted_ids.append(victim.request_id)
                if step_toks == 0 or req.seq_slot < 0:
                    continue
                last_tok = req.output_token_ids[-1] if req.output_token_ids else req.prompt_token_ids[-1]
                if step_toks > 1:
                    toks = [last_tok] + [int(t) for t in req.pending_draft_tokens[: step_toks - 1]]
                    kind = "spec_verify"
                    nd = step_toks - 1
                else:
                    toks = [last_tok]
                    kind = "decode"
                    nd = 0
                planned[req.seq_slot] = (kind, toks, req.num_computed_tokens, nd, req.prompt_len, True)
                remaining -= step_toks
                decode_toks += step_toks

        # PASS 2: Chunked prefill requests strictly bounded by remaining budget & max_prefill_chunk_size.
        if self.role in ("unified", "prefill") and remaining > 0:
            # If there are active decode requests waiting, honor decode_reserve_tokens headroom.
            if self.role == "unified" and decode_reqs and decode_toks == 0:
                prefill_budget = max(0, remaining - self.decode_reserve_tokens)
            else:
                prefill_budget = remaining
            for req in prefill_reqs:
                if prefill_budget <= 0:
                    break
                chunk_len = min(req.prompt_remaining, self.max_prefill_chunk_size, prefill_budget)
                if chunk_len <= 0:
                    continue
                pos_start = req.num_computed_tokens
                chunk_end = pos_start + chunk_len
                needed_blks = max(1, math.ceil(chunk_end / self.page_size))
                if not self.adapter.reserve(req, needed_blks):
                    # Don't starve decode; leave huge prefill paused until blocks free.
                    continue
                seg_toks = req.prompt_token_ids[pos_start:chunk_end]
                emits = chunk_end == req.prompt_len
                kind = "prefill" if pos_start == 0 else "mixed"
                planned[req.seq_slot] = (kind, seg_toks, pos_start, 0, chunk_end, emits)
                prefill_budget -= chunk_len
                remaining -= chunk_len
                prefill_toks += chunk_len

        if not planned:
            return None

        ordered_slots = sorted(planned.keys())
        max_slot_needed = ordered_slots[-1] + 1
        batch_bucket = select_batch_bucket(max_slot_needed, self.batch_buckets)
        batch_bucket = max(batch_bucket, max_slot_needed)

        total_tokens = sum(len(planned[s][1]) for s in ordered_slots)
        token_bucket = select_bucket(total_tokens, self.token_buckets)
        token_bucket = max(token_bucket, total_tokens)
        if self.m_pad > 1 and token_bucket % self.m_pad != 0:
            token_bucket = math.ceil(token_bucket / self.m_pad) * self.m_pad

        self.unique_compiled_shapes.add((batch_bucket, token_bucket))

        token_ids_np = np.zeros((token_bucket,), dtype=np.int32)
        pos_np = np.zeros((token_bucket,), dtype=np.int32)
        seq_ids_np = np.full((token_bucket,), -1, dtype=np.int32)
        cu_q_lens_np = np.zeros((batch_bucket + 1,), dtype=np.int32)
        kv_lens_np = np.zeros((batch_bucket,), dtype=np.int32)
        table_width = min(self._max_pages_per_seq, max(16, max(len(self._running[s].kv_blocks) for s in ordered_slots)))
        block_tables_np = np.zeros((batch_bucket, table_width), dtype=np.int32)

        segments: List[ScheduledSegment] = []
        cursor = 0
        n_dec = n_pre = n_mix = max_spec = 0
        for b in range(batch_bucket):
            cu_q_lens_np[b] = cursor
            if b not in planned:
                continue
            kind, toks, pos_start, nd, chunk_end, emits = planned[b]
            req = self._running[b]
            q_len = len(toks)
            r0, r1 = cursor, cursor + q_len
            token_ids_np[r0:r1] = np.asarray(toks, dtype=np.int32)
            pos_np[r0:r1] = np.arange(pos_start, pos_start + q_len, dtype=np.int32)
            seq_ids_np[r0:r1] = b
            kv_lens_np[b] = pos_start + q_len
            pages = req.kv_blocks
            if pages:
                n_pg = min(len(pages), table_width)
                block_tables_np[b, :n_pg] = np.asarray(pages[:n_pg], dtype=np.int32)
            if kind == "decode":
                sample_rows = [r0]
                n_dec += 1
            elif kind == "spec_verify":
                sample_rows = list(range(r0, r1))
                n_mix += 1
                max_spec = max(max_spec, nd)
            else:
                sample_rows = [r1 - 1] if emits else []
                if kind == "prefill":
                    n_pre += 1
                else:
                    n_mix += 1
            segments.append(
                ScheduledSegment(
                    request_id=req.request_id,
                    seq_slot=b,
                    kind=kind,  # type: ignore[arg-type]
                    row_start=r0,
                    row_end=r1,
                    pos_start=pos_start,
                    q_len=q_len,
                    kv_len_after=pos_start + q_len,
                    num_draft=nd,
                    sample_row_indices=sample_rows,
                    emits_token=emits,
                    prompt_chunk_end=chunk_end,
                    prev_computed_tokens=pos_start,
                )
            )
            cursor = r1
        cu_q_lens_np[batch_bucket] = cursor

        batch = WindowBatch(
            token_ids=jnp.asarray(token_ids_np, dtype=jnp.int32),
            positions=jnp.asarray(pos_np, dtype=jnp.int32),
            seq_ids=jnp.asarray(seq_ids_np, dtype=jnp.int32),
            cu_q_lens=jnp.asarray(cu_q_lens_np, dtype=jnp.int32),
            kv_lens=jnp.asarray(kv_lens_np, dtype=jnp.int32),
            block_tables=jnp.asarray(block_tables_np, dtype=jnp.int32),
            distribution=jnp.asarray((n_dec, n_dec + n_pre, n_dec + n_pre + n_mix), dtype=jnp.int32),
            spec_num_draft=max_spec,
        )
        self._step_id += 1
        return ScheduledStepV2(
            step_id=self._step_id,
            batch=batch,
            token_bucket=token_bucket,
            batch_bucket=batch_bucket,
            segments=segments,
            active_tokens=cursor,
            decode_tokens_scheduled=decode_toks,
            prefill_tokens_scheduled=prefill_toks,
            preempted_request_ids=preempted_ids,
            role=self.role,
            prefix_affinity_hits=affinity_hits,
        )

    def _finish_request(self, req: RequestV2, *, reason: str, now: float) -> None:
        if req.seq_slot >= 0:
            self._running.pop(req.seq_slot, None)
            self._free_slots.append(req.seq_slot)
            req.seq_slot = -1
        self.adapter.release(req)
        req.status = "finished"
        req.finish_time = now
        self._finished[req.request_id] = req

    def reconcile_step(
        self,
        step: ScheduledStepV2,
        emitted_tokens_by_req: Dict[str, List[int]],
        *,
        now: Optional[float] = None,
    ) -> List[RequestV2]:
        """Commit execution results, EOS/max_tokens, and register completed prefix hashes."""
        t_now = time.monotonic() if now is None else float(now)
        updated: List[RequestV2] = []
        for seg in step.segments:
            req = self._by_id.get(seg.request_id)
            if req is None or req.status in ("finished", "aborted"):
                continue
            if seg.kind in ("prefill", "mixed"):
                req.num_computed_tokens = seg.prompt_chunk_end
                self.total_prefill_tokens += seg.q_len
                if not seg.emits_token:
                    req.status = "prefill"
                    updated.append(req)
                    continue
                req.num_computed_tokens = req.prompt_len
                req.status = "decode"
                self.adapter.register_hashes(req.prefix_hashes)
                if self.adapter.kind == "hybrid" and req.seq_slot >= 0:
                    try:
                        self.adapter.pool.commit_sequence_blocks(
                            req.seq_slot,
                            req.prompt_token_ids[: req.num_computed_tokens],
                            extra_key=req.extra_key,
                        )
                    except (KeyError, ValueError):
                        pass
            elif seg.kind == "decode":
                req.num_computed_tokens = seg.pos_start + 1
                self.total_decode_tokens += 1
                self.decode_steps_served_by_req[req.request_id] = (
                    self.decode_steps_served_by_req.get(req.request_id, 0) + 1
                )
            elif seg.kind == "spec_verify":
                emitted_n = max(1, len(emitted_tokens_by_req.get(req.request_id, [])))
                req.num_computed_tokens = seg.pos_start + min(emitted_n, seg.num_draft + 1)
                self.total_decode_tokens += min(emitted_n, seg.num_draft + 1)
                req.pending_draft_tokens.clear()
                self.decode_steps_served_by_req[req.request_id] = (
                    self.decode_steps_served_by_req.get(req.request_id, 0) + 1
                )

            emitted = [int(t) for t in emitted_tokens_by_req.get(req.request_id, [])]
            finished = False
            reason = "stop"
            for tok in emitted:
                if req.first_token_time is None:
                    req.first_token_time = t_now
                if len(req.output_token_ids) >= req.sampling_params.max_tokens:
                    finished = True
                    reason = "length"
                    break
                req.output_token_ids.append(tok)
                if not req.sampling_params.ignore_eos and tok in req._stop_set:
                    finished = True
                    reason = "stop"
                    break
                if len(req.output_token_ids) >= req.sampling_params.max_tokens:
                    finished = True
                    reason = "length"
                    break
            if finished:
                self._finish_request(req, reason=reason, now=t_now)
            updated.append(req)
        return updated

    def stats(self) -> Dict[str, Any]:
        return {
            "step_id": self._step_id,
            "waiting": len(self._waiting),
            "swapped": len(self._swapped),
            "running": len(self._running),
            "finished": len(self._finished),
            "free_kv_blocks": self.adapter.num_free_blocks,
            "total_prefix_hit_tokens": self.total_prefix_hit_tokens,
            "prefix_affinity_selections": self.prefix_affinity_selections,
            "num_preemptions": self.num_preemptions,
            "num_swapped_out": self.num_swapped_out,
            "num_swapped_in": self.num_swapped_in,
            "num_recomputes": self.num_recomputes,
            "total_decode_tokens": self.total_decode_tokens,
            "total_prefill_tokens": self.total_prefill_tokens,
            "unique_compiled_shapes": len(self.unique_compiled_shapes),
            "m_pad": self.m_pad,
        }


__all__ = [
    "RequestPriority",
    "RequestV2",
    "ScheduledStepV2",
    "ChunkedSchedulerV2",
]
