"""Basalt Row-Tagged Window Continuous Batching + vLLM Chunked Prefill + APC v1.

Unifies chunked prefill, active decode, and speculative verification into a
single static-bucketed ``WindowBatch`` matching ``docs/ARCHITECTURE.md`` §2.2
and ``trill.models.base.WindowBatch``.

Includes async host scheduler reconciliation mirroring vLLM-TPU's
``_pre_async_results`` / ``_modify_prev_results`` pattern so step T can be
scheduled on host CPU while step T-1 executes on TPU.
"""
from __future__ import annotations

import math
import secrets
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Deque, Dict, List, Literal, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from trill.config import DEFAULT_BATCH_BUCKETS, DEFAULT_TOKEN_BUCKETS
from trill.memory.kv_pool import HybridPagePool
from trill.models.base import WindowBatch
from trill.runtime.sampler import SamplingParams


def select_bucket(
    n: int,
    buckets: Sequence[int] = DEFAULT_TOKEN_BUCKETS,
    *,
    allow_overflow: bool = False,
) -> int:
    """Return the smallest static bucket >= n."""
    if n <= 0:
        return int(buckets[0])
    for b in sorted(buckets):
        if b >= n:
            return int(b)
    if allow_overflow:
        return int(max(buckets))
    raise ValueError(f"Value {n} exceeds largest static bucket {max(buckets)}")


def select_batch_bucket(
    n_seqs: int,
    buckets: Sequence[int] = DEFAULT_BATCH_BUCKETS,
) -> int:
    """Return the smallest static batch-slot bucket >= n_seqs."""
    return select_bucket(n_seqs, buckets)


@dataclass
class RequestState:
    """Mutable scheduler state for one generation request."""

    request_id: str
    prompt_token_ids: List[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    extra_key: Optional[bytes | str] = None
    status: Literal["waiting", "prefill", "decode", "finished", "aborted"] = "waiting"
    seq_slot: int = -1
    output_token_ids: List[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    num_prefill_hit_tokens: int = 0
    kv_blocks: List[int] = field(default_factory=list)
    swa_blocks: List[int] = field(default_factory=list)
    recurrent_slot: Optional[int] = None
    pending_draft_tokens: List[int] = field(default_factory=list)
    pending_draft_confs: List[float] = field(default_factory=list)
    pending_suffix_match_len: int = 0
    arrival_time: float = field(default_factory=time.monotonic)
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    finish_reason: Optional[str] = None
    error: Optional[BaseException] = None  # what ended the request, if a step it was part of failed
    # Internal bookkeeping for async host reconciliation.
    _placeholder_active: bool = False
    _placeholder_prev_computed: int = 0
    _last_emitted_count: int = 0
    _cached_sparse_indices: Any = None
    _stop_set: frozenset[int] = field(init=False, repr=False)
    seed: int = field(init=False, repr=False)
    order: int = 0            # arrival number; the scheduler preempts the newest request first
    resume_outputs: int = 0   # generated tokens whose KV was dropped by a preemption and must be prefilled again

    def __post_init__(self) -> None:
        self.prompt_token_ids = [int(t) for t in self.prompt_token_ids]
        self._stop_set = frozenset(int(s) for s in self.sampling_params.stop_token_ids)
        given = self.sampling_params.seed
        self.seed = secrets.randbits(31) if given is None else int(given)

    @property
    def all_token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def total_len(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def prefill_len(self) -> int:
        """Tokens to prefill before decoding: the prompt, plus earlier output after a preemption."""
        return len(self.prompt_token_ids) + self.resume_outputs

    @property
    def prefill_token_ids(self) -> List[int]:
        return self.all_token_ids[: self.prefill_len] if self.resume_outputs else self.prompt_token_ids

    @property
    def prompt_remaining(self) -> int:
        return max(0, self.prefill_len - self.num_computed_tokens)

    @property
    def is_prefilling(self) -> bool:
        return self.num_computed_tokens < self.prefill_len

    @property
    def remaining_output_budget(self) -> int:
        return max(0, self.sampling_params.max_tokens - len(self.output_token_ids))

    @property
    def is_done(self) -> bool:
        return self.status in ("finished", "aborted")


@dataclass
class ScheduledSegment:
    """Metadata describing one request's contiguous rows inside a ``WindowBatch``."""

    request_id: str
    seq_slot: int
    kind: Literal["decode", "prefill", "mixed", "spec_verify"]
    row_start: int
    row_end: int
    pos_start: int
    q_len: int
    kv_len_after: int
    num_draft: int
    sample_row_indices: List[int]
    emits_token: bool
    placeholder_added: bool = False
    prompt_chunk_end: int = 0
    prev_computed_tokens: int = 0


@dataclass
class ScheduledStep:
    """One compiled-shape execution step produced by ``ContinuousBatchScheduler``."""

    step_id: int
    batch: WindowBatch
    token_bucket: int
    batch_bucket: int
    segments: List[ScheduledSegment]
    active_tokens: int
    spec_num_draft: int
    is_decode_only: bool
    distribution: Tuple[int, int, int]
    prev_token_ids: np.ndarray
    placeholder_request_ids: List[str] = field(default_factory=list)


class ContinuousBatchScheduler:
    """Row-tagged window continuous batching scheduler with chunked prefill & APC v1."""

    def __init__(
        self,
        page_pool: HybridPagePool,
        *,
        max_num_seqs: int = 16,
        max_model_len: int = 131072,
        max_tokens_per_step: int = 2048,
        prefill_chunk_size: Optional[int] = None,
        token_buckets: Sequence[int] = DEFAULT_TOKEN_BUCKETS,
        batch_buckets: Sequence[int] = DEFAULT_BATCH_BUCKETS,
        needs_recurrent: bool = False,
        needs_swa: bool = False,
        has_mrope: bool = False,
        sliding_window: Optional[int] = None,
        bos_token_id: int = 0,
    ) -> None:
        self.page_pool = page_pool
        self.max_num_seqs = int(max_num_seqs)
        self.max_model_len = int(max_model_len)
        self.token_buckets = tuple(sorted(int(b) for b in token_buckets))
        self.batch_buckets = tuple(sorted(int(b) for b in batch_buckets))
        self.max_tokens_per_step = int(min(max_tokens_per_step, self.token_buckets[-1]))
        self.prefill_chunk_size = (
            int(prefill_chunk_size) if prefill_chunk_size is not None else self.max_tokens_per_step
        )
        self.needs_recurrent = bool(needs_recurrent)
        self.needs_swa = bool(needs_swa)
        self.has_mrope = bool(has_mrope)
        self.sliding_window = sliding_window
        self.bos_token_id = int(bos_token_id)

        self.max_pages_per_seq = max(1, math.ceil(self.max_model_len / self.page_pool.page_size))
        self._waiting: Deque[RequestState] = deque()
        self._running: Dict[int, RequestState] = {}  # seq_slot -> RequestState
        self._by_id: Dict[str, RequestState] = {}
        self._finished: Dict[str, RequestState] = {}
        self._free_slots: List[int] = list(range(self.max_num_seqs - 1, -1, -1))
        self._step_counter: int = 0
        self._arrivals: int = 0
        self._inflight_steps: Deque[ScheduledStep] = deque()

        # Telemetry.
        self.total_prefix_hit_tokens: int = 0
        self.total_prefill_tokens: int = 0
        self.total_decode_tokens: int = 0
        self.total_steps_scheduled: int = 0
        self.total_requests_completed: int = 0
        self.total_preemptions: int = 0

    # ------------------------------------------------------------------
    # Request lifecycle
    # ------------------------------------------------------------------
    def add_request(self, req: RequestState) -> RequestState:
        """Enqueue a new request (fails loudly if request exceeds context limit)."""
        if req.prompt_len == 0:
            raise ValueError(f"Request {req.request_id} has empty prompt_token_ids")
        if req.prompt_len >= self.max_model_len:
            raise ValueError(
                f"Request {req.request_id} prompt length {req.prompt_len} >= max_model_len {self.max_model_len}"
            )
        if req.request_id in self._by_id:
            raise ValueError(f"Duplicate request_id: {req.request_id}")
        pages = math.ceil((req.prompt_len + 1) / self.page_pool.page_size)
        pages += self.page_pool.swa_pages_per_seq if self.needs_swa else 0
        if pages > self.page_pool.num_blocks:
            # It would wait at the head of the queue forever and block everyone behind it.
            raise ValueError(f"Request {req.request_id} needs {pages} KV pages, the pool has {self.page_pool.num_blocks}")
        room = self.max_model_len - req.prompt_len
        if req.sampling_params.max_tokens > room:
            # Page tables end at max_model_len; tokens behind it would silently lose their pages.
            req.sampling_params = replace(req.sampling_params, max_tokens=room)
        self._arrivals += 1
        req.order = self._arrivals
        req.status = "waiting"
        self._waiting.append(req)
        self._by_id[req.request_id] = req
        return req

    def abort_request(self, request_id: str) -> bool:
        """Abort a waiting or running request and immediately reclaim its resources."""
        req = self._by_id.get(request_id)
        if req is None or req.is_done:
            return False
        if req.status == "waiting":
            try:
                self._waiting.remove(req)
            except ValueError:
                pass
            req.status = "aborted"
            req.finish_reason = "abort"
            req.finish_time = time.monotonic()
            self._remember(req)
            return True
        self._release_request(req, status="aborted", finish_reason="abort")
        return True

    def get_request(self, request_id: str) -> Optional[RequestState]:
        return self._by_id.get(request_id)

    @property
    def num_waiting(self) -> int:
        return len(self._waiting)

    @property
    def num_running(self) -> int:
        return len(self._running)

    @property
    def has_work(self) -> bool:
        return bool(self._waiting or self._running)

    @property
    def has_inflight(self) -> bool:
        return bool(self._inflight_steps)

    def _allocate_slot(self) -> int:
        # Always hand out lowest free slot so running slots stay compact near 0..B_pad-1.
        self._free_slots.sort(reverse=True)
        return self._free_slots.pop()

    def _admit_waiting(self) -> None:
        """Admit waiting requests using HybridPagePool (APC v1 prefix hit!)."""
        while self._waiting and self._free_slots:
            req = self._waiting[0]
            # Peek whether enough blocks/slots exist before popping.
            ids = req.prefill_token_ids
            est_blocks = math.ceil(len(ids) / self.page_pool.page_size)
            if self.needs_swa:
                est_blocks += self.page_pool.swa_pages_per_seq
            if self.needs_recurrent and self.page_pool.num_free_recurrent_slots == 0:
                break
            if req.resume_outputs and est_blocks + len(self._running) > self.page_pool.num_free_blocks:
                break  # it was preempted for lack of pages: come back once the others have room to grow
            # Try allocation (APC hit may reduce required new blocks substantially!).
            slot = self._allocate_slot()
            try:
                alloc = self.page_pool.allocate_for_sequence(
                    slot,
                    ids,
                    extra_key=req.extra_key,
                    needs_recurrent=self.needs_recurrent,
                    needs_swa=self.needs_swa,
                )
            except RuntimeError:
                self._free_slots.append(slot)
                # Stop admitting if we cannot fit head-of-line (avoid starving it).
                if est_blocks > 0:
                    break
                continue

            self._waiting.popleft()
            req.seq_slot = slot
            req.kv_blocks = list(alloc.kv_blocks)
            req.swa_blocks = list(alloc.swa_blocks)
            req.recurrent_slot = alloc.recurrent_slot
            # On hybrid recurrent models (GDN/GDP) and circular-ring SWA models
            # (Muse Glimmer pos % sliding_window), KV pages alone cannot safely
            # be reused once recurrent state diverges or ring wrap overwrites
            # early prefix blocks in-place.
            if self.needs_recurrent or self.needs_swa:
                req.num_prefill_hit_tokens = 0
                req.num_computed_tokens = 0
            else:
                req.num_prefill_hit_tokens = alloc.hit_tokens
                # Always recompute at least the last prompt token so logits are produced
                # to emit the first generated token (standard APC v1 rule!).
                if alloc.hit_tokens >= len(ids):
                    req.num_computed_tokens = max(0, len(ids) - 1)
                else:
                    req.num_computed_tokens = alloc.hit_tokens
            self.total_prefix_hit_tokens += req.num_computed_tokens
            req.status = "prefill" if req.is_prefilling else "decode"
            self._running[slot] = req

    def _ensure_kv_capacity(self, req: RequestState, required_total_tokens: int) -> bool:
        """Grow KV blocks lazily as a sequence decodes across page boundaries."""
        needed_blocks = math.ceil(required_total_tokens / self.page_pool.page_size)
        missing = needed_blocks - len(req.kv_blocks)
        if missing <= 0:
            return True
        if missing > self.page_pool.num_free_blocks:
            return False
        new_blocks = self.page_pool.allocate_blocks(missing, is_swa=False)
        req.kv_blocks.extend(new_blocks)
        # Keep HybridPagePool's SequenceAllocation metadata in sync.
        alloc = self.page_pool._seq_allocs.get(req.seq_slot)
        if alloc is not None:
            alloc.kv_blocks.extend(new_blocks)
        return True

    def reserve(self, req: RequestState, tokens: int) -> int:
        """Make room for up to ``tokens`` more KV entries of a running request and return how many fit.

        When the pool is empty, requests that arrived later give way first, so the oldest one always finishes and
        the engine cannot stall. 0 means ``req`` itself gave way: it went back to the queue, or it is alone and the
        whole pool cannot hold it, in which case it ends with reason "length".
        """
        page = self.page_pool.page_size
        while True:
            fits = (len(req.kv_blocks) + self.page_pool.num_free_blocks) * page - req.num_computed_tokens
            if fits > 0:
                grant = min(tokens, fits)
                self._ensure_kv_capacity(req, req.num_computed_tokens + grant)
                return grant
            newer = [r for r in self._running.values() if r.order > req.order]
            if newer:
                self._preempt(max(newer, key=lambda r: r.order))
            elif len(self._running) > 1:
                self._preempt(req)
                return 0
            else:
                self._release_request(req, status="finished", finish_reason="length")
                return 0

    def _preempt(self, req: RequestState) -> None:
        """Drop a request's KV and queue it to be recomputed. Its tokens and its random stream are kept."""
        self._leave_slot(req, reusable=True)
        req.kv_blocks, req.swa_blocks, req.recurrent_slot = [], [], None
        req.pending_draft_tokens.clear()
        req.pending_draft_confs.clear()
        req.resume_outputs = len(req.output_token_ids)
        req.num_computed_tokens = 0
        req.status = "waiting"
        self._waiting.appendleft(req)
        self.total_preemptions += 1

    def _leave_slot(self, req: RequestState, *, reusable: bool) -> None:
        """Give back the slot and pages; ``reusable`` keeps complete blocks in the prefix cache."""
        if reusable and self.page_pool.enable_prefix_caching and not self.needs_recurrent and not self.needs_swa:
            all_ids = req.all_token_ids
            valid_len = min(req.num_computed_tokens, len(all_ids))
            if valid_len >= self.page_pool.page_size:
                try:
                    self.page_pool.commit_sequence_blocks(req.seq_slot, all_ids[:valid_len], extra_key=req.extra_key)
                except KeyError:
                    pass
        self._running.pop(req.seq_slot, None)
        self.page_pool.release_sequence(req.seq_slot)
        self._free_slots.append(req.seq_slot)
        req.seq_slot = -1

    def _release_request(
        self,
        req: RequestState,
        *,
        status: Literal["finished", "aborted"],
        finish_reason: str,
    ) -> None:
        if req.seq_slot >= 0:
            self._leave_slot(req, reusable=status == "finished")
        req.status = status
        req.finish_reason = finish_reason
        req.finish_time = time.monotonic()
        req.pending_draft_tokens.clear()
        req.pending_draft_confs.clear()
        self._remember(req)
        if status == "finished":
            self.total_requests_completed += 1

    def _remember(self, req: RequestState) -> None:
        """Keep the most recent finished requests for lookups; a long-running server must forget the rest."""
        self._finished[req.request_id] = req
        while len(self._finished) > 1024:
            self._by_id.pop(self._finished.pop(next(iter(self._finished))).request_id, None)

    # ------------------------------------------------------------------
    # Static-bucketed Row-Tagged Window Builder
    # ------------------------------------------------------------------
    def _build_block_tables(self, batch_bucket: int) -> np.ndarray:
        """Build padded [B_pad, max_pages_cap] physical page table."""
        max_len_used = 1
        for req in self._running.values():
            max_len_used = max(max_len_used, len(req.kv_blocks), len(req.swa_blocks))
        # Clamp width cleanly to static pool capacity / max_pages_per_seq.
        max_pages = min(self.max_pages_per_seq, max(max_len_used, 1))
        # Use stable page-table width rounded to power-of-2 / min 16 to avoid XLA churn.
        table_width = min(
            self.max_pages_per_seq,
            max(16, 1 << (max_pages - 1).bit_length()),
        )
        tables = np.zeros((batch_bucket, table_width), dtype=np.int32)
        for slot, req in self._running.items():
            if slot >= batch_bucket:
                continue
            pages = req.kv_blocks if req.kv_blocks else req.swa_blocks
            if pages:
                n = min(len(pages), table_width)
                tables[slot, :n] = np.asarray(pages[:n], dtype=np.int32)
        return tables

    def schedule_step(
        self,
        *,
        max_tokens_budget: Optional[int] = None,
        use_async_placeholder: bool = False,
        allow_spec_verify: bool = True,
        force_batch_bucket: Optional[int] = None,
        force_token_bucket: Optional[int] = None,
    ) -> Optional[ScheduledStep]:
        """Schedule active decode, spec-verify, and chunked-prefill into ONE WindowBatch.

        Maintains strictly non-decreasing ``cu_q_lens`` across slot indices
        ``0..B_pad-1`` so ``trill.models.base.causal_depthwise_conv1d_window``
        and paged KV writes index identically with zero glue hacks.
        """
        self._admit_waiting()
        if not self._running:
            return None

        budget = self.max_tokens_per_step if max_tokens_budget is None else min(
            int(max_tokens_budget), self.max_tokens_per_step
        )

        # Prioritize running decode/spec requests first (low TTFT/ITL jitter),
        # then allocate remaining token budget to chunked prefill requests.
        active_slots = sorted(self._running.keys())
        planned: Dict[int, Tuple[str, List[int], int, int, int, bool]] = {}
        # value: (kind, tokens, pos_start, num_draft, prompt_chunk_end, emits_token)
        remaining = budget

        # First pass: decode & speculative verify requests, oldest first. Making room only ever preempts newer
        # requests, so nothing that is already planned can lose its pages.
        for req in sorted(self._running.values(), key=lambda r: r.order):
            slot = req.seq_slot
            if slot < 0 or req.is_prefilling or remaining <= 0:
                continue
            if req.remaining_output_budget <= 0:
                self._release_request(req, status="finished", finish_reason="length")
                continue

            # Determine speculative draft count if attached and budget allows.
            draft_toks = req.pending_draft_tokens if allow_spec_verify else []
            if draft_toks and (1 + len(draft_toks)) <= remaining and (
                req.num_computed_tokens + 1 + len(draft_toks) <= self.max_model_len
            ):
                k = len(draft_toks)
                if not self._ensure_kv_capacity(req, req.num_computed_tokens + 1 + k):
                    k = 0
                    draft_toks = []
            else:
                k = 0

            last_confirmed_tok = req.output_token_ids[-1] if req.output_token_ids else req.prompt_token_ids[-1]
            # Wait: after finishing prefill of prompt [0..P-1], token P-1 already produced
            # output_token_ids[0], so num_computed_tokens == P - 1 + len(output_token_ids)!
            # Therefore the next input token to feed is output_token_ids[-1] (the newest token)!
            if k > 0:
                seg_toks = [last_confirmed_tok] + [int(t) for t in draft_toks[:k]]
                pos_start = req.num_computed_tokens
                planned[slot] = ("spec_verify", seg_toks, pos_start, k, req.prompt_len, True)
                remaining -= len(seg_toks)
            else:
                if not self.reserve(req, 1):
                    continue
                pos_start = req.num_computed_tokens
                planned[slot] = ("decode", [last_confirmed_tok], pos_start, 0, req.prompt_len, True)
                remaining -= 1

        # Second pass: chunked prefill requests using remaining budget.
        for slot in active_slots:
            req = self._running.get(slot)
            if req is None or slot in planned or remaining <= 0 or not req.is_prefilling:
                continue
            chunk_len = min(req.prompt_remaining, self.prefill_chunk_size, remaining)
            if chunk_len <= 0:
                continue
            pos_start = req.num_computed_tokens
            chunk_end = pos_start + chunk_len
            if not self._ensure_kv_capacity(req, chunk_end):
                continue
            seg_toks = req.prefill_token_ids[pos_start:chunk_end]
            emits = chunk_end == req.prefill_len
            kind: Literal["prefill", "mixed"] = "prefill" if pos_start == 0 else "mixed"
            planned[slot] = (kind, seg_toks, pos_start, 0, chunk_end, emits)
            remaining -= chunk_len

        if not planned:
            return None

        # Assemble WindowBatch strictly sorted by seq_slot so cu_q_lens is monotone.
        ordered_slots = sorted(planned.keys())
        max_slot_needed = ordered_slots[-1] + 1
        batch_bucket = (
            force_batch_bucket
            if force_batch_bucket is not None
            else select_batch_bucket(max_slot_needed, self.batch_buckets)
        )
        batch_bucket = max(batch_bucket, max_slot_needed)

        total_tokens = sum(len(planned[s][1]) for s in ordered_slots)
        token_bucket = (
            force_token_bucket
            if force_token_bucket is not None
            else select_bucket(total_tokens, self.token_buckets)
        )
        token_bucket = max(token_bucket, total_tokens)

        token_ids_np = np.zeros((token_bucket,), dtype=np.int32)
        prev_token_ids_np = np.full((token_bucket,), self.bos_token_id, dtype=np.int32)
        pos_1d_np = np.zeros((token_bucket,), dtype=np.int32)
        seq_ids_np = np.full((token_bucket,), -1, dtype=np.int32)
        cu_q_lens_np = np.zeros((batch_bucket + 1,), dtype=np.int32)
        kv_lens_np = np.zeros((batch_bucket,), dtype=np.int32)

        # Populate existing kv_lens for idle running slots too.
        for slot, req in self._running.items():
            if slot < batch_bucket:
                kv_lens_np[slot] = req.num_computed_tokens

        segments: List[ScheduledSegment] = []
        placeholder_ids: List[str] = []
        n_decode = 0
        n_prefill = 0
        n_mixed = 0
        max_spec_draft = 0
        cursor = 0

        for b in range(batch_bucket):
            cu_q_lens_np[b] = cursor
            if b not in planned:
                continue
            kind, seg_toks, pos_start, num_draft, chunk_end, emits = planned[b]
            req = self._running[b]
            q_len = len(seg_toks)
            row_start = cursor
            row_end = cursor + q_len
            token_ids_np[row_start:row_end] = np.asarray(seg_toks, dtype=np.int32)
            pos_1d_np[row_start:row_end] = np.arange(pos_start, pos_start + q_len, dtype=np.int32)
            seq_ids_np[row_start:row_end] = b
            kv_len_after = pos_start + q_len
            kv_lens_np[b] = kv_len_after

            # Fill prev_token_ids for Host PLE bigram/trigram hashing.
            all_ids = req.all_token_ids
            for off in range(q_len):
                abs_pos = pos_start + off
                if off > 0:
                    prev_token_ids_np[row_start + off] = seg_toks[off - 1]
                elif abs_pos > 0 and abs_pos - 1 < len(all_ids):
                    prev_token_ids_np[row_start + off] = all_ids[abs_pos - 1]
                else:
                    prev_token_ids_np[row_start + off] = self.bos_token_id

            if kind == "spec_verify":
                sample_rows = list(range(row_start, row_end))
                n_mixed += 1
                max_spec_draft = max(max_spec_draft, num_draft)
            elif kind == "decode":
                sample_rows = [row_start]
                n_decode += 1
            else:
                sample_rows = [row_end - 1] if emits else []
                if kind == "prefill":
                    n_prefill += 1
                else:
                    n_mixed += 1

            placeholder_added = False
            if use_async_placeholder and emits and kind in ("decode", "spec_verify"):
                req._placeholder_active = True
                req._placeholder_prev_computed = req.num_computed_tokens
                # Optimistically advance by 1 placeholder token so step T+1 can be prepared.
                req.num_computed_tokens += 1
                placeholder_added = True
                placeholder_ids.append(req.request_id)

            segments.append(
                ScheduledSegment(
                    request_id=req.request_id,
                    seq_slot=b,
                    kind=kind,  # type: ignore[arg-type]
                    row_start=row_start,
                    row_end=row_end,
                    pos_start=pos_start,
                    q_len=q_len,
                    kv_len_after=kv_len_after,
                    num_draft=num_draft,
                    sample_row_indices=sample_rows,
                    emits_token=emits,
                    placeholder_added=placeholder_added,
                    prompt_chunk_end=chunk_end,
                    prev_computed_tokens=pos_start,
                )
            )
            cursor = row_end

        cu_q_lens_np[batch_bucket] = cursor

        if self.has_mrope:
            positions_np = np.broadcast_to(pos_1d_np[None, :], (3, token_bucket)).copy()
        else:
            positions_np = pos_1d_np

        distribution_tup = (n_decode, n_decode + n_prefill, n_decode + n_prefill + n_mixed)
        block_tables_np = self._build_block_tables(batch_bucket)

        batch = WindowBatch(
            token_ids=jnp.asarray(token_ids_np, dtype=jnp.int32),
            positions=jnp.asarray(positions_np, dtype=jnp.int32),
            seq_ids=jnp.asarray(seq_ids_np, dtype=jnp.int32),
            cu_q_lens=jnp.asarray(cu_q_lens_np, dtype=jnp.int32),
            kv_lens=jnp.asarray(kv_lens_np, dtype=jnp.int32),
            block_tables=jnp.asarray(block_tables_np, dtype=jnp.int32),
            distribution=jnp.asarray(distribution_tup, dtype=jnp.int32),
            ple_embeddings=None,
            spec_num_draft=max_spec_draft,
            cached_sparse_indices=None,
        )

        self._step_counter += 1
        self.total_steps_scheduled += 1
        step = ScheduledStep(
            step_id=self._step_counter,
            batch=batch,
            token_bucket=token_bucket,
            batch_bucket=batch_bucket,
            segments=segments,
            active_tokens=cursor,
            spec_num_draft=max_spec_draft,
            is_decode_only=(n_prefill == 0 and n_mixed == 0 and n_decode > 0),
            distribution=distribution_tup,
            prev_token_ids=prev_token_ids_np,
            placeholder_request_ids=placeholder_ids,
        )
        if placeholder_ids:
            self._inflight_steps.append(step)
        return step

    def reconcile_step(
        self,
        step: ScheduledStep,
        emitted_tokens_by_req: Dict[str, List[int]],
        *,
        n_accepted_by_req: Optional[Dict[str, int]] = None,
        sparse_indices_by_req: Optional[Dict[str, Any]] = None,
    ) -> List[RequestState]:
        """Apply true TPU execution results to scheduled requests and update APC/EOS.

        Reconciles any optimistic async placeholder added during ``schedule_step``
        with true accepted token counts and committed KV/EOS state.
        """
        if self._inflight_steps and self._inflight_steps[0].step_id == step.step_id:
            self._inflight_steps.popleft()

        updated: List[RequestState] = []
        now = time.monotonic()

        for seg in step.segments:
            req = self._by_id.get(seg.request_id)
            if req is None or req.is_done:
                continue

            # Undo optimistic placeholder before committing authoritative results.
            if seg.placeholder_added and req._placeholder_active:
                req.num_computed_tokens = req._placeholder_prev_computed
                req._placeholder_active = False

            if sparse_indices_by_req is not None and seg.request_id in sparse_indices_by_req:
                req._cached_sparse_indices = sparse_indices_by_req[seg.request_id]

            if seg.kind in ("prefill", "mixed"):
                req.num_computed_tokens = seg.prompt_chunk_end
                self.total_prefill_tokens += seg.q_len
                if (
                    self.page_pool.enable_prefix_caching
                    and not self.needs_recurrent
                    and not self.needs_swa
                    and req.seq_slot >= 0
                ):
                    if req.num_computed_tokens >= self.page_pool.page_size:
                        self.page_pool.commit_sequence_blocks(
                            req.seq_slot,
                            req.prefill_token_ids[: req.num_computed_tokens],
                            extra_key=req.extra_key,
                        )
                if not seg.emits_token:
                    req.status = "prefill"
                    updated.append(req)
                    continue
                # Final prefill chunk emits the very first output token;
                # note that last prompt token [P-1] is now computed, so leave
                # num_computed_tokens == prompt_len - 1? Wait:
                # We already fed token P-1 and wrote its KV at position P-1!
                # Next decode step feeds output_token_ids[0] at position P!
                # So num_computed_tokens == prompt_len is exact!
                req.num_computed_tokens = req.prefill_len
                req.status = "decode"

            elif seg.kind == "decode":
                req.num_computed_tokens = seg.pos_start + 1
                self.total_decode_tokens += 1

            elif seg.kind == "spec_verify":
                n_acc = (
                    int(n_accepted_by_req[seg.request_id])
                    if n_accepted_by_req and seg.request_id in n_accepted_by_req
                    else max(0, len(emitted_tokens_by_req.get(seg.request_id, [])) - 1)
                )
                n_acc = max(0, min(n_acc, seg.num_draft))
                # Confirmed tokens in KV = pos_start + (n_acc + 1):
                # position pos_start held last confirmed token; pos_start+1..pos_start+n_acc
                # held the n_acc accepted draft tokens! Rejected tail slots get overwritten.
                req.num_computed_tokens = seg.pos_start + n_acc + 1
                self.total_decode_tokens += n_acc + 1
                req.pending_draft_tokens.clear()
                req.pending_draft_confs.clear()

            # Append emitted tokens and enforce stop IDs / max_tokens.
            emitted = [int(t) for t in emitted_tokens_by_req.get(seg.request_id, [])]
            req._last_emitted_count = 0
            finished = False
            finish_reason = "stop"
            for tok in emitted:
                if req.first_token_time is None:
                    req.first_token_time = now
                if len(req.output_token_ids) >= req.sampling_params.max_tokens:
                    finished = True
                    finish_reason = "length"
                    break
                req.output_token_ids.append(tok)
                req._last_emitted_count += 1
                if not req.sampling_params.ignore_eos and tok in req._stop_set:
                    finished = True
                    finish_reason = "stop"
                    break
                if len(req.output_token_ids) >= req.sampling_params.max_tokens:
                    finished = True
                    finish_reason = "length"
                    break

            # Incrementally commit completed full blocks during long decode too.
            if (
                not finished
                and self.page_pool.enable_prefix_caching
                and not self.needs_recurrent
                and not self.needs_swa
                and req.seq_slot >= 0
                and req.num_computed_tokens >= self.page_pool.page_size
            ):
                all_ids = req.all_token_ids
                commit_len = min(req.num_computed_tokens, len(all_ids))
                if commit_len >= self.page_pool.page_size:
                    self.page_pool.commit_sequence_blocks(
                        req.seq_slot,
                        all_ids[:commit_len],
                        extra_key=req.extra_key,
                    )

            if finished:
                self._release_request(req, status="finished", finish_reason=finish_reason)
            updated.append(req)

        return updated

    def clear_prefix_cache(self) -> int:
        """Evict all zero-ref cached APC blocks."""
        return self.page_pool.reset_prefix_cache()

    def stats(self) -> Dict[str, Any]:
        pool_stats = self.page_pool.stats()
        return {
            "waiting": len(self._waiting),
            "running": len(self._running),
            "completed": self.total_requests_completed,
            "preemptions": self.total_preemptions,
            "prefix_cache_hit_rate": self.total_prefix_hit_tokens / max(1, self.total_prefix_hit_tokens + self.total_prefill_tokens),
            "inflight_steps": len(self._inflight_steps),
            "steps_scheduled": self.total_steps_scheduled,
            "prefix_hit_tokens": self.total_prefix_hit_tokens,
            "prefill_tokens": self.total_prefill_tokens,
            "decode_tokens": self.total_decode_tokens,
            "kv_pool": pool_stats,
        }
