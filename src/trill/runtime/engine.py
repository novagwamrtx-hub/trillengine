"""TrillEngine: TPU v6e-1 runtime orchestration, bucketed JIT, & continue_decode.

Integrates:
- TPU v6e-1 environment setup (`configure_tpu_env`) + persistent XLA cache
- Static shape bucket precompilation (`warmup_buckets`) using
  `jax.jit(..., donate_argnums=...)` so KV/GDN/expert-slot buffers update
  strictly in-place in HBM
- Fused on-device `continue_decode` loop (`jax.lax.while_loop` running K=8
  steps per host dispatch with `_ALL_DONE_CHECK_EVERY = 8` via `jax.lax.cond`)
- Host PLE step-start gather hook (Qwen4 20.48B host table)
- Project Maya `HeatTable` step-boundary expert promotion (Mistral 5 Nano)
- Thread-safe sync & async streaming API (`generate`, `generate_stream`,
  `pause`, `wake`, `get_metrics`, `clear_prefix_cache`)
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import threading
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any, AsyncIterator, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.config import EngineConfig, configure_tpu_env
from trill.memory.expert_tier import TieredExpertManager
from trill.memory.kv_pool import HybridPagePool
from trill.models.base import (
    ForwardOutput,
    HybridCacheState,
    TieredExpertSlots,
    TrillModel,
    WindowBatch,
)
from trill.runtime.detokenize import IncrementalDecoder
from trill.runtime.device_sampling import sample_rows
from trill.runtime.fair_gate import FairGate
from trill.runtime.sampler import (
    BatchedSamplingParams,
    SamplingParams,
)
from trill.runtime.scheduler import (
    ContinuousBatchScheduler,
    RequestState,
    ScheduledStep,
    select_batch_bucket,
)
from trill.runtime.spec_decode import (
    DraftPolicy,
    SuffixLookupDrafter,
)


@dataclass(frozen=True)
class GenerationChunk:
    """One streamed delta emitted by `TrillEngine.generate_stream`."""

    request_id: str
    token_ids: List[int]
    text: str = ""
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prefix_hit_tokens: int = 0
    prefill_progress: Optional[float] = None


@dataclass(frozen=True)
class GenerationOutput:
    """Final output returned by `TrillEngine.generate`."""

    request_id: str
    prompt_token_ids: List[int]
    output_token_ids: List[int]
    text: str = ""
    finish_reason: str = "length"
    prefix_hit_tokens: int = 0
    ttft_ms: Optional[float] = None
    total_ms: float = 0.0
    spec_accepted_tokens: int = 0
    spec_drafted_tokens: int = 0


def _read_hbm_memory_stats() -> Dict[str, int]:
    """Query device memory stats safely on both TPU and CPU backends."""
    try:
        dev = jax.devices()[0]
        stats = dev.memory_stats()
        if stats:
            return {
                "bytes_in_use": int(stats.get("bytes_in_use", 0)),
                "bytes_limit": int(stats.get("bytes_limit", 0)),
                "peak_bytes_in_use": int(stats.get("peak_bytes_in_use", 0)),
            }
    except Exception:
        pass
    return {"bytes_in_use": 0, "bytes_limit": 0, "peak_bytes_in_use": 0}


def _penalise_and_sample(
    logits: jax.Array,          # [N, V]
    keys: jax.Array,            # u32[N, 2]
    positions: jax.Array,       # i32[N]: position of the token each row produces
    sampling: BatchedSamplingParams,
    present: Optional[jax.Array],  # bool[N, V] tokens under the presence penalty, or None when nobody uses it
) -> jax.Array:
    """Sample one token per row. The noise depends on (seed, position) only, so a request with a seed gives the
    same text alone or batched, stepwise or in a burst, and before or after a preemption."""
    lg = logits.astype(jnp.float32)
    if present is not None:
        lg = jnp.where(present, lg - sampling.presence_penalties[:, None], lg)
    return sample_rows(
        lg, keys=keys, positions=positions, temperature=sampling.temperatures, top_k=sampling.top_ks,
        top_p=sampling.top_ps, min_p=sampling.min_ps,
    )


@jax.jit
def _sample_selected_rows(logits, rows, keys, positions, sampling, present):
    return _penalise_and_sample(logits[rows], keys, positions, sampling, present)


def build_continue_decode_fn(
    model_forward: Callable[[Any, WindowBatch, HybridCacheState, Optional[TieredExpertSlots]], ForwardOutput],
    *,
    num_steps: int = 8,
    eos_check_every: int = 8,
    donate_cache: bool = True,
    has_mrope: bool = False,
):
    """Compile a fused on-device `continue_decode` loop via `jax.lax.while_loop`.

    Executes up to `num_steps` single-token decode steps per host dispatch. `max_steps` shortens a burst
    without a new compilation, so the last tokens of a reply reuse the same program. `eos_check_every` is
    accepted for compatibility: the all-done test is one reduction over `B` flags, far cheaper than running the
    model for up to seven more steps after every request has finished, so it now runs each step.
    """
    del eos_check_every
    k_steps = max(1, int(num_steps))

    def _body(
        params: Any,
        cache_state: HybridCacheState,
        tiered_slots: Optional[TieredExpertSlots],
        last_tokens: jax.Array,      # i32[B]
        positions: jax.Array,        # i32[B]
        kv_lens: jax.Array,          # i32[B]
        block_tables: jax.Array,     # i32[B, MAX_PAGES]
        active_mask: jax.Array,      # bool[B]
        stop_token_ids: jax.Array,   # i32[S] or i32[B, S] (padded with -1)
        remaining_steps: jax.Array,  # i32[B]
        sampling: BatchedSamplingParams,
        row_keys: jax.Array,         # u32[B, 2], one per request seed
        max_steps: jax.Array,        # i32[]
        present: Optional[jax.Array] = None,  # bool[B, V], see `_penalise_and_sample`
    ):
        b = last_tokens.shape[0]
        cu_q_lens = jnp.arange(b + 1, dtype=jnp.int32)
        out_tokens = jnp.full((k_steps, b), -1, dtype=jnp.int32)
        out_counts = jnp.zeros((b,), dtype=jnp.int32)
        init_all_done = ~jnp.any(active_mask)

        # Carry: (step_idx, cache, cur_tok, cur_pos, cur_kv, active, rem, out_toks, out_cnt, present, all_done)
        carry0 = (
            jnp.int32(0),
            cache_state,
            last_tokens.astype(jnp.int32),
            positions.astype(jnp.int32),
            kv_lens.astype(jnp.int32),
            active_mask.astype(jnp.bool_),
            remaining_steps.astype(jnp.int32),
            out_tokens,
            out_counts,
            present,
            init_all_done,
        )

        def _cond(carry):
            step_idx, *_, all_done = carry
            return (step_idx < jnp.minimum(max_steps, k_steps)) & (~all_done)

        def _step(carry):
            (
                step_idx,
                c_state,
                cur_tok,
                cur_pos,
                cur_kv,
                act,
                rem,
                emitted,
                counts,
                seen,
                all_done,
            ) = carry

            pos_in = jnp.broadcast_to(cur_pos[None, :], (3, b)) if has_mrope else cur_pos
            batch = WindowBatch(
                token_ids=cur_tok,
                positions=pos_in,
                seq_ids=jnp.where(act, jnp.arange(b, dtype=jnp.int32), -1),
                cu_q_lens=cu_q_lens,
                kv_lens=jnp.where(act, cur_kv + 1, cur_kv),
                block_tables=block_tables,
                distribution=jnp.asarray((b, b, b), dtype=jnp.int32),
                ple_embeddings=None,
                spec_num_draft=0,
                cached_sparse_indices=None,
            )

            fwd = model_forward(params, batch, c_state, tiered_slots)
            next_tok = _penalise_and_sample(fwd.logits[:b], row_keys, cur_pos + 1, sampling, seen)
            if seen is not None:
                seen = seen.at[jnp.arange(b), next_tok].max(act)

            # Update outputs only for active rows.
            emitted = emitted.at[step_idx].set(jnp.where(act, next_tok, -1))
            counts = counts + act.astype(jnp.int32)
            new_rem = jnp.where(act, rem - 1, rem)

            # Check per-request (or shared 1D) stop token IDs elementwise.
            if stop_token_ids.ndim == 2 and stop_token_ids.shape[1] > 0:
                valid_stops = stop_token_ids >= 0
                matches_stop = jnp.any(
                    (next_tok[:, None] == stop_token_ids) & valid_stops,
                    axis=-1,
                )
            elif stop_token_ids.ndim == 1 and stop_token_ids.shape[0] > 0:
                valid_stops = stop_token_ids >= 0
                matches_stop = jnp.any(
                    (next_tok[:, None] == stop_token_ids[None, :]) & valid_stops[None, :],
                    axis=-1,
                )
            else:
                matches_stop = jnp.zeros((b,), dtype=jnp.bool_)

            new_act = act & (~matches_stop) & (new_rem > 0)
            new_pos = jnp.where(act, cur_pos + 1, cur_pos)
            new_kv = jnp.where(act, cur_kv + 1, cur_kv)
            new_cur_tok = jnp.where(new_act, next_tok, cur_tok)
            next_step_idx = step_idx + 1

            new_all_done = ~jnp.any(new_act)

            return (
                next_step_idx,
                fwd.cache_state,
                new_cur_tok,
                new_pos,
                new_kv,
                new_act,
                new_rem,
                emitted,
                counts,
                seen,
                new_all_done,
            )

        (
            steps_run,
            final_cache,
            final_tok,
            final_pos,
            final_kv,
            final_act,
            final_rem,
            final_emitted,
            final_counts,
            _seen,
            final_all_done,
        ) = jax.lax.while_loop(_cond, _step, carry0)

        return (
            final_cache,
            final_emitted,
            final_counts,
            final_tok,
            final_pos,
            final_kv,
            final_act,
            final_rem,
            steps_run,
            final_all_done,
        )

    donate_argnums = (1,) if donate_cache else ()
    return jax.jit(_body, donate_argnums=donate_argnums)


class TrillEngine:
    """Thread-safe TPU v6e-1 inference engine runtime.

    Wraps a `TrillModel` (Muse Glimmer 1.5, Qwen4-35B-A3B, or Mistral 5 Nano)
    with static-bucketed JIT execution, `donate_argnums` in-place HBM state,
    APC v1 continuous batching, `continue_decode` fused loop, speculative
    decoding (MTP / DFlash-2 / Suffix + Basalt `DraftPolicy`), Host PLE
    step-start gather, and Maya `HeatTable` tiered expert promotions.
    """

    def __init__(
        self,
        config: EngineConfig,
        model: TrillModel,
        params: Any,
        *,
        tokenizer: Any = None,
        ple_table: Any = None,
        expert_manager: Optional[TieredExpertManager] = None,
        num_kv_pages: int = 256,
        cache_dtype: jnp.dtype = jnp.bfloat16,
        configure_env: bool = False,
        donate_buffers: bool = True,
    ) -> None:
        if configure_env:
            configure_tpu_env(config.tpu_env)

        self.config = config
        self.model = model
        self.params = params
        self.tokenizer = tokenizer
        self.ple_table = ple_table
        self.expert_manager = expert_manager
        self.donate_buffers = bool(donate_buffers and jax.default_backend() == "tpu")
        self._donate_flag = self.donate_buffers

        self.spec = model.spec
        self.page_size = int(config.page_size or self.spec.page_size)
        self.num_kv_pages = int(num_kv_pages)
        self.cache_dtype = cache_dtype
        self.max_num_seqs = int(config.max_num_seqs)

        self.page_pool = HybridPagePool(
            num_blocks=self.num_kv_pages,
            page_size=self.page_size,
            num_recurrent_slots=self.max_num_seqs if self.spec.num_recurrent_layers > 0 else 0,
            swa_window_size=self.spec.sliding_window or 0,
            enable_prefix_caching=config.enable_prefix_caching,
        )
        self.scheduler = ContinuousBatchScheduler(
            self.page_pool,
            max_num_seqs=self.max_num_seqs,
            max_model_len=min(config.max_model_len, self.spec.max_model_len),
            max_tokens_per_step=int(config.token_buckets[-1]),
            token_buckets=config.token_buckets,
            batch_buckets=config.batch_buckets,
            needs_recurrent=self.spec.num_recurrent_layers > 0,
            needs_swa=self.spec.sliding_window is not None,
            has_mrope=self.spec.has_mrope,
            sliding_window=self.spec.sliding_window,
            bos_token_id=self.spec.bos_token_id,
        )

        # Allocate single static-shape HybridCacheState updated in-place via donate_argnums.
        self.cache_state: HybridCacheState = self._new_cache()
        self.tiered_slots: Optional[TieredExpertSlots] = (
            TieredExpertSlots(**self.expert_manager.to_pytree_dict())
            if self.expert_manager is not None
            else None
        )

        # Speculative decoding controllers.
        off_card_share = 0.0
        if self.expert_manager is not None and self.expert_manager.n_experts > 0:
            off_card_share = 1.0 - (
                self.expert_manager.hot_slots_per_layer / float(self.expert_manager.n_experts)
            )
        self.draft_policy = DraftPolicy(
            max_draft_tokens=config.spec.max_draft_tokens,
            off_card_share=off_card_share,
        )
        self.suffix_drafter = SuffixLookupDrafter()

        # Compiled bucket caches.
        self._compiled_forward: Dict[Tuple[int, int, int], Any] = {}
        self._compiled_continue_decode: Dict[Tuple[int, int], Any] = {}
        self._warmup_time_ms: float = 0.0

        # Runtime LoRA / rsLoRA / DoRA adapter registry & hot-swap controller.
        from trill.weights.lora_registry import AdapterRegistry

        self.adapter_registry = AdapterRegistry(max_adapters=16)

        # Operational state, concurrent stream delivery buffers & metrics.
        self._lock = FairGate()  # guards the scheduler and the device state
        self._req_events: Dict[str, Deque[Tuple[List[int], Optional[str]]]] = {}
        self._left: Deque[str] = collections.deque()  # requests whose client is gone, see `_leave`
        self._paused: bool = False
        self._unloaded: bool = False
        self._total_prefill_tokens: int = 0
        self._total_decode_tokens: int = 0
        self._total_prefill_ms: float = 0.0
        self._total_decode_ms: float = 0.0
        self._total_spec_drafted: int = 0
        self._total_spec_accepted: int = 0
        self._step_count: int = 0

    def _new_cache(self) -> HybridCacheState:
        return self.model.init_cache(
            max_num_seqs=self.max_num_seqs,
            num_pages=self.num_kv_pages,
            page_size=self.page_size,
            dtype=self.cache_dtype,
        )

    # ------------------------------------------------------------------
    # Identity, Tokenization & Checkpoint Construction
    # ------------------------------------------------------------------
    @property
    def model_id(self) -> str:
        return self.config.model_id

    @property
    def model_arch(self) -> str:
        return self.spec.arch

    @property
    def max_context(self) -> int:
        return self.scheduler.max_model_len

    @property
    def max_concurrency(self) -> int:
        """Requests worth submitting at once; the scheduler batches them."""
        return self.max_num_seqs

    def encode(self, text: str) -> List[int]:
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
            enc = self.tokenizer.encode(text)
            if hasattr(enc, "ids"):
                return [int(t) % self.spec.vocab_size for t in enc.ids]
            return [int(t) % self.spec.vocab_size for t in enc]
        return [b % self.spec.vocab_size for b in text.encode("utf-8")]

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    @classmethod
    def from_config(
        cls,
        config: EngineConfig,
        *,
        drafter_dir: Optional[str] = None,
        num_kv_pages: int = 256,
        hot_slots_per_layer: Optional[int] = None,
        cache_dtype: Optional[jnp.dtype] = None,
        repack_muse_to_w4: bool = False,
        configure_env: bool = False,
        donate_buffers: bool = True,
        config_overrides: Optional[Dict[str, Any]] = None,
        drop_cache: bool = True,
    ) -> "TrillEngine":
        """Build a live ``TrillEngine`` directly from an HF repo ID, local dir, or ``.trill`` cache."""
        from pathlib import Path

        from trill.weights.adapter import build_model_and_params, load_tokenizer

        if configure_env:
            configure_tpu_env(config.tpu_env)

        model_path = Path(config.model_id)
        if not model_path.exists():
            from huggingface_hub import snapshot_download

            model_path = Path(snapshot_download(config.model_id))

        expert_scheme = config.quant.weight_scheme
        if expert_scheme not in ("w4_g128", "fp8_b128"):
            expert_scheme = "w4_g128"
        dense_scheme = config.quant.dense_scheme
        if dense_scheme not in ("bf16", "int8_row"):
            dense_scheme = "bf16"

        model, params, ple_table, expert_mgr = build_model_and_params(
            model_path,
            config_overrides=config_overrides,
            to_jax=True,
            kernel_mode=config.kernel_mode,
            expert_scheme=expert_scheme,
            dense_scheme=dense_scheme,
            hot_slots_per_layer=hot_slots_per_layer,
            ple_cache_rows=config.tier.ple_cache_rows,
            repack_muse_to_w4=repack_muse_to_w4,
            drop_cache=drop_cache,
            drafter_dir=drafter_dir,
        )
        tokenizer = load_tokenizer(model_path)

        if cache_dtype is None:
            kv_dt = config.quant.kv_dtype
            # Only use int8/fp8 KV when Pallas seq_on_lane scaled KV layout is active;
            # flat XLA KV cache has no per-slot scale table so keep BF16.
            use_rpa_quant = jax.default_backend() == "tpu" and config.kernel_mode == "pallas"
            if use_rpa_quant and kv_dt == "int8":
                cache_dtype = jnp.int8
            elif use_rpa_quant and kv_dt in ("fp8_e4m3", "fp8_ds_mla"):
                cache_dtype = jnp.float8_e4m3fn
            else:
                cache_dtype = jnp.bfloat16

        return cls(
            config,
            model,
            params,
            tokenizer=tokenizer,
            ple_table=ple_table,
            expert_manager=expert_mgr,
            num_kv_pages=num_kv_pages,
            cache_dtype=cache_dtype,
            configure_env=False,
            donate_buffers=donate_buffers,
        )

    # ------------------------------------------------------------------
    # Compilation & Warmup
    # ------------------------------------------------------------------
    def _model_forward_raw(
        self,
        params: Any,
        batch: WindowBatch,
        cache_state: HybridCacheState,
        tiered_slots: Optional[TieredExpertSlots],
    ) -> ForwardOutput:
        return self.model.forward_window(
            params,
            batch,
            cache_state,
            tiered_slots=tiered_slots,
            return_all_logits=True,
            capture_target_hidden=(self.spec.draft_method == "dflash2"),
        )

    def _get_forward_fn(self, token_bucket: int, batch_bucket: int, spec_num_draft: int = 0):
        key = (token_bucket, batch_bucket, spec_num_draft)
        fn = self._compiled_forward.get(key)
        if fn is None:
            donate = (2,) if self._donate_flag else ()

            def _wrapped(params, batch, cache_state, tiered_slots):
                return self._model_forward_raw(params, batch, cache_state, tiered_slots)

            fn = jax.jit(_wrapped, donate_argnums=donate)
            self._compiled_forward[key] = fn
        return fn

    def _get_continue_decode_fn(self, batch_bucket: int, num_steps: Optional[int] = None):
        k = int(num_steps if num_steps is not None else self.config.continue_decode_steps)
        key = (batch_bucket, k)
        fn = self._compiled_continue_decode.get(key)
        if fn is None:
            fn = build_continue_decode_fn(
                self._model_forward_raw,
                num_steps=k,
                eos_check_every=self.config.eos_check_every,
                donate_cache=self._donate_flag,
                has_mrope=self.spec.has_mrope,
            )
            self._compiled_continue_decode[key] = fn
        return fn

    def _make_dummy_batch(self, token_bucket: int, batch_bucket: int, spec_num_draft: int = 0) -> WindowBatch:
        positions = (
            jnp.zeros((3, token_bucket), dtype=jnp.int32)
            if self.spec.has_mrope
            else jnp.zeros((token_bucket,), dtype=jnp.int32)
        )
        ple = (
            jnp.zeros((token_bucket, self.spec.ple_embed_dim), dtype=jnp.bfloat16)
            if self.spec.uses_ple and self.spec.ple_embed_dim > 0
            else None
        )
        table_width = min(self.scheduler.max_pages_per_seq, max(16, self.num_kv_pages))
        return WindowBatch(
            token_ids=jnp.zeros((token_bucket,), dtype=jnp.int32),
            positions=positions,
            seq_ids=jnp.full((token_bucket,), -1, dtype=jnp.int32),
            cu_q_lens=jnp.zeros((batch_bucket + 1,), dtype=jnp.int32),
            kv_lens=jnp.zeros((batch_bucket,), dtype=jnp.int32),
            block_tables=jnp.zeros((batch_bucket, table_width), dtype=jnp.int32),
            distribution=jnp.asarray((0, 0, 0), dtype=jnp.int32),
            ple_embeddings=ple,
            spec_num_draft=spec_num_draft,
            cached_sparse_indices=None,
        )

    def warmup_buckets(
        self,
        token_buckets: Optional[Sequence[int]] = None,
        batch_buckets: Optional[Sequence[int]] = None,
        *,
        include_continue_decode: bool = True,
    ) -> float:
        """Pre-compile static (token_bucket, batch_bucket) XLA executables."""
        t0 = time.perf_counter()
        t_list = list(token_buckets or (1, 4, 8))
        b_list = list(batch_buckets or (1,))
        with self._lock:
            for b_pad in b_list:
                b_pad = min(int(b_pad), self.max_num_seqs)
                for t_pad in t_list:
                    fn = self._get_forward_fn(int(t_pad), b_pad, 0)
                    dummy = self._make_dummy_batch(int(t_pad), b_pad, 0)
                    out = fn(self.params, dummy, self.cache_state, self.tiered_slots)
                    self.cache_state = out.cache_state
                    jax.block_until_ready(out.logits)
                if include_continue_decode:
                    cd_fn = self._get_continue_decode_fn(b_pad)
                    dummy_samp = BatchedSamplingParams.from_list(
                        [SamplingParams(temperature=0.0) for _ in range(b_pad)]
                    )
                    res = cd_fn(
                        self.params,
                        self.cache_state,
                        self.tiered_slots,
                        jnp.zeros((b_pad,), dtype=jnp.int32),
                        jnp.zeros((b_pad,), dtype=jnp.int32),
                        jnp.zeros((b_pad,), dtype=jnp.int32),
                        jnp.zeros((b_pad, 16), dtype=jnp.int32),
                        jnp.zeros((b_pad,), dtype=jnp.bool_),
                        jnp.full((1,), -1, dtype=jnp.int32),
                        jnp.zeros((b_pad,), dtype=jnp.int32),
                        dummy_samp,
                        jnp.zeros((b_pad, 2), dtype=jnp.uint32),
                        jnp.int32(self.config.continue_decode_steps),
                    )
                    self.cache_state = res[0]
                    jax.block_until_ready(res[1])
            self._warmup_time_ms = (time.perf_counter() - t0) * 1000.0
        return self._warmup_time_ms

    # ------------------------------------------------------------------
    # Host PLE Gather & Maya Expert Tier Hooks
    # ------------------------------------------------------------------
    def _reset_cache_slots_if_fresh(self, step: ScheduledStep) -> None:
        """Zero recurrent/conv/SWA/tail state for segments starting fresh at pos 0."""
        fresh_slots = [seg.seq_slot for seg in step.segments if seg.pos_start == 0]
        if not fresh_slots:
            return
        cs = self.cache_state
        ssm = cs.ssm_states
        conv = cs.conv_states
        swa_pos = cs.swa_pos
        idx_tail = cs.indexer_tail
        ple_conv = cs.ple_conv_states
        changed = False
        for s in fresh_slots:
            if ssm is not None and s < ssm.shape[1]:
                ssm = ssm.at[:, s].set(0)
                changed = True
            if conv is not None and s < conv.shape[1]:
                conv = conv.at[:, s].set(0)
                changed = True
            if swa_pos is not None and s < swa_pos.shape[0]:
                swa_pos = swa_pos.at[s].set(0)
                changed = True
            if idx_tail is not None and s < idx_tail.shape[1]:
                idx_tail = idx_tail.at[:, s].set(0)
                changed = True
            if ple_conv is not None and s < ple_conv.shape[1]:
                ple_conv = ple_conv.at[:, s].set(0)
                changed = True
        if changed:
            self.cache_state = HybridCacheState(
                kv_pages=cs.kv_pages,
                kv_scales=cs.kv_scales,
                indexer_k_pages=cs.indexer_k_pages,
                ssm_states=ssm,
                conv_states=conv,
                swa_pos=swa_pos,
                indexer_tail=idx_tail,
                ple_conv_states=ple_conv,
                indexer_k_scales=cs.indexer_k_scales,
            )

    def _gather_ple_for_step(self, step: ScheduledStep) -> Optional[jax.Array]:
        if not self.spec.uses_ple or self.ple_table is None:
            return None
        toks_np = np.asarray(step.batch.token_ids, dtype=np.int32)
        prev_np = np.asarray(step.prev_token_ids, dtype=np.int32)
        if hasattr(self.ple_table, "hasher") and hasattr(self.ple_table, "gather_step_embeddings"):
            # Real PLEHostTable expects prev_tokens shape [1, ngram_size - 1] and
            # optional segment/row handling across active tokens.
            ctx_len = int(self.ple_table.hasher.context_len)
            eos_id = int(self.ple_table.hasher.eos_token_id)
            ple_dim = int(self.ple_table.hasher.embed_dim)
            t_pad = toks_np.shape[0]
            out_np = np.zeros((t_pad, ple_dim), dtype=np.float32)
            for seg in step.segments:
                req = self.scheduler.get_request(seg.request_id)
                if req is None:
                    continue
                all_ids = req.all_token_ids
                # Build exact prior context tokens preceding seg.pos_start.
                hist = []
                for off in range(ctx_len, 0, -1):
                    idx = seg.pos_start - off
                    hist.append(int(all_ids[idx]) if 0 <= idx < len(all_ids) else eos_id)
                seg_toks = toks_np[seg.row_start : seg.row_end]
                seg_prev = np.asarray([hist], dtype=np.int64)
                seg_emb = self.ple_table.gather_step_embeddings(
                    seg_toks, prev_tokens=seg_prev, as_float32=True
                )
                out_np[seg.row_start : seg.row_end] = seg_emb
            return jnp.asarray(out_np, dtype=jnp.bfloat16)
        if hasattr(self.ple_table, "gather_step_embeddings"):
            ple_np = self.ple_table.gather_step_embeddings(toks_np, prev_np)
        elif callable(self.ple_table):
            ple_np = self.ple_table(toks_np, prev_np)
        else:
            return None
        return jnp.asarray(ple_np, dtype=jnp.bfloat16)

    def _update_expert_tier_boundary(self, routed_expert_ids: Optional[jax.Array]) -> None:
        if self.expert_manager is None or routed_expert_ids is None:
            return
        ids_np = np.asarray(routed_expert_ids, dtype=np.int32)
        # Expected shape [L_moe, T_pad, TOP_K]
        if ids_np.ndim == 3:
            for layer_idx in range(min(ids_np.shape[0], self.expert_manager.n_layers)):
                self.expert_manager.observe_routing(layer_idx, ids_np[layer_idx].ravel())
        self.expert_manager.flush_promotions()
        self.expert_manager.heat.tick()
        if self.config.tier.strp_profile_path:
            self.expert_manager.heat.maybe_persist(
                self.config.tier.strp_profile_path,
                slots=self.expert_manager.hot_slots_per_layer,
            )
        # Refresh TieredExpertSlots view with donated HBM buffers.
        self.tiered_slots = TieredExpertSlots(**self.expert_manager.to_pytree_dict())

    def _maybe_prepare_draft(self, req: RequestState) -> None:
        """Prepare suffix draft tokens when enabled and policy permits."""
        method = self.config.spec.method
        if method == "none" or self.config.spec.max_draft_tokens <= 0:
            return
        if req.is_prefilling or req.remaining_output_budget <= 1:
            return
        if method in ("suffix", "auto"):
            sd = self.suffix_drafter.draft(req.all_token_ids, self.config.spec.max_draft_tokens)
            if sd.tokens:
                if self.config.spec.enable_adaptive_policy:
                    k = self.draft_policy.choose_draft_len(
                        predicted_probs=sd.confidences,
                        suffix_match_len=sd.match_len,
                        max_draft=min(len(sd.tokens), req.remaining_output_budget - 1),
                    )
                else:
                    k = min(len(sd.tokens), req.remaining_output_budget - 1)
                if k > 0:
                    req.pending_draft_tokens = sd.tokens[:k]
                    req.pending_draft_confs = sd.confidences[:k]
                    req.pending_suffix_match_len = sd.match_len

    # ------------------------------------------------------------------
    # Single-Step Execution & Fused `continue_decode` Execution
    # ------------------------------------------------------------------
    def _row_sampling(self, rows: Sequence[Optional[Tuple[RequestState, int, Sequence[int]]]]) -> Tuple[Any, ...]:
        """Device arrays for one sampling call: `(keys, positions, params, present)`.

        Each row is `(request, position of the token to produce, draft tokens it is conditioned on)`, or None
        for padding.
        """
        idle = SamplingParams(temperature=0.0)
        keys = np.zeros((len(rows), 2), dtype=np.uint32)
        positions = np.zeros((len(rows),), dtype=np.int32)
        present = None
        for i, row in enumerate(rows):
            if row is None:
                continue
            req, positions[i], drafted = row
            keys[i, 1] = req.seed & 0xFFFFFFFF  # identical to jax.random.PRNGKey(seed)
            if req.sampling_params.presence_penalty:
                if present is None:
                    present = np.zeros((len(rows), self.spec.vocab_size), dtype=bool)
                present[i, req.output_token_ids] = True
                present[i, list(drafted)] = True
        params = BatchedSamplingParams.from_list([idle if r is None else r[0].sampling_params for r in rows])
        return jnp.asarray(keys), jnp.asarray(positions), params, None if present is None else jnp.asarray(present)

    def _run_continue_decode_burst(
        self,
        active_reqs: List[RequestState],
        *,
        max_steps: Optional[int] = None,
    ) -> Tuple[List[RequestState], Dict[str, List[int]]]:
        """Run up to K fused single-token decode steps on device in one dispatch."""
        k = max(1, int(self.config.continue_decode_steps))
        steps = min(k, int(max_steps)) if max_steps is not None else k

        # Reserve pages oldest first; `reserve` may preempt newer requests or, for lack of pages, end this one.
        grants: Dict[str, int] = {}
        for req in sorted(active_reqs, key=lambda r: r.order):
            if req.seq_slot >= 0:
                got = self.scheduler.reserve(req, min(steps, req.remaining_output_budget))
                if got:
                    grants[req.request_id] = got
        updated = [r for r in active_reqs if r.is_done]
        active_reqs = [r for r in active_reqs if r.seq_slot >= 0 and r.request_id in grants]
        if not active_reqs:
            return updated, {}

        max_slot = max(r.seq_slot for r in active_reqs)
        b_pad = max(select_batch_bucket(max_slot + 1, self.config.batch_buckets), max_slot + 1)
        last_toks = np.zeros((b_pad,), dtype=np.int32)
        positions = np.zeros((b_pad,), dtype=np.int32)
        active_mask = np.zeros((b_pad,), dtype=bool)
        rem_steps = np.zeros((b_pad,), dtype=np.int32)
        max_stops = max(1, max(len(r.sampling_params.stop_token_ids) for r in active_reqs))
        stop_matrix = np.full((b_pad, max_stops), -1, dtype=np.int32)
        max_len_used = max(len(r.kv_blocks) for r in active_reqs)
        table_width = min(
            self.scheduler.max_pages_per_seq,
            max(16, 1 << (max(1, max_len_used) - 1).bit_length()),
        )
        block_tables = np.zeros((b_pad, table_width), dtype=np.int32)
        rows: List[Optional[Tuple[RequestState, int, Sequence[int]]]] = [None] * b_pad
        for req in active_reqs:
            s = req.seq_slot
            last_toks[s] = req.output_token_ids[-1] if req.output_token_ids else req.prompt_token_ids[-1]
            positions[s] = req.num_computed_tokens
            active_mask[s] = True
            rem_steps[s] = grants[req.request_id]
            rows[s] = (req, req.num_computed_tokens + 1, ())
            if not req.sampling_params.ignore_eos:
                stops = req.sampling_params.stop_token_ids
                stop_matrix[s, : len(stops)] = stops
            n = min(len(req.kv_blocks), table_width)
            block_tables[s, :n] = np.asarray(req.kv_blocks[:n], dtype=np.int32)

        row_keys, _, batched_params, present = self._row_sampling(rows)
        t0 = time.perf_counter()
        new_cache, emitted_arr, counts_arr, _, _, _, _, _, steps_run, _ = self._get_continue_decode_fn(b_pad, k)(
            self.params,
            self.cache_state,
            self.tiered_slots,
            jnp.asarray(last_toks),
            jnp.asarray(positions),
            jnp.asarray(positions),  # committed KV length == position of the next input token
            jnp.asarray(block_tables),
            jnp.asarray(active_mask),
            jnp.asarray(stop_matrix),
            jnp.asarray(rem_steps),
            batched_params,
            row_keys,
            jnp.int32(max(grants[r.request_id] for r in active_reqs)),
            present,
        )
        self.cache_state = new_cache
        emitted_np, counts_np, steps_run = jax.device_get((emitted_arr, counts_arr, steps_run))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        emitted_by_req: Dict[str, List[int]] = {}
        now = time.monotonic()
        for req in active_reqs:
            s = req.seq_slot
            toks = [int(t) for t in emitted_np[: int(counts_np[s]), s]]  # emitted_np is [step, slot]
            if req.first_token_time is None and toks:
                req.first_token_time = now
            req.output_token_ids.extend(toks)
            req.num_computed_tokens += len(toks)
            req._last_emitted_count = len(toks)
            emitted_by_req[req.request_id] = toks
            self._total_decode_tokens += len(toks)
            if toks and not req.sampling_params.ignore_eos and toks[-1] in req._stop_set:
                self.scheduler._release_request(req, status="finished", finish_reason="stop")
            elif req.remaining_output_budget <= 0:
                self.scheduler._release_request(req, status="finished", finish_reason="length")
            updated.append(req)

        self._total_decode_ms += elapsed_ms
        self._step_count += 1
        for _ in range(int(steps_run)):
            self.draft_policy.record_round(window_width=1, n_accepted=0, elapsed_ms=elapsed_ms / max(1, int(steps_run)))
        return updated, emitted_by_req

    def _record_step_events(self, results: List[Tuple[RequestState, List[int]]]) -> None:
        for req, toks in results:
            inbox = self._req_events.get(req.request_id)
            if inbox is not None and (toks or req.is_done):
                inbox.append((list(toks), req.finish_reason if req.is_done else None))

    def _leave(self, request_id: str) -> None:
        """Forget a request nobody is waiting for any more.

        This may run in a finaliser, in the middle of another request's step, so it neither waits for the lock nor
        touches the scheduler unless nobody else does.
        """
        self._left.append(request_id)
        if self._lock.try_acquire():
            try:
                self._drop_left()
            finally:
                self._lock.release()

    def _drop_left(self) -> None:
        while self._left:
            self.scheduler.abort_request(self._left.popleft())

    def _start_clean(self, exc: BaseException) -> None:
        """A step failed half way. Nobody can tell what it left behind, so end what was running and start afresh."""
        for req in list(self.scheduler._running.values()):
            req.error = exc
            self.scheduler._release_request(req, status="aborted", finish_reason="error")
            self._record_step_events([(req, [])])
        self.scheduler.clear_prefix_cache()
        if any(x.is_deleted() for x in jax.tree_util.tree_leaves(self.cache_state) if isinstance(x, jax.Array)):
            self.cache_state = self._new_cache()  # the step had donated its buffers

    def step(self, *, allow_continue_decode: bool = True) -> List[Tuple[RequestState, List[int]]]:
        """Execute one scheduler step (or fused `continue_decode` burst when eligible)."""
        with self._lock:
            return self._step(allow_continue_decode)

    def _step(self, allow_continue_decode: bool) -> List[Tuple[RequestState, List[int]]]:
        """`step` for a caller that holds the lock."""
        self._drop_left()
        if self._paused or self._unloaded:
            return []
        try:
            return self._advance(allow_continue_decode)
        except Exception as exc:
            self._start_clean(exc)
            raise

    def _advance(self, allow_continue_decode: bool) -> List[Tuple[RequestState, List[int]]]:
        self.scheduler._admit_waiting()
        if not self.scheduler._running:
            return []

        running_reqs = list(self.scheduler._running.values())
        # Prepare suffix draft proposals before scheduling.
        for req in running_reqs:
            if not req.pending_draft_tokens:
                self._maybe_prepare_draft(req)
        can_continue_decode = (
            allow_continue_decode
            and all(not r.is_prefilling and not r.pending_draft_tokens for r in running_reqs)
            and self.scheduler.num_waiting == 0
            and self.config.continue_decode_steps > 1
            and not self.spec.uses_ple
            and self.expert_manager is None
        )
        if can_continue_decode:
            # With a drafter, keep bursts short so it gets to look at the new text again soon.
            burst = None if self.config.spec.method == "none" else 4
            updated_reqs, emitted_map = self._run_continue_decode_burst(running_reqs, max_steps=burst)
            results = [(r, emitted_map.get(r.request_id, [])) for r in updated_reqs]
            self._record_step_events(results)
            return results

        sched_step = self.scheduler.schedule_step()
        # Scheduling itself ends requests that have no budget or no pages left; their streams must hear of it.
        ended = [(r, []) for r in running_reqs if r.is_done]
        self._record_step_events(ended)
        if sched_step is None:
            return ended

        # Clear leftover recurrent/conv/SWA state before a slot starts at pos 0.
        self._reset_cache_slots_if_fresh(sched_step)

        # Gather Host PLE rows once at step start (Qwen4: ~2 KiB/tok over PCIe!).
        batch = sched_step.batch
        if self.spec.uses_ple:
            ple_emb = self._gather_ple_for_step(sched_step)
            if ple_emb is not None:
                batch = WindowBatch(
                    token_ids=batch.token_ids,
                    positions=batch.positions,
                    seq_ids=batch.seq_ids,
                    cu_q_lens=batch.cu_q_lens,
                    kv_lens=batch.kv_lens,
                    block_tables=batch.block_tables,
                    distribution=batch.distribution,
                    ple_embeddings=ple_emb,
                    spec_num_draft=batch.spec_num_draft,
                    cached_sparse_indices=batch.cached_sparse_indices,
                )

        t0 = time.perf_counter()
        fwd_fn = self._get_forward_fn(
            sched_step.token_bucket,
            sched_step.batch_bucket,
            sched_step.spec_num_draft,
        )
        fwd_out: ForwardOutput = fwd_fn(
            self.params,
            batch,
            self.cache_state,
            self.tiered_slots,
        )
        logits_all = fwd_out.logits
        new_cache = fwd_out.cache_state

        # Sample every emitting row of every request in one device call.
        emitting = [
            (seg, self.scheduler.get_request(seg.request_id)) for seg in sched_step.segments if seg.emits_token and seg.sample_row_indices
        ]
        rows: List[Optional[Tuple[RequestState, int, Sequence[int]]]] = []
        row_index: List[int] = []
        for seg, req in emitting:
            drafted = req.pending_draft_tokens[: seg.num_draft] if seg.kind == "spec_verify" else []
            first = seg.kv_len_after - len(drafted)
            for j, row in enumerate(seg.sample_row_indices):
                rows.append((req, first + j, drafted[:j]))
                row_index.append(row)
        if rows:
            pad = (1 << (len(rows) - 1).bit_length()) - len(rows)
            keys, positions, batched_params, present = self._row_sampling(rows + [None] * pad)
            sampled = np.asarray(
                _sample_selected_rows(
                    logits_all, jnp.asarray(row_index + [0] * pad, jnp.int32), keys, positions, batched_params, present
                )
            )
        else:
            jax.block_until_ready(logits_all)
        # Dispatch is asynchronous: the step has only finished once its result is here.
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        emitted_by_req: Dict[str, List[int]] = {}
        n_accepted_by_req: Dict[str, int] = {}
        spec_n_acc_per_slot: Dict[int, int] = {}
        cursor = 0
        for seg, req in emitting:
            target = [int(t) for t in sampled[cursor : cursor + len(seg.sample_row_indices)]]
            cursor += len(target)
            if seg.kind == "spec_verify":
                drafted = req.pending_draft_tokens[: seg.num_draft]
                n_acc = next((i for i, d in enumerate(drafted) if target[i] != d), len(drafted))
                emitted_by_req[req.request_id] = target[: n_acc + 1]
                n_accepted_by_req[req.request_id] = n_acc
                spec_n_acc_per_slot[seg.seq_slot] = n_acc
                self._total_spec_drafted += seg.num_draft
                self._total_spec_accepted += n_acc
                self.draft_policy.record_round(
                    window_width=seg.num_draft + 1,
                    n_accepted=n_acc,
                    elapsed_ms=elapsed_ms,
                    draft_confidences=req.pending_draft_confs[: seg.num_draft] or None,
                    suffix_match_len=req.pending_suffix_match_len or None,
                )
            else:
                emitted_by_req[req.request_id] = target
                if seg.kind == "decode":
                    self.draft_policy.record_round(window_width=1, n_accepted=0, elapsed_ms=elapsed_ms)

        # Roll back GDN/GDP recurrent state if any speculative verify ran!
        if spec_n_acc_per_slot and fwd_out.candidate_ssm_states is not None:
            ssm_state = new_cache.ssm_states
            if ssm_state is not None:
                b_max = ssm_state.shape[1]
                for slot, n_acc in spec_n_acc_per_slot.items():
                    if slot < b_max:
                        rolled = fwd_out.candidate_ssm_states[n_acc, :, slot]
                        ssm_state = ssm_state.at[:, slot].set(rolled)
                new_cache = HybridCacheState(
                    kv_pages=new_cache.kv_pages,
                    kv_scales=new_cache.kv_scales,
                    indexer_k_pages=new_cache.indexer_k_pages,
                    ssm_states=ssm_state,
                    conv_states=new_cache.conv_states,
                    swa_pos=new_cache.swa_pos,
                    indexer_tail=new_cache.indexer_tail,
                    ple_conv_states=new_cache.ple_conv_states,
                    indexer_k_scales=new_cache.indexer_k_scales,
                )

        self.cache_state = new_cache
        self._update_expert_tier_boundary(fwd_out.routed_expert_ids)

        updated_reqs = self.scheduler.reconcile_step(
            sched_step,
            emitted_by_req,
            n_accepted_by_req=n_accepted_by_req or None,
        )

        if sched_step.is_decode_only or spec_n_acc_per_slot:
            self._total_decode_tokens += sum(len(v) for v in emitted_by_req.values())
            self._total_decode_ms += elapsed_ms
        else:
            self._total_prefill_tokens += sched_step.active_tokens
            self._total_prefill_ms += elapsed_ms
        self._step_count += 1
        results = [(r, emitted_by_req.get(r.request_id, [])[: r._last_emitted_count]) for r in updated_reqs]
        self._record_step_events(results)
        return ended + results

    # ------------------------------------------------------------------
    # Public Thread-Safe Sync & Async API (for server/api.py)
    # ------------------------------------------------------------------
    def _default_stop_ids(self, sampling_params: SamplingParams) -> SamplingParams:
        if sampling_params.stop_token_ids or not self.spec.eos_token_ids:
            return sampling_params
        return replace(sampling_params, stop_token_ids=tuple(self.spec.eos_token_ids))

    def _decode_tokens(self, token_ids: Sequence[int]) -> str:
        if self.tokenizer is None or not token_ids:
            return ""
        try:
            return str(self.tokenizer.decode(list(token_ids), skip_special_tokens=False))
        except TypeError:
            return str(self.tokenizer.decode(list(token_ids)))

    def _reply_text_ids(self, req: RequestState, tokens: List[int], finish_reason: Optional[str]) -> List[int]:
        """The tokens of a chunk that belong to the reply: all but the terminator that ended it."""
        ended = finish_reason == "stop" and tokens and not req.sampling_params.ignore_eos and tokens[-1] in req._stop_set
        return tokens[:-1] if ended else tokens

    def generate(
        self,
        prompt_token_ids: Sequence[int],
        sampling_params: Optional[SamplingParams] = None,
        *,
        request_id: Optional[str] = None,
        extra_key: Optional[bytes | str] = None,
        allow_continue_decode: bool = True,
    ) -> GenerationOutput:
        """Synchronous generation API returning full output + timing stats."""
        if self._paused or self._unloaded:
            raise RuntimeError("TrillEngine is paused")
        sp = self._default_stop_ids(sampling_params or SamplingParams())
        rid = request_id or f"req-{uuid.uuid4().hex[:12]}"
        req = RequestState(
            request_id=rid,
            prompt_token_ids=list(prompt_token_ids),
            sampling_params=sp,
            extra_key=extra_key,
        )
        t_start = time.perf_counter()
        spec_drafted_0 = self._total_spec_drafted
        spec_acc_0 = self._total_spec_accepted

        with self._lock:
            self.scheduler.add_request(req)

        try:
            while not req.is_done and not (self._paused or self._unloaded):
                others = self.scheduler.num_running
                try:
                    updates = self.step(allow_continue_decode=allow_continue_decode)
                except Exception:
                    if req.is_done or not others:
                        raise
                    continue  # it failed for the running requests; this one was still waiting for its turn
                if not updates and not req.is_done:
                    time.sleep(0.0005)
        finally:
            if not req.is_done:
                self._leave(rid)
        if req.error is not None:
            raise RuntimeError(f"Generation failed: {req.error}") from req.error

        total_ms = (time.perf_counter() - t_start) * 1000.0
        ttft_ms = (
            (req.first_token_time - req.arrival_time) * 1000.0
            if req.first_token_time is not None
            else None
        )
        return GenerationOutput(
            request_id=rid,
            prompt_token_ids=list(req.prompt_token_ids),
            output_token_ids=list(req.output_token_ids),
            text=self._decode_tokens(self._reply_text_ids(req, req.output_token_ids, req.finish_reason)),
            finish_reason=req.finish_reason or "abort",
            prefix_hit_tokens=req.num_prefill_hit_tokens,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            spec_accepted_tokens=self._total_spec_accepted - spec_acc_0,
            spec_drafted_tokens=self._total_spec_drafted - spec_drafted_0,
        )

    def generate_stream_sync(
        self,
        prompt_token_ids: Sequence[int],
        sampling_params: Optional[SamplingParams] = None,
        *,
        request_id: Optional[str] = None,
        extra_key: Optional[bytes | str] = None,
        allow_continue_decode: bool = True,
    ) -> Iterator[GenerationChunk]:
        """Thread-safe synchronous generator yielding token chunks."""
        if self._paused or self._unloaded:
            raise RuntimeError("TrillEngine is paused")
        sp = self._default_stop_ids(sampling_params or SamplingParams())
        rid = request_id or f"req-{uuid.uuid4().hex[:12]}"
        req = RequestState(
            request_id=rid,
            prompt_token_ids=list(prompt_token_ids),
            sampling_params=sp,
            extra_key=extra_key,
        )
        text = IncrementalDecoder(self._decode_tokens)

        def _chunk(toks: List[int], fin_reason: Optional[str]) -> GenerationChunk:
            return GenerationChunk(
                request_id=rid,
                token_ids=toks,
                text=text.push(self._reply_text_ids(req, toks, fin_reason)) + (text.flush() if fin_reason else ""),
                finish_reason=fin_reason,
                prompt_tokens=req.prompt_len,
                completion_tokens=len(req.output_token_ids),
                prefix_hit_tokens=req.num_prefill_hit_tokens,
                prefill_progress=1.0,
            )

        inbox: Deque[Tuple[List[int], Optional[str]]] = collections.deque()
        with self._lock:
            self.scheduler.add_request(req)
            self._req_events[rid] = inbox

        try:
            while True:
                # Whoever steps the engine leaves everybody's tokens in their inbox. Reading it needs no lock, so
                # each stream gets its tokens as soon as the step is over, whichever thread runs the next one.
                while inbox:
                    toks, fin_reason = inbox.popleft()
                    if req.error is not None:
                        raise RuntimeError(f"Generation failed: {req.error}") from req.error
                    yield _chunk(toks, fin_reason)
                    if fin_reason:
                        return
                if self._paused or self._unloaded:
                    self._leave(rid)
                    yield GenerationChunk(
                        request_id=rid,
                        token_ids=[],
                        finish_reason="abort",
                        prompt_tokens=req.prompt_len,
                        completion_tokens=len(req.output_token_ids),
                        prefix_hit_tokens=req.num_prefill_hit_tokens,
                    )
                    return
                if not self._lock.acquire(give_up=lambda: bool(inbox)):
                    continue
                try:
                    if not inbox:
                        if req.is_done:
                            return  # ended from outside, e.g. by `scheduler.abort_request`
                        others = self.scheduler.num_running
                        try:
                            self._step(allow_continue_decode)
                        except Exception:
                            if req.is_done or not others:
                                raise
                            # It failed for the running requests; this one was still waiting for its turn.
                finally:
                    self._lock.release()
                if not inbox and req.is_prefilling:
                    yield GenerationChunk(
                        request_id=rid,
                        token_ids=[],
                        prompt_tokens=req.prompt_len,
                        completion_tokens=0,
                        prefix_hit_tokens=req.num_prefill_hit_tokens,
                        prefill_progress=req.num_computed_tokens / max(1, req.prompt_len),
                    )
        finally:
            self._req_events.pop(rid, None)
            if not req.is_done:
                self._leave(rid)  # the client went away: free its slot and pages

    async def generate_stream(
        self,
        prompt_token_ids: Sequence[int],
        sampling_params: Optional[SamplingParams] = None,
        *,
        request_id: Optional[str] = None,
        extra_key: Optional[bytes | str] = None,
        allow_continue_decode: bool = True,
    ) -> AsyncIterator[GenerationChunk]:
        """Async streaming iterator decoupling FastAPI event loop from JAX step loop."""
        loop = asyncio.get_running_loop()
        q: "asyncio.Queue[Optional[GenerationChunk | Exception]]" = asyncio.Queue()
        gone = threading.Event()  # the consumer stopped listening
        stream = self.generate_stream_sync(
            prompt_token_ids,
            sampling_params,
            request_id=request_id,
            extra_key=extra_key,
            allow_continue_decode=allow_continue_decode,
        )

        def _post(item: Optional[GenerationChunk | Exception]) -> None:
            with contextlib.suppress(RuntimeError):  # the event loop may have ended together with the consumer
                loop.call_soon_threadsafe(q.put_nowait, item)

        def _producer() -> None:
            try:
                with contextlib.closing(stream):
                    for chunk in stream:
                        if gone.is_set():
                            return
                        _post(chunk)
            except Exception as exc:
                _post(exc)
            finally:
                _post(None)

        thread = threading.Thread(target=_producer, daemon=True, name="trill-gen-worker")
        thread.start()
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            gone.set()

    def pause(self, *, unload: bool = False) -> Dict[str, Any]:
        """Pause new admissions/steps; optionally report busy if requests active."""
        with self._lock:
            self._drop_left()
            if unload and (self.scheduler.num_running > 0 or self.scheduler.num_waiting > 0):
                return {"status": "busy", "paused": self._paused, "unloaded": self._unloaded}
            self._paused = True
            if unload:
                self._unloaded = True
            return {"status": "paused", "paused": self._paused, "unloaded": self._unloaded}

    def wake(self) -> Dict[str, Any]:
        """Resume serving after pause."""
        with self._lock:
            self._paused = False
            self._unloaded = False
            return {"status": "ready", "paused": False, "unloaded": False}

    def clear_prefix_cache(self) -> int:
        """Clear all zero-ref cached APC v1 blocks."""
        with self._lock:
            return self.scheduler.clear_prefix_cache()

    # ------------------------------------------------------------------
    # Runtime LoRA / Adapter Hot-Swapping
    # ------------------------------------------------------------------
    def load_adapter(
        self,
        name: str,
        path: str,
        *,
        alpha: Optional[float] = None,
        use_rslora: Optional[bool] = None,
        weight_scale: float = 1.0,
        merge: bool = False,
        replace: bool = True,
    ) -> Dict[str, Any]:
        """Hot-load a LoRA/rsLoRA/DoRA adapter from disk (optionally merging online)."""
        with self._lock:
            spec = self.adapter_registry.load(
                name,
                path,
                alpha=alpha,
                use_rslora=use_rslora,
                weight_scale=weight_scale,
                replace=replace,
            )
            if merge:
                self.adapter_registry.merge_into_params(self.params, name)
                self.scheduler.clear_prefix_cache()  # it was computed with the previous weights
                spec = self.adapter_registry.get(name).spec  # type: ignore[union-attr]
            return spec.to_dict()

    def unload_adapter(self, name: str) -> bool:
        """Unload a registered adapter (auto-unmerging if currently active)."""
        with self._lock:
            unloaded = self.adapter_registry.unload(name, params=self.params)
            self.scheduler.clear_prefix_cache()
            return unloaded

    def list_adapters(self) -> List[Dict[str, Any]]:
        """List all registered runtime adapters."""
        with self._lock:
            return [spec.to_dict() for spec in self.adapter_registry.list()]

    def activate_adapter(self, name: Optional[str]) -> Dict[str, Any]:
        """Merge adapter ``name`` online into base weights (or restore base when None)."""
        with self._lock:
            self.scheduler.clear_prefix_cache()
            if name is None:
                restored = self.adapter_registry.unmerge_from_params(self.params)
                return {"active_adapter": None, "restored_modules": restored}
            matched = self.adapter_registry.merge_into_params(self.params, name)
            return {"active_adapter": name, "merged_modules": matched}

    def get_metrics(self) -> Dict[str, Any]:
        """Return live telemetry snapshot for `/metrics` and dashboard."""
        with self._lock:
            mem = _read_hbm_memory_stats()
            sched = self.scheduler.stats()
            expert_stats = self.expert_manager.stats() if self.expert_manager is not None else None
            ple_stats = (
                self.ple_table.stats()
                if self.ple_table is not None and hasattr(self.ple_table, "stats")
                else None
            )
            decode_tps = (
                self._total_decode_tokens / (self._total_decode_ms / 1000.0)
                if self._total_decode_ms > 0.0
                else 0.0
            )
            prefill_tps = (
                self._total_prefill_tokens / (self._total_prefill_ms / 1000.0)
                if self._total_prefill_ms > 0.0
                else 0.0
            )
            spec_accept_rate = (
                self._total_spec_accepted / float(self._total_spec_drafted)
                if self._total_spec_drafted > 0
                else 0.0
            )
            return {
                "model_id": self.config.model_id,
                "arch": self.spec.arch,
                "paused": self._paused,
                "unloaded": self._unloaded,
                "steps": self._step_count,
                "warmup_time_ms": self._warmup_time_ms,
                "decode_tok_per_sec": decode_tps,
                "prefill_tok_per_sec": prefill_tps,
                "decode_tokens_total": self._total_decode_tokens,
                "prefill_tokens_total": self._total_prefill_tokens,
                "spec_drafted_tokens": self._total_spec_drafted,
                "spec_accepted_tokens": self._total_spec_accepted,
                "spec_accept_rate": spec_accept_rate,
                "draft_policy": self.draft_policy.get_stats(),
                "hbm": mem,
                "scheduler": sched,
                "expert_tier": expert_stats,
                "ple_cache": ple_stats,
                "compiled_forward_buckets": len(self._compiled_forward),
                "compiled_continue_decode_buckets": len(self._compiled_continue_decode),
                "adapters": self.adapter_registry.stats(),
            }
