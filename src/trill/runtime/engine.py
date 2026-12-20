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
import functools
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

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
from trill.runtime.sampler import (
    BatchedSamplingParams,
    SamplingParams,
    sample_tokens,
)
from trill.runtime.scheduler import (
    ContinuousBatchScheduler,
    RequestState,
    ScheduledStep,
    select_batch_bucket,
    select_bucket,
)
from trill.runtime.spec_decode import (
    DraftPolicy,
    SuffixLookupDrafter,
    commit_ssm_candidate_state,
    verify_draft_tokens,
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


def build_continue_decode_fn(
    model_forward: Callable[[Any, WindowBatch, HybridCacheState, Optional[TieredExpertSlots]], ForwardOutput],
    *,
    num_steps: int = 8,
    eos_check_every: int = 8,
    donate_cache: bool = True,
    has_mrope: bool = False,
):
    """Compile a fused on-device `continue_decode` loop via `jax.lax.while_loop`.

    Executes up to `num_steps` single-token decode steps per host dispatch,
    checking all-done EOS strictly every `eos_check_every` steps using
    `jax.lax.cond` (mirroring vLLM-TPU `runner/decode_loop.py`
    `_ALL_DONE_CHECK_EVERY = 8`).
    """
    k_steps = max(1, int(num_steps))
    check_every = max(1, int(eos_check_every))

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
        rng_key: jax.Array,
        ple_provider_dummy: Optional[jax.Array] = None,
    ):
        del ple_provider_dummy
        b = last_tokens.shape[0]
        seq_ids = jnp.where(active_mask, jnp.arange(b, dtype=jnp.int32), -1)
        cu_q_lens = jnp.arange(b + 1, dtype=jnp.int32)
        out_tokens = jnp.full((k_steps, b), -1, dtype=jnp.int32)
        out_counts = jnp.zeros((b,), dtype=jnp.int32)
        init_all_done = ~jnp.any(active_mask)

        # Carry: (step_idx, cache, cur_tok, cur_pos, cur_kv, active, rem, out_toks, out_cnt, key, all_done)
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
            rng_key,
            init_all_done,
        )

        def _cond(carry):
            step_idx, *_, all_done = carry
            return (step_idx < k_steps) & (~all_done)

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
                key,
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
            logits = fwd.logits[:b]
            key, step_key = jax.random.split(key)
            next_tok, _ = sample_tokens(logits, sampling, rng_key=step_key)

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

            # Check all-done reduction strictly every `check_every` steps!
            should_check = (next_step_idx % check_every) == 0
            new_all_done = jax.lax.cond(
                should_check,
                lambda a: ~jnp.any(a),
                lambda _: all_done,
                new_act,
            )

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
                key,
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
            final_key,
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
            final_key,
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
        # Note: On CPU JAX, donate_argnums still works for many shapes/buffers,
        # but disabling strict buffer invalidation only when needed keeps host
        # reference tests safe. Expose exact compile-time donation via flag.
        self._donate_flag = bool(donate_buffers)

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
        self.cache_state: HybridCacheState = self.model.init_cache(
            max_num_seqs=self.max_num_seqs,
            num_pages=self.num_kv_pages,
            page_size=self.page_size,
            dtype=self.cache_dtype,
        )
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

        # Operational state, concurrent stream delivery buffers & metrics.
        self._lock = threading.RLock()
        self._req_events: Dict[str, List[Tuple[List[int], Optional[str]]]] = {}
        self._paused: bool = False
        self._unloaded: bool = False
        self._total_prefill_tokens: int = 0
        self._total_decode_tokens: int = 0
        self._total_prefill_ms: float = 0.0
        self._total_decode_ms: float = 0.0
        self._total_spec_drafted: int = 0
        self._total_spec_accepted: int = 0
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # Identity, Tokenization & Checkpoint Construction
    # ------------------------------------------------------------------
    @property
    def model_id(self) -> str:
        return self.config.model_id

    @property
    def model_arch(self) -> str:
        return self.spec.arch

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
                        jax.random.PRNGKey(0),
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
    def _run_continue_decode_burst(
        self,
        active_reqs: List[RequestState],
        *,
        max_steps: Optional[int] = None,
    ) -> Tuple[List[RequestState], Dict[str, List[int]]]:
        """Run K fused single-token decode steps on device in one dispatch."""
        k = int(max_steps if max_steps is not None else self.config.continue_decode_steps)
        k = max(1, min(k, max(r.remaining_output_budget for r in active_reqs)))
        max_slot = max(r.seq_slot for r in active_reqs)
        b_pad = select_batch_bucket(max_slot + 1, self.config.batch_buckets)
        b_pad = max(b_pad, max_slot + 1)

        # Ensure KV page capacity for entire K-token burst up front.
        for req in active_reqs:
            if not self.scheduler._ensure_kv_capacity(req, req.num_computed_tokens + k):
                k = max(1, len(req.kv_blocks) * self.page_size - req.num_computed_tokens)

        last_toks = np.zeros((b_pad,), dtype=np.int32)
        positions = np.zeros((b_pad,), dtype=np.int32)
        kv_lens = np.zeros((b_pad,), dtype=np.int32)
        active_mask = np.zeros((b_pad,), dtype=bool)
        rem_steps = np.zeros((b_pad,), dtype=np.int32)
        params_list = [SamplingParams(temperature=0.0) for _ in range(b_pad)]
        max_stops = max(1, max(len(r.sampling_params.stop_token_ids) for r in active_reqs))
        stop_matrix = np.full((b_pad, max_stops), -1, dtype=np.int32)
        max_len_used = 1

        for req in active_reqs:
            s = req.seq_slot
            last_toks[s] = req.output_token_ids[-1] if req.output_token_ids else req.prompt_token_ids[-1]
            positions[s] = req.num_computed_tokens
            kv_lens[s] = req.num_computed_tokens
            active_mask[s] = True
            rem_steps[s] = req.remaining_output_budget
            params_list[s] = req.sampling_params
            max_len_used = max(max_len_used, len(req.kv_blocks))
            if not req.sampling_params.ignore_eos and req.sampling_params.stop_token_ids:
                for si, st in enumerate(req.sampling_params.stop_token_ids[:max_stops]):
                    stop_matrix[s, si] = int(st)

        table_width = min(
            self.scheduler.max_pages_per_seq,
            max(16, 1 << (max_len_used - 1).bit_length()),
        )
        block_tables = np.zeros((b_pad, table_width), dtype=np.int32)
        for req in active_reqs:
            if req.kv_blocks:
                n = min(len(req.kv_blocks), table_width)
                block_tables[req.seq_slot, :n] = np.asarray(req.kv_blocks[:n], dtype=np.int32)

        stop_arr = jnp.asarray(stop_matrix, dtype=jnp.int32)
        batched_params = BatchedSamplingParams.from_list(params_list)
        rng_key = jax.random.PRNGKey(int(active_reqs[0].sampling_params.seed) + self._step_count)

        t0 = time.perf_counter()
        cd_fn = self._get_continue_decode_fn(b_pad, k)
        (
            new_cache,
            emitted_arr,
            counts_arr,
            _final_tok,
            _final_pos,
            _final_kv,
            _final_act,
            _final_rem,
            _steps_run,
            _final_key,
            _all_done,
        ) = cd_fn(
            self.params,
            self.cache_state,
            self.tiered_slots,
            jnp.asarray(last_toks, dtype=jnp.int32),
            jnp.asarray(positions, dtype=jnp.int32),
            jnp.asarray(kv_lens, dtype=jnp.int32),
            jnp.asarray(block_tables, dtype=jnp.int32),
            jnp.asarray(active_mask, dtype=jnp.bool_),
            stop_arr,
            jnp.asarray(rem_steps, dtype=jnp.int32),
            batched_params,
            rng_key,
        )
        self.cache_state = new_cache
        emitted_np = np.asarray(emitted_arr, dtype=np.int32)
        counts_np = np.asarray(counts_arr, dtype=np.int32)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        emitted_by_req: Dict[str, List[int]] = {}
        updated: List[RequestState] = []
        now = time.monotonic()
        total_emitted = 0

        for req in active_reqs:
            s = req.seq_slot
            cnt = int(counts_np[s])
            toks = [int(t) for t in emitted_np[s][:cnt]] if emitted_np.ndim == 2 and emitted_np.shape[0] == b_pad else [
                int(emitted_np[i, s]) for i in range(cnt)
            ]
            # Validate per-request stop IDs (stop_union may have included another req's EOS).
            accepted: List[int] = []
            finished = False
            finish_reason = "stop"
            for tok in toks:
                if req.first_token_time is None:
                    req.first_token_time = now
                if len(req.output_token_ids) + len(accepted) >= req.sampling_params.max_tokens:
                    finished = True
                    finish_reason = "length"
                    break
                accepted.append(tok)
                if not req.sampling_params.ignore_eos and tok in req._stop_set:
                    finished = True
                    finish_reason = "stop"
                    break
                if len(req.output_token_ids) + len(accepted) >= req.sampling_params.max_tokens:
                    finished = True
                    finish_reason = "length"
                    break

            req.output_token_ids.extend(accepted)
            req.num_computed_tokens += len(accepted)
            req._last_emitted_count = len(accepted)
            total_emitted += len(accepted)
            emitted_by_req[req.request_id] = accepted
            if finished:
                self.scheduler._release_request(req, status="finished", finish_reason=finish_reason)
            updated.append(req)

        self._total_decode_tokens += total_emitted
        self._total_decode_ms += elapsed_ms
        self._step_count += 1
        return updated, emitted_by_req

    def _record_step_events(self, results: List[Tuple[RequestState, List[int]]]) -> None:
        for req, toks in results:
            inbox = self._req_events.get(req.request_id)
            if inbox is not None and (toks or req.is_done):
                inbox.append((list(toks), req.finish_reason if req.is_done else None))

    def step(self, *, allow_continue_decode: bool = True) -> List[Tuple[RequestState, List[int]]]:
        """Execute one scheduler step (or fused `continue_decode` burst when eligible)."""
        with self._lock:
            if self._paused or self._unloaded:
                return []
            self.scheduler._admit_waiting()
            if not self.scheduler._running:
                return []

            running_reqs = list(self.scheduler._running.values())
            all_decode = bool(running_reqs) and all(not r.is_prefilling for r in running_reqs)
            can_continue_decode = (
                allow_continue_decode
                and all_decode
                and self.scheduler.num_waiting == 0
                and self.config.continue_decode_steps > 1
                and not self.spec.uses_ple
                and self.expert_manager is None
                and self.config.spec.method == "none"
            )
            if can_continue_decode:
                updated_reqs, emitted_map = self._run_continue_decode_burst(running_reqs)
                results = [(r, emitted_map.get(r.request_id, [])) for r in updated_reqs]
                self._record_step_events(results)
                return results

            # Prepare suffix draft proposals before scheduling.
            for req in running_reqs:
                if not req.pending_draft_tokens:
                    self._maybe_prepare_draft(req)

            sched_step = self.scheduler.schedule_step()
            if sched_step is None:
                return []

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
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            emitted_by_req: Dict[str, List[int]] = {}
            n_accepted_by_req: Dict[str, int] = {}
            spec_n_acc_per_slot: Dict[int, int] = {}

            for seg in sched_step.segments:
                req = self.scheduler.get_request(seg.request_id)
                if req is None or not seg.emits_token or not seg.sample_row_indices:
                    continue

                if seg.kind == "spec_verify":
                    seg_logits = logits_all[seg.row_start : seg.row_end]
                    draft_arr = jnp.asarray(req.pending_draft_tokens[: seg.num_draft], dtype=jnp.int32)
                    rng_key = jax.random.PRNGKey(req.sampling_params.seed + self._step_count + seg.seq_slot)
                    vres = verify_draft_tokens(
                        seg_logits,
                        draft_arr,
                        req.sampling_params,
                        rng_key=rng_key,
                    )
                    n_acc = int(vres.n_accepted)
                    n_emit = int(vres.n_emitted)
                    toks = [int(t) for t in np.asarray(vres.emitted_tokens[:n_emit])]
                    emitted_by_req[req.request_id] = toks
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
                    row_idx = seg.sample_row_indices[0]
                    rng_key = jax.random.PRNGKey(req.sampling_params.seed + self._step_count + seg.seq_slot)
                    tok_arr, _ = sample_tokens(logits_all[row_idx], req.sampling_params, rng_key=rng_key)
                    emitted_by_req[req.request_id] = [int(tok_arr)]
                    if seg.kind == "decode":
                        self.draft_policy.record_round(
                            window_width=1,
                            n_accepted=0,
                            elapsed_ms=elapsed_ms,
                        )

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
            return results

    # ------------------------------------------------------------------
    # Public Thread-Safe Sync & Async API (for server/api.py)
    # ------------------------------------------------------------------
    def _default_stop_ids(self, sampling_params: SamplingParams) -> SamplingParams:
        if sampling_params.stop_token_ids or not self.spec.eos_token_ids:
            return sampling_params
        return SamplingParams(
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            top_k=sampling_params.top_k,
            min_p=sampling_params.min_p,
            presence_penalty=sampling_params.presence_penalty,
            max_tokens=sampling_params.max_tokens,
            stop_token_ids=tuple(self.spec.eos_token_ids),
            seed=sampling_params.seed,
            ignore_eos=sampling_params.ignore_eos,
        )

    def _decode_tokens(self, token_ids: Sequence[int]) -> str:
        if self.tokenizer is None or not token_ids:
            return ""
        try:
            return str(self.tokenizer.decode(list(token_ids), skip_special_tokens=False))
        except TypeError:
            return str(self.tokenizer.decode(list(token_ids)))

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

        while not req.is_done:
            if self._paused or self._unloaded:
                with self._lock:
                    self.scheduler.abort_request(rid)
                break
            updates = self.step(allow_continue_decode=allow_continue_decode)
            if not updates and not req.is_done:
                time.sleep(0.0005)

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
            text=self._decode_tokens(req.output_token_ids),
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
        with self._lock:
            self._req_events[rid] = []
            self.scheduler.add_request(req)

        try:
            while not req.is_done:
                if self._paused or self._unloaded:
                    with self._lock:
                        self.scheduler.abort_request(rid)
                    yield GenerationChunk(
                        request_id=rid,
                        token_ids=[],
                        finish_reason="abort",
                        prompt_tokens=req.prompt_len,
                        completion_tokens=len(req.output_token_ids),
                        prefix_hit_tokens=req.num_prefill_hit_tokens,
                    )
                    return
                # Step engine; collect all deltas queued for this request (even if
                # another concurrent thread executed the step containing our request!).
                with self._lock:
                    inbox = self._req_events.get(rid, [])
                    pending = list(inbox)
                    inbox.clear()
                if not pending and not req.is_done:
                    self.step(allow_continue_decode=allow_continue_decode)
                    with self._lock:
                        inbox = self._req_events.get(rid, [])
                        pending = list(inbox)
                        inbox.clear()
                if pending:
                    for toks, fin_reason in pending:
                        yield GenerationChunk(
                            request_id=rid,
                            token_ids=toks,
                            text=self._decode_tokens(toks),
                            finish_reason=fin_reason,
                            prompt_tokens=req.prompt_len,
                            completion_tokens=len(req.output_token_ids),
                            prefix_hit_tokens=req.num_prefill_hit_tokens,
                            prefill_progress=1.0,
                        )
                elif req.is_prefilling:
                    yield GenerationChunk(
                        request_id=rid,
                        token_ids=[],
                        prompt_tokens=req.prompt_len,
                        completion_tokens=0,
                        prefix_hit_tokens=req.num_prefill_hit_tokens,
                        prefill_progress=req.num_computed_tokens / max(1, req.prompt_len),
                    )
            # Drain any final event written right as req finished.
            with self._lock:
                inbox = self._req_events.get(rid, [])
                pending = list(inbox)
                inbox.clear()
            for toks, fin_reason in pending:
                yield GenerationChunk(
                    request_id=rid,
                    token_ids=toks,
                    text=self._decode_tokens(toks),
                    finish_reason=fin_reason,
                    prompt_tokens=req.prompt_len,
                    completion_tokens=len(req.output_token_ids),
                    prefix_hit_tokens=req.num_prefill_hit_tokens,
                    prefill_progress=1.0,
                )
        finally:
            with self._lock:
                self._req_events.pop(rid, None)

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

        def _producer() -> None:
            try:
                for chunk in self.generate_stream_sync(
                    prompt_token_ids,
                    sampling_params,
                    request_id=request_id,
                    extra_key=extra_key,
                    allow_continue_decode=allow_continue_decode,
                ):
                    loop.call_soon_threadsafe(q.put_nowait, chunk)
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        thread = threading.Thread(target=_producer, daemon=True, name="trill-gen-worker")
        thread.start()
        while True:
            item = await q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item

    def pause(self, *, unload: bool = False) -> Dict[str, Any]:
        """Pause new admissions/steps; optionally report busy if requests active."""
        with self._lock:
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
            }
