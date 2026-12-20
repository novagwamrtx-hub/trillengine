"""Comprehensive unit & end-to-end tests for trill.runtime."""
from __future__ import annotations

import asyncio
import concurrent.futures
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.config import EngineConfig, SpecDecodeConfig
from trill.memory.expert_tier import TieredExpertManager
from trill.memory.kv_pool import HybridPagePool
from trill.models.base import (
    ForwardOutput,
    HybridCacheState,
    ModelSpec,
    TieredExpertSlots,
    TrillModel,
    WindowBatch,
)
from trill.runtime.engine import TrillEngine, build_continue_decode_fn
from trill.runtime.sampler import (
    BatchedSamplingParams,
    SamplingParams,
    apply_presence_penalty,
    build_presence_mask,
    compute_probs,
    sample_greedy,
    sample_tokens,
)
from trill.runtime.scheduler import (
    ContinuousBatchScheduler,
    RequestState,
    select_batch_bucket,
    select_bucket,
)
from trill.runtime.spec_decode import (
    CONF_BIN_EDGES,
    INITIAL_PAUSE_ROUNDS,
    MAX_PAUSE_ROUNDS,
    PLAIN_STALE_ROUNDS,
    RESIDENT_ROW_SLOPE,
    STALE_ROUNDS,
    CentroidMaskedLMHead,
    DraftPolicy,
    DraftVocabShortlist,
    SuffixLookupDrafter,
    commit_ssm_candidate_state,
    prior_base_cost,
    reuse_cached_sparse_indices,
    rewind_kv_cursor,
    suffix_prior_for_match_len,
    verify_draft_tokens,
)


# ---------------------------------------------------------------------------
# Tiny self-contained hybrid model (KV attention + recurrent SSM + optional PLE/MoE)
# ---------------------------------------------------------------------------

@jax.tree_util.register_pytree_node_class
@dataclass
class TinyHybridParams:
    embed: jax.Array       # [V, D]
    w_q: jax.Array         # [D, D]
    w_k: jax.Array         # [D, D]
    w_v: jax.Array         # [D, D]
    w_o: jax.Array         # [D, D]
    w_ssm: jax.Array       # [D, D]
    w_head: jax.Array      # [V, D]
    decay: float = 0.85

    def tree_flatten(self):
        return (
            (self.embed, self.w_q, self.w_k, self.w_v, self.w_o, self.w_ssm, self.w_head),
            (self.decay,),
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, decay=aux_data[0])


class TinyHybridModel(TrillModel):
    """Exact causal attention + recurrent state model for testing TrillEngine end-to-end."""

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 16,
        *,
        uses_recurrent: bool = True,
        uses_ple: bool = False,
        ple_embed_dim: int = 8,
        uses_tiered_experts: bool = False,
        num_experts: int = 4,
        eos_token_ids: Tuple[int, ...] = (31,),
        has_mrope: bool = False,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.uses_recurrent = uses_recurrent
        self.spec = ModelSpec(
            arch="tiny_hybrid",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=1,
            num_attn_layers=1,
            num_recurrent_layers=1 if uses_recurrent else 0,
            num_moe_layers=1 if uses_tiered_experts else 0,
            num_attention_heads=1,
            num_kv_heads=1,
            head_dim=hidden_size,
            max_model_len=256,
            page_size=4,
            draft_method="none",
            uses_ple=uses_ple,
            ple_embed_dim=ple_embed_dim if uses_ple else 0,
            uses_tiered_experts=uses_tiered_experts,
            num_experts=num_experts if uses_tiered_experts else 0,
            num_experts_per_tok=2 if uses_tiered_experts else 0,
            has_mrope=has_mrope,
            eos_token_ids=eos_token_ids,
        )

    @classmethod
    def create_tiny_config_and_weights(
        cls,
        seed: int = 0,
        **overrides: Any,
    ) -> Tuple["TinyHybridModel", TinyHybridParams]:
        model = cls(**overrides)
        key = jax.random.PRNGKey(seed)
        keys = jax.random.split(key, 7)
        v, d = model.vocab_size, model.hidden_size
        params = TinyHybridParams(
            embed=jax.random.normal(keys[0], (v, d), dtype=jnp.float32) * 0.2,
            w_q=jax.random.normal(keys[1], (d, d), dtype=jnp.float32) * 0.15,
            w_k=jax.random.normal(keys[2], (d, d), dtype=jnp.float32) * 0.15,
            w_v=jax.random.normal(keys[3], (d, d), dtype=jnp.float32) * 0.15,
            w_o=jax.random.normal(keys[4], (d, d), dtype=jnp.float32) * 0.15,
            w_ssm=jax.random.normal(keys[5], (d, d), dtype=jnp.float32) * 0.1,
            w_head=jax.random.normal(keys[6], (v, d), dtype=jnp.float32) * 0.3,
        )
        return model, params

    def init_cache(
        self,
        max_num_seqs: int,
        num_pages: int,
        page_size: int = 4,
        dtype: jnp.dtype = jnp.float32,
    ) -> HybridCacheState:
        d = self.hidden_size
        return HybridCacheState(
            kv_pages=jnp.zeros((1, num_pages, page_size, 1, 2 * d), dtype=dtype),
            ssm_states=jnp.zeros((1, max_num_seqs, 1, d, 1), dtype=jnp.float32),
        )

    def forward_window(
        self,
        params: TinyHybridParams,
        batch: WindowBatch,
        cache_state: HybridCacheState,
        *,
        tiered_slots: Optional[TieredExpertSlots] = None,
        return_all_logits: bool = True,
        capture_target_hidden: bool = False,
    ) -> ForwardOutput:
        del return_all_logits, capture_target_hidden
        t_pad = batch.token_ids.shape[0]
        d = self.hidden_size
        kv_layer = cache_state.kv_pages[0]  # [P, ps, 1, 2*D]
        num_pages, page_size, _, _ = kv_layer.shape
        b_max = cache_state.ssm_states.shape[1]
        b_bt = batch.block_tables.shape[0]
        max_pages = batch.block_tables.shape[1]
        pos_1d = batch.positions[0] if batch.positions.ndim == 2 else batch.positions

        x = params.embed[jnp.clip(batch.token_ids, 0, self.vocab_size - 1)]
        if batch.ple_embeddings is not None:
            ple = batch.ple_embeddings.astype(jnp.float32)
            # Fold PLE dims into hidden size deterministically.
            if ple.shape[-1] <= d:
                x = x.at[:, : ple.shape[-1]].add(ple * 0.05)

        q = x @ params.w_q.T
        k = x @ params.w_k.T
        v = x @ params.w_v.T

        # Write valid rows into paged KV cache.
        valid = batch.seq_ids >= 0
        safe_seq_bt = jnp.clip(batch.seq_ids, 0, b_bt - 1)
        safe_pos = jnp.maximum(pos_1d, 0)
        lp = jnp.clip(safe_pos // page_size, 0, max_pages - 1)
        po = safe_pos % page_size
        pp = jnp.clip(batch.block_tables[safe_seq_bt, lp], 0, num_pages - 1)

        total_slots = num_pages * page_size
        kv_flat = kv_layer.reshape(total_slots, 2 * d)
        kv_new = jnp.concatenate([k, v], axis=-1).astype(kv_flat.dtype)
        flat_idx = jnp.where(valid, pp * page_size + po, total_slots)
        kv_flat = kv_flat.at[flat_idx].set(kv_new, mode="drop")
        kv_layer_new = kv_flat.reshape(num_pages, page_size, 1, 2 * d)

        # Exact causal attention + sequential SSM update producing candidate_ssm_states.
        ssm_state = cache_state.ssm_states[0]  # [B_max, 1, D, 1]
        cand_len = batch.spec_num_draft + 1
        cand_states = jnp.zeros((cand_len, 1, b_max, 1, d, 1), dtype=jnp.float32)

        def _row_attend(i):
            s = batch.seq_ids[i]
            p = pos_1d[i]
            is_v = s >= 0
            s_bt = jnp.clip(s, 0, b_bt - 1)
            # Gather all positions 0..max_pos for this sequence via block table.
            max_kv = num_pages * page_size
            pos_grid = jnp.arange(max_kv, dtype=jnp.int32)
            # Restrict to positions <= p AND within valid block_table range.
            cap_pos = max_pages * page_size
            lp_g = jnp.clip(pos_grid // page_size, 0, max_pages - 1)
            po_g = pos_grid % page_size
            pp_g = jnp.clip(batch.block_tables[s_bt, lp_g], 0, num_pages - 1)
            kv_g = kv_layer_new[pp_g, po_g, 0, :]  # [max_kv, 2*D]
            k_g = kv_g[:, :d].astype(jnp.float32)
            v_g = kv_g[:, d:].astype(jnp.float32)
            scores = (k_g @ q[i].astype(jnp.float32)) / jnp.sqrt(float(d))
            mask = (pos_grid <= p) & (pos_grid < cap_pos) & is_v
            scores = jnp.where(mask, scores, -1e9)
            attn = jax.nn.softmax(scores)
            return attn @ v_g

        ctx = jax.vmap(_row_attend)(jnp.arange(t_pad, dtype=jnp.int32))

        # Sequential recurrent SSM update over window rows (exact rollback tracking).
        ssm_cur = ssm_state

        def _ssm_step(carry, i):
            st, cands = carry
            s = batch.seq_ids[i]
            is_v = s >= 0
            s_cl = jnp.clip(s, 0, b_max - 1)
            delta = (x[i] @ params.w_ssm.T)[:, None]  # [D, 1]
            new_st_s = params.decay * st[s_cl, 0] + delta
            st_updated = jnp.where(is_v, st.at[s_cl, 0].set(new_st_s), st)
            ssm_read = jnp.where(is_v, new_st_s[:, 0], jnp.zeros((d,), dtype=jnp.float32))
            # Record per-position candidate state relative to segment start for spec verify.
            seg_start = batch.cu_q_lens[jnp.clip(s_cl, 0, batch.cu_q_lens.shape[0] - 1)]
            local_i = jnp.clip(i - seg_start, 0, cand_len - 1)
            # Only write snapshot for valid rows into slot s_cl at index local_i.
            cur_snap = cands[local_i, 0, s_cl]
            new_snap = jnp.where(is_v, st_updated[s_cl], cur_snap)
            cands = cands.at[local_i, 0, s_cl].set(new_snap)
            return (st_updated, cands), ssm_read

        if self.uses_recurrent:
            (ssm_final, cand_states), ssm_outs = jax.lax.scan(
                _ssm_step,
                (ssm_cur, cand_states),
                jnp.arange(t_pad, dtype=jnp.int32),
            )
            h = (ctx + ssm_outs) @ params.w_o.T + x
        else:
            ssm_final = ssm_cur
            cand_states = None
            h = ctx @ params.w_o.T + x
        logits = (h @ params.w_head.T).astype(jnp.float32)

        routed_ids = None
        if self.spec.uses_tiered_experts:
            top_e = jnp.argsort(-(logits[:, : self.spec.num_experts]), axis=-1)[
                :, : self.spec.num_experts_per_tok
            ].astype(jnp.int32)
            routed_ids = top_e[None, :, :]  # [1, T_pad, TOP_K]
            if tiered_slots is not None and tiered_slots.slot_map is not None:
                # Touch slot_map to verify zero recompilation on mutation.
                logits = logits + 0.0 * jnp.sum(tiered_slots.slot_map).astype(jnp.float32)

        new_cache = HybridCacheState(
            kv_pages=kv_layer_new[None, ...],
            ssm_states=ssm_final[None, ...],
        )
        return ForwardOutput(
            logits=logits,
            hidden_states=h,
            cache_state=new_cache,
            candidate_ssm_states=cand_states,
            routed_expert_ids=routed_ids,
        )

    def draft_step(self, params, hidden_states, input_ids, positions, cache_state=None, **kwargs):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. Sampler tests
# ---------------------------------------------------------------------------

def test_sampler_greedy_bit_identical_across_window_widths():
    key = jax.random.PRNGKey(42)
    base_logits = jax.random.normal(key, (16, 2048), dtype=jnp.float32)
    # Inject deliberate exact ties in row 0 and row 3 to test deterministic tie-break.
    base_logits = base_logits.at[0, 17].set(5.0).at[0, 99].set(5.0).at[0, 1024].set(5.0)
    base_logits = base_logits.at[3, 500].set(10.0).at[3, 501].set(10.0)

    # BF16 cast logits (mimicking model outputs before FP32 reduction).
    bf16_logits = base_logits.astype(jnp.bfloat16)

    jit_greedy = jax.jit(lambda x: sample_greedy(x))
    jit_sample = jax.jit(lambda x: sample_tokens(x, SamplingParams(temperature=0.0))[0])

    # Reference T=1 for every row individually.
    ref_ids = [int(jit_greedy(bf16_logits[i : i + 1])[0]) for i in range(16)]
    assert ref_ids[0] == 17  # lowest-index deterministic tie break
    assert ref_ids[3] == 500

    for width in (1, 2, 4, 5, 8, 9, 16):
        win = bf16_logits[:width]
        got_greedy = [int(t) for t in np.asarray(jit_greedy(win))]
        got_sample = [int(t) for t in np.asarray(jit_sample(win))]
        assert got_greedy == ref_ids[:width], f"Mismatch at width={width}"
        assert got_sample == ref_ids[:width], f"Mismatch in sample_tokens at width={width}"


def test_sampler_filtering_presence_and_batched():
    logits = jnp.array([[5.0, 4.9, 4.0, 1.0, -2.0], [1.0, 1.0, 1.0, 1.0, 1.0]], dtype=jnp.float32)

    # Presence penalty acts row-independently.
    seen = jnp.array([[0, 2, -1], [4, -1, -1]], dtype=jnp.int32)
    mask = build_presence_mask(seen, vocab_size=5)
    assert np.array_equal(np.asarray(mask[0]), [True, False, True, False, False])
    assert np.array_equal(np.asarray(mask[1]), [False, False, False, False, True])

    penalized = apply_presence_penalty(logits, mask, penalty=1.0)
    assert np.isclose(float(penalized[0, 0]), 4.0)
    assert np.isclose(float(penalized[0, 1]), 4.9)
    assert np.isclose(float(penalized[1, 0]), 1.0)  # row 1 unaffected by row 0

    # top_k=2 keeps strictly 2 tokens.
    probs_k = np.asarray(compute_probs(logits[0], SamplingParams(temperature=1.0, top_k=2)))
    assert np.isclose(probs_k.sum(), 1.0, atol=1e-6)
    assert np.count_nonzero(probs_k > 0) == 2
    assert probs_k[0] > 0 and probs_k[1] > 0

    # min_p=0.5 removes tokens with p < 0.5 * max_p (logit < max_logit + log(0.5)).
    probs_m = np.asarray(compute_probs(logits[0], SamplingParams(temperature=1.0, min_p=0.5)))
    assert np.isclose(probs_m.sum(), 1.0, atol=1e-6)
    assert probs_m[0] > 0 and probs_m[1] > 0
    assert probs_m[3] == 0.0 and probs_m[4] == 0.0

    # top_p=0.6 keeps minimal nucleus.
    probs_p = np.asarray(compute_probs(logits[0], SamplingParams(temperature=1.0, top_p=0.6)))
    assert np.isclose(probs_p.sum(), 1.0, atol=1e-6)
    assert np.count_nonzero(probs_p > 0) <= 2

    # BatchedSamplingParams mixes greedy row 0 + stochastic row 1.
    bp = BatchedSamplingParams.from_list([
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.0, top_k=3, seed=7),
    ])
    toks, probs = sample_tokens(logits, bp, rng_key=jax.random.PRNGKey(7))
    assert int(toks[0]) == 0
    assert float(probs[0, 0]) == 1.0
    assert np.isclose(float(jnp.sum(probs[1])), 1.0, atol=1e-6)
    assert np.count_nonzero(np.asarray(probs[1]) > 0) == 3


# ---------------------------------------------------------------------------
# 2. Speculative decoding tests
# ---------------------------------------------------------------------------

def test_draft_policy_cost_model_and_priors():
    # Resident slope (all-in-HBM TPU): kResidentRow = 0.14 -> t=8 => 1.98.
    assert np.isclose(RESIDENT_ROW_SLOPE, 0.14)
    assert np.isclose(prior_base_cost(1, 0.0), 1.0)
    assert np.isclose(prior_base_cost(8, 0.0), 1.98)

    # Spilled curve anchors: t=2->1.35, 4->2.05, 8->3.6, 16->6.4.
    assert np.isclose(prior_base_cost(2, 1.0), 1.35)
    assert np.isclose(prior_base_cost(4, 1.0), 2.05)
    assert np.isclose(prior_base_cost(8, 1.0), 3.6)
    assert np.isclose(prior_base_cost(16, 1.0), 6.4)
    # Linear interpolation at off_card_share=0.5.
    assert np.isclose(prior_base_cost(8, 0.5), 0.5 * (1.98 + 3.6))

    policy = DraftPolicy(max_draft_tokens=8, off_card_share=0.0, initial_scale_ms=2.0)
    # Fast scale EMA (alpha=0.2) on t=1.
    policy.record_round(1, 0, elapsed_ms=10.0)
    assert np.isclose(policy.scale, 10.0)  # cold start initializes directly
    policy.record_round(1, 0, elapsed_ms=20.0)
    assert np.isclose(policy.scale, 0.8 * 10.0 + 0.2 * 20.0)  # 12.0

    # Slow base(t) EMA (alpha=0.1) & staleness after STALE_ROUNDS=64.
    policy.record_round(4, 2, elapsed_ms=18.0)
    assert not policy.is_base_stale(4)
    learned_base = policy.base_cost(4)
    policy.record_round(4, 2, elapsed_ms=24.0)
    assert policy.base_cost(4) != learned_base
    for _ in range(STALE_ROUNDS + 1):
        policy.record_round(1, 0, elapsed_ms=10.0)
    assert policy.is_base_stale(4)
    assert np.isclose(policy.base_cost(4), prior_base_cost(4, 0.0))


def test_draft_policy_autopause_backoff_and_conf_calibration():
    policy = DraftPolicy(max_draft_tokens=8, off_card_share=0.0, initial_scale_ms=1.0, initial_window=2)
    policy.record_round(1, 0, elapsed_ms=1.0)  # plain tps = 1.0 tok/ms

    # Drive a losing 64-round stretch (1 tok emitted / 5.0 ms = 0.2 tok/ms < 1.0).
    for _ in range(64):
        policy.record_round(3, 0, elapsed_ms=5.0)
    assert policy.state == "paused"
    assert policy.pause_len == INITIAL_PAUSE_ROUNDS  # 16
    assert policy.choose_draft_len([0.99, 0.99, 0.99]) == 0

    # Wait out 16 plain paused rounds -> enters probing (8 rounds).
    for _ in range(INITIAL_PAUSE_ROUNDS):
        policy.record_round(1, 0, elapsed_ms=1.0)
    assert policy.state == "probing"
    assert policy.probe_remaining == 8

    # Fail probe -> pause length doubles 16 -> 32!
    for _ in range(8):
        policy.record_round(3, 0, elapsed_ms=5.0)
    assert policy.state == "paused"
    assert policy.pause_len == 32

    # Wait out 32 -> fail probe again -> 64 -> 128 -> 256 cap.
    expected = 64
    while expected <= MAX_PAUSE_ROUNDS:
        for _ in range(policy.pause_remaining):
            policy.record_round(1, 0, elapsed_ms=1.0)
        for _ in range(8):
            policy.record_round(3, 0, elapsed_ms=5.0)
        assert policy.pause_len == expected
        expected *= 2
    # One more failure stays capped at 256.
    for _ in range(policy.pause_remaining):
        policy.record_round(1, 0, elapsed_ms=1.0)
    for _ in range(8):
        policy.record_round(3, 0, elapsed_ms=5.0)
    assert policy.pause_len == MAX_PAUSE_ROUNDS

    # Successful probe recovers back to active and resets pause_len=16.
    for _ in range(policy.pause_remaining):
        policy.record_round(1, 0, elapsed_ms=1.0)
    for _ in range(8):
        policy.record_round(5, 4, elapsed_ms=1.5)  # 5 tok / 1.5 ms = 3.33 >> 1.0
    assert policy.state == "active"
    assert policy.pause_len == INITIAL_PAUSE_ROUNDS

    # Confidence calibration: edges match Basalt & window+1 probe when joint >= 0.85.
    assert CONF_BIN_EDGES == (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)
    p2 = DraftPolicy(max_draft_tokens=6, off_card_share=0.0, initial_window=2)
    for _ in range(20):
        p2.record_round(3, 2, elapsed_ms=1.2, draft_confidences=[0.99, 0.99])
    assert p2.joint_acceptance([0.99, 0.99]) >= 0.85
    chosen = p2.choose_draft_len([0.99, 0.99, 0.99, 0.99])
    assert chosen >= 3  # probed window + 1!

    # Plain re-check triggers after 512 draft rounds when gain < 1.5.
    p3 = DraftPolicy(max_draft_tokens=4, off_card_share=0.5)
    p3.rounds_since_plain = PLAIN_STALE_ROUNDS
    assert p3.choose_draft_len([0.55, 0.55, 0.55]) == 0


def test_suffix_lookup_drafter_and_priors():
    assert suffix_prior_for_match_len(3) == 0.75
    assert suffix_prior_for_match_len(6) == 0.88
    assert suffix_prior_for_match_len(12) == 0.93
    assert suffix_prior_for_match_len(24) == 0.96

    drafter = SuffixLookupDrafter(min_match=2, max_match=64)
    # Code/JSON style repeated block with 6-token matching suffix.
    ctx = [10, 11, 12, 13, 14, 15, 20, 21, 22, 99, 10, 11, 12, 13, 14, 15]
    sd = drafter.draft(ctx, max_draft_tokens=3)
    assert sd.match_len == 6
    assert sd.tokens == [20, 21, 22]
    assert sd.prior_accept_prob == 0.88

    # Long match >= 24.
    pattern = list(range(1, 31))
    ctx_long = pattern + [100, 101, 102] + pattern[:26]
    sd_long = drafter.draft(ctx_long, max_draft_tokens=3)
    assert sd_long.match_len == 26
    assert sd_long.tokens == [27, 28, 29]
    assert sd_long.prior_accept_prob == 0.96


def test_vocab_shortlist_and_centroid_masked_lm_head():
    rng = np.random.default_rng(123)
    vocab_size, dim = 64, 16
    w = rng.normal(size=(vocab_size, dim)).astype(np.float32)
    h = rng.normal(size=(3, dim)).astype(np.float32)

    shortlist = DraftVocabShortlist([0, 5, 10, 20, 42])
    assert shortlist.size == 5
    short_logits = shortlist.project_lm_head(jnp.asarray(h), jnp.asarray(w))
    full_ref = h @ w.T
    assert np.allclose(np.asarray(short_logits), full_ref[:, [0, 5, 10, 20, 42]], atol=1e-5)
    scattered = shortlist.scatter_to_full_vocab(short_logits, vocab_size=vocab_size)
    assert scattered.shape == (3, vocab_size)
    assert float(scattered[0, 1]) < -1e20
    assert np.isclose(float(scattered[0, 42]), float(full_ref[0, 42]), atol=1e-5)

    # Dynamic CentroidMaskedLMHead slashes evaluated vocab rows & stays static inside jit.
    cmh = CentroidMaskedLMHead.build_from_embeddings(w, num_clusters=8, top_k_clusters=2, seed=0)
    compact_fn = jax.jit(lambda x, lw: cmh.forward_compact(x, lw))
    cand_logits, cand_ids, cand_valid = compact_fn(jnp.asarray(h), jnp.asarray(w))
    assert cand_logits.shape[-1] < vocab_size  # slashes drafter lm_head BW!
    for row in range(3):
        for j in range(cand_logits.shape[-1]):
            if bool(cand_valid[row, j]):
                tid = int(cand_ids[row, j])
                assert np.isclose(float(cand_logits[row, j]), float(full_ref[row, tid]), atol=1e-5)

    masked_full = cmh.forward_masked(jnp.asarray(h), jnp.asarray(w))
    assert masked_full.shape == (3, vocab_size)
    # Exact match for every token that survived the top-k clusters.
    surviving = masked_full > -1e20
    assert jnp.all(jnp.abs(jnp.where(surviving, masked_full - jnp.asarray(full_ref), 0.0)) < 1e-4)


def test_verify_draft_tokens_greedy_stochastic_and_rollback():
    # Greedy: n_acc = 0, partial = 2, full = 3 (bonus).
    logits = jnp.zeros((4, 10), dtype=jnp.float32)
    logits = logits.at[0, 2].set(5.0).at[1, 5].set(5.0).at[2, 7].set(5.0).at[3, 9].set(5.0)

    r0 = verify_draft_tokens(logits, jnp.array([1, 5, 7], dtype=jnp.int32), SamplingParams(temperature=0.0))
    assert int(r0.n_accepted) == 0 and int(r0.n_emitted) == 1
    assert np.array_equal(np.asarray(r0.emitted_tokens[:1]), [2])

    r2 = verify_draft_tokens(logits, jnp.array([2, 5, 8], dtype=jnp.int32), SamplingParams(temperature=0.0))
    assert int(r2.n_accepted) == 2 and int(r2.n_emitted) == 3
    assert np.array_equal(np.asarray(r2.emitted_tokens[:3]), [2, 5, 7])

    r3 = verify_draft_tokens(logits, jnp.array([2, 5, 7], dtype=jnp.int32), SamplingParams(temperature=0.0))
    assert int(r3.n_accepted) == 3 and int(r3.n_emitted) == 4
    assert np.array_equal(np.asarray(r3.emitted_tokens[:4]), [2, 5, 7, 9])

    # Stochastic rejection sampling: verify marginal P(emitted[0] == x) matches target p_0(x)!
    target_logits = jnp.array([[0.2, 1.5, -0.5, 0.8], [0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)
    draft_logits = jnp.array([[1.2, 0.1, 0.5, -0.2]], dtype=jnp.float32)
    p_target = np.asarray(jax.nn.softmax(target_logits[0]))
    q_draft = jax.nn.softmax(draft_logits)  # [1, 4]
    sp = SamplingParams(temperature=1.0)

    n_trials = 4000
    keys = jax.random.split(jax.random.PRNGKey(2026), n_trials)
    q_probs = q_draft[0]

    def _one_trial(k):
        k_d, k_v = jax.random.split(k)
        d_tok = jax.random.categorical(k_d, draft_logits[0]).astype(jnp.int32)[None]
        res = verify_draft_tokens(
            target_logits,
            d_tok,
            sp,
            rng_key=k_v,
            draft_probs=q_draft,
        )
        return res.emitted_tokens[0]

    samples = np.asarray(jax.jit(jax.vmap(_one_trial))(keys))
    empirical = np.bincount(samples, minlength=4) / float(n_trials)
    tv_dist = 0.5 * np.abs(empirical - p_target).sum()
    assert tv_dist < 0.03, f"Stochastic spec verify distribution mismatch: TV={tv_dist:.4f}"

    # SSM rollback & KV rewind helpers.
    cand = jnp.arange(4 * 2 * 3 * 2, dtype=jnp.float32).reshape(4, 2, 3, 2)
    picked_single = commit_ssm_candidate_state(cand, jnp.int32(2))
    assert np.array_equal(np.asarray(picked_single), np.asarray(cand[2]))
    picked_batched = commit_ssm_candidate_state(cand, jnp.array([0, 2, 3], dtype=jnp.int32), batched_axis=2)
    assert picked_batched.shape == (2, 3, 2)
    assert np.array_equal(np.asarray(picked_batched[:, 0]), np.asarray(cand[0, :, 0]))
    assert np.array_equal(np.asarray(picked_batched[:, 1]), np.asarray(cand[2, :, 1]))
    assert np.array_equal(np.asarray(picked_batched[:, 2]), np.asarray(cand[3, :, 2]))

    assert int(rewind_kv_cursor(kv_len_after_verify=14, num_draft=3, n_accepted=1)) == 12
    assert reuse_cached_sparse_indices(jnp.zeros((2, 4, 8)), 1) is not None


# ---------------------------------------------------------------------------
# 3. Scheduler tests (APC v1, chunked prefill, continuous batching, async)
# ---------------------------------------------------------------------------

def test_scheduler_chunked_prefill_apc_and_continuous_batching():
    assert select_bucket(5, (1, 4, 8, 16)) == 8
    assert select_batch_bucket(3, (1, 4, 8)) == 4

    pool = HybridPagePool(num_blocks=64, page_size=4, enable_prefix_caching=True)
    sched = ContinuousBatchScheduler(
        pool,
        max_num_seqs=4,
        max_model_len=64,
        max_tokens_per_step=6,
        prefill_chunk_size=4,
        token_buckets=(1, 4, 8, 16),
        batch_buckets=(1, 2, 4),
    )

    # Request A: 10-token prompt -> requires 3 chunked prefill steps (4 + 4 + 2).
    prompt_a = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    req_a = RequestState("a", prompt_a, SamplingParams(max_tokens=4, stop_token_ids=(99,)))
    sched.add_request(req_a)

    s1 = sched.schedule_step()
    assert s1 is not None and s1.segments[0].q_len == 4 and not s1.segments[0].emits_token
    sched.reconcile_step(s1, {})
    assert req_a.num_computed_tokens == 4

    s2 = sched.schedule_step()
    assert s2 is not None and s2.segments[0].q_len == 4 and not s2.segments[0].emits_token
    sched.reconcile_step(s2, {})
    assert req_a.num_computed_tokens == 8

    # Admit Request B sharing first 8 tokens (2 full blocks cached in APC v1!).
    prompt_b = prompt_a[:8] + [20, 21]
    req_b = RequestState("b", prompt_b, SamplingParams(max_tokens=2))
    sched.add_request(req_b)

    # Step 3 runs Request A's final 2 prefill tokens AND Request B's remaining 2 tokens
    # (hitting 8 prefix tokens from APC v1!) inside ONE static-bucketed WindowBatch!
    s3 = sched.schedule_step()
    assert s3 is not None
    assert len(s3.segments) == 2
    assert req_b.num_prefill_hit_tokens == 8
    assert s3.token_bucket == 4
    # Monotone cu_q_lens invariant holds strictly!
    cu = np.asarray(s3.batch.cu_q_lens)
    assert np.all(cu[:-1] <= cu[1:])

    # Test async placeholder reconciliation on step 4 (decode).
    sched.reconcile_step(s3, {"a": [50], "b": [60]})
    assert req_a.output_token_ids == [50] and req_b.output_token_ids == [60]
    s4 = sched.schedule_step(use_async_placeholder=True)
    assert s4 is not None and s4.placeholder_request_ids == ["a", "b"]
    assert sched.has_inflight
    # Reconcile real outputs -> finishes req_b at max_tokens=2, keeps req_a running.
    sched.reconcile_step(s4, {"a": [51], "b": [61]})
    assert not sched.has_inflight
    assert req_b.is_done and req_b.finish_reason == "length"
    assert not req_a.is_done and req_a.num_computed_tokens == 11

    # Verify slot monotonicity even after slot 0 finishes and slot 1 remains!
    req_c = RequestState("c", [1, 2, 3, 4], SamplingParams(max_tokens=2))
    sched.add_request(req_c)
    s5 = sched.schedule_step()
    assert s5 is not None
    cu5 = np.asarray(s5.batch.cu_q_lens)
    assert np.all(cu5[:-1] <= cu5[1:])

    assert sched.clear_prefix_cache() >= 0


# ---------------------------------------------------------------------------
# 4. End-to-end TrillEngine tests (continue_decode, spec rollback, PLE, MoE)
# ---------------------------------------------------------------------------

def _reference_autoregressive_greedy(model: TinyHybridModel, params: TinyHybridParams, prompt: List[int], max_tokens: int) -> List[int]:
    """Ground-truth step-by-step greedy decode for parity verification."""
    cache = model.init_cache(max_num_seqs=1, num_pages=32, page_size=4, dtype=jnp.float32)
    bt = jnp.arange(16, dtype=jnp.int32)[None, :]
    # Prefill token-by-token through forward_window.
    p_len = len(prompt)
    batch = WindowBatch(
        token_ids=jnp.asarray(prompt, dtype=jnp.int32),
        positions=jnp.arange(p_len, dtype=jnp.int32),
        seq_ids=jnp.zeros((p_len,), dtype=jnp.int32),
        cu_q_lens=jnp.asarray([0, p_len], dtype=jnp.int32),
        kv_lens=jnp.asarray([p_len], dtype=jnp.int32),
        block_tables=bt,
        distribution=jnp.asarray([0, 1, 1], dtype=jnp.int32),
        spec_num_draft=0,
    )
    out = model.forward_window(params, batch, cache)
    cache = out.cache_state
    tok = int(sample_greedy(out.logits[p_len - 1]))
    generated = [tok]
    pos = p_len
    for _ in range(max_tokens - 1):
        b1 = WindowBatch(
            token_ids=jnp.asarray([tok], dtype=jnp.int32),
            positions=jnp.asarray([pos], dtype=jnp.int32),
            seq_ids=jnp.asarray([0], dtype=jnp.int32),
            cu_q_lens=jnp.asarray([0, 1], dtype=jnp.int32),
            kv_lens=jnp.asarray([pos + 1], dtype=jnp.int32),
            block_tables=bt,
            distribution=jnp.asarray([1, 1, 1], dtype=jnp.int32),
            spec_num_draft=0,
        )
        out = model.forward_window(params, b1, cache)
        cache = out.cache_state
        tok = int(sample_greedy(out.logits[0]))
        generated.append(tok)
        pos += 1
    return generated


def test_engine_continue_decode_matches_autoregressive_bitwise():
    model, params = TinyHybridModel.create_tiny_config_and_weights(seed=11, eos_token_ids=())
    prompt = [3, 7, 12, 5, 9, 14]
    max_new = 17  # crosses multiple K=8 continue_decode bursts!
    ref = _reference_autoregressive_greedy(model, params, prompt, max_new)

    cfg = EngineConfig(
        model_id="tiny-hybrid",
        max_model_len=64,
        max_num_seqs=4,
        page_size=4,
        continue_decode_steps=8,
        eos_check_every=8,
        token_buckets=(1, 4, 8, 16, 32),
        batch_buckets=(1, 2, 4),
        spec=SpecDecodeConfig(method="none"),
    )
    engine = TrillEngine(cfg, model, params, num_kv_pages=32, cache_dtype=jnp.float32, donate_buffers=False)
    warmup_ms = engine.warmup_buckets(token_buckets=(1, 8), batch_buckets=(1,), include_continue_decode=True)
    assert warmup_ms >= 0.0

    out = engine.generate(prompt, SamplingParams(temperature=0.0, max_tokens=max_new), allow_continue_decode=True)
    assert out.output_token_ids == ref
    assert out.finish_reason == "length"

    # Second identical prompt on hybrid recurrent model resets SSM state cleanly (no leakage!)
    out2 = engine.generate(prompt, SamplingParams(temperature=0.0, max_tokens=max_new), allow_continue_decode=True)
    assert out2.output_token_ids == ref

    # Pure-attention model hits APC v1 prefix cache AND matches bitwise identically!
    attn_model, attn_params = TinyHybridModel.create_tiny_config_and_weights(
        seed=17, uses_recurrent=False, eos_token_ids=()
    )
    attn_ref = _reference_autoregressive_greedy(attn_model, attn_params, prompt, 8)
    attn_engine = TrillEngine(cfg, attn_model, attn_params, num_kv_pages=32, cache_dtype=jnp.float32, donate_buffers=False)
    a1 = attn_engine.generate(prompt, SamplingParams(temperature=0.0, max_tokens=8), allow_continue_decode=True)
    assert a1.output_token_ids == attn_ref
    a2 = attn_engine.generate(prompt, SamplingParams(temperature=0.0, max_tokens=8), allow_continue_decode=True)
    assert a2.output_token_ids == attn_ref
    assert a2.prefix_hit_tokens >= 4


def test_engine_spec_decode_suffix_and_ssm_rollback_exact():
    model, params = TinyHybridModel.create_tiny_config_and_weights(seed=23, eos_token_ids=())
    # Repeating prompt triggers SuffixLookupDrafter on live steps -> verifies spec path + SSM rollback!
    prompt = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3]
    max_new = 10
    ref = _reference_autoregressive_greedy(model, params, prompt, max_new)

    cfg = EngineConfig(
        model_id="tiny-spec",
        max_model_len=64,
        max_num_seqs=4,
        page_size=4,
        continue_decode_steps=1,
        token_buckets=(1, 4, 8, 16, 32),
        batch_buckets=(1, 2, 4),
        spec=SpecDecodeConfig(method="suffix", max_draft_tokens=3, enable_adaptive_policy=False),
    )
    engine = TrillEngine(cfg, model, params, num_kv_pages=32, cache_dtype=jnp.float32, donate_buffers=False)
    out = engine.generate(prompt, SamplingParams(temperature=0.0, max_tokens=max_new), allow_continue_decode=False)
    assert out.output_token_ids == ref
    assert out.spec_drafted_tokens > 0


def test_engine_ple_expert_tier_concurrent_batch_and_controls():
    model, params = TinyHybridModel.create_tiny_config_and_weights(
        seed=5,
        uses_ple=True,
        ple_embed_dim=8,
        uses_tiered_experts=True,
        num_experts=4,
        eos_token_ids=(31,),
    )
    ple_calls = 0

    class FakePLE:
        def gather_step_embeddings(self, token_ids, prev_token_ids):
            nonlocal ple_calls
            ple_calls += 1
            return np.zeros((len(token_ids), 8), dtype=np.float32) + 0.1

        def stats(self):
            return {"hit_rate": 0.99, "calls": ple_calls}

    mgr = TieredExpertManager(
        n_layers=1,
        n_experts=4,
        hot_slots_per_layer=2,
        expert_shape=(4, 4),
        expert_dtype=np.float32,
    )
    mgr.warmup_fill()

    cfg = EngineConfig(
        model_id="tiny-ple-moe",
        max_model_len=64,
        max_num_seqs=4,
        page_size=4,
        continue_decode_steps=4,
        token_buckets=(1, 4, 8, 16),
        batch_buckets=(1, 2, 4),
        spec=SpecDecodeConfig(method="none"),
    )
    engine = TrillEngine(
        cfg,
        model,
        params,
        ple_table=FakePLE(),
        expert_manager=mgr,
        num_kv_pages=32,
        cache_dtype=jnp.float32,
        donate_buffers=False,
    )

    # Concurrent multi-request continuous batching via threads.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(engine.generate, [1, 2, 3, 4], SamplingParams(temperature=0.0, max_tokens=5, ignore_eos=True))
        f2 = ex.submit(engine.generate, [5, 6, 7], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))
        o1, o2 = f1.result(), f2.result()

    assert len(o1.output_token_ids) == 5
    assert len(o2.output_token_ids) == 4
    assert ple_calls > 0
    metrics = engine.get_metrics()
    assert metrics["expert_tier"]["hits"] + metrics["expert_tier"]["misses"] > 0
    assert metrics["ple_cache"]["calls"] == ple_calls

    # Async streaming API.
    async def _collect():
        toks = []
        async for chunk in engine.generate_stream([2, 4, 6], SamplingParams(temperature=0.0, max_tokens=3, ignore_eos=True)):
            toks.extend(chunk.token_ids)
        return toks

    streamed = asyncio.run(_collect())
    assert len(streamed) == 3

    # Pause / wake / clear_prefix_cache controls.
    assert engine.pause(unload=False)["paused"] is True
    with pytest.raises(RuntimeError, match="paused"):
        engine.generate([1, 2], SamplingParams(max_tokens=2))
    assert engine.wake()["paused"] is False
    assert engine.clear_prefix_cache() >= 0
