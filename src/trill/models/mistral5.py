"""Mistral 5 Nano (NemoChonk-95B-A7B): 3-stream WideRes, 32 GDP H=3, 8 DSA MQA, 28 Latent MoE, 4 Dense, MTP-3.

Exact mathematical parity with ``docs/research/configs/_src/m5_*.py`` and
``docs/research/configs/mistralai__NemoChonk-Nano-95B-A7B-Preview/params.json``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Tuple

import jax
import jax.numpy as jnp

from trill.kernels import gdn as gdn_kernels
from trill.kernels import moe as moe_kernels
from trill.kernels import paged_attention as pa_kernels
from trill.kernels import sparse_indexer as si_kernels
from trill.models.base import (
    ForwardOutput,
    HybridCacheState,
    ModelSpec,
    TieredExpertSlots,
    TrillModel,
    WindowBatch,
    causal_depthwise_conv1d_window,
    clamped_relu2,
    embed_lookup,
    get_1d_positions,
    l2_norm,
    layer_norm,
    linear,
    linear_fp32,
    resolve_kernel_mode,
    rms_norm,
    rms_norm_gated,
    write_kv_to_pages,
)

DEFAULT_MISTRAL5_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def parse_hybrid_layer_pattern(pattern: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Exact port of ``m5_common_layer_pattern.parse_hybrid_layer_pattern``.

    Each mixer (``M`` GDP, ``*`` DSA MQA) starts a block; an immediately following
    FFN (``-`` dense, ``E`` MoE) attaches to that block.
    """
    mixers: list[str] = []
    ffns: list[str] = []
    for i, sym in enumerate(pattern):
        if sym == "M":
            mixers.append("linear_attention")
            ffns.append("none")
        elif sym == "*":
            mixers.append("full_attention")
            ffns.append("none")
        elif sym == "-" and ffns and ffns[-1] == "none":
            ffns[-1] = "dense"
        elif sym == "E" and ffns and ffns[-1] == "none":
            ffns[-1] = "moe"
        else:
            raise ValueError(f"Unexpected {sym!r} at pos {i} in hybrid_layer_pattern {pattern!r}")
    return tuple(mixers), tuple(ffns)


@dataclass(frozen=True)
class Mistral5Config:
    """Exact default config for ``mistralai/NemoChonk-Nano-95B-A7B-Preview``."""

    hybrid_layer_pattern: str = DEFAULT_MISTRAL5_PATTERN
    hidden_size: int = 3072
    intermediate_size: int = 12288       # dense FFN
    vocab_size: int = 262144
    max_position_embeddings: int = 1_048_576
    rms_norm_eps: float = 1e-5
    indexer_norm_eps: float = 1e-6
    activation_tanh_clamp_scale: float = 16.0
    unemb_logits_in_fp32: bool = True
    # Wide residual (3 streams, learnable retention)
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    # GDP (32 layers, H=3 Householder updates per token)
    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 64
    linear_num_householder: int = 3
    linear_conv_kernel_dim: int = 4
    # DSA Sparse MQA (8 layers, NoPE)
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    index_topk: int = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    # Shortcut Latent MoE (28 layers, 512E top-10 + 1 shared)
    num_experts: int = 512
    num_experts_per_tok: int = 10
    num_shared_experts: int = 1
    moe_latent_size: int = 768
    moe_intermediate_size: int = 4096
    routed_scale: float = 3.16
    router_bias_space: str = "score"
    use_load_balancing_bias: bool = True
    # MTP (1 layer, depth=3, Megatron norm strategy)
    mtp_num_hidden_layers: int = 1
    mtp_depth: int = 3
    mtp_norm_strategy: str = "megatron"
    mtp_is_moe: bool = True
    mtp_shortcut_moe: bool = True
    bos_token_id: int = 1
    eos_token_ids: Tuple[int, ...] = (2,)
    pad_token_id: int = 0
    layer_types: Tuple[str, ...] = field(default=())
    ffn_layer_types: Tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.layer_types or not self.ffn_layer_types:
            mixers, ffns = parse_hybrid_layer_pattern(self.hybrid_layer_pattern)
            object.__setattr__(self, "layer_types", mixers)
            object.__setattr__(self, "ffn_layer_types", ffns)

    @property
    def num_blocks(self) -> int:
        return len(self.layer_types)

    @property
    def num_linear_layers(self) -> int:
        return sum(1 for lt in self.layer_types if lt == "linear_attention")

    @property
    def num_attn_layers(self) -> int:
        return sum(1 for lt in self.layer_types if lt == "full_attention")

    @property
    def num_moe_layers(self) -> int:
        return sum(1 for ft in self.ffn_layer_types if ft == "moe")

    @property
    def gdp_q_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdp_k_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_num_householder * self.linear_key_head_dim

    @property
    def gdp_v_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_num_householder * self.linear_value_head_dim

    @property
    def gdp_conv_dim(self) -> int:
        return self.gdp_q_dim + self.gdp_k_dim + self.gdp_v_dim


# ---------------------------------------------------------------------------
# Wide Residual Streams (m5_nvidia_wide_residual.py)
# ---------------------------------------------------------------------------

def _wide_read_normed(
    streams: jax.Array,
    read_logit: jax.Array,
    norm_weight: jax.Array,
    num_streams: int,
    eps: float,
) -> jax.Array:
    """``WideResidualReadout.read_normed``."""
    t_pad = streams.shape[0]
    res = streams.reshape(t_pad, num_streams, -1)
    factors = jax.nn.sigmoid(read_logit.astype(jnp.float32))
    mixed = jnp.einsum("s,tsd->td", factors, res.astype(jnp.float32)).astype(norm_weight.dtype)
    return rms_norm(mixed, norm_weight, eps=eps)


def _wide_write(
    streams: jax.Array,
    update: jax.Array,
    write_logit: jax.Array,
    retention_logit: jax.Array,
    num_streams: int,
    max_forget: float,
) -> jax.Array:
    """``WideResidualConnection.write``."""
    t_pad = streams.shape[0]
    res = streams.reshape(t_pad, num_streams, -1).astype(jnp.float32)
    write = 2.0 * jax.nn.sigmoid(write_logit.astype(jnp.float32))
    retention = 1.0 - max_forget * jax.nn.sigmoid(-retention_logit.astype(jnp.float32))
    out = res * retention[None, :, None] + update.astype(jnp.float32)[:, None, :] * write[None, :, None]
    return out.reshape(t_pad, -1).astype(streams.dtype)


# ---------------------------------------------------------------------------
# Gated DeltaProduct (m5_nvidia_gdp.py, H=3 Householder updates per token)
# ---------------------------------------------------------------------------

def _gdp_layer(
    x: jax.Array,
    lw: dict[str, Any],
    ssm_state: jax.Array,
    conv_state: jax.Array,
    batch: WindowBatch,
    cfg: Mistral5Config,
    *,
    mode: Literal["pallas", "jax"] = "jax",
) -> Tuple[jax.Array, jax.Array, jax.Array, Optional[jax.Array]]:
    """Exact ``MistralGDPAttention`` with ``_expand_householder_updates``."""
    t_pad = x.shape[0]
    n_k = cfg.linear_num_key_heads
    n_v = cfg.linear_num_value_heads
    d_k = cfg.linear_key_head_dim
    d_v = cfg.linear_value_head_dim
    h_cnt = cfg.linear_num_householder
    q_dim, k_dim, v_dim = cfg.gdp_q_dim, cfg.gdp_k_dim, cfg.gdp_v_dim
    b_max = ssm_state.shape[0]

    valid = (batch.seq_ids >= 0)[:, None]
    x_m = jnp.where(valid, x, 0.0)

    q_raw = linear(x_m, lw["wq"], mode=mode)
    k_raw = linear(x_m, lw["wk"], mode=mode)
    v_raw = linear(x_m, lw["wv"], mode=mode)
    gate = linear(x_m, lw["wo_gate"], mode=mode)  # [T, n_v * d_v]
    decay_logits = linear(x_m, lw["w_decay"], mode=mode)  # [T, n_v]
    beta_logits = linear(x_m, lw["w_beta"], mode=mode)    # [T, n_v * H]

    mixed_qkv = jnp.concatenate([q_raw, k_raw, v_raw], axis=-1)
    conv_w = jnp.concatenate([lw["q_conv1d"], lw["k_conv1d"], lw["v_conv1d"]], axis=0)
    mixed_qkv, new_conv_state = causal_depthwise_conv1d_window(
        mixed_qkv,
        conv_w,
        conv_state,
        batch.seq_ids,
        batch.cu_q_lens,
        dilation=1,
        activation="silu",
    )

    q = mixed_qkv[:, :q_dim].reshape(t_pad, n_k, d_k)
    k = mixed_qkv[:, q_dim : q_dim + k_dim].reshape(t_pad, n_k, h_cnt, d_k)
    v = mixed_qkv[:, q_dim + k_dim :].reshape(t_pad, n_v, h_cnt, d_v)

    g = gdn_kernels.compute_gdn_log_decay(decay_logits, lw["A_log"], lw["dt_bias"])
    beta = jax.nn.sigmoid(beta_logits.astype(jnp.float32)).reshape(t_pad, n_v, h_cnt)

    if mode == "pallas" and b_max == 1:
        val_1d = batch.seq_ids >= 0
        g_m = jnp.where(val_1d[:, None], g, jnp.float32(0.0))
        b_m = jnp.where(val_1d[:, None, None], beta, jnp.float32(0.0))
        if t_pad <= 16 or batch.spec_num_draft > 0:
            core_b, st_b, cand_b = gdn_kernels.gdp_decode_mtp_verify(
                q[None], k[None], v[None], g_m[None], b_m[None], ssm_state, use_qk_l2norm=True, mode="auto"
            )
            cand_out = cand_b[: batch.spec_num_draft + 1] if batch.spec_num_draft > 0 else None
        else:
            core_b, st_b = gdn_kernels.gdp_prefill(
                q[None], k[None], v[None], g_m[None], b_m[None], ssm_state, use_qk_l2norm=True, mode="auto"
            )
            cand_out = None
        core_out = jnp.where(val_1d[:, None, None], core_b[0], 0.0)
        new_ssm_state = st_b
    else:
        # Exact Householder expansion:
        # - decay g applied ONLY on step j=0 (steps j=1..H-1 have g=0)
        # - query readout q applied ONLY on step j=H-1
        n_rep = n_v // n_k
        q_f = jnp.repeat(q.astype(jnp.float32), n_rep, axis=1)
        q_f = gdn_kernels.l2norm(q_f, eps=1e-6) * (d_k ** -0.5)
        k_f = jnp.repeat(k.astype(jnp.float32), n_rep, axis=1)
        k_f = gdn_kernels.l2norm(k_f, eps=1e-6)
        v_f = v.astype(jnp.float32)

        def _scan_token(carry, inputs):
            states, cand_buf, local_cnt = carry
            q_t, k_t, v_t, g_t, b_t, seq_t = inputs
            is_valid = seq_t >= 0
            safe_s = jnp.clip(seq_t, 0, b_max - 1)
            st = states[safe_s]  # [n_v, d_k, d_v]

            st_cur = st
            for j in range(h_cnt):
                if j == 0:
                    st_cur = st_cur * jnp.exp(g_t)[:, None, None]
                kj = k_t[:, j, :]  # [n_v, d_k]
                vj = v_t[:, j, :]  # [n_v, d_v]
                bj = b_t[:, j]     # [n_v]
                kv_mem = jnp.sum(st_cur * kj[:, :, None], axis=-2)
                delta = (vj - kv_mem) * bj[:, None]
                st_cur = st_cur + kj[:, :, None] * delta[:, None, :]

            o_t = jnp.sum(st_cur * q_t[:, :, None], axis=-2)
            o_t = jnp.where(is_valid, o_t, 0.0)
            states = states.at[safe_s].set(jnp.where(is_valid, st_cur, st))

            if cand_buf is not None:
                pos_seg = local_cnt[safe_s]
                cap = cand_buf.shape[0]
                slot = jnp.clip(pos_seg, 0, cap - 1)
                write_c = is_valid & (pos_seg < cap)
                cand_buf = cand_buf.at[slot, safe_s].set(
                    jnp.where(write_c, st_cur, cand_buf[slot, safe_s])
                )
                local_cnt = local_cnt.at[safe_s].set(
                    jnp.where(is_valid, pos_seg + 1, local_cnt[safe_s])
                )

            return (states, cand_buf, local_cnt), o_t

        cand_init = (
            jnp.zeros((batch.spec_num_draft + 1, b_max, n_v, d_k, d_v), dtype=jnp.float32)
            if batch.spec_num_draft > 0
            else None
        )
        (new_ssm_state, cand_out, _), core_out = jax.lax.scan(
            _scan_token,
            (ssm_state.astype(jnp.float32), cand_init, jnp.zeros((b_max,), dtype=jnp.int32)),
            (q_f, k_f, v_f, g, beta, batch.seq_ids),
        )

    core_flat = core_out.astype(x.dtype).reshape(t_pad, n_v * d_v)
    normed = rms_norm_gated(
        core_flat,
        gate,
        lw["o_norm"],
        eps=cfg.rms_norm_eps,
        activation="silu",
        norm_before_gate=False,
        group_size=d_v,
    )
    out = linear(normed, lw["wo"], mode=mode)
    return out, new_ssm_state.astype(ssm_state.dtype), new_conv_state, cand_out


# ---------------------------------------------------------------------------
# DSA Sparse MQA (NoPE, m5l5_indexer.py + m5_nvidia_sparse_mqa.py)
# ---------------------------------------------------------------------------

def _dsa_sparse_mqa_layer(
    x: jax.Array,
    lw: dict[str, Any],
    kv_pages_layer: jax.Array,
    idx_k_pages_layer: jax.Array,
    batch: WindowBatch,
    cfg: Mistral5Config,
    *,
    cached_indices_layer: Optional[jax.Array] = None,
    mode: Literal["pallas", "jax"] = "jax",
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact NoPE Sparse MQA with token-level DSA lightning indexer."""
    t_pad = x.shape[0]
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads  # 1 (MQA)
    hd = cfg.head_dim
    d_idx = cfg.index_head_dim
    n_idx_h = cfg.index_n_heads
    n_rep = n_heads // n_kv
    scaling = hd ** -0.5

    q = linear(x, lw["wq"], mode=mode).reshape(t_pad, n_heads, hd)
    k = linear(x, lw["wk"], mode=mode).reshape(t_pad, n_kv, hd)
    v = linear(x, lw["wv"], mode=mode).reshape(t_pad, n_kv, hd)

    # Indexer projections (NoPE, LayerNorm with weight + bias!)
    q_idx_in = layer_norm(x, lw["idx_q_input_norm_w"], lw["idx_q_input_norm_b"], eps=cfg.indexer_norm_eps)
    q_idx = linear(q_idx_in, lw["idx_wq_b"], mode=mode).reshape(t_pad, n_idx_h, d_idx)
    k_idx = layer_norm(
        linear(x, lw["idx_wk"], mode=mode),
        lw["idx_k_norm_w"],
        lw["idx_k_norm_b"],
        eps=cfg.indexer_norm_eps,
    )  # [T, d_idx]
    weights_scale = (d_idx ** -0.5) * (n_idx_h ** -0.5)
    idx_weights = linear(x, lw["idx_weights_proj"], mode=mode).astype(jnp.float32) * weights_scale  # [T, n_idx_h]

    num_pages, page_size = kv_pages_layer.shape[0], kv_pages_layer.shape[1]
    b_max, max_pages = batch.block_tables.shape
    max_kv_span = max_pages * page_size
    total_slots = num_pages * page_size
    pos_1d = get_1d_positions(batch.positions)
    use_rpa_v3 = kv_pages_layer.ndim == 5
    flat_kv = None if use_rpa_v3 else kv_pages_layer.reshape(total_slots, n_kv, 2 * hd)
    flat_idx_k = idx_k_pages_layer.reshape(idx_k_pages_layer.shape[0] * idx_k_pages_layer.shape[1], d_idx)
    top_k = min(cfg.index_topk, max_kv_span)

    def _select_indices_only(r: jax.Array) -> jax.Array:
        seq = batch.seq_ids[r]
        is_valid_q = seq >= 0
        safe_seq = jnp.clip(seq, 0, b_max - 1)
        q_pos = pos_1d[r]
        seg_start = batch.cu_q_lens[safe_seq]
        seg_end = batch.cu_q_lens[safe_seq + 1]
        seg_first_pos = batch.kv_lens[safe_seq] - (seg_end - seg_start)
        if cached_indices_layer is not None:
            return cached_indices_layer[r]
        p_ar = jnp.arange(max_kv_span, dtype=jnp.int32)
        lp = jnp.clip(p_ar // page_size, 0, max_pages - 1)
        po = p_ar % page_size
        pp = jnp.clip(batch.block_tables[safe_seq, lp], 0, num_pages - 1)
        slots = pp * page_size + po
        win_r = jnp.clip(seg_start + (p_ar - seg_first_pos), 0, t_pad - 1)
        is_past = p_ar < seg_first_pos
        valid_p = (p_ar <= q_pos) & is_valid_q
        k_idx_past = flat_idx_k[slots].astype(jnp.float32)
        k_idx_win = k_idx[win_r].astype(jnp.float32)
        k_idx_seq = jnp.where(is_past[:, None], k_idx_past, k_idx_win)
        dots = jnp.einsum("hd,sd->hs", q_idx[r].astype(jnp.float32), k_idx_seq)
        scores_tok = jnp.sum(jax.nn.relu(dots) * idx_weights[r][:, None], axis=0)
        scores_tok = jnp.where(valid_p, scores_tok, -jnp.inf)
        top_s, top_p = jax.lax.top_k(scores_tok, top_k)
        return jnp.where(jnp.isfinite(top_s), top_p, -1)

    if use_rpa_v3:
        if mode == "pallas" and b_max == 1 and cached_indices_layer is None:
            past_len_0 = batch.kv_lens[0] - (batch.cu_q_lens[1] - batch.cu_q_lens[0])
            p_ar0 = jnp.arange(max_kv_span, dtype=jnp.int32)
            slots0 = (
                jnp.clip(batch.block_tables[0, jnp.clip(p_ar0 // page_size, 0, max_pages - 1)], 0, num_pages - 1)
                * page_size
                + (p_ar0 % page_size)
            )
            sp_b, _ = si_kernels.mistral5_dsa_indexer(
                q_idx[None],
                k_idx[None],
                idx_weights[None] / jnp.float32(weights_scale),
                k_cache=flat_idx_k[slots0][None],
                past_len=past_len_0[None],
                topk=top_k,
                norm_eps=cfg.indexer_norm_eps,
                apply_k_norm=False,
                mode="auto",
            )
            sparse_idx_out = sp_b[0]
        else:
            sparse_idx_out = jax.vmap(_select_indices_only)(jnp.arange(t_pad, dtype=jnp.int32))
        attn_out, new_kv_pages, _ = pa_kernels.ragged_paged_attention(
            q,
            kv_pages_layer,
            batch.kv_lens,
            batch.block_tables,
            batch.cu_q_lens,
            batch.distribution,
            k=k,
            v=v,
            scale=scaling,
            selected_token_indices=sparse_idx_out,
            mode=mode,
        )
        out = linear(attn_out.reshape(t_pad, n_heads * hd), lw["wo"], mode=mode)
    else:
        def _select_and_attend(r: jax.Array) -> Tuple[jax.Array, jax.Array]:
            seq = batch.seq_ids[r]
            is_valid_q = seq >= 0
            safe_seq = jnp.clip(seq, 0, b_max - 1)
            q_pos = pos_1d[r]
            seg_start = batch.cu_q_lens[safe_seq]
            seg_end = batch.cu_q_lens[safe_seq + 1]
            seg_first_pos = batch.kv_lens[safe_seq] - (seg_end - seg_start)
            sel_idx = _select_indices_only(r)

            valid_sel = (sel_idx >= 0) & (sel_idx <= q_pos) & is_valid_q
            safe_pos = jnp.clip(sel_idx, 0, max_kv_span - 1)
            lp_s = jnp.clip(safe_pos // page_size, 0, max_pages - 1)
            po_s = safe_pos % page_size
            pp_s = jnp.clip(batch.block_tables[safe_seq, lp_s], 0, num_pages - 1)
            kv_past_s = flat_kv[pp_s * page_size + po_s].astype(jnp.float32)
            win_s = jnp.clip(seg_start + (safe_pos - seg_first_pos), 0, t_pad - 1)
            is_past_s = (sel_idx < seg_first_pos)[:, None, None]
            k_s = jnp.where(is_past_s, kv_past_s[:, :, :hd], k[win_s].astype(jnp.float32))
            v_s = jnp.where(is_past_s, kv_past_s[:, :, hd:], v[win_s].astype(jnp.float32))

            k_rep = jnp.repeat(k_s, n_rep, axis=1)
            v_rep = jnp.repeat(v_s, n_rep, axis=1)
            logits = jnp.einsum("hd,shd->hs", q[r].astype(jnp.float32), k_rep) * scaling
            logits = jnp.where(valid_sel[None, :], logits, -1e30)
            weights = jax.nn.softmax(logits, axis=-1)
            weights = jnp.where(is_valid_q, weights, 0.0)
            out_r = jnp.einsum("hs,shd->hd", weights, v_rep).astype(q.dtype)
            return out_r, sel_idx

        attn_out, sparse_idx_out = jax.vmap(_select_and_attend)(jnp.arange(t_pad, dtype=jnp.int32))
        out = linear(attn_out.reshape(t_pad, n_heads * hd), lw["wo"], mode=mode)
        new_kv_pages = write_kv_to_pages(
            kv_pages_layer, k, v, batch.seq_ids, batch.positions, batch.block_tables, sliding_window=None
        )
    # Write indexer K into idx_k_pages_layer
    valid = batch.seq_ids >= 0
    safe_seq = jnp.clip(batch.seq_ids, 0, b_max - 1)
    safe_pos = jnp.maximum(pos_1d, 0)
    lp_w = jnp.clip(safe_pos // page_size, 0, max_pages - 1)
    po_w = safe_pos % page_size
    pp_w = jnp.clip(batch.block_tables[safe_seq, lp_w], 0, num_pages - 1)
    flat_dst = jnp.where(valid, pp_w * page_size + po_w, total_slots)
    new_idx_k_pages = (
        flat_idx_k.at[flat_dst].set(k_idx.astype(idx_k_pages_layer.dtype), mode="drop")
        .reshape(idx_k_pages_layer.shape)
    )
    return out, new_kv_pages, new_idx_k_pages, sparse_idx_out


# ---------------------------------------------------------------------------
# ClampedReLU2 Dense FFN & Shortcut Latent MoE (m5l5_mlp.py, m5l5_moe.py)
# ---------------------------------------------------------------------------

def _clamped_relu2_ffn(
    x: jax.Array,
    w1: Any,
    w2: Any,
    clamp_scale: float,
) -> jax.Array:
    h = clamped_relu2(linear(x, w1), clamp_scale=clamp_scale)
    return linear(h, w2)


def _latent_moe_block(
    ffn_in: jax.Array,
    shortcut_in: jax.Array,
    mw: dict[str, Any],
    cfg: Mistral5Config,
    *,
    moe_layer_idx: int,
    tiered_slots: Optional[TieredExpertSlots] = None,
    mode: Literal["pallas", "jax"] = "jax",
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """``MistralLatentMoE`` with sigmoid + score-space bias routing and optional ``TieredExpertSlots``."""
    router_logits = linear_fp32(shortcut_in, mw["gate"], mode=mode)  # [T, E]
    bias = mw.get("router_biases") if cfg.use_load_balancing_bias else None
    topk_w, topk_ids = moe_kernels.topk_sigmoid_bias_router(
        router_logits,
        bias,
        cfg.num_experts_per_tok,
        routed_scale=cfg.routed_scale,
        bias_space=cfg.router_bias_space,
    )

    latent_in = linear(shortcut_in, mw["routed_expert_down_proj"], mode=mode)  # [T, latent]

    if tiered_slots is not None and tiered_slots.slot_map is not None:
        layer_slot_map = tiered_slots.slot_map[moe_layer_idx]  # [E_total]
        sw = tiered_slots.slot_weights
        if isinstance(sw, (tuple, list)):
            w1_pool, w2_pool = sw[0][moe_layer_idx], sw[1][moe_layer_idx]
        else:
            w1_pool, w2_pool = sw[moe_layer_idx]["w1"], sw[moe_layer_idx]["w2"]
        sc = tiered_slots.slot_scales
        s1_pool, s2_pool = (None, None)
        if isinstance(sc, (tuple, list)) and len(sc) == 2:
            s1_pool = sc[0][moe_layer_idx] if sc[0] is not None else None
            s2_pool = sc[1][moe_layer_idx] if sc[1] is not None else None
        is_mxfp4 = (
            w1_pool.dtype == jnp.uint8
            and s1_pool is not None
            and s1_pool.dtype == jnp.uint8
            and w1_pool.shape[-1] * 2 == latent_in.shape[-1]
        )
        if is_mxfp4:
            # Keep packed [S_hot, out, in//2] layout intact for MXFP4 E8M0 dequantization!
            tiered_out = moe_kernels.tiered_moe_indirect(
                latent_in,
                topk_ids,
                topk_w,
                w1_pool,
                w2_pool,
                layer_slot_map,
                slot_w1_scale=s1_pool,
                slot_w2_scale=s2_pool,
                slot_scheme="mxfp4_g32",
                activation="clamped_relu2",
                clamp_scale=cfg.activation_tanh_clamp_scale,
                mode=mode,
            )
        else:
            # Plain checkpoints store [E, out, in]; tiered_moe_indirect expects [S_hot, in, out].
            tiered_out = moe_kernels.tiered_moe_indirect(
                latent_in,
                topk_ids,
                topk_w,
                jnp.swapaxes(w1_pool, -1, -2),
                jnp.swapaxes(w2_pool, -1, -2),
                layer_slot_map,
                slot_w1_scale=jnp.swapaxes(s1_pool, -1, -2) if s1_pool is not None else None,
                slot_w2_scale=jnp.swapaxes(s2_pool, -1, -2) if s2_pool is not None else None,
                activation="clamped_relu2",
                clamp_scale=cfg.activation_tanh_clamp_scale,
                mode=mode,
            )
        routed_latent = tiered_out.output
    else:
        w1_all = mw["w1"]  # [E, hidden, latent] or packed MXFP4 uint8 [E, hidden, latent//2]
        w2_all = mw["w2"]  # [E, latent, hidden] or packed MXFP4 uint8 [E, latent, hidden//2]
        s1_all = mw.get("w1_scale")
        s2_all = mw.get("w2_scale")
        is_packed_mxfp4 = (
            w1_all.dtype == jnp.uint8
            and s1_all is not None
            and s2_all is not None
            and w1_all.shape[-1] * 2 == latent_in.shape[-1]
        )

        if is_packed_mxfp4:
            def _run_token(tok_x: jax.Array, idx_k: jax.Array, w_k: jax.Array) -> jax.Array:
                w1_k = moe_kernels._dequant_mxfp4_nk_to_kn(w1_all[idx_k], s1_all[idx_k])  # [k, latent, hidden]
                w2_k = moe_kernels._dequant_mxfp4_nk_to_kn(w2_all[idx_k], s2_all[idx_k])  # [k, hidden, latent]
                h = jnp.einsum("klh,l->kh", w1_k, tok_x.astype(jnp.float32))
                act = clamped_relu2(h, clamp_scale=cfg.activation_tanh_clamp_scale)
                out_k = jnp.einsum("khl,kh->kl", w2_k, act)
                return jnp.sum(out_k * w_k[:, None], axis=0).astype(latent_in.dtype)
        else:
            def _run_token(tok_x: jax.Array, idx_k: jax.Array, w_k: jax.Array) -> jax.Array:
                w1_k = w1_all[idx_k].astype(jnp.float32)
                w2_k = w2_all[idx_k].astype(jnp.float32)
                h = jnp.einsum("khl,l->kh", w1_k, tok_x.astype(jnp.float32))
                act = clamped_relu2(h, clamp_scale=cfg.activation_tanh_clamp_scale)
                out_k = jnp.einsum("klh,kh->kl", w2_k, act)
                return jnp.sum(out_k * w_k[:, None], axis=0).astype(latent_in.dtype)

        routed_latent = jax.vmap(_run_token)(latent_in, topk_ids, topk_w)

    routed_normed = rms_norm(routed_latent, mw["routed_expert_norm"], eps=cfg.rms_norm_eps)
    routed_out = linear(routed_normed, mw["routed_expert_up_proj"], mode=mode)
    shared_out = _clamped_relu2_ffn(
        ffn_in, mw["shared_w1"], mw["shared_w2"], cfg.activation_tanh_clamp_scale
    )
    return routed_out, shared_out, topk_ids.astype(jnp.int32)


# ---------------------------------------------------------------------------
# 1-Layer MTP (depth=3, Megatron norm strategy, m5_nvidia_mtp.py)
# ---------------------------------------------------------------------------

def _mistral5_mtp_single_step(
    mtp_params: dict[str, Any],
    embed_tokens: jax.Array,
    lm_head: Any,
    prev_hidden: jax.Array,
    next_token_ids: jax.Array,
    cfg: Mistral5Config,
) -> Tuple[jax.Array, jax.Array]:
    """Run one pass through the 1-layer Mistral 5 MTP block (DSA NoPE + Shortcut Latent MoE).

    Returns ``(logits_fp32 [T, V], hidden_out [T, D])`` so callers can chain up to ``depth=3`` steps.
    """
    t = next_token_ids.shape[0]
    inputs_embeds = embed_tokens[next_token_ids]
    if cfg.mtp_norm_strategy == "megatron":
        inputs_embeds = rms_norm(inputs_embeds, mtp_params["norm_e"], eps=cfg.rms_norm_eps)
        prev_hidden = rms_norm(prev_hidden, mtp_params["norm_h"], eps=cfg.rms_norm_eps)

    x = linear(jnp.concatenate([inputs_embeds, prev_hidden], axis=-1), mtp_params["eagle_linear"])
    lw = mtp_params["layer"]

    # Single-residual-stream decoder layer matching MistralLarge5MTPDecoderLayer.forward
    residual = x
    normed_attn = rms_norm(x, lw["input_layernorm"], eps=cfg.rms_norm_eps)
    shortcut_in = residual if cfg.mtp_shortcut_moe else None

    # DSA Sparse MQA (NoPE, causal over [0..t-1])
    attn_w = lw["self_attn"]
    n_h, n_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    d_idx, n_idx_h = cfg.index_head_dim, cfg.index_n_heads
    q = linear(normed_attn, attn_w["wq"]).reshape(t, n_h, hd)
    k = linear(normed_attn, attn_w["wk"]).reshape(t, n_kv, hd)
    v = linear(normed_attn, attn_w["wv"]).reshape(t, n_kv, hd)

    q_idx_in = layer_norm(
        normed_attn, attn_w["idx_q_input_norm_w"], attn_w["idx_q_input_norm_b"], eps=cfg.indexer_norm_eps
    )
    q_idx = linear(q_idx_in, attn_w["idx_wq_b"]).reshape(t, n_idx_h, d_idx)
    k_idx = layer_norm(
        linear(normed_attn, attn_w["idx_wk"]), attn_w["idx_k_norm_w"], attn_w["idx_k_norm_b"], eps=cfg.indexer_norm_eps
    )
    idx_w = linear(normed_attn, attn_w["idx_weights_proj"]).astype(jnp.float32) * (
        (d_idx ** -0.5) * (n_idx_h ** -0.5)
    )
    top_k = min(cfg.index_topk, t)
    idx_ar = jnp.arange(t)
    causal = idx_ar[None, :] <= idx_ar[:, None]  # [t_q, t_k]
    dots = jnp.einsum("qhd,kd->qhk", q_idx.astype(jnp.float32), k_idx.astype(jnp.float32))
    idx_scores = jnp.sum(jax.nn.relu(dots) * idx_w[:, :, None], axis=1)  # [t_q, t_k]
    idx_scores = jnp.where(causal, idx_scores, -jnp.inf)
    top_s, top_pos = jax.lax.top_k(idx_scores, top_k)

    k_rep = jnp.repeat(k.astype(jnp.float32), n_h // n_kv, axis=1)
    v_rep = jnp.repeat(v.astype(jnp.float32), n_h // n_kv, axis=1)
    q_f = q.astype(jnp.float32)

    def _attend_r(r: jax.Array) -> jax.Array:
        sel = top_pos[r]
        val = jnp.isfinite(top_s[r])
        scores_r = jnp.einsum("hd,shd->hs", q_f[r], k_rep[sel]) * (hd ** -0.5)
        scores_r = jnp.where(val[None, :], scores_r, -1e30)
        w = jax.nn.softmax(scores_r, axis=-1)
        return jnp.einsum("hs,shd->hd", w, v_rep[sel]).astype(x.dtype)

    attn_out = jax.vmap(_attend_r)(idx_ar).reshape(t, n_h * hd)
    attn_out = linear(attn_out, attn_w["wo"])

    residual = residual + attn_out
    normed_ffn = rms_norm(residual, lw["post_attention_layernorm"], eps=cfg.rms_norm_eps)

    if cfg.mtp_is_moe:
        routed_in = (
            rms_norm(shortcut_in, lw["mlp"]["shortcut_norm"], eps=cfg.rms_norm_eps)
            if (cfg.mtp_shortcut_moe and shortcut_in is not None)
            else normed_ffn
        )
        r_out, s_out, _ = _latent_moe_block(normed_ffn, routed_in, lw["mlp"], cfg, moe_layer_idx=0)
        ffn_out = r_out + s_out
    else:
        ffn_out = _clamped_relu2_ffn(
            normed_ffn, lw["mlp"]["w1"], lw["mlp"]["w2"], cfg.activation_tanh_clamp_scale
        )

    h_out = rms_norm(residual + ffn_out, mtp_params["norm"], eps=cfg.rms_norm_eps)
    logits = linear_fp32(h_out, lm_head) if cfg.unemb_logits_in_fp32 else linear(h_out, lm_head).astype(jnp.float32)
    return logits, h_out


# ---------------------------------------------------------------------------
# Mistral5Model
# ---------------------------------------------------------------------------

class Mistral5Model(TrillModel):
    """Mistral 5 Nano (NemoChonk-95B-A7B) with ``TieredExpertSlots`` and 1L MTP depth=3."""

    def __init__(
        self,
        config: Optional[Mistral5Config] = None,
        *,
        kernel_mode: Literal["auto", "pallas", "jax"] = "auto",
    ) -> None:
        self.config = config or Mistral5Config()
        self.kernel_mode = kernel_mode
        cfg = self.config
        self.spec = ModelSpec(
            arch="mistral5",
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_blocks,
            num_attn_layers=cfg.num_attn_layers,
            num_recurrent_layers=cfg.num_linear_layers,
            num_moe_layers=cfg.num_moe_layers,
            num_attention_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_model_len=cfg.max_position_embeddings,
            draft_method="mtp" if cfg.mtp_num_hidden_layers > 0 else "none",
            draft_block_size=cfg.mtp_depth,
            draft_depth=cfg.mtp_depth,
            uses_tiered_experts=True,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            eos_token_ids=cfg.eos_token_ids,
            bos_token_id=cfg.bos_token_id,
            pad_token_id=cfg.pad_token_id,
        )

    def init_cache(
        self,
        max_num_seqs: int,
        num_pages: int,
        page_size: int = 32,
        dtype: jnp.dtype = jnp.bfloat16,
        *,
        cache_layout: Literal["auto", "seq_on_lane", "flat"] = "auto",
    ) -> HybridCacheState:
        cfg = self.config
        n_attn = cfg.num_attn_layers
        n_rec = cfg.num_linear_layers
        use_rpa_layout = (
            cache_layout == "seq_on_lane"
            or (cache_layout == "auto" and resolve_kernel_mode(self.kernel_mode) == "pallas")
        )
        if use_rpa_layout:
            kv_shape = pa_kernels.kv_cache_shape(
                num_pages, page_size, cfg.num_key_value_heads, cfg.head_dim, dtype
            )
            kv_pages = jnp.zeros((n_attn, *kv_shape), dtype=dtype)
        else:
            flat_kv_dtype = jnp.bfloat16 if dtype in (jnp.int8, jnp.uint8) else dtype
            kv_pages = jnp.zeros(
                (n_attn, num_pages, page_size, cfg.num_key_value_heads, 2 * cfg.head_dim),
                dtype=flat_kv_dtype,
            )
        # Indexer K cache and GDP conv states are unscaled activations — ALWAYS float (BF16), never int8!
        state_dtype = jnp.bfloat16 if dtype in (jnp.int8, jnp.uint8, jnp.float8_e4m3fn) else dtype
        indexer_k_pages = jnp.zeros(
            (n_attn, num_pages, page_size, cfg.index_head_dim),
            dtype=state_dtype,
        )
        ssm_states = jnp.zeros(
            (n_rec, max_num_seqs, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            dtype=jnp.float32,
        )
        conv_states = jnp.zeros(
            (n_rec, max_num_seqs, cfg.gdp_conv_dim, cfg.linear_conv_kernel_dim - 1),
            dtype=state_dtype,
        )
        return HybridCacheState(
            kv_pages=kv_pages,
            indexer_k_pages=indexer_k_pages,
            ssm_states=ssm_states,
            conv_states=conv_states,
        )

    def forward_window(
        self,
        params: dict[str, Any],
        batch: WindowBatch,
        cache_state: HybridCacheState,
        *,
        tiered_slots: Optional[TieredExpertSlots] = None,
        return_all_logits: bool = True,
        capture_target_hidden: bool = False,
        kernel_mode: Optional[Literal["auto", "pallas", "jax"]] = None,
    ) -> ForwardOutput:
        del capture_target_hidden
        cfg = self.config
        mode = resolve_kernel_mode(self.kernel_mode if kernel_mode is None else kernel_mode)
        t_pad = batch.token_ids.shape[0]
        valid_ids = jnp.clip(batch.token_ids, 0, cfg.vocab_size - 1)
        embeds = embed_lookup(valid_ids, params["embed_tokens"])
        streams = jnp.tile(embeds, (1, cfg.num_residual_streams))

        new_kv_pages = []
        new_idx_k_pages = []
        new_ssm_states = []
        new_conv_states = []
        cand_ssm_all = []
        sparse_indices_all = []
        routed_experts_all = []

        attn_idx = 0
        rec_idx = 0
        moe_idx = 0

        for i, lw in enumerate(params["layers"]):
            ft = cfg.ffn_layer_types[i]
            # 1) Read mixer input (and shortcut MoE input BEFORE mixer write — shortcut_moe_pos1!)
            mixer_in = _wide_read_normed(
                streams,
                lw["attn_wr"]["read_logit"],
                lw["input_layernorm"],
                cfg.num_residual_streams,
                cfg.rms_norm_eps,
            )
            shortcut_in = None
            if ft == "moe":
                shortcut_in = _wide_read_normed(
                    streams,
                    lw["mlp"]["shortcut_wr"]["read_logit"],
                    lw["mlp"]["shortcut_norm"],
                    cfg.num_residual_streams,
                    cfg.rms_norm_eps,
                )

            # 2) Mixer (GDP H=3 or DSA Sparse MQA NoPE)
            if cfg.layer_types[i] == "linear_attention":
                mixer_out, st_new, cs_new, cand_st = _gdp_layer(
                    mixer_in,
                    lw["self_attn"],
                    cache_state.ssm_states[rec_idx],
                    cache_state.conv_states[rec_idx],
                    batch,
                    cfg,
                    mode=mode,
                )
                new_ssm_states.append(st_new)
                new_conv_states.append(cs_new)
                if cand_st is not None:
                    cand_ssm_all.append(cand_st)
                rec_idx += 1
            else:
                cached_idx_layer = (
                    batch.cached_sparse_indices[attn_idx]
                    if batch.cached_sparse_indices is not None
                    else None
                )
                mixer_out, kv_new, idx_k_new, sp_idx = _dsa_sparse_mqa_layer(
                    mixer_in,
                    lw["self_attn"],
                    cache_state.kv_pages[attn_idx],
                    cache_state.indexer_k_pages[attn_idx],
                    batch,
                    cfg,
                    cached_indices_layer=cached_idx_layer,
                    mode=mode,
                )
                new_kv_pages.append(kv_new)
                new_idx_k_pages.append(idx_k_new)
                sparse_indices_all.append(sp_idx)
                attn_idx += 1

            streams = _wide_write(
                streams,
                mixer_out,
                lw["attn_wr"]["write_logit"],
                lw["attn_wr"]["retention_logit"],
                cfg.num_residual_streams,
                cfg.wide_residual_max_forget,
            )

            # 3) Optional FFN (Dense ClampedReLU2 or Shortcut Latent MoE)
            if ft != "none":
                ffn_in = _wide_read_normed(
                    streams,
                    lw["ffn_wr"]["read_logit"],
                    lw["post_attention_layernorm"],
                    cfg.num_residual_streams,
                    cfg.rms_norm_eps,
                )
                if ft == "moe":
                    r_out, s_out, topk_ids = _latent_moe_block(
                        ffn_in,
                        shortcut_in,
                        lw["mlp"],
                        cfg,
                        moe_layer_idx=moe_idx,
                        tiered_slots=tiered_slots,
                        mode=mode,
                    )
                    ffn_out = r_out + s_out
                    routed_experts_all.append(topk_ids)
                    moe_idx += 1
                else:
                    ffn_out = _clamped_relu2_ffn(
                        ffn_in, lw["mlp"]["w1"], lw["mlp"]["w2"], cfg.activation_tanh_clamp_scale
                    )

                streams = _wide_write(
                    streams,
                    ffn_out,
                    lw["ffn_wr"]["write_logit"],
                    lw["ffn_wr"]["retention_logit"],
                    cfg.num_residual_streams,
                    cfg.wide_residual_max_forget,
                )

        h_final = _wide_read_normed(
            streams,
            params["wide_residual_readout"]["read_logit"],
            params["norm"],
            cfg.num_residual_streams,
            cfg.rms_norm_eps,
        )

        if return_all_logits:
            logits_in = h_final
        else:
            tail_idx = jnp.clip(batch.cu_q_lens[1:] - 1, 0, t_pad - 1)
            logits_in = h_final[tail_idx]

        logits = (
            linear_fp32(logits_in, params["lm_head"], mode=mode)
            if cfg.unemb_logits_in_fp32
            else linear(logits_in, params["lm_head"], mode=mode).astype(jnp.float32)
        )

        new_cache = HybridCacheState(
            kv_pages=jnp.stack(new_kv_pages, axis=0) if new_kv_pages else cache_state.kv_pages,
            kv_scales=cache_state.kv_scales,
            indexer_k_pages=jnp.stack(new_idx_k_pages, axis=0) if new_idx_k_pages else cache_state.indexer_k_pages,
            ssm_states=jnp.stack(new_ssm_states, axis=0) if new_ssm_states else cache_state.ssm_states,
            conv_states=jnp.stack(new_conv_states, axis=0) if new_conv_states else cache_state.conv_states,
            swa_pos=cache_state.swa_pos,
        )

        cand_out = jnp.stack(cand_ssm_all, axis=1) if cand_ssm_all else None
        sp_out = jnp.stack(sparse_indices_all, axis=0) if sparse_indices_all else None
        exp_out = jnp.stack(routed_experts_all, axis=0) if routed_experts_all else None

        return ForwardOutput(
            logits=logits,
            hidden_states=h_final,
            cache_state=new_cache,
            candidate_ssm_states=cand_out,
            sparse_indices=sp_out,
            routed_expert_ids=exp_out,
        )

    def draft_step(
        self,
        params: dict[str, Any],
        hidden_states: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
        cache_state: Optional[HybridCacheState] = None,
        *,
        depth: Optional[int] = None,
        **kwargs: Any,
    ) -> Tuple[jax.Array, Optional[HybridCacheState]]:
        """Run Mistral 5 1-layer MTP (supports ``depth=1..3`` sequential rollout).

        Returns ``(draft_logits [depth, T, V] if depth > 1 else [T, V], cache_state)``.
        """
        del positions
        if "mtp" not in params:
            raise ValueError("Mistral 5 MTP weights missing from params['mtp'].")
        n_steps = self.config.mtp_depth if depth is None else depth
        if n_steps == 1:
            logits, _ = _mistral5_mtp_single_step(
                params["mtp"], params["embed_tokens"], params["lm_head"], hidden_states, input_ids, self.config
            )
            return logits, cache_state

        cur_h = hidden_states
        cur_ids = input_ids
        all_logits = []
        for _ in range(n_steps):
            logits, cur_h = _mistral5_mtp_single_step(
                params["mtp"], params["embed_tokens"], params["lm_head"], cur_h, cur_ids, self.config
            )
            all_logits.append(logits)
            cur_ids = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        return jnp.stack(all_logits, axis=0), cache_state

    @classmethod
    def create_tiny_config_and_weights(
        cls,
        seed: int = 0,
        **overrides: Any,
    ) -> Tuple[Mistral5Config, dict[str, Any]]:
        """Build a tiny 3-block ``M-M-*E`` Mistral 5 Nano (GDP H=3, Dense, DSA MQA, Shortcut Latent MoE) + MTP-3."""
        key = jax.random.PRNGKey(seed)
        pattern = overrides.pop("hybrid_layer_pattern", "M-M*E")
        d = overrides.pop("hidden_size", 16)
        inter = overrides.pop("intermediate_size", 32)
        n_streams = overrides.pop("num_residual_streams", 3)
        n_k = overrides.pop("linear_num_key_heads", 2)
        n_v = overrides.pop("linear_num_value_heads", 2)
        d_k = overrides.pop("linear_key_head_dim", 8)
        d_v = overrides.pop("linear_value_head_dim", 4)
        h_cnt = overrides.pop("linear_num_householder", 3)
        n_heads = overrides.pop("num_attention_heads", 4)
        n_kv = overrides.pop("num_key_value_heads", 1)
        hd = overrides.pop("head_dim", 8)
        idx_h = overrides.pop("index_n_heads", 2)
        idx_d = overrides.pop("index_head_dim", 8)
        idx_topk = overrides.pop("index_topk", 8)
        n_exp = overrides.pop("num_experts", 4)
        top_k = overrides.pop("num_experts_per_tok", 2)
        latent_d = overrides.pop("moe_latent_size", 8)
        moe_inter = overrides.pop("moe_intermediate_size", 16)
        vocab = overrides.pop("vocab_size", 64)
        dtype = overrides.pop("dtype", jnp.float32)

        cfg = Mistral5Config(
            hybrid_layer_pattern=pattern,
            hidden_size=d,
            intermediate_size=inter,
            num_residual_streams=n_streams,
            linear_num_key_heads=n_k,
            linear_num_value_heads=n_v,
            linear_key_head_dim=d_k,
            linear_value_head_dim=d_v,
            linear_num_householder=h_cnt,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            index_n_heads=idx_h,
            index_head_dim=idx_d,
            index_topk=idx_topk,
            num_experts=n_exp,
            num_experts_per_tok=top_k,
            moe_latent_size=latent_d,
            moe_intermediate_size=moe_inter,
            vocab_size=vocab,
            **overrides,
        )

        def _rn(shape: Tuple[int, ...], scale: float = 0.08) -> jax.Array:
            nonlocal key
            key, sk = jax.random.split(key)
            return (jax.random.normal(sk, shape, dtype=jnp.float32) * scale).astype(dtype)

        def _make_wr() -> dict[str, jax.Array]:
            return {
                "read_logit": _rn((n_streams,), 0.2).astype(jnp.float32),
                "write_logit": _rn((n_streams,), 0.2).astype(jnp.float32),
                "retention_logit": jnp.full((n_streams,), 2.0, dtype=jnp.float32),
            }

        def _make_dsa() -> dict[str, jax.Array]:
            return {
                "wq": _rn((n_heads * hd, d)),
                "wk": _rn((n_kv * hd, d)),
                "wv": _rn((n_kv * hd, d)),
                "wo": _rn((d, n_heads * hd)),
                "idx_q_input_norm_w": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                "idx_q_input_norm_b": _rn((d,), 0.02),
                "idx_wq_b": _rn((idx_h * idx_d, d)),
                "idx_wk": _rn((idx_d, d)),
                "idx_k_norm_w": jnp.ones((idx_d,), dtype=dtype) + _rn((idx_d,), 0.05),
                "idx_k_norm_b": _rn((idx_d,), 0.02),
                "idx_weights_proj": _rn((idx_h, d)),
            }

        def _make_moe() -> dict[str, jax.Array]:
            return {
                "shortcut_wr": {"read_logit": _rn((n_streams,), 0.2).astype(jnp.float32)},
                "shortcut_norm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                "gate": _rn((n_exp, d)),
                "router_biases": _rn((n_exp,), 0.05).astype(jnp.float32),
                "routed_expert_down_proj": _rn((latent_d, d)),
                "routed_expert_norm": jnp.ones((latent_d,), dtype=dtype) + _rn((latent_d,), 0.05),
                "routed_expert_up_proj": _rn((d, latent_d)),
                "w1": _rn((n_exp, moe_inter, latent_d)),
                "w2": _rn((n_exp, latent_d, moe_inter)),
                "shared_w1": _rn((moe_inter * cfg.num_shared_experts, d)),
                "shared_w2": _rn((d, moe_inter * cfg.num_shared_experts)),
            }

        layers = []
        for i in range(cfg.num_blocks):
            lw: dict[str, Any] = {
                "attn_wr": _make_wr(),
                "input_layernorm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
            }
            if cfg.layer_types[i] == "linear_attention":
                lw["self_attn"] = {
                    "wq": _rn((cfg.gdp_q_dim, d)),
                    "wk": _rn((cfg.gdp_k_dim, d)),
                    "wv": _rn((cfg.gdp_v_dim, d)),
                    "wo_gate": _rn((n_v * d_v, d)),
                    "w_decay": _rn((n_v, d)),
                    "w_beta": _rn((n_v * h_cnt, d)),
                    "q_conv1d": _rn((cfg.gdp_q_dim, cfg.linear_conv_kernel_dim), 0.05),
                    "k_conv1d": _rn((cfg.gdp_k_dim, cfg.linear_conv_kernel_dim), 0.05),
                    "v_conv1d": _rn((cfg.gdp_v_dim, cfg.linear_conv_kernel_dim), 0.05),
                    "dt_bias": jnp.ones((n_v,), dtype=jnp.float32),
                    "A_log": jnp.log(jnp.linspace(0.1, 1.0, n_v, dtype=jnp.float32)),
                    "o_norm": jnp.ones((n_v * d_v,), dtype=dtype) + _rn((n_v * d_v,), 0.05),
                    "wo": _rn((d, n_v * d_v)),
                }
            else:
                lw["self_attn"] = _make_dsa()

            ft = cfg.ffn_layer_types[i]
            if ft != "none":
                lw["ffn_wr"] = _make_wr()
                lw["post_attention_layernorm"] = jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05)
                if ft == "moe":
                    lw["mlp"] = _make_moe()
                else:
                    lw["mlp"] = {
                        "w1": _rn((inter, d)),
                        "w2": _rn((d, inter)),
                    }
            layers.append(lw)

        mtp_moe = _make_moe()
        mtp_moe.pop("shortcut_wr", None)
        params = {
            "embed_tokens": _rn((vocab, d), 0.1),
            "layers": layers,
            "wide_residual_readout": {"read_logit": _rn((n_streams,), 0.2).astype(jnp.float32)},
            "norm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
            "lm_head": _rn((vocab, d), 0.1),
            "mtp": {
                "norm_e": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                "norm_h": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                "eagle_linear": _rn((d, 2 * d)),
                "layer": {
                    "input_layernorm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                    "post_attention_layernorm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                    "self_attn": _make_dsa(),
                    "mlp": mtp_moe,
                },
                "norm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
            },
        }
        return cfg, params
