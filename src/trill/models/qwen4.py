"""Qwen4-35B-A3B (4-stream HC, 30 GDN, 10 QSA, 256E MoE, PLE, 1L MTP).

Exact mathematical parity with ``docs/research/configs/_src/modeling_qwen4_moe.py``
and ``docs/research/configs/Qwen__Qwen4-35B-A3B/config.json``.

Note on norms:
    In ``modeling_qwen4_moe.py``, ``Qwen4MoeTextRMSNorm`` (used for ``hc_norm``,
    ``q_norm``, ``k_norm``, ``q_layernorm``, ``k_layernorm``, ``norm_key``,
    ``norm_query``, ``norm_conv``) is **zero-centered** ``(1 + w)``.
    ``Qwen4MoeTextRMSNormGated`` (in Gated DeltaNet) is **non-centered** ``w``
    with ``activation="sigmoid"`` and norm-before-gate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Tuple

import jax
import jax.numpy as jnp

from trill.kernels import gdn as gdn_kernels
from trill.kernels import moe as moe_kernels
from trill.kernels import paged_attention as pa_kernels
from trill.kernels import sparse_indexer as si_kernels
from trill.kernels.quant_matmul import QuantizedLinear as _QuantizedLinear
from trill.kernels.quant_matmul import quant_matmul as _quant_matmul
from trill.models.base import (
    ForwardOutput,
    HybridCacheState,
    ModelSpec,
    TieredExpertSlots,
    TrillModel,
    WindowBatch,
    apply_rope,
    causal_depthwise_conv1d_window,
    centered_rms_norm,
    compute_interleaved_mrope_cos_sin,
    embed_lookup,
    get_1d_positions,
    group_rms_norm,
    l2_norm,
    linear,
    linear_fp32,
    resolve_kernel_mode,
    rms_norm_gated,
    silu,
    write_kv_to_pages,
)


def _default_qwen4_layer_types(num_layers: int = 40, interval: int = 4) -> Tuple[str, ...]:
    return tuple(
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(num_layers)
    )


@dataclass(frozen=True)
class Qwen4Config:
    """Exact default config for ``Qwen/Qwen4-35B-A3B``."""

    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    max_position_embeddings: int = 1_048_576
    rms_norm_eps: float = 1e-6
    # Hyper-Connections (4-stream gated residual)
    hc_count: int = 4
    hc_lowrank: int = 256
    # Gated DeltaNet (30 layers)
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
    # Qwen Sparse Attention (10 layers)
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    # Interleaved M-RoPE
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_section: Tuple[int, int, int] = (11, 11, 10)
    # MoE (256E top-8 + 1 shared)
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    # PLE (1-indexed [2] -> decoder layer_idx = 1)
    ple_layer_ids: Tuple[int, ...] = (2,)
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    # MTP (1-layer full_attention + 256E MoE)
    mtp_num_hidden_layers: int = 1
    bos_token_id: int = 248044
    eos_token_ids: Tuple[int, ...] = (248046, 248044)
    pad_token_id: int = 248044
    layer_types: Tuple[str, ...] = field(default_factory=lambda: _default_qwen4_layer_types(40, 4))

    def __post_init__(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            object.__setattr__(
                self,
                "layer_types",
                _default_qwen4_layer_types(self.num_hidden_layers, self.full_attention_interval),
            )

    @property
    def num_linear_layers(self) -> int:
        return sum(1 for lt in self.layer_types if lt == "linear_attention")

    @property
    def num_attn_layers(self) -> int:
        return sum(1 for lt in self.layer_types if lt == "full_attention")

    @property
    def gdn_conv_dim(self) -> int:
        return (
            2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def ple_conv_state_len(self) -> int:
        return (self.ple_conv_kernel_size - 1) * self.ngram_size

    @property
    def ple_decoder_layer_indices(self) -> Tuple[int, ...]:
        return tuple(lid - 1 for lid in self.ple_layer_ids)


# ---------------------------------------------------------------------------
# Sub-modules (exact parity with modeling_qwen4_moe.py)
# ---------------------------------------------------------------------------

def _gated_residual_read(
    hyper_input: jax.Array,
    hc: dict[str, Any],
    cfg: Qwen4Config,
    *,
    use_combine: bool = True,
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """``Qwen4MoeTextGatedResidual`` read (and optional injection weights)."""
    t_pad = hyper_input.shape[0]
    normed = group_rms_norm(
        hyper_input, hc["hc_norm"], group_size=cfg.hidden_size, eps=cfg.rms_norm_eps, centered=True
    )
    mix = silu(linear(normed, hc["input_mix_weight_down"]) / cfg.hc_count)
    mix = jax.nn.sigmoid(linear(mix, hc["input_mix_weight_up"]))
    mix = mix.reshape(t_pad, cfg.hc_count, cfg.hidden_size)
    normed_s = normed.reshape(t_pad, cfg.hc_count, cfg.hidden_size)
    mixed_input = jnp.mean(mix * normed_s, axis=-2)
    if not use_combine:
        return mixed_input, None
    inj = 2.0 * jax.nn.sigmoid(linear(normed, hc["block_inject_weight"]) / cfg.hc_count)
    return mixed_input, inj


def _gated_residual_inject(
    hyper_input: jax.Array,
    sub_out: jax.Array,
    injection_weights: jax.Array,
) -> jax.Array:
    """Apply ``hyper_input + (sub_out[:, None, :] * injection_weights[:, :, None]).flatten(-2)``."""
    t_pad = hyper_input.shape[0]
    inj = sub_out[:, None, :] * injection_weights[:, :, None]
    return hyper_input + inj.reshape(t_pad, -1).astype(hyper_input.dtype)


def _ple_layer(
    hyper_states: jax.Array,
    ple_embeddings: jax.Array,
    ple_w: dict[str, Any],
    ple_conv_state: jax.Array,
    batch: WindowBatch,
    cfg: Qwen4Config,
) -> Tuple[jax.Array, jax.Array]:
    """``Qwen4MoeTextPLELayer`` consuming host-gathered ``WindowBatch.ple_embeddings``."""
    t_pad = hyper_states.shape[0]
    key_normed = group_rms_norm(
        linear(ple_embeddings, ple_w["key_proj"]),
        ple_w["norm_key"],
        group_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
        centered=True,
    ).reshape(t_pad, cfg.hc_count, cfg.hidden_size)

    value = linear(ple_embeddings, ple_w["value_proj"])  # [T, D]
    query_normed = group_rms_norm(
        hyper_states,
        ple_w["norm_query"],
        group_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
        centered=True,
    ).reshape(t_pad, cfg.hc_count, cfg.hidden_size)

    gate = (
        jnp.sum(key_normed.astype(jnp.float32) * query_normed.astype(jnp.float32), axis=-1, keepdims=True)
        / math.sqrt(cfg.hidden_size)
    )
    gate = jnp.sqrt(jnp.maximum(jnp.abs(gate), 1e-6)) * jnp.sign(gate)
    gated_value = (jax.nn.sigmoid(gate) * value.astype(jnp.float32)[:, None, :]).reshape(
        t_pad, cfg.hc_count * cfg.hidden_size
    )
    gated_value_bf = gated_value.astype(hyper_states.dtype)
    gated_value_normed = group_rms_norm(
        gated_value_bf,
        ple_w["norm_conv"],
        group_size=cfg.hidden_size,
        eps=cfg.rms_norm_eps,
        centered=True,
    )

    valid = (batch.seq_ids >= 0)[:, None]
    gated_value_bf = jnp.where(valid, gated_value_bf, 0.0)
    gated_value_normed = jnp.where(valid, gated_value_normed, 0.0)

    conv_out, new_conv_state = causal_depthwise_conv1d_window(
        gated_value_normed,
        ple_w["conv1d"],
        ple_conv_state,
        batch.seq_ids,
        batch.cu_q_lens,
        dilation=cfg.ngram_size,
        activation="silu",
    )
    out = (gated_value_bf + conv_out).astype(hyper_states.dtype)
    return out, new_conv_state


def _gdn_recurrent_window(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    ssm_state: jax.Array,
    seq_ids: jax.Array,
    cu_q_lens: jax.Array,
    *,
    num_k_heads: int,
    num_v_heads: int,
    spec_num_draft: int = 0,
) -> Tuple[jax.Array, jax.Array, Optional[jax.Array]]:
    """Exact Gated Delta Rule over a row-tagged ``WindowBatch`` (FP32 state).

    Matches ``torch_recurrent_gated_delta_rule`` / ``torch_chunk_gated_delta_rule``
    in ``modeling_qwen4_moe.py`` bit-for-math, supporting mixed prefill + decode + padding
    and capturing ``candidate_ssm_states [K+1, B_max, H_v, d_k, d_v]`` when ``spec_num_draft > 0``.
    """
    t_pad = q.shape[0]
    b_max, _, d_k, d_v = ssm_state.shape
    orig_dtype = q.dtype

    # Try trill.kernels.gdn only when running on TPU or when signature is guaranteed compatible.
    n_rep = num_v_heads // num_k_heads
    qf = jnp.repeat(q.astype(jnp.float32), n_rep, axis=1)
    kf = jnp.repeat(k.astype(jnp.float32), n_rep, axis=1)
    vf = v.astype(jnp.float32)
    gf = g.astype(jnp.float32)
    bf = beta.astype(jnp.float32)

    qf = gdn_kernels.l2norm(qf, eps=1e-6) * (d_k ** -0.5)
    kf = gdn_kernels.l2norm(kf, eps=1e-6)

    def _scan_step(carry, inputs):
        states, cand_buf, local_counters = carry
        q_t, k_t, v_t, g_t, b_t, seq_t = inputs
        is_valid = seq_t >= 0
        safe_s = jnp.clip(seq_t, 0, b_max - 1)
        st = states[safe_s]  # [H_v, d_k, d_v]

        decayed = st * jnp.exp(g_t)[:, None, None]
        kv_mem = jnp.sum(decayed * k_t[:, :, None], axis=-2)  # [H_v, d_v]
        delta = (v_t - kv_mem) * b_t[:, None]
        st_new = decayed + k_t[:, :, None] * delta[:, None, :]
        o_t = jnp.sum(st_new * q_t[:, :, None], axis=-2)  # [H_v, d_v]

        st_commit = jnp.where(is_valid, st_new, st)
        states = states.at[safe_s].set(st_commit)
        o_t = jnp.where(is_valid, o_t, 0.0)

        if cand_buf is not None:
            pos_in_seg = local_counters[safe_s]
            cap = cand_buf.shape[0]
            slot = jnp.clip(pos_in_seg, 0, cap - 1)
            write_cand = is_valid & (pos_in_seg < cap)
            prev_c = cand_buf[slot, safe_s]
            cand_buf = cand_buf.at[slot, safe_s].set(jnp.where(write_cand, st_new, prev_c))
            local_counters = local_counters.at[safe_s].set(
                jnp.where(is_valid, pos_in_seg + 1, local_counters[safe_s])
            )

        return (states, cand_buf, local_counters), o_t

    cand_init = (
        jnp.zeros((spec_num_draft + 1, b_max, num_v_heads, d_k, d_v), dtype=jnp.float32)
        if spec_num_draft > 0
        else None
    )
    counters_init = jnp.zeros((b_max,), dtype=jnp.int32)
    (final_states, cand_out, _), outputs = jax.lax.scan(
        _scan_step,
        (ssm_state.astype(jnp.float32), cand_init, counters_init),
        (qf, kf, vf, gf, bf, seq_ids),
    )
    return outputs.astype(orig_dtype), final_states.astype(ssm_state.dtype), cand_out


def _gdn_layer(
    x: jax.Array,
    lw: dict[str, Any],
    ssm_state: jax.Array,
    conv_state: jax.Array,
    batch: WindowBatch,
    cfg: Qwen4Config,
    *,
    mode: Literal["pallas", "jax"] = "jax",
) -> Tuple[jax.Array, jax.Array, jax.Array, Optional[jax.Array]]:
    """``Qwen4MoeTextGatedDeltaNet`` forward pass."""
    t_pad = x.shape[0]
    b_max = ssm_state.shape[0]
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim

    valid = (batch.seq_ids >= 0)[:, None]
    x_masked = jnp.where(valid, x, 0.0)

    mixed_qkv = linear(x_masked, lw["in_proj_qkv"], mode=mode)
    z = linear(x_masked, lw["in_proj_z"], mode=mode).reshape(t_pad, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
    b = linear(x_masked, lw["in_proj_b"], mode=mode)
    a = linear(x_masked, lw["in_proj_a"], mode=mode)

    mixed_qkv, new_conv_state = causal_depthwise_conv1d_window(
        mixed_qkv,
        lw["conv1d"],
        conv_state,
        batch.seq_ids,
        batch.cu_q_lens,
        dilation=1,
        activation="silu",
    )

    q = mixed_qkv[:, :key_dim].reshape(t_pad, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
    k = mixed_qkv[:, key_dim : 2 * key_dim].reshape(t_pad, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
    v = mixed_qkv[:, 2 * key_dim :].reshape(t_pad, cfg.linear_num_value_heads, cfg.linear_value_head_dim)

    beta = jax.nn.sigmoid(b.astype(jnp.float32))
    g = gdn_kernels.compute_gdn_log_decay(a, lw["A_log"], lw["dt_bias"])

    if mode == "pallas" and b_max == 1:
        # Pallas TPU fast path for single-sequence window (padding rows are identity: g=0, beta=0).
        val_1d = batch.seq_ids >= 0
        g_m = jnp.where(val_1d[:, None], g, jnp.float32(0.0))
        b_m = jnp.where(val_1d[:, None], beta, jnp.float32(0.0))
        if t_pad <= 16 or batch.spec_num_draft > 0:
            core_b, st_b, cand_b = gdn_kernels.gdn_decode_mtp_verify(
                q[None], k[None], v[None], g_m[None], b_m[None], ssm_state, use_qk_l2norm=True, mode="auto"
            )
            cand_states = cand_b[: batch.spec_num_draft + 1] if batch.spec_num_draft > 0 else None
        else:
            core_b, st_b = gdn_kernels.gdn_chunkwise_prefill(
                q[None], k[None], v[None], g_m[None], b_m[None], ssm_state, use_qk_l2norm=True, mode="auto"
            )
            cand_states = None
        core_out = jnp.where(val_1d[:, None, None], core_b[0], 0.0).astype(q.dtype)
        new_ssm_state = st_b.astype(ssm_state.dtype)
    else:
        core_out, new_ssm_state, cand_states = _gdn_recurrent_window(
            q,
            k,
            v,
            g,
            beta,
            ssm_state,
            batch.seq_ids,
            batch.cu_q_lens,
            num_k_heads=cfg.linear_num_key_heads,
            num_v_heads=cfg.linear_num_value_heads,
            spec_num_draft=batch.spec_num_draft,
        )

    normed = rms_norm_gated(
        core_out,
        z,
        lw["norm"],
        eps=cfg.rms_norm_eps,
        activation=cfg.output_gate_type,  # "sigmoid"
        norm_before_gate=True,
    ).reshape(t_pad, val_dim)
    out = linear(normed, lw["out_proj"], mode=mode)
    return out, new_ssm_state, new_conv_state, cand_states


def _qsa_indexer_and_attention(
    x: jax.Array,
    lw: dict[str, Any],
    kv_pages_layer: jax.Array,
    idx_k_pages_layer: jax.Array,
    idx_tail_layer: jax.Array,
    batch: WindowBatch,
    cfg: Qwen4Config,
    *,
    cached_indices_layer: Optional[jax.Array] = None,
    mode: Literal["pallas", "jax"] = "jax",
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """``Qwen4MoeTextAttention`` with compress-4 ``Qwen4MoeTextQSAIndexer``."""
    t_pad = x.shape[0]
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    n_rep = n_heads // n_kv
    scaling = hd ** -0.5

    q_gate = linear(x, lw["q_proj"], mode=mode).reshape(t_pad, n_heads, hd * 2)
    q_raw = q_gate[:, :, :hd]
    gate = q_gate[:, :, hd:].reshape(t_pad, n_heads * hd)

    q = centered_rms_norm(q_raw, lw["q_norm"], eps=cfg.rms_norm_eps)
    k = centered_rms_norm(linear(x, lw["k_proj"], mode=mode).reshape(t_pad, n_kv, hd), lw["k_norm"], eps=cfg.rms_norm_eps)
    v = linear(x, lw["v_proj"], mode=mode).reshape(t_pad, n_kv, hd)

    cos, sin = compute_interleaved_mrope_cos_sin(
        batch.positions,
        head_dim=hd,
        rope_theta=cfg.rope_theta,
        partial_rotary_factor=cfg.partial_rotary_factor,
        mrope_section=cfg.mrope_section,
        dtype=q.dtype,
    )
    q, k = apply_rope(q, k, cos, sin, head_axis=-2)

    # Indexer projections & compress-4 update
    g_size = cfg.indexer_compress_ratio
    d_idx = cfg.indexer_head_dim
    n_idx_h = cfg.indexer_n_heads
    rope_dim = cos.shape[-1]
    b_max, max_pages = batch.block_tables.shape
    num_pages, page_size = kv_pages_layer.shape[0], kv_pages_layer.shape[1]
    pos_1d = get_1d_positions(batch.positions)

    qk_idx = linear(x, lw["index_qk_proj"], mode=mode)
    q_idx_raw = qk_idx[:, : n_idx_h * d_idx].reshape(t_pad, n_idx_h, d_idx)
    q_idx = centered_rms_norm(q_idx_raw, lw["index_q_norm"], eps=cfg.rms_norm_eps)
    q_idx, _ = apply_rope(q_idx, None, cos, sin, head_axis=-2)
    k_idx_raw = qk_idx[:, n_idx_h * d_idx : (n_idx_h + 1) * d_idx]  # [T, d_idx]
    k_state_in = jnp.concatenate(
        [k_idx_raw.astype(jnp.float32), cos.astype(jnp.float32), sin.astype(jnp.float32)],
        axis=-1,
    )  # [T, d_idx + 2*rope_dim]

    # Update compressed indexer K blocks & tail buffer per sequence.
    # For each sequence b, logical position p maps to block_id = p // g_size, slot = p % g_size.
    # Store compressed blocks sequentially in idx_k_pages_layer [num_pages, page_size, d_idx]
    # using logical block id mapped via block_tables!
    max_kv_span = max_pages * page_size
    max_comp_blocks = max(1, (max_kv_span + g_size - 1) // g_size)
    flat_idx_k = idx_k_pages_layer.reshape(num_pages * page_size, d_idx)

    # Compute updated compressed blocks + new tails (exact group mean -> centered RMSNorm -> group-start M-RoPE)
    def _update_seq_idx(b: jax.Array):
        start = batch.cu_q_lens[b]
        end = batch.cu_q_lens[b + 1]
        q_len = end - start
        kv_len = batch.kv_lens[b]
        seg_first_pos = kv_len - q_len
        prev_tail = idx_tail_layer[b].astype(jnp.float32)  # [G, d_idx + 2*rope_dim]
        past_groups = seg_first_pos // g_size
        past_tail_len = seg_first_pos % g_size

        # Build sequence's local group buffer starting at past_groups * g_size
        # Capacity covers past_tail_len + q_len tokens, rounded up to groups of g_size
        win_cap = ((t_pad + g_size) // g_size + 1) * g_size
        buf = jnp.zeros((win_cap, d_idx + 2 * rope_dim), dtype=jnp.float32)
        # Copy previous tail tokens [0 .. past_tail_len - 1]
        t_arange = jnp.arange(g_size, dtype=jnp.int32)
        buf = buf.at[:g_size].set(jnp.where((t_arange < past_tail_len)[:, None], prev_tail, 0.0))
        # Write incoming tokens [past_tail_len .. past_tail_len + q_len - 1]
        r_arange = jnp.arange(t_pad, dtype=jnp.int32)
        r_valid = (r_arange < q_len) & (q_len > 0)
        src_r = jnp.clip(start + r_arange, 0, t_pad - 1)
        dst_r = jnp.clip(past_tail_len + r_arange, 0, win_cap - 1)
        # Avoid overwriting index 0 with invalid rows using sentinel drop
        buf_flat_idx = jnp.where(r_valid, dst_r, win_cap)
        buf = buf.at[buf_flat_idx].set(k_state_in[src_r], mode="drop")

        num_local_groups = win_cap // g_size
        groups = buf.reshape(num_local_groups, g_size, d_idx + 2 * rope_dim)
        keys_g = groups[:, :, :d_idx]
        cos_g0 = groups[:, 0, d_idx : d_idx + rope_dim]
        sin_g0 = groups[:, 0, d_idx + rope_dim :]
        k_mean = jnp.mean(keys_g, axis=1)  # [num_local_groups, d_idx]
        k_normed = centered_rms_norm(k_mean.astype(x.dtype), lw["index_k_norm"], eps=cfg.rms_norm_eps)
        k_comp, _ = apply_rope(k_normed[:, None, :], None, cos_g0, sin_g0, head_axis=-2)
        k_comp = k_comp[:, 0, :].astype(idx_k_pages_layer.dtype)  # [num_local_groups, d_idx]

        new_groups_count = (kv_len // g_size) - past_groups
        new_tail_idx = jnp.clip(new_groups_count, 0, num_local_groups - 1)
        new_tail = jnp.where(q_len > 0, groups[new_tail_idx].astype(idx_tail_layer.dtype), idx_tail_layer[b])
        return k_comp, new_tail, past_groups, new_groups_count

    k_comp_all, new_idx_tail, past_groups_all, new_groups_cnt_all = jax.vmap(_update_seq_idx)(
        jnp.arange(b_max, dtype=jnp.int32)
    )

    # Scatter newly completed compressed blocks into flat_idx_k (so future decode steps reuse them)
    new_flat_idx_k = flat_idx_k
    total_idx_slots = num_pages * page_size
    num_local_g = k_comp_all.shape[1]
    for b_idx in range(b_max):
        pg = past_groups_all[b_idx]
        cnt = new_groups_cnt_all[b_idx]
        g_ar = jnp.arange(num_local_g, dtype=jnp.int32)
        valid_g = g_ar < cnt
        blk_id = pg + g_ar
        lp = jnp.clip(blk_id // page_size, 0, max_pages - 1)
        po = blk_id % page_size
        pp = jnp.clip(batch.block_tables[b_idx, lp], 0, num_pages - 1)
        slot = jnp.where(valid_g, pp * page_size + po, total_idx_slots)
        new_flat_idx_k = new_flat_idx_k.at[slot].set(k_comp_all[b_idx], mode="drop")
    new_idx_k_pages = new_flat_idx_k.reshape(idx_k_pages_layer.shape)

    # Compute (or reuse) sparse top-k token indices per query row
    group_budget = max(1, cfg.indexer_budget // g_size)
    k_sel_total = min(group_budget * g_size, max_kv_span) + (g_size - 1)
    use_rpa_v3 = kv_pages_layer.ndim == 5
    # Build effective key/value banks for attention (past from kv_pages + current window)
    flat_kv = None if use_rpa_v3 else kv_pages_layer.reshape(num_pages * page_size, n_kv, 2 * hd)
    inv_sqrt_d_idx = d_idx ** -0.5

    def _select_indices_only(r: jax.Array) -> jax.Array:
        seq = batch.seq_ids[r]
        safe_seq = jnp.clip(seq, 0, b_max - 1)
        q_pos = pos_1d[r]
        past_groups = past_groups_all[safe_seq]
        complete_groups = (q_pos + 1) // g_size
        blk_ar = jnp.arange(max_comp_blocks, dtype=jnp.int32)
        lp_b = jnp.clip(blk_ar // page_size, 0, max_pages - 1)
        po_b = blk_ar % page_size
        pp_b = jnp.clip(batch.block_tables[safe_seq, lp_b], 0, num_pages - 1)
        k_blk_past = flat_idx_k[pp_b * page_size + po_b].astype(jnp.float32)
        loc_idx = jnp.clip(blk_ar - past_groups, 0, num_local_g - 1)
        k_blk_new = k_comp_all[safe_seq, loc_idx].astype(jnp.float32)
        k_blk = jnp.where((blk_ar < past_groups)[:, None], k_blk_past, k_blk_new)
        if cached_indices_layer is not None:
            return cached_indices_layer[r]
        q_ir = q_idx[r].astype(jnp.float32)
        dots = jnp.einsum("hd,bd->hb", q_ir, k_blk)
        scores_blk = jnp.sum(jax.nn.relu(dots), axis=0) * inv_sqrt_d_idx
        scores_blk = jnp.where(blk_ar < complete_groups, scores_blk, -jnp.inf)
        k_blk_sel = min(group_budget, max_comp_blocks)
        top_scores, top_grps = jax.lax.top_k(scores_blk, k_blk_sel)
        top_grps = jnp.where(jnp.isfinite(top_scores), top_grps, -1)
        offs = jnp.arange(g_size, dtype=jnp.int32)
        expanded = (top_grps[:, None] * g_size + offs[None, :]).reshape(-1)
        expanded = jnp.where(expanded >= 0, expanded, -1)
        target_exp = min(group_budget * g_size, max_kv_span)
        if expanded.shape[0] < target_exp:
            expanded = jnp.pad(expanded, (0, target_exp - expanded.shape[0]), constant_values=-1)
        elif expanded.shape[0] > target_exp:
            expanded = expanded[:target_exp]
        if g_size > 1:
            tail_pos = complete_groups * g_size + offs[:-1]
            tail_pos = jnp.where(tail_pos <= q_pos, tail_pos, -1)
            return jnp.concatenate([expanded, tail_pos], axis=0)
        return expanded

    if use_rpa_v3:
        if mode == "pallas" and b_max == 1 and cached_indices_layer is None and g_size >= 1:
            # Pallas StreamIndex Top-K fast path on TPU for single-sequence window.
            past_len_0 = batch.kv_lens[0] - (batch.cu_q_lens[1] - batch.cu_q_lens[0])
            tail_len_0 = past_len_0 % g_size
            k_comp_past = jnp.transpose(
                flat_idx_k[batch.block_tables[0, jnp.arange(max_comp_blocks) // page_size] * page_size + (jnp.arange(max_comp_blocks) % page_size)],
                (0, 1),
            )[None]
            sp_b, _, _, _, _, _ = si_kernels.qwen4_qsa_indexer(
                q_idx_raw[None],
                k_idx_raw[None],
                cos=cos[None],
                sin=sin[None],
                q_norm_weight=1.0 + lw["index_q_norm"].astype(jnp.float32),
                k_norm_weight=1.0 + lw["index_k_norm"].astype(jnp.float32),
                compressed_k_cache=k_comp_past,
                tail_k=idx_tail_layer[0, :, :d_idx][None],
                tail_cos=idx_tail_layer[0, :, d_idx : d_idx + rope_dim][None],
                tail_sin=idx_tail_layer[0, :, d_idx + rope_dim :][None],
                tail_len=tail_len_0[None],
                past_len=past_len_0[None],
                compress_ratio=g_size,
                budget=min(group_budget * g_size, max_kv_span),
                include_tail=(g_size > 1),
                rms_eps=cfg.rms_norm_eps,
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
        attn_out = attn_out.reshape(t_pad, n_heads * hd) * jax.nn.sigmoid(gate)
        attn_out = linear(attn_out, lw["o_proj"], mode=mode)
        return attn_out, new_kv_pages, new_idx_k_pages, new_idx_tail, sparse_idx_out

    def _select_and_attend(r: jax.Array) -> Tuple[jax.Array, jax.Array]:
        seq = batch.seq_ids[r]
        is_valid_q = seq >= 0
        safe_seq = jnp.clip(seq, 0, b_max - 1)
        q_pos = pos_1d[r]
        seg_start = batch.cu_q_lens[safe_seq]
        seg_end = batch.cu_q_lens[safe_seq + 1]
        seg_first_pos = batch.kv_lens[safe_seq] - (seg_end - seg_start)
        sel_indices = _select_indices_only(r)

        # Attend strictly over sel_indices (reading past < seg_first_pos from kv_pages,
        # and current window >= seg_first_pos from k, v!)
        valid_sel = (sel_indices >= 0) & (sel_indices <= q_pos) & is_valid_q
        safe_pos = jnp.clip(sel_indices, 0, max_kv_span - 1)
        lp_k = jnp.clip(safe_pos // page_size, 0, max_pages - 1)
        po_k = safe_pos % page_size
        pp_k = jnp.clip(batch.block_tables[safe_seq, lp_k], 0, num_pages - 1)
        kv_past_sel = flat_kv[pp_k * page_size + po_k].astype(jnp.float32)  # [K_sel, H_kv, 2D]

        win_r = jnp.clip(seg_start + (safe_pos - seg_first_pos), 0, t_pad - 1)
        k_win_sel = k[win_r].astype(jnp.float32)
        v_win_sel = v[win_r].astype(jnp.float32)
        is_past = (sel_indices < seg_first_pos)[:, None, None]
        k_sel = jnp.where(is_past, kv_past_sel[:, :, :hd], k_win_sel)
        v_sel = jnp.where(is_past, kv_past_sel[:, :, hd:], v_win_sel)

        k_rep = jnp.repeat(k_sel, n_rep, axis=1)  # [K_sel, H, D]
        v_rep = jnp.repeat(v_sel, n_rep, axis=1)
        q_r = q[r].astype(jnp.float32)
        logits = jnp.einsum("hd,shd->hs", q_r, k_rep) * scaling
        logits = jnp.where(valid_sel[None, :], logits, -1e30)
        weights = jax.nn.softmax(logits, axis=-1)
        weights = jnp.where(is_valid_q, weights, 0.0)
        out_r = jnp.einsum("hs,shd->hd", weights, v_rep).astype(q.dtype)
        return out_r, sel_indices

    attn_out, sparse_idx_out = jax.vmap(_select_and_attend)(jnp.arange(t_pad, dtype=jnp.int32))
    attn_out = attn_out.reshape(t_pad, n_heads * hd) * jax.nn.sigmoid(gate)
    attn_out = linear(attn_out, lw["o_proj"], mode=mode)

    new_kv_pages = write_kv_to_pages(
        kv_pages_layer, k, v, batch.seq_ids, batch.positions, batch.block_tables, sliding_window=None
    )
    return attn_out, new_kv_pages, new_idx_k_pages, new_idx_tail, sparse_idx_out


def _slice_quant_expert(q_stacked: Any, eid: jax.Array) -> _QuantizedLinear:
    """Slice one expert from a stacked QuantizedLinear PyTree (leading dim E)."""
    return _QuantizedLinear(
        scheme=q_stacked.scheme,
        weight=q_stacked.weight[eid],
        scale=q_stacked.scale[eid] if q_stacked.scale is not None else None,
        offset=q_stacked.offset[eid] if q_stacked.offset is not None else None,
        global_scale=(
            q_stacked.global_scale[eid]
            if (q_stacked.global_scale is not None and jnp.ndim(q_stacked.global_scale) >= 1)
            else q_stacked.global_scale
        ),
        out_features=q_stacked.out_features,
        in_features=q_stacked.in_features,
        group_size=q_stacked.group_size,
    )


def _qwen4_moe_block(
    x: jax.Array,
    mw: dict[str, Any],
    cfg: Qwen4Config,
    *,
    mode: Literal["pallas", "jax"] = "jax",
) -> Tuple[jax.Array, jax.Array]:
    """``Qwen4MoeTextSparseMoeBlock`` (softmax top-k + shared expert with sigmoid gate).

    Supports BOTH:
      - Plain stacked ``gate_up_proj [E, 2*I, D]`` + ``down_proj [E, D, I]`` (dispatches
        to Megablox GMM via ``fused_moe_resident`` on TPU!)
      - Stacked quantized ``gate_proj``/``up_proj``/``down_proj`` (``QuantizedLinear``
        with leading dim ``E``, e.g., Qwen4-35B-A3B-FP8 stream-converted to ``w4_g128``!)
    """
    router_logits = linear_fp32(x, mw["router_weight"], mode=mode)  # [T, E]
    top_vals, top_idx = moe_kernels.topk_softmax_router(
        router_logits, cfg.num_experts_per_tok, norm_topk_prob=cfg.norm_topk_prob
    )

    if "gate_proj" in mw and "up_proj" in mw and hasattr(mw["gate_proj"], "scheme"):
        g_stack = mw["gate_proj"]
        u_stack = mw["up_proj"]
        d_stack = mw["down_proj"]

        def _run_token_q(tok_x: jax.Array, idx_k: jax.Array, w_k: jax.Array) -> jax.Array:
            def _one_exp(eid: jax.Array) -> jax.Array:
                x1 = tok_x[None, :]
                g_out = _quant_matmul(x1, _slice_quant_expert(g_stack, eid), mode=mode)
                u_out = _quant_matmul(x1, _slice_quant_expert(u_stack, eid), mode=mode)
                act = (jax.nn.silu(g_out.astype(jnp.float32)) * u_out.astype(jnp.float32)).astype(tok_x.dtype)
                return _quant_matmul(act, _slice_quant_expert(d_stack, eid), mode=mode)[0].astype(jnp.float32)

            out_k = jax.vmap(_one_exp)(idx_k)
            return jnp.sum(out_k * w_k[:, None], axis=0).astype(x.dtype)

        routed_out = jax.vmap(_run_token_q)(x, top_idx, top_vals)
    else:
        gate_up_all = mw["gate_up_proj"]
        down_all = mw["down_proj"]
        inter = cfg.moe_intermediate_size

        if mode == "pallas" and not hasattr(gate_up_all, "scheme"):
            w1_kn = jnp.swapaxes(
                jnp.concatenate([gate_up_all[:, :inter, :], gate_up_all[:, inter:, :]], axis=1),
                -1,
                -2,
            )
            w2_kn = jnp.swapaxes(down_all, -1, -2)
            routed_out = moe_kernels.fused_moe_resident(
                x, top_idx, top_vals, w1_kn, w2_kn, activation="swiglu", mode="auto"
            )
        else:
            def _run_token(tok_x: jax.Array, idx_k: jax.Array, w_k: jax.Array) -> jax.Array:
                gu_w = gate_up_all[idx_k]  # [top_k, 2*I, D]
                dn_w = down_all[idx_k]     # [top_k, D, I]
                gu = jnp.einsum("kid,d->ki", gu_w.astype(jnp.float32), tok_x.astype(jnp.float32))
                gate, up = gu[:, :inter], gu[:, inter:]
                act = jax.nn.silu(gate) * up
                out_k = jnp.einsum("kdi,ki->kd", dn_w.astype(jnp.float32), act)
                return jnp.sum(out_k * w_k[:, None], axis=0).astype(x.dtype)

            routed_out = jax.vmap(_run_token)(x, top_idx, top_vals)

    shared_h = silu(linear(x, mw["shared_gate_proj"], mode=mode)) * linear(x, mw["shared_up_proj"], mode=mode)
    shared_out = linear(shared_h, mw["shared_down_proj"], mode=mode)
    shared_gate = jax.nn.sigmoid(linear_fp32(x, mw["shared_expert_gate"], mode=mode)).astype(x.dtype)
    return routed_out + shared_gate * shared_out, top_idx.astype(jnp.int32)


def _qwen4_mtp_forward(
    mtp_params: dict[str, Any],
    embed_tokens: Any,
    lm_head: Any,
    prev_hidden: jax.Array,
    next_token_ids: jax.Array,
    positions: jax.Array,
    cfg: Qwen4Config,
) -> jax.Array:
    """1-layer Qwen4 MTP draft step.

    Supports both the simplified contract keys (``enorm``/``hnorm``/``eh_proj``)
    and the real HF ``Qwen4-35B-A3B-FP8`` checkpoint keys (``pre_fc_norm_embedding``/
    ``pre_fc_norm_hidden``/``fc_embedding``/``fc_hidden``/``attn_hyper_connection``/
    ``mlp_hyper_connection``/``hyper_connection_mixer``).
    """
    t = next_token_ids.shape[0]
    raw_e = embed_lookup(next_token_ids, embed_tokens)
    lw = mtp_params["layer"]

    is_hf_mtp = "fc_embedding" in mtp_params
    if is_hf_mtp:
        e = centered_rms_norm(raw_e, mtp_params["pre_fc_norm_embedding"], eps=cfg.rms_norm_eps)
        if prev_hidden.shape[-1] == cfg.hc_count * cfg.hidden_size:
            h_hc = group_rms_norm(
                prev_hidden,
                mtp_params["pre_fc_norm_hidden"],
                group_size=cfg.hidden_size,
                eps=cfg.rms_norm_eps,
                centered=True,
            )
            h_base = jnp.mean(h_hc.reshape(t, cfg.hc_count, cfg.hidden_size), axis=-2)
        else:
            h_tiled = jnp.tile(prev_hidden, (1, cfg.hc_count))
            h_hc = group_rms_norm(
                h_tiled,
                mtp_params["pre_fc_norm_hidden"],
                group_size=cfg.hidden_size,
                eps=cfg.rms_norm_eps,
                centered=True,
            )
            h_base = jnp.mean(h_hc.reshape(t, cfg.hc_count, cfg.hidden_size), axis=-2)
        x = linear(e, mtp_params["fc_embedding"]) + linear(h_base, mtp_params["fc_hidden"])
        hyper = jnp.tile(x, (1, cfg.hc_count))
        xn, inj_w = _gated_residual_read(hyper, lw["attn_hc"], cfg, use_combine=True)
    else:
        e = centered_rms_norm(raw_e, mtp_params["enorm"], eps=cfg.rms_norm_eps)
        h = centered_rms_norm(prev_hidden, mtp_params["hnorm"], eps=cfg.rms_norm_eps)
        x = linear(jnp.concatenate([e, h], axis=-1), mtp_params["eh_proj"])
        xn = centered_rms_norm(x, lw["input_layernorm"], eps=cfg.rms_norm_eps)

    # Full causal attention over [0..t-1]
    hd = cfg.head_dim
    n_h, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    n_rep = n_h // n_kv

    q_gate = linear(xn, lw["q_proj"]).reshape(t, n_h, hd * 2)
    q = centered_rms_norm(q_gate[:, :, :hd], lw["q_norm"], eps=cfg.rms_norm_eps)
    gate = q_gate[:, :, hd:].reshape(t, n_h * hd)
    k = centered_rms_norm(linear(xn, lw["k_proj"]).reshape(t, n_kv, hd), lw["k_norm"], eps=cfg.rms_norm_eps)
    v = linear(xn, lw["v_proj"]).reshape(t, n_kv, hd)

    cos, sin = compute_interleaved_mrope_cos_sin(
        positions,
        head_dim=hd,
        rope_theta=cfg.rope_theta,
        partial_rotary_factor=cfg.partial_rotary_factor,
        mrope_section=cfg.mrope_section,
        dtype=q.dtype,
    )
    q, k = apply_rope(q, k, cos, sin, head_axis=-2)
    k_rep = jnp.repeat(k.astype(jnp.float32), n_rep, axis=1)
    v_rep = jnp.repeat(v.astype(jnp.float32), n_rep, axis=1)
    scores = jnp.einsum("qhd,khd->hqk", q.astype(jnp.float32), k_rep) * (hd ** -0.5)
    idx = jnp.arange(t)
    causal = idx[None, :] <= idx[:, None]
    scores = jnp.where(causal[None, :, :], scores, -1e30)
    w = jax.nn.softmax(scores, axis=-1)
    attn_out = jnp.einsum("hqk,khd->qhd", w, v_rep).astype(x.dtype).reshape(t, n_h * hd)
    attn_out = linear(attn_out * jax.nn.sigmoid(gate), lw["o_proj"])

    if is_hf_mtp:
        hyper = _gated_residual_inject(hyper, attn_out, inj_w)
        xm, inj_m = _gated_residual_read(hyper, lw["mlp_hc"], cfg, use_combine=True)
        moe_out, _ = _qwen4_moe_block(xm, lw["mlp"], cfg)
        hyper = _gated_residual_inject(hyper, moe_out, inj_m)
        x_out, _ = _gated_residual_read(hyper, mtp_params["hyper_connection_mixer"], cfg, use_combine=False)
        return linear_fp32(x_out, lm_head)

    x = x + attn_out
    xm = centered_rms_norm(x, lw["post_attention_layernorm"], eps=cfg.rms_norm_eps)
    moe_out, _ = _qwen4_moe_block(xm, lw["mlp"], cfg)
    x = x + moe_out
    x = centered_rms_norm(x, mtp_params["final_norm"], eps=cfg.rms_norm_eps)
    return linear_fp32(x, lm_head)


# ---------------------------------------------------------------------------
# Qwen4Model
# ---------------------------------------------------------------------------

class Qwen4Model(TrillModel):
    """Qwen4-35B-A3B hybrid GDN/QSA MoE model with 4-stream HC, PLE, and 1L MTP."""

    def __init__(
        self,
        config: Optional[Qwen4Config] = None,
        *,
        kernel_mode: Literal["auto", "pallas", "jax"] = "auto",
    ) -> None:
        self.config = config or Qwen4Config()
        self.kernel_mode = kernel_mode
        cfg = self.config
        self.spec = ModelSpec(
            arch="qwen4",
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_hidden_layers,
            num_attn_layers=cfg.num_attn_layers,
            num_recurrent_layers=cfg.num_linear_layers,
            num_moe_layers=cfg.num_hidden_layers,
            num_attention_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_model_len=cfg.max_position_embeddings,
            draft_method="mtp" if cfg.mtp_num_hidden_layers > 0 else "none",
            draft_block_size=1 if cfg.mtp_num_hidden_layers > 0 else 0,
            draft_depth=cfg.mtp_num_hidden_layers,
            uses_ple=len(cfg.ple_layer_ids) > 0,
            ple_embed_dim=cfg.ple_embed_dim,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            has_mrope=True,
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
        n_ple = len(cfg.ple_layer_ids)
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
            # Flat KV cache has no per-slot scale buffer — always keep float (BF16), never unscaled int8!
            flat_kv_dtype = jnp.bfloat16 if dtype in (jnp.int8, jnp.uint8) else dtype
            kv_pages = jnp.zeros(
                (n_attn, num_pages, page_size, cfg.num_key_value_heads, 2 * cfg.head_dim),
                dtype=flat_kv_dtype,
            )
        # Indexer K cache and GDN/PLE conv states are unscaled activations — ALWAYS float (BF16), never int8!
        state_dtype = jnp.bfloat16 if dtype in (jnp.int8, jnp.uint8, jnp.float8_e4m3fn) else dtype
        indexer_k_pages = jnp.zeros(
            (n_attn, num_pages, page_size, cfg.indexer_head_dim),
            dtype=state_dtype,
        )
        indexer_tail = jnp.zeros(
            (n_attn, max_num_seqs, cfg.indexer_compress_ratio, cfg.indexer_head_dim + 2 * cfg.rotary_dim),
            dtype=jnp.float32,
        )
        ssm_states = jnp.zeros(
            (n_rec, max_num_seqs, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
            dtype=jnp.float32,
        )
        conv_states = jnp.zeros(
            (n_rec, max_num_seqs, cfg.gdn_conv_dim, cfg.linear_conv_kernel_dim - 1),
            dtype=state_dtype,
        )
        ple_conv_states = (
            jnp.zeros(
                (n_ple, max_num_seqs, cfg.hc_count * cfg.hidden_size, cfg.ple_conv_state_len),
                dtype=state_dtype,
            )
            if n_ple > 0
            else None
        )
        return HybridCacheState(
            kv_pages=kv_pages,
            indexer_k_pages=indexer_k_pages,
            ssm_states=ssm_states,
            conv_states=conv_states,
            indexer_tail=indexer_tail,
            ple_conv_states=ple_conv_states,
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
        del tiered_slots, capture_target_hidden
        cfg = self.config
        mode = resolve_kernel_mode(self.kernel_mode if kernel_mode is None else kernel_mode)
        t_pad = batch.token_ids.shape[0]
        valid_ids = jnp.clip(batch.token_ids, 0, cfg.vocab_size - 1)
        embeds = embed_lookup(valid_ids, params["embed_tokens"])
        hyper = jnp.tile(embeds, (1, cfg.hc_count))

        new_kv_pages = []
        new_idx_k_pages = []
        new_idx_tails = []
        new_ssm_states = []
        new_conv_states = []
        new_ple_conv_states = []
        cand_ssm_all = []
        sparse_indices_all = []
        routed_experts_all = []

        attn_idx = 0
        rec_idx = 0
        ple_idx = 0

        for i, lw in enumerate(params["layers"]):
            # 1) PLE injection (decoder layer_idx=1 for default ple_layer_ids=[2])
            if "ple" in lw and lw["ple"] is not None:
                ple_emb = batch.ple_embeddings
                if ple_emb is None:
                    ple_emb = jnp.zeros((t_pad, cfg.ple_embed_dim), dtype=hyper.dtype)
                ple_cs = cache_state.ple_conv_states[ple_idx]
                ple_out, updated_ple_cs = _ple_layer(hyper, ple_emb, lw["ple"], ple_cs, batch, cfg)
                hyper = hyper + ple_out
                new_ple_conv_states.append(updated_ple_cs)
                ple_idx += 1

            # 2) Attention / GDN hyper-connection
            x_in, inj_w = _gated_residual_read(hyper, lw["attn_hc"], cfg, use_combine=True)
            if cfg.layer_types[i] == "linear_attention":
                sub_out, st_new, cs_new, cand_st = _gdn_layer(
                    x_in,
                    lw["linear_attn"],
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
                sub_out, kv_new, idx_k_new, idx_tail_new, sp_idx = _qsa_indexer_and_attention(
                    x_in,
                    lw["self_attn"],
                    cache_state.kv_pages[attn_idx],
                    cache_state.indexer_k_pages[attn_idx],
                    cache_state.indexer_tail[attn_idx],
                    batch,
                    cfg,
                    cached_indices_layer=cached_idx_layer,
                    mode=mode,
                )
                new_kv_pages.append(kv_new)
                new_idx_k_pages.append(idx_k_new)
                new_idx_tails.append(idx_tail_new)
                sparse_indices_all.append(sp_idx)
                attn_idx += 1

            hyper = _gated_residual_inject(hyper, sub_out, inj_w)

            # 3) MoE hyper-connection
            x_mlp, inj_mlp = _gated_residual_read(hyper, lw["mlp_hc"], cfg, use_combine=True)
            moe_out, topk_ids = _qwen4_moe_block(x_mlp, lw["mlp"], cfg, mode=mode)
            routed_experts_all.append(topk_ids)
            hyper = _gated_residual_inject(hyper, moe_out, inj_mlp)

        # Final hyper-connection mixer (no injection weights)
        h_final, _ = _gated_residual_read(hyper, params["hyper_connection_mixer"], cfg, use_combine=False)

        if return_all_logits:
            logits_in = h_final
        else:
            tail_idx = jnp.clip(batch.cu_q_lens[1:] - 1, 0, t_pad - 1)
            logits_in = h_final[tail_idx]
        logits = linear_fp32(logits_in, params["lm_head"], mode=mode)

        new_cache = HybridCacheState(
            kv_pages=jnp.stack(new_kv_pages, axis=0) if new_kv_pages else cache_state.kv_pages,
            kv_scales=cache_state.kv_scales,
            indexer_k_pages=jnp.stack(new_idx_k_pages, axis=0) if new_idx_k_pages else cache_state.indexer_k_pages,
            ssm_states=jnp.stack(new_ssm_states, axis=0) if new_ssm_states else cache_state.ssm_states,
            conv_states=jnp.stack(new_conv_states, axis=0) if new_conv_states else cache_state.conv_states,
            swa_pos=cache_state.swa_pos,
            indexer_tail=jnp.stack(new_idx_tails, axis=0) if new_idx_tails else cache_state.indexer_tail,
            ple_conv_states=jnp.stack(new_ple_conv_states, axis=0) if new_ple_conv_states else cache_state.ple_conv_states,
        )

        # [K+1, L_rec, B_max, H, d_k, d_v]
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
        **kwargs: Any,
    ) -> Tuple[jax.Array, Optional[HybridCacheState]]:
        """Run the 1-layer Qwen4 MTP speculative head."""
        if "mtp" not in params:
            raise ValueError("Qwen4 MTP weights missing from params['mtp'].")
        logits = _qwen4_mtp_forward(
            params["mtp"],
            params["embed_tokens"],
            params["lm_head"],
            hidden_states,
            input_ids,
            positions,
            self.config,
        )
        return logits, cache_state

    @classmethod
    def create_tiny_config_and_weights(
        cls,
        seed: int = 0,
        **overrides: Any,
    ) -> Tuple[Qwen4Config, dict[str, Any]]:
        """Build a tiny 4-layer (3 GDN + 1 QSA, PLE at decoder layer 1) Qwen4 + 1L MTP."""
        key = jax.random.PRNGKey(seed)
        num_layers = overrides.pop("num_hidden_layers", 4)
        d = overrides.pop("hidden_size", 16)
        hc_count = overrides.pop("hc_count", 4)
        hc_lowrank = overrides.pop("hc_lowrank", 8)
        n_k_h = overrides.pop("linear_num_key_heads", 2)
        n_v_h = overrides.pop("linear_num_value_heads", 4)
        d_k = overrides.pop("linear_key_head_dim", 8)
        d_v = overrides.pop("linear_value_head_dim", 8)
        n_heads = overrides.pop("num_attention_heads", 4)
        n_kv = overrides.pop("num_key_value_heads", 2)
        hd = overrides.pop("head_dim", 16)
        idx_h = overrides.pop("indexer_n_heads", 2)
        idx_d = overrides.pop("indexer_head_dim", 8)
        idx_budget = overrides.pop("indexer_budget", 8)
        idx_ratio = overrides.pop("indexer_compress_ratio", 2)
        n_exp = overrides.pop("num_experts", 4)
        top_k = overrides.pop("num_experts_per_tok", 2)
        moe_inter = overrides.pop("moe_intermediate_size", 8)
        ple_dim = overrides.pop("ple_embed_dim", 16)
        vocab = overrides.pop("vocab_size", 64)
        mrope_sec = overrides.pop("mrope_section", (1, 1, 0))  # rotary_dim=4 -> half=2
        dtype = overrides.pop("dtype", jnp.float32)

        cfg = Qwen4Config(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=num_layers,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            linear_num_key_heads=n_k_h,
            linear_num_value_heads=n_v_h,
            linear_key_head_dim=d_k,
            linear_value_head_dim=d_v,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            indexer_budget=idx_budget,
            indexer_compress_ratio=idx_ratio,
            indexer_n_heads=idx_h,
            indexer_head_dim=idx_d,
            mrope_section=mrope_sec,
            num_experts=n_exp,
            num_experts_per_tok=top_k,
            moe_intermediate_size=moe_inter,
            shared_expert_intermediate_size=moe_inter,
            ple_embed_dim=ple_dim,
            ple_layer_ids=(2,) if num_layers >= 2 else (),
            **overrides,
        )

        def _rn(shape: Tuple[int, ...], scale: float = 0.08) -> jax.Array:
            nonlocal key
            key, sk = jax.random.split(key)
            return (jax.random.normal(sk, shape, dtype=jnp.float32) * scale).astype(dtype)

        hc_d = hc_count * d
        key_dim = n_k_h * d_k
        val_dim = n_v_h * d_v
        conv_dim = 2 * key_dim + val_dim

        def _make_hc(use_combine: bool = True) -> dict[str, jax.Array]:
            out = {
                "hc_norm": _rn((hc_d,), 0.05),
                "input_mix_weight_down": _rn((hc_lowrank, hc_d)),
                "input_mix_weight_up": _rn((hc_d, hc_lowrank)),
            }
            if use_combine:
                out["block_inject_weight"] = _rn((hc_count, hc_d))
            return out

        def _make_moe() -> dict[str, jax.Array]:
            return {
                "router_weight": _rn((n_exp, d)),
                "gate_up_proj": _rn((n_exp, 2 * moe_inter, d)),
                "down_proj": _rn((n_exp, d, moe_inter)),
                "shared_gate_proj": _rn((moe_inter, d)),
                "shared_up_proj": _rn((moe_inter, d)),
                "shared_down_proj": _rn((d, moe_inter)),
                "shared_expert_gate": _rn((1, d)),
            }

        def _make_qsa() -> dict[str, jax.Array]:
            return {
                "q_proj": _rn((n_heads * hd * 2, d)),
                "k_proj": _rn((n_kv * hd, d)),
                "v_proj": _rn((n_kv * hd, d)),
                "o_proj": _rn((d, n_heads * hd)),
                "q_norm": _rn((hd,), 0.05),
                "k_norm": _rn((hd,), 0.05),
                "index_qk_proj": _rn(((idx_h + cfg.indexer_kv_heads) * idx_d, d)),
                "index_q_norm": _rn((idx_d,), 0.05),
                "index_k_norm": _rn((idx_d,), 0.05),
            }

        layers = []
        ple_dec_set = set(cfg.ple_decoder_layer_indices)
        for i in range(num_layers):
            lw: dict[str, Any] = {
                "attn_hc": _make_hc(True),
                "mlp_hc": _make_hc(True),
                "mlp": _make_moe(),
            }
            if i in ple_dec_set:
                lw["ple"] = {
                    "key_proj": _rn((hc_d, ple_dim)),
                    "value_proj": _rn((d, ple_dim)),
                    "norm_key": _rn((hc_d,), 0.05),
                    "norm_query": _rn((hc_d,), 0.05),
                    "norm_conv": _rn((hc_d,), 0.05),
                    "conv1d": _rn((hc_d, cfg.ple_conv_kernel_size), 0.05),
                }
            if cfg.layer_types[i] == "linear_attention":
                lw["linear_attn"] = {
                    "in_proj_qkv": _rn((conv_dim, d)),
                    "in_proj_z": _rn((val_dim, d)),
                    "in_proj_b": _rn((n_v_h, d)),
                    "in_proj_a": _rn((n_v_h, d)),
                    "conv1d": _rn((conv_dim, cfg.linear_conv_kernel_dim), 0.05),
                    "dt_bias": jnp.ones((n_v_h,), dtype=jnp.float32),
                    "A_log": jnp.log(jnp.linspace(0.1, 1.0, n_v_h, dtype=jnp.float32)),
                    "norm": jnp.ones((d_v,), dtype=dtype) + _rn((d_v,), 0.05),
                    "out_proj": _rn((d, val_dim)),
                }
            else:
                lw["self_attn"] = _make_qsa()
            layers.append(lw)

        mtp_layer = {
            "input_layernorm": _rn((d,), 0.05),
            "post_attention_layernorm": _rn((d,), 0.05),
            "mlp": _make_moe(),
            **_make_qsa(),
        }

        params = {
            "embed_tokens": _rn((vocab, d), 0.1),
            "layers": layers,
            "hyper_connection_mixer": _make_hc(False),
            "lm_head": _rn((vocab, d), 0.1),
            "mtp": {
                "enorm": _rn((d,), 0.05),
                "hnorm": _rn((d,), 0.05),
                "eh_proj": _rn((d, 2 * d)),
                "layer": mtp_layer,
                "final_norm": _rn((d,), 0.05),
            },
        }
        return cfg, params
