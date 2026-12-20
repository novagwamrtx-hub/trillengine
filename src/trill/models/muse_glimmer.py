"""Muse Glimmer 1.5 (30B dense, 3:1 SWA-2048 RoPE / Global NoPE) + DFlash-2 5L drafter.

Exact mathematical parity with ``docs/research/configs/_src/modeling_muse_glimmer.py``
and ``docs/research/configs/meta-models__Muse-Glimmer-1.5-30B-assistant/config.json``.

Note on final norm:
    In ``modeling_muse_glimmer.py`` line 421, ``MuseGlimmerTextModel.norm`` is
    ``MuseGlimmerRMSNorm(hidden_size, eps=rms_norm_eps)`` (non-centered ``x * w``,
    initialized to ones), while the 4 decoder layer norms are
    ``MuseGlimmerTextCenteredRMSNorm`` (``x * (1 + w)``, initialized to zeros),
    and ``embed_norm`` / ``qk_norm`` are weightless ``MuseGlimmerRMSNorm(with_scale=False)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Tuple

import jax
import jax.numpy as jnp

from trill.kernels import paged_attention as pa_kernels
from trill.models.base import (
    ForwardOutput,
    HybridCacheState,
    ModelSpec,
    TieredExpertSlots,
    TrillModel,
    WindowBatch,
    apply_rope,
    centered_rms_norm,
    compute_rope_cos_sin,
    embed_lookup,
    get_1d_positions,
    linear,
    linear_fp32,
    resolve_kernel_mode,
    rms_norm,
    silu,
    weightless_rms_norm,
    write_kv_to_pages,
)


def _default_layer_types(num_layers: int = 52) -> Tuple[str, ...]:
    pat = ("sliding_attention", "sliding_attention", "sliding_attention", "full_attention")
    return tuple(pat[i % 4] for i in range(num_layers))


def _default_layer_rope_theta(
    layer_types: Tuple[str, ...],
    rope_theta: float = 500_000.0,
) -> Tuple[float, ...]:
    return tuple(rope_theta if lt == "sliding_attention" else 0.0 for lt in layer_types)


@dataclass(frozen=True)
class DFlash2Config:
    """Official ``DFlash2DraftModel`` configuration for Muse Glimmer 1.5."""

    num_hidden_layers: int = 5
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500_000.0
    sliding_window: int = 2048
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: Tuple[int, ...] = (1, 13, 25, 37, 49)
    is_causal: bool = False
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16


@dataclass(frozen=True)
class MuseGlimmerConfig:
    """Exact default config for ``meta-models/Muse-Glimmer-1.5-30B``."""

    vocab_size: int = 202048
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    max_position_embeddings: int = 1_048_576
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    sliding_window: int = 2048
    rope_theta: float = 500_000.0
    bos_token_id: int = 200000
    eos_token_ids: Tuple[int, ...] = (200001, 200008)
    pad_token_id: int = 200018
    layer_types: Tuple[str, ...] = field(default_factory=lambda: _default_layer_types(52))
    layer_rope_theta: Tuple[float, ...] = ()
    dflash: Optional[DFlash2Config] = field(default_factory=DFlash2Config)

    def __post_init__(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            object.__setattr__(self, "layer_types", _default_layer_types(self.num_hidden_layers))
        if len(self.layer_rope_theta) != self.num_hidden_layers:
            object.__setattr__(
                self,
                "layer_rope_theta",
                _default_layer_rope_theta(self.layer_types, self.rope_theta),
            )


def _paged_gqa_attention_layer(
    q: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    kv_pages_layer: jax.Array,
    batch: WindowBatch,
    *,
    scaling: float,
    sliding_window: Optional[int],
) -> Tuple[jax.Array, jax.Array]:
    """Exact causal GQA attention over ``WindowBatch`` with pre-update paged KV + current window.

    Reads past tokens (``k_pos < seg_first_pos``) from ``kv_pages_layer`` BEFORE overwriting,
    and reads current-window tokens (``seg_first_pos <= k_pos <= q_pos``) directly from
    ``k_new, v_new``. This is mathematically exact even when ``q_len > sliding_window``.
    """
    t_pad, num_heads, head_dim = q.shape
    num_pages, page_size, num_kv_heads, _ = kv_pages_layer.shape
    n_rep = num_heads // num_kv_heads
    b_max, max_pages = batch.block_tables.shape
    pos_1d = get_1d_positions(batch.positions)
    total_kv_slots = num_pages * page_size
    flat_kv = kv_pages_layer.reshape(total_kv_slots, num_kv_heads, 2 * head_dim)

    def _attend_row(r: jax.Array) -> jax.Array:
        seq = batch.seq_ids[r]
        is_valid_q = seq >= 0
        safe_seq = jnp.clip(seq, 0, b_max - 1)
        q_pos = pos_1d[r]
        seg_start = batch.cu_q_lens[safe_seq]
        seg_end = batch.cu_q_lens[safe_seq + 1]
        seg_q_len = seg_end - seg_start
        seg_first_pos = batch.kv_lens[safe_seq] - seg_q_len

        # Gather all cached positions [0 .. total_slots-1] capped at max_pages * page_size
        # For efficient CPU/tiny execution while supporting exact SWA: iterate over logical slots
        # of size max_pages * page_size? Wait: better to cap span to min(max_pages*page_size, ...)
        # Note: all logical positions live in [0, max_logical_len) for past tokens + [0, t_pad) for window.
        q_r = q[r].astype(jnp.float32)  # [H, D]

        # Past keys from kv_pages_layer (positions < seg_first_pos)
        max_kv_span = max_pages * page_size
        p_idx = jnp.arange(max_kv_span, dtype=jnp.int32)
        if sliding_window is not None:
            cache_slot = p_idx % sliding_window
        else:
            cache_slot = p_idx
        lp = jnp.clip(cache_slot // page_size, 0, max_pages - 1)
        po = cache_slot % page_size
        pp = jnp.clip(batch.block_tables[safe_seq, lp], 0, num_pages - 1)
        kv_past = flat_kv[pp * page_size + po].astype(jnp.float32)  # [span, H_kv, 2D]
        k_past = kv_past[:, :, :head_dim]
        v_past = kv_past[:, :, head_dim:]

        past_valid = (p_idx < seg_first_pos) & (p_idx <= q_pos)
        if sliding_window is not None:
            # Ensure slot wasn't overwritten by an even newer past token < seg_first_pos
            # (valid past window is [seg_first_pos - sliding_window, seg_first_pos))
            past_valid = past_valid & (p_idx >= seg_first_pos - sliding_window) & ((q_pos - p_idx) < sliding_window)

        # Current-window keys from k_new, v_new (same sequence only)
        win_idx = jnp.arange(t_pad, dtype=jnp.int32)
        win_pos = pos_1d[win_idx]
        win_valid = (batch.seq_ids == seq) & is_valid_q & (win_pos <= q_pos)
        if sliding_window is not None:
            win_valid = win_valid & ((q_pos - win_pos) < sliding_window)

        k_past_rep = jnp.repeat(k_past, n_rep, axis=1)  # [span, H, D]
        v_past_rep = jnp.repeat(v_past, n_rep, axis=1)
        k_win_rep = jnp.repeat(k_new.astype(jnp.float32), n_rep, axis=1)  # [T_pad, H, D]
        v_win_rep = jnp.repeat(v_new.astype(jnp.float32), n_rep, axis=1)

        scores_past = jnp.einsum("hd,shd->hs", q_r, k_past_rep) * scaling
        scores_past = jnp.where(past_valid[None, :], scores_past, -1e30)
        scores_win = jnp.einsum("hd,shd->hs", q_r, k_win_rep) * scaling
        scores_win = jnp.where(win_valid[None, :], scores_win, -1e30)

        scores_all = jnp.concatenate([scores_past, scores_win], axis=-1)  # [H, span+T_pad]
        v_all = jnp.concatenate([v_past_rep, v_win_rep], axis=0)          # [span+T_pad, H, D]
        weights = jax.nn.softmax(scores_all, axis=-1)
        weights = jnp.where(is_valid_q, weights, 0.0)
        out = jnp.einsum("hs,shd->hd", weights, v_all)
        return out.astype(q.dtype)

    attn_out = jax.vmap(_attend_row)(jnp.arange(t_pad, dtype=jnp.int32))
    new_kv_pages = write_kv_to_pages(
        kv_pages_layer,
        k_new,
        v_new,
        batch.seq_ids,
        batch.positions,
        batch.block_tables,
        sliding_window=sliding_window,
    )
    return attn_out, new_kv_pages


def _dflash2_layer(
    x: jax.Array,
    ctx_hidden: jax.Array,
    lw: dict[str, Any],
    cos_ctx: jax.Array,
    sin_ctx: jax.Array,
    cos_blk: jax.Array,
    sin_blk: jax.Array,
    cfg: DFlash2Config,
) -> jax.Array:
    """Single non-causal DFlash-2 draft decoder layer.

    Draft tokens attend non-causally to the concatenated ``[target_context, draft_block]``
    key/value sequence in one parallel pass.
    """
    t_blk = x.shape[0]
    t_ctx = ctx_hidden.shape[0]
    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    n_rep = num_heads // num_kv_heads
    scaling = head_dim ** -0.5

    # Pre-norm
    h = rms_norm(x, lw["input_layernorm"], eps=cfg.rms_norm_eps)
    # Q from draft block, K/V from [ctx_hidden, h]
    kv_in = jnp.concatenate([ctx_hidden, h], axis=0)
    q = linear(h, lw["q_proj"]).reshape(t_blk, num_heads, head_dim)
    k = linear(kv_in, lw["k_proj"]).reshape(t_ctx + t_blk, num_kv_heads, head_dim)
    v = linear(kv_in, lw["v_proj"]).reshape(t_ctx + t_blk, num_kv_heads, head_dim)

    q = rms_norm(q, lw["q_norm"], eps=cfg.rms_norm_eps)
    k = rms_norm(k, lw["k_norm"], eps=cfg.rms_norm_eps)

    cos_kv = jnp.concatenate([cos_ctx, cos_blk], axis=0)
    sin_kv = jnp.concatenate([sin_ctx, sin_blk], axis=0)
    q, _ = apply_rope(q, None, cos_blk, sin_blk, head_axis=-2)
    k, _ = apply_rope(k, None, cos_kv, sin_kv, head_axis=-2)

    k_rep = jnp.repeat(k.astype(jnp.float32), n_rep, axis=1)  # [T_ctx+T_blk, H, D]
    v_rep = jnp.repeat(v.astype(jnp.float32), n_rep, axis=1)
    scores = jnp.einsum("qhd,khd->hqk", q.astype(jnp.float32), k_rep) * scaling
    attn_w = jax.nn.softmax(scores, axis=-1)
    attn_out = jnp.einsum("hqk,khd->qhd", attn_w, v_rep).astype(x.dtype)
    attn_out = linear(attn_out.reshape(t_blk, num_heads * head_dim), lw["o_proj"])
    x = x + attn_out

    # FFN (SwiGLU)
    h2 = rms_norm(x, lw["post_attention_layernorm"], eps=cfg.rms_norm_eps)
    mlp_out = linear(silu(linear(h2, lw["gate_proj"])) * linear(h2, lw["up_proj"]), lw["down_proj"])
    return x + mlp_out


def dflash2_forward(
    dflash_params: dict[str, Any],
    embed_tokens: jax.Array,
    lm_head: Any,
    target_hidden: jax.Array,
    block_token_ids: jax.Array,
    context_positions: jax.Array,
    block_positions: jax.Array,
    cfg: DFlash2Config,
    *,
    output_multiplier: float = 0.19611613513818404,
    final_logit_softcapping: float = 20.0,
) -> jax.Array:
    """Run the 5-layer non-causal DFlash-2 drafter to propose ``block_size`` tokens in one pass.

    Args:
        dflash_params: dict with ``fc``, ``hidden_norm``, ``layers``, ``norm``.
        embed_tokens: target's **un-normed** embedding matrix ``[V, D]``.
        lm_head: target's ``lm_head`` weight ``[V, D]`` (or ``QuantizedLinear``).
        target_hidden: ``[len(target_layer_ids), T_ctx, D]`` or ``[T_ctx, len*D]``.
        block_token_ids: ``i32[block_size]`` (anchor token at 0, ``mask_token_id`` at 1..B-1).
        context_positions: ``i32[T_ctx]``.
        block_positions: ``i32[block_size]``.
    Returns:
        Draft logits ``f32[block_size, V]``.
    """
    if target_hidden.ndim == 3:
        # [L_target, T_ctx, D] -> [T_ctx, L_target * D]
        ctx_cat = jnp.transpose(target_hidden, (1, 0, 2)).reshape(target_hidden.shape[1], -1)
    else:
        ctx_cat = target_hidden

    ctx_hidden = rms_norm(linear(ctx_cat, dflash_params["fc"]), dflash_params["hidden_norm"], eps=cfg.rms_norm_eps)
    # DFlash-2 intentionally uses the raw (un-normed) target embedding table!
    x = embed_lookup(block_token_ids, embed_tokens, dtype=ctx_hidden.dtype)

    cos_ctx, sin_ctx = compute_rope_cos_sin(context_positions, cfg.head_dim, cfg.rope_theta, dtype=jnp.float32)
    cos_blk, sin_blk = compute_rope_cos_sin(block_positions, cfg.head_dim, cfg.rope_theta, dtype=jnp.float32)

    for lw in dflash_params["layers"]:
        x = _dflash2_layer(x, ctx_hidden, lw, cos_ctx, sin_ctx, cos_blk, sin_blk, cfg)

    x = rms_norm(x, dflash_params["norm"], eps=cfg.rms_norm_eps)
    logits = linear_fp32(x, lm_head)
    logits = logits * output_multiplier
    logits = final_logit_softcapping * jnp.tanh(logits / final_logit_softcapping)
    return logits


class MuseGlimmerModel(TrillModel):
    """Muse Glimmer 1.5 (30B dense) with optional DFlash-2 5-layer parallel drafter."""

    def __init__(
        self,
        config: Optional[MuseGlimmerConfig] = None,
        *,
        kernel_mode: Literal["auto", "pallas", "jax"] = "auto",
    ) -> None:
        self.config = config or MuseGlimmerConfig()
        self.kernel_mode = kernel_mode
        cfg = self.config
        self.spec = ModelSpec(
            arch="muse_glimmer",
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_hidden_layers,
            num_attn_layers=cfg.num_hidden_layers,
            num_recurrent_layers=0,
            num_moe_layers=0,
            num_attention_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_model_len=cfg.max_position_embeddings,
            draft_method="dflash2" if cfg.dflash is not None else "none",
            draft_block_size=cfg.dflash.block_size if cfg.dflash is not None else 0,
            target_layer_ids=cfg.dflash.target_layer_ids if cfg.dflash is not None else (),
            sliding_window=cfg.sliding_window,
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
        use_rpa_layout = (
            cache_layout == "seq_on_lane"
            or (cache_layout == "auto" and resolve_kernel_mode(self.kernel_mode) == "pallas")
        )
        if use_rpa_layout:
            kv_shape = pa_kernels.kv_cache_shape(
                num_pages, page_size, cfg.num_key_value_heads, cfg.head_dim, dtype
            )
            kv_pages = jnp.zeros((cfg.num_hidden_layers, *kv_shape), dtype=dtype)
            is_quant = jnp.dtype(dtype) in (jnp.int8, jnp.float8_e4m3fn, jnp.float8_e5m2)
            kv_scales = (
                jnp.ones((cfg.num_hidden_layers, num_pages, 2 * cfg.num_key_value_heads, page_size), dtype=jnp.float32)
                if is_quant
                else None
            )
        else:
            kv_pages = jnp.zeros(
                (cfg.num_hidden_layers, num_pages, page_size, cfg.num_key_value_heads, 2 * cfg.head_dim),
                dtype=dtype,
            )
            kv_scales = None
        swa_pos = jnp.zeros((max_num_seqs,), dtype=jnp.int32)
        return HybridCacheState(kv_pages=kv_pages, kv_scales=kv_scales, swa_pos=swa_pos)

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
        del tiered_slots
        cfg = self.config
        mode = resolve_kernel_mode(self.kernel_mode if kernel_mode is None else kernel_mode)
        t_pad = batch.token_ids.shape[0]
        pos_1d = get_1d_positions(batch.positions)
        valid_ids = jnp.clip(batch.token_ids, 0, cfg.vocab_size - 1)

        # Weightless-RMSNormed embeddings (supports plain array OR QuantizedLinear!)
        raw_emb = embed_lookup(valid_ids, params["embed_tokens"], dtype=jnp.bfloat16 if hasattr(params["embed_tokens"], "scheme") else None)
        h = weightless_rms_norm(raw_emb, eps=cfg.rms_norm_eps)

        target_set = set(cfg.dflash.target_layer_ids) if (capture_target_hidden and cfg.dflash is not None) else set()
        captured: dict[int, jax.Array] = {}
        new_kv_layers = []
        new_kv_scales_layers = []
        use_rpa_v3 = cache_state.kv_pages.ndim == 6
        scaling = cfg.head_dim ** -0.5

        for i, lw in enumerate(params["layers"]):
            # Pre-attention CenteredRMSNorm (eps=1e-5)
            residual = h
            x = centered_rms_norm(h, lw["input_layernorm"], eps=cfg.rms_norm_eps)

            q = linear(x, lw["q_proj"], mode=mode).reshape(t_pad, cfg.num_attention_heads, cfg.head_dim)
            k = linear(x, lw["k_proj"], mode=mode).reshape(t_pad, cfg.num_key_value_heads, cfg.head_dim)
            v = linear(x, lw["v_proj"], mode=mode).reshape(t_pad, cfg.num_key_value_heads, cfg.head_dim)

            # Weightless QK-norm: q *= 3.87, k unscaled
            q = weightless_rms_norm(q, eps=cfg.rms_norm_eps) * cfg.qk_scale_factor
            k = weightless_rms_norm(k, eps=cfg.rms_norm_eps)

            theta = cfg.layer_rope_theta[i]
            if theta > 0.0:
                cos, sin = compute_rope_cos_sin(pos_1d, cfg.head_dim, theta, dtype=jnp.float32)
                q, k = apply_rope(q, k, cos, sin, head_axis=-2)

            sw = cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
            if use_rpa_v3:
                sc_i = cache_state.kv_scales[i] if cache_state.kv_scales is not None else None
                attn_out, updated_kv, updated_sc = pa_kernels.ragged_paged_attention(
                    q,
                    cache_state.kv_pages[i],
                    batch.kv_lens,
                    batch.block_tables,
                    batch.cu_q_lens,
                    batch.distribution,
                    k=k,
                    v=v,
                    kv_scales=sc_i,
                    scale=scaling,
                    sliding_window=sw,
                    mode=mode,
                )
                if updated_sc is not None:
                    new_kv_scales_layers.append(updated_sc)
            else:
                attn_out, updated_kv = _paged_gqa_attention_layer(
                    q, k, v, cache_state.kv_pages[i], batch, scaling=scaling, sliding_window=sw
                )
            new_kv_layers.append(updated_kv)

            gate = jax.nn.sigmoid(linear(x, lw["gate_proj"], mode=mode))
            attn_out = attn_out.reshape(t_pad, cfg.num_attention_heads * cfg.head_dim) * gate
            attn_out = linear(attn_out, lw["o_proj"], mode=mode)

            # Post-attention CenteredRMSNorm (eps=1e-8)
            h = residual + centered_rms_norm(attn_out, lw["post_attention_layernorm"], eps=cfg.post_norm_eps)

            # Pre-FFN CenteredRMSNorm (eps=1e-5) -> SwiGLU -> Post-FFN CenteredRMSNorm (eps=1e-8)
            residual = h
            x_mlp = centered_rms_norm(h, lw["pre_feedforward_layernorm"], eps=cfg.rms_norm_eps)
            mlp_out = linear(
                silu(linear(x_mlp, lw["mlp_gate_proj"], mode=mode)) * linear(x_mlp, lw["mlp_up_proj"], mode=mode),
                lw["mlp_down_proj"],
                mode=mode,
            )
            h = residual + centered_rms_norm(mlp_out, lw["post_feedforward_layernorm"], eps=cfg.post_norm_eps)

            if i in target_set:
                captured[i] = h

        # Final norm matches MuseGlimmerTextModel.norm (standard RMSNorm with ones-init weight)
        h_final = rms_norm(h, params["norm"], eps=cfg.rms_norm_eps)

        if return_all_logits:
            logits_in = h_final
        else:
            tail_idx = jnp.clip(batch.cu_q_lens[1:] - 1, 0, t_pad - 1)
            logits_in = h_final[tail_idx]

        logits = linear_fp32(logits_in, params["lm_head"], mode=mode)
        logits = logits * cfg.output_multiplier
        logits = cfg.final_logit_softcapping * jnp.tanh(logits / cfg.final_logit_softcapping)

        new_swa_pos = batch.kv_lens % cfg.sliding_window
        new_cache = HybridCacheState(
            kv_pages=jnp.stack(new_kv_layers, axis=0),
            kv_scales=(
                jnp.stack(new_kv_scales_layers, axis=0)
                if new_kv_scales_layers
                else cache_state.kv_scales
            ),
            indexer_k_pages=cache_state.indexer_k_pages,
            ssm_states=cache_state.ssm_states,
            conv_states=cache_state.conv_states,
            swa_pos=new_swa_pos,
        )

        if capture_target_hidden and cfg.dflash is not None:
            out_hidden = jnp.stack([captured[lid] for lid in cfg.dflash.target_layer_ids], axis=0)
        else:
            out_hidden = h_final

        return ForwardOutput(
            logits=logits,
            hidden_states=out_hidden,
            cache_state=new_cache,
        )

    def draft_step(
        self,
        params: dict[str, Any],
        hidden_states: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
        cache_state: Optional[HybridCacheState] = None,
        *,
        context_positions: Optional[jax.Array] = None,
        **kwargs: Any,
    ) -> Tuple[jax.Array, Optional[HybridCacheState]]:
        """Run DFlash-2 parallel block drafting (proposes ``block_size`` tokens in 1 pass)."""
        cfg = self.config
        if cfg.dflash is None or "dflash" not in params:
            raise ValueError("DFlash-2 drafter is not configured or missing from params['dflash'].")
        t_ctx = hidden_states.shape[1] if hidden_states.ndim == 3 else hidden_states.shape[0]
        if context_positions is None:
            start = positions[0] - t_ctx
            context_positions = jnp.arange(t_ctx, dtype=jnp.int32) + jnp.maximum(start, 0)
        logits = dflash2_forward(
            params["dflash"],
            params["embed_tokens"],
            params["lm_head"],
            hidden_states,
            input_ids,
            context_positions,
            positions,
            cfg.dflash,
            output_multiplier=cfg.output_multiplier,
            final_logit_softcapping=cfg.final_logit_softcapping,
        )
        return logits, cache_state

    @classmethod
    def create_tiny_config_and_weights(
        cls,
        seed: int = 0,
        **overrides: Any,
    ) -> Tuple[MuseGlimmerConfig, dict[str, Any]]:
        """Build a tiny 4-layer (3 SWA + 1 Global NoPE) Muse Glimmer + 2-layer DFlash-2."""
        key = jax.random.PRNGKey(seed)
        num_layers = overrides.pop("num_hidden_layers", 4)
        d = overrides.pop("hidden_size", 32)
        inter = overrides.pop("intermediate_size", 64)
        n_heads = overrides.pop("num_attention_heads", 4)
        n_kv = overrides.pop("num_key_value_heads", 2)
        hd = overrides.pop("head_dim", 8)
        vocab = overrides.pop("vocab_size", 64)
        swa = overrides.pop("sliding_window", 4)
        dflash_block = overrides.pop("dflash_block_size", 4)
        dflash_layers = overrides.pop("dflash_num_layers", 2)
        dtype = overrides.pop("dtype", jnp.float32)

        target_ids = tuple(sorted({min(1, num_layers - 1), num_layers - 1}))
        dflash_cfg = DFlash2Config(
            num_hidden_layers=dflash_layers,
            hidden_size=d,
            intermediate_size=inter,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            sliding_window=swa,
            block_size=dflash_block,
            mask_token_id=vocab - 1,
            target_layer_ids=target_ids,
        )
        cfg = MuseGlimmerConfig(
            vocab_size=vocab,
            hidden_size=d,
            intermediate_size=inter,
            num_hidden_layers=num_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=hd,
            sliding_window=swa,
            dflash=dflash_cfg,
            **overrides,
        )

        def _rn(shape: Tuple[int, ...], scale: float = 0.08) -> jax.Array:
            nonlocal key
            key, sk = jax.random.split(key)
            return (jax.random.normal(sk, shape, dtype=jnp.float32) * scale).astype(dtype)

        layers = []
        for _ in range(cfg.num_hidden_layers):
            layers.append(
                {
                    "input_layernorm": _rn((d,), 0.05),
                    "q_proj": _rn((n_heads * hd, d)),
                    "k_proj": _rn((n_kv * hd, d)),
                    "v_proj": _rn((n_kv * hd, d)),
                    "gate_proj": _rn((n_heads * hd, d)),
                    "o_proj": _rn((d, n_heads * hd)),
                    "post_attention_layernorm": _rn((d,), 0.05),
                    "pre_feedforward_layernorm": _rn((d,), 0.05),
                    "mlp_gate_proj": _rn((inter, d)),
                    "mlp_up_proj": _rn((inter, d)),
                    "mlp_down_proj": _rn((d, inter)),
                    "post_feedforward_layernorm": _rn((d,), 0.05),
                }
            )

        dflash_w_layers = []
        for _ in range(dflash_cfg.num_hidden_layers):
            dflash_w_layers.append(
                {
                    "input_layernorm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                    "q_proj": _rn((dflash_cfg.num_attention_heads * hd, d)),
                    "k_proj": _rn((dflash_cfg.num_key_value_heads * hd, d)),
                    "v_proj": _rn((dflash_cfg.num_key_value_heads * hd, d)),
                    "q_norm": jnp.ones((hd,), dtype=dtype) + _rn((hd,), 0.05),
                    "k_norm": jnp.ones((hd,), dtype=dtype) + _rn((hd,), 0.05),
                    "o_proj": _rn((d, dflash_cfg.num_attention_heads * hd)),
                    "post_attention_layernorm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                    "gate_proj": _rn((inter, d)),
                    "up_proj": _rn((inter, d)),
                    "down_proj": _rn((d, inter)),
                }
            )

        params = {
            "embed_tokens": _rn((vocab, d), 0.1),
            "layers": layers,
            "norm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
            "lm_head": _rn((vocab, d), 0.1),
            "dflash": {
                "fc": _rn((d, len(target_ids) * d)),
                "hidden_norm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
                "layers": dflash_w_layers,
                "norm": jnp.ones((d,), dtype=dtype) + _rn((d,), 0.05),
            },
        }
        return cfg, params
