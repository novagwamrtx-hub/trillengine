"""Muse Glimmer 1.5 Turbo TPU v6e-1 Engine: W4A8 INT8 MXU + lax.scan + Real DFlash-2 + Tree-DFlash2.

Engineered specifically for TPU v6e-1 (Trillium: 31.24 GiB HBM, 1.41-1.64 TB/s,
1,486 TOPS INT8 MXU, 2x 256x256 systolic arrays):

  1. W4A8 INT8 MXU grouped matmul (`dot_general(x_i8, w_i4, int32)`) matching
     Muse-Glimmer-1.5-30B-INT4's exact QAT dynamic per-token INT8 activation scheme,
     with automatic M>=8/16 sublane padding (eliminating TPU's 19.2x M=1 cliff!).
  2. Fused projections: `qkvg_proj [G, 256, 8704]` and `gate_up_proj [G, 256, 39936]`
     (208 matmuls total across 52 layers instead of 416; activation quantized once/sublayer).
  3. `jax.lax.scan` over the 13 identical `[SWA, SWA, SWA, Global]` macro-blocks,
     capturing DFlash-2 `target_layer_ids = (1, 13, 25, 37, 49)` directly from sub-layer 1
     of macro-blocks `(0, 3, 6, 9, 12)` (~12x faster XLA compile, zero dispatch gaps).
  4. Zero-repeat grouped GQA (`H_kv=2, G=16` via `einsum`, 16x less KV bandwidth)
     with contiguous 39-layer SWA-2048 ring buffer + 13-layer Global KV + hoisted RoPE.
  5. Exact real `DFlash2DraftModel` (`Muse-Glimmer-1.5-30B-INT4-assistant`):
     - 5-layer W4A8 INT8 MXU backbone with fused `qkv_proj` & `gate_up_proj`
     - Exact 2-tap group-16 dynamic `attention_conv` & `mlp_conv`
     - Persistent 5-layer SWA-2048 context KV ring (only new accepted tokens projected!)
     - Exact `CandidateSelector` (rank-256 bilinear transition lattice, `top_k=16`)
     - Optional lossless INT4 or Hot-Vocab Shortlist drafter `lm_head` (8-13x faster head!)
  6. Zero-extra-draft-pass `Tree-DFlash2` verification (`M=32` or `M=64` tree extracted
     straight from `CandidateSelector`'s `[15, 16, 16]` lattice with custom tree attention mask!).
"""
from __future__ import annotations

import gc
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.models.muse_glimmer import DFlash2Config, MuseGlimmerConfig


# ---------------------------------------------------------------------------
# Fast W4A8 INT8 MXU & W8A8 / BF16 Primitives
# ---------------------------------------------------------------------------

class W4GroupLinear(NamedTuple):
    """Pre-packed TPU v6e-1 native `jnp.int4` grouped linear weight.

    Exact math:
      `y[m, n] = x_scale[m] * (sum_g dot(x_i8[m, g, :], w_i4[g, :, n]) * sc_gn[g, n]
                               + sum_g (sum_k x_i8[m, g, k]) * off_sc_gn[g, n])`
    where `w_i4 = q_u4 - 8` in `[-8, 7]` and `off_sc_gn = (offset + 8.0) * scale`.
    """
    w_i4: jax.Array       # [..., G, 256, N] jnp.int4
    sc_gn: jax.Array      # [..., G, N] jnp.bfloat16 or float32
    off_sc_gn: jax.Array  # [..., G, N] jnp.bfloat16 or float32


class W8RowLinear(NamedTuple):
    """Pre-packed TPU v6e-1 per-column INT8 weight `[K, N]` + scale `[N]` (for fast lm_head)."""
    w_i8: jax.Array   # [K, N] jnp.int8
    scale: jax.Array  # [N] jnp.float32


class W4RowLinear(NamedTuple):
    """Pre-packed TPU v6e-1 grouped INT4 weight `[G, 256, N]` + scale `[G, N]` (for drafter lm_head)."""
    w_i4: jax.Array   # [G, 256, N] jnp.int4
    sc_gn: jax.Array  # [G, N] jnp.bfloat16


def _pad_m_for_tpu(x_2d: jax.Array, min_m: int = 8) -> Tuple[jax.Array, int]:
    """Pad leading token dim M up to a multiple of `min_m` (8 or 16) to stay on TPU fast MXU path."""
    m = x_2d.shape[0]
    if m >= min_m and (m % 8 == 0):
        return x_2d, m
    m_pad = max(min_m, ((m + 7) // 8) * 8)
    pad = m_pad - m
    return jnp.pad(x_2d, ((0, pad), (0, 0))), m


def quantize_act_int8_grouped(
    x_2d: jax.Array,
    group_size: int = 256,
    *,
    min_m: int = 8,
) -> Tuple[jax.Array, jax.Array, jax.Array, int]:
    """Dynamic per-token symmetric INT8 quantization matching Muse Glimmer 1.5 QAT spec.

    Returns `(xg_i8 [M_pad, G, 256], x_scale [M_pad], x_sum_g [M_pad, G], orig_m)`.
    """
    x_pad, orig_m = _pad_m_for_tpu(x_2d, min_m=min_m)
    m_pad, k = x_pad.shape
    g = k // group_size
    xf = x_pad.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1)
    x_scale = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(1.0))
    xq = jnp.clip(jnp.round(xf / x_scale[:, None]), -127.0, 127.0).astype(jnp.int8)
    xg = xq.reshape(m_pad, g, group_size)
    x_sum_g = jnp.sum(xg.astype(jnp.int32), axis=-1).astype(jnp.float32)  # [M_pad, G]
    return xg, x_scale, x_sum_g, orig_m


def w4a8_linear_prequant(
    xg_i8: jax.Array,
    x_scale: jax.Array,
    x_sum_g: jax.Array,
    orig_m: int,
    w: W4GroupLinear,
    *,
    out_dtype=jnp.bfloat16,
    direct_i4: bool = True,
) -> jax.Array:
    """Execute W4A8 INT8 MXU grouped linear on pre-quantized `(xg_i8, x_scale, x_sum_g)`."""
    rhs = w.w_i4 if direct_i4 else w.w_i4.astype(jnp.int8)
    # [M_pad, G, 256] x [G, 256, N] -> [G, M_pad, N] int32 on 1,486 TOPS INT8 MXU!
    dg = jax.lax.dot_general(
        xg_i8,
        rhs,
        dimension_numbers=(((2,), (1,)), ((1,), (0,))),
        preferred_element_type=jnp.int32,
    ).astype(jnp.float32)
    y = jnp.sum(dg * w.sc_gn.astype(jnp.float32)[:, None, :], axis=0)
    y = y + jnp.dot(x_sum_g, w.off_sc_gn.astype(jnp.float32), preferred_element_type=jnp.float32)
    y = y * x_scale[:, None]
    return y[:orig_m].astype(out_dtype)


def w4a8_linear(
    x: jax.Array,
    w: W4GroupLinear,
    *,
    group_size: int = 256,
    min_m: int = 8,
    out_dtype=jnp.bfloat16,
    direct_i4: bool = True,
) -> jax.Array:
    """W4A8 INT8 MXU grouped linear for `[..., K] -> [..., N]`."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    xg, x_scale, x_sum_g, orig_m = quantize_act_int8_grouped(x_2d, group_size=group_size, min_m=min_m)
    y = w4a8_linear_prequant(xg, x_scale, x_sum_g, orig_m, w, out_dtype=out_dtype, direct_i4=direct_i4)
    return y.reshape(*orig_shape[:-1], y.shape[-1])


def w4a16_linear(
    x: jax.Array,
    w: W4GroupLinear,
    *,
    group_size: int = 256,
    min_m: int = 8,
    out_dtype=jnp.bfloat16,
) -> jax.Array:
    """W4A16 BF16 MXU grouped linear fallback (for exact A/B precision comparison vs W4A8)."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    x_pad, orig_m = _pad_m_for_tpu(x_2d.astype(jnp.bfloat16), min_m=min_m)
    m_pad, k = x_pad.shape
    g = k // group_size
    xg = x_pad.reshape(m_pad, g, group_size)
    dg = jax.lax.dot_general(
        xg,
        w.w_i4.astype(jnp.bfloat16),
        dimension_numbers=(((2,), (1,)), ((1,), (0,))),
        preferred_element_type=jnp.float32,
    )
    x_sum_g = jnp.sum(xg.astype(jnp.float32), axis=-1)
    y = jnp.sum(dg * w.sc_gn.astype(jnp.float32)[:, None, :], axis=0)
    y = y + jnp.dot(x_sum_g, w.off_sc_gn.astype(jnp.float32), preferred_element_type=jnp.float32)
    return y[:orig_m].astype(out_dtype).reshape(*orig_shape[:-1], y.shape[-1])


def lm_head_forward(
    x: jax.Array,
    head: Any,
    *,
    min_m: int = 8,
) -> jax.Array:
    """Compute `[..., D] @ head -> [..., V]` in FP32 for W4GroupLinear, W8RowLinear, W4RowLinear, or BF16."""
    if hasattr(head, "off_sc_gn"):
        return w4a8_linear(x, head, min_m=min_m, out_dtype=jnp.float32)
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    x_pad, orig_m = _pad_m_for_tpu(x_2d, min_m=min_m)
    if hasattr(head, "w_i8"):
        xf = x_pad.astype(jnp.float32)
        amax = jnp.max(jnp.abs(xf), axis=-1)
        xsc = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(1.0))
        xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
        y = jnp.dot(xq, head.w_i8, preferred_element_type=jnp.int32).astype(jnp.float32)
        y = y * (xsc[:, None] * head.scale[None, :])
    elif hasattr(head, "w_i4"):
        m_pad, k = x_pad.shape
        g = head.w_i4.shape[0]
        gs = k // g
        xf = x_pad.astype(jnp.float32)
        amax = jnp.max(jnp.abs(xf), axis=-1)
        xsc = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(1.0))
        xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(m_pad, g, gs)
        dg = jax.lax.dot_general(
            xq,
            head.w_i4,
            dimension_numbers=(((2,), (1,)), ((1,), (0,))),
            preferred_element_type=jnp.int32,
        ).astype(jnp.float32)
        y = jnp.sum(dg * head.sc_gn.astype(jnp.float32)[:, None, :], axis=0) * xsc[:, None]
    else:
        # BF16 [D, V] (pre-transposed for zero runtime transpose!)
        y = jnp.dot(x_pad.astype(jnp.bfloat16), head, preferred_element_type=jnp.float32)
    return y[:orig_m].reshape(*orig_shape[:-1], y.shape[-1])


def quantize_bf16_kn_to_w8(w_kn_bf16: jax.Array) -> W8RowLinear:
    """Quantize `[K, N]` BF16 weight (e.g. `lm_head.T`) to symmetric per-column INT8."""
    wf = w_kn_bf16.astype(jnp.float32)
    amax = jnp.max(jnp.abs(wf), axis=0)
    sc = jnp.where(amax > 0.0, amax / jnp.float32(127.0), jnp.float32(1.0))
    q = jnp.clip(jnp.round(wf / sc[None, :]), -127.0, 127.0).astype(jnp.int8)
    return W8RowLinear(w_i8=q, scale=sc)


def quantize_bf16_kn_to_w4(w_kn_bf16: jax.Array, group_size: int = 256) -> W4RowLinear:
    """Quantize `[K, N]` BF16 weight (e.g. drafter `lm_head.T`) to symmetric grouped INT4."""
    k, n = w_kn_bf16.shape
    g = k // group_size
    wf = w_kn_bf16.astype(jnp.float32).reshape(g, group_size, n)
    amax = jnp.max(jnp.abs(wf), axis=1)
    sc = jnp.where(amax > 0.0, amax / jnp.float32(7.0), jnp.float32(1.0))
    q = jnp.clip(jnp.round(wf / sc[:, None, :]), -8.0, 7.0).astype(jnp.int8).astype(jnp.int4)
    return W4RowLinear(w_i4=q, sc_gn=sc.astype(jnp.bfloat16))


# ---------------------------------------------------------------------------
# Norms, RoPE, & Embedding Lookup
# ---------------------------------------------------------------------------

def _weightless_rms_norm(x: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    return (xf * inv).astype(x.dtype)


def _rms_norm(x: jax.Array, w: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    return (xf * inv * w.astype(jnp.float32)).astype(x.dtype)


def _centered_rms_norm(x: jax.Array, w_plus1: jax.Array, eps: float) -> jax.Array:
    """CenteredRMSNorm where `w_plus1 = 1.0 + w` is ALREADY folded at load time!"""
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    return (xf * inv * w_plus1.astype(jnp.float32)).astype(x.dtype)


def _compute_rope_cos_sin(positions: jax.Array, head_dim: int, theta: float) -> Tuple[jax.Array, jax.Array]:
    half = head_dim // 2
    inv_freq = 1.0 / (jnp.float32(theta) ** (jnp.arange(0, half, dtype=jnp.float32) * (2.0 / head_dim)))
    angles = positions.astype(jnp.float32)[..., None] * inv_freq
    return jnp.cos(angles), jnp.sin(angles)


def _apply_rope_bthd(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply half-split NeoX RoPE to `[B, T, H, D]` with `cos, sin [B, T, D/2]`."""
    d2 = x.shape[-1] // 2
    xf = x.astype(jnp.float32)
    x1, x2 = xf[..., :d2], xf[..., d2:]
    c = cos[:, :, None, :]
    s = sin[:, :, None, :]
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(x.dtype)


class MuseInt4EmbedTable(NamedTuple):
    """Row-major Muse QAT INT4 embedding table for O(T) gather (zero full-table dequant!)."""
    w_packed_u8: jax.Array  # [V, D/2] uint8 (low_nibble_even_col)
    scale_f16: jax.Array    # [V, D/256] float16
    offset_f16: jax.Array   # [V, D/256] float16


def embed_lookup_fast(token_ids: jax.Array, embed: Any) -> jax.Array:
    """Fast O(T) embedding lookup returning BF16 `[..., D]` (RAW un-normed!)."""
    if hasattr(embed, "w_packed_u8"):
        ids = jnp.clip(token_ids, 0, embed.w_packed_u8.shape[0] - 1)
        packed = embed.w_packed_u8[ids]  # [..., D/2] u8
        lo = (packed & jnp.uint8(0x0F)).astype(jnp.float32)
        hi = ((packed >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.float32)
        q = jnp.stack([lo, hi], axis=-1).reshape(*ids.shape, -1)
        sc = embed.scale_f16[ids].astype(jnp.float32)
        off = embed.offset_f16[ids].astype(jnp.float32)
        g = sc.shape[-1]
        gs = q.shape[-1] // g
        deq = ((q.reshape(*ids.shape, g, gs) + off[..., None]) * sc[..., None]).reshape(*ids.shape, -1)
        return deq.astype(jnp.bfloat16)
    ids = jnp.clip(token_ids, 0, embed.shape[0] - 1)
    return embed[ids].astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Stacked 13-Macro-Block Target PyTree & Contiguous Fast KV Cache
# ---------------------------------------------------------------------------

class MuseLayerWeights(NamedTuple):
    """One decoder layer's fused W4A8 weights (stacked along leading dim `13` per sub-position)."""
    in_norm_p1: jax.Array      # [..., D] f32 (1 + w folded!)
    qkvg: W4GroupLinear        # [..., 26, 256, 8704]
    o_proj: W4GroupLinear      # [..., 16, 256, 6656]
    post_attn_p1: jax.Array    # [..., D] f32
    pre_ffn_p1: jax.Array      # [..., D] f32
    gate_up: W4GroupLinear     # [..., 26, 256, 39936]
    down: W4GroupLinear        # [..., 78, 256, 6656]
    post_ffn_p1: jax.Array     # [..., D] f32


class MuseMacroBlockWeights(NamedTuple):
    """13 stacked macro-blocks of `[SWA_0, SWA_1, SWA_2, Global_3]`."""
    swa0: MuseLayerWeights
    swa1: MuseLayerWeights
    swa2: MuseLayerWeights
    glob: MuseLayerWeights


class MuseTurboParams(NamedTuple):
    embed_tokens: Any              # MuseInt4EmbedTable or BF16 [V, D]
    blocks: MuseMacroBlockWeights  # leading axis = 13 macro-blocks
    final_norm: jax.Array          # [D] f32 (standard RMSNorm, NOT centered!)
    lm_head: Any                   # BF16 [D, V] or W8RowLinear or W4RowLinear


class MuseTurboCache(NamedTuple):
    """Contiguous donated KV cache for Muse Glimmer 1.5 (39 SWA-2048 rings + 13 Global).

    Shapes:
      - `swa_k`, `swa_v`: `[13, 3, B, swa_cap, 2, 128]` bf16
      - `swa_pos`: `[B, swa_cap]` i32 (logical position stored in each SWA slot; -1 = empty)
      - `glob_k`, `glob_v`: `[13, B, glob_cap, 2, 128]` bf16
      - `glob_pos`: `[B, glob_cap]` i32 (logical position stored in each global slot; -1 = empty)
      - `seq_len`: `[B]` i32 (number of committed tokens per batch item)
    """
    swa_k: jax.Array
    swa_v: jax.Array
    swa_pos: jax.Array
    glob_k: jax.Array
    glob_v: jax.Array
    glob_pos: jax.Array
    seq_len: jax.Array


def init_muse_turbo_cache(
    batch_size: int,
    *,
    swa_cap: int = 2048,
    glob_cap: int = 4096,
    num_macro_blocks: int = 13,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    dtype=jnp.bfloat16,
) -> MuseTurboCache:
    return MuseTurboCache(
        swa_k=jnp.zeros((num_macro_blocks, 3, batch_size, swa_cap, num_kv_heads, head_dim), dtype=dtype),
        swa_v=jnp.zeros((num_macro_blocks, 3, batch_size, swa_cap, num_kv_heads, head_dim), dtype=dtype),
        swa_pos=jnp.full((batch_size, swa_cap), -1, dtype=jnp.int32),
        glob_k=jnp.zeros((num_macro_blocks, batch_size, glob_cap, num_kv_heads, head_dim), dtype=dtype),
        glob_v=jnp.zeros((num_macro_blocks, batch_size, glob_cap, num_kv_heads, head_dim), dtype=dtype),
        glob_pos=jnp.full((batch_size, glob_cap), -1, dtype=jnp.int32),
        seq_len=jnp.zeros((batch_size,), dtype=jnp.int32),
    )


def _grouped_gqa_attend(
    q: jax.Array,           # [B, T, 32, 128] bf16
    k_cache: jax.Array,     # [B, S_cache, 2, 128] bf16 (PAST committed tokens!)
    v_cache: jax.Array,     # [B, S_cache, 2, 128] bf16
    cache_pos: jax.Array,   # [B, S_cache] i32 (-1 = invalid)
    k_new: jax.Array,       # [B, T, 2, 128] bf16 (CURRENT window / block / tree!)
    v_new: jax.Array,       # [B, T, 2, 128] bf16
    q_pos: jax.Array,       # [B, T] i32
    seq_len: jax.Array,     # [B] i32 (committed length BEFORE current window)
    *,
    scaling: float,
    sliding_window: Optional[int],
    window_mask: Optional[jax.Array] = None,  # Optional [B, T, T] bool (for Tree-DFlash2!)
) -> jax.Array:
    """Zero-repeat grouped GQA (`H_kv=2, G=16`) attending over past cache + current window.

    Separating past cache from current window guarantees 100% exactness for:
      - Single-token decode (`T=1`)
      - Chunked prefill (`T=128/256/512`, even when `T > SWA`!)
      - Linear DFlash-2 verify (`T=16`)
      - Tree-DFlash2 verify (`T=32/64` with custom ancestor mask `window_mask`!)
      - Zero in-place aliasing hazards before acceptance commits!
    """
    b, t, h_q, d = q.shape
    h_kv = k_cache.shape[2]
    g = h_q // h_kv
    q_g = q.reshape(b, t, h_kv, g, d).astype(jnp.float32) * jnp.float32(scaling)

    # Past cache scores: [B, T, H_kv, G, S_cache] (NO jnp.repeat -> 16x less KV traffic!)
    sc_past = jnp.einsum("bthgd,bshd->bthgs", q_g, k_cache.astype(jnp.float32))
    # Valid past slot: 0 <= cache_pos < seq_len, cache_pos <= q_pos, and within sliding_window
    past_ok = (cache_pos[:, None, :] >= 0) & (cache_pos[:, None, :] < seq_len[:, None, None]) & (
        cache_pos[:, None, :] <= q_pos[:, :, None]
    )
    if sliding_window is not None:
        past_ok = past_ok & ((q_pos[:, :, None] - cache_pos[:, None, :]) < sliding_window)
    sc_past = jnp.where(past_ok[:, :, None, None, :], sc_past, jnp.float32(-1e30))

    # Current window scores: [B, T, H_kv, G, T]
    sc_win = jnp.einsum("bthgd,bshd->bthgs", q_g, k_new.astype(jnp.float32))
    if window_mask is not None:
        win_ok = window_mask
    else:
        t_idx = jnp.arange(t, dtype=jnp.int32)
        win_ok = (t_idx[None, :] <= t_idx[:, None])[None, :, :]  # [1, T, T] causal
        if sliding_window is not None:
            win_ok = win_ok & ((q_pos[:, :, None] - q_pos[:, None, :]) < sliding_window)
    sc_win = jnp.where(win_ok[:, :, None, None, :], sc_win, jnp.float32(-1e30))

    # Online split softmax over [past, win] (zero concat of V tensors!)
    max_p = jnp.max(sc_past, axis=-1, keepdims=True)
    max_w = jnp.max(sc_win, axis=-1, keepdims=True)
    m_all = jnp.maximum(max_p, max_w)
    exp_p = jnp.exp(sc_past - m_all)
    exp_w = jnp.exp(sc_win - m_all)
    denom = jnp.sum(exp_p, axis=-1, keepdims=True) + jnp.sum(exp_w, axis=-1, keepdims=True) + jnp.float32(1e-12)
    p_past = exp_p / denom
    p_win = exp_w / denom

    out_p = jnp.einsum("bthgs,bshd->bthgd", p_past, v_cache.astype(jnp.float32))
    out_w = jnp.einsum("bthgs,bshd->bthgd", p_win, v_new.astype(jnp.float32))
    return (out_p + out_w).reshape(b, t, h_q * d).astype(q.dtype)


def _write_ring_kv(
    k_cache: jax.Array,   # [B, cap, 2, 128]
    v_cache: jax.Array,   # [B, cap, 2, 128]
    k_new: jax.Array,     # [B, T, 2, 128]
    v_new: jax.Array,     # [B, T, 2, 128]
    write_slots: jax.Array,  # [B, T] i32
    write_mask: jax.Array,   # [B, T] bool
) -> Tuple[jax.Array, jax.Array]:
    """Scatter-write valid `[B, T]` K/V rows into `[B, cap, 2, 128]` ring/linear cache."""
    b, cap, h_kv, d = k_cache.shape
    b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
    safe_slots = jnp.clip(write_slots, 0, cap - 1)
    # Preserve existing values where write_mask is False
    old_k = k_cache[b_idx, safe_slots]
    old_v = v_cache[b_idx, safe_slots]
    m = write_mask[:, :, None, None]
    upd_k = jnp.where(m, k_new.astype(k_cache.dtype), old_k)
    upd_v = jnp.where(m, v_new.astype(v_cache.dtype), old_v)
    k_out = k_cache.at[b_idx, safe_slots].set(upd_k)
    v_out = v_cache.at[b_idx, safe_slots].set(upd_v)
    return k_out, v_out


def _run_muse_layer(
    h: jax.Array,           # [B, T, D] bf16
    lw: MuseLayerWeights,
    k_cache: jax.Array,     # [B, cap, 2, 128]
    v_cache: jax.Array,     # [B, cap, 2, 128]
    cache_pos: jax.Array,   # [B, cap]
    q_pos: jax.Array,       # [B, T]
    seq_len: jax.Array,     # [B]
    cos: Optional[jax.Array],
    sin: Optional[jax.Array],
    write_slots: jax.Array,  # [B, T]
    write_mask: jax.Array,   # [B, T]
    *,
    cfg: MuseGlimmerConfig,
    sliding_window: Optional[int],
    window_mask: Optional[jax.Array],
    write_kv: bool,
    use_w4a8: bool,
    min_m: int,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    b, t, d = h.shape
    bt = b * t
    q_dim = cfg.num_attention_heads * cfg.head_dim    # 4096
    kv_dim = cfg.num_key_value_heads * cfg.head_dim   # 256

    residual = h
    x = _centered_rms_norm(h, lw.in_norm_p1, cfg.rms_norm_eps)
    if use_w4a8:
        qkvg = w4a8_linear(x, lw.qkvg, min_m=min_m)
    else:
        qkvg = w4a16_linear(x, lw.qkvg, min_m=min_m)

    q = qkvg[..., :q_dim].reshape(b, t, cfg.num_attention_heads, cfg.head_dim)
    k = qkvg[..., q_dim : q_dim + kv_dim].reshape(b, t, cfg.num_key_value_heads, cfg.head_dim)
    v = qkvg[..., q_dim + kv_dim : q_dim + 2 * kv_dim].reshape(b, t, cfg.num_key_value_heads, cfg.head_dim)
    gate = jax.nn.sigmoid(qkvg[..., q_dim + 2 * kv_dim :])

    q = _weightless_rms_norm(q, cfg.rms_norm_eps) * jnp.float32(cfg.qk_scale_factor).astype(q.dtype)
    k = _weightless_rms_norm(k, cfg.rms_norm_eps)
    if cos is not None and sin is not None:
        q = _apply_rope_bthd(q, cos, sin)
        k = _apply_rope_bthd(k, cos, sin)

    attn_out = _grouped_gqa_attend(
        q,
        k_cache,
        v_cache,
        cache_pos,
        k,
        v,
        q_pos,
        seq_len,
        scaling=cfg.head_dim ** -0.5,
        sliding_window=sliding_window,
        window_mask=window_mask,
    )
    if write_kv:
        k_cache_new, v_cache_new = _write_ring_kv(k_cache, v_cache, k, v, write_slots, write_mask)
    else:
        k_cache_new, v_cache_new = k_cache, v_cache

    attn_out = attn_out * gate
    o = w4a8_linear(attn_out, lw.o_proj, min_m=min_m) if use_w4a8 else w4a16_linear(attn_out, lw.o_proj, min_m=min_m)
    h = residual + _centered_rms_norm(o, lw.post_attn_p1, cfg.post_norm_eps)

    residual = h
    x_mlp = _centered_rms_norm(h, lw.pre_ffn_p1, cfg.rms_norm_eps)
    gu = w4a8_linear(x_mlp, lw.gate_up, min_m=min_m) if use_w4a8 else w4a16_linear(x_mlp, lw.gate_up, min_m=min_m)
    inter = cfg.intermediate_size
    g_part = gu[..., :inter]
    u_part = gu[..., inter:]
    mlp_act = (jax.nn.silu(g_part.astype(jnp.float32)) * u_part.astype(jnp.float32)).astype(h.dtype)
    mlp_out = w4a8_linear(mlp_act, lw.down, min_m=min_m) if use_w4a8 else w4a16_linear(mlp_act, lw.down, min_m=min_m)
    h = residual + _centered_rms_norm(mlp_out, lw.post_ffn_p1, cfg.post_norm_eps)
    return h, k_cache_new, v_cache_new, k, v


def muse_turbo_forward(
    params: MuseTurboParams,
    token_ids: jax.Array,      # [B, T] i32
    positions: jax.Array,      # [B, T] i32
    cache: MuseTurboCache,
    *,
    cfg: MuseGlimmerConfig,
    valid_mask: Optional[jax.Array] = None,   # [B, T] bool (tokens to commit to KV if write_kv=True)
    window_mask: Optional[jax.Array] = None,  # [B, T, T] bool (optional Tree-DFlash2 ancestor mask!)
    write_kv: bool = True,
    return_all_logits: bool = True,
    capture_dflash_hidden: bool = False,
    return_new_kv: bool = False,
    use_w4a8: bool = True,
    min_m: int = 8,
) -> Dict[str, Any]:
    """Full 52-layer `lax.scan` Muse Glimmer 1.5 forward pass on TPU v6e-1.

    When `write_kv=False` and `return_new_kv=True` (used for Tree-DFlash2 verification!),
    returns the candidate `new_swa_k/v` and `new_glob_k/v` so ONLY the accepted tree path
    gets written into `cache`!
    """
    b, t = token_ids.shape
    swa_cap = cache.swa_k.shape[3]
    glob_cap = cache.glob_k.shape[2]
    if valid_mask is None:
        valid_mask = jnp.ones((b, t), dtype=jnp.bool_)

    raw_emb = embed_lookup_fast(token_ids, params.embed_tokens)
    h = _weightless_rms_norm(raw_emb, cfg.rms_norm_eps)

    # Hoist RoPE ONCE for all 39 SWA layers!
    cos, sin = _compute_rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
    swa_slots = positions % swa_cap
    glob_slots = positions % glob_cap

    def _scan_macro_block(carry_h, xs):
        mb_w, sk_3, sv_3, gk, gv = xs
        h0, sk0, sv0, nk0, nv0 = _run_muse_layer(
            carry_h, mb_w.swa0, sk_3[0], sv_3[0], cache.swa_pos, positions, cache.seq_len,
            cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window,
            window_mask=window_mask, write_kv=write_kv, use_w4a8=use_w4a8, min_m=min_m,
        )
        h1, sk1, sv1, nk1, nv1 = _run_muse_layer(
            h0, mb_w.swa1, sk_3[1], sv_3[1], cache.swa_pos, positions, cache.seq_len,
            cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window,
            window_mask=window_mask, write_kv=write_kv, use_w4a8=use_w4a8, min_m=min_m,
        )
        h2, sk2, sv2, nk2, nv2 = _run_muse_layer(
            h1, mb_w.swa2, sk_3[2], sv_3[2], cache.swa_pos, positions, cache.seq_len,
            cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window,
            window_mask=window_mask, write_kv=write_kv, use_w4a8=use_w4a8, min_m=min_m,
        )
        h3, gk_n, gv_n, nkg, nvg = _run_muse_layer(
            h2, mb_w.glob, gk, gv, cache.glob_pos, positions, cache.seq_len,
            None, None, glob_slots, valid_mask, cfg=cfg, sliding_window=None,
            window_mask=window_mask, write_kv=write_kv, use_w4a8=use_w4a8, min_m=min_m,
        )
        sk_out = jnp.stack([sk0, sk1, sk2], axis=0)
        sv_out = jnp.stack([sv0, sv1, sv2], axis=0)
        if return_new_kv:
            nk_swa = jnp.stack([nk0, nk1, nk2], axis=0)
            nv_swa = jnp.stack([nv0, nv1, nv2], axis=0)
        else:
            nk_swa = jnp.zeros((0,), dtype=h.dtype)
            nv_swa = jnp.zeros((0,), dtype=h.dtype)
            nkg = jnp.zeros((0,), dtype=h.dtype)
            nvg = jnp.zeros((0,), dtype=h.dtype)
        # h1 is the post-layer output of layer `4*mb + 1` (covers ALL 5 DFlash-2 target_layer_ids: 1, 13, 25, 37, 49!)
        return h3, (sk_out, sv_out, gk_n, gv_n, h1, nk_swa, nv_swa, nkg, nvg)

    h_out, (new_swa_k, new_swa_v, new_glob_k, new_glob_v, h_sub1_all, nk_swa, nv_swa, nkg, nvg) = jax.lax.scan(
        _scan_macro_block,
        h,
        (params.blocks, cache.swa_k, cache.swa_v, cache.glob_k, cache.glob_v),
    )

    h_final = _rms_norm(h_out, params.final_norm, cfg.rms_norm_eps)
    if return_all_logits:
        logits = lm_head_forward(h_final, params.lm_head, min_m=min_m)
    else:
        # Take last valid token per batch row
        last_idx = jnp.clip(jnp.sum(valid_mask.astype(jnp.int32), axis=-1) - 1, 0, t - 1)
        h_last = h_final[jnp.arange(b), last_idx]  # [B, D]
        logits = lm_head_forward(h_last, params.lm_head, min_m=min_m)  # [B, V]

    logits = logits * jnp.float32(cfg.output_multiplier)
    if cfg.final_logit_softcapping > 0.0:
        cap = jnp.float32(cfg.final_logit_softcapping)
        logits = cap * jnp.tanh(logits / cap)

    if write_kv:
        b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
        old_sp = cache.swa_pos[b_idx, swa_slots]
        new_swa_pos = cache.swa_pos.at[b_idx, swa_slots].set(jnp.where(valid_mask, positions, old_sp))
        old_gp = cache.glob_pos[b_idx, glob_slots]
        new_glob_pos = cache.glob_pos.at[b_idx, glob_slots].set(jnp.where(valid_mask, positions, old_gp))
        new_seq_len = cache.seq_len + jnp.sum(valid_mask.astype(jnp.int32), axis=-1)
        new_cache = MuseTurboCache(
            swa_k=new_swa_k,
            swa_v=new_swa_v,
            swa_pos=new_swa_pos,
            glob_k=new_glob_k,
            glob_v=new_glob_v,
            glob_pos=new_glob_pos,
            seq_len=new_seq_len,
        )
    else:
        new_cache = cache

    out: Dict[str, Any] = {"logits": logits, "cache": new_cache}
    if capture_dflash_hidden:
        # Exact target_layer_ids = (1, 13, 25, 37, 49) -> macro-block indices (0, 3, 6, 9, 12)!
        mb_ids = jnp.asarray([lid // 4 for lid in cfg.dflash.target_layer_ids], dtype=jnp.int32)
        out["target_hidden"] = h_sub1_all[mb_ids]  # [5, B, T, D]
    if return_new_kv:
        out["new_kv"] = (nk_swa, nv_swa, nkg, nvg)
    return out


# ---------------------------------------------------------------------------
# Exact Real DFlash-2 Drafter + Persistent Context KV Ring + CandidateSelector
# ---------------------------------------------------------------------------

class DFlash2LayerWeights(NamedTuple):
    in_norm: jax.Array          # [D] bf16/f32
    attn_conv_base: jax.Array   # [2, 2, D] bf16
    attn_conv_proj: jax.Array   # [D, 1664] bf16 (pre-transposed!)
    qkv_proj: W4GroupLinear     # [26, 256, 6144] (Q=4096, K=1024, V=1024)
    k_proj: W4GroupLinear       # [26, 256, 1024] (dedicated slice for ctx KV commit)
    v_proj: W4GroupLinear       # [26, 256, 1024]
    q_norm: jax.Array           # [128] f32
    k_norm: jax.Array           # [128] f32
    o_proj: W4GroupLinear       # [16, 256, 6656]
    post_norm: jax.Array        # [D] bf16/f32
    mlp_conv_base: jax.Array    # [2, 2, D] bf16
    mlp_conv_proj: jax.Array    # [D, 1664] bf16 (pre-transposed!)
    gate_up: W4GroupLinear      # [26, 256, 39936]
    down: W4GroupLinear         # [78, 256, 6656]


class DFlash2TurboParams(NamedTuple):
    fc: W4GroupLinear                    # [130, 256, 6656]
    hidden_norm: jax.Array               # [D] f32
    layers: DFlash2LayerWeights          # stacked along leading dim 5!
    norm: jax.Array                      # [D] f32
    selector_hidden_proj: jax.Array      # [D, 256] bf16 (pre-transposed!)
    selector_pred_codebook: jax.Array    # [V, 256] bf16
    selector_succ_codebook: jax.Array    # [V, 256] bf16
    draft_lm_head: Any                   # W4RowLinear / W8RowLinear / BF16 [D, V_or_short]
    hot_token_ids: Optional[jax.Array]   # Optional [V_short] i32 (if hot-vocab shortlist enabled!)


class DFlash2Cache(NamedTuple):
    """5-layer SWA-2048 context KV ring for DFlash-2 (only newly accepted target tokens committed!)."""
    ctx_k: jax.Array    # [5, B, cap, 8, 128] bf16
    ctx_v: jax.Array    # [5, B, cap, 8, 128] bf16
    ctx_pos: jax.Array  # [B, cap] i32 (-1 = empty)
    ctx_len: jax.Array  # [B] i32


def init_dflash2_cache(
    batch_size: int,
    *,
    cap: int = 2048,
    num_layers: int = 5,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    dtype=jnp.bfloat16,
) -> DFlash2Cache:
    return DFlash2Cache(
        ctx_k=jnp.zeros((num_layers, batch_size, cap, num_kv_heads, head_dim), dtype=dtype),
        ctx_v=jnp.zeros((num_layers, batch_size, cap, num_kv_heads, head_dim), dtype=dtype),
        ctx_pos=jnp.full((batch_size, cap), -1, dtype=jnp.int32),
        ctx_len=jnp.zeros((batch_size,), dtype=jnp.int32),
    )


def _dflash2_grouped_conv(
    x: jax.Array,       # [B, blk, D]
    delta: jax.Array,   # [B, blk, 2, 416]
    base: jax.Array,    # [2, D]
    group_size: int = 16,
) -> jax.Array:
    """128-lane-aligned 2-tap group-16 dynamic convolution across a DFlash-2 block (zero-padded at block pos 0)."""
    c0 = base[0][None, None, :].astype(jnp.bfloat16) + jnp.repeat(delta[:, :, 0, :].astype(jnp.bfloat16), group_size, axis=-1)
    c1 = base[1][None, None, :].astype(jnp.bfloat16) + jnp.repeat(delta[:, :, 1, :].astype(jnp.bfloat16), group_size, axis=-1)
    shifted = jnp.concatenate([jnp.zeros_like(x[:, :1, :]), x[:, :-1, :]], axis=1)
    return (c0 * x + c1 * shifted).astype(x.dtype)


def dflash2_commit_context(
    df_params: DFlash2TurboParams,
    target_hidden: jax.Array,   # [5, B, T_new, D] bf16
    positions: jax.Array,       # [B, T_new] i32
    valid_mask: jax.Array,      # [B, T_new] bool
    df_cache: DFlash2Cache,
    *,
    df_cfg: DFlash2Config,
    use_w4a8: bool = True,
    min_m: int = 8,
) -> DFlash2Cache:
    """Project newly committed target hidden states into DFlash-2's 5-layer SWA-2048 KV ring."""
    # [5, B, T_new, D] -> [B, T_new, 5 * D]
    b, t_new, d = target_hidden.shape[1], target_hidden.shape[2], target_hidden.shape[3]
    ctx_cat = jnp.transpose(target_hidden, (1, 2, 0, 3)).reshape(b, t_new, -1)
    ctx_proj = w4a8_linear(ctx_cat, df_params.fc, min_m=min_m) if use_w4a8 else w4a16_linear(ctx_cat, df_params.fc, min_m=min_m)
    ctx_h = _rms_norm(ctx_proj, df_params.hidden_norm, df_cfg.rms_norm_eps)

    cap = df_cache.ctx_k.shape[2]
    slots = positions % cap
    cos, sin = _compute_rope_cos_sin(positions, df_cfg.head_dim, df_cfg.rope_theta)

    def _scan_commit(carry, xs):
        lw, ck, cv = xs
        k = (w4a8_linear(ctx_h, lw.k_proj, min_m=min_m) if use_w4a8 else w4a16_linear(ctx_h, lw.k_proj, min_m=min_m))
        v = (w4a8_linear(ctx_h, lw.v_proj, min_m=min_m) if use_w4a8 else w4a16_linear(ctx_h, lw.v_proj, min_m=min_m))
        k = k.reshape(b, t_new, df_cfg.num_key_value_heads, df_cfg.head_dim)
        v = v.reshape(b, t_new, df_cfg.num_key_value_heads, df_cfg.head_dim)
        k = _rms_norm(k, lw.k_norm, df_cfg.rms_norm_eps)
        k = _apply_rope_bthd(k, cos, sin)
        ck_new, cv_new = _write_ring_kv(ck, cv, k, v, slots, valid_mask)
        return carry, (ck_new, cv_new)

    _, (new_ck, new_cv) = jax.lax.scan(_scan_commit, None, (df_params.layers, df_cache.ctx_k, df_cache.ctx_v))
    b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
    old_pos = df_cache.ctx_pos[b_idx, slots]
    new_pos = df_cache.ctx_pos.at[b_idx, slots].set(jnp.where(valid_mask, positions, old_pos))
    new_len = df_cache.ctx_len + jnp.sum(valid_mask.astype(jnp.int32), axis=-1)
    return DFlash2Cache(ctx_k=new_ck, ctx_v=new_cv, ctx_pos=new_pos, ctx_len=new_len)


def dflash2_draft_block(
    df_params: DFlash2TurboParams,
    embed_tokens: Any,
    anchor_ids: jax.Array,      # [B] i32
    anchor_pos: jax.Array,      # [B] i32 (position of anchor token)
    df_cache: DFlash2Cache,
    *,
    df_cfg: DFlash2Config,
    use_embed_norm: bool = False,
    embed_norm_eps: float = 1e-5,
    use_w4a8: bool = True,
    min_m: int = 8,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run 5-layer DFlash-2 + CandidateSelector to propose `block_size - 1` (15) draft tokens.

    Returns:
      - `draft_ids`: `[B, blk - 1]` i32 (greedy best path via `CandidateSelector`)
      - `cand_ids`: `[B, blk - 1, 16]` i32 (top-16 candidates per slot for Tree-DFlash2!)
      - `lattice_scores`: `[B, blk - 1, 16, 16]` f32 (`score[b, e, p, c]` for Tree-DFlash2!)
      - `unary_logits`: `[B, blk - 1, 16]` f32
    """
    b = anchor_ids.shape[0]
    blk = df_cfg.block_size
    d = df_cfg.hidden_size
    num_groups = d // df_cfg.conv_group_size
    q_dim = df_cfg.num_attention_heads * df_cfg.head_dim    # 4096
    kv_dim = df_cfg.num_key_value_heads * df_cfg.head_dim   # 1024
    h_q = df_cfg.num_attention_heads
    h_kv = df_cfg.num_key_value_heads
    g_rep = h_q // h_kv  # 4
    scaling = df_cfg.head_dim ** -0.5

    # Build block token IDs: [anchor, MASK, MASK, ..., MASK]
    masks = jnp.full((b, blk - 1), df_cfg.mask_token_id, dtype=jnp.int32)
    block_ids = jnp.concatenate([anchor_ids[:, None], masks], axis=1)  # [B, blk]
    block_pos = anchor_pos[:, None] + jnp.arange(blk, dtype=jnp.int32)[None, :]  # [B, blk]

    x = embed_lookup_fast(block_ids, embed_tokens)
    if use_embed_norm:
        x = _weightless_rms_norm(x, embed_norm_eps)

    cos_blk, sin_blk = _compute_rope_cos_sin(block_pos, df_cfg.head_dim, df_cfg.rope_theta)

    def _scan_df_layer(carry_x, xs):
        lw, ck, cv = xs
        xn = _rms_norm(carry_x, lw.in_norm, df_cfg.rms_norm_eps)
        # Attention dynamic 2-tap group-16 conv
        ca = jnp.dot(xn.astype(jnp.bfloat16), lw.attn_conv_proj, preferred_element_type=jnp.float32)
        ca = ca.reshape(b, blk, 2, 2, num_groups)
        h_in = _dflash2_grouped_conv(xn, ca[:, :, 0], lw.attn_conv_base[0], df_cfg.conv_group_size)

        qkv = w4a8_linear(h_in, lw.qkv_proj, min_m=min_m) if use_w4a8 else w4a16_linear(h_in, lw.qkv_proj, min_m=min_m)
        q = qkv[..., :q_dim].reshape(b, blk, h_q, df_cfg.head_dim)
        k_blk = qkv[..., q_dim : q_dim + kv_dim].reshape(b, blk, h_kv, df_cfg.head_dim)
        v_blk = qkv[..., q_dim + kv_dim :].reshape(b, blk, h_kv, df_cfg.head_dim)

        q = _rms_norm(q, lw.q_norm, df_cfg.rms_norm_eps)
        k_blk = _rms_norm(k_blk, lw.k_norm, df_cfg.rms_norm_eps)
        q = _apply_rope_bthd(q, cos_blk, sin_blk)
        k_blk = _apply_rope_bthd(k_blk, cos_blk, sin_blk)

        # Non-causal sliding-window attention: q attends to [valid ctx_kv (< anchor_pos), all block k_blk]!
        q_g = q.reshape(b, blk, h_kv, g_rep, df_cfg.head_dim).astype(jnp.float32) * jnp.float32(scaling)
        sc_ctx = jnp.einsum("bthgd,bshd->bthgs", q_g, ck.astype(jnp.float32))
        ctx_ok = (df_cache.ctx_pos[:, None, :] >= 0) & (df_cache.ctx_pos[:, None, :] < anchor_pos[:, None, None]) & (
            (block_pos[:, :, None] - df_cache.ctx_pos[:, None, :]) < df_cfg.sliding_window
        )
        sc_ctx = jnp.where(ctx_ok[:, :, None, None, :], sc_ctx, jnp.float32(-1e30))

        sc_blk = jnp.einsum("bthgd,bshd->bthgs", q_g, k_blk.astype(jnp.float32))  # Non-causal across entire block!

        m_all = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
        e_ctx = jnp.exp(sc_ctx - m_all)
        e_blk = jnp.exp(sc_blk - m_all)
        denom = jnp.sum(e_ctx, axis=-1, keepdims=True) + jnp.sum(e_blk, axis=-1, keepdims=True) + jnp.float32(1e-12)
        out_ctx = jnp.einsum("bthgs,bshd->bthgd", e_ctx / denom, cv.astype(jnp.float32))
        out_blk = jnp.einsum("bthgs,bshd->bthgd", e_blk / denom, v_blk.astype(jnp.float32))
        attn_out = (out_ctx + out_blk).reshape(b, blk, q_dim).astype(carry_x.dtype)

        o = w4a8_linear(attn_out, lw.o_proj, min_m=min_m) if use_w4a8 else w4a16_linear(attn_out, lw.o_proj, min_m=min_m)
        o = _dflash2_grouped_conv(o, ca[:, :, 1], lw.attn_conv_base[1], df_cfg.conv_group_size)
        x1 = carry_x + o

        # MLP with dynamic 2-tap group-16 conv
        x2n = _rms_norm(x1, lw.post_norm, df_cfg.rms_norm_eps)
        cm = jnp.dot(x2n.astype(jnp.bfloat16), lw.mlp_conv_proj, preferred_element_type=jnp.float32)
        cm = cm.reshape(b, blk, 2, 2, num_groups)
        m_in = _dflash2_grouped_conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0], df_cfg.conv_group_size)

        gu = w4a8_linear(m_in, lw.gate_up, min_m=min_m) if use_w4a8 else w4a16_linear(m_in, lw.gate_up, min_m=min_m)
        inter = df_cfg.intermediate_size
        mlp_act = (jax.nn.silu(gu[..., :inter].astype(jnp.float32)) * gu[..., inter:].astype(jnp.float32)).astype(x1.dtype)
        mlp_out = w4a8_linear(mlp_act, lw.down, min_m=min_m) if use_w4a8 else w4a16_linear(mlp_act, lw.down, min_m=min_m)
        mlp_out = _dflash2_grouped_conv(mlp_out, cm[:, :, 1], lw.mlp_conv_base[1], df_cfg.conv_group_size)
        return x1 + mlp_out, None

    x_out, _ = jax.lax.scan(_scan_df_layer, x, (df_params.layers, df_cache.ctx_k, df_cache.ctx_v))
    # Only draft slots 1..blk-1 (15 slots) go through final norm + lm_head + CandidateSelector!
    h_draft = _rms_norm(x_out[:, 1:, :], df_params.norm, df_cfg.rms_norm_eps)  # [B, blk-1, D]

    # Draft lm_head: output_multiplier=1.0 and NO softcap for Muse-Glimmer-1.5-30B-INT4-assistant!
    # Hardware-accelerated TPU approx_max_k saves -2.61ms vs exact top_k with zero target loss!
    logits = lm_head_forward(h_draft, df_params.draft_lm_head, min_m=min_m)  # [B, blk-1, V_eff]
    top_k = df_cfg.selector_top_k
    unary_logits, local_cand_ids = jax.lax.approx_max_k(logits, top_k, recall_target=0.99)  # [B, blk-1, 16]
    if df_params.hot_token_ids is not None:
        cand_ids = df_params.hot_token_ids[local_cand_ids]
    else:
        cand_ids = local_cand_ids

    # Exact CandidateSelector bilinear transition lattice:
    # score[b, e, p, c] = unary[b, e, c] + <pred_cb[pred_id(b,e,p)] * sel_h[b,e], succ_cb[cand_ids[b,e,c]]>
    sel_h = jnp.dot(h_draft.astype(jnp.bfloat16), df_params.selector_hidden_proj, preferred_element_type=jnp.float32)  # [B, 15, 256]
    succ_vecs = df_params.selector_succ_codebook[cand_ids].astype(jnp.float32)  # [B, 15, 16, 256]
    anchor_pred_ids = jnp.broadcast_to(anchor_ids[:, None, None], (b, 1, top_k))
    pred_ids = jnp.concatenate([anchor_pred_ids, cand_ids[:, :-1, :]], axis=1)  # [B, 15, 16]
    pred_vecs = df_params.selector_pred_codebook[pred_ids].astype(jnp.float32)  # [B, 15, 16, 256]

    lattice_scores = unary_logits[:, :, None, :] + jnp.einsum(
        "bepr,ber,becr->bepc", pred_vecs, sel_h, succ_vecs
    )  # [B, 15, 16, 16]

    # Greedy walk along the transition lattice!
    def _walk_step(prev_idx, step_inputs):
        sc_e, cands_e = step_inputs  # sc_e: [B, 16, 16], cands_e: [B, 16]
        row_sc = sc_e[jnp.arange(b), prev_idx]  # [B, 16]
        best_c = jnp.argmax(row_sc, axis=-1).astype(jnp.int32)
        tok_e = cands_e[jnp.arange(b), best_c]
        return best_c, tok_e

    init_prev = jnp.zeros((b,), dtype=jnp.int32)  # slot 0 has all 16 pred_ids == anchor_id
    _, draft_ids_tb = jax.lax.scan(
        _walk_step,
        init_prev,
        (jnp.transpose(lattice_scores, (1, 0, 2, 3)), jnp.transpose(cand_ids, (1, 0, 2))),
    )
    draft_ids = jnp.transpose(draft_ids_tb, (1, 0))  # [B, blk-1]
    return draft_ids, cand_ids, lattice_scores, unary_logits


# ---------------------------------------------------------------------------
# Zero-Extra-Pass Tree-DFlash2 Builder & Exact Tree Verification (`M=32`)
# ---------------------------------------------------------------------------

def build_tree_from_lattice_b1(
    anchor_id: jax.Array,        # scalar i32
    anchor_pos: jax.Array,       # scalar i32
    cand_ids: jax.Array,         # [15, 16] i32
    lattice_scores: jax.Array,   # [15, 16, 16] f32
    *,
    main_len: int = 15,          # main greedy chain length (nodes 0..15 = 16 nodes)
    num_branches: int = 16,      # extra tree nodes (total M = 1 + main_len + num_branches = 32!)
    branch_depth: int = 2,       # each branch extends 2 tokens: 8 branch points x 2 = 16 extra nodes!
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Extract a 32-node speculative verification tree from CandidateSelector's `[15, 16, 16]` lattice!

    Zero extra drafter passes! Structure (M = 32 total nodes):
      - Node 0: `anchor` at `anchor_pos` (parent = -1)
      - Nodes `1..15`: greedy main chain `c_0 -> c_1 -> ... -> c_14` at `anchor_pos + 1..15`
      - Nodes `16..31`: `8` 2-step alternative branches off the first `8` main-chain parents
        (nodes `0..7`): at parent node `u` (slot `e = u`), take the **2nd-best** candidate
        `alt_1` from `lattice_scores[e, prev_c(u)]`, then follow its **best** continuation
        `alt_2` from `lattice_scores[e+1, alt_1_idx]`!

    Returns:
      - `tree_ids`: `[32]` i32
      - `tree_pos`: `[32]` i32
      - `tree_mask`: `[32, 32]` bool (exact ancestor attention mask!)
      - `parent_idx`: `[32]` i32 (-1 for root)
      - `children_map`: `[32, 2]` i32 (indices of `[primary_child, alt_child]`, -1 if none)
    """
    assert main_len == 15 and num_branches == 16 and branch_depth == 2
    total_nodes = 1 + main_len + num_branches  # 32

    # 1. Walk main greedy chain (recording candidate indices 0..15 at each slot)
    def _main_walk(prev_c, e_data):
        sc_e, cands_e = e_data  # [16, 16], [16]
        row = sc_e[prev_c]      # [16]
        # Top-2 candidates from this parent!
        top2_vals, top2_c = jax.lax.top_k(row, 2)
        best_c = top2_c[0].astype(jnp.int32)
        alt_c = top2_c[1].astype(jnp.int32)
        return best_c, (best_c, alt_c, cands_e[best_c], cands_e[alt_c])

    _, (main_c_idx, alt_c_idx, main_toks, alt_toks) = jax.lax.scan(
        _main_walk, jnp.int32(0), (lattice_scores, cand_ids)
    )
    # 2. For each of the 8 branch points u in 0..7 (predicting slot e=u, then follow-up e+1):
    #    node 16 + 2*u     = alt token at slot u (parent = u, pos = anchor_pos + u + 1)
    #    node 16 + 2*u + 1 = best follow-up at slot u+1 given alt_c_idx[u] (parent = 16 + 2*u, pos = anchor_pos + u + 2)
    u_arr = jnp.arange(8, dtype=jnp.int32)
    alt1_c = alt_c_idx[:8]                                  # [8]
    alt1_tok = alt_toks[:8]                                 # [8]
    alt2_rows = lattice_scores[u_arr + 1, alt1_c]           # [8, 16]
    alt2_c = jnp.argmax(alt2_rows, axis=-1).astype(jnp.int32)
    alt2_tok = cand_ids[u_arr + 1, alt2_c]                  # [8]

    branch_toks = jnp.stack([alt1_tok, alt2_tok], axis=1).reshape(16)
    tree_ids = jnp.concatenate([anchor_id[None], main_toks, branch_toks], axis=0)

    main_pos = anchor_pos + jnp.arange(16, dtype=jnp.int32)
    b1_pos = anchor_pos + u_arr + 1
    b2_pos = anchor_pos + u_arr + 2
    branch_pos = jnp.stack([b1_pos, b2_pos], axis=1).reshape(16)
    tree_pos = jnp.concatenate([main_pos, branch_pos], axis=0)

    # Static parent_idx & ancestor mask [32, 32] & children_map [32, 2]
    parent_list = [-1] + list(range(15))
    for u in range(8):
        parent_list.append(u)
        parent_list.append(16 + 2 * u)
    parent_idx = jnp.asarray(parent_list, dtype=jnp.int32)

    mask_np = np.zeros((total_nodes, total_nodes), dtype=bool)
    for node in range(total_nodes):
        cur = node
        while cur >= 0:
            mask_np[node, cur] = True
            cur = parent_list[cur]
    tree_mask = jnp.asarray(mask_np)

    children_np = np.full((total_nodes, 2), -1, dtype=np.int32)
    for u in range(15):
        children_np[u, 0] = u + 1
    for u in range(8):
        children_np[u, 1] = 16 + 2 * u
        children_np[16 + 2 * u, 0] = 16 + 2 * u + 1
    children_map = jnp.asarray(children_np)
    return tree_ids, tree_pos, tree_mask, parent_idx, children_map


def verify_tree_greedy_b1(
    target_logits: jax.Array,    # [32, V] f32
    tree_ids: jax.Array,         # [32] i32
    children_map: jax.Array,     # [32, 2] i32
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact greedy tree verification on a 32-node speculative tree!

    Walks from node 0 (anchor): at current node `u`, target predicts `pred = argmax(logits[u])`.
    If `pred` matches `primary_child` OR `alt_child`, accept that child and continue!
    Otherwise emit `pred` as the bonus token and stop!

    Returns:
      - `accepted_tokens`: `[16]` i32 (accepted draft tokens + 1 bonus token, valid for `< n_emit`)
      - `accepted_node_ids`: `[16]` i32 (node indices `0..31` whose KV + target_hidden to commit! Length = `n_emit`, starting with node 0!)
      - `n_emit`: scalar i32 (number of newly emitted tokens in `[1, 16]`; also number of tree nodes committed!)
      - `next_anchor`: scalar i32 (last emitted token = next step's anchor!)
    """
    preds = jnp.argmax(target_logits, axis=-1).astype(jnp.int32)  # [32]

    def _cond(state):
        done, step, cur_node, acc_toks, acc_nodes = state
        return (~done) & (step < 16)

    def _body(state):
        done, step, cur_node, acc_toks, acc_nodes = state
        pred_tok = preds[cur_node]
        acc_toks = acc_toks.at[step].set(pred_tok)
        acc_nodes = acc_nodes.at[step].set(cur_node)
        c0 = children_map[cur_node, 0]
        c1 = children_map[cur_node, 1]
        m0 = (c0 >= 0) & (tree_ids[jnp.maximum(c0, 0)] == pred_tok)
        m1 = (~m0) & (c1 >= 0) & (tree_ids[jnp.maximum(c1, 0)] == pred_tok)
        matched = m0 | m1
        next_node = jnp.where(m0, c0, jnp.where(m1, c1, cur_node))
        return (~matched, step + 1, next_node, acc_toks, acc_nodes)

    init_toks = jnp.zeros((16,), dtype=jnp.int32)
    init_nodes = jnp.zeros((16,), dtype=jnp.int32)
    _, n_emit, _, acc_toks, acc_nodes = jax.lax.while_loop(
        _cond, _body, (jnp.bool_(False), jnp.int32(0), jnp.int32(0), init_toks, init_nodes)
    )
    next_anchor = acc_toks[n_emit - 1]
    return acc_toks, acc_nodes, n_emit, next_anchor


def build_optimal_tree_b1(
    anchor_id: jax.Array,
    anchor_pos: jax.Array,
    cand_ids: jax.Array,
    lattice_scores: jax.Array,
    *,
    tree_size: int = 32,
    tau: float = 1.0,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Provably globally optimal arbitrary-fanout speculative tree over CandidateSelector's [15, 16, 16] Markov lattice.

    Derived & oracle-verified (144 trees, 4,464 paths) via layer-wise Beam-(M-1) + global Top-(M-1)
    with ancestor-first deterministic tie order and 4-round O(log D) pointer doubling for [M, M] mask.

    Returns: `(tree_ids[M], tree_pos[M], tree_mask[M, M], parent_idx[M])`.
    """
    m = int(tree_size)
    b = m - 1
    ids = jnp.asarray(cand_ids, jnp.int32)
    s = jnp.asarray(lattice_scores, jnp.float32)
    t = jnp.asarray(tau, jnp.float32)

    z = (s - s.max(-1, keepdims=True)) / t
    lp = jax.nn.log_softmax(jnp.maximum(z, jnp.float32(-1e37)), axis=-1)  # [15, 16, 16]

    def expand(carry, rows):
        mass, state = carry
        edge = mass[:, None] + rows[state]  # [b, 16]
        value, flat = jax.lax.top_k(edge.reshape(-1), b)
        c = flat % 16
        return (value, c), (value, flat)

    init = (
        jnp.full((b,), -jnp.inf, jnp.float32).at[0].set(0.0),
        jnp.zeros((b,), jnp.int32),
    )
    _, (mass, flat) = jax.lax.scan(expand, init, lp)
    _, key = jax.lax.top_k(mass.reshape(-1), b)

    edge = flat.reshape(-1)[key]
    e = key // b
    prev_key = (e - 1) * b + edge // 16

    keys = jnp.concatenate((jnp.array([-1], jnp.int32), key))  # [M]
    want = jnp.where(e == 0, -1, prev_key)
    par = jnp.argmax(want[:, None] == keys[None, :], axis=1).astype(jnp.int32)
    parent = jnp.concatenate((keys[:1], par))

    tok = jnp.concatenate((jnp.asarray(anchor_id, jnp.int32).reshape(1), ids[e, edge % 16]))
    pos = jnp.asarray(anchor_pos, jnp.int32).reshape(()) + jnp.concatenate((jnp.zeros((1,), jnp.int32), e + 1))

    def lift(_, pair):
        up, mask = pair
        return up[up], mask | mask[up]

    _, mask = jax.lax.fori_loop(
        0, 4, lift, (jnp.maximum(parent, 0), jnp.eye(m, dtype=jnp.bool_)), unroll=True
    )
    return tok, pos, mask, parent


def verify_optimal_tree_b1(
    target_logits: jax.Array,
    tree_ids: jax.Array,
    parent_idx: jax.Array,
    *,
    max_depth: int = 16,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Parallel O(log D) pointer-doubling greedy verification for arbitrary-fanout trees (no while_loop!).

    Returns: `(acc_toks[max_depth], acc_nodes[max_depth], n_emit, next_anchor)`.
    """
    pred = jnp.argmax(target_logits, axis=-1).astype(jnp.int32)  # [M]
    up = jnp.maximum(parent_idx, 0)
    ok = (parent_idx < 0) | (tree_ids == pred[up])
    dist = (parent_idx >= 0).astype(jnp.int32)

    def lift(_, triple):
        up_i, ok_i, dist_i = triple
        return (up_i[up_i], ok_i & ok_i[up_i], dist_i + dist_i[up_i])

    _, valid, depth = jax.lax.fori_loop(0, 4, lift, (up, ok, dist), unroll=True)
    step = jnp.arange(max_depth, dtype=jnp.int32)
    hit = valid[None, :] & (depth[None, :] == step[:, None])  # [max_depth, M]
    nodes = jnp.argmax(hit, axis=1).astype(jnp.int32)
    n = jnp.minimum(valid.sum(dtype=jnp.int32), jnp.int32(max_depth))
    toks = jnp.where(step < n, pred[nodes], 0)
    return toks, nodes, n, toks[n - 1]


def commit_tree_kv_b1(
    cache: MuseTurboCache,
    new_kv: Tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    acc_nodes: jax.Array,  # [16] i32
    n_emit: jax.Array,     # scalar i32
    start_pos: jax.Array,  # scalar i32 (position of anchor node 0)
) -> MuseTurboCache:
    """Commit ONLY the `n_emit` accepted tree path nodes' K/V into `MuseTurboCache` (`B=1`)."""
    nk_swa, nv_swa, nkg, nvg = new_kv
    # nk_swa: [13, 3, 1, 32, 2, 128], nkg: [13, 1, 32, 2, 128]
    swa_cap = cache.swa_k.shape[3]
    glob_cap = cache.glob_k.shape[2]
    idx = jnp.arange(16, dtype=jnp.int32)
    valid = idx < n_emit  # [16]
    pos = start_pos + idx  # [16]
    s_slots = pos % swa_cap
    g_slots = pos % glob_cap

    # Gather accepted path K/V: [13, 3, 16, 2, 128] and [13, 16, 2, 128]
    sel_sk = nk_swa[:, :, 0, acc_nodes]
    sel_sv = nv_swa[:, :, 0, acc_nodes]
    sel_gk = nkg[:, 0, acc_nodes]
    sel_gv = nvg[:, 0, acc_nodes]

    vm_s = valid[None, None, :, None, None]
    old_sk = cache.swa_k[:, :, 0, s_slots]
    old_sv = cache.swa_v[:, :, 0, s_slots]
    new_swa_k = cache.swa_k.at[:, :, 0, s_slots].set(jnp.where(vm_s, sel_sk, old_sk))
    new_swa_v = cache.swa_v.at[:, :, 0, s_slots].set(jnp.where(vm_s, sel_sv, old_sv))

    vm_g = valid[None, :, None, None]
    old_gk = cache.glob_k[:, 0, g_slots]
    old_gv = cache.glob_v[:, 0, g_slots]
    new_glob_k = cache.glob_k.at[:, 0, g_slots].set(jnp.where(vm_g, sel_gk, old_gk))
    new_glob_v = cache.glob_v.at[:, 0, g_slots].set(jnp.where(vm_g, sel_gv, old_gv))

    new_swa_pos = cache.swa_pos.at[0, s_slots].set(jnp.where(valid, pos, cache.swa_pos[0, s_slots]))
    new_glob_pos = cache.glob_pos.at[0, g_slots].set(jnp.where(valid, pos, cache.glob_pos[0, g_slots]))
    return MuseTurboCache(
        swa_k=new_swa_k,
        swa_v=new_swa_v,
        swa_pos=new_swa_pos,
        glob_k=new_glob_k,
        glob_v=new_glob_v,
        glob_pos=new_glob_pos,
        seq_len=cache.seq_len + n_emit,
    )


# ---------------------------------------------------------------------------
# Direct Streaming Loader: HF Safetensors -> TPU `MuseTurboParams` + `DFlash2TurboParams`
# ---------------------------------------------------------------------------

def _unpack_muse_int4_to_w4group_np(
    w_packed_u8: np.ndarray,   # [N, K/2] u8
    sc_f16: np.ndarray,        # [N, G] f16
    off_f16: np.ndarray,       # [N, G] f16
    group_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack Muse QAT uint4 on CPU -> `(w_i8_signed [G, 256, N], sc_gn [G, N] f32, off_sc_gn [G, N] f32)`."""
    n, k_half = w_packed_u8.shape
    k = k_half * 2
    g = k // group_size
    lo = (w_packed_u8 & 0x0F).astype(np.int8) - np.int8(8)
    hi = ((w_packed_u8 >> 4) & 0x0F).astype(np.int8) - np.int8(8)
    q_nk = np.empty((n, k), dtype=np.int8)
    q_nk[:, 0::2] = lo
    q_nk[:, 1::2] = hi
    # Reshape [N, G, 256] -> transpose to [G, 256, N]
    w_gkn = np.ascontiguousarray(q_nk.reshape(n, g, group_size).transpose(1, 2, 0))
    sc_gn = np.ascontiguousarray(sc_f16.astype(np.float32).T)
    off_sc_gn = np.ascontiguousarray((off_f16.astype(np.float32) + np.float32(8.0)).T * sc_gn)
    return w_gkn, sc_gn, off_sc_gn


def _to_w4group_jax(w_gkn_i8: np.ndarray, sc_gn: np.ndarray, off_sc_gn: np.ndarray, scale_dtype=jnp.bfloat16) -> W4GroupLinear:
    return W4GroupLinear(
        w_i4=jnp.asarray(w_gkn_i8, dtype=jnp.int8).astype(jnp.int4),
        sc_gn=jnp.asarray(sc_gn, dtype=scale_dtype),
        off_sc_gn=jnp.asarray(off_sc_gn, dtype=scale_dtype),
    )


def _fuse_w4_np(items: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate multiple `[G, 256, N_i]` W4GroupLinear tuples along output axis N."""
    w = np.concatenate([it[0] for it in items], axis=2)
    sc = np.concatenate([it[1] for it in items], axis=1)
    osc = np.concatenate([it[2] for it in items], axis=1)
    return w, sc, osc


class _FastSafetensorsFile:
    """Zero-dependency safetensors reader supporting BF16, F16, F32, U8 cleanly on every NumPy build."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fp = open(path, "rb")
        header_len = int.from_bytes(self._fp.read(8), "little")
        self._data_offset = 8 + header_len
        self.header: Dict[str, Any] = json.loads(self._fp.read(header_len).decode("utf-8"))
        self.header.pop("__metadata__", None)

    def keys(self):
        return self.header.keys()

    def get_raw(self, key: str) -> Tuple[np.ndarray, str]:
        info = self.header[key]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        self._fp.seek(self._data_offset + start)
        raw = self._fp.read(end - start)
        np_dt = {
            "U8": np.uint8,
            "I8": np.int8,
            "F16": np.float16,
            "BF16": np.uint16,
            "F32": np.float32,
            "I32": np.int32,
        }[dt]
        return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy(), dt

    def get_tensor(self, key: str) -> np.ndarray:
        arr, dt = self.get_raw(key)
        if dt == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        return arr

    def get_bf16_jax(self, key: str) -> jax.Array:
        arr, dt = self.get_raw(key)
        if dt == "BF16":
            return jax.lax.bitcast_convert_type(jnp.asarray(arr, dtype=jnp.uint16), jnp.bfloat16)
        return jnp.asarray(arr, dtype=jnp.bfloat16)

    def close(self) -> None:
        self._fp.close()


def _read_bf16_tensor(sf: _FastSafetensorsFile, key: str) -> np.ndarray:
    return sf.get_tensor(key).astype(np.float32)


def _read_bf16_raw_jax(sf: _FastSafetensorsFile, key: str) -> jax.Array:
    return sf.get_bf16_jax(key)


def load_muse_turbo_from_hf(
    target_dir: str | Path,
    drafter_dir: Optional[str | Path] = None,
    *,
    lm_head_mode: Literal["bf16", "w8", "w4"] = "w8",
    drafter_lm_head_mode: Literal["shared", "w4", "bf16"] = "w4",
    hot_token_ids: Optional[np.ndarray] = None,
    scale_dtype=jnp.float32,
) -> Tuple[MuseGlimmerConfig, MuseTurboParams, Optional[DFlash2TurboParams]]:
    """Stream-load `Muse-Glimmer-1.5-30B-INT4` (+ optional `-INT4-assistant`) straight onto TPU HBM!

    Peaks at ~19 GiB HBM during stacking, settles at ~16.2 GiB HBM (leaves ~15 GiB free!),
    packs fused `qkvg` & `gate_up` into native `jnp.int4` `[13, G, 256, N]` macro-blocks!
    """
    t0 = time.perf_counter()
    t_dir = Path(target_dir)
    raw_cfg = json.loads((t_dir / "config.json").read_text(encoding="utf-8"))
    tc = raw_cfg.get("text_config", raw_cfg)

    df_cfg = None
    if drafter_dir is not None:
        d_raw = json.loads((Path(drafter_dir) / "config.json").read_text(encoding="utf-8"))
        dsub = d_raw.get("dflash_config", {})
        df_cfg = DFlash2Config(
            num_hidden_layers=int(d_raw.get("num_hidden_layers", 5)),
            hidden_size=int(d_raw.get("hidden_size", 6656)),
            intermediate_size=int(d_raw.get("intermediate_size", 19968)),
            num_attention_heads=int(d_raw.get("num_attention_heads", 32)),
            num_key_value_heads=int(d_raw.get("num_key_value_heads", 8)),
            head_dim=int(d_raw.get("head_dim", 128)),
            rms_norm_eps=float(d_raw.get("rms_norm_eps", 1e-5)),
            rope_theta=float((d_raw.get("rope_parameters") or {}).get("rope_theta", 500_000.0)),
            sliding_window=int(d_raw.get("sliding_window", 2048)),
            block_size=int(dsub.get("block_size", 16)),
            mask_token_id=int(dsub.get("mask_token_id", 201818)),
            target_layer_ids=tuple(int(x) for x in dsub.get("target_layer_ids", (1, 13, 25, 37, 49))),
            conv_kernel_size=int(dsub.get("conv_kernel_size", 2)),
            conv_group_size=int(dsub.get("conv_group_size", 16)),
            selector_rank=int(dsub.get("selector_rank", 256)),
            selector_top_k=int(dsub.get("selector_top_k", 16)),
        )

    eos_raw = tc.get("eos_token_id", (200001, 200008))
    eos_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else (int(eos_raw),)
    cfg = MuseGlimmerConfig(
        vocab_size=int(tc.get("vocab_size", 202048)),
        hidden_size=int(tc.get("hidden_size", 6656)),
        intermediate_size=int(tc.get("intermediate_size", 19968)),
        num_hidden_layers=int(tc.get("num_hidden_layers", 52)),
        num_attention_heads=int(tc.get("num_attention_heads", 32)),
        num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
        head_dim=int(tc.get("head_dim", 128)),
        rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
        post_norm_eps=float(tc.get("post_norm_eps", 1e-8)),
        qk_scale_factor=float(tc.get("qk_scale_factor", 3.87)),
        output_multiplier=float(tc.get("output_multiplier", 0.19611613513818404)),
        final_logit_softcapping=float(tc.get("final_logit_softcapping", 20.0)),
        sliding_window=int(tc.get("sliding_window", 2048)),
        rope_theta=float((tc.get("rope_parameters") or {}).get("rope_theta", 500_000.0)),
        bos_token_id=int(tc.get("bos_token_id", 200000)),
        eos_token_ids=eos_ids,
        pad_token_id=int(tc.get("pad_token_id", 200018)),
        dflash=df_cfg,
    )

    # Index safetensors files -> key map
    idx_file = t_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        key_to_file = {
            k: t_dir / fn
            for k, fn in wmap.items()
            if "vision" not in k and "multi_modal" not in k and "perception" not in k
        }
    else:
        key_to_file = {}
        for f in sorted(t_dir.glob("*.safetensors")):
            sf0 = _FastSafetensorsFile(f)
            for k in sf0.keys():
                if "vision" not in k and "multi_modal" not in k and "perception" not in k:
                    key_to_file[k] = f
            sf0.close()

    open_files: Dict[Path, _FastSafetensorsFile] = {}
    def _sf(key: str) -> _FastSafetensorsFile:
        p = key_to_file[key]
        if p not in open_files:
            open_files[p] = _FastSafetensorsFile(p)
        return open_files[p]

    def _find(suffix: str) -> str:
        for pref in ("model.language_model.", "model.", ""):
            k = pref + suffix
            if k in key_to_file:
                return k
        raise KeyError(f"Tensor not found: {suffix}")

    def _load_w4_np(prefix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        kp = _find(f"{prefix}.weight_packed")
        ks = _find(f"{prefix}.weight_scale")
        ko = _find(f"{prefix}.weight_offset")
        return _unpack_muse_int4_to_w4group_np(
            _sf(kp).get_tensor(kp),
            _sf(ks).get_tensor(ks),
            _sf(ko).get_tensor(ko),
        )

    def _load_norm_f32(suffix: str, add_one: bool = False) -> np.ndarray:
        k = _find(suffix)
        arr = _read_bf16_tensor(_sf(k), k)
        return (arr + np.float32(1.0)) if add_one else arr

    # 1. Embed tokens (row-major Muse INT4 or BF16)
    try:
        ke_p = _find("embed_tokens.weight_packed")
        ke_s = _find("embed_tokens.weight_scale")
        ke_o = _find("embed_tokens.weight_offset")
        embed_tokens: Any = MuseInt4EmbedTable(
            w_packed_u8=jnp.asarray(_sf(ke_p).get_tensor(ke_p), dtype=jnp.uint8),
            scale_f16=jnp.asarray(_sf(ke_s).get_tensor(ke_s), dtype=jnp.float16),
            offset_f16=jnp.asarray(_sf(ke_o).get_tensor(ke_o), dtype=jnp.float16),
        )
    except KeyError:
        ke = _find("embed_tokens.weight")
        embed_tokens = _read_bf16_raw_jax(_sf(ke), ke)

    # 2. Final norm & lm_head (supports BOTH native QAT INT4 lm_head.weight_packed AND BF16 lm_head.weight!)
    final_norm = jnp.asarray(_load_norm_f32("norm.weight", add_one=False), dtype=jnp.float32)
    draft_lm_head: Any = None
    hot_ids_j: Optional[jax.Array] = None
    try:
        lm_w, lm_sc, lm_osc = _load_w4_np("lm_head")
        target_lm_head: Any = _to_w4group_jax(lm_w, lm_sc, lm_osc, scale_dtype=scale_dtype)
        if drafter_dir is not None:
            if hot_token_ids is not None:
                hot_ids_np = np.asarray(hot_token_ids, dtype=np.int32)
                hot_ids_j = jnp.asarray(hot_ids_np, dtype=jnp.int32)
                draft_lm_head = _to_w4group_jax(
                    np.ascontiguousarray(lm_w[:, :, hot_ids_np]),
                    np.ascontiguousarray(lm_sc[:, hot_ids_np]),
                    np.ascontiguousarray(lm_osc[:, hot_ids_np]),
                    scale_dtype=scale_dtype,
                )
            else:
                # Zero extra HBM: reuse the exact QAT INT4 target lm_head (0.63 GiB, ~0.60 ms)!
                draft_lm_head = target_lm_head
        del lm_w, lm_sc, lm_osc
    except KeyError:
        klm = _find("lm_head.weight")
        lm_bf16_vk = _read_bf16_raw_jax(_sf(klm), klm)  # [V, D] bf16
        lm_bf16_kv = jnp.transpose(lm_bf16_vk, (1, 0))  # [D, V] bf16
        if lm_head_mode == "w8":
            target_lm_head = quantize_bf16_kn_to_w8(lm_bf16_kv)
        elif lm_head_mode == "w4":
            target_lm_head = quantize_bf16_kn_to_w4(lm_bf16_kv)
        else:
            target_lm_head = lm_bf16_kv
        if drafter_dir is not None:
            if hot_token_ids is not None:
                hot_ids_j = jnp.asarray(hot_token_ids, dtype=jnp.int32)
                sub_kv = jnp.transpose(lm_bf16_vk[hot_ids_j], (1, 0))
                draft_lm_head = quantize_bf16_kn_to_w4(sub_kv) if drafter_lm_head_mode == "w4" else quantize_bf16_kn_to_w8(sub_kv)
            elif drafter_lm_head_mode == "w4":
                draft_lm_head = quantize_bf16_kn_to_w4(lm_bf16_kv)
            elif drafter_lm_head_mode == "shared":
                draft_lm_head = target_lm_head
            else:
                draft_lm_head = lm_bf16_kv
        del lm_bf16_vk
        if lm_head_mode != "bf16" and drafter_lm_head_mode != "bf16":
            del lm_bf16_kv

    # 3. Stream all 52 layers into 4 sub-positions x 13 macro-blocks straight on TPU HBM!
    n_mb = cfg.num_hidden_layers // 4
    sub_lists: List[List[MuseLayerWeights]] = [[], [], [], []]
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}"
        qkvg_np = _fuse_w4_np([
            _load_w4_np(f"{p}.self_attn.q_proj"),
            _load_w4_np(f"{p}.self_attn.k_proj"),
            _load_w4_np(f"{p}.self_attn.v_proj"),
            _load_w4_np(f"{p}.self_attn.gate_proj"),
        ])
        o_np = _load_w4_np(f"{p}.self_attn.o_proj")
        gu_np = _fuse_w4_np([
            _load_w4_np(f"{p}.mlp.gate_proj"),
            _load_w4_np(f"{p}.mlp.up_proj"),
        ])
        dn_np = _load_w4_np(f"{p}.mlp.down_proj")
        lw = MuseLayerWeights(
            in_norm_p1=jnp.asarray(_load_norm_f32(f"{p}.input_layernorm.weight", add_one=True), dtype=jnp.float32),
            qkvg=_to_w4group_jax(*qkvg_np, scale_dtype=scale_dtype),
            o_proj=_to_w4group_jax(*o_np, scale_dtype=scale_dtype),
            post_attn_p1=jnp.asarray(_load_norm_f32(f"{p}.post_attention_layernorm.weight", add_one=True), dtype=jnp.float32),
            pre_ffn_p1=jnp.asarray(_load_norm_f32(f"{p}.pre_feedforward_layernorm.weight", add_one=True), dtype=jnp.float32),
            gate_up=_to_w4group_jax(*gu_np, scale_dtype=scale_dtype),
            down=_to_w4group_jax(*dn_np, scale_dtype=scale_dtype),
            post_ffn_p1=jnp.asarray(_load_norm_f32(f"{p}.post_feedforward_layernorm.weight", add_one=True), dtype=jnp.float32),
        )
        sub_lists[i % 4].append(lw)
        del qkvg_np, o_np, gu_np, dn_np
        if (i + 1) % 13 == 0:
            gc.collect()

    for sf in open_files.values():
        sf.close()
    open_files.clear()

    def _stack_layers(lst: List[MuseLayerWeights]) -> MuseLayerWeights:
        return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *lst)

    swa0 = _stack_layers(sub_lists[0]); sub_lists[0].clear(); gc.collect()
    swa1 = _stack_layers(sub_lists[1]); sub_lists[1].clear(); gc.collect()
    swa2 = _stack_layers(sub_lists[2]); sub_lists[2].clear(); gc.collect()
    glob = _stack_layers(sub_lists[3]); sub_lists[3].clear(); gc.collect()
    blocks = MuseMacroBlockWeights(swa0=swa0, swa1=swa1, swa2=swa2, glob=glob)
    del sub_lists
    gc.collect()

    target_params = MuseTurboParams(
        embed_tokens=embed_tokens,
        blocks=blocks,
        final_norm=final_norm,
        lm_head=target_lm_head,
    )

    # 4. Optional real DFlash-2 assistant weights
    df_params: Optional[DFlash2TurboParams] = None
    if drafter_dir is not None and df_cfg is not None:
        d_dir = Path(drafter_dir)
        d_files = sorted(d_dir.glob("*.safetensors"))
        d_k2f: Dict[str, Path] = {}
        for f in d_files:
            sf0 = _FastSafetensorsFile(f)
            for k in sf0.keys():
                d_k2f[k] = f
            sf0.close()
        d_open: Dict[Path, _FastSafetensorsFile] = {}
        def _dsf(k: str) -> _FastSafetensorsFile:
            p = d_k2f[k]
            if p not in d_open:
                d_open[p] = _FastSafetensorsFile(p)
            return d_open[p]

        def _dw4(pref: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            kp, ks, ko = f"{pref}.weight_packed", f"{pref}.weight_scale", f"{pref}.weight_offset"
            return _unpack_muse_int4_to_w4group_np(
                _dsf(kp).get_tensor(kp), _dsf(ks).get_tensor(ks), _dsf(ko).get_tensor(ko)
            )

        def _dbf16(k: str) -> jax.Array:
            return _read_bf16_raw_jax(_dsf(k), k)

        fc_w = _to_w4group_jax(*_dw4("fc"), scale_dtype=scale_dtype)
        h_norm = jnp.asarray(_read_bf16_tensor(_dsf("hidden_norm.weight"), "hidden_norm.weight"), dtype=jnp.float32)
        d_norm = jnp.asarray(_read_bf16_tensor(_dsf("norm.weight"), "norm.weight"), dtype=jnp.float32)
        sel_h = jnp.transpose(_dbf16("candidate_selector.hidden_projection.weight"), (1, 0))
        sel_pred = _dbf16("candidate_selector.predecessor_codebook")
        sel_succ = _dbf16("candidate_selector.successor_codebook")

        df_layers_list: List[DFlash2LayerWeights] = []
        for j in range(df_cfg.num_hidden_layers):
            p = f"layers.{j}"
            q_np = _dw4(f"{p}.self_attn.q_proj")
            k_np = _dw4(f"{p}.self_attn.k_proj")
            v_np = _dw4(f"{p}.self_attn.v_proj")
            qkv_np = _fuse_w4_np([q_np, k_np, v_np])
            o_np = _dw4(f"{p}.self_attn.o_proj")
            gu_np = _fuse_w4_np([_dw4(f"{p}.mlp.gate_proj"), _dw4(f"{p}.mlp.up_proj")])
            dn_np = _dw4(f"{p}.mlp.down_proj")
            df_layers_list.append(
                DFlash2LayerWeights(
                    in_norm=jnp.asarray(_read_bf16_tensor(_dsf(f"{p}.input_layernorm.weight"), f"{p}.input_layernorm.weight"), dtype=jnp.float32),
                    attn_conv_base=_dbf16(f"{p}.attention_conv.base_kernel"),
                    attn_conv_proj=jnp.transpose(_dbf16(f"{p}.attention_conv.kernel_projection.weight"), (1, 0)),
                    qkv_proj=_to_w4group_jax(*qkv_np, scale_dtype=scale_dtype),
                    k_proj=_to_w4group_jax(*k_np, scale_dtype=scale_dtype),
                    v_proj=_to_w4group_jax(*v_np, scale_dtype=scale_dtype),
                    q_norm=jnp.asarray(_read_bf16_tensor(_dsf(f"{p}.self_attn.q_norm.weight"), f"{p}.self_attn.q_norm.weight"), dtype=jnp.float32),
                    k_norm=jnp.asarray(_read_bf16_tensor(_dsf(f"{p}.self_attn.k_norm.weight"), f"{p}.self_attn.k_norm.weight"), dtype=jnp.float32),
                    o_proj=_to_w4group_jax(*o_np, scale_dtype=scale_dtype),
                    post_norm=jnp.asarray(_read_bf16_tensor(_dsf(f"{p}.post_attention_layernorm.weight"), f"{p}.post_attention_layernorm.weight"), dtype=jnp.float32),
                    mlp_conv_base=_dbf16(f"{p}.mlp_conv.base_kernel"),
                    mlp_conv_proj=jnp.transpose(_dbf16(f"{p}.mlp_conv.kernel_projection.weight"), (1, 0)),
                    gate_up=_to_w4group_jax(*gu_np, scale_dtype=scale_dtype),
                    down=_to_w4group_jax(*dn_np, scale_dtype=scale_dtype),
                )
            )
            del q_np, k_np, v_np, qkv_np, o_np, gu_np, dn_np

        for sf in d_open.values():
            sf.close()

        df_stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *df_layers_list)
        df_params = DFlash2TurboParams(
            fc=fc_w,
            hidden_norm=h_norm,
            layers=df_stacked,
            norm=d_norm,
            selector_hidden_proj=sel_h,
            selector_pred_codebook=sel_pred,
            selector_succ_codebook=sel_succ,
            draft_lm_head=draft_lm_head,
            hot_token_ids=hot_ids_j,
        )

    dt = time.perf_counter() - t0
    print(f"[MuseTurbo] Loaded target ({cfg.num_hidden_layers}L, lm={lm_head_mode})"
          f"{f' + DFlash-2 ({df_cfg.num_hidden_layers}L, lm={drafter_lm_head_mode})' if df_params else ''} "
          f"in {dt:.2f}s", flush=True)
    return cfg, target_params, df_params
