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
from trill.models.tiled_sparse_attention import cache_shape, read_rows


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
      - `swa_k`, `swa_v`: `[13, 3, B, swa_cap, 2, 128]` bf16 (constant 82 MiB forever!)
      - `swa_pos`: `[B, swa_cap]` i32 (logical position stored in each SWA slot; -1 = empty)
      - `glob_k`, `glob_v`: `[13, B, glob_cap, 2, 128]` bf16 OR int8 (512K INT8 = 3.38 GiB, 1M INT8 = 6.68 GiB!)
      - `glob_pos`: `[B, glob_cap]` i32 (logical position stored in each global slot; -1 = empty)
      - `seq_len`: `[B]` i32 (number of committed tokens per batch item)
      - `glob_k_scale`, `glob_v_scale`: optional `[13, B, glob_cap, 2]` bf16 per-(token, head) scales when `glob_k`/`glob_v` are `int8`
    """
    swa_k: jax.Array
    swa_v: jax.Array
    swa_pos: jax.Array
    glob_k: jax.Array
    glob_v: jax.Array
    glob_pos: jax.Array
    seq_len: jax.Array
    glob_k_scale: Optional[jax.Array] = None
    glob_v_scale: Optional[jax.Array] = None


def init_muse_turbo_cache(
    batch_size: int,
    *,
    swa_cap: int = 2048,
    glob_cap: int = 4096,
    num_macro_blocks: int = 13,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    dtype=jnp.bfloat16,
    glob_dtype=None,
) -> MuseTurboCache:
    """Allocate contiguous Muse Glimmer 1.5 KV cache.

    When `glob_dtype` is `None`, automatically uses compact symmetric `jnp.int8` global KV
    for long contexts (`glob_cap >= 65536`: 512K = 3.38 GiB, 1M = 6.68 GiB HBM!) and `dtype`
    (`bf16`) for shorter contexts.
    """
    g_dt = glob_dtype if glob_dtype is not None else (jnp.int8 if glob_cap >= 65536 else dtype)
    if g_dt == jnp.int8:
        gk_sc = jnp.ones((num_macro_blocks, batch_size, glob_cap, num_kv_heads), dtype=jnp.bfloat16)
        gv_sc = jnp.ones((num_macro_blocks, batch_size, glob_cap, num_kv_heads), dtype=jnp.bfloat16)
    else:
        gk_sc = None
        gv_sc = None
    return MuseTurboCache(
        swa_k=jnp.zeros((num_macro_blocks, 3, batch_size, swa_cap, num_kv_heads, head_dim), dtype=dtype),
        swa_v=jnp.zeros((num_macro_blocks, 3, batch_size, swa_cap, num_kv_heads, head_dim), dtype=dtype),
        swa_pos=jnp.full((batch_size, swa_cap), -1, dtype=jnp.int32),
        glob_k=jnp.zeros((num_macro_blocks, batch_size, glob_cap, num_kv_heads, head_dim), dtype=g_dt),
        glob_v=jnp.zeros((num_macro_blocks, batch_size, glob_cap, num_kv_heads, head_dim), dtype=g_dt),
        glob_pos=jnp.full((batch_size, glob_cap), -1, dtype=jnp.int32),
        seq_len=jnp.zeros((batch_size,), dtype=jnp.int32),
        glob_k_scale=gk_sc,
        glob_v_scale=gv_sc,
    )


def _quant_kv_int8(x: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Symmetric per-(token, kv_head) INT8 quantization along head_dim (`~0.9999` cosine similarity)."""
    xf = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1)
    sc = jnp.maximum(amax / jnp.float32(127.0), jnp.float32(1e-8))
    xq = jnp.clip(jnp.rint(xf / sc[..., None]), -127.0, 127.0).astype(jnp.int8)
    return xq, sc.astype(jnp.bfloat16)


def _grouped_gqa_attend(
    q: jax.Array,           # [B, T, 32, 128] bf16
    k_cache: jax.Array,     # [B, S_cache, 2, 128] bf16 or int8 (PAST committed tokens!)
    v_cache: jax.Array,     # [B, S_cache, 2, 128] bf16 or int8
    cache_pos: jax.Array,   # [B, S_cache] i32 (-1 = invalid)
    k_new: jax.Array,       # [B, T, 2, 128] bf16 (CURRENT window / block / tree!)
    v_new: jax.Array,       # [B, T, 2, 128] bf16
    q_pos: jax.Array,       # [B, T] i32
    seq_len: jax.Array,     # [B] i32 (committed length BEFORE current window)
    *,
    scaling: float,
    sliding_window: Optional[int],
    window_mask: Optional[jax.Array] = None,  # Optional [B, T, T] bool (for Tree-DFlash2!)
    k_scale: Optional[jax.Array] = None,      # Optional [B, S_cache, 2] bf16 (for INT8 KV!)
    v_scale: Optional[jax.Array] = None,      # Optional [B, S_cache, 2] bf16 (for INT8 KV!)
    kv_tile_size: int = 2048,
    layer: Optional[jax.Array] = None,
) -> jax.Array:
    """Zero-repeat grouped GQA (`H_kv=2, G=16`) over past cache + current window.

    Automatically uses **Online Tiled FlashAttention** (`jax.lax.while_loop` over `kv_tile_size`
    blocks with dynamic active-tile early stop!) for long Global KV caches (`S_cache > kv_tile_size`),
    delivering `O(1)` score HBM (~32-134 MiB even at **512K / 1M context**) AND reading zero empty
    KV slots when `seq_len << S_cache`!

    With `layer`, `k_cache`, `v_cache` and the scales are `CacheRows` holding every layer (`[L, B, S_cache, ...]`,
    or one such array per batch row) and `cache_pos` is `CacheRows` with a single layer. Tiles are then read in
    place; slicing out `k_cache[layer]` first would copy the full capacity on every step.
    """
    b, t, h_q, d = q.shape
    _, _, s_cache, h_kv, _ = cache_shape(k_cache if layer is not None else k_cache[None])
    tiled = sliding_window is None and s_cache > kv_tile_size and s_cache % kv_tile_size == 0
    if layer is None:
        layer = 0
        k_cache, v_cache, cache_pos = k_cache[None], v_cache[None], cache_pos[None]
        k_scale, v_scale = (None if x is None else x[None] for x in (k_scale, v_scale))
    g = h_q // h_kv
    q_g = q.reshape(b, t, h_kv, g, d).astype(jnp.float32) * jnp.float32(scaling)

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

    # Online Tiled FlashAttention path for long global KV caches (O(1) score HBM up to 1M tokens!)
    if tiled:
        n_tiles = s_cache // kv_tile_size
        # Seed running online-softmax accumulators from the current window (always valid & finite!)
        m_init = jnp.max(sc_win, axis=-1, keepdims=True)  # [B, T, H_kv, G, 1]
        exp_w = jnp.where(win_ok[:, :, None, None, :], jnp.exp(sc_win - m_init), jnp.float32(0.0))
        l_init = jnp.sum(exp_w, axis=-1, keepdims=True)   # [B, T, H_kv, G, 1]
        o_init = jnp.einsum("bthgs,bshd->bthgd", exp_w, v_new.astype(jnp.float32))

        # Dynamic active-tile early stop: only scan tiles containing committed tokens!
        # (Before ring wrap: valid slots are strictly in [0, max(seq_len)); after wrap: scan all.)
        max_sl = jnp.max(seq_len)
        n_active_tiles = jnp.where(
            max_sl <= 0,
            jnp.int32(0),
            jnp.minimum(jnp.int32(n_tiles), (max_sl + jnp.int32(kv_tile_size - 1)) // jnp.int32(kv_tile_size)),
        )
        q_bf = q_g.astype(jnp.bfloat16)
        use_int8_kv = (k_scale is not None) and (v_scale is not None)

        def _cond(state):
            return state[0] < n_active_tiles

        def _body(state):
            tile_i, m_acc, l_acc, o_acc = state
            start = tile_i * jnp.int32(kv_tile_size)
            k_t = read_rows(k_cache, layer, start, kv_tile_size)
            v_t = read_rows(v_cache, layer, start, kv_tile_size)
            pos_t = read_rows(cache_pos, 0, start, kv_tile_size)

            # Note: int8 values [-127, 127] convert bit-exactly to bfloat16 for TPU MXU!
            sc_t = jnp.einsum(
                "bthgd,bshd->bthgs",
                q_bf,
                k_t.astype(jnp.bfloat16),
                preferred_element_type=jnp.float32,
            )
            if use_int8_kv:
                ks_t = read_rows(k_scale, layer, start, kv_tile_size).astype(jnp.float32)
                # ks_t: [B, S_tile, H_kv] -> [B, 1, H_kv, 1, S_tile]
                sc_t = sc_t * jnp.transpose(ks_t, (0, 2, 1))[:, None, :, None, :]

            ok_t = (pos_t[:, None, :] >= 0) & (pos_t[:, None, :] < seq_len[:, None, None]) & (
                pos_t[:, None, :] <= q_pos[:, :, None]
            )
            sc_t = jnp.where(ok_t[:, :, None, None, :], sc_t, jnp.float32(-1e30))

            m_tile = jnp.max(sc_t, axis=-1, keepdims=True)
            m_new = jnp.maximum(m_acc, m_tile)
            alpha = jnp.exp(m_acc - m_new)
            exp_t = jnp.where(ok_t[:, :, None, None, :], jnp.exp(sc_t - m_new), jnp.float32(0.0))
            l_new = l_acc * alpha + jnp.sum(exp_t, axis=-1, keepdims=True)

            if use_int8_kv:
                vs_t = read_rows(v_scale, layer, start, kv_tile_size).astype(jnp.float32)
                # vs_t: [B, S_tile, H_kv] -> [B, 1, H_kv, 1, S_tile]
                w_t = (exp_t * jnp.transpose(vs_t, (0, 2, 1))[:, None, :, None, :]).astype(jnp.bfloat16)
            else:
                w_t = exp_t.astype(jnp.bfloat16)
            o_tile = jnp.einsum(
                "bthgs,bshd->bthgd",
                w_t,
                v_t.astype(jnp.bfloat16),
                preferred_element_type=jnp.float32,
            )
            o_new = o_acc * alpha + o_tile
            return (tile_i + jnp.int32(1), m_new, l_new, o_new)

        _, _, l_final, o_final = jax.lax.while_loop(_cond, _body, (jnp.int32(0), m_init, l_init, o_init))
        return (o_final / (l_final + jnp.float32(1e-12))).reshape(b, t, h_q * d).astype(q.dtype)

    # Fast single-shot path for SWA-2048 and short Global caches (S_cache <= kv_tile_size)
    k_cache, v_cache, cache_pos = (read_rows(x, y, 0, s_cache) for x, y in ((k_cache, layer), (v_cache, layer), (cache_pos, 0)))
    k_scale, v_scale = (None if x is None else read_rows(x, layer, 0, s_cache) for x in (k_scale, v_scale))
    sc_past = jnp.einsum("bthgd,bshd->bthgs", q_g, k_cache.astype(jnp.float32))
    if k_scale is not None:
        sc_past = sc_past * jnp.transpose(k_scale.astype(jnp.float32), (0, 2, 1))[:, None, :, None, :]
    past_ok = (cache_pos[:, None, :] >= 0) & (cache_pos[:, None, :] < seq_len[:, None, None]) & (
        cache_pos[:, None, :] <= q_pos[:, :, None]
    )
    if sliding_window is not None:
        past_ok = past_ok & ((q_pos[:, :, None] - cache_pos[:, None, :]) < sliding_window)
    sc_past = jnp.where(past_ok[:, :, None, None, :], sc_past, jnp.float32(-1e30))

    max_p = jnp.max(sc_past, axis=-1, keepdims=True)
    max_w = jnp.max(sc_win, axis=-1, keepdims=True)
    m_all = jnp.maximum(max_p, max_w)
    exp_p = jnp.where(past_ok[:, :, None, None, :], jnp.exp(sc_past - m_all), jnp.float32(0.0))
    exp_w = jnp.where(win_ok[:, :, None, None, :], jnp.exp(sc_win - m_all), jnp.float32(0.0))
    denom = jnp.sum(exp_p, axis=-1, keepdims=True) + jnp.sum(exp_w, axis=-1, keepdims=True) + jnp.float32(1e-12)
    p_past = exp_p / denom
    p_win = exp_w / denom

    if v_scale is not None:
        p_past = p_past * jnp.transpose(v_scale.astype(jnp.float32), (0, 2, 1))[:, None, :, None, :]
    out_p = jnp.einsum("bthgs,bshd->bthgd", p_past, v_cache.astype(jnp.float32))
    out_w = jnp.einsum("bthgs,bshd->bthgd", p_win, v_new.astype(jnp.float32))
    return (out_p + out_w).reshape(b, t, h_q * d).astype(q.dtype)


def _write_ring_kv(
    k_cache: jax.Array,   # [B, cap, 2, 128] bf16 or int8
    v_cache: jax.Array,   # [B, cap, 2, 128] bf16 or int8
    k_new: jax.Array,     # [B, T, 2, 128] bf16
    v_new: jax.Array,     # [B, T, 2, 128] bf16
    write_slots: jax.Array,  # [B, T] i32
    write_mask: jax.Array,   # [B, T] bool
    *,
    k_scale: Optional[jax.Array] = None,  # [B, cap, 2] bf16 when int8
    v_scale: Optional[jax.Array] = None,  # [B, cap, 2] bf16 when int8
) -> Tuple[jax.Array, jax.Array, Optional[jax.Array], Optional[jax.Array]]:
    """Scatter-write valid `[B, T]` K/V rows into `[B, cap, 2, 128]` ring/linear cache (collision-free)."""
    b, cap, h_kv, d = k_cache.shape
    b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
    # Drop invalid padded writes via out-of-bounds sentinel (eliminates ring-wrap collision, P1.3).
    dst_slots = jnp.where(write_mask, jnp.clip(write_slots, 0, cap - 1), cap)
    if k_cache.dtype == jnp.int8 and k_scale is not None and v_scale is not None:
        kq, ks = _quant_kv_int8(k_new)
        vq, vs = _quant_kv_int8(v_new)
        k_out = k_cache.at[b_idx, dst_slots].set(kq, mode="drop")
        v_out = v_cache.at[b_idx, dst_slots].set(vq, mode="drop")
        ks_out = k_scale.at[b_idx, dst_slots].set(ks, mode="drop")
        vs_out = v_scale.at[b_idx, dst_slots].set(vs, mode="drop")
        return k_out, v_out, ks_out, vs_out
    k_out = k_cache.at[b_idx, dst_slots].set(k_new.astype(k_cache.dtype), mode="drop")
    v_out = v_cache.at[b_idx, dst_slots].set(v_new.astype(v_cache.dtype), mode="drop")
    return k_out, v_out, k_scale, v_scale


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
    k_scale: Optional[jax.Array] = None,
    v_scale: Optional[jax.Array] = None,
    layer: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, Optional[jax.Array], Optional[jax.Array]]:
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
        k_scale=k_scale,
        v_scale=v_scale,
        layer=layer,
    )
    if write_kv:
        k_cache_new, v_cache_new, k_scale_new, v_scale_new = _write_ring_kv(
            k_cache, v_cache, k, v, write_slots, write_mask, k_scale=k_scale, v_scale=v_scale
        )
    else:
        k_cache_new, v_cache_new, k_scale_new, v_scale_new = k_cache, v_cache, k_scale, v_scale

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
    return h, k_cache_new, v_cache_new, k, v, k_scale_new, v_scale_new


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

    With `write_kv=False` the global fields of `cache` may be tuples holding one array per batch row, so
    several requests can share a pass without joining their caches (see `CacheRows`).

    When `write_kv=False` and `return_new_kv=True` (used for Tree-DFlash2 verification!),
    returns the candidate `new_swa_k/v` and `new_glob_k/v` so ONLY the accepted tree path
    gets written into `cache`!
    """
    b, t = token_ids.shape
    swa_cap = cache.swa_k.shape[3]
    glob_cap = cache_shape(cache.glob_k)[2]
    if valid_mask is None:
        valid_mask = jnp.ones((b, t), dtype=jnp.bool_)

    raw_emb = embed_lookup_fast(token_ids, params.embed_tokens)
    h = _weightless_rms_norm(raw_emb, cfg.rms_norm_eps)

    # Hoist RoPE ONCE for all 39 SWA layers!
    cos, sin = _compute_rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
    swa_slots = positions % swa_cap
    glob_slots = positions % glob_cap
    use_int8_glob = cache.glob_k_scale is not None and cache.glob_v_scale is not None
    glob_pos = tuple(x[None] for x in cache.glob_pos) if isinstance(cache.glob_pos, tuple) else cache.glob_pos[None]
    keep_kv = write_kv or return_new_kv

    def _scan_macro_block(carry_h, xs):
        """Three sliding-window layers and one global layer. Layers only read the cache; writes follow the scan."""
        mb_w, sk_3, sv_3, mb = xs
        new_k, new_v, taps = [], [], []
        h = carry_h
        for sub, lw in enumerate((mb_w.swa0, mb_w.swa1, mb_w.swa2)):
            h, _, _, nk, nv, _, _ = _run_muse_layer(
                h, lw, sk_3[sub], sv_3[sub], cache.swa_pos, positions, cache.seq_len,
                cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window,
                window_mask=window_mask, write_kv=False, use_w4a8=use_w4a8, min_m=min_m,
            )
            new_k.append(nk)
            new_v.append(nv)
            taps.append(h)
        h, _, _, nkg, nvg, _, _ = _run_muse_layer(
            h, mb_w.glob, cache.glob_k, cache.glob_v, glob_pos, positions, cache.seq_len,
            None, None, glob_slots, valid_mask, cfg=cfg, sliding_window=None,
            window_mask=window_mask, write_kv=False, use_w4a8=use_w4a8, min_m=min_m,
            k_scale=cache.glob_k_scale if use_int8_glob else None,
            v_scale=cache.glob_v_scale if use_int8_glob else None,
            layer=mb,
        )
        new_kv = (jnp.stack(new_k), jnp.stack(new_v), nkg, nvg) if keep_kv else None
        # taps[1] is the output of layer `4*mb + 1` (covers ALL 5 DFlash-2 target_layer_ids: 1, 13, 25, 37, 49!)
        return h, (taps[1] if capture_dflash_hidden else None, new_kv)

    h_out, (h_sub1_all, new_kv) = jax.lax.scan(
        _scan_macro_block, h, (params.blocks, cache.swa_k, cache.swa_v, jnp.arange(cache.swa_k.shape[0], dtype=jnp.int32))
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
        nk_swa, nv_swa, nkg, nvg = new_kv
        b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
        dst_swa = jnp.where(valid_mask, swa_slots, swa_cap)
        dst_glob = jnp.where(valid_mask, glob_slots, glob_cap)
        gks, gvs = cache.glob_k_scale, cache.glob_v_scale
        if use_int8_glob:
            (nkg, nks), (nvg, nvs) = _quant_kv_int8(nkg), _quant_kv_int8(nvg)
            gks = gks.at[:, b_idx, dst_glob].set(nks, mode="drop")
            gvs = gvs.at[:, b_idx, dst_glob].set(nvs, mode="drop")
        new_cache = MuseTurboCache(
            swa_k=cache.swa_k.at[:, :, b_idx, dst_swa].set(nk_swa.astype(cache.swa_k.dtype), mode="drop"),
            swa_v=cache.swa_v.at[:, :, b_idx, dst_swa].set(nv_swa.astype(cache.swa_v.dtype), mode="drop"),
            swa_pos=cache.swa_pos.at[b_idx, dst_swa].set(positions, mode="drop"),
            glob_k=cache.glob_k.at[:, b_idx, dst_glob].set(nkg.astype(cache.glob_k.dtype), mode="drop"),
            glob_v=cache.glob_v.at[:, b_idx, dst_glob].set(nvg.astype(cache.glob_v.dtype), mode="drop"),
            glob_pos=cache.glob_pos.at[b_idx, dst_glob].set(positions, mode="drop"),
            seq_len=cache.seq_len + jnp.sum(valid_mask.astype(jnp.int32), axis=-1),
            glob_k_scale=gks,
            glob_v_scale=gvs,
        )
    else:
        new_cache = cache

    out: Dict[str, Any] = {"logits": logits, "cache": new_cache}
    if capture_dflash_hidden:
        # Exact target_layer_ids = (1, 13, 25, 37, 49) -> macro-block indices (0, 3, 6, 9, 12)!
        mb_ids = jnp.asarray([lid // 4 for lid in cfg.dflash.target_layer_ids], dtype=jnp.int32)
        out["target_hidden"] = h_sub1_all[mb_ids]  # [5, B, T, D]
    if return_new_kv:
        out["new_kv"] = new_kv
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
        ck_new, cv_new, _, _ = _write_ring_kv(ck, cv, k, v, slots, valid_mask)  # bf16 ring: no scales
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
    acc_nodes: jax.Array,  # [K] i32
    n_emit: jax.Array,     # scalar i32
    start_pos: jax.Array,  # scalar i32 (position of anchor node 0)
) -> MuseTurboCache:
    """Commit ONLY the `n_emit` accepted tree path nodes' K/V into `MuseTurboCache` (`B=1`)."""
    nk_swa, nv_swa, nkg, nvg = new_kv
    # nk_swa: [13, 3, 1, 32, 2, 128], nkg: [13, 1, 32, 2, 128]
    swa_cap = cache.swa_k.shape[3]
    glob_cap = cache.glob_k.shape[2]
    idx = jnp.arange(acc_nodes.shape[0], dtype=jnp.int32)
    valid = idx < n_emit  # [16]
    pos = start_pos + idx  # [16]
    s_slots = pos % swa_cap
    g_slots = pos % glob_cap

    # Gather accepted path K/V: [13, 3, 16, 2, 128] and [13, 16, 2, 128]
    sel_sk = nk_swa[:, :, 0, acc_nodes]
    sel_sv = nv_swa[:, :, 0, acc_nodes]
    sel_gk = nkg[:, 0, acc_nodes]
    sel_gv = nvg[:, 0, acc_nodes]

    dst_s = jnp.where(valid, s_slots, swa_cap)
    dst_g = jnp.where(valid, g_slots, glob_cap)
    new_swa_k = cache.swa_k.at[:, :, 0, dst_s].set(sel_sk.astype(cache.swa_k.dtype), mode="drop")
    new_swa_v = cache.swa_v.at[:, :, 0, dst_s].set(sel_sv.astype(cache.swa_v.dtype), mode="drop")

    if cache.glob_k.dtype == jnp.int8 and cache.glob_k_scale is not None and cache.glob_v_scale is not None:
        gk_q, gk_sc = _quant_kv_int8(sel_gk)
        gv_q, gv_sc = _quant_kv_int8(sel_gv)
        new_glob_k = cache.glob_k.at[:, 0, dst_g].set(gk_q, mode="drop")
        new_glob_v = cache.glob_v.at[:, 0, dst_g].set(gv_q, mode="drop")
        new_gks = cache.glob_k_scale.at[:, 0, dst_g].set(gk_sc, mode="drop")
        new_gvs = cache.glob_v_scale.at[:, 0, dst_g].set(gv_sc, mode="drop")
    else:
        new_glob_k = cache.glob_k.at[:, 0, dst_g].set(sel_gk.astype(cache.glob_k.dtype), mode="drop")
        new_glob_v = cache.glob_v.at[:, 0, dst_g].set(sel_gv.astype(cache.glob_v.dtype), mode="drop")
        new_gks = cache.glob_k_scale
        new_gvs = cache.glob_v_scale

    new_swa_pos = cache.swa_pos.at[0, dst_s].set(pos, mode="drop")
    new_glob_pos = cache.glob_pos.at[0, dst_g].set(pos, mode="drop")
    return MuseTurboCache(
        swa_k=new_swa_k,
        swa_v=new_swa_v,
        swa_pos=new_swa_pos,
        glob_k=new_glob_k,
        glob_v=new_glob_v,
        glob_pos=new_glob_pos,
        seq_len=cache.seq_len + n_emit,
        glob_k_scale=new_gks,
        glob_v_scale=new_gvs,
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


def _to_w4group_jax(
    w_gkn_i8: np.ndarray,
    sc_gn: np.ndarray,
    off_sc_gn: np.ndarray,
    scale_dtype=jnp.bfloat16,
    *,
    device: Optional[jax.Device] = None,
) -> W4GroupLinear:
    if device is not None:
        with jax.default_device(device):
            return W4GroupLinear(
                w_i4=jnp.asarray(w_gkn_i8, dtype=jnp.int8).astype(jnp.int4),
                sc_gn=jnp.asarray(sc_gn, dtype=scale_dtype),
                off_sc_gn=jnp.asarray(off_sc_gn, dtype=scale_dtype),
            )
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

    # Auto-use compact bfloat16 scales on 16 GiB TPUs (e.g. v5e-1) to save ~0.42 GiB HBM!
    tpu_dev = jax.devices()[0]
    try:
        cpu_dev = jax.devices("cpu")[0]
    except Exception:
        cpu_dev = tpu_dev
    try:
        ms = tpu_dev.memory_stats() or {}
        if ms.get("bytes_limit", 0) and int(ms["bytes_limit"]) < int(20 * 1024**3) and scale_dtype == jnp.float32:
            scale_dtype = jnp.bfloat16
    except Exception:
        pass

    # 3. Stream all 52 layers into 4 sub-positions x 13 macro-blocks using donated in-place TPU
    #    slot writes (fast ~40s load AND ~0.25 GiB peak overhead — fits 15.75 GiB v5e-1 cleanly!).
    @jax.jit(donate_argnums=(0,))
    def _set_slot(buf: jax.Array, idx: jax.Array, val: jax.Array) -> jax.Array:
        return jax.lax.dynamic_update_slice_in_dim(buf, val[None, ...], idx, axis=0)

    def _stream_stack_w4_on_tpu(
        count: int,
        load_one_fn,
    ) -> W4GroupLinear:
        w_buf: Optional[jax.Array] = None
        sc_buf: Optional[jax.Array] = None
        osc_buf: Optional[jax.Array] = None
        for k in range(count):
            w_np, sc_np, osc_np = load_one_fn(k)
            w_j = jnp.asarray(w_np, dtype=jnp.int8).astype(jnp.int4)
            sc_j = jnp.asarray(sc_np, dtype=scale_dtype)
            osc_j = jnp.asarray(osc_np, dtype=scale_dtype)
            del w_np, sc_np, osc_np
            if w_buf is None:
                w_buf = jnp.zeros((count, *w_j.shape), dtype=jnp.int4)
                sc_buf = jnp.zeros((count, *sc_j.shape), dtype=scale_dtype)
                osc_buf = jnp.zeros((count, *osc_j.shape), dtype=scale_dtype)
            idx = jnp.int32(k)
            w_buf = _set_slot(w_buf, idx, w_j)
            sc_buf = _set_slot(sc_buf, idx, sc_j)
            osc_buf = _set_slot(osc_buf, idx, osc_j)
            del w_j, sc_j, osc_j
        gc.collect()
        return W4GroupLinear(w_i4=w_buf, sc_gn=sc_buf, off_sc_gn=osc_buf)

    stacked_subs: List[MuseLayerWeights] = []
    for sub in range(4):
        layer_ids = list(range(sub, cfg.num_hidden_layers, 4))
        n_sub = len(layer_ids)
        in_norms = jnp.stack([
            jnp.asarray(_load_norm_f32(f"layers.{i}.input_layernorm.weight", add_one=True), dtype=jnp.float32)
            for i in layer_ids
        ], axis=0)
        post_attns = jnp.stack([
            jnp.asarray(_load_norm_f32(f"layers.{i}.post_attention_layernorm.weight", add_one=True), dtype=jnp.float32)
            for i in layer_ids
        ], axis=0)
        pre_ffns = jnp.stack([
            jnp.asarray(_load_norm_f32(f"layers.{i}.pre_feedforward_layernorm.weight", add_one=True), dtype=jnp.float32)
            for i in layer_ids
        ], axis=0)
        post_ffns = jnp.stack([
            jnp.asarray(_load_norm_f32(f"layers.{i}.post_feedforward_layernorm.weight", add_one=True), dtype=jnp.float32)
            for i in layer_ids
        ], axis=0)

        qkvg_s = _stream_stack_w4_on_tpu(
            n_sub,
            lambda k, lids=layer_ids: _fuse_w4_np([
                _load_w4_np(f"layers.{lids[k]}.self_attn.q_proj"),
                _load_w4_np(f"layers.{lids[k]}.self_attn.k_proj"),
                _load_w4_np(f"layers.{lids[k]}.self_attn.v_proj"),
                _load_w4_np(f"layers.{lids[k]}.self_attn.gate_proj"),
            ]),
        )
        o_s = _stream_stack_w4_on_tpu(
            n_sub,
            lambda k, lids=layer_ids: _load_w4_np(f"layers.{lids[k]}.self_attn.o_proj"),
        )
        gu_s = _stream_stack_w4_on_tpu(
            n_sub,
            lambda k, lids=layer_ids: _fuse_w4_np([
                _load_w4_np(f"layers.{lids[k]}.mlp.gate_proj"),
                _load_w4_np(f"layers.{lids[k]}.mlp.up_proj"),
            ]),
        )
        dn_s = _stream_stack_w4_on_tpu(
            n_sub,
            lambda k, lids=layer_ids: _load_w4_np(f"layers.{lids[k]}.mlp.down_proj"),
        )

        stacked_subs.append(MuseLayerWeights(
            in_norm_p1=in_norms,
            qkvg=qkvg_s,
            o_proj=o_s,
            post_attn_p1=post_attns,
            pre_ffn_p1=pre_ffns,
            gate_up=gu_s,
            down=dn_s,
            post_ffn_p1=post_ffns,
        ))

    for sf in open_files.values():
        sf.close()
    open_files.clear()

    blocks = MuseMacroBlockWeights(
        swa0=stacked_subs[0],
        swa1=stacked_subs[1],
        swa2=stacked_subs[2],
        glob=stacked_subs[3],
    )
    del stacked_subs
    gc.collect()

    target_params = MuseTurboParams(
        embed_tokens=embed_tokens,
        blocks=blocks,
        final_norm=final_norm,
        lm_head=target_lm_head,
    )

    # 4. Optional real DFlash-2 assistant weights (also streamed in-place for zero OOM on 16 GiB!)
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

        n_dl = df_cfg.num_hidden_layers
        d_in_norm = jnp.stack([jnp.asarray(_read_bf16_tensor(_dsf(f"layers.{j}.input_layernorm.weight"), f"layers.{j}.input_layernorm.weight"), dtype=jnp.float32) for j in range(n_dl)], axis=0)
        d_attn_cb = jnp.stack([_dbf16(f"layers.{j}.attention_conv.base_kernel") for j in range(n_dl)], axis=0)
        d_attn_cp = jnp.stack([jnp.transpose(_dbf16(f"layers.{j}.attention_conv.kernel_projection.weight"), (1, 0)) for j in range(n_dl)], axis=0)
        d_q_norm = jnp.stack([jnp.asarray(_read_bf16_tensor(_dsf(f"layers.{j}.self_attn.q_norm.weight"), f"layers.{j}.self_attn.q_norm.weight"), dtype=jnp.float32) for j in range(n_dl)], axis=0)
        d_k_norm = jnp.stack([jnp.asarray(_read_bf16_tensor(_dsf(f"layers.{j}.self_attn.k_norm.weight"), f"layers.{j}.self_attn.k_norm.weight"), dtype=jnp.float32) for j in range(n_dl)], axis=0)
        d_post_norm = jnp.stack([jnp.asarray(_read_bf16_tensor(_dsf(f"layers.{j}.post_attention_layernorm.weight"), f"layers.{j}.post_attention_layernorm.weight"), dtype=jnp.float32) for j in range(n_dl)], axis=0)
        d_mlp_cb = jnp.stack([_dbf16(f"layers.{j}.mlp_conv.base_kernel") for j in range(n_dl)], axis=0)
        d_mlp_cp = jnp.stack([jnp.transpose(_dbf16(f"layers.{j}.mlp_conv.kernel_projection.weight"), (1, 0)) for j in range(n_dl)], axis=0)

        dqkv_s = _stream_stack_w4_on_tpu(
            n_dl,
            lambda j: _fuse_w4_np([
                _dw4(f"layers.{j}.self_attn.q_proj"),
                _dw4(f"layers.{j}.self_attn.k_proj"),
                _dw4(f"layers.{j}.self_attn.v_proj"),
            ]),
        )
        dk_s = _stream_stack_w4_on_tpu(n_dl, lambda j: _dw4(f"layers.{j}.self_attn.k_proj"))
        dv_s = _stream_stack_w4_on_tpu(n_dl, lambda j: _dw4(f"layers.{j}.self_attn.v_proj"))
        do_s = _stream_stack_w4_on_tpu(n_dl, lambda j: _dw4(f"layers.{j}.self_attn.o_proj"))
        dgu_s = _stream_stack_w4_on_tpu(
            n_dl,
            lambda j: _fuse_w4_np([
                _dw4(f"layers.{j}.mlp.gate_proj"),
                _dw4(f"layers.{j}.mlp.up_proj"),
            ]),
        )
        ddn_s = _stream_stack_w4_on_tpu(n_dl, lambda j: _dw4(f"layers.{j}.mlp.down_proj"))

        for sf in d_open.values():
            sf.close()

        df_stacked = DFlash2LayerWeights(
            in_norm=d_in_norm,
            attn_conv_base=d_attn_cb,
            attn_conv_proj=d_attn_cp,
            qkv_proj=dqkv_s,
            k_proj=dk_s,
            v_proj=dv_s,
            q_norm=d_q_norm,
            k_norm=d_k_norm,
            o_proj=do_s,
            post_norm=d_post_norm,
            mlp_conv_base=d_mlp_cb,
            mlp_conv_proj=d_mlp_cp,
            gate_up=dgu_s,
            down=ddn_s,
        )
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
