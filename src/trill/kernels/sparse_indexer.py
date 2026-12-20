"""StreamIndex Top-K sparse attention indexers for Qwen4 QSA and Mistral 5 DSA.

Both indexers support `cached_indices` pass-through for vLLM-TPU's
`index_share_for_mtp_iteration` optimization across speculative MTP draft steps.
"""
from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import jax
import jax.numpy as jnp

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _HAS_PALLAS_TPU = True
except Exception:  # pragma: no cover
    pl = None
    pltpu = None
    _HAS_PALLAS_TPU = False


DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _rmsnorm(x: jax.Array, weight: Optional[jax.Array], eps: float = 1e-6) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + jnp.float32(eps))
    out = x_f32 * rms
    if weight is not None:
        out = out * weight.astype(jnp.float32)
    return out


def _layernorm(
    x: jax.Array,
    weight: Optional[jax.Array],
    bias: Optional[jax.Array],
    eps: float = 1e-6,
) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.mean((x_f32 - mean) ** 2, axis=-1, keepdims=True)
    out = (x_f32 - mean) * jax.lax.rsqrt(var + jnp.float32(eps))
    if weight is not None:
        out = out * weight.astype(jnp.float32)
    if bias is not None:
        out = out + bias.astype(jnp.float32)
    return out


def _rotate_half(x: jax.Array) -> jax.Array:
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_partial_rope(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    has_head_dim: bool = True,
) -> jax.Array:
    """Apply HF half-split RoPE / M-RoPE on the first `cos.shape[-1]` dims of `x`.

    x: [B, S, H, D] if has_head_dim else [B, S, D]
    cos, sin: [B, S, rope_dim] (broadcastable to x)
    """
    rope_dim = cos.shape[-1]
    if has_head_dim:
        c = cos[:, :, None, :].astype(jnp.float32)
        s = sin[:, :, None, :].astype(jnp.float32)
    else:
        c = cos.astype(jnp.float32)
        s = sin.astype(jnp.float32)
    x_f32 = x.astype(jnp.float32)
    x_rope = x_f32[..., :rope_dim]
    x_nope = x_f32[..., rope_dim:]
    rotated = x_rope * c + _rotate_half(x_rope) * s
    return jnp.concatenate([rotated, x_nope], axis=-1)


def _interpret_arg(interpret: bool):
    if not interpret:
        return False
    if _HAS_PALLAS_TPU and hasattr(pltpu, "InterpretParams"):
        return pltpu.InterpretParams(
            detect_races=True,
            out_of_bounds_reads="raise",
            uninitialized_memory="nan",
            dma_execution_mode="on_wait",
        )
    return True


def _streamindex_topk_pallas(
    q_f32: jax.Array,
    k_f32: jax.Array,
    weights_f32: Optional[jax.Array],
    valid_k_counts: jax.Array,
    k_topk: int,
    scale: float,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Double-buffered StreamIndex block scoring & top-k on TPU v6e-1."""
    bsz, sq, n_heads, head_dim = q_f32.shape
    sk = k_f32.shape[1]
    # Pick bkv that EXACTLY divides sk so no trailing keys are dropped!
    bkv = 128 if sk % 128 == 0 else (64 if sk % 64 == 0 else 32)
    has_w = weights_f32 is not None
    vlen_i32 = valid_k_counts.astype(jnp.int32)

    def _kernel(vlen_smem, q_ref, k_ref, w_ref, out_ref, scores_vmem):
        b = pl.program_id(0)
        qi = pl.program_id(1)
        q_tok = q_ref[0, 0].astype(jnp.float32)  # [H, D]
        w_tok = w_ref[0, 0, 0].astype(jnp.float32) if has_w else jnp.ones((n_heads,), dtype=jnp.float32)
        vlen = vlen_smem[b, qi]

        scores_vmem[...] = jnp.full((sk,), jnp.float32(-1e30), dtype=jnp.float32)
        k_offs = jnp.arange(bkv, dtype=jnp.int32)
        k_all = k_ref[0].astype(jnp.float32)

        def _blk_body(blk, _):
            start = blk * bkv
            idx = start + k_offs
            k_blk = jax.lax.dynamic_slice(k_all, (start, 0), (bkv, head_dim))
            dots = jax.nn.relu(jnp.dot(q_tok, jnp.transpose(k_blk, (1, 0)), preferred_element_type=jnp.float32))
            s_blk = jnp.sum(dots * (w_tok * jnp.float32(scale))[:, None], axis=0)
            s_blk = jnp.where(idx < vlen, s_blk, jnp.float32(-1e30))
            scores_vmem[...] = jax.lax.dynamic_update_slice(scores_vmem[...], s_blk, (start,))

        n_blks = sk // bkv
        jax.lax.fori_loop(0, n_blks, lambda i, _: (_blk_body(i, None), None)[1], None)
        top_vals, top_idx = jax.lax.top_k(scores_vmem[...], k_topk)
        top_idx = jnp.where(top_vals > jnp.float32(-1e29), top_idx, jnp.int32(-1))
        out_ref[0, 0, 0] = top_idx.astype(jnp.int32)

    # Keep w_in and out as [B, Sq, 1, ...] so BlockSpecs have bs1 == as1 == 1 and bs0 == as0
    w_in = (weights_f32 if weights_f32 is not None else jnp.ones((bsz, sq, n_heads), dtype=jnp.float32))[:, :, None, :]
    out_4d = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((bsz, sq, 1, k_topk), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            # Prefetch valid_k_counts [B, Sq] into SMEM (avoids illegal (1, 1) VMEM BlockSpec!)
            num_scalar_prefetch=1,
            grid=(bsz, sq),
            in_specs=[
                pl.BlockSpec((1, 1, n_heads, head_dim), lambda b, qi, _vl: (b, qi, 0, 0)),
                pl.BlockSpec((1, sk, head_dim), lambda b, qi, _vl: (b, 0, 0)),
                pl.BlockSpec((1, 1, 1, n_heads), lambda b, qi, _vl: (b, qi, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, 1, 1, k_topk), lambda b, qi, _vl: (b, qi, 0, 0)),
            scratch_shapes=[pltpu.VMEM((sk,), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(vlen_i32, q_f32, k_f32, w_in)
    return out_4d.reshape(bsz, sq, k_topk)


def qwen4_qsa_indexer(
    q_idx: jax.Array,
    k_idx: jax.Array,
    *,
    cos: Optional[jax.Array] = None,
    sin: Optional[jax.Array] = None,
    q_norm_weight: Optional[jax.Array] = None,
    k_norm_weight: Optional[jax.Array] = None,
    compressed_k_cache: Optional[jax.Array] = None,
    tail_k: Optional[jax.Array] = None,
    tail_cos: Optional[jax.Array] = None,
    tail_sin: Optional[jax.Array] = None,
    tail_len: Optional[jax.Array] = None,
    past_len: Optional[jax.Array] = None,
    compress_ratio: int = 4,
    budget: int = 2048,
    include_tail: bool = False,
    rms_eps: float = 1e-6,
    cached_indices: Optional[jax.Array] = None,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> Tuple[jax.Array, jax.Array, jax.Array, Optional[jax.Array], Optional[jax.Array], jax.Array]:
    """Qwen4 QSA compress-4 StreamIndex Top-K indexer (modeling_qwen4_moe.py parity).

    Compress pipeline:
      1. Concatenate retained `tail_k` (`tail_len` valid tokens) with incoming `k_idx`.
      2. Mean-pool every complete block of `compress_ratio` (4) tokens in FP32.
      3. Apply RMSNorm (`k_norm_weight`, `rms_eps`).
      4. Apply M-RoPE using the FIRST token's `(cos, sin)` in each block!
      5. Append newly completed blocks to `compressed_k_cache` and store remaining tail.
      6. Score blocks: `sum_h relu(q_h . k_comp) / sqrt(d_idx)`, causal mask.
      7. Select top `budget // compress_ratio` blocks (512 -> 2048 token indices, -1 pad).

    If `cached_indices` is provided (`index_share_for_mtp_iteration`), immediately
    reuses `cached_indices` and skips redundant scoring/top-k!

    Returns:
      (token_indices, compressed_k_cache, new_tail_k, new_tail_cos, new_tail_sin, new_tail_len)
    """
    bsz, sq, n_heads, d_idx = q_idx.shape
    sk_new = k_idx.shape[1]
    use_rope = cos is not None and sin is not None
    rope_dim = cos.shape[-1] if use_rope else 0

    if tail_k is None:
        tail_k = jnp.zeros((bsz, compress_ratio, d_idx), dtype=jnp.float32)
    else:
        tail_k = tail_k.astype(jnp.float32)
    if tail_len is None:
        tail_len = jnp.zeros((bsz,), dtype=jnp.int32)
    else:
        tail_len = tail_len.astype(jnp.int32)
    if past_len is None:
        past_len = tail_len
    else:
        past_len = past_len.astype(jnp.int32)

    if use_rope:
        if tail_cos is None:
            tail_cos = jnp.zeros((bsz, compress_ratio, rope_dim), dtype=jnp.float32)
        else:
            tail_cos = tail_cos.astype(jnp.float32)
        if tail_sin is None:
            tail_sin = jnp.zeros((bsz, compress_ratio, rope_dim), dtype=jnp.float32)
        else:
            tail_sin = tail_sin.astype(jnp.float32)

    # MTP index sharing fast-path: skip norm/RoPE/scoring/top-k completely!
    if cached_indices is not None:
        if compressed_k_cache is None:
            max_new_blocks = max(1, (compress_ratio + sk_new) // compress_ratio)
            compressed_k_cache = jnp.zeros((bsz, max_new_blocks, d_idx), dtype=jnp.float32)
        return cached_indices, compressed_k_cache, tail_k, tail_cos, tail_sin, tail_len

    # Normalize & RoPE queries
    q_f32 = _rmsnorm(q_idx, q_norm_weight, eps=rms_eps)
    if use_rope:
        q_f32 = apply_partial_rope(q_f32, cos, sin, has_head_dim=True)

    # Combine retained tail with new keys along sequence axis
    num_new_slots = (compress_ratio + sk_new + compress_ratio - 1) // compress_ratio
    win_len = num_new_slots * compress_ratio
    # Build per-batch combined window placing incoming k right after tail_len[b]
    k_in = k_idx.astype(jnp.float32)
    c_in = cos.astype(jnp.float32) if use_rope else jnp.zeros((bsz, sk_new, 0), dtype=jnp.float32)
    s_in = sin.astype(jnp.float32) if use_rope else jnp.zeros((bsz, sk_new, 0), dtype=jnp.float32)

    def _pack_batch(b):
        buf_k = jnp.zeros((win_len, d_idx), dtype=jnp.float32)
        buf_c = jnp.zeros((win_len, rope_dim), dtype=jnp.float32)
        buf_s = jnp.zeros((win_len, rope_dim), dtype=jnp.float32)
        t_len = tail_len[b]
        t_mask = jnp.arange(compress_ratio, dtype=jnp.int32) < t_len
        buf_k = buf_k.at[:compress_ratio].set(jnp.where(t_mask[:, None], tail_k[b], 0.0))
        if use_rope:
            buf_c = buf_c.at[:compress_ratio].set(jnp.where(t_mask[:, None], tail_cos[b], 0.0))
            buf_s = buf_s.at[:compress_ratio].set(jnp.where(t_mask[:, None], tail_sin[b], 0.0))

        # Scatter incoming k_idx[b] into [t_len : t_len + sk_new]
        dst = t_len + jnp.arange(sk_new, dtype=jnp.int32)
        buf_k = buf_k.at[dst].set(k_in[b])
        if use_rope:
            buf_c = buf_c.at[dst].set(c_in[b])
            buf_s = buf_s.at[dst].set(s_in[b])

        total_in_win = t_len + jnp.int32(sk_new)
        n_complete = total_in_win // compress_ratio
        rem = total_in_win % compress_ratio

        # Compress groups by FP32 mean -> RMSNorm -> M-RoPE at FIRST token of each block!
        k_groups = buf_k.reshape(num_new_slots, compress_ratio, d_idx)
        k_mean = jnp.mean(k_groups, axis=1)  # [num_new_slots, D]
        k_comp = _rmsnorm(k_mean, k_norm_weight, eps=rms_eps)
        if use_rope:
            c_first = buf_c.reshape(num_new_slots, compress_ratio, rope_dim)[:, 0, :]
            s_first = buf_s.reshape(num_new_slots, compress_ratio, rope_dim)[:, 0, :]
            k_comp = apply_partial_rope(k_comp, c_first, s_first, has_head_dim=False)

        # Extract updated tail starting at n_complete * compress_ratio
        tail_start = n_complete * compress_ratio
        new_tk = jax.lax.dynamic_slice(buf_k, (tail_start, 0), (compress_ratio, d_idx))
        r_mask = jnp.arange(compress_ratio, dtype=jnp.int32) < rem
        new_tk = jnp.where(r_mask[:, None], new_tk, 0.0)
        if use_rope:
            new_tc = jax.lax.dynamic_slice(buf_c, (tail_start, 0), (compress_ratio, rope_dim))
            new_ts = jax.lax.dynamic_slice(buf_s, (tail_start, 0), (compress_ratio, rope_dim))
            new_tc = jnp.where(r_mask[:, None], new_tc, 0.0)
            new_ts = jnp.where(r_mask[:, None], new_ts, 0.0)
        else:
            new_tc = jnp.zeros((compress_ratio, 0), dtype=jnp.float32)
            new_ts = jnp.zeros((compress_ratio, 0), dtype=jnp.float32)
        return k_comp, n_complete, new_tk, new_tc, new_ts, rem

    k_new_comp, n_new_complete, new_tail_k, new_tail_c, new_tail_s, new_tail_len = jax.vmap(_pack_batch)(
        jnp.arange(bsz, dtype=jnp.int32)
    )

    if compressed_k_cache is None:
        max_blocks = max(1, num_new_slots)
        compressed_k_cache = jnp.zeros((bsz, max_blocks, d_idx), dtype=jnp.float32)
    else:
        compressed_k_cache = compressed_k_cache.astype(jnp.float32)
    max_blocks = compressed_k_cache.shape[1]

    # Append newly completed blocks starting at past_blocks = (past_len - tail_len) // compress_ratio
    def _append_cache(b):
        past_blocks = (past_len[b] - tail_len[b]) // compress_ratio
        cache_row = compressed_k_cache[b]

        def _write_blk(j, c_r):
            return jax.lax.cond(
                (past_blocks + j) < max_blocks,
                lambda r: r.at[past_blocks + j].set(k_new_comp[b, j]),
                lambda r: r,
                c_r,
            )

        return jax.lax.fori_loop(0, n_new_complete[b], _write_blk, cache_row)

    updated_cache = jax.vmap(_append_cache)(jnp.arange(bsz, dtype=jnp.int32))

    # Causal block validity per query position: complete_groups = (past_len + q + 1) // compress_ratio
    q_abs = past_len[:, None] + jnp.arange(sq, dtype=jnp.int32)[None, :] + 1  # [B, Sq]
    complete_groups = jnp.minimum(q_abs // compress_ratio, max_blocks)  # [B, Sq]

    group_budget = max(1, budget // compress_ratio)
    k_grp_top = min(group_budget, max_blocks)
    scale = 1.0 / math.sqrt(d_idx)

    is_tpu = jax.default_backend() == "tpu"
    use_pallas = (
        ((mode == "pallas") or (mode == "auto" and is_tpu))
        and _HAS_PALLAS_TPU
        and max_blocks >= 32
        and max_blocks % 32 == 0
    )

    if use_pallas:
        top_groups = _streamindex_topk_pallas(
            q_f32, updated_cache, None, complete_groups, k_grp_top, scale, interpret=not is_tpu
        )
    else:
        # [B, Sq, H, D] x [B, max_blocks, D] -> [B, Sq, H, max_blocks]
        scores = jnp.einsum("bqhd,bkd->bqhk", q_f32, updated_cache)
        scores = jnp.sum(jax.nn.relu(scores), axis=-2) * jnp.float32(scale)  # [B, Sq, max_blocks]
        blk_ids = jnp.arange(max_blocks, dtype=jnp.int32)[None, None, :]
        valid_blk = blk_ids < complete_groups[:, :, None]
        scores = jnp.where(valid_blk, scores, jnp.float32(-1e30))
        top_vals, top_groups = jax.lax.top_k(scores, k_grp_top)
        top_groups = jnp.where(top_vals > jnp.float32(-1e29), top_groups, jnp.int32(-1))

    # Expand compressed block IDs to token indices [B, Sq, k_grp_top * compress_ratio]
    offsets = jnp.arange(compress_ratio, dtype=jnp.int32)[None, None, None, :]
    expanded = jnp.where(
        top_groups[:, :, :, None] >= 0,
        top_groups[:, :, :, None] * compress_ratio + offsets,
        jnp.int32(-1),
    ).reshape(bsz, sq, k_grp_top * compress_ratio)

    if expanded.shape[-1] < budget:
        expanded = jnp.pad(
            expanded,
            ((0, 0), (0, 0), (0, budget - expanded.shape[-1])),
            constant_values=jnp.int32(-1),
        )
    elif expanded.shape[-1] > budget:
        expanded = expanded[:, :, :budget]

    if include_tail:
        tail_offs = jnp.arange(compress_ratio - 1, dtype=jnp.int32)[None, None, :]
        tail_tok = complete_groups[:, :, None] * compress_ratio + tail_offs
        tail_tok = jnp.where(tail_tok < q_abs[:, :, None], tail_tok, jnp.int32(-1))
        expanded = jnp.concatenate([expanded, tail_tok], axis=-1)

    return (
        expanded.astype(jnp.int32),
        updated_cache,
        new_tail_k,
        (new_tail_c if use_rope else None),
        (new_tail_s if use_rope else None),
        new_tail_len,
    )


def mistral5_dsa_indexer(
    q_idx: jax.Array,
    k_idx: jax.Array,
    head_weights: jax.Array,
    *,
    k_norm_weight: Optional[jax.Array] = None,
    k_norm_bias: Optional[jax.Array] = None,
    k_cache: Optional[jax.Array] = None,
    past_len: Optional[jax.Array] = None,
    topk: int = 2048,
    norm_eps: float = 1e-6,
    cached_indices: Optional[jax.Array] = None,
    apply_k_norm: bool = True,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> Tuple[jax.Array, jax.Array]:
    """Mistral 5 DSA NoPE token-level StreamIndex Top-K (m5l5_indexer.py parity).

    Computes:
      k_normed = LayerNorm(k_idx, k_norm_weight, k_norm_bias, eps=norm_eps)
      weights_scale = (head_dim ** -0.5) * (n_heads ** -0.5)
      score[b, q, k] = sum_h relu(q[b, q, h] . k_normed[b, k]) * head_weights[b, q, h] * weights_scale
    Selects causal top-`topk` token indices (-1 padded when sequence < topk).

    If `cached_indices` is provided (`index_share_for_mtp_iteration`), returns it directly!

    Returns:
      (token_indices [B, Sq, topk], updated_k_cache [B, S_total, D_idx])
    """
    bsz, sq, n_heads, d_idx = q_idx.shape
    sk_new = k_idx.shape[1]
    if past_len is None:
        past_len = jnp.zeros((bsz,), dtype=jnp.int32)
    else:
        past_len = past_len.astype(jnp.int32)

    if cached_indices is not None:
        out_cache = k_idx.astype(jnp.float32) if k_cache is None else k_cache.astype(jnp.float32)
        return cached_indices, out_cache

    k_f32 = _layernorm(k_idx, k_norm_weight, k_norm_bias, eps=norm_eps) if apply_k_norm else k_idx.astype(jnp.float32)
    if k_cache is None:
        updated_cache = k_f32
    else:
        cache_f32 = k_cache.astype(jnp.float32)
        max_k = cache_f32.shape[1]

        def _append_k(b):
            start = past_len[b]
            row = cache_f32[b]

            def _w(j, r):
                return jax.lax.cond(
                    (start + j) < max_k,
                    lambda rr: rr.at[start + j].set(k_f32[b, j]),
                    lambda rr: rr,
                    r,
                )

            return jax.lax.fori_loop(0, sk_new, _w, row)

        updated_cache = jax.vmap(_append_k)(jnp.arange(bsz, dtype=jnp.int32))

    sk_total = updated_cache.shape[1]
    q_f32 = q_idx.astype(jnp.float32)
    w_f32 = head_weights.astype(jnp.float32)
    weights_scale = (d_idx**-0.5) * (n_heads**-0.5)

    valid_k_counts = jnp.minimum(past_len[:, None] + jnp.arange(sq, dtype=jnp.int32)[None, :] + 1, sk_total)
    k_sel = min(topk, sk_total)

    is_tpu = jax.default_backend() == "tpu"
    use_pallas = (
        ((mode == "pallas") or (mode == "auto" and is_tpu))
        and _HAS_PALLAS_TPU
        and sk_total >= 32
        and sk_total % 32 == 0
    )

    if use_pallas:
        top_idx = _streamindex_topk_pallas(
            q_f32, updated_cache, w_f32, valid_k_counts, k_sel, weights_scale, interpret=not is_tpu
        )
    else:
        dots = jax.nn.relu(jnp.einsum("bqhd,bkd->bqhk", q_f32, updated_cache))
        scores = jnp.sum(dots * (w_f32 * jnp.float32(weights_scale))[:, :, :, None], axis=-2)
        k_ids = jnp.arange(sk_total, dtype=jnp.int32)[None, None, :]
        valid_mask = k_ids < valid_k_counts[:, :, None]
        scores = jnp.where(valid_mask, scores, jnp.float32(-1e30))
        top_vals, top_idx = jax.lax.top_k(scores, k_sel)
        top_idx = jnp.where(top_vals > jnp.float32(-1e29), top_idx, jnp.int32(-1))

    if top_idx.shape[-1] < topk:
        top_idx = jnp.pad(
            top_idx,
            ((0, 0), (0, 0), (0, topk - top_idx.shape[-1])),
            constant_values=jnp.int32(-1),
        )
    return top_idx.astype(jnp.int32), updated_cache
