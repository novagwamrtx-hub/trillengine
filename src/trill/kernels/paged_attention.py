"""Ragged Paged Attention v3 (RPA v3) with seq_on_lane 32-bit packed KV caches.

Supports:
  - RpaCase dispatch (DECODE / PREFILL / MIXED) driven by distribution: i32[3]
  - seq_on_lane 32-bit packed KV layout:
      [num_pages, 2 * num_kv_heads, head_dim, page_size // kv_packing, kv_packing]
    where kv_packing = 2 (BF16/FP16), 4 (INT8/FP8 E4M3), or 1 (FP32)
  - Fused in-place kv_cache_update (Pallas input_output_aliases on TPU)
  - Sliding Window Attention (e.g., sliding_window=2048 for Muse Glimmer 1.5)
  - Sparse Top-K Attention (selected_token_indices for Qwen4 QSA / Mistral 5 DSA)
  - GQA/MQA (32/2 Muse, 16/2 Qwen4, 16/1 Mistral 5), head_dim 128/256, optional softcap
"""
from __future__ import annotations

from enum import IntEnum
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
_NEG_INF = -1e30


class RpaCase(IntEnum):
    """RPA v3 phase dispatch categories driven by distribution: i32[3]."""

    DECODE = 0
    PREFILL = 1
    MIXED = 2


def kv_packing_factor(dtype) -> int:
    """Number of KV elements packed per 32-bit TPU lane word."""
    dt = jnp.dtype(dtype)
    if dt in (jnp.float32, jnp.int32, jnp.uint32):
        return 1
    if dt in (jnp.bfloat16, jnp.float16, jnp.int16, jnp.uint16):
        return 2
    if dt in (jnp.int8, jnp.uint8, jnp.float8_e4m3fn, jnp.float8_e5m2):
        return 4
    raise ValueError(f"Unsupported KV cache dtype: {dt}")


def kv_cache_shape(
    num_pages: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype=jnp.bfloat16,
) -> Tuple[int, int, int, int, int]:
    """Canonical seq_on_lane 32-bit packed KV cache shape for a single layer."""
    pack = kv_packing_factor(dtype)
    if page_size % pack != 0:
        raise ValueError(f"page_size={page_size} must be divisible by kv_packing={pack} for {dtype}")
    return (num_pages, 2 * num_kv_heads, head_dim, page_size // pack, pack)


def allocate_kv_cache(
    num_pages: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype=jnp.bfloat16,
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """Allocate zeroed seq_on_lane KV cache and optional per-token-per-head scales."""
    shape = kv_cache_shape(num_pages, page_size, num_kv_heads, head_dim, dtype)
    kv_cache = jnp.zeros(shape, dtype=dtype)
    dt = jnp.dtype(dtype)
    if dt in (jnp.int8, jnp.float8_e4m3fn, jnp.float8_e5m2):
        kv_scales = jnp.ones((num_pages, 2 * num_kv_heads, page_size), dtype=jnp.float32)
    else:
        kv_scales = None
    return kv_cache, kv_scales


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


def _kv_quant_params(dtype) -> Tuple[bool, float]:
    dt = jnp.dtype(dtype)
    if dt == jnp.int8:
        return True, 127.0
    if dt == jnp.float8_e4m3fn:
        return True, 448.0
    if dt == jnp.float8_e5m2:
        return True, 57344.0
    return False, 1.0


def _quantize_kv_vec(vec: jax.Array, cache_dtype) -> Tuple[jax.Array, jax.Array]:
    """Quantize [T, H_kv, D] vector per (token, head) to int8/fp8 (or cast for bf16/f32)."""
    is_quant, qmax = _kv_quant_params(cache_dtype)
    if not is_quant:
        return vec.astype(cache_dtype), jnp.ones(vec.shape[:-1], dtype=jnp.float32)
    v_f32 = vec.astype(jnp.float32)
    amax = jnp.max(jnp.abs(v_f32), axis=-1)  # [T, H_kv]
    scale = jnp.where(amax > 0.0, amax / jnp.float32(qmax), jnp.float32(1.0))
    q = jnp.clip(v_f32 / scale[..., None], -qmax, qmax)
    if jnp.dtype(cache_dtype) == jnp.int8:
        q = jnp.round(q)
    return q.astype(cache_dtype), scale


def _build_slot_mapping(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    page_size: int,
    num_tokens: int,
    sliding_window: Optional[int] = None,
) -> jax.Array:
    """Compute physical KV slot index per flattened query token (-1 for padding)."""
    b_max = kv_lens.shape[0]
    max_pages = block_tables.shape[1]
    tok_idx = jnp.arange(num_tokens, dtype=jnp.int32)
    total_valid = cu_q_lens[b_max]
    # Find owning sequence s: last index where cu_q_lens[s] <= tok_idx
    seq_ids = jnp.sum(cu_q_lens[None, :b_max] <= tok_idx[:, None], axis=-1).astype(jnp.int32) - 1
    seq_ids = jnp.clip(seq_ids, 0, b_max - 1)
    q_start = cu_q_lens[seq_ids]
    q_end = cu_q_lens[seq_ids + 1]
    q_len = q_end - q_start
    local_q = tok_idx - q_start
    abs_pos = kv_lens[seq_ids] - q_len + local_q
    logical_page = abs_pos // page_size
    if sliding_window is not None:
        # Support ring-wrapped SWA block tables when logical_page exceeds max_pages
        logical_page = jnp.where(
            logical_page >= max_pages,
            logical_page % max_pages,
            logical_page,
        )
    else:
        logical_page = jnp.clip(logical_page, 0, max_pages - 1)
    phys_page = block_tables[seq_ids, logical_page]
    page_off = abs_pos % page_size
    slot = phys_page * page_size + page_off
    valid = (tok_idx < total_valid) & (abs_pos >= 0) & (phys_page >= 0)
    return jnp.where(valid, slot, jnp.int32(-1))


def kv_cache_update(
    kv_cache: jax.Array,
    k: jax.Array,
    v: jax.Array,
    slot_mapping: jax.Array,
    kv_scales: Optional[jax.Array] = None,
    *,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """Write new K/V tokens [T, H_kv, D] into seq_on_lane packed KV cache.

    Uses Pallas `input_output_aliases` on TPU for zero-copy in-place HBM write,
    and functional `.at[].set()` (compatible with `donate_argnums`) on CPU.
    """
    num_pages, kv_x2, head_dim, words_per_page, pack = kv_cache.shape
    page_size = words_per_page * pack
    num_kv_heads = kv_x2 // 2
    num_tokens = k.shape[0]
    cache_dtype = kv_cache.dtype
    is_quant, _ = _kv_quant_params(cache_dtype)

    k_q, k_sc = _quantize_kv_vec(k, cache_dtype)  # [T, H_kv, D], [T, H_kv]
    v_q, v_sc = _quantize_kv_vec(v, cache_dtype)

    is_tpu = jax.default_backend() == "tpu"
    use_pallas = mode == "pallas" and _HAS_PALLAS_TPU
    if mode == "pallas" and not _HAS_PALLAS_TPU:
        raise RuntimeError("Pallas TPU backend is not available in this JAX environment")

    sc_smem_ok = (not is_quant) or (k_sc.size <= 65536 and v_sc.size <= 65536)
    page_vmem_bytes = kv_x2 * head_dim * page_size * jnp.dtype(cache_dtype).itemsize
    if use_pallas and num_tokens > 0 and sc_smem_ok and page_vmem_bytes <= 32 * 1024 * 1024 and (not is_tpu or words_per_page % 128 == 0):
        # Fused in-place Pallas DMA page read-modify-write via input_output_aliases + async_copy.
        # Avoids illegal direct HBM indexing and strided sub-word HBM DMAs on Mosaic TPU.
        def _write_kernel(
            slots_smem,
            ks_smem,
            vs_smem,
            k_hbm,
            v_hbm,
            kv_in_hbm,
            sc_in_hbm,
            kv_out_hbm,
            sc_out_hbm,
            page_vmem,
            k_vmem,
            v_vmem,
            sc_page_vmem,
            dma_sems,
        ):
            del kv_in_hbm, sc_in_hbm
            tok = pl.program_id(0)
            slot = slots_smem[tok]

            @pl.when(slot >= 0)
            def _do_write():
                pg = jnp.clip(slot // page_size, 0, num_pages - 1)
                off = slot % page_size
                w_idx = off // pack
                lane = off % pack
                c_pg = pltpu.async_copy(kv_out_hbm.at[pg], page_vmem, dma_sems.at[0])
                c_k = pltpu.async_copy(k_hbm.at[tok], k_vmem, dma_sems.at[1])
                c_v = pltpu.async_copy(v_hbm.at[tok], v_vmem, dma_sems.at[2])
                c_pg.wait()
                c_k.wait()
                c_v.wait()
                for h in range(num_kv_heads):
                    page_vmem[2 * h, :, w_idx, lane] = k_vmem[h]
                    page_vmem[2 * h + 1, :, w_idx, lane] = v_vmem[h]
                pltpu.async_copy(page_vmem, kv_out_hbm.at[pg], dma_sems.at[0]).wait()
                if is_quant:
                    pltpu.async_copy(sc_out_hbm.at[pg], sc_page_vmem, dma_sems.at[3]).wait()
                    for h in range(num_kv_heads):
                        sc_page_vmem[2 * h, off] = ks_smem[tok, h]
                        sc_page_vmem[2 * h + 1, off] = vs_smem[tok, h]
                    pltpu.async_copy(sc_page_vmem, sc_out_hbm.at[pg], dma_sems.at[3]).wait()

        sc_in = kv_scales if (is_quant and kv_scales is not None) else jnp.ones((num_pages, kv_x2, page_size), dtype=jnp.float32)
        sc_scratch_shape = (kv_x2, page_size) if is_quant else (1, 1)
        updated_kv, updated_sc = pl.pallas_call(
            _write_kernel,
            out_shape=(
                jax.ShapeDtypeStruct(kv_cache.shape, kv_cache.dtype),
                jax.ShapeDtypeStruct(sc_in.shape, sc_in.dtype),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(num_tokens,),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                scratch_shapes=[
                    pltpu.VMEM((kv_x2, head_dim, words_per_page, pack), cache_dtype),
                    pltpu.VMEM((num_kv_heads, head_dim), cache_dtype),
                    pltpu.VMEM((num_kv_heads, head_dim), cache_dtype),
                    pltpu.VMEM(sc_scratch_shape, jnp.float32),
                    pltpu.SemaphoreType.DMA((4,)),
                ],
            ),
            # Args: 0=slot_mapping, 1=k_sc, 2=v_sc (prefetched), 3=k_q, 4=v_q, 5=kv_cache, 6=sc_in
            input_output_aliases={5: 0, 6: 1},
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
            ),
            interpret=_interpret_arg(not is_tpu),
        )(slot_mapping, k_sc, v_sc, k_q, v_q, kv_cache, sc_in)
        return updated_kv, (updated_sc if is_quant else kv_scales)

    # Functional JAX path (safe for CPU, TPU fallback, and donate_argnums)
    valid = slot_mapping >= 0
    safe_slot = jnp.where(valid, slot_mapping, jnp.int32(0))
    pg = safe_slot // page_size
    off = safe_slot % page_size
    w_idx = off // pack
    lane = off % pack

    def _scatter_one(carry, tok):
        cache_c, sc_c = carry

        def _write(c_s):
            cc, ss = c_s
            p = pg[tok]
            o = off[tok]
            wi = w_idx[tok]
            ln = lane[tok]
            # Write all KV heads for token `tok`: K at 0::2, V at 1::2
            cc = cc.at[p, 0:kv_x2:2, :, wi, ln].set(k_q[tok])
            cc = cc.at[p, 1:kv_x2:2, :, wi, ln].set(v_q[tok])
            if is_quant and ss is not None:
                ss = ss.at[p, 0:kv_x2:2, o].set(k_sc[tok])
                ss = ss.at[p, 1:kv_x2:2, o].set(v_sc[tok])
            return cc, ss

        return jax.lax.cond(valid[tok], _write, lambda cs: cs, (cache_c, sc_c)), None

    (updated_kv, updated_sc), _ = jax.lax.scan(
        _scatter_one,
        (kv_cache, kv_scales),
        jnp.arange(num_tokens, dtype=jnp.int32),
    )
    return updated_kv, updated_sc


def _gather_kv_positions(
    kv_cache: jax.Array,
    kv_scales: Optional[jax.Array],
    block_table_row: jax.Array,
    positions: jax.Array,
    *,
    sliding_window: Optional[int] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Gather and dequantize K, V [P, H_kv, D] in FP32 for a sequence's token positions."""
    _, kv_x2, head_dim, words_per_page, pack = kv_cache.shape
    page_size = words_per_page * pack
    max_pages = block_table_row.shape[0]
    num_kv_heads = kv_x2 // 2
    is_quant, _ = _kv_quant_params(kv_cache.dtype)

    safe_pos = jnp.maximum(positions, jnp.int32(0))
    logical_pg = safe_pos // page_size
    if sliding_window is not None:
        logical_pg = jnp.where(logical_pg >= max_pages, logical_pg % max_pages, logical_pg)
    else:
        logical_pg = jnp.clip(logical_pg, 0, max_pages - 1)
    phys_pg = jnp.clip(block_table_row[logical_pg], 0, kv_cache.shape[0] - 1)
    off = safe_pos % page_size
    wi = off // pack
    ln = off % pack

    # Gather [P, kv_x2, D]
    gathered = kv_cache[phys_pg, :, :, wi, ln].astype(jnp.float32)  # [P, 2*H_kv, D]
    if is_quant and kv_scales is not None:
        sc = kv_scales[phys_pg, :, off].astype(jnp.float32)  # [P, 2*H_kv]
        gathered = gathered * sc[:, :, None]

    k_out = gathered[:, 0:kv_x2:2, :]  # [P, H_kv, D]
    v_out = gathered[:, 1:kv_x2:2, :]  # [P, H_kv, D]
    return k_out, v_out


def _attention_logits(
    q_seq: jax.Array,
    k_pos: jax.Array,
    scale: float,
    softcap: Optional[float],
) -> jax.Array:
    """Compute FP32 GQA/MQA attention logits [Q, H_q, P] from q [Q, H_q, D], k [P, H_kv, D]."""
    num_q_heads = q_seq.shape[1]
    num_kv_heads = k_pos.shape[1]
    n_rep = num_q_heads // num_kv_heads
    if n_rep > 1:
        k_exp = jnp.repeat(k_pos, n_rep, axis=1)
    else:
        k_exp = k_pos
    logits = jnp.einsum("qhd,khd->qhk", q_seq.astype(jnp.float32), k_exp.astype(jnp.float32)) * jnp.float32(scale)
    if softcap is not None and softcap > 0.0:
        cap = jnp.float32(softcap)
        logits = cap * jnp.tanh(logits / cap)
    return logits


def _weighted_v_sum(probs: jax.Array, v_pos: jax.Array) -> jax.Array:
    """Compute FP32 GQA/MQA weighted sum [Q, H_q, D] from probs [Q, H_q, P], v [P, H_kv, D]."""
    num_q_heads = probs.shape[1]
    num_kv_heads = v_pos.shape[1]
    n_rep = num_q_heads // num_kv_heads
    if n_rep > 1:
        v_exp = jnp.repeat(v_pos, n_rep, axis=1)
    else:
        v_exp = v_pos
    return jnp.einsum("qhk,khd->qhd", probs.astype(jnp.float32), v_exp.astype(jnp.float32))


def _rpa_v3_jax(
    q: jax.Array,
    kv_cache: jax.Array,
    kv_scales: Optional[jax.Array],
    kv_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    scale: float,
    softcap: Optional[float],
    sliding_window: Optional[int],
    selected_token_indices: Optional[jax.Array],
    bkv_sz: int,
) -> jax.Array:
    """Exact pure-JAX reference RPA v3 (online softmax, dense/SWA/sparse, GQA/MQA)."""
    num_tokens, num_q_heads, head_dim = q.shape
    num_pages, kv_x2, _, words_per_page, pack = kv_cache.shape
    page_size = words_per_page * pack
    b_max = kv_lens.shape[0]
    out_dtype = q.dtype
    out = jnp.zeros((num_tokens, num_q_heads, head_dim), dtype=jnp.float32)

    mixed_end = distribution[2]
    max_seq_iter = jnp.minimum(mixed_end, jnp.int32(b_max))

    def _run_seq(s, out_acc):
        q_start = cu_q_lens[s]
        q_end = cu_q_lens[s + 1]
        q_len = q_end - q_start
        kv_len = kv_lens[s]
        bt_row = block_tables[s]

        def _process_token(t_local, acc_t):
            t_global = q_start + t_local
            q_tok = q[t_global][None, :, :]  # [1, H_q, D]
            q_pos = kv_len - q_len + t_local

            if selected_token_indices is not None:
                # Sparse Top-K Attention: attend ONLY to selected positions
                sel = selected_token_indices[t_global]  # [top_k]
                valid = (sel >= 0) & (sel < kv_len) & (sel <= q_pos)
                if sliding_window is not None:
                    valid = valid & (sel > q_pos - sliding_window)
                k_sel, v_sel = _gather_kv_positions(kv_cache, kv_scales, bt_row, sel, sliding_window=sliding_window)
                logits = _attention_logits(q_tok, k_sel, scale, softcap)  # [1, H_q, top_k]
                logits = jnp.where(valid[None, None, :], logits, jnp.float32(_NEG_INF))
                m_max = jnp.max(logits, axis=-1, keepdims=True)
                has_valid = jnp.any(valid)
                exp_l = jnp.where(
                    has_valid,
                    jnp.exp(logits - jnp.where(has_valid, m_max, jnp.float32(0.0))),
                    jnp.float32(0.0),
                )
                denom = jnp.sum(exp_l, axis=-1, keepdims=True)
                probs = jnp.where(denom > 0.0, exp_l / jnp.maximum(denom, jnp.float32(1e-30)), jnp.float32(0.0))
                res = _weighted_v_sum(probs, v_sel)[0]
                return acc_t.at[t_global].set(res)

            # Dense or Sliding Window Attention with chunked online softmax (tile = bkv_sz)
            if sliding_window is not None:
                kv_begin = jnp.maximum(jnp.int32(0), q_pos - jnp.int32(sliding_window) + 1)
            else:
                kv_begin = jnp.int32(0)
            kv_end = jnp.minimum(kv_len, q_pos + 1)
            span = jnp.maximum(jnp.int32(0), kv_end - kv_begin)
            num_blocks = (span + bkv_sz - 1) // bkv_sz
            offs = jnp.arange(bkv_sz, dtype=jnp.int32)

            m_init = jnp.full((num_q_heads,), jnp.float32(_NEG_INF), dtype=jnp.float32)
            l_init = jnp.zeros((num_q_heads,), dtype=jnp.float32)
            o_init = jnp.zeros((num_q_heads, head_dim), dtype=jnp.float32)

            def _kv_step(blk, state):
                m_prev, l_prev, o_prev = state
                pos_blk = kv_begin + blk * bkv_sz + offs
                valid = (pos_blk >= kv_begin) & (pos_blk < kv_end)
                k_blk, v_blk = _gather_kv_positions(kv_cache, kv_scales, bt_row, pos_blk, sliding_window=sliding_window)
                logits = _attention_logits(q_tok, k_blk, scale, softcap)[0]  # [H_q, bkv_sz]
                logits = jnp.where(valid[None, :], logits, jnp.float32(_NEG_INF))
                m_blk = jnp.max(logits, axis=-1)
                m_new = jnp.maximum(m_prev, m_blk)
                alpha = jnp.exp(m_prev - m_new)
                p_blk = jnp.exp(logits - m_new[:, None])
                p_blk = jnp.where(valid[None, :], p_blk, jnp.float32(0.0))
                l_new = l_prev * alpha + jnp.sum(p_blk, axis=-1)
                o_blk = _weighted_v_sum(p_blk[None, :, :], v_blk)[0]  # [H_q, D]
                o_new = o_prev * alpha[:, None] + o_blk
                return (m_new, l_new, o_new)

            _, l_fin, o_fin = jax.lax.fori_loop(0, num_blocks, _kv_step, (m_init, l_init, o_init))
            res = jnp.where(
                l_fin[:, None] > 0.0,
                o_fin / jnp.maximum(l_fin[:, None], jnp.float32(1e-30)),
                jnp.float32(0.0),
            )
            return acc_t.at[t_global].set(res)

        return jax.lax.cond(
            (q_len > 0) & (kv_len > 0),
            lambda a: jax.lax.fori_loop(0, q_len, _process_token, a),
            lambda a: a,
            out_acc,
        )

    out = jax.lax.fori_loop(0, max_seq_iter, _run_seq, out)
    return out.astype(out_dtype)


def _rpa_v3_pallas_tpu(
    q: jax.Array,
    kv_cache: jax.Array,
    kv_scales: Optional[jax.Array],
    kv_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    scale: float,
    softcap: Optional[float],
    sliding_window: Optional[int],
    selected_token_indices: Optional[jax.Array],
    interpret: bool = False,
) -> jax.Array:
    """Pallas TPU v6e-1 RPA v3 kernel with SMEM-prefetched metadata and VMEM double-buffering.

    Falls back to the fused-JIT JAX kernel for dynamic sparse gather or unaligned tiny shapes
    until sparse page-gather VMEM pipeline is selected on TPU.
    """
    num_tokens, num_q_heads, head_dim = q.shape
    num_pages, kv_x2, _, words_per_page, pack = kv_cache.shape
    page_size = words_per_page * pack
    num_kv_heads = kv_x2 // 2
    n_rep = num_q_heads // num_kv_heads
    is_quant, _ = _kv_quant_params(kv_cache.dtype)
    kv_db_bytes = 2 * kv_x2 * head_dim * page_size * jnp.dtype(kv_cache.dtype).itemsize

    if (
        selected_token_indices is not None
        or head_dim % 128 != 0
        or num_tokens == 0
        or kv_db_bytes > 32 * 1024 * 1024
        or (is_quant and kv_scales is None)
    ):
        return _rpa_v3_jax(
            q,
            kv_cache,
            kv_scales,
            kv_lens,
            block_tables,
            cu_q_lens,
            distribution,
            scale=scale,
            softcap=softcap,
            sliding_window=sliding_window,
            selected_token_indices=selected_token_indices,
            bkv_sz=min(128, max(page_size, 16)),
        )

    # Pallas TPU Ragged Paged Attention kernel:
    # - Prefetch cu_q_lens, kv_lens, block_tables, distribution into 1 MiB SMEM!
    # - Stream one page at a time from HBM into VMEM (seq_on_lane layout).
    # - Accumulate online softmax (m, l, o) in FP32 inside VMEM.
    b_max, max_pages = block_tables.shape
    sc_buf = kv_scales if (is_quant and kv_scales is not None) else jnp.ones((1, 1, 1), dtype=jnp.float32)
    sc_vmem_shape = (2, kv_x2, page_size) if is_quant else (2, 1, 1)

    def _rpa_kernel(
        cu_q_ref,
        kv_lens_ref,
        bt_ref,
        dist_ref,
        q_ref,
        kv_hbm_ref,
        sc_hbm_ref,
        out_ref,
        kv_vmem_x2,
        sc_vmem_x2,
        kv_dma_sems,
        sc_dma_sems,
        m_vmem,
        l_vmem,
        o_vmem,
    ):
        del dist_ref
        tok = pl.program_id(0)
        # Resolve sequence index via SMEM scan
        seq_id = jnp.int32(0)
        for s in range(b_max):
            seq_id = jnp.where(cu_q_ref[s] <= tok, jnp.int32(s), seq_id)
        q_start = cu_q_ref[seq_id]
        q_end = cu_q_ref[seq_id + 1]
        q_len = q_end - q_start
        kv_len = kv_lens_ref[seq_id]
        q_pos = kv_len - q_len + (tok - q_start)
        valid_tok = tok < cu_q_ref[b_max]

        m_vmem[...] = jnp.full_like(m_vmem, _NEG_INF)
        l_vmem[...] = jnp.zeros_like(l_vmem)
        o_vmem[...] = jnp.zeros_like(o_vmem)
        q_f32 = q_ref[0, :, :].astype(jnp.float32)

        kv_begin = jnp.int32(0) if sliding_window is None else jnp.maximum(jnp.int32(0), q_pos - jnp.int32(sliding_window) + 1)
        kv_end = jnp.minimum(kv_len, q_pos + 1)
        first_pg = jnp.maximum(jnp.int32(0), kv_begin) // page_size
        last_pg = jnp.maximum(first_pg, jnp.maximum(jnp.int32(0), kv_end - 1) // page_size)
        num_pgs = last_pg - first_pg + 1
        page_offs = jnp.arange(page_size, dtype=jnp.int32)

        def _phys_page(pg_idx):
            logical_pg = (pg_idx % max_pages) if sliding_window is not None else jnp.clip(pg_idx, 0, max_pages - 1)
            return jnp.clip(bt_ref[seq_id, logical_pg], 0, num_pages - 1)

        def _issue_prefetch(pg_idx, buf_idx):
            phys_pg = _phys_page(pg_idx)
            pltpu.make_async_copy(kv_hbm_ref.at[phys_pg], kv_vmem_x2.at[buf_idx], kv_dma_sems.at[buf_idx]).start()
            if is_quant:
                pltpu.make_async_copy(sc_hbm_ref.at[phys_pg], sc_vmem_x2.at[buf_idx], sc_dma_sems.at[buf_idx]).start()

        def _wait_prefetch(pg_idx, buf_idx):
            phys_pg = _phys_page(pg_idx)
            pltpu.make_async_copy(kv_hbm_ref.at[phys_pg], kv_vmem_x2.at[buf_idx], kv_dma_sems.at[buf_idx]).wait()
            if is_quant:
                pltpu.make_async_copy(sc_hbm_ref.at[phys_pg], sc_vmem_x2.at[buf_idx], sc_dma_sems.at[buf_idx]).wait()

        @pl.when(valid_tok & (kv_end > kv_begin))
        def _run_double_buffered():
            _issue_prefetch(first_pg, jnp.int32(0))

            def _page_body(step, _):
                pg_idx = first_pg + step
                cur = step & 1
                nxt = 1 - cur

                # Kick off async DMA for next page while computing current page!
                @pl.when(step + 1 < num_pgs)
                def _prefetch_next():
                    _issue_prefetch(pg_idx + 1, nxt)

                _wait_prefetch(pg_idx, cur)
                kv_pg = kv_vmem_x2[cur].astype(jnp.float32).reshape(kv_x2, head_dim, page_size)
                if is_quant:
                    sc_pg = sc_vmem_x2[cur].astype(jnp.float32)
                    kv_pg = kv_pg * sc_pg[:, None, :]
                kv_pg_pair = kv_pg.reshape(kv_x2 // 2, 2, head_dim, page_size)
                k_pg = jnp.transpose(kv_pg_pair[:, 0], (2, 0, 1))
                v_pg = jnp.transpose(kv_pg_pair[:, 1], (2, 0, 1))
                if n_rep > 1:
                    k_pg = jnp.repeat(k_pg, n_rep, axis=1)
                    v_pg = jnp.repeat(v_pg, n_rep, axis=1)

                pos_pg = pg_idx * page_size + page_offs
                mask = valid_tok & (pos_pg >= kv_begin) & (pos_pg < kv_end)
                logits = jnp.einsum("hd,khd->hk", q_f32, k_pg) * jnp.float32(scale)
                if softcap is not None and softcap > 0.0:
                    cap = jnp.float32(softcap)
                    logits = cap * jnp.tanh(logits / cap)
                logits = jnp.where(mask[None, :], logits, jnp.float32(_NEG_INF))

                m_prev = m_vmem[...]
                m_blk = jnp.max(logits, axis=-1)
                m_new = jnp.maximum(m_prev, m_blk)
                alpha = jnp.exp(m_prev - m_new)
                p_blk = jnp.where(mask[None, :], jnp.exp(logits - m_new[:, None]), jnp.float32(0.0))
                m_vmem[...] = m_new
                l_vmem[...] = l_vmem[...] * alpha + jnp.sum(p_blk, axis=-1)
                o_vmem[...] = o_vmem[...] * alpha[:, None] + jnp.einsum("hk,khd->hd", p_blk, v_pg)

            jax.lax.fori_loop(0, num_pgs, lambda i, _: (_page_body(i, None), None)[1], None)

        l_fin = l_vmem[...]
        res = jnp.where(l_fin[:, None] > 0.0, o_vmem[...] / jnp.maximum(l_fin[:, None], jnp.float32(1e-30)), jnp.float32(0.0))
        out_ref[0, :, :] = res.astype(out_ref.dtype)

    return pl.pallas_call(
        _rpa_kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(num_tokens,),
            in_specs=[
                pl.BlockSpec((1, num_q_heads, head_dim), lambda tok, *_: (tok, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec((1, num_q_heads, head_dim), lambda tok, *_: (tok, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, kv_x2, head_dim, words_per_page, pack), kv_cache.dtype),
                pltpu.VMEM(sc_vmem_shape, jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM((num_q_heads,), jnp.float32),
                pltpu.VMEM((num_q_heads,), jnp.float32),
                pltpu.VMEM((num_q_heads, head_dim), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(cu_q_lens, kv_lens, block_tables, distribution, q, kv_cache, sc_buf)


def select_rpa_case(distribution: jax.Array) -> RpaCase:
    """Inspect host-side distribution=[decode_end, prefill_end, mixed_end] for dispatch info."""
    d_end, p_end, m_end = int(distribution[0]), int(distribution[1]), int(distribution[2])
    if m_end > p_end:
        return RpaCase.MIXED
    if p_end > d_end:
        return RpaCase.PREFILL
    return RpaCase.DECODE


def ragged_paged_attention(
    q: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    k: Optional[jax.Array] = None,
    v: Optional[jax.Array] = None,
    kv_scales: Optional[jax.Array] = None,
    scale: Optional[float] = None,
    softcap: Optional[float] = None,
    sliding_window: Optional[int] = None,
    selected_token_indices: Optional[jax.Array] = None,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> Tuple[jax.Array, jax.Array, Optional[jax.Array]]:
    """Ragged Paged Attention v3 with fused optional KV write.

    Args:
      q: [T, num_q_heads, head_dim]
      kv_cache: seq_on_lane [num_pages, 2*H_kv, head_dim, page_size//pack, pack]
      kv_lens: i32[B_max] total KV lengths AFTER appending current segment
      block_tables: i32[B_max, max_pages] physical page IDs
      cu_q_lens: i32[B_max + 1] cumulative query token offsets
      distribution: i32[3] = [decode_end, prefill_end, mixed_end]
      k, v: optional new K/V tokens [T, H_kv, head_dim] to write into kv_cache
      kv_scales: optional [num_pages, 2*H_kv, page_size] FP32 scales for INT8/FP8 KV
      scale: attention logit scale (defaults to head_dim ** -0.5)
      softcap: optional tanh logit softcap
      sliding_window: optional local window width (e.g., 2048 for Muse Glimmer)
      selected_token_indices: optional i32[T, top_k] absolute positions for sparse attn
      mode: "auto" | "pallas" | "jax"

    Returns:
      (attn_out [T, H_q, head_dim], updated_kv_cache, updated_kv_scales)
    """
    num_tokens, _, head_dim = q.shape
    _, _, _, words_per_page, pack = kv_cache.shape
    page_size = words_per_page * pack
    attn_scale = float(head_dim**-0.5) if scale is None else float(scale)

    if k is not None and v is not None:
        slot_mapping = _build_slot_mapping(
            cu_q_lens=cu_q_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
            page_size=page_size,
            num_tokens=num_tokens,
            sliding_window=sliding_window,
        )
        kv_cache, kv_scales = kv_cache_update(
            kv_cache, k, v, slot_mapping, kv_scales=kv_scales, mode=mode
        )

    is_tpu = jax.default_backend() == "tpu"
    use_pallas = mode == "pallas" and _HAS_PALLAS_TPU
    if mode == "pallas" and not _HAS_PALLAS_TPU:
        raise RuntimeError("Pallas TPU backend is not available in this JAX environment")

    if use_pallas:
        out = _rpa_v3_pallas_tpu(
            q,
            kv_cache,
            kv_scales,
            kv_lens,
            block_tables,
            cu_q_lens,
            distribution,
            scale=attn_scale,
            softcap=softcap,
            sliding_window=sliding_window,
            selected_token_indices=selected_token_indices,
            interpret=not is_tpu,
        )
    else:
        bkv_sz = min(128, max(page_size, 16))
        out = _rpa_v3_jax(
            q,
            kv_cache,
            kv_scales,
            kv_lens,
            block_tables,
            cu_q_lens,
            distribution,
            scale=attn_scale,
            softcap=softcap,
            sliding_window=sliding_window,
            selected_token_indices=selected_token_indices,
            bkv_sz=bkv_sz,
        )
    return out, kv_cache, kv_scales
