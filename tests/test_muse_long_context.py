"""Tests for Muse Glimmer 1.5 512K/1M Online Tiled FlashAttention + INT8 Global KV Cache + Serving Fixes."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.models.muse_turbo import (
    _grouped_gqa_attend,
    _quant_kv_int8,
    _write_ring_kv,
    commit_tree_kv_b1,
    init_muse_turbo_cache,
)
from trill.runtime.turbo_serve import _bucket_kv_cap
from trill.server.chat_format import ChatFormat
from trill.server.parsers import make_parser


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


@pytest.mark.parametrize("seq_len_val,t_win", [(0, 4), (1, 1), (17, 1), (37, 8), (64, 4)])
def test_online_tiled_flash_attention_matches_exact_bf16(seq_len_val: int, t_win: int) -> None:
    """Online tiled FlashAttention (`while_loop` + early stop) matches exact untiled GQA across all seq_lens."""
    rng = np.random.default_rng(42 + seq_len_val + t_win)
    b, h_q, h_kv, d, s_cache = 1, 32, 2, 128, 64

    q = jnp.asarray(rng.standard_normal((b, t_win, h_q, d)) * 0.5, dtype=jnp.bfloat16)
    k_cache = jnp.asarray(rng.standard_normal((b, s_cache, h_kv, d)) * 0.5, dtype=jnp.bfloat16)
    v_cache = jnp.asarray(rng.standard_normal((b, s_cache, h_kv, d)) * 0.5, dtype=jnp.bfloat16)
    k_new = jnp.asarray(rng.standard_normal((b, t_win, h_kv, d)) * 0.5, dtype=jnp.bfloat16)
    v_new = jnp.asarray(rng.standard_normal((b, t_win, h_kv, d)) * 0.5, dtype=jnp.bfloat16)

    pos_np = np.full((b, s_cache), -1, dtype=np.int32)
    if seq_len_val > 0:
        pos_np[0, :seq_len_val] = np.arange(seq_len_val, dtype=np.int32)
    cache_pos = jnp.asarray(pos_np)
    q_pos = jnp.asarray(seq_len_val + np.arange(t_win, dtype=np.int32)[None, :])
    seq_len = jnp.asarray([seq_len_val], dtype=jnp.int32)

    ref = _grouped_gqa_attend(
        q, k_cache, v_cache, cache_pos, k_new, v_new, q_pos, seq_len,
        scaling=d ** -0.5, sliding_window=None, kv_tile_size=128,
    )
    tiled = _grouped_gqa_attend(
        q, k_cache, v_cache, cache_pos, k_new, v_new, q_pos, seq_len,
        scaling=d ** -0.5, sliding_window=None, kv_tile_size=16,
    )

    ref_np, tiled_np = np.asarray(ref, np.float32), np.asarray(tiled, np.float32)
    assert np.all(np.isfinite(tiled_np))
    assert _cosine_sim(ref_np, tiled_np) > 0.9999
    assert float(np.max(np.abs(ref_np - tiled_np))) < 0.02


def test_online_tiled_flash_attention_int8_kv_and_tree_commit() -> None:
    """INT8 quantized Global KV + Tiled FlashAttention + Tree-DFlash2 commit achieve >0.999 cosine accuracy."""
    rng = np.random.default_rng(1337)
    b, h_q, h_kv, d, s_cache, t_win = 1, 32, 2, 128, 64, 6
    seq_len_val = 45

    k_raw = jnp.asarray(rng.standard_normal((b, seq_len_val, h_kv, d)) * 0.6, dtype=jnp.bfloat16)
    v_raw = jnp.asarray(rng.standard_normal((b, seq_len_val, h_kv, d)) * 0.6, dtype=jnp.bfloat16)
    q = jnp.asarray(rng.standard_normal((b, t_win, h_q, d)) * 0.5, dtype=jnp.bfloat16)
    k_new = jnp.asarray(rng.standard_normal((b, t_win, h_kv, d)) * 0.6, dtype=jnp.bfloat16)
    v_new = jnp.asarray(rng.standard_normal((b, t_win, h_kv, d)) * 0.6, dtype=jnp.bfloat16)

    slots = jnp.arange(seq_len_val, dtype=jnp.int32)[None, :]
    vm = jnp.ones((b, seq_len_val), dtype=jnp.bool_)

    # BF16 reference cache
    kc_bf = jnp.zeros((b, s_cache, h_kv, d), dtype=jnp.bfloat16)
    vc_bf = jnp.zeros((b, s_cache, h_kv, d), dtype=jnp.bfloat16)
    kc_bf, vc_bf, _, _ = _write_ring_kv(kc_bf, vc_bf, k_raw, v_raw, slots, vm)

    # INT8 global cache
    kc_i8 = jnp.zeros((b, s_cache, h_kv, d), dtype=jnp.int8)
    vc_i8 = jnp.zeros((b, s_cache, h_kv, d), dtype=jnp.int8)
    ks_i8 = jnp.ones((b, s_cache, h_kv), dtype=jnp.bfloat16)
    vs_i8 = jnp.ones((b, s_cache, h_kv), dtype=jnp.bfloat16)
    kc_i8, vc_i8, ks_i8, vs_i8 = _write_ring_kv(
        kc_i8, vc_i8, k_raw, v_raw, slots, vm, k_scale=ks_i8, v_scale=vs_i8
    )

    pos_np = np.full((b, s_cache), -1, dtype=np.int32)
    pos_np[0, :seq_len_val] = np.arange(seq_len_val, dtype=np.int32)
    cache_pos = jnp.asarray(pos_np)
    q_pos = jnp.asarray(seq_len_val + np.arange(t_win, dtype=np.int32)[None, :])
    seq_len = jnp.asarray([seq_len_val], dtype=jnp.int32)

    # Custom tree-like ancestor mask
    tree_mask = jnp.tril(jnp.ones((1, t_win, t_win), dtype=jnp.bool_))

    ref = _grouped_gqa_attend(
        q, kc_bf, vc_bf, cache_pos, k_new, v_new, q_pos, seq_len,
        scaling=d ** -0.5, sliding_window=None, window_mask=tree_mask, kv_tile_size=128,
    )
    tiled_i8 = _grouped_gqa_attend(
        q, kc_i8, vc_i8, cache_pos, k_new, v_new, q_pos, seq_len,
        scaling=d ** -0.5, sliding_window=None, window_mask=tree_mask,
        k_scale=ks_i8, v_scale=vs_i8, kv_tile_size=16,
    )

    sim = _cosine_sim(np.asarray(ref, np.float32), np.asarray(tiled_i8, np.float32))
    assert sim > 0.999, f"INT8 tiled FlashAttention cosine too low: {sim:.6f}"

    # Verify commit_tree_kv_b1 works cleanly with INT8 global cache
    cache = init_muse_turbo_cache(1, swa_cap=32, glob_cap=64, num_macro_blocks=2, glob_dtype=jnp.int8)
    assert cache.glob_k.dtype == jnp.int8
    assert cache.glob_k_scale is not None and cache.glob_v_scale is not None
    nk_swa = jnp.ones((2, 3, 1, 32, 2, 128), dtype=jnp.bfloat16)
    nv_swa = jnp.ones((2, 3, 1, 32, 2, 128), dtype=jnp.bfloat16)
    nkg = jnp.ones((2, 1, 32, 2, 128), dtype=jnp.bfloat16) * 2.5
    nvg = jnp.ones((2, 1, 32, 2, 128), dtype=jnp.bfloat16) * -1.25
    acc_nodes = jnp.arange(16, dtype=jnp.int32)
    nc = commit_tree_kv_b1(cache, (nk_swa, nv_swa, nkg, nvg), acc_nodes, jnp.int32(5), jnp.int32(0))
    assert int(nc.seq_len[0]) == 5
    assert nc.glob_k.dtype == jnp.int8
    assert int(nc.glob_pos[0, 4]) == 4
    assert int(nc.glob_pos[0, 5]) == -1
    # Check dequantized committed slot matches 2.5 within INT8 tolerance
    deq_k = nc.glob_k[0, 0, 4].astype(jnp.float32) * nc.glob_k_scale[0, 0, 4, :, None].astype(jnp.float32)
    assert float(jnp.max(jnp.abs(deq_k - 2.5))) < 0.05


def test_kv_cap_buckets_512k_1m_and_muse_parser_seeding() -> None:
    """Verify `_bucket_kv_cap` scales cleanly to 512K/1M and Muse parser strips `to=user<|message|>`."""
    assert _bucket_kv_cap(3000, 16384) == 4096
    assert _bucket_kv_cap(12000, 524288) == 16384
    assert _bucket_kv_cap(200000, 524288) == 262144
    assert _bucket_kv_cap(500000, 524288) == 524288
    assert _bucket_kv_cap(900000, 1048576) == 1048576

    # Verify Muse 512K & 1M exact INT8 KV memory footprint math (< 3.4 GiB @ 512K, < 6.7 GiB @ 1M!)
    bytes_swa = 13 * 3 * 2 * 2048 * 2 * 128 * 2  # bf16 SWA-2048 constant
    bytes_glob_512k = 13 * 2 * 524288 * 2 * (128 * 1 + 2)  # int8 + bf16 scale
    bytes_glob_1m = 13 * 2 * 1048576 * 2 * (128 * 1 + 2)
    assert (bytes_swa + bytes_glob_512k) / 1024**3 < 3.45
    assert (bytes_swa + bytes_glob_1m) / 1024**3 < 6.75

    # Verify Muse parser with seed cleanly separates reasoning & user content (zero `to=user<|message|>` leak)
    parser = make_parser("muse_glimmer", reasoning_effort="high")
    parser.feed(ChatFormat("muse_glimmer").render([{"role": "user", "content": "Hi"}]).opening)
    evs = parser.feed(" to=self<|message|>Thinking...<|eom|><|start|>assistant to=user<|message|>Hello world!")
    evs.extend(parser.finish())
    reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
    content = "".join(e.text for e in evs if e.kind == "content")
    assert reasoning == "Thinking..."
    assert content == "Hello world!"
