"""Comprehensive unit and numerical parity tests for `trill.kernels`."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.kernels import (
    E2M1_LUT_F32,
    QuantizedLinear,
    RpaCase,
    allocate_kv_cache,
    apply_partial_rope,
    causal_conv1d_fn,
    clamped_relu2,
    commit_candidate_state,
    compute_gdn_log_decay,
    dequantize_weight,
    expand_householder_updates,
    from_bf16,
    from_fp8_b128,
    from_muse_int4,
    from_mxfp4,
    from_nvfp4,
    fused_moe_resident,
    gdn_chunkwise_prefill,
    gdn_decode_mtp_verify,
    gdn_recurrent_reference,
    gdp_decode_mtp_verify,
    gdp_prefill,
    invert_unitriangular_block,
    kv_cache_shape,
    kv_cache_update,
    kv_packing_factor,
    mistral5_dsa_indexer,
    pack_fp8_b128,
    pack_int8_row,
    pack_mxfp4,
    pack_nvfp4,
    pack_w2_uint32,
    pack_w4_uint32,
    quant_matmul,
    qwen4_qsa_indexer,
    ragged_paged_attention,
    rms_norm_gated,
    select_rpa_case,
    swiglu,
    tiered_moe_indirect,
    topk_sigmoid_bias_router,
    topk_softmax_router,
)


def _key(seed: int):
    return jax.random.PRNGKey(seed)


# ===========================================================================
# 1. quant_matmul.py
# ===========================================================================

class TestQuantMatmul:
    def test_pytree_roundtrip_and_jit(self):
        rng = np.random.default_rng(0)
        w = jnp.asarray(rng.normal(scale=0.1, size=(128, 256)).astype(np.float32))
        x = jnp.asarray(rng.normal(scale=0.5, size=(4, 256)).astype(np.float32))
        ql_list = [
            from_bf16(w),
            pack_int8_row(w),
            pack_fp8_b128(w),
            pack_w4_uint32(w, group_size=128, symmetric=True),
            pack_w4_uint32(w, group_size=128, symmetric=False),
            pack_w2_uint32(w, group_size=128, symmetric=False),
            pack_nvfp4(w, group_size=16),
            pack_mxfp4(w, group_size=32),
        ]
        # Add muse_int4_g256
        packed_u8 = jnp.asarray(rng.integers(0, 256, size=(128, 128), dtype=np.uint8))
        sc_f16 = jnp.asarray(rng.uniform(0.01, 0.05, size=(128, 1)).astype(np.float16))
        off_f16 = jnp.asarray(rng.uniform(-8.0, -6.0, size=(128, 1)).astype(np.float16))
        ql_list.append(from_muse_int4(packed_u8, sc_f16, off_f16))

        fn = jax.jit(lambda a, q: quant_matmul(a, q, mode="jax"))
        for ql in ql_list:
            leaves, treedef = jax.tree_util.tree_flatten(ql)
            ql2 = jax.tree_util.tree_unflatten(treedef, leaves)
            assert ql2.scheme == ql.scheme
            assert ql2.out_features == ql.out_features
            assert ql2.in_features == ql.in_features
            y = fn(x, ql2)
            assert y.shape == (4, 128)
            assert y.dtype == jnp.bfloat16
            assert jnp.all(jnp.isfinite(y))

    def test_muse_int4_g256_exact_dequant_and_repack(self):
        rng = np.random.default_rng(1)
        n, k = 64, 512
        q_raw = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
        # Pack low_nibble_even_col explicitly in NumPy
        packed = (q_raw[:, 0::2] | (q_raw[:, 1::2] << 4)).astype(np.uint8)
        scale = rng.uniform(0.005, 0.05, size=(n, k // 256)).astype(np.float16)
        offset = rng.uniform(-8.5, -6.5, size=(n, k // 256)).astype(np.float16)
        expected = (
            q_raw.reshape(n, k // 256, 256).astype(np.float32)
            + offset.astype(np.float32)[:, :, None]
        ) * scale.astype(np.float32)[:, :, None]
        expected = expected.reshape(n, k)

        ql = from_muse_int4(jnp.asarray(packed), jnp.asarray(scale), jnp.asarray(offset))
        got = np.asarray(dequantize_weight(ql, dtype=jnp.float32))
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

        # Repack to TPU uint32 w4_g128 must be strictly lossless (float16 scale/offset preserved!)
        ql_w4 = from_muse_int4(jnp.asarray(packed), jnp.asarray(scale), jnp.asarray(offset), repack_to_w4=True)
        assert ql_w4.weight.dtype == jnp.uint32
        got_w4 = np.asarray(dequantize_weight(ql_w4, dtype=jnp.float32))
        np.testing.assert_allclose(got_w4, expected, rtol=1e-6, atol=1e-6)

    def test_mxfp4_e8m0_and_nvfp4_exact_dequant(self):
        rng = np.random.default_rng(2)
        n, k = 32, 128
        codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        lut = np.asarray(E2M1_LUT_F32, dtype=np.float32)

        # MXFP4 g32 with E8M0 including subnormal 0 byte
        e8m0 = rng.integers(120, 132, size=(n, k // 32), dtype=np.uint8)
        e8m0[0, 0] = 0
        expected_mx_sc = np.where(e8m0 == 0, 2.0**-127, 2.0 ** (e8m0.astype(np.int32) - 127)).astype(np.float32)
        expected_mx = (lut[codes].reshape(n, k // 32, 32) * expected_mx_sc[:, :, None]).reshape(n, k)
        ql_mx = from_mxfp4(jnp.asarray(packed), jnp.asarray(e8m0))
        got_mx = np.asarray(dequantize_weight(ql_mx, dtype=jnp.float32))
        np.testing.assert_allclose(got_mx, expected_mx, rtol=1e-6, atol=1e-6)

        # NVFP4 g16 with fp8_e4m3fn scale + global_scale
        sc_f32 = rng.uniform(0.1, 2.0, size=(n, k // 16)).astype(np.float32)
        sc_fp8 = jnp.asarray(sc_f32).astype(jnp.float8_e4m3fn)
        gsc = np.float32(0.037)
        expected_nv = (
            lut[codes].reshape(n, k // 16, 16)
            * np.asarray(sc_fp8.astype(jnp.float32))[:, :, None]
            * gsc
        ).reshape(n, k)
        ql_nv = from_nvfp4(jnp.asarray(packed), sc_fp8, jnp.asarray(gsc))
        got_nv = np.asarray(dequantize_weight(ql_nv, dtype=jnp.float32))
        np.testing.assert_allclose(got_nv, expected_nv, rtol=1e-6, atol=1e-6)

    def test_fp8_b128_non_multiple_dequant(self):
        rng = np.random.default_rng(3)
        n, k = 150, 300
        w = rng.normal(scale=0.5, size=(n, k)).astype(np.float32)
        ql = pack_fp8_b128(jnp.asarray(w), block_size=128)
        assert ql.weight.dtype == jnp.float8_e4m3fn
        assert ql.scale.shape == (2, 3)
        got = np.asarray(dequantize_weight(ql, dtype=jnp.float32))
        # E4M3 relative error is ~6-8% max per element, cosine sim very high
        cos = np.sum(got * w) / (np.linalg.norm(got) * np.linalg.norm(w))
        assert cos > 0.998

    def test_all_schemes_matmul_vs_reference_and_w4a16_vs_w4a8(self):
        rng = np.random.default_rng(4)
        n, k = 128, 256
        w_f32 = rng.normal(scale=0.05, size=(n, k)).astype(np.float32)
        x_dec = jnp.asarray(rng.normal(scale=0.5, size=(2, 4, k)).astype(np.float32), dtype=jnp.bfloat16)
        x_pref = jnp.asarray(rng.normal(scale=0.5, size=(320, k)).astype(np.float32), dtype=jnp.bfloat16)

        schemes = [
            from_bf16(jnp.asarray(w_f32)),
            pack_int8_row(jnp.asarray(w_f32)),
            pack_fp8_b128(jnp.asarray(w_f32)),
            pack_w4_uint32(jnp.asarray(w_f32), 128, symmetric=True, scale_dtype=jnp.float32),
            pack_w4_uint32(jnp.asarray(w_f32), 128, symmetric=False, scale_dtype=jnp.float32),
            pack_w2_uint32(jnp.asarray(w_f32), 128, symmetric=False, scale_dtype=jnp.float32),
            pack_nvfp4(jnp.asarray(w_f32), 16),
            pack_mxfp4(jnp.asarray(w_f32), 32),
        ]
        for ql in schemes:
            w_deq = dequantize_weight(ql, dtype=jnp.float32)
            ref_dec = jnp.dot(x_dec.astype(jnp.float32), w_deq.T).astype(jnp.bfloat16)
            got_dec = quant_matmul(x_dec, ql, mode="jax", prefer_int8_mxu=False)
            assert got_dec.shape == (2, 4, n)
            np.testing.assert_allclose(
                np.asarray(got_dec, dtype=np.float32),
                np.asarray(ref_dec, dtype=np.float32),
                atol=1e-2,
                rtol=2e-2,
            )

        # W4A16 vs W4A8-INT8 parity (symmetric, asymmetric, W8A8-INT8, W2A8-INT8)
        for ql in (schemes[1], schemes[3], schemes[4], schemes[5]):
            y_a16 = np.asarray(quant_matmul(x_pref, ql, mode="jax", prefer_int8_mxu=False), dtype=np.float32)
            y_a8 = np.asarray(quant_matmul(x_pref, ql, mode="jax", prefer_int8_mxu=True), dtype=np.float32)
            cos = np.sum(y_a16 * y_a8) / (np.linalg.norm(y_a16) * np.linalg.norm(y_a8))
            assert cos > 0.9995, f"Low cosine similarity {cos} for {ql.scheme}"
            max_rel = np.max(np.abs(y_a16 - y_a8)) / (np.max(np.abs(y_a16)) + 1e-6)
            assert max_rel < 0.03, f"Max rel error {max_rel} too high for {ql.scheme}"


# ===========================================================================
# 2. paged_attention.py
# ===========================================================================

def _naive_attention_ref(
    q: np.ndarray,
    k_seqs: list[np.ndarray],
    v_seqs: list[np.ndarray],
    cu_q_lens: np.ndarray,
    kv_lens: np.ndarray,
    *,
    scale: float,
    softcap: float | None = None,
    sliding_window: int | None = None,
    selected_token_indices: np.ndarray | None = None,
) -> np.ndarray:
    num_tokens, h_q, d = q.shape
    out = np.zeros((num_tokens, h_q, d), dtype=np.float32)
    b_max = len(kv_lens)
    for s in range(b_max):
        qs, qe = int(cu_q_lens[s]), int(cu_q_lens[s + 1])
        q_len = qe - qs
        if q_len <= 0:
            continue
        kv_len = int(kv_lens[s])
        k_s = k_seqs[s][:kv_len]
        v_s = v_seqs[s][:kv_len]
        n_rep = h_q // k_s.shape[1]
        k_exp = np.repeat(k_s, n_rep, axis=1)
        v_exp = np.repeat(v_s, n_rep, axis=1)
        for tl in range(q_len):
            tg = qs + tl
            q_pos = kv_len - q_len + tl
            logits = np.einsum("hd,khd->hk", q[tg].astype(np.float32), k_exp.astype(np.float32)) * scale
            if softcap is not None and softcap > 0:
                logits = softcap * np.tanh(logits / softcap)
            pos = np.arange(kv_len)
            mask = pos <= q_pos
            if sliding_window is not None:
                mask = mask & (pos > q_pos - sliding_window)
            if selected_token_indices is not None:
                sel = set(int(i) for i in selected_token_indices[tg] if 0 <= int(i) < kv_len)
                sel_mask = np.array([p in sel for p in pos], dtype=bool)
                mask = mask & sel_mask
            logits = np.where(mask[None, :], logits, -1e30)
            if not np.any(mask):
                continue
            m = np.max(logits, axis=-1, keepdims=True)
            e = np.exp(logits - m)
            p = e / np.sum(e, axis=-1, keepdims=True)
            out[tg] = np.einsum("hk,khd->hd", p, v_exp.astype(np.float32))
    return out


class TestPagedAttention:
    def test_packing_and_rpa_case(self):
        assert kv_packing_factor(jnp.bfloat16) == 2
        assert kv_packing_factor(jnp.int8) == 4
        assert kv_packing_factor(jnp.float8_e4m3fn) == 4
        assert kv_packing_factor(jnp.float32) == 1
        assert kv_cache_shape(10, 32, 2, 128, jnp.int8) == (10, 4, 128, 8, 4)
        assert select_rpa_case(jnp.array([2, 2, 2])) == RpaCase.DECODE
        assert select_rpa_case(jnp.array([1, 3, 3])) == RpaCase.PREFILL
        assert select_rpa_case(jnp.array([1, 2, 4])) == RpaCase.MIXED

    @pytest.mark.parametrize(
        "h_q,h_kv,head_dim,softcap",
        [
            (32, 2, 128, 20.0),  # Muse Glimmer 1.5
            (16, 2, 256, None),  # Qwen4 QSA
            (16, 1, 256, None),  # Mistral 5 DSA MQA
        ],
    )
    def test_rpa_mixed_batch_gqa_mqa_parity(self, h_q, h_kv, head_dim, softcap):
        rng = np.random.default_rng(10 + h_q + head_dim)
        page_size = 8
        b_max = 3
        num_pages = 32
        kv_lens_np = np.array([15, 19, 12], dtype=np.int32)
        q_lens_np = np.array([1, 19, 5], dtype=np.int32)  # decode, prefill, chunked mixed
        cu_q_np = np.concatenate([[0], np.cumsum(q_lens_np)]).astype(np.int32)
        total_q = int(cu_q_np[-1])

        # Shuffled non-contiguous physical page table
        perm = rng.permutation(num_pages).astype(np.int32)
        bt_np = np.full((b_max, 6), -1, dtype=np.int32)
        ptr = 0
        for s in range(b_max):
            n_pg = math.ceil(int(kv_lens_np[s]) / page_size)
            bt_np[s, :n_pg] = perm[ptr : ptr + n_pg]
            ptr += n_pg

        kv_cache, kv_scales = allocate_kv_cache(num_pages, page_size, h_kv, head_dim, jnp.bfloat16)
        k_seqs = [rng.normal(scale=0.3, size=(int(kv_lens_np[s]), h_kv, head_dim)).astype(np.float32) for s in range(b_max)]
        v_seqs = [rng.normal(scale=0.3, size=(int(kv_lens_np[s]), h_kv, head_dim)).astype(np.float32) for s in range(b_max)]

        # Pre-populate prefix tokens via kv_cache_update (leaving incoming query tokens to fused write!)
        pref_k, pref_v, pref_slots = [], [], []
        q_new_k, q_new_v = [], []
        for s in range(b_max):
            prefix_len = int(kv_lens_np[s] - q_lens_np[s])
            for pos in range(prefix_len):
                pref_k.append(k_seqs[s][pos])
                pref_v.append(v_seqs[s][pos])
                pref_slots.append(int(bt_np[s, pos // page_size]) * page_size + (pos % page_size))
            for pos in range(prefix_len, int(kv_lens_np[s])):
                q_new_k.append(k_seqs[s][pos])
                q_new_v.append(v_seqs[s][pos])
        # Append a -1 padding slot to test skip behavior
        pref_k.append(np.zeros((h_kv, head_dim), dtype=np.float32))
        pref_v.append(np.zeros((h_kv, head_dim), dtype=np.float32))
        pref_slots.append(-1)

        kv_cache, kv_scales = kv_cache_update(
            kv_cache,
            jnp.asarray(np.stack(pref_k), dtype=jnp.bfloat16),
            jnp.asarray(np.stack(pref_v), dtype=jnp.bfloat16),
            jnp.asarray(pref_slots, dtype=jnp.int32),
            kv_scales=kv_scales,
            mode="jax",
        )

        q_np = rng.normal(scale=0.3, size=(total_q, h_q, head_dim)).astype(np.float32)
        scale = head_dim**-0.5
        out, _, _ = ragged_paged_attention(
            jnp.asarray(q_np, dtype=jnp.float32),
            kv_cache,
            jnp.asarray(kv_lens_np),
            jnp.asarray(bt_np),
            jnp.asarray(cu_q_np),
            jnp.array([1, 2, 3], dtype=jnp.int32),
            k=jnp.asarray(np.stack(q_new_k), dtype=jnp.bfloat16),
            v=jnp.asarray(np.stack(q_new_v), dtype=jnp.bfloat16),
            kv_scales=kv_scales,
            scale=scale,
            softcap=softcap,
            mode="jax",
        )
        ref = _naive_attention_ref(q_np, k_seqs, v_seqs, cu_q_np, kv_lens_np, scale=scale, softcap=softcap)
        max_diff = float(np.max(np.abs(np.asarray(out) - ref)))
        assert max_diff < 5e-3, f"RPA mismatch: max_diff={max_diff}"

    @pytest.mark.parametrize("kv_dtype", [jnp.int8, jnp.float8_e4m3fn])
    def test_rpa_quantized_kv_cache_seq_on_lane(self, kv_dtype):
        rng = np.random.default_rng(20)
        page_size, h_q, h_kv, head_dim, seq_len = 8, 8, 2, 64, 20
        kv_cache, kv_scales = allocate_kv_cache(8, page_size, h_kv, head_dim, kv_dtype)
        k_np = rng.normal(scale=0.5, size=(seq_len, h_kv, head_dim)).astype(np.float32)
        v_np = rng.normal(scale=0.5, size=(seq_len, h_kv, head_dim)).astype(np.float32)
        q_np = rng.normal(scale=0.5, size=(seq_len, h_q, head_dim)).astype(np.float32)
        bt = jnp.array([[3, 1, 5]], dtype=jnp.int32)
        cu_q = jnp.array([0, seq_len], dtype=jnp.int32)
        kv_lens = jnp.array([seq_len], dtype=jnp.int32)
        out, kv_cache2, kv_scales2 = ragged_paged_attention(
            jnp.asarray(q_np),
            kv_cache,
            kv_lens,
            bt,
            cu_q,
            jnp.array([0, 1, 1], dtype=jnp.int32),
            k=jnp.asarray(k_np),
            v=jnp.asarray(v_np),
            kv_scales=kv_scales,
            mode="jax",
        )
        assert kv_cache2.dtype == kv_dtype
        assert kv_scales2 is not None
        ref = _naive_attention_ref(q_np, [k_np], [v_np], np.asarray(cu_q), np.asarray(kv_lens), scale=head_dim**-0.5)
        cos = float(np.sum(np.asarray(out) * ref) / (np.linalg.norm(np.asarray(out)) * np.linalg.norm(ref)))
        tol_diff = 0.03 if kv_dtype == jnp.int8 else 0.08
        assert cos > 0.995
        assert float(np.max(np.abs(np.asarray(out) - ref))) < tol_diff

    def test_rpa_sliding_window_and_sparse_topk(self):
        rng = np.random.default_rng(30)
        page_size, h_q, h_kv, head_dim, seq_len = 8, 8, 2, 64, 24
        k_np = rng.normal(scale=0.4, size=(seq_len, h_kv, head_dim)).astype(np.float32)
        v_np = rng.normal(scale=0.4, size=(seq_len, h_kv, head_dim)).astype(np.float32)
        q_np = rng.normal(scale=0.4, size=(seq_len, h_q, head_dim)).astype(np.float32)
        kv_cache, _ = allocate_kv_cache(8, page_size, h_kv, head_dim, jnp.float32)
        bt = jnp.array([[2, 5, 0]], dtype=jnp.int32)
        cu_q = jnp.array([0, seq_len], dtype=jnp.int32)
        kv_lens = jnp.array([seq_len], dtype=jnp.int32)
        dist = jnp.array([0, 1, 1], dtype=jnp.int32)

        # Sliding Window Attention (Muse Glimmer local layers)
        sw = 7
        out_swa, kv_filled, _ = ragged_paged_attention(
            jnp.asarray(q_np), kv_cache, kv_lens, bt, cu_q, dist,
            k=jnp.asarray(k_np), v=jnp.asarray(v_np), sliding_window=sw, mode="jax",
        )
        ref_swa = _naive_attention_ref(q_np, [k_np], [v_np], np.asarray(cu_q), np.asarray(kv_lens), scale=head_dim**-0.5, sliding_window=sw)
        np.testing.assert_allclose(np.asarray(out_swa), ref_swa, atol=1e-4, rtol=1e-4)

        # Sparse Top-K Attention (Qwen4 QSA / Mistral 5 DSA)
        top_k = 5
        sel = np.full((seq_len, top_k), -1, dtype=np.int32)
        for t in range(seq_len):
            avail = np.arange(t + 1, dtype=np.int32)
            pick = rng.choice(avail, size=min(top_k, len(avail)), replace=False)
            sel[t, : len(pick)] = pick
        out_sp, _, _ = ragged_paged_attention(
            jnp.asarray(q_np), kv_filled, kv_lens, bt, cu_q, dist,
            selected_token_indices=jnp.asarray(sel), mode="jax",
        )
        ref_sp = _naive_attention_ref(
            q_np, [k_np], [v_np], np.asarray(cu_q), np.asarray(kv_lens),
            scale=head_dim**-0.5, selected_token_indices=sel,
        )
        np.testing.assert_allclose(np.asarray(out_sp), ref_sp, atol=1e-4, rtol=1e-4)


# ===========================================================================
# 3. gdn.py
# ===========================================================================

class TestGDNAndGDP:
    def test_causal_conv1d_streaming_parity(self):
        rng = np.random.default_rng(40)
        x = jnp.asarray(rng.normal(size=(2, 17, 32)).astype(np.float32))
        w = jnp.asarray(rng.normal(scale=0.3, size=(32, 4)).astype(np.float32))
        y_full, s_full = causal_conv1d_fn(x, w, activation="silu")
        y1, s1 = causal_conv1d_fn(x[:, :7], w, activation="silu")
        y2, s2 = causal_conv1d_fn(x[:, 7:], w, conv_state=s1, activation="silu")
        np.testing.assert_allclose(np.asarray(jnp.concatenate([y1, y2], axis=1)), np.asarray(y_full), atol=1e-5)
        np.testing.assert_allclose(np.asarray(s2), np.asarray(s_full), atol=1e-5)

    @pytest.mark.parametrize("c", [1, 7, 16, 64, 128])
    def test_invert_unitriangular_block_pathological_and_random(self, c):
        rng = np.random.default_rng(50 + c)
        l_rand = np.tril(rng.normal(scale=0.25, size=(2, c, c)).astype(np.float32), k=-1)
        u_rand = l_rand + np.eye(c, dtype=np.float32)
        inv_rand = np.asarray(invert_unitriangular_block(jnp.asarray(u_rand)))
        eye = np.broadcast_to(np.eye(c, dtype=np.float32), (2, c, c))
        np.testing.assert_allclose(u_rand @ inv_rand, eye, atol=1e-4)

        # Pathological g=0, beta=1, identical k -> all-ones strictly lower triangle!
        # Naive Neumann doubling overflows (C(63,31) ~ 1e18); block inversion is exact!
        if c >= 64:
            u_path = np.tril(np.ones((1, c, c), dtype=np.float32))
            inv_path = np.asarray(invert_unitriangular_block(jnp.asarray(u_path)))
            assert np.all(np.isfinite(inv_path))
            np.testing.assert_allclose(u_path @ inv_path, np.eye(c, dtype=np.float32)[None], atol=1e-5)

    @pytest.mark.parametrize("chunk_size,seq_len", [(64, 93), (64, 128), (128, 128)])
    def test_gdn_chunkwise_wy_vs_sequential_exact(self, chunk_size, seq_len):
        rng = np.random.default_rng(60 + chunk_size + seq_len)
        bsz, h_k, h_v, d_k, d_v = 2, 2, 4, 32, 32
        q = jnp.asarray(rng.normal(size=(bsz, seq_len, h_k, d_k)).astype(np.float32))
        k = jnp.asarray(rng.normal(size=(bsz, seq_len, h_k, d_k)).astype(np.float32))
        v = jnp.asarray(rng.normal(size=(bsz, seq_len, h_v, d_v)).astype(np.float32))
        a = jnp.asarray(rng.normal(size=(bsz, seq_len, h_v)).astype(np.float32))
        a_log = jnp.asarray(rng.uniform(-2.0, 0.5, size=(h_v,)).astype(np.float32))
        dt_bias = jnp.asarray(rng.uniform(-1.0, 1.0, size=(h_v,)).astype(np.float32))
        g = compute_gdn_log_decay(a, a_log, dt_bias)
        beta = jax.nn.sigmoid(jnp.asarray(rng.normal(size=(bsz, seq_len, h_v)).astype(np.float32)))
        s0 = jnp.asarray(rng.normal(scale=0.1, size=(bsz, h_v, d_k, d_v)).astype(np.float32))

        out_ref, sf_ref, _ = gdn_recurrent_reference(q, k, v, g, beta, initial_state=s0, use_qk_l2norm=True)
        out_wy, sf_wy = gdn_chunkwise_prefill(
            q, k, v, g, beta, initial_state=s0, chunk_size=chunk_size, use_qk_l2norm=True, mode="jax"
        )
        np.testing.assert_allclose(np.asarray(out_wy), np.asarray(out_ref), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(sf_wy), np.asarray(sf_ref), atol=1e-4, rtol=1e-4)

    def test_gdn_mtp_verify_and_rollback(self):
        rng = np.random.default_rng(70)
        bsz, k_tok, h_k, h_v, d_k, d_v = 3, 5, 2, 4, 16, 16
        q = jnp.asarray(rng.normal(size=(bsz, k_tok, h_k, d_k)).astype(np.float32))
        k = jnp.asarray(rng.normal(size=(bsz, k_tok, h_k, d_k)).astype(np.float32))
        v = jnp.asarray(rng.normal(size=(bsz, k_tok, h_v, d_v)).astype(np.float32))
        g = -jnp.abs(jnp.asarray(rng.normal(scale=0.2, size=(bsz, k_tok, h_v)).astype(np.float32)))
        beta = jax.nn.sigmoid(jnp.asarray(rng.normal(size=(bsz, k_tok, h_v)).astype(np.float32)))
        s0 = jnp.asarray(rng.normal(scale=0.1, size=(bsz, h_v, d_k, d_v)).astype(np.float32))

        out, sf, cands = gdn_decode_mtp_verify(q, k, v, g, beta, initial_state=s0, mode="jax")
        assert cands.shape == (k_tok + 1, bsz, h_v, d_k, d_v)
        np.testing.assert_allclose(np.asarray(commit_candidate_state(cands, 0)), np.asarray(s0), atol=1e-6)
        np.testing.assert_allclose(np.asarray(commit_candidate_state(cands, k_tok)), np.asarray(sf), atol=1e-6)

        # Per-batch rollback: seq 0 accepts 1, seq 1 accepts 3, seq 2 accepts 0
        n_acc = jnp.array([1, 3, 0], dtype=jnp.int32)
        committed = commit_candidate_state(cands, n_acc)
        for b, na in enumerate([1, 3, 0]):
            if na == 0:
                np.testing.assert_allclose(np.asarray(committed[b]), np.asarray(s0[b]), atol=1e-6)
            else:
                _, sf_b, _ = gdn_recurrent_reference(
                    q[b : b + 1, :na], k[b : b + 1, :na], v[b : b + 1, :na],
                    g[b : b + 1, :na], beta[b : b + 1, :na], initial_state=s0[b : b + 1],
                )
                np.testing.assert_allclose(np.asarray(committed[b]), np.asarray(sf_b[0]), atol=1e-5)

    def test_gdp_h3_expansion_prefill_and_mtp_rollback_parity(self):
        rng = np.random.default_rng(80)
        bsz, seq_len, h_k, h_v, h_hh, d_k, d_v = 2, 24, 4, 4, 3, 16, 8
        q = jnp.asarray(rng.normal(size=(bsz, seq_len, h_k, d_k)).astype(np.float32))
        k = jnp.asarray(rng.normal(size=(bsz, seq_len, h_k, h_hh, d_k)).astype(np.float32))
        v = jnp.asarray(rng.normal(size=(bsz, seq_len, h_v, h_hh, d_v)).astype(np.float32))
        g = -jnp.abs(jnp.asarray(rng.normal(scale=0.15, size=(bsz, seq_len, h_v)).astype(np.float32)))
        beta = jax.nn.sigmoid(jnp.asarray(rng.normal(size=(bsz, seq_len, h_v, h_hh)).astype(np.float32)))
        s0 = jnp.asarray(rng.normal(scale=0.1, size=(bsz, h_v, d_k, d_v)).astype(np.float32))

        # Check expansion invariants: decay only at j=0, query only at j=H-1
        q_e, k_e, v_e, g_e, b_e = expand_householder_updates(q, k, v, g, beta)
        assert q_e.shape == (bsz, seq_len * h_hh, h_k, d_k)
        np.testing.assert_array_equal(np.asarray(g_e[:, 1::h_hh]), 0.0)
        np.testing.assert_array_equal(np.asarray(g_e[:, 2::h_hh]), 0.0)
        np.testing.assert_array_equal(np.asarray(q_e[:, 0::h_hh]), 0.0)
        np.testing.assert_array_equal(np.asarray(q_e[:, 1::h_hh]), 0.0)

        out_pre, sf_pre = gdp_prefill(q, k, v, g, beta, initial_state=s0, chunk_size=64, mode="jax")
        out_mtp, sf_mtp, cands = gdp_decode_mtp_verify(q, k, v, g, beta, initial_state=s0, mode="jax")
        assert cands.shape == (seq_len + 1, bsz, h_v, d_k, d_v)
        np.testing.assert_allclose(np.asarray(out_pre), np.asarray(out_mtp), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(sf_pre), np.asarray(sf_mtp), atol=1e-4, rtol=1e-4)
        # Verify token-boundary candidate at t=5 matches running GDP on [:5]
        _, sf_5, _ = gdp_decode_mtp_verify(q[:, :5], k[:, :5], v[:, :5], g[:, :5], beta[:, :5], initial_state=s0, mode="jax")
        np.testing.assert_allclose(np.asarray(commit_candidate_state(cands, 5)), np.asarray(sf_5), atol=1e-5)

        # rms_norm_gated smoke check
        z = jnp.asarray(rng.normal(size=out_pre.shape).astype(np.float32))
        w = jnp.ones((d_v,), dtype=jnp.float32)
        assert rms_norm_gated(out_pre, z, w, activation="sigmoid").shape == out_pre.shape
        assert rms_norm_gated(out_pre, z, w, activation="silu").shape == out_pre.shape


# ===========================================================================
# 4. moe.py
# ===========================================================================

def _naive_moe_ref(x, topk_ids, topk_weights, w1, w2, activation="swiglu", clamp_scale=16.0):
    t, k = x.shape
    out = np.zeros((t, k), dtype=np.float32)
    for ti in range(t):
        for r in range(topk_ids.shape[1]):
            e = int(topk_ids[ti, r])
            if e < 0:
                continue
            wt = float(topk_weights[ti, r])
            h = x[ti].astype(np.float32) @ w1[e].astype(np.float32)
            if activation == "swiglu":
                half = h.shape[-1] // 2
                g, u = h[:half], h[half:]
                h = (g / (1.0 + np.exp(-g))) * u
            else:
                cl = clamp_scale * np.tanh(h / clamp_scale)
                h = np.maximum(0.0, cl) ** 2
            out[ti] += wt * (h @ w2[e].astype(np.float32))
    return out


class TestMoE:
    def test_routers_and_activations(self):
        rng = np.random.default_rng(90)
        logits = jnp.asarray(rng.normal(size=(4, 16)).astype(np.float32))
        w_s, ids_s = topk_softmax_router(logits, 4, norm_topk_prob=True)
        np.testing.assert_allclose(np.asarray(jnp.sum(w_s, axis=-1)), np.ones(4), atol=1e-5)

        bias = jnp.asarray(rng.normal(scale=0.5, size=(16,)).astype(np.float32))
        w_m, ids_m = topk_sigmoid_bias_router(logits, bias, 4, routed_scale=3.16, bias_space="score")
        np.testing.assert_allclose(np.asarray(jnp.sum(w_m, axis=-1)), np.full(4, 3.16), atol=1e-4)
        # Ensure selected ids match sigmoid(logits) + bias, while weights exclude bias
        scores = 1.0 / (1.0 + np.exp(-np.asarray(logits)))
        expected_ids = np.argsort(-(scores + np.asarray(bias)), axis=-1)[:, :4]
        assert set(np.asarray(ids_m[0]).tolist()) == set(expected_ids[0].tolist())

        vals = jnp.array([-100.0, -1.0, 0.0, 2.0, 100.0], dtype=jnp.float32)
        cr = np.asarray(clamped_relu2(vals, clamp_scale=16.0))
        assert cr[0] == 0.0 and cr[1] == 0.0 and cr[2] == 0.0
        np.testing.assert_allclose(cr[4], (16.0 * math.tanh(100.0 / 16.0)) ** 2, atol=1e-4)
        assert swiglu(jnp.ones(4), jnp.ones(4)).shape == (4,)

    @pytest.mark.parametrize("activation", ["swiglu", "clamped_relu2"])
    def test_fused_moe_resident_parity(self, activation):
        rng = np.random.default_rng(100 if activation == "swiglu" else 101)
        t, k, inter, e_tot, top_k = 6, 32, 16, 8, 3
        w1_out = 2 * inter if activation == "swiglu" else inter
        x = rng.normal(scale=0.3, size=(t, k)).astype(np.float32)
        w1 = rng.normal(scale=0.2, size=(e_tot, k, w1_out)).astype(np.float32)
        w2 = rng.normal(scale=0.2, size=(e_tot, inter, k)).astype(np.float32)
        ids = np.array([rng.choice(e_tot - 2, size=top_k, replace=False) for _ in range(t)], dtype=np.int32)
        ids[-1, -1] = -1  # padding route
        weights = rng.uniform(0.1, 0.8, size=(t, top_k)).astype(np.float32)

        got = fused_moe_resident(
            jnp.asarray(x), jnp.asarray(ids), jnp.asarray(weights),
            jnp.asarray(w1), jnp.asarray(w2), activation=activation, mode="jax",
        )
        ref = _naive_moe_ref(x, ids, weights, w1, w2, activation=activation)
        np.testing.assert_allclose(np.asarray(got), ref, atol=1e-3, rtol=1e-3)

    def test_tiered_moe_indirect_hit_miss_skip_and_no_recompile(self):
        rng = np.random.default_rng(110)
        t, k, inter, e_tot, s_hot, top_k = 4, 32, 16, 12, 5, 3
        x = rng.normal(scale=0.3, size=(t, k)).astype(np.float32)
        w1_all = rng.normal(scale=0.2, size=(e_tot, k, 2 * inter)).astype(np.float32)
        w2_all = rng.normal(scale=0.2, size=(e_tot, inter, k)).astype(np.float32)
        ids = np.array([[0, 2, 7], [1, 3, 9], [2, 8, 10], [4, 5, 11]], dtype=np.int32)
        weights = np.array([[0.6, 0.3, 0.1], [0.5, 0.4, 0.1], [0.7, 0.25, 0.05], [0.5, 0.3, 0.2]], dtype=np.float32)

        # Put experts [0, 1, 2, 3, 4] in HBM slots [0..4]
        slot_map_1 = np.full(e_tot, -1, dtype=np.int32)
        for sl, e in enumerate([0, 1, 2, 3, 4]):
            slot_map_1[e] = sl
        slot_w1 = w1_all[[0, 1, 2, 3, 4]]
        slot_w2 = w2_all[[0, 1, 2, 3, 4]]

        jitted = jax.jit(
            lambda xx, ii, ww, sw1, sw2, sm, hm: tiered_moe_indirect(
                xx, ii, ww, sw1, sw2, sm, activation="swiglu", miss_skip_w=0.08, host_miss_outputs=hm, mode="jax"
            )
        )
        # Compute ground-truth per-pair outputs for host fallback test
        host_fb = np.zeros((t, top_k, k), dtype=np.float32)
        for ti in range(t):
            for r in range(top_k):
                e = ids[ti, r]
                h = x[ti] @ w1_all[e]
                g, u = h[:inter], h[inter:]
                host_fb[ti, r] = ((g / (1.0 + np.exp(-g))) * u) @ w2_all[e]

        res1 = jitted(
            jnp.asarray(x), jnp.asarray(ids), jnp.asarray(weights),
            jnp.asarray(slot_w1), jnp.asarray(slot_w2), jnp.asarray(slot_map_1), jnp.asarray(host_fb),
        )
        # Pair (2, 2): expert 10 (miss), weight=0.05 < miss_skip_w=0.08 -> skipped!
        assert bool(res1.skipped_mask[2, 2]) is True
        assert bool(res1.miss_mask[2, 2]) is False
        # Pair (0, 2): expert 7 (miss), weight=0.1 >= 0.08 -> non-skipped miss!
        assert bool(res1.miss_mask[0, 2]) is True
        assert bool(res1.miss_mask[0, 0]) is False
        np.testing.assert_array_equal(np.asarray(res1.routed_expert_ids), ids)

        # Output must match full resident ref minus skipped pair (2, 2)
        weights_masked = weights.copy()
        weights_masked[2, 2] = 0.0
        ref = _naive_moe_ref(x, ids, weights_masked, w1_all, w2_all, activation="swiglu")
        np.testing.assert_allclose(np.asarray(res1.output), ref, atol=1e-4, rtol=1e-4)

        # Zero XLA recompilation check when slot_map changes!
        cache_before = jitted._cache_size()
        slot_map_2 = np.full(e_tot, -1, dtype=np.int32)
        for sl, e in enumerate([7, 8, 9, 10, 11]):
            slot_map_2[e] = sl
        res2 = jitted(
            jnp.asarray(x), jnp.asarray(ids), jnp.asarray(weights),
            jnp.asarray(w1_all[[7, 8, 9, 10, 11]]), jnp.asarray(w2_all[[7, 8, 9, 10, 11]]),
            jnp.asarray(slot_map_2), jnp.asarray(host_fb),
        )
        assert jitted._cache_size() == cache_before
        assert bool(res2.miss_mask[0, 2]) is False  # expert 7 is now an HBM hit!


# ===========================================================================
# 5. sparse_indexer.py
# ===========================================================================

class TestSparseIndexer:
    def test_qwen4_qsa_indexer_streaming_and_mtp_share(self):
        rng = np.random.default_rng(120)
        bsz, seq_len, h_idx, d_idx, rope_dim = 2, 18, 4, 32, 8
        q = jnp.asarray(rng.normal(size=(bsz, seq_len, h_idx, d_idx)).astype(np.float32))
        k = jnp.asarray(rng.normal(size=(bsz, seq_len, d_idx)).astype(np.float32))
        angles = rng.uniform(0, 3.14, size=(bsz, seq_len, rope_dim)).astype(np.float32)
        cos = jnp.asarray(np.cos(angles))
        sin = jnp.asarray(np.sin(angles))
        qw = jnp.asarray(rng.uniform(0.8, 1.2, size=(d_idx,)).astype(np.float32))
        kw = jnp.asarray(rng.uniform(0.8, 1.2, size=(d_idx,)).astype(np.float32))

        # Full prefill pass (budget=12 -> 3 blocks of 4 tokens)
        idx_full, cache_full, tk_full, tc_full, ts_full, tl_full = qwen4_qsa_indexer(
            q, k, cos=cos, sin=sin, q_norm_weight=qw, k_norm_weight=kw,
            compress_ratio=4, budget=12, mode="jax",
        )
        assert idx_full.shape == (bsz, seq_len, 12)
        assert cache_full.shape[1] >= 4
        # 18 // 4 = 4 complete blocks, remainder tail_len = 2
        assert np.all(np.asarray(tl_full) == 2)

        # Verify compressed blocks match manual mean-FP32 -> RMSNorm -> first-token M-RoPE
        for blk in range(4):
            raw_blk = np.asarray(k[:, blk * 4 : (blk + 1) * 4]).mean(axis=1)
            rms = raw_blk / np.sqrt(np.mean(raw_blk**2, axis=-1, keepdims=True) + 1e-6) * np.asarray(kw)
            expected_blk = np.asarray(
                apply_partial_rope(jnp.asarray(rms)[:, None, :], cos[:, blk * 4 : blk * 4 + 1], sin[:, blk * 4 : blk * 4 + 1], has_head_dim=False)
            )[:, 0, :]
            np.testing.assert_allclose(np.asarray(cache_full[:, blk]), expected_blk, atol=1e-5)

        # Streaming 2-part split (10 + 8 = 18) must produce identical compressed cache & tail!
        cache_init = jnp.zeros((bsz, 8, d_idx), dtype=jnp.float32)
        _, c1, tk1, tc1, ts1, tl1 = qwen4_qsa_indexer(
            q[:, :10], k[:, :10], cos=cos[:, :10], sin=sin[:, :10],
            q_norm_weight=qw, k_norm_weight=kw,
            compressed_k_cache=cache_init, compress_ratio=4, budget=12, mode="jax",
        )
        idx2, c2, tk2, tc2, ts2, tl2 = qwen4_qsa_indexer(
            q[:, 10:], k[:, 10:], cos=cos[:, 10:], sin=sin[:, 10:],
            q_norm_weight=qw, k_norm_weight=kw,
            compressed_k_cache=c1, tail_k=tk1, tail_cos=tc1, tail_sin=ts1, tail_len=tl1,
            past_len=jnp.full((bsz,), 10, dtype=jnp.int32),
            compress_ratio=4, budget=12, mode="jax",
        )
        np.testing.assert_allclose(np.asarray(c2[:, :4]), np.asarray(cache_full[:, :4]), atol=1e-5)
        np.testing.assert_allclose(np.asarray(tk2), np.asarray(tk_full), atol=1e-5)
        assert np.all(np.asarray(tl2) == 2)
        # Verify selected token indices for last 8 queries match full pass (order of tied blocks may vary)
        for b in range(bsz):
            for qi in range(8):
                s_full = set(int(x) for x in np.asarray(idx_full[b, 10 + qi]) if x >= 0)
                s_str = set(int(x) for x in np.asarray(idx2[b, qi]) if x >= 0)
                assert s_full == s_str

        # MTP index_share_for_mtp_iteration pass-through
        idx_shared, *_ = qwen4_qsa_indexer(
            q, k, cos=cos, sin=sin, cached_indices=idx_full, compress_ratio=4, budget=12, mode="jax"
        )
        np.testing.assert_array_equal(np.asarray(idx_shared), np.asarray(idx_full))

    def test_mistral5_dsa_indexer_parity_and_mtp_share(self):
        rng = np.random.default_rng(130)
        bsz, seq_len, h_idx, d_idx, topk = 2, 16, 4, 32, 6
        q = jnp.asarray(rng.normal(size=(bsz, seq_len, h_idx, d_idx)).astype(np.float32))
        k = jnp.asarray(rng.normal(size=(bsz, seq_len, d_idx)).astype(np.float32))
        hw = jnp.asarray(rng.uniform(0.1, 1.5, size=(bsz, seq_len, h_idx)).astype(np.float32))
        kn_w = jnp.asarray(rng.uniform(0.8, 1.2, size=(d_idx,)).astype(np.float32))
        kn_b = jnp.asarray(rng.normal(scale=0.1, size=(d_idx,)).astype(np.float32))

        idx, kc = mistral5_dsa_indexer(
            q, k, hw, k_norm_weight=kn_w, k_norm_bias=kn_b, topk=topk, mode="jax"
        )
        assert idx.shape == (bsz, seq_len, topk)

        # Manual NumPy LayerNorm + weighted ReLU scoring reference
        k_np = np.asarray(k)
        k_mean = k_np.mean(axis=-1, keepdims=True)
        k_var = np.mean((k_np - k_mean) ** 2, axis=-1, keepdims=True)
        k_ln = (k_np - k_mean) / np.sqrt(k_var + 1e-6) * np.asarray(kn_w) + np.asarray(kn_b)
        np.testing.assert_allclose(np.asarray(kc), k_ln, atol=1e-5)

        scale = (d_idx**-0.5) * (h_idx**-0.5)
        dots = np.maximum(0.0, np.einsum("bqhd,bkd->bqhk", np.asarray(q), k_ln))
        scores = np.sum(dots * (np.asarray(hw) * scale)[:, :, :, None], axis=-2)
        for b in range(bsz):
            for qi in range(seq_len):
                valid_sc = np.where(np.arange(seq_len) <= qi, scores[b, qi], -1e30)
                k_eff = min(topk, qi + 1)
                top_ref = set(np.argsort(-valid_sc)[:k_eff].tolist())
                top_got = set(int(x) for x in np.asarray(idx[b, qi]) if x >= 0)
                assert top_got == top_ref

        # MTP pass-through
        idx_shared, _ = mistral5_dsa_indexer(q, k, hw, cached_indices=idx, topk=topk, mode="jax")
        np.testing.assert_array_equal(np.asarray(idx_shared), np.asarray(idx))
