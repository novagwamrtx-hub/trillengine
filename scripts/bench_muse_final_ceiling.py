"""DEFINITIVE FINAL Muse Glimmer 1.5 Ceiling Benchmark on LIVE `tpu-v6e1` (0s load from `_CACHED_MUSE`!):

Benchmarks the COMPLETE All-Star Muse Glimmer 1.5 stack:
  1. Certifies Astra's `build_optimal_tree_b1` + `verify_optimal_tree_b1` latency on TPU v6e-1 (<0.15ms gate!).
  2. Real chat-templated B=1 single-stream across Code, Math, JSON, Explain:
     - Linear DFlash-2 (M=16, W8 conv + approx_max_k + precomputed mask_vec)
     - Astra Globally Optimal Tree-DFlash2: M=24, M=32 (tau=1.0 & 0.7), M=48 (tau=1.0), M=64 (tau=1.0)!
  3. Batched Multi-Stream DFlash-2 (`B=4 x 16 = M=64`, `B=8 x 16 = M=128`) real end-to-end tok/s!
"""
from __future__ import annotations

import importlib
import os
import sys
import time

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
sys.path.insert(0, "/content/trill-engine/src")

import jax
import jax.numpy as jnp
import numpy as np

import trill.models.muse_turbo as _mt
importlib.reload(_mt)
from trill.models.muse_turbo import (
    MuseTurboCache,
    W8RowLinear,
    _apply_rope_bthd,
    _compute_rope_cos_sin,
    _dflash2_grouped_conv,
    _rms_norm,
    build_optimal_tree_b1,
    commit_tree_kv_b1,
    dflash2_commit_context,
    embed_lookup_fast,
    init_dflash2_cache,
    init_muse_turbo_cache,
    lm_head_forward,
    load_muse_turbo_from_hf,
    muse_turbo_forward,
    quantize_bf16_kn_to_w8,
    verify_optimal_tree_b1,
    w4a8_linear,
)
from trill.weights.adapter import load_tokenizer


_G = globals()
if "_CACHED_MUSE" not in _G:
    _G["_CACHED_MUSE"] = load_muse_turbo_from_hf(
        "/content/models/muse-int4", "/content/models/muse-dflash2", scale_dtype=jnp.bfloat16
    )
cfg, params, df_params = _G["_CACHED_MUSE"]
df_cfg = cfg.dflash
tok = load_tokenizer("/content/models/muse-int4")

mask_vec = embed_lookup_fast(jnp.asarray([[df_cfg.mask_token_id]], dtype=jnp.int32), params.embed_tokens)
a_conv_w8 = jax.vmap(quantize_bf16_kn_to_w8)(df_params.layers.attn_conv_proj)
m_conv_w8 = jax.vmap(quantize_bf16_kn_to_w8)(df_params.layers.mlp_conv_proj)

def _w8_lin(x_btd, w8):
    b, t, d = x_btd.shape
    x2 = x_btd.reshape(-1, d)
    xf = x2.astype(jnp.float32)
    am = jnp.max(jnp.abs(xf), axis=-1)
    xsc = jnp.where(am > 0.0, am / 127.0, 1.0)
    xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
    y = jnp.dot(xq, w8.w_i8, preferred_element_type=jnp.int32).astype(jnp.float32) * (xsc[:, None] * w8.scale[None, :])
    return y.reshape(b, t, -1)

# ------------------------------------------------------------------
# 1. CERTIFY ASTRA'S TREE BUILD + VERIFY TPU LATENCY (<0.15 ms gate!)
# ------------------------------------------------------------------
print("=== 1. CERTIFYING ASTRA OPTIMAL TREE BUILD + VERIFY LATENCY ON TPU v6e-1 ===", flush=True)
key = jax.random.PRNGKey(0)
ci_d = jax.random.randint(key, (15, 16), 0, 200000, dtype=jnp.int32)
lat_d = jax.random.normal(key, (15, 16, 16), dtype=jnp.float32)
for M in (16, 24, 32, 48, 64):
    lgt_d = jax.random.normal(key, (M, 202048), dtype=jnp.float32)
    @jax.jit
    def _bt(a, p, c, l):
        return build_optimal_tree_b1(a, p, c, l, tree_size=M, tau=1.0)
    o = _bt(jnp.int32(5), jnp.int32(10), ci_d, lat_d); jax.block_until_ready(o)
    for _ in range(10): o = _bt(jnp.int32(5), jnp.int32(10), ci_d, lat_d)
    jax.block_until_ready(o)
    t0 = time.perf_counter()
    for _ in range(100): o = _bt(jnp.int32(5), jnp.int32(10), ci_d, lat_d)
    jax.block_until_ready(o)
    ms_b = (time.perf_counter() - t0) * 1e3 / 100

    tids, _, _, pidx = o
    @jax.jit
    def _vt(lg, ti, pi):
        return verify_optimal_tree_b1(lg, ti, pi)
    ov = _vt(lgt_d, tids, pidx); jax.block_until_ready(ov)
    for _ in range(10): ov = _vt(lgt_d, tids, pidx)
    jax.block_until_ready(ov)
    t0 = time.perf_counter()
    for _ in range(100): ov = _vt(lgt_d, tids, pidx)
    jax.block_until_ready(ov)
    ms_v = (time.perf_counter() - t0) * 1e3 / 100
    print(f"  M={M:2d}: build_optimal_tree_b1={ms_b:.3f} ms | verify_optimal_tree_b1(incl 202k argmax)={ms_v:.3f} ms", flush=True)

# ------------------------------------------------------------------
# 2. TURBO DFLASH-2 HELPER (W8 conv + precomputed mask + approx_max_k!)
# ------------------------------------------------------------------
def _turbo_dflash2_lattice(dp, emb, mvec, ac_w8, mc_w8, anc, apos, dc, head):
    b = anc.shape[0]
    blk = 16
    block_pos = apos[:, None] + jnp.arange(blk, dtype=jnp.int32)[None, :]
    anc_e = embed_lookup_fast(anc[:, None], emb)
    x = jnp.concatenate([anc_e, jnp.broadcast_to(mvec, (b, blk - 1, 6656))], axis=1)
    cos_b, sin_b = _compute_rope_cos_sin(block_pos, 128, df_cfg.rope_theta)

    def _body(cx, xs):
        lw, ck, cv, acw, mcw = xs
        xn = _rms_norm(cx, lw.in_norm, 1e-5)
        ca = _w8_lin(xn, acw).reshape(b, blk, 2, 2, 416)
        qkv = w4a8_linear(_dflash2_grouped_conv(xn, ca[:, :, 0], lw.attn_conv_base[0], 16), lw.qkv_proj, min_m=b * blk)
        q = _apply_rope_bthd(_rms_norm(qkv[..., :4096].reshape(b, blk, 32, 128), lw.q_norm, 1e-5), cos_b, sin_b)
        kb = _apply_rope_bthd(_rms_norm(qkv[..., 4096:5120].reshape(b, blk, 8, 128), lw.k_norm, 1e-5), cos_b, sin_b)
        vb = qkv[..., 5120:].reshape(b, blk, 8, 128)
        qg = (q.reshape(b, blk, 8, 4, 128).astype(jnp.float32) * (128.0 ** -0.5)).astype(jnp.bfloat16)
        sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck, preferred_element_type=jnp.float32)
        ctx_ok = (dc.ctx_pos[:, None, :] >= 0) & (dc.ctx_pos[:, None, :] < apos[:, None, None]) & ((block_pos[:, :, None] - dc.ctx_pos[:, None, :]) < 2048)
        sc_ctx = jnp.where(ctx_ok[:, :, None, None, :], sc_ctx, -1e30)
        sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb, preferred_element_type=jnp.float32)
        ma = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
        ec, eb = jnp.exp(sc_ctx - ma), jnp.exp(sc_blk - ma)
        dn = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(eb, axis=-1, keepdims=True) + 1e-12
        ao = (jnp.einsum("bthgs,bshd->bthgd", (ec/dn).astype(jnp.bfloat16), cv, preferred_element_type=jnp.float32) +
              jnp.einsum("bthgs,bshd->bthgd", (eb/dn).astype(jnp.bfloat16), vb, preferred_element_type=jnp.float32)).reshape(b, blk, 4096).astype(cx.dtype)
        x1 = cx + _dflash2_grouped_conv(w4a8_linear(ao, lw.o_proj, min_m=b * blk), ca[:, :, 1], lw.attn_conv_base[1], 16)
        x2n = _rms_norm(x1, lw.post_norm, 1e-5)
        cm = _w8_lin(x2n, mcw).reshape(b, blk, 2, 2, 416)
        gu = w4a8_linear(_dflash2_grouped_conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0], 16), lw.gate_up, min_m=b * blk)
        ma2 = (jax.nn.silu(gu[..., :19968].astype(jnp.float32)) * gu[..., 19968:].astype(jnp.float32)).astype(x1.dtype)
        return x1 + _dflash2_grouped_conv(w4a8_linear(ma2, lw.down, min_m=b * blk), cm[:, :, 1], lw.mlp_conv_base[1], 16), None

    xo, _ = jax.lax.scan(_body, x, (dp.layers, dc.ctx_k, dc.ctx_v, ac_w8, mc_w8))
    hd = _rms_norm(xo[:, 1:, :], dp.norm, 1e-5)
    lg = lm_head_forward(hd, head, min_m=max(16, b * 15))
    ul, ci = jax.lax.approx_max_k(lg, 16, recall_target=0.99)
    sel_h = jnp.dot(hd.astype(jnp.bfloat16), dp.selector_hidden_proj, preferred_element_type=jnp.float32)
    sv = dp.selector_succ_codebook[ci].astype(jnp.float32)
    pi = jnp.concatenate([jnp.broadcast_to(anc[:, None, None], (b, 1, 16)), ci[:, :-1, :]], axis=1)
    pv = dp.selector_pred_codebook[pi].astype(jnp.float32)
    lat = ul[:, :, None, :] + jnp.einsum("bepr,ber,becr->bepc", pv, sel_h, sv)
    return ci, lat

@jax.jit
def prefill_64(params, ta, pa, va, c0):
    return muse_turbo_forward(params, ta, pa, c0, cfg=cfg, valid_mask=va, write_kv=True, return_all_logits=False, capture_dflash_hidden=True, use_w4a8=True, min_m=64)

@jax.jit
def df_commit_64(df_params, th, pa, va, dfc0):
    return dflash2_commit_context(df_params, th, pa, va, dfc0, df_cfg=df_cfg, use_w4a8=True, min_m=64)

chat_prompts = [
    ("Code", "<|begin_of_text|><|start|>user<|message|>Write a clean Python function `lis_length(nums: list[int]) -> int` that computes the longest increasing subsequence length in O(n log n) time using bisect, with brief docstring and 3 assertions.<|eom|><|start|>assistant to=user<|message|>"),
    ("Math", "<|begin_of_text|><|start|>user<|message|>A train travels 180 km at 60 km/h and then 240 km at 80 km/h. Compute its average speed for the entire trip step by step.<|eom|><|start|>assistant to=user<|message|>"),
    ("JSON", '<|begin_of_text|><|start|>user<|message|>Return ONLY a valid JSON array of 4 planets (Mercury, Venus, Earth, Mars) with keys "name", "radius_km", "moons", "has_rings".<|eom|><|start|>assistant to=user<|message|>'),
    ("Explain", "<|begin_of_text|><|start|>user<|message|>Explain how speculative decoding with a parallel block drafter speeds up LLM inference on TPUs in 4 concise bullet points.<|eom|><|start|>assistant to=user<|message|>"),
]

# Pre-run prefills once so all tree configs compare on IDENTICAL starting states!
prefilled = []
for pname, ptxt in chat_prompts:
    pids = tok.encode(ptxt)
    pp = 64
    ta = jnp.asarray([pids[:pp] + [cfg.pad_token_id] * max(0, pp - len(pids))], dtype=jnp.int32)
    pa = jnp.asarray([list(range(pp))], dtype=jnp.int32)
    va = jnp.asarray([[i < min(len(pids), pp) for i in range(pp)]], dtype=jnp.bool_)
    pr = prefill_64(params, ta, pa, va, init_muse_turbo_cache(1, swa_cap=512, glob_cap=1024))
    ft = jnp.argmax(pr["logits"], axis=-1).astype(jnp.int32)
    dfc0 = df_commit_64(df_params, pr["target_hidden"], pa, va, init_dflash2_cache(1, cap=512))
    jax.block_until_ready(dfc0.ctx_k)
    prefilled.append((pname, ft, pr["cache"], dfc0))

# ------------------------------------------------------------------
# 3. BENCHMARK LINEAR M=16 vs ASTRA OPTIMAL TREE M=24, 32 (tau=1.0, 0.7), 48, 64!
# ------------------------------------------------------------------
print("\n=== 2. B=1 SINGLE-STREAM: LINEAR M=16 vs ASTRA OPTIMAL TREE M=24, 32, 48, 64 ===", flush=True)

for mode_name, tree_M, tau in [
    ("LINEAR  M=16 (greedy chain)", 16, 1.0),
    ("OPTIMAL M=24 (tau=1.0)     ", 24, 1.0),
    ("OPTIMAL M=32 (tau=1.0)     ", 32, 1.0),
    ("OPTIMAL M=32 (tau=0.7)     ", 32, 0.7),
    ("OPTIMAL M=48 (tau=1.0)     ", 48, 1.0),
    ("OPTIMAL M=64 (tau=1.0)     ", 64, 1.0),
]:
    is_linear = (tree_M == 16)
    @jax.jit
    def _run_spec(params, df_params, mvec, ac_w8, mc_w8, first_tok, cache, df_cache):
        out_buf = jnp.zeros((512,), dtype=jnp.int32).at[0].set(first_tok[0])
        def _body(st):
            step, wp, anc, c, dfc, buf = st
            ap = c.seq_len
            ci, lat = _turbo_dflash2_lattice(df_params, params.embed_tokens, mvec, ac_w8, mc_w8, anc, ap, dfc, params.lm_head)
            if is_linear:
                prev = jnp.int32(0)
                toks = []
                for e in range(15):
                    bc = jnp.argmax(lat[0, e, prev]).astype(jnp.int32)
                    toks.append(ci[0, e, bc]); prev = bc
                draft_ids = jnp.stack(toks, 0)
                t_ids = jnp.concatenate([anc, draft_ids], 0)
                t_pos = ap[0] + jnp.arange(16, dtype=jnp.int32)
                w_mask = None
                p_idx = jnp.concatenate([jnp.array([-1], jnp.int32), jnp.arange(15, dtype=jnp.int32)])
            else:
                t_ids, t_pos, t_mask, p_idx = build_optimal_tree_b1(anc[0], ap[0], ci[0], lat[0], tree_size=tree_M, tau=tau)
                w_mask = t_mask[None, :, :]
            res = muse_turbo_forward(
                params, t_ids[None, :], t_pos[None, :], c, cfg=cfg,
                window_mask=w_mask, write_kv=False, return_all_logits=True,
                capture_dflash_hidden=True, return_new_kv=True, use_w4a8=True, min_m=tree_M,
            )
            acc_toks, acc_nodes, n_emit, next_anc_s = verify_optimal_tree_b1(res["logits"][0], t_ids, p_idx)
            nc = commit_tree_kv_b1(c, res["new_kv"], acc_nodes, n_emit, ap[0])
            sel_th = res["target_hidden"][:, :, acc_nodes, :]
            c_pos = (ap[0] + jnp.arange(16, dtype=jnp.int32))[None, :]
            v_c = (jnp.arange(16, dtype=jnp.int32) < n_emit)[None, :]
            ndfc = dflash2_commit_context(df_params, sel_th, c_pos, v_c, dfc, df_cfg=df_cfg, use_w4a8=True, min_m=16)
            a_idx = jnp.arange(16, dtype=jnp.int32)
            sidx = jnp.clip(wp + a_idx, 0, 511)
            buf = buf.at[sidx].set(jnp.where(a_idx < n_emit, acc_toks, buf[sidx]))
            return (step + 1, wp + n_emit, next_anc_s[None], nc, ndfc, buf)
        return jax.lax.while_loop(
            lambda s: (s[0] < 40) & (s[1] < 220),
            _body,
            (jnp.int32(0), jnp.int32(1), first_tok, cache, df_cache, out_buf),
        )

    # Warmup compile once
    _, _, _, _, _, bw = _run_spec(params, df_params, mask_vec, a_conv_w8, m_conv_w8, prefilled[0][1], prefilled[0][2], prefilled[0][3])
    jax.block_until_ready(bw)

    row_parts = []
    tps_list = []
    for pname, ft, c0, dfc0 in prefilled:
        t0 = time.perf_counter()
        st, nt, _, _, _, buf = _run_spec(params, df_params, mask_vec, a_conv_w8, m_conv_w8, ft, c0, dfc0)
        jax.block_until_ready(buf)
        dt = time.perf_counter() - t0
        gen, stp = int(nt) - 1, int(st)
        tps = gen / dt
        tps_list.append(tps)
        row_parts.append(f"{pname}={tps:5.1f}({gen/stp:.2f})")
    avg_tps = sum(tps_list) / len(tps_list)
    print(f"  {mode_name} | avg={avg_tps:5.1f} tok/s | {dt*1e3/stp:5.2f} ms/step | " + " | ".join(row_parts), flush=True)

# ------------------------------------------------------------------
# 4. BATCHED MULTI-STREAM DFLASH-2 (B=4 x 16 = M=64, B=8 x 16 = M=128)!
# ------------------------------------------------------------------
print("\n=== 3. BATCHED MULTI-STREAM DFLASH-2 (B=4 and B=8 CONCURRENT USERS!) ===", flush=True)
for B in (4, 8):
    # Pack all 4 chat prompts (repeated for B=8) into a single concurrent batch!
    pp = 64
    t_rows, p_rows, v_rows = [], [], []
    for i in range(B):
        pids = tok.encode(chat_prompts[i % 4][1])
        t_rows.append(pids[:pp] + [cfg.pad_token_id] * max(0, pp - len(pids)))
        p_rows.append(list(range(pp)))
        v_rows.append([j < min(len(pids), pp) for j in range(pp)])
    ta_b = jnp.asarray(t_rows, dtype=jnp.int32)
    pa_b = jnp.asarray(p_rows, dtype=jnp.int32)
    va_b = jnp.asarray(v_rows, dtype=jnp.bool_)
    cb0 = init_muse_turbo_cache(B, swa_cap=512, glob_cap=1024)
    pr_b = prefill_64(params, ta_b, pa_b, va_b, cb0)
    ft_b = jnp.argmax(pr_b["logits"], axis=-1).astype(jnp.int32)
    dfc_b0 = df_commit_64(df_params, pr_b["target_hidden"], pa_b, va_b, init_dflash2_cache(B, cap=512))
    jax.block_until_ready(dfc_b0.ctx_k)

    @jax.jit
    def _run_batched_df(params, df_params, mvec, ac_w8, mc_w8, first_toks, cache, df_cache):
        def _body(i, st):
            tot_gen, anc, c, dfc = st
            ap = c.seq_len  # [B]
            ci, lat = _turbo_dflash2_lattice(df_params, params.embed_tokens, mvec, ac_w8, mc_w8, anc, ap, dfc, params.lm_head)
            # Vectorized greedy walk across all B sequences!
            prev = jnp.zeros((B,), dtype=jnp.int32)
            ar_b = jnp.arange(B, dtype=jnp.int32)
            toks = []
            for e in range(15):
                bc = jnp.argmax(lat[ar_b, e, prev], axis=-1).astype(jnp.int32)
                toks.append(ci[ar_b, e, bc]); prev = bc
            draft_ids = jnp.stack(toks, axis=1)  # [B, 15]
            blk_ids = jnp.concatenate([anc[:, None], draft_ids], axis=1)  # [B, 16]
            blk_pos = ap[:, None] + jnp.arange(16, dtype=jnp.int32)[None, :]
            res = muse_turbo_forward(
                params, blk_ids, blk_pos, c, cfg=cfg, write_kv=False,
                return_all_logits=True, capture_dflash_hidden=True, return_new_kv=True,
                use_w4a8=True, min_m=B * 16,
            )
            preds = jnp.argmax(res["logits"], axis=-1).astype(jnp.int32)  # [B, 16]
            matches = preds[:, :15] == draft_ids
            n_acc = jnp.sum(jnp.cumprod(matches.astype(jnp.int32), axis=-1), axis=-1)  # [B]
            n_emit = n_acc + jnp.int32(1)  # [B]
            next_anc = preds[ar_b, n_acc]  # [B]

            # Vectorized per-sequence KV commit into ring/global caches!
            nk_swa, nv_swa, nkg, nvg = res["new_kv"]
            swa_cap, glob_cap = c.swa_k.shape[3], c.glob_k.shape[2]
            idx16 = jnp.arange(16, dtype=jnp.int32)[None, :]
            valid_b = idx16 < n_emit[:, None]  # [B, 16]
            s_slots = blk_pos % swa_cap        # [B, 16]
            g_slots = blk_pos % glob_cap       # [B, 16]
            bi = ar_b[:, None]
            vm_s = valid_b[None, None, :, :, None, None]
            vm_g = valid_b[None, :, :, None, None]
            nc = MuseTurboCache(
                swa_k=c.swa_k.at[:, :, bi, s_slots].set(jnp.where(vm_s, nk_swa, c.swa_k[:, :, bi, s_slots])),
                swa_v=c.swa_v.at[:, :, bi, s_slots].set(jnp.where(vm_s, nv_swa, c.swa_v[:, :, bi, s_slots])),
                swa_pos=c.swa_pos.at[bi, s_slots].set(jnp.where(valid_b, blk_pos, c.swa_pos[bi, s_slots])),
                glob_k=c.glob_k.at[:, bi, g_slots].set(jnp.where(vm_g, nkg, c.glob_k[:, bi, g_slots])),
                glob_v=c.glob_v.at[:, bi, g_slots].set(jnp.where(vm_g, nvg, c.glob_v[:, bi, g_slots])),
                glob_pos=c.glob_pos.at[bi, g_slots].set(jnp.where(valid_b, blk_pos, c.glob_pos[bi, g_slots])),
                seq_len=c.seq_len + n_emit,
            )
            ndfc = dflash2_commit_context(df_params, res["target_hidden"], blk_pos, valid_b, dfc, df_cfg=df_cfg, use_w4a8=True, min_m=B * 16)
            return (tot_gen + jnp.sum(n_emit), next_anc, nc, ndfc)
        tot_g, _, _, _ = jax.lax.fori_loop(0, 25, _body, (jnp.int32(0), first_toks, cache, df_cache))
        return tot_g

    # Warmup + timed 25-step run!
    tg = _run_batched_df(params, df_params, mask_vec, a_conv_w8, m_conv_w8, ft_b, pr_b["cache"], dfc_b0)
    jax.block_until_ready(tg)
    t0 = time.perf_counter()
    tg = _run_batched_df(params, df_params, mask_vec, a_conv_w8, m_conv_w8, ft_b, pr_b["cache"], dfc_b0)
    jax.block_until_ready(tg)
    dt = time.perf_counter() - t0
    tot = int(tg)
    print(f"  B={B:2d} x DFlash-2 (M={B*16:3d}): {tot/dt:7.1f} AGG tok/s | {tot/dt/B:5.1f} tok/s/user | {tot/(25*B):.2f} tok/step/user | {dt*1e3/25:5.2f} ms/step", flush=True)
