"""15-second 0s-load experiment on `tpu-v6e1`:
  1. Test DFlash-2 `block_size = 16 vs 20 vs 24 vs 32` generalization on REAL `Muse-Glimmer-1.5-30B-INT4-assistant`!
     (Remember: RoPE + 2-tap dynamic conv + non-causal attn have ZERO hard-coded block_size=16 weights!)
  2. Verify W4A8/W8A8 `conv_proj` keeps 100% identical DFlash-2 acceptance rate while saving -0.75 ms/step!
  3. Test Batched DFlash-2 (`B=4 x 16 = M=64` and `B=8 x 16 = M=128`) real end-to-end tok/s!
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
sys.path.insert(0, "/content/trill-engine/src")

import jax
import jax.numpy as jnp
import numpy as np

import trill.models.muse_turbo as _mt
from trill.models.muse_turbo import (
    MuseTurboCache,
    W8RowLinear,
    _apply_rope_bthd,
    _compute_rope_cos_sin,
    _rms_norm,
    _run_muse_layer,
    _weightless_rms_norm,
    dflash2_commit_context,
    embed_lookup_fast,
    init_dflash2_cache,
    init_muse_turbo_cache,
    lm_head_forward,
    quantize_bf16_kn_to_w4,
    quantize_bf16_kn_to_w8,
    w4a8_linear,
)
from trill.weights.adapter import load_tokenizer


_G = globals()
cfg, params, df_params = _G["_CACHED_MUSE"]
df_cfg = cfg.dflash
tok = load_tokenizer("/content/models/muse-int4")

# Precompute constant mask embedding vector & W8/W4 conv_proj!
mask_vec = embed_lookup_fast(jnp.asarray([[df_cfg.mask_token_id]], dtype=jnp.int32), params.embed_tokens)  # [1, 1, 6656]
a_conv_w8 = jax.vmap(quantize_bf16_kn_to_w8)(df_params.layers.attn_conv_proj)
m_conv_w8 = jax.vmap(quantize_bf16_kn_to_w8)(df_params.layers.mlp_conv_proj)
a_conv_w4 = jax.vmap(quantize_bf16_kn_to_w4)(df_params.layers.attn_conv_proj)
m_conv_w4 = jax.vmap(quantize_bf16_kn_to_w4)(df_params.layers.mlp_conv_proj)

def _w8_lin(x_btd, w8: W8RowLinear):
    b, t, d = x_btd.shape
    x2 = x_btd.reshape(-1, d)
    xf = x2.astype(jnp.float32)
    am = jnp.max(jnp.abs(xf), axis=-1)
    xsc = jnp.where(am > 0.0, am / 127.0, 1.0)
    xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
    y = jnp.dot(xq, w8.w_i8, preferred_element_type=jnp.int32).astype(jnp.float32) * (xsc[:, None] * w8.scale[None, :])
    return y.reshape(b, t, -1)

def _w4_conv_lin(x_btd, w4):
    b, t, d = x_btd.shape
    m = b * t
    m_pad = max(8, ((m + 7) // 8) * 8)
    x2 = x_btd.reshape(m, d)
    if m_pad != m:
        x2 = jnp.pad(x2, ((0, m_pad - m), (0, 0)))
    xf = x2.astype(jnp.float32)
    am = jnp.max(jnp.abs(xf), axis=-1)
    xsc = jnp.where(am > 0.0, am / 127.0, 1.0)
    xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(m_pad, 26, 256)
    dg = jax.lax.dot_general(xq, w4.w_i4, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
    y = jnp.sum(dg * w4.sc_gn.astype(jnp.float32)[:, None, :], axis=0) * xsc[:, None]
    return y[:m].reshape(b, t, -1)

def _forward_capture_before(params, token_ids, positions, cache, write_kv: bool, return_all: bool, valid_mask=None, min_m=16):
    """Exact Muse forward capturing BEFORE layers [1, 13, 25, 37, 49] (output of [0, 12, 24, 36, 48])!"""
    b, t = token_ids.shape
    swa_cap, glob_cap = cache.swa_k.shape[3], cache.glob_k.shape[2]
    if valid_mask is None:
        valid_mask = jnp.ones((b, t), dtype=jnp.bool_)
    h = _weightless_rms_norm(embed_lookup_fast(token_ids, params.embed_tokens), cfg.rms_norm_eps)
    cos, sin = _compute_rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
    swa_slots, glob_slots = positions % swa_cap, positions % glob_cap

    def _scan_mb(carry_h, xs):
        mb_w, sk_3, sv_3, gk, gv = xs
        h0, sk0, sv0, nk0, nv0 = _run_muse_layer(carry_h, mb_w.swa0, sk_3[0], sv_3[0], cache.swa_pos, positions, cache.seq_len, cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window, window_mask=None, write_kv=write_kv, use_w4a8=True, min_m=min_m)
        h1, sk1, sv1, nk1, nv1 = _run_muse_layer(h0, mb_w.swa1, sk_3[1], sv_3[1], cache.swa_pos, positions, cache.seq_len, cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window, window_mask=None, write_kv=write_kv, use_w4a8=True, min_m=min_m)
        h2, sk2, sv2, nk2, nv2 = _run_muse_layer(h1, mb_w.swa2, sk_3[2], sv_3[2], cache.swa_pos, positions, cache.seq_len, cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window, window_mask=None, write_kv=write_kv, use_w4a8=True, min_m=min_m)
        h3, gk_n, gv_n, nkg, nvg = _run_muse_layer(h2, mb_w.glob, gk, gv, cache.glob_pos, positions, cache.seq_len, None, None, glob_slots, valid_mask, cfg=cfg, sliding_window=None, window_mask=None, write_kv=write_kv, use_w4a8=True, min_m=min_m)
        return h3, (jnp.stack([sk0, sk1, sk2], 0), jnp.stack([sv0, sv1, sv2], 0), gk_n, gv_n, h0, jnp.stack([nk0, nk1, nk2], 0), jnp.stack([nv0, nv1, nv2], 0), nkg, nvg)

    h_out, (nsk, nsv, ngk, ngv, h_cap_all, nks, nvs, nkg, nvg) = jax.lax.scan(_scan_mb, h, (params.blocks, cache.swa_k, cache.swa_v, cache.glob_k, cache.glob_v))
    h_final = _rms_norm(h_out, params.final_norm, cfg.rms_norm_eps)
    if return_all:
        logits = lm_head_forward(h_final, params.lm_head, min_m=min_m)
    else:
        li = jnp.clip(jnp.sum(valid_mask.astype(jnp.int32), axis=-1) - 1, 0, t - 1)
        logits = lm_head_forward(h_final[jnp.arange(b), li], params.lm_head, min_m=min_m)
    logits = jnp.float32(20.0) * jnp.tanh(logits * jnp.float32(cfg.output_multiplier) / jnp.float32(20.0))
    if write_kv:
        bi = jnp.arange(b, dtype=jnp.int32)[:, None]
        nc = MuseTurboCache(nsk, nsv, cache.swa_pos.at[bi, swa_slots].set(jnp.where(valid_mask, positions, cache.swa_pos[bi, swa_slots])), ngk, ngv, cache.glob_pos.at[bi, glob_slots].set(jnp.where(valid_mask, positions, cache.glob_pos[bi, glob_slots])), cache.seq_len + jnp.sum(valid_mask.astype(jnp.int32), axis=-1))
    else:
        nc = cache
    mb_ids = jnp.asarray([0, 3, 6, 9, 12], dtype=jnp.int32)
    return {"logits": logits, "cache": nc, "target_hidden": h_cap_all[mb_ids], "new_kv": (nks, nvs, nkg, nvg)}

def _commit_linear_b1(cache, new_kv, n_emit, start_pos, blk: int):
    nk_swa, nv_swa, nkg, nvg = new_kv
    swa_cap, glob_cap = cache.swa_k.shape[3], cache.glob_k.shape[2]
    idx = jnp.arange(blk, dtype=jnp.int32)
    valid = idx < n_emit
    pos = start_pos + idx
    s_slots, g_slots = pos % swa_cap, pos % glob_cap
    vm_s = valid[None, None, :, None, None]
    vm_g = valid[None, :, None, None]
    return MuseTurboCache(
        swa_k=cache.swa_k.at[:, :, 0, s_slots].set(jnp.where(vm_s, nk_swa[:, :, 0, :], cache.swa_k[:, :, 0, s_slots])),
        swa_v=cache.swa_v.at[:, :, 0, s_slots].set(jnp.where(vm_s, nv_swa[:, :, 0, :], cache.swa_v[:, :, 0, s_slots])),
        swa_pos=cache.swa_pos.at[0, s_slots].set(jnp.where(valid, pos, cache.swa_pos[0, s_slots])),
        glob_k=cache.glob_k.at[:, 0, g_slots].set(jnp.where(vm_g, nkg[:, 0, :], cache.glob_k[:, 0, g_slots])),
        glob_v=cache.glob_v.at[:, 0, g_slots].set(jnp.where(vm_g, nvg[:, 0, :], cache.glob_v[:, 0, g_slots])),
        glob_pos=cache.glob_pos.at[0, g_slots].set(jnp.where(valid, pos, cache.glob_pos[0, g_slots])),
        seq_len=cache.seq_len + n_emit,
    )

chat_prompts = [
    ("Code", "<|begin_of_text|><|start|>user<|message|>Write a clean Python function `lis_length(nums: list[int]) -> int` that computes the longest increasing subsequence length in O(n log n) time using bisect, with brief docstring and 3 assertions.<|eom|><|start|>assistant to=user<|message|>"),
    ("Math", "<|begin_of_text|><|start|>user<|message|>A train travels 180 km at 60 km/h and then 240 km at 80 km/h. Compute its average speed for the entire trip step by step.<|eom|><|start|>assistant to=user<|message|>"),
    ("JSON", '<|begin_of_text|><|start|>user<|message|>Return ONLY a valid JSON array of 4 planets (Mercury, Venus, Earth, Mars) with keys "name", "radius_km", "moons", "has_rings".<|eom|><|start|>assistant to=user<|message|>'),
    ("Explain", "<|begin_of_text|><|start|>user<|message|>Explain how speculative decoding with a parallel block drafter speeds up LLM inference on TPUs in 4 concise bullet points.<|eom|><|start|>assistant to=user<|message|>"),
]

@jax.jit
def prefill_64(params, ta, pa, va, c0):
    return _forward_capture_before(params, ta, pa, c0, True, False, va, min_m=64)

@jax.jit
def df_commit_64(df_params, th, pa, va, dfc0):
    return dflash2_commit_context(df_params, th, pa, va, dfc0, df_cfg=df_cfg, use_w4a8=True, min_m=64)

print("=== 1. TESTING DFLASH-2 BLOCK_SIZE GENERALIZATION (16 vs 24 vs 32) + W4/W8 CONV ===", flush=True)
for blk, conv_mode in [(16, "bf16"), (16, "w8"), (16, "w4"), (24, "w8"), (32, "w8")]:
    @jax.jit
    def _run_blk(params, df_params, mvec, ac_q, mc_q, first_tok, cache, df_cache):
        out_buf = jnp.zeros((512,), dtype=jnp.int32).at[0].set(first_tok[0])
        def _conv(xx, dl, bs):
            c0 = bs[0][None, None, :].astype(jnp.bfloat16) + jnp.repeat(dl[:, :, 0, :].astype(jnp.bfloat16), 16, axis=-1)
            c1 = bs[1][None, None, :].astype(jnp.bfloat16) + jnp.repeat(dl[:, :, 1, :].astype(jnp.bfloat16), 16, axis=-1)
            return (c0 * xx + c1 * jnp.concatenate([jnp.zeros_like(xx[:, :1, :]), xx[:, :-1, :]], axis=1)).astype(xx.dtype)

        def _body(st):
            step, wp, anc, c, dfc, buf = st
            ap = c.seq_len
            block_pos = ap[:, None] + jnp.arange(blk, dtype=jnp.int32)[None, :]
            anc_e = embed_lookup_fast(anc[:, None], params.embed_tokens)
            x = jnp.concatenate([anc_e, jnp.broadcast_to(mvec, (1, blk - 1, 6656))], axis=1)
            cos_b, sin_b = _compute_rope_cos_sin(block_pos, 128, df_cfg.rope_theta)

            def _dl(cx, xs):
                lw, ck, cv, acw, mcw = xs
                xn = _rms_norm(cx, lw.in_norm, 1e-5)
                if conv_mode == "w8":
                    ca = _w8_lin(xn, acw).reshape(1, blk, 2, 2, 416)
                elif conv_mode == "w4":
                    ca = _w4_conv_lin(xn, acw).reshape(1, blk, 2, 2, 416)
                else:
                    ca = jnp.dot(xn.astype(jnp.bfloat16), lw.attn_conv_proj, preferred_element_type=jnp.float32).reshape(1, blk, 2, 2, 416)
                qkv = w4a8_linear(_conv(xn, ca[:, :, 0], lw.attn_conv_base[0]), lw.qkv_proj, min_m=blk)
                q = _apply_rope_bthd(_rms_norm(qkv[..., :4096].reshape(1, blk, 32, 128), lw.q_norm, 1e-5), cos_b, sin_b)
                kb = _apply_rope_bthd(_rms_norm(qkv[..., 4096:5120].reshape(1, blk, 8, 128), lw.k_norm, 1e-5), cos_b, sin_b)
                vb = qkv[..., 5120:].reshape(1, blk, 8, 128)
                qg = (q.reshape(1, blk, 8, 4, 128).astype(jnp.float32) * (128.0 ** -0.5)).astype(jnp.bfloat16)
                sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck, preferred_element_type=jnp.float32)
                ctx_ok = (dfc.ctx_pos[:, None, :] >= 0) & (dfc.ctx_pos[:, None, :] < ap[:, None, None]) & ((block_pos[:, :, None] - dfc.ctx_pos[:, None, :]) < 2048)
                sc_ctx = jnp.where(ctx_ok[:, :, None, None, :], sc_ctx, -1e30)
                sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb, preferred_element_type=jnp.float32)
                ma = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
                ec, eb = jnp.exp(sc_ctx - ma), jnp.exp(sc_blk - ma)
                dn = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(eb, axis=-1, keepdims=True) + 1e-12
                ao = (jnp.einsum("bthgs,bshd->bthgd", (ec/dn).astype(jnp.bfloat16), cv, preferred_element_type=jnp.float32) +
                      jnp.einsum("bthgs,bshd->bthgd", (eb/dn).astype(jnp.bfloat16), vb, preferred_element_type=jnp.float32)).reshape(1, blk, 4096).astype(cx.dtype)
                x1 = cx + _conv(w4a8_linear(ao, lw.o_proj, min_m=blk), ca[:, :, 1], lw.attn_conv_base[1])
                x2n = _rms_norm(x1, lw.post_norm, 1e-5)
                if conv_mode == "w8":
                    cm = _w8_lin(x2n, mcw).reshape(1, blk, 2, 2, 416)
                elif conv_mode == "w4":
                    cm = _w4_conv_lin(x2n, mcw).reshape(1, blk, 2, 2, 416)
                else:
                    cm = jnp.dot(x2n.astype(jnp.bfloat16), lw.mlp_conv_proj, preferred_element_type=jnp.float32).reshape(1, blk, 2, 2, 416)
                gu = w4a8_linear(_conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0]), lw.gate_up, min_m=blk)
                ma2 = (jax.nn.silu(gu[..., :19968].astype(jnp.float32)) * gu[..., 19968:].astype(jnp.float32)).astype(x1.dtype)
                return x1 + _conv(w4a8_linear(ma2, lw.down, min_m=blk), cm[:, :, 1], lw.mlp_conv_base[1]), None

            xo, _ = jax.lax.scan(_dl, x, (df_params.layers, dfc.ctx_k, dfc.ctx_v, ac_q, mc_q))
            hd = _rms_norm(xo[:, 1:, :], df_params.norm, 1e-5)
            lg = lm_head_forward(hd, params.lm_head, min_m=blk)
            ul, ci = jax.lax.approx_max_k(lg, 16, recall_target=0.99)
            sel_h = jnp.dot(hd.astype(jnp.bfloat16), df_params.selector_hidden_proj, preferred_element_type=jnp.float32)
            sv = df_params.selector_succ_codebook[ci].astype(jnp.float32)
            pi = jnp.concatenate([jnp.broadcast_to(anc[:, None, None], (1, 1, 16)), ci[:, :-1, :]], axis=1)
            pv = df_params.selector_pred_codebook[pi].astype(jnp.float32)
            lat = ul[:, :, None, :] + jnp.einsum("bepr,ber,becr->bepc", pv, sel_h, sv)
            prev = jnp.int32(0)
            toks = []
            for e in range(blk - 1):
                bc = jnp.argmax(lat[0, e, prev]).astype(jnp.int32)
                toks.append(ci[0, e, bc]); prev = bc
            draft_ids = jnp.stack(toks, 0)[None, :]
            res = _forward_capture_before(params, jnp.concatenate([anc[:, None], draft_ids], 1), block_pos, c, False, True, min_m=blk)
            preds = jnp.argmax(res["logits"][0], axis=-1).astype(jnp.int32)
            n_acc = jnp.sum(jnp.cumprod((preds[:blk - 1] == draft_ids[0]).astype(jnp.int32)))
            n_emit = n_acc + jnp.int32(1)
            nc = _commit_linear_b1(c, res["new_kv"], n_emit, ap[0], blk)
            valid_c = (jnp.arange(blk, dtype=jnp.int32) < n_emit)[None, :]
            ndfc = dflash2_commit_context(df_params, res["target_hidden"], block_pos, valid_c, dfc, df_cfg=df_cfg, use_w4a8=True, min_m=blk)
            idx = jnp.arange(blk, dtype=jnp.int32)
            sidx = jnp.clip(wp + idx, 0, 511)
            buf = buf.at[sidx].set(jnp.where(idx < n_emit, preds, buf[sidx]))
            return (step + 1, wp + n_emit, preds[n_acc][None], nc, ndfc, buf)

        st, wp, _, _, _, buf = jax.lax.while_loop(
            lambda s: (s[0] < 40) & (s[1] < 220),
            _body,
            (jnp.int32(0), jnp.int32(1), first_tok, cache, df_cache, out_buf),
        )
        return st, wp, buf

    ac_arg = a_conv_w8 if conv_mode == "w8" else (a_conv_w4 if conv_mode == "w4" else df_params.layers.attn_conv_proj)
    mc_arg = m_conv_w8 if conv_mode == "w8" else (m_conv_w4 if conv_mode == "w4" else df_params.layers.mlp_conv_proj)

    # Warmup compile
    pids0 = tok.encode(chat_prompts[0][1])
    pp = 64
    ta = jnp.asarray([pids0[:pp] + [cfg.pad_token_id] * max(0, pp - len(pids0))], dtype=jnp.int32)
    pa = jnp.asarray([list(range(pp))], dtype=jnp.int32)
    va = jnp.asarray([[i < min(len(pids0), pp) for i in range(pp)]], dtype=jnp.bool_)
    pr = prefill_64(params, ta, pa, va, init_muse_turbo_cache(1, swa_cap=512, glob_cap=1024))
    ft = jnp.argmax(pr["logits"], axis=-1).astype(jnp.int32)
    dfc0 = df_commit_64(df_params, pr["target_hidden"], pa, va, init_dflash2_cache(1, cap=512))
    _, _, bw = _run_blk(params, df_params, mask_vec, ac_arg, mc_arg, ft, pr["cache"], dfc0)
    jax.block_until_ready(bw)

    print(f"\n  --- block_size={blk} | conv={conv_mode} ---", flush=True)
    for pname, ptxt in chat_prompts:
        pids = tok.encode(ptxt)
        ta = jnp.asarray([pids[:pp] + [cfg.pad_token_id] * max(0, pp - len(pids))], dtype=jnp.int32)
        pa = jnp.asarray([list(range(pp))], dtype=jnp.int32)
        va = jnp.asarray([[i < min(len(pids), pp) for i in range(pp)]], dtype=jnp.bool_)
        pr = prefill_64(params, ta, pa, va, init_muse_turbo_cache(1, swa_cap=512, glob_cap=1024))
        ft = jnp.argmax(pr["logits"], axis=-1).astype(jnp.int32)
        dfc0 = df_commit_64(df_params, pr["target_hidden"], pa, va, init_dflash2_cache(1, cap=512))
        jax.block_until_ready(dfc0.ctx_k)
        t0 = time.perf_counter()
        st, nt, buf = _run_blk(params, df_params, mask_vec, ac_arg, mc_arg, ft, pr["cache"], dfc0)
        jax.block_until_ready(buf)
        dt = time.perf_counter() - t0
        gen, stp = int(nt) - 1, int(st)
        print(f"    [{pname:7s}] {gen/dt:6.1f} tok/s | {gen/stp:5.2f} tok/step | {dt*1e3/stp:5.2f} ms/step", flush=True)
