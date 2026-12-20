"""15-second 0s-load micro-optimization lab on `tpu-v6e1`:
  1. BF16-MXU Attention (`einsum(bf16, bf16, preferred_element_type=f32)`) vs FP32-VPU Attention on Target 52L AND DFlash-2 5L!
  2. Precomputed `mask_embed_vec` + W8 INT8 `conv_proj` on DFlash-2!
  3. Inspect Muse tokenizer JSON/Code/Math token ID distribution to design a 99.9%-coverage 32k/48k Hot-Vocab Shortlist!
  4. Benchmark Batched DFlash-2 (`B=4 x 16 = M=64`, `B=8 x 16 = M=128`)!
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
    W8RowLinear,
    _apply_rope_bthd,
    _centered_rms_norm,
    _compute_rope_cos_sin,
    _rms_norm,
    _weightless_rms_norm,
    embed_lookup_fast,
    init_dflash2_cache,
    init_muse_turbo_cache,
    lm_head_forward,
    quantize_bf16_kn_to_w8,
    w4a8_linear,
)
from trill.weights.adapter import load_tokenizer


def timeit(name: str, fn, args, iters: int = 35, warmup: int = 6):
    jfn = jax.jit(fn)
    out = jfn(*args)
    jax.block_until_ready(out)
    for _ in range(warmup):
        out = jfn(*args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = jfn(*args)
    jax.block_until_ready(out)
    ms = (time.perf_counter() - t0) * 1e3 / iters
    print(f"  {name:58s} | {ms:7.3f} ms", flush=True)
    return ms, out


_G = globals()
cfg, params, df_params = _G["_CACHED_MUSE"]
df_cfg = cfg.dflash

# ------------------------------------------------------------------
# 1. BF16-MXU ATTENTION vs FP32-VPU ATTENTION (TARGET 52L + DFLASH-2 5L!)
# ------------------------------------------------------------------
print("=== 1. BF16-MXU ATTENTION vs FP32-VPU ATTENTION ===", flush=True)

def _attend_bf16_mxu(q, kc, vc, cpos, kn, vn, qpos, slen, scaling, sw):
    b, t, hq, d = q.shape
    hkv = kc.shape[2]
    g = hq // hkv
    # Scale Q in bf16 -> run MXU BF16xBF16 -> FP32 accumulate!
    qg = (q.reshape(b, t, hkv, g, d).astype(jnp.float32) * jnp.float32(scaling)).astype(jnp.bfloat16)
    sc_p = jnp.einsum("bthgd,bshd->bthgs", qg, kc, preferred_element_type=jnp.float32)
    pok = (cpos[:, None, :] >= 0) & (cpos[:, None, :] < slen[:, None, None]) & (cpos[:, None, :] <= qpos[:, :, None])
    if sw is not None:
        pok = pok & ((qpos[:, :, None] - cpos[:, None, :]) < sw)
    sc_p = jnp.where(pok[:, :, None, None, :], sc_p, jnp.float32(-1e30))

    sc_w = jnp.einsum("bthgd,bshd->bthgs", qg, kn, preferred_element_type=jnp.float32)
    ti = jnp.arange(t, dtype=jnp.int32)
    wok = (ti[None, :] <= ti[:, None])[None, :, :]
    if sw is not None:
        wok = wok & ((qpos[:, :, None] - qpos[:, None, :]) < sw)
    sc_w = jnp.where(wok[:, :, None, None, :], sc_w, jnp.float32(-1e30))

    ma = jnp.maximum(jnp.max(sc_p, axis=-1, keepdims=True), jnp.max(sc_w, axis=-1, keepdims=True))
    ep, ew = jnp.exp(sc_p - ma), jnp.exp(sc_w - ma)
    dn = jnp.sum(ep, axis=-1, keepdims=True) + jnp.sum(ew, axis=-1, keepdims=True) + jnp.float32(1e-12)
    pp = (ep / dn).astype(jnp.bfloat16)
    pw = (ew / dn).astype(jnp.bfloat16)
    op = jnp.einsum("bthgs,bshd->bthgd", pp, vc, preferred_element_type=jnp.float32)
    ow = jnp.einsum("bthgs,bshd->bthgd", pw, vn, preferred_element_type=jnp.float32)
    return (op + ow).reshape(b, t, hq * d).astype(jnp.bfloat16)

# Compare full 52L Target M=16 with FP32-VPU attn vs BF16-MXU attn!
def _target_52l_mxu_attn(params, token_ids, positions, cache):
    b, t = token_ids.shape
    h = _weightless_rms_norm(embed_lookup_fast(token_ids, params.embed_tokens), cfg.rms_norm_eps)
    cos, sin = _compute_rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
    def _layer(h_in, lw, kc, vc, cpos, c_c, c_s, sw):
        x = _centered_rms_norm(h_in, lw.in_norm_p1, cfg.rms_norm_eps)
        qkvg = w4a8_linear(x, lw.qkvg, min_m=max(8, b * t))
        q = _weightless_rms_norm(qkvg[..., :4096].reshape(b, t, 32, 128), cfg.rms_norm_eps) * jnp.bfloat16(cfg.qk_scale_factor)
        k = _weightless_rms_norm(qkvg[..., 4096:4352].reshape(b, t, 2, 128), cfg.rms_norm_eps)
        v = qkvg[..., 4352:4608].reshape(b, t, 2, 128)
        gate = jax.nn.sigmoid(qkvg[..., 4608:])
        if c_c is not None:
            q = _apply_rope_bthd(q, c_c, c_s)
            k = _apply_rope_bthd(k, c_c, c_s)
        ao = _attend_bf16_mxu(q, kc, vc, cpos, k, v, positions, cache.seq_len, 128.0 ** -0.5, sw) * gate
        h1 = h_in + _centered_rms_norm(w4a8_linear(ao, lw.o_proj, min_m=max(8, b * t)), lw.post_attn_p1, cfg.post_norm_eps)
        xm = _centered_rms_norm(h1, lw.pre_ffn_p1, cfg.rms_norm_eps)
        gu = w4a8_linear(xm, lw.gate_up, min_m=max(8, b * t))
        ma = (jax.nn.silu(gu[..., :19968].astype(jnp.float32)) * gu[..., 19968:].astype(jnp.float32)).astype(h1.dtype)
        return h1 + _centered_rms_norm(w4a8_linear(ma, lw.down, min_m=max(8, b * t)), lw.post_ffn_p1, cfg.post_norm_eps)
    def _mb(h_in, xs):
        mb, sk3, sv3, gk, gv = xs
        h0 = _layer(h_in, mb.swa0, sk3[0], sv3[0], cache.swa_pos, cos, sin, 2048)
        h1 = _layer(h0, mb.swa1, sk3[1], sv3[1], cache.swa_pos, cos, sin, 2048)
        h2 = _layer(h1, mb.swa2, sk3[2], sv3[2], cache.swa_pos, cos, sin, 2048)
        h3 = _layer(h2, mb.glob, gk, gv, cache.glob_pos, None, None, None)
        return h3, None
    ho, _ = jax.lax.scan(_mb, h, (params.blocks, cache.swa_k, cache.swa_v, cache.glob_k, cache.glob_v))
    return lm_head_forward(_rms_norm(ho, params.final_norm, cfg.rms_norm_eps), params.lm_head, min_m=max(8, b * t))

for B, T in [(1, 16), (1, 32), (1, 64), (4, 16), (8, 16)]:
    c = init_muse_turbo_cache(B, swa_cap=512, glob_cap=1024)
    ti = jnp.ones((B, T), dtype=jnp.int32)
    po = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, :], (B, T))
    ms_old, _ = timeit(f"Target B={B} T={T:2d} (M={B*T:3d}) FP32-VPU attn", lambda p, t_, po_, ca: _mt.muse_turbo_forward(p, t_, po_, ca, cfg=cfg, write_kv=False, return_all_logits=True, use_w4a8=True, min_m=B*T)["logits"], (params, ti, po, c), iters=20)
    ms_new, _ = timeit(f"Target B={B} T={T:2d} (M={B*T:3d}) BF16-MXU attn", _target_52l_mxu_attn, (params, ti, po, c), iters=20)
    print(f"    -> delta: {ms_old - ms_new:+.3f} ms ({ms_old/ms_new:.3f}x)", flush=True)

# ------------------------------------------------------------------
# 2. TURBO DFLASH-2: Precomputed Mask Embed + BF16-MXU Attn + W8 Conv Proj + approx_max_k!
# ------------------------------------------------------------------
print("\n=== 2. TURBO DFLASH-2 (Precomputed Mask + BF16-MXU Attn + W8 Conv) ===", flush=True)
mask_vec = embed_lookup_fast(jnp.asarray([[df_cfg.mask_token_id]], dtype=jnp.int32), params.embed_tokens)  # [1, 1, 6656]
# Quantize conv_proj [5, 6656, 1664] BF16 -> W8 INT8!
a_conv_w8 = jax.vmap(quantize_bf16_kn_to_w8)(df_params.layers.attn_conv_proj)
m_conv_w8 = jax.vmap(quantize_bf16_kn_to_w8)(df_params.layers.mlp_conv_proj)

def _w8_lin(x_btd, w8: W8RowLinear):
    b, t, d = x_btd.shape
    x2 = x_btd.reshape(-1, d)
    xf = x2.astype(jnp.float32)
    am = jnp.max(jnp.abs(xf), axis=-1)
    xsc = jnp.where(am > 0.0, am / 127.0, 1.0)
    xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
    y = jnp.dot(xq, w8.w_i8, preferred_element_type=jnp.int32).astype(jnp.float32) * (xsc[:, None] * w8.scale[None, :])
    return y.reshape(b, t, -1)

def _turbo_dflash2(dp, emb, mvec, ac_w8, mc_w8, anc, apos, dc, head, use_w8_conv=True, use_mxu_attn=True):
    b = anc.shape[0]
    blk = 16
    block_pos = apos[:, None] + jnp.arange(blk, dtype=jnp.int32)[None, :]
    # Lookup ONLY 1 anchor token per batch item; broadcast precomputed mask_vec for slots 1..15!
    anc_e = embed_lookup_fast(anc[:, None], emb)  # [B, 1, 6656]
    x = jnp.concatenate([anc_e, jnp.broadcast_to(mvec, (b, blk - 1, 6656))], axis=1)
    cos_b, sin_b = _compute_rope_cos_sin(block_pos, 128, df_cfg.rope_theta)

    def _conv(xx, dl, bs):
        c0 = bs[0][None, None, :].astype(jnp.bfloat16) + jnp.repeat(dl[:, :, 0, :].astype(jnp.bfloat16), 16, axis=-1)
        c1 = bs[1][None, None, :].astype(jnp.bfloat16) + jnp.repeat(dl[:, :, 1, :].astype(jnp.bfloat16), 16, axis=-1)
        return (c0 * xx + c1 * jnp.concatenate([jnp.zeros_like(xx[:, :1, :]), xx[:, :-1, :]], axis=1)).astype(xx.dtype)

    def _body(cx, xs):
        lw, ck, cv, acw, mcw = xs
        xn = _rms_norm(cx, lw.in_norm, 1e-5)
        ca = (_w8_lin(xn, acw) if use_w8_conv else jnp.dot(xn.astype(jnp.bfloat16), lw.attn_conv_proj, preferred_element_type=jnp.float32)).reshape(b, blk, 2, 2, 416)
        qkv = w4a8_linear(_conv(xn, ca[:, :, 0], lw.attn_conv_base[0]), lw.qkv_proj, min_m=b * blk)
        q = _apply_rope_bthd(_rms_norm(qkv[..., :4096].reshape(b, blk, 32, 128), lw.q_norm, 1e-5), cos_b, sin_b)
        kb = _apply_rope_bthd(_rms_norm(qkv[..., 4096:5120].reshape(b, blk, 8, 128), lw.k_norm, 1e-5), cos_b, sin_b)
        vb = qkv[..., 5120:].reshape(b, blk, 8, 128)
        if use_mxu_attn:
            qg = (q.reshape(b, blk, 8, 4, 128).astype(jnp.float32) * (128.0 ** -0.5)).astype(jnp.bfloat16)
            sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck, preferred_element_type=jnp.float32)
            sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb, preferred_element_type=jnp.float32)
        else:
            qg = q.reshape(b, blk, 8, 4, 128).astype(jnp.float32) * (128.0 ** -0.5)
            sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck.astype(jnp.float32))
            sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb.astype(jnp.float32))
        ctx_ok = (dc.ctx_pos[:, None, :] >= 0) & (dc.ctx_pos[:, None, :] < apos[:, None, None]) & ((block_pos[:, :, None] - dc.ctx_pos[:, None, :]) < 2048)
        sc_ctx = jnp.where(ctx_ok[:, :, None, None, :], sc_ctx, -1e30)
        ma = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
        ec, eb = jnp.exp(sc_ctx - ma), jnp.exp(sc_blk - ma)
        dn = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(eb, axis=-1, keepdims=True) + 1e-12
        if use_mxu_attn:
            ao = (jnp.einsum("bthgs,bshd->bthgd", (ec/dn).astype(jnp.bfloat16), cv, preferred_element_type=jnp.float32) +
                  jnp.einsum("bthgs,bshd->bthgd", (eb/dn).astype(jnp.bfloat16), vb, preferred_element_type=jnp.float32)).reshape(b, blk, 4096).astype(cx.dtype)
        else:
            ao = (jnp.einsum("bthgs,bshd->bthgd", ec/dn, cv.astype(jnp.float32)) +
                  jnp.einsum("bthgs,bshd->bthgd", eb/dn, vb.astype(jnp.float32))).reshape(b, blk, 4096).astype(cx.dtype)
        x1 = cx + _conv(w4a8_linear(ao, lw.o_proj, min_m=b * blk), ca[:, :, 1], lw.attn_conv_base[1])
        x2n = _rms_norm(x1, lw.post_norm, 1e-5)
        cm = (_w8_lin(x2n, mcw) if use_w8_conv else jnp.dot(x2n.astype(jnp.bfloat16), lw.mlp_conv_proj, preferred_element_type=jnp.float32)).reshape(b, blk, 2, 2, 416)
        gu = w4a8_linear(_conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0]), lw.gate_up, min_m=b * blk)
        ma2 = (jax.nn.silu(gu[..., :19968].astype(jnp.float32)) * gu[..., 19968:].astype(jnp.float32)).astype(x1.dtype)
        return x1 + _conv(w4a8_linear(ma2, lw.down, min_m=b * blk), cm[:, :, 1], lw.mlp_conv_base[1]), None

    xo, _ = jax.lax.scan(_body, x, (dp.layers, dc.ctx_k, dc.ctx_v, ac_w8, mc_w8))
    hd = _rms_norm(xo[:, 1:, :], dp.norm, 1e-5)
    lg = lm_head_forward(hd, head, min_m=max(16, b * 15))
    ul, ci = jax.lax.approx_max_k(lg, 16, recall_target=0.99)
    sel_h = jnp.dot(hd.astype(jnp.bfloat16), dp.selector_hidden_proj, preferred_element_type=jnp.float32)
    sv = dp.selector_succ_codebook[ci].astype(jnp.float32)
    pi = jnp.concatenate([jnp.broadcast_to(anc[:, None, None], (b, 1, 16)), ci[:, :-1, :]], axis=1)
    pv = dp.selector_pred_codebook[pi].astype(jnp.float32)
    return ul[:, :, None, :] + jnp.einsum("bepr,ber,becr->bepc", pv, sel_h, sv), ci

for B in (1, 4, 8):
    dfc_b = init_dflash2_cache(B, cap=512)
    anc_b = jnp.full((B,), 100, dtype=jnp.int32)
    ap_b = jnp.full((B,), 32, dtype=jnp.int32)
    timeit(f"Turbo DFlash-2 B={B} (FP32 attn, BF16 conv)", lambda *a: _turbo_dflash2(*a, False, False)[0], (df_params, params.embed_tokens, mask_vec, a_conv_w8, m_conv_w8, anc_b, ap_b, dfc_b, params.lm_head), iters=30)
    timeit(f"Turbo DFlash-2 B={B} (MXU attn,  BF16 conv)", lambda *a: _turbo_dflash2(*a, False, True)[0], (df_params, params.embed_tokens, mask_vec, a_conv_w8, m_conv_w8, anc_b, ap_b, dfc_b, params.lm_head), iters=30)
    timeit(f"Turbo DFlash-2 B={B} (MXU attn,  W8   conv)", lambda *a: _turbo_dflash2(*a, True, True)[0], (df_params, params.embed_tokens, mask_vec, a_conv_w8, m_conv_w8, anc_b, ap_b, dfc_b, params.lm_head), iters=30)

# ------------------------------------------------------------------
# 3. INSPECT MUSE TOKENIZER ID DISTRIBUTION FOR JSON / CODE / MATH!
# ------------------------------------------------------------------
print("\n=== 3. MUSE TOKENIZER ID DISTRIBUTION ===", flush=True)
tok = load_tokenizer("/content/models/muse-int4")
samples = {
    "JSON": '[{"name": "Mercury", "radius_km": 2439.7, "moons": 0, "has_rings": false}, {"name": "Venus", "radius_km": 6051.8, "moons": 0, "has_rings": false}]',
    "Code": 'from bisect import bisect_left\ndef lis_length(nums: list[int]) -> int:\n    tails: list[int] = []\n    for num in nums:\n        idx = bisect_left(tails, num)\n',
    "Math": 'Average Speed = Total Distance / Total Time = (180 + 240) / (180/60 + 240/80) = 420 / 6 = 70 km/h.',
}
for k, txt in samples.items():
    ids = tok.encode(txt)
    p32 = sum(1 for i in ids if i < 32768) / len(ids) * 100
    p64 = sum(1 for i in ids if i < 65536) / len(ids) * 100
    p100 = sum(1 for i in ids if i < 100000) / len(ids) * 100
    hi = [(i, tok.decode([i])) for i in ids if i >= 65536][:8]
    print(f"  {k:5s}: n={len(ids):2d} | <32k={p32:5.1f}% | <64k={p64:5.1f}% | <100k={p100:5.1f}% | >64k examples={hi}", flush=True)
