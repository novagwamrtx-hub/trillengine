"""20-second 0s-load critical A/B test on `tpu-v6e1`:
  1. DFlash-2 exact target_layer_ids capture point: BEFORE layer [1,13,25,37,49] (i.e. after 0,12,24,36,48)
     vs AFTER layer [1,13,25,37,49] (current)!
  2. DFlash-2 unary_logits transform: multiplier=1.0 no-cap vs 0.196116 + softcap=20!
  3. 4D `lax.scan` vs explicit list of 52 separate 3D `(G,256,N)` tensors on `52x GATE_UP`!
     (Does eliminating 4D int4 dynamic_slice unlock 1,410 GB/s -> 5.05ms instead of 6.57ms?!)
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
    _apply_rope_bthd,
    _centered_rms_norm,
    _compute_rope_cos_sin,
    _rms_norm,
    _run_muse_layer,
    _weightless_rms_norm,
    commit_tree_kv_b1,
    dflash2_commit_context,
    embed_lookup_fast,
    init_dflash2_cache,
    init_muse_turbo_cache,
    lm_head_forward,
    w4a8_linear,
)
from trill.weights.adapter import load_tokenizer


_G = globals()
cfg, params, df_params = _G["_CACHED_MUSE"]
df_cfg = cfg.dflash
blocks = params.blocks
tok = load_tokenizer("/content/models/muse-int4")

# ------------------------------------------------------------------
# TEST A: 4D lax.scan vs 52 separate 3D (26, 256, 39936) int4 tensors!
# ------------------------------------------------------------------
print("=== A. 4D lax.scan vs SEPARATE 3D int4 TENSORS (52x GATE_UP, M=16) ===", flush=True)
# Extract 13 separate 3D tensors for swa0 (13 layers = 1.78 GB, no HBM blowup!) and run 4x = 52 layers?
# No, to avoid VMEM cache reuse we MUST stream distinct tensors! We can slice views of ALL 52 layers into a Python list!
# Wait: slicing `blocks.swa0.gate_up.w_i4[i]` on TPU copies unless done carefully — test with 13 distinct layers (1.78 GB >> 128 MiB VMEM!!)!
gu_13_list = [
    (blocks.swa0.gate_up.w_i4[i], blocks.swa0.gate_up.sc_gn[i], blocks.swa0.gate_up.off_sc_gn[i])
    for i in range(13)
]
jax.block_until_ready(gu_13_list[0][0])

def _w4(x, wi4, sc, osc):
    xf = x.astype(jnp.float32)
    am = jnp.max(jnp.abs(xf), axis=-1)
    xsc = jnp.where(am > 0.0, am / 127.0, 1.0)
    xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(x.shape[0], 26, 256)
    xs = jnp.sum(xq.astype(jnp.int32), axis=-1).astype(jnp.float32)
    dg = jax.lax.dot_general(xq, wi4, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
    y = (jnp.sum(dg * sc.astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xs, osc.astype(jnp.float32))) * xsc[:, None]
    return y.astype(jnp.bfloat16)

@jax.jit
def _run_13_scan(w_stack, x):
    def _b(h, w):
        return h + _w4(h, w.w_i4, w.sc_gn, w.off_sc_gn)[:, :6656], None
    return jax.lax.scan(_b, x, w_stack)[0]

@jax.jit
def _run_13_unrolled_list(w_list, x):
    h = x
    for wi4, sc, osc in w_list:
        h = h + _w4(h, wi4, sc, osc)[:, :6656]
    return h

x16 = jnp.ones((16, 6656), dtype=jnp.bfloat16)
for name, fn, arg in [
    ("13x GATE_UP 4D lax.scan (1.78 GB)", _run_13_scan, blocks.swa0.gate_up),
    ("13x GATE_UP 3D separate list (1.78 GB)", _run_13_unrolled_list, gu_13_list),
]:
    o = fn(arg, x16); jax.block_until_ready(o)
    for _ in range(5): o = fn(arg, x16)
    jax.block_until_ready(o)
    t0 = time.perf_counter()
    for _ in range(40): o = fn(arg, x16)
    jax.block_until_ready(o)
    ms = (time.perf_counter() - t0) * 1e3 / 40
    gbps = (13 * 137.1e6 / 1e9) / (ms / 1e3)
    print(f"  {name:44s} | {ms:6.3f} ms (x4 = {ms*4:5.2f} ms) | {gbps:6.1f} GB/s", flush=True)
del gu_13_list

# ------------------------------------------------------------------
# TEST B: DFLASH-2 EXACT CAPTURE LAYER OFFSET (h0=after [0,12,24,36,48] vs h1=after [1,13,25,37,49])
#         AND UNARY LOGIT SCALING (raw vs 0.196116 + softcap 20)!
# ------------------------------------------------------------------
print("\n=== B. DFLASH-2 EXACT CAPTURE OFFSET & LOGIT TRANSFORM A/B ===", flush=True)

def forward_with_capture_slot(params, token_ids, positions, cache, capture_sub: int, write_kv: bool, return_all: bool, valid_mask=None):
    b, t = token_ids.shape
    swa_cap, glob_cap = cache.swa_k.shape[3], cache.glob_k.shape[2]
    if valid_mask is None:
        valid_mask = jnp.ones((b, t), dtype=jnp.bool_)
    h = _weightless_rms_norm(embed_lookup_fast(token_ids, params.embed_tokens), cfg.rms_norm_eps)
    cos, sin = _compute_rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
    swa_slots, glob_slots = positions % swa_cap, positions % glob_cap

    def _scan_mb(carry_h, xs):
        mb_w, sk_3, sv_3, gk, gv = xs
        h0, sk0, sv0, nk0, nv0 = _run_muse_layer(carry_h, mb_w.swa0, sk_3[0], sv_3[0], cache.swa_pos, positions, cache.seq_len, cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window, window_mask=None, write_kv=write_kv, use_w4a8=True, min_m=16)
        h1, sk1, sv1, nk1, nv1 = _run_muse_layer(h0, mb_w.swa1, sk_3[1], sv_3[1], cache.swa_pos, positions, cache.seq_len, cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window, window_mask=None, write_kv=write_kv, use_w4a8=True, min_m=16)
        h2, sk2, sv2, nk2, nv2 = _run_muse_layer(h1, mb_w.swa2, sk_3[2], sv_3[2], cache.swa_pos, positions, cache.seq_len, cos, sin, swa_slots, valid_mask, cfg=cfg, sliding_window=cfg.sliding_window, window_mask=None, write_kv=write_kv, use_w4a8=True, min_m=16)
        h3, gk_n, gv_n, nkg, nvg = _run_muse_layer(h2, mb_w.glob, gk, gv, cache.glob_pos, positions, cache.seq_len, None, None, glob_slots, valid_mask, cfg=cfg, sliding_window=None, window_mask=None, write_kv=write_kv, use_w4a8=True, min_m=16)
        cap_h = h0 if capture_sub == 0 else (h1 if capture_sub == 1 else h2)
        return h3, (jnp.stack([sk0, sk1, sk2], 0), jnp.stack([sv0, sv1, sv2], 0), gk_n, gv_n, cap_h, jnp.stack([nk0, nk1, nk2], 0), jnp.stack([nv0, nv1, nv2], 0), nkg, nvg)

    h_out, (nsk, nsv, ngk, ngv, h_cap_all, nks, nvs, nkg, nvg) = jax.lax.scan(_scan_mb, h, (params.blocks, cache.swa_k, cache.swa_v, cache.glob_k, cache.glob_v))
    h_final = _rms_norm(h_out, params.final_norm, cfg.rms_norm_eps)
    if return_all:
        logits = lm_head_forward(h_final, params.lm_head, min_m=16)
    else:
        li = jnp.clip(jnp.sum(valid_mask.astype(jnp.int32), axis=-1) - 1, 0, t - 1)
        logits = lm_head_forward(h_final[jnp.arange(b), li], params.lm_head, min_m=16)
    logits = jnp.float32(20.0) * jnp.tanh(logits * jnp.float32(cfg.output_multiplier) / jnp.float32(20.0))
    if write_kv:
        bi = jnp.arange(b, dtype=jnp.int32)[:, None]
        nc = MuseTurboCache(nsk, nsv, cache.swa_pos.at[bi, swa_slots].set(jnp.where(valid_mask, positions, cache.swa_pos[bi, swa_slots])), ngk, ngv, cache.glob_pos.at[bi, glob_slots].set(jnp.where(valid_mask, positions, cache.glob_pos[bi, glob_slots])), cache.seq_len + jnp.sum(valid_mask.astype(jnp.int32), axis=-1))
    else:
        nc = cache
    mb_ids = jnp.asarray([0, 3, 6, 9, 12], dtype=jnp.int32)
    return {"logits": logits, "cache": nc, "target_hidden": h_cap_all[mb_ids], "new_kv": (nks, nvs, nkg, nvg)}

prompts = [
    ("Code", "<|begin_of_text|><|start|>user<|message|>Write a clean Python function `lis_length(nums: list[int]) -> int` that computes the longest increasing subsequence length in O(n log n) time using bisect, with brief docstring and 3 assertions.<|eom|><|start|>assistant to=user<|message|>"),
    ("Math", "<|begin_of_text|><|start|>user<|message|>A train travels 180 km at 60 km/h and then 240 km at 80 km/h. Compute its average speed for the entire trip step by step.<|eom|><|start|>assistant to=user<|message|>"),
    ("Explain", "<|begin_of_text|><|start|>user<|message|>Explain how speculative decoding with a parallel block drafter speeds up LLM inference on TPUs in 4 concise bullet points.<|eom|><|start|>assistant to=user<|message|>"),
]

for cap_sub, use_cap_mult, label in [
    (0, False, "capture=BEFORE [1,13,25,37,49] (after 0,12,24,36,48) | raw logits"),
    (1, False, "capture=AFTER  [1,13,25,37,49] (current)             | raw logits"),
    (0, True,  "capture=BEFORE [1,13,25,37,49]                       | 0.196+cap20"),
    (1, True,  "capture=AFTER  [1,13,25,37,49]                       | 0.196+cap20"),
]:
    @jax.jit
    def _run_test(params, df_params, ta, pa, va):
        pr = forward_with_capture_slot(params, ta, pa, init_muse_turbo_cache(1, swa_cap=512, glob_cap=1024), cap_sub, True, False, va)
        ft = jnp.argmax(pr["logits"], axis=-1).astype(jnp.int32)
        dfc0 = dflash2_commit_context(df_params, pr["target_hidden"], pa, va, init_dflash2_cache(1, cap=512), df_cfg=df_cfg, use_w4a8=True, min_m=16)

        def _body(st):
            step, wp, anc, c, dfc = st
            ap = c.seq_len
            blk = 16
            block_ids = jnp.concatenate([anc[:, None], jnp.full((1, 15), df_cfg.mask_token_id, dtype=jnp.int32)], axis=1)
            block_pos = ap[:, None] + jnp.arange(blk, dtype=jnp.int32)[None, :]
            x = embed_lookup_fast(block_ids, params.embed_tokens)
            cos_b, sin_b = _compute_rope_cos_sin(block_pos, 128, df_cfg.rope_theta)
            def _conv(xx, dl, bs):
                c0 = bs[0][None, None, :].astype(jnp.bfloat16) + jnp.repeat(dl[:, :, 0, :].astype(jnp.bfloat16), 16, axis=-1)
                c1 = bs[1][None, None, :].astype(jnp.bfloat16) + jnp.repeat(dl[:, :, 1, :].astype(jnp.bfloat16), 16, axis=-1)
                return (c0 * xx + c1 * jnp.concatenate([jnp.zeros_like(xx[:, :1, :]), xx[:, :-1, :]], axis=1)).astype(xx.dtype)
            def _dl(cx, xs):
                lw, ck, cv = xs
                xn = _rms_norm(cx, lw.in_norm, 1e-5)
                ca = jnp.dot(xn.astype(jnp.bfloat16), lw.attn_conv_proj, preferred_element_type=jnp.float32).reshape(1, blk, 2, 2, 416)
                qkv = w4a8_linear(_conv(xn, ca[:, :, 0], lw.attn_conv_base[0]), lw.qkv_proj, min_m=16)
                q = _apply_rope_bthd(_rms_norm(qkv[..., :4096].reshape(1, blk, 32, 128), lw.q_norm, 1e-5), cos_b, sin_b)
                kb = _apply_rope_bthd(_rms_norm(qkv[..., 4096:5120].reshape(1, blk, 8, 128), lw.k_norm, 1e-5), cos_b, sin_b)
                vb = qkv[..., 5120:].reshape(1, blk, 8, 128)
                qg = q.reshape(1, blk, 8, 4, 128).astype(jnp.float32) * (128.0 ** -0.5)
                sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck.astype(jnp.float32))
                ctx_ok = (dfc.ctx_pos[:, None, :] >= 0) & (dfc.ctx_pos[:, None, :] < ap[:, None, None]) & ((block_pos[:, :, None] - dfc.ctx_pos[:, None, :]) < 2048)
                sc_ctx = jnp.where(ctx_ok[:, :, None, None, :], sc_ctx, -1e30)
                sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb.astype(jnp.float32))
                ma = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
                ec, eb = jnp.exp(sc_ctx - ma), jnp.exp(sc_blk - ma)
                dn = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(eb, axis=-1, keepdims=True) + 1e-12
                ao = (jnp.einsum("bthgs,bshd->bthgd", ec/dn, cv.astype(jnp.float32)) + jnp.einsum("bthgs,bshd->bthgd", eb/dn, vb.astype(jnp.float32))).reshape(1, blk, 4096).astype(cx.dtype)
                x1 = cx + _conv(w4a8_linear(ao, lw.o_proj, min_m=16), ca[:, :, 1], lw.attn_conv_base[1])
                x2n = _rms_norm(x1, lw.post_norm, 1e-5)
                cm = jnp.dot(x2n.astype(jnp.bfloat16), lw.mlp_conv_proj, preferred_element_type=jnp.float32).reshape(1, blk, 2, 2, 416)
                gu = w4a8_linear(_conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0]), lw.gate_up, min_m=16)
                ma2 = (jax.nn.silu(gu[..., :19968].astype(jnp.float32)) * gu[..., 19968:].astype(jnp.float32)).astype(x1.dtype)
                return x1 + _conv(w4a8_linear(ma2, lw.down, min_m=16), cm[:, :, 1], lw.mlp_conv_base[1]), None
            xo, _ = jax.lax.scan(_dl, x, (df_params.layers, dfc.ctx_k, dfc.ctx_v))
            hd = _rms_norm(xo[:, 1:, :], df_params.norm, 1e-5)
            lg = lm_head_forward(hd, params.lm_head, min_m=16)
            if use_cap_mult:
                lg = jnp.float32(20.0) * jnp.tanh(lg * jnp.float32(cfg.output_multiplier) / jnp.float32(20.0))
            ul, ci = jax.lax.approx_max_k(lg, 16, recall_target=0.99)
            sel_h = jnp.dot(hd.astype(jnp.bfloat16), df_params.selector_hidden_proj, preferred_element_type=jnp.float32)
            sv = df_params.selector_succ_codebook[ci].astype(jnp.float32)
            pi = jnp.concatenate([jnp.broadcast_to(anc[:, None, None], (1, 1, 16)), ci[:, :-1, :]], axis=1)
            pv = df_params.selector_pred_codebook[pi].astype(jnp.float32)
            lat = ul[:, :, None, :] + jnp.einsum("bepr,ber,becr->bepc", pv, sel_h, sv)
            prev = jnp.int32(0)
            toks = []
            for e in range(15):
                bc = jnp.argmax(lat[0, e, prev]).astype(jnp.int32)
                toks.append(ci[0, e, bc]); prev = bc
            draft_ids = jnp.stack(toks, 0)[None, :]
            res = forward_with_capture_slot(params, jnp.concatenate([anc[:, None], draft_ids], 1), block_pos, c, cap_sub, False, True)
            preds = jnp.argmax(res["logits"][0], axis=-1).astype(jnp.int32)
            n_acc = jnp.sum(jnp.cumprod((preds[:15] == draft_ids[0]).astype(jnp.int32)))
            n_emit = n_acc + jnp.int32(1)
            acc_nodes = jnp.arange(16, dtype=jnp.int32)
            nc = commit_tree_kv_b1(c, res["new_kv"], acc_nodes, n_emit, ap[0])
            ndfc = dflash2_commit_context(df_params, res["target_hidden"], block_pos, acc_nodes[None, :] < n_emit, dfc, df_cfg=df_cfg, use_w4a8=True, min_m=16)
            return (step + 1, wp + n_emit, preds[n_acc][None], nc, ndfc)
        st, wp, _, _, _ = jax.lax.while_loop(lambda s: (s[0] < 25) & (s[1] < 160), _body, (jnp.int32(0), jnp.int32(1), ft, pr["cache"], dfc0))
        return st, wp

    scores = []
    for pname, ptxt in prompts:
        pids = tok.encode(ptxt)
        pp = 64
        p_pad = pids[:pp] + [cfg.pad_token_id] * max(0, pp - len(pids))
        st, wp = _run_test(params, df_params, jnp.asarray([p_pad], dtype=jnp.int32), jnp.asarray([list(range(pp))], dtype=jnp.int32), jnp.asarray([[i < min(len(pids), pp) for i in range(pp)]], dtype=jnp.bool_))
        scores.append(f"{pname}={(int(wp)-1)/int(st):.2f}")
    print(f"  {label:66s} | " + " | ".join(scores), flush=True)
