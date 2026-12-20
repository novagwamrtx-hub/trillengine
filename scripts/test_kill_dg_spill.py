"""15-second 0s-load lab on `tpu-v6e1`:
  1. Test EVERY pure-XLA & Pallas trick to kill the +3.6ms `[G, M, N]` dg HBM spill on 52L!
  2. Test REAL Muse Glimmer 1.5 chat-templated prompts with fast `approx_max_k` DFlash-2 (full 202k vs 64k vs 32k shortlist)!
  3. Test Batched DFlash-2 (`B=4 x 16 = M=64`, `B=8 x 16 = M=128`) for peak multi-user tok/s!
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
    W4GroupLinear,
    _apply_rope_bthd,
    _compute_rope_cos_sin,
    _rms_norm,
    commit_tree_kv_b1,
    dflash2_commit_context,
    embed_lookup_fast,
    init_dflash2_cache,
    init_muse_turbo_cache,
    lm_head_forward,
    muse_turbo_forward,
    w4a8_linear,
)
from trill.weights.adapter import load_tokenizer


def timeit(name: str, fn, args, iters: int = 25, warmup: int = 5):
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
blocks = params.blocks

# ------------------------------------------------------------------
# 1. CAN WE KILL THE [G, M, N] HBM SPILL IN PURE XLA?!
# ------------------------------------------------------------------
print("\n=== 1. KILLING [G, M, N] HBM SPILL ON 52x MLP_GATE_UP (M=16, 32) ===", flush=True)
ws4_gu = (blocks.swa0.gate_up, blocks.swa1.gate_up, blocks.swa2.gate_up, blocks.glob.gate_up)

def _run_gu_variant(ws, x_in, variant: str):
    m = x_in.shape[0]
    def _lin(x, w):
        xf = x.astype(jnp.float32)
        amax = jnp.max(jnp.abs(xf), axis=-1)
        xsc = jnp.where(amax > 0.0, amax / 127.0, 1.0)
        xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
        xg = xq.reshape(m, 26, 256)
        xsum = jnp.sum(xg.astype(jnp.int32), axis=-1).astype(jnp.float32)

        if variant == "baseline_gmn_f32":
            dg = jax.lax.dot_general(xg, w.w_i4, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
            y = jnp.sum(dg * w.sc_gn.astype(jnp.float32)[:, None, :], axis=0)
        elif variant == "dg_bf16_reduce":
            # Cast dg int32 -> bf16 BEFORE multiply/reduce (cuts HBM traffic in HALF if spilled!)
            dg = jax.lax.dot_general(xg, w.w_i4, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.bfloat16)
            y = jnp.sum((dg * w.sc_gn[:, None, :]).astype(jnp.float32), axis=0)
        elif variant == "dg_bf16_einsum":
            dg = jax.lax.dot_general(xg, w.w_i4, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.bfloat16)
            y = jnp.einsum("gmn,gn->mn", dg, w.sc_gn, preferred_element_type=jnp.float32)
        elif variant == "pre_mul_x_by_1_raw_dot_floor":
            # Lower bound floor: single raw i8 x i4 dot_general with NO group axis (pure 0.5B/param HBM floor!)
            w2d = w.w_i4.reshape(6656, 39936)
            y = jax.lax.dot_general(xq, w2d, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32)
        elif variant == "fori_g_26":
            # Accumulate over g=0..25 in a loop? Wait: compare 26-step loop vs 13-step pairs!
            def _step(g_idx, acc):
                d = jax.lax.dot_general(xg[:, g_idx, :], w.w_i4[g_idx], (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32)
                return acc + d * w.sc_gn[g_idx].astype(jnp.float32)[None, :]
            y = jax.lax.fori_loop(0, 26, _step, jnp.zeros((m, 39936), dtype=jnp.float32))
        elif variant == "dot_mng_layout":
            # Keep G as batch, swap LHS/RHS so output is [G, N, M]? No, try w_i4 as LHS: [G, N, M]
            dg = jax.lax.dot_general(w.w_i4, xg, (((1,), (2,)), ((0,), (1,))), preferred_element_type=jnp.int32).astype(jnp.float32)
            # dg: [G, N, M]
            y = jnp.transpose(jnp.sum(dg * w.sc_gn.astype(jnp.float32)[:, :, None], axis=0), (1, 0))
        y = (y + jnp.dot(xsum, w.off_sc_gn.astype(jnp.float32))) * xsc[:, None]
        return y.astype(jnp.bfloat16)

    def _mb(h, w4):
        acc = h
        for w in w4:
            y = _lin(acc, w)
            acc = acc + y[:, :6656]
        return acc, None
    out, _ = jax.lax.scan(_mb, x_in, ws)
    return out

for M in (16, 32):
    xm = jnp.ones((M, 6656), dtype=jnp.bfloat16)
    for var in ("baseline_gmn_f32", "dg_bf16_reduce", "dg_bf16_einsum", "dot_mng_layout", "fori_g_26", "pre_mul_x_by_1_raw_dot_floor"):
        ms, _ = timeit(f"52x GATE_UP M={M:2d} [{var:28s}]", lambda w, x, v=var: _run_gu_variant(w, x, v), (ws4_gu, xm), iters=18)

# ------------------------------------------------------------------
# 2. REAL MUSE CHAT TEMPLATE + FAST APPROX_MAX_K DFLASH-2 (202K vs 64K vs 32K)!
# ------------------------------------------------------------------
print("\n=== 2. REAL MUSE CHAT TEMPLATE + FAST DFLASH-2 (approx_max_k: 202k vs 64k vs 32k) ===", flush=True)
tok = load_tokenizer("/content/models/muse-int4")

# Inspect Muse chat format from tokenizer!
chat_prompts = [
    ("Code", "<|begin_of_text|><|start|>user<|message|>Write a clean Python function `lis_length(nums: list[int]) -> int` that computes the longest increasing subsequence length in O(n log n) time using bisect, with brief docstring and 3 assertions.<|eom|><|start|>assistant to=user<|message|>"),
    ("Math", "<|begin_of_text|><|start|>user<|message|>A train travels 180 km at 60 km/h and then 240 km at 80 km/h. Compute its average speed for the entire trip step by step.<|eom|><|start|>assistant to=user<|message|>"),
    ("JSON", '<|begin_of_text|><|start|>user<|message|>Return ONLY a valid JSON array of 4 planets (Mercury, Venus, Earth, Mars) with keys "name", "radius_km", "moons", "has_rings".<|eom|><|start|>assistant to=user<|message|>'),
    ("Explain", "<|begin_of_text|><|start|>user<|message|>Explain how speculative decoding with a parallel block drafter speeds up LLM inference on TPUs in 4 concise bullet points.<|eom|><|start|>assistant to=user<|message|>"),
]

def _fast_df_step(params, df_params, anchor_id, cache, df_cache, draft_head):
    anchor_pos = cache.seq_len
    b = 1
    blk = 16
    masks = jnp.full((1, 15), df_cfg.mask_token_id, dtype=jnp.int32)
    block_ids = jnp.concatenate([anchor_id[:, None], masks], axis=1)
    block_pos = anchor_pos[:, None] + jnp.arange(blk, dtype=jnp.int32)[None, :]
    x = embed_lookup_fast(block_ids, params.embed_tokens)
    cos_b, sin_b = _compute_rope_cos_sin(block_pos, 128, df_cfg.rope_theta)

    def _conv(xx, dl, bs):
        c0 = bs[0][None, None, :].astype(jnp.bfloat16) + jnp.repeat(dl[:, :, 0, :].astype(jnp.bfloat16), 16, axis=-1)
        c1 = bs[1][None, None, :].astype(jnp.bfloat16) + jnp.repeat(dl[:, :, 1, :].astype(jnp.bfloat16), 16, axis=-1)
        sh = jnp.concatenate([jnp.zeros_like(xx[:, :1, :]), xx[:, :-1, :]], axis=1)
        return (c0 * xx + c1 * sh).astype(xx.dtype)

    def _body(cx, xs):
        lw, ck, cv = xs
        xn = _rms_norm(cx, lw.in_norm, 1e-5)
        ca = jnp.dot(xn.astype(jnp.bfloat16), lw.attn_conv_proj, preferred_element_type=jnp.float32).reshape(1, blk, 2, 2, 416)
        h_in = _conv(xn, ca[:, :, 0], lw.attn_conv_base[0])
        qkv = w4a8_linear(h_in, lw.qkv_proj, min_m=16)
        q = _apply_rope_bthd(_rms_norm(qkv[..., :4096].reshape(1, blk, 32, 128), lw.q_norm, 1e-5), cos_b, sin_b)
        kb = _apply_rope_bthd(_rms_norm(qkv[..., 4096:5120].reshape(1, blk, 8, 128), lw.k_norm, 1e-5), cos_b, sin_b)
        vb = qkv[..., 5120:].reshape(1, blk, 8, 128)
        qg = q.reshape(1, blk, 8, 4, 128).astype(jnp.float32) * (128.0 ** -0.5)
        sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck.astype(jnp.float32))
        ctx_ok = (df_cache.ctx_pos[:, None, :] >= 0) & (df_cache.ctx_pos[:, None, :] < anchor_pos[:, None, None]) & ((block_pos[:, :, None] - df_cache.ctx_pos[:, None, :]) < 2048)
        sc_ctx = jnp.where(ctx_ok[:, :, None, None, :], sc_ctx, -1e30)
        sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb.astype(jnp.float32))
        ma = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
        ec, eb = jnp.exp(sc_ctx - ma), jnp.exp(sc_blk - ma)
        dn = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(eb, axis=-1, keepdims=True) + 1e-12
        ao = (jnp.einsum("bthgs,bshd->bthgd", ec/dn, cv.astype(jnp.float32)) + jnp.einsum("bthgs,bshd->bthgd", eb/dn, vb.astype(jnp.float32))).reshape(1, blk, 4096).astype(cx.dtype)
        o = _conv(w4a8_linear(ao, lw.o_proj, min_m=16), ca[:, :, 1], lw.attn_conv_base[1])
        x1 = cx + o
        x2n = _rms_norm(x1, lw.post_norm, 1e-5)
        cm = jnp.dot(x2n.astype(jnp.bfloat16), lw.mlp_conv_proj, preferred_element_type=jnp.float32).reshape(1, blk, 2, 2, 416)
        m_in = _conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0])
        gu = w4a8_linear(m_in, lw.gate_up, min_m=16)
        ma2 = (jax.nn.silu(gu[..., :19968].astype(jnp.float32)) * gu[..., 19968:].astype(jnp.float32)).astype(x1.dtype)
        mo = _conv(w4a8_linear(ma2, lw.down, min_m=16), cm[:, :, 1], lw.mlp_conv_base[1])
        return x1 + mo, None

    xo, _ = jax.lax.scan(_body, x, (df_params.layers, df_cache.ctx_k, df_cache.ctx_v))
    hd = _rms_norm(xo[:, 1:, :], df_params.norm, 1e-5)
    logits = lm_head_forward(hd, draft_head, min_m=16)
    ul, ci = jax.lax.approx_max_k(logits, 16, recall_target=0.99)
    sel_h = jnp.dot(hd.astype(jnp.bfloat16), df_params.selector_hidden_proj, preferred_element_type=jnp.float32)
    sv = df_params.selector_succ_codebook[ci].astype(jnp.float32)
    pi = jnp.concatenate([jnp.broadcast_to(anchor_id[:, None, None], (1, 1, 16)), ci[:, :-1, :]], axis=1)
    pv = df_params.selector_pred_codebook[pi].astype(jnp.float32)
    lat = ul[:, :, None, :] + jnp.einsum("bepr,ber,becr->bepc", pv, sel_h, sv)
    prev = jnp.int32(0)
    toks = []
    for e in range(15):
        bc = jnp.argmax(lat[0, e, prev]).astype(jnp.int32)
        toks.append(ci[0, e, bc])
        prev = bc
    draft_ids = jnp.stack(toks, axis=0)[None, :]

    blk_ids = jnp.concatenate([anchor_id[:, None], draft_ids], axis=1)
    res = muse_turbo_forward(
        params, blk_ids, block_pos, cache, cfg=cfg, write_kv=False,
        return_all_logits=True, capture_dflash_hidden=True, return_new_kv=True,
        use_w4a8=True, min_m=16,
    )
    preds = jnp.argmax(res["logits"][0], axis=-1).astype(jnp.int32)
    n_acc = jnp.sum(jnp.cumprod((preds[:15] == draft_ids[0]).astype(jnp.int32)))
    n_emit = n_acc + jnp.int32(1)
    next_anc = preds[n_acc][None]
    acc_nodes = jnp.arange(16, dtype=jnp.int32)
    new_c = commit_tree_kv_b1(cache, res["new_kv"], acc_nodes, n_emit, anchor_pos[0])
    new_dfc = dflash2_commit_context(
        df_params, res["target_hidden"], block_pos, acc_nodes[None, :] < n_emit, df_cache,
        df_cfg=df_cfg, use_w4a8=True, min_m=16,
    )
    return preds, n_emit, next_anc, new_c, new_dfc

@jax.jit
def run_fast_linear(params, df_params, first_tok, cache, df_cache, draft_head):
    out_buf = jnp.zeros((512,), dtype=jnp.int32).at[0].set(first_tok[0])
    def _cond(st):
        step, wp, anc, c, dfc, buf = st
        return (step < 40) & (wp < 220)
    def _body(st):
        step, wp, anc, c, dfc, buf = st
        preds, n_emit, next_anc, nc, ndfc = _fast_df_step(params, df_params, anc, c, dfc, draft_head)
        acc_idx = jnp.arange(16, dtype=jnp.int32)
        sidx = jnp.clip(wp + acc_idx, 0, 511)
        buf = buf.at[sidx].set(jnp.where(acc_idx < n_emit, preds, buf[sidx]))
        return (step + 1, wp + n_emit, next_anc, nc, ndfc, buf)
    steps, wp, _, _, _, buf = jax.lax.while_loop(_cond, _body, (jnp.int32(0), jnp.int32(1), first_tok, cache, df_cache, out_buf))
    return steps, wp, buf

@jax.jit
def prefill_64(params, ta, pa, va, c0):
    return muse_turbo_forward(params, ta, pa, c0, cfg=cfg, valid_mask=va, write_kv=True, return_all_logits=False, capture_dflash_hidden=True, use_w4a8=True, min_m=64)

@jax.jit
def df_commit_64(df_params, th, pa, va, dfc0):
    return dflash2_commit_context(df_params, th, pa, va, dfc0, df_cfg=df_cfg, use_w4a8=True, min_m=64)

short32 = W4GroupLinear(params.lm_head.w_i4[:, :, :32768], params.lm_head.sc_gn[:, :32768], params.lm_head.off_sc_gn[:, :32768])
short64 = W4GroupLinear(params.lm_head.w_i4[:, :, :65536], params.lm_head.sc_gn[:, :65536], params.lm_head.off_sc_gn[:, :65536])

for hname, hobj in [("FULL-202k+approx_k", params.lm_head), ("SHORT-64k+approx_k", short64), ("SHORT-32k+approx_k", short32)]:
    print(f"\n  --- Drafter head: {hname} ---", flush=True)
    # Warmup compile once
    pids0 = tok.encode(chat_prompts[0][1])
    pp = 64
    p0 = pids0[:pp] + [cfg.pad_token_id] * max(0, pp - len(pids0))
    ta = jnp.asarray([p0], dtype=jnp.int32)
    pa = jnp.asarray([list(range(pp))], dtype=jnp.int32)
    va = jnp.asarray([[i < min(len(pids0), pp) for i in range(pp)]], dtype=jnp.bool_)
    pr = prefill_64(params, ta, pa, va, init_muse_turbo_cache(1, swa_cap=512, glob_cap=1024))
    ft = jnp.argmax(pr["logits"], axis=-1).astype(jnp.int32)
    dfc0 = df_commit_64(df_params, pr["target_hidden"], pa, va, init_dflash2_cache(1, cap=512))
    s_w, n_w, b_w = run_fast_linear(params, df_params, ft, pr["cache"], dfc0, hobj)
    jax.block_until_ready(b_w)

    for pname, ptxt in chat_prompts:
        pids = tok.encode(ptxt)
        tl = len(pids)
        p_pad = pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl)
        ta = jnp.asarray([p_pad], dtype=jnp.int32)
        pa = jnp.asarray([list(range(pp))], dtype=jnp.int32)
        va = jnp.asarray([[i < min(tl, pp) for i in range(pp)]], dtype=jnp.bool_)
        pr = prefill_64(params, ta, pa, va, init_muse_turbo_cache(1, swa_cap=512, glob_cap=1024))
        ft = jnp.argmax(pr["logits"], axis=-1).astype(jnp.int32)
        dfc0 = df_commit_64(df_params, pr["target_hidden"], pa, va, init_dflash2_cache(1, cap=512))
        jax.block_until_ready(dfc0.ctx_k)
        t0 = time.perf_counter()
        st, nt, buf = run_fast_linear(params, df_params, ft, pr["cache"], dfc0, hobj)
        jax.block_until_ready(buf)
        dt = time.perf_counter() - t0
        gen = int(nt) - 1
        stp = int(st)
        print(f"    [{pname:7s}] {gen/dt:6.1f} tok/s | {gen/stp:5.2f} tok/step | {dt*1e3/stp:5.2f} ms/step", flush=True)
        if hname == "FULL-202k+approx_k":
            print(f"      out: {tok.decode([int(x) for x in np.asarray(buf)[:65]])!r}", flush=True)
