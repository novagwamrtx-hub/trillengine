"""0-Second-Load Live Optimization Lab on `tpu-v6e1` (reuses `_CACHED_MUSE` in HBM!).

Tests:
  1. Pinpoint exact +2.50ms ghost in `dflash2_draft_block` + test 128-lane-aligned `grouped_conv` + 32k shortlist + `approx_max_k`!
  2. Test FIXED Pallas Mosaic TPU W4A8 kernel (`(g_pad, bn)` VMEM block / SMEM scales, ZERO `[G,M,N]` spill) on single op AND full 52L!
  3. Test `B=256` batched raw decode ceiling!
  4. Check Muse chat template + 32k/48k/65k hot-vocab shortlist DFlash-2 acceptance rate!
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
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

import trill.models.muse_turbo as _mt
if "_CACHED_MUSE" not in globals():
    importlib.reload(_mt)
from trill.models.muse_turbo import (
    W4GroupLinear,
    _apply_rope_bthd,
    _compute_rope_cos_sin,
    _rms_norm,
    embed_lookup_fast,
    init_dflash2_cache,
    init_muse_turbo_cache,
    lm_head_forward,
    load_muse_turbo_from_hf,
    muse_turbo_forward,
    w4a8_linear,
)

def timeit(name: str, fn, args, iters: int = 40, warmup: int = 6):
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
if "_CACHED_MUSE" not in _G:
    print("Loading _CACHED_MUSE...", flush=True)
    _G["_CACHED_MUSE"] = load_muse_turbo_from_hf(
        "/content/models/muse-int4", "/content/models/muse-dflash2", scale_dtype=jnp.bfloat16
    )
else:
    print("Reusing persistent _CACHED_MUSE from HBM (0.00s)!", flush=True)

cfg, params, df_params = _G["_CACHED_MUSE"]
# Re-wrap namedtuples into current module classes in case module was reloaded earlier!
if type(params.embed_tokens).__name__ == "MuseInt4EmbedTable" and not isinstance(params.embed_tokens, _mt.MuseInt4EmbedTable):
    params = _mt.MuseTurboParams(
        embed_tokens=_mt.MuseInt4EmbedTable(*params.embed_tokens),
        blocks=params.blocks,
        final_norm=params.final_norm,
        lm_head=_mt.W4GroupLinear(*params.lm_head) if type(params.lm_head).__name__ == "W4GroupLinear" else params.lm_head,
    )
    df_params = _mt.DFlash2TurboParams(
        fc=df_params.fc, hidden_norm=df_params.hidden_norm, layers=df_params.layers, norm=df_params.norm,
        selector_hidden_proj=df_params.selector_hidden_proj,
        selector_pred_codebook=df_params.selector_pred_codebook,
        selector_succ_codebook=df_params.selector_succ_codebook,
        draft_lm_head=params.lm_head if type(df_params.draft_lm_head).__name__ == "W4GroupLinear" else df_params.draft_lm_head,
        hot_token_ids=df_params.hot_token_ids,
    )
    _G["_CACHED_MUSE"] = (cfg, params, df_params)
df_cfg = cfg.dflash
dfc = init_dflash2_cache(1, cap=512)
anc = jnp.asarray([100], dtype=jnp.int32)
apos = jnp.asarray([32], dtype=jnp.int32)

# ------------------------------------------------------------------
# 1. HUNT & KILL THE +2.50 ms GHOST INSIDE dflash2_draft_block!
# ------------------------------------------------------------------
print("\n=== 1. KILLING THE 2.50 ms GHOST + ALIGNED CONV + 32K SHORTLIST IN DFLASH-2 ===", flush=True)

def _aligned_grouped_conv(x, delta, base):
    # x: [B, blk, D], delta: [B, blk, 2, 416], base: [2, D]
    # Expand delta [B, blk, 2, 416] -> [B, blk, 2, 6656] cleanly without 16-lane unaligned reshape!
    c0 = base[0][None, None, :].astype(jnp.bfloat16) + jnp.repeat(delta[:, :, 0, :].astype(jnp.bfloat16), 16, axis=-1)
    c1 = base[1][None, None, :].astype(jnp.bfloat16) + jnp.repeat(delta[:, :, 1, :].astype(jnp.bfloat16), 16, axis=-1)
    shifted = jnp.concatenate([jnp.zeros_like(x[:, :1, :]), x[:, :-1, :]], axis=1)
    return (c0 * x + c1 * shifted).astype(x.dtype)

def _fast_dflash2_draft(dp, emb, anchor_ids, anchor_pos, dc, head, use_approx_k=True, use_aligned_conv=True, unroll_df=1, return_walk=True):
    b = anchor_ids.shape[0]
    blk = 16
    num_groups = 416
    masks = jnp.full((b, blk - 1), df_cfg.mask_token_id, dtype=jnp.int32)
    block_ids = jnp.concatenate([anchor_ids[:, None], masks], axis=1)
    block_pos = anchor_pos[:, None] + jnp.arange(blk, dtype=jnp.int32)[None, :]
    x = embed_lookup_fast(block_ids, emb)
    cos_b, sin_b = _compute_rope_cos_sin(block_pos, 128, df_cfg.rope_theta)

    def _conv(xx, dl, bs):
        if use_aligned_conv:
            return _aligned_grouped_conv(xx, dl, bs)
        return _mt._dflash2_grouped_conv(xx, dl, bs, 16)

    def _body(cx, xs):
        lw, ck, cv = xs
        xn = _rms_norm(cx, lw.in_norm, 1e-5)
        ca = jnp.dot(xn.astype(jnp.bfloat16), lw.attn_conv_proj, preferred_element_type=jnp.float32).reshape(b, blk, 2, 2, num_groups)
        h_in = _conv(xn, ca[:, :, 0], lw.attn_conv_base[0])
        qkv = w4a8_linear(h_in, lw.qkv_proj, min_m=16)
        q = _apply_rope_bthd(_rms_norm(qkv[..., :4096].reshape(b, blk, 32, 128), lw.q_norm, 1e-5), cos_b, sin_b)
        kb = _apply_rope_bthd(_rms_norm(qkv[..., 4096:5120].reshape(b, blk, 8, 128), lw.k_norm, 1e-5), cos_b, sin_b)
        vb = qkv[..., 5120:].reshape(b, blk, 8, 128)
        qg = q.reshape(b, blk, 8, 4, 128).astype(jnp.float32) * (128.0 ** -0.5)
        sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck.astype(jnp.float32))
        ctx_ok = (dc.ctx_pos[:, None, :] >= 0) & (dc.ctx_pos[:, None, :] < anchor_pos[:, None, None]) & ((block_pos[:, :, None] - dc.ctx_pos[:, None, :]) < 2048)
        sc_ctx = jnp.where(ctx_ok[:, :, None, None, :], sc_ctx, -1e30)
        sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb.astype(jnp.float32))
        ma = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
        ec, eb = jnp.exp(sc_ctx - ma), jnp.exp(sc_blk - ma)
        dn = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(eb, axis=-1, keepdims=True) + 1e-12
        ao = (jnp.einsum("bthgs,bshd->bthgd", ec/dn, cv.astype(jnp.float32)) + jnp.einsum("bthgs,bshd->bthgd", eb/dn, vb.astype(jnp.float32))).reshape(b, blk, 4096).astype(cx.dtype)
        o = _conv(w4a8_linear(ao, lw.o_proj, min_m=16), ca[:, :, 1], lw.attn_conv_base[1])
        x1 = cx + o
        x2n = _rms_norm(x1, lw.post_norm, 1e-5)
        cm = jnp.dot(x2n.astype(jnp.bfloat16), lw.mlp_conv_proj, preferred_element_type=jnp.float32).reshape(b, blk, 2, 2, num_groups)
        m_in = _conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0])
        gu = w4a8_linear(m_in, lw.gate_up, min_m=16)
        ma2 = (jax.nn.silu(gu[..., :19968].astype(jnp.float32)) * gu[..., 19968:].astype(jnp.float32)).astype(x1.dtype)
        mo = _conv(w4a8_linear(ma2, lw.down, min_m=16), cm[:, :, 1], lw.mlp_conv_base[1])
        return x1 + mo, None

    xo, _ = jax.lax.scan(_body, x, (dp.layers, dc.ctx_k, dc.ctx_v), unroll=unroll_df)
    hd = _rms_norm(xo[:, 1:, :], dp.norm, 1e-5)
    logits = lm_head_forward(hd, head, min_m=16)
    if use_approx_k:
        ul, ci = jax.lax.approx_max_k(logits, 16, recall_target=0.99)
    else:
        ul, ci = jax.lax.top_k(logits, 16)
    sel_h = jnp.dot(hd.astype(jnp.bfloat16), dp.selector_hidden_proj, preferred_element_type=jnp.float32)
    sv = dp.selector_succ_codebook[ci].astype(jnp.float32)
    pi = jnp.concatenate([jnp.broadcast_to(anchor_ids[:, None, None], (b, 1, 16)), ci[:, :-1, :]], axis=1)
    pv = dp.selector_pred_codebook[pi].astype(jnp.float32)
    lat = ul[:, :, None, :] + jnp.einsum("bepr,ber,becr->bepc", pv, sel_h, sv)
    if not return_walk:
        return lat
    # Unrolled Python loop of 15 steps (no lax.scan overhead!)
    prev = jnp.zeros((b,), dtype=jnp.int32)
    toks = []
    ar_b = jnp.arange(b)
    for e in range(15):
        best_c = jnp.argmax(lat[ar_b, e, prev], axis=-1).astype(jnp.int32)
        toks.append(ci[ar_b, e, best_c])
        prev = best_c
    return jnp.stack(toks, axis=1)

short32_head = W4GroupLinear(
    w_i4=params.lm_head.w_i4[:, :, :32768],
    sc_gn=params.lm_head.sc_gn[:, :32768],
    off_sc_gn=params.lm_head.off_sc_gn[:, :32768],
)
short64_head = W4GroupLinear(
    w_i4=params.lm_head.w_i4[:, :, :65536],
    sc_gn=params.lm_head.sc_gn[:, :65536],
    off_sc_gn=params.lm_head.off_sc_gn[:, :65536],
)

timeit("OLD dflash2_draft_block (baseline)", lambda dp, e, a, ap, dc: _mt.dflash2_draft_block(dp, e, a, ap, dc, df_cfg=df_cfg, use_w4a8=True, min_m=16)[0], (df_params, params.embed_tokens, anc, apos, dfc))
timeit("NEW full 202k + orig_conv + exact top_k + unroll_walk", lambda dp, e, a, ap, dc, h: _fast_dflash2_draft(dp, e, a, ap, dc, h, False, False, 1, True), (df_params, params.embed_tokens, anc, apos, dfc, params.lm_head))
timeit("NEW full 202k + aligned_conv + exact top_k", lambda dp, e, a, ap, dc, h: _fast_dflash2_draft(dp, e, a, ap, dc, h, False, True, 1, True), (df_params, params.embed_tokens, anc, apos, dfc, params.lm_head))
timeit("NEW full 202k + aligned_conv + approx_max_k", lambda dp, e, a, ap, dc, h: _fast_dflash2_draft(dp, e, a, ap, dc, h, True, True, 1, True), (df_params, params.embed_tokens, anc, apos, dfc, params.lm_head))
timeit("NEW full 202k + aligned_conv + approx_k + unroll=5", lambda dp, e, a, ap, dc, h: _fast_dflash2_draft(dp, e, a, ap, dc, h, True, True, 5, True), (df_params, params.embed_tokens, anc, apos, dfc, params.lm_head))
timeit("NEW 64k shortlist + aligned_conv + approx_k + unroll=5", lambda dp, e, a, ap, dc, h: _fast_dflash2_draft(dp, e, a, ap, dc, h, True, True, 5, True), (df_params, params.embed_tokens, anc, apos, dfc, short64_head))
timeit("NEW 32k shortlist + aligned_conv + approx_k + unroll=5", lambda dp, e, a, ap, dc, h: _fast_dflash2_draft(dp, e, a, ap, dc, h, True, True, 5, True), (df_params, params.embed_tokens, anc, apos, dfc, short32_head))

# ------------------------------------------------------------------
# 2. FIXED PALLAS MOSAIC TPU CUSTOM W4A8 KERNEL (ZERO [G,M,N] SPILL!)
# ------------------------------------------------------------------
print("\n=== 2. FIXED PALLAS MOSAIC TPU W4A8 KERNEL (SINGLE OP + FULL 52L!) ===", flush=True)
w_gu0 = jax.tree_util.tree_map(lambda a: a[0], params.blocks.swa0.gate_up)

def pallas_w4a8_v2(x_mk, w_i4_gkn, sc_gn, off_sc_gn, bn=1024):
    """Pallas Mosaic TPU W4A8 kernel: loads (256, bn) int4 + (g_pad, bn) scale into VMEM,
    accumulates `dot(x_i8, w_i4) * sc` strictly inside VMEM (ZERO [G,M,N] HBM spill!)."""
    m, k = x_mk.shape
    g, gs, n = w_i4_gkn.shape
    xf = x_mk.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1)
    xsc = jnp.where(amax > 0.0, amax / 127.0, 1.0)
    xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
    xsum = jnp.sum(xq.reshape(m, g, gs).astype(jnp.int32), axis=-1).astype(jnp.float32)
    w_kn = w_i4_gkn.reshape(k, n)
    # Pad sc_gn along G to multiple of 8 so BlockSpec (g_pad, bn) is (8, 128)-aligned!
    g_pad = ((g + 7) // 8) * 8
    sc_pad = jnp.pad(sc_gn.astype(jnp.bfloat16), ((0, g_pad - g), (0, 0))) if g_pad != g else sc_gn.astype(jnp.bfloat16)
    bm = m

    def _kern(x_ref, w_ref, sc_ref, acc_vmem, out_ref):
        kk = pl.program_id(1)
        @pl.when(kk == 0)
        def _z():
            acc_vmem[...] = jnp.zeros((bm, bn), dtype=jnp.float32)
        # Cast int4 -> int8 in VPU registers, run 1,486 TOPS INT8 MXU!
        dot_i32 = jax.lax.dot_general(
            x_ref[...],
            w_ref[...].astype(jnp.int8),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        # Broadcast row kk from VMEM sc_ref [g_pad, bn] (tiny 64 KB!)
        sc_row = sc_ref[pl.ds(kk, 1), :].astype(jnp.float32)  # [1, bn]
        acc_vmem[...] += dot_i32.astype(jnp.float32) * sc_row
        @pl.when(kk == g - 1)
        def _st():
            out_ref[...] = acc_vmem[...]

    y = pl.pallas_call(
        _kern,
        out_shape=jax.ShapeDtypeStruct((bm, n), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n // bn, g),
            in_specs=[
                pl.BlockSpec((bm, gs), lambda j, kk: (0, kk)),
                pl.BlockSpec((gs, bn), lambda j, kk: (kk, j)),
                pl.BlockSpec((g_pad, bn), lambda j, kk: (0, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda j, kk: (0, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=96 * 1024 * 1024,
        ),
    )(xq, w_kn, sc_pad)
    y = (y + jnp.dot(xsum, off_sc_gn.astype(jnp.float32))) * xsc[:, None]
    return y.astype(jnp.bfloat16)

for M in (8, 16, 32, 64, 128):
    xm = jnp.ones((M, 6656), dtype=jnp.bfloat16)
    _, y_xla = timeit(f"MLP_GATE_UP M={M:3d} XLA w4a8", lambda x, w: w4a8_linear(x, w, min_m=M), (xm, w_gu0), iters=60)
    for bn in (512, 1024, 1536):
        if 39936 % bn != 0:
            continue
        try:
            _, y_pal = timeit(
                f"MLP_GATE_UP M={M:3d} PALLAS v2 (bn={bn:4d})",
                lambda x, w, s, os_, b=bn: pallas_w4a8_v2(x, w, s, os_, bn=b),
                (xm, w_gu0.w_i4, w_gu0.sc_gn, w_gu0.off_sc_gn),
                iters=60,
            )
            if M == 16 and bn == 1024:
                print(f"    Pallas v2 vs XLA max_abs_diff = {float(jnp.max(jnp.abs(y_xla.astype(jnp.float32) - y_pal.astype(jnp.float32)))):.6f}", flush=True)
        except Exception as e:
            print(f"  MLP_GATE_UP M={M:3d} PALLAS bn={bn} ERR: {type(e).__name__}: {str(e)[:140]}", flush=True)

# Also test Pallas v2 across ALL 52 LAYERS if it worked!
try:
    def _pal_52l(blocks, x_init):
        def _mb(h, mb):
            for lw in (mb.swa0, mb.swa1, mb.swa2, mb.glob):
                q = pallas_w4a8_v2(h, lw.qkvg.w_i4, lw.qkvg.sc_gn, lw.qkvg.off_sc_gn, bn=512)
                o = pallas_w4a8_v2(q[:, :4096], lw.o_proj.w_i4, lw.o_proj.sc_gn, lw.o_proj.off_sc_gn, bn=512)
                h = h + o
                gu = pallas_w4a8_v2(h, lw.gate_up.w_i4, lw.gate_up.sc_gn, lw.gate_up.off_sc_gn, bn=1024)
                dn = pallas_w4a8_v2(gu[:, :19968], lw.down.w_i4, lw.down.sc_gn, lw.down.off_sc_gn, bn=512)
                h = h + dn
            return h, None
        hf, _ = jax.lax.scan(_mb, x_init, blocks)
        return hf
    for M in (8, 16, 32, 64, 128):
        timeit(f"52L MATMULS PALLAS v2 M={M:3d}", _pal_52l, (params.blocks, jnp.ones((M, 6656), dtype=jnp.bfloat16)), iters=20)
except Exception as e:
    print(f"  52L PALLAS v2 ERR: {type(e).__name__}: {str(e)[:180]}", flush=True)

# ------------------------------------------------------------------
# 3. B=256 RAW BATCHED CEILING!
# ------------------------------------------------------------------
print("\n=== 3. B=256 BATCHED DECODE CEILING ===", flush=True)
try:
    c256 = init_muse_turbo_cache(256, swa_cap=64, glob_cap=128)
    t256 = jnp.ones((256, 1), dtype=jnp.int32)
    p256 = jnp.full((256, 1), 16, dtype=jnp.int32)
    ms256, _ = timeit(
        "Target B=256 T=1 decode (swa=64, glob=128)",
        lambda p, t, ps, c: muse_turbo_forward(p, t, ps, c, cfg=cfg, write_kv=True, return_all_logits=False, use_w4a8=True, min_m=256)["logits"],
        (params, t256, p256, c256),
        iters=15,
    )
    print(f"  >>> B=256 AGGREGATE: {256 * 1000.0 / ms256:.1f} tok/s ({1000.0/ms256:.1f} tok/s/user)", flush=True)
except Exception as e:
    print(f"  B=256 ERR: {e!r}", flush=True)
