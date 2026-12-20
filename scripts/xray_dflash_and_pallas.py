"""Surgical X-Ray: (1) Find the 4.0ms bug inside dflash2_draft_block!
(2) Test lax.scan unroll + Pallas Mosaic TPU W4A8 kernel to break past 12.5ms -> ~9.5ms on Target 52L!
(3) Check Muse tokenizer top-32k/64k coverage & B=64/128/256 batched ceiling!

Caches loaded model in IPython globals (`_CACHED_MUSE`) so future runs start in 0.0s!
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
importlib.reload(_mt)
from trill.models.muse_turbo import (
    _apply_rope_bthd,
    _compute_rope_cos_sin,
    _dflash2_grouped_conv,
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
    print(f"  {name:56s} | {ms:7.3f} ms", flush=True)
    return ms, out


# Reuse weights across IPython cells if already loaded!
_G = globals()
if "_CACHED_MUSE" not in _G:
    print("Loading Muse + DFlash-2 once into persistent kernel globals...", flush=True)
    _G["_CACHED_MUSE"] = load_muse_turbo_from_hf(
        "/content/models/muse-int4",
        "/content/models/muse-dflash2",
        scale_dtype=jnp.bfloat16,
    )
else:
    print("Reusing persistent _CACHED_MUSE from HBM (0.00s load)!", flush=True)

cfg, params, df_params = _G["_CACHED_MUSE"]
df_cfg = cfg.dflash
dfc = init_dflash2_cache(1, cap=512)
anc = jnp.asarray([100], dtype=jnp.int32)
apos = jnp.asarray([32], dtype=jnp.int32)

print("\n=== 1. LINE-BY-LINE X-RAY OF dflash2_draft_block (WHERE ARE THE 5.53 ms?!) ===", flush=True)
blk = 16
masks = jnp.full((1, blk - 1), df_cfg.mask_token_id, dtype=jnp.int32)
block_ids = jnp.concatenate([anc[:, None], masks], axis=1)
block_pos = apos[:, None] + jnp.arange(blk, dtype=jnp.int32)[None, :]
_, x0 = timeit("1a. embed_lookup_fast(MuseInt4EmbedTable, [1,16])", lambda ids, e: embed_lookup_fast(ids, e), (block_ids, params.embed_tokens))

# Single DFlash layer breakdown (all 5 via scan)
cos_b, sin_b = _compute_rope_cos_sin(block_pos, 128, df_cfg.rope_theta)

def _df_5l_only(x, dp, dc, cb, sb, bp, ap):
    num_groups = 6656 // 16
    def _body(cx, xs):
        lw, ck, cv = xs
        xn = _rms_norm(cx, lw.in_norm, 1e-5)
        ca = jnp.dot(xn.astype(jnp.bfloat16), lw.attn_conv_proj, preferred_element_type=jnp.float32).reshape(1, blk, 2, 2, num_groups)
        h_in = _dflash2_grouped_conv(xn, ca[:, :, 0], lw.attn_conv_base[0], 16)
        qkv = w4a8_linear(h_in, lw.qkv_proj, min_m=16)
        q = _apply_rope_bthd(_rms_norm(qkv[..., :4096].reshape(1, blk, 32, 128), lw.q_norm, 1e-5), cb, sb)
        kb = _apply_rope_bthd(_rms_norm(qkv[..., 4096:5120].reshape(1, blk, 8, 128), lw.k_norm, 1e-5), cb, sb)
        vb = qkv[..., 5120:].reshape(1, blk, 8, 128)
        qg = q.reshape(1, blk, 8, 4, 128).astype(jnp.float32) * (128.0 ** -0.5)
        sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck.astype(jnp.float32))
        ctx_ok = (dc.ctx_pos[:, None, :] >= 0) & (dc.ctx_pos[:, None, :] < ap[:, None, None]) & ((bp[:, :, None] - dc.ctx_pos[:, None, :]) < 2048)
        sc_ctx = jnp.where(ctx_ok[:, :, None, None, :], sc_ctx, -1e30)
        sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb.astype(jnp.float32))
        ma = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
        ec, eb = jnp.exp(sc_ctx - ma), jnp.exp(sc_blk - ma)
        dn = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(eb, axis=-1, keepdims=True) + 1e-12
        ao = (jnp.einsum("bthgs,bshd->bthgd", ec/dn, cv.astype(jnp.float32)) + jnp.einsum("bthgs,bshd->bthgd", eb/dn, vb.astype(jnp.float32))).reshape(1, blk, 4096).astype(cx.dtype)
        o = _dflash2_grouped_conv(w4a8_linear(ao, lw.o_proj, min_m=16), ca[:, :, 1], lw.attn_conv_base[1], 16)
        x1 = cx + o
        x2n = _rms_norm(x1, lw.post_norm, 1e-5)
        cm = jnp.dot(x2n.astype(jnp.bfloat16), lw.mlp_conv_proj, preferred_element_type=jnp.float32).reshape(1, blk, 2, 2, num_groups)
        m_in = _dflash2_grouped_conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0], 16)
        gu = w4a8_linear(m_in, lw.gate_up, min_m=16)
        ma2 = (jax.nn.silu(gu[..., :19968].astype(jnp.float32)) * gu[..., 19968:].astype(jnp.float32)).astype(x1.dtype)
        mo = _dflash2_grouped_conv(w4a8_linear(ma2, lw.down, min_m=16), cm[:, :, 1], lw.mlp_conv_base[1], 16)
        return x1 + mo, None
    xo, _ = jax.lax.scan(_body, x, (dp.layers, dc.ctx_k, dc.ctx_v))
    return _rms_norm(xo[:, 1:, :], dp.norm, 1e-5)

_, h_draft = timeit("1b. DFlash-2 5L backbone ONLY (scan, unroll=1)", _df_5l_only, (x0, df_params, dfc, cos_b, sin_b, block_pos, apos))

def _df_5l_no_conv(x, dp, dc, cb, sb, bp, ap):
    def _body(cx, xs):
        lw, ck, cv = xs
        xn = _rms_norm(cx, lw.in_norm, 1e-5)
        qkv = w4a8_linear(xn, lw.qkv_proj, min_m=16)
        o = w4a8_linear(qkv[..., :4096], lw.o_proj, min_m=16)
        x1 = cx + o
        gu = w4a8_linear(x1, lw.gate_up, min_m=16)
        mo = w4a8_linear(gu[..., :19968], lw.down, min_m=16)
        return x1 + mo, None
    xo, _ = jax.lax.scan(_body, x, (dp.layers, dc.ctx_k, dc.ctx_v))
    return xo

timeit("1c. DFlash-2 5L W4A8 matmuls ONLY (no conv/attn)", _df_5l_no_conv, (x0, df_params, dfc, cos_b, sin_b, block_pos, apos))

def _df_convs_only(x, dp):
    def _body(cx, lw):
        ca = jnp.dot(cx.astype(jnp.bfloat16), lw.attn_conv_proj, preferred_element_type=jnp.float32)
        cm = jnp.dot(cx.astype(jnp.bfloat16), lw.mlp_conv_proj, preferred_element_type=jnp.float32)
        return cx + (ca[..., :1] + cm[..., :1]).astype(cx.dtype), None
    xo, _ = jax.lax.scan(_body, x, dp.layers)
    return xo

timeit("1d. DFlash-2 5L BF16 conv_proj ONLY (10 matmuls)", _df_convs_only, (x0, df_params))

# Candidate selector timing!
cands = jax.random.randint(jax.random.PRNGKey(1), (1, 15, 16), 0, 200000, dtype=jnp.int32)
unary = jax.random.normal(jax.random.PRNGKey(2), (1, 15, 16), dtype=jnp.float32)

def _cand_sel(hd, dp, ci, ul, an):
    sel_h = jnp.dot(hd.astype(jnp.bfloat16), dp.selector_hidden_proj, preferred_element_type=jnp.float32)
    sv = dp.selector_succ_codebook[ci].astype(jnp.float32)
    pi = jnp.concatenate([jnp.broadcast_to(an[:, None, None], (1, 1, 16)), ci[:, :-1, :]], axis=1)
    pv = dp.selector_pred_codebook[pi].astype(jnp.float32)
    lat = ul[:, :, None, :] + jnp.einsum("bepr,ber,becr->bepc", pv, sel_h, sv)
    return lat

timeit("1e. CandidateSelector (2x 202k gather + einsum)", _cand_sel, (h_draft, df_params, cands, unary, anc))

def _cand_sel_walk_only(hd, dp, ci, ul, an):
    # What if we ONLY gather the 15 chosen pred rows (sequential walk, 16x fewer pred gathers) instead of 16x16?
    sel_h = jnp.dot(hd.astype(jnp.bfloat16), dp.selector_hidden_proj, preferred_element_type=jnp.float32)
    sv = dp.selector_succ_codebook[ci].astype(jnp.float32)
    def _step(prev_id, xs):
        ul_e, ci_e, sh_e, sv_e = xs
        pv = dp.selector_pred_codebook[prev_id].astype(jnp.float32)  # [256]
        sc = ul_e + jnp.einsum("r,cr->c", pv * sh_e, sv_e)
        best = jnp.argmax(sc).astype(jnp.int32)
        tok = ci_e[best]
        return tok, tok
    _, toks = jax.lax.scan(_step, an[0], (ul[0], ci[0], sel_h[0], sv[0]))
    return toks

timeit("1f. CandidateSelector LINEAR-ONLY (15 pred gathers)", _cand_sel_walk_only, (h_draft, df_params, cands, unary, anc))

# -----------------------------------------------------------------
# 2. TARGET 52L: lax.scan unroll=1 vs 2 vs 4 vs 13 & PALLAS TPU W4A8!
# -----------------------------------------------------------------
print("\n=== 2. TARGET 52L SPEEDUP TESTS: unroll, direct_i4, Pallas W4A8 ===", flush=True)
def _matmuls_unroll(blocks, x_init, unroll: int, direct_i4: bool):
    def _mb(h, mb):
        for lw in (mb.swa0, mb.swa1, mb.swa2, mb.glob):
            q = w4a8_linear(h, lw.qkvg, min_m=x_init.shape[0], direct_i4=direct_i4)
            o = w4a8_linear(q[:, :4096], lw.o_proj, min_m=x_init.shape[0], direct_i4=direct_i4)
            h = h + o
            gu = w4a8_linear(h, lw.gate_up, min_m=x_init.shape[0], direct_i4=direct_i4)
            dn = w4a8_linear(gu[:, :19968], lw.down, min_m=x_init.shape[0], direct_i4=direct_i4)
            h = h + dn
        return h, None
    hf, _ = jax.lax.scan(_mb, x_init, blocks, unroll=unroll)
    return hf

x16 = jnp.ones((16, 6656), dtype=jnp.bfloat16)
for u in (1, 2, 13):
    timeit(f"52L matmuls M=16 unroll={u:2d} direct_i4=True", lambda b, x, uu=u: _matmuls_unroll(b, x, uu, True), (params.blocks, x16), iters=20)
timeit("52L matmuls M=16 unroll=1  direct_i4=False (i8cast)", lambda b, x: _matmuls_unroll(b, x, 1, False), (params.blocks, x16), iters=20)

# Test Pallas Mosaic TPU W4A8 kernel on MLP_GATE_UP (6656->39936) and MLP_DOWN (19968->6656)!
print("\n=== 3. PALLAS MOSAIC TPU CUSTOM W4A8 KERNEL BENCHMARK ===", flush=True)
w_gu = params.blocks.swa0.gate_up  # [13, 26, 256, 39936]
w_gu0 = jax.tree_util.tree_map(lambda a: a[0], w_gu)  # [26, 256, 39936]

def pallas_w4a8_matmul(x_mk, w_i4_gkn, sc_gn, off_sc_gn, bn=512):
    m, k = x_mk.shape
    g, gs, n = w_i4_gkn.shape
    xf = x_mk.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1)
    xsc = jnp.where(amax > 0.0, amax / 127.0, 1.0)
    xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)  # [M, K]
    xsum = jnp.sum(xq.reshape(m, g, gs).astype(jnp.int32), axis=-1).astype(jnp.float32)  # [M, G]
    # Reshape w_i4 to 2D [K, N] so Pallas BlockSpec is clean 2D (256, bn) aligned to (8, 128)!
    w_kn = w_i4_gkn.reshape(k, n)
    bm = m

    def _kern(x_ref, w_ref, sc_ref, acc_vmem, out_ref):
        kk = pl.program_id(1)
        @pl.when(kk == 0)
        def _z():
            acc_vmem[...] = jnp.zeros((bm, bn), dtype=jnp.float32)
        dot_i32 = jax.lax.dot_general(
            x_ref[...], w_ref[...].astype(jnp.int8),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        # sc_ref is [1, bn] -> multiply in VMEM and accumulate!
        acc_vmem[...] += dot_i32.astype(jnp.float32) * sc_ref[...].astype(jnp.float32)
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
                pl.BlockSpec((1, bn), lambda j, kk: (kk, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda j, kk: (0, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=96 * 1024 * 1024,
        ),
    )(xq, w_kn, sc_gn)
    y = (y + jnp.dot(xsum, off_sc_gn.astype(jnp.float32))) * xsc[:, None]
    return y.astype(jnp.bfloat16)

# Also test Pallas across all 52 layers? First test single giant MLP_GATE_UP (137 MB > 128 MiB VMEM -> true HBM!)
for M in (8, 16, 32, 64):
    xm = jnp.ones((M, 6656), dtype=jnp.bfloat16)
    _, y_xla = timeit(f"MLP_GATE_UP M={M:2d} XLA w4a8", lambda x, w: w4a8_linear(x, w, min_m=M), (xm, w_gu0), iters=60)
    for bn in (512, 1024, 2048):
        if 39936 % bn != 0:
            continue
        try:
            _, y_pal = timeit(
                f"MLP_GATE_UP M={M:2d} PALLAS W4A8 (bn={bn})",
                lambda x, w, s, os_, b=bn: pallas_w4a8_matmul(x, w, s, os_, bn=b),
                (xm, w_gu0.w_i4, w_gu0.sc_gn, w_gu0.off_sc_gn),
                iters=60,
            )
            diff = float(jnp.max(jnp.abs(y_xla.astype(jnp.float32) - y_pal.astype(jnp.float32))))
            if M == 16 and bn == 512:
                print(f"    Pallas vs XLA max_abs_diff = {diff:.6f}", flush=True)
        except Exception as e:
            print(f"  MLP_GATE_UP M={M:2d} PALLAS bn={bn} FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)

# -----------------------------------------------------------------
# 4. CHECK B=128 BATCHED CEILING & TOKENIZER VOCAB COVERAGE!
# -----------------------------------------------------------------
print("\n=== 4. HIGH-BATCH TARGET DECODE CEILING (B=64, 128) ===", flush=True)
for B in (64, 128):
    try:
        cb = init_muse_turbo_cache(B, swa_cap=128, glob_cap=256)
        ti = jnp.ones((B, 1), dtype=jnp.int32)
        po = jnp.full((B, 1), 16, dtype=jnp.int32)
        ms_b, _ = timeit(
            f"Target B={B:3d} T=1 decode (swa=128, glob=256)",
            lambda p, t, ps, c: muse_turbo_forward(p, t, ps, c, cfg=cfg, write_kv=True, return_all_logits=False, use_w4a8=True, min_m=B)["logits"],
            (params, ti, po, cb),
            iters=15,
        )
        print(f"    >>> B={B:3d} AGGREGATE: {B * 1000.0 / ms_b:.1f} tok/s ({1000.0/ms_b:.1f} tok/s/user)", flush=True)
    except Exception as e:
        print(f"  B={B} ERR: {e!r}", flush=True)
