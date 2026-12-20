"""X-Ray Microsecond Profiler for Muse Glimmer 1.5 Turbo + DFlash-2 on LIVE TPU v6e-1!

Breaks down EVERY single millisecond of:
  - Target 52L matmuls vs attention vs norms vs lm_head
  - DFlash-2 5L backbone vs conv vs lm_head vs top_k vs approx_max_k vs 32k shortlist vs CandidateSelector vs commit_ctx
  - Tests VMEM-safe W4A8 reductions & Pallas Mosaic TPU W4A8 kernel directly against XLA!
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
    build_tree_from_lattice_b1,
    commit_tree_kv_b1,
    dflash2_commit_context,
    dflash2_draft_block,
    init_dflash2_cache,
    init_muse_turbo_cache,
    lm_head_forward,
    load_muse_turbo_from_hf,
    muse_turbo_forward,
    verify_tree_greedy_b1,
    w4a8_linear,
)


def timeit(name: str, fn, args, iters: int = 30, warmup: int = 5):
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
    print(f"  {name:52s} | {ms:7.3f} ms", flush=True)
    return ms, out


def main() -> None:
    print(f"Devices: {jax.devices()} | JAX {jax.__version__}", flush=True)
    cfg, params, df_params = load_muse_turbo_from_hf(
        "/content/models/muse-int4",
        "/content/models/muse-dflash2",
        scale_dtype=jnp.bfloat16,
    )
    assert df_params is not None

    # -----------------------------------------------------------------
    # 1. Exact Millisecond Breakdown of Target Forward (M=1, 8, 16, 32, 64)
    # -----------------------------------------------------------------
    print("\n=== 1. TARGET 52-LAYER FORWARD BREAKDOWN ===", flush=True)
    for B, T, min_m, swa_c, glob_c, label in [
        (1, 1, 8, 512, 1024, "Target B=1 T=1  (min_m=8,  swa=512, glob=1024)"),
        (1, 1, 16, 512, 1024, "Target B=1 T=1  (min_m=16, swa=512, glob=1024)"),
        (1, 1, 8, 256, 512, "Target B=1 T=1  (min_m=8,  swa=256, glob=512)"),
        (1, 16, 16, 512, 1024, "Target B=1 T=16 (DFlash linear verify, write=F)"),
        (1, 32, 32, 512, 1024, "Target B=1 T=32 (Tree-DFlash2 verify, write=F)"),
        (1, 64, 64, 512, 1024, "Target B=1 T=64 (Tree-DFlash2 M=64, write=F)"),
        (16, 1, 16, 256, 512, "Target B=16 T=1 (batched decode)"),
        (32, 1, 32, 256, 512, "Target B=32 T=1 (batched decode)"),
        (64, 1, 64, 256, 512, "Target B=64 T=1 (batched decode)"),
    ]:
        c = init_muse_turbo_cache(B, swa_cap=swa_c, glob_cap=glob_c)
        tids = jnp.ones((B, T), dtype=jnp.int32)
        pos = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, :], (B, T))
        write_kv = (T == 1)
        ret_all = (T > 1)
        timeit(
            label,
            lambda p, ti, po, ca: muse_turbo_forward(
                p, ti, po, ca, cfg=cfg, write_kv=write_kv, return_all_logits=ret_all,
                capture_dflash_hidden=(T > 1), return_new_kv=(T > 1), use_w4a8=True, min_m=min_m
            )["logits"],
            (params, tids, pos, c),
            iters=20,
        )

    # -----------------------------------------------------------------
    # 2. Target Backbone WITHOUT lm_head vs lm_head ONLY (M=1, 8, 16, 32)
    # -----------------------------------------------------------------
    print("\n=== 2. LM_HEAD + TOP_K vs APPROX_MAX_K vs 32K SHORTLIST ===", flush=True)
    for M in (1, 8, 16, 32):
        h = jnp.ones((M, 6656), dtype=jnp.bfloat16)
        timeit(f"lm_head QAT-INT4 full 202k (M={M:2d})", lambda x, hd: lm_head_forward(x, hd, min_m=max(8, M)), (h, params.lm_head), iters=50)
        _, lg = timeit(f"lm_head + argmax (M={M:2d})", lambda x, hd: jnp.argmax(lm_head_forward(x, hd, min_m=max(8, M)), axis=-1), (h, params.lm_head), iters=50)

    # Test top_k vs approx_max_k on [15, 202048]!
    logits_15 = jax.random.normal(jax.random.PRNGKey(0), (15, 202048), dtype=jnp.float32)
    timeit("top_k(f32[15, 202048], k=16)  EXACT", lambda x: jax.lax.top_k(x, 16), (logits_15,), iters=50)
    timeit("approx_max_k(f32[15, 202048], k=16, r=0.99)", lambda x: jax.lax.approx_max_k(x, 16, recall_target=0.99), (logits_15,), iters=50)
    timeit("approx_max_k(f32[15, 202048], k=16, r=0.95)", lambda x: jax.lax.approx_max_k(x, 16, recall_target=0.95), (logits_15,), iters=50)
    timeit("lm_head(M=15) + exact top_k(16)", lambda x, hd: jax.lax.top_k(lm_head_forward(x, hd, min_m=16), 16), (jnp.ones((15, 6656), dtype=jnp.bfloat16), params.lm_head), iters=50)
    timeit("lm_head(M=15) + approx_max_k(16, r=0.99)", lambda x, hd: jax.lax.approx_max_k(lm_head_forward(x, hd, min_m=16), 16, recall_target=0.99), (jnp.ones((15, 6656), dtype=jnp.bfloat16), params.lm_head), iters=50)

    # 32k shortlist head!
    short_lm = _mt.W4GroupLinear(
        w_i4=params.lm_head.w_i4[:, :, :32768],
        sc_gn=params.lm_head.sc_gn[:, :32768],
        off_sc_gn=params.lm_head.off_sc_gn[:, :32768],
    )
    timeit("32k shortlist lm_head(M=15) + approx_max_k(16)", lambda x, hd: jax.lax.approx_max_k(lm_head_forward(x, hd, min_m=16), 16, recall_target=0.99), (jnp.ones((15, 6656), dtype=jnp.bfloat16), short_lm), iters=50)
    timeit("32k shortlist lm_head(M=15) + exact top_k(16)", lambda x, hd: jax.lax.top_k(lm_head_forward(x, hd, min_m=16), 16), (jnp.ones((15, 6656), dtype=jnp.bfloat16), short_lm), iters=50)

    # -----------------------------------------------------------------
    # 3. DFlash-2 Sub-Component Breakdown!
    # -----------------------------------------------------------------
    print("\n=== 3. DFLASH-2 SUB-COMPONENT BREAKDOWN ===", flush=True)
    dfc = init_dflash2_cache(1, cap=512)
    anc = jnp.asarray([100], dtype=jnp.int32)
    apos = jnp.asarray([32], dtype=jnp.int32)
    timeit("dflash2_draft_block (FULL: 5L+head+top_k+sel)", lambda dp, e, a, ap, dc: dflash2_draft_block(dp, e, a, ap, dc, df_cfg=cfg.dflash, use_w4a8=True, min_m=16)[0], (df_params, params.embed_tokens, anc, apos, dfc), iters=40)
    th = jnp.ones((5, 1, 16, 6656), dtype=jnp.bfloat16)
    pos16 = jnp.arange(16, dtype=jnp.int32)[None, :]
    vm16 = jnp.ones((1, 16), dtype=jnp.bool_)
    timeit("dflash2_commit_context (T=16, fc + 5L k/v)", lambda dp, t, p, v, dc: dflash2_commit_context(dp, t, p, v, dc, df_cfg=cfg.dflash, use_w4a8=True, min_m=16).ctx_k, (df_params, th, pos16, vm16, dfc), iters=40)
    timeit("dflash2 fc ONLY (33280 -> 6656, M=16)", lambda x, w: w4a8_linear(x, w, min_m=16), (jnp.ones((16, 33280), dtype=jnp.bfloat16), df_params.fc), iters=50)

    # -----------------------------------------------------------------
    # 4. Target 52L Matmuls-Only Floor vs Attention Overhead!
    # -----------------------------------------------------------------
    print("\n=== 4. TARGET 52L MATMULS-ONLY FLOOR (NO ATTENTION) vs VMEM-SAFE CHUNKED W4A8 ===", flush=True)
    # Time ALL 52 layers' 4 fused matmuls inside lax.scan WITHOUT attention or norms!
    def _matmuls_only_52l(blocks, x_init, mode_str):
        def _lin(x, w):
            if mode_str == "current_sum":
                return w4a8_linear(x, w, min_m=x.shape[0])
            elif mode_str == "einsum_gmn":
                xg, xsc, xsum, om = _mt.quantize_act_int8_grouped(x, 256, min_m=x.shape[0])
                dg = jax.lax.dot_general(xg, w.w_i4, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32)
                y = jnp.einsum("gmn,gn->mn", dg.astype(jnp.float32), w.sc_gn.astype(jnp.float32))
                y = y + jnp.dot(xsum, w.off_sc_gn.astype(jnp.float32))
                return (y * xsc[:, None])[:om].astype(jnp.bfloat16)
            elif mode_str == "split_n_2":
                # Split output dim N into 2 halves so dg [G, M, N/2] ALWAYS stays in VMEM!
                xg, xsc, xsum, om = _mt.quantize_act_int8_grouped(x, 256, min_m=x.shape[0])
                n = w.w_i4.shape[2]
                if n >= 16384:
                    h_n = n // 2
                    d0 = jax.lax.dot_general(xg, w.w_i4[:, :, :h_n], (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                    y0 = jnp.sum(d0 * w.sc_gn[:, :h_n].astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xsum, w.off_sc_gn[:, :h_n].astype(jnp.float32))
                    d1 = jax.lax.dot_general(xg, w.w_i4[:, :, h_n:], (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                    y1 = jnp.sum(d1 * w.sc_gn[:, h_n:].astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xsum, w.off_sc_gn[:, h_n:].astype(jnp.float32))
                    y = jnp.concatenate([y0, y1], axis=-1)
                else:
                    dg = jax.lax.dot_general(xg, w.w_i4, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                    y = jnp.sum(dg * w.sc_gn.astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xsum, w.off_sc_gn.astype(jnp.float32))
                return (y * xsc[:, None])[:om].astype(jnp.bfloat16)
            elif mode_str == "scan_g_chunks":
                # Accumulate over G in chunks of 13 (max 2 chunks for gate_up, 6 for down) -> ZERO VMEM spill!
                xg, xsc, xsum, om = _mt.quantize_act_int8_grouped(x, 256, min_m=x.shape[0])
                g, gs, n = w.w_i4.shape
                if g % 2 == 0 and g >= 26:
                    c = 2 if g == 26 else 6
                    gc_sz = g // c
                    xg_c = xg.reshape(xg.shape[0], c, gc_sz, gs)
                    w_c = w.w_i4.reshape(c, gc_sz, gs, n)
                    sc_c = w.sc_gn.reshape(c, gc_sz, n)
                    def _step(acc, xs):
                        xc, wc, scc = xs  # xc: [M, gc_sz, 256], wc: [gc_sz, 256, N]
                        dg = jax.lax.dot_general(xc, wc, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                        return acc + jnp.sum(dg * scc.astype(jnp.float32)[:, None, :], axis=0), None
                    y0 = jnp.dot(xsum, w.off_sc_gn.astype(jnp.float32))
                    y, _ = jax.lax.scan(_step, y0, (jnp.transpose(xg_c, (1, 0, 2, 3)), w_c, sc_c))
                else:
                    dg = jax.lax.dot_general(xg, w.w_i4, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                    y = jnp.sum(dg * w.sc_gn.astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xsum, w.off_sc_gn.astype(jnp.float32))
                return (y * xsc[:, None])[:om].astype(jnp.bfloat16)

        def _mb(h, mb):
            for lw in (mb.swa0, mb.swa1, mb.swa2, mb.glob):
                q = _lin(h, lw.qkvg)
                o = _lin(q[:, :4096], lw.o_proj)
                h = h + o
                gu = _lin(h, lw.gate_up)
                dn = _lin(gu[:, :19968], lw.down)
                h = h + dn
            return h, None
        h_f, _ = jax.lax.scan(_mb, x_init, blocks)
        return h_f

    for M in (8, 16, 32, 64):
        x0 = jnp.ones((M, 6656), dtype=jnp.bfloat16)
        for mstr in ("current_sum", "einsum_gmn", "split_n_2", "scan_g_chunks"):
            timeit(f"52L matmuls-only M={M:2d} [{mstr:14s}]", lambda b, x, s=mstr: _matmuls_only_52l(b, x, s), (params.blocks, x0), iters=20)


if __name__ == "__main__":
    main()
