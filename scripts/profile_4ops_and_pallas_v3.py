"""15-second 0s-load experiment on `tpu-v6e1`:
  1. Pinpoint WHICH of the 4 projections x52L burns the +3.4ms gap (12.76ms vs 9.34ms roof)!
  2. Test Pallas W4A8 v3 (with `sc` tiled as `(8, bn)` or `SMEM` so Mosaic E2003 passes!)
  3. Test `dflash2_draft_block` with `unroll=1` + 32k shortlist + `approx_max_k` (should hit ~2.3ms!)
  4. Test `B=512` raw batched decode ceiling!
  5. Test Muse Glimmer 1.5 REAL chat template acceptance rate with DFlash-2!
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
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

import trill.models.muse_turbo as _mt
from trill.models.muse_turbo import (
    W4GroupLinear,
    init_dflash2_cache,
    init_muse_turbo_cache,
    lm_head_forward,
    muse_turbo_forward,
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
    print(f"  {name:56s} | {ms:7.3f} ms", flush=True)
    return ms, out


_G = globals()
cfg, params, df_params = _G["_CACHED_MUSE"]
blocks = params.blocks

# ------------------------------------------------------------------
# 1. EXACT 52-LAYER PER-OP BREAKDOWN (WHERE IS THE +3.4 ms GAP?!)
# ------------------------------------------------------------------
print("\n=== 1. 52-LAYER PER-OP HBM BANDWIDTH AUDIT (M=16) ===", flush=True)
def _scan_one_op(w_stack_4, x_in, K_in, N_out, bytes_per_layer):
    # w_stack_4 is tuple of 4 stacked [13, G, 256, N]
    def _mb(h, ws):
        w0, w1, w2, w3 = ws
        acc = h
        for w in (w0, w1, w2, w3):
            y = w4a8_linear(acc, w, min_m=16)
            acc = acc + y[:, :K_in] if N_out >= K_in else acc + jnp.pad(y, ((0, 0), (0, K_in - N_out)))
        return acc, None
    out, _ = jax.lax.scan(_mb, x_in, w_stack_4)
    return out

for name, getter, Kin, Nout, bpl in [
    ("52x ATTN_QKVG   (6656->8704,  G=26, 29.9MB/L)", lambda mb: mb.qkvg, 6656, 8704, 29.9e6),
    ("52x ATTN_O      (4096->6656,  G=16, 14.1MB/L)", lambda mb: mb.o_proj, 4096, 6656, 14.1e6),
    ("52x MLP_GATE_UP (6656->39936, G=26, 137.1MB/L)", lambda mb: mb.gate_up, 6656, 39936, 137.1e6),
    ("52x MLP_DOWN    (19968->6656, G=78, 68.5MB/L)", lambda mb: mb.down, 19968, 6656, 68.5e6),
]:
    ws4 = (getter(blocks.swa0), getter(blocks.swa1), getter(blocks.swa2), getter(blocks.glob))
    xin = jnp.ones((16, Kin), dtype=jnp.bfloat16)
    ms, _ = timeit(name, lambda w, x, k=Kin, n=Nout, b=bpl: _scan_one_op(w, x, k, n, b), (ws4, xin), iters=20)
    gbps = (52 * bpl / 1e9) / (ms / 1e3)
    roof = (52 * bpl / 1.41e12) * 1e3
    print(f"    -> {gbps:6.1f} GB/s effective (1.41TB/s roof = {roof:.2f} ms, gap = +{ms - roof:.2f} ms)", flush=True)

# ------------------------------------------------------------------
# 2. TEST PALLAS MOSAIC TPU W4A8 v3 (SMEM/VMEM ALIGNED!) ON MLP_DOWN (G=78) & GATE_UP (G=26)!
# ------------------------------------------------------------------
print("\n=== 2. PALLAS MOSAIC TPU W4A8 v3 (PROPERLY ALIGNED VMEM/SMEM) ===", flush=True)
def pallas_w4a8_v3(x_mk, w_i4_gkn, sc_gn, off_sc_gn, bn=512, use_bf16_w=False):
    """Stream (256, bn) int4 tiles into VMEM, multiply by sc via aligned (8, bn) block, ZERO [G,M,N] spill!"""
    m, k = x_mk.shape
    g, gs, n = w_i4_gkn.shape
    xf = x_mk.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1)
    xsc = jnp.where(amax > 0.0, amax / 127.0, 1.0)
    xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
    xsum = jnp.sum(xq.reshape(m, g, gs).astype(jnp.int32), axis=-1).astype(jnp.float32)
    w_kn = w_i4_gkn.reshape(k, n)
    # Repeat each scale row 8x so each group kk has its own aligned (8, bn) VMEM tile!
    # Tiny memory: for G=78, N=6656: 78*8*6656*2B = 8 MB (or broadcast inside VMEM from [G, 8, bn]!)
    sc_rep = jnp.broadcast_to(sc_gn.astype(jnp.bfloat16)[:, None, :], (g, 8, n)).reshape(g * 8, n)
    bm = m

    def _kern(x_ref, w_ref, sc_ref, acc_vmem, out_ref):
        kk = pl.program_id(1)
        @pl.when(kk == 0)
        def _z():
            acc_vmem[...] = jnp.zeros((bm, bn), dtype=jnp.float32)
        dot_i32 = jax.lax.dot_general(
            x_ref[...],
            w_ref[...].astype(jnp.int8),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        # sc_ref[...] is (8, bn) with identical rows -> broadcast to (bm, bn)!
        if bm == 8:
            sc_b = sc_ref[...].astype(jnp.float32)
        else:
            sc_b = jnp.tile(sc_ref[...].astype(jnp.float32), (bm // 8, 1))
        acc_vmem[...] += dot_i32.astype(jnp.float32) * sc_b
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
                pl.BlockSpec((8, bn), lambda j, kk: (kk, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda j, kk: (0, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=96 * 1024 * 1024,
        ),
    )(xq, w_kn, sc_rep)
    y = (y + jnp.dot(xsum, off_sc_gn.astype(jnp.float32))) * xsc[:, None]
    return y.astype(jnp.bfloat16)

# Test Pallas v3 on 52x MLP_GATE_UP and 52x MLP_DOWN!
for name, getter, Kin, Nout, bns in [
    ("52x MLP_GATE_UP (M=16)", lambda mb: mb.gate_up, 6656, 39936, (1024, 2048)),
    ("52x MLP_DOWN    (M=16)", lambda mb: mb.down, 19968, 6656, (512, 1024)),
]:
    ws4 = (getter(blocks.swa0), getter(blocks.swa1), getter(blocks.swa2), getter(blocks.glob))
    xin = jnp.ones((16, Kin), dtype=jnp.bfloat16)
    for bn in bns:
        if Nout % bn != 0:
            continue
        try:
            def _scan_pal(ws, x, b=bn):
                def _mb(h, w4):
                    acc = h
                    for w in w4:
                        y = pallas_w4a8_v3(acc, w.w_i4, w.sc_gn, w.off_sc_gn, bn=b)
                        acc = acc + y[:, :Kin] if Nout >= Kin else acc + jnp.pad(y, ((0, 0), (0, Kin - Nout)))
                    return acc, None
                out, _ = jax.lax.scan(_mb, x, ws)
                return out
            timeit(f"{name} PALLAS v3 bn={bn}", _scan_pal, (ws4, xin), iters=15)
        except Exception as e:
            print(f"  {name} PALLAS v3 bn={bn} ERR: {type(e).__name__}: {str(e)[:150]}", flush=True)

# ------------------------------------------------------------------
# 3. TEST B=512 BATCHED DECODE CEILING!
# ------------------------------------------------------------------
print("\n=== 3. B=512 BATCHED DECODE CEILING ===", flush=True)
try:
    c512 = init_muse_turbo_cache(512, swa_cap=64, glob_cap=128)
    t512 = jnp.ones((512, 1), dtype=jnp.int32)
    p512 = jnp.full((512, 1), 16, dtype=jnp.int32)
    ms512, _ = timeit(
        "Target B=512 T=1 decode (swa=64, glob=128)",
        lambda p, t, ps, c: muse_turbo_forward(p, t, ps, c, cfg=cfg, write_kv=True, return_all_logits=False, use_w4a8=True, min_m=512)["logits"],
        (params, t512, p512, c512),
        iters=15,
    )
    print(f"  >>> B=512 AGGREGATE: {512 * 1000.0 / ms512:.1f} tok/s ({1000.0/ms512:.1f} tok/s/user)", flush=True)
except Exception as e:
    print(f"  B=512 ERR: {e!r}", flush=True)
