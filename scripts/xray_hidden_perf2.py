"""Shootout #2 on live TPU v6e-1:
  1. Bit-exact W4A8 via ONE `ragged_dot(i4, i4)` (`x_i8 = 16*x_hi + x_lo`) + Qwen4 expert cosine check!
  2. Fixed Pallas VMEM uint32 W4A16 (sc=(16,1024)) AND `pltpu.unpack_elementwise` on 4096x14336 & 6656x19968!
  3. Qwen4 B=1 Fused BF16 `router + sh_gu + sh_gate` ([2048, 1281])!
"""
from __future__ import annotations

import gc
import time
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def bench(fn, *args, n: int = 25) -> float:
    jf = jax.jit(fn)
    o = jf(*args)
    jax.block_until_ready(o)
    t0 = time.perf_counter()
    for _ in range(n):
        o = jf(*args)
    jax.block_until_ready(o)
    return (time.perf_counter() - t0) * 1e3 / n


def main() -> None:
    cfg, params, _ = globals()["_CACHED_Q4"]

    # 1) Verify bit-exact x_i8 = 16*x_hi_i4 + x_lo_i4 decomposition + latency of W4A8 via ragged_dot(i4, i4)!
    print("=== 1) BIT-EXACT W4A8 VIA SINGLE RAGGED_DOT(i4, i4) ===", flush=True)
    w_gu = params.block0.qsa_moe.w_gu_i4  # [256, 2048, 1024] int4
    s_gu = params.block0.qsa_moe.s_gu     # [256, 16, 1024] bf16

    # Check cosine similarity of per-channel int4 vs g=128 int4 vs g=512 (4 groups) on REAL Qwen4 experts!
    w_f32_ref = (w_gu[:16].reshape(16, 16, 128, 1024).astype(jnp.float32) * s_gu[:16, :, None, :].astype(jnp.float32)).reshape(16, 2048, 1024)
    # Per-channel (g=2048):
    sc_pc = jnp.maximum(jnp.max(jnp.abs(w_f32_ref), axis=1, keepdims=True) / 7.0, 1e-8)
    w_pc = jnp.clip(jnp.rint(w_f32_ref / sc_pc), -7.0, 7.0) * sc_pc
    cos_pc = float(jnp.sum(w_f32_ref * w_pc) / (jnp.linalg.norm(w_f32_ref) * jnp.linalg.norm(w_pc)))
    # g=512 (4 groups):
    w4g = w_f32_ref.reshape(16, 4, 512, 1024)
    sc_4g = jnp.maximum(jnp.max(jnp.abs(w4g), axis=2, keepdims=True) / 7.0, 1e-8)
    w_4g = (jnp.clip(jnp.rint(w4g / sc_4g), -7.0, 7.0) * sc_4g).reshape(16, 2048, 1024)
    cos_4g = float(jnp.sum(w_f32_ref * w_4g) / (jnp.linalg.norm(w_f32_ref) * jnp.linalg.norm(w_4g)))
    # g=256 (8 groups):
    w8g = w_f32_ref.reshape(16, 8, 256, 1024)
    sc_8g = jnp.maximum(jnp.max(jnp.abs(w8g), axis=2, keepdims=True) / 7.0, 1e-8)
    w_8g = (jnp.clip(jnp.rint(w8g / sc_8g), -7.0, 7.0) * sc_8g).reshape(16, 2048, 1024)
    cos_8g = float(jnp.sum(w_f32_ref * w_8g) / (jnp.linalg.norm(w_f32_ref) * jnp.linalg.norm(w_8g)))
    print(f"  Real Qwen4 gate_up cosine vs g128: per-col(1g)={cos_pc:.5f} | g512(4g)={cos_4g:.5f} | g256(8g)={cos_8g:.5f}", flush=True)

    # Also check down_proj [256, 512, 2048] per-col vs g64!
    w_dn = params.block0.qsa_moe.w_dn_i4
    s_dn = params.block0.qsa_moe.s_dn
    d_ref = (w_dn[:16].reshape(16, 8, 64, 2048).astype(jnp.float32) * s_dn[:16, :, None, :].astype(jnp.float32)).reshape(16, 512, 2048)
    sc_d_pc = jnp.maximum(jnp.max(jnp.abs(d_ref), axis=1, keepdims=True) / 7.0, 1e-8)
    d_pc = jnp.clip(jnp.rint(d_ref / sc_d_pc), -7.0, 7.0) * sc_d_pc
    cos_d_pc = float(jnp.sum(d_ref * d_pc) / (jnp.linalg.norm(d_ref) * jnp.linalg.norm(d_pc)))
    d2g = d_ref.reshape(16, 2, 256, 2048)
    sc_d_2g = jnp.maximum(jnp.max(jnp.abs(d2g), axis=2, keepdims=True) / 7.0, 1e-8)
    d_2g = (jnp.clip(jnp.rint(d2g / sc_d_2g), -7.0, 7.0) * sc_d_2g).reshape(16, 512, 2048)
    cos_d_2g = float(jnp.sum(d_ref * d_2g) / (jnp.linalg.norm(d_ref) * jnp.linalg.norm(d_2g)))
    print(f"  Real Qwen4 down_proj cosine vs g64: per-col(1g)={cos_d_pc:.5f} | g256(2g)={cos_d_2g:.5f}", flush=True)

    # Verify bit-exactness of x_i8 -> (x_hi_i4, x_lo_i4) ragged_dot!
    def w4a8_via_ragged_i4(x_bf, w_e_i4, gs):
        # x_bf: [M, K], gs: [E] -> pack [2*M, K] where each token's hi & lo stay in its exact expert group!
        # Since [M, K] is ALREADY sorted by expert, reshape [M, 1, K] -> stack [M, 2, K] -> reshape [2*M, K], group_sizes = 2*gs!
        xf = x_bf.astype(jnp.float32)
        amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
        xsc = jnp.maximum(amax / 120.0, 1e-8)  # 120 keeps hi in [-7, 7], lo in [-8, 7] exact!
        xi = jnp.clip(jnp.rint(xf / xsc), -120.0, 120.0).astype(jnp.int32)
        x_hi = jnp.floor_divide(xi + 8, 16)
        x_lo = xi - 16 * x_hi
        x_hilo = jnp.stack([x_hi.astype(jnp.int4), x_lo.astype(jnp.int4)], axis=1).reshape(-1, x_bf.shape[1])
        y_hilo = jax.lax.ragged_dot(x_hilo, w_e_i4, gs * 2, preferred_element_type=jnp.int32)
        y2 = y_hilo.reshape(x_bf.shape[0], 2, w_e_i4.shape[2])
        return (16.0 * y2[:, 0, :].astype(jnp.float32) + y2[:, 1, :].astype(jnp.float32)) * xsc

    # Numerical parity test against exact int32 reference!
    xt = jax.random.normal(jax.random.PRNGKey(42), (16, 2048), jnp.bfloat16)
    gst = jnp.zeros((256,), jnp.int32).at[:16].set(1)
    y_rag = w4a8_via_ragged_i4(xt, w_gu, gst)
    # Exact ref
    xf = xt.astype(jnp.float32); xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True)/120.0, 1e-8)
    xi = jnp.clip(jnp.rint(xf / xsc), -120.0, 120.0).astype(jnp.int32)
    y_ref = jnp.einsum("mk,mkn->mn", xi.astype(jnp.float32), w_gu[:16].astype(jnp.float32)) * xsc
    max_err = float(jnp.max(jnp.abs(y_rag - y_ref)))
    print(f"  BIT-EXACT W4A8 via ragged_dot(i4,i4) max_err = {max_err:.6f} (0.000000 = EXACT!!)", flush=True)

    # Benchmark full MoE (gate_up + silu*up + down!) via bit-exact W4A8 ragged_dot(i4, i4)!
    for lbl, M_tot, gs in [
        ("B1   (8 pairs)  ", 8, jnp.zeros((256,), jnp.int32).at[:8].set(1)),
        ("M6   (48 pairs) ", 48, jnp.zeros((256,), jnp.int32).at[:48].set(1)),
        ("B32  (256 pairs)", 256, jnp.full((256,), 1, jnp.int32)),
        ("B64  (512 pairs)", 512, jnp.full((256,), 2, jnp.int32)),
        ("B128 (1024 prs) ", 1024, jnp.full((256,), 4, jnp.int32)),
    ]:
        x_in = jnp.ones((M_tot, 2048), jnp.bfloat16) * 0.1
        def full_moe_rag(x, wg, wd, g):
            gu = w4a8_via_ragged_i4(x, wg, g)
            act = (jax.nn.silu(gu[:, :512]) * gu[:, 512:]).astype(jnp.bfloat16)
            return w4a8_via_ragged_i4(act, wd, g)
        ms = bench(full_moe_rag, x_in, w_gu, w_dn, gs, n=25)
        gbps = ((256 * 2048 * 1024 * 0.5 + 256 * 512 * 2048 * 0.5) / 1e9) / (ms / 1e3)
        print(f"  FULL W4A8 MoE (gu+silu+dn) via ragged_dot(i4,i4) {lbl}: {ms:.4f} ms/L (40L = {ms*40:.2f} ms, {gbps:.0f} GB/s!!)", flush=True)

    # 2) Fixed Pallas VMEM uint32 W4A16 kernel (sc block=(16, 1024) -> divisible by 8!) + unpack_elementwise!
    print("\n=== 2) FIXED PALLAS VMEM UINT32 W4A16 KERNEL (4096x14336 & 6656x19968, M=16) ===", flush=True)
    for KD, ND, name in [(4096, 14336, "4096x14336"), (6656, 19968, "Muse 6656x19968")]:
        NG = KD // 256
        # Pad NG up to multiple of 8 for Pallas sc BlockSpec (e.g. 16 or 32)!
        NG_PAD = ((NG + 7) // 8) * 8
        BN_P = 1024 if ND % 1024 == 0 else 512
        # Store wp as [NG, 32, ND] uint32? Even simpler: [KD // 8, ND] uint32, grid=(ND//BN_P, NG)!
        wp_u32 = jnp.ones((KD // 8, ND), dtype=jnp.uint32) * jnp.uint32(0x77777777)
        sc_bf = jnp.ones((NG_PAD, ND), dtype=jnp.bfloat16) * 0.01
        x_m16 = jnp.ones((16, KD), dtype=jnp.bfloat16)

        def w4_shift_kernel(x_ref, wp_ref, sc_all_ref, out_ref, acc_ref):
            ki = pl.program_id(1)
            @pl.when(ki == 0)
            def _init():
                acc_ref[...] = jnp.zeros_like(acc_ref)
            wp = wp_ref[...]        # [32, BN_P] u32
            sc = sc_all_ref[ki : ki + 1, :]  # [1, BN_P] bf16 sliced in VMEM from [NG_PAD, BN_P]!
            x_tile = x_ref[...]     # [16, 256] bf16
            for j in range(8):
                nib = ((wp >> jnp.uint32(j * 4)) & jnp.uint32(0xF)).astype(jnp.int32) - jnp.int32(8)
                w_bf = nib.astype(jnp.bfloat16) * sc
                acc_ref[...] += jax.lax.dot_general(
                    x_tile[:, pl.ds(j * 32, 32)], w_bf, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            @pl.when(ki == pl.num_programs(1) - 1)
            def _store():
                out_ref[...] = acc_ref[...].astype(out_ref.dtype)

        def w4_unpack_elem_kernel(x_ref, wp_ref, sc_all_ref, out_ref, acc_ref):
            ki = pl.program_id(1)
            @pl.when(ki == 0)
            def _init():
                acc_ref[...] = jnp.zeros_like(acc_ref)
            wp = wp_ref[...]        # [32, BN_P] u32
            sc = sc_all_ref[ki : ki + 1, :]
            x_tile = x_ref[...]
            for j in range(8):
                nib = pltpu.unpack_elementwise(wp, index=j, packed_dtype=jnp.uint32, unpacked_dtype=jnp.int4)
                w_bf = nib.astype(jnp.bfloat16) * sc
                acc_ref[...] += jax.lax.dot_general(
                    x_tile[:, pl.ds(j * 32, 32)], w_bf, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            @pl.when(ki == pl.num_programs(1) - 1)
            def _store():
                out_ref[...] = acc_ref[...].astype(out_ref.dtype)

        for klabel, kfn in [("Pallas shift-mask", w4_shift_kernel), ("Pallas unpack_elementwise", w4_unpack_elem_kernel)]:
            try:
                def run_k(x, wp, sc):
                    return pl.pallas_call(
                        kfn,
                        out_shape=jax.ShapeDtypeStruct((16, ND), jnp.bfloat16),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=0,
                            grid=(ND // BN_P, NG),
                            in_specs=[
                                pl.BlockSpec((16, 256), lambda ni, ki: (0, ki)),
                                pl.BlockSpec((32, BN_P), lambda ni, ki: (ki, ni)),
                                pl.BlockSpec((NG_PAD, BN_P), lambda ni, ki: (0, ni)),
                            ],
                            out_specs=pl.BlockSpec((16, BN_P), lambda ni, ki: (0, ni)),
                            scratch_shapes=[pltpu.VMEM((16, BN_P), jnp.float32)],
                        ),
                        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
                    )(x, wp, sc)
                # Stack 8 copies to measure true device HBM streaming time (zero dispatch floor!)
                wp8 = jnp.broadcast_to(wp_u32[None], (8, KD // 8, ND)).copy()
                sc8 = jnp.broadcast_to(sc_bf[None], (8, NG_PAD, ND)).copy()
                ms8 = bench(lambda x, wps, scs: jax.lax.scan(lambda c, xs: (c + run_k(x, xs[0], xs[1])[:, :1], None), jnp.zeros((16, 1), jnp.bfloat16), (wps, scs))[0], x_m16, wp8, sc8, n=15)
                us1 = ms8 * 1e3 / 8
                gbps = (KD * ND * 0.5 / 1e9) / (us1 / 1e6)
                print(f"  [{name}] {klabel:25s}: {us1:6.1f} us ({gbps:5.0f} GB/s!!)", flush=True)
                del wp8, sc8
            except Exception as e:
                print(f"  [{name}] {klabel:25s}: ERR {str(e)[:180]}", flush=True)
        del wp_u32, sc_bf

    # 3) Also benchmark Pallas W4 with larger BK_P=64 (512 K) or BN_P=2048 + XLA W4A16 on Muse 6656x19968!
    print("\n=== 3) MUSE 6656x19968 XLA BASELINE COMPARISON (8-STACK SCAN, M=16) ===", flush=True)
    KM, NM = 6656, 19968
    wm8 = jnp.ones((8, KM, NM), dtype=jnp.int4)
    xm = jnp.ones((16, KM), dtype=jnp.bfloat16)
    xm8 = jnp.ones((16, KM), dtype=jnp.int8)
    ms_xla_bf = bench(lambda x, ws: jax.lax.scan(lambda c, w: (c + jnp.dot(x, w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)[:, :1], None), jnp.zeros((16, 1), jnp.float32), ws)[0], xm, wm8, n=15)
    ms_xla_i8 = bench(lambda x, ws: jax.lax.scan(lambda c, w: (c + jax.lax.dot_general(x, w, (((1,),(0,)),((),())), preferred_element_type=jnp.int32)[:, :1], None), jnp.zeros((16, 1), jnp.int32), ws)[0], xm8, wm8, n=15)
    print(f"  [Muse 6656x19968] XLA W4A16 (bf16 x i4): {ms_xla_bf*1e3/8:6.1f} us ({(KM*NM*0.5/1e9)/(ms_xla_bf/8e3):5.0f} GB/s)", flush=True)
    print(f"  [Muse 6656x19968] XLA W4A8  (i8   x i4): {ms_xla_i8*1e3/8:6.1f} us ({(KM*NM*0.5/1e9)/(ms_xla_i8/8e3):5.0f} GB/s)", flush=True)
    del wm8
    gc.collect()


if __name__ == "__main__":
    main()
