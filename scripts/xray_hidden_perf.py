"""TPU v6e-1 Cracked-Engineer Hidden Performance X-Ray!

Measures:
  1. ACTUAL HBM bytes_in_use for jnp.int4 vs uint32-packed weights (is XLA int4 secretly 1 B/elem?!)
  2. ragged_dot (i4 x i4 -> i32) at B1, M6, B32, B64, B128
  3. Parallel 8-expert batched dot vs serial lax.scan on Qwen4 B=1 MoE
  4. Pallas VMEM uint32-packed W4A16 kernel (chasing 1,200+ GB/s vs XLA s4's 664 GB/s!)
  5. Hidden libtpu 0.0.50 XLA TPU flags!
"""
from __future__ import annotations

import inspect
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def main() -> None:
    dev = jax.devices()[0]

    def mem_mb() -> float:
        return dev.memory_stats()["bytes_in_use"] / 1e6

    # Clean stray IPython globals from prior diagnostic cells (keep _CACHED_Q4 warm!)
    import gc
    _g = globals()
    for _k in list(_g.keys()):
        if _k.startswith(("a_", "w_", "x_", "cb", "ob", "pr", "eng", "c", "h_", "k", "m", "sc", "wd", "xd")) and _k != "_CACHED_Q4":
            del _g[_k]
    jax.clear_caches()
    gc.collect()
    lim_gb = dev.memory_stats()["bytes_limit"] / (1024 ** 3)
    print(f"After GC: _CACHED_Q4 HBM bytes_in_use = {mem_mb()/1024:.2f} GiB / {lim_gb:.2f} GiB", flush=True)

    # 1) ACTUAL HBM footprint of jnp.int4 vs uint32 packed on TPU v6e-1!!
    m0 = mem_mb()
    a_i4 = jnp.zeros((256, 2048, 1024), dtype=jnp.int4)
    jax.block_until_ready(a_i4)
    m1 = mem_mb()
    del a_i4

    a_i4_4d = jnp.zeros((256, 16, 128, 1024), dtype=jnp.int4)
    jax.block_until_ready(a_i4_4d)
    m2 = mem_mb()
    del a_i4_4d

    a_u32 = jnp.zeros((256, 256, 1024), dtype=jnp.uint32)
    jax.block_until_ready(a_u32)
    m3 = mem_mb()
    del a_u32

    a_i8 = jnp.zeros((256, 2048, 1024), dtype=jnp.int8)
    jax.block_until_ready(a_i8)
    m4 = mem_mb()
    del a_i8

    print("\n=== 1) ACTUAL TPU HBM BYTES FOR 256x2048x1024 (theory 4-bit = 268.4 MB) ===", flush=True)
    print(f"  [256, 2048, 1024] jnp.int4:     {m1 - m0:6.1f} MB (actual B/elem = {(m1-m0)*1e6/(256*2048*1024):.3f})", flush=True)
    print(f"  [256, 16, 128, 1024] jnp.int4:  {m2 - m0:6.1f} MB (actual B/elem = {(m2-m0)*1e6/(256*2048*1024):.3f})", flush=True)
    print(f"  [256, 256, 1024] uint32 packed: {m3 - m0:6.1f} MB (actual B/elem = {(m3-m0)*1e6/(256*2048*1024):.3f})", flush=True)
    print(f"  [256, 2048, 1024] jnp.int8:     {m4 - m0:6.1f} MB (actual B/elem = {(m4-m0)*1e6/(256*2048*1024):.3f})", flush=True)

    def bench(fn, *args, n: int = 25) -> float:
        jf = jax.jit(fn)
        o = jf(*args)
        jax.block_until_ready(o)
        t0 = time.perf_counter()
        for _ in range(n):
            o = jf(*args)
        jax.block_until_ready(o)
        return (time.perf_counter() - t0) * 1e3 / n

    # 2) ragged_dot (i4 x i4 -> i32) at B1, M6, B32, B64, B128 (reuse block0 w_gu_i4 -> 0 extra HBM!)
    print("\n=== 2) RAGGED_DOT (i4 x i4 -> i32) AT B1, M6, B32, B64, B128 ===", flush=True)
    E, K, N = 256, 2048, 1024
    w_i4 = globals()["_CACHED_Q4"][1].block0.qsa_moe.w_gu_i4
    for lbl, M_tot, gs in [
        ("B1   (8 pairs)  ", 8, jnp.zeros((E,), jnp.int32).at[:8].set(1)),
        ("M6   (48 pairs) ", 48, jnp.zeros((E,), jnp.int32).at[:48].set(1)),
        ("B32  (256 pairs)", 256, jnp.full((E,), 1, jnp.int32)),
        ("B64  (512 pairs)", 512, jnp.full((E,), 2, jnp.int32)),
        ("B128 (1024 prs) ", 1024, jnp.full((E,), 4, jnp.int32)),
    ]:
        xi4 = jnp.ones((M_tot, K), dtype=jnp.int4)
        ms = bench(lambda x, w, g: jax.lax.ragged_dot(x, w, g, preferred_element_type=jnp.int32), xi4, w_i4, gs)
        print(f"  ragged_dot i4xi4 {lbl}: {ms:.4f} ms/L (40L = {ms*40:.2f} ms)", flush=True)

    # 3) Parallel 8-expert batched dot on Qwen4 B=1 (27L inside scan -> 40L equiv)!
    print("\n=== 3) QWEN4 B=1 MoE: PARALLEL 8-EXPERT BATCHED DOT VS SERIAL SCAN ===", flush=True)
    if "_CACHED_Q4" in globals():
        _, params, _ = globals()["_CACHED_Q4"]
        br = params.blocks_rest
        x_bf = jnp.ones((1, 2048), jnp.bfloat16) * 0.1
        eids8 = jnp.array([3, 17, 42, 88, 120, 155, 201, 240], dtype=jnp.int32)

        def scan27_par_moe_w4a16(x, br_moe, eids):
            def _s(acc, bi):
                for j in range(3):
                    wg = jax.vmap(lambda e: jax.lax.dynamic_slice(br_moe.w_gu_i4, (bi, j, e, 0, 0), (1, 1, 1, 2048, 1024))[0, 0, 0])(eids)
                    sg = jax.vmap(lambda e: jax.lax.dynamic_slice(br_moe.s_gu, (bi, j, e, 0, 0), (1, 1, 1, 16, 1024))[0, 0, 0])(eids)
                    wd = jax.vmap(lambda e: jax.lax.dynamic_slice(br_moe.w_dn_i4, (bi, j, e, 0, 0), (1, 1, 1, 512, 2048))[0, 0, 0])(eids)
                    sd = jax.vmap(lambda e: jax.lax.dynamic_slice(br_moe.s_dn, (bi, j, e, 0, 0), (1, 1, 1, 8, 2048))[0, 0, 0])(eids)
                    wg_bf = (wg.reshape(8, 16, 128, 1024).astype(jnp.bfloat16) * sg[:, :, None, :]).reshape(8, 2048, 1024)
                    gu = jax.lax.dot_general(
                        jnp.broadcast_to(acc, (8, 8, 2048)), wg_bf, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
                    )[:, 0, :]
                    act = (jax.nn.silu(gu[:, :512]) * gu[:, 512:]).astype(jnp.bfloat16)
                    wd_bf = (wd.reshape(8, 8, 64, 2048).astype(jnp.bfloat16) * sd[:, :, None, :]).reshape(8, 512, 2048)
                    dn = jax.lax.dot_general(
                        jnp.broadcast_to(act[:, None, :], (8, 8, 512)), wd_bf, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
                    )[:, 0, :]
                    acc = (acc + jnp.sum(dn, axis=0, keepdims=True) * 1e-4).astype(jnp.bfloat16)
                return acc, None
            return jax.lax.scan(_s, x, jnp.arange(9, dtype=jnp.int32))[0]

        ms27 = bench(scan27_par_moe_w4a16, x_bf, br.gdn_moe, eids8, n=20)
        print(f"  27L Parallel-8 W4A16 MoE: {ms27:.3f} ms (40L equiv = {ms27*40/27:.3f} ms vs 3.64 ms serial scan!)", flush=True)

        # Also test Parallel-8 WITHOUT broadcast_to(8, 8, ...) -> direct [8, 1, 2048] vs [1, 8, 2048]
        def scan27_par_moe_direct(x, br_moe, eids):
            def _s(acc, bi):
                for j in range(3):
                    wg = jax.vmap(lambda e: jax.lax.dynamic_slice(br_moe.w_gu_i4, (bi, j, e, 0, 0), (1, 1, 1, 2048, 1024))[0, 0, 0])(eids)
                    sg = jax.vmap(lambda e: jax.lax.dynamic_slice(br_moe.s_gu, (bi, j, e, 0, 0), (1, 1, 1, 16, 1024))[0, 0, 0])(eids)
                    wd = jax.vmap(lambda e: jax.lax.dynamic_slice(br_moe.w_dn_i4, (bi, j, e, 0, 0), (1, 1, 1, 512, 2048))[0, 0, 0])(eids)
                    sd = jax.vmap(lambda e: jax.lax.dynamic_slice(br_moe.s_dn, (bi, j, e, 0, 0), (1, 1, 1, 8, 2048))[0, 0, 0])(eids)
                    # Fuse all 8 experts into ONE big [2048, 8192] matmul! ZERO batched dim overhead!
                    wg_big = jnp.swapaxes((wg.reshape(8, 16, 128, 1024).astype(jnp.bfloat16) * sg[:, :, None, :]).reshape(8, 2048, 1024), 0, 1).reshape(2048, 8192)
                    gu = jnp.dot(jnp.broadcast_to(acc, (8, 2048)), wg_big, preferred_element_type=jnp.float32)[0].reshape(8, 1024)
                    act = (jax.nn.silu(gu[:, :512]) * gu[:, 512:]).astype(jnp.bfloat16)  # [8, 512]
                    # Fuse all 8 down projections into ONE [4096, 2048] matmul!
                    wd_big = (wd.reshape(8, 8, 64, 2048).astype(jnp.bfloat16) * sd[:, :, None, :]).reshape(4096, 2048)
                    dn = jnp.dot(jnp.broadcast_to(act.reshape(1, 4096), (8, 4096)), wd_big, preferred_element_type=jnp.float32)[0]
                    acc = (acc + dn[None, :] * 1e-4).astype(jnp.bfloat16)
                return acc, None
            return jax.lax.scan(_s, x, jnp.arange(9, dtype=jnp.int32))[0]

        ms27_fused = bench(scan27_par_moe_direct, x_bf, br.gdn_moe, eids8, n=20)
        print(f"  27L SUPER-FUSED [2048,8192]+[4096,2048] MoE: {ms27_fused:.3f} ms (40L equiv = {ms27_fused*40/27:.3f} ms!!)", flush=True)

    # 4) Pallas VMEM uint32-packed W4A16 kernel (4096x14336, M=16)!
    print("\n=== 4) PALLAS VMEM UINT32-PACKED W4 KERNEL (4096x14336, M=16) ===", flush=True)
    print("  unpack_elementwise sig:", inspect.signature(pltpu.unpack_elementwise), flush=True)
    KD, ND = 4096, 14336
    wp_u32 = jnp.ones((KD // 8, ND), dtype=jnp.uint32) * jnp.uint32(0x77777777)
    sc_bf = jnp.ones((KD // 256, ND), dtype=jnp.bfloat16) * 0.01
    x_m16 = jnp.ones((16, KD), dtype=jnp.bfloat16)

    BK_P = 32   # 32 uint32 = 256 unpacked K elems (1 group of 256!)
    BN_P = 1024

    def w4_pallas_kernel(x_ref, wp_ref, sc_ref, out_ref, acc_ref):
        ki = pl.program_id(1)

        @pl.when(ki == 0)
        def _init():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        wp = wp_ref[...]    # [32, 1024] u32
        sc = sc_ref[...]    # [1, 1024] bf16
        x_tile = x_ref[...] # [16, 256] bf16
        for j in range(8):
            nib = ((wp >> jnp.uint32(j * 4)) & jnp.uint32(0xF)).astype(jnp.int32) - jnp.int32(8)
            w_bf = nib.astype(jnp.bfloat16) * sc
            acc_ref[...] += jax.lax.dot_general(
                x_tile[:, pl.ds(j * 32, 32)], w_bf, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

        @pl.when(ki == pl.num_programs(1) - 1)
        def _store():
            out_ref[...] = acc_ref[...].astype(out_ref.dtype)

    try:
        def run_pallas_w4(x, wp, sc):
            return pl.pallas_call(
                w4_pallas_kernel,
                out_shape=jax.ShapeDtypeStruct((16, ND), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(ND // BN_P, KD // 256),
                    in_specs=[
                        pl.BlockSpec((16, 256), lambda ni, ki: (0, ki)),
                        pl.BlockSpec((BK_P, BN_P), lambda ni, ki: (ki, ni)),
                        pl.BlockSpec((1, BN_P), lambda ni, ki: (ki, ni)),
                    ],
                    out_specs=pl.BlockSpec((16, BN_P), lambda ni, ki: (0, ni)),
                    scratch_shapes=[pltpu.VMEM((16, BN_P), jnp.float32)],
                ),
                compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
            )(x, wp, sc)

        wp16 = jnp.broadcast_to(wp_u32[None], (16, KD // 8, ND)).copy()
        sc16 = jnp.broadcast_to(sc_bf[None], (16, KD // 256, ND)).copy()
        ms16 = bench(
            lambda x, wps, scs: jax.lax.scan(
                lambda c, xs: (c + run_pallas_w4(x, xs[0], xs[1])[:, :1], None),
                jnp.zeros((16, 1), jnp.bfloat16),
                (wps, scs),
            )[0],
            x_m16, wp16, sc16, n=15,
        )
        us1 = ms16 * 1e3 / 16
        gbps = (KD * ND * 0.5 / 1e9) / (us1 / 1e6)
        print(f"  PALLAS VMEM uint32 W4A16 (4096x14336, M=16): {us1:.1f} us ({gbps:.0f} GB/s!!) vs XLA s4 44.2 us (664 GB/s)!", flush=True)
        del wp16, sc16
    except Exception as e:
        print(f"  PALLAS W4 ERR: {e}", flush=True)

    # 5) Inspect hidden libtpu flags!
    import libtpu
    tp_path = libtpu.get_library_path()
    cmd = f'strings "{tp_path}" | grep -E "^xla_tpu_(scoped_vmem|enable_subbyte|enable_int4|ragged|mosaic|dma|async|bf16|mxu|dot|quant|int4|s4)" | sort -u | head -60'
    out = subprocess.check_output(["bash", "-c", cmd]).decode()
    print("\n=== 5) HIDDEN LIBTPU FLAGS ===", flush=True)
    print(out, flush=True)


if __name__ == "__main__":
    main()
