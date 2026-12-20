"""Fast TPU v6e-1 microbenchmark of W4A8 INT8 MXU (M7) + layout + M-padding + lm_head."""
from __future__ import annotations

import os
import time

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")

import jax
import jax.numpy as jnp


def bench(name: str, fn, args, bytes_moved: float, iters: int = 120, warmup: int = 8):
    jfn = jax.jit(fn)
    y = jfn(*args)
    jax.block_until_ready(y)
    for _ in range(warmup):
        y = jfn(*args)
    jax.block_until_ready(y)
    t0 = time.perf_counter()
    for _ in range(iters):
        y = jfn(*args)
    jax.block_until_ready(y)
    us = (time.perf_counter() - t0) * 1e6 / iters
    gbps = (bytes_moved / 1e9) / (us * 1e-6)
    print(f"  {name:46s} | {us:7.1f} us | {gbps:6.1f} GB/s", flush=True)
    return us, gbps, y


def main() -> None:
    print(f"Devices: {jax.devices()} | JAX {jax.__version__}", flush=True)
    key = jax.random.PRNGKey(0)

    # First check downloaded muse-dflash2 tensor shapes & dtypes
    from safetensors import safe_open
    import glob
    df_files = sorted(glob.glob("/content/models/muse-dflash2/*.safetensors"))
    print(f"\n[muse-dflash2] {len(df_files)} safetensors files:", flush=True)
    shown = 0
    for f in df_files:
        with safe_open(f, framework="numpy") as sf:
            for k in sorted(sf.keys()):
                if shown < 25 or "candidate_selector" in k or "conv" in k or k.startswith("fc") or k.startswith("norm") or k.startswith("hidden_norm"):
                    sl = sf.get_slice(k)
                    if "layers.1." not in k and "layers.2." not in k and "layers.3." not in k and "layers.4." not in k:
                        print(f"  {k:55s} shape={sl.get_shape()} dtype={sl.get_dtype()}", flush=True)
                        shown += 1

    # Benchmark W4A8 INT8 MXU variants across all 4 Muse shapes & M in (8, 16, 32, 64)
    total_layer_us = {8: 0.0, 16: 0.0, 32: 0.0, 64: 0.0}
    for label, K, N, G_size in [
        ("ATTN_QKVG   (6656->8704) ", 6656, 8704, 256),
        ("ATTN_O      (4096->6656) ", 4096, 6656, 256),
        ("MLP_GATE_UP (6656->39936)", 6656, 39936, 256),
        ("MLP_DOWN    (19968->6656)", 19968, 6656, 256),
    ]:
        G = K // G_size
        w_gkn = jax.random.randint(key, (G, G_size, N), -8, 8, dtype=jnp.int8).astype(jnp.int4)
        w_gnk = jnp.transpose(w_gkn, (0, 2, 1))
        sc_gn = (jax.random.uniform(key, (G, N), dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
        off_gn = (jax.random.normal(key, (G, N), dtype=jnp.float32) * 0.2).astype(jnp.bfloat16)
        off_sc_gn = (off_gn.astype(jnp.float32) * sc_gn.astype(jnp.float32)).astype(jnp.bfloat16)
        w_bytes = K * N * 0.5 + G * N * 4

        print(f"\n=== {label} | G={G} | W={w_bytes/1e6:.1f} MB ===", flush=True)
        for M in (8, 16, 32, 64):
            x = jax.random.normal(key, (M, K), dtype=jnp.bfloat16)

            def w4a8_gkn_i8cast(x, w, sc, off_sc):
                xf = x.astype(jnp.float32)
                amax = jnp.max(jnp.abs(xf), axis=-1)
                xsc = jnp.where(amax > 0, amax / 127.0, 1.0)
                xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
                xg = xq.reshape(M, G, G_size)
                dg = jax.lax.dot_general(xg, w.astype(jnp.int8), (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                xs = jnp.sum(xg.astype(jnp.int32), axis=-1).astype(jnp.float32)
                y = jnp.sum(dg * sc.astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xs, off_sc.astype(jnp.float32))
                return (y * xsc[:, None]).astype(jnp.bfloat16)

            def w4a8_gkn_direct_i4(x, w, sc, off_sc):
                xf = x.astype(jnp.float32)
                amax = jnp.max(jnp.abs(xf), axis=-1)
                xsc = jnp.where(amax > 0, amax / 127.0, 1.0)
                xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
                xg = xq.reshape(M, G, G_size)
                dg = jax.lax.dot_general(xg, w, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                xs = jnp.sum(xg.astype(jnp.int32), axis=-1).astype(jnp.float32)
                y = jnp.sum(dg * sc.astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xs, off_sc.astype(jnp.float32))
                return (y * xsc[:, None]).astype(jnp.bfloat16)

            def w4a8_gnk_i8cast(x, w, sc, off_sc):
                xf = x.astype(jnp.float32)
                amax = jnp.max(jnp.abs(xf), axis=-1)
                xsc = jnp.where(amax > 0, amax / 127.0, 1.0)
                xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
                xg = xq.reshape(M, G, G_size)
                dg = jax.lax.dot_general(xg, w.astype(jnp.int8), (((2,), (2,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                xs = jnp.sum(xg.astype(jnp.int32), axis=-1).astype(jnp.float32)
                y = jnp.sum(dg * sc.astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xs, off_sc.astype(jnp.float32))
                return (y * xsc[:, None]).astype(jnp.bfloat16)

            def w4a16_bf16_gkn(x, w, sc, off_sc):
                xg = x.reshape(M, G, G_size)
                dg = jax.lax.dot_general(xg, w.astype(jnp.bfloat16), (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.float32)
                xs = jnp.sum(xg.astype(jnp.float32), axis=-1)
                y = jnp.sum(dg * sc.astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xs, off_sc.astype(jnp.float32))
                return y.astype(jnp.bfloat16)

            u1, _, _ = bench(f"M={M:2d} w4a8_gkn_i8cast", w4a8_gkn_i8cast, (x, w_gkn, sc_gn, off_sc_gn), w_bytes)
            u2 = 1e9
            try:
                u2, _, _ = bench(f"M={M:2d} w4a8_gkn_direct_i4", w4a8_gkn_direct_i4, (x, w_gkn, sc_gn, off_sc_gn), w_bytes)
            except Exception as e:
                print(f"  M={M:2d} w4a8_gkn_direct_i4 ERR: {type(e).__name__}: {str(e)[:80]}", flush=True)
            u3, _, _ = bench(f"M={M:2d} w4a8_gnk_i8cast", w4a8_gnk_i8cast, (x, w_gnk, sc_gn, off_sc_gn), w_bytes)
            u4, _, _ = bench(f"M={M:2d} w4a16_bf16_gkn", w4a16_bf16_gkn, (x, w_gkn, sc_gn, off_sc_gn), w_bytes)
            total_layer_us[M] += min(u1, u2, u3, u4)

    print("\n=== PROJECTED 52-LAYER MATMUL TIME (best kernel per op) ===", flush=True)
    for M, lus in total_layer_us.items():
        ms52 = lus * 52 / 1e3
        print(f"  M={M:2d}: 1 layer = {lus:6.1f} us | 52 layers = {ms52:5.2f} ms -> {1000.0/ms52:6.1f} steps/s", flush=True)

    # Now benchmark lm_head (6656 -> 202048): BF16, W8A8 INT8, W4A8 INT4, and 32k shortlist
    print("\n=== LM_HEAD (6656 -> 202048) ===", flush=True)
    D, V = 6656, 202048
    w_bf16 = jax.random.normal(key, (D, V), dtype=jnp.bfloat16)
    w_i8 = jax.random.randint(key, (D, V), -127, 128, dtype=jnp.int8)
    sc_v = jax.random.uniform(key, (V,), dtype=jnp.float32)
    w_i4_g = jax.random.randint(key, (D // 256, 256, V), -8, 8, dtype=jnp.int8).astype(jnp.int4)
    sc_gv = jax.random.uniform(key, (D // 256, V), dtype=jnp.bfloat16)
    w_i8_32k = jax.random.randint(key, (D, 32768), -127, 128, dtype=jnp.int8)
    sc_32k = jax.random.uniform(key, (32768,), dtype=jnp.float32)

    for M in (1, 8, 16):
        x = jax.random.normal(key, (M, D), dtype=jnp.bfloat16)
        bench(f"lm_head_BF16_M{M}", lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32), (x, w_bf16), D * V * 2)

        def lm_w8a8(a, b, s):
            af = a.astype(jnp.float32)
            am = jnp.max(jnp.abs(af), axis=-1)
            xs = jnp.where(am > 0, am / 127.0, 1.0)
            aq = jnp.clip(jnp.round(af / xs[:, None]), -127.0, 127.0).astype(jnp.int8)
            return jnp.dot(aq, b, preferred_element_type=jnp.int32).astype(jnp.float32) * (xs[:, None] * s[None, :])

        bench(f"lm_head_W8A8_INT8_M{M}", lm_w8a8, (x, w_i8, sc_v), D * V * 1)

        def lm_w4a8(a, b, s):
            af = a.astype(jnp.float32)
            am = jnp.max(jnp.abs(af), axis=-1)
            xs = jnp.where(am > 0, am / 127.0, 1.0)
            aq = jnp.clip(jnp.round(af / xs[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(M, D // 256, 256)
            dg = jax.lax.dot_general(aq, b.astype(jnp.int8), (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
            return jnp.sum(dg * s.astype(jnp.float32)[:, None, :], axis=0) * xs[:, None]

        bench(f"lm_head_W4A8_INT4_M{M}", lm_w4a8, (x, w_i4_g, sc_gv), D * V * 0.5)
        bench(f"lm_head_W8A8_32k_shortlist_M{M}", lm_w8a8, (x, w_i8_32k, sc_32k), D * 32768 * 1)


if __name__ == "__main__":
    main()
