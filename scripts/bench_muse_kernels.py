"""Parallel Muse Glimmer 1.5 download + TPU v6e-1 INT4 matmul & attention roofline microbench.

Runs on Colab `tpu-v6e1`:
  1. Background thread downloads `meta-models/Muse-Glimmer-1.5-30B-INT4` (14.95 GiB)
     and `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (~1.6 GiB) to `/content/models/`.
  2. Foreground thread benchmarks EVERY native INT4 matmul formulation, fused vs unfused
     projections, lm_head BF16 vs INT8 vs INT4, and grouped GQA attention on exact
     Muse Glimmer 1.5 shapes `(D=6656, F=19968, Hq=32, Hkv=2, Hd=128, V=202048)`.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")

import jax
import jax.numpy as jnp

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    HAS_PALLAS = True
except Exception:
    HAS_PALLAS = False


def download_models(done_evt: threading.Event, result: dict) -> None:
    from huggingface_hub import snapshot_download
    t0 = time.perf_counter()
    try:
        os.makedirs("/content/models", exist_ok=True)
        for repo, sub in [
            ("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", "muse-dflash2"),
            ("meta-models/Muse-Glimmer-1.5-30B-INT4", "muse-int4"),
        ]:
            t_s = time.perf_counter()
            dst = f"/content/models/{sub}"
            snapshot_download(
                repo_id=repo,
                local_dir=dst,
                max_workers=16,
                ignore_patterns=["*.md", ".gitattributes"],
            )
            dt = time.perf_counter() - t_s
            total_b = sum(p.stat().st_size for p in Path(dst).rglob("*") if p.is_file())
            print(f"[DL] {repo} -> {dst}: {total_b / (1024**3):.2f} GiB in {dt:.1f}s ({total_b / dt / 1e6:.0f} MB/s)", flush=True)
            result[sub] = (dst, total_b, dt)
    except Exception as e:
        result["error"] = repr(e)
        print(f"[DL ERROR] {e!r}", flush=True)
    finally:
        result["total_s"] = time.perf_counter() - t0
        done_evt.set()


def bench_fn(name: str, fn, args, bytes_moved: float, iters: int = 80, warmup: int = 5):
    jfn = jax.jit(fn)
    t_c0 = time.perf_counter()
    y = jfn(*args)
    jax.block_until_ready(y)
    compile_ms = (time.perf_counter() - t_c0) * 1e3
    for _ in range(warmup):
        y = jfn(*args)
    jax.block_until_ready(y)
    t0 = time.perf_counter()
    for _ in range(iters):
        y = jfn(*args)
    jax.block_until_ready(y)
    us = (time.perf_counter() - t0) * 1e6 / iters
    gbps = (bytes_moved / 1e9) / (us * 1e-6)
    print(f"  {name:44s} | {us:7.1f} us | {gbps:6.1f} GB/s | compile={compile_ms:6.0f}ms", flush=True)
    return us, gbps, y


def main() -> None:
    print(f"Devices: {jax.devices()} | JAX {jax.__version__}", flush=True)
    done_evt = threading.Event()
    dl_res: dict = {}
    t_dl = threading.Thread(target=download_models, args=(done_evt, dl_res), daemon=True)
    t_dl.start()

    # Exact Muse Glimmer 1.5 fused MLP shape: K=6656, N=39936 (gate+up fused), G=26 (g=256)
    # Also test K=19968, N=6656 (down_proj), G=78 and K=6656, N=8704 (qkvg fused), G=26
    key = jax.random.PRNGKey(0)

    for label, K, N, G_size in [
        ("MLP_GATE_UP (6656->39936)", 6656, 39936, 256),
        ("MLP_DOWN    (19968->6656)", 19968, 6656, 256),
        ("ATTN_QKVG   (6656->8704) ", 6656, 8704, 256),
        ("ATTN_O      (4096->6656) ", 4096, 6656, 256),
    ]:
        G = K // G_size
        w_i4 = jax.random.randint(key, (K, N), -8, 8, dtype=jnp.int8).astype(jnp.int4)
        w_i4_gn = w_i4.reshape(G, G_size, N)
        sc_bf16 = (jax.random.uniform(key, (G, N), dtype=jnp.float32) * 0.05).astype(jnp.bfloat16)
        sc_f32 = sc_bf16.astype(jnp.float32)
        off_bf16 = (jax.random.normal(key, (G, N), dtype=jnp.float32) * 0.2).astype(jnp.bfloat16)
        off_sc_bf16 = (off_bf16.astype(jnp.float32) * sc_f32).astype(jnp.bfloat16)
        off_sc_f32 = off_bf16.astype(jnp.float32) * sc_f32
        w_bytes = K * N * 0.5 + G * N * 4  # i4 + sc(2B) + off(2B)

        for M in (1, 16, 32):
            print(f"\n=== {label} | M={M} | W={w_bytes/1e6:.1f} MB ===", flush=True)
            x = jax.random.normal(key, (M, K), dtype=jnp.bfloat16)

            # M1: Current grouped dot_general (writes [G, M, N] intermediate)
            def m1_grouped_dg(x, w, sc, off):
                xg = x.reshape(M, G, G_size)
                qg = w.reshape(G, G_size, N).astype(jnp.bfloat16)
                dg = jax.lax.dot_general(xg, qg, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.float32)
                xs = jnp.sum(xg.astype(jnp.float32), axis=-1)
                dg = dg + jnp.transpose(xs, (1, 0))[:, :, None] * off.astype(jnp.float32)[:, None, :]
                return jnp.sum(dg * sc.astype(jnp.float32)[:, None, :], axis=0).astype(jnp.bfloat16)

            # M2: Single fused BF16 dot with inline (w_i4.bf16 * sc) + tiny rank-G offset dot!
            def m2_fused_dot_split_off(x, w, sc, off_sc):
                w_deq = (w.reshape(G, G_size, N).astype(jnp.bfloat16) * sc[:, None, :]).reshape(K, N)
                y = jnp.dot(x, w_deq, preferred_element_type=jnp.float32)
                xs = jnp.sum(x.reshape(M, G, G_size).astype(jnp.float32), axis=-1)
                y = y + jnp.dot(xs, off_sc.astype(jnp.float32))
                return y.astype(jnp.bfloat16)

            # M3: Single fused BF16 dot with inline ((w_i4.bf16 + off) * sc)
            def m3_fused_dot_inline_off(x, w, sc, off):
                w_deq = ((w.reshape(G, G_size, N).astype(jnp.bfloat16) + off[:, None, :]) * sc[:, None, :]).reshape(K, N)
                return jnp.dot(x, w_deq, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

            # M4: Single fused BF16 dot with w_i4 * sc + off_sc (1 FMA per weight, NO x_sum)
            def m4_fused_dot_fma(x, w, sc, off_sc):
                w_deq = (w.reshape(G, G_size, N).astype(jnp.bfloat16) * sc[:, None, :] + off_sc[:, None, :]).reshape(K, N)
                return jnp.dot(x, w_deq, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

            # M5: Direct jnp.dot(x_bf16, w_i4) WITHOUT sc (pure raw i4 HBM floor!)
            def m5_raw_i4_floor(x, w):
                return jnp.dot(x, w.astype(jnp.bfloat16), preferred_element_type=jnp.float32).astype(jnp.bfloat16)

            # M6: Direct jnp.dot(x_bf16, w_i4) passing int4 directly into dot_general (no astype!)
            def m6_direct_i4_dot(x, w):
                return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16)

            # M7: W4A8 INT8 MXU (per-group dot_general with int8 x int4->int8 -> int32)
            def m7_w4a8_grouped(x, w, sc, off):
                xf = x.astype(jnp.float32)
                amax = jnp.max(jnp.abs(xf), axis=-1)
                xsc = jnp.where(amax > 0, amax / 127.0, 1.0)
                xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
                xg = xq.reshape(M, G, G_size)
                qg = w.reshape(G, G_size, N).astype(jnp.int8)
                dg = jax.lax.dot_general(xg, qg, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                xs = jnp.sum(xg.astype(jnp.int32), axis=-1).astype(jnp.float32)
                dg = dg + jnp.transpose(xs, (1, 0))[:, :, None] * off.astype(jnp.float32)[:, None, :]
                return (jnp.sum(dg * sc.astype(jnp.float32)[:, None, :], axis=0) * xsc[:, None]).astype(jnp.bfloat16)

            # M8: Pure grouped dot_general passing int4 directly without .astype(bf16)
            def m8_grouped_direct_i4(x, w_gn, sc, off_sc):
                xg = x.reshape(M, G, G_size)
                dg = jax.lax.dot_general(xg, w_gn, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.float32)
                xs = jnp.sum(xg.astype(jnp.float32), axis=-1)
                y = jnp.sum(dg * sc.astype(jnp.float32)[:, None, :], axis=0) + jnp.dot(xs, off_sc.astype(jnp.float32))
                return y.astype(jnp.bfloat16)

            _, _, y1 = bench_fn("M1_grouped_dot_general", m1_grouped_dg, (x, w_i4, sc_bf16, off_bf16), w_bytes)
            _, _, y2 = bench_fn("M2_fused_dot_split_off", m2_fused_dot_split_off, (x, w_i4, sc_bf16, off_sc_bf16), w_bytes)
            _, _, y3 = bench_fn("M3_fused_dot_inline_off", m3_fused_dot_inline_off, (x, w_i4, sc_bf16, off_bf16), w_bytes)
            _, _, y4 = bench_fn("M4_fused_dot_fma", m4_fused_dot_fma, (x, w_i4, sc_bf16, off_sc_bf16), w_bytes)
            bench_fn("M5_raw_i4_astype_bf16_floor", m5_raw_i4_floor, (x, w_i4), K * N * 0.5)
            try:
                bench_fn("M6_direct_i4_dot_no_astype", m6_direct_i4_dot, (x, w_i4), K * N * 0.5)
            except Exception as e:
                print(f"  M6_direct_i4_dot_no_astype FAILED: {e!r}", flush=True)
            bench_fn("M7_w4a8_grouped_int8_mxu", m7_w4a8_grouped, (x, w_i4, sc_bf16, off_bf16), w_bytes)
            try:
                bench_fn("M8_grouped_direct_i4", m8_grouped_direct_i4, (x, w_i4_gn, sc_bf16, off_sc_bf16), w_bytes)
            except Exception as e:
                print(f"  M8_grouped_direct_i4 FAILED: {e!r}", flush=True)

            # Check numerical parity M2 vs M1
            err2 = float(jnp.max(jnp.abs(y1.astype(jnp.float32) - y2.astype(jnp.float32))))
            err3 = float(jnp.max(jnp.abs(y1.astype(jnp.float32) - y3.astype(jnp.float32))))
            err4 = float(jnp.max(jnp.abs(y1.astype(jnp.float32) - y4.astype(jnp.float32))))
            print(f"  parity max_abs_diff vs M1: M2={err2:.4f} M3={err3:.4f} M4={err4:.4f}", flush=True)

    # Also benchmark lm_head (6656 -> 202048): BF16 vs INT8 vs INT4 vs 32k shortlist!
    print("\n=== LM_HEAD (6656 -> 202048) ===", flush=True)
    V, D = 202048, 6656
    w_bf16 = jax.random.normal(key, (D, V), dtype=jnp.bfloat16)
    w_i8 = jax.random.randint(key, (D, V), -127, 128, dtype=jnp.int8)
    sc_v = jax.random.uniform(key, (V,), dtype=jnp.float32)
    w_i4_v = jax.random.randint(key, (D, V), -8, 8, dtype=jnp.int8).astype(jnp.int4)
    sc_gv = jax.random.uniform(key, (D // 256, V), dtype=jnp.bfloat16)
    w_bf16_32k = jax.random.normal(key, (D, 32768), dtype=jnp.bfloat16)
    for M in (1, 16):
        x = jax.random.normal(key, (M, D), dtype=jnp.bfloat16)
        bench_fn(f"lm_head_BF16_M{M}", lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32), (x, w_bf16), D * V * 2)
        bench_fn(f"lm_head_INT8_row_M{M}", lambda a, b, s: jnp.dot(a, b.astype(jnp.bfloat16), preferred_element_type=jnp.float32) * s[None, :], (x, w_i8, sc_v), D * V * 1)
        bench_fn(f"lm_head_INT4_g256_M{M}", lambda a, b, s: jnp.dot(a, (b.reshape(D // 256, 256, V).astype(jnp.bfloat16) * s[:, None, :]).reshape(D, V), preferred_element_type=jnp.float32), (x, w_i4_v, sc_gv), D * V * 0.5)
        bench_fn(f"lm_head_BF16_32k_shortlist_M{M}", lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32), (x, w_bf16_32k), D * 32768 * 2)

    print("\nWaiting for background HF downloads to finish...", flush=True)
    done_evt.wait()
    print(f"Download summary: {dl_res}", flush=True)


if __name__ == "__main__":
    main()
