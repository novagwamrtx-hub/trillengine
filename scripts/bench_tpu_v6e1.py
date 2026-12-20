"""Turnkey Live TPU v6e-1 (Trillium) Verification & Benchmark Harness for TrillEngine.

Usage on Colab TPU v6e-1 (`colab exec -s tpu-v6e1 -f ...` or direct CLI):
    python scripts/bench_tpu_v6e1.py --suite kernels
    python scripts/bench_tpu_v6e1.py --suite synthetic-scale
    python scripts/bench_tpu_v6e1.py --suite real-model --model meta-models/Muse-Glimmer-1.5-30B-INT4
    python scripts/bench_tpu_v6e1.py --suite real-model --model Qwen/Qwen4-35B-A3B-FP8
    python scripts/bench_tpu_v6e1.py --suite real-model --model mistralai/NemoChonk-Nano-95B-A7B-Preview
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Ensure TPU v6e-1 flags are configured BEFORE importing jax!
os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(8 * 1024**3))
os.environ.setdefault("LIBTPU_INIT_ARGS", "--xla_tpu_scoped_vmem_limit_kib=65536")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/content/xla_cache")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.5")

import jax
import jax.numpy as jnp
import numpy as np

# TPU v6e-1 (Trillium) theoretical peaks
V6E_HBM_BW_GBPS = 1638.0
V6E_BF16_TFLOPS = 918.0
V6E_INT8_TOPS = 1836.0
V6E_USABLE_HBM_GIB = 31.25


def _mem_stats_gib() -> Dict[str, float]:
    try:
        st = jax.devices()[0].memory_stats() or {}
        return {
            "in_use_gib": round(st.get("bytes_in_use", 0) / (1024**3), 3),
            "peak_gib": round(st.get("peak_bytes_in_use", 0) / (1024**3), 3),
            "limit_gib": round(st.get("bytes_limit", 0) / (1024**3), 3),
        }
    except Exception:
        return {"in_use_gib": 0.0, "peak_gib": 0.0, "limit_gib": 0.0}


def _time_fn(fn: Callable[[], Any], *, warmup: int = 2, iters: int = 10) -> Tuple[float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        jax.block_until_ready(out)
    elapsed_ms = ((time.perf_counter() - t0) / max(1, iters)) * 1000.0
    return elapsed_ms, out


def _max_abs_diff(a: Any, b: Any) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


# ---------------------------------------------------------------------------
# Suite 1: All 5 Pallas TPU Kernels vs Pure-JAX Parity & Roofline Benchmarks
# ---------------------------------------------------------------------------

def run_suite_kernels() -> Dict[str, Any]:
    from trill.kernels import (
        allocate_kv_cache,
        from_fp8_b128,
        from_muse_int4,
        from_mxfp4,
        from_nvfp4,
        fused_moe_resident,
        gdn_chunkwise_prefill,
        gdn_decode_mtp_verify,
        gdp_decode_mtp_verify,
        gdp_prefill,
        mistral5_dsa_indexer,
        pack_w4_uint32,
        quant_matmul,
        qwen4_qsa_indexer,
        ragged_paged_attention,
        tiered_moe_indirect,
        topk_softmax_router,
    )

    backend = jax.default_backend()
    print(f"[kernels] backend={backend}, device={jax.devices()[0]}", flush=True)
    results: List[Dict[str, Any]] = []

    def _record(name: str, ms_jax: float, ms_pallas: float, max_diff: float, flops: float, bytes_rw: float, peak_tflops: float = V6E_BF16_TFLOPS):
        ach_tflops = (flops / (ms_pallas / 1000.0)) / 1e12 if ms_pallas > 0 else 0.0
        ach_gbps = (bytes_rw / (ms_pallas / 1000.0)) / 1e9 if ms_pallas > 0 else 0.0
        mbu_pct = (ach_gbps / V6E_HBM_BW_GBPS) * 100.0
        mfu_pct = (ach_tflops / peak_tflops) * 100.0
        row = {
            "kernel": name,
            "jax_ms": round(ms_jax, 4),
            "pallas_ms": round(ms_pallas, 4),
            "speedup": round(ms_jax / max(1e-9, ms_pallas), 2),
            "tflops_or_tops": round(ach_tflops, 2),
            "gb_per_s": round(ach_gbps, 1),
            "mbu_pct": round(mbu_pct, 1),
            "mfu_pct": round(mfu_pct, 1),
            "max_abs_diff": round(max_diff, 6),
        }
        results.append(row)
        print(
            f"  {name:<34} jax={ms_jax:7.3f}ms  pallas={ms_pallas:7.3f}ms  "
            f"x{row['speedup']:4.2f}  {ach_tflops:6.1f}TF  {ach_gbps:6.1f}GB/s ({mbu_pct:4.1f}% MBU)  diff={max_diff:.2e}",
            flush=True,
        )

    def _safe_bench(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            print(f"  [ERROR] {name}: {exc}", flush=True)
            results.append({"kernel": name, "error": str(exc), "trace": traceback.format_exc()[-400:]})

    key = jax.random.PRNGKey(0)

    # 1. Quantized MatMul (decode M=16 W4A16 & prefill M=512 W4A8-INT8, Muse INT4, NVFP4, MXFP4, FP8)
    for label, m, k, n, scheme, prefer_i8 in [
        ("qmm_w4_g128_decode_M16", 16, 4096, 4096, "w4_g128", False),
        ("qmm_w4_g128_prefill_M512_i8", 512, 4096, 4096, "w4_g128", True),
        ("qmm_muse_int4_g256_M16", 16, 6656 if False else 4096, 4096, "muse_int4_g256", False),
        ("qmm_mxfp4_g32_M16", 16, 4096, 4096, "mxfp4_g32", False),
        ("qmm_nvfp4_g16_M16", 16, 4096, 4096, "nvfp4_g16", False),
        ("qmm_fp8_b128_M256", 256, 4096, 4096, "fp8_b128", True),
    ]:
        def _run(m=m, k=k, n=n, scheme=scheme, prefer_i8=prefer_i8, label=label):
            sk1, sk2 = jax.random.split(key)
            x = jax.random.normal(sk1, (m, k), dtype=jnp.bfloat16) * 0.2
            w_f = jax.random.normal(sk2, (n, k), dtype=jnp.float32) * 0.05
            if scheme == "w4_g128":
                ql = pack_w4_uint32(w_f, group_size=128)
            elif scheme == "muse_int4_g256":
                wp = jax.random.randint(sk2, (n, k // 2), 0, 256, dtype=jnp.uint8)
                sc = jnp.full((n, k // 256), 0.02, dtype=jnp.float16)
                off = jnp.full((n, k // 256), -8.0, dtype=jnp.float16)
                ql = from_muse_int4(wp, sc, off, repack_to_w4=False)
            elif scheme == "mxfp4_g32":
                wp = jax.random.randint(sk2, (n, k // 2), 0, 256, dtype=jnp.uint8)
                sc = jnp.full((n, k // 32), 122, dtype=jnp.uint8)
                ql = from_mxfp4(wp, sc)
            elif scheme == "nvfp4_g16":
                wp = jax.random.randint(sk2, (n, k // 2), 0, 256, dtype=jnp.uint8)
                sc = jnp.full((n, k // 16), 0.125, dtype=jnp.float8_e4m3fn)
                ql = from_nvfp4(wp, sc, jnp.float32(1.0))
            else:
                wp = jnp.clip(w_f, -400.0, 400.0).astype(jnp.float8_e4m3fn)
                sc = jnp.full((n // 128, k // 128), 0.25, dtype=jnp.float32)
                ql = from_fp8_b128(wp, sc)

            fn_jax = jax.jit(lambda a: quant_matmul(a, ql, mode="jax", prefer_int8_mxu=prefer_i8))
            fn_pal = jax.jit(lambda a: quant_matmul(a, ql, mode="pallas" if backend == "tpu" else "jax", prefer_int8_mxu=prefer_i8))
            ms_j, out_j = _time_fn(lambda: fn_jax(x))
            ms_p, out_p = _time_fn(lambda: fn_pal(x))
            b_per_w = 1.0 if scheme == "fp8_b128" else 0.5
            bytes_rw = (m * k * 2) + (n * k * b_per_w) + (m * n * 2)
            flops = 2.0 * m * k * n
            peak = V6E_INT8_TOPS if prefer_i8 else V6E_BF16_TFLOPS
            _record(label, ms_j, ms_p, _max_abs_diff(out_j, out_p), flops, bytes_rw, peak_tflops=peak)

        _safe_bench(label, _run)

    # 2. Ragged Paged Attention v3 (BF16 + INT8 seq_on_lane)
    for dt_name, kv_dt in [("bf16", jnp.bfloat16), ("int8", jnp.int8)]:
        def _run_rpa(dt_name=dt_name, kv_dt=kv_dt):
            num_pages, page_size, h_q, h_kv, hd = 64, 32, 16, 2, 128
            kv_cache, kv_scales = allocate_kv_cache(num_pages, page_size, h_kv, hd, dtype=kv_dt)
            b_sz, q_len, past = 4, 1, 512
            q = jax.random.normal(key, (b_sz * q_len, h_q, hd), dtype=jnp.bfloat16)
            k = jax.random.normal(jax.random.PRNGKey(1), (b_sz * q_len, h_kv, hd), dtype=jnp.bfloat16)
            v = jax.random.normal(jax.random.PRNGKey(2), (b_sz * q_len, h_kv, hd), dtype=jnp.bfloat16)
            kv_lens = jnp.full((b_sz,), past + q_len, dtype=jnp.int32)
            cu_q = jnp.arange(b_sz + 1, dtype=jnp.int32) * q_len
            bt = jnp.arange(b_sz * 16, dtype=jnp.int32).reshape(b_sz, 16) % num_pages
            dist = jnp.array([b_sz, b_sz, b_sz], dtype=jnp.int32)

            fn_j = jax.jit(
                lambda: ragged_paged_attention(
                    q, kv_cache, kv_lens, bt, cu_q, dist, k=k, v=v, kv_scales=kv_scales, mode="jax"
                )[0]
            )
            fn_p = jax.jit(
                lambda: ragged_paged_attention(
                    q, kv_cache, kv_lens, bt, cu_q, dist, k=k, v=v, kv_scales=kv_scales,
                    mode="pallas" if backend == "tpu" else "jax",
                )[0]
            )
            ms_j, out_j = _time_fn(fn_j)
            ms_p, out_p = _time_fn(fn_p)
            elem_b = 2 if dt_name == "bf16" else 1
            bytes_rw = b_sz * past * 2 * h_kv * hd * elem_b
            flops = 4.0 * b_sz * q_len * past * h_q * hd
            _record(f"rpa_v3_decode_{dt_name}", ms_j, ms_p, _max_abs_diff(out_j, out_p), flops, bytes_rw)

        _safe_bench(f"rpa_v3_decode_{dt_name}", _run_rpa)

    # 3. Gated DeltaNet (chunkwise WY prefill + decode) & GDP H=3
    def _run_gdn():
        b, t, hk, hv, dk, dv = 1, 256, 16, 32, 128, 128
        q = jax.random.normal(key, (b, t, hk, dk), dtype=jnp.bfloat16) * 0.1
        k = jax.random.normal(jax.random.PRNGKey(3), (b, t, hk, dk), dtype=jnp.bfloat16) * 0.1
        v = jax.random.normal(jax.random.PRNGKey(4), (b, t, hv, dv), dtype=jnp.bfloat16) * 0.1
        g = -jnp.abs(jax.random.normal(jax.random.PRNGKey(5), (b, t, hv), dtype=jnp.float32)) * 0.1
        beta = jax.nn.sigmoid(jax.random.normal(jax.random.PRNGKey(6), (b, t, hv), dtype=jnp.float32))
        s0 = jnp.zeros((b, hv, dk, dv), dtype=jnp.float32)

        fn_j = jax.jit(lambda: gdn_chunkwise_prefill(q, k, v, g, beta, s0, mode="jax")[0])
        fn_p = jax.jit(lambda: gdn_chunkwise_prefill(q, k, v, g, beta, s0, mode="pallas" if backend == "tpu" else "jax")[0])
        ms_j, oj = _time_fn(fn_j)
        ms_p, op = _time_fn(fn_p)
        _record("gdn_chunkwise_prefill_T256", ms_j, ms_p, _max_abs_diff(oj, op), 4.0 * b * t * hv * dk * dv, b * hv * dk * dv * 4)

        qd, kd, vd, gd, bd = q[:, :4], k[:, :4], v[:, :4], g[:, :4], beta[:, :4]
        dj = jax.jit(lambda: gdn_decode_mtp_verify(qd, kd, vd, gd, bd, s0, mode="jax")[0])
        dp = jax.jit(lambda: gdn_decode_mtp_verify(qd, kd, vd, gd, bd, s0, mode="pallas" if backend == "tpu" else "jax")[0])
        ms_j2, oj2 = _time_fn(dj)
        ms_p2, op2 = _time_fn(dp)
        _record("gdn_decode_mtp_K4", ms_j2, ms_p2, _max_abs_diff(oj2, op2), 4.0 * b * 4 * hv * dk * dv, b * hv * dk * dv * 8)

    def _run_gdp():
        b, t, h, dk, dv, hh = 1, 128, 24, 128, 64, 3
        q = jax.random.normal(key, (b, t, h, dk), dtype=jnp.bfloat16) * 0.1
        k = jax.random.normal(jax.random.PRNGKey(7), (b, t, h, hh, dk), dtype=jnp.bfloat16) * 0.1
        v = jax.random.normal(jax.random.PRNGKey(8), (b, t, h, hh, dv), dtype=jnp.bfloat16) * 0.1
        g = -jnp.abs(jax.random.normal(jax.random.PRNGKey(9), (b, t, h), dtype=jnp.float32)) * 0.1
        beta = jax.nn.sigmoid(jax.random.normal(jax.random.PRNGKey(10), (b, t, h, hh), dtype=jnp.float32))
        s0 = jnp.zeros((b, h, dk, dv), dtype=jnp.float32)

        fn_j = jax.jit(lambda: gdp_prefill(q, k, v, g, beta, s0, mode="jax")[0])
        fn_p = jax.jit(lambda: gdp_prefill(q, k, v, g, beta, s0, mode="pallas" if backend == "tpu" else "jax")[0])
        ms_j, oj = _time_fn(fn_j)
        ms_p, op = _time_fn(fn_p)
        _record("gdp_h3_prefill_T128", ms_j, ms_p, _max_abs_diff(oj, op), 4.0 * b * t * hh * h * dk * dv, b * h * dk * dv * 4)

        qd, kd, vd, gd, bd = q[:, :3], k[:, :3], v[:, :3], g[:, :3], beta[:, :3]
        dj = jax.jit(lambda: gdp_decode_mtp_verify(qd, kd, vd, gd, bd, s0, mode="jax")[0])
        dp = jax.jit(lambda: gdp_decode_mtp_verify(qd, kd, vd, gd, bd, s0, mode="pallas" if backend == "tpu" else "jax")[0])
        ms_j2, oj2 = _time_fn(dj)
        ms_p2, op2 = _time_fn(dp)
        _record("gdp_h3_decode_mtp_K3", ms_j2, ms_p2, _max_abs_diff(oj2, op2), 4.0 * b * 3 * hh * h * dk * dv, b * h * dk * dv * 8)

    _safe_bench("gdn_suite", _run_gdn)
    _safe_bench("gdp_suite", _run_gdp)

    # 4. MoE (resident Megablox + indirect tiered SMEM slot_map)
    def _run_moe():
        t, k, inter, e, top_k = 32, 1024, 512, 32, 4
        x = jax.random.normal(key, (t, k), dtype=jnp.bfloat16) * 0.1
        w1 = jax.random.normal(jax.random.PRNGKey(11), (e, k, 2 * inter), dtype=jnp.bfloat16) * 0.05
        w2 = jax.random.normal(jax.random.PRNGKey(12), (e, inter, k), dtype=jnp.bfloat16) * 0.05
        logits = jax.random.normal(jax.random.PRNGKey(13), (t, e), dtype=jnp.float32)
        tw, tids = topk_softmax_router(logits, top_k)
        fn_j = jax.jit(lambda: fused_moe_resident(x, tids, tw, w1, w2, activation="swiglu", mode="jax"))
        fn_p = jax.jit(lambda: fused_moe_resident(x, tids, tw, w1, w2, activation="swiglu", mode="pallas" if backend == "tpu" else "jax"))
        ms_j, oj = _time_fn(fn_j)
        ms_p, op = _time_fn(fn_p)
        bytes_rw = e * (k * 2 * inter + inter * k) * 2
        flops = 2.0 * t * top_k * (k * 2 * inter + inter * k)
        _record("moe_resident_swiglu_E32", ms_j, ms_p, _max_abs_diff(oj, op), flops, bytes_rw)

        s_hot = 16
        slot_w1 = w1[:s_hot]
        slot_w2 = w2[:s_hot]
        slot_map = jnp.arange(e, dtype=jnp.int32)
        slot_map = jnp.where(slot_map < s_hot, slot_map, -1)
        tj = jax.jit(lambda: tiered_moe_indirect(x, tids, tw, slot_w1, slot_w2, slot_map, activation="swiglu", mode="jax").output)
        tp = jax.jit(lambda: tiered_moe_indirect(x, tids, tw, slot_w1, slot_w2, slot_map, activation="swiglu", mode="pallas" if backend == "tpu" else "jax").output)
        ms_j2, oj2 = _time_fn(tj)
        ms_p2, op2 = _time_fn(tp)
        _record("moe_tiered_indirect_S16", ms_j2, ms_p2, _max_abs_diff(oj2, op2), flops * 0.5, bytes_rw * 0.5)

    _safe_bench("moe_suite", _run_moe)

    # 5. Sparse Indexers (Qwen4 QSA compress-4 + Mistral 5 DSA token-level)
    def _run_indexers():
        b, sq, sk, h, d_idx = 1, 8, 512, 4, 128
        q = jax.random.normal(key, (b, sq, h, d_idx), dtype=jnp.float32)
        k_blk = jax.random.normal(jax.random.PRNGKey(14), (b, sk // 4, d_idx), dtype=jnp.float32)
        k_new = jax.random.normal(jax.random.PRNGKey(15), (b, sq, d_idx), dtype=jnp.float32)
        past = jnp.array([sk - sq], dtype=jnp.int32)
        qj = jax.jit(lambda: qwen4_qsa_indexer(q, k_new, compressed_k_cache=k_blk, past_len=past, budget=64, mode="jax")[0])
        qp = jax.jit(lambda: qwen4_qsa_indexer(q, k_new, compressed_k_cache=k_blk, past_len=past, budget=64, mode="pallas" if backend == "tpu" else "jax")[0])
        ms_j, oj = _time_fn(qj)
        ms_p, op = _time_fn(qp)
        _record("qsa_indexer_compress4", ms_j, ms_p, _max_abs_diff(oj, op), 2.0 * sq * h * (sk // 4) * d_idx, (sk // 4) * d_idx * 4)

        hw = jnp.ones((b, sq, h), dtype=jnp.float32)
        k_tok = jax.random.normal(jax.random.PRNGKey(16), (b, sk, d_idx), dtype=jnp.float32)
        dj = jax.jit(lambda: mistral5_dsa_indexer(q, k_new, hw, k_cache=k_tok, past_len=past, topk=64, mode="jax")[0])
        dp = jax.jit(lambda: mistral5_dsa_indexer(q, k_new, hw, k_cache=k_tok, past_len=past, topk=64, mode="pallas" if backend == "tpu" else "jax")[0])
        ms_j2, oj2 = _time_fn(dj)
        ms_p2, op2 = _time_fn(dp)
        _record("dsa_indexer_token_topk", ms_j2, ms_p2, _max_abs_diff(oj2, op2), 2.0 * sq * h * sk * d_idx, sk * d_idx * 4)

    _safe_bench("sparse_indexer_suite", _run_indexers)
    return {"suite": "kernels", "backend": backend, "memory": _mem_stats_gib(), "results": results}


# ---------------------------------------------------------------------------
# Suite 2: Full 30B / 35B / 95B Synthetic-Scale HBM & Step-Latency Probe
# ---------------------------------------------------------------------------

def run_suite_synthetic_scale() -> Dict[str, Any]:
    from trill.kernels import pack_w4_uint32, quant_matmul

    print("[synthetic-scale] Estimating full 30B / 35B / 95B HBM & single-layer latency...", flush=True)
    specs = [
        {
            "name": "Muse-Glimmer-1.5-30B-INT4",
            "layers": 52,
            "k": 6656,
            "n": 19968,
            "bytes_est_gib": 16.7,
            "host_gib": 0.0,
            "desc": "52L dense INT4 g256 + 1.8 GiB KV budget fits comfortably in 31.25 GiB HBM",
        },
        {
            "name": "Qwen4-35B-A3B-FP8->W4g128",
            "layers": 40,
            "k": 2048,
            "n": 512,
            "bytes_est_gib": 15.8,
            "host_gib": 19.1,
            "desc": "40L trunk + 256E W4g128 MoE in HBM; 20.48B FP8 PLE table in Host RAM",
        },
        {
            "name": "NemoChonk-Nano-95B-A7B-MXFP4",
            "layers": 28,
            "k": 768,
            "n": 4096,
            "bytes_est_gib": 21.5,
            "host_gib": 44.6,
            "desc": "Dense trunk + hot MXFP4 expert slots in HBM; full 512E pool in pinned Host RAM",
        },
    ]
    rows = []
    for sp in specs:
        k, n = sp["k"], sp["n"]
        # Measure actual single-projection W4A16 latency on TPU v6e-1 at full layer width.
        w_f = jax.random.normal(jax.random.PRNGKey(0), (n, k), dtype=jnp.float32) * 0.05
        ql = pack_w4_uint32(w_f, group_size=128)
        x = jax.random.normal(jax.random.PRNGKey(1), (1, k), dtype=jnp.bfloat16) * 0.2
        fn = jax.jit(lambda a: quant_matmul(a, ql, mode="auto"))
        ms, _ = _time_fn(lambda: fn(x), warmup=2, iters=10)
        # Rough decode projection BW achieved
        bytes_w = n * k * 0.5
        gbps = (bytes_w / (ms / 1000.0)) / 1e9
        row = {
            **sp,
            "proj_decode_ms": round(ms, 4),
            "proj_bw_gb_s": round(gbps, 1),
            "proj_mbu_pct": round((gbps / V6E_HBM_BW_GBPS) * 100.0, 1),
            "fits_31_25_gib_hbm": sp["bytes_est_gib"] < V6E_USABLE_HBM_GIB,
        }
        rows.append(row)
        print(
            f"  {sp['name']:<32} est_hbm={sp['bytes_est_gib']:4.1f}GiB  host={sp['host_gib']:4.1f}GiB  "
            f"proj={ms:.3f}ms  {gbps:6.1f}GB/s ({row['proj_mbu_pct']:4.1f}% MBU)",
            flush=True,
        )
    return {"suite": "synthetic-scale", "backend": jax.default_backend(), "memory": _mem_stats_gib(), "models": rows}


# ---------------------------------------------------------------------------
# Suite 3: Real-Model Download, Coherent Generation & Swarm Benchmarks
# ---------------------------------------------------------------------------

def run_suite_real_model(
    hf_model_id: str,
    *,
    models_root: str = "/content/models",
    drafter_id: Optional[str] = None,
    max_tokens: int = 64,
    quant: str = "w4_g128",
    kv_dtype: str = "int8",
    hot_slots: Optional[int] = None,
    concurrencies: Sequence[int] = (4, 8),
) -> Dict[str, Any]:
    from huggingface_hub import snapshot_download

    from trill.config import EngineConfig, QuantConfig, SpecDecodeConfig
    from trill.runtime import SamplingParams, TrillEngine

    local_dir = Path(hf_model_id)
    if not local_dir.exists():
        safe_name = hf_model_id.replace("/", "__")
        target = Path(models_root) / safe_name
        print(f"[real-model] Downloading {hf_model_id} -> {target} ...", flush=True)
        local_dir = Path(
            snapshot_download(
                hf_model_id,
                local_dir=str(target),
                ignore_patterns=["*.pt", "*.bin", "*.gguf"],
            )
        )

    drafter_dir = None
    if drafter_id:
        dp = Path(drafter_id)
        if not dp.exists():
            dp = Path(snapshot_download(drafter_id, local_dir=str(Path(models_root) / drafter_id.replace("/", "__"))))
        drafter_dir = str(dp)

    t_load0 = time.perf_counter()
    cfg = EngineConfig(
        model_id=str(local_dir),
        max_model_len=8192,
        max_num_seqs=max(max(concurrencies), 8),
        quant=QuantConfig(weight_scheme=quant, kv_dtype=kv_dtype),  # type: ignore[arg-type]
        spec=SpecDecodeConfig(method="auto", max_draft_tokens=4),
        kernel_mode="auto",
    )
    engine = TrillEngine.from_config(
        cfg,
        drafter_dir=drafter_dir,
        hot_slots_per_layer=hot_slots,
        configure_env=False,
    )
    load_s = time.perf_counter() - t_load0
    print(f"[real-model] Loaded {hf_model_id} ({engine.model_arch}) in {load_s:.1f}s | mem={_mem_stats_gib()}", flush=True)

    prompts = [
        ("greedy", "Write a short haiku about Google TPU accelerators."),
        ("thinking", "Solve step by step: what is 17 * 23 + 19?"),
        ("tool_calling", "You have tool get_weather(city: str). Call it for Tokyo."),
        ("spec_decode", "Repeat the exact JSON keys: {\"status\": \"ok\", \"items\": [1, 2, 3, 4], \"next\": "),
    ]
    sample_outputs = []
    for label, prompt in prompts:
        pids = engine.encode(prompt)
        out = engine.generate(pids, SamplingParams(temperature=0.0, max_tokens=max_tokens))
        gen_tps = len(out.output_token_ids) / max(1e-6, out.total_ms / 1000.0)
        print(f"\n--- [{label}] ({len(out.output_token_ids)} tok, TTFT={out.ttft_ms or 0:.1f}ms, {gen_tps:.1f} tok/s) ---")
        print(out.text[:400], flush=True)
        sample_outputs.append(
            {
                "case": label,
                "prompt": prompt,
                "output_text": out.text,
                "prompt_tokens": len(pids),
                "completion_tokens": len(out.output_token_ids),
                "ttft_ms": round(out.ttft_ms or 0.0, 2),
                "total_ms": round(out.total_ms, 2),
                "tok_per_s": round(gen_tps, 2),
                "spec_accepted": out.spec_accepted_tokens,
                "spec_drafted": out.spec_drafted_tokens,
            }
        )

    swarm = {}
    for c in concurrencies:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(
                    engine.generate,
                    engine.encode(f"Request {i}: explain HBM bandwidth in one sentence."),
                    SamplingParams(temperature=0.0, max_tokens=min(32, max_tokens)),
                )
                for i in range(c)
            ]
            outs = [f.result() for f in futs]
        elapsed = max(1e-6, time.perf_counter() - t0)
        tot_tok = sum(len(o.output_token_ids) for o in outs)
        swarm[f"c={c}"] = {
            "concurrency": c,
            "total_tokens": tot_tok,
            "elapsed_s": round(elapsed, 3),
            "agg_tok_s": round(tot_tok / elapsed, 2),
        }
        print(f"[swarm c={c}] {tot_tok} tok in {elapsed:.2f}s -> {tot_tok / elapsed:.1f} agg tok/s", flush=True)

    return {
        "suite": "real-model",
        "model": hf_model_id,
        "arch": engine.model_arch,
        "load_s": round(load_s, 2),
        "memory": _mem_stats_gib(),
        "samples": sample_outputs,
        "swarm": swarm,
        "metrics": engine.get_metrics(),
    }


def _render_markdown(report: Dict[str, Any]) -> str:
    lines = [f"# TrillEngine TPU v6e-1 Report — `{report.get('suite')}`", ""]
    mem = report.get("memory", {})
    if mem:
        lines.append(
            f"- **HBM:** `{mem.get('in_use_gib', 0):.2f} / {mem.get('limit_gib', 0):.2f} GiB` "
            f"(peak `{mem.get('peak_gib', 0):.2f} GiB`)"
        )
    if report.get("suite") == "kernels":
        lines += [
            "",
            "| Kernel | JAX (ms) | Pallas (ms) | Speedup | TFLOPS/TOPS | GB/s | MBU% | Max Diff |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in report.get("results", []):
            if "error" in r:
                lines.append(f"| `{r['kernel']}` | ERROR | {r['error']} | - | - | - | - | - |")
            else:
                lines.append(
                    f"| `{r['kernel']}` | {r['jax_ms']} | {r['pallas_ms']} | {r['speedup']}x | "
                    f"{r['tflops_or_tops']} | {r['gb_per_s']} | {r['mbu_pct']}% | {r['max_abs_diff']} |"
                )
    elif report.get("suite") == "synthetic-scale":
        lines += [
            "",
            "| Model | Est HBM (GiB) | Host RAM (GiB) | Fits v6e? | Proj Decode (ms) | GB/s | MBU% |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | ---: |",
        ]
        for m in report.get("models", []):
            lines.append(
                f"| `{m['name']}` | {m['bytes_est_gib']} | {m['host_gib']} | "
                f"{'YES' if m['fits_31_25_gib_hbm'] else 'NO'} | {m['proj_decode_ms']} | "
                f"{m['proj_bw_gb_s']} | {m['proj_mbu_pct']}% |"
            )
    elif report.get("suite") == "real-model":
        lines += [
            f"- **Model:** `{report['model']}` (`{report['arch']}`), loaded in `{report['load_s']}s`",
            "",
            "| Case | Prompt Tok | Gen Tok | TTFT (ms) | tok/s | Spec Acc/Draft |",
            "| :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
        for s in report.get("samples", []):
            lines.append(
                f"| `{s['case']}` | {s['prompt_tokens']} | {s['completion_tokens']} | "
                f"{s['ttft_ms']} | {s['tok_per_s']} | {s['spec_accepted']}/{s['spec_drafted']} |"
            )
        lines.append("")
        for label, sw in report.get("swarm", {}).items():
            lines.append(f"- **Swarm `{label}`:** `{sw['agg_tok_s']} agg tok/s` ({sw['total_tokens']} tok / {sw['elapsed_s']}s)")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TrillEngine live TPU v6e-1 verification & benchmark harness")
    parser.add_argument("--suite", required=True, choices=("kernels", "synthetic-scale", "real-model"))
    parser.add_argument("--model", default=None, help="HF repo ID or local path (for --suite real-model)")
    parser.add_argument("--drafter", default=None, help="Optional DFlash-2 assistant HF repo ID or local path")
    parser.add_argument("--models-root", default="/content/models")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--quant", default="w4_g128")
    parser.add_argument("--kv-dtype", default="int8")
    parser.add_argument("--hot-slots", type=int, default=None)
    parser.add_argument("--concurrencies", default="4,8")
    parser.add_argument("--out-dir", default="/content/trill_reports")
    args = parser.parse_args(argv)

    if args.suite == "kernels":
        report = run_suite_kernels()
    elif args.suite == "synthetic-scale":
        report = run_suite_synthetic_scale()
    else:
        if not args.model:
            parser.error("--model is required when --suite real-model")
        concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
        report = run_suite_real_model(
            args.model,
            models_root=args.models_root,
            drafter_id=args.drafter,
            max_tokens=args.max_tokens,
            quant=args.quant,
            kv_dtype=args.kv_dtype,
            hot_slots=args.hot_slots,
            concurrencies=concs,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"bench_{args.suite}_{int(time.time())}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nSaved report -> {json_path}\nSaved markdown -> {md_path}", flush=True)
    print("\n" + _render_markdown(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
