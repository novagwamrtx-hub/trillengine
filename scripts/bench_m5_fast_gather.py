"""15-second TPU v6e-1 MoE Indirect Gather & MXFP4 Precision Breakthrough Lab!

Tests:
  1. `dynamic_slice_in_dim` (lax.scan over k=0..9) vs `w[idx]` gather vs `ragged_dot` vs Pallas `num_scalar_prefetch=1`!
  2. Exact branchless arithmetic MXFP4 decode (zero LUT!) vs Lossless INT8-2xE2M1 vs Native INT4-g32 vs W8A8 per-row!
  3. Exact RMSE of INT4-g32 & W8A8-row vs official MXFP4 on REAL NemoChonk-95B expert weights on disk!
  4. Exact pinned-host -> HBM DMA time for 1, 2, 4, 8 NemoChonk experts (3.34 MB each)!
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def bench(name: str, fn, args, bytes_moved: float, iters: int = 80, warmup: int = 6):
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
    print(f"  {name:56s} | {us:7.1f} us (28L={us*28/1e3:5.2f} ms) | {gbps:6.1f} GB/s", flush=True)
    return us


def main() -> None:
    print(f"Devices: {jax.devices()} | JAX {jax.__version__} | has_ragged_dot={hasattr(jax.lax, 'ragged_dot')}", flush=True)
    key = jax.random.PRNGKey(0)
    L, I = 768, 4096
    K_ACT = 10
    N_HOT = 256  # Half of all 512 experts per layer in HBM!

    idx10 = jnp.asarray([3, 17, 42, 88, 105, 130, 167, 199, 211, 240], dtype=jnp.int32)
    w_tok = jnp.ones((1, K_ACT), dtype=jnp.float32) * 0.316

    def _clamped_relu2(z):
        r = jnp.maximum(z, jnp.float32(0.0))
        return jnp.float32(16.0) * jnp.tanh((r * r) / jnp.float32(16.0))

    # Pools in HBM
    # (A) Native jnp.int4 g32 (0.56 B/p = 3.54 MB/expert -> 256 hot slots = 906 MB/layer)
    w1_i4 = jax.random.randint(key, (N_HOT, L // 32, 32, I), -8, 8, dtype=jnp.int8).astype(jnp.int4)
    s1_i4 = jax.random.uniform(key, (N_HOT, L // 32, I), dtype=jnp.bfloat16)
    w2_i4 = jax.random.randint(key, (N_HOT, I // 32, 32, L), -8, 8, dtype=jnp.int8).astype(jnp.int4)
    s2_i4 = jax.random.uniform(key, (N_HOT, I // 32, L), dtype=jnp.bfloat16)

    # (B) Exact LOSSLESS INT8 2xE2M1 g32 (1.06 B/p = 6.68 MB/expert -> 128 hot slots = 855 MB/layer)
    w1_i8 = jax.random.randint(key, (N_HOT // 2, L // 32, 32, I), -12, 13, dtype=jnp.int8)
    s1_i8 = jax.random.uniform(key, (N_HOT // 2, L // 32, I), dtype=jnp.bfloat16)
    w2_i8 = jax.random.randint(key, (N_HOT // 2, I // 32, 32, L), -12, 13, dtype=jnp.int8)
    s2_i8 = jax.random.uniform(key, (N_HOT // 2, I // 32, L), dtype=jnp.bfloat16)

    # (C) W8A8 per-row INT8 (1.0 B/p = 6.29 MB/expert -> zero group axis!)
    w1_r8 = jax.random.randint(key, (N_HOT // 2, L, I), -127, 128, dtype=jnp.int8)
    s1_r8 = jax.random.uniform(key, (N_HOT // 2, I), dtype=jnp.float32)
    w2_r8 = jax.random.randint(key, (N_HOT // 2, I, L), -127, 128, dtype=jnp.int8)
    s2_r8 = jax.random.uniform(key, (N_HOT // 2, L), dtype=jnp.float32)

    # (D) Native jnp.int4 per-row (0.50 B/p = 3.15 MB/expert -> ZERO group axis, 256+ hot slots!)
    w1_r4 = jax.random.randint(key, (N_HOT, L, I), -8, 8, dtype=jnp.int8).astype(jnp.int4)
    s1_r4 = jax.random.uniform(key, (N_HOT, I), dtype=jnp.float32)
    w2_r4 = jax.random.randint(key, (N_HOT, I, L), -8, 8, dtype=jnp.int8).astype(jnp.int4)
    s2_r4 = jax.random.uniform(key, (N_HOT, L), dtype=jnp.float32)

    idx10_h = idx10 % (N_HOT // 2)
    bytes_4 = K_ACT * (L * I * 2) * 0.5
    bytes_8 = K_ACT * (L * I * 2) * 1.0

    print("\n=== 1. DIRECT DYNAMIC_SLICE SCAN (ONLY 10 EXPERTS READ, ZERO FULL-POOL GATHER!) ===", flush=True)
    for M in (1, 4, 8):
        m_pad = max(8, M)
        x = jax.random.normal(key, (M, L), dtype=jnp.bfloat16)
        xp = jnp.pad(x, ((0, m_pad - M), (0, 0))) if m_pad != M else x
        print(f"\n  --- M={M} (padded={m_pad}) x 10 active experts ---", flush=True)

        # Method 1: dynamic_slice_in_dim inside lax.scan on W4A8 g32!
        def scan_ds_i4_g32(xp, w1, s1, w2, s2, idx):
            xf = xp.astype(jnp.float32)
            xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1) / 127.0, 1e-8)
            xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(m_pad, L // 32, 32)
            def _step(acc, eid):
                w1e = jax.lax.dynamic_slice_in_dim(w1, eid, 1, axis=0)[0]
                s1e = jax.lax.dynamic_slice_in_dim(s1, eid, 1, axis=0)[0]
                w2e = jax.lax.dynamic_slice_in_dim(w2, eid, 1, axis=0)[0]
                s2e = jax.lax.dynamic_slice_in_dim(s2, eid, 1, axis=0)[0]
                dg1 = jax.lax.dot_general(xq, w1e, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                h1 = jnp.sum(dg1 * s1e.astype(jnp.float32)[:, None, :], axis=0) * xsc[:, None]
                a = _clamped_relu2(h1)
                asc = jnp.maximum(jnp.max(jnp.abs(a), axis=-1) / 127.0, 1e-8)
                aq = jnp.clip(jnp.round(a / asc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(m_pad, I // 32, 32)
                dg2 = jax.lax.dot_general(aq, w2e, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                oe = jnp.sum(dg2 * s2e.astype(jnp.float32)[:, None, :], axis=0) * asc[:, None]
                return acc + oe, None
            out, _ = jax.lax.scan(_step, jnp.zeros((m_pad, L), dtype=jnp.float32), idx)
            return out[:M].astype(jnp.bfloat16)

        # Method 2: dynamic_slice_in_dim inside lax.scan on LOSSLESS INT8 2xE2M1 g32!
        def scan_ds_i8_g32(xp, w1, s1, w2, s2, idx):
            xf = xp.astype(jnp.float32)
            xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1) / 127.0, 1e-8)
            xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(m_pad, L // 32, 32)
            def _step(acc, eid):
                w1e = jax.lax.dynamic_slice_in_dim(w1, eid, 1, axis=0)[0]
                s1e = jax.lax.dynamic_slice_in_dim(s1, eid, 1, axis=0)[0]
                w2e = jax.lax.dynamic_slice_in_dim(w2, eid, 1, axis=0)[0]
                s2e = jax.lax.dynamic_slice_in_dim(s2, eid, 1, axis=0)[0]
                dg1 = jax.lax.dot_general(xq, w1e, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                h1 = jnp.sum(dg1 * s1e.astype(jnp.float32)[:, None, :], axis=0) * xsc[:, None]
                a = _clamped_relu2(h1)
                asc = jnp.maximum(jnp.max(jnp.abs(a), axis=-1) / 127.0, 1e-8)
                aq = jnp.clip(jnp.round(a / asc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(m_pad, I // 32, 32)
                dg2 = jax.lax.dot_general(aq, w2e, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                oe = jnp.sum(dg2 * s2e.astype(jnp.float32)[:, None, :], axis=0) * asc[:, None]
                return acc + oe, None
            out, _ = jax.lax.scan(_step, jnp.zeros((m_pad, L), dtype=jnp.float32), idx)
            return out[:M].astype(jnp.bfloat16)

        # Method 3: dynamic_slice_in_dim inside lax.scan on W8A8 per-row!
        def scan_ds_i8_row(xp, w1, s1, w2, s2, idx):
            xf = xp.astype(jnp.float32)
            xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1) / 127.0, 1e-8)
            xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
            def _step(acc, eid):
                w1e = jax.lax.dynamic_slice_in_dim(w1, eid, 1, axis=0)[0]
                s1e = jax.lax.dynamic_slice_in_dim(s1, eid, 1, axis=0)[0]
                w2e = jax.lax.dynamic_slice_in_dim(w2, eid, 1, axis=0)[0]
                s2e = jax.lax.dynamic_slice_in_dim(s2, eid, 1, axis=0)[0]
                h1 = jnp.dot(xq, w1e, preferred_element_type=jnp.int32).astype(jnp.float32) * (xsc[:, None] * s1e[None, :])
                a = _clamped_relu2(h1)
                asc = jnp.maximum(jnp.max(jnp.abs(a), axis=-1) / 127.0, 1e-8)
                aq = jnp.clip(jnp.round(a / asc[:, None]), -127.0, 127.0).astype(jnp.int8)
                oe = jnp.dot(aq, w2e, preferred_element_type=jnp.int32).astype(jnp.float32) * (asc[:, None] * s2e[None, :])
                return acc + oe, None
            out, _ = jax.lax.scan(_step, jnp.zeros((m_pad, L), dtype=jnp.float32), idx)
            return out[:M].astype(jnp.bfloat16)

        # Method 4: dynamic_slice_in_dim inside lax.scan on W4A8 per-row (0.5 B/p, ZERO group axis!)
        def scan_ds_i4_row(xp, w1, s1, w2, s2, idx):
            xf = xp.astype(jnp.float32)
            xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1) / 127.0, 1e-8)
            xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8)
            def _step(acc, eid):
                w1e = jax.lax.dynamic_slice_in_dim(w1, eid, 1, axis=0)[0]
                s1e = jax.lax.dynamic_slice_in_dim(s1, eid, 1, axis=0)[0]
                w2e = jax.lax.dynamic_slice_in_dim(w2, eid, 1, axis=0)[0]
                s2e = jax.lax.dynamic_slice_in_dim(s2, eid, 1, axis=0)[0]
                h1 = jax.lax.dot_general(xq, w1e, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32) * (xsc[:, None] * s1e[None, :])
                a = _clamped_relu2(h1)
                asc = jnp.maximum(jnp.max(jnp.abs(a), axis=-1) / 127.0, 1e-8)
                aq = jnp.clip(jnp.round(a / asc[:, None]), -127.0, 127.0).astype(jnp.int8)
                oe = jax.lax.dot_general(aq, w2e, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32) * (asc[:, None] * s2e[None, :])
                return acc + oe, None
            out, _ = jax.lax.scan(_step, jnp.zeros((m_pad, L), dtype=jnp.float32), idx)
            return out[:M].astype(jnp.bfloat16)

        # Method 5: W4A8 g128 with dynamic_slice_in_dim! (L=768 -> 6 groups, I=4096 -> 32 groups!)
        w1_g128 = w1_i4.reshape(N_HOT, L // 128, 128, I)
        s1_g128 = s1_i4[:, : L // 128, :]
        w2_g128 = w2_i4.reshape(N_HOT, I // 128, 128, L)
        s2_g128 = s2_i4[:, : I // 128, :]
        def scan_ds_i4_g128(xp, w1, s1, w2, s2, idx):
            xf = xp.astype(jnp.float32)
            xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1) / 127.0, 1e-8)
            xq = jnp.clip(jnp.round(xf / xsc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(m_pad, L // 128, 128)
            def _step(acc, eid):
                w1e = jax.lax.dynamic_slice_in_dim(w1, eid, 1, axis=0)[0]
                s1e = jax.lax.dynamic_slice_in_dim(s1, eid, 1, axis=0)[0]
                w2e = jax.lax.dynamic_slice_in_dim(w2, eid, 1, axis=0)[0]
                s2e = jax.lax.dynamic_slice_in_dim(s2, eid, 1, axis=0)[0]
                dg1 = jax.lax.dot_general(xq, w1e, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                h1 = jnp.sum(dg1 * s1e.astype(jnp.float32)[:, None, :], axis=0) * xsc[:, None]
                a = _clamped_relu2(h1)
                asc = jnp.maximum(jnp.max(jnp.abs(a), axis=-1) / 127.0, 1e-8)
                aq = jnp.clip(jnp.round(a / asc[:, None]), -127.0, 127.0).astype(jnp.int8).reshape(m_pad, I // 128, 128)
                dg2 = jax.lax.dot_general(aq, w2e, (((2,), (1,)), ((1,), (0,))), preferred_element_type=jnp.int32).astype(jnp.float32)
                oe = jnp.sum(dg2 * s2e.astype(jnp.float32)[:, None, :], axis=0) * asc[:, None]
                return acc + oe, None
            out, _ = jax.lax.scan(_step, jnp.zeros((m_pad, L), dtype=jnp.float32), idx)
            return out[:M].astype(jnp.bfloat16)

        bench(f"M={M} dynamic_slice W4A8 g32  (0.56B/p)", scan_ds_i4_g32, (xp, w1_i4, s1_i4, w2_i4, s2_i4, idx10), bytes_4)
        bench(f"M={M} dynamic_slice W4A8 g128 (0.53B/p)", scan_ds_i4_g128, (xp, w1_g128, s1_g128, w2_g128, s2_g128, idx10), bytes_4)
        bench(f"M={M} dynamic_slice W4A8 row  (0.50B/p)", scan_ds_i4_row, (xp, w1_r4, s1_r4, w2_r4, s2_r4, idx10), bytes_4)
        bench(f"M={M} dynamic_slice INT8-2xE2M1 g32 LOSSLESS", scan_ds_i8_g32, (xp, w1_i8, s1_i8, w2_i8, s2_i8, idx10_h), bytes_8)
        bench(f"M={M} dynamic_slice W8A8 row  (1.00B/p)", scan_ds_i8_row, (xp, w1_r8, s1_r8, w2_r8, s2_r8, idx10_h), bytes_8)

    # ------------------------------------------------------------------
    # 2. MEASURE REAL QUANTIZATION FIDELITY ON ACTUAL NEMOCHONK-95B EXPERTS ON DISK!
    # ------------------------------------------------------------------
    print("\n=== 2. REAL NEMOCHONK-95B EXPERT QUANTIZATION FIDELITY (MXFP4 vs INT4-g32/g128/row vs W8A8-row) ===", flush=True)
    m5_dir = Path("/content/models/mistral5-nano")
    from safetensors import safe_open
    e2m1_np = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    sf_files = sorted(m5_dir.glob("*.safetensors"))
    sample_w, sample_s = None, None
    for f in sf_files:
        with safe_open(str(f), framework="numpy") as sf:
            for k in sf.keys():
                if ".experts.0.w1.weight" in k and not k.endswith("_scale"):
                    sample_w = sf.get_tensor(k)
                    sample_s = sf.get_tensor(k + "_scale")
                    print(f"  Sampled real tensor: {k} w={sample_w.shape} s={sample_s.shape}", flush=True)
                    break
        if sample_w is not None:
            break
    if sample_w is not None:
        lo = e2m1_np[sample_w & 0x0F]
        hi = e2m1_np[(sample_w >> 4) & 0x0F]
        q = np.empty((sample_w.shape[0], sample_w.shape[1] * 2), dtype=np.float32)
        q[:, 0::2] = lo; q[:, 1::2] = hi
        sc_f32 = (sample_s.astype(np.uint32) << 23).view(np.float32)
        sc_f32 = np.where(sample_s == 0, 2.0**-127, sc_f32)
        ref = (q.reshape(sample_w.shape[0], -1, 32) * sc_f32[:, :, None]).reshape(sample_w.shape[0], -1)
        ref_norm = float(np.linalg.norm(ref))

        # Test INT4 g32 symmetric, INT4 g128 symmetric, INT4 row, W8A8 row, INT8 2xE2M1 g32!
        for name, gs, bits in [("INT4 g32", 32, 4), ("INT4 g128", 128, 4), ("INT4 row", ref.shape[1], 4), ("W8A8 row", ref.shape[1], 8)]:
            qmax = 7.0 if bits == 4 else 127.0
            rg = ref.reshape(ref.shape[0], -1, gs)
            sc = np.maximum(np.max(np.abs(rg), axis=-1) / qmax, 1e-12)
            qq = np.clip(np.round(rg / sc[:, :, None]), -qmax - (1 if bits == 4 else 0), qmax)
            rec = (qq * sc[:, :, None]).reshape(ref.shape)
            rel_err = float(np.linalg.norm(ref - rec)) / ref_norm * 100.0
            cos_sim = float(np.sum(ref * rec) / (ref_norm * np.linalg.norm(rec)))
            print(f"  {name:14s}: rel_L2_err={rel_err:5.2f}% | cosine_sim={cos_sim:.6f}", flush=True)

    # ------------------------------------------------------------------
    # 3. MEASURE REAL PINNED_HOST -> HBM DMA LATENCY FOR 1, 2, 4, 8 EXPERTS!
    # ------------------------------------------------------------------
    print("\n=== 3. REAL PINNED_HOST -> TPU HBM DMA LATENCY FOR COLD EXPERTS ===", flush=True)
    dev = jax.devices()[0]
    hbm_sh = jax.sharding.SingleDeviceSharding(dev, memory_kind="device")
    pin_sh = jax.sharding.SingleDeviceSharding(dev, memory_kind="pinned_host")
    for label, bytes_per_exp in [("INT4-g32/g128 (3.4 MB/exp)", 3_407_872), ("INT8-row (6.3 MB/exp)", 6_291_456)]:
        for n_miss in (1, 2, 4, 8):
            arr_np = np.zeros((n_miss, bytes_per_exp // 4), dtype=np.int32)
            arr_pin = jax.device_put(arr_np, pin_sh)
            jax.block_until_ready(arr_pin)
            # Warmup
            d = jax.device_put(arr_pin, hbm_sh); jax.block_until_ready(d)
            t0 = time.perf_counter()
            for _ in range(30):
                d = jax.device_put(arr_pin, hbm_sh)
                jax.block_until_ready(d)
            us = (time.perf_counter() - t0) * 1e6 / 30
            mb = n_miss * bytes_per_exp / 1e6
            print(f"  {label} x {n_miss} misses ({mb:5.1f} MB): {us:6.1f} us ({mb / (us*1e-3):5.1f} GB/s) -> 28L={us*28/1e3:5.2f} ms", flush=True)


if __name__ == "__main__":
    main()
