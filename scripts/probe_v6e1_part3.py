"""Part 3: decisive overlap test (compute enqueued first, long ~30ms), Pallas host->HBM DMA, copy_to_host_async D2H."""
from __future__ import annotations

import json
import threading
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import SingleDeviceSharding

R: dict = {}
dev = jax.devices()[0]
S_DEV = SingleDeviceSharding(dev, memory_kind="device")
S_PIN = SingleDeviceSharding(dev, memory_kind="pinned_host")

A = jnp.ones((4096, 8192), jnp.bfloat16) * jnp.bfloat16(0.01)
B = jnp.ones((8192, 4096), jnp.bfloat16) * jnp.bfloat16(0.01)
jax.block_until_ready((A, B))


@jax.jit
def chain(a, b):
    def body(c, _):
        return (c + jnp.dot(a, b, preferred_element_type=jnp.float32)[:8, :8]), None
    c, _ = jax.lax.scan(body, jnp.zeros((8, 8), jnp.float32), None, length=50)
    return c


def med(fn, n=5):
    jax.block_until_ready(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


tc = med(lambda: chain(A, B))
print(f"== long compute alone: {tc*1e3:.2f} ms ({50*2*4096*8192*4096/tc/1e12:.0f} TFLOPS)", flush=True)
R["compute_alone_ms"] = tc * 1e3

for mb, cnt in ((16, 12), (64, 6)):
    nb = mb << 20
    srcs = [jax.device_put(np.full((nb,), i, np.uint8), S_PIN) for i in range(cnt)]
    jax.block_until_ready(srcs)
    td = med(lambda: [jax.device_put(s, S_DEV) for s in srcs])

    def trial(compute_first=True):
        res = {}
        stop_dma = {}

        def w():
            t0 = time.perf_counter()
            outs = [jax.device_put(s, S_DEV) for s in srcs]
            jax.block_until_ready(outs)
            res["dma"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        out = chain(A, B)  # async dispatch first
        th = threading.Thread(target=w)
        th.start()
        jax.block_until_ready(out)
        res["compute"] = time.perf_counter() - t0
        th.join()
        res["total"] = time.perf_counter() - t0
        return res

    trial()
    rs = sorted((trial() for _ in range(5)), key=lambda r: r["total"])
    r = rs[2]
    out = {
        "dma_alone_ms": round(td * 1e3, 2), "compute_alone_ms": round(tc * 1e3, 2),
        "total_ms": round(r["total"] * 1e3, 2), "compute_ms": round(r["compute"] * 1e3, 2), "dma_ms": round(r["dma"] * 1e3, 2),
        "compute_slowdown_pct": round((r["compute"] / tc - 1) * 100, 1),
        "dma_slowdown_pct": round((r["dma"] / td - 1) * 100, 1),
        "serial_ms": round((tc + td) * 1e3, 2),
        "dma_gbs_alone": round(cnt * nb / td / 1e9, 2), "dma_gbs_concurrent": round(cnt * nb / r["dma"] / 1e9, 2),
    }
    R[f"overlap_{mb}MBx{cnt}"] = out
    print(f"  {mb}MBx{cnt}: {json.dumps(out)}", flush=True)
    del srcs

# Latency penalty: a tiny decode-like GEMM launched while a 64MB DMA is in flight
try:
    x = jnp.ones((8, 4096), jnp.bfloat16)
    w = jnp.ones((4096, 4096), jnp.bfloat16)
    small = jax.jit(lambda x, w: x @ w)
    jax.block_until_ready(small(x, w))
    t_small = med(lambda: small(x, w), n=20)
    src = jax.device_put(np.zeros((64 << 20,), np.uint8), S_PIN)
    jax.block_until_ready(src)
    lat = []
    for _ in range(10):
        d = jax.device_put(src, S_DEV)  # enqueue DMA (async)
        t0 = time.perf_counter()
        jax.block_until_ready(small(x, w))
        lat.append(time.perf_counter() - t0)
        jax.block_until_ready(d)
    lat.sort()
    R["small_gemm_alone_us"] = round(t_small * 1e6, 1)
    R["small_gemm_during_64MB_dma_us"] = round(lat[5] * 1e6, 1)
    print(f"  small GEMM alone {t_small*1e6:.1f} us | issued right after async 64MB device_put: {lat[5]*1e6:.1f} us (min {lat[0]*1e6:.1f}, max {lat[-1]*1e6:.1f})", flush=True)
except Exception as e:
    traceback.print_exc()

# Pallas host DMA -> HBM (not VMEM)
print("== Pallas pl.HOST -> HBM async copy ==", flush=True)
try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def k(xh_ref, o_hbm_ref, sem):
        cp = pltpu.make_async_copy(xh_ref, o_hbm_ref, sem)
        cp.start()
        cp.wait()

    xh = jax.device_put(jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128), S_PIN)
    f = pl.pallas_call(
        k,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        in_specs=[pl.BlockSpec(memory_space=pl.HOST)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[pltpu.SemaphoreType.DMA],
    )
    o = jax.jit(f)(xh)
    jax.block_until_ready(o)
    R["pallas_host_to_hbm"] = f"PASS ok={bool(jnp.allclose(o, xh))}"
except Exception as e:
    R["pallas_host_to_hbm"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
print("  ", R["pallas_host_to_hbm"], flush=True)

# D2H via copy_to_host_async
print("== D2H: copy_to_host_async + np.asarray, fresh arrays ==", flush=True)
bump = jax.jit(lambda x: x + jnp.uint8(1))
for label, nb in (("64KB", 64 << 10), ("1MB", 1 << 20), ("16MB", 16 << 20), ("128MB", 128 << 20)):
    d = jax.device_put(np.zeros((nb,), np.uint8), S_DEV)
    ts = []
    for _ in range(6):
        fresh = bump(d)
        jax.block_until_ready(fresh)
        t0 = time.perf_counter()
        fresh.copy_to_host_async()
        _ = np.asarray(fresh)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    m = ts[3]
    R[f"d2h_async_{label}"] = {"ms": round(m * 1e3, 3), "gbs": round(nb / m / 1e9, 2)}
    print(f"  {label}: {m*1e3:.3f} ms  {nb/m/1e9:.2f} GB/s", flush=True)

with open("/content/probe_v6e1_part3.json", "w") as fh:
    json.dump(R, fh, indent=1)
print("PART3_JSON:" + json.dumps(R))
