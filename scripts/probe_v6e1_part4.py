"""Part 4: true concurrency test with a dependent 40ms compute chain (no loop-invariant hoisting)."""
from __future__ import annotations

import json
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import SingleDeviceSharding

R: dict = {}
dev = jax.devices()[0]
S_DEV = SingleDeviceSharding(dev, memory_kind="device")
S_PIN = SingleDeviceSharding(dev, memory_kind="pinned_host")
b = (jnp.eye(4096, dtype=jnp.bfloat16) * jnp.bfloat16(0.999) + jnp.bfloat16(1e-4))
a0 = jnp.ones((4096, 4096), jnp.bfloat16) * jnp.bfloat16(0.01)
jax.block_until_ready((a0, b))


@jax.jit
def chain(a, b):
    def body(c, _):
        return jnp.dot(c, b, preferred_element_type=jnp.float32).astype(jnp.bfloat16), None
    c, _ = jax.lax.scan(body, a, None, length=200)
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


tc = med(lambda: chain(a0, b))
tf = 200 * 2 * 4096**3 / tc / 1e12
print(f"compute alone: {tc*1e3:.2f} ms ({tf:.0f} TFLOPS)", flush=True)
R["compute_alone_ms"] = round(tc * 1e3, 2)
R["compute_tflops"] = round(tf, 1)

for mb, cnt in ((16, 16), (64, 8)):
    nb = mb << 20
    srcs = [jax.device_put(np.full((nb,), i, np.uint8), S_PIN) for i in range(cnt)]
    jax.block_until_ready(srcs)
    td = med(lambda: [jax.device_put(s, S_DEV) for s in srcs])

    def trial(dma_first):
        res = {}

        def w():
            t0 = time.perf_counter()
            outs = [jax.device_put(s, S_DEV) for s in srcs]
            jax.block_until_ready(outs)
            res["dma"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        th = threading.Thread(target=w)
        if dma_first:
            th.start()
            time.sleep(0.0005)
            out = chain(a0, b)
        else:
            out = chain(a0, b)
            th.start()
        jax.block_until_ready(out)
        res["compute"] = time.perf_counter() - t0
        th.join()
        res["total"] = time.perf_counter() - t0
        return res

    for order in (False, True):
        trial(order)
        rs = sorted((trial(order) for _ in range(5)), key=lambda r: r["total"])
        r = rs[2]
        o = {
            "dma_alone_ms": round(td * 1e3, 2), "compute_alone_ms": round(tc * 1e3, 2),
            "total_ms": round(r["total"] * 1e3, 2), "compute_ms": round(r["compute"] * 1e3, 2), "dma_ms": round(r["dma"] * 1e3, 2),
            "compute_slowdown_pct": round((r["compute"] / tc - 1) * 100, 1),
            "dma_slowdown_pct": round((r["dma"] / td - 1) * 100, 1),
            "serial_ms": round((tc + td) * 1e3, 2),
            "dma_gbs_alone": round(cnt * nb / td / 1e9, 2), "dma_gbs_concurrent": round(cnt * nb / r["dma"] / 1e9, 2),
        }
        key = f"{mb}MBx{cnt}_{'dma_first' if order else 'compute_first'}"
        R[key] = o
        print(f"  {key}: {json.dumps(o)}", flush=True)
    del srcs

# Chunked DMA between small compute steps (decode-like): 8x(small gemm) with 4MB DMA chunk in flight
x = jnp.ones((8, 4096), jnp.bfloat16)
w = jnp.ones((4096, 14336), jnp.bfloat16)
step = jax.jit(lambda x, w: (x @ w)[:, :4096].astype(jnp.bfloat16))
jax.block_until_ready(step(x, w))
t0 = time.perf_counter()
y = x
for _ in range(200):
    y = step(y, w)
jax.block_until_ready(y)
t_noload = (time.perf_counter() - t0) / 200
R["decode_like_step_us_no_dma"] = round(t_noload * 1e6, 1)
for chunk_mb in (1, 4, 16):
    chunk = jax.device_put(np.zeros((chunk_mb << 20,), np.uint8), S_PIN)
    jax.block_until_ready(chunk)
    t0 = time.perf_counter()
    y = x
    outs = []
    for i in range(200):
        y = step(y, w)
        if i % 4 == 0:
            outs.append(jax.device_put(chunk, S_DEV))  # one chunk per 4 steps
    jax.block_until_ready(y)
    jax.block_until_ready(outs)
    t = (time.perf_counter() - t0) / 200
    n_chunks = len(outs)
    R[f"decode_like_step_us_dma_{chunk_mb}MB_per4steps"] = round(t * 1e6, 1)
    print(f"  decode-like step: no-DMA {t_noload*1e6:.1f} us | with {chunk_mb}MB DMA every 4 steps: {t*1e6:.1f} us/step ({n_chunks} chunks, {n_chunks*chunk_mb/ (t*200):.1f} MB/ms eff.)", flush=True)
    del outs

with open("/content/probe_v6e1_part4.json", "w") as fh:
    json.dump(R, fh, indent=1)
print("PART4_JSON:" + json.dumps(R))
