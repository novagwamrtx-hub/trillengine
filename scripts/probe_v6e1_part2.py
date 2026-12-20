"""Part 2 of the live v6e-1 probe: corrects dispatch-bound / cache-polluted numbers from probe_v6e1.py.

Run: colab exec -s tpu-v6e1 -f tpu-engine/scripts/probe_v6e1_part2.py

 A. Device-time GEMM (lax.scan over a stack of distinct weights -> no Python dispatch floor).
    Includes W8A16 / native jnp.int4 (s4) weight-only dots handled purely by XLA fusion.
 B. Honest H2D / D2H (fresh arrays, jit out_shardings, no jax host-copy cache).
 C. Overlap of pinned_host->HBM DMA with a long (~25 ms) compute kernel; both directions of slowdown.
 D. Pallas host-memory-space DMA probe via pl.HOST / pltpu.HBM, memory_space constraint.
"""
from __future__ import annotations

import json
import threading
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import SingleDeviceSharding

R: dict = {"gemm_dev": [], "xfer": [], "overlap": {}, "pallas_host": {}}
dev = jax.devices()[0]
S_DEV = SingleDeviceSharding(dev, memory_kind="device")
S_PIN = SingleDeviceSharding(dev, memory_kind="pinned_host")


def tmed(fn, n=7, warm=2):
    for _ in range(warm):
        jax.block_until_ready(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


# ------------------------------------------------------------------ A
print("== A. Device-time GEMM via scan over stacked weights ==", flush=True)
SHAPES = [(4096, 4096), (2048, 1024), (4096, 14336)]
MS = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
TARGET_BYTES_BF16 = 1 << 30  # ~1 GiB of bf16-equivalent weights per scan so HBM-streamed


def make_stack(kind, rr, K, N, key):
    if kind == "bf16":
        return (jax.random.normal(key, (rr, K, N), jnp.float32) * 0.02).astype(jnp.bfloat16)
    if kind == "int8" or kind == "w8a16":
        return jax.random.randint(key, (rr, K, N), -8, 8, dtype=jnp.int8)
    if kind == "fp8":
        return (jax.random.normal(key, (rr, K, N), jnp.float32) * 0.02).astype(jnp.float8_e4m3fn)
    if kind == "w4a16_s4":
        return jax.random.randint(key, (rr, K, N), -8, 8, dtype=jnp.int8).astype(jnp.int4)
    raise ValueError(kind)


def dot_fn(kind):
    def f(a, w):
        if kind == "bf16" or kind == "fp8":
            # fp8: both operands fp8 (MXU-native path)
            return jax.lax.dot_general(a, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        if kind == "int8":
            return jax.lax.dot_general(a, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32)
        if kind in ("w8a16", "w4a16_s4"):
            return jax.lax.dot_general(a, w.astype(jnp.bfloat16), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return f


def act(kind, M, K, key):
    x = jax.random.normal(key, (M, K), jnp.float32) * 0.02
    if kind == "bf16" or kind in ("w8a16", "w4a16_s4"):
        return x.astype(jnp.bfloat16)
    if kind == "int8":
        return jax.random.randint(key, (M, K), -8, 8, dtype=jnp.int8)
    if kind == "fp8":
        return x.astype(jnp.float8_e4m3fn)


bytes_per = {"bf16": 2.0, "int8": 1.0, "fp8": 1.0, "w8a16": 1.0, "w4a16_s4": 0.5}
key = jax.random.PRNGKey(1)
for kind in ("bf16", "int8", "fp8", "w8a16", "w4a16_s4"):
    for (K, N) in SHAPES:
        rr = max(4, int(TARGET_BYTES_BF16 / (K * N * 2.0)))
        try:
            key, k1 = jax.random.split(key)
            W = make_stack(kind, rr, K, N, k1)
            jax.block_until_ready(W)
        except Exception as e:
            print(f"  {kind} ({K},{N}) stack error: {str(e)[:100]}", flush=True)
            continue
        f = dot_fn(kind)
        for M in MS:
            try:
                key, k2 = jax.random.split(key)
                a = act(kind, M, K, k2)

                @jax.jit
                def run(a, W):
                    def body(c, w):
                        return c + f(a, w).sum(axis=0, keepdims=True) * 1e-6, None
                    c0 = jnp.zeros((1, N), jnp.float32)
                    c, _ = jax.lax.scan(body, c0, W)
                    return c

                med, best = tmed(lambda: run(a, W), n=5, warm=2)
                per = med / rr
                flops = 2.0 * M * K * N
                wbytes = K * N * bytes_per[kind]
                row = {"kind": kind, "M": M, "K": K, "N": N, "per_ms": round(per * 1e3, 5),
                       "tflops": round(flops / per / 1e12, 2),
                       "w_stream_gbs": round(wbytes / per / 1e9, 1), "reps": rr}
                R["gemm_dev"].append(row)
                print(f"  {kind:9s} M={M:5d} K={K:5d} N={N:5d} {row['per_ms']*1e3:9.2f} us  {row['tflops']:8.2f} T  wBW={row['w_stream_gbs']:7.1f} GB/s", flush=True)
            except Exception as e:
                print(f"  {kind} M={M} ({K},{N}) ERR {str(e)[:100]}", flush=True)
        del W

# ------------------------------------------------------------------ B
print("\n== B. Honest H2D/D2H transfers ==", flush=True)
SIZES = [("16KB", 16 << 10), ("256KB", 256 << 10), ("4MB", 4 << 20), ("16MB", 16 << 20), ("64MB", 64 << 20), ("256MB", 256 << 20)]


@jax.jit
def bump(x):
    return x + jnp.uint8(1)


to_dev = jax.jit(lambda x: x, out_shardings=S_DEV)
to_pin = jax.jit(lambda x: x, out_shardings=S_PIN)
for label, nb in SIZES:
    host_np = np.random.randint(0, 120, size=(nb,), dtype=np.uint8)
    pin = jax.device_put(host_np, S_PIN)
    jax.block_until_ready(pin)
    devarr = jax.device_put(host_np, S_DEV)
    jax.block_until_ready(devarr)
    rows = {}
    # numpy -> HBM (pageable)
    rows["np->hbm"] = tmed(lambda: jax.device_put(host_np, S_DEV), n=10)
    # pinned -> HBM (device_put)
    rows["pin->hbm (device_put)"] = tmed(lambda: jax.device_put(pin, S_DEV), n=10)
    # pinned -> HBM (jit)
    rows["pin->hbm (jit)"] = tmed(lambda: to_dev(pin), n=10)
    # HBM -> pinned (jit with out_shardings)
    rows["hbm->pin (jit)"] = tmed(lambda: to_pin(devarr), n=10)
    # HBM -> numpy, FRESH array each time (no cached host copy)
    def d2h():
        fresh = bump(devarr)
        jax.block_until_ready(fresh)
        t0 = time.perf_counter()
        out = np.asarray(fresh)
        return time.perf_counter() - t0
    for _ in range(2):
        d2h()
    ts = sorted(d2h() for _ in range(7))
    rows["hbm->np (fresh)"] = (ts[3], ts[0])
    for k, (m, b) in rows.items():
        row = {"size": label, "bytes": nb, "path": k, "med_us": round(m * 1e6, 1),
               "med_gbs": round(nb / m / 1e9, 2), "best_gbs": round(nb / b / 1e9, 2)}
        R["xfer"].append(row)
        print(f"  {label:6s} {k:24s} {row['med_us']:10.1f} us  {row['med_gbs']:7.2f} GB/s (best {row['best_gbs']:.2f})", flush=True)
    del pin, devarr, host_np

# ------------------------------------------------------------------ C
print("\n== C. Overlap: pinned->HBM DMA concurrent with ~25ms compute ==", flush=True)
try:
    Ka = 8192
    A = jnp.ones((4096, Ka), jnp.bfloat16) * jnp.bfloat16(0.01)
    B = jnp.ones((Ka, 4096), jnp.bfloat16) * jnp.bfloat16(0.01)
    jax.block_until_ready((A, B))

    @jax.jit
    def long_compute(a, b):
        c = jnp.dot(a, b, preferred_element_type=jnp.float32)
        c = jnp.dot(c.astype(jnp.bfloat16)[:, :Ka // 2].reshape(4096, -1), b[:Ka // 2], preferred_element_type=jnp.float32)
        return c

    tc, _ = tmed(lambda: long_compute(A, B), n=5)
    print(f"  compute alone: {tc*1e3:.2f} ms", flush=True)
    R["overlap"]["compute_alone_ms"] = round(tc * 1e3, 2)
    for mb, cnt in ((16, 8), (64, 4)):
        nb = mb << 20
        srcs = [jax.device_put(np.full((nb,), i, np.uint8), S_PIN) for i in range(cnt)]
        jax.block_until_ready(srcs)

        def dma_all():
            return [jax.device_put(s, S_DEV) for s in srcs]
        td, _ = tmed(dma_all, n=5)

        def both():
            res = {}

            def w():
                t0 = time.perf_counter()
                jax.block_until_ready([jax.device_put(s, S_DEV) for s in srcs])
                res["dma"] = time.perf_counter() - t0
            th = threading.Thread(target=w)
            t0 = time.perf_counter()
            th.start()
            out = long_compute(A, B)
            jax.block_until_ready(out)
            res["compute"] = time.perf_counter() - t0
            th.join()
            res["total"] = time.perf_counter() - t0
            return res
        both()
        rs = [both() for _ in range(5)]
        rs.sort(key=lambda r: r["total"])
        r = rs[len(rs) // 2]
        key_ = f"{mb}MBx{cnt}"
        R["overlap"][key_] = {
            "dma_alone_ms": round(td * 1e3, 2), "compute_alone_ms": round(tc * 1e3, 2),
            "both_total_ms": round(r["total"] * 1e3, 2), "both_compute_ms": round(r["compute"] * 1e3, 2),
            "both_dma_ms": round(r["dma"] * 1e3, 2),
            "compute_slowdown_pct": round((r["compute"] / tc - 1) * 100, 1),
            "dma_slowdown_pct": round((r["dma"] / td - 1) * 100, 1),
            "serial_ms": round((tc + td) * 1e3, 2),
            "hidden_pct": round((tc + td - r["total"]) / min(tc, td) * 100, 1),
            "dma_gbs_concurrent": round(cnt * nb / r["dma"] / 1e9, 2),
        }
        print(f"  {key_}: {json.dumps(R['overlap'][key_])}", flush=True)
        del srcs
except Exception as e:
    traceback.print_exc()
    R["overlap"]["error"] = str(e)[:300]

# ------------------------------------------------------------------ D
print("\n== D. Pallas host-memory-space probe ==", flush=True)
try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    info = {}
    info["jax_version"] = jax.__version__
    info["pl_HOST"] = str(getattr(pl, "HOST", None))
    info["pl_ANY"] = str(getattr(pl, "ANY", None))
    info["pltpu_MemorySpace"] = [m.name for m in pltpu.MemorySpace]
    info["pl_names"] = sorted(n for n in dir(pl) if n[0].isupper() or n in ("run_scoped", "when", "BlockSpec", "pallas_call"))
    info["pltpu_names"] = sorted(n for n in dir(pltpu) if not n.startswith("_"))
    R["pallas_host"]["info"] = info
    print(json.dumps(info, indent=1)[:2500], flush=True)

    # try: pallas_call reading an operand in pl.HOST memory space and DMA'ing it to VMEM
    def k(xh_ref, o_ref, vm, sem):
        cp = pltpu.make_async_copy(xh_ref, vm, sem)
        cp.start()
        cp.wait()
        o_ref[...] = vm[...]

    xh = jax.device_put(jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128), S_PIN)
    for name, spc in (("pl.HOST", getattr(pl, "HOST", None)), ("pl.ANY", getattr(pl, "ANY", None))):
        if spc is None:
            continue
        try:
            f = pl.pallas_call(
                k,
                out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
                in_specs=[pl.BlockSpec(memory_space=spc)],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            )
            out = jax.jit(f)(xh)
            jax.block_until_ready(out)
            R["pallas_host"][name] = f"PASS ok={bool(jnp.allclose(out, xh))}"
        except Exception as e:
            R["pallas_host"][name] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
        print(f"  {name}: {R['pallas_host'][name]}", flush=True)
except Exception as e:
    traceback.print_exc()
    R["pallas_host"]["error"] = str(e)[:300]

# XLA-level host offload inside jit (memory_kind transfer inside jit)
try:
    @jax.jit
    def inside(xp, a):
        xd = jax.device_put(xp, S_DEV)
        return xd.astype(jnp.float32).sum() + a.sum()
    xp = jax.device_put(np.ones((1 << 20,), np.uint8), S_PIN)
    print("  jit-internal pinned->device device_put:", float(inside(xp, jnp.ones(4))), flush=True)
    R["pallas_host"]["jit_internal_device_put"] = "PASS"
except Exception as e:
    R["pallas_host"]["jit_internal_device_put"] = f"FAIL {str(e)[:200]}"
    print("  jit-internal device_put FAIL", str(e)[:200], flush=True)

with open("/content/probe_v6e1_part2.json", "w") as fh:
    json.dump(R, fh, indent=1)
print("PART2_JSON:" + json.dumps(R))
