"""Comprehensive live hardware, software, and microbenchmark probe for Colab TPU v6e-1.

Run via:
    colab exec -s tpu-v6e1 -f tpu-engine/scripts/probe_v6e1.py

Designed to be fault-tolerant: every section is isolated in try/except so a single
version mismatch or unsupported API does not stop the rest of the telemetry.
Prints human-readable tables plus a single JSON summary line prefixed with `PROBE_JSON:`.
"""
from __future__ import annotations

import gc
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

RESULTS: dict = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "system": {},
    "env": {},
    "packages": {},
    "tpu": {},
    "hbm_bandwidth": [],
    "gemm": [],
    "dma": [],
    "dma_overlap": {},
    "cpu_ple_lookup": {},
    "pallas": {},
    "hf": {},
}


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n[SECTION] {title}\n{'=' * 72}", flush=True)


def run_cmd(cmd: list[str], timeout: int = 15) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "").strip()
    except Exception as exc:
        return f"<error: {exc}>"


# ---------------------------------------------------------------------------
# 1. System & Installed Software
# ---------------------------------------------------------------------------
def probe_system() -> None:
    section("1. System, RAM, Disk, Python, Packages")
    sys_info: dict = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    lscpu = run_cmd(["lscpu"])
    if lscpu and not lscpu.startswith("<error"):
        for line in lscpu.splitlines():
            for key in ("Model name:", "Architecture:", "CPU(s):", "Thread(s) per core:", "Core(s) per socket:", "NUMA node(s):"):
                if line.startswith(key):
                    sys_info[key.rstrip(":")] = line.split(":", 1)[1].strip()
    else:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("model name"):
                    sys_info["Model name"] = line.split(":", 1)[1].strip()
                    break

    free_h = run_cmd(["free", "-h"])
    meminfo = {}
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:", "HugePages_Total:", "Hugepagesize:")):
                k, v = line.split(":", 1)
                meminfo[k] = v.strip()
    sys_info["meminfo"] = meminfo
    sys_info["free_h"] = free_h

    cgroup_mem = {}
    for cg_path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        p = Path(cg_path)
        if p.exists():
            try:
                cgroup_mem[cg_path] = p.read_text().strip()
            except Exception:
                pass
    sys_info["cgroup_mem"] = cgroup_mem

    df_h = run_cmd(["df", "-h", "/", "/content", "/tmp", "/dev/shm"])
    sys_info["df_h"] = df_h

    for label, path in [("content", "/content"), ("tmp", "/tmp"), ("shm", "/dev/shm")]:
        try:
            u = shutil.disk_usage(path)
            sys_info[f"disk_{label}_gib"] = {
                "total": round(u.total / (1024**3), 2),
                "used": round(u.used / (1024**3), 2),
                "free": round(u.free / (1024**3), 2),
            }
        except Exception:
            pass

    RESULTS["system"] = sys_info
    print(f"Python: {sys_info['python']}")
    print(f"CPU: {sys_info.get('Model name', '?')} | logical={sys_info['cpu_count']} | cores={sys_info.get('Core(s) per socket', '?')} | threads/core={sys_info.get('Thread(s) per core', '?')}")
    print(f"\nfree -h:\n{free_h}")
    if cgroup_mem:
        print(f"cgroup mem: {cgroup_mem}")
    print(f"\ndf -h:\n{df_h}")

    env_prefixes = ("LIBTPU", "XLA_", "TPU_", "JAX_", "HF_", "COLAB_")
    env_info = {
        k: ("<SET>" if "TOKEN" in k or "KEY" in k or "SECRET" in k else v)
        for k, v in sorted(os.environ.items())
        if k.startswith(env_prefixes)
    }
    RESULTS["env"] = env_info
    print("\nRelevant Env Vars:")
    for k, v in env_info.items():
        print(f"  {k}={v}")

    pkg_candidates = [
        "jax", "jaxlib", "libtpu", "libtpu-nightly", "flax", "optax", "orbax-checkpoint",
        "safetensors", "transformers", "huggingface-hub", "hf-transfer", "tokenizers",
        "uv", "tokamax", "tpu-inference", "qwix", "vllm", "torch", "torch-xla",
        "numpy", "scipy", "einops", "chex", "aqt", "qax", "numba", "pallas", "tunix",
        "jaxtyping", "ml-dtypes", "accelerate", "sentencepiece", "tiktoken",
    ]
    pkgs = {}
    for name in pkg_candidates:
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = None
    # Check `uv` CLI too
    uv_cli = run_cmd(["uv", "--version"])
    pkgs["uv_cli"] = uv_cli if not uv_cli.startswith("<error") else None
    RESULTS["packages"] = pkgs
    print("\nInstalled Packages:")
    for k, v in pkgs.items():
        if v is not None:
            print(f"  {k:22s}: {v}")
    missing = [k for k, v in pkgs.items() if v is None]
    print(f"  (not installed: {', '.join(missing)})")


# ---------------------------------------------------------------------------
# 2. TPU Device Info & Memory Stats
# ---------------------------------------------------------------------------
def probe_tpu_device():
    section("2. TPU Device, HBM, Memory Spaces, Compilation Cache")
    import jax
    import jax.numpy as jnp

    devs = jax.devices()
    dev = devs[0]
    info: dict = {
        "backend": jax.default_backend(),
        "jax_version": jax.__version__,
        "num_devices": len(devs),
        "devices": [
            {
                "id": int(d.id),
                "platform": d.platform,
                "device_kind": getattr(d, "device_kind", None),
                "process_index": getattr(d, "process_index", None),
                "host_id": getattr(d, "host_id", None),
                "str": str(d),
            }
            for d in devs
        ],
    }

    try:
        ms = dev.memory_stats()
        info["memory_stats"] = {k: int(v) if isinstance(v, (int,)) else str(v) for k, v in (ms or {}).items()}
        if ms and "bytes_limit" in ms:
            info["hbm_total_gib"] = round(ms["bytes_limit"] / (1024**3), 3)
            info["hbm_used_gib"] = round(ms.get("bytes_in_use", 0) / (1024**3), 3)
    except Exception as exc:
        info["memory_stats_error"] = str(exc)

    try:
        info["memory_spaces"] = [m for m in dir(jax.memory.Space) if not m.startswith("_")]
    except Exception as exc:
        info["memory_spaces_error"] = str(exc)

    try:
        # Check memory_kind options via SingleDeviceSharding
        from jax.sharding import SingleDeviceSharding
        for mk in ("device", "pinned_host", "unpinned_host"):
            try:
                s = SingleDeviceSharding(dev, memory_kind=mk)
                arr = jax.device_put(jnp.zeros((16,), dtype=jnp.bfloat16), s)
                info[f"memory_kind_{mk}"] = f"OK ({arr.sharding.memory_kind})"
            except Exception as exc:
                info[f"memory_kind_{mk}"] = f"FAIL: {type(exc).__name__}: {str(exc)[:120]}"
    except Exception as exc:
        info["sharding_check_error"] = str(exc)

    try:
        info["jax_config_mem_fraction"] = os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION")
        cache_dir = "/tmp/tpu_xla_cache_probe"
        os.makedirs(cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        info["compilation_cache_dir"] = cache_dir
        info["compilation_cache_ok"] = True
    except Exception as exc:
        info["compilation_cache_ok"] = False
        info["compilation_cache_error"] = str(exc)

    RESULTS["tpu"] = info
    print(f"Backend: {info['backend']} | JAX: {info['jax_version']} | Devices: {len(devs)}")
    for d in info["devices"]:
        print(f"  {d}")
    if "hbm_total_gib" in info:
        print(f"HBM bytes_limit: {info['hbm_total_gib']} GiB | bytes_in_use: {info['hbm_used_gib']} GiB")
    print(f"memory_stats: {info.get('memory_stats')}")
    for mk in ("device", "pinned_host", "unpinned_host"):
        print(f"memory_kind={mk}: {info.get(f'memory_kind_{mk}')}")
    print(f"jax.memory.Space: {info.get('memory_spaces')}")
    print(f"Persistent compilation cache: {info.get('compilation_cache_ok')} ({info.get('compilation_cache_dir', '')})")
    return dev


def bench_fn(fn, args, warmup: int = 5, iters: int = 20, min_time_s: float = 0.25):
    """Run warmup + adaptive steady-state timing with block_until_ready."""
    import jax
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    # Run once to estimate duration
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    single_s = max(time.perf_counter() - t0, 1e-6)
    n = max(iters, min(200, int(min_time_s / single_s)))
    times = []
    # Also time a batch of calls for tiny kernels to reduce Python/dispatch overhead
    if single_s < 0.002:
        batch = max(10, min(200, int(0.05 / single_s)))
        repeats = 5
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(batch):
                out = fn(*args)
            jax.block_until_ready(out)
            times.append((time.perf_counter() - t0) / batch)
    else:
        for _ in range(n):
            t0 = time.perf_counter()
            out = fn(*args)
            jax.block_until_ready(out)
            times.append(time.perf_counter() - t0)
    times.sort()
    med = times[len(times) // 2]
    p10 = times[int(len(times) * 0.1)]
    return med, p10, times[0], len(times)


# ---------------------------------------------------------------------------
# 3a. HBM Streaming Bandwidth
# ---------------------------------------------------------------------------
def probe_hbm_bandwidth(dev) -> None:
    section("3a. HBM Streaming Bandwidth (GB/s)")
    import jax
    import jax.numpy as jnp

    @jax.jit
    def vec_copy(x):
        return x.copy()

    @jax.jit
    def vec_scale_add(x, y):
        return x * jnp.array(1.0001, dtype=x.dtype) + y

    @jax.jit
    def vec_add_scalar(x):
        return x + jnp.array(1.0, dtype=x.dtype)

    @jax.jit
    def rmsnorm(x, w):
        var = jnp.mean(x.astype(jnp.float32) ** 2, axis=-1, keepdims=True)
        y = x.astype(jnp.float32) * jax.lax.rsqrt(var + 1e-6)
        return (y * w.astype(jnp.float32)).astype(x.dtype)

    print(f"{'Op':20s} {'Dtype':6s} {'Buf MiB':>9s} {'Traffic GiB':>11s} {'Med ms':>9s} {'Med GB/s':>10s} {'Best GB/s':>10s}")
    rows = []
    # Keep sizes within safe margin of 32 GiB HBM
    for size_mib in (256, 512, 1024, 2048):
        n_elem = (size_mib * 1024 * 1024) // 2  # bf16
        try:
            x = jnp.ones((n_elem,), dtype=jnp.bfloat16)
            jax.block_until_ready(x)
            # copy: 1R + 1W
            med, _, best, _ = bench_fn(vec_copy, (x,), warmup=4, iters=15)
            traffic = 2 * n_elem * 2
            row = {"op": "copy", "dtype": "bf16", "buf_mib": size_mib, "traffic_bytes": traffic,
                   "med_ms": round(med * 1000, 4), "med_gbs": round(traffic / med / 1e9, 1),
                   "best_gbs": round(traffic / best / 1e9, 1)}
            rows.append(row)
            print(f"{row['op']:20s} {row['dtype']:6s} {size_mib:9d} {traffic/(1024**3):11.3f} {row['med_ms']:9.4f} {row['med_gbs']:10.1f} {row['best_gbs']:10.1f}", flush=True)

            # x + 1.0: 1R + 1W
            med, _, best, _ = bench_fn(vec_add_scalar, (x,), warmup=4, iters=15)
            row = {"op": "add_scalar", "dtype": "bf16", "buf_mib": size_mib, "traffic_bytes": traffic,
                   "med_ms": round(med * 1000, 4), "med_gbs": round(traffic / med / 1e9, 1),
                   "best_gbs": round(traffic / best / 1e9, 1)}
            rows.append(row)
            print(f"{row['op']:20s} {row['dtype']:6s} {size_mib:9d} {traffic/(1024**3):11.3f} {row['med_ms']:9.4f} {row['med_gbs']:10.1f} {row['best_gbs']:10.1f}", flush=True)

            # triad: 2R + 1W (skip 2048 MiB triad if tight? 6 GiB is fine on 32 GiB)
            y = jnp.full((n_elem,), 0.5, dtype=jnp.bfloat16)
            jax.block_until_ready(y)
            med, _, best, _ = bench_fn(vec_scale_add, (x, y), warmup=4, iters=15)
            traffic3 = 3 * n_elem * 2
            row = {"op": "scale_add_triad", "dtype": "bf16", "buf_mib": size_mib, "traffic_bytes": traffic3,
                   "med_ms": round(med * 1000, 4), "med_gbs": round(traffic3 / med / 1e9, 1),
                   "best_gbs": round(traffic3 / best / 1e9, 1)}
            rows.append(row)
            print(f"{row['op']:20s} {row['dtype']:6s} {size_mib:9d} {traffic3/(1024**3):11.3f} {row['med_ms']:9.4f} {row['med_gbs']:10.1f} {row['best_gbs']:10.1f}", flush=True)
            del y

            # RMSNorm with hidden=4096: 1R + 1W
            n_rows = n_elem // 4096
            x2d = x[: n_rows * 4096].reshape(n_rows, 4096)
            w = jnp.ones((4096,), dtype=jnp.bfloat16)
            jax.block_until_ready(w)
            med, _, best, _ = bench_fn(rmsnorm, (x2d, w), warmup=4, iters=15)
            traffic_rn = 2 * n_rows * 4096 * 2
            row = {"op": "rmsnorm_h4096", "dtype": "bf16", "buf_mib": size_mib, "traffic_bytes": traffic_rn,
                   "med_ms": round(med * 1000, 4), "med_gbs": round(traffic_rn / med / 1e9, 1),
                   "best_gbs": round(traffic_rn / best / 1e9, 1)}
            rows.append(row)
            print(f"{row['op']:20s} {row['dtype']:6s} {size_mib:9d} {traffic_rn/(1024**3):11.3f} {row['med_ms']:9.4f} {row['med_gbs']:10.1f} {row['best_gbs']:10.1f}", flush=True)
            del x, x2d, w
            gc.collect()
        except Exception as exc:
            print(f"  [ERROR] size_mib={size_mib}: {exc}", flush=True)
            rows.append({"buf_mib": size_mib, "error": str(exc)})

    RESULTS["hbm_bandwidth"] = rows


# ---------------------------------------------------------------------------
# 3b. MXU GEMM Throughput (BF16, FP8 e4m3fn, INT8)
# ---------------------------------------------------------------------------
def probe_gemm(dev) -> None:
    section("3b. MXU GEMM Throughput (BF16, FP8 e4m3fn, INT8)")
    import jax
    import jax.numpy as jnp

    shapes = [
        (4096, 4096),
        (2048, 1024),
        (4096, 14336),
    ]
    batch_sizes = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    dtypes = [
        ("bf16", jnp.bfloat16, jnp.float32, 2),
        ("fp8_e4m3fn", jnp.float8_e4m3fn, jnp.float32, 1),
        ("int8", jnp.int8, jnp.int32, 1),
    ]

    key = jax.random.PRNGKey(0)
    rows = []

    for dt_name, dt, acc_dt, bpe in dtypes:
        print(f"\n--- GEMM dtype={dt_name} (accum={acc_dt}) ---")
        print(f"{'Shape (M,K,N)':20s} {'Med ms':>9s} {'TFLOPS/TOPS':>12s} {'Eff BW GB/s':>12s}")
        for K, N in shapes:
            try:
                # Create weight once per (dt, K, N)
                k1, key = jax.random.split(key)
                if dt == jnp.int8:
                    w = jax.random.randint(k1, (K, N), -8, 8, dtype=jnp.int8)
                else:
                    w = (jax.random.normal(k1, (K, N), dtype=jnp.float32) * 0.02).astype(dt)
                jax.block_until_ready(w)

                @jax.jit
                def matmul(a, b):
                    return jax.lax.dot_general(
                        a, b,
                        dimension_numbers=(([1], [0]), ([], [])),
                        preferred_element_type=acc_dt,
                    )

                for M in batch_sizes:
                    try:
                        k2, key = jax.random.split(key)
                        if dt == jnp.int8:
                            a = jax.random.randint(k2, (M, K), -8, 8, dtype=jnp.int8)
                        else:
                            a = (jax.random.normal(k2, (M, K), dtype=jnp.float32) * 0.02).astype(dt)
                        jax.block_until_ready(a)

                        med, _, best, _ = bench_fn(matmul, (a, w), warmup=4, iters=12, min_time_s=0.12)
                        flops = 2.0 * M * K * N
                        tflops = flops / med / 1e12
                        # Bytes: read A + read B + write C (in acc_dt)
                        out_bpe = 4 if acc_dt in (jnp.float32, jnp.int32) else 2
                        nbytes = (M * K + K * N) * bpe + (M * N) * out_bpe
                        eff_gbs = nbytes / med / 1e9
                        row = {
                            "dtype": dt_name,
                            "accum": str(acc_dt),
                            "M": M, "K": K, "N": N,
                            "med_ms": round(med * 1000, 4),
                            "best_ms": round(best * 1000, 4),
                            "tflops": round(tflops, 2),
                            "best_tflops": round(flops / best / 1e12, 2),
                            "eff_bw_gbs": round(eff_gbs, 1),
                        }
                        rows.append(row)
                        print(f"({M:4d},{K:4d},{N:5d})   {row['med_ms']:9.4f} {row['tflops']:12.2f} {row['eff_bw_gbs']:12.1f}", flush=True)
                        del a
                    except Exception as exc:
                        print(f"  [ERROR] {dt_name} ({M},{K},{N}): {str(exc)[:140]}", flush=True)
                        rows.append({"dtype": dt_name, "M": M, "K": K, "N": N, "error": str(exc)[:200]})
                del w
                gc.collect()
            except Exception as exc:
                print(f"  [ERROR] {dt_name} ({K},{N}): {str(exc)[:140]}", flush=True)
                rows.append({"dtype": dt_name, "K": K, "N": N, "error": str(exc)[:200]})

    # Quick BF16 weight-only int4-style unpack+dot test for decode/small batch
    print("\n--- Simulated W4A16 (uint8 packed 2x int4 -> bf16 unpack + dot) K=4096, N=4096 ---")
    try:
        K, N = 4096, 4096
        w_packed = jax.random.randint(key, (K, N // 2), 0, 255, dtype=jnp.uint8)
        scales = jnp.ones((K // 128, N), dtype=jnp.bfloat16) * jnp.bfloat16(0.01)
        jax.block_until_ready((w_packed, scales))

        @jax.jit
        def w4a16_dot(a, wp, sc):
            lo = (wp & 0x0F).astype(jnp.int8) - 8
            hi = ((wp >> 4) & 0x0F).astype(jnp.int8) - 8
            w = jnp.stack([lo, hi], axis=-1).reshape(wp.shape[0], wp.shape[1] * 2).astype(jnp.bfloat16)
            sc_exp = jnp.repeat(sc, 128, axis=0)
            return jnp.dot(a, w * sc_exp)

        for M in (1, 8, 32, 128, 512):
            a = jnp.ones((M, K), dtype=jnp.bfloat16) * jnp.bfloat16(0.01)
            jax.block_until_ready(a)
            med, _, best, _ = bench_fn(w4a16_dot, (a, w_packed, scales), warmup=4, iters=12, min_time_s=0.12)
            # Effective weight bytes = K*N/2 + K/128*N*2
            nbytes = (M * K * 2) + (K * N // 2) + ((K // 128) * N * 2) + (M * N * 2)
            gbs = nbytes / med / 1e9
            tflops = (2.0 * M * K * N) / med / 1e12
            print(f"W4A16 ({M:3d},{K},{N})  med={med*1000:8.4f} ms  {tflops:7.2f} TFLOPS  effBW={gbs:8.1f} GB/s", flush=True)
            rows.append({"dtype": "w4a16_sim", "M": M, "K": K, "N": N, "med_ms": round(med * 1000, 4), "tflops": round(tflops, 2), "eff_bw_gbs": round(gbs, 1)})
    except Exception as exc:
        print(f"  [ERROR] W4A16 sim: {exc}", flush=True)

    RESULTS["gemm"] = rows


# ---------------------------------------------------------------------------
# 3c. Host RAM <-> TPU HBM DMA Bandwidth, Latency & Async Overlap
# ---------------------------------------------------------------------------
def probe_dma(dev) -> None:
    section("3c. Host RAM <-> TPU HBM DMA Bandwidth, Latency & Overlap")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import SingleDeviceSharding

    tpu_sharding = SingleDeviceSharding(dev, memory_kind="device")
    pinned_sharding = None
    try:
        pinned_sharding = SingleDeviceSharding(dev, memory_kind="pinned_host")
        test = jax.device_put(np.zeros((16,), dtype=np.float32), pinned_sharding)
        jax.block_until_ready(test)
        print("pinned_host sharding: AVAILABLE")
    except Exception as exc:
        print(f"pinned_host sharding: UNAVAILABLE ({exc})")
        pinned_sharding = None

    sizes_bytes = [
        ("16 KB", 16 * 1024),
        ("256 KB", 256 * 1024),
        ("4 MB", 4 * 1024 * 1024),
        ("16 MB", 16 * 1024 * 1024),
        ("64 MB", 64 * 1024 * 1024),
        ("256 MB", 256 * 1024 * 1024),
    ]

    dma_rows = []
    print(f"\n{'Size':8s} {'Path':26s} {'Med ms':>9s} {'p10 ms':>9s} {'Med GB/s':>10s} {'Best GB/s':>10s}")
    for label, nbytes in sizes_bytes:
        n_u8 = nbytes
        host_np = np.random.randint(0, 127, size=(n_u8,), dtype=np.uint8)
        iters = 30 if nbytes <= 4 * 1024 * 1024 else (15 if nbytes <= 64 * 1024 * 1024 else 8)

        # 1. Pageable NumPy -> TPU HBM
        try:
            def h2d_np():
                return jax.device_put(host_np, tpu_sharding)
            med, p10, best, _ = bench_fn(h2d_np, (), warmup=3, iters=iters, min_time_s=0.15)
            row = {"size": label, "bytes": nbytes, "path": "numpy_h2d_device_put",
                   "med_ms": round(med * 1000, 4), "p10_ms": round(p10 * 1000, 4),
                   "med_gbs": round(nbytes / med / 1e9, 2), "best_gbs": round(nbytes / best / 1e9, 2)}
            dma_rows.append(row)
            print(f"{label:8s} {row['path']:26s} {row['med_ms']:9.4f} {row['p10_ms']:9.4f} {row['med_gbs']:10.2f} {row['best_gbs']:10.2f}", flush=True)
        except Exception as exc:
            print(f"{label:8s} numpy_h2d ERROR: {exc}", flush=True)

        # 2. Pinned Host -> TPU HBM (via device_put)
        if pinned_sharding is not None:
            try:
                pinned_arr = jax.device_put(host_np, pinned_sharding)
                jax.block_until_ready(pinned_arr)

                def h2d_pinned():
                    return jax.device_put(pinned_arr, tpu_sharding)
                med, p10, best, _ = bench_fn(h2d_pinned, (), warmup=3, iters=iters, min_time_s=0.15)
                row = {"size": label, "bytes": nbytes, "path": "pinned_h2d_device_put",
                       "med_ms": round(med * 1000, 4), "p10_ms": round(p10 * 1000, 4),
                       "med_gbs": round(nbytes / med / 1e9, 2), "best_gbs": round(nbytes / best / 1e9, 2)}
                dma_rows.append(row)
                print(f"{label:8s} {row['path']:26s} {row['med_ms']:9.4f} {row['p10_ms']:9.4f} {row['med_gbs']:10.2f} {row['best_gbs']:10.2f}", flush=True)

                # 3. Pinned Host -> TPU HBM (via JIT copy)
                @jax.jit(out_shardings=tpu_sharding)
                def jit_h2d(x):
                    return x
                try:
                    med, p10, best, _ = bench_fn(jit_h2d, (pinned_arr,), warmup=3, iters=iters, min_time_s=0.15)
                    row = {"size": label, "bytes": nbytes, "path": "pinned_h2d_jit_copy",
                           "med_ms": round(med * 1000, 4), "p10_ms": round(p10 * 1000, 4),
                           "med_gbs": round(nbytes / med / 1e9, 2), "best_gbs": round(nbytes / best / 1e9, 2)}
                    dma_rows.append(row)
                    print(f"{label:8s} {row['path']:26s} {row['med_ms']:9.4f} {row['p10_ms']:9.4f} {row['med_gbs']:10.2f} {row['best_gbs']:10.2f}", flush=True)
                except Exception as exc:
                    print(f"{label:8s} pinned_h2d_jit_copy ERROR: {str(exc)[:120]}", flush=True)

                # 4. TPU HBM -> Pinned Host (D2H)
                dev_arr = jax.device_put(host_np, tpu_sharding)
                jax.block_until_ready(dev_arr)
                def d2h_pinned():
                    return jax.device_put(dev_arr, pinned_sharding)
                med, p10, best, _ = bench_fn(d2h_pinned, (), warmup=3, iters=iters, min_time_s=0.15)
                row = {"size": label, "bytes": nbytes, "path": "pinned_d2h_device_put",
                       "med_ms": round(med * 1000, 4), "p10_ms": round(p10 * 1000, 4),
                       "med_gbs": round(nbytes / med / 1e9, 2), "best_gbs": round(nbytes / best / 1e9, 2)}
                dma_rows.append(row)
                print(f"{label:8s} {row['path']:26s} {row['med_ms']:9.4f} {row['p10_ms']:9.4f} {row['med_gbs']:10.2f} {row['best_gbs']:10.2f}", flush=True)
                del pinned_arr, dev_arr
            except Exception as exc:
                print(f"{label:8s} pinned DMA ERROR: {exc}", flush=True)

        # 5. TPU HBM -> NumPy (jax.device_get)
        try:
            dev_arr = jax.device_put(host_np, tpu_sharding)
            jax.block_until_ready(dev_arr)
            def d2h_get():
                return jax.device_get(dev_arr)
            med, p10, best, _ = bench_fn(d2h_get, (), warmup=2, iters=max(4, iters // 2), min_time_s=0.15)
            row = {"size": label, "bytes": nbytes, "path": "device_get_to_numpy",
                   "med_ms": round(med * 1000, 4), "p10_ms": round(p10 * 1000, 4),
                   "med_gbs": round(nbytes / med / 1e9, 2), "best_gbs": round(nbytes / best / 1e9, 2)}
            dma_rows.append(row)
            print(f"{label:8s} {row['path']:26s} {row['med_ms']:9.4f} {row['p10_ms']:9.4f} {row['med_gbs']:10.2f} {row['best_gbs']:10.2f}", flush=True)
            del dev_arr
        except Exception as exc:
            print(f"{label:8s} device_get ERROR: {exc}", flush=True)
        del host_np
        gc.collect()

    RESULTS["dma"] = dma_rows

    # Async overlapped DMA test (16 MB and 64 MB pinned -> HBM concurrent with BF16 GEMM)
    print("\n--- Async Overlapped DMA Test (pinned H2D vs BF16 GEMM) ---")
    overlap_res = {}
    if pinned_sharding is not None:
        @jax.jit
        def heavy_gemm(a, b):
            # Repeat 4x to keep TPU busy cleanly
            c = a
            for _ in range(4):
                c = jnp.dot(c, b, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            return c

        a = jnp.ones((1024, 4096), dtype=jnp.bfloat16) * jnp.bfloat16(0.01)
        b = jnp.ones((4096, 4096), dtype=jnp.bfloat16) * jnp.bfloat16(0.01)
        jax.block_until_ready(heavy_gemm(a, b))

        for mb in (16, 64):
            try:
                nbytes = mb * 1024 * 1024
                src_list = [
                    jax.device_put(np.full((nbytes,), i, dtype=np.uint8), pinned_sharding)
                    for i in range(8)
                ]
                jax.block_until_ready(src_list)
                # Warmup DMA
                jax.block_until_ready(jax.device_put(src_list[0], tpu_sharding))

                # 1. Baseline compute-only (8 calls)
                t0 = time.perf_counter()
                out = None
                for _ in range(8):
                    out = heavy_gemm(a, b)
                jax.block_until_ready(out)
                t_compute = time.perf_counter() - t0

                # 2. Baseline DMA-only (8 transfers)
                t0 = time.perf_counter()
                outs_d = []
                for s in src_list:
                    outs_d.append(jax.device_put(s, tpu_sharding))
                jax.block_until_ready(outs_d)
                t_dma = time.perf_counter() - t0
                del outs_d

                # 3. Concurrent: background thread DMA + main thread GEMM
                dma_err = []
                dma_done = [None]
                def dma_worker():
                    try:
                        res = []
                        for s in src_list:
                            res.append(jax.device_put(s, tpu_sharding))
                        jax.block_until_ready(res)
                        dma_done[0] = len(res)
                    except Exception as e:
                        dma_err.append(str(e))

                t0 = time.perf_counter()
                th = threading.Thread(target=dma_worker)
                th.start()
                out = None
                for _ in range(8):
                    out = heavy_gemm(a, b)
                jax.block_until_ready(out)
                th.join()
                t_both = time.perf_counter() - t0

                serial_sum = t_compute + t_dma
                ideal_max = max(t_compute, t_dma)
                overlap_ratio = (serial_sum - t_both) / max(min(t_compute, t_dma), 1e-9)
                overlap_res[f"{mb}MB_thread"] = {
                    "t_compute_ms": round(t_compute * 1000, 2),
                    "t_dma_ms": round(t_dma * 1000, 2),
                    "t_both_ms": round(t_both * 1000, 2),
                    "serial_sum_ms": round(serial_sum * 1000, 2),
                    "ideal_max_ms": round(ideal_max * 1000, 2),
                    "overlap_ratio": round(overlap_ratio, 3),
                    "dma_gb_s_standalone": round((8 * nbytes) / t_dma / 1e9, 2),
                    "error": dma_err[0] if dma_err else None,
                }
                print(
                    f"  {mb}MB x8 (thread): compute={t_compute*1000:.2f}ms | dma={t_dma*1000:.2f}ms ({(8*nbytes)/t_dma/1e9:.2f} GB/s) | "
                    f"both={t_both*1000:.2f}ms | sum={serial_sum*1000:.2f}ms | overlap={overlap_ratio*100:.1f}%",
                    flush=True,
                )
                del src_list
                gc.collect()
            except Exception as exc:
                print(f"  [ERROR] overlap {mb}MB: {exc}", flush=True)
                overlap_res[f"{mb}MB_thread"] = {"error": str(exc)}

        # Also test inside-JIT host-to-device copy overlap with GEMM
        try:
            nbytes = 64 * 1024 * 1024
            src_pinned = jax.device_put(np.zeros((nbytes,), dtype=np.uint8), pinned_sharding)
            jax.block_until_ready(src_pinned)

            @jax.jit(out_shardings=(tpu_sharding, tpu_sharding))
            def jit_overlap(x_host, a_in, b_in):
                x_dev = jax.device_put(x_host, tpu_sharding)
                c = a_in
                for _ in range(4):
                    c = jnp.dot(c, b_in, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                return x_dev, c

            med_o, _, _, _ = bench_fn(jit_overlap, (src_pinned, a, b), warmup=3, iters=10)
            # Single compute & single dma
            med_c, _, _, _ = bench_fn(heavy_gemm, (a, b), warmup=3, iters=10)
            @jax.jit(out_shardings=tpu_sharding)
            def only_copy(xh):
                return xh
            med_d, _, _, _ = bench_fn(only_copy, (src_pinned,), warmup=3, iters=10)
            ov = (med_c + med_d - med_o) / max(min(med_c, med_d), 1e-9)
            overlap_res["64MB_inside_jit"] = {
                "t_compute_ms": round(med_c * 1000, 2),
                "t_dma_ms": round(med_d * 1000, 2),
                "t_both_ms": round(med_o * 1000, 2),
                "overlap_ratio": round(ov, 3),
            }
            print(f"  64MB x1 (inside-JIT): compute={med_c*1000:.2f}ms | dma={med_d*1000:.2f}ms | both={med_o*1000:.2f}ms | overlap={ov*100:.1f}%", flush=True)
            del src_pinned
        except Exception as exc:
            print(f"  [INFO] inside-JIT H2D overlap test failed: {str(exc)[:180]}", flush=True)
            overlap_res["64MB_inside_jit"] = {"error": str(exc)[:200]}
    RESULTS["dma_overlap"] = overlap_res

    # CPU-side PLE lookup microbenchmark (1 GiB simulated embedding table in RAM)
    try:
        table = np.random.randint(-127, 127, size=(65536, 4096), dtype=np.int8)  # 256 MiB
        idx = np.random.randint(0, 65536, size=(8,), dtype=np.int32)
        t0 = time.perf_counter()
        for _ in range(500):
            sl = table[idx].astype(np.float16)  # ~64 KB
        t_cpu = (time.perf_counter() - t0) / 500
        # Include transfer to TPU
        t0 = time.perf_counter()
        for _ in range(200):
            sl = table[idx].astype(np.float16)
            out = jax.device_put(sl, tpu_sharding)
        jax.block_until_ready(out)
        t_e2e = (time.perf_counter() - t0) / 200
        RESULTS["cpu_ple_lookup"] = {
            "table_shape": list(table.shape),
            "lookup_rows": 8,
            "payload_kb": round(sl.nbytes / 1024, 2),
            "cpu_gather_us": round(t_cpu * 1e6, 1),
            "cpu_gather_plus_h2d_us": round(t_e2e * 1e6, 1),
        }
        print(f"\nCPU PLE lookup (8 rows x 4096 int8->fp16 = {sl.nbytes/1024:.1f} KB): gather={t_cpu*1e6:.1f} us | gather+H2D={t_e2e*1e6:.1f} us")
        del table
    except Exception as exc:
        print(f"CPU PLE lookup error: {exc}")


# ---------------------------------------------------------------------------
# 3d. Pallas / Mosaic TPU Capability Probe
# ---------------------------------------------------------------------------
def probe_pallas(dev) -> None:
    section("3d. Pallas / Mosaic TPU Capability Probe")
    import jax
    import jax.numpy as jnp

    pinfo: dict = {}
    try:
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        pinfo["import_ok"] = True
        pinfo["memory_spaces"] = [m.name for m in pltpu.MemorySpace] if hasattr(pltpu, "MemorySpace") else None
        key_apis = [
            "PrefetchScalarGridSpec", "BlockSpec", "async_copy", "make_async_copy",
            "async_remote_copy", "run_scoped", "emit_pipeline", "get_tpu_info",
            "with_memory_space_constraint", "CompilerParams", "MosaicCompilerParams",
            "SemaphoreType", "ANY", "HBM", "VMEM", "SMEM", "HOST", "CMEM",
            "bitcast", "roll", "load", "store", "dot_general", "prng_seed",
            "unpack_elementwise", "CoreType",
        ]
        pinfo["pltpu_apis"] = {k: hasattr(pltpu, k) for k in key_apis}
        pinfo["pl_HOST"] = hasattr(pl, "HOST")
        pinfo["jax_lax_ragged_dot"] = hasattr(jax.lax, "ragged_dot")
        pinfo["compute_on"] = hasattr(jax.experimental, "compute_on")
        if hasattr(pltpu, "CoreType"):
            pinfo["core_types"] = [c.name for c in pltpu.CoreType]
        if hasattr(pltpu, "get_tpu_info"):
            try:
                ti = pltpu.get_tpu_info()
                pinfo["tpu_info"] = str(ti)
            except Exception as exc:
                pinfo["tpu_info_error"] = str(exc)

        print(f"pltpu.MemorySpace: {pinfo['memory_spaces']}")
        print(f"pl.HOST={pinfo['pl_HOST']} | jax.lax.ragged_dot={pinfo['jax_lax_ragged_dot']} | compute_on={pinfo['compute_on']} | CoreType={pinfo.get('core_types')}")
        print(f"pltpu.get_tpu_info(): {pinfo.get('tpu_info', pinfo.get('tpu_info_error'))}")
        present = [k for k, v in pinfo["pltpu_apis"].items() if v]
        absent = [k for k, v in pinfo["pltpu_apis"].items() if not v]
        print(f"pltpu APIs present: {', '.join(present)}")
        print(f"pltpu APIs absent : {', '.join(absent)}")

        # Probe pallas.ops.tpu modules
        ops_found = {}
        try:
            import jax.experimental.pallas.ops.tpu as ops_tpu
            import pkgutil
            ops_found["dir"] = sorted(m.name for m in pkgutil.iter_modules(ops_tpu.__path__))
        except Exception as exc:
            ops_found["dir_error"] = str(exc)
        for sub in (
            "megablox",
            "megablox.gmm",
            "ragged_paged_attention",
            "ragged_paged_attention_v3",
            "paged_attention",
            "flash_attention",
            "splash_attention",
            "grouped_matmul",
            "matmul",
            "interpret",
        ):
            try:
                mod = importlib.import_module(f"jax.experimental.pallas.ops.tpu.{sub}")
                ops_found[sub] = [x for x in dir(mod) if not x.startswith("_")][:12]
            except Exception as exc:
                ops_found[sub] = f"MISSING ({type(exc).__name__})"
        pinfo["ops_tpu"] = ops_found
        print(f"pallas.ops.tpu modules: {ops_found.get('dir')}")
        for k, v in ops_found.items():
            if k != "dir":
                print(f"  ops.tpu.{k}: {v}")

        # Test 1: Simple Pallas vector add kernel
        try:
            def add_kernel(x_ref, y_ref, o_ref):
                o_ref[...] = x_ref[...] + y_ref[...]

            @jax.jit
            def pallas_add(x, y):
                return pl.pallas_call(
                    add_kernel,
                    out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
                    grid=(x.shape[0] // 128,),
                    in_specs=[pl.BlockSpec((128, 128), lambda i: (i, 0)),
                              pl.BlockSpec((128, 128), lambda i: (i, 0))],
                    out_specs=pl.BlockSpec((128, 128), lambda i: (i, 0)),
                )(x, y)

            x = jnp.ones((1024, 128), dtype=jnp.bfloat16)
            y = jnp.full((1024, 128), 2.0, dtype=jnp.bfloat16)
            z = pallas_add(x, y)
            jax.block_until_ready(z)
            ok = bool(jnp.allclose(z, 3.0))
            pinfo["test_vec_add"] = f"PASS (allclose={ok})"
            print(f"Pallas test_vec_add: {pinfo['test_vec_add']}")
        except Exception as exc:
            pinfo["test_vec_add"] = f"FAIL: {exc}"
            print(f"Pallas test_vec_add: {pinfo['test_vec_add']}")

        # Test 2: Simple Pallas tiled BF16 matmul (512x512x512)
        try:
            def mm_kernel(x_ref, y_ref, o_ref):
                @pl.when(pl.program_id(2) == 0)
                def _zero():
                    o_ref[...] = jnp.zeros_like(o_ref)
                o_ref[...] += jnp.dot(x_ref[...], y_ref[...], preferred_element_type=jnp.float32)

            @jax.jit
            def pallas_mm(x, y):
                bm, bn, bk = 128, 128, 128
                return pl.pallas_call(
                    mm_kernel,
                    out_shape=jax.ShapeDtypeStruct((x.shape[0], y.shape[1]), jnp.float32),
                    grid=(x.shape[0] // bm, y.shape[1] // bn, x.shape[1] // bk),
                    in_specs=[
                        pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
                        pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
                    ],
                    out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
                    compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
                )(x, y)

            a = jnp.ones((512, 512), dtype=jnp.bfloat16) * jnp.bfloat16(0.5)
            b = jnp.ones((512, 512), dtype=jnp.bfloat16) * jnp.bfloat16(0.5)
            c = pallas_mm(a, b)
            jax.block_until_ready(c)
            ref = jnp.dot(a, b, preferred_element_type=jnp.float32)
            max_err = float(jnp.max(jnp.abs(c - ref)))
            pinfo["test_tiled_mm"] = f"PASS (max_err={max_err:.6f})"
            print(f"Pallas test_tiled_mm: {pinfo['test_tiled_mm']}")
        except Exception as exc:
            pinfo["test_tiled_mm"] = f"FAIL: {exc}"
            print(f"Pallas test_tiled_mm: {pinfo['test_tiled_mm']}")

        # Test 3: Probe async_copy from MemorySpace.HOST -> VMEM
        try:
            if hasattr(pltpu, "MemorySpace") and hasattr(pltpu.MemorySpace, "HOST"):
                from jax.sharding import SingleDeviceSharding
                pinned = SingleDeviceSharding(dev, memory_kind="pinned_host")
                xh = jax.device_put(jnp.ones((128, 128), dtype=jnp.bfloat16), pinned)
                jax.block_until_ready(xh)

                def host_copy_kernel(x_h_ref, o_ref):
                    def body(vmem_ref, sem):
                        cp = pltpu.make_async_copy(x_h_ref, vmem_ref, sem)
                        cp.start()
                        cp.wait()
                        o_ref[...] = vmem_ref[...]
                    pl.run_scoped(
                        body,
                        pltpu.VMEM((128, 128), jnp.bfloat16),
                        pltpu.SemaphoreType.DMA,
                    )

                @jax.jit
                def test_host_dma(x):
                    return pl.pallas_call(
                        host_copy_kernel,
                        out_shape=jax.ShapeDtypeStruct((128, 128), jnp.bfloat16),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.MemorySpace.HOST)],
                        out_specs=pl.BlockSpec((128, 128), lambda: (0, 0)),
                    )(x)

                res = test_host_dma(xh)
                jax.block_until_ready(res)
                pinfo["test_host_async_copy"] = f"PASS (allclose={bool(jnp.allclose(res, 1.0))})"
            else:
                pinfo["test_host_async_copy"] = "SKIP (MemorySpace.HOST not present)"
            print(f"Pallas test_host_async_copy: {pinfo['test_host_async_copy']}")
        except Exception as exc:
            pinfo["test_host_async_copy"] = f"FAIL: {str(exc)[:240]}"
            print(f"Pallas test_host_async_copy: {pinfo['test_host_async_copy']}")

    except Exception as exc:
        pinfo["import_ok"] = False
        pinfo["error"] = str(exc)
        print(f"Pallas import error: {exc}")

    RESULTS["pallas"] = pinfo


# ---------------------------------------------------------------------------
# 3e. HuggingFace Hub Network Speed & Target Repo Metadata Check
# ---------------------------------------------------------------------------
def probe_hf() -> None:
    section("3e. HuggingFace Hub Network Speed & Target Repo Metadata")
    import urllib.request

    hf_info: dict = {
        "hf_token_set": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
        "hf_hub_enable_hf_transfer": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER"),
    }

    repos = [
        "Qwen/Qwen4-35B-A3B-FP8",
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        "meta-models/Muse-Glimmer-1.5-30B-INT4",
    ]
    repo_reports = {}
    sample_url = None
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        for repo in repos:
            try:
                info = api.model_info(repo, files_metadata=True)
                sibs = info.siblings or []
                total_bytes = sum((s.size or 0) for s in sibs)
                safetensors = [s for s in sibs if s.rfilename.endswith(".safetensors")]
                repo_reports[repo] = {
                    "accessible": True,
                    "gated": bool(getattr(info, "gated", False)),
                    "private": bool(getattr(info, "private", False)),
                    "num_files": len(sibs),
                    "num_safetensors": len(safetensors),
                    "total_gb": round(total_bytes / 1e9, 2),
                    "total_gib": round(total_bytes / (1024**3), 2),
                }
                if sample_url is None and not getattr(info, "gated", False) and safetensors:
                    big = max(safetensors, key=lambda s: s.size or 0)
                    if (big.size or 0) >= 256 * 1024 * 1024:
                        sample_url = f"https://huggingface.co/{repo}/resolve/main/{big.rfilename}"
                print(f"  {repo}: accessible | gated={repo_reports[repo]['gated']} | shards={len(safetensors)} | total={repo_reports[repo]['total_gib']} GiB")
            except Exception as exc:
                repo_reports[repo] = {"accessible": False, "error": str(exc)[:200]}
                print(f"  {repo}: ERROR {str(exc)[:180]}")
    except Exception as exc:
        hf_info["api_error"] = str(exc)
        print(f"  HfApi error: {exc}")
    hf_info["repos"] = repo_reports

    # Speed test: HTTP Range GET of 256 MiB (falls back to 64 MiB if slow)
    if sample_url:
        tmp_path = Path("/content/.hf_speedtest.bin")
        try:
            target_bytes = 256 * 1024 * 1024
            req = urllib.request.Request(sample_url, headers={"Range": f"bytes=0-{target_bytes - 1}", "User-Agent": "tpu-probe/1.0"})
            t0 = time.perf_counter()
            read_bytes = 0
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as f:
                while read_bytes < target_bytes:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    read_bytes += len(chunk)
                    # Cap test at 25s if network is slow
                    if time.perf_counter() - t0 > 25:
                        break
            dt = time.perf_counter() - t0
            mb_s = (read_bytes / 1e6) / max(dt, 1e-6)
            hf_info["download_speedtest"] = {
                "url": sample_url,
                "bytes": read_bytes,
                "seconds": round(dt, 2),
                "mb_per_s": round(mb_s, 1),
                "mib_per_s": round((read_bytes / (1024**2)) / max(dt, 1e-6), 1),
                "gbps": round((read_bytes * 8) / max(dt, 1e-6) / 1e9, 2),
            }
            print(f"\nHF download speedtest ({sample_url}): {read_bytes/(1024**2):.1f} MiB in {dt:.2f}s -> {mb_s:.1f} MB/s ({hf_info['download_speedtest']['gbps']} Gbps)")
        except Exception as exc:
            hf_info["download_speedtest_error"] = str(exc)
            print(f"HF speedtest error: {exc}")
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    else:
        hf_info["download_speedtest"] = "skipped (no accessible large safetensors shard)"
        print("HF speedtest skipped (no accessible large shard found).")

    RESULTS["hf"] = hf_info


def main() -> None:
    probe_system()
    dev = probe_tpu_device()
    probe_hbm_bandwidth(dev)
    probe_gemm(dev)
    probe_dma(dev)
    probe_pallas(dev)
    probe_hf()
    out_path = Path("/content/probe_v6e1_results.json")
    out_path.write_text(json.dumps(RESULTS, indent=2))
    print(f"\nSaved JSON telemetry to {out_path}")
    print("PROBE_JSON:" + json.dumps(RESULTS))


if __name__ == "__main__":
    main()
