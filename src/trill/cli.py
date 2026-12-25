"""TrillEngine CLI (`trill`): doctor | hardware | auto | serve | bench | convert | train | hunt."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from trill import __version__
from trill.config import (
    TPU_V6E_BF16_TFLOPS,
    TPU_V6E_HBM_BW_GBS,
    TPU_V6E_HBM_GIB,
    TPU_V6E_INT8_TOPS,
    TPU_V6E_RIDGE_BF16,
    TPU_V6E_RIDGE_INT8,
    TPU_V6E_USABLE_GIB,
    CapacityRow,
    EngineConfig,
    QuantConfig,
    SpecDecodeConfig,
    TierConfig,
    configure_tpu_env,
    estimate_tpu_v6e_capacity,
)


# ---------------------------------------------------------------------------
# `trill doctor` — Google Colab TPU v6e-1 Preflight Diagnostic
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    value: str
    detail: str = ""


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", ver)
    return tuple(int(n) for n in nums[:3]) if nums else (0,)


def _get_pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _get_host_ram_bytes() -> tuple[int | None, int | None]:
    """Return `(total_host_ram_bytes, cgroup_limit_bytes)`."""
    host_total: int | None = None
    cgroup_limit: int | None = None

    # Linux /proc/meminfo
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    host_total = kb * 1024
                    break
        except Exception:
            pass

    # cgroup v2 or v1 memory cap
    for cg_path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        if cg_path.exists():
            try:
                raw = cg_path.read_text(encoding="utf-8").strip()
                if raw and raw != "max":
                    val = int(raw)
                    # Ignore sentinel "unlimited" values (e.g. 2^63-1)
                    if val < (1 << 50):
                        cgroup_limit = val
                        break
            except Exception:
                pass

    # Cross-platform fallback via ctypes / psutil if needed
    if host_total is None:
        try:
            if sys.platform == "win32":
                import ctypes

                class _MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = _MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    host_total = int(stat.ullTotalPhys)
            else:
                page = os.sysconf("SC_PAGE_SIZE")
                pages = os.sysconf("SC_PHYS_PAGES")
                host_total = int(page * pages)
        except Exception:
            pass

    return host_total, cgroup_limit


def run_doctor_checks() -> list[CheckResult]:
    """Run all preflight diagnostics for Google Colab TPU v6e-1."""
    results: list[CheckResult] = []

    # 1. Python
    py_ver = platform.python_version()
    py_ok = sys.version_info >= (3, 10)
    results.append(
        CheckResult(
            name="Python",
            status="PASS" if py_ok else "FAIL",
            value=py_ver,
            detail=">=3.10 required" if not py_ok else platform.platform(),
        )
    )

    # 2. Environment flags (check before importing jax)
    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", "")
    results.append(
        CheckResult(
            name="JAX_COMPILATION_CACHE_DIR",
            status="PASS" if cache_dir else "WARN",
            value=cache_dir or "(unset)",
            detail="Recommended: /content/xla_cache for persistent XLA cache",
        )
    )
    if "XLA_PYTHON_CLIENT_MEM_FRACTION" in os.environ:
        results.append(
            CheckResult(
                name="GPU_MEM_FRACTION_GUARD",
                status="WARN",
                value=os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"],
                detail="GPU-only flag set; TrillEngine uses TPU_PREMAPPED_BUFFER_SIZE instead",
            )
        )

    # 3. JAX & libtpu
    jax_ver = _get_pkg_version("jax")
    libtpu_ver = _get_pkg_version("libtpu") or _get_pkg_version("libtpu-nightly")
    results.append(
        CheckResult(
            name="JAX",
            status="PASS" if jax_ver else "FAIL",
            value=jax_ver or "not installed",
            detail="pip install jax[tpu]",
        )
    )
    if libtpu_ver:
        vt = _parse_version_tuple(libtpu_ver)
        ok_libtpu = vt >= (0, 0, 50)
        results.append(
            CheckResult(
                name="libtpu",
                status="PASS" if ok_libtpu else "WARN",
                value=libtpu_ver,
                detail=">=0.0.50 recommended for TPU v6e-1 Trillium",
            )
        )
    else:
        results.append(
            CheckResult(
                name="libtpu",
                status="WARN",
                value="not installed",
                detail="Expected >=0.0.50 on Colab TPU v6e-1",
            )
        )

    # 4. jax.devices() + HBM + Pallas TPU
    if jax_ver:
        try:
            import jax

            devices = jax.devices()
            backend = jax.default_backend()
            kinds = ", ".join(sorted({getattr(d, "device_kind", str(d)) for d in devices}))
            is_tpu = backend == "tpu"
            is_v6e = "v6" in kinds.lower() or "trillium" in kinds.lower()
            if is_tpu and is_v6e:
                dev_status = "PASS"
                dev_detail = f"{len(devices)} TPU chip(s)"
            elif is_tpu:
                dev_status = "WARN"
                dev_detail = f"{len(devices)} TPU chip(s), non-v6e target"
            else:
                dev_status = "WARN"
                dev_detail = f"Running on {backend} backend (not TPU v6e-1)"
            results.append(
                CheckResult(
                    name="jax.devices()",
                    status=dev_status,
                    value=f"{backend}: {kinds}",
                    detail=dev_detail,
                )
            )

            # HBM stats
            if devices:
                mstats = None
                try:
                    mstats = devices[0].memory_stats()
                except Exception:
                    mstats = None
                if isinstance(mstats, dict) and mstats.get("bytes_limit"):
                    limit_gib = mstats["bytes_limit"] / (1024**3)
                    used_gib = mstats.get("bytes_in_use", 0) / (1024**3)
                    hbm_status = "PASS" if limit_gib >= 30.0 else "WARN"
                    results.append(
                        CheckResult(
                            name="Usable HBM",
                            status=hbm_status,
                            value=f"{limit_gib:.2f} GiB (used {used_gib:.2f} GiB)",
                            detail="Expected ~31.25 GiB on TPU v6e-1",
                        )
                    )
                else:
                    results.append(
                        CheckResult(
                            name="Usable HBM",
                            status="WARN",
                            value="unavailable",
                            detail="memory_stats() not exposed on current backend",
                        )
                    )

            # Pallas TPU availability
            try:
                from jax.experimental.pallas import tpu as pltpu  # type: ignore

                has_host = hasattr(getattr(pltpu, "MemorySpace", None), "HOST")
                has_vmem = hasattr(getattr(pltpu, "MemorySpace", None), "VMEM")
                results.append(
                    CheckResult(
                        name="Pallas TPU",
                        status="PASS" if (has_vmem and is_tpu) else "WARN",
                        value=f"available (VMEM={has_vmem}, HOST={has_host})",
                        detail="Mosaic TPU kernel path",
                    )
                )
            except Exception as exc:
                results.append(
                    CheckResult(
                        name="Pallas TPU",
                        status="WARN",
                        value="unavailable",
                        detail=str(exc)[:120],
                    )
                )
        except Exception as exc:
            results.append(
                CheckResult(
                    name="jax.devices()",
                    status="FAIL",
                    value="error",
                    detail=str(exc)[:160],
                )
            )

    # 5. Host RAM vs cgroup memory.max
    host_total, cg_limit = _get_host_ram_bytes()
    if host_total is not None:
        host_gib = host_total / (1024**3)
        if cg_limit is not None:
            cg_gib = cg_limit / (1024**3)
            eff_gib = min(host_gib, cg_gib)
            ram_status = "PASS" if eff_gib >= 32.0 else "WARN"
            val = f"{host_gib:.1f} GiB host / {cg_gib:.1f} GiB cgroup cap"
        else:
            ram_status = "PASS" if host_gib >= 32.0 else "WARN"
            val = f"{host_gib:.1f} GiB (no cgroup cap)"
        results.append(
            CheckResult(
                name="Host RAM / cgroup",
                status=ram_status,
                value=val,
                detail="Qwen4 PLE host table needs ~19.1 GiB FP8; Mistral 5 needs ~44.6 GiB",
            )
        )
    else:
        results.append(
            CheckResult(
                name="Host RAM / cgroup",
                status="WARN",
                value="unknown",
                detail="Could not query system RAM",
            )
        )

    # 6. Disk space (/content on Colab, else cwd)
    disk_target = Path("/content") if Path("/content").exists() else Path.cwd()
    try:
        du = shutil.disk_usage(disk_target)
        free_gib = du.free / (1024**3)
        total_gib = du.total / (1024**3)
        disk_status = "PASS" if free_gib >= 40.0 else "WARN"
        results.append(
            CheckResult(
                name=f"Disk ({disk_target})",
                status=disk_status,
                value=f"{free_gib:.1f} GiB free / {total_gib:.1f} GiB total",
                detail="Recommended >=60 GiB free for model weights + XLA cache",
            )
        )
    except Exception as exc:
        results.append(
            CheckResult(
                name=f"Disk ({disk_target})",
                status="WARN",
                value="error",
                detail=str(exc)[:120],
            )
        )

    return results


def format_doctor_table(results: Sequence[CheckResult]) -> str:
    w_name = max((len(r.name) for r in results), default=10)
    w_val = max((len(r.value) for r in results), default=10)
    lines = [
        f"TrillEngine v{__version__} — Preflight Doctor (TPU v6e-1)",
        f"{'CHECK':<{w_name}}  {'STATUS':<6}  {'VALUE':<{w_val}}  DETAIL",
        "-" * (w_name + w_val + 22),
    ]
    for r in results:
        lines.append(f"{r.name:<{w_name}}  [{r.status:<4}]  {r.value:<{w_val}}  {r.detail}")
    n_pass = sum(1 for r in results if r.status == "PASS")
    n_warn = sum(1 for r in results if r.status == "WARN")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    lines.append("-" * (w_name + w_val + 22))
    lines.append(f"Summary: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL")
    return "\n".join(lines)


def format_capacity_table(rows: Sequence[CapacityRow]) -> str:
    if not rows:
        return ""
    params_b = rows[0].params_b
    w_mode = max(len(r.mode) for r in rows)
    lines = [
        "",
        (
            f"TPU v6e-1 Roofline: {TPU_V6E_HBM_GIB:.2f} GiB HBM ({TPU_V6E_USABLE_GIB:.1f} GiB usable) | "
            f"{TPU_V6E_BF16_TFLOPS:.0f} TF BF16 (ridge {TPU_V6E_RIDGE_BF16:.0f}) | "
            f"{TPU_V6E_INT8_TOPS:.0f} TOPS INT8 (ridge {TPU_V6E_RIDGE_INT8:.0f}) | "
            f"{TPU_V6E_HBM_BW_GBS:.0f} GB/s HBM2e"
        ),
        f"Training & Inference Capacity Plan (~{params_b:g}B params):",
        f"{'MODE':<{w_mode}}  {'W(GiB)':>6}  {'OPT':>6}  {'GRAD':>6}  {'ACT':>6}  {'TOTAL':>6}  FIT   NOTE",
        "-" * (w_mode + 64),
    ]
    for r in rows:
        fit = "YES " if r.fits_hbm else "NO  "
        lines.append(
            f"{r.mode:<{w_mode}}  {r.weights_gib:6.2f}  {r.opt_state_gib:6.2f}  "
            f"{r.grads_gib:6.2f}  {r.activations_gib:6.2f}  {r.total_gib:6.2f}  {fit}  {r.note}"
        )
    return "\n".join(lines)


def _cmd_doctor(args: argparse.Namespace) -> int:
    results = run_doctor_checks()
    plan_rows: list[CapacityRow] = []
    if getattr(args, "plan", False) or getattr(args, "params_b", None) is not None:
        plan_rows = estimate_tpu_v6e_capacity(
            params_b=float(getattr(args, "params_b", None) or 7.0),
            seq_len=int(getattr(args, "seq_len", 2048)),
            micro_batch=int(getattr(args, "micro_batch", 1)),
            lora_rank=int(getattr(args, "lora_rank", 16)),
        )
    if args.json:
        payload: dict[str, Any] = {"checks": [asdict(r) for r in results]}
        if plan_rows:
            payload["capacity_plan"] = [r.to_dict() for r in plan_rows]
        print(json.dumps(payload, indent=2))
    else:
        print(format_doctor_table(results))
        if plan_rows:
            print(format_capacity_table(plan_rows))
    return 1 if any(r.status == "FAIL" for r in results) else 0


# ---------------------------------------------------------------------------
# Lightweight Mock Engine (for `--mock` smoke tests)
# ---------------------------------------------------------------------------

class _MockCliEngine:
    def __init__(self, model_id: str, model_arch: str = "qwen4") -> None:
        self.model_id = model_id
        self.model_arch = model_arch

    def generate_stream(self, prompt: str, *, max_tokens: int = 64, **kwargs: Any):
        words = ["Hello", " from", " TrillEngine", " on", " TPU", " v6e-1", "!"]
        for w in words[: max(1, min(max_tokens, len(words)))]:
            yield w

    def get_metrics(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_arch": self.model_arch,
            "hbm_used_bytes": int(16.7 * 1024**3),
            "hbm_limit_bytes": int(31.25 * 1024**3),
            "decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "hbm_mbu_pct": 0.0,
            "spec_accept_rate": 0.0,
            "spec_draft_depth": 4,
            "expert_hit_rate": 1.0,
            "expert_swaps": 0,
            "expert_misses": 0,
            "ple_cache_hit_rate": 1.0,
            "prefix_cache_hit_rate": 0.0,
        }


def _build_engine(args: argparse.Namespace) -> Any:
    configure_tpu_env()
    if getattr(args, "mock", False):
        arch = args.arch if args.arch != "auto" else _guess_arch(args.model)
        return _MockCliEngine(args.model, model_arch=arch)

    if getattr(args, "turbo", False):
        from trill.runtime.turbo_serve import TurboServeEngine

        return TurboServeEngine(
            args.model,
            model_arch=args.arch,
            drafter_dir=getattr(args, "drafter_dir", None),
            max_kv_len=int(getattr(args, "max_model_len", None) or 1 << 20),  # reduced to what the device has room for
            hot_slots_per_layer=int(getattr(args, "hot_slots", None) or 224),
            spec_method=getattr(args, "spec_method", "auto"),
            max_concurrency=int(getattr(args, "max_concurrency", 4)),
            prefix_cache_gib=getattr(args, "prefix_cache_gib", None),
            host_prefix_cache_gib=float(getattr(args, "host_prefix_cache_gib", 0.0)),
        )

    cfg = EngineConfig(
        model_id=args.model,
        model_arch=args.arch,
        max_model_len=args.max_model_len or 131072,
        max_num_seqs=args.max_num_seqs,
        quant=QuantConfig(
            weight_scheme=args.quant,
            dense_scheme=getattr(args, "dense_quant", "bf16"),
            kv_dtype=args.kv_dtype,
        ),
        tier=TierConfig(hbm_budget_gib=args.hbm_budget_gib),
        spec=SpecDecodeConfig(method=args.spec_method, max_draft_tokens=args.spec_tokens),
        kernel_mode=getattr(args, "kernel_mode", "auto"),
    )
    from trill.runtime.engine import TrillEngine

    engine = TrillEngine.from_config(
        cfg,
        drafter_dir=getattr(args, "drafter_dir", None),
        num_kv_pages=int(getattr(args, "num_kv_pages", 256)),
        hot_slots_per_layer=getattr(args, "hot_slots", None),
    )
    adapter_path = getattr(args, "adapter", None)
    if adapter_path:
        engine.load_adapter("default", adapter_path, merge=True)
    return engine


def _guess_arch(model_id: str) -> str:
    low = model_id.lower()
    if "muse" in low or "glimmer" in low:
        return "muse_glimmer"
    if "mistral" in low or "nemochonk" in low:
        return "mistral5"
    return "qwen4"


# ---------------------------------------------------------------------------
# `trill serve`
# ---------------------------------------------------------------------------

def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from trill.server.api import create_app

    engine = _build_engine(args)
    app = create_app(engine)
    warmup = getattr(engine, "warmup", None)
    if callable(warmup) and not getattr(args, "no_warmup", False):
        # Compiling can take minutes. Start now, so the first request does not have to wait for all of it.
        def _warm() -> None:
            try:
                print(f"Kernels compiled in {warmup():.0f} s", flush=True)
            except Exception as exc:  # the first request will compile, and report, whatever fails here
                print(f"Warm-up failed: {exc}", flush=True)

        threading.Thread(target=_warm, name="trill-warmup", daemon=True).start()
    print(
        f"Starting TrillEngine server on http://{args.host}:{args.port} "
        f"(model={args.model}, dashboard=http://{args.host}:{args.port}/dashboard)"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


# ---------------------------------------------------------------------------
# `trill bench`
# ---------------------------------------------------------------------------

def _measure_stream(engine: Any, prompt: str, max_tokens: int, **kwargs: Any) -> tuple[float, float, int]:
    """`(seconds to the first token, tokens per second after it, tokens)` of one greedy request."""
    gen_sync = getattr(engine, "generate_stream_sync", None)
    encode_fn = getattr(engine, "encode", None)
    t0 = time.perf_counter()
    if callable(gen_sync) and callable(encode_fn):
        from trill.runtime.sampler import SamplingParams

        stream = gen_sync(encode_fn(prompt), SamplingParams(temperature=0.0, max_tokens=max_tokens))
    else:
        stream = engine.generate_stream(prompt, max_tokens=max_tokens, **kwargs)
    t_first: float | None = None
    tokens = at_first = 0
    for item in stream:
        fields = item if isinstance(item, dict) else {"text": item} if isinstance(item, str) else vars(item)
        # A chunk can hold several tokens, so count what the engine says. Only simple engines send one per chunk.
        count = fields.get("completion_tokens")
        tokens = tokens + bool(fields.get("text")) if count is None else max(tokens, int(count))
        if tokens and t_first is None:
            t_first, at_first = time.perf_counter(), tokens
    t_end = time.perf_counter()
    if t_first is None:
        return t_end - t0, 0.0, 0
    return t_first - t0, (tokens - at_first) / max(1e-6, t_end - t_first), tokens


def run_benchmark(
    engine: Any,
    *,
    prefill_tokens: int = 512,
    decode_tokens: int = 64,
    concurrencies: Sequence[int] = (1, 8, 16),
) -> dict[str, Any]:
    """Run prefill, decode c=1, speculative decode, and swarm c=8/16 benchmarks."""
    words = ("Explain TPU v6e-1 Trillium architecture. " * max(1, prefill_tokens // 5 + 1)).split()[: max(1, prefill_tokens - 1)]
    prefill_prompt = " ".join(["Report:", *words])
    count_tokens = getattr(engine, "count_tokens", None)
    if callable(count_tokens):
        prefill_tokens = int(count_tokens(prefill_prompt))  # words are not tokens

    # Compiling is not part of the result. The warm-up text starts differently, or its prefix would be reused below.
    warmup = getattr(engine, "warmup", None)
    if callable(warmup):
        warmup()
    _measure_stream(engine, " ".join(["Warm-up:", *words]), 8)

    # 1. Prefill + decode c=1
    ttft_s, dec_tok_s, dec_chunks = _measure_stream(engine, prefill_prompt, decode_tokens)
    prefill_tok_s = prefill_tokens / max(1e-6, ttft_s)

    # 2. Spec decode pass
    _, spec_tok_s, spec_chunks = _measure_stream(
        engine, "Write a concise JSON config for TPU inference.", decode_tokens
    )

    # 3. Swarm concurrencies
    swarm: dict[str, dict[str, float]] = {}
    for c in concurrencies:
        t0 = time.perf_counter()
        total_out = 0
        with ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(_measure_stream, engine, f"Prompt {i}: summarize.", decode_tokens)
                for i in range(c)
            ]
            for f in futs:
                _, _, n = f.result()
                total_out += n
        elapsed = max(1e-6, time.perf_counter() - t0)
        swarm[f"c={c}"] = {
            "concurrency": float(c),
            "total_tokens": float(total_out),
            "elapsed_s": elapsed,
            "agg_tok_s": total_out / elapsed,
        }

    return {
        "model_id": getattr(engine, "model_id", "unknown"),
        "model_arch": getattr(engine, "model_arch", "unknown"),
        "prefill": {
            "prompt_tokens": prefill_tokens,
            "ttft_ms": ttft_s * 1000.0,
            "prefill_tok_s": prefill_tok_s,
        },
        "decode_c1": {
            "tokens": dec_chunks,
            "decode_tok_s": dec_tok_s,
        },
        "spec_decode": {
            "tokens": spec_chunks,
            "decode_tok_s": spec_tok_s,
            "speedup_vs_c1": spec_tok_s / max(1e-6, dec_tok_s),
        },
        "swarm": swarm,
        "engine_metrics": engine.get_metrics() if hasattr(engine, "get_metrics") else {},
    }


def format_bench_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# TrillEngine Benchmark Report — `{report['model_id']}`",
        "",
        f"- **Architecture:** `{report['model_arch']}`",
        "",
        "| Suite | Metric | Value |",
        "| :--- | :--- | ---: |",
        f"| Prefill ({report['prefill']['prompt_tokens']} tok) | TTFT | {report['prefill']['ttft_ms']:.2f} ms |",
        f"| Prefill ({report['prefill']['prompt_tokens']} tok) | Throughput | {report['prefill']['prefill_tok_s']:.1f} tok/s |",
        f"| Decode `c=1` | Throughput | {report['decode_c1']['decode_tok_s']:.1f} tok/s |",
        f"| Spec Decode | Throughput | {report['spec_decode']['decode_tok_s']:.1f} tok/s ({report['spec_decode']['speedup_vs_c1']:.2f}x) |",
    ]
    for label, row in report.get("swarm", {}).items():
        lines.append(f"| Swarm `{label}` | Aggregate Throughput | {row['agg_tok_s']:.1f} tok/s |")
    return "\n".join(lines) + "\n"


def _cmd_bench(args: argparse.Namespace) -> int:
    engine = _build_engine(args)
    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    report = run_benchmark(
        engine,
        prefill_tokens=args.prefill_tokens,
        decode_tokens=args.decode_tokens,
        concurrencies=concurrencies,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(format_bench_markdown(report), encoding="utf-8")
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(format_bench_markdown(report))
    return 0


# ---------------------------------------------------------------------------
# `trill convert`
# ---------------------------------------------------------------------------

def _cmd_convert(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    configure_tpu_env()

    try:
        from trill.weights.loader import convert_to_trill_cache  # type: ignore
    except ImportError:
        convert_to_trill_cache = None

    if convert_to_trill_cache is not None:
        stats = convert_to_trill_cache(
            model_id_or_path=args.model,
            output_path=str(out_path),
            weight_scheme=args.quant,
            dense_scheme=args.dense_quant,
            gptq_damp=args.gptq_damp,
        )
        print(json.dumps({"status": "converted", "out": str(out_path), "stats": stats}, indent=2))
        return 0

    # Clear error if weight converter helper isn't available yet
    print(
        "Error: trill.weights.loader.convert_to_trill_cache is not available in this build.",
        file=sys.stderr,
    )
    return 2


# ---------------------------------------------------------------------------
# `trill train` — Unified Pre-Training, Fine-Tuning & Post-Training CLI
# ---------------------------------------------------------------------------

def _parse_kv_overrides(pairs: Sequence[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw in pairs or ():
        if "=" not in raw:
            raise ValueError(f"Expected key=value override, got {raw!r}")
        k, v = raw.split("=", 1)
        k = k.strip()
        v_str = v.strip()
        try:
            out[k] = json.loads(v_str)
        except Exception:
            out[k] = v_str
    return out


def _cmd_train(args: argparse.Namespace) -> int:
    task = str(args.train_cmd)
    cfg_dict: dict[str, Any] = {}
    if getattr(args, "config", None):
        cfg_dict.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    cfg_dict.update(_parse_kv_overrides(getattr(args, "set", None)))
    if getattr(args, "output_dir", None):
        cfg_dict["output_dir"] = args.output_dir
    if getattr(args, "model", None):
        cfg_dict["model_id"] = args.model

    if task == "estimate":
        params_b = float(getattr(args, "params_b", None) or cfg_dict.get("params_b", 7.0))
        seq_len = int(getattr(args, "seq_len", 2048))
        micro_batch = int(getattr(args, "micro_batch", 1))
        lora_rank = int(getattr(args, "lora_rank", 16))
        rows = estimate_tpu_v6e_capacity(
            params_b=params_b,
            seq_len=seq_len,
            micro_batch=micro_batch,
            lora_rank=lora_rank,
        )
        # Also include exact trill.training estimate when available
        extra: dict[str, Any] | None = None
        try:
            import trill.training as tt

            if hasattr(tt, "estimate_training_memory_gb") and "model_cfg" in cfg_dict:
                est = tt.estimate_training_memory_gb(
                    cfg_dict["model_cfg"],
                    mode=str(cfg_dict.get("mode", "sft")),
                    method=str(cfg_dict.get("method", "lora")),
                    batch_size=micro_batch,
                    seq_len=seq_len,
                    lora_rank=lora_rank,
                )
                extra = asdict(est) if hasattr(est, "__dataclass_fields__") else {"estimate": str(est)}
        except Exception:
            pass
        if getattr(args, "json", False):
            payload: dict[str, Any] = {"capacity_plan": [r.to_dict() for r in rows]}
            if extra is not None:
                payload["training_estimate"] = extra
            print(json.dumps(payload, indent=2))
        else:
            print(format_capacity_table(rows))
        return 0

    if getattr(args, "dry_run", False):
        print(json.dumps({"status": "dry_run", "task": task, "config": cfg_dict}, indent=2))
        return 0

    configure_tpu_env()
    try:
        import trill.training as tt
    except Exception as exc:
        print(f"Error: trill.training is not available ({exc}).", file=sys.stderr)
        return 2

    runner = tt.TrainingRunner()
    if task == "merge":
        if not args.base or not args.adapter or not args.out:
            print("Error: `trill train merge` requires --base, --adapter, and --out.", file=sys.stderr)
            return 2
        res = runner.merge_adapter(args.base, args.adapter, args.out)
        print(json.dumps({"status": "merged", "result": str(res)}, indent=2, default=str))
        return 0

    raw_data = cfg_dict.pop("train_seqs", None)
    if raw_data is None and not isinstance(cfg_dict.get("data"), dict):
        raw_data = cfg_dict.pop("data", None)
    data_path = getattr(args, "data", None)
    if data_path:
        dp = Path(data_path)
        if dp.suffix == ".jsonl":
            raw_data = [
                json.loads(line)
                for line in dp.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            raw_data = json.loads(dp.read_text(encoding="utf-8"))
    if raw_data is None:
        print(
            f"Error: `trill train {task}` requires --data <path> or 'train_seqs'/'data' in --config.",
            file=sys.stderr,
        )
        return 2

    if task == "pretrain":
        cfg_cls = getattr(tt, "PretrainConfig", None)
        cfg_obj = cfg_cls.from_dict(cfg_dict) if (cfg_cls and hasattr(cfg_cls, "from_dict")) else cfg_dict
        res = runner.run_pretrain(cfg_obj, raw_data)
    elif task in ("sft", "lora", "rslora", "dora", "qlora", "moe_lora"):
        cfg_dict.setdefault("method", "full" if task == "sft" else task)
        cfg_cls = getattr(tt, "FineTuneConfig", None)
        cfg_obj = cfg_cls.from_dict(cfg_dict) if (cfg_cls and hasattr(cfg_cls, "from_dict")) else cfg_dict
        res = runner.run_finetune(cfg_obj, raw_data)
    elif task in ("dpo", "cdpo", "simpo", "orpo", "ipo", "kto", "grpo", "rloo", "distill"):
        cfg_dict.setdefault("method", task)
        cfg_cls = getattr(tt, "PostTrainConfig", None)
        cfg_obj = cfg_cls.from_dict(cfg_dict) if (cfg_cls and hasattr(cfg_cls, "from_dict")) else cfg_dict
        res = runner.run_posttrain(cfg_obj, raw_data)
    else:
        print(f"Error: unknown training subcommand {task!r}", file=sys.stderr)
        return 2

    res_out = asdict(res) if hasattr(res, "__dataclass_fields__") else res
    print(json.dumps({"status": "completed", "task": task, "result": res_out}, indent=2, default=str))
    return 0


# ---------------------------------------------------------------------------
# `trill hardware` — Universal Accelerator Detection & Roofline Profile
# ---------------------------------------------------------------------------

def _cmd_hardware(args: argparse.Namespace) -> int:
    from trill.backends import HARDWARE_PROFILES, detect_hardware, get_hardware_profile

    if getattr(args, "all", False):
        profiles = list(HARDWARE_PROFILES.values())
        if args.json:
            print(json.dumps({"profiles": [p.to_dict() for p in profiles]}, indent=2, allow_nan=False))
            return 0
        lines = [
            f"TrillEngine v{__version__} — Supported Accelerator Profiles ({len(profiles)})",
            f"{'KEY':<14} {'KIND':<4} {'MEM(GiB)':>8} {'USE(GiB)':>8} {'BW(GB/s)':>8} {'BF16':>7} {'FP8':>7} {'INT8':>7} {'CU/HR':>6} {'RIDGE(BF16)':>11}",
            "-" * 98,
        ]
        for p in profiles:
            cu_str = "local" if p.colab_cu_per_hr <= 0.0 else f"{p.colab_cu_per_hr:6.1f}"
            lines.append(
                f"{p.key:<14} {p.kind:<4} {p.memory_gib:8.2f} {p.usable_memory_gib:8.2f} "
                f"{p.memory_bw_gbs:8.1f} {p.peak_bf16_tflops:7.1f} {p.peak_fp8_tflops:7.1f} "
                f"{p.peak_int8_tops:7.1f} {cu_str:>6} {p.ridge_bf16:11.1f}"
            )
        print("\n".join(lines))
        return 0

    override = getattr(args, "override", None)
    if override:
        profile = get_hardware_profile(override)
        detected_via = "override"
    else:
        profile = detect_hardware(allow_subprocess=not getattr(args, "no_probe", False))
        detected_via = "auto"

    if args.json:
        print(
            json.dumps(
                {
                    "detected_via": detected_via,
                    "profile": profile.to_dict(),
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    cu_label = "local (0 CU/hr)" if profile.colab_cu_per_hr <= 0.0 else f"~{profile.colab_cu_per_hr:.1f} CU/hr"
    lines = [
        f"TrillEngine v{__version__} — Accelerator Profile ({detected_via})",
        f"  Key / Label   : {profile.key} — {profile.label}",
        f"  Vendor / Kind : {profile.vendor} / {profile.kind} ({profile.arch}) x{profile.num_chips}",
        f"  Memory        : {profile.memory_gib:.2f} GiB total / {profile.usable_memory_gib:.2f} GiB usable | BW {profile.memory_bw_gbs:.1f} GB/s",
        f"  Compute Peak  : BF16 {profile.peak_bf16_tflops:.1f} TF | FP16 {profile.peak_fp16_tflops:.1f} TF | FP8 {profile.peak_fp8_tflops:.1f} TF | INT8 {profile.peak_int8_tops:.1f} TOPS | INT4 {profile.peak_int4_tops:.1f} TOPS",
        f"  Ridge Points  : BF16 {profile.ridge_bf16:.1f} | FP8 {profile.ridge_fp8:.1f} | INT8 {profile.ridge_int8:.1f} | INT4 {profile.ridge_int4:.1f} OP/B",
        f"  DMA / Host    : PCIe/DMA {profile.pcie_bw_gbs:.1f} GB/s | Host RAM {profile.default_host_ram_gib:.1f} GiB",
        f"  Alignment     : m_pad={profile.m_pad}, k_align={profile.k_align}, n_align={profile.n_align} | Cost: {cu_label}",
        f"  Kernels       : {', '.join(profile.supported_kernels)}",
    ]
    print("\n".join(lines))
    return 0


# ---------------------------------------------------------------------------
# `trill auto` — Colab Unit Economy Auto-Pilot ROI Optimizer
# ---------------------------------------------------------------------------

def _cmd_auto(args: argparse.Namespace) -> int:
    from trill.autopilot import (
        AutoPilotRequest,
        format_autopilot_table,
        recommend_best_accelerator,
    )

    candidate_targets: tuple[str, ...] | None = None
    if getattr(args, "targets", None):
        candidate_targets = tuple(t.strip() for t in str(args.targets).split(",") if t.strip())

    req = AutoPilotRequest(
        task=str(args.task),
        model_params_b=float(args.model_params_b),
        active_params_b=float(args.active_params_b) if args.active_params_b is not None else None,
        context_len=int(args.context_len),
        batch_size=int(args.batch_size),
        quant_mode=str(args.quant),
        kv_dtype=str(args.kv_dtype),
        use_turbo_kv=not bool(args.no_turbo_kv),
        turbo_kv_mode=str(args.turbo_kv_mode),
        use_adaptive_spec=not bool(args.no_adaptive_spec),
        objective=str(args.objective),
        lora_rank=int(args.lora_rank),
        optimizer=str(args.optimizer),
        galore_rank=int(args.galore_rank),
        grpo_group_size=int(args.grpo_group_size),
        grpo_gen_tokens=int(args.grpo_gen_tokens),
        target_tokens=float(args.target_tokens) if args.target_tokens is not None else None,
        candidate_targets=candidate_targets,
        include_local=bool(args.include_local),
        allow_host_offload=not bool(args.no_host_offload),
        max_units=float(args.max_units) if args.max_units is not None else None,
        min_reserve_units=float(args.min_reserve_units),
        cu_balance=float(args.cu_balance) if args.cu_balance is not None else None,
    )
    try:
        plan = recommend_best_accelerator(req)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "emit_config", None):
        out_path = Path(args.emit_config)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(plan.config, indent=2, allow_nan=False), encoding="utf-8")

    if args.json:
        print(json.dumps(plan.to_dict(), indent=2, allow_nan=False))
        return 0

    print(format_autopilot_table(plan))
    if plan.recommended is not None:
        print("")
        print(
            f"Recommended: {plan.recommended.key} ({plan.recommended.label}) "
            f"| Target order: {', '.join(plan.target_order) or 'none'}"
        )
        hunter_args = " ".join(plan.config.get("hunter", {}).get("cli_args", []))
        if hunter_args:
            print(f"Hunter cmd : trill hunt {hunter_args}")
    print(
        "Note       : ROI/throughput figures are [MODELLED] analytical roofline estimates; "
        "planned serving hooks (turbo_kv, adaptive_spec, chunked_scheduler, backends.dispatch) "
        "are module_ready_not_wired_in_engine."
    )
    return 0


# ---------------------------------------------------------------------------
# `trill hunt` — Colab Unit & Accelerator Hunter Wrapper
# ---------------------------------------------------------------------------

def _cmd_hunt(args: argparse.Namespace) -> int:
    import subprocess

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    script_name = "hunt_tpu_v6e1.py" if getattr(args, "single_tpu", False) else "hunt_apex.py"
    script_path = scripts_dir / script_name
    if not script_path.is_file():
        # Fallback if only one script exists
        alt = scripts_dir / ("hunt_apex.py" if script_name == "hunt_tpu_v6e1.py" else "hunt_tpu_v6e1.py")
        if alt.is_file():
            script_path = alt
        else:
            print(f"Error: hunter script not found at {script_path}", file=sys.stderr)
            return 2

    forwarded: list[str] = []
    if not getattr(args, "single_tpu", False):
        if getattr(args, "targets", None):
            forwarded.extend(["--targets", str(args.targets)])
        if getattr(args, "strategy", None):
            forwarded.extend(["--strategy", str(args.strategy)])
    if getattr(args, "max_units", None) is not None:
        forwarded.extend(["--max-units", str(args.max_units)])
    if getattr(args, "min_reserve_units", None) is not None:
        forwarded.extend(["--min-reserve-units", str(args.min_reserve_units)])
    if getattr(args, "on_lock_hook", None):
        forwarded.extend(["--on-lock-hook", str(args.on_lock_hook)])
    if getattr(args, "jsonl", False):
        forwarded.append("--jsonl")
    if getattr(args, "events", False):
        forwarded.append("--events")
    if getattr(args, "simulate", False):
        forwarded.append("--simulate")
    if getattr(args, "recommend", False):
        forwarded.append("--recommend")
    if getattr(args, "plan", False):
        forwarded.append("--plan")
    if getattr(args, "reap_idle", False):
        forwarded.append("--reap-idle")

    extra_args = list(getattr(args, "hunter_args", None) or ())
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    cmd = [sys.executable, str(script_path), *forwarded, *extra_args]
    if getattr(args, "dry_run", False):
        print(json.dumps({"status": "dry_run", "command": cmd}, indent=2))
        return 0
    return int(subprocess.call(cmd))


# ---------------------------------------------------------------------------
# Argparse Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trill",
        description="TrillEngine: TPU v6e-1 (Trillium) Unified Inference & Training Engine",
    )
    parser.add_argument("--version", action="version", version=f"trill-engine {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Run TPU v6e-1 preflight diagnostics & HBM capacity planner")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")
    p_doc.add_argument("--plan", action="store_true", help="Include TPU v6e-1 inference/training HBM capacity plan")
    p_doc.add_argument("--params-b", type=float, default=None, help="Model size in billions for capacity plan (e.g. 7, 30)")
    p_doc.add_argument("--seq-len", type=int, default=2048, help="Sequence length for capacity plan")
    p_doc.add_argument("--micro-batch", type=int, default=1, help="Micro-batch size for capacity plan")
    p_doc.add_argument("--lora-rank", type=int, default=16, help="LoRA rank for capacity plan")
    p_doc.set_defaults(func=_cmd_doctor)

    # serve
    p_srv = sub.add_parser("serve", help="Start OpenAI + Responses + Anthropic + Training Control Plane API")
    p_srv.add_argument("--model", required=True, help="HF repo ID, local path, or .trill cache")
    p_srv.add_argument("--arch", default="auto", choices=("auto", "muse_glimmer", "qwen4", "mistral5"))
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--max-model-len", type=int, default=None, help="Longest context in tokens (default: what fits with --turbo, else 131072)")
    p_srv.add_argument("--max-num-seqs", type=int, default=16)
    p_srv.add_argument("--quant", default="w4_g128")
    p_srv.add_argument("--dense-quant", default="bf16", choices=("bf16", "int8_row", "w4_g128"))
    p_srv.add_argument("--kv-dtype", default="int8")
    p_srv.add_argument("--hbm-budget-gib", type=float, default=29.5)
    p_srv.add_argument("--spec-method", default="auto", choices=("none", "mtp", "dflash2", "suffix", "auto"))
    p_srv.add_argument("--spec-tokens", type=int, default=4)
    p_srv.add_argument("--kernel-mode", default="auto", choices=("auto", "pallas", "jax"))
    p_srv.add_argument("--drafter-dir", default=None, help="Optional DFlash-2 assistant directory")
    p_srv.add_argument("--adapter", default=None, help="Optional LoRA/DoRA adapter path to hot-load & merge on start")
    p_srv.add_argument("--num-kv-pages", type=int, default=256)
    p_srv.add_argument("--hot-slots", type=int, default=None, help="Hot MoE expert slots per layer")
    p_srv.add_argument("--log-level", default="info")
    p_srv.add_argument("--turbo", action="store_true", help="Use TPU v6e-1 world-record turbo backend (Hadamard+DFlash-2 / MuseTurbo / Mistral5Turbo)")
    p_srv.add_argument("--max-concurrency", type=int, default=4, help="Turbo: requests that take turns on the device")
    p_srv.add_argument("--prefix-cache-gib", type=float, default=None, help="Turbo: device memory for finished conversations (default: all that is free; requests get it back when they need it)")
    p_srv.add_argument("--host-prefix-cache-gib", type=float, default=0.0, help="Turbo: host RAM for conversations evicted from the device")
    p_srv.add_argument("--no-warmup", action="store_true", help="Turbo: compile kernels on first use instead of at startup")
    p_srv.add_argument("--mock", action="store_true", help="Run with lightweight mock engine")
    p_srv.set_defaults(func=_cmd_serve)

    # bench
    p_b = sub.add_parser("bench", help="Run prefill, decode c=1, spec decode, and swarm benchmarks")
    p_b.add_argument("--model", required=True)
    p_b.add_argument("--arch", default="auto", choices=("auto", "muse_glimmer", "qwen4", "mistral5"))
    p_b.add_argument("--max-model-len", type=int, default=131072)
    p_b.add_argument("--max-num-seqs", type=int, default=16)
    p_b.add_argument("--quant", default="w4_g128")
    p_b.add_argument("--dense-quant", default="bf16", choices=("bf16", "int8_row", "w4_g128"))
    p_b.add_argument("--kv-dtype", default="int8")
    p_b.add_argument("--hbm-budget-gib", type=float, default=29.5)
    p_b.add_argument("--spec-method", default="auto", choices=("none", "mtp", "dflash2", "suffix", "auto"))
    p_b.add_argument("--spec-tokens", type=int, default=4)
    p_b.add_argument("--kernel-mode", default="auto", choices=("auto", "pallas", "jax"))
    p_b.add_argument("--drafter-dir", default=None)
    p_b.add_argument("--num-kv-pages", type=int, default=256)
    p_b.add_argument("--hot-slots", type=int, default=None)
    p_b.add_argument("--prefill-tokens", type=int, default=512)
    p_b.add_argument("--decode-tokens", type=int, default=64)
    p_b.add_argument("--concurrencies", default="1,8,16")
    p_b.add_argument("--format", default="markdown", choices=("markdown", "json"))
    p_b.add_argument("--json-out", default=None)
    p_b.add_argument("--md-out", default=None)
    p_b.add_argument("--turbo", action="store_true", help="Benchmark the turbo TPU v6e-1 backend")
    p_b.add_argument("--mock", action="store_true")
    p_b.set_defaults(func=_cmd_bench)

    # convert
    p_c = sub.add_parser("convert", help="Convert HF checkpoint into packed .trill TPU cache")
    p_c.add_argument("--model", required=True, help="HF repo ID or local checkpoint directory")
    p_c.add_argument("--out", required=True, help="Output .trill file or directory")
    p_c.add_argument(
        "--quant",
        default="w4_g128",
        choices=("bf16", "int8_row", "w4_g128", "w2_g128", "muse_int4_g256"),
    )
    p_c.add_argument("--dense-quant", default="bf16", choices=("bf16", "int8_row", "w4_g128"))
    p_c.add_argument("--gptq-damp", type=float, default=0.01)
    p_c.set_defaults(func=_cmd_convert)

    # train
    p_tr = sub.add_parser("train", help="Pre-training, fine-tuning, post-training & adapter utilities")
    tr_sub = p_tr.add_subparsers(dest="train_cmd", required=True)
    for tname, thelp in (
        ("pretrain", "Run pre-training with packed sequences, Z-loss & MTP"),
        ("sft", "Run supervised fine-tuning (full-parameter)"),
        ("lora", "Run LoRA / rsLoRA / DoRA / QLoRA fine-tuning"),
        ("dpo", "Run Direct Preference Optimization (DPO/cDPO)"),
        ("simpo", "Run reference-free SimPO alignment"),
        ("orpo", "Run reference-free ORPO alignment"),
        ("grpo", "Run Group Relative Policy Optimization (GRPO/Dr.GRPO/DAPO)"),
        ("rloo", "Run REINFORCE Leave-One-Out post-training"),
        ("distill", "Run knowledge distillation (KL/RKL/JSD)"),
    ):
        tp = tr_sub.add_parser(tname, help=thelp)
        tp.add_argument("--model", default=None, help="Base model ID or local path")
        tp.add_argument("--config", default=None, help="Path to JSON training config")
        tp.add_argument("--data", default=None, help="Path to JSON/JSONL dataset file")
        tp.add_argument("--output-dir", default=None, help="Output directory for checkpoints/adapters")
        tp.add_argument("--set", action="append", default=[], help="Config override key=value (JSON-parsed)")
        tp.add_argument("--dry-run", action="store_true", help="Print resolved config without running")
        tp.set_defaults(func=_cmd_train)

    tp_m = tr_sub.add_parser("merge", help="Merge a trained LoRA/DoRA adapter into base weights")
    tp_m.add_argument("--base", required=True, help="Base checkpoint path")
    tp_m.add_argument("--adapter", required=True, help="Trained adapter directory or file")
    tp_m.add_argument("--out", required=True, help="Merged output path")
    tp_m.add_argument("--dry-run", action="store_true")
    tp_m.set_defaults(func=_cmd_train)

    tp_e = tr_sub.add_parser("estimate", help="Estimate TPU v6e-1 HBM memory footprint for training/inference")
    tp_e.add_argument("--params-b", type=float, default=7.0, help="Model size in billions")
    tp_e.add_argument("--seq-len", type=int, default=2048)
    tp_e.add_argument("--micro-batch", type=int, default=1)
    tp_e.add_argument("--lora-rank", type=int, default=16)
    tp_e.add_argument("--config", default=None, help="Optional JSON config with model_cfg")
    tp_e.add_argument("--json", action="store_true", help="Emit JSON output")
    tp_e.set_defaults(func=_cmd_train)

    # hardware
    p_hw = sub.add_parser("hardware", help="Detect accelerator profile, memory/compute peaks & roofline ridge points")
    p_hw.add_argument("--override", default=None, help="Override hardware profile key (e.g. v6e1, h100, g4, a100, l4, v5e1, t4, rtx4090, mi300x, cpu)")
    p_hw.add_argument("--all", action="store_true", help="List all supported accelerator profiles")
    p_hw.add_argument("--no-probe", action="store_true", help="Skip nvidia-smi subprocess probing")
    p_hw.add_argument("--json", action="store_true", help="Emit JSON output")
    p_hw.set_defaults(func=_cmd_hardware)

    # auto (Colab Unit Economy Auto-Pilot)
    p_auto = sub.add_parser("auto", help="Rank accelerators by tok/s, tokens/CU, or training tokens/CU & emit optimal config")
    p_auto.add_argument("--task", default="inference", help="inference | pretrain | sft_full | lora | dora | qlora | dpo | grpo | spec_grpo")
    p_auto.add_argument("--model-params-b", type=float, default=30.0, help="Total model parameters in billions")
    p_auto.add_argument("--active-params-b", type=float, default=None, help="Active parameters in billions (for MoE)")
    p_auto.add_argument("--context-len", type=int, default=8192)
    p_auto.add_argument("--batch-size", type=int, default=1)
    p_auto.add_argument("--quant", default="w4a8", help="bf16 | fp8 | int8 | w4a8 | w4_g128 | w4a16 | nvfp4 | mxfp4 | w2_g128")
    p_auto.add_argument("--kv-dtype", default="int8")
    p_auto.add_argument("--turbo-kv-mode", default="int4_wh", help="int4_wh | polar_int4 | polar_int3 | qjl_int4_1bit | qjl_int3_1bit | qjl_int2_1bit | fp8_wh")
    p_auto.add_argument("--no-turbo-kv", action="store_true", help="Disable TurboQuant-WH KV compression")
    p_auto.add_argument("--no-adaptive-spec", action="store_true", help="Disable roofline adaptive speculative tree speedup")
    p_auto.add_argument("--objective", default="max_roi_per_cu", choices=("max_roi_per_cu", "max_throughput", "min_cost", "min_wait_adjusted_roi"))
    p_auto.add_argument("--targets", default=None, help="Comma-separated candidate target keys")
    p_auto.add_argument("--include-local", action="store_true", help="Include local GPUs (RTX/MI300X) & CPU")
    p_auto.add_argument("--no-host-offload", action="store_true", help="Disallow MoE/optimizer host-RAM offloading")
    p_auto.add_argument("--optimizer", default="auto", choices=("auto", "adamw_fp32", "adamw_8bit", "adafactor", "muon", "galore_muon"))
    p_auto.add_argument("--lora-rank", type=int, default=16)
    p_auto.add_argument("--galore-rank", type=int, default=128)
    p_auto.add_argument("--grpo-group-size", type=int, default=8)
    p_auto.add_argument("--grpo-gen-tokens", type=int, default=256)
    p_auto.add_argument("--target-tokens", type=float, default=None, help="Optional total tokens for CU/ETA forecast")
    p_auto.add_argument("--max-units", type=float, default=None)
    p_auto.add_argument("--min-reserve-units", type=float, default=0.0)
    p_auto.add_argument("--cu-balance", type=float, default=None)
    p_auto.add_argument("--emit-config", default=None, help="Write recommended JSON config to file")
    p_auto.add_argument("--json", action="store_true", help="Emit JSON output")
    p_auto.set_defaults(func=_cmd_auto)

    # hunt
    p_h = sub.add_parser("hunt", help="Launch Colab TPU/GPU adaptive unit hunter (hunt_apex.py)")
    p_h.add_argument("--single-tpu", action="store_true", help="Use legacy single-TPU hunt_tpu_v6e1.py wrapper")
    p_h.add_argument("--targets", default=None, help="Comma-separated targets (e.g. v6e1,h100,a100,l4,v5e1,t4)")
    p_h.add_argument("--strategy", default=None, choices=("polite", "balanced", "aggressive", "cheapest", "tpu-first", "gpu-first"))
    p_h.add_argument("--max-units", type=float, default=None, help="Hard CU spend ceiling")
    p_h.add_argument("--min-reserve-units", type=float, default=None, help="Minimum CU balance reserve")
    p_h.add_argument("--on-lock-hook", default=None, help="Post-lock hook (deploy|serve|train|notify|<cmd>)")
    p_h.add_argument("--jsonl", action="store_true", help="Emit pure JSONL telemetry on stdout")
    p_h.add_argument("--events", action="store_true", help="Emit __TRILL_EVENT__ JSON lines")
    p_h.add_argument("--simulate", action="store_true", help="Run offline fault-injection simulator")
    p_h.add_argument("--recommend", action="store_true", help="Show Bayesian best-window recommendation")
    p_h.add_argument("--plan", action="store_true", help="Show cost-efficiency ranking plan")
    p_h.add_argument("--reap-idle", action="store_true", help="Scan/reap idle Colab sessions")
    p_h.add_argument("--dry-run", action="store_true", help="Print resolved hunter command without executing")
    p_h.add_argument("hunter_args", nargs=argparse.REMAINDER, help="Additional args forwarded to hunt_apex.py")
    p_h.set_defaults(func=_cmd_hunt)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
