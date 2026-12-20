"""TrillEngine CLI (`trill`): doctor | serve | bench | convert."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from trill import __version__
from trill.config import EngineConfig, QuantConfig, SpecDecodeConfig, TierConfig, configure_tpu_env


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


def _cmd_doctor(args: argparse.Namespace) -> int:
    results = run_doctor_checks()
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(format_doctor_table(results))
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
            max_kv_len=int(getattr(args, "max_model_len", 4096)),
            hot_slots_per_layer=int(getattr(args, "hot_slots", None) or 224),
            spec_method=getattr(args, "spec_method", "auto"),
        )

    cfg = EngineConfig(
        model_id=args.model,
        model_arch=args.arch,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        quant=QuantConfig(weight_scheme=args.quant, kv_dtype=args.kv_dtype),
        tier=TierConfig(hbm_budget_gib=args.hbm_budget_gib),
        spec=SpecDecodeConfig(method=args.spec_method, max_draft_tokens=args.spec_tokens),
        kernel_mode=getattr(args, "kernel_mode", "auto"),
    )
    from trill.runtime.engine import TrillEngine

    return TrillEngine.from_config(
        cfg,
        drafter_dir=getattr(args, "drafter_dir", None),
        num_kv_pages=int(getattr(args, "num_kv_pages", 256)),
        hot_slots_per_layer=getattr(args, "hot_slots", None),
    )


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
    t0 = time.perf_counter()
    t_first: float | None = None
    chunks = 0
    gen_sync = getattr(engine, "generate_stream_sync", None)
    encode_fn = getattr(engine, "encode", None)
    if callable(gen_sync) and callable(encode_fn):
        from trill.runtime.sampler import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        for item in gen_sync(encode_fn(prompt), sp):
            toks = getattr(item, "token_ids", None)
            if toks:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += len(toks)
    else:
        for item in engine.generate_stream(prompt, max_tokens=max_tokens, **kwargs):
            txt = item if isinstance(item, str) else getattr(item, "text", "")
            if txt:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(1e-6, t_end - (t_first or t0))
    return ttft, chunks / decode_s, chunks


def run_benchmark(
    engine: Any,
    *,
    prefill_tokens: int = 512,
    decode_tokens: int = 64,
    concurrencies: Sequence[int] = (1, 8, 16),
) -> dict[str, Any]:
    """Run prefill, decode c=1, speculative decode, and swarm c=8/16 benchmarks."""
    prompt_base = "Explain TPU v6e-1 Trillium architecture. " * max(1, prefill_tokens // 8)
    prompt_words = prompt_base.split()[:prefill_tokens]
    prefill_prompt = " ".join(prompt_words)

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
# Argparse Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trill",
        description="TrillEngine: TPU v6e-1 (Trillium) LLM Inference Engine",
    )
    parser.add_argument("--version", action="version", version=f"trill-engine {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Run TPU v6e-1 preflight diagnostics")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")
    p_doc.set_defaults(func=_cmd_doctor)

    # serve
    p_srv = sub.add_parser("serve", help="Start OpenAI + Responses + Anthropic API server")
    p_srv.add_argument("--model", required=True, help="HF repo ID, local path, or .trill cache")
    p_srv.add_argument("--arch", default="auto", choices=("auto", "muse_glimmer", "qwen4", "mistral5"))
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--max-model-len", type=int, default=131072)
    p_srv.add_argument("--max-num-seqs", type=int, default=16)
    p_srv.add_argument("--quant", default="w4_g128")
    p_srv.add_argument("--kv-dtype", default="int8")
    p_srv.add_argument("--hbm-budget-gib", type=float, default=29.5)
    p_srv.add_argument("--spec-method", default="auto", choices=("none", "mtp", "dflash2", "suffix", "auto"))
    p_srv.add_argument("--spec-tokens", type=int, default=4)
    p_srv.add_argument("--kernel-mode", default="auto", choices=("auto", "pallas", "jax"))
    p_srv.add_argument("--drafter-dir", default=None, help="Optional DFlash-2 assistant directory")
    p_srv.add_argument("--num-kv-pages", type=int, default=256)
    p_srv.add_argument("--hot-slots", type=int, default=None, help="Hot MoE expert slots per layer")
    p_srv.add_argument("--log-level", default="info")
    p_srv.add_argument("--turbo", action="store_true", help="Use TPU v6e-1 world-record turbo backend (Hadamard+DFlash-2 / MuseTurbo / Mistral5Turbo)")
    p_srv.add_argument("--mock", action="store_true", help="Run with lightweight mock engine")
    p_srv.set_defaults(func=_cmd_serve)

    # bench
    p_b = sub.add_parser("bench", help="Run prefill, decode c=1, spec decode, and swarm benchmarks")
    p_b.add_argument("--model", required=True)
    p_b.add_argument("--arch", default="auto", choices=("auto", "muse_glimmer", "qwen4", "mistral5"))
    p_b.add_argument("--max-model-len", type=int, default=131072)
    p_b.add_argument("--max-num-seqs", type=int, default=16)
    p_b.add_argument("--quant", default="w4_g128")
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
