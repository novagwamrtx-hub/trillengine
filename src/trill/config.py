"""Core configuration and TPU v6e-1 runtime environment setup for TrillEngine."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple


DEFAULT_TOKEN_BUCKETS: Tuple[int, ...] = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
DEFAULT_BATCH_BUCKETS: Tuple[int, ...] = (1, 4, 8, 16, 32, 64)


@dataclass(frozen=True)
class TPUEnvConfig:
    """Google Colab TPU v6e-1 (Trillium) libtpu / XLA environment settings.

    Note: Intentionally omits GPU-only XLA_PYTHON_CLIENT_MEM_FRACTION.
    """

    premapped_buffer_bytes: int = 8 * 1024**3  # 8 GiB bounce pool (cap <= 20% cgroup RAM)
    scoped_vmem_limit_kib: int = 65536         # 64 MiB of 128 MiB v6e VMEM
    compilation_cache_dir: str = "/content/xla_cache"
    min_compile_time_secs: float = 0.5
    min_entry_size_bytes: int = 0
    extra_libtpu_args: Tuple[str, ...] = ()


def _inherit_colab_tpu_env(applied: dict[str, str]) -> None:
    """Recover Colab TPU container env vars stripped by `colab ssh` from `/proc/*/environ`."""
    if os.name != "posix" or "TPU_SKIP_MDS_QUERY" in os.environ:
        return
    prefixes = ("TPU_", "PJRT_", "CLOUD_TPU_", "COLAB_IMAGE_TYPE")
    try:
        candidates = ["/proc/1/environ"]
        for entry in sorted(os.listdir("/proc")):
            if entry.isdigit() and entry != "1":
                candidates.append(f"/proc/{entry}/environ")
        for path in candidates:
            try:
                raw = open(path, "rb").read()
            except OSError:
                continue
            if b"TPU_ACCELERATOR_TYPE=" not in raw and b"TPU_SKIP_MDS_QUERY=" not in raw:
                continue
            for item in raw.split(b"\x00"):
                if b"=" not in item:
                    continue
                k_b, v_b = item.split(b"=", 1)
                k = k_b.decode("utf-8", errors="ignore")
                if k.startswith(prefixes) and k not in os.environ:
                    v = v_b.decode("utf-8", errors="ignore")
                    os.environ[k] = v
                    applied[k] = v
            break
    except Exception:
        pass


def configure_tpu_env(cfg: Optional[TPUEnvConfig] = None) -> dict[str, str]:
    """Apply TPU v6e-1 environment flags BEFORE importing jax.

    Returns the dict of environment variables applied (does not overwrite
    already-set user overrides unless missing).
    """
    cfg = cfg or TPUEnvConfig()
    applied: dict[str, str] = {}
    _inherit_colab_tpu_env(applied)

    def _set_default(k: str, v: str) -> None:
        if k not in os.environ:
            os.environ[k] = v
            applied[k] = v
        else:
            applied[k] = os.environ[k]

    _set_default("TPU_PREMAPPED_BUFFER_SIZE", str(cfg.premapped_buffer_bytes))
    libtpu_flags = [f"--xla_tpu_scoped_vmem_limit_kib={cfg.scoped_vmem_limit_kib}"]
    libtpu_flags.extend(cfg.extra_libtpu_args)
    _set_default("LIBTPU_INIT_ARGS", " ".join(libtpu_flags))
    _set_default("JAX_COMPILATION_CACHE_DIR", cfg.compilation_cache_dir)
    _set_default("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", str(cfg.min_compile_time_secs))
    _set_default("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", str(cfg.min_entry_size_bytes))
    return applied


@dataclass(frozen=True)
class QuantConfig:
    """Quantization policy tuned for TPU v6e-1 (918 TF BF16/FP8, 1836 TOPS INT8)."""

    weight_scheme: Literal[
        "bf16",
        "int8_row",
        "fp8_b128",
        "muse_int4_g256",
        "w4_g128",
        "nvfp4_g16",
        "mxfp4_g32",
        "w2_g128",
    ] = "w4_g128"
    dense_scheme: Literal["bf16", "int8_row", "muse_int4_g256", "w4_g128", "fp8_b128"] = "bf16"
    kv_dtype: Literal["bf16", "int8", "fp8_e4m3", "fp8_ds_mla", "int4"] = "int8"
    prefill_int8_mxu: bool = True      # Switch to W4A8-INT8 / W8A8-INT8 for M >= int8_mxu_threshold
    int8_mxu_threshold: int = 256      # Ridge-aware crossover on TPU v6e-1
    gptq_damp: float = 0.01            # Basalt damped Cholesky factor
    gptq_block_size: int = 128


@dataclass(frozen=True)
class TierConfig:
    """Maya + Basalt 2-tier HBM <-> Pinned Host RAM memory configuration."""

    hbm_budget_gib: float = 29.5       # Safe usable ceiling inside 31.25 GiB v6e-1 HBM
    host_ram_budget_gib: float = 96.0  # Clamped at runtime against /sys/fs/cgroup/memory.max
    ple_on_host: bool = True           # Keep Qwen4 20.5B PLE table in Host RAM
    ple_cache_rows: int = 65536        # 8-way set-associative LRU RowCache capacity
    expert_heat_decay: float = 0.992   # Maya O(1) global scale_ exponential decay
    expert_heat_margin: float = 1.5    # Hysteresis margin before swap
    expert_lru_window: int = 16        # Hybrid LRU-window victim scan width
    expert_max_swaps_per_layer: int = 2
    expert_miss_skip_w: float = 0.0    # Opt-in lossy Maya miss-skip weight threshold (0.0 = exact)
    expert_miss_skip_from_layer: int = 4
    strp_profile_path: Optional[str] = None


@dataclass(frozen=True)
class SpecDecodeConfig:
    """Unified MTP + DFlash-2 + Suffix speculative decoding configuration."""

    method: Literal["none", "mtp", "dflash2", "suffix", "auto"] = "auto"
    max_draft_tokens: int = 4          # 3-4 for MTP, up to 16 for DFlash-2
    index_share_for_mtp: bool = True   # vLLM-TPU Qwen4 sparse indexer reuse across MTP steps
    enable_adaptive_policy: bool = True
    draft_vocab_shortlist_path: Optional[str] = None


@dataclass(frozen=True)
class EngineConfig:
    """Top-level TrillEngine runtime configuration."""

    model_id: str
    model_arch: Literal["auto", "muse_glimmer", "qwen4", "mistral5"] = "auto"
    max_model_len: int = 131072        # Up to 1_048_576 (1M)
    max_num_seqs: int = 16
    page_size: int = 32                # Uniform hybrid page size (KV + GDN/GDP state)
    enable_prefix_caching: bool = True
    continue_decode_steps: int = 8     # Fused on-device decode loop length
    eos_check_every: int = 8
    token_buckets: Tuple[int, ...] = DEFAULT_TOKEN_BUCKETS
    batch_buckets: Tuple[int, ...] = DEFAULT_BATCH_BUCKETS
    quant: QuantConfig = field(default_factory=QuantConfig)
    tier: TierConfig = field(default_factory=TierConfig)
    spec: SpecDecodeConfig = field(default_factory=SpecDecodeConfig)
    tpu_env: TPUEnvConfig = field(default_factory=TPUEnvConfig)
    kernel_mode: Literal["auto", "pallas", "jax"] = "auto"
