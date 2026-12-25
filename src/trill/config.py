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


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for the unified OpenAI + Anthropic + Training Control Plane server."""

    host: str = "0.0.0.0"
    port: int = 8000
    max_workers: int = 1
    max_adapters: int = 16
    max_stored_responses: int = 512
    max_conv_locks: int = 1024
    enable_training_api: bool = True
    cors_origins: Tuple[str, ...] = ("*",)


# ---------------------------------------------------------------------------
# TPU v6e-1 (Trillium) Hardware Specs & HBM Roofline Capacity Planner
# ---------------------------------------------------------------------------

TPU_V6E_HBM_GIB: float = 31.24
TPU_V6E_USABLE_GIB: float = 29.5
TPU_V6E_BF16_TFLOPS: float = 918.0
TPU_V6E_INT8_TOPS: float = 1836.0
TPU_V6E_HBM_BW_GBS: float = 1638.0
TPU_V6E_RIDGE_BF16: float = (TPU_V6E_BF16_TFLOPS * 1e12) / (TPU_V6E_HBM_BW_GBS * 1e9)
TPU_V6E_RIDGE_INT8: float = (TPU_V6E_INT8_TOPS * 1e12) / (TPU_V6E_HBM_BW_GBS * 1e9)


@dataclass(frozen=True)
class CapacityRow:
    """One estimated memory footprint row on TPU v6e-1 (31.24 GiB HBM)."""

    mode: str
    params_b: float
    weights_gib: float
    opt_state_gib: float
    grads_gib: float
    activations_gib: float
    total_gib: float
    fits_hbm: bool
    note: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "params_b": self.params_b,
            "weights_gib": round(self.weights_gib, 2),
            "opt_state_gib": round(self.opt_state_gib, 2),
            "grads_gib": round(self.grads_gib, 2),
            "activations_gib": round(self.activations_gib, 2),
            "total_gib": round(self.total_gib, 2),
            "fits_hbm": self.fits_hbm,
            "note": self.note,
        }


def estimate_tpu_v6e_capacity(
    params_b: float,
    *,
    seq_len: int = 2048,
    micro_batch: int = 1,
    lora_rank: int = 16,
    hbm_budget_gib: float = TPU_V6E_USABLE_GIB,
    remat: bool = True,
) -> list[CapacityRow]:
    """Estimate TPU v6e-1 HBM footprints across inference & training regimes.

    Uses conservative engineering estimates:
      - BF16 weights: ``2 B/param``; INT8: ``1 B/param``; W4A8/QLoRA: ``0.55 B/param`` (incl. scales)
      - FP32 master+AdamW: ``12 B/param`` (master 4 + m 4 + v 4); 8-bit AdamW: ``2 B/param`` opt
      - Adafactor factored state: ``~0.5 B/param``; Muon (momentum BF16): ``2 B/param``
      - Remat activation estimate scales linearly with ``micro_batch * seq_len``
    """
    p = max(0.01, float(params_b))
    gib_per_b = (1e9) / (1024**3)  # ~0.9313 GiB per 1e9 elements
    act_scale = (max(1, micro_batch) * max(128, seq_len)) / 2048.0
    remat_factor = 0.25 if remat else 1.0
    # Approximate activation footprint (GiB) per 1B params for seq=2048, b=1
    base_act = p * 0.55 * act_scale * remat_factor
    # LoRA trainable fraction (~0.8% at r=16, scaled by rank)
    lora_frac = min(0.15, 0.008 * (max(1, lora_rank) / 16.0))
    lora_params_b = p * lora_frac

    def _row(
        mode: str,
        w_b: float,
        opt_b: float,
        grad_b: float,
        act_gib: float,
        note: str = "",
    ) -> CapacityRow:
        w = w_b * gib_per_b
        o = opt_b * gib_per_b
        g = grad_b * gib_per_b
        tot = w + o + g + act_gib
        return CapacityRow(
            mode=mode,
            params_b=p,
            weights_gib=w,
            opt_state_gib=o,
            grads_gib=g,
            activations_gib=act_gib,
            total_gib=tot,
            fits_hbm=tot <= hbm_budget_gib,
            note=note,
        )

    kv_headroom = max(0.25, 0.12 * p * act_scale)
    return [
        _row("Infer BF16", 2.0 * p, 0.0, 0.0, kv_headroom, "full precision MXU"),
        _row("Infer W4A8", 0.55 * p, 0.0, 0.0, kv_headroom, "Hadamard INT4 (~1.2 TB/s)"),
        _row(
            f"QLoRA W4 r={lora_rank}",
            0.55 * p + 2.0 * lora_params_b,
            8.0 * lora_params_b,
            2.0 * lora_params_b,
            base_act * 0.85,
            "frozen INT4 + BF16 adapters",
        ),
        _row(
            f"LoRA BF16 r={lora_rank}",
            2.0 * p + 2.0 * lora_params_b,
            8.0 * lora_params_b,
            2.0 * lora_params_b,
            base_act,
            "frozen BF16 + adapters",
        ),
        _row(
            "Full BF16 + 8-bit AdamW",
            2.0 * p,
            2.0 * p,
            2.0 * p,
            base_act * 1.25,
            "4x smaller opt state",
        ),
        _row(
            "Full BF16 + Muon",
            2.0 * p,
            2.0 * p,
            2.0 * p,
            base_act * 1.25,
            "orthogonalized 2D momentum",
        ),
        _row(
            "Full BF16 + Adafactor",
            2.0 * p,
            0.5 * p,
            2.0 * p,
            base_act * 1.25,
            "factored 2nd moments",
        ),
        _row(
            "Full BF16 + AdamW (FP32)",
            2.0 * p,
            12.0 * p,
            2.0 * p,
            base_act * 1.25,
            "classic FP32 master+m+v",
        ),
        _row(
            f"Post-train ORPO/SimPO QLoRA",
            0.55 * p + 2.0 * lora_params_b,
            8.0 * lora_params_b,
            2.0 * lora_params_b,
            base_act * 1.4,
            "ref-free (zero ref HBM)",
        ),
        _row(
            f"Post-train DPO QLoRA",
            0.55 * p + 2.0 * lora_params_b,
            8.0 * lora_params_b,
            2.0 * lora_params_b,
            base_act * 1.7,
            "precomputed ref logprobs",
        ),
        _row(
            f"Post-train GRPO (G=8) QLoRA",
            0.55 * p + 2.0 * lora_params_b,
            8.0 * lora_params_b,
            2.0 * lora_params_b,
            base_act * 2.4,
            "online group=8 rollouts",
        ),
    ]


def wipe_tpu_hbm() -> dict[str, int]:
    """Delete live TPU JAX arrays and clear caches for instant 0.00 GiB HBM hygiene."""
    import gc

    deleted = 0
    try:
        import jax

        for arr in list(jax.live_arrays()):
            try:
                devs = arr.devices()
                if devs and next(iter(devs)).platform == "tpu":
                    arr.delete()
                    deleted += 1
            except Exception:
                pass
        jax.clear_caches()
    except Exception:
        pass
    gc.collect()
    return {"deleted_arrays": deleted}
