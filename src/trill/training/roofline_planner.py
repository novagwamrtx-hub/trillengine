"""Auto-Roofline Universal Training Planner for TrillEngine.

Covers ALL 7 Google Colab units (``v6e1``, ``v5e1``, ``h100``, ``a100``, ``g4``,
``l4``, ``t4``), workstation/datacenter GPUs (``rtx5090``, ``rtx4090``, ``rtx3090``,
``mi300x``), and ``cpu`` fallback. Automatically pulls canonical specs from
``trill.backends.hardware`` when available, with a matching built-in catalog fallback.

Supports all training regimes:
  ``pretrain``, ``sft_full``, ``lora``, ``dora``, ``qlora``,
  ``dpo``, ``orpo``, ``simpo``, ``grpo``, ``spec_grpo``.

Computes:
  - Exact HBM/VRAM breakdown (weights, master weights, gradients, optimizer states for
    AdamW / AdamW-8bit / GaLore-Muon / Muon / Adafactor / Lion, activations with or
    without remat, logits, reference model, KV rollout buffer for GRPO/Spec-GRPO).
  - Optimal feasible configuration (precision, optimizer, remat policy, microbatch,
    grad accumulation steps, host offload fraction).
  - Analytical throughput (``train_tokens_per_sec``), Colab economy
    (``train_tokens_per_cu``, ``cu_per_million_tokens``), time-to-target-tokens,
    bottleneck diagnosis, and actionable recommendations.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

TrainingTask = Literal[
    "pretrain",
    "sft_full",
    "lora",
    "dora",
    "qlora",
    "dpo",
    "orpo",
    "simpo",
    "grpo",
    "spec_grpo",
]

TrainingPrecision = Literal["fp32", "bf16", "fp16", "fp8", "w4a8", "qlora_int4"]
TrainingOptimizer = Literal["adamw", "adamw_8bit", "galore_muon", "muon", "adafactor", "lion"]
RematPolicy = Literal["none", "selective", "full", "nothing_saveable"]

ALL_TRAINING_TASKS: Tuple[TrainingTask, ...] = (
    "pretrain",
    "sft_full",
    "lora",
    "dora",
    "qlora",
    "dpo",
    "orpo",
    "simpo",
    "grpo",
    "spec_grpo",
)

COLAB_TARGETS: Tuple[str, ...] = ("v6e1", "v5e1", "h100", "a100", "g4", "l4", "t4")
ALL_DEFAULT_TARGETS: Tuple[str, ...] = (
    "v6e1",
    "v5e1",
    "h100",
    "a100",
    "g4",
    "l4",
    "t4",
    "rtx5090",
    "rtx4090",
    "rtx3090",
    "mi300x",
    "cpu",
)


@dataclass(frozen=True)
class TrainingHardwareSpec:
    """Canonical hardware profile for analytical training roofline planning."""

    key: str
    label: str
    vendor: str
    hbm_gib: float
    usable_hbm_gib: float
    hbm_bw_gbs: float
    bf16_tflops: float
    fp16_tflops: float
    fp8_tflops: float
    int8_tops: float
    int4_tops: float
    pcie_bw_gbs: float
    host_ram_gib: float
    cu_per_hr: float
    supports_bf16: bool = True
    supports_fp8: bool = False
    supports_int4_mxu: bool = False
    mfu_train_default: float = 0.42
    runtime_overhead_gib: float = 1.25


# Aligned with scripts/hunt_apex.py and src/trill/training/config.py!
_BUILTIN_HW_SPECS: Dict[str, TrainingHardwareSpec] = {
    "v6e1": TrainingHardwareSpec(
        key="v6e1",
        label="TPU v6e-1 (Trillium)",
        vendor="google",
        hbm_gib=31.24,
        usable_hbm_gib=29.5,
        hbm_bw_gbs=1638.0,
        bf16_tflops=918.0,
        fp16_tflops=918.0,
        fp8_tflops=918.0,    # Official Trillium spec: FP8 = 918 TFLOPS; INT8 = 1836 TOPS
        int8_tops=1836.0,
        int4_tops=3672.0,    # 918 * 4 (matches hardware.py!)
        pcie_bw_gbs=27.7,    # empirical pinned_host DMA
        host_ram_gib=172.0,
        cu_per_hr=7.1,
        supports_bf16=True,
        supports_fp8=True,
        supports_int4_mxu=True,
        mfu_train_default=0.48,
        runtime_overhead_gib=1.25,
    ),
    "v5e1": TrainingHardwareSpec(
        key="v5e1",
        label="TPU v5e-1",
        vendor="google",
        hbm_gib=15.75,
        usable_hbm_gib=14.5,
        hbm_bw_gbs=819.0,
        bf16_tflops=197.0,
        fp16_tflops=197.0,
        fp8_tflops=0.0,
        int8_tops=393.0,
        int4_tops=393.0,
        pcie_bw_gbs=14.0,
        host_ram_gib=47.0,
        cu_per_hr=3.43,
        supports_bf16=True,
        supports_fp8=False,
        supports_int4_mxu=False,
        mfu_train_default=0.44,
        runtime_overhead_gib=1.0,
    ),
    "h100": TrainingHardwareSpec(
        key="h100",
        label="NVIDIA H100 SXM5 80GB",
        vendor="nvidia",
        hbm_gib=74.5,
        usable_hbm_gib=71.0,
        hbm_bw_gbs=3350.0,
        bf16_tflops=989.0,
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        int8_tops=1979.0,
        int4_tops=0.0,
        pcie_bw_gbs=50.0,
        host_ram_gib=167.0,
        cu_per_hr=11.6,
        supports_bf16=True,
        supports_fp8=True,
        supports_int4_mxu=False,
        mfu_train_default=0.46,
        runtime_overhead_gib=2.0,
    ),
    "a100": TrainingHardwareSpec(
        key="a100",
        label="NVIDIA A100 40GB",
        vendor="nvidia",
        hbm_gib=37.2,
        usable_hbm_gib=35.0,
        hbm_bw_gbs=1555.0,
        bf16_tflops=312.0,
        fp16_tflops=312.0,
        fp8_tflops=0.0,
        int8_tops=624.0,
        int4_tops=1248.0,
        pcie_bw_gbs=25.0,
        host_ram_gib=83.5,
        cu_per_hr=9.59,
        supports_bf16=True,
        supports_fp8=False,
        supports_int4_mxu=False,
        mfu_train_default=0.42,
        runtime_overhead_gib=1.5,
    ),
    "a100_80": TrainingHardwareSpec(
        key="a100_80",
        label="NVIDIA A100 80GB",
        vendor="nvidia",
        hbm_gib=74.5,
        usable_hbm_gib=71.0,
        hbm_bw_gbs=2039.0,
        bf16_tflops=312.0,
        fp16_tflops=312.0,
        fp8_tflops=0.0,
        int8_tops=624.0,
        int4_tops=1248.0,
        pcie_bw_gbs=25.0,
        host_ram_gib=167.0,
        cu_per_hr=13.1,
        supports_bf16=True,
        supports_fp8=False,
        supports_int4_mxu=False,
        mfu_train_default=0.42,
        runtime_overhead_gib=1.5,
    ),
    "g4": TrainingHardwareSpec(
        key="g4",
        label="NVIDIA RTX PRO 6000 Blackwell (G4)",
        vendor="nvidia",
        hbm_gib=89.4,
        usable_hbm_gib=85.0,
        hbm_bw_gbs=1792.0,
        bf16_tflops=504.0,
        fp16_tflops=504.0,
        fp8_tflops=1008.0,
        int8_tops=1008.0,
        int4_tops=2016.0,
        pcie_bw_gbs=50.0,
        host_ram_gib=176.0,
        cu_per_hr=12.4,
        supports_bf16=True,
        supports_fp8=True,
        supports_int4_mxu=True,
        mfu_train_default=0.44,
        runtime_overhead_gib=2.0,
    ),
    "l4": TrainingHardwareSpec(
        key="l4",
        label="NVIDIA L4 24GB",
        vendor="nvidia",
        hbm_gib=22.4,
        usable_hbm_gib=20.5,
        hbm_bw_gbs=300.0,
        bf16_tflops=121.0,
        fp16_tflops=121.0,
        fp8_tflops=242.5,
        int8_tops=242.5,
        int4_tops=0.0,
        pcie_bw_gbs=24.0,
        host_ram_gib=53.0,
        cu_per_hr=2.73,
        supports_bf16=True,
        supports_fp8=True,
        supports_int4_mxu=False,
        mfu_train_default=0.38,
        runtime_overhead_gib=1.25,
    ),
    "t4": TrainingHardwareSpec(
        key="t4",
        label="NVIDIA T4 16GB",
        vendor="nvidia",
        hbm_gib=14.8,
        usable_hbm_gib=13.5,
        hbm_bw_gbs=320.0,
        bf16_tflops=0.0,     # No native BF16 tensor cores -> FP16 path
        fp16_tflops=65.0,
        fp8_tflops=0.0,
        int8_tops=130.0,
        int4_tops=260.0,
        pcie_bw_gbs=12.5,
        host_ram_gib=12.7,
        cu_per_hr=1.2,
        supports_bf16=False,
        supports_fp8=False,
        supports_int4_mxu=False,
        mfu_train_default=0.34,
        runtime_overhead_gib=1.0,
    ),
    "rtx5090": TrainingHardwareSpec(
        key="rtx5090",
        label="NVIDIA RTX 5090 32GB",
        vendor="nvidia",
        hbm_gib=30.5,
        usable_hbm_gib=29.0,
        hbm_bw_gbs=1792.0,
        bf16_tflops=209.5,
        fp16_tflops=209.5,
        fp8_tflops=838.0,
        int8_tops=419.0,
        int4_tops=1676.0,
        pcie_bw_gbs=50.0,
        host_ram_gib=64.0,
        cu_per_hr=0.0,
        supports_bf16=True,
        supports_fp8=True,
        supports_int4_mxu=True,
        mfu_train_default=0.40,
        runtime_overhead_gib=1.25,
    ),
    "rtx4090": TrainingHardwareSpec(
        key="rtx4090",
        label="NVIDIA RTX 4090 24GB",
        vendor="nvidia",
        hbm_gib=22.5,
        usable_hbm_gib=21.5,
        hbm_bw_gbs=1008.0,
        bf16_tflops=165.2,
        fp16_tflops=165.2,
        fp8_tflops=330.3,
        int8_tops=330.3,
        int4_tops=0.0,
        pcie_bw_gbs=25.0,
        host_ram_gib=64.0,
        cu_per_hr=0.0,
        supports_bf16=True,
        supports_fp8=True,
        supports_int4_mxu=False,
        mfu_train_default=0.38,
        runtime_overhead_gib=1.25,
    ),
    "rtx3090": TrainingHardwareSpec(
        key="rtx3090",
        label="NVIDIA RTX 3090 24GB",
        vendor="nvidia",
        hbm_gib=22.5,
        usable_hbm_gib=21.5,
        hbm_bw_gbs=936.0,
        bf16_tflops=71.0,
        fp16_tflops=71.0,
        fp8_tflops=0.0,
        int8_tops=142.0,
        int4_tops=284.0,
        pcie_bw_gbs=25.0,
        host_ram_gib=64.0,
        cu_per_hr=0.0,
        supports_bf16=True,
        supports_fp8=False,
        supports_int4_mxu=False,
        mfu_train_default=0.36,
        runtime_overhead_gib=1.25,
    ),
    "mi300x": TrainingHardwareSpec(
        key="mi300x",
        label="AMD Instinct MI300X 192GB",
        vendor="amd",
        hbm_gib=179.0,
        usable_hbm_gib=170.0,
        hbm_bw_gbs=5300.0,
        bf16_tflops=1307.4,
        fp16_tflops=1307.4,
        fp8_tflops=2614.9,
        int8_tops=2614.9,
        int4_tops=0.0,
        pcie_bw_gbs=50.0,
        host_ram_gib=256.0,
        cu_per_hr=0.0,
        supports_bf16=True,
        supports_fp8=True,
        supports_int4_mxu=False,
        mfu_train_default=0.42,
        runtime_overhead_gib=2.5,
    ),
    "cpu": TrainingHardwareSpec(
        key="cpu",
        label="Host CPU (Fallback)",
        vendor="cpu",
        hbm_gib=16.0,
        usable_hbm_gib=12.0,
        hbm_bw_gbs=51.2,
        bf16_tflops=2.0,
        fp16_tflops=1.0,
        fp8_tflops=0.0,
        int8_tops=4.0,
        int4_tops=4.0,
        pcie_bw_gbs=51.2,
        host_ram_gib=16.0,
        cu_per_hr=0.0,
        supports_bf16=True,
        supports_fp8=False,
        supports_int4_mxu=False,
        mfu_train_default=0.25,
        runtime_overhead_gib=0.5,
    ),
}

_ALIASES: Dict[str, str] = {
    "v6e": "v6e1",
    "v6e-1": "v6e1",
    "tpuv6e1": "v6e1",
    "trillium": "v6e1",
    "v5e": "v5e1",
    "v5e-1": "v5e1",
    "tpuv5e1": "v5e1",
    "h100-80": "h100",
    "h100_80": "h100",
    "a100-40": "a100",
    "a100_40": "a100",
    "a100-80": "a100_80",
    "a100_80": "a100_80",
    "rtx_pro_6000": "g4",
    "blackwell": "g4",
    "rtx_5090": "rtx5090",
    "rtx_4090": "rtx4090",
    "rtx_3090": "rtx3090",
    "rocm_mi300x": "mi300x",
    "rocm": "mi300x",
}


def resolve_hardware_spec(target: str) -> TrainingHardwareSpec:
    """Resolve accelerator ID (canonical or alias) from ``backends.hardware`` or built-in registry."""
    raw = target.strip().lower().replace(" ", "_")
    key = _ALIASES.get(raw, raw.replace("-", "").replace("_", ""))
    key = _ALIASES.get(key, key)

    # Live import from trill.backends.hardware (exact AcceleratorProfile contract!)
    try:
        from trill.backends.hardware import HARDWARE_PROFILES, get_hardware_profile

        prof = get_hardware_profile(key) if key in HARDWARE_PROFILES else None
        if prof is not None:
            bf16 = float(prof.peak_bf16_tflops)
            fp16 = float(prof.peak_fp16_tflops)
            fp8 = float(prof.peak_fp8_tflops)
            int8 = float(prof.peak_int8_tops)
            int4 = float(prof.peak_int4_tops)
            return TrainingHardwareSpec(
                key=prof.key,
                label=prof.label,
                vendor=prof.vendor,
                hbm_gib=float(prof.memory_gib),
                usable_hbm_gib=float(prof.usable_memory_gib),
                hbm_bw_gbs=float(prof.memory_bw_gbs),
                bf16_tflops=bf16,
                fp16_tflops=fp16,
                fp8_tflops=fp8,
                int8_tops=int8,
                int4_tops=int4,
                pcie_bw_gbs=float(prof.pcie_bw_gbs),
                host_ram_gib=float(prof.default_host_ram_gib),
                cu_per_hr=float(prof.colab_cu_per_hr),
                supports_bf16=bool(bf16 > 0.0 and "bf16" in prof.supported_dtypes),
                supports_fp8=bool(prof.supports_fp8),
                supports_int4_mxu=bool(prof.supports_int4_mxu),
                mfu_train_default=_BUILTIN_HW_SPECS[key].mfu_train_default if key in _BUILTIN_HW_SPECS else 0.40,
                runtime_overhead_gib=_BUILTIN_HW_SPECS[key].runtime_overhead_gib if key in _BUILTIN_HW_SPECS else 1.5,
            )
    except Exception:
        pass

    if key in _BUILTIN_HW_SPECS:
        return _BUILTIN_HW_SPECS[key]
    raise KeyError(f"Unknown hardware target {target!r}. Valid: {sorted(_BUILTIN_HW_SPECS)}")


def list_hardware_keys() -> Tuple[str, ...]:
    return ALL_DEFAULT_TARGETS


# ---------------------------------------------------------------------------
# Model & Training Workload Specs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelRooflineSpec:
    """Architecture summary for training roofline planning."""

    params_b: float
    active_params_b: Optional[float] = None
    hidden_size: Optional[int] = None
    num_hidden_layers: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_key_value_heads: Optional[int] = None
    intermediate_size: Optional[int] = None
    vocab_size: int = 128256
    num_experts: int = 1
    num_experts_per_tok: int = 1

    def resolved(self) -> Dict[str, float]:
        p = max(0.001, float(self.params_b))
        active = float(self.active_params_b) if self.active_params_b is not None else p
        active = min(p, max(0.001, active))

        # Infer reasonable transformer dimensions if omitted (scaled to params_b)
        if self.hidden_size is None or self.num_hidden_layers is None:
            if p <= 0.5:
                h, l = 1024, 24
            elif p <= 1.8:
                h, l = 2048, 24
            elif p <= 4.0:
                h, l = 2560, 32
            elif p <= 10.0:
                h, l = 4096, 32
            elif p <= 20.0:
                h, l = 5120, 40
            elif p <= 40.0:
                h, l = 6144, 48
            elif p <= 80.0:
                h, l = 8192, 80
            else:
                h, l = 12288, 96
        else:
            h = int(self.hidden_size)
            l = int(self.num_hidden_layers)

        nh = int(self.num_attention_heads) if self.num_attention_heads is not None else max(1, h // 128)
        nkv = int(self.num_key_value_heads) if self.num_key_value_heads is not None else max(1, min(8, nh))
        hd = max(16, h // max(1, nh))
        inter = int(self.intermediate_size) if self.intermediate_size is not None else int(round(h * 8 / 3))
        vocab = int(self.vocab_size)
        return {
            "total_params": p * 1e9,
            "active_params": active * 1e9,
            "hidden": float(h),
            "layers": float(l),
            "n_heads": float(nh),
            "n_kv": float(nkv),
            "head_dim": float(hd),
            "inter": float(inter),
            "vocab": float(vocab),
            "num_experts": float(max(1, self.num_experts)),
            "top_k": float(max(1, self.num_experts_per_tok)),
        }


@dataclass(frozen=True)
class TrainingMemoryBreakdown:
    total_params: int
    active_params: int
    trainable_params: int
    weights_gib: float
    master_weights_gib: float
    grads_gib: float
    optimizer_state_gib: float
    activations_gib: float
    logits_gib: float
    reference_model_gib: float
    kv_rollout_gib: float
    runtime_overhead_gib: float
    host_offloaded_gib: float
    device_total_gib: float
    hbm_budget_gib: float
    fits_in_memory: bool
    headroom_gib: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingPlan:
    target: str
    label: str
    task: TrainingTask
    precision: TrainingPrecision
    optimizer: TrainingOptimizer
    remat: RematPolicy
    microbatch_size: int
    grad_accum_steps: int
    global_batch_size: int
    seq_len: int
    lora_rank: int
    galore_rank: int
    host_offload_fraction: float
    memory: TrainingMemoryBreakdown
    flops_per_token: float
    train_tokens_per_sec: float
    train_tokens_per_cu: Optional[float]
    cu_per_million_tokens: Optional[float]
    hours_to_target_tokens: float
    cu_to_target_tokens: Optional[float]
    bottleneck: str
    fits_in_memory: bool
    recommendations: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["memory"] = self.memory.to_dict()
        d["recommendations"] = list(self.recommendations)
        return d


# ---------------------------------------------------------------------------
# Analytical Memory & Roofline Helpers
# ---------------------------------------------------------------------------

def _weight_bytes_per_param(precision: TrainingPrecision) -> float:
    if precision == "fp32":
        return 4.0
    if precision in ("bf16", "fp16"):
        return 2.0
    if precision == "fp8":
        return 1.0625  # E4M3 + block scale overhead
    if precision in ("w4a8", "qlora_int4"):
        return 0.5625  # 4-bit + group scale/zero overhead
    return 2.0


def _trainable_param_count(dims: Dict[str, float], task: TrainingTask, lora_rank: int) -> int:
    total = int(dims["total_params"])
    if task in ("pretrain", "sft_full"):
        return total
    # PEFT fraction for lora/dora/qlora; alignment tasks use LoRA by default if oversized or full if tiny
    h = dims["hidden"]
    l = dims["layers"]
    nh = dims["n_heads"]
    nkv = dims["n_kv"]
    hd = dims["head_dim"]
    inter = dims["inter"]
    r = float(max(1, lora_rank))
    attn_lora = r * (h + nh * hd) + 2.0 * r * (h + nkv * hd) + r * (nh * hd + h)
    ffn_lora = 3.0 * r * (h + inter)
    peft_params = int(l * (attn_lora + ffn_lora))
    if task == "dora":
        peft_params += int(l * (nh * hd + 2.0 * nkv * hd + h + 2.0 * inter + h))
    # Cap at total_params for ultra-tiny toy models
    return min(total, max(1, peft_params))


def _optimizer_state_bytes(
    dims: Dict[str, float],
    trainable_params: int,
    optimizer: TrainingOptimizer,
    galore_rank: int,
) -> float:
    tp = float(trainable_params)
    if optimizer == "adamw":
        return tp * 8.0                 # m + v in FP32
    if optimizer == "adamw_8bit":
        return tp * 2.125               # blockwise INT8 m + v + scales (4x smaller!)
    if optimizer == "lion":
        return tp * 4.0                 # single FP32 momentum
    if optimizer == "muon":
        return tp * 4.4                 # momentum + tiny 1D fallback margin
    if optimizer == "adafactor":
        return tp * 0.6                 # factored row/col second moments
    if optimizer == "galore_muon":
        # Compact projected subspace: total state ~= r * (m + n) per 2D matrix << 2*m*n (AdamW)!
        h = dims["hidden"]
        r = float(max(1, galore_rank))
        # Compression ratio across square-ish transformer matrices: r * (m + n) / (m * n) = 2r / d
        geom_ratio = min(1.0, (2.0 * r) / max(h, 1.0))
        # 85% of trainable params are 2D projections (projected), 15% are embeds/norms/1D (AdamW fallback)
        proj_bytes = (0.85 * tp) * (4.0 * geom_ratio)
        fallback_bytes = (0.15 * tp) * 8.0
        return proj_bytes + fallback_bytes
    return tp * 8.0


def _compute_memory_breakdown(
    spec: TrainingHardwareSpec,
    dims: Dict[str, float],
    *,
    task: TrainingTask,
    precision: TrainingPrecision,
    optimizer: TrainingOptimizer,
    remat: RematPolicy,
    microbatch_size: int,
    seq_len: int,
    lora_rank: int,
    galore_rank: int,
    host_offload_fraction: float,
    group_size: int = 4,
    max_new_tokens: int = 256,
    kv_bytes_per_elem: float = 0.5,  # TurboQuant-WH INT4 KV default!
    precompute_ref: bool = True,
    chunk_ce_size: int = 256,
) -> TrainingMemoryBreakdown:
    gib = float(1024**3)
    total_p = int(dims["total_params"])
    active_p = int(dims["active_params"])
    trainable_p = _trainable_param_count(dims, task, lora_rank)
    is_peft = task not in ("pretrain", "sft_full")

    # Base weights
    w_bpp = _weight_bytes_per_param("qlora_int4" if task == "qlora" else precision)
    base_bytes = float(total_p) * w_bpp
    adp_bytes = (float(trainable_p) * 2.0) if is_peft else 0.0
    weights_gib = (base_bytes + adp_bytes) / gib

    # Master weights (FP32 for trainable params when not already FP32)
    master_gib = (float(trainable_p) * 4.0 / gib) if precision != "fp32" else 0.0

    # Gradients
    grad_bpp = 4.0 if precision == "fp32" else 2.0
    grads_gib = (float(trainable_p) * grad_bpp) / gib

    # Optimizer states
    opt_gib = _optimizer_state_bytes(dims, trainable_p, optimizer, galore_rank) / gib

    # Activations
    b = float(max(1, microbatch_size))
    t = float(max(1, seq_len))
    h = dims["hidden"]
    l = dims["layers"]
    inter = dims["inter"]
    nh = dims["n_heads"]
    act_bpp = 4.0 if precision == "fp32" else 2.0
    if remat == "none":
        act_bytes = l * b * t * (10.0 * h + 4.0 * inter + 2.0 * nh * t) * act_bpp
    elif remat == "selective":
        act_bytes = l * b * t * (4.0 * h + inter) * act_bpp
    elif remat == "nothing_saveable":
        act_bytes = l * b * t * h * act_bpp + b * t * (6.0 * h + 2.0 * inter) * act_bpp
    else:  # "full"
        act_bytes = l * b * t * h * act_bpp + b * t * (10.0 * h + 4.0 * inter) * act_bpp
    activations_gib = act_bytes / gib

    # Chunked cross-entropy logits buffer: O(chunk * vocab)
    v = dims["vocab"]
    logits_gib = (min(b * t, float(chunk_ce_size)) * v * 4.0 * 2.0) / gib

    # Reference model residency
    if task == "dpo" and not precompute_ref:
        ref_gib = weights_gib
    elif task in ("grpo", "spec_grpo") and not precompute_ref:
        ref_gib = (base_bytes / gib) if is_peft else weights_gib
    else:
        ref_gib = 0.0

    # KV rollout buffer for online GRPO / Spec-GRPO
    if task in ("grpo", "spec_grpo"):
        n_kv = dims["n_kv"]
        hd = dims["head_dim"]
        roll_len = t + float(max(1, max_new_tokens))
        kv_bytes = float(max(1, group_size)) * roll_len * 2.0 * l * n_kv * hd * kv_bytes_per_elem
        kv_rollout_gib = kv_bytes / gib
    else:
        kv_rollout_gib = 0.0

    # Host offloading moves fraction of optimizer states (+ inactive MoE base weights if needed)
    offload_f = min(0.95, max(0.0, float(host_offload_fraction)))
    offloadable = opt_gib + master_gib * 0.5 + (weights_gib * 0.6 if dims["num_experts"] > 1 else 0.0)
    host_offloaded_gib = offloadable * offload_f
    # Keep within host RAM sanity
    host_offloaded_gib = min(host_offloaded_gib, spec.host_ram_gib * 0.85)

    overhead_gib = spec.runtime_overhead_gib
    device_total = (
        weights_gib
        + master_gib
        + grads_gib
        + opt_gib
        + activations_gib
        + logits_gib
        + ref_gib
        + kv_rollout_gib
        + overhead_gib
        - host_offloaded_gib
    )
    device_total = max(overhead_gib, device_total)
    # usable_hbm_gib already excludes driver/XLA reserve (matches hardware.py — no double discount!)
    budget_gib = spec.usable_hbm_gib
    headroom = budget_gib - device_total
    return TrainingMemoryBreakdown(
        total_params=total_p,
        active_params=active_p,
        trainable_params=trainable_p,
        weights_gib=round(weights_gib, 4),
        master_weights_gib=round(master_gib, 4),
        grads_gib=round(grads_gib, 4),
        optimizer_state_gib=round(opt_gib, 4),
        activations_gib=round(activations_gib, 4),
        logits_gib=round(logits_gib, 4),
        reference_model_gib=round(ref_gib, 4),
        kv_rollout_gib=round(kv_rollout_gib, 4),
        runtime_overhead_gib=round(overhead_gib, 4),
        host_offloaded_gib=round(host_offloaded_gib, 4),
        device_total_gib=round(device_total, 4),
        hbm_budget_gib=round(budget_gib, 4),
        fits_in_memory=(device_total <= budget_gib),
        headroom_gib=round(headroom, 4),
    )


def estimate_model_flops_per_token(
    dims: Dict[str, float],
    *,
    task: TrainingTask,
    seq_len: int,
    remat: RematPolicy,
    trainable_params: int,
) -> float:
    """Analytical FLOPs per training token (fwd + bwd + attention + remat overhead)."""
    n_act = dims["active_params"]
    l = dims["layers"]
    h = dims["hidden"]
    s = float(max(1, seq_len))

    # Core linear FLOPs per token: 6*N for full fwd+bwd; ~4*N + 2*N_train for PEFT
    if task in ("pretrain", "sft_full"):
        linear_flops = 6.0 * n_act
    else:
        linear_flops = 4.0 * n_act + 2.0 * float(trainable_params)

    # Attention FLOPs term: 12 * L * H * S (full fwd+bwd with QK^T and PV)
    attn_flops = 12.0 * l * h * s * 0.5  # causal mask cuts effective pairs by 0.5x
    total = linear_flops + attn_flops

    # Full activation checkpointing recomputes 1 extra forward pass (+2 * N_act)
    if remat in ("full", "nothing_saveable"):
        total += 2.0 * n_act + attn_flops * 0.33
    elif remat == "selective":
        total += 0.5 * n_act

    # Preference alignment processes chosen + rejected pairs (~2x tokens per step)
    if task in ("dpo", "orpo", "simpo"):
        total *= 2.0
    return total


def _peak_tflops_for_precision(spec: TrainingHardwareSpec, precision: TrainingPrecision) -> float:
    if precision == "fp32":
        return max(0.5, spec.bf16_tflops * 0.15 if spec.vendor != "cpu" else spec.bf16_tflops)
    if precision == "fp16":
        return spec.fp16_tflops
    if precision == "bf16":
        return spec.bf16_tflops if spec.supports_bf16 else spec.fp16_tflops
    if precision == "fp8":
        return spec.fp8_tflops if spec.supports_fp8 else spec.bf16_tflops
    if precision in ("w4a8", "qlora_int4"):
        if spec.supports_int4_mxu and spec.int4_tops > 0.0:
            # Dual int4 activation halves (x_hi, x_lo in [-119,+119]) consume 2 i4 rows/token!
            eff_w4a8 = min(spec.int4_tops * 0.5, spec.int8_tops or spec.int4_tops * 0.5)
            return eff_w4a8
        return spec.bf16_tflops if spec.supports_bf16 else spec.fp16_tflops
    return spec.bf16_tflops


def _estimate_throughput(
    spec: TrainingHardwareSpec,
    dims: Dict[str, float],
    mem: TrainingMemoryBreakdown,
    *,
    task: TrainingTask,
    precision: TrainingPrecision,
    remat: RematPolicy,
    seq_len: int,
    microbatch_size: int,
    host_offload_fraction: float,
    group_size: int = 4,
    max_new_tokens: int = 256,
    spec_speedup_x: float = 2.6,
) -> Tuple[float, float, str]:
    """Return ``(train_tokens_per_sec, flops_per_token, bottleneck_label)``."""
    flops_tok = estimate_model_flops_per_token(
        dims,
        task=task,
        seq_len=seq_len,
        remat=remat,
        trainable_params=mem.trainable_params,
    )
    peak_flops = _peak_tflops_for_precision(spec, precision) * 1e12

    # Microbatch scaling penalty for tiny batches (MXU / tensor core under-utilization)
    mb_eff = min(1.0, 0.58 + 0.42 * (1.0 - math.exp(-float(microbatch_size) / 3.0)))
    mfu = spec.mfu_train_default * mb_eff
    compute_tps = (peak_flops * mfu) / max(flops_tok, 1.0)

    # HBM bandwidth bound for optimizer + weight step per global batch
    bytes_per_tok = (
        (mem.weights_gib + mem.optimizer_state_gib * 0.25 + mem.grads_gib * 0.5)
        * (1024**3)
        / max(float(microbatch_size * seq_len), 1.0)
    )
    bw_tps = (spec.hbm_bw_gbs * 1e9 * 0.72) / max(bytes_per_tok, 1.0)

    # PCIe host-offload round-trip penalty (if host offloading is enabled)
    if host_offload_fraction > 0.0 and mem.host_offloaded_gib > 0.0:
        offload_bytes_s = mem.host_offloaded_gib * (1024**3) * 2.0
        step_toks = float(max(1, microbatch_size * seq_len))
        pcie_tps = (spec.pcie_bw_gbs * 1e9 * 0.85 * step_toks) / max(offload_bytes_s, 1.0)
    else:
        pcie_tps = float("inf")

    if compute_tps <= bw_tps and compute_tps <= pcie_tps:
        train_tps = compute_tps
        bottleneck = "compute"
    elif bw_tps <= pcie_tps:
        train_tps = bw_tps
        bottleneck = "memory_bandwidth"
    else:
        train_tps = pcie_tps
        bottleneck = "pcie_offload"

    # Online GRPO / Spec-GRPO accounts for rollout decode latency directly!
    if task in ("grpo", "spec_grpo"):
        total_rollout_toks = float(max(1, group_size * max_new_tokens))
        # Apples-to-apples precision: both grpo and spec_grpo use the SAME weight precision!
        w_bpp = _weight_bytes_per_param(precision)
        active_bytes = dims["active_params"] * w_bpp
        decode_tok_s = (spec.hbm_bw_gbs * 1e9 * 0.68) / max(active_bytes, 1.0)
        # Parallel across group_size shares weight reads!
        group_batch_gain = min(float(group_size), 2.5)
        rollout_time_s = total_rollout_toks / max(decode_tok_s * group_batch_gain, 1e-3)
        if task == "spec_grpo":
            rollout_time_s /= max(1.0, float(spec_speedup_x))
        update_time_s = total_rollout_toks / max(train_tps, 1e-3)
        total_time_s = rollout_time_s + update_time_s
        train_tps = total_rollout_toks / max(total_time_s, 1e-9)
        if rollout_time_s > update_time_s:
            bottleneck = "rollout_decode"

    if not mem.fits_in_memory:
        bottleneck = "oom"

    return max(0.01, train_tps), flops_tok, bottleneck


def _precision_candidates(spec: TrainingHardwareSpec, task: TrainingTask) -> List[TrainingPrecision]:
    if task == "qlora":
        return ["qlora_int4"]
    if spec.vendor == "cpu":
        return ["bf16", "fp32"]
    cands: List[TrainingPrecision] = []
    if spec.supports_int4_mxu and task in ("lora", "dora", "spec_grpo", "grpo", "dpo", "orpo", "simpo"):
        cands.append("w4a8")
    if spec.supports_fp8:
        cands.append("fp8")
    cands.append("bf16" if spec.supports_bf16 else "fp16")
    return cands


def _optimizer_candidates(task: TrainingTask) -> List[TrainingOptimizer]:
    if task in ("pretrain", "sft_full"):
        return ["galore_muon", "adamw_8bit", "adafactor", "adamw"]
    return ["galore_muon", "adamw", "adamw_8bit", "adafactor"]


def plan_training(
    target: str,
    model: ModelRooflineSpec,
    task: TrainingTask,
    *,
    seq_len: int = 2048,
    global_batch_size: int = 32,
    target_tokens: float = 1e8,
    lora_rank: int = 16,
    galore_rank: int = 128,
    group_size: int = 4,
    max_new_tokens: int = 256,
    spec_speedup_x: float = 2.6,
    objective: Literal["max_throughput", "max_roi_per_cu"] = "max_roi_per_cu",
    allow_host_offload: bool = True,
) -> TrainingPlan:
    """Select the optimal feasible training config for ``target`` under HBM/VRAM constraints."""
    spec = resolve_hardware_spec(target)
    dims = model.resolved()
    if task not in ALL_TRAINING_TASKS:
        raise ValueError(f"Unknown training task {task!r}. Valid: {ALL_TRAINING_TASKS}")

    precs = _precision_candidates(spec, task)
    opts = _optimizer_candidates(task)
    remats: Tuple[RematPolicy, ...] = ("none", "selective", "full", "nothing_saveable")
    offloads: Tuple[float, ...] = (0.0, 0.5, 0.85) if allow_host_offload else (0.0,)
    mbs = [mb for mb in (16, 8, 4, 2, 1) if mb <= max(1, global_batch_size)] or [1]

    best_feasible: Optional[TrainingPlan] = None
    best_score = -1.0

    for offload in offloads:
        for prec in precs:
            for opt in opts:
                for remat in remats:
                    for mb in mbs:
                        mem = _compute_memory_breakdown(
                            spec,
                            dims,
                            task=task,
                            precision=prec,
                            optimizer=opt,
                            remat=remat,
                            microbatch_size=mb,
                            seq_len=seq_len,
                            lora_rank=lora_rank,
                            galore_rank=galore_rank,
                            host_offload_fraction=offload,
                            group_size=group_size,
                            max_new_tokens=max_new_tokens,
                        )
                        if not mem.fits_in_memory:
                            continue
                        tps, flops_tok, bottleneck = _estimate_throughput(
                            spec,
                            dims,
                            mem,
                            task=task,
                            precision=prec,
                            remat=remat,
                            seq_len=seq_len,
                            microbatch_size=mb,
                            host_offload_fraction=offload,
                            group_size=group_size,
                            max_new_tokens=max_new_tokens,
                            spec_speedup_x=spec_speedup_x,
                        )
                        score = tps
                        if objective == "max_roi_per_cu" and spec.cu_per_hr > 0.0:
                            score = (tps * 3600.0) / spec.cu_per_hr
                        if score > best_score:
                            best_score = score
                            ga = max(1, math.ceil(global_batch_size / mb))
                            t_per_cu = (tps * 3600.0 / spec.cu_per_hr) if spec.cu_per_hr > 0.0 else None
                            cu_per_m = (1e6 / t_per_cu) if t_per_cu else None
                            hrs = float(target_tokens) / max(tps * 3600.0, 1e-6)
                            cu_tgt = (hrs * spec.cu_per_hr) if spec.cu_per_hr > 0.0 else None
                            recs = _build_recommendations(
                                spec, task, prec, opt, remat, offload, mem, bottleneck
                            )
                            best_feasible = TrainingPlan(
                                target=spec.key,
                                label=spec.label,
                                task=task,
                                precision=prec,
                                optimizer=opt,
                                remat=remat,
                                microbatch_size=mb,
                                grad_accum_steps=ga,
                                global_batch_size=mb * ga,
                                seq_len=seq_len,
                                lora_rank=lora_rank if task not in ("pretrain", "sft_full") else 0,
                                galore_rank=galore_rank if opt == "galore_muon" else 0,
                                host_offload_fraction=offload,
                                memory=mem,
                                flops_per_token=flops_tok,
                                train_tokens_per_sec=round(tps, 2),
                                train_tokens_per_cu=round(t_per_cu, 2) if t_per_cu is not None else None,
                                cu_per_million_tokens=round(cu_per_m, 4) if cu_per_m is not None else None,
                                hours_to_target_tokens=round(hrs, 4),
                                cu_to_target_tokens=round(cu_tgt, 4) if cu_tgt is not None else None,
                                bottleneck=bottleneck,
                                fits_in_memory=True,
                                recommendations=recs,
                            )
        # Prefer zero-offload feasible configurations first!
        if best_feasible is not None and offload == 0.0:
            break

    if best_feasible is not None:
        return best_feasible

    # Fallback: emit smallest-footprint OOM plan with concrete actionable guidance
    fb_prec: TrainingPrecision = "qlora_int4" if task == "qlora" else precs[0]
    fb_offload = 0.85 if allow_host_offload else 0.0
    mem = _compute_memory_breakdown(
        spec,
        dims,
        task=task,
        precision=fb_prec,
        optimizer="adafactor",
        remat="nothing_saveable",
        microbatch_size=1,
        seq_len=seq_len,
        lora_rank=max(8, lora_rank),
        galore_rank=galore_rank,
        host_offload_fraction=fb_offload,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
    )
    tps, flops_tok, bottleneck = _estimate_throughput(
        spec,
        dims,
        mem,
        task=task,
        precision=fb_prec,
        remat="nothing_saveable",
        seq_len=seq_len,
        microbatch_size=1,
        host_offload_fraction=fb_offload,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        spec_speedup_x=spec_speedup_x,
    )
    t_per_cu = (tps * 3600.0 / spec.cu_per_hr) if spec.cu_per_hr > 0.0 else None
    cu_per_m = (1e6 / t_per_cu) if t_per_cu else None
    hrs = float(target_tokens) / max(tps * 3600.0, 1e-6)
    cu_tgt = (hrs * spec.cu_per_hr) if spec.cu_per_hr > 0.0 else None
    recs = (
        f"OOM on {spec.label}: needs {mem.device_total_gib:.1f} GiB vs {mem.hbm_budget_gib:.1f} GiB usable.",
        "Switch to QLoRA (4-bit Walsh-Hadamard base) + GaLore-Muon or Adafactor.",
        "Reduce seq_len, lower microbatch/group_size, or scale to multi-chip FSDP / G4 / H100 / MI300X.",
    )
    return TrainingPlan(
        target=spec.key,
        label=spec.label,
        task=task,
        precision=fb_prec,
        optimizer="adafactor",
        remat="nothing_saveable",
        microbatch_size=1,
        grad_accum_steps=max(1, global_batch_size),
        global_batch_size=max(1, global_batch_size),
        seq_len=seq_len,
        lora_rank=lora_rank if task not in ("pretrain", "sft_full") else 0,
        galore_rank=0,
        host_offload_fraction=fb_offload,
        memory=mem,
        flops_per_token=flops_tok,
        train_tokens_per_sec=round(tps, 2),
        train_tokens_per_cu=round(t_per_cu, 2) if t_per_cu is not None else None,
        cu_per_million_tokens=round(cu_per_m, 4) if cu_per_m is not None else None,
        hours_to_target_tokens=round(hrs, 4),
        cu_to_target_tokens=round(cu_tgt, 4) if cu_tgt is not None else None,
        bottleneck=bottleneck,
        fits_in_memory=False,
        recommendations=recs,
    )


def _build_recommendations(
    spec: TrainingHardwareSpec,
    task: TrainingTask,
    precision: TrainingPrecision,
    optimizer: TrainingOptimizer,
    remat: RematPolicy,
    offload: float,
    mem: TrainingMemoryBreakdown,
    bottleneck: str,
) -> Tuple[str, ...]:
    recs: List[str] = []
    if spec.key == "v6e1" and precision == "w4a8":
        recs.append("Use Walsh-Hadamard W4A8 with strict [-119, +119] activation guard on Trillium INT4 MXU.")
    if optimizer == "galore_muon":
        recs.append("GaLore-Muon slashes 2D optimizer state HBM while preserving subspace spectral conditioning.")
    if task == "spec_grpo":
        recs.append("Enable ZeroCopyAdapterSync + Suffix/N-gram speculative rollouts for exact zero-bias RLVR.")
    if remat in ("full", "nothing_saveable"):
        recs.append(f"Activation checkpointing (remat='{remat}') active; headroom={mem.headroom_gib:.2f} GiB.")
    if offload > 0.0:
        recs.append(f"Host offload ({offload:.0%}) enabled via pinned DMA; expect PCIe overhead.")
    if bottleneck == "rollout_decode":
        recs.append("Rollout decode dominates step time — increase draft window K or TurboQuant-WH KV compression.")
    elif bottleneck == "compute":
        recs.append("Compute-bound (optimal MXU/Tensor Core regime) — increase microbatch if headroom allows.")
    return tuple(recs)


def compare_training_targets(
    model: ModelRooflineSpec,
    task: TrainingTask,
    *,
    targets: Optional[Sequence[str]] = None,
    seq_len: int = 2048,
    global_batch_size: int = 32,
    target_tokens: float = 1e8,
    sort_by: Literal["train_tokens_per_cu", "train_tokens_per_sec"] = "train_tokens_per_cu",
    **kwargs: Any,
) -> List[TrainingPlan]:
    """Plan and rank multiple accelerators for the same model & training task."""
    tlist = list(targets) if targets is not None else list(ALL_DEFAULT_TARGETS)
    plans = [
        plan_training(
            t,
            model,
            task,
            seq_len=seq_len,
            global_batch_size=global_batch_size,
            target_tokens=target_tokens,
            **kwargs,
        )
        for t in tlist
    ]
    if sort_by == "train_tokens_per_cu":
        plans.sort(
            key=lambda p: (
                1 if p.fits_in_memory else 0,
                p.train_tokens_per_cu if p.train_tokens_per_cu is not None else -1.0,
                p.train_tokens_per_sec,
            ),
            reverse=True,
        )
    else:
        plans.sort(
            key=lambda p: (1 if p.fits_in_memory else 0, p.train_tokens_per_sec),
            reverse=True,
        )
    return plans


__all__ = [
    "ALL_TRAINING_TASKS",
    "COLAB_TARGETS",
    "ALL_DEFAULT_TARGETS",
    "TrainingHardwareSpec",
    "ModelRooflineSpec",
    "TrainingMemoryBreakdown",
    "TrainingPlan",
    "resolve_hardware_spec",
    "list_hardware_keys",
    "estimate_model_flops_per_token",
    "plan_training",
    "compare_training_targets",
]
