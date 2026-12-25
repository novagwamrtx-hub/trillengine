"""Universal Colab Unit Economy Auto-Pilot & Workload-to-Accelerator ROI Optimizer.

Evaluates all 7 Google Colab accelerator targets (``v6e1``, ``h100``, ``a100``,
``g4``, ``l4``, ``v5e1``, ``t4``) plus optional local/cloud GPUs (``rtx5090``,
``rtx4090``, ``rtx3090``, ``mi300x``, ``cpu``) for any inference or training
workload, computing:

  - Roofline-derived ``tok_per_sec``, ``tok_s_per_cu``, ``tok_per_cu``
  - Training ``train_tokens_per_sec`` and ``train_tokens_per_cu``
  - Estimated TTFT (ms), HBM/VRAM utilization, and MoE host-tier spill
  - Max context window capacity with vs. without TurboQuant-WH KV compression
  - Availability- / wait-time-adjusted ROI using optional Thompson-Sampling
    priors compatible with ``scripts/hunt_apex.py`` 7x24 Bayesian heatmaps
  - Ready-to-apply TrillEngine runtime, training, and hunter configuration dicts

Zero external dependencies beyond Python's standard library. Safely consults
``trill.backends`` when available and falls back cleanly to canonical built-in
hardware constants when running standalone.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal, Mapping, Sequence

# ---------------------------------------------------------------------------
# Constants & Canonical Hardware Table
# ---------------------------------------------------------------------------

COLAB_TARGETS: tuple[str, ...] = (
    "v6e1",
    "h100",
    "a100",
    "g4",
    "l4",
    "v5e1",
    "t4",
)

LOCAL_TARGETS: tuple[str, ...] = (
    "rtx5090",
    "rtx4090",
    "rtx3090",
    "mi300x",
    "cpu",
)

TRAINING_TASKS: tuple[str, ...] = (
    "pretrain",
    "sft_full",
    "lora",
    "dora",
    "qlora",
    "dpo",
    "grpo",
    "spec_grpo",
)

OBJECTIVES: tuple[str, ...] = (
    "max_roi_per_cu",
    "max_throughput",
    "min_cost",
    "min_wait_adjusted_roi",
)

_GIB_BYTES = float(1024**3)
_BYTES_PER_PARAM_BY_QUANT: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp32": 4.0,
    "fp8": 1.02,
    "fp8_b128": 1.02,
    "fp8_e4m3": 1.02,
    "int8": 1.02,
    "int8_row": 1.02,
    "w8a8": 1.02,
    "int4": 0.55,
    "w4_g128": 0.55,
    "w4a8": 0.55,
    "w4a16": 0.55,
    "muse_int4_g256": 0.53,
    "mxfp4": 0.56,
    "mxfp4_g32": 0.56,
    "nvfp4": 0.58,
    "nvfp4_g16": 0.58,
    "qlora": 0.55,
    "w2_g128": 0.30,
}

# Amortized bytes per KV element (per scalar of K or V), aligned with Canonical Spec v1.0:
# BF16 baseline = 16.0 b/el (2.0 B/el)
# fp8_wh = 8.06 b/el (1.98x), int4_wh = 4.125 b/el (3.88x), polar_int4 = 4.125 b/el (3.88x),
# polar_int3 = 3.125 b/el (5.12x), qjl_int4_1bit = 5.25 b/el (3.05x),
# qjl_int3_1bit = 4.25 b/el (3.76x), qjl_int2_1bit = 3.25 b/el (4.92x).
_KV_BYTES_PER_ELEM: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp32": 4.0,
    "int8": 8.25 / 8.0,
    "fp8": 8.06 / 8.0,
    "fp8_e4m3": 8.06 / 8.0,
    "fp8_wh": 8.06 / 8.0,
    "fp8_ds_mla": 8.06 / 8.0,
    "int4": 4.25 / 8.0,
    "int4_wh": 4.125 / 8.0,
    "polar_int4": 4.125 / 8.0,
    "polar_int3": 3.125 / 8.0,
    "qjl_int4_1bit": 5.25 / 8.0,
    "qjl_int3_1bit": 4.25 / 8.0,
    "qjl_int2_1bit": 3.25 / 8.0,
    "turbo_int4": 4.125 / 8.0,
    "turbo_3_1bit": 4.25 / 8.0,
}


@dataclass(frozen=True)
class AutopilotAccelSpec:
    """Canonical accelerator spec aligned with ``hunt_apex.py`` and ``trill.backends``."""

    key: str
    label: str
    kind: Literal["tpu", "gpu", "cpu"]
    is_colab: bool
    is_local: bool
    rank: int
    memory_gib: float
    usable_memory_gib: float
    memory_bw_gbs: float
    bf16_tflops: float
    fp8_tflops: float
    int8_tops: float
    int4_tops: float
    pcie_bw_gbs: float
    host_ram_gib: float
    est_cu_per_hr: float
    m_pad: int
    supports_native_fp8: bool
    supports_w4a8_i4_dot: bool
    supports_pallas_rpa: bool
    launch_overhead_ms: float
    default_prior_avail: float
    bw_eff_decode: float = 0.72
    compute_eff_prefill: float = 0.58
    compute_eff_train: float = 0.46


# Canonical catalog aligned with trill.backends.HARDWARE_PROFILES,
# scripts/hunt_apex.py CU/hr rates, and src/trill/config.py.
# Note: `usable_memory_gib` already reserves the ~5-6% runtime safety margin
# (matching ~0.94 * memory_gib on TPU v6e-1 = 29.5 GiB). Do NOT double-discount!
ACCELERATOR_SPECS: dict[str, AutopilotAccelSpec] = {
    "v6e1": AutopilotAccelSpec(
        key="v6e1",
        label="TPU v6e-1 (Trillium)",
        kind="tpu",
        is_colab=True,
        is_local=False,
        rank=0,
        memory_gib=31.24,
        usable_memory_gib=29.5,
        memory_bw_gbs=1638.0,
        bf16_tflops=918.0,
        fp8_tflops=918.0,  # Official TPU v6e Trillium spec: FP8 = 918 TF (matches BF16), INT8 = 1836 TOPS
        int8_tops=1836.0,
        int4_tops=3672.0,  # Dual signed int4 halves -> effective W4A8 = min(3672/2, 1836) = 1836 TOPS
        pcie_bw_gbs=27.7,
        host_ram_gib=172.0,
        est_cu_per_hr=7.1,
        m_pad=8,
        supports_native_fp8=True,
        supports_w4a8_i4_dot=True,
        supports_pallas_rpa=True,
        launch_overhead_ms=0.018,
        default_prior_avail=0.28,
        bw_eff_decode=0.76,
        compute_eff_prefill=0.62,
        compute_eff_train=0.50,
    ),
    "h100": AutopilotAccelSpec(
        key="h100",
        label="NVIDIA H100 SXM5 80GB",
        kind="gpu",
        is_colab=True,
        is_local=False,
        rank=1,
        memory_gib=74.5,
        usable_memory_gib=71.0,
        memory_bw_gbs=3350.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        int8_tops=1979.0,
        int4_tops=0.0,
        pcie_bw_gbs=50.0,
        host_ram_gib=167.0,
        est_cu_per_hr=11.6,
        m_pad=16,
        supports_native_fp8=True,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.012,
        default_prior_avail=0.22,
        bw_eff_decode=0.78,
        compute_eff_prefill=0.64,
        compute_eff_train=0.52,
    ),
    "g4": AutopilotAccelSpec(
        key="g4",
        label="NVIDIA RTX PRO 6000 Blackwell (G4)",
        kind="gpu",
        is_colab=True,
        is_local=False,
        rank=2,
        memory_gib=89.4,
        usable_memory_gib=85.0,
        memory_bw_gbs=1792.0,
        bf16_tflops=504.0,
        fp8_tflops=1008.0,
        int8_tops=1008.0,
        int4_tops=2016.0,
        pcie_bw_gbs=50.0,
        host_ram_gib=176.0,
        est_cu_per_hr=12.4,
        m_pad=16,
        supports_native_fp8=True,
        supports_w4a8_i4_dot=False,  # Blackwell uses native FP4/INT4, not TPU ragged_dot(i4,i4)
        supports_pallas_rpa=False,
        launch_overhead_ms=0.012,
        default_prior_avail=0.26,
        bw_eff_decode=0.75,
        compute_eff_prefill=0.60,
        compute_eff_train=0.49,
    ),
    "a100": AutopilotAccelSpec(
        key="a100",
        label="NVIDIA A100 40GB",
        kind="gpu",
        is_colab=True,
        is_local=False,
        rank=3,
        memory_gib=37.2,
        usable_memory_gib=35.0,
        memory_bw_gbs=1555.0,
        bf16_tflops=312.0,
        fp8_tflops=0.0,
        int8_tops=624.0,
        int4_tops=1248.0,
        pcie_bw_gbs=25.0,
        host_ram_gib=83.5,
        est_cu_per_hr=9.59,
        m_pad=16,
        supports_native_fp8=False,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.014,
        default_prior_avail=0.45,
        bw_eff_decode=0.74,
        compute_eff_prefill=0.58,
        compute_eff_train=0.46,
    ),
    "l4": AutopilotAccelSpec(
        key="l4",
        label="NVIDIA L4 24GB",
        kind="gpu",
        is_colab=True,
        is_local=False,
        rank=4,
        memory_gib=22.4,
        usable_memory_gib=20.5,
        memory_bw_gbs=300.0,
        bf16_tflops=121.0,
        fp8_tflops=242.5,
        int8_tops=242.5,
        int4_tops=0.0,
        pcie_bw_gbs=24.0,
        host_ram_gib=53.0,
        est_cu_per_hr=2.73,
        m_pad=16,
        supports_native_fp8=True,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.016,
        default_prior_avail=0.68,
        bw_eff_decode=0.70,
        compute_eff_prefill=0.52,
        compute_eff_train=0.42,
    ),
    "v5e1": AutopilotAccelSpec(
        key="v5e1",
        label="TPU v5e-1",
        kind="tpu",
        is_colab=True,
        is_local=False,
        rank=5,
        memory_gib=15.75,
        usable_memory_gib=14.5,
        memory_bw_gbs=819.0,
        bf16_tflops=197.0,
        fp8_tflops=0.0,
        int8_tops=393.0,
        int4_tops=393.0,
        pcie_bw_gbs=14.0,
        host_ram_gib=47.0,
        est_cu_per_hr=3.43,
        m_pad=8,
        supports_native_fp8=False,
        supports_w4a8_i4_dot=False,  # No native INT4 MXU on TPU v5e-1
        supports_pallas_rpa=True,
        launch_overhead_ms=0.022,
        default_prior_avail=0.52,
        bw_eff_decode=0.72,
        compute_eff_prefill=0.55,
        compute_eff_train=0.44,
    ),
    "t4": AutopilotAccelSpec(
        key="t4",
        label="NVIDIA T4 16GB",
        kind="gpu",
        is_colab=True,
        is_local=False,
        rank=6,
        memory_gib=14.8,
        usable_memory_gib=13.5,
        memory_bw_gbs=320.0,
        bf16_tflops=65.0,  # FP16 Tensor Core peak (no native BF16 on Turing; synced from peak_fp16_tflops)
        fp8_tflops=0.0,
        int8_tops=130.0,
        int4_tops=260.0,
        pcie_bw_gbs=12.5,
        host_ram_gib=12.7,
        est_cu_per_hr=1.2,
        m_pad=16,
        supports_native_fp8=False,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.022,
        default_prior_avail=0.88,
        bw_eff_decode=0.66,
        compute_eff_prefill=0.46,
        compute_eff_train=0.36,
    ),
    # Optional local / dedicated accelerators (est_cu_per_hr == 0.0)
    "rtx5090": AutopilotAccelSpec(
        key="rtx5090",
        label="NVIDIA RTX 5090 32GB",
        kind="gpu",
        is_colab=False,
        is_local=True,
        rank=10,
        memory_gib=30.5,
        usable_memory_gib=29.0,
        memory_bw_gbs=1792.0,
        bf16_tflops=209.5,
        fp8_tflops=838.0,
        int8_tops=419.0,
        int4_tops=1676.0,
        pcie_bw_gbs=50.0,
        host_ram_gib=64.0,
        est_cu_per_hr=0.0,
        m_pad=16,
        supports_native_fp8=True,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.014,
        default_prior_avail=1.0,
        bw_eff_decode=0.77,
        compute_eff_prefill=0.62,
        compute_eff_train=0.48,
    ),
    "rtx4090": AutopilotAccelSpec(
        key="rtx4090",
        label="NVIDIA RTX 4090 24GB",
        kind="gpu",
        is_colab=False,
        is_local=True,
        rank=11,
        memory_gib=22.5,
        usable_memory_gib=21.5,
        memory_bw_gbs=1008.0,
        bf16_tflops=165.2,
        fp8_tflops=330.3,
        int8_tops=330.3,
        int4_tops=0.0,
        pcie_bw_gbs=25.0,
        host_ram_gib=64.0,
        est_cu_per_hr=0.0,
        m_pad=16,
        supports_native_fp8=True,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.016,
        default_prior_avail=1.0,
        bw_eff_decode=0.76,
        compute_eff_prefill=0.58,
        compute_eff_train=0.45,
    ),
    "rtx3090": AutopilotAccelSpec(
        key="rtx3090",
        label="NVIDIA RTX 3090 24GB",
        kind="gpu",
        is_colab=False,
        is_local=True,
        rank=12,
        memory_gib=22.5,
        usable_memory_gib=21.5,
        memory_bw_gbs=936.0,
        bf16_tflops=71.0,
        fp8_tflops=0.0,
        int8_tops=142.0,
        int4_tops=284.0,
        pcie_bw_gbs=25.0,
        host_ram_gib=64.0,
        est_cu_per_hr=0.0,
        m_pad=16,
        supports_native_fp8=False,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.018,
        default_prior_avail=1.0,
        bw_eff_decode=0.74,
        compute_eff_prefill=0.52,
        compute_eff_train=0.40,
    ),
    "mi300x": AutopilotAccelSpec(
        key="mi300x",
        label="AMD MI300X 192GB",
        kind="gpu",
        is_colab=False,
        is_local=True,
        rank=13,
        memory_gib=179.0,
        usable_memory_gib=170.0,
        memory_bw_gbs=5300.0,
        bf16_tflops=1307.4,
        fp8_tflops=2614.9,
        int8_tops=2614.9,
        int4_tops=0.0,
        pcie_bw_gbs=50.0,
        host_ram_gib=256.0,
        est_cu_per_hr=0.0,
        m_pad=16,
        supports_native_fp8=True,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.018,
        default_prior_avail=1.0,
        bw_eff_decode=0.74,
        compute_eff_prefill=0.60,
        compute_eff_train=0.48,
    ),
    "cpu": AutopilotAccelSpec(
        key="cpu",
        label="CPU Host",
        kind="cpu",
        is_colab=False,
        is_local=True,
        rank=99,
        memory_gib=16.0,
        usable_memory_gib=12.0,
        memory_bw_gbs=51.2,
        bf16_tflops=2.0,
        fp8_tflops=0.0,
        int8_tops=4.0,
        int4_tops=4.0,
        pcie_bw_gbs=51.2,
        host_ram_gib=16.0,
        est_cu_per_hr=0.0,
        m_pad=1,
        supports_native_fp8=False,
        supports_w4a8_i4_dot=False,
        supports_pallas_rpa=False,
        launch_overhead_ms=0.050,
        default_prior_avail=1.0,
        bw_eff_decode=0.65,
        compute_eff_prefill=0.45,
        compute_eff_train=0.30,
    ),
}


def normalize_accel_key(raw: str) -> str:
    return raw.strip().lower().replace("-", "").replace("_", "")


def _resolve_accel_spec(key: str) -> AutopilotAccelSpec:
    """Resolve canonical spec, syncing overrides from ``trill.backends`` if installed."""
    nk = normalize_accel_key(key)
    if nk == "rocmmi300x":
        nk = "mi300x"
    base = ACCELERATOR_SPECS.get(nk)
    if base is None:
        raise ValueError(f"Unknown accelerator key: {key!r}")
    try:
        from trill.backends import HARDWARE_PROFILES  # type: ignore

        prof = HARDWARE_PROFILES.get(nk) or HARDWARE_PROFILES.get(
            "rocm_mi300x" if nk == "mi300x" else nk
        )
        if prof is not None:
            bf16_tf = float(getattr(prof, "peak_bf16_tflops", base.bf16_tflops))
            fp16_tf = float(getattr(prof, "peak_fp16_tflops", base.bf16_tflops))
            # Turing T4 has peak_bf16_tflops=0 and peak_fp16_tflops=65
            eff_bf16_or_fp16 = bf16_tf if bf16_tf > 0.0 else fp16_tf
            launch_us = getattr(prof, "launch_overhead_us", None)
            launch_ms = float(launch_us) * 1e-3 if launch_us is not None else base.launch_overhead_ms
            return AutopilotAccelSpec(
                key=base.key,
                label=str(getattr(prof, "label", base.label)),
                kind=base.kind,
                is_colab=base.is_colab,
                is_local=base.is_local,
                rank=base.rank,
                memory_gib=float(getattr(prof, "memory_gib", base.memory_gib)),
                usable_memory_gib=float(getattr(prof, "usable_memory_gib", base.usable_memory_gib)),
                memory_bw_gbs=float(getattr(prof, "memory_bw_gbs", base.memory_bw_gbs)),
                bf16_tflops=eff_bf16_or_fp16,
                fp8_tflops=float(getattr(prof, "peak_fp8_tflops", base.fp8_tflops)),
                int8_tops=float(getattr(prof, "peak_int8_tops", base.int8_tops)),
                int4_tops=float(getattr(prof, "peak_int4_tops", base.int4_tops)),
                pcie_bw_gbs=float(getattr(prof, "pcie_bw_gbs", base.pcie_bw_gbs)),
                host_ram_gib=float(getattr(prof, "default_host_ram_gib", base.host_ram_gib)),
                est_cu_per_hr=float(getattr(prof, "colab_cu_per_hr", base.est_cu_per_hr)),
                m_pad=int(getattr(prof, "m_pad", base.m_pad)),
                supports_native_fp8=bool(getattr(prof, "supports_fp8", base.supports_native_fp8)),
                supports_w4a8_i4_dot=(
                    base.kind == "tpu" and bool(getattr(prof, "supports_int4_mxu", base.supports_w4a8_i4_dot))
                ),
                supports_pallas_rpa=bool(getattr(prof, "supports_pallas_tpu", base.supports_pallas_rpa)),
                launch_overhead_ms=launch_ms,
                default_prior_avail=base.default_prior_avail,
                bw_eff_decode=base.bw_eff_decode,
                compute_eff_prefill=base.compute_eff_prefill,
                compute_eff_train=base.compute_eff_train,
            )
    except Exception:
        pass
    return base


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AutoPilotRequest:
    """Universal workload description for Colab Unit Economy Auto-Pilot."""

    task: str = "inference"  # "inference" | pretrain | sft_full | lora | dora | qlora | dpo | grpo | spec_grpo
    model_params_b: float = 30.0
    active_params_b: float | None = None  # Defaults to model_params_b (dense)
    context_len: int = 8192
    prefill_len: int | None = None  # Defaults to min(context_len, 2048)
    batch_size: int = 1
    quant_mode: str = "w4a8"  # bf16 | fp8 | int8 | w4a8 | w4_g128 | w4a16 | nvfp4 | mxfp4 | w2_g128
    kv_dtype: str = "int8"
    use_turbo_kv: bool = True
    turbo_kv_mode: str = "int4_wh"  # int4_wh | polar_int4 | qjl_int4_1bit | fp8_wh | turbo_3_1bit
    use_adaptive_spec: bool = True
    spec_accept_rate: float = 0.72
    objective: str = "max_roi_per_cu"  # max_roi_per_cu | max_throughput | min_cost | min_wait_adjusted_roi
    # Training-specific knobs
    lora_rank: int = 16
    optimizer: str = "auto"  # auto | adamw_fp32 | adamw_8bit | adafactor | muon | galore_muon
    galore_rank: int = 128
    remat: bool = True
    grpo_group_size: int = 8
    grpo_gen_tokens: int = 256
    grad_accum_steps: int = 4
    target_tokens: float | None = None  # Optional total training tokens for ETA/CU cost estimate
    # Model geometry overrides (optional; inferred analytically when None)
    num_layers: int | None = None
    hidden_dim: int | None = None
    num_kv_heads: int | None = None
    head_dim: int = 128
    # Availability / budget knobs
    candidate_targets: tuple[str, ...] | None = None
    include_local: bool = False
    allow_host_offload: bool = True
    max_units: float | None = None
    min_reserve_units: float = 0.0
    cu_balance: float | None = None
    min_bill_hours: float = 0.25
    session_hours: float = 2.0  # Horizon for amortizing expected hunt wait time
    avg_hunt_attempt_s: float = 25.0
    availability_priors: Mapping[str, float] | None = None
    heatmaps: Mapping[str, Sequence[Sequence[float]]] | None = None
    weekday: int | None = None  # 0=Mon..6=Sun
    hour: int | None = None  # 0..23
    use_thompson_sampling: bool = False
    thompson_strength: float = 8.0
    seed: int | None = None

    def normalized_task(self) -> str:
        t = self.task.strip().lower().replace("-", "_")
        if t in ("infer", "inference", "serve", "decode"):
            return "inference"
        if t == "sft":
            return "sft_full"
        if t in TRAINING_TASKS:
            return t
        raise ValueError(
            f"Unsupported task {self.task!r}; expected 'inference' or one of {TRAINING_TASKS}"
        )

    def normalized_objective(self) -> str:
        o = self.objective.strip().lower().replace("-", "_")
        if o not in OBJECTIVES:
            raise ValueError(
                f"Unsupported objective {self.objective!r}; expected one of {OBJECTIVES}"
            )
        return o


@dataclass(frozen=True)
class UnitROIRecommendation:
    """Evaluated ROI, throughput, latency, memory & availability profile for one accelerator."""

    key: str
    label: str
    kind: str
    is_colab: bool
    is_local: bool
    rank: int
    fits: bool
    fit_note: str
    uses_host_offload: bool
    offload_gib: float
    # Economics
    est_cu_per_hr: float
    tok_per_sec: float
    tok_s_per_cu: float | None
    tok_per_cu: float | None
    train_tokens_per_sec: float
    train_tokens_per_cu: float | None
    cost_cu_per_1m_tokens: float | None
    ttft_ms: float
    # Memory & KV capacity
    memory_gib: float
    usable_memory_gib: float
    weights_gib: float
    grads_gib: float
    opt_state_gib: float
    activations_gib: float
    kv_cache_gib: float
    total_mem_gib: float
    hbm_utilization: float
    kv_bytes_per_token_no_turbo: float
    kv_bytes_per_token_turbo: float
    kv_compression_ratio: float
    max_context_no_turbo_kv: int
    max_context_with_turbo_kv: int
    max_context_tokens: int
    # Roofline & execution regime
    regime: str  # "memory_bound" | "compute_bound" | "offload_bound"
    effective_precision: str
    spec_speedup_x: float
    m_pad: int
    recommended_optimizer: str
    recommended_micro_batch: int
    recommended_grad_accum: int
    # Availability & wait-adjusted scoring
    availability_prob: float
    expected_wait_s: float
    wait_adjusted_roi: float | None
    objective_score: float
    est_cu_for_target_tokens: float | None = None
    est_hours_for_target_tokens: float | None = None
    blocked_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
                d[k] = None
            elif isinstance(v, float):
                d[k] = round(v, 4)
        return d


@dataclass(frozen=True)
class AutoPilotPlan:
    """Complete ranked Auto-Pilot plan plus ready-to-apply configuration."""

    task: str
    objective: str
    model_params_b: float
    active_params_b: float
    context_len: int
    batch_size: int
    quant_mode: str
    use_turbo_kv: bool
    use_adaptive_spec: bool
    recommended: UnitROIRecommendation | None
    rankings: tuple[UnitROIRecommendation, ...]
    config: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    @property
    def target_order(self) -> list[str]:
        return [r.key for r in self.rankings if r.fits and r.is_colab and not r.blocked_reason]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "objective": self.objective,
            "model_params_b": self.model_params_b,
            "active_params_b": self.active_params_b,
            "context_len": self.context_len,
            "batch_size": self.batch_size,
            "quant_mode": self.quant_mode,
            "use_turbo_kv": self.use_turbo_kv,
            "use_adaptive_spec": self.use_adaptive_spec,
            "recommended": self.recommended.to_dict() if self.recommended else None,
            "target_order": self.target_order,
            "rankings": [r.to_dict() for r in self.rankings],
            "config": self.config,
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Model Geometry & Availability Priors Helpers
# ---------------------------------------------------------------------------

def infer_model_geometry(
    model_params_b: float,
    active_params_b: float,
    *,
    num_layers: int | None = None,
    hidden_dim: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int = 128,
) -> tuple[int, int, int, int]:
    """Return ``(num_layers, hidden_dim, num_kv_heads, head_dim)`` for KV math."""
    p_eff = max(0.05, float(active_params_b))
    is_moe = model_params_b > active_params_b * 1.35

    if num_layers is None:
        if p_eff <= 1.0:
            layers = 22
        elif p_eff <= 4.0:
            layers = 28 if not is_moe else 36
        elif p_eff <= 10.0:
            layers = 32 if not is_moe else 40
        elif p_eff <= 20.0:
            layers = 40
        elif p_eff <= 40.0:
            layers = 64
        elif p_eff <= 80.0:
            layers = 80
        else:
            layers = 96
    else:
        layers = max(1, int(num_layers))

    if hidden_dim is None:
        if p_eff <= 1.0:
            hidden = 1536
        elif p_eff <= 4.0:
            hidden = 2560
        elif p_eff <= 10.0:
            hidden = 4096
        elif p_eff <= 20.0:
            hidden = 5120
        elif p_eff <= 40.0:
            hidden = 6144
        elif p_eff <= 80.0:
            hidden = 8192
        else:
            hidden = 12288
    else:
        hidden = max(128, int(hidden_dim))

    hd = max(32, int(head_dim))
    if num_kv_heads is None:
        q_heads = max(1, hidden // hd)
        # Modern GQA factor (typically 4x-8x reduction)
        if p_eff >= 25.0:
            kv_heads = max(2, q_heads // 8)
        elif p_eff >= 4.0:
            kv_heads = max(2, q_heads // 4)
        else:
            kv_heads = max(2, q_heads // 2)
    else:
        kv_heads = max(1, int(num_kv_heads))

    return layers, hidden, kv_heads, hd


def availability_prior_from_heatmap(
    heatmap: Sequence[Sequence[float]],
    *,
    weekday: int | None = None,
    hour: int | None = None,
) -> float:
    """Extract availability probability from a ``hunt_apex.py`` 7x24 heatmap."""
    if not heatmap:
        return 0.5
    now = datetime.now()
    d = now.weekday() if weekday is None else int(weekday) % 7
    h = now.hour if hour is None else int(hour) % 24
    row = heatmap[d % len(heatmap)]
    if not row:
        return 0.5
    val = float(row[h % len(row)])
    return min(0.99, max(0.01, val))


def _resolve_availability(
    spec: AutopilotAccelSpec,
    req: AutoPilotRequest,
    rng: random.Random,
) -> float:
    p: float | None = None
    if req.availability_priors:
        for k, v in req.availability_priors.items():
            if normalize_accel_key(k) == spec.key:
                p = min(0.99, max(0.01, float(v)))
                break
    if p is None and req.heatmaps:
        for k, hm in req.heatmaps.items():
            if normalize_accel_key(k) == spec.key:
                p = availability_prior_from_heatmap(hm, weekday=req.weekday, hour=req.hour)
                break
    if p is None:
        p = spec.default_prior_avail

    if req.use_thompson_sampling and not spec.is_local:
        strength = max(1.0, float(req.thompson_strength))
        alpha = max(0.1, p * strength)
        beta = max(0.1, (1.0 - p) * strength)
        p = min(0.99, max(0.01, rng.betavariate(alpha, beta)))
    return p


def _effective_weight_bpp(quant_mode: str) -> float:
    q = quant_mode.strip().lower().replace("-", "_")
    if q in _BYTES_PER_PARAM_BY_QUANT:
        return _BYTES_PER_PARAM_BY_QUANT[q]
    if "w2" in q or "int2" in q:
        return 0.30
    if "4" in q:
        return 0.55
    if "8" in q or "fp8" in q:
        return 1.02
    return 2.0


def _effective_kv_bpe(kv_dtype: str, use_turbo_kv: bool, turbo_kv_mode: str) -> tuple[float, float]:
    """Return ``(bytes_per_elem_no_turbo, bytes_per_elem_with_turbo)``."""
    base_key = kv_dtype.strip().lower().replace("-", "_")
    no_turbo = _KV_BYTES_PER_ELEM.get(base_key, 2.0)
    turbo_key = turbo_kv_mode.strip().lower().replace("-", "_")
    turbo = _KV_BYTES_PER_ELEM.get(turbo_key, 0.516)
    # Keep turbo strictly <= no_turbo when turbo requested on already-tiny KV
    if not use_turbo_kv:
        return no_turbo, no_turbo
    return no_turbo, min(turbo, no_turbo)


def _effective_peak_tflops(spec: AutopilotAccelSpec, quant_mode: str) -> tuple[float, str]:
    q = quant_mode.strip().lower().replace("-", "_")
    is_w4 = any(tok in q for tok in ("w4", "int4", "fp4", "qlora", "w2"))
    is_fp8 = "fp8" in q
    is_int8 = "int8" in q or "w8" in q

    if is_w4 and spec.supports_w4a8_i4_dot:
        # Dual signed int4 halves (x_hi, x_lo in [-119, +119]) -> min(int4/2, int8)
        eff = min(spec.int4_tops * 0.5, spec.int8_tops or spec.int4_tops * 0.5) if spec.int4_tops > 0.0 else spec.int8_tops
        return eff, "w4a8_i4_dot"
    if is_w4 and "fp4" in q and spec.int4_tops > spec.fp8_tflops:
        return spec.int4_tops, "nvfp4"
    if is_fp8 and spec.supports_native_fp8 and spec.fp8_tflops > 0.0:
        return spec.fp8_tflops, "fp8_e4m3"
    if is_int8 and spec.int8_tops > 0.0:
        return spec.int8_tops, "int8"
    if is_w4:
        return spec.bf16_tflops, "w4a16"
    return spec.bf16_tflops, "bf16"


def _spec_speedup_multiplier(
    spec: AutopilotAccelSpec,
    *,
    batch_size: int,
    accept_rate: float,
    enabled: bool,
) -> float:
    if not enabled:
        return 1.0
    alpha = min(0.95, max(0.05, float(accept_rate)))
    # Ridge headroom: fast high-TFLOPS/BW devices absorb draft tree verify batches nearly free
    ridge_ratio = spec.bf16_tflops / max(spec.memory_bw_gbs, 1.0)
    #TPU v6e & H100 & G4 sit at ~0.30-0.56 TF/(GB/s) -> large verify-width headroom
    hw_gain = 1.0 + min(0.9, 1.15 * ridge_ratio)
    # Expected accepted tokens per tree verify (capped cleanly)
    raw_tree_gain = 1.0 + (2.6 * alpha) * (0.65 + 0.35 * min(hw_gain, 1.8))
    # Batching reduces spare arithmetic headroom, so speculative speedup decays smoothly with batch_size
    batch_decay = 1.0 / (1.0 + 0.14 * max(0, batch_size - 1))
    speedup = 1.0 + (raw_tree_gain - 1.0) * batch_decay
    return max(1.0, min(3.4, speedup))


def _check_budget_block(spec: AutopilotAccelSpec, req: AutoPilotRequest) -> str | None:
    if spec.is_local:
        return None
    spendable: float | None = None
    if req.cu_balance is not None:
        if req.cu_balance <= req.min_reserve_units:
            return f"balance {req.cu_balance:.2f} <= reserve {req.min_reserve_units:.2f}"
        spendable = max(0.0, req.cu_balance - max(0.0, req.min_reserve_units))
    if req.max_units is not None:
        cap = max(0.0, float(req.max_units))
        spendable = cap if spendable is None else min(spendable, cap)
    if spendable is None:
        return None
    min_needed = spec.est_cu_per_hr * max(0.01, req.min_bill_hours)
    if spendable < min_needed:
        return (
            f"needs >= {min_needed:.2f} CU for {req.min_bill_hours * 60:.0f}m, "
            f"spendable={spendable:.2f} CU"
        )
    return None


def _compute_wait_adjusted_roi(
    roi_value: float | None,
    availability_prob: float,
    expected_wait_s: float,
    session_hours: float,
    is_local: bool,
) -> float | None:
    if roi_value is None or math.isinf(roi_value):
        return None
    if is_local:
        return roi_value
    run_s = max(60.0, float(session_hours) * 3600.0)
    # Spec v1.0 exact wait-amortized ROI: roi * T_job / (T_job + E[T_wait]).
    # Do not multiply by availability_prob again (already captured in expected_wait_s).
    horizon_eff = run_s / (run_s + max(0.0, expected_wait_s))
    return roi_value * horizon_eff


def _evaluate_inference(
    spec: AutopilotAccelSpec,
    req: AutoPilotRequest,
    avail_p: float,
) -> UnitROIRecommendation:
    p_total = max(0.05, float(req.model_params_b))
    p_active = max(0.05, min(p_total, float(req.active_params_b or p_total)))
    is_moe = p_total > p_active * 1.35
    batch = max(1, int(req.batch_size))
    ctx = max(1, int(req.context_len))
    prefill_len = max(1, int(req.prefill_len if req.prefill_len is not None else min(ctx, 2048)))

    n_layers, _hidden, n_kv_heads, head_dim = infer_model_geometry(
        p_total,
        p_active,
        num_layers=req.num_layers,
        hidden_dim=req.hidden_dim,
        num_kv_heads=req.num_kv_heads,
        head_dim=req.head_dim,
    )

    bpp = _effective_weight_bpp(req.quant_mode)
    total_w_gib = (p_total * 1e9 * bpp) / _GIB_BYTES
    active_w_gib = (p_active * 1e9 * bpp) / _GIB_BYTES

    kv_bpe_no, kv_bpe_turbo = _effective_kv_bpe(req.kv_dtype, True, req.turbo_kv_mode)
    kv_bytes_tok_bf16 = 2.0 * n_layers * n_kv_heads * head_dim * 2.0
    kv_bytes_tok_no = 2.0 * n_layers * n_kv_heads * head_dim * kv_bpe_no
    kv_bytes_tok_turbo = 2.0 * n_layers * n_kv_heads * head_dim * kv_bpe_turbo
    kv_bytes_tok_active = kv_bytes_tok_turbo if req.use_turbo_kv else kv_bytes_tok_no
    # Compression ratio reported vs BF16 baseline (or vs non-turbo when comparing directly)
    kv_comp_ratio = kv_bytes_tok_bf16 / max(kv_bytes_tok_turbo, 1e-6)

    safe_usable_gib = spec.usable_memory_gib
    runtime_overhead_gib = 0.0
    kv_gib = (batch * ctx * kv_bytes_tok_active) / _GIB_BYTES
    # Minimum viable KV headroom when evaluating MoE offload
    min_kv_gib = max(kv_gib, 0.25)

    # Host-tiering for MoE (keep active + hot experts in VRAM, cold experts in pinned Host RAM)
    uses_offload = False
    offload_gib = 0.0
    resident_w_gib = total_w_gib
    fits = True
    fit_note = "full resident in device memory"
    available_for_w_and_kv = safe_usable_gib - runtime_overhead_gib

    if total_w_gib + kv_gib > available_for_w_and_kv:
        if is_moe and req.allow_host_offload:
            min_resident_w = max(active_w_gib * 1.45, active_w_gib + 0.5)
            max_resident_w = max(0.0, available_for_w_and_kv - min_kv_gib)
            if min_resident_w <= max_resident_w:
                offload_gib = max(0.0, total_w_gib - max_resident_w)
                host_budget = spec.host_ram_gib * 0.78
                if offload_gib <= host_budget:
                    uses_offload = True
                    resident_w_gib = max_resident_w
                    fit_note = f"MoE host-tiered ({offload_gib:.1f} GiB cold experts on host RAM)"
                else:
                    fits = False
                    fit_note = (
                        f"MoE host spill {offload_gib:.1f} GiB exceeds usable host RAM "
                        f"{host_budget:.1f} GiB"
                    )
            else:
                fits = False
                fit_note = (
                    f"active experts + KV ({min_resident_w + kv_gib:.1f} GiB) exceed "
                    f"usable {spec.usable_memory_gib:.1f} GiB"
                )
        else:
            fits = False
            fit_note = (
                f"needs {total_w_gib + kv_gib + runtime_overhead_gib:.1f} GiB > "
                f"usable {spec.usable_memory_gib:.1f} GiB"
            )

    total_mem_gib = resident_w_gib + kv_gib + runtime_overhead_gib
    hbm_util = total_mem_gib / max(spec.usable_memory_gib, 1e-6)

    # Max context capacity (total tokens across the requested batch_size)
    kv_headroom_gib = max(0.0, available_for_w_and_kv - resident_w_gib)
    max_ctx_no_turbo = (
        int((kv_headroom_gib * _GIB_BYTES) // max(batch * kv_bytes_tok_no, 1.0))
        if kv_headroom_gib > 0.0 and resident_w_gib <= available_for_w_and_kv
        else 0
    )
    max_ctx_with_turbo = (
        int((kv_headroom_gib * _GIB_BYTES) // max(batch * kv_bytes_tok_turbo, 1.0))
        if kv_headroom_gib > 0.0 and resident_w_gib <= available_for_w_and_kv
        else 0
    )
    max_ctx_active = max_ctx_with_turbo if req.use_turbo_kv else max_ctx_no_turbo

    # Roofline throughput: decode step
    peak_tflops, eff_prec = _effective_peak_tflops(spec, req.quant_mode)
    active_w_bytes = p_active * 1e9 * bpp
    kv_read_bytes = batch * ctx * kv_bytes_tok_active
    decode_bytes = active_w_bytes + kv_read_bytes
    decode_flops = batch * (2.0 * p_active * 1e9 + 4.0 * n_layers * n_kv_heads * head_dim * ctx)

    t_mem_s = decode_bytes / max(spec.memory_bw_gbs * spec.bw_eff_decode * 1e9, 1.0)
    t_cmp_s = decode_flops / max(peak_tflops * 1e12 * 0.65, 1.0)
    t_offload_s = 0.0
    if uses_offload:
        # Assume Zipfian hot-expert caching achieves ~92-97% hit rate; only cold misses cross PCIe
        miss_frac = min(0.18, 0.03 + 0.08 * (offload_gib / max(total_w_gib, 1e-6)))
        miss_bytes = active_w_bytes * miss_frac * min(batch, 4)
        t_offload_s = miss_bytes / max(spec.pcie_bw_gbs * 0.72 * 1e9, 1.0)

    t_launch_s = spec.launch_overhead_ms * 1e-3
    step_s = max(t_mem_s, t_cmp_s) + t_offload_s + t_launch_s

    if t_offload_s > max(t_mem_s, t_cmp_s) * 0.75:
        regime = "offload_bound"
    elif t_cmp_s > t_mem_s:
        regime = "compute_bound"
    else:
        regime = "memory_bound"

    spec_mult = _spec_speedup_multiplier(
        spec,
        batch_size=batch,
        accept_rate=req.spec_accept_rate,
        enabled=req.use_adaptive_spec,
    )
    tok_per_sec = (batch / max(step_s, 1e-6)) * spec_mult if fits else 0.0

    # Prefill TTFT (ms) for 1 prompt of length `prefill_len`
    prefill_flops = 2.0 * p_active * 1e9 * prefill_len + (
        2.0 * n_layers * n_kv_heads * head_dim * prefill_len * prefill_len
    )
    prefill_bytes = active_w_bytes + prefill_len * kv_bytes_tok_active
    ttft_mem_s = prefill_bytes / max(spec.memory_bw_gbs * spec.bw_eff_decode * 1e9, 1.0)
    ttft_cmp_s = prefill_flops / max(peak_tflops * 1e12 * spec.compute_eff_prefill, 1.0)
    ttft_ms = (max(ttft_mem_s, ttft_cmp_s) + t_launch_s * 4.0 + t_offload_s * 2.0) * 1000.0

    # CU economics
    if spec.is_local or spec.est_cu_per_hr <= 0.0:
        tok_s_per_cu: float | None = None
        tok_per_cu: float | None = None
        cost_1m: float | None = 0.0
    else:
        tok_s_per_cu = tok_per_sec / spec.est_cu_per_hr
        tok_per_cu = tok_per_sec * (3600.0 / spec.est_cu_per_hr)
        cost_1m = (1_000_000.0 / tok_per_cu) if (fits and tok_per_cu > 0.0) else None

    expected_wait_s = (
        0.0
        if spec.is_local
        else req.avg_hunt_attempt_s * ((1.0 - avail_p) / max(avail_p, 0.04))
    )
    wait_adj = _compute_wait_adjusted_roi(
        tok_per_cu, avail_p, expected_wait_s, req.session_hours, spec.is_local
    )
    blocked_reason = _check_budget_block(spec, req)

    est_cu_target: float | None = None
    est_hr_target: float | None = None
    if req.target_tokens and fits and tok_per_sec > 0.0:
        est_hr_target = float(req.target_tokens) / (tok_per_sec * 3600.0)
        est_cu_target = 0.0 if spec.is_local else est_hr_target * spec.est_cu_per_hr

    return UnitROIRecommendation(
        key=spec.key,
        label=spec.label,
        kind=spec.kind,
        is_colab=spec.is_colab,
        is_local=spec.is_local,
        rank=spec.rank,
        fits=fits,
        fit_note=fit_note,
        uses_host_offload=uses_offload,
        offload_gib=offload_gib,
        est_cu_per_hr=spec.est_cu_per_hr,
        tok_per_sec=tok_per_sec,
        tok_s_per_cu=tok_s_per_cu,
        tok_per_cu=tok_per_cu,
        train_tokens_per_sec=0.0,
        train_tokens_per_cu=None,
        cost_cu_per_1m_tokens=cost_1m,
        ttft_ms=ttft_ms,
        memory_gib=spec.memory_gib,
        usable_memory_gib=spec.usable_memory_gib,
        weights_gib=resident_w_gib,
        grads_gib=0.0,
        opt_state_gib=0.0,
        activations_gib=0.0,
        kv_cache_gib=kv_gib,
        total_mem_gib=total_mem_gib,
        hbm_utilization=hbm_util,
        kv_bytes_per_token_no_turbo=kv_bytes_tok_no,
        kv_bytes_per_token_turbo=kv_bytes_tok_turbo,
        kv_compression_ratio=kv_comp_ratio,
        max_context_no_turbo_kv=max_ctx_no_turbo,
        max_context_with_turbo_kv=max_ctx_with_turbo,
        max_context_tokens=max_ctx_active,
        regime=regime,
        effective_precision=eff_prec,
        spec_speedup_x=spec_mult,
        m_pad=spec.m_pad,
        recommended_optimizer="none",
        recommended_micro_batch=batch,
        recommended_grad_accum=1,
        availability_prob=avail_p,
        expected_wait_s=expected_wait_s,
        wait_adjusted_roi=wait_adj,
        objective_score=0.0,
        est_cu_for_target_tokens=est_cu_target,
        est_hours_for_target_tokens=est_hr_target,
        blocked_reason=blocked_reason,
    )


def _select_optimizer(task: str, requested: str, w_gib: float, usable_gib: float) -> str:
    opt = requested.strip().lower().replace("-", "_")
    if opt != "auto":
        return opt
    if task in ("lora", "dora", "qlora", "dpo", "grpo", "spec_grpo"):
        # Adapters are small; AdamW FP32 is cheap and exact
        return "adamw_fp32" if w_gib < usable_gib * 0.72 else "adamw_8bit"
    # Full pretrain / SFT
    if w_gib * 4.5 > usable_gib:
        return "galore_muon"
    if w_gib * 2.5 > usable_gib:
        return "adamw_8bit"
    return "muon"


def _optimizer_bytes_per_param(opt: str, hidden_dim: int, galore_rank: int) -> float:
    if opt == "adamw_fp32":
        return 12.0  # FP32 master (4) + m (4) + v (4)
    if opt == "adamw_8bit":
        return 2.0
    if opt == "adafactor":
        return 0.5
    if opt == "muon":
        return 2.0  # BF16 orthogonalized momentum
    if opt == "galore_muon":
        # Exact worst-case (square m == n) state bytes/param including projector P in R^{m x r}:
        # BF16 (2rn + 2mr)/(mn) = 4 * r / m  (FP32 equivalent is 8 * r / m; Spec v1.0 #8).
        ratio = min(0.5, max(0.0625, float(galore_rank) / max(float(hidden_dim), 1.0)))
        return 4.0 * ratio
    return 8.0


def _evaluate_training(
    spec: AutopilotAccelSpec,
    req: AutoPilotRequest,
    task: str,
    avail_p: float,
) -> UnitROIRecommendation:
    p_total = max(0.05, float(req.model_params_b))
    p_active = max(0.05, min(p_total, float(req.active_params_b or p_total)))
    batch = max(1, int(req.batch_size))
    seq_len = max(128, int(req.context_len))
    n_layers, hidden_dim, n_kv_heads, head_dim = infer_model_geometry(
        p_total,
        p_active,
        num_layers=req.num_layers,
        hidden_dim=req.hidden_dim,
        num_kv_heads=req.num_kv_heads,
        head_dim=req.head_dim,
    )

    is_peft = task in ("lora", "dora", "qlora", "dpo", "grpo", "spec_grpo")
    is_qlora = task == "qlora" or (
        task in ("dpo", "grpo", "spec_grpo") and any(k in req.quant_mode.lower() for k in ("4", "w4", "qlora"))
    )
    base_bpp = 0.55 if is_qlora else _effective_weight_bpp(req.quant_mode if is_peft else "bf16")
    base_w_gib = (p_total * 1e9 * base_bpp) / _GIB_BYTES

    lora_frac = min(0.18, 0.008 * (max(1, req.lora_rank) / 16.0))
    if task == "dora":
        lora_frac *= 1.08
    trainable_b = p_total * lora_frac if is_peft else p_total
    adapter_w_gib = (trainable_b * 1e9 * 2.0) / _GIB_BYTES if is_peft else 0.0

    opt_name = _select_optimizer(task, req.optimizer, base_w_gib, spec.usable_memory_gib)
    opt_bpp = _optimizer_bytes_per_param(opt_name, hidden_dim, req.galore_rank)
    opt_gib = (trainable_b * 1e9 * opt_bpp) / _GIB_BYTES
    grad_gib = (trainable_b * 1e9 * 2.0) / _GIB_BYTES

    # Activations (remat cuts per-layer activation memory ~4x)
    act_scale = (batch * seq_len) / 2048.0
    remat_factor = 0.25 if req.remat else 1.0
    task_act_mult = {
        "pretrain": 1.25,
        "sft_full": 1.25,
        "lora": 0.90,
        "dora": 1.00,
        "qlora": 0.85,
        "dpo": 1.65,
        "grpo": 1.35,
        "spec_grpo": 1.35,
    }[task]
    act_gib = p_active * 0.55 * act_scale * remat_factor * task_act_mult

    # KV rollout buffer for online RLVR (GRPO / Spec-GRPO)
    kv_bpe_no, kv_bpe_turbo = _effective_kv_bpe(req.kv_dtype, True, req.turbo_kv_mode)
    kv_bytes_tok_bf16 = 2.0 * n_layers * n_kv_heads * head_dim * 2.0
    kv_bytes_tok_no = 2.0 * n_layers * n_kv_heads * head_dim * kv_bpe_no
    kv_bytes_tok_turbo = 2.0 * n_layers * n_kv_heads * head_dim * kv_bpe_turbo
    kv_bytes_tok_active = kv_bytes_tok_turbo if req.use_turbo_kv else kv_bytes_tok_no
    kv_comp_ratio = kv_bytes_tok_bf16 / max(kv_bytes_tok_turbo, 1e-6)

    rollout_kv_gib = 0.0
    if task in ("grpo", "spec_grpo"):
        g = max(2, int(req.grpo_group_size))
        total_rollout_toks = batch * g * (seq_len + max(32, int(req.grpo_gen_tokens)))
        rollout_kv_gib = (total_rollout_toks * kv_bytes_tok_active) / _GIB_BYTES

    safe_usable_gib = spec.usable_memory_gib
    runtime_overhead_gib = 0.0
    weights_gib = base_w_gib + adapter_w_gib
    total_mem_gib = weights_gib + grad_gib + opt_gib + act_gib + rollout_kv_gib + runtime_overhead_gib

    # Host offload fallback for optimizer state if requested and fits in host RAM
    uses_offload = False
    offload_gib = 0.0
    fits = total_mem_gib <= safe_usable_gib
    fit_note = "fits natively in device memory"

    if not fits:
        if req.allow_host_offload and opt_gib > 0.5:
            offload_cand = opt_gib * 0.85
            if offload_cand <= spec.host_ram_gib * 0.75 and (total_mem_gib - offload_cand) <= safe_usable_gib:
                uses_offload = True
                offload_gib = offload_cand
                total_mem_gib -= offload_cand
                fits = True
                fit_note = f"optimizer offloaded ({offload_gib:.1f} GiB on host RAM)"
            else:
                fit_note = (
                    f"needs {total_mem_gib:.1f} GiB > usable {safe_usable_gib:.1f} GiB "
                    f"(even with offload)"
                )
        else:
            fit_note = f"needs {total_mem_gib:.1f} GiB > usable {safe_usable_gib:.1f} GiB"

    hbm_util = total_mem_gib / max(spec.usable_memory_gib, 1e-6)

    # Max context estimate using leftover memory for KV/activations
    kv_headroom_gib = max(0.0, safe_usable_gib - (weights_gib + grad_gib + opt_gib + runtime_overhead_gib))
    max_ctx_no_turbo = (
        int((kv_headroom_gib * _GIB_BYTES) // max(batch * kv_bytes_tok_no * 1.5, 1.0))
        if kv_headroom_gib > 0.0
        else 0
    )
    max_ctx_with_turbo = (
        int((kv_headroom_gib * _GIB_BYTES) // max(batch * kv_bytes_tok_turbo * 1.5, 1.0))
        if kv_headroom_gib > 0.0
        else 0
    )
    max_ctx_active = max_ctx_with_turbo if req.use_turbo_kv else max_ctx_no_turbo

    # Training FLOPs & throughput roofline
    train_prec = "fp8" if (spec.supports_native_fp8 and "fp8" in req.quant_mode.lower()) else "bf16"
    peak_tflops, eff_prec = _effective_peak_tflops(spec, train_prec)
    if task == "pretrain" or task == "sft_full":
        flops_per_tok = (8.0 if req.remat else 6.0) * p_active * 1e9
    elif task in ("lora", "dora", "qlora"):
        flops_per_tok = (5.0 if req.remat else 4.0) * p_active * 1e9
    elif task == "dpo":
        # Chosen + rejected forward/backward with precomputed ref logprobs
        flops_per_tok = (10.0 if req.remat else 8.0) * p_active * 1e9
    else:
        # GRPO / Spec-GRPO policy update FLOPs (per generated token)
        flops_per_tok = (6.0 if req.remat else 4.5) * p_active * 1e9

    tokens_per_step = batch * seq_len
    step_flops = flops_per_tok * tokens_per_step
    # Effective compute utilization
    eff_util = spec.compute_eff_train
    if is_qlora:
        # Dequant overhead slightly reduces peak MXU utilization on non-INT4-dot GPUs
        eff_util *= 0.92 if spec.supports_w4a8_i4_dot else 0.78
    if opt_name == "galore_muon":
        # Tiny periodic SVD projection overhead amortized across update_proj_gap steps
        eff_util *= 0.96

    t_train_cmp_s = step_flops / max(peak_tflops * 1e12 * eff_util, 1.0)
    # Parameter + gradient + optimizer memory sweep per microstep
    mem_sweep_bytes = (weights_gib + grad_gib + (opt_gib - offload_gib)) * _GIB_BYTES
    t_train_mem_s = mem_sweep_bytes / max(spec.memory_bw_gbs * spec.bw_eff_decode * 1e9, 1.0)
    t_offload_s = (offload_gib * _GIB_BYTES) / max(spec.pcie_bw_gbs * 0.65 * 1e9, 1.0) if uses_offload else 0.0
    t_launch_s = spec.launch_overhead_ms * 1e-3 * 6.0

    step_time_s = max(t_train_cmp_s, t_train_mem_s) + t_offload_s + t_launch_s
    spec_mult = 1.0

    if task in ("grpo", "spec_grpo"):
        g = max(2, int(req.grpo_group_size))
        gen_toks = batch * g * max(32, int(req.grpo_gen_tokens))
        # Rollout decode time (memory-bound on active weights)
        rollout_w_bytes = p_active * 1e9 * base_bpp
        decode_step_s = (
            max(
                (rollout_w_bytes + batch * g * (seq_len + req.grpo_gen_tokens * 0.5) * kv_bytes_tok_active)
                / max(spec.memory_bw_gbs * spec.bw_eff_decode * 1e9, 1.0),
                (batch * g * 2.0 * p_active * 1e9) / max(peak_tflops * 1e12 * 0.65, 1.0),
            )
            + spec.launch_overhead_ms * 1e-3
        )
        if task == "spec_grpo":
            spec_mult = _spec_speedup_multiplier(
                spec,
                batch_size=min(batch * g, 8),
                accept_rate=max(req.spec_accept_rate, 0.72),
                enabled=True,
            )
        t_rollout_s = (gen_toks / max(batch * g, 1)) * decode_step_s / spec_mult
        # Effective training tokens = prompt+gen processed per group step
        effective_toks = float(gen_toks)
        total_step_s = step_time_s * (effective_toks / max(tokens_per_step, 1)) + t_rollout_s
        train_tok_per_sec = (effective_toks / max(total_step_s, 1e-6)) if fits else 0.0
    else:
        train_tok_per_sec = (tokens_per_step / max(step_time_s, 1e-6)) if fits else 0.0

    if t_offload_s > max(t_train_cmp_s, t_train_mem_s) * 0.75:
        regime = "offload_bound"
    elif t_train_cmp_s >= t_train_mem_s:
        regime = "compute_bound"
    else:
        regime = "memory_bound"

    ttft_ms = step_time_s * 1000.0
    if spec.is_local or spec.est_cu_per_hr <= 0.0:
        tok_s_per_cu: float | None = None
        train_tok_per_cu: float | None = None
        cost_1m: float | None = 0.0
    else:
        tok_s_per_cu = train_tok_per_sec / spec.est_cu_per_hr
        train_tok_per_cu = train_tok_per_sec * (3600.0 / spec.est_cu_per_hr)
        cost_1m = (1_000_000.0 / train_tok_per_cu) if (fits and train_tok_per_cu > 0.0) else None

    expected_wait_s = (
        0.0
        if spec.is_local
        else req.avg_hunt_attempt_s * ((1.0 - avail_p) / max(avail_p, 0.04))
    )
    wait_adj = _compute_wait_adjusted_roi(
        train_tok_per_cu, avail_p, expected_wait_s, req.session_hours, spec.is_local
    )
    blocked_reason = _check_budget_block(spec, req)

    est_cu_target: float | None = None
    est_hr_target: float | None = None
    if req.target_tokens and fits and train_tok_per_sec > 0.0:
        est_hr_target = float(req.target_tokens) / (train_tok_per_sec * 3600.0)
        est_cu_target = 0.0 if spec.is_local else est_hr_target * spec.est_cu_per_hr

    return UnitROIRecommendation(
        key=spec.key,
        label=spec.label,
        kind=spec.kind,
        is_colab=spec.is_colab,
        is_local=spec.is_local,
        rank=spec.rank,
        fits=fits,
        fit_note=fit_note,
        uses_host_offload=uses_offload,
        offload_gib=offload_gib,
        est_cu_per_hr=spec.est_cu_per_hr,
        tok_per_sec=0.0,
        tok_s_per_cu=tok_s_per_cu,
        tok_per_cu=None,
        train_tokens_per_sec=train_tok_per_sec,
        train_tokens_per_cu=train_tok_per_cu,
        cost_cu_per_1m_tokens=cost_1m,
        ttft_ms=ttft_ms,
        memory_gib=spec.memory_gib,
        usable_memory_gib=spec.usable_memory_gib,
        weights_gib=weights_gib,
        grads_gib=grad_gib,
        opt_state_gib=opt_gib,
        activations_gib=act_gib,
        kv_cache_gib=rollout_kv_gib,
        total_mem_gib=total_mem_gib,
        hbm_utilization=hbm_util,
        kv_bytes_per_token_no_turbo=kv_bytes_tok_no,
        kv_bytes_per_token_turbo=kv_bytes_tok_turbo,
        kv_compression_ratio=kv_comp_ratio,
        max_context_no_turbo_kv=max_ctx_no_turbo,
        max_context_with_turbo_kv=max_ctx_with_turbo,
        max_context_tokens=max_ctx_active,
        regime=regime,
        effective_precision=eff_prec,
        spec_speedup_x=spec_mult,
        m_pad=spec.m_pad,
        recommended_optimizer=opt_name,
        recommended_micro_batch=batch,
        recommended_grad_accum=max(1, int(req.grad_accum_steps)),
        availability_prob=avail_p,
        expected_wait_s=expected_wait_s,
        wait_adjusted_roi=wait_adj,
        objective_score=0.0,
        est_cu_for_target_tokens=est_cu_target,
        est_hours_for_target_tokens=est_hr_target,
        blocked_reason=blocked_reason,
    )


def _score_recommendation(rec: UnitROIRecommendation, task: str, objective: str) -> float:
    is_train = task != "inference"
    tps = rec.train_tokens_per_sec if is_train else rec.tok_per_sec
    roi = rec.train_tokens_per_cu if is_train else rec.tok_per_cu

    if objective == "max_throughput":
        return tps
    if objective == "min_cost":
        # Negative cost so higher score always wins sorting; tie-break by throughput
        if rec.est_cu_per_hr <= 0.0:
            return 1e9 + tps
        return -rec.est_cu_per_hr + min(tps, 1e6) * 1e-9
    if objective == "min_wait_adjusted_roi":
        if rec.is_local:
            return tps
        return rec.wait_adjusted_roi if rec.wait_adjusted_roi is not None else 0.0
    # Default: max_roi_per_cu
    if rec.is_local:
        # Local devices burn 0 CU/hr (infinite tokens/CU); rank ahead of paid cloud,
        # breaking ties among local accelerators by raw throughput.
        return 1e18 + tps
    return roi if roi is not None else 0.0


def _sort_recommendations(
    recs: list[UnitROIRecommendation],
    task: str,
    objective: str,
) -> tuple[UnitROIRecommendation, ...]:
    scored: list[UnitROIRecommendation] = []
    for r in recs:
        sc = _score_recommendation(r, task, objective)
        scored.append(UnitROIRecommendation(**{**asdict(r), "objective_score": sc}))

    scored.sort(
        key=lambda r: (
            1 if r.fits else 0,
            1 if r.blocked_reason is None else 0,
            r.objective_score,
            -r.rank,
        ),
        reverse=True,
    )
    return tuple(scored)


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------

def build_autopilot_config(
    rec: UnitROIRecommendation,
    req: AutoPilotRequest,
) -> dict[str, Any]:
    """Generate a ready-to-apply TrillEngine runtime/training/hunter config dict."""
    task = req.normalized_task()
    spec = _resolve_accel_spec(rec.key)
    is_train = task != "inference"

    dispatch_matmul = (
        "tpu_w4a8_i4_dot"
        if (
            spec.kind == "tpu"
            and spec.supports_w4a8_i4_dot
            and any(k in req.quant_mode.lower() for k in ("4", "w4"))
        )
        else (
            "fp8_e4m3"
            if (spec.supports_native_fp8 and "fp8" in req.quant_mode.lower())
            else "w4a16"
        )
    )
    dispatch_attn = "pallas_rpa_v3" if spec.supports_pallas_rpa else "tiled_flash_sdpa"

    runtime_cfg: dict[str, Any] = {
        "accelerator": rec.key,
        "serving_wired": False,
        "status": "module_ready_not_wired_in_engine",
        "active_flags": {
            "quant_mode": req.quant_mode,
            "kv_dtype": req.kv_dtype,
            "max_model_len": max(req.context_len, min(rec.max_context_tokens, 1_048_576))
            if rec.max_context_tokens > 0
            else req.context_len,
            "max_num_seqs": max(1, req.batch_size),
            "spec_method": "auto" if req.use_adaptive_spec else "none",
            "hbm_budget_gib": round(spec.usable_memory_gib, 2),
            "host_ram_budget_gib": round(spec.host_ram_gib, 2),
        },
        "planned_serving_hooks": {
            "status": "module_ready_not_wired_in_engine",
            "turbo_kv": {
                "module": "trill.memory.turbo_kv",
                "enabled": bool(req.use_turbo_kv),
                "mode": req.turbo_kv_mode if req.use_turbo_kv else None,
            },
            "adaptive_spec": {
                "module": "trill.runtime.adaptive_spec",
                "enabled": bool(req.use_adaptive_spec),
            },
            "chunked_scheduler": {
                "module": "trill.runtime.chunked_scheduler",
                "enabled": True,
                "m_pad": rec.m_pad,
            },
            "backend_dispatch": {
                "module": "trill.backends.dispatch",
                "effective_precision": rec.effective_precision,
                "dispatch_matmul": dispatch_matmul,
                "dispatch_attention": dispatch_attn,
                "moe_host_offload": rec.uses_host_offload,
            },
        },
    }

    training_cfg: dict[str, Any] | None = None
    if is_train:
        training_cfg = {
            "task": task,
            "model_params_b": req.model_params_b,
            "active_params_b": req.active_params_b or req.model_params_b,
            "optimizer": rec.recommended_optimizer,
            "precision": rec.effective_precision,
            "seq_len": req.context_len,
            "micro_batch_size": rec.recommended_micro_batch,
            "grad_accum_steps": rec.recommended_grad_accum,
            "remat": bool(req.remat),
            "lora_rank": req.lora_rank if task in ("lora", "dora", "qlora", "dpo", "grpo", "spec_grpo") else None,
            "galore_rank": req.galore_rank if rec.recommended_optimizer == "galore_muon" else None,
            "use_spec_rlvr": task == "spec_grpo",
            "grpo_group_size": req.grpo_group_size if task in ("grpo", "spec_grpo") else None,
            "host_offload_gib": round(rec.offload_gib, 2),
        }

    strategy = "cheapest" if req.normalized_objective() in ("max_roi_per_cu", "min_cost") else (
        "tpu-first" if spec.kind == "tpu" else "gpu-first"
    )
    hunter_targets = [rec.key] if rec.is_colab else ["v6e1", "g4", "a100"]
    cli_args = [
        "--targets",
        ",".join(hunter_targets),
        "--strategy",
        strategy,
    ]
    if req.max_units is not None:
        cli_args.extend(["--max-units", str(req.max_units)])
    if req.min_reserve_units > 0:
        cli_args.extend(["--min-reserve-units", str(req.min_reserve_units)])

    hunter_cfg: dict[str, Any] = {
        "targets": hunter_targets,
        "strategy": strategy,
        "max_units": req.max_units,
        "min_reserve_units": req.min_reserve_units,
        "verify_hw": True,
        "grace_seconds": 25,
        "cli_args": cli_args,
    }

    return {
        "target": rec.key,
        "accelerator": rec.label,
        "is_local": rec.is_local,
        "objective": req.normalized_objective(),
        "backend": {
            "hardware_key": rec.key,
            "serving_wired": False,
            "status": "module_ready_not_wired_in_engine",
            "planned_dispatch_matmul": dispatch_matmul,
            "planned_dispatch_attention": dispatch_attn,
            "m_pad": rec.m_pad,
        },
        "runtime": runtime_cfg,
        "training": training_cfg,
        "hunter": hunter_cfg,
        "roi_summary": {
            "estimates_mode": "analytical_roofline_modelled",
            "fits": rec.fits,
            "regime": rec.regime,
            "est_cu_per_hr": rec.est_cu_per_hr,
            "tok_per_sec": round(rec.tok_per_sec, 2),
            "tok_s_per_cu": round(rec.tok_s_per_cu, 3) if rec.tok_s_per_cu is not None else None,
            "tok_per_cu": round(rec.tok_per_cu, 1) if rec.tok_per_cu is not None else None,
            "train_tokens_per_sec": round(rec.train_tokens_per_sec, 2),
            "train_tokens_per_cu": round(rec.train_tokens_per_cu, 1) if rec.train_tokens_per_cu is not None else None,
            "cost_cu_per_1m_tokens": round(rec.cost_cu_per_1m_tokens, 4) if rec.cost_cu_per_1m_tokens is not None else None,
            "ttft_ms": round(rec.ttft_ms, 2),
            "hbm_utilization": round(rec.hbm_utilization, 4),
            "kv_compression_ratio": round(rec.kv_compression_ratio, 2),
            "max_context_no_turbo_kv": rec.max_context_no_turbo_kv,
            "max_context_with_turbo_kv": rec.max_context_with_turbo_kv,
            "availability_prob": round(rec.availability_prob, 4),
            "expected_wait_s": round(rec.expected_wait_s, 1),
        },
    }


def recommend_best_accelerator(req: AutoPilotRequest) -> AutoPilotPlan:
    """Evaluate candidate accelerators and return a ranked ``AutoPilotPlan``."""
    task = req.normalized_task()
    objective = req.normalized_objective()
    p_total = max(0.05, float(req.model_params_b))
    p_active = max(0.05, min(p_total, float(req.active_params_b or p_total)))
    rng = random.Random(req.seed)

    if req.candidate_targets:
        keys: list[str] = []
        for raw in req.candidate_targets:
            nk = normalize_accel_key(raw)
            if nk not in ACCELERATOR_SPECS:
                raise ValueError(
                    f"Unknown accelerator target {raw!r}; valid keys: {', '.join(ACCELERATOR_SPECS)}"
                )
            if nk not in keys:
                keys.append(nk)
    else:
        keys = list(COLAB_TARGETS)
        if req.include_local:
            keys.extend(LOCAL_TARGETS)

    recs: list[UnitROIRecommendation] = []
    for k in keys:
        spec = _resolve_accel_spec(k)
        avail_p = _resolve_availability(spec, req, rng)
        if task == "inference":
            recs.append(_evaluate_inference(spec, req, avail_p))
        else:
            recs.append(_evaluate_training(spec, req, task, avail_p))

    ranked = _sort_recommendations(recs, task, objective)
    warnings: list[str] = []
    feasible = [r for r in ranked if r.fits and r.blocked_reason is None]
    if not feasible:
        if any(r.fits for r in ranked):
            warnings.append("Fitting accelerators exist but are blocked by CU budget guardrails.")
        else:
            warnings.append(
                f"No candidate fits {p_total:g}B ({task}, ctx={req.context_len}, batch={req.batch_size}); "
                "enable quantization, TurboQuant-WH KV, QLoRA, or host offload."
            )

    best = feasible[0] if feasible else (ranked[0] if ranked else None)
    cfg = build_autopilot_config(best, req) if best is not None else {}

    # Enrich hunter targets list with all feasible Colab targets in ROI order
    if cfg and "hunter" in cfg:
        colab_order = [r.key for r in ranked if r.fits and r.is_colab and r.blocked_reason is None]
        if colab_order:
            cfg["hunter"]["targets"] = colab_order
            args = ["--targets", ",".join(colab_order), "--strategy", cfg["hunter"]["strategy"]]
            if req.max_units is not None:
                args.extend(["--max-units", str(req.max_units)])
            if req.min_reserve_units > 0:
                args.extend(["--min-reserve-units", str(req.min_reserve_units)])
            cfg["hunter"]["cli_args"] = args

    return AutoPilotPlan(
        task=task,
        objective=objective,
        model_params_b=p_total,
        active_params_b=p_active,
        context_len=int(req.context_len),
        batch_size=int(req.batch_size),
        quant_mode=req.quant_mode,
        use_turbo_kv=bool(req.use_turbo_kv),
        use_adaptive_spec=bool(req.use_adaptive_spec),
        recommended=best,
        rankings=ranked,
        config=cfg,
        warnings=tuple(warnings),
    )


def format_autopilot_table(plan: AutoPilotPlan) -> str:
    """Format an ``AutoPilotPlan`` as a crisp human-readable ROI table."""
    is_train = plan.task != "inference"
    metric_hdr = "TRAIN/S" if is_train else "TOK/S"
    roi_hdr = "TRN/CU" if is_train else "TOK/CU"
    lines = [
        (
            f"TrillEngine Auto-Pilot [MODELLED] — task={plan.task} objective={plan.objective} "
            f"model={plan.model_params_b:g}B (active {plan.active_params_b:g}B) "
            f"ctx={plan.context_len} batch={plan.batch_size} quant={plan.quant_mode} "
            f"turbo_kv={plan.use_turbo_kv} adaptive_spec={plan.use_adaptive_spec}"
        ),
        (
            f"{'UNIT':<10} {'FIT':<4} {'CU/HR':>5} {metric_hdr:>8} {roi_hdr:>11} "
            f"{'TTFT(ms)':>8} {'HBM%':>5} {'CTX(WH)':>8} {'AVAIL':>5} {'REGIME':<13} NOTE"
        ),
        "-" * 108,
    ]
    for r in plan.rankings:
        fit = "YES" if (r.fits and not r.blocked_reason) else ("CAP" if r.blocked_reason else "NO")
        tps = r.train_tokens_per_sec if is_train else r.tok_per_sec
        roi = r.train_tokens_per_cu if is_train else r.tok_per_cu
        roi_str = "local" if r.is_local else (f"{roi:,.0f}" if roi is not None else "-")
        ctx_str = f"{r.max_context_with_turbo_kv // 1024}K" if r.max_context_with_turbo_kv >= 1024 else str(r.max_context_with_turbo_kv)
        cu_str = "local" if r.is_local else f"{r.est_cu_per_hr:5.1f}"
        note = r.blocked_reason or r.fit_note
        star = "*" if (plan.recommended and r.key == plan.recommended.key) else " "
        lines.append(
            f"{star}{r.key:<9} {fit:<4} {cu_str:>5} {tps:8.1f} {roi_str:>11} "
            f"{r.ttft_ms:8.1f} {r.hbm_utilization * 100:4.0f}% {ctx_str:>8} "
            f"{r.availability_prob * 100:4.0f}% {r.regime:<13} {note}"
        )
    if plan.warnings:
        lines.append("")
        for w in plan.warnings:
            lines.append(f"WARNING: {w}")
    return "\n".join(lines)


__all__ = [
    "COLAB_TARGETS",
    "LOCAL_TARGETS",
    "TRAINING_TASKS",
    "OBJECTIVES",
    "ACCELERATOR_SPECS",
    "AutopilotAccelSpec",
    "AutoPilotRequest",
    "UnitROIRecommendation",
    "AutoPilotPlan",
    "infer_model_geometry",
    "availability_prior_from_heatmap",
    "recommend_best_accelerator",
    "build_autopilot_config",
    "format_autopilot_table",
]
