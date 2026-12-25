"""Analytical roofline compiler for TrillEngine across TPUs, GPUs, and CPU.

Computes:
  - Arithmetic intensity ``I = FLOPS / Bytes_HBM`` vs ridge point ``I* = Peak_FLOPS / BW``
  - Regime classification (``memory_bound``, ``compute_bound``, ``balanced``, ``pcie_bound``)
  - Latency ``max(bytes_hbm / BW_eff, flops / FLOPS_eff, bytes_pcie / BW_pcie) + launch_overhead``
  - Optimal precision selection per accelerator (preserving TPU W4A8/W8A8, Hopper/Blackwell/Ada
    FP8 E4M3, Ampere/Turing W4A16-FP16, CPU BF16/FP32/W4A16)
  - Optimal batch/verify token count ``M*`` crossing the ridge sweet spot
  - Estimated ``tok/s`` and Colab ``tokens per CU`` (``tok_per_cu = tok/s * 3600 / cu_per_hr``)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from trill.backends.hardware import (
    AcceleratorProfile,
    bytes_per_element,
    detect_hardware,
)

RegimeKind = Literal["memory_bound", "compute_bound", "balanced", "pcie_bound"]

_KV_BYTES_PER_ELEM: Dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "fp8_ds_mla": 0.65,
    "int8": 1.03,
    "int4": 0.56,
    "turbo_wh4": 0.55,
    "turbo_wh4_qjl": 0.69,
}


def _estimate_layers_and_kv(
    model_params_b: float,
    kv_dtype: str,
    num_layers: Optional[int],
    kv_bytes_per_token_per_layer: Optional[float],
) -> Tuple[int, float]:
    """Return ``(num_layers, kv_bytes_per_token_per_layer)`` using sensible GQA heuristics."""
    p = max(0.05, float(model_params_b))
    layers = int(num_layers) if num_layers is not None else max(12, min(128, int(round(18.0 * (p ** 0.35)))))
    if kv_bytes_per_token_per_layer is not None:
        return layers, float(kv_bytes_per_token_per_layer)
    # Modern GQA LLMs (e.g. 2-4 KV heads, head_dim 128-256) keep ~1024-2048 elems/tok/layer (K+V)
    b_elem = _KV_BYTES_PER_ELEM.get(kv_dtype.strip().lower(), 1.03)
    kv_elems_per_tok_layer = 512.0 if p <= 8.0 else (1024.0 if p <= 45.0 else 2048.0)
    return layers, kv_elems_per_tok_layer * b_elem


def _effective_moe_active_params_b(
    total_params_b: float,
    active_params_b: float,
    num_tokens: int,
    num_experts: int,
    active_experts: int,
) -> float:
    """Coupon-collector expected active MoE parameter bytes touched for a batch of M tokens.

    At ``M = 1`` reads ``active_params_b``; as ``M`` grows smoothly approaches ``total_params_b``.
    """
    if num_experts <= 1 or active_experts <= 0 or active_experts >= num_experts:
        return active_params_b
    shared_b = max(0.0, active_params_b * 0.25)
    routed_total_b = max(0.0, total_params_b - shared_b)
    p_miss = max(0.0, 1.0 - float(active_experts) / float(num_experts))
    expected_frac = 1.0 - (p_miss ** max(1, int(num_tokens)))
    return min(total_params_b, max(active_params_b, shared_b + routed_total_b * expected_frac))


@dataclass(frozen=True)
class WorkloadSpec:
    """Hardware-independent workload description for roofline compilation."""

    model_params_b: float
    active_params_b: Optional[float] = None
    batch_size: int = 1
    tokens_per_seq: int = 1
    context_len: int = 2048
    num_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    kv_bytes_per_token_per_layer: Optional[float] = None
    kv_dtype: str = "int8"
    precision: str = "auto"
    is_moe: bool = False
    num_experts: int = 1
    active_experts: int = 1
    offloaded_weight_fraction: float = 0.0
    efficiency_bw: float = 0.78
    efficiency_compute: float = 0.72
    launch_overhead_us: Optional[float] = None

    def __post_init__(self) -> None:
        if self.model_params_b <= 0.0:
            raise ValueError(f"model_params_b must be > 0, got {self.model_params_b}")
        if self.batch_size < 1 or self.tokens_per_seq < 1:
            raise ValueError("batch_size and tokens_per_seq must be >= 1")
        if self.context_len < 1:
            raise ValueError("context_len must be >= 1")
        if not (0.0 <= self.offloaded_weight_fraction <= 1.0):
            raise ValueError("offloaded_weight_fraction must be in [0, 1]")

    @property
    def num_tokens(self) -> int:
        return max(1, int(self.batch_size) * int(self.tokens_per_seq))

    @property
    def eff_active_params_b(self) -> float:
        if self.active_params_b is None:
            return float(self.model_params_b)
        return max(0.01, min(float(self.model_params_b), float(self.active_params_b)))


@dataclass(frozen=True)
class RooflineEstimate:
    """Analytical roofline prediction for a `(profile, workload, precision)` tuple."""

    hardware_key: str
    precision: str
    regime: RegimeKind
    flops: float
    bytes_hbm: float
    bytes_pcie: float
    arithmetic_intensity: float
    ridge_point: float
    memory_time_ms: float
    compute_time_ms: float
    pcie_time_ms: float
    launch_overhead_ms: float
    total_latency_ms: float
    tokens_per_sec: float
    tok_per_cu: float
    utilization_bw: float
    utilization_compute: float
    padded_m: int
    fits_memory: bool
    weights_gib: float
    kv_gib: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "hardware_key": self.hardware_key,
            "precision": self.precision,
            "regime": self.regime,
            "flops": self.flops,
            "bytes_hbm": self.bytes_hbm,
            "bytes_pcie": self.bytes_pcie,
            "arithmetic_intensity": round(self.arithmetic_intensity, 3),
            "ridge_point": round(self.ridge_point, 3),
            "memory_time_ms": round(self.memory_time_ms, 5),
            "compute_time_ms": round(self.compute_time_ms, 5),
            "pcie_time_ms": round(self.pcie_time_ms, 5),
            "launch_overhead_ms": round(self.launch_overhead_ms, 5),
            "total_latency_ms": round(self.total_latency_ms, 5),
            "tokens_per_sec": round(self.tokens_per_sec, 3),
            "tok_per_cu": round(self.tok_per_cu, 3),
            "utilization_bw": round(self.utilization_bw, 4),
            "utilization_compute": round(self.utilization_compute, 4),
            "padded_m": self.padded_m,
            "fits_memory": self.fits_memory,
            "weights_gib": round(self.weights_gib, 3),
            "kv_gib": round(self.kv_gib, 3),
        }


@dataclass(frozen=True)
class ExecutionPlan:
    """Compiled backend execution plan produced by :func:`compile_execution_plan`."""

    hardware: AcceleratorProfile
    workload: WorkloadSpec
    selected_precision: str
    kernel_family: str
    attention_backend: str
    optimal_batch_m: int
    m_pad: int
    estimate: RooflineEstimate
    candidates: Tuple[RooflineEstimate, ...]
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "hardware_key": self.hardware.key,
            "hardware_label": self.hardware.label,
            "num_chips": self.hardware.num_chips,
            "selected_precision": self.selected_precision,
            "kernel_family": self.kernel_family,
            "attention_backend": self.attention_backend,
            "optimal_batch_m": self.optimal_batch_m,
            "m_pad": self.m_pad,
            "estimate": self.estimate.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "notes": list(self.notes),
        }


def candidate_precisions(profile: AcceleratorProfile) -> Tuple[str, ...]:
    """Return supported kernel precisions to evaluate on ``profile``."""
    if profile.kind == "tpu":
        if profile.supports_int4_mxu:
            return ("w4a8", "w4a16", "w8a8", "bf16")
        return ("w4a16", "w8a8", "bf16")
    if profile.kind == "gpu":
        if profile.supports_fp8:
            return ("w4a16", "fp8", "w8a8", "bf16")
        if profile.peak_bf16_tflops > 0.0:
            return ("w4a16", "bf16", "fp16")
        return ("w4a16", "fp16")
    return ("w4a16", "bf16", "fp32")


def _select_kernel_family(profile: AcceleratorProfile, precision: str) -> str:
    p = precision.lower()
    if profile.kind == "tpu":
        if p == "w4a8" and profile.supports_int4_mxu:
            return "tpu_w4a8_hadamard_ragged_dot"
        if p in ("w8a8", "int8", "int8_row"):
            return "tpu_w8a8_mxu"
        if p in ("w4a16", "w4_g128", "w2a16", "w2_g128"):
            return "tpu_w4a16_xla"
        return "tpu_bf16_mxu"
    if profile.kind == "gpu":
        if p in ("fp8", "fp8_b128") and profile.supports_fp8:
            return "gpu_fp8_e4m3"
        if p in ("w4a16", "w4_g128", "w4a8", "w2a16", "muse_int4_g256", "nvfp4_g16", "mxfp4_g32"):
            return "gpu_w4a16_marlin"
        return "gpu_fp16_bf16"
    if p in ("w4a16", "w4_g128", "w4a8"):
        return "cpu_w4a16"
    return "cpu_bf16_fp32"


def estimate_roofline(
    profile: AcceleratorProfile,
    workload: WorkloadSpec,
    precision: Optional[str] = None,
) -> RooflineEstimate:
    """Compute exact analytical roofline metrics for one `(profile, workload, precision)`."""
    prec = (precision or workload.precision).strip().lower()
    if prec == "auto":
        prec = candidate_precisions(profile)[0]

    b_per_param = bytes_per_element(prec)
    m_raw = workload.num_tokens
    m_pad = profile.align_m(m_raw)
    total_b = float(workload.model_params_b)
    active_b = workload.eff_active_params_b
    if workload.is_moe and workload.num_experts > workload.active_experts:
        read_params_b = _effective_moe_active_params_b(
            total_b, active_b, m_raw, workload.num_experts, workload.active_experts
        )
    else:
        read_params_b = active_b

    # FLOPS: 2 * P_active * M_pad + attention 4 * L * B * T * ctx * d_head (linear+attn term)
    layers, kv_b_tok_layer = _estimate_layers_and_kv(
        total_b, workload.kv_dtype, workload.num_layers, workload.kv_bytes_per_token_per_layer
    )
    linear_flops = 2.0 * (active_b * 1e9) * float(m_pad)
    # Approximate GQA/MQA attention FLOPs proportional to KV bytes per token (2 FMA * Q_heads/KV_heads)
    hidden = workload.hidden_size or int(round((total_b * 1e9 / (12.0 * layers)) ** 0.5))
    attn_flops = 2.0 * float(m_raw) * float(workload.context_len) * float(layers) * float(max(128, min(hidden, 4096))) * 0.25
    total_flops = linear_flops + attn_flops

    # Weight traffic split between HBM/VRAM and PCIe host offload
    total_weight_bytes_all = total_b * 1e9 * b_per_param
    active_weight_bytes = read_params_b * 1e9 * b_per_param
    off_frac = workload.offloaded_weight_fraction
    bytes_pcie = active_weight_bytes * off_frac
    hbm_weight_bytes = active_weight_bytes * (1.0 - off_frac)

    # KV cache residency & read traffic
    kv_total_bytes = float(workload.batch_size) * float(workload.context_len) * float(layers) * kv_b_tok_layer
    # Activation read/write traffic (~2 * act_dtype * M_pad * hidden * layers)
    act_b = 2.0 if prec not in ("fp32",) else 4.0
    act_bytes = 2.0 * act_b * float(m_pad) * float(hidden) * float(layers)
    bytes_hbm = max(1.0, hbm_weight_bytes + kv_total_bytes + act_bytes)

    bw_eff_bytes_s = max(1e6, profile.total_memory_bw_gbs * 1e9 * workload.efficiency_bw)
    peak_t = profile.peak_tflops_for_precision(prec, per_chip=False)
    if peak_t <= 0.0:
        # Gracefully fall back to FP16/FP32 peak if a precision lacks native hardware support
        peak_t = max(
            profile.total_fp16_tflops,
            profile.total_bf16_tflops,
            profile.peak_fp32_tflops * profile.num_chips,
            0.1,
        )
    compute_eff_flops_s = max(1e6, peak_t * 1e12 * workload.efficiency_compute)
    pcie_eff_bytes_s = max(1e6, profile.pcie_bw_gbs * 1e9 * 0.85)

    mem_ms = (bytes_hbm / bw_eff_bytes_s) * 1000.0
    cmp_ms = (total_flops / compute_eff_flops_s) * 1000.0
    pcie_ms = (bytes_pcie / pcie_eff_bytes_s) * 1000.0 if bytes_pcie > 0.0 else 0.0
    launch_us = workload.launch_overhead_us if workload.launch_overhead_us is not None else profile.launch_overhead_us
    # Scale per-step kernel launch overhead lightly across layers (fused graph amortizes most launches)
    launch_ms = (float(launch_us) * max(1.0, layers * 0.25)) / 1000.0

    bottle_ms = max(mem_ms, cmp_ms, pcie_ms)
    total_ms = bottle_ms + launch_ms

    # Compute effective arithmetic intensity & ridge point
    arith_i = total_flops / bytes_hbm
    eff_ridge = compute_eff_flops_s / bw_eff_bytes_s

    if pcie_ms > 0.0 and pcie_ms >= mem_ms and pcie_ms >= cmp_ms:
        regime: RegimeKind = "pcie_bound"
    elif abs(arith_i - eff_ridge) / max(eff_ridge, 1e-9) <= 0.08:
        regime = "balanced"
    elif arith_i < eff_ridge:
        regime = "memory_bound"
    else:
        regime = "compute_bound"

    tok_per_s = (float(m_raw) / total_ms) * 1000.0 if total_ms > 0.0 else 0.0
    cu_hr = profile.total_colab_cu_per_hr
    tok_per_cu = (tok_per_s * 3600.0 / cu_hr) if cu_hr > 0.0 else 0.0

    util_bw = min(1.0, mem_ms / total_ms) if total_ms > 0.0 else 0.0
    util_cmp = min(1.0, cmp_ms / total_ms) if total_ms > 0.0 else 0.0

    resident_weight_bytes = total_weight_bytes_all * (1.0 - off_frac)
    weights_gib = resident_weight_bytes / (1024.0 ** 3)
    kv_gib = kv_total_bytes / (1024.0 ** 3)
    fits = (weights_gib + kv_gib) <= profile.total_usable_memory_gib

    return RooflineEstimate(
        hardware_key=profile.key,
        precision=prec,
        regime=regime,
        flops=total_flops,
        bytes_hbm=bytes_hbm,
        bytes_pcie=bytes_pcie,
        arithmetic_intensity=arith_i,
        ridge_point=eff_ridge,
        memory_time_ms=mem_ms,
        compute_time_ms=cmp_ms,
        pcie_time_ms=pcie_ms,
        launch_overhead_ms=launch_ms,
        total_latency_ms=total_ms,
        tokens_per_sec=tok_per_s,
        tok_per_cu=tok_per_cu,
        utilization_bw=util_bw,
        utilization_compute=util_cmp,
        padded_m=m_pad,
        fits_memory=fits,
        weights_gib=weights_gib,
        kv_gib=kv_gib,
    )


def optimal_verify_m(
    profile: AcceleratorProfile,
    workload: WorkloadSpec,
    precision: Optional[str] = None,
) -> int:
    """Compute optimal batch/verify token count ``M*`` matching the accelerator ridge point.

    For dense weights of ``b`` bytes/param, linear arithmetic intensity is ``2*M / b``.
    Setting ``2*M / b == I*_eff`` yields ``M* = I*_eff * b / 2``, padded up to ``profile.m_pad``.
    """
    prec = (precision or workload.precision).strip().lower()
    if prec == "auto":
        prec = candidate_precisions(profile)[0]
    b_per_param = bytes_per_element(prec)
    bw_eff = max(1e6, profile.total_memory_bw_gbs * 1e9 * workload.efficiency_bw)
    peak_t = profile.peak_tflops_for_precision(prec, per_chip=False)
    if peak_t <= 0.0:
        return profile.align_m(1)
    compute_eff = peak_t * 1e12 * workload.efficiency_compute
    eff_ridge = compute_eff / bw_eff
    m_star = (eff_ridge * b_per_param) / 2.0
    m_clamped = max(1, min(2048, int(math.ceil(m_star))))
    return profile.align_m(m_clamped)


def compile_execution_plan(
    workload: WorkloadSpec,
    profile: Optional[AcceleratorProfile] = None,
) -> ExecutionPlan:
    """Compile the optimal hardware-adaptive execution plan for ``workload``.

    If ``profile`` is omitted, safely detects the active accelerator via :func:`detect_hardware`.
    Evaluates all supported precisions on the target hardware and picks the fastest
    memory-fitting option (or fastest overall with a warning note if none fits HBM).
    """
    hw = profile if profile is not None else detect_hardware()
    req_prec = workload.precision.strip().lower()
    precs: Sequence[str] = candidate_precisions(hw) if req_prec == "auto" else (req_prec,)

    estimates: List[RooflineEstimate] = [estimate_roofline(hw, workload, p) for p in precs]
    # Prefer memory-fitting options first, then maximize tokens_per_sec
    ranked = sorted(
        estimates,
        key=lambda e: (1 if e.fits_memory else 0, e.tokens_per_sec),
        reverse=True,
    )
    best = ranked[0]
    kernel_family = _select_kernel_family(hw, best.precision)
    attn_backend = "pallas_rpa_v3" if hw.kind == "tpu" else "tiled_flash_sdpa"
    opt_m = optimal_verify_m(hw, workload, best.precision)

    notes: List[str] = []
    if not best.fits_memory:
        notes.append(
            f"Model ({best.weights_gib:.2f} GiB) + KV ({best.kv_gib:.2f} GiB) exceeds usable "
            f"{hw.total_usable_memory_gib:.2f} GiB on {hw.label}; enable host offloading or multi-chip sharding."
        )
    if hw.kind == "tpu":
        notes.append(f"Enforce M_pad >= {hw.m_pad} (padded M={best.padded_m}) to avoid MXU sublane stalls.")
    if best.precision == "w4a8" and hw.supports_int4_mxu:
        notes.append("Using bit-exact [-119, +119] activation guard for ragged_dot(i4, i4 -> i32).")
    if hw.key == "t4" and best.precision == "bf16":
        notes.append("T4 Turing lacks native BF16 Tensor Cores; prefer fp16 or w4a16.")

    return ExecutionPlan(
        hardware=hw,
        workload=workload,
        selected_precision=best.precision,
        kernel_family=kernel_family,
        attention_backend=attn_backend,
        optimal_batch_m=opt_m,
        m_pad=hw.m_pad,
        estimate=best,
        candidates=tuple(ranked),
        notes=tuple(notes),
    )


__all__ = [
    "ExecutionPlan",
    "RegimeKind",
    "RooflineEstimate",
    "WorkloadSpec",
    "candidate_precisions",
    "compile_execution_plan",
    "estimate_roofline",
    "optimal_verify_m",
]
