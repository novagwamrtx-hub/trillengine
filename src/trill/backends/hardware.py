"""Canonical hardware profiles and safe live/offline accelerator detection for TrillEngine.

Covers Google TPUs (v6e-1 Trillium, v5e-1, multi-chip slices), Colab/datacenter GPUs
(H100, A100, G4 RTX PRO 6000 Blackwell, L4, T4, AMD MI300X), consumer GPUs
(RTX 5090, RTX 4090, RTX 3090), and CPU fallback.

Colab CU/hr rates and binary-GiB memory capacities for the 7 Colab targets
(`v6e1`, `h100`, `g4`, `a100`, `l4`, `v5e1`, `t4`) are aligned 1:1 with
`scripts/hunt_apex.py` and `trill.config`.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, replace
from typing import Dict, Literal, Optional, Tuple

VendorKind = Literal["google", "nvidia", "amd", "cpu"]
DeviceKind = Literal["tpu", "gpu", "cpu"]

ENV_HARDWARE_OVERRIDE = "TRILL_HARDWARE_OVERRIDE"

PRECISION_BYTES_PER_PARAM: Dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "fp8_b128": 1.02,
    "w8a8": 1.02,
    "int8": 1.0,
    "int8_row": 1.01,
    "w4a8": 0.55,
    "w4a16": 0.55,
    "w4_g128": 0.55,
    "muse_int4_g256": 0.53,
    "nvfp4_g16": 0.56,
    "mxfp4_g32": 0.53,
    "w2a16": 0.30,
    "w2_g128": 0.30,
    "int4": 0.50,
}


def bytes_per_element(precision: str) -> float:
    """Return effective storage bytes per parameter (including group/block scales)."""
    key = precision.strip().lower()
    if key in PRECISION_BYTES_PER_PARAM:
        return PRECISION_BYTES_PER_PARAM[key]
    raise ValueError(
        f"Unknown precision {precision!r}; expected one of {sorted(PRECISION_BYTES_PER_PARAM)}"
    )


@dataclass(frozen=True)
class AcceleratorProfile:
    """Immutable hardware specification and roofline metadata for one execution target.

    Per-chip peak throughput values use dense (non-sparsity) systolic/tensor-core rates:
      - ``memory_gib`` / ``usable_memory_gib``: binary GiB (1024^3 B) per chip.
      - ``memory_bw_gbs``: decimal GB/s (10^9 B/s) per chip.
      - ``peak_*_tflops`` / ``peak_*_tops``: dense TFLOPS/TOPS (10^12 ops/s) per chip.
      - ``pcie_bw_gbs``: practical host <-> device DMA bandwidth in GB/s.
      - ``interconnect_bw_gbs``: chip-to-chip ICI / NVLink / xGMI bandwidth in GB/s.
      - ``colab_cu_per_hr``: Google Colab compute units/hr (0.0 for local targets). TPUs, A100 and L4 as
        billed in December 2026, the others estimated.
    """

    key: str
    label: str
    vendor: VendorKind
    kind: DeviceKind
    arch: str
    num_chips: int
    memory_gib: float
    usable_memory_gib: float
    memory_bw_gbs: float
    peak_bf16_tflops: float
    peak_fp16_tflops: float
    peak_fp8_tflops: float
    peak_int8_tops: float
    peak_int4_tops: float
    pcie_bw_gbs: float
    interconnect_bw_gbs: float
    default_host_ram_gib: float
    colab_cu_per_hr: float
    m_pad: int
    k_align: int
    n_align: int
    launch_overhead_us: float
    supported_dtypes: Tuple[str, ...]
    supported_kernels: Tuple[str, ...]
    supports_fp8: bool = False
    supports_int4_mxu: bool = False
    supports_pallas_tpu: bool = False
    supports_triton: bool = False
    colab_tier: bool = False
    is_local_fallback: bool = False
    peak_fp32_tflops: float = 0.0
    notes: str = ""

    # ------------------------------------------------------------------
    # Aggregate multi-chip properties
    # ------------------------------------------------------------------
    @property
    def total_memory_gib(self) -> float:
        return self.memory_gib * self.num_chips

    @property
    def total_usable_memory_gib(self) -> float:
        return self.usable_memory_gib * self.num_chips

    @property
    def total_memory_bw_gbs(self) -> float:
        return self.memory_bw_gbs * self.num_chips

    @property
    def total_bf16_tflops(self) -> float:
        return self.peak_bf16_tflops * self.num_chips

    @property
    def total_fp16_tflops(self) -> float:
        return self.peak_fp16_tflops * self.num_chips

    @property
    def total_fp8_tflops(self) -> float:
        return self.peak_fp8_tflops * self.num_chips

    @property
    def total_int8_tops(self) -> float:
        return self.peak_int8_tops * self.num_chips

    @property
    def total_int4_tops(self) -> float:
        return self.peak_int4_tops * self.num_chips

    @property
    def total_colab_cu_per_hr(self) -> float:
        return self.colab_cu_per_hr * self.num_chips

    # ------------------------------------------------------------------
    # Arithmetic intensity ridge points I* = peak_ops_s / memory_bw_bytes_s
    # ------------------------------------------------------------------
    @property
    def ridge_bf16(self) -> float:
        return self.ridge_point("bf16")

    @property
    def ridge_fp16(self) -> float:
        return self.ridge_point("fp16")

    @property
    def ridge_fp8(self) -> float:
        return self.ridge_point("fp8")

    @property
    def ridge_int8(self) -> float:
        return self.ridge_point("int8")

    @property
    def ridge_int4(self) -> float:
        return self.ridge_point("int4")

    @property
    def bf16_tflops_per_cu(self) -> float:
        cu = self.total_colab_cu_per_hr
        if cu <= 0.0:
            return 0.0
        return self.total_bf16_tflops / cu

    def peak_tflops_for_precision(self, precision: str, *, per_chip: bool = False) -> float:
        """Return effective dense compute throughput (TFLOPS/TOPS) for a kernel precision.

        Important hardware realism:
          - For W4A8 using dual signed int4 halves (``x_hi, x_lo`` in ``[-119, +119]``)
            on TPU v6e ``ragged_dot(i4, i4 -> i32)``, each token consumes 2 int4 rows,
            so effective throughput is ``min(peak_int4_tops / 2, peak_int8_tops)``.
          - For W4A16/W2A16, weights unpack in registers/VMEM and compute uses the BF16
            (or FP16 on Turing T4) systolic/tensor core peak.
        """
        p = precision.strip().lower()
        scale = 1.0 if per_chip else float(self.num_chips)
        if p == "fp32":
            base = self.peak_fp32_tflops if self.peak_fp32_tflops > 0.0 else (
                self.peak_bf16_tflops * 0.125 if self.peak_bf16_tflops > 0.0 else self.peak_fp16_tflops * 0.125
            )
        elif p == "bf16":
            base = self.peak_bf16_tflops
        elif p == "fp16":
            base = self.peak_fp16_tflops
        elif p in ("fp8", "fp8_b128"):
            base = self.peak_fp8_tflops
        elif p in ("int8", "w8a8", "int8_row"):
            base = self.peak_int8_tops
        elif p == "int4":
            base = self.peak_int4_tops
        elif p == "w4a8":
            if self.supports_int4_mxu and self.peak_int4_tops > 0.0:
                # Two int4 activation halves (x_hi, x_lo) per token -> half of raw i4xi4 TOPS.
                base = min(self.peak_int4_tops * 0.5, self.peak_int8_tops or self.peak_int4_tops * 0.5)
            elif self.peak_int8_tops > 0.0:
                base = self.peak_int8_tops
            else:
                base = self.peak_bf16_tflops or self.peak_fp16_tflops
        elif p in ("w4a16", "w4_g128", "muse_int4_g256", "nvfp4_g16", "mxfp4_g32", "w2a16", "w2_g128"):
            # Unpack-to-BF16 (or FP16 on GPUs without native BF16 tensor cores like T4).
            base = self.peak_bf16_tflops if self.peak_bf16_tflops > 0.0 else self.peak_fp16_tflops
        else:
            raise ValueError(f"Unsupported precision: {precision!r}")
        return base * scale

    def ridge_point(self, precision: str = "bf16") -> float:
        """Compute arithmetic intensity ridge point ``I* = peak_ops_s / bw_bytes_s``."""
        bw = self.total_memory_bw_gbs
        if bw <= 0.0:
            return 0.0
        peak_t = self.peak_tflops_for_precision(precision, per_chip=False)
        if peak_t <= 0.0:
            return 0.0
        # (TFLOPS * 1e12) / (GB/s * 1e9) == peak_t * 1000 / bw
        return (peak_t * 1000.0) / bw

    def align_m(self, m: int) -> int:
        """Pad batch/token dimension M to hardware alignment (always >= 8 on TPU)."""
        m_int = max(1, int(m))
        pad = max(1, int(self.m_pad))
        return max(pad, ((m_int + pad - 1) // pad) * pad)

    def to_dict(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "label": self.label,
            "vendor": self.vendor,
            "kind": self.kind,
            "arch": self.arch,
            "num_chips": self.num_chips,
            "memory_gib": self.memory_gib,
            "usable_memory_gib": self.usable_memory_gib,
            "total_memory_gib": round(self.total_memory_gib, 3),
            "total_usable_memory_gib": round(self.total_usable_memory_gib, 3),
            "memory_bw_gbs": self.memory_bw_gbs,
            "total_memory_bw_gbs": round(self.total_memory_bw_gbs, 2),
            "peak_bf16_tflops": self.peak_bf16_tflops,
            "peak_fp16_tflops": self.peak_fp16_tflops,
            "peak_fp8_tflops": self.peak_fp8_tflops,
            "peak_int8_tops": self.peak_int8_tops,
            "peak_int4_tops": self.peak_int4_tops,
            "pcie_bw_gbs": self.pcie_bw_gbs,
            "interconnect_bw_gbs": self.interconnect_bw_gbs,
            "default_host_ram_gib": self.default_host_ram_gib,
            "colab_cu_per_hr": self.colab_cu_per_hr,
            "m_pad": self.m_pad,
            "k_align": self.k_align,
            "n_align": self.n_align,
            "launch_overhead_us": self.launch_overhead_us,
            "ridge_bf16": round(self.ridge_bf16, 2),
            "ridge_fp8": round(self.ridge_fp8, 2),
            "ridge_int8": round(self.ridge_int8, 2),
            "ridge_int4": round(self.ridge_int4, 2),
            "bf16_tflops_per_cu": round(self.bf16_tflops_per_cu, 2),
            "supports_fp8": self.supports_fp8,
            "supports_int4_mxu": self.supports_int4_mxu,
            "supports_pallas_tpu": self.supports_pallas_tpu,
            "supports_triton": self.supports_triton,
            "colab_tier": self.colab_tier,
            "is_local_fallback": self.is_local_fallback,
            "supported_dtypes": list(self.supported_dtypes),
            "supported_kernels": list(self.supported_kernels),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Canonical Hardware Registry (13 profiles)
# ---------------------------------------------------------------------------

HARDWARE_PROFILES: Dict[str, AcceleratorProfile] = {
    "v6e1": AcceleratorProfile(
        key="v6e1",
        label="TPU v6e-1 (Trillium)",
        vendor="google",
        kind="tpu",
        arch="trillium_v6e",
        num_chips=1,
        memory_gib=31.24,
        usable_memory_gib=29.5,
        memory_bw_gbs=1638.0,
        peak_bf16_tflops=918.0,
        peak_fp16_tflops=918.0,
        peak_fp8_tflops=918.0,
        peak_int8_tops=1836.0,
        peak_int4_tops=3672.0,
        pcie_bw_gbs=27.7,  # Empirically measured pinned_host DMA on Colab v6e-1
        interconnect_bw_gbs=400.0,
        default_host_ram_gib=172.0,
        colab_cu_per_hr=7.1,
        m_pad=8,
        k_align=128,
        n_align=128,
        launch_overhead_us=18.0,
        supported_dtypes=("bf16", "fp32", "fp8", "int8", "int4"),
        supported_kernels=(
            "tpu_w4a8_hadamard_ragged_dot",
            "tpu_w8a8_mxu",
            "tpu_w4a16_xla",
            "pallas_rpa_v3",
            "tiled_flash_sdpa",
        ),
        supports_fp8=True,
        supports_int4_mxu=True,
        supports_pallas_tpu=True,
        supports_triton=False,
        colab_tier=True,
        peak_fp32_tflops=114.75,
        notes="128 MiB VMEM; always pad M >= 8 and keep W4A8 activations in [-119, +119].",
    ),
    "v5e1": AcceleratorProfile(
        key="v5e1",
        label="TPU v5e-1",
        vendor="google",
        kind="tpu",
        arch="v5e",
        num_chips=1,
        memory_gib=15.75,
        usable_memory_gib=14.5,
        memory_bw_gbs=819.0,
        peak_bf16_tflops=197.0,
        peak_fp16_tflops=197.0,
        peak_fp8_tflops=0.0,
        peak_int8_tops=393.0,
        peak_int4_tops=393.0,
        pcie_bw_gbs=14.0,
        interconnect_bw_gbs=200.0,
        default_host_ram_gib=47.0,
        colab_cu_per_hr=3.43,
        m_pad=8,
        k_align=128,
        n_align=128,
        launch_overhead_us=22.0,
        supported_dtypes=("bf16", "fp32", "int8"),
        supported_kernels=(
            "tpu_w8a8_mxu",
            "tpu_w4a16_xla",
            "pallas_rpa_v3",
            "tiled_flash_sdpa",
        ),
        supports_fp8=False,
        supports_int4_mxu=False,
        supports_pallas_tpu=True,
        supports_triton=False,
        colab_tier=True,
        peak_fp32_tflops=24.6,
        notes="Cost-efficient TPU slice; no native INT4 MXU, prefer W8A8 or W4A16.",
    ),
    "tpu_multichip": AcceleratorProfile(
        key="tpu_multichip",
        label="TPU v6e-4 Slice (Multi-Chip)",
        vendor="google",
        kind="tpu",
        arch="trillium_v6e",
        num_chips=4,
        memory_gib=31.24,
        usable_memory_gib=29.5,
        memory_bw_gbs=1638.0,
        peak_bf16_tflops=918.0,
        peak_fp16_tflops=918.0,
        peak_fp8_tflops=918.0,
        peak_int8_tops=1836.0,
        peak_int4_tops=3672.0,
        pcie_bw_gbs=27.7,
        interconnect_bw_gbs=400.0,
        default_host_ram_gib=384.0,
        colab_cu_per_hr=7.1,  # Per-chip rate; total_colab_cu_per_hr multiplies by num_chips
        m_pad=8,
        k_align=128,
        n_align=128,
        launch_overhead_us=25.0,
        supported_dtypes=("bf16", "fp32", "fp8", "int8", "int4"),
        supported_kernels=(
            "tpu_w4a8_hadamard_ragged_dot",
            "tpu_w8a8_mxu",
            "tpu_w4a16_xla",
            "pallas_rpa_v3",
            "tiled_flash_sdpa",
        ),
        supports_fp8=True,
        supports_int4_mxu=True,
        supports_pallas_tpu=True,
        supports_triton=False,
        colab_tier=False,
        peak_fp32_tflops=114.75,
        notes="Default 4-chip v6e-4 template; use make_multichip_profile(base, num_chips) to scale.",
    ),
    "h100": AcceleratorProfile(
        key="h100",
        label="NVIDIA H100 SXM5 80GB",
        vendor="nvidia",
        kind="gpu",
        arch="hopper",
        num_chips=1,
        memory_gib=74.5,
        usable_memory_gib=71.0,
        memory_bw_gbs=3350.0,
        peak_bf16_tflops=989.0,
        peak_fp16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        peak_int8_tops=1979.0,
        peak_int4_tops=0.0,
        pcie_bw_gbs=50.0,
        interconnect_bw_gbs=900.0,
        default_host_ram_gib=167.0,
        colab_cu_per_hr=11.6,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=12.0,
        supported_dtypes=("bf16", "fp16", "fp32", "fp8", "int8"),
        supported_kernels=(
            "gpu_fp8_e4m3",
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_fp8_matmul",
            "triton_flash_attn",
        ),
        supports_fp8=True,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=True,
        peak_fp32_tflops=67.0,
        notes="Hopper Tensor Core FP8 E4M3 powerhouse (3.35 TB/s HBM3).",
    ),
    "g4": AcceleratorProfile(
        key="g4",
        label="NVIDIA RTX PRO 6000 Blackwell (G4)",
        vendor="nvidia",
        kind="gpu",
        arch="blackwell",
        num_chips=1,
        memory_gib=89.4,
        usable_memory_gib=85.0,
        memory_bw_gbs=1792.0,
        peak_bf16_tflops=504.0,
        peak_fp16_tflops=504.0,
        peak_fp8_tflops=1008.0,
        peak_int8_tops=1008.0,
        peak_int4_tops=2016.0,
        pcie_bw_gbs=50.0,
        interconnect_bw_gbs=0.0,
        default_host_ram_gib=176.0,
        colab_cu_per_hr=12.4,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=12.0,
        supported_dtypes=("bf16", "fp16", "fp32", "fp8", "int8", "int4"),
        supported_kernels=(
            "gpu_fp8_e4m3",
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_fp8_matmul",
            "triton_flash_attn",
        ),
        supports_fp8=True,
        supports_int4_mxu=True,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=True,
        peak_fp32_tflops=125.0,
        notes="96 GB GDDR7 Blackwell workstation/server GPU (native FP8 & FP4/INT4).",
    ),
    "a100": AcceleratorProfile(
        key="a100",
        label="NVIDIA A100 40GB",
        vendor="nvidia",
        kind="gpu",
        arch="ampere",
        num_chips=1,
        memory_gib=37.2,
        usable_memory_gib=35.0,
        memory_bw_gbs=1555.0,
        peak_bf16_tflops=312.0,
        peak_fp16_tflops=312.0,
        peak_fp8_tflops=0.0,
        peak_int8_tops=624.0,
        peak_int4_tops=1248.0,
        pcie_bw_gbs=25.0,
        interconnect_bw_gbs=600.0,
        default_host_ram_gib=83.5,
        colab_cu_per_hr=9.59,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=14.0,
        supported_dtypes=("bf16", "fp16", "fp32", "int8", "int4"),
        supported_kernels=(
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_flash_attn",
        ),
        supports_fp8=False,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=True,
        peak_fp32_tflops=19.5,
        notes="Ampere HBM2e; no native FP8 — prefer Marlin W4A16 or BF16.",
    ),
    "a100_80": AcceleratorProfile(
        key="a100_80",
        label="NVIDIA A100 80GB",
        vendor="nvidia",
        kind="gpu",
        arch="ampere",
        num_chips=1,
        memory_gib=74.5,
        usable_memory_gib=71.0,
        memory_bw_gbs=2039.0,
        peak_bf16_tflops=312.0,
        peak_fp16_tflops=312.0,
        peak_fp8_tflops=0.0,
        peak_int8_tops=624.0,
        peak_int4_tops=1248.0,
        pcie_bw_gbs=25.0,
        interconnect_bw_gbs=600.0,
        default_host_ram_gib=167.0,
        colab_cu_per_hr=13.1,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=14.0,
        supported_dtypes=("bf16", "fp16", "fp32", "int8", "int4"),
        supported_kernels=(
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_flash_attn",
        ),
        supports_fp8=False,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=False,
        peak_fp32_tflops=19.5,
        notes="Ampere 80GB HBM2e (2.04 TB/s); prefer Marlin W4A16 or BF16.",
    ),
    "l4": AcceleratorProfile(
        key="l4",
        label="NVIDIA L4 24GB",
        vendor="nvidia",
        kind="gpu",
        arch="ada",
        num_chips=1,
        memory_gib=22.4,
        usable_memory_gib=20.5,
        memory_bw_gbs=300.0,
        peak_bf16_tflops=121.0,
        peak_fp16_tflops=121.0,
        peak_fp8_tflops=242.5,
        peak_int8_tops=242.5,
        peak_int4_tops=0.0,
        pcie_bw_gbs=24.0,
        interconnect_bw_gbs=0.0,
        default_host_ram_gib=53.0,
        colab_cu_per_hr=2.73,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=14.0,
        supported_dtypes=("bf16", "fp16", "fp32", "fp8", "int8", "int4"),
        supported_kernels=(
            "gpu_fp8_e4m3",
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_fp8_matmul",
            "triton_flash_attn",
        ),
        supports_fp8=True,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=True,
        peak_fp32_tflops=30.3,
        notes="Ada Lovelace inference GPU; native FP8 E4M3, bandwidth-constrained (300 GB/s).",
    ),
    "t4": AcceleratorProfile(
        key="t4",
        label="NVIDIA T4 16GB",
        vendor="nvidia",
        kind="gpu",
        arch="turing",
        num_chips=1,
        memory_gib=14.8,
        usable_memory_gib=13.5,
        memory_bw_gbs=320.0,
        peak_bf16_tflops=0.0,  # Turing has NO native BF16 Tensor Core!
        peak_fp16_tflops=65.0,
        peak_fp8_tflops=0.0,
        peak_int8_tops=130.0,
        peak_int4_tops=260.0,
        pcie_bw_gbs=12.5,
        interconnect_bw_gbs=0.0,
        default_host_ram_gib=12.7,
        colab_cu_per_hr=1.2,
        m_pad=16,
        k_align=64,
        n_align=64,
        launch_overhead_us=18.0,
        supported_dtypes=("fp16", "fp32", "int8", "int4"),
        supported_kernels=(
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_flash_attn",
        ),
        supports_fp8=False,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=True,
        peak_fp32_tflops=8.1,
        notes="Turing GPU: no native BF16 or FP8 — dispatch FP16 / W4A16-FP16.",
    ),
    "rtx5090": AcceleratorProfile(
        key="rtx5090",
        label="NVIDIA RTX 5090 32GB",
        vendor="nvidia",
        kind="gpu",
        arch="blackwell",
        num_chips=1,
        memory_gib=30.5,
        usable_memory_gib=29.0,
        memory_bw_gbs=1792.0,
        peak_bf16_tflops=209.5,  # Dense FP32-accumulate Tensor Core throughput
        peak_fp16_tflops=209.5,
        peak_fp8_tflops=838.0,   # FP16-accumulate peak (419.0 FP32-acc)
        peak_int8_tops=419.0,
        peak_int4_tops=1676.0,   # Native FP4 dense peak
        pcie_bw_gbs=50.0,
        interconnect_bw_gbs=0.0,
        default_host_ram_gib=64.0,
        colab_cu_per_hr=0.0,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=10.0,
        supported_dtypes=("bf16", "fp16", "fp32", "fp8", "int8", "int4"),
        supported_kernels=(
            "gpu_fp8_e4m3",
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_fp8_matmul",
            "triton_flash_attn",
        ),
        supports_fp8=True,
        supports_int4_mxu=True,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=False,
        peak_fp32_tflops=104.8,
        notes="Flagship consumer Blackwell GPU (32 GB GDDR7, 1.79 TB/s).",
    ),
    "rtx4090": AcceleratorProfile(
        key="rtx4090",
        label="NVIDIA RTX 4090 24GB",
        vendor="nvidia",
        kind="gpu",
        arch="ada",
        num_chips=1,
        memory_gib=22.5,
        usable_memory_gib=21.5,
        memory_bw_gbs=1008.0,
        peak_bf16_tflops=165.2,  # Dense FP32-accumulate Tensor Core throughput
        peak_fp16_tflops=165.2,
        peak_fp8_tflops=330.3,
        peak_int8_tops=330.3,
        peak_int4_tops=0.0,
        pcie_bw_gbs=25.0,
        interconnect_bw_gbs=0.0,
        default_host_ram_gib=64.0,
        colab_cu_per_hr=0.0,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=10.0,
        supported_dtypes=("bf16", "fp16", "fp32", "fp8", "int8", "int4"),
        supported_kernels=(
            "gpu_fp8_e4m3",
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_fp8_matmul",
            "triton_flash_attn",
        ),
        supports_fp8=True,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=False,
        peak_fp32_tflops=82.6,
        notes="Consumer Ada GPU with native FP8 E4M3 and 1 TB/s GDDR6X.",
    ),
    "rtx3090": AcceleratorProfile(
        key="rtx3090",
        label="NVIDIA RTX 3090 24GB",
        vendor="nvidia",
        kind="gpu",
        arch="ampere",
        num_chips=1,
        memory_gib=22.5,
        usable_memory_gib=21.5,
        memory_bw_gbs=936.0,
        peak_bf16_tflops=71.0,  # Dense FP32-accumulate Tensor Core throughput
        peak_fp16_tflops=71.0,
        peak_fp8_tflops=0.0,
        peak_int8_tops=142.0,
        peak_int4_tops=284.0,
        pcie_bw_gbs=25.0,
        interconnect_bw_gbs=112.5,  # NVLink 2-way optional
        default_host_ram_gib=64.0,
        colab_cu_per_hr=0.0,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=11.0,
        supported_dtypes=("bf16", "fp16", "fp32", "int8", "int4"),
        supported_kernels=(
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_flash_attn",
        ),
        supports_fp8=False,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=False,
        peak_fp32_tflops=35.6,
        notes="Consumer Ampere GPU; prefer Marlin W4A16 (936 GB/s GDDR6X).",
    ),
    "mi300x": AcceleratorProfile(
        key="mi300x",
        label="AMD Instinct MI300X 192GB",
        vendor="amd",
        kind="gpu",
        arch="cdna3",
        num_chips=1,
        memory_gib=179.0,
        usable_memory_gib=170.0,
        memory_bw_gbs=5300.0,
        peak_bf16_tflops=1307.4,
        peak_fp16_tflops=1307.4,
        peak_fp8_tflops=2614.9,
        peak_int8_tops=2614.9,
        peak_int4_tops=0.0,
        pcie_bw_gbs=50.0,
        interconnect_bw_gbs=896.0,  # Infinity Fabric / xGMI
        default_host_ram_gib=256.0,
        colab_cu_per_hr=0.0,
        m_pad=16,
        k_align=128,
        n_align=128,
        launch_overhead_us=14.0,
        supported_dtypes=("bf16", "fp16", "fp32", "fp8", "int8"),
        supported_kernels=(
            "gpu_fp8_e4m3",
            "gpu_w4a16_marlin",
            "tiled_flash_sdpa",
            "triton_fp8_matmul",
            "triton_flash_attn",
        ),
        supports_fp8=True,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=True,
        colab_tier=False,
        peak_fp32_tflops=163.4,
        notes="ROCm CDNA3 memory beast (192 GB HBM3, 5.3 TB/s, native FP8).",
    ),
    "cpu": AcceleratorProfile(
        key="cpu",
        label="Host CPU (Fallback)",
        vendor="cpu",
        kind="cpu",
        arch="host_cpu",
        num_chips=1,
        memory_gib=16.0,
        usable_memory_gib=12.0,
        memory_bw_gbs=51.2,
        peak_bf16_tflops=2.0,
        peak_fp16_tflops=1.0,
        peak_fp8_tflops=0.0,
        peak_int8_tops=4.0,
        peak_int4_tops=4.0,
        pcie_bw_gbs=51.2,
        interconnect_bw_gbs=0.0,
        default_host_ram_gib=16.0,
        colab_cu_per_hr=0.0,
        m_pad=1,
        k_align=16,
        n_align=16,
        launch_overhead_us=5.0,
        supported_dtypes=("fp32", "bf16", "fp16", "int8"),
        supported_kernels=(
            "cpu_bf16_fp32",
            "cpu_w4a16",
            "tiled_flash_sdpa",
        ),
        supports_fp8=False,
        supports_int4_mxu=False,
        supports_pallas_tpu=False,
        supports_triton=False,
        colab_tier=False,
        is_local_fallback=True,
        peak_fp32_tflops=0.5,
        notes="Offline-safe CPU execution fallback.",
    ),
}

COLAB_TARGET_KEYS: Tuple[str, ...] = ("v6e1", "h100", "g4", "a100", "l4", "v5e1", "t4")

HARDWARE_ALIASES: Dict[str, str] = {
    "tpu_v6e1": "v6e1",
    "tpuv6e1": "v6e1",
    "v6e-1": "v6e1",
    "trillium": "v6e1",
    "v6e": "v6e1",
    "tpu_v5e1": "v5e1",
    "tpuv5e1": "v5e1",
    "v5e-1": "v5e1",
    "v5e": "v5e1",
    "v6e4": "tpu_multichip",
    "v6e-4": "tpu_multichip",
    "tpu_v6e_multichip": "tpu_multichip",
    "multichip": "tpu_multichip",
    "h100sxm": "h100",
    "h100_80gb": "h100",
    "a100_40gb": "a100",
    "a100_80gb": "a100_80",
    "rtxpro6000": "g4",
    "rtx_pro_6000": "g4",
    "blackwell": "g4",
    "rtx_5090": "rtx5090",
    "5090": "rtx5090",
    "rtx_4090": "rtx4090",
    "4090": "rtx4090",
    "rtx_3090": "rtx3090",
    "3090": "rtx3090",
    "rocm_mi300x": "mi300x",
    "rocm": "mi300x",
    "amd_mi300x": "mi300x",
    "instinct_mi300x": "mi300x",
    "host": "cpu",
    "local_cpu": "cpu",
}


def normalize_hardware_key(raw: str) -> str:
    """Normalize a user/env hardware identifier into a canonical registry key."""
    key = raw.strip().lower().replace(" ", "").replace("-", "_")
    compact = key.replace("_", "")
    if key in HARDWARE_PROFILES:
        return key
    if compact in HARDWARE_PROFILES:
        return compact
    if key in HARDWARE_ALIASES:
        return HARDWARE_ALIASES[key]
    if compact in HARDWARE_ALIASES:
        return HARDWARE_ALIASES[compact]
    return compact


def make_multichip_profile(base_key: str = "v6e1", num_chips: int = 4) -> AcceleratorProfile:
    """Scale any base single-chip profile cleanly to a multi-chip slice or GPU node."""
    n = int(num_chips)
    if n < 1:
        raise ValueError(f"num_chips must be >= 1, got {num_chips}")
    canon = normalize_hardware_key(base_key)
    if canon == "tpu_multichip":
        base = HARDWARE_PROFILES["v6e1"]
    elif canon in HARDWARE_PROFILES:
        base = HARDWARE_PROFILES[canon]
    else:
        raise KeyError(f"Unknown base hardware profile {base_key!r}")
    if n == 1 and canon != "tpu_multichip":
        return base
    out_key = "tpu_multichip" if (base.kind == "tpu" and n > 1 and canon in ("v6e1", "tpu_multichip")) else base.key
    label = f"{base.label} x{n}"
    if base.key == "v6e1" and n > 1:
        label = f"TPU v6e-{n} Slice (Multi-Chip)"
    elif base.key == "v5e1" and n > 1:
        label = f"TPU v5e-{n} Slice (Multi-Chip)"
    return replace(
        base,
        key=out_key,
        label=label,
        num_chips=n,
        default_host_ram_gib=max(base.default_host_ram_gib, base.default_host_ram_gib * min(n, 4) * 0.5),
        launch_overhead_us=base.launch_overhead_us + (7.0 if n > 1 else 0.0),
        colab_tier=(base.colab_tier and n == 1),
    )


def get_hardware_profile(key: str, *, num_chips: Optional[int] = None) -> AcceleratorProfile:
    """Look up an ``AcceleratorProfile`` by key or alias (supports ``key:N`` syntax)."""
    raw = key.strip()
    parsed_chips = num_chips
    if ":" in raw:
        name_part, count_part = raw.split(":", 1)
        raw = name_part
        if parsed_chips is None:
            parsed_chips = int(count_part.strip())
    canon = normalize_hardware_key(raw)
    if canon not in HARDWARE_PROFILES:
        raise KeyError(
            f"Unknown hardware profile {key!r}; valid keys: {sorted(HARDWARE_PROFILES)}"
        )
    profile = HARDWARE_PROFILES[canon]
    if parsed_chips is not None and parsed_chips != profile.num_chips:
        return make_multichip_profile(canon, parsed_chips)
    return profile


def _match_gpu_name(name: str) -> Optional[str]:
    low = name.lower()
    if "mi300" in low:
        return "mi300x"
    if "rtx pro 6000" in low or ("blackwell" in low and "5090" not in low):
        return "g4"
    if "h100" in low:
        return "h100"
    if "a100" in low:
        return "a100"
    if "5090" in low:
        return "rtx5090"
    if "4090" in low:
        return "rtx4090"
    if "3090" in low:
        return "rtx3090"
    if re_contains_token(low, "l4"):
        return "l4"
    if re_contains_token(low, "t4"):
        return "t4"
    return None


def re_contains_token(text: str, tok: str) -> bool:
    """Match a short GPU token like 'l4' or 't4' on word boundaries."""
    import re

    return re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text) is not None


def _probe_nvidia_smi() -> Optional[AcceleratorProfile]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return None
        gpu_name = lines[0].split(",", 1)[0].strip()
        key = _match_gpu_name(gpu_name)
        if key is None:
            return None
        return get_hardware_profile(key, num_chips=len(lines))
    except Exception:
        return None


def _probe_rocm_smi() -> Optional[AcceleratorProfile]:
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showproductname"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        key = _match_gpu_name(proc.stdout)
        if key is None:
            return None
        return get_hardware_profile(key)
    except Exception:
        return None


def _probe_jax_devices() -> Optional[AcceleratorProfile]:
    try:
        import jax  # type: ignore

        devs = jax.devices()
        if not devs:
            return None
        d0 = devs[0]
        plat = str(getattr(d0, "platform", "")).lower()
        kind = str(getattr(d0, "device_kind", "")).lower()
        n = len(devs)

        if plat == "tpu":
            if "v6e" in kind or "v6 lite" in kind or "trillium" in kind:
                return make_multichip_profile("v6e1", n) if n > 1 else HARDWARE_PROFILES["v6e1"]
            if "v5e" in kind or "v5 lite" in kind:
                return make_multichip_profile("v5e1", n) if n > 1 else HARDWARE_PROFILES["v5e1"]
            # Unknown TPU generation -> conservative v6e/v5e scaling
            return make_multichip_profile("v6e1", n) if n > 1 else HARDWARE_PROFILES["v6e1"]

        if plat in ("gpu", "cuda", "rocm"):
            key = _match_gpu_name(kind)
            if key is not None:
                return get_hardware_profile(key, num_chips=n)
            if plat == "rocm":
                return get_hardware_profile("mi300x", num_chips=n)
            # Generic CUDA GPU fallback (A100-class spec unavailable -> safe L4 conservative profile)
            return None
        return None
    except Exception:
        return None


def detect_hardware(*, allow_subprocess: bool = True) -> AcceleratorProfile:
    """Safely detect the active accelerator offline or live without ever raising.

    Precedence:
      1. ``TRILL_HARDWARE_OVERRIDE`` environment variable (supports ``key`` or ``key:N``).
      2. Live ``jax.devices()`` inspection (TPU/CUDA/ROCm).
      3. Optional ``nvidia-smi`` / ``rocm-smi`` probe (when ``allow_subprocess=True``).
      4. Graceful offline fallback to ``HARDWARE_PROFILES["cpu"]``.
    """
    override = os.environ.get(ENV_HARDWARE_OVERRIDE, "").strip()
    if override:
        return get_hardware_profile(override)

    jax_profile = _probe_jax_devices()
    if jax_profile is not None:
        return jax_profile

    if allow_subprocess:
        nv_profile = _probe_nvidia_smi()
        if nv_profile is not None:
            return nv_profile
        amd_profile = _probe_rocm_smi()
        if amd_profile is not None:
            return amd_profile

    return HARDWARE_PROFILES["cpu"]


__all__ = [
    "AcceleratorProfile",
    "COLAB_TARGET_KEYS",
    "ENV_HARDWARE_OVERRIDE",
    "HARDWARE_ALIASES",
    "HARDWARE_PROFILES",
    "PRECISION_BYTES_PER_PARAM",
    "bytes_per_element",
    "detect_hardware",
    "get_hardware_profile",
    "make_multichip_profile",
    "normalize_hardware_key",
]
