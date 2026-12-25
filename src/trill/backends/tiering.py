"""Universal HBM/VRAM <-> Pinned-Host-RAM Tiering Planner for TrillEngine.

Computes optimal hot expert residency ratios, KV cache tiering splits, and async
H2D prefetch overlap depth given device HBM/VRAM, PCIe DMA bandwidth, host RAM,
and model active/total weights — compatible with Project Maya's `TieredExpertManager`
(`<= 16 GiB` pinned_host segments, 15% host RAM safety reserve).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from trill.backends.hardware import AcceleratorProfile, detect_hardware

_GIB = 1024.0 ** 3
_GB = 1000.0 ** 3


@dataclass(frozen=True)
class TieringRequest:
    """Model & runtime memory footprint specification for tiering planning."""

    model_params_b: float
    active_params_b: Optional[float] = None
    total_experts: int = 1
    active_experts: int = 1
    num_layers: int = 32
    num_moe_layers: int = 0
    bytes_per_param_weight: float = 0.55
    ple_or_embed_host_gib: float = 0.0
    context_len: int = 8192
    batch_size: int = 1
    kv_bytes_per_token_per_layer: float = 1024.0
    kv_compression_ratio: float = 1.0
    reserve_hbm_gib: float = 1.5
    host_ram_reserve_fraction: float = 0.15
    step_compute_ms: float = 8.0
    host_ram_override_gib: Optional[float] = None
    probe_live_host_ram: bool = False

    def __post_init__(self) -> None:
        if self.model_params_b <= 0.0:
            raise ValueError(f"model_params_b must be > 0, got {self.model_params_b}")
        if self.total_experts < 1 or self.active_experts < 1:
            raise ValueError("total_experts and active_experts must be >= 1")
        if self.kv_compression_ratio <= 0.0:
            raise ValueError("kv_compression_ratio must be > 0")
        if not (0.0 <= self.host_ram_reserve_fraction < 1.0):
            raise ValueError("host_ram_reserve_fraction must be in [0, 1)")


@dataclass(frozen=True)
class TieringPlan:
    """Memory residency ratios and async prefetch parameters respecting hard RAM bounds."""

    hardware_key: str
    device_usable_hbm_gib: float
    host_usable_ram_gib: float
    dense_weight_gib: float
    total_expert_gib: float
    kv_total_gib: float
    kv_on_hbm_gib: float
    kv_on_host_gib: float
    hot_expert_gib: float
    cold_expert_host_gib: float
    ple_host_gib: float
    hot_expert_ratio: float
    hot_experts_per_layer: int
    kv_hbm_ratio: float
    ple_on_host: bool
    prefetch_depth: int
    dma_bytes_per_miss: float
    single_miss_dma_ms: float
    recommended_seg_cap_gib: float
    use_pinned_host: bool
    fits_total_system: bool
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "hardware_key": self.hardware_key,
            "device_usable_hbm_gib": round(self.device_usable_hbm_gib, 3),
            "host_usable_ram_gib": round(self.host_usable_ram_gib, 3),
            "dense_weight_gib": round(self.dense_weight_gib, 3),
            "total_expert_gib": round(self.total_expert_gib, 3),
            "kv_total_gib": round(self.kv_total_gib, 3),
            "kv_on_hbm_gib": round(self.kv_on_hbm_gib, 3),
            "kv_on_host_gib": round(self.kv_on_host_gib, 3),
            "hot_expert_gib": round(self.hot_expert_gib, 3),
            "cold_expert_host_gib": round(self.cold_expert_host_gib, 3),
            "ple_host_gib": round(self.ple_host_gib, 3),
            "hot_expert_ratio": round(self.hot_expert_ratio, 4),
            "hot_experts_per_layer": self.hot_experts_per_layer,
            "kv_hbm_ratio": round(self.kv_hbm_ratio, 4),
            "ple_on_host": self.ple_on_host,
            "prefetch_depth": self.prefetch_depth,
            "dma_bytes_per_miss": round(self.dma_bytes_per_miss, 1),
            "single_miss_dma_ms": round(self.single_miss_dma_ms, 4),
            "recommended_seg_cap_gib": self.recommended_seg_cap_gib,
            "use_pinned_host": self.use_pinned_host,
            "fits_total_system": self.fits_total_system,
            "notes": list(self.notes),
        }


class UniversalTieringPlanner:
    """Computes optimal device-HBM <-> pinned-host-RAM residency and async prefetch depth."""

    def _resolve_host_ram_gib(
        self, req: TieringRequest, profile: AcceleratorProfile
    ) -> float:
        if req.host_ram_override_gib is not None:
            raw_gib = float(req.host_ram_override_gib)
        elif req.probe_live_host_ram:
            try:
                from trill.memory.expert_tier import detect_host_ram_bytes

                raw_gib = float(detect_host_ram_bytes()) / _GIB
            except Exception:
                raw_gib = profile.default_host_ram_gib
        else:
            raw_gib = profile.default_host_ram_gib
        return max(0.0, raw_gib * (1.0 - req.host_ram_reserve_fraction))

    def plan(
        self,
        req: TieringRequest,
        profile: Optional[AcceleratorProfile] = None,
    ) -> TieringPlan:
        """Compute a bounded :class:`TieringPlan` for ``req`` on ``profile``."""
        hw = profile if profile is not None else detect_hardware()
        usable_hbm = hw.total_usable_memory_gib
        usable_host = self._resolve_host_ram_gib(req, hw)
        notes = []

        total_w_gib = (req.model_params_b * 1e9 * req.bytes_per_param_weight) / _GIB
        is_moe = req.total_experts > 1
        if is_moe:
            active_b = (
                req.active_params_b
                if req.active_params_b is not None
                else req.model_params_b * (req.active_experts / req.total_experts)
            )
            active_b = max(0.01, min(req.model_params_b, active_b))
            # Shared/attention/embedding dense trunk estimated conservatively as 10% of total
            # or active - routed_active, whichever is larger.
            routed_frac = max(0.0, 1.0 - req.active_experts / req.total_experts)
            est_routed_b = max(0.0, (req.model_params_b - active_b) / max(routed_frac, 1e-6))
            est_routed_b = min(req.model_params_b * 0.96, est_routed_b)
            total_expert_gib = (est_routed_b * 1e9 * req.bytes_per_param_weight) / _GIB
            dense_weight_gib = max(0.0, total_w_gib - total_expert_gib)
        else:
            total_expert_gib = 0.0
            dense_weight_gib = total_w_gib

        # KV cache footprint after TurboQuant/INT8/INT4 compression
        kv_raw_bytes = (
            float(req.batch_size)
            * float(req.context_len)
            * float(req.num_layers)
            * float(req.kv_bytes_per_token_per_layer)
        )
        kv_total_gib = (kv_raw_bytes / req.kv_compression_ratio) / _GIB

        # Priority placement in HBM: reserve -> dense trunk -> KV cache (up to 45% of free HBM
        # when MoE experts also need slots, else 100%) -> hot MoE experts.
        free_after_dense = usable_hbm - req.reserve_hbm_gib - dense_weight_gib
        fits_dense = free_after_dense >= 0.0
        free_hbm = max(0.0, free_after_dense)

        if not fits_dense:
            notes.append(
                f"Dense trunk ({dense_weight_gib:.2f} GiB) + reserve ({req.reserve_hbm_gib:.2f} GiB) "
                f"exceeds usable HBM ({usable_hbm:.2f} GiB)."
            )

        if is_moe and total_expert_gib > 0.0:
            # First give hot KV enough room without starving MoE experts (if both fit, keep all in HBM!).
            if kv_total_gib + total_expert_gib <= free_hbm:
                kv_on_hbm_gib = kv_total_gib
                hot_expert_gib = total_expert_gib
            else:
                kv_cap_gib = min(kv_total_gib, free_hbm * 0.45)
                kv_on_hbm_gib = kv_cap_gib
                hot_expert_gib = min(total_expert_gib, max(0.0, free_hbm - kv_on_hbm_gib))
        else:
            kv_on_hbm_gib = min(kv_total_gib, free_hbm)
            hot_expert_gib = 0.0

        kv_on_host_gib = max(0.0, kv_total_gib - kv_on_hbm_gib)
        cold_expert_host_gib = max(0.0, total_expert_gib - hot_expert_gib)

        hot_expert_ratio = (hot_expert_gib / total_expert_gib) if total_expert_gib > 0.0 else 1.0
        hot_expert_ratio = max(0.0, min(1.0, hot_expert_ratio))
        hot_experts_per_layer = (
            int(math.floor(hot_expert_ratio * req.total_experts)) if is_moe else req.total_experts
        )

        kv_hbm_ratio = (kv_on_hbm_gib / kv_total_gib) if kv_total_gib > 0.0 else 1.0
        kv_hbm_ratio = max(0.0, min(1.0, kv_hbm_ratio))

        ple_on_host = req.ple_or_embed_host_gib > 0.0
        ple_host_gib = float(req.ple_or_embed_host_gib)

        # Total host RAM demand check
        host_demand_gib = cold_expert_host_gib + kv_on_host_gib + ple_host_gib
        fits_host = host_demand_gib <= usable_host
        if not fits_host:
            notes.append(
                f"Host tier demand ({host_demand_gib:.2f} GiB) exceeds usable host RAM ({usable_host:.2f} GiB)."
            )

        # Async H2D prefetch depth calculation from PCIe bandwidth & per-layer compute window
        moe_layers = req.num_moe_layers if req.num_moe_layers > 0 else max(1, req.num_layers)
        if is_moe and total_expert_gib > 0.0:
            bytes_per_expert = (total_expert_gib * _GIB) / max(1, moe_layers * req.total_experts)
        else:
            bytes_per_expert = 0.0

        pcie_bytes_s = max(1e6, hw.pcie_bw_gbs * _GB)
        single_miss_dma_ms = (bytes_per_expert / pcie_bytes_s) * 1000.0 if bytes_per_expert > 0.0 else 0.0

        if cold_expert_host_gib <= 0.0 and kv_on_host_gib <= 0.0:
            prefetch_depth = 0
            notes.append("All weights and KV fit 100% resident in device HBM/VRAM — zero host DMA misses.")
        else:
            per_layer_ms = max(0.05, req.step_compute_ms / max(1, moe_layers))
            # Enough in-flight slots to hide DMA latency across neighboring layers (clamped [1, 8])
            if single_miss_dma_ms > 0.0:
                prefetch_depth = max(1, min(8, int(math.ceil(single_miss_dma_ms / per_layer_ms))))
            else:
                prefetch_depth = 2
            notes.append(
                f"Tiered pinned_host offload active (PCIe {hw.pcie_bw_gbs:.1f} GB/s, "
                f"single miss {single_miss_dma_ms:.2f} ms, overlap depth {prefetch_depth})."
            )

        # Match Maya kSegCapDefault = 16 GiB pinned_host segments (shrink on smaller RAM hosts)
        seg_cap = 16.0 if usable_host >= 32.0 else max(1.0, round(usable_host * 0.25, 1))
        use_pinned_host = hw.kind in ("tpu", "gpu")

        return TieringPlan(
            hardware_key=hw.key,
            device_usable_hbm_gib=usable_hbm,
            host_usable_ram_gib=usable_host,
            dense_weight_gib=dense_weight_gib,
            total_expert_gib=total_expert_gib,
            kv_total_gib=kv_total_gib,
            kv_on_hbm_gib=kv_on_hbm_gib,
            kv_on_host_gib=kv_on_host_gib,
            hot_expert_gib=hot_expert_gib,
            cold_expert_host_gib=cold_expert_host_gib,
            ple_host_gib=ple_host_gib,
            hot_expert_ratio=hot_expert_ratio,
            hot_experts_per_layer=hot_experts_per_layer,
            kv_hbm_ratio=kv_hbm_ratio,
            ple_on_host=ple_on_host,
            prefetch_depth=prefetch_depth,
            dma_bytes_per_miss=bytes_per_expert,
            single_miss_dma_ms=single_miss_dma_ms,
            recommended_seg_cap_gib=seg_cap,
            use_pinned_host=use_pinned_host,
            fits_total_system=bool(fits_dense and fits_host),
            notes=tuple(notes),
        )


__all__ = [
    "TieringPlan",
    "TieringRequest",
    "UniversalTieringPlanner",
]
