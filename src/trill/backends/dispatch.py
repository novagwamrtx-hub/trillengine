"""Hardware-adaptive kernel dispatcher and multi-chip sharding mesh planner.

Automatically routes:
  - Quantized matmul:
      * TPU v6e (`v6e1`, `tpu_multichip`) -> bit-exact `W4A8` Hadamard `ragged_dot(i4, i4 -> i32)`
        preserving the exact `[-119, +119]` activation decomposition guard & `M_pad >= 8`,
        or `W8A8` / `W4A16` XLA.
      * TPU v5e (`v5e1`) -> `W8A8` or `W4A16` XLA.
      * Hopper / Blackwell / Ada / CDNA3 -> FP8 E4M3 or Marlin W4A16.
      * Ampere / Turing -> Marlin W4A16 (FP16 compute on T4 Turing!).
      * CPU fallback -> BF16/FP32 or W4A16.
  - Attention:
      * TPU -> Pallas RPA v3 (cleanly calling `trill.kernels.paged_attention`).
      * GPU / CPU -> `tiled_flash_sdpa` (or JAX paged fallback when `kv_cache` is supplied).
  - Multi-chip topology:
      * `MultiChipMeshPlan` / `build_multichip_mesh_plan` for TPU ICI slices & multi-GPU nodes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple

import jax
import jax.numpy as jnp

from trill.backends.gpu_kernels import (
    W4A16MarlinWeight,
    fp8_e4m3_matmul,
    tiled_flash_sdpa,
    w4a16_marlin_pack,
    w4a16_matmul,
)
from trill.backends.hardware import AcceleratorProfile, detect_hardware
from trill.backends.roofline import ExecutionPlan, WorkloadSpec, compile_execution_plan


def decompose_w4a8_exact(x_f32: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Bit-exact symmetric `[-119, +119]` activation split into two signed `jnp.int4` halves.

    CRITICAL: Never use 120! `(120 + 8) // 16 == +8`, which overflows signed `int4 [-8, +7]`
    to `-8` and sign-flips the peak activation channel on every token.
    """
    amax = jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True)
    xsc = jnp.maximum(amax / jnp.float32(119.0), jnp.float32(1e-8))
    xi = jnp.clip(jnp.rint(x_f32 / xsc), -119.0, 119.0).astype(jnp.int32)
    x_hi = jnp.floor_divide(xi + 8, 16)
    x_lo = xi - 16 * x_hi
    return x_hi.astype(jnp.int4), x_lo.astype(jnp.int4), xsc


def w4a8_ragged_dot_safe(
    x: jax.Array,
    w_e_i4: jax.Array,
    group_sizes: jax.Array,
    w_scales: Optional[jax.Array] = None,
    *,
    out_dtype=jnp.bfloat16,
) -> jax.Array:
    """Execute bit-exact W4A8 (`16 * x_hi + x_lo`) ragged dot with `[-119, +119]` guard.

    Uses `jax.lax.ragged_dot(i4, i4 -> i32)` natively on TPU v6e (with exact CPU-safe fallback
    when `ragged_dot` rejects `int4` on non-TPU platforms).
    """
    x_hi, x_lo, xsc = decompose_w4a8_exact(x.astype(jnp.float32))
    m, k = x.shape
    num_e, _, n = w_e_i4.shape
    gs = group_sizes.astype(jnp.int32)

    if jax.default_backend() == "tpu" and hasattr(jax.lax, "ragged_dot"):
        x_hilo = jnp.stack([x_hi, x_lo], axis=1).reshape(-1, k)
        y_hilo = jax.lax.ragged_dot(x_hilo, w_e_i4, gs * 2, preferred_element_type=jnp.int32)
        y2 = y_hilo.reshape(m, 2, n)
        out = (16.0 * y2[:, 0, :].astype(jnp.float32) + y2[:, 1, :].astype(jnp.float32)) * xsc
    else:
        # Pure-JAX bit-identical int32 accumulation for CPU/GPU offline verification
        xi = (16 * x_hi.astype(jnp.int32) + x_lo.astype(jnp.int32)).astype(jnp.float32)
        wf = w_e_i4.astype(jnp.float32)
        e_ids = jnp.repeat(jnp.arange(num_e, dtype=jnp.int32), gs, total_repeat_length=m)
        out_raw = jnp.einsum("mk,mkn->mn", xi, wf[e_ids])
        out = out_raw * xsc

    if w_scales is not None:
        if w_scales.ndim == 2 and w_scales.shape[0] == num_e:
            e_ids = jnp.repeat(jnp.arange(num_e, dtype=jnp.int32), gs, total_repeat_length=m)
            out = out * w_scales[e_ids].astype(jnp.float32)
        else:
            out = out * w_scales.astype(jnp.float32)
    return out.astype(out_dtype)


# ---------------------------------------------------------------------------
# Multi-Chip Sharding Mesh Planner (TPU slices & Multi-GPU nodes)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MultiChipMeshPlan:
    """TP / EP / FSDP / DP mesh topology plan for multi-chip TPUs and multi-GPU nodes."""

    hardware_key: str
    chip_count: int
    axis_names: Tuple[str, ...]
    axis_sizes: Tuple[int, ...]
    dp: int
    fsdp: int
    ep: int
    tp: int
    strategy: str
    total_memory_gib: float
    interconnect_bw_gbs: float
    estimated_collective_ms: float
    sharding_rules: Tuple[Tuple[str, Tuple[Optional[str], ...]], ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "hardware_key": self.hardware_key,
            "chip_count": self.chip_count,
            "axis_names": list(self.axis_names),
            "axis_sizes": list(self.axis_sizes),
            "dp": self.dp,
            "fsdp": self.fsdp,
            "ep": self.ep,
            "tp": self.tp,
            "strategy": self.strategy,
            "total_memory_gib": round(self.total_memory_gib, 3),
            "interconnect_bw_gbs": self.interconnect_bw_gbs,
            "estimated_collective_ms": round(self.estimated_collective_ms, 5),
            "sharding_rules": {k: list(v) for k, v in self.sharding_rules},
        }

    def create_jax_mesh(self) -> Optional[Any]:
        """Instantiate a `jax.sharding.Mesh` when enough live devices exist (else None)."""
        try:
            devs = jax.devices()
            if len(devs) < self.chip_count:
                return None
            import numpy as np
            from jax.sharding import Mesh

            arr = np.array(devs[: self.chip_count]).reshape(self.axis_sizes)
            return Mesh(arr, axis_names=self.axis_names)
        except Exception:
            return None


def _largest_divisor_le(n: int, limit: int) -> int:
    best = 1
    for d in range(1, min(n, limit) + 1):
        if n % d == 0:
            best = d
    return best


def build_multichip_mesh_plan(
    profile: AcceleratorProfile,
    *,
    num_chips: Optional[int] = None,
    model_params_b: float = 35.0,
    bytes_per_param: float = 0.55,
    num_experts: int = 1,
    mode: Literal["inference", "training"] = "inference",
    tp: Optional[int] = None,
    ep: Optional[int] = None,
    fsdp: Optional[int] = None,
    dp: Optional[int] = None,
) -> MultiChipMeshPlan:
    """Compute a balanced `(dp, fsdp, ep, tp)` mesh topology for TPU slices & GPU nodes."""
    chips = max(1, int(num_chips if num_chips is not None else profile.num_chips))
    weight_gib = float(model_params_b) * float(bytes_per_param) * (1e9 / (1024.0 ** 3))
    per_chip_usable = max(1.0, profile.usable_memory_gib)
    min_model_parallel = max(1, int(math.ceil(weight_gib / (per_chip_usable * 0.78))))

    if all(v is not None for v in (dp, fsdp, ep, tp)):
        dp_v, fsdp_v, ep_v, tp_v = int(dp), int(fsdp), int(ep), int(tp)  # type: ignore[arg-type]
        if dp_v * fsdp_v * ep_v * tp_v != chips:
            raise ValueError(
                f"Mesh product dp*fsdp*ep*tp ({dp_v}*{fsdp_v}*{ep_v}*{tp_v}) must equal num_chips={chips}"
            )
        strategy = "explicit"
    elif chips == 1:
        dp_v = fsdp_v = ep_v = tp_v = 1
        strategy = "single_chip"
    elif mode == "training":
        tp_v = tp if tp is not None else _largest_divisor_le(chips, min(4, min_model_parallel))
        rem = chips // tp_v
        ep_v = ep if ep is not None else (_largest_divisor_le(rem, min(4, num_experts)) if num_experts >= 8 else 1)
        rem2 = rem // ep_v
        fsdp_v = fsdp if fsdp is not None else rem2
        dp_v = dp if dp is not None else max(1, rem2 // fsdp_v)
        strategy = "training_fsdp_ep_tp" if ep_v > 1 else "training_fsdp_tp"
    else:
        # Inference: prefer EP for large MoE models, TP for dense/oversized weights, DP for throughput.
        if num_experts >= 8:
            ep_v = ep if ep is not None else _largest_divisor_le(chips, min(chips, num_experts))
            rem = chips // ep_v
            tp_v = tp if tp is not None else (_largest_divisor_le(rem, min_model_parallel) if min_model_parallel > 1 else 1)
            fsdp_v = 1
            dp_v = max(1, rem // tp_v)
            strategy = "inference_ep_tp" if tp_v > 1 else "inference_ep"
        else:
            tp_v = tp if tp is not None else _largest_divisor_le(chips, min(8, min_model_parallel))
            fsdp_v = 1
            ep_v = 1
            dp_v = max(1, chips // tp_v)
            strategy = "inference_tp_dp" if dp_v > 1 else "inference_tp"

    # Estimate ring all-reduce overhead per step for TP/FSDP collectives
    bw_bytes_s = max(1e9, (profile.interconnect_bw_gbs or profile.pcie_bw_gbs or 50.0) * 1e9)
    est_bytes = 0.0
    if tp_v > 1:
        # Rough activation all-reduce payload per layer (~8 MB * factor)
        est_bytes += (2.0 * (tp_v - 1) / tp_v) * 8.0 * (1024.0 ** 2)
    if fsdp_v > 1:
        est_bytes += (2.0 * (fsdp_v - 1) / fsdp_v) * (weight_gib * (1024.0 ** 3) / max(1, fsdp_v)) * 0.1
    est_ms = (est_bytes / bw_bytes_s) * 1000.0

    sharding_rules: Tuple[Tuple[str, Tuple[Optional[str], ...]], ...] = (
        ("dense_qkv", (None, "tp")),
        ("dense_o_proj", ("tp", None)),
        ("mlp_gate_up", (None, "tp")),
        ("mlp_down", ("tp", None)),
        ("moe_experts", ("ep", None, "tp")),
        ("kv_cache", ("dp", "tp", None, None, None)),
        ("activations", ("dp", None, None)),
    )
    if fsdp_v > 1:
        sharding_rules = sharding_rules + (("fsdp_params", ("fsdp", None)),)

    return MultiChipMeshPlan(
        hardware_key=profile.key,
        chip_count=chips,
        axis_names=("dp", "fsdp", "ep", "tp"),
        axis_sizes=(dp_v, fsdp_v, ep_v, tp_v),
        dp=dp_v,
        fsdp=fsdp_v,
        ep=ep_v,
        tp=tp_v,
        strategy=strategy,
        total_memory_gib=profile.usable_memory_gib * chips,
        interconnect_bw_gbs=profile.interconnect_bw_gbs or profile.pcie_bw_gbs,
        estimated_collective_ms=est_ms,
        sharding_rules=sharding_rules,
    )


# ---------------------------------------------------------------------------
# Universal Backend Dispatcher
# ---------------------------------------------------------------------------

class BackendDispatcher:
    """Automatic kernel & topology router for TPUs, GPUs, and CPU fallback."""

    def __init__(self, profile: Optional[AcceleratorProfile] = None) -> None:
        self.profile: AcceleratorProfile = profile if profile is not None else detect_hardware()

    def pad_m(self, m: int) -> int:
        """Align batch/token dimension ``M`` to hardware requirements (always >= 8 on TPU)."""
        return self.profile.align_m(m)

    def select_quant_matmul_kernel(
        self,
        scheme: str = "auto",
        m: int = 1,
        *,
        has_hadamard: bool = False,
    ) -> str:
        """Return canonical kernel route ID for the given weight scheme & token count."""
        hw = self.profile
        sc = scheme.strip().lower()

        if hw.kind == "tpu":
            if hw.supports_int4_mxu and (has_hadamard or sc in ("w4a8", "w4_g128", "int4", "auto")):
                return "tpu_w4a8_hadamard_ragged_dot"
            if sc in ("int8", "w8a8", "int8_row") or (sc == "auto" and m >= 256):
                return "tpu_w8a8_mxu"
            if sc in ("bf16", "fp32"):
                return "tpu_bf16_mxu"
            return "tpu_w4a16_xla"

        if hw.kind == "gpu":
            if sc in ("fp8", "fp8_b128"):
                return "gpu_fp8_e4m3" if hw.supports_fp8 else "gpu_w4a16_marlin"
            if sc in ("w4a16", "w4a8", "w4_g128", "int4", "muse_int4_g256", "nvfp4_g16", "mxfp4_g32"):
                return "gpu_w4a16_marlin"
            if sc == "auto":
                if hw.supports_fp8 and m >= 16:
                    return "gpu_fp8_e4m3"
                return "gpu_w4a16_marlin"
            return "gpu_fp16_bf16"

        # CPU fallback
        if sc in ("w4a16", "w4a8", "w4_g128", "int4"):
            return "cpu_w4a16"
        return "cpu_bf16_fp32"

    def select_attention_kernel(self, *, paged: bool = False) -> str:
        """Select optimal attention backend (Pallas RPA v3 on TPU, Flash-SDPA elsewhere)."""
        if self.profile.kind == "tpu":
            return "pallas_rpa_v3"
        return "paged_attention_jax" if paged else "tiled_flash_sdpa"

    def dispatch_quant_matmul(
        self,
        x: jax.Array,
        weight: Any,
        *,
        scheme: str = "auto",
        w_scale: Optional[jax.Array] = None,
        has_hadamard: bool = False,
        ragged_group_sizes: Optional[jax.Array] = None,
        out_dtype: Optional[Any] = None,
    ) -> jax.Array:
        """Execute a quantized or dense matmul via the optimal backend kernel route.

        Supports:
          - ``trill.kernels.quant_matmul.QuantizedLinear`` containers
          - ``W4A16MarlinWeight`` containers
          - Pre-quantized 3D ``[E, K, N]`` ``int4`` expert tensors with ``ragged_group_sizes``
          - Dense 2D ``[N, K]`` floating-point weight tensors (auto-dispatched to W4A8/FP8/W4A16/BF16)
        """
        orig_shape = x.shape
        m = int(x.reshape(-1, orig_shape[-1]).shape[0])
        route = self.select_quant_matmul_kernel(scheme=scheme, m=m, has_hadamard=has_hadamard)
        target_out_dtype = out_dtype if out_dtype is not None else (
            jnp.float16 if self.profile.key == "t4" else jnp.bfloat16
        )

        # Case 1: Pre-existing QuantizedLinear from trill.kernels.quant_matmul
        if hasattr(weight, "scheme") and hasattr(weight, "in_features") and hasattr(weight, "out_features"):
            from trill.kernels.quant_matmul import quant_matmul

            prefer_i8 = self.profile.kind == "tpu" and m >= 256
            return quant_matmul(x, weight, mode="auto", prefer_int8_mxu=prefer_i8).astype(target_out_dtype)

        # Case 2: Marlin W4A16 container
        if isinstance(weight, W4A16MarlinWeight):
            return w4a16_matmul(x, weight, out_dtype=target_out_dtype)

        # Case 3: Expert ragged W4A8 int4 [E, K, N]
        if ragged_group_sizes is not None and weight.ndim == 3:
            x_2d = x.reshape(-1, orig_shape[-1])
            return w4a8_ragged_dot_safe(
                x_2d, weight, ragged_group_sizes, w_scales=w_scale, out_dtype=target_out_dtype
            )

        # Case 4: Dense 2D [N, K] weight matrix routed by selected kernel family
        x_2d = x.reshape(-1, orig_shape[-1])
        m_pad = self.pad_m(x_2d.shape[0]) if self.profile.kind == "tpu" else x_2d.shape[0]
        x_in = jnp.pad(x_2d, ((0, m_pad - x_2d.shape[0]), (0, 0))) if m_pad != x_2d.shape[0] else x_2d

        if route == "tpu_w4a8_hadamard_ragged_dot":
            w_f = weight.astype(jnp.float32)  # [N, K]
            w_kn = jnp.transpose(w_f, (1, 0))
            sw = jnp.maximum(jnp.max(jnp.abs(w_kn), axis=0, keepdims=True) / jnp.float32(7.0), jnp.float32(1e-8))
            wq = jnp.clip(jnp.rint(w_kn / sw), -7.0, 7.0).astype(jnp.int4)
            x_hi, x_lo, xsc = decompose_w4a8_exact(x_in.astype(jnp.float32))
            if jax.default_backend() == "tpu":
                y_hi = jax.lax.dot_general(x_hi, wq, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)
                y_lo = jax.lax.dot_general(x_lo, wq, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)
                out_2d = (16.0 * y_hi.astype(jnp.float32) + y_lo.astype(jnp.float32)) * xsc * sw
            else:
                xi = (16 * x_hi.astype(jnp.int32) + x_lo.astype(jnp.int32)).astype(jnp.float32)
                out_2d = jnp.dot(xi, wq.astype(jnp.float32), preferred_element_type=jnp.float32) * xsc * sw
            return out_2d[: x_2d.shape[0]].astype(target_out_dtype).reshape(*orig_shape[:-1], weight.shape[0])

        if route == "gpu_fp8_e4m3":
            out_2d = fp8_e4m3_matmul(x_in, weight, granularity="tensor", out_dtype=target_out_dtype)
            return out_2d[: x_2d.shape[0]].reshape(*orig_shape[:-1], weight.shape[0])

        if route in ("gpu_w4a16_marlin", "cpu_w4a16") and weight.shape[1] % 8 == 0:
            g = 128 if weight.shape[1] % 128 == 0 else (32 if weight.shape[1] % 32 == 0 else 8)
            packed = w4a16_marlin_pack(weight, group_size=g, symmetric=True)
            out_2d = w4a16_matmul(x_in, packed, out_dtype=target_out_dtype)
            return out_2d[: x_2d.shape[0]].reshape(*orig_shape[:-1], weight.shape[0])

        # Clean BF16/FP16/FP32 reference dot
        compute_dt = jnp.float32 if self.profile.kind == "cpu" else (
            jnp.float16 if self.profile.key == "t4" else jnp.bfloat16
        )
        out_2d = jnp.dot(
            x_in.astype(compute_dt),
            jnp.transpose(weight.astype(compute_dt), (1, 0)),
            preferred_element_type=jnp.float32,
        )
        return out_2d[: x_2d.shape[0]].astype(target_out_dtype).reshape(*orig_shape[:-1], weight.shape[0])

    def dispatch_attention(
        self,
        q: jax.Array,
        k: Optional[jax.Array] = None,
        v: Optional[jax.Array] = None,
        *,
        kv_cache: Optional[jax.Array] = None,
        kv_lens: Optional[jax.Array] = None,
        block_tables: Optional[jax.Array] = None,
        cu_q_lens: Optional[jax.Array] = None,
        distribution: Optional[jax.Array] = None,
        kv_scales: Optional[jax.Array] = None,
        mask: Optional[jax.Array] = None,
        is_causal: bool = False,
        scale: Optional[float] = None,
        softcap: Optional[float] = None,
        sliding_window: Optional[int] = None,
        selected_token_indices: Optional[jax.Array] = None,
        block_q: int = 64,
        block_kv: int = 64,
        mode: Literal["auto", "pallas", "jax"] = "auto",
    ):
        """Route attention to Pallas RPA v3 on TPU (paged) or `tiled_flash_sdpa` (GPU/CPU)."""
        if kv_cache is not None:
            if kv_lens is None or block_tables is None or cu_q_lens is None or distribution is None:
                raise ValueError("Paged attention requires kv_lens, block_tables, cu_q_lens, and distribution.")
            from trill.kernels.paged_attention import ragged_paged_attention

            eff_mode: Literal["auto", "pallas", "jax"] = mode
            if eff_mode == "auto":
                eff_mode = "auto" if self.profile.kind == "tpu" else "jax"
            return ragged_paged_attention(
                q=q,
                kv_cache=kv_cache,
                kv_lens=kv_lens,
                block_tables=block_tables,
                cu_q_lens=cu_q_lens,
                distribution=distribution,
                k=k,
                v=v,
                kv_scales=kv_scales,
                scale=scale,
                softcap=softcap,
                sliding_window=sliding_window,
                selected_token_indices=selected_token_indices,
                mode=eff_mode,
            )

        if k is None or v is None:
            raise ValueError("Unpaged attention requires explicit `k` and `v` tensors.")
        return tiled_flash_sdpa(
            q,
            k,
            v,
            mask=mask,
            is_causal=is_causal,
            scale=scale,
            softcap=softcap,
            sliding_window=sliding_window,
            block_q=block_q,
            block_kv=block_kv,
        )

    def plan(self, workload: WorkloadSpec) -> ExecutionPlan:
        """Compile a roofline execution plan targeting ``self.profile``."""
        return compile_execution_plan(workload, profile=self.profile)

    def mesh_plan(self, **kwargs: Any) -> MultiChipMeshPlan:
        """Generate a multi-chip TP/EP/FSDP/DP sharding plan targeting ``self.profile``."""
        return build_multichip_mesh_plan(self.profile, **kwargs)


__all__ = [
    "BackendDispatcher",
    "MultiChipMeshPlan",
    "build_multichip_mesh_plan",
    "decompose_w4a8_exact",
    "w4a8_ragged_dot_safe",
]
