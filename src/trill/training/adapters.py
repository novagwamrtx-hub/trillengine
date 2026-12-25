"""Parameter-efficient & quantized adapters for TrillEngine training.

Supports:
  - LoRA      (scale = alpha / r)
  - rsLoRA    (scale = alpha / sqrt(r))
  - DoRA      (Weight-Decomposed Low-Rank Adaptation: m * (W' / ||W'||_row))
  - LoRA+     (per-matrix A/B learning-rate multiplier)
  - QLoRA     (frozen INT4 base with TPU v6e-1 [-119, +119] guard + optional Walsh-Hadamard!)
  - MoE-LoRA  (per-expert stacked low-rank adapters + optional norm/router unfreezing)

Includes mathematically exact ``merge_adapters()``, ``unmerge_adapters()``, and
PEFT/SafeTensors adapter save/load so trained adapters hot-load into TrillEngine serving!
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.training.config import INT4_ACT_MAX, LoRAConfig, align_m_sublane
from trill.training.model import TrainableLMConfig, forward_lm


# ---------------------------------------------------------------------------
# Walsh-Hadamard Rotation & TPU v6e-1 Safe INT4 QLoRA Quantization
# ---------------------------------------------------------------------------

def make_hadamard_matrix(n: int) -> np.ndarray:
    """Normalized symmetric Sylvester Walsh-Hadamard matrix (``H @ H.T == I``)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


def _is_power_of_two(n: int) -> bool:
    return n >= 2 and (n & (n - 1)) == 0


class QuantizedBaseWeight(NamedTuple):
    """Frozen INT4 quantized base weight (pure jax.Array leaves, zero Python bools!).

    Stores symmetric ``[-119, +119]`` decomposed INT4 halves (TPU v6e-1 overflow-safe!)
    plus optional Walsh-Hadamard rotation indicator via ``has_hadamard`` scalar array.
    """

    q_hi: jax.Array        # int8/int4 values in [-7, +7]
    q_lo: jax.Array        # int8/int4 values in [-8, +7]
    scale: jax.Array       # float32 [out, num_groups, 1]
    hadamard: Optional[jax.Array]  # float32 [K, K] or None


def quantize_weight_qlora(
    w: jax.Array,
    *,
    group_size: int = 128,
    use_hadamard: bool = True,
) -> QuantizedBaseWeight:
    """Quantize dense weight ``[N, K]`` with TPU v6e-1 ``[-119, +119]`` guard.

    NOTE: Uses ``INT4_ACT_MAX = 119`` (NEVER 120!) so ``floor_divide(xi + 8, 16)``
    stays strictly inside ``[-7, +7]`` and ``xi - 16 * x_hi`` stays in ``[-8, +7]``.
    """
    wf = w.astype(jnp.float32)
    n, k = wf.shape
    h_mat: Optional[jax.Array] = None
    if use_hadamard and _is_power_of_two(k) and k <= 2048:
        h_mat = jnp.asarray(make_hadamard_matrix(k), dtype=jnp.float32)
        wf = wf @ h_mat

    g = min(group_size, k)
    pad = (g - (k % g)) % g
    if pad:
        wf_g = jnp.pad(wf, ((0, 0), (0, pad)))
    else:
        wf_g = wf
    k_pad = wf_g.shape[1]
    blocks = wf_g.reshape(n, k_pad // g, g)
    amax = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
    scale = jnp.maximum(amax / jnp.float32(INT4_ACT_MAX), jnp.float32(1e-8))
    xi = jnp.clip(jnp.rint(blocks / scale), -float(INT4_ACT_MAX), float(INT4_ACT_MAX)).astype(jnp.int32)
    q_hi = jnp.floor_divide(xi + 8, 16).astype(jnp.int8)   # strictly [-7, +7]
    q_lo = (xi - 16 * q_hi.astype(jnp.int32)).astype(jnp.int8)  # strictly [-8, +7]
    return QuantizedBaseWeight(q_hi=q_hi, q_lo=q_lo, scale=scale, hadamard=h_mat)


def dequantize_weight_qlora(qb: QuantizedBaseWeight, out_features: int, in_features: int) -> jax.Array:
    """Reconstruct FP32 ``[N, K]`` weight from ``QuantizedBaseWeight``."""
    xi = 16.0 * qb.q_hi.astype(jnp.float32) + qb.q_lo.astype(jnp.float32)
    w = (xi * qb.scale).reshape(out_features, -1)[:, :in_features]
    if qb.hadamard is not None:
        w = w @ qb.hadamard.T
    return w


def is_quantized_base(w: Any) -> bool:
    return isinstance(w, QuantizedBaseWeight)


def materialize_base_weight(w: Any, target_shape: Optional[Tuple[int, int]] = None) -> jax.Array:
    if isinstance(w, QuantizedBaseWeight):
        n = w.q_hi.shape[0]
        k = w.hadamard.shape[0] if w.hadamard is not None else (target_shape[1] if target_shape else w.q_hi.shape[1] * w.q_hi.shape[2])
        return dequantize_weight_qlora(w, n, k)
    return w


# ---------------------------------------------------------------------------
# Adapter Attachment & Forward Helpers
# ---------------------------------------------------------------------------

def _init_lora_ab(
    key: jax.Array,
    out_features: int,
    in_features: int,
    rank: int,
    dtype: jnp.dtype,
    leading_experts: Optional[int] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Kaiming-uniform A, zero-initialized B (exact identity delta at step 0!)."""
    bound = 1.0 / math.sqrt(float(in_features))
    if leading_experts is not None:
        a = jax.random.uniform(key, (leading_experts, rank, in_features), minval=-bound, maxval=bound, dtype=jnp.float32).astype(dtype)
        b = jnp.zeros((leading_experts, out_features, rank), dtype=dtype)
    else:
        a = jax.random.uniform(key, (rank, in_features), minval=-bound, maxval=bound, dtype=jnp.float32).astype(dtype)
        b = jnp.zeros((out_features, rank), dtype=dtype)
    return a, b


def attach_adapters(
    base_params: Dict[str, Any],
    lm_cfg: TrainableLMConfig,
    lora_cfg: LoRAConfig,
    key: jax.Array,
    *,
    adapter_dtype: jnp.dtype = jnp.float32,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Freeze base weights (optionally INT4-quantizing for QLoRA) and initialize adapters.

    Returns ``(frozen_base, trainable_adapters)``.
    """
    frozen = copy.deepcopy(base_params)
    adapters: Dict[str, Any] = {"layers": []}
    targets = set(lora_cfg.target_modules)
    is_qlora = lora_cfg.qlora_bits == 4
    keys = jax.random.split(key, max(1, lm_cfg.num_hidden_layers * 12))
    ki = 0

    for i, layer in enumerate(frozen["layers"]):
        layer_adp: Dict[str, Any] = {}
        # Dense attention & FFN projections
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            if name not in layer or name not in targets:
                continue
            w = layer[name]
            out_f, in_f = w.shape
            if is_qlora:
                qb = quantize_weight_qlora(w, group_size=lora_cfg.qlora_group_size, use_hadamard=lora_cfg.qlora_hadamard)
                layer[name] = qb
                w_ref = dequantize_weight_qlora(qb, out_f, in_f)
            else:
                w_ref = w.astype(jnp.float32)

            a, b = _init_lora_ab(keys[ki], out_f, in_f, lora_cfg.rank, adapter_dtype)
            ki += 1
            entry: Dict[str, jax.Array] = {"lora_A": a, "lora_B": b}
            if lora_cfg.use_dora:
                # Per-output-row L2 magnitude vector initialized to ||W_0||_row
                m_vec = jnp.linalg.norm(w_ref, axis=1).astype(adapter_dtype)
                entry["lora_magnitude_vector"] = jnp.maximum(m_vec, jnp.float32(1e-8))
            layer_adp[name] = entry

        # Optional MoE per-expert adapters
        if lm_cfg.use_moe and lora_cfg.moe_lora:
            for exp_name in ("expert_gate_proj", "expert_up_proj", "expert_down_proj"):
                if exp_name not in layer:
                    continue
                w = layer[exp_name]  # [E, out, in]
                e, out_f, in_f = w.shape
                a, b = _init_lora_ab(keys[ki], out_f, in_f, lora_cfg.rank, adapter_dtype, leading_experts=e)
                ki += 1
                layer_adp[exp_name] = {"lora_A": a, "lora_B": b}

        # Optional unfrozen norms / router
        if lora_cfg.unfreeze_norms:
            layer_adp["attn_norm"] = layer["attn_norm"].astype(adapter_dtype)
            layer_adp["ffn_norm"] = layer["ffn_norm"].astype(adapter_dtype)
        if lora_cfg.unfreeze_router and "router" in layer:
            layer_adp["router"] = layer["router"].astype(adapter_dtype)

        adapters["layers"].append(layer_adp)

    if lora_cfg.unfreeze_norms:
        adapters["norm"] = frozen["norm"].astype(adapter_dtype)

    return frozen, adapters


def _effective_weight(
    w_base: Any,
    entry: Dict[str, jax.Array],
    scaling: float,
    use_dora: bool,
    out_features: int,
    in_features: int,
) -> jax.Array:
    w0 = dequantize_weight_qlora(w_base, out_features, in_features) if is_quantized_base(w_base) else w_base.astype(jnp.float32)
    delta = jnp.float32(scaling) * jnp.matmul(entry["lora_B"].astype(jnp.float32), entry["lora_A"].astype(jnp.float32))
    w_prime = w0 + delta
    if use_dora and "lora_magnitude_vector" in entry:
        row_norm = jnp.linalg.norm(w_prime, axis=1, keepdims=True)
        mag = entry["lora_magnitude_vector"].astype(jnp.float32)[:, None]
        w_eff = mag * (w_prime / jnp.maximum(row_norm, jnp.float32(1e-8)))
        return w_eff
    return w_prime


def apply_adapter_linear(
    x: jax.Array,
    w_base: Any,
    entry: Optional[Dict[str, jax.Array]],
    lora_cfg: LoRAConfig,
) -> jax.Array:
    """Apply linear projection with optional LoRA/rsLoRA/DoRA/QLoRA adapter."""
    if is_quantized_base(w_base):
        out_f = w_base.q_hi.shape[0]
        in_f = x.shape[-1]
        w0 = dequantize_weight_qlora(w_base, out_f, in_f)
    else:
        out_f, in_f = w_base.shape
        w0 = w_base.astype(jnp.float32)

    if entry is None:
        return jnp.matmul(x.astype(jnp.float32), w0.T).astype(x.dtype)

    if lora_cfg.use_dora and "lora_magnitude_vector" in entry:
        w_eff = _effective_weight(w_base, entry, lora_cfg.scaling, True, out_f, in_f)
        return jnp.matmul(x.astype(jnp.float32), w_eff.T).astype(x.dtype)

    # Fast decoupled LoRA path: x @ W0.T + scale * ((x @ A.T) @ B.T)
    base_y = jnp.matmul(x.astype(jnp.float32), w0.T)
    a = entry["lora_A"].astype(jnp.float32)
    b = entry["lora_B"].astype(jnp.float32)
    delta_y = jnp.matmul(jnp.matmul(x.astype(jnp.float32), a.T), b.T) * jnp.float32(lora_cfg.scaling)
    return (base_y + delta_y).astype(x.dtype)


def _apply_moe_adapter(
    x: jax.Array,
    w_base: jax.Array,
    entry: Optional[Dict[str, jax.Array]],
    scaling: float,
    per_expert_x: bool = False,
) -> jax.Array:
    if per_expert_x:
        y = jnp.einsum("nem,ehm->neh", x.astype(jnp.float32), w_base.astype(jnp.float32))
        if entry is not None:
            a = entry["lora_A"].astype(jnp.float32)  # [E, r, MI]
            b = entry["lora_B"].astype(jnp.float32)  # [E, H, r]
            xa = jnp.einsum("nem,erm->ner", x.astype(jnp.float32), a)
            y = y + jnp.einsum("ner,ehr->neh", xa, b) * jnp.float32(scaling)
        return y.astype(x.dtype)
    else:
        y = jnp.einsum("nh,emh->nem", x.astype(jnp.float32), w_base.astype(jnp.float32))
        if entry is not None:
            a = entry["lora_A"].astype(jnp.float32)  # [E, r, H]
            b = entry["lora_B"].astype(jnp.float32)  # [E, MI, r]
            xa = jnp.einsum("nh,erh->ner", x.astype(jnp.float32), a)
            y = y + jnp.einsum("ner,emr->nem", xa, b) * jnp.float32(scaling)
        return y.astype(x.dtype)


def forward_with_adapters(
    frozen_base: Dict[str, Any],
    trainable_adapters: Dict[str, Any],
    input_ids: jax.Array,
    lm_cfg: TrainableLMConfig,
    lora_cfg: LoRAConfig,
    **kwargs: Any,
) -> jax.Array | Tuple[jax.Array, Dict[str, Any]]:
    """Run ``TrainableLM`` forward pass injecting trainable LoRA/DoRA/QLoRA/MoE-LoRA adapters."""
    # Swap in unfrozen norms/router without mutating frozen_base
    working_params: Dict[str, Any] = dict(frozen_base)
    if "norm" in trainable_adapters:
        working_params["norm"] = trainable_adapters["norm"]

    layers_out = []
    for i, base_layer in enumerate(frozen_base["layers"]):
        adp_layer = trainable_adapters["layers"][i]
        lyr = dict(base_layer)
        for k_unfrozen in ("attn_norm", "ffn_norm", "router"):
            if k_unfrozen in adp_layer:
                lyr[k_unfrozen] = adp_layer[k_unfrozen]
        layers_out.append(lyr)
    working_params["layers"] = layers_out

    def _lin(x: jax.Array, w: Any, name: str, adp_layer: Optional[Dict[str, Any]]) -> jax.Array:
        entry = adp_layer.get(name) if adp_layer is not None else None
        return apply_adapter_linear(x, w, entry, lora_cfg)

    def _moe_lin(
        x: jax.Array,
        w: jax.Array,
        name: str,
        adp_layer: Optional[Dict[str, Any]],
        per_expert_x: bool = False,
    ) -> jax.Array:
        entry = adp_layer.get(name) if adp_layer is not None else None
        return _apply_moe_adapter(x, w, entry, lora_cfg.scaling, per_expert_x=per_expert_x)

    return forward_lm(
        working_params,
        input_ids,
        lm_cfg,
        layer_linear_fn=_lin,
        layer_moe_adapter_fn=_moe_lin if (lm_cfg.use_moe and lora_cfg.moe_lora) else None,
        adapter_layers=trainable_adapters["layers"],
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Exact Merge & Unmerge
# ---------------------------------------------------------------------------

def merge_adapters(
    frozen_base: Dict[str, Any],
    trainable_adapters: Dict[str, Any],
    lora_cfg: LoRAConfig,
) -> Dict[str, Any]:
    """Merge trainable adapters into base weights (exact for LoRA/rsLoRA/DoRA/QLoRA/MoE-LoRA)."""
    merged = copy.deepcopy(frozen_base)
    scaling = lora_cfg.scaling
    if "norm" in trainable_adapters:
        merged["norm"] = trainable_adapters["norm"].astype(merged["norm"].dtype)

    for i, layer in enumerate(merged["layers"]):
        adp_layer = trainable_adapters["layers"][i]
        for k_unfrozen in ("attn_norm", "ffn_norm", "router"):
            if k_unfrozen in adp_layer:
                layer[k_unfrozen] = adp_layer[k_unfrozen].astype(layer[k_unfrozen].dtype)

        for name, entry in adp_layer.items():
            if not isinstance(entry, dict) or "lora_A" not in entry:
                continue
            w_base = layer[name]
            if name.startswith("expert_"):
                a = entry["lora_A"].astype(jnp.float32)  # [E, r, in]
                b = entry["lora_B"].astype(jnp.float32)  # [E, out, r]
                delta = jnp.float32(scaling) * jnp.einsum("eor,eri->eoi", b, a)
                layer[name] = (w_base.astype(jnp.float32) + delta).astype(w_base.dtype)
            else:
                if is_quantized_base(w_base):
                    out_f = w_base.q_hi.shape[0]
                    in_f = entry["lora_A"].shape[1]
                    orig_dtype = jnp.float32
                else:
                    out_f, in_f = w_base.shape
                    orig_dtype = w_base.dtype
                w_eff = _effective_weight(w_base, entry, scaling, lora_cfg.use_dora, out_f, in_f)
                layer[name] = w_eff.astype(orig_dtype)
    return merged


def unmerge_adapters(
    merged_params: Dict[str, Any],
    trainable_adapters: Dict[str, Any],
    lora_cfg: LoRAConfig,
) -> Dict[str, Any]:
    """Invert adapter merge to recover original base weights ``W_0`` (exact for LoRA/rsLoRA/MoE-LoRA)."""
    base = copy.deepcopy(merged_params)
    scaling = lora_cfg.scaling
    for i, layer in enumerate(base["layers"]):
        adp_layer = trainable_adapters["layers"][i]
        for name, entry in adp_layer.items():
            if not isinstance(entry, dict) or "lora_A" not in entry:
                continue
            w_m = layer[name]
            if name.startswith("expert_"):
                a = entry["lora_A"].astype(jnp.float32)
                b = entry["lora_B"].astype(jnp.float32)
                delta = jnp.float32(scaling) * jnp.einsum("eor,eri->eoi", b, a)
                layer[name] = (w_m.astype(jnp.float32) - delta).astype(w_m.dtype)
            else:
                delta = jnp.float32(scaling) * jnp.matmul(
                    entry["lora_B"].astype(jnp.float32), entry["lora_A"].astype(jnp.float32)
                )
                if lora_cfg.use_dora and "lora_magnitude_vector" in entry:
                    raise ValueError(
                        "Exact unmerge of DoRA without stored original row norms is lossy; "
                        "keep frozen_base reference or merge onto a copy."
                    )
                layer[name] = (w_m.astype(jnp.float32) - delta).astype(w_m.dtype)
    return base


# ---------------------------------------------------------------------------
# LoRA+ Per-Matrix LR Multipliers
# ---------------------------------------------------------------------------

def build_adapter_lr_multipliers(trainable_adapters: Dict[str, Any], lora_cfg: LoRAConfig) -> Dict[str, Any]:
    """Return LR multiplier PyTree matching ``trainable_adapters`` (``lora_B`` gets ``loraplus_lr_ratio``)."""
    ratio = float(lora_cfg.loraplus_lr_ratio)

    def _mult(path, _x):
        path_str = "/".join(str(p) for p in path)
        if "lora_B" in path_str:
            return ratio
        return 1.0

    return jax.tree_util.tree_map_with_path(_mult, trainable_adapters)


# ---------------------------------------------------------------------------
# PEFT-Compatible SafeTensors Save / Load
# ---------------------------------------------------------------------------

def save_adapter_safetensors(
    output_dir: str | Path,
    trainable_adapters: Dict[str, Any],
    lora_cfg: LoRAConfig,
    *,
    meta: Optional[dict[str, Any]] = None,
) -> Path:
    """Save trainable adapters as PEFT-compatible ``adapter_model.safetensors`` + ``adapter_config.json``."""
    from safetensors.numpy import save_file

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, np.ndarray] = {}
    for i, adp_layer in enumerate(trainable_adapters["layers"]):
        for name, val in adp_layer.items():
            prefix = f"model.layers.{i}.{name}"
            if isinstance(val, dict):
                for sub_k, arr in val.items():
                    tensors[f"{prefix}.{sub_k}.weight"] = np.asarray(arr)
            else:
                tensors[f"{prefix}.weight"] = np.asarray(val)
    if "norm" in trainable_adapters:
        tensors["model.norm.weight"] = np.asarray(trainable_adapters["norm"])

    weights_path = out / "adapter_model.safetensors"
    save_file(tensors, str(weights_path))

    cfg_payload = lora_cfg.to_peft_dict()
    if meta:
        cfg_payload["trill_meta"] = meta
    (out / "adapter_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    return out


def load_adapter_safetensors(adapter_dir: str | Path) -> Tuple[Dict[str, Any], LoRAConfig, dict[str, Any]]:
    """Load PEFT-compatible ``adapter_model.safetensors`` + ``adapter_config.json``."""
    from safetensors.numpy import load_file

    adp_path = Path(adapter_dir)
    cfg_raw = json.loads((adp_path / "adapter_config.json").read_text(encoding="utf-8"))
    lora_cfg = LoRAConfig.from_dict(cfg_raw)
    tensors = load_file(str(adp_path / "adapter_model.safetensors"))

    layer_map: Dict[int, Dict[str, Any]] = {}
    top_norm: Optional[jax.Array] = None
    for k, arr in tensors.items():
        if k == "model.norm.weight":
            top_norm = jnp.asarray(arr)
            continue
        if not k.startswith("model.layers."):
            continue
        parts = k.split(".")
        idx = int(parts[2])
        mod_name = parts[3]
        layer_map.setdefault(idx, {})
        if len(parts) == 6 and parts[5] == "weight":
            sub_k = parts[4]
            layer_map[idx].setdefault(mod_name, {})[sub_k] = jnp.asarray(arr)
        elif len(parts) == 5 and parts[4] == "weight":
            layer_map[idx][mod_name] = jnp.asarray(arr)

    n_layers = (max(layer_map.keys()) + 1) if layer_map else 0
    adapters: Dict[str, Any] = {"layers": [layer_map.get(i, {}) for i in range(n_layers)]}
    if top_norm is not None:
        adapters["norm"] = top_norm
    return adapters, lora_cfg, cfg_raw.get("trill_meta", {})


def adapter_param_count(trainable_adapters: Dict[str, Any]) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(trainable_adapters) if hasattr(x, "size")))
