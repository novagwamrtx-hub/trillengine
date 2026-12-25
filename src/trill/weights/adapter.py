"""Real HF Checkpoint -> TrillModel PyTree Adapter, Tokenizer Loader, & `.trill` Converter.

Bridges ``trill.weights.loader.LoadedCheckpoint`` (real safetensors names verified
against ``docs/research/configs/*/_tensor_headers.json``) directly to the exact
weight PyTrees consumed by:
  - ``MuseGlimmerModel`` (+ ``DFlash2Config`` assistant drafter)
  - ``Qwen4Model`` (+ ``PLEHostTable`` + stacked quantized experts + 1L HF MTP)
  - ``Mistral5Model`` (+ ``TieredExpertManager`` MXFP4 ``(w1, w2)`` + 1L MTP-3)
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from trill.weights.loader import (
    LoadedCheckpoint,
    _should_quantize_dense,
    _uses_megatron_sublayer_naming,
    is_vision_key,
    load_hf_checkpoint,
    load_trill_checkpoint,
    parse_mistral5_hybrid_pattern,
    save_trill_checkpoint,
)
from trill.weights.quantizer import (
    QuantizedLinear,
    dequant_mxfp4_e8m0,
    f32_to_bf16_u16,
    quantize_int8_row,
    quantize_w2_g128,
    quantize_w4_g128,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Safetensors raw dtype -> JAX dtype conversion
# ---------------------------------------------------------------------------

def _to_jax_array(arr: Any, st_dtype: Optional[str] = None, *, force_f32: bool = False):
    import jax
    import jax.numpy as jnp

    if isinstance(arr, jax.Array):
        return arr.astype(jnp.float32) if force_f32 else arr
    np_arr = np.asarray(arr)
    if st_dtype == "BF16" and np_arr.dtype == np.uint16:
        j = jax.lax.bitcast_convert_type(jnp.asarray(np_arr), jnp.bfloat16)
        return j.astype(jnp.float32) if force_f32 else j
    if st_dtype == "F8_E4M3" and np_arr.dtype == np.uint8:
        j = jax.lax.bitcast_convert_type(jnp.asarray(np_arr), jnp.float8_e4m3fn)
        return j.astype(jnp.float32) if force_f32 else j
    if st_dtype == "F8_E5M2" and np_arr.dtype == np.uint8:
        j = jax.lax.bitcast_convert_type(jnp.asarray(np_arr), jnp.float8_e5m2)
        return j.astype(jnp.float32) if force_f32 else j
    j = jnp.asarray(np_arr)
    return j.astype(jnp.float32) if force_f32 else j


def _convert_weight(
    val: Any,
    key: str,
    st_dtypes: Dict[str, str],
    *,
    to_jax: bool = True,
    force_f32: bool = False,
    squeeze_dim1: bool = False,
    repack_muse_to_w4: bool = False,
) -> Any:
    """Convert raw NumPy array or ``QuantizedLinear`` from ``LoadedCheckpoint``."""
    if isinstance(val, QuantizedLinear):
        if not to_jax:
            return val
        import jax
        import jax.numpy as jnp

        if repack_muse_to_w4 and val.scheme == "muse_int4_g256":
            from trill.kernels.quant_matmul import from_muse_int4

            return from_muse_int4(
                jnp.asarray(val.weight),
                jnp.asarray(val.scale, dtype=jnp.float16),
                jnp.asarray(val.offset, dtype=jnp.float16),
                repack_to_w4=True,
            )

        sc_dt = st_dtypes.get(f"{key}::__scale__")
        if val.scheme == "nvfp4_g16" and sc_dt is None:
            sc_dt = "F8_E4M3"
        if val.scheme == "fp8_b128":
            w_j = _to_jax_array(val.weight, "F8_E4M3")
        else:
            w_j = _to_jax_array(val.weight, st_dtypes.get(key))
        sc_j = _to_jax_array(val.scale, sc_dt) if val.scale is not None else None
        off_j = _to_jax_array(val.offset) if val.offset is not None else None
        gsc_j = (
            _to_jax_array(val.global_scale, force_f32=True).reshape(())
            if val.global_scale is not None
            else None
        )
        ql = QuantizedLinear(
            scheme=val.scheme,
            weight=w_j,
            scale=sc_j,
            offset=off_j,
            global_scale=gsc_j,
            out_features=val.out_features,
            in_features=val.in_features,
            group_size=val.group_size,
        )
        # On TPU v6e-1, convert packed 4-bit linear weights to native jnp.int4 [K, N]
        # (same 0.5 B/param HBM, 28x faster than runtime uint8/uint32 XLA bit-unpack!).
        if (
            repack_muse_to_w4 is False
            and jax.default_backend() == "tpu"
            and ql.scheme in ("muse_int4_g256", "w4_g128")
            and not key.endswith("embed_tokens.weight")
        ):
            from trill.kernels.quant_matmul import to_native_int4

            ql = to_native_int4(ql)
        return ql

    arr = val
    if squeeze_dim1 and hasattr(arr, "ndim") and arr.ndim == 3 and arr.shape[1] == 1:
        arr = np.squeeze(np.asarray(arr), axis=1)
    if not to_jax:
        if force_f32 and st_dtypes.get(key) == "BF16" and np.asarray(arr).dtype == np.uint16:
            return (np.asarray(arr).astype(np.uint32) << 16).view(np.float32)
        return np.asarray(arr, dtype=np.float32) if force_f32 else arr
    return _to_jax_array(arr, st_dtypes.get(key), force_f32=force_f32)


def _strip_prefix(d: Dict[str, Any], prefixes: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p) :]
                break
        out[nk] = v
    return out


_is_vision_key = is_vision_key


def _stack_expert_entries(
    entries: List[Any],
    keys: List[str],
    st_dtypes: Dict[str, str],
    *,
    to_jax: bool,
) -> Any:
    """Stack per-expert arrays or ``QuantizedLinear`` objects along leading axis ``E``."""
    first = entries[0]
    if isinstance(first, QuantizedLinear):
        w_list = [np.asarray(e.weight) for e in entries]
        w_stack = np.stack(w_list, axis=0)
        sc_stack = (
            np.stack([np.asarray(e.scale) for e in entries], axis=0)
            if first.scale is not None
            else None
        )
        off_stack = (
            np.stack([np.asarray(e.offset) for e in entries], axis=0)
            if first.offset is not None
            else None
        )
        gsc_stack = (
            np.stack([np.asarray(e.global_scale) for e in entries], axis=0)
            if first.global_scale is not None
            else None
        )
        if to_jax:
            import jax
            import jax.numpy as jnp

            w_dt = "F8_E4M3" if first.scheme == "fp8_b128" else None
            w_j = _to_jax_array(w_stack, w_dt)
            sc_j = (
                _to_jax_array(sc_stack, "F8_E4M3" if first.scheme == "nvfp4_g16" else None)
                if sc_stack is not None
                else None
            )
            off_j = jnp.asarray(off_stack) if off_stack is not None else None
            gsc_j = jnp.asarray(gsc_stack, dtype=jnp.float32) if gsc_stack is not None else None
            if jax.default_backend() == "tpu" and first.scheme == "w4_g128" and w_j.dtype == jnp.uint32:
                from trill.kernels.quant_matmul import _unpack_u32_k

                # Unpack [E, K/8, N] uint32 -> [E, K, N] native jnp.int4 (exact same HBM, 28x faster!).
                w_j = jax.vmap(lambda x: (_unpack_u32_k(x, bits=4).astype(jnp.int8) - jnp.int8(8)).astype(jnp.int4))(w_j)
            return QuantizedLinear(
                scheme=first.scheme,
                weight=w_j,
                scale=sc_j,
                offset=off_j,
                global_scale=gsc_j,
                out_features=first.out_features,
                in_features=first.in_features,
                group_size=first.group_size,
            )
        return QuantizedLinear(
            scheme=first.scheme,
            weight=w_stack,
            scale=sc_stack,
            offset=off_stack,
            global_scale=gsc_stack,
            out_features=first.out_features,
            in_features=first.in_features,
            group_size=first.group_size,
        )

    stacked = np.stack([np.asarray(e) for e in entries], axis=0)
    if not to_jax:
        return stacked
    return _to_jax_array(stacked, st_dtypes.get(keys[0]))


# ---------------------------------------------------------------------------
# Architecture-Specific Model + Params Builders
# ---------------------------------------------------------------------------

def _build_muse_glimmer(
    ckpt: LoadedCheckpoint,
    *,
    config_overrides: Optional[Dict[str, Any]] = None,
    to_jax: bool = True,
    kernel_mode: Literal["auto", "pallas", "jax"] = "auto",
    repack_muse_to_w4: bool = False,
    consume_ckpt: bool = False,
):
    from trill.models.muse_glimmer import DFlash2Config, MuseGlimmerConfig, MuseGlimmerModel

    raw_cfg = ckpt.config
    tc = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    st_dtypes = ckpt.metadata.get("st_dtypes", {})
    drafter_st_dtypes = ckpt.metadata.get("drafter_st_dtypes", st_dtypes)
    tensors = {
        k: v
        for k, v in ckpt.tensors.items()
        if not _is_vision_key(k) and not k.endswith(".input_scale")
    }
    if consume_ckpt:
        ckpt.tensors.clear()

    def _get(name: str, *, force_f32: bool = False, allow_repack: bool = True) -> Any:
        for cand in (name, f"model.language_model.{name}", f"model.{name}"):
            if cand in tensors:
                val = tensors.pop(cand) if consume_ckpt else tensors[cand]
                return _convert_weight(
                    val,
                    cand,
                    st_dtypes,
                    to_jax=to_jax,
                    force_f32=force_f32,
                    repack_muse_to_w4=repack_muse_to_w4 and allow_repack,
                )
        raise KeyError(f"Missing Muse Glimmer tensor: {name}")

    # Infer layer count from checkpoint if config omits it.
    layer_indices = sorted(
        {
            int(m.group(1))
            for k in tensors
            if (m := re.search(r"layers\.(\d+)\.", k))
        }
    )
    n_layers = int(tc.get("num_hidden_layers", (max(layer_indices) + 1) if layer_indices else 52))
    eos_raw = tc.get("eos_token_id", (200001, 200008))
    eos_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else (int(eos_raw),)
    layer_types_raw = tc.get("layer_types")
    layer_types = tuple(layer_types_raw) if layer_types_raw else ()
    layer_rope_raw = tc.get("layer_rope_theta")
    layer_rope = tuple(float(x) for x in layer_rope_raw) if layer_rope_raw else ()
    rope_params = tc.get("rope_parameters", {}) if isinstance(tc.get("rope_parameters"), dict) else {}

    # Optional DFlash-2 drafter config + weights
    dflash_cfg = None
    dflash_params = None
    dw = ckpt.drafter_weights
    if dw:
        d_cfg_raw = raw_cfg.get("_drafter_config", {})
        df_sub = d_cfg_raw.get("dflash_config", {}) if isinstance(d_cfg_raw, dict) else {}
        df_layers_idx = sorted(
            {int(m.group(1)) for k in dw if (m := re.search(r"layers\.(\d+)\.", k))}
        )
        n_df_layers = int(d_cfg_raw.get("num_hidden_layers", (max(df_layers_idx) + 1) if df_layers_idx else 5))
        tids_raw = df_sub.get("target_layer_ids")
        if tids_raw is None:
            tids_raw = tuple(sorted({min(1, n_layers - 1), n_layers - 1}))
        dflash_cfg = DFlash2Config(
            num_hidden_layers=n_df_layers,
            hidden_size=int(d_cfg_raw.get("hidden_size", tc.get("hidden_size", 6656))),
            intermediate_size=int(d_cfg_raw.get("intermediate_size", tc.get("intermediate_size", 19968))),
            num_attention_heads=int(d_cfg_raw.get("num_attention_heads", tc.get("num_attention_heads", 32))),
            num_key_value_heads=int(d_cfg_raw.get("num_key_value_heads", 8)),
            head_dim=int(d_cfg_raw.get("head_dim", tc.get("head_dim", 128))),
            rms_norm_eps=float(d_cfg_raw.get("rms_norm_eps", tc.get("rms_norm_eps", 1e-5))),
            rope_theta=float(
                (d_cfg_raw.get("rope_parameters") or {}).get("rope_theta", rope_params.get("rope_theta", 500_000.0))
            ),
            sliding_window=int(d_cfg_raw.get("sliding_window", tc.get("sliding_window", 2048))),
            block_size=int(df_sub.get("block_size", 16)),
            mask_token_id=int(df_sub.get("mask_token_id", 201818)),
            target_layer_ids=tuple(int(x) for x in tids_raw),
            conv_kernel_size=int(df_sub.get("conv_kernel_size", 2)),
            conv_group_size=int(df_sub.get("conv_group_size", 16)),
            selector_rank=int(df_sub.get("selector_rank", 256)),
            selector_top_k=int(df_sub.get("selector_top_k", 16)),
        )

        def _dget(name: str, *, optional: bool = False) -> Any:
            for cand in (name, f"dflash.{name}", f"model.{name}"):
                if cand in dw:
                    val = dw.pop(cand) if consume_ckpt else dw[cand]
                    return _convert_weight(
                        val, cand, drafter_st_dtypes, to_jax=to_jax, repack_muse_to_w4=repack_muse_to_w4
                    )
            if optional:
                return None
            raise KeyError(f"Missing DFlash-2 tensor: {name}")

        df_w_layers = []
        for j in range(n_df_layers):
            p = f"layers.{j}"
            lw_d: Dict[str, Any] = {
                "input_layernorm": _dget(f"{p}.input_layernorm.weight"),
                "q_proj": _dget(f"{p}.self_attn.q_proj.weight"),
                "k_proj": _dget(f"{p}.self_attn.k_proj.weight"),
                "v_proj": _dget(f"{p}.self_attn.v_proj.weight"),
                "q_norm": _dget(f"{p}.self_attn.q_norm.weight"),
                "k_norm": _dget(f"{p}.self_attn.k_norm.weight"),
                "o_proj": _dget(f"{p}.self_attn.o_proj.weight"),
                "post_attention_layernorm": _dget(f"{p}.post_attention_layernorm.weight"),
                "gate_proj": _dget(f"{p}.mlp.gate_proj.weight"),
                "up_proj": _dget(f"{p}.mlp.up_proj.weight"),
                "down_proj": _dget(f"{p}.mlp.down_proj.weight"),
            }
            for k_dst, k_src in (
                ("attention_conv_base", f"{p}.attention_conv.base_kernel"),
                ("attention_conv_proj", f"{p}.attention_conv.kernel_projection.weight"),
                ("mlp_conv_base", f"{p}.mlp_conv.base_kernel"),
                ("mlp_conv_proj", f"{p}.mlp_conv.kernel_projection.weight"),
            ):
                v_opt = _dget(k_src, optional=True)
                if v_opt is not None:
                    lw_d[k_dst] = v_opt
            df_w_layers.append(lw_d)
        dflash_params = {
            "fc": _dget("fc.weight"),
            "hidden_norm": _dget("hidden_norm.weight"),
            "layers": df_w_layers,
            "norm": _dget("norm.weight"),
        }
        for k_dst, k_src in (
            ("selector_hidden_proj", "candidate_selector.hidden_projection.weight"),
            ("selector_pred_codebook", "candidate_selector.predecessor_codebook"),
            ("selector_succ_codebook", "candidate_selector.successor_codebook"),
        ):
            v_opt = _dget(k_src, optional=True)
            if v_opt is not None:
                dflash_params[k_dst] = v_opt

    cfg_kwargs: Dict[str, Any] = {
        "vocab_size": int(tc.get("vocab_size", 202048)),
        "hidden_size": int(tc.get("hidden_size", 6656)),
        "intermediate_size": int(tc.get("intermediate_size", 19968)),
        "num_hidden_layers": n_layers,
        "num_attention_heads": int(tc.get("num_attention_heads", 32)),
        "num_key_value_heads": int(tc.get("num_key_value_heads", 2)),
        "head_dim": int(tc.get("head_dim", 128)),
        "max_position_embeddings": int(tc.get("max_position_embeddings", 1_048_576)),
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-5)),
        "post_norm_eps": float(tc.get("post_norm_eps", 1e-8)),
        "qk_scale_factor": float(tc.get("qk_scale_factor", 3.87)),
        "output_multiplier": float(tc.get("output_multiplier", 0.19611613513818404)),
        "final_logit_softcapping": float(tc.get("final_logit_softcapping", 20.0)),
        "sliding_window": int(tc.get("sliding_window", 2048)),
        "rope_theta": float(rope_params.get("rope_theta", tc.get("rope_theta", 500_000.0))),
        "bos_token_id": int(tc.get("bos_token_id", 200000)),
        "eos_token_ids": eos_ids,
        "pad_token_id": int(tc.get("pad_token_id", 200018)),
        "layer_types": layer_types,
        "layer_rope_theta": layer_rope,
        "dflash": dflash_cfg,
    }
    if config_overrides:
        cfg_kwargs.update(config_overrides)
    model_cfg = MuseGlimmerConfig(**cfg_kwargs)

    layers = []
    for i in range(model_cfg.num_hidden_layers):
        p = f"layers.{i}"
        layers.append(
            {
                "input_layernorm": _get(f"{p}.input_layernorm.weight"),
                "q_proj": _get(f"{p}.self_attn.q_proj.weight"),
                "k_proj": _get(f"{p}.self_attn.k_proj.weight"),
                "v_proj": _get(f"{p}.self_attn.v_proj.weight"),
                "gate_proj": _get(f"{p}.self_attn.gate_proj.weight"),
                "o_proj": _get(f"{p}.self_attn.o_proj.weight"),
                "post_attention_layernorm": _get(f"{p}.post_attention_layernorm.weight"),
                "pre_feedforward_layernorm": _get(f"{p}.pre_feedforward_layernorm.weight"),
                "mlp_gate_proj": _get(f"{p}.mlp.gate_proj.weight"),
                "mlp_up_proj": _get(f"{p}.mlp.up_proj.weight"),
                "mlp_down_proj": _get(f"{p}.mlp.down_proj.weight"),
                "post_feedforward_layernorm": _get(f"{p}.post_feedforward_layernorm.weight"),
            }
        )

    # Keep embed_tokens in row-major muse_int4_g256 even when repack_muse_to_w4=True
    # so base.embed_lookup does O(T) row gather instead of dequantizing 2.5 GiB per step.
    params: Dict[str, Any] = {
        "embed_tokens": _get("embed_tokens.weight", allow_repack=False),
        "layers": layers,
        "norm": _get("norm.weight"),
        "lm_head": _get("lm_head.weight"),
    }
    if dflash_params is not None:
        params["dflash"] = dflash_params

    return MuseGlimmerModel(model_cfg, kernel_mode=kernel_mode), params, None, None


def _build_qwen4(
    ckpt: LoadedCheckpoint,
    *,
    config_overrides: Optional[Dict[str, Any]] = None,
    to_jax: bool = True,
    kernel_mode: Literal["auto", "pallas", "jax"] = "auto",
    consume_ckpt: bool = False,
):
    from trill.models.qwen4 import Qwen4Config, Qwen4Model

    raw_cfg = ckpt.config
    tc = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    st_dtypes = ckpt.metadata.get("st_dtypes", {})
    tensors = {k: v for k, v in ckpt.tensors.items() if not _is_vision_key(k)}
    mtp_t = ckpt.mtp_weights
    if consume_ckpt:
        ckpt.tensors.clear()

    def _get(src: Dict[str, Any], name: str, *, force_f32: bool = False, squeeze1: bool = False) -> Any:
        for cand in (name, f"model.language_model.{name}", f"model.{name}"):
            if cand in src:
                val = src.pop(cand) if consume_ckpt else src[cand]
                return _convert_weight(
                    val, cand, st_dtypes, to_jax=to_jax, force_f32=force_f32, squeeze_dim1=squeeze1
                )
        raise KeyError(f"Missing Qwen4 tensor: {name}")

    def _build_hc(src: Dict[str, Any], prefix: str, use_combine: bool = True) -> Dict[str, Any]:
        out = {
            "hc_norm": _get(src, f"{prefix}.hc_norm.weight"),
            "input_mix_weight_down": _get(src, f"{prefix}.input_mix_weight_down.weight"),
            "input_mix_weight_up": _get(src, f"{prefix}.input_mix_weight_up.weight"),
        }
        if use_combine:
            out["block_inject_weight"] = _get(src, f"{prefix}.block_inject_weight.weight")
        return out

    def _build_qsa(src: Dict[str, Any], prefix: str) -> Dict[str, Any]:
        return {
            "q_proj": _get(src, f"{prefix}.q_proj.weight"),
            "k_proj": _get(src, f"{prefix}.k_proj.weight"),
            "v_proj": _get(src, f"{prefix}.v_proj.weight"),
            "o_proj": _get(src, f"{prefix}.o_proj.weight"),
            "q_norm": _get(src, f"{prefix}.q_norm.weight"),
            "k_norm": _get(src, f"{prefix}.k_norm.weight"),
            "index_qk_proj": _get(src, f"{prefix}.indexer.index_qk_proj.weight"),
            "index_q_norm": _get(src, f"{prefix}.indexer.q_layernorm.weight"),
            "index_k_norm": _get(src, f"{prefix}.indexer.k_layernorm.weight"),
        }

    def _build_moe(src: Dict[str, Any], prefix: str, n_exp: int) -> Dict[str, Any]:
        mw: Dict[str, Any] = {
            "router_weight": _get(src, f"{prefix}.gate.weight"),
            "shared_gate_proj": _get(src, f"{prefix}.shared_expert.gate_proj.weight"),
            "shared_up_proj": _get(src, f"{prefix}.shared_expert.up_proj.weight"),
            "shared_down_proj": _get(src, f"{prefix}.shared_expert.down_proj.weight"),
            "shared_expert_gate": _get(src, f"{prefix}.shared_expert_gate.weight"),
        }
        # Real BF16 repo (`Qwen/Qwen4-35B-A3B`) stores pre-stacked fused gate_up_proj + down_proj!
        for gu_cand in (
            f"{prefix}.experts.gate_up_proj",
            f"model.language_model.{prefix}.experts.gate_up_proj",
        ):
            if gu_cand in src:
                dn_cand = gu_cand.replace("gate_up_proj", "down_proj")
                if dn_cand not in src:
                    raise KeyError(f"Missing Qwen4 expert tensor: {dn_cand}")
                gu_val = src.pop(gu_cand) if consume_ckpt else src[gu_cand]
                dn_val = src.pop(dn_cand) if consume_ckpt else src[dn_cand]
                mw["gate_up_proj"] = _convert_weight(gu_val, gu_cand, st_dtypes, to_jax=to_jax)
                mw["down_proj"] = _convert_weight(dn_val, dn_cand, st_dtypes, to_jax=to_jax)
                return mw

        g_list, u_list, d_list = [], [], []
        g_keys, u_keys, d_keys = [], [], []
        for e in range(n_exp):
            for proj, plist, klist in (
                ("gate_proj", g_list, g_keys),
                ("up_proj", u_list, u_keys),
                ("down_proj", d_list, d_keys),
            ):
                found = None
                for base_p in (
                    f"{prefix}.experts.{e}.{proj}.weight",
                    f"model.language_model.{prefix}.experts.{e}.{proj}.weight",
                ):
                    if base_p in src:
                        found = base_p
                        break
                if found is None:
                    raise KeyError(f"Missing Qwen4 expert tensor: {prefix}.experts.{e}.{proj}.weight")
                plist.append(src.pop(found) if consume_ckpt else src[found])
                klist.append(found)

        if isinstance(g_list[0], QuantizedLinear):
            mw["gate_proj"] = _stack_expert_entries(g_list, g_keys, st_dtypes, to_jax=to_jax)
            mw["up_proj"] = _stack_expert_entries(u_list, u_keys, st_dtypes, to_jax=to_jax)
            mw["down_proj"] = _stack_expert_entries(d_list, d_keys, st_dtypes, to_jax=to_jax)
        else:
            gu = [np.concatenate([np.asarray(g), np.asarray(u)], axis=0) for g, u in zip(g_list, u_list)]
            mw["gate_up_proj"] = _stack_expert_entries(gu, g_keys, st_dtypes, to_jax=to_jax)
            mw["down_proj"] = _stack_expert_entries(d_list, d_keys, st_dtypes, to_jax=to_jax)
        return mw

    layer_indices = sorted(
        {int(m.group(1)) for k in tensors if (m := re.search(r"layers\.(\d+)\.", k))}
    )
    n_layers = int(tc.get("num_hidden_layers", (max(layer_indices) + 1) if layer_indices else 40))
    n_exp = int(tc.get("num_experts", 256))
    eos_raw = tc.get("eos_token_id", (248046, 248044))
    eos_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else (int(eos_raw),)
    rope_p = tc.get("rope_parameters", {}) if isinstance(tc.get("rope_parameters"), dict) else {}
    layer_types = tuple(tc["layer_types"]) if tc.get("layer_types") else ()
    ple_ids = tuple(int(x) for x in tc.get("ple_layer_ids", (2,)))

    cfg_kwargs: Dict[str, Any] = {
        "vocab_size": int(tc.get("vocab_size", 248320)),
        "hidden_size": int(tc.get("hidden_size", 2048)),
        "num_hidden_layers": n_layers,
        "full_attention_interval": int(tc.get("full_attention_interval", 4)),
        "max_position_embeddings": int(tc.get("max_position_embeddings", 1_048_576)),
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "hc_count": int(tc.get("hc_count", 4)),
        "hc_lowrank": int(tc.get("hc_lowrank", 256)),
        "linear_num_key_heads": int(tc.get("linear_num_key_heads", 16)),
        "linear_key_head_dim": int(tc.get("linear_key_head_dim", 128)),
        "linear_num_value_heads": int(tc.get("linear_num_value_heads", 32)),
        "linear_value_head_dim": int(tc.get("linear_value_head_dim", 128)),
        "linear_conv_kernel_dim": int(tc.get("linear_conv_kernel_dim", 4)),
        "output_gate_type": str(tc.get("output_gate_type", "sigmoid")),
        "num_attention_heads": int(tc.get("num_attention_heads", 16)),
        "num_key_value_heads": int(tc.get("num_key_value_heads", 2)),
        "head_dim": int(tc.get("head_dim", 256)),
        "indexer_budget": int(tc.get("indexer_budget", 2048)),
        "indexer_compress_ratio": int(tc.get("indexer_compress_ratio", 4)),
        "indexer_n_heads": int(tc.get("indexer_n_heads", 4)),
        "indexer_kv_heads": int(tc.get("indexer_kv_heads", 1)),
        "indexer_head_dim": int(tc.get("indexer_head_dim", 128)),
        "rope_theta": float(rope_p.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
        "partial_rotary_factor": float(rope_p.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
        "mrope_section": tuple(int(x) for x in rope_p.get("mrope_section", (11, 11, 10))),
        "num_experts": n_exp,
        "num_experts_per_tok": int(tc.get("num_experts_per_tok", 8)),
        "moe_intermediate_size": int(tc.get("moe_intermediate_size", 512)),
        "shared_expert_intermediate_size": int(tc.get("shared_expert_intermediate_size", 512)),
        "norm_topk_prob": bool(tc.get("norm_topk_prob", True)),
        "ple_layer_ids": ple_ids,
        "ngram_size": int(tc.get("ngram_size", 3)),
        "heads_per_ngram": int(tc.get("heads_per_ngram", 8)),
        "ple_embed_dim": int(tc.get("ple_embed_dim", 2048)),
        "ple_conv_kernel_size": int(tc.get("ple_conv_kernel_size", 4)),
        "mtp_num_hidden_layers": int(tc.get("mtp_num_hidden_layers", 1 if mtp_t else 0)),
        "bos_token_id": int(tc.get("bos_token_id", 248044)),
        "eos_token_ids": eos_ids,
        "pad_token_id": int(tc.get("pad_token_id") if tc.get("pad_token_id") is not None else 248044),
        "layer_types": layer_types,
    }
    if config_overrides:
        cfg_kwargs.update(config_overrides)
    model_cfg = Qwen4Config(**cfg_kwargs)

    layers = []
    ple_dec_set = set(model_cfg.ple_decoder_layer_indices)
    for i in range(model_cfg.num_hidden_layers):
        p = f"layers.{i}"
        lw: Dict[str, Any] = {
            "attn_hc": _build_hc(tensors, f"{p}.attn_hyper_connection", True),
            "mlp_hc": _build_hc(tensors, f"{p}.mlp_hyper_connection", True),
            "mlp": _build_moe(tensors, f"{p}.mlp", model_cfg.num_experts),
        }
        if i in ple_dec_set and any(k.endswith(f"{p}.ple.key_proj.weight") for k in tensors):
            lw["ple"] = {
                "key_proj": _get(tensors, f"{p}.ple.key_proj.weight"),
                "value_proj": _get(tensors, f"{p}.ple.value_proj.weight"),
                "norm_key": _get(tensors, f"{p}.ple.norm_key.weight"),
                "norm_query": _get(tensors, f"{p}.ple.norm_query.weight"),
                "norm_conv": _get(tensors, f"{p}.ple.norm_conv.weight"),
                "conv1d": _get(tensors, f"{p}.ple.conv1d.weight", squeeze1=True),
            }
        if model_cfg.layer_types[i] == "linear_attention":
            lw["linear_attn"] = {
                "in_proj_qkv": _get(tensors, f"{p}.linear_attn.in_proj_qkv.weight"),
                "in_proj_z": _get(tensors, f"{p}.linear_attn.in_proj_z.weight"),
                "in_proj_b": _get(tensors, f"{p}.linear_attn.in_proj_b.weight"),
                "in_proj_a": _get(tensors, f"{p}.linear_attn.in_proj_a.weight"),
                "conv1d": _get(tensors, f"{p}.linear_attn.conv1d.weight", squeeze1=True),
                "dt_bias": _get(tensors, f"{p}.linear_attn.dt_bias", force_f32=True),
                "A_log": _get(tensors, f"{p}.linear_attn.A_log", force_f32=True),
                "norm": _get(tensors, f"{p}.linear_attn.norm.weight"),
                "out_proj": _get(tensors, f"{p}.linear_attn.out_proj.weight"),
            }
        else:
            lw["self_attn"] = _build_qsa(tensors, f"{p}.self_attn")
        layers.append(lw)

    params: Dict[str, Any] = {
        "embed_tokens": _get(tensors, "embed_tokens.weight"),
        "layers": layers,
        "hyper_connection_mixer": _build_hc(tensors, "hyper_connection_mixer", False),
        "lm_head": _get(tensors, "lm_head.weight"),
    }

    if mtp_t and "mtp.fc_embedding.weight" in mtp_t:
        mp = "mtp.layers.0"
        mtp_layer = {
            "attn_hc": _build_hc(mtp_t, f"{mp}.attn_hyper_connection", True),
            "mlp_hc": _build_hc(mtp_t, f"{mp}.mlp_hyper_connection", True),
            "mlp": _build_moe(mtp_t, f"{mp}.mlp", model_cfg.num_experts),
            **_build_qsa(mtp_t, f"{mp}.self_attn"),
        }
        params["mtp"] = {
            "pre_fc_norm_embedding": _get(mtp_t, "mtp.pre_fc_norm_embedding.weight"),
            "pre_fc_norm_hidden": _get(mtp_t, "mtp.pre_fc_norm_hidden.weight"),
            "fc_embedding": _get(mtp_t, "mtp.fc_embedding.weight"),
            "fc_hidden": _get(mtp_t, "mtp.fc_hidden.weight"),
            "hyper_connection_mixer": _build_hc(mtp_t, "mtp.hyper_connection_mixer", False),
            "layer": mtp_layer,
        }

    return Qwen4Model(model_cfg, kernel_mode=kernel_mode), params, ckpt.ple_table, None


def _remap_mistral5_sublayers(
    tensors: Dict[str, Any],
    pattern: str,
    st_dtypes: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Remap Megatron sublayer keys ``layers.{sub}.<rest>`` -> block keys ``layers.{blk}.<rest>``.

    Also remaps ``st_dtypes`` identically so BF16 ``uint16`` arrays are always
    bitcast back to ``jnp.bfloat16`` / ``float32`` under their block-indexed keys!
    """
    _, _, sub_to_blk = parse_mistral5_hybrid_pattern(pattern)
    remapped: Dict[str, Any] = {}
    remapped_dtypes: Dict[str, str] = {}
    pat_re = re.compile(r"^layers\.(\d+)\.(.+)$")

    def _remap_key(k: str) -> str:
        m = pat_re.match(k)
        if m is None:
            return k
        sub_idx = int(m.group(1))
        if sub_idx >= len(sub_to_blk):
            raise ValueError(
                f"Sublayer index {sub_idx} in {k!r} exceeds hybrid_layer_pattern length {len(sub_to_blk)}"
            )
        blk_idx = sub_to_blk[sub_idx]
        return f"layers.{blk_idx}.{m.group(2)}"

    for k, v in tensors.items():
        new_k = _remap_key(k)
        if new_k in remapped:
            raise ValueError(f"Key collision remapping {k!r} -> {new_k!r}")
        remapped[new_k] = v

    if st_dtypes is not None:
        for k, dt in st_dtypes.items():
            # Preserve MTP keys untouched (``mtp_layers.0.*`` does not match ``pat_re``).
            if k.endswith("::__scale__"):
                base = k[: -len("::__scale__")]
                remapped_dtypes[f"{_remap_key(base)}::__scale__"] = dt
            else:
                remapped_dtypes[_remap_key(k)] = dt
    return remapped, remapped_dtypes


def _pack_mxfp4_experts_packed(
    mtp_t: Dict[str, Any],
    prefix: str,
    n_experts: int,
    proj: str,
    *,
    to_jax: bool,
    consume: bool,
) -> Optional[Tuple[Any, Any]]:
    """Keep MXFP4 MTP experts packed as ``uint8`` + ``uint8`` E8M0 scales.

    Cuts Mistral 5 MTP routed-expert HBM from 6.00 GiB (BF16) -> 1.594 GiB (MXFP4),
    freeing 4.41 GiB HBM on TPU v6e-1 for doubling hot trunk MoE slots (64 -> 128/L)!
    """
    sample_w_key = f"{prefix}experts.0.{proj}.weight"
    if sample_w_key not in mtp_t:
        return None
    sample_s_key = f"{prefix}experts.0.{proj}.weight_scale"
    if sample_s_key not in mtp_t:
        raise KeyError(f"Missing MXFP4 scale tensor: {sample_s_key}")
    sw = np.asarray(mtp_t[sample_w_key])
    ss = np.asarray(mtp_t[sample_s_key])
    w_buf = np.empty((n_experts, *sw.shape), dtype=np.uint8)
    s_buf = np.empty((n_experts, *ss.shape), dtype=np.uint8)
    for e in range(n_experts):
        wk = f"{prefix}experts.{e}.{proj}.weight"
        sk = f"{prefix}experts.{e}.{proj}.weight_scale"
        if wk not in mtp_t or sk not in mtp_t:
            raise KeyError(f"Incomplete MXFP4 MTP expert pair for expert {e} ({wk} / {sk})")
        w_buf[e] = np.asarray(mtp_t.pop(wk) if consume else mtp_t[wk], dtype=np.uint8)
        s_buf[e] = np.asarray(mtp_t.pop(sk) if consume else mtp_t[sk], dtype=np.uint8)
    if to_jax:
        import jax.numpy as jnp

        return jnp.asarray(w_buf), jnp.asarray(s_buf)
    return w_buf, s_buf


def _pack_mxfp4_experts_bf16(
    mtp_t: Dict[str, Any],
    prefix: str,
    n_experts: int,
    proj: str,
    *,
    to_jax: bool,
    consume: bool,
) -> Optional[Any]:
    """Dequantize MXFP4 MTP experts one-by-one into a single pre-allocated BF16 buffer.

    Cuts Mistral 5 MTP HBM from 12.00 GiB (FP32) -> 6.00 GiB (BF16) and peak
    host RAM from 24.00 GiB (list + np.stack) -> 3.00 GiB per projection!
    """
    sample_w_key = f"{prefix}experts.0.{proj}.weight"
    if sample_w_key not in mtp_t:
        return None
    sample_s_key = f"{prefix}experts.0.{proj}.weight_scale"
    if sample_s_key not in mtp_t:
        raise KeyError(f"Missing MXFP4 scale tensor: {sample_s_key}")
    sw = np.asarray(mtp_t[sample_w_key])
    out_dim = int(sw.shape[0])
    in_dim = int(sw.shape[1]) * 2
    buf = np.empty((n_experts, out_dim, in_dim), dtype=np.uint16)
    for e in range(n_experts):
        wk = f"{prefix}experts.{e}.{proj}.weight"
        sk = f"{prefix}experts.{e}.{proj}.weight_scale"
        if wk not in mtp_t or sk not in mtp_t:
            raise KeyError(f"Incomplete MXFP4 MTP expert pair for expert {e} ({wk} / {sk})")
        w_u8 = mtp_t.pop(wk) if consume else mtp_t[wk]
        s_u8 = mtp_t.pop(sk) if consume else mtp_t[sk]
        f32 = dequant_mxfp4_e8m0(w_u8, s_u8)
        buf[e] = f32_to_bf16_u16(f32)
    if to_jax:
        import jax
        import jax.numpy as jnp

        arr_j = jax.lax.bitcast_convert_type(jnp.asarray(buf), jnp.bfloat16)
        return arr_j
    try:
        import ml_dtypes  # type: ignore

        return buf.view(ml_dtypes.bfloat16)
    except Exception:
        return (buf.astype(np.uint32) << 16).view(np.float32)


def _build_mistral5(
    ckpt: LoadedCheckpoint,
    *,
    config_overrides: Optional[Dict[str, Any]] = None,
    to_jax: bool = True,
    kernel_mode: Literal["auto", "pallas", "jax"] = "auto",
    consume_ckpt: bool = False,
):
    from trill.models.mistral5 import Mistral5Config, Mistral5Model

    raw_cfg = ckpt.config.get("_params", ckpt.config)
    st_dtypes = ckpt.metadata.get("st_dtypes", {})
    tensors = {
        k: v
        for k, v in ckpt.tensors.items()
        if not _is_vision_key(k) and not k.endswith(".qscale_weight") and not k.endswith(".qscale_act")
    }
    mtp_t = {
        k: v
        for k, v in ckpt.mtp_weights.items()
        if not k.endswith(".qscale_weight") and not k.endswith(".qscale_act")
    }
    if consume_ckpt:
        ckpt.tensors.clear()
        ckpt.mtp_weights.clear()

    def _get(src: Dict[str, Any], name: str, *, force_f32: bool = False) -> Any:
        if name not in src:
            raise KeyError(f"Missing Mistral 5 tensor: {name}")
        val = src.pop(name) if consume_ckpt else src[name]
        return _convert_weight(val, name, st_dtypes, to_jax=to_jax, force_f32=force_f32)

    def _build_wr(src: Dict[str, Any], prefix: str) -> Dict[str, Any]:
        return {
            "read_logit": _get(src, f"{prefix}.reader.read_logit", force_f32=True),
            "write_logit": _get(src, f"{prefix}.writer.write_logit", force_f32=True),
            "retention_logit": _get(src, f"{prefix}.writer.discount.retention_logit", force_f32=True),
        }

    def _build_dsa(src: Dict[str, Any], prefix: str) -> Dict[str, Any]:
        return {
            "wq": _get(src, f"{prefix}.wq.weight"),
            "wk": _get(src, f"{prefix}.wk.weight"),
            "wv": _get(src, f"{prefix}.wv.weight"),
            "wo": _get(src, f"{prefix}.wo.weight"),
            "idx_q_input_norm_w": _get(src, f"{prefix}.indexer.q_input_norm.weight"),
            "idx_q_input_norm_b": _get(src, f"{prefix}.indexer.q_input_norm.bias"),
            "idx_wq_b": _get(src, f"{prefix}.indexer.wq_b.weight"),
            "idx_wk": _get(src, f"{prefix}.indexer.wk.weight"),
            "idx_k_norm_w": _get(src, f"{prefix}.indexer.k_norm.weight"),
            "idx_k_norm_b": _get(src, f"{prefix}.indexer.k_norm.bias"),
            "idx_weights_proj": _get(src, f"{prefix}.indexer.weights_proj.weight"),
        }

    def _build_moe_meta(src: Dict[str, Any], prefix: str, *, include_shortcut_wr: bool = True) -> Dict[str, Any]:
        mw: Dict[str, Any] = {
            "shortcut_norm": _get(src, f"{prefix}shortcut_moe_pre_norm.weight"),
            "gate": _get(src, f"{prefix}gate.weight"),
            "router_biases": _get(src, f"{prefix}router_biases", force_f32=True),
            "routed_expert_down_proj": _get(src, f"{prefix}routed_expert_down_proj.weight"),
            "routed_expert_norm": _get(src, f"{prefix}routed_expert_norm.weight"),
            "routed_expert_up_proj": _get(src, f"{prefix}routed_expert_up_proj.weight"),
            "shared_w1": _get(src, f"{prefix}shared_experts.w1.weight"),
            "shared_w2": _get(src, f"{prefix}shared_experts.w2.weight"),
        }
        if include_shortcut_wr:
            mw["shortcut_wr"] = {
                "read_logit": _get(src, f"{prefix}shortcut_moe_reader.read_logit", force_f32=True)
            }
        return mw

    gdp_cfg = raw_cfg.get("gdp", {}) if isinstance(raw_cfg.get("gdp"), dict) else {}
    dsa_cfg = raw_cfg.get("dsa", {}) if isinstance(raw_cfg.get("dsa"), dict) else {}
    moe_cfg = raw_cfg.get("moe", {}) if isinstance(raw_cfg.get("moe"), dict) else {}
    mtp_cfg = raw_cfg.get("mtp", {}) if isinstance(raw_cfg.get("mtp"), dict) else {}
    wr_cfg = (
        (raw_cfg.get("residual") or {}).get("wide_residual", {})
        if isinstance(raw_cfg.get("residual"), dict)
        else {}
    )
    ret_cfg = wr_cfg.get("retention", {}) if isinstance(wr_cfg.get("retention"), dict) else {}

    cfg_kwargs: Dict[str, Any] = {
        "hybrid_layer_pattern": str(raw_cfg.get("hybrid_layer_pattern", "M-M*E")),
        "hidden_size": int(raw_cfg.get("dim", raw_cfg.get("hidden_size", 3072))),
        "intermediate_size": int(raw_cfg.get("hidden_dim", raw_cfg.get("intermediate_size", 12288))),
        "vocab_size": int(raw_cfg.get("vocab_size", 262144)),
        "max_position_embeddings": int(raw_cfg.get("max_position_embeddings", 1_048_576)),
        "rms_norm_eps": float(raw_cfg.get("norm_eps", raw_cfg.get("rms_norm_eps", 1e-5))),
        "indexer_norm_eps": float(dsa_cfg.get("norm_eps", 1e-6)),
        "activation_tanh_clamp_scale": float(raw_cfg.get("squared_relu_tanh_clamp_scale", 16.0)),
        "unemb_logits_in_fp32": bool(raw_cfg.get("unemb_logits_in_fp32", True)),
        "num_residual_streams": int(wr_cfg.get("num_residuals", raw_cfg.get("num_residual_streams", 3))),
        "wide_residual_max_forget": float(ret_cfg.get("max_forget", 0.1)),
        "linear_num_key_heads": int(gdp_cfg.get("n_qk_heads", raw_cfg.get("linear_num_key_heads", 24))),
        "linear_num_value_heads": int(gdp_cfg.get("n_v_heads", raw_cfg.get("linear_num_value_heads", 24))),
        "linear_key_head_dim": int(gdp_cfg.get("qk_head_dim", raw_cfg.get("linear_key_head_dim", 128))),
        "linear_value_head_dim": int(gdp_cfg.get("v_head_dim", raw_cfg.get("linear_value_head_dim", 64))),
        "linear_num_householder": int(gdp_cfg.get("num_householder", raw_cfg.get("num_householder", 3))),
        "linear_conv_kernel_dim": int(gdp_cfg.get("conv_kernel_size", 4)),
        "num_attention_heads": int(raw_cfg.get("n_heads", raw_cfg.get("num_attention_heads", 16))),
        "num_key_value_heads": int(raw_cfg.get("n_kv_heads", raw_cfg.get("num_key_value_heads", 1))),
        "head_dim": int(raw_cfg.get("head_dim", 256)),
        "index_topk": int(dsa_cfg.get("topk", raw_cfg.get("index_topk", 2048))),
        "index_n_heads": int(dsa_cfg.get("n_heads", raw_cfg.get("index_n_heads", 4))),
        "index_head_dim": int(dsa_cfg.get("head_dim", raw_cfg.get("index_head_dim", 128))),
        "num_experts": int(moe_cfg.get("num_experts", raw_cfg.get("num_experts", 512))),
        "num_experts_per_tok": int(moe_cfg.get("num_experts_per_tok", raw_cfg.get("num_experts_per_tok", 10))),
        "num_shared_experts": int(moe_cfg.get("num_shared_experts", 1)),
        "moe_latent_size": int(moe_cfg.get("expert_latent_dim", raw_cfg.get("moe_latent_size", 768))),
        "moe_intermediate_size": int(moe_cfg.get("expert_hidden_dim", raw_cfg.get("moe_intermediate_size", 4096))),
        "routed_scale": float(moe_cfg.get("routed_scale", 3.16)),
        "router_bias_space": str(moe_cfg.get("router_bias_space", "score")),
        "use_load_balancing_bias": bool(moe_cfg.get("use_load_balancing_bias", True)),
        "mtp_num_hidden_layers": int(mtp_cfg.get("n_layers", 1 if mtp_t else 0)),
        "mtp_depth": int(mtp_cfg.get("depth", 3)),
        "mtp_norm_strategy": str(mtp_cfg.get("norm_strategy", "megatron")),
        "mtp_is_moe": bool(mtp_cfg.get("is_moe", True)),
        "mtp_shortcut_moe": bool(mtp_cfg.get("shortcut_moe", True)),
    }
    if config_overrides:
        cfg_kwargs.update(config_overrides)
    model_cfg = Mistral5Config(**cfg_kwargs)

    # Critical NemoChonk fix: Megatron checkpoints store weights under sublayer indices
    # 0..len(hybrid_layer_pattern)-1 (e.g. 44 distinct keys across 72 slots -> 40 blocks).
    if _uses_megatron_sublayer_naming(raw_cfg, list(tensors.keys()), model_cfg.num_blocks):
        tensors, st_dtypes = _remap_mistral5_sublayers(
            tensors, model_cfg.hybrid_layer_pattern, st_dtypes
        )

    layers = []
    for i in range(model_cfg.num_blocks):
        p = f"layers.{i}"
        lw: Dict[str, Any] = {
            "attn_wr": _build_wr(tensors, f"{p}.attention_connection"),
            "input_layernorm": _get(tensors, f"{p}.attention_norm.weight"),
        }
        if model_cfg.layer_types[i] == "linear_attention":
            lw["self_attn"] = {
                "wq": _get(tensors, f"{p}.attention.wq.weight"),
                "wk": _get(tensors, f"{p}.attention.wk.weight"),
                "wv": _get(tensors, f"{p}.attention.wv.weight"),
                "wo_gate": _get(tensors, f"{p}.attention.wo_gate.weight"),
                "w_decay": _get(tensors, f"{p}.attention.w_decay.weight"),
                "w_beta": _get(tensors, f"{p}.attention.w_beta.weight"),
                "q_conv1d": _get(tensors, f"{p}.attention.q_conv1d.weight"),
                "k_conv1d": _get(tensors, f"{p}.attention.k_conv1d.weight"),
                "v_conv1d": _get(tensors, f"{p}.attention.v_conv1d.weight"),
                "dt_bias": _get(tensors, f"{p}.attention.decay.dt_bias", force_f32=True),
                "A_log": _get(tensors, f"{p}.attention.decay.A_log", force_f32=True),
                "o_norm": _get(tensors, f"{p}.attention.o_norm.weight"),
                "wo": _get(tensors, f"{p}.attention.wo.weight"),
            }
        else:
            lw["self_attn"] = _build_dsa(tensors, f"{p}.attention")

        ft = model_cfg.ffn_layer_types[i]
        if ft != "none":
            lw["ffn_wr"] = _build_wr(tensors, f"{p}.ffn_connection")
            lw["post_attention_layernorm"] = _get(tensors, f"{p}.ffn_norm.weight")
            if ft == "moe":
                lw["mlp"] = _build_moe_meta(tensors, f"{p}.", include_shortcut_wr=True)
            else:
                lw["mlp"] = {
                    "w1": _get(tensors, f"{p}.ffn.ffn.w1.weight"),
                    "w2": _get(tensors, f"{p}.ffn.ffn.w2.weight"),
                }
        layers.append(lw)

    params: Dict[str, Any] = {
        "embed_tokens": _get(tensors, "tok_embeddings.weight"),
        "layers": layers,
        "wide_residual_readout": {
            "read_logit": _get(tensors, "wide_residual_readout.read_logit", force_f32=True)
        },
        "norm": _get(tensors, "norm.weight"),
        "lm_head": _get(tensors, "output.weight"),
    }

    if mtp_t and "mtp_linear.weight" in mtp_t:
        mp = "mtp_layers.0."
        mtp_mlp: Dict[str, Any]
        if model_cfg.mtp_is_moe:
            mtp_mlp = _build_moe_meta(mtp_t, mp, include_shortcut_wr=False)
            # Keep MTP MXFP4 experts packed in uint8 + E8M0 scales (1.594 GiB HBM vs 6.00 GiB BF16!),
            # dequantizing only top-k=10 selected experts on the fly inside _latent_moe_block.
            w1_pair = _pack_mxfp4_experts_packed(
                mtp_t, mp, model_cfg.num_experts, "w1", to_jax=to_jax, consume=consume_ckpt
            )
            if w1_pair is not None:
                mtp_mlp["w1"], mtp_mlp["w1_scale"] = w1_pair
            w2_pair = _pack_mxfp4_experts_packed(
                mtp_t, mp, model_cfg.num_experts, "w2", to_jax=to_jax, consume=consume_ckpt
            )
            if w2_pair is not None:
                mtp_mlp["w2"], mtp_mlp["w2_scale"] = w2_pair
        else:
            mtp_mlp = {
                "w1": _get(mtp_t, f"{mp}ffn.ffn.w1.weight"),
                "w2": _get(mtp_t, f"{mp}ffn.ffn.w2.weight"),
            }
        params["mtp"] = {
            "norm_e": _get(mtp_t, "mtp_norm_e.weight"),
            "norm_h": _get(mtp_t, "mtp_norm_h.weight"),
            "eagle_linear": _get(mtp_t, "mtp_linear.weight"),
            "layer": {
                "input_layernorm": _get(mtp_t, f"{mp}attention_norm.weight"),
                "post_attention_layernorm": _get(mtp_t, f"{mp}ffn_norm.weight"),
                "self_attn": _build_dsa(mtp_t, f"{mp}attention"),
                "mlp": mtp_mlp,
            },
            "norm": _get(mtp_t, "mtp_norm.weight"),
        }

    return Mistral5Model(model_cfg, kernel_mode=kernel_mode), params, None, ckpt.expert_tier


def build_model_and_params(
    ckpt_or_path: Union[LoadedCheckpoint, str, os.PathLike[str]],
    *,
    config_overrides: Optional[Dict[str, Any]] = None,
    to_jax: bool = True,
    kernel_mode: Literal["auto", "pallas", "jax"] = "auto",
    expert_scheme: str = "w4_g128",
    dense_scheme: str = "bf16",
    hot_slots_per_layer: Optional[int] = None,
    ple_cache_rows: int = 65536,
    repack_muse_to_w4: bool = False,
    drop_cache: bool = True,
    drafter_dir: Optional[Union[str, os.PathLike[str]]] = None,
):
    """Load (if path) and convert a ``LoadedCheckpoint`` into ``(model, params, ple_table, expert_manager)``."""
    if isinstance(ckpt_or_path, LoadedCheckpoint):
        ckpt = ckpt_or_path
        consume_ckpt = False
    else:
        p = Path(ckpt_or_path)
        if p.is_file() and p.suffix == ".trill":
            ckpt = load_trill_checkpoint(p)
        else:
            ckpt = load_hf_checkpoint(
                p,
                expert_scheme=expert_scheme,
                dense_scheme=dense_scheme,
                hot_slots_per_layer=hot_slots_per_layer,
                ple_cache_rows=ple_cache_rows,
                drop_cache=drop_cache,
            )
        consume_ckpt = True

    if drafter_dir is not None and ckpt.arch == "muse_glimmer" and not ckpt.drafter_weights:
        dp = Path(drafter_dir)
        d_ckpt = load_hf_checkpoint(dp, arch="muse_glimmer", drop_cache=drop_cache)
        ckpt.drafter_weights.update(d_ckpt.drafter_weights or d_ckpt.tensors)
        ckpt.config["_drafter_config"] = d_ckpt.config
        if "st_dtypes" in d_ckpt.metadata:
            ckpt.metadata["drafter_st_dtypes"] = dict(
                d_ckpt.metadata.get("drafter_st_dtypes", d_ckpt.metadata["st_dtypes"])
            )

    if ckpt.arch == "muse_glimmer":
        return _build_muse_glimmer(
            ckpt,
            config_overrides=config_overrides,
            to_jax=to_jax,
            kernel_mode=kernel_mode,
            repack_muse_to_w4=repack_muse_to_w4,
            consume_ckpt=consume_ckpt,
        )
    if ckpt.arch == "qwen4":
        return _build_qwen4(
            ckpt,
            config_overrides=config_overrides,
            to_jax=to_jax,
            kernel_mode=kernel_mode,
            consume_ckpt=consume_ckpt,
        )
    if ckpt.arch == "mistral5":
        return _build_mistral5(
            ckpt,
            config_overrides=config_overrides,
            to_jax=to_jax,
            kernel_mode=kernel_mode,
            consume_ckpt=consume_ckpt,
        )
    raise ValueError(f"Unsupported checkpoint arch: {ckpt.arch!r}")


# ---------------------------------------------------------------------------
# Tokenizer Loader (`tokenizer.json` / `tekken.json` / `tiktoken` fallback)
# ---------------------------------------------------------------------------

class SimpleCharTokenizer:
    """Deterministic byte-level fallback tokenizer when no HF tokenizer file is present."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str) -> List[int]:
        return [b % self.vocab_size for b in text.encode("utf-8")]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        bs = bytes((int(t) % 256) for t in token_ids if int(t) >= 0)
        return bs.decode("utf-8", errors="replace")


def _with_prefix(ids: List[int], prefix: List[int]) -> List[int]:
    """Start with what the model expects in front of every text (BOS), but only once: chat prompts bring their own."""
    return ids if ids[: len(prefix)] == prefix else prefix + ids


class _TekkenAdapter:
    """Mistral's `tekken.json` through mistral-common or tiktoken, control tokens included.

    Both libraries keep control tokens out of band: they spell `[INST]` out letter by letter when encoding, and drop
    `[THINK]` when decoding (or fail). Prompts and output parsers work with text, so this class does the translation.
    """

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.control: Dict[str, int] = {str(t["token_str"]): int(t["rank"]) for t in data.get("special_tokens") or ()}
        self._names = {i: name for name, i in self.control.items()}
        named = sorted((t for t in self.control if not t.startswith("<SPECIAL_")), key=len, reverse=True)
        self._split = re.compile("(" + "|".join(map(re.escape, named)) + ")") if named else None
        self._bos = [self.control["<s>"]] if "<s>" in self.control else []
        cfg = data.get("config", {})
        self._n_special = int(cfg.get("default_num_special_tokens", 1000))
        try:
            from mistral_common.tokens.tokenizers.tekken import Tekkenizer  # type: ignore

            tekken = Tekkenizer.from_file(str(path))
            self._encode_text = lambda text: list(tekken.encode(text, bos=False, eos=False))
            self._decode_text = lambda ids: str(tekken.decode(ids))
            return
        except ImportError:
            pass
        except Exception as exc:  # e.g. a file version this release does not know yet
            logger.warning("mistral-common cannot read %s, trying tiktoken: %s", path, exc)
        try:
            import tiktoken  # type: ignore
        except ImportError as exc:
            # Any stand-in would feed the model wrong tokens, and it would answer with nonsense.
            raise ImportError("Mistral's tekken.json needs a tokenizer library: pip install tiktoken (or mistral-common)") from exc
        # The file lists more merges than the model has embeddings for.
        size = int(cfg["default_vocab_size"]) - self._n_special if "default_vocab_size" in cfg else None
        ranks = {base64.b64decode(item["token_bytes"]): i for i, item in enumerate(data.get("vocab", [])[:size])}
        encoding = tiktoken.Encoding(name=path.stem, pat_str=cfg.get("pattern", r".+"), mergeable_ranks=ranks, special_tokens={})
        self._encode_text = lambda text: [self._n_special + i for i in encoding.encode_ordinary(text)]
        self._decode_text = lambda ids: str(encoding.decode([i - self._n_special for i in ids]))

    def encode_plain(self, text: str, *, safe: bool = False) -> List[int]:
        """Encode text in which nothing is a control token."""
        del safe
        return self._encode_text(text)

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for piece in self._split.split(text) if self._split else [text]:
            if piece in self.control:
                ids.append(self.control[piece])
            elif piece:
                ids += self._encode_text(piece)
        return _with_prefix(ids, self._bos)

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        run: List[int] = []
        for i in [*map(int, token_ids), -1]:
            if i >= self._n_special:
                run.append(i)
                continue
            if run:
                out.append(self._decode_text(run))
                run = []
            if i >= 0 and not skip_special_tokens:
                out.append(self._names.get(i, ""))
        return "".join(out)


class _HFTokenizersAdapter:
    """`tokenizers.Tokenizer` with a plain `.encode(str) -> list[int]`."""

    def __init__(self, tok: Any) -> None:
        self._source = tok
        self._tok = self._ready(tok)
        self._plain: Any = None
        added = getattr(self._tok, "added_tokens", None)  # tokenizers >= 1.0
        added = self._tok.get_added_tokens_decoder() if added is None else added
        self.control: Dict[str, int] = {t.content: int(i) for i, t in added.items()}
        self._prefix = list(self._tok.encode("", add_special_tokens=True).ids)

    @staticmethod
    def _ready(tok: Any) -> Any:
        return tok.compile() if hasattr(tok, "compile") else tok  # 1.0 separates building a tokenizer from using it

    def encode_plain(self, text: str, *, safe: bool = False) -> List[int]:
        """Encode text in which nothing is a control token. `safe`: the caller knows that nothing looks like one."""
        if safe:
            return list(self._tok.encode(text, add_special_tokens=False).ids)
        if self._plain is None:
            # The same model without any added tokens. Sharing the parts is much faster than building it from the file.
            plain = type(self._source)(self._source.model)
            for part in ("normalizer", "piece_normalizer", "pre_tokenizer"):
                if getattr(self._source, part, None) is not None:
                    setattr(plain, part, getattr(self._source, part))
            self._plain = self._ready(plain)
        return list(self._plain.encode(text, add_special_tokens=False).ids)

    def encode(self, text: str) -> List[int]:
        return _with_prefix(list(self._tok.encode(text, add_special_tokens=False).ids), self._prefix)

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return str(self._tok.decode([int(t) for t in token_ids], skip_special_tokens=skip_special_tokens))


def load_tokenizer(model_dir_or_id: Union[str, os.PathLike[str]]) -> Any:
    """Load tokenizer from local dir or HF repo (`tokenizer.json` -> `tekken.json` -> fallback)."""
    p = Path(model_dir_or_id)
    if p.exists():
        base = p if p.is_dir() else p.parent
        for tj in (base / "tokenizer.json", base / "tokenizer-compat" / "tokenizer.json"):
            if tj.is_file():
                from tokenizers import Tokenizer  # type: ignore

                return _HFTokenizersAdapter(Tokenizer.from_file(str(tj)))
        tk = base / "tekken.json"
        if tk.is_file():
            return _TekkenAdapter(tk)
        return SimpleCharTokenizer()

    # Remote HF repo ID
    try:
        from huggingface_hub import hf_hub_download

        for fname in ("tokenizer.json", "tekken.json"):
            try:
                dl = hf_hub_download(str(model_dir_or_id), fname)
                if fname == "tokenizer.json":
                    from tokenizers import Tokenizer  # type: ignore

                    return _HFTokenizersAdapter(Tokenizer.from_file(dl))
                return _TekkenAdapter(Path(dl))
            except Exception:
                continue
    except Exception:
        pass
    return SimpleCharTokenizer()


# ---------------------------------------------------------------------------
# End-to-End `.trill` Converter (used by `trill convert`)
# ---------------------------------------------------------------------------

def convert_to_trill_cache(
    model_id_or_path: Union[str, os.PathLike[str]],
    output_path: Union[str, os.PathLike[str]],
    *,
    weight_scheme: str = "w4_g128",
    dense_scheme: str = "bf16",
    gptq_damp: float = 0.01,
    hot_slots_per_layer: Optional[int] = None,
    ple_cache_rows: int = 65536,
    arch: str = "auto",
) -> Dict[str, Any]:
    """Convert a local safetensors dir or HF repo ID into a packed ``.trill`` cache."""
    del gptq_damp  # Reserved for calibration pass
    p = Path(model_id_or_path)
    if not p.exists():
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(str(model_id_or_path))
        p = Path(local_dir)

    ckpt = load_hf_checkpoint(
        p,
        arch=arch,
        expert_scheme=weight_scheme if weight_scheme in ("w4_g128", "fp8_b128") else "w4_g128",
        dense_scheme=dense_scheme if dense_scheme in ("bf16", "int8_row") else "bf16",
        hot_slots_per_layer=hot_slots_per_layer,
        ple_cache_rows=ple_cache_rows,
        drop_cache=True,
    )

    # Optionally quantize remaining unquantized 2D linear weights when requested.
    if weight_scheme in ("w4_g128", "w2_g128", "int8_row") and ckpt.arch == "muse_glimmer":
        new_tensors = {}
        for k, v in ckpt.tensors.items():
            st_dt = ckpt.metadata.get("st_dtypes", {}).get(k)
            if isinstance(v, np.ndarray) and _should_quantize_dense(k, v, st_dt) and not _is_vision_key(k):
                f32 = (
                    (v.astype(np.uint32) << 16).view(np.float32)
                    if ckpt.metadata.get("st_dtypes", {}).get(k) == "BF16" and v.dtype == np.uint16
                    else v.astype(np.float32)
                )
                if weight_scheme == "w4_g128" and f32.shape[1] % 128 == 0:
                    new_tensors[k] = quantize_w4_g128(f32, use_gptq=False)
                elif weight_scheme == "w2_g128" and f32.shape[1] % 128 == 0:
                    new_tensors[k] = quantize_w2_g128(f32, use_gptq=False)
                elif weight_scheme == "int8_row":
                    new_tensors[k] = quantize_int8_row(f32)
                else:
                    new_tensors[k] = v
            else:
                new_tensors[k] = v
        ckpt.tensors = new_tensors

    out_p = Path(output_path)
    if out_p.suffix != ".trill":
        out_p = out_p / "model.trill"
    saved = save_trill_checkpoint(out_p, ckpt)
    return {
        "arch": ckpt.arch,
        "output_path": str(saved),
        "bytes": int(saved.stat().st_size),
        "num_tensors": len(ckpt.tensors),
        "num_mtp_tensors": len(ckpt.mtp_weights),
        "num_drafter_tensors": len(ckpt.drafter_weights),
        "has_ple_table": ckpt.ple_table is not None,
        "has_expert_tier": ckpt.expert_tier is not None,
    }


__all__ = [
    "SimpleCharTokenizer",
    "build_model_and_params",
    "load_tokenizer",
    "convert_to_trill_cache",
]
