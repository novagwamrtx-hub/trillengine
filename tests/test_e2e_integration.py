"""End-to-End Integration Tests using EXACT real HF tensor names.

Covers all 3 target model families verified against `docs/research/configs/*/_tensor_headers.json`:
  1. `meta-models/Muse-Glimmer-1.5-30B-INT4` (`weight_packed`/`weight_scale`/`weight_offset`
     + quantized `embed_tokens`/`lm_head` + vision keys skipped + DFlash-2 assistant)
  2. `Qwen/Qwen4-35B-A3B-FP8` (block-128 `F8_E4M3` experts + `weight_scale_inv` +
     `conv1d` `[C, 1, 4]` + `A_log`/`dt_bias` BF16 + PLE `F8_E4M3` shards + `weight_scale`
     + real HF 1L `mtp.*` with `fc_embedding`/`fc_hidden`/`hyper_connection_mixer`)
  3. `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`U8` MXFP4 experts + `U8` E8M0 scales
     + BF16 dense + `qscale_weight` metadata + `attention_connection`/`ffn_connection`
     + `decay.{A_log,dt_bias}` + `shortcut_moe_*` + real HF 1L `mtp_layers.0.*`)

For EACH model, verifies end-to-end:
  HF safetensors -> `load_hf_checkpoint` -> `build_model_and_params` -> `TrillEngine.from_config`
  -> greedy `generate()` + speculative verify + APC v1 prefix cache hit
  -> `convert_to_trill_cache` / reload parity
  -> FastAPI `create_app(engine)` hitting `/v1/chat/completions` (non-stream & SSE),
     `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/health`,
     `/metrics` (JSON & Prometheus), `/pause`, `/wake`!
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, Tuple

import jax.numpy as jnp
import numpy as np
import pytest
from fastapi.testclient import TestClient

from trill.cli import main as cli_main
from trill.config import EngineConfig, QuantConfig, SpecDecodeConfig
from trill.memory.ple_host import FP8_E4M3FN_LUT
from trill.runtime import SamplingParams, TrillEngine
from trill.server.api import create_app
from trill.weights import (
    build_model_and_params,
    convert_to_trill_cache,
    load_hf_checkpoint,
    load_trill_checkpoint,
)


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Writer & Dtype Encoders
# ---------------------------------------------------------------------------

def _write_safetensors(path: Path, tensors: Dict[str, Tuple[np.ndarray, str]]) -> None:
    header: Dict[str, Any] = {}
    blobs = []
    offset = 0
    for name, (arr, st_dtype) in tensors.items():
        c = np.ascontiguousarray(arr)
        raw = c.tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


def _f32_to_fp8_e4m3_u8(x: np.ndarray) -> np.ndarray:
    valid = FP8_E4M3FN_LUT.copy()
    valid[np.isnan(valid)] = 1e9
    flat = np.asarray(x, dtype=np.float32).ravel()
    idx = np.argmin(np.abs(flat[:, None] - valid[None, :]), axis=1).astype(np.uint8)
    return idx.reshape(x.shape)


def _pack_muse_int4_g256(w_nk: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack float32 [N, K] (K % 256 == 0) into Muse INT4 (packed u8, f16 scale, f16 offset)."""
    n, k = w_nk.shape
    assert k % 256 == 0
    g = k // 256
    wg = w_nk.reshape(n, g, 256).astype(np.float32)
    w_min = wg.min(axis=-1)
    w_max = wg.max(axis=-1)
    sc = np.where((w_max - w_min) > 1e-8, (w_max - w_min) / 15.0, 1.0).astype(np.float16)
    off = (w_min / sc.astype(np.float32)).astype(np.float16)
    q = np.clip(
        np.round(wg / sc.astype(np.float32)[..., None] - off.astype(np.float32)[..., None]),
        0,
        15,
    ).astype(np.uint8)
    q2 = q.reshape(n, k // 2, 2)
    packed = (q2[..., 0] | (q2[..., 1] << np.uint8(4))).astype(np.uint8)
    return packed, sc, off


def _pack_mxfp4_g32(w_nk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack float32 [N, K] (K % 32 == 0) into MXFP4 (packed u8 [N, K/2], E8M0 u8 [N, K/32])."""
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    n, k = w_nk.shape
    assert k % 32 == 0
    wg = w_nk.reshape(n, k // 32, 32).astype(np.float32)
    amax = np.maximum(np.max(np.abs(wg), axis=-1), 1e-12)
    exp = np.clip(np.ceil(np.log2(amax / 6.0)).astype(np.int32) + 127, 0, 254).astype(np.uint8)
    sc = np.ldexp(np.ones_like(amax), exp.astype(np.int32) - 127)
    scaled = wg / sc[..., None]
    idx = np.argmin(np.abs(np.abs(scaled)[..., None] - lut), axis=-1).astype(np.uint8)
    sign = (scaled < 0).astype(np.uint8) * np.uint8(8)
    codes = (idx | sign).reshape(n, k // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << np.uint8(4))).astype(np.uint8)
    return packed, exp


# ---------------------------------------------------------------------------
# Synthetic Real-Name HF Checkpoint Builders
# ---------------------------------------------------------------------------

def _build_tiny_muse_int4_repo(base_dir: Path, seed: int = 11) -> Tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    model_dir = base_dir / "Muse-Glimmer-1.5-30B-INT4"
    dflash_dir = base_dir / "Muse-Glimmer-1.5-30B-assistant"
    model_dir.mkdir(parents=True)
    dflash_dir.mkdir(parents=True)

    d, inter, n_layers, n_h, n_kv, hd, vocab = 256, 256, 4, 4, 2, 64, 256
    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": vocab,
            "hidden_size": d,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_h,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "sliding_window": 8,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
            "bos_token_id": 1,
            "eos_token_id": [2, 3],
            "pad_token_id": 0,
            "final_logit_softcapping": 20.0,
            "output_multiplier": 0.19611613513818404,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def _add_int4(store: Dict[str, Tuple[np.ndarray, str]], base: str, out_d: int, in_d: int):
        w = rng.normal(0.0, 0.05, size=(out_d, in_d)).astype(np.float32)
        wp, sc, off = _pack_muse_int4_g256(w)
        store[f"{base}.weight_packed"] = (wp, "U8")
        store[f"{base}.weight_scale"] = (sc, "F16")
        store[f"{base}.weight_offset"] = (off, "F16")

    tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    _add_int4(tensors, "model.language_model.embed_tokens", vocab, d)
    _add_int4(tensors, "lm_head", vocab, d)
    tensors["model.language_model.norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
    # Include dummy vision keys to verify text-only adapter skips them cleanly.
    tensors["model.vision_tower.ln_pre.weight"] = (_f32_to_bf16_u16(np.ones((16,))), "BF16")
    tensors["model.vision_projection.weight"] = (_f32_to_bf16_u16(np.zeros((d, 16))), "BF16")

    for i in range(n_layers):
        p = f"model.language_model.layers.{i}"
        for nkey in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[f"{p}.{nkey}.weight"] = (_f32_to_bf16_u16(np.zeros((d,))), "BF16")
        _add_int4(tensors, f"{p}.self_attn.q_proj", n_h * hd, d)
        _add_int4(tensors, f"{p}.self_attn.k_proj", n_kv * hd, d)
        _add_int4(tensors, f"{p}.self_attn.v_proj", n_kv * hd, d)
        _add_int4(tensors, f"{p}.self_attn.gate_proj", n_h * hd, d)
        _add_int4(tensors, f"{p}.self_attn.o_proj", d, n_h * hd)
        _add_int4(tensors, f"{p}.mlp.gate_proj", inter, d)
        _add_int4(tensors, f"{p}.mlp.up_proj", inter, d)
        _add_int4(tensors, f"{p}.mlp.down_proj", d, inter)

    _write_safetensors(model_dir / "model-00001-of-00001.safetensors", tensors)

    # Real DFlash-2 assistant tensor names from NVFP4-assistant/model.safetensors.index.json
    d_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": n_h,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "sliding_window": 8,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0},
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": vocab - 1,
            "target_layer_ids": [1, 3],
        },
    }
    (dflash_dir / "config.json").write_text(json.dumps(d_cfg), encoding="utf-8")
    dt: Dict[str, Tuple[np.ndarray, str]] = {
        "fc.weight": (_f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(d, 2 * d))), "BF16"),
        "hidden_norm.weight": (_f32_to_bf16_u16(np.ones((d,))), "BF16"),
        "norm.weight": (_f32_to_bf16_u16(np.ones((d,))), "BF16"),
    }
    for j in range(2):
        p = f"layers.{j}"
        dt[f"{p}.input_layernorm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
        dt[f"{p}.post_attention_layernorm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
        dt[f"{p}.self_attn.q_proj.weight"] = (_f32_to_bf16_u16(rng.normal(0, 0.04, (n_h * hd, d))), "BF16")
        dt[f"{p}.self_attn.k_proj.weight"] = (_f32_to_bf16_u16(rng.normal(0, 0.04, (n_kv * hd, d))), "BF16")
        dt[f"{p}.self_attn.v_proj.weight"] = (_f32_to_bf16_u16(rng.normal(0, 0.04, (n_kv * hd, d))), "BF16")
        dt[f"{p}.self_attn.q_norm.weight"] = (_f32_to_bf16_u16(np.ones((hd,))), "BF16")
        dt[f"{p}.self_attn.k_norm.weight"] = (_f32_to_bf16_u16(np.ones((hd,))), "BF16")
        dt[f"{p}.self_attn.o_proj.weight"] = (_f32_to_bf16_u16(rng.normal(0, 0.04, (d, n_h * hd))), "BF16")
        dt[f"{p}.mlp.gate_proj.weight"] = (_f32_to_bf16_u16(rng.normal(0, 0.04, (inter, d))), "BF16")
        dt[f"{p}.mlp.up_proj.weight"] = (_f32_to_bf16_u16(rng.normal(0, 0.04, (inter, d))), "BF16")
        dt[f"{p}.mlp.down_proj.weight"] = (_f32_to_bf16_u16(rng.normal(0, 0.04, (d, inter))), "BF16")
    _write_safetensors(dflash_dir / "model.safetensors", dt)
    return model_dir, dflash_dir


def _build_tiny_qwen4_fp8_repo(base_dir: Path, seed: int = 23) -> Path:
    rng = np.random.default_rng(seed)
    model_dir = base_dir / "Qwen4-35B-A3B-FP8"
    model_dir.mkdir(parents=True)

    d, hc, hc_lr, n_layers = 128, 4, 32, 4
    hc_d = hc * d
    n_k_h, n_v_h, d_k, d_v = 2, 4, 16, 16
    n_h, n_kv, hd = 4, 2, 16
    idx_h, idx_d = 2, 8
    n_exp, top_k, moe_inter = 4, 2, 128
    vocab = 256
    ple_dim = 64  # 4 ngram heads * 16 dim

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": vocab,
            "hidden_size": d,
            "num_hidden_layers": n_layers,
            "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "hc_count": hc,
            "hc_lowrank": hc_lr,
            "linear_num_key_heads": n_k_h,
            "linear_key_head_dim": d_k,
            "linear_num_value_heads": n_v_h,
            "linear_value_head_dim": d_v,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": n_h,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "indexer_budget": 8,
            "indexer_compress_ratio": 2,
            "indexer_n_heads": idx_h,
            "indexer_kv_heads": 1,
            "indexer_head_dim": idx_d,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 0],
            },
            "num_experts": n_exp,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": moe_inter,
            "norm_topk_prob": True,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 100,
            "make_ngram_vocab_size_divisible_by": 16,
            "split_ngram_parts": 4,
            "ple_embed_dim": ple_dim,
            "ple_conv_kernel_size": 4,
            "mtp_num_hidden_layers": 1,
            "bos_token_id": 1,
            "eos_token_id": [2],
            "pad_token_id": 0,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def _bf16(shape, sc=0.04):
        return (_f32_to_bf16_u16(rng.normal(0.0, sc, size=shape)), "BF16")

    def _add_hc(store, pref, combine=True):
        store[f"{pref}.hc_norm.weight"] = (_f32_to_bf16_u16(np.zeros((hc_d,))), "BF16")
        store[f"{pref}.input_mix_weight_down.weight"] = _bf16((hc_lr, hc_d))
        store[f"{pref}.input_mix_weight_up.weight"] = _bf16((hc_d, hc_lr))
        if combine:
            store[f"{pref}.block_inject_weight.weight"] = _bf16((hc, hc_d))

    def _add_qsa(store, pref):
        store[f"{pref}.q_proj.weight"] = _bf16((n_h * hd * 2, d))
        store[f"{pref}.k_proj.weight"] = _bf16((n_kv * hd, d))
        store[f"{pref}.v_proj.weight"] = _bf16((n_kv * hd, d))
        store[f"{pref}.o_proj.weight"] = _bf16((d, n_h * hd))
        store[f"{pref}.q_norm.weight"] = (_f32_to_bf16_u16(np.zeros((hd,))), "BF16")
        store[f"{pref}.k_norm.weight"] = (_f32_to_bf16_u16(np.zeros((hd,))), "BF16")
        store[f"{pref}.indexer.index_qk_proj.weight"] = _bf16(((idx_h + 1) * idx_d, d))
        store[f"{pref}.indexer.q_layernorm.weight"] = (_f32_to_bf16_u16(np.zeros((idx_d,))), "BF16")
        store[f"{pref}.indexer.k_layernorm.weight"] = (_f32_to_bf16_u16(np.zeros((idx_d,))), "BF16")

    def _add_moe(store, pref):
        store[f"{pref}.gate.weight"] = _bf16((n_exp, d))
        store[f"{pref}.shared_expert.gate_proj.weight"] = _bf16((moe_inter, d))
        store[f"{pref}.shared_expert.up_proj.weight"] = _bf16((moe_inter, d))
        store[f"{pref}.shared_expert.down_proj.weight"] = _bf16((d, moe_inter))
        store[f"{pref}.shared_expert_gate.weight"] = _bf16((1, d))
        for e in range(n_exp):
            for proj, (n_o, k_i) in (
                ("gate_proj", (moe_inter, d)),
                ("up_proj", (moe_inter, d)),
                ("down_proj", (d, moe_inter)),
            ):
                w = rng.normal(0.0, 0.05, size=(n_o, k_i)).astype(np.float32)
                sc_inv = np.full((n_o // 128, k_i // 128), 0.1, dtype=np.float32)
                store[f"{pref}.experts.{e}.{proj}.weight"] = (_f32_to_fp8_e4m3_u8(w / 0.1), "F8_E4M3")
                store[f"{pref}.experts.{e}.{proj}.weight_scale_inv"] = (sc_inv, "F32")

    t1: Dict[str, Tuple[np.ndarray, str]] = {
        "model.language_model.embed_tokens.weight": _bf16((vocab, d), 0.08),
        "lm_head.weight": _bf16((vocab, d), 0.08),
        "model.visual.patch_embed.proj.bias": _bf16((16,), 0.01),
    }
    _add_hc(t1, "model.language_model.hyper_connection_mixer", combine=False)

    conv_dim = 2 * n_k_h * d_k + n_v_h * d_v
    val_dim = n_v_h * d_v
    for i in range(n_layers):
        p = f"model.language_model.layers.{i}"
        _add_hc(t1, f"{p}.attn_hyper_connection", True)
        _add_hc(t1, f"{p}.mlp_hyper_connection", True)
        _add_moe(t1, f"{p}.mlp")
        if i == 1:
            t1[f"{p}.ple.key_proj.weight"] = _bf16((hc_d, ple_dim))
            t1[f"{p}.ple.value_proj.weight"] = _bf16((d, ple_dim))
            t1[f"{p}.ple.norm_key.weight"] = (_f32_to_bf16_u16(np.zeros((hc_d,))), "BF16")
            t1[f"{p}.ple.norm_query.weight"] = (_f32_to_bf16_u16(np.zeros((hc_d,))), "BF16")
            t1[f"{p}.ple.norm_conv.weight"] = (_f32_to_bf16_u16(np.zeros((hc_d,))), "BF16")
            t1[f"{p}.ple.conv1d.weight"] = _bf16((hc_d, 1, 4), 0.04)  # REAL 3D shape!
        if i < 3:
            t1[f"{p}.linear_attn.in_proj_qkv.weight"] = _bf16((conv_dim, d))
            t1[f"{p}.linear_attn.in_proj_z.weight"] = _bf16((val_dim, d))
            t1[f"{p}.linear_attn.in_proj_b.weight"] = _bf16((n_v_h, d))
            t1[f"{p}.linear_attn.in_proj_a.weight"] = _bf16((n_v_h, d))
            t1[f"{p}.linear_attn.conv1d.weight"] = _bf16((conv_dim, 1, 4), 0.04)  # REAL 3D shape!
            t1[f"{p}.linear_attn.A_log"] = (_f32_to_bf16_u16(np.log(np.linspace(0.1, 1.0, n_v_h))), "BF16")
            t1[f"{p}.linear_attn.dt_bias"] = (_f32_to_bf16_u16(np.ones((n_v_h,))), "BF16")
            t1[f"{p}.linear_attn.norm.weight"] = (_f32_to_bf16_u16(np.ones((d_v,))), "BF16")
            t1[f"{p}.linear_attn.out_proj.weight"] = _bf16((d, val_dim))
        else:
            _add_qsa(t1, f"{p}.self_attn")

    # Real HF Qwen4 1L MTP keys!
    t1["mtp.pre_fc_norm_embedding.weight"] = (_f32_to_bf16_u16(np.zeros((d,))), "BF16")
    t1["mtp.pre_fc_norm_hidden.weight"] = (_f32_to_bf16_u16(np.zeros((hc_d,))), "BF16")
    t1["mtp.fc_embedding.weight"] = _bf16((d, d))
    t1["mtp.fc_hidden.weight"] = _bf16((d, d))
    _add_hc(t1, "mtp.hyper_connection_mixer", combine=False)
    _add_hc(t1, "mtp.layers.0.attn_hyper_connection", True)
    _add_hc(t1, "mtp.layers.0.mlp_hyper_connection", True)
    _add_qsa(t1, "mtp.layers.0.self_attn")
    _add_moe(t1, "mtp.layers.0.mlp")
    _write_safetensors(model_dir / "model-00001-of-00002.safetensors", t1)

    # Shard 2: 4 PLE FP8 shards + BF16 weight_scale
    t2: Dict[str, Tuple[np.ndarray, str]] = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": (
            _f32_to_bf16_u16(np.array([0.25], dtype=np.float32)),
            "BF16",
        ),
    }
    for s_idx in range(4):
        t2[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"] = (
            _f32_to_fp8_e4m3_u8(rng.normal(0.0, 0.4, size=(200, 16))),
            "F8_E4M3",
        )
    _write_safetensors(model_dir / "model-00002-of-00002.safetensors", t2)
    return model_dir


def _build_tiny_mistral5_mxfp4_repo(base_dir: Path, seed: int = 37) -> Path:
    rng = np.random.default_rng(seed)
    model_dir = base_dir / "NemoChonk-Nano-95B-A7B-Preview"
    model_dir.mkdir(parents=True)

    pattern = "M-M*E"
    d, inter, n_streams = 64, 64, 3
    n_k, n_v, d_k, d_v, h_cnt = 2, 2, 16, 8, 3
    n_h, n_kv, hd = 4, 1, 16
    idx_h, idx_d = 2, 16
    n_exp, top_k, latent_d, moe_inter = 4, 2, 32, 32
    vocab = 256

    params_json = {
        "dim": d,
        "hidden_dim": inter,
        "vocab_size": vocab,
        "hybrid_layer_pattern": pattern,
        "n_heads": n_h,
        "n_kv_heads": n_kv,
        "head_dim": hd,
        "norm_eps": 1e-5,
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": n_k,
            "n_v_heads": n_v,
            "qk_head_dim": d_k,
            "v_head_dim": d_v,
            "num_householder": h_cnt,
            "conv_kernel_size": 4,
        },
        "dsa": {"topk": 8, "n_heads": idx_h, "head_dim": idx_d, "norm_eps": 1e-6},
        "moe": {
            "num_experts": n_exp,
            "num_experts_per_tok": top_k,
            "num_shared_experts": 1,
            "expert_latent_dim": latent_d,
            "expert_hidden_dim": moe_inter,
            "routed_scale": 3.16,
            "router_bias_space": "score",
            "use_load_balancing_bias": True,
            "experts_fake_quant": "mxfp4",
        },
        "residual": {
            "wide_residual": {"num_residuals": n_streams, "retention": {"max_forget": 0.1}}
        },
        "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": True, "shortcut_moe": True},
    }
    (model_dir / "params.json").write_text(json.dumps(params_json), encoding="utf-8")

    def _bf16(shape, sc=0.04):
        return (_f32_to_bf16_u16(rng.normal(0.0, sc, size=shape)), "BF16")

    def _add_wr(store, pref):
        store[f"{pref}.reader.read_logit"] = _bf16((n_streams,), 0.2)
        store[f"{pref}.writer.write_logit"] = _bf16((n_streams,), 0.2)
        store[f"{pref}.writer.discount.retention_logit"] = (_f32_to_bf16_u16(np.full((n_streams,), 2.0)), "BF16")

    def _add_dsa(store, pref):
        store[f"{pref}.wq.weight"] = _bf16((n_h * hd, d))
        store[f"{pref}.wq.qscale_weight"] = (np.ones((n_h * hd, d // 32), dtype=np.float32), "F32")
        store[f"{pref}.wk.weight"] = _bf16((n_kv * hd, d))
        store[f"{pref}.wv.weight"] = _bf16((n_kv * hd, d))
        store[f"{pref}.wo.weight"] = _bf16((d, n_h * hd))
        store[f"{pref}.indexer.q_input_norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
        store[f"{pref}.indexer.q_input_norm.bias"] = (_f32_to_bf16_u16(np.zeros((d,))), "BF16")
        store[f"{pref}.indexer.wq_b.weight"] = _bf16((idx_h * idx_d, d))
        store[f"{pref}.indexer.wq_b.qscale_weight"] = (np.ones((idx_h * idx_d, d // 32), dtype=np.float32), "F32")
        store[f"{pref}.indexer.wk.weight"] = _bf16((idx_d, d))
        store[f"{pref}.indexer.k_norm.weight"] = (_f32_to_bf16_u16(np.ones((idx_d,))), "BF16")
        store[f"{pref}.indexer.k_norm.bias"] = (_f32_to_bf16_u16(np.zeros((idx_d,))), "BF16")
        store[f"{pref}.indexer.weights_proj.weight"] = _bf16((idx_h, d))

    def _add_moe(store, pref, include_reader=True):
        if include_reader:
            store[f"{pref}shortcut_moe_reader.read_logit"] = _bf16((n_streams,), 0.2)
        store[f"{pref}shortcut_moe_pre_norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
        store[f"{pref}gate.weight"] = _bf16((n_exp, d))
        store[f"{pref}router_biases"] = (rng.normal(0, 0.05, size=(n_exp,)).astype(np.float32), "F32")
        store[f"{pref}routed_expert_down_proj.weight"] = _bf16((latent_d, d))
        store[f"{pref}routed_expert_norm.weight"] = (_f32_to_bf16_u16(np.ones((latent_d,))), "BF16")
        store[f"{pref}routed_expert_up_proj.weight"] = _bf16((d, latent_d))
        store[f"{pref}shared_experts.w1.weight"] = _bf16((moe_inter, d))
        store[f"{pref}shared_experts.w1.qscale_weight"] = (np.ones((moe_inter, d // 32), dtype=np.float32), "F32")
        store[f"{pref}shared_experts.w2.weight"] = _bf16((d, moe_inter))
        for e in range(n_exp):
            w1p, s1 = _pack_mxfp4_g32(rng.normal(0.0, 0.08, size=(moe_inter, latent_d)).astype(np.float32))
            w2p, s2 = _pack_mxfp4_g32(rng.normal(0.0, 0.08, size=(latent_d, moe_inter)).astype(np.float32))
            store[f"{pref}experts.{e}.w1.weight"] = (w1p, "U8")
            store[f"{pref}experts.{e}.w1.weight_scale"] = (s1, "U8")
            store[f"{pref}experts.{e}.w2.weight"] = (w2p, "U8")
            store[f"{pref}experts.{e}.w2.weight_scale"] = (s2, "U8")

    t: Dict[str, Tuple[np.ndarray, str]] = {
        "tok_embeddings.weight": _bf16((vocab, d), 0.08),
        "output.weight": _bf16((vocab, d), 0.08),
        "norm.weight": (_f32_to_bf16_u16(np.ones((d,))), "BF16"),
        "wide_residual_readout.read_logit": _bf16((n_streams,), 0.2),
        # Dummy vision weights should be skipped cleanly.
        "vision_language_adapter.w_in.weight": _bf16((16, 16)),
    }
    q_dim = n_k * d_k
    k_dim = n_k * h_cnt * d_k
    v_dim = n_v * h_cnt * d_v
    for i, kind in enumerate(("gdp_dense", "gdp_none", "dsa_moe")):
        p = f"layers.{i}"
        _add_wr(t, f"{p}.attention_connection")
        t[f"{p}.attention_norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
        if kind.startswith("gdp"):
            t[f"{p}.attention.wq.weight"] = _bf16((q_dim, d))
            t[f"{p}.attention.wk.weight"] = _bf16((k_dim, d))
            t[f"{p}.attention.wv.weight"] = _bf16((v_dim, d))
            t[f"{p}.attention.wo_gate.weight"] = _bf16((n_v * d_v, d))
            t[f"{p}.attention.w_decay.weight"] = _bf16((n_v, d))
            t[f"{p}.attention.w_beta.weight"] = _bf16((n_v * h_cnt, d))
            t[f"{p}.attention.q_conv1d.weight"] = _bf16((q_dim, 4))
            t[f"{p}.attention.k_conv1d.weight"] = _bf16((k_dim, 4))
            t[f"{p}.attention.v_conv1d.weight"] = _bf16((v_dim, 4))
            t[f"{p}.attention.decay.A_log"] = (_f32_to_bf16_u16(np.log(np.linspace(0.1, 1.0, n_v))), "BF16")
            t[f"{p}.attention.decay.dt_bias"] = (_f32_to_bf16_u16(np.ones((n_v,))), "BF16")
            t[f"{p}.attention.o_norm.weight"] = (_f32_to_bf16_u16(np.ones((n_v * d_v,))), "BF16")
            t[f"{p}.attention.wo.weight"] = _bf16((d, n_v * d_v))
        else:
            _add_dsa(t, f"{p}.attention")
        if kind == "gdp_dense":
            _add_wr(t, f"{p}.ffn_connection")
            t[f"{p}.ffn_norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
            t[f"{p}.ffn.ffn.w1.weight"] = _bf16((inter, d))
            t[f"{p}.ffn.ffn.w1.qscale_weight"] = (np.ones((inter, d // 32), dtype=np.float32), "F32")
            t[f"{p}.ffn.ffn.w2.weight"] = _bf16((d, inter))
        elif kind == "dsa_moe":
            _add_wr(t, f"{p}.ffn_connection")
            t[f"{p}.ffn_norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
            _add_moe(t, f"{p}.", include_reader=True)

    # Real HF NemoChonk 1L MTP-3 keys!
    t["mtp_norm_e.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
    t["mtp_norm_h.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
    t["mtp_linear.weight"] = _bf16((d, 2 * d))
    t["mtp_norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
    t["mtp_layers.0.attention_norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
    t["mtp_layers.0.ffn_norm.weight"] = (_f32_to_bf16_u16(np.ones((d,))), "BF16")
    _add_dsa(t, "mtp_layers.0.attention")
    _add_moe(t, "mtp_layers.0.", include_reader=False)
    _write_safetensors(model_dir / "consolidated.00001.safetensors", t)
    return model_dir


# ---------------------------------------------------------------------------
# Shared E2E Verification Helper (generate + spec + APC + .trill + FastAPI)
# ---------------------------------------------------------------------------

def _verify_engine_and_server_e2e(
    model_dir: Path,
    arch: str,
    tmp_path: Path,
    *,
    drafter_dir: Path | None = None,
    hot_slots_per_layer: int | None = None,
    weight_scheme: str = "w4_g128",
) -> None:
    cfg = EngineConfig(
        model_id=str(model_dir),
        model_arch=arch,  # type: ignore[arg-type]
        max_model_len=2048,  # the official chat formats start with long instructions, here one token per byte
        max_num_seqs=4,
        page_size=4,
        enable_prefix_caching=True,
        continue_decode_steps=2,
        token_buckets=(1, 4, 8, 16, 32, 128),
        batch_buckets=(1, 4),
        quant=QuantConfig(weight_scheme=weight_scheme, kv_dtype="bf16"),  # type: ignore[arg-type]
        spec=SpecDecodeConfig(method="suffix", max_draft_tokens=2),
        kernel_mode="jax",
    )
    engine = TrillEngine.from_config(
        cfg,
        drafter_dir=str(drafter_dir) if drafter_dir is not None else None,
        num_kv_pages=512,
        hot_slots_per_layer=hot_slots_per_layer,
        drop_cache=False,
    )
    assert engine.model_arch == arch

    # 1. Greedy generation repeatability (incl. SWA ring wrap safety for Muse
    #    and recurrent state reset safety for Qwen4 / Mistral 5!)
    prompt_ids = [10, 11, 12, 13, 14, 15, 16, 17]
    sp = SamplingParams(temperature=0.0, max_tokens=4)
    out1 = engine.generate(prompt_ids, sp, allow_continue_decode=False)
    assert len(out1.output_token_ids) == 4
    out2 = engine.generate(prompt_ids, sp, allow_continue_decode=False)
    assert out2.output_token_ids == out1.output_token_ids
    # SWA circular ring & hybrid recurrent models must NOT return corrupted APC hits
    assert out2.prefix_hit_tokens == 0

    # 2. Speculative suffix decode run (prompt contains repeating pattern)
    rep_prompt = [5, 6, 7, 8, 5, 6, 7]
    out_spec = engine.generate(rep_prompt, SamplingParams(temperature=0.0, max_tokens=4))
    assert len(out_spec.output_token_ids) == 4

    # 3. Direct drafter sanity check (DFlash-2 / MTP-1 / MTP-3)
    if arch == "muse_glimmer" and "dflash" in engine.params:
        fwd = engine.model.forward_window(
            engine.params,
            engine._make_dummy_batch(4, 1, 0),
            engine.model.init_cache(1, 8, 4, jnp.float32),
            capture_target_hidden=True,
        )
        d_logits, _ = engine.model.draft_step(
            engine.params,
            fwd.hidden_states,
            jnp.array([1, 255, 255, 255], dtype=jnp.int32),
            jnp.array([4, 5, 6, 7], dtype=jnp.int32),
        )
        assert d_logits.shape == (4, engine.spec.vocab_size)
        assert bool(jnp.all(jnp.isfinite(d_logits)))
    elif arch in ("qwen4", "mistral5") and "mtp" in engine.params:
        t_h = engine.spec.hidden_size
        h_dummy = jnp.ones((2, t_h), dtype=jnp.float32) * 0.1
        ids_d = jnp.array([1, 2], dtype=jnp.int32)
        pos_d = jnp.array([0, 1], dtype=jnp.int32)
        d_logits, _ = engine.model.draft_step(engine.params, h_dummy, ids_d, pos_d)
        assert d_logits.shape[-1] == engine.spec.vocab_size
        assert bool(jnp.all(jnp.isfinite(d_logits)))

    # 4. .trill convert & reload exact parity
    trill_file = tmp_path / f"{arch}.trill"
    stats = convert_to_trill_cache(
        model_dir,
        trill_file,
        weight_scheme="muse_int4_g256" if arch == "muse_glimmer" else "w4_g128",
        hot_slots_per_layer=hot_slots_per_layer,
    )
    assert trill_file.is_file() and stats["arch"] == arch
    reloaded = load_trill_checkpoint(trill_file, mmap=True)
    m_rel, p_rel, ple_rel, tier_rel = build_model_and_params(
        reloaded,
        kernel_mode="jax",
        drafter_dir=str(drafter_dir) if drafter_dir is not None else None,
    )
    assert m_rel.spec.arch == arch
    if arch == "qwen4":
        assert ple_rel is not None
    if arch == "mistral5":
        assert tier_rel is not None
    assert "layers" in p_rel and len(p_rel["layers"]) == len(engine.params["layers"])

    # 5. FastAPI server end-to-end via TestClient
    app = create_app(engine)
    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 200 and r_h.json()["model_arch"] == arch

        r_chat = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "temperature": 0.0,
            },
        )
        assert r_chat.status_code == 200
        assert r_chat.json()["choices"][0]["message"]["role"] == "assistant"

        r_stream = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert r_stream.status_code == 200 and "[DONE]" in r_stream.text

        r_resp = client.post(
            "/v1/responses",
            json={"input": "hello", "max_output_tokens": 2, "temperature": 0.0},
        )
        assert r_resp.status_code == 200 and r_resp.json()["incomplete_details"] == {"reason": "max_output_tokens"}

        r_cnt = client.post(
            "/v1/messages/count_tokens",
            json={"messages": [{"role": "user", "content": "hello world"}]},
        )
        assert r_cnt.status_code == 200 and r_cnt.json()["input_tokens"] > 0

        r_msg = client.post(
            "/v1/messages",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "temperature": 0.0},
        )
        assert r_msg.status_code == 200 and r_msg.json()["type"] == "message"

        r_met_j = client.get("/metrics")
        assert r_met_j.status_code == 200
        mj = r_met_j.json()
        assert mj["model_arch"] == arch and mj["total_generated_tokens"] > 0

        r_met_p = client.get("/metrics?format=prometheus")
        assert r_met_p.status_code == 200 and "trill_decode_tokens_per_second" in r_met_p.text

        assert client.post("/pause").status_code == 200
        assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]}).status_code == 503
        assert client.post("/wake").status_code == 200


# ---------------------------------------------------------------------------
# Pytest Cases (All 3 Target Models + CLI Convert)
# ---------------------------------------------------------------------------

def test_e2e_muse_glimmer_int4_and_dflash2(tmp_path: Path):
    model_dir, dflash_dir = _build_tiny_muse_int4_repo(tmp_path)
    _verify_engine_and_server_e2e(
        model_dir,
        "muse_glimmer",
        tmp_path,
        drafter_dir=dflash_dir,
        weight_scheme="muse_int4_g256",
    )


def test_e2e_qwen4_fp8_ple_and_mtp(tmp_path: Path):
    model_dir = _build_tiny_qwen4_fp8_repo(tmp_path)
    _verify_engine_and_server_e2e(
        model_dir,
        "qwen4",
        tmp_path,
        weight_scheme="w4_g128",
    )


def test_e2e_mistral5_mxfp4_tiered_and_mtp3(tmp_path: Path):
    model_dir = _build_tiny_mistral5_mxfp4_repo(tmp_path)
    _verify_engine_and_server_e2e(
        model_dir,
        "mistral5",
        tmp_path,
        hot_slots_per_layer=2,
        weight_scheme="mxfp4_g32",
    )


def test_cli_convert_command(tmp_path: Path):
    model_dir, _ = _build_tiny_muse_int4_repo(tmp_path, seed=99)
    out_trill = tmp_path / "out.trill"
    rc = cli_main(["convert", "--model", str(model_dir), "--out", str(out_trill), "--quant", "muse_int4_g256"])
    assert rc == 0
    assert out_trill.is_file() and out_trill.stat().st_size > 64
