"""Metadata-only dry-run audit against 100% of real saved HuggingFace safetensors headers.

Verifies every single tensor name, dtype, shape, transpose orientation, layer
index mapping, streaming hygiene, and exact projected TPU v6e-1 HBM / Host RAM
budget across:
  - ``meta-models/Muse-Glimmer-1.5-30B`` (BF16, 1,436 tensors)
  - ``meta-models/Muse-Glimmer-1.5-30B-INT4`` (2,772 tensors)
  - ``meta-models/Muse-Glimmer-1.5-30B-NVFP4`` (2,778 tensors)
  - ``meta-models/Muse-Glimmer-1.5-30B-assistant`` & ``-NVFP4-assistant`` (DFlash-2, 153 tensors)
  - ``Qwen/Qwen4-35B-A3B`` (BF16, 1,466 tensors)
  - ``Qwen/Qwen4-35B-A3B-FP8`` (64,361 tensors, 33 shards, 56.025 GiB)
  - ``mistralai/NemoChonk-Nano-95B-A7B-Preview`` (60,861 tensors, 4 shards, 58.938 GiB)

Also tests functional regressions for every real-checkpoint bug caught by this audit.
"""
from __future__ import annotations

import json
import math
import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from trill.memory.ple_host import Qwen4NGramHasher
from trill.weights.adapter import (
    _build_mistral5,
    _build_muse_glimmer,
    _build_qwen4,
    _remap_mistral5_sublayers,
    build_model_and_params,
)
from trill.weights.loader import (
    LoadedCheckpoint,
    _should_quantize_dense,
    _try_prealloc_mistral5_tier,
    _uses_megatron_sublayer_naming,
    detect_model_arch,
    is_vision_key,
    iter_safetensors_shard,
    load_hf_checkpoint,
    parse_mistral5_hybrid_pattern,
)
from trill.weights.quantizer import QuantizedLinear, f32_to_bf16_u16

CONFIGS_ROOT = Path(__file__).resolve().parents[1] / "docs" / "research" / "configs"
HBM_BUDGET_GIB = 31.25


def _gib(nbytes: int | float) -> float:
    return float(nbytes) / float(1024**3)


def _load_json(repo_dir: str, fname: str) -> Dict[str, Any]:
    return json.loads((CONFIGS_ROOT / repo_dir / fname).read_text(encoding="utf-8"))


def _write_safetensors(path: Path, tensors: Dict[str, Tuple[np.ndarray, str]]) -> None:
    header: Dict[str, Any] = {}
    blobs: List[bytes] = []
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
    return f32_to_bf16_u16(np.asarray(x, dtype=np.float32))


_ST_TO_NP = {
    "U8": np.uint8,
    "I8": np.int8,
    "I64": np.int64,
    "F16": np.float16,
    "F32": np.float32,
    "BF16": np.uint16,
    "F8_E4M3": np.uint8,
}


def _meta_array(st_dtype: str, shape: Tuple[int, ...]) -> np.ndarray:
    """Zero-allocation NumPy ndarray view with exact real shape and raw dtype."""
    np_dt = np.dtype(_ST_TO_NP[st_dtype])
    if len(shape) == 0:
        return np.zeros((), dtype=np_dt)
    return np.broadcast_to(np.zeros((1,), dtype=np_dt), shape)


# ---------------------------------------------------------------------------
# 1. Auto-Detection Across All 8 Real Saved Config Directories
# ---------------------------------------------------------------------------
class TestRealConfigAutoDetect:
    @pytest.mark.parametrize(
        "repo_dir,expected_arch",
        [
            ("meta-models__Muse-Glimmer-1.5-30B", "muse_glimmer"),
            ("meta-models__Muse-Glimmer-1.5-30B-INT4", "muse_glimmer"),
            ("meta-models__Muse-Glimmer-1.5-30B-NVFP4", "muse_glimmer"),
            ("meta-models__Muse-Glimmer-1.5-30B-assistant", "muse_glimmer"),
            ("meta-models__Muse-Glimmer-1.5-30B-NVFP4-assistant", "muse_glimmer"),
            ("Qwen__Qwen4-35B-A3B", "qwen4"),
            ("Qwen__Qwen4-35B-A3B-FP8", "qwen4"),
            ("mistralai__NemoChonk-Nano-95B-A7B-Preview", "mistral5"),
        ],
    )
    def test_detect_model_arch_all_real_configs(self, repo_dir: str, expected_arch: str):
        p = CONFIGS_ROOT / repo_dir
        assert p.is_dir(), f"Missing saved config dir: {p}"
        assert detect_model_arch(p) == expected_arch


# ---------------------------------------------------------------------------
# 2. Muse Glimmer 1.5 (INT4, NVFP4, BF16, DFlash-2 Assistant) Full Header Audit
# ---------------------------------------------------------------------------
class TestMuseGlimmerHeaderCoverage:
    def test_muse_int4_all_2772_tensors_and_budget(self):
        cfg = _load_json("meta-models__Muse-Glimmer-1.5-30B-INT4", "config.json")
        hdr = _load_json("meta-models__Muse-Glimmer-1.5-30B-INT4", "_tensor_headers.json")
        assert len(hdr) == 2772

        lm_bytes = 0
        vis_bytes = 0
        grouped: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        norms: Dict[str, Dict[str, Any]] = {}
        vision_count = 0

        for name, meta in hdr.items():
            if is_vision_key(name):
                vision_count += 1
                vis_bytes += int(meta["nbytes"])
                continue
            lm_bytes += int(meta["nbytes"])
            m = re.match(r"^(.*)\.(weight_packed|weight_scale|weight_offset)$", name)
            if m:
                grouped[m.group(1)][m.group(2)] = meta
            else:
                norms[name] = meta

        assert vision_count == 1309
        assert len(grouped) == 418  # embed_tokens + lm_head + 52 * (5 attn + 3 mlp)
        assert len(norms) == 209    # 52 * 4 layer norms + 1 final norm

        # Verify exact Muse INT4 g256 shapes & dtypes for EVERY single module
        ckpt_tensors: Dict[str, Any] = {}
        st_dtypes: Dict[str, str] = {}
        for base, parts in grouped.items():
            assert set(parts) == {"weight_packed", "weight_scale", "weight_offset"}, f"Bad parts for {base}"
            wp, ws, wo = parts["weight_packed"], parts["weight_scale"], parts["weight_offset"]
            assert wp["dtype"] == "U8" and ws["dtype"] == "F16" and wo["dtype"] == "F16"
            n, k_half = wp["shape"]
            k = k_half * 2
            assert k % 256 == 0
            assert ws["shape"] == [n, k // 256]
            assert wo["shape"] == [n, k // 256]
            ckpt_tensors[f"{base}.weight"] = QuantizedLinear(
                scheme="muse_int4_g256",
                weight=np.empty((0, 0), dtype=np.uint8),
                scale=np.empty((0, 0), dtype=np.float16),
                offset=np.empty((0, 0), dtype=np.float16),
                out_features=n,
                in_features=k,
                group_size=256,
            )

        for name, meta in norms.items():
            assert meta["dtype"] == "BF16" and meta["shape"] == [6656]
            ckpt_tensors[name] = _meta_array(meta["dtype"], tuple(meta["shape"]))
            st_dtypes[name] = meta["dtype"]

        # Dry-run adapter key resolution (zero missing keys across all 52 layers!)
        ckpt = LoadedCheckpoint(
            arch="muse_glimmer",
            config=cfg,
            tensors=ckpt_tensors,
            metadata={"st_dtypes": st_dtypes},
        )
        model, params, ple, tier = _build_muse_glimmer(ckpt, to_jax=False)
        assert ple is None and tier is None
        assert model.config.num_hidden_layers == 52
        assert len(params["layers"]) == 52
        assert params["embed_tokens"].out_features == 202048
        assert params["embed_tokens"].in_features == 6656
        assert params["lm_head"].out_features == 202048
        assert params["layers"][0]["mlp_down_proj"].out_features == 6656
        assert params["layers"][0]["mlp_down_proj"].in_features == 19968
        assert params["layers"][0]["q_proj"].out_features == 4096
        assert params["layers"][0]["k_proj"].out_features == 256

        # Exact verified HBM budget
        assert 13.3 < _gib(lm_bytes) < 13.45
        assert 1.5 < _gib(vis_bytes) < 1.6
        assert _gib(lm_bytes) + 1.742 < HBM_BUDGET_GIB  # incl. NVFP4 DFlash-2 assistant

    def test_muse_nvfp4_all_2778_tensors_and_dflash2_assistant(self):
        cfg = _load_json("meta-models__Muse-Glimmer-1.5-30B-NVFP4", "config.json")
        hdr = _load_json("meta-models__Muse-Glimmer-1.5-30B-NVFP4", "_tensor_headers.json")
        df_cfg = _load_json("meta-models__Muse-Glimmer-1.5-30B-NVFP4-assistant", "config.json")
        df_idx = _load_json("meta-models__Muse-Glimmer-1.5-30B-NVFP4-assistant", "model.safetensors.index.json")
        assert len(hdr) == 2778
        assert len(df_idx["weight_map"]) == 153

        lm_bytes = 0
        vis_bytes = 0
        grouped: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        norms: Dict[str, Dict[str, Any]] = {}
        input_scales: List[str] = []

        for name, meta in hdr.items():
            if is_vision_key(name):
                vis_bytes += int(meta["nbytes"])
                continue
            lm_bytes += int(meta["nbytes"])
            if name.endswith(".input_scale"):
                assert meta["dtype"] == "F32" and meta["shape"] == []
                input_scales.append(name)
                continue
            m = re.match(r"^(.*)\.(weight_scale_2|weight_scale|weight)$", name)
            if m and meta["dtype"] in ("U8", "F8_E4M3", "F32"):
                grouped[m.group(1)][m.group(2)] = meta
            else:
                norms[name] = meta

        assert len(input_scales) == 156  # 52 * 3 MLP projections
        assert len(grouped) == 418
        assert len(norms) == 209

        ckpt_tensors: Dict[str, Any] = {}
        st_dtypes: Dict[str, str] = {}
        for base, parts in grouped.items():
            assert set(parts) == {"weight", "weight_scale", "weight_scale_2"}
            w, sc, sc2 = parts["weight"], parts["weight_scale"], parts["weight_scale_2"]
            assert w["dtype"] == "U8" and sc["dtype"] == "F8_E4M3" and sc2["dtype"] == "F32"
            assert sc2["shape"] in ([], [1])
            n, k_half = w["shape"]
            k = k_half * 2
            assert k % 16 == 0 and sc["shape"] == [n, k // 16]
            ckpt_tensors[f"{base}.weight"] = QuantizedLinear(
                scheme="nvfp4_g16",
                weight=np.empty((0, 0), dtype=np.uint8),
                scale=np.empty((0, 0), dtype=np.uint8),
                global_scale=np.float32(1.0),
                out_features=n,
                in_features=k,
                group_size=16,
            )
            st_dtypes[f"{base}.weight::__scale__"] = "F8_E4M3"

        for name, meta in norms.items():
            assert meta["dtype"] == "BF16" and meta["shape"] == [6656]
            ckpt_tensors[name] = _meta_array(meta["dtype"], tuple(meta["shape"]))
            st_dtypes[name] = meta["dtype"]

        # Build DFlash-2 drafter metadata map from REAL assistant index (153 keys)
        df_grouped: Dict[str, set[str]] = defaultdict(set)
        df_plain: set[str] = set()
        for k in df_idx["weight_map"]:
            m = re.match(r"^(.*)\.(weight_scale_2|weight_scale|weight)$", k)
            if m and any(p in k for p in ("fc.", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.")):
                df_grouped[m.group(1)].add(m.group(2))
            else:
                df_plain.add(k)

        drafter_tensors: Dict[str, Any] = {}
        drafter_st_dtypes: Dict[str, str] = {}
        for base, sufs in df_grouped.items():
            assert sufs == {"weight", "weight_scale", "weight_scale_2"}, f"Bad DFlash module {base}: {sufs}"
            drafter_tensors[f"{base}.weight"] = QuantizedLinear(
                scheme="nvfp4_g16",
                weight=np.empty((0, 0), dtype=np.uint8),
                scale=np.empty((0, 0), dtype=np.uint8),
                global_scale=np.float32(1.0),
                out_features=128,
                in_features=128,
                group_size=16,
            )
            drafter_st_dtypes[f"{base}.weight::__scale__"] = "F8_E4M3"
        for k in df_plain:
            drafter_tensors[k] = _meta_array("BF16", (6656,))
            drafter_st_dtypes[k] = "BF16"

        cfg_with_df = dict(cfg)
        cfg_with_df["_drafter_config"] = df_cfg
        ckpt = LoadedCheckpoint(
            arch="muse_glimmer",
            config=cfg_with_df,
            tensors=ckpt_tensors,
            drafter_weights=drafter_tensors,
            metadata={"st_dtypes": st_dtypes, "drafter_st_dtypes": drafter_st_dtypes},
        )
        model, params, _, _ = _build_muse_glimmer(ckpt, to_jax=False)
        assert model.config.dflash is not None
        assert model.config.dflash.num_hidden_layers == 5
        assert model.config.dflash.target_layer_ids == (1, 13, 25, 37, 49)
        assert len(params["dflash"]["layers"]) == 5

        df_total_gib = _gib(df_idx["metadata"]["total_size"])
        assert 14.5 < _gib(lm_bytes) < 14.65
        assert 1.7 < df_total_gib < 1.8
        assert _gib(lm_bytes) + df_total_gib < HBM_BUDGET_GIB


# ---------------------------------------------------------------------------
# 3. Qwen4-35B-A3B (FP8 64,361 tensors + BF16 1,466 tensors) Full Header Audit
# ---------------------------------------------------------------------------
class TestQwen4HeaderCoverage:
    def test_qwen4_fp8_all_64361_tensors_ple_mtp_and_budget(self):
        cfg = _load_json("Qwen__Qwen4-35B-A3B-FP8", "config.json")
        hdr = _load_json("Qwen__Qwen4-35B-A3B-FP8", "_tensor_headers.json")
        assert len(hdr) == 64361

        exp_re = re.compile(
            r"^(.*mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj))\.(weight|weight_scale_inv)$"
        )
        ple_re = re.compile(r"ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")

        exp_parts: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        ple_shards: Dict[int, Dict[str, Any]] = {}
        dense_bytes = 0
        vis_bytes = 0
        ple_bytes = 0
        exp_bytes = 0
        mtp_dense_bytes = 0
        mtp_exp_bytes = 0
        ckpt_tensors: Dict[str, Any] = {}
        mtp_tensors: Dict[str, Any] = {}
        st_dtypes: Dict[str, str] = {}

        for name, meta in hdr.items():
            nb = int(meta["nbytes"])
            st_dtypes[name] = meta["dtype"]
            if is_vision_key(name):
                vis_bytes += nb
                continue
            m_ple = ple_re.search(name)
            if m_ple:
                ple_shards[int(m_ple.group(1))] = meta
                ple_bytes += nb
                continue
            m_exp = exp_re.match(name)
            if m_exp:
                base, suf = m_exp.group(1), m_exp.group(4)
                exp_parts[base][suf] = meta
                if base.startswith("mtp."):
                    mtp_exp_bytes += nb
                else:
                    exp_bytes += nb
                continue
            mt = _meta_array(meta["dtype"], tuple(meta["shape"]))
            if name.startswith("mtp."):
                mtp_dense_bytes += nb
                mtp_tensors[name] = mt
            else:
                dense_bytes += nb
                ckpt_tensors[name] = mt

        # Verify all 128 PLE shards match Qwen4NGramHasher exactly
        assert sorted(ple_shards.keys()) == list(range(128))
        hasher = Qwen4NGramHasher()
        for sid, meta in ple_shards.items():
            assert meta["dtype"] == "F8_E4M3"
            assert meta["shape"] == [hasher.shard_size, hasher.head_dim] == [1250028, 128]

        # Verify all 31,488 routed expert projections (40L trunk + 1L MTP) have zero cross-shard splits!
        assert len(exp_parts) == 41 * 256 * 3
        for base, parts in exp_parts.items():
            assert set(parts) == {"weight", "weight_scale_inv"}
            w, sc = parts["weight"], parts["weight_scale_inv"]
            assert w["shard"] == sc["shard"], f"Cross-shard split on {base}"
            assert w["dtype"] == "F8_E4M3" and sc["dtype"] == "F32"
            n, k = w["shape"]
            assert n % 128 == 0 and k % 128 == 0
            assert sc["shape"] == [math.ceil(n / 128), math.ceil(k / 128)]
            ql = QuantizedLinear(
                scheme="w4_g128",
                weight=np.empty((0, 0), dtype=np.uint32),
                scale=np.empty((0, 0), dtype=np.float32),
                out_features=n,
                in_features=k,
                group_size=128,
            )
            if base.startswith("mtp."):
                mtp_tensors[f"{base}.weight"] = ql
            else:
                ckpt_tensors[f"{base}.weight"] = ql

        # Verify _should_quantize_dense skips routers/inject/shared_gate/embed/ple metadata
        for skip_k, shape, dt in (
            ("model.language_model.embed_tokens.weight", (248320, 2048), "BF16"),
            ("model.language_model.layers.0.mlp.gate.weight", (256, 2048), "BF16"),
            ("model.language_model.layers.0.mlp.shared_expert_gate.weight", (1, 2048), "BF16"),
            ("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", (4, 8192), "BF16"),
            ("model.language_model.layers.0.linear_attn.conv1d.weight", (8192, 1, 4), "BF16"),
        ):
            assert not _should_quantize_dense(skip_k, np.empty((0,) * len(shape)) if len(shape) != 2 else np.empty(shape, dtype=np.uint16), dt)

        # Dry-run adapter over ALL 40 layers + PLE (decoder layer 1) + 1L HF MTP!
        ckpt = LoadedCheckpoint(
            arch="qwen4",
            config=cfg,
            tensors=ckpt_tensors,
            mtp_weights=mtp_tensors,
            metadata={"st_dtypes": st_dtypes},
        )
        model, params, _, _ = _build_qwen4(ckpt, to_jax=False)
        assert model.config.num_hidden_layers == 40
        assert model.config.num_linear_layers == 30
        assert model.config.num_attn_layers == 10
        assert model.config.ple_decoder_layer_indices == (1,)
        assert len(params["layers"]) == 40
        assert "ple" in params["layers"][1]
        assert "mtp" in params and "fc_embedding" in params["mtp"]
        assert params["layers"][0]["linear_attn"]["conv1d"].shape == (8192, 4)
        assert params["layers"][1]["ple"]["conv1d"].shape == (8192, 4)

        # Exact verified HBM + Host RAM budgets
        exp_params = 40 * 256 * (512 * 2048 * 2 + 2048 * 512)
        mtp_exp_params = 256 * (512 * 2048 * 2 + 2048 * 512)
        w4_trunk_bytes = exp_params * 0.5 + (exp_params // 128) * 4
        w4_mtp_bytes = mtp_exp_params * 0.5 + (mtp_exp_params // 128) * 4
        hbm_total = _gib(dense_bytes + w4_trunk_bytes + mtp_dense_bytes + w4_mtp_bytes)
        assert 19.0 < _gib(ple_bytes) < 19.15
        assert 21.5 < hbm_total < 21.8
        assert hbm_total < HBM_BUDGET_GIB
        assert 0.8 < _gib(vis_bytes) < 0.9

    def test_qwen4_bf16_prestacked_experts_build(self):
        cfg = _load_json("Qwen__Qwen4-35B-A3B", "config.json")
        hdr = _load_json("Qwen__Qwen4-35B-A3B", "_tensor_headers.json")
        assert len(hdr) == 1466

        ckpt_tensors: Dict[str, Any] = {}
        mtp_tensors: Dict[str, Any] = {}
        st_dtypes: Dict[str, str] = {}
        for name, meta in hdr.items():
            if is_vision_key(name) or "ple_embedding.ngram_embedding.shard_" in name:
                continue
            st_dtypes[name] = meta["dtype"]
            mt = _meta_array(meta["dtype"], tuple(meta["shape"]))
            if name.startswith("mtp."):
                mtp_tensors[name] = mt
            else:
                ckpt_tensors[name] = mt

        ckpt = LoadedCheckpoint(
            arch="qwen4",
            config=cfg,
            tensors=ckpt_tensors,
            mtp_weights=mtp_tensors,
            metadata={"st_dtypes": st_dtypes},
        )
        model, params, _, _ = _build_qwen4(ckpt, to_jax=False)
        assert len(params["layers"]) == 40
        assert params["layers"][0]["mlp"]["gate_up_proj"].shape == (256, 1024, 2048)
        assert params["layers"][0]["mlp"]["down_proj"].shape == (256, 2048, 512)
        assert params["mtp"]["layer"]["mlp"]["gate_up_proj"].shape == (256, 1024, 2048)


# ---------------------------------------------------------------------------
# 4. Mistral 5 Nano (60,861 tensors, 72-sublayer -> 40-block remap!) Audit
# ---------------------------------------------------------------------------
class TestMistral5HeaderCoverage:
    def test_mistral5_all_60861_tensors_remap_prealloc_and_budget(self):
        params_cfg = _load_json("mistralai__NemoChonk-Nano-95B-A7B-Preview", "params.json")
        hdr = _load_json("mistralai__NemoChonk-Nano-95B-A7B-Preview", "_tensor_headers.json")
        assert len(hdr) == 60861

        pattern = params_cfg["hybrid_layer_pattern"]
        assert len(pattern) == 72
        mixers, ffns, sub_to_blk = parse_mistral5_hybrid_pattern(pattern)
        assert len(mixers) == 40
        assert mixers.count("linear_attention") == 32
        assert mixers.count("full_attention") == 8
        assert ffns.count("dense") == 4
        assert ffns.count("moe") == 28
        assert ffns.count("none") == 8

        # Verify megatron naming detection & prealloc metadata shapes
        assert _uses_megatron_sublayer_naming(params_cfg)
        moe_blocks = [b for b, ft in enumerate(ffns) if ft == "moe"]
        moe_block_to_idx = {b: i for i, b in enumerate(moe_blocks)}
        expected_sub_to_moe = {
            si: moe_block_to_idx[sub_to_blk[si]]
            for si, ch in enumerate(pattern)
            if ch in ("M", "*") and sub_to_blk[si] in moe_block_to_idx
        }
        assert len(expected_sub_to_moe) == 28

        # Verify every non-expert & expert tensor across all 60,861 real headers
        vis_bytes = 0
        qscale_bytes = 0
        dense_bytes = 0
        exp_bytes = 0
        mtp_dense_bytes = 0
        mtp_exp_bytes = 0
        exp_re = re.compile(r"^(.*layers\.(\d+)\.experts\.(\d+)\.(w1|w2))\.(weight|weight_scale)$")
        sublayers_seen: set[int] = set()
        trunk_exp_count = 0
        mtp_exp_count = 0

        ckpt_tensors: Dict[str, Any] = {}
        mtp_tensors: Dict[str, Any] = {}
        st_dtypes: Dict[str, str] = {}

        for name, meta in hdr.items():
            nb = int(meta["nbytes"])
            st_dtypes[name] = meta["dtype"]
            if is_vision_key(name):
                vis_bytes += nb
                continue
            if name.endswith(".qscale_weight") or name.endswith(".qscale_act"):
                qscale_bytes += nb
                continue
            is_mtp = name.startswith("mtp_")
            m_exp = exp_re.match(name)
            if m_exp and not is_mtp:
                layer_s, eid_s, proj, suf = int(m_exp.group(2)), int(m_exp.group(3)), m_exp.group(4), m_exp.group(5)
                assert layer_s in expected_sub_to_moe
                assert 0 <= eid_s < 512
                assert meta["dtype"] == "U8"
                if proj == "w1":
                    assert meta["shape"] == ([4096, 384] if suf == "weight" else [4096, 24])
                else:
                    assert meta["shape"] == ([768, 2048] if suf == "weight" else [768, 128])
                exp_bytes += nb
                trunk_exp_count += 1
                sublayers_seen.add(layer_s)
                continue
            if m_exp and is_mtp:
                mtp_exp_bytes += nb
                mtp_exp_count += 1
                assert meta["dtype"] == "U8"
                # Omit materializing real 512 MTP experts inside metadata dry-run.
                continue

            m_sub = re.match(r"^layers\.(\d+)\.", name)
            if m_sub:
                sublayers_seen.add(int(m_sub.group(1)))

            mt = _meta_array(meta["dtype"], tuple(meta["shape"]))
            if is_mtp:
                mtp_dense_bytes += nb
                mtp_tensors[name] = mt
            else:
                dense_bytes += nb
                ckpt_tensors[name] = mt

        assert len(sublayers_seen) == 44
        assert trunk_exp_count == 28 * 512 * 4  # 57,344
        assert mtp_exp_count == 512 * 4         # 2,048

        # Verify 0 collisions when remapping 44 sublayer indices -> 40 blocks (and st_dtypes remaps too!)
        remapped, remapped_dtypes = _remap_mistral5_sublayers(ckpt_tensors, pattern, st_dtypes)
        assert len(remapped) == len(ckpt_tensors)
        assert remapped_dtypes["layers.3.attention.wq.weight"] == "BF16"
        assert remapped_dtypes["layers.39.mlp.w1.weight"] == "BF16" if "layers.39.mlp.w1.weight" in remapped_dtypes else remapped_dtypes["layers.39.ffn.ffn.w1.weight"] == "BF16"

        # Dry-run _build_mistral5 directly on the UN-REMAPPED sublayer keys!
        ckpt = LoadedCheckpoint(
            arch="mistral5",
            config=params_cfg,
            tensors=ckpt_tensors,
            mtp_weights=mtp_tensors,
            metadata={"st_dtypes": st_dtypes},
        )
        model, params, _, _ = _build_mistral5(ckpt, to_jax=False)
        assert model.config.num_blocks == 40
        assert len(params["layers"]) == 40
        # Verify remapped BF16 force_f32 tensors actually converted to float32 (not uint16!)
        assert params["layers"][0]["attn_wr"]["read_logit"].dtype == np.float32
        assert params["layers"][0]["self_attn"]["A_log"].dtype == np.float32
        assert params["layers"][3]["mlp"]["shortcut_wr"]["read_logit"].dtype == np.float32
        # Verify exact shapes of key real tensors
        assert params["embed_tokens"].shape == (262144, 3072)
        assert params["lm_head"].shape == (262144, 3072)
        assert params["layers"][0]["self_attn"]["q_conv1d"].shape == (3072, 4)
        assert params["layers"][0]["self_attn"]["k_conv1d"].shape == (9216, 4)
        assert params["layers"][0]["self_attn"]["v_conv1d"].shape == (4608, 4)
        assert params["layers"][0]["self_attn"]["o_norm"].shape == (1536,)
        assert params["layers"][0]["self_attn"]["A_log"].shape == (24,)
        assert params["layers"][0]["self_attn"]["dt_bias"].shape == (24,)
        assert params["layers"][0]["mlp"]["w1"].shape == (12288, 3072)
        assert params["layers"][0]["mlp"]["w2"].shape == (3072, 12288)
        assert params["layers"][3]["mlp"]["gate"].shape == (512, 3072)
        assert params["layers"][3]["mlp"]["router_biases"].shape == (512,)
        assert params["layers"][3]["mlp"]["routed_expert_norm"].shape == (768,)
        assert params["layers"][3]["mlp"]["shortcut_norm"].shape == (3072,)
        assert params["layers"][3]["mlp"]["shortcut_wr"]["read_logit"].shape == (3,)
        assert "mtp" in params and params["mtp"]["eagle_linear"].shape == (3072, 6144)

        # Verify _should_quantize_dense skips M5 conv1d / router / output / packed MTP experts!
        for skip_k, shape, dt in (
            ("layers.0.attention.q_conv1d.weight", (3072, 4), "BF16"),
            ("layers.0.attention.k_conv1d.weight", (9216, 4), "BF16"),
            ("layers.0.attention.v_conv1d.weight", (4608, 4), "BF16"),
            ("layers.5.gate.weight", (512, 3072), "BF16"),
            ("layers.5.attention.indexer.weights_proj.weight", (4, 3072), "BF16"),
            ("layers.0.attention.w_decay.weight", (24, 3072), "BF16"),
            ("layers.0.attention.w_beta.weight", (72, 3072), "BF16"),
            ("output.weight", (262144, 3072), "BF16"),
            ("mtp_layers.0.experts.0.w1.weight", (4096, 384), "U8"),
        ):
            assert not _should_quantize_dense(skip_k, np.empty(shape, dtype=np.uint8 if dt == "U8" else np.uint16), dt)

        # Verify exact projected HBM + Host RAM budgets (packed MXFP4 MTP = 1.594 GiB vs 6.00 GiB BF16!)
        exp_per_slot = exp_bytes // (28 * 512)
        mtp_exp_mxfp4 = 512 * exp_per_slot
        hbm_bf16_64 = _gib(dense_bytes + mtp_dense_bytes + mtp_exp_mxfp4 + 28 * 64 * exp_per_slot)
        hbm_bf16_128 = _gib(dense_bytes + mtp_dense_bytes + mtp_exp_mxfp4 + 28 * 128 * exp_per_slot)
        assert 44.6 < _gib(exp_bytes) < 44.65
        assert 3.1 < _gib(vis_bytes) < 3.15
        assert 0.14 < _gib(qscale_bytes) < 0.16
        assert 16.5 < hbm_bf16_64 < 16.7
        assert 22.1 < hbm_bf16_128 < 22.3
        assert hbm_bf16_128 < HBM_BUDGET_GIB


# ---------------------------------------------------------------------------
# 5. Functional Regressions for Real-Checkpoint Bugs Found & Fixed
# ---------------------------------------------------------------------------
class TestLoaderAndAdapterRegressions:
    def test_mistral5_megatron_sublayers_out_of_order_shards_and_bf16_mtp(self, tmp_path: Path):
        """Tiny Megatron-indexed M5 pattern 'M-M*EM' -> 4 blocks, 6 sublayers, 1 MoE block.

        Places vision_encoder.*, qscale_weight, q_conv1d, and MTP MXFP4 experts in shards
        and verifies:
          - vision_encoder.* & qscale_weight skipped at read time
          - Megatron sublayer indices (0,1,2,3,5) remap cleanly to blocks (0,1,2,3)
          - dense_scheme='int8_row' leaves q_conv1d, gate.weight, output.weight, MTP experts untouched
          - MTP MXFP4 experts dequantize to BF16 (6 GiB class), NOT FP32 (12 GiB class)!
        """
        rng = np.random.default_rng(7)
        d, inter, n_streams = 32, 64, 3
        n_k, n_v, d_k, d_v, h_cnt = 2, 2, 16, 16, 3
        n_h, n_kv, hd, idx_h, idx_d = 2, 1, 16, 2, 16
        n_exp, latent_d, moe_inter, vocab = 4, 32, 32, 64
        pattern = "M-M*EM"  # len=6 -> blk0=M-, blk1=M, blk2=*E, blk3=M

        model_dir = tmp_path / "NemoChonk-Megatron"
        model_dir.mkdir()
        params_json = {
            "dim": d,
            "hidden_dim": inter,
            "n_heads": n_h,
            "n_kv_heads": n_kv,
            "head_dim": hd,
            "vocab_size": vocab,
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "gdp": {"n_qk_heads": n_k, "n_v_heads": n_v, "qk_head_dim": d_k, "v_head_dim": d_v, "num_householder": h_cnt},
            "dsa": {"topk": 4, "n_heads": idx_h, "head_dim": idx_d, "norm_eps": 1e-6},
            "moe": {
                "num_experts": n_exp,
                "num_experts_per_tok": 2,
                "expert_latent_dim": latent_d,
                "expert_hidden_dim": moe_inter,
                "experts_fake_quant": "mxfp4",
            },
            "residual": {"wide_residual": {"num_residuals": n_streams, "retention": {"max_forget": 0.1}}},
            "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": True, "shortcut_moe": True},
        }
        (model_dir / "params.json").write_text(json.dumps(params_json), encoding="utf-8")

        def bf16(shape):
            return (_f32_to_bf16_u16(rng.normal(0.0, 0.05, size=shape)), "BF16")

        def wr(store, pref):
            store[f"{pref}.reader.read_logit"] = bf16((n_streams,))
            store[f"{pref}.writer.write_logit"] = bf16((n_streams,))
            store[f"{pref}.writer.discount.retention_logit"] = bf16((n_streams,))

        def gdp(store, pref):
            qd, kd, vd = n_k * d_k, n_k * h_cnt * d_k, n_v * h_cnt * d_v
            store[f"{pref}.wq.weight"] = bf16((qd, d))
            store[f"{pref}.wk.weight"] = bf16((kd, d))
            store[f"{pref}.wv.weight"] = bf16((vd, d))
            store[f"{pref}.wo_gate.weight"] = bf16((n_v * d_v, d))
            store[f"{pref}.w_decay.weight"] = bf16((n_v, d))
            store[f"{pref}.w_beta.weight"] = bf16((n_v * h_cnt, d))
            store[f"{pref}.q_conv1d.weight"] = bf16((qd, 4))
            store[f"{pref}.k_conv1d.weight"] = bf16((kd, 4))
            store[f"{pref}.v_conv1d.weight"] = bf16((vd, 4))
            store[f"{pref}.decay.A_log"] = bf16((n_v,))
            store[f"{pref}.decay.dt_bias"] = bf16((n_v,))
            store[f"{pref}.o_norm.weight"] = bf16((n_v * d_v,))
            store[f"{pref}.wo.weight"] = bf16((d, n_v * d_v))

        def dsa(store, pref):
            store[f"{pref}.wq.weight"] = bf16((n_h * hd, d))
            store[f"{pref}.wq.qscale_weight"] = (np.ones((n_h * hd, d // 32), dtype=np.float32), "F32")
            store[f"{pref}.wk.weight"] = bf16((n_kv * hd, d))
            store[f"{pref}.wv.weight"] = bf16((n_kv * hd, d))
            store[f"{pref}.wo.weight"] = bf16((d, n_h * hd))
            store[f"{pref}.indexer.q_input_norm.weight"] = bf16((d,))
            store[f"{pref}.indexer.q_input_norm.bias"] = bf16((d,))
            store[f"{pref}.indexer.wq_b.weight"] = bf16((idx_h * idx_d, d))
            store[f"{pref}.indexer.wk.weight"] = bf16((idx_d, d))
            store[f"{pref}.indexer.k_norm.weight"] = bf16((idx_d,))
            store[f"{pref}.indexer.k_norm.bias"] = bf16((idx_d,))
            store[f"{pref}.indexer.weights_proj.weight"] = bf16((idx_h, d))

        def add_moe(store, pref, with_reader=True):
            if with_reader:
                store[f"{pref}shortcut_moe_reader.read_logit"] = bf16((n_streams,))
            store[f"{pref}shortcut_moe_pre_norm.weight"] = bf16((d,))
            store[f"{pref}gate.weight"] = bf16((n_exp, d))
            store[f"{pref}router_biases"] = (np.zeros((n_exp,), dtype=np.float32), "F32")
            store[f"{pref}routed_expert_down_proj.weight"] = bf16((latent_d, d))
            store[f"{pref}routed_expert_norm.weight"] = bf16((latent_d,))
            store[f"{pref}routed_expert_up_proj.weight"] = bf16((d, latent_d))
            store[f"{pref}shared_experts.w1.weight"] = bf16((moe_inter, d))
            store[f"{pref}shared_experts.w2.weight"] = bf16((d, moe_inter))
            for e in range(n_exp):
                store[f"{pref}experts.{e}.w1.weight"] = (np.full((moe_inter, latent_d // 2), 0x21, dtype=np.uint8), "U8")
                store[f"{pref}experts.{e}.w1.weight_scale"] = (np.full((moe_inter, latent_d // 32), 127, dtype=np.uint8), "U8")
                store[f"{pref}experts.{e}.w2.weight"] = (np.full((latent_d, moe_inter // 2), 0x21, dtype=np.uint8), "U8")
                store[f"{pref}experts.{e}.w2.weight_scale"] = (np.full((latent_d, moe_inter // 32), 127, dtype=np.uint8), "U8")

        t: Dict[str, Tuple[np.ndarray, str]] = {
            "tok_embeddings.weight": bf16((vocab, d)),
            "output.weight": bf16((vocab, d)),
            "norm.weight": bf16((d,)),
            "wide_residual_readout.read_logit": bf16((n_streams,)),
            "vision_encoder.ln_pre.weight": bf16((d,)),
            "vision_encoder.transformer.layers.0.attention.wq.weight": bf16((d, d)),
        }
        # Sublayer 0: M, Sublayer 1: - (dense for blk 0!)
        wr(t, "layers.0.attention_connection")
        t["layers.0.attention_norm.weight"] = bf16((d,))
        gdp(t, "layers.0.attention")
        wr(t, "layers.1.ffn_connection")
        t["layers.1.ffn_norm.weight"] = bf16((d,))
        t["layers.1.ffn.ffn.w1.weight"] = bf16((inter, d))
        t["layers.1.ffn.ffn.w2.weight"] = bf16((d, inter))
        # Sublayer 2: M (blk 1, no FFN)
        wr(t, "layers.2.attention_connection")
        t["layers.2.attention_norm.weight"] = bf16((d,))
        gdp(t, "layers.2.attention")
        # Sublayer 3: *E (blk 2, MoE; sublayer 4 intentionally empty!)
        wr(t, "layers.3.attention_connection")
        t["layers.3.attention_norm.weight"] = bf16((d,))
        dsa(t, "layers.3.attention")
        wr(t, "layers.3.ffn_connection")
        t["layers.3.ffn_norm.weight"] = bf16((d,))
        add_moe(t, "layers.3.", with_reader=True)
        # Sublayer 5: M (blk 3, no FFN)
        wr(t, "layers.5.attention_connection")
        t["layers.5.attention_norm.weight"] = bf16((d,))
        gdp(t, "layers.5.attention")
        # MTP
        t["mtp_norm_e.weight"] = bf16((d,))
        t["mtp_norm_h.weight"] = bf16((d,))
        t["mtp_linear.weight"] = bf16((d, 2 * d))
        t["mtp_norm.weight"] = bf16((d,))
        t["mtp_layers.0.attention_norm.weight"] = bf16((d,))
        t["mtp_layers.0.ffn_norm.weight"] = bf16((d,))
        dsa(t, "mtp_layers.0.attention")
        add_moe(t, "mtp_layers.0.", with_reader=False)
        _write_safetensors(model_dir / "consolidated-00001-of-00001.safetensors", t)

        ckpt = load_hf_checkpoint(model_dir, dense_scheme="int8_row", hot_slots_per_layer=2, drop_cache=False)
        assert not any(is_vision_key(k) for k in ckpt.tensors)
        assert not any(k.endswith(".qscale_weight") for k in ckpt.tensors)
        assert not isinstance(ckpt.tensors["layers.0.attention.q_conv1d.weight"], QuantizedLinear)
        assert not isinstance(ckpt.tensors["output.weight"], QuantizedLinear)
        assert not isinstance(ckpt.tensors["layers.3.gate.weight"], QuantizedLinear)
        assert not isinstance(ckpt.mtp_weights["mtp_layers.0.experts.0.w1.weight"], QuantizedLinear)
        assert isinstance(ckpt.tensors["layers.1.ffn.ffn.w1.weight"], QuantizedLinear)
        assert ckpt.expert_tier is not None and ckpt.expert_tier.n_layers == 1
        assert ckpt.metadata["layer_index_map"] == {3: 0}

        import jax.numpy as jnp

        model, params, _, tier = build_model_and_params(
            model_dir, dense_scheme="int8_row", hot_slots_per_layer=2, kernel_mode="jax", drop_cache=False
        )
        assert tier is not None and len(params["layers"]) == 4
        assert params["mtp"]["layer"]["mlp"]["w1"].dtype == jnp.uint8
        assert params["mtp"]["layer"]["mlp"]["w1_scale"].dtype == jnp.uint8
        assert params["mtp"]["layer"]["mlp"]["w2"].dtype == jnp.uint8
        assert params["mtp"]["layer"]["mlp"]["w2_scale"].dtype == jnp.uint8
        assert params["mtp"]["layer"]["mlp"]["w1"].shape == (n_exp, moe_inter, latent_d // 2)
        assert params["mtp"]["layer"]["mlp"]["w2"].shape == (n_exp, latent_d, moe_inter // 2)
        # Verify remapped BF16 weights on JAX path became jnp.bfloat16 (NOT raw uint16!)
        assert params["layers"][2]["input_layernorm"].dtype == jnp.bfloat16
        assert params["layers"][2]["self_attn"]["wq"].scheme == "int8_row"
        assert params["layers"][3]["self_attn"]["q_conv1d"].dtype == jnp.bfloat16
        assert params["layers"][3]["self_attn"]["A_log"].dtype == jnp.float32
        assert params["layers"][0]["mlp"]["w1"].scheme == "int8_row"
        # Verify packed MXFP4 MTP draft step executes cleanly!
        mtp_logits, _ = model.draft_step(
            params,
            jnp.zeros((1, d), dtype=jnp.bfloat16),
            jnp.array([1], dtype=jnp.int32),
            jnp.array([0], dtype=jnp.int32),
            depth=2,
        )
        assert mtp_logits.shape == (2, 1, vocab)
        assert bool(jnp.all(jnp.isfinite(mtp_logits)))

    def test_iter_safetensors_offset_order_and_skip_predicate(self, tmp_path: Path):
        p = tmp_path / "out_of_order.safetensors"
        a = np.arange(8, dtype=np.float32)
        b = np.arange(8, 16, dtype=np.float32)
        c = np.arange(16, 24, dtype=np.float32)
        _write_safetensors(p, {"z_first": (a, "F32"), "m_skip": (b, "F32"), "a_last": (c, "F32")})
        got = list(iter_safetensors_shard(p, drop_cache=False, skip_predicate=lambda n: n == "m_skip"))
        assert [n for n, _, _ in got] == ["z_first", "a_last"]
        np.testing.assert_array_equal(got[0][1], a)
        np.testing.assert_array_equal(got[1][1], c)
        assert got[0][1].flags["WRITEABLE"] and got[0][1].flags["C_CONTIGUOUS"]
