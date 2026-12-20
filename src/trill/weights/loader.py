"""Streaming HuggingFace Safetensors Loader + ``.trill`` Pre-Packed Cache.

Supports all three target model families with shard-by-shard streaming and
Linux ``madvise(MADV_DONTNEED)`` / ``posix_fadvise(POSIX_FADV_DONTNEED)``
page-cache hygiene to avoid Colab double-buffering OOM:
  1. ``muse_glimmer``:
       - ``meta-models/Muse-Glimmer-1.5-30B-INT4`` (``weight_packed``/``weight_scale``/``weight_offset``)
       - ``meta-models/Muse-Glimmer-1.5-30B-NVFP4`` (``weight``/``weight_scale``/``weight_scale_2``)
       - ``meta-models/Muse-Glimmer-1.5-30B-assistant`` (DFlash-2 drafter)
  2. ``qwen4``:
       - ``Qwen/Qwen4-35B-A3B-FP8`` (experts -> TPU ``w4_g128`` or ``fp8_b128``;
         128 PLE shards -> Host RAM ``PLEHostTable``; dense -> BF16/INT8; MTP -> HBM)
  3. ``mistral5``:
       - ``mistralai/NemoChonk-Nano-95B-A7B-Preview`` (MXFP4 experts ->
         ``TieredExpertManager`` HBM hot slots + pinned Host RAM cold pool;
         non-experts -> BF16/INT8; MTP-3 -> HBM)

Also implements the compact ``.trill`` pre-packed checkpoint container
(``b"TRILLCKP"`` + JSON header + 64-byte-aligned binary blob) for fast Colab
session reloads.
"""
from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from trill.memory.expert_tier import TieredExpertManager
from trill.memory.ple_host import PLEHostTable, Qwen4NGramHasher
from trill.weights.quantizer import (
    QuantizedLinear,
    quantize_int8_row,
    stream_fp8_b128_to_w4_g128,
)

# ---------------------------------------------------------------------------
# .trill binary container constants
# ---------------------------------------------------------------------------
TRILL_MAGIC: bytes = b"TRILLCKP"
TRILL_VERSION: int = 1
TRILL_ALIGN: int = 64
_TRILL_PREAMBLE_FMT = "<8sIQI"
_TRILL_PREAMBLE_SIZE = struct.calcsize(_TRILL_PREAMBLE_FMT)

# Safetensors dtype -> (numpy dtype, bytes_per_elem, is_raw_alias)
_SAFETENSORS_DTYPE_MAP: Dict[str, Tuple[np.dtype, int, bool]] = {
    "BOOL": (np.dtype(np.bool_), 1, False),
    "U8": (np.dtype(np.uint8), 1, False),
    "I8": (np.dtype(np.int8), 1, False),
    "I16": (np.dtype(np.int16), 2, False),
    "U16": (np.dtype(np.uint16), 2, False),
    "I32": (np.dtype(np.int32), 4, False),
    "U32": (np.dtype(np.uint32), 4, False),
    "I64": (np.dtype(np.int64), 8, False),
    "U64": (np.dtype(np.uint64), 8, False),
    "F16": (np.dtype(np.float16), 2, False),
    "F32": (np.dtype(np.float32), 4, False),
    "F64": (np.dtype(np.float64), 8, False),
    "BF16": (np.dtype(np.uint16), 2, True),
    "F8_E4M3": (np.dtype(np.uint8), 1, True),
    "F8_E5M2": (np.dtype(np.uint8), 1, True),
}

# Regexes for model-specific tensor grouping
_QWEN4_PLE_SHARD_RE = re.compile(r"ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
_QWEN4_EXP_RE = re.compile(
    r"^(.*mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj))\.(weight|weight_scale_inv)$"
)
_MISTRAL5_EXP_RE = re.compile(
    r"^(.*layers\.(\d+)\.experts\.(\d+)\.(w1|w2))\.(weight|weight_scale)$"
)
_MISTRAL5_SUBLAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

_VISION_KEY_TOKENS = (
    "vision_tower",
    "vision_adapter",
    "vision_projection",
    "vision_encoder.",
    "model.visual.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "image_tokens_fake_quantizer",
)

_DEFAULT_ADVISE_CHUNK_BYTES = 256 * 1024 * 1024

_M5_MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
_M5_FFN_SYMBOLS = {"-": "dense", "E": "moe"}


def is_vision_key(name: str) -> bool:
    """Return True if ``name`` belongs to a vision encoder / multimodal projector."""
    return any(tok in name for tok in _VISION_KEY_TOKENS)


def parse_mistral5_hybrid_pattern(pattern: str) -> Tuple[List[str], List[str], List[int]]:
    """Exact port of ``m5_common_layer_pattern.py`` returning ``(mixers, ffns, sublayer_to_block)``."""
    mixers: List[str] = []
    ffns: List[str] = []
    sub_to_blk: List[int] = []
    block = -1
    for idx, symbol in enumerate(pattern):
        if symbol in _M5_MIXER_SYMBOLS:
            block += 1
            mixers.append(_M5_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _M5_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _M5_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {idx} of hybrid_layer_pattern {pattern!r}"
            )
        sub_to_blk.append(block)
    return mixers, ffns, sub_to_blk


def _uses_megatron_sublayer_naming(
    raw_cfg: Dict[str, Any],
    keys: Optional[Sequence[str]] = None,
    num_blocks: Optional[int] = None,
) -> bool:
    """Return True when Mistral 5 checkpoint keys use 0..len(pattern)-1 sublayer indices."""
    conv = str(raw_cfg.get("layer_naming_convention", "")).lower()
    if conv == "megatron":
        return True
    if not keys:
        return False
    if num_blocks is None:
        pattern = raw_cfg.get("hybrid_layer_pattern")
        if isinstance(pattern, str) and pattern:
            num_blocks = len(parse_mistral5_hybrid_pattern(pattern)[0])
    attn_subs = set()
    ffn_only_subs = set()
    for k in keys:
        m = _MISTRAL5_SUBLAYER_RE.match(k)
        if not m:
            continue
        si = int(m.group(1))
        rest = m.group(2)
        if num_blocks is not None and si >= num_blocks:
            return True
        if rest.startswith("attention."):
            attn_subs.add(si)
        elif rest.startswith("ffn.ffn."):
            ffn_only_subs.add(si)
    return bool(ffn_only_subs - attn_subs)


def _should_quantize_dense(name: str, arr: np.ndarray, st_dtype: Optional[str] = None) -> bool:
    """Allow ``int8_row`` only on genuine floating-point 2D linear projections."""
    if arr.ndim != 2 or min(arr.shape) < 16:
        return False
    if st_dtype is not None and st_dtype not in ("BF16", "F16", "F32"):
        return False
    if arr.dtype == np.uint8 or arr.dtype == np.int8 or arr.dtype == np.int64:
        return False
    low = name.lower()
    if any(
        tok in low
        for tok in (
            ".experts.",
            "embed_tokens",
            "tok_embeddings",
            "output.weight",
            "conv1d",
            "norm",
            "read_logit",
            "write_logit",
            "retention_logit",
            "router_biases",
            "shared_expert_gate",
            "block_inject_weight",
            "weights_proj",
            "w_decay",
            "w_beta",
            "codebook",
            "base_kernel",
            "ple_embedding",
            "qscale_",
            "input_scale",
        )
    ):
        return False
    # Never quantize MoE router linear weights (``*.mlp.gate.weight`` or M5 ``layers.i.gate.weight``)
    if low.endswith(".mlp.gate.weight") or re.search(r"(^|\.)layers\.\d+\.gate\.weight$", low):
        return False
    if low.endswith("mtp_layers.0.gate.weight"):
        return False
    return True


# ---------------------------------------------------------------------------
# Linux page-cache hygiene (madvise MADV_DONTNEED / posix_fadvise)
# ---------------------------------------------------------------------------
def drop_file_page_cache(
    path_or_fd: Union[str, os.PathLike[str], int],
    offset: int = 0,
    length: int = 0,
) -> bool:
    """Advise Linux kernel to drop clean page-cache pages for a finished shard.

    No-op returning False on Windows/non-POSIX platforms.
    """
    if os.name != "posix":
        return False
    advise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is None or dontneed is None:
        return False
    close_fd = False
    fd: int
    try:
        if isinstance(path_or_fd, int):
            fd = path_or_fd
        else:
            fd = os.open(os.fspath(path_or_fd), os.O_RDONLY)
            close_fd = True
        advise(fd, int(offset), int(length), dontneed)
        return True
    except Exception:
        return False
    finally:
        if close_fd:
            try:
                os.close(fd)
            except Exception:
                pass


def madvise_dontneed_buffer(buf: Any) -> bool:
    """Call Linux ``madvise(addr, len, MADV_DONTNEED)`` on an mmap/buffer if available."""
    if os.name != "posix":
        return False
    try:
        import ctypes
        import ctypes.util

        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        libc = ctypes.CDLL(libc_name)
        madv_dontneed = 4  # Linux MADV_DONTNEED
        mv = memoryview(buf)
        arr = np.frombuffer(mv, dtype=np.uint8)
        addr = arr.ctypes.data
        size = arr.nbytes
        if size == 0:
            return False
        rc = libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(size), ctypes.c_int(madv_dontneed))
        return rc == 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Architecture Auto-Detection & Safetensors Streaming
# ---------------------------------------------------------------------------
def load_model_config(model_dir: Union[str, os.PathLike[str]]) -> Dict[str, Any]:
    """Load ``config.json`` and/or ``params.json`` from ``model_dir``."""
    p = Path(model_dir)
    cfg: Dict[str, Any] = {}
    for fname in ("config.json", "params.json", "packed_quant_config.json", "qat_quantization_spec.json"):
        fpath = p / fname
        if fpath.is_file():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            if fname == "config.json":
                cfg.update(data)
            elif fname == "params.json":
                if not cfg:
                    cfg.update(data)
                else:
                    cfg["_params"] = data
            else:
                cfg[f"_{fname}"] = data
    return cfg


def detect_model_arch(model_dir_or_cfg: Union[str, os.PathLike[str], Dict[str, Any]]) -> str:
    """Auto-detect target architecture: ``'muse_glimmer'``, ``'qwen4'``, or ``'mistral5'``."""
    cfg = (
        dict(model_dir_or_cfg)
        if isinstance(model_dir_or_cfg, dict)
        else load_model_config(model_dir_or_cfg)
    )

    model_type = str(cfg.get("model_type", "")).lower()
    text_cfg = cfg.get("text_config", {}) if isinstance(cfg.get("text_config"), dict) else {}
    text_type = str(text_cfg.get("model_type", "")).lower()
    archs = " ".join(str(a) for a in cfg.get("architectures", [])).lower()

    if "muse_glimmer" in model_type or "muse_glimmer" in text_type or "museglimmer" in archs:
        return "muse_glimmer"
    if "dflash" in archs or "dflash_config" in cfg or cfg.get("final_logit_softcapping") == 20.0:
        return "muse_glimmer"

    if "qwen4" in model_type or "qwen4" in text_type or "qwen4" in archs:
        return "qwen4"
    if "ple_layer_ids" in cfg or "ple_layer_ids" in text_cfg:
        return "qwen4"

    if "mistral5" in model_type or "nemochonk" in model_type or "nemochonk" in archs:
        return "mistral5"
    moe_cfg = cfg.get("moe", {}) if isinstance(cfg.get("moe"), dict) else {}
    gdp_cfg = cfg.get("gdp", {}) if isinstance(cfg.get("gdp"), dict) else {}
    if (
        "num_householder" in cfg
        or "num_householder" in gdp_cfg
        or "shortcut_moe_pos1" in cfg
        or "shortcut_moe_pos1" in moe_cfg
        or cfg.get("experts_fake_quant") == "mxfp4"
        or moe_cfg.get("experts_fake_quant") == "mxfp4"
        or "hybrid_layer_pattern" in cfg
        or "squared_relu_tanh_clamp_scale" in cfg
        or "wide_embedding" in cfg
    ):
        return "mistral5"
    if "_params" in cfg:
        return detect_model_arch(cfg["_params"])

    raise ValueError(f"Could not auto-detect model architecture from keys: {sorted(cfg.keys())}")


def list_safetensors_shards(model_dir: Union[str, os.PathLike[str]]) -> List[Path]:
    """Return ordered list of safetensors shards (honoring index JSON if present)."""
    p = Path(model_dir)
    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_path = p / idx_name
        if idx_path.is_file():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = data.get("weight_map", {})
            seen: List[str] = []
            for fname in wmap.values():
                if fname not in seen:
                    seen.append(fname)
            return [p / fn for fn in seen if (p / fn).is_file()]
    return sorted(p.glob("*.safetensors"))


def _read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with open(path, "rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Invalid safetensors file (truncated header length): {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Invalid safetensors file (truncated header JSON): {path}")
    return json.loads(hdr_bytes.decode("utf-8")), 8 + hdr_len


def _raw_read_safetensors_shard(
    path: Path,
    *,
    drop_cache: bool = False,
    skip_predicate: Optional[Callable[[str], bool]] = None,
    advise_chunk_bytes: int = _DEFAULT_ADVISE_CHUNK_BYTES,
) -> Iterator[Tuple[str, np.ndarray, str]]:
    """Sequential offset-ordered safetensors streamer with incremental page-cache drop.

    Reads entries sorted by ``data_offsets[0]`` through a single open file
    descriptor, avoids an extra copy via ``bytearray`` + ``readinto``, skips
    filtered tensors without reading their bytes, and periodically invokes
    ``posix_fadvise(POSIX_FADV_DONTNEED)`` so large (18+ GiB) shards never
    double-buffer host RAM.
    """
    header, data_start = _read_safetensors_header(path)
    items: List[Tuple[int, int, str, str, Tuple[int, ...]]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if skip_predicate is not None and skip_predicate(name):
            continue
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        dtype_str = str(meta["dtype"])
        shape = tuple(int(d) for d in meta["shape"])
        items.append((off0, off1, name, dtype_str, shape))

    items.sort(key=lambda t: t[0])
    advise_cursor = 0
    chunk = max(1, int(advise_chunk_bytes))
    with open(path, "rb") as f:
        fd = f.fileno() if drop_cache else -1
        try:
            for off0, off1, name, dtype_str, shape in items:
                np_dtype, _, _ = _SAFETENSORS_DTYPE_MAP[dtype_str]
                nbytes = off1 - off0
                if nbytes == 0:
                    arr = np.empty(shape, dtype=np_dtype)
                else:
                    target_pos = data_start + off0
                    if f.tell() != target_pos:
                        f.seek(target_pos)
                    buf = bytearray(nbytes)
                    view = memoryview(buf)
                    read_total = 0
                    while read_total < nbytes:
                        got = f.readinto(view[read_total:])
                        if not got:
                            raise EOFError(
                                f"Unexpected EOF reading {name!r} from {path} "
                                f"({read_total}/{nbytes} bytes)"
                            )
                        read_total += got
                    arr = np.frombuffer(buf, dtype=np_dtype).reshape(shape)
                yield name, arr, dtype_str
                if drop_cache and fd >= 0:
                    end_pos = data_start + off1
                    if end_pos - advise_cursor >= chunk:
                        drop_file_page_cache(fd, advise_cursor, end_pos - advise_cursor)
                        advise_cursor = end_pos
        finally:
            if drop_cache and fd >= 0:
                drop_file_page_cache(fd, advise_cursor, 0)


def iter_safetensors_shard(
    path: Union[str, os.PathLike[str]],
    *,
    drop_cache: bool = True,
    skip_predicate: Optional[Callable[[str], bool]] = None,
    advise_chunk_bytes: int = _DEFAULT_ADVISE_CHUNK_BYTES,
) -> Iterator[Tuple[str, np.ndarray, str]]:
    """Stream ``(tensor_name, numpy_array, st_dtype)`` sequentially from one shard file.

    Uses offset-ordered single-FD streaming with zero-extra-copy ``readinto`` and
    incremental Linux ``posix_fadvise(POSIX_FADV_DONTNEED)`` so the kernel page
    cache stays bounded even on 18+ GiB shards with 30,000+ BF16/FP8 tensors.
    """
    yield from _raw_read_safetensors_shard(
        Path(path),
        drop_cache=drop_cache,
        skip_predicate=skip_predicate,
        advise_chunk_bytes=advise_chunk_bytes,
    )


# ---------------------------------------------------------------------------
# LoadedCheckpoint Container
# ---------------------------------------------------------------------------
@dataclass
class LoadedCheckpoint:
    """Unified output of streaming HF loader and ``.trill`` checkpoint reader."""

    arch: str
    config: Dict[str, Any] = field(default_factory=dict)
    tensors: Dict[str, Union[np.ndarray, QuantizedLinear]] = field(default_factory=dict)
    mtp_weights: Dict[str, Union[np.ndarray, QuantizedLinear]] = field(default_factory=dict)
    drafter_weights: Dict[str, Union[np.ndarray, QuantizedLinear]] = field(default_factory=dict)
    ple_table: Optional[PLEHostTable] = None
    expert_tier: Optional[TieredExpertManager] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def _maybe_quant_dense(
    name: str,
    arr: np.ndarray,
    st_dtype: str,
    dense_scheme: str,
) -> Union[np.ndarray, QuantizedLinear]:
    if dense_scheme == "int8_row" and _should_quantize_dense(name, arr, st_dtype):
        f32 = _bf16_u16_to_f32(arr) if st_dtype == "BF16" and arr.dtype == np.uint16 else arr.astype(np.float32)
        return quantize_int8_row(f32)
    return arr


# ---------------------------------------------------------------------------
# Architecture-Specific Streaming Loaders
# ---------------------------------------------------------------------------
def _load_muse_glimmer(
    shards: List[Path],
    cfg: Dict[str, Any],
    *,
    drop_cache: bool = True,
    dense_scheme: str = "bf16",
    is_assistant: bool = False,
    include_vision: bool = False,
) -> LoadedCheckpoint:
    ckpt = LoadedCheckpoint(arch="muse_glimmer", config=cfg)
    pending_packed: Dict[str, Dict[str, Tuple[np.ndarray, str]]] = {}
    st_dtypes: Dict[str, str] = {}
    input_scales: Dict[str, float] = {}
    skip_fn = (lambda n: is_vision_key(n)) if not include_vision else None

    def _emit_packed(base: str, parts: Dict[str, Tuple[np.ndarray, str]]) -> bool:
        target = ckpt.drafter_weights if (is_assistant or "dflash" in base.lower()) else ckpt.tensors
        if "weight_packed" in parts and "weight_scale" in parts and "weight_offset" in parts:
            w_p, _ = parts["weight_packed"]
            sc, _ = parts["weight_scale"]
            off, _ = parts["weight_offset"]
            n = int(w_p.shape[0])
            k = int(w_p.shape[1]) * 2
            target[f"{base}.weight"] = QuantizedLinear(
                scheme="muse_int4_g256",
                weight=w_p,
                scale=sc,
                offset=off,
                out_features=n,
                in_features=k,
                group_size=256,
            )
            return True
        if "weight" in parts and "weight_scale" in parts and "weight_scale_2" in parts:
            w_u8, _ = parts["weight"]
            sc, sc_dt = parts["weight_scale"]
            gsc_arr = parts["weight_scale_2"][0]
            n = int(w_u8.shape[0])
            k = int(w_u8.shape[1]) * 2
            target[f"{base}.weight"] = QuantizedLinear(
                scheme="nvfp4_g16",
                weight=w_u8,
                scale=sc,
                global_scale=gsc_arr,
                out_features=n,
                in_features=k,
                group_size=16,
            )
            st_dtypes[f"{base}.weight::__scale__"] = sc_dt
            return True
        return False

    for shard in shards:
        for name, arr, st_dtype in iter_safetensors_shard(
            shard, drop_cache=drop_cache, skip_predicate=skip_fn
        ):
            if name.endswith(".input_scale"):
                input_scales[name] = float(np.asarray(arr, dtype=np.float32).reshape(-1)[0])
                continue
            st_dtypes[name] = st_dtype
            # Group INT4 (weight_packed, weight_scale, weight_offset) or NVFP4 (weight, weight_scale, weight_scale_2)
            m_suf = re.match(
                r"^(.*)\.(weight_packed|weight_scale_2|weight_scale|weight_offset|weight)$",
                name,
            )
            if m_suf and (
                "weight_packed" in name
                or "weight_offset" in name
                or "weight_scale" in name
            ):
                base, suf = m_suf.group(1), m_suf.group(2)
                parts = pending_packed.setdefault(base, {})
                parts[suf] = (arr, st_dtype)
                if _emit_packed(base, parts):
                    del pending_packed[base]
                continue
            # Also buffer 2D U8 weights temporarily in case weight_scale/weight_scale_2 arrive later (NVFP4).
            if m_suf and m_suf.group(2) == "weight" and st_dtype == "U8" and arr.ndim == 2:
                base = m_suf.group(1)
                parts = pending_packed.setdefault(base, {})
                parts["weight"] = (arr, st_dtype)
                if _emit_packed(base, parts):
                    del pending_packed[base]
                continue

            target = ckpt.drafter_weights if (is_assistant or "dflash" in name.lower()) else ckpt.tensors
            target[name] = _maybe_quant_dense(name, arr, st_dtype, dense_scheme)

    # Finalize any remaining partial grouped quantized linear tensors (e.g. NVFP4 without weight_scale_2).
    for base, parts in pending_packed.items():
        target = ckpt.drafter_weights if (is_assistant or "dflash" in base.lower()) else ckpt.tensors
        if "weight" in parts and "weight_scale" in parts and "weight_min" not in parts:
            w_u8, _ = parts["weight"]
            sc, sc_dt = parts["weight_scale"]
            n = int(w_u8.shape[0])
            k = int(w_u8.shape[1]) * 2
            target[f"{base}.weight"] = QuantizedLinear(
                scheme="nvfp4_g16",
                weight=w_u8,
                scale=sc,
                global_scale=np.float32(1.0),
                out_features=n,
                in_features=k,
                group_size=16,
            )
            st_dtypes[f"{base}.weight::__scale__"] = sc_dt
        else:
            for suf, (arr, st_dtype) in parts.items():
                full_name = f"{base}.{suf}"
                target[full_name] = _maybe_quant_dense(full_name, arr, st_dtype, dense_scheme)

    ckpt.metadata = {
        "num_tensors": len(ckpt.tensors),
        "num_drafter_tensors": len(ckpt.drafter_weights),
        "is_assistant": is_assistant,
        "st_dtypes": st_dtypes,
    }
    if is_assistant:
        ckpt.metadata["drafter_st_dtypes"] = dict(st_dtypes)
    if input_scales:
        ckpt.metadata["input_scales"] = input_scales
    return ckpt


def _load_qwen4(
    shards: List[Path],
    cfg: Dict[str, Any],
    *,
    expert_scheme: str = "w4_g128",
    dense_scheme: str = "bf16",
    drop_cache: bool = True,
    ple_cache_rows: int = 65536,
    include_vision: bool = False,
) -> LoadedCheckpoint:
    ckpt = LoadedCheckpoint(arch="qwen4", config=cfg)
    ple_shards: Dict[int, np.ndarray] = {}
    ple_weight_scale: float = 1.0
    ple_st_dtype: str = "F8_E4M3"
    ple_meta: Dict[str, List[int]] = {}
    pending_exp: Dict[str, Dict[str, Tuple[np.ndarray, str]]] = {}
    st_dtypes: Dict[str, str] = {}
    skip_fn = (lambda n: is_vision_key(n)) if not include_vision else None

    for shard in shards:
        for name, arr, st_dtype in iter_safetensors_shard(
            shard, drop_cache=drop_cache, skip_predicate=skip_fn
        ):
            st_dtypes[name] = st_dtype
            # PLE 128-shard host table
            m_ple = _QWEN4_PLE_SHARD_RE.search(name)
            if m_ple:
                shard_idx = int(m_ple.group(1))
                ple_shards[shard_idx] = arr
                ple_st_dtype = st_dtype
                continue
            if name.endswith("ple_embedding.ngram_embedding.weight_scale"):
                f32 = _bf16_u16_to_f32(arr) if st_dtype == "BF16" and arr.dtype == np.uint16 else arr.astype(np.float32)
                ple_weight_scale = float(f32.reshape(-1)[0])
                continue
            if name.endswith((
                "ple_embedding.layer_multipliers",
                "ple_embedding.ngram_heads_offsets",
                "ple_embedding.ngram_heads_vocab_sizes",
            )):
                ple_meta[name.rsplit(".", 1)[-1]] = [int(x) for x in arr.reshape(-1)]
                continue

            # Routed experts (FP8 block-128) -> stream-convert to W4 g128 or keep FP8
            m_exp = _QWEN4_EXP_RE.match(name)
            if m_exp:
                base, suf = m_exp.group(1), m_exp.group(4)
                entry = pending_exp.setdefault(base, {})
                entry[suf] = (arr, st_dtype)
                if "weight" in entry and "weight_scale_inv" in entry:
                    w_raw, w_dt = entry["weight"]
                    sc_inv, _ = entry["weight_scale_inv"]
                    target = ckpt.mtp_weights if base.startswith("mtp.") else ckpt.tensors
                    if expert_scheme == "w4_g128" and w_dt in ("F8_E4M3", "U8"):
                        target[f"{base}.weight"] = stream_fp8_b128_to_w4_g128(
                            w_raw, sc_inv, group_size=128
                        )
                    else:
                        n, k = int(w_raw.shape[0]), int(w_raw.shape[1])
                        target[f"{base}.weight"] = QuantizedLinear(
                            scheme="fp8_b128",
                            weight=w_raw,
                            scale=sc_inv.astype(np.float32),
                            out_features=n,
                            in_features=k,
                            group_size=128,
                        )
                    del pending_exp[base]
                continue

            # MTP head vs trunk dense tensors
            if name.startswith("mtp."):
                ckpt.mtp_weights[name] = _maybe_quant_dense(name, arr, st_dtype, dense_scheme)
            else:
                ckpt.tensors[name] = _maybe_quant_dense(name, arr, st_dtype, dense_scheme)

    # Flush any unquantized experts without scale_inv (e.g. BF16 repo); fail on orphan scales.
    for base, entry in pending_exp.items():
        if "weight_scale_inv" in entry and "weight" not in entry:
            raise ValueError(f"Orphan weight_scale_inv without weight for {base}")
        for suf, (arr, st_dtype) in entry.items():
            full_name = f"{base}.{suf}"
            target = ckpt.mtp_weights if base.startswith("mtp.") else ckpt.tensors
            target[full_name] = _maybe_quant_dense(full_name, arr, st_dtype, dense_scheme)

    # Assemble Host-RAM PLEHostTable if shards were present
    if ple_shards:
        sorted_ids = sorted(ple_shards.keys())
        if sorted_ids != list(range(len(sorted_ids))):
            raise ValueError(
                f"Non-contiguous PLE shard indices: got {sorted_ids[:10]}... (count={len(sorted_ids)})"
            )
        ordered = [ple_shards[i] for i in sorted_ids]
        text_cfg = cfg.get("text_config", cfg)
        embed_dim = int(text_cfg.get("ple_embed_dim", 2048))
        ngram_size = int(text_cfg.get("ngram_size", 3))
        heads_per = int(text_cfg.get("heads_per_ngram", 8))
        ngram_heads = (ngram_size - 1) * heads_per
        head_dim = int(ordered[0].shape[1])
        hasher = Qwen4NGramHasher(
            vocab_size=int(text_cfg.get("vocab_size", 248320)),
            ngram_size=ngram_size,
            heads_per_ngram=heads_per,
            ngram_vocab_size_base=int(text_cfg.get("ngram_vocab_size_base", 10_000_000)),
            make_ngram_vocab_size_divisible_by=int(
                text_cfg.get("make_ngram_vocab_size_divisible_by", 512)
            ),
            split_ngram_parts=max(1, len(ordered)),
            embed_dim=head_dim * ngram_heads if embed_dim != head_dim * ngram_heads else embed_dim,
            seed=int(text_cfg.get("seed", 1234)),
            eos_token_id=int(
                text_cfg["eos_token_id"][0]
                if isinstance(text_cfg.get("eos_token_id"), list)
                else text_cfg.get("eos_token_id", 248044)
            ),
        )
        fmt = "fp8_e4m3" if ple_st_dtype in ("F8_E4M3", "U8") else (
            "bf16" if ple_st_dtype == "BF16" else "float32"
        )
        ckpt.ple_table = PLEHostTable(
            shards=ordered,
            hasher=hasher,
            storage_format=fmt,
            weight_scale=ple_weight_scale,
            cache_rows=ple_cache_rows,
        )

    ckpt.metadata = {
        "num_tensors": len(ckpt.tensors),
        "num_mtp_tensors": len(ckpt.mtp_weights),
        "num_ple_shards": len(ple_shards),
        "expert_scheme": expert_scheme,
        "st_dtypes": st_dtypes,
    }
    if ple_meta:
        ckpt.metadata["ple_metadata"] = ple_meta
    return ckpt


def _try_prealloc_mistral5_tier(
    cfg: Dict[str, Any],
    hot_slots_per_layer: Optional[int],
) -> Tuple[Optional[TieredExpertManager], Dict[int, int]]:
    """Pre-allocate Mistral 5 ``TieredExpertManager`` from ``params.json`` to avoid 44.6 GiB RAM doubling."""
    raw_cfg = cfg.get("_params", cfg)
    pattern = raw_cfg.get("hybrid_layer_pattern")
    moe_cfg = raw_cfg.get("moe", {}) if isinstance(raw_cfg.get("moe"), dict) else {}
    fq = str(moe_cfg.get("experts_fake_quant", raw_cfg.get("experts_fake_quant", ""))).lower()
    if not (isinstance(pattern, str) and pattern and fq == "mxfp4"):
        return None, {}
    n_experts = moe_cfg.get("num_experts")
    inter = moe_cfg.get("expert_hidden_dim")
    latent = moe_cfg.get("expert_latent_dim")
    if not (n_experts and inter and latent):
        return None, {}
    n_experts, inter, latent = int(n_experts), int(inter), int(latent)
    if latent % 32 != 0 or inter % 32 != 0:
        return None, {}
    _, ffns, sub_to_blk = parse_mistral5_hybrid_pattern(pattern)
    moe_blocks = [b for b, ft in enumerate(ffns) if ft == "moe"]
    if not moe_blocks:
        return None, {}
    moe_block_to_idx = {b: idx for idx, b in enumerate(moe_blocks)}
    sublayer_to_moe_idx: Dict[int, int] = {}
    for si, ch in enumerate(pattern):
        if ch in ("M", "*"):
            b = sub_to_blk[si]
            if b in moe_block_to_idx:
                sublayer_to_moe_idx[si] = moe_block_to_idx[b]

    # Exact packed MXFP4 shapes matching NemoChonk-Nano-95B-A7B-Preview
    comp_shapes = [(inter, latent // 2), (latent, inter // 2)]
    comp_scale_shapes = [(inter, latent // 32), (latent, inter // 32)]
    flat_w_size = sum(r * c for r, c in comp_shapes)
    flat_s_size = sum(r * c for r, c in comp_scale_shapes)
    slots = hot_slots_per_layer if hot_slots_per_layer is not None else max(1, min(n_experts, 64))
    slots = min(slots, n_experts)
    tier = TieredExpertManager(
        n_layers=len(moe_blocks),
        n_experts=n_experts,
        hot_slots_per_layer=slots,
        expert_shape=(flat_w_size,),
        expert_dtype=np.uint8,
        scale_shape=(flat_s_size,),
        scale_dtype=np.uint8,
        prefer_jax=True,
        component_shapes=comp_shapes,
        component_scale_shapes=comp_scale_shapes,
    )
    return tier, sublayer_to_moe_idx


def _load_mistral5(
    shards: List[Path],
    cfg: Dict[str, Any],
    *,
    hot_slots_per_layer: Optional[int] = None,
    dense_scheme: str = "bf16",
    drop_cache: bool = True,
    include_vision: bool = False,
) -> LoadedCheckpoint:
    ckpt = LoadedCheckpoint(arch="mistral5", config=cfg)
    raw_cfg = cfg.get("_params", cfg)
    pending_exp: Dict[str, Dict[str, np.ndarray]] = {}
    st_dtypes: Dict[str, str] = {}
    prealloc_tier, sub_to_moe_idx = _try_prealloc_mistral5_tier(cfg, hot_slots_per_layer)
    use_megatron = _uses_megatron_sublayer_naming(raw_cfg)
    # Only enable streaming direct-write into prealloc_tier when megatron sublayer naming is declared.
    if prealloc_tier is not None and not use_megatron:
        prealloc_tier = None
        sub_to_moe_idx = {}

    # Streaming direct-write state (avoids 44.625 GiB raw_experts list doubling!)
    pending_pair: Dict[Tuple[int, int], Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    exp_record_count = 0
    # Fallback accumulator (for tiny synthetic configs without complete params.json metadata).
    exp_layers_seen: set[int] = set()
    max_expert_id = -1
    raw_experts: List[Tuple[int, int, str, np.ndarray, np.ndarray]] = []

    def _skip_m5(name: str) -> bool:
        if name.endswith(".qscale_weight") or name.endswith(".qscale_act"):
            return True
        if not include_vision and is_vision_key(name):
            return True
        return False

    for shard in shards:
        for name, arr, st_dtype in iter_safetensors_shard(
            shard, drop_cache=drop_cache, skip_predicate=_skip_m5
        ):
            st_dtypes[name] = st_dtype
            is_mtp = name.startswith("mtp_") or name.startswith("mtp.")
            m_exp = _MISTRAL5_EXP_RE.match(name)
            if m_exp and not is_mtp:
                base, layer_s, eid_s, proj, suf = (
                    m_exp.group(1),
                    int(m_exp.group(2)),
                    int(m_exp.group(3)),
                    m_exp.group(4),
                    m_exp.group(5),
                )
                entry = pending_exp.setdefault(base, {})
                entry[suf] = arr
                if "weight" in entry and "weight_scale" in entry:
                    w_u8 = entry["weight"]
                    s_u8 = entry["weight_scale"]
                    del pending_exp[base]
                    exp_record_count += 1
                    if prealloc_tier is not None and layer_s in sub_to_moe_idx:
                        m_idx = sub_to_moe_idx[layer_s]
                        pdict = pending_pair.setdefault((m_idx, eid_s), {})
                        pdict[proj] = (w_u8, s_u8)
                        if "w1" in pdict and "w2" in pdict:
                            w_cat = np.concatenate(
                                [pdict["w1"][0].ravel(), pdict["w2"][0].ravel()], axis=0
                            )
                            s_cat = np.concatenate(
                                [pdict["w1"][1].ravel(), pdict["w2"][1].ravel()], axis=0
                            )
                            prealloc_tier.set_host_expert(m_idx, eid_s, w_cat, s_cat)
                            del pending_pair[(m_idx, eid_s)]
                    else:
                        exp_layers_seen.add(layer_s)
                        max_expert_id = max(max_expert_id, eid_s)
                        raw_experts.append((layer_s, eid_s, proj, w_u8, s_u8))
                continue

            if is_mtp:
                ckpt.mtp_weights[name] = _maybe_quant_dense(name, arr, st_dtype, dense_scheme)
            else:
                ckpt.tensors[name] = _maybe_quant_dense(name, arr, st_dtype, dense_scheme)

    # Flush any unmatched expert entries cleanly.
    for base, entry in pending_exp.items():
        for suf, arr in entry.items():
            ckpt.tensors[f"{base}.{suf}"] = arr

    layer_index_map: Dict[int, int] = {}
    if prealloc_tier is not None and not raw_experts:
        if pending_pair:
            # Partial pair (unexpected in valid NemoChonk checkpoints) — fail loudly.
            first_k = next(iter(pending_pair))
            raise ValueError(
                f"Incomplete MXFP4 expert pairs remaining after load: {len(pending_pair)} (e.g. {first_k})"
            )
        prealloc_tier.pin_host_segments()
        prealloc_tier.warmup_fill()
        ckpt.expert_tier = prealloc_tier
        layer_index_map = dict(sub_to_moe_idx)
    elif raw_experts:
        # Sort layer indices numerically so shard encounter order never scrambles moe_layer_idx!
        sorted_layers = sorted(exp_layers_seen)
        layer_index_map = {ls: idx for idx, ls in enumerate(sorted_layers)}
        n_moe_layers = len(sorted_layers)
        n_experts = max_expert_id + 1
        projs_seen = sorted({p for _, _, p, _, _ in raw_experts})
        sample_by_proj = {p: next(t for t in raw_experts if t[2] == p) for p in projs_seen}
        comp_shapes = [tuple(int(d) for d in sample_by_proj[p][3].shape) for p in projs_seen]
        comp_scale_shapes = [tuple(int(d) for d in sample_by_proj[p][4].shape) for p in projs_seen]
        flat_w_size = sum(int(np.prod(s)) for s in comp_shapes)
        flat_s_size = sum(int(np.prod(s)) for s in comp_scale_shapes)
        slots = hot_slots_per_layer if hot_slots_per_layer is not None else max(1, min(n_experts, 64))
        slots = min(slots, n_experts)

        tier = TieredExpertManager(
            n_layers=n_moe_layers,
            n_experts=n_experts,
            hot_slots_per_layer=slots,
            expert_shape=(flat_w_size,),
            expert_dtype=np.uint8,
            scale_shape=(flat_s_size,),
            scale_dtype=np.uint8,
            prefer_jax=True,
            component_shapes=comp_shapes,
            component_scale_shapes=comp_scale_shapes,
        )
        grouped: Dict[Tuple[int, int], Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
        for layer_s, eid, proj, w_u8, s_u8 in raw_experts:
            grouped.setdefault((layer_index_map[layer_s], eid), {})[proj] = (w_u8, s_u8)
        for (l_idx, eid), pdict in grouped.items():
            w_parts = [pdict[p][0].ravel() for p in projs_seen if p in pdict]
            s_parts = [pdict[p][1].ravel() for p in projs_seen if p in pdict]
            w_cat = np.concatenate(w_parts, axis=0)
            s_cat = np.concatenate(s_parts, axis=0)
            if w_cat.size == flat_w_size and s_cat.size == flat_s_size:
                tier.set_host_expert(l_idx, eid, w_cat, s_cat)
        tier.pin_host_segments()
        tier.warmup_fill()
        ckpt.expert_tier = tier

    ckpt.metadata = {
        "num_tensors": len(ckpt.tensors),
        "num_mtp_tensors": len(ckpt.mtp_weights),
        "num_moe_layers": ckpt.expert_tier.n_layers if ckpt.expert_tier is not None else 0,
        "num_expert_records": exp_record_count,
        "layer_index_map": layer_index_map,
        "st_dtypes": st_dtypes,
    }
    return ckpt


def load_hf_checkpoint(
    model_dir: Union[str, os.PathLike[str]],
    *,
    arch: str = "auto",
    expert_scheme: str = "w4_g128",
    dense_scheme: str = "bf16",
    hot_slots_per_layer: Optional[int] = None,
    ple_cache_rows: int = 65536,
    drop_cache: bool = True,
    include_vision: bool = False,
) -> LoadedCheckpoint:
    """Stream-load a HuggingFace safetensors directory for any Trill target model."""
    p = Path(model_dir)
    cfg = load_model_config(p)
    resolved_arch = detect_model_arch(cfg) if arch == "auto" else arch
    shards = list_safetensors_shards(p)
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {p}")

    is_assistant = "dflash" in str(cfg.get("architectures", "")).lower() or "assistant" in p.name.lower()
    if resolved_arch == "muse_glimmer":
        return _load_muse_glimmer(
            shards,
            cfg,
            drop_cache=drop_cache,
            dense_scheme=dense_scheme,
            is_assistant=is_assistant,
            include_vision=include_vision,
        )
    if resolved_arch == "qwen4":
        return _load_qwen4(
            shards,
            cfg,
            expert_scheme=expert_scheme,
            dense_scheme=dense_scheme,
            drop_cache=drop_cache,
            ple_cache_rows=ple_cache_rows,
            include_vision=include_vision,
        )
    if resolved_arch == "mistral5":
        return _load_mistral5(
            shards,
            cfg,
            hot_slots_per_layer=hot_slots_per_layer,
            dense_scheme=dense_scheme,
            drop_cache=drop_cache,
            include_vision=include_vision,
        )
    raise ValueError(f"Unsupported architecture: {resolved_arch}")


# ---------------------------------------------------------------------------
# .trill Pre-Packed Binary Checkpoint Cache (save / load)
# ---------------------------------------------------------------------------
def _align_up(x: int, align: int = TRILL_ALIGN) -> int:
    rem = x % align
    return x if rem == 0 else x + (align - rem)


def _flatten_group(
    group_name: str,
    mapping: Dict[str, Union[np.ndarray, QuantizedLinear]],
    entries: List[Dict[str, Any]],
    blobs: List[bytes],
    cur_offset: int,
) -> int:
    def _push_array(key: str, arr: np.ndarray, extra: Dict[str, Any]) -> int:
        nonlocal cur_offset
        c = np.ascontiguousarray(arr)
        raw = c.tobytes()
        padded_off = _align_up(cur_offset)
        if padded_off > cur_offset:
            blobs.append(b"\x00" * (padded_off - cur_offset))
            cur_offset = padded_off
        meta: Dict[str, Any] = {
            "group": group_name,
            "name": key,
            "dtype": str(c.dtype),
            "shape": list(c.shape),
            "offset": cur_offset,
            "nbytes": len(raw),
        }
        meta.update(extra)
        entries.append(meta)
        blobs.append(raw)
        cur_offset += len(raw)
        return cur_offset

    for name, val in mapping.items():
        if isinstance(val, QuantizedLinear):
            qmeta = {
                "kind": "quant",
                "scheme": val.scheme,
                "out_features": val.out_features,
                "in_features": val.in_features,
                "group_size": val.group_size,
            }
            _push_array(f"{name}::__weight__", np.asarray(val.weight), {**qmeta, "slot": "weight", "key": name})
            if val.scale is not None:
                _push_array(f"{name}::__scale__", np.asarray(val.scale), {**qmeta, "slot": "scale", "key": name})
            if val.offset is not None:
                _push_array(f"{name}::__offset__", np.asarray(val.offset), {**qmeta, "slot": "offset", "key": name})
            if val.global_scale is not None:
                _push_array(
                    f"{name}::__global_scale__",
                    np.asarray(val.global_scale),
                    {**qmeta, "slot": "global_scale", "key": name},
                )
        else:
            _push_array(name, np.asarray(val), {"kind": "dense"})
    return cur_offset


def save_trill_checkpoint(
    path: Union[str, os.PathLike[str]],
    ckpt: LoadedCheckpoint,
) -> Path:
    """Save a pre-packed ``.trill`` checkpoint (JSON header + 64B-aligned blob)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    blobs: List[bytes] = []
    cur_offset = 0
    cur_offset = _flatten_group("tensors", ckpt.tensors, entries, blobs, cur_offset)
    cur_offset = _flatten_group("mtp_weights", ckpt.mtp_weights, entries, blobs, cur_offset)
    cur_offset = _flatten_group("drafter_weights", ckpt.drafter_weights, entries, blobs, cur_offset)

    extra_meta: Dict[str, Any] = {}
    if ckpt.ple_table is not None:
        pt = ckpt.ple_table
        h = pt.hasher
        extra_meta["ple_table"] = {
            "storage_format": pt.storage_format,
            "weight_scale": float(pt.weight_scale),
            "cache_rows": int(pt.cache.capacity),
            "hasher": {
                "vocab_size": h.vocab_size,
                "ngram_size": h.ngram_size,
                "heads_per_ngram": h.heads_per_ngram,
                "ngram_vocab_size_base": h.ngram_vocab_size_base,
                "make_ngram_vocab_size_divisible_by": h.divisible_by,
                "split_ngram_parts": h.split_ngram_parts,
                "embed_dim": h.embed_dim,
                "seed": h.seed,
                "eos_token_id": h.eos_token_id,
                "ple_layer_index": h.ple_layer_index,
            },
        }
        ple_map: Dict[str, Union[np.ndarray, QuantizedLinear]] = {
            f"shard_{i}": s for i, s in enumerate(pt.shards)
        }
        if pt.row_scales is not None:
            for i, s in enumerate(pt.row_scales):
                ple_map[f"row_scale_{i}"] = s
        if pt.row_offsets is not None:
            for i, s in enumerate(pt.row_offsets):
                ple_map[f"row_offset_{i}"] = s
        cur_offset = _flatten_group("ple_table", ple_map, entries, blobs, cur_offset)

    if ckpt.expert_tier is not None:
        et = ckpt.expert_tier
        extra_meta["expert_tier"] = {
            "n_layers": et.n_layers,
            "n_experts": et.n_experts,
            "hot_slots_per_layer": et.hot_slots_per_layer,
            "expert_shape": list(et.expert_shape),
            "expert_dtype": str(et.expert_dtype),
            "scale_shape": list(et.scale_shape) if et.scale_shape is not None else None,
            "scale_dtype": str(et.scale_dtype),
            "component_shapes": [list(s) for s in et.component_shapes] if et.component_shapes else None,
            "component_scale_shapes": (
                [list(s) for s in et.component_scale_shapes] if et.component_scale_shapes else None
            ),
        }
        et_host_w, et_host_s = et.export_host_arrays()
        et_map: Dict[str, Union[np.ndarray, QuantizedLinear]] = {
            "host_weights": et_host_w,
        }
        if et_host_s is not None:
            et_map["host_scales"] = et_host_s
        cur_offset = _flatten_group("expert_tier", et_map, entries, blobs, cur_offset)

    header_obj = {
        "arch": ckpt.arch,
        "config": ckpt.config,
        "metadata": ckpt.metadata,
        "extra": extra_meta,
        "entries": entries,
    }
    hdr_raw = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    # Pad header JSON with spaces to 64-byte alignment relative to start of file.
    unpadded_total = _TRILL_PREAMBLE_SIZE + len(hdr_raw)
    padded_total = _align_up(unpadded_total)
    hdr_padded = hdr_raw + b" " * (padded_total - unpadded_total)

    preamble = struct.pack(
        _TRILL_PREAMBLE_FMT, TRILL_MAGIC, TRILL_VERSION, len(hdr_padded), TRILL_ALIGN
    )
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(preamble)
        f.write(hdr_padded)
        for b in blobs:
            f.write(b)
    os.replace(tmp, p)
    return p


def load_trill_checkpoint(
    path: Union[str, os.PathLike[str]],
    *,
    mmap: bool = True,
) -> LoadedCheckpoint:
    """Load a pre-packed ``.trill`` checkpoint (zero-copy mmap optional)."""
    p = Path(path)
    with open(p, "rb") as f:
        pre = f.read(_TRILL_PREAMBLE_SIZE)
        if len(pre) != _TRILL_PREAMBLE_SIZE:
            raise ValueError("Truncated .trill preamble")
        magic, version, hdr_len, align = struct.unpack(_TRILL_PREAMBLE_FMT, pre)
        if magic != TRILL_MAGIC:
            raise ValueError(f"Invalid .trill magic: {magic!r}")
        if version != TRILL_VERSION:
            raise ValueError(f"Unsupported .trill version: {version}")
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError("Truncated .trill header JSON")
        header_obj = json.loads(hdr_raw.decode("utf-8"))
        blob_start = _TRILL_PREAMBLE_SIZE + hdr_len

    if mmap:
        mm = np.memmap(p, dtype=np.uint8, mode="r", offset=blob_start)
    else:
        mm = np.frombuffer(p.read_bytes()[blob_start:], dtype=np.uint8)

    ckpt = LoadedCheckpoint(
        arch=str(header_obj["arch"]),
        config=dict(header_obj.get("config", {})),
        metadata=dict(header_obj.get("metadata", {})),
    )
    ple_bucket: Dict[str, np.ndarray] = {}
    et_bucket: Dict[str, np.ndarray] = {}
    groups = {
        "tensors": ckpt.tensors,
        "mtp_weights": ckpt.mtp_weights,
        "drafter_weights": ckpt.drafter_weights,
        "ple_table": ple_bucket,
        "expert_tier": et_bucket,
    }
    quant_buckets: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for e in header_obj.get("entries", []):
        off = int(e["offset"])
        nbytes = int(e["nbytes"])
        shape = tuple(int(d) for d in e["shape"])
        dtype = np.dtype(e["dtype"])
        raw_slice = mm[off : off + nbytes]
        arr = raw_slice.view(dtype).reshape(shape)
        if not mmap:
            arr = arr.copy()
        grp_name = e["group"]
        if e.get("kind") == "quant":
            key = (grp_name, e["key"])
            qb = quant_buckets.setdefault(
                key,
                {
                    "scheme": e["scheme"],
                    "out_features": int(e["out_features"]),
                    "in_features": int(e["in_features"]),
                    "group_size": int(e["group_size"]),
                },
            )
            qb[e["slot"]] = arr
        else:
            groups[grp_name][e["name"]] = arr

    for (grp_name, key_name), qb in quant_buckets.items():
        groups[grp_name][key_name] = QuantizedLinear(
            scheme=qb["scheme"],
            weight=qb["weight"],
            scale=qb.get("scale"),
            offset=qb.get("offset"),
            global_scale=qb.get("global_scale"),
            out_features=qb["out_features"],
            in_features=qb["in_features"],
            group_size=qb["group_size"],
        )

    extra_meta = header_obj.get("extra", {}) or {}
    if "ple_table" in extra_meta and ple_bucket:
        pm = extra_meta["ple_table"]
        shard_keys = sorted(
            (k for k in ple_bucket if k.startswith("shard_")),
            key=lambda s: int(s.split("_", 1)[1]),
        )
        shards = [ple_bucket[k] for k in shard_keys]
        rs_keys = sorted(
            (k for k in ple_bucket if k.startswith("row_scale_")),
            key=lambda s: int(s.split("_", 1)[1]),
        )
        ro_keys = sorted(
            (k for k in ple_bucket if k.startswith("row_offset_")),
            key=lambda s: int(s.split("_", 1)[1]),
        )
        ckpt.ple_table = PLEHostTable(
            shards=shards,
            hasher=Qwen4NGramHasher(**pm["hasher"]),
            storage_format=pm["storage_format"],
            weight_scale=float(pm["weight_scale"]),
            row_scales=[ple_bucket[k] for k in rs_keys] if rs_keys else None,
            row_offsets=[ple_bucket[k] for k in ro_keys] if ro_keys else None,
            cache_rows=int(pm.get("cache_rows", 65536)),
        )

    if "expert_tier" in extra_meta and "host_weights" in et_bucket:
        em = extra_meta["expert_tier"]
        et = TieredExpertManager(
            n_layers=int(em["n_layers"]),
            n_experts=int(em["n_experts"]),
            hot_slots_per_layer=int(em["hot_slots_per_layer"]),
            expert_shape=tuple(int(d) for d in em["expert_shape"]),
            expert_dtype=np.dtype(em["expert_dtype"]),
            scale_shape=tuple(int(d) for d in em["scale_shape"]) if em.get("scale_shape") else None,
            scale_dtype=np.dtype(em.get("scale_dtype", "uint8")),
            prefer_jax=True,
            component_shapes=(
                [tuple(int(d) for d in s) for s in em["component_shapes"]]
                if em.get("component_shapes")
                else None
            ),
            component_scale_shapes=(
                [tuple(int(d) for d in s) for s in em["component_scale_shapes"]]
                if em.get("component_scale_shapes")
                else None
            ),
        )
        hw = et_bucket["host_weights"]
        hs = et_bucket.get("host_scales")
        for l_idx in range(et.n_layers):
            for e_idx in range(et.n_experts):
                et.set_host_expert(
                    l_idx,
                    e_idx,
                    hw[l_idx, e_idx],
                    hs[l_idx, e_idx] if hs is not None else None,
                )
        et.pin_host_segments()
        et.warmup_fill()
        ckpt.expert_tier = et

    return ckpt


def __getattr__(name: str):
    if name in ("build_model_and_params", "convert_to_trill_cache", "load_tokenizer"):
        from trill.weights import adapter

        return getattr(adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "TRILL_MAGIC",
    "TRILL_VERSION",
    "TRILL_ALIGN",
    "is_vision_key",
    "parse_mistral5_hybrid_pattern",
    "_uses_megatron_sublayer_naming",
    "_should_quantize_dense",
    "drop_file_page_cache",
    "madvise_dontneed_buffer",
    "load_model_config",
    "detect_model_arch",
    "list_safetensors_shards",
    "iter_safetensors_shard",
    "LoadedCheckpoint",
    "load_hf_checkpoint",
    "save_trill_checkpoint",
    "load_trill_checkpoint",
]
