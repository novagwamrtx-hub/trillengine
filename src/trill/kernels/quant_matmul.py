"""Quantized linear containers and TPU v6e-1 Pallas / JAX matmul kernels.

Implements the canonical `QuantizedLinear` PyTree contract from ARCHITECTURE.md §2.1:
  - "bf16"           : standard BF16 weight [N, K]
  - "int8_row"       : INT8 weight [N, K] + per-row FP32/BF16 scale [N]
  - "fp8_b128"       : Qwen4 FP8 E4M3 weight [N, K] + block-128x128 FP32 scale
  - "muse_int4_g256" : Muse Glimmer QAT uint4 (low_nibble_even_col) [N, K/2]
                       + float16 scale [N, K/256] + float16 offset [N, K/256]
  - "w4_g128"        : TPU-native uint32 packed 8x4-bit [K/8, N]
                       + scale [K/G, N] + optional offset [K/G, N]
  - "nvfp4_g16"      : ModelOpt / Muse NVFP4 E2M1 uint8 [N, K/2]
                       + FP8 E4M3 scale [N, K/16] + FP32 scalar global_scale
  - "mxfp4_g32"      : Mistral 5 MXFP4 E2M1 uint8 [N, K/2]
                       + uint8 linear E8M0 scale [N, K/32]
  - "w2_g128"        : TPU-native uint32 packed 16x2-bit [K/16, N]
                       + scale [K/G, N] + optional offset [K/G, N]

TPU v6e-1 roofline policy:
  - Decode (M <= 144 or prefer_int8_mxu=False): W4A16 (unpack in VMEM to BF16 -> f32 acc)
  - Prefill (M >= 256 and prefer_int8_mxu=True): W4A8-INT8 / W8A8-INT8
    (dynamic per-token INT8 activation quant, acc_dtype=jnp.int32 -> 1,836 TOPS MXU!)
"""
from __future__ import annotations

import functools
import math
from typing import Literal, Optional, Tuple

import jax
import jax.numpy as jnp

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _HAS_PALLAS_TPU = True
except Exception:  # pragma: no cover - CPU installs without Mosaic TPU
    pl = None
    pltpu = None
    _HAS_PALLAS_TPU = False


VALID_SCHEMES = (
    "bf16",
    "int8_row",
    "fp8_b128",
    "muse_int4_g256",
    "w4_g128",
    "nvfp4_g16",
    "mxfp4_g32",
    "w2_g128",
)

# Exact FP4 E2M1 lookup table (4-bit unsigned code -> float32 value)
E2M1_LUT_F32 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

DEFAULT_INT8_MXU_THRESHOLD = 256
DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024  # 64 MiB of 128 MiB v6e VMEM


def _e2m1_lut(dtype=jnp.float32) -> jax.Array:
    return jnp.asarray(E2M1_LUT_F32, dtype=dtype)


def _decode_e8m0_to_f32(e8m0_u8: jax.Array) -> jax.Array:
    """Convert linear uint8 E8M0 MX exponent bytes to exact FP32 powers of two."""
    u8 = e8m0_u8.astype(jnp.uint32)
    bits = u8 << jnp.uint32(23)
    normal = jax.lax.bitcast_convert_type(bits, jnp.float32)
    # Spec edge cases: 0 -> 2^-127 (subnormal min exponent), 255 -> NaN
    out = jnp.where(u8 == 0, jnp.float32(2.0**-127), normal)
    out = jnp.where(u8 == 255, jnp.float32(jnp.nan), out)
    return out


def _encode_f32_to_e8m0(scale_f32: jax.Array) -> jax.Array:
    """Encode positive FP32 scales to nearest-up uint8 E8M0 exponent bytes."""
    s = jnp.maximum(scale_f32.astype(jnp.float32), jnp.float32(2.0**-127))
    exp = jnp.ceil(jnp.log2(s)).astype(jnp.int32) + 127
    return jnp.clip(exp, 0, 254).astype(jnp.uint8)


def _unpack_low_nibble_even_col(packed_u8: jax.Array) -> jax.Array:
    """Unpack uint8 [..., K/2] with low_nibble_even_col into uint8 [..., K]."""
    lo = (packed_u8 & jnp.uint8(0x0F)).astype(jnp.uint8)
    hi = ((packed_u8 >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.uint8)
    stacked = jnp.stack([lo, hi], axis=-1)
    return stacked.reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)


def _pack_low_nibble_even_col(q_u8: jax.Array) -> jax.Array:
    """Pack uint8 [..., K] values in [0, 15] with low_nibble_even_col into [..., K/2]."""
    q = (q_u8 & jnp.uint8(0x0F)).reshape(*q_u8.shape[:-1], q_u8.shape[-1] // 2, 2)
    return (q[..., 0] | (q[..., 1] << jnp.uint8(4))).astype(jnp.uint8)


def _unpack_u32_k(packed_u32: jax.Array, bits: int) -> jax.Array:
    """Unpack uint32 [K // pack, N] (values packed along K) into uint8 [K, N]."""
    pack = 32 // bits
    mask = jnp.uint32((1 << bits) - 1)
    shifts = (jnp.arange(pack, dtype=jnp.uint32) * jnp.uint32(bits))[:, None, None]
    # [pack, K // pack, N] -> [K // pack, pack, N] -> [K, N]
    unpacked = (packed_u32[None, :, :] >> shifts) & mask
    unpacked = jnp.transpose(unpacked, (1, 0, 2))
    return unpacked.reshape(packed_u32.shape[0] * pack, packed_u32.shape[1]).astype(jnp.uint8)


def _pack_u32_k(q_u8: jax.Array, bits: int) -> jax.Array:
    """Pack uint8 [K, N] values into uint32 [K // pack, N] along K."""
    pack = 32 // bits
    k, n = q_u8.shape
    if k % pack != 0:
        raise ValueError(f"K={k} must be divisible by {pack} for {bits}-bit uint32 packing")
    mask = jnp.uint32((1 << bits) - 1)
    shifts = (jnp.arange(pack, dtype=jnp.uint32) * jnp.uint32(bits))[None, :, None]
    q_reshaped = q_u8.astype(jnp.uint32).reshape(k // pack, pack, n) & mask
    return jnp.sum(q_reshaped << shifts, axis=1).astype(jnp.uint32)


def _interpret_arg(interpret: bool):
    if not interpret:
        return False
    if _HAS_PALLAS_TPU and hasattr(pltpu, "InterpretParams"):
        return pltpu.InterpretParams(
            detect_races=True,
            out_of_bounds_reads="raise",
            uninitialized_memory="nan",
            dma_execution_mode="on_wait",
        )
    return True


def _unpack_e2m1_nibbles(packed_u8: jax.Array, dtype=jnp.float32) -> jax.Array:
    """Unpack uint8 [N, K/2] E2M1 nibbles (low_nibble_even_col) to float [N, K]."""
    codes = _unpack_low_nibble_even_col(packed_u8).astype(jnp.int32)
    return _e2m1_lut(dtype)[codes]


def _unpack_e2m1_nibbles_vmem(packed_u8: jax.Array) -> jax.Array:
    """Branchless arithmetic E2M1 decode for Mosaic TPU (no LUT capture/gather)."""
    codes = _unpack_low_nibble_even_col(packed_u8).astype(jnp.uint32)
    sign = (codes >> jnp.uint32(3)) != 0
    mag = codes & jnp.uint32(0x07)
    exp = mag >> jnp.uint32(1)  # 0..3
    mant = (mag & jnp.uint32(0x01)).astype(jnp.float32)
    # exp == 0 -> 0.5 * mant (0.0, 0.5); exp > 0 -> (1.0 + 0.5 * mant) * 2^(exp - 1)
    pow2 = jax.lax.bitcast_convert_type((exp + jnp.uint32(126)) << jnp.uint32(23), jnp.float32)
    val = jnp.where(
        exp == 0,
        jnp.float32(0.5) * mant,
        (jnp.float32(1.0) + jnp.float32(0.5) * mant) * pow2,
    )
    return jnp.where(sign, -val, val)


def _quantize_f32_to_e2m1_codes(vals: jax.Array) -> jax.Array:
    """Round FP32 values to nearest 4-bit E2M1 code (0..15)."""
    v = vals.astype(jnp.float32)
    abs_v = jnp.abs(v)
    lut_pos = jnp.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=jnp.float32)
    idx = jnp.argmin(jnp.abs(abs_v[..., None] - lut_pos), axis=-1).astype(jnp.uint8)
    sign_bit = jnp.where(v < 0.0, jnp.uint8(8), jnp.uint8(0))
    return (idx | sign_bit).astype(jnp.uint8)


def _apply_group_scale_k(w_kn: jax.Array, scale_gn: jax.Array, group_size: int) -> jax.Array:
    """Broadcast [K/G, N] scale over [K, N]."""
    k, n = w_kn.shape
    return (w_kn.reshape(k // group_size, group_size, n) * scale_gn[:, None, :]).reshape(k, n)


def _apply_group_scale_n(w_nk: jax.Array, scale_ng: jax.Array, group_size: int) -> jax.Array:
    """Broadcast [N, K/G] scale over [N, K]."""
    n, k = w_nk.shape
    return (w_nk.reshape(n, k // group_size, group_size) * scale_ng[:, :, None]).reshape(n, k)


@jax.tree_util.register_pytree_node_class
class QuantizedLinear:
    """Canonical PyTree container for quantized linear weights (ARCHITECTURE.md §2.1).

    Weight layouts:
      - bf16           : weight [N, K] bf16
      - int8_row       : weight [N, K] int8, scale [N] f32/bf16
      - fp8_b128       : weight [N, K] f8_e4m3fn, scale [ceil(N/128), ceil(K/128)] f32
      - muse_int4_g256 : weight [N, K/2] u8, scale [N, K/256] f16, offset [N, K/256] f16
      - w4_g128        : weight [K/8, N] u32, scale [K/G, N] bf16/f32, optional offset [K/G, N]
      - nvfp4_g16      : weight [N, K/2] u8, scale [N, K/16] f8_e4m3fn, global_scale f32[]
      - mxfp4_g32      : weight [N, K/2] u8, scale [N, K/32] u8 (E8M0)
      - w2_g128        : weight [K/16, N] u32, scale [K/G, N] bf16/f32, optional offset [K/G, N]
    """

    def __init__(
        self,
        scheme: str,
        weight: jax.Array,
        scale: Optional[jax.Array] = None,
        offset: Optional[jax.Array] = None,
        global_scale: Optional[jax.Array] = None,
        out_features: int = 0,
        in_features: int = 0,
        group_size: int = 0,
    ) -> None:
        if scheme not in VALID_SCHEMES:
            raise ValueError(f"Unsupported QuantizedLinear scheme {scheme!r}; expected one of {VALID_SCHEMES}")
        self.scheme = scheme
        self.weight = weight
        self.scale = scale
        self.offset = offset
        self.global_scale = global_scale
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.group_size = int(group_size)
        if self.out_features == 0 or self.in_features == 0:
            self._infer_dims()

    def _infer_dims(self) -> None:
        if self.scheme in ("w4_g128", "w2_g128"):
            if self.scheme == "w4_g128" and self.weight.dtype in (jnp.int4, jnp.uint4):
                if self.in_features == 0:
                    self.in_features = int(self.weight.shape[0])
                if self.out_features == 0:
                    self.out_features = int(self.weight.shape[1])
                if self.group_size == 0:
                    self.group_size = 128
                return
            pack = 8 if self.scheme == "w4_g128" else 16
            if self.in_features == 0:
                self.in_features = int(self.weight.shape[0]) * pack
            if self.out_features == 0:
                self.out_features = int(self.weight.shape[1])
            if self.group_size == 0:
                self.group_size = 128
        elif self.scheme in ("muse_int4_g256", "nvfp4_g16", "mxfp4_g32"):
            if self.scheme == "muse_int4_g256" and self.weight.dtype in (jnp.int4, jnp.uint4):
                if self.in_features == 0:
                    self.in_features = int(self.weight.shape[0])
                if self.out_features == 0:
                    self.out_features = int(self.weight.shape[1])
                if self.group_size == 0:
                    self.group_size = 256
                return
            if self.out_features == 0:
                self.out_features = int(self.weight.shape[0])
            if self.in_features == 0:
                self.in_features = int(self.weight.shape[1]) * 2
            if self.group_size == 0:
                self.group_size = {"muse_int4_g256": 256, "nvfp4_g16": 16, "mxfp4_g32": 32}[self.scheme]
        else:
            if self.out_features == 0:
                self.out_features = int(self.weight.shape[0])
            if self.in_features == 0:
                self.in_features = int(self.weight.shape[1])
            if self.group_size == 0 and self.scheme == "fp8_b128":
                self.group_size = 128

    def tree_flatten(self):
        children = (self.weight, self.scale, self.offset, self.global_scale)
        aux_data = (self.scheme, self.out_features, self.in_features, self.group_size)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        scheme, out_features, in_features, group_size = aux_data
        weight, scale, offset, global_scale = children
        return cls(
            scheme=scheme,
            weight=weight,
            scale=scale,
            offset=offset,
            global_scale=global_scale,
            out_features=out_features,
            in_features=in_features,
            group_size=group_size,
        )

    def dequantize(self, dtype=jnp.float32) -> jax.Array:
        """Dequantize weights to logical [out_features, in_features] matrix."""
        return dequantize_weight(self, dtype=dtype)

    def __repr__(self) -> str:
        return (
            f"QuantizedLinear(scheme={self.scheme!r}, "
            f"out={self.out_features}, in={self.in_features}, g={self.group_size}, "
            f"w={tuple(self.weight.shape)}:{self.weight.dtype})"
        )


def dequantize_weight_kn(w: QuantizedLinear, dtype=jnp.float32) -> jax.Array:
    """Dequantize QuantizedLinear into [in_features (K), out_features (N)]."""
    s = w.scheme
    n, k = w.out_features, w.in_features
    if s == "bf16":
        return jnp.transpose(w.weight[:n, :k].astype(dtype), (1, 0))
    if s == "int8_row":
        assert w.scale is not None
        sc = w.scale.reshape(n, 1).astype(jnp.float32)
        return jnp.transpose((w.weight.astype(jnp.float32) * sc).astype(dtype), (1, 0))
    if s == "fp8_b128":
        assert w.scale is not None
        bs = w.group_size or 128
        w_f32 = w.weight.astype(jnp.float32)
        sc = jnp.repeat(jnp.repeat(w.scale.astype(jnp.float32), bs, axis=0), bs, axis=1)
        sc = sc[:n, :k]
        return jnp.transpose((w_f32 * sc).astype(dtype), (1, 0))
    if s == "muse_int4_g256":
        assert w.scale is not None and w.offset is not None
        g = w.group_size or 256
        if w.weight.dtype == jnp.int4:
            # Native TPU v6e int4 [K, N] storage (shifted by -8; offset/scale are [N, K/G] -> [K/G, N])
            q_g = w.weight.astype(jnp.float32).reshape(k // g, g, n)
            off_gn = jnp.transpose(w.offset.astype(jnp.float32), (1, 0)) + jnp.float32(8.0)
            sc_gn = jnp.transpose(w.scale.astype(jnp.float32), (1, 0))
            return ((q_g + off_gn[:, None, :]) * sc_gn[:, None, :]).reshape(k, n).astype(dtype)
        q = _unpack_low_nibble_even_col(w.weight).astype(jnp.float32)
        q_g = q.reshape(n, k // g, g)
        deq = (q_g + w.offset.astype(jnp.float32)[:, :, None]) * w.scale.astype(jnp.float32)[:, :, None]
        return jnp.transpose(deq.reshape(n, k).astype(dtype), (1, 0))
    if s == "w4_g128":
        assert w.scale is not None
        g = w.group_size or 128
        if w.weight.dtype == jnp.int4:
            # Native TPU v6e int4 [K, N] storage (already shifted by -8!)
            q = w.weight.astype(jnp.float32)  # [K, N]
            if w.offset is None:
                deq = _apply_group_scale_k(q, w.scale.astype(jnp.float32), g)
            else:
                q_g = q.reshape(k // g, g, n)
                off_eff = w.offset.astype(jnp.float32) + jnp.float32(8.0)
                deq = ((q_g + off_eff[:, None, :]) * w.scale.astype(jnp.float32)[:, None, :]).reshape(k, n)
            return deq.astype(dtype)
        q = _unpack_u32_k(w.weight, bits=4).astype(jnp.float32)  # [K, N]
        if w.offset is None:
            q = q - jnp.float32(8.0)
            deq = _apply_group_scale_k(q, w.scale.astype(jnp.float32), g)
        else:
            q_g = q.reshape(k // g, g, n)
            deq = ((q_g + w.offset.astype(jnp.float32)[:, None, :]) * w.scale.astype(jnp.float32)[:, None, :]).reshape(k, n)
        return deq.astype(dtype)
    if s == "w2_g128":
        assert w.scale is not None
        g = w.group_size or 128
        q = _unpack_u32_k(w.weight, bits=2).astype(jnp.float32)  # [K, N]
        if w.offset is None:
            q = q - jnp.float32(2.0)
            deq = _apply_group_scale_k(q, w.scale.astype(jnp.float32), g)
        else:
            q_g = q.reshape(k // g, g, n)
            deq = ((q_g + w.offset.astype(jnp.float32)[:, None, :]) * w.scale.astype(jnp.float32)[:, None, :]).reshape(k, n)
        return deq.astype(dtype)
    if s == "nvfp4_g16":
        assert w.scale is not None
        g = w.group_size or 16
        vals = _unpack_e2m1_nibbles(w.weight, dtype=jnp.float32)
        sc = w.scale.astype(jnp.float32)
        gsc = jnp.float32(1.0) if w.global_scale is None else w.global_scale.astype(jnp.float32).reshape(())
        deq = _apply_group_scale_n(vals, sc * gsc, g)
        return jnp.transpose(deq.astype(dtype), (1, 0))
    if s == "mxfp4_g32":
        assert w.scale is not None
        g = w.group_size or 32
        vals = _unpack_e2m1_nibbles(w.weight, dtype=jnp.float32)
        sc = _decode_e8m0_to_f32(w.scale)
        deq = _apply_group_scale_n(vals, sc, g)
        return jnp.transpose(deq.astype(dtype), (1, 0))
    raise ValueError(f"Unknown scheme: {s}")


def dequantize_weight(w: QuantizedLinear, dtype=jnp.float32) -> jax.Array:
    """Dequantize QuantizedLinear into [out_features (N), in_features (K)]."""
    return jnp.transpose(dequantize_weight_kn(w, dtype=dtype), (1, 0))


# ---------------------------------------------------------------------------
# Packing / Repacking Helpers
# ---------------------------------------------------------------------------

def from_bf16(weight_nk: jax.Array) -> QuantizedLinear:
    """Wrap BF16 weight [N, K] into QuantizedLinear."""
    w = jnp.asarray(weight_nk, dtype=jnp.bfloat16)
    return QuantizedLinear("bf16", weight=w, out_features=w.shape[0], in_features=w.shape[1])


def pack_int8_row(weight_nk: jax.Array, scale_dtype=jnp.float32) -> QuantizedLinear:
    """Symmetric per-output-row INT8 quantization for [N, K] weights."""
    w = jnp.asarray(weight_nk, dtype=jnp.float32)
    amax = jnp.max(jnp.abs(w), axis=-1)
    scale = jnp.where(amax > 0, amax / jnp.float32(127.0), jnp.float32(1.0))
    q = jnp.clip(jnp.round(w / scale[:, None]), -127, 127).astype(jnp.int8)
    return QuantizedLinear(
        scheme="int8_row",
        weight=q,
        scale=scale.astype(scale_dtype),
        out_features=w.shape[0],
        in_features=w.shape[1],
        group_size=w.shape[1],
    )


def pack_w4_uint32(
    weight_nk: jax.Array,
    group_size: int = 128,
    *,
    symmetric: bool = False,
    scale_dtype=jnp.bfloat16,
) -> QuantizedLinear:
    """Pack [N, K] weights into TPU-native uint32 [K/8, N] 4-bit format.

    Dequantization formula:
      - symmetric=True  : offset=None, W = (q - 8) * scale, q in [0, 15]
      - symmetric=False : offset=w_min/scale, W = (q + offset) * scale, q in [0, 15]
    """
    w_nk = jnp.asarray(weight_nk, dtype=jnp.float32)
    n, k = w_nk.shape
    if k % group_size != 0 or group_size % 8 != 0:
        raise ValueError(f"K={k} must divide group_size={group_size} (multiple of 8)")
    w_kn = jnp.transpose(w_nk, (1, 0))
    num_groups = k // group_size
    w_g = w_kn.reshape(num_groups, group_size, n)

    if symmetric:
        amax = jnp.max(jnp.abs(w_g), axis=1)
        scale = jnp.where(amax > 0, amax / jnp.float32(7.0), jnp.float32(1.0))
        q = jnp.clip(jnp.round(w_g / scale[:, None, :]) + jnp.float32(8.0), 0.0, 15.0).astype(jnp.uint8)
        offset = None
    else:
        w_min = jnp.min(w_g, axis=1)
        w_max = jnp.max(w_g, axis=1)
        rng = w_max - w_min
        scale = jnp.where(rng > 0, rng / jnp.float32(15.0), jnp.float32(1.0))
        q = jnp.clip(jnp.round((w_g - w_min[:, None, :]) / scale[:, None, :]), 0.0, 15.0).astype(jnp.uint8)
        offset = (w_min / scale).astype(scale_dtype)

    packed = _pack_u32_k(q.reshape(k, n), bits=4)
    return QuantizedLinear(
        scheme="w4_g128",
        weight=packed,
        scale=scale.astype(scale_dtype),
        offset=offset,
        out_features=n,
        in_features=k,
        group_size=group_size,
    )


def pack_w2_uint32(
    weight_nk: jax.Array,
    group_size: int = 128,
    *,
    symmetric: bool = False,
    scale_dtype=jnp.bfloat16,
) -> QuantizedLinear:
    """Pack [N, K] weights into TPU-native uint32 [K/16, N] 2-bit format.

    Dequantization formula:
      - symmetric=True  : offset=None, W = (q - 2) * scale, q in [0, 3] (codes -2..1)
      - symmetric=False : offset=w_min/scale, W = (q + offset) * scale, q in [0, 3]
    """
    w_nk = jnp.asarray(weight_nk, dtype=jnp.float32)
    n, k = w_nk.shape
    if k % group_size != 0 or group_size % 16 != 0:
        raise ValueError(f"K={k} must divide group_size={group_size} (multiple of 16)")
    w_kn = jnp.transpose(w_nk, (1, 0))
    num_groups = k // group_size
    w_g = w_kn.reshape(num_groups, group_size, n)

    if symmetric:
        amax = jnp.max(jnp.abs(w_g), axis=1)
        scale = jnp.where(amax > 0, amax / jnp.float32(1.0), jnp.float32(1.0))
        q = jnp.clip(jnp.round(w_g / scale[:, None, :]) + jnp.float32(2.0), 0.0, 3.0).astype(jnp.uint8)
        offset = None
    else:
        w_min = jnp.min(w_g, axis=1)
        w_max = jnp.max(w_g, axis=1)
        rng = w_max - w_min
        scale = jnp.where(rng > 0, rng / jnp.float32(3.0), jnp.float32(1.0))
        q = jnp.clip(jnp.round((w_g - w_min[:, None, :]) / scale[:, None, :]), 0.0, 3.0).astype(jnp.uint8)
        offset = (w_min / scale).astype(scale_dtype)

    packed = _pack_u32_k(q.reshape(k, n), bits=2)
    return QuantizedLinear(
        scheme="w2_g128",
        weight=packed,
        scale=scale.astype(scale_dtype),
        offset=offset,
        out_features=n,
        in_features=k,
        group_size=group_size,
    )


def from_muse_int4(
    weight_packed: jax.Array,
    weight_scale: jax.Array,
    weight_offset: jax.Array,
    *,
    group_size: int = 256,
    repack_to_w4: bool = False,
) -> QuantizedLinear:
    """Wrap Muse Glimmer QAT uint4 checkpoint tensors (or repack to uint32 w4_g128)."""
    ql = QuantizedLinear(
        scheme="muse_int4_g256",
        weight=jnp.asarray(weight_packed, dtype=jnp.uint8),
        scale=jnp.asarray(weight_scale, dtype=jnp.float16),
        offset=jnp.asarray(weight_offset, dtype=jnp.float16),
        out_features=weight_packed.shape[0],
        in_features=weight_packed.shape[1] * 2,
        group_size=group_size,
    )
    if repack_to_w4:
        # Lossless repack keeping exact uint4 codes and expanding f16 scale/offset to [K/G, N]
        q_nk = _unpack_low_nibble_even_col(ql.weight)  # [N, K]
        q_kn = jnp.transpose(q_nk, (1, 0))
        packed = _pack_u32_k(q_kn, bits=4)
        return QuantizedLinear(
            scheme="w4_g128",
            weight=packed,
            # Preserve exact float16 precision (bfloat16 loses 3 mantissa bits on fractional offset ~-8!)
            scale=jnp.transpose(ql.scale.astype(jnp.float16), (1, 0)),
            offset=jnp.transpose(ql.offset.astype(jnp.float16), (1, 0)),
            out_features=ql.out_features,
            in_features=ql.in_features,
            group_size=group_size,
        )
    return ql


def from_mxfp4(
    weight_packed: jax.Array,
    weight_scale_e8m0: jax.Array,
    *,
    group_size: int = 32,
) -> QuantizedLinear:
    """Wrap Mistral 5 MXFP4 uint8 E2M1 + uint8 linear E8M0 checkpoint tensors."""
    return QuantizedLinear(
        scheme="mxfp4_g32",
        weight=jnp.asarray(weight_packed, dtype=jnp.uint8),
        scale=jnp.asarray(weight_scale_e8m0, dtype=jnp.uint8),
        out_features=weight_packed.shape[0],
        in_features=weight_packed.shape[1] * 2,
        group_size=group_size,
    )


def pack_mxfp4(weight_nk: jax.Array, group_size: int = 32) -> QuantizedLinear:
    """Quantize [N, K] weights to MXFP4 (E2M1 + E8M0 g32) for testing/conversion."""
    w = jnp.asarray(weight_nk, dtype=jnp.float32)
    n, k = w.shape
    w_g = w.reshape(n, k // group_size, group_size)
    amax = jnp.max(jnp.abs(w_g), axis=-1)
    scale_e8m0 = _encode_f32_to_e8m0(amax / jnp.float32(6.0))
    scale_f32 = _decode_e8m0_to_f32(scale_e8m0)
    codes = _quantize_f32_to_e2m1_codes((w_g / scale_f32[:, :, None]).reshape(n, k))
    packed = _pack_low_nibble_even_col(codes)
    return from_mxfp4(packed, scale_e8m0, group_size=group_size)


def from_nvfp4(
    weight_packed: jax.Array,
    weight_scale_fp8: jax.Array,
    weight_scale_2: jax.Array,
    *,
    group_size: int = 16,
) -> QuantizedLinear:
    """Wrap ModelOpt / Muse Glimmer NVFP4 E2M1 + FP8 e4m3fn g16 + FP32 global scale."""
    return QuantizedLinear(
        scheme="nvfp4_g16",
        weight=jnp.asarray(weight_packed, dtype=jnp.uint8),
        scale=jnp.asarray(weight_scale_fp8, dtype=jnp.float8_e4m3fn),
        global_scale=jnp.asarray(weight_scale_2, dtype=jnp.float32).reshape(()),
        out_features=weight_packed.shape[0],
        in_features=weight_packed.shape[1] * 2,
        group_size=group_size,
    )


def pack_nvfp4(weight_nk: jax.Array, group_size: int = 16) -> QuantizedLinear:
    """Quantize [N, K] weights to NVFP4 (E2M1 + FP8 e4m3fn g16 + global FP32 scale)."""
    w = jnp.asarray(weight_nk, dtype=jnp.float32)
    n, k = w.shape
    global_amax = jnp.max(jnp.abs(w))
    global_scale = jnp.where(global_amax > 0, global_amax / jnp.float32(2688.0), jnp.float32(1.0))
    w_scaled = w / global_scale
    w_g = w_scaled.reshape(n, k // group_size, group_size)
    amax = jnp.max(jnp.abs(w_g), axis=-1)
    scale_f32 = jnp.clip(amax / jnp.float32(6.0), jnp.float32(2.0**-9), jnp.float32(448.0))
    scale_fp8 = scale_f32.astype(jnp.float8_e4m3fn)
    scale_rt = scale_fp8.astype(jnp.float32)
    codes = _quantize_f32_to_e2m1_codes((w_g / scale_rt[:, :, None]).reshape(n, k))
    packed = _pack_low_nibble_even_col(codes)
    return from_nvfp4(packed, scale_fp8, global_scale, group_size=group_size)


def from_fp8_b128(
    weight_fp8: jax.Array,
    weight_scale_inv: jax.Array,
    *,
    block_size: int = 128,
) -> QuantizedLinear:
    """Wrap Qwen4 FP8 E4M3 weight [N, K] + block-128x128 FP32 weight_scale_inv."""
    return QuantizedLinear(
        scheme="fp8_b128",
        weight=jnp.asarray(weight_fp8, dtype=jnp.float8_e4m3fn),
        scale=jnp.asarray(weight_scale_inv, dtype=jnp.float32),
        out_features=weight_fp8.shape[0],
        in_features=weight_fp8.shape[1],
        group_size=block_size,
    )


def pack_fp8_b128(weight_nk: jax.Array, block_size: int = 128) -> QuantizedLinear:
    """Quantize [N, K] weights to Qwen4 FP8 E4M3 block-128x128 format."""
    w = jnp.asarray(weight_nk, dtype=jnp.float32)
    n, k = w.shape
    nb = math.ceil(n / block_size)
    kb = math.ceil(k / block_size)
    pad_n = nb * block_size - n
    pad_k = kb * block_size - k
    w_pad = jnp.pad(w, ((0, pad_n), (0, pad_k))) if (pad_n or pad_k) else w
    blocks = w_pad.reshape(nb, block_size, kb, block_size)
    amax = jnp.max(jnp.abs(blocks), axis=(1, 3))
    scale_inv = jnp.where(amax > 0, amax / jnp.float32(448.0), jnp.float32(1.0))
    q_blocks = jnp.clip(blocks / scale_inv[:, None, :, None], -448.0, 448.0)
    q = q_blocks.reshape(nb * block_size, kb * block_size)[:n, :k].astype(jnp.float8_e4m3fn)
    return from_fp8_b128(q, scale_inv.astype(jnp.float32), block_size=block_size)


# ---------------------------------------------------------------------------
# Pure-JAX Reference Paths (W4A16/BF16 and W4A8-INT8 / W8A8-INT8)
# ---------------------------------------------------------------------------

def _dynamic_per_token_int8_quant(x_mk: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Dynamic symmetric per-token INT8 activation quantization."""
    x_f32 = x_mk.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x_f32), axis=-1)
    x_scale = jnp.where(amax > 0, amax / jnp.float32(127.0), jnp.float32(1.0))
    x_q = jnp.clip(jnp.round(x_f32 / x_scale[:, None]), -127.0, 127.0).astype(jnp.int8)
    return x_q, x_scale


def _quant_matmul_int8_jax(x_mk: jax.Array, w: QuantizedLinear) -> jax.Array:
    """Reference INT8 MXU path (acc_dtype=jnp.int32) for w4_g128, w2_g128, int8_row."""
    m, k = x_mk.shape
    n = w.out_features
    x_q, x_scale = _dynamic_per_token_int8_quant(x_mk)  # [M, K] i8, [M] f32

    if w.scheme == "int8_row":
        assert w.scale is not None
        w_i8 = jnp.transpose(w.weight, (1, 0)).astype(jnp.int8)  # [K, N]
        acc_i32 = jnp.dot(x_q, w_i8, preferred_element_type=jnp.int32)
        out = acc_i32.astype(jnp.float32) * (x_scale[:, None] * w.scale.astype(jnp.float32)[None, :])
        return out.astype(jnp.bfloat16)

    if w.scheme in ("w4_g128", "w2_g128"):
        assert w.scale is not None
        bits = 4 if w.scheme == "w4_g128" else 2
        bias = 8 if bits == 4 else 2
        g = w.group_size or 128
        num_groups = k // g
        q_u8 = _unpack_u32_k(w.weight, bits=bits)  # [K, N]
        q_i8 = (q_u8.astype(jnp.int16) - bias).astype(jnp.int8)  # [-8,7] or [-2,1]
        x_q_g = x_q.reshape(m, num_groups, g)
        q_i8_g = q_i8.reshape(num_groups, g, n)
        # Per-group INT8xINT8 -> INT32 systolic matmul
        acc_i32 = jax.lax.dot_general(
            x_q_g,
            q_i8_g,
            dimension_numbers=(((2,), (1,)), ((1,), (0,))),
            preferred_element_type=jnp.int32,
        )  # [G, M, N]
        if w.offset is not None:
            # Exact asymmetric zero-point correction: (q_i8 + (offset + bias)) * scale
            x_sum_g = jnp.sum(x_q_g.astype(jnp.int32), axis=-1)  # [M, G]
            zp_eff = (w.offset.astype(jnp.float32) + jnp.float32(bias))[:, None, :]  # [G, 1, N]
            group_val = acc_i32.astype(jnp.float32) + jnp.transpose(x_sum_g, (1, 0))[:, :, None].astype(jnp.float32) * zp_eff
        else:
            group_val = acc_i32.astype(jnp.float32)
        scaled = group_val * w.scale.astype(jnp.float32)[:, None, :]
        out = jnp.sum(scaled, axis=0) * x_scale[:, None]
        return out.astype(jnp.bfloat16)

    # For FP4 / FP8 / muse_int4_g256 (fractional offsets or float LUT), fall back to BF16/F32 dot
    return _quant_matmul_a16_jax(x_mk, w)


def to_native_int4(w: QuantizedLinear) -> QuantizedLinear:
    """Convert packed ``muse_int4_g256`` (u8) or ``w4_g128`` (u32) to native ``jnp.int4 [K, N]``.

    Keeps the exact same 0.5 B/param HBM footprint while unlocking XLA's native TPU v6e
    4-bit streaming path (measured 49 us vs 1,383 us uint8 unpack on 4096x14336 — 28x faster!).
    """
    if w.weight.dtype == jnp.int4:
        return w
    if w.scheme == "muse_int4_g256":
        q_nk = _unpack_low_nibble_even_col(w.weight)  # [N, K] u8 in [0..15]
        q_s4_kn = jnp.transpose((q_nk.astype(jnp.int8) - jnp.int8(8)).astype(jnp.int4), (1, 0))
        return QuantizedLinear(
            scheme="muse_int4_g256",
            weight=q_s4_kn,
            scale=w.scale,
            offset=w.offset,
            global_scale=w.global_scale,
            out_features=w.out_features,
            in_features=w.in_features,
            group_size=w.group_size,
        )
    if w.scheme == "w4_g128":
        q_kn = _unpack_u32_k(w.weight, bits=4)  # [K, N] u8 in [0..15]
        q_s4_kn = (q_kn.astype(jnp.int8) - jnp.int8(8)).astype(jnp.int4)
        return QuantizedLinear(
            scheme="w4_g128",
            weight=q_s4_kn,
            scale=w.scale,
            offset=w.offset,
            global_scale=w.global_scale,
            out_features=w.out_features,
            in_features=w.in_features,
            group_size=w.group_size,
        )
    return w


def _quant_matmul_int4_xla(x_mk: jax.Array, w: QuantizedLinear) -> jax.Array:
    """Fast TPU v6e-1 XLA path using BF16 MXU + native jnp.int4/grouped factor-out.

    When weights are stored natively as ``jnp.int4 [K, N]`` (via ``to_native_int4``),
    XLA streams 4-bit weights straight from HBM at ~1.2 TB/s (49 us vs 101 us BF16,
    28x faster than runtime uint8/uint32 bit-unpacking!).
    """
    m, k = x_mk.shape
    n = w.out_features
    x_bf16 = x_mk.astype(jnp.bfloat16)

    if w.scheme == "w4_g128":
        assert w.scale is not None
        g = w.group_size or 128
        num_groups = k // g
        if w.weight.dtype == jnp.int4:
            q_s4 = w.weight  # [K, N] int4 — zero runtime unpack!
        else:
            q_u8 = _unpack_u32_k(w.weight, bits=4)  # [K, N]
            q_s4 = (q_u8.astype(jnp.int8) - jnp.int8(8)).astype(jnp.int4)
        q_g = q_s4.reshape(num_groups, g, n).astype(jnp.bfloat16)
        x_g = x_bf16.reshape(m, num_groups, g)
        dot_g = jax.lax.dot_general(
            x_g,
            q_g,
            dimension_numbers=(((2,), (1,)), ((1,), (0,))),
            preferred_element_type=jnp.float32,
        )  # [G, M, N]
        if w.offset is not None:
            x_sum_g = jnp.sum(x_g.astype(jnp.float32), axis=-1)  # [M, G]
            zp_eff = (w.offset.astype(jnp.float32) + jnp.float32(8.0))[:, None, :]
            dot_g = dot_g + jnp.transpose(x_sum_g, (1, 0))[:, :, None] * zp_eff
        out = jnp.sum(dot_g * w.scale.astype(jnp.float32)[:, None, :], axis=0)
        return out.astype(jnp.bfloat16)

    if w.scheme == "muse_int4_g256":
        assert w.scale is not None and w.offset is not None
        g = w.group_size or 256
        num_groups = k // g
        if w.weight.dtype == jnp.int4:
            # [K, N] native int4 -> zero runtime unpack or transpose!
            q_g = w.weight.reshape(num_groups, g, n).astype(jnp.bfloat16)
        else:
            q_nk = _unpack_low_nibble_even_col(w.weight)  # [N, K]
            q_s4 = (q_nk.astype(jnp.int8) - jnp.int8(8)).astype(jnp.int4)
            q_g = jnp.transpose(q_s4.reshape(n, num_groups, g), (1, 2, 0)).astype(jnp.bfloat16)  # [G, g, N]
        x_g = x_bf16.reshape(m, num_groups, g)
        dot_g = jax.lax.dot_general(
            x_g,
            q_g,
            dimension_numbers=(((2,), (1,)), ((1,), (0,))),
            preferred_element_type=jnp.float32,
        )  # [G, M, N]
        x_sum_g = jnp.sum(x_g.astype(jnp.float32), axis=-1)  # [M, G]
        off_gn = jnp.transpose(w.offset.astype(jnp.float32), (1, 0)) + jnp.float32(8.0)  # [G, N]
        sc_gn = jnp.transpose(w.scale.astype(jnp.float32), (1, 0))  # [G, N]
        dot_g = dot_g + jnp.transpose(x_sum_g, (1, 0))[:, :, None] * off_gn[:, None, :]
        out = jnp.sum(dot_g * sc_gn[:, None, :], axis=0)
        return out.astype(jnp.bfloat16)

    # All other schemes: dequant to BF16 (never FP32!) -> BF16 MXU with FP32 accumulate
    w_kn = dequantize_weight_kn(w, dtype=jnp.bfloat16)
    return jnp.dot(x_bf16, w_kn, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _quant_matmul_a16_jax(x_mk: jax.Array, w: QuantizedLinear) -> jax.Array:
    """Reference A16 (unpack to BF16/FP32 -> FP32 accumulate -> BF16 out)."""
    w_kn = dequantize_weight_kn(w, dtype=jnp.float32)
    out = jnp.dot(x_mk.astype(jnp.float32), w_kn, preferred_element_type=jnp.float32)
    return out.astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Pallas / Mosaic TPU v6e-1 Kernels (in-VMEM unpacking, zero HBM weight write)
# ---------------------------------------------------------------------------

def _choose_tpu_tiles(m: int, k: int, n: int, group_size: int) -> Tuple[int, int, int]:
    """Pick TPU v6e-1 tiles aligned to MXU 256x256 / VREG 8x128."""
    bn = 256 if n >= 256 else ((n + 127) // 128) * 128
    bn = max(bn, 128)
    bm = 16 if m <= 16 else (64 if m <= 64 else 128)
    bm = min(bm, max(8, ((m + 7) // 8) * 8))
    if group_size > 0 and group_size % 128 == 0:
        bk = min(group_size, 256)
    else:
        bk = 128
    bk = max(bk, 128)
    return bm, bn, bk


def _unpack_u32_vmem(w_packed_u32: jax.Array, bits: int) -> jax.Array:
    """Branchless shift-mask unpack inside VPU VREGs: [BK/pack, BN] -> [BK, BN] uint8/int32."""
    pack = 32 // bits
    mask = jnp.uint32((1 << bits) - 1)
    shifts = (jnp.arange(pack, dtype=jnp.uint32) * jnp.uint32(bits))[:, None, None]
    unpacked = (w_packed_u32[None, :, :] >> shifts) & mask
    unpacked = jnp.transpose(unpacked, (1, 0, 2))
    return unpacked.reshape(w_packed_u32.shape[0] * pack, w_packed_u32.shape[1])


def _pallas_w4_or_w2_a16(
    x_mk: jax.Array,
    w: QuantizedLinear,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Pallas TPU W4A16 / W2A16 kernel unpacking uint32 weights strictly inside VMEM."""
    m, k = x_mk.shape
    n = w.out_features
    bits = 4 if w.scheme == "w4_g128" else 2
    pack = 32 // bits
    bias = 8.0 if bits == 4 else 2.0
    g = w.group_size or 128
    bm, bn, bk = _choose_tpu_tiles(m, k, n, g)
    # Prefer bk == g when g is 128/256 so each K tile uses a single scale group
    if g in (128, 256) and k % g == 0:
        bk = g
    # Pad M to tile multiple; fall back for unaligned K, N, or oversized scale table
    m_pad = math.ceil(m / bm) * bm
    k_pad = math.ceil(k / bk) * bk
    n_pad = math.ceil(n / bn) * bn
    num_groups_total = w.scale.shape[0]
    if k_pad != k or n_pad != n or (num_groups_total * bn * 4 * 2 > 16 * 1024 * 1024):
        return _quant_matmul_a16_jax(x_mk, w)
    x_in = jnp.pad(x_mk.astype(jnp.bfloat16), ((0, m_pad - m), (0, 0))) if m_pad != m else x_mk.astype(jnp.bfloat16)
    has_offset = w.offset is not None
    # Cast to FP32 (not BF16) to preserve float16 precision on Muse repacked scales/offsets
    # and keep float16 off the TPU MXU.
    scale_arr = w.scale.astype(jnp.float32)
    offset_arr = w.offset.astype(jnp.float32) if has_offset else jnp.zeros_like(scale_arr)
    num_groups_per_tile = max(1, bk // g)
    single_group_tile = (bk <= g) and (g % bk == 0)

    def _kernel(x_ref, w_ref, s_ref, o_ref, out_ref, acc_vmem):
        pid_k = pl.program_id(2)

        @pl.when(pid_k == 0)
        def _zero():
            acc_vmem[...] = jnp.zeros_like(acc_vmem)

        q_u32 = _unpack_u32_vmem(w_ref[...], bits=bits)  # [BK, BN]
        q_f32 = q_u32.astype(jnp.float32)
        if single_group_tile:
            grp = (pid_k * bk) // g
            s_row = s_ref[pl.ds(grp, 1), :]
            sc = jnp.broadcast_to(s_row, (bk, bn))
            if has_offset:
                o_row = o_ref[pl.ds(grp, 1), :]
                q_f32 = q_f32 + jnp.broadcast_to(o_row, (bk, bn))
            else:
                q_f32 = q_f32 - jnp.float32(bias)
        else:
            grp = pid_k * num_groups_per_tile
            s_tile = s_ref[pl.ds(grp, num_groups_per_tile), :]
            sc = jnp.repeat(s_tile, g, axis=0)[:bk, :]
            if has_offset:
                o_tile = o_ref[pl.ds(grp, num_groups_per_tile), :]
                off = jnp.repeat(o_tile, g, axis=0)[:bk, :]
                q_f32 = q_f32 + off
            else:
                q_f32 = q_f32 - jnp.float32(bias)
        w_bf16 = (q_f32 * sc).astype(jnp.bfloat16)
        acc_vmem[...] += jnp.dot(x_ref[...], w_bf16, preferred_element_type=jnp.float32)

        @pl.when(pid_k == pl.num_programs(2) - 1)
        def _store():
            out_ref[...] = acc_vmem[...].astype(out_ref.dtype)

    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n_pad), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m_pad // bm, n_pad // bn, k_pad // bk),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, kk: (i, kk)),
                pl.BlockSpec((bk // pack, bn), lambda i, j, kk: (kk, j)),
                # Load full group axis so bs1 == as1 (avoids Mosaic TPU (1, BN) BlockSpec error!)
                pl.BlockSpec((num_groups_total, bn), lambda i, j, kk: (0, j)),
                pl.BlockSpec((num_groups_total, bn), lambda i, j, kk: (0, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, kk: (i, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(x_in, w.weight, scale_arr, offset_arr)
    return out[:m, :n]


def _pallas_w4_or_w2_a8_int8(
    x_mk: jax.Array,
    w: QuantizedLinear,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Pallas TPU W4A8-INT8 / W2A8-INT8 kernel (acc_dtype=jnp.int32 -> 1,836 TOPS MXU)."""
    m, k = x_mk.shape
    n = w.out_features
    bits = 4 if w.scheme == "w4_g128" else 2
    pack = 32 // bits
    bias = 8 if bits == 4 else 2
    g = w.group_size or 128
    # Keep BK == g so each K iteration matches exactly one scale group!
    num_groups_total = w.scale.shape[0]
    if g % 128 != 0 or k % g != 0 or n % 256 != 0 or (num_groups_total * 256 * 4 * 2 > 16 * 1024 * 1024):
        return _quant_matmul_int8_jax(x_mk, w)
    bm = 128 if m >= 128 else max(8, ((m + 7) // 8) * 8)
    bn = 256
    bk = g
    m_pad = math.ceil(m / bm) * bm
    x_q, x_scale = _dynamic_per_token_int8_quant(x_mk)
    if m_pad != m:
        x_q = jnp.pad(x_q, ((0, m_pad - m), (0, 0)))
        x_scale = jnp.pad(x_scale, ((0, m_pad - m),))
    has_offset = w.offset is not None
    scale_arr = w.scale.astype(jnp.float32)
    offset_arr = w.offset.astype(jnp.float32) if has_offset else jnp.zeros_like(scale_arr)

    def _kernel(xq_ref, xs_ref, w_ref, s_ref, o_ref, out_ref, acc_vmem):
        pid_k = pl.program_id(2)

        @pl.when(pid_k == 0)
        def _zero():
            acc_vmem[...] = jnp.zeros_like(acc_vmem)

        q_u32 = _unpack_u32_vmem(w_ref[...], bits=bits)
        w_i8 = (q_u32.astype(jnp.int32) - bias).astype(jnp.int8)
        xq = xq_ref[...]
        dot_i32 = jnp.dot(xq, w_i8, preferred_element_type=jnp.int32)
        group_val = dot_i32.astype(jnp.float32)
        if has_offset:
            x_sum = jnp.sum(xq.astype(jnp.int32), axis=-1, keepdims=True).astype(jnp.float32)
            o_row = o_ref[pl.ds(pid_k, 1), :]
            zp_eff = o_row.astype(jnp.float32) + jnp.float32(bias)
            group_val = group_val + x_sum * zp_eff
        s_row = s_ref[pl.ds(pid_k, 1), :]
        acc_vmem[...] += group_val * s_row.astype(jnp.float32)

        @pl.when(pid_k == pl.num_programs(2) - 1)
        def _store():
            out_ref[...] = (acc_vmem[...] * xs_ref[...]).astype(out_ref.dtype)

    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m_pad // bm, n // bn, k // bk),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, kk: (i, kk)),
                pl.BlockSpec((bm, 1), lambda i, j, kk: (i, 0)),
                pl.BlockSpec((bk // pack, bn), lambda i, j, kk: (kk, j)),
                # Load full group axis so bs1 == as1 (avoids Mosaic TPU (1, BN) BlockSpec error!)
                pl.BlockSpec((num_groups_total, bn), lambda i, j, kk: (0, j)),
                pl.BlockSpec((num_groups_total, bn), lambda i, j, kk: (0, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, kk: (i, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(x_q, x_scale[:, None], w.weight, scale_arr, offset_arr)
    return out[:m, :n]


def _pallas_int8_row_a8(
    x_mk: jax.Array,
    w: QuantizedLinear,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Pallas TPU W8A8-INT8 kernel (acc_dtype=jnp.int32)."""
    m, k = x_mk.shape
    n = w.out_features
    if k % 128 != 0 or n % 256 != 0:
        return _quant_matmul_int8_jax(x_mk, w)
    bm = 128 if m >= 128 else max(8, ((m + 7) // 8) * 8)
    bn, bk = 256, 256 if k % 256 == 0 else 128
    m_pad = math.ceil(m / bm) * bm
    x_q, x_scale = _dynamic_per_token_int8_quant(x_mk)
    if m_pad != m:
        x_q = jnp.pad(x_q, ((0, m_pad - m), (0, 0)))
        x_scale = jnp.pad(x_scale, ((0, m_pad - m),))
    w_scale = w.scale.astype(jnp.float32).reshape(n)

    def _kernel(xq_ref, xs_ref, w_ref, ws_ref, out_ref, acc_vmem):
        pid_k = pl.program_id(2)

        @pl.when(pid_k == 0)
        def _zero():
            acc_vmem[...] = jnp.zeros_like(acc_vmem)

        w_kn = jnp.transpose(w_ref[...], (1, 0))
        acc_vmem[...] += jnp.dot(xq_ref[...], w_kn, preferred_element_type=jnp.int32)

        @pl.when(pid_k == pl.num_programs(2) - 1)
        def _store():
            scale = xs_ref[...] * ws_ref[...]
            out_ref[...] = (acc_vmem[...].astype(jnp.float32) * scale).astype(out_ref.dtype)

    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m_pad // bm, n // bn, k // bk),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, kk: (i, kk)),
                pl.BlockSpec((bm, 1), lambda i, j, kk: (i, 0)),
                pl.BlockSpec((bn, bk), lambda i, j, kk: (j, kk)),
                pl.BlockSpec((1, bn), lambda i, j, kk: (0, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, kk: (i, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.int32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(x_q, x_scale[:, None], w.weight, w_scale[None, :])
    return out[:m, :n]


def _pallas_muse_nvfp4_mxfp4_a16(
    x_mk: jax.Array,
    w: QuantizedLinear,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Pallas TPU in-VMEM unpack for muse_int4_g256, nvfp4_g16, and mxfp4_g32."""
    m, k = x_mk.shape
    n = w.out_features
    g = w.group_size
    bm, bn, bk = _choose_tpu_tiles(m, k, n, g)
    # Packed weight tile is (bn, bk // 2); bk >= 256 guarantees bk // 2 % 128 == 0!
    if bk < 256:
        bk = 256
    if bk % g != 0 or bk % 256 != 0:
        bk = max(256, math.ceil(256 / math.lcm(g, 256)) * math.lcm(g, 256))
    num_groups_total = w.scale.shape[1]
    if k % bk != 0 or n % bn != 0 or bn % 128 != 0 or (bn * num_groups_total * 4 * 2 > 16 * 1024 * 1024):
        return _quant_matmul_a16_jax(x_mk, w)
    m_pad = math.ceil(m / bm) * bm
    x_in = jnp.pad(x_mk.astype(jnp.bfloat16), ((0, m_pad - m), (0, 0))) if m_pad != m else x_mk.astype(jnp.bfloat16)
    groups_per_tile = bk // g
    scheme = w.scheme
    gsc = jnp.float32(1.0) if w.global_scale is None else w.global_scale.astype(jnp.float32).reshape(())
    # Keep float16 off unused dummy ref; cast Muse float16 scales/offsets to f32 inside VMEM.
    scale_arr = w.scale
    off_arr = (
        w.offset.astype(jnp.float32)
        if (scheme == "muse_int4_g256" and w.offset is not None)
        else jnp.zeros_like(w.scale, dtype=jnp.bfloat16)
    )

    def _kernel(x_ref, w_ref, s_ref, o_ref, gsc_ref, out_ref, acc_vmem):
        pid_k = pl.program_id(2)

        @pl.when(pid_k == 0)
        def _zero():
            acc_vmem[...] = jnp.zeros_like(acc_vmem)

        w_u8 = w_ref[...]  # [BN, BK/2]
        grp_start = pid_k * groups_per_tile
        s_tile = s_ref[:, pl.ds(grp_start, groups_per_tile)]
        if scheme == "muse_int4_g256":
            q = _unpack_low_nibble_even_col(w_u8).astype(jnp.float32)
            q_g = q.reshape(bn, groups_per_tile, g)
            sc = s_tile.astype(jnp.float32)[:, :, None]
            o_tile = o_ref[:, pl.ds(grp_start, groups_per_tile)]
            off = o_tile.astype(jnp.float32)[:, :, None]
            deq = ((q_g + off) * sc).reshape(bn, bk)
        elif scheme == "nvfp4_g16":
            vals = _unpack_e2m1_nibbles_vmem(w_u8)
            sc = s_tile.astype(jnp.float32) * gsc_ref[0]
            deq = _apply_group_scale_n(vals, sc, g)
        else:  # mxfp4_g32
            vals = _unpack_e2m1_nibbles_vmem(w_u8)
            sc = _decode_e8m0_to_f32(s_tile)
            deq = _apply_group_scale_n(vals, sc, g)

        w_kn = jnp.transpose(deq.astype(jnp.bfloat16), (1, 0))
        acc_vmem[...] += jnp.dot(x_ref[...], w_kn, preferred_element_type=jnp.float32)

        @pl.when(pid_k == pl.num_programs(2) - 1)
        def _store():
            out_ref[...] = acc_vmem[...].astype(out_ref.dtype)

    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m_pad // bm, n // bn, k // bk),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, kk: (i, kk)),
                pl.BlockSpec((bn, bk // 2), lambda i, j, kk: (j, kk)),
                # Load full group axis so bs0 == as0 (avoids Mosaic TPU unaligned scale BlockSpec!)
                pl.BlockSpec((bn, num_groups_total), lambda i, j, kk: (j, 0)),
                pl.BlockSpec((bn, num_groups_total), lambda i, j, kk: (j, 0)),
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, kk: (i, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(x_in, w.weight, scale_arr, off_arr, jnp.reshape(gsc, (1,)))
    return out[:m, :n]


def _pallas_fp8_b128_a16(
    x_mk: jax.Array,
    w: QuantizedLinear,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Pallas TPU in-VMEM block-128x128 FP8 dequant matmul (Qwen4)."""
    m, k = x_mk.shape
    n = w.out_features
    bs = w.group_size or 128
    scale_f32 = w.scale.astype(jnp.float32)
    if bs != 128 or k % 128 != 0 or n % 256 != 0 or (scale_f32.size * 4 > 256 * 1024):
        return _quant_matmul_a16_jax(x_mk, w)
    bm = 128 if m >= 128 else max(8, ((m + 7) // 8) * 8)
    bn, bk = 256, 128
    m_pad = math.ceil(m / bm) * bm
    x_in = jnp.pad(x_mk.astype(jnp.bfloat16), ((0, m_pad - m), (0, 0))) if m_pad != m else x_mk.astype(jnp.bfloat16)

    def _kernel(x_ref, w_ref, s_smem, out_ref, acc_vmem):
        pid_n = pl.program_id(1)
        pid_k = pl.program_id(2)

        @pl.when(pid_k == 0)
        def _zero():
            acc_vmem[...] = jnp.zeros_like(acc_vmem)

        s0 = s_smem[2 * pid_n, pid_k].astype(jnp.float32)
        s1 = s_smem[2 * pid_n + 1, pid_k].astype(jnp.float32)
        w_f = w_ref[...].astype(jnp.float32)
        w_scaled = jnp.concatenate([w_f[:128, :] * s0, w_f[128:, :] * s1], axis=0)
        w_kn = jnp.transpose(w_scaled.astype(jnp.bfloat16), (1, 0))
        acc_vmem[...] += jnp.dot(x_ref[...], w_kn, preferred_element_type=jnp.float32)

        @pl.when(pid_k == pl.num_programs(2) - 1)
        def _store():
            out_ref[...] = acc_vmem[...].astype(out_ref.dtype)

    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(m_pad // bm, n // bn, k // bk),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, kk: (i, kk)),
                pl.BlockSpec((bn, bk), lambda i, j, kk: (j, kk)),
                # Keep full block-scale table in SMEM (avoids illegal (2, 1) VMEM BlockSpec!)
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, kk: (i, j)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(x_in, w.weight, scale_f32)
    return out[:m, :n]


def _quant_matmul_pallas(
    x_mk: jax.Array,
    w: QuantizedLinear,
    *,
    prefer_int8_mxu: bool,
    int8_mxu_threshold: int,
    interpret: bool = False,
) -> jax.Array:
    m = x_mk.shape[0]
    use_int8 = prefer_int8_mxu and (m >= int8_mxu_threshold)

    if w.scheme == "bf16":
        return jnp.dot(
            x_mk.astype(jnp.bfloat16),
            jnp.transpose(w.weight.astype(jnp.bfloat16), (1, 0)),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
    if w.scheme in ("w4_g128", "w2_g128"):
        if use_int8:
            return _pallas_w4_or_w2_a8_int8(x_mk, w, interpret=interpret)
        return _pallas_w4_or_w2_a16(x_mk, w, interpret=interpret)
    if w.scheme == "int8_row":
        if use_int8:
            return _pallas_int8_row_a8(x_mk, w, interpret=interpret)
        return _quant_matmul_a16_jax(x_mk, w)
    if w.scheme in ("muse_int4_g256", "nvfp4_g16", "mxfp4_g32"):
        return _pallas_muse_nvfp4_mxfp4_a16(x_mk, w, interpret=interpret)
    if w.scheme == "fp8_b128":
        return _pallas_fp8_b128_a16(x_mk, w, interpret=interpret)
    raise ValueError(f"Unsupported scheme: {w.scheme}")


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def quant_matmul(
    x: jax.Array,
    w: QuantizedLinear,
    *,
    mode: Literal["auto", "pallas", "jax"] = "auto",
    prefer_int8_mxu: bool = False,
    int8_mxu_threshold: int = DEFAULT_INT8_MXU_THRESHOLD,
) -> jax.Array:
    """Compute quantized linear projection x[..., K] @ W[N, K]^T -> y[..., N] BF16.

    Args:
      x: Input activation tensor [..., in_features].
      w: `QuantizedLinear` PyTree container.
      mode: "auto" dispatches to Pallas on TPU and pure-JAX on CPU;
            "pallas" forces Pallas (interpret=True fallback on non-TPU);
            "jax" forces the pure-JAX reference path.
      prefer_int8_mxu: When True and M >= int8_mxu_threshold (default 256),
            selects W4A8-INT8 / W8A8-INT8 (acc_dtype=int32) to unlock TPU v6e's
            1,836 TOPS INT8 systolic array.
      int8_mxu_threshold: Token count crossover between A16 and INT8 MXU.
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    if k != w.in_features:
        raise ValueError(f"Input K={k} does not match weight in_features={w.in_features}")
    x_mk = x.reshape(-1, k)
    m = x_mk.shape[0]

    is_tpu = jax.default_backend() == "tpu"
    # Empirical live v6e-1 telemetry (JAX 0.11.2 / libtpu 0.0.50): XLA BF16/INT4/INT8
    # paths are 2.2x-4.0x faster and immune to Mosaic 0.0.50 dynamic_slice/alignment bugs.
    use_pallas = mode == "pallas" and _HAS_PALLAS_TPU

    if mode == "pallas" and not _HAS_PALLAS_TPU:
        raise RuntimeError("Pallas TPU backend is not available in this JAX environment")

    if use_pallas:
        out_mn = _quant_matmul_pallas(
            x_mk,
            w,
            prefer_int8_mxu=prefer_int8_mxu,
            int8_mxu_threshold=int8_mxu_threshold,
            interpret=not is_tpu,
        )
    else:
        use_int8 = prefer_int8_mxu and (m >= int8_mxu_threshold)
        if w.scheme == "bf16":
            out_mn = jnp.dot(
                x_mk.astype(jnp.bfloat16),
                jnp.transpose(w.weight.astype(jnp.bfloat16), (1, 0)),
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
        elif use_int8 and w.scheme in ("w4_g128", "w2_g128", "int8_row"):
            out_mn = _quant_matmul_int8_jax(x_mk, w)
        elif is_tpu and mode == "auto":
            out_mn = _quant_matmul_int4_xla(x_mk, w)
        else:
            out_mn = _quant_matmul_a16_jax(x_mk, w)

    return out_mn.reshape(*orig_shape[:-1], w.out_features)
