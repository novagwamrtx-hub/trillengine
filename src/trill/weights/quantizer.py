"""Basalt Calibrated GPTQ + Maya FITQ Quantizer for TPU v6e-1.

Produces ``trill.kernels.quant_matmul.QuantizedLinear``-compatible containers
targeting TPU-native formats (1,836 TOPS INT8 / 4x BW reduction W4):
  - ``w4_g128``  : ``uint32 [K // 8, N]`` (8x 4-bit packed along K) + ``[K // 128, N]`` scale/offset
  - ``w2_g128``  : ``uint32 [K // 16, N]`` (16x 2-bit packed along K) + ``[K // 128, N]`` scale/offset
  - ``int8_row`` : ``int8 [N, K]`` + ``float32 [N]`` per-row scale

Implements:
  - Basalt weighted-scale grid search (minimizing input-weighted MSE)
  - Damped inverse Cholesky GPTQ error feedback (``damp=0.01 * mean(diag(H))``, ``block_size=128``)
  - Fast streaming block-wise online converter for ``Qwen4-35B-A3B-FP8``
    ``F8_E4M3`` block-128 experts -> ``uint32``-packed ``w4_g128`` without needing 60 GiB RAM
  - Exact FP8 E4M3FN, MXFP4 (E2M1 + E8M0), NVFP4 (E2M1 + E4M3 + global), and
    Muse Glimmer fractional INT4 g256 decoders
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from trill.memory.ple_host import FP8_E4M3FN_LUT

# Exact FP4 E2M1 LUT (matches quant_matmul.py & official Meta/Mistral specs)
E2M1_LUT_F32 = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)

# Import canonical QuantizedLinear PyTree when available (always present with trill.kernels).
try:
    from trill.kernels.quant_matmul import QuantizedLinear as _QuantizedLinear
except Exception:  # pragma: no cover - standalone fallback
    @dataclass
    class _QuantizedLinear:  # type: ignore[no-redef]
        scheme: str
        weight: object
        scale: Optional[object] = None
        offset: Optional[object] = None
        global_scale: Optional[object] = None
        out_features: int = 0
        in_features: int = 0
        group_size: int = 0


QuantizedLinear = _QuantizedLinear


def _maybe_to_jax(arr: Optional[np.ndarray], *, use_jax: bool):
    if arr is None or not use_jax:
        return arr
    try:
        import jax.numpy as jnp  # type: ignore

        return jnp.asarray(arr)
    except Exception:
        return arr


# ---------------------------------------------------------------------------
# Sub-byte packing helpers matching quant_matmul.py ([K // pack, N] uint32)
# ---------------------------------------------------------------------------
def pack_u32_k(q_kn: np.ndarray, bits: int) -> np.ndarray:
    """Pack uint8 ``[K, N]`` codes along ``K`` into ``uint32 [K // pack, N]``."""
    pack = 32 // bits
    q = np.asarray(q_kn, dtype=np.uint32)
    k, n = q.shape
    if k % pack != 0:
        raise ValueError(f"K={k} must be divisible by {pack} for {bits}-bit uint32 packing")
    mask = np.uint32((1 << bits) - 1)
    q_r = (q & mask).reshape(k // pack, pack, n)
    out = np.zeros((k // pack, n), dtype=np.uint32)
    for i in range(pack):
        out |= q_r[:, i, :] << np.uint32(i * bits)
    return out


def unpack_u32_k(packed_u32: np.ndarray, bits: int) -> np.ndarray:
    """Unpack ``uint32 [K // pack, N]`` along ``K`` into ``uint8 [K, N]``."""
    pack = 32 // bits
    p = np.asarray(packed_u32, dtype=np.uint32)
    kp, n = p.shape
    mask = np.uint32((1 << bits) - 1)
    out = np.empty((kp, pack, n), dtype=np.uint8)
    for i in range(pack):
        out[:, i, :] = ((p >> np.uint32(i * bits)) & mask).astype(np.uint8)
    return out.reshape(kp * pack, n)


def pack_int4_uint32(q_kn: np.ndarray) -> np.ndarray:
    return pack_u32_k(q_kn, bits=4)


def unpack_int4_uint32(packed: np.ndarray) -> np.ndarray:
    return unpack_u32_k(packed, bits=4)


def pack_int2_uint32(q_kn: np.ndarray) -> np.ndarray:
    return pack_u32_k(q_kn, bits=2)


def unpack_int2_uint32(packed: np.ndarray) -> np.ndarray:
    return unpack_u32_k(packed, bits=2)


# ---------------------------------------------------------------------------
# Checkpoint format decoders (FP8-b128, MXFP4-g32, NVFP4-g16, Muse-INT4-g256)
# ---------------------------------------------------------------------------
def decode_fp8_e4m3fn(raw_u8: np.ndarray) -> np.ndarray:
    """Decode raw ``uint8`` OCP FP8 E4M3FN bytes to ``float32``."""
    return FP8_E4M3FN_LUT[np.asarray(raw_u8, dtype=np.uint8)]


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert ``float32`` array to BF16 raw ``uint16`` using round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    # Preserve NaNs by forcing quiet bit if exponent==0xFF and mantissa!=0
    is_nan = ((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
        (u32 & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bf16 = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bf16)
    return bf16


def decode_e8m0_to_f32(e8m0_u8: np.ndarray) -> np.ndarray:
    """Decode linear ``uint8`` E8M0 exponent bytes to ``float32`` powers of 2."""
    u8 = np.asarray(e8m0_u8, dtype=np.uint32)
    bits = u8 << np.uint32(23)
    out = bits.view(np.float32).copy()
    out[u8 == 0] = np.float32(2.0 ** -127)
    out[u8 == 255] = np.float32(np.nan)
    return out


def unpack_low_nibble_even_col(packed_u8: np.ndarray) -> np.ndarray:
    """Unpack ``uint8 [..., K/2]`` (even col in low nibble) to ``uint8 [..., K]``."""
    p = np.asarray(packed_u8, dtype=np.uint8)
    out = np.empty((*p.shape[:-1], p.shape[-1] * 2), dtype=np.uint8)
    out[..., 0::2] = p & 0x0F
    out[..., 1::2] = (p >> 4) & 0x0F
    return out


def dequant_fp8_b128(
    weight_u8: np.ndarray,
    scale_inv_f32: np.ndarray,
    block_size: int = 128,
) -> np.ndarray:
    """Dequantize Qwen4 FP8 E4M3FN block-128 weight ``[N, K]`` to ``float32``."""
    w = decode_fp8_e4m3fn(weight_u8)
    n, k = w.shape
    sc = np.asarray(scale_inv_f32, dtype=np.float32)
    expected = (math.ceil(n / block_size), math.ceil(k / block_size))
    if sc.shape != expected:
        raise ValueError(
            f"FP8 block-{block_size} scale_inv shape mismatch for weight {w.shape}: "
            f"expected {expected}, got {sc.shape}"
        )
    sc_full = np.repeat(np.repeat(sc, block_size, axis=0), block_size, axis=1)[:n, :k]
    return w * sc_full


def dequant_mxfp4_e8m0(
    weight_u8: np.ndarray,
    scale_e8m0: np.ndarray,
    group_size: int = 32,
) -> np.ndarray:
    """Dequantize Mistral 5 MXFP4 (E2M1 + uint8 E8M0) ``[N, K/2]`` to ``float32 [N, K]``."""
    codes = unpack_low_nibble_even_col(weight_u8)
    vals = E2M1_LUT_F32[codes]
    n, k = vals.shape
    sc = decode_e8m0_to_f32(scale_e8m0)
    return (vals.reshape(n, k // group_size, group_size) * sc[:, :, None]).reshape(n, k)


def dequant_nvfp4_g16(
    weight_u8: np.ndarray,
    scale_fp8_u8: np.ndarray,
    global_scale: float | np.ndarray = 1.0,
    group_size: int = 16,
) -> np.ndarray:
    """Dequantize ModelOpt/Muse NVFP4 ``[N, K/2]`` to ``float32 [N, K]``."""
    codes = unpack_low_nibble_even_col(weight_u8)
    vals = E2M1_LUT_F32[codes]
    n, k = vals.shape
    sc = decode_fp8_e4m3fn(scale_fp8_u8)
    gsc = float(np.asarray(global_scale, dtype=np.float32).reshape(-1)[0])
    return (vals.reshape(n, k // group_size, group_size) * (sc * gsc)[:, :, None]).reshape(n, k)


def dequant_muse_int4_g256(
    weight_packed_u8: np.ndarray,
    scale_f16: np.ndarray,
    offset_f16: np.ndarray,
    group_size: int = 256,
) -> np.ndarray:
    """Dequantize Muse Glimmer QAT fractional-INT4 ``g256`` to ``float32 [N, K]``."""
    q = unpack_low_nibble_even_col(weight_packed_u8).astype(np.float32)
    n, k = q.shape
    sc = np.asarray(scale_f16, dtype=np.float32)
    off = np.asarray(offset_f16, dtype=np.float32)
    return ((q.reshape(n, k // group_size, group_size) + off[:, :, None]) * sc[:, :, None]).reshape(n, k)


def dequant_numpy(w: QuantizedLinear) -> np.ndarray:
    """Dequantize any supported :class:`QuantizedLinear` to float32 ``[N, K]``."""
    s = w.scheme
    n, k = w.out_features, w.in_features
    wn = np.asarray(w.weight)
    if s == "bf16":
        return wn.astype(np.float32)
    if s == "int8_row":
        sc = np.asarray(w.scale, dtype=np.float32).reshape(n, 1)
        return wn.astype(np.float32) * sc
    if s == "fp8_b128":
        raw = wn.view(np.uint8) if wn.dtype.itemsize == 1 else wn.astype(np.uint8)
        return dequant_fp8_b128(raw, np.asarray(w.scale, dtype=np.float32), w.group_size or 128)
    if s in ("w4_g128", "w2_g128"):
        bits = 4 if s == "w4_g128" else 2
        g = w.group_size or 128
        q = unpack_u32_k(wn, bits=bits).astype(np.float32)  # [K, N]
        sc = np.asarray(w.scale, dtype=np.float32)  # [K/G, N]
        if w.offset is None:
            zp = float(1 << (bits - 1))
            deq_kn = ((q - zp).reshape(k // g, g, n) * sc[:, None, :]).reshape(k, n)
        else:
            off = np.asarray(w.offset, dtype=np.float32)
            deq_kn = ((q.reshape(k // g, g, n) + off[:, None, :]) * sc[:, None, :]).reshape(k, n)
        return deq_kn.T.copy()
    if s == "muse_int4_g256":
        return dequant_muse_int4_g256(wn, np.asarray(w.scale), np.asarray(w.offset), w.group_size or 256)
    if s == "nvfp4_g16":
        sc_raw = np.asarray(w.scale)
        sc_u8 = sc_raw.view(np.uint8) if sc_raw.dtype.itemsize == 1 else sc_raw.astype(np.uint8)
        gsc = 1.0 if w.global_scale is None else np.asarray(w.global_scale)
        return dequant_nvfp4_g16(wn, sc_u8, gsc, w.group_size or 16)
    if s == "mxfp4_g32":
        return dequant_mxfp4_e8m0(wn, np.asarray(w.scale), w.group_size or 32)
    raise ValueError(f"Unsupported scheme: {s}")


# ---------------------------------------------------------------------------
# Basalt Weighted-Scale Search (column-energy weighted MSE minimization)
# ---------------------------------------------------------------------------
_SCALE_MULTIPLIERS = np.linspace(0.5, 1.5, 17, dtype=np.float32)


def _find_group_scale_offset(
    w_g: np.ndarray,
    bits: int,
    *,
    col_weights: Optional[np.ndarray] = None,
    symmetric: bool = True,
    weighted: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Find optimal scale (and optional offset) for group ``w_g [N, G]``.

    When ``weighted=True`` and ``col_weights`` (input mean-square ``x2 [G]``)
    is provided, selects the scale minimizing sum_j x2[j] * (w - q_hat)^2.
    """
    n, g = w_g.shape
    qmax_u = (1 << bits) - 1
    zp_sym = float(1 << (bits - 1))  # 8 for 4-bit, 2 for 2-bit

    if symmetric:
        amax = np.max(np.abs(w_g), axis=1, keepdims=True)
        qmax_s = float(zp_sym - 1)  # 7 for int4, 1 for int2
        base_scale = np.where(amax > 0.0, amax / max(qmax_s, 1.0), 1.0).astype(np.float32)
        if not weighted or col_weights is None:
            return base_scale[:, 0], None

        cw = np.maximum(np.asarray(col_weights, dtype=np.float32).reshape(1, g), 1e-12)
        best_err = np.full(n, np.inf, dtype=np.float64)
        best_scale = base_scale[:, 0].copy()
        for mult in _SCALE_MULTIPLIERS:
            cand = np.maximum(base_scale * mult, 1e-12)
            q = np.clip(np.round(w_g / cand) + zp_sym, 0.0, float(qmax_u))
            recon = (q - zp_sym) * cand
            err = np.sum(cw * (w_g - recon) ** 2, axis=1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_scale = np.where(better, cand[:, 0], best_scale)
        return best_scale.astype(np.float32), None

    # Asymmetric: recon = (q + offset) * scale, q in [0, qmax_u]
    w_min = np.min(w_g, axis=1, keepdims=True)
    w_max = np.max(w_g, axis=1, keepdims=True)
    span = np.maximum(w_max - w_min, 0.0)
    base_scale = np.where(span > 0.0, span / float(qmax_u), 1.0).astype(np.float32)
    base_offset = np.where(span > 0.0, w_min / base_scale, 0.0).astype(np.float32)

    if not weighted or col_weights is None:
        return base_scale[:, 0], base_offset[:, 0]

    cw = np.maximum(np.asarray(col_weights, dtype=np.float32).reshape(1, g), 1e-12)
    best_err = np.full(n, np.inf, dtype=np.float64)
    best_scale = base_scale[:, 0].copy()
    best_off = base_offset[:, 0].copy()
    for mult in _SCALE_MULTIPLIERS:
        cand = np.maximum(base_scale * mult, 1e-12)
        off = np.where(span > 0.0, w_min / cand, 0.0).astype(np.float32)
        q = np.clip(np.round(w_g / cand - off), 0.0, float(qmax_u))
        recon = (q + off) * cand
        err = np.sum(cw * (w_g - recon) ** 2, axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_scale = np.where(better, cand[:, 0], best_scale)
        best_off = np.where(better, off[:, 0], best_off)
    return best_scale.astype(np.float32), best_off.astype(np.float32)


def _quantize_col_with_params(
    w_col: np.ndarray,
    scale: np.ndarray,
    offset: Optional[np.ndarray],
    bits: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize and immediately dequantize one column ``w_col [N]``."""
    qmax_u = float((1 << bits) - 1)
    if offset is None:
        zp = float(1 << (bits - 1))
        q = np.clip(np.round(w_col / scale) + zp, 0.0, qmax_u)
        dq = (q - zp) * scale
    else:
        q = np.clip(np.round(w_col / scale - offset), 0.0, qmax_u)
        dq = (q + offset) * scale
    return q.astype(np.uint8), dq.astype(np.float32)


def _damped_inv_cholesky(h: np.ndarray, damp: float = 0.01) -> np.ndarray:
    """Compute GPTQ upper-triangular Cholesky factor of damped ``H^{-1}``."""
    k = h.shape[0]
    h64 = np.asarray(h, dtype=np.float64).copy()
    diag = np.diag(h64).copy()
    dead = diag <= 0.0
    if np.any(dead):
        h64[dead, :] = 0.0
        h64[:, dead] = 0.0
        h64[dead, dead] = 1.0
    mean_diag = float(np.mean(np.diag(h64)))
    if mean_diag <= 0.0 or not math.isfinite(mean_diag):
        return np.eye(k, dtype=np.float64)
    damp_val = damp * mean_diag
    h64[np.diag_indices(k)] += damp_val
    # Cholesky of H -> invert -> Cholesky of H^{-1} (upper triangular)
    try:
        l_mat = np.linalg.cholesky(h64)
        l_inv = np.linalg.inv(l_mat)
        h_inv = l_inv.T @ l_inv
        u_mat = np.linalg.cholesky(h_inv).T
        return u_mat
    except np.linalg.LinAlgError:
        # Escalate damping defensively for ill-conditioned Hessians.
        for extra in (0.05, 0.1, 0.5, 1.0):
            try:
                h_try = h64.copy()
                h_try[np.diag_indices(k)] += extra * mean_diag
                l_mat = np.linalg.cholesky(h_try)
                l_inv = np.linalg.inv(l_mat)
                h_inv = l_inv.T @ l_inv
                return np.linalg.cholesky(h_inv).T
            except np.linalg.LinAlgError:
                continue
        return np.eye(k, dtype=np.float64)


def compute_hessian(activations: np.ndarray) -> np.ndarray:
    """Compute empirical input Hessian ``H = (2 / M) X^T X`` from ``X [M, K]``."""
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    m = max(1, x.shape[0])
    return (x.T @ x) * (2.0 / m)


def gptq_quantize_matrix(
    weight_nk: np.ndarray,
    hessian: Optional[np.ndarray] = None,
    *,
    bits: Literal[2, 4, 8] = 4,
    group_size: int = 128,
    block_size: int = 128,
    damp: float = 0.01,
    symmetric: bool = True,
    weighted_scales: bool = True,
    use_gptq: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Run Basalt weighted-scale + damped inverse Cholesky GPTQ on ``W [N, K]``.

    Returns ``(q_codes [K, N] uint8, scales [K // G, N] f32, offsets [K // G, N] f32 | None)``.
    """
    w = np.asarray(weight_nk, dtype=np.float32).copy()
    if w.ndim != 2:
        raise ValueError(f"weight_nk must be 2D [N, K], got {w.shape}")
    n, k = w.shape
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be 2, 4, or 8, got {bits}")
    if k % group_size != 0:
        raise ValueError(f"in_features K={k} must be divisible by group_size={group_size}")

    num_groups = k // group_size
    if hessian is not None:
        h = np.asarray(hessian, dtype=np.float64)
        if h.shape != (k, k):
            raise ValueError(f"Expected Hessian shape ({k}, {k}), got {h.shape}")
        col_weights = np.maximum(np.diag(h), 0.0).astype(np.float32)
        u_inv = _damped_inv_cholesky(h, damp=damp) if use_gptq else np.eye(k, dtype=np.float64)
    else:
        col_weights = None
        u_inv = np.eye(k, dtype=np.float64)

    q_nk = np.empty((n, k), dtype=np.uint8)
    scales_ng = np.empty((n, num_groups), dtype=np.float32)
    offsets_ng: Optional[np.ndarray] = (
        None if symmetric else np.empty((n, num_groups), dtype=np.float32)
    )

    if not use_gptq or hessian is None:
        # Fast vectorized RTN (optionally weighted-scale) path.
        for g_idx in range(num_groups):
            c0 = g_idx * group_size
            c1 = c0 + group_size
            cw = col_weights[c0:c1] if col_weights is not None else None
            sc, off = _find_group_scale_offset(
                w[:, c0:c1], bits=bits, col_weights=cw, symmetric=symmetric, weighted=weighted_scales
            )
            scales_ng[:, g_idx] = sc
            if offsets_ng is not None and off is not None:
                offsets_ng[:, g_idx] = off
            qmax_u = float((1 << bits) - 1)
            if off is None:
                zp = float(1 << (bits - 1))
                q_g = np.clip(np.round(w[:, c0:c1] / sc[:, None]) + zp, 0.0, qmax_u)
            else:
                q_g = np.clip(np.round(w[:, c0:c1] / sc[:, None] - off[:, None]), 0.0, qmax_u)
            q_nk[:, c0:c1] = q_g.astype(np.uint8)
    else:
        # Damped inverse Cholesky GPTQ block loop (block_size=128 default).
        block_size = max(1, int(block_size))
        for i1 in range(0, k, block_size):
            i2 = min(i1 + block_size, k)
            b_len = i2 - i1
            w_blk = w[:, i1:i2].copy()
            err_blk = np.zeros((n, b_len), dtype=np.float64)
            u_blk = u_inv[i1:i2, i1:i2]

            for j in range(b_len):
                col = i1 + j
                if col % group_size == 0:
                    g_idx = col // group_size
                    g_end = min(col + group_size, k)
                    # Build group view combining remaining columns in block + tail
                    if g_end <= i2:
                        w_g = w_blk[:, j : j + (g_end - col)]
                    else:
                        w_g = np.concatenate([w_blk[:, j:], w[:, i2:g_end]], axis=1)
                    cw = col_weights[col:g_end] if col_weights is not None else None
                    sc, off = _find_group_scale_offset(
                        w_g,
                        bits=bits,
                        col_weights=cw,
                        symmetric=symmetric,
                        weighted=weighted_scales,
                    )
                    scales_ng[:, g_idx] = sc
                    if offsets_ng is not None and off is not None:
                        offsets_ng[:, g_idx] = off

                g_idx = col // group_size
                sc_col = scales_ng[:, g_idx]
                off_col = offsets_ng[:, g_idx] if offsets_ng is not None else None
                w_col = w_blk[:, j]
                q_col, dq_col = _quantize_col_with_params(w_col, sc_col, off_col, bits=bits)
                q_nk[:, col] = q_col

                d = u_blk[j, j]
                if d != 0.0:
                    err = (w_col.astype(np.float64) - dq_col.astype(np.float64)) / d
                    err_blk[:, j] = err
                    if j + 1 < b_len:
                        w_blk[:, j + 1 :] -= np.outer(err, u_blk[j, j + 1 :]).astype(np.float32)

            if i2 < k:
                w[:, i2:] -= (err_blk @ u_inv[i1:i2, i2:]).astype(np.float32)

    q_kn = np.ascontiguousarray(q_nk.T)
    scales_gn = np.ascontiguousarray(scales_ng.T)
    offsets_gn = np.ascontiguousarray(offsets_ng.T) if offsets_ng is not None else None
    return q_kn, scales_gn, offsets_gn


# ---------------------------------------------------------------------------
# Public Quantizers targeting TPU v6e-1 native QuantizedLinear containers
# ---------------------------------------------------------------------------
def quantize_w4_g128(
    weight_nk: np.ndarray,
    hessian: Optional[np.ndarray] = None,
    *,
    group_size: int = 128,
    block_size: int = 128,
    damp: float = 0.01,
    symmetric: bool = True,
    use_gptq: bool = True,
    weighted_scales: bool = True,
    scale_dtype: Union[np.dtype, str] = np.float32,
    use_jax: bool = False,
) -> QuantizedLinear:
    """Quantize ``[N, K]`` weight to TPU-native ``uint32``-packed ``w4_g128``."""
    w = np.asarray(weight_nk, dtype=np.float32)
    n, k = w.shape
    q_kn, scales_gn, offsets_gn = gptq_quantize_matrix(
        w,
        hessian=hessian,
        bits=4,
        group_size=group_size,
        block_size=block_size,
        damp=damp,
        symmetric=symmetric,
        weighted_scales=weighted_scales,
        use_gptq=use_gptq,
    )
    packed = pack_int4_uint32(q_kn)
    sc = scales_gn.astype(scale_dtype)
    off = offsets_gn.astype(scale_dtype) if offsets_gn is not None else None
    return QuantizedLinear(
        scheme="w4_g128",
        weight=_maybe_to_jax(packed, use_jax=use_jax),
        scale=_maybe_to_jax(sc, use_jax=use_jax),
        offset=_maybe_to_jax(off, use_jax=use_jax),
        global_scale=None,
        out_features=n,
        in_features=k,
        group_size=group_size,
    )


def quantize_w2_g128(
    weight_nk: np.ndarray,
    hessian: Optional[np.ndarray] = None,
    *,
    group_size: int = 128,
    block_size: int = 128,
    damp: float = 0.01,
    symmetric: bool = False,
    use_gptq: bool = True,
    weighted_scales: bool = True,
    scale_dtype: Union[np.dtype, str] = np.float32,
    use_jax: bool = False,
) -> QuantizedLinear:
    """Quantize ``[N, K]`` weight to TPU-native ``uint32``-packed ``w2_g128``."""
    w = np.asarray(weight_nk, dtype=np.float32)
    n, k = w.shape
    q_kn, scales_gn, offsets_gn = gptq_quantize_matrix(
        w,
        hessian=hessian,
        bits=2,
        group_size=group_size,
        block_size=block_size,
        damp=damp,
        symmetric=symmetric,
        weighted_scales=weighted_scales,
        use_gptq=use_gptq,
    )
    packed = pack_int2_uint32(q_kn)
    sc = scales_gn.astype(scale_dtype)
    off = offsets_gn.astype(scale_dtype) if offsets_gn is not None else None
    return QuantizedLinear(
        scheme="w2_g128",
        weight=_maybe_to_jax(packed, use_jax=use_jax),
        scale=_maybe_to_jax(sc, use_jax=use_jax),
        offset=_maybe_to_jax(off, use_jax=use_jax),
        global_scale=None,
        out_features=n,
        in_features=k,
        group_size=group_size,
    )


def quantize_int8_row(
    weight_nk: np.ndarray,
    *,
    scale_dtype: Union[np.dtype, str] = np.float32,
    use_jax: bool = False,
) -> QuantizedLinear:
    """Symmetric per-output-row INT8 quantization for ``[N, K]`` dense weights."""
    w = np.asarray(weight_nk, dtype=np.float32)
    n, k = w.shape
    amax = np.max(np.abs(w), axis=1)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
    return QuantizedLinear(
        scheme="int8_row",
        weight=_maybe_to_jax(q, use_jax=use_jax),
        scale=_maybe_to_jax(scale.astype(scale_dtype), use_jax=use_jax),
        offset=None,
        global_scale=None,
        out_features=n,
        in_features=k,
        group_size=k,
    )


# ---------------------------------------------------------------------------
# Fast Streaming Block-128 FP8 -> uint32-packed W4 g128 Online Converter
# ---------------------------------------------------------------------------
def stream_fp8_b128_to_w4_g128(
    weight_fp8_u8: np.ndarray,
    weight_scale_inv: np.ndarray,
    *,
    chunk_rows: int = 128,
    group_size: int = 128,
    symmetric: bool = True,
    scale_dtype: Union[np.dtype, str] = np.float32,
    use_jax: bool = False,
) -> QuantizedLinear:
    """Stream-convert Qwen4 FP8 ``F8_E4M3`` block-128 weights to ``w4_g128``.

    Processes ``chunk_rows`` rows at a time (rounded to a multiple of 128) so
    converting 30 GiB of FP8 routed experts never materializes a 60 GiB FP32 buffer.
    """
    raw = np.asarray(weight_fp8_u8)
    if raw.dtype != np.uint8:
        raw = raw.view(np.uint8)
    sc_inv = np.asarray(weight_scale_inv, dtype=np.float32)
    n, k = raw.shape
    expected_sc = (math.ceil(n / 128), math.ceil(k / 128))
    if sc_inv.shape != expected_sc:
        raise ValueError(
            f"FP8 block-128 scale_inv shape mismatch for weight {raw.shape}: "
            f"expected {expected_sc}, got {sc_inv.shape}"
        )
    if k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")

    step = max(128, (int(chunk_rows) // 128) * 128)
    packed_out = np.empty((k // 8, n), dtype=np.uint32)
    scales_out = np.empty((k // group_size, n), dtype=np.float32)
    offsets_out: Optional[np.ndarray] = (
        None if symmetric else np.empty((k // group_size, n), dtype=np.float32)
    )

    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        sr0 = r0 // 128
        sr1 = math.ceil(r1 / 128)
        w_strip = dequant_fp8_b128(raw[r0:r1], sc_inv[sr0:sr1], block_size=128)
        q_kn, s_gn, o_gn = gptq_quantize_matrix(
            w_strip,
            hessian=None,
            bits=4,
            group_size=group_size,
            symmetric=symmetric,
            weighted_scales=False,
            use_gptq=False,
        )
        packed_out[:, r0:r1] = pack_int4_uint32(q_kn)
        scales_out[:, r0:r1] = s_gn
        if offsets_out is not None and o_gn is not None:
            offsets_out[:, r0:r1] = o_gn

    return QuantizedLinear(
        scheme="w4_g128",
        weight=_maybe_to_jax(packed_out, use_jax=use_jax),
        scale=_maybe_to_jax(scales_out.astype(scale_dtype), use_jax=use_jax),
        offset=_maybe_to_jax(offsets_out.astype(scale_dtype), use_jax=use_jax)
        if offsets_out is not None
        else None,
        global_scale=None,
        out_features=n,
        in_features=k,
        group_size=group_size,
    )


def iter_fp8_b128_w4_chunks(
    weight_fp8_u8: np.ndarray,
    weight_scale_inv: np.ndarray,
    *,
    chunk_rows: int = 128,
    group_size: int = 128,
) -> Iterator[Tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(r0, r1, packed_u32_chunk [K/8, r1-r0], scale_chunk [K/G, r1-r0])``."""
    raw = np.asarray(weight_fp8_u8)
    if raw.dtype != np.uint8:
        raw = raw.view(np.uint8)
    sc_inv = np.asarray(weight_scale_inv, dtype=np.float32)
    n, _ = raw.shape
    step = max(128, (int(chunk_rows) // 128) * 128)
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        sr0 = r0 // 128
        sr1 = math.ceil(r1 / 128)
        w_strip = dequant_fp8_b128(raw[r0:r1], sc_inv[sr0:sr1], block_size=128)
        q_kn, s_gn, _ = gptq_quantize_matrix(
            w_strip, hessian=None, bits=4, group_size=group_size, symmetric=True, use_gptq=False
        )
        yield r0, r1, pack_int4_uint32(q_kn), s_gn


__all__ = [
    "E2M1_LUT_F32",
    "QuantizedLinear",
    "pack_u32_k",
    "unpack_u32_k",
    "pack_int4_uint32",
    "unpack_int4_uint32",
    "pack_int2_uint32",
    "unpack_int2_uint32",
    "decode_fp8_e4m3fn",
    "f32_to_bf16_u16",
    "decode_e8m0_to_f32",
    "unpack_low_nibble_even_col",
    "dequant_fp8_b128",
    "dequant_mxfp4_e8m0",
    "dequant_nvfp4_g16",
    "dequant_muse_int4_g256",
    "dequant_numpy",
    "compute_hessian",
    "gptq_quantize_matrix",
    "quantize_w4_g128",
    "quantize_w2_g128",
    "quantize_int8_row",
    "stream_fp8_b128_to_w4_g128",
    "iter_fp8_b128_w4_chunks",
]
