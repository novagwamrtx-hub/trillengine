"""Multi-backend pure-JAX GPU/CPU kernels + optional Triton CUDA/ROCm source emitters.

All executable kernels run cleanly on CPU, TPU, and GPU with ZERO CUDA/Triton dependency:
  - ``fp8_e4m3_quantize`` / ``fp8_e4m3_dequantize`` / ``fp8_e4m3_matmul``:
      Hopper/Ada/Blackwell/CDNA3 FP8 E4M3FN with per-tensor, per-row, or block-128x128 scaling.
  - ``w4a16_marlin_pack`` / ``w4a16_marlin_unpack`` / ``w4a16_matmul``:
      Group-wise symmetric/asymmetric INT4 weights packed 8x per uint32 along K (Marlin layout)
      for Ampere, Ada, Turing, consumer RTX, and CPU fallback.
  - ``tiled_flash_sdpa``:
      Block-wise online-softmax FlashAttention-2/3 style scaled dot-product attention with
      GQA/MQA, causal masking (including decode offset T_kv - T_q), sliding window, softcap,
      and arbitrary boolean/additive masks.
  - ``emit_triton_fp8_matmul_src`` / ``emit_triton_flash_attn_src``:
      Optional Triton kernel source code generators for runtime CUDA/ROCm compilation.
"""
from __future__ import annotations

import importlib.util
import math
from typing import Literal, Optional, Tuple

import jax
import jax.numpy as jnp

FP8_E4M3_MAX: float = 448.0
_NEG_INF: float = -1e30


def has_triton() -> bool:
    """Return True if the optional ``triton`` package is importable in this environment."""
    return importlib.util.find_spec("triton") is not None


# ---------------------------------------------------------------------------
# 1. FP8 E4M3FN Quantization & Matmul (Hopper / Blackwell / Ada / CDNA3)
# ---------------------------------------------------------------------------

def _round_to_e4m3_simulated(x_f32: jax.Array) -> jax.Array:
    """Software simulation of IEEE/FN E4M3 (3 mantissa bits, max 448, no inf)."""
    ax = jnp.clip(jnp.abs(x_f32), 0.0, FP8_E4M3_MAX)
    sign = jnp.where(x_f32 < 0.0, -1.0, 1.0)
    # Normal range min = 2^-6; subnormal step = 2^-9
    is_sub = ax < (2.0 ** -6)
    sub_step = jnp.float32(2.0 ** -9)
    sub_val = jnp.rint(ax / sub_step) * sub_step

    exp = jnp.floor(jnp.log2(jnp.maximum(ax, jnp.float32(2.0 ** -6))))
    mant_step = jnp.exp2(exp - 3.0)
    norm_val = jnp.rint(ax / mant_step) * mant_step
    return sign * jnp.clip(jnp.where(is_sub, sub_val, norm_val), 0.0, FP8_E4M3_MAX)


def fp8_e4m3_quantize(
    x: jax.Array,
    *,
    granularity: Literal["tensor", "row", "block"] = "tensor",
    block_size: int = 128,
    simulate: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Quantize floating-point tensor ``x`` to FP8 E4M3FN with FP32 scales.

    Returns ``(q, scale)`` where:
      - ``granularity="tensor"``: scalar ``scale`` shape ``()``
      - ``granularity="row"``   : per-row ``scale`` shape ``(*x.shape[:-1], 1)``
      - ``granularity="block"`` : 2D block ``scale`` shape ``(ceil(M/bs), ceil(K/bs))``
    """
    xf = x.astype(jnp.float32)
    if granularity == "tensor":
        amax = jnp.max(jnp.abs(xf))
        scale = jnp.where(amax > 0.0, amax / jnp.float32(FP8_E4M3_MAX), jnp.float32(1.0))
        scaled = jnp.clip(xf / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    elif granularity == "row":
        amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
        scale = jnp.where(amax > 0.0, amax / jnp.float32(FP8_E4M3_MAX), jnp.float32(1.0))
        scaled = jnp.clip(xf / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    elif granularity == "block":
        if xf.ndim != 2:
            raise ValueError(f"Block FP8 quantization expects a 2D tensor, got shape {xf.shape}")
        m, k = xf.shape
        bs = int(block_size)
        mb = math.ceil(m / bs)
        kb = math.ceil(k / bs)
        pad_m = mb * bs - m
        pad_k = kb * bs - k
        xp = jnp.pad(xf, ((0, pad_m), (0, pad_k))) if (pad_m or pad_k) else xf
        blocks = xp.reshape(mb, bs, kb, bs)
        amax = jnp.max(jnp.abs(blocks), axis=(1, 3))
        scale = jnp.where(amax > 0.0, amax / jnp.float32(FP8_E4M3_MAX), jnp.float32(1.0))
        scaled_blocks = jnp.clip(blocks / scale[:, None, :, None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
        scaled = scaled_blocks.reshape(mb * bs, kb * bs)[:m, :k]
    else:
        raise ValueError(f"Unknown FP8 granularity {granularity!r}; expected 'tensor', 'row', or 'block'")

    if simulate:
        return _round_to_e4m3_simulated(scaled), scale.astype(jnp.float32)
    return scaled.astype(jnp.float8_e4m3fn), scale.astype(jnp.float32)


def fp8_e4m3_dequantize(
    q: jax.Array,
    scale: jax.Array,
    *,
    block_size: int = 128,
    dtype=jnp.float32,
) -> jax.Array:
    """Dequantize an FP8 E4M3FN tensor (or simulated FP32 tensor) using ``scale``."""
    qf = q.astype(jnp.float32)
    sc = scale.astype(jnp.float32)
    if sc.ndim == 0 or sc.shape == qf.shape or (sc.ndim == qf.ndim and sc.shape[-1] == 1):
        return (qf * sc).astype(dtype)
    if qf.ndim == 2 and sc.ndim == 2:
        m, k = qf.shape
        bs = int(block_size)
        sc_exp = jnp.repeat(jnp.repeat(sc, bs, axis=0), bs, axis=1)[:m, :k]
        return (qf * sc_exp).astype(dtype)
    return (qf * sc).astype(dtype)


def fp8_e4m3_matmul(
    x: jax.Array,
    w_nk: Optional[jax.Array] = None,
    *,
    w_quantized: Optional[Tuple[jax.Array, jax.Array]] = None,
    granularity: Literal["tensor", "row", "block"] = "tensor",
    block_size: int = 128,
    simulate: bool = False,
    out_dtype=jnp.bfloat16,
) -> jax.Array:
    """Compute ``x[..., K] @ W[N, K]^T`` using FP8 E4M3FN scaling & FP32 accumulation.

    Accepts either dense ``w_nk`` (quantized on the fly) or pre-quantized
    ``w_quantized=(w_fp8, w_scale)``. Uses native GPU FP8 ``jnp.dot`` on CUDA/ROCm
    for per-tensor/per-row scaling when hardware FP8 is available, and exact
    FP32-accumulate fallback on CPU/TPU/block-scaled paths.
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.reshape(-1, k)

    if w_quantized is not None:
        w_q, w_sc = w_quantized
    elif w_nk is not None:
        w_q, w_sc = fp8_e4m3_quantize(
            w_nk, granularity=granularity, block_size=block_size, simulate=simulate
        )
    else:
        raise ValueError("Provide either dense `w_nk` or pre-quantized `w_quantized`.")

    if w_q.shape[-1] != k:
        raise ValueError(f"Weight K={w_q.shape[-1]} does not match input K={k}")

    n = w_q.shape[0]
    x_gran: Literal["tensor", "row", "block"] = "row" if granularity == "row" else "tensor"
    x_q, x_sc = fp8_e4m3_quantize(x_2d, granularity=x_gran, block_size=block_size, simulate=simulate)

    # Native GPU FP8 Tensor Core path for non-block scaling
    use_native_gpu = (
        not simulate
        and jax.default_backend() == "gpu"
        and granularity in ("tensor", "row")
        and x_q.dtype == jnp.float8_e4m3fn
        and w_q.dtype == jnp.float8_e4m3fn
    )
    if use_native_gpu:
        acc = jnp.dot(x_q, jnp.transpose(w_q, (1, 0)), preferred_element_type=jnp.float32)
        if granularity == "row":
            out_2d = acc * x_sc * jnp.transpose(w_sc, (1, 0))
        else:
            out_2d = acc * (x_sc * w_sc)
    else:
        x_f32 = fp8_e4m3_dequantize(x_q, x_sc, block_size=block_size, dtype=jnp.float32)
        w_f32 = fp8_e4m3_dequantize(w_q, w_sc, block_size=block_size, dtype=jnp.float32)
        out_2d = jnp.dot(x_f32, jnp.transpose(w_f32, (1, 0)), preferred_element_type=jnp.float32)

    return out_2d.astype(out_dtype).reshape(*orig_shape[:-1], n)


# ---------------------------------------------------------------------------
# 2. Marlin-style Group-wise W4A16 (Ampere / Ada / Turing / Consumer / CPU)
# ---------------------------------------------------------------------------

def _pack_8x4bit_along_k(q_kn_u8: jax.Array) -> jax.Array:
    """Pack uint8 [K, N] codes in [0..15] into uint32 [K // 8, N]."""
    k, n = q_kn_u8.shape
    if k % 8 != 0:
        raise ValueError(f"K={k} must be divisible by 8 for uint32 4-bit packing")
    shifts = (jnp.arange(8, dtype=jnp.uint32) * jnp.uint32(4))[None, :, None]
    qr = q_kn_u8.astype(jnp.uint32).reshape(k // 8, 8, n) & jnp.uint32(0x0F)
    return jnp.sum(qr << shifts, axis=1).astype(jnp.uint32)


def _unpack_8x4bit_along_k(packed_u32: jax.Array) -> jax.Array:
    """Unpack uint32 [K // 8, N] into uint8 [K, N] codes in [0..15]."""
    shifts = (jnp.arange(8, dtype=jnp.uint32) * jnp.uint32(4))[:, None, None]
    unp = (packed_u32[None, :, :] >> shifts) & jnp.uint32(0x0F)
    return jnp.transpose(unp, (1, 0, 2)).reshape(packed_u32.shape[0] * 8, packed_u32.shape[1]).astype(jnp.uint8)


@jax.tree_util.register_pytree_node_class
class W4A16MarlinWeight:
    """PyTree container for Marlin-layout group-wise W4A16 packed weights.

    De-quantization formula for ``[K, N]`` matrix:
      - ``symmetric=True``  : ``W = (q - 8) * scale`` (``offset is None``)
      - ``symmetric=False`` : ``W = (q + offset) * scale`` (matches ``QuantizedLinear``)
    """

    def __init__(
        self,
        packed: jax.Array,
        scales: jax.Array,
        offset: Optional[jax.Array] = None,
        *,
        out_features: int = 0,
        in_features: int = 0,
        group_size: int = 128,
        symmetric: bool = True,
    ) -> None:
        self.packed = packed
        self.scales = scales
        self.offset = offset
        self.in_features = int(in_features) if in_features else int(packed.shape[0]) * 8
        self.out_features = int(out_features) if out_features else int(packed.shape[1])
        self.group_size = int(group_size)
        self.symmetric = bool(symmetric)

    def tree_flatten(self):
        return (self.packed, self.scales, self.offset), (
            self.out_features,
            self.in_features,
            self.group_size,
            self.symmetric,
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        out_f, in_f, g, sym = aux
        packed, scales, offset = children
        return cls(
            packed=packed,
            scales=scales,
            offset=offset,
            out_features=out_f,
            in_features=in_f,
            group_size=g,
            symmetric=sym,
        )

    def __repr__(self) -> str:
        return (
            f"W4A16MarlinWeight(out={self.out_features}, in={self.in_features}, "
            f"g={self.group_size}, sym={self.symmetric}, packed={tuple(self.packed.shape)})"
        )


def w4a16_marlin_pack(
    weight_nk: jax.Array,
    *,
    group_size: int = 128,
    symmetric: bool = True,
    scale_dtype=jnp.float32,
) -> W4A16MarlinWeight:
    """Pack ``[N, K]`` floating weights into group-wise 4-bit Marlin uint32 layout."""
    w_nk = jnp.asarray(weight_nk, dtype=jnp.float32)
    if w_nk.ndim != 2:
        raise ValueError(f"Expected 2D [N, K] weight matrix, got {w_nk.shape}")
    n, k = w_nk.shape
    g = int(group_size)
    if g < 8 or g % 8 != 0 or k % g != 0:
        raise ValueError(f"K={k} must be divisible by group_size={g} (multiple of 8)")

    w_kn = jnp.transpose(w_nk, (1, 0))
    ng = k // g
    w_g = w_kn.reshape(ng, g, n)

    if symmetric:
        amax = jnp.max(jnp.abs(w_g), axis=1)
        scales = jnp.where(amax > 0.0, amax / jnp.float32(7.0), jnp.float32(1.0))
        q = jnp.clip(jnp.rint(w_g / scales[:, None, :]) + jnp.float32(8.0), 0.0, 15.0).astype(jnp.uint8)
        offset = None
    else:
        w_min = jnp.min(w_g, axis=1)
        w_max = jnp.max(w_g, axis=1)
        rng = w_max - w_min
        scales = jnp.where(rng > 0.0, rng / jnp.float32(15.0), jnp.float32(1.0))
        q = jnp.clip(jnp.rint((w_g - w_min[:, None, :]) / scales[:, None, :]), 0.0, 15.0).astype(jnp.uint8)
        offset = (w_min / scales).astype(scale_dtype)

    packed = _pack_8x4bit_along_k(q.reshape(k, n))
    return W4A16MarlinWeight(
        packed=packed,
        scales=scales.astype(scale_dtype),
        offset=offset,
        out_features=n,
        in_features=k,
        group_size=g,
        symmetric=symmetric,
    )


def w4a16_marlin_unpack(w: W4A16MarlinWeight, *, dtype=jnp.float32) -> jax.Array:
    """Unpack ``W4A16MarlinWeight`` back to ``[K, N]``."""
    q = _unpack_8x4bit_along_k(w.packed).astype(jnp.float32)
    k, n = q.shape
    g = w.group_size
    ng = k // g
    q_g = q.reshape(ng, g, n)
    sc = w.scales.astype(jnp.float32)[:, None, :]
    if w.offset is None:
        deq = (q_g - jnp.float32(8.0)) * sc
    else:
        deq = (q_g + w.offset.astype(jnp.float32)[:, None, :]) * sc
    return deq.reshape(k, n).astype(dtype)


def w4a16_matmul(
    x: jax.Array,
    w: W4A16MarlinWeight,
    *,
    compute_dtype=jnp.float32,
    out_dtype=jnp.bfloat16,
) -> jax.Array:
    """Compute ``x[..., K] @ W[N, K]^T`` from Marlin-packed group-wise INT4 weights."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k != w.in_features:
        raise ValueError(f"Input K={k} does not match weight in_features={w.in_features}")
    x_2d = x.reshape(-1, k).astype(compute_dtype)
    w_kn = w4a16_marlin_unpack(w, dtype=compute_dtype)
    out = jnp.dot(x_2d, w_kn, preferred_element_type=jnp.float32)
    return out.astype(out_dtype).reshape(*orig_shape[:-1], w.out_features)


# ---------------------------------------------------------------------------
# 3. Tiled Online-Softmax FlashAttention-2/3 SDPA (Pure JAX, GQA/MQA, Causal)
# ---------------------------------------------------------------------------

def _broadcast_mask_to_bhqt(
    mask: jax.Array, b: int, h_q: int, t_q: int, t_kv: int
) -> jax.Array:
    """Normalize arbitrary mask shapes to additive FP32 ``[B, H_q, T_q, T_kv]``."""
    if mask.ndim == 2:
        m = mask[None, None, :, :]
    elif mask.ndim == 3:
        m = mask[:, None, :, :]
    elif mask.ndim == 4:
        m = mask
    else:
        raise ValueError(f"Unsupported attention mask ndim={mask.ndim}, shape={mask.shape}")
    m = jnp.broadcast_to(m, (b, h_q, t_q, t_kv))
    if m.dtype == jnp.bool_:
        return jnp.where(m, jnp.float32(0.0), jnp.float32(_NEG_INF))
    return m.astype(jnp.float32)


def tiled_flash_sdpa(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    mask: Optional[jax.Array] = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
    softcap: Optional[float] = None,
    sliding_window: Optional[int] = None,
    block_q: int = 64,
    block_kv: int = 64,
) -> jax.Array:
    """Block-wise online-softmax FlashAttention-2/3 SDPA in pure JAX.

    Args:
      q: ``[B, T_q, H_q, D]``
      k: ``[B, T_kv, H_kv, D]``
      v: ``[B, T_kv, H_kv, D]``
      mask: optional boolean (True=attend) or additive mask broadcastable to ``[B, H_q, T_q, T_kv]``.
      is_causal: apply causal mask aligned at the right end (``kv_idx <= q_idx + T_kv - T_q``).
      scale: logit scale (defaults to ``D ** -0.5``).
      softcap: optional tanh logit softcap.
      sliding_window: optional local window width.
      block_q, block_kv: tile sizes along sequence dimensions.

    Returns:
      Attention output with same shape and dtype as ``q``.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("tiled_flash_sdpa expects 4D [B, T, H, D] tensors for q, k, v")
    b, t_q, h_q, d = q.shape
    bk_b, t_kv, h_kv, dk = k.shape
    if b != bk_b or d != dk or v.shape != (b, t_kv, h_kv, d):
        raise ValueError(f"Mismatched SDPA shapes: q={q.shape}, k={k.shape}, v={v.shape}")
    if h_q % h_kv != 0:
        raise ValueError(f"num_q_heads ({h_q}) must be divisible by num_kv_heads ({h_kv})")

    out_dtype = q.dtype
    attn_scale = jnp.float32(d ** -0.5 if scale is None else scale)
    n_rep = h_q // h_kv
    bq = max(1, min(int(block_q), max(1, t_q)))
    bkv = max(1, min(int(block_kv), max(1, t_kv)))

    q_pad_len = (-t_q) % bq
    kv_pad_len = (-t_kv) % bkv
    q_p = jnp.pad(q.astype(jnp.float32), ((0, 0), (0, q_pad_len), (0, 0), (0, 0))) if q_pad_len else q.astype(jnp.float32)
    k_p = jnp.pad(k.astype(jnp.float32), ((0, 0), (0, kv_pad_len), (0, 0), (0, 0))) if kv_pad_len else k.astype(jnp.float32)
    v_p = jnp.pad(v.astype(jnp.float32), ((0, 0), (0, kv_pad_len), (0, 0), (0, 0))) if kv_pad_len else v.astype(jnp.float32)

    if n_rep > 1:
        k_p = jnp.repeat(k_p, n_rep, axis=2)
        v_p = jnp.repeat(v_p, n_rep, axis=2)

    add_mask_p: Optional[jax.Array] = None
    if mask is not None:
        add_mask = _broadcast_mask_to_bhqt(mask, b, h_q, t_q, t_kv)
        if q_pad_len or kv_pad_len:
            add_mask_p = jnp.pad(
                add_mask,
                ((0, 0), (0, 0), (0, q_pad_len), (0, kv_pad_len)),
                constant_values=jnp.float32(_NEG_INF),
            )
        else:
            add_mask_p = add_mask

    num_q_blocks = q_p.shape[1] // bq
    num_kv_blocks = k_p.shape[1] // bkv
    q_offset = t_kv - t_q

    q_blocks = q_p.reshape(b, num_q_blocks, bq, h_q, d)
    k_blocks = k_p.reshape(b, num_kv_blocks, bkv, h_q, d)
    v_blocks = v_p.reshape(b, num_kv_blocks, bkv, h_q, d)

    def _run_q_block(qb_idx: int):
        q_blk = q_blocks[:, qb_idx]  # [B, bq, H_q, D]
        q_pos = qb_idx * bq + jnp.arange(bq, dtype=jnp.int32)

        m_init = jnp.full((b, h_q, bq), jnp.float32(_NEG_INF), dtype=jnp.float32)
        l_init = jnp.zeros((b, h_q, bq), dtype=jnp.float32)
        o_init = jnp.zeros((b, h_q, bq, d), dtype=jnp.float32)

        def _kv_step(kb_idx, state):
            m_prev, l_prev, o_prev = state
            k_blk = k_blocks[:, kb_idx]  # [B, bkv, H_q, D]
            v_blk = v_blocks[:, kb_idx]  # [B, bkv, H_q, D]
            kv_pos = kb_idx * bkv + jnp.arange(bkv, dtype=jnp.int32)

            logits = jnp.einsum("bqhd,bkhd->bhqk", q_blk, k_blk) * attn_scale
            if softcap is not None and softcap > 0.0:
                cap = jnp.float32(softcap)
                logits = cap * jnp.tanh(logits / cap)

            valid_kv = kv_pos < t_kv
            logits = jnp.where(valid_kv[None, None, None, :], logits, jnp.float32(_NEG_INF))

            if is_causal:
                abs_q = q_pos[:, None] + q_offset
                causal_ok = kv_pos[None, :] <= abs_q
                logits = jnp.where(causal_ok[None, None, :, :], logits, jnp.float32(_NEG_INF))

            if sliding_window is not None:
                abs_q = q_pos[:, None] + q_offset
                win_ok = kv_pos[None, :] > (abs_q - int(sliding_window))
                logits = jnp.where(win_ok[None, None, :, :], logits, jnp.float32(_NEG_INF))

            if add_mask_p is not None:
                m_blk = jax.lax.dynamic_slice(
                    add_mask_p,
                    (0, 0, qb_idx * bq, kb_idx * bkv),
                    (b, h_q, bq, bkv),
                )
                logits = logits + m_blk

            m_blk = jnp.max(logits, axis=-1)  # [B, H_q, bq]
            m_new = jnp.maximum(m_prev, m_blk)
            # Guard exp(-inf - -inf) == NaN for fully masked rows
            m_safe = jnp.where(m_new > jnp.float32(_NEG_INF * 0.5), m_new, jnp.float32(0.0))
            alpha = jnp.where(m_prev > jnp.float32(_NEG_INF * 0.5), jnp.exp(m_prev - m_safe), jnp.float32(0.0))
            p_blk = jnp.where(logits > jnp.float32(_NEG_INF * 0.5), jnp.exp(logits - m_safe[..., None]), jnp.float32(0.0))
            l_new = l_prev * alpha + jnp.sum(p_blk, axis=-1)
            o_blk = jnp.einsum("bhqk,bkhd->bhqd", p_blk, v_blk)
            o_new = o_prev * alpha[..., None] + o_blk
            return (m_new, l_new, o_new)

        _, l_fin, o_fin = jax.lax.fori_loop(0, num_kv_blocks, _kv_step, (m_init, l_init, o_init))
        out_blk = jnp.where(
            l_fin[..., None] > 0.0,
            o_fin / jnp.maximum(l_fin[..., None], jnp.float32(1e-30)),
            jnp.float32(0.0),
        )
        return jnp.transpose(out_blk, (0, 2, 1, 3))  # [B, bq, H_q, D]

    out_blocks = jax.lax.map(_run_q_block, jnp.arange(num_q_blocks, dtype=jnp.int32))
    # [num_q_blocks, B, bq, H_q, D] -> [B, num_q_blocks * bq, H_q, D]
    out = jnp.transpose(out_blocks, (1, 0, 2, 3, 4)).reshape(b, num_q_blocks * bq, h_q, d)
    return out[:, :t_q, :, :].astype(out_dtype)


# ---------------------------------------------------------------------------
# 4. Optional Triton Kernel Source Generators (CUDA / ROCm runtime compilation)
# ---------------------------------------------------------------------------

def emit_triton_fp8_matmul_src(
    *,
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 64,
    block_scale: int = 128,
) -> str:
    """Emit a ready-to-JIT Triton FP8 E4M3 block-scaled matmul kernel source string."""
    return f'''import triton
import triton.language as tl


@triton.jit
def trill_fp8_block_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    a_scale_ptr, b_scale_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    stride_as_m, stride_as_k,
    stride_bs_n, stride_bs_k,
    BLOCK_M: tl.constexpr = {int(block_m)},
    BLOCK_N: tl.constexpr = {int(block_n)},
    BLOCK_K: tl.constexpr = {int(block_k)},
    BLOCK_SCALE: tl.constexpr = {int(block_scale)},
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
                    mask=(offs_m[:, None] < M) & (k_idx[None, :] < K), other=0.0)
        b = tl.load(b_ptr + offs_n[:, None] * stride_bn + k_idx[None, :] * stride_bk,
                    mask=(offs_n[:, None] < N) & (k_idx[None, :] < K), other=0.0)
        ks = k0 // BLOCK_SCALE
        a_s = tl.load(a_scale_ptr + (offs_m // BLOCK_SCALE) * stride_as_m + ks * stride_as_k,
                      mask=offs_m < M, other=1.0)
        b_s = tl.load(b_scale_ptr + (offs_n // BLOCK_SCALE) * stride_bs_n + ks * stride_bs_k,
                      mask=offs_n < N, other=1.0)
        acc += tl.dot(a, tl.trans(b)) * (a_s[:, None] * b_s[None, :])
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
             acc.to(tl.bfloat16),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
'''


def emit_triton_flash_attn_src(
    *,
    block_m: int = 64,
    block_n: int = 64,
    head_dim: int = 128,
    is_causal: bool = True,
) -> str:
    """Emit a ready-to-JIT Triton FlashAttention-2/3 online-softmax kernel source string."""
    causal_flag = "True" if is_causal else "False"
    return f'''import triton
import triton.language as tl


@triton.jit
def trill_flash_attn_fwd_kernel(
    Q, K, V, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    T_Q, T_KV, sm_scale,
    H_Q: tl.constexpr,
    N_REP: tl.constexpr,
    BLOCK_M: tl.constexpr = {int(block_m)},
    BLOCK_N: tl.constexpr = {int(block_n)},
    HEAD_DIM: tl.constexpr = {int(head_dim)},
    IS_CAUSAL: tl.constexpr = {causal_flag},
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H_Q
    off_h = off_hz % H_Q
    off_kvh = off_h // N_REP
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk,
                mask=offs_m[:, None] < T_Q, other=0.0)
    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    q_off = T_KV - T_Q
    for start_n in range(0, T_KV, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + off_z * stride_kz + off_kvh * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk,
                    mask=offs_n[:, None] < T_KV, other=0.0)
        v = tl.load(V + off_z * stride_vz + off_kvh * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk,
                    mask=offs_n[:, None] < T_KV, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        mask = offs_n[None, :] < T_KV
        if IS_CAUSAL:
            mask = mask & (offs_n[None, :] <= (offs_m[:, None] + q_off))
        qk = tl.where(mask, qk, -1.0e30)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_ij > -1.0e15, m_ij, 0.0)
        alpha = tl.where(m_i > -1.0e15, tl.exp(m_i - m_safe), 0.0)
        p = tl.where(qk > -1.0e15, tl.exp(qk - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij
    acc = acc / tl.maximum(l_i[:, None], 1.0e-30)
    tl.store(Out + off_z * stride_oz + off_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok,
             acc.to(Out.dtype.element_ty),
             mask=offs_m[:, None] < T_Q)
'''


__all__ = [
    "FP8_E4M3_MAX",
    "W4A16MarlinWeight",
    "emit_triton_flash_attn_src",
    "emit_triton_fp8_matmul_src",
    "fp8_e4m3_dequantize",
    "fp8_e4m3_matmul",
    "fp8_e4m3_quantize",
    "has_triton",
    "tiled_flash_sdpa",
    "w4a16_marlin_pack",
    "w4a16_marlin_unpack",
    "w4a16_matmul",
]
