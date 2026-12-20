"""Resident Megablox/GMM MoE and Static-Shape Indirect-Slot Tiered MoE kernels.

Supports:
  - SwiGLU activation (`silu(gate) * up`) for Qwen4-35B-A3B (256E top-8)
  - ClampedReLU2 (`relu(16 * tanh(x / 16))^2`, non-gated) for Mistral 5 Nano (512E top-10)
  - Resident MoE (`fused_moe_resident`): Megablox / `jax.lax.ragged_dot` with tile=256
  - Tiered Indirect-Slot MoE (`tiered_moe_indirect`): static HBM pool `[S_hot, ...]`
    + `slot_map: i32[E_total]` (prefetched into 1 MiB SMEM on TPU via PrefetchScalarGridSpec!),
    Maya `miss_skip_w` threshold skipping, miss mask reporting, and ZERO XLA
    recompilation when `slot_map` changes!
"""
from __future__ import annotations

from typing import Literal, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _HAS_PALLAS_TPU = True
except Exception:  # pragma: no cover
    pl = None
    pltpu = None
    _HAS_PALLAS_TPU = False

try:
    from jax.experimental.pallas.ops.tpu import megablox as mblx

    _HAS_MEGABLOX = True
except Exception:  # pragma: no cover
    mblx = None
    _HAS_MEGABLOX = False


DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


class TieredMoEOutput(NamedTuple):
    """Structured output from `tiered_moe_indirect`."""

    output: jax.Array            # [T, K] weighted sum of HBM-hit (+ optional host fallback) experts
    miss_mask: jax.Array         # bool[T, top_k] True for non-skipped cache misses
    routed_expert_ids: jax.Array # i32[T, top_k] routed expert IDs for Host HeatTable tracking
    skipped_mask: jax.Array      # bool[T, top_k] True for misses dropped by miss_skip_w


def swiglu(gate: jax.Array, up: jax.Array) -> jax.Array:
    """Qwen4 SwiGLU activation: silu(gate) * up."""
    return (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(gate.dtype)


def clamped_relu2(x: jax.Array, clamp_scale: float = 16.0) -> jax.Array:
    """Mistral 5 non-gated tanh-clamped squared ReLU (exact match to m5l5_moe.py)."""
    scale = jnp.float32(clamp_scale)
    clamped = (scale * jnp.tanh(x.astype(jnp.float32) / scale)).astype(x.dtype)
    return jnp.square(jax.nn.relu(clamped))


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


def _apply_expert_ffn_single(
    x_k: jax.Array,
    w1_e: jax.Array,
    w2_e: jax.Array,
    *,
    activation: Literal["swiglu", "clamped_relu2"],
    clamp_scale: float,
) -> jax.Array:
    """Run one expert on one token row x_k [K] with w1_e [K, I_or_2I], w2_e [I, K]."""
    # Keep float16 off TPU MXU and use explicit 2D matmuls for Mosaic compatibility.
    x_in = x_k.astype(jnp.bfloat16) if x_k.dtype == jnp.float16 else x_k
    w1_in = w1_e.astype(jnp.bfloat16) if w1_e.dtype == jnp.float16 else w1_e
    w2_in = w2_e.astype(jnp.bfloat16) if w2_e.dtype == jnp.float16 else w2_e
    h = jnp.dot(x_in[None, :].astype(jnp.float32), w1_in.astype(jnp.float32), preferred_element_type=jnp.float32)[0]
    if activation == "swiglu":
        half = h.shape[-1] // 2
        h = (jax.nn.silu(h[:half]) * h[half:]).astype(x_in.dtype).astype(jnp.float32)
    elif activation == "clamped_relu2":
        sc = jnp.float32(clamp_scale)
        clamped = (sc * jnp.tanh(h / sc)).astype(x_in.dtype).astype(jnp.float32)
        h = jnp.square(jnp.maximum(0.0, clamped))
    else:
        raise ValueError(f"Unsupported MoE activation: {activation!r}")
    return jnp.dot(h[None, :], w2_in.astype(jnp.float32), preferred_element_type=jnp.float32)[0]


def topk_softmax_router(
    logits: jax.Array,
    top_k: int,
    *,
    norm_topk_prob: bool = True,
) -> Tuple[jax.Array, jax.Array]:
    """Qwen4 FP32 softmax top-k router."""
    probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    weights, ids = jax.lax.top_k(probs, top_k)
    if norm_topk_prob:
        denom = jnp.maximum(jnp.sum(weights, axis=-1, keepdims=True), jnp.float32(1e-20))
        weights = weights / denom
    return weights.astype(jnp.float32), ids.astype(jnp.int32)


def topk_sigmoid_bias_router(
    logits: jax.Array,
    bias: Optional[jax.Array],
    top_k: int,
    *,
    routed_scale: float = 3.16,
    bias_space: Literal["score", "logit"] = "score",
) -> Tuple[jax.Array, jax.Array]:
    """Mistral 5 sigmoid + load-balancing bias router (exact match to m5l5_moe.py)."""
    l_f32 = logits.astype(jnp.float32)
    scores = jax.nn.sigmoid(l_f32)
    if bias is not None:
        b_f32 = bias.astype(jnp.float32)
        keys = (scores + b_f32) if bias_space == "score" else (l_f32 + b_f32)
    else:
        keys = scores
    _, topk_ids = jax.lax.top_k(keys, top_k)
    topk_weights = jnp.take_along_axis(scores, topk_ids, axis=-1)
    denom = jnp.maximum(jnp.sum(topk_weights, axis=-1, keepdims=True), jnp.float32(1e-20))
    topk_weights = (topk_weights / denom) * jnp.float32(routed_scale)
    return topk_weights.astype(jnp.float32), topk_ids.astype(jnp.int32)


def _decode_e8m0_f32(e8m0_u8: jax.Array) -> jax.Array:
    u8 = e8m0_u8.astype(jnp.uint32)
    bits = u8 << jnp.uint32(23)
    normal = jax.lax.bitcast_convert_type(bits, jnp.float32)
    out = jnp.where(u8 == 0, jnp.float32(2.0**-127), normal)
    return jnp.where(u8 == 255, jnp.float32(jnp.nan), out)


def _dequant_mxfp4_nk_to_kn(w_u8_nk: jax.Array, s_u8_ng: jax.Array) -> jax.Array:
    """Dequantize packed MXFP4 [..., out, in//2] + E8M0 [..., out, in//32] -> [..., in, out] f32."""
    lut = jnp.asarray(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
        dtype=jnp.float32,
    )
    lo = (w_u8_nk & jnp.uint8(0x0F)).astype(jnp.int32)
    hi = ((w_u8_nk >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.int32)
    nibbles = jnp.stack([lo, hi], axis=-1).reshape(*w_u8_nk.shape[:-1], w_u8_nk.shape[-1] * 2)
    vals = lut[nibbles]  # [..., out, in]
    sc = _decode_e8m0_f32(s_u8_ng)  # [..., out, in // 32]
    out_dim = vals.shape[-2]
    in_dim = vals.shape[-1]
    deq_nk = (vals.reshape(*vals.shape[:-1], in_dim // 32, 32) * sc[..., None]).reshape(*vals.shape[:-2], out_dim, in_dim)
    return jnp.swapaxes(deq_nk, -1, -2)


def _dequant_expert_weights(
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: Optional[jax.Array],
    w2_scale: Optional[jax.Array],
    *,
    slot_scheme: Optional[str] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Optional per-expert/per-channel scale or MXFP4 E8M0 dequantization."""
    if slot_scheme == "mxfp4_g32":
        assert w1_scale is not None and w2_scale is not None
        return _dequant_mxfp4_nk_to_kn(w1, w1_scale), _dequant_mxfp4_nk_to_kn(w2, w2_scale)
    w1_out = w1.astype(jnp.float32)
    w2_out = w2.astype(jnp.float32)
    if w1_scale is not None:
        sc1 = w1_scale.astype(jnp.float32)
        while sc1.ndim < w1_out.ndim:
            sc1 = sc1[:, None, ...] if sc1.ndim == 2 else sc1[..., None]
        w1_out = w1_out * sc1
    if w2_scale is not None:
        sc2 = w2_scale.astype(jnp.float32)
        while sc2.ndim < w2_out.ndim:
            sc2 = sc2[:, None, ...] if sc2.ndim == 2 else sc2[..., None]
        w2_out = w2_out * sc2
    return w1_out, w2_out


def fused_moe_resident(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    *,
    w1_scale: Optional[jax.Array] = None,
    w2_scale: Optional[jax.Array] = None,
    activation: Literal["swiglu", "clamped_relu2"] = "swiglu",
    clamp_scale: float = 16.0,
    tile_size: int = 256,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> jax.Array:
    """Resident MoE via Megablox GMM (TPU) / `jax.lax.ragged_dot` (tile=256 aligned).

    Args:
      x:            [T, K] input activations
      topk_ids:     i32[T, top_k] expert assignments (< 0 treated as padding / weight 0)
      topk_weights: f32[T, top_k] routing weights
      w1:           [E, K, 2*I] (SwiGLU gate||up) or [E, K, I] (ClampedReLU2)
      w2:           [E, I, K] down projection
      w1_scale, w2_scale: optional broadcastable quantization scales
      activation:   "swiglu" (Qwen4) or "clamped_relu2" (Mistral 5)
      clamp_scale:  tanh clamp scale for ClampedReLU2 (default 16.0)
      tile_size:    Megablox / MXU tile size (256 for TPU v6e-1)
      mode:         "auto" | "pallas" | "jax"

    Returns:
      [T, K] output in x.dtype
    """
    out_dtype = x.dtype
    num_tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    num_experts = w1.shape[0]
    w1_f, w2_f = _dequant_expert_weights(w1, w2, w1_scale, w2_scale)

    flat_ids = topk_ids.reshape(-1)
    flat_weights = jnp.where(flat_ids >= 0, topk_weights.reshape(-1).astype(jnp.float32), jnp.float32(0.0))
    safe_ids = jnp.clip(flat_ids, 0, num_experts - 1)
    # Sort tokens by expert ID (invalid padded IDs push to expert num_experts and get size 0)
    sort_keys = jnp.where(flat_ids >= 0, safe_ids, jnp.int32(num_experts))
    order = jnp.argsort(sort_keys)
    sorted_ids = sort_keys[order]
    tok_indices = order // top_k
    x_sorted = x[tok_indices].astype(jnp.bfloat16)

    # Counts per expert [E] (ignoring sentinel num_experts)
    group_sizes = jnp.bincount(safe_ids, weights=(flat_ids >= 0).astype(jnp.int32), length=num_experts).astype(jnp.int32)

    is_tpu = jax.default_backend() == "tpu"
    use_megablox = (
        ((mode == "pallas") or (mode == "auto" and is_tpu))
        and _HAS_MEGABLOX
        and is_tpu
        and hidden % tile_size == 0
        and w1_f.shape[-1] % tile_size == 0
        and w2_f.shape[1] % tile_size == 0
        and w2_f.shape[-1] % tile_size == 0
    )

    if use_megablox:
        tm = min(128, max(8, ((x_sorted.shape[0] + 7) // 8) * 8))
        tiling = (tm, tile_size, tile_size)
        h = mblx.gmm(x_sorted, w1_f.astype(jnp.bfloat16), group_sizes, preferred_element_type=jnp.float32, tiling=tiling)
        if activation == "swiglu":
            half = h.shape[-1] // 2
            h = (jax.nn.silu(h[:, :half]) * h[:, half:]).astype(jnp.bfloat16)
        else:
            h = clamped_relu2(h.astype(x.dtype), clamp_scale=clamp_scale).astype(jnp.bfloat16)
        y_sorted = mblx.gmm(h, w2_f.astype(jnp.bfloat16), group_sizes, preferred_element_type=jnp.float32, tiling=tiling)
    else:
        # `jax.lax.ragged_dot` natively handles zero-sized groups & lowers to Mosaic GMM on TPU!
        h = jax.lax.ragged_dot(
            x_sorted.astype(jnp.float32),
            w1_f,
            group_sizes=group_sizes,
            preferred_element_type=jnp.float32,
        )
        if activation == "swiglu":
            half = h.shape[-1] // 2
            h = (jax.nn.silu(h[:, :half]) * h[:, half:]).astype(out_dtype).astype(jnp.float32)
        elif activation == "clamped_relu2":
            h = clamped_relu2(h.astype(out_dtype), clamp_scale=clamp_scale).astype(jnp.float32)
        else:
            raise ValueError(f"Unsupported MoE activation: {activation!r}")
        y_sorted = jax.lax.ragged_dot(
            h,
            w2_f,
            group_sizes=group_sizes,
            preferred_element_type=jnp.float32,
        )

    # Mask padded entries that landed after sum(group_sizes)
    valid_sorted = (sorted_ids < num_experts)
    y_sorted = jnp.where(valid_sorted[:, None], y_sorted.astype(jnp.float32), jnp.float32(0.0))

    # Unsort back to [T, top_k, K] and apply routing weights
    inv_order = jnp.argsort(order)
    y_flat = y_sorted[inv_order]
    y_weighted = y_flat * flat_weights[:, None]
    out = jnp.sum(y_weighted.reshape(num_tokens, top_k, hidden), axis=1)
    return out.astype(out_dtype)


def _tiered_moe_indirect_pallas_tpu(
    x: jax.Array,
    slot_ids: jax.Array,
    hit_mask: jax.Array,
    weights: jax.Array,
    slot_w1: jax.Array,
    slot_w2: jax.Array,
    *,
    activation: Literal["swiglu", "clamped_relu2"],
    clamp_scale: float,
    interpret: bool = False,
) -> jax.Array:
    """Pallas TPU indirect-slot MoE prefetching `slot_ids`, `hit_mask`, `weights` into 1 MiB SMEM!

    Uses `pltpu.PrefetchScalarGridSpec` so the `index_map` DMAs ONLY the active
    hot slot slices (`slot_w1[slots_smem[pair]]`, `slot_w2[slots_smem[pair]]`)
    directly into VMEM — ZERO gather materialization in HBM and ZERO XLA
    recompilation when `slot_map` updates!
    """
    num_tokens, hidden = x.shape
    top_k = slot_ids.shape[1]
    w1_out = slot_w1.shape[-1]
    inter_dim = slot_w2.shape[1]
    n_pairs = num_tokens * top_k
    flat_slots = slot_ids.reshape(n_pairs).astype(jnp.int32)
    flat_hits = hit_mask.reshape(n_pairs).astype(jnp.int32)
    flat_weights = weights.reshape(n_pairs).astype(jnp.float32)
    # Use [n_pairs, 1, hidden] so BlockSpec (1, 1, hidden) has bs1 == as1 == 1 and bs0 == as0 == hidden
    x_rep = jnp.repeat(x, top_k, axis=0).reshape(n_pairs, 1, hidden)

    def _kernel(slots_smem, hits_smem, weights_smem, x_ref, w1_ref, w2_ref, out_ref):
        pair = pl.program_id(0)
        hit = hits_smem[pair] != 0
        del slots_smem
        out_ref[0, 0] = jnp.zeros((hidden,), dtype=out_ref.dtype)

        @pl.when(hit)
        def _compute():
            xk = x_ref[0, 0].astype(jnp.float32)
            w1_e = w1_ref[0].astype(jnp.float32)
            w2_e = w2_ref[0].astype(jnp.float32)
            wt = weights_smem[pair].astype(jnp.float32)
            yk = _apply_expert_ffn_single(xk, w1_e, w2_e, activation=activation, clamp_scale=clamp_scale)
            out_ref[0, 0] = (yk * wt).astype(out_ref.dtype)

    y_flat = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((n_pairs, 1, hidden), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(n_pairs,),
            in_specs=[
                pl.BlockSpec((1, 1, hidden), lambda pair, slots_smem, hits_smem, w_smem: (pair, 0, 0)),
                pl.BlockSpec((1, hidden, w1_out), lambda pair, slots_smem, hits_smem, w_smem: (slots_smem[pair], 0, 0)),
                pl.BlockSpec((1, inter_dim, hidden), lambda pair, slots_smem, hits_smem, w_smem: (slots_smem[pair], 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, 1, hidden), lambda pair, slots_smem, hits_smem, w_smem: (pair, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(flat_slots, flat_hits, flat_weights, x_rep, slot_w1, slot_w2)
    return y_flat.reshape(num_tokens, top_k, hidden)


def tiered_moe_indirect(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    slot_w1: jax.Array,
    slot_w2: jax.Array,
    slot_map: jax.Array,
    *,
    slot_w1_scale: Optional[jax.Array] = None,
    slot_w2_scale: Optional[jax.Array] = None,
    slot_scheme: Optional[str] = None,
    activation: Literal["swiglu", "clamped_relu2"] = "swiglu",
    clamp_scale: float = 16.0,
    miss_skip_w: float = 0.0,
    host_miss_outputs: Optional[jax.Array] = None,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> TieredMoEOutput:
    """Static-shape indirect-slot Tiered MoE (Maya + Basalt adapted for TPU v6e-1).

    Takes a fixed HBM slot pool `slot_w1 [S_hot, ...], slot_w2 [S_hot, ...]` and
    `slot_map: i32[E_total]` (`-1` means expert resides only in pinned Host RAM).
    Updating `slot_map` or slot contents triggers ZERO XLA recompilation!

    Supports:
      - Exact hit computation directly from HBM pool via indirect indexing (SMEM prefetch on TPU)
      - Optional Maya `miss_skip_w` threshold: misses with `topk_weights < miss_skip_w`
        are marked in `skipped_mask` and excluded from `miss_mask`
      - Optional `host_miss_outputs [T, top_k, K]` injected on non-skipped misses
      - Full telemetry export (`miss_mask`, `routed_expert_ids`, `skipped_mask`)
    """
    out_dtype = x.dtype
    num_tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    s_hot = slot_w1.shape[0]
    e_total = slot_map.shape[0]

    w_f32 = topk_weights.astype(jnp.float32)
    valid_route = (topk_ids >= 0) & (topk_ids < e_total)
    safe_eids = jnp.clip(topk_ids, 0, e_total - 1)
    slot_ids = jnp.where(valid_route, slot_map[safe_eids], jnp.int32(-1))

    hit_mask = valid_route & (slot_ids >= 0) & (slot_ids < s_hot)
    raw_miss_mask = valid_route & (~hit_mask)
    if miss_skip_w > 0.0:
        skipped_mask = raw_miss_mask & (w_f32 < jnp.float32(miss_skip_w))
    else:
        skipped_mask = jnp.zeros_like(raw_miss_mask)
    miss_mask = raw_miss_mask & (~skipped_mask)

    safe_slots = jnp.clip(slot_ids, 0, s_hot - 1)
    is_tpu = jax.default_backend() == "tpu"
    use_pallas = ((mode == "pallas") or (mode == "auto" and is_tpu)) and _HAS_PALLAS_TPU
    if mode == "pallas" and not _HAS_PALLAS_TPU:
        raise RuntimeError("Pallas TPU backend is not available in this JAX environment")

    if slot_scheme == "mxfp4_g32" and not use_pallas:
        # Dequantize only the active hit slot per pair (avoids full pool f32 materialization!)
        assert slot_w1_scale is not None and slot_w2_scale is not None

        def _eval_pair_mxfp4(pair_idx):
            tok = pair_idx // top_k
            sl = safe_slots.reshape(-1)[pair_idx]
            is_hit = hit_mask.reshape(-1)[pair_idx]
            wt = w_f32.reshape(-1)[pair_idx]

            def _hit_fn(_):
                w1_e = _dequant_mxfp4_nk_to_kn(slot_w1[sl], slot_w1_scale[sl])
                w2_e = _dequant_mxfp4_nk_to_kn(slot_w2[sl], slot_w2_scale[sl])
                yk = _apply_expert_ffn_single(
                    x[tok], w1_e, w2_e, activation=activation, clamp_scale=clamp_scale
                )
                return yk * wt

            return jax.lax.cond(is_hit, _hit_fn, lambda _: jnp.zeros((hidden,), dtype=jnp.float32), None)

        contrib = jax.vmap(_eval_pair_mxfp4)(jnp.arange(num_tokens * top_k, dtype=jnp.int32)).reshape(
            num_tokens, top_k, hidden
        )
    else:
        # Keep unscaled pools in native dtype (e.g. BF16) for Pallas to halve HBM & VMEM footprint
        if use_pallas and slot_w1_scale is None and slot_w2_scale is None and slot_scheme is None:
            w1_pool, w2_pool = slot_w1, slot_w2
        else:
            w1_pool, w2_pool = _dequant_expert_weights(
                slot_w1, slot_w2, slot_w1_scale, slot_w2_scale, slot_scheme=slot_scheme
            )

        slot_bytes_x2 = (
            (w1_pool.shape[1] * w1_pool.shape[2] * jnp.dtype(w1_pool.dtype).itemsize)
            + (w2_pool.shape[1] * w2_pool.shape[2] * jnp.dtype(w2_pool.dtype).itemsize)
        ) * 2
        smem_ok = (num_tokens * top_k * 12) <= (512 * 1024)
        if use_pallas and slot_bytes_x2 <= 48 * 1024 * 1024 and smem_ok:
            contrib = _tiered_moe_indirect_pallas_tpu(
                x,
                safe_slots,
                hit_mask,
                w_f32,
                w1_pool,
                w2_pool,
                activation=activation,
                clamp_scale=clamp_scale,
                interpret=not is_tpu,
            )
        else:
            # Pure-JAX static-shape indirect compute: zero recompilation when slot_map changes!
            def _eval_pair(pair_idx):
                tok = pair_idx // top_k
                sl = safe_slots.reshape(-1)[pair_idx]
                is_hit = hit_mask.reshape(-1)[pair_idx]
                wt = w_f32.reshape(-1)[pair_idx]

                def _hit_fn(_):
                    yk = _apply_expert_ffn_single(
                        x[tok], w1_pool[sl], w2_pool[sl], activation=activation, clamp_scale=clamp_scale
                    )
                    return yk * wt

                return jax.lax.cond(is_hit, _hit_fn, lambda _: jnp.zeros((hidden,), dtype=jnp.float32), None)

            contrib = jax.vmap(_eval_pair)(jnp.arange(num_tokens * top_k, dtype=jnp.int32)).reshape(
                num_tokens, top_k, hidden
            )

    if host_miss_outputs is not None:
        host_contrib = host_miss_outputs.astype(jnp.float32) * w_f32[:, :, None]
        contrib = jnp.where(miss_mask[:, :, None], host_contrib, contrib)

    output = jnp.sum(contrib, axis=1).astype(out_dtype)
    return TieredMoEOutput(
        output=output,
        miss_mask=miss_mask,
        routed_expert_ids=topk_ids.astype(jnp.int32),
        skipped_mask=skipped_mask,
    )
