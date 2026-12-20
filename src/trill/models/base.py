"""Shared PyTree contracts, model interface, and exact math primitives for TrillEngine.

All math helpers follow the exact equations (and FP32 accumulation semantics) of the
official reference implementations under ``docs/research/configs/_src/``.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Linear dispatch helper (plain Array OR trill.kernels.quant_matmul.QuantizedLinear)
# ---------------------------------------------------------------------------

def linear(
    x: jax.Array,
    w: Any,
    *,
    mode: Literal["auto", "pallas", "jax"] = "auto",
    prefer_int8_mxu: bool = False,
) -> jax.Array:
    """Compute ``x @ W.T`` for either a plain ``[N, K]`` array or a ``QuantizedLinear``."""
    if hasattr(w, "scheme") and hasattr(w, "weight"):
        from trill.kernels.quant_matmul import quant_matmul

        return quant_matmul(x, w, mode=mode, prefer_int8_mxu=prefer_int8_mxu)
    # Plain [out_features, in_features] weight (FP32/BF16 tiny configs or unquantized dense)
    return jnp.matmul(x.astype(w.dtype), w.T).astype(x.dtype)


def resolve_kernel_mode(mode: Literal["auto", "pallas", "jax"] = "auto") -> Literal["auto", "pallas", "jax"]:
    """Resolve kernel dispatch mode; keep ``auto`` so kernels select the fastest verified TPU path."""
    if mode == "pallas":
        return "pallas" if jax.default_backend() == "tpu" else "jax"
    if mode == "auto":
        return "auto" if jax.default_backend() == "tpu" else "jax"
    return "jax"


def embed_lookup(token_ids: jax.Array, embed_w: Any, *, dtype: Optional[jnp.dtype] = None) -> jax.Array:
    """Gather token embeddings from either a plain ``[V, D]`` array or a ``QuantizedLinear``.

    Gathering ONLY the requested rows keeps quantized embeddings (e.g., Muse Glimmer
    30B INT4/NVFP4: 0.67 GiB vs 2.69 GiB BF16) resident in HBM without full dequantization!
    """
    if not (hasattr(embed_w, "scheme") and hasattr(embed_w, "weight")):
        out = embed_w[token_ids]
        return out.astype(dtype) if dtype is not None else out

    scheme = embed_w.scheme
    target_dtype = dtype or jnp.bfloat16
    if scheme == "bf16":
        return embed_w.weight[token_ids].astype(target_dtype)
    if scheme == "int8_row":
        rows = embed_w.weight[token_ids].astype(jnp.float32)
        sc = embed_w.scale[token_ids].astype(jnp.float32)[..., None]
        return (rows * sc).astype(target_dtype)
    if scheme == "muse_int4_g256":
        g = int(embed_w.group_size or 256)
        packed = embed_w.weight[token_ids]
        lo = (packed & jnp.uint8(0x0F)).astype(jnp.float32)
        hi = ((packed >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.float32)
        q = jnp.stack([lo, hi], axis=-1).reshape(*token_ids.shape, embed_w.in_features // g, g)
        sc = embed_w.scale[token_ids].astype(jnp.float32)[..., None]
        off = embed_w.offset[token_ids].astype(jnp.float32)[..., None]
        return ((q + off) * sc).reshape(*token_ids.shape, embed_w.in_features).astype(target_dtype)
    if scheme == "nvfp4_g16":
        from trill.kernels.quant_matmul import _e2m1_lut

        g = int(embed_w.group_size or 16)
        packed = embed_w.weight[token_ids]
        lo = (packed & jnp.uint8(0x0F)).astype(jnp.int32)
        hi = ((packed >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.int32)
        codes = jnp.stack([lo, hi], axis=-1).reshape(*token_ids.shape, embed_w.in_features // g, g)
        vals = _e2m1_lut(jnp.float32)[codes]
        sc = embed_w.scale[token_ids].astype(jnp.float32)[..., None]
        gsc = jnp.float32(1.0) if embed_w.global_scale is None else embed_w.global_scale.astype(jnp.float32).reshape(())
        return (vals * (sc * gsc)).reshape(*token_ids.shape, embed_w.in_features).astype(target_dtype)
    if scheme == "mxfp4_g32":
        from trill.kernels.quant_matmul import _decode_e8m0_to_f32, _e2m1_lut

        g = int(embed_w.group_size or 32)
        packed = embed_w.weight[token_ids]
        lo = (packed & jnp.uint8(0x0F)).astype(jnp.int32)
        hi = ((packed >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.int32)
        codes = jnp.stack([lo, hi], axis=-1).reshape(*token_ids.shape, embed_w.in_features // g, g)
        vals = _e2m1_lut(jnp.float32)[codes]
        sc = _decode_e8m0_to_f32(embed_w.scale[token_ids])[..., None]
        return (vals * sc).reshape(*token_ids.shape, embed_w.in_features).astype(target_dtype)
    if scheme == "fp8_b128":
        bs = int(embed_w.group_size or 128)
        rows = embed_w.weight[token_ids].astype(jnp.float32)
        sc_rows = embed_w.scale[token_ids // bs].astype(jnp.float32)
        sc = jnp.repeat(sc_rows, bs, axis=-1)[..., : embed_w.in_features]
        return (rows * sc).astype(target_dtype)
    # Fallback for K-packed schemes (w4_g128 / w2_g128)
    return embed_w.dequantize(dtype=target_dtype)[token_ids]


def linear_fp32(
    x: jax.Array,
    w: Any,
    *,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> jax.Array:
    """Compute ``x @ W.T`` strictly in FP32 (e.g., routers, Mistral 5 lm_head)."""
    if hasattr(w, "scheme") and hasattr(w, "weight"):
        from trill.kernels.quant_matmul import quant_matmul

        return quant_matmul(x, w, mode=mode).astype(jnp.float32)
    return jnp.matmul(x.astype(jnp.float32), w.astype(jnp.float32).T)


# ---------------------------------------------------------------------------
# Shared PyTree Contracts (docs/ARCHITECTURE.md §2.2)
# ---------------------------------------------------------------------------

@jax.tree_util.register_pytree_node_class
@dataclass
class WindowBatch:
    """Row-tagged flat window batch supporting mixed prefill, decode, and spec verify."""

    token_ids: jax.Array                              # i32[T_pad]
    positions: jax.Array                              # i32[T_pad] or i32[3, T_pad] (Qwen4 M-RoPE)
    seq_ids: jax.Array                                # i32[T_pad], -1 for padding rows
    cu_q_lens: jax.Array                              # i32[B_max + 1]
    kv_lens: jax.Array                                # i32[B_max], total KV len AFTER appending segment
    block_tables: jax.Array                           # i32[B_max, MAX_PAGES]
    distribution: jax.Array                           # i32[3], [decode_end, prefill_end, mixed_end]
    ple_embeddings: Optional[jax.Array] = None        # bf16[T_pad, ple_embed_dim] (Qwen4 host-gathered)
    spec_num_draft: int = 0                           # static: 0 normal, K spec verify
    cached_sparse_indices: Optional[jax.Array] = None # i32[N_sparse_layers, T_pad, TOP_K]

    def tree_flatten(self):
        children = (
            self.token_ids,
            self.positions,
            self.seq_ids,
            self.cu_q_lens,
            self.kv_lens,
            self.block_tables,
            self.distribution,
            self.ple_embeddings,
            self.cached_sparse_indices,
        )
        aux = (self.spec_num_draft,)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        (
            token_ids,
            positions,
            seq_ids,
            cu_q_lens,
            kv_lens,
            block_tables,
            distribution,
            ple_embeddings,
            cached_sparse_indices,
        ) = children
        (spec_num_draft,) = aux
        return cls(
            token_ids=token_ids,
            positions=positions,
            seq_ids=seq_ids,
            cu_q_lens=cu_q_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
            distribution=distribution,
            ple_embeddings=ple_embeddings,
            spec_num_draft=spec_num_draft,
            cached_sparse_indices=cached_sparse_indices,
        )


@jax.tree_util.register_pytree_node_class
@dataclass
class HybridCacheState:
    """Unified mutable cache PyTree (donated in-place via ``donate_argnums``)."""

    kv_pages: jax.Array                               # [num_attn_layers, num_pages, page_size, ...]
    kv_scales: Optional[jax.Array] = None             # per-group/per-page scales for quant KV
    indexer_k_pages: Optional[jax.Array] = None       # compressed (Qwen4) or token-level (Mistral5) indexer K
    ssm_states: Optional[jax.Array] = None            # [num_rec_layers, B_max, H, d_k, d_v] FP32
    conv_states: Optional[jax.Array] = None           # [num_rec_layers, B_max, C_conv, K_conv - 1]
    swa_pos: Optional[jax.Array] = None               # i32[B_max], circular ring cursor for SWA layers
    # Optional auxiliary state for exact incremental decode parity:
    indexer_tail: Optional[jax.Array] = None          # Qwen4 compress-4 tail: [L_attn, B_max, G, idx_d + 2*rope_d]
    ple_conv_states: Optional[jax.Array] = None       # Qwen4 PLE dilated conv: [L_ple, B_max, hc*D, (K-1)*dil]
    indexer_k_scales: Optional[jax.Array] = None      # optional scales for FP8 indexer K cache

    def tree_flatten(self):
        return (
            self.kv_pages,
            self.kv_scales,
            self.indexer_k_pages,
            self.ssm_states,
            self.conv_states,
            self.swa_pos,
            self.indexer_tail,
            self.ple_conv_states,
            self.indexer_k_scales,
        ), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass
class TieredExpertSlots:
    """Static HBM hot-expert slot pool + logical-to-slot map for spilled MoE models."""

    slot_weights: Any                                 # jax.Array [L_moe, S_hot, ...] or tuple of arrays
    slot_scales: Any = None                           # matching scales or None
    slot_map: Optional[jax.Array] = None              # i32[L_moe, E_total], -1 if host-only

    def tree_flatten(self):
        return (self.slot_weights, self.slot_scales, self.slot_map), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass
class ForwardOutput:
    """Outputs returned by ``TrillModel.forward_window``."""

    logits: jax.Array                                 # f32[T_pad, V] (or sliced sample rows)
    hidden_states: jax.Array                          # [T_pad, D] or [len(target_layer_ids), T_pad, D]
    cache_state: HybridCacheState
    candidate_ssm_states: Optional[jax.Array] = None  # [K+1, L_rec, B_max, H, d_k, d_v] for MTP rollback
    sparse_indices: Optional[jax.Array] = None        # [L_sparse, T_pad, TOP_K] for index sharing
    routed_expert_ids: Optional[jax.Array] = None     # [L_moe, T_pad, TOP_K] for Maya HeatTable

    def tree_flatten(self):
        return (
            self.logits,
            self.hidden_states,
            self.cache_state,
            self.candidate_ssm_states,
            self.sparse_indices,
            self.routed_expert_ids,
        ), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata describing a TrillEngine target model architecture."""

    arch: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_attn_layers: int
    num_recurrent_layers: int
    num_moe_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    max_model_len: int
    page_size: int = 32
    draft_method: Literal["none", "mtp", "dflash2"] = "none"
    draft_block_size: int = 0
    draft_depth: int = 0
    target_layer_ids: Tuple[int, ...] = ()
    uses_ple: bool = False
    ple_embed_dim: int = 0
    uses_tiered_experts: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 0
    has_mrope: bool = False
    sliding_window: Optional[int] = None
    eos_token_ids: Tuple[int, ...] = ()
    bos_token_id: int = 0
    pad_token_id: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class TrillModel(abc.ABC):
    """Abstract interface implemented by Muse Glimmer 1.5, Qwen4-35B-A3B, and Mistral 5 Nano."""

    spec: ModelSpec

    @abc.abstractmethod
    def init_cache(
        self,
        max_num_seqs: int,
        num_pages: int,
        page_size: int = 32,
        dtype: jnp.dtype = jnp.bfloat16,
    ) -> HybridCacheState:
        """Allocate a zeroed ``HybridCacheState`` sized for static bucket execution."""

    @abc.abstractmethod
    def forward_window(
        self,
        params: Any,
        batch: WindowBatch,
        cache_state: HybridCacheState,
        *,
        tiered_slots: Optional[TieredExpertSlots] = None,
        return_all_logits: bool = True,
        capture_target_hidden: bool = False,
    ) -> ForwardOutput:
        """Run one row-tagged window forward pass and return updated cache + logits."""

    @abc.abstractmethod
    def draft_step(
        self,
        params: Any,
        hidden_states: jax.Array,
        input_ids: jax.Array,
        positions: jax.Array,
        cache_state: Optional[HybridCacheState] = None,
        **kwargs: Any,
    ) -> Tuple[jax.Array, Optional[HybridCacheState]]:
        """Run one draft step (DFlash-2 parallel block or MTP autoregressive step)."""

    @classmethod
    @abc.abstractmethod
    def create_tiny_config_and_weights(
        cls,
        seed: int = 0,
        **overrides: Any,
    ) -> Tuple[Any, Any]:
        """Construct a tiny synthetic config and deterministic weights for fast CPU/TPU verification."""


# ---------------------------------------------------------------------------
# Exact Math Primitives
# ---------------------------------------------------------------------------

def silu(x: jax.Array) -> jax.Array:
    """Exact SiLU / Swish activation."""
    return jax.nn.silu(x)


def clamped_relu2(x: jax.Array, clamp_scale: float = 16.0) -> jax.Array:
    """Mistral 5 tanh-clamped squared ReLU: ``relu(s * tanh(x.f32 / s)).to(x.dtype) ** 2``."""
    orig_dtype = x.dtype
    clamped = (clamp_scale * jnp.tanh(x.astype(jnp.float32) / clamp_scale)).astype(orig_dtype)
    r = jnp.maximum(clamped, jnp.array(0, dtype=orig_dtype))
    return r * r


def weightless_rms_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    """RMSNorm without affine scale, using ``pow(mean(x^2) + eps, -0.5)`` (Muse Glimmer)."""
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    mean_sq = jnp.mean(xf * xf, axis=-1, keepdims=True) + eps
    out = xf * jnp.power(mean_sq, -0.5)
    return out.astype(orig_dtype)


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Standard (non-centered) RMSNorm: ``x * rsqrt(mean(x^2) + eps) * weight``."""
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    normed = xf * jax.lax.rsqrt(var + eps)
    return (normed * weight.astype(jnp.float32)).astype(orig_dtype)


def centered_rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Zero-centered RMSNorm: ``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` (Muse/Qwen4)."""
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    normed = xf * jax.lax.rsqrt(var + eps)
    out = normed * (1.0 + weight.astype(jnp.float32))
    return out.astype(orig_dtype)


def group_rms_norm(
    x: jax.Array,
    weight: jax.Array,
    group_size: int,
    eps: float = 1e-6,
    *,
    centered: bool = True,
) -> jax.Array:
    """Group-wise RMSNorm along the trailing dimension.

    Matches ``Qwen4MoeTextRMSNorm(hidden_size, group_size, eps)`` when ``centered=True``.
    """
    orig_dtype = x.dtype
    last_dim = x.shape[-1]
    if last_dim % group_size != 0:
        raise ValueError(f"Last dim ({last_dim}) must be divisible by group_size ({group_size}).")
    num_groups = last_dim // group_size
    xf = x.astype(jnp.float32).reshape(*x.shape[:-1], num_groups, group_size)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    normed = (xf * jax.lax.rsqrt(var + eps)).reshape(x.shape)
    scale = (1.0 + weight.astype(jnp.float32)) if centered else weight.astype(jnp.float32)
    return (normed * scale).astype(orig_dtype)


def rms_norm_gated(
    x: jax.Array,
    gate: jax.Array,
    weight: jax.Array,
    eps: float = 1e-6,
    *,
    activation: Literal["sigmoid", "silu"] = "sigmoid",
    norm_before_gate: bool = True,
    group_size: Optional[int] = None,
) -> jax.Array:
    """Gated RMSNorm covering both Qwen4 GDN and Mistral 5 GDP.

    - Qwen4 GDN: ``norm_before_gate=True, activation="sigmoid", group_size=None``
      -> ``(weight * rms(x)) * sigmoid(gate)``
    - Mistral 5 GDP: ``norm_before_gate=False, activation="silu", group_size=head_v_dim``
      -> ``group_rms(x * silu(gate), group_size) * weight``
    """
    orig_dtype = x.dtype
    act_fn = jax.nn.sigmoid if activation == "sigmoid" else jax.nn.silu
    g = act_fn(gate.astype(jnp.float32))

    if norm_before_gate:
        xf = x.astype(jnp.float32)
        if group_size is not None:
            num_groups = xf.shape[-1] // group_size
            xg = xf.reshape(*xf.shape[:-1], num_groups, group_size)
            var = jnp.mean(xg * xg, axis=-1, keepdims=True)
            normed = (xg * jax.lax.rsqrt(var + eps)).reshape(xf.shape)
        else:
            var = jnp.mean(xf * xf, axis=-1, keepdims=True)
            normed = xf * jax.lax.rsqrt(var + eps)
        # Match Qwen4MoeTextRMSNormGated: weight * normed.to(input_dtype) then * act(gate.f32)
        out = weight.astype(jnp.float32) * normed.astype(orig_dtype).astype(jnp.float32)
        out = out * g
        return out.astype(orig_dtype)

    # norm_before_gate=False (Mistral 5 GDP o_norm)
    xf = x.astype(jnp.float32) * g
    if group_size is not None:
        num_groups = xf.shape[-1] // group_size
        xg = xf.reshape(*xf.shape[:-1], num_groups, group_size)
        var = jnp.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * jax.lax.rsqrt(var + eps)).reshape(xf.shape)
    else:
        var = jnp.mean(xf * xf, axis=-1, keepdims=True)
        normed = xf * jax.lax.rsqrt(var + eps)
    return (normed * weight.astype(jnp.float32)).astype(orig_dtype)


def layer_norm(
    x: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
    eps: float = 1e-6,
) -> jax.Array:
    """Standard LayerNorm with affine weight and bias (used by Mistral 5 DSA indexer)."""
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    diff = xf - mean
    var = jnp.mean(diff * diff, axis=-1, keepdims=True)
    normed = diff * jax.lax.rsqrt(var + eps)
    out = normed * weight.astype(jnp.float32) + bias.astype(jnp.float32)
    return out.astype(orig_dtype)


def l2_norm(x: jax.Array, axis: int = -1, eps: float = 1e-6) -> jax.Array:
    """L2 normalization matching FLA / Qwen4: ``x * rsqrt(sum(x^2) + eps)``."""
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=axis, keepdims=True) + eps)


def rotate_half(x: jax.Array) -> jax.Array:
    """Rotate the second half of the trailing dimension into the negated first half."""
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def compute_rope_cos_sin(
    positions: jax.Array,
    dim: int,
    rope_theta: float = 500_000.0,
    dtype: jnp.dtype = jnp.float32,
) -> Tuple[jax.Array, jax.Array]:
    """Compute HF-compatible ``(cos, sin)`` tables of shape ``(*positions.shape, dim)``."""
    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[..., None] * inv_freq
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)


def apply_rope(
    q: jax.Array,
    k: Optional[jax.Array],
    cos: jax.Array,
    sin: jax.Array,
    *,
    head_axis: int = -2,
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """Apply standard half-split RoPE (or partial RoPE when ``cos.shape[-1] < head_dim``).

    Args:
        q: ``[..., H, D]`` (when ``head_axis=-2``) or ``[B, H, T, D]`` (when ``head_axis=1``).
        k: optional matching key tensor (or ``None`` to rotate ``q`` only).
        cos, sin: shape matching ``q`` without the head axis, trailing dim ``rotary_dim``.
    """
    cos_b = jnp.expand_dims(cos, axis=head_axis).astype(q.dtype)
    sin_b = jnp.expand_dims(sin, axis=head_axis).astype(q.dtype)
    rotary_dim = cos_b.shape[-1]

    def _rot(t: jax.Array) -> jax.Array:
        if rotary_dim == t.shape[-1]:
            return (t * cos_b) + (rotate_half(t) * sin_b)
        t_rope, t_nope = t[..., :rotary_dim], t[..., rotary_dim:]
        t_rope = (t_rope * cos_b) + (rotate_half(t_rope) * sin_b)
        return jnp.concatenate([t_rope, t_nope], axis=-1)

    q_out = _rot(q)
    k_out = _rot(k) if k is not None else None
    return q_out, k_out


def compute_interleaved_mrope_cos_sin(
    positions: jax.Array,
    head_dim: int = 256,
    rope_theta: float = 10_000_000.0,
    partial_rotary_factor: float = 0.25,
    mrope_section: Sequence[int] = (11, 11, 10),
    dtype: jnp.dtype = jnp.float32,
) -> Tuple[jax.Array, jax.Array]:
    """Compute Qwen4 interleaved M-RoPE ``(cos, sin)`` matching ``Qwen4MoeTextRotaryEmbedding``.

    Args:
        positions: ``[...]`` (broadcast to ``(3, ...)``) or ``[3, ...]`` (T, H, W grids).
        head_dim: full attention head dimension (256 in Qwen4).
        rope_theta: RoPE base (1e7 in Qwen4).
        partial_rotary_factor: fraction of head_dim rotated (0.25 -> 64 dims in Qwen4).
        mrope_section: ``(T, H, W)`` pair counts summing to ``rotary_dim // 2``.
    """
    rotary_dim = int(head_dim * partial_rotary_factor)
    half_dim = rotary_dim // 2
    if positions.ndim >= 2 and positions.shape[0] == 3:
        pos_3 = positions
    elif positions.ndim >= 2 and positions.shape[0] == 4:
        pos_3 = positions[1:]
    else:
        pos_3 = jnp.broadcast_to(positions[None, ...], (3, *positions.shape))

    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, rotary_dim, 2, dtype=jnp.float32) / rotary_dim))
    freqs = pos_3.astype(jnp.float32)[..., None] * inv_freq  # [3, ..., half_dim]
    cos_raw = jnp.cos(freqs)
    sin_raw = jnp.sin(freqs)

    def _recompose(freq: jax.Array) -> jax.Array:
        out = freq[0]
        # Match Qwen4MoeTextRotaryEmbedding.recomposition_frequencies exactly:
        # for dim, offset in ((1, 1), (2, 2)): idx = slice(offset, mrope_section[dim] * 3, 3)
        for dim, offset in ((1, 1), (2, 2)):
            length = min(int(mrope_section[dim]) * 3, half_dim)
            if offset < length:
                out = out.at[..., offset:length:3].set(freq[dim, ..., offset:length:3])
        return jnp.concatenate([out, out], axis=-1)

    return _recompose(cos_raw).astype(dtype), _recompose(sin_raw).astype(dtype)


def apply_interleaved_mrope(
    q: jax.Array,
    k: Optional[jax.Array],
    positions: jax.Array,
    *,
    rope_theta: float = 10_000_000.0,
    partial_rotary_factor: float = 0.25,
    mrope_section: Sequence[int] = (11, 11, 10),
    head_axis: int = -2,
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """Apply Qwen4 partial interleaved M-RoPE on the first ``rotary_dim`` dims."""
    head_dim = q.shape[-1]
    cos, sin = compute_interleaved_mrope_cos_sin(
        positions,
        head_dim=head_dim,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rotary_factor,
        mrope_section=mrope_section,
        dtype=q.dtype,
    )
    return apply_rope(q, k, cos, sin, head_axis=head_axis)


# ---------------------------------------------------------------------------
# Causal Depthwise Conv1d + Ring State Helpers (GDN / GDP / PLE)
# ---------------------------------------------------------------------------

def causal_depthwise_conv1d_window(
    x: jax.Array,
    weight: jax.Array,
    conv_state: jax.Array,
    seq_ids: jax.Array,
    cu_q_lens: jax.Array,
    *,
    dilation: int = 1,
    activation: Optional[Literal["silu"]] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Exact causal depthwise Conv1d over a row-tagged ``WindowBatch``.

    Supports arbitrary mixes of prefill, chunked prefill, multi-step decode,
    and padding rows (``seq_id == -1``) with strict state continuity per sequence.

    Args:
        x: ``[T_pad, C]`` incoming activations.
        weight: ``[C, K]`` depthwise convolution weights (ordered oldest -> newest).
        conv_state: ``[B_max, C, state_len]`` where ``state_len = (K - 1) * dilation``.
        seq_ids: ``i32[T_pad]``, sequence slot for each row (``-1`` for padding).
        cu_q_lens: ``i32[B_max + 1]``, cumulative query offsets per sequence.
        dilation: conv dilation (``1`` for GDN/GDP, ``ngram_size=3`` for Qwen4 PLE).
        activation: optional ``"silu"``.

    Returns:
        ``(out [T_pad, C], new_conv_state [B_max, C, state_len])``.
    """
    orig_dtype = x.dtype
    t_pad, channels = x.shape
    b_max = conv_state.shape[0]
    k = weight.shape[-1]
    state_len = (k - 1) * dilation
    w_f32 = weight.astype(jnp.float32)  # [C, K]
    x_f32 = x.astype(jnp.float32)
    cs_f32 = conv_state.astype(jnp.float32)

    # Row position within its own sequence segment inside the current window:
    # For padding rows (seq_id == -1), clamp index to 0 and zero output later.
    safe_seq = jnp.clip(seq_ids, 0, b_max - 1)
    row_idx = jnp.arange(t_pad, dtype=jnp.int32)
    seg_start = cu_q_lens[safe_seq]
    local_pos = row_idx - seg_start  # 0, 1, ..., q_len - 1 within each seq

    # Compute dilated causal taps j = 0 .. K-1 (j=K-1 is current token, j=0 oldest)
    out = jnp.zeros((t_pad, channels), dtype=jnp.float32)
    for j in range(k):
        offset = (k - 1 - j) * dilation
        src_local = local_pos - offset
        # From current window when src_local >= 0, else from conv_state[state_len + src_local]
        in_window_idx = jnp.clip(seg_start + src_local, 0, t_pad - 1)
        state_idx = jnp.clip(state_len + src_local, 0, max(state_len - 1, 0))
        tap_win = x_f32[in_window_idx]
        tap_state = cs_f32[safe_seq, :, state_idx] if state_len > 0 else jnp.zeros_like(tap_win)
        tap = jnp.where((src_local >= 0)[:, None], tap_win, tap_state)
        out = out + tap * w_f32[:, j][None, :]

    if activation == "silu":
        out = jax.nn.silu(out)
    valid = (seq_ids >= 0)[:, None]
    out = jnp.where(valid, out, 0.0).astype(orig_dtype)

    # Update conv_state for each sequence b in 0..B_max-1 cleanly in one vectorized pass:
    if state_len == 0:
        return out, conv_state

    def _update_seq(b: jax.Array) -> jax.Array:
        start = cu_q_lens[b]
        end = cu_q_lens[b + 1]
        q_len = end - start
        # New state slot r in 0..state_len-1 corresponds to offset (q_len - state_len + r) from start.
        r = jnp.arange(state_len, dtype=jnp.int32)
        src = q_len - state_len + r
        in_win = src >= 0
        win_idx = jnp.clip(start + src, 0, t_pad - 1)
        st_idx = jnp.clip(state_len + src, 0, state_len - 1)
        val_win = x_f32[win_idx].T  # [C, state_len]
        val_st = cs_f32[b][:, st_idx]  # [C, state_len]
        updated = jnp.where(in_win[None, :], val_win, val_st)
        return jnp.where(q_len > 0, updated, cs_f32[b])

    new_cs = jax.vmap(_update_seq)(jnp.arange(b_max, dtype=jnp.int32)).astype(conv_state.dtype)
    return out, new_cs


# ---------------------------------------------------------------------------
# Paged KV Write Helper (supports full, SWA ring, and sparse attention)
# ---------------------------------------------------------------------------

def get_1d_positions(positions: jax.Array) -> jax.Array:
    """Return 1D temporal token positions ``i32[T_pad]`` from either 1D or 3D M-RoPE positions."""
    if positions.ndim == 2:
        return positions[0]
    return positions


def write_kv_to_pages(
    kv_pages_layer: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_ids: jax.Array,
    positions: jax.Array,
    block_tables: jax.Array,
    *,
    sliding_window: Optional[int] = None,
) -> jax.Array:
    """Scatter incoming ``k, v`` ``[T_pad, H_kv, D]`` into ``kv_pages_layer [P, page_size, H_kv, 2*D]``.

    Padding rows (``seq_id < 0``) are ignored cleanly via masked scatter to a dummy index
    or ``jnp.where`` without mutating valid cache slots.
    """
    num_pages, page_size, h_kv, two_d = kv_pages_layer.shape
    head_dim = two_d // 2
    b_max = block_tables.shape[0]
    pos_1d = get_1d_positions(positions)
    valid = seq_ids >= 0

    safe_seq = jnp.clip(seq_ids, 0, b_max - 1)
    if sliding_window is not None:
        cache_pos = pos_1d % sliding_window
    else:
        cache_pos = pos_1d
    cache_pos = jnp.maximum(cache_pos, 0)

    logical_page = cache_pos // page_size
    page_off = cache_pos % page_size
    max_pages = block_tables.shape[1]
    safe_lp = jnp.clip(logical_page, 0, max_pages - 1)
    phys_page = block_tables[safe_seq, safe_lp]
    safe_pp = jnp.clip(phys_page, 0, num_pages - 1)

    kv_new = jnp.concatenate([k, v], axis=-1).astype(kv_pages_layer.dtype)  # [T_pad, H_kv, 2*D]
    # Keep existing value when a row is invalid (padding).
    existing = kv_pages_layer[safe_pp, page_off]
    kv_write = jnp.where(valid[:, None, None], kv_new, existing)
    # Scatter invalid rows to slot (0, 0) with existing value? Better: only write valid rows
    # by using a flattened sentinel index == total_slots (JAX drops out-of-bounds scatter safely).
    total_slots = num_pages * page_size
    flat_idx = jnp.where(valid, safe_pp * page_size + page_off, total_slots)
    flat_pages = kv_pages_layer.reshape(total_slots, h_kv, 2 * head_dim)
    flat_pages = flat_pages.at[flat_idx].set(kv_write, mode="drop")
    return flat_pages.reshape(num_pages, page_size, h_kv, 2 * head_dim)
