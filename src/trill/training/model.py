"""Trainable JAX Transformer + MoE + MTP Language Model for TrillEngine.

Features:
  - RoPE with reset ``position_ids`` for packed multi-document sequences
  - Exact block-diagonal causal mask via ``doc_ids`` (zero cross-doc attention leakage!)
  - RMSNorm, SwiGLU MLP, GQA/MHA
  - Optional MoE layers with auxiliary-loss-free load balancing (bias-update router!)
  - Optional Multi-Token Prediction (MTP) auxiliary heads
  - Activation checkpointing (``jax.checkpoint``) per layer
  - Pure ``jax.Array`` PyTree parameters (TPU v6e-1 XLA safe)
  - Bridge helpers to/from TrillEngine / HF configs & SafeTensors dicts
"""
from __future__ import annotations

import functools
import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Literal, Optional, Tuple

import jax
import jax.numpy as jnp


@dataclass
class TrainableLMConfig:
    """Architecture configuration for ``TrainableLM``."""

    vocab_size: int = 1024
    hidden_size: int = 128
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    intermediate_size: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    tie_word_embeddings: bool = True
    # MoE options
    use_moe: bool = False
    num_experts: int = 4
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 128
    moe_aux_loss_coef: float = 0.01
    moe_use_aux_free_balancing: bool = True
    moe_bias_update_rate: float = 0.001
    # Multi-Token Prediction (MTP) auxiliary heads
    num_mtp_heads: int = 0
    mtp_loss_coef: float = 0.1
    # Remat & dtype
    remat_policy: Literal["none", "full", "dots_with_no_batch_dims", "nothing_saveable"] = "full"
    dtype: Literal["float32", "bfloat16"] = "float32"

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by num_key_value_heads ({self.num_key_value_heads})"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def jax_dtype(self) -> jnp.dtype:
        return jnp.bfloat16 if self.dtype == "bfloat16" else jnp.float32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainableLMConfig":
        valid = {f.name for f in fields(cls)}
        kw = {k: v for k, v in data.items() if k in valid}
        return cls(**kw)


def config_from_hf_dict(hf_cfg: dict[str, Any], **overrides: Any) -> TrainableLMConfig:
    """Convert a Hugging Face ``config.json`` dict into ``TrainableLMConfig``."""
    num_experts = int(
        hf_cfg.get("num_local_experts")
        or hf_cfg.get("num_experts")
        or hf_cfg.get("n_routed_experts")
        or 0
    )
    use_moe = num_experts > 1
    hidden = int(hf_cfg.get("hidden_size", 128))
    n_heads = int(hf_cfg.get("num_attention_heads", 4))
    n_kv = int(hf_cfg.get("num_key_value_heads", n_heads))
    kw: dict[str, Any] = {
        "vocab_size": int(hf_cfg.get("vocab_size", 32000)),
        "hidden_size": hidden,
        "num_hidden_layers": int(hf_cfg.get("num_hidden_layers", 4)),
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "intermediate_size": int(hf_cfg.get("intermediate_size", hidden * 4)),
        "rms_norm_eps": float(hf_cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(hf_cfg.get("rope_theta", 10000.0)),
        "max_position_embeddings": int(hf_cfg.get("max_position_embeddings", 4096)),
        "tie_word_embeddings": bool(hf_cfg.get("tie_word_embeddings", True)),
        "use_moe": use_moe,
        "num_experts": max(1, num_experts) if use_moe else 1,
        "num_experts_per_tok": int(hf_cfg.get("num_experts_per_tok", 2 if use_moe else 1)),
        "moe_intermediate_size": int(hf_cfg.get("moe_intermediate_size", hf_cfg.get("intermediate_size", hidden * 2))),
        "num_mtp_heads": int(hf_cfg.get("num_nextn_predict_layers", 0)),
    }
    kw.update(overrides)
    return TrainableLMConfig(**kw)


# ---------------------------------------------------------------------------
# Primitive Layers (pure JAX, FP32 numerically stable ops)
# ---------------------------------------------------------------------------

def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
    y = xf * jax.lax.rsqrt(var + jnp.float32(eps))
    return (y * weight.astype(jnp.float32)).astype(x.dtype)


def _apply_rope(x: jax.Array, position_ids: jax.Array, rope_theta: float) -> jax.Array:
    """Apply rotary position embeddings to ``x`` of shape ``[B, T, H, D]``."""
    d = x.shape[-1]
    half = d // 2
    if half == 0:
        return x
    inv_freq = 1.0 / (jnp.float32(rope_theta) ** (jnp.arange(0, half, dtype=jnp.float32) * (2.0 / float(d))))
    # position_ids: [B, T] -> freqs: [B, T, 1, half]
    freqs = position_ids.astype(jnp.float32)[:, :, None, None] * inv_freq[None, None, None, :]
    cos = jnp.cos(freqs)
    sin = jnp.sin(freqs)
    xf = x.astype(jnp.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half : 2 * half]
    r1 = x1 * cos - x2 * sin
    r2 = x1 * sin + x2 * cos
    out = jnp.concatenate([r1, r2], axis=-1)
    if d > 2 * half:
        out = jnp.concatenate([out, xf[..., 2 * half :]], axis=-1)
    return out.astype(x.dtype)


def build_attention_mask(
    seq_len: int,
    *,
    doc_ids: Optional[jax.Array] = None,
    attn_mask: Optional[jax.Array] = None,
) -> jax.Array:
    """Build exact boolean causal mask ``[B, 1, T, T]`` (or ``[1, 1, T, T]``).

    When ``doc_ids`` ``[B, T]`` is provided, enforces strict block-diagonal causal
    masking so tokens in document ``i`` NEVER attend to tokens in document ``j != i``
    or padding positions (``doc_id < 0``).
    """
    idx = jnp.arange(seq_len, dtype=jnp.int32)
    causal = idx[:, None] >= idx[None, :]  # [T, T]
    mask = causal[None, None, :, :]
    if doc_ids is not None:
        doc_q = doc_ids[:, :, None]  # [B, T, 1]
        doc_k = doc_ids[:, None, :]  # [B, 1, T]
        same_doc = (doc_q == doc_k) & (doc_q >= 0) & (doc_k >= 0)
        mask = mask & same_doc[:, None, :, :]
    if attn_mask is not None:
        am = attn_mask.astype(jnp.bool_)
        mask = mask & am[:, None, None, :] & am[:, None, :, None]
    return mask


def _linear_fwd(x: jax.Array, w: jax.Array) -> jax.Array:
    """Compute ``x @ w.T`` where ``w`` has shape ``[out, in]``."""
    return jnp.matmul(x.astype(w.dtype), w.T).astype(x.dtype)


def _checkpoint_layer(fn, policy: str):
    if policy == "none":
        return fn
    if policy == "nothing_saveable":
        return jax.checkpoint(fn, policy=jax.checkpoint_policies.nothing_saveable)
    if policy == "dots_with_no_batch_dims":
        return jax.checkpoint(
            fn, policy=jax.checkpoint_policies.dots_with_no_batch_dims_except_very_low_arithmetic_intensity
        )
    return jax.checkpoint(fn)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def _init_weight(key: jax.Array, shape: Tuple[int, ...], std: float, dtype: jnp.dtype) -> jax.Array:
    return (jax.random.normal(key, shape, dtype=jnp.float32) * std).astype(dtype)


def init_trainable_lm(cfg: TrainableLMConfig, key: jax.Array) -> Dict[str, Any]:
    """Initialize pure-JAX parameter PyTree for ``TrainableLM``."""
    dtype = cfg.jax_dtype
    h = cfg.hidden_size
    v = cfg.vocab_size
    nh = cfg.num_attention_heads
    nkv = cfg.num_key_value_heads
    hd = cfg.head_dim
    inter = cfg.intermediate_size
    std = 1.0 / math.sqrt(float(h))
    out_std = std / math.sqrt(float(max(1, 2 * cfg.num_hidden_layers)))

    keys = jax.random.split(key, 4 + cfg.num_hidden_layers * 10 + max(1, cfg.num_mtp_heads) * 2)
    ki = 0

    params: Dict[str, Any] = {
        "embed_tokens": _init_weight(keys[ki], (v, h), std, dtype),
        "norm": jnp.ones((h,), dtype=dtype),
        "layers": [],
    }
    ki += 1
    if not cfg.tie_word_embeddings:
        params["lm_head"] = _init_weight(keys[ki], (v, h), std, dtype)
        ki += 1

    for _ in range(cfg.num_hidden_layers):
        layer: Dict[str, Any] = {
            "attn_norm": jnp.ones((h,), dtype=dtype),
            "ffn_norm": jnp.ones((h,), dtype=dtype),
            "q_proj": _init_weight(keys[ki], (nh * hd, h), std, dtype),
            "k_proj": _init_weight(keys[ki + 1], (nkv * hd, h), std, dtype),
            "v_proj": _init_weight(keys[ki + 2], (nkv * hd, h), std, dtype),
            "o_proj": _init_weight(keys[ki + 3], (h, nh * hd), out_std, dtype),
        }
        ki += 4
        if cfg.use_moe:
            e = cfg.num_experts
            mi = cfg.moe_intermediate_size
            layer["router"] = _init_weight(keys[ki], (e, h), std, dtype)
            layer["expert_gate_proj"] = _init_weight(keys[ki + 1], (e, mi, h), std, dtype)
            layer["expert_up_proj"] = _init_weight(keys[ki + 2], (e, mi, h), std, dtype)
            layer["expert_down_proj"] = _init_weight(keys[ki + 3], (e, h, mi), out_std, dtype)
            ki += 4
        else:
            layer["gate_proj"] = _init_weight(keys[ki], (inter, h), std, dtype)
            layer["up_proj"] = _init_weight(keys[ki + 1], (inter, h), std, dtype)
            layer["down_proj"] = _init_weight(keys[ki + 2], (h, inter), out_std, dtype)
            ki += 3
        params["layers"].append(layer)

    if cfg.num_mtp_heads > 0:
        mtp_heads = []
        for _ in range(cfg.num_mtp_heads):
            mtp_heads.append({
                "norm": jnp.ones((h,), dtype=dtype),
                "proj": _init_weight(keys[ki], (h, h), std, dtype),
            })
            ki += 1
        params["mtp_heads"] = mtp_heads

    return params


def init_expert_bias(cfg: TrainableLMConfig) -> Optional[List[jax.Array]]:
    """Initialize auxiliary-loss-free MoE routing bias vectors (outside grad params!)."""
    if not cfg.use_moe:
        return None
    return [jnp.zeros((cfg.num_experts,), dtype=jnp.float32) for _ in range(cfg.num_hidden_layers)]


def update_expert_bias(
    expert_bias: List[jax.Array],
    expert_counts: List[jax.Array],
    rate: float = 0.001,
) -> List[jax.Array]:
    """DeepSeek-style auxiliary-loss-free load-balancing bias update.

    Pushes overloaded experts down and underloaded experts up without adding
    interfering auxiliary gradient noise to the main LM loss!
    """
    new_bias = []
    for b, c in zip(expert_bias, expert_counts):
        cf = c.astype(jnp.float32)
        mean_c = jnp.mean(cf)
        delta = jnp.float32(rate) * jnp.sign(mean_c - cf)
        new_bias.append(jnp.clip(b + delta, -5.0, 5.0))
    return new_bias


# ---------------------------------------------------------------------------
# Forward Pass
# ---------------------------------------------------------------------------

def _moe_forward(
    x: jax.Array,
    layer: Dict[str, Any],
    cfg: TrainableLMConfig,
    bias: Optional[jax.Array] = None,
    expert_adapter_fn: Optional[Any] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Vectorized top-k MoE forward pass returning ``(output, aux_loss, expert_counts)``."""
    b, t, h = x.shape
    n_tok = b * t
    xf = x.reshape(n_tok, h)
    e = cfg.num_experts
    k = min(cfg.num_experts_per_tok, e)

    router_logits = jnp.matmul(xf.astype(jnp.float32), layer["router"].astype(jnp.float32).T)  # [N, E]
    scores = jax.nn.sigmoid(router_logits) if cfg.moe_use_aux_free_balancing else jax.nn.softmax(router_logits, axis=-1)
    routing_keys = scores + (bias[None, :] if bias is not None else 0.0)
    _, topk_ids = jax.lax.top_k(routing_keys, k)  # [N, k]
    topk_w = jnp.take_along_axis(scores, topk_ids, axis=-1)
    topk_w = topk_w / jnp.maximum(jnp.sum(topk_w, axis=-1, keepdims=True), jnp.float32(1e-20))

    # Counts & switch load-balance auxiliary loss
    one_hot = jax.nn.one_hot(topk_ids, e, dtype=jnp.float32)  # [N, k, E]
    counts = jnp.sum(one_hot, axis=(0, 1))  # [E]
    f_i = counts / jnp.maximum(jnp.float32(n_tok * k), 1.0)
    p_i = jnp.mean(scores, axis=0)
    aux_loss = jnp.float32(e) * jnp.sum(f_i * p_i)

    # Compute all experts cleanly & gather weighted top-k outputs (differentiable & XLA-fast for training!)
    w_gate = layer["expert_gate_proj"]  # [E, MI, H]
    w_up = layer["expert_up_proj"]      # [E, MI, H]
    w_down = layer["expert_down_proj"]  # [E, H, MI]

    if expert_adapter_fn is not None:
        gate = expert_adapter_fn(xf, w_gate, "expert_gate_proj")  # [N, E, MI]
        up = expert_adapter_fn(xf, w_up, "expert_up_proj")        # [N, E, MI]
        act = jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)
        exp_out = expert_adapter_fn(act.astype(x.dtype), w_down, "expert_down_proj", per_expert_x=True)  # [N, E, H]
    else:
        gate = jnp.einsum("nh,emh->nem", xf.astype(w_gate.dtype), w_gate)
        up = jnp.einsum("nh,emh->nem", xf.astype(w_up.dtype), w_up)
        act = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(w_down.dtype)
        exp_out = jnp.einsum("nem,ehm->neh", act, w_down)

    # Gather selected top-k expert outputs per token
    sel = jnp.take_along_axis(exp_out.astype(jnp.float32), topk_ids[:, :, None], axis=1)  # [N, k, H]
    y = jnp.sum(sel * topk_w[:, :, None], axis=1).astype(x.dtype)
    return y.reshape(b, t, h), aux_loss, counts


def _apply_decoder_layer(
    h_in: jax.Array,
    layer: Dict[str, Any],
    pos_ids: jax.Array,
    mask: jax.Array,
    cfg: TrainableLMConfig,
    bias: Optional[jax.Array] = None,
    linear_fn: Optional[Any] = None,
    moe_adapter_fn: Optional[Any] = None,
    adp_layer: Optional[Any] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    b, t, h = h_in.shape
    nh = cfg.num_attention_heads
    nkv = cfg.num_key_value_heads
    hd = cfg.head_dim
    if linear_fn is not None:
        lin = (lambda x, w, name: linear_fn(x, w, name, adp_layer))
    else:
        lin = (lambda x, w, _name: _linear_fwd(x, w))

    # Self-attention (GQA/MHA + RoPE + exact causal/doc-ID mask)
    xn = rms_norm(h_in, layer["attn_norm"], cfg.rms_norm_eps)
    q = lin(xn, layer["q_proj"], "q_proj").reshape(b, t, nh, hd)
    k = lin(xn, layer["k_proj"], "k_proj").reshape(b, t, nkv, hd)
    v = lin(xn, layer["v_proj"], "v_proj").reshape(b, t, nkv, hd)

    q = _apply_rope(q, pos_ids, cfg.rope_theta)
    k = _apply_rope(k, pos_ids, cfg.rope_theta)

    if nkv != nh:
        rep = nh // nkv
        k = jnp.repeat(k, rep, axis=2)
        v = jnp.repeat(v, rep, axis=2)

    q_t = jnp.transpose(q, (0, 2, 1, 3)).astype(jnp.float32)  # [B, H, T, D]
    k_t = jnp.transpose(k, (0, 2, 1, 3)).astype(jnp.float32)
    v_t = jnp.transpose(v, (0, 2, 1, 3)).astype(jnp.float32)
    scale = jnp.float32(1.0 / math.sqrt(float(hd)))
    scores = jnp.matmul(q_t, jnp.swapaxes(k_t, -1, -2)) * scale
    scores = jnp.where(mask, scores, jnp.float32(-1e30))
    # Prevent all-masked rows (padding tokens) from producing NaNs in softmax
    row_has_valid = jnp.any(mask, axis=-1, keepdims=True)
    probs = jnp.where(row_has_valid, jax.nn.softmax(scores, axis=-1), jnp.float32(0.0))
    attn_out = jnp.matmul(probs, v_t).astype(h_in.dtype)
    attn_out = jnp.transpose(attn_out, (0, 2, 1, 3)).reshape(b, t, nh * hd)
    h_mid = h_in + lin(attn_out, layer["o_proj"], "o_proj")

    # FFN (Dense SwiGLU or MoE)
    fn_in = rms_norm(h_mid, layer["ffn_norm"], cfg.rms_norm_eps)
    if cfg.use_moe:
        moe_fn = (
            (lambda x, w, name, per_expert_x=False: moe_adapter_fn(x, w, name, adp_layer, per_expert_x=per_expert_x))
            if moe_adapter_fn is not None
            else None
        )
        ffn_out, aux_loss, counts = _moe_forward(fn_in, layer, cfg, bias=bias, expert_adapter_fn=moe_fn)
    else:
        gate = lin(fn_in, layer["gate_proj"], "gate_proj")
        up = lin(fn_in, layer["up_proj"], "up_proj")
        act = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(h_in.dtype)
        ffn_out = lin(act, layer["down_proj"], "down_proj")
        aux_loss = jnp.float32(0.0)
        counts = jnp.zeros((1,), dtype=jnp.float32)
    return h_mid + ffn_out, aux_loss, counts


def get_lm_head_weight(params: Dict[str, Any], cfg: TrainableLMConfig) -> jax.Array:
    if cfg.tie_word_embeddings or "lm_head" not in params:
        return params["embed_tokens"]
    return params["lm_head"]


def forward_lm(
    params: Dict[str, Any],
    input_ids: jax.Array,
    cfg: TrainableLMConfig,
    *,
    position_ids: Optional[jax.Array] = None,
    doc_ids: Optional[jax.Array] = None,
    attn_mask: Optional[jax.Array] = None,
    expert_bias: Optional[List[jax.Array]] = None,
    neftune_alpha: float = 0.0,
    rng: Optional[jax.Array] = None,
    layer_linear_fn: Optional[Any] = None,
    layer_moe_adapter_fn: Optional[Any] = None,
    adapter_layers: Optional[List[Any]] = None,
    return_aux: bool = False,
) -> jax.Array | Tuple[jax.Array, Dict[str, Any]]:
    """Run Transformer backbone returning hidden states ``[B, T, H]`` (and optional aux dict).

    Passing ``adapter_layers`` + stateless ``layer_linear_fn``/``layer_moe_adapter_fn``
    keeps ``jax.checkpoint`` activation checkpointing fully active for LoRA/DoRA/QLoRA/MoE-LoRA!
    """
    b, t = input_ids.shape
    h = params["embed_tokens"][input_ids]

    if neftune_alpha > 0.0 and rng is not None:
        mag = jnp.float32(neftune_alpha) / jnp.sqrt(jnp.float32(t * h.shape[-1]))
        noise = jax.random.uniform(rng, h.shape, minval=-1.0, maxval=1.0, dtype=jnp.float32) * mag
        h = (h.astype(jnp.float32) + noise).astype(h.dtype)

    pos_ids = (
        position_ids
        if position_ids is not None
        else jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))
    )
    mask = build_attention_mask(t, doc_ids=doc_ids, attn_mask=attn_mask)

    total_aux = jnp.float32(0.0)
    expert_counts: List[jax.Array] = []

    for idx, layer in enumerate(params["layers"]):
        bias_i = expert_bias[idx] if (expert_bias is not None and idx < len(expert_bias)) else None
        adp_i = adapter_layers[idx] if (adapter_layers is not None and idx < len(adapter_layers)) else None

        def _layer_step(x_in, lyr, a_i, b_i):
            return _apply_decoder_layer(
                x_in,
                lyr,
                pos_ids,
                mask,
                cfg,
                bias=b_i,
                linear_fn=layer_linear_fn,
                moe_adapter_fn=layer_moe_adapter_fn,
                adp_layer=a_i,
            )

        step_fn = _checkpoint_layer(_layer_step, cfg.remat_policy) if cfg.remat_policy != "none" else _layer_step
        h, aux_i, cnt_i = step_fn(h, layer, adp_i, bias_i)
        total_aux = total_aux + aux_i
        if cfg.use_moe:
            expert_counts.append(cnt_i)

    h = rms_norm(h, params["norm"], cfg.rms_norm_eps)
    if not return_aux:
        return h

    mtp_hiddens: List[jax.Array] = []
    if cfg.num_mtp_heads > 0 and "mtp_heads" in params:
        for head in params["mtp_heads"]:
            mh = rms_norm(h, head["norm"], cfg.rms_norm_eps)
            mtp_hiddens.append(_linear_fwd(mh, head["proj"]))

    aux = {
        "moe_aux_loss": total_aux / jnp.float32(max(1, cfg.num_hidden_layers)),
        "expert_counts": expert_counts,
        "mtp_hiddens": mtp_hiddens,
    }
    return h, aux


def compute_logits(params: Dict[str, Any], hidden: jax.Array, cfg: TrainableLMConfig) -> jax.Array:
    """Project hidden states ``[B, T, H]`` -> FP32 logits ``[B, T, V]``."""
    w = get_lm_head_weight(params, cfg)
    return jnp.matmul(hidden.astype(jnp.float32), w.astype(jnp.float32).T)


def count_params(params: Any) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params) if hasattr(x, "size")))


def cast_params(params: Any, dtype: jnp.dtype) -> Any:
    return jax.tree_util.tree_map(
        lambda x: x.astype(dtype) if (hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)) else x,
        params,
    )


# ---------------------------------------------------------------------------
# SafeTensors Bridge Utilities (TrillEngine / Hugging Face compatible naming)
# ---------------------------------------------------------------------------

def to_trill_safetensors(params: Dict[str, Any], cfg: TrainableLMConfig) -> Dict[str, Any]:
    """Flatten ``TrainableLM`` params into HF/TrillEngine SafeTensors key layout."""
    flat: Dict[str, Any] = {
        "model.embed_tokens.weight": params["embed_tokens"],
        "model.norm.weight": params["norm"],
    }
    if not cfg.tie_word_embeddings and "lm_head" in params:
        flat["lm_head.weight"] = params["lm_head"]
    for i, layer in enumerate(params["layers"]):
        p = f"model.layers.{i}"
        flat[f"{p}.input_layernorm.weight"] = layer["attn_norm"]
        flat[f"{p}.post_attention_layernorm.weight"] = layer["ffn_norm"]
        flat[f"{p}.self_attn.q_proj.weight"] = layer["q_proj"]
        flat[f"{p}.self_attn.k_proj.weight"] = layer["k_proj"]
        flat[f"{p}.self_attn.v_proj.weight"] = layer["v_proj"]
        flat[f"{p}.self_attn.o_proj.weight"] = layer["o_proj"]
        if cfg.use_moe:
            flat[f"{p}.mlp.gate.weight"] = layer["router"]
            flat[f"{p}.mlp.experts.gate_proj.weight"] = layer["expert_gate_proj"]
            flat[f"{p}.mlp.experts.up_proj.weight"] = layer["expert_up_proj"]
            flat[f"{p}.mlp.experts.down_proj.weight"] = layer["expert_down_proj"]
        else:
            flat[f"{p}.mlp.gate_proj.weight"] = layer["gate_proj"]
            flat[f"{p}.mlp.up_proj.weight"] = layer["up_proj"]
            flat[f"{p}.mlp.down_proj.weight"] = layer["down_proj"]
    if "mtp_heads" in params:
        for i, head in enumerate(params["mtp_heads"]):
            flat[f"mtp.{i}.norm.weight"] = head["norm"]
            flat[f"mtp.{i}.proj.weight"] = head["proj"]
    return flat


def from_trill_safetensors(tensors: Dict[str, Any], cfg: TrainableLMConfig) -> Dict[str, Any]:
    """Load HF/TrillEngine SafeTensors key layout back into ``TrainableLM`` PyTree."""
    params: Dict[str, Any] = {
        "embed_tokens": jnp.asarray(tensors["model.embed_tokens.weight"]),
        "norm": jnp.asarray(tensors["model.norm.weight"]),
        "layers": [],
    }
    if not cfg.tie_word_embeddings and "lm_head.weight" in tensors:
        params["lm_head"] = jnp.asarray(tensors["lm_head.weight"])
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        layer: Dict[str, Any] = {
            "attn_norm": jnp.asarray(tensors[f"{p}.input_layernorm.weight"]),
            "ffn_norm": jnp.asarray(tensors[f"{p}.post_attention_layernorm.weight"]),
            "q_proj": jnp.asarray(tensors[f"{p}.self_attn.q_proj.weight"]),
            "k_proj": jnp.asarray(tensors[f"{p}.self_attn.k_proj.weight"]),
            "v_proj": jnp.asarray(tensors[f"{p}.self_attn.v_proj.weight"]),
            "o_proj": jnp.asarray(tensors[f"{p}.self_attn.o_proj.weight"]),
        }
        if cfg.use_moe:
            layer["router"] = jnp.asarray(tensors[f"{p}.mlp.gate.weight"])
            layer["expert_gate_proj"] = jnp.asarray(tensors[f"{p}.mlp.experts.gate_proj.weight"])
            layer["expert_up_proj"] = jnp.asarray(tensors[f"{p}.mlp.experts.up_proj.weight"])
            layer["expert_down_proj"] = jnp.asarray(tensors[f"{p}.mlp.experts.down_proj.weight"])
        else:
            layer["gate_proj"] = jnp.asarray(tensors[f"{p}.mlp.gate_proj.weight"])
            layer["up_proj"] = jnp.asarray(tensors[f"{p}.mlp.up_proj.weight"])
            layer["down_proj"] = jnp.asarray(tensors[f"{p}.mlp.down_proj.weight"])
        params["layers"].append(layer)
    if cfg.num_mtp_heads > 0 and "mtp.0.norm.weight" in tensors:
        params["mtp_heads"] = [
            {
                "norm": jnp.asarray(tensors[f"mtp.{i}.norm.weight"]),
                "proj": jnp.asarray(tensors[f"mtp.{i}.proj.weight"]),
            }
            for i in range(cfg.num_mtp_heads)
        ]
    return params
