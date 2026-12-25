"""Pure-JAX high-performance optimizer suite tailored for TPU v6e-1.

Includes:
  - AdamW (decoupled weight decay, FP32 master weights, optional blockwise INT8 states)
  - Muon (Newton-Schulz orthogonalized momentum for 2D matrices + AdamW fallback)
  - Adafactor (row/col factored second moments for ultra-low HBM pre-training)
  - Lion (sign-momentum)
  - LR Schedules: Cosine, WSD (Warmup-Stable-Decay), Linear, Constant
  - Global grad-norm clipping, NaN/Inf skip guard, LossSpikeGuard, LoRA+ LR multipliers

All PyTree state leaves are pure ``jax.Array`` objects (no Python bools inside
JIT-traced structures) to respect TPU v6e-1 XLA invariants.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp

from trill.training.config import OptimizerConfig, SchedulerConfig


# ---------------------------------------------------------------------------
# Learning Rate Schedules (JIT-friendly scalar jax.Array functions)
# ---------------------------------------------------------------------------

def cosine_schedule(
    step: jax.Array | int,
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> jax.Array:
    s = jnp.asarray(step, dtype=jnp.float32)
    peak = jnp.float32(peak_lr)
    min_lr = peak * jnp.float32(min_lr_ratio)
    wu = jnp.float32(max(1, warmup_steps))
    total = jnp.float32(max(warmup_steps + 1, total_steps))

    warmup_lr = peak * (s + 1.0) / wu
    progress = jnp.clip((s - warmup_steps) / jnp.maximum(total - warmup_steps, 1.0), 0.0, 1.0)
    cosine = min_lr + 0.5 * (peak - min_lr) * (1.0 + jnp.cos(jnp.pi * progress))
    return jnp.where(s < warmup_steps, warmup_lr, cosine)


def wsd_schedule(
    step: jax.Array | int,
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.0,
    decay_ratio: float = 0.2,
    decay_style: str = "cosine",
) -> jax.Array:
    """Warmup-Stable-Decay (WSD) schedule used in modern frontier pre-training."""
    s = jnp.asarray(step, dtype=jnp.float32)
    peak = jnp.float32(peak_lr)
    min_lr = peak * jnp.float32(min_lr_ratio)
    wu = jnp.float32(max(1, warmup_steps))
    total = max(warmup_steps + 1, total_steps)
    decay_steps = max(1, int(round(total * decay_ratio)))
    decay_start = max(warmup_steps, total - decay_steps)

    warmup_lr = peak * (s + 1.0) / wu
    progress = jnp.clip(
        (s - float(decay_start)) / jnp.maximum(float(total - decay_start), 1.0),
        0.0,
        1.0,
    )
    if decay_style == "linear":
        decay_factor = 1.0 - progress
    elif decay_style == "sqrt":
        decay_factor = 1.0 - jnp.sqrt(progress)
    else:
        decay_factor = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
    decay_lr = min_lr + (peak - min_lr) * decay_factor

    lr = jnp.where(s < warmup_steps, warmup_lr, peak)
    return jnp.where(s >= decay_start, decay_lr, lr)


def linear_schedule(
    step: jax.Array | int,
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.0,
) -> jax.Array:
    s = jnp.asarray(step, dtype=jnp.float32)
    peak = jnp.float32(peak_lr)
    min_lr = peak * jnp.float32(min_lr_ratio)
    wu = jnp.float32(max(1, warmup_steps))
    total = jnp.float32(max(warmup_steps + 1, total_steps))

    warmup_lr = peak * (s + 1.0) / wu
    progress = jnp.clip((s - warmup_steps) / jnp.maximum(total - warmup_steps, 1.0), 0.0, 1.0)
    decay_lr = peak - (peak - min_lr) * progress
    return jnp.where(s < warmup_steps, warmup_lr, decay_lr)


def constant_schedule(
    step: jax.Array | int,
    peak_lr: float,
    warmup_steps: int,
) -> jax.Array:
    s = jnp.asarray(step, dtype=jnp.float32)
    peak = jnp.float32(peak_lr)
    wu = jnp.float32(max(1, warmup_steps))
    return jnp.where(s < warmup_steps, peak * (s + 1.0) / wu, peak)


def build_schedule(opt_cfg: OptimizerConfig, sched_cfg: SchedulerConfig) -> Callable[[jax.Array | int], jax.Array]:
    peak = opt_cfg.learning_rate
    name = sched_cfg.name
    if name == "cosine":
        return lambda step: cosine_schedule(
            step, peak, sched_cfg.warmup_steps, sched_cfg.total_steps, sched_cfg.min_lr_ratio
        )
    if name == "wsd":
        return lambda step: wsd_schedule(
            step,
            peak,
            sched_cfg.warmup_steps,
            sched_cfg.total_steps,
            sched_cfg.min_lr_ratio,
            sched_cfg.wsd_decay_ratio,
            sched_cfg.wsd_decay_style,
        )
    if name == "linear":
        return lambda step: linear_schedule(
            step, peak, sched_cfg.warmup_steps, sched_cfg.total_steps, sched_cfg.min_lr_ratio
        )
    if name == "constant":
        return lambda step: constant_schedule(step, peak, sched_cfg.warmup_steps)
    raise ValueError(f"Unknown scheduler name: {name!r}")


# ---------------------------------------------------------------------------
# Blockwise INT8 Quantization for Optimizer States (4x lower HBM!)
# ---------------------------------------------------------------------------

class QuantizedState(NamedTuple):
    """Symmetric blockwise INT8 quantized tensor (pure jax.Array leaves)."""

    q: jax.Array      # int8 [num_blocks, block_size]
    scale: jax.Array  # float32 [num_blocks, 1]


def quantize_state_int8(x: jax.Array, block_size: int = 128) -> QuantizedState:
    """Quantize arbitrary tensor ``x`` into symmetric per-block INT8 ``[-127, 127]``."""
    xf = x.astype(jnp.float32).reshape(-1)
    n = xf.shape[0]
    bs = max(1, min(block_size, n))
    pad = (bs - (n % bs)) % bs
    if pad:
        xf = jnp.pad(xf, (0, pad))
    blocks = xf.reshape(-1, bs)
    amax = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
    scale = jnp.maximum(amax / 127.0, jnp.float32(1e-12))
    q = jnp.clip(jnp.rint(blocks / scale), -127.0, 127.0).astype(jnp.int8)
    return QuantizedState(q=q, scale=scale)


def dequantize_state_int8(qs: QuantizedState, shape: Tuple[int, ...]) -> jax.Array:
    """Dequantize ``QuantizedState`` back to FP32 array of ``shape``."""
    numel = math.prod(shape) if shape else 1
    vals = (qs.q.astype(jnp.float32) * qs.scale).reshape(-1)[:numel]
    return vals.reshape(shape)


# ---------------------------------------------------------------------------
# Gradient Utilities & Safety Guards
# ---------------------------------------------------------------------------

def global_grad_norm(grads: Any) -> jax.Array:
    """Compute FP32 global L2 norm across a gradient PyTree."""
    leaves = jax.tree_util.tree_leaves(grads)
    if not leaves:
        return jnp.float32(0.0)
    sq_sums = [jnp.sum(jnp.square(g.astype(jnp.float32))) for g in leaves]
    return jnp.sqrt(jnp.sum(jnp.stack(sq_sums)) + jnp.float32(1e-12))


def clip_by_global_norm(grads: Any, max_norm: float) -> Tuple[Any, jax.Array]:
    """Clip gradient PyTree by global L2 norm; returns ``(clipped_grads, raw_norm)``."""
    norm = global_grad_norm(grads)
    if max_norm <= 0.0:
        return grads, norm
    scale = jnp.minimum(jnp.float32(1.0), jnp.float32(max_norm) / (norm + jnp.float32(1e-6)))
    clipped = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * scale).astype(g.dtype), grads)
    return clipped, norm


def tree_is_finite(tree: Any) -> jax.Array:
    """Return scalar bool ``jax.Array`` indicating all leaves are finite."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.bool_(True)
    checks = [jnp.all(jnp.isfinite(x)) for x in leaves]
    return jnp.all(jnp.stack(checks))


class LossSpikeGuard:
    """Host-side EMA loss spike detector."""

    def __init__(self, spike_factor: float = 10.0, warmup_steps: int = 20, ema_decay: float = 0.95):
        self.spike_factor = float(spike_factor)
        self.warmup_steps = int(warmup_steps)
        self.ema_decay = float(ema_decay)
        self.ema_loss: Optional[float] = None
        self.seen_steps: int = 0
        self.spikes_detected: int = 0

    def check(self, loss_val: float) -> bool:
        """Return ``True`` if ``loss_val`` is a spike (or non-finite)."""
        if not math.isfinite(loss_val):
            self.spikes_detected += 1
            return True
        self.seen_steps += 1
        if self.ema_loss is None:
            self.ema_loss = loss_val
            return False
        is_spike = (
            self.seen_steps > self.warmup_steps
            and self.spike_factor > 0.0
            and self.ema_loss > 1e-6
            and loss_val > self.spike_factor * self.ema_loss
        )
        if is_spike:
            self.spikes_detected += 1
            return True
        self.ema_loss = self.ema_decay * self.ema_loss + (1.0 - self.ema_decay) * loss_val
        return False


def _default_decay_mask(params: Any) -> Any:
    """Disable weight decay on 1D parameters (norms/biases) and embeddings."""
    def _mask_leaf(path, x):
        if x.ndim < 2:
            return False
        path_str = "/".join(str(p) for p in path).lower()
        if "norm" in path_str or "bias" in path_str or "embed" in path_str:
            return False
        return True

    return jax.tree_util.tree_map_with_path(_mask_leaf, params)


def _match_lr_mult(params: Any, lr_multipliers: Optional[Any]) -> Any:
    if lr_multipliers is None:
        return jax.tree_util.tree_map(lambda _: 1.0, params)
    return lr_multipliers


# ---------------------------------------------------------------------------
# AdamW (with optional FP32 master weights + blockwise INT8 moments!)
# ---------------------------------------------------------------------------

class AdamWState(NamedTuple):
    step: jax.Array
    skipped_steps: jax.Array
    m: Any
    v: Any
    master: Optional[Any]


def _adamw_init(params: Any, cfg: OptimizerConfig) -> AdamWState:
    bs = cfg.state_quant_block_size
    if cfg.state_quant_bits == 8:
        m = jax.tree_util.tree_map(lambda p: quantize_state_int8(jnp.zeros_like(p, jnp.float32), bs), params)
        v = jax.tree_util.tree_map(lambda p: quantize_state_int8(jnp.zeros_like(p, jnp.float32), bs), params)
    else:
        st_dtype = jnp.bfloat16 if cfg.state_quant_bits == 16 else jnp.float32
        m = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, st_dtype), params)
        v = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, st_dtype), params)
    needs_master = cfg.master_weights_fp32 and any(
        hasattr(p, "dtype") and p.dtype != jnp.float32 for p in jax.tree_util.tree_leaves(params)
    )
    master = (
        jax.tree_util.tree_map(lambda p: jnp.array(p, dtype=jnp.float32, copy=True), params)
        if needs_master
        else None
    )
    return AdamWState(
        step=jnp.int32(0),
        skipped_steps=jnp.int32(0),
        m=m,
        v=v,
        master=master,
    )


def _adamw_update(
    params: Any,
    grads: Any,
    state: AdamWState,
    lr: jax.Array,
    cfg: OptimizerConfig,
    lr_multipliers: Optional[Any] = None,
) -> Tuple[Any, AdamWState]:
    decay_mask = _default_decay_mask(params)
    mult_tree = _match_lr_mult(params, lr_multipliers)
    step_next = state.step + jnp.int32(1)
    b1 = jnp.float32(cfg.beta1)
    b2 = jnp.float32(cfg.beta2)
    eps = jnp.float32(cfg.eps)
    wd = jnp.float32(cfg.weight_decay)
    bc1 = jnp.float32(1.0) - b1 ** step_next.astype(jnp.float32)
    bc2 = jnp.float32(1.0) - b2 ** step_next.astype(jnp.float32)
    bs = cfg.state_quant_block_size
    is_int8 = cfg.state_quant_bits == 8
    st_dtype = jnp.bfloat16 if cfg.state_quant_bits == 16 else jnp.float32

    def _step_leaf(p, g, m_s, v_s, master_p, apply_wd, lr_mult):
        w = master_p.astype(jnp.float32) if master_p is not None else p.astype(jnp.float32)
        gf = g.astype(jnp.float32)
        m_f = dequantize_state_int8(m_s, p.shape) if is_int8 else m_s.astype(jnp.float32)
        v_f = dequantize_state_int8(v_s, p.shape) if is_int8 else v_s.astype(jnp.float32)

        m_new = b1 * m_f + (1.0 - b1) * gf
        v_new = b2 * v_f + (1.0 - b2) * (gf * gf)
        m_hat = m_new / bc1
        v_hat = v_new / bc2

        eff_lr = lr.astype(jnp.float32) * jnp.float32(lr_mult)
        if apply_wd and cfg.weight_decay > 0.0:
            w = w * (1.0 - eff_lr * wd)
        w_new = w - eff_lr * m_hat / (jnp.sqrt(v_hat) + eps)

        if is_int8:
            m_out = quantize_state_int8(m_new, bs)
            v_out = quantize_state_int8(jnp.maximum(v_new, 0.0), bs)
        else:
            m_out = m_new.astype(st_dtype)
            v_out = jnp.maximum(v_new, 0.0).astype(st_dtype)
        master_out = w_new.astype(jnp.float32) if master_p is not None else None
        return w_new.astype(p.dtype), m_out, v_out, master_out

    if state.master is not None:
        results = jax.tree_util.tree_map(
            _step_leaf, params, grads, state.m, state.v, state.master, decay_mask, mult_tree
        )
    else:
        none_tree = jax.tree_util.tree_map(lambda _: None, params)
        results = jax.tree_util.tree_map(
            _step_leaf, params, grads, state.m, state.v, none_tree, decay_mask, mult_tree
        )

    # Unpack tuple results cleanly using treedef of params
    flat_res, _ = jax.tree_util.tree_flatten(results, is_leaf=lambda x: isinstance(x, tuple) and len(x) == 4)
    tdef = jax.tree_util.tree_structure(params)
    new_params = jax.tree_util.tree_unflatten(tdef, [r[0] for r in flat_res])
    new_m = jax.tree_util.tree_unflatten(tdef, [r[1] for r in flat_res])
    new_v = jax.tree_util.tree_unflatten(tdef, [r[2] for r in flat_res])
    new_master = (
        jax.tree_util.tree_unflatten(tdef, [r[3] for r in flat_res])
        if state.master is not None
        else None
    )
    return new_params, AdamWState(
        step=step_next,
        skipped_steps=state.skipped_steps,
        m=new_m,
        v=new_v,
        master=new_master,
    )


# ---------------------------------------------------------------------------
# Muon (Newton-Schulz Orthogonalized Momentum for 2D matrices + AdamW fallback)
# ---------------------------------------------------------------------------

def newton_schulz_5(g: jax.Array, steps: int = 5, eps: float = 1e-7) -> jax.Array:
    """5-step quintic Newton-Schulz orthogonalization (Keller Jordan Muon).

    Maps singular values toward 1 cleanly in BF16/FP32 on TPU MXUs with zero SVD!
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(jnp.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (jnp.linalg.norm(x) + jnp.float32(eps))

    for _ in range(steps):
        gram = x @ x.T
        gram2 = gram @ gram
        x = a * x + (b * gram + c * gram2) @ x

    return x.T if transposed else x


def _is_muon_param(path, x: jax.Array) -> bool:
    if x.ndim != 2:
        return False
    if min(x.shape) < 2:
        return False
    path_str = "/".join(str(p) for p in path).lower()
    # Embeddings, lm_head, norms, routers stay on AdamW fallback!
    if "embed" in path_str or "lm_head" in path_str or "norm" in path_str or "router" in path_str:
        return False
    return True


class MuonState(NamedTuple):
    step: jax.Array
    skipped_steps: jax.Array
    muon_buf: Any
    adam_m: Any
    adam_v: Any
    master: Optional[Any]


def _muon_init(params: Any, cfg: OptimizerConfig) -> MuonState:
    muon_buf = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, jnp.float32), params)
    adam_m = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, jnp.float32), params)
    adam_v = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, jnp.float32), params)
    needs_master = cfg.master_weights_fp32 and any(
        hasattr(p, "dtype") and p.dtype != jnp.float32 for p in jax.tree_util.tree_leaves(params)
    )
    master = (
        jax.tree_util.tree_map(lambda p: jnp.array(p, dtype=jnp.float32, copy=True), params)
        if needs_master
        else None
    )
    return MuonState(
        step=jnp.int32(0),
        skipped_steps=jnp.int32(0),
        muon_buf=muon_buf,
        adam_m=adam_m,
        adam_v=adam_v,
        master=master,
    )


def _muon_update(
    params: Any,
    grads: Any,
    state: MuonState,
    lr: jax.Array,
    cfg: OptimizerConfig,
    lr_multipliers: Optional[Any] = None,
) -> Tuple[Any, MuonState]:
    use_muon = jax.tree_util.tree_map_with_path(_is_muon_param, params)
    decay_mask = _default_decay_mask(params)
    mult_tree = _match_lr_mult(params, lr_multipliers)
    step_next = state.step + jnp.int32(1)
    mom = jnp.float32(cfg.muon_momentum)
    b1 = jnp.float32(cfg.beta1)
    b2 = jnp.float32(cfg.beta2)
    eps = jnp.float32(cfg.eps)
    wd = jnp.float32(cfg.weight_decay)
    bc1 = jnp.float32(1.0) - b1 ** step_next.astype(jnp.float32)
    bc2 = jnp.float32(1.0) - b2 ** step_next.astype(jnp.float32)
    tdef = jax.tree_util.tree_structure(params)

    flat_p, _ = jax.tree_util.tree_flatten(params)
    flat_g, _ = jax.tree_util.tree_flatten(grads)
    flat_buf, _ = jax.tree_util.tree_flatten(state.muon_buf)
    flat_m, _ = jax.tree_util.tree_flatten(state.adam_m)
    flat_v, _ = jax.tree_util.tree_flatten(state.adam_v)
    flat_master = jax.tree_util.tree_flatten(state.master)[0] if state.master is not None else [None] * len(flat_p)
    flat_muon, _ = jax.tree_util.tree_flatten(use_muon)
    flat_wd, _ = jax.tree_util.tree_flatten(decay_mask)
    flat_mult, _ = jax.tree_util.tree_flatten(mult_tree)

    out_p, out_buf, out_m, out_v, out_master = [], [], [], [], []
    for p, g, buf, m, v, mp, is_m, do_wd, mult in zip(
        flat_p, flat_g, flat_buf, flat_m, flat_v, flat_master, flat_muon, flat_wd, flat_mult
    ):
        w = mp.astype(jnp.float32) if mp is not None else p.astype(jnp.float32)
        gf = g.astype(jnp.float32)
        eff_lr = lr.astype(jnp.float32) * jnp.float32(mult)

        if is_m:
            buf_new = mom * buf + gf
            upd_in = (gf + mom * buf_new) if cfg.muon_nesterov else buf_new
            ortho = newton_schulz_5(upd_in, steps=cfg.muon_ns_steps)
            if cfg.muon_adjust_lr_fn == "match_rms":
                # Moonlight / Kimi scaling to match AdamW RMS ~ 0.2
                scale_f = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
            elif cfg.muon_adjust_lr_fn == "spectral":
                scale_f = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
            else:
                scale_f = 1.0
            if do_wd and cfg.weight_decay > 0.0:
                w = w * (1.0 - eff_lr * wd)
            w_new = w - eff_lr * jnp.float32(scale_f) * ortho
            out_buf.append(buf_new)
            out_m.append(m)
            out_v.append(v)
        else:
            adam_lr = eff_lr * jnp.float32(cfg.muon_adamw_lr_scale)
            m_new = b1 * m + (1.0 - b1) * gf
            v_new = b2 * v + (1.0 - b2) * (gf * gf)
            m_hat = m_new / bc1
            v_hat = v_new / bc2
            if do_wd and cfg.weight_decay > 0.0:
                w = w * (1.0 - adam_lr * wd)
            w_new = w - adam_lr * m_hat / (jnp.sqrt(v_hat) + eps)
            out_buf.append(buf)
            out_m.append(m_new)
            out_v.append(jnp.maximum(v_new, 0.0))

        out_p.append(w_new.astype(p.dtype))
        if mp is not None:
            out_master.append(w_new.astype(jnp.float32))

    return (
        jax.tree_util.tree_unflatten(tdef, out_p),
        MuonState(
            step=step_next,
            skipped_steps=state.skipped_steps,
            muon_buf=jax.tree_util.tree_unflatten(tdef, out_buf),
            adam_m=jax.tree_util.tree_unflatten(tdef, out_m),
            adam_v=jax.tree_util.tree_unflatten(tdef, out_v),
            master=jax.tree_util.tree_unflatten(tdef, out_master) if state.master is not None else None,
        ),
    )


# ---------------------------------------------------------------------------
# Adafactor (Factored Row/Col Second Moments for Ultra-Low HBM Pre-Training)
# ---------------------------------------------------------------------------

class AdafactorState(NamedTuple):
    step: jax.Array
    skipped_steps: jax.Array
    v_row: Any
    v_col: Any
    v_full: Any


def _adafactor_init(params: Any) -> AdafactorState:
    def _init_r(p):
        return jnp.zeros(p.shape[:-1], jnp.float32) if p.ndim >= 2 else jnp.zeros((1,), jnp.float32)

    def _init_c(p):
        return jnp.zeros(p.shape[-1:], jnp.float32) if p.ndim >= 2 else jnp.zeros((1,), jnp.float32)

    def _init_f(p):
        return jnp.zeros_like(p, jnp.float32) if p.ndim < 2 else jnp.zeros((1,), jnp.float32)

    return AdafactorState(
        step=jnp.int32(0),
        skipped_steps=jnp.int32(0),
        v_row=jax.tree_util.tree_map(_init_r, params),
        v_col=jax.tree_util.tree_map(_init_c, params),
        v_full=jax.tree_util.tree_map(_init_f, params),
    )


def _adafactor_update(
    params: Any,
    grads: Any,
    state: AdafactorState,
    lr: jax.Array,
    cfg: OptimizerConfig,
    lr_multipliers: Optional[Any] = None,
) -> Tuple[Any, AdafactorState]:
    decay_mask = _default_decay_mask(params)
    mult_tree = _match_lr_mult(params, lr_multipliers)
    step_next = state.step + jnp.int32(1)
    step_f = step_next.astype(jnp.float32)
    rho = jnp.float32(1.0) - jnp.minimum(jnp.float32(0.999), step_f ** -0.8)
    rho = jnp.clip(rho, 1e-4, 0.999)
    eps = jnp.float32(cfg.eps)
    wd = jnp.float32(cfg.weight_decay)

    tdef = jax.tree_util.tree_structure(params)
    flat_p, _ = jax.tree_util.tree_flatten(params)
    flat_g, _ = jax.tree_util.tree_flatten(grads)
    flat_r, _ = jax.tree_util.tree_flatten(state.v_row)
    flat_c, _ = jax.tree_util.tree_flatten(state.v_col)
    flat_f, _ = jax.tree_util.tree_flatten(state.v_full)
    flat_wd, _ = jax.tree_util.tree_flatten(decay_mask)
    flat_mult, _ = jax.tree_util.tree_flatten(mult_tree)

    out_p, out_r, out_c, out_f = [], [], [], []
    for p, g, vr, vc, vf, do_wd, mult in zip(
        flat_p, flat_g, flat_r, flat_c, flat_f, flat_wd, flat_mult
    ):
        w = p.astype(jnp.float32)
        gf = g.astype(jnp.float32)
        g2 = gf * gf + jnp.float32(1e-30)
        eff_lr = lr.astype(jnp.float32) * jnp.float32(mult)

        if p.ndim >= 2:
            r_new = (1.0 - rho) * vr + rho * jnp.mean(g2, axis=-1)
            c_new = (1.0 - rho) * vc + rho * jnp.mean(g2, axis=tuple(range(p.ndim - 1)))
            r_factor = jax.lax.rsqrt(r_new / jnp.maximum(jnp.mean(r_new, axis=-1, keepdims=True), 1e-30))
            c_factor = jax.lax.rsqrt(c_new)
            upd = gf * r_factor[..., None] * c_factor
            # Clip RMS update to 1.0 (Shazeer & Stern 2018)
            rms = jnp.sqrt(jnp.mean(jnp.square(upd)) + 1e-30)
            upd = upd / jnp.maximum(jnp.float32(1.0), rms)
            out_r.append(r_new)
            out_c.append(c_new)
            out_f.append(vf)
        else:
            f_new = (1.0 - rho) * vf + rho * g2
            upd = gf / (jnp.sqrt(f_new) + eps)
            out_r.append(vr)
            out_c.append(vc)
            out_f.append(f_new)

        if do_wd and cfg.weight_decay > 0.0:
            w = w * (1.0 - eff_lr * wd)
        out_p.append((w - eff_lr * upd).astype(p.dtype))

    return (
        jax.tree_util.tree_unflatten(tdef, out_p),
        AdafactorState(
            step=step_next,
            skipped_steps=state.skipped_steps,
            v_row=jax.tree_util.tree_unflatten(tdef, out_r),
            v_col=jax.tree_util.tree_unflatten(tdef, out_c),
            v_full=jax.tree_util.tree_unflatten(tdef, out_f),
        ),
    )


# ---------------------------------------------------------------------------
# Lion (Sign-Momentum Optimizer)
# ---------------------------------------------------------------------------

class LionState(NamedTuple):
    step: jax.Array
    skipped_steps: jax.Array
    m: Any


def _lion_init(params: Any, cfg: OptimizerConfig) -> LionState:
    st_dtype = jnp.bfloat16 if cfg.state_quant_bits == 16 else jnp.float32
    m = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, st_dtype), params)
    return LionState(step=jnp.int32(0), skipped_steps=jnp.int32(0), m=m)


def _lion_update(
    params: Any,
    grads: Any,
    state: LionState,
    lr: jax.Array,
    cfg: OptimizerConfig,
    lr_multipliers: Optional[Any] = None,
) -> Tuple[Any, LionState]:
    decay_mask = _default_decay_mask(params)
    mult_tree = _match_lr_mult(params, lr_multipliers)
    step_next = state.step + jnp.int32(1)
    b1 = jnp.float32(cfg.beta1)
    b2 = jnp.float32(cfg.beta2)
    wd = jnp.float32(cfg.weight_decay)

    tdef = jax.tree_util.tree_structure(params)
    flat_p, _ = jax.tree_util.tree_flatten(params)
    flat_g, _ = jax.tree_util.tree_flatten(grads)
    flat_m, _ = jax.tree_util.tree_flatten(state.m)
    flat_wd, _ = jax.tree_util.tree_flatten(decay_mask)
    flat_mult, _ = jax.tree_util.tree_flatten(mult_tree)

    out_p, out_m = [], []
    for p, g, m, do_wd, mult in zip(flat_p, flat_g, flat_m, flat_wd, flat_mult):
        w = p.astype(jnp.float32)
        gf = g.astype(jnp.float32)
        mf = m.astype(jnp.float32)
        eff_lr = lr.astype(jnp.float32) * jnp.float32(mult)
        if do_wd and cfg.weight_decay > 0.0:
            w = w * (1.0 - eff_lr * wd)
        upd = jnp.sign(b1 * mf + (1.0 - b1) * gf)
        w_new = w - eff_lr * upd
        m_new = b2 * mf + (1.0 - b2) * gf
        out_p.append(w_new.astype(p.dtype))
        out_m.append(m_new.astype(m.dtype))

    return (
        jax.tree_util.tree_unflatten(tdef, out_p),
        LionState(
            step=step_next,
            skipped_steps=state.skipped_steps,
            m=jax.tree_util.tree_unflatten(tdef, out_m),
        ),
    )


# ---------------------------------------------------------------------------
# Unified Optimizer Interface
# ---------------------------------------------------------------------------

class OptimizerBundle:
    """Thin wrapper bundling ``init``, ``update``, and ``schedule``."""

    def __init__(
        self,
        cfg: OptimizerConfig,
        sched_cfg: Optional[SchedulerConfig] = None,
        lr_multipliers: Optional[Any] = None,
    ):
        self.cfg = cfg
        self.sched_cfg = sched_cfg or SchedulerConfig()
        self.lr_fn = build_schedule(cfg, self.sched_cfg)
        self.lr_multipliers = lr_multipliers

    def init(self, params: Any) -> Any:
        name = self.cfg.name
        if name == "adamw":
            return _adamw_init(params, self.cfg)
        if name == "muon":
            return _muon_init(params, self.cfg)
        if name == "adafactor":
            return _adafactor_init(params)
        if name == "lion":
            return _lion_init(params, self.cfg)
        raise ValueError(f"Unknown optimizer name: {name!r}")

    def _raw_update(self, params: Any, grads: Any, state: Any, lr: jax.Array) -> Tuple[Any, Any]:
        name = self.cfg.name
        if name == "adamw":
            return _adamw_update(params, grads, state, lr, self.cfg, self.lr_multipliers)
        if name == "muon":
            return _muon_update(params, grads, state, lr, self.cfg, self.lr_multipliers)
        if name == "adafactor":
            return _adafactor_update(params, grads, state, lr, self.cfg, self.lr_multipliers)
        if name == "lion":
            return _lion_update(params, grads, state, lr, self.cfg, self.lr_multipliers)
        raise ValueError(f"Unknown optimizer name: {name!r}")

    def update(
        self,
        params: Any,
        grads: Any,
        state: Any,
        *,
        lr_override: Optional[jax.Array] = None,
    ) -> Tuple[Any, Any, Dict[str, jax.Array]]:
        """Clip, guard against NaN/Inf gradients, and step optimizer state."""
        is_finite = tree_is_finite(grads)
        lr = lr_override if lr_override is not None else self.lr_fn(state.step)
        clipped, raw_norm = clip_by_global_norm(grads, self.cfg.max_grad_norm)

        if not self.cfg.skip_nonfinite_grads:
            new_p, new_s = self._raw_update(params, clipped, state, lr)
            return new_p, new_s, {"grad_norm": raw_norm, "lr": lr, "skipped": jnp.bool_(False)}

        def _do_step(_):
            return self._raw_update(params, clipped, state, lr)

        def _skip_step(_):
            skipped_state = state._replace(skipped_steps=state.skipped_steps + jnp.int32(1))
            return params, skipped_state

        new_p, new_s = jax.lax.cond(is_finite, _do_step, _skip_step, operand=None)
        return new_p, new_s, {
            "grad_norm": jnp.where(is_finite, raw_norm, jnp.float32(0.0)),
            "lr": lr,
            "skipped": ~is_finite,
        }


def build_optimizer(
    opt_cfg: OptimizerConfig,
    sched_cfg: Optional[SchedulerConfig] = None,
    lr_multipliers: Optional[Any] = None,
) -> OptimizerBundle:
    """Create a pure-JAX ``OptimizerBundle`` from configuration dataclasses."""
    return OptimizerBundle(opt_cfg, sched_cfg, lr_multipliers=lr_multipliers)
