"""Bit-identical row-ordered JAX sampler for TrillEngine.

Inspired by Basalt's row-independent kernel invariant: every row's logits
are transformed, filtered, and reduced strictly independently along the
vocabulary axis in float32, guaranteeing bitwise-identical greedy token
selection across arbitrary window widths (T=1 vs speculative T=K+1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import jax
import jax.numpy as jnp

_NEG_INF = -1.0e30


@dataclass(frozen=True)
class SamplingParams:
    """Sampling hyperparameters for a single generation request."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    max_tokens: int = 256
    stop_token_ids: Tuple[int, ...] = ()
    seed: Optional[int] = None  # None: a fresh random seed per request
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.temperature < math.inf):
            raise ValueError(f"temperature must be finite and >= 0.0, got {self.temperature}")
        if not math.isfinite(self.presence_penalty):
            raise ValueError(f"presence_penalty must be finite, got {self.presence_penalty}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        object.__setattr__(self, "top_k", min(self.top_k, 2**31 - 1))  # it travels as an int32
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError(f"min_p must be in [0.0, 1.0], got {self.min_p}")
        if self.max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0, got {self.max_tokens}")

    @property
    def is_greedy(self) -> bool:
        """True when decoding reduces to deterministic argmax."""
        return self.temperature <= 0.0 or self.top_k == 1


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class BatchedSamplingParams:
    """Vectorized per-row sampling parameters for static-shape JAX batches."""

    temperatures: jax.Array        # f32[B]
    top_ps: jax.Array              # f32[B]
    top_ks: jax.Array              # i32[B]
    min_ps: jax.Array              # f32[B]
    presence_penalties: jax.Array  # f32[B]

    def tree_flatten(self):
        return (
            (
                self.temperatures,
                self.top_ps,
                self.top_ks,
                self.min_ps,
                self.presence_penalties,
            ),
            None,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)

    @classmethod
    def from_list(cls, params_list: list[SamplingParams]) -> "BatchedSamplingParams":
        """Stack a list of SamplingParams into static JAX arrays."""
        return cls(
            temperatures=jnp.asarray([p.temperature for p in params_list], dtype=jnp.float32),
            top_ps=jnp.asarray([p.top_p for p in params_list], dtype=jnp.float32),
            top_ks=jnp.asarray([p.top_k for p in params_list], dtype=jnp.int32),
            min_ps=jnp.asarray([p.min_p for p in params_list], dtype=jnp.float32),
            presence_penalties=jnp.asarray(
                [p.presence_penalty for p in params_list], dtype=jnp.float32
            ),
        )

    @classmethod
    def single(cls, params: SamplingParams) -> "BatchedSamplingParams":
        return cls.from_list([params])


def build_presence_mask(token_ids: jax.Array, vocab_size: int) -> jax.Array:
    """Build a boolean presence mask [..., V] from observed token IDs.

    Negative token IDs (padding) are ignored.
    """
    ids = jnp.asarray(token_ids, dtype=jnp.int32)
    if ids.ndim == 1:
        mask = jnp.zeros((vocab_size,), dtype=jnp.bool_)
        valid = (ids >= 0) & (ids < vocab_size)
        safe_ids = jnp.where(valid, ids, 0)
        return mask.at[safe_ids].max(valid)

    def _row_mask(row_ids: jax.Array) -> jax.Array:
        mask = jnp.zeros((vocab_size,), dtype=jnp.bool_)
        valid = (row_ids >= 0) & (row_ids < vocab_size)
        safe_ids = jnp.where(valid, row_ids, 0)
        return mask.at[safe_ids].max(valid)

    return jax.vmap(_row_mask)(ids)


def _apply_presence_penalty_row(
    logits_row: jax.Array,
    presence_row: Optional[jax.Array],
    penalty: jax.Array,
) -> jax.Array:
    row = logits_row.astype(jnp.float32)
    if presence_row is None:
        return row
    present = presence_row.astype(jnp.float32) > 0.0
    return jnp.where(present, row - penalty.astype(jnp.float32), row)


def apply_presence_penalty(
    logits: jax.Array,
    presence_mask: Optional[jax.Array],
    penalty: float | jax.Array,
) -> jax.Array:
    """Subtract presence_penalty independently per row from seen tokens."""
    logits_f32 = logits.astype(jnp.float32)
    if presence_mask is None:
        return logits_f32
    pen = jnp.asarray(penalty, dtype=jnp.float32)
    if logits_f32.ndim == 1:
        return _apply_presence_penalty_row(logits_f32, presence_mask, pen)
    if pen.ndim == 0:
        pen_vec = jnp.broadcast_to(pen, (logits_f32.shape[0],))
    else:
        pen_vec = pen
    return jax.vmap(_apply_presence_penalty_row)(logits_f32, presence_mask, pen_vec)


def _argmax_row_deterministic(logits_row: jax.Array) -> jax.Array:
    """Deterministic lowest-index tie-breaking argmax over a single f32[V] row.

    Using strictly row-local reduction guarantees identical results regardless
    of surrounding rows or window width T.
    """
    row = logits_row.astype(jnp.float32)
    return jnp.argmax(row, axis=-1).astype(jnp.int32)


def _filter_logits_row(
    logits_row: jax.Array,
    temperature: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    min_p: jax.Array,
) -> jax.Array:
    """Filter a single f32[V] row strictly independently of other rows."""
    vocab_size = logits_row.shape[-1]
    row = logits_row.astype(jnp.float32)
    temp = temperature.astype(jnp.float32)
    safe_temp = jnp.where(temp > 0.0, temp, 1.0)
    scaled = row / safe_temp

    # 1. Sort once descending for both top_k and top_p (exact stable vocab index order).
    indices = jnp.arange(vocab_size, dtype=jnp.int32)
    neg_sorted_vals, sorted_idx = jax.lax.sort_key_val(-scaled, indices)
    sorted_vals = -neg_sorted_vals

    # 2. Apply top_k mask (top_k <= 0 or top_k >= V means keep all).
    use_top_k = (top_k > 0) & (top_k < vocab_size)
    rank = jnp.arange(vocab_size, dtype=jnp.int32)
    keep_k = (~use_top_k) | (rank < top_k)
    # Always keep rank 0.
    keep_k = keep_k | (rank == 0)
    sorted_vals_k = jnp.where(keep_k, sorted_vals, _NEG_INF)

    # 3. Apply min_p mask relative to max kept logit (p_i < min_p * max_p).
    max_val = sorted_vals_k[0]
    safe_min_p = jnp.clip(min_p.astype(jnp.float32), 0.0, 1.0)
    use_min_p = safe_min_p > 0.0
    min_p_thresh = max_val + jnp.log(jnp.where(use_min_p, safe_min_p, 1.0))
    keep_min_p = (~use_min_p) | (sorted_vals_k >= min_p_thresh) | (rank == 0)
    sorted_vals_km = jnp.where(keep_min_p, sorted_vals_k, _NEG_INF)

    # 4. Apply top_p nucleus mask over currently surviving sorted tokens.
    use_top_p = (top_p > 0.0) & (top_p < 1.0)
    shifted = sorted_vals_km - max_val
    exp_vals = jnp.where(sorted_vals_km > _NEG_INF * 0.5, jnp.exp(shifted), 0.0)
    denom = jnp.maximum(jnp.sum(exp_vals), 1e-30)
    probs_sorted = exp_vals / denom
    cumsum = jnp.cumsum(probs_sorted)
    # Keep smallest prefix whose cumulative probability reaches top_p.
    keep_p = (~use_top_p) | ((cumsum - probs_sorted) < top_p) | (rank == 0)
    sorted_vals_final = jnp.where(keep_p, sorted_vals_km, _NEG_INF)

    # 5. Scatter back to original vocab index ordering.
    out = jnp.full((vocab_size,), _NEG_INF, dtype=jnp.float32)
    out = out.at[sorted_idx].set(sorted_vals_final)
    return out


def _probs_row(
    logits_row: jax.Array,
    temperature: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    min_p: jax.Array,
    presence_row: Optional[jax.Array],
    presence_penalty: jax.Array,
) -> jax.Array:
    """Compute exact normalized f32[V] sampling distribution for one row."""
    vocab_size = logits_row.shape[-1]
    penalized = _apply_presence_penalty_row(logits_row, presence_row, presence_penalty)
    is_greedy = (temperature <= 0.0) | (top_k == 1)

    def _greedy_probs(_: None) -> jax.Array:
        tok = _argmax_row_deterministic(penalized)
        return jax.nn.one_hot(tok, vocab_size, dtype=jnp.float32)

    def _stochastic_probs(_: None) -> jax.Array:
        filtered = _filter_logits_row(penalized, temperature, top_k, top_p, min_p)
        max_val = jnp.max(filtered)
        exp_vals = jnp.where(filtered > _NEG_INF * 0.5, jnp.exp(filtered - max_val), 0.0)
        denom = jnp.sum(exp_vals)
        safe_probs = exp_vals / jnp.maximum(denom, 1e-30)
        fallback = jax.nn.one_hot(_argmax_row_deterministic(penalized), vocab_size, dtype=jnp.float32)
        return jnp.where(denom > 0.0, safe_probs, fallback)

    return jax.lax.cond(is_greedy, _greedy_probs, _stochastic_probs, operand=None)


def _sample_from_probs_row(probs: jax.Array, rng_key: jax.Array) -> jax.Array:
    """Deterministic inverse-CDF sample from normalized f32[V] probabilities."""
    u = jax.random.uniform(rng_key, shape=(), dtype=jnp.float32)
    cdf = jnp.cumsum(probs, axis=-1)
    # Match first index where cdf > u and prob > 0; fallback to argmax(probs) at edge u~1.
    valid = (cdf > u) & (probs > 0.0)
    any_valid = jnp.any(valid)
    cand = jnp.argmax(valid.astype(jnp.int32), axis=-1).astype(jnp.int32)
    fallback = jnp.argmax(probs, axis=-1).astype(jnp.int32)
    return jnp.where(any_valid, cand, fallback)


def _sample_single_row(
    logits_row: jax.Array,
    temperature: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    min_p: jax.Array,
    presence_penalty: jax.Array,
    rng_key: jax.Array,
    presence_row: Optional[jax.Array],
) -> Tuple[jax.Array, jax.Array]:
    """Sample one token + return its exact f32[V] distribution."""
    penalized = _apply_presence_penalty_row(logits_row, presence_row, presence_penalty)
    is_greedy = (temperature <= 0.0) | (top_k == 1)

    def _greedy(_: None) -> Tuple[jax.Array, jax.Array]:
        tok = _argmax_row_deterministic(penalized)
        return tok, jax.nn.one_hot(tok, logits_row.shape[-1], dtype=jnp.float32)

    def _stoch(_: None) -> Tuple[jax.Array, jax.Array]:
        probs = _probs_row(
            logits_row,
            temperature,
            top_k,
            top_p,
            min_p,
            presence_row,
            presence_penalty,
        )
        tok = _sample_from_probs_row(probs, rng_key)
        return tok, probs

    return jax.lax.cond(is_greedy, _greedy, _stoch, operand=None)


def compute_probs(
    logits: jax.Array,
    params: SamplingParams | BatchedSamplingParams,
    presence_mask: Optional[jax.Array] = None,
) -> jax.Array:
    """Compute row-independent sampling probabilities for logits [V] or [T, V]."""
    if isinstance(params, SamplingParams):
        temp = jnp.asarray(params.temperature, dtype=jnp.float32)
        top_k = jnp.asarray(params.top_k, dtype=jnp.int32)
        top_p = jnp.asarray(params.top_p, dtype=jnp.float32)
        min_p = jnp.asarray(params.min_p, dtype=jnp.float32)
        pen = jnp.asarray(params.presence_penalty, dtype=jnp.float32)
        if logits.ndim == 1:
            return _probs_row(logits, temp, top_k, top_p, min_p, presence_mask, pen)
        n = logits.shape[0]
        return jax.vmap(
            lambda r, pm: _probs_row(r, temp, top_k, top_p, min_p, pm, pen)
            if presence_mask is not None
            else _probs_row(r, temp, top_k, top_p, min_p, None, pen),
            in_axes=(0, 0) if presence_mask is not None else (0, None),
        )(logits, presence_mask if presence_mask is not None else jnp.zeros((n,), dtype=jnp.bool_))

    # BatchedSamplingParams
    if logits.ndim == 1:
        pm = presence_mask
        return _probs_row(
            logits,
            params.temperatures[0],
            params.top_ks[0],
            params.top_ps[0],
            params.min_ps[0],
            pm,
            params.presence_penalties[0],
        )
    if presence_mask is None:
        return jax.vmap(
            lambda r, t, k, p, mp, pen: _probs_row(r, t, k, p, mp, None, pen)
        )(
            logits,
            params.temperatures,
            params.top_ks,
            params.top_ps,
            params.min_ps,
            params.presence_penalties,
        )
    return jax.vmap(_probs_row)(
        logits,
        params.temperatures,
        params.top_ks,
        params.top_ps,
        params.min_ps,
        presence_mask,
        params.presence_penalties,
    )


def sample_greedy(
    logits: jax.Array,
    presence_mask: Optional[jax.Array] = None,
    presence_penalty: float | jax.Array = 0.0,
) -> jax.Array:
    """Bit-identical row-ordered greedy argmax for [V] or [T, V] logits."""
    pen = jnp.asarray(presence_penalty, dtype=jnp.float32)
    if logits.ndim == 1:
        row = _apply_presence_penalty_row(logits, presence_mask, pen)
        return _argmax_row_deterministic(row)

    def _row_fn(row: jax.Array, pm: Optional[jax.Array], p: jax.Array) -> jax.Array:
        return _argmax_row_deterministic(_apply_presence_penalty_row(row, pm, p))

    if pen.ndim == 0:
        pen_vec = jnp.broadcast_to(pen, (logits.shape[0],))
    else:
        pen_vec = pen

    if presence_mask is None:
        return jax.vmap(lambda r, p: _row_fn(r, None, p))(logits, pen_vec)
    return jax.vmap(_row_fn)(logits, presence_mask, pen_vec)


def sample_tokens(
    logits: jax.Array,
    params: SamplingParams | BatchedSamplingParams,
    rng_key: Optional[jax.Array] = None,
    presence_mask: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Sample token IDs and normalized f32 probabilities for [V] or [T, V] logits.

    Returns:
        (token_ids: i32[...] , probs: f32[..., V])
    """
    if isinstance(params, SamplingParams):
        if rng_key is None:
            rng_key = jax.random.PRNGKey(params.seed or 0)
        temp = jnp.asarray(params.temperature, dtype=jnp.float32)
        top_k = jnp.asarray(params.top_k, dtype=jnp.int32)
        top_p = jnp.asarray(params.top_p, dtype=jnp.float32)
        min_p = jnp.asarray(params.min_p, dtype=jnp.float32)
        pen = jnp.asarray(params.presence_penalty, dtype=jnp.float32)
        if logits.ndim == 1:
            return _sample_single_row(logits, temp, top_k, top_p, min_p, pen, rng_key, presence_mask)
        n = logits.shape[0]
        row_keys = jax.random.split(rng_key, n) if rng_key.ndim == 1 else rng_key
        if presence_mask is None:
            return jax.vmap(
                lambda r, k: _sample_single_row(r, temp, top_k, top_p, min_p, pen, k, None)
            )(logits, row_keys)
        return jax.vmap(
            lambda r, k, pm: _sample_single_row(r, temp, top_k, top_p, min_p, pen, k, pm)
        )(logits, row_keys, presence_mask)

    # BatchedSamplingParams
    if logits.ndim == 1:
        key = rng_key if rng_key is not None else jax.random.PRNGKey(0)
        return _sample_single_row(
            logits,
            params.temperatures[0],
            params.top_ks[0],
            params.top_ps[0],
            params.min_ps[0],
            params.presence_penalties[0],
            key,
            presence_mask,
        )
    n = logits.shape[0]
    if rng_key is None:
        row_keys = jax.random.split(jax.random.PRNGKey(0), n)
    elif rng_key.ndim == 1:
        row_keys = jax.random.split(rng_key, n)
    else:
        row_keys = rng_key
    if presence_mask is None:
        return jax.vmap(
            lambda r, t, k, p, mp, pen, rk: _sample_single_row(r, t, k, p, mp, pen, rk, None)
        )(
            logits,
            params.temperatures,
            params.top_ks,
            params.top_ps,
            params.min_ps,
            params.presence_penalties,
            row_keys,
        )
    return jax.vmap(_sample_single_row)(
        logits,
        params.temperatures,
        params.top_ks,
        params.top_ps,
        params.min_ps,
        params.presence_penalties,
        row_keys,
        presence_mask,
    )
