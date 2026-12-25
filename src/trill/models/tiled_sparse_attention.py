"""Exact indexer-selected attention at any context length, with flat memory.

Qwen4 (QSA) and Mistral 5 (DSA) let every query attend to only the ~2048 past tokens its indexer scores
highest. The obvious implementation gathers those rows per query, which for a 512-token prefill chunk means
gigabytes of copied K/V. Here the selection is a boolean mask instead, applied inside a tiled online-softmax
loop over the untouched KV cache:

- nothing is gathered, so memory does not grow with the context;
- tiles behind the committed length are skipped, so a mostly empty cache costs nothing;
- while everything visible still fits the budget, scoring and sorting are skipped altogether.

Past tokens and the current window are kept apart. The window may be a prefill chunk, one decode token or a
speculative chain; nothing is written to the cache here, so rejected drafts leave no trace.
"""
from __future__ import annotations

from typing import Callable, List, Tuple, Union

import jax
import jax.numpy as jnp

_NEG = -1.0e30

# Per-token cache rows of all layers: one `[L, B, S, ...]` array, or a tuple with one `[L, 1, S, ...]` array per
# batch row. The tuple form lets several requests share a forward pass while each keeps its own buffers: only the
# tiles being read are joined, never whole caches.
CacheRows = Union[jax.Array, Tuple[jax.Array, ...]]


def _parts(rows: CacheRows) -> Tuple[jax.Array, ...]:
    return tuple(rows) if isinstance(rows, (tuple, list)) else (rows,)


def cache_shape(rows: CacheRows) -> Tuple[int, ...]:
    """Shape as if ``rows`` were a single ``[L, B, S, ...]`` array."""
    parts = _parts(rows)
    first = parts[0].shape
    return (first[0], sum(p.shape[1] for p in parts), *first[2:])


def read_rows(rows: CacheRows, layer: jax.Array | int, start: jax.Array | int, size: int) -> jax.Array:
    """Rows ``[start, start + size)`` of one layer as ``[B, size, ...]``, without copying the rest of the layer."""
    got = [
        jax.lax.dynamic_slice(p, (layer, 0, start) + (0,) * (p.ndim - 3), (1, p.shape[1], size, *p.shape[3:]))[0]
        for p in _parts(rows)
    ]
    return got[0] if len(got) == 1 else jnp.concatenate(got, axis=0)


def gather_rows(rows: CacheRows, layer: jax.Array | int, index: jax.Array) -> jax.Array:
    """Rows ``index`` ``[B, N]`` of one layer as ``[B, N, ...]``."""
    parts = _parts(rows)
    if len(parts) == 1:
        return parts[0][layer, jnp.arange(index.shape[0])[:, None], index]
    return jnp.stack([p[layer, 0, index[i]] for i, p in enumerate(parts)])


def topk_mask(score: Callable[[], jax.Array], visible: jax.Array, k: int) -> jax.Array:
    """Mark the ``k`` best visible entries of each row; ties go to the lower index.

    ``score`` is only evaluated when some row has more than ``k`` visible entries.
    """
    n = visible.shape[-1]
    if k >= n:
        return visible

    def _pick(_: None) -> jax.Array:
        s = jnp.where(visible, score().astype(jnp.float32), -jnp.inf).reshape(-1, n)
        vals, idx = jax.lax.top_k(s, k)
        cols = jnp.where(vals > -jnp.inf, idx, n)
        rows = jnp.arange(s.shape[0], dtype=jnp.int32)[:, None]
        return jnp.zeros(s.shape, dtype=jnp.bool_).at[rows, cols].set(True, mode="drop").reshape(visible.shape)

    fits = jnp.max(jnp.sum(visible, axis=-1, dtype=jnp.int32)) <= k
    return jax.lax.cond(fits, lambda _: visible, _pick, None)


def head_relu_scores(queries: jax.Array, keys: jax.Array) -> List[jax.Array]:
    """``relu(q_h . k)`` per indexer head: ``[B, T, H, D] x [B, N, D]`` gives ``H`` arrays ``[B, T, N]``.

    Heads are kept separate so the caller can weight and sum them without a ``[B, T, H, N]`` array.
    """
    return [
        jax.nn.relu(jnp.einsum("btd,bnd->btn", queries[:, :, h], keys, preferred_element_type=jnp.float32))
        for h in range(queries.shape[2])
    ]


def tiled_masked_attention(
    q: jax.Array,          # [B, T, Hkv, G, D], already multiplied by the attention scale
    k_cache: CacheRows,    # [L, B, S, Hkv, D]: the cache of ALL layers, see below
    v_cache: CacheRows,    # [L, B, S, Hkv, D]
    layer: jax.Array | int,
    past_mask: jax.Array,  # [B, T, S // ratio]: may this query read this group of past tokens?
    n_past: jax.Array,     # [B]: committed tokens; later cache slots are stale and ignored
    k_new: jax.Array,      # [B, T, Hkv, D]: the current window, not in the cache yet
    v_new: jax.Array,
    win_mask: jax.Array,   # [B, T, T]: may query j read window token i?
    *,
    ratio: int = 1,
    tile: int = 2048,
) -> jax.Array:
    """Softmax attention over masked past + masked window. Returns ``[B, T, Hkv, G, D]`` in float32.

    Takes the stacked cache plus a layer index, because ``k_cache[layer]`` would copy the layer's whole
    capacity (256 MiB for Qwen4 at 256K) before the first tile is read.
    """
    s = cache_shape(k_cache)[2]
    tile = min(int(tile), s)
    if s % tile or tile % ratio:
        raise ValueError(f"cache length {s} must be a multiple of tile {tile}, and tile of ratio {ratio}")

    wm = win_mask[:, :, None, None, :]
    sc = jnp.where(wm, jnp.einsum("bthgd,bshd->bthgs", q, k_new.astype(jnp.float32)), _NEG)
    m = jnp.max(sc, axis=-1, keepdims=True)
    e = jnp.where(wm, jnp.exp(sc - m), 0.0)
    l = jnp.sum(e, axis=-1, keepdims=True)  # noqa: E741
    o = jnp.einsum("bthgs,bshd->bthgd", e, v_new.astype(jnp.float32))

    q_bf = q.astype(jnp.bfloat16)
    n_tiles = (jnp.max(n_past) + tile - 1) // tile
    groups = tile // ratio

    def _body(state):
        i, m_acc, l_acc, o_acc = state
        start = i * tile
        k_t = read_rows(k_cache, layer, start, tile).astype(jnp.bfloat16)
        v_t = read_rows(v_cache, layer, start, tile).astype(jnp.bfloat16)
        ok = jax.lax.dynamic_slice_in_dim(past_mask, i * groups, groups, axis=2)
        ok = jnp.repeat(ok, ratio, axis=2) if ratio > 1 else ok
        ok = ok & ((start + jnp.arange(tile, dtype=jnp.int32))[None, None, :] < n_past[:, None, None])
        ok = ok[:, :, None, None, :]

        sc_t = jnp.einsum("bthgd,bshd->bthgs", q_bf, k_t, preferred_element_type=jnp.float32)
        sc_t = jnp.where(ok, sc_t, _NEG)
        m_new = jnp.maximum(m_acc, jnp.max(sc_t, axis=-1, keepdims=True))
        keep = jnp.exp(m_acc - m_new)
        e_t = jnp.where(ok, jnp.exp(sc_t - m_new), 0.0)
        o_t = jnp.einsum("bthgs,bshd->bthgd", e_t.astype(jnp.bfloat16), v_t, preferred_element_type=jnp.float32)
        return i + 1, m_new, l_acc * keep + jnp.sum(e_t, axis=-1, keepdims=True), o_acc * keep + o_t

    _, _, l, o = jax.lax.while_loop(lambda st: st[0] < n_tiles, _body, (jnp.int32(0), m, l, o))
    return o / jnp.maximum(l, 1e-12)


__all__ = [
    "CacheRows",
    "cache_shape",
    "gather_rows",
    "head_relu_scores",
    "read_rows",
    "tiled_masked_attention",
    "topk_mask",
]
