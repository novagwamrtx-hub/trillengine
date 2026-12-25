"""Exact on-device sampling, shared by plain decoding and every speculative path.

Sampling at temperature ``T`` is greedy decoding on noise-shifted logits::

    token(n) = argmax_v [ l_n(v) + T * G(seed, n, v) ]        v in the top-k / top-p / min-p support

where ``G`` is Gumbel(0, 1) noise (the Gumbel-max trick) that depends ONLY on the request seed, the
absolute position ``n`` of the token being produced, and the token id ``v``. Three things follow:

1. **Speculation stays lossless at any temperature.** The token at position ``n`` is a deterministic
   function of (target logits, noise), so verifying a draft chain or tree is the same "does the
   target's choice equal this child?" walk as in greedy decoding. Nodes of equal depth may share
   noise because an accepted path visits exactly one node per depth, and noise at different depths is
   independent. The drafter can never influence which token is emitted, only how many are emitted per
   step.
2. **Output does not depend on speculation.** The same seed gives the same text with speculation off,
   with a chain, or with a tree of any shape. That makes sampled speculation testable token by token.
3. **The drafter may look at the noise.** Adding the same ``T * G`` to the drafter's scores makes it
   guess the token the target is about to *draw*, not just the most likely one
   (:func:`couple_scores`). This is the shared-randomness coupling of Daliri, Musco & Suresh,
   "Coupling without Communication and Drafter-Invariant Speculative Decoding" (arXiv:2408.07978).

Everything here runs inside ``jax.jit`` with static shapes; sampling parameters are traced arrays, so
changing them never recompiles.
"""
from __future__ import annotations

from typing import NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

DEFAULT_CANDIDATES = 64
_NEG = -1.0e30


class SamplerState(NamedTuple):
    """Sampling parameters and penalty state of ONE request, as device arrays."""

    key: jax.Array               # u32[2], derived from the request seed only
    temperature: jax.Array       # f32[]; <= 0 means greedy
    top_k: jax.Array             # i32[]; <= 0 means off
    top_p: jax.Array             # f32[]; >= 1 means off
    min_p: jax.Array             # f32[]; <= 0 means off
    presence_penalty: jax.Array  # f32[]
    seen: jax.Array              # bool[V], tokens generated so far


def make_sampler_state(
    vocab_size: int,
    *,
    seed: int = 0,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
) -> SamplerState:
    return SamplerState(
        key=jax.random.PRNGKey(int(seed) & 0x7FFFFFFF),
        temperature=jnp.float32(temperature or 0.0),
        top_k=jnp.int32(min(max(int(top_k or 0), 0), 2**31 - 1)),
        top_p=jnp.float32(1.0 if top_p is None else top_p),
        min_p=jnp.float32(min_p or 0.0),
        presence_penalty=jnp.float32(presence_penalty or 0.0),
        seen=jnp.zeros((int(vocab_size),), dtype=jnp.bool_),
    )


def mark_seen(state: SamplerState, tokens: jax.Array, count: jax.Array) -> SamplerState:
    """Record the first ``count`` entries of ``tokens`` as generated."""
    v = state.seen.shape[0]
    idx = jnp.where(jnp.arange(tokens.shape[0]) < count, tokens, v)
    return state._replace(seen=state.seen.at[idx].set(True, mode="drop"))


# ---------------------------------------------------------------------------
# Noise and exact top-k
# ---------------------------------------------------------------------------

def _gumbel_from_hash(position_key: jax.Array, token_id: jax.Array) -> jax.Array:
    """Gumbel(0, 1) noise as a pure function of (position key, token id): one threefry block."""
    bits = jax.random.fold_in(position_key, token_id)[0]
    u = (bits >> 9).astype(jnp.float32) * jnp.float32(2.0**-23) + jnp.float32(2.0**-24)
    return -jnp.log(-jnp.log(u))


def position_gumbel(keys: jax.Array, positions: jax.Array, token_ids: jax.Array) -> jax.Array:
    """Noise ``G(seed, n, v)`` for ``token_ids`` ``[N, K]`` at absolute ``positions`` ``[N]``.

    ``keys`` is one request key ``u32[2]``, or one key per row ``u32[N, 2]``.
    """
    fold = jax.random.fold_in
    row_keys = jax.vmap(fold, in_axes=(0 if keys.ndim == 2 else None, 0))(keys, positions)
    return jax.vmap(jax.vmap(_gumbel_from_hash, in_axes=(None, 0)))(row_keys, token_ids)


def exact_top_k(x: jax.Array, k: int, *, block: int = 128) -> Tuple[jax.Array, jax.Array]:
    """``jax.lax.top_k(x, k)`` for ``[N, V]``, including its lowest-index-first tie order.

    At most ``k`` blocks can hold a top-``k`` element, and they are the ``k`` blocks with the largest
    maxima. So a cheap per-block max finds them, and only ``k * block`` values need sorting, not ``V``.
    """
    n, v = x.shape
    n_blocks = -(-v // block)
    if k >= n_blocks or v < 4 * k * block:
        return jax.lax.top_k(x, min(k, v))
    pad = n_blocks * block - v
    xb = jnp.pad(x, ((0, 0), (0, pad)), constant_values=-jnp.inf).reshape(n, n_blocks, block)
    _, picked = jax.lax.top_k(jnp.max(xb, axis=-1), k)
    # Ascending block order makes the second top_k break ties by lowest token id.
    picked = jnp.sort(picked, axis=-1)
    sub = jnp.take_along_axis(xb, picked[:, :, None], axis=1).reshape(n, k * block)
    vals, pos = jax.lax.top_k(sub, k)
    ids = jnp.take_along_axis(picked, pos // block, axis=1) * block + pos % block
    return vals, ids


# ---------------------------------------------------------------------------
# Row sampler
# ---------------------------------------------------------------------------

def _sample_row_full(
    row: jax.Array, pos_key: jax.Array, temperature: jax.Array, top_k: jax.Array, top_p: jax.Array, min_p: jax.Array
) -> jax.Array:
    """Reference path over the whole vocabulary, for supports wider than the candidate set."""
    v = row.shape[0]
    z = row / temperature
    best = jnp.max(z)
    floor = jnp.where(min_p > 0.0, best + jnp.log(jnp.maximum(min_p, 1e-30)), -jnp.inf)

    def _by_threshold(_: None) -> jax.Array:
        return z >= floor

    def _by_sort(_: None) -> jax.Array:
        neg_sorted, order = jax.lax.sort_key_val(-z, jnp.arange(v, dtype=jnp.int32), is_stable=True)
        zs = -neg_sorted
        rank = jnp.arange(v, dtype=jnp.int32)
        keep = ((top_k <= 0) | (rank < top_k)) & (zs >= floor)
        p = jnp.where(keep, jnp.exp(zs - best), 0.0)
        before = (jnp.cumsum(p) - p) / jnp.sum(p)
        keep = (keep & ((top_p >= 1.0) | (before < top_p))) | (rank == 0)
        return jnp.zeros((v,), dtype=jnp.bool_).at[order].set(keep)

    needs_sort = (top_p < 1.0) | ((top_k > 0) & (top_k < v))
    keep = jax.lax.cond(needs_sort, _by_sort, _by_threshold, None)
    noise = jax.vmap(_gumbel_from_hash, in_axes=(None, 0))(pos_key, jnp.arange(v, dtype=jnp.int32))
    return jnp.argmax(jnp.where(keep, z + noise, _NEG)).astype(jnp.int32)


def sample_rows(
    logits: jax.Array,          # [N, V]
    *,
    keys: jax.Array,            # u32[2] or u32[N, 2]
    positions: jax.Array,       # i32[N]: absolute position of the token each row produces
    temperature: jax.Array,     # f32[N]
    top_k: jax.Array,           # i32[N]
    top_p: jax.Array,           # f32[N]
    min_p: jax.Array,           # f32[N]
    candidates: int = DEFAULT_CANDIDATES,
) -> jax.Array:
    """Draw one token per row, exactly from the filtered softmax. Greedy rows cost one argmax.

    Filter order matches ``trill.runtime.sampler``: temperature, top-k, min-p, then top-p over what is
    left. The fast path only sorts ``candidates`` logits. It detects, per row, whether that set really
    contains the whole support, and sends the other rows through the full-vocabulary path.
    """
    n, v = logits.shape
    lf = logits.astype(jnp.float32)
    greedy = jnp.argmax(lf, axis=-1).astype(jnp.int32)
    hot = temperature > 0.0
    k = min(int(candidates), v)

    def _sampled(_: None) -> jax.Array:
        t = jnp.where(hot, temperature, 1.0)
        vals, ids = exact_top_k(lf, k)
        z = vals / t[:, None]
        best = z[:, :1]
        rank = jnp.arange(k, dtype=jnp.int32)[None, :]
        floor = jnp.where(min_p > 0.0, best[:, 0] + jnp.log(jnp.maximum(min_p, 1e-30)), -jnp.inf)[:, None]
        keep = ((top_k[:, None] <= 0) | (rank < top_k[:, None])) & (z >= floor)
        p = jnp.where(keep, jnp.exp(z - best), 0.0)

        # Probability mass that top-p is measured against. With top-k inside the candidate set it is the
        # candidates' own mass, otherwise the whole vocabulary above the min-p floor.
        topk_inside = (top_k > 0) & (top_k <= k)
        z_all = lf / t[:, None]
        mass_all = jnp.sum(jnp.where(z_all >= floor, jnp.exp(z_all - best), 0.0), axis=-1)
        mass = jnp.where(topk_inside, jnp.sum(p, axis=-1), mass_all)
        before = (jnp.cumsum(p, axis=-1) - p) / mass[:, None]
        below_floor = z[:, -1] < floor[:, 0]
        keep = (keep & ((top_p[:, None] >= 1.0) | (before < top_p[:, None]))) | (rank == 0)

        # Is anything outside the candidate set still in the support?
        complete = topk_inside | below_floor | ((top_k <= 0) & ~keep[:, -1]) | (k >= v)
        noise = position_gumbel(keys, positions, ids)
        pick = jnp.argmax(jnp.where(keep, z + noise, _NEG), axis=-1)
        fast = jnp.take_along_axis(ids, pick[:, None], axis=1)[:, 0].astype(jnp.int32)

        def _wide(_: None) -> jax.Array:
            row_keys = jax.vmap(jax.random.fold_in, in_axes=(0 if keys.ndim == 2 else None, 0))(keys, positions)

            def _one(args):
                row, pk, tt, tk, tp, mp, need, quick = args
                return jax.lax.cond(
                    need, lambda _: _sample_row_full(row, pk, tt, tk, tp, mp), lambda _: quick, None
                )

            return jax.lax.map(_one, (lf, row_keys, t, top_k, top_p, min_p, hot & ~complete, fast))

        drawn = jax.lax.cond(jnp.any(hot & ~complete), _wide, lambda _: fast, None)
        return jnp.where(hot, drawn, greedy)

    return jax.lax.cond(jnp.any(hot), _sampled, lambda _: greedy, None)


# ---------------------------------------------------------------------------
# One request: penalties, chains and trees
# ---------------------------------------------------------------------------

def _penalised(logits: jax.Array, state: SamplerState, path_ids: Optional[jax.Array]) -> jax.Array:
    """Subtract the presence penalty for generated tokens and for each row's own draft path.

    ``path_ids`` is ``[N, A]`` with ``-1`` padding: the draft tokens a row is conditioned on.
    """
    n, v = logits.shape

    def _apply(x: jax.Array) -> jax.Array:
        present = jnp.broadcast_to(state.seen[None, :], (n, v))
        if path_ids is not None:
            cols = jnp.where(path_ids >= 0, path_ids, v)
            present = present.at[jnp.arange(n)[:, None], cols].set(True, mode="drop")
        return jnp.where(present, x - state.presence_penalty, x)

    lf = logits.astype(jnp.float32)
    return jax.lax.cond(state.presence_penalty != 0.0, _apply, lambda x: x, lf)


def sample_nodes(
    logits: jax.Array,                      # [N, V]
    positions: jax.Array,                   # [N]: absolute position of the token each row produces
    state: SamplerState,
    *,
    path_ids: Optional[jax.Array] = None,   # [N, A], -1 padded
    candidates: int = DEFAULT_CANDIDATES,
) -> jax.Array:
    """The target's choice after every node of a chain or tree of one request."""
    n = logits.shape[0]
    full = lambda x: jnp.broadcast_to(x, (n,))  # noqa: E731
    return sample_rows(
        _penalised(logits, state, path_ids),
        keys=state.key,
        positions=positions,
        temperature=full(state.temperature),
        top_k=full(state.top_k),
        top_p=full(state.top_p),
        min_p=full(state.min_p),
        candidates=candidates,
    )


def sample_nodes_many(
    logits: jax.Array,                 # [B, N, V]
    positions: jax.Array,              # [B, N]
    states: Sequence[SamplerState],    # one per request
    *,
    path_ids: jax.Array,               # [B, N, A], -1 padded
    candidates: int = DEFAULT_CANDIDATES,
) -> jax.Array:
    """:func:`sample_nodes` for several requests in one call, ``[B, N]``.

    Rows are flattened rather than ``vmap``-ed: under ``vmap`` every ``lax.cond`` runs both of its branches, so
    the rare full-vocabulary path would run on every step.
    """
    b, n, v = logits.shape
    rows = jnp.concatenate([_penalised(logits[i], st, path_ids[i]) for i, st in enumerate(states)])
    per_row = lambda name: jnp.repeat(jnp.stack([getattr(st, name) for st in states]), n, axis=0)  # noqa: E731
    return sample_rows(
        rows,
        keys=per_row("key"),
        positions=positions.reshape(b * n),
        temperature=per_row("temperature"),
        top_k=per_row("top_k"),
        top_p=per_row("top_p"),
        min_p=per_row("min_p"),
        candidates=candidates,
    ).reshape(b, n)


def couple_scores(
    scores: jax.Array,      # [E, ..., C] drafter logits for C candidates at each of E positions
    cand_ids: jax.Array,    # [E, C]
    positions: jax.Array,   # [E]: absolute position each slot predicts
    state: SamplerState,
) -> jax.Array:
    """Show the drafter the noise the target will use. Returns ``scores`` unchanged when greedy."""
    noise = position_gumbel(state.key, positions, cand_ids)  # [E, C]
    noise = noise.reshape(noise.shape[0], *([1] * (scores.ndim - 2)), noise.shape[1])
    return scores + jnp.maximum(state.temperature, 0.0) * noise


def chain_path_ids(draft_ids: jax.Array) -> jax.Array:
    """``[K + 1, K]`` path ids for a linear draft: row ``j`` is conditioned on ``draft_ids[:j]``."""
    k = draft_ids.shape[0]
    rows = jnp.arange(k + 1, dtype=jnp.int32)[:, None]
    return jnp.where(jnp.arange(k, dtype=jnp.int32)[None, :] < rows, draft_ids[None, :], -1)


def tree_path_ids(tree_ids: jax.Array, ancestor_mask: jax.Array) -> jax.Array:
    """``[M, M]`` path ids for a tree whose ``ancestor_mask[u, a]`` marks ancestors-or-self of ``u``."""
    return jnp.where(ancestor_mask, tree_ids[None, :], -1)


def accept_chain(target_ids: jax.Array, draft_ids: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Walk a linear draft. Returns ``(tokens[K + 1], n_emit)``; entries at ``>= n_emit`` are zero."""
    k = draft_ids.shape[0]
    match = (target_ids[:k] == draft_ids).astype(jnp.int32)
    n_emit = jnp.sum(jnp.cumprod(match)) + 1
    toks = jnp.where(jnp.arange(k + 1) < n_emit, target_ids, 0)
    return toks.astype(jnp.int32), n_emit.astype(jnp.int32)


def clip_emitted(tokens: jax.Array, n_emit: jax.Array, limit: jax.Array, stop_ids: jax.Array) -> jax.Array:
    """End a step at the first terminator or after ``limit`` tokens, whichever comes first.

    The state then never consumes tokens the client does not receive, so a stored session ends exactly where
    the reply ends and the next turn can resume it. Cutting is free: noise depends on the position only.
    """
    k = tokens.shape[0]
    stops = jnp.any(tokens[:, None] == stop_ids[None, :], axis=1) & (jnp.arange(k) < n_emit)
    n_emit = jnp.where(jnp.any(stops), jnp.argmax(stops).astype(jnp.int32) + 1, n_emit)
    return jnp.minimum(n_emit, limit)


def accept_tree(
    target_ids: jax.Array,   # [M]: the target's choice after each node
    tree_ids: jax.Array,     # [M]
    parent_idx: jax.Array,   # [M], -1 at the root
    *,
    max_depth: int = 16,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Walk a draft tree by pointer doubling (no loop over depth).

    Returns ``(tokens[max_depth], nodes[max_depth], n_emit, next_anchor)``: ``nodes[:n_emit]`` is the
    accepted root-to-leaf path and ``tokens[i]`` the target's choice after ``nodes[i]``. Siblings must
    hold distinct tokens, which top-k candidate lists guarantee.
    """
    up = jnp.maximum(parent_idx, 0)
    ok = (parent_idx < 0) | (tree_ids == target_ids[up])
    dist = (parent_idx >= 0).astype(jnp.int32)
    hops = 1
    while hops < tree_ids.shape[0]:  # the tree may be deeper than max_depth
        up, ok, dist = up[up], ok & ok[up], dist + dist[up]
        hops *= 2
    steps = jnp.arange(max_depth, dtype=jnp.int32)
    hit = ok[None, :] & (dist[None, :] == steps[:, None])
    nodes = jnp.argmax(hit, axis=1).astype(jnp.int32)
    n_emit = jnp.minimum(jnp.sum(ok, dtype=jnp.int32), jnp.int32(max_depth))
    toks = jnp.where(steps < n_emit, target_ids[nodes], 0).astype(jnp.int32)
    return toks, nodes, n_emit, toks[n_emit - 1]


__all__ = [
    "DEFAULT_CANDIDATES",
    "SamplerState",
    "accept_chain",
    "accept_tree",
    "chain_path_ids",
    "clip_emitted",
    "couple_scores",
    "exact_top_k",
    "make_sampler_state",
    "mark_seen",
    "position_gumbel",
    "sample_nodes",
    "sample_nodes_many",
    "sample_rows",
    "tree_path_ids",
]
