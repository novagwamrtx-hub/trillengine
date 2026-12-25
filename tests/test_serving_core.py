"""Serving-core tests: exact sampling, prefix reuse and long-context sparse attention.

The attention kernels are compared with ``attention_oracles.py``, a float64 numpy transcription of the reference
model sources that was written without looking at the JAX implementation.
"""
from __future__ import annotations

import dataclasses
import functools
import gc
import threading
import time
import weakref
from types import SimpleNamespace

import attention_oracles as oracle
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.models import mistral5_turbo, qwen4_turbo
from trill.models.mistral5 import Mistral5Config
from trill.runtime import device_sampling as ds
from trill.runtime import prefix_sessions as ps
from trill.runtime.sampler import SamplingParams, compute_probs


# ---------------------------------------------------------------------------
# Exact sampling
# ---------------------------------------------------------------------------

def _sample_many(logits: np.ndarray, sp: SamplingParams, n: int, *, candidates: int, seed: int = 5) -> np.ndarray:
    full = lambda x, dt: jnp.full((n,), x, dt)  # noqa: E731
    return np.asarray(
        jax.jit(ds.sample_rows, static_argnames=("candidates",))(
            jnp.broadcast_to(jnp.asarray(logits, jnp.float32), (n, logits.size)),
            keys=jax.random.PRNGKey(seed),
            positions=jnp.arange(n, dtype=jnp.int32),
            temperature=full(sp.temperature, jnp.float32),
            top_k=full(sp.top_k, jnp.int32),
            top_p=full(sp.top_p, jnp.float32),
            min_p=full(sp.min_p, jnp.float32),
            candidates=candidates,
        )
    )


@pytest.mark.parametrize("levels", [3, 50, 10**6])
def test_exact_top_k_matches_lax_including_tie_order(levels: int) -> None:
    rng = np.random.default_rng(levels)
    x = jnp.asarray(rng.integers(0, levels, size=(6, 20000)).astype(np.float32))
    for k in (1, 20):
        got, want = ds.exact_top_k(x, k), jax.lax.top_k(x, k)
        np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(want[0]))
        np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(want[1]))


@pytest.mark.parametrize(
    "sp,candidates",
    [
        (SamplingParams(temperature=0.7, top_k=20, top_p=0.95), 64),            # the server's defaults
        (SamplingParams(temperature=1.0), 64),                                   # no filter: full-vocabulary path
        (SamplingParams(temperature=1.0, top_p=0.9), 16),                        # nucleus wider than the candidates
        (SamplingParams(temperature=0.8, min_p=0.05), 64),
        (SamplingParams(temperature=1.2, top_k=100, top_p=0.8, min_p=0.02), 32),
    ],
)
def test_sample_rows_draws_from_the_exact_filtered_distribution(sp: SamplingParams, candidates: int) -> None:
    n, v = 40000, 300
    logits = np.random.default_rng(0).normal(size=v) * 2.0
    p = np.asarray(compute_probs(jnp.asarray(logits, jnp.float32), sp), dtype=np.float64)
    p /= p.sum()
    counts = np.bincount(_sample_many(logits, sp, n, candidates=candidates), minlength=v)
    assert counts[p == 0].sum() == 0, "sampled a token outside the support"
    # Compare with what an exact sampler of the same size does, instead of a hand-picked tolerance.
    ref = [0.5 * np.abs(np.random.default_rng(s).multinomial(n, p) / n - p).sum() for s in range(8)]
    assert 0.5 * np.abs(counts / n - p).sum() < 1.35 * max(ref)


def test_narrow_and_full_candidate_sets_pick_the_same_tokens() -> None:
    logits = np.random.default_rng(1).normal(size=400) * 1.5
    for sp in (SamplingParams(temperature=1.0, top_p=0.9), SamplingParams(temperature=0.9, top_k=50, min_p=0.01)):
        np.testing.assert_array_equal(
            _sample_many(logits, sp, 300, candidates=8), _sample_many(logits, sp, 300, candidates=400)
        )


def _toy_logits(prefix_token: jax.Array, position: jax.Array, v: int) -> jax.Array:
    """A deterministic "language model": the next-token logits depend on the last token and the position."""
    return jax.random.normal(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(99), prefix_token), position), (v,)) * 2.5


@pytest.mark.parametrize("temperature,penalty", [(0.0, 0.0), (0.8, 0.0), (0.8, 1.5)])
def test_speculation_never_changes_the_output(temperature: float, penalty: float) -> None:
    """Chains and random trees must reproduce plain sampling token by token, at any temperature."""
    v, start, total = 24, 7, 60
    state0 = ds.make_sampler_state(v, seed=3, temperature=temperature, top_k=12, top_p=0.95, presence_penalty=penalty)
    lm = jax.jit(jax.vmap(lambda t, p: _toy_logits(t, p, v)))
    choose = jax.jit(lambda lg, pos, st, path: ds.sample_nodes(lg, pos, st, path_ids=path))

    plain, state, cur = [], state0, 5
    for i in range(total):
        pos = jnp.asarray([start + i], jnp.int32)
        tok = choose(lm(jnp.asarray([cur]), pos), pos + 1, state, jnp.full((1, 1), -1))
        state = ds.mark_seen(state, tok, jnp.int32(1))
        cur = int(tok[0])
        plain.append(cur)

    rng = np.random.default_rng(0)
    for shape in ("chain", "tree"):
        out, state, cur, accepted = [], state0, 5, 0
        while len(out) < total:
            base = start + len(out)
            if shape == "chain":
                # Draft the true continuation with some mistakes, so every accept length occurs.
                draft = [t if rng.random() < 0.7 else int(rng.integers(v)) for t in (plain + [0] * 8)[len(out) : len(out) + 6]]
                ids = jnp.asarray([cur, *draft], jnp.int32)
                pos = base + jnp.arange(7, dtype=jnp.int32)
                target = choose(lm(ids, pos), pos + 1, state, ds.chain_path_ids(ids[1:]))
                toks, n = ds.accept_chain(target, ids[1:])
            else:
                m, ids, parent, depth = 12, [cur], [-1], [0]
                while len(ids) < m:
                    u = int(rng.integers(len(ids)))
                    used = {ids[c] for c in range(1, len(ids)) if parent[c] == u}
                    want = (plain + [0] * 20)[len(out) + depth[u]]
                    tok = want if rng.random() < 0.6 and want not in used else int(rng.integers(v))
                    if tok in used:
                        continue
                    ids.append(tok), parent.append(u), depth.append(depth[u] + 1)
                mask = np.zeros((m, m), bool)
                for u in range(m):
                    a = u
                    while a >= 0:
                        mask[u, a] = True
                        a = parent[a]
                mask[:, 0] = False  # the anchor is already marked as seen
                ids_j, pos = jnp.asarray(ids, jnp.int32), base + jnp.asarray(depth, jnp.int32)
                target = choose(lm(ids_j, pos), pos + 1, state, ds.tree_path_ids(ids_j, jnp.asarray(mask)))
                toks, _, n, _ = ds.accept_tree(target, ids_j, jnp.asarray(parent, jnp.int32), max_depth=16)
            state = ds.mark_seen(state, toks, n)
            new = [int(t) for t in np.asarray(toks)[: int(n)]]
            accepted += len(new) - 1
            out += new
            cur = out[-1]
        assert out[:total] == plain, shape
        assert accepted > 10, "the drafts were never accepted, so nothing was tested"


def test_accept_tree_matches_a_plain_walk_on_deep_trees() -> None:
    """Also when the tree is deeper than the number of tokens a step may emit."""
    rng, size = np.random.default_rng(1), 24
    for max_depth in (1, 2, 3, 5, 8, 16, 30):
        accept, deepest = jax.jit(functools.partial(ds.accept_tree, max_depth=max_depth)), 0
        for _ in range(40):
            parent = [-1] + [max(0, i - 1 - int(rng.integers(4) == 0)) for i in range(1, size)]
            children = [[c for c in range(size) if parent[c] == u] for u in range(size)]
            target = [int(rng.choice(kids)) if kids and rng.random() < 0.95 else 99 for kids in children]  # node u holds token u
            path = [0]
            while len(path) < max_depth and target[path[-1]] != 99:
                path.append(target[path[-1]])
            toks, nodes, n, last = accept(jnp.asarray(target), jnp.arange(size), jnp.asarray(parent))
            n = int(n)
            assert [int(u) for u in nodes[:n]] == path
            assert [int(t) for t in toks[:n]] == [target[u] for u in path] and int(last) == target[path[-1]]
            deepest = max(deepest, len(path))
        assert deepest >= min(max_depth, 12), "no deep path occurred, so this proved nothing"


def test_showing_the_drafter_the_noise_raises_acceptance() -> None:
    """A drafter that sees the target's noise predicts the drawn token more often than top-1 does."""
    rng = np.random.default_rng(2)
    n, v = 4000, 64
    target = jnp.asarray(rng.normal(size=(n, v)) * 1.5, jnp.float32)
    drafter = target + jnp.asarray(rng.normal(size=(n, v)) * 0.4, jnp.float32)
    state = ds.make_sampler_state(v, seed=11, temperature=1.0)
    pos = jnp.arange(n, dtype=jnp.int32)
    ids = jnp.broadcast_to(jnp.arange(v, dtype=jnp.int32), (n, v))
    drawn = ds.sample_nodes(target, pos, state)
    blind = float(jnp.mean(jnp.argmax(drafter, -1) == drawn))
    coupled = float(jnp.mean(jnp.argmax(ds.couple_scores(drafter, ids, pos, state), -1) == drawn))
    assert coupled > 2.0 * blind, (blind, coupled)
    greedy = ds.make_sampler_state(v, seed=11, temperature=0.0)
    np.testing.assert_array_equal(np.asarray(ds.couple_scores(drafter, ids, pos, greedy)), np.asarray(drafter))


# ---------------------------------------------------------------------------
# Prefix store
# ---------------------------------------------------------------------------

class _ToyOps:
    """State = a linear log that rewinds for free, and a running hash that does not."""

    def snapshot(self, state):
        return {"hash": jnp.array(state["hash"], copy=True)}

    def restore(self, state, snap, length):
        return {"log": state["log"], "hash": jnp.array(snap["hash"], copy=True), "n": length}

    def clone(self, state):
        return {"log": np.array(state["log"]), "hash": jnp.array(state["hash"], copy=True), "n": state["n"]}


def _consume(state, tokens):
    # The log is mutated in place on purpose: two sessions that share a buffer would corrupt each other.
    log = state["log"] if isinstance(state["log"], np.ndarray) else np.array(state["log"])
    h, n = int(state["hash"]), int(state["n"])
    for t in tokens:
        log[n] = t
        n += 1
        h = (h * 31 + int(t) + 1) % 1_000_003
    return {"log": log, "hash": jnp.int32(h), "n": n}


def _fresh():
    return {"log": np.zeros(4096, np.int32), "hash": jnp.int32(0), "n": 0}


def _run_turn(store: ps.PrefixStore, prompt: list[int], reply: list[int]) -> ps.Lease:
    """What the engine does for one request, with the state checked against a cold run."""
    lease = store.acquire(prompt)
    state, done, ckpts = lease.state or _fresh(), lease.reused, list(lease.checkpoints)
    if lease.branch_at is not None and lease.branch_at > done:
        state = _consume(state, prompt[done : lease.branch_at])
        done = lease.branch_at
        ckpts.append(store.checkpoint(state, done, ps.BRANCH, has_logits=True))
    state = _consume(state, prompt[done:])
    ckpts.append(store.checkpoint(state, len(prompt), ps.TURN, has_logits=True))
    state = _consume(state, reply)
    cold = _consume(_fresh(), prompt + reply)
    assert int(state["hash"]) == int(cold["hash"]) and state["n"] == cold["n"]
    np.testing.assert_array_equal(state["log"][: state["n"]], cold["log"][: cold["n"]])
    store.release(prompt + reply, state, ckpts)
    return lease


def test_prefix_store_resumes_chats_branches_and_edits() -> None:
    store = ps.PrefixStore(_ToyOps(), min_branch=8)
    system = list(range(100, 160))
    p1 = system + [1, 2, 3]
    assert _run_turn(store, p1, [900, 901, 902, 11, 12]).reused == 0
    # Next turn: the client dropped the reasoning tokens 900-902, so the prefix ends at the last prompt.
    p2 = p1 + [11, 12, 4, 5]
    lease = _run_turn(store, p2, [13, 14])
    assert lease.reused == len(p1)
    # Next turn: the reply was kept verbatim, so the whole session is reused.
    p3 = p2 + [13, 14, 6]
    assert _run_turn(store, p3, [15]).reused == len(p2) + 2
    # Asking the same thing again needs no prefill at all.
    again = _run_turn(store, p3, [16])
    assert again.ready and again.reused == len(p3)

    # A second conversation shares only the system prompt: nothing to resume yet, but the branch is noted...
    other = _run_turn(store, system + [50, 51], [17])
    assert other.reused == 0 and other.branch_at == len(system)
    # ...so a third one starts right behind it, and the first conversation is still intact.
    third = _run_turn(store, system + [60, 61, 62], [18])
    assert third.reused == len(system)
    assert _run_turn(store, p3 + [16, 70], [19]).reused == len(p3) + 1


def test_prefix_store_random_conversations_always_match_a_cold_run() -> None:
    rng = np.random.default_rng(4)
    store = ps.PrefixStore(_ToyOps(), max_sessions=3, min_branch=4)
    chats = [[int(x) for x in rng.integers(0, 3, size=20)] for _ in range(5)]
    for _ in range(150):
        i = int(rng.integers(len(chats)))
        if rng.random() < 0.15:
            chats[i] = chats[int(rng.integers(len(chats)))][: int(rng.integers(5, 40))]  # fork or edit
        prompt = chats[i] + [int(x) for x in rng.integers(0, 3, size=int(rng.integers(1, 6)))]
        reply = [int(x) for x in rng.integers(0, 3, size=int(rng.integers(0, 6)))]
        _run_turn(store, prompt, reply)
        chats[i] = (prompt + reply if rng.random() < 0.5 else prompt)[:600]
    st = store.stats()
    assert st["sessions"] <= 3 and st["evictions"] > 0
    assert 0.5 < st["hit_rate"] <= 1.0


def test_prefix_store_spills_to_host_and_respects_its_budget() -> None:
    ops = _ToyOps()
    one = ps.tree_bytes(_fresh())
    store = ps.PrefixStore(ops, max_sessions=1, host_bytes=2 * one + 200)
    for base in (1000, 2000, 3000, 4000):
        _run_turn(store, list(range(base, base + 30)), [5])
    st = store.stats()
    assert st["sessions"] == 1 and st["host_sessions"] == 2  # the oldest one is gone
    assert _run_turn(store, list(range(2000, 2030)) + [5, 6], [7]).reused == 31
    assert _run_turn(store, list(range(1000, 1030)) + [5, 6], [7]).reused == 0

    free = [0]
    store.host_bytes = 0
    store.make_room(10, lambda: free[0] if store.stats()["sessions"] else 100)
    assert store.stats()["sessions"] == 0


def test_prefix_store_does_not_sacrifice_everything_for_one_huge_session() -> None:
    one = ps.tree_bytes(_fresh())
    for host in (0, 10 * one):
        store = ps.PrefixStore(_ToyOps(), max_bytes=4 * one, host_bytes=host)
        for base in (1000, 2000, 3000):
            _run_turn(store, list(range(base, base + 30)), [5])
        huge = _consume({"log": np.zeros(5 * 4096, np.int32), "hash": jnp.int32(0), "n": 0}, range(40))
        store.release(list(range(40)), huge, [])
        assert store.stats()["sessions"] == 3 and store.stats()["host_sessions"] == int(host > 0)
        for base in (1000, 2000, 3000):
            assert _run_turn(store, [*range(base, base + 30), 5, 6], [7]).reused == 31
    # A session that only fits without its older checkpoints keeps the newest, which is what the next turn needs.
    tight = ps.PrefixStore(_ToyOps(), max_bytes=one + 4)
    _run_turn(tight, list(range(30)), [1])
    _run_turn(tight, [*range(30), 1, 2], [3])
    assert [c.length for c in tight._sessions[0].checkpoints] == [32]


def test_prefix_store_never_evicts_the_session_it_is_about_to_resume() -> None:
    store = ps.PrefixStore(_ToyOps(), max_sessions=1, host_bytes=int(1.5 * ps.tree_bytes(_fresh())))
    first = list(range(1000, 1030))
    _run_turn(store, first, [5])
    _run_turn(store, first + [5, 6, 7], [8])
    _run_turn(store, list(range(2000, 2030)), [5])
    assert [s.on_host for s in store._sessions] == [True, False] or [s.on_host for s in store._sessions] == [False, True]
    # Going back to the first turn needs a copy. No memory is free, so the other session leaves the device for the
    # host, where there is only room for one of the two.
    lease = store.acquire(first + [99], lambda: 0)
    assert lease.reused == len(first)
    assert int(_consume(lease.state, [99])["hash"]) == int(_consume(_fresh(), first + [99])["hash"])


def test_prefix_store_makes_room_for_sessions_that_return_from_the_host() -> None:
    one = ps.tree_bytes(_fresh())
    store = ps.PrefixStore(_ToyOps(), max_sessions=2, host_bytes=10 * one)
    for base in (1000, 2000, 3000):
        _run_turn(store, list(range(base, base + 30)), [5])
    assert store.stats()["sessions"] == 2 and store.stats()["host_sessions"] == 1
    room = lambda: 100 if store.stats()["sessions"] == 2 else one  # noqa: E731
    lease = store.acquire([*range(1000, 1030), 5, 6], room)
    assert lease.reused == 31 and store.stats()["sessions"] == 1, "an idle session had to leave the device first"
    # If it does not fit after all, the conversation is still there afterwards.
    _run_turn(store, list(range(4000, 4030)), [5])
    waiting = next(s for s in store._sessions if s.on_host)
    allocate = store.allocate

    def full(*args, **kw):
        raise RuntimeError("RESOURCE_EXHAUSTED: device full")

    store.allocate = full
    with pytest.raises(RuntimeError, match="device full"):
        store.acquire([*waiting.tokens, 9])
    store.allocate = allocate
    assert store.acquire([*waiting.tokens, 9]).reused == waiting.tokens.size


def test_prefix_store_drops_what_the_host_cannot_take(monkeypatch) -> None:
    store = ps.PrefixStore(_ToyOps(), max_sessions=1, host_bytes=1 << 30)

    def fail(tree):
        raise MemoryError("host")

    monkeypatch.setattr(ps.jax, "device_get", fail)
    for base in (1000, 2000):
        _run_turn(store, list(range(base, base + 30)), [5])
    assert store.stats()["sessions"] == 1 and store.stats()["host_sessions"] == 0
    assert _run_turn(store, [*range(2000, 2030), 5, 6], [7]).reused == 31


def test_prefix_store_evicts_when_memory_is_too_fragmented() -> None:
    store = ps.PrefixStore(_ToyOps())
    for base in (1000, 2000, 3000):
        _run_turn(store, list(range(base, base + 30)), [5])

    def make(fits: int = 1, error: str = "RESOURCE_EXHAUSTED: Error allocating device buffer") -> str:
        if store.stats()["sessions"] > fits:
            raise RuntimeError(error)
        return "state"

    with pytest.raises(RuntimeError, match="something else"):
        store.allocate(lambda: make(error="something else"), 0, lambda: None)
    assert store.stats()["sessions"] == 3
    assert store.allocate(make, 0, lambda: None) == "state" and store.stats()["sessions"] == 1
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):  # does not help, and must not loop forever
        store.allocate(lambda: make(fits=-1), 0, lambda: None)


# ---------------------------------------------------------------------------
# Sparse attention beyond the indexer budget
# ---------------------------------------------------------------------------

def _identity_projection(monkeypatch: pytest.MonkeyPatch, module, name: str) -> None:
    """Feed projections in directly, so the comparison is about attention and not weight quantisation."""
    monkeypatch.setattr(module, name, lambda x, w, **_: w(x) if callable(w) else x)


def test_qwen4_long_context_attention_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    _identity_projection(monkeypatch, qwen4_turbo, "_w8_matmul")
    rng = np.random.default_rng(0)
    total, cap, budget = 75, 96, 16  # 4 of up to 18 complete groups per query
    proj = rng.normal(size=(total, 9856)).astype(np.float32)
    norms = [rng.normal(size=n).astype(np.float32) * 0.2 for n in (256, 256, 128, 128)]
    qw = qwen4_turbo.QSAWeights(None, None, *(jnp.asarray(n) for n in norms))
    qg = proj[:, :8192].reshape(total, 16, 512)
    want, chosen = oracle.qwen4_qsa_oracle(
        qg[:, :, :256], qg[:, :, 256:].reshape(total, 4096), proj[:, 8192:8704].reshape(total, 2, 256),
        proj[:, 8704:9216].reshape(total, 2, 256), proj[:, 9216:9728].reshape(total, 4, 128), proj[:, 9728:],
        *norms, budget=budget,
    )
    assert max(len(c) for c in chosen) <= budget + 3 < total

    def layer(x, cache, start, valid, write):
        n = x.shape[0]
        return qwen4_turbo._apply_qsa_layer_long(
            x[None], qw, *cache, 1, (start + jnp.arange(n, dtype=jnp.int32))[None], start[None], valid[None],
            budget=budget, write_kv=write, tile=32,
        )

    layer = jax.jit(layer, static_argnums=4)
    # Three stacked layers, using the middle one: the others must stay untouched.
    cache = tuple(jnp.zeros((3, 1, *s), jnp.float32) for s in ((cap, 2, 256), (cap, 2, 256), (cap, 128), (cap // 4, 128)))
    pos, got = 0, np.zeros_like(want)
    # Padded prefill chunks, single tokens, and 8-token drafts of which only some are accepted.
    for kind, n in [("chunk", 13), ("chunk", 16), ("one", 1), ("one", 1), ("draft", 3), ("draft", 8), ("one", 1), ("draft", 1), ("draft", 6), ("chunk", 16), ("chunk", 9)]:
        width = {"chunk": 16, "one": 1, "draft": 8}[kind]
        window = np.zeros((width, 9856), np.float32)
        window[: min(width, total - pos)] = proj[pos : pos + width]
        if kind == "draft":
            window[n:] = rng.normal(size=(width - n, 9856))  # rejected tail
            out, same, new = layer(jnp.asarray(window), cache, jnp.int32(pos), jnp.ones(width, bool), False)
            assert all(a is b or np.array_equal(a, b) for a, b in zip(same, cache))
            rows = pos + np.arange(n)
            groups = np.arange(pos // 4, (pos + n) // 4)
            kv = [np.array(c) for c in cache]
            for buf, entry in zip(kv[:3], new[:3]):
                buf[1, 0, rows] = np.asarray(entry)[0, :n]
            kv[3][1, 0, groups] = np.asarray(new[3])[0, : len(groups)]
            cache = tuple(jnp.asarray(c) for c in kv)
        else:
            out, cache, _ = layer(jnp.asarray(window), cache, jnp.int32(pos), jnp.arange(width) < n, True)
        got[pos : pos + n] = np.asarray(out, np.float32)[0, :n]
        pos += n
    assert pos == total
    assert not any(np.any(np.asarray(c)[[0, 2]]) for c in cache)
    err = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
    assert err.max() < 0.02, f"worst query {err.argmax()}: {err.max():.4f}"


@pytest.mark.parametrize("tokens,width", [(64, 64), (150, 192), (1, 64)])
def test_qwen4_chunked_recurrent_prefill_matches_the_token_loop(monkeypatch: pytest.MonkeyPatch, tokens: int, width: int) -> None:
    _identity_projection(monkeypatch, qwen4_turbo, "_w8_matmul")
    rng = np.random.default_rng(tokens)
    # Neighbouring tokens with similar keys are the hard case for the triangular solve.
    x = np.repeat(rng.normal(size=(1, width // 8, 12352)), 8, axis=1) + 0.3 * rng.normal(size=(1, width, 12352))
    gw = qwen4_turbo.GDNWeights(
        None, jnp.asarray(rng.normal(size=(8192, 4)), jnp.float32), jnp.asarray(rng.normal(size=32) - 3, jnp.float32),
        jnp.asarray(rng.normal(size=32) * 0.5, jnp.float32), jnp.ones((128,), jnp.float32), None,
    )
    state = jnp.asarray(rng.normal(size=(1, 32, 128, 128)), jnp.float32)
    conv = jnp.asarray(rng.normal(size=(1, 8192, 3)), jnp.float32)
    run = lambda loop: qwen4_turbo._apply_gdn_layer(  # noqa: E731
        jnp.asarray(x, jnp.float32), gw, state, conv, (jnp.arange(width) < tokens)[None], return_cand=loop)
    (out, ssm, cv, _, _), (out_l, ssm_l, cv_l, _, _) = run(False), run(True)
    np.testing.assert_allclose(np.asarray(ssm), np.asarray(ssm_l), atol=2e-5 * float(jnp.max(jnp.abs(ssm_l))))
    # The layer rounds its output to bfloat16, so the last bit (1/128 relative) may differ.
    np.testing.assert_allclose(np.asarray(out, np.float32)[:, :tokens], np.asarray(out_l, np.float32)[:, :tokens], rtol=0.008, atol=1e-3)
    np.testing.assert_array_equal(np.asarray(cv), np.asarray(cv_l))


def test_mistral5_long_context_attention_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    _identity_projection(monkeypatch, mistral5_turbo, "_lin")
    rng = np.random.default_rng(1)
    cfg = dataclasses.replace(Mistral5Config(), index_topk=12)
    h, d, hi, di = cfg.num_attention_heads, cfg.head_dim, cfg.index_n_heads, cfg.index_head_dim
    total, cap = 40, 64
    sizes = {"q": h * d, "k": d, "v": d, "iq": hi * di, "ik": di, "w": hi}
    ends = np.cumsum(list(sizes.values()))
    x = rng.normal(size=(total, ends[-1])).astype(np.float32)
    part = {k: slice(e - n, e) for (k, n), e in zip(sizes.items(), ends)}
    pick = lambda *keys: lambda a: jnp.concatenate([a[..., part[k]] for k in keys], -1)  # noqa: E731
    kw, kb = (rng.normal(size=di).astype(np.float32) for _ in range(2))
    sw = {
        "qkv": pick("q", "k", "v"), "wo": None, "idx_wq_b": pick("iq"), "idx_wk": pick("ik"), "idx_weights_proj": pick("w"),
        "idx_q_input_norm_w": None, "idx_q_input_norm_b": None, "idx_k_norm_w": jnp.asarray(kw), "idx_k_norm_b": jnp.asarray(kb),
    }
    real_norm = mistral5_turbo._layer_norm
    monkeypatch.setattr(mistral5_turbo, "_layer_norm", lambda a, w, b, eps: a if w is None else real_norm(a, w, b, eps))
    want, chosen = oracle.mistral5_dsa_oracle(
        x[:, part["q"]].reshape(total, h, d), x[:, part["k"]].reshape(total, 1, d), x[:, part["v"]].reshape(total, 1, d),
        x[:, part["iq"]].reshape(total, hi, di), x[:, part["ik"]], x[:, part["w"]], kw, kb,
        budget=cfg.index_topk, eps=cfg.indexer_norm_eps,
    )
    assert len(chosen[-1]) == cfg.index_topk

    @jax.jit
    def layer(window, caches, start, valid):
        at = (start + jnp.arange(window.shape[0], dtype=jnp.int32))[None]
        out, *rows = mistral5_turbo._dsa_mqa_forward(window[None], sw, *caches, 1, at, start[None], valid[None], cfg)
        return out, tuple(mistral5_turbo._write_rows(c, 1, at, valid[None], r) for c, r in zip(caches, rows))

    # Other layers, and slots that are not filled yet, hold unrelated rows that must never be read.
    caches = tuple(jnp.asarray(rng.normal(size=(3, 1, cap, n)), jnp.float32) for n in (d, d, di))
    pos, got = 0, np.zeros_like(want)
    for width, n in [(16, 16), (1, 1), (1, 1), (16, 11), (1, 1), (16, 10)]:
        window = np.zeros((width, x.shape[1]), np.float32)
        window[:n] = x[pos : pos + n]
        out, caches = layer(jnp.asarray(window), caches, jnp.int32(pos), jnp.arange(width) < n)
        got[pos : pos + n] = np.asarray(out, np.float32)[0, :n]
        pos += n
    assert pos == total
    err = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
    assert err.max() < 0.02, f"worst query {err.argmax()}: {err.max():.4f}"


# ---------------------------------------------------------------------------
# Turbo engine on a tiny random Muse model with a real DFlash-2 drafter
# ---------------------------------------------------------------------------

def _tiny_muse(vocab: int = 32, seed: int = 0):
    from trill.models import muse_turbo as mt
    from trill.models.muse_glimmer import DFlash2Config, MuseGlimmerConfig

    rng = np.random.default_rng(seed)
    d, heads, kv, hd, blocks, drafter_layers, rank = 256, 4, 2, 64, 2, 2, 16
    dflash = DFlash2Config(
        num_hidden_layers=drafter_layers, hidden_size=d, intermediate_size=d, num_attention_heads=heads, num_key_value_heads=kv,
        head_dim=hd, sliding_window=32, mask_token_id=vocab - 1, target_layer_ids=(1, 5), selector_rank=rank,
    )
    cfg = MuseGlimmerConfig(
        vocab_size=vocab, hidden_size=d, intermediate_size=d, num_hidden_layers=4 * blocks, num_attention_heads=heads,
        num_key_value_heads=kv, head_dim=hd, sliding_window=32, bos_token_id=1, eos_token_ids=(vocab + 5,), pad_token_id=0,
        output_multiplier=1.0, dflash=dflash,
    )

    def bf(*shape, scale=1.0):
        return jnp.asarray(rng.normal(size=shape) * scale, jnp.bfloat16)

    def w4(lead, k, n):
        g = k // 256
        q = jnp.asarray(rng.integers(-7, 8, size=(*lead, g, 256, n)), jnp.int8).astype(jnp.int4)
        return mt.W4GroupLinear(q, jnp.full((*lead, g, n), 0.015, jnp.float32), jnp.zeros((*lead, g, n), jnp.float32))

    def layer():
        ones = jnp.ones((blocks, d), jnp.float32)
        return mt.MuseLayerWeights(
            in_norm_p1=ones, qkvg=w4((blocks,), d, 2 * heads * hd + 2 * kv * hd), o_proj=w4((blocks,), heads * hd, d), post_attn_p1=ones,
            pre_ffn_p1=ones, gate_up=w4((blocks,), d, 2 * d), down=w4((blocks,), d, d), post_ffn_p1=ones,
        )

    params = mt.MuseTurboParams(bf(vocab, d), mt.MuseMacroBlockWeights(layer(), layer(), layer(), layer()), jnp.ones((d,)), bf(d, vocab, scale=0.15))
    lead, groups = (drafter_layers,), d // dflash.conv_group_size
    ones = lambda n: jnp.ones((drafter_layers, n), jnp.float32)  # noqa: E731
    df = mt.DFlash2TurboParams(
        fc=w4((), 2 * d, d), hidden_norm=jnp.ones((d,)),
        layers=mt.DFlash2LayerWeights(
            in_norm=ones(d), attn_conv_base=bf(*lead, 2, 2, d, scale=0.3), attn_conv_proj=bf(*lead, d, 4 * groups, scale=0.01),
            qkv_proj=w4(lead, d, heads * hd + 2 * kv * hd), k_proj=w4(lead, d, kv * hd), v_proj=w4(lead, d, kv * hd), q_norm=ones(hd),
            k_norm=ones(hd), o_proj=w4(lead, heads * hd, d), post_norm=ones(d), mlp_conv_base=bf(*lead, 2, 2, d, scale=0.3),
            mlp_conv_proj=bf(*lead, d, 4 * groups, scale=0.01), gate_up=w4(lead, d, 2 * d), down=w4(lead, d, d),
        ),
        norm=jnp.ones((d,)), selector_hidden_proj=bf(d, rank, scale=0.05), selector_pred_codebook=bf(vocab, rank, scale=0.3),
        selector_succ_codebook=bf(vocab, rank, scale=0.3), draft_lm_head=bf(d, vocab, scale=0.05), hot_token_ids=None,
    )
    return cfg, params, df


class _LetterTokenizer:
    """One character per token, so texts and token ids map one to one."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) - 65 for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(65 + i) for i in ids)


@pytest.fixture(scope="module")
def tiny_muse():
    return _tiny_muse()


def _muse_engine(tiny, *, spec: bool = True, **options):
    from trill.runtime.turbo_backends import MuseBackend
    from trill.runtime.turbo_serve import TurboServeEngine

    cfg, params, df = tiny
    backend = MuseBackend(cfg, params, df if spec else None, caps=(256, 1024), chunks=(8, 32))
    backend.compile_in_background = False
    options = {"min_reuse": 8, "min_branch": 16, "prefix_cache_gib": 0.5, **options}
    return TurboServeEngine.from_backend(backend, _LetterTokenizer(), **options)


def _ask(engine, prompt: str, **kw) -> tuple[str, dict]:
    chunks = list(engine.generate_stream(prompt, **{"max_tokens": 40, "top_k": 0, "top_p": 1.0, "seed": 7, **kw}))
    return "".join(c["text"] for c in chunks), chunks[-1]


def _letters(n: int, seed: int) -> str:
    return "".join(chr(65 + int(i)) for i in np.random.default_rng(seed).integers(0, 32, size=n))


class _Audit:
    """Checks emitted text against the model run over the whole sequence in one window.

    Texts cannot be compared directly. Decoding token by token sums the same float32 terms in another order than a
    32-wide verify window, so now and then one bf16 value rounds the other way, and the quantised layers turn that
    into logit noise of up to ~0.3 (logits here have a standard deviation of 2.4). So measure, for every token, how
    much worse it scores under the reference than the reference's own choice. A correct engine gives 0 almost
    always and never more than the noise; a wrong position, cache row or seed gives large gaps.
    """

    WIDTH = 256

    def __init__(self, reference, noise: float = 0.6) -> None:
        self._logits = reference  # i32[WIDTH] -> [WIDTH, V]
        self.noise = noise

    def gaps(self, prompt: str, text: str, *, seed=7, temperature=0.0, top_k=0, presence_penalty=0.0, **_) -> np.ndarray:
        ids = np.asarray(_LetterTokenizer().encode(prompt + text), np.int32)
        n, start = len(text), len(prompt)
        logits = np.array(self._logits(jnp.asarray(np.pad(ids, (0, self.WIDTH - ids.size)))))[start - 1 : ids.size - 1]
        for i in range(n):
            logits[i, np.unique(ids[start : start + i])] -= presence_penalty
        got = logits[np.arange(n), ids[start:]]
        if temperature > 0:
            v = logits.shape[1]
            pos = jnp.arange(start, start + n, dtype=jnp.int32)
            noise = ds.position_gumbel(jax.random.PRNGKey(seed), pos, jnp.broadcast_to(jnp.arange(v, dtype=jnp.int32), (n, v)))
            shift = temperature * np.asarray(noise)
            if top_k:  # tokens near the cut may fall on either side of it
                order = np.sort(logits, axis=1)[:, ::-1]
                assert (got >= order[:, top_k - 1] - 0.6).all(), "emitted a token far outside the top-k"
                logits = np.where(logits >= order[:, [top_k - 2]] , logits, -np.inf)
            logits, got = logits + shift, got + shift[np.arange(n), ids[start:]]
        return np.maximum(logits.max(axis=1) - got, 0.0)

    def check(self, prompt: str, text: str, **kw) -> None:
        gaps = self.gaps(prompt, text, **kw)
        assert gaps.max() < self.noise, f"token {gaps.argmax()} is {gaps.max():.2f} logits below the reference choice"
        assert (gaps == 0).mean() >= 0.85, f"only {(gaps == 0).mean():.0%} of the tokens match the reference"


@pytest.fixture(scope="module")
def audit(tiny_muse):
    from trill.models import muse_turbo as mt

    cfg, params, _ = tiny_muse
    cache = mt.init_muse_turbo_cache(1, swa_cap=32, glob_cap=256, num_macro_blocks=2, num_kv_heads=2, head_dim=64)
    return _Audit(jax.jit(lambda ids: mt.muse_turbo_forward(
        params, ids[None], jnp.arange(_Audit.WIDTH)[None], cache, cfg=cfg, write_kv=False, return_all_logits=True)["logits"][0]))


SAMPLING = [{"temperature": 0.0}, {"temperature": 0.8}, {"temperature": 1.0, "top_k": 10, "presence_penalty": 0.7}]


@pytest.mark.parametrize("spec", [False, True], ids=["plain", "tree"])
def test_turbo_engine_emits_what_the_reference_would(tiny_muse, audit, spec: bool) -> None:
    engine = _muse_engine(tiny_muse, spec=spec)
    prompt = _letters(50, 0)  # longer than a chunk and than the sliding window
    for kw in SAMPLING:
        text, end = _ask(engine, prompt, max_tokens=80, **kw)
        assert len(text) == 80 and end["completion_tokens"] == 80 and end["finish_reason"] == "length"
        audit.check(prompt, text, **kw)
    # The audit can fail: the same text does not pass for another seed.
    with pytest.raises(AssertionError):
        audit.check(prompt, text, **{**kw, "seed": 8})
    if spec:
        assert engine.get_metrics()["spec_accept_rate"] > 0, "nothing was accepted, so the tree path proved nothing"
    # No seed means a new sample every time.
    assert _ask(engine, prompt, temperature=1.0, seed=None)[0] != _ask(engine, prompt, temperature=1.0, seed=None)[0]


def test_turbo_engine_resumes_chats_and_shared_prompts(tiny_muse, audit) -> None:
    engine = _muse_engine(tiny_muse)
    fed: list[int] = []
    real = engine.backend.prefill
    engine.backend.prefill = lambda stream, ids: (fed.append(len(ids)), real(stream, ids))[1]

    def ask(prompt: str, kw: dict) -> tuple[str, int]:
        fed.clear()
        text, end = _ask(engine, prompt, max_tokens=24, **kw)
        audit.check(prompt, text, **kw)
        assert sum(fed) == len(prompt) - end["cached_tokens"]
        return text, end["cached_tokens"]

    system = _letters(48, 1)
    for kw in SAMPLING:
        engine.clear_prefix_cache()
        p1 = system + _letters(12, 2)
        r1, reused = ask(p1, kw)
        assert reused == 0
        p2 = p1 + r1[10:] + _letters(5, 3)          # the client dropped the first 10 reply tokens (reasoning)
        r2, reused = ask(p2, kw)
        assert reused == len(p1)
        p3 = p2 + r2 + _letters(4, 4)               # reply kept verbatim: all but its last token was consumed
        _, reused = ask(p3, kw)
        assert reused == len(p2 + r2) - 1
        assert ask(p3, kw)[1] == len(p3)            # same request again: no prefill at all
        assert ask(system + _letters(9, 5), kw)[1] == 0
        assert ask(system + _letters(9, 6), kw)[1] == len(system)


@pytest.mark.parametrize("caps", [(256, 1024), (256, 65536)], ids=["bf16", "int8"])
def test_turbo_engine_grows_a_session_into_a_larger_cache(tiny_muse, audit, caps) -> None:
    engine = _muse_engine(tiny_muse)
    engine.backend.caps, engine.max_context = caps, caps[-1]
    p1 = _letters(40, 7)
    r1, _ = _ask(engine, p1, max_tokens=20, temperature=0.8)
    p2 = p1 + r1 + _letters(6, 8)
    r2, end = _ask(engine, p2, max_tokens=300, temperature=0.8)  # no longer fits 256
    assert end["cached_tokens"] == len(p1 + r1) - 1 and len(r2) == 300
    audit.check(p2, r2[: audit.WIDTH - len(p2)], temperature=0.8)


def _within(seconds: float, fn):
    """Run ``fn`` on a thread of its own, so that a deadlock fails the test instead of hanging it."""
    box: dict = {}

    def run() -> None:
        try:
            box["out"] = fn()
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "deadlock"
    if "error" in box:
        raise box["error"]
    return box["out"]


def _lose(generator) -> weakref.ref:
    """Drop a running generator so that only the garbage collector can close it."""
    cycle = [generator]
    cycle.append(cycle)
    return weakref.ref(generator)


def _together(engine, jobs: list[tuple[str, dict]]) -> list[str]:
    """Run several requests at once, one thread each."""
    out: dict[int, str] = {}
    threads = [threading.Thread(target=lambda i=i, p=p, kw=kw: out.__setitem__(i, _ask(engine, p, **kw)[0])) for i, (p, kw) in enumerate(jobs)]
    [t.start() for t in threads]
    [t.join(240) for t in threads]
    assert sorted(out) == list(range(len(jobs))), "a request never finished"
    assert engine.get_metrics()["active_streams"] == 0 and engine._decoding == 0 and not engine._tickets
    return [out[i] for i in range(len(jobs))]


@pytest.mark.parametrize("spec", [False, True], ids=["plain", "tree"])
def test_turbo_engine_batches_concurrent_requests(tiny_muse, audit, spec: bool) -> None:
    engine = _muse_engine(tiny_muse, spec=spec, max_concurrency=4)
    passes: list[int] = []
    many, prefill = engine.backend.step_many, engine.backend.prefill
    engine.backend.step_many = lambda streams, limits: (passes.append(len(streams)), many(streams, limits))[1]
    engine.backend.prefill = lambda stream, ids: (passes.append(0), prefill(stream, ids))[1]
    # Six requests for four places, with different lengths and sampling settings; the third needs the larger cache.
    shapes = [(150, 60, 0.8), (30, 60, 0.0), (45, 300, 1.0), (33, 25, 0.6), (70, 60, 0.9), (20, 90, 0.7)]
    jobs = [(_letters(n, 20 + i), {"max_tokens": m, "temperature": t, "seed": 100 + i, "presence_penalty": 0.5 * (i % 2)}) for i, (n, m, t) in enumerate(shapes)]
    for (prompt, kw), text in zip(jobs, _together(engine, jobs)):
        assert len(text) == kw["max_tokens"]
        audit.check(prompt, text[: audit.WIDTH - len(prompt)], **kw)
    assert max(passes) >= 2, "no pass was shared"
    last_prompt_chunk = len(passes) - 1 - passes[::-1].index(0)
    assert any(passes[:last_prompt_chunk]), "prompts were not interleaved with decoding"


def test_turbo_engine_compiles_nothing_after_its_warmup(tiny_muse, audit) -> None:
    engine = _muse_engine(tiny_muse)
    trial: list[weakref.ref] = []
    init, ahead = engine.backend.init_state, engine.backend.compile_ahead

    def watched_init(cap):
        state = init(cap)
        if isinstance(state.logits, jax.Array) and not isinstance(state.logits, jax.core.Tracer):
            trial.append(weakref.ref(state.logits))
        return state

    def watched_ahead(cap):
        assert cap == 256 or (trial and not any(r() is not None for r in trial)), "trial states must not occupy memory for minutes"
        return ahead(cap)

    engine.backend.init_state, engine.backend.compile_ahead = watched_init, watched_ahead
    assert engine.warmup() > 0 and engine._holding == 0 and engine.sessions.stats()["sessions"] == 0
    prompt = _letters(45, 13)
    text, _ = _ask(engine, prompt, max_tokens=400, temperature=0.8)  # needs both cache sizes
    assert len(text) == 400
    kernels = (engine.backend._prefill, engine.backend._tree, engine.backend._burst)
    assert [k._cache_size() for k in kernels] == [0, 0, 0], "a request had to compile although the engine was warm"
    audit.check(prompt, text[: audit.WIDTH - len(prompt)], temperature=0.8)


@pytest.mark.parametrize("spec", [False, True], ids=["plain", "tree"])
def test_turbo_engine_grows_a_cache_only_when_a_reply_needs_it(tiny_muse, audit, spec: bool) -> None:
    engine = _muse_engine(tiny_muse, spec=spec, lookahead=16)
    prompt, kw = _letters(40, 14), {"max_tokens": 700, "temperature": 0.8}
    text, end = _ask(engine, prompt, **kw)
    assert len(text) == 700 and end["completion_tokens"] == 700 and end["finish_reason"] == "length"
    audit.check(prompt, text[: audit.WIDTH - len(prompt)], **kw)
    whole, _ = _ask(_muse_engine(tiny_muse, spec=spec), prompt, **kw)  # with room for everything from the start
    agree = next((i for i, (a, b) in enumerate(zip(text, whole)) if a != b), 700)
    assert agree > 225, "growing changed the reply"  # apart from a rounding tie now and then, see _Audit
    # A short reply never pays for the tokens it was allowed to produce.
    engine.clear_prefix_cache()
    stream = engine.generate_stream(prompt, seed=7, **kw)
    next(stream)
    stream.close()
    assert [s.cap for s in engine.sessions._sessions] == [256]


def test_turbo_engine_ends_replies_that_cannot_grow(tiny_muse) -> None:
    """Without memory for a larger cache a reply ends early and says so, and nobody waits forever."""
    engine = _muse_engine(tiny_muse, lookahead=16, max_concurrency=3)
    engine._has_room = lambda cap: cap == 256
    grow = engine.backend.grow
    engine.backend.grow = lambda state, cap: (_ for _ in ()).throw(RuntimeError("RESOURCE_EXHAUSTED: out of memory"))
    texts = _within(240, lambda: _together(engine, [(_letters(30 + i, 50 + i), {"max_tokens": 600}) for i in range(3)]))
    for i, text in enumerate(texts):
        assert len(text) == 256 - (30 + i) + 1  # every row of the cache is used; the last token needs none
    _idle(engine)
    engine.backend.grow = grow
    # As soon as others finish there is room again, so a stream waits for that instead of giving up.
    engine._has_room = lambda cap: cap == 256 or engine._holding == 1
    jobs = [(_letters(30, 60), {"max_tokens": 600}), (_letters(31, 61), {"max_tokens": 100})]
    texts = _within(240, lambda: _together(engine, jobs))
    assert [len(t) for t in texts] == [600, 100]
    _idle(engine)


def test_turbo_engine_stops_cleanly_and_survives_disconnects(tiny_muse, audit) -> None:
    engine = _muse_engine(tiny_muse)
    prompt = _letters(40, 10)
    full, _ = _ask(engine, prompt, max_tokens=60, temperature=0.8)
    stop = full[25:28]
    text, end = _ask(engine, prompt, max_tokens=60, temperature=0.8, stop=["nothing", stop])
    assert text == full[: full.index(stop)] and end["finish_reason"] == "stop" and end["stop_sequence"] == stop
    # EOS inside a speculative step: nothing after it may leak out, and it does not count as output.
    eos = ord(full[30]) - 65
    engine._eos_ids, engine.backend.stop_ids = {eos}, np.asarray([eos], np.int32)
    text, end = _ask(engine, prompt, max_tokens=60, temperature=0.8)
    assert text == full[: full.index(full[30])] and end["finish_reason"] == "stop" and end["completion_tokens"] == len(text)
    # The stored session ends where the reply ends, so the next turn reuses all of it.
    assert _ask(engine, prompt + text + full[30] + "A", max_tokens=1)[1]["cached_tokens"] == len(prompt + text)
    engine._eos_ids, engine.backend.stop_ids = set(), np.asarray([-1], np.int32)
    # A client that goes away mid-reply must not block or corrupt anything.
    gen = engine.generate_stream(prompt, max_tokens=60, temperature=0.8, seed=7, top_k=0, top_p=1.0)
    seen = next(gen)["text"] + next(gen)["text"]
    gen.close()
    assert engine.get_metrics()["active_streams"] == 0
    follow = prompt + seen + _letters(5, 11)
    text, end = _ask(engine, follow, max_tokens=30, temperature=0.8)
    assert end["cached_tokens"] >= len(prompt)
    audit.check(follow, text, temperature=0.8)
    with pytest.raises(ValueError, match="exceeds"):
        _ask(engine, _letters(engine.max_context, 12))


def test_benchmark_counts_tokens_not_chunks(tiny_muse, monkeypatch) -> None:
    from trill.cli import run_benchmark

    engine = _muse_engine(tiny_muse)
    monkeypatch.setattr(engine, "warmup", lambda: 0.0)  # compiling every cache size is tested elsewhere
    report = run_benchmark(engine, prefill_tokens=12, decode_tokens=24, concurrencies=(2,))
    assert report["decode_c1"]["tokens"] == report["spec_decode"]["tokens"] == 24 and report["swarm"]["c=2"]["total_tokens"] == 48
    assert report["decode_c1"]["decode_tok_s"] > 0 and report["prefill"]["prompt_tokens"] > 60  # letters, not words


def _idle(engine) -> None:
    engine.clear_prefix_cache()  # also takes back the streams that ended last
    assert engine.get_metrics()["active_streams"] == 0 and engine._holding == 0 and engine._decoding == 0 and not engine._tickets


def test_turbo_engine_survives_generators_collected_inside_a_step(tiny_muse) -> None:
    """The garbage collector closes a lost generator in whatever thread it runs in, here the one holding the device."""
    engine = _muse_engine(tiny_muse, max_concurrency=2)
    stream = engine.generate_stream(_letters(30, 1), max_tokens=60, seed=1)
    next(stream)
    gc.disable()
    try:
        lost = _lose(stream)
        del stream
        assert lost() is not None and engine.get_metrics()["active_streams"] == 1
        step = engine.backend.step
        engine.backend.step = lambda *a: (gc.collect(), step(*a))[1]
        text, _ = _within(120, lambda: _ask(engine, _letters(30, 2), max_tokens=20))
        assert len(text) == 20 and lost() is None
    finally:
        gc.enable()
    _idle(engine)


def test_turbo_engine_hands_out_scarce_memory_in_order(tiny_muse) -> None:
    engine = _muse_engine(tiny_muse, max_concurrency=4)
    engine._has_room = lambda cap: cap == 256  # next to running streams only small states fit
    opened, real_open = [], engine._open

    def spy(*args):
        stream = real_open(*args)
        if stream is not None:
            opened.append(stream.cap)
        return stream

    engine._open = spy
    first = engine.generate_stream(_letters(20, 1), max_tokens=100, seed=1)
    next(first)
    threads = []
    for n in (400, 50):
        threads.append(threading.Thread(target=lambda n=n: _ask(engine, _letters(20, n), max_tokens=n), daemon=True))
        threads[-1].start()
        deadline = time.monotonic() + 60
        while (1 - engine._door.free) + len(engine._door._queue) < len(threads):
            assert time.monotonic() < deadline
            time.sleep(0.005)
    first.close()
    [t.join(120) for t in threads]
    assert opened == [256, 1024, 256], "the small request overtook the large one"
    _idle(engine)
    # With room for one state only, requests take turns instead of each waiting for the others.
    engine._has_room = lambda cap: False
    _within(240, lambda: _together(engine, [(_letters(30, i), {"max_tokens": 30}) for i in range(4)]))
    _idle(engine)


def test_turbo_engine_does_without_what_it_cannot_keep(tiny_muse, audit) -> None:
    """Failing to store a conversation, or a checkpoint of it, costs reuse later but no reply now."""
    engine = _muse_engine(tiny_muse, max_concurrency=1)

    def fail(*args, **kw):
        raise RuntimeError("RESOURCE_EXHAUSTED: no memory left")

    release, snapshot = engine.sessions.release, engine.backend.snapshot
    prompt = _letters(40, 70)
    for engine.sessions.release, engine.backend.snapshot in ((fail, snapshot), (release, fail), (release, snapshot)):
        for _ in range(2):
            text, end = _within(120, lambda: _ask(engine, prompt, max_tokens=20))
            assert len(text) == 20
            audit.check(prompt, text)
    assert end["cached_tokens"] == len(prompt)
    _idle(engine)


def test_turbo_engine_recovers_from_a_failed_pass(tiny_muse, audit) -> None:
    engine = _muse_engine(tiny_muse, max_concurrency=2)
    many, errors = engine.backend.step_many, []

    def fail_once(streams, limits):
        if len(streams) == 2:
            engine.backend.step_many = many
            raise RuntimeError("RESOURCE_EXHAUSTED: out of memory")
        return many(streams, limits)

    def run(seed: int) -> None:
        try:
            _ask(engine, _letters(30, seed), max_tokens=200)
        except RuntimeError as exc:
            errors.append(str(exc))

    engine.backend.step_many = fail_once
    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in (40, 41)]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    assert errors == ["RESOURCE_EXHAUSTED: out of memory"] * 2, "both streams of the pass lost their state"
    _idle(engine)
    prompt = _letters(30, 40)
    audit.check(prompt, _ask(engine, prompt, max_tokens=60)[0])


# ---------------------------------------------------------------------------
# Turbo engine on a small Qwen4: recurrent state, sparse indexer and host n-gram embeddings
# ---------------------------------------------------------------------------

class _LowRank:
    """Stands in for a W8Linear: the production matrices are too slow for a CPU test."""

    def __init__(self, a, b):
        self.a, self.b = a, b


jax.tree_util.register_pytree_node(_LowRank, lambda w: ((w.a, w.b), None), lambda _, c: _LowRank(*c))


class _FullPrecision:
    """``jax.numpy`` with bfloat16 mapped to float32.

    Rounding noise flips near-ties in the sparse selection, which would hide small logic errors. Without int8
    matrices the whole model can run in float32, where every path has to agree almost exactly.
    """

    bfloat16 = jnp.float32

    def __getattr__(self, name):
        return getattr(jnp, name)


@pytest.fixture(scope="module")
def small_qwen():
    """Real recurrent, attention, indexer and commit code; cheap stand-ins for the dense projections, MoE and drafter.

    Drafts come from the test through ``scripts``: partly right, so that every accept length is committed.
    """
    from trill.models import qwen4_hadamard as qh
    from trill.models import tiled_sparse_attention
    from trill.runtime import turbo_backends
    from trill.runtime.turbo_backends import Qwen4Backend

    patch = pytest.MonkeyPatch()
    for module in (qwen4_turbo, qh, tiled_sparse_attention, turbo_backends):
        patch.setattr(module, "jnp", _FullPrecision())
    rng = np.random.default_rng(0)
    vocab, blocks, budget = 32, 2, 64
    cfg = qwen4_turbo.Qwen4TurboConfig(
        vocab_size=vocab, num_hidden_layers=4 * blocks, indexer_budget=budget, eos_token_id=0, im_end_token_id=0, bos_token_id=1
    )

    def dense(k, n, gain=1.0, rank=24):
        return _LowRank(jnp.asarray(rng.normal(size=(k, rank)) / np.sqrt(k), jnp.float32), jnp.asarray(rng.normal(size=(rank, n)) * gain, jnp.float32))

    def matmul(x, w, out_dtype=jnp.float32):
        return ((x.astype(jnp.float32) @ w.a) @ w.b).astype(out_dtype)

    def hc_read(hyper, hc, has_inj, eps=1e-6):
        b, t, _ = hyper.shape
        x = hyper.astype(jnp.float32).reshape(b, t, 4, 2048)
        x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
        return jnp.mean(x, axis=2).astype(jnp.float32), jnp.full((b, t, 4), 0.25) if has_inj else None

    patch.setattr(qwen4_turbo, "_w8_matmul", matmul)
    patch.setattr(qh, "_w8_matmul", matmul)
    patch.setattr(qh, "_fused_hc_read", hc_read)
    patch.setattr(qh, "_had_moe_apply", lambda x, *_: (jnp.tanh(jnp.roll(x, 7, axis=-1).astype(jnp.float32)) * 0.3).astype(jnp.float32))

    zeros = lambda *shape: jnp.zeros(shape, jnp.float32)  # noqa: E731
    bf = lambda *shape, scale=1.0: jnp.asarray(rng.normal(size=shape) * scale, jnp.float32)  # noqa: E731

    def gdn():
        w = qwen4_turbo.GDNWeights(dense(2048, 12352), bf(8192, 4, scale=0.6), jnp.full((32,), -2.0), jnp.zeros((32,)), jnp.ones((128,), jnp.float32), dense(4096, 2048))
        return qh.GDNLayerPack(None, w, None, None)

    def qsa():
        w = qwen4_turbo.QSAWeights(dense(2048, 9856), dense(4096, 2048), zeros(256), zeros(256), zeros(128), zeros(128))
        return qh.QSALayerPack(None, w, None, None)

    shared = [qh.MacroBlockPack((gdn(), gdn(), gdn()), qsa()) for _ in range(2)]
    params = qh.Qwen4HadamardParams(
        embed_tokens=bf(vocab, 2048),
        ple=qwen4_turbo.PLEProjWeights(bf(2048, 8192, scale=0.02), bf(2048, 2048, scale=0.02), zeros(8192), zeros(8192), zeros(8192), bf(8192, 4, scale=0.3)),
        blocks=tuple(shared[i % 2] for i in range(blocks)), final_mixer=None, lm_head=dense(2048, vocab, gain=2.5), H512=None, H2048=None,
    )
    patch.setattr(qh, "qwen4_dflash2_commit_ctx", lambda dfp, tap, pos, valid, *ring: ring)
    patch.setattr(qh, "qwen4_dflash2_lattice_b1", lambda *a, **k: (jnp.zeros((7, 16), jnp.int32), jnp.zeros((7, 16, 16), jnp.float32)))

    class Table:
        """Embeddings that depend on the token and the two before it, like the real n-gram table."""

        rows = rng.normal(size=(97, 2048)).astype(np.float32)

        def gather_no_advance(self, ids, prev):
            hist = np.concatenate([prev, np.asarray(ids, np.int64)], axis=1)
            return self.rows[(hist[:, 2:] + 5 * hist[:, 1:-1] + 11 * hist[:, :-2]) % 97]

    table = Table()

    def reference(ids):
        width = _Audit.WIDTH
        ple = jnp.asarray(table.gather_no_advance(np.asarray(ids)[None], np.zeros((1, 2), np.int64)), jnp.float32)
        cache = qwen4_turbo.init_qwen4_cache(1, width, cfg, mtp=False)
        return full(params, ids[None], jnp.arange(width)[None], ple, cache)

    full = jax.jit(lambda p, ids, pos, ple, cache: qh.qwen4_hadamard_forward(
        p, ids, pos, ple, cache, None, write_kv=False, eps=cfg.rms_norm_eps, indexer_budget=budget)["logits"][0])

    def engine(spec=True, caps=(64, 256, 1024), **options):
        from trill.runtime.turbo_serve import TurboServeEngine

        backend = Qwen4Backend(cfg, params, table, jnp.zeros(1) if spec else None, caps=caps, chunks=(8, 32))
        eng = TurboServeEngine.from_backend(backend, _LetterTokenizer(), min_reuse=8, min_branch=16, prefix_cache_gib=1.0, **options)
        eng._eos_ids, backend.stop_ids = set(), np.asarray([-1], np.int32)
        backend.compile_in_background = False
        block, many, dice = backend._block, backend.step_many, np.random.default_rng(1)
        eng.scripts, eng.accepted, eng.passes = [], [], []

        def scripted_block(stream):
            if spec:
                fed = "".join(chr(65 + t) for t in stream.fed)
                script = next((text for text in eng.scripts if text.startswith(fed)), "")
                want = [ord(c) - 65 for c in script[len(fed) + 1 : len(fed) + 8].ljust(7, "A")]
                good = 3 * len(eng.accepted) % 8  # cycles through every number of correct drafts
                stream.draft = np.asarray(want[:good] + [(t + 1 + dice.integers(vocab - 1)) % vocab for t in want[good:]], np.int32)
            return block(stream)

        def counted_steps(streams, limits):
            out = many(streams, limits)
            eng.accepted += [len(tokens) for tokens in out]
            eng.passes.append(len(streams))
            return out

        backend._block, backend.step_many = scripted_block, counted_steps
        return eng

    yield engine, _Audit(reference, noise=0.01)
    patch.undo()


def test_qwen4_engine_emits_what_the_reference_would(small_qwen) -> None:
    make, audit = small_qwen
    plain, drafted, prompt = make(spec=False), make(), _letters(50, 0)
    for kw in SAMPLING[1:]:
        # 50 + 45 tokens cross the 64-token indexer budget, so sparse selection is active for most of the reply.
        text, _ = _ask(plain, prompt, max_tokens=45, **kw)
        audit.check(prompt, text, **kw)
        drafted.scripts = [prompt + text]
        again, _ = _ask(drafted, prompt, max_tokens=45, **kw)
        audit.check(prompt, again, **kw)
        assert again == text
    assert set(drafted.accepted) == set(range(1, 9)), "some accept lengths were not exercised"


def test_qwen4_engine_resumes_grows_and_branches(small_qwen) -> None:
    make, audit = small_qwen
    engine, kw = make(), SAMPLING[2]
    system = _letters(40, 1)

    def ask(prompt: str, n: int = 16) -> tuple[str, int]:
        text, end = _ask(engine, prompt, max_tokens=n, **kw)
        audit.check(prompt, text, **kw)
        return text, end["cached_tokens"]

    p1 = system + _letters(30, 2)
    r1, reused = ask(p1)
    assert reused == 0
    p2 = p1 + r1[6:] + _letters(5, 3)
    r2, reused = ask(p2)                                      # resumes at the end of the last prompt
    assert reused == len(p1)
    p3 = p2 + r2 + _letters(4, 4)
    engine.scripts = [p3 + r1 * 10]                           # wrong drafts: nothing may leak from rejected tokens
    r3, reused = ask(p3, 100)                                 # resumes the whole session and outgrows 256 tokens
    assert reused == len(p2 + r2) - 1 and len(r3) == 100
    assert ask(system + _letters(7, 5))[1] == 0
    assert ask(system + _letters(7, 6))[1] == len(system)     # branches off the shared system prompt
    # A cache within the indexer budget has no indexer keys, so it cannot grow: start over, but correctly.
    short = _letters(20, 7)
    r, _ = ask(short, 8)
    assert ask(short + r + "A", 60)[1] == 0


@pytest.mark.parametrize("spec", [False, True], ids=["plain", "draft"])
def test_qwen4_engine_batches_concurrent_requests(small_qwen, spec: bool) -> None:
    make, audit = small_qwen
    engine = make(spec, caps=(256, 1024), max_concurrency=4)
    # Four prompts at every offset within an indexer group, some past the 64-token budget, all in shared passes.
    jobs = [(_letters(n, 40 + n), {"max_tokens": 40, "temperature": 0.8, "seed": n, "presence_penalty": 0.3 * (n % 2)}) for n in (30, 53, 76, 91)]
    alone = make(False, caps=(256, 1024))
    want = [_ask(alone, p, **kw)[0] for p, kw in jobs]
    engine.scripts = [p + text for (p, _), text in zip(jobs, want)]
    got = _together(engine, jobs)
    for (prompt, kw), text in zip(jobs, got):
        audit.check(prompt, text, **kw)
    assert got == want
    assert 4 in engine.passes and (not spec or len(set(engine.accepted)) >= 4)


def test_qwen4_engine_compiles_nothing_after_its_warmup(small_qwen) -> None:
    make, audit = small_qwen
    engine = make(caps=(256,))
    engine.warmup()
    prompt = _letters(70, 9)
    audit.check(prompt, _ask(engine, prompt, max_tokens=20)[0])
    backend = engine.backend
    assert [k._cache_size() for k in (backend._prefill, backend._spec, backend._plain)] == [0, 0, 0]


def test_qwen4_drafter_lattice_walk_is_the_greedy_draft() -> None:
    from trill.models import qwen4_hadamard as qh

    rng = np.random.default_rng(3)
    cands = jnp.asarray(np.stack([rng.permutation(50)[:16] for _ in range(7)]), jnp.int32)
    lattice = rng.normal(size=(7, 16, 16)).astype(np.float32)
    prev, want = 0, []
    for e in range(7):
        prev = int(np.argmax(lattice[e, prev]))
        want.append(int(cands[e, prev]))
    assert np.asarray(qh.walk_lattice(cands, jnp.asarray(lattice))).tolist() == want


# ---------------------------------------------------------------------------
# Turbo engine on a tiny Mistral 5: expert swapping, MTP drafts, token-level sparse attention
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_mistral():
    from trill.models import tiled_sparse_attention
    from trill.models.mistral5_turbo import Mistral5TurboEngine, ZeroDropExpertTier, init_mistral5_cache
    from trill.runtime import turbo_backends
    from trill.runtime.turbo_backends import Mistral5Backend

    patch = pytest.MonkeyPatch()
    for module in (mistral5_turbo, tiled_sparse_attention, turbo_backends):
        patch.setattr(module, "jnp", _FullPrecision())

    def experts(x, slots, weights, w1, s1, w2, s2, clamp=16.0):
        """The W4 expert kernel without rounding its inputs to int8, which would flip near-ties in the router."""
        full = lambda w, s: (w[slots].astype(jnp.float32) * s[slots][:, :, None, :]).reshape(slots.shape[0], -1, w.shape[-1])  # noqa: E731
        hidden = mistral5_turbo._clamped_relu2(jnp.einsum("ml,ulo->umo", x, full(w1, s1)), clamp)
        return jnp.einsum("umo,uol,um->ml", hidden, full(w2, s2), weights)

    patch.setattr(mistral5_turbo, "_moe_hot_w4_g32_unique", experts)
    # `_lin` rounds through a default argument, which was bound to bfloat16 at import time.
    patch.setattr(mistral5_turbo, "_lin", lambda x, w, **_: x.astype(jnp.float32) @ w)
    rng = np.random.default_rng(0)
    vocab = 32
    cfg = Mistral5Config(
        hybrid_layer_pattern="M-*EME*EM-", hidden_size=64, intermediate_size=64, vocab_size=vocab, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8, num_attention_heads=2, head_dim=16, index_topk=64,
        index_n_heads=2, index_head_dim=8, num_experts=8, num_experts_per_tok=2, moe_latent_size=32, moe_intermediate_size=32,
        eos_token_ids=(vocab + 5,),
    )
    d, lat, exp = cfg.hidden_size, cfg.moe_latent_size, cfg.num_experts
    lin = lambda k, n, gain=1.0: jnp.asarray(rng.normal(size=(k, n)) * gain / np.sqrt(k), jnp.float32)  # noqa: E731
    f32 = lambda *shape: jnp.asarray(rng.normal(size=shape), jnp.float32)  # noqa: E731
    ones = lambda n: jnp.ones((n,), jnp.float32)  # noqa: E731

    def attention():
        h, hd, hi, di = cfg.num_attention_heads, cfg.head_dim, cfg.index_n_heads, cfg.index_head_dim
        return {
            "qkv": lin(d, h * hd + 2 * hd, 2.0), "wo": lin(h * hd, d), "idx_q_input_norm_w": ones(d), "idx_q_input_norm_b": 0 * ones(d),
            "idx_wq_b": lin(d, hi * di), "idx_wk": lin(d, di), "idx_k_norm_w": ones(di), "idx_k_norm_b": 0 * ones(di), "idx_weights_proj": lin(d, hi),
        }

    def moe():
        return {
            "shortcut_read_logit": f32(3), "shortcut_norm": ones(d), "gate": lin(d, exp, 3.0), "router_biases": 0.1 * f32(exp),
            "routed_down": lin(d, lat), "routed_norm": ones(lat), "routed_up": lin(lat, d), "shared_w1": lin(d, 64), "shared_w2": lin(64, d),
        }

    def block(mixer: str, ffn: str) -> dict:
        streams = lambda: {"read_logit": f32(3), "write_logit": f32(3), "retention_logit": f32(3)}  # noqa: E731
        q, k, v = cfg.gdp_q_dim, cfg.gdp_k_dim, cfg.gdp_v_dim
        out = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        gdp = {
            "qkvg": lin(d, q + k + v + out), "w_decay": lin(d, cfg.linear_num_value_heads), "w_beta": lin(d, cfg.linear_num_value_heads * 3),
            "qkv_conv1d": 0.6 * f32(q + k + v, 4), "dt_bias": ones(cfg.linear_num_value_heads) * -2, "A_log": 0 * ones(cfg.linear_num_value_heads),
            "o_norm": ones(out), "wo": lin(out, d),
        }
        return {
            "mixer_type": mixer, "ffn_type": ffn, "attn_wr": streams(), "input_layernorm": ones(d), "ffn_wr": streams(), "ffn_norm": ones(d),
            "self_attn": gdp if mixer == "linear_attention" else attention(),
            "mlp": moe() if ffn == "moe" else {"w1": lin(d, 64), "w2": lin(64, d)},
        }

    n_moe = cfg.ffn_layer_types.count("moe")
    w1, w2 = (rng.integers(-7, 8, size=(n_moe + 1, exp, 1, 32, 32), dtype=np.int8) for _ in range(2))
    scale = np.full((n_moe + 1, exp, 1, 32), 0.05, np.float32)
    params = {
        "embed_tokens": lin(vocab, d, np.sqrt(vocab)), "layers": [block(m, f) for m, f in zip(cfg.layer_types, cfg.ffn_layer_types)],
        "readout_logit": f32(3), "norm": ones(d), "lm_head": lin(d, vocab, 20.0),
        "mtp": {
            "norm_e": ones(d), "norm_h": ones(d), "eagle_linear": lin(2 * d, d), "norm": ones(d), "input_layernorm": ones(d), "ffn_norm": ones(d),
            "self_attn": attention(),
            "mlp": {**moe(), "w1": jnp.asarray(w1[-1]).astype(jnp.int4), "s1": jnp.asarray(scale[-1]), "w2": jnp.asarray(w2[-1]).astype(jnp.int4), "s2": jnp.asarray(scale[-1])},
        },
    }

    def runtime(hot: int) -> Mistral5TurboEngine:
        s = scale[:-1]
        return Mistral5TurboEngine(cfg, params, ZeroDropExpertTier(n_moe, exp, hot, "w4_g32", w1[:-1], s, w2[:-1], s))

    resident = runtime(exp)  # every expert on the device, so one window may hold the whole sequence

    def reference(ids):
        n = _Audit.WIDTH
        return resident.forward(ids[None], jnp.arange(n)[None], init_mistral5_cache(1, cap=n, cfg=cfg), write_kv=True)["logits"][0]

    def engine(mtp: bool = True, script: bool = False):
        from trill.runtime.turbo_serve import TurboServeEngine

        run = runtime(6)  # two experts are always cold
        eng = TurboServeEngine.from_backend(
            Mistral5Backend(cfg, run, use_mtp=mtp, caps=(64, 128, 256)), _LetterTokenizer(), min_reuse=8, min_branch=16, prefix_cache_gib=0.5
        )
        eng.script, eng.accepted, step = "", [], eng.backend.step

        def scripted_step(stream, limit):
            nxt = (eng.script + "A" * 999)[stream.length + 1]
            good = len(eng.accepted) % 3 > 0
            if script:
                run.draft_mtp3_b1 = lambda *a, **k: jnp.asarray([(ord(nxt) - 65 + (0 if good else 1)) % vocab], jnp.int32)
            out = step(stream, limit)
            eng.accepted.append(len(out))
            return out

        eng.backend.step = scripted_step
        return eng

    yield engine, _Audit(reference, noise=0.01)
    patch.undo()


def test_mistral5_engine_emits_what_the_reference_would(tiny_mistral) -> None:
    make, audit = tiny_mistral
    prompt = _letters(45, 0)
    for mtp in (False, True):
        engine = make(mtp)
        for kw in SAMPLING:
            text, _ = _ask(engine, prompt, max_tokens=50, **kw)  # crosses the 64-token selection budget
            audit.check(prompt, text, **kw)
        assert engine.get_metrics()["expert_misses"] > 0, "expert swapping was not exercised"


def test_mistral5_engine_commits_drafts_and_resumes(tiny_mistral) -> None:
    make, audit = tiny_mistral
    engine, kw = make(script=True), {"temperature": 0.8}
    p1 = _letters(50, 1)
    r1, _ = _ask(engine, p1, max_tokens=30, **kw)
    engine.clear_prefix_cache()
    engine.script, engine.accepted[:] = p1 + r1, []
    again, _ = _ask(engine, p1, max_tokens=30, **kw)
    assert again == r1 and set(engine.accepted) == {1, 2}, "right and wrong drafts must both occur"
    audit.check(p1, r1, **kw)
    p2 = p1 + r1[8:] + _letters(5, 2)
    r2, end = _ask(engine, p2, max_tokens=90, **kw)        # resumes behind the last prompt and outgrows 128 tokens
    assert end["cached_tokens"] == len(p1) and len(r2) == 90
    audit.check(p2, r2, **kw)


@pytest.mark.parametrize("consumed", [False, True], ids=["upload", "scatter"])
def test_mistral5_never_computes_with_the_wrong_expert(tiny_mistral, monkeypatch, consumed: bool) -> None:
    """An expert whose upload failed must not count as resident: its slot still holds another one."""
    make, audit = tiny_mistral
    engine = make()
    run, seen, armed = engine.backend.engine, [], [True]
    stage, scatter = mistral5_turbo._stage_to_device, run._get_fast_scatter_fn

    def failing_stage(*args):
        seen.append(1)
        if armed[0] and not consumed and len(seen) % 7 == 3:
            raise RuntimeError("RESOURCE_EXHAUSTED: upload")
        return stage(*args)

    def failing_scatter(size):
        def call(*args):
            [a.delete() for a in args[:4]]  # it owns these buffers, whether it succeeds or not
            raise RuntimeError("RESOURCE_EXHAUSTED: scatter")

        return call if armed[0] and consumed else scatter(size)

    monkeypatch.setattr(mistral5_turbo, "_stage_to_device", failing_stage)
    run._get_fast_scatter_fn = failing_scatter
    tier = run.tier
    failures = 0
    for seed in range(4):
        with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
            _ask(engine, _letters(40, 80 + seed), max_tokens=30)
        failures += 1
        for layer in range(tier.n_layers):
            for slot, expert in enumerate(tier.slot_owner[layer]):
                assert tier.slot_map[layer, expert] == slot
                np.testing.assert_array_equal(np.asarray(tier.w1_pools[layer][slot].astype(jnp.int8)), tier.host_w1[layer, expert])
    armed[0] = False
    prompt = _letters(40, 80)
    audit.check(prompt, _ask(engine, prompt, max_tokens=30)[0])


# ---------------------------------------------------------------------------
# Paged engine: batching, preemption, seeds, penalties and streaming
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_hybrid():
    from test_runtime import TinyHybridModel, _reference_autoregressive_greedy

    made = {}
    for recurrent in (False, True):
        model, params = TinyHybridModel.create_tiny_config_and_weights(seed=11, uses_recurrent=recurrent, eos_token_ids=())
        quick = SimpleNamespace(init_cache=model.init_cache, forward_window=jax.jit(model.forward_window))
        made[recurrent] = (model, params, lambda p, n, m=quick, w=params: _reference_autoregressive_greedy(m, w, p, n))
    return made


def _paged_engine(tiny, *, pages: int = 128, slots: int = 8, method: str = "none", caching: bool = False, max_model_len: int = 64):
    from trill.config import EngineConfig, SpecDecodeConfig
    from trill.runtime.engine import TrillEngine

    cfg = EngineConfig(
        model_id="tiny", max_model_len=max_model_len, max_num_seqs=slots, page_size=4, token_buckets=(1, 4, 8, 16, 32, 64, 128),
        batch_buckets=(1, 2, 4, 8), spec=SpecDecodeConfig(method=method), enable_prefix_caching=caching,
    )
    return TrillEngine(cfg, tiny[0], tiny[1], num_kv_pages=pages, cache_dtype=jnp.float32, donate_buffers=False)


def _run_all(engine, prompts, params, *, burst: bool = True, limit: int = 3000):
    from trill.runtime.scheduler import RequestState

    reqs = [RequestState(f"r{i}", list(p), sp) for i, (p, sp) in enumerate(zip(prompts, params))]
    for r in reqs:
        engine.scheduler.add_request(r)
    for _ in range(limit):
        if all(r.is_done for r in reqs):
            return reqs
        engine.step(allow_continue_decode=burst)
    raise AssertionError(f"stuck: {[(r.status, len(r.output_token_ids)) for r in reqs]}")


def _prompts(n: int, seed: int, lo: int = 3, hi: int = 9) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [[int(x) for x in rng.integers(1, 32, size=int(rng.integers(lo, hi)))] for _ in range(n)]


@pytest.mark.parametrize("recurrent", [False, True])
def test_batched_burst_keeps_requests_apart(tiny_hybrid, recurrent: bool) -> None:
    """The burst result is [step, slot]. With 8 requests and 8 steps it used to be read as [slot, step], which
    handed every user a mix of the other users' tokens."""
    tiny = tiny_hybrid[recurrent]
    prompts = _prompts(8, 0)
    reqs = _run_all(_paged_engine(tiny), prompts, [SamplingParams(max_tokens=17)] * 8)
    for r, p in zip(reqs, prompts):
        assert r.output_token_ids == tiny[2](p, 17), r.request_id


def test_replies_of_any_length_share_one_burst_program(tiny_hybrid) -> None:
    engine = _paged_engine(tiny_hybrid[False], slots=1)
    for n in (3, 9, 13, 15, 16):
        assert len(engine.generate([1, 2, 3, 4], SamplingParams(max_tokens=n)).output_token_ids) == n
    assert list(engine._compiled_continue_decode) == [(1, 8)]


@pytest.mark.parametrize("recurrent,caching,method", [(False, False, "none"), (False, True, "auto"), (True, False, "none")])
def test_too_few_pages_preempt_instead_of_hanging(tiny_hybrid, recurrent: bool, caching: bool, method: str) -> None:
    tiny = tiny_hybrid[recurrent]
    engine = _paged_engine(tiny, pages=13, slots=4, method=method, caching=caching)  # 52 tokens for ten requests of up to 42
    prompts, lengths = _prompts(10, 1), [int(n) for n in np.random.default_rng(2).integers(5, 34, size=10)]
    reqs = _run_all(engine, prompts, [SamplingParams(max_tokens=n) for n in lengths])
    for r, p, n in zip(reqs, prompts, lengths):
        assert r.output_token_ids == tiny[2](p, n), r.request_id
        assert r.finish_reason == "length"
    assert engine.scheduler.total_preemptions > 0, "the pool was never short, so nothing was tested"
    assert engine.page_pool.num_free_blocks == engine.page_pool.num_blocks, "pages leaked"
    assert sorted(engine.scheduler._free_slots) == [0, 1, 2, 3]


def test_requests_that_can_never_fit_are_refused_or_ended(tiny_hybrid) -> None:
    engine = _paged_engine(tiny_hybrid[False], pages=5)
    with pytest.raises(ValueError, match="pages"):
        engine.generate(list(range(1, 25)), SamplingParams(max_tokens=2))
    alone = engine.generate([1, 2, 3, 4], SamplingParams(max_tokens=50))
    assert alone.finish_reason == "length" and 4 + len(alone.output_token_ids) - 1 == 5 * 4  # filled the pool, then ended
    # Replies end at max_model_len instead of running past the page table.
    long = _paged_engine(tiny_hybrid[False], pages=40, max_model_len=32).generate([1] * 20, SamplingParams(max_tokens=500))
    assert long.finish_reason == "length" and len(long.output_token_ids) == 12


def test_a_seed_gives_the_same_text_however_the_request_is_run(tiny_hybrid) -> None:
    tiny = tiny_hybrid[False]
    prompts = _prompts(6, 3)
    sps = [SamplingParams(temperature=0.6 + 0.1 * i, top_k=(0, 5)[i % 2], top_p=0.95, seed=50 + i, max_tokens=20) for i in range(6)]
    alone = [_run_all(_paged_engine(tiny), [p], [sp])[0].output_token_ids for p, sp in zip(prompts, sps)]
    for kw, burst in (({}, True), ({}, False), ({"pages": 14, "slots": 4}, True), ({"method": "auto"}, True)):
        got = [r.output_token_ids for r in _run_all(_paged_engine(tiny, **kw), prompts, sps, burst=burst)]
        assert got == alone, (kw, burst)
    free = SamplingParams(temperature=1.0, max_tokens=20)
    a, b = _run_all(_paged_engine(tiny), [prompts[0]] * 2, [free] * 2)
    assert a.output_token_ids != b.output_token_ids, "requests without a seed must not share one"


@pytest.mark.parametrize("burst", [True, False])
def test_presence_penalty_is_applied(tiny_hybrid, burst: bool) -> None:
    engine = _paged_engine(tiny_hybrid[False])
    prompt = _prompts(1, 4)[0]
    plain, strict = _run_all(engine, [prompt] * 2, [SamplingParams(max_tokens=25), SamplingParams(max_tokens=25, presence_penalty=1e4)], burst=burst)
    assert len(set(plain.output_token_ids)) < 25, "this prompt never repeats a token, so it proves nothing"
    assert len(set(strict.output_token_ids)) == 25


def test_abandoned_streams_free_their_slot_and_text_is_whole(tiny_hybrid) -> None:
    engine = _paged_engine(tiny_hybrid[False])

    class Bytes:
        """A byte-level tokenizer: most characters of this text need several tokens."""

        text = "Größe 日本語 🚀 ok".encode()

        def decode(self, ids, skip_special_tokens=False):
            return bytes(self.text[i % len(self.text)] for i in ids).decode("utf-8", errors="replace")

    stream = engine.generate_stream_sync([1, 2, 3], SamplingParams(max_tokens=40))
    next(stream)
    assert engine.scheduler.num_running == 1
    stream.close()
    assert engine.scheduler.num_running == 0 and engine.page_pool.num_free_blocks == engine.page_pool.num_blocks

    from trill.runtime.detokenize import IncrementalDecoder

    calls, tok = [], Bytes()
    dec = IncrementalDecoder(lambda ids: (calls.append(len(ids)), tok.decode(ids))[1])
    ids = list(range(len(tok.text) * 40))
    parts = [dec.push(ids[i : i + 1]) for i in range(len(ids))]
    assert "".join(parts) + dec.flush() == tok.text.decode() * 40
    assert "\ufffd" not in "".join(parts)
    assert max(calls) <= 8, "the decode window must not grow with the reply"
    dec.push([ids[-4]])  # the first byte of a 4-byte character, then the stream ends
    assert dec.flush() != ""


def test_tokens_reach_every_stream_while_the_engine_is_busy(tiny_hybrid) -> None:
    engine = _paged_engine(tiny_hybrid[False])
    streams = [engine.generate_stream_sync(p, SamplingParams(max_tokens=30)) for p in _prompts(3, 5)]
    assert all(next(s).token_ids for s in streams)
    engine.step()  # whoever steps produces tokens for everybody...
    with engine._lock:  # ...and nobody has to wait for the next step to get them
        assert all(_within(30, lambda: [next(s).token_ids for s in streams]))
    [s.close() for s in streams]
    assert engine.scheduler.num_running == 0


def test_streams_collected_inside_a_step_do_not_disturb_it(tiny_hybrid) -> None:
    tiny = tiny_hybrid[False]
    engine = _paged_engine(tiny)
    stream = engine.generate_stream_sync([1, 2, 3], SamplingParams(max_tokens=60))
    next(stream)
    gc.disable()
    try:
        lost = _lose(stream)
        del stream
        advance = engine._advance
        engine._advance = lambda *a: (gc.collect(), advance(*a))[1]
        out = _within(60, lambda: engine.generate([4, 5, 6], SamplingParams(max_tokens=20)))
        assert out.output_token_ids == tiny[2]([4, 5, 6], 20) and lost() is None
    finally:
        gc.enable()
    assert engine.scheduler.num_running == 0 and engine.page_pool.num_free_blocks == engine.page_pool.num_blocks


@pytest.mark.parametrize("lose_buffers", [False, True])
def test_a_failed_step_ends_its_requests_and_nothing_else(tiny_hybrid, lose_buffers: bool) -> None:
    tiny = tiny_hybrid[False]
    engine = _paged_engine(tiny, caching=True)
    streams = [engine.generate_stream_sync(p, SamplingParams(max_tokens=30)) for p in _prompts(2, 6)]
    [next(s) for s in streams]
    advance = engine._advance

    def fail(*_):
        if lose_buffers:  # what a kernel does with donated arguments
            jax.tree_util.tree_map(lambda x: x.delete(), engine.cache_state)
        raise RuntimeError("device lost")

    engine._advance = fail
    for s in streams:  # the second one hears of it too, instead of waiting for tokens that never come
        with pytest.raises(RuntimeError, match="device lost"):
            _within(30, lambda s=s: list(s))
    with pytest.raises(RuntimeError, match="device lost"):
        engine.generate([1, 2, 3], SamplingParams(max_tokens=4))
    assert engine.scheduler.num_running == 0 and engine.page_pool.num_free_blocks == engine.page_pool.num_blocks
    engine._advance = advance
    prompt = _prompts(2, 6)[0]
    assert engine.generate(prompt, SamplingParams(max_tokens=12)).output_token_ids == tiny[2](prompt, 12)


def test_a_waiting_request_outlives_a_failed_step(tiny_hybrid) -> None:
    """Even if its own thread happened to run that step."""
    tiny = tiny_hybrid[False]
    engine = _paged_engine(tiny, slots=1)
    running = engine.generate_stream_sync([1, 2, 3], SamplingParams(max_tokens=30))
    next(running)
    advance = engine._advance

    def fail_once(*_):
        engine._advance = advance
        raise RuntimeError("device lost")

    engine._advance = fail_once
    waiting = engine.generate_stream_sync([4, 5, 6], SamplingParams(max_tokens=10))
    assert [t for chunk in waiting for t in chunk.token_ids] == tiny[2]([4, 5, 6], 10)
    with pytest.raises(RuntimeError, match="device lost"):
        list(running)


def test_sampling_parameters_cannot_break_a_shared_step(tiny_hybrid) -> None:
    engine = _paged_engine(tiny_hybrid[False])
    huge, off = (SamplingParams(temperature=1.0, top_k=k, seed=3, max_tokens=8) for k in (2**40, 0))
    assert engine.generate([1, 2, 3], huge).output_token_ids == engine.generate([1, 2, 3], off).output_token_ids
    for bad in ({"temperature": float("nan")}, {"temperature": float("inf")}, {"presence_penalty": float("nan")}, {"top_p": float("nan")}):
        with pytest.raises(ValueError):
            SamplingParams(**bad)


def test_the_terminator_is_not_part_of_the_text(tiny_hybrid) -> None:
    engine = _paged_engine(tiny_hybrid[False])
    engine.tokenizer = _LetterTokenizer()
    prompt = _prompts(1, 4)[0]
    tokens = engine.generate(prompt, SamplingParams(max_tokens=12)).output_token_ids
    last = next(i for i, t in enumerate(tokens) if i >= 3 and t not in tokens[:i])
    params = SamplingParams(max_tokens=12, stop_token_ids=(tokens[last],))
    want = _LetterTokenizer().decode(tokens[:last])
    for burst in (True, False):
        out = engine.generate(prompt, params, allow_continue_decode=burst)
        assert (out.text, out.finish_reason, out.output_token_ids) == (want, "stop", tokens[: last + 1])
        chunks = list(engine.generate_stream_sync(prompt, params, allow_continue_decode=burst))
        assert "".join(c.text for c in chunks) == want and [t for c in chunks for t in c.token_ids] == tokens[: last + 1]


def test_an_async_consumer_that_leaves_stops_the_generation(tiny_hybrid) -> None:
    import asyncio

    engine = _paged_engine(tiny_hybrid[False])
    advance, steps = engine._advance, []
    engine._advance = lambda *_: (time.sleep(0.02), steps.append(1), advance(False))[2]

    async def leave_early() -> None:
        stream = engine.generate_stream([1, 2, 3], SamplingParams(max_tokens=60))
        async for chunk in stream:
            if chunk.token_ids:
                break
        await stream.aclose()

    asyncio.run(leave_early())
    deadline = time.monotonic() + 30
    while engine.scheduler.num_running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.scheduler.num_running == 0 and len(steps) < 30


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

def _chat(client, prompt: str, **kw):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "seed": 5, **kw}
    reply = client.post("/v1/chat/completions", json=body)
    assert reply.status_code == 200, reply.text
    return reply.json()


@pytest.fixture()
def http(tiny_muse, monkeypatch):
    from fastapi.testclient import TestClient

    from trill.server import api

    # The tiny model knows 32 letters and no chat format: send the text of the message as the prompt.
    plain = SimpleNamespace(render=lambda messages, *_, **__: api.ChatPrompt(messages[-1]["content"], None, ""))
    monkeypatch.setattr(api, "ChatFormat", lambda *a, **k: plain)
    engine = _muse_engine(tiny_muse, max_concurrency=3)
    engine.model_arch = "generic"
    app = api.create_app(engine)
    with TestClient(app) as client:
        yield client, engine, app


def test_http_seed_usage_cache_and_metrics(http, monkeypatch) -> None:
    import json as js

    from trill.server import api

    client, engine, app = http
    monkeypatch.setattr(api, "make_parser", lambda *a, **k: SimpleNamespace(
        feed=lambda text: [SimpleNamespace(kind="content", text=text, tool_call=None)], finish=lambda: []))
    assert app.state.bridge._executor._max_workers == 3
    prompt = _letters(40, 30)
    first = _chat(client, prompt, max_tokens=20)
    text = first["choices"][0]["message"]["content"]
    assert len(text) == 20 and first["usage"] == {
        "prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60, "prompt_tokens_details": {"cached_tokens": 0}
    }
    again = _chat(client, prompt, max_tokens=20)
    assert again["choices"][0]["message"]["content"] == text and again["usage"]["prompt_tokens_details"]["cached_tokens"] == 40
    assert _chat(client, prompt, max_tokens=20, seed=6)["choices"][0]["message"]["content"] != text

    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "seed": 5, "max_tokens": 20, "stream": True}
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream_options": {"include_usage": True}}) as reply:
        events = [js.loads(line[6:]) for line in reply.iter_lines() if line.startswith("data: {")]
    assert "".join(c["delta"].get("content", "") for e in events for c in e["choices"]) == text
    assert events[-1]["usage"]["completion_tokens"] == 20 and events[-2]["choices"][0]["finish_reason"] == "length"

    metrics = client.get("/metrics").json()
    assert metrics["total_generated_tokens"] == 80 and metrics["prefix_cache_hit_rate"] > 0.5
    assert client.post("/v1/cache/clear").json()["sessions_cleared"] >= 1


def test_http_reports_long_prompts_and_failures(http) -> None:
    client, engine, _ = http
    too_long = {"messages": [{"role": "user", "content": _letters(engine.max_context, 32)}], "max_tokens": 5}
    for path, extra in (("/v1/chat/completions", {}), ("/v1/chat/completions", {"stream": True}), ("/v1/messages", {}), ("/v1/messages", {"stream": True})):
        reply = client.post(path, json={**too_long, **extra})
        assert reply.status_code == 400, path
        assert "prompt is too long: 1024 tokens > 1023 maximum" == reply.json()["error"]["message"]
        assert reply.json()["type"] == "error" and reply.json()["error"]["code"] == "context_length_exceeded"

    def broken(stream, limit):
        raise RuntimeError("device lost")

    step, engine.backend.step = engine.backend.step, broken
    body = {"messages": [{"role": "user", "content": _letters(20, 33)}], "max_tokens": 9, "stream": True}
    with client.stream("POST", "/v1/chat/completions", json=body) as reply:
        assert "device lost" in "".join(reply.iter_lines())
    engine.backend.step = step
    assert engine.get_metrics()["active_streams"] == 0
    assert _chat(client, _letters(20, 33), max_tokens=9)["usage"]["completion_tokens"] == 9


def test_http_disconnect_stops_the_generation(http) -> None:
    import asyncio

    _, engine, app = http
    bridge = app.state.bridge

    async def leave_early() -> int:
        stream = bridge.stream_generate(_letters(40, 31), max_tokens=900, temperature=0.9)
        async for chunk in stream:
            if chunk.text:
                break
        await stream.aclose()
        return engine.get_metrics()["active_streams"]

    steps: list[int] = []
    step = engine.backend.step
    engine.backend.step = lambda *a: (steps.append(1), step(*a))[1]
    assert asyncio.run(leave_early()) == 0
    assert len(steps) < 20, "the engine kept generating for a client that had left"


# ---------------------------------------------------------------------------
# No step may copy a whole cache
# ---------------------------------------------------------------------------

def _new_bytes(fn, *args) -> int:
    """Memory a call needs besides its arguments: temporaries, and outputs that do not reuse a donated input."""
    shapes = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), args)
    m = fn.lower(*shapes).compile().memory_analysis()
    return m.temp_size_in_bytes + m.output_size_in_bytes - m.alias_size_in_bytes


def _assert_flat(name: str, small: tuple, large: tuple, grown: int, allowed: float = 0.05) -> None:
    """That memory must not follow the capacity: it would mean copying the cache on every call."""
    extra = _new_bytes(*large) - _new_bytes(*small)
    assert extra < allowed * grown, f"{name} needs {extra / 2**20:.1f} MiB more for {grown / 2**20:.1f} MiB more cache"


@pytest.mark.parametrize("model", ["muse", "qwen4"])
def test_kernels_update_their_cache_in_place(tiny_muse, small_qwen, model: str) -> None:
    backend = (_muse_engine(tiny_muse) if model == "muse" else small_qwen[0]()).backend
    small, large = 4096, 16384
    grown = backend.state_bytes(large) - backend.state_bytes(small)
    pairs = list(zip(backend.kernels(small), backend.kernels(large)))
    assert len(pairs) == 4
    for (kernel, args), (_, args_large) in pairs:
        _assert_flat(f"{model} {kernel.__name__}", (kernel, *args), (kernel, *args_large), grown)

    def gang(cap: int) -> tuple:
        st, two = jax.eval_shape(lambda: backend.init_state(cap)), jnp.zeros((2,), jnp.int32)
        tail = ((ds.make_sampler_state(32),) * 2, two, backend.stop_ids)
        if model == "muse":
            return (backend._gang, backend.params, backend.df_params, two, (st.cache,) * 2, (st.df,) * 2, *tail)
        blocks, ple = jnp.zeros((2, 8), jnp.int32), jnp.zeros((2, 8, 2048), jnp.float32)
        return (backend._gang, backend.params, backend.df_params, blocks, ple, (st.cache,) * 2, (st.ring,) * 2, *tail)

    _assert_flat(f"{model} gang_step", gang(small), gang(large), grown)


def test_mistral5_kernels_update_their_cache_in_place(tiny_mistral) -> None:
    """This model runs as a chain of kernels, so collect them while it does."""
    from trill.models.mistral5_turbo import init_mistral5_cache

    calls: dict[int, list] = {1024: [], 8192: []}
    for cap, seen in calls.items():
        run = tiny_mistral[0]().backend.engine
        for getter in ("_get_head_fn", "_get_mid_fn"):
            def spying(*key, get=getattr(run, getter), name=getter, seen=seen):
                fn = get(*key)
                return lambda *args: (seen.append((name, fn, jax.eval_shape(lambda *a: a, *args))), fn(*args))[1]

            setattr(run, getter, spying)
        cache = init_mistral5_cache(1, cap=cap, cfg=run.cfg)
        ids = jnp.zeros((1, 2), jnp.int32)
        run.forward(ids, jnp.arange(2)[None], cache, write_kv=True, donate=True)
        assert cache.kv_k.is_deleted(), "the cache was not handed over"
        cache = init_mistral5_cache(1, cap=cap, cfg=run.cfg)
        run.commit_mtp_b1(cache, run.forward(ids, jnp.arange(2)[None], cache, write_kv=False), 1, 0)
        assert cache.kv_k.is_deleted(), "the commit copied the cache"
    size = lambda cap: ps.tree_bytes(init_mistral5_cache(1, cap=cap, cfg=run.cfg))  # noqa: E731
    small, large = calls.values()
    assert len(small) == len(large) >= 4
    for (name, fn, args), (_, fn_large, args_large) in zip(small, large):
        # Choosing which tokens to attend to scans the indexer keys of one layer, a tenth of this tiny cache.
        _assert_flat(f"mistral {name}", (fn, *args), (fn_large, *args_large), size(8192) - size(1024), allowed=0.12)
