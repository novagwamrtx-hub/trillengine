"""Model backends for :class:`trill.runtime.turbo_serve.TurboServeEngine`.

A backend owns the jitted kernels of one model family and exposes a small common interface, so request
handling, prefix reuse, fairness and stop logic are written once in the engine.

Every kernel samples on the device (:mod:`trill.runtime.device_sampling`): a step moves a handful of token ids
to the host instead of ``[8, V]`` logits, and speculation works at any temperature.
"""
from __future__ import annotations

import dataclasses
import functools
import logging
import threading
from typing import Any, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.runtime import device_sampling as ds
from trill.runtime.prefix_sessions import Checkpoint, copy_tree

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Stream:
    """One live request."""

    state: Any
    cap: int                       # tokens `state` has room for
    fed: List[int]                 # tokens `state` has consumed, in order
    sampler: ds.SamplerState
    cur: int = -1                  # sampled, not consumed yet
    draft: Optional[np.ndarray] = None
    checkpoints: List[Checkpoint] = dataclasses.field(default_factory=list)
    branch_at: Optional[int] = None  # checkpoint here on the way through the prompt

    @property
    def length(self) -> int:
        return len(self.fed)

    def advance(self, emitted: Sequence[int]) -> List[int]:
        """Book one step: the state consumed `cur` and every emitted token but the last."""
        out = [int(t) for t in emitted]
        self.fed.extend([self.cur, *out[:-1]])
        self.cur = out[-1]
        return out


def _grow_axis(x: Optional[jax.Array], axis: int, new: int, fill: int = 0) -> Optional[jax.Array]:
    if x is None:
        return None
    pad = [(0, 0)] * x.ndim
    pad[axis] = (0, new - x.shape[axis])
    return jnp.pad(x, pad, constant_values=fill)


@jax.jit
def _first_token(logits: jax.Array, position: jax.Array, sampler: ds.SamplerState) -> Tuple[jax.Array, ds.SamplerState]:
    tok = ds.sample_nodes(logits[None], position[None], sampler)
    return tok[0], ds.mark_seen(sampler, tok, jnp.int32(1))


class TurboBackend:
    """Shared behaviour. Subclasses provide the kernels and say which state is volatile."""

    arch: str = ""
    cfg: Any = None
    vocab_size: int = 0
    # Cache sizes, ascending. Few on purpose: attention skips unused tiles, so a roomy cache only costs memory,
    # while every extra size recompiles all kernels in the middle of a growing conversation.
    caps: Tuple[int, ...] = ()
    chunks: Tuple[int, ...] = ()   # prefill widths to compile for, ascending
    spec_width: int = 1            # most tokens one step can emit
    gang_sizes: Tuple[int, ...] = (1,)  # how many requests one device pass may advance, ascending
    gang_bytes: int = 0            # rough temporary memory per request in a pass
    stop_ids: np.ndarray = np.asarray([-1], np.int32)  # terminators; the engine fills these in

    # -- sizes ---------------------------------------------------------------------------------------------
    def pick_cap(self, tokens: int) -> int:
        return next((c for c in self.caps if c >= tokens), self.caps[-1])

    def state_bytes(self, cap: int) -> int:
        shapes = jax.eval_shape(lambda: self.init_state(cap))
        return int(sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(shapes)))

    def next_chunk(self, remaining: int) -> int:
        """How many prompt tokens to feed next."""
        return min(remaining, self.chunks[-1])

    def _pad(self, ids: Sequence[int], start: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        width = next(c for c in self.chunks if c >= len(ids))
        toks = np.zeros((1, width), np.int32)
        toks[0, : len(ids)] = ids
        return toks, (start + np.arange(width, dtype=np.int32))[None], (np.arange(width) < len(ids))[None]

    # -- request steps ---------------------------------------------------------------------------------------
    def init_state(self, cap: int) -> Any:
        raise NotImplementedError

    def prefill(self, stream: Stream, ids: Sequence[int]) -> None:
        """Consume at most ``chunks[-1]`` prompt tokens."""
        raise NotImplementedError

    def step(self, stream: Stream, limit: int) -> List[int]:
        """Emit at least 1 and at most ``limit`` tokens, ending early at a terminator."""
        raise NotImplementedError

    compile_in_background: bool = True

    # -- compilation -----------------------------------------------------------------------------------------
    def kernels(self, cap: int) -> Iterator[Tuple[Any, Tuple[Any, ...]]]:
        """The kernels one stream of this capacity needs, each with the shapes of its arguments."""
        return iter(())

    def compile_ahead(self, cap: int) -> int:
        """Compile the kernels for one capacity without running them, which can happen next to live requests.

        Otherwise the first conversation to outgrow a cache size would freeze everybody for the minutes this takes.
        """
        ready = self.__dict__.setdefault("_ready", {})
        made = 0
        for kernel, args in self.kernels(cap):
            key = (kernel, cap, args[2].shape)
            if key not in ready:
                shapes = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), args)
                ready[key] = kernel.lower(*shapes).compile()
                made += 1
        return made

    def _launch(self, kernel: Any, cap: int, *args: Any) -> Any:
        """Run a kernel, with the program `compile_ahead` made for it if there is one."""
        return self.__dict__.get("_ready", {}).get((kernel, cap, args[2].shape), kernel)(*args)

    def _gang_program(self, args: Tuple[Any, ...], key: Tuple[int, int]) -> Optional[Any]:
        """The compiled batched kernel for `(streams, capacity)`, or None while it is still compiling.

        A second user must not freeze the first one for the minute this can take, so it happens on the side and
        streams keep taking single steps until it is ready.
        """
        programs = self.__dict__.setdefault("_programs", {})
        if key not in programs:
            programs[key] = None
            shapes = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), args)

            def build() -> None:
                try:
                    programs[key] = self._gang.lower(*shapes).compile()
                except Exception as exc:  # e.g. out of memory: single steps still work
                    logger.warning("no batched kernel for %d streams at capacity %d: %s", *key, exc)

            if self.compile_in_background:
                threading.Thread(target=build, name="trill-compile", daemon=True).start()
            else:
                build()
        return programs[key]

    def can_gang(self, stream: Stream) -> bool:
        """May this stream join a batched pass right now?"""
        return len(self.gang_sizes) > 1 and stream.cap - stream.length >= self.spec_width

    def step_many(self, streams: Sequence[Stream], limits: Sequence[int]) -> List[List[int]]:
        """Advance several streams of equal capacity. ``len(streams)`` must be one of ``gang_sizes``."""
        return [self.step(s, n) for s, n in zip(streams, limits)]

    def first_token(self, stream: Stream) -> int:
        tok, stream.sampler = _first_token(stream.state.logits, jnp.int32(stream.length), stream.sampler)
        stream.cur = int(tok)
        return stream.cur

    def sync(self, stream: Stream) -> None:
        jax.block_until_ready(stream.state.logits)

    # -- StateOps for the prefix store -------------------------------------------------------------------------
    def snapshot(self, state: Any) -> Any:
        raise NotImplementedError

    def restore(self, state: Any, snap: Any, length: int) -> Any:
        raise NotImplementedError

    def clone(self, state: Any) -> Any:
        return copy_tree(state)

    def grow(self, state: Any, cap: int) -> Optional[Any]:
        """Same content with room for ``cap`` tokens, or None if this state cannot be extended."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Muse Glimmer 1.5
# ---------------------------------------------------------------------------

class MuseState(NamedTuple):
    cache: Any             # MuseTurboCache: SWA rings (volatile) + global KV (linear)
    df: Optional[Any]      # DFlash2Cache ring (volatile)
    logits: jax.Array      # [V] after the last prefilled token


class MuseBackend(TurboBackend):
    arch = "muse_glimmer"

    def __init__(
        self,
        cfg: Any,
        params: Any,
        df_params: Optional[Any] = None,
        *,
        caps: Sequence[int] = (32768, 131072, 524288, 1048576),
        chunks: Sequence[int] = (64, 512),
        tree_size: int = 32,
        burst: int = 4,
        gang_sizes: Sequence[int] = (1, 2, 4),
    ) -> None:
        from trill.models import muse_turbo as mt

        self._mt = mt
        self.cfg, self.params = cfg, params
        self.df_params = df_params if cfg.dflash is not None else None
        self.vocab_size = int(cfg.vocab_size)
        self.caps, self.chunks = tuple(caps), tuple(chunks)
        self.burst = max(1, int(burst))
        self.gang_sizes = tuple(gang_sizes)
        spec = self.df_params is not None
        block = int(cfg.dflash.block_size) if spec else 1
        self.spec_width = block

        def sync_drafter(dfp, hidden, pos, valid, df):
            return mt.dflash2_commit_context(dfp, hidden, pos, valid, df, df_cfg=cfg.dflash) if spec else df

        @functools.partial(jax.jit, donate_argnums=(4, 5))
        def prefill(p, dfp, ids, pos, cache, df, valid):
            out = mt.muse_turbo_forward(
                p, ids, pos, cache, cfg=cfg, valid_mask=valid, write_kv=True, return_all_logits=False, capture_dflash_hidden=spec
            )
            return out["cache"], sync_drafter(dfp, out.get("target_hidden"), pos, valid, df), out["logits"][0]

        @functools.partial(jax.jit, donate_argnums=(3, 4))
        def burst_step(p, dfp, cur, cache, df, sampler, limit, stop):
            """Plain decoding, several tokens per host round trip."""

            def body(st):
                i, cur, cache, df, sampler, toks, _ = st
                pos = cache.seq_len
                out = mt.muse_turbo_forward(
                    p, cur.reshape(1, 1), pos[:, None], cache, cfg=cfg, write_kv=True, return_all_logits=False, capture_dflash_hidden=spec
                )
                df = sync_drafter(dfp, out.get("target_hidden"), pos[:, None], jnp.ones((1, 1), jnp.bool_), df)
                tok = ds.sample_nodes(out["logits"], pos + 1, sampler)
                sampler = ds.mark_seen(sampler, tok, jnp.int32(1))
                return i + 1, tok[0], out["cache"], df, sampler, toks.at[i].set(tok[0]), jnp.any(tok[0] == stop)

            toks = jnp.zeros((self.burst,), jnp.int32)
            init = (jnp.int32(0), cur, cache, df, sampler, toks, jnp.bool_(False))
            n, _, cache, df, sampler, toks, _ = jax.lax.while_loop(lambda st: (st[0] < limit) & ~st[-1], body, init)
            return toks, n, cache, df, sampler

        @functools.partial(jax.jit, donate_argnums=(3, 4))
        def tree_step(p, dfp, cur, cache, df, sampler, limit, stop):
            """Draft a tree, verify it in one pass and commit the accepted path."""
            start = cache.seq_len[0]
            _, cands, lattice, _ = mt.dflash2_draft_block(dfp, p.embed_tokens, cur[None], cache.seq_len, df, df_cfg=cfg.dflash)
            slots = start + 1 + jnp.arange(block - 1, dtype=jnp.int32)
            scores = ds.couple_scores(lattice[0], cands[0], slots, sampler)
            ids, pos, mask, parents = mt.build_optimal_tree_b1(cur, start, cands[0], scores, tree_size=tree_size, tau=1.0)
            out = mt.muse_turbo_forward(
                p, ids[None], pos[None], cache, cfg=cfg, window_mask=mask[None], write_kv=False,
                return_all_logits=True, capture_dflash_hidden=True, return_new_kv=True, min_m=tree_size,
            )
            choice = ds.sample_nodes(out["logits"][0], pos + 1, sampler, path_ids=ds.tree_path_ids(ids, mask))
            toks, nodes, n, _ = ds.accept_tree(choice, ids, parents, max_depth=block)
            n = ds.clip_emitted(toks, n, limit, stop)
            cache = mt.commit_tree_kv_b1(cache, out["new_kv"], nodes, n, start)
            offs = jnp.arange(block, dtype=jnp.int32)
            df = sync_drafter(dfp, out["target_hidden"][:, :, nodes, :], (start + offs)[None], (offs < n)[None], df)
            return toks, n, cache, df, ds.mark_seen(sampler, toks, n)

        @functools.partial(jax.jit, donate_argnums=(3, 4))
        def gang_step(p, dfp, curs, caches, dfs, samplers, limits, stop):
            """`tree_step` for several requests in one pass. Each keeps its own cache; without a drafter the
            "tree" is just the current token."""
            b, size = len(caches), tree_size if spec else 1
            starts = jnp.concatenate([c.seq_len for c in caches])
            offs = jnp.arange(block, dtype=jnp.int32)
            if spec:
                df = mt.DFlash2Cache(*(jnp.concatenate(x, axis=a) for x, a in zip(zip(*dfs), (1, 1, 0, 0))))
                _, cands, lattice, _ = mt.dflash2_draft_block(dfp, p.embed_tokens, curs, starts, df, df_cfg=cfg.dflash)
                scores = jnp.stack([
                    ds.couple_scores(lattice[i], cands[i], starts[i] + 1 + offs[:-1], st) for i, st in enumerate(samplers)
                ])
                ids, pos, mask, parents = jax.vmap(functools.partial(mt.build_optimal_tree_b1, tree_size=size, tau=1.0))(
                    curs, starts, cands, scores
                )
            else:
                ids, pos = curs[:, None], starts[:, None]
                mask, parents = jnp.ones((b, 1, 1), jnp.bool_), jnp.full((b, 1), -1, jnp.int32)

            own = lambda name: None if getattr(caches[0], name) is None else tuple(getattr(c, name) for c in caches)  # noqa: E731
            joint = mt.MuseTurboCache(
                swa_k=jnp.concatenate(own("swa_k"), axis=2), swa_v=jnp.concatenate(own("swa_v"), axis=2),
                swa_pos=jnp.concatenate(own("swa_pos")), seq_len=starts, glob_k=own("glob_k"), glob_v=own("glob_v"),
                glob_pos=own("glob_pos"), glob_k_scale=own("glob_k_scale"), glob_v_scale=own("glob_v_scale"),
            )
            out = mt.muse_turbo_forward(
                p, ids, pos, joint, cfg=cfg, window_mask=mask, write_kv=False, return_all_logits=True,
                capture_dflash_hidden=spec, return_new_kv=True, min_m=max(8, size),
            )
            choice = ds.sample_nodes_many(out["logits"], pos + 1, samplers, path_ids=jax.vmap(ds.tree_path_ids)(ids, mask))
            nk, nv, nkg, nvg = out["new_kv"]
            toks, nodes, counts, new_caches, new_samplers = [], [], [], [], []
            for i in range(b):
                tk, nd, n, _ = ds.accept_tree(choice[i], ids[i], parents[i], max_depth=block)
                n = ds.clip_emitted(tk, n, limits[i], stop)
                kv = (nk[:, :, i : i + 1], nv[:, :, i : i + 1], nkg[:, i : i + 1], nvg[:, i : i + 1])
                new_caches.append(mt.commit_tree_kv_b1(caches[i], kv, nd, n, starts[i]))
                new_samplers.append(ds.mark_seen(samplers[i], tk, n))
                toks.append(tk), nodes.append(nd), counts.append(n)
            toks, nodes, counts = jnp.stack(toks), jnp.stack(nodes), jnp.stack(counts)
            if spec:
                hidden = jnp.take_along_axis(out["target_hidden"], nodes[None, :, :, None], axis=2)
                df = sync_drafter(dfp, hidden, starts[:, None] + offs, offs < counts[:, None], df)
                dfs = tuple(
                    mt.DFlash2Cache(df.ctx_k[:, i : i + 1], df.ctx_v[:, i : i + 1], df.ctx_pos[i : i + 1], df.ctx_len[i : i + 1])
                    for i in range(b)
                )
            return toks, counts, tuple(new_caches), dfs, tuple(new_samplers)

        self._prefill, self._burst, self._tree, self._gang = prefill, burst_step, tree_step if spec else None, gang_step
        self.gang_bytes = int(1.3 * 1024**3) if spec else int(0.1 * 1024**3)  # mostly the grouped lm_head product

    def init_state(self, cap: int) -> MuseState:
        cfg, d = self.cfg, self.cfg.dflash
        cache = self._mt.init_muse_turbo_cache(
            1, swa_cap=min(int(cfg.sliding_window), cap), glob_cap=cap, num_macro_blocks=cfg.num_hidden_layers // 4,
            num_kv_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim,
        )
        df = None
        if self.df_params is not None:
            df = self._mt.init_dflash2_cache(
                1, cap=min(cap, int(d.sliding_window)), num_layers=d.num_hidden_layers, num_kv_heads=d.num_key_value_heads, head_dim=d.head_dim
            )
        return MuseState(cache, df, jnp.zeros((self.vocab_size,), jnp.float32))

    def prefill(self, stream: Stream, ids: Sequence[int]) -> None:
        toks, pos, valid = self._pad(ids, stream.length)
        st = stream.state
        stream.state = MuseState(*self._launch(
            self._prefill, stream.cap, self.params, self.df_params, jnp.asarray(toks), jnp.asarray(pos), st.cache, st.df, jnp.asarray(valid)
        ))
        stream.fed.extend(int(t) for t in ids)

    def step(self, stream: Stream, limit: int) -> List[int]:
        st, cur = stream.state, jnp.int32(stream.cur)
        room = stream.cap - stream.length
        args = (self.params, self.df_params, cur, st.cache, st.df, stream.sampler)
        if self._tree is not None and room >= self.spec_width:
            kernel = self._tree
        else:
            kernel, limit = self._burst, min(limit, room, self.burst)
        toks, n, cache, df, stream.sampler = self._launch(kernel, stream.cap, *args, jnp.int32(limit), self.stop_ids)
        stream.state = MuseState(cache, df, st.logits)
        toks, n = jax.device_get((toks, n))
        return stream.advance(toks[: int(n)])

    def step_many(self, streams: Sequence[Stream], limits: Sequence[int]) -> List[List[int]]:
        if len(streams) == 1:
            return super().step_many(streams, limits)
        args = (
            self.params, self.df_params, jnp.asarray([s.cur for s in streams], jnp.int32), tuple(s.state.cache for s in streams),
            tuple(s.state.df for s in streams), tuple(s.sampler for s in streams), jnp.asarray(limits, jnp.int32), self.stop_ids,
        )
        program = self._gang_program(args, (len(streams), streams[0].cap))
        if program is None:
            return super().step_many(streams, limits)
        toks, counts, caches, dfs, samplers = program(*args)
        for s, cache, df, sampler in zip(streams, caches, dfs, samplers):
            s.state, s.sampler = MuseState(cache, df, s.state.logits), sampler
        toks, counts = jax.device_get((toks, counts))
        return [s.advance(row[: int(n)]) for s, row, n in zip(streams, toks, counts)]

    def kernels(self, cap: int) -> Iterator[Tuple[Any, Tuple[Any, ...]]]:
        st = jax.eval_shape(lambda: self.init_state(cap))
        head, one = (self.params, self.df_params), jnp.int32(0)
        for width in self.chunks:
            ids = jnp.zeros((1, width), jnp.int32)
            yield self._prefill, (*head, ids, ids, st.cache, st.df, jnp.zeros((1, width), jnp.bool_))
        for kernel in (self._tree, self._burst):
            if kernel is not None:
                yield kernel, (*head, one, st.cache, st.df, ds.make_sampler_state(self.vocab_size), one, self.stop_ids)

    def snapshot(self, state: MuseState) -> Any:
        c = state.cache
        return copy_tree((c.swa_k, c.swa_v, c.swa_pos, state.df, state.logits))

    def restore(self, state: MuseState, snap: Any, length: int) -> MuseState:
        # Global KV needs no rewind: attention ignores entries at positions >= seq_len.
        swa_k, swa_v, swa_pos, df, logits = copy_tree(snap)
        cache = state.cache._replace(swa_k=swa_k, swa_v=swa_v, swa_pos=swa_pos, seq_len=jnp.full((1,), length, jnp.int32))
        return MuseState(cache, df, logits)

    def grow(self, state: MuseState, cap: int) -> Optional[MuseState]:
        c = state.cache
        if c.swa_k.shape[3] != min(int(self.cfg.sliding_window), cap):
            return None  # allocated smaller than the attention window: ring slots would move
        gk, gv, sk, sv = c.glob_k, c.glob_v, c.glob_k_scale, c.glob_v_scale
        want = jax.eval_shape(lambda: self.init_state(cap)).cache
        if want.glob_k.dtype == jnp.int8 and gk.dtype != jnp.int8:
            (gk, sk), (gv, sv) = self._mt._quant_kv_int8(gk), self._mt._quant_kv_int8(gv)
        cache = c._replace(
            glob_k=_grow_axis(gk, 2, cap), glob_v=_grow_axis(gv, 2, cap), glob_pos=_grow_axis(c.glob_pos, 1, cap, -1),
            glob_k_scale=_grow_axis(sk, 2, cap, 1), glob_v_scale=_grow_axis(sv, 2, cap, 1),
        )
        return state._replace(cache=cache)


# ---------------------------------------------------------------------------
# Qwen4 35B-A3B
# ---------------------------------------------------------------------------

class QwenState(NamedTuple):
    cache: Any                     # Qwen4TurboCache: GDN / conv (volatile) + KV and indexer keys (linear)
    ring: Optional[Tuple[jax.Array, jax.Array, jax.Array]]  # DFlash-2 context ring (volatile)
    logits: jax.Array


class Qwen4Backend(TurboBackend):
    arch = "qwen4"

    def __init__(
        self,
        cfg: Any,
        params: Any,
        ple_table: Any,
        df_params: Optional[Any] = None,
        *,
        caps: Sequence[int] = (2048, 32768, 131072, 262144),
        chunks: Sequence[int] = (64, 512),
        gang_sizes: Sequence[int] = (1, 2, 4),
    ) -> None:
        from trill.models import qwen4_hadamard as qh
        from trill.models.qwen4_turbo import init_qwen4_cache

        self._init_cache = init_qwen4_cache
        self.cfg, self.params, self.ple_table, self.df_params = cfg, params, ple_table, df_params
        self.vocab_size = int(cfg.vocab_size)
        self.caps, self.chunks = tuple(caps), tuple(chunks)
        self.spec_width = 8 if df_params is not None else 1
        self.gang_sizes = tuple(gang_sizes)
        # Every drafted token keeps a candidate of all recurrent states until the accepted length is known.
        n_gdn = cfg.num_hidden_layers - cfg.num_hidden_layers // cfg.full_attention_interval
        self.gang_bytes = self.spec_width * n_gdn * 32 * 128 * 128 * 4
        spec, ratio = df_params is not None, cfg.indexer_compress_ratio
        forward = functools.partial(qh.qwen4_hadamard_forward, eps=cfg.rms_norm_eps, indexer_budget=cfg.indexer_budget)

        def draft(p, dfp, anchor, at, ring, sampler):
            cands, lattice = qh.qwen4_dflash2_lattice_b1(dfp, p.embed_tokens, p.lm_head, anchor, at, *ring)
            slots = at + 1 + jnp.arange(cands.shape[0], dtype=jnp.int32)
            return qh.walk_lattice(cands, ds.couple_scores(lattice, cands, slots, sampler))

        @functools.partial(jax.jit, donate_argnums=(5, 6))
        def prefill(p, dfp, ids, pos, ple, cache, ring, valid, last):
            out = forward(p, ids, pos, ple, cache, valid, write_kv=True, capture_dflash_tap=spec, logits_at=last)
            ring = qh.qwen4_dflash2_commit_ctx(dfp, out["tap5"], pos, valid, *ring) if spec else ring
            return out["cache"], ring, out["logits"][0, 0]

        @functools.partial(jax.jit, donate_argnums=(4, 5))
        def plain_step(p, dfp, cur, ple, cache, ring, sampler):
            pos = cache.seq_len[:, None]
            out = forward(p, cur.reshape(1, 1), pos, ple, cache, None, write_kv=True, capture_dflash_tap=spec)
            ring = qh.qwen4_dflash2_commit_ctx(dfp, out["tap5"], pos, jnp.ones((1, 1), jnp.bool_), *ring) if spec else ring
            tok = ds.sample_nodes(out["logits"][0], pos[0] + 1, sampler)
            return tok, jnp.int32(1), out["cache"], ring, ds.mark_seen(sampler, tok, jnp.int32(1))

        @functools.partial(jax.jit, donate_argnums=(4, 5))
        def spec_step(p, dfp, block, ple, cache, ring, sampler, limit, stop):
            """Verify a draft, commit what was accepted and draft the next block, in one round trip."""
            offs = jnp.arange(block.shape[0], dtype=jnp.int32)
            start = cache.seq_len[0]
            pos = start + offs
            out = forward(p, block[None], pos[None], ple, cache, None, write_kv=False, return_cand=True, capture_dflash_tap=True)
            choice = ds.sample_nodes(out["logits"][0], pos + 1, sampler, path_ids=ds.chain_path_ids(block[1:]))
            toks, n = ds.accept_chain(choice, block[1:])
            n = ds.clip_emitted(toks, n, limit, stop)
            cache = qh.qwen4_commit_verified(cache, out, n, ratio=ratio)
            ring = qh.qwen4_dflash2_commit_ctx(dfp, out["tap5"], pos[None], (offs < n)[None], *ring)
            sampler = ds.mark_seen(sampler, toks, n)
            return toks, n, cache, ring, sampler, draft(p, dfp, toks[n - 1], start + n, ring, sampler)

        @functools.partial(jax.jit, donate_argnums=(4, 5))
        def gang_step(p, dfp, blocks, ple, caches, rings, samplers, limits, stop):
            """`spec_step` for several requests in one pass. Without a drafter the block is one token wide."""
            b, m = blocks.shape
            offs = jnp.arange(m, dtype=jnp.int32)
            starts = jnp.concatenate([c.seq_len for c in caches])
            pos = starts[:, None] + offs
            join = lambda name, axis: jnp.concatenate([getattr(c, name) for c in caches], axis=axis)  # noqa: E731
            own = lambda name: tuple(getattr(c, name) for c in caches)  # noqa: E731
            long_ctx = caches[0].idx_k is not None  # short caches are small enough to simply join
            joint = caches[0]._replace(
                gdn_ssm=join("gdn_ssm", 1), gdn_conv=join("gdn_conv", 1), ple_conv=join("ple_conv", 0), seq_len=starts,
                mtp_k=join("mtp_k", 0), mtp_v=join("mtp_v", 0),
                kv_k=own("kv_k") if long_ctx else join("kv_k", 1), kv_v=own("kv_v") if long_ctx else join("kv_v", 1),
                idx_k=own("idx_k") if long_ctx else None, idx_c=own("idx_c") if long_ctx else None,
            )
            out = forward(p, blocks, pos, ple, joint, None, write_kv=False, return_cand=True, capture_dflash_tap=spec)
            paths = jax.vmap(ds.chain_path_ids)(blocks[:, 1:]) if m > 1 else jnp.full((b, 1, 1), -1, jnp.int32)
            choice = ds.sample_nodes_many(out["logits"], pos + 1, samplers, path_ids=paths)
            batch_axis = {"cand_ssm": 2, "cand_conv": 2, "cand_ple_conv": 1, "k_new_all": 1, "v_new_all": 1, "ik_new_all": 1, "ic_new_all": 1}
            toks, counts, new_caches, new_rings, new_samplers = [], [], [], [], []
            for i in range(b):
                tk, n = ds.accept_chain(choice[i], blocks[i, 1:])
                n = ds.clip_emitted(tk, n, limits[i], stop)
                mine = {k: jax.lax.slice_in_dim(out[k], i, i + 1, axis=a) for k, a in batch_axis.items() if k in out}
                new_caches.append(qh.qwen4_commit_verified(caches[i], mine, n, ratio=ratio))
                new_rings.append(
                    qh.qwen4_dflash2_commit_ctx(dfp, out["tap5"][:, i : i + 1], pos[i : i + 1], (offs < n)[None], *rings[i]) if spec else rings[i]
                )
                new_samplers.append(ds.mark_seen(samplers[i], tk, n))
                toks.append(tk), counts.append(n)
            drafts = None
            if spec:
                ends = starts + jnp.stack(counts)
                ring = tuple(jnp.stack(x) for x in zip(*new_rings))
                last = jnp.stack([t[n - 1] for t, n in zip(toks, counts)])
                cands, lattice = jax.vmap(lambda a, at, *r: qh.qwen4_dflash2_lattice_b1(dfp, p.embed_tokens, p.lm_head, a, at, *r))(last, ends, *ring)
                drafts = jnp.stack([
                    qh.walk_lattice(cands[i], ds.couple_scores(lattice[i], cands[i], ends[i] + 1 + offs[:-1], new_samplers[i])) for i in range(b)
                ])
            return jnp.stack(toks), jnp.stack(counts), tuple(new_caches), tuple(new_rings), tuple(new_samplers), drafts

        self._prefill, self._plain, self._spec, self._draft, self._gang = prefill, plain_step, spec_step, jax.jit(draft), gang_step

    def init_state(self, cap: int) -> QwenState:
        cache = self._init_cache(1, cap, self.cfg, mtp=False)
        ring = None
        if self.df_params is not None:
            n = 2048
            ring = (jnp.zeros((5, 1, n, 2, 128), jnp.bfloat16), jnp.zeros((5, 1, n, 2, 128), jnp.bfloat16), jnp.full((1, n), -1, jnp.int32))
        return QwenState(cache, ring, jnp.zeros((self.vocab_size,), jnp.float32))

    def _ple(self, ids: np.ndarray, fed: Sequence[int]) -> jax.Array:
        """Host n-gram embeddings for ``ids`` ``[1, T]``, which follow the tokens in ``fed``."""
        prev = np.asarray([([self.cfg.eos_token_id] * 2 + list(fed[-2:]))[-2:]], np.int64)
        return jnp.asarray(self.ple_table.gather_no_advance(ids, prev), jnp.bfloat16)

    def prefill(self, stream: Stream, ids: Sequence[int]) -> None:
        toks, pos, valid = self._pad(ids, stream.length)
        toks = np.where(valid, toks, self.cfg.eos_token_id).astype(np.int32)
        st = stream.state
        stream.state = QwenState(*self._launch(
            self._prefill, stream.cap, self.params, self.df_params, jnp.asarray(toks), jnp.asarray(pos), self._ple(toks, stream.fed),
            st.cache, st.ring, jnp.asarray(valid), jnp.int32(len(ids) - 1),
        ))
        stream.fed.extend(int(t) for t in ids)
        stream.draft = None

    def _block(self, stream: Stream) -> np.ndarray:
        """The current token followed by its draft."""
        if self.df_params is None:
            return np.asarray([stream.cur], np.int32)
        if stream.draft is None:
            args = (jnp.int32(stream.cur), jnp.int32(stream.length), stream.state.ring, stream.sampler)
            stream.draft = np.asarray(self._draft(self.params, self.df_params, *args))
        return np.concatenate([[stream.cur], stream.draft]).astype(np.int32)

    def step_many(self, streams: Sequence[Stream], limits: Sequence[int]) -> List[List[int]]:
        if len(streams) == 1:
            return super().step_many(streams, limits)
        blocks = np.stack([self._block(s) for s in streams])
        ple = jnp.concatenate([self._ple(blocks[i : i + 1], s.fed) for i, s in enumerate(streams)])
        args = (
            self.params, self.df_params, jnp.asarray(blocks), ple, tuple(s.state.cache for s in streams),
            tuple(s.state.ring for s in streams), tuple(s.sampler for s in streams), jnp.asarray(limits, jnp.int32), self.stop_ids,
        )
        program = self._gang_program(args, (len(streams), streams[0].cap))
        if program is None:
            return super().step_many(streams, limits)
        toks, counts, caches, rings, samplers, drafts = program(*args)
        for s, cache, ring, sampler in zip(streams, caches, rings, samplers):
            s.state, s.sampler = QwenState(cache, ring, s.state.logits), sampler
        toks, counts, drafts = jax.device_get((toks, counts, drafts))
        for i, s in enumerate(streams):
            s.draft = None if drafts is None else drafts[i]
        return [s.advance(row[: int(n)]) for s, row, n in zip(streams, toks, counts)]

    def step(self, stream: Stream, limit: int) -> List[int]:
        st = stream.state
        if self.df_params is not None and stream.cap - stream.length >= self.spec_width:
            block = self._block(stream)
            toks, n, cache, ring, stream.sampler, draft = self._launch(
                self._spec, stream.cap, self.params, self.df_params, jnp.asarray(block), self._ple(block[None], stream.fed), st.cache, st.ring,
                stream.sampler, jnp.int32(limit), self.stop_ids,
            )
            toks, n, stream.draft = jax.device_get((toks, n, draft))
        else:
            cur = np.asarray([[stream.cur]], np.int32)
            toks, n, cache, ring, stream.sampler = self._launch(
                self._plain, stream.cap, self.params, self.df_params, jnp.int32(stream.cur), self._ple(cur, stream.fed), st.cache, st.ring,
                stream.sampler,
            )
            toks, n = jax.device_get((toks, n))
            stream.draft = None
        stream.state = QwenState(cache, ring, st.logits)
        return stream.advance(toks[: int(n)])

    def kernels(self, cap: int) -> Iterator[Tuple[Any, Tuple[Any, ...]]]:
        st = jax.eval_shape(lambda: self.init_state(cap))
        head, one = (self.params, self.df_params), jnp.int32(0)
        ple = lambda n: jax.eval_shape(lambda: self._ple(np.zeros((1, n), np.int32), ()))  # noqa: E731
        for width in self.chunks:
            ids = jnp.zeros((1, width), jnp.int32)
            yield self._prefill, (*head, ids, ids, ple(width), st.cache, st.ring, jnp.zeros((1, width), jnp.bool_), one)
        sampler = ds.make_sampler_state(self.vocab_size)
        if self.df_params is not None:
            n = self.spec_width
            yield self._spec, (*head, jnp.zeros((n,), jnp.int32), ple(n), st.cache, st.ring, sampler, one, self.stop_ids)
        yield self._plain, (*head, one, ple(1), st.cache, st.ring, sampler)

    def snapshot(self, state: QwenState) -> Any:
        c = state.cache
        return copy_tree((c.gdn_ssm, c.gdn_conv, c.ple_conv, state.ring, state.logits))

    def restore(self, state: QwenState, snap: Any, length: int) -> QwenState:
        ssm, conv, ple_conv, ring, logits = copy_tree(snap)
        cache = state.cache._replace(gdn_ssm=ssm, gdn_conv=conv, ple_conv=ple_conv, seq_len=jnp.full((1,), length, jnp.int32))
        return QwenState(cache, ring, logits)

    def grow(self, state: QwenState, cap: int) -> Optional[QwenState]:
        c = state.cache
        if c.idx_k is None:
            return None  # short caches keep no indexer keys, which a longer context would need
        return state._replace(cache=c._replace(
            kv_k=_grow_axis(c.kv_k, 2, cap), kv_v=_grow_axis(c.kv_v, 2, cap),
            idx_k=_grow_axis(c.idx_k, 2, cap), idx_c=_grow_axis(c.idx_c, 2, cap // self.cfg.indexer_compress_ratio),
        ))


# ---------------------------------------------------------------------------
# Mistral 5 Nano
# ---------------------------------------------------------------------------

class MistralState(NamedTuple):
    cache: Any             # Mistral5TurboCache: GDP / conv (volatile) + KV and indexer keys (linear)
    hidden: jax.Array      # [1, D] after the last consumed token, input of the MTP drafter
    logits: jax.Array


class Mistral5Backend(TurboBackend):
    """The forward pass is split over host-resolved expert tiers, so only sampling is fused here."""

    arch = "mistral5"

    def __init__(self, cfg: Any, engine: Any, *, use_mtp: bool, caps: Sequence[int] = (2048, 32768, 131072)) -> None:
        from trill.models.mistral5_turbo import init_mistral5_cache

        self._init_cache = init_mistral5_cache
        self.cfg, self.engine, self.use_mtp = cfg, engine, bool(use_mtp)
        self.vocab_size = int(cfg.vocab_size)
        self.caps = tuple(caps)
        self.spec_width = 2 if use_mtp else 1
        # A chunk may not need more distinct experts than there are hot slots.
        widest = min(16, engine.tier.hot_slots // cfg.num_experts_per_tok)
        if widest < 1:
            raise ValueError("Insufficient Mistral 5 hot_slots for a single token")
        self.chunks = tuple(w for w in (1, 2, 4, 8, 16) if w <= widest)

        @jax.jit
        def choose(logits, block, start, sampler, limit, stop):
            offs = jnp.arange(block.shape[0], dtype=jnp.int32)
            choice = ds.sample_nodes(logits, start + 1 + offs, sampler, path_ids=ds.chain_path_ids(block[1:]) if block.shape[0] > 1 else None)
            toks, n = ds.accept_chain(choice, block[1:])
            n = ds.clip_emitted(toks, n, limit, stop)
            return toks, n, ds.mark_seen(sampler, toks, n)

        self._choose = choose

    def next_chunk(self, remaining: int) -> int:
        # Padding would pull experts for tokens that do not exist, so use exact power-of-two pieces.
        return max(w for w in self.chunks if w <= remaining)

    def init_state(self, cap: int) -> MistralState:
        cfg = self.cfg
        return MistralState(
            self._init_cache(1, cap=cap, cfg=cfg), jnp.zeros((1, cfg.hidden_size), jnp.bfloat16), jnp.zeros((self.vocab_size,), jnp.float32)
        )

    def prefill(self, stream: Stream, ids: Sequence[int]) -> None:
        pos = (stream.length + jnp.arange(len(ids), dtype=jnp.int32))[None]
        out = self.engine.forward(jnp.asarray([list(ids)], jnp.int32), pos, stream.state.cache, write_kv=True, donate=True)
        stream.state = MistralState(out["cache"], out["hidden"][:, -1, :], out["logits"][0, -1].astype(jnp.float32))
        stream.fed.extend(int(t) for t in ids)

    def step(self, stream: Stream, limit: int) -> List[int]:
        st, start = stream.state, stream.length
        spec = self.use_mtp and stream.cap - start >= 2
        block = jnp.asarray([stream.cur], jnp.int32)
        if spec:
            draft = self.engine.draft_mtp3_b1(st.hidden, block[0], depth=1, noise=(stream.sampler, jnp.int32(start + 1)))
            block = jnp.concatenate([block, draft])
        pos = (start + jnp.arange(block.shape[0], dtype=jnp.int32))[None]
        out = self.engine.forward(block[None], pos, st.cache, write_kv=not spec, donate=not spec)
        toks, n, stream.sampler = self._choose(
            out["logits"][0].astype(jnp.float32), block, jnp.int32(start), stream.sampler, jnp.int32(limit), self.stop_ids
        )
        toks, n = jax.device_get((toks, n))
        n = int(n)
        cache = self.engine.commit_mtp_b1(st.cache, out, n, start) if spec else out["cache"]
        stream.state = MistralState(cache, out["hidden"][:, n - 1, :], st.logits)
        return stream.advance(toks[:n])

    def snapshot(self, state: MistralState) -> Any:
        return copy_tree((state.cache.ssm, state.cache.conv, state.hidden, state.logits))

    def restore(self, state: MistralState, snap: Any, length: int) -> MistralState:
        ssm, conv, hidden, logits = copy_tree(snap)
        cache = state.cache._replace(ssm=ssm, conv=conv, seq_len=jnp.full((1,), length, jnp.int32))
        return MistralState(cache, hidden, logits)

    def grow(self, state: MistralState, cap: int) -> MistralState:
        c = state.cache
        return state._replace(cache=c._replace(
            kv_k=_grow_axis(c.kv_k, 2, cap), kv_v=_grow_axis(c.kv_v, 2, cap), idx_k=_grow_axis(c.idx_k, 2, cap)
        ))


__all__ = [
    "Mistral5Backend",
    "MuseBackend",
    "Qwen4Backend",
    "Stream",
    "TurboBackend",
]
