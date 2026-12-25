"""Prefix reuse for models whose state cannot simply be truncated.

A plain transformer can reuse any shared prefix by dropping the KV entries behind it. The three TrillEngine
targets cannot: Qwen4 and Mistral 5 carry recurrent state that has already absorbed later tokens, and Muse's
sliding-window rings overwrite old entries in place. So a session keeps two kinds of state:

- **linear** arrays, addressed by token position (global KV). Rewinding them to length ``L`` is free, because
  entries at or behind ``L`` are ignored until they are overwritten.
- **volatile** arrays (recurrent state, rings, drafter context, last logits). These are only valid at the exact
  length they were captured, so the store keeps a few small *checkpoints* of them.

Checkpoints are taken where a later request can actually resume:

- at the end of each prompt ("turn"): the client re-renders the reply on the next turn, often without its
  reasoning, so the shared prefix usually ends exactly there;
- at a *branch point*: when a prompt shares more tokens with a stored session than any checkpoint covers, that
  length is a prefix several conversations have in common (a system prompt with its tool definitions). The
  engine checkpoints it on the way past, and every later conversation starts from it.

Checkpointing hybrid models at branch points follows Marconi (Pan et al., "Prefix Caching for the Era of Hybrid
LLMs", arXiv:2411.19379).

The store is not thread-safe. The engine calls it while holding its device lock.
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

logger = logging.getLogger(__name__)

TURN = "turn"
BRANCH = "branch"


class StateOps(Protocol):
    """What the store needs to know about a model's state."""

    def snapshot(self, state: Any) -> Any:
        """Copy the volatile part. Must not alias ``state``, whose buffers may later be donated."""

    def restore(self, state: Any, snap: Any, length: int) -> Any:
        """Return ``state`` rewound to ``length`` with the volatile part taken from ``snap``.

        Must copy ``snap``: the result will be donated while the checkpoint stays in the store.
        """

    def clone(self, state: Any) -> Any:
        """Deep copy that shares no buffer with ``state``."""


def tree_bytes(tree: Any) -> int:
    return int(sum(getattr(x, "nbytes", 0) for x in jax.tree_util.tree_leaves(tree)))


def copy_tree(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), tree)


def out_of_memory(exc: BaseException) -> bool:
    return "RESOURCE_EXHAUSTED" in str(exc)


def common_prefix_len(a: np.ndarray, b: np.ndarray) -> int:
    m = min(a.size, b.size)
    if m == 0:
        return 0
    differs = a[:m] != b[:m]
    i = int(np.argmax(differs))
    return i if differs[i] else m


@dataclass(eq=False)  # compared by identity: the fields are arrays
class Checkpoint:
    length: int
    snap: Any
    kind: str
    has_logits: bool  # the snapshot includes the logits after its last token
    nbytes: int


@dataclass(eq=False)
class Session:
    tokens: np.ndarray            # exactly what ``state`` has consumed
    state: Any
    cap: int = 0                  # tokens ``state`` has room for
    checkpoints: List[Checkpoint] = field(default_factory=list)
    last_used: int = 0
    on_host: bool = False
    state_bytes: int = 0

    def nbytes(self) -> int:
        return self.state_bytes + sum(c.nbytes for c in self.checkpoints)


@dataclass
class Lease:
    """What a new request starts from."""

    state: Any = None                       # None: allocate a fresh state
    cap: int = 0
    reused: int = 0                         # tokens already in ``state``
    ready: bool = False                     # ``state`` already holds the logits after the whole prompt
    checkpoints: List[Checkpoint] = field(default_factory=list)
    branch_at: Optional[int] = None         # take a BRANCH checkpoint when the prefill reaches this length


class PrefixStore:
    """LRU store of finished sessions, on the device first and optionally in host RAM behind it."""

    def __init__(
        self,
        ops: StateOps,
        *,
        max_bytes: int = 4 << 30,
        max_sessions: int = 8,
        host_bytes: int = 0,
        max_turns: int = 2,
        max_branches: int = 2,
        min_branch: int = 128,
    ) -> None:
        self.ops = ops
        self.max_bytes = int(max_bytes)
        self.max_sessions = int(max_sessions)
        self.host_bytes = int(host_bytes)
        self.max_turns = max(1, int(max_turns))
        self.max_branches = max(0, int(max_branches))
        self.min_branch = max(1, int(min_branch))
        self._sessions: List[Session] = []
        self._checkpoint_bytes = 0  # size of the last one; they are all alike
        self._clock = itertools.count(1)
        self.requests = 0
        self.hits = 0
        self.prompt_tokens = 0
        self.reused_tokens = 0
        self.evictions = 0

    # -- lookup --------------------------------------------------------------------------------------------
    def _best(self, prompt: np.ndarray) -> Tuple[Optional[Session], Optional[Checkpoint], int, int]:
        """Longest resumable length, and the longest shared prefix whether resumable or not."""
        best: Tuple[Optional[Session], Optional[Checkpoint], int] = (None, None, 0)
        best_key = (0, 0, 0)
        shared = 0
        for s in self._sessions:
            lcp = common_prefix_len(prompt, s.tokens)
            shared = max(shared, min(lcp, prompt.size - 1))
            points: List[Tuple[int, Optional[Checkpoint]]] = [
                (c.length, c) for c in s.checkpoints if c.length <= lcp and (c.length < prompt.size or c.has_logits)
            ]
            if 0 < s.tokens.size <= lcp and s.tokens.size < prompt.size:
                points.append((int(s.tokens.size), None))
            for length, ckpt in points:
                key = (length, int(not s.on_host), s.last_used)
                if key > best_key:
                    best_key, best = key, (s, ckpt, length)
        return (*best, shared)

    def acquire(self, prompt: Sequence[int], free_bytes: Callable[[], Optional[int]] = lambda: None) -> Lease:
        """Find the best starting point for ``prompt`` and hand over a state the caller owns."""
        p = np.asarray(prompt, dtype=np.int32)
        self.requests += 1
        self.prompt_tokens += int(p.size)
        session, ckpt, length, shared = self._best(p)
        branch = shared if self.max_branches and shared - length >= self.min_branch else None
        if session is None:
            return Lease(branch_at=branch)

        # Taking a session ends it, so only take one this prompt continues. Resuming at the last prompt
        # counts: the reply behind it is about to be superseded by the client's own rendering of it.
        turns = [c.length for c in session.checkpoints if c.kind == TURN]
        continues = ckpt is None or (bool(turns) and length >= max(turns))
        kept = [c for c in session.checkpoints if c.length <= length]
        if not continues:
            # Forking needs a second copy. If even evicting the others leaves no room, take this one after all.
            self.make_room(session.state_bytes, free_bytes, keep=session)
            free = free_bytes()
            continues = free is not None and free < session.state_bytes
        if session.on_host:
            load = lambda tree, size: self.allocate(  # noqa: E731
                lambda: jax.tree_util.tree_map(jnp.asarray, tree), size, free_bytes, keep=session
            )
            state = load(session.state, session.state_bytes)
            kept = [Checkpoint(c.length, load(c.snap, c.nbytes), c.kind, c.has_logits, c.nbytes) for c in kept]
            ckpt = next((c for c in kept if ckpt is not None and c.length == ckpt.length), None)
        elif continues:
            state = session.state
        else:
            state = self.allocate(lambda: self.ops.clone(session.state), session.state_bytes, free_bytes, keep=session)
        if continues:
            self._sessions.remove(session)
        else:
            session.last_used = next(self._clock)
        if ckpt is not None:
            state = self.ops.restore(state, ckpt.snap, length)
        self.hits += 1
        self.reused_tokens += length
        return Lease(state, session.cap, length, length == p.size, kept, branch)

    # -- checkpoints ---------------------------------------------------------------------------------------
    def checkpoint(
        self, state: Any, length: int, kind: str, *, has_logits: bool, free_bytes: Callable[[], Optional[int]] = lambda: None
    ) -> Checkpoint:
        snap = self.allocate(lambda: self.ops.snapshot(state), self._checkpoint_bytes, free_bytes)
        self._checkpoint_bytes = tree_bytes(snap)
        return Checkpoint(int(length), snap, kind, has_logits, self._checkpoint_bytes)

    def prune(self, checkpoints: List[Checkpoint]) -> List[Checkpoint]:
        """Keep the newest turns and branch points, one checkpoint per length."""
        by_len: Dict[int, Checkpoint] = {}
        for c in checkpoints:
            old = by_len.get(c.length)
            if old is None or (c.has_logits, c.kind == BRANCH) > (old.has_logits, old.kind == BRANCH):
                by_len[c.length] = c
        ordered = [by_len[k] for k in sorted(by_len)]
        keep = {id(c) for c in [c for c in ordered if c.kind == TURN][-self.max_turns :]}
        if self.max_branches:
            keep |= {id(c) for c in [c for c in ordered if c.kind == BRANCH][-self.max_branches :]}
        return [c for c in ordered if id(c) in keep]

    # -- insertion and eviction ----------------------------------------------------------------------------
    def release(self, tokens: Sequence[int], state: Any, checkpoints: List[Checkpoint], cap: int = 0) -> None:
        """Store a finished session. ``tokens`` must be exactly what ``state`` has consumed."""
        toks = np.asarray(tokens, dtype=np.int32)
        if toks.size == 0 or self.max_sessions <= 0 or self.max_bytes <= 0:
            return
        ckpts = self.prune([c for c in checkpoints if c.length <= toks.size])
        session = Session(toks, state, cap, ckpts, next(self._clock), False, tree_bytes(state))
        if session.nbytes() > self.max_bytes:
            session.checkpoints = ckpts[-1:]  # enough to continue this conversation
        if session.nbytes() > self.max_bytes:
            # Making room for it would cost every other session, and it still would not fit.
            self.evictions += 1
            self._to_host(session)
            return
        self._sessions.append(session)
        self._enforce()

    def _device_sessions(self) -> List[Session]:
        return sorted((s for s in self._sessions if not s.on_host), key=lambda s: s.last_used)

    def device_bytes(self) -> int:
        # Forked sessions share checkpoint buffers, so count each buffer once.
        seen: Dict[int, int] = {}
        for s in self._sessions:
            if not s.on_host:
                seen[id(s.state)] = s.state_bytes
                for c in s.checkpoints:
                    seen[id(c.snap)] = c.nbytes
        return sum(seen.values())

    def _evict_one(self, keep: Optional[Session] = None) -> bool:
        """Drop the session unused for longest, or move it to host memory if it is allowed there."""
        victim = next((s for s in self._device_sessions() if s is not keep), None)
        if victim is None:
            return False
        self.evictions += 1
        self._sessions.remove(victim)
        self._to_host(victim, keep)
        return True

    def _to_host(self, session: Session, keep: Optional[Session] = None) -> None:
        """Keep a session that has left the device in host memory, if it fits there. Never drops ``keep`` for it."""
        if session.nbytes() > self.host_bytes:
            return
        try:
            state, snaps = jax.device_get((session.state, [c.snap for c in session.checkpoints]))
        except Exception as exc:  # e.g. no host memory left; whoever needed the device memory must not suffer for it
            logger.warning("a conversation could not be moved to host memory and is dropped: %s", exc)
            return
        session.state = state
        session.checkpoints = [
            Checkpoint(c.length, snap, c.kind, c.has_logits, c.nbytes) for c, snap in zip(session.checkpoints, snaps)
        ]
        session.on_host = True
        self._sessions.append(session)
        hosted = [s for s in self._sessions if s.on_host]
        excess = sum(s.nbytes() for s in hosted) - self.host_bytes
        for old in sorted(hosted, key=lambda s: s.last_used):
            if excess > 0 and old is not keep:
                self._sessions.remove(old)
                excess -= old.nbytes()

    def _enforce(self) -> None:
        while len(self._device_sessions()) > self.max_sessions or self.device_bytes() > self.max_bytes:
            if not self._evict_one():
                break

    def make_room(self, needed: int, free_bytes: Callable[[], Optional[int]], *, keep: Optional[Session] = None) -> None:
        """Evict idle sessions until ``needed`` device bytes are free (no-op if the backend can't tell)."""
        while True:
            free = free_bytes()
            if free is None or free >= needed or not self._evict_one(keep):
                return

    def allocate(
        self, make: Callable[[], Any], needed: int, free_bytes: Callable[[], Optional[int]], *, keep: Optional[Session] = None
    ) -> Any:
        """Run ``make``, which needs ``needed`` bytes of device memory, evicting idle sessions as required."""
        self.make_room(needed, free_bytes, keep=keep)
        while True:
            try:
                return jax.block_until_ready(make())
            except Exception as exc:
                # Free memory can be there in total, but not in one piece.
                if not out_of_memory(exc) or not self._evict_one(keep):
                    raise

    def clear(self) -> int:
        n = len(self._sessions)
        self._sessions.clear()
        return n

    def stats(self) -> Dict[str, Any]:
        return {
            "sessions": len(self._device_sessions()),
            "host_sessions": sum(1 for s in self._sessions if s.on_host),
            "device_bytes": self.device_bytes(),
            "requests": self.requests,
            "hits": self.hits,
            "reused_tokens": self.reused_tokens,
            "prompt_tokens": self.prompt_tokens,
            "hit_rate": self.reused_tokens / self.prompt_tokens if self.prompt_tokens else 0.0,
            "evictions": self.evictions,
        }


__all__ = [
    "BRANCH",
    "TURN",
    "Checkpoint",
    "Lease",
    "PrefixStore",
    "Session",
    "StateOps",
    "common_prefix_len",
    "copy_tree",
    "out_of_memory",
    "tree_bytes",
]
