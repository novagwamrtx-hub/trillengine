"""Hardware-Roofline Adaptive Speculative Tree Engine for TrillEngine.

Unifies:
  1. `SpecDrafter` protocol with concrete implementations:
       - `NGramDrafter`            : fast rolling n-gram branching drafter
       - `SuffixAutomatonDrafter`  : TRUE O(n) online Blumer/Crochemore Suffix Automaton
                                     for exact long-span code/JSON/reasoning matches!
       - `MTPDrafter`              : Multi-Token Prediction adapter (supports shortlist /
                                     centroid-masked heads from `spec_decode.py`)
       - `DFlashDrafterAdapter`    : Parallel block drafter adapter (Qwen4 DFlash-2)
       - `DraftModelAdapter`       : Autoregressive small draft model adapter
       - `HybridEnsembleDrafter`   : Priority-blended multi-drafter tree ensemble
  2. `RooflineTreeOptimizer`: exact prefix-closed best-first heap optimizer maximizing
     `E[L(T)] / (T_draft(D) + T_verify(M))` respecting accelerator ridge points,
     hardware `m_pad` alignment (`M_pad=8` on TPU v6e/v5e!), draft latency, live EMA
     acceptance rate, and token entropy `H(p)`.
  3. `AdaptiveSpecTreeBuilder`: vectorized static-padded tree builder emitting exact
     ancestor attention masks, depth-offset position IDs, parent pointers, and
     children tables.
  4. `verify_spec_tree_exact`: exact bit-identical greedy tree verification AND
     lossless SpecInfer-style stochastic multi-branch residual rejection sampling
     preserving the exact target distribution (`KL(p_spec || p) == 0`).
"""
from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

from trill.runtime.sampler import (
    SamplingParams,
    _sample_from_probs_row,
    compute_probs,
    sample_greedy,
)
from trill.runtime.spec_decode import suffix_prior_for_match_len

# ---------------------------------------------------------------------------
# Canonical Hardware Verify Cost Model (aligned to @architect spec v1.0)
# ---------------------------------------------------------------------------

_CANONICAL_VERIFY_SPECS: Dict[str, Tuple[float, float, int, float]] = {
    # id: (usable_bw_gbs, bf16_tflops, m_pad, launch_ms)
    "v6e1": (1638.0, 918.0, 8, 0.08),
    "v5e1": (819.0, 197.0, 8, 0.12),
    "h100": (3350.0, 989.0, 16, 0.06),
    "a100": (1555.0, 312.0, 16, 0.09),
    "a100_80": (2039.0, 312.0, 16, 0.09),
    "g4": (1792.0, 504.0, 16, 0.08),
    "l4": (300.0, 121.0, 16, 0.14),
    "t4": (320.0, 65.0, 16, 0.18),
    "rtx5090": (1792.0, 209.5, 16, 0.07),
    "rtx4090": (1008.0, 165.2, 16, 0.08),
    "rtx3090": (936.0, 71.0, 16, 0.11),
    "mi300x": (5300.0, 1307.4, 16, 0.07),
    "rocm_mi300x": (5300.0, 1307.4, 16, 0.07),
    "cpu": (51.2, 2.0, 1, 0.25),
}


@dataclass(frozen=True)
class HardwareVerifyModel:
    """Analytical roofline verify-latency model `T_verify(M)` for an accelerator."""

    accelerator: str = "v6e1"
    bandwidth_gbs: float = 1638.0
    peak_tflops: float = 918.0
    m_pad: int = 8
    launch_overhead_ms: float = 0.08
    active_params_b: float = 3.0
    weight_bytes_per_param: float = 0.55  # W4A8/INT4 + scales (~0.55 B/param)
    bw_efficiency: float = 0.72
    compute_efficiency: float = 0.55
    tree_mask_overhead_ms_per_node: float = 0.0

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity ridge point `I* = FLOPS / BW` (ops/byte)."""
        return (self.peak_tflops * 1e12) / max(self.bandwidth_gbs * 1e9, 1.0)

    def pad_m(self, m: int) -> int:
        m_i = max(1, int(m))
        if self.m_pad <= 1:
            return m_i
        return max(self.m_pad, math.ceil(m_i / self.m_pad) * self.m_pad)

    def verify_latency_ms(self, num_nodes: int) -> float:
        """Predicted target verify latency in ms for `num_nodes` tree tokens."""
        m_eff = self.pad_m(num_nodes)
        weight_bytes = self.active_params_b * 1e9 * self.weight_bytes_per_param
        # ~2 * active_params flops per token forward (dense linear dominant).
        flops = 2.0 * self.active_params_b * 1e9 * float(m_eff)
        eff_bw = self.bandwidth_gbs * 1e9 * self.bw_efficiency
        eff_flops = self.peak_tflops * 1e12 * self.compute_efficiency
        t_mem_ms = (weight_bytes / max(eff_bw, 1.0)) * 1e3
        t_cmp_ms = (flops / max(eff_flops, 1.0)) * 1e3
        return self.launch_overhead_ms + max(t_mem_ms, t_cmp_ms) + self.tree_mask_overhead_ms_per_node * m_eff

    @classmethod
    def from_accelerator(
        cls,
        accelerator: str,
        *,
        active_params_b: float = 3.0,
        weight_bytes_per_param: float = 0.55,
    ) -> "HardwareVerifyModel":
        """Build from `trill.backends.hardware.HARDWARE_PROFILES` if available, else canonical spec."""
        key = accelerator.lower().strip()
        try:
            from trill.backends.hardware import get_hardware_profile

            prof = get_hardware_profile(key)
            bw = float(prof.memory_bw_gbs)
            tf = float(prof.peak_bf16_tflops if prof.peak_bf16_tflops > 0.0 else prof.peak_fp16_tflops)
            m_pad = int(prof.m_pad)
            launch_ms = float(prof.launch_overhead_us) / 1000.0
            return cls(
                accelerator=prof.key,
                bandwidth_gbs=bw,
                peak_tflops=tf,
                m_pad=m_pad,
                launch_overhead_ms=launch_ms,
                active_params_b=active_params_b,
                weight_bytes_per_param=weight_bytes_per_param,
            )
        except Exception:
            pass
        if key not in _CANONICAL_VERIFY_SPECS:
            raise ValueError(
                f"Unknown accelerator {accelerator!r}; expected one of {sorted(_CANONICAL_VERIFY_SPECS)}"
            )
        bw, tf, m_pad, launch_ms = _CANONICAL_VERIFY_SPECS[key]
        return cls(
            accelerator=key,
            bandwidth_gbs=bw,
            peak_tflops=tf,
            m_pad=m_pad,
            launch_overhead_ms=launch_ms,
            active_params_b=active_params_b,
            weight_bytes_per_param=weight_bytes_per_param,
        )


# ---------------------------------------------------------------------------
# Draft Tree Proposal & Unified SpecDrafter Protocol
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DraftTreeProposal:
    """Drafted speculative tree excluding the root anchor token (root is implicit `-1`)."""

    tokens: List[int] = field(default_factory=list)       # length N_draft
    parents: List[int] = field(default_factory=list)      # -1 for depth-1 children of root, else index in [0, N_draft-1]
    depths: List[int] = field(default_factory=list)       # 1-indexed depth from root
    confidences: List[float] = field(default_factory=list)  # per-node accept prior / top-1 prob
    source: str = "empty"
    match_len: int = 0
    draft_probs: Optional[np.ndarray] = None              # optional [N_draft, V] exact proposal distributions

    @property
    def num_draft_nodes(self) -> int:
        return len(self.tokens)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0


@runtime_checkable
class SpecDrafter(Protocol):
    """Unified speculative drafter protocol."""

    name: str

    def draft(
        self,
        context_tokens: Sequence[int],
        max_draft: int,
        *,
        branching: Optional[Sequence[int]] = None,
    ) -> DraftTreeProposal:
        ...

    def expected_accept_prob(self, proposal: DraftTreeProposal) -> float:
        ...


# ---------------------------------------------------------------------------
# 1. NGramDrafter (fast rolling n-gram branching lookup)
# ---------------------------------------------------------------------------

class NGramDrafter:
    """Rolling n-gram table proposing frequency/recency-ranked branching continuations."""

    name = "ngram"

    def __init__(self, n: int = 3, max_history: int = 65536) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self.n = int(n)
        self.max_history = int(max_history)
        self._table: Dict[Tuple[int, ...], Dict[int, Tuple[int, int]]] = defaultdict(dict)
        # maps key -> {next_token: (count, last_step)}
        self._tokens: List[int] = []

    def reset(self) -> None:
        self._table.clear()
        self._tokens.clear()

    def update(self, context_tokens: Sequence[int]) -> None:
        """Incrementally index any newly appended context tokens."""
        ctx = [int(t) for t in context_tokens]
        if len(ctx) < len(self._tokens) or ctx[: len(self._tokens)] != self._tokens:
            self.reset()
        start = max(self.n, len(self._tokens))
        self._tokens = ctx
        if len(ctx) <= self.n:
            return
        for pos in range(start, len(ctx)):
            key = tuple(ctx[pos - self.n : pos])
            nxt = ctx[pos]
            cnt, _ = self._table[key].get(nxt, (0, -1))
            self._table[key][nxt] = (cnt + 1, pos)

    def _top_next(self, key: Tuple[int, ...], k: int) -> List[Tuple[int, float]]:
        entry = self._table.get(key)
        if not entry:
            return []
        total = float(sum(cnt for cnt, _ in entry.values()))
        ranked = sorted(entry.items(), key=lambda kv: (kv[1][0], kv[1][1]), reverse=True)[:k]
        return [(tok, cnt / max(total, 1.0)) for tok, (cnt, _) in ranked]

    def draft(
        self,
        context_tokens: Sequence[int],
        max_draft: int,
        *,
        branching: Optional[Sequence[int]] = None,
    ) -> DraftTreeProposal:
        if max_draft <= 0 or len(context_tokens) < self.n:
            return DraftTreeProposal(source=self.name)
        self.update(context_tokens)
        widths = list(branching) if branching else [1] * max_draft

        tokens: List[int] = []
        parents: List[int] = []
        depths: List[int] = []
        confs: List[float] = []

        # BFS expansion with exact n-gram state keys.
        frontier: List[Tuple[int, Tuple[int, ...], float]] = [
            (-1, tuple(self._tokens[-self.n :]), 1.0)
        ]
        for d_idx, width in enumerate(widths):
            if not frontier or len(tokens) >= max_draft:
                break
            next_frontier: List[Tuple[int, Tuple[int, ...], float]] = []
            for p_idx, key, p_conf in frontier:
                if len(tokens) >= max_draft:
                    break
                cands = self._top_next(key, max(1, int(width)))
                for tok, prob in cands:
                    if len(tokens) >= max_draft:
                        break
                    node_idx = len(tokens)
                    tokens.append(tok)
                    parents.append(p_idx)
                    depths.append(d_idx + 1)
                    confs.append(max(0.1, min(0.95, 0.55 + 0.4 * prob)))
                    next_frontier.append((node_idx, key[1:] + (tok,), p_conf * prob))
            frontier = next_frontier

        return DraftTreeProposal(
            tokens=tokens,
            parents=parents,
            depths=depths,
            confidences=confs,
            source=self.name,
            match_len=self.n if tokens else 0,
        )

    def expected_accept_prob(self, proposal: DraftTreeProposal) -> float:
        if not proposal.confidences:
            return 0.0
        return sum(proposal.confidences) / len(proposal.confidences)


# ---------------------------------------------------------------------------
# 2. SuffixAutomatonDrafter — TRUE O(n) Online Blumer/Crochemore Suffix Automaton
# ---------------------------------------------------------------------------

class _SAMState:
    __slots__ = ("length", "link", "next", "first_pos", "last_pos", "occ")

    def __init__(self, length: int = 0, link: int = -1, first_pos: int = -1) -> None:
        self.length: int = length
        self.link: int = link
        self.next: Dict[int, int] = {}
        self.first_pos: int = first_pos
        self.last_pos: int = first_pos
        self.occ: int = 1 if first_pos >= 0 else 0


class SuffixAutomatonDrafter:
    """True O(n) online Suffix Automaton (SAM / DAWG) for exact long-span speculation.

    Unlike quadratic backward substring scans, extending the automaton by one token
    takes amortized O(1) time (at most `2n - 1` states total), enabling instantaneous
    exact longest-suffix matching and branching continuations across 100K+ token
    code, JSON, and reasoning contexts!
    """

    name = "suffix_automaton"

    def __init__(self, min_match: int = 2, max_match: int = 128) -> None:
        self.min_match = max(1, int(min_match))
        self.max_match = max(self.min_match, int(max_match))
        self._states: List[_SAMState] = [_SAMState(length=0, link=-1, first_pos=-1)]
        self._last: int = 0
        self._tokens: List[int] = []

    def reset(self) -> None:
        self._states = [_SAMState(length=0, link=-1, first_pos=-1)]
        self._last = 0
        self._tokens.clear()

    @property
    def num_states(self) -> int:
        return len(self._states)

    def extend(self, token: int) -> None:
        """Amortized O(1) Blumer online Suffix Automaton extension."""
        tok = int(token)
        pos = len(self._tokens)
        self._tokens.append(tok)

        cur = len(self._states)
        self._states.append(_SAMState(length=self._states[self._last].length + 1, first_pos=pos))
        p = self._last
        while p != -1 and tok not in self._states[p].next:
            self._states[p].next[tok] = cur
            p = self._states[p].link

        if p == -1:
            self._states[cur].link = 0
        else:
            q = self._states[p].next[tok]
            if self._states[p].length + 1 == self._states[q].length:
                self._states[cur].link = q
                self._states[q].last_pos = pos
                self._states[q].occ += 1
            else:
                clone = len(self._states)
                q_state = self._states[q]
                c_state = _SAMState(length=self._states[p].length + 1, link=q_state.link, first_pos=q_state.first_pos)
                c_state.next = dict(q_state.next)
                c_state.last_pos = pos
                c_state.occ = q_state.occ + 1
                self._states.append(c_state)
                while p != -1 and self._states[p].next.get(tok) == q:
                    self._states[p].next[tok] = clone
                    p = self._states[p].link
                q_state.link = clone
                self._states[cur].link = clone
        self._last = cur

    def _sync(self, context_tokens: Sequence[int]) -> None:
        ctx = [int(t) for t in context_tokens]
        old_n = len(self._tokens)
        if len(ctx) >= old_n and ctx[:old_n] == self._tokens:
            for t in ctx[old_n:]:
                self.extend(t)
        else:
            # Find common prefix? Rebuild cleanly in O(n) for simplicity & exactness.
            self.reset()
            for t in ctx:
                self.extend(t)

    def longest_prior_match(self, context_tokens: Sequence[int]) -> Tuple[int, int]:
        """Return `(match_len, state_id)` of longest suffix occurring strictly earlier."""
        self._sync(context_tokens)
        n = len(self._tokens)
        if n <= self.min_match:
            return 0, 0

        # Build SAM only over prefix [0 .. n-2]? Actually we already hold full [0..n-1]
        # and each state's `first_pos` is the EARLIEST occurrence end index!
        # Whenever `state.first_pos < n - 1`, there IS an earlier occurrence whose
        # continuation token `tokens[first_pos + 1]` is guaranteed valid!
        # Walk backwards from the active suffix by jumping suffix links until we hit
        # a state with `first_pos < n - 1` (and match length >= min_match).
        # Wait: even better, locate exact longest earlier match of tail `tokens[n-max_k:n]`
        # by traversing the prefix-suffix automaton state directly via links!
        st = self._last
        while st > 0:
            s = self._states[st]
            if s.first_pos >= 0 and s.first_pos < n - 1 and s.length >= self.min_match:
                return min(s.length, self.max_match), st
            st = s.link
        return 0, 0

    def draft(
        self,
        context_tokens: Sequence[int],
        max_draft: int,
        *,
        branching: Optional[Sequence[int]] = None,
    ) -> DraftTreeProposal:
        """Propose exact long-span linear or branching speculative tree in O(max_draft)."""
        if max_draft <= 0:
            return DraftTreeProposal(source=self.name)
        match_len, state_id = self.longest_prior_match(context_tokens)
        if match_len < self.min_match or state_id == 0:
            return DraftTreeProposal(source=self.name)

        n = len(self._tokens)
        prior = suffix_prior_for_match_len(match_len)
        widths = list(branching) if branching else [1] * max_draft

        # Fast exact linear copy path when branching is all 1s.
        if all(w <= 1 for w in widths):
            cont_start = self._states[state_id].first_pos + 1
            avail = n - cont_start
            take = min(max_draft, avail)
            if take <= 0:
                return DraftTreeProposal(source=self.name)
            toks = [self._tokens[cont_start + i] for i in range(take)]
            return DraftTreeProposal(
                tokens=toks,
                parents=[-1] + list(range(take - 1)),
                depths=list(range(1, take + 1)),
                confidences=[prior] * take,
                source=self.name,
                match_len=match_len,
            )

        # Branching BFS over outgoing SAM transitions ranked by `(occ, last_pos)`.
        tokens: List[int] = []
        parents: List[int] = []
        depths: List[int] = []
        confs: List[float] = []
        frontier: List[Tuple[int, int]] = [(-1, state_id)]
        for d_idx, width in enumerate(widths):
            if not frontier or len(tokens) >= max_draft:
                break
            next_frontier: List[Tuple[int, int]] = []
            for p_idx, sid in frontier:
                if len(tokens) >= max_draft:
                    break
                trans = self._states[sid].next
                if not trans:
                    # Fallback via suffix link to shorter exact context.
                    lk = self._states[sid].link
                    while lk > 0 and not self._states[lk].next:
                        lk = self._states[lk].link
                    trans = self._states[lk].next if lk >= 0 else {}
                ranked = sorted(
                    trans.items(),
                    key=lambda kv: (self._states[kv[1]].occ, self._states[kv[1]].last_pos),
                    reverse=True,
                )[: max(1, int(width))]
                for tok, nxt_sid in ranked:
                    if len(tokens) >= max_draft:
                        break
                    node_idx = len(tokens)
                    tokens.append(tok)
                    parents.append(p_idx)
                    depths.append(d_idx + 1)
                    # Slight decay for secondary alternative branches.
                    rank_decay = 1.0 if nxt_sid == ranked[0][1] else 0.72
                    confs.append(max(0.15, prior * rank_decay))
                    next_frontier.append((node_idx, nxt_sid))
            frontier = next_frontier

        return DraftTreeProposal(
            tokens=tokens,
            parents=parents,
            depths=depths,
            confidences=confs,
            source=self.name,
            match_len=match_len,
        )

    def expected_accept_prob(self, proposal: DraftTreeProposal) -> float:
        return suffix_prior_for_match_len(proposal.match_len) if proposal.match_len > 0 else 0.0


# ---------------------------------------------------------------------------
# 3. Model-Based Drafter Adapters (MTP, DFlash-2, External Draft Model)
# ---------------------------------------------------------------------------

class MTPDrafter:
    """Adapter for Multi-Token Prediction (MTP) heads with optional shortlist/centroid masking."""

    name = "mtp"

    def __init__(
        self,
        step_fn: Callable[[Sequence[int], int], Tuple[List[int], List[float]]],
        *,
        shortlist: Optional[object] = None,
        draft_step_ms: float = 0.6,
    ) -> None:
        self._step_fn = step_fn
        self.shortlist = shortlist
        self.draft_step_ms = float(draft_step_ms)

    def draft(
        self,
        context_tokens: Sequence[int],
        max_draft: int,
        *,
        branching: Optional[Sequence[int]] = None,
    ) -> DraftTreeProposal:
        del branching
        if max_draft <= 0:
            return DraftTreeProposal(source=self.name)
        toks, confs = self._step_fn(context_tokens, max_draft)
        take = min(len(toks), max_draft)
        toks = [int(t) for t in toks[:take]]
        c = [float(confs[i]) if i < len(confs) else 0.75 for i in range(take)]
        return DraftTreeProposal(
            tokens=toks,
            parents=[-1] + list(range(max(0, take - 1))),
            depths=list(range(1, take + 1)),
            confidences=c,
            source=self.name,
        )

    def expected_accept_prob(self, proposal: DraftTreeProposal) -> float:
        return float(sum(proposal.confidences) / len(proposal.confidences)) if proposal.confidences else 0.0


class DFlashDrafterAdapter:
    """Adapter for parallel block drafters (e.g., Qwen4 DFlash-2: 1 pass -> K tokens)."""

    name = "dflash2"

    def __init__(
        self,
        block_fn: Callable[[Sequence[int], int], Tuple[List[int], Optional[List[float]]]],
        *,
        block_size: int = 7,
        draft_pass_ms: float = 1.41,
    ) -> None:
        self._block_fn = block_fn
        self.block_size = int(block_size)
        self.draft_pass_ms = float(draft_pass_ms)

    def draft(
        self,
        context_tokens: Sequence[int],
        max_draft: int,
        *,
        branching: Optional[Sequence[int]] = None,
    ) -> DraftTreeProposal:
        del branching
        k = min(max_draft, self.block_size)
        if k <= 0:
            return DraftTreeProposal(source=self.name)
        toks, confs = self._block_fn(context_tokens, k)
        take = min(len(toks), k)
        toks = [int(t) for t in toks[:take]]
        c = [float(confs[i]) for i in range(take)] if confs else [0.80] * take
        return DraftTreeProposal(
            tokens=toks,
            parents=[-1] + list(range(max(0, take - 1))),
            depths=list(range(1, take + 1)),
            confidences=c,
            source=self.name,
        )

    def expected_accept_prob(self, proposal: DraftTreeProposal) -> float:
        return float(sum(proposal.confidences) / len(proposal.confidences)) if proposal.confidences else 0.0


class DraftModelAdapter:
    """Adapter for external autoregressive small draft models supporting branching beams."""

    name = "draft_model"

    def __init__(
        self,
        logits_fn: Callable[[Sequence[int]], np.ndarray],
        *,
        draft_step_ms: float = 0.8,
    ) -> None:
        self._logits_fn = logits_fn
        self.draft_step_ms = float(draft_step_ms)

    def draft(
        self,
        context_tokens: Sequence[int],
        max_draft: int,
        *,
        branching: Optional[Sequence[int]] = None,
    ) -> DraftTreeProposal:
        if max_draft <= 0:
            return DraftTreeProposal(source=self.name)
        widths = list(branching) if branching else [1] * max_draft
        tokens: List[int] = []
        parents: List[int] = []
        depths: List[int] = []
        confs: List[float] = []
        prob_rows: List[np.ndarray] = []

        frontier: List[Tuple[int, List[int]]] = [(-1, list(context_tokens))]
        for d_idx, width in enumerate(widths):
            if not frontier or len(tokens) >= max_draft:
                break
            next_frontier: List[Tuple[int, List[int]]] = []
            for p_idx, seq in frontier:
                if len(tokens) >= max_draft:
                    break
                logits = np.asarray(self._logits_fn(seq), dtype=np.float64)
                logits -= np.max(logits)
                ex = np.exp(logits)
                probs = ex / max(np.sum(ex), 1e-30)
                top_idx = np.argsort(-probs)[: max(1, int(width))]
                for tok in top_idx:
                    if len(tokens) >= max_draft:
                        break
                    t_int = int(tok)
                    node_idx = len(tokens)
                    tokens.append(t_int)
                    parents.append(p_idx)
                    depths.append(d_idx + 1)
                    confs.append(float(probs[t_int]))
                    prob_rows.append(probs.astype(np.float32))
                    next_frontier.append((node_idx, seq + [t_int]))
            frontier = next_frontier

        d_probs = np.stack(prob_rows, axis=0) if prob_rows else None
        return DraftTreeProposal(
            tokens=tokens,
            parents=parents,
            depths=depths,
            confidences=confs,
            source=self.name,
            draft_probs=d_probs,
        )

    def expected_accept_prob(self, proposal: DraftTreeProposal) -> float:
        return float(sum(proposal.confidences) / len(proposal.confidences)) if proposal.confidences else 0.0


class HybridEnsembleDrafter:
    """Combines multiple drafters, preferring exact long-span SAM matches when strong."""

    name = "hybrid_ensemble"

    def __init__(
        self,
        drafters: Sequence[SpecDrafter],
        *,
        suffix_override_min_match: int = 4,
    ) -> None:
        if not drafters:
            raise ValueError("HybridEnsembleDrafter requires at least one drafter")
        self.drafters = list(drafters)
        self.suffix_override_min_match = int(suffix_override_min_match)

    def draft(
        self,
        context_tokens: Sequence[int],
        max_draft: int,
        *,
        branching: Optional[Sequence[int]] = None,
    ) -> DraftTreeProposal:
        best: Optional[DraftTreeProposal] = None
        best_score = -1.0
        for d in self.drafters:
            prop = d.draft(context_tokens, max_draft, branching=branching)
            if prop.num_draft_nodes == 0:
                continue
            if prop.match_len >= self.suffix_override_min_match and d.name == "suffix_automaton":
                return prop
            score = d.expected_accept_prob(prop) * math.sqrt(float(prop.num_draft_nodes))
            if score > best_score:
                best_score = score
                best = prop
        return best if best is not None else DraftTreeProposal(source=self.name)

    def expected_accept_prob(self, proposal: DraftTreeProposal) -> float:
        if not proposal.confidences:
            return 0.0
        return float(sum(proposal.confidences) / len(proposal.confidences))


# ---------------------------------------------------------------------------
# RooflineTreeOptimizer (Exact Prefix-Closed Best-First Heap DP)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TreeTopologyPlan:
    """Optimal speculative tree topology maximizing `E[L(T)] / (T_draft + T_verify)`."""

    depth: int
    branching_profile: Tuple[int, ...]   # average/max branching width per depth 1..depth
    total_nodes: int                     # including root anchor token
    padded_nodes: int                    # aligned to hardware m_pad
    expected_tokens: float               # E[L(T)]
    draft_latency_ms: float
    verify_latency_ms: float
    expected_tps: float                  # E[L(T)] / total_step_s
    speedup_vs_plain: float
    parent_template: Tuple[int, ...]     # length total_nodes - 1 (parents of draft nodes)
    depth_template: Tuple[int, ...]      # length total_nodes - 1


class RooflineTreeOptimizer:
    """Solves exact roofline-optimal speculative tree topology `(D, B_1..B_D, M)`.

    Implements @architect spec v1.0:
      - Entropy-shrunk top-1 acceptance:
          `alpha_eff(H) = clip(alpha_hat * exp(-gamma * max(0, H - H_0)), 0.01, 0.995)`
      - Geometric rank probability distribution summing to 1.0 over siblings:
          `p_1 = alpha_eff`, `p_b = (1 - p_1) * (1 - rho(H)) * rho(H)^(b - 2)` for `b >= 2`
        where higher entropy increases `rho(H)` (flattening probability mass across siblings,
        so depth shrinks strictly while shallow width captures alternatives!).
      - Exact prefix-closed max-marginal-path-probability best-first heap for every `(D, M)`
        budget up to `max_nodes`, taking the global argmax of throughput
        `E[L(T)] / (T_draft(D) + T_verify(M))`.
    """

    def __init__(
        self,
        verify_model: HardwareVerifyModel,
        *,
        draft_step_ms: float = 0.25,
        parallel_draft: bool = False,
        max_depth: int = 10,
        max_nodes: int = 48,
        max_branching: int = 6,
        ema_alpha: float = 0.2,
        initial_accept_rate: float = 0.72,
        entropy_gamma: float = 0.22,
        entropy_ref_nats: float = 0.5,
    ) -> None:
        self.verify_model = verify_model
        self.draft_step_ms = max(0.0, float(draft_step_ms))
        self.parallel_draft = bool(parallel_draft)
        self.max_depth = max(1, int(max_depth))
        self.max_nodes = max(2, int(max_nodes))
        self.max_branching = max(1, int(max_branching))
        self.ema_alpha = float(ema_alpha)
        self.accept_rate_ema: float = float(np.clip(initial_accept_rate, 0.01, 0.995))
        self.entropy_gamma = float(entropy_gamma)
        self.entropy_ref_nats = float(entropy_ref_nats)

    def update_acceptance(self, n_accepted: int, depth_verified: int) -> float:
        """Update online EMA acceptance rate from a completed speculative round."""
        if depth_verified <= 0:
            return self.accept_rate_ema
        obs = max(0.0, min(1.0, float(n_accepted) / float(depth_verified)))
        self.accept_rate_ema = (1.0 - self.ema_alpha) * self.accept_rate_ema + self.ema_alpha * obs
        return self.accept_rate_ema

    def _rank_probs(self, accept_rate: float, entropy_nats: float) -> List[float]:
        """Exact geometric rank probabilities summing to 1.0."""
        excess_h = max(0.0, float(entropy_nats) - self.entropy_ref_nats)
        p1 = float(np.clip(accept_rate * math.exp(-self.entropy_gamma * excess_h), 0.01, 0.995))
        h_frac = min(max(0.0, float(entropy_nats)) / 4.0, 1.0)
        rho = 0.30 + 0.55 * h_frac
        probs = [p1]
        rem = 1.0 - p1
        for b in range(2, self.max_branching + 1):
            probs.append(rem * (1.0 - rho) * (rho ** (b - 2)))
        return probs

    def _draft_latency_ms(self, depth: int) -> float:
        if depth <= 0:
            return 0.0
        return self.draft_step_ms if self.parallel_draft else self.draft_step_ms * float(depth)

    def _build_optimal_tree_for_budget(
        self,
        max_depth: int,
        node_budget: int,
        rank_probs: Sequence[float],
    ) -> Tuple[float, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
        """Greedy max-marginal-path-probability prefix-closed tree (globally optimal!)."""
        # Heap items: (-path_prob, depth, parent_idx, rank_idx)
        # Node 0 is root (not stored in parent_template); draft nodes are 1..node_budget-1
        # with parent indices shifted so root is -1 and draft nodes are 0..N_draft-1.
        heap: List[Tuple[float, int, int]] = []
        for p_b in rank_probs:
            heapq.heappush(heap, (-p_b, 1, -1))

        expected = 1.0
        parents: List[int] = []
        depths: List[int] = []
        width_by_depth: List[int] = [0] * max_depth
        max_children_at_depth: Dict[Tuple[int, int], int] = defaultdict(int)

        while heap and (len(parents) + 1) < node_budget:
            neg_prob, d, p_idx = heapq.heappop(heap)
            path_prob = -neg_prob
            if d > max_depth or path_prob <= 1e-6:
                continue
            new_draft_idx = len(parents)
            parents.append(p_idx)
            depths.append(d)
            expected += path_prob
            width_by_depth[d - 1] += 1
            max_children_at_depth[(d, p_idx)] += 1
            if d < max_depth:
                for p_b in rank_probs:
                    child_prob = path_prob * p_b
                    if child_prob > 1e-6:
                        heapq.heappush(heap, (-child_prob, d + 1, new_draft_idx))

        if not depths:
            return 1.0, (), (), ()
        eff_depth = max(depths)
        # Report max branching width per depth (children per active parent) for tree expansion.
        branch_profile = []
        for d in range(1, eff_depth + 1):
            c_vals = [v for (dd, _), v in max_children_at_depth.items() if dd == d]
            branch_profile.append(max(c_vals) if c_vals else 1)
        return expected, tuple(branch_profile), tuple(parents), tuple(depths)

    def optimize(
        self,
        *,
        accept_rate: Optional[float] = None,
        entropy_nats: float = 0.5,
    ) -> TreeTopologyPlan:
        """Solve globally optimal `(depth, branching_profile, total_nodes)`."""
        alpha = self.accept_rate_ema if accept_rate is None else float(np.clip(accept_rate, 0.0, 0.995))
        plain_ms = self.verify_model.verify_latency_ms(1)
        plain_tps = 1000.0 / max(plain_ms, 1e-6)

        best_plan = TreeTopologyPlan(
            depth=0,
            branching_profile=(),
            total_nodes=1,
            padded_nodes=self.verify_model.pad_m(1),
            expected_tokens=1.0,
            draft_latency_ms=0.0,
            verify_latency_ms=plain_ms,
            expected_tps=plain_tps,
            speedup_vs_plain=1.0,
            parent_template=(),
            depth_template=(),
        )

        if alpha <= 0.02:
            return best_plan

        rank_probs = self._rank_probs(alpha, entropy_nats)

        # Evaluate hardware-aligned node budgets (exact multiples of m_pad plus small steps).
        m_pad = max(1, self.verify_model.m_pad)
        budgets = sorted(
            set(
                list(range(m_pad, self.max_nodes + 1, m_pad))
                + [min(self.max_nodes, m) for m in (2, 4, 6, 8, 12, 16, 24, 32, 48)]
            )
        )
        budgets = [b for b in budgets if 2 <= b <= self.max_nodes]

        for d in range(1, self.max_depth + 1):
            t_draft = self._draft_latency_ms(d)
            for m in budgets:
                t_verify = self.verify_model.verify_latency_ms(m)
                e_tok, b_prof, p_tmpl, d_tmpl = self._build_optimal_tree_for_budget(d, m, rank_probs)
                if not d_tmpl:
                    continue
                actual_d = max(d_tmpl)
                actual_t_draft = self._draft_latency_ms(actual_d)
                total_ms = actual_t_draft + t_verify
                tps = (e_tok * 1000.0) / max(total_ms, 1e-6)
                if tps > best_plan.expected_tps + 1e-6:
                    actual_m = len(p_tmpl) + 1
                    best_plan = TreeTopologyPlan(
                        depth=actual_d,
                        branching_profile=b_prof,
                        total_nodes=actual_m,
                        padded_nodes=self.verify_model.pad_m(actual_m),
                        expected_tokens=e_tok,
                        draft_latency_ms=actual_t_draft,
                        verify_latency_ms=t_verify,
                        expected_tps=tps,
                        speedup_vs_plain=tps / max(plain_tps, 1e-6),
                        parent_template=p_tmpl,
                        depth_template=d_tmpl,
                    )
        return best_plan


# ---------------------------------------------------------------------------
# Vectorized Static-Padded Speculative Tree Builder
# ---------------------------------------------------------------------------

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SpecTreeBatch:
    """Static-padded speculative verify tree arrays ready for XLA / TPU execution."""

    token_ids: jax.Array          # i32[M_pad] (index 0 = root anchor token)
    position_ids: jax.Array       # i32[M_pad] (root_pos + depth[i])
    parent_indices: jax.Array     # i32[M_pad] (-1 for root & padding)
    depths: jax.Array             # i32[M_pad]
    valid_mask: jax.Array         # bool[M_pad]
    attn_mask: jax.Array          # bool[M_pad, M_pad] (ancestor causal mask: [i, j] iff j ancestor of i)
    children_indices: jax.Array   # i32[M_pad, max_children] (-1 padded)

    def tree_flatten(self):
        return (
            self.token_ids,
            self.position_ids,
            self.parent_indices,
            self.depths,
            self.valid_mask,
            self.attn_mask,
            self.children_indices,
        ), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


class AdaptiveSpecTreeBuilder:
    """Constructs vectorized static-padded speculative tree masks & tables."""

    def __init__(self, m_pad: int = 8) -> None:
        self.m_pad = max(1, int(m_pad))

    def build(
        self,
        root_token: int,
        proposal: DraftTreeProposal,
        *,
        root_pos: int = 0,
        max_nodes_pad: Optional[int] = None,
    ) -> SpecTreeBatch:
        """Pack root + `proposal` into aligned `M_pad` arrays with exact ancestor mask."""
        n_draft = proposal.num_draft_nodes
        n_total = 1 + n_draft
        if max_nodes_pad is None:
            m_pad = max(self.m_pad, math.ceil(n_total / self.m_pad) * self.m_pad)
        else:
            m_pad = max(n_total, int(max_nodes_pad))

        tok_ids = np.zeros((m_pad,), dtype=np.int32)
        parents = np.full((m_pad,), -1, dtype=np.int32)
        depths = np.zeros((m_pad,), dtype=np.int32)
        valid = np.zeros((m_pad,), dtype=bool)

        tok_ids[0] = int(root_token)
        valid[0] = True

        # Shift proposal indices by +1 because root occupies index 0.
        children_lists: List[List[int]] = [[] for _ in range(m_pad)]
        for i in range(n_draft):
            idx = i + 1
            tok_ids[idx] = int(proposal.tokens[i])
            p_raw = int(proposal.parents[i])
            p_shifted = 0 if p_raw < 0 else (p_raw + 1)
            if not (0 <= p_shifted < idx):
                raise ValueError(
                    f"Parent index must precede child (topological order): node {idx}, parent {p_shifted}"
                )
            parents[idx] = p_shifted
            depths[idx] = depths[p_shifted] + 1
            valid[idx] = True
            children_lists[p_shifted].append(idx)

        pos_ids = np.where(valid, int(root_pos) + depths, 0).astype(np.int32)

        # Build exact ancestor causal mask: attn_mask[i, j] == True iff j is ancestor of i (incl self).
        attn_mask = np.zeros((m_pad, m_pad), dtype=bool)
        for i in range(n_total):
            cur = i
            while cur >= 0:
                attn_mask[i, cur] = True
                cur = int(parents[cur])

        max_children = max(1, max(len(cl) for cl in children_lists))
        children_arr = np.full((m_pad, max_children), -1, dtype=np.int32)
        for i, cl in enumerate(children_lists):
            for j, ch in enumerate(cl):
                children_arr[i, j] = ch

        return SpecTreeBatch(
            token_ids=jnp.asarray(tok_ids, dtype=jnp.int32),
            position_ids=jnp.asarray(pos_ids, dtype=jnp.int32),
            parent_indices=jnp.asarray(parents, dtype=jnp.int32),
            depths=jnp.asarray(depths, dtype=jnp.int32),
            valid_mask=jnp.asarray(valid, dtype=jnp.bool_),
            attn_mask=jnp.asarray(attn_mask, dtype=jnp.bool_),
            children_indices=jnp.asarray(children_arr, dtype=jnp.int32),
        )


# ---------------------------------------------------------------------------
# Exact Lossless Speculative Tree Verification (0 KL Divergence!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TreeVerificationResult:
    """Result of verifying a speculative tree against target logits."""

    emitted_tokens: List[int]     # accepted draft tokens + 1 final bonus/correction token
    accepted_nodes: List[int]     # tree node indices of accepted draft tokens (excluding root 0)
    n_accepted: int               # number of accepted draft tokens
    n_emitted: int                # n_accepted + 1
    bonus_token: int


def verify_spec_tree_exact(
    tree: SpecTreeBatch,
    target_logits: jax.Array | np.ndarray,
    params: Optional[SamplingParams] = None,
    *,
    rng_key: Optional[jax.Array] = None,
    draft_probs: Optional[jax.Array | np.ndarray] = None,
) -> TreeVerificationResult:
    """Verify a speculative tree preserving the EXACT target distribution (`KL = 0`).

    - **Greedy mode (`temperature == 0` or `top_k == 1`):**
      Bit-identical to sequential autoregressive argmax along the accepted path.
    - **Stochastic mode (SpecInfer Algorithm 1 / Sequoia exact residual rejection):**
      At each verified node `u` with children `c_1, ..., c_k` (draft tokens `x_1, ..., x_k`):
        - Initialize residual target distribution `p' = p_u` (`compute_probs(target_logits[u])`).
        - For each child `c_j`:
            - If full `draft_probs[c_j]` (`q_j in Delta^V`, from which `x_j` was sampled)
              is provided: accept with `a_j = min(1, p'[x_j] / q_j[x_j])`; on reject set
              `p' <- normalize(max(p' - q_j, 0))`.
            - If no `draft_probs` is provided (deterministic candidate tokens):
              use point-mass proposal `q_j = e_{x_j}` -> accept with `a_j = p'[x_j]`;
              on reject set `p' <- normalize(p' with p'[x_j] = 0)`.
        - If a child is accepted, emit `x_j`, move `u <- c_j`, and continue!
        - If all children are rejected (or `u` is a leaf), sample the bonus/correction
          token from the exact residual `p'`.
      By induction: `P(emit y | reach u) = p_u(y)` identically for EVERY token `y`!
    """
    p = params or SamplingParams(temperature=0.0)
    t_logits = jnp.asarray(target_logits, dtype=jnp.float32)
    tok_np = np.asarray(tree.token_ids, dtype=np.int32)
    children_np = np.asarray(tree.children_indices, dtype=np.int32)
    valid_np = np.asarray(tree.valid_mask, dtype=bool)
    vocab_size = t_logits.shape[-1]

    if p.is_greedy:
        greedy_toks = np.asarray(sample_greedy(t_logits), dtype=np.int32)
        cur = 0
        emitted: List[int] = []
        acc_nodes: List[int] = []
        while True:
            target_tok = int(greedy_toks[cur])
            matched_child = -1
            for ch in children_np[cur]:
                ch_i = int(ch)
                if ch_i >= 0 and valid_np[ch_i] and int(tok_np[ch_i]) == target_tok:
                    matched_child = ch_i
                    break
            if matched_child >= 0:
                emitted.append(target_tok)
                acc_nodes.append(matched_child)
                cur = matched_child
            else:
                emitted.append(target_tok)
                return TreeVerificationResult(
                    emitted_tokens=emitted,
                    accepted_nodes=acc_nodes,
                    n_accepted=len(acc_nodes),
                    n_emitted=len(emitted),
                    bonus_token=target_tok,
                )

    # Stochastic exact SpecInfer verification.
    if p.top_k == 0 and p.top_p == 1.0 and p.min_p == 0.0 and p.presence_penalty == 0.0:
        tl_np = np.asarray(target_logits, dtype=np.float64) / max(float(p.temperature), 1e-30)
        tl_np = tl_np - np.max(tl_np, axis=-1, keepdims=True)
        ex = np.exp(tl_np)
        t_probs_np = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-30)
    else:
        t_probs_np = np.asarray(compute_probs(t_logits, p), dtype=np.float64)
    d_probs_np = (
        np.asarray(draft_probs, dtype=np.float64) if draft_probs is not None else None
    )
    if rng_key is not None:
        seed_words = np.asarray(jax.random.bits(rng_key, shape=(2,), dtype=jnp.uint32), dtype=np.uint64)
        np_seed = int((seed_words[0] << np.uint64(32)) | seed_words[1])
    else:
        np_seed = int(p.seed or 0)
    rng = np.random.default_rng(np_seed)

    def _draw_uniform() -> float:
        return float(rng.random())

    def _sample_dist(probs: np.ndarray) -> int:
        s = float(np.sum(probs))
        p_norm = probs / s if s > 0.0 else np.ones_like(probs) / len(probs)
        cdf = np.cumsum(p_norm)
        u = float(rng.random())
        idx = int(np.searchsorted(cdf, u, side="right"))
        return min(idx, len(p_norm) - 1)

    cur = 0
    emitted = []
    acc_nodes = []
    while True:
        p_cur = t_probs_np[cur].copy()
        valid_children = [int(ch) for ch in children_np[cur] if int(ch) >= 0 and valid_np[int(ch)]]
        accepted_child = -1

        for ch in valid_children:
            x_ch = int(tok_np[ch])
            if not (0 <= x_ch < vocab_size):
                continue
            if d_probs_np is not None:
                # Map child index: support [M_pad, V] (aligned with tree) or [M_pad-1, V] (draft only).
                q_row_idx = ch if d_probs_np.shape[0] == tok_np.shape[0] else (ch - 1)
                q_ch = np.maximum(d_probs_np[q_row_idx], 0.0)
                q_sum = float(np.sum(q_ch))
                if q_sum > 0.0:
                    q_ch = q_ch / q_sum
                q_at_x = float(q_ch[x_ch])
                accept_prob = 1.0 if q_at_x <= 0.0 else min(1.0, float(p_cur[x_ch]) / q_at_x)
                if _draw_uniform() <= accept_prob:
                    accepted_child = ch
                    break
                # Exact residual update: p' <- normalize(max(p' - q_ch, 0)).
                residual = np.maximum(p_cur - q_ch, 0.0)
                res_sum = float(np.sum(residual))
                if res_sum > 1e-12:
                    p_cur = residual / res_sum
                else:
                    # Residual exhausted (q dominates p everywhere) -> stop and sample from p_cur.
                    break
            else:
                # Deterministic distinct candidate token point-mass proposal q_j = e_{x_j}.
                # Proof: accept w.p. p_cur[x_j]; on reject zero out p_cur[x_j] and renormalize.
                accept_prob = min(1.0, max(0.0, float(p_cur[x_ch])))
                if _draw_uniform() <= accept_prob:
                    accepted_child = ch
                    break
                p_cur[x_ch] = 0.0
                res_sum = float(np.sum(p_cur))
                if res_sum > 1e-12:
                    p_cur = p_cur / res_sum
                else:
                    p_cur = t_probs_np[cur].copy()
                    break

        if accepted_child >= 0:
            emitted.append(int(tok_np[accepted_child]))
            acc_nodes.append(accepted_child)
            cur = accepted_child
        else:
            bonus = _sample_dist(p_cur)
            emitted.append(bonus)
            return TreeVerificationResult(
                emitted_tokens=emitted,
                accepted_nodes=acc_nodes,
                n_accepted=len(acc_nodes),
                n_emitted=len(emitted),
                bonus_token=bonus,
            )


__all__ = [
    "HardwareVerifyModel",
    "DraftTreeProposal",
    "SpecDrafter",
    "NGramDrafter",
    "SuffixAutomatonDrafter",
    "MTPDrafter",
    "DFlashDrafterAdapter",
    "DraftModelAdapter",
    "HybridEnsembleDrafter",
    "TreeTopologyPlan",
    "RooflineTreeOptimizer",
    "SpecTreeBatch",
    "AdaptiveSpecTreeBuilder",
    "TreeVerificationResult",
    "verify_spec_tree_exact",
]
