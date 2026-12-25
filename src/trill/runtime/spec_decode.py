"""Speculative decoding subsystem for TrillEngine.

Synthesizes:
- Basalt DraftPolicy (faithful port of src/spec/draft_policy.cpp):
  * round_cost(t) = scale * base(t), fast EMA (alpha=0.2) for scale,
    slow EMA (alpha=0.1, stale after 64 rounds) for base(t),
  * Prior slope interpolated by off_card_share between kResidentRow=0.14
    (all-in-HBM TPU slope: t=8 -> 1.98x) and steep spilled curve
    {1: 1.0, 2: 1.35, 4: 2.05, 8: 3.6, 16: 6.4},
  * Auto-pause doubling backoff (16 -> 256 rounds) when drafting loses,
    probe window (8 rounds), plain re-check every 512 rounds unless gain >= 1.5x,
  * Confidence-head bin calibration ({0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995},
    decay=0.98, probe window+1 when joint acceptance >= 0.85).
- Basalt Suffix Lookup Drafter (<6/<12/<24/>=24 -> priors {0.75, 0.88, 0.93, 0.96}).
- Basalt Draft Vocab Shortlist & vLLM-TPU Dynamic Centroid Logit Masker
  (CentroidMaskedLMHead inspired by Gemma4MTPMaskedEmbedder).
- Exact Speculative Verification + Bonus Token + GDN/GDP & KV Rollback +
  vLLM-TPU sparse index sharing helper (index_share_for_mtp_iteration).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.runtime.sampler import (
    SamplingParams,
    _sample_from_probs_row,
    compute_probs,
    sample_greedy,
)

# --- Basalt DraftPolicy Constants (draft_policy.cpp) ---
SCALE_EMA_ALPHA: float = 0.2
BASE_EMA_ALPHA: float = 0.1
STALE_ROUNDS: int = 64
RESIDENT_ROW_SLOPE: float = 0.14
SPILLED_BASE_ANCHORS: Tuple[Tuple[int, float], ...] = (
    (1, 1.0),
    (2, 1.35),
    (4, 2.05),
    (8, 3.6),
    (16, 6.4),
)

DRAFT_STRETCH_ROUNDS: int = 64
PROBE_ROUNDS: int = 8
INITIAL_PAUSE_ROUNDS: int = 16
MAX_PAUSE_ROUNDS: int = 256
PLAIN_STALE_ROUNDS: int = 512
PLAIN_RECHECK_GAIN: float = 1.5

CONF_BIN_EDGES: Tuple[float, ...] = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)
CONF_BIN_DECAY: float = 0.98
JOINT_ACCEPT_PROBE_THRESHOLD: float = 0.85

# --- Suffix Lookup Drafter Priors ---
SUFFIX_LENGTH_PRIORS: Tuple[Tuple[int, float], ...] = (
    (6, 0.75),    # match_len < 6
    (12, 0.88),   # 6 <= match_len < 12
    (24, 0.93),   # 12 <= match_len < 24
)
SUFFIX_LONG_PRIOR: float = 0.96  # match_len >= 24

_NEG_INF = -1.0e30


def _interp_spilled_base(window_width: int) -> float:
    """Piecewise-linear interpolation of Basalt spilled-MoE cost curve."""
    t = max(1, int(window_width))
    if t <= 1:
        return 1.0
    for i in range(len(SPILLED_BASE_ANCHORS) - 1):
        t0, y0 = SPILLED_BASE_ANCHORS[i]
        t1, y1 = SPILLED_BASE_ANCHORS[i + 1]
        if t <= t1:
            frac = (t - t0) / float(t1 - t0)
            return y0 + frac * (y1 - y0)
    # Extrapolate linearly beyond t=16 using last segment slope (0.35 / token).
    t0, y0 = SPILLED_BASE_ANCHORS[-2]
    t1, y1 = SPILLED_BASE_ANCHORS[-1]
    slope = (y1 - y0) / float(t1 - t0)
    return y1 + slope * (t - t1)


def prior_base_cost(window_width: int, off_card_share: float = 0.0) -> float:
    """Interpolated prior base cost relative to plain t=1 step.

    off_card_share=0.0 -> all-in-HBM TPU resident slope (0.14/row, t=8 -> 1.98).
    off_card_share=1.0 -> steep PCIe/CPU-spilled curve (t=2->1.35, 4->2.05, 8->3.6, 16->6.4).
    """
    t = max(1, int(window_width))
    if t == 1:
        return 1.0
    share = min(1.0, max(0.0, float(off_card_share)))
    resident = 1.0 + RESIDENT_ROW_SLOPE * float(t - 1)
    spilled = _interp_spilled_base(t)
    return (1.0 - share) * resident + share * spilled


def suffix_prior_for_match_len(match_len: int) -> float:
    """Basalt suffix drafter acceptance prior by match length bucket."""
    if match_len <= 0:
        return 0.0
    for upper, prior in SUFFIX_LENGTH_PRIORS:
        if match_len < upper:
            return prior
    return SUFFIX_LONG_PRIOR


def _conf_bin_index(prob: float) -> int:
    p = min(1.0, max(0.0, float(prob)))
    for idx, edge in enumerate(CONF_BIN_EDGES):
        if p < edge:
            return idx
    return len(CONF_BIN_EDGES)


def _conf_bin_prior(bin_idx: int) -> float:
    lo = 0.0 if bin_idx == 0 else CONF_BIN_EDGES[bin_idx - 1]
    hi = 1.0 if bin_idx == len(CONF_BIN_EDGES) else CONF_BIN_EDGES[bin_idx]
    return 0.5 * (lo + hi)


@dataclass
class _BaseEntry:
    value: float
    rounds_since_seen: int = 0
    observations: int = 0


class DraftPolicy:
    """Adaptive speculative decoding cost model and backoff controller.

    Faithful Python port of Basalt's `src/spec/draft_policy.cpp`.
    """

    def __init__(
        self,
        max_draft_tokens: int = 4,
        off_card_share: float = 0.0,
        initial_scale_ms: float = 1.0,
        initial_window: int = 4,
    ) -> None:
        self.max_draft_tokens = max(0, int(max_draft_tokens))
        self.off_card_share = min(1.0, max(0.0, float(off_card_share)))
        self.scale: float = max(1e-4, float(initial_scale_ms))
        self._scale_initialized: bool = False
        self._base: Dict[int, _BaseEntry] = {}

        # Confidence bin calibration (9 bins from 8 edges, decay 0.98).
        n_bins = len(CONF_BIN_EDGES) + 1
        self._bin_prior_weight: float = 2.0
        self._bin_acc: List[float] = [
            _conf_bin_prior(i) * self._bin_prior_weight for i in range(n_bins)
        ]
        self._bin_tot: List[float] = [self._bin_prior_weight for _ in range(n_bins)]

        # Suffix bucket calibration (<6, <12, <24, >=24).
        self._suffix_acc: List[float] = [0.75 * 2.0, 0.88 * 2.0, 0.93 * 2.0, 0.96 * 2.0]
        self._suffix_tot: List[float] = [2.0, 2.0, 2.0, 2.0]

        # Auto-pause / probe / stretch state machine.
        self.state: str = "active"  # "active" | "paused" | "probing"
        self.pause_len: int = INITIAL_PAUSE_ROUNDS
        self.pause_remaining: int = 0
        self.probe_remaining: int = 0
        self.rounds_since_plain: int = 0
        self.total_rounds: int = 0

        self._stretch_rounds: int = 0
        self._stretch_tokens: float = 0.0
        self._stretch_time_ms: float = 0.0
        self._probe_tokens: float = 0.0
        self._probe_time_ms: float = 0.0
        self.last_gain: float = 1.0
        self.current_window: int = min(max(1, initial_window), self.max_draft_tokens) if self.max_draft_tokens > 0 else 0
        self.window_probes: int = 0

    def set_off_card_share(self, share: float) -> None:
        self.off_card_share = min(1.0, max(0.0, float(share)))

    def base_cost(self, window_width: int) -> float:
        """Return base(t) normalized so plain decode t=1 has base(1) == 1.0."""
        t = max(1, int(window_width))
        if t == 1:
            return 1.0
        entry = self._base.get(t)
        if entry is None or entry.observations == 0 or entry.rounds_since_seen > STALE_ROUNDS:
            return prior_base_cost(t, self.off_card_share)
        return entry.value

    def is_base_stale(self, window_width: int) -> bool:
        t = max(1, int(window_width))
        if t == 1:
            return False
        entry = self._base.get(t)
        return entry is None or entry.observations == 0 or entry.rounds_since_seen > STALE_ROUNDS

    def round_cost(self, window_width: int) -> float:
        """Predicted step time (ms) = scale * base(t)."""
        return self.scale * self.base_cost(window_width)

    def calibrated_prob(self, raw_prob: float) -> float:
        """Map raw confidence-head probability through decaying empirical bin."""
        idx = _conf_bin_index(raw_prob)
        return min(1.0, max(0.0, self._bin_acc[idx] / max(self._bin_tot[idx], 1e-6)))

    def calibrated_suffix_prob(self, match_len: int) -> float:
        if match_len <= 0:
            return 0.0
        if match_len < 6:
            idx = 0
        elif match_len < 12:
            idx = 1
        elif match_len < 24:
            idx = 2
        else:
            idx = 3
        return min(1.0, max(0.0, self._suffix_acc[idx] / max(self._suffix_tot[idx], 1e-6)))

    def joint_acceptance(self, raw_probs: Sequence[float]) -> float:
        joint = 1.0
        for p in raw_probs:
            joint *= self.calibrated_prob(p)
        return joint

    def expected_tokens(self, accept_probs: Sequence[float]) -> float:
        """Expected emitted tokens = 1 bonus + sum_{i} prod_{j<=i} p_j."""
        total = 1.0
        cum = 1.0
        for p in accept_probs:
            cum *= min(1.0, max(0.0, float(p)))
            total += cum
        return total

    def _estimate_gain(self, draft_len: int, probs: Sequence[float]) -> float:
        if draft_len <= 0:
            return 1.0
        e_tok = self.expected_tokens(probs[:draft_len])
        draft_cost = self.round_cost(draft_len + 1)
        plain_cost = self.round_cost(1)
        if draft_cost <= 0.0 or plain_cost <= 0.0:
            return 1.0
        return (e_tok / draft_cost) / (1.0 / plain_cost)

    def choose_draft_len(
        self,
        predicted_probs: Optional[Sequence[float]] = None,
        suffix_match_len: Optional[int] = None,
        max_draft: Optional[int] = None,
    ) -> int:
        """Select optimal draft count K in [0, limit] for the upcoming round."""
        limit = self.max_draft_tokens if max_draft is None else min(self.max_draft_tokens, max(0, int(max_draft)))
        if limit == 0:
            return 0

        # Auto-pause state: run plain decoding while paused.
        if self.state == "paused":
            return 0

        # Build calibrated per-position acceptance curve.
        if predicted_probs is not None and len(predicted_probs) > 0:
            probs = [self.calibrated_prob(p) for p in predicted_probs[:limit]]
        elif suffix_match_len is not None and suffix_match_len > 0:
            sp = self.calibrated_suffix_prob(suffix_match_len)
            probs = [sp for _ in range(limit)]
        else:
            # Default moderate prior when no drafter confidence is supplied.
            base_p = self.calibrated_prob(0.82)
            probs = [base_p for _ in range(limit)]

        # Evaluate throughput gain across all valid draft counts 1..limit.
        best_k = 0 if self.state == "active" else 1
        best_gain = 1.0 if self.state == "active" else -1.0
        for k in range(1, min(limit, len(probs)) + 1):
            gain = self._estimate_gain(k, probs)
            if gain > best_gain:
                best_gain = gain
                best_k = k

        # Confidence-head window expansion probe: if joint accept >= 0.85, try window + 1.
        cur_w = min(max(1, self.current_window), len(probs))
        cur_joint = 1.0
        for p in probs[:cur_w]:
            cur_joint *= p
        if cur_joint >= JOINT_ACCEPT_PROBE_THRESHOLD and cur_w < limit and self.state != "paused":
            probe_k = cur_w + 1
            if probe_k > best_k:
                best_k = probe_k
                self.window_probes += 1

        # Plain-round staleness re-check in active mode unless drafting yields >= 1.5x.
        if (
            self.state == "active"
            and self.rounds_since_plain >= PLAIN_STALE_ROUNDS
            and best_gain < PLAIN_RECHECK_GAIN
        ):
            return 0

        if self.state == "probing":
            return max(1, best_k)

        return best_k

    def record_round(
        self,
        window_width: int,
        n_accepted: int,
        elapsed_ms: float,
        draft_confidences: Optional[Sequence[float]] = None,
        suffix_match_len: Optional[int] = None,
    ) -> None:
        """Update cost EMAs, confidence bins, and pause/probe state after a step.

        Args:
            window_width: Target tokens verified (1 for plain decode, K+1 for spec).
            n_accepted: Accepted draft tokens in [0, window_width - 1].
            elapsed_ms: Wall/device elapsed time for this round in milliseconds.
            draft_confidences: Optional raw predicted acceptance probs for each draft token.
            suffix_match_len: Optional match length if tokens came from SuffixLookupDrafter.
        """
        t = max(1, int(window_width))
        n_draft = max(0, t - 1)
        acc = max(0, min(int(n_accepted), n_draft))
        dt = max(1e-6, float(elapsed_ms))
        emitted = float(acc + 1)

        self.total_rounds += 1

        # Age all base(t) entries to track staleness (kStale = 64).
        for entry in self._base.values():
            entry.rounds_since_seen += 1

        # 1. Update fast scale EMA (alpha=0.2) and slow base(t) EMA (alpha=0.1).
        if t == 1:
            if not self._scale_initialized:
                self.scale = dt
                self._scale_initialized = True
            else:
                self.scale = (1.0 - SCALE_EMA_ALPHA) * self.scale + SCALE_EMA_ALPHA * dt
            self.rounds_since_plain = 0
        else:
            prev_base = self.base_cost(t)
            obs_scale = dt / max(prev_base, 1e-6)
            if not self._scale_initialized:
                self.scale = obs_scale
                self._scale_initialized = True
            else:
                self.scale = (1.0 - SCALE_EMA_ALPHA) * self.scale + SCALE_EMA_ALPHA * obs_scale

            obs_base = max(0.5, dt / max(self.scale, 1e-6))
            entry = self._base.get(t)
            if entry is None or entry.observations == 0 or entry.rounds_since_seen > STALE_ROUNDS:
                self._base[t] = _BaseEntry(value=obs_base, rounds_since_seen=0, observations=1)
            else:
                new_val = (1.0 - BASE_EMA_ALPHA) * entry.value + BASE_EMA_ALPHA * obs_base
                self._base[t] = _BaseEntry(
                    value=new_val,
                    rounds_since_seen=0,
                    observations=entry.observations + 1,
                )
            self.rounds_since_plain += 1
            self.current_window = n_draft

        # 2. Update confidence-head bins (decay 0.98) for each evaluated draft position.
        if draft_confidences is not None and n_draft > 0:
            eval_count = min(n_draft, len(draft_confidences), acc + 1)
            for i in range(eval_count):
                idx = _conf_bin_index(draft_confidences[i])
                accepted_i = 1.0 if i < acc else 0.0
                self._bin_acc[idx] = self._bin_acc[idx] * CONF_BIN_DECAY + accepted_i
                self._bin_tot[idx] = self._bin_tot[idx] * CONF_BIN_DECAY + 1.0

        # 3. Update suffix lookup bucket calibration if used.
        if suffix_match_len is not None and suffix_match_len > 0 and n_draft > 0:
            if suffix_match_len < 6:
                s_idx = 0
            elif suffix_match_len < 12:
                s_idx = 1
            elif suffix_match_len < 24:
                s_idx = 2
            else:
                s_idx = 3
            eval_count = min(n_draft, acc + 1)
            for i in range(eval_count):
                accepted_i = 1.0 if i < acc else 0.0
                self._suffix_acc[s_idx] = self._suffix_acc[s_idx] * CONF_BIN_DECAY + accepted_i
                self._suffix_tot[s_idx] = self._suffix_tot[s_idx] * CONF_BIN_DECAY + 1.0

        # 4. Auto-pause doubling backoff (16 -> 256) & probe state machine.
        if self.state == "paused":
            self.pause_remaining -= 1
            if self.pause_remaining <= 0:
                self.state = "probing"
                self.probe_remaining = PROBE_ROUNDS
                self._probe_tokens = 0.0
                self._probe_time_ms = 0.0
            return

        if self.state == "probing":
            if t > 1:
                self._probe_tokens += emitted
                self._probe_time_ms += dt
                self.probe_remaining -= 1
                if self.probe_remaining <= 0:
                    probe_tps = self._probe_tokens / max(self._probe_time_ms, 1e-6)
                    plain_tps = 1.0 / max(self.scale, 1e-6)
                    self.last_gain = probe_tps / max(plain_tps, 1e-6)
                    if probe_tps >= plain_tps:
                        self.state = "active"
                        self.pause_len = INITIAL_PAUSE_ROUNDS
                        self._stretch_rounds = 0
                        self._stretch_tokens = 0.0
                        self._stretch_time_ms = 0.0
                    else:
                        self.pause_len = min(self.pause_len * 2, MAX_PAUSE_ROUNDS)
                        self.state = "paused"
                        self.pause_remaining = self.pause_len
            return

        # state == "active"
        if t > 1:
            self._stretch_rounds += 1
            self._stretch_tokens += emitted
            self._stretch_time_ms += dt
            if self._stretch_rounds >= DRAFT_STRETCH_ROUNDS:
                draft_tps = self._stretch_tokens / max(self._stretch_time_ms, 1e-6)
                plain_tps = 1.0 / max(self.scale, 1e-6)
                self.last_gain = draft_tps / max(plain_tps, 1e-6)
                self._stretch_rounds = 0
                self._stretch_tokens = 0.0
                self._stretch_time_ms = 0.0
                if draft_tps < plain_tps:
                    self.state = "paused"
                    self.pause_remaining = self.pause_len
                else:
                    self.pause_len = INITIAL_PAUSE_ROUNDS

    def get_stats(self) -> Dict[str, object]:
        return {
            "state": self.state,
            "scale_ms": self.scale,
            "off_card_share": self.off_card_share,
            "current_window": self.current_window,
            "pause_len": self.pause_len,
            "pause_remaining": self.pause_remaining,
            "probe_remaining": self.probe_remaining,
            "rounds_since_plain": self.rounds_since_plain,
            "last_gain": self.last_gain,
            "window_probes": self.window_probes,
            "total_rounds": self.total_rounds,
        }


@dataclass(frozen=True)
class SuffixDraft:
    """Output of SuffixLookupDrafter."""

    tokens: List[int]
    match_len: int
    prior_accept_prob: float
    confidences: List[float]


class SuffixLookupDrafter:
    """Fast n-gram prompt+output suffix lookup drafter (Basalt style).

    Searches backwards from the most recent occurrences so code, JSON,
    and repetitive tool-call arguments hit immediately with zero model cost.
    """

    def __init__(self, min_match: int = 2, max_match: int = 64) -> None:
        self.min_match = max(1, int(min_match))
        self.max_match = max(self.min_match, int(max_match))

    def draft(
        self,
        context_tokens: Sequence[int],
        max_draft_tokens: int,
    ) -> SuffixDraft:
        """Find longest matching suffix prior to the tail and return continuations."""
        n = len(context_tokens)
        if max_draft_tokens <= 0 or n <= self.min_match:
            return SuffixDraft(tokens=[], match_len=0, prior_accept_prob=0.0, confidences=[])

        tokens = context_tokens
        max_k = min(self.max_match, n - 1)
        best_len = 0
        best_cont_start = -1

        # Build fast position candidates using the last min_match tokens (recency first).
        key_len = self.min_match
        tail_key = tuple(tokens[n - key_len : n])
        candidates: List[int] = []
        # Exclude positions where continuation would be empty (end <= n - 1).
        for end in range(n - 1, key_len - 1, -1):
            if tuple(tokens[end - key_len : end]) == tail_key:
                candidates.append(end)

        for end in candidates:
            # Expand backwards from end vs n up to max_k.
            m = key_len
            while m < max_k and end - m - 1 >= 0 and n - m - 1 >= 0:
                if tokens[end - m - 1] != tokens[n - m - 1]:
                    break
                m += 1
            if m > best_len:
                best_len = m
                best_cont_start = end
                if best_len == max_k:
                    break

        if best_len < self.min_match or best_cont_start < 0:
            return SuffixDraft(tokens=[], match_len=0, prior_accept_prob=0.0, confidences=[])

        avail = n - best_cont_start
        draft_len = min(max_draft_tokens, avail)
        if draft_len <= 0:
            return SuffixDraft(tokens=[], match_len=0, prior_accept_prob=0.0, confidences=[])

        # Copy continuation (supports periodic wrap if matching immediately preceding block).
        draft_toks = [int(tokens[best_cont_start + i]) for i in range(draft_len)]
        prior = suffix_prior_for_match_len(best_len)
        return SuffixDraft(
            tokens=draft_toks,
            match_len=best_len,
            prior_accept_prob=prior,
            confidences=[prior] * draft_len,
        )


class DraftVocabShortlist:
    """Static high-frequency draft vocabulary shortlist (Basalt draft-vocab/*.txt)."""

    def __init__(self, token_ids: Sequence[int]) -> None:
        arr = np.asarray(sorted(set(int(t) for t in token_ids if int(t) >= 0)), dtype=np.int32)
        if arr.size == 0:
            raise ValueError("DraftVocabShortlist requires at least one valid token ID")
        self.token_ids_np: np.ndarray = arr
        self.token_ids: jax.Array = jnp.asarray(arr, dtype=jnp.int32)

    @property
    def size(self) -> int:
        return int(self.token_ids_np.size)

    @classmethod
    def from_file(cls, path: str | Path) -> "DraftVocabShortlist":
        ids: List[int] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                ids.append(int(s.split()[0]))
        return cls(ids)

    def project_lm_head(
        self,
        hidden_states: jax.Array,
        lm_head_weight: jax.Array,
    ) -> jax.Array:
        """Compute drafter logits ONLY for shortlisted vocab rows.

        Supports lm_head_weight shaped [V, D] (HF convention) or [D, V].
        """
        h = hidden_states.astype(jnp.float32)
        d = h.shape[-1]
        if lm_head_weight.shape[-1] == d:
            sub_w = lm_head_weight[self.token_ids].astype(jnp.float32)  # [S, D]
            return jnp.matmul(h, sub_w.T)
        sub_w = lm_head_weight[:, self.token_ids].astype(jnp.float32)  # [D, S]
        return jnp.matmul(h, sub_w)

    def scatter_to_full_vocab(
        self,
        short_logits: jax.Array,
        vocab_size: int,
        fill_value: float = _NEG_INF,
    ) -> jax.Array:
        """Expand [..., S] shortlisted logits back to [..., V]."""
        out_shape = (*short_logits.shape[:-1], vocab_size)
        out = jnp.full(out_shape, fill_value, dtype=short_logits.dtype)
        return out.at[..., self.token_ids].set(short_logits)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CentroidMaskedLMHead:
    """Dynamic centroid logit masker inspired by vLLM-TPU Gemma4MTPMaskedEmbedder.

    Projects hidden states to C cluster centroids, picks top_k_clusters, and
    evaluates the drafter's lm_head ONLY on tokens belonging to those clusters,
    slashing HBM bandwidth on 202k-262k vocabularies with static JAX shapes.
    """

    centroids: jax.Array          # f32[C, D]
    cluster_token_ids: jax.Array  # i32[C, M] (padded with 0 where cluster_mask is False)
    cluster_mask: jax.Array       # bool[C, M]
    top_k_clusters: int

    def tree_flatten(self):
        return (
            (self.centroids, self.cluster_token_ids, self.cluster_mask),
            (self.top_k_clusters,),
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, top_k_clusters=aux_data[0])

    @classmethod
    def build_from_embeddings(
        cls,
        lm_head_weight: np.ndarray | jax.Array,
        num_clusters: int,
        top_k_clusters: int,
        seed: int = 0,
        n_iters: int = 8,
    ) -> "CentroidMaskedLMHead":
        """Build padded fixed-shape clusters via deterministic k-means."""
        w = np.asarray(lm_head_weight, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"Expected 2D lm_head_weight, got shape {w.shape}")
        v, d = w.shape
        c = max(1, min(int(num_clusters), v))
        top_k = max(1, min(int(top_k_clusters), c))

        rng = np.random.default_rng(seed)
        # Normalize rows for cosine-aligned clustering (scale-robust for embeddings).
        norms = np.linalg.norm(w, axis=1, keepdims=True)
        wn = w / np.maximum(norms, 1e-8)

        init_idx = rng.choice(v, size=c, replace=False)
        centroids = wn[init_idx].copy()
        labels = np.zeros((v,), dtype=np.int32)

        for _ in range(max(1, n_iters)):
            sims = wn @ centroids.T
            new_labels = np.argmax(sims, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(c):
                members = wn[labels == ci]
                if members.shape[0] > 0:
                    mean = members.mean(axis=0)
                    centroids[ci] = mean / max(float(np.linalg.norm(mean)), 1e-8)

        # Store raw-space mean centroids so dot(h, centroid) tracks logit magnitudes.
        raw_centroids = np.zeros((c, d), dtype=np.float32)
        buckets: List[np.ndarray] = []
        max_len = 1
        for ci in range(c):
            idx = np.nonzero(labels == ci)[0].astype(np.int32)
            buckets.append(idx)
            if idx.size > 0:
                raw_centroids[ci] = w[idx].mean(axis=0)
                max_len = max(max_len, int(idx.size))

        cluster_token_ids = np.zeros((c, max_len), dtype=np.int32)
        cluster_mask = np.zeros((c, max_len), dtype=bool)
        for ci, idx in enumerate(buckets):
            if idx.size > 0:
                cluster_token_ids[ci, : idx.size] = idx
                cluster_mask[ci, : idx.size] = True

        return cls(
            centroids=jnp.asarray(raw_centroids, dtype=jnp.float32),
            cluster_token_ids=jnp.asarray(cluster_token_ids, dtype=jnp.int32),
            cluster_mask=jnp.asarray(cluster_mask, dtype=jnp.bool_),
            top_k_clusters=top_k,
        )

    def forward_compact(
        self,
        hidden_states: jax.Array,
        lm_head_weight: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return (candidate_logits [..., K*M], candidate_ids [..., K*M], valid_mask [..., K*M])."""
        orig_shape = hidden_states.shape[:-1]
        d = hidden_states.shape[-1]
        h_flat = hidden_states.reshape((-1, d)).astype(jnp.float32)
        w = lm_head_weight.astype(jnp.float32)

        def _row(h_vec: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
            scores = jnp.dot(self.centroids, h_vec)  # [C]
            _, top_c = jax.lax.top_k(scores, self.top_k_clusters)  # [K]
            cand_ids = self.cluster_token_ids[top_c].reshape((-1,))  # [K*M]
            cand_valid = self.cluster_mask[top_c].reshape((-1,))     # [K*M]
            cand_w = w[cand_ids]                                      # [K*M, D]
            cand_logits = jnp.dot(cand_w, h_vec)                     # [K*M]
            cand_logits = jnp.where(cand_valid, cand_logits, _NEG_INF)
            return cand_logits, cand_ids, cand_valid

        logits_f, ids_f, valid_f = jax.vmap(_row)(h_flat)
        tail = logits_f.shape[-1]
        return (
            logits_f.reshape((*orig_shape, tail)),
            ids_f.reshape((*orig_shape, tail)),
            valid_f.reshape((*orig_shape, tail)),
        )

    def forward_masked(
        self,
        hidden_states: jax.Array,
        lm_head_weight: jax.Array,
        fill_value: float = _NEG_INF,
    ) -> jax.Array:
        """Compute full-shape [..., V] logits masked outside top-k centroids."""
        vocab_size = lm_head_weight.shape[0]
        cand_logits, cand_ids, cand_valid = self.forward_compact(hidden_states, lm_head_weight)
        orig_shape = cand_logits.shape[:-1]
        c_flat = cand_logits.reshape((-1, cand_logits.shape[-1]))
        i_flat = cand_ids.reshape((-1, cand_ids.shape[-1]))
        v_flat = cand_valid.reshape((-1, cand_valid.shape[-1]))

        def _scatter(cl: jax.Array, ci: jax.Array, cv: jax.Array) -> jax.Array:
            full = jnp.full((vocab_size,), fill_value, dtype=jnp.float32)
            # Only overwrite valid positions.
            safe_vals = jnp.where(cv, cl, fill_value)
            return full.at[ci].max(safe_vals)

        return jax.vmap(_scatter)(c_flat, i_flat, v_flat).reshape((*orig_shape, vocab_size))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class VerificationResult:
    """Result of speculative draft verification for a single or batched sequence."""

    emitted_tokens: jax.Array  # i32[..., K+1]: first n_accepted+1 entries are valid
    n_accepted: jax.Array      # i32[...]: accepted draft tokens in [0, K]
    n_emitted: jax.Array       # i32[...]: total emitted tokens = n_accepted + 1
    bonus_token: jax.Array     # i32[...]: correction (if rejected) or bonus (if all accepted)

    def tree_flatten(self):
        return (
            (self.emitted_tokens, self.n_accepted, self.n_emitted, self.bonus_token),
            None,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


def _verify_single_greedy(
    target_logits: jax.Array,  # [K+1, V]
    draft_tokens: jax.Array,   # [K]
) -> VerificationResult:
    """Exact bit-identical greedy verification."""
    k = draft_tokens.shape[0]
    target_tokens = sample_greedy(target_logits)  # [K+1]
    matches = target_tokens[:k] == draft_tokens.astype(jnp.int32)
    # Count longest matching prefix.
    all_match = jnp.all(matches)
    first_mismatch = jnp.argmax((~matches).astype(jnp.int32)).astype(jnp.int32)
    n_acc = jnp.where(all_match, jnp.int32(k), first_mismatch)
    bonus = target_tokens[n_acc]

    emitted = jnp.zeros((k + 1,), dtype=jnp.int32)
    emitted = emitted.at[:k].set(draft_tokens.astype(jnp.int32))
    emitted = emitted.at[n_acc].set(bonus)
    return VerificationResult(
        emitted_tokens=emitted,
        n_accepted=n_acc,
        n_emitted=n_acc + 1,
        bonus_token=bonus,
    )


def _verify_single_stochastic(
    target_logits: jax.Array,       # [K+1, V]
    draft_tokens: jax.Array,        # [K]
    params: SamplingParams,
    rng_key: jax.Array,
    draft_probs: Optional[jax.Array] = None,  # [K, V] or None (one-hot q)
) -> VerificationResult:
    """Exact lossless speculative rejection sampling (Leviathan / Chen 2023)."""
    k, vocab_size = draft_tokens.shape[0], target_logits.shape[-1]
    d_toks = draft_tokens.astype(jnp.int32)
    t_probs = compute_probs(target_logits, params)  # [K+1, V]

    key_acc, key_res = jax.random.split(rng_key)
    u = jax.random.uniform(key_acc, shape=(k,), dtype=jnp.float32)

    p_at_d = t_probs[jnp.arange(k), d_toks]
    if draft_probs is not None:
        q_probs = draft_probs.astype(jnp.float32)
        q_at_d = q_probs[jnp.arange(k), d_toks]
        accept_prob = jnp.where(q_at_d > 0.0, jnp.minimum(1.0, p_at_d / jnp.maximum(q_at_d, 1e-30)), 1.0)
    else:
        q_probs = None
        accept_prob = jnp.minimum(1.0, p_at_d)

    accepts = u <= accept_prob
    all_accept = jnp.all(accepts)
    first_reject = jnp.argmax((~accepts).astype(jnp.int32)).astype(jnp.int32)
    n_acc = jnp.where(all_accept, jnp.int32(k), first_reject)

    def _sample_bonus(_: None) -> jax.Array:
        return _sample_from_probs_row(t_probs[k], key_res)

    def _sample_residual(_: None) -> jax.Array:
        p_rej = t_probs[n_acc]
        if q_probs is not None:
            q_rej = q_probs[n_acc]
        else:
            q_rej = jax.nn.one_hot(d_toks[n_acc], vocab_size, dtype=jnp.float32)
        residual = jnp.maximum(p_rej - q_rej, 0.0)
        res_sum = jnp.sum(residual)
        safe_dist = jnp.where(
            res_sum > 1e-12,
            residual / jnp.maximum(res_sum, 1e-30),
            p_rej,
        )
        return _sample_from_probs_row(safe_dist, key_res)

    bonus = jax.lax.cond(all_accept, _sample_bonus, _sample_residual, operand=None)

    emitted = jnp.zeros((k + 1,), dtype=jnp.int32)
    emitted = emitted.at[:k].set(d_toks)
    emitted = emitted.at[n_acc].set(bonus)
    return VerificationResult(
        emitted_tokens=emitted,
        n_accepted=n_acc,
        n_emitted=n_acc + 1,
        bonus_token=bonus,
    )


def verify_draft_tokens(
    target_logits: jax.Array,
    draft_tokens: jax.Array,
    params: Optional[SamplingParams] = None,
    *,
    rng_key: Optional[jax.Array] = None,
    draft_probs: Optional[jax.Array] = None,
) -> VerificationResult:
    """Verify K drafted tokens against target logits over K+1 positions.

    Supports both unbatched (target_logits [K+1, V], draft_tokens [K]) and
    batched (target_logits [B, K+1, V], draft_tokens [B, K]).
    """
    p = params or SamplingParams(temperature=0.0)
    is_batched = draft_tokens.ndim == 2

    if p.is_greedy:
        if not is_batched:
            return _verify_single_greedy(target_logits, draft_tokens)
        return jax.vmap(_verify_single_greedy)(target_logits, draft_tokens)

    key = rng_key if rng_key is not None else jax.random.PRNGKey(p.seed or 0)
    if not is_batched:
        return _verify_single_stochastic(target_logits, draft_tokens, p, key, draft_probs)

    b = draft_tokens.shape[0]
    row_keys = jax.random.split(key, b) if key.ndim == 1 else key
    if draft_probs is None:
        return jax.vmap(lambda tl, dt, rk: _verify_single_stochastic(tl, dt, p, rk, None))(
            target_logits, draft_tokens, row_keys
        )
    return jax.vmap(lambda tl, dt, rk, dp: _verify_single_stochastic(tl, dt, p, rk, dp))(
        target_logits, draft_tokens, row_keys, draft_probs
    )


def commit_ssm_candidate_state(
    candidate_ssm_states: Optional[jax.Array],
    n_accepted: jax.Array,
    *,
    batched_axis: Optional[int] = None,
) -> Optional[jax.Array]:
    """Select post-verification GDN/GDP state from candidate_ssm_states[K+1, ...].

    Supports:
    - Scalar n_accepted (single sequence): returns candidate_ssm_states[n_accepted].
    - Vector n_accepted [B] with candidate_ssm_states shaped [K+1, L, B, H, dk, dv]
      (ARCHITECTURE.md §2.2 default, batched_axis=2).
    """
    if candidate_ssm_states is None:
        return None
    n_acc = jnp.asarray(n_accepted, dtype=jnp.int32)
    if n_acc.ndim == 0:
        return candidate_ssm_states[n_acc]

    b_axis = 2 if batched_axis is None else batched_axis
    b = n_acc.shape[0]
    # Permute batch axis to front -> gather per sequence -> permute back.
    if b_axis == 2 and candidate_ssm_states.ndim >= 3:
        # [K+1, L, B, ...] -> [B, K+1, L, ...]
        perm = [2, 0, 1, *range(3, candidate_ssm_states.ndim)]
        moved = jnp.transpose(candidate_ssm_states, perm)
        picked = moved[jnp.arange(b), n_acc]  # [B, L, ...]
        inv_perm = [1, 0, *range(2, picked.ndim)]
        return jnp.transpose(picked, inv_perm)  # [L, B, ...]

    # Fallback: [B, K+1, ...]
    if candidate_ssm_states.shape[0] == b:
        return candidate_ssm_states[jnp.arange(b), n_acc]
    raise ValueError(
        f"Cannot align n_accepted shape {n_acc.shape} with candidate_ssm_states {candidate_ssm_states.shape}"
    )


def rewind_kv_cursor(
    kv_len_after_verify: jax.Array | int,
    num_draft: jax.Array | int,
    n_accepted: jax.Array | int,
) -> jax.Array:
    """Rewind KV cursor after speculative verification.

    After verifying `num_draft + 1` tokens (ending at `kv_len_after_verify`),
    `num_draft - n_accepted` rejected tail slots are discarded so the next step
    overwrites them seamlessly.
    """
    return jnp.asarray(kv_len_after_verify, dtype=jnp.int32) - (
        jnp.asarray(num_draft, dtype=jnp.int32) - jnp.asarray(n_accepted, dtype=jnp.int32)
    )


def reuse_cached_sparse_indices(
    prev_sparse_indices: Optional[jax.Array],
    step_offset: int,
) -> Optional[jax.Array]:
    """Helper for vLLM-TPU's `index_share_for_mtp_iteration`.

    Returns the cached sparse top-k token indices from step 0 so subsequent
    MTP draft iterations skip redundant indexer scoring.
    """
    del step_offset
    return prev_sparse_indices
