"""Closed-loop Speculative-Rollout Accelerated Online RLVR / GRPO for TrillEngine.

Fuses speculative decoding directly into online RLVR (``GRPO``, ``DAPO``, ``Dr.GRPO``,
``RLOO``) rollout generation with **zero off-policy bias** and **zero-copy base weight
sharing**:

  1. **ZeroCopyAdapterSync**:
     Stores frozen base weights ONCE and shares them by object identity between the
     trainer and the rollout engine. After every policy update step, only compact
     LoRA/DoRA adapter deltas (or optional blockwise-INT8 quantized deltas) are synced
     with a strictly monotonic ``policy_version``.

  2. **Exact Lossless Speculative Rollouts (`SpeculativeRLVREngine`)**:
     - Drafts ``K`` candidate tokens via ``SuffixLookupDrafter`` (reused directly from
       ``trill.runtime.spec_decode``), an online high-reward n-gram cache (self-speculating
       across RLVR steps), or a custom ``draft_fn``.
     - Verifies all ``K`` drafted tokens in a **single causal forward pass** of the target
       policy, applying exact greedy matching or lossless Leviathan/Chen rejection sampling.
     - Records EXACT target-policy token log-probs ``log_pi_old(y_t | x, y_<t)`` directly
       from the verified forward pass — bit-identical to autoregressive generation!
     - Scores completions via ``RewardRegistry`` (compatible with ``posttrain.py``), computes
       group advantages & clipped GRPO/DAPO/Dr.GRPO/RLOO surrogate loss + Schulman k3 KL,
       steps the optimizer (AdamW/Muon/Adafactor/Lion or ``GaLoreMuon``), and syncs the
       updated adapter delta straight back into the rollout engine.
"""
from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.runtime.spec_decode import SuffixLookupDrafter
from trill.training.adapters import (
    adapter_param_count,
    attach_adapters,
    build_adapter_lr_multipliers,
    forward_with_adapters,
    merge_adapters,
)
from trill.training.config import LoRAConfig, OptimizerConfig, SchedulerConfig
from trill.training.data import RLVRExample, RewardRegistry, default_reward_registry
from trill.training.losses import (
    compute_group_advantages,
    grpo_loss,
    rloo_loss,
    token_logprobs,
)
from trill.training.model import (
    TrainableLMConfig,
    compute_logits,
    count_params,
    forward_lm,
    get_lm_head_weight,
)
from trill.training.optimizers import (
    QuantizedState,
    build_optimizer,
    dequantize_state_int8,
    quantize_state_int8,
)


# ---------------------------------------------------------------------------
# 1. Zero-Copy Adapter Delta Sync
# ---------------------------------------------------------------------------

def _tree_nbytes(tree: Any) -> int:
    total = 0
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "nbytes"):
            total += int(leaf.nbytes)
        elif hasattr(leaf, "size") and hasattr(leaf, "dtype"):
            total += int(leaf.size) * int(np.dtype(leaf.dtype).itemsize)
    return total


def _quantize_adapter_tree(adapters: Any, block_size: int = 128) -> Tuple[Any, Any]:
    """Quantize floating adapter leaves to blockwise INT8 for ultra-low-bandwidth sync."""
    shapes = jax.tree_util.tree_map(
        lambda x: tuple(int(s) for s in x.shape) if hasattr(x, "shape") else None,
        adapters,
    )
    dtypes = jax.tree_util.tree_map(
        lambda x: x.dtype if hasattr(x, "dtype") else None,
        adapters,
    )

    def _q(x: Any) -> Any:
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating):
            return quantize_state_int8(x, block_size=block_size)
        return x

    q_tree = jax.tree_util.tree_map(_q, adapters)
    return q_tree, (shapes, dtypes)


def _dequantize_adapter_tree(q_tree: Any, meta: Tuple[Any, Any]) -> Any:
    shapes, dtypes = meta

    def _dq(x: Any, shp: Any, dt: Any) -> Any:
        if isinstance(x, QuantizedState):
            return dequantize_state_int8(x, shp).astype(dt)
        return x

    return jax.tree_util.tree_map(
        _dq,
        q_tree,
        shapes,
        dtypes,
        is_leaf=lambda x: isinstance(x, QuantizedState),
    )


@dataclass(frozen=True)
class AdapterDeltaPacket:
    """Compact versioned adapter delta packet for zero-copy trainer -> rollout sync."""

    version: int
    deltas: Any
    num_params: int
    bytes_synced: int
    base_bytes_avoided: int
    sync_ms: float
    quantized_int8: bool
    l2_norm: float
    meta: Optional[Any] = None

    @property
    def compression_ratio(self) -> float:
        return float(self.base_bytes_avoided) / max(1.0, float(self.bytes_synced))


class ZeroCopyAdapterSync:
    """Shares immutable frozen base weights once and syncs only compact adapter deltas."""

    def __init__(
        self,
        frozen_base: Dict[str, Any],
        initial_adapters: Dict[str, Any],
        *,
        quantize_int8: bool = False,
        quant_block_size: int = 128,
    ) -> None:
        self.frozen_base = frozen_base  # NEVER deep-copied! Shared by identity.
        self.base_bytes: int = _tree_nbytes(frozen_base)
        self.quantize_int8 = bool(quantize_int8)
        self.quant_block_size = int(quant_block_size)
        self.policy_version: int = 0
        self._active_adapters: Dict[str, Any] = initial_adapters
        self.latest_packet: Optional[AdapterDeltaPacket] = None
        self.sync_history: List[AdapterDeltaPacket] = []
        # Publish initial version 0 snapshot
        self.sync(initial_adapters, force_version=0)

    def sync(
        self,
        trainable_adapters: Dict[str, Any],
        *,
        force_version: Optional[int] = None,
    ) -> AdapterDeltaPacket:
        """Publish updated adapter delta without touching or copying ``frozen_base``."""
        t0 = time.perf_counter()
        if force_version is not None:
            next_ver = int(force_version)
        else:
            next_ver = self.policy_version + 1
        if self.latest_packet is not None and force_version is None and next_ver <= self.policy_version:
            raise ValueError("policy_version must be strictly monotonic")

        meta = None
        if self.quantize_int8:
            payload, meta = _quantize_adapter_tree(trainable_adapters, self.quant_block_size)
            synced_bytes = _tree_nbytes(payload)
            materialized = _dequantize_adapter_tree(payload, meta)
        else:
            payload = trainable_adapters
            synced_bytes = _tree_nbytes(trainable_adapters)
            materialized = trainable_adapters

        leaves = jax.tree_util.tree_leaves(materialized)
        sq = sum(float(jnp.sum(jnp.square(x.astype(jnp.float32)))) for x in leaves if hasattr(x, "size"))
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.policy_version = next_ver
        self._active_adapters = materialized
        pkt = AdapterDeltaPacket(
            version=next_ver,
            deltas=payload,
            num_params=adapter_param_count(trainable_adapters),
            bytes_synced=synced_bytes,
            base_bytes_avoided=self.base_bytes,
            sync_ms=dt_ms,
            quantized_int8=self.quantize_int8,
            l2_norm=math.sqrt(max(0.0, sq)),
            meta=meta,
        )
        self.latest_packet = pkt
        self.sync_history.append(pkt)
        return pkt

    def pull(self) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
        """Return ``(policy_version, shared_frozen_base, active_adapters)``."""
        return self.policy_version, self.frozen_base, self._active_adapters

    def pull_from_packet(self, packet: AdapterDeltaPacket) -> Dict[str, Any]:
        """Materialize trainable adapters from a serialized ``AdapterDeltaPacket``."""
        if packet.quantized_int8 and packet.meta is not None:
            return _dequantize_adapter_tree(packet.deltas, packet.meta)
        return packet.deltas


# ---------------------------------------------------------------------------
# 2. Online High-Reward N-Gram / Suffix Drafter
# ---------------------------------------------------------------------------

class OnlineRewardNGramDrafter:
    """Self-speculating drafter combining suffix lookup + high-reward n-gram cache."""

    def __init__(
        self,
        *,
        order: int = 3,
        min_suffix_match: int = 2,
        max_suffix_match: int = 64,
        max_cache_entries: int = 4096,
    ) -> None:
        self.order = max(1, int(order))
        self.suffix_drafter = SuffixLookupDrafter(min_match=min_suffix_match, max_match=max_suffix_match)
        self.max_cache_entries = max(64, int(max_cache_entries))
        self._ngrams: Dict[Tuple[int, ...], Dict[int, float]] = defaultdict(dict)
        self._recent_completions: List[List[int]] = []

    def observe(self, tokens: Sequence[int], reward: float) -> None:
        """Record completion n-grams weighted by positive (or shifted) reward."""
        toks = [int(t) for t in tokens]
        if len(toks) < 2:
            return
        w = max(0.05, float(reward) + 0.1)
        if reward > 0.0:
            self._recent_completions.append(toks)
            if len(self._recent_completions) > 16:
                self._recent_completions.pop(0)
        for i in range(len(toks) - 1):
            for k in range(1, min(self.order, i + 1) + 1):
                ctx = tuple(toks[i - k + 1 : i + 1])
                nxt = toks[i + 1]
                bucket = self._ngrams[ctx]
                bucket[nxt] = bucket.get(nxt, 0.0) + w
                if len(self._ngrams) > self.max_cache_entries:
                    oldest_key = next(iter(self._ngrams))
                    if oldest_key != ctx:
                        del self._ngrams[oldest_key]

    def draft(self, context_tokens: Sequence[int], max_draft_tokens: int) -> List[int]:
        """Draft up to ``max_draft_tokens`` continuations using suffix hit or n-gram cache."""
        if max_draft_tokens <= 0:
            return []
        # 1. Exact suffix match within the current prompt + completion
        sd = self.suffix_drafter.draft(context_tokens, max_draft_tokens)
        if sd.tokens:
            return list(sd.tokens)

        # 2. Cross-completion suffix hit against recent high-reward trajectories
        tail = list(context_tokens[-self.suffix_drafter.min_match :])
        if len(tail) >= self.suffix_drafter.min_match:
            tail_t = tuple(tail)
            ml = len(tail_t)
            for comp in reversed(self._recent_completions):
                for j in range(len(comp) - ml):
                    if tuple(comp[j : j + ml]) == tail_t:
                        start = j + ml
                        if start < len(comp):
                            return comp[start : start + max_draft_tokens]

        # 3. Autoregressive roll-forward through the online reward-weighted n-gram cache
        drafted: List[int] = []
        sim = list(context_tokens)
        for _ in range(max_draft_tokens):
            chosen: Optional[int] = None
            for k in range(min(self.order, len(sim)), 0, -1):
                ctx = tuple(sim[-k:])
                bucket = self._ngrams.get(ctx)
                if bucket:
                    chosen = max(bucket.items(), key=lambda kv: kv[1])[0]
                    break
            if chosen is None:
                break
            drafted.append(int(chosen))
            sim.append(int(chosen))
        return drafted


# ---------------------------------------------------------------------------
# 3. Exact Speculative Rollout Generation + Closed-Loop RLVR Engine
# ---------------------------------------------------------------------------

@dataclass
class SpecRolloutBatch:
    """Output of speculative group rollout generation with exact target log-probs."""

    full_ids: np.ndarray           # int32 [G, P + M]
    labels: np.ndarray             # int32 [G, P + M] (-100 on prompt & pad)
    response_mask: np.ndarray      # float32 [G, P + M]
    old_token_logprobs: np.ndarray # float32 [G, P + M] (exact raw-policy log_pi_old!)
    draft_proposed: int
    draft_accepted: int
    verify_calls: int
    tokens_generated: int
    rollout_ms: float

    @property
    def draft_acceptance_rate(self) -> float:
        return float(self.draft_accepted) / max(1.0, float(self.draft_proposed))

    @property
    def effective_tokens_per_verify(self) -> float:
        return float(self.tokens_generated) / max(1.0, float(self.verify_calls))

    @property
    def rollout_speedup_x(self) -> float:
        """Theoretical parallel-verify speedup: tokens emitted per target forward call."""
        return self.effective_tokens_per_verify


@dataclass
class RLVRStepMetrics:
    step: int
    policy_version: int
    method: str
    policy_loss: float
    kl: float
    clip_frac: float
    mean_reward: float
    max_reward: float
    grad_norm: float
    lr: float
    draft_acceptance_rate: float
    effective_tokens_per_verify: float
    rollout_speedup_x: float
    adapter_sync_ms: float
    bytes_synced: int
    compression_ratio: float
    rollout_ms: float
    update_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "policy_version": self.policy_version,
            "method": self.method,
            "loss": self.policy_loss,
            "policy_loss": self.policy_loss,
            "kl": self.kl,
            "clip_frac": self.clip_frac,
            "mean_reward": self.mean_reward,
            "max_reward": self.max_reward,
            "grad_norm": self.grad_norm,
            "lr": self.lr,
            "draft_acceptance_rate": self.draft_acceptance_rate,
            "effective_tokens_per_verify": self.effective_tokens_per_verify,
            "rollout_speedup_x": self.rollout_speedup_x,
            "adapter_sync_ms": self.adapter_sync_ms,
            "bytes_synced": self.bytes_synced,
            "compression_ratio": self.compression_ratio,
            "rollout_ms": self.rollout_ms,
            "update_ms": self.update_ms,
        }


@dataclass
class SpecRLVRResult:
    frozen_base: Optional[Dict[str, Any]]
    params: Any                    # Trainable adapters (LoRA) or full params
    opt_state: Any
    policy_version: int
    method: str
    final_step: int
    final_loss: float
    final_mean_reward: float
    avg_acceptance_rate: float
    avg_rollout_speedup_x: float
    history: List[RLVRStepMetrics] = field(default_factory=list)
    sync_packets: List[AdapterDeltaPacket] = field(default_factory=list)


@dataclass(frozen=True)
class SpecRLVRConfig:
    """Configuration for ``SpeculativeRLVREngine``."""

    method: Literal["grpo", "dapo", "dr_grpo", "rloo"] = "grpo"
    group_size: int = 4
    max_new_tokens: int = 16
    max_draft_tokens: int = 4
    temperature: float = 0.0  # 0.0 => exact greedy; >0 => exact Leviathan rejection sampling
    # GRPO / DAPO / Dr.GRPO hyperparameters
    eps_low: float = 0.2
    eps_high: float = 0.28    # DAPO asymmetric clip-higher when method='dapo'
    beta_kl: float = 0.04
    # Speculative drafter mode
    draft_mode: Literal["suffix", "ngram", "hybrid", "custom"] = "hybrid"
    min_suffix_match: int = 2
    ngram_order: int = 3
    # Zero-copy adapter delta sync
    use_lora: bool = True
    sync_quantize_int8: bool = False
    # Reward & misc
    verifier_name: str = "exact_match"
    ce_chunk_size: int = 256
    seed: int = 42


def _forward_logits(
    lm_cfg: TrainableLMConfig,
    input_ids: jax.Array,
    *,
    full_params: Optional[Dict[str, Any]] = None,
    frozen_base: Optional[Dict[str, Any]] = None,
    adapters: Optional[Dict[str, Any]] = None,
    lora_cfg: Optional[LoRAConfig] = None,
) -> jax.Array:
    """Compute exact FP32 logits ``[B, T, V]`` for either full or adapter-attached model."""
    if adapters is not None and frozen_base is not None and lora_cfg is not None:
        h = forward_with_adapters(frozen_base, adapters, input_ids, lm_cfg, lora_cfg)
        hw = get_lm_head_weight(frozen_base, lm_cfg)
        return jnp.matmul(h.astype(jnp.float32), hw.astype(jnp.float32).T)
    assert full_params is not None
    h = forward_lm(full_params, input_ids, lm_cfg)
    return compute_logits(full_params, h, lm_cfg)


def _forward_token_logprobs(
    lm_cfg: TrainableLMConfig,
    input_ids: jax.Array,
    labels: jax.Array,
    *,
    chunk_size: int = 256,
    full_params: Optional[Dict[str, Any]] = None,
    frozen_base: Optional[Dict[str, Any]] = None,
    adapters: Optional[Dict[str, Any]] = None,
    lora_cfg: Optional[LoRAConfig] = None,
) -> jax.Array:
    if adapters is not None and frozen_base is not None and lora_cfg is not None:
        h = forward_with_adapters(frozen_base, adapters, input_ids, lm_cfg, lora_cfg)
        hw = get_lm_head_weight(frozen_base, lm_cfg)
        return token_logprobs(h, hw, labels, chunk_size=chunk_size)
    assert full_params is not None
    h = forward_lm(full_params, input_ids, lm_cfg)
    hw = get_lm_head_weight(full_params, lm_cfg)
    return token_logprobs(h, hw, labels, chunk_size=chunk_size)


def generate_autoregressive_with_logprobs(
    prompt_ids: Sequence[int],
    lm_cfg: TrainableLMConfig,
    *,
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    rng: Optional[jax.Array] = None,
    full_params: Optional[Dict[str, Any]] = None,
    frozen_base: Optional[Dict[str, Any]] = None,
    adapters: Optional[Dict[str, Any]] = None,
    lora_cfg: Optional[LoRAConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference non-speculative autoregressive decode returning ``(full_ids, raw_token_logps)``."""
    cur = [int(t) for t in prompt_ids]
    p_len = len(cur)
    logps: List[float] = []
    key = rng if rng is not None else jax.random.PRNGKey(0)

    for _ in range(max_new_tokens):
        inp = jnp.asarray([cur], dtype=jnp.int32)
        logits = np.asarray(
            _forward_logits(
                lm_cfg,
                inp,
                full_params=full_params,
                frozen_base=frozen_base,
                adapters=adapters,
                lora_cfg=lora_cfg,
            )[0, -1],
            dtype=np.float32,
        )
        # Raw unscaled policy log-probs (exact match to token_logprobs!)
        lse_raw = float(np.logaddexp.reduce(logits))
        if temperature <= 0.0:
            nxt = int(np.argmax(logits))
        else:
            key, sk = jax.random.split(key)
            scaled = jnp.asarray(logits / float(temperature), dtype=jnp.float32)
            nxt = int(jax.random.categorical(sk, scaled))
        cur.append(nxt)
        logps.append(float(logits[nxt] - lse_raw))

    full_ids = np.asarray(cur, dtype=np.int32)
    lp_arr = np.zeros((len(cur),), dtype=np.float32)
    for idx, lp in enumerate(logps):
        lp_arr[max(0, p_len - 1) + idx] = lp
    return full_ids, lp_arr


def generate_speculative_with_logprobs(
    prompt_ids: Sequence[int],
    lm_cfg: TrainableLMConfig,
    draft_fn: Callable[[Sequence[int], int], List[int]],
    *,
    max_new_tokens: int = 16,
    max_draft_tokens: int = 4,
    temperature: float = 0.0,
    rng: Optional[jax.Array] = None,
    full_params: Optional[Dict[str, Any]] = None,
    frozen_base: Optional[Dict[str, Any]] = None,
    adapters: Optional[Dict[str, Any]] = None,
    lora_cfg: Optional[LoRAConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """Exact lossless speculative rollout with single-pass verified target log-probs.

    Returns ``(full_ids [P+M], raw_token_logps [P+M], draft_proposed, draft_accepted, verify_calls)``.

    Mathematical guarantee:
      - Greedy (``temperature == 0``): output tokens AND raw log-probs are bit/FP32-identical
        to sequential autoregressive decoding!
      - Stochastic (``temperature > 0``): exact rejection sampling against point-mass draft
        proposal preserves the EXACT target distribution ``p_theta(. | x, y_<t)`` while
        recording exact unscaled ``log_pi_old(y_t | x, y_<t)`` straight from the verify pass!
    """
    cur = [int(t) for t in prompt_ids]
    p_len = len(cur)
    emitted_logps: List[float] = []
    remaining = int(max_new_tokens)
    draft_proposed = 0
    draft_accepted = 0
    verify_calls = 0
    key = rng if rng is not None else jax.random.PRNGKey(0)

    while remaining > 0:
        k_lim = min(int(max_draft_tokens), max(0, remaining - 1))
        drafts = list(draft_fn(cur, k_lim))[:k_lim] if k_lim > 0 else []
        k = len(drafts)
        draft_proposed += k

        prefix_len = len(cur)
        cand = cur + drafts
        inp = jnp.asarray([cand], dtype=jnp.int32)
        logits_all = np.asarray(
            _forward_logits(
                lm_cfg,
                inp,
                full_params=full_params,
                frozen_base=frozen_base,
                adapters=adapters,
                lora_cfg=lora_cfg,
            )[0, prefix_len - 1 : prefix_len + k],
            dtype=np.float32,
        )  # [K + 1, V]
        verify_calls += 1

        # Exact raw unscaled log-probs for all K+1 verification rows
        lse_raw = np.logaddexp.reduce(logits_all, axis=-1, keepdims=True)
        raw_logp_rows = logits_all - lse_raw

        if temperature <= 0.0:
            target_toks = np.argmax(logits_all, axis=-1).astype(np.int32)
            n_acc = 0
            while n_acc < k and int(target_toks[n_acc]) == int(drafts[n_acc]):
                cur.append(int(drafts[n_acc]))
                emitted_logps.append(float(raw_logp_rows[n_acc, int(drafts[n_acc])]))
                n_acc += 1
            draft_accepted += n_acc
            if remaining - n_acc > 0:
                bonus = int(target_toks[n_acc])
                cur.append(bonus)
                emitted_logps.append(float(raw_logp_rows[n_acc, bonus]))
                remaining -= n_acc + 1
            else:
                remaining = 0
        else:
            # Exact lossless rejection sampling for deterministic draft token d_i (q = delta_{d_i}):
            #   accept d_i w.p. p(d_i); on reject, sample from residual (p - delta_{d_i})_+ / (1 - p(d_i))
            #   which equals p(y | y != d_i)! Marginal law is EXACTLY p!
            t_val = float(temperature)
            scaled = logits_all / t_val
            scaled_lse = np.logaddexp.reduce(scaled, axis=-1, keepdims=True)
            probs = np.exp(scaled - scaled_lse)

            n_acc = 0
            rejected = False
            while n_acc < k:
                d_i = int(drafts[n_acc])
                key, ku = jax.random.split(key)
                u = float(jax.random.uniform(ku, (), dtype=jnp.float32))
                p_di = float(probs[n_acc, d_i])
                if u <= p_di:
                    cur.append(d_i)
                    emitted_logps.append(float(raw_logp_rows[n_acc, d_i]))
                    n_acc += 1
                else:
                    # Sample correction token from exact residual distribution (p with d_i zeroed)
                    res = probs[n_acc].copy()
                    res[d_i] = 0.0
                    s_res = float(np.sum(res))
                    if s_res > 1e-12:
                        res /= s_res
                        key, kc = jax.random.split(key)
                        corr = int(jax.random.categorical(kc, jnp.log(jnp.maximum(jnp.asarray(res), 1e-30))))
                    else:
                        corr = int(np.argmax(probs[n_acc]))
                    cur.append(corr)
                    emitted_logps.append(float(raw_logp_rows[n_acc, corr]))
                    rejected = True
                    break

            draft_accepted += n_acc
            if not rejected and remaining - n_acc > 0:
                key, kb = jax.random.split(key)
                bonus = int(jax.random.categorical(kb, jnp.asarray(scaled[n_acc])))
                cur.append(bonus)
                emitted_logps.append(float(raw_logp_rows[n_acc, bonus]))
                remaining -= n_acc + 1
            elif rejected:
                remaining -= n_acc + 1
            else:
                remaining = 0

    full_ids = np.asarray(cur[: p_len + max_new_tokens], dtype=np.int32)
    lp_arr = np.zeros((full_ids.shape[0],), dtype=np.float32)
    for idx, lp in enumerate(emitted_logps[:max_new_tokens]):
        lp_arr[max(0, p_len - 1) + idx] = lp
    return full_ids, lp_arr, draft_proposed, draft_accepted, verify_calls


class SpeculativeRLVREngine:
    """Closed-loop Speculative-Rollout Accelerated Online RLVR / GRPO Engine."""

    def __init__(
        self,
        lm_cfg: TrainableLMConfig,
        base_params: Dict[str, Any],
        spec_cfg: Optional[SpecRLVRConfig] = None,
        *,
        lora_cfg: Optional[LoRAConfig] = None,
        opt_cfg: Optional[OptimizerConfig] = None,
        sched_cfg: Optional[SchedulerConfig] = None,
        optimizer: Optional[Any] = None,
        reward_registry: Optional[RewardRegistry] = None,
        custom_draft_fn: Optional[Callable[[Sequence[int], int], List[int]]] = None,
    ) -> None:
        self.lm_cfg = lm_cfg
        self.spec_cfg = spec_cfg or SpecRLVRConfig()
        self.registry = reward_registry or default_reward_registry()
        self.custom_draft_fn = custom_draft_fn

        # Zero-copy adapter attachment when use_lora=True
        self.lora_cfg: Optional[LoRAConfig] = None
        self.adapter_sync: Optional[ZeroCopyAdapterSync] = None
        if self.spec_cfg.use_lora:
            self.lora_cfg = lora_cfg or LoRAConfig(variant="lora", rank=8, alpha=16.0)
            key = jax.random.PRNGKey(self.spec_cfg.seed)
            # Only copy base_params for reference KL when QLoRA quantizes base weights.
            if self.lora_cfg.qlora_bits == 4:
                self.ref_params = copy.deepcopy(base_params)
            frozen_base, init_adapters = attach_adapters(
                base_params,
                lm_cfg,
                self.lora_cfg,
                key,
                adapter_dtype=jnp.float32,
            )
            self.frozen_base: Optional[Dict[str, Any]] = frozen_base
            if self.lora_cfg.qlora_bits != 4:
                # Zero-copy reference model: reuse exact unmodified frozen_base (halves base RAM!).
                self.ref_params = frozen_base
            self.params: Any = init_adapters
            self.adapter_sync = ZeroCopyAdapterSync(
                frozen_base,
                init_adapters,
                quantize_int8=self.spec_cfg.sync_quantize_int8,
            )
            lr_mults = build_adapter_lr_multipliers(init_adapters, self.lora_cfg)
        else:
            self.ref_params = copy.deepcopy(base_params)
            self.frozen_base = None
            self.params = copy.deepcopy(base_params)
            lr_mults = None

        if optimizer is not None:
            self.opt = optimizer
        else:
            ocfg = opt_cfg or OptimizerConfig(name="adamw", learning_rate=5e-4, weight_decay=0.0)
            scfg = sched_cfg or SchedulerConfig(name="constant", warmup_steps=0, total_steps=100)
            self.opt = build_optimizer(ocfg, scfg, lr_multipliers=lr_mults)

        self.opt_state = self.opt.init(self.params)
        self.policy_version: int = 0
        self.drafter = OnlineRewardNGramDrafter(
            order=self.spec_cfg.ngram_order,
            min_suffix_match=self.spec_cfg.min_suffix_match,
        )
        self._suffix_only = SuffixLookupDrafter(min_match=self.spec_cfg.min_suffix_match)
        self._rng = jax.random.PRNGKey(self.spec_cfg.seed + 1337)

    @property
    def rollout_base_params(self) -> Optional[Dict[str, Any]]:
        """Expose the shared frozen base reference to assert zero-copy identity."""
        return self.adapter_sync.frozen_base if self.adapter_sync is not None else self.params

    @property
    def trainer_base_params(self) -> Optional[Dict[str, Any]]:
        return self.frozen_base

    def _select_draft_fn(self) -> Callable[[Sequence[int], int], List[int]]:
        mode = self.spec_cfg.draft_mode
        if mode == "custom" and self.custom_draft_fn is not None:
            return self.custom_draft_fn
        if mode == "suffix":
            return lambda ctx, k: list(self._suffix_only.draft(ctx, k).tokens)
        if mode == "ngram":
            return self.drafter.draft
        # "hybrid": custom fallback if provided, else online suffix + reward-weighted n-gram
        def _hybrid(ctx: Sequence[int], k: int) -> List[int]:
            out = self.drafter.draft(ctx, k)
            if out:
                return out
            if self.custom_draft_fn is not None:
                return list(self.custom_draft_fn(ctx, k))
            return []
        return _hybrid

    def _rollout_model_kwargs(self) -> Dict[str, Any]:
        if self.adapter_sync is not None and self.lora_cfg is not None:
            _ver, shared_base, active_adp = self.adapter_sync.pull()
            return {
                "frozen_base": shared_base,
                "adapters": active_adp,
                "lora_cfg": self.lora_cfg,
            }
        return {"full_params": self.params}

    def generate_group_rollouts(
        self,
        prompt_ids: Sequence[int],
        *,
        group_size: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        max_draft_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        rng: Optional[jax.Array] = None,
    ) -> SpecRolloutBatch:
        """Generate ``G`` completions speculatively with exact ``old_token_logprobs``."""
        t0 = time.perf_counter()
        g = int(group_size if group_size is not None else self.spec_cfg.group_size)
        m_new = int(max_new_tokens if max_new_tokens is not None else self.spec_cfg.max_new_tokens)
        m_draft = int(max_draft_tokens if max_draft_tokens is not None else self.spec_cfg.max_draft_tokens)
        temp = float(temperature if temperature is not None else self.spec_cfg.temperature)
        key = rng if rng is not None else self._next_rng()
        draft_fn = self._select_draft_fn()
        mkw = self._rollout_model_kwargs()

        full_list: List[np.ndarray] = []
        lp_list: List[np.ndarray] = []
        tot_prop = 0
        tot_acc = 0
        tot_ver = 0
        tot_gen = 0
        p_len = len(prompt_ids)

        for _ in range(g):
            key, sk = jax.random.split(key)
            f_ids, f_lp, prop, acc, ver = generate_speculative_with_logprobs(
                prompt_ids,
                self.lm_cfg,
                draft_fn,
                max_new_tokens=m_new,
                max_draft_tokens=m_draft,
                temperature=temp,
                rng=sk,
                **mkw,
            )
            full_list.append(f_ids)
            lp_list.append(f_lp)
            tot_prop += prop
            tot_acc += acc
            tot_ver += ver
            tot_gen += max(0, f_ids.shape[0] - p_len)

        full_arr = np.stack(full_list, axis=0)
        old_lp_arr = np.stack(lp_list, axis=0)
        total_len = full_arr.shape[1]
        labels = np.full((g, total_len), -100, dtype=np.int32)
        mask = np.zeros((g, total_len), dtype=np.float32)
        for j in range(max(0, p_len - 1), total_len - 1):
            labels[:, j] = full_arr[:, j + 1]
            mask[:, j] = 1.0

        return SpecRolloutBatch(
            full_ids=full_arr,
            labels=labels,
            response_mask=mask,
            old_token_logprobs=old_lp_arr,
            draft_proposed=tot_prop,
            draft_accepted=tot_acc,
            verify_calls=tot_ver,
            tokens_generated=tot_gen,
            rollout_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _next_rng(self) -> jax.Array:
        self._rng, sk = jax.random.split(self._rng)
        return sk

    def step(
        self,
        example: RLVRExample,
        decode_fn: Callable[[Sequence[int]], str],
        *,
        custom_rewards: Optional[np.ndarray] = None,
        rollout_override: Optional[SpecRolloutBatch] = None,
    ) -> RLVRStepMetrics:
        """Run one closed-loop speculative rollout -> verify -> RL update -> adapter sync step."""
        cfg = self.spec_cfg
        rollout = rollout_override if rollout_override is not None else self.generate_group_rollouts(example.prompt_ids)
        p_len = len(example.prompt_ids)

        if custom_rewards is not None:
            rewards = np.asarray(custom_rewards, dtype=np.float32)
        else:
            rewards = np.asarray(
                [
                    self.registry.score(
                        cfg.verifier_name,
                        decode_fn(rollout.full_ids[g, p_len:].tolist()),
                        example.ground_truth,
                        example.metadata,
                    )
                    for g in range(cfg.group_size)
                ],
                dtype=np.float32,
            )

        # Feed completed trajectories back into the self-speculating n-gram drafter
        for g in range(cfg.group_size):
            self.drafter.observe(rollout.full_ids[g].tolist(), float(rewards[g]))

        ids_a = jnp.asarray(rollout.full_ids, dtype=jnp.int32)
        lbl_a = jnp.asarray(rollout.labels, dtype=jnp.int32)
        msk_a = jnp.asarray(rollout.response_mask, dtype=jnp.float32)
        old_lp_a = jax.lax.stop_gradient(jnp.asarray(rollout.old_token_logprobs, dtype=jnp.float32))
        rew_a = jnp.asarray(rewards, dtype=jnp.float32)

        ref_lp_a = jax.lax.stop_gradient(
            _forward_token_logprobs(
                self.lm_cfg,
                ids_a,
                lbl_a,
                chunk_size=cfg.ce_chunk_size,
                full_params=self.ref_params,
            )
        )

        is_dr = cfg.method == "dr_grpo"
        eps_high = cfg.eps_high if cfg.method in ("dapo", "dr_grpo") else cfg.eps_low

        def _loss_fn(trainable: Any) -> Tuple[jax.Array, Dict[str, jax.Array]]:
            if self.adapter_sync is not None and self.lora_cfg is not None:
                cur_lp = _forward_token_logprobs(
                    self.lm_cfg,
                    ids_a,
                    lbl_a,
                    chunk_size=cfg.ce_chunk_size,
                    frozen_base=self.frozen_base,
                    adapters=trainable,
                    lora_cfg=self.lora_cfg,
                )
            else:
                cur_lp = _forward_token_logprobs(
                    self.lm_cfg,
                    ids_a,
                    lbl_a,
                    chunk_size=cfg.ce_chunk_size,
                    full_params=trainable,
                )

            if cfg.method in ("grpo", "dapo", "dr_grpo"):
                adv = compute_group_advantages(rew_a, cfg.group_size, normalize_std=(not is_dr))
                loss, kl, clip_f = grpo_loss(
                    cur_lp,
                    old_lp_a,
                    ref_lp_a,
                    adv,
                    msk_a,
                    eps_low=cfg.eps_low,
                    eps_high=eps_high,
                    beta_kl=cfg.beta_kl,
                    dr_grpo=is_dr,
                )
                return loss, {"kl": kl, "clip_frac": clip_f}
            if cfg.method == "rloo":
                seq_lp = jnp.sum(cur_lp * msk_a, axis=-1)
                loss, mean_adv = rloo_loss(seq_lp, rew_a, cfg.group_size)
                return loss, {"kl": jnp.float32(0.0), "clip_frac": mean_adv}
            raise ValueError(f"Unsupported RLVR method: {cfg.method!r}")

        t_upd = time.perf_counter()
        (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(self.params)
        self.params, self.opt_state, info = self.opt.update(self.params, grads, self.opt_state)
        update_ms = (time.perf_counter() - t_upd) * 1000.0

        # Zero-copy adapter delta sync (or full version bump)
        if self.adapter_sync is not None:
            pkt = self.adapter_sync.sync(self.params)
            self.policy_version = pkt.version
            sync_ms = pkt.sync_ms
            bytes_synced = pkt.bytes_synced
            comp_ratio = pkt.compression_ratio
        else:
            self.policy_version += 1
            sync_ms = 0.0
            bytes_synced = _tree_nbytes(self.params)
            comp_ratio = 1.0

        return RLVRStepMetrics(
            step=self.policy_version,
            policy_version=self.policy_version,
            method=cfg.method,
            policy_loss=float(loss),
            kl=float(aux["kl"]),
            clip_frac=float(aux["clip_frac"]),
            mean_reward=float(np.mean(rewards)),
            max_reward=float(np.max(rewards)),
            grad_norm=float(info["grad_norm"]),
            lr=float(info["lr"]),
            draft_acceptance_rate=rollout.draft_acceptance_rate,
            effective_tokens_per_verify=rollout.effective_tokens_per_verify,
            rollout_speedup_x=rollout.rollout_speedup_x,
            adapter_sync_ms=sync_ms,
            bytes_synced=bytes_synced,
            compression_ratio=comp_ratio,
            rollout_ms=rollout.rollout_ms,
            update_ms=update_ms,
        )

    def train(
        self,
        prompts: Sequence[RLVRExample],
        decode_fn: Callable[[Sequence[int]], str],
        *,
        total_steps: int = 10,
        reward_fn: Optional[Callable[[int, SpecRolloutBatch], np.ndarray]] = None,
    ) -> SpecRLVRResult:
        """Execute ``total_steps`` closed-loop speculative RLVR iterations."""
        if not prompts:
            raise ValueError("prompts must be non-empty")
        history: List[RLVRStepMetrics] = []
        for s in range(int(total_steps)):
            ex = prompts[s % len(prompts)]
            if reward_fn is not None:
                rollout = self.generate_group_rollouts(ex.prompt_ids)
                custom_r = np.asarray(reward_fn(s, rollout), dtype=np.float32)
                m = self.step(ex, decode_fn, custom_rewards=custom_r, rollout_override=rollout)
            else:
                m = self.step(ex, decode_fn)
            history.append(m)

        avg_acc = float(np.mean([h.draft_acceptance_rate for h in history])) if history else 0.0
        avg_spd = float(np.mean([h.rollout_speedup_x for h in history])) if history else 1.0
        return SpecRLVRResult(
            frozen_base=self.frozen_base,
            params=self.params,
            opt_state=self.opt_state,
            policy_version=self.policy_version,
            method=self.spec_cfg.method,
            final_step=len(history),
            final_loss=history[-1].policy_loss if history else 0.0,
            final_mean_reward=history[-1].mean_reward if history else 0.0,
            avg_acceptance_rate=avg_acc,
            avg_rollout_speedup_x=avg_spd,
            history=history,
            sync_packets=list(self.adapter_sync.sync_history) if self.adapter_sync is not None else [],
        )

    def export_merged_params(self) -> Dict[str, Any]:
        """Merge active LoRA adapters back into a standalone copy of base weights."""
        if self.adapter_sync is not None and self.frozen_base is not None and self.lora_cfg is not None:
            return merge_adapters(self.frozen_base, self.params, self.lora_cfg)
        return copy.deepcopy(self.params)


__all__ = [
    "AdapterDeltaPacket",
    "ZeroCopyAdapterSync",
    "OnlineRewardNGramDrafter",
    "SpecRolloutBatch",
    "RLVRStepMetrics",
    "SpecRLVRResult",
    "SpecRLVRConfig",
    "generate_autoregressive_with_logprobs",
    "generate_speculative_with_logprobs",
    "SpeculativeRLVREngine",
]
