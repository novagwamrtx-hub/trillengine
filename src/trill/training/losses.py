"""Numerically rock-solid, vectorized JAX loss functions for TrillEngine training.

Includes:
  - Chunked/Fused Linear Cross-Entropy (``O(chunk * V)`` HBM, exact gradient parity!)
  - Z-loss, label smoothing, and Multi-Token Prediction (MTP) auxiliary loss
  - Preference Alignment: DPO, cDPO, IPO, SimPO, ORPO, KTO
  - RLVR: GRPO (Schulman k3 KL, DAPO asymmetric clipping, Dr. GRPO), RLOO
  - Knowledge Distillation: forward KL, reverse KL, JSD, soft+hard CE blend
"""
from __future__ import annotations

from typing import Literal, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Naive & Chunked/Fused Linear Cross-Entropy + Z-Loss + MTP
# ---------------------------------------------------------------------------

def _token_ce_and_z(
    logits_f32: jax.Array,
    labels: jax.Array,
    *,
    label_smoothing: float = 0.0,
    z_loss_coef: float = 0.0,
) -> Tuple[jax.Array, jax.Array]:
    """Compute per-token ``(ce_loss, z_loss)`` from FP32 logits ``[N, V]``."""
    v = logits_f32.shape[-1]
    lse = jax.nn.logsumexp(logits_f32, axis=-1)  # [N]
    safe_labels = jnp.maximum(labels, 0)
    target_logits = jnp.take_along_axis(logits_f32, safe_labels[:, None], axis=-1)[:, 0]
    nll = lse - target_logits
    if label_smoothing > 0.0:
        log_probs_mean = jnp.mean(logits_f32, axis=-1) - lse
        smooth = -log_probs_mean
        eps = jnp.float32(label_smoothing)
        ce = (1.0 - eps) * nll + eps * smooth
    else:
        ce = nll
    z = jnp.float32(z_loss_coef) * jnp.square(lse) if z_loss_coef > 0.0 else jnp.zeros_like(lse)
    return ce, z


def naive_linear_cross_entropy(
    hidden: jax.Array,
    lm_head_w: jax.Array,
    labels: jax.Array,
    *,
    label_smoothing: float = 0.0,
    z_loss_coef: float = 0.0,
    ignore_index: int = -100,
    mask: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Reference FP32 linear cross-entropy returning ``(total_loss, ce_loss, z_loss)``."""
    h_flat = hidden.reshape(-1, hidden.shape[-1]).astype(jnp.float32)
    y_flat = labels.reshape(-1)
    valid = (y_flat != ignore_index).astype(jnp.float32)
    if mask is not None:
        valid = valid * mask.reshape(-1).astype(jnp.float32)

    logits = jnp.matmul(h_flat, lm_head_w.astype(jnp.float32).T)
    ce_tok, z_tok = _token_ce_and_z(logits, y_flat, label_smoothing=label_smoothing, z_loss_coef=z_loss_coef)
    denom = jnp.maximum(jnp.sum(valid), jnp.float32(1.0))
    ce_loss = jnp.sum(ce_tok * valid) / denom
    z_loss = jnp.sum(z_tok * valid) / denom
    return ce_loss + z_loss, ce_loss, z_loss


def chunked_linear_cross_entropy(
    hidden: jax.Array,
    lm_head_w: jax.Array,
    labels: jax.Array,
    *,
    chunk_size: int = 256,
    label_smoothing: float = 0.0,
    z_loss_coef: float = 0.0,
    ignore_index: int = -100,
    mask: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Memory-optimal chunked linear cross-entropy via checkpointed ``jax.lax.scan``.

    Peak logit HBM is ``O(chunk_size * vocab_size)`` instead of ``O(B * T * vocab_size)``!
    Gradients match ``naive_linear_cross_entropy`` to FP32 machine precision.
    """
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    y_flat = labels.reshape(-1)
    valid_flat = (y_flat != ignore_index).astype(jnp.float32)
    if mask is not None:
        valid_flat = valid_flat * mask.reshape(-1).astype(jnp.float32)

    n = h_flat.shape[0]
    cs = max(1, min(int(chunk_size), n))
    pad = (cs - (n % cs)) % cs
    if pad > 0:
        h_flat = jnp.pad(h_flat, ((0, pad), (0, 0)))
        y_flat = jnp.pad(y_flat, (0, pad), constant_values=ignore_index)
        valid_flat = jnp.pad(valid_flat, (0, pad), constant_values=0.0)

    n_chunks = h_flat.shape[0] // cs
    h_chunks = h_flat.reshape(n_chunks, cs, h_flat.shape[-1])
    y_chunks = y_flat.reshape(n_chunks, cs)
    v_chunks = valid_flat.reshape(n_chunks, cs)
    w_f32 = lm_head_w.astype(jnp.float32)

    @jax.checkpoint
    def _chunk_sum(h_c: jax.Array, y_c: jax.Array, v_c: jax.Array) -> Tuple[jax.Array, jax.Array]:
        logits = jnp.matmul(h_c.astype(jnp.float32), w_f32.T)
        ce_c, z_c = _token_ce_and_z(logits, y_c, label_smoothing=label_smoothing, z_loss_coef=z_loss_coef)
        return jnp.sum(ce_c * v_c), jnp.sum(z_c * v_c)

    def _scan_body(carry, inputs):
        ce_acc, z_acc = carry
        h_c, y_c, v_c = inputs
        ce_s, z_s = _chunk_sum(h_c, y_c, v_c)
        return (ce_acc + ce_s, z_acc + z_s), None

    (ce_sum, z_sum), _ = jax.lax.scan(
        _scan_body,
        (jnp.float32(0.0), jnp.float32(0.0)),
        (h_chunks, y_chunks, v_chunks),
    )
    denom = jnp.maximum(jnp.sum(valid_flat), jnp.float32(1.0))
    ce_loss = ce_sum / denom
    z_loss = z_sum / denom
    return ce_loss + z_loss, ce_loss, z_loss


def mtp_auxiliary_loss(
    mtp_hiddens: Sequence[jax.Array],
    lm_head_w: jax.Array,
    labels: jax.Array,
    *,
    chunk_size: int = 256,
    coef: float = 0.1,
    ignore_index: int = -100,
) -> jax.Array:
    """Multi-Token Prediction auxiliary loss predicting ``t + 2, t + 3, ...``."""
    if not mtp_hiddens or coef <= 0.0:
        return jnp.float32(0.0)
    total = jnp.float32(0.0)
    used = 0
    seq_len = labels.shape[1]
    for offset, h_m in enumerate(mtp_hiddens, start=1):
        if seq_len <= offset:
            continue
        h_slice = h_m[:, :-offset, :]
        y_slice = labels[:, offset:]
        loss_k, _, _ = chunked_linear_cross_entropy(
            h_slice, lm_head_w, y_slice, chunk_size=chunk_size, ignore_index=ignore_index
        )
        total = total + loss_k
        used += 1
    if used == 0:
        return jnp.float32(0.0)
    return jnp.float32(coef) * (total / jnp.float32(used))


def token_logprobs(
    hidden: jax.Array,
    lm_head_w: jax.Array,
    labels: jax.Array,
    *,
    chunk_size: int = 256,
    ignore_index: int = -100,
) -> jax.Array:
    """Compute per-token log-probabilities ``[B, T]`` without materializing full logits."""
    b, t, d = hidden.shape
    h_flat = hidden.reshape(-1, d)
    y_flat = labels.reshape(-1)
    n = h_flat.shape[0]
    cs = max(1, min(int(chunk_size), n))
    pad = (cs - (n % cs)) % cs
    if pad > 0:
        h_flat = jnp.pad(h_flat, ((0, pad), (0, 0)))
        y_flat = jnp.pad(y_flat, (0, pad), constant_values=ignore_index)

    n_chunks = h_flat.shape[0] // cs
    h_chunks = h_flat.reshape(n_chunks, cs, d)
    y_chunks = y_flat.reshape(n_chunks, cs)
    w_f32 = lm_head_w.astype(jnp.float32)

    @jax.checkpoint
    def _chunk_lp(_, inputs):
        h_c, y_c = inputs
        logits = jnp.matmul(h_c.astype(jnp.float32), w_f32.T)
        lse = jax.nn.logsumexp(logits, axis=-1)
        safe_y = jnp.maximum(y_c, 0)
        tgt = jnp.take_along_axis(logits, safe_y[:, None], axis=-1)[:, 0]
        lp = jnp.where(y_c != ignore_index, tgt - lse, jnp.float32(0.0))
        return None, lp

    _, lp_chunks = jax.lax.scan(_chunk_lp, None, (h_chunks, y_chunks))
    return lp_chunks.reshape(-1)[:n].reshape(b, t)


def sequence_logprobs(
    hidden: jax.Array,
    lm_head_w: jax.Array,
    labels: jax.Array,
    *,
    mask: Optional[jax.Array] = None,
    chunk_size: int = 256,
    ignore_index: int = -100,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(sum_logp [B], mean_logp [B], token_counts [B])``."""
    lp = token_logprobs(hidden, lm_head_w, labels, chunk_size=chunk_size, ignore_index=ignore_index)
    valid = (labels != ignore_index).astype(jnp.float32)
    if mask is not None:
        valid = valid * mask.astype(jnp.float32)
    counts = jnp.sum(valid, axis=-1)
    sum_lp = jnp.sum(lp * valid, axis=-1)
    mean_lp = sum_lp / jnp.maximum(counts, jnp.float32(1.0))
    return sum_lp, mean_lp, counts


# ---------------------------------------------------------------------------
# Preference Alignment: DPO / cDPO / IPO / SimPO / ORPO / KTO
# ---------------------------------------------------------------------------

def dpo_loss(
    pi_chosen_lp: jax.Array,
    pi_rejected_lp: jax.Array,
    ref_chosen_lp: jax.Array,
    ref_rejected_lp: jax.Array,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """DPO & cDPO loss. Always detaches reference logprobs via ``stop_gradient``."""
    rc = jax.lax.stop_gradient(ref_chosen_lp.astype(jnp.float32))
    rr = jax.lax.stop_gradient(ref_rejected_lp.astype(jnp.float32))
    logits = jnp.float32(beta) * ((pi_chosen_lp.astype(jnp.float32) - rc) - (pi_rejected_lp.astype(jnp.float32) - rr))
    eps = jnp.float32(label_smoothing)
    loss_vec = -(1.0 - eps) * jax.nn.log_sigmoid(logits) - eps * jax.nn.log_sigmoid(-logits)
    chosen_reward = jnp.float32(beta) * (pi_chosen_lp.astype(jnp.float32) - rc)
    rejected_reward = jnp.float32(beta) * (pi_rejected_lp.astype(jnp.float32) - rr)
    acc = jnp.mean((logits > 0.0).astype(jnp.float32))
    return jnp.mean(loss_vec), acc, jnp.mean(chosen_reward - rejected_reward)


def ipo_loss(
    pi_chosen_lp: jax.Array,
    pi_rejected_lp: jax.Array,
    ref_chosen_lp: jax.Array,
    ref_rejected_lp: jax.Array,
    *,
    beta: float = 0.1,
) -> Tuple[jax.Array, jax.Array]:
    """Identity Preference Optimization (IPO) quadratic margin loss."""
    rc = jax.lax.stop_gradient(ref_chosen_lp.astype(jnp.float32))
    rr = jax.lax.stop_gradient(ref_rejected_lp.astype(jnp.float32))
    margin = (pi_chosen_lp.astype(jnp.float32) - rc) - (pi_rejected_lp.astype(jnp.float32) - rr)
    target = jnp.float32(1.0 / (2.0 * max(beta, 1e-6)))
    loss = jnp.mean(jnp.square(margin - target))
    acc = jnp.mean((margin > 0.0).astype(jnp.float32))
    return loss, acc


def simpo_loss(
    pi_chosen_mean_lp: jax.Array,
    pi_rejected_mean_lp: jax.Array,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Reference-free SimPO length-normalized margin loss."""
    diff = pi_chosen_mean_lp.astype(jnp.float32) - pi_rejected_mean_lp.astype(jnp.float32)
    logits = jnp.float32(beta) * diff - jnp.float32(gamma)
    loss = -jnp.mean(jax.nn.log_sigmoid(logits))
    acc = jnp.mean((diff > 0.0).astype(jnp.float32))
    return loss, acc, jnp.mean(jnp.float32(beta) * diff)


def orpo_loss(
    sft_loss_chosen: jax.Array,
    pi_chosen_mean_lp: jax.Array,
    pi_rejected_mean_lp: jax.Array,
    *,
    lam: float = 0.1,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """ORPO: SFT NLL + Odds-Ratio preference penalty (zero reference model HBM!)."""
    def _log_odds(avg_lp: jax.Array) -> jax.Array:
        lp = jnp.clip(avg_lp.astype(jnp.float32), -50.0, -1e-6)
        log1m = jnp.log(jnp.maximum(1.0 - jnp.exp(lp), 1e-7))
        return lp - log1m

    log_or = _log_odds(pi_chosen_mean_lp) - _log_odds(pi_rejected_mean_lp)
    or_pen = -jnp.mean(jax.nn.log_sigmoid(log_or))
    total = sft_loss_chosen.astype(jnp.float32) + jnp.float32(lam) * or_pen
    acc = jnp.mean((log_or > 0.0).astype(jnp.float32))
    return total, or_pen, acc


def kto_loss(
    pi_lp: jax.Array,
    ref_lp: jax.Array,
    desirable_mask: jax.Array,
    *,
    beta: float = 0.1,
    lambda_d: float = 1.0,
    lambda_u: float = 1.0,
) -> Tuple[jax.Array, jax.Array]:
    """Kahneman-Tversky Optimization (KTO) with detached KL baseline ``z_ref``."""
    pi = pi_lp.astype(jnp.float32)
    ref = jax.lax.stop_gradient(ref_lp.astype(jnp.float32))
    kl = jnp.maximum(jnp.float32(0.0), jax.lax.stop_gradient(jnp.mean(pi - ref)))
    r = jnp.float32(beta) * (pi - ref)
    d_mask = desirable_mask.astype(jnp.float32)
    u_mask = 1.0 - d_mask
    loss_d = jnp.float32(lambda_d) * (1.0 - jax.nn.sigmoid(r - kl))
    loss_u = jnp.float32(lambda_u) * (1.0 - jax.nn.sigmoid(kl - r))
    loss = jnp.mean(d_mask * loss_d + u_mask * loss_u)
    return loss, kl


# ---------------------------------------------------------------------------
# RLVR: Schulman k3 KL, GRPO (Dr. GRPO / DAPO), RLOO
# ---------------------------------------------------------------------------

def schulman_k3_kl(log_pi: jax.Array, log_ref: jax.Array) -> jax.Array:
    """Unbiased, non-negative Schulman k3 KL estimator: ``exp(r) - r - 1 >= 0``."""
    delta = jnp.clip(jax.lax.stop_gradient(log_ref.astype(jnp.float32)) - log_pi.astype(jnp.float32), -20.0, 20.0)
    return jnp.maximum(jnp.exp(delta) - delta - 1.0, jnp.float32(0.0))


def compute_group_advantages(
    rewards: jax.Array,
    group_size: int,
    *,
    normalize_std: bool = True,
    eps: float = 1e-6,
) -> jax.Array:
    """Compute group-relative advantages for flat reward vector ``[B * G]``."""
    r = rewards.astype(jnp.float32).reshape(-1, group_size)
    mean = jnp.mean(r, axis=-1, keepdims=True)
    adv = r - mean
    if normalize_std:
        std = jnp.std(r, axis=-1, keepdims=True)
        adv = adv / (std + jnp.float32(eps))
    return jax.lax.stop_gradient(adv.reshape(-1))


def grpo_loss(
    token_logp: jax.Array,
    old_token_logp: jax.Array,
    ref_token_logp: jax.Array,
    advantages: jax.Array,
    mask: jax.Array,
    *,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    beta_kl: float = 0.04,
    dr_grpo: bool = False,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """GRPO clipped surrogate loss with Schulman k3 KL, DAPO clipping & Dr. GRPO option."""
    lp = token_logp.astype(jnp.float32)
    old_lp = jax.lax.stop_gradient(old_token_logp.astype(jnp.float32))
    adv = jax.lax.stop_gradient(advantages.astype(jnp.float32))[:, None]
    m = mask.astype(jnp.float32)

    log_ratio = jnp.clip(lp - old_lp, -20.0, 20.0)
    ratio = jnp.exp(log_ratio)
    ratio_clipped = jnp.clip(ratio, 1.0 - float(eps_low), 1.0 + float(eps_high))
    surr1 = ratio * adv
    surr2 = ratio_clipped * adv
    pg_loss = -jnp.minimum(surr1, surr2)

    kl = schulman_k3_kl(lp, ref_token_logp)
    per_tok = pg_loss + jnp.float32(beta_kl) * kl

    if dr_grpo:
        # Dr. GRPO: avoid per-sequence length bias by normalizing over a fixed batch*len scale
        denom = jnp.maximum(jnp.float32(m.shape[0] * m.shape[1]), jnp.float32(1.0))
        loss = jnp.sum(per_tok * m) / denom
        mean_kl = jnp.sum(kl * m) / jnp.maximum(jnp.sum(m), jnp.float32(1.0))
    else:
        seq_counts = jnp.maximum(jnp.sum(m, axis=-1), jnp.float32(1.0))
        loss = jnp.mean(jnp.sum(per_tok * m, axis=-1) / seq_counts)
        mean_kl = jnp.mean(jnp.sum(kl * m, axis=-1) / seq_counts)

    clip_frac = jnp.sum(((ratio < 1.0 - float(eps_low)) | (ratio > 1.0 + float(eps_high))).astype(jnp.float32) * m) / jnp.maximum(jnp.sum(m), jnp.float32(1.0))
    return loss, mean_kl, clip_frac


def rloo_loss(
    seq_logp: jax.Array,
    rewards: jax.Array,
    group_size: int,
) -> Tuple[jax.Array, jax.Array]:
    """REINFORCE Leave-One-Out (RLOO) policy gradient loss."""
    r = rewards.astype(jnp.float32).reshape(-1, group_size)
    lp = seq_logp.astype(jnp.float32).reshape(-1, group_size)
    if group_size < 2:
        raise ValueError(f"RLOO requires group_size >= 2, got {group_size}")
    total_r = jnp.sum(r, axis=-1, keepdims=True)
    loo_baseline = (total_r - r) / jnp.float32(group_size - 1)
    adv = jax.lax.stop_gradient(r - loo_baseline)
    loss = -jnp.mean(adv * lp)
    return loss, jnp.mean(adv)


# ---------------------------------------------------------------------------
# Knowledge Distillation (Forward KL, Reverse KL, JSD + Hard CE Blend)
# ---------------------------------------------------------------------------

def distillation_loss(
    student_logits: jax.Array,
    teacher_logits: jax.Array,
    *,
    labels: Optional[jax.Array] = None,
    temperature: float = 2.0,
    mode: Literal["forward_kl", "reverse_kl", "jsd"] = "forward_kl",
    alpha_kd: float = 0.5,
    ignore_index: int = -100,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Temperature-scaled Knowledge Distillation with soft KL/JSD + optional hard CE."""
    t_val = jnp.float32(max(temperature, 1e-4))
    s_logp = jax.nn.log_softmax(student_logits.astype(jnp.float32) / t_val, axis=-1)
    t_logits = jax.lax.stop_gradient(teacher_logits.astype(jnp.float32) / t_val)
    t_logp = jax.nn.log_softmax(t_logits, axis=-1)
    s_p = jnp.exp(s_logp)
    t_p = jnp.exp(t_logp)

    if mode == "forward_kl":
        div_tok = jnp.sum(t_p * (t_logp - s_logp), axis=-1)
    elif mode == "reverse_kl":
        div_tok = jnp.sum(s_p * (s_logp - t_logp), axis=-1)
    elif mode == "jsd":
        m_p = 0.5 * (s_p + t_p)
        m_logp = jnp.log(jnp.maximum(m_p, 1e-12))
        div_tok = 0.5 * (
            jnp.sum(t_p * (t_logp - m_logp), axis=-1) + jnp.sum(s_p * (s_logp - m_logp), axis=-1)
        )
    else:
        raise ValueError(f"Unknown distillation mode: {mode!r}")

    div_tok = div_tok * (t_val * t_val)

    if labels is not None:
        valid = (labels != ignore_index).astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(valid), jnp.float32(1.0))
        kd_loss = jnp.sum(div_tok * valid) / denom
        raw_logp = jax.nn.log_softmax(student_logits.astype(jnp.float32), axis=-1)
        safe_y = jnp.maximum(labels, 0)
        nll = -jnp.take_along_axis(raw_logp, safe_y[..., None], axis=-1)[..., 0]
        ce_loss = jnp.sum(nll * valid) / denom
        total = jnp.float32(alpha_kd) * kd_loss + jnp.float32(1.0 - alpha_kd) * ce_loss
        return total, kd_loss, ce_loss

    kd_loss = jnp.mean(div_tok)
    return kd_loss, kd_loss, jnp.float32(0.0)
