"""Post-training engine: DPO, cDPO, SimPO, ORPO, IPO, KTO, GRPO, RLOO, Distillation."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.training.config import PostTrainConfig
from trill.training.data import (
    KTOExample,
    PreferenceExample,
    RLVRExample,
    RewardRegistry,
    default_reward_registry,
    pad_kto_batch,
    pad_pair_batch,
)
from trill.training.losses import (
    chunked_linear_cross_entropy,
    compute_group_advantages,
    distillation_loss,
    dpo_loss,
    grpo_loss,
    ipo_loss,
    kto_loss,
    orpo_loss,
    rloo_loss,
    sequence_logprobs,
    simpo_loss,
    token_logprobs,
)
from trill.training.model import (
    TrainableLMConfig,
    compute_logits,
    forward_lm,
    get_lm_head_weight,
    init_trainable_lm,
)
from trill.training.optimizers import build_optimizer


@dataclass
class PostTrainResult:
    params: Any
    opt_state: Any
    method: str
    final_step: int
    final_loss: float
    history: List[Dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False


def sample_group_rollouts(
    params: Any,
    prompt_ids: Sequence[int],
    lm_cfg: TrainableLMConfig,
    *,
    group_size: int = 4,
    max_new_tokens: int = 16,
    temperature: float = 1.0,
    rng: Optional[jax.Array] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ``group_size`` completions from ``prompt_ids`` using pure JAX.

    Returns ``(full_ids [G, P+M], labels [G, P+M], response_mask [G, P+M])``.
    """
    key = rng if rng is not None else jax.random.PRNGKey(0)
    p = list(int(x) for x in prompt_ids)
    p_len = len(p)
    cur = jnp.broadcast_to(jnp.asarray(p, dtype=jnp.int32)[None, :], (group_size, p_len))
    temp = jnp.float32(max(temperature, 1e-4))

    for _ in range(max_new_tokens):
        key, sk = jax.random.split(key)
        hidden = forward_lm(params, cur, lm_cfg)
        last_h = hidden[:, -1:, :]
        logits = compute_logits(params, last_h, lm_cfg)[:, 0, :] / temp
        next_tok = jax.random.categorical(sk, logits, axis=-1).astype(jnp.int32)[:, None]
        cur = jnp.concatenate([cur, next_tok], axis=1)

    full = np.asarray(cur, dtype=np.int32)
    g, total_len = full.shape
    labels = np.full((g, total_len), -100, dtype=np.int32)
    mask = np.zeros((g, total_len), dtype=np.float32)
    for j in range(max(0, p_len - 1), total_len - 1):
        labels[:, j] = full[:, j + 1]
        mask[:, j] = 1.0
    return full, labels, mask


class PostTrainer:
    """Unified alignment & RLVR engine (DPO/cDPO/SimPO/ORPO/IPO/KTO/GRPO/RLOO/Distill)."""

    def __init__(
        self,
        cfg: PostTrainConfig,
        lm_cfg: Optional[TrainableLMConfig] = None,
        *,
        reward_registry: Optional[RewardRegistry] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ):
        self.cfg = cfg
        self.lm_cfg = lm_cfg or TrainableLMConfig.from_dict(
            {**cfg.model_cfg, "remat_policy": cfg.remat.policy, "dtype": cfg.dtype}
        )
        self.opt = build_optimizer(cfg.optimizer, cfg.scheduler)
        self.registry = reward_registry or default_reward_registry()
        self.progress_callback = progress_callback
        self.cancel_check = cancel_check

    def _seq_lp(self, params: Any, input_ids: jax.Array, labels: jax.Array, mask: jax.Array) -> Tuple[jax.Array, jax.Array]:
        h = forward_lm(params, input_ids, self.lm_cfg)
        hw = get_lm_head_weight(params, self.lm_cfg)
        s_lp, m_lp, _ = sequence_logprobs(h, hw, labels, mask=mask, chunk_size=self.cfg.remat.ce_chunk_size)
        return s_lp, m_lp

    # ------------------------------------------------------------------
    # Preference Alignment: DPO / cDPO / IPO / SimPO / ORPO
    # ------------------------------------------------------------------

    def fit_preference(
        self,
        examples: Sequence[PreferenceExample],
        *,
        params: Optional[Any] = None,
        ref_params: Optional[Any] = None,
        total_steps: Optional[int] = None,
    ) -> PostTrainResult:
        cfg = self.cfg
        method = cfg.method
        steps = int(total_steps if total_steps is not None else cfg.scheduler.total_steps)
        if params is None:
            params = init_trainable_lm(self.lm_cfg, jax.random.PRNGKey(cfg.seed))
        if method in ("dpo", "cdpo", "ipo") and ref_params is None:
            ref_params = copy.deepcopy(params)

        batch = pad_pair_batch(examples, cfg.data.seq_len, pad_token_id=cfg.data.pad_token_id)
        c_in = jnp.asarray(batch["chosen_input_ids"])
        c_lbl = jnp.asarray(batch["chosen_labels"])
        c_msk = jnp.asarray(batch["chosen_mask"])
        r_in = jnp.asarray(batch["rejected_input_ids"])
        r_lbl = jnp.asarray(batch["rejected_labels"])
        r_msk = jnp.asarray(batch["rejected_mask"])

        # Precompute reference logprobs to free ref model HBM on TPU v6e-1!
        ref_c_lp = None
        ref_r_lp = None
        if method in ("dpo", "cdpo", "ipo"):
            ref_c_lp, _ = jax.lax.stop_gradient(self._seq_lp(ref_params, c_in, c_lbl, c_msk))
            ref_r_lp, _ = jax.lax.stop_gradient(self._seq_lp(ref_params, r_in, r_lbl, r_msk))

        opt_state = self.opt.init(params)

        def _loss_fn(p):
            c_sum, c_mean = self._seq_lp(p, c_in, c_lbl, c_msk)
            r_sum, r_mean = self._seq_lp(p, r_in, r_lbl, r_msk)
            if method in ("dpo", "cdpo"):
                loss, acc, margin = dpo_loss(c_sum, r_sum, ref_c_lp, ref_r_lp, beta=cfg.beta, label_smoothing=cfg.label_smoothing)
                return loss, {"acc": acc, "margin": margin}
            if method == "ipo":
                loss, acc = ipo_loss(c_sum, r_sum, ref_c_lp, ref_r_lp, beta=cfg.beta)
                return loss, {"acc": acc, "margin": jnp.mean((c_sum - ref_c_lp) - (r_sum - ref_r_lp))}
            if method == "simpo":
                loss, acc, margin = simpo_loss(c_mean, r_mean, beta=cfg.beta, gamma=cfg.simpo_gamma)
                return loss, {"acc": acc, "margin": margin}
            if method == "orpo":
                h_c = forward_lm(p, c_in, self.lm_cfg)
                hw = get_lm_head_weight(p, self.lm_cfg)
                sft_c, _, _ = chunked_linear_cross_entropy(
                    h_c, hw, c_lbl, mask=c_msk, chunk_size=cfg.remat.ce_chunk_size
                )
                loss, or_pen, acc = orpo_loss(sft_c, c_mean, r_mean, lam=cfg.orpo_lambda)
                return loss, {"acc": acc, "or_penalty": or_pen, "sft_loss": sft_c}
            raise ValueError(f"Unsupported preference method: {method!r}")

        def _step(p, s):
            (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p)
            new_p, new_s, info = self.opt.update(p, grads, s)
            return new_p, new_s, {"loss": loss, **aux, "grad_norm": info["grad_norm"], "lr": info["lr"]}

        jit_step = jax.jit(_step, donate_argnums=(0, 1))
        return self._run_loop(params, opt_state, jit_step, steps, method)

    # ------------------------------------------------------------------
    # Binary Feedback: KTO
    # ------------------------------------------------------------------

    def fit_kto(
        self,
        examples: Sequence[KTOExample],
        *,
        params: Optional[Any] = None,
        ref_params: Optional[Any] = None,
        total_steps: Optional[int] = None,
    ) -> PostTrainResult:
        cfg = self.cfg
        steps = int(total_steps if total_steps is not None else cfg.scheduler.total_steps)
        if params is None:
            params = init_trainable_lm(self.lm_cfg, jax.random.PRNGKey(cfg.seed))
        if ref_params is None:
            ref_params = copy.deepcopy(params)

        batch = pad_kto_batch(examples, cfg.data.seq_len, pad_token_id=cfg.data.pad_token_id)
        inp = jnp.asarray(batch["input_ids"])
        lbl = jnp.asarray(batch["labels"])
        msk = jnp.asarray(batch["mask"])
        des = jnp.asarray(batch["desirable"])
        ref_lp, _ = jax.lax.stop_gradient(self._seq_lp(ref_params, inp, lbl, msk))
        opt_state = self.opt.init(params)

        def _loss_fn(p):
            pi_lp, _ = self._seq_lp(p, inp, lbl, msk)
            loss, kl = kto_loss(
                pi_lp, ref_lp, des, beta=cfg.beta, lambda_d=cfg.kto_lambda_d, lambda_u=cfg.kto_lambda_u
            )
            return loss, {"kl": kl}

        def _step(p, s):
            (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p)
            new_p, new_s, info = self.opt.update(p, grads, s)
            return new_p, new_s, {"loss": loss, **aux, "grad_norm": info["grad_norm"], "lr": info["lr"]}

        jit_step = jax.jit(_step, donate_argnums=(0, 1))
        return self._run_loop(params, opt_state, jit_step, steps, "kto")

    # ------------------------------------------------------------------
    # RLVR: GRPO (Dr. GRPO / DAPO / Schulman k3 KL) & RLOO
    # ------------------------------------------------------------------

    def fit_rl(
        self,
        rollout_ids: np.ndarray,
        rollout_labels: np.ndarray,
        rollout_mask: np.ndarray,
        rewards: np.ndarray,
        *,
        params: Optional[Any] = None,
        ref_params: Optional[Any] = None,
        total_steps: Optional[int] = None,
    ) -> PostTrainResult:
        """Train GRPO or RLOO on grouped rollouts ``[B * G, T]`` with rewards ``[B * G]``."""
        cfg = self.cfg
        method = cfg.method
        steps = int(total_steps if total_steps is not None else cfg.scheduler.total_steps)
        if params is None:
            params = init_trainable_lm(self.lm_cfg, jax.random.PRNGKey(cfg.seed))
        if ref_params is None:
            ref_params = copy.deepcopy(params)

        ids = jnp.asarray(rollout_ids, dtype=jnp.int32)
        lbl = jnp.asarray(rollout_labels, dtype=jnp.int32)
        msk = jnp.asarray(rollout_mask, dtype=jnp.float32)
        rew = jnp.asarray(rewards, dtype=jnp.float32)

        def _tok_lp(p):
            h = forward_lm(p, ids, self.lm_cfg)
            hw = get_lm_head_weight(p, self.lm_cfg)
            return token_logprobs(h, hw, lbl, chunk_size=cfg.remat.ce_chunk_size)

        old_tok_lp = jax.lax.stop_gradient(_tok_lp(params))
        ref_tok_lp = jax.lax.stop_gradient(_tok_lp(ref_params))
        adv = compute_group_advantages(rew, cfg.group_size, normalize_std=(not cfg.dr_grpo))
        opt_state = self.opt.init(params)

        def _loss_fn(p):
            cur_lp = _tok_lp(p)
            if method == "grpo":
                loss, kl, clip_f = grpo_loss(
                    cur_lp,
                    old_tok_lp,
                    ref_tok_lp,
                    adv,
                    msk,
                    eps_low=cfg.grpo_eps_low,
                    eps_high=cfg.grpo_eps_high,
                    beta_kl=cfg.grpo_beta_kl,
                    dr_grpo=cfg.dr_grpo,
                )
                return loss, {"kl": kl, "clip_frac": clip_f, "mean_reward": jnp.mean(rew)}
            if method == "rloo":
                seq_lp = jnp.sum(cur_lp * msk, axis=-1)
                loss, mean_adv = rloo_loss(seq_lp, rew, cfg.group_size)
                return loss, {"mean_adv": mean_adv, "mean_reward": jnp.mean(rew)}
            raise ValueError(f"Unsupported RL method: {method!r}")

        def _step(p, s):
            (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p)
            new_p, new_s, info = self.opt.update(p, grads, s)
            return new_p, new_s, {"loss": loss, **aux, "grad_norm": info["grad_norm"], "lr": info["lr"]}

        jit_step = jax.jit(_step, donate_argnums=(0, 1))
        return self._run_loop(params, opt_state, jit_step, steps, method)

    def fit_rlvr_online(
        self,
        prompts: Sequence[RLVRExample],
        decode_fn: Callable[[Sequence[int]], str],
        *,
        params: Optional[Any] = None,
        total_steps: Optional[int] = None,
    ) -> PostTrainResult:
        """Online GRPO/RLOO loop: sample group rollouts, score via ``RewardRegistry``, update."""
        cfg = self.cfg
        steps = int(total_steps if total_steps is not None else cfg.scheduler.total_steps)
        if params is None:
            params = init_trainable_lm(self.lm_cfg, jax.random.PRNGKey(cfg.seed))
        ref_params = copy.deepcopy(params)
        opt_state = self.opt.init(params)
        rng = jax.random.PRNGKey(cfg.seed + 99)
        history: List[Dict[str, Any]] = []
        cancelled = False

        def _tok_lp(p, ids_a, lbl_a):
            h = forward_lm(p, ids_a, self.lm_cfg)
            hw = get_lm_head_weight(p, self.lm_cfg)
            return token_logprobs(h, hw, lbl_a, chunk_size=cfg.remat.ce_chunk_size)

        def _rl_loss(p, ids_a, lbl_a, msk_a, rew_a, old_lp, ref_lp):
            cur_lp = _tok_lp(p, ids_a, lbl_a)
            if cfg.method == "grpo":
                adv = compute_group_advantages(rew_a, cfg.group_size, normalize_std=(not cfg.dr_grpo))
                loss, kl, clip_f = grpo_loss(
                    cur_lp,
                    old_lp,
                    ref_lp,
                    adv,
                    msk_a,
                    eps_low=cfg.grpo_eps_low,
                    eps_high=cfg.grpo_eps_high,
                    beta_kl=cfg.grpo_beta_kl,
                    dr_grpo=cfg.dr_grpo,
                )
                return loss, {"kl": kl, "clip_frac": clip_f}
            if cfg.method == "rloo":
                seq_lp = jnp.sum(cur_lp * msk_a, axis=-1)
                loss, mean_adv = rloo_loss(seq_lp, rew_a, cfg.group_size)
                return loss, {"mean_adv": mean_adv}
            raise ValueError(f"Unsupported RL method: {cfg.method!r}")

        @jax.jit
        def _online_step(p, s, r_p, ids_a, lbl_a, msk_a, rew_a):
            old_lp = jax.lax.stop_gradient(_tok_lp(p, ids_a, lbl_a))
            ref_lp = jax.lax.stop_gradient(_tok_lp(r_p, ids_a, lbl_a))
            (loss, aux), grads = jax.value_and_grad(_rl_loss, has_aux=True)(
                p, ids_a, lbl_a, msk_a, rew_a, old_lp, ref_lp
            )
            new_p, new_s, info = self.opt.update(p, grads, s)
            return new_p, new_s, {"loss": loss, **aux, "grad_norm": info["grad_norm"], "lr": info["lr"]}

        for step in range(steps):
            if self.cancel_check is not None and self.cancel_check():
                cancelled = True
                break
            ex = prompts[step % len(prompts)]
            rng, sk = jax.random.split(rng)
            ids_np, lbl_np, msk_np = sample_group_rollouts(
                params,
                ex.prompt_ids,
                self.lm_cfg,
                group_size=cfg.group_size,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                rng=sk,
            )
            p_len = len(ex.prompt_ids)
            rewards = np.asarray(
                [
                    self.registry.score(cfg.verifier_name, decode_fn(ids_np[g, p_len:].tolist()), ex.ground_truth, ex.metadata)
                    for g in range(cfg.group_size)
                ],
                dtype=np.float32,
            )
            params, opt_state, m = _online_step(
                params,
                opt_state,
                ref_params,
                jnp.asarray(ids_np, dtype=jnp.int32),
                jnp.asarray(lbl_np, dtype=jnp.int32),
                jnp.asarray(msk_np, dtype=jnp.float32),
                jnp.asarray(rewards, dtype=jnp.float32),
            )
            rec = {
                "step": step + 1,
                "total_steps": steps,
                "method": cfg.method,
                "loss": float(m["loss"]),
                "mean_reward": float(np.mean(rewards)),
                "grad_norm": float(m["grad_norm"]),
                "lr": float(m["lr"]),
            }
            history.append(rec)
            if self.progress_callback is not None:
                self.progress_callback(rec)

        return PostTrainResult(
            params=params,
            opt_state=opt_state,
            method=cfg.method,
            final_step=history[-1]["step"] if history else 0,
            final_loss=history[-1]["loss"] if history else 0.0,
            history=history,
            cancelled=cancelled,
        )

    # ------------------------------------------------------------------
    # Knowledge Distillation
    # ------------------------------------------------------------------

    def fit_distill(
        self,
        input_ids: np.ndarray,
        labels: np.ndarray,
        *,
        student_params: Optional[Any] = None,
        teacher_params: Optional[Any] = None,
        teacher_logits: Optional[np.ndarray] = None,
        total_steps: Optional[int] = None,
    ) -> PostTrainResult:
        cfg = self.cfg
        steps = int(total_steps if total_steps is not None else cfg.scheduler.total_steps)
        if student_params is None:
            student_params = init_trainable_lm(self.lm_cfg, jax.random.PRNGKey(cfg.seed))
        ids = jnp.asarray(input_ids, dtype=jnp.int32)
        lbl = jnp.asarray(labels, dtype=jnp.int32)

        if teacher_logits is None:
            if teacher_params is None:
                teacher_params = init_trainable_lm(self.lm_cfg, jax.random.PRNGKey(cfg.seed + 505))
            t_h = forward_lm(teacher_params, ids, self.lm_cfg)
            t_logits = jax.lax.stop_gradient(compute_logits(teacher_params, t_h, self.lm_cfg))
        else:
            t_logits = jnp.asarray(teacher_logits, dtype=jnp.float32)

        opt_state = self.opt.init(student_params)

        def _loss_fn(p):
            s_h = forward_lm(p, ids, self.lm_cfg)
            s_logits = compute_logits(p, s_h, self.lm_cfg)
            loss, kd_l, ce_l = distillation_loss(
                s_logits,
                t_logits,
                labels=lbl,
                temperature=cfg.kd_temperature,
                mode=cfg.kd_mode,
                alpha_kd=cfg.kd_alpha,
            )
            return loss, {"kd_loss": kd_l, "ce_loss": ce_l}

        def _step(p, s):
            (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p)
            new_p, new_s, info = self.opt.update(p, grads, s)
            return new_p, new_s, {"loss": loss, **aux, "grad_norm": info["grad_norm"], "lr": info["lr"]}

        jit_step = jax.jit(_step, donate_argnums=(0, 1))
        return self._run_loop(student_params, opt_state, jit_step, steps, "distill")

    # ------------------------------------------------------------------
    # Shared Loop
    # ------------------------------------------------------------------

    def _run_loop(self, params: Any, opt_state: Any, jit_step: Any, steps: int, method: str) -> PostTrainResult:
        history: List[Dict[str, Any]] = []
        cancelled = False
        for step in range(steps):
            if self.cancel_check is not None and self.cancel_check():
                cancelled = True
                break
            t0 = time.perf_counter()
            params, opt_state, m = jit_step(params, opt_state)
            dt = max(time.perf_counter() - t0, 1e-9)
            rec = {"step": step + 1, "total_steps": steps, "method": method, "step_ms": round(dt * 1000.0, 2)}
            for k, v in m.items():
                rec[k] = float(v)
            history.append(rec)
            if self.progress_callback is not None and ((step + 1) % max(1, self.cfg.log_every) == 0 or (step + 1) == steps):
                self.progress_callback(rec)

        return PostTrainResult(
            params=params,
            opt_state=opt_state,
            method=method,
            final_step=history[-1]["step"] if history else 0,
            final_loss=history[-1]["loss"] if history else 0.0,
            history=history,
            cancelled=cancelled,
        )
