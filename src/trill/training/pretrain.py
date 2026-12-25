"""Pre-training engine for TrillEngine (TPU v6e-1 & CPU JAX compatible).

Features:
  - ``donate_argnums=(0, 1)`` JIT train step to halve peak HBM
  - Microbatch gradient accumulation (host/device loop with exact scaling)
  - Packed multi-document causal attention with reset RoPE ``position_ids``
  - Chunked linear cross-entropy + Z-loss + label smoothing
  - Auxiliary-loss-free MoE load-balancing bias updates (outside grad graph)
  - Multi-Token Prediction (MTP) auxiliary loss
  - Eval perplexity, tokens/s, MFU estimate, LossSpikeGuard, resumable checkpoints
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.training.checkpoint import CheckpointManager
from trill.training.config import PretrainConfig, TPU_V6E1_BF16_TFLOPS
from trill.training.data import PackedBatch, pack_sequences
from trill.training.losses import (
    chunked_linear_cross_entropy,
    mtp_auxiliary_loss,
    naive_linear_cross_entropy,
)
from trill.training.model import (
    TrainableLMConfig,
    count_params,
    forward_lm,
    get_lm_head_weight,
    init_expert_bias,
    init_trainable_lm,
    update_expert_bias,
)
from trill.training.optimizers import LossSpikeGuard, build_optimizer


@dataclass
class PretrainResult:
    params: Any
    opt_state: Any
    expert_bias: Any
    final_step: int
    history: List[Dict[str, Any]] = field(default_factory=list)
    final_loss: float = 0.0
    final_eval_ppl: Optional[float] = None
    best_loss: float = float("inf")
    skipped_steps: int = 0
    cancelled: bool = False


class PreTrainer:
    """High-efficiency pure-JAX pre-training engine tailored for TPU v6e-1."""

    def __init__(
        self,
        cfg: PretrainConfig,
        lm_cfg: Optional[TrainableLMConfig] = None,
        *,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ):
        self.cfg = cfg
        self.lm_cfg = lm_cfg or TrainableLMConfig.from_dict(
            {**cfg.model_cfg, "remat_policy": cfg.remat.policy, "dtype": cfg.dtype}
        )
        self.opt = build_optimizer(cfg.optimizer, cfg.scheduler)
        self.ckpt_mgr = CheckpointManager(cfg.checkpoint)
        self.progress_callback = progress_callback
        self.cancel_check = cancel_check
        self.spike_guard = LossSpikeGuard(
            spike_factor=cfg.optimizer.loss_spike_factor,
            warmup_steps=cfg.optimizer.loss_spike_warmup,
        )
        self._param_count: int = 0
        self._build_step_fns()

    def _compute_loss(
        self,
        params: Any,
        input_ids: jax.Array,
        labels: jax.Array,
        position_ids: jax.Array,
        doc_ids: jax.Array,
        loss_mask: jax.Array,
        expert_bias: Optional[List[jax.Array]],
    ) -> Tuple[jax.Array, Dict[str, Any]]:
        hidden, aux = forward_lm(
            params,
            input_ids,
            self.lm_cfg,
            position_ids=position_ids,
            doc_ids=doc_ids,
            expert_bias=expert_bias,
            return_aux=True,
        )
        head_w = get_lm_head_weight(params, self.lm_cfg)
        ce_fn = chunked_linear_cross_entropy if self.cfg.remat.chunked_ce else naive_linear_cross_entropy
        kwargs: Dict[str, Any] = {
            "label_smoothing": self.cfg.label_smoothing,
            "z_loss_coef": self.cfg.z_loss_coef,
            "mask": loss_mask,
        }
        if self.cfg.remat.chunked_ce:
            kwargs["chunk_size"] = self.cfg.remat.ce_chunk_size
        lm_loss, ce_loss, z_loss = ce_fn(hidden, head_w, labels, **kwargs)

        mtp_loss = jnp.float32(0.0)
        if self.lm_cfg.num_mtp_heads > 0 and self.cfg.mtp_loss_coef > 0.0:
            mtp_loss = mtp_auxiliary_loss(
                aux["mtp_hiddens"],
                head_w,
                labels,
                chunk_size=self.cfg.remat.ce_chunk_size,
                coef=self.cfg.mtp_loss_coef,
            )

        moe_loss = jnp.float32(0.0)
        if self.lm_cfg.use_moe and not self.lm_cfg.moe_use_aux_free_balancing:
            moe_loss = jnp.float32(self.cfg.moe_aux_loss_coef) * aux["moe_aux_loss"]

        total = lm_loss + mtp_loss + moe_loss
        return total, {
            "ce_loss": ce_loss,
            "z_loss": z_loss,
            "mtp_loss": mtp_loss,
            "moe_aux_loss": aux["moe_aux_loss"],
            "expert_counts": aux["expert_counts"],
        }

    def _build_step_fns(self) -> None:
        ga = self.cfg.optimizer.grad_accum_steps

        def _grad_fn(params, input_ids, labels, position_ids, doc_ids, loss_mask, expert_bias):
            return jax.value_and_grad(self._compute_loss, has_aux=True)(
                params, input_ids, labels, position_ids, doc_ids, loss_mask, expert_bias
            )

        if ga == 1:
            def _train_step(params, opt_state, input_ids, labels, position_ids, doc_ids, loss_mask, expert_bias):
                (loss, aux), grads = _grad_fn(
                    params, input_ids, labels, position_ids, doc_ids, loss_mask, expert_bias
                )
                new_p, new_s, info = self.opt.update(params, grads, opt_state)
                new_bias = expert_bias
                if self.lm_cfg.use_moe and self.lm_cfg.moe_use_aux_free_balancing and expert_bias is not None:
                    new_bias = update_expert_bias(
                        expert_bias, aux["expert_counts"], rate=self.lm_cfg.moe_bias_update_rate
                    )
                metrics = {
                    "loss": loss,
                    "ce_loss": aux["ce_loss"],
                    "z_loss": aux["z_loss"],
                    "mtp_loss": aux["mtp_loss"],
                    "moe_aux_loss": aux["moe_aux_loss"],
                    "grad_norm": info["grad_norm"],
                    "lr": info["lr"],
                    "skipped": info["skipped"],
                }
                return new_p, new_s, new_bias, metrics

            self._jit_step = jax.jit(_train_step, donate_argnums=(0, 1))
        else:
            def _train_step_ga(params, opt_state, input_ids, labels, position_ids, doc_ids, loss_mask, expert_bias):
                # Inputs have leading axis [ga, B, T]
                def _acc_body(carry, mb):
                    grad_acc, loss_acc, ce_acc, z_acc, mtp_acc, moe_acc, cnt_acc = carry
                    mb_ids, mb_lbl, mb_pos, mb_doc, mb_msk = mb
                    (loss, aux), g = _grad_fn(params, mb_ids, mb_lbl, mb_pos, mb_doc, mb_msk, expert_bias)
                    grad_acc = jax.tree_util.tree_map(lambda a, b: a + b, grad_acc, g)
                    if cnt_acc is not None:
                        cnt_acc = [c1 + c2 for c1, c2 in zip(cnt_acc, aux["expert_counts"])]
                    return (
                        grad_acc,
                        loss_acc + loss,
                        ce_acc + aux["ce_loss"],
                        z_acc + aux["z_loss"],
                        mtp_acc + aux["mtp_loss"],
                        moe_acc + aux["moe_aux_loss"],
                        cnt_acc,
                    ), None

                zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
                init_cnt = [jnp.zeros((self.lm_cfg.num_experts,), jnp.float32) for _ in range(self.lm_cfg.num_hidden_layers)] if self.lm_cfg.use_moe else None
                (g_sum, l_sum, ce_sum, z_sum, mtp_sum, moe_sum, c_sum), _ = jax.lax.scan(
                    _acc_body,
                    (zero_grads, jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), init_cnt),
                    (input_ids, labels, position_ids, doc_ids, loss_mask),
                )
                inv = jnp.float32(1.0 / float(ga))
                avg_grads = jax.tree_util.tree_map(lambda g: g * inv, g_sum)
                new_p, new_s, info = self.opt.update(params, avg_grads, opt_state)
                new_bias = expert_bias
                if self.lm_cfg.use_moe and self.lm_cfg.moe_use_aux_free_balancing and expert_bias is not None and c_sum is not None:
                    new_bias = update_expert_bias(expert_bias, c_sum, rate=self.lm_cfg.moe_bias_update_rate)
                metrics = {
                    "loss": l_sum * inv,
                    "ce_loss": ce_sum * inv,
                    "z_loss": z_sum * inv,
                    "mtp_loss": mtp_sum * inv,
                    "moe_aux_loss": moe_sum * inv,
                    "grad_norm": info["grad_norm"],
                    "lr": info["lr"],
                    "skipped": info["skipped"],
                }
                return new_p, new_s, new_bias, metrics

            self._jit_step = jax.jit(_train_step_ga, donate_argnums=(0, 1))

        def _eval_step(params, input_ids, labels, position_ids, doc_ids, loss_mask, expert_bias):
            loss, aux = self._compute_loss(params, input_ids, labels, position_ids, doc_ids, loss_mask, expert_bias)
            return loss, aux["ce_loss"]

        self._jit_eval = jax.jit(_eval_step)

    def _estimate_mfu(self, tokens_per_sec: float) -> float:
        if self._param_count <= 0 or tokens_per_sec <= 0:
            return 0.0
        # Standard 6*N*T training FLOPs approximation
        flops = 6.0 * float(self._param_count) * tokens_per_sec
        return flops / (TPU_V6E1_BF16_TFLOPS * 1e12)

    def _slice_batch(self, packed: PackedBatch, step: int, ga: int, bs: int) -> Tuple[jax.Array, ...]:
        n = packed.input_ids.shape[0]
        total_rows = ga * bs
        idxs = np.asarray([(step * total_rows + i) % n for i in range(total_rows)], dtype=np.int32)
        if ga == 1:
            return (
                jnp.asarray(packed.input_ids[idxs]),
                jnp.asarray(packed.labels[idxs]),
                jnp.asarray(packed.position_ids[idxs]),
                jnp.asarray(packed.doc_ids[idxs]),
                jnp.asarray(packed.loss_mask[idxs]),
            )
        return (
            jnp.asarray(packed.input_ids[idxs].reshape(ga, bs, -1)),
            jnp.asarray(packed.labels[idxs].reshape(ga, bs, -1)),
            jnp.asarray(packed.position_ids[idxs].reshape(ga, bs, -1)),
            jnp.asarray(packed.doc_ids[idxs].reshape(ga, bs, -1)),
            jnp.asarray(packed.loss_mask[idxs].reshape(ga, bs, -1)),
        )

    def evaluate(
        self,
        params: Any,
        eval_packed: PackedBatch,
        expert_bias: Optional[List[jax.Array]] = None,
    ) -> Tuple[float, float]:
        loss, ce = self._jit_eval(
            params,
            jnp.asarray(eval_packed.input_ids),
            jnp.asarray(eval_packed.labels),
            jnp.asarray(eval_packed.position_ids),
            jnp.asarray(eval_packed.doc_ids),
            jnp.asarray(eval_packed.loss_mask),
            expert_bias,
        )
        ce_f = float(ce)
        ppl = math.exp(min(ce_f, 20.0))
        return float(loss), ppl

    def fit(
        self,
        train_seqs: Sequence[Sequence[int]] | PackedBatch,
        *,
        eval_seqs: Optional[Sequence[Sequence[int]] | PackedBatch] = None,
        params: Optional[Any] = None,
        total_steps: Optional[int] = None,
    ) -> PretrainResult:
        """Run full pre-training loop with packing, checkpointing, and telemetry."""
        cfg = self.cfg
        steps = int(total_steps if total_steps is not None else cfg.scheduler.total_steps)
        ga = cfg.optimizer.grad_accum_steps
        bs = cfg.data.batch_size

        packed = (
            train_seqs
            if isinstance(train_seqs, PackedBatch)
            else pack_sequences(train_seqs, cfg.data.seq_len, pad_token_id=cfg.data.pad_token_id)
        )
        eval_packed = None
        if eval_seqs is not None:
            eval_packed = (
                eval_seqs
                if isinstance(eval_seqs, PackedBatch)
                else pack_sequences(eval_seqs, cfg.data.seq_len, pad_token_id=cfg.data.pad_token_id)
            )

        if params is None:
            params = init_trainable_lm(self.lm_cfg, jax.random.PRNGKey(cfg.seed))
        self._param_count = count_params(params)
        opt_state = self.opt.init(params)
        expert_bias = init_expert_bias(self.lm_cfg)
        start_step = 0

        if cfg.checkpoint.resume_from:
            restored = self.ckpt_mgr.load(
                cfg.checkpoint.resume_from,
                params,
                opt_state_template=opt_state,
                expert_bias_template=expert_bias,
            )
            params = restored["params"]
            if restored["opt_state"] is not None:
                opt_state = restored["opt_state"]
            if restored["expert_bias"] is not None:
                expert_bias = restored["expert_bias"]
            start_step = int(restored["step"])

        history: List[Dict[str, Any]] = []
        best_loss = float("inf")
        last_ppl: Optional[float] = None
        cancelled = False

        for step in range(start_step, steps):
            if self.cancel_check is not None and self.cancel_check():
                cancelled = True
                break

            t0 = time.perf_counter()
            mb = self._slice_batch(packed, step, ga, bs)
            params, opt_state, expert_bias, m = self._jit_step(params, opt_state, *mb, expert_bias)
            loss_val = float(m["loss"])
            dt = max(time.perf_counter() - t0, 1e-9)
            toks = ga * bs * cfg.data.seq_len
            tps = toks / dt

            is_spike = self.spike_guard.check(loss_val)
            best_loss = min(best_loss, loss_val) if math.isfinite(loss_val) else best_loss

            rec: Dict[str, Any] = {
                "step": step + 1,
                "total_steps": steps,
                "loss": loss_val,
                "ce_loss": float(m["ce_loss"]),
                "z_loss": float(m["z_loss"]),
                "mtp_loss": float(m["mtp_loss"]),
                "moe_aux_loss": float(m["moe_aux_loss"]),
                "grad_norm": float(m["grad_norm"]),
                "lr": float(m["lr"]),
                "skipped": bool(m["skipped"]),
                "spike": bool(is_spike),
                "tok_per_s": round(tps, 2),
                "mfu": round(self._estimate_mfu(tps), 5),
            }

            if eval_packed is not None and cfg.eval_every > 0 and ((step + 1) % cfg.eval_every == 0 or (step + 1) == steps):
                ev_loss, ev_ppl = self.evaluate(params, eval_packed, expert_bias)
                last_ppl = ev_ppl
                rec["eval_loss"] = ev_loss
                rec["eval_ppl"] = ev_ppl

            history.append(rec)
            if self.progress_callback is not None and ((step + 1) % max(1, cfg.log_every) == 0 or (step + 1) == steps):
                self.progress_callback(rec)

            if cfg.checkpoint.save_every > 0 and ((step + 1) % cfg.checkpoint.save_every == 0):
                self.ckpt_mgr.save(
                    step + 1,
                    params,
                    opt_state=opt_state,
                    expert_bias=expert_bias,
                    metrics=rec,
                    extra_meta={"model_cfg": self.lm_cfg.to_dict()},
                )

        final_step = history[-1]["step"] if history else start_step
        return PretrainResult(
            params=params,
            opt_state=opt_state,
            expert_bias=expert_bias,
            final_step=final_step,
            history=history,
            final_loss=history[-1]["loss"] if history else 0.0,
            final_eval_ppl=last_ppl,
            best_loss=best_loss,
            skipped_steps=int(opt_state.skipped_steps),
            cancelled=cancelled,
        )
