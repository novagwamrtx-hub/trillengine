"""Fine-tuning engine: Full SFT, LoRA, rsLoRA, DoRA, LoRA+, QLoRA, and MoE-LoRA."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.training.adapters import (
    adapter_param_count,
    attach_adapters,
    build_adapter_lr_multipliers,
    forward_with_adapters,
    merge_adapters,
    save_adapter_safetensors,
)
from trill.training.checkpoint import CheckpointManager
from trill.training.config import FineTuneConfig
from trill.training.data import PackedBatch, pack_sequences
from trill.training.losses import chunked_linear_cross_entropy, naive_linear_cross_entropy
from trill.training.model import (
    TrainableLMConfig,
    count_params,
    forward_lm,
    get_lm_head_weight,
    init_trainable_lm,
    to_trill_safetensors,
)
from trill.training.optimizers import build_optimizer


@dataclass
class FineTuneResult:
    params: Any                   # Merged params (or full params when method=="full")
    frozen_base: Optional[Any]
    adapters: Optional[Any]
    opt_state: Any
    final_step: int
    total_params: int
    trainable_params: int
    final_loss: float
    final_eval_loss: Optional[float] = None
    final_eval_acc: Optional[float] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    exported_path: Optional[str] = None
    early_stopped: bool = False
    cancelled: bool = False


class FineTuner:
    """Unified SFT & PEFT trainer (Full, LoRA, rsLoRA, DoRA, LoRA+, QLoRA, MoE-LoRA)."""

    def __init__(
        self,
        cfg: FineTuneConfig,
        lm_cfg: Optional[TrainableLMConfig] = None,
        *,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ):
        self.cfg = cfg
        self.lm_cfg = lm_cfg or TrainableLMConfig.from_dict(
            {**cfg.model_cfg, "remat_policy": cfg.remat.policy, "dtype": cfg.dtype}
        )
        self.ckpt_mgr = CheckpointManager(cfg.checkpoint)
        self.progress_callback = progress_callback
        self.cancel_check = cancel_check

    def _compute_ce(self, hidden: jax.Array, head_w: jax.Array, labels: jax.Array, mask: jax.Array) -> Tuple[jax.Array, jax.Array]:
        ce_fn = chunked_linear_cross_entropy if self.cfg.remat.chunked_ce else naive_linear_cross_entropy
        kw: Dict[str, Any] = {
            "label_smoothing": self.cfg.label_smoothing,
            "z_loss_coef": self.cfg.z_loss_coef,
            "mask": mask,
        }
        if self.cfg.remat.chunked_ce:
            kw["chunk_size"] = self.cfg.remat.ce_chunk_size
        total, ce, _ = ce_fn(hidden, head_w, labels, **kw)
        return total, ce

    def _token_accuracy(self, hidden: jax.Array, head_w: jax.Array, labels: jax.Array, mask: jax.Array) -> jax.Array:
        logits = jnp.matmul(hidden.astype(jnp.float32), head_w.astype(jnp.float32).T)
        preds = jnp.argmax(logits, axis=-1)
        valid = ((labels != -100) & (mask > 0.0)).astype(jnp.float32)
        correct = ((preds == labels).astype(jnp.float32) * valid)
        return jnp.sum(correct) / jnp.maximum(jnp.sum(valid), jnp.float32(1.0))

    def _pack_sft(
        self,
        data: Sequence[Sequence[int]] | PackedBatch,
        loss_masks: Optional[Sequence[Sequence[float]]] = None,
    ) -> PackedBatch:
        if isinstance(data, PackedBatch):
            return data
        return pack_sequences(
            data,
            self.cfg.data.seq_len,
            pad_token_id=self.cfg.data.pad_token_id,
            loss_mask_seqs=loss_masks,
        )

    def fit(
        self,
        train_seqs: Sequence[Sequence[int]] | PackedBatch,
        *,
        loss_masks: Optional[Sequence[Sequence[float]]] = None,
        eval_seqs: Optional[Sequence[Sequence[int]] | PackedBatch] = None,
        eval_loss_masks: Optional[Sequence[Sequence[float]]] = None,
        base_params: Optional[Any] = None,
        total_steps: Optional[int] = None,
        export_dir: Optional[str | Path] = None,
    ) -> FineTuneResult:
        cfg = self.cfg
        steps = int(total_steps if total_steps is not None else cfg.scheduler.total_steps)
        bs = cfg.data.batch_size
        is_full = cfg.method == "full"

        packed = self._pack_sft(train_seqs, loss_masks)
        eval_packed = self._pack_sft(eval_seqs, eval_loss_masks) if eval_seqs is not None else None

        if base_params is None:
            base_params = init_trainable_lm(self.lm_cfg, jax.random.PRNGKey(cfg.seed))
        total_p = count_params(base_params)

        if is_full:
            frozen_base = None
            trainable = base_params
            trainable_p = total_p
            lr_mults = None
        else:
            frozen_base, trainable = attach_adapters(
                base_params,
                self.lm_cfg,
                cfg.lora,
                jax.random.PRNGKey(cfg.seed + 1337),
                adapter_dtype=jnp.float32,
            )
            trainable_p = adapter_param_count(trainable)
            lr_mults = (
                build_adapter_lr_multipliers(trainable, cfg.lora)
                if cfg.lora.loraplus_lr_ratio != 1.0
                else None
            )

        opt = build_optimizer(cfg.optimizer, cfg.scheduler, lr_multipliers=lr_mults)
        opt_state = opt.init(trainable)

        def _forward(tr, ids, pos, doc, rng):
            if is_full:
                h = forward_lm(
                    tr,
                    ids,
                    self.lm_cfg,
                    position_ids=pos,
                    doc_ids=doc,
                    neftune_alpha=cfg.data.neftune_alpha,
                    rng=rng,
                )
                hw = get_lm_head_weight(tr, self.lm_cfg)
            else:
                h = forward_with_adapters(
                    frozen_base,
                    tr,
                    ids,
                    self.lm_cfg,
                    cfg.lora,
                    position_ids=pos,
                    doc_ids=doc,
                    neftune_alpha=cfg.data.neftune_alpha,
                    rng=rng,
                )
                hw = get_lm_head_weight(frozen_base, self.lm_cfg)
            return h, hw

        def _loss_fn(tr, ids, lbl, pos, doc, msk, rng):
            h, hw = _forward(tr, ids, pos, doc, rng)
            total, ce = self._compute_ce(h, hw, lbl, msk)
            return total, ce

        def _train_step(tr, st, ids, lbl, pos, doc, msk, rng):
            (loss, ce), grads = jax.value_and_grad(_loss_fn, has_aux=True)(tr, ids, lbl, pos, doc, msk, rng)
            new_tr, new_st, info = opt.update(tr, grads, st)
            return new_tr, new_st, {
                "loss": loss,
                "ce_loss": ce,
                "grad_norm": info["grad_norm"],
                "lr": info["lr"],
                "skipped": info["skipped"],
            }

        jit_step = jax.jit(_train_step, donate_argnums=(0, 1))

        def _eval_step(tr, ids, lbl, pos, doc, msk):
            h, hw = _forward(tr, ids, pos, doc, None)
            loss, _ = self._compute_ce(h, hw, lbl, msk)
            acc = self._token_accuracy(h, hw, lbl, msk)
            return loss, acc

        jit_eval = jax.jit(_eval_step)

        history: List[Dict[str, Any]] = []
        best_eval = float("inf")
        bad_evals = 0
        last_ev_loss: Optional[float] = None
        last_ev_acc: Optional[float] = None
        early_stopped = False
        cancelled = False
        rng_key = jax.random.PRNGKey(cfg.seed + 77)
        n_rows = packed.input_ids.shape[0]

        for step in range(steps):
            if self.cancel_check is not None and self.cancel_check():
                cancelled = True
                break
            rng_key, step_rng = jax.random.split(rng_key)
            idxs = np.asarray([(step * bs + i) % n_rows for i in range(bs)], dtype=np.int32)
            t0 = time.perf_counter()
            trainable, opt_state, m = jit_step(
                trainable,
                opt_state,
                jnp.asarray(packed.input_ids[idxs]),
                jnp.asarray(packed.labels[idxs]),
                jnp.asarray(packed.position_ids[idxs]),
                jnp.asarray(packed.doc_ids[idxs]),
                jnp.asarray(packed.loss_mask[idxs]),
                step_rng,
            )
            dt = max(time.perf_counter() - t0, 1e-9)
            rec: Dict[str, Any] = {
                "step": step + 1,
                "total_steps": steps,
                "method": cfg.method,
                "loss": float(m["loss"]),
                "ce_loss": float(m["ce_loss"]),
                "grad_norm": float(m["grad_norm"]),
                "lr": float(m["lr"]),
                "skipped": bool(m["skipped"]),
                "tok_per_s": round((bs * cfg.data.seq_len) / dt, 2),
            }

            if eval_packed is not None and cfg.eval_every > 0 and ((step + 1) % cfg.eval_every == 0 or (step + 1) == steps):
                ev_l, ev_a = jit_eval(
                    trainable,
                    jnp.asarray(eval_packed.input_ids),
                    jnp.asarray(eval_packed.labels),
                    jnp.asarray(eval_packed.position_ids),
                    jnp.asarray(eval_packed.doc_ids),
                    jnp.asarray(eval_packed.loss_mask),
                )
                last_ev_loss = float(ev_l)
                last_ev_acc = float(ev_a)
                rec["eval_loss"] = last_ev_loss
                rec["eval_acc"] = last_ev_acc
                if last_ev_loss < best_eval - 1e-5:
                    best_eval = last_ev_loss
                    bad_evals = 0
                else:
                    bad_evals += 1
                    if cfg.early_stopping_patience > 0 and bad_evals >= cfg.early_stopping_patience:
                        early_stopped = True

            history.append(rec)
            if self.progress_callback is not None and ((step + 1) % max(1, cfg.log_every) == 0 or (step + 1) == steps):
                self.progress_callback(rec)
            if early_stopped:
                break

        merged_params = trainable if is_full else merge_adapters(frozen_base, trainable, cfg.lora)
        exported_path: Optional[str] = None
        if export_dir is not None:
            exp = Path(export_dir)
            if not is_full and not cfg.merge_on_finish:
                save_adapter_safetensors(exp, trainable, cfg.lora, meta={"final_loss": history[-1]["loss"] if history else 0.0})
            else:
                from safetensors.numpy import save_file

                exp.mkdir(parents=True, exist_ok=True)
                flat = {k: np.asarray(v) for k, v in to_trill_safetensors(merged_params, self.lm_cfg).items()}
                save_file(flat, str(exp / "model.safetensors"))
            exported_path = str(exp)

        return FineTuneResult(
            params=merged_params,
            frozen_base=frozen_base,
            adapters=None if is_full else trainable,
            opt_state=opt_state,
            final_step=history[-1]["step"] if history else 0,
            total_params=total_p,
            trainable_params=trainable_p,
            final_loss=history[-1]["loss"] if history else 0.0,
            final_eval_loss=last_ev_loss,
            final_eval_acc=last_ev_acc,
            history=history,
            exported_path=exported_path,
            early_stopped=early_stopped,
            cancelled=cancelled,
        )
