"""Unified TrainingRunner and thread-safe TrainingJobManager for CLI & server API."""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from trill.training.adapters import load_adapter_safetensors, merge_adapters
from trill.training.config import (
    FineTuneConfig,
    MemoryEstimate,
    PostTrainConfig,
    PretrainConfig,
    TPU_V6E1_USABLE_HBM_GIB,
    estimate_training_memory_gb,
)
from trill.training.data import PreferenceExample, KTOExample
from trill.training.finetune import FineTuneResult, FineTuner
from trill.training.model import (
    TrainableLMConfig,
    from_trill_safetensors,
    to_trill_safetensors,
)
from trill.training.posttrain import PostTrainResult, PostTrainer
from trill.training.pretrain import PretrainResult, PreTrainer


@dataclass
class TrainingJob:
    """Observable training job record returned by ``TrainingJobManager``."""

    job_id: str
    mode: str                 # "pretrain" | "finetune" | "posttrain"
    method: str               # "full" | "lora" | "dpo" | "grpo" | ...
    status: str = "pending"   # "pending" | "running" | "completed" | "failed" | "cancelled"
    step: int = 0
    total_steps: int = 0
    loss: Optional[float] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    error: Optional[str] = None
    output_dir: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrainingRunner:
    """Synchronous high-level facade for all TrillEngine training workflows."""

    def estimate_memory(
        self,
        model_cfg: Any,
        *,
        mode: str = "finetune",
        method: str = "lora",
        batch_size: int = 1,
        seq_len: int = 2048,
        grad_accum: int = 1,
        optimizer: str = "adamw",
        opt_state_bits: int = 32,
        lora_rank: int = 16,
        remat: str = "full",
        chunked_ce: bool = True,
        ce_chunk_size: int = 256,
        hbm_budget_gib: float = TPU_V6E1_USABLE_HBM_GIB,
    ) -> MemoryEstimate:
        return estimate_training_memory_gb(
            model_cfg,
            mode=mode,  # type: ignore[arg-type]
            method=method,
            batch_size=batch_size,
            seq_len=seq_len,
            grad_accum=grad_accum,
            optimizer=optimizer,  # type: ignore[arg-type]
            opt_state_bits=opt_state_bits,  # type: ignore[arg-type]
            lora_rank=lora_rank,
            remat=remat,  # type: ignore[arg-type]
            chunked_ce=chunked_ce,
            ce_chunk_size=ce_chunk_size,
            hbm_budget_gib=hbm_budget_gib,
        )

    def run_pretrain(
        self,
        cfg: PretrainConfig,
        train_seqs: Sequence[Sequence[int]],
        *,
        eval_seqs: Optional[Sequence[Sequence[int]]] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> PretrainResult:
        trainer = PreTrainer(cfg, progress_callback=progress_callback, cancel_check=cancel_check)
        return trainer.fit(train_seqs, eval_seqs=eval_seqs)

    def run_finetune(
        self,
        cfg: FineTuneConfig,
        train_seqs: Sequence[Sequence[int]],
        *,
        loss_masks: Optional[Sequence[Sequence[float]]] = None,
        eval_seqs: Optional[Sequence[Sequence[int]]] = None,
        export_dir: Optional[str | Path] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> FineTuneResult:
        tuner = FineTuner(cfg, progress_callback=progress_callback, cancel_check=cancel_check)
        return tuner.fit(train_seqs, loss_masks=loss_masks, eval_seqs=eval_seqs, export_dir=export_dir)

    def run_posttrain(
        self,
        cfg: PostTrainConfig,
        data: Any,
        *,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> PostTrainResult:
        trainer = PostTrainer(cfg, progress_callback=progress_callback, cancel_check=cancel_check)
        if cfg.method in ("dpo", "cdpo", "simpo", "orpo", "ipo"):
            return trainer.fit_preference(data)
        if cfg.method == "kto":
            return trainer.fit_kto(data)
        if cfg.method in ("grpo", "rloo"):
            ids, lbl, msk, rew = data
            return trainer.fit_rl(ids, lbl, msk, rew)
        if cfg.method == "distill":
            ids, lbl = data
            return trainer.fit_distill(ids, lbl)
        raise ValueError(f"Unsupported post-training method: {cfg.method!r}")

    def merge_adapter(
        self,
        base_path: str | Path,
        adapter_path: str | Path,
        output_path: str | Path,
        model_cfg: Optional[TrainableLMConfig] = None,
    ) -> Path:
        """Load base SafeTensors + PEFT adapter, merge exactly, and save merged SafeTensors."""
        from safetensors.numpy import load_file, save_file

        base_dir = Path(base_path)
        base_file = base_dir / "model.safetensors" if base_dir.is_dir() else base_dir
        raw_base = load_file(str(base_file))
        if model_cfg is None:
            cfg_file = (base_dir if base_dir.is_dir() else base_dir.parent) / "config.json"
            if cfg_file.exists():
                model_cfg = TrainableLMConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))
            else:
                raise ValueError("model_cfg must be provided if config.json is absent alongside base checkpoint")
        base_params = from_trill_safetensors(raw_base, model_cfg)
        adapters, lora_cfg, _ = load_adapter_safetensors(adapter_path)
        merged = merge_adapters(base_params, adapters, lora_cfg)
        out = Path(output_path)
        out.mkdir(parents=True, exist_ok=True)
        flat = {k: np.asarray(v) for k, v in to_trill_safetensors(merged, model_cfg).items()}
        save_file(flat, str(out / "model.safetensors"))
        (out / "config.json").write_text(json.dumps(model_cfg.to_dict(), indent=2), encoding="utf-8")
        return out


class TrainingJobManager:
    """Thread-safe background training job manager with JSONL telemetry & cancel hooks."""

    def __init__(self, telemetry_dir: Optional[str | Path] = None):
        self.runner = TrainingRunner()
        self.telemetry_dir = Path(telemetry_dir) if telemetry_dir else None
        if self.telemetry_dir:
            self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: Dict[str, TrainingJob] = {}
        self._metrics: Dict[str, List[Dict[str, Any]]] = {}
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._threads: Dict[str, threading.Thread] = {}

    def _record_metric(self, job_id: str, rec: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.step = int(rec.get("step", job.step))
                job.total_steps = int(rec.get("total_steps", job.total_steps))
                if "loss" in rec:
                    job.loss = float(rec["loss"])
                job.metrics = dict(rec)
                job.updated_at = time.time()
            self._metrics.setdefault(job_id, []).append(dict(rec))
        if self.telemetry_dir:
            path = self.telemetry_dir / f"{job_id}.jsonl"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    def _synthetic_seqs(self, vocab: int, seq_len: int, n: int = 8) -> List[List[int]]:
        rng = np.random.default_rng(42)
        return rng.integers(1, max(3, vocab), size=(n, seq_len), dtype=np.int32).tolist()

    def submit_job(
        self,
        mode: str,
        config: Dict[str, Any],
        *,
        job_id: Optional[str] = None,
        data: Any = None,
    ) -> TrainingJob:
        """Queue and start a training job in a background thread."""
        jid = job_id or f"trill-{mode}-{uuid.uuid4().hex[:8]}"
        method = str(config.get("method", "full" if mode == "pretrain" else "lora"))
        sched = config.get("scheduler", {})
        total_steps = int(sched.get("total_steps", 10))
        out_dir = config.get("checkpoint", {}).get("output_dir")

        job = TrainingJob(
            job_id=jid,
            mode=mode,
            method=method,
            status="pending",
            total_steps=total_steps,
            output_dir=out_dir,
            config=dict(config),
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[jid] = job
            self._metrics[jid] = []
            self._cancel_flags[jid] = cancel_ev

        initial_data = data

        def _worker() -> None:
            local_data = initial_data
            with self._lock:
                job.status = "running"
                job.updated_at = time.time()
            cb = lambda rec: self._record_metric(jid, rec)  # noqa: E731
            cc = cancel_ev.is_set
            try:
                if mode == "pretrain":
                    pc = PretrainConfig.from_dict(config)
                    vocab = int(pc.model_cfg.get("vocab_size", 64))
                    seqs = local_data if local_data is not None else self._synthetic_seqs(vocab, pc.data.seq_len)
                    res = self.runner.run_pretrain(pc, seqs, progress_callback=cb, cancel_check=cc)
                    was_cancelled = res.cancelled
                elif mode in ("finetune", "sft", "lora"):
                    fc = FineTuneConfig.from_dict(config)
                    vocab = int(fc.model_cfg.get("vocab_size", 64))
                    seqs = local_data if local_data is not None else self._synthetic_seqs(vocab, fc.data.seq_len)
                    res = self.runner.run_finetune(fc, seqs, progress_callback=cb, cancel_check=cc)
                    was_cancelled = res.cancelled
                elif mode == "posttrain":
                    ptc = PostTrainConfig.from_dict(config)
                    vocab = int(ptc.model_cfg.get("vocab_size", 64))
                    if local_data is None:
                        if ptc.method in ("dpo", "cdpo", "simpo", "orpo", "ipo"):
                            local_data = [
                                PreferenceExample([1, 2, 3], [4, 5, 6], [7, 8, 9])
                                for _ in range(4)
                            ]
                        elif ptc.method == "kto":
                            local_data = [KTOExample([1, 2], [3, 4], i % 2 == 0) for i in range(4)]
                        elif ptc.method in ("grpo", "rloo"):
                            rng = np.random.default_rng(0)
                            g = ptc.group_size
                            t = min(ptc.data.seq_len, 16)
                            ids = rng.integers(1, max(3, vocab), size=(g, t), dtype=np.int32)
                            lbl = np.roll(ids, -1, axis=1)
                            lbl[:, -1] = -100
                            msk = np.ones((g, t), dtype=np.float32)
                            msk[:, -1] = 0.0
                            rew = np.linspace(0.0, 1.0, g, dtype=np.float32)
                            local_data = (ids, lbl, msk, rew)
                        else:
                            rng = np.random.default_rng(0)
                            ids = rng.integers(1, max(3, vocab), size=(2, min(ptc.data.seq_len, 16)), dtype=np.int32)
                            lbl = np.roll(ids, -1, axis=1)
                            lbl[:, -1] = -100
                            local_data = (ids, lbl)
                    res = self.runner.run_posttrain(ptc, local_data, progress_callback=cb, cancel_check=cc)
                    was_cancelled = res.cancelled
                else:
                    raise ValueError(f"Unknown training mode: {mode!r}")

                with self._lock:
                    job.status = "cancelled" if was_cancelled else "completed"
                    job.updated_at = time.time()
            except Exception as exc:
                with self._lock:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.updated_at = time.time()

        t = threading.Thread(target=_worker, name=f"trill-train-{jid}", daemon=True)
        with self._lock:
            self._threads[jid] = t
        t.start()
        return job

    def list_jobs(self) -> List[TrainingJob]:
        with self._lock:
            return list(self._jobs.values())

    def get_job(self, job_id: str) -> Optional[TrainingJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            job = self._jobs.get(job_id)
            if ev is None or job is None:
                return False
            if job.status in ("completed", "failed", "cancelled"):
                return False
            ev.set()
            return True

    def get_metrics(self, job_id: str, *, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            rows = list(self._metrics.get(job_id, []))
        return rows[-limit:] if limit > 0 else rows

    def wait_for_job(self, job_id: str, timeout: float = 30.0) -> Optional[TrainingJob]:
        with self._lock:
            t = self._threads.get(job_id)
        if t is not None:
            t.join(timeout=timeout)
        return self.get_job(job_id)
