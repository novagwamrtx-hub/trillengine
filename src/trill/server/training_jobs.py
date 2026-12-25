"""Thread-safe Training Job Control Plane for the TrillEngine FastAPI server.

Provides job lifecycle management (submit, list, inspect, cancel, metrics history)
backed by ``trill.training`` when available, with a graceful built-in manager
contract so the REST API and dashboard always remain responsive and testable.
"""
from __future__ import annotations

import importlib
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional

SUPPORTED_TRAINING_TASKS: tuple[str, ...] = (
    "pretrain",
    "sft",
    "lora",
    "rslora",
    "dora",
    "qlora",
    "moe_lora",
    "dpo",
    "cdpo",
    "simpo",
    "orpo",
    "ipo",
    "kto",
    "grpo",
    "rloo",
    "distill",
)


def _task_to_manager_mode(task: str) -> str:
    """Map CLI/API task names to ``trill.training.TrainingJobManager`` canonical modes."""
    if task == "pretrain":
        return "pretrain"
    if task in ("sft", "lora", "rslora", "dora", "qlora", "moe_lora"):
        return "finetune"
    if task in ("dpo", "cdpo", "simpo", "orpo", "ipo", "kto", "grpo", "rloo", "distill"):
        return "posttrain"
    raise ValueError(f"Unsupported training task: {task!r}")


def _extract_result_dict(res: Any) -> Dict[str, Any]:
    if res is None:
        return {}
    if isinstance(res, dict):
        return dict(res)
    out: Dict[str, Any] = {}
    for attr in ("exported_path", "output_dir", "checkpoint_dir"):
        val = getattr(res, attr, None)
        if val is not None:
            out["output_dir"] = str(val)
            break
    for attr in ("cancelled", "final_loss", "final_step"):
        if hasattr(res, attr):
            out[attr] = getattr(res, attr)
    return out


@dataclass
class TrainingJobRecord:
    """Mutable status + telemetry record for one submitted training job."""

    job_id: str
    task: str
    config: Dict[str, Any]
    status: str = "queued"  # queued | running | completed | cancelled | failed
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    current_step: int = 0
    total_steps: int = 0
    latest_loss: Optional[float] = None
    latest_lr: Optional[float] = None
    latest_metrics: Dict[str, Any] = field(default_factory=dict)
    output_dir: Optional[str] = None
    error: Optional[str] = None
    cancel_requested: bool = False
    _metrics_history: Deque[Dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=1000), repr=False
    )
    _cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def record_metric(self, entry: Dict[str, Any]) -> None:
        item = dict(entry)
        item.setdefault("timestamp", time.time())
        if "step" in item:
            try:
                self.current_step = int(item["step"])
            except Exception:
                pass
        if "loss" in item and item["loss"] is not None:
            try:
                self.latest_loss = float(item["loss"])
            except Exception:
                pass
        if "lr" in item and item["lr"] is not None:
            try:
                self.latest_lr = float(item["lr"])
            except Exception:
                pass
        self.latest_metrics = item
        self._metrics_history.append(item)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "task": self.task,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "latest_loss": self.latest_loss,
            "latest_lr": self.latest_lr,
            "latest_metrics": dict(self.latest_metrics),
            "output_dir": self.output_dir,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "config": dict(self.config),
        }

    def metrics_list(self, *, since_step: int = 0) -> List[Dict[str, Any]]:
        if since_step <= 0:
            return list(self._metrics_history)
        return [m for m in self._metrics_history if int(m.get("step", 0)) >= since_step]


def _resolve_training_backend() -> Optional[Any]:
    """Lazily resolve ``trill.training`` if installed in the current workspace."""
    try:
        return importlib.import_module("trill.training")
    except Exception:
        return None


class TrainingControlPlane:
    """Thread-safe controller for background training jobs behind `/v1/training/jobs`."""

    def __init__(
        self,
        *,
        executor_fn: Optional[Callable[[TrainingJobRecord, Callable[[Dict[str, Any]], None]], Dict[str, Any]]] = None,
        max_jobs: int = 256,
    ) -> None:
        self._lock = threading.RLock()
        self._jobs: Dict[str, TrainingJobRecord] = {}
        self._order: List[str] = []
        self._threads: Dict[str, threading.Thread] = {}
        self._executor_fn = executor_fn
        self._max_jobs = max(1, int(max_jobs))
        self._external_manager: Optional[Any] = None

    def attach_manager(self, manager: Any) -> None:
        """Attach an explicit ``trill.training.TrainingJobManager`` instance."""
        with self._lock:
            self._external_manager = manager

    def _evict_if_full(self) -> None:
        while len(self._order) >= self._max_jobs:
            # Prefer evicting oldest terminal job
            evict_id = next(
                (
                    jid
                    for jid in self._order
                    if self._jobs[jid].status in ("completed", "cancelled", "failed")
                ),
                None,
            )
            if evict_id is None:
                break
            self._order.remove(evict_id)
            self._jobs.pop(evict_id, None)
            self._threads.pop(evict_id, None)

    def submit_job(
        self,
        task: str,
        config: Dict[str, Any],
        *,
        job_id: Optional[str] = None,
        run_async: bool = True,
    ) -> TrainingJobRecord:
        norm_task = str(task).strip().lower()
        if norm_task not in SUPPORTED_TRAINING_TASKS:
            raise ValueError(
                f"Unsupported training task {task!r}. Expected one of {SUPPORTED_TRAINING_TASKS}."
            )
        jid = job_id or f"train_{uuid.uuid4().hex[:12]}"
        total_steps = int(config.get("total_steps", config.get("max_steps", 0)) or 0)
        rec = TrainingJobRecord(
            job_id=jid,
            task=norm_task,
            config=dict(config),
            total_steps=total_steps,
            output_dir=str(config["output_dir"]) if config.get("output_dir") else None,
        )
        with self._lock:
            if jid in self._jobs:
                raise ValueError(f"Training job {jid!r} already exists")
            self._evict_if_full()
            self._jobs[jid] = rec
            self._order.append(jid)

        if run_async:
            th = threading.Thread(
                target=self._run_job_thread,
                args=(rec,),
                daemon=True,
                name=f"trill-train-{jid}",
            )
            with self._lock:
                self._threads[jid] = th
            th.start()
        else:
            self._run_job_thread(rec)
        return rec

    def _run_job_thread(self, rec: TrainingJobRecord) -> None:
        with self._lock:
            if rec.cancel_requested or rec._cancel_event.is_set():
                rec.status = "cancelled"
                rec.finished_at = time.time()
                return
            rec.status = "running"
            rec.started_at = time.time()

        def _on_metric(entry: Dict[str, Any]) -> None:
            with self._lock:
                rec.record_metric(entry)

        try:
            if self._executor_fn is not None:
                result = self._executor_fn(rec, _on_metric)
            else:
                result = self._dispatch_to_trill_training(rec, _on_metric)

            with self._lock:
                if rec.cancel_requested or rec._cancel_event.is_set():
                    rec.status = "cancelled"
                else:
                    rec.status = "completed"
                    if isinstance(result, dict) and result.get("output_dir"):
                        rec.output_dir = str(result["output_dir"])
                rec.finished_at = time.time()
        except Exception as exc:
            with self._lock:
                if rec.cancel_requested or rec._cancel_event.is_set():
                    rec.status = "cancelled"
                else:
                    rec.status = "failed"
                    rec.error = str(exc)
                rec.finished_at = time.time()

    def _dispatch_to_trill_training(
        self,
        rec: TrainingJobRecord,
        on_metric: Callable[[Dict[str, Any]], None],
    ) -> Dict[str, Any]:
        mgr = self._external_manager
        mod = _resolve_training_backend()
        if mgr is not None and hasattr(mgr, "submit_job"):
            # Delegate synchronously to trill.training.TrainingJobManager
            import json as _json

            mode = _task_to_manager_mode(rec.task)
            cfg_for_mgr = dict(rec.config)
            if "method" not in cfg_for_mgr:
                # TrainingJobManager expects "full" for sft/pretrain, else adapter/posttrain method
                cfg_for_mgr["method"] = "full" if rec.task in ("pretrain", "sft") else rec.task
            ext_data = cfg_for_mgr.pop("train_seqs", None)
            if ext_data is None and not isinstance(cfg_for_mgr.get("data"), dict):
                ext_data = cfg_for_mgr.pop("data", None)
            submit_kwargs: Dict[str, Any] = {"job_id": rec.job_id}
            if ext_data is not None:
                submit_kwargs["data"] = ext_data
            ext_job = mgr.submit_job(mode, cfg_for_mgr, **submit_kwargs)
            seen_metrics: set[str] = set()

            def _drain_metrics() -> None:
                if not hasattr(mgr, "get_metrics"):
                    return
                batch = list(mgr.get_metrics(ext_job.job_id, limit=200) or [])
                # Normalize order (handles either oldest-first or newest-first managers)
                batch.sort(
                    key=lambda item: (
                        int(item.get("step", 0) or 0),
                        float(item.get("timestamp", 0.0) or 0.0),
                    )
                )
                for m in batch:
                    try:
                        sig = _json.dumps(m, sort_keys=True, default=str)
                    except Exception:
                        sig = repr(m)
                    if sig not in seen_metrics:
                        seen_metrics.add(sig)
                        on_metric(m)

            while True:
                if rec._cancel_event.is_set():
                    if hasattr(mgr, "cancel_job"):
                        mgr.cancel_job(ext_job.job_id)
                    _drain_metrics()
                    return {"status": "cancelled"}
                cur = mgr.get_job(ext_job.job_id)
                if cur is None:
                    break
                _drain_metrics()
                if cur.status in ("completed", "failed", "cancelled"):
                    if cur.status == "failed":
                        raise RuntimeError(cur.error or "Training job failed")
                    return {"output_dir": cur.output_dir, "status": cur.status}
                time.sleep(0.05)
            return {}
        if mod is not None:
            runner_cls = getattr(mod, "TrainingRunner", None)
            if runner_cls is not None:
                runner = runner_cls()
                cfg_dict = dict(rec.config)
                raw_data = cfg_dict.pop("train_seqs", None)
                if raw_data is None and not isinstance(cfg_dict.get("data"), dict):
                    raw_data = cfg_dict.pop("data", None)
                cfg_dict.setdefault("method", "full" if rec.task in ("pretrain", "sft") else rec.task)
                mode = _task_to_manager_mode(rec.task)
                if mode == "pretrain" and hasattr(runner, "run_pretrain"):
                    if raw_data is None:
                        raise ValueError("Pretraining job requires 'train_seqs' or 'data' in config.")
                    cfg_cls = getattr(mod, "PretrainConfig", None)
                    cfg_obj = cfg_cls.from_dict(cfg_dict) if (cfg_cls and hasattr(cfg_cls, "from_dict")) else cfg_dict
                    res = runner.run_pretrain(
                        cfg_obj, raw_data, progress_callback=on_metric, cancel_check=rec._cancel_event.is_set
                    )
                    return _extract_result_dict(res)
                if mode == "finetune" and hasattr(runner, "run_finetune"):
                    if raw_data is None:
                        raise ValueError("Finetuning job requires 'train_seqs' or 'data' in config.")
                    cfg_cls = getattr(mod, "FineTuneConfig", None)
                    cfg_obj = cfg_cls.from_dict(cfg_dict) if (cfg_cls and hasattr(cfg_cls, "from_dict")) else cfg_dict
                    res = runner.run_finetune(
                        cfg_obj, raw_data, progress_callback=on_metric, cancel_check=rec._cancel_event.is_set
                    )
                    return _extract_result_dict(res)
                if mode == "posttrain" and hasattr(runner, "run_posttrain"):
                    if raw_data is None:
                        raise ValueError("Post-training job requires 'data' in config.")
                    cfg_cls = getattr(mod, "PostTrainConfig", None)
                    cfg_obj = cfg_cls.from_dict(cfg_dict) if (cfg_cls and hasattr(cfg_cls, "from_dict")) else cfg_dict
                    res = runner.run_posttrain(
                        cfg_obj, raw_data, progress_callback=on_metric, cancel_check=rec._cancel_event.is_set
                    )
                    return _extract_result_dict(res)
            fn = getattr(mod, f"run_{rec.task}", None)
            if callable(fn):
                return _extract_result_dict(fn(rec.config))
        raise RuntimeError(
            "trill.training backend is not installed or exposes no runnable entry point yet."
        )

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict() for jid in reversed(self._order) if jid in self._jobs]

    def get_job(self, job_id: str) -> Optional[TrainingJobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            rec.cancel_requested = True
            rec._cancel_event.set()
            if rec.status == "queued":
                rec.status = "cancelled"
                rec.finished_at = time.time()
            return rec.to_dict()

    def get_metrics(self, job_id: str, *, since_step: int = 0) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            return {
                "job_id": rec.job_id,
                "task": rec.task,
                "status": rec.status,
                "current_step": rec.current_step,
                "total_steps": rec.total_steps,
                "latest_loss": rec.latest_loss,
                "latest_lr": rec.latest_lr,
                "metrics": rec.metrics_list(since_step=since_step),
            }

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            counts: Dict[str, int] = {
                "queued": 0,
                "running": 0,
                "completed": 0,
                "cancelled": 0,
                "failed": 0,
            }
            for rec in self._jobs.values():
                counts[rec.status] = counts.get(rec.status, 0) + 1
            return {
                "total_jobs": len(self._jobs),
                **counts,
                "training_backend_available": _resolve_training_backend() is not None
                or self._external_manager is not None,
            }


__all__ = [
    "SUPPORTED_TRAINING_TASKS",
    "TrainingJobRecord",
    "TrainingControlPlane",
]
