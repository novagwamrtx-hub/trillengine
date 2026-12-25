"""Atomic checkpoint manager with rotation and bit-exact resume."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.training.config import CheckpointConfig


def _save_arrays(path: Path, arrays: Dict[str, np.ndarray], fmt: str) -> Path:
    if fmt == "safetensors":
        from safetensors.numpy import save_file

        target = path.with_suffix(".safetensors")
        # SafeTensors does not support empty dicts; guard gracefully
        if arrays:
            save_file(arrays, str(target))
        else:
            target.write_bytes(b"")
        return target
    target = path.with_suffix(".npz")
    np.savez(str(target), **arrays)
    return target


def _load_arrays(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        if path.stat().st_size == 0:
            return {}
        return dict(load_file(str(path)))
    data = np.load(str(path), allow_pickle=False)
    return {k: np.asarray(data[k]) for k in data.files}


def _pack_pytree(tree: Any, prefix: str) -> Dict[str, np.ndarray]:
    leaves, _ = jax.tree_util.tree_flatten(tree)
    out: Dict[str, np.ndarray] = {}
    for i, leaf in enumerate(leaves):
        out[f"{prefix}__{i}"] = np.asarray(leaf)
    return out


def _unpack_pytree(template: Any, arrays: Dict[str, np.ndarray], prefix: str) -> Any:
    leaves_t, treedef = jax.tree_util.tree_flatten(template)
    restored: List[jax.Array] = []
    for i, ref in enumerate(leaves_t):
        key = f"{prefix}__{i}"
        if key not in arrays:
            raise KeyError(f"Checkpoint missing leaf {key!r}")
        arr = jnp.asarray(arrays[key])
        if hasattr(ref, "dtype") and arr.dtype != ref.dtype:
            arr = arr.astype(ref.dtype)
        restored.append(arr)
    return jax.tree_util.tree_unflatten(treedef, restored)


class CheckpointManager:
    """Atomic save/load/rotate/resume checkpoint manager for TrillEngine training."""

    def __init__(self, cfg: CheckpointConfig):
        self.cfg = cfg
        self.root = Path(cfg.output_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _step_dir(self, step: int) -> Path:
        return self.root / f"step_{int(step):07d}"

    def list_checkpoints(self) -> List[Path]:
        if not self.root.exists():
            return []
        dirs = [p for p in self.root.iterdir() if p.is_dir() and p.name.startswith("step_")]
        return sorted(dirs, key=lambda p: p.name)

    def latest_checkpoint(self) -> Optional[Path]:
        ckpts = self.list_checkpoints()
        return ckpts[-1] if ckpts else None

    def save(
        self,
        step: int,
        params: Any,
        *,
        opt_state: Any = None,
        expert_bias: Any = None,
        batcher_state: Optional[dict[str, Any]] = None,
        metrics: Optional[dict[str, Any]] = None,
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> Path:
        """Atomically save checkpoint directory (write to ``.tmp``, then rename)."""
        dest = self._step_dir(step)
        tmp = self.root / f".tmp_{dest.name}_{os.getpid()}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)

        arrays: Dict[str, np.ndarray] = _pack_pytree(params, "p")
        has_opt = opt_state is not None and self.cfg.save_optimizer
        if has_opt:
            arrays.update(_pack_pytree(opt_state, "opt"))
        has_bias = expert_bias is not None
        if has_bias:
            arrays.update(_pack_pytree(expert_bias, "eb"))

        state_file = _save_arrays(tmp / "state", arrays, self.cfg.format)
        meta = {
            "step": int(step),
            "timestamp": time.time(),
            "format": self.cfg.format,
            "state_filename": state_file.name,
            "has_optimizer": bool(has_opt),
            "has_expert_bias": bool(has_bias),
            "adapter_only": bool(self.cfg.adapter_only),
            "batcher_state": batcher_state,
            "metrics": metrics or {},
            "extra_meta": extra_meta or {},
        }
        (tmp / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if dest.exists():
            shutil.rmtree(dest)
        os.replace(str(tmp), str(dest))
        self._rotate()
        return dest

    def load(
        self,
        ckpt_dir: str | Path,
        params_template: Any,
        *,
        opt_state_template: Any = None,
        expert_bias_template: Any = None,
    ) -> Dict[str, Any]:
        """Load checkpoint and restore exact PyTree structures."""
        path = Path(ckpt_dir)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        state_path = path / meta["state_filename"]
        arrays = _load_arrays(state_path)

        out: Dict[str, Any] = {
            "step": int(meta["step"]),
            "params": _unpack_pytree(params_template, arrays, "p"),
            "opt_state": None,
            "expert_bias": None,
            "batcher_state": meta.get("batcher_state"),
            "metrics": meta.get("metrics", {}),
            "extra_meta": meta.get("extra_meta", {}),
            "meta": meta,
        }
        if meta.get("has_optimizer") and opt_state_template is not None:
            out["opt_state"] = _unpack_pytree(opt_state_template, arrays, "opt")
        if meta.get("has_expert_bias") and expert_bias_template is not None:
            out["expert_bias"] = _unpack_pytree(expert_bias_template, arrays, "eb")
        return out

    def _rotate(self) -> None:
        keep = int(self.cfg.keep_last_k)
        if keep <= 0:
            return
        ckpts = self.list_checkpoints()
        while len(ckpts) > keep:
            oldest = ckpts.pop(0)
            shutil.rmtree(oldest, ignore_errors=True)
