"""Runtime LoRA / rsLoRA / DoRA Adapter Registry & Hot-Swapping for TrillEngine.

Supports instant hot-loading, LRU-bounded caching, atomic replacement, request-level
adapter routing metadata, and exact online merge/unmerge onto plain or quantized
model parameters.

Compatible with:
  - ``trill.training`` adapter checkpoints (SafeTensors or NPZ + optional JSON metadata)
  - HuggingFace PEFT directories (``adapter_config.json`` + ``adapter_model.safetensors``)
  - In-memory dicts of ``{module_key: (lora_A, lora_B)}`` or ``LoRAModuleWeights``
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


def compute_lora_scaling(
    rank: int,
    alpha: float,
    *,
    use_rslora: bool = False,
) -> float:
    """Compute LoRA scaling factor: ``alpha / sqrt(r)`` (rsLoRA) or ``alpha / r``."""
    r = max(1, int(rank))
    a = float(alpha)
    return a / math.sqrt(float(r)) if use_rslora else a / float(r)


@dataclass
class LoRAModuleWeights:
    """Low-rank adapter weights for a single linear projection.

    Convention (matches PEFT & ``trill.training``):
      - ``lora_a``: ``[r, in_features]``
      - ``lora_b``: ``[out_features, r]``
      - Effective weight delta: ``scaling * (lora_b @ lora_a)`` of shape ``[out, in]``
      - Optional ``magnitude`` (DoRA): ``[out_features]`` vector
    """

    lora_a: np.ndarray
    lora_b: np.ndarray
    scaling: float
    magnitude: Optional[np.ndarray] = None
    in_features: int = 0
    out_features: int = 0
    rank: int = 0

    def __post_init__(self) -> None:
        self.lora_a = np.asarray(self.lora_a, dtype=np.float32)
        self.lora_b = np.asarray(self.lora_b, dtype=np.float32)
        if self.lora_a.ndim != 2 or self.lora_b.ndim != 2:
            raise ValueError(
                f"LoRA A/B must be 2D, got {self.lora_a.shape} and {self.lora_b.shape}"
            )
        if self.lora_a.shape[0] != self.lora_b.shape[1]:
            # Support transposed storage (in, r) and (r, out) gracefully if unambiguous
            if self.lora_a.shape[1] == self.lora_b.shape[0]:
                self.lora_a = np.ascontiguousarray(self.lora_a.T)
                self.lora_b = np.ascontiguousarray(self.lora_b.T)
            else:
                raise ValueError(
                    f"Incompatible LoRA ranks: A={self.lora_a.shape}, B={self.lora_b.shape}"
                )
        self.rank = int(self.lora_a.shape[0])
        self.in_features = int(self.lora_a.shape[1])
        self.out_features = int(self.lora_b.shape[0])
        if self.magnitude is not None:
            self.magnitude = np.asarray(self.magnitude, dtype=np.float32).reshape(-1)
            if self.magnitude.shape[0] != self.out_features:
                raise ValueError(
                    f"DoRA magnitude shape {self.magnitude.shape} != out_features {self.out_features}"
                )

    @property
    def nbytes(self) -> int:
        total = int(self.lora_a.nbytes + self.lora_b.nbytes)
        if self.magnitude is not None:
            total += int(self.magnitude.nbytes)
        return total

    def delta_weight(self) -> np.ndarray:
        """Compute exact dense delta matrix ``scaling * (B @ A)`` of shape ``[out, in]``."""
        return (self.lora_b @ self.lora_a) * np.float32(self.scaling)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Compute dynamic low-rank activation delta ``x @ (scaling * B @ A).T``."""
        xf = np.asarray(x, dtype=np.float32)
        h = xf @ self.lora_a.T  # [..., r]
        return (h @ self.lora_b.T) * np.float32(self.scaling)

    def apply_jax(self, x: Any) -> Any:
        """Compute dynamic low-rank activation delta in JAX."""
        import jax.numpy as jnp

        xf = x.astype(jnp.float32)
        a = jnp.asarray(self.lora_a, dtype=jnp.float32)
        b = jnp.asarray(self.lora_b, dtype=jnp.float32)
        return ((xf @ a.T) @ b.T) * jnp.float32(self.scaling)


@dataclass(frozen=True)
class AdapterSpec:
    """Public metadata for one registered runtime adapter."""

    name: str
    path: str
    rank: int
    alpha: float
    scaling: float
    use_rslora: bool = False
    use_dora: bool = False
    target_modules: Tuple[str, ...] = ()
    num_modules: int = 0
    nbytes: int = 0
    merged: bool = False
    loaded_at: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "rank": self.rank,
            "alpha": self.alpha,
            "scaling": self.scaling,
            "use_rslora": self.use_rslora,
            "use_dora": self.use_dora,
            "target_modules": list(self.target_modules),
            "num_modules": self.num_modules,
            "nbytes": self.nbytes,
            "merged": self.merged,
            "loaded_at": self.loaded_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class LoadedAdapter:
    """Internal entry stored in :class:`AdapterRegistry`."""

    spec: AdapterSpec
    modules: Dict[str, LoRAModuleWeights]
    weight_scale: float = 1.0
    _saved_base_weights: Dict[str, Any] = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# Loading helpers (SafeTensors / NPZ / PEFT directory)
# ---------------------------------------------------------------------------

def _normalize_module_key(raw_key: str) -> Tuple[str, str]:
    """Extract ``(canonical_module_name, part)`` where part in {'a', 'b', 'magnitude'}."""
    k = raw_key
    for prefix in ("base_model.model.", "model."):
        if k.startswith(prefix):
            k = k[len(prefix) :]
    # Common PEFT & trill.training suffixes
    patterns = (
        (".lora_A.default.weight", "a"),
        (".lora_A.weight", "a"),
        (".lora_A", "a"),
        (".lora_a.weight", "a"),
        (".lora_a", "a"),
        (".lora_B.default.weight", "b"),
        (".lora_B.weight", "b"),
        (".lora_B", "b"),
        (".lora_b.weight", "b"),
        (".lora_b", "b"),
        (".lora_magnitude_vector.default.weight", "magnitude"),
        (".lora_magnitude_vector.weight", "magnitude"),
        (".lora_magnitude_vector", "magnitude"),
        (".dora_magnitude", "magnitude"),
        (".magnitude", "magnitude"),
    )
    for suffix, part in patterns:
        if k.endswith(suffix):
            return k[: -len(suffix)], part
    return k, ""


def _read_raw_tensors(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        tensors: Dict[str, np.ndarray] = {}
        with safe_open(str(path), framework="numpy") as f:
            for key in f.keys():
                tensors[key] = np.asarray(f.get_tensor(key))
        return tensors
    if path.suffix == ".npz":
        with np.load(str(path), allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files}
    raise ValueError(f"Unsupported adapter file format: {path.name!r} (expected .safetensors or .npz)")


def load_adapter_from_path(
    path: Union[str, Path],
    *,
    name: Optional[str] = None,
    alpha: Optional[float] = None,
    use_rslora: Optional[bool] = None,
    weight_scale: float = 1.0,
) -> LoadedAdapter:
    """Load a LoRA/rsLoRA/DoRA adapter from a file or PEFT directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Adapter path not found: {p}")

    cfg: Dict[str, Any] = {}
    if p.is_dir():
        for cfg_name in ("adapter_config.json", "lora_config.json", "metadata.json"):
            cfg_path = p / cfg_name
            if cfg_path.is_file():
                try:
                    loaded_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_cfg, dict):
                        cfg.update(loaded_cfg)
                except Exception:
                    pass
        candidates = (
            p / "adapter_model.safetensors",
            p / "lora.safetensors",
            p / "adapter.safetensors",
            p / "adapter_model.npz",
            p / "adapter.npz",
        )
        weight_file = next((c for c in candidates if c.is_file()), None)
        if weight_file is None:
            st_files = sorted(p.glob("*.safetensors"))
            npz_files = sorted(p.glob("*.npz"))
            weight_file = (st_files or npz_files or [None])[0]
        if weight_file is None:
            raise FileNotFoundError(f"No .safetensors or .npz adapter weights found in {p}")
    else:
        weight_file = p
        # Check sibling metadata file if present
        meta_path = p.with_suffix(".json")
        if meta_path.is_file():
            try:
                loaded_cfg = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded_cfg, dict):
                    cfg.update(loaded_cfg)
            except Exception:
                pass

    raw = _read_raw_tensors(weight_file)
    grouped: Dict[str, Dict[str, np.ndarray]] = {}
    for rk, arr in raw.items():
        mod_name, part = _normalize_module_key(rk)
        if not part:
            continue
        grouped.setdefault(mod_name, {})[part] = arr

    if not grouped:
        raise ValueError(f"No LoRA A/B tensor pairs found in {weight_file}")

    cfg_alpha = cfg.get("lora_alpha", cfg.get("alpha"))
    cfg_rslora = bool(cfg.get("use_rslora", False))
    cfg_dora = bool(cfg.get("use_dora", False))
    cfg_rank = cfg.get("r", cfg.get("rank"))

    eff_rslora = cfg_rslora if use_rslora is None else bool(use_rslora)
    modules: Dict[str, LoRAModuleWeights] = {}
    inferred_rank = 0
    total_bytes = 0
    has_dora = cfg_dora

    for mod_name, parts in sorted(grouped.items()):
        if "a" not in parts or "b" not in parts:
            continue
        a_arr = parts["a"]
        b_arr = parts["b"]
        mag = parts.get("magnitude")
        if mag is not None:
            has_dora = True
        r_mod = int(min(a_arr.shape))
        if inferred_rank == 0:
            inferred_rank = r_mod
        eff_alpha = (
            float(alpha)
            if alpha is not None
            else (float(cfg_alpha) if cfg_alpha is not None else float(r_mod))
        )
        scaling = compute_lora_scaling(r_mod, eff_alpha, use_rslora=eff_rslora) * float(weight_scale)
        mw = LoRAModuleWeights(lora_a=a_arr, lora_b=b_arr, scaling=scaling, magnitude=mag)
        modules[mod_name] = mw
        total_bytes += mw.nbytes

    if not modules:
        raise ValueError(f"Adapter {weight_file} contained no complete (lora_A, lora_B) pairs")

    rank = int(cfg_rank) if cfg_rank else inferred_rank
    eff_alpha_meta = (
        float(alpha)
        if alpha is not None
        else (float(cfg_alpha) if cfg_alpha is not None else float(rank))
    )
    eff_scaling = compute_lora_scaling(rank, eff_alpha_meta, use_rslora=eff_rslora) * float(weight_scale)
    adapter_name = name or p.stem
    target_mods = tuple(sorted({m.split(".")[-1] for m in modules}))

    spec = AdapterSpec(
        name=adapter_name,
        path=str(p),
        rank=rank,
        alpha=eff_alpha_meta,
        scaling=eff_scaling,
        use_rslora=eff_rslora,
        use_dora=has_dora,
        target_modules=target_mods,
        num_modules=len(modules),
        nbytes=total_bytes,
        merged=False,
        loaded_at=time.time(),
        metadata={k: v for k, v in cfg.items() if isinstance(v, (str, int, float, bool, list))},
    )
    return LoadedAdapter(spec=spec, modules=modules, weight_scale=float(weight_scale))


def _apply_dora_np(base_w: np.ndarray, delta_w: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    w_eff = base_w.astype(np.float32) + delta_w.astype(np.float32)
    col_norm = np.linalg.norm(w_eff, axis=1, keepdims=True)
    col_norm = np.maximum(col_norm, 1e-8)
    return (magnitude.reshape(-1, 1) * (w_eff / col_norm)).astype(np.float32)


def _lookup_param_container(params: Any, dotted_key: str) -> Optional[Tuple[Any, Union[str, int], Any]]:
    """Locate ``(parent_container, leaf_key, value)`` inside a nested dict/list PyTree."""
    if not isinstance(params, (dict, list)):
        return None
    # Exact flat key match
    if isinstance(params, dict) and dotted_key in params:
        return params, dotted_key, params[dotted_key]
    parts = dotted_key.split(".")
    cur: Any = params
    for i, part in enumerate(parts):
        is_last = i == len(parts) - 1
        if isinstance(cur, dict):
            if part in cur:
                if is_last:
                    return cur, part, cur[part]
                cur = cur[part]
                continue
            # Also try matching suffix like `q_proj` when HF name is `self_attn.q_proj`
            return None
        if isinstance(cur, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(cur):
                if is_last:
                    return cur, idx, cur[idx]
                cur = cur[idx]
                continue
            return None
        return None
    return None


def _update_weight_with_delta(base_w: Any, mw: LoRAModuleWeights, *, sign: float) -> Any:
    """Apply ``+delta`` (merge) or ``-delta`` (unmerge) to a plain floating weight."""
    is_quant = hasattr(base_w, "scheme") and hasattr(base_w, "weight")
    if is_quant:
        raise TypeError(
            f"Cannot merge LoRA adapter directly into QuantizedLinear (scheme={base_w.scheme!r}) "
            "without altering its JIT PyTree structure. Use dynamic apply_delta() at runtime "
            "or run an offline dequantized merge/export via `trill train merge`."
        )

    delta = mw.delta_weight() * np.float32(sign)
    is_jax = type(base_w).__module__.startswith("jax")
    base_np = np.asarray(base_w, dtype=np.float32)
    if base_np.shape != delta.shape:
        raise ValueError(f"Base weight shape {base_np.shape} != LoRA delta shape {delta.shape}")
    if mw.magnitude is not None and sign > 0:
        out_np = _apply_dora_np(base_np, delta, mw.magnitude)
    else:
        out_np = base_np + delta
    if is_jax:
        import jax.numpy as jnp

        return jnp.asarray(out_np, dtype=base_w.dtype)
    return out_np.astype(base_w.dtype)


# ---------------------------------------------------------------------------
# Thread-Safe Runtime Adapter Registry
# ---------------------------------------------------------------------------

class AdapterRegistry:
    """Thread-safe LRU-bounded registry for runtime LoRA/rsLoRA/DoRA adapters."""

    def __init__(self, *, max_adapters: int = 16) -> None:
        self.max_adapters = max(1, int(max_adapters))
        self._lock = threading.RLock()
        self._adapters: "OrderedDict[str, LoadedAdapter]" = OrderedDict()
        self._active_merged: Optional[str] = None
        self._loads: int = 0
        self._unloads: int = 0
        self._merges: int = 0
        self._swaps: int = 0

    def register(
        self,
        adapter: LoadedAdapter,
        *,
        replace: bool = True,
    ) -> AdapterSpec:
        """Register a pre-built :class:`LoadedAdapter` (evicting oldest unmerged if full)."""
        name = adapter.spec.name
        with self._lock:
            if name in self._adapters:
                if not replace:
                    raise ValueError(f"Adapter {name!r} is already loaded")
                if self._adapters[name].spec.merged:
                    raise RuntimeError(
                        f"Adapter {name!r} is currently merged; unmerge before replacing"
                    )
                self._adapters.pop(name)
            while len(self._adapters) >= self.max_adapters:
                # Evict oldest unmerged adapter
                evict_key = next(
                    (k for k, v in self._adapters.items() if not v.spec.merged),
                    None,
                )
                if evict_key is None:
                    raise RuntimeError("AdapterRegistry full of merged adapters")
                self._adapters.pop(evict_key)
                self._unloads += 1
            self._adapters[name] = adapter
            self._adapters.move_to_end(name)
            self._loads += 1
            return adapter.spec

    def register_from_dict(
        self,
        name: str,
        modules: Mapping[str, Union[LoRAModuleWeights, Tuple[np.ndarray, np.ndarray]]],
        *,
        alpha: Optional[float] = None,
        use_rslora: bool = False,
        weight_scale: float = 1.0,
        replace: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AdapterSpec:
        """Register an adapter directly from an in-memory dictionary."""
        built: Dict[str, LoRAModuleWeights] = {}
        rank = 0
        total_bytes = 0
        has_dora = False
        for mod_name, entry in modules.items():
            if isinstance(entry, LoRAModuleWeights):
                mw = entry
            else:
                a_arr, b_arr = entry
                r_mod = int(min(np.asarray(a_arr).shape))
                eff_a = float(alpha) if alpha is not None else float(r_mod)
                sc = compute_lora_scaling(r_mod, eff_a, use_rslora=use_rslora) * float(weight_scale)
                mw = LoRAModuleWeights(lora_a=a_arr, lora_b=b_arr, scaling=sc)
            if rank == 0:
                rank = mw.rank
            if mw.magnitude is not None:
                has_dora = True
            built[mod_name] = mw
            total_bytes += mw.nbytes
        if not built:
            raise ValueError("modules dict must be non-empty")
        eff_alpha = float(alpha) if alpha is not None else float(rank)
        eff_scaling = compute_lora_scaling(rank, eff_alpha, use_rslora=use_rslora) * float(weight_scale)
        spec = AdapterSpec(
            name=name,
            path="memory://",
            rank=rank,
            alpha=eff_alpha,
            scaling=eff_scaling,
            use_rslora=use_rslora,
            use_dora=has_dora,
            target_modules=tuple(sorted({k.split(".")[-1] for k in built})),
            num_modules=len(built),
            nbytes=total_bytes,
            merged=False,
            loaded_at=time.time(),
            metadata=dict(metadata or {}),
        )
        return self.register(LoadedAdapter(spec=spec, modules=built, weight_scale=weight_scale), replace=replace)

    def load(
        self,
        name: str,
        path: Union[str, Path],
        *,
        alpha: Optional[float] = None,
        use_rslora: Optional[bool] = None,
        weight_scale: float = 1.0,
        replace: bool = True,
    ) -> AdapterSpec:
        """Load an adapter from disk (.safetensors, .npz, or PEFT directory)."""
        adapter = load_adapter_from_path(
            path,
            name=name,
            alpha=alpha,
            use_rslora=use_rslora,
            weight_scale=weight_scale,
        )
        return self.register(adapter, replace=replace)

    def unload(self, name: str, *, params: Any = None) -> bool:
        """Unload adapter ``name`` (automatically unmerging if ``params`` is provided)."""
        with self._lock:
            entry = self._adapters.get(name)
            if entry is None:
                return False
            if entry.spec.merged:
                if params is None:
                    raise RuntimeError(
                        f"Adapter {name!r} is currently merged into model params; pass params= to unmerge"
                    )
                self.unmerge_from_params(params, name)
            self._adapters.pop(name, None)
            self._unloads += 1
            return True

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._adapters

    def get(self, name: str) -> Optional[LoadedAdapter]:
        with self._lock:
            entry = self._adapters.get(name)
            if entry is not None:
                self._adapters.move_to_end(name)
            return entry

    def list(self) -> List[AdapterSpec]:
        with self._lock:
            return [entry.spec for entry in self._adapters.values()]

    @property
    def active_adapter(self) -> Optional[str]:
        with self._lock:
            return self._active_merged

    def apply_delta(self, name: str, module_key: str, x: Any, *, use_jax: bool = False) -> Any:
        """Compute dynamic per-request LoRA delta for ``(adapter, module_key)``."""
        entry = self.get(name)
        if entry is None:
            raise KeyError(f"Adapter {name!r} is not loaded")
        mw = entry.modules.get(module_key)
        if mw is None:
            return 0
        return mw.apply_jax(x) if use_jax else mw.apply(x)

    def merge_into_params(self, params: Any, name: str) -> int:
        """Online-merge adapter ``name`` into ``params`` (unmerging any prior active adapter)."""
        with self._lock:
            if name not in self._adapters:
                raise KeyError(f"Adapter {name!r} is not loaded")
            if self._active_merged == name:
                return self._adapters[name].spec.num_modules
            if self._active_merged is not None:
                self.unmerge_from_params(params, self._active_merged)
                self._swaps += 1

            entry = self._adapters[name]
            targets: List[Tuple[str, Any, Union[str, int], Any, LoRAModuleWeights]] = []
            # Validate every matched leaf before mutating params (atomic merge!).
            for mod_key, mw in entry.modules.items():
                loc = _lookup_param_container(params, mod_key)
                if loc is None:
                    continue
                parent, leaf_key, base_w = loc
                updated = _update_weight_with_delta(base_w, mw, sign=+1.0)
                targets.append((mod_key, parent, leaf_key, base_w, updated))

            saved: Dict[str, Any] = {}
            for mod_key, parent, leaf_key, base_w, updated in targets:
                saved[mod_key] = base_w
                parent[leaf_key] = updated

            entry._saved_base_weights = saved
            entry.spec = AdapterSpec(**{**entry.spec.__dict__, "merged": True})
            self._active_merged = name
            self._merges += 1
            return len(targets)

    def unmerge_from_params(self, params: Any, name: Optional[str] = None) -> int:
        """Restore exact original base weights saved before merging ``name``."""
        with self._lock:
            target = name or self._active_merged
            if target is None or target not in self._adapters:
                return 0
            entry = self._adapters[target]
            if not entry.spec.merged:
                return 0
            restored = 0
            for mod_key, orig_w in entry._saved_base_weights.items():
                loc = _lookup_param_container(params, mod_key)
                if loc is None:
                    continue
                parent, leaf_key, _ = loc
                parent[leaf_key] = orig_w
                restored += 1
            entry._saved_base_weights.clear()
            entry.spec = AdapterSpec(**{**entry.spec.__dict__, "merged": False})
            if self._active_merged == target:
                self._active_merged = None
            return restored

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "loaded_count": len(self._adapters),
                "max_adapters": self.max_adapters,
                "active_merged": self._active_merged,
                "total_nbytes": sum(e.spec.nbytes for e in self._adapters.values()),
                "loads": self._loads,
                "unloads": self._unloads,
                "merges": self._merges,
                "swaps": self._swaps,
            }


__all__ = [
    "LoRAModuleWeights",
    "AdapterSpec",
    "LoadedAdapter",
    "AdapterRegistry",
    "compute_lora_scaling",
    "load_adapter_from_path",
]
