"""Project Maya + Basalt Tiered MoE Expert Cache for TPU v6e-1.

Implements:
  - Maya's ``HeatTable`` (``glm_heat_evict.cpp`` semantics):
      * O(1) global ``scale_`` exponential decay with renormalization at 1e30
      * Hysteresis swap gate (``hot >= cold + 16.0 * margin``) + per-layer cap
      * Hybrid ``lru_window_victim`` (oldest ``window`` resident slots -> min heat)
      * Contiguous DMA upload ``coalesce()`` merging adjacent ``(dst, src)`` runs
      * ``STRP`` v1 binary profile format with doubling-interval auto-persistence
  - ``TieredExpertManager``:
      * Segmented ``pinned_host`` storage (<= 16 GiB chunks on TPU; CPU fallback)
      * Linux cgroup RAM detection (``/sys/fs/cgroup/memory.max``)
      * Fixed-capacity HBM slot pool ``[L_moe, S_hot, ...]`` + ``slot_map: i32[L_moe, E]``
      * ``jax.jit(..., donate_argnums=(0,))`` in-place slot writes (zero realloc/recompile)
      * Async background promotion queue & hit/miss telemetry
"""
from __future__ import annotations

import ctypes
import functools
import os
import queue
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

STRP_MAGIC: bytes = b"STRP"
STRP_VERSION: int = 1
_STRP_HEADER_FMT = "<4sIIIII"
_STRP_HEADER_SIZE = struct.calcsize(_STRP_HEADER_FMT)
_STRP_ENTRY_FMT = "<HH"
_STRP_ENTRY_SIZE = struct.calcsize(_STRP_ENTRY_FMT)

RENORM_THRESHOLD: float = 1e30
DEFAULT_SEG_CAP_BYTES: int = 16 * 1024**3  # Maya kSegCapDefault = 16 GiB
_HEAT_Q_SCALE: float = 16.0
_UINT32_MAX: int = 0xFFFFFFFF


def _try_import_jax():
    try:
        import jax  # type: ignore
        import jax.numpy as jnp  # type: ignore

        make_sharding = getattr(jax.sharding, "make_single_device_sharding", None)
        if make_sharding is None:
            from jax.sharding import SingleDeviceSharding as _SDS  # type: ignore

            def make_sharding(device, *, memory_kind: Optional[str] = None):
                return _SDS(device, memory_kind=memory_kind)

        return jax, jnp, make_sharding
    except Exception:
        return None, None, None


def detect_host_ram_bytes() -> int:
    """Detect available host RAM honoring Linux cgroup v2/v1 limits."""
    candidates: List[int] = []

    # cgroup v2
    for cg_path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            if os.path.exists(cg_path):
                raw = Path(cg_path).read_text(encoding="utf-8").strip()
                if raw and raw != "max":
                    val = int(raw)
                    # Ignore Linux cgroup v1 "unlimited" sentinel (~2^63).
                    if 0 < val < (1 << 60):
                        candidates.append(val)
        except Exception:
            pass

    # /proc/meminfo on Linux
    try:
        if os.path.exists("/proc/meminfo"):
            mem_total = None
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        mem_total = int(line.split()[1]) * 1024
                        break
            if mem_total and mem_total > 0:
                candidates.append(mem_total)
    except Exception:
        pass

    # Windows GlobalMemoryStatusEx fallback
    if not candidates and os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                candidates.append(int(stat.ullTotalPhys))
        except Exception:
            pass

    # POSIX sysconf fallback
    if not candidates and hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                candidates.append(int(pages * page_size))
        except Exception:
            pass

    if not candidates:
        return 16 * 1024**3  # Conservative 16 GiB fallback
    return min(candidates)


def safe_host_budget_bytes(requested_gib: float, reserve_fraction: float = 0.15) -> int:
    """Clamp requested host RAM budget against detected cgroup/system RAM."""
    detected = detect_host_ram_bytes()
    usable = int(detected * max(0.0, min(1.0, 1.0 - reserve_fraction)))
    requested = int(max(0.0, requested_gib) * (1024**3))
    return min(requested, usable)


@dataclass(frozen=True)
class UploadOp:
    """One deferred H2D expert upload span."""

    layer: int
    dst: int          # Destination byte offset (or flat slot offset)
    src: int          # Source byte offset (or flat expert offset)
    nbytes: int
    ev: int = 0       # Optional event / expert tag
    dst_slot: int = -1
    src_expert: int = -1


@dataclass(frozen=True)
class UploadRun:
    """Merged contiguous H2D upload run produced by :func:`coalesce`."""

    layer: int
    dst: int
    src: int
    nbytes: int
    count: int = 1
    ev: int = 0


def coalesce(ops: Sequence[UploadOp]) -> List[UploadRun]:
    """Coalesce adjacent contiguous ``(dst, src)`` upload runs per layer.

    Matches Project Maya's ``glm_heat_evict.cpp`` ``coalesce()``: sorts by
    ``(layer, dst, src)`` and merges neighboring ops whenever
    ``prev.dst + prev.nbytes == op.dst`` and ``prev.src + prev.nbytes == op.src``.
    """
    if not ops:
        return []

    sorted_ops = sorted(ops, key=lambda o: (o.layer, o.dst, o.src))
    runs: List[UploadRun] = []
    cur = UploadRun(
        layer=sorted_ops[0].layer,
        dst=sorted_ops[0].dst,
        src=sorted_ops[0].src,
        nbytes=sorted_ops[0].nbytes,
        count=1,
        ev=sorted_ops[0].ev,
    )
    for op in sorted_ops[1:]:
        if (
            op.layer == cur.layer
            and cur.dst + cur.nbytes == op.dst
            and cur.src + cur.nbytes == op.src
        ):
            cur = UploadRun(
                layer=cur.layer,
                dst=cur.dst,
                src=cur.src,
                nbytes=cur.nbytes + op.nbytes,
                count=cur.count + 1,
                ev=op.ev,
            )
        else:
            runs.append(cur)
            cur = UploadRun(
                layer=op.layer,
                dst=op.dst,
                src=op.src,
                nbytes=op.nbytes,
                count=1,
                ev=op.ev,
            )
    runs.append(cur)
    return runs


@dataclass(frozen=True)
class STRPHeader:
    """Header of Project Maya's ``STRP`` v1 expert hotness profile."""

    magic: bytes
    version: int
    n_layers: int
    n_experts: int
    slots: int
    n_ranked: int


def save_strp_profile(
    path: Union[str, os.PathLike[str]],
    n_layers: int,
    n_experts: int,
    slots: int,
    ranked_pairs: Sequence[Tuple[int, int]],
) -> None:
    """Write a ``STRP`` v1 binary expert profile atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        _STRP_HEADER_FMT,
        STRP_MAGIC,
        STRP_VERSION,
        int(n_layers),
        int(n_experts),
        int(slots),
        len(ranked_pairs),
    )
    body = bytearray(len(ranked_pairs) * _STRP_ENTRY_SIZE)
    for i, (layer, expert) in enumerate(ranked_pairs):
        struct.pack_into(_STRP_ENTRY_FMT, body, i * _STRP_ENTRY_SIZE, int(layer), int(expert))
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(body)
    os.replace(tmp, p)


def load_strp_profile(
    path: Union[str, os.PathLike[str]],
) -> Tuple[STRPHeader, List[Tuple[int, int]]]:
    """Read a ``STRP`` v1 binary expert profile."""
    with open(path, "rb") as f:
        raw_hdr = f.read(_STRP_HEADER_SIZE)
        if len(raw_hdr) != _STRP_HEADER_SIZE:
            raise ValueError("Truncated STRP header")
        magic, version, n_layers, n_experts, slots, n_ranked = struct.unpack(
            _STRP_HEADER_FMT, raw_hdr
        )
        if magic != STRP_MAGIC:
            raise ValueError(f"Invalid STRP magic: {magic!r}")
        if version != STRP_VERSION:
            raise ValueError(f"Unsupported STRP version: {version}")
        raw_body = f.read(n_ranked * _STRP_ENTRY_SIZE)
        if len(raw_body) != n_ranked * _STRP_ENTRY_SIZE:
            raise ValueError("Truncated STRP body")
    pairs = [
        struct.unpack_from(_STRP_ENTRY_FMT, raw_body, i * _STRP_ENTRY_SIZE)
        for i in range(n_ranked)
    ]
    return STRPHeader(magic, version, n_layers, n_experts, slots, n_ranked), pairs


class HeatTable:
    """Maya's O(1)-decay expert heat tracker with hysteresis & LRU-window victim.

    Semantics mirror ``src/core/glm_heat_evict.cpp``:
      * ``scale_`` divides by ``decay`` every ``tick()``; when ``scale_ > 1e30``
        the whole table is renormalized by dividing out ``scale_``.
      * ``heat(layer, expert)`` returns fixed-point ``uint32(h / scale_ * 16.0)``.
      * ``swap_ok(hot, cold, layer, margin)`` enforces
        ``hot >= cold + 16.0 * margin`` and ``swaps_[layer] < insert_cap``.
      * ``lru_window_victim`` picks the lowest-heat slot among the ``window``
        oldest-tick resident slots (tie-break: oldest tick).
    """

    def __init__(
        self,
        n_layers: int,
        n_experts: int,
        *,
        decay: float = 0.992,
        margin: float = 1.5,
        insert_cap: int = 2,
        lru_window: int = 16,
        warmup_steps: int = 64,
    ) -> None:
        if n_layers <= 0 or n_experts <= 0:
            raise ValueError("n_layers and n_experts must be > 0")
        if not (0.0 < decay <= 1.0):
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        if insert_cap < 0:
            raise ValueError(f"insert_cap must be >= 0, got {insert_cap}")

        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.decay = float(decay)
        self.margin = float(margin)
        self.insert_cap = int(insert_cap)
        self.lru_window = int(lru_window)
        self.warmup_steps = int(warmup_steps)

        self.scale_: float = 1.0
        self.tick_count: int = 0
        self.total_steps: int = 0
        self._last_persist_step: int = 0
        self.renorm_count: int = 0

        self._h = np.zeros((self.n_layers, self.n_experts), dtype=np.float64)
        self._last_tick = np.zeros((self.n_layers, self.n_experts), dtype=np.int64)
        self.swaps_ = np.zeros(self.n_layers, dtype=np.int32)

    def raw_heat(self, layer: int, expert: int) -> float:
        """Unquantized heat ``h_[layer, expert] / scale_``."""
        return float(self._h[layer, expert] / self.scale_)

    def heat(self, layer: int, expert: int) -> int:
        """Maya quantized heat ``uint32(raw_heat * 16.0)``."""
        val = (self._h[layer, expert] / self.scale_) * _HEAT_Q_SCALE
        if val <= 0.0:
            return 0
        if val >= _UINT32_MAX:
            return _UINT32_MAX
        return int(val)

    def touch(self, layer: int, expert: int, weight: float = 1.0) -> None:
        """Record an access to ``(layer, expert)``."""
        self._h[layer, expert] += float(weight) * self.scale_
        self._last_tick[layer, expert] = self.tick_count

    def touch_batch(
        self,
        layer: int,
        expert_ids: Union[Sequence[int], np.ndarray],
        weights: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> None:
        """Vectorized heat update for one layer's routed expert IDs."""
        ids = np.asarray(expert_ids, dtype=np.int64).ravel()
        valid = (ids >= 0) & (ids < self.n_experts)
        ids = ids[valid]
        if ids.size == 0:
            return
        if weights is None:
            np.add.at(self._h[layer], ids, self.scale_)
        else:
            w = np.asarray(weights, dtype=np.float64).ravel()[valid]
            np.add.at(self._h[layer], ids, w * self.scale_)
        self._last_tick[layer, ids] = self.tick_count

    def tick(self, *, reset_swaps: bool = True) -> None:
        """Advance one step with O(1) global exponential decay."""
        self.tick_count += 1
        self.total_steps += 1
        if self.decay < 1.0:
            self.scale_ /= self.decay
        if self.scale_ > RENORM_THRESHOLD:
            self._h /= self.scale_
            self.scale_ = 1.0
            self.renorm_count += 1
        if reset_swaps:
            self.swaps_.fill(0)

    def swap_ok(
        self,
        hot: float,
        cold: float,
        layer: int,
        margin: Optional[float] = None,
        *,
        insert_cap: Optional[int] = None,
    ) -> bool:
        """Maya hysteresis + per-layer swap-cap gate.

        ``hot`` and ``cold`` are in Maya quantized heat units (``heat()``).
        Checks ``swaps_[layer] < cap`` and ``hot >= cold + 16.0 * margin``.
        """
        m = self.margin if margin is None else float(margin)
        cap = self.insert_cap if insert_cap is None else int(insert_cap)
        if int(self.swaps_[layer]) >= cap:
            return False
        return float(hot) >= float(cold) + _HEAT_Q_SCALE * m

    def record_swap(self, layer: int) -> None:
        self.swaps_[layer] += 1

    def lru_window_victim(
        self,
        layer: int,
        resident_slots: Sequence[Tuple[int, int]],
        window: Optional[int] = None,
    ) -> Optional[Tuple[int, int]]:
        """Select eviction victim from ``resident_slots`` ``[(slot, expert), ...]``.

        Takes the ``window`` oldest-tick resident slots, then chooses the slot
        with the lowest heat inside that window (tie-break: oldest tick).
        """
        if not resident_slots:
            return None
        n = len(resident_slots)
        w = self.lru_window if window is None else int(window)
        w = max(1, min(w, n))

        slots_arr = np.fromiter((s for s, _ in resident_slots), dtype=np.int64, count=n)
        experts_arr = np.fromiter((e for _, e in resident_slots), dtype=np.int64, count=n)
        ticks = self._last_tick[layer, experts_arr]

        # Partial sort: take the `w` oldest-tick slots (tie-break by slot order).
        if w < n:
            order = np.argpartition(ticks, w - 1)[:w]
        else:
            order = np.arange(n, dtype=np.int64)

        cand_ticks = ticks[order]
        cand_heats = self._h[layer, experts_arr[order]]
        # Choose minimum (heat, last_tick, slot_idx).
        best_pos = 0
        best_key = (float(cand_heats[0]), int(cand_ticks[0]), int(slots_arr[order[0]]))
        for i in range(1, order.size):
            idx = int(order[i])
            key = (float(cand_heats[idx]), int(cand_ticks[i]), int(slots_arr[idx]))
            if key < best_key:
                best_key = key
                best_pos = i
        chosen = int(order[best_pos])
        return int(slots_arr[chosen]), int(experts_arr[chosen])

    def ranked_experts(self, top_k: Optional[int] = None) -> List[Tuple[int, int]]:
        """Return ``(layer, expert_id)`` pairs sorted descending by heat."""
        flat = self._h.ravel()
        order = np.argsort(-flat, kind="stable")
        if top_k is not None:
            order = order[: int(top_k)]
        pairs: List[Tuple[int, int]] = []
        for idx in order:
            v = float(flat[idx])
            if v <= 0.0 and top_k is None:
                continue
            layer = int(idx // self.n_experts)
            expert = int(idx % self.n_experts)
            pairs.append((layer, expert))
        return pairs

    # ------------------------------------------------------------------
    # STRP v1 profile persistence + doubling-interval schedule
    # ------------------------------------------------------------------
    def save_strp(
        self,
        path: Union[str, os.PathLike[str]],
        *,
        slots: int = 0,
        top_k: Optional[int] = None,
    ) -> int:
        ranked = self.ranked_experts(top_k=top_k)
        save_strp_profile(path, self.n_layers, self.n_experts, slots, ranked)
        self._last_persist_step = self.total_steps
        return len(ranked)

    def load_strp(
        self,
        path: Union[str, os.PathLike[str]],
        *,
        warmup_weight: float = 1.0,
    ) -> STRPHeader:
        header, pairs = load_strp_profile(path)
        n = len(pairs)
        for rank, (layer, expert) in enumerate(pairs):
            if 0 <= layer < self.n_layers and 0 <= expert < self.n_experts:
                # Monotonically decreasing seed heat preserving profile rank order.
                score = warmup_weight * (n - rank) / max(n, 1)
                self._h[layer, expert] = score * self.scale_
                self._last_tick[layer, expert] = self.tick_count
        return header

    def should_persist(self) -> bool:
        """Doubling-interval schedule: save after warmup, then each 2x steps."""
        if self._last_persist_step == 0:
            return self.total_steps >= self.warmup_steps
        return self.total_steps >= 2 * self._last_persist_step

    def maybe_persist(
        self,
        path: Union[str, os.PathLike[str]],
        *,
        slots: int = 0,
        top_k: Optional[int] = None,
    ) -> bool:
        if not self.should_persist():
            return False
        self.save_strp(path, slots=slots, top_k=top_k)
        return True


def _make_inplace_slot_writer(jax_mod):
    """Compile a donated in-place HBM slot updater (never reallocates pool)."""

    @functools.partial(jax_mod.jit, donate_argnums=(0,))
    def _write_slot(pool, layer_idx, slot_idx, value):
        return pool.at[layer_idx, slot_idx].set(value)

    return _write_slot


def _make_inplace_slot_map_writer(jax_mod):
    """Compile a donated in-place slot_map updater."""

    @functools.partial(jax_mod.jit, donate_argnums=(0,))
    def _write_map(slot_map, layer_idx, expert_idx, new_slot):
        return slot_map.at[layer_idx, expert_idx].set(new_slot)

    return _write_map


@dataclass
class PromotionResult:
    layer: int
    expert_id: int
    slot_idx: int
    evicted_expert: Optional[int]
    nbytes: int


class TieredExpertManager:
    """2-tier HBM static-slot + segmented ``pinned_host`` MoE expert manager.

    On TPU, cold experts are partitioned into ``<= seg_cap_bytes`` segments
    placed on ``SingleDeviceSharding(dev, memory_kind="pinned_host")`` and
    promoted into a fixed-capacity HBM pool ``[L_moe, S_hot, ...]`` via
    ``jax.jit(..., donate_argnums=(0,))``. On CPU/non-TPU, cleanly uses NumPy
    arrays and optional JAX CPU arrays with identical semantics.
    """

    def __init__(
        self,
        n_layers: int,
        n_experts: int,
        hot_slots_per_layer: int,
        expert_shape: Tuple[int, ...],
        expert_dtype: Union[np.dtype, str] = np.uint8,
        *,
        scale_shape: Optional[Tuple[int, ...]] = None,
        scale_dtype: Union[np.dtype, str] = np.uint8,
        heat_table: Optional[HeatTable] = None,
        seg_cap_bytes: int = DEFAULT_SEG_CAP_BYTES,
        prefer_jax: bool = True,
        start_worker: bool = False,
        component_shapes: Optional[Sequence[Tuple[int, ...]]] = None,
        component_scale_shapes: Optional[Sequence[Tuple[int, ...]]] = None,
    ) -> None:
        if hot_slots_per_layer <= 0 or hot_slots_per_layer > n_experts:
            raise ValueError(
                f"hot_slots_per_layer must be in [1, {n_experts}], got {hot_slots_per_layer}"
            )
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.hot_slots_per_layer = int(hot_slots_per_layer)
        self.expert_shape = tuple(expert_shape)
        self.expert_dtype = np.dtype(expert_dtype)
        self.scale_shape = tuple(scale_shape) if scale_shape is not None else None
        self.scale_dtype = np.dtype(scale_dtype)
        self.component_shapes = (
            tuple(tuple(s) for s in component_shapes) if component_shapes is not None else None
        )
        self.component_scale_shapes = (
            tuple(tuple(s) for s in component_scale_shapes)
            if component_scale_shapes is not None
            else None
        )
        self.seg_cap_bytes = int(seg_cap_bytes)
        self.expert_nbytes = int(np.prod(self.expert_shape) * self.expert_dtype.itemsize)

        self.heat = heat_table or HeatTable(self.n_layers, self.n_experts)

        jax_mod, jnp_mod, make_sharding_fn = _try_import_jax() if prefer_jax else (None, None, None)
        self._jax = jax_mod
        self._jnp = jnp_mod
        self._is_tpu = False
        self._dev_sharding = None
        self._host_sharding = None
        if jax_mod is not None and make_sharding_fn is not None:
            try:
                dev = jax_mod.devices()[0]
                self._is_tpu = jax_mod.default_backend() == "tpu"
                self._dev_sharding = make_sharding_fn(dev, memory_kind="device")
                if self._is_tpu:
                    self._host_sharding = make_sharding_fn(dev, memory_kind="pinned_host")
            except Exception:
                self._is_tpu = False

        # Segmented host backing store: list of per-segment dicts / arrays.
        # Kept flat per segment of <= seg_cap_bytes on TPU pinned_host.
        self._host_weights = np.zeros(
            (self.n_layers, self.n_experts, *self.expert_shape), dtype=self.expert_dtype
        )
        self._host_scales: Optional[np.ndarray] = (
            np.zeros((self.n_layers, self.n_experts, *self.scale_shape), dtype=self.scale_dtype)
            if self.scale_shape is not None
            else None
        )
        self._host_segments: List[object] = []
        self._host_scale_segments: List[object] = []
        self._experts_per_seg: int = 0

        # Fixed-capacity HBM slot pool + indirection map (CPU numpy mirror always valid).
        self._slot_map_np = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)
        self._slot_to_expert = np.full(
            (self.n_layers, self.hot_slots_per_layer), -1, dtype=np.int32
        )
        self._slot_weights_np = np.zeros(
            (self.n_layers, self.hot_slots_per_layer, *self.expert_shape),
            dtype=self.expert_dtype,
        )
        self._slot_scales_np: Optional[np.ndarray] = (
            np.zeros(
                (self.n_layers, self.hot_slots_per_layer, *self.scale_shape),
                dtype=self.scale_dtype,
            )
            if self.scale_shape is not None
            else None
        )

        # Device arrays & donated updaters (active when JAX is available).
        # When component_shapes is configured (e.g. Mistral 5 (w1, w2)), store each component
        # as its own HBM array so to_pytree_dict() is strictly zero-copy (avoids 2.62 GiB E0101 OOM!).
        self._write_slot_fn = None
        self._write_map_fn = None
        self._comp_slot_weights: Optional[List[Any]] = None
        self._comp_slot_scales: Optional[List[Any]] = None
        if self._jax is not None and self._jnp is not None:
            self.slot_map = self._jnp.asarray(self._slot_map_np)
            if self._dev_sharding is not None and self._is_tpu:
                self.slot_map = self._jax.device_put(self.slot_map, self._dev_sharding)
            if self.component_shapes is not None:
                self._comp_slot_weights = []
                for comp_shape in self.component_shapes:
                    arr = self._jnp.zeros(
                        (self.n_layers, self.hot_slots_per_layer, *comp_shape),
                        dtype=self.expert_dtype,
                    )
                    if self._dev_sharding is not None and self._is_tpu:
                        arr = self._jax.device_put(arr, self._dev_sharding)
                    self._comp_slot_weights.append(arr)
                if self.scale_shape is not None and self.component_scale_shapes is not None:
                    self._comp_slot_scales = []
                    for sc_shape in self.component_scale_shapes:
                        s_arr = self._jnp.zeros(
                            (self.n_layers, self.hot_slots_per_layer, *sc_shape),
                            dtype=self.scale_dtype,
                        )
                        if self._dev_sharding is not None and self._is_tpu:
                            s_arr = self._jax.device_put(s_arr, self._dev_sharding)
                        self._comp_slot_scales.append(s_arr)
                self.slot_weights = tuple(self._comp_slot_weights)
                self.slot_scales = tuple(self._comp_slot_scales) if self._comp_slot_scales is not None else None
            else:
                self.slot_weights = self._jnp.asarray(self._slot_weights_np)
                self.slot_scales = (
                    self._jnp.asarray(self._slot_scales_np) if self._slot_scales_np is not None else None
                )
                if self._dev_sharding is not None and self._is_tpu:
                    self.slot_weights = self._jax.device_put(self.slot_weights, self._dev_sharding)
                    if self.slot_scales is not None:
                        self.slot_scales = self._jax.device_put(self.slot_scales, self._dev_sharding)
            self._write_slot_fn = _make_inplace_slot_writer(self._jax)
            self._write_map_fn = _make_inplace_slot_map_writer(self._jax)
        else:
            self.slot_weights = self._slot_weights_np
            self.slot_scales = self._slot_scales_np
            self.slot_map = self._slot_map_np

        # Telemetry & async promotion queue.
        self._lock = threading.RLock()
        self._promo_queue: "queue.Queue[Optional[Tuple[int, int, bool]]]" = queue.Queue()
        self._pending_uploads: List[UploadOp] = []
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.hits: int = 0
        self.misses: int = 0
        self.promotions: int = 0
        self.evictions: int = 0
        self.bytes_dma: int = 0
        self.coalesced_runs: int = 0

        if start_worker:
            self.start_worker()

    # ------------------------------------------------------------------
    # Host tier population & segmented pinned_host planning
    # ------------------------------------------------------------------
    def set_host_expert(
        self,
        layer: int,
        expert_id: int,
        weight: np.ndarray,
        scale: Optional[np.ndarray] = None,
    ) -> None:
        """Store one expert's raw weight (and optional scale) in the host pool."""
        if self._host_weights is None:
            raise RuntimeError("Host pool already pinned & released; populate before pin_host_segments().")
        w = np.asarray(weight, dtype=self.expert_dtype)
        if w.shape != self.expert_shape:
            raise ValueError(f"Expected expert shape {self.expert_shape}, got {w.shape}")
        self._host_weights[layer, expert_id] = w
        if self._host_scales is not None and scale is not None:
            s = np.asarray(scale, dtype=self.scale_dtype)
            if s.shape != self.scale_shape:
                raise ValueError(f"Expected scale shape {self.scale_shape}, got {s.shape}")
            self._host_scales[layer, expert_id] = s

    def pin_host_segments(self, *, release_numpy: bool = True) -> int:
        """Segment the host pool into ``<= seg_cap_bytes`` chunks.

        On TPU, places each segment in ``memory_kind='pinned_host'`` for direct
        layout-native DMA and (when ``release_numpy=True``) drops the duplicate
        unpinned NumPy backing array to avoid doubling the 44.6 GiB host RAM footprint.
        Returns the number of segments created.
        """
        if self._host_weights is None:
            return len(self._host_segments)
        experts_per_seg = max(1, self.seg_cap_bytes // max(1, self.expert_nbytes))
        self._experts_per_seg = experts_per_seg
        total_experts = self.n_layers * self.n_experts
        flat = self._host_weights.reshape(total_experts, *self.expert_shape)
        flat_s = (
            self._host_scales.reshape(total_experts, *self.scale_shape)
            if self._host_scales is not None
            else None
        )
        self._host_segments.clear()
        self._host_scale_segments.clear()
        for start in range(0, total_experts, experts_per_seg):
            end = min(total_experts, start + experts_per_seg)
            seg_np = np.ascontiguousarray(flat[start:end])
            if self._is_tpu and self._jax is not None and self._host_sharding is not None:
                self._host_segments.append(self._jax.device_put(seg_np, self._host_sharding))
            else:
                self._host_segments.append(seg_np)
            if flat_s is not None:
                s_seg_np = np.ascontiguousarray(flat_s[start:end])
                if self._is_tpu and self._jax is not None and self._host_sharding is not None:
                    self._host_scale_segments.append(
                        self._jax.device_put(s_seg_np, self._host_sharding)
                    )
                else:
                    self._host_scale_segments.append(s_seg_np)
        if release_numpy and self._is_tpu and self._host_segments:
            self._host_weights = None  # type: ignore[assignment]
            self._host_scales = None
        return len(self._host_segments)

    def export_host_arrays(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return contiguous NumPy ``(host_weights, host_scales)`` even after pinning."""
        if self._host_weights is not None:
            return self._host_weights, self._host_scales
        if not self._host_segments:
            raise RuntimeError("No host weights or pinned segments available to export.")
        w_flat = np.concatenate([np.asarray(s) for s in self._host_segments], axis=0)
        w_out = w_flat.reshape(self.n_layers, self.n_experts, *self.expert_shape)
        s_out = None
        if self._host_scale_segments and self.scale_shape is not None:
            s_flat = np.concatenate([np.asarray(s) for s in self._host_scale_segments], axis=0)
            s_out = s_flat.reshape(self.n_layers, self.n_experts, *self.scale_shape)
        return w_out, s_out

    def _fetch_host_expert(
        self, layer: int, expert_id: int
    ) -> Tuple[Any, Optional[Any], int]:
        """Fetch an expert weight + scale from either pinned_host segments or numpy store."""
        if self._host_segments and self._experts_per_seg > 0:
            flat_idx = layer * self.n_experts + expert_id
            seg_idx = flat_idx // self._experts_per_seg
            seg_off = flat_idx % self._experts_per_seg
            seg = self._host_segments[seg_idx]
            if self._is_tpu and self._jax is not None and isinstance(seg, self._jax.Array):
                # Avoid TPU T(4,128) sublane dynamic-slice error on unaligned axis-0 slices
                w_src = np.asarray(seg)[seg_off]
            else:
                w_src = seg[seg_off]
            if self._host_scale_segments:
                s_seg = self._host_scale_segments[seg_idx]
                if self._is_tpu and self._jax is not None and isinstance(s_seg, self._jax.Array):
                    s_src = np.asarray(s_seg)[seg_off]
                else:
                    s_src = s_seg[seg_off]
            else:
                s_src = None
            s_bytes = int(np.prod(self.scale_shape) * self.scale_dtype.itemsize) if s_src is not None and self.scale_shape is not None else 0
            return w_src, s_src, s_bytes
        if self._host_weights is None:
            raise RuntimeError("Host weights unavailable (neither numpy store nor pinned segments populated).")
        w_np = self._host_weights[layer, expert_id]
        s_np = self._host_scales[layer, expert_id] if self._host_scales is not None else None
        s_bytes = int(s_np.nbytes) if s_np is not None else 0
        return w_np, s_np, s_bytes

    # ------------------------------------------------------------------
    # Slot placement, in-place donated HBM updates & heat tracking
    # ------------------------------------------------------------------
    def _write_slot_inplace(
        self,
        layer: int,
        slot: int,
        expert_id: int,
        evicted_expert: Optional[int],
    ) -> None:
        w_src, s_src, s_bytes = self._fetch_host_expert(layer, expert_id)

        if not self._is_tpu:
            self._slot_weights_np[layer, slot] = np.asarray(w_src)
            if self._slot_scales_np is not None and s_src is not None:
                self._slot_scales_np[layer, slot] = np.asarray(s_src)

        if evicted_expert is not None and evicted_expert >= 0:
            self._slot_map_np[layer, evicted_expert] = -1
        self._slot_map_np[layer, expert_id] = slot
        self._slot_to_expert[layer, slot] = expert_id

        if self._write_slot_fn is not None and self._jnp is not None:
            if self._comp_slot_weights is not None and self.component_shapes is not None:
                w_flat = np.asarray(w_src).reshape(-1)
                off = 0
                for idx, comp_shape in enumerate(self.component_shapes):
                    sz = int(np.prod(comp_shape))
                    part = np.ascontiguousarray(w_flat[off : off + sz].reshape(comp_shape))
                    off += sz
                    p_dev = (
                        self._jax.device_put(part, self._dev_sharding)
                        if (self._is_tpu and self._dev_sharding is not None)
                        else self._jnp.asarray(part)
                    )
                    self._comp_slot_weights[idx] = self._write_slot_fn(
                        self._comp_slot_weights[idx], layer, slot, p_dev
                    )
                self.slot_weights = tuple(self._comp_slot_weights)
                if (
                    self._comp_slot_scales is not None
                    and self.component_scale_shapes is not None
                    and s_src is not None
                ):
                    s_flat = np.asarray(s_src).reshape(-1)
                    soff = 0
                    for idx, sc_shape in enumerate(self.component_scale_shapes):
                        sz = int(np.prod(sc_shape))
                        spart = np.ascontiguousarray(s_flat[soff : soff + sz].reshape(sc_shape))
                        soff += sz
                        sp_dev = (
                            self._jax.device_put(spart, self._dev_sharding)
                            if (self._is_tpu and self._dev_sharding is not None)
                            else self._jnp.asarray(spart)
                        )
                        self._comp_slot_scales[idx] = self._write_slot_fn(
                            self._comp_slot_scales[idx], layer, slot, sp_dev
                        )
                    self.slot_scales = tuple(self._comp_slot_scales)
            else:
                if self._is_tpu and self._dev_sharding is not None:
                    w_dev = self._jax.device_put(w_src, self._dev_sharding)
                else:
                    w_dev = self._jnp.asarray(w_src)
                self.slot_weights = self._write_slot_fn(self.slot_weights, layer, slot, w_dev)
                if self.slot_scales is not None and s_src is not None:
                    if self._is_tpu and self._dev_sharding is not None:
                        s_dev = self._jax.device_put(s_src, self._dev_sharding)
                    else:
                        s_dev = self._jnp.asarray(s_src)
                    self.slot_scales = self._write_slot_fn(self.slot_scales, layer, slot, s_dev)
            if evicted_expert is not None and evicted_expert >= 0:
                self.slot_map = self._write_map_fn(self.slot_map, layer, evicted_expert, -1)
            self.slot_map = self._write_map_fn(self.slot_map, layer, expert_id, slot)
        else:
            self.slot_weights = self._slot_weights_np
            self.slot_scales = self._slot_scales_np
            self.slot_map = self._slot_map_np

        self.bytes_dma += self.expert_nbytes + s_bytes

    def warmup_fill(self, ranked_pairs: Optional[Sequence[Tuple[int, int]]] = None) -> int:
        """Populate empty HBM slots from a ranked profile or default order."""
        filled = 0
        with self._lock:
            if ranked_pairs:
                for layer, expert in ranked_pairs:
                    if not (0 <= layer < self.n_layers and 0 <= expert < self.n_experts):
                        continue
                    if self._slot_map_np[layer, expert] >= 0:
                        continue
                    free = np.flatnonzero(self._slot_to_expert[layer] < 0)
                    if free.size == 0:
                        continue
                    slot = int(free[0])
                    self._write_slot_inplace(layer, slot, expert, evicted_expert=None)
                    filled += 1
            for layer in range(self.n_layers):
                free = np.flatnonzero(self._slot_to_expert[layer] < 0)
                if free.size == 0:
                    continue
                slot_idx = 0
                for expert in range(self.n_experts):
                    if slot_idx >= free.size:
                        break
                    if self._slot_map_np[layer, expert] >= 0:
                        continue
                    self._write_slot_inplace(layer, int(free[slot_idx]), expert, evicted_expert=None)
                    slot_idx += 1
                    filled += 1
        return filled

    def observe_routing(
        self,
        layer: int,
        expert_ids: Union[Sequence[int], np.ndarray],
        weights: Optional[Union[Sequence[float], np.ndarray]] = None,
        *,
        enqueue_misses: bool = True,
    ) -> List[int]:
        """Update HeatTable + hit/miss telemetry; optionally enqueue cold misses."""
        ids = np.asarray(expert_ids, dtype=np.int64).ravel()
        self.heat.touch_batch(layer, ids, weights=weights)
        misses: List[int] = []
        with self._lock:
            for eid in ids:
                if not (0 <= eid < self.n_experts):
                    continue
                if self._slot_map_np[layer, eid] >= 0:
                    self.hits += 1
                else:
                    self.misses += 1
                    misses.append(int(eid))
                    if enqueue_misses:
                        self._promo_queue.put((layer, int(eid), False))
        return misses

    def promote_expert(
        self,
        layer: int,
        expert_id: int,
        *,
        force: bool = False,
    ) -> Optional[PromotionResult]:
        """Promote one cold expert into an HBM slot if hysteresis permits."""
        with self._lock:
            existing = int(self._slot_map_np[layer, expert_id])
            if existing >= 0:
                return PromotionResult(layer, expert_id, existing, None, 0)

            free = np.flatnonzero(self._slot_to_expert[layer] < 0)
            if free.size > 0:
                slot = int(free[0])
                self._write_slot_inplace(layer, slot, expert_id, evicted_expert=None)
                self.heat.record_swap(layer)
                self.promotions += 1
                self._pending_uploads.append(
                    UploadOp(
                        layer=layer,
                        dst=slot * self.expert_nbytes,
                        src=expert_id * self.expert_nbytes,
                        nbytes=self.expert_nbytes,
                        dst_slot=slot,
                        src_expert=expert_id,
                    )
                )
                return PromotionResult(layer, expert_id, slot, None, self.expert_nbytes)

            resident = [
                (int(s), int(self._slot_to_expert[layer, s]))
                for s in range(self.hot_slots_per_layer)
                if self._slot_to_expert[layer, s] >= 0
            ]
            victim = self.heat.lru_window_victim(layer, resident)
            if victim is None:
                return None
            v_slot, v_expert = victim
            if not force:
                hot_q = self.heat.heat(layer, expert_id)
                cold_q = self.heat.heat(layer, v_expert)
                if not self.heat.swap_ok(hot_q, cold_q, layer):
                    return None

            self._write_slot_inplace(layer, v_slot, expert_id, evicted_expert=v_expert)
            self.heat.record_swap(layer)
            self.promotions += 1
            self.evictions += 1
            self._pending_uploads.append(
                UploadOp(
                    layer=layer,
                    dst=v_slot * self.expert_nbytes,
                    src=expert_id * self.expert_nbytes,
                    nbytes=self.expert_nbytes,
                    dst_slot=v_slot,
                    src_expert=expert_id,
                )
            )
            return PromotionResult(layer, expert_id, v_slot, v_expert, self.expert_nbytes)

    def enqueue_promotion(self, layer: int, expert_id: int, *, force: bool = False) -> None:
        self._promo_queue.put((int(layer), int(expert_id), bool(force)))

    def flush_promotions(self) -> List[PromotionResult]:
        """Drain queued promotion requests and coalesce recorded upload runs."""
        results: List[PromotionResult] = []
        while True:
            try:
                item = self._promo_queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                continue
            layer, expert_id, force = item
            res = self.promote_expert(layer, expert_id, force=force)
            if res is not None:
                results.append(res)
        with self._lock:
            if self._pending_uploads:
                runs = coalesce(self._pending_uploads)
                self.coalesced_runs += len(runs)
                self._pending_uploads.clear()
        return results

    def start_worker(self) -> None:
        """Start background promotion worker thread."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    item = self._promo_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                layer, expert_id, force = item
                self.promote_expert(layer, expert_id, force=force)

        self._worker_thread = threading.Thread(
            target=_loop, name="trill-expert-promoter", daemon=True
        )
        self._worker_thread.start()

    def stop_worker(self) -> None:
        self._stop_event.set()
        self._promo_queue.put(None)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

    def get_slot_map_numpy(self) -> np.ndarray:
        return self._slot_map_np

    def to_pytree_dict(self) -> Dict[str, object]:
        """Return fields matching ``trill.models.base.TieredExpertSlots``.

        When ``component_shapes`` is configured (e.g., Mistral 5 packed ``(w1, w2)``),
        returns the pre-split component HBM arrays directly with **strictly zero copy**
        (avoiding duplicate 2.6+ GiB HBM reshape buffers during TPU step transitions).
        """
        if self._comp_slot_weights is not None:
            return {
                "slot_weights": tuple(self._comp_slot_weights),
                "slot_scales": tuple(self._comp_slot_scales) if self._comp_slot_scales is not None else None,
                "slot_map": self.slot_map,
            }
        if self.component_shapes is None:
            return {
                "slot_weights": self.slot_weights,
                "slot_scales": self.slot_scales,
                "slot_map": self.slot_map,
            }
        w_parts = []
        off = 0
        for comp_shape in self.component_shapes:
            sz = int(np.prod(comp_shape))
            w_parts.append(
                self.slot_weights[..., off : off + sz].reshape(
                    self.n_layers, self.hot_slots_per_layer, *comp_shape
                )
            )
            off += sz
        s_parts = None
        if self.slot_scales is not None and self.component_scale_shapes is not None:
            s_parts_list = []
            soff = 0
            for sc_shape in self.component_scale_shapes:
                sz = int(np.prod(sc_shape))
                s_parts_list.append(
                    self.slot_scales[..., soff : soff + sz].reshape(
                        self.n_layers, self.hot_slots_per_layer, *sc_shape
                    )
                )
                soff += sz
            s_parts = tuple(s_parts_list)
        return {
            "slot_weights": tuple(w_parts),
            "slot_scales": s_parts,
            "slot_map": self.slot_map,
        }

    def stats(self) -> Dict[str, Union[int, float, bool]]:
        total = self.hits + self.misses
        return {
            "is_tpu": self._is_tpu,
            "n_layers": self.n_layers,
            "n_experts": self.n_experts,
            "hot_slots_per_layer": self.hot_slots_per_layer,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total > 0 else 1.0,
            "promotions": self.promotions,
            "evictions": self.evictions,
            "bytes_dma": self.bytes_dma,
            "coalesced_runs": self.coalesced_runs,
            "host_segments": len(self._host_segments),
        }


__all__ = [
    "STRP_MAGIC",
    "STRP_VERSION",
    "RENORM_THRESHOLD",
    "DEFAULT_SEG_CAP_BYTES",
    "detect_host_ram_bytes",
    "safe_host_budget_bytes",
    "UploadOp",
    "UploadRun",
    "coalesce",
    "STRPHeader",
    "save_strp_profile",
    "load_strp_profile",
    "HeatTable",
    "PromotionResult",
    "TieredExpertManager",
]
