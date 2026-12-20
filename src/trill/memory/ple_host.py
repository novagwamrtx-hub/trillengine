"""Qwen4 20.48B Host-Resident PLE Table + Basalt 8-Way LRU RowCache.

Implements:
  1. Bit-exact Qwen4 ``Qwen4MoeTextNGramEmbedding`` hashing copied directly from
     ``docs/research/configs/_src/modeling_qwen4_moe.py``:
       - ``_shift_right_ignore_eos`` (``eos_token_id=248044``)
       - SplitMix64 odd 64-bit multipliers (``seed=1234``, ``PRIME_1=10007``)
       - 16 prime buckets starting at ``10_000_000`` (``_find_nth_prime_after``)
       - Bigram (8 heads) + trigram (8 heads), padded to multiple of 512
       - 128 equal shard mapping (``[1250028, 128]`` for Qwen4-35B-A3B)
  2. Basalt's 8-way set-associative LRU ``RowCache`` (Fibonacci hash
     ``(row * 0x9E3779B97F4A7C15) ^ (>>29)``, lazy 4096-row block allocation)
     supporting both ``F8_E4M3`` (19.07 GiB + global ``weight_scale``) and
     packed 4-bit (~10.6 GiB) host-backed / mmap tables.
  3. Vectorized ``gather_step_embeddings(token_ids, prev_tokens)`` returning a
     single contiguous ``[T, 2048]`` (or ``[B, T, 2048]``) BF16 array ready for
     one tiny PCIe transfer per step.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

# Exact constants from Qwen4 modeling_qwen4_moe.py
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007

# Basalt RowCache constants (src/ngram/ple_reader.cpp)
ROW_CACHE_WAYS = 8
ROW_CACHE_BLOCK_ROWS = 4096


def _get_bf16_dtype():
    """Return numpy bfloat16 dtype (ml_dtypes if installed, else float32 fallback)."""
    try:
        import ml_dtypes  # type: ignore

        return ml_dtypes.bfloat16
    except Exception:
        try:
            import jax.numpy as jnp  # type: ignore

            return np.dtype(jnp.bfloat16)
        except Exception:
            return np.dtype(np.float32)


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Exact 256-entry OCP FP8 E4M3FN -> float32 decode LUT."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.float32(np.nan)
        elif exp == 0:
            lut[b] = np.float32(sign * (mant / 8.0) * (2.0 ** -6))
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return lut


FP8_E4M3FN_LUT: np.ndarray = _build_fp8_e4m3fn_lut()


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int,
    ngram_size: int,
    ple_layer_index: int,
    seed: int,
) -> np.ndarray:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return np.array(multipliers, dtype=np.int64)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def shift_right_ignore_eos(
    token_ids: np.ndarray,
    shift: int,
    eos_token_id: int = 248044,
    seq_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Bit-exact NumPy port of ``Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos``."""
    ids = np.asarray(token_ids, dtype=np.int64)
    if shift == 0:
        return ids
    batch_size, seq_len = ids.shape
    positions = np.arange(seq_len, dtype=np.int64)
    eos_positions = np.where(ids == eos_token_id, positions[None, :], -1)
    previous_eos_inclusive = np.maximum.accumulate(eos_positions, axis=1)
    previous_eos = np.concatenate(
        [np.full((batch_size, 1), -1, dtype=np.int64), previous_eos_inclusive[:, :-1]],
        axis=1,
    )
    segment_start = previous_eos + 1
    if seq_idx is not None:
        sidx = np.asarray(seq_idx, dtype=np.int64)
        diff = sidx[:, 1:] != sidx[:, :-1]
        pad_left = seq_len - sidx.shape[1] + 1
        is_start = np.pad(diff, ((0, 0), (pad_left, 0)), constant_values=False)
        packed_start = np.maximum.accumulate(
            np.where(is_start, positions[None, :], 0), axis=1
        )
        segment_start = np.maximum(segment_start, packed_start)
    position_in_segment = positions[None, :] - segment_start
    source_positions = positions - shift
    gather_positions = np.broadcast_to(np.maximum(source_positions, 0)[None, :], (batch_size, seq_len))
    shifted = np.take_along_axis(ids, gather_positions, axis=1)
    valid = (position_in_segment >= shift) & (source_positions[None, :] >= 0)
    return np.where(valid, shifted, eos_token_id)


class Qwen4NGramHasher:
    """Bit-exact Qwen4 bigram/trigram SplitMix64 hasher & 128-shard mapper."""

    def __init__(
        self,
        *,
        vocab_size: int = 248320,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 10_000_000,
        make_ngram_vocab_size_divisible_by: int = 512,
        split_ngram_parts: int = 128,
        embed_dim: int = 2048,
        seed: int = 1234,
        eos_token_id: int = 248044,
        ple_layer_index: int = 0,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.ngram_size = int(ngram_size)
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.embed_dim = int(embed_dim)
        if self.embed_dim % self.ngram_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by ngram_heads ({self.ngram_heads})"
            )
        self.head_dim = self.embed_dim // self.ngram_heads
        self.ngram_vocab_size_base = int(ngram_vocab_size_base)
        self.divisible_by = int(make_ngram_vocab_size_divisible_by)
        self.split_ngram_parts = int(split_ngram_parts)
        self.seed = int(seed)
        self.eos_token_id = int(eos_token_id)
        self.ple_layer_index = int(ple_layer_index)

        self.head_vocab_sizes: List[int] = []
        self.head_offsets: List[int] = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(total)
            total += size
        self.total_vocab_size = total
        self.padded_vocab_size = (
            math.ceil(self.total_vocab_size / self.divisible_by) * self.divisible_by
        )
        self.shard_size = math.ceil(self.padded_vocab_size / self.split_ngram_parts)

        self.layer_multipliers: np.ndarray = _build_layer_multipliers(
            self.vocab_size, self.ngram_size, self.ple_layer_index, self.seed
        )
        self.ngram_heads_vocab_sizes = np.array(self.head_vocab_sizes, dtype=np.int64)
        self.ngram_heads_offsets = np.array(self.head_offsets, dtype=np.int64)

    def compute_ngram_ids(
        self,
        token_ids: Union[Sequence[int], np.ndarray],
        prev_tokens: Optional[Union[Sequence[int], np.ndarray]] = None,
        *,
        seq_idx: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute ``(ngram_ids [B, T, H], new_prev_tokens [B, context_len])``.

        Matches ``Qwen4MoeTextNGramEmbedding.forward`` bit-for-bit.
        """
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim != 2:
            raise ValueError(f"token_ids must be 1D or 2D, got shape {ids.shape}")
        batch_size, seq_len = ids.shape

        if prev_tokens is None:
            previous_context = np.full(
                (batch_size, self.context_len), self.eos_token_id, dtype=np.int64
            )
        else:
            prev = np.asarray(prev_tokens, dtype=np.int64)
            if prev.ndim == 1:
                prev = prev[None, :]
            if prev.shape != (batch_size, self.context_len):
                raise ValueError(
                    f"prev_tokens must have shape ({batch_size}, {self.context_len}), got {prev.shape}"
                )
            previous_context = prev

        token_history = np.concatenate([previous_context, ids], axis=1)
        new_prev = token_history[:, -self.context_len :].copy()

        shifted = [
            shift_right_ignore_eos(
                token_history, shift, eos_token_id=self.eos_token_id, seq_idx=seq_idx
            )
            for shift in range(self.ngram_size)
        ]

        blocks: List[np.ndarray] = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed = np.bitwise_xor(mixed, shifted[pos] * self.layer_multipliers[pos])
            sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = np.remainder(mixed[:, :, None], sizes[None, None, :]) + offsets[None, None, :]
            blocks.append(ngram_ids)

        out = np.concatenate(blocks, axis=-1)[:, -seq_len:, :]
        return out, new_prev

    def map_to_shard(self, row_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map global row IDs into ``(shard_idx, local_row_idx)``."""
        r = np.asarray(row_ids, dtype=np.int64)
        return r // self.shard_size, r % self.shard_size


def fibonacci_hash_set(row: int, num_sets: int) -> int:
    """Basalt's exact Fibonacci set hash: ``(x ^ (x >> 29)) % num_sets``."""
    x = ((int(row) & _MASK64) * _SPLITMIX_GAMMA) & _MASK64
    return int(((x ^ (x >> 29)) & _MASK64) % num_sets)


class RowCache:
    """Basalt's 8-way set-associative LRU row cache with lazy 4096-row blocks.

    Stores raw packed byte rows (e.g., 128 B for FP8 E4M3 or 64 B for packed
    INT4) without allocating storage blocks until slots are actually filled.
    """

    WAYS: int = ROW_CACHE_WAYS
    BLOCK_ROWS: int = ROW_CACHE_BLOCK_ROWS

    def __init__(self, max_rows: int, row_bytes: int) -> None:
        if max_rows < self.WAYS:
            max_rows = self.WAYS
        if row_bytes <= 0:
            raise ValueError(f"row_bytes must be > 0, got {row_bytes}")
        self.row_bytes = int(row_bytes)
        self.num_sets = max(1, int(max_rows) // self.WAYS)
        self.capacity = self.num_sets * self.WAYS

        self._tags = np.full((self.num_sets, self.WAYS), -1, dtype=np.int64)
        self._block_ids = np.full((self.num_sets, self.WAYS), -1, dtype=np.int32)
        self._block_slots = np.full((self.num_sets, self.WAYS), -1, dtype=np.int16)
        self._lru = np.zeros((self.num_sets, self.WAYS), dtype=np.uint64)
        self._clock: int = 1

        # Lazy 4096-row storage blocks allocated only on demand.
        self._blocks: List[np.ndarray] = []
        self._next_block_idx: int = 0
        self._next_slot_in_block: int = self.BLOCK_ROWS

        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    @property
    def allocated_blocks(self) -> int:
        return len(self._blocks)

    @property
    def allocated_bytes(self) -> int:
        return len(self._blocks) * self.BLOCK_ROWS * self.row_bytes

    def _alloc_slot(self) -> Tuple[int, int]:
        if self._next_slot_in_block >= self.BLOCK_ROWS:
            self._blocks.append(np.empty((self.BLOCK_ROWS, self.row_bytes), dtype=np.uint8))
            self._next_block_idx = len(self._blocks) - 1
            self._next_slot_in_block = 0
        bid = self._next_block_idx
        slot = self._next_slot_in_block
        self._next_slot_in_block += 1
        return bid, slot

    def get(self, row_id: int) -> Optional[np.ndarray]:
        """Look up one row in O(1); returns uint8 view/copy or None on miss."""
        r = int(row_id)
        s = fibonacci_hash_set(r, self.num_sets)
        tags = self._tags[s]
        for w in range(self.WAYS):
            if tags[w] == r:
                self._clock += 1
                self._lru[s, w] = self._clock
                self.hits += 1
                bid = int(self._block_ids[s, w])
                slot = int(self._block_slots[s, w])
                return self._blocks[bid][slot]
        self.misses += 1
        return None

    def put(self, row_id: int, data: np.ndarray) -> np.ndarray:
        """Insert or update a row, evicting the LRU way when the set is full."""
        r = int(row_id)
        raw = np.asarray(data, dtype=np.uint8).ravel()
        if raw.size != self.row_bytes:
            raise ValueError(f"Expected {self.row_bytes} bytes, got {raw.size}")

        s = fibonacci_hash_set(r, self.num_sets)
        tags = self._tags[s]

        # Update existing slot if already present.
        for w in range(self.WAYS):
            if tags[w] == r:
                bid = int(self._block_ids[s, w])
                slot = int(self._block_slots[s, w])
                self._blocks[bid][slot] = raw
                self._clock += 1
                self._lru[s, w] = self._clock
                return self._blocks[bid][slot]

        # Prefer an empty way before evicting LRU.
        victim_w = -1
        for w in range(self.WAYS):
            if tags[w] < 0:
                victim_w = w
                break

        if victim_w >= 0:
            bid, slot = self._alloc_slot()
            self._block_ids[s, victim_w] = bid
            self._block_slots[s, victim_w] = slot
        else:
            # Evict way with minimum LRU timestamp and reuse its backing slot.
            victim_w = int(np.argmin(self._lru[s]))
            bid = int(self._block_ids[s, victim_w])
            slot = int(self._block_slots[s, victim_w])
            self.evictions += 1

        self._tags[s, victim_w] = r
        self._blocks[bid][slot] = raw
        self._clock += 1
        self._lru[s, victim_w] = self._clock
        return self._blocks[bid][slot]

    def get_or_fetch(self, row_id: int, fetch_fn: Callable[[int], np.ndarray]) -> np.ndarray:
        hit = self.get(row_id)
        if hit is not None:
            return hit
        fetched = fetch_fn(int(row_id))
        return self.put(row_id, fetched)

    def clear(self) -> None:
        self._tags.fill(-1)
        self._block_ids.fill(-1)
        self._block_slots.fill(-1)
        self._lru.fill(0)
        self._blocks.clear()
        self._next_block_idx = 0
        self._next_slot_in_block = self.BLOCK_ROWS

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "capacity_rows": self.capacity,
            "num_sets": self.num_sets,
            "ways": self.WAYS,
            "row_bytes": self.row_bytes,
            "allocated_blocks": self.allocated_blocks,
            "allocated_bytes": self.allocated_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total > 0 else 1.0,
            "evictions": self.evictions,
        }


class PLEHostTable:
    """Host-RAM / mmap Qwen4 PLE embedding table backed by 8-way LRU RowCache.

    Supports:
      - ``"fp8_e4m3"``: 128 shards of raw ``uint8`` FP8 E4M3FN rows
        (``[shard_rows, head_dim]``) + scalar ``weight_scale``.
      - ``"int4_packed"``: 128 shards of packed 4-bit rows
        (``[shard_rows, head_dim // 2]``) + per-row ``scale`` (and optional
        ``offset``), ~10.6 GiB for full Qwen4-35B-A3B.
      - ``"bf16"`` / ``"float32"``: uncompressed shards for tiny tests / BF16 repos.
    """

    def __init__(
        self,
        shards: Sequence[np.ndarray],
        hasher: Optional[Qwen4NGramHasher] = None,
        *,
        storage_format: str = "fp8_e4m3",
        weight_scale: float = 1.0,
        row_scales: Optional[Sequence[np.ndarray]] = None,
        row_offsets: Optional[Sequence[np.ndarray]] = None,
        cache_rows: int = 65536,
    ) -> None:
        if not shards:
            raise ValueError("PLEHostTable requires at least one shard")
        self.hasher = hasher or Qwen4NGramHasher()
        self.storage_format = storage_format.lower()
        if self.storage_format not in ("fp8_e4m3", "int4_packed", "bf16", "float32"):
            raise ValueError(f"Unsupported storage_format: {storage_format}")

        self.shards: List[np.ndarray] = list(shards)
        self.shard_size = int(self.shards[0].shape[0])
        self.head_dim = int(self.hasher.head_dim)
        self.weight_scale = float(weight_scale)
        self.row_scales = list(row_scales) if row_scales is not None else None
        self.row_offsets = list(row_offsets) if row_offsets is not None else None

        if self.storage_format == "fp8_e4m3":
            self._row_bytes = self.head_dim
        elif self.storage_format == "int4_packed":
            # Raw packed nibbles (head_dim//2) + optional f16 scale (2B) + f16 offset (2B)
            self._extra_scale_bytes = 2 if self.row_scales is not None else 0
            self._extra_offset_bytes = 2 if self.row_offsets is not None else 0
            self._row_bytes = (
                (self.head_dim // 2) + self._extra_scale_bytes + self._extra_offset_bytes
            )
        elif self.storage_format == "bf16":
            self._row_bytes = self.head_dim * 2
        else:
            self._row_bytes = self.head_dim * 4

        self.cache = RowCache(max_rows=cache_rows, row_bytes=self._row_bytes)
        self._bf16_dtype = _get_bf16_dtype()

    def _fetch_raw_row(self, global_row_id: int) -> np.ndarray:
        shard_idx = int(global_row_id // self.shard_size)
        local_idx = int(global_row_id % self.shard_size)
        if shard_idx < 0 or shard_idx >= len(self.shards):
            return np.zeros(self._row_bytes, dtype=np.uint8)
        shard = self.shards[shard_idx]
        if local_idx >= shard.shape[0]:
            return np.zeros(self._row_bytes, dtype=np.uint8)

        raw = np.ascontiguousarray(shard[local_idx]).view(np.uint8).ravel()
        if self.storage_format != "int4_packed":
            return raw

        parts = [raw]
        if self.row_scales is not None:
            sc = np.asarray(self.row_scales[shard_idx][local_idx], dtype=np.float16).reshape(1)
            parts.append(sc.view(np.uint8).ravel())
        if self.row_offsets is not None:
            off = np.asarray(self.row_offsets[shard_idx][local_idx], dtype=np.float16).reshape(1)
            parts.append(off.view(np.uint8).ravel())
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    def _decode_rows_f32(self, raw_rows: np.ndarray) -> np.ndarray:
        """Decode ``[M, row_bytes]`` uint8 rows into ``[M, head_dim]`` float32."""
        m = raw_rows.shape[0]
        if self.storage_format == "fp8_e4m3":
            return FP8_E4M3FN_LUT[raw_rows] * self.weight_scale

        if self.storage_format == "int4_packed":
            half = self.head_dim // 2
            packed = raw_rows[:, :half]
            lo = (packed & 0x0F).astype(np.float32)
            hi = (packed >> 4).astype(np.float32)
            q = np.empty((m, self.head_dim), dtype=np.float32)
            q[:, 0::2] = lo
            q[:, 1::2] = hi
            pos = half
            if self.row_scales is not None:
                sc = raw_rows[:, pos : pos + 2].copy().view(np.float16).astype(np.float32)
                pos += 2
            else:
                sc = np.full((m, 1), self.weight_scale, dtype=np.float32)
            if self.row_offsets is not None:
                off = raw_rows[:, pos : pos + 2].copy().view(np.float16).astype(np.float32)
                return (q + off) * sc
            # Default symmetric signed offset when no per-row offset is stored.
            return (q - 8.0) * sc

        if self.storage_format == "bf16":
            u16 = raw_rows.copy().view(np.uint16)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32)

        return raw_rows.copy().view(np.float32)

    def gather_with_state(
        self,
        token_ids: Union[Sequence[int], np.ndarray],
        prev_tokens: Optional[Union[Sequence[int], np.ndarray]] = None,
        *,
        seq_idx: Optional[np.ndarray] = None,
        as_float32: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Gather embeddings and return ``(embeddings, updated_prev_tokens)``."""
        ids_in = np.asarray(token_ids, dtype=np.int64)
        squeeze_batch = ids_in.ndim == 1
        ngram_ids, new_prev = self.hasher.compute_ngram_ids(
            ids_in, prev_tokens=prev_tokens, seq_idx=seq_idx
        )
        bsz, seq_len, n_heads = ngram_ids.shape
        flat_ids = ngram_ids.ravel()

        raw_buf = np.empty((flat_ids.size, self._row_bytes), dtype=np.uint8)
        # Fast path: deduplicate unique row IDs inside one step batch.
        uniq_ids, inv = np.unique(flat_ids, return_inverse=True)
        uniq_raw = np.empty((uniq_ids.size, self._row_bytes), dtype=np.uint8)
        for i, rid in enumerate(uniq_ids):
            uniq_raw[i] = self.cache.get_or_fetch(int(rid), self._fetch_raw_row)
        raw_buf[:] = uniq_raw[inv]

        decoded = self._decode_rows_f32(raw_buf)
        decoded = decoded.reshape(bsz, seq_len, n_heads * self.head_dim)
        if squeeze_batch:
            decoded = decoded[0]
        if not as_float32:
            decoded = decoded.astype(self._bf16_dtype)
        return np.ascontiguousarray(decoded), new_prev

    def gather_step_embeddings(
        self,
        token_ids: Union[Sequence[int], np.ndarray],
        prev_tokens: Optional[Union[Sequence[int], np.ndarray]] = None,
        *,
        seq_idx: Optional[np.ndarray] = None,
        as_float32: bool = False,
    ) -> np.ndarray:
        """Vectorized gather returning one contiguous ``[T, embed_dim]`` (or ``[B, T, embed_dim]``) BF16 array."""
        emb, _ = self.gather_with_state(
            token_ids, prev_tokens=prev_tokens, seq_idx=seq_idx, as_float32=as_float32
        )
        return emb

    def host_nbytes(self) -> int:
        """Total bytes occupied by backing PLE shards in host RAM."""
        total = sum(int(s.nbytes) for s in self.shards)
        if self.row_scales is not None:
            total += sum(int(s.nbytes) for s in self.row_scales)
        if self.row_offsets is not None:
            total += sum(int(s.nbytes) for s in self.row_offsets)
        return total

    def stats(self) -> dict:
        """Return unified PLE host table + 8-way LRU RowCache telemetry."""
        cs = self.cache.stats()
        cs["num_shards"] = len(self.shards)
        cs["storage_format"] = self.storage_format
        cs["host_bytes"] = self.host_nbytes()
        return cs


__all__ = [
    "FP8_E4M3FN_LUT",
    "ROW_CACHE_WAYS",
    "ROW_CACHE_BLOCK_ROWS",
    "shift_right_ignore_eos",
    "Qwen4NGramHasher",
    "fibonacci_hash_set",
    "RowCache",
    "PLEHostTable",
]
