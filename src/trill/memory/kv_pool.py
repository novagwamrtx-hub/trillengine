"""Hybrid Uniform Page Pool and Automatic Prefix Caching (APC v1).

Synthesizes vLLM-TPU's flat SHA-256 Merkle block hashing (APC v1) with hybrid
uniform paging across:
  - Full / Sparse Attention physical KV pages (refcounted + LRU eviction)
  - GDN / GDP recurrent & causal conv1d state slots
  - SWA-2048 circular page reservations (Muse Glimmer local layers)
"""
from __future__ import annotations

import hashlib
import math
import struct
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Deterministic SHA-256 Merkle root hash (matches vLLM v1 NONE_HASH design).
NONE_HASH: bytes = hashlib.sha256(b"trill-none-hash").digest()


def hash_block(
    parent_hash: bytes,
    token_ids: Union[Sequence[int], np.ndarray],
    extra_key: Optional[Union[bytes, str]] = None,
) -> bytes:
    """Compute a deterministic SHA-256 Merkle hash for one full KV block.

    Chains ``parent_hash``, length-prefixed canonical int32-LE token IDs, and
    an optional length-prefixed ``extra_key`` (e.g. LoRA adapter ID, image
    hash, or namespace salt).
    """
    if len(parent_hash) != 32:
        raise ValueError(f"parent_hash must be 32 bytes (SHA-256 digest), got {len(parent_hash)}")

    tokens_arr = np.ascontiguousarray(token_ids, dtype="<i4")
    if tokens_arr.ndim != 1:
        raise ValueError(f"token_ids must be 1D, got shape {tokens_arr.shape}")

    h = hashlib.sha256()
    h.update(parent_hash)
    h.update(struct.pack("<I", tokens_arr.shape[0]))
    h.update(tokens_arr.tobytes())
    if extra_key is None:
        h.update(b"\x00")
    else:
        key_bytes = extra_key.encode("utf-8") if isinstance(extra_key, str) else bytes(extra_key)
        h.update(b"\x01")
        h.update(struct.pack("<I", len(key_bytes)))
        h.update(key_bytes)
    return h.digest()


def compute_hybrid_uniform_page_size(
    kv_page_size_bytes: int,
    recurrent_state_bytes: int = 0,
    min_page_size_bytes: int = 4096,
) -> int:
    """Compute a uniform page size in bytes covering KV & recurrent state slots.

    Mirrors vLLM-TPU ``_set_hybrid_uniform_page_size`` so one allocator can
    manage attention KV pages and GDN/GDP state blocks under one contract.
    """
    target = max(int(kv_page_size_bytes), int(recurrent_state_bytes), int(min_page_size_bytes))
    # Round up to multiple of min_page_size_bytes for DMA alignment.
    rem = target % min_page_size_bytes
    return target if rem == 0 else target + (min_page_size_bytes - rem)


@dataclass
class Block:
    """Physical page metadata tracked by :class:`HybridPagePool`."""

    block_id: int
    ref_count: int = 0
    block_hash: Optional[bytes] = None
    num_tokens: int = 0
    is_swa: bool = False
    is_cached: bool = False

    def reset(self) -> None:
        self.ref_count = 0
        self.block_hash = None
        self.num_tokens = 0
        self.is_swa = False
        self.is_cached = False


class BlockHashToBlockMap:
    """O(1) hash -> physical :class:`Block` map supporting duplicate entries."""

    def __init__(self) -> None:
        self._map: Dict[bytes, Union[Block, Dict[int, Block]]] = {}
        self._size: int = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, block_hash: object) -> bool:
        return block_hash in self._map

    def get_one_block(self, block_hash: bytes) -> Optional[Block]:
        """Return a matching block in O(1) time (preferring active/MRU entry)."""
        entry = self._map.get(block_hash)
        if entry is None:
            return None
        if isinstance(entry, Block):
            return entry
        # Return most recently inserted block in collision/duplicate bucket.
        return next(reversed(entry.values()))

    def insert(self, block_hash: bytes, block: Block) -> None:
        entry = self._map.get(block_hash)
        if entry is None:
            self._map[block_hash] = block
            self._size += 1
        elif isinstance(entry, Block):
            if entry.block_id == block.block_id:
                return
            self._map[block_hash] = {entry.block_id: entry, block.block_id: block}
            self._size += 1
        else:
            if block.block_id not in entry:
                entry[block.block_id] = block
                self._size += 1

    def pop(self, block_hash: bytes, block_id: int) -> Optional[Block]:
        entry = self._map.get(block_hash)
        if entry is None:
            return None
        if isinstance(entry, Block):
            if entry.block_id == block_id:
                del self._map[block_hash]
                self._size -= 1
                return entry
            return None
        removed = entry.pop(block_id, None)
        if removed is not None:
            self._size -= 1
            if len(entry) == 1:
                _, sole = next(iter(entry.items()))
                self._map[block_hash] = sole
            elif not entry:
                del self._map[block_hash]
        return removed

    def clear(self) -> None:
        self._map.clear()
        self._size = 0


@dataclass
class SWAReservation:
    """Circular SWA page reservation owned by one active sequence."""

    seq_id: int
    page_ids: List[int]
    window_size: int
    cursor: int = 0
    total_tokens: int = 0


@dataclass
class SequenceAllocation:
    """Combined page/slot allocation handle returned for a sequence."""

    seq_id: int
    kv_blocks: List[int] = field(default_factory=list)
    hit_tokens: int = 0
    last_hash: bytes = NONE_HASH
    swa_blocks: List[int] = field(default_factory=list)
    recurrent_slot: Optional[int] = None


class HybridPagePool:
    """Unified physical KV page pool with APC v1, GDN/GDP slots, and SWA rings."""

    def __init__(
        self,
        num_blocks: int,
        page_size: int = 32,
        *,
        num_recurrent_slots: int = 0,
        swa_window_size: int = 0,
        enable_prefix_caching: bool = True,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be > 0, got {num_blocks}")
        if page_size <= 0:
            raise ValueError(f"page_size must be > 0, got {page_size}")
        if num_recurrent_slots < 0:
            raise ValueError(f"num_recurrent_slots must be >= 0, got {num_recurrent_slots}")
        if swa_window_size < 0:
            raise ValueError(f"swa_window_size must be >= 0, got {swa_window_size}")

        self.num_blocks = int(num_blocks)
        self.page_size = int(page_size)
        self.num_recurrent_slots = int(num_recurrent_slots)
        self.swa_window_size = int(swa_window_size)
        self.enable_prefix_caching = bool(enable_prefix_caching)

        self.blocks: List[Block] = [Block(block_id=i) for i in range(self.num_blocks)]
        # Uncached free blocks (LIFO pop gives low IDs first after init).
        self._free_blocks: List[int] = list(range(self.num_blocks - 1, -1, -1))
        # Zero-ref cached blocks in LRU -> MRU order for O(1) eviction.
        self._cached_lru: "OrderedDict[int, Block]" = OrderedDict()
        # APC v1 flat hash map: block_hash -> Block.
        self.hash_to_block = BlockHashToBlockMap()

        # Recurrent / conv state slot pool (GDN for Qwen4, GDP for Mistral 5).
        self._free_recurrent_slots: List[int] = list(range(self.num_recurrent_slots - 1, -1, -1))
        self._seq_recurrent_slot: Dict[int, int] = {}

        # SWA circular page reservations (e.g., SWA-2048 for Muse Glimmer).
        self.swa_pages_per_seq: int = (
            math.ceil(self.swa_window_size / self.page_size) + 1 if self.swa_window_size > 0 else 0
        )
        self._swa_reservations: Dict[int, SWAReservation] = {}
        self._seq_allocs: Dict[int, SequenceAllocation] = {}

        # Telemetry counters.
        self.num_cache_hits: int = 0
        self.num_cache_misses: int = 0
        self.num_hit_tokens: int = 0
        self.num_evictions: int = 0

    # ------------------------------------------------------------------
    # Low-level KV page allocation / refcounting / LRU eviction
    # ------------------------------------------------------------------
    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks) + len(self._cached_lru)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - self.num_free_blocks

    def _evict_one_lru(self) -> Block:
        """Evict the least-recently-used zero-ref cached block."""
        if not self._cached_lru:
            raise RuntimeError("HybridPagePool out of physical KV pages")
        block_id, block = self._cached_lru.popitem(last=False)
        if block.block_hash is not None:
            self.hash_to_block.pop(block.block_hash, block_id)
        block.reset()
        self.num_evictions += 1
        return block

    def allocate_block(self, *, is_swa: bool = False) -> int:
        """Allocate one physical KV page, evicting LRU cached page if needed."""
        if self._free_blocks:
            block = self.blocks[self._free_blocks.pop()]
        else:
            block = self._evict_one_lru()
        block.reset()
        block.ref_count = 1
        block.is_swa = is_swa
        return block.block_id

    def allocate_blocks(self, count: int, *, is_swa: bool = False) -> List[int]:
        """Allocate ``count`` physical KV pages atomically (rolls back on OOM)."""
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        if count > self.num_free_blocks:
            raise RuntimeError(
                f"Cannot allocate {count} KV blocks (only {self.num_free_blocks} free/evictable)"
            )
        allocated: List[int] = []
        try:
            for _ in range(count):
                allocated.append(self.allocate_block(is_swa=is_swa))
        except Exception:
            for bid in allocated:
                self.free_block(bid)
            raise
        return allocated

    def touch(self, block_id: int) -> None:
        """Increment refcount on a block and remove it from the evictable LRU."""
        block = self.blocks[block_id]
        if block.ref_count == 0:
            self._cached_lru.pop(block_id, None)
        block.ref_count += 1

    def free_block(self, block_id: int) -> None:
        """Decrement refcount on a block; zero-ref cached blocks enter LRU."""
        block = self.blocks[block_id]
        if block.ref_count <= 0:
            raise ValueError(f"Double-free detected on block {block_id}")
        block.ref_count -= 1
        if block.ref_count == 0:
            if block.is_cached and block.block_hash is not None and not block.is_swa:
                self._cached_lru[block_id] = block
                self._cached_lru.move_to_end(block_id, last=True)
            else:
                if block.block_hash is not None:
                    self.hash_to_block.pop(block.block_hash, block_id)
                block.reset()
                self._free_blocks.append(block_id)

    # ------------------------------------------------------------------
    # APC v1 Merkle prefix caching
    # ------------------------------------------------------------------
    def cache_full_block(
        self,
        block_id: int,
        parent_hash: bytes,
        token_ids: Union[Sequence[int], np.ndarray],
        extra_key: Optional[Union[bytes, str]] = None,
    ) -> bytes:
        """Compute Merkle hash and register a completed full block in APC map."""
        if len(token_ids) != self.page_size:
            raise ValueError(
                f"Expected full block of {self.page_size} tokens, got {len(token_ids)}"
            )
        block_hash = hash_block(parent_hash, token_ids, extra_key=extra_key)
        block = self.blocks[block_id]
        if block.is_swa or not self.enable_prefix_caching:
            return block_hash

        # Replace stale hash if block previously held different content.
        if block.block_hash is not None and block.block_hash != block_hash:
            self.hash_to_block.pop(block.block_hash, block_id)

        block.block_hash = block_hash
        block.num_tokens = self.page_size
        block.is_cached = True
        self.hash_to_block.insert(block_hash, block)
        if block.ref_count == 0:
            self._cached_lru[block_id] = block
            self._cached_lru.move_to_end(block_id, last=True)
        return block_hash

    def find_longest_cache_hit(
        self,
        token_ids: Union[Sequence[int], np.ndarray],
        extra_key: Optional[Union[bytes, str]] = None,
        *,
        pin: bool = True,
        max_blocks: Optional[int] = None,
    ) -> Tuple[List[int], bytes, int]:
        """Find longest matching full-block prefix via O(1) Merkle hash lookups.

        Returns ``(hit_block_ids, last_hash, num_hit_tokens)``. Stops at the
        first cache miss. When ``pin=True`` (default), increments refcounts on
        every matched block so subsequent allocations cannot evict them.
        """
        if not self.enable_prefix_caching:
            return [], NONE_HASH, 0

        num_full_blocks = len(token_ids) // self.page_size
        if max_blocks is not None:
            num_full_blocks = min(num_full_blocks, max_blocks)

        hit_blocks: List[int] = []
        parent_hash = NONE_HASH
        for blk_idx in range(num_full_blocks):
            start = blk_idx * self.page_size
            chunk = token_ids[start : start + self.page_size]
            blk_hash = hash_block(parent_hash, chunk, extra_key=extra_key)
            block = self.hash_to_block.get_one_block(blk_hash)
            if block is None:
                self.num_cache_misses += 1
                break
            if pin:
                self.touch(block.block_id)
            hit_blocks.append(block.block_id)
            parent_hash = blk_hash
            self.num_cache_hits += 1
            self.num_hit_tokens += self.page_size

        return hit_blocks, parent_hash, len(hit_blocks) * self.page_size

    def reset_prefix_cache(self) -> int:
        """Drop all zero-ref cached blocks back to the uncached free list."""
        cleared = 0
        while self._cached_lru:
            block_id, block = self._cached_lru.popitem(last=False)
            if block.block_hash is not None:
                self.hash_to_block.pop(block.block_hash, block_id)
            block.reset()
            self._free_blocks.append(block_id)
            cleared += 1
        return cleared

    # ------------------------------------------------------------------
    # GDN / GDP recurrent & conv state slots
    # ------------------------------------------------------------------
    @property
    def num_free_recurrent_slots(self) -> int:
        return len(self._free_recurrent_slots)

    def allocate_recurrent_slot(self, seq_id: int) -> int:
        """Assign a GDN/GDP recurrent+conv state slot to ``seq_id``."""
        if seq_id in self._seq_recurrent_slot:
            return self._seq_recurrent_slot[seq_id]
        if not self._free_recurrent_slots:
            raise RuntimeError(
                f"No free recurrent state slots (capacity={self.num_recurrent_slots})"
            )
        slot = self._free_recurrent_slots.pop()
        self._seq_recurrent_slot[seq_id] = slot
        return slot

    def get_recurrent_slot(self, seq_id: int) -> Optional[int]:
        return self._seq_recurrent_slot.get(seq_id)

    def free_recurrent_slot(self, seq_id: int) -> Optional[int]:
        slot = self._seq_recurrent_slot.pop(seq_id, None)
        if slot is not None:
            self._free_recurrent_slots.append(slot)
        return slot

    # ------------------------------------------------------------------
    # SWA circular page reservation (e.g., SWA-2048 for Muse Glimmer)
    # ------------------------------------------------------------------
    def reserve_swa_pages(self, seq_id: int) -> List[int]:
        """Reserve a fixed circular ring of KV pages for SWA layers."""
        if seq_id in self._swa_reservations:
            return list(self._swa_reservations[seq_id].page_ids)
        if self.swa_pages_per_seq == 0:
            return []
        page_ids = self.allocate_blocks(self.swa_pages_per_seq, is_swa=True)
        self._swa_reservations[seq_id] = SWAReservation(
            seq_id=seq_id,
            page_ids=page_ids,
            window_size=self.swa_window_size,
        )
        return list(page_ids)

    def advance_swa_cursor(self, seq_id: int, num_tokens: int) -> Tuple[int, List[int]]:
        """Advance circular SWA write cursor and return ``(cursor, page_ids)``."""
        res = self._swa_reservations.get(seq_id)
        if res is None:
            raise KeyError(f"Sequence {seq_id} has no SWA reservation")
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
        res.total_tokens += num_tokens
        res.cursor = (res.cursor + num_tokens) % res.window_size
        return res.cursor, list(res.page_ids)

    def get_swa_reservation(self, seq_id: int) -> Optional[SWAReservation]:
        return self._swa_reservations.get(seq_id)

    def release_swa_pages(self, seq_id: int) -> None:
        res = self._swa_reservations.pop(seq_id, None)
        if res is not None:
            for bid in res.page_ids:
                self.free_block(bid)

    # ------------------------------------------------------------------
    # Combined sequence-level lifecycle helpers
    # ------------------------------------------------------------------
    def allocate_for_sequence(
        self,
        seq_id: int,
        token_ids: Union[Sequence[int], np.ndarray],
        extra_key: Optional[Union[bytes, str]] = None,
        *,
        needs_recurrent: bool = False,
        needs_swa: bool = False,
    ) -> SequenceAllocation:
        """Reuse longest APC prefix and allocate suffix + SWA + recurrent slots."""
        hit_blocks, last_hash, hit_tokens = self.find_longest_cache_hit(
            token_ids, extra_key=extra_key, pin=True
        )
        remaining = len(token_ids) - hit_tokens
        num_new_blocks = math.ceil(remaining / self.page_size) if remaining > 0 else 0
        allocated_new: List[int] = []
        swa_blocks: List[int] = []
        rec_slot: Optional[int] = None
        try:
            allocated_new = self.allocate_blocks(num_new_blocks, is_swa=False)
            if needs_swa and self.swa_pages_per_seq > 0:
                swa_blocks = self.reserve_swa_pages(seq_id)
            if needs_recurrent and self.num_recurrent_slots > 0:
                rec_slot = self.allocate_recurrent_slot(seq_id)
        except Exception:
            for bid in hit_blocks:
                self.free_block(bid)
            for bid in allocated_new:
                self.free_block(bid)
            if swa_blocks:
                self.release_swa_pages(seq_id)
            if rec_slot is not None:
                self.free_recurrent_slot(seq_id)
            raise

        alloc = SequenceAllocation(
            seq_id=seq_id,
            kv_blocks=hit_blocks + allocated_new,
            hit_tokens=hit_tokens,
            last_hash=last_hash,
            swa_blocks=swa_blocks,
            recurrent_slot=rec_slot,
        )
        self._seq_allocs[seq_id] = alloc
        return alloc

    def commit_sequence_blocks(
        self,
        seq_id: int,
        token_ids: Union[Sequence[int], np.ndarray],
        extra_key: Optional[Union[bytes, str]] = None,
    ) -> bytes:
        """Register newly completed full blocks of ``seq_id`` in the APC map."""
        alloc = self._seq_allocs.get(seq_id)
        if alloc is None:
            raise KeyError(f"Unknown sequence {seq_id}")
        start_blk = alloc.hit_tokens // self.page_size
        total_full = len(token_ids) // self.page_size
        parent_hash = alloc.last_hash
        for blk_idx in range(start_blk, min(total_full, len(alloc.kv_blocks))):
            s = blk_idx * self.page_size
            parent_hash = self.cache_full_block(
                alloc.kv_blocks[blk_idx],
                parent_hash,
                token_ids[s : s + self.page_size],
                extra_key=extra_key,
            )
            alloc.hit_tokens = (blk_idx + 1) * self.page_size
            alloc.last_hash = parent_hash
        return parent_hash

    def release_sequence(self, seq_id: int) -> None:
        """Release KV blocks, SWA reservation, and recurrent slot for ``seq_id``."""
        alloc = self._seq_allocs.pop(seq_id, None)
        if alloc is not None:
            for bid in alloc.kv_blocks:
                self.free_block(bid)
        self.release_swa_pages(seq_id)
        self.free_recurrent_slot(seq_id)

    def stats(self) -> Dict[str, int]:
        return {
            "num_blocks": self.num_blocks,
            "page_size": self.page_size,
            "free_uncached": len(self._free_blocks),
            "cached_evictable": len(self._cached_lru),
            "used_blocks": self.num_used_blocks,
            "indexed_hashes": len(self.hash_to_block),
            "recurrent_slots_used": len(self._seq_recurrent_slot),
            "recurrent_slots_free": len(self._free_recurrent_slots),
            "swa_seqs_active": len(self._swa_reservations),
            "cache_hits": self.num_cache_hits,
            "cache_misses": self.num_cache_misses,
            "hit_tokens": self.num_hit_tokens,
            "evictions": self.num_evictions,
        }


__all__ = [
    "NONE_HASH",
    "hash_block",
    "compute_hybrid_uniform_page_size",
    "Block",
    "BlockHashToBlockMap",
    "SWAReservation",
    "SequenceAllocation",
    "HybridPagePool",
]
