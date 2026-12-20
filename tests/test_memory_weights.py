"""Unit & parity tests for trill.memory and trill.weights."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from trill.memory import (
    NONE_HASH,
    STRP_MAGIC,
    STRP_VERSION,
    BlockHashToBlockMap,
    HeatTable,
    HybridPagePool,
    PLEHostTable,
    Qwen4NGramHasher,
    RowCache,
    TieredExpertManager,
    UploadOp,
    coalesce,
    compute_hybrid_uniform_page_size,
    detect_host_ram_bytes,
    fibonacci_hash_set,
    hash_block,
    load_strp_profile,
    safe_host_budget_bytes,
    shift_right_ignore_eos,
)
from trill.weights import (
    TRILL_MAGIC,
    LoadedCheckpoint,
    QuantizedLinear,
    compute_hessian,
    decode_e8m0_to_f32,
    dequant_fp8_b128,
    dequant_muse_int4_g256,
    dequant_mxfp4_e8m0,
    dequant_numpy,
    dequant_nvfp4_g16,
    detect_model_arch,
    load_hf_checkpoint,
    load_trill_checkpoint,
    pack_int2_uint32,
    pack_int4_uint32,
    quantize_int8_row,
    quantize_w2_g128,
    quantize_w4_g128,
    save_trill_checkpoint,
    stream_fp8_b128_to_w4_g128,
    unpack_int2_uint32,
    unpack_int4_uint32,
)


# ---------------------------------------------------------------------------
# Helpers: Pure-Python safetensors writer (supports BF16 & F8_E4M3 cleanly)
# ---------------------------------------------------------------------------
def _write_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    """Write a valid safetensors file with explicit dtype tags (e.g. 'F8_E4M3', 'BF16')."""
    header = {}
    blobs = []
    offset = 0
    for name, (arr, st_dtype) in tensors.items():
        c = np.ascontiguousarray(arr)
        raw = c.tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _encode_f32_to_fp8_e4m3_u8(x: np.ndarray) -> np.ndarray:
    """Nearest-value encoder into OCP FP8 E4M3FN bytes (for synthetic test data)."""
    from trill.memory.ple_host import FP8_E4M3FN_LUT

    valid = FP8_E4M3FN_LUT.copy()
    valid[np.isnan(valid)] = 1e9  # prevent NaN selection
    flat = np.asarray(x, dtype=np.float32).ravel()
    idx = np.argmin(np.abs(flat[:, None] - valid[None, :]), axis=1).astype(np.uint8)
    return idx.reshape(x.shape)


# ---------------------------------------------------------------------------
# 1. APC v1 Merkle Prefix Cache + HybridPagePool
# ---------------------------------------------------------------------------
class TestHybridPagePool:
    def test_none_hash_and_merkle_chaining(self):
        assert NONE_HASH == hashlib.sha256(b"trill-none-hash").digest()
        h0 = hash_block(NONE_HASH, [1, 2, 3, 4])
        h0_dup = hash_block(NONE_HASH, np.array([1, 2, 3, 4], dtype=np.int64))
        assert h0 == h0_dup

        h_extra_none = hash_block(NONE_HASH, [1, 2, 3, 4], extra_key=None)
        h_extra_empty = hash_block(NONE_HASH, [1, 2, 3, 4], extra_key=b"")
        h_extra_a = hash_block(NONE_HASH, [1, 2, 3, 4], extra_key="adapter-a")
        assert h0 == h_extra_none
        assert h_extra_none != h_extra_empty
        assert h_extra_empty != h_extra_a

        h1_a = hash_block(h0, [5, 6, 7, 8])
        h1_b = hash_block(h_extra_a, [5, 6, 7, 8])
        assert h1_a != h1_b

    def test_prefix_hit_miss_pin_and_lru_eviction(self):
        pool = HybridPagePool(num_blocks=4, page_size=4, enable_prefix_caching=True)

        seq_a = [10, 11, 12, 13, 20, 21, 22, 23, 30, 31]
        alloc_a = pool.allocate_for_sequence(1, seq_a)
        assert alloc_a.hit_tokens == 0
        assert len(alloc_a.kv_blocks) == 3  # 2 full + 1 partial
        pool.commit_sequence_blocks(1, seq_a)
        pool.release_sequence(1)
        assert pool.num_free_blocks == 4

        # Prefix hit on first 2 full blocks, miss on 3rd block.
        seq_b = [10, 11, 12, 13, 20, 21, 22, 23, 99, 98, 97, 96]
        hit_ids, last_h, hit_toks = pool.find_longest_cache_hit(seq_b, pin=True)
        assert hit_toks == 8
        assert hit_ids == alloc_a.kv_blocks[:2]
        assert last_h != NONE_HASH
        # Unpin both hit blocks (order: hit_ids[0] becomes LRU, hit_ids[1] MRU).
        for bid in hit_ids:
            pool.free_block(bid)

        # Fill remaining 2 free blocks, then force 1 LRU eviction -> evicts hit_ids[0].
        b_new1 = pool.allocate_block()
        b_new2 = pool.allocate_block()
        assert pool.num_free_blocks == 2
        # Touch hit_ids[0] so hit_ids[1] becomes the oldest LRU victim!
        pool.touch(hit_ids[0])
        pool.free_block(hit_ids[0])

        b_evicted = pool.allocate_block()
        assert b_evicted == hit_ids[1]
        assert pool.num_evictions == 1

        # Now only block 0 hits in APC!
        hit2, _, hit_toks2 = pool.find_longest_cache_hit(seq_b, pin=False)
        assert hit_toks2 == 4
        assert hit2 == [hit_ids[0]]

        pool.free_block(b_new1)
        pool.free_block(b_new2)
        pool.free_block(b_evicted)
        assert pool.reset_prefix_cache() == 1

    def test_block_hash_map_duplicates(self):
        pool = HybridPagePool(num_blocks=2, page_size=2)
        m = BlockHashToBlockMap()
        h = hash_block(NONE_HASH, [1, 2])
        m.insert(h, pool.blocks[0])
        m.insert(h, pool.blocks[1])
        assert len(m) == 2
        assert m.get_one_block(h) is pool.blocks[1]
        m.pop(h, 1)
        assert len(m) == 1
        assert m.get_one_block(h) is pool.blocks[0]

    def test_hybrid_recurrent_slots_and_swa_ring(self):
        uniform = compute_hybrid_uniform_page_size(kv_page_size_bytes=8192, recurrent_state_bytes=61440)
        assert uniform % 4096 == 0 and uniform >= 61440

        pool = HybridPagePool(
            num_blocks=30,
            page_size=256,
            num_recurrent_slots=2,
            swa_window_size=2048,
        )
        assert pool.swa_pages_per_seq == 9  # ceil(2048 / 256) + 1

        alloc1 = pool.allocate_for_sequence(1, [1] * 300, needs_recurrent=True, needs_swa=True)
        alloc2 = pool.allocate_for_sequence(2, [2] * 300, needs_recurrent=True, needs_swa=True)
        assert alloc1.recurrent_slot != alloc2.recurrent_slot
        assert len(alloc1.swa_blocks) == 9
        assert pool.num_free_recurrent_slots == 0

        # Exhausting recurrent slots raises cleanly.
        with pytest.raises(RuntimeError):
            pool.allocate_recurrent_slot(3)

        cur, _ = pool.advance_swa_cursor(1, 2050)
        assert cur == 2050 % 2048

        pool.release_sequence(1)
        assert pool.num_free_recurrent_slots == 1
        stats = pool.stats()
        assert stats["swa_seqs_active"] == 1
        assert stats["recurrent_slots_used"] == 1


# ---------------------------------------------------------------------------
# 2. Maya HeatTable + STRP v1 + TieredExpertManager
# ---------------------------------------------------------------------------
class TestHeatTableAndTieredExperts:
    def test_heat_decay_and_renormalization(self):
        ht = HeatTable(n_layers=2, n_experts=8, decay=0.5, margin=1.0, insert_cap=2)
        ht.touch(0, 3, weight=4.0)
        assert math.isclose(ht.raw_heat(0, 3), 4.0, rel_tol=1e-9)
        assert ht.heat(0, 3) == 64  # 4.0 * 16.0

        ht.tick()
        assert math.isclose(ht.raw_heat(0, 3), 2.0, rel_tol=1e-9)
        assert ht.heat(0, 3) == 32

        # Force scale_ past 1e30 renormalization threshold.
        ht_fast = HeatTable(n_layers=1, n_experts=4, decay=0.1)
        ht_fast.touch(0, 0, weight=100.0)
        ht_fast.touch(0, 1, weight=50.0)
        for _ in range(35):
            ht_fast.tick()
        assert ht_fast.renorm_count >= 1
        assert ht_fast.scale_ < 1e30
        assert math.isclose(
            ht_fast.raw_heat(0, 0), 2.0 * ht_fast.raw_heat(0, 1), rel_tol=1e-6
        )

    def test_hysteresis_insert_cap_and_lru_window_victim(self):
        ht = HeatTable(n_layers=1, n_experts=10, decay=1.0, margin=1.5, insert_cap=2, lru_window=2)
        # hot must satisfy hot >= cold + 16.0 * margin = cold + 24.0
        assert not ht.swap_ok(hot=43.0, cold=20.0, layer=0)
        assert ht.swap_ok(hot=44.0, cold=20.0, layer=0)
        ht.record_swap(0)
        ht.record_swap(0)
        assert not ht.swap_ok(hot=1000.0, cold=0.0, layer=0)  # capped at insert_cap=2
        ht.tick(reset_swaps=True)
        assert ht.swap_ok(hot=44.0, cold=20.0, layer=0)

        # Build resident slots with distinct ticks and heats:
        #   expert 0: tick 1, heat 10   (in window, higher heat)
        #   expert 1: tick 2, heat 1    (in window, lowest heat -> VICTIM!)
        #   expert 2: tick 5, heat 0.1  (NOT in oldest-2 window!)
        ht2 = HeatTable(n_layers=1, n_experts=4, decay=1.0, lru_window=2)
        ht2.tick_count = 1
        ht2.touch(0, 0, weight=10.0)
        ht2.tick_count = 2
        ht2.touch(0, 1, weight=1.0)
        ht2.tick_count = 5
        ht2.touch(0, 2, weight=0.1)
        victim = ht2.lru_window_victim(0, [(0, 0), (1, 1), (2, 2)], window=2)
        assert victim == (1, 1)

        # Tie-break lowest heat by oldest tick.
        ht3 = HeatTable(n_layers=1, n_experts=3, decay=1.0, lru_window=2)
        ht3.tick_count = 3
        ht3.touch(0, 0, weight=2.0)
        ht3.tick_count = 1
        ht3.touch(0, 1, weight=2.0)
        assert ht3.lru_window_victim(0, [(0, 0), (1, 1)], window=2) == (1, 1)

    def test_coalesce_adjacent_runs(self):
        ops = [
            UploadOp(layer=0, dst=1024, src=4096, nbytes=1024, ev=2),
            UploadOp(layer=0, dst=0, src=3072, nbytes=1024, ev=1),      # merges with dst=1024!
            UploadOp(layer=0, dst=4096, src=9000, nbytes=512, ev=3),     # gap -> separate run
            UploadOp(layer=1, dst=0, src=0, nbytes=1024, ev=4),          # different layer
        ]
        runs = coalesce(ops)
        assert len(runs) == 3
        assert runs[0].layer == 0 and runs[0].dst == 0 and runs[0].src == 3072
        assert runs[0].nbytes == 2048 and runs[0].count == 2
        assert runs[1].layer == 0 and runs[1].dst == 4096
        assert runs[2].layer == 1 and runs[2].dst == 0

    def test_strp_v1_roundtrip_and_doubling_schedule(self, tmp_path: Path):
        ht = HeatTable(n_layers=2, n_experts=6, decay=0.99, warmup_steps=4)
        ht.touch(0, 2, weight=10.0)
        ht.touch(1, 5, weight=25.0)
        ht.touch(0, 0, weight=1.0)

        profile = tmp_path / "profile.strp"
        for _ in range(3):
            ht.tick()
            assert not ht.maybe_persist(profile, slots=2)
        ht.tick()
        assert ht.maybe_persist(profile, slots=2)  # step 4 == warmup_steps

        hdr, pairs = load_strp_profile(profile)
        assert hdr.magic == STRP_MAGIC
        assert hdr.version == STRP_VERSION
        assert hdr.n_layers == 2 and hdr.n_experts == 6 and hdr.slots == 2
        assert pairs[:3] == [(1, 5), (0, 2), (0, 0)]

        # Doubling schedule: next save at step 8, not 5..7.
        for _ in range(3):
            ht.tick()
            assert not ht.maybe_persist(profile, slots=2)
        ht.tick()
        assert ht.maybe_persist(profile, slots=2)  # step 8

        # Seed a fresh HeatTable from STRP and verify ordering preserved.
        ht_new = HeatTable(n_layers=2, n_experts=6)
        ht_new.load_strp(profile)
        assert ht_new.raw_heat(1, 5) > ht_new.raw_heat(0, 2) > ht_new.raw_heat(0, 0)

    def test_tiered_expert_manager_static_slots_and_promotion(self):
        assert detect_host_ram_bytes() > 0
        assert safe_host_budget_bytes(1.0) > 0

        mgr = TieredExpertManager(
            n_layers=2,
            n_experts=6,
            hot_slots_per_layer=2,
            expert_shape=(8, 16),
            expert_dtype=np.uint8,
            scale_shape=(8, 2),
            scale_dtype=np.uint8,
            heat_table=HeatTable(2, 6, decay=1.0, margin=1.0, insert_cap=4, lru_window=2),
            seg_cap_bytes=256,
            prefer_jax=True,
        )
        for l in range(2):
            for e in range(6):
                mgr.set_host_expert(
                    l,
                    e,
                    np.full((8, 16), l * 10 + e, dtype=np.uint8),
                    np.full((8, 2), e + 1, dtype=np.uint8),
                )
        num_segs = mgr.pin_host_segments()
        assert num_segs >= 2
        assert mgr.warmup_fill() == 4  # 2 layers * 2 slots

        orig_shape = mgr.slot_weights.shape
        # Warm resident experts lightly, blast cold expert 5 heavily.
        mgr.observe_routing(0, [0, 1], weights=[1.0, 1.0], enqueue_misses=False)
        misses = mgr.observe_routing(0, [5, 5, 5, 5], weights=[2.0, 2.0, 2.0, 2.0], enqueue_misses=True)
        assert misses == [5, 5, 5, 5]
        promos = mgr.flush_promotions()
        assert len(promos) >= 1
        assert mgr.slot_weights.shape == orig_shape  # STATIC shape preserved!
        sm = mgr.get_slot_map_numpy()
        slot_of_5 = int(sm[0, 5])
        assert 0 <= slot_of_5 < 2
        assert int(np.asarray(mgr.slot_weights)[0, slot_of_5, 0, 0]) == 5
        assert mgr.stats()["promotions"] >= 1
        assert "slot_map" in mgr.to_pytree_dict()


# ---------------------------------------------------------------------------
# 3. Qwen4 PLE SplitMix64 Bit-Exact Parity + Basalt 8-Way LRU RowCache
# ---------------------------------------------------------------------------
def _ref_splitmix64(v: int) -> int:
    m = (1 << 64) - 1
    v = (v + 0x9E3779B97F4A7C15) & m
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & m
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & m
    return (v ^ (v >> 31)) & m


def _ref_is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def _ref_nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _ref_is_prime(p):
            p += 1
    return p


def _ref_qwen4_ngram_ids(
    token_ids: list[list[int]],
    prev_tokens: list[list[int]] | None = None,
    *,
    vocab_size: int = 248320,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    base: int = 10_000_000,
    seed: int = 1234,
    eos_id: int = 248044,
    ple_layer_index: int = 0,
) -> np.ndarray:
    """Line-by-line pure-Python reference matching modeling_qwen4_moe.py."""
    m64 = (1 << 64) - 1
    gamma = 0x9E3779B97F4A7C15
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(vocab_size, 1)) // 2)
    base_seed = seed + 10007 * ple_layer_index
    mults = [2 * (_ref_splitmix64((base_seed + gamma * (i + 1)) & m64) % half_bound) + 1 for i in range(ngram_size)]
    n_heads = (ngram_size - 1) * heads_per_ngram
    sizes = [_ref_nth_prime_after(base - 1, ple_layer_index * n_heads + h + 1) for h in range(n_heads)]
    offsets = []
    tot = 0
    for s in sizes:
        offsets.append(tot)
        tot += s

    ctx_len = ngram_size - 1
    bsz = len(token_ids)
    seq_len = len(token_ids[0])
    out = np.zeros((bsz, seq_len, n_heads), dtype=np.int64)
    for b in range(bsz):
        prev = prev_tokens[b] if prev_tokens is not None else [eos_id] * ctx_len
        hist = list(prev) + list(token_ids[b])
        for t in range(seq_len):
            hp = t + ctx_len
            # Gather context stopping at EOS boundaries.
            shifted = [hist[hp]]
            hit_eos = False
            for s in range(1, ngram_size):
                if hit_eos or hist[hp - s] == eos_id:
                    hit_eos = True
                    shifted.append(eos_id)
                else:
                    shifted.append(hist[hp - s])
            for ng in range(2, ngram_size + 1):
                mixed = shifted[0] * mults[0]
                for p in range(1, ng):
                    mixed ^= shifted[p] * mults[p]
                s_idx = (ng - 2) * heads_per_ngram
                for h in range(s_idx, s_idx + heads_per_ngram):
                    out[b, t, h] = (mixed % sizes[h]) + offsets[h]
    return out


class TestPLEAndRowCache:
    def test_qwen4_ngram_bit_exact_parity(self):
        hasher = Qwen4NGramHasher()
        # Exact Qwen4-35B-A3B 128-shard geometry: [1250028, 128]
        assert hasher.ngram_heads == 16
        assert hasher.head_dim == 128
        assert hasher.padded_vocab_size % 512 == 0
        assert hasher.shard_size == 1250028

        tokens = [
            [42, 100, 248044, 7, 8, 9, 10, 248044, 248044, 55],
            [1, 2, 3, 4, 5, 6, 248044, 99, 100, 101],
        ]
        got, _ = hasher.compute_ngram_ids(tokens)
        ref = _ref_qwen4_ngram_ids(tokens)
        np.testing.assert_array_equal(got, ref)

        # Streaming decode parity: prefill [0:4], then decode 1 token at a time!
        got_p, prev = hasher.compute_ngram_ids(np.array(tokens)[:, :4])
        chunks = [got_p]
        for t in range(4, len(tokens[0])):
            g_t, prev = hasher.compute_ngram_ids(np.array(tokens)[:, t : t + 1], prev_tokens=prev)
            chunks.append(g_t)
        np.testing.assert_array_equal(np.concatenate(chunks, axis=1), ref)

        # Packed seq_idx boundary reset check
        sidx = np.array([[0, 0, 0, 0, 1, 1, 1, 1]])
        tok_pack = np.array([[10, 20, 30, 40, 50, 60]])
        shifted = shift_right_ignore_eos(tok_pack, shift=1, eos_token_id=248044, seq_idx=sidx[:, -6:])
        assert int(shifted[0, 0]) == 248044  # start of sequence

    def test_basalt_8way_lru_row_cache(self):
        # Single set (num_sets=1, WAYS=8) so every distinct row collides and exercises LRU!
        cache = RowCache(max_rows=8, row_bytes=16)
        assert cache.num_sets == 1 and cache.WAYS == 8
        assert cache.allocated_blocks == 0  # Lazy 4096-row block allocation!

        for r in range(8):
            cache.put(r, np.full(16, r, dtype=np.uint8))
        assert cache.allocated_blocks == 1
        assert cache.evictions == 0

        # Touch row 0 so it becomes MRU; row 1 becomes LRU victim.
        hit = cache.get(0)
        assert hit is not None and int(hit[0]) == 0
        # Insert row 8 -> evicts row 1!
        cache.put(8, np.full(16, 8, dtype=np.uint8))
        assert cache.evictions == 1
        assert cache.get(1) is None
        assert cache.get(0) is not None
        assert cache.get(8) is not None
        assert fibonacci_hash_set(12345, 1024) == fibonacci_hash_set(12345, 1024)

    def test_ple_host_table_fp8_and_int4(self):
        hasher = Qwen4NGramHasher(
            vocab_size=256,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=100,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=4,
            embed_dim=64,  # 4 heads * 16 dim
            eos_token_id=2,
        )
        rng = np.random.default_rng(7)
        # FP8 table
        shard_size = hasher.shard_size
        fp8_shards = [
            _encode_f32_to_fp8_e4m3_u8(rng.normal(0, 0.5, size=(shard_size, hasher.head_dim)))
            for _ in range(4)
        ]
        table_fp8 = PLEHostTable(
            shards=fp8_shards, hasher=hasher, storage_format="fp8_e4m3", weight_scale=0.25, cache_rows=64
        )
        emb = table_fp8.gather_step_embeddings([5, 6, 7, 8])
        assert emb.shape == (4, 64)
        assert emb.flags["C_CONTIGUOUS"]
        # Second call hits RowCache 100%
        hits_before = table_fp8.cache.hits
        emb2 = table_fp8.gather_step_embeddings([5, 6, 7, 8])
        assert table_fp8.cache.hits > hits_before
        np.testing.assert_array_equal(emb, emb2)

        # Packed INT4 table (~10.6 GiB mode)
        i4_shards = [
            rng.integers(0, 256, size=(shard_size, hasher.head_dim // 2), dtype=np.uint8)
            for _ in range(4)
        ]
        scales = [np.full((shard_size,), 0.1, dtype=np.float16) for _ in range(4)]
        offsets = [np.full((shard_size,), -8.0, dtype=np.float16) for _ in range(4)]
        table_i4 = PLEHostTable(
            shards=i4_shards,
            hasher=hasher,
            storage_format="int4_packed",
            row_scales=scales,
            row_offsets=offsets,
            cache_rows=64,
        )
        emb_i4 = table_i4.gather_step_embeddings([5, 6, 7, 8], as_float32=True)
        assert emb_i4.shape == (4, 64)
        assert np.all(np.isfinite(emb_i4))


# ---------------------------------------------------------------------------
# 4. Basalt Calibrated GPTQ + Streaming FP8->W4 + Kernel Parity
# ---------------------------------------------------------------------------
class TestQuantizer:
    def test_pack_unpack_uint32_roundtrip(self):
        rng = np.random.default_rng(0)
        q4 = rng.integers(0, 16, size=(256, 64), dtype=np.uint8)
        p4 = pack_int4_uint32(q4)
        assert p4.dtype == np.uint32 and p4.shape == (32, 64)
        np.testing.assert_array_equal(unpack_int4_uint32(p4), q4)

        q2 = rng.integers(0, 4, size=(256, 64), dtype=np.uint8)
        p2 = pack_int2_uint32(q2)
        assert p2.dtype == np.uint32 and p2.shape == (16, 64)
        np.testing.assert_array_equal(unpack_int2_uint32(p2), q2)

    def test_damped_cholesky_gptq_beats_rtn_on_correlated_inputs(self):
        rng = np.random.default_rng(42)
        n, k, m = 64, 256, 512
        # Build strongly correlated activations X so Hessian error propagation shines!
        z = rng.standard_normal((m, k))
        mix = rng.standard_normal((k, k)) * 0.12 + np.eye(k) * 0.8
        # Inject high-energy outlier channels like real LLM hidden states.
        col_scale = np.ones(k)
        col_scale[::16] = 8.0
        x = (z @ mix) * col_scale[None, :]
        w = rng.standard_normal((n, k)).astype(np.float32) * 0.5
        h = compute_hessian(x)

        y_ref = x @ w.T
        for quant_fn, kwargs in (
            (quantize_w4_g128, {"symmetric": True}),
            (quantize_w2_g128, {"symmetric": False}),
        ):
            ql_rtn = quant_fn(w, hessian=None, use_gptq=False, weighted_scales=False, **kwargs)
            ql_gptq = quant_fn(w, hessian=h, use_gptq=True, weighted_scales=True, damp=0.01, **kwargs)
            mse_rtn = float(np.mean((y_ref - x @ dequant_numpy(ql_rtn).T) ** 2))
            mse_gptq = float(np.mean((y_ref - x @ dequant_numpy(ql_gptq).T) ** 2))
            assert mse_gptq < mse_rtn * 0.85, f"{quant_fn.__name__}: GPTQ {mse_gptq} vs RTN {mse_rtn}"

    def test_quantized_linear_parity_with_kernel_dequant(self):
        import jax.numpy as jnp
        from trill.kernels.quant_matmul import dequantize_weight

        rng = np.random.default_rng(123)
        w = rng.standard_normal((64, 256)).astype(np.float32)
        for ql in (
            quantize_w4_g128(w, symmetric=True, use_gptq=False, use_jax=True),
            quantize_w4_g128(w, symmetric=False, use_gptq=False, use_jax=True),
            quantize_w2_g128(w, symmetric=False, use_gptq=False, use_jax=True),
            quantize_int8_row(w, use_jax=True),
        ):
            deq_np = dequant_numpy(ql)
            deq_jax = np.asarray(dequantize_weight(ql, dtype=jnp.float32))
            np.testing.assert_allclose(deq_np, deq_jax, rtol=1e-5, atol=1e-5)

    def test_stream_fp8_b128_to_w4_g128_matches_full(self):
        rng = np.random.default_rng(9)
        w_f32 = rng.standard_normal((256, 256)).astype(np.float32) * 0.4
        sc_inv = np.full((2, 2), 0.1, dtype=np.float32)
        w_fp8 = _encode_f32_to_fp8_e4m3_u8(w_f32 / 0.1)

        ql_stream = stream_fp8_b128_to_w4_g128(w_fp8, sc_inv, chunk_rows=128)
        w_deq = dequant_fp8_b128(w_fp8, sc_inv, block_size=128)
        ql_full = quantize_w4_g128(w_deq, hessian=None, use_gptq=False, weighted_scales=False)
        np.testing.assert_array_equal(ql_stream.weight, ql_full.weight)
        np.testing.assert_allclose(ql_stream.scale, ql_full.scale, atol=1e-6)

    def test_mxfp4_nvfp4_muse_int4_decoders(self):
        # MXFP4 E8M0: code 0x21 -> lo=1 (0.5), hi=2 (1.0), scale byte 127 -> 2^0 = 1.0
        w_u8 = np.full((2, 16), 0x21, dtype=np.uint8)
        s_e8m0 = np.full((2, 1), 127, dtype=np.uint8)
        assert float(decode_e8m0_to_f32(np.array([128], dtype=np.uint8))[0]) == 2.0
        dq_mx = dequant_mxfp4_e8m0(w_u8, s_e8m0)
        assert dq_mx.shape == (2, 32)
        assert float(dq_mx[0, 0]) == 0.5 and float(dq_mx[0, 1]) == 1.0

        # NVFP4 g16: scale byte 0x38 (FP8 E4M3 = 1.0), global_scale = 2.0
        s_fp8 = np.full((2, 2), 0x38, dtype=np.uint8)
        dq_nv = dequant_nvfp4_g16(w_u8, s_fp8, global_scale=2.0)
        assert float(dq_nv[0, 0]) == 1.0 and float(dq_nv[0, 1]) == 2.0

        # Muse INT4 g256: q_even=1, q_odd=2, offset=-1.0, scale=0.5 -> (0.0, 0.5)
        w_muse = np.full((2, 128), 0x21, dtype=np.uint8)
        sc_m = np.full((2, 1), 0.5, dtype=np.float16)
        off_m = np.full((2, 1), -1.0, dtype=np.float16)
        dq_m = dequant_muse_int4_g256(w_muse, sc_m, off_m)
        assert float(dq_m[0, 0]) == 0.0 and float(dq_m[0, 1]) == 0.5


# ---------------------------------------------------------------------------
# 5. Streaming HF Safetensors Loader + .trill Checkpoint Cache
# ---------------------------------------------------------------------------
class TestLoaderAndTrillCache:
    def test_load_muse_glimmer_int4_and_trill_roundtrip(self, tmp_path: Path):
        model_dir = tmp_path / "Muse-Glimmer-1.5-30B-INT4"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "muse_glimmer", "final_logit_softcapping": 20.0})
        )
        _write_safetensors(
            model_dir / "model-00001-of-00001.safetensors",
            {
                "model.layers.0.mlp.gate_proj.weight_packed": (
                    np.full((4, 128), 0x31, dtype=np.uint8),
                    "U8",
                ),
                "model.layers.0.mlp.gate_proj.weight_scale": (
                    np.full((4, 1), 0.25, dtype=np.float16),
                    "F16",
                ),
                "model.layers.0.mlp.gate_proj.weight_offset": (
                    np.full((4, 1), -2.0, dtype=np.float16),
                    "F16",
                ),
                "model.layers.0.input_layernorm.weight": (
                    np.ones((16,), dtype=np.float32),
                    "F32",
                ),
            },
        )
        assert detect_model_arch(model_dir) == "muse_glimmer"
        ckpt = load_hf_checkpoint(model_dir, drop_cache=False)
        assert ckpt.arch == "muse_glimmer"
        ql = ckpt.tensors["model.layers.0.mlp.gate_proj.weight"]
        assert isinstance(ql, QuantizedLinear) and ql.scheme == "muse_int4_g256"
        assert ql.out_features == 4 and ql.in_features == 256

        # .trill roundtrip (both mmap=True and mmap=False)
        trill_path = tmp_path / "muse.trill"
        save_trill_checkpoint(trill_path, ckpt)
        assert trill_path.read_bytes()[:8] == TRILL_MAGIC
        for use_mmap in (True, False):
            reloaded = load_trill_checkpoint(trill_path, mmap=use_mmap)
            assert reloaded.arch == "muse_glimmer"
            rql = reloaded.tensors["model.layers.0.mlp.gate_proj.weight"]
            assert isinstance(rql, QuantizedLinear) and rql.scheme == "muse_int4_g256"
            np.testing.assert_array_equal(rql.weight, ql.weight)
            np.testing.assert_array_equal(rql.scale, ql.scale)
            np.testing.assert_array_equal(rql.offset, ql.offset)

    def test_load_qwen4_fp8_streaming(self, tmp_path: Path):
        model_dir = tmp_path / "Qwen4-35B-A3B-FP8"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen4_moe",
                    "text_config": {
                        "model_type": "qwen4_moe_text",
                        "vocab_size": 256,
                        "ple_layer_ids": [2],
                        "ngram_size": 3,
                        "heads_per_ngram": 2,
                        "ngram_vocab_size_base": 100,
                        "make_ngram_vocab_size_divisible_by": 16,
                        "ple_embed_dim": 64,
                        "eos_token_id": [2],
                    },
                }
            )
        )
        # Shard 1: expert FP8 + scale_inv + dense + MTP
        _write_safetensors(
            model_dir / "model-00001-of-00002.safetensors",
            {
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": (
                    np.full((128, 128), 0x38, dtype=np.uint8),
                    "F8_E4M3",
                ),
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": (
                    np.full((1, 1), 0.125, dtype=np.float32),
                    "F32",
                ),
                "model.language_model.layers.0.input_layernorm.weight": (
                    np.ones((64,), dtype=np.float32),
                    "F32",
                ),
                "mtp.layers.0.norm.weight": (np.ones((64,), dtype=np.float32), "F32"),
            },
        )
        # Shard 2: 2 PLE shards + global weight_scale
        _write_safetensors(
            model_dir / "model-00002-of-00002.safetensors",
            {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
                    np.full((300, 16), 0x38, dtype=np.uint8),
                    "F8_E4M3",
                ),
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": (
                    np.full((300, 16), 0x38, dtype=np.uint8),
                    "F8_E4M3",
                ),
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": (
                    np.array([0x3E80], dtype=np.uint16),  # BF16 0.25
                    "BF16",
                ),
            },
        )
        assert detect_model_arch(model_dir) == "qwen4"
        ckpt = load_hf_checkpoint(model_dir, expert_scheme="w4_g128", drop_cache=False)
        exp = ckpt.tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"]
        assert isinstance(exp, QuantizedLinear) and exp.scheme == "w4_g128"
        assert exp.weight.dtype == np.uint32 and exp.weight.shape == (16, 128)
        assert "mtp.layers.0.norm.weight" in ckpt.mtp_weights
        assert ckpt.ple_table is not None
        assert math.isclose(ckpt.ple_table.weight_scale, 0.25, rel_tol=1e-4)
        emb = ckpt.ple_table.gather_step_embeddings([10, 11, 12])
        assert emb.shape == (3, 64)

    def test_load_mistral5_mxfp4_streaming(self, tmp_path: Path):
        model_dir = tmp_path / "NemoChonk-Nano-95B-A7B-Preview"
        model_dir.mkdir()
        (model_dir / "params.json").write_text(
            json.dumps(
                {
                    "dim": 64,
                    "num_householder": 3,
                    "shortcut_moe_pos1": True,
                    "experts_fake_quant": "mxfp4",
                }
            )
        )
        tensors = {
            "layers.5.attention.wq.weight": (np.ones((64, 64), dtype=np.float32), "F32"),
            "mtp.layers.0.norm.weight": (np.ones((64,), dtype=np.float32), "F32"),
        }
        for e in range(4):
            tensors[f"layers.5.experts.{e}.w1.weight"] = (
                np.full((32, 32), e + 1, dtype=np.uint8),
                "U8",
            )
            tensors[f"layers.5.experts.{e}.w1.weight_scale"] = (
                np.full((32, 2), 127, dtype=np.uint8),
                "U8",
            )
            tensors[f"layers.5.experts.{e}.w2.weight"] = (
                np.full((16, 16), e + 2, dtype=np.uint8),
                "U8",
            )
            tensors[f"layers.5.experts.{e}.w2.weight_scale"] = (
                np.full((16, 1), 127, dtype=np.uint8),
                "U8",
            )
        _write_safetensors(model_dir / "consolidated.00001.safetensors", tensors)
        assert detect_model_arch(model_dir) == "mistral5"
        ckpt = load_hf_checkpoint(model_dir, hot_slots_per_layer=2, drop_cache=False)
        assert ckpt.expert_tier is not None
        assert ckpt.expert_tier.n_layers == 1 and ckpt.expert_tier.n_experts == 4
        assert ckpt.expert_tier.hot_slots_per_layer == 2
        assert "mtp.layers.0.norm.weight" in ckpt.mtp_weights
        assert "layers.5.attention.wq.weight" in ckpt.tensors
