"""Tests for Mistral 5 Nano packed 4-bit host expert pool, pinned_host DMA staging, and P2 loader hygiene."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.models.mistral5_turbo import (
    Mistral5TurboEngine,
    ZeroDropExpertTier,
    _make_pinned_sharding,
    _mxfp4_to_f32_np,
    _stage_to_device,
    pack_int4_to_u8_np,
    unpack_u8_to_int4_jax,
)


def _make_dummy_tier(
    *,
    packed: bool = True,
    n_layers: int = 1,
    n_experts: int = 16,
    hot_slots: int = 12,
    g1: int = 2,
    out1: int = 16,
    g2: int = 2,
    out2: int = 8,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)
    w1_i8 = rng.integers(-8, 8, size=(n_layers, n_experts, g1, 4, out1), dtype=np.int8)
    w2_i8 = rng.integers(-8, 8, size=(n_layers, n_experts, g2, 4, out2), dtype=np.int8)
    s1 = rng.uniform(0.01, 1.0, size=(n_layers, n_experts, g1, out1)).astype(np.float32)
    s2 = rng.uniform(0.01, 1.0, size=(n_layers, n_experts, g2, out2)).astype(np.float32)
    hw1 = pack_int4_to_u8_np(w1_i8) if packed else w1_i8
    hw2 = pack_int4_to_u8_np(w2_i8) if packed else w2_i8
    tier = ZeroDropExpertTier(
        n_layers=n_layers,
        n_experts=n_experts,
        hot_slots=hot_slots,
        expert_format="w4_g32",
        host_w1=hw1,
        host_s1=s1,
        host_w2=hw2,
        host_s2=s2,
    )
    return tier, w1_i8, s1, w2_i8, s2


def test_pack_unpack_exhaustive_all_256_pairs() -> None:
    """Every (lo, hi) pair in [-8..7] x [-8..7] must round-trip with 0 bit errors and 2x compression."""
    vals = np.arange(-8, 8, dtype=np.int8)
    lo, hi = np.meshgrid(vals, vals, indexing="ij")
    pairs = np.stack([lo, hi], axis=-1).reshape(256, 2)  # [256, 2]

    packed = pack_int4_to_u8_np(pairs)
    assert packed.dtype == np.uint8
    assert packed.shape == (256, 1)
    assert packed.nbytes * 2 == pairs.nbytes

    unpacked = unpack_u8_to_int4_jax(jnp.asarray(packed))
    assert unpacked.dtype == jnp.int4
    assert unpacked.shape == pairs.shape
    np.testing.assert_array_equal(np.asarray(unpacked, dtype=np.int8), pairs)


@pytest.mark.parametrize(
    "shape",
    [
        (4, 24, 32, 256),
        (2, 128, 32, 768),
        (1, 24, 32, 4096),
    ],
)
def test_pack_unpack_realistic_mistral5_shapes(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(42)
    arr = rng.integers(-8, 8, size=shape, dtype=np.int8)
    packed = pack_int4_to_u8_np(arr)
    assert packed.dtype == np.uint8
    assert packed.shape == (*shape[:-1], shape[-1] // 2)
    assert packed.nbytes == arr.nbytes // 2

    jit_unpack = jax.jit(unpack_u8_to_int4_jax)
    unpacked = jit_unpack(jnp.asarray(packed))
    assert unpacked.dtype == jnp.int4
    assert unpacked.shape == shape
    np.testing.assert_array_equal(np.asarray(unpacked, dtype=np.int8), arr)


def test_pack_rejects_odd_last_dim() -> None:
    with pytest.raises(ValueError, match="even last dimension"):
        pack_int4_to_u8_np(np.zeros((2, 3), dtype=np.int8))


def test_mxfp4_exponent_255_decodes_to_nan() -> None:
    """Astra P2: OCP MXFP4 E8M0 scale byte 255 must decode to NaN, not +inf."""
    w_u8 = np.full((1, 16), 0x11, dtype=np.uint8)  # 32 elements of 0.5
    s_u8 = np.array([[255]], dtype=np.uint8)
    out = _mxfp4_to_f32_np(w_u8, s_u8)
    assert np.all(np.isnan(out))
    assert not np.any(np.isinf(out))

    # Scale byte 0 decodes to 2**-127 * 0.5 = 2**-128.
    s_zero = np.array([[0]], dtype=np.uint8)
    out_zero = _mxfp4_to_f32_np(w_u8, s_zero)
    np.testing.assert_allclose(out_zero, np.float32(0.5) * np.float32(2.0**-127))


def test_pinned_sharding_fallback_and_staging_order(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = jax.devices()[0]
    hbm = jax.sharding.SingleDeviceSharding(dev, memory_kind="device")
    # Must never crash on CPU-only environments.
    ps = _make_pinned_sharding(dev)
    arr = np.arange(16, dtype=np.uint8).reshape(4, 4)
    out = _stage_to_device(arr, hbm, ps)
    np.testing.assert_array_equal(np.asarray(out), arr)

    # Verify two-stage device_put order when pinned_sharding is present.
    calls: list[object] = []

    def fake_device_put(x, sharding):
        calls.append(sharding)
        return x

    sentinel_pinned = object()
    sentinel_hbm = object()
    monkeypatch.setattr(jax, "device_put", fake_device_put)
    _stage_to_device(arr, sentinel_hbm, sentinel_pinned)
    assert calls == [sentinel_pinned, sentinel_hbm]


def test_zerodrop_tier_packed_and_legacy_int8() -> None:
    tier_p, w1_i8, s1, w2_i8, s2 = _make_dummy_tier(packed=True)
    assert tier_p.host_packed_int4 is True
    assert tier_p.host_w1.dtype == np.uint8
    assert tier_p.w1_pools[0].dtype == jnp.int4
    assert tier_p.w2_pools[0].dtype == jnp.int4
    np.testing.assert_array_equal(
        np.asarray(tier_p.w1_pools[0], dtype=np.int8), w1_i8[0, : tier_p.hot_slots]
    )
    np.testing.assert_array_equal(
        np.asarray(tier_p.w2_pools[0], dtype=np.int8), w2_i8[0, : tier_p.hot_slots]
    )

    # Legacy unpacked int8 input still works transparently.
    tier_u = ZeroDropExpertTier(
        n_layers=1,
        n_experts=16,
        hot_slots=12,
        expert_format="w4_g32",
        host_w1=w1_i8,
        host_s1=s1,
        host_w2=w2_i8,
        host_s2=s2,
    )
    assert tier_u.host_packed_int4 is False
    assert tier_u.w1_pools[0].dtype == jnp.int4
    np.testing.assert_array_equal(
        np.asarray(tier_u.w1_pools[0], dtype=np.int8), w1_i8[0, : tier_u.hot_slots]
    )

    # Invalid explicit flag raises cleanly.
    with pytest.raises(ValueError, match="host_packed_int4=True requires"):
        ZeroDropExpertTier(
            n_layers=1,
            n_experts=16,
            hot_slots=12,
            expert_format="w4_g32",
            host_w1=w1_i8,
            host_s1=s1,
            host_w2=w2_i8,
            host_s2=s2,
            host_packed_int4=True,
        )


def test_scatter_and_fast_scatter_packed_p04_no_slot0_collision() -> None:
    """Both `_get_scatter_fn` and `_get_fast_scatter_fn` unpack uint8->int4 and pass Astra P0.4."""
    tier, w1_i8, s1, w2_i8, s2 = _make_dummy_tier(packed=True, n_experts=16, hot_slots=12, seed=99)

    eng = object.__new__(Mistral5TurboEngine)
    eng.tier = tier
    eng.fmt = tier.fmt
    eng._fast_scatter_fns = {}
    dev = jax.devices()[0]
    eng._hbm_sharding = jax.sharding.SingleDeviceSharding(dev, memory_kind="device")
    eng._pinned_sharding = _make_pinned_sharding(dev)

    dst_slots = jnp.asarray([0, 5, 9, 0], dtype=jnp.int32)
    valid_mask = jnp.asarray([True, True, True, False], dtype=jnp.bool_)
    src_eids = np.array([12, 13, 14, 15], dtype=np.int32)

    for fn in (tier._get_scatter_fn(4), eng._get_fast_scatter_fn(4)):
        t_cur, _, _, _, _ = _make_dummy_tier(packed=True, n_experts=16, hot_slots=12, seed=99)
        orig_slot1 = np.asarray(t_cur.w1_pools[0][1], dtype=np.int8).copy()
        w1p, s1p, w2p, s2p = fn(
            t_cur.w1_pools[0],
            t_cur.s1_pools[0],
            t_cur.w2_pools[0],
            t_cur.s2_pools[0],
            dst_slots,
            jnp.asarray(t_cur.host_w1[0, src_eids]),
            jnp.asarray(t_cur.host_s1[0, src_eids]),
            jnp.asarray(t_cur.host_w2[0, src_eids]),
            jnp.asarray(t_cur.host_s2[0, src_eids]),
            valid_mask,
        )
        assert w1p.dtype == jnp.int4
        assert w2p.dtype == jnp.int4
        # Slot 0 MUST hold eid 12 (NOT poisoned by masked padding row eid 15!).
        np.testing.assert_array_equal(np.asarray(w1p[0], dtype=np.int8), w1_i8[0, 12])
        np.testing.assert_array_equal(np.asarray(w2p[0], dtype=np.int8), w2_i8[0, 12])
        np.testing.assert_allclose(np.asarray(s1p[0]), s1[0, 12])
        np.testing.assert_allclose(np.asarray(s2p[0]), s2[0, 12])

        np.testing.assert_array_equal(np.asarray(w1p[5], dtype=np.int8), w1_i8[0, 13])
        np.testing.assert_array_equal(np.asarray(w2p[5], dtype=np.int8), w2_i8[0, 13])
        np.testing.assert_array_equal(np.asarray(w1p[9], dtype=np.int8), w1_i8[0, 14])
        np.testing.assert_array_equal(np.asarray(w2p[9], dtype=np.int8), w2_i8[0, 14])
        np.testing.assert_array_equal(np.asarray(w1p[1], dtype=np.int8), orig_slot1)


def test_resolve_promote_and_warmup_packed_with_capacity_guard() -> None:
    tier, w1_i8, s1, w2_i8, s2 = _make_dummy_tier(packed=True, n_experts=20, hot_slots=8, seed=123)
    eng = object.__new__(Mistral5TurboEngine)
    eng.tier = tier
    eng.fmt = tier.fmt
    eng._fast_scatter_fns = {}
    dev = jax.devices()[0]
    eng._hbm_sharding = jax.sharding.SingleDeviceSharding(dev, memory_kind="device")
    eng._pinned_sharding = _make_pinned_sharding(dev)

    # Warmup compiles packed uint8 scatter kernels without corrupting slot 0.
    before0 = np.asarray(tier.w1_pools[0][0], dtype=np.int8).copy()
    eng.warmup_scatter_kernels(buckets=(1, 2, 4))
    np.testing.assert_array_equal(np.asarray(tier.w1_pools[0][0], dtype=np.int8), before0)

    # Single-miss (kb == 1) via fast path.
    u_slots, t_w = eng._resolve_and_promote_fast(
        0,
        np.array([[10, 0]], dtype=np.int32),
        np.array([[0.7, 0.3]], dtype=np.float32),
    )
    sl10 = int(tier.slot_map[0, 10])
    assert sl10 >= 0
    np.testing.assert_array_equal(np.asarray(tier.w1_pools[0][sl10], dtype=np.int8), w1_i8[0, 10])
    np.testing.assert_array_equal(np.asarray(tier.w2_pools[0][sl10], dtype=np.int8), w2_i8[0, 10])
    np.testing.assert_allclose(np.asarray(tier.s1_pools[0][sl10]), s1[0, 10])
    np.testing.assert_allclose(np.asarray(tier.s2_pools[0][sl10]), s2[0, 10])
    assert int(u_slots[0]) == sl10
    np.testing.assert_allclose(t_w[:2, 0], [0.7, 0.3])

    # Batched multi-miss (kb == 4) via fast path.
    eng._resolve_and_promote_fast(
        0,
        np.array([[12, 13], [14, 10]], dtype=np.int32),
        np.array([[0.5, 0.5], [0.6, 0.4]], dtype=np.float32),
    )
    for eid in (10, 12, 13, 14):
        sl = int(tier.slot_map[0, eid])
        assert sl >= 0
        np.testing.assert_array_equal(np.asarray(tier.w1_pools[0][sl], dtype=np.int8), w1_i8[0, eid])
        np.testing.assert_array_equal(np.asarray(tier.w2_pools[0][sl], dtype=np.int8), w2_i8[0, eid])

    # P0.3 capacity guard: > hot_slots unique experts must raise ValueError before mutating slot_map.
    smap_before = tier.slot_map.copy()
    with pytest.raises(ValueError, match="> hot_slots="):
        eng._resolve_and_promote_fast(
            0,
            np.arange(9, dtype=np.int32).reshape(1, 9),
            np.ones((1, 9), dtype=np.float32),
        )
    np.testing.assert_array_equal(tier.slot_map, smap_before)
    with pytest.raises(ValueError, match="> hot_slots="):
        tier.resolve_and_promote(
            0,
            np.arange(9, dtype=np.int32).reshape(1, 9),
            np.ones((1, 9), dtype=np.float32),
        )
    np.testing.assert_array_equal(tier.slot_map, smap_before)
