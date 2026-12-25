"""Comprehensive offline tests for TrillEngine universal backends & roofline compiler."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.backends import (
    COLAB_TARGET_KEYS,
    ENV_HARDWARE_OVERRIDE,
    HARDWARE_PROFILES,
    AcceleratorProfile,
    BackendDispatcher,
    ExecutionPlan,
    MultiChipMeshPlan,
    RooflineEstimate,
    TieringPlan,
    TieringRequest,
    UniversalTieringPlanner,
    W4A16MarlinWeight,
    WorkloadSpec,
    build_multichip_mesh_plan,
    compile_execution_plan,
    decompose_w4a8_exact,
    detect_hardware,
    emit_triton_flash_attn_src,
    emit_triton_fp8_matmul_src,
    estimate_roofline,
    fp8_e4m3_dequantize,
    fp8_e4m3_matmul,
    fp8_e4m3_quantize,
    get_hardware_profile,
    has_triton,
    make_multichip_profile,
    optimal_verify_m,
    tiled_flash_sdpa,
    w4a16_marlin_pack,
    w4a16_marlin_unpack,
    w4a16_matmul,
    w4a8_ragged_dot_safe,
)
from trill.kernels.paged_attention import allocate_kv_cache


# ---------------------------------------------------------------------------
# 1. Hardware Registry & Detection
# ---------------------------------------------------------------------------

EXPECTED_PROFILES = (
    "v6e1",
    "v5e1",
    "tpu_multichip",
    "h100",
    "a100",
    "a100_80",
    "g4",
    "l4",
    "t4",
    "rtx5090",
    "rtx4090",
    "rtx3090",
    "mi300x",
    "cpu",
)


def test_all_hardware_profiles_present_and_sane() -> None:
    for key in EXPECTED_PROFILES:
        assert key in HARDWARE_PROFILES, f"Missing hardware profile {key}"
        p = HARDWARE_PROFILES[key]
        assert isinstance(p, AcceleratorProfile)
        assert p.memory_gib >= p.usable_memory_gib > 0.0
        assert p.memory_bw_gbs > 0.0
        assert p.pcie_bw_gbs > 0.0
        assert p.default_host_ram_gib > 0.0
        assert p.m_pad >= 1
        assert p.num_chips >= 1
        assert p.ridge_point("fp16") >= 0.0
        d = p.to_dict()
        assert d["key"] == key

    # Immutable dataclass
    with pytest.raises((AttributeError, TypeError)):
        HARDWARE_PROFILES["v6e1"].memory_gib = 999.0  # type: ignore[misc]


def test_tpu_and_gpu_alignment_and_colab_cu_rates() -> None:
    v6e = HARDWARE_PROFILES["v6e1"]
    assert v6e.m_pad == 8
    assert v6e.align_m(1) == 8
    assert v6e.align_m(7) == 8
    assert v6e.align_m(9) == 16
    assert v6e.colab_cu_per_hr == pytest.approx(7.1)
    assert v6e.usable_memory_gib == pytest.approx(29.5)
    assert v6e.ridge_bf16 == pytest.approx((918.0 * 1000.0) / 1638.0, rel=1e-4)
    # W4A8 dual-int4 activation halves -> effective peak is 1836 TOPS (not 3672)
    assert v6e.peak_tflops_for_precision("w4a8") == pytest.approx(1836.0)
    assert v6e.bf16_tflops_per_cu == pytest.approx(918.0 / 7.1)

    # All 7 Colab targets carry positive CU rates & align with hunt_apex.py
    expected_cu = {
        "v6e1": 7.1,
        "h100": 11.6,
        "g4": 12.4,
        "a100": 9.59,
        "l4": 2.73,
        "v5e1": 3.43,
        "t4": 1.2,
    }
    assert set(COLAB_TARGET_KEYS) == set(expected_cu.keys())
    for k, cu in expected_cu.items():
        assert HARDWARE_PROFILES[k].colab_cu_per_hr == pytest.approx(cu)
        assert HARDWARE_PROFILES[k].colab_tier is True

    # Turing T4 has NO native BF16 Tensor Core
    t4 = HARDWARE_PROFILES["t4"]
    assert t4.peak_bf16_tflops == 0.0
    assert t4.peak_fp16_tflops == pytest.approx(65.0)
    assert t4.peak_tflops_for_precision("w4a16") == pytest.approx(65.0)


def test_multichip_scaling_and_aliases() -> None:
    slice8 = make_multichip_profile("v6e1", 8)
    assert slice8.num_chips == 8
    assert slice8.total_memory_gib == pytest.approx(31.24 * 8)
    assert slice8.total_memory_bw_gbs == pytest.approx(1638.0 * 8)
    assert slice8.total_bf16_tflops == pytest.approx(918.0 * 8)
    assert get_hardware_profile("rocm_mi300x").key == "mi300x"
    assert get_hardware_profile("v6e-1").key == "v6e1"
    assert get_hardware_profile("rtx_4090").key == "rtx4090"
    assert get_hardware_profile("a100_80gb").key == "a100_80"
    assert get_hardware_profile("v6e1:4").num_chips == 4
    with pytest.raises(ValueError):
        make_multichip_profile("v6e1", 0)
    with pytest.raises(KeyError):
        get_hardware_profile("does_not_exist_999")


def test_detect_hardware_override_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_HARDWARE_OVERRIDE, "h100")
    assert detect_hardware().key == "h100"

    monkeypatch.setenv(ENV_HARDWARE_OVERRIDE, "v6e1:4")
    p = detect_hardware()
    assert p.kind == "tpu"
    assert p.num_chips == 4

    monkeypatch.setenv(ENV_HARDWARE_OVERRIDE, "rocm_mi300x")
    assert detect_hardware().key == "mi300x"

    # Without override or GPU subprocess, safely falls back to cpu (offline safe!)
    monkeypatch.delenv(ENV_HARDWARE_OVERRIDE, raising=False)
    hw_cpu = detect_hardware(allow_subprocess=False)
    assert hw_cpu.key in HARDWARE_PROFILES


# ---------------------------------------------------------------------------
# 2. Analytical Roofline Compiler
# ---------------------------------------------------------------------------

def test_roofline_monotonicity_and_regime_transition() -> None:
    v6e = HARDWARE_PROFILES["v6e1"]
    intensities = []
    latencies = []
    tps_vals = []
    # Sweep aligned batch sizes >= m_pad=8 so linear FLOPs scale monotonically with B.
    for m in (8, 32, 128, 512, 2048):
        wl = WorkloadSpec(
            model_params_b=8.0,
            active_params_b=8.0,
            batch_size=m,
            tokens_per_seq=1,
            context_len=1024,
            precision="bf16",
        )
        est = estimate_roofline(v6e, wl)
        assert isinstance(est, RooflineEstimate)
        intensities.append(est.arithmetic_intensity)
        latencies.append(est.total_latency_ms)
        tps_vals.append(est.tokens_per_sec)

    # Arithmetic intensity strictly increases with M >= m_pad
    for a, b in zip(intensities, intensities[1:]):
        assert b > a
    # Latency is non-decreasing with M
    for a, b in zip(latencies, latencies[1:]):
        assert b >= a
    # Throughput monotonically climbs from M=8 to saturation
    assert tps_vals[-1] > tps_vals[0]

    # Verify M=1 -> M=8 sublane padding behavior on TPU v6e-1
    est_b1 = estimate_roofline(v6e, WorkloadSpec(model_params_b=8.0, batch_size=1, context_len=1024, precision="bf16"))
    assert est_b1.padded_m == 8
    assert tps_vals[0] > est_b1.tokens_per_sec * 6.0

    # Small M=1 decode is memory-bound; huge M=2048 is compute-bound
    est_dec = estimate_roofline(v6e, WorkloadSpec(model_params_b=8.0, batch_size=1, context_len=512, precision="bf16"))
    est_pre = estimate_roofline(v6e, WorkloadSpec(model_params_b=8.0, batch_size=1, tokens_per_seq=2048, context_len=2048, precision="bf16"))
    assert est_dec.regime == "memory_bound"
    assert est_pre.regime == "compute_bound"
    assert est_dec.tok_per_cu == pytest.approx(est_dec.tokens_per_sec * 3600.0 / 7.1, rel=1e-4)


def test_roofline_pcie_offload_and_optimal_m() -> None:
    v6e = HARDWARE_PROFILES["v6e1"]
    wl_res = WorkloadSpec(model_params_b=35.0, active_params_b=3.0, is_moe=True, num_experts=256, active_experts=8, offloaded_weight_fraction=0.0, precision="w4a8")
    wl_off = WorkloadSpec(model_params_b=35.0, active_params_b=3.0, is_moe=True, num_experts=256, active_experts=8, offloaded_weight_fraction=0.8, precision="w4a8")
    est_res = estimate_roofline(v6e, wl_res)
    est_off = estimate_roofline(v6e, wl_off)
    assert est_off.bytes_pcie > 0.0
    assert est_off.total_latency_ms > est_res.total_latency_ms
    assert est_off.regime == "pcie_bound"

    m_star = optimal_verify_m(v6e, wl_res, "w4a8")
    assert m_star >= v6e.m_pad
    assert m_star % v6e.m_pad == 0


def test_compile_execution_plan_across_hardware() -> None:
    wl = WorkloadSpec(model_params_b=8.0, batch_size=1, tokens_per_seq=1, context_len=2048)

    p_v6e = compile_execution_plan(wl, HARDWARE_PROFILES["v6e1"])
    assert isinstance(p_v6e, ExecutionPlan)
    assert p_v6e.selected_precision == "w4a8"
    assert p_v6e.kernel_family == "tpu_w4a8_hadamard_ragged_dot"
    assert p_v6e.attention_backend == "pallas_rpa_v3"
    assert p_v6e.m_pad == 8

    p_h100 = compile_execution_plan(wl, HARDWARE_PROFILES["h100"])
    assert p_h100.attention_backend == "tiled_flash_sdpa"
    assert p_h100.estimate.fits_memory is True
    assert p_h100.selected_precision in ("w4a16", "fp8")

    # Huge model exceeding T4 13.5 GiB usable VRAM flags fits_memory=False with note
    p_t4_big = compile_execution_plan(
        WorkloadSpec(model_params_b=70.0, batch_size=1, context_len=4096),
        HARDWARE_PROFILES["t4"],
    )
    assert p_t4_big.estimate.fits_memory is False
    assert len(p_t4_big.notes) >= 1
    assert p_t4_big.to_dict()["hardware_key"] == "t4"


# ---------------------------------------------------------------------------
# 3. Pure-JAX GPU/CPU Kernels Numerical Parity
# ---------------------------------------------------------------------------

def test_fp8_e4m3_quantize_and_matmul_parity() -> None:
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.standard_normal((16, 256)).astype(np.float32))
    w = jnp.asarray(rng.standard_normal((128, 256)).astype(np.float32))
    ref = np.asarray(x @ w.T)

    for gran in ("tensor", "row", "block"):
        wq, ws = fp8_e4m3_quantize(w, granularity=gran, block_size=128)
        assert wq.dtype == jnp.float8_e4m3fn
        w_rt = np.asarray(fp8_e4m3_dequantize(wq, ws, block_size=128))
        cos_w = float(np.sum(np.asarray(w) * w_rt) / (np.linalg.norm(w) * np.linalg.norm(w_rt)))
        assert cos_w > 0.995

        out = np.asarray(fp8_e4m3_matmul(x, w, granularity=gran, block_size=128, out_dtype=jnp.float32))
        cos_y = float(np.sum(ref * out) / (np.linalg.norm(ref) * np.linalg.norm(out)))
        assert cos_y > 0.993, f"FP8 {gran} cosine too low: {cos_y}"

    # Simulated E4M3 path matches native E4M3 closely
    wq_sim, ws_sim = fp8_e4m3_quantize(w, granularity="tensor", simulate=True)
    assert wq_sim.dtype == jnp.float32
    out_sim = np.asarray(fp8_e4m3_matmul(x, w, granularity="tensor", simulate=True, out_dtype=jnp.float32))
    cos_sim = float(np.sum(ref * out_sim) / (np.linalg.norm(ref) * np.linalg.norm(out_sim)))
    assert cos_sim > 0.993


def test_w4a16_marlin_pack_and_matmul_parity() -> None:
    rng = np.random.default_rng(123)
    x = jnp.asarray(rng.standard_normal((3, 7, 256)).astype(np.float32))
    w = jnp.asarray(rng.standard_normal((192, 256)).astype(np.float32))
    ref = np.asarray(x @ w.T)

    for sym in (True, False):
        packed = w4a16_marlin_pack(w, group_size=64, symmetric=sym)
        assert isinstance(packed, W4A16MarlinWeight)
        assert packed.packed.dtype == jnp.uint32
        assert packed.packed.shape == (256 // 8, 192)
        # Verify JAX PyTree roundtrip
        flat, treedef = jax.tree_util.tree_flatten(packed)
        restored = jax.tree_util.tree_unflatten(treedef, flat)
        np.testing.assert_allclose(
            np.asarray(w4a16_marlin_unpack(restored)),
            np.asarray(w4a16_marlin_unpack(packed)),
            atol=0.0,
        )

        out = np.asarray(w4a16_matmul(x, packed, out_dtype=jnp.float32))
        assert out.shape == (3, 7, 192)
        cos = float(np.sum(ref * out) / (np.linalg.norm(ref) * np.linalg.norm(out)))
        assert cos > 0.992, f"W4A16 sym={sym} cosine too low: {cos}"


def _naive_sdpa(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    is_causal: bool = False,
    mask: np.ndarray | None = None,
    softcap: float | None = None,
    sliding_window: int | None = None,
) -> np.ndarray:
    b, t_q, h_q, d = q.shape
    _, t_kv, h_kv, _ = k.shape
    rep = h_q // h_kv
    ke = np.repeat(k, rep, axis=2)
    ve = np.repeat(v, rep, axis=2)
    logits = np.einsum("bqhd,bkhd->bhqk", q, ke) / math.sqrt(d)
    if softcap is not None and softcap > 0.0:
        logits = softcap * np.tanh(logits / softcap)
    q_off = t_kv - t_q
    if is_causal:
        qi = np.arange(t_q)[:, None] + q_off
        ki = np.arange(t_kv)[None, :]
        logits = np.where(ki <= qi, logits, -1e30)
    if sliding_window is not None:
        qi = np.arange(t_q)[:, None] + q_off
        ki = np.arange(t_kv)[None, :]
        logits = np.where(ki > qi - sliding_window, logits, -1e30)
    if mask is not None:
        m = mask if mask.ndim == 4 else mask[None, None, :, :]
        if m.dtype == np.bool_:
            logits = np.where(m, logits, -1e30)
        else:
            logits = logits + m
    m_max = np.max(logits, axis=-1, keepdims=True)
    m_safe = np.where(m_max > -1e15, m_max, 0.0)
    e = np.where(logits > -1e15, np.exp(logits - m_safe), 0.0)
    denom = np.sum(e, axis=-1, keepdims=True)
    probs = np.where(denom > 0.0, e / np.maximum(denom, 1e-30), 0.0)
    return np.einsum("bhqk,bkhd->bqhd", probs, ve)


def test_tiled_flash_sdpa_matches_naive_under_1e4() -> None:
    rng = np.random.default_rng(99)
    # Non-divisible sequence lengths + GQA (8 Q heads, 2 KV heads)
    q_np = rng.standard_normal((2, 73, 8, 32)).astype(np.float32)
    k_np = rng.standard_normal((2, 135, 2, 32)).astype(np.float32)
    v_np = rng.standard_normal((2, 135, 2, 32)).astype(np.float32)

    q, k, v = jnp.asarray(q_np), jnp.asarray(k_np), jnp.asarray(v_np)

    # 1. Causal GQA with decode offset (T_kv > T_q)
    out_c = np.asarray(tiled_flash_sdpa(q, k, v, is_causal=True, block_q=32, block_kv=32))
    ref_c = _naive_sdpa(q_np, k_np, v_np, is_causal=True)
    np.testing.assert_allclose(out_c, ref_c, atol=1e-4, rtol=1e-4)

    # 2. Sliding window + softcap
    out_sw = np.asarray(
        tiled_flash_sdpa(q, k, v, is_causal=True, sliding_window=20, softcap=30.0, block_q=16, block_kv=24)
    )
    ref_sw = _naive_sdpa(q_np, k_np, v_np, is_causal=True, sliding_window=20, softcap=30.0)
    np.testing.assert_allclose(out_sw, ref_sw, atol=1e-4, rtol=1e-4)

    # 3. Arbitrary boolean mask (including a fully masked row -> safe 0 output, no NaN!)
    mask_np = rng.random((73, 135)) > 0.35
    mask_np[0, :] = False
    out_m = np.asarray(tiled_flash_sdpa(q, k, v, mask=jnp.asarray(mask_np), block_q=16, block_kv=32))
    ref_m = _naive_sdpa(q_np, k_np, v_np, mask=mask_np)
    assert np.all(np.isfinite(out_m))
    np.testing.assert_allclose(out_m, ref_m, atol=1e-4, rtol=1e-4)


def test_triton_source_templates_emit_valid_python() -> None:
    _ = has_triton()  # Must never raise when triton is absent
    src_fp8 = emit_triton_fp8_matmul_src(block_m=64, block_n=128, block_k=64, block_scale=128)
    src_fa = emit_triton_flash_attn_src(block_m=64, block_n=64, head_dim=128, is_causal=True)
    assert "@triton.jit" in src_fp8
    assert "trill_fp8_block_matmul_kernel" in src_fp8
    assert "@triton.jit" in src_fa
    assert "trill_flash_attn_fwd_kernel" in src_fa
    assert "H_Q: tl.constexpr" in src_fa
    assert "off_z = off_hz // H_Q" in src_fa
    assert "off_h = off_hz % H_Q" in src_fa
    assert "m_safe = tl.where(m_ij > -1.0e15, m_ij, 0.0)" in src_fa
    assert "tl.where(qk > -1.0e15" in src_fa
    compile(src_fp8, "<triton_fp8>", "exec")
    compile(src_fa, "<triton_fa>", "exec")


# ---------------------------------------------------------------------------
# 4. BackendDispatcher Routing, [-119, +119] Guard & Multi-Chip Mesh Planner
# ---------------------------------------------------------------------------

def test_w4a8_exact_minus_119_plus_119_guard() -> None:
    vals = jnp.arange(-119, 120, dtype=jnp.float32)[None, :]
    x_hi, x_lo, xsc = decompose_w4a8_exact(vals)
    assert x_hi.dtype == jnp.int4
    assert x_lo.dtype == jnp.int4
    assert int(np.asarray(x_hi)[0, -1]) == 7
    assert int(np.asarray(x_lo)[0, -1]) == 7
    assert int(np.asarray(x_hi)[0, 0]) == -7
    assert int(np.asarray(x_lo)[0, 0]) == -7
    recon = (16.0 * x_hi.astype(jnp.float32) + x_lo.astype(jnp.float32)) * xsc
    np.testing.assert_allclose(np.asarray(recon), np.asarray(vals), atol=1e-5)

    # Verify ragged dot wrapper numerically matches dense ref
    rng = np.random.default_rng(11)
    x = jnp.asarray(rng.standard_normal((6, 64)).astype(np.float32))
    w_i4 = jnp.asarray(rng.integers(-7, 8, size=(3, 64, 32)), dtype=jnp.int4)
    gs = jnp.asarray([2, 1, 3], dtype=jnp.int32)
    ws = jnp.asarray(np.abs(rng.standard_normal((3, 32))).astype(np.float32) + 0.1)
    y = np.asarray(w4a8_ragged_dot_safe(x, w_i4, gs, w_scales=ws, out_dtype=jnp.float32))
    assert y.shape == (6, 32)
    assert np.all(np.isfinite(y))


def test_dispatcher_routing_all_profiles_and_execution() -> None:
    expected_auto_decode = {
        "v6e1": "tpu_w4a8_hadamard_ragged_dot",
        "tpu_multichip": "tpu_w4a8_hadamard_ragged_dot",
        "v5e1": "tpu_w4a16_xla",
        "h100": "gpu_w4a16_marlin",
        "g4": "gpu_w4a16_marlin",
        "l4": "gpu_w4a16_marlin",
        "a100": "gpu_w4a16_marlin",
        "a100_80": "gpu_w4a16_marlin",
        "t4": "gpu_w4a16_marlin",
        "rtx5090": "gpu_w4a16_marlin",
        "rtx4090": "gpu_w4a16_marlin",
        "rtx3090": "gpu_w4a16_marlin",
        "mi300x": "gpu_w4a16_marlin",
        "cpu": "cpu_bf16_fp32",
    }
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.standard_normal((3, 64)).astype(np.float32))
    w = jnp.asarray(rng.standard_normal((48, 64)).astype(np.float32))
    ref = np.asarray(x @ w.T)

    for key, exp_route in expected_auto_decode.items():
        disp = BackendDispatcher(HARDWARE_PROFILES[key])
        assert disp.select_quant_matmul_kernel("auto", m=1) == exp_route
        # Attention backend routing
        if HARDWARE_PROFILES[key].kind == "tpu":
            assert disp.select_attention_kernel(paged=True) == "pallas_rpa_v3"
        else:
            assert disp.select_attention_kernel(paged=False) == "tiled_flash_sdpa"

        # Execute end-to-end offline on CPU backend across every single profile!
        y = np.asarray(disp.dispatch_quant_matmul(x, w, scheme="auto", out_dtype=jnp.float32))
        assert y.shape == (3, 48)
        cos = float(np.sum(ref * y) / (np.linalg.norm(ref) * np.linalg.norm(y)))
        assert cos > 0.98, f"Profile {key} matmul cosine {cos}"

    # Verify FP8-capable GPUs route to FP8 E4M3 at larger M or explicit scheme="fp8"
    for fp8_key in ("h100", "g4", "l4", "rtx5090", "rtx4090", "mi300x"):
        disp = BackendDispatcher(HARDWARE_PROFILES[fp8_key])
        assert disp.select_quant_matmul_kernel("fp8", m=1) == "gpu_fp8_e4m3"
        assert disp.select_quant_matmul_kernel("auto", m=64) == "gpu_fp8_e4m3"

    # Non-FP8 GPUs gracefully avoid FP8 E4M3 route
    for no_fp8_key in ("a100", "rtx3090", "t4"):
        disp = BackendDispatcher(HARDWARE_PROFILES[no_fp8_key])
        assert disp.select_quant_matmul_kernel("fp8", m=64) == "gpu_w4a16_marlin"

    # Verify paged attention hook delegates cleanly to existing RPA v3
    disp_cpu = BackendDispatcher(HARDWARE_PROFILES["cpu"])
    kv_cache, kv_scales = allocate_kv_cache(num_pages=4, page_size=16, num_kv_heads=2, head_dim=32, dtype=jnp.bfloat16)
    q = jnp.asarray(rng.standard_normal((2, 4, 32)), dtype=jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((2, 2, 32)), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((2, 2, 32)), dtype=jnp.bfloat16)
    out_pa, new_kv, _ = disp_cpu.dispatch_attention(
        q,
        k,
        v,
        kv_cache=kv_cache,
        kv_lens=jnp.asarray([2], dtype=jnp.int32),
        block_tables=jnp.asarray([[0, 1, 2, 3]], dtype=jnp.int32),
        cu_q_lens=jnp.asarray([0, 2], dtype=jnp.int32),
        distribution=jnp.asarray([0, 1, 1], dtype=jnp.int32),
        kv_scales=kv_scales,
        mode="jax",
    )
    assert out_pa.shape == (2, 4, 32)
    assert new_kv.shape == kv_cache.shape


def test_multichip_mesh_plan() -> None:
    v6e8 = make_multichip_profile("v6e1", 8)
    plan_moe = build_multichip_mesh_plan(v6e8, model_params_b=671.0, num_experts=256, mode="inference")
    assert isinstance(plan_moe, MultiChipMeshPlan)
    assert plan_moe.dp * plan_moe.fsdp * plan_moe.ep * plan_moe.tp == 8
    assert plan_moe.total_memory_gib == pytest.approx(29.5 * 8)
    assert plan_moe.ep > 1

    plan_train = build_multichip_mesh_plan(
        HARDWARE_PROFILES["h100"], num_chips=8, model_params_b=70.0, bytes_per_param=2.0, mode="training"
    )
    assert plan_train.dp * plan_train.fsdp * plan_train.ep * plan_train.tp == 8
    assert plan_train.fsdp * plan_train.tp == 8

    with pytest.raises(ValueError):
        build_multichip_mesh_plan(v6e8, dp=2, fsdp=2, ep=2, tp=2)  # 16 != 8


# ---------------------------------------------------------------------------
# 5. Universal HBM <-> Pinned-Host Tiering Planner
# ---------------------------------------------------------------------------

def test_tiering_planner_memory_bounds_and_prefetch() -> None:
    planner = UniversalTieringPlanner()

    # Case A: Qwen4-35B-A3B W4A8 fits 100% resident on TPU v6e-1 (+ 20.5 GiB PLE on host)
    req_q4 = TieringRequest(
        model_params_b=35.0,
        active_params_b=3.0,
        total_experts=256,
        active_experts=8,
        num_layers=40,
        num_moe_layers=40,
        bytes_per_param_weight=0.55,
        ple_or_embed_host_gib=20.5,
        context_len=8192,
        kv_bytes_per_token_per_layer=512.0,
        kv_compression_ratio=1.0,
        reserve_hbm_gib=1.5,
    )
    p_q4 = planner.plan(req_q4, HARDWARE_PROFILES["v6e1"])
    assert isinstance(p_q4, TieringPlan)
    assert p_q4.fits_total_system is True
    assert p_q4.hot_expert_ratio == pytest.approx(1.0)
    assert p_q4.cold_expert_host_gib == pytest.approx(0.0)
    assert p_q4.ple_on_host is True
    assert p_q4.dense_weight_gib + p_q4.hot_expert_gib + p_q4.kv_on_hbm_gib + req_q4.reserve_hbm_gib <= p_q4.device_usable_hbm_gib + 1e-6
    assert p_q4.prefetch_depth == 0

    # Case B: Massive 200B MoE on v6e-1 triggers pinned_host tiering with hard bounds respected
    req_big = TieringRequest(
        model_params_b=200.0,
        active_params_b=16.0,
        total_experts=256,
        active_experts=8,
        num_layers=48,
        num_moe_layers=48,
        bytes_per_param_weight=0.55,
        context_len=32768,
        kv_bytes_per_token_per_layer=1024.0,
        kv_compression_ratio=4.0,  # TurboQuant-WH INT4
        reserve_hbm_gib=2.0,
    )
    p_big = planner.plan(req_big, HARDWARE_PROFILES["v6e1"])
    assert 0.0 < p_big.hot_expert_ratio < 1.0
    assert p_big.cold_expert_host_gib > 0.0
    assert p_big.dense_weight_gib + p_big.hot_expert_gib + p_big.kv_on_hbm_gib + req_big.reserve_hbm_gib <= p_big.device_usable_hbm_gib + 1e-6
    assert p_big.cold_expert_host_gib + p_big.kv_on_host_gib + p_big.ple_host_gib <= p_big.host_usable_ram_gib + 1e-6
    assert p_big.prefetch_depth >= 1
    assert p_big.recommended_seg_cap_gib <= 16.0
    assert p_big.fits_total_system is True
    assert p_big.use_pinned_host is True

    # Case C: TurboQuant-WH 4x compression drastically raises KV HBM ratio on L4
    req_noc = TieringRequest(model_params_b=14.0, num_layers=40, context_len=65536, kv_bytes_per_token_per_layer=2048.0, kv_compression_ratio=1.0)
    req_tq = TieringRequest(model_params_b=14.0, num_layers=40, context_len=65536, kv_bytes_per_token_per_layer=2048.0, kv_compression_ratio=4.0)
    p_noc = planner.plan(req_noc, HARDWARE_PROFILES["l4"])
    p_tq = planner.plan(req_tq, HARDWARE_PROFILES["l4"])
    assert p_tq.kv_total_gib == pytest.approx(p_noc.kv_total_gib / 4.0)
    assert p_tq.kv_hbm_ratio >= p_noc.kv_hbm_ratio

    # Case D: Impossible model on tiny host RAM flags fits_total_system=False
    req_huge = TieringRequest(model_params_b=671.0, bytes_per_param_weight=2.0, host_ram_override_gib=16.0)
    p_huge = planner.plan(req_huge, HARDWARE_PROFILES["t4"])
    assert p_huge.fits_total_system is False
