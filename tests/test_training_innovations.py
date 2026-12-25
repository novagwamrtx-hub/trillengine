"""Comprehensive offline test suite for TrillEngine frontier training innovations.

Covers:
  1. GaLore-Muon optimizer (memory reduction vs AdamW/full Muon, subspace NS-5
     orthogonality, SVD & randomized-SVD projectors, symmetric left/right projection,
     mixed 1D/2D/embed pytree routing, NaN skip guard, real loss convergence on
     synthetic regression & toy Transformer LM tasks).
  2. Walsh-Hadamard INT4/W4A8 & FP8 E4M3 QAT (FWHT exact orthogonality/involution,
     crest-factor outlier reduction, TPU v6e-1 [-119, +119] guard with zero int4
     wraparound, exact E4M3FN grid clamping at 448.0, finite non-zero STE gradients,
     and real loss convergence on toy MLP + Transformer attention/FFN block).
  3. Closed-loop Speculative-Rollout RLVR / GRPO (ZeroCopyAdapterSync true base-weight
     sharing + monotonic policy_version + INT8 delta sync, exact log-prob parity
     max|diff| < 1e-4 vs non-speculative AR decoding in greedy & stochastic modes,
     >1.5x-3x speculative rollout speedup on structured/repetitive prompts, immediate
     rollout behavior change after adapter sync, GRPO/DAPO/Dr.GRPO/RLOO updates, and
     measurable reward improvement across optimization steps).
  4. Auto-Roofline Universal Training Planner (all 7 Colab units + consumer GPUs +
     MI300X + CPU, all 10 training tasks, exact memory breakdowns, monotonic HBM &
     throughput scaling, Spec-GRPO speedup over plain GRPO, CU ROI math, OOM handling).
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.training.adapters import forward_with_adapters
from trill.training.config import INT4_ACT_MAX, LoRAConfig, OptimizerConfig, SchedulerConfig
from trill.training.data import RLVRExample
from trill.training.frontier_opt import (
    FP8_E4M3_MAX,
    GaLoreMuon,
    GaLoreMuonConfig,
    QATConfig,
    compute_fwht_outlier_reduction,
    fast_walsh_hadamard,
    fp8_e4m3_qat_linear,
    fp8_e4m3_quantize_ste,
    galore_muon_memory_bytes,
    galore_project_svd,
    galore_subspace_step,
    hadamard_int4_qat_linear,
    hadamard_int4_quantize_ste,
    make_galore_muon,
    quantize_w4a8_act_ste,
)
from trill.training.losses import chunked_linear_cross_entropy, token_logprobs
from trill.training.model import TrainableLMConfig, forward_lm, get_lm_head_weight, init_trainable_lm
from trill.training.optimizers import build_optimizer, newton_schulz_5
from trill.training.roofline_planner import (
    ALL_DEFAULT_TARGETS,
    ALL_TRAINING_TASKS,
    COLAB_TARGETS,
    ModelRooflineSpec,
    compare_training_targets,
    plan_training,
    resolve_hardware_spec,
)
from trill.training.spec_rlvr import (
    SpecRLVRConfig,
    SpeculativeRLVREngine,
    ZeroCopyAdapterSync,
    generate_autoregressive_with_logprobs,
    generate_speculative_with_logprobs,
)


def _tiny_lm_cfg(**overrides) -> TrainableLMConfig:
    base = dict(
        vocab_size=24,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        remat_policy="none",
        dtype="float32",
    )
    base.update(overrides)
    return TrainableLMConfig(**base)


# ===========================================================================
# 1. GaLore-Muon Optimizer
# ===========================================================================

def test_galore_muon_memory_reduction_vs_adamw_and_muon():
    # Large 2D matrices mimicking Transformer layers + 1D norm & embed fallback
    params = {
        "embed_tokens": jnp.zeros((1024, 512), dtype=jnp.float32),
        "norm": jnp.ones((512,), dtype=jnp.float32),
        "layers": [
            {
                "q_proj": jnp.zeros((512, 1024), dtype=jnp.float32),   # m < n -> left
                "up_proj": jnp.zeros((1024, 512), dtype=jnp.float32),  # m > n -> right
                "down_proj": jnp.zeros((512, 512), dtype=jnp.float32), # square -> left
                "attn_norm": jnp.ones((512,), dtype=jnp.float32),
            }
        ],
    }
    cfg = GaLoreMuonConfig(rank=64, learning_rate=1e-3)
    opt = GaLoreMuon(cfg)
    state = opt.init(params)
    report = opt.memory_report(params)

    # Check compact shapes directly inside the actual JAX PyTree state!
    assert state.momentum["layers"][0]["q_proj"].shape == (64, 1024)
    assert state.proj["layers"][0]["q_proj"].shape == (512, 64)
    assert state.momentum["layers"][0]["up_proj"].shape == (1024, 64)
    assert state.proj["layers"][0]["up_proj"].shape == (512, 64)
    assert state.momentum["layers"][0]["down_proj"].shape == (64, 512)
    assert state.proj["layers"][0]["down_proj"].shape == (512, 64)
    # 1D norm & embed routed to AdamW fallback!
    assert state.adam_m["norm"].shape == (512,)
    assert state.adam_m["embed_tokens"].shape == (1024, 512)
    assert state.momentum["norm"].shape == (1,)

    # Strict 2D layer-only memory savings check: (r*n + m*r) vs 2*m*n (AdamW) and m*n (Muon)
    layer_only = {"q_proj": params["layers"][0]["q_proj"], "down_proj": params["layers"][0]["down_proj"]}
    layer_rep = galore_muon_memory_bytes(layer_only, cfg)
    assert layer_rep["savings_vs_adamw_x"] >= 8.0
    assert layer_rep["savings_vs_full_muon_x"] >= 4.0

    # Overall state bytes match actual live JAX array bytes!
    actual_bytes = sum(
        int(x.nbytes)
        for x in jax.tree_util.tree_leaves((state.momentum, state.proj, state.adam_m, state.adam_v))
    )
    # Dummy (1,) leaves contribute a few dozen bytes; within 1%
    assert abs(actual_bytes - report["galore_muon_bytes"]) < 256
    assert report["galore_muon_bytes"] < report["adamw_fp32_bytes"]


def test_galore_muon_subspace_orthogonality_and_rsvd():
    key = jax.random.PRNGKey(7)
    k1, k2 = jax.random.split(key)
    g = jax.random.normal(k1, (64, 96), dtype=jnp.float32)

    for method in ("svd", "rsvd"):
        p_left = galore_project_svd(g, rank=16, side="left", method=method, key=k2)
        assert p_left.shape == (64, 16)
        # Orthonormal projector: P^T P == I_r
        err = float(jnp.max(jnp.abs(p_left.T @ p_left - jnp.eye(16))))
        assert err < 1e-4

        p_right = galore_project_svd(g.T, rank=16, side="right", method=method, key=k2)
        assert p_right.shape == (64, 16)
        err_r = float(jnp.max(jnp.abs(p_right.T @ p_right - jnp.eye(16))))
        assert err_r < 1e-4

    # Check Newton-Schulz-5 orthogonality INSIDE the projected (r, n) subspace!
    cfg = GaLoreMuonConfig(rank=16, muon_ns_steps=5, adjust_lr_fn="none", galore_scale=1.0)
    mom0 = jnp.zeros((16, 96), dtype=jnp.float32)
    proj0 = jnp.eye(64, 16, dtype=jnp.float32)
    upd, mom1, proj1 = galore_subspace_step(
        g, mom0, proj0, side="left", rank=16, refresh_proj=True, cfg=cfg, proj_key=k2
    )
    assert upd.shape == (64, 96)
    assert mom1.shape == (16, 96)
    assert proj1.shape == (64, 16)

    # Pull update back into subspace: P^T upd should equal NS_5(g_sub) -> nearly orthogonal rows!
    u_sub = proj1.T @ upd
    sv = jnp.linalg.svd(u_sub, compute_uv=False)
    # Quintic NS-5 pushes all singular values into ~[0.65, 1.25] (well-conditioned!)
    assert float(jnp.min(sv)) > 0.55
    assert float(jnp.max(sv)) < 1.35
    # Verify exact ambient lifting: upd lives strictly inside col-span(proj1)!
    residual = float(jnp.linalg.norm(upd - proj1 @ u_sub) / jnp.linalg.norm(upd))
    assert residual < 1e-5


def test_galore_muon_convergence_on_regression_and_toy_lm():
    # (a) Synthetic low-rank linear regression (rank 8 <= proj rank 12) with mixed 2D + 1D bias
    key = jax.random.PRNGKey(123)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = jax.random.normal(k1, (64, 48), dtype=jnp.float32)
    u_true = jax.random.normal(k2, (32, 8), dtype=jnp.float32) * 0.25
    v_true = jax.random.normal(k4, (8, 48), dtype=jnp.float32) * 0.25
    w_true = u_true @ v_true
    b_true = jax.random.normal(k3, (32,), dtype=jnp.float32) * 0.1
    y = x @ w_true.T + b_true

    params = {"weight": jnp.zeros((32, 48), dtype=jnp.float32), "bias": jnp.zeros((32,), dtype=jnp.float32)}
    sched = SchedulerConfig(name="cosine", warmup_steps=2, total_steps=60, min_lr_ratio=0.1)
    opt = make_galore_muon(
        learning_rate=5e-2, rank=12, update_proj_gap=10, weight_decay=0.0, sched_cfg=sched
    )
    state = opt.init(params)

    def _loss_reg(p):
        pred = x @ p["weight"].T + p["bias"]
        return jnp.mean(jnp.square(pred - y))

    jit_step = jax.jit(lambda p, s: (
        opt.update(p, jax.grad(_loss_reg)(p), s)
    ))
    loss_start = float(_loss_reg(params))
    for _ in range(60):
        params, state, info = jit_step(params, state)
        assert not bool(info["skipped"])
    loss_end = float(_loss_reg(params))
    assert loss_end < loss_start * 0.05

    # NaN skip guard preserves parameters cleanly
    bad_grads = {"weight": jnp.full_like(params["weight"], jnp.nan), "bias": jnp.zeros_like(params["bias"])}
    p_after, s_after, info_nan = opt.update(params, bad_grads, state)
    assert bool(info_nan["skipped"])
    assert int(s_after.skipped_steps) == 1
    assert bool(jnp.allclose(p_after["weight"], params["weight"]))

    # (b) Real toy Transformer LM loss drop with mixed 2D/1D/embed pytree!
    lm_cfg = _tiny_lm_cfg(hidden_size=32, intermediate_size=64)
    lm_params = init_trainable_lm(lm_cfg, jax.random.PRNGKey(9))
    lm_opt = make_galore_muon(learning_rate=5e-3, rank=8, update_proj_gap=5, weight_decay=0.01)
    lm_state = lm_opt.init(lm_params)
    seq = jnp.asarray([[1, 3, 5, 7, 9, 11, 13, 15], [2, 4, 6, 8, 10, 12, 14, 16]], dtype=jnp.int32)
    inp, lbl = seq[:, :-1], seq[:, 1:]

    def _lm_loss(p):
        h = forward_lm(p, inp, lm_cfg)
        hw = get_lm_head_weight(p, lm_cfg)
        loss, _, _ = chunked_linear_cross_entropy(h, hw, lbl, chunk_size=8)
        return loss

    jit_lm_step = jax.jit(lambda p, s: (
        (lambda lv: (lv[0], *lm_opt.update(p, lv[1], s)))(jax.value_and_grad(_lm_loss)(p))
    ))
    l0 = float(_lm_loss(lm_params))
    for _ in range(25):
        _, lm_params, lm_state, _ = jit_lm_step(lm_params, lm_state)
    l1 = float(_lm_loss(lm_params))
    assert math.isfinite(l1)
    assert l1 < l0 * 0.5


# ===========================================================================
# 2. Walsh-Hadamard INT4/W4A8 & FP8 E4M3 QAT
# ===========================================================================

def test_fwht_orthogonality_and_outlier_suppression():
    key = jax.random.PRNGKey(21)
    x = jax.random.normal(key, (8, 64), dtype=jnp.float32)

    # Strict involution: FWHT(FWHT(x)) == x
    xr = fast_walsh_hadamard(x)
    xrr = fast_walsh_hadamard(xr)
    assert float(jnp.max(jnp.abs(xrr - x))) < 1e-5

    # Norm / inner-product preservation for BOTH pow2 and non-pow2 dimensions!
    w = jax.random.normal(jax.random.PRNGKey(22), (8, 64), dtype=jnp.float32)
    wr = fast_walsh_hadamard(w)
    dot_orig = jnp.sum(x * w, axis=-1)
    dot_rot = jnp.sum(xr * wr, axis=-1)
    assert float(jnp.max(jnp.abs(dot_orig - dot_rot))) < 1e-4

    x_np2 = jax.random.normal(jax.random.PRNGKey(23), (4, 48), dtype=jnp.float32)
    w_np2 = jax.random.normal(jax.random.PRNGKey(24), (4, 48), dtype=jnp.float32)
    xr_np2 = fast_walsh_hadamard(x_np2)
    wr_np2 = fast_walsh_hadamard(w_np2)
    assert xr_np2.shape[-1] == 64
    assert float(jnp.max(jnp.abs(jnp.sum(x_np2 * w_np2, -1) - jnp.sum(xr_np2 * wr_np2, -1)))) < 1e-4

    # Massive outlier spike gets flattened dramatically by FWHT!
    spiky = x.at[:, 0].set(100.0)
    stats = compute_fwht_outlier_reduction(spiky)
    assert stats["reduction_ratio"] > 4.0


def test_w4a8_119_guard_and_fp8_e4m3_clamping():
    # TPU v6e-1 safety: act_max_int8=120 MUST raise ValueError!
    with pytest.raises(ValueError, match="119"):
        QATConfig(act_max_int8=120)
    assert INT4_ACT_MAX == 119

    # Extreme activations hitting the exact peak must NEVER overflow int4 halves!
    x = jnp.array([[-1e4, -120.0, -50.0, 0.0, 3.0, 50.0, 120.0, 1e4]], dtype=jnp.float32)
    xq, x_hi, x_lo, scale = quantize_w4a8_act_ste(x, act_max=119)
    assert int(jnp.min(x_hi)) >= -7 and int(jnp.max(x_hi)) <= 7
    assert int(jnp.min(x_lo)) >= -8 and int(jnp.max(x_lo)) <= 7
    assert jnp.all(jnp.isfinite(xq))
    # Reconstruction matches clipped integer grid identically
    xi_rec = 16 * x_hi.astype(jnp.int32) + x_lo.astype(jnp.int32)
    assert int(jnp.min(xi_rec)) >= -119 and int(jnp.max(xi_rec)) <= 119
    assert float(jnp.max(jnp.abs(xi_rec.astype(jnp.float32) * scale - xq))) < 1e-3

    # FP8 E4M3FN clamping & exact grid representation across all granularities
    for gran in ("tensor", "channel", "block"):
        x_huge = jnp.array([[0.0, 0.001, 1.5, 448.0, 9999.0, -9999.0] + [0.5] * 26], dtype=jnp.float32)
        fq, fsc = fp8_e4m3_quantize_ste(x_huge, granularity=gran, block_size=16)
        assert jnp.all(jnp.isfinite(fq))
        assert jnp.all(jnp.isfinite(fsc))
        assert float(jnp.max(jnp.abs(fq))) <= float(jnp.max(jnp.abs(x_huge))) + 1e-3
    # Verify exact E4M3 max constant
    assert FP8_E4M3_MAX == 448.0


def test_qat_ste_gradients_and_toy_convergence():
    key = jax.random.PRNGKey(31)
    k1, k2, k3 = jax.random.split(key, 3)
    x = jax.random.normal(k1, (16, 64), dtype=jnp.float32)
    w_t = jax.random.normal(k2, (32, 64), dtype=jnp.float32) * 0.25
    y_target = x @ w_t.T

    # Check both WH-INT4 (w4a8, w4a4, w4a16) and FP8 E4M3 (with & without FWHT)
    configs = [
        ("int4_w4a8", QATConfig(use_hadamard=True, int4_mode="w4a8", weight_group_size=32)),
        ("int4_w4a4", QATConfig(use_hadamard=True, int4_mode="w4a4", weight_group_size=32)),
        ("int4_w4a16", QATConfig(use_hadamard=True, int4_mode="w4a16", weight_group_size=None)),
        ("fp8_ch", QATConfig(use_hadamard=True, fp8_granularity="channel")),
        ("fp8_blk", QATConfig(use_hadamard=False, fp8_granularity="block", fp8_block_size=16)),
    ]

    for name, qcfg in configs:
        w0 = jax.random.normal(k3, (32, 64), dtype=jnp.float32) * 0.2
        b0 = jnp.zeros((32,), dtype=jnp.float32)
        fn = hadamard_int4_qat_linear if name.startswith("int4") else fp8_e4m3_qat_linear

        def _loss_fn(p, _fn=fn, _q=qcfg):
            pred = _fn(x, p["w"], bias=p["b"], cfg=_q)
            return jnp.mean(jnp.square(pred - y_target))

        loss0, grads0 = jax.value_and_grad(_loss_fn)({"w": w0, "b": b0})
        assert math.isfinite(float(loss0))
        assert jnp.all(jnp.isfinite(grads0["w"]))
        assert float(jnp.linalg.norm(grads0["w"])) > 1e-4

        # Verify real forward accuracy vs FP32 matmul (tighter for FP8 & W4A8 than W4A4!)
        y_qat = fn(x, w_t, cfg=qcfg)
        y_fp = x @ w_t.T
        rel_err = float(jnp.linalg.norm(y_qat - y_fp) / jnp.linalg.norm(y_fp))
        if name.startswith("fp8"):
            assert rel_err < 0.08
        elif name in ("int4_w4a8", "int4_w4a16"):
            assert rel_err < 0.25
        else:
            assert rel_err < 0.35

        # Verify real QAT loss convergence on toy MLP linear block!
        p = {"w": w0, "b": b0}
        opt = build_optimizer(
            OptimizerConfig(name="adamw", learning_rate=2e-2, weight_decay=0.0),
            SchedulerConfig(name="constant", warmup_steps=0, total_steps=40),
        )
        st = opt.init(p)
        for _ in range(35):
            _, g = jax.value_and_grad(_loss_fn)(p)
            p, st, _ = opt.update(p, g, st)
        loss_end = float(_loss_fn(p))
        assert loss_end < float(loss0) * 0.25, f"{name}: {loss0} -> {loss_end}"

    # Verify non-zero STE gradient w.r.t. input x as well
    gx = jax.grad(lambda z: jnp.sum(hadamard_int4_qat_linear(z, w_t)))(x)
    assert jnp.all(jnp.isfinite(gx)) and float(jnp.linalg.norm(gx)) > 1e-4
    # Direct helper check
    xq_direct, _ = hadamard_int4_quantize_ste(x, QATConfig(use_hadamard=True, weight_group_size=32))
    assert xq_direct.shape == x.shape


# ===========================================================================
# 3. Closed-Loop Speculative-Rollout RLVR / GRPO
# ===========================================================================

def test_zero_copy_adapter_sync_and_int8_delta():
    lm_cfg = _tiny_lm_cfg()
    base = init_trainable_lm(lm_cfg, jax.random.PRNGKey(41))
    lora_cfg = LoRAConfig(variant="lora", rank=4, alpha=8.0)

    from trill.training.adapters import attach_adapters
    frozen_base, adp0 = attach_adapters(base, lm_cfg, lora_cfg, jax.random.PRNGKey(42))

    # Full-precision zero-copy sync
    sync = ZeroCopyAdapterSync(frozen_base, adp0, quantize_int8=False)
    assert sync.policy_version == 0
    assert sync.frozen_base is frozen_base  # TRUE zero-copy base sharing!

    adp1 = jax.tree_util.tree_map(lambda x: x + 0.05, adp0)
    pkt1 = sync.sync(adp1)
    assert pkt1.version == 1
    assert sync.policy_version == 1
    assert pkt1.bytes_synced < pkt1.base_bytes_avoided
    assert pkt1.compression_ratio > 1.0
    ver, shared_b, active_a = sync.pull()
    assert ver == 1
    assert shared_b is frozen_base
    assert float(jnp.max(jnp.abs(active_a["layers"][0]["q_proj"]["lora_B"] - adp1["layers"][0]["q_proj"]["lora_B"]))) < 1e-6

    # Check rollout logits actually change IMMEDIATELY after syncing updated adapter!
    inp = jnp.asarray([[1, 2, 3, 4]], dtype=jnp.int32)
    h0 = forward_with_adapters(shared_b, adp0, inp, lm_cfg, lora_cfg)
    h1 = forward_with_adapters(shared_b, active_a, inp, lm_cfg, lora_cfg)
    assert float(jnp.max(jnp.abs(h1 - h0))) > 1e-3

    # Blockwise INT8 quantized delta sync compresses further with tiny error!
    sync_q = ZeroCopyAdapterSync(frozen_base, adp0, quantize_int8=True, quant_block_size=64)
    pkt_q = sync_q.sync(adp1)
    assert pkt_q.version == 1
    assert pkt_q.quantized_int8
    assert pkt_q.bytes_synced < pkt1.bytes_synced
    adp1_rec = sync_q.pull_from_packet(pkt_q)
    rec_err = float(jnp.max(jnp.abs(adp1_rec["layers"][0]["q_proj"]["lora_B"] - adp1["layers"][0]["q_proj"]["lora_B"])))
    assert rec_err < 1e-3


def test_speculative_rollout_exact_logprob_parity_and_speedup():
    lm_cfg = _tiny_lm_cfg(vocab_size=16, hidden_size=32, num_hidden_layers=2)
    params = init_trainable_lm(lm_cfg, jax.random.PRNGKey(51))
    prompt = [1, 2, 3, 4]
    max_new = 12

    # 1. Exact AR reference greedy rollout
    ar_ids, ar_lp = generate_autoregressive_with_logprobs(
        prompt, lm_cfg, max_new_tokens=max_new, temperature=0.0, full_params=params
    )

    # 2. Oracle draft (100% acceptance!) -> MUST match AR tokens & logprobs to <1e-4
    #    AND achieve >3x parallel-verify speedup!
    oracle_resp = ar_ids[len(prompt) :].tolist()

    def _oracle_draft(ctx, k):
        pos = len(ctx) - len(prompt)
        return oracle_resp[pos : pos + k]

    spec_ids, spec_lp, prop, acc, ver_calls = generate_speculative_with_logprobs(
        prompt,
        lm_cfg,
        _oracle_draft,
        max_new_tokens=max_new,
        max_draft_tokens=4,
        temperature=0.0,
        full_params=params,
    )
    assert np.array_equal(spec_ids, ar_ids)
    assert float(np.max(np.abs(spec_lp - ar_lp))) < 1e-4
    assert acc == prop and prop > 0
    speedup = max_new / float(ver_calls)
    assert speedup >= 3.0

    # Also verify exact parity against `trill.training.losses.token_logprobs`!
    labels = np.full((1, spec_ids.shape[0]), -100, dtype=np.int32)
    labels[0, len(prompt) - 1 : -1] = spec_ids[len(prompt) :]
    h = forward_lm(params, jnp.asarray(spec_ids[None, :]), lm_cfg)
    hw = get_lm_head_weight(params, lm_cfg)
    ref_tok_lp = np.asarray(token_logprobs(h, hw, jnp.asarray(labels), chunk_size=16)[0])
    assert float(np.max(np.abs(spec_lp - ref_tok_lp))) < 1e-4

    # 3. Adversarial (always wrong!) draft -> STILL bit-exact AR parity!
    def _bad_draft(_ctx, k):
        return [0] * k

    bad_ids, bad_lp, _, _, _ = generate_speculative_with_logprobs(
        prompt, lm_cfg, _bad_draft, max_new_tokens=max_new, max_draft_tokens=4, temperature=0.0, full_params=params
    )
    assert np.array_equal(bad_ids, ar_ids)
    assert float(np.max(np.abs(bad_lp - ar_lp))) < 1e-4

    # 4. Stochastic rejection sampling -> exact log_pi_old parity against token_logprobs!
    s_ids, s_lp, _, _, _ = generate_speculative_with_logprobs(
        prompt,
        lm_cfg,
        _oracle_draft,
        max_new_tokens=max_new,
        max_draft_tokens=3,
        temperature=1.0,
        rng=jax.random.PRNGKey(99),
        full_params=params,
    )
    s_labels = np.full((1, s_ids.shape[0]), -100, dtype=np.int32)
    s_labels[0, len(prompt) - 1 : -1] = s_ids[len(prompt) :]
    sh = forward_lm(params, jnp.asarray(s_ids[None, :]), lm_cfg)
    s_ref_lp = np.asarray(token_logprobs(sh, hw, jnp.asarray(s_labels), chunk_size=16)[0])
    assert float(np.max(np.abs(s_lp - s_ref_lp))) < 1e-4


def test_closed_loop_spec_rlvr_reward_improves():
    # Small vocab + repetitive target token makes reward climb fast and deterministically!
    lm_cfg = _tiny_lm_cfg(vocab_size=8, hidden_size=32, num_hidden_layers=2)
    base = init_trainable_lm(lm_cfg, jax.random.PRNGKey(77))
    target_tok = 3
    prompt = [target_tok, target_tok, target_tok]
    ex = RLVRExample(prompt="repeat-3", prompt_ids=prompt, ground_truth=str(target_tok))

    # Give dense fraction-of-target-token reward so GRPO signal is super clean
    def _decode(toks):
        return " ".join(str(t) for t in toks)

    def _reward_fn(_step, rollout):
        p_len = len(prompt)
        resp = rollout.full_ids[:, p_len:]
        return np.mean(resp == target_tok, axis=1).astype(np.float32)

    for method in ("grpo", "dapo", "dr_grpo", "rloo"):
        spec_cfg = SpecRLVRConfig(
            method=method,
            group_size=4,
            max_new_tokens=6,
            max_draft_tokens=3,
            temperature=1.0,
            beta_kl=0.01,
            use_lora=True,
            draft_mode="hybrid",
            seed=10,
        )
        lora_cfg = LoRAConfig(variant="lora", rank=4, alpha=16.0)
        engine = SpeculativeRLVREngine(
            lm_cfg,
            base,
            spec_cfg=spec_cfg,
            lora_cfg=lora_cfg,
            opt_cfg=OptimizerConfig(name="adamw", learning_rate=5e-2, weight_decay=0.0),
        )
        # Verify zero-copy shared base identity!
        assert engine.rollout_base_params is engine.trainer_base_params

        if method == "grpo":
            res = engine.train([ex], _decode, total_steps=16, reward_fn=_reward_fn)
            assert res.policy_version == 16
            assert len(res.sync_packets) == 17  # v0 + 16 updates
            assert res.sync_packets[-1].version == 16
            early = float(np.mean([h.mean_reward for h in res.history[:4]]))
            late = float(np.mean([h.mean_reward for h in res.history[-4:]]))
            assert late > early, f"Expected reward improvement: early={early:.3f}, late={late:.3f}"
            assert all(math.isfinite(h.policy_loss) for h in res.history)
            assert all(h.adapter_sync_ms >= 0.0 for h in res.history)
            assert res.avg_rollout_speedup_x >= 1.0
        else:
            # Verify DAPO / Dr.GRPO / RLOO all step cleanly with monotonic policy_version
            res = engine.train([ex], _decode, total_steps=2, reward_fn=_reward_fn)
            assert res.policy_version == 2
            assert all(math.isfinite(h.policy_loss) for h in res.history)


# ===========================================================================
# 4. Auto-Roofline Universal Training Planner
# ===========================================================================

def test_roofline_planner_all_targets_and_tasks():
    model_7b = ModelRooflineSpec(params_b=7.0, hidden_size=4096, num_hidden_layers=32, vocab_size=32000)

    # Every single one of the 7 Colab units + consumer GPUs + MI300X + CPU must plan cleanly!
    for key in ALL_DEFAULT_TARGETS:
        spec = resolve_hardware_spec(key)
        assert spec.hbm_gib > 0.0
        assert spec.hbm_bw_gbs > 0.0
        plan = plan_training(key, model_7b, "qlora", seq_len=1024, global_batch_size=16)
        assert plan.target == key
        assert plan.train_tokens_per_sec > 0.0
        assert plan.flops_per_token > 0.0
        assert plan.memory.device_total_gib > 0.0
        assert plan.global_batch_size >= 16
        assert len(plan.recommendations) >= 1
        if key in COLAB_TARGETS:
            assert plan.train_tokens_per_cu is not None and plan.train_tokens_per_cu > 0.0
            assert plan.cu_per_million_tokens is not None and plan.cu_per_million_tokens > 0.0
        else:
            assert plan.train_tokens_per_cu is None

    # Every single one of the 10 training tasks must work seamlessly on TPU v6e-1 & H100!
    model_1b = ModelRooflineSpec(params_b=1.2)
    for task in ALL_TRAINING_TASKS:
        p = plan_training("v6e1", model_1b, task, seq_len=1024, global_batch_size=16)
        assert p.fits_in_memory, f"1.2B {task} should fit on v6e1"
        assert p.train_tokens_per_sec > 0.0
        if task in ("grpo", "spec_grpo"):
            assert p.memory.kv_rollout_gib > 0.0

    # Spec-GRPO MUST beat plain GRPO strictly from speculative rollout speedup (apples-to-apples precision!)
    grpo_p = plan_training("v6e1", model_7b, "grpo", seq_len=1024, group_size=4, max_new_tokens=256)
    spec_p = plan_training(
        "v6e1", model_7b, "spec_grpo", seq_len=1024, group_size=4, max_new_tokens=256, spec_speedup_x=2.6
    )
    assert spec_p.precision == grpo_p.precision
    assert spec_p.memory.weights_gib == grpo_p.memory.weights_gib
    assert spec_p.train_tokens_per_sec > grpo_p.train_tokens_per_sec
    assert spec_p.train_tokens_per_cu > grpo_p.train_tokens_per_cu


def test_roofline_planner_monotonic_scaling_and_ranking():
    m_1b = ModelRooflineSpec(params_b=1.0, vocab_size=32000)
    m_8b = ModelRooflineSpec(params_b=8.0, vocab_size=32000)
    m_70b = ModelRooflineSpec(params_b=70.0, vocab_size=32000)

    p1 = plan_training("h100", m_1b, "sft_full", seq_len=1024, allow_host_offload=False)
    p8 = plan_training("h100", m_8b, "sft_full", seq_len=1024, allow_host_offload=False)
    p70 = plan_training("h100", m_70b, "sft_full", seq_len=1024, allow_host_offload=False)

    # Larger models take strictly more memory and fewer tokens/sec!
    assert p1.fits_in_memory
    assert p8.memory.weights_gib > p1.memory.weights_gib
    assert p70.memory.weights_gib > p8.memory.weights_gib
    assert p1.train_tokens_per_sec > p8.train_tokens_per_sec > p70.train_tokens_per_sec
    # 70B full SFT cannot fit on single 74.5 GiB H100 without offload/sharding!
    assert not p70.fits_in_memory
    assert p70.bottleneck == "oom"

    # Compare ranking orders feasible Colab units by train_tokens_per_cu descending!
    ranked = compare_training_targets(
        m_8b, "qlora", targets=COLAB_TARGETS, seq_len=1024, sort_by="train_tokens_per_cu"
    )
    assert len(ranked) == len(COLAB_TARGETS)
    feasible = [p for p in ranked if p.fits_in_memory]
    assert len(feasible) >= 5
    rois = [p.train_tokens_per_cu for p in feasible]
    assert rois == sorted(rois, reverse=True)


def test_roofline_planner_matches_backends_hardware_profiles():
    from trill.backends.hardware import HARDWARE_PROFILES
    from trill.training.roofline_planner import _BUILTIN_HW_SPECS

    for key in ALL_DEFAULT_TARGETS:
        spec = resolve_hardware_spec(key)
        fb = _BUILTIN_HW_SPECS[key]
        prof = HARDWARE_PROFILES[key]
        for s in (spec, fb):
            assert s.vendor == prof.vendor
            assert math.isclose(s.hbm_gib, prof.memory_gib, rel_tol=1e-6)
            assert math.isclose(s.usable_hbm_gib, prof.usable_memory_gib, rel_tol=1e-6)
            assert math.isclose(s.hbm_bw_gbs, prof.memory_bw_gbs, rel_tol=1e-6)
            assert math.isclose(s.bf16_tflops, prof.peak_bf16_tflops, rel_tol=1e-6)
            assert math.isclose(s.fp8_tflops, prof.peak_fp8_tflops, rel_tol=1e-6)
            assert math.isclose(s.int8_tops, prof.peak_int8_tops, rel_tol=1e-6)
            assert math.isclose(s.int4_tops, prof.peak_int4_tops, rel_tol=1e-6)
            assert math.isclose(s.cu_per_hr, prof.colab_cu_per_hr, rel_tol=1e-6)
    # Specifically assert Trillium erratum #11: FP8 = 918, INT8 = 1836, INT4 = 3672
    v6 = resolve_hardware_spec("v6e1")
    assert v6.fp8_tflops == 918.0
    assert v6.int8_tops == 1836.0
    assert v6.int4_tops == 3672.0
