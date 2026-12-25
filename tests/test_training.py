"""Comprehensive CPU-runnable test suite for `trill.training`."""
from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.training import (
    CheckpointConfig,
    CheckpointManager,
    DataConfig,
    FineTuneConfig,
    FineTuner,
    INT4_ACT_MAX,
    KTOExample,
    LoRAConfig,
    LossSpikeGuard,
    OptimizerConfig,
    PostTrainConfig,
    PostTrainer,
    PreferenceExample,
    PretrainConfig,
    PreTrainer,
    RematConfig,
    ResumableBatcher,
    RLVRExample,
    SchedulerConfig,
    TPU_V6E1_HBM_GIB,
    TrainableLMConfig,
    TrainingJobManager,
    TrainingRunner,
    align_m_sublane,
    attach_adapters,
    build_adapter_lr_multipliers,
    build_optimizer,
    build_packed_causal_mask,
    build_schedule,
    chunked_linear_cross_entropy,
    compute_group_advantages,
    compute_logits,
    config_from_hf_dict,
    constant_schedule,
    cosine_schedule,
    count_params,
    default_reward_registry,
    dequantize_state_int8,
    dequantize_weight_qlora,
    distillation_loss,
    dpo_loss,
    estimate_training_memory_gb,
    forward_lm,
    forward_with_adapters,
    from_trill_safetensors,
    grpo_loss,
    init_expert_bias,
    init_trainable_lm,
    ipo_loss,
    iter_jsonl,
    kto_loss,
    linear_schedule,
    load_adapter_safetensors,
    make_hadamard_matrix,
    merge_adapters,
    naive_linear_cross_entropy,
    newton_schulz_5,
    orpo_loss,
    pack_sequences,
    quantize_state_int8,
    quantize_weight_qlora,
    recommend_tpu_v6e_config,
    rloo_loss,
    save_adapter_safetensors,
    schulman_k3_kl,
    simpo_loss,
    to_trill_safetensors,
    tokenize_sft_example,
    unmerge_adapters,
    update_expert_bias,
    wsd_schedule,
)


def _tiny_cfg(**overrides) -> TrainableLMConfig:
    base = dict(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        remat_policy="full",
        dtype="float32",
    )
    base.update(overrides)
    return TrainableLMConfig(**base)


# ---------------------------------------------------------------------------
# 1. Config, TPU v6e-1 Invariants & HBM Memory Estimator
# ---------------------------------------------------------------------------

def test_tpu_v6e_invariants_and_hbm_estimator():
    assert INT4_ACT_MAX == 119
    assert align_m_sublane(0) == 8
    assert align_m_sublane(1) == 8
    assert align_m_sublane(8) == 8
    assert align_m_sublane(9) == 16
    assert align_m_sublane(257) == 264

    cfg_8b = {
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "vocab_size": 128256,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
    }
    full_est = estimate_training_memory_gb(cfg_8b, mode="finetune", method="full", batch_size=2, seq_len=2048, remat="none")
    remat_est = estimate_training_memory_gb(cfg_8b, mode="finetune", method="full", batch_size=2, seq_len=2048, remat="full")
    qlora_est = estimate_training_memory_gb(cfg_8b, mode="finetune", method="qlora", batch_size=2, seq_len=2048, remat="full", opt_state_bits=8)

    assert full_est.total_gib > remat_est.total_gib
    assert qlora_est.total_gib < remat_est.total_gib
    assert qlora_est.weights_gib < full_est.weights_gib
    assert qlora_est.fits is True
    assert qlora_est.total_gib < TPU_V6E1_HBM_GIB

    # Chunked CE uses dramatically less logit HBM than naive CE
    chunked = estimate_training_memory_gb(cfg_8b, batch_size=4, seq_len=4096, chunked_ce=True, ce_chunk_size=256)
    naive = estimate_training_memory_gb(cfg_8b, batch_size=4, seq_len=4096, chunked_ce=False)
    assert chunked.logits_gib < naive.logits_gib * 0.05

    rec = recommend_tpu_v6e_config(cfg_8b, mode="finetune", method="full", seq_len=2048)
    assert rec.estimate.fits is True
    assert rec.method in ("lora", "qlora", "full")

    # Serialization round-trip
    fc = FineTuneConfig(method="dora", lora=LoRAConfig(rank=8, alpha=16.0))
    assert FineTuneConfig.from_dict(fc.to_dict()).lora.use_dora is True


# ---------------------------------------------------------------------------
# 2. Optimizers (AdamW, INT8 AdamW, Muon, Adafactor, Lion) & Schedules
# ---------------------------------------------------------------------------

def test_schedules_and_spike_guard():
    assert float(cosine_schedule(0, 1e-3, 10, 100)) < 1e-3
    assert math.isclose(float(cosine_schedule(9, 1e-3, 10, 100)), 1e-3, rel_tol=1e-5)
    assert math.isclose(float(cosine_schedule(100, 1e-3, 10, 100, min_lr_ratio=0.1)), 1e-4, rel_tol=1e-5)

    # WSD stays flat during stable phase and decays at the tail
    assert math.isclose(float(wsd_schedule(50, 1e-3, 10, 100, decay_ratio=0.2)), 1e-3, rel_tol=1e-5)
    assert float(wsd_schedule(99, 1e-3, 10, 100, decay_ratio=0.2)) < 2e-4
    assert math.isclose(float(linear_schedule(55, 1e-3, 10, 100, min_lr_ratio=0.0)), 5e-4, rel_tol=1e-2)
    assert math.isclose(float(constant_schedule(99, 1e-3, 10)), 1e-3, rel_tol=1e-5)

    guard = LossSpikeGuard(spike_factor=5.0, warmup_steps=3)
    for v in (1.0, 1.0, 1.0, 1.0):
        assert guard.check(v) is False
    assert guard.check(10.0) is True
    assert guard.check(float("nan")) is True
    assert guard.spikes_detected == 2


def test_newton_schulz_orthogonality():
    k = jax.random.PRNGKey(0)
    g = jax.random.normal(k, (16, 8), dtype=jnp.float32)
    o = newton_schulz_5(g, steps=5)
    assert o.shape == g.shape
    sv = jnp.linalg.svd(o, compute_uv=False)
    # Newton-Schulz maps singular values near ~0.7-1.3 (well-conditioned!)
    assert float(jnp.min(sv)) > 0.5
    assert float(jnp.max(sv)) < 1.5


def test_int8_optimizer_state_roundtrip():
    x = jax.random.normal(jax.random.PRNGKey(1), (32, 37), dtype=jnp.float32)
    qs = quantize_state_int8(x, block_size=128)
    assert qs.q.dtype == jnp.int8
    xr = dequantize_state_int8(qs, x.shape)
    rel_err = float(jnp.linalg.norm(xr - x) / jnp.linalg.norm(x))
    assert rel_err < 0.02


@pytest.mark.parametrize("opt_name,bits", [("adamw", 32), ("adamw", 8), ("muon", 32), ("adafactor", 32), ("lion", 32)])
def test_all_optimizers_converge_and_guard_nan(opt_name, bits):
    target = jax.random.normal(jax.random.PRNGKey(42), (8, 8), dtype=jnp.float32) * 0.5
    params = {"w": jnp.zeros((8, 8), dtype=jnp.float32), "b": jnp.zeros((8,), dtype=jnp.float32)}
    opt = build_optimizer(
        OptimizerConfig(name=opt_name, learning_rate=0.05, weight_decay=0.0, state_quant_bits=bits, muon_adjust_lr_fn="match_rms"),
        SchedulerConfig(name="cosine", warmup_steps=2, total_steps=60, min_lr_ratio=0.05),
    )
    state = opt.init(params)

    def loss_fn(p):
        return jnp.mean(jnp.square(p["w"] - target)) + jnp.mean(jnp.square(p["b"] - 0.5))

    init_loss = float(loss_fn(params))
    for _ in range(50):
        grads = jax.grad(loss_fn)(params)
        params, state, _ = opt.update(params, grads, state)
    final_loss = float(loss_fn(params))
    assert final_loss < init_loss * 0.15

    # NaN gradient guard must skip update without corrupting weights!
    bad_grads = jax.tree_util.tree_map(lambda x: jnp.full_like(x, jnp.nan), params)
    params_after, state_after, info = opt.update(params, bad_grads, state)
    assert bool(info["skipped"]) is True
    assert int(state_after.skipped_steps) == 1
    assert bool(jnp.all(jnp.isfinite(params_after["w"])))
    assert np.allclose(params_after["w"], params["w"])


# ---------------------------------------------------------------------------
# 3. Packing, Zero Cross-Doc Leakage & SFT Assistant Masking
# ---------------------------------------------------------------------------

def test_sequence_packing_zero_cross_doc_leakage():
    doc_a = [1, 2, 3, 4, 5]
    doc_b = [10, 11, 12, 13]
    packed = pack_sequences([doc_a, doc_b], max_seq_len=12, pad_token_id=0)
    assert packed.input_ids.shape == (1, 12)
    assert packed.position_ids[0, :5].tolist() == [0, 1, 2, 3, 4]
    assert packed.position_ids[0, 5:9].tolist() == [0, 1, 2, 3]
    assert packed.doc_ids[0, :5].tolist() == [0] * 5
    assert packed.doc_ids[0, 5:9].tolist() == [1] * 4
    assert packed.doc_ids[0, 9:].tolist() == [-1] * 3
    # Boundary label at end of doc_a MUST be -100!
    assert packed.labels[0, 4] == -100
    assert packed.labels[0, 8] == -100

    # Verify transformer outputs for doc_a are 100% invariant when doc_b tokens change!
    cfg = _tiny_cfg(num_hidden_layers=2, dtype="float32")
    params = init_trainable_lm(cfg, jax.random.PRNGKey(3))
    ids_1 = jnp.asarray(packed.input_ids)
    ids_2 = ids_1.at[0, 5:9].set(jnp.asarray([20, 21, 22, 23]))
    pos = jnp.asarray(packed.position_ids)
    docs = jnp.asarray(packed.doc_ids)

    h1 = forward_lm(params, ids_1, cfg, position_ids=pos, doc_ids=docs)
    h2 = forward_lm(params, ids_2, cfg, position_ids=pos, doc_ids=docs)
    # Zero leakage into doc_a!
    assert float(jnp.max(jnp.abs(h1[0, :5] - h2[0, :5]))) < 1e-6
    # Mask helper agrees
    mask = build_packed_causal_mask(packed.doc_ids)
    assert mask[0, 0, 5, 4] == False  # noqa: E712


def test_sft_assistant_only_masking_and_rewards():
    msgs = [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
    ]
    ids, mask = tokenize_sft_example(msgs, lambda s: [ord(c) for c in s], template="chatml", max_seq_len=512)
    assert len(ids) == len(mask)
    assert sum(mask) > 0
    assert mask[0] == 0.0  # system masked
    assert mask[-1] == 1.0  # assistant unmasked

    reg = default_reward_registry()
    assert reg.score("exact_match", " 42 ", "42") == 1.0
    assert reg.score("math_equivalence", "Therefore \\boxed{\\frac{1}{2}}", "0.5") == 1.0
    assert reg.score("math_equivalence", "Answer is \\boxed{7}", "8") == 0.0
    assert reg.score("json_schema", '```json\n{"a": 1, "b": 2}\n```', "", {"required_keys": ["a", "b"]}) == 1.0
    assert reg.score("think_format", "<think>step</think>\nfinal", "") == 1.0
    assert reg.score("think_format", "<think></think>final", "") == 0.0
    comp = reg.make_composite([("think_format", 1.0), ("math_equivalence", 3.0)])
    assert math.isclose(comp("<think>ok</think> \\boxed{4}", "4"), 1.0)


# ---------------------------------------------------------------------------
# 4. Chunked Linear Cross-Entropy Exact Value & Gradient Parity
# ---------------------------------------------------------------------------

def test_chunked_ce_matches_naive_value_and_grad():
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(11), 3)
    h = jax.random.normal(k1, (2, 11, 16), dtype=jnp.float32)
    w = jax.random.normal(k2, (29, 16), dtype=jnp.float32) * 0.1
    y = jax.random.randint(k3, (2, 11), 0, 29).at[0, 3].set(-100)

    def naive_fn(hi, wi):
        return naive_linear_cross_entropy(hi, wi, y, label_smoothing=0.05, z_loss_coef=1e-3)[0]

    def chunked_fn(hi, wi):
        return chunked_linear_cross_entropy(hi, wi, y, chunk_size=5, label_smoothing=0.05, z_loss_coef=1e-3)[0]

    lv_n, (gh_n, gw_n) = jax.value_and_grad(naive_fn, argnums=(0, 1))(h, w)
    lv_c, (gh_c, gw_c) = jax.value_and_grad(chunked_fn, argnums=(0, 1))(h, w)

    assert math.isclose(float(lv_n), float(lv_c), rel_tol=1e-5, abs_tol=1e-5)
    assert float(jnp.max(jnp.abs(gh_n - gh_c))) < 1e-5
    assert float(jnp.max(jnp.abs(gw_n - gw_c))) < 1e-5


# ---------------------------------------------------------------------------
# 5. LoRA / rsLoRA / DoRA / QLoRA / MoE-LoRA Exact Merge & Save/Load
# ---------------------------------------------------------------------------

def test_hadamard_and_qlora_int4_guard():
    h = make_hadamard_matrix(32)
    assert np.allclose(h @ h.T, np.eye(32), atol=1e-5)
    w = jax.random.normal(jax.random.PRNGKey(2), (16, 32), dtype=jnp.float32)
    qb = quantize_weight_qlora(w, group_size=16, use_hadamard=True)
    # Strictly inside TPU v6e-1 signed int4 bounds!
    assert int(jnp.max(qb.q_hi)) <= 7
    assert int(jnp.min(qb.q_hi)) >= -7
    assert int(jnp.max(qb.q_lo)) <= 7
    assert int(jnp.min(qb.q_lo)) >= -8
    w_rec = dequantize_weight_qlora(qb, 16, 32)
    cos = float(jnp.sum(w * w_rec) / (jnp.linalg.norm(w) * jnp.linalg.norm(w_rec)))
    assert cos > 0.999


@pytest.mark.parametrize("variant", ["lora", "rslora", "dora", "qlora"])
def test_adapter_exact_merge_and_safetensors_roundtrip(tmp_path: Path, variant: str):
    lm_cfg = _tiny_cfg()
    lora_cfg = LoRAConfig(variant=variant, rank=4, alpha=8.0)
    base = init_trainable_lm(lm_cfg, jax.random.PRNGKey(7))
    frozen, adp = attach_adapters(base, lm_cfg, lora_cfg, jax.random.PRNGKey(8))

    # Perturb lora_B so delta != 0
    adp["layers"][0]["q_proj"]["lora_B"] = jax.random.normal(
        jax.random.PRNGKey(9), adp["layers"][0]["q_proj"]["lora_B"].shape
    ) * 0.1
    if variant == "dora":
        adp["layers"][0]["q_proj"]["lora_magnitude_vector"] *= 1.15

    ids = jnp.asarray([[1, 2, 3, 4, 5, 6]], dtype=jnp.int32)
    h_adp = forward_with_adapters(frozen, adp, ids, lm_cfg, lora_cfg)
    merged = merge_adapters(frozen, adp, lora_cfg)
    h_merged = forward_lm(merged, ids, lm_cfg)
    assert float(jnp.max(jnp.abs(h_adp - h_merged))) < 1e-4

    if variant in ("lora", "rslora"):
        unmerged = unmerge_adapters(merged, adp, lora_cfg)
        assert float(jnp.max(jnp.abs(unmerged["layers"][0]["q_proj"] - base["layers"][0]["q_proj"]))) < 1e-5

    # Save & load PEFT SafeTensors
    adp_dir = save_adapter_safetensors(tmp_path / f"adp_{variant}", adp, lora_cfg, meta={"step": 10})
    adp_loaded, cfg_loaded, meta_loaded = load_adapter_safetensors(adp_dir)
    assert cfg_loaded.variant == variant
    assert meta_loaded["step"] == 10
    assert float(jnp.max(jnp.abs(adp_loaded["layers"][0]["q_proj"]["lora_B"] - adp["layers"][0]["q_proj"]["lora_B"]))) == 0.0

    # LoRA+ LR multiplier check
    lp_cfg = LoRAConfig(variant="loraplus", rank=4, alpha=8.0, loraplus_lr_ratio=8.0)
    mults = build_adapter_lr_multipliers(adp, lp_cfg)
    assert mults["layers"][0]["q_proj"]["lora_B"] == 8.0
    assert mults["layers"][0]["q_proj"]["lora_A"] == 1.0


# ---------------------------------------------------------------------------
# 6. Post-Training Loss Math Invariants (KL >= 0, Stop-Grad, Sign Correctness)
# ---------------------------------------------------------------------------

def test_posttrain_loss_math_invariants():
    # Schulman k3 KL is strictly >= 0 and equals 0 at log_pi == log_ref
    lp = jnp.asarray([-1.0, -2.5, -0.3])
    assert float(jnp.max(jnp.abs(schulman_k3_kl(lp, lp)))) < 1e-6
    assert bool(jnp.all(schulman_k3_kl(lp - 0.7, lp) >= 0.0))
    assert bool(jnp.all(schulman_k3_kl(lp + 0.7, lp) >= 0.0))

    # DPO: increasing chosen logprob lowers loss; ref gradient is strictly 0
    pi_c = jnp.asarray([-2.0, -1.5])
    pi_r = jnp.asarray([-3.0, -2.5])
    ref_c = jnp.asarray([-2.5, -2.0])
    ref_r = jnp.asarray([-2.5, -2.0])
    g_ref_c = jax.grad(lambda rc: dpo_loss(pi_c, pi_r, rc, ref_r, beta=0.1)[0])(ref_c)
    assert float(jnp.max(jnp.abs(g_ref_c))) == 0.0
    loss_better = float(dpo_loss(pi_c + 1.0, pi_r, ref_c, ref_r, beta=0.1)[0])
    loss_base = float(dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1)[0])
    assert loss_better < loss_base

    # SimPO, ORPO, IPO, KTO
    assert float(simpo_loss(jnp.asarray([-1.0]), jnp.asarray([-3.0]), beta=2.0, gamma=0.5)[0]) < float(
        simpo_loss(jnp.asarray([-3.0]), jnp.asarray([-1.0]), beta=2.0, gamma=0.5)[0]
    )
    o_loss, o_pen, o_acc = orpo_loss(jnp.float32(1.5), jnp.asarray([-0.5]), jnp.asarray([-2.0]), lam=0.1)
    assert float(o_loss) > 1.5 and float(o_pen) > 0.0 and float(o_acc) == 1.0
    i_loss, _ = ipo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1)
    assert float(i_loss) >= 0.0
    k_loss, k_kl = kto_loss(jnp.asarray([-1.0, -2.0]), jnp.asarray([-1.5, -1.5]), jnp.asarray([1.0, 0.0]))
    assert math.isfinite(float(k_loss)) and float(k_kl) >= 0.0

    # Group advantages sum to ~0 per group
    rew = jnp.asarray([0.0, 1.0, 0.0, 1.0, 2.0, 4.0, 6.0, 8.0])
    adv = compute_group_advantages(rew, group_size=4)
    assert abs(float(jnp.sum(adv[:4]))) < 1e-5
    assert abs(float(jnp.sum(adv[4:]))) < 1e-5

    # GRPO loss & Dr. GRPO
    tok_lp = jnp.full((4, 6), -1.2)
    mask = jnp.ones((4, 6))
    g_loss, g_kl, g_cf = grpo_loss(tok_lp, tok_lp, tok_lp, adv[:4], mask, eps_low=0.2, eps_high=0.28, dr_grpo=True)
    assert math.isfinite(float(g_loss)) and float(g_kl) == 0.0 and float(g_cf) == 0.0

    # RLOO
    r_loss, _ = rloo_loss(jnp.asarray([-1.0, -2.0, -1.5, -3.0]), jnp.asarray([1.0, 0.0, 0.5, 0.0]), group_size=4)
    assert math.isfinite(float(r_loss))

    # Distillation modes
    s_l = jax.random.normal(jax.random.PRNGKey(1), (2, 4, 16))
    t_l = jax.random.normal(jax.random.PRNGKey(2), (2, 4, 16))
    y = jax.random.randint(jax.random.PRNGKey(3), (2, 4), 0, 16)
    for mode in ("forward_kl", "reverse_kl", "jsd"):
        dl, kl_v, ce_v = distillation_loss(s_l, t_l, labels=y, mode=mode)
        assert float(kl_v) >= 0.0 and float(ce_v) > 0.0 and math.isfinite(float(dl))
    _, zero_kl, _ = distillation_loss(t_l, t_l, mode="forward_kl")
    assert float(zero_kl) < 1e-5


# ---------------------------------------------------------------------------
# 7. End-to-End Real Loss Convergence Tests (Pretrain, SFT/PEFT, Post-Train)
# ---------------------------------------------------------------------------

def test_pretrain_moe_mtp_convergence_and_checkpoint_resume(tmp_path: Path):
    lm_cfg = _tiny_cfg(use_moe=True, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, num_mtp_heads=1)
    seqs = [
        [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4],
        [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4],
        [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5],
    ]
    ckpt_dir = tmp_path / "pt_ckpt"
    cfg = PretrainConfig(
        model_cfg=lm_cfg.to_dict(),
        optimizer=OptimizerConfig(name="adamw", learning_rate=8e-3, weight_decay=0.0),
        scheduler=SchedulerConfig(name="cosine", warmup_steps=2, total_steps=16),
        data=DataConfig(seq_len=12, batch_size=2),
        remat=RematConfig(policy="full", chunked_ce=True, ce_chunk_size=8),
        checkpoint=CheckpointConfig(output_dir=str(ckpt_dir), save_every=8, keep_last_k=2, format="safetensors"),
        eval_every=8,
        mtp_loss_coef=0.1,
    )
    trainer = PreTrainer(cfg, lm_cfg)
    res = trainer.fit(seqs, eval_seqs=seqs[:2])
    assert res.final_loss < res.history[0]["loss"] * 0.65
    assert res.final_eval_ppl is not None and math.isfinite(res.final_eval_ppl)
    assert res.expert_bias is not None and len(res.expert_bias) == 2

    # Resume from saved checkpoint and verify bit-exact restore
    latest = trainer.ckpt_mgr.latest_checkpoint()
    assert latest is not None
    loaded = trainer.ckpt_mgr.load(latest, res.params, opt_state_template=res.opt_state, expert_bias_template=res.expert_bias)
    assert loaded["step"] == 16
    assert float(jnp.max(jnp.abs(loaded["params"]["embed_tokens"] - res.params["embed_tokens"]))) == 0.0
    assert float(jnp.max(jnp.abs(loaded["expert_bias"][0] - res.expert_bias[0]))) == 0.0

    # SafeTensors model bridge round-trip
    flat = to_trill_safetensors(res.params, lm_cfg)
    rebuilt = from_trill_safetensors(flat, lm_cfg)
    assert float(jnp.max(jnp.abs(rebuilt["embed_tokens"] - res.params["embed_tokens"]))) == 0.0

    # Also verify MoE aux-free bias update pushes overloaded expert down
    b0 = init_expert_bias(lm_cfg)
    b1 = update_expert_bias(b0, [jnp.asarray([100.0, 0.0, 0.0, 0.0]), jnp.asarray([10.0, 10.0, 10.0, 10.0])], rate=0.01)
    assert float(b1[0][0]) < 0.0 and float(b1[0][1]) > 0.0


@pytest.mark.parametrize("method", ["full", "lora", "dora", "qlora"])
def test_finetune_real_convergence(tmp_path: Path, method: str):
    lm_cfg = _tiny_cfg(remat_policy="none")
    seqs = [
        [3, 4, 5, 6, 7, 8, 9, 10],
        [3, 4, 5, 6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15, 16, 17, 18],
        [11, 12, 13, 14, 15, 16, 17, 18],
    ]
    cfg = FineTuneConfig(
        model_cfg=lm_cfg.to_dict(),
        method=method,
        lora=LoRAConfig(variant=method if method != "full" else "lora", rank=4, alpha=16.0),
        optimizer=OptimizerConfig(name="adamw", learning_rate=1.5e-2, weight_decay=0.0),
        scheduler=SchedulerConfig(name="constant", warmup_steps=1, total_steps=15),
        data=DataConfig(seq_len=8, batch_size=2),
        remat=RematConfig(policy="none", chunked_ce=True, ce_chunk_size=8),
        eval_every=15,
    )
    tuner = FineTuner(cfg, lm_cfg)
    res = tuner.fit(seqs, eval_seqs=seqs[:2], export_dir=tmp_path / f"exp_{method}")
    assert res.final_loss < res.history[0]["loss"] * 0.75
    assert res.exported_path is not None
    if method != "full":
        assert res.trainable_params < res.total_params


@pytest.mark.parametrize("method", ["dpo", "simpo", "orpo", "ipo", "kto"])
def test_posttrain_preference_convergence(method: str):
    lm_cfg = _tiny_cfg(remat_policy="none")
    cfg = PostTrainConfig(
        model_cfg=lm_cfg.to_dict(),
        method=method,
        optimizer=OptimizerConfig(name="adamw", learning_rate=5e-3, weight_decay=0.0),
        scheduler=SchedulerConfig(name="constant", warmup_steps=1, total_steps=12),
        data=DataConfig(seq_len=10, batch_size=2),
        remat=RematConfig(policy="none", chunked_ce=True, ce_chunk_size=8),
        beta=0.5 if method != "simpo" else 2.0,
    )
    trainer = PostTrainer(cfg, lm_cfg)
    if method == "kto":
        data = [KTOExample([1, 2], [3, 4, 5], True), KTOExample([1, 2], [6, 7, 8], False)]
        res = trainer.fit_kto(data)
    else:
        data = [
            PreferenceExample([1, 2], [3, 4, 5], [9, 10, 11]),
            PreferenceExample([1, 3], [4, 5, 6], [12, 13, 14]),
        ]
        res = trainer.fit_preference(data)
    assert res.final_loss < res.history[0]["loss"]


def test_grpo_rloo_distill_convergence():
    lm_cfg = _tiny_cfg(remat_policy="none")
    rng = np.random.default_rng(123)
    ids = rng.integers(1, 20, size=(4, 10), dtype=np.int32)
    lbl = np.roll(ids, -1, axis=1)
    lbl[:, -1] = -100
    msk = np.ones((4, 10), dtype=np.float32)
    msk[:, -1] = 0.0
    rewards = np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float32)

    for method in ("grpo", "rloo"):
        cfg = PostTrainConfig(
            model_cfg=lm_cfg.to_dict(),
            method=method,
            group_size=4,
            optimizer=OptimizerConfig(name="adamw", learning_rate=5e-3, weight_decay=0.0),
            scheduler=SchedulerConfig(name="constant", warmup_steps=1, total_steps=8),
            remat=RematConfig(policy="none", chunked_ce=True, ce_chunk_size=8),
        )
        res = PostTrainer(cfg, lm_cfg).fit_rl(ids, lbl, msk, rewards)
        assert res.final_loss < res.history[0]["loss"]

    # Distillation converges toward teacher logits
    d_cfg = PostTrainConfig(
        model_cfg=lm_cfg.to_dict(),
        method="distill",
        kd_mode="forward_kl",
        optimizer=OptimizerConfig(name="adamw", learning_rate=1e-2, weight_decay=0.0),
        scheduler=SchedulerConfig(name="constant", warmup_steps=1, total_steps=12),
        remat=RematConfig(policy="none"),
    )
    d_res = PostTrainer(d_cfg, lm_cfg).fit_distill(ids[:2], lbl[:2])
    assert d_res.final_loss < d_res.history[0]["loss"] * 0.7


# ---------------------------------------------------------------------------
# 8. Data Batcher, JSONL Loader, Runner & TrainingJobManager
# ---------------------------------------------------------------------------

def test_resumable_batcher_and_job_manager(tmp_path: Path):
    # JSONL loader
    jpath = tmp_path / "data.jsonl"
    jpath.write_text('{"x": 1}\n{"x": 2}\n{"x": 3}\n', encoding="utf-8")
    assert len(list(iter_jsonl(jpath))) == 3

    # Deterministic resumable batcher
    b1 = ResumableBatcher(list(range(10)), batch_size=3, seed=7)
    first = b1.next_batch()
    snap = b1.state_dict()
    expected_next = b1.next_batch()

    b2 = ResumableBatcher(list(range(10)), batch_size=3, seed=7)
    b2.load_state_dict(snap)
    assert b2.next_batch() == expected_next
    assert len(first) == 3

    # TrainingJobManager lifecycle + telemetry JSONL
    mgr = TrainingJobManager(telemetry_dir=tmp_path / "telemetry")
    job = mgr.submit_job(
        "finetune",
        {
            "model_cfg": _tiny_cfg(remat_policy="none").to_dict(),
            "method": "lora",
            "scheduler": {"total_steps": 3},
            "data": {"seq_len": 8, "batch_size": 2},
            "checkpoint": {"output_dir": str(tmp_path / "ck")},
        },
    )
    done = mgr.wait_for_job(job.job_id, timeout=30.0)
    assert done is not None and done.status == "completed"
    assert done.step == 3
    metrics = mgr.get_metrics(job.job_id)
    assert len(metrics) == 3
    assert (tmp_path / "telemetry" / f"{job.job_id}.jsonl").exists()
    assert len(mgr.list_jobs()) == 1

    # HF config bridge + runner estimate
    lm_from_hf = config_from_hf_dict({"vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4})
    est = TrainingRunner().estimate_memory(lm_from_hf, mode="finetune", method="lora", batch_size=2, seq_len=64)
    assert est.fits is True


def test_online_rlvr_persists_opt_state_across_steps():
    lm_cfg = _tiny_cfg(remat_policy="none")
    cfg = PostTrainConfig(
        model_cfg=lm_cfg.to_dict(),
        method="grpo",
        group_size=2,
        max_new_tokens=4,
        optimizer=OptimizerConfig(name="adamw", learning_rate=1e-3, weight_decay=0.0),
        scheduler=SchedulerConfig(name="cosine", warmup_steps=1, total_steps=5),
        remat=RematConfig(policy="none", chunked_ce=True, ce_chunk_size=8),
        verifier_name="exact_match",
    )
    prompts = [RLVRExample(prompt="1+1", prompt_ids=[1, 2, 3], ground_truth="2")]
    trainer = PostTrainer(cfg, lm_cfg)
    res = trainer.fit_rlvr_online(prompts, lambda toks: str(toks[0] % 3), total_steps=3)
    assert res.final_step == 3
    assert len(res.history) == 3
    assert int(res.opt_state.step) == 3
    assert all(math.isfinite(r["loss"]) for r in res.history)


@pytest.mark.parametrize("variant", ["lora", "dora", "qlora"])
def test_adapter_remat_grad_parity(variant: str):
    cfg_none = _tiny_cfg(remat_policy="none")
    cfg_full = _tiny_cfg(remat_policy="full")
    lora_cfg = LoRAConfig(variant=variant, rank=4, alpha=8.0)
    base = init_trainable_lm(cfg_none, jax.random.PRNGKey(21))
    frozen, adp = attach_adapters(base, cfg_none, lora_cfg, jax.random.PRNGKey(22))
    ids = jnp.asarray([[1, 2, 3, 4, 5, 6]], dtype=jnp.int32)

    def _loss_none(a):
        return jnp.mean(jnp.square(forward_with_adapters(frozen, a, ids, cfg_none, lora_cfg)))

    def _loss_full(a):
        return jnp.mean(jnp.square(forward_with_adapters(frozen, a, ids, cfg_full, lora_cfg)))

    v_n, g_n = jax.value_and_grad(_loss_none)(adp)
    v_f, g_f = jax.value_and_grad(_loss_full)(adp)
    assert math.isclose(float(v_n), float(v_f), rel_tol=1e-5, abs_tol=1e-5)
    for ln, lf in zip(jax.tree_util.tree_leaves(g_n), jax.tree_util.tree_leaves(g_f)):
        assert float(jnp.max(jnp.abs(ln - lf))) < 1e-5
