"""Offline unit tests for TrillEngine Colab Unit Economy Auto-Pilot (`trill.autopilot`)."""
from __future__ import annotations

import json

import pytest

from trill.autopilot import (
    ACCELERATOR_SPECS,
    COLAB_TARGETS,
    LOCAL_TARGETS,
    TRAINING_TASKS,
    AutoPilotPlan,
    AutoPilotRequest,
    UnitROIRecommendation,
    availability_prior_from_heatmap,
    build_autopilot_config,
    format_autopilot_table,
    infer_model_geometry,
    recommend_best_accelerator,
)


def test_evaluates_all_seven_colab_targets_by_default():
    req = AutoPilotRequest(task="inference", model_params_b=30.0, context_len=8192)
    plan = recommend_best_accelerator(req)
    assert isinstance(plan, AutoPilotPlan)
    keys = {r.key for r in plan.rankings}
    assert keys == set(COLAB_TARGETS)
    assert plan.recommended is not None
    assert plan.recommended.fits is True
    assert all(isinstance(r, UnitROIRecommendation) for r in plan.rankings)
    # JSON-serializable without NaN/Inf
    serialized = json.dumps(plan.to_dict(), allow_nan=False)
    assert '"recommended"' in serialized


def test_include_local_adds_local_accelerators():
    req = AutoPilotRequest(
        task="inference",
        model_params_b=7.0,
        context_len=4096,
        include_local=True,
        objective="max_throughput",
    )
    plan = recommend_best_accelerator(req)
    keys = {r.key for r in plan.rankings}
    assert set(COLAB_TARGETS) <= keys
    assert set(LOCAL_TARGETS) <= keys
    cpu = next(r for r in plan.rankings if r.key == "cpu")
    assert cpu.is_local is True
    assert cpu.est_cu_per_hr == 0.0
    assert cpu.tok_per_cu is None
    assert cpu.cost_cu_per_1m_tokens == 0.0
    # Strict RFC 8259 JSON (no Inf/NaN)
    json.dumps(plan.to_dict(), allow_nan=False)


def test_all_training_tasks_supported():
    for task in TRAINING_TASKS:
        req = AutoPilotRequest(
            task=task,
            model_params_b=7.0,
            context_len=2048,
            batch_size=1,
            quant_mode="w4a8",
            target_tokens=1_000_000.0,
        )
        plan = recommend_best_accelerator(req)
        assert plan.task == task
        assert plan.recommended is not None
        assert plan.recommended.fits is True
        assert plan.recommended.train_tokens_per_sec > 0.0
        assert (plan.recommended.train_tokens_per_cu or 0.0) > 0.0
        assert plan.recommended.est_cu_for_target_tokens is not None
        assert plan.config["training"] is not None
        assert plan.config["training"]["task"] == task


def test_spec_grpo_beats_plain_grpo_roi_and_throughput():
    base_kwargs = dict(
        model_params_b=7.0,
        context_len=2048,
        batch_size=1,
        grpo_group_size=8,
        grpo_gen_tokens=256,
        quant_mode="w4a8",
        candidate_targets=("v6e1", "h100"),
    )
    plain = recommend_best_accelerator(AutoPilotRequest(task="grpo", **base_kwargs))
    spec = recommend_best_accelerator(AutoPilotRequest(task="spec_grpo", **base_kwargs))
    for key in ("v6e1", "h100"):
        rp = next(r for r in plain.rankings if r.key == key)
        rs = next(r for r in spec.rankings if r.key == key)
        assert rs.train_tokens_per_sec > rp.train_tokens_per_sec
        assert (rs.train_tokens_per_cu or 0.0) > (rp.train_tokens_per_cu or 0.0)
        assert rs.spec_speedup_x > 1.0
    assert spec.config["training"]["use_spec_rlvr"] is True


def test_turbo_kv_expands_max_context_dramatically():
    req_turbo = AutoPilotRequest(
        task="inference",
        model_params_b=7.0,
        context_len=16384,
        quant_mode="w4a8",
        kv_dtype="bf16",
        use_turbo_kv=True,
        turbo_kv_mode="int4_wh",
    )
    req_plain = AutoPilotRequest(
        task="inference",
        model_params_b=7.0,
        context_len=16384,
        quant_mode="w4a8",
        kv_dtype="bf16",
        use_turbo_kv=False,
    )
    plan_t = recommend_best_accelerator(req_turbo)
    plan_p = recommend_best_accelerator(req_plain)
    v6_t = next(r for r in plan_t.rankings if r.key == "v6e1")
    v6_p = next(r for r in plan_p.rankings if r.key == "v6e1")
    assert v6_t.kv_compression_ratio >= 3.8
    assert v6_t.max_context_with_turbo_kv > v6_t.max_context_no_turbo_kv * 3.5
    assert v6_t.max_context_tokens > v6_p.max_context_tokens * 3.5
    assert v6_t.kv_cache_gib < v6_p.kv_cache_gib / 3.5


def test_adaptive_spec_boosts_decode_throughput_and_roi():
    req_on = AutoPilotRequest(
        task="inference",
        model_params_b=30.0,
        context_len=4096,
        batch_size=1,
        use_adaptive_spec=True,
    )
    req_off = AutoPilotRequest(
        task="inference",
        model_params_b=30.0,
        context_len=4096,
        batch_size=1,
        use_adaptive_spec=False,
    )
    on_v6 = next(r for r in recommend_best_accelerator(req_on).rankings if r.key == "v6e1")
    off_v6 = next(r for r in recommend_best_accelerator(req_off).rankings if r.key == "v6e1")
    assert on_v6.spec_speedup_x > 1.5
    assert on_v6.tok_per_sec > off_v6.tok_per_sec * 1.5
    assert (on_v6.tok_per_cu or 0.0) > (off_v6.tok_per_cu or 0.0) * 1.5


def test_all_four_objectives_rank_appropriately():
    common = dict(task="inference", model_params_b=7.0, context_len=4096, quant_mode="w4a8")

    # max_roi_per_cu: highest tok_per_cu among feasible
    p_roi = recommend_best_accelerator(AutoPilotRequest(objective="max_roi_per_cu", **common))
    feas_roi = [r for r in p_roi.rankings if r.fits]
    assert feas_roi[0].tok_per_cu == max(r.tok_per_cu for r in feas_roi if r.tok_per_cu is not None)

    # max_throughput: highest raw tok_per_sec among feasible
    p_thr = recommend_best_accelerator(AutoPilotRequest(objective="max_throughput", **common))
    feas_thr = [r for r in p_thr.rankings if r.fits]
    assert feas_thr[0].tok_per_sec == max(r.tok_per_sec for r in feas_thr)
    assert feas_thr[0].key in ("h100", "v6e1", "g4")

    # min_cost: lowest est_cu_per_hr among feasible (T4 at 1.2 CU/hr!)
    p_cost = recommend_best_accelerator(AutoPilotRequest(objective="min_cost", **common))
    assert p_cost.recommended is not None
    assert p_cost.recommended.key == "t4"
    assert p_cost.recommended.est_cu_per_hr == ACCELERATOR_SPECS["t4"].est_cu_per_hr

    # min_wait_adjusted_roi: near-zero availability penalizes scarce unit cleanly
    p_wait = recommend_best_accelerator(
        AutoPilotRequest(
            objective="min_wait_adjusted_roi",
            availability_priors={"v6e1": 0.01, "h100": 0.01, "g4": 0.01, "a100": 0.95, "l4": 0.95},
            session_hours=0.25,
            avg_hunt_attempt_s=60.0,
            **common,
        )
    )
    assert p_wait.recommended is not None
    assert p_wait.recommended.key in ("a100", "l4", "v5e1", "t4")


def test_heatmap_prior_and_thompson_sampling_reproducible():
    hm = [[0.10] * 24 for _ in range(7)]
    hm[2][14] = 0.92
    assert availability_prior_from_heatmap(hm, weekday=2, hour=14) == pytest.approx(0.92)
    assert availability_prior_from_heatmap(hm, weekday=2, hour=3) == pytest.approx(0.10)

    req1 = AutoPilotRequest(
        task="inference",
        model_params_b=7.0,
        heatmaps={"v6e1": hm},
        weekday=2,
        hour=14,
        use_thompson_sampling=True,
        seed=42,
    )
    req2 = AutoPilotRequest(
        task="inference",
        model_params_b=7.0,
        heatmaps={"v6e1": hm},
        weekday=2,
        hour=14,
        use_thompson_sampling=True,
        seed=42,
    )
    p1 = recommend_best_accelerator(req1)
    p2 = recommend_best_accelerator(req2)
    assert [r.key for r in p1.rankings] == [r.key for r in p2.rankings]
    v6_p = next(r for r in p1.rankings if r.key == "v6e1").availability_prob
    assert 0.5 < v6_p <= 0.99


def test_moe_host_offload_and_budget_guardrail():
    # 95B total / 7B active MoE in INT4 (~49 GiB total weights) fits on v6e1 via host RAM offload!
    req = AutoPilotRequest(
        task="inference",
        model_params_b=95.0,
        active_params_b=7.0,
        context_len=8192,
        quant_mode="w4a8",
        allow_host_offload=True,
    )
    plan = recommend_best_accelerator(req)
    v6 = next(r for r in plan.rankings if r.key == "v6e1")
    assert v6.fits is True
    assert v6.uses_host_offload is True
    assert v6.offload_gib > 0.0
    # T4 only has 12.7 GiB host RAM so cannot offload ~40+ GiB cold experts
    t4 = next(r for r in plan.rankings if r.key == "t4")
    assert t4.fits is False

    # Tight budget reserve blocks expensive H100/G4 but still permits cheaper targets
    req_budget = AutoPilotRequest(
        task="inference",
        model_params_b=7.0,
        cu_balance=12.0,
        min_reserve_units=10.0,
        min_bill_hours=0.25,
    )
    p_budget = recommend_best_accelerator(req_budget)
    h100 = next(r for r in p_budget.rankings if r.key == "h100")
    v6_b = next(r for r in p_budget.rankings if r.key == "v6e1")
    assert h100.blocked_reason is not None
    assert v6_b.blocked_reason is None
    assert p_budget.recommended is not None
    assert p_budget.recommended.blocked_reason is None


def test_build_autopilot_config_and_table_and_validation():
    req = AutoPilotRequest(task="sft_full", model_params_b=7.0, context_len=2048, quant_mode="bf16")
    plan = recommend_best_accelerator(req)
    assert plan.recommended is not None
    cfg = build_autopilot_config(plan.recommended, req)
    assert set(cfg.keys()) >= {"target", "accelerator", "backend", "runtime", "training", "hunter", "roi_summary"}
    assert cfg["runtime"]["serving_wired"] is False
    assert cfg["runtime"]["status"] == "module_ready_not_wired_in_engine"
    assert "active_flags" in cfg["runtime"] and "planned_serving_hooks" in cfg["runtime"]
    assert "use_turbo_kv" not in cfg["runtime"]["active_flags"]
    assert cfg["runtime"]["planned_serving_hooks"]["status"] == "module_ready_not_wired_in_engine"
    assert cfg["backend"]["serving_wired"] is False
    assert cfg["backend"]["m_pad"] in (8, 16)
    assert cfg["roi_summary"]["estimates_mode"] == "analytical_roofline_modelled"
    assert cfg["hunter"]["cli_args"][0] == "--targets"

    table = format_autopilot_table(plan)
    assert "[MODELLED]" in table and "v6e1" in table and "h100" in table and "TRN/CU" in table

    # Invalid inputs fail loudly
    with pytest.raises(ValueError):
        recommend_best_accelerator(AutoPilotRequest(task="invalid_task"))
    with pytest.raises(ValueError):
        recommend_best_accelerator(AutoPilotRequest(objective="magic"))
    with pytest.raises(ValueError):
        recommend_best_accelerator(AutoPilotRequest(candidate_targets=("b999",)))

    # Geometry inference sanity
    layers, hidden, kv_h, hd = infer_model_geometry(35.0, 3.0)
    assert layers >= 28 and hidden >= 2048 and kv_h >= 2 and hd == 128


def test_backends_hardware_profile_sync_exact_parity():
    from trill.autopilot import _resolve_accel_spec
    from trill.backends import HARDWARE_PROFILES

    for key in COLAB_TARGETS:
        spec = _resolve_accel_spec(key)
        prof = HARDWARE_PROFILES[key]
        assert spec.memory_gib == pytest.approx(prof.memory_gib)
        assert spec.usable_memory_gib == pytest.approx(prof.usable_memory_gib)
        assert spec.memory_bw_gbs == pytest.approx(prof.memory_bw_gbs)
        assert spec.fp8_tflops == pytest.approx(prof.peak_fp8_tflops)
        assert spec.int8_tops == pytest.approx(prof.peak_int8_tops)
        assert spec.int4_tops == pytest.approx(prof.peak_int4_tops)
        assert spec.host_ram_gib == pytest.approx(prof.default_host_ram_gib)
        assert spec.est_cu_per_hr == pytest.approx(prof.colab_cu_per_hr)
        assert spec.supports_native_fp8 == prof.supports_fp8
        assert spec.supports_pallas_rpa == prof.supports_pallas_tpu

    v6 = _resolve_accel_spec("v6e1")
    assert v6.fp8_tflops == pytest.approx(918.0)
    assert v6.int4_tops == pytest.approx(3672.0)
    assert v6.supports_w4a8_i4_dot is True
    assert v6.usable_memory_gib == pytest.approx(29.5)

    v5 = _resolve_accel_spec("v5e1")
    assert v5.supports_w4a8_i4_dot is False

    g4 = _resolve_accel_spec("g4")
    assert g4.supports_w4a8_i4_dot is False  # Blackwell FP4/INT4, not TPU dual-int4

    t4 = _resolve_accel_spec("t4")
    assert t4.bf16_tflops == pytest.approx(65.0)  # FP16 fallback from peak_fp16_tflops


def test_wave2_package_exports_and_cli(capsys):
    import trill
    import trill.memory as tm
    import trill.runtime as tr
    import trill.training as tt
    from trill.cli import main as cli_main

    # Top-level + subpackage clean exports
    assert hasattr(trill, "recommend_best_accelerator")
    assert hasattr(trill, "HARDWARE_PROFILES")
    assert hasattr(trill, "detect_hardware")
    assert hasattr(tm, "TurboPagedKVCache")
    assert hasattr(tm, "quantize_turbo_kv")
    assert hasattr(tr, "RooflineTreeOptimizer")
    assert hasattr(tr, "ChunkedSchedulerV2")
    assert hasattr(tt, "GaLoreMuon")
    assert hasattr(tt, "SpeculativeRLVREngine")
    assert hasattr(tt, "plan_training")

    # `trill hardware --json` and `--all --json`
    rc_hw = cli_main(["hardware", "--override", "v6e1", "--json"])
    assert rc_hw == 0
    hw_out = json.loads(capsys.readouterr().out)
    assert hw_out["profile"]["key"] == "v6e1"
    assert hw_out["profile"]["peak_fp8_tflops"] == pytest.approx(918.0)

    rc_all = cli_main(["hardware", "--all", "--json"])
    assert rc_all == 0
    all_out = json.loads(capsys.readouterr().out)
    assert len(all_out["profiles"]) >= 12

    # `trill auto --model-params-b 35 --task inference --json`
    rc_auto = cli_main(["auto", "--model-params-b", "35", "--task", "inference", "--json"])
    assert rc_auto == 0
    auto_out = json.loads(capsys.readouterr().out)
    assert auto_out["recommended"] is not None
    assert auto_out["config"]["runtime"]["serving_wired"] is False
    assert auto_out["config"]["runtime"]["status"] == "module_ready_not_wired_in_engine"
    assert auto_out["config"]["backend"]["m_pad"] in (8, 16)
    assert auto_out["config"]["roi_summary"]["estimates_mode"] == "analytical_roofline_modelled"

    # `trill auto` training task
    rc_trn = cli_main(["auto", "--model-params-b", "7", "--task", "spec_grpo", "--json"])
    assert rc_trn == 0
    trn_out = json.loads(capsys.readouterr().out)
    assert trn_out["task"] == "spec_grpo"
    assert trn_out["config"]["training"]["use_spec_rlvr"] is True
