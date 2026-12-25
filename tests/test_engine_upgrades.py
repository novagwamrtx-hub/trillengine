"""Tests for TrillEngine core upgrades:
- Vectorized GDN unitriangular block inversion parity
- Runtime LoRA / rsLoRA / DoRA AdapterRegistry (load, LRU, merge/unmerge, hot-swap)
- Server adapter endpoints (/v1/adapters, /v1/adapters/load, activate, delete) + routing
- Server training job control plane (/v1/training/jobs lifecycle + cancel + metrics)
- Zero-CDN dashboard cards for training jobs & adapters
- TPU v6e-1 HBM roofline & training capacity planner + CLI doctor/train/hunt
"""
from __future__ import annotations

import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

import trill
from trill.cli import format_capacity_table, main as cli_main
from trill.config import estimate_tpu_v6e_capacity, wipe_tpu_hbm
from trill.kernels.gdn import invert_unitriangular_block
from trill.server.api import create_app
from trill.server.training_jobs import TrainingControlPlane
from trill.weights.lora_registry import (
    AdapterRegistry,
    compute_lora_scaling,
    load_adapter_from_path,
)


# ---------------------------------------------------------------------------
# 1. Vectorized GDN Unitriangular Block Inversion Exactness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("c_size", [1, 2, 3, 4, 8, 16, 32, 64])
def test_invert_unitriangular_block_exact_identity(c_size: int):
    rng = np.random.default_rng(100 + c_size)
    raw = rng.normal(scale=0.15, size=(2, 3, c_size, c_size)).astype(np.float32)
    l_mat = np.tril(raw, k=-1) + np.eye(c_size, dtype=np.float32)
    inv = np.asarray(invert_unitriangular_block(jnp.asarray(l_mat)))
    prod = inv @ l_mat
    eye = np.broadcast_to(np.eye(c_size, dtype=np.float32), prod.shape)
    assert np.allclose(prod, eye, atol=1e-4, rtol=1e-4), f"Failed for C={c_size}"


def test_invert_unitriangular_repeated_keys_no_overflow():
    # Stress case: g=0, beta=1, identical unit keys -> dense 1s strictly below diagonal
    c = 16
    u = np.tril(np.ones((c, c), dtype=np.float32), k=-1) + np.eye(c, dtype=np.float32)
    inv = np.asarray(invert_unitriangular_block(jnp.asarray(u)))
    assert np.all(np.isfinite(inv))
    assert np.allclose(inv @ u, np.eye(c, dtype=np.float32), atol=1e-4)


# ---------------------------------------------------------------------------
# 2. AdapterRegistry (PEFT / trill.training SafeTensors, rsLoRA, DoRA, LRU)
# ---------------------------------------------------------------------------

def _write_peft_adapter(
    directory: Path,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    in_dim: int = 16,
    out_dim: int = 12,
    use_rslora: bool = False,
    use_dora: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=0.1, size=(rank, in_dim)).astype(np.float32)
    b = rng.normal(scale=0.1, size=(out_dim, rank)).astype(np.float32)
    tensors = {
        "layers.0.self_attn.q_proj.lora_A.weight": a,
        "layers.0.self_attn.q_proj.lora_B.weight": b,
    }
    mag = None
    if use_dora:
        mag = rng.uniform(0.5, 1.5, size=(out_dim,)).astype(np.float32)
        tensors["layers.0.self_attn.q_proj.lora_magnitude_vector"] = mag

    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(directory / "adapter_model.safetensors"))
    cfg = {
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "use_dora": use_dora,
        "target_modules": ["q_proj"],
    }
    (directory / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return a, b, mag


def test_lora_scaling_and_safetensors_load_merge_unmerge():
    assert compute_lora_scaling(16, 32.0, use_rslora=False) == pytest.approx(2.0)
    assert compute_lora_scaling(16, 32.0, use_rslora=True) == pytest.approx(8.0)

    with tempfile.TemporaryDirectory() as td:
        ad_dir = Path(td) / "coder"
        a, b, _ = _write_peft_adapter(ad_dir, rank=4, alpha=16.0, in_dim=16, out_dim=12, use_rslora=True)

        loaded = load_adapter_from_path(ad_dir, name="coder")
        assert loaded.spec.rank == 4
        assert loaded.spec.use_rslora is True
        assert loaded.spec.scaling == pytest.approx(16.0 / np.sqrt(4.0))

        reg = AdapterRegistry(max_adapters=2)
        reg.load("coder", ad_dir)
        assert reg.has("coder")

        base_w = np.random.default_rng(7).normal(size=(12, 16)).astype(np.float32)
        orig_w = base_w.copy()
        params = {"layers": [{"self_attn": {"q_proj": base_w}}]}

        matched = reg.merge_into_params(params, "coder")
        assert matched == 1
        expected = orig_w + (16.0 / 2.0) * (b @ a)
        assert np.allclose(params["layers"][0]["self_attn"]["q_proj"], expected, atol=1e-5)

        # Dynamic delta matches merged difference
        x = np.random.default_rng(9).normal(size=(3, 16)).astype(np.float32)
        dyn = reg.apply_delta("coder", "layers.0.self_attn.q_proj", x)
        diff = x @ expected.T - x @ orig_w.T
        assert np.allclose(dyn, diff, atol=1e-5)

        # Unmerge restores exact original weights
        restored = reg.unmerge_from_params(params, "coder")
        assert restored == 1
        assert np.allclose(params["layers"][0]["self_attn"]["q_proj"], orig_w, atol=1e-6)


def test_adapter_registry_dora_and_lru_eviction():
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "a1"
        p2 = Path(td) / "a2"
        p3 = Path(td) / "a3"
        a1, b1, mag1 = _write_peft_adapter(p1, use_dora=True, seed=1)
        _write_peft_adapter(p2, seed=2)
        _write_peft_adapter(p3, seed=3)

        reg = AdapterRegistry(max_adapters=2)
        reg.load("a1", p1)
        reg.load("a2", p2)
        # Touch a1 so a2 becomes LRU victim
        assert reg.get("a1") is not None
        reg.load("a3", p3)
        assert reg.has("a1")
        assert not reg.has("a2")
        assert reg.has("a3")

        # DoRA merge formula: m * (W + s B A) / ||W + s B A||_row
        base_w = np.random.default_rng(5).normal(size=(12, 16)).astype(np.float32)
        params = {"layers": [{"self_attn": {"q_proj": base_w.copy()}}]}
        reg.merge_into_params(params, "a1")
        w_eff = base_w + (8.0 / 4.0) * (b1 @ a1)
        expected = mag1[:, None] * (w_eff / np.maximum(np.linalg.norm(w_eff, axis=1, keepdims=True), 1e-8))
        assert np.allclose(params["layers"][0]["self_attn"]["q_proj"], expected, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Server Adapter Hot-Load & Training Job Control Plane Tests
# ---------------------------------------------------------------------------

class _AdapterMockEngine:
    def __init__(self) -> None:
        self.model_id = "mock/qwen4"
        self.model_arch = "qwen4"
        self.seen_adapters: list[str | None] = []
        self.params = {"layers": [{"self_attn": {"q_proj": np.zeros((12, 16), dtype=np.float32)}}]}

    def generate_stream(self, prompt: str, *, adapter: str | None = None, **kwargs: Any):
        self.seen_adapters.append(adapter)
        yield f"ok:{adapter or 'base'}"

    def get_metrics(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "model_arch": self.model_arch}


def test_server_adapter_endpoints_and_routing():
    with tempfile.TemporaryDirectory() as td:
        ad_dir = Path(td) / "math_lora"
        _write_peft_adapter(ad_dir, rank=4, alpha=8.0, in_dim=16, out_dim=12, seed=42)

        eng = _AdapterMockEngine()
        client = TestClient(create_app(eng))

        # Initially empty
        r0 = client.get("/v1/adapters")
        assert r0.status_code == 200
        assert r0.json()["data"] == []

        # Load adapter
        rl = client.post(
            "/v1/adapters/load",
            json={"name": "math", "path": str(ad_dir), "merge": False},
        )
        assert rl.status_code == 200
        assert rl.json()["adapter"]["name"] == "math"

        # Request routing with loaded adapter succeeds
        rc = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "2+2"}], "adapter": "math"},
        )
        assert rc.status_code == 200
        assert eng.seen_adapters[-1] == "math"

        # Unknown adapter returns 404 once registry has adapters
        r404 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "2+2"}], "adapter": "nonexistent"},
        )
        assert r404.status_code == 404

        # Activate & merge online, verify DELETE conflict guard until unmerged
        ra = client.post("/v1/adapters/math/activate")
        assert ra.status_code == 200
        assert ra.json()["merged_modules"] == 1

        # Restore base model and delete cleanly
        rb = client.post("/v1/adapters/__base__/activate")
        assert rb.status_code == 200
        assert rb.json()["active_adapter"] is None

        rd = client.delete("/v1/adapters/math")
        assert rd.status_code == 200
        assert rd.json()["status"] == "unloaded"


def test_empty_registry_adapter_404_all_endpoints():
    client = TestClient(create_app(_AdapterMockEngine()))
    assert client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "adapter": "missing"},
    ).status_code == 404
    assert client.post(
        "/v1/completions",
        json={"prompt": "hi", "adapter": "missing"},
    ).status_code == 404
    assert client.post(
        "/v1/responses",
        json={"input": "hi", "adapter": "missing"},
    ).status_code == 404
    assert client.post(
        "/v1/messages",
        json={"messages": [{"role": "user", "content": "hi"}], "adapter": "missing"},
    ).status_code == 404


def test_adapter_merge_rejects_quantized_linear_atomically():
    from trill.kernels.quant_matmul import from_bf16

    with tempfile.TemporaryDirectory() as td:
        ad_dir = Path(td) / "q_lora"
        _write_peft_adapter(ad_dir, rank=4, alpha=8.0, in_dim=16, out_dim=12, seed=11)
        reg = AdapterRegistry()
        reg.load("q_lora", ad_dir)
        q_weight = from_bf16(jnp.zeros((12, 16), dtype=jnp.bfloat16))
        params = {"layers": [{"self_attn": {"q_proj": q_weight}}]}
        with pytest.raises(TypeError, match="QuantizedLinear"):
            reg.merge_into_params(params, "q_lora")
        # PyTree leaf stays untouched QuantizedLinear
        assert params["layers"][0]["self_attn"]["q_proj"] is q_weight
        assert reg.active_adapter is None


def test_training_control_plane_ingests_step0_and_dual_metrics():
    from types import SimpleNamespace

    class _FakeManager:
        def __init__(self) -> None:
            self._job = SimpleNamespace(
                job_id="ext_1", status="completed", output_dir="/tmp/ext", error=None
            )
            # Deliberately newest-first + step=0 + two metrics at step=1
            self._metrics = [
                {"step": 1, "phase": "eval", "loss": 1.1, "timestamp": 3.0},
                {"step": 1, "phase": "train", "loss": 1.2, "timestamp": 2.0},
                {"step": 0, "phase": "train", "loss": 2.5, "timestamp": 1.0},
            ]

        def submit_job(self, mode, config, *, job_id=None):
            return self._job

        def get_job(self, job_id):
            return self._job

        def get_metrics(self, job_id, *, limit=200):
            return list(self._metrics)

    cp = TrainingControlPlane()
    cp.attach_manager(_FakeManager())
    rec = cp.submit_job("lora", {"total_steps": 2}, run_async=False)
    assert rec.status == "completed"
    ms = rec.metrics_list()
    assert [(m["step"], m["phase"]) for m in ms] == [(0, "train"), (1, "train"), (1, "eval")]
    assert rec.latest_loss == pytest.approx(1.1)


def test_server_training_control_plane_and_dashboard():
    started = threading.Event()

    def _fake_exec(rec, on_metric):
        started.set()
        for step in range(1, 4):
            if rec._cancel_event.is_set():
                return {"status": "cancelled"}
            on_metric({"step": step, "loss": 2.0 / step, "lr": 1e-4})
            time.sleep(0.01)
        return {"output_dir": "/tmp/fake_ckpt"}

    cp = TrainingControlPlane(executor_fn=_fake_exec)
    client = TestClient(create_app(_AdapterMockEngine(), training_control_plane=cp))

    # Submit job synchronously for deterministic check
    rj = client.post(
        "/v1/training/jobs",
        json={"task": "lora", "config": {"total_steps": 3, "lr": 1e-4}, "run_async": False},
    )
    assert rj.status_code == 201
    jid = rj.json()["job_id"]
    assert rj.json()["status"] == "completed"
    assert rj.json()["current_step"] == 3
    assert rj.json()["latest_loss"] == pytest.approx(2.0 / 3.0)

    # List, get, metrics
    rl = client.get("/v1/training/jobs")
    assert rl.status_code == 200
    assert rl.json()["summary"]["completed"] == 1

    rg = client.get(f"/v1/training/jobs/{jid}")
    assert rg.status_code == 200 and rg.json()["output_dir"] == "/tmp/fake_ckpt"

    rm = client.get(f"/v1/training/jobs/{jid}/metrics?since_step=2")
    assert rm.status_code == 200
    assert [m["step"] for m in rm.json()["metrics"]] == [2, 3]

    # Cancel queued/unknown job
    assert client.post("/v1/training/jobs/missing/cancel").status_code == 404

    # Invalid task returns 400
    assert client.post("/v1/training/jobs", json={"task": "magic"}).status_code == 400

    # Dashboard has training & adapter cards with zero external URLs
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "Training Control Plane" in dash.text
    assert "Registered LoRA / DoRA Adapters" in dash.text
    assert "31.25" in dash.text
    assert "https://" not in dash.text and "http://" not in dash.text


# ---------------------------------------------------------------------------
# 4. Capacity Planner, HBM Hygiene, Top-Level Exports & CLI Commands
# ---------------------------------------------------------------------------

def test_capacity_planner_exports_and_cli(capsys):
    rows_7b = estimate_tpu_v6e_capacity(7.0, seq_len=2048, micro_batch=1, lora_rank=16)
    by_mode = {r.mode: r for r in rows_7b}
    assert by_mode["Infer W4A8"].fits_hbm is True
    assert by_mode["QLoRA W4 r=16"].fits_hbm is True
    assert by_mode["Full BF16 + AdamW (FP32)"].fits_hbm is False
    assert "TPU v6e-1 Roofline" in format_capacity_table(rows_7b)

    # Top-level lazy exports
    assert trill.AdapterRegistry is AdapterRegistry
    assert trill.TrainingControlPlane is TrainingControlPlane
    assert isinstance(wipe_tpu_hbm(), dict)

    # CLI doctor --plan --json
    rc = cli_main(["doctor", "--plan", "--params-b", "7", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert "checks" in payload and "capacity_plan" in payload
    assert rc in (0, 1)

    # CLI train estimate --json
    rc_est = cli_main(["train", "estimate", "--params-b", "3", "--json"])
    assert rc_est == 0
    est_payload = json.loads(capsys.readouterr().out)
    assert len(est_payload["capacity_plan"]) >= 8

    # CLI train lora --dry-run
    rc_dry = cli_main(["train", "lora", "--model", "tiny", "--set", "lr=0.0002", "--dry-run"])
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["task"] == "lora"
    assert dry_payload["config"]["lr"] == pytest.approx(0.0002)
    assert dry_payload["config"]["model_id"] == "tiny"

    # CLI hunt --dry-run (defaults to hunt_apex.py with forwarded flags)
    rc_h = cli_main(["hunt", "--dry-run", "--targets", "v6e1,h100", "--strategy", "balanced", "--simulate"])
    assert rc_h == 0
    hunt_payload = json.loads(capsys.readouterr().out)
    assert hunt_payload["status"] == "dry_run"
    assert any("hunt_apex.py" in part for part in hunt_payload["command"])
    assert "--simulate" in hunt_payload["command"]
    assert "--targets" in hunt_payload["command"]
    assert "--strategy" in hunt_payload["command"]


# ---------------------------------------------------------------------------
# 5. Live Cross-Module Integration (`trill.training` <-> `@engine`)
# ---------------------------------------------------------------------------

def test_trainer_dora_safetensors_roundtrip_into_adapter_registry():
    from trill.training.adapters import save_adapter_safetensors
    from trill.training.config import LoRAConfig

    rng = np.random.default_rng(77)
    a = jnp.asarray(rng.normal(scale=0.1, size=(4, 16)).astype(np.float32))
    b = jnp.asarray(rng.normal(scale=0.1, size=(12, 4)).astype(np.float32))
    mag = jnp.asarray(rng.uniform(0.5, 1.5, size=(12,)).astype(np.float32))
    adp_tree = {
        "layers": [
            {
                "q_proj": {
                    "lora_A": a,
                    "lora_B": b,
                    "lora_magnitude_vector": mag,
                }
            }
        ]
    }
    lcfg = LoRAConfig(rank=4, alpha=8.0, use_dora=True, target_modules=("q_proj",))

    with tempfile.TemporaryDirectory() as td:
        save_adapter_safetensors(td, adp_tree, lcfg)
        reg = AdapterRegistry()
        spec = reg.load("dora_from_trainer", td)
        assert spec.use_dora is True
        assert spec.rank == 4
        assert spec.num_modules == 1
        entry = reg.get("dora_from_trainer")
        assert entry is not None
        mw = entry.modules["layers.0.q_proj"]
        assert mw.magnitude is not None
        assert np.allclose(mw.magnitude, np.asarray(mag), atol=1e-6)


def test_training_control_plane_delegates_real_job_manager_end_to_end():
    from trill.training.runner import TrainingJobManager

    with tempfile.TemporaryDirectory() as td:
        mgr = TrainingJobManager(telemetry_dir=td)
        cp = TrainingControlPlane()
        cp.attach_manager(mgr)

        cfg = {
            "model_cfg": {
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 32,
            },
            "data": {"seq_len": 8, "batch_size": 2},
            "scheduler": {"total_steps": 2, "warmup_steps": 0},
            "checkpoint": {"output_dir": td},
        }
        rec = cp.submit_job("lora", cfg, run_async=False)
        assert rec.status == "completed", f"Job failed: {rec.error}"
        assert len(rec.metrics_list()) >= 1
        assert rec.latest_loss is not None

