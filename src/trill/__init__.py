"""TrillEngine: Universal TPU/GPU/CPU LLM Inference & Training Engine."""
from __future__ import annotations

from typing import Any

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "EngineConfig",
    "QuantConfig",
    "ServerConfig",
    "SpecDecodeConfig",
    "TPUEnvConfig",
    "TierConfig",
    "CapacityRow",
    "configure_tpu_env",
    "estimate_tpu_v6e_capacity",
    "wipe_tpu_hbm",
    "AdapterRegistry",
    "AdapterSpec",
    "LoRAModuleWeights",
    "TrainingControlPlane",
    # Universal backends & roofline compiler
    "AcceleratorProfile",
    "HARDWARE_PROFILES",
    "detect_hardware",
    "get_hardware_profile",
    "compile_execution_plan",
    # Colab Unit Economy Auto-Pilot
    "AutoPilotRequest",
    "UnitROIRecommendation",
    "AutoPilotPlan",
    "recommend_best_accelerator",
    "build_autopilot_config",
    "format_autopilot_table",
]


def __getattr__(name: str) -> Any:
    if name in (
        "EngineConfig",
        "QuantConfig",
        "ServerConfig",
        "SpecDecodeConfig",
        "TPUEnvConfig",
        "TierConfig",
        "CapacityRow",
        "configure_tpu_env",
        "estimate_tpu_v6e_capacity",
        "wipe_tpu_hbm",
    ):
        from trill import config as _cfg

        return getattr(_cfg, name)
    if name in ("AdapterRegistry", "AdapterSpec", "LoRAModuleWeights"):
        from trill.weights import lora_registry as _lr

        return getattr(_lr, name)
    if name == "TrainingControlPlane":
        from trill.server.training_jobs import TrainingControlPlane

        return TrainingControlPlane
    if name in (
        "AcceleratorProfile",
        "HARDWARE_PROFILES",
        "detect_hardware",
        "get_hardware_profile",
        "compile_execution_plan",
    ):
        from trill import backends as _be

        return getattr(_be, name)
    if name in (
        "AutoPilotRequest",
        "UnitROIRecommendation",
        "AutoPilotPlan",
        "recommend_best_accelerator",
        "build_autopilot_config",
        "format_autopilot_table",
    ):
        from trill import autopilot as _ap

        return getattr(_ap, name)
    if name in ("training", "backends", "autopilot"):
        import importlib

        return importlib.import_module(f"trill.{name}")
    raise AttributeError(f"module 'trill' has no attribute {name!r}")
