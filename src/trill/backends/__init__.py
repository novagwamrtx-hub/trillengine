"""Universal hardware backends, roofline compiler, kernels, dispatch, and tiering."""

from trill.backends.dispatch import (
    BackendDispatcher,
    MultiChipMeshPlan,
    build_multichip_mesh_plan,
    decompose_w4a8_exact,
    w4a8_ragged_dot_safe,
)
from trill.backends.gpu_kernels import (
    FP8_E4M3_MAX,
    W4A16MarlinWeight,
    emit_triton_flash_attn_src,
    emit_triton_fp8_matmul_src,
    fp8_e4m3_dequantize,
    fp8_e4m3_matmul,
    fp8_e4m3_quantize,
    has_triton,
    tiled_flash_sdpa,
    w4a16_marlin_pack,
    w4a16_marlin_unpack,
    w4a16_matmul,
)
from trill.backends.hardware import (
    COLAB_TARGET_KEYS,
    ENV_HARDWARE_OVERRIDE,
    HARDWARE_ALIASES,
    HARDWARE_PROFILES,
    PRECISION_BYTES_PER_PARAM,
    AcceleratorProfile,
    bytes_per_element,
    detect_hardware,
    get_hardware_profile,
    make_multichip_profile,
    normalize_hardware_key,
)
from trill.backends.roofline import (
    ExecutionPlan,
    RegimeKind,
    RooflineEstimate,
    WorkloadSpec,
    candidate_precisions,
    compile_execution_plan,
    estimate_roofline,
    optimal_verify_m,
)
from trill.backends.tiering import (
    TieringPlan,
    TieringRequest,
    UniversalTieringPlanner,
)

__all__ = [
    # hardware
    "AcceleratorProfile",
    "COLAB_TARGET_KEYS",
    "ENV_HARDWARE_OVERRIDE",
    "HARDWARE_ALIASES",
    "HARDWARE_PROFILES",
    "PRECISION_BYTES_PER_PARAM",
    "bytes_per_element",
    "detect_hardware",
    "get_hardware_profile",
    "make_multichip_profile",
    "normalize_hardware_key",
    # roofline
    "ExecutionPlan",
    "RegimeKind",
    "RooflineEstimate",
    "WorkloadSpec",
    "candidate_precisions",
    "compile_execution_plan",
    "estimate_roofline",
    "optimal_verify_m",
    # gpu_kernels
    "FP8_E4M3_MAX",
    "W4A16MarlinWeight",
    "emit_triton_flash_attn_src",
    "emit_triton_fp8_matmul_src",
    "fp8_e4m3_dequantize",
    "fp8_e4m3_matmul",
    "fp8_e4m3_quantize",
    "has_triton",
    "tiled_flash_sdpa",
    "w4a16_marlin_pack",
    "w4a16_marlin_unpack",
    "w4a16_matmul",
    # dispatch
    "BackendDispatcher",
    "MultiChipMeshPlan",
    "build_multichip_mesh_plan",
    "decompose_w4a8_exact",
    "w4a8_ragged_dot_safe",
    # tiering
    "TieringPlan",
    "TieringRequest",
    "UniversalTieringPlanner",
]
