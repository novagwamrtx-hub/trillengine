//! Dual-backend hardware-aware Model Hub catalog.
//!
//! Combines built-in TrillEngine TPU/GPU turbo models and curated vLLM GPU models
//! with user-added Hugging Face entries persisted in `%LOCALAPPDATA%\TrillEngine\models.json`.

use crate::config::MODEL_PRESETS;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelBackend {
    /// TrillEngine native JAX/XLA turbo server (`trill serve --turbo`).
    Trill,
    /// llama.cpp CUDA `llama-server` (GGUF Q4/Q5/Q6_K/Q8_0 + DFlash-2 on NVIDIA GPUs).
    LlamaCpp,
    /// vLLM OpenAI-compatible server on NVIDIA GPUs (`vllm.entrypoints.openai.api_server`).
    Vllm,
}

impl ModelBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelBackend::Trill => "trill",
            ModelBackend::LlamaCpp => "llamacpp",
            ModelBackend::Vllm => "vllm",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ModelBackend::Trill => "TrillEngine",
            ModelBackend::LlamaCpp => "llama.cpp",
            ModelBackend::Vllm => "vLLM",
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            ModelBackend::Trill => "Trill JAX",
            ModelBackend::LlamaCpp => "llama.cpp",
            ModelBackend::Vllm => "vLLM GPU",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum HardwareKind {
    Tpu,
    Gpu,
    Cpu,
}

#[derive(Debug, Clone, Copy)]
pub struct HardwareProfile {
    pub key: &'static str,
    pub label: &'static str,
    pub short: &'static str,
    pub kind: HardwareKind,
    pub memory_gib: f32,
    pub memory_label: &'static str,
    pub supports_bf16: bool,
    pub supports_fp8: bool,
    pub supports_fp4: bool,
}

pub const HARDWARE_PROFILES: &[HardwareProfile] = &[
    HardwareProfile {
        key: "v6e1",
        label: "TPU v6e-1",
        short: "v6e-1",
        kind: HardwareKind::Tpu,
        memory_gib: 31.25,
        memory_label: "31.25 GiB HBM",
        supports_bf16: true,
        supports_fp8: false,
        supports_fp4: false,
    },
    HardwareProfile {
        key: "v5e1",
        label: "TPU v5e-1",
        short: "v5e-1",
        kind: HardwareKind::Tpu,
        memory_gib: 15.75,
        memory_label: "15.75 GiB HBM",
        supports_bf16: true,
        supports_fp8: false,
        supports_fp4: false,
    },
    HardwareProfile {
        key: "g4",
        label: "GPU G4",
        short: "G4 96G",
        kind: HardwareKind::Gpu,
        memory_gib: 89.4,
        memory_label: "96 GB GDDR7",
        supports_bf16: true,
        supports_fp8: true,
        supports_fp4: true,
    },
    HardwareProfile {
        key: "h100",
        label: "GPU H100",
        short: "H100 80G",
        kind: HardwareKind::Gpu,
        memory_gib: 74.5,
        memory_label: "80 GB HBM3",
        supports_bf16: true,
        supports_fp8: true,
        supports_fp4: false,
    },
    HardwareProfile {
        key: "a100",
        label: "GPU A100",
        short: "A100 40G",
        kind: HardwareKind::Gpu,
        memory_gib: 37.2,
        memory_label: "40–80 GB HBM2e",
        supports_bf16: true,
        supports_fp8: false,
        supports_fp4: false,
    },
    HardwareProfile {
        key: "l4",
        label: "GPU L4",
        short: "L4 24G",
        kind: HardwareKind::Gpu,
        memory_gib: 22.4,
        memory_label: "24 GB GDDR6",
        supports_bf16: true,
        supports_fp8: true,
        supports_fp4: false,
    },
    HardwareProfile {
        key: "t4",
        label: "GPU T4",
        short: "T4 16G",
        kind: HardwareKind::Gpu,
        memory_gib: 14.8,
        memory_label: "16 GB GDDR6",
        supports_bf16: false,
        supports_fp8: false,
        supports_fp4: false,
    },
];

pub fn hardware_profile(hw_key: &str) -> Option<&'static HardwareProfile> {
    let norm: String = hw_key
        .chars()
        .filter(|c| !matches!(c, '-' | '_' | ' '))
        .collect::<String>()
        .to_ascii_lowercase();
    HARDWARE_PROFILES
        .iter()
        .find(|p| p.key.eq_ignore_ascii_case(&norm))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HubModel {
    pub id: String,
    pub label: String,
    pub detail: String,
    pub family: String,
    pub model: String,
    pub drafter: String,
    pub quant: String,
    pub max_model_len: u32,
    pub hbm_gib: f32,
    pub kv_headroom_gib: f32,
    pub tags: Vec<String>,
    pub backends: Vec<ModelBackend>,
    pub vllm_args: Vec<String>,
    pub custom: bool,
}

impl Default for HubModel {
    fn default() -> Self {
        Self {
            id: String::new(),
            label: String::new(),
            detail: String::new(),
            family: "Custom".into(),
            model: String::new(),
            drafter: String::new(),
            quant: "BF16".into(),
            max_model_len: 32_768,
            hbm_gib: 16.0,
            kv_headroom_gib: 3.0,
            tags: Vec::new(),
            backends: vec![ModelBackend::Vllm],
            vllm_args: Vec::new(),
            custom: true,
        }
    }
}

impl HubModel {
    pub fn supports(&self, b: ModelBackend) -> bool {
        self.backends.contains(&b)
    }

    pub fn primary_backend(&self) -> ModelBackend {
        self.backends
            .first()
            .copied()
            .unwrap_or(ModelBackend::Vllm)
    }

    /// Preferred backend when targeting a specific hardware key.
    pub fn backend_for_hardware(&self, hw_key: &str) -> Option<ModelBackend> {
        let Some(hw) = hardware_profile(hw_key) else {
            return Some(self.primary_backend());
        };
        match hw.kind {
            HardwareKind::Tpu => self.supports(ModelBackend::Trill).then_some(ModelBackend::Trill),
            HardwareKind::Gpu => {
                if self.supports(ModelBackend::LlamaCpp) {
                    Some(ModelBackend::LlamaCpp)
                } else if self.supports(ModelBackend::Vllm) {
                    Some(ModelBackend::Vllm)
                } else if self.supports(ModelBackend::Trill) {
                    Some(ModelBackend::Trill)
                } else {
                    None
                }
            }
            HardwareKind::Cpu => None,
        }
    }

    pub fn context_label(&self) -> String {
        format_ctx(self.max_model_len)
    }

    pub fn sanitize(mut self) -> Self {
        self.id = slugify(if self.id.trim().is_empty() {
            &self.model
        } else {
            &self.id
        });
        if self.label.trim().is_empty() {
            self.label = self
                .model
                .split('/')
                .next_back()
                .unwrap_or(&self.id)
                .to_string();
        }
        if self.family.trim().is_empty() {
            self.family = infer_family(&self.model).to_string();
        }
        if self.quant.trim().is_empty() {
            self.quant = "BF16".into();
        }
        if !self.hbm_gib.is_finite() || self.hbm_gib <= 0.1 {
            self.hbm_gib = 8.0;
        }
        if !self.kv_headroom_gib.is_finite() || self.kv_headroom_gib < 0.5 {
            self.kv_headroom_gib = (self.hbm_gib * 0.15).clamp(1.5, 6.0);
        }
        self.max_model_len = self.max_model_len.clamp(2048, 1_048_576);
        if self.backends.is_empty() {
            self.backends.push(ModelBackend::Vllm);
        }
        self
    }
}

pub fn format_ctx(tokens: u32) -> String {
    if tokens >= 1_048_576 {
        format!("{}M", tokens / 1_048_576)
    } else if tokens >= 1024 {
        format!("{}K", tokens / 1024)
    } else {
        tokens.to_string()
    }
}

pub fn slugify(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for c in raw.trim().chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "custom-model".into()
    } else {
        trimmed
    }
}

pub fn infer_family(repo: &str) -> &'static str {
    let low = repo.to_ascii_lowercase();
    if low.contains("muse") || low.contains("glimmer") {
        "Muse"
    } else if low.contains("qwen") {
        "Qwen"
    } else if low.contains("mistral") || low.contains("devstral") || low.contains("nemochonk") {
        "Mistral"
    } else if low.contains("deepseek") {
        "DeepSeek"
    } else if low.contains("gemma") {
        "Gemma"
    } else if low.contains("llama") {
        "Llama"
    } else {
        "Custom"
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStatus {
    Ready,
    Tight,
    TooLarge,
    Unsupported,
}

impl FitStatus {
    pub fn runnable(self) -> bool {
        matches!(self, FitStatus::Ready | FitStatus::Tight)
    }

    pub fn sort_rank(self) -> u8 {
        match self {
            FitStatus::Ready => 0,
            FitStatus::Tight => 1,
            FitStatus::TooLarge => 2,
            FitStatus::Unsupported => 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitAssessment {
    pub status: FitStatus,
    pub backend: Option<ModelBackend>,
    pub headroom_gib: f32,
    pub effective_ctx: u32,
    pub note: String,
}

/// Compute the optimal `--n-cpu-moe` expert-layer offload count for hybrid GPU+RAM MoE
/// GGUF models on a given hardware profile:
/// - `None`: model is not configured for MoE CPU expert offloading.
/// - `Some(0)`: model + KV fit 100% inside GPU VRAM (strip `--n-cpu-moe` for max speed!).
/// - `Some(n)`: offload `n` MoE layers to Colab host RAM so the model runs cleanly with vision + KV.
pub fn auto_cpu_moe_layers(model: &HubModel, hw: &HardwareProfile) -> Option<u32> {
    if !model.supports(ModelBackend::LlamaCpp) || hw.kind != HardwareKind::Gpu {
        return None;
    }
    let has_cpu_moe = model.vllm_args.iter().any(|a| a == "--n-cpu-moe");
    if !has_cpu_moe {
        return None;
    }
    // Total layers with MoE experts (~40 for NemoChonk 95B-A7B, ~48 for Qwen4-35B-A3B).
    let total_moe_layers: f32 = if model.model.to_ascii_lowercase().contains("qwen4") {
        48.0
    } else {
        40.0
    };
    let needed_total = model.hbm_gib + model.kv_headroom_gib;
    if hw.memory_gib >= needed_total + 1.5 {
        return Some(0);
    }
    // Empirically tuned A100 40GB sweet spot for NemoChonk IQ3_XXS 1M + Vision (40,022 / 40,960 MiB).
    if hw.key == "a100" && model.id == "nemochonk-gsq-rco-iq3-uncensored" {
        return Some(10);
    }
    // Estimate GiB per MoE layer (~80% of GGUF weight size sits in MoE expert tensors).
    let moe_gib = (model.hbm_gib * 0.80).max(4.0);
    let gib_per_layer = (moe_gib / total_moe_layers).max(0.35);
    // Reserve kv_headroom_gib + ~1.5 GiB CUDA workspace/vision buffer.
    let target_weights_gib = (hw.memory_gib - model.kv_headroom_gib - 1.5).max(3.0);
    let deficit_gib = (model.hbm_gib - target_weights_gib).max(0.0);
    let layers = (deficit_gib / gib_per_layer).ceil() as u32;
    Some(layers.clamp(1, total_moe_layers as u32))
}

/// Evaluate whether `model` can run on `hw_key`, which backend to use, and how much headroom remains.
pub fn assess_fit(model: &HubModel, hw_key: &str) -> FitAssessment {
    let Some(hw) = hardware_profile(hw_key) else {
        return FitAssessment {
            status: FitStatus::Ready,
            backend: Some(model.primary_backend()),
            headroom_gib: 0.0,
            effective_ctx: model.max_model_len,
            note: format!("{:.1} GiB", model.hbm_gib),
        };
    };

    let Some(backend) = model.backend_for_hardware(hw.key) else {
        let why = match hw.kind {
            HardwareKind::Tpu => {
                if model.supports(ModelBackend::LlamaCpp) {
                    "GPU only (llama.cpp)".to_string()
                } else {
                    "GPU only (vLLM)".to_string()
                }
            }
            HardwareKind::Gpu => "TPU only".to_string(),
            HardwareKind::Cpu => "Needs GPU or TPU".to_string(),
        };
        return FitAssessment {
            status: FitStatus::Unsupported,
            backend: None,
            headroom_gib: hw.memory_gib - model.hbm_gib,
            effective_ctx: model.max_model_len,
            note: why,
        };
    };

    // Native Blackwell NVFP4 checkpoints require SM120 for hardware FP4 kernels.
    if backend == ModelBackend::Vllm && model.quant.eq_ignore_ascii_case("NVFP4") && !hw.supports_fp4 {
        return FitAssessment {
            status: FitStatus::Unsupported,
            backend: None,
            headroom_gib: hw.memory_gib - model.hbm_gib,
            effective_ctx: model.max_model_len,
            note: "Blackwell G4 only (NVFP4)".into(),
        };
    }

    let headroom = hw.memory_gib - model.hbm_gib;

    // Hybrid GPU + Host RAM MoE offloading via `--n-cpu-moe` lets large MoE GGUFs run on
    // smaller GPUs (A100 40G / L4 24G / T4 16G) while running 100% on GPU on H100 / G4!
    if backend == ModelBackend::LlamaCpp {
        if let Some(offload_layers) = auto_cpu_moe_layers(model, hw) {
            if offload_layers == 0 {
                return FitAssessment {
                    status: FitStatus::Ready,
                    backend: Some(backend),
                    headroom_gib: headroom,
                    effective_ctx: model.max_model_len,
                    note: format!("100% GPU · {:.1} GiB free", headroom),
                };
            }
            // Keep full 1M on A100 (verified live!), cap sensibly on L4/T4 so KV stays fast.
            let hybrid_ctx = match hw.key {
                "a100" => model.max_model_len,
                "l4" => model.max_model_len.min(524_288),
                _ => model.max_model_len.min(131_072),
            };
            let status = if headroom >= 0.0 {
                FitStatus::Ready
            } else {
                FitStatus::Tight
            };
            return FitAssessment {
                status,
                backend: Some(backend),
                headroom_gib: headroom,
                effective_ctx: hybrid_ctx,
                note: format!(
                    "Hybrid RAM · --n-cpu-moe {} ({} ctx)",
                    offload_layers,
                    format_ctx(hybrid_ctx)
                ),
            };
        }
    }

    if headroom < 0.0 {
        let extra = if hw.key == "v5e1" {
            " · compact TPU port pending"
        } else {
            ""
        };
        return FitAssessment {
            status: FitStatus::TooLarge,
            backend: Some(backend),
            headroom_gib: headroom,
            effective_ctx: model.max_model_len,
            note: format!(
                "Needs {:.1} GiB ({} has {:.1}{extra})",
                model.hbm_gib, hw.short, hw.memory_gib
            ),
        };
    }

    if headroom < model.kv_headroom_gib {
        // Fit with a safer context cap when KV headroom is slim.
        let capped = match backend {
            ModelBackend::Vllm => model.max_model_len.min(16_384),
            ModelBackend::LlamaCpp => model.max_model_len.min(32_768),
            ModelBackend::Trill => model.max_model_len.min(131_072),
        };
        return FitAssessment {
            status: FitStatus::Tight,
            backend: Some(backend),
            headroom_gib: headroom,
            effective_ctx: capped,
            note: format!("Tight · {:.1} GiB free ({} ctx)", headroom, format_ctx(capped)),
        };
    }

    FitAssessment {
        status: FitStatus::Ready,
        backend: Some(backend),
        headroom_gib: headroom,
        effective_ctx: model.max_model_len,
        note: format!("Fits · {:.1} GiB free", headroom),
    }
}

/// Curated dual-backend model catalog (TrillEngine JAX turbo + NVIDIA GPU vLLM).
pub fn builtin_models() -> Vec<HubModel> {
    let mut out = Vec::new();

    // 1. TrillEngine native turbo presets (keep exact IDs/metrics in sync with MODEL_PRESETS).
    for p in MODEL_PRESETS {
        let (family, quant, kv_headroom, tags) = match p.id {
            "muse" => (
                "Muse",
                "INT4",
                2.5,
                vec!["Dense", "Speculative", "Long Context"],
            ),
            "qwen4" => (
                "Qwen",
                "INT4/FP8",
                3.0,
                vec!["MoE", "Speculative", "Long Context"],
            ),
            "mistral5" => (
                "Mistral",
                "MXFP4",
                2.0,
                vec!["MoE", "Reasoning", "Tiered"],
            ),
            _ => ("Trill", "INT4", 2.5, vec!["Turbo"]),
        };
        out.push(HubModel {
            id: p.id.into(),
            label: p.label.into(),
            detail: p.detail.into(),
            family: family.into(),
            model: p.model.into(),
            drafter: p.drafter.into(),
            quant: quant.into(),
            max_model_len: p.max_model_len,
            hbm_gib: p.hbm_gib,
            kv_headroom_gib: kv_headroom,
            tags: tags.into_iter().map(String::from).collect(),
            backends: vec![ModelBackend::Trill],
            vllm_args: Vec::new(),
            custom: false,
        });
    }

    // 2. Curated llama.cpp GGUF GPU models (verified Dec 2026 sizes, per-unit Uncensored + Vision + DFlash-2 / Q8 KV!)
    let llama_entries: &[(&str, &str, &str, &str, &str, &str, u32, f32, f32, &[&str], &[&str])] = &[
        // --- NemoChonk 5 Nano 95B-A7B Uncensored / GSQ-RCO ladder (G4 / H100 / A100 / L4 / T4) ---
        (
            "nemochonk-gsq-rco-iq3-uncensored",
            "NemoChonk 5 Nano GSQ-RCO IQ3_XXS",
            "95B-A7B Uncensored GSQ-RCO (101.5% LCB / 100% TB2) + Vision (1M A100/H100/G4, hybrid L4)",
            "Mistral",
            "Abiray/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-GGUF:IQ3_XXS",
            "IQ3_XXS",
            1_048_576,
            34.7,
            2.5,
            &["GGUF", "GSQ-RCO", "Uncensored", "Vision", "1M"],
            &["--n-cpu-moe", "10", "--load-mode", "none", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "nemochonk-mxfp4-uncensored",
            "NemoChonk 5 Nano MXFP4 Uncensored",
            "95B-A7B Uncensored native MXFP4_MOE 100% GPU on H100 80GB & G4 96GB (1M ctx)",
            "Mistral",
            "Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF:MXFP4_MOE",
            "MXFP4",
            1_048_576,
            49.7,
            6.0,
            &["GGUF", "MXFP4", "Uncensored", "Flagship", "1M"],
            &["--n-cpu-moe", "0", "--load-mode", "none", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "nemochonk-gsq-rco-iq3s",
            "NemoChonk 5 Nano GSQ-RCO IQ3_S",
            "95B-A7B GSQ-RCO IQ3_S (101.2% TB2 / 100.6% LCB) + Vision (100% GPU H100/G4, hybrid A100)",
            "Mistral",
            "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_S",
            "IQ3_S",
            1_048_576,
            37.2,
            4.5,
            &["GGUF", "GSQ-RCO", "Vision", "1M"],
            &["--n-cpu-moe", "12", "--load-mode", "none", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "nemochonk-gsq-rco-iq2s-uncensored",
            "NemoChonk 5 Nano GSQ-RCO IQ2_S",
            "95B-A7B Uncensored GSQ-RCO IQ2_S + Vision (compact hybrid MoE for L4 24GB / T4 16GB / A100)",
            "Mistral",
            "Abiray/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-GGUF:IQ2_S",
            "IQ2_S",
            524_288,
            31.9,
            2.5,
            &["GGUF", "GSQ-RCO", "Uncensored", "Vision", "512K"],
            &["--n-cpu-moe", "18", "--load-mode", "none", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        // --- Muse Glimmer 1.5 30B Uncensored + Vision + DFlash-2 ladder (G4 / H100 / A100 / L4 / T4) ---
        (
            "muse-q8-uncensored",
            "Muse Glimmer 1.5 Q8_0 Uncensored",
            "30B dense uncensored Q8_0 + Vision + DFlash-2 (H100 80GB / G4 96GB 512K, A100 128K)",
            "Muse",
            "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q8_0",
            "Q8_0",
            524_288,
            31.2,
            5.0,
            &["GGUF", "DFlash-2", "Uncensored", "Vision", "512K"],
            &["--spec-type", "draft-dflash2", "--spec-draft-n-max", "15", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "muse-q6-uncensored",
            "Muse Glimmer 1.5 Q6_K Uncensored",
            "30B dense uncensored Q6_K + Vision + DFlash-2 + 512K Q8 KV (A100 40GB / H100 / G4)",
            "Muse",
            "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q6_K",
            "Q6_K",
            524_288,
            24.9,
            5.5,
            &["GGUF", "DFlash-2", "Uncensored", "Vision", "512K"],
            &["--spec-type", "draft-dflash2", "--spec-draft-n-max", "15", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "muse-iq4-uncensored",
            "Muse Glimmer 1.5 IQ4_XS Uncensored",
            "30B dense uncensored IQ4_XS + Vision + DFlash-2 (L4 24GB 256K / A100+)",
            "Muse",
            "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:IQ4_XS",
            "IQ4_XS",
            262_144,
            17.8,
            3.0,
            &["GGUF", "DFlash-2", "Uncensored", "Vision", "256K"],
            &["--spec-type", "draft-dflash2", "--spec-draft-n-max", "15", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "muse-q4-uncensored",
            "Muse Glimmer 1.5 Q4_K_M Uncensored",
            "30B dense uncensored Q4_K_M + DFlash-2 text-turbo (L4 24GB 256K / A100+)",
            "Muse",
            "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M",
            "Q4_K_M",
            262_144,
            17.2,
            3.0,
            &["GGUF", "DFlash-2", "Uncensored", "Fast"],
            &["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "muse-iq3-rco-uncensored",
            "Muse Glimmer 1.5 IQ3_S RCO Uncensored",
            "30B dense uncensored RCO-calibrated IQ3_S + DFlash-2 (fits T4 16GB & L4 24GB!)",
            "Muse",
            "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:RCO-10650M-IQ3_S_RCO",
            "IQ3_S_RCO",
            131_072,
            11.4,
            2.5,
            &["GGUF", "RCO", "DFlash-2", "Uncensored", "Fast"],
            &["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "muse-iq2-gsq-rco-uncensored",
            "Muse Glimmer 1.5 GSQ-RCO IQ2 Vision",
            "30B dense uncensored GSQ-RCO IQ2_XXS_S + Vision + DFlash-2 (fits T4 16GB w/ Vision!)",
            "Muse",
            "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:GSQ-RCO-7950M-IQ2_XXS_S",
            "IQ2_XXS_S",
            65_536,
            11.0,
            2.5,
            &["GGUF", "GSQ-RCO", "Uncensored", "Vision"],
            &["--spec-type", "draft-dflash2", "--spec-draft-n-max", "15", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        // --- Qwen4-35B-A3B Uncensored + Vision ladder (H100 / G4 / A100 / L4 / T4) ---
        (
            "qwen4-q8-uncensored",
            "Qwen4-35B-A3B Q8_0 Uncensored",
            "56.8B MoE uncensored Q8_0 + Vision 512K (100% GPU on H100 80GB & G4 96GB)",
            "Qwen",
            "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:Q8_0",
            "Q8_0",
            524_288,
            56.7,
            6.0,
            &["GGUF", "MoE", "Uncensored", "Vision", "512K"],
            &["--n-cpu-moe", "0", "--load-mode", "none", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "qwen4-iq4-uncensored",
            "Qwen4-35B-A3B IQ4_XS Uncensored",
            "56.8B MoE uncensored AD-IQ4_XS + Vision (A100 40GB 256K / H100 / G4, hybrid L4)",
            "Qwen",
            "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:AD-IQ4_XS",
            "IQ4_XS",
            262_144,
            33.8,
            3.5,
            &["GGUF", "MoE", "Uncensored", "Vision", "256K"],
            &["--n-cpu-moe", "4", "--load-mode", "none", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "qwen4-iq2-uncensored",
            "Qwen4-35B-A3B IQ2_XXS Uncensored",
            "56.8B MoE uncensored AD-IQ2_XXS + Vision (L4 24GB / T4 16GB hybrid MoE!)",
            "Qwen",
            "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF:AD-IQ2_XXS",
            "IQ2_XXS",
            131_072,
            22.4,
            2.5,
            &["GGUF", "MoE", "Uncensored", "Vision", "128K"],
            &["--n-cpu-moe", "8", "--load-mode", "none", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "muse-q6",
            "Muse Glimmer 1.5 Q6_K_XL",
            "30B dense, Unsloth Dynamic Q6_K_XL + DFlash-2 + 512K Q8 KV",
            "Muse",
            "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q6_K_XL",
            "Q6_K_XL",
            524_288,
            26.2,
            5.5,
            &["GGUF", "DFlash-2", "Coding", "512K"],
            &["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "muse-q8",
            "Muse Glimmer 1.5 Q8_0",
            "30B dense, near-lossless Q8_0 + DFlash-2 CUDA (A100 / H100 / G4)",
            "Muse",
            "unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0",
            "Q8_0",
            131_072,
            30.3,
            3.5,
            &["GGUF", "DFlash-2", "Flagship"],
            &["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "muse-q4-gguf",
            "Muse Glimmer 1.5 Q4_K_XL",
            "30B dense, Dynamic Q4_K_XL + DFlash-2 CUDA (fits L4 24GB & A100)",
            "Muse",
            "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL",
            "Q4_K_XL",
            131_072,
            16.4,
            3.0,
            &["GGUF", "DFlash-2", "Fast"],
            &["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "qwen4-gguf-iq4",
            "Qwen4-35B-A3B IQ4_XS",
            "56.8B MoE + DFlash-2 CUDA on A100 40GB, 128K context",
            "Qwen",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
            "IQ4_XS",
            131_072,
            30.2,
            3.5,
            &["GGUF", "DFlash-2", "MoE", "Reasoning"],
            &["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "qwen38-27b-q8",
            "Qwen3.8-27B Q8_0",
            "27B dense coding & reasoning king + DFlash-2 (A100 / H100 / G4)",
            "Qwen",
            "ggml-org/Qwen3.8-27B-GGUF:Q8_0",
            "Q8_0",
            131_072,
            28.6,
            3.5,
            &["GGUF", "DFlash-2", "Coding", "Reasoning"],
            &["--no-mmproj", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "7", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "qwen38-27b-q4",
            "Qwen3.8-27B Q4_K_XL",
            "27B dense coding & reasoning, Dynamic Q4_K_XL (L4 24GB / A100)",
            "Qwen",
            "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL",
            "Q4_K_XL",
            65_536,
            16.5,
            3.0,
            &["GGUF", "Coding", "Reasoning"],
            &["--no-mmproj", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "cascade-3-30b-q8",
            "Nemotron Cascade-3 30B Q8_0",
            "#1 trending 30B-A3B hybrid Mamba-MoE, 75.7 SWE-bench (A100+)",
            "Nemotron",
            "bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF:Q8_0",
            "Q8_0",
            131_072,
            31.3,
            3.5,
            &["GGUF", "Coding", "MoE", "Reasoning"],
            &["-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "devstral-small-2-q4",
            "Devstral Small 2 24B",
            "24B agentic SWE coding model, Dynamic Q4_K_XL (L4 24GB / A100)",
            "Mistral",
            "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:UD-Q4_K_XL",
            "Q4_K_XL",
            131_072,
            13.5,
            3.0,
            &["GGUF", "Coding", "Agentic"],
            &["-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "gemma-4-26b-a4b-q4",
            "Gemma 4 26B-A4B Q4_K_XL",
            "26B-A4B MoE fast coding & multilingual (L4 24GB / A100)",
            "Gemma",
            "unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL",
            "Q4_K_XL",
            131_072,
            15.8,
            3.0,
            &["GGUF", "MoE", "Fast"],
            &["--no-mmproj", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "gpt-oss-20b-q4",
            "gpt-oss-20b Q4_K_M",
            "OpenAI 20B MoE reasoning model — fits T4 16GB & L4 24GB!",
            "OpenAI",
            "unsloth/gpt-oss-20b-GGUF:Q4_K_M",
            "Q4_K_M",
            65_536,
            10.8,
            2.5,
            &["GGUF", "MoE", "Fast", "Reasoning"],
            &["-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "qwen35-9b-q8",
            "Qwen3.5-9B Q8_0",
            "9B dense near-lossless Q8_0 coding & reasoning (T4 16GB / L4)",
            "Qwen",
            "unsloth/Qwen3.5-9B-GGUF:Q8_0",
            "Q8_0",
            131_072,
            8.9,
            2.5,
            &["GGUF", "Fast", "Coding"],
            &["-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "minicpm5-15b-q4",
            "MiniCPM5-15B-A2.5B Q4_K_M",
            "Ultra-fast 2.5B-active MoE, 128K ctx (fits T4 16GB easily!)",
            "MiniCPM",
            "openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M",
            "Q4_K_M",
            131_072,
            8.5,
            2.5,
            &["GGUF", "MoE", "Fast"],
            &["-ctk", "q8_0", "-ctv", "q8_0"],
        ),
        (
            "gemma-4-12b-q4",
            "Gemma 4 12B Q4_K_XL",
            "12B dense multilingual & reasoning (fits T4 16GB with 7.9 GiB free)",
            "Gemma",
            "unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL",
            "Q4_K_XL",
            131_072,
            6.9,
            2.5,
            &["GGUF", "Fast", "Dense"],
            &["--no-mmproj", "-ctk", "q8_0", "-ctv", "q8_0"],
        ),
    ];

    for &(id, label, detail, family, model, quant, ctx, hbm, kv, tags, args) in llama_entries {
        out.push(HubModel {
            id: id.into(),
            label: label.into(),
            detail: detail.into(),
            family: family.into(),
            model: model.into(),
            drafter: String::new(),
            quant: quant.into(),
            max_model_len: ctx,
            hbm_gib: hbm,
            kv_headroom_gib: kv,
            tags: tags.iter().map(|s| (*s).to_string()).collect(),
            backends: vec![ModelBackend::LlamaCpp],
            vllm_args: args.iter().map(|s| (*s).to_string()).collect(),
            custom: false,
        });
    }

    // 3. Curated vLLM GPU models (live-verified Dec 2026 kings across T4, L4, A100, H100, G4)
    let vllm_entries: &[(&str, &str, &str, &str, &str, &str, u32, f32, f32, &[&str], &[&str])] = &[
        (
            "nemochonk-nvfp4-uncensored",
            "NemoChonk 5 Nano NVFP4 Uncensored",
            "95B-A7B Uncensored native Blackwell NVFP4 + Vision 1M ctx on G4 96GB (0 offload!)",
            "Mistral",
            "Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored-NVFP4",
            "NVFP4",
            1_048_576,
            61.1,
            8.0,
            &["Flagship", "MoE", "Uncensored", "Vision", "Blackwell", "1M"],
            &[],
        ),
        (
            "qwen36-35b-a3b-awq",
            "Qwen3.6-35B-A3B AWQ",
            "35B-A3B MoE AWQ Marlin, high-concurrency agentic king on A100+",
            "Qwen",
            "QuantTrio/Qwen3.6-35B-A3B-AWQ",
            "AWQ",
            131_072,
            23.7,
            4.0,
            &["Coding", "MoE", "Tools"],
            &["--quantization", "awq_marlin"],
        ),
        (
            "qwen38-27b-int4",
            "Qwen3.8-27B INT4",
            "27B dense W4A16 Marlin (compressed-tensors, fits L4/A100/H100/G4)",
            "Qwen",
            "RedHatAI/Qwen3.8-27B-INT4",
            "INT4",
            131_072,
            18.1,
            3.5,
            &["Coding", "Reasoning", "Dense"],
            &[],
        ),
        (
            "qwen38-27b-fp8",
            "Qwen3.8-27B FP8",
            "27B dense native FP8 for H100 & G4 high-concurrency serving",
            "Qwen",
            "Qwen/Qwen3.8-27B-FP8",
            "FP8",
            262_144,
            28.8,
            5.0,
            &["Coding", "Reasoning", "Dense"],
            &[],
        ),
        (
            "qwen4-35b-fp8-vllm",
            "Qwen4-35B-A3B FP8",
            "56.8B MoE+PLE native FP8 on H100 80GB / G4 96GB, 256K+ ctx",
            "Qwen",
            "Qwen/Qwen4-35B-A3B-FP8",
            "FP8",
            262_144,
            56.0,
            8.0,
            &["Flagship", "MoE", "Reasoning"],
            &[],
        ),
        (
            "qwen4-35b-nvfp4",
            "Qwen4-35B-A3B NVFP4",
            "56.8B MoE+PLE native Blackwell NVFP4 on G4 96GB, 512K ctx",
            "Qwen",
            "nvidia/Qwen4-35B-A3B-NVFP4",
            "NVFP4",
            524_288,
            43.7,
            8.0,
            &["Flagship", "MoE", "Blackwell"],
            &[],
        ),
        (
            "qwen3-coder-next-nvfp4",
            "Qwen3-Coder-Next NVFP4",
            "Flagship coding MoE in native Blackwell NVFP4 on G4 96GB",
            "Qwen",
            "RedHatAI/Qwen3-Coder-Next-NVFP4",
            "NVFP4",
            262_144,
            44.3,
            8.0,
            &["Coding", "Flagship", "Blackwell"],
            &["--enable-auto-tool-choice"],
        ),
        (
            "nemotron-3-super-120b-nvfp4",
            "Nemotron-3 Super 120B NVFP4",
            "120B-A12B flagship reasoning MoE in native Blackwell NVFP4 (G4 96G)",
            "Nemotron",
            "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
            "NVFP4",
            262_144,
            74.8,
            8.0,
            &["Flagship", "Reasoning", "Blackwell"],
            &["--moe-backend", "marlin"],
        ),
        (
            "gpt-oss-120b",
            "gpt-oss-120b MXFP4",
            "OpenAI 120B flagship MoE in native MXFP4 (H100 80GB / G4 96GB)",
            "OpenAI",
            "openai/gpt-oss-120b",
            "MXFP4",
            131_072,
            60.8,
            8.0,
            &["Flagship", "MoE", "Reasoning"],
            &[],
        ),
        (
            "gemma-4-31b-fp8",
            "Gemma 4 31B FP8",
            "31B dense multimodal & multilingual FP8 (H100 / G4)",
            "Gemma",
            "RedHatAI/gemma-4-31B-it-FP8-block",
            "FP8",
            262_144,
            31.0,
            5.0,
            &["Dense", "Multimodal", "Long Context"],
            &[],
        ),
        (
            "qwen35-9b-fp8",
            "Qwen3.5-9B FP8",
            "9B dense native Ada FP8 for L4 24GB high-concurrency serving",
            "Qwen",
            "RedHatAI/Qwen3.5-9B-FP8-dynamic",
            "FP8",
            131_072,
            13.0,
            3.0,
            &["Fast", "Coding", "Dense"],
            &[],
        ),
        (
            "qwen35-9b-awq",
            "Qwen3.5-9B AWQ",
            "9B dense W4A16 (compressed-tensors, fits T4 16GB w/ FP16!)",
            "Qwen",
            "cyankiwi/Qwen3.5-9B-AWQ-4bit",
            "AWQ",
            65_536,
            8.5,
            2.5,
            &["Fast", "Coding", "Dense"],
            &[],
        ),
    ];

    for &(id, label, detail, family, model, quant, ctx, hbm, kv, tags, args) in vllm_entries {
        out.push(HubModel {
            id: id.into(),
            label: label.into(),
            detail: detail.into(),
            family: family.into(),
            model: model.into(),
            drafter: String::new(),
            quant: quant.into(),
            max_model_len: ctx,
            hbm_gib: hbm,
            kv_headroom_gib: kv,
            tags: tags.iter().map(|s| (*s).to_string()).collect(),
            backends: vec![ModelBackend::Vllm],
            vllm_args: args.iter().map(|s| (*s).to_string()).collect(),
            custom: false,
        });
    }

    out
}

/// Merge built-in models with user-added custom models (custom models override by ID or append).
pub fn merged_catalog(custom: &[HubModel]) -> Vec<HubModel> {
    let mut out = builtin_models();
    for raw in custom {
        let mut m = raw.clone().sanitize();
        m.custom = true;
        if let Some(slot) = out.iter_mut().find(|e| e.id == m.id) {
            *slot = m;
        } else {
            out.push(m);
        }
    }
    out
}

pub fn find_model<'a>(catalog: &'a [HubModel], id: &str) -> Option<&'a HubModel> {
    catalog
        .iter()
        .find(|m| m.id == id || m.model.eq_ignore_ascii_case(id))
}

pub fn resolve_model(catalog: &[HubModel], id: &str) -> HubModel {
    find_model(catalog, id)
        .cloned()
        .or_else(|| catalog.first().cloned())
        .unwrap_or_else(|| builtin_models().remove(0))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GgufVariant {
    pub quant: String,
    pub hbm_gib: f32,
    pub file: String,
}

impl Default for GgufVariant {
    fn default() -> Self {
        Self {
            quant: String::new(),
            hbm_gib: 16.0,
            file: String::new(),
        }
    }
}

/// Live result returned by `scripts/hf_search.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HfSearchItem {
    pub id: String,
    pub label: String,
    pub detail: String,
    pub family: String,
    pub model: String,
    pub repo: String,
    pub drafter: String,
    pub quant: String,
    pub max_model_len: u32,
    pub hbm_gib: f32,
    pub kv_headroom_gib: f32,
    pub tags: Vec<String>,
    pub backends: Vec<ModelBackend>,
    pub vllm_args: Vec<String>,
    pub downloads: u64,
    pub likes: u64,
    pub variants: Vec<GgufVariant>,
    pub explicit_quant: bool,
}

impl Default for HfSearchItem {
    fn default() -> Self {
        Self {
            id: String::new(),
            label: String::new(),
            detail: String::new(),
            family: "HF".into(),
            model: String::new(),
            repo: String::new(),
            drafter: String::new(),
            quant: "BF16".into(),
            max_model_len: 32_768,
            hbm_gib: 16.0,
            kv_headroom_gib: 3.0,
            tags: Vec::new(),
            backends: vec![ModelBackend::Vllm],
            vllm_args: Vec::new(),
            downloads: 0,
            likes: 0,
            variants: Vec::new(),
            explicit_quant: false,
        }
    }
}

impl HfSearchItem {
    /// Pick the best GGUF variant index for `hw_key`: honors an explicit file/quant link,
    /// otherwise picks the highest-priority quant that fits comfortably (or tight) on `hw_key`.
    pub fn best_variant_for_hardware(&self, hw_key: &str) -> usize {
        if self.variants.is_empty() || self.explicit_quant || hw_key.is_empty() {
            return 0;
        }
        if let Some(i) = self
            .variants
            .iter()
            .position(|v| assess_fit(&self.to_hub_model(Some(v)), hw_key).status == FitStatus::Ready)
        {
            return i;
        }
        if let Some(i) = self
            .variants
            .iter()
            .position(|v| assess_fit(&self.to_hub_model(Some(v)), hw_key).status.runnable())
        {
            return i;
        }
        0
    }
    pub fn to_hub_model(&self, selected_variant: Option<&GgufVariant>) -> HubModel {
        let (model, quant, hbm, id, label) = if let Some(v) = selected_variant {
            let base_repo = if self.repo.is_empty() {
                self.model.split(':').next().unwrap_or(&self.model)
            } else {
                &self.repo
            };
            let short = base_repo
                .split('/')
                .next_back()
                .unwrap_or(base_repo)
                .trim_end_matches("-GGUF")
                .trim_end_matches("-gguf");
            (
                format!("{base_repo}:{}", v.quant),
                v.quant.clone(),
                v.hbm_gib,
                slugify(&format!("{short}-{}", v.quant)),
                format!("{short} ({})", v.quant),
            )
        } else {
            (
                self.model.clone(),
                self.quant.clone(),
                self.hbm_gib,
                self.id.clone(),
                self.label.clone(),
            )
        };
        HubModel {
            id,
            label,
            detail: self.detail.clone(),
            family: self.family.clone(),
            model,
            drafter: self.drafter.clone(),
            quant,
            max_model_len: self.max_model_len,
            hbm_gib: hbm,
            kv_headroom_gib: (hbm * 0.14).clamp(2.0, 6.0),
            tags: self.tags.clone(),
            backends: self.backends.clone(),
            vllm_args: self.vllm_args.clone(),
            custom: true,
        }
        .sanitize()
    }
}
