//! Static catalogue, persisted settings, and filesystem path resolution.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const DEFAULT_SERVE_PORT: u16 = 8000;
pub const WINDOW_SIZE: [f32; 2] = [1280.0, 820.0];
pub const MIN_WINDOW_SIZE: [f32; 2] = [960.0, 640.0];

pub const EMBLEM_JPEG: &[u8] = include_bytes!("../../scripts/gui_assets/trill_emblem.jpg");

#[derive(Debug, Clone, Copy)]
pub struct AcceleratorSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub rank: u8,
    pub session: &'static str,
    pub memory: &'static str,
    /// Smallest memory this accelerator ships with, used for the model fit hint.
    #[allow(dead_code)]
    pub memory_gib: f32,
    pub spec: &'static str,
    /// Peak dense BF16/FP16 TFLOP/s.
    pub bf16_tflops: f32,
    /// Typical Colab Compute-Unit burn rate (estimate when no live rate is active).
    pub est_cu_per_hr: f32,
    /// Reference ~30B-class decode tok/s estimate for tok/s/CU ranking.
    pub expected_tok_s: f32,
}

impl AcceleratorSpec {
    pub fn tflops_per_cu(&self) -> f32 {
        self.bf16_tflops / self.est_cu_per_hr.max(1e-6)
    }

    pub fn tok_s_per_cu(&self) -> f32 {
        self.expected_tok_s / self.est_cu_per_hr.max(1e-6)
    }
}

/// Listed in priority order; `rank` mirrors `hunt_apex.ACCELERATOR_CATALOG` (lower wins a race).
pub const ACCELERATORS: &[AcceleratorSpec] = &[
    AcceleratorSpec {
        key: "v6e1",
        label: "TPU v6e-1",
        rank: 0,
        session: "tpu-v6e1",
        memory: "31.25 GiB HBM",
        memory_gib: 31.25,
        spec: "918 TFLOP/s bf16",
        bf16_tflops: 918.0,
        est_cu_per_hr: 7.1,
        expected_tok_s: 148.0,
    },
    AcceleratorSpec {
        key: "h100",
        label: "GPU H100",
        rank: 1,
        session: "gpu-h100",
        memory: "80 GB HBM3",
        memory_gib: 74.5,
        spec: "989 TFLOP/s bf16",
        bf16_tflops: 989.0,
        est_cu_per_hr: 11.6,
        expected_tok_s: 195.0,
    },
    AcceleratorSpec {
        key: "g4",
        label: "GPU G4",
        rank: 2,
        session: "gpu-g4",
        memory: "96 GB GDDR7",
        memory_gib: 89.4,
        spec: "RTX PRO 6000 Blackwell",
        bf16_tflops: 504.0,
        est_cu_per_hr: 12.4,
        expected_tok_s: 210.0,
    },
    AcceleratorSpec {
        key: "a100",
        label: "GPU A100",
        rank: 3,
        session: "gpu-a100",
        memory: "40–80 GB HBM2e",
        memory_gib: 37.2,
        spec: "312 TFLOP/s bf16",
        bf16_tflops: 312.0,
        est_cu_per_hr: 9.59,
        expected_tok_s: 92.0,
    },
    AcceleratorSpec {
        key: "l4",
        label: "GPU L4",
        rank: 4,
        session: "gpu-l4",
        memory: "24 GB GDDR6",
        memory_gib: 22.4,
        spec: "121 TFLOP/s bf16",
        bf16_tflops: 121.0,
        est_cu_per_hr: 2.73,
        expected_tok_s: 42.0,
    },
    AcceleratorSpec {
        key: "v5e1",
        label: "TPU v5e-1",
        rank: 5,
        session: "tpu-v5e1",
        memory: "15.75 GiB HBM",
        memory_gib: 15.75,
        spec: "197 TFLOP/s bf16",
        bf16_tflops: 197.0,
        est_cu_per_hr: 3.43,
        expected_tok_s: 58.0,
    },
    AcceleratorSpec {
        key: "t4",
        label: "GPU T4",
        rank: 6,
        session: "gpu-t4",
        memory: "16 GB GDDR6",
        memory_gib: 14.8,
        spec: "65 TFLOP/s fp16",
        bf16_tflops: 65.0,
        est_cu_per_hr: 1.2,
        expected_tok_s: 22.0,
    },
];

pub fn accelerator_by_key(key: &str) -> Option<&'static AcceleratorSpec> {
    ACCELERATORS.iter().find(|a| a.key.eq_ignore_ascii_case(key))
}

pub fn accelerator_label(key: &str) -> &str {
    accelerator_by_key(key).map(|a| a.label).unwrap_or(key)
}

pub fn describe_other_hardware(hw: &str) -> Option<(&'static str, &'static str, &'static str)> {
    match hw.trim().to_ascii_uppercase().as_str() {
        "T4" => Some(("GPU T4", "16 GB GDDR6", "65 TFLOP/s fp16")),
        "L4" => Some(("GPU L4", "24 GB GDDR6", "121 TFLOP/s bf16")),
        "H100" => Some(("GPU H100", "80 GB HBM3", "989 TFLOP/s bf16")),
        "CPU" => Some(("CPU", "High-RAM host", "—")),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ModelPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub detail: &'static str,
    pub model: &'static str,
    pub drafter: &'static str,
    pub max_model_len: u32,
    /// Measured HBM footprint of the weights (README scoreboard).
    pub hbm_gib: f32,
}

pub const MODEL_PRESETS: &[ModelPreset] = &[
    ModelPreset {
        id: "muse",
        label: "Muse Glimmer 1.5",
        detail: "30B dense, INT4, 512K context",
        model: "meta-models/Muse-Glimmer-1.5-30B-INT4",
        drafter: "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
        max_model_len: 524_288,
        hbm_gib: 16.7,
    },
    ModelPreset {
        id: "qwen4",
        label: "Qwen4-35B-A3B",
        detail: "56.8B MoE, DFlash-2 drafter, 512K context",
        model: "Qwen/Qwen4-35B-A3B-FP8",
        drafter: "RadixArk/Qwen4-35B-A3B-Dflash2",
        max_model_len: 524_288,
        hbm_gib: 19.65,
    },
    ModelPreset {
        id: "mistral5",
        label: "Mistral 5 Nano",
        detail: "95B-A7B MoE, 128K context",
        model: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        drafter: "",
        max_model_len: 131_072,
        hbm_gib: 27.9,
    },
];

#[allow(dead_code)]
pub fn preset_by_id(id: &str) -> &'static ModelPreset {
    MODEL_PRESETS
        .iter()
        .find(|p| p.id == id)
        .unwrap_or(&MODEL_PRESETS[0])
}

/// Reasoning efforts each architecture accepts; anything else is an HTTP 400
/// (mirrors `trill.server.parsers.map_reasoning_effort`).
pub fn reasoning_efforts(arch: &str) -> &'static [&'static str] {
    let a = arch.to_ascii_lowercase();
    if a.contains("qwen") {
        &["off", "low", "high", "xhigh"]
    } else if a.contains("muse") || a.contains("glimmer") {
        &["low", "medium", "high", "xhigh"]
    } else if a.contains("mistral") || a.contains("nemochonk") {
        &["low", "high", "max"]
    } else {
        &[]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HuntStrategy {
    Polite,
    #[default]
    Balanced,
    Aggressive,
    Cheapest,
    TpuFirst,
    GpuFirst,
}

impl HuntStrategy {
    pub const ALL: [HuntStrategy; 6] = [
        HuntStrategy::Polite,
        HuntStrategy::Balanced,
        HuntStrategy::Aggressive,
        HuntStrategy::Cheapest,
        HuntStrategy::TpuFirst,
        HuntStrategy::GpuFirst,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            HuntStrategy::Polite => "polite",
            HuntStrategy::Balanced => "balanced",
            HuntStrategy::Aggressive => "aggressive",
            HuntStrategy::Cheapest => "cheapest",
            HuntStrategy::TpuFirst => "tpu-first",
            HuntStrategy::GpuFirst => "gpu-first",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            HuntStrategy::Polite => "Polite",
            HuntStrategy::Balanced => "Balanced",
            HuntStrategy::Aggressive => "Aggressive",
            HuntStrategy::Cheapest => "Cheapest",
            HuntStrategy::TpuFirst => "TPU-first",
            HuntStrategy::GpuFirst => "GPU-first",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkloadPreset {
    #[default]
    Inference30B,
    Inference7B,
    Moe95BA7B,
    Qlora7B,
    SpecGrpo7B,
    Sft7B,
}

impl WorkloadPreset {
    pub const ALL: [WorkloadPreset; 6] = [
        WorkloadPreset::Inference30B,
        WorkloadPreset::Inference7B,
        WorkloadPreset::Moe95BA7B,
        WorkloadPreset::Qlora7B,
        WorkloadPreset::SpecGrpo7B,
        WorkloadPreset::Sft7B,
    ];

    pub fn label(self) -> &'static str {
        match self {
            WorkloadPreset::Inference30B => "Infer 30B (W4A8)",
            WorkloadPreset::Inference7B => "Infer 7B (W4A8)",
            WorkloadPreset::Moe95BA7B => "MoE 95B-A7B",
            WorkloadPreset::Qlora7B => "QLoRA 7B",
            WorkloadPreset::SpecGrpo7B => "Spec-GRPO 7B",
            WorkloadPreset::Sft7B => "SFT Full 7B",
        }
    }

    pub fn is_training(self) -> bool {
        matches!(
            self,
            WorkloadPreset::Qlora7B | WorkloadPreset::SpecGrpo7B | WorkloadPreset::Sft7B
        )
    }

    /// Minimum device memory (GiB) required (with MoE host-tiering allowed where host RAM fits).
    pub fn min_device_gib(self) -> f32 {
        match self {
            WorkloadPreset::Inference30B => 17.0,
            WorkloadPreset::Inference7B => 5.5,
            WorkloadPreset::Moe95BA7B => 15.0,
            WorkloadPreset::Qlora7B => 8.0,
            WorkloadPreset::SpecGrpo7B => 10.5,
            WorkloadPreset::Sft7B => 22.0,
        }
    }

    /// Rough active-compute / bandwidth throughput multiplier relative to 30B reference decode.
    pub fn throughput_scale(self) -> f32 {
        match self {
            WorkloadPreset::Inference30B => 1.0,
            WorkloadPreset::Inference7B => 3.4,
            WorkloadPreset::Moe95BA7B => 1.65,
            WorkloadPreset::Qlora7B => 42.0,
            WorkloadPreset::SpecGrpo7B => 28.0,
            WorkloadPreset::Sft7B => 22.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HuntSettings {
    pub max_cycles: u32,
    pub wait: u32,
    pub max_wait: u32,
    pub request_timeout: u32,
    pub grace_seconds: u32,
    pub beep_on_lock: bool,
    pub strategy: HuntStrategy,
    pub workload: WorkloadPreset,
    /// Hard CU spend cap per hunt (0 = unlimited).
    pub max_units: u32,
    /// Hard CU balance reserve floor never to allocate below (0 = none).
    pub min_reserve_units: u32,
    /// Verify attached chip identity, HBM floor & tensor health after lock.
    pub verify_hw: bool,
}

impl Default for HuntSettings {
    fn default() -> Self {
        Self {
            max_cycles: 120,
            wait: 45,
            max_wait: 90,
            request_timeout: 285,
            grace_seconds: 25,
            beep_on_lock: true,
            strategy: HuntStrategy::Balanced,
            workload: WorkloadPreset::Inference30B,
            max_units: 0,
            min_reserve_units: 0,
            verify_hw: true,
        }
    }
}

impl HuntSettings {
    pub fn normalize(mut self) -> Self {
        self.max_cycles = self.max_cycles.clamp(1, 1000);
        self.wait = self.wait.clamp(1, 600);
        self.max_wait = self.max_wait.clamp(self.wait, 900);
        self.request_timeout = self.request_timeout.clamp(5, 600);
        self.grace_seconds = self.grace_seconds.clamp(1, 120);
        self.max_units = self.max_units.min(100_000);
        self.min_reserve_units = self.min_reserve_units.min(100_000);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatSettings {
    pub system: String,
    pub temperature: f32,
    pub max_tokens: u32,
    /// Empty means "let the engine decide".
    pub effort: String,
}

impl Default for ChatSettings {
    fn default() -> Self {
        Self {
            system: String::new(),
            temperature: 0.7,
            max_tokens: 2048,
            effort: String::new(),
        }
    }
}

/// Everything remembered between launches (`%LOCALAPPDATA%\TrillEngine\settings.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub hunt: HuntSettings,
    pub targets: Vec<String>,
    pub race: bool,
    pub preset: String,
    /// Hub model IDs pinned to the Serve quick-pick list (empty falls back to core presets).
    pub pinned_models: Vec<String>,
    pub auto_serve: bool,
    pub serve_port: u16,
    /// Minutes without a request before a billed session is flagged; 0 disables.
    pub idle_alert_min: u32,
    pub reduce_motion: bool,
    pub zoom: f32,
    pub view: String,
    pub window: [f32; 2],
    pub chat: ChatSettings,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            hunt: HuntSettings::default(),
            targets: vec!["v6e1".into()],
            race: false,
            preset: "muse".into(),
            pinned_models: vec!["muse".into(), "qwen4".into(), "mistral5".into()],
            auto_serve: false,
            serve_port: DEFAULT_SERVE_PORT,
            idle_alert_min: 20,
            reduce_motion: false,
            zoom: 1.0,
            view: "hunt".into(),
            window: WINDOW_SIZE,
            chat: ChatSettings::default(),
        }
    }
}

impl AppSettings {
    /// Repair hand-edited or outdated files so the rest of the app can trust every field.
    pub fn sanitize(mut self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        self.hunt = self.hunt.normalize();
        let mut seen: Vec<String> = Vec::new();
        for t in &self.targets {
            if let Some(a) = accelerator_by_key(t) {
                if !seen.iter().any(|k| k == a.key) {
                    seen.push(a.key.to_string());
                }
            }
        }
        if seen.is_empty() {
            seen.push("v6e1".into());
        }
        if !self.race {
            seen.truncate(1);
        }
        self.targets = seen;
        if crate::catalog::find_model(&crate::catalog::builtin_models(), &self.preset).is_none() {
            self.preset = "muse".into();
        }
        self.pinned_models.retain(|id| !id.trim().is_empty());
        if self.pinned_models.is_empty() {
            self.pinned_models = vec!["muse".into(), "qwen4".into(), "mistral5".into()];
        }
        if self.serve_port < 1024 {
            self.serve_port = DEFAULT_SERVE_PORT;
        }
        self.idle_alert_min = self.idle_alert_min.min(24 * 60);
        self.zoom = finite(self.zoom, 1.0).clamp(0.8, 1.6);
        self.window = [
            finite(self.window[0], WINDOW_SIZE[0]).clamp(MIN_WINDOW_SIZE[0], 7680.0),
            finite(self.window[1], WINDOW_SIZE[1]).clamp(MIN_WINDOW_SIZE[1], 4320.0),
        ];
        self.chat.temperature = finite(self.chat.temperature, 0.7).clamp(0.0, 2.0);
        self.chat.max_tokens = self.chat.max_tokens.clamp(16, 131_072);
        self
    }

    /// Variant of `sanitize` that preserves custom Model Hub IDs from `catalog`.
    pub fn sanitize_with_catalog(mut self, catalog: &[crate::catalog::HubModel]) -> Self {
        let kept_preset = self.preset.clone();
        self = self.sanitize();
        if crate::catalog::find_model(catalog, &kept_preset).is_some() {
            self.preset = kept_preset;
        }
        self
    }
}

/// Locate the `tpu-engine` root directory containing `scripts/hunt_tpu_v6e1.py`.
pub fn resolve_root_dir() -> PathBuf {
    let starts = [
        std::env::current_exe().ok(),
        std::env::current_dir().ok().map(|d| d.join("_")),
    ];
    for start in starts.into_iter().flatten() {
        if let Some(root) = start.ancestors().skip(1).find(|d| is_engine_root(d)) {
            return root.to_path_buf();
        }
    }
    // Compile-time fallback: <root>/gui-rs -> <root>
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match manifest.parent() {
        Some(parent) if is_engine_root(parent) => parent.to_path_buf(),
        _ => manifest,
    }
}

pub fn is_engine_root(dir: &Path) -> bool {
    dir.join("scripts").join("hunt_tpu_v6e1.py").is_file()
}
