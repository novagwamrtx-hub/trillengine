//! Static catalogue, defaults, and filesystem path resolution for TrillEngine Hunt.

use std::path::{Path, PathBuf};

pub const SERVE_PORT: u16 = 8000;
pub const WINDOW_SIZE: [f32; 2] = [1120.0, 690.0];
pub const MIN_WINDOW_SIZE: [f32; 2] = [900.0, 580.0];

pub const EMBLEM_JPEG: &[u8] = include_bytes!("../../scripts/gui_assets/trill_emblem.jpg");

#[derive(Debug, Clone, Copy)]
pub struct AcceleratorSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: &'static str,
    pub rank: u8,
    pub session: &'static str,
    pub memory: &'static str,
    pub spec: &'static str,
}

/// Priority order mirrors `hunt_apex.TARGETS` (lower rank wins).
pub const ACCELERATORS: &[AcceleratorSpec] = &[
    AcceleratorSpec {
        key: "v6e1",
        label: "TPU v6e-1",
        kind: "tpu",
        rank: 0,
        session: "tpu-v6e1",
        memory: "31.25 GiB HBM",
        spec: "918 TFLOP/s bf16",
    },
    AcceleratorSpec {
        key: "v5e1",
        label: "TPU v5e-1",
        kind: "tpu",
        rank: 3,
        session: "tpu-v5e1",
        memory: "15.75 GiB HBM",
        spec: "197 TFLOP/s bf16",
    },
    AcceleratorSpec {
        key: "g4",
        label: "GPU G4",
        kind: "gpu",
        rank: 1,
        session: "gpu-g4",
        memory: "96 GB GDDR7",
        spec: "RTX PRO 6000 Blackwell",
    },
    AcceleratorSpec {
        key: "a100",
        label: "GPU A100",
        kind: "gpu",
        rank: 2,
        session: "gpu-a100",
        memory: "40–80 GB HBM2e",
        spec: "312 TFLOP/s bf16",
    },
];

pub fn accelerator_by_key(key: &str) -> Option<&'static AcceleratorSpec> {
    ACCELERATORS.iter().find(|a| a.key.eq_ignore_ascii_case(key))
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
    pub model: &'static str,
    pub drafter: &'static str,
    pub max_model_len: u32,
}

pub const MODEL_PRESETS: &[ModelPreset] = &[
    ModelPreset {
        id: "muse",
        label: "Muse Glimmer 1.5 (30B INT4 · 512K)",
        model: "meta-models/Muse-Glimmer-1.5-30B-INT4",
        drafter: "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
        max_model_len: 524_288,
    },
    ModelPreset {
        id: "qwen4",
        label: "Qwen4-35B-A3B + DFlash-2",
        model: "Qwen/Qwen4-35B-A3B-FP8",
        drafter: "RadixArk/Qwen4-35B-A3B-Dflash2",
        max_model_len: 524_288,
    },
    ModelPreset {
        id: "mistral5",
        label: "Mistral 5 Nano (95B-A7B)",
        model: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        drafter: "",
        max_model_len: 131_072,
    },
];

pub fn preset_by_id(id: &str) -> &'static ModelPreset {
    MODEL_PRESETS
        .iter()
        .find(|p| p.id == id)
        .unwrap_or(&MODEL_PRESETS[0])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HuntSettings {
    pub max_cycles: u32,
    pub wait: u32,
    pub max_wait: u32,
    pub request_timeout: u32,
    pub grace_seconds: u32,
    pub beep_on_lock: bool,
}

impl Default for HuntSettings {
    fn default() -> Self {
        Self {
            max_cycles: 120,
            wait: 45,
            max_wait: 90,
            request_timeout: 180,
            grace_seconds: 25,
            beep_on_lock: true,
        }
    }
}

impl HuntSettings {
    pub fn normalize(mut self) -> Self {
        self.max_cycles = self.max_cycles.max(1);
        self.wait = self.wait.max(1);
        self.max_wait = self.max_wait.max(self.wait);
        self.request_timeout = self.request_timeout.max(5);
        self.grace_seconds = self.grace_seconds.max(1);
        self
    }
}

/// Locate the `tpu-engine` root directory containing `scripts/hunt_tpu_v6e1.py`.
pub fn resolve_root_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        while let Some(dir) = cur {
            if is_engine_root(dir) {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd.as_path());
        while let Some(dir) = cur {
            if is_engine_root(dir) {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }
    // Compile-time fallback: <root>/gui-rs -> <root>
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(parent) = manifest.parent() {
        if is_engine_root(parent) {
            return parent.to_path_buf();
        }
    }
    manifest
}

fn is_engine_root(dir: &Path) -> bool {
    dir.join("scripts").join("hunt_tpu_v6e1.py").is_file()
}
