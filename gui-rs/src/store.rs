//! On-disk state: settings, hunt history, saved logs and crash reports.
//! Everything lives in `%LOCALAPPDATA%\TrillEngine` and never leaves this PC.

use crate::catalog::HubModel;
use crate::config::AppSettings;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const HISTORY_KEEP: usize = 200;

pub fn data_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(std::env::temp_dir)
        .join("TrillEngine")
}

/// Outcome of one finished hunt, one JSON object per line in `hunts.jsonl`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HuntRecord {
    /// Local wall-clock label such as `Dec 24, 16:40`.
    pub when: String,
    pub epoch: Option<f64>,
    /// Weekday 0=Mon..6=Sun.
    pub weekday: Option<u8>,
    pub strategy: Option<String>,
    pub duration_s: f64,
    pub targets: Vec<String>,
    /// `locked`, `exhausted`, `stopped` or `failed`.
    pub outcome: String,
    pub locked_key: Option<String>,
    pub tries: u32,
    pub refused: u32,
    pub timeouts: u32,
    /// `(local hour, tries, locks)`, only for hours that saw a try.
    pub by_hour: Vec<(u8, u32, u32)>,
    /// Rich ledger: `(target, weekday, hour, tries, locks)`.
    pub by_target_hour: Vec<(String, u8, u8, u32, u32)>,
    pub cu_balance_start: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Load settings. A damaged file is set aside, and the message says where.
    pub fn load_settings(&self) -> (AppSettings, Option<String>) {
        let path = self.dir.join("settings.json");
        let Ok(text) = fs::read_to_string(&path) else {
            return (AppSettings::default(), None);
        };
        let catalog = crate::catalog::merged_catalog(&self.load_custom_models());
        match serde_json::from_str::<AppSettings>(&text) {
            Ok(s) => (s.sanitize_with_catalog(&catalog), None),
            Err(e) => {
                let aside = self.dir.join("settings.damaged.json");
                let _ = fs::rename(&path, &aside);
                let msg = format!(
                    "Settings file was unreadable ({e}). Using defaults; the old file is {}",
                    aside.display()
                );
                (AppSettings::default(), Some(msg))
            }
        }
    }

    /// Write through a temp file so a crash mid-write cannot damage the real one.
    pub fn save_settings(&self, s: &AppSettings) -> std::io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join("settings.json.tmp");
        let text = serde_json::to_string_pretty(s).map_err(std::io::Error::other)?;
        fs::write(&tmp, text)?;
        fs::rename(&tmp, self.dir.join("settings.json"))
    }

    /// Most recent hunts first. Unreadable lines are skipped.
    pub fn load_history(&self) -> Vec<HuntRecord> {
        let Ok(text) = fs::read_to_string(self.dir.join("hunts.jsonl")) else {
            return Vec::new();
        };
        text.lines()
            .rev()
            .filter_map(|l| serde_json::from_str(l).ok())
            .take(HISTORY_KEEP)
            .collect()
    }

    pub fn append_history(&self, rec: &HuntRecord) -> std::io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let mut line = serde_json::to_string(rec).map_err(std::io::Error::other)?;
        line.push('\n');
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("hunts.jsonl"))?
            .write_all(line.as_bytes())
    }

    pub fn save_log(&self, stamp: &str, text: &str) -> std::io::Result<PathBuf> {
        let dir = self.dir.join("logs");
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("activity-{stamp}.log"));
        fs::write(&path, text)?;
        Ok(path)
    }

    /// Custom user-added Model Hub entries (`models.json`).
    pub fn load_custom_models(&self) -> Vec<HubModel> {
        let Ok(text) = fs::read_to_string(self.dir.join("models.json")) else {
            return Vec::new();
        };
        serde_json::from_str::<Vec<HubModel>>(&text)
            .unwrap_or_default()
            .into_iter()
            .map(|mut m| {
                m.custom = true;
                m.sanitize()
            })
            .collect()
    }

    pub fn save_custom_models(&self, models: &[HubModel]) -> std::io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join("models.json.tmp");
        let text = serde_json::to_string_pretty(models).map_err(std::io::Error::other)?;
        fs::write(&tmp, text)?;
        fs::rename(&tmp, self.dir.join("models.json"))
    }
}

/// Tries and locks per local hour, summed over past hunts.
pub fn hours_from_history(history: &[HuntRecord]) -> [(u32, u32); 24] {
    let mut out = [(0u32, 0u32); 24];
    for (hour, tries, locks) in history.iter().flat_map(|r| r.by_hour.iter().copied()) {
        if let Some(slot) = out.get_mut(hour as usize) {
            slot.0 += tries;
            slot.1 += locks;
        }
    }
    out
}

fn decay_weight(obs_epoch: Option<f64>, now_epoch: f64, half_life_days: f64) -> f64 {
    let Some(t) = obs_epoch.filter(|v| *v > 0.0) else {
        return 0.5;
    };
    let age_days = ((now_epoch - t) / 86_400.0).max(0.0);
    (-std::f64::consts::LN_2 * age_days / half_life_days.max(0.1)).exp()
}

/// 7x24 (weekday Mon=0..Sun=6 x hour 0..23) Bayesian posterior mean heatmap with recency decay.
pub fn heatmap_from_history(history: &[HuntRecord], target: Option<&str>, now_epoch: f64) -> [[f32; 24]; 7] {
    let mut hour_s = [0.0f64; 24];
    let mut hour_f = [0.0f64; 24];
    let mut cell_s = [[0.0f64; 24]; 7];
    let mut cell_f = [[0.0f64; 24]; 7];
    let mut global_s = 0.0f64;
    let mut global_f = 0.0f64;

    for rec in history {
        let w = decay_weight(rec.epoch, now_epoch, 7.0);
        if !rec.by_target_hour.is_empty() {
            for (tk, dow, hour, tries, locks) in &rec.by_target_hour {
                if target.is_some_and(|t| !t.eq_ignore_ascii_case(tk)) {
                    continue;
                }
                let h = (*hour as usize).min(23);
                let d = (*dow as usize).min(6);
                let s = *locks as f64 * w;
                let f = tries.saturating_sub(*locks) as f64 * w;
                global_s += s;
                global_f += f;
                hour_s[h] += s;
                hour_f[h] += f;
                cell_s[d][h] += s;
                cell_f[d][h] += f;
            }
            continue;
        }
        if let Some(t) = target {
            if !rec.targets.iter().any(|x| x.eq_ignore_ascii_case(t)) {
                continue;
            }
        }
        for &(hour, tries, locks) in &rec.by_hour {
            let h = (hour as usize).min(23);
            let s = locks as f64 * w;
            let f = tries.saturating_sub(locks) as f64 * w;
            global_s += s;
            global_f += f;
            hour_s[h] += s;
            hour_f[h] += f;
            if let Some(dow) = rec.weekday {
                let d = (dow as usize).min(6);
                cell_s[d][h] += s;
                cell_f[d][h] += f;
            } else {
                // Spread legacy undated records gently across weekdays so map reflects hour signal.
                for d in 0..7 {
                    cell_s[d][h] += s / 7.0;
                    cell_f[d][h] += f / 7.0;
                }
            }
        }
    }

    let g_a = 1.0 + global_s;
    let g_b = 2.0 + global_f;
    let g_mean = g_a / (g_a + g_b);
    let mut out = [[0.0f32; 24]; 7];
    for h in 0..24 {
        let h_a = g_mean * 3.0 + hour_s[h];
        let h_b = (1.0 - g_mean) * 3.0 + hour_f[h];
        let h_mean = h_a / (h_a + h_b);
        for d in 0..7 {
            let c_a = h_mean * 2.0 + cell_s[d][h];
            let c_b = (1.0 - h_mean) * 2.0 + cell_f[d][h];
            out[d][h] = (c_a / (c_a + c_b)) as f32;
        }
    }
    out
}

/// Top `(hour, posterior_mean, tries, locks)` windows ranked by Bayesian availability mean.
pub fn best_windows(history: &[HuntRecord], target: Option<&str>, top_k: usize) -> Vec<(u8, f32, u32, u32)> {
    let mut tries = [0u32; 24];
    let mut locks = [0u32; 24];
    let mut gs = 0.0f64;
    let mut gf = 0.0f64;
    for rec in history {
        if let Some(t) = target {
            if !rec.targets.iter().any(|x| x.eq_ignore_ascii_case(t)) {
                continue;
            }
        }
        for &(h, tr, lk) in &rec.by_hour {
            if let Some(slot) = tries.get_mut(h as usize) {
                *slot += tr;
                locks[h as usize] += lk;
                gs += lk as f64;
                gf += tr.saturating_sub(lk) as f64;
            }
        }
    }
    let g_mean = (1.0 + gs) / (3.0 + gs + gf);
    let mut ranked: Vec<(u8, f32, u32, u32)> = (0..24)
        .map(|h| {
            let tr = tries[h];
            let lk = locks[h];
            let a = g_mean * 3.0 + lk as f64;
            let b = (1.0 - g_mean) * 3.0 + tr.saturating_sub(lk) as f64;
            (h as u8, (a / (a + b)) as f32, tr, lk)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.2.cmp(&a.2))
    });
    ranked.truncate(top_k.max(1));
    ranked
}

/// The release build aborts on panic, so leave a trace the user can send.
pub fn install_crash_log() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let dir = data_dir();
        let _ = fs::create_dir_all(&dir);
        if let Ok(mut f) = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("crash.log"))
        {
            let _ = writeln!(
                f,
                "{} trill-gui {}: {info}",
                crate::parsers::local_stamp(),
                env!("CARGO_PKG_VERSION")
            );
        }
        default(info);
    }));
}
