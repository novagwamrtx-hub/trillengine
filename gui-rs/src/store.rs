//! On-disk state: settings, hunt history, saved logs and crash reports.
//! Everything lives in `%LOCALAPPDATA%\TrillEngine` and never leaves this PC.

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
        match serde_json::from_str::<AppSettings>(&text) {
            Ok(s) => (s.sanitize(), None),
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
