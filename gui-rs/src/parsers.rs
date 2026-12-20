//! Pure parsers for Colab CLI output, hunter logs, `/metrics` JSON, and hunt backoff state.

use crate::config::{accelerator_by_key, describe_other_hardware, HuntSettings};
use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

pub fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn local_hms() -> String {
    // Windows-friendly wall-clock HH:MM:SS without pulling in chrono.
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTimeWin {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            milliseconds: u16,
        }
        extern "system" {
            fn GetLocalTime(lp_system_time: *mut SystemTimeWin);
        }
        let mut st = SystemTimeWin {
            year: 0,
            month: 0,
            day_of_week: 0,
            day: 0,
            hour: 0,
            minute: 0,
            second: 0,
            milliseconds: 0,
        };
        unsafe { GetLocalTime(&mut st) };
        format!("{:02}:{:02}:{:02}", st.hour, st.minute, st.second)
    }
    #[cfg(not(windows))]
    {
        let secs = now_unix() as u64;
        let sod = secs % 86_400;
        format!("{:02}:{:02}:{:02}", sod / 3600, (sod % 3600) / 60, sod % 60)
    }
}

fn re_ansi() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"\x1b\[[0-9;?]*[ -/]*[@-~]").unwrap())
}

fn re_ts() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^\[(\d{2}:\d{2}:\d{2})\]\s?").unwrap())
}

fn re_key_prefix() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)^\s*\[(v6e1|v5e1|g4|a100)\]\s*").unwrap())
}

fn re_cycle() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)\bCycle\s+(\d+)\s*/\s*(\d+)").unwrap())
}

fn re_http() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    // Avoid matching decimals like `3.502` or longer numbers like `15030`.
    R.get_or_init(|| Regex::new(r"(?:^|[^\d.])(50[234]|429)(?:$|[^\d])").unwrap())
}

fn re_http_words() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"(?i)service unavailable|bad gateway|gateway time-?out|too many requests")
            .unwrap()
    })
}

fn re_apex_locked() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"APEX_LOCKED\s+(\{.*\})").unwrap())
}

fn re_tpu_ready() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"TPU_READY:(\S+)").unwrap())
}

fn re_single_fail() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)^\s*(v6e1|v5e1):\s+(.*)$").unwrap())
}

fn re_exhausted() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"(?i)NO_\w+_AFTER_(\d+)_CYCLES|APEX HUNT FINISHED: no accelerator").unwrap()
    })
}

fn re_init() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(
            r"(?i)APEX HUNT START|DETECTED EXISTING|Using existing session|ADOPTED|Existing Colab session",
        )
        .unwrap()
    })
}

fn re_alloc() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r">>> ALLOCATED|SUCCESS! Allocated").unwrap())
}

fn re_auth_err() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"(?i)auth error|invalid_grant|\b401 unauthorized|\b403 forbidden|traceback")
            .unwrap()
    })
}

fn re_non_hunt_err() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(
            r"(?i)traceback|\berror\b|exception|\bfailed\b|permission denied|connection refused|could not resolve",
        )
        .unwrap()
    })
}

fn re_non_hunt_ok() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"(?i)\b(ok|ready|listening|uvicorn running|complete|extracted)\b").unwrap()
    })
}

fn re_timeout() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)client timeout|TIMEOUT after").unwrap())
}

fn re_fail_rc() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"\bfailed rc=").unwrap())
}

fn re_http_ctx() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)\bHTTP\b|status|error").unwrap())
}

pub fn strip_ansi(s: &str) -> String {
    re_ansi().replace_all(s, "").into_owned()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogSource {
    Hunt,
    Deploy,
    Serve,
    Tunnel,
    System,
}

impl LogSource {
    pub fn default_tag(self) -> &'static str {
        match self {
            LogSource::Hunt => "HUNT",
            LogSource::Deploy => "DEPLOY",
            LogSource::Serve => "SERVE",
            LogSource::Tunnel => "TUNNEL",
            LogSource::System => "SYS",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Ok,
    Info,
    Warn,
    Error,
    Muted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogEvent {
    Cycle,
    Fail,
    Timeout,
    Http,
    Alloc,
    Lock,
    JaxOk,
    Exhausted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    pub id: u64,
    pub ts: String,
    pub source: LogSource,
    pub tag: String,
    pub level: LogLevel,
    pub text: String,
    pub event: Option<LogEvent>,
    pub key: Option<String>,
    pub cycle: Option<u32>,
    pub max_cycles: Option<u32>,
    pub session: Option<String>,
}

impl LogEntry {
    pub fn system(tag: &str, level: LogLevel, text: impl Into<String>) -> Self {
        Self {
            id: 0,
            ts: local_hms(),
            source: LogSource::System,
            tag: tag.to_string(),
            level,
            text: text.into(),
            event: None,
            key: None,
            cycle: None,
            max_cycles: None,
            session: None,
        }
    }
}

pub fn parse_log_line(raw: &str, source: LogSource) -> Option<LogEntry> {
    let cleaned = strip_ansi(raw);
    let mut line = cleaned.trim_end();
    if line.trim().is_empty() {
        return None;
    }
    let mut ts = local_hms();
    if let Some(cap) = re_ts().captures(line) {
        ts = cap[1].to_string();
        let m = cap.get(0).unwrap();
        line = &line[m.end()..];
    }
    let text = line.trim().to_string();
    let key = re_key_prefix()
        .captures(line)
        .map(|c| c[1].to_ascii_lowercase());

    let mut entry = LogEntry {
        id: 0,
        ts,
        source,
        tag: source.default_tag().to_string(),
        level: LogLevel::Info,
        text,
        event: None,
        key,
        cycle: None,
        max_cycles: None,
        session: None,
    };

    if source != LogSource::Hunt {
        if re_non_hunt_err().is_match(line) {
            entry.tag = "ERR".to_string();
            entry.level = LogLevel::Error;
        } else if re_non_hunt_ok().is_match(line) {
            entry.level = LogLevel::Ok;
        }
        return Some(entry);
    }

    if let Some(cap) = re_apex_locked().captures(line) {
        if let Ok(v) = serde_json::from_str::<Value>(&cap[1]) {
            entry.session = v
                .get("winner_session")
                .and_then(|s| s.as_str())
                .map(str::to_string);
            if let Some(wk) = v.get("winner_key").and_then(|s| s.as_str()) {
                entry.key = Some(wk.to_ascii_lowercase());
            }
        }
        entry.tag = "OK".to_string();
        entry.level = LogLevel::Ok;
        entry.event = Some(LogEvent::Lock);
        return Some(entry);
    }

    if let Some(cap) = re_tpu_ready().captures(line) {
        entry.session = Some(cap[1].to_string());
        entry.tag = "OK".to_string();
        entry.level = LogLevel::Ok;
        entry.event = Some(LogEvent::Lock);
        return Some(entry);
    }

    if line.contains("JAX_TPU_OK") {
        entry.tag = "OK".to_string();
        entry.level = LogLevel::Ok;
        entry.event = Some(LogEvent::JaxOk);
        return Some(entry);
    }

    if re_alloc().is_match(line) {
        entry.tag = "OK".to_string();
        entry.level = LogLevel::Ok;
        entry.event = Some(LogEvent::Alloc);
        return Some(entry);
    }

    if re_exhausted().is_match(line) {
        entry.tag = "WARN".to_string();
        entry.level = LogLevel::Warn;
        entry.event = Some(LogEvent::Exhausted);
        return Some(entry);
    }

    if re_auth_err().is_match(line) {
        entry.tag = "ERR".to_string();
        entry.level = LogLevel::Error;
        return Some(entry);
    }

    if let Some(cap) = re_cycle().captures(line) {
        entry.cycle = cap[1].parse().ok();
        entry.max_cycles = cap[2].parse().ok();
        entry.tag = "HUNT".to_string();
        entry.level = LogLevel::Info;
        entry.event = Some(LogEvent::Cycle);
        return Some(entry);
    }

    let single_fail = re_single_fail().captures(line);
    let is_fail = re_fail_rc().is_match(line) || single_fail.is_some();
    if is_fail {
        if let Some(cap) = single_fail {
            if entry.key.is_none() {
                entry.key = Some(cap[1].to_ascii_lowercase());
            }
        }
        let is_timeout = re_timeout().is_match(line);
        if let Some(hc) = re_http().captures(line) {
            entry.tag = hc[1].to_string();
            entry.level = LogLevel::Warn;
            entry.event = Some(LogEvent::Fail);
        } else if re_http_words().is_match(line) {
            entry.tag = "503".to_string();
            entry.level = LogLevel::Warn;
            entry.event = Some(LogEvent::Fail);
        } else {
            entry.tag = "RETRY".to_string();
            entry.level = LogLevel::Warn;
            entry.event = Some(if is_timeout {
                LogEvent::Timeout
            } else {
                LogEvent::Fail
            });
        }
        return Some(entry);
    }

    let http_cap = if re_http_ctx().is_match(line) {
        re_http().captures(line)
    } else {
        None
    };
    if http_cap.is_some() || re_http_words().is_match(line) {
        entry.tag = http_cap
            .map(|c| c[1].to_string())
            .unwrap_or_else(|| "503".to_string());
        entry.level = LogLevel::Warn;
        entry.event = Some(LogEvent::Http);
        return Some(entry);
    }

    if re_init().is_match(line) {
        entry.tag = "INIT".to_string();
        entry.level = LogLevel::Info;
        return Some(entry);
    }

    if line.contains("Stopping duplicate") || line.contains("Grace window") {
        entry.tag = "HUNT".to_string();
        entry.level = LogLevel::Warn;
        return Some(entry);
    }

    if line.contains("WARNING") {
        entry.tag = "WARN".to_string();
        entry.level = LogLevel::Warn;
        return Some(entry);
    }

    entry.tag = "HUNT".to_string();
    entry.level = LogLevel::Muted;
    Some(entry)
}

// --------------------------------------------------------------------------------------
// colab usage
// --------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq)]
pub struct UsageInfo {
    pub ok: bool,
    pub balance: Option<f64>,
    pub rate: Option<f64>,
    pub assignments: Option<u32>,
    pub updated_at: Option<f64>,
    pub error: Option<String>,
}

fn re_usage_bal() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)Current balance:\s*([\d,]+(?:\.\d+)?)").unwrap())
}

fn re_usage_rate() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)Usage rate:\s*([\d,]+(?:\.\d+)?)\s*/\s*hr").unwrap())
}

fn re_usage_active() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)Active assignments:\s*(\d+)").unwrap())
}

pub fn parse_usage(text: &str) -> UsageInfo {
    let cleaned = strip_ansi(text);
    let balance = re_usage_bal()
        .captures(&cleaned)
        .and_then(|c| c[1].replace(',', "").parse::<f64>().ok());
    let rate = re_usage_rate()
        .captures(&cleaned)
        .and_then(|c| c[1].replace(',', "").parse::<f64>().ok());
    let assignments = re_usage_active()
        .captures(&cleaned)
        .and_then(|c| c[1].parse::<u32>().ok());
    UsageInfo {
        ok: balance.is_some(),
        balance,
        rate,
        assignments,
        updated_at: None,
        error: None,
    }
}

// --------------------------------------------------------------------------------------
// colab sessions
// --------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInfo {
    pub name: String,
    pub endpoint: String,
    pub hardware: String,
    pub shape: String,
    pub variant: String,
    pub status: String,
    pub orphan: bool,
    pub hw_key: String,
    pub hw_label: String,
    pub hw_memory: String,
    pub hw_spec: String,
}

fn re_session_line() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^\[([^\]]+)\]\s+(\S+)\s*(.*)$").unwrap())
}

pub fn hardware_key(hw: &str) -> Option<&'static str> {
    let norm: String = hw
        .chars()
        .filter(|c| !matches!(c, '-' | ' '))
        .collect::<String>()
        .to_ascii_uppercase();
    match norm.as_str() {
        "V6E1" => Some("v6e1"),
        "V5E1" => Some("v5e1"),
        "G4" => Some("g4"),
        "A100" => Some("a100"),
        _ => None,
    }
}

pub fn describe_hardware(hw: &str) -> (String, String, String, String) {
    if let Some(key) = hardware_key(hw) {
        if let Some(acc) = accelerator_by_key(key) {
            return (
                acc.key.to_string(),
                acc.label.to_string(),
                acc.memory.to_string(),
                acc.spec.to_string(),
            );
        }
    }
    if let Some((label, mem, spec)) = describe_other_hardware(hw) {
        return (
            hw.trim().to_ascii_lowercase(),
            label.to_string(),
            mem.to_string(),
            spec.to_string(),
        );
    }
    let key = hw.trim().to_ascii_lowercase();
    (
        if key.is_empty() { "unknown".into() } else { key },
        if hw.trim().is_empty() {
            "Unknown".into()
        } else {
            hw.trim().to_string()
        },
        "—".into(),
        "—".into(),
    )
}

pub fn parse_sessions(text: &str) -> Vec<SessionInfo> {
    let cleaned = strip_ansi(text);
    let mut out = Vec::new();
    for raw in cleaned.lines() {
        let line = raw.trim();
        let Some(cap) = re_session_line().captures(line) else {
            continue;
        };
        let name = cap[1].trim().to_string();
        if name.eq_ignore_ascii_case("colab") {
            continue;
        }
        let endpoint = cap[2].to_string();
        let mut fields: HashMap<String, String> = HashMap::new();
        for part in cap[3].split('|') {
            if let Some((k, v)) = part.split_once(':') {
                fields.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let hardware = fields.get("hardware").cloned().unwrap_or_default();
        let (hw_key, hw_label, hw_memory, hw_spec) = describe_hardware(&hardware);
        out.push(SessionInfo {
            orphan: name == "?",
            name,
            endpoint,
            hardware,
            shape: fields.get("shape").cloned().unwrap_or_default(),
            variant: fields.get("variant").cloned().unwrap_or_default(),
            status: fields.get("status").cloned().unwrap_or_default(),
            hw_key,
            hw_label,
            hw_memory,
            hw_spec,
        });
    }
    out
}

// --------------------------------------------------------------------------------------
// /metrics JSON parser
// --------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineMetrics {
    pub model_id: String,
    pub model_arch: String,
    pub paused: bool,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub hbm_used_gib: f64,
    pub hbm_limit_gib: f64,
    pub hbm_mbu_pct: f64,
    /// Normalized 0..=100 percentage.
    pub spec_accept_pct: f64,
    pub active_requests: u32,
}

fn json_f64(v: &Value, keys: &[&str]) -> Option<f64> {
    for k in keys {
        if let Some(n) = v.get(*k).and_then(|x| x.as_f64()) {
            if n.is_finite() {
                return Some(n);
            }
        }
    }
    None
}

pub fn parse_metrics(json_text: &str) -> Option<EngineMetrics> {
    let v: Value = serde_json::from_str(json_text).ok()?;
    if !v.is_object() {
        return None;
    }
    let hbm_used_gib = json_f64(&v, &["hbm_used_gib"])
        .or_else(|| json_f64(&v, &["hbm_used_bytes"]).map(|b| b / GIB))
        .unwrap_or(0.0)
        .max(0.0);
    let hbm_limit_gib = json_f64(&v, &["hbm_limit_gib"])
        .or_else(|| json_f64(&v, &["hbm_limit_bytes"]).map(|b| b / GIB))
        .unwrap_or(0.0)
        .max(0.0);

    let raw_accept = json_f64(&v, &["spec_accept_rate"]).unwrap_or(0.0).max(0.0);
    let spec_accept_pct = if raw_accept <= 1.0001 {
        raw_accept * 100.0
    } else {
        raw_accept.min(100.0)
    };

    Some(EngineMetrics {
        model_id: v
            .get("model_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        model_arch: v
            .get("model_arch")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        paused: v.get("paused").and_then(|x| x.as_bool()).unwrap_or(false),
        decode_tok_s: json_f64(&v, &["decode_tok_s", "decode_tok_per_sec"])
            .unwrap_or(0.0)
            .max(0.0),
        prefill_tok_s: json_f64(&v, &["prefill_tok_s", "prefill_tok_per_sec"])
            .unwrap_or(0.0)
            .max(0.0),
        hbm_used_gib,
        hbm_limit_gib,
        hbm_mbu_pct: json_f64(&v, &["hbm_mbu_pct"]).unwrap_or(0.0).max(0.0),
        spec_accept_pct,
        active_requests: v
            .get("active_requests")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as u32,
    })
}

// --------------------------------------------------------------------------------------
// HuntTracker (mirrors hunter backoff + live ticking countdown)
// --------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HuntStatus {
    Idle,
    Running,
    Locked,
    Exhausted,
    Stopped,
    Failed,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HuntPhase {
    Idle,
    Starting,
    Requesting,
    Waiting,
    Verifying,
    Done,
}

#[derive(Debug, Clone)]
pub struct HuntTracker {
    pub mode: String, // "v6e1" | "apex"
    pub targets: Vec<String>,
    pub settings: HuntSettings,
    pub status: HuntStatus,
    pub phase: HuntPhase,
    pub cycles: HashMap<String, u32>,
    pub waits: HashMap<String, u32>,
    pub wait_until: Option<f64>,
    pub active_key: Option<String>,
    pub locked_session: Option<String>,
    pub locked_key: Option<String>,
    pub last_http: Option<String>,
    pub max_cycles: u32,
    pub exhausted: bool,
    pub returncode: Option<i32>,
}

impl Default for HuntTracker {
    fn default() -> Self {
        Self {
            mode: String::new(),
            targets: Vec::new(),
            settings: HuntSettings::default(),
            status: HuntStatus::Idle,
            phase: HuntPhase::Idle,
            cycles: HashMap::new(),
            waits: HashMap::new(),
            wait_until: None,
            active_key: None,
            locked_session: None,
            locked_key: None,
            last_http: None,
            max_cycles: HuntSettings::default().max_cycles,
            exhausted: false,
            returncode: None,
        }
    }
}

impl HuntTracker {
    pub fn start(mode: &str, targets: Vec<String>, settings: HuntSettings) -> Self {
        let mut waits = HashMap::new();
        for t in &targets {
            waits.insert(t.clone(), settings.wait);
        }
        Self {
            mode: mode.to_string(),
            targets,
            settings,
            status: HuntStatus::Running,
            phase: HuntPhase::Starting,
            cycles: HashMap::new(),
            waits,
            wait_until: None,
            active_key: None,
            locked_session: None,
            locked_key: None,
            last_http: None,
            max_cycles: settings.max_cycles,
            exhausted: false,
            returncode: None,
        }
    }

    fn key_for(&self, entry: &LogEntry) -> String {
        if let Some(k) = &entry.key {
            return k.clone();
        }
        self.targets
            .first()
            .cloned()
            .unwrap_or_else(|| "v6e1".to_string())
    }

    pub fn observe(&mut self, entry: &LogEntry, now: f64) {
        let Some(ev) = entry.event else {
            return;
        };
        let key = self.key_for(entry);
        match ev {
            LogEvent::Cycle => {
                if let Some(c) = entry.cycle {
                    self.cycles.insert(key.clone(), c);
                }
                if let Some(mc) = entry.max_cycles {
                    if mc > 0 {
                        self.max_cycles = mc;
                    }
                }
                self.active_key = Some(key);
                self.phase = HuntPhase::Requesting;
                self.wait_until = None;
            }
            LogEvent::Fail | LogEvent::Timeout => {
                if entry.tag != "RETRY" && entry.tag != "WARN" {
                    self.last_http = Some(entry.tag.clone());
                }
                let cycle = *self.cycles.get(&key).unwrap_or(&1);
                let delay = if ev == LogEvent::Timeout && self.mode == "v6e1" {
                    10
                } else {
                    let cur = *self.waits.get(&key).unwrap_or(&self.settings.wait);
                    let next = if self.mode == "v6e1" {
                        if cycle % 3 == 0 {
                            self.settings.max_wait.min((cur as f64 * 1.15) as u32)
                        } else {
                            cur
                        }
                    } else {
                        self.settings.max_wait.min(((cur as f64 * 1.25) as u32) + 1)
                    };
                    self.waits.insert(key.clone(), next);
                    cur
                };
                self.phase = HuntPhase::Waiting;
                self.active_key = Some(key);
                self.wait_until = Some(now + delay as f64);
            }
            LogEvent::Http => {
                self.last_http = Some(entry.tag.clone());
            }
            LogEvent::Alloc | LogEvent::JaxOk => {
                self.phase = HuntPhase::Verifying;
                if ev == LogEvent::Alloc {
                    self.locked_key = Some(key);
                }
            }
            LogEvent::Lock => {
                self.status = HuntStatus::Locked;
                self.phase = HuntPhase::Done;
                self.wait_until = None;
                self.locked_session = entry.session.clone();
                self.locked_key = entry
                    .key
                    .clone()
                    .or_else(|| self.locked_key.clone())
                    .or(Some(key));
            }
            LogEvent::Exhausted => {
                self.phase = HuntPhase::Done;
                self.exhausted = true;
            }
        }
    }

    pub fn finish(&mut self, rc: i32, stopped: bool) {
        self.returncode = Some(rc);
        self.wait_until = None;
        self.phase = HuntPhase::Done;
        if self.status == HuntStatus::Locked {
            return;
        }
        if stopped {
            self.status = HuntStatus::Stopped;
        } else if rc == 0 {
            self.status = if self.locked_session.is_some() {
                HuntStatus::Locked
            } else {
                HuntStatus::Done
            };
        } else {
            self.status = if self.exhausted {
                HuntStatus::Exhausted
            } else {
                HuntStatus::Failed
            };
        }
    }

    pub fn current_cycle(&self) -> u32 {
        self.cycles.values().copied().max().unwrap_or(0)
    }

    pub fn remaining_wait_secs(&self, now: f64) -> Option<u32> {
        let target = self.wait_until?;
        let rem = (target - now).ceil();
        if rem > 0.0 {
            Some(rem as u32)
        } else {
            Some(0)
        }
    }

    pub fn progress(&self) -> f32 {
        if self.status == HuntStatus::Locked {
            return 1.0;
        }
        if self.max_cycles == 0 {
            return 0.0;
        }
        (self.current_cycle() as f32 / self.max_cycles as f32).clamp(0.0, 1.0)
    }

    pub fn status_line(&self, now: f64) -> String {
        let cycle = self.current_cycle();
        let active_label = self
            .active_key
            .as_deref()
            .and_then(accelerator_by_key)
            .map(|a| a.label)
            .or_else(|| self.active_key.as_deref())
            .unwrap_or("target");

        match self.status {
            HuntStatus::Idle => "Idle · Ready to hunt".to_string(),
            HuntStatus::Locked => {
                let sess = self.locked_session.as_deref().unwrap_or("session");
                format!("Locked · {sess} ready")
            }
            HuntStatus::Stopped => {
                if cycle > 0 {
                    format!("Stopped at cycle {cycle} / {}", self.max_cycles)
                } else {
                    "Stopped".to_string()
                }
            }
            HuntStatus::Exhausted => {
                format!("Exhausted · No capacity after {} cycles", self.max_cycles)
            }
            HuntStatus::Failed => format!(
                "Exited (rc {}) · No session locked",
                self.returncode.unwrap_or(-1)
            ),
            HuntStatus::Done => "Hunt finished".to_string(),
            HuntStatus::Running => match self.phase {
                HuntPhase::Starting => "Starting hunter…".to_string(),
                HuntPhase::Verifying => format!("Allocated {active_label} · Verifying JAX…"),
                HuntPhase::Requesting => {
                    if cycle > 0 {
                        format!(
                            "Cycle {cycle} / {} · Probing {active_label}…",
                            self.max_cycles
                        )
                    } else {
                        format!("Probing {active_label}…")
                    }
                }
                HuntPhase::Waiting => {
                    let rem = self.remaining_wait_secs(now).unwrap_or(0);
                    let suffix = if rem > 0 {
                        format!("Waiting {rem}s")
                    } else {
                        "Retrying now…".to_string()
                    };
                    if let Some(code) = &self.last_http {
                        format!(
                            "Cycle {cycle} / {} · {suffix} (last HTTP {code})",
                            self.max_cycles
                        )
                    } else {
                        format!("Cycle {cycle} / {} · {suffix}", self.max_cycles)
                    }
                }
                HuntPhase::Done | HuntPhase::Idle => "Finishing…".to_string(),
            },
        }
    }
}
