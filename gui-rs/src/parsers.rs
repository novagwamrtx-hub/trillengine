//! Pure parsers for Colab CLI output, hunter logs and `/metrics` JSON.

use crate::config::{accelerator_by_key, describe_other_hardware};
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

#[derive(Debug, Clone, Copy, Default)]
struct LocalTime {
    year: u16,
    month: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
}

/// Windows-friendly local wall clock without pulling in chrono.
fn local_time() -> LocalTime {
    #[cfg(windows)]
    {
        // Win32 SYSTEMTIME: year, month, weekday, day, hour, minute, second, milliseconds.
        extern "system" {
            fn GetLocalTime(lp_system_time: *mut [u16; 8]);
        }
        let mut t = [0u16; 8];
        // SAFETY: SYSTEMTIME is exactly eight consecutive u16 fields.
        unsafe { GetLocalTime(&mut t) };
        LocalTime {
            year: t[0],
            month: t[1],
            day: t[3],
            hour: t[4],
            minute: t[5],
            second: t[6],
        }
    }
    #[cfg(not(windows))]
    {
        let sod = (now_unix() as u64) % 86_400;
        LocalTime {
            hour: (sod / 3600) as u16,
            minute: (sod % 3600 / 60) as u16,
            second: (sod % 60) as u16,
            ..LocalTime::default()
        }
    }
}

pub fn local_hms() -> String {
    let t = local_time();
    format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second)
}

/// Local weekday matching Python `datetime.weekday()` (`0=Mon..6=Sun`).
pub fn local_weekday() -> u8 {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetLocalTime(lp_system_time: *mut [u16; 8]);
        }
        let mut t = [0u16; 8];
        // SAFETY: SYSTEMTIME is exactly eight consecutive u16 fields; index 2 is wDayOfWeek (0=Sun..6=Sat).
        unsafe { GetLocalTime(&mut t) };
        ((t[2] + 6) % 7) as u8
    }
    #[cfg(not(windows))]
    {
        let days = (now_unix().max(0.0) as u64) / 86_400;
        // 1970-01-01 was Thursday (index 3 in 0=Mon..6=Sun).
        ((days + 3) % 7) as u8
    }
}

/// `Dec 24, 16:40`
pub fn local_stamp() -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let t = local_time();
    let month = MONTHS.get((t.month as usize).wrapping_sub(1)).unwrap_or(&"");
    format!("{month} {}, {:02}:{:02}", t.day, t.hour, t.minute)
}

/// `20261224-164005`, safe in file names.
pub fn file_stamp() -> String {
    let t = local_time();
    format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        t.year, t.month, t.day, t.hour, t.minute, t.second
    )
}

/// `48s`, `14m 05s`, `3h 07m`, `2d 4h`
pub fn human_duration(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 if s.is_multiple_of(60) => format!("{}m", s / 60),
        60..=3599 => format!("{}m {:02}s", s / 60, s % 60),
        3600..=86_399 => format!("{}h {:02}m", s / 3600, s % 3600 / 60),
        _ => format!("{}d {}h", s / 86_400, s % 86_400 / 3600),
    }
}

/// Last non-empty line, cut to a readable length on a character boundary.
pub fn last_line_snippet(text: &str, fallback: &str) -> String {
    let cleaned = strip_ansi(text);
    let Some(line) = cleaned.lines().rev().map(str::trim).find(|l| !l.is_empty()) else {
        return fallback.to_string();
    };
    if line.chars().count() > 160 {
        line.chars().take(160).chain(['…']).collect()
    } else {
        line.to_string()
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

pub const EVENT_PREFIX: &str = "__TRILL_EVENT__:";

fn re_key_prefix() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)^\s*\[(v6e1|v5e1|h100|g4|a100|l4|t4)\]\s*").unwrap())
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
    R.get_or_init(|| Regex::new(r"(?i)client timeout|TIMEOUT after|\brc=124\b").unwrap())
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
    Circuit,
    Backoff,
    /// Another TPU is running, and Colab gives an account only one.
    Blocked,
    VerifyOk,
    VerifyFailed,
    BudgetBlocked,
    AuthExpired,
    Usage,
    Stopped,
    StrategyPlan,
}

#[derive(Debug, Clone, PartialEq)]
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
    /// True when parsed from a structured `__TRILL_EVENT__:` JSONL line.
    pub from_event: bool,
    /// Optional structured payload from `__TRILL_EVENT__:`.
    pub structured: Option<Value>,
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
            from_event: false,
            structured: None,
        }
    }
}

fn parse_structured_event(json_text: &str, source: LogSource) -> Option<LogEntry> {
    let v: Value = serde_json::from_str(json_text).ok()?;
    let ev_type = v.get("type")?.as_str()?;
    let ts = v
        .get("ts")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(local_hms);
    let key = v
        .get("key")
        .or_else(|| v.get("winner_key"))
        .and_then(Value::as_str)
        .map(|s| s.to_ascii_lowercase());
    let cycle = v.get("cycle").and_then(Value::as_u64).map(|n| n as u32);
    let max_cycles = v.get("max_cycles").and_then(Value::as_u64).map(|n| n as u32);
    let session = v
        .get("session")
        .or_else(|| v.get("winner_session"))
        .and_then(Value::as_str)
        .map(str::to_string);

    let (event, tag, level, text) = match ev_type {
        "attempt_start" => (
            Some(LogEvent::Cycle),
            "HUNT",
            LogLevel::Info,
            format!(
                "Cycle {}/{} asking {}",
                cycle.unwrap_or(0),
                max_cycles.unwrap_or(0),
                key.as_deref().unwrap_or("?")
            ),
        ),
        "attempt_result" => {
            let ok = v.get("ok").and_then(Value::as_bool).unwrap_or(false);
            let ec = v.get("error_class").and_then(Value::as_str).unwrap_or("");
            let code = v.get("http_status").and_then(Value::as_str);
            if ok {
                (
                    Some(LogEvent::Alloc),
                    "OK",
                    LogLevel::Ok,
                    format!("Allocated {} ({})", key.as_deref().unwrap_or("?"), session.as_deref().unwrap_or("")),
                )
            } else if ec == "client_timeout" {
                (
                    Some(LogEvent::Timeout),
                    "RETRY",
                    LogLevel::Warn,
                    format!("[{}] client timeout", key.as_deref().unwrap_or("?")),
                )
            } else {
                (
                    Some(LogEvent::Fail),
                    code.unwrap_or("RETRY"),
                    LogLevel::Warn,
                    format!(
                        "[{}] {ec}: {}",
                        key.as_deref().unwrap_or("?"),
                        v.get("summary").and_then(Value::as_str).unwrap_or("refused")
                    ),
                )
            }
        }
        "circuit_state" => {
            let state = v.get("state").and_then(Value::as_str).unwrap_or("closed");
            let ec = v.get("error_class").and_then(Value::as_str).unwrap_or("");
            (
                Some(LogEvent::Circuit),
                "CB",
                if state == "open" { LogLevel::Warn } else { LogLevel::Info },
                format!(
                    "[{}] circuit -> {state}{}",
                    key.as_deref().unwrap_or("?"),
                    if ec.is_empty() { String::new() } else { format!(" ({ec})") }
                ),
            )
        }
        "backoff" => (
            Some(LogEvent::Backoff),
            "WAIT",
            LogLevel::Muted,
            format!(
                "[{}] backing off {}s",
                key.as_deref().unwrap_or("?"),
                v.get("wait_s").and_then(Value::as_f64).unwrap_or(0.0).round()
            ),
        ),
        "blocked" => (
            Some(LogEvent::Blocked),
            "WAIT",
            LogLevel::Warn,
            format!(
                "[{}] waiting: a TPU {} is running",
                key.as_deref().unwrap_or("?"),
                v.get("hardware").and_then(Value::as_str).unwrap_or("?")
            ),
        ),
        "verify_ok" => (
            Some(LogEvent::VerifyOk),
            "OK",
            LogLevel::Ok,
            format!(
                "Verified {} ({:.1} GiB)",
                v.get("device_kind").and_then(Value::as_str).unwrap_or("chip"),
                v.get("memory_gib").and_then(Value::as_f64).unwrap_or(0.0)
            ),
        ),
        "verify_failed" => (
            Some(LogEvent::VerifyFailed),
            "WARN",
            LogLevel::Error,
            format!(
                "Hardware check failed: {}",
                v.get("reason").and_then(Value::as_str).unwrap_or("mismatch")
            ),
        ),
        "budget_blocked" => (
            Some(LogEvent::BudgetBlocked),
            "BUDGET",
            LogLevel::Error,
            v.get("reason").and_then(Value::as_str).unwrap_or("Budget cap reached").to_string(),
        ),
        "hunt_error" if v.get("error_class").and_then(Value::as_str) == Some("auth_expired") => (
            Some(LogEvent::AuthExpired),
            "AUTH",
            LogLevel::Error,
            format!(
                "Auth expired. Run: {}",
                v.get("remediation").and_then(Value::as_str).unwrap_or("colab auth login")
            ),
        ),
        "hunt_locked" => (
            Some(LogEvent::Lock),
            "OK",
            LogLevel::Ok,
            format!("Locked {} ({})", session.as_deref().unwrap_or("session"), key.as_deref().unwrap_or("?")),
        ),
        "hunt_exhausted" => (
            Some(LogEvent::Exhausted),
            "WARN",
            LogLevel::Warn,
            "No capacity this time".to_string(),
        ),
        "hunt_stopped" => (
            Some(LogEvent::Stopped),
            "SYS",
            LogLevel::Muted,
            "Hunt interrupted cleanly".to_string(),
        ),
        "usage" => (
            Some(LogEvent::Usage),
            "CU",
            LogLevel::Muted,
            format!(
                "CU balance: {:.1}",
                v.get("balance").and_then(Value::as_f64).unwrap_or(0.0)
            ),
        ),
        "strategy_plan" => {
            let rec = v
                .get("roi_metadata")
                .and_then(|m| m.get("recommended_target"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let msg = if rec.is_empty() {
                format!(
                    "Strategy plan ready ({})",
                    v.get("strategy").and_then(Value::as_str).unwrap_or("balanced")
                )
            } else {
                format!("Auto-Pilot ROI recommends {rec}")
            };
            (Some(LogEvent::StrategyPlan), "ROI", LogLevel::Info, msg)
        }
        _ => (
            None,
            "EVT",
            LogLevel::Muted,
            ev_type.to_string(),
        ),
    };

    Some(LogEntry {
        id: 0,
        ts,
        source,
        tag: tag.to_string(),
        level,
        text,
        event,
        key,
        cycle,
        max_cycles,
        session,
        from_event: true,
        structured: Some(v),
    })
}

/// Lines caused by this app's own polling, which would bury everything else: the engine's
/// access log, and `ssh` reporting each poll that arrives before the engine is listening.
fn is_poll_noise(line: &str, source: LogSource) -> bool {
    match source {
        LogSource::Serve => {
            line.contains("\"GET /metrics ") || line.contains("\"GET /health ")
        }
        LogSource::Tunnel => line.contains("open failed: connect failed"),
        _ => false,
    }
}

pub fn parse_log_line(raw: &str, source: LogSource) -> Option<LogEntry> {
    let cleaned = strip_ansi(raw);
    let mut line = cleaned.trim_end();
    if line.trim().is_empty() {
        return None;
    }
    if let Some(payload) = line.trim_start().strip_prefix(EVENT_PREFIX) {
        return parse_structured_event(payload.trim(), source);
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
        from_event: false,
        structured: None,
    };

    if source != LogSource::Hunt {
        if is_poll_noise(line, source) {
            return None;
        }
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
        .filter(|c| !matches!(c, '-' | '_' | ' '))
        .collect::<String>()
        .to_ascii_uppercase();
    match norm.as_str() {
        "V6E1" => Some("v6e1"),
        "V5E1" => Some("v5e1"),
        "H100" => Some("h100"),
        "G4" => Some("g4"),
        "A100" => Some("a100"),
        "L4" => Some("l4"),
        "T4" => Some("t4"),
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
    pub backend: String,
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
    pub spec_draft_depth: u32,
    pub prefix_hit_pct: f64,
    pub active_requests: u32,
    pub queued_requests: u32,
    pub total_requests: u64,
    pub total_generated_tokens: u64,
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
    // Some other program may be using the port; only accept something engine-shaped.
    if !["model_id", "decode_tok_s", "hbm_used_bytes"]
        .iter()
        .any(|k| v.get(*k).is_some())
    {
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

    // Rates arrive as 0..=1 fractions, but accept percentages too.
    let pct = |key: &str| {
        let raw = json_f64(&v, &[key]).unwrap_or(0.0).max(0.0);
        if raw <= 1.0001 {
            raw * 100.0
        } else {
            raw.min(100.0)
        }
    };
    let count = |key: &str| v.get(key).and_then(Value::as_u64).unwrap_or(0);

    Some(EngineMetrics {
        backend: "trill".into(),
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
        spec_accept_pct: pct("spec_accept_rate"),
        spec_draft_depth: count("spec_draft_depth") as u32,
        prefix_hit_pct: pct("prefix_cache_hit_rate"),
        active_requests: count("active_requests") as u32,
        queued_requests: count("queued_requests") as u32,
        total_requests: count("total_requests"),
        total_generated_tokens: count("total_generated_tokens"),
    })
}

/// Extract the primary served model ID from an OpenAI-compatible `/v1/models` payload.
pub fn parse_openai_model_id(json_text: &str) -> Option<String> {
    let v: Value = serde_json::from_str(json_text).ok()?;
    v.get("data")?
        .as_array()?
        .first()?
        .get("id")?
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VllmRateState {
    pub t: f64,
    pub gen_tokens: f64,
    pub prompt_tokens: f64,
}

/// Parse vLLM Prometheus `/metrics` output into the unified `EngineMetrics` shape.
pub fn parse_vllm_prometheus(
    prom_text: &str,
    fallback_model_id: &str,
    prev: Option<VllmRateState>,
    now: f64,
) -> Option<(EngineMetrics, VllmRateState)> {
    if !prom_text.contains("vllm:") {
        return None;
    }
    let mut model_id = String::new();
    let mut running = 0.0f64;
    let mut waiting = 0.0f64;
    let mut kv_cache_pct = 0.0f64;
    let mut gen_tokens = 0.0f64;
    let mut prompt_tokens = 0.0f64;
    let mut total_reqs = 0.0f64;
    let mut prefix_hits = 0.0f64;
    let mut prefix_queries = 0.0f64;

    for raw in prom_text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || !line.starts_with("vllm:") {
            continue;
        }
        let Some(val_str) = line.split_whitespace().last() else {
            continue;
        };
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        if model_id.is_empty() {
            if let Some(pos) = line.find("model_name=\"") {
                let rest = &line[pos + 12..];
                if let Some(end) = rest.find('"') {
                    model_id = rest[..end].to_string();
                }
            }
        }
        let metric_name = line.split(['{', ' ', '\t']).next().unwrap_or("");
        match metric_name {
            "vllm:num_requests_running" => running += val,
            "vllm:num_requests_waiting" => waiting += val,
            "vllm:gpu_cache_usage_perc" | "vllm:kv_cache_usage_perc" => {
                kv_cache_pct = kv_cache_pct.max(if val <= 1.0001 { val * 100.0 } else { val });
            }
            "vllm:generation_tokens_total" => gen_tokens += val,
            "vllm:prompt_tokens_total" => prompt_tokens += val,
            "vllm:request_success_total" => total_reqs += val,
            "vllm:gpu_prefix_cache_hits_total" | "vllm:prefix_cache_hits_total" => {
                prefix_hits += val;
            }
            "vllm:gpu_prefix_cache_queries_total" | "vllm:prefix_cache_queries_total" => {
                prefix_queries += val;
            }
            _ => {}
        }
    }

    if model_id.is_empty() {
        model_id = fallback_model_id.to_string();
    }
    let (decode_tok_s, prefill_tok_s) = match prev {
        Some(p) if now > p.t + 0.2 => {
            let dt = now - p.t;
            (
                ((gen_tokens - p.gen_tokens).max(0.0)) / dt,
                ((prompt_tokens - p.prompt_tokens).max(0.0)) / dt,
            )
        }
        _ => (0.0, 0.0),
    };
    let prefix_hit_pct = if prefix_queries > 0.0 {
        (prefix_hits / prefix_queries * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let next_state = VllmRateState {
        t: now,
        gen_tokens,
        prompt_tokens,
    };
    Some((
        EngineMetrics {
            backend: "vllm".into(),
            model_id,
            model_arch: "vllm".into(),
            paused: false,
            decode_tok_s,
            prefill_tok_s,
            hbm_used_gib: 0.0,
            hbm_limit_gib: 0.0,
            hbm_mbu_pct: kv_cache_pct.clamp(0.0, 100.0),
            spec_accept_pct: 0.0,
            spec_draft_depth: 0,
            prefix_hit_pct,
            active_requests: running.max(0.0).round() as u32,
            queued_requests: waiting.max(0.0).round() as u32,
            total_requests: total_reqs.max(0.0).round() as u64,
            total_generated_tokens: gen_tokens.max(0.0).round() as u64,
        },
        next_state,
    ))
}

/// Parse llama.cpp `llama-server --metrics` Prometheus output into `EngineMetrics`.
pub fn parse_llamacpp_prometheus(prom_text: &str, model_id: &str) -> Option<EngineMetrics> {
    if !prom_text.contains("llamacpp:") {
        return None;
    }
    let mut decode_tok_s = 0.0f64;
    let mut prefill_tok_s = 0.0f64;
    let mut gen_tokens = 0.0f64;
    let mut running = 0.0f64;
    let mut deferred = 0.0f64;
    let mut kv_pct = 0.0f64;

    for raw in prom_text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || !line.starts_with("llamacpp:") {
            continue;
        }
        let Some(val_str) = line.split_whitespace().last() else {
            continue;
        };
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let metric_name = line.split(['{', ' ', '\t']).next().unwrap_or("");
        match metric_name {
            "llamacpp:predicted_tokens_seconds" => decode_tok_s = val.max(0.0),
            "llamacpp:prompt_tokens_seconds" => prefill_tok_s = val.max(0.0),
            "llamacpp:tokens_predicted_total" => gen_tokens += val,
            "llamacpp:requests_processing" => running += val,
            "llamacpp:requests_deferred" => deferred += val,
            "llamacpp:kv_cache_usage_ratio" => {
                kv_pct = kv_pct.max(if val <= 1.0001 { val * 100.0 } else { val });
            }
            _ => {}
        }
    }

    Some(EngineMetrics {
        backend: "llamacpp".into(),
        model_id: model_id.to_string(),
        model_arch: "llamacpp".into(),
        paused: false,
        decode_tok_s,
        prefill_tok_s,
        hbm_used_gib: 0.0,
        hbm_limit_gib: 0.0,
        hbm_mbu_pct: kv_pct.clamp(0.0, 100.0),
        spec_accept_pct: 0.0,
        spec_draft_depth: 0,
        prefix_hit_pct: 0.0,
        active_requests: running.max(0.0).round() as u32,
        queued_requests: deferred.max(0.0).round() as u32,
        total_requests: 0,
        total_generated_tokens: gen_tokens.max(0.0).round() as u64,
    })
}
