//! Unit tests, plus end-to-end runs of the HTTP client and the hunt-to-serve pipeline
//! against local stand-ins. Nothing here contacts Colab.

use crate::app::{fuzzy_score, TrillApp, View};
use crate::chat::{build_request, parse_delta, Chat, ChatMessage, MsgStatus, Role};
use crate::config::*;
use crate::controller::{log_text, Controller, ServePhase, SharedState, Tools};
use crate::demo::Args;
use crate::hunt::{HuntPhase, HuntStatus, HuntTracker, Outcome};
use crate::net::{self, ChunkedDecoder, NetError, SseParser};
use crate::parsers::*;
use crate::process::*;
use crate::store::{hours_from_history, HuntRecord, Store};
use crate::views::activity::LogView;
use crate::views::markdown::{parse, spans, Block, Span};
use crate::views::serve::{connect_snippet, fit_warning, rollout_steps, Step};
use crate::widgets::{compact, nice_ceiling};
use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, Vec2};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Fresh directory under the system temp folder, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("trill-gui-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn hunt_line(s: &str) -> LogEntry {
    parse_log_line(s, LogSource::Hunt).unwrap()
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn wait_for(what: &str, limit_s: u64, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed().as_secs() < limit_s, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

// ----------------------------------------------------------------------
// Colab output
// ----------------------------------------------------------------------

#[test]
fn usage_with_colour_codes_and_commas() {
    let u = parse_usage("\x1b[32mCurrent balance: 1,594.40\x1b[0m\nUsage rate: 12.4 / hr\nActive assignments: 2\n");
    assert!(u.ok);
    assert_eq!(u.balance, Some(1594.40));
    assert_eq!(u.rate, Some(12.4));
    assert_eq!(u.assignments, Some(2));
    // The CLI's current wording.
    let u = parse_usage("Current balance: 594.4 compute units\nUsage rate: 0/hr\n");
    assert_eq!((u.balance, u.rate), (Some(594.4), Some(0.0)));
    assert!(!parse_usage("Error: authentication required").ok);
}

#[test]
fn runway_needs_a_burn_rate() {
    let mut st = SharedState::default();
    st.usage.balance = Some(100.0);
    st.usage.rate = Some(0.0);
    assert_eq!(st.runway_hours(), None);
    st.usage.rate = Some(12.5);
    assert_eq!(st.runway_hours(), Some(8.0));
}

const SESSIONS: &str = "\
[colab] Connecting...
[?] ep-orphan | Hardware: G4 | Shape: DEFAULT | Variant: GPU
[tpu-v6e1] ep-abc123 | Hardware: V6E1 | Shape: HIGH_RAM | Variant: TPU | Status: ACTIVE
[gpu-a100] ep-xyz | Hardware: A100 | Shape: HIGH_RAM | Variant: GPU
";

#[test]
fn sessions_named_and_orphaned() {
    let s = parse_sessions(SESSIONS);
    assert_eq!(s.len(), 3);
    assert!(s[0].orphan && s[0].hw_key == "g4");
    assert_eq!((s[1].name.as_str(), s[1].hw_label.as_str()), ("tpu-v6e1", "TPU v6e-1"));
    assert_eq!(s[2].hw_label, "GPU A100");
}

#[test]
fn active_session_prefers_the_picked_one_then_any_named_one() {
    let mut st = SharedState {
        sessions: parse_sessions(SESSIONS),
        ..SharedState::default()
    };
    assert_eq!(st.active_session().unwrap().name, "tpu-v6e1");
    st.selected_session = Some("gpu-a100".into());
    assert_eq!(st.active_session().unwrap().name, "gpu-a100");
    st.selected_session = Some("already-gone".into());
    assert_eq!(st.active_session().unwrap().name, "tpu-v6e1");
}

// ----------------------------------------------------------------------
// Log lines
// ----------------------------------------------------------------------

#[test]
fn hunt_lines_of_every_kind() {
    let c = hunt_line("[14:32:01] Cycle 14 / 120 trying v6e1...");
    assert_eq!((c.ts.as_str(), c.event), ("14:32:01", Some(LogEvent::Cycle)));
    assert_eq!((c.cycle, c.max_cycles), (Some(14), Some(120)));

    let f = hunt_line("[14:32:15] [v6e1] failed rc=1 HTTP 503 Service Unavailable");
    assert_eq!((f.tag.as_str(), f.level), ("503", LogLevel::Warn));
    assert_eq!((f.event, f.key.as_deref()), (Some(LogEvent::Fail), Some("v6e1")));
    assert_eq!(hunt_line("v6e1: failed rc=1 (502 bad gateway)").tag, "502");
    // The race hunter reports its own timeout as exit code 124.
    let t = hunt_line("[14:32:15]   [g4] failed rc=124 (280.1s): ");
    assert_eq!(t.event, Some(LogEvent::Timeout));

    assert_eq!(hunt_line("JAX_TPU_OK devices=1").event, Some(LogEvent::JaxOk));
    let l = hunt_line(r#"APEX_LOCKED {"winner_session":"gpu-g4","winner_key":"g4"}"#);
    assert_eq!((l.event, l.session.as_deref()), (Some(LogEvent::Lock), Some("gpu-g4")));
    assert_eq!(hunt_line("TPU_READY:tpu-v6e1").session.as_deref(), Some("tpu-v6e1"));
    assert_eq!(hunt_line("NO_V6E1_AFTER_120_CYCLES").event, Some(LogEvent::Exhausted));
    assert!(parse_log_line("   \x1b[0m  ", LogSource::Hunt).is_none());
}

#[test]
fn pipeline_lines_and_poll_noise() {
    let ok = parse_log_line("Uvicorn running on http://0.0.0.0:8000", LogSource::Serve).unwrap();
    assert_eq!((ok.tag.as_str(), ok.level), ("SERVE", LogLevel::Ok));
    let err = parse_log_line("Connection refused to remote host", LogSource::Tunnel).unwrap();
    assert_eq!((err.tag.as_str(), err.level), ("ERR", LogLevel::Error));

    let quiet = |s, src| parse_log_line(s, src).is_none();
    assert!(quiet(r#"INFO: 127.0.0.1:5 - "GET /metrics HTTP/1.1" 200 OK"#, LogSource::Serve));
    assert!(quiet(
        "channel 2: open failed: connect failed: Connection refused",
        LogSource::Tunnel
    ));
    assert!(!quiet(
        r#"INFO: 127.0.0.1:5 - "POST /v1/chat/completions HTTP/1.1" 200 OK"#,
        LogSource::Serve
    ));
}

#[test]
fn snippets_cut_on_character_boundaries() {
    // Used to slice at byte 120, which panics (and aborts) inside a multi-byte character.
    let s = last_line_snippet(&"é".repeat(400), "none");
    assert_eq!(s.chars().count(), 161);
    assert!(s.ends_with('…'));
    assert_eq!(last_line_snippet("first\nlast \n\n", "none"), "last");
    assert_eq!(last_line_snippet(" \n ", "none"), "none");
}

#[test]
fn log_filters_combine() {
    let mut st = SharedState::default();
    for (line, src) in [
        ("Cycle 1/9: trying", LogSource::Hunt),
        ("[v6e1] failed rc=1 HTTP 503", LogSource::Hunt),
        ("Traceback (most recent call last)", LogSource::Deploy),
    ] {
        st.push_log(parse_log_line(line, src).unwrap());
    }
    let count = |v: &LogView, q: &str| st.logs.iter().filter(|e| v.matches(e, q)).count();
    let mut v = LogView::default();
    assert_eq!(count(&v, ""), 3);
    v.problems = true;
    assert_eq!(count(&v, ""), 2);
    v.source = Some(LogSource::Hunt);
    assert_eq!(count(&v, ""), 1);
    assert_eq!(count(&v, "traceback"), 0);
    assert!(log_text(st.logs.iter()).lines().count() == 3);
}

#[test]
fn log_is_bounded_and_snapshots_do_not_see_later_lines() {
    let mut st = SharedState::default();
    st.push_log(LogEntry::system("A", LogLevel::Info, "first"));
    let before = st.clone();
    for i in 0..5000 {
        st.push_log(LogEntry::system("A", LogLevel::Info, i.to_string()));
    }
    assert_eq!(before.logs.len(), 1);
    assert_eq!(st.logs.len(), 4000);
    assert_eq!(st.logs.back().unwrap().text, "4999");
}

// ----------------------------------------------------------------------
// Hunt model
// ----------------------------------------------------------------------

#[test]
fn single_hunt_counts_down_and_locks() {
    let mut h = HuntTracker::start("v6e1", vec!["v6e1".into()], HuntSettings::default(), 990.0);
    h.observe(&hunt_line("[09:00:00] Cycle 14 / 120"), 1000.0);
    assert_eq!((h.phase(), h.current_cycle()), (HuntPhase::Requesting, 14));
    h.observe(&hunt_line("v6e1: HTTP 503 Service Unavailable"), 1000.0);
    assert_eq!(h.phase(), HuntPhase::Waiting);
    assert_eq!(h.remaining_wait_secs(1021.0), Some(24));
    assert_eq!(h.headline(1021.0), "Next try in 24s");
    assert!(h.subline(1021.0).starts_with("Cycle 14 of 120, last answer HTTP 503"));

    h.observe(&hunt_line("[09:01:00] Cycle 15 / 120"), 1050.0);
    h.observe(&hunt_line("SUCCESS! Allocated v6e1 as tpu-v6e1!"), 1060.0);
    assert_eq!(h.phase(), HuntPhase::Verifying);
    h.observe(&hunt_line("TPU_READY:tpu-v6e1"), 1070.0);
    h.finish(0, false, 1071.0);
    assert_eq!(h.status, HuntStatus::Locked);
    assert_eq!((h.count(Outcome::Refused), h.count(Outcome::Granted)), (1, 1));
    assert_eq!(h.elapsed(9999.0), 80.0, "the clock stops at the lock");

    let rec = h.to_record("Dec 24, 09:01".into());
    assert_eq!((rec.outcome.as_str(), rec.tries, rec.refused), ("locked", 2, 1));
    assert_eq!(rec.by_hour, vec![(9, 2, 1)]);
}

#[test]
fn backoff_mirrors_each_script() {
    let s = HuntSettings {
        wait: 40,
        ..HuntSettings::default()
    };
    let mut one = HuntTracker::start("v6e1", vec!["v6e1".into()], s, 0.0);
    one.observe(&hunt_line("v6e1: failed rc=1 client timeout"), 500.0);
    assert_eq!(one.remaining_wait_secs(500.0), Some(10));

    let mut race = HuntTracker::start("apex", vec!["v6e1".into(), "g4".into()], s, 0.0);
    race.observe(&hunt_line("[g4] failed rc=1 503"), 100.0);
    assert_eq!(race.remaining_wait_secs(100.0), Some(40));
    assert_eq!(race.lane("g4").unwrap().wait_secs, 51, "int(40 * 1.25) + 1");
    assert_eq!(race.lane("v6e1").unwrap().wait_secs, 40, "lanes are independent");
}

#[test]
fn racing_targets_do_not_overwrite_each_other() {
    let targets = vec!["v6e1".into(), "g4".into()];
    let mut h = HuntTracker::start("apex", targets, HuntSettings::default(), 0.0);
    h.observe(&hunt_line("  [v6e1] Cycle 1/120: colab new"), 10.0);
    h.observe(&hunt_line("  [v6e1] failed rc=1 (3s): 503"), 13.0);
    h.observe(&hunt_line("  [g4] Cycle 1/120: colab new"), 14.0);
    // v6e-1 keeps counting down while G4 is mid-request.
    assert_eq!(h.lane("v6e1").unwrap().remaining(20.0), Some(38));
    assert_eq!(h.phase(), HuntPhase::Requesting);
    assert!(h.subline(20.0).contains("GPU G4"));

    // Stopping drops the unanswered request instead of calling it a refusal.
    h.finish(1, true, 21.0);
    assert_eq!(h.status, HuntStatus::Stopped);
    assert_eq!((h.tries(), h.count(Outcome::Refused)), (1, 1));
}

fn event(json: &str) -> LogEntry {
    hunt_line(&format!("__TRILL_EVENT__:{{\"v\":1,\"ts\":\"12:00:00\",{json}}}"))
}

#[test]
fn another_tpu_in_the_way_is_said_aloud() {
    let mut h = HuntTracker::start("v6e1", vec!["v6e1".into()], HuntSettings::default(), 0.0);
    h.observe(&event(r#""type":"blocked","key":"v6e1","session":"my-v5","hardware":"V5E1""#), 1.0);
    assert_eq!(h.headline(2.0), "Another TPU is in the way");
    assert!(h.subline(2.0).contains("Stop the TPU V5E1 session"));
    assert!(h.lane("v6e1").unwrap().status(2.0).contains("V5E1"));
    h.observe(&event(r#""type":"attempt_start","key":"v6e1","cycle":1,"max_cycles":40"#), 3.0);
    assert_eq!(h.headline(4.0), "Asking Colab");

    let mut none = HuntTracker::start("v6e1", vec!["v6e1".into()], HuntSettings::default(), 0.0);
    none.observe(&event(r#""type":"blocked","key":"v6e1","hardware":"V5E1""#), 1.0);
    none.observe(&event(r#""type":"hunt_exhausted","tries":0,"max_cycles":2,"skipped":2"#), 2.0);
    none.finish(2, false, 3.0);
    assert!(none.subline(3.0).starts_with("No request was sent"));
}

#[test]
fn a_restarted_hunt_counts_down_to_its_first_try() {
    let mut h = HuntTracker::start("v6e1", vec!["v6e1".into()], HuntSettings::default(), 0.0);
    h.observe(&event(r#""type":"backoff","key":"v6e1","cycle":0,"wait_s":250.0,"reason":"pace""#), 1.0);
    assert_eq!(h.lane("v6e1").unwrap().status(1.0), "First try in 250s");
    assert!(h.subline(1.0).contains("every 5 minutes"));
}

#[test]
fn a_race_lasts_as_long_as_its_slowest_target() {
    let targets = vec!["v6e1".into(), "g4".into()];
    let mut h = HuntTracker::start("apex", targets, HuntSettings::default(), 0.0);
    for (key, cycles) in [("v6e1", 10), ("g4", 40)] {
        for c in 1..=cycles {
            h.observe(&event(&format!(r#""type":"attempt_start","key":"{key}","cycle":{c},"max_cycles":40"#)), 1.0);
        }
    }
    assert_eq!(h.current_cycle(), 10);
    assert_eq!(h.worst_case_left(3000.0), Some(9000.0));
}

#[test]
fn a_machine_that_comes_after_its_request_was_lost_is_a_grant() {
    let mut h = HuntTracker::start("v6e1", vec!["v6e1".into()], HuntSettings::default(), 0.0);
    h.observe(&event(r#""type":"attempt_start","key":"v6e1","cycle":1,"max_cycles":40"#), 1.0);
    h.observe(&event(r#""type":"attempt_result","key":"v6e1","cycle":1,"ok":false,"error_class":"client_timeout""#), 2.0);
    h.observe(&event(r#""type":"attempt_result","key":"v6e1","cycle":1,"ok":true,"session":"tpu-v6e1""#), 3.0);
    h.observe(&event(r#""type":"hunt_locked","winner_key":"v6e1","winner_session":"tpu-v6e1""#), 4.0);
    h.finish(0, false, 5.0);
    let r = h.to_record(String::new());
    assert_eq!((r.tries, r.timeouts, r.by_hour), (1, 0, vec![(12, 1, 1)]));
}

#[test]
fn a_request_that_google_never_looked_at_is_no_try() {
    let mut h = HuntTracker::start("v6e1", vec!["v6e1".into()], HuntSettings::default(), 0.0);
    let start = r#"__TRILL_EVENT__:{"v":1,"ts":"12:00:00","type":"attempt_start","key":"v6e1","cycle":1,"max_cycles":40}"#;
    for (ec, http) in [("rate_limited", "503"), ("already_holding", "412"), ("capacity_denied", "502")] {
        h.observe(&hunt_line(start), 1.0);
        let line = format!(
            r#"__TRILL_EVENT__:{{"v":1,"ts":"12:00:01","type":"attempt_result","key":"v6e1","cycle":1,"ok":false,"error_class":"{ec}","http_status":"{http}","summary":"x"}}"#
        );
        h.observe(&hunt_line(&line), 2.0);
        assert_eq!(h.lane("v6e1").unwrap().error_class.as_deref(), Some(ec));
    }
    h.finish(1, true, 3.0);
    assert_eq!((h.tries(), h.count(Outcome::Refused)), (1, 1), "only the one that was looked at");
}

#[test]
fn hunt_that_finds_an_existing_session_has_no_tries() {
    let mut h = HuntTracker::start("v6e1", vec!["v6e1".into()], HuntSettings::default(), 0.0);
    h.observe(&hunt_line("TPU_READY:tpu-v6e1"), 3.0);
    assert!(h.subline(3.0).contains("already running"));
    h.finish(0, false, 4.0);
    assert_eq!(h.to_record(String::new()).tries, 0);
}

#[test]
fn exhausted_and_failed_are_told_apart() {
    let start = || HuntTracker::start("v6e1", vec!["v6e1".into()], HuntSettings::default(), 0.0);
    let mut h = start();
    h.observe(&hunt_line("NO_V6E1_AFTER_120_CYCLES"), 5.0);
    h.finish(2, false, 5.0);
    assert_eq!(h.status, HuntStatus::Exhausted);
    let mut h = start();
    h.finish(3, false, 5.0);
    assert_eq!(h.status, HuntStatus::AuthExpired);
    let mut h = start();
    h.finish(4, false, 5.0);
    assert_eq!(h.status, HuntStatus::BudgetBlocked);
    let mut h = start();
    h.finish(5, false, 5.0);
    assert_eq!(h.status, HuntStatus::Failed);
    assert!(h.subline(5.0).contains("Exit code 5"));
}

// ----------------------------------------------------------------------
// Metrics
// ----------------------------------------------------------------------

#[test]
fn metrics_accept_bytes_fractions_and_reject_strangers() {
    let m = parse_metrics(
        r#"{"model_id":"m","model_arch":"muse_glimmer","hbm_used_bytes":17931488460,
            "hbm_limit_bytes":33554432000,"decode_tok_s":148.6,"spec_accept_rate":0.78,
            "prefix_cache_hit_rate":0.5,"active_requests":1,"queued_requests":2,
            "total_requests":9,"total_generated_tokens":1234}"#,
    )
    .unwrap();
    assert!((m.hbm_used_gib - 16.7).abs() < 0.05);
    assert!((m.hbm_limit_gib - 31.25).abs() < 0.05);
    assert_eq!((m.spec_accept_pct, m.prefix_hit_pct), (78.0, 50.0));
    assert_eq!((m.active_requests, m.queued_requests, m.total_requests), (1, 2, 9));
    // Another dev server on :8000 must not be mistaken for the engine.
    assert!(parse_metrics(r#"{"status":"ok"}"#).is_none());
    assert!(parse_metrics("not json").is_none());
    assert!(parse_metrics("[]").is_none());
}

// ----------------------------------------------------------------------
// Commands
// ----------------------------------------------------------------------

#[test]
fn hunt_commands_pick_the_right_script() {
    let dir = Path::new("C:/repo/scripts");
    let s = HuntSettings {
        strategy: HuntStrategy::Cheapest,
        max_units: 25,
        min_reserve_units: 10,
        verify_hw: false,
        ..HuntSettings::default()
    };
    let all: Vec<String> = ["v5e1", "a100", "v6e1", "g4", "h100", "l4", "t4"]
        .map(String::from)
        .to_vec();
    assert_eq!(
        order_targets(&all).unwrap(),
        ["v6e1", "h100", "g4", "a100", "l4", "v5e1", "t4"]
    );
    assert!(order_targets(&["b999".into()]).is_err());

    let build = |t: &[&str], race| {
        let t: Vec<String> = t.iter().map(|s| s.to_string()).collect();
        build_hunt_command("python.exe", dir, &t, race, s).unwrap()
    };
    let (cmd, mode, _) = build(&["v6e1"], false);
    assert_eq!(mode, "v6e1");
    assert!(cmd[2].ends_with("hunt_tpu_v6e1.py"));
    assert!(cmd.contains(&"--events".into()));
    assert!(cmd.contains(&"--no-ledger".into()), "GUI controller must be sole hunts.jsonl writer");
    assert!(cmd.contains(&"--strategy".into()) && cmd.contains(&"cheapest".into()));
    assert!(cmd.contains(&"--max-units".into()) && cmd.contains(&"25".into()));
    assert!(cmd.contains(&"--min-reserve-units".into()) && cmd.contains(&"10".into()));
    assert!(cmd.contains(&"--no-verify".into()));
    let (cmd, mode, _) = build(&["g4"], false);
    assert_eq!(mode, "apex");
    assert!(cmd[2].ends_with("hunt_apex.py") && cmd.contains(&"g4".into()));
    let (cmd, _, order) = build(&["g4", "v6e1", "h100"], true);
    assert_eq!(order, ["v6e1", "h100", "g4"]);
    assert!(cmd.contains(&"v6e1,h100,g4".into()));
}

#[test]
fn structured_jsonl_events_parse_and_deduplicate_legacy_lines() {
    let e_start = hunt_line(
        r#"__TRILL_EVENT__:{"v":1,"ts":"12:00:00","epoch":1735140000,"type":"attempt_start","key":"v6e1","cycle":1,"max_cycles":40}"#,
    );
    assert!(e_start.from_event);
    assert_eq!(e_start.event, Some(LogEvent::Cycle));
    assert_eq!((e_start.key.as_deref(), e_start.cycle), (Some("v6e1"), Some(1)));

    let e_fail = hunt_line(
        r#"__TRILL_EVENT__:{"v":1,"ts":"12:00:02","epoch":1735140002,"type":"attempt_result","key":"v6e1","cycle":1,"ok":false,"error_class":"quota_exhausted","summary":"quota exceeded"}"#,
    );
    let e_cb = hunt_line(
        r#"__TRILL_EVENT__:{"v":1,"ts":"12:00:02","epoch":1735140002,"type":"circuit_state","key":"v6e1","state":"open","error_class":"quota_exhausted"}"#,
    );
    let e_bo = hunt_line(
        r#"__TRILL_EVENT__:{"v":1,"ts":"12:00:02","epoch":1735140002,"type":"backoff","key":"v6e1","wait_s":300.0}"#,
    );
    let e_ver = hunt_line(
        r#"__TRILL_EVENT__:{"v":1,"ts":"12:05:05","epoch":1735140305,"type":"verify_ok","key":"v6e1","session":"tpu-v6e1","device_kind":"TPU v6 lite","memory_gib":31.25}"#,
    );
    let e_lock = hunt_line(
        r#"__TRILL_EVENT__:{"v":1,"ts":"12:05:06","epoch":1735140306,"type":"hunt_locked","winner_key":"v6e1","winner_session":"tpu-v6e1","stopped_losers":["g4"],"reconciled_orphans":[]}"#,
    );

    let mut h = HuntTracker::start("apex", vec!["v6e1".into()], HuntSettings::default(), 100.0);
    h.observe(&e_start, 100.0);
    // Duplicate human log line arriving after structured event must NOT double-count!
    h.observe(&hunt_line("[12:00:00]   [v6e1] Cycle 1/40: colab new --tpu v6e1"), 100.1);
    assert_eq!(h.tries(), 1);

    h.observe(&e_fail, 102.0);
    h.observe(&e_cb, 102.0);
    h.observe(&e_bo, 102.0);
    assert_eq!(h.lane("v6e1").unwrap().circuit_state, "open");
    assert_eq!(h.lane("v6e1").unwrap().remaining(102.0), Some(300));
    assert!(h.lane("v6e1").unwrap().status(102.0).contains("Circuit open"));

    h.observe(&e_ver, 405.0);
    assert_eq!(h.hw_verified, Some(true));
    h.observe(&e_lock, 406.0);
    h.finish(0, false, 406.0);
    assert_eq!(h.status, HuntStatus::Locked);
    assert_eq!(h.stopped_losers, ["g4"]);
    assert!(h.subline(406.0).contains("Hardware verified"));

    // Budget blocked & auth expired states
    let mut hb = HuntTracker::start("apex", vec!["h100".into()], HuntSettings::default(), 0.0);
    hb.observe(
        &hunt_line(
            r#"__TRILL_EVENT__:{"v":1,"ts":"12:00:00","type":"budget_blocked","reason":"balance below reserve"}"#,
        ),
        1.0,
    );
    assert_eq!(hb.status, HuntStatus::BudgetBlocked);

    let mut ha = HuntTracker::start("apex", vec!["v6e1".into()], HuntSettings::default(), 0.0);
    ha.observe(
        &hunt_line(
            r#"__TRILL_EVENT__:{"v":1,"ts":"12:00:00","type":"hunt_error","error_class":"auth_expired","remediation":"gcloud auth login"}"#,
        ),
        1.0,
    );
    assert_eq!(ha.status, HuntStatus::AuthExpired);
    assert_eq!(ha.remediation.as_deref(), Some("gcloud auth login"));
}

#[test]
fn bayesian_heatmap_and_best_windows_prefer_locked_hours() {
    use crate::store::{best_windows, heatmap_from_history};
    let rec = HuntRecord {
        when: "Dec 24, 02:00".into(),
        epoch: Some(1_735_000_000.0),
        weekday: Some(2),
        targets: vec!["v6e1".into()],
        outcome: "locked".into(),
        locked_key: Some("v6e1".into()),
        tries: 5,
        by_hour: vec![(2, 4, 4), (18, 10, 0)],
        by_target_hour: vec![("v6e1".into(), 2, 2, 4, 4), ("v6e1".into(), 2, 18, 10, 0)],
        ..HuntRecord::default()
    };
    let map = heatmap_from_history(&[rec.clone()], Some("v6e1"), 1_735_000_000.0);
    assert!(map[2][2] > map[2][18], "02:00 Wed ({}) must beat 18:00 Wed ({})", map[2][2], map[2][18]);
    let top = best_windows(&[rec], Some("v6e1"), 2);
    assert_eq!(top[0].0, 2);
}

#[test]
fn hunt_record_uses_real_local_weekday() {
    let mut h = HuntTracker::start("apex", vec!["v6e1".into()], HuntSettings::default(), 10.0);
    h.observe(&hunt_line("[14:00:00]   [v6e1] Cycle 1/10: colab new"), 10.0);
    h.observe(&hunt_line("[14:00:05]   [v6e1] >>> ALLOCATED"), 15.0);
    h.finish(0, false, 15.0);
    let rec = h.to_record("Dec 25, 14:00".into());
    let dow = local_weekday();
    assert!(dow <= 6);
    assert_eq!(rec.weekday, Some(dow));
    assert_eq!(rec.by_target_hour[0].1, dow);
}

#[test]
fn serve_tunnel_and_adopt_commands() {
    let dir = Path::new("C:/repo/scripts");
    let dep = build_deploy_command("py", dir, "tpu-v6e1");
    assert!(dep.contains(&"--skip-tests".into()) && dep.contains(&"--skip-bench".into()));
    let srv = build_serve_command("py", dir, "tpu-v6e1", preset_by_id("muse"), 8123);
    assert!(srv[2].ends_with("colab_serve.py") && srv.contains(&"8123".into()));
    let tun = build_tunnel_command("ssh", "colab.exe", "tpu-v6e1", 8123, true, None);
    assert!(tun.contains(&"ProxyCommand=colab ssh --proxy-mode -s tpu-v6e1".into()));
    assert!(tun.contains(&"8123:127.0.0.1:8123".into()));
    let adopt = build_adopt_command("py", dir, "g4", "gpu-g4");
    assert!(adopt.contains(&"--adopt-only".into()), "must never allocate");
}

// ----------------------------------------------------------------------
// Settings and history
// ----------------------------------------------------------------------

#[test]
fn settings_survive_a_round_trip() {
    let tmp = TempDir::new("settings");
    let store = Store::new(tmp.0.clone());
    assert_eq!(store.load_settings(), (AppSettings::default(), None));
    let mut s = AppSettings {
        race: true,
        targets: vec!["g4".into(), "v6e1".into()],
        auto_serve: true,
        serve_port: 9001,
        ..AppSettings::default()
    };
    s.chat.system = "Réponds en français ✨".into();
    store.save_settings(&s).unwrap();
    store.save_settings(&s).unwrap();
    assert_eq!(store.load_settings(), (s, None));
}

#[test]
fn damaged_settings_are_kept_aside() {
    let tmp = TempDir::new("damaged");
    let store = Store::new(tmp.0.clone());
    std::fs::write(tmp.0.join("settings.json"), "{ nope").unwrap();
    let (s, warning) = store.load_settings();
    assert_eq!(s, AppSettings::default());
    assert!(warning.unwrap().contains("settings.damaged.json"));
    assert_eq!(
        std::fs::read_to_string(tmp.0.join("settings.damaged.json")).unwrap(),
        "{ nope"
    );
}

#[test]
fn hand_edited_settings_are_repaired() {
    let s: AppSettings = serde_json::from_str(
        r#"{"targets":["nope","G4","g4","v6e1"],"race":false,"preset":"gone","serve_port":80,
            "zoom":99,"window":[1,1],"hunt":{"wait":300,"max_wait":10},"from_the_future":1}"#,
    )
    .unwrap();
    let s = s.sanitize();
    assert_eq!(s.targets, ["g4"], "unknown and duplicate targets go, one is left without race");
    assert_eq!((s.preset.as_str(), s.serve_port), ("muse", DEFAULT_SERVE_PORT));
    assert_eq!((s.zoom, s.window), (1.6, MIN_WINDOW_SIZE));
    assert_eq!(s.hunt.max_wait, 300, "the longest wait cannot undercut the first");
}

#[test]
fn history_is_newest_first_and_skips_bad_lines() {
    let tmp = TempDir::new("history");
    let store = Store::new(tmp.0.clone());
    let rec = |when: &str, hour, locks| HuntRecord {
        when: when.into(),
        by_hour: vec![(hour, 10, locks), (99, 5, 5)],
        ..HuntRecord::default()
    };
    store.append_history(&rec("old", 23, 0)).unwrap();
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(tmp.0.join("hunts.jsonl"))
        .unwrap();
    writeln!(f, "{{cut off mid-wri").unwrap();
    store.append_history(&rec("new", 23, 1)).unwrap();
    let h = store.load_history();
    assert_eq!(h.iter().map(|r| r.when.as_str()).collect::<Vec<_>>(), ["new", "old"]);
    assert_eq!(hours_from_history(&h)[23], (20, 1));
}

// ----------------------------------------------------------------------
// HTTP and SSE
// ----------------------------------------------------------------------

#[test]
fn chunked_decoding_survives_every_split() {
    let wire = "5\r\nhello\r\nB;ext=1\r\n, wörld ✨\r\n0\r\n\r\n";
    // "B" is 11 but the text above is longer in bytes, so build the frame properly.
    let text = ", wörld ✨";
    let wire = wire.replace("B;ext=1", &format!("{:X};ext=1", text.len()));
    for cut in 0..=wire.len() {
        let (a, b) = wire.as_bytes().split_at(cut);
        let (mut d, mut out) = (ChunkedDecoder::default(), Vec::new());
        d.feed(a, &mut out).unwrap();
        d.feed(b, &mut out).unwrap();
        assert!(d.done);
        assert_eq!(String::from_utf8(out).unwrap(), format!("hello{text}"));
    }
    assert!(ChunkedDecoder::default().feed(b"zz\r\n", &mut Vec::new()).is_err());
}

#[test]
fn sse_survives_every_split() {
    let wire = ": ping\r\nevent: x\r\ndata: {\"a\":\"né ✨\"}\r\n\r\ndata: one\ndata: two\n\n";
    for cut in 0..=wire.len() {
        let (a, b) = wire.as_bytes().split_at(cut);
        let mut p = SseParser::default();
        let mut ev = p.feed(a);
        ev.extend(p.feed(b));
        assert_eq!(ev, ["{\"a\":\"né ✨\"}", "one\ntwo"]);
    }
}

/// One-shot server: checks the request with `check`, then writes `parts` with pauses between.
fn serve_once(
    parts: Vec<String>,
    pause: Duration,
    check: impl Fn(&str) + Send + 'static,
) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        let mut req = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            let n = s.read(&mut buf).unwrap();
            req.extend_from_slice(&buf[..n]);
            let text = String::from_utf8_lossy(&req).into_owned();
            let Some((head, body)) = text.split_once("\r\n\r\n") else {
                continue;
            };
            let want = head
                .lines()
                .find_map(|l| l.strip_prefix("Content-Length: ")?.parse::<usize>().ok())
                .unwrap_or(0);
            if body.len() >= want {
                check(&text);
                break;
            }
        }
        for p in parts {
            if s.write_all(p.as_bytes()).is_err() {
                return;
            }
            std::thread::sleep(pause);
        }
    });
    port
}

fn sse_reply(events: &[&str]) -> Vec<String> {
    let mut parts = vec![
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
            .to_string(),
    ];
    for e in events {
        let frame = format!("data: {e}\n\n");
        parts.push(format!("{:x}\r\n{frame}\r\n", frame.len()));
    }
    parts
}

fn delta(content: &str) -> String {
    serde_json::json!({"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}]})
        .to_string()
}

fn run_chat(chat: &Chat, port: u16) -> ChatMessage {
    let cfg = ChatSettings {
        effort: "high".into(),
        ..ChatSettings::default()
    };
    chat.send("hi", &cfg, "qwen4", port);
    wait_for("the reply", 15, || !chat.lock().busy());
    let m = chat.lock().messages.last().unwrap().clone();
    m
}

#[test]
fn chat_streams_reasoning_then_content() {
    let think = r#"{"choices":[{"delta":{"reasoning_content":"hmm"},"finish_reason":null}]}"#;
    let end = r#"{"choices":[{"delta":{},"finish_reason":"length"}]}"#;
    let port = serve_once(
        sse_reply(&[think, &delta("Hé"), &delta("llo ✨"), end, "[DONE]"]),
        Duration::from_millis(15),
        |req| {
            assert!(req.starts_with("POST /v1/chat/completions HTTP/1.1"));
            assert!(req.contains(r#""reasoning_effort":"high""#));
            assert!(req.contains(r#""temperature":0.7"#));
        },
    );
    let m = run_chat(&Chat::new(egui::Context::default()), port);
    assert_eq!(m.status, MsgStatus::Done);
    assert_eq!((m.content.as_str(), m.reasoning.as_str()), ("Héllo ✨", "hmm"));
    assert!(m.stats.hit_limit && m.stats.first_token.is_some());
}

#[test]
fn chat_failures_say_what_happened() {
    let ctx = egui::Context::default;
    let body = r#"{"detail":"Engine is paused"}"#;
    let reply = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let port = serve_once(vec![reply], Duration::ZERO, |_| {});
    let m = run_chat(&Chat::new(ctx()), port);
    assert_eq!(m.status, MsgStatus::Error("HTTP 503: Engine is paused".into()));

    // The connection drops mid-reply: keep the text, report the cut.
    let port = serve_once(sse_reply(&[&delta("partial")]), Duration::ZERO, |_| {});
    let m = run_chat(&Chat::new(ctx()), port);
    assert_eq!(m.content, "partial");
    assert!(matches!(m.status, MsgStatus::Error(_)), "{:?}", m.status);

    let port = free_port();
    let m = run_chat(&Chat::new(ctx()), port);
    assert_eq!(m.status, MsgStatus::Error(format!("no engine is answering on :{port}")));
}

#[test]
fn stopping_a_reply_is_immediate_and_final() {
    let words: Vec<String> = (0..200).map(|i| delta(&format!("{i} "))).collect();
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let port = serve_once(sse_reply(&refs), Duration::from_millis(10), |_| {});
    let chat = Chat::new(egui::Context::default());
    chat.send("count", &ChatSettings::default(), "qwen4", port);
    wait_for("some text", 10, || {
        chat.lock().messages.last().is_some_and(|m| m.content.len() > 10)
    });
    chat.stop();
    let before = chat.lock().messages.last().unwrap().clone();
    assert_eq!(before.status, MsgStatus::Stopped);
    std::thread::sleep(Duration::from_millis(300));
    let after = chat.lock().messages.last().unwrap().clone();
    assert_eq!(after.content, before.content, "a cancelled worker must not keep writing");
}

#[test]
fn request_body_leaves_out_failures_and_unsupported_effort() {
    let msg = |role, content: &str, status| ChatMessage {
        role,
        content: content.into(),
        reasoning: String::new(),
        status,
        stats: Default::default(),
    };
    let history = [
        msg(Role::User, "lost", MsgStatus::Done),
        msg(Role::Assistant, "", MsgStatus::Error("HTTP 503".into())),
        msg(Role::User, "kept", MsgStatus::Done),
    ];
    let cfg = ChatSettings {
        system: " be brief ".into(),
        effort: "max".into(),
        ..ChatSettings::default()
    };
    let v = build_request(&history, &cfg, "qwen4");
    assert_eq!(
        v["messages"],
        serde_json::json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "kept"}
        ])
    );
    assert!(v.get("reasoning_effort").is_none(), "qwen4 answers 400 to `max`");
    assert_eq!(build_request(&history, &cfg, "mistral5")["reasoning_effort"], "max");
}

#[test]
fn deltas_with_errors_and_noise() {
    assert_eq!(parse_delta(r#"{"error":{"message":"boom"}}"#).unwrap().error.unwrap(), "boom");
    assert!(parse_delta(r#"{"choices":[],"progress":{}}"#).is_none());
    assert!(parse_delta("garbage").is_none());
}

#[test]
fn a_silent_server_times_out() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let started = Instant::now();
    let r = net::request("GET", "/metrics", port, None, Duration::from_millis(400));
    assert!(matches!(r, Err(NetError::Io(_))), "{r:?}");
    assert!(started.elapsed() < Duration::from_secs(3));
    assert!(net::port_in_use(port));
}

/// Run against the real server: start it with a mock engine, set `TRILL_TEST_PORT`, and
/// `cargo test real_server -- --ignored`.
#[test]
#[ignore = "needs a running trill server"]
fn real_server_round_trip() {
    let port: u16 = std::env::var("TRILL_TEST_PORT").unwrap().parse().unwrap();
    let t = Duration::from_secs(5);
    let m = net::request("GET", "/metrics", port, None, t).unwrap();
    let m = parse_metrics(&m.body).expect("engine metrics");
    assert!(!m.model_arch.is_empty() && m.hbm_limit_gib > 0.0);
    let chat = Chat::new(egui::Context::default());
    let reply = run_chat(&chat, port);
    assert_eq!(reply.status, MsgStatus::Done);
    assert!(!reply.content.is_empty() && reply.stats.engine_tok_s.is_some());
    for path in ["/pause", "/wake", "/v1/cache/clear"] {
        assert!(net::request("POST", path, port, Some("{}"), t).unwrap().ok(), "{path}");
        if path == "/pause" {
            chat.clear();
            let refused = run_chat(&chat, port);
            assert!(matches!(refused.status, MsgStatus::Error(_)), "{:?}", refused.status);
        }
    }
}

// ----------------------------------------------------------------------
// Processes
// ----------------------------------------------------------------------

fn python() -> String {
    let p = resolve_system_python();
    assert!(tool_found(&p), "tests need Python on PATH");
    p
}

#[test]
fn capture_reads_both_streams_and_gives_up_on_time() {
    let py = python();
    let run = |code: &str, limit| {
        run_capture(&[py.clone(), "-c".into(), code.into()], Duration::from_millis(limit))
    };
    let ok = run("import sys; print('out'); print('err', file=sys.stderr)", 20_000).unwrap();
    assert!(ok.success && ok.text.contains("out") && ok.text.contains("err"));
    let started = Instant::now();
    let e = run("import time; time.sleep(60)", 700).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::TimedOut);
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[cfg(windows)]
fn process_alive(pid: u32) -> bool {
    let filter = format!("PID eq {pid}");
    let argv = ["tasklist", "/NH", "/FI", &filter].map(String::from);
    let out = run_capture(&argv, Duration::from_secs(20)).unwrap();
    out.text.split_whitespace().any(|w| w == pid.to_string())
}

/// Child half of `children_die_with_a_crashed_app`: start a sleeper, then crash.
#[cfg(windows)]
#[test]
#[ignore = "run by children_die_with_a_crashed_app"]
fn crash_helper() {
    let code = "import time; time.sleep(120)";
    let child = spawn_managed(&[python(), "-c".into(), code.into()], Path::new(".")).unwrap();
    println!("CHILD_PID={}", child.id());
    std::io::stdout().flush().unwrap();
    std::process::abort();
}

#[cfg(windows)]
#[test]
fn children_die_with_a_crashed_app() {
    let exe = std::env::current_exe().unwrap().display().to_string();
    let argv = [&exe, "tests::crash_helper", "--exact", "--ignored", "--nocapture"].map(String::from);
    let out = run_capture(&argv, Duration::from_secs(40)).unwrap();
    assert!(!out.success, "the helper is meant to crash");
    let pid: u32 = out
        .text
        .split("CHILD_PID=")
        .nth(1)
        .and_then(|t| t.split_whitespace().next())
        .and_then(|t| t.parse().ok())
        .expect("helper printed its child");
    wait_for("the orphan to be ended", 15, || !process_alive(pid));
}

// ----------------------------------------------------------------------
// The whole pipeline, with stand-ins for every Colab tool
// ----------------------------------------------------------------------

const FAKE_HUNTER: &str = r#"
import time
print("[10:00:00] Cycle 1/120: trying --tpu v6e1 (session=tpu-v6e1)...", flush=True)
print("[10:00:01]   v6e1: HTTP 503 Service Unavailable", flush=True)
time.sleep(0.3)
print("[10:00:02] Cycle 2/120: trying --tpu v6e1 (session=tpu-v6e1)...", flush=True)
print("[10:00:03] SUCCESS! Allocated v6e1 as tpu-v6e1!", flush=True)
print("TPU_READY:tpu-v6e1", flush=True)
"#;

const FAKE_ENGINE: &str = r#"
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"model_id": "fake", "model_arch": "qwen4", "decode_tok_s": 42.0}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass
print("Uvicorn running", flush=True)
HTTPServer(("127.0.0.1", port), H).serve_forever()
"#;

fn fake_tools(dir: &Path, hunter: &str, deploy: &str) -> Tools {
    let scripts = dir.join("scripts");
    std::fs::create_dir_all(&scripts).unwrap();
    std::fs::write(scripts.join("hunt_tpu_v6e1.py"), hunter).unwrap();
    std::fs::write(scripts.join("colab_deploy.py"), deploy).unwrap();
    std::fs::write(scripts.join("colab_serve.py"), FAKE_ENGINE).unwrap();
    let py = python();
    let colab = dir.join("colab.cmd");
    std::fs::write(
        &colab,
        "@if \"%1\"==\"usage\" (echo Current balance: 50 compute units& echo Usage rate: 10/hr) \
         else (echo [tpu-v6e1] ep-1 ^| Hardware: V6E1 ^| Shape: HIGH_RAM ^| Variant: TPU)\r\n",
    )
    .unwrap();
    let ssh = dir.join("ssh.cmd");
    std::fs::write(&ssh, format!("@\"{py}\" -c \"import time; time.sleep(120)\"\r\n")).unwrap();
    Tools {
        root: dir.to_path_buf(),
        scripts,
        python: py,
        colab: colab.display().to_string(),
        ssh: ssh.display().to_string(),
    }
}

fn pipeline(tag: &str, hunter: &str, deploy: &str, auto: bool) -> (TempDir, Arc<Controller>, u16) {
    let tmp = TempDir::new(tag);
    let port = free_port();
    let mut settings = AppSettings {
        auto_serve: auto,
        serve_port: port,
        ..AppSettings::default()
    };
    settings.hunt.beep_on_lock = false;
    let ctrl = Controller::with_tools(
        egui::Context::default(),
        Store::new(tmp.0.join("data")),
        settings,
        false,
        fake_tools(&tmp.0, hunter, deploy),
    );
    (tmp, ctrl, port)
}

#[cfg(windows)]
#[test]
fn hunt_locks_then_deploys_serves_and_stops_cleanly() {
    let (_tmp, c, port) = pipeline("pipeline", FAKE_HUNTER, "print('Extracted')", true);
    c.start_hunt(vec!["v6e1".into()], false, true);
    c.start_hunt(vec!["v6e1".into()], false, true); // A double click must not start a second one.
    wait_for("the lock", 30, || c.snapshot().hunt.status == HuntStatus::Locked);
    wait_for("the engine", 40, || {
        let s = c.snapshot();
        s.live && s.serve.phase == ServePhase::Serving
    });
    let s = c.snapshot();
    assert_eq!(rollout_steps(&s), [Step::Done; 4]);
    assert_eq!(s.hunt.tries(), 2);
    assert_eq!(s.usage.balance, Some(50.0));
    assert_eq!(s.metrics.as_ref().unwrap().decode_tok_s, 42.0);
    assert!(!s.samples.is_empty());
    assert_eq!(c.store.load_history().len(), 1);
    assert!(s.logs.iter().filter(|e| e.text.contains("Cycle 1/120")).count() == 1);

    c.stop_serve();
    wait_for("the engine to stop", 20, || !net::port_in_use(port));
    wait_for("the app to notice", 10, || !c.snapshot().live);
    assert_eq!(c.snapshot().serve.phase, ServePhase::Idle, "a requested stop is not a failure");
    c.shutdown();
}

#[cfg(windows)]
#[test]
fn stopping_a_hunt_and_a_failing_deploy() {
    let forever = "import time\nprint('[10:00:00] Cycle 1/120: trying', flush=True)\ntime.sleep(120)";
    let (_tmp, c, _) = pipeline("stop", forever, "import sys; print('no disk'); sys.exit(7)", false);
    c.start_hunt(vec!["v6e1".into()], false, true);
    wait_for("the first try", 20, || c.snapshot().hunt.current_cycle() == 1);
    c.stop_hunt();
    wait_for("the hunt to stop", 20, || !c.snapshot().hunt_running);
    assert_eq!(c.snapshot().hunt.status, HuntStatus::Stopped);

    c.start_serve("tpu-v6e1".into(), "muse".into(), false);
    wait_for("the failure", 20, || c.snapshot().serve.phase == ServePhase::Failed);
    let s = c.snapshot();
    assert_eq!(s.serve.error.as_deref(), Some("Deploy failed with exit code 7"));
    assert_eq!(rollout_steps(&s)[0], Step::Failed);
    c.shutdown();
}

#[test]
fn serving_refuses_a_port_someone_else_holds() {
    let holder = TcpListener::bind("127.0.0.1:0").unwrap();
    let tmp = TempDir::new("port");
    let c = Controller::with_tools(
        egui::Context::default(),
        Store::new(tmp.0.join("data")),
        AppSettings {
            serve_port: holder.local_addr().unwrap().port(),
            ..AppSettings::default()
        },
        false,
        fake_tools(&tmp.0, "", ""),
    );
    c.start_serve("tpu-v6e1".into(), "muse".into(), false);
    let s = c.snapshot();
    assert_eq!(s.serve.phase, ServePhase::Idle);
    assert!(s.toasts.iter().any(|t| t.text.contains("taken by another program")));
    c.shutdown();
}

// ----------------------------------------------------------------------
// View helpers
// ----------------------------------------------------------------------

#[test]
fn markdown_blocks() {
    let src = "# Title\ntext\nmore\n\n- one\n  - two\n1. three\n---\n```rust\nlet x = \"**no**\";\n";
    assert_eq!(
        parse(src),
        [
            Block::Heading("Title".into()),
            Block::Text("text\nmore".into()),
            Block::Item(0, "•".into(), "one".into()),
            Block::Item(1, "•".into(), "two".into()),
            Block::Item(0, "1.".into(), "three".into()),
            Block::Rule,
            // Still open, as it is while streaming.
            Block::Code("rust".into(), "let x = \"**no**\";".into()),
        ]
    );
    assert!(parse("").is_empty());
}

#[test]
fn markdown_spans_keep_every_character() {
    assert_eq!(
        spans("a **b** `c*` é"),
        [(Span::Plain, "a "), (Span::Bold, "b"), (Span::Plain, " "), (Span::Code, "c*"), (Span::Plain, " é")]
    );
    for s in ["half **open", "`", "****", "2 ** 3 ** é✨", ""] {
        let joined: String = spans(s).iter().map(|x| x.1).collect();
        assert!(s.starts_with(&joined) || joined.len() <= s.len());
    }
    assert_eq!(spans("half **open é"), [(Span::Plain, "half **open é")]);
}

#[test]
fn fuzzy_search_ranks_words_over_scattered_letters() {
    assert!(fuzzy_score("xyz", "Start hunt").is_none());
    assert!(fuzzy_score("", "Anything").is_some());
    let s = |q, t| fuzzy_score(q, t).unwrap();
    assert!(s("serve", "Go to Serve") > s("serve", "Refresh every session in view"));
    assert!(s("dq", "Deploy and serve Qwen4") > 0);
}

#[test]
fn axis_and_number_formats() {
    assert_eq!([0.0, 0.7, 31.25, 271.0, 7300.0].map(nice_ceiling), [1.0, 0.8, 40.0, 300.0, 8000.0]);
    assert_eq!(nice_ceiling(f32::NAN), 1.0);
    assert_eq!(compact(1284.0, 0), "1,284");
    assert_eq!(compact(12_900.0, 0), "12.9K");
    assert_eq!(compact(1.5, 0), "1.5");
    assert_eq!(
        [5.0, 65.0, 2460.0, 11_220.0, 190_800.0].map(human_duration),
        ["5s", "1m 05s", "41m", "3h 07m", "2d 5h"]
    );
}

#[test]
fn model_fit_and_snippets() {
    assert!(fit_warning(preset_by_id("mistral5"), "v6e1").is_none());
    assert!(fit_warning(preset_by_id("muse"), "v5e1").unwrap().contains("16.7"));
    assert!(fit_warning(preset_by_id("muse"), "unknown").is_none());
    for tab in 0..4 {
        assert!(connect_snippet(tab, "http://127.0.0.1:8000", "m").contains("http://127.0.0.1:8000"));
    }
    let json = format!("{{{}}}", connect_snippet(2, "http://h", "org/m"));
    let v: serde_json::Value = serde_json::from_str(&json).expect("valid OpenCode JSON");
    assert_eq!(v["provider"]["trill"]["options"]["baseURL"], "http://h/v1");
}

// ----------------------------------------------------------------------
// The interface, driven without a window
// ----------------------------------------------------------------------

struct Ui {
    ctx: egui::Context,
    app: TrillApp,
    size: [f32; 2],
    time: f64,
}

impl Ui {
    fn open(scene: &str, view: &str, size: [f32; 2]) -> Self {
        let ctx = egui::Context::default();
        let args = Args::scene(scene, view, size);
        let settings = args.settings();
        let store = Store::new(std::env::temp_dir().join("trill-gui-never-written"));
        let ctrl = Controller::new(ctx.clone(), store, settings.clone(), true);
        let mut app = TrillApp::new(&ctx, ctrl, settings, None);
        args.fill(&mut app);
        let mut ui = Self {
            ctx,
            app,
            size,
            time: 0.0,
        };
        ui.step(vec![]);
        ui.step(vec![]);
        ui
    }

    fn step(&mut self, events: Vec<Event>) -> egui::FullOutput {
        self.time += 0.1;
        let modifiers = events
            .iter()
            .find_map(|e| match e {
                Event::Key { modifiers, .. } => Some(*modifiers),
                _ => None,
            })
            .unwrap_or_default();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::from(self.size))),
            time: Some(self.time),
            focused: true,
            modifiers,
            events,
            ..Default::default()
        };
        let app = &mut self.app;
        self.ctx.run(input, |ctx| app.frame(ctx))
    }

    fn key(&mut self, key: Key, modifiers: Modifiers) {
        for pressed in [true, false] {
            self.step(vec![Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            }]);
        }
    }

    fn typed(&mut self, text: &str) {
        self.step(vec![Event::Text(text.into())]);
    }

    /// Where a painted label starts with `text`.
    fn find(&mut self, text: &str) -> Option<Pos2> {
        let out = self.step(vec![]);
        out.shapes.iter().find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text().starts_with(text) => {
                Some(t.pos + t.galley.size() / 2.0)
            }
            _ => None,
        })
    }

    fn click(&mut self, text: &str) {
        let pos = self.find(text).unwrap_or_else(|| panic!("no label {text:?} on screen"));
        self.step(vec![Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            self.step(vec![Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
    }
}

/// The release build aborts on panic, so every screen has to survive every state at the
/// smallest, default and a large window size.
fn render_everywhere(scenes: &[&str]) {
    for scene in scenes {
        for view in View::ALL {
            for size in [MIN_WINDOW_SIZE, WINDOW_SIZE, [2560.0, 1400.0]] {
                let mut ui = Ui::open(scene, &view.id(), size);
                let out = ui.step(vec![Event::PointerMoved(Pos2::new(size[0] * 0.6, size[1] * 0.6))]);
                assert!(!out.shapes.is_empty(), "{scene}/{view:?} drew nothing");
                ui.app.open_palette_for_capture();
                ui.step(vec![]);
            }
        }
    }
}

#[test]
fn renders_hunt_states() {
    render_everywhere(&["empty", "first-run", "idle", "external", "hunting"]);
}

#[test]
fn renders_race_and_lock_states() {
    render_everywhere(&["race", "locked", "offline"]);
}

#[test]
fn renders_serving_states() {
    render_everywhere(&["deploying", "failed"]);
}

#[test]
fn renders_live_states() {
    render_everywhere(&["live", "idle-billing"]);
}

#[test]
fn palette_runs_the_typed_command() {
    let mut ui = Ui::open("idle", "hunt", WINDOW_SIZE);
    ui.key(Key::K, Modifiers::COMMAND);
    ui.typed("telem");
    ui.key(Key::Enter, Modifiers::NONE);
    assert_eq!(ui.app.view, View::Telemetry);
    // Blocked commands explain themselves instead of doing nothing.
    ui.key(Key::K, Modifiers::COMMAND);
    ui.typed("stop serving");
    ui.key(Key::Enter, Modifiers::NONE);
    let toasts = ui.app.ctrl.snapshot().toasts;
    assert_eq!(toasts.last().unwrap().text, "Stop serving: Not serving");
    ui.key(Key::Escape, Modifiers::NONE);
    ui.key(Key::Num6, Modifiers::COMMAND);
    assert_eq!(ui.app.view, View::Activity);
    ui.key(Key::Num2, Modifiers::COMMAND);
    assert_eq!(ui.app.view, View::Hub);
}

#[test]
fn clicks_switch_views_and_targets() {
    let mut ui = Ui::open("idle", "hunt", WINDOW_SIZE);
    ui.click("GPU G4");
    assert_eq!(ui.app.s.targets, ["g4"], "one target replaces the other");
    ui.click("Race several");
    ui.click("TPU v5e-1");
    assert_eq!(ui.app.s.targets, ["g4", "v5e1"]);
    ui.click("GPU G4");
    ui.click("TPU v5e-1");
    assert_eq!(ui.app.s.targets, ["v5e1"], "the last target cannot be removed");
    ui.click("Playground");
    assert_eq!(ui.app.view, View::Playground);
}

#[test]
fn stopping_a_session_takes_two_clicks() {
    let mut ui = Ui::open("deploying", "serve", WINDOW_SIZE);
    assert!(ui.find("Stop it").is_none());
    ui.app.confirm_stop = Some("tpu-v6e1".into());
    assert!(ui.find("Everything on the machine is lost").is_some());
    ui.click("Keep");
    assert_eq!(ui.app.confirm_stop, None);
}

#[test]
fn composer_sends_on_enter_and_breaks_lines_on_shift_enter() {
    let port = serve_once(sse_reply(&[&delta("ok"), "[DONE]"]), Duration::ZERO, |req| {
        assert!(req.contains(r#""content":"line one\nline two""#), "{req}");
    });
    let mut ui = Ui::open("live", "playground", WINDOW_SIZE);
    ui.app.ctrl.chat.clear();
    ui.app.s.serve_port = port;
    ui.app.focus_composer = true;
    ui.step(vec![]);
    ui.typed("line one");
    ui.key(Key::Enter, Modifiers::SHIFT);
    ui.typed("line two");
    assert_eq!(ui.app.chat_input, "line one\nline two");
    ui.key(Key::Enter, Modifiers::NONE);
    assert_eq!(ui.app.chat_input, "");
    wait_for("the reply", 10, || !ui.app.ctrl.chat.lock().busy());
    let last = ui.app.ctrl.chat.lock().messages.last().unwrap().clone();
    assert_eq!((last.content.as_str(), last.status), ("ok", MsgStatus::Done));
}

#[test]
fn dual_backend_catalog_fit_and_commands() {
    use crate::catalog::{assess_fit, builtin_models, find_model, FitStatus, ModelBackend};
    use crate::process::build_hub_serve_command;
    use std::path::Path;

    let cat = builtin_models();
    let muse = find_model(&cat, "muse").expect("muse builtin");
    let qwen_awq = find_model(&cat, "qwen36-35b-a3b-awq").expect("qwen3.6 awq builtin");
    let nemotron_nvfp4 = find_model(&cat, "nemotron-3-super-120b-nvfp4").expect("nemotron nvfp4 builtin");
    let qwen35_awq = find_model(&cat, "qwen35-9b-awq").expect("qwen3.5 awq builtin");

    // Muse (Trill) fits both TPU v6e-1 and GPU A100, too large on v5e-1.
    let f_v6e = assess_fit(muse, "v6e1");
    assert_eq!((f_v6e.status, f_v6e.backend), (FitStatus::Ready, Some(ModelBackend::Trill)));
    let f_a100 = assess_fit(muse, "a100");
    assert_eq!((f_a100.status, f_a100.backend), (FitStatus::Ready, Some(ModelBackend::Trill)));
    assert_eq!(assess_fit(muse, "v5e1").status, FitStatus::TooLarge);

    // vLLM GPU models are blocked on TPU, runnable on A100/G4/H100; NVFP4 requires Blackwell G4.
    assert_eq!(assess_fit(qwen_awq, "v6e1").status, FitStatus::Unsupported);
    let f_awq_a100 = assess_fit(qwen_awq, "a100");
    assert_eq!((f_awq_a100.status, f_awq_a100.backend), (FitStatus::Ready, Some(ModelBackend::Vllm)));
    assert_eq!(assess_fit(nemotron_nvfp4, "h100").status, FitStatus::Unsupported);
    assert_eq!(assess_fit(nemotron_nvfp4, "g4").status, FitStatus::Ready);

    // Command builder emits silicon-aware vLLM flags (FP16 on T4, FP8 KV on H100/G4/L4).
    let cmd_t4 = build_hub_serve_command(
        "py",
        Path::new("/s"),
        "gpu-t4",
        "t4",
        qwen35_awq,
        ModelBackend::Vllm,
        65_536,
        8000,
    );
    assert!(cmd_t4.contains(&"--dtype".into()) && cmd_t4.contains(&"half".into()));
    let cmd_h100 = build_hub_serve_command(
        "py",
        Path::new("/s"),
        "gpu-h100",
        "h100",
        qwen_awq,
        ModelBackend::Vllm,
        131_072,
        8000,
    );
    assert!(cmd_h100.contains(&"--kv-cache-dtype".into()) && cmd_h100.contains(&"fp8".into()));
    assert!(cmd_h100.contains(&"awq_marlin".into()));
}

#[test]
fn vllm_prometheus_and_openai_models_parsing() {
    use crate::parsers::{parse_openai_model_id, parse_vllm_prometheus, VllmRateState};

    let models_json = r#"{"object":"list","data":[{"id":"Qwen/Qwen3-32B-AWQ"}]}"#;
    assert_eq!(
        parse_openai_model_id(models_json).as_deref(),
        Some("Qwen/Qwen3-32B-AWQ")
    );

    let prom = r#"
# HELP vllm:num_requests_running Number of requests currently running on GPU.
vllm:num_requests_running{model_name="Qwen/Qwen3-32B-AWQ"} 2.0
vllm:num_requests_waiting{model_name="Qwen/Qwen3-32B-AWQ"} 1.0
vllm:gpu_cache_usage_perc{model_name="Qwen/Qwen3-32B-AWQ"} 0.42
vllm:generation_tokens_total{model_name="Qwen/Qwen3-32B-AWQ"} 300.0
vllm:prompt_tokens_total{model_name="Qwen/Qwen3-32B-AWQ"} 1200.0
vllm:request_success_total{model_name="Qwen/Qwen3-32B-AWQ",finished_reason="stop"} 5.0
"#;
    let prev = VllmRateState {
        t: 100.0,
        gen_tokens: 100.0,
        prompt_tokens: 400.0,
    };
    let (m, next) = parse_vllm_prometheus(prom, "", Some(prev), 102.0).expect("parsed vllm prom");
    assert_eq!(m.backend, "vllm");
    assert_eq!(m.model_id, "Qwen/Qwen3-32B-AWQ");
    assert_eq!((m.active_requests, m.queued_requests, m.total_requests), (2, 1, 5));
    assert!((m.decode_tok_s - 100.0).abs() < 1e-6);
    assert!((m.prefill_tok_s - 400.0).abs() < 1e-6);
    assert!((m.hbm_mbu_pct - 42.0).abs() < 1e-6);
    assert_eq!(next.gen_tokens, 300.0);
}

#[test]
fn llamacpp_muse_q6_fit_and_prometheus_parsing() {
    use crate::catalog::{assess_fit, builtin_models, find_model, FitStatus, ModelBackend};
    use crate::parsers::parse_llamacpp_prometheus;
    use crate::process::build_hub_serve_command;
    use std::path::Path;

    let cat = builtin_models();
    let muse_q6 = find_model(&cat, "muse-q6-uncensored").expect("muse-q6-uncensored builtin");
    let fit_a100 = assess_fit(muse_q6, "a100");
    assert_eq!((fit_a100.status, fit_a100.backend), (FitStatus::Ready, Some(ModelBackend::LlamaCpp)));
    assert_eq!(assess_fit(muse_q6, "v6e1").status, FitStatus::Unsupported);
    assert_eq!(assess_fit(muse_q6, "l4").status, FitStatus::TooLarge);

    let cmd = build_hub_serve_command(
        "py",
        Path::new("/s"),
        "gpu-a100",
        "a100",
        muse_q6,
        ModelBackend::LlamaCpp,
        524_288,
        8000,
    );
    assert!(cmd.contains(&"llamacpp".into()));
    assert!(cmd.contains(&"draft-dflash2".into()));
    assert!(cmd.contains(&"524288".into()));

    let prom = r#"
llamacpp:predicted_tokens_seconds 84.5
llamacpp:prompt_tokens_seconds 1420.0
llamacpp:tokens_predicted_total 512
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0.18
"#;
    let m = parse_llamacpp_prometheus(prom, "Muse-Glimmer-1.5-30B-UD-Q6_K_XL").expect("llamacpp prom");
    assert_eq!(m.backend, "llamacpp");
    assert!((m.decode_tok_s - 84.5).abs() < 1e-6);
    assert!((m.hbm_mbu_pct - 18.0).abs() < 1e-6);
    assert_eq!(m.total_generated_tokens, 512);
}

#[test]
fn best_gguf_variant_adapts_to_hardware_or_honors_explicit_link() {
    use crate::catalog::{GgufVariant, HfSearchItem, ModelBackend};

    let mut item = HfSearchItem {
        repo: "unsloth/Muse-Glimmer-1.5-30B-GGUF".into(),
        model: "unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0".into(),
        backends: vec![ModelBackend::LlamaCpp],
        variants: vec![
            GgufVariant { quant: "BF16".into(), hbm_gib: 54.0, file: "a.gguf".into() },
            GgufVariant { quant: "UD-Q6_K_XL".into(), hbm_gib: 25.4, file: "b.gguf".into() },
            GgufVariant { quant: "UD-Q4_K_XL".into(), hbm_gib: 15.2, file: "c.gguf".into() },
        ],
        explicit_quant: false,
        ..HfSearchItem::default()
    };
    assert_eq!(item.best_variant_for_hardware("g4"), 0, "BF16 fits G4 96G");
    assert_eq!(item.best_variant_for_hardware("a100"), 1, "UD-Q6_K_XL fits A100 40G");
    assert_eq!(item.best_variant_for_hardware("l4"), 2, "UD-Q4_K_XL fits L4 24G");

    item.explicit_quant = true;
    assert_eq!(item.best_variant_for_hardware("l4"), 0, "explicit file URL stays on chosen quant");
}

#[test]
fn uncensored_models_cover_every_gpu_and_adapt_cpu_moe() {
    use crate::catalog::{assess_fit, builtin_models, find_model, FitStatus, ModelBackend};
    use crate::process::build_hub_serve_command;
    use std::path::Path;

    let cat = builtin_models();
    let nc_nvfp4 = find_model(&cat, "nemochonk-nvfp4-uncensored").expect("nvfp4 uncensored");
    let nc_mxfp4 = find_model(&cat, "nemochonk-mxfp4-uncensored").expect("mxfp4 uncensored");
    let nc_iq3 = find_model(&cat, "nemochonk-gsq-rco-iq3-uncensored").expect("iq3 uncensored");
    let muse_q8 = find_model(&cat, "muse-q8-uncensored").expect("muse q8 uncensored");
    let muse_iq4 = find_model(&cat, "muse-iq4-uncensored").expect("muse iq4 uncensored");
    let muse_t4_rco = find_model(&cat, "muse-iq3-rco-uncensored").expect("muse t4 rco");
    let muse_t4_vis = find_model(&cat, "muse-iq2-gsq-rco-uncensored").expect("muse t4 vision");
    let qwen4_q8 = find_model(&cat, "qwen4-q8-uncensored").expect("qwen4 q8 uncensored");
    let qwen4_iq4 = find_model(&cat, "qwen4-iq4-uncensored").expect("qwen4 iq4 uncensored");

    // G4 96GB Blackwell: native NVFP4 NemoChonk 1M + MXFP4 + Q8_0 Muse/Qwen4 all Ready.
    assert_eq!(assess_fit(nc_nvfp4, "g4").status, FitStatus::Ready);
    assert_eq!(assess_fit(nc_nvfp4, "h100").status, FitStatus::Unsupported);
    assert_eq!(assess_fit(nc_mxfp4, "h100").status, FitStatus::Ready);
    assert_eq!(assess_fit(qwen4_q8, "h100").status, FitStatus::Ready);
    assert_eq!(assess_fit(muse_q8, "h100").status, FitStatus::Ready);

    // L4 24GB: Uncensored Muse IQ4_XS Vision is Ready; NemoChonk IQ3_XXS runs hybrid RAM (Tight).
    assert_eq!(assess_fit(muse_iq4, "l4").status, FitStatus::Ready);
    let nc_l4 = assess_fit(nc_iq3, "l4");
    assert_eq!(nc_l4.status, FitStatus::Tight);
    assert!(nc_l4.note.contains("--n-cpu-moe"), "{}", nc_l4.note);

    // T4 16GB: RCO IQ3_S Muse + GSQ-RCO IQ2 Vision Muse both Ready!
    assert_eq!(assess_fit(muse_t4_rco, "t4").status, FitStatus::Ready);
    assert_eq!(assess_fit(muse_t4_vis, "t4").status, FitStatus::Ready);
    assert_eq!(assess_fit(qwen4_iq4, "a100").status, FitStatus::Ready);

    // Dynamic `--n-cpu-moe`: stripped on H100/G4 (100% GPU), 10 on A100, higher on L4!
    let cmd_h100 = build_hub_serve_command("py", Path::new("/s"), "gpu-h100", "h100", nc_iq3, ModelBackend::LlamaCpp, 1_048_576, 8000);
    assert!(!cmd_h100.contains(&"--n-cpu-moe".into()), "H100 should run 100% GPU: {cmd_h100:?}");

    let cmd_a100 = build_hub_serve_command("py", Path::new("/s"), "gpu-a100", "a100", nc_iq3, ModelBackend::LlamaCpp, 1_048_576, 8000);
    let pos_a100 = cmd_a100.iter().position(|a| a == "--n-cpu-moe").expect("a100 cpu-moe");
    assert_eq!(cmd_a100[pos_a100 + 2], "10");

    let cmd_l4 = build_hub_serve_command("py", Path::new("/s"), "gpu-l4", "l4", nc_iq3, ModelBackend::LlamaCpp, 524_288, 8000);
    let pos_l4 = cmd_l4.iter().position(|a| a == "--n-cpu-moe").expect("l4 cpu-moe");
    let l4_layers: u32 = cmd_l4[pos_l4 + 2].parse().expect("u32");
    assert!(l4_layers > 15, "L4 should offload more layers than A100, got {l4_layers}");
}

#[test]
fn autopilot_roi_ranking_and_jsonl_metadata_parsing() {
    use crate::config::WorkloadPreset;
    use crate::hunt::rank_roi_for_workload;

    // 30B inference: TPU v6e-1 leads ROI and tiny T4/v5e1 OOM
    let inf30 = rank_roi_for_workload(WorkloadPreset::Inference30B);
    assert_eq!(inf30.len(), 7);
    assert!(inf30[0].fits && inf30[0].key == "v6e1");
    assert!(inf30[0].format_short().contains("tok/CU"));
    let t4_30 = inf30.iter().find(|r| r.key == "t4").unwrap();
    assert!(!t4_30.fits);

    // 95B-A7B MoE: T4 cannot host-offload cold experts (12.7 GiB host RAM), v6e1 fits
    let moe = rank_roi_for_workload(WorkloadPreset::Moe95BA7B);
    assert!(!moe.iter().find(|r| r.key == "t4").unwrap().fits);
    assert!(moe.iter().find(|r| r.key == "v6e1").unwrap().fits);

    // Spec-GRPO 7B training uses trn/CU label
    let grpo = rank_roi_for_workload(WorkloadPreset::SpecGrpo7B);
    assert!(grpo[0].fits && grpo[0].is_training);
    assert!(grpo[0].format_short().contains("trn/CU"));

    // Structured strategy_plan + hunt_locked JSONL carry roi_metadata cleanly
    let e_plan = hunt_line(
        r#"__TRILL_EVENT__:{"v":1,"ts":"12:00:00","type":"strategy_plan","strategy":"cheapest","roi_metadata":{"recommended_target":"v6e1","objective":"max_roi_per_cu"}}"#,
    );
    assert_eq!(e_plan.event, Some(LogEvent::StrategyPlan));
    let mut h = HuntTracker::start("apex", vec!["v6e1".into(), "h100".into()], HuntSettings::default(), 0.0);
    h.observe(&e_plan, 0.0);
    assert_eq!(h.recommended_roi_target.as_deref(), Some("v6e1"));
    assert!(h.winner_roi_summary.as_deref().unwrap().contains("TPU v6e-1"));

    let e_lock = hunt_line(
        r#"__TRILL_EVENT__:{"v":1,"ts":"12:01:00","type":"hunt_locked","winner_key":"v6e1","winner_session":"tpu-v6e1","roi_metadata":{"recommended_target":"v6e1","objective":"max_roi_per_cu","winner_roi":{"tok_per_cu":222500.0}}}"#,
    );
    h.observe(&e_lock, 60.0);
    assert!(h.winner_roi_summary.as_deref().unwrap().contains("222K tok/CU") || h.winner_roi_summary.as_deref().unwrap().contains("223K tok/CU"));

    // Back-compat: existing HuntSettings JSON without `workload` deserializes cleanly
    let hs: HuntSettings = serde_json::from_str(r#"{"max_cycles":25}"#).unwrap();
    assert_eq!(hs.workload, WorkloadPreset::Inference30B);
    assert_eq!(hs.max_cycles, 25);
}
