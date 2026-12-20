//! Comprehensive unit tests for parsers, HuntTracker backoff/countdown, /metrics JSON,
//! command builders, and environment resolution.

use crate::config::{preset_by_id, HuntSettings, SERVE_PORT};
use crate::parsers::{
    parse_log_line, parse_metrics, parse_sessions, parse_usage, HuntPhase, HuntStatus,
    HuntTracker, LogEvent, LogLevel, LogSource,
};
use crate::process::{
    build_deploy_command, build_hunt_command, build_serve_command, build_tunnel_command,
    order_targets,
};
use std::path::Path;

#[test]
fn test_parse_usage_standard_and_commas() {
    let raw = "\x1b[32mCurrent balance: 1,594.40\x1b[0m\nUsage rate: 12.4 / hr\nActive assignments: 2\n";
    let u = parse_usage(raw);
    assert!(u.ok);
    assert!((u.balance.unwrap() - 1594.40).abs() < 1e-6);
    assert!((u.rate.unwrap() - 12.4).abs() < 1e-6);
    assert_eq!(u.assignments, Some(2));
}

#[test]
fn test_parse_usage_unavailable() {
    let u = parse_usage("Error: authentication required");
    assert!(!u.ok);
    assert!(u.balance.is_none());
}

#[test]
fn test_parse_sessions_named_and_orphan() {
    let raw = "\
[colab] Connecting...
[tpu-v6e1] ep-abc123 | Hardware: V6E1 | Shape: HIGH_RAM | Variant: TPU | Status: ACTIVE
[?] ep-orphan | Hardware: G4 | Shape: DEFAULT | Variant: GPU
[gpu-a100] ep-xyz | Hardware: A100 | Shape: HIGH_RAM | Variant: GPU
";
    let sessions = parse_sessions(raw);
    assert_eq!(sessions.len(), 3);

    assert_eq!(sessions[0].name, "tpu-v6e1");
    assert_eq!(sessions[0].hw_key, "v6e1");
    assert_eq!(sessions[0].hw_label, "TPU v6e-1");
    assert!(!sessions[0].orphan);

    assert_eq!(sessions[1].name, "?");
    assert_eq!(sessions[1].hw_key, "g4");
    assert!(sessions[1].orphan);

    assert_eq!(sessions[2].name, "gpu-a100");
    assert_eq!(sessions[2].hw_key, "a100");
    assert_eq!(sessions[2].hw_label, "GPU A100");
}

#[test]
fn test_parse_hunt_log_lines_all_events() {
    let c = parse_log_line("[14:32:01] Cycle 14 / 120 trying v6e1...", LogSource::Hunt).unwrap();
    assert_eq!(c.ts, "14:32:01");
    assert_eq!(c.event, Some(LogEvent::Cycle));
    assert_eq!(c.cycle, Some(14));
    assert_eq!(c.max_cycles, Some(120));

    let e503 = parse_log_line(
        "[14:32:15] [v6e1] failed rc=1 HTTP 503 Service Unavailable",
        LogSource::Hunt,
    )
    .unwrap();
    assert_eq!(e503.tag, "503");
    assert_eq!(e503.level, LogLevel::Warn);
    assert_eq!(e503.event, Some(LogEvent::Fail));
    assert_eq!(e503.key.as_deref(), Some("v6e1"));

    let e502 = parse_log_line("v6e1: failed rc=1 (502 bad gateway)", LogSource::Hunt).unwrap();
    assert_eq!(e502.tag, "502");
    assert_eq!(e502.event, Some(LogEvent::Fail));

    let jax = parse_log_line("JAX_TPU_OK devices=1 v6e-1", LogSource::Hunt).unwrap();
    assert_eq!(jax.tag, "OK");
    assert_eq!(jax.level, LogLevel::Ok);
    assert_eq!(jax.event, Some(LogEvent::JaxOk));

    let locked = parse_log_line(
        r#"APEX_LOCKED {"winner_session":"gpu-g4","winner_key":"g4"}"#,
        LogSource::Hunt,
    )
    .unwrap();
    assert_eq!(locked.event, Some(LogEvent::Lock));
    assert_eq!(locked.session.as_deref(), Some("gpu-g4"));
    assert_eq!(locked.key.as_deref(), Some("g4"));

    let ready = parse_log_line("TPU_READY:tpu-v6e1", LogSource::Hunt).unwrap();
    assert_eq!(ready.event, Some(LogEvent::Lock));
    assert_eq!(ready.session.as_deref(), Some("tpu-v6e1"));

    let exh = parse_log_line("NO_V6E1_AFTER_120_CYCLES", LogSource::Hunt).unwrap();
    assert_eq!(exh.event, Some(LogEvent::Exhausted));

    assert!(parse_log_line("   \x1b[0m  ", LogSource::Hunt).is_none());
}

#[test]
fn test_parse_non_hunt_log_lines() {
    let ok = parse_log_line("Uvicorn running on http://0.0.0.0:8000", LogSource::Serve).unwrap();
    assert_eq!(ok.tag, "SERVE");
    assert_eq!(ok.level, LogLevel::Ok);

    let err = parse_log_line("Connection refused to remote host", LogSource::Tunnel).unwrap();
    assert_eq!(err.tag, "ERR");
    assert_eq!(err.level, LogLevel::Error);
}

#[test]
fn test_hunt_tracker_countdown_and_lock() {
    let settings = HuntSettings {
        max_cycles: 120,
        wait: 45,
        max_wait: 90,
        request_timeout: 180,
        grace_seconds: 25,
        beep_on_lock: true,
    };
    let mut tracker = HuntTracker::start("v6e1", vec!["v6e1".into()], settings);

    let c14 = parse_log_line("Cycle 14 / 120", LogSource::Hunt).unwrap();
    tracker.observe(&c14, 1000.0);
    assert_eq!(tracker.phase, HuntPhase::Requesting);
    assert_eq!(tracker.current_cycle(), 14);
    assert!((tracker.progress() - (14.0 / 120.0)).abs() < 1e-4);

    let fail = parse_log_line("v6e1: HTTP 503 Service Unavailable", LogSource::Hunt).unwrap();
    tracker.observe(&fail, 1000.0);
    assert_eq!(tracker.phase, HuntPhase::Waiting);
    assert_eq!(tracker.remaining_wait_secs(1021.0), Some(24));
    assert_eq!(
        tracker.status_line(1021.0),
        "Cycle 14 / 120 · Waiting 24s (last HTTP 503)"
    );

    let lock = parse_log_line("TPU_READY:tpu-v6e1", LogSource::Hunt).unwrap();
    tracker.observe(&lock, 1050.0);
    assert_eq!(tracker.status, HuntStatus::Locked);
    assert_eq!(tracker.progress(), 1.0);
    assert_eq!(tracker.status_line(1055.0), "Locked · tpu-v6e1 ready");
}

#[test]
fn test_hunt_tracker_timeout_and_apex_backoff() {
    let settings = HuntSettings {
        wait: 40,
        max_wait: 90,
        ..HuntSettings::default()
    };
    let mut t_v6 = HuntTracker::start("v6e1", vec!["v6e1".into()], settings);
    let to = parse_log_line("v6e1: failed rc=1 client timeout", LogSource::Hunt).unwrap();
    t_v6.observe(&to, 500.0);
    assert_eq!(t_v6.remaining_wait_secs(500.0), Some(10));

    let mut t_apex = HuntTracker::start("apex", vec!["v6e1".into(), "g4".into()], settings);
    let f = parse_log_line("[g4] failed rc=1 503", LogSource::Hunt).unwrap();
    t_apex.observe(&f, 100.0);
    assert_eq!(t_apex.remaining_wait_secs(100.0), Some(40));
    // Apex increases backoff from 40 -> min(90, int(40*1.25)+1) = 51
    assert_eq!(t_apex.waits.get("g4"), Some(&51));
}

#[test]
fn test_parse_metrics_json_bytes_and_fraction() {
    let json = r#"{
        "model_id": "meta-models/Muse-Glimmer-1.5-30B-INT4",
        "model_arch": "muse_glimmer",
        "paused": false,
        "hbm_used_bytes": 17931488460,
        "hbm_limit_bytes": 33554432000,
        "decode_tok_s": 148.6,
        "prefill_tok_s": 1240.0,
        "hbm_mbu_pct": 62.4,
        "spec_accept_rate": 0.78,
        "active_requests": 1
    }"#;
    let m = parse_metrics(json).expect("valid metrics JSON");
    assert_eq!(m.model_arch, "muse_glimmer");
    assert!((m.decode_tok_s - 148.6).abs() < 1e-4);
    assert!((m.hbm_used_gib - 16.7).abs() < 0.05);
    assert!((m.hbm_limit_gib - 31.25).abs() < 0.05);
    assert!((m.spec_accept_pct - 78.0).abs() < 1e-4);
    assert_eq!(m.active_requests, 1);

    assert!(parse_metrics("not json").is_none());
    assert!(parse_metrics("[]").is_none());
}

#[test]
fn test_command_builders_and_target_ordering() {
    let ordered = order_targets(&["v5e1".into(), "a100".into(), "v6e1".into(), "g4".into()]).unwrap();
    assert_eq!(ordered, vec!["v6e1", "g4", "a100", "v5e1"]);

    let scripts = Path::new("C:/repo/scripts");
    let settings = HuntSettings::default();

    // Single v6e1 -> dedicated hunt_tpu_v6e1.py
    let (cmd, mode, targets) =
        build_hunt_command("python.exe", scripts, &["v6e1".into()], false, settings).unwrap();
    assert_eq!(mode, "v6e1");
    assert_eq!(targets, vec!["v6e1"]);
    assert!(cmd.iter().any(|s| s.contains("hunt_tpu_v6e1.py")));

    // Single g4 -> hunt_apex.py --targets g4
    let (cmd_g4, mode_g4, _) =
        build_hunt_command("python.exe", scripts, &["g4".into()], false, settings).unwrap();
    assert_eq!(mode_g4, "apex");
    assert!(cmd_g4.iter().any(|s| s.contains("hunt_apex.py")));
    assert!(cmd_g4.contains(&"g4".to_string()));

    // Parallel multi-target -> hunt_apex.py --targets v6e1,g4
    let (cmd_p, mode_p, targets_p) = build_hunt_command(
        "python.exe",
        scripts,
        &["g4".into(), "v6e1".into()],
        true,
        settings,
    )
    .unwrap();
    assert_eq!(mode_p, "apex");
    assert_eq!(targets_p, vec!["v6e1", "g4"]);
    assert!(cmd_p.contains(&"v6e1,g4".to_string()));

    let dep = build_deploy_command("python.exe", scripts, "tpu-v6e1");
    assert!(dep.contains(&"--skip-tests".to_string()));
    assert!(dep.contains(&"--skip-bench".to_string()));

    let srv = build_serve_command("python.exe", scripts, "tpu-v6e1", preset_by_id("muse"), SERVE_PORT);
    assert!(srv.iter().any(|s| s.contains("colab_serve.py")));
    assert!(srv.contains(&"8000".to_string()));

    let tun = build_tunnel_command("ssh.exe", "colab.exe", "tpu-v6e1", SERVE_PORT, true, None);
    assert!(tun
        .iter()
        .any(|s| s == "ProxyCommand=colab ssh --proxy-mode -s tpu-v6e1"));
    assert!(tun.contains(&"8000:127.0.0.1:8000".to_string()));
    assert!(tun.contains(&"root@tpu-v6e1".to_string()));
}
