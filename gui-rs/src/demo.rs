//! Developer-only (`--features devtools`): offline sample data and PNG captures of any screen.
//!
//! `trill-gui --demo hunting --view hunt [--size 1280x820] [--palette] [--shot out.png]`

use crate::app::{TrillApp, View};
use crate::chat::{ChatMessage, MsgStatus, ReplyStats, Role};
use crate::config::{AppSettings, HuntSettings};
use crate::controller::{Sample, ServePhase, ServeState};
use crate::hunt::HuntTracker;
use crate::parsers::{
    now_unix, parse_log_line, parse_sessions, EngineMetrics, LogEntry, LogLevel, LogSource,
    UsageInfo,
};
use crate::process::ExternalHunter;
use crate::store::HuntRecord;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

pub struct Args {
    scene: String,
    view: Option<String>,
    size: [f32; 2],
    zoom: f32,
    palette: bool,
    pub shot: Option<PathBuf>,
}

pub struct Shot {
    path: PathBuf,
    frames: u32,
    open_palette: bool,
}

impl Args {
    #[cfg(test)]
    pub fn scene(scene: &str, view: &str, size: [f32; 2]) -> Self {
        Self {
            scene: scene.into(),
            view: Some(view.into()),
            size,
            zoom: 1.0,
            palette: false,
            shot: None,
        }
    }

    pub fn parse() -> Option<Self> {
        let argv: Vec<String> = std::env::args().skip(1).collect();
        let get = |name: &str| {
            argv.iter()
                .position(|a| a == name)
                .and_then(|i| argv.get(i + 1))
                .cloned()
        };
        let size = get("--size")
            .and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some([w.parse().ok()?, h.parse().ok()?])
            })
            .unwrap_or(crate::config::WINDOW_SIZE);
        Some(Self {
            scene: get("--demo")?,
            view: get("--view"),
            size,
            zoom: get("--zoom").and_then(|z| z.parse().ok()).unwrap_or(1.0),
            palette: argv.iter().any(|a| a == "--palette"),
            shot: get("--shot").map(PathBuf::from),
        })
    }

    /// `--demo real` skips the sample data and captures the app as it really runs.
    pub fn real(&self) -> bool {
        self.scene == "real"
    }

    pub fn settings(&self) -> AppSettings {
        let race = self.scene == "race";
        AppSettings {
            race,
            targets: if race {
                vec!["v6e1".into(), "g4".into(), "a100".into()]
            } else {
                vec!["v6e1".into()]
            },
            view: self.view.clone().unwrap_or_else(|| "hunt".into()),
            window: self.size,
            zoom: self.zoom,
            preset: "qwen4".into(),
            ..AppSettings::default()
        }
        .sanitize()
    }

    pub fn fill(self, app: &mut TrillApp) {
        let now = now_unix();
        let scene = self.scene.as_str();
        let session = "[tpu-v6e1] m-s-1x2y | Hardware: V6E1 | Shape: HIGH_RAM | Variant: TPU\n";
        let orphan = "[?] m-s-9z8w | Hardware: G4 | Shape: STANDARD | Variant: GPU\n";
        let live = matches!(scene, "live" | "idle-billing");
        app.ctrl.with(|st| {
            if matches!(scene, "empty" | "real") {
                return;
            }
            let billing = !matches!(scene, "idle" | "hunting" | "race");
            st.usage = UsageInfo {
                ok: scene != "offline",
                balance: Some(594.4),
                rate: Some(if billing { 12.4 } else { 0.0 }),
                assignments: Some(billing as u32),
                updated_at: Some(now),
                error: (scene == "offline")
                    .then(|| "Token expired. Run `colab auth login` and refresh.".into()),
            };
            st.sessions_updated_at = Some(now);
            if billing {
                st.sessions = parse_sessions(&format!("{session}{orphan}"));
            }
            if scene != "first-run" {
                st.history = Arc::new(sample_history());
            }
            st.push_log(LogEntry::system("INIT", LogLevel::Muted, "TrillEngine 1.0.0 ready"));

            if matches!(scene, "hunting" | "race" | "locked") {
                let single = scene != "race";
                let targets: Vec<String> = if single {
                    vec!["v6e1".into()]
                } else {
                    vec!["v6e1".into(), "g4".into(), "a100".into()]
                };
                let mode = if single { "v6e1" } else { "apex" };
                let begin = now - 37.0 * 68.0 - 60.0;
                st.hunt = HuntTracker::start(mode, targets.clone(), HuntSettings::default(), begin);
                st.hunt_running = scene != "locked";
                let mut feed = |line: String, at: f64| {
                    if let Some(e) = parse_log_line(&line, LogSource::Hunt) {
                        st.hunt.observe(&e, at);
                        st.push_log(e);
                    }
                };
                for c in 1..=37u32 {
                    let at = begin + c as f64 * 68.0;
                    for (k, key) in targets.iter().enumerate() {
                        let cycle = c.saturating_sub(k as u32 * 6);
                        if cycle == 0 {
                            continue;
                        }
                        let (ts, hour) = (c % 60, 14 + c / 20);
                        let why = if (c + k as u32) % 9 == 4 {
                            "client timeout after 210s"
                        } else {
                            "HTTP 503 Service Unavailable: no capacity for this accelerator"
                        };
                        if single {
                            feed(
                                format!("[{hour}:{ts:02}:07] Cycle {cycle}/120: trying --tpu v6e1 (session=tpu-v6e1)..."),
                                at,
                            );
                            feed(format!("[{hour}:{ts:02}:19]   v6e1: {why}"), at + 12.0);
                        } else {
                            feed(
                                format!("[{hour}:{ts:02}:07]   [{key}] Cycle {cycle}/120: colab new -s {key}"),
                                at,
                            );
                            if k != 1 || c != 37 {
                                feed(
                                    format!("[{hour}:{ts:02}:19]   [{key}] failed rc=1 (12.0s): {why}"),
                                    at + 12.0,
                                );
                            }
                        }
                    }
                }
                if scene == "locked" {
                    feed("[16:02:07] Cycle 38/120: trying --tpu v6e1".into(), now - 20.0);
                    feed("[16:02:31] SUCCESS! Allocated v6e1 as tpu-v6e1!".into(), now - 9.0);
                    feed("JAX_TPU_OK".into(), now - 2.0);
                    feed("TPU_READY:tpu-v6e1".into(), now);
                    st.hunt.finish(0, false, now);
                }
            }
            match scene {
                "external" => {
                    st.external = vec![ExternalHunter {
                        pid: 33740,
                        script: "hunt_tpu_v6e1.py".into(),
                    }];
                }
                "deploying" | "failed" => {
                    st.serve = ServeState {
                        phase: ServePhase::Launching,
                        session: Some("tpu-v6e1".into()),
                        preset_id: Some("qwen4".into()),
                        tunnel: true,
                        started_at: Some(now - 214.0),
                        launched_at: Some(now - 131.0),
                        ..ServeState::default()
                    };
                    if scene == "failed" {
                        st.serve.failed_in = ServePhase::Launching;
                        st.serve.phase = ServePhase::Failed;
                        st.serve.tunnel = false;
                        st.serve.error = Some("The engine exited with code 1".into());
                        st.serve.ended_at = Some(now);
                    }
                    for (src, line) in [
                        (LogSource::Deploy, "Packaged 84 files -> trill-engine.tar.gz (512.4 KiB)"),
                        (LogSource::Deploy, "Extracted TrillEngine to /content/trill-engine"),
                        (LogSource::Serve, "Loading Qwen/Qwen4-35B-A3B-FP8, 14 of 40 layers"),
                        (LogSource::Serve, "Compiling decode step, bucket 2048"),
                    ] {
                        if let Some(e) = parse_log_line(line, src) {
                            st.push_log(e);
                        }
                    }
                }
                _ => {}
            }
            if live {
                st.live = true;
                st.idle_alert = scene == "idle-billing";
                st.last_work_at = Some(now - if st.idle_alert { 1500.0 } else { 3.0 });
                st.serve = ServeState {
                    phase: ServePhase::Serving,
                    session: Some("tpu-v6e1".into()),
                    preset_id: Some("qwen4".into()),
                    tunnel: true,
                    started_at: Some(now - 4100.0),
                    launched_at: Some(now - 4020.0),
                    live_at: Some(now - 3745.0),
                    ..ServeState::default()
                };
                for i in 0..1800 {
                    let x = i as f32;
                    let load = ((x / 190.0).sin() * 0.5 + 0.5) * ((x / 41.0).sin() * 0.25 + 0.75);
                    // A gap in the middle shows how a dropped tunnel is drawn.
                    if (1420..1460).contains(&i) {
                        continue;
                    }
                    st.push_sample(Sample {
                        t: now - (1800 - i) as f64 * 2.0,
                        decode: 90.0 + load * 170.0 + (x * 1.7).sin() * 9.0,
                        prefill: 2400.0 + load * 5200.0,
                        hbm: 19.65 + load * 6.1,
                        accept: 70.0 + load * 14.0,
                        active: (load * 7.0).round(),
                        queued: ((load - 0.72).max(0.0) * 14.0).round(),
                    });
                }
                let last = *st.samples.back().expect("samples were just added");
                st.metrics = Some(EngineMetrics {
                    backend: "trill".into(),
                    model_id: "Qwen/Qwen4-35B-A3B-FP8".into(),
                    model_arch: "qwen4".into(),
                    decode_tok_s: last.decode as f64,
                    prefill_tok_s: last.prefill as f64,
                    hbm_used_gib: last.hbm as f64,
                    hbm_limit_gib: 31.25,
                    hbm_mbu_pct: 74.0,
                    spec_accept_pct: last.accept as f64,
                    spec_draft_depth: 7,
                    prefix_hit_pct: 63.0,
                    active_requests: last.active as u32,
                    queued_requests: last.queued as u32,
                    total_requests: 1284,
                    total_generated_tokens: 918_204,
                    paused: false,
                });
                st.toast(LogLevel::Ok, "Engine is live at http://127.0.0.1:8000/v1");
            }
        });
        if live && self.view.as_deref() == Some("playground") {
            app.ctrl.chat.lock().messages = sample_chat();
        }
        if let Some(v) = &self.view {
            app.go(View::from_id(v));
        }
        app.focus_composer = false;
        if self.view.as_deref() == Some("activity") {
            app.logs.selected = app.ctrl.snapshot().logs.iter().rev().nth(3).map(|e| e.id);
        }
        app.shot = self.shot.map(|path| Shot {
            path,
            frames: 0,
            open_palette: self.palette,
        });
    }
}

fn sample_history() -> Vec<HuntRecord> {
    let rec = |when: &str, mins: f64, key: &str, outcome: &str, tries: u32, hour: u8| HuntRecord {
        when: when.into(),
        duration_s: mins * 60.0,
        targets: vec![key.into()],
        outcome: outcome.into(),
        locked_key: (outcome == "locked").then(|| key.into()),
        tries,
        refused: tries.saturating_sub(1),
        timeouts: 0,
        by_hour: vec![
            (hour, tries / 2 + 1, (outcome == "locked") as u32),
            ((hour + 23) % 24, tries / 2, 0),
        ],
        ..HuntRecord::default()
    };
    vec![
        rec("Dec 23, 23:12", 41.0, "v6e1", "locked", 37, 23),
        rec("Dec 23, 18:40", 132.0, "v6e1", "exhausted", 120, 18),
        rec("Dec 22, 09:05", 6.0, "g4", "locked", 5, 9),
        rec("Dec 21, 21:30", 58.0, "v6e1", "stopped", 49, 21),
        rec("Dec 20, 02:14", 19.0, "v5e1", "locked", 16, 2),
        rec("Dec 19, 13:20", 0.2, "v6e1", "failed", 0, 13),
    ]
}

fn sample_chat() -> Vec<ChatMessage> {
    let msg = |role, content: &str, reasoning: &str, stats| ChatMessage {
        role,
        content: content.into(),
        reasoning: reasoning.into(),
        status: MsgStatus::Done,
        stats,
    };
    let stats = |first, total, speed| ReplyStats {
        first_token: Some(Duration::from_millis(first)),
        total: Duration::from_millis(total),
        engine_tok_s: Some(speed),
        hit_limit: false,
    };
    vec![
        msg(
            Role::User,
            "Write a Python function that merges overlapping intervals.",
            "",
            ReplyStats::default(),
        ),
        msg(
            Role::Assistant,
            "Sort by start, then **extend the last interval** whenever the next one overlaps:\n\n```python\ndef merge(intervals):\n    merged = []\n    for start, end in sorted(intervals):\n        if merged and start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n```\n\nTwo things worth knowing:\n\n- Sorting dominates, so it runs in `O(n log n)`.\n- Touching intervals such as `[1, 2]` and `[2, 3]` are merged. Use `<` instead of `<=` to keep them apart.",
            "The user wants interval merging. Sort by start, sweep once, extend the last interval on overlap.",
            stats(142, 1310, 243.8),
        ),
        msg(
            Role::User,
            "What does it return for an empty list?",
            "",
            ReplyStats::default(),
        ),
        msg(
            Role::Assistant,
            "An empty list. The loop never runs, so `merged` is returned as it started.",
            "",
            stats(96, 310, 251.2),
        ),
    ]
}

/// Drive a `--shot`: let animations settle, ask for the frame, write it, and close.
pub fn capture(app: &mut TrillApp, ctx: &egui::Context) {
    let ready = app.ctrl.offline || app.ctrl.snapshot().sessions_updated_at.is_some();
    let Some(shot) = &mut app.shot else {
        return;
    };
    if !ready {
        return;
    }
    shot.frames += 1;
    let (frame, open_palette) = (shot.frames, shot.open_palette);
    let path = shot.path.clone();
    if frame == 3 && open_palette {
        app.open_palette_for_capture();
    }
    if frame == 14 {
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
    }
    let image = ctx.input(|i| {
        i.events.iter().find_map(|e| match e {
            egui::Event::Screenshot { image, .. } => Some(Arc::clone(image)),
            _ => None,
        })
    });
    if let Some(img) = image {
        let rgba: Vec<u8> = img.pixels.iter().flat_map(|p| p.to_array()).collect();
        let [w, h] = img.size;
        if let Err(e) = image::save_buffer(
            &path,
            &rgba,
            w as u32,
            h as u32,
            image::ExtendedColorType::Rgba8,
        ) {
            eprintln!("could not write {}: {e}", path.display());
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
    ctx.request_repaint();
}
