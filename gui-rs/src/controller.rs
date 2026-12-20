//! Background thread orchestrator for TrillEngine Hunt.
//! Never blocks the UI thread; only kills child process trees spawned by this app.

use crate::config::{accelerator_by_key, preset_by_id, resolve_root_dir, HuntSettings, SERVE_PORT};
use crate::parsers::{
    local_hms, now_unix, parse_log_line, parse_metrics, parse_sessions, parse_usage, EngineMetrics,
    HuntStatus, HuntTracker, LogEntry, LogEvent, LogLevel, LogSource, SessionInfo, UsageInfo,
};
use crate::process::{
    build_deploy_command, build_hunt_command, build_serve_command, build_tunnel_command,
    default_ssh_key, fetch_local_http, find_external_hunters, find_in_scrubbed_path,
    kill_process_tree, play_lock_chime, resolve_colab, resolve_ssh, resolve_system_python,
    run_capture, spawn_managed, ExternalHunter,
};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MAX_LOGS: usize = 600;
const SPARKLINE_LEN: usize = 36;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServePhase {
    Idle,
    Deploying,
    Launching,
    Serving,
    Failed,
}

impl ServePhase {
    pub fn is_active(self) -> bool {
        matches!(
            self,
            ServePhase::Deploying | ServePhase::Launching | ServePhase::Serving
        )
    }
}

#[derive(Debug, Clone)]
pub struct ServeState {
    pub phase: ServePhase,
    pub session: Option<String>,
    pub preset_id: Option<String>,
    pub error: Option<String>,
    pub live: bool,
    pub tunnel: bool,
}

impl Default for ServeState {
    fn default() -> Self {
        Self {
            phase: ServePhase::Idle,
            session: None,
            preset_id: None,
            error: None,
            live: false,
            tunnel: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SharedState {
    pub logs: VecDeque<LogEntry>,
    pub next_log_id: u64,
    pub hunt: HuntTracker,
    pub hunt_running: bool,
    pub usage: UsageInfo,
    pub sessions: Vec<SessionInfo>,
    pub sessions_updated_at: Option<f64>,
    pub sessions_error: Option<String>,
    pub refreshing: bool,
    pub serve: ServeState,
    pub metrics: Option<EngineMetrics>,
    pub decode_history: VecDeque<f32>,
    pub session_action: Option<String>,
    pub external_warning: Option<Vec<ExternalHunter>>,
    pub beep_on_lock: bool,
    pub notice: Option<(String, LogLevel, f64)>,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            logs: VecDeque::with_capacity(MAX_LOGS),
            next_log_id: 1,
            hunt: HuntTracker::default(),
            hunt_running: false,
            usage: UsageInfo::default(),
            sessions: Vec::new(),
            sessions_updated_at: None,
            sessions_error: None,
            refreshing: false,
            serve: ServeState::default(),
            metrics: None,
            decode_history: VecDeque::with_capacity(SPARKLINE_LEN),
            session_action: None,
            external_warning: None,
            beep_on_lock: true,
            notice: None,
        }
    }
}

impl SharedState {
    pub fn push_log(&mut self, mut entry: LogEntry) {
        entry.id = self.next_log_id;
        self.next_log_id += 1;
        if self.logs.len() >= MAX_LOGS {
            self.logs.pop_front();
        }
        self.logs.push_back(entry);
    }

    pub fn set_notice(&mut self, msg: impl Into<String>, level: LogLevel) {
        self.notice = Some((msg.into(), level, now_unix() + 4.5));
    }

    pub fn active_session(&self) -> Option<&SessionInfo> {
        self.sessions
            .iter()
            .find(|s| !s.orphan)
            .or_else(|| self.sessions.first())
    }
}

pub struct Controller {
    pub state: Arc<Mutex<SharedState>>,
    ctx: egui::Context,
    root_dir: PathBuf,
    scripts_dir: PathBuf,
    python: String,
    colab: String,
    ssh: String,
    stop_all: Arc<AtomicBool>,
    refresh_busy: Arc<AtomicBool>,
    hunt_pid: Arc<AtomicU32>,
    hunt_stopped: Arc<AtomicBool>,
    deploy_pid: Arc<AtomicU32>,
    serve_pid: Arc<AtomicU32>,
    tunnel_pid: Arc<AtomicU32>,
    serve_cancel: Arc<AtomicBool>,
}

impl Controller {
    pub fn new(ctx: egui::Context) -> Arc<Self> {
        let root_dir = resolve_root_dir();
        let scripts_dir = root_dir.join("scripts");
        let python = resolve_system_python();
        let colab = resolve_colab();
        let ssh = resolve_ssh();

        let ctrl = Arc::new(Self {
            state: Arc::new(Mutex::new(SharedState::default())),
            ctx,
            root_dir,
            scripts_dir,
            python,
            colab,
            ssh,
            stop_all: Arc::new(AtomicBool::new(false)),
            refresh_busy: Arc::new(AtomicBool::new(false)),
            hunt_pid: Arc::new(AtomicU32::new(0)),
            hunt_stopped: Arc::new(AtomicBool::new(false)),
            deploy_pid: Arc::new(AtomicU32::new(0)),
            serve_pid: Arc::new(AtomicU32::new(0)),
            tunnel_pid: Arc::new(AtomicU32::new(0)),
            serve_cancel: Arc::new(AtomicBool::new(false)),
        });

        ctrl.log_system(
            "INIT",
            LogLevel::Info,
            format!(
                "Native engine console ready · python={}",
                short_path(&ctrl.python)
            ),
        );
        ctrl.start_background_pollers();
        ctrl
    }

    pub fn set_beep_on_lock(&self, enabled: bool) {
        if let Ok(mut st) = self.state.lock() {
            st.beep_on_lock = enabled;
        }
    }

    fn repaint(&self) {
        self.ctx.request_repaint();
    }

    pub fn log_system(&self, tag: &str, level: LogLevel, text: impl Into<String>) {
        if let Ok(mut st) = self.state.lock() {
            st.push_log(LogEntry::system(tag, level, text));
        }
        self.repaint();
    }

    pub fn clear_logs(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.logs.clear();
            st.set_notice("Timeline cleared", LogLevel::Muted);
        }
        self.repaint();
    }

    pub fn dismiss_external_warning(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.external_warning = None;
        }
        self.repaint();
    }

    // ------------------------------------------------------------------
    // Background pollers: Colab usage/sessions (30s) & :8000/metrics (2s)
    // ------------------------------------------------------------------

    fn start_background_pollers(self: &Arc<Self>) {
        // Colab usage + sessions poller
        let c1 = Arc::clone(self);
        thread::Builder::new()
            .name("trill-colab-poll".into())
            .spawn(move || {
                while !c1.stop_all.load(Ordering::Relaxed) {
                    c1.refresh_status_blocking();
                    for _ in 0..60 {
                        if c1.stop_all.load(Ordering::Relaxed) {
                            return;
                        }
                        thread::sleep(Duration::from_millis(500));
                    }
                }
            })
            .ok();

        // Lightweight :8000/metrics + /health poller
        let c2 = Arc::clone(self);
        thread::Builder::new()
            .name("trill-metrics-poll".into())
            .spawn(move || {
                while !c2.stop_all.load(Ordering::Relaxed) {
                    c2.poll_local_telemetry();
                    for _ in 0..8 {
                        if c2.stop_all.load(Ordering::Relaxed) {
                            return;
                        }
                        thread::sleep(Duration::from_millis(250));
                    }
                }
            })
            .ok();
    }

    pub fn refresh_status_async(self: &Arc<Self>) {
        let c = Arc::clone(self);
        thread::Builder::new()
            .name("trill-refresh".into())
            .spawn(move || {
                c.refresh_status_blocking();
            })
            .ok();
    }

    fn refresh_status_blocking(&self) {
        if self.refresh_busy.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.refreshing = true;
        }
        self.repaint();

        let colab_u = self.colab.clone();
        let h_usage = thread::spawn(move || {
            let argv = vec![colab_u, "usage".to_string()];
            run_capture(&argv)
        });

        let colab_s = self.colab.clone();
        let h_sessions = thread::spawn(move || {
            let argv = vec![colab_s, "sessions".to_string()];
            run_capture(&argv)
        });

        let usage_res = h_usage.join().ok();
        let sess_res = h_sessions.join().ok();
        let now = now_unix();

        if let Ok(mut st) = self.state.lock() {
            match usage_res {
                Some(Ok(out)) => {
                    let combined = format!(
                        "{}\n{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                    let parsed = parse_usage(&combined);
                    if parsed.ok {
                        st.usage = UsageInfo {
                            updated_at: Some(now),
                            error: None,
                            ..parsed
                        };
                    } else {
                        st.usage.ok = false;
                        st.usage.error = Some(last_line_snippet(&combined, "unavailable"));
                    }
                }
                Some(Err(e)) => {
                    st.usage.ok = false;
                    st.usage.error = Some(format!("colab usage error: {e}"));
                }
                None => {
                    st.usage.ok = false;
                    st.usage.error = Some("colab usage thread failed".into());
                }
            }

            match sess_res {
                Some(Ok(out)) => {
                    let combined = format!(
                        "{}\n{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                    if out.status.success() {
                        st.sessions = parse_sessions(&combined);
                        st.sessions_error = None;
                    } else {
                        st.sessions_error = Some(last_line_snippet(&combined, "unavailable"));
                    }
                }
                Some(Err(e)) => {
                    st.sessions_error = Some(format!("colab sessions error: {e}"));
                }
                None => {
                    st.sessions_error = Some("colab sessions thread failed".into());
                }
            }

            st.sessions_updated_at = Some(now);
            st.refreshing = false;
        }
        self.refresh_busy.store(false, Ordering::Release);
        self.repaint();
    }

    fn poll_local_telemetry(&self) {
        let timeout = Duration::from_millis(900);
        let metrics_opt = fetch_local_http("/metrics", SERVE_PORT, timeout)
            .and_then(|(status, body)| {
                if (200..300).contains(&status) {
                    parse_metrics(&body)
                } else {
                    None
                }
            });

        let live = if metrics_opt.is_some() {
            true
        } else {
            fetch_local_http("/health", SERVE_PORT, timeout)
                .map(|(status, _)| (200..300).contains(&status))
                .unwrap_or(false)
        };

        let mut became_live = false;
        if let Ok(mut st) = self.state.lock() {
            let prev_live = st.serve.live;
            if live != prev_live {
                st.serve.live = live;
                if live {
                    became_live = true;
                    if st.serve.phase == ServePhase::Launching {
                        st.serve.phase = ServePhase::Serving;
                    }
                }
            }
            if let Some(m) = metrics_opt {
                if st.decode_history.len() >= SPARKLINE_LEN {
                    st.decode_history.pop_front();
                }
                st.decode_history.push_back(m.decode_tok_s as f32);
                st.metrics = Some(m);
            } else if !live {
                st.metrics = None;
            }
        }
        if became_live {
            self.log_system(
                "OK",
                LogLevel::Ok,
                format!("Endpoint live · http://127.0.0.1:{SERVE_PORT}/v1"),
            );
        } else {
            self.repaint();
        }
    }

    // ------------------------------------------------------------------
    // Hunting
    // ------------------------------------------------------------------

    pub fn start_hunt(
        self: &Arc<Self>,
        targets: Vec<String>,
        parallel: bool,
        settings: HuntSettings,
        force: bool,
    ) {
        if self.hunt_pid.load(Ordering::Acquire) != 0 {
            if let Ok(mut st) = self.state.lock() {
                st.set_notice("A hunt is already running", LogLevel::Warn);
            }
            self.repaint();
            return;
        }
        let s = settings.normalize();
        let (argv, mode, ordered) =
            match build_hunt_command(&self.python, &self.scripts_dir, &targets, parallel, s) {
                Ok(v) => v,
                Err(err) => {
                    self.log_system("ERR", LogLevel::Error, err);
                    return;
                }
            };

        let c = Arc::clone(self);
        thread::Builder::new()
            .name("trill-hunt-launch".into())
            .spawn(move || {
                if !force {
                    let own = [c.hunt_pid.load(Ordering::Acquire)];
                    let ext = find_external_hunters(&own);
                    if !ext.is_empty() {
                        if let Ok(mut st) = c.state.lock() {
                            st.push_log(LogEntry::system(
                                "WARN",
                                LogLevel::Warn,
                                format!(
                                    "Detected external {} (PID {}) · left untouched",
                                    ext[0].script, ext[0].pid
                                ),
                            ));
                            st.external_warning = Some(ext);
                        }
                        c.repaint();
                        return;
                    }
                }
                c.spawn_hunt_process(argv, mode, ordered, s);
            })
            .ok();
    }

    fn spawn_hunt_process(
        self: &Arc<Self>,
        argv: Vec<String>,
        mode: String,
        ordered: Vec<String>,
        settings: HuntSettings,
    ) {
        self.hunt_stopped.store(false, Ordering::Release);
        let label = ordered
            .iter()
            .map(|k| accelerator_by_key(k).map(|a| a.label).unwrap_or(k.as_str()))
            .collect::<Vec<_>>()
            .join(" + ");
        let script = if mode == "v6e1" {
            "hunt_tpu_v6e1.py"
        } else {
            "hunt_apex.py"
        };

        let child = match spawn_managed(&argv, &self.root_dir) {
            Ok(ch) => ch,
            Err(e) => {
                if let Ok(mut st) = self.state.lock() {
                    st.hunt_running = false;
                    st.push_log(LogEntry::system(
                        "ERR",
                        LogLevel::Error,
                        format!("Failed to spawn {script}: {e}"),
                    ));
                }
                self.repaint();
                return;
            }
        };

        let pid = child.id();
        self.hunt_pid.store(pid, Ordering::Release);
        {
            if let Ok(mut st) = self.state.lock() {
                st.external_warning = None;
                st.hunt = HuntTracker::start(&mode, ordered, settings);
                st.hunt_running = true;
                st.push_log(LogEntry::system(
                    "INIT",
                    LogLevel::Info,
                    format!(
                        "Starting {script} · {label} · {} cycles (PID {pid})",
                        settings.max_cycles
                    ),
                ));
            }
        }
        self.repaint();

        let c = Arc::clone(self);
        let rc = pump_child_output(child, move |line| {
            let Some(entry) = parse_log_line(&line, LogSource::Hunt) else {
                return;
            };
            let mut should_refresh = false;
            let mut should_chime = false;
            if let Ok(mut st) = c.state.lock() {
                st.hunt.observe(&entry, now_unix());
                if entry.event == Some(LogEvent::Lock) {
                    should_refresh = true;
                    should_chime = st.beep_on_lock;
                }
                st.push_log(entry);
            }
            c.repaint();
            if should_chime {
                play_lock_chime();
            }
            if should_refresh {
                c.refresh_status_async();
            }
        });

        self.hunt_pid.store(0, Ordering::Release);
        let stopped = self.hunt_stopped.load(Ordering::Acquire);
        let summary = {
            if let Ok(mut st) = self.state.lock() {
                st.hunt_running = false;
                st.hunt.finish(rc, stopped);
                match st.hunt.status {
                    HuntStatus::Stopped => (
                        "SYS",
                        LogLevel::Muted,
                        "Hunt stopped · process tree terminated".to_string(),
                    ),
                    HuntStatus::Locked => (
                        "OK",
                        LogLevel::Ok,
                        format!(
                            "Locked · {} ready",
                            st.hunt.locked_session.as_deref().unwrap_or("session")
                        ),
                    ),
                    HuntStatus::Exhausted => (
                        "WARN",
                        LogLevel::Warn,
                        format!("No capacity after {} cycles", st.hunt.max_cycles),
                    ),
                    _ => (
                        if rc == 0 { "SYS" } else { "ERR" },
                        if rc == 0 {
                            LogLevel::Info
                        } else {
                            LogLevel::Error
                        },
                        format!("Hunter exited (rc {rc})"),
                    ),
                }
            } else {
                return;
            }
        };
        self.log_system(summary.0, summary.1, summary.2);
        if !self.stop_all.load(Ordering::Relaxed) {
            self.refresh_status_async();
        }
    }

    pub fn stop_hunt(&self) {
        let pid = self.hunt_pid.load(Ordering::Acquire);
        if pid == 0 {
            return;
        }
        self.hunt_stopped.store(true, Ordering::Release);
        self.log_system("SYS", LogLevel::Muted, format!("Stopping hunter tree (PID {pid})…"));
        thread::spawn(move || {
            kill_process_tree(pid);
        });
    }

    // ------------------------------------------------------------------
    // Deploy, Serve & OpenSSH --proxy-mode Tunnel
    // ------------------------------------------------------------------

    pub fn start_serve(self: &Arc<Self>, session: String, preset_id: String, skip_deploy: bool) {
        if session.is_empty() || session == "?" {
            self.log_system("ERR", LogLevel::Error, "Select a named active session first");
            return;
        }
        let preset = preset_by_id(&preset_id);
        {
            let Ok(mut st) = self.state.lock() else {
                return;
            };
            if st.serve.phase.is_active() {
                st.set_notice("Deploy & Serve already active", LogLevel::Warn);
                return;
            }
            self.serve_cancel.store(false, Ordering::Release);
            st.serve = ServeState {
                phase: if skip_deploy {
                    ServePhase::Launching
                } else {
                    ServePhase::Deploying
                },
                session: Some(session.clone()),
                preset_id: Some(preset.id.to_string()),
                error: None,
                live: false,
                tunnel: false,
            };
        }
        self.repaint();

        let c = Arc::clone(self);
        thread::Builder::new()
            .name("trill-serve-pipeline".into())
            .spawn(move || {
                c.run_serve_pipeline(session, preset_id, skip_deploy);
            })
            .ok();
    }

    fn run_serve_pipeline(self: &Arc<Self>, session: String, preset_id: String, skip_deploy: bool) {
        let preset = preset_by_id(&preset_id);
        if !skip_deploy {
            self.log_system(
                "DEPLOY",
                LogLevel::Info,
                format!("Deploying trill-engine → {session}"),
            );
            let cmd = build_deploy_command(&self.python, &self.scripts_dir, &session);
            let rc = self.run_tracked_child(cmd, LogSource::Deploy, &self.deploy_pid);
            if self.serve_cancel.load(Ordering::Acquire) {
                return;
            }
            if rc != 0 {
                self.serve_fail(format!("Deploy failed (rc {rc})"));
                return;
            }
            self.log_system("DEPLOY", LogLevel::Ok, "Deploy complete");
        }

        if let Ok(mut st) = self.state.lock() {
            st.serve.phase = ServePhase::Launching;
        }
        self.repaint();
        self.log_system(
            "SERVE",
            LogLevel::Info,
            format!("trill serve --turbo · {}", preset.label),
        );

        // Spawn remote serve thread
        let c_serve = Arc::clone(self);
        let serve_cmd = build_serve_command(
            &self.python,
            &self.scripts_dir,
            &session,
            preset,
            SERVE_PORT,
        );
        thread::Builder::new()
            .name("trill-serve-proc".into())
            .spawn(move || {
                let rc = c_serve.run_tracked_child(serve_cmd, LogSource::Serve, &c_serve.serve_pid);
                if !c_serve.serve_cancel.load(Ordering::Acquire) {
                    c_serve.serve_fail(format!("Remote server exited (rc {rc})"));
                    c_serve.kill_serve_pids();
                }
            })
            .ok();

        // Spawn OpenSSH --proxy-mode tunnel thread (with up to 4 retries)
        let c_tun = Arc::clone(self);
        thread::Builder::new()
            .name("trill-tunnel-proc".into())
            .spawn(move || {
                let colab_on_path = find_in_scrubbed_path(&["colab.exe", "colab"]).is_some();
                let key = default_ssh_key();
                for attempt in 1..=4u32 {
                    if c_tun.serve_cancel.load(Ordering::Acquire) {
                        return;
                    }
                    let retry_note = if attempt > 1 {
                        format!(" (retry {})", attempt - 1)
                    } else {
                        String::new()
                    };
                    c_tun.log_system(
                        "TUNNEL",
                        LogLevel::Info,
                        format!("OpenSSH --proxy-mode tunnel :{SERVE_PORT} → {session}{retry_note}"),
                    );
                    if let Ok(mut st) = c_tun.state.lock() {
                        st.serve.tunnel = true;
                    }
                    c_tun.repaint();

                    let t_cmd = build_tunnel_command(
                        &c_tun.ssh,
                        &c_tun.colab,
                        &session,
                        SERVE_PORT,
                        colab_on_path,
                        key.as_deref(),
                    );
                    let rc = c_tun.run_tracked_child(t_cmd, LogSource::Tunnel, &c_tun.tunnel_pid);
                    if let Ok(mut st) = c_tun.state.lock() {
                        st.serve.tunnel = false;
                    }
                    c_tun.repaint();
                    if c_tun.serve_cancel.load(Ordering::Acquire) {
                        return;
                    }
                    if attempt < 4 {
                        c_tun.log_system(
                            "TUNNEL",
                            LogLevel::Warn,
                            format!("Tunnel dropped (rc {rc}) · reconnecting in 5s"),
                        );
                        for _ in 0..10 {
                            if c_tun.serve_cancel.load(Ordering::Acquire) {
                                return;
                            }
                            thread::sleep(Duration::from_millis(500));
                        }
                    } else {
                        c_tun.serve_fail("Tunnel failed repeatedly".to_string());
                    }
                }
            })
            .ok();
    }

    fn run_tracked_child(
        self: &Arc<Self>,
        argv: Vec<String>,
        source: LogSource,
        pid_slot: &Arc<AtomicU32>,
    ) -> i32 {
        let child = match spawn_managed(&argv, &self.root_dir) {
            Ok(ch) => ch,
            Err(e) => {
                self.log_system("ERR", LogLevel::Error, format!("Spawn failed: {e}"));
                return -1;
            }
        };
        pid_slot.store(child.id(), Ordering::Release);
        let c = Arc::clone(self);
        let rc = pump_child_output(child, move |line| {
            if let Some(entry) = parse_log_line(&line, source) {
                if let Ok(mut st) = c.state.lock() {
                    st.push_log(entry);
                }
                c.repaint();
            }
        });
        pid_slot.store(0, Ordering::Release);
        rc
    }

    fn serve_fail(&self, msg: String) {
        if let Ok(mut st) = self.state.lock() {
            st.serve.phase = ServePhase::Failed;
            st.serve.error = Some(msg.clone());
            st.serve.live = false;
        }
        self.log_system("ERR", LogLevel::Error, msg);
    }

    fn kill_serve_pids(&self) {
        for slot in [&self.tunnel_pid, &self.serve_pid, &self.deploy_pid] {
            let pid = slot.swap(0, Ordering::AcqRel);
            if pid != 0 {
                kill_process_tree(pid);
            }
        }
    }

    pub fn stop_serve(self: &Arc<Self>) {
        self.serve_cancel.store(true, Ordering::Release);
        let c = Arc::clone(self);
        thread::spawn(move || {
            c.kill_serve_pids();
        });
        let was_active = if let Ok(mut st) = self.state.lock() {
            let was = st.serve.phase != ServePhase::Idle;
            st.serve = ServeState::default();
            was
        } else {
            false
        };
        if was_active {
            self.log_system("TUNNEL", LogLevel::Muted, "Serving stopped · tunnel closed");
        } else {
            self.repaint();
        }
    }

    // ------------------------------------------------------------------
    // Stop Colab session
    // ------------------------------------------------------------------

    pub fn stop_session(self: &Arc<Self>, session: String) {
        if session.is_empty() || session == "?" {
            return;
        }
        {
            let Ok(mut st) = self.state.lock() else {
                return;
            };
            if st.session_action.is_some() {
                st.set_notice("A session action is already running", LogLevel::Warn);
                return;
            }
            st.session_action = Some(format!("Stopping {session}…"));
        }
        self.stop_serve();
        self.log_system("SYS", LogLevel::Info, format!("colab stop -s {session}"));

        let c = Arc::clone(self);
        thread::Builder::new()
            .name("trill-stop-session".into())
            .spawn(move || {
                let argv = vec![c.colab.clone(), "stop".to_string(), "-s".to_string(), session.clone()];
                match run_capture(&argv) {
                    Ok(out) => {
                        let combined = format!(
                            "{}\n{}",
                            String::from_utf8_lossy(&out.stdout),
                            String::from_utf8_lossy(&out.stderr)
                        );
                        if out.status.success() {
                            c.log_system("OK", LogLevel::Ok, format!("Session {session} stopped"));
                        } else {
                            c.log_system(
                                "ERR",
                                LogLevel::Error,
                                format!(
                                    "colab stop failed: {}",
                                    last_line_snippet(&combined, "unknown error")
                                ),
                            );
                        }
                    }
                    Err(e) => {
                        c.log_system("ERR", LogLevel::Error, format!("colab stop error: {e}"));
                    }
                }
                if let Ok(mut st) = c.state.lock() {
                    st.session_action = None;
                }
                c.refresh_status_blocking();
            })
            .ok();
    }

    // ------------------------------------------------------------------
    // Clean shutdown (called from eframe::App::on_exit)
    // ------------------------------------------------------------------

    pub fn shutdown(&self) {
        if self.stop_all.swap(true, Ordering::AcqRel) {
            return;
        }
        self.hunt_stopped.store(true, Ordering::Release);
        self.serve_cancel.store(true, Ordering::Release);
        for slot in [
            &self.hunt_pid,
            &self.tunnel_pid,
            &self.serve_pid,
            &self.deploy_pid,
        ] {
            let pid = slot.swap(0, Ordering::AcqRel);
            if pid != 0 {
                kill_process_tree(pid);
            }
        }
    }

    pub fn copyable_log_text(&self) -> String {
        let Ok(st) = self.state.lock() else {
            return String::new();
        };
        st.logs
            .iter()
            .map(|e| format!("{} · [{}] {}", e.ts, e.tag, e.text))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn pump_child_output<F: FnMut(String) + Send + 'static>(mut child: Child, on_line: F) -> i32 {
    let cb = Arc::new(Mutex::new(on_line));
    let mut handles = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        let cb1 = Arc::clone(&cb);
        handles.push(thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Ok(mut f) = cb1.lock() {
                    f(line);
                }
            }
        }));
    }
    if let Some(stderr) = child.stderr.take() {
        let cb2 = Arc::clone(&cb);
        handles.push(thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if let Ok(mut f) = cb2.lock() {
                    f(line);
                }
            }
        }));
    }
    let rc = child
        .wait()
        .map(|s| s.code().unwrap_or(-1))
        .unwrap_or(-1);
    for h in handles {
        let _ = h.join();
    }
    let _ = local_hms();
    rc
}

fn last_line_snippet(text: &str, fallback: &str) -> String {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|l| {
            if l.len() > 120 {
                format!("{}…", &l[..120])
            } else {
                l.to_string()
            }
        })
        .unwrap_or_else(|| fallback.to_string())
}

fn short_path(p: &str) -> String {
    let pb = PathBuf::from(p);
    pb.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string())
}
