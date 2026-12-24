//! Background orchestration: hunting, deploy/serve/tunnel, polling and engine controls.
//! Never blocks the UI thread, and only ends processes this app started.

use crate::chat::Chat;
use crate::config::{
    accelerator_label, preset_by_id, resolve_root_dir, AppSettings, HuntSettings,
};
use crate::hunt::{HuntStatus, HuntTracker};
use crate::net::{self, NetError};
use crate::parsers::{
    file_stamp, last_line_snippet, local_stamp, now_unix, parse_log_line, parse_metrics,
    parse_sessions, parse_usage, EngineMetrics, LogEntry, LogEvent, LogLevel, LogSource,
    SessionInfo, UsageInfo,
};
use crate::process::{
    build_adopt_command, build_deploy_command, build_hunt_command, build_serve_command,
    build_tunnel_command, default_ssh_key, find_external_hunters, find_in_scrubbed_path,
    kill_process_tree, play_lock_chime, resolve_colab, resolve_ssh, resolve_system_python,
    run_capture, spawn_managed, ExternalHunter,
};
use crate::store::{HuntRecord, Store};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

const MAX_LOGS: usize = 4000;
/// One hour at one sample every two seconds.
pub const MAX_SAMPLES: usize = 1800;
const COLAB_TIMEOUT: Duration = Duration::from_secs(60);
const TUNNEL_BACKOFF_S: [u64; 5] = [3, 5, 8, 13, 20];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ServePhase {
    #[default]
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

#[derive(Debug, Clone, Default)]
pub struct ServeState {
    pub phase: ServePhase,
    /// Phase that was running when it failed.
    pub failed_in: ServePhase,
    pub session: Option<String>,
    pub preset_id: Option<String>,
    pub error: Option<String>,
    pub skip_deploy: bool,
    pub tunnel: bool,
    pub started_at: Option<f64>,
    pub launched_at: Option<f64>,
    pub live_at: Option<f64>,
    pub ended_at: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sample {
    pub t: f64,
    pub decode: f32,
    pub prefill: f32,
    pub hbm: f32,
    pub accept: f32,
    pub active: f32,
    pub queued: f32,
}

#[derive(Debug, Clone)]
pub struct Toast {
    pub id: u64,
    pub text: String,
    pub level: LogLevel,
    pub until: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineOp {
    Pause,
    Wake,
    ClearCache,
}

/// Cheap to clone once per frame: the big collections sit behind `Arc`.
#[derive(Debug, Clone, Default)]
pub struct SharedState {
    pub logs: Arc<VecDeque<Arc<LogEntry>>>,
    pub next_id: u64,
    pub hunt: HuntTracker,
    pub hunt_running: bool,
    pub history: Arc<Vec<HuntRecord>>,
    pub usage: UsageInfo,
    pub sessions: Vec<SessionInfo>,
    pub sessions_updated_at: Option<f64>,
    pub sessions_error: Option<String>,
    pub selected_session: Option<String>,
    pub session_action: Option<String>,
    pub refreshing: bool,
    pub serve: ServeState,
    /// An engine answers on the serve port, whoever started it.
    pub live: bool,
    /// Something that is not TrillEngine answers on the serve port.
    pub foreign_server: bool,
    pub metrics: Option<EngineMetrics>,
    pub samples: Arc<VecDeque<Sample>>,
    /// When the engine last did any work.
    pub last_work_at: Option<f64>,
    pub idle_alert: bool,
    pub external: Vec<ExternalHunter>,
    pub toasts: Vec<Toast>,
}

impl SharedState {
    pub fn push_log(&mut self, mut entry: LogEntry) {
        self.next_id += 1;
        entry.id = self.next_id;
        let logs = Arc::make_mut(&mut self.logs);
        if logs.len() >= MAX_LOGS {
            logs.pop_front();
        }
        logs.push_back(Arc::new(entry));
    }

    pub fn toast(&mut self, level: LogLevel, text: impl Into<String>) {
        self.next_id += 1;
        let seconds = match level {
            LogLevel::Error | LogLevel::Warn => 9.0,
            _ => 4.5,
        };
        self.toasts.push(Toast {
            id: self.next_id,
            text: text.into(),
            level,
            until: now_unix() + seconds,
        });
        let excess = self.toasts.len().saturating_sub(4);
        self.toasts.drain(..excess);
    }

    /// The session picked by the user, else the first named one, else any orphan.
    pub fn active_session(&self) -> Option<&SessionInfo> {
        let picked = self.selected_session.as_ref();
        self.sessions
            .iter()
            .find(|s| !s.orphan && Some(&s.name) == picked)
            .or_else(|| self.sessions.iter().find(|s| !s.orphan))
            .or_else(|| self.sessions.first())
    }

    pub fn push_sample(&mut self, s: Sample) {
        let samples = Arc::make_mut(&mut self.samples);
        if samples.len() >= MAX_SAMPLES {
            samples.pop_front();
        }
        samples.push_back(s);
    }

    /// Hours of compute units left at the current burn rate.
    pub fn runway_hours(&self) -> Option<f64> {
        let rate = self.usage.rate.filter(|r| *r > 0.0)?;
        Some(self.usage.balance? / rate)
    }
}

pub struct Tools {
    pub root: PathBuf,
    pub scripts: PathBuf,
    pub python: String,
    pub colab: String,
    pub ssh: String,
}

impl Tools {
    pub fn resolve() -> Self {
        let root = resolve_root_dir();
        Self {
            scripts: root.join("scripts"),
            root,
            python: resolve_system_python(),
            colab: resolve_colab(),
            ssh: resolve_ssh(),
        }
    }
}

pub struct Controller {
    state: Mutex<SharedState>,
    settings: Mutex<AppSettings>,
    pub chat: Chat,
    pub tools: Tools,
    pub store: Store,
    /// Sample-data mode: nothing is spawned, polled or written.
    pub offline: bool,
    ctx: egui::Context,
    stop_all: AtomicBool,
    refresh_busy: AtomicBool,
    hunt_busy: AtomicBool,
    hunt_stopped: AtomicBool,
    hunt_pid: AtomicU32,
    /// Bumped on every start and stop; pipeline threads quit once theirs is stale.
    serve_epoch: AtomicU64,
    serve_pids: Mutex<Vec<u32>>,
}

fn guard<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Controller {
    pub fn new(
        ctx: egui::Context,
        store: Store,
        settings: AppSettings,
        offline: bool,
    ) -> Arc<Self> {
        Self::with_tools(ctx, store, settings, offline, Tools::resolve())
    }

    pub fn with_tools(
        ctx: egui::Context,
        store: Store,
        settings: AppSettings,
        offline: bool,
        tools: Tools,
    ) -> Arc<Self> {
        let history = if offline {
            Vec::new()
        } else {
            store.load_history()
        };
        let ctrl = Arc::new(Self {
            state: Mutex::new(SharedState {
                history: Arc::new(history),
                ..SharedState::default()
            }),
            settings: Mutex::new(settings),
            chat: Chat::new(ctx.clone()),
            tools,
            store,
            offline,
            ctx,
            stop_all: AtomicBool::new(false),
            refresh_busy: AtomicBool::new(false),
            hunt_busy: AtomicBool::new(false),
            hunt_stopped: AtomicBool::new(false),
            hunt_pid: AtomicU32::new(0),
            serve_epoch: AtomicU64::new(0),
            serve_pids: Mutex::default(),
        });
        if !offline {
            ctrl.log(
                "INIT",
                LogLevel::Muted,
                format!("TrillEngine {} ready", env!("CARGO_PKG_VERSION")),
            );
            ctrl.start_pollers();
        }
        ctrl
    }

    pub fn snapshot(&self) -> SharedState {
        guard(&self.state).clone()
    }

    /// Change shared state and repaint.
    pub fn with<R>(&self, f: impl FnOnce(&mut SharedState) -> R) -> R {
        let r = f(&mut guard(&self.state));
        self.ctx.request_repaint();
        r
    }

    /// Background work reads this copy, never the UI's own.
    pub fn sync_settings(&self, s: &AppSettings) {
        *guard(&self.settings) = s.clone();
    }

    fn settings(&self) -> AppSettings {
        guard(&self.settings).clone()
    }

    fn port(&self) -> u16 {
        guard(&self.settings).serve_port
    }

    pub fn log(&self, tag: &str, level: LogLevel, text: impl Into<String>) {
        self.with(|st| st.push_log(LogEntry::system(tag, level, text)));
    }

    pub fn toast(&self, level: LogLevel, text: impl Into<String>) {
        self.with(|st| st.toast(level, text));
    }

    /// Say it in the log and in a toast.
    fn announce(&self, tag: &str, level: LogLevel, text: impl Into<String>) {
        let text = text.into();
        self.with(|st| {
            st.push_log(LogEntry::system(tag, level, text.clone()));
            st.toast(level, text);
        });
    }

    fn attention(&self) {
        self.ctx
            .send_viewport_cmd(egui::ViewportCommand::RequestUserAttention(
                egui::UserAttentionType::Critical,
            ));
    }

    fn spawn(self: &Arc<Self>, name: &str, f: impl FnOnce(Arc<Self>) + Send + 'static) {
        if self.offline {
            return;
        }
        let me = Arc::clone(self);
        let spawned = thread::Builder::new()
            .name(name.into())
            .spawn(move || f(me));
        if let Err(e) = spawned {
            self.log("ERR", LogLevel::Error, format!("Could not start a worker thread: {e}"));
        }
    }

    /// Sleep in short steps. Returns `false` as soon as `keep_going` does.
    fn nap(&self, total: Duration, keep_going: impl Fn() -> bool) -> bool {
        let end = Instant::now() + total;
        while Instant::now() < end {
            if !keep_going() || self.stop_all.load(Ordering::Relaxed) {
                return false;
            }
            thread::sleep(Duration::from_millis(100));
        }
        keep_going() && !self.stop_all.load(Ordering::Relaxed)
    }

    // ------------------------------------------------------------------
    // Polling
    // ------------------------------------------------------------------

    fn start_pollers(self: &Arc<Self>) {
        self.spawn("trill-colab-poll", |c| loop {
            c.refresh_blocking();
            // Each refresh starts two Python processes, so ease off when nothing is running.
            let busy = c.with(|st| !st.sessions.is_empty() || st.hunt_running);
            let every = Duration::from_secs(if busy { 30 } else { 90 });
            if !c.nap(every, || true) {
                return;
            }
        });
        self.spawn("trill-engine-poll", |c| loop {
            c.poll_engine();
            if !c.nap(Duration::from_secs(2), || true) {
                return;
            }
        });
    }

    pub fn refresh(self: &Arc<Self>) {
        self.spawn("trill-refresh", |c| c.refresh_blocking());
    }

    fn colab(&self, args: &[&str]) -> std::io::Result<crate::process::Captured> {
        let argv: Vec<String> = std::iter::once(self.tools.colab.as_str())
            .chain(args.iter().copied())
            .map(str::to_string)
            .collect();
        run_capture(&argv, COLAB_TIMEOUT)
    }

    fn refresh_blocking(&self) {
        if self.refresh_busy.swap(true, Ordering::AcqRel) {
            return;
        }
        self.with(|st| st.refreshing = true);
        let (usage, sessions) = thread::scope(|s| {
            let usage = s.spawn(|| self.colab(&["usage"]));
            let sessions = self.colab(&["sessions"]);
            (usage.join(), sessions)
        });
        let now = now_unix();
        self.with(|st| {
            let usage = usage.unwrap_or_else(|_| Err(std::io::Error::other("worker failed")));
            match usage.map(|out| (parse_usage(&out.text), out.text)) {
                Ok((parsed, _)) if parsed.ok => {
                    st.usage = UsageInfo {
                        updated_at: Some(now),
                        ..parsed
                    }
                }
                Ok((_, text)) => {
                    st.usage.ok = false;
                    st.usage.error = Some(last_line_snippet(&text, "no balance in the reply"));
                }
                Err(e) => {
                    st.usage.ok = false;
                    st.usage.error = Some(format!("colab usage: {e}"));
                }
            }
            match sessions {
                Ok(out) if out.success => {
                    st.sessions = parse_sessions(&out.text);
                    st.sessions_error = None;
                    st.sessions_updated_at = Some(now);
                }
                Ok(out) => {
                    st.sessions_error = Some(last_line_snippet(&out.text, "colab sessions failed"))
                }
                Err(e) => st.sessions_error = Some(format!("colab sessions: {e}")),
            }
            st.refreshing = false;
        });
        self.refresh_busy.store(false, Ordering::Release);
    }

    fn poll_engine(&self) {
        let port = self.port();
        let timeout = Duration::from_millis(1500);
        let reply = net::request("GET", "/metrics", port, None, timeout);
        let answered = !matches!(reply, Err(NetError::Offline));
        // Our own tunnel accepts connections before the engine is up and then drops them, so
        // only a complete HTTP reply counts as somebody else's server.
        let http = reply.is_ok();
        let metrics = reply.ok().filter(|r| r.ok()).and_then(|r| parse_metrics(&r.body));
        // A busy engine can miss one metrics call; `/health` settles whether it is still there.
        let live = metrics.is_some()
            || (answered
                && net::request("GET", "/health", port, None, timeout)
                    .is_ok_and(|r| r.ok() && r.body.contains("model_id")));
        let now = now_unix();
        let idle_limit = self.settings().idle_alert_min as f64 * 60.0;

        let mut went_live = false;
        let mut went_idle = None;
        self.with(|st| {
            st.foreign_server = http && !live && !st.serve.phase.is_active();
            went_live = live && !st.live;
            if live != st.live {
                st.live = live;
                st.last_work_at = live.then_some(now);
                st.idle_alert = false;
            }
            if went_live && st.serve.phase == ServePhase::Launching {
                st.serve.phase = ServePhase::Serving;
                st.serve.live_at = Some(now);
            }
            if !live {
                st.metrics = None;
            }
            if let Some(m) = metrics {
                let worked = m.active_requests > 0
                    || st.metrics.as_ref().is_none_or(|p| {
                        p.total_requests != m.total_requests
                            || p.total_generated_tokens != m.total_generated_tokens
                    });
                if worked {
                    st.last_work_at = Some(now);
                    st.idle_alert = false;
                }
                st.push_sample(Sample {
                    t: now,
                    decode: m.decode_tok_s as f32,
                    prefill: m.prefill_tok_s as f32,
                    hbm: m.hbm_used_gib as f32,
                    accept: m.spec_accept_pct as f32,
                    active: m.active_requests as f32,
                    queued: m.queued_requests as f32,
                });
                st.metrics = Some(m);
            }
            let quiet = st.last_work_at.map_or(0.0, |t| now - t);
            if live && idle_limit > 0.0 && quiet >= idle_limit && !st.idle_alert {
                st.idle_alert = true;
                went_idle = Some(quiet / 60.0);
            }
        });
        if went_live {
            self.announce(
                "OK",
                LogLevel::Ok,
                format!("Engine is live at http://127.0.0.1:{port}/v1"),
            );
            self.attention();
        }
        if let Some(min) = went_idle {
            self.announce(
                "IDLE",
                LogLevel::Warn,
                format!("No requests for {min:.0} minutes, and the session is still billing"),
            );
            self.attention();
        }
    }

    // ------------------------------------------------------------------
    // Hunting
    // ------------------------------------------------------------------

    /// `force` starts even when a hunter launched elsewhere is running.
    pub fn start_hunt(self: &Arc<Self>, targets: Vec<String>, race: bool, force: bool) {
        if self.offline {
            return;
        }
        if self.hunt_busy.swap(true, Ordering::AcqRel) {
            self.toast(LogLevel::Warn, "A hunt is already running");
            return;
        }
        self.hunt_stopped.store(false, Ordering::Release);
        self.spawn("trill-hunt", move |c| {
            let locked = c.run_hunt(targets, race, force);
            c.hunt_pid.store(0, Ordering::Release);
            c.with(|st| st.hunt_running = false);
            c.hunt_busy.store(false, Ordering::Release);
            if c.stop_all.load(Ordering::Relaxed) {
                return;
            }
            c.refresh_blocking();
            let s = c.settings();
            if let Some(session) = locked.filter(|_| s.auto_serve) {
                c.start_serve(session, s.preset, false);
            }
        });
    }

    /// Runs one hunt to its end and returns the locked session, if any.
    fn run_hunt(
        self: &Arc<Self>,
        targets: Vec<String>,
        race: bool,
        force: bool,
    ) -> Option<String> {
        let settings: HuntSettings = self.settings().hunt.normalize();
        let t = &self.tools;
        let (argv, mode, ordered) =
            match build_hunt_command(&t.python, &t.scripts, &targets, race, settings) {
                Ok(v) => v,
                Err(e) => {
                    self.announce("ERR", LogLevel::Error, e);
                    return None;
                }
            };
        // Shown right away; looking for other hunters takes about a second.
        let tracker = HuntTracker::start(&mode, ordered.clone(), settings, now_unix());
        self.with(|st| {
            st.external.clear();
            st.hunt = tracker;
            st.hunt_running = true;
        });
        if !force {
            let external = find_external_hunters(&[]);
            if !external.is_empty() {
                self.with(|st| {
                    st.push_log(LogEntry::system(
                        "WARN",
                        LogLevel::Warn,
                        format!(
                            "{} is already running outside this app (PID {}). Left it alone.",
                            external[0].script, external[0].pid
                        ),
                    ));
                    st.external = external;
                    st.hunt = HuntTracker::default();
                });
                return None;
            }
        }
        let child = match spawn_managed(&argv, &t.root) {
            Ok(c) => c,
            Err(e) => {
                self.with(|st| st.hunt = HuntTracker::default());
                self.announce("ERR", LogLevel::Error, format!("Could not start the hunter: {e}"));
                return None;
            }
        };
        let pid = child.id();
        self.hunt_pid.store(pid, Ordering::Release);
        let label = ordered
            .iter()
            .map(|k| accelerator_label(k))
            .collect::<Vec<_>>()
            .join(", ");
        self.log(
            "INIT",
            LogLevel::Info,
            format!("Hunting {label}, up to {} cycles (PID {pid})", settings.max_cycles),
        );
        // Stop may have been pressed while the external-hunter check was still running.
        if self.hunt_stopped.load(Ordering::Acquire) {
            kill_process_tree(pid);
        }

        let c = Arc::clone(self);
        let rc = pump_output(child, move |line| {
            let Some(entry) = parse_log_line(&line, LogSource::Hunt) else {
                return;
            };
            let locked = entry.event == Some(LogEvent::Lock);
            c.with(|st| {
                st.hunt.observe(&entry, now_unix());
                st.push_log(entry);
            });
            if locked {
                c.attention();
                if c.settings().hunt.beep_on_lock {
                    play_lock_chime();
                }
            }
        });

        let stopped = self.hunt_stopped.load(Ordering::Acquire);
        let (record, status, line, locked) = self.with(|st| {
            let now = now_unix();
            st.hunt.finish(rc, stopped, now);
            let record = st.hunt.to_record(local_stamp());
            Arc::make_mut(&mut st.history).insert(0, record.clone());
            let line = format!("{}. {}", st.hunt.headline(now), st.hunt.subline(now));
            let locked = match st.hunt.status {
                HuntStatus::Locked => st.hunt.locked_session.clone(),
                _ => None,
            };
            (record, st.hunt.status, line, locked)
        });
        let (tag, level) = match status {
            HuntStatus::Locked => ("OK", LogLevel::Ok),
            HuntStatus::Exhausted => ("WARN", LogLevel::Warn),
            HuntStatus::Failed => ("ERR", LogLevel::Error),
            _ => ("SYS", LogLevel::Muted),
        };
        self.announce(tag, level, line);
        if let Err(e) = self.store.append_history(&record) {
            self.log("WARN", LogLevel::Warn, format!("Could not save hunt history: {e}"));
        }
        locked
    }

    pub fn stop_hunt(self: &Arc<Self>) {
        if !self.hunt_busy.load(Ordering::Acquire) {
            return;
        }
        self.hunt_stopped.store(true, Ordering::Release);
        let pid = self.hunt_pid.load(Ordering::Acquire);
        self.log("SYS", LogLevel::Muted, "Stopping the hunter");
        self.spawn("trill-hunt-stop", move |_| kill_process_tree(pid));
    }

    pub fn dismiss_external(&self) {
        self.with(|st| st.external.clear());
    }

    // ------------------------------------------------------------------
    // Deploy, serve and tunnel
    // ------------------------------------------------------------------

    pub fn start_serve(self: &Arc<Self>, session: String, preset_id: String, skip_deploy: bool) {
        if self.offline || session.is_empty() || session == "?" {
            return;
        }
        let port = self.port();
        let (active, live) = self.with(|st| (st.serve.phase.is_active(), st.live));
        let blocker = if active {
            Some("Already deploying or serving. Stop that first.".to_string())
        } else if live {
            Some(format!("An engine is already answering on :{port}."))
        } else if net::port_in_use(port) {
            Some(format!(
                "Port {port} is taken by another program. Close it, or change the port in Settings."
            ))
        } else {
            None
        };
        if let Some(msg) = blocker {
            self.announce("WARN", LogLevel::Warn, msg);
            return;
        }
        let epoch = self.serve_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let now = now_unix();
        self.with(|st| {
            st.serve = ServeState {
                phase: if skip_deploy {
                    ServePhase::Launching
                } else {
                    ServePhase::Deploying
                },
                session: Some(session.clone()),
                preset_id: Some(preset_id.clone()),
                skip_deploy,
                started_at: Some(now),
                launched_at: skip_deploy.then_some(now),
                ..ServeState::default()
            };
        });
        self.spawn("trill-serve", move |c| {
            c.run_serve(epoch, session, &preset_id, skip_deploy, port)
        });
    }

    fn serve_current(&self, epoch: u64) -> bool {
        self.serve_epoch.load(Ordering::Acquire) == epoch
    }

    fn run_serve(
        self: &Arc<Self>,
        epoch: u64,
        session: String,
        preset_id: &str,
        skip_deploy: bool,
        port: u16,
    ) {
        let t = &self.tools;
        let preset = preset_by_id(preset_id);
        if !skip_deploy {
            self.log("DEPLOY", LogLevel::Info, format!("Installing trill-engine on {session}"));
            let cmd = build_deploy_command(&t.python, &t.scripts, &session);
            let rc = self.run_child(epoch, cmd, LogSource::Deploy);
            if rc != 0 {
                self.serve_fail(epoch, format!("Deploy failed with exit code {rc}"));
                return;
            }
            self.log("DEPLOY", LogLevel::Ok, "Installed");
        }
        if !self.serve_current(epoch) {
            return;
        }
        self.with(|st| {
            st.serve.phase = ServePhase::Launching;
            st.serve.launched_at = Some(now_unix());
        });
        self.log("SERVE", LogLevel::Info, format!("Starting {} on {session}", preset.label));

        let cmd = build_serve_command(&t.python, &t.scripts, &session, preset, port);
        self.spawn("trill-serve-remote", move |c| {
            let rc = c.run_child(epoch, cmd, LogSource::Serve);
            c.serve_fail(epoch, format!("The engine exited with code {rc}"));
        });
        self.spawn("trill-tunnel", move |c| c.run_tunnel(epoch, &session, port));
    }

    fn run_tunnel(self: &Arc<Self>, epoch: u64, session: &str, port: u16) {
        let on_path = find_in_scrubbed_path(&["colab.exe", "colab"]).is_some();
        let key = default_ssh_key();
        let mut quick_failures = 0;
        while self.serve_current(epoch) {
            self.log("TUNNEL", LogLevel::Info, format!("Forwarding :{port} to {session}"));
            self.with(|st| st.serve.tunnel = true);
            let cmd = build_tunnel_command(
                &self.tools.ssh,
                &self.tools.colab,
                session,
                port,
                on_path,
                key.as_deref(),
            );
            let opened = Instant::now();
            let rc = self.run_child(epoch, cmd, LogSource::Tunnel);
            if !self.serve_current(epoch) {
                return;
            }
            self.with(|st| st.serve.tunnel = false);
            // A tunnel that held for a while and dropped deserves a fresh set of retries.
            if opened.elapsed() > Duration::from_secs(60) {
                quick_failures = 0;
            }
            let Some(wait) = TUNNEL_BACKOFF_S.get(quick_failures) else {
                self.serve_fail(epoch, "The tunnel keeps failing to connect".into());
                return;
            };
            quick_failures += 1;
            self.log(
                "TUNNEL",
                LogLevel::Warn,
                format!("Tunnel dropped (exit code {rc}), reconnecting in {wait}s"),
            );
            if !self.nap(Duration::from_secs(*wait), || self.serve_current(epoch)) {
                return;
            }
        }
    }

    /// Run a pipeline child, logging its output, until it exits or the pipeline is stopped.
    fn run_child(self: &Arc<Self>, epoch: u64, argv: Vec<String>, source: LogSource) -> i32 {
        let child = match spawn_managed(&argv, &self.tools.root) {
            Ok(c) => c,
            Err(e) => {
                self.log("ERR", LogLevel::Error, format!("Could not start {}: {e}", argv[0]));
                return -1;
            }
        };
        let pid = child.id();
        guard(&self.serve_pids).push(pid);
        // Stop drains the list after bumping the epoch, so a child registered late is ours to end.
        if !self.serve_current(epoch) {
            kill_process_tree(pid);
        }
        let c = Arc::clone(self);
        let rc = pump_output(child, move |line| {
            if let Some(entry) = parse_log_line(&line, source) {
                c.with(|st| st.push_log(entry));
            }
        });
        guard(&self.serve_pids).retain(|p| *p != pid);
        rc
    }

    fn end_serve_children(&self) {
        let pids = std::mem::take(&mut *guard(&self.serve_pids));
        for pid in pids {
            kill_process_tree(pid);
        }
    }

    fn serve_fail(&self, epoch: u64, msg: String) {
        // Only the first failure of the current pipeline counts.
        if self
            .serve_epoch
            .compare_exchange(epoch, epoch + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        self.with(|st| {
            st.serve.failed_in = st.serve.phase;
            st.serve.phase = ServePhase::Failed;
            st.serve.error = Some(msg.clone());
            st.serve.tunnel = false;
            st.serve.ended_at = Some(now_unix());
        });
        self.announce("ERR", LogLevel::Error, msg);
        self.end_serve_children();
    }

    pub fn stop_serve(self: &Arc<Self>) {
        self.serve_epoch.fetch_add(1, Ordering::AcqRel);
        let was_active = self.with(|st| std::mem::take(&mut st.serve).phase.is_active());
        if was_active {
            self.log("SERVE", LogLevel::Muted, "Stopped serving and closed the tunnel");
        }
        self.spawn("trill-serve-stop", |c| c.end_serve_children());
    }

    pub fn engine_op(self: &Arc<Self>, op: EngineOp) {
        let port = self.port();
        self.spawn("trill-engine-op", move |c| {
            let (path, done) = match op {
                EngineOp::Pause => ("/pause", "Engine paused"),
                EngineOp::Wake => ("/wake", "Engine resumed"),
                EngineOp::ClearCache => ("/v1/cache/clear", "Prefix cache cleared"),
            };
            match net::request("POST", path, port, Some("{}"), Duration::from_secs(20)) {
                Ok(r) if r.ok() => c.announce("SERVE", LogLevel::Ok, done),
                Ok(r) => c.announce("ERR", LogLevel::Error, format!("{path}: {}", r.error_text())),
                Err(e) => c.announce("ERR", LogLevel::Error, format!("{path}: {e}")),
            }
            c.poll_engine();
        });
    }

    // ------------------------------------------------------------------
    // Colab sessions
    // ------------------------------------------------------------------

    /// Run one session command at a time, then refresh the list.
    fn session_task(
        self: &Arc<Self>,
        label: String,
        task: impl FnOnce(&Arc<Self>) -> Result<String, String> + Send + 'static,
    ) {
        let busy = self.with(|st| {
            let busy = st.session_action.is_some();
            if !busy {
                st.session_action = Some(label);
            }
            busy
        });
        if busy {
            self.toast(LogLevel::Warn, "Another session change is still running");
            return;
        }
        self.spawn("trill-session", move |c| {
            match task(&c) {
                Ok(msg) => c.announce("OK", LogLevel::Ok, msg),
                Err(msg) => c.announce("ERR", LogLevel::Error, msg),
            }
            c.with(|st| st.session_action = None);
            c.refresh_blocking();
        });
    }

    pub fn stop_session(self: &Arc<Self>, session: String) {
        if self.offline || session.is_empty() || session == "?" {
            return;
        }
        if self.with(|st| st.serve.session.as_ref() == Some(&session)) {
            self.stop_serve();
        }
        self.session_task(format!("Stopping {session}"), move |c| {
            match c.colab(&["stop", "-s", &session]) {
                Ok(o) if o.success => Ok(format!("{session} stopped, billing ended")),
                Ok(o) => Err(format!(
                    "Could not stop {session}: {}",
                    last_line_snippet(&o.text, "unknown error")
                )),
                Err(e) => Err(format!("Could not stop {session}: {e}")),
            }
        });
    }

    pub fn adopt_session(self: &Arc<Self>, accelerator: String, name: String) {
        if self.offline {
            return;
        }
        self.session_task(format!("Adopting {name}"), move |c| {
            let t = &c.tools;
            let cmd = build_adopt_command(&t.python, &t.scripts, &accelerator, &name);
            match run_capture(&cmd, Duration::from_secs(90)) {
                Ok(o) if o.success => Ok(format!("{name} adopted, ready to deploy")),
                Ok(o) => Err(format!(
                    "Could not adopt it: {}",
                    last_line_snippet(&o.text, "unknown error")
                )),
                Err(e) => Err(format!("Could not adopt it: {e}")),
            }
        });
    }

    // ------------------------------------------------------------------
    // Log and shutdown
    // ------------------------------------------------------------------

    pub fn clear_logs(&self) {
        self.with(|st| st.logs = Arc::default());
    }

    pub fn save_log(&self, text: &str) {
        match self.store.save_log(&file_stamp(), text) {
            Ok(path) => self.toast(LogLevel::Ok, format!("Saved to {}", path.display())),
            Err(e) => self.toast(LogLevel::Error, format!("Could not save the log: {e}")),
        }
    }

    pub fn shutdown(&self) {
        if self.stop_all.swap(true, Ordering::AcqRel) {
            return;
        }
        self.chat.stop();
        self.hunt_stopped.store(true, Ordering::Release);
        self.serve_epoch.fetch_add(1, Ordering::AcqRel);
        kill_process_tree(self.hunt_pid.swap(0, Ordering::AcqRel));
        self.end_serve_children();
    }
}

pub fn log_text<'a>(entries: impl Iterator<Item = &'a Arc<LogEntry>>) -> String {
    entries
        .map(|e| format!("{} [{}] {}", e.ts, e.tag, e.text))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Feed both output streams to `on_line`, one line at a time, and return the exit code.
fn pump_output<F: FnMut(String) + Send>(mut child: Child, on_line: F) -> i32 {
    let sink = Mutex::new(on_line);
    let read = |pipe: Option<Box<dyn Read + Send>>| {
        let Some(pipe) = pipe else { return };
        let mut reader = BufReader::new(pipe);
        let mut raw = Vec::new();
        // Read bytes, not strings: one stray non-UTF-8 byte must not end the log.
        while matches!(reader.read_until(b'\n', &mut raw), Ok(n) if n > 0) {
            let line = String::from_utf8_lossy(&raw).trim_end().to_string();
            raw.clear();
            (guard(&sink))(line);
        }
    };
    let out = child.stdout.take().map(|p| Box::new(p) as Box<dyn Read + Send>);
    let err = child.stderr.take().map(|p| Box::new(p) as Box<dyn Read + Send>);
    thread::scope(|s| {
        s.spawn(|| read(out));
        s.spawn(|| read(err));
        child.wait().ok().and_then(|st| st.code()).unwrap_or(-1)
    })
}
