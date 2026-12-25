//! Live model of a running hunt, rebuilt from structured `__TRILL_EVENT__:` JSONL or
//! legacy hunter log lines.
//!
//! Every target gets its own lane with its own cycle, backoff, circuit state and attempt
//! history, because a race runs all of them at once on independent timers.

use crate::config::{accelerator_label, HuntSettings, WorkloadPreset, ACCELERATORS};
use crate::parsers::{human_duration, local_weekday, now_unix, LogEntry, LogEvent};
use crate::store::HuntRecord;

/// Lightweight offline ROI ranking entry matching `trill.autopilot` economics.
#[derive(Debug, Clone, PartialEq)]
pub struct RoiRecommendation {
    pub key: &'static str,
    pub label: &'static str,
    pub fits: bool,
    pub tokens_per_cu: f32,
    pub est_cu_per_hr: f32,
    pub is_training: bool,
}

impl RoiRecommendation {
    pub fn unit_label(&self) -> &'static str {
        if self.is_training {
            "trn/CU"
        } else {
            "tok/CU"
        }
    }

    pub fn format_short(&self) -> String {
        if !self.fits {
            return format!("{}: OOM", self.label);
        }
        let val = if self.tokens_per_cu >= 1_000_000.0 {
            format!("{:.2}M", self.tokens_per_cu / 1_000_000.0)
        } else if self.tokens_per_cu >= 1_000.0 {
            format!("{:.0}K", self.tokens_per_cu / 1_000.0)
        } else {
            format!("{:.0}", self.tokens_per_cu)
        };
        format!("{} · {} {}", self.label, val, self.unit_label())
    }
}

/// Rank all 7 Colab accelerators by estimated tokens/CU for the chosen workload preset.
pub fn rank_roi_for_workload(preset: WorkloadPreset) -> Vec<RoiRecommendation> {
    let min_gib = preset.min_device_gib();
    let is_train = preset.is_training();
    let scale = preset.throughput_scale();
    let mut rows: Vec<RoiRecommendation> = ACCELERATORS
        .iter()
        .map(|acc| {
            // T4 host RAM (12.7 GiB) cannot offload 95B MoE cold experts.
            let fits = if matches!(preset, WorkloadPreset::Moe95BA7B) && acc.key == "t4" {
                false
            } else {
                acc.memory_gib >= min_gib
            };
            let tps = if is_train {
                // Scale training tokens/s loosely by peak BF16 TFLOPS relative to v6e1 baseline
                (acc.bf16_tflops / 918.0) * 100.0 * scale
            } else {
                acc.expected_tok_s * scale
            };
            let tok_per_cu = if fits {
                tps * (3600.0 / acc.est_cu_per_hr.max(1e-6))
            } else {
                0.0
            };
            RoiRecommendation {
                key: acc.key,
                label: acc.label,
                fits,
                tokens_per_cu: tok_per_cu,
                est_cu_per_hr: acc.est_cu_per_hr,
                is_training: is_train,
            }
        })
        .collect();
    rows.sort_by(|a, b| {
        b.fits
            .cmp(&a.fits)
            .then_with(|| {
                b.tokens_per_cu
                    .partial_cmp(&a.tokens_per_cu)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    rows
}

fn format_roi_badge(meta: &serde_json::Value) -> Option<String> {
    let rec = meta.get("recommended_target")?.as_str()?;
    let label = accelerator_label(rec);
    let obj = meta
        .get("objective")
        .and_then(|x| x.as_str())
        .unwrap_or("max_roi_per_cu");
    if let Some(wr) = meta.get("winner_roi") {
        if let Some(trn) = wr
            .get("train_tokens_per_cu")
            .and_then(|x| x.as_f64())
            .filter(|v| *v > 0.0)
        {
            return Some(format!("{label} · {:.0}K trn/CU ({obj})", trn / 1000.0));
        }
        if let Some(tok) = wr
            .get("tok_per_cu")
            .and_then(|x| x.as_f64())
            .filter(|v| *v > 0.0)
        {
            return Some(format!("{label} · {:.0}K tok/CU ({obj})", tok / 1000.0));
        }
        if let Some(tsc) = wr
            .get("tok_s_per_cu")
            .and_then(|x| x.as_f64())
            .filter(|v| *v > 0.0)
        {
            return Some(format!("{label} · {tsc:.1} tok/s/CU ({obj})"));
        }
    }
    Some(format!("{label} ({obj})"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HuntStatus {
    #[default]
    Idle,
    Running,
    Locked,
    Exhausted,
    Stopped,
    BudgetBlocked,
    AuthExpired,
    Failed,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HuntPhase {
    #[default]
    Starting,
    Requesting,
    Waiting,
    Verifying,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Pending,
    Refused,
    TimedOut,
    Granted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attempt {
    pub cycle: u32,
    pub hour: u8,
    pub outcome: Outcome,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Lane {
    pub key: String,
    pub cycle: u32,
    pub phase: HuntPhase,
    /// Backoff the hunter will use after the next refusal.
    pub wait_secs: u32,
    pub wait_until: Option<f64>,
    /// Last HTTP status the allocator answered with.
    pub last_http: Option<String>,
    /// Last classified error (e.g. `capacity_denied`, `quota_exhausted`, `rate_limited`).
    pub error_class: Option<String>,
    /// Circuit breaker state: `"closed"`, `"open"`, or `"half_open"`.
    pub circuit_state: String,
    /// The TPU that is running already, while it keeps this target from being asked for.
    pub blocked_by: Option<String>,
    pub attempts: Vec<Attempt>,
}

impl Lane {
    pub(crate) fn new(key: String, wait_secs: u32) -> Self {
        Self {
            key,
            cycle: 0,
            phase: HuntPhase::Starting,
            wait_secs,
            wait_until: None,
            last_http: None,
            error_class: None,
            circuit_state: "closed".into(),
            blocked_by: None,
            attempts: Vec::new(),
        }
    }

    pub fn remaining(&self, now: f64) -> Option<u32> {
        self.wait_until.map(|t| (t - now).ceil().max(0.0) as u32)
    }

    fn settle(&mut self, outcome: Outcome) {
        if let Some(a) = self.attempts.last_mut() {
            if a.outcome == Outcome::Pending {
                a.outcome = outcome;
            }
        }
    }

    /// The machine is there, maybe after its request had been given up for lost.
    fn grant(&mut self) {
        if let Some(a) = self.attempts.last_mut() {
            a.outcome = Outcome::Granted;
        }
    }

    /// The request was turned down without a look for a machine, so it was no try.
    fn unsettle(&mut self) {
        if self.attempts.last().is_some_and(|a| a.outcome == Outcome::Pending) {
            self.attempts.pop();
        }
    }

    /// Short state for a target card.
    pub fn status(&self, now: f64) -> String {
        if let Some(tpu) = &self.blocked_by {
            return format!("Waits for TPU {tpu} to end");
        }
        if self.circuit_state == "open" && self.phase == HuntPhase::Waiting {
            return match self.remaining(now) {
                Some(s) if s > 0 => format!("Circuit open ({s}s)"),
                _ => "Circuit probing".into(),
            };
        }
        match self.phase {
            HuntPhase::Starting => "Starting".into(),
            HuntPhase::Requesting => format!("Try {}: asking Colab", self.cycle),
            HuntPhase::Waiting => match self.remaining(now) {
                Some(s) if self.cycle == 0 => format!("First try in {s}s"),
                Some(s) if s > 0 => format!("Try {} refused, next in {s}s", self.cycle),
                _ => format!("Try {} refused, retrying", self.cycle),
            },
            HuntPhase::Verifying => "Granted, checking".into(),
            HuntPhase::Done => match self.attempts.last().map(|a| a.outcome) {
                Some(Outcome::Granted) => "Granted".into(),
                _ => format!("Ended after {} tries", self.attempts.len()),
            },
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct HuntTracker {
    /// `v6e1` for the dedicated hunter, `apex` for the race hunter; their backoffs differ.
    pub mode: String,
    pub settings: HuntSettings,
    pub status: HuntStatus,
    pub lanes: Vec<Lane>,
    pub started_at: Option<f64>,
    pub ended_at: Option<f64>,
    pub locked_session: Option<String>,
    pub locked_key: Option<String>,
    pub max_cycles: u32,
    pub exhausted: bool,
    pub returncode: Option<i32>,
    /// True once structured `__TRILL_EVENT__:` lines arrive so legacy text lines don't double-count.
    pub seen_events: bool,
    pub hw_verified: Option<bool>,
    pub hw_summary: Option<String>,
    pub budget_blocked_reason: Option<String>,
    pub remediation: Option<String>,
    pub stopped_losers: Vec<String>,
    pub reconciled_orphans: Vec<String>,
    /// Recommended target key emitted by `hunt_apex.py --auto-target` (`strategy_plan`).
    pub recommended_roi_target: Option<String>,
    /// Compact ROI summary string emitted on `strategy_plan` or `hunt_locked`.
    pub winner_roi_summary: Option<String>,
}

impl HuntTracker {
    pub fn start(mode: &str, targets: Vec<String>, settings: HuntSettings, now: f64) -> Self {
        Self {
            mode: mode.to_string(),
            settings,
            status: HuntStatus::Running,
            lanes: targets
                .into_iter()
                .map(|t| Lane::new(t, settings.wait))
                .collect(),
            started_at: Some(now),
            max_cycles: settings.max_cycles,
            ..Self::default()
        }
    }

    pub fn lane(&self, key: &str) -> Option<&Lane> {
        self.lanes.iter().find(|l| l.key == key)
    }

    fn lane_for(&mut self, entry: &LogEntry) -> Option<&mut Lane> {
        let idx = match &entry.key {
            Some(k) => self.lanes.iter().position(|l| &l.key == k)?,
            None => 0,
        };
        self.lanes.get_mut(idx)
    }

    pub fn observe(&mut self, entry: &LogEntry, now: f64) {
        let Some(ev) = entry.event else {
            return;
        };
        if entry.from_event {
            self.seen_events = true;
        } else if self.seen_events
            && matches!(
                ev,
                LogEvent::Cycle
                    | LogEvent::Fail
                    | LogEvent::Timeout
                    | LogEvent::Alloc
                    | LogEvent::Lock
                    | LogEvent::Exhausted
                    | LogEvent::JaxOk
            )
        {
            // Structured events already updated state losslessly; skip legacy text mirrors.
            return;
        }

        let single = self.mode == "v6e1";
        let settings = self.settings;
        if let Some(mc) = entry.max_cycles.filter(|m| *m > 0) {
            self.max_cycles = mc;
        }
        match ev {
            LogEvent::Lock => {
                self.status = HuntStatus::Locked;
                self.locked_session = entry.session.clone();
                self.locked_key = entry
                    .key
                    .clone()
                    .or_else(|| self.locked_key.clone())
                    .or_else(|| self.lanes.first().map(|l| l.key.clone()));
                if let Some(v) = &entry.structured {
                    if let Some(arr) = v.get("stopped_losers").and_then(|x| x.as_array()) {
                        self.stopped_losers = arr
                            .iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect();
                    }
                    if let Some(arr) = v.get("reconciled_orphans").and_then(|x| x.as_array()) {
                        self.reconciled_orphans = arr
                            .iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect();
                    }
                    if let Some(meta) = v.get("roi_metadata") {
                        if let Some(rec) = meta.get("recommended_target").and_then(|x| x.as_str()) {
                            self.recommended_roi_target = Some(rec.to_string());
                        }
                        self.winner_roi_summary = format_roi_badge(meta);
                    }
                }
                self.close_lanes(now);
                return;
            }
            LogEvent::StrategyPlan => {
                if let Some(meta) = entry.structured.as_ref().and_then(|v| v.get("roi_metadata")) {
                    if let Some(rec) = meta.get("recommended_target").and_then(|x| x.as_str()) {
                        self.recommended_roi_target = Some(rec.to_string());
                    }
                    self.winner_roi_summary = format_roi_badge(meta);
                }
                return;
            }
            LogEvent::Exhausted => {
                self.exhausted = true;
                self.close_lanes(now);
                return;
            }
            LogEvent::BudgetBlocked => {
                self.status = HuntStatus::BudgetBlocked;
                self.budget_blocked_reason = Some(entry.text.clone());
                self.close_lanes(now);
                return;
            }
            LogEvent::AuthExpired => {
                self.status = HuntStatus::AuthExpired;
                self.remediation = entry
                    .structured
                    .as_ref()
                    .and_then(|v| v.get("remediation").and_then(|r| r.as_str()))
                    .map(str::to_string)
                    .or_else(|| Some("gcloud auth login && gcloud auth application-default login && colab auth login".into()));
                self.close_lanes(now);
                return;
            }
            LogEvent::VerifyOk => {
                self.hw_verified = Some(true);
                self.hw_summary = Some(entry.text.clone());
                return;
            }
            LogEvent::VerifyFailed => {
                self.hw_verified = Some(false);
                self.hw_summary = Some(entry.text.clone());
                return;
            }
            LogEvent::Stopped => {
                self.status = HuntStatus::Stopped;
                self.close_lanes(now);
                return;
            }
            LogEvent::Usage => return,
            _ => {}
        }
        let Some(lane) = self.lane_for(entry) else {
            return;
        };
        match ev {
            LogEvent::Cycle => {
                lane.settle(Outcome::Refused);
                lane.cycle = entry.cycle.unwrap_or(lane.cycle + 1);
                lane.phase = HuntPhase::Requesting;
                lane.blocked_by = None;
                lane.wait_until = None;
                lane.attempts.push(Attempt {
                    cycle: lane.cycle,
                    hour: entry
                        .ts
                        .get(..2)
                        .and_then(|h| h.parse().ok())
                        .filter(|h| *h < 24)
                        .unwrap_or(0),
                    outcome: Outcome::Pending,
                });
            }
            LogEvent::Fail | LogEvent::Timeout => {
                if entry.tag.parse::<u16>().is_ok() {
                    lane.last_http = Some(entry.tag.clone());
                }
                if let Some(ec) = entry
                    .structured
                    .as_ref()
                    .and_then(|v| v.get("error_class").and_then(|x| x.as_str()))
                {
                    lane.error_class = Some(ec.to_string());
                }
                if entry.from_event
                    && matches!(lane.error_class.as_deref(), Some("rate_limited" | "already_holding"))
                {
                    lane.unsettle();
                } else {
                    lane.settle(if ev == LogEvent::Timeout {
                        Outcome::TimedOut
                    } else {
                        Outcome::Refused
                    });
                }
                if !entry.from_event {
                    // Mirror each script's own backoff when consuming plain text logs.
                    let delay = if single && ev == LogEvent::Timeout {
                        10
                    } else {
                        let cur = lane.wait_secs;
                        lane.wait_secs = if !single {
                            settings.max_wait.min((cur as f64 * 1.25) as u32 + 1)
                        } else if lane.cycle % 3 == 0 {
                            settings.max_wait.min((cur as f64 * 1.15) as u32)
                        } else {
                            cur
                        };
                        cur
                    };
                    lane.wait_until = Some(now + delay as f64);
                }
                lane.phase = HuntPhase::Waiting;
            }
            LogEvent::Backoff => {
                if let Some(wait_s) = entry
                    .structured
                    .as_ref()
                    .and_then(|v| v.get("wait_s").and_then(|x| x.as_f64()))
                {
                    lane.wait_secs = wait_s.ceil().max(1.0) as u32;
                    lane.wait_until = Some(now + wait_s.max(0.0));
                    lane.phase = HuntPhase::Waiting;
                }
            }
            LogEvent::Blocked => {
                lane.blocked_by = entry
                    .structured
                    .as_ref()
                    .and_then(|v| v.get("hardware").and_then(|x| x.as_str()))
                    .map(str::to_string);
                lane.phase = HuntPhase::Waiting;
                lane.wait_until = None;
            }
            LogEvent::Circuit => {
                if let Some(state) = entry
                    .structured
                    .as_ref()
                    .and_then(|v| v.get("state").and_then(|x| x.as_str()))
                {
                    lane.circuit_state = state.to_string();
                }
                if let Some(ec) = entry
                    .structured
                    .as_ref()
                    .and_then(|v| v.get("error_class").and_then(|x| x.as_str()))
                {
                    lane.error_class = Some(ec.to_string());
                }
            }
            LogEvent::Http => lane.last_http = Some(entry.tag.clone()),
            LogEvent::Alloc => {
                lane.grant();
                lane.blocked_by = None;
                lane.phase = HuntPhase::Verifying;
                lane.wait_until = None;
                lane.circuit_state = "closed".into();
                let key = lane.key.clone();
                self.locked_key = Some(key);
            }
            LogEvent::JaxOk => lane.phase = HuntPhase::Verifying,
            _ => {}
        }
    }

    fn close_lanes(&mut self, now: f64) {
        self.ended_at.get_or_insert(now);
        let locked = self.locked_key.clone();
        for lane in &mut self.lanes {
            lane.phase = HuntPhase::Done;
            lane.blocked_by = None;
            lane.wait_until = None;
            if self.status == HuntStatus::Locked && Some(&lane.key) == locked.as_ref() {
                lane.settle(Outcome::Granted);
            } else {
                // A request cut short never got an answer, so it is not a refusal.
                lane.attempts.retain(|a| a.outcome != Outcome::Pending);
            }
        }
    }

    pub fn finish(&mut self, rc: i32, stopped: bool, now: f64) {
        self.returncode = Some(rc);
        if self.status != HuntStatus::Locked {
            self.status = if stopped || rc == 130 {
                HuntStatus::Stopped
            } else if self.status == HuntStatus::BudgetBlocked || rc == 4 {
                HuntStatus::BudgetBlocked
            } else if self.status == HuntStatus::AuthExpired || rc == 3 {
                HuntStatus::AuthExpired
            } else if self.exhausted || rc == 2 {
                HuntStatus::Exhausted
            } else if rc == 0 {
                HuntStatus::Done
            } else {
                HuntStatus::Failed
            };
        }
        self.close_lanes(now);
    }

    /// The most advanced phase across lanes.
    pub fn phase(&self) -> HuntPhase {
        let any = |p: HuntPhase| self.lanes.iter().any(|l| l.phase == p);
        [
            HuntPhase::Verifying,
            HuntPhase::Requesting,
            HuntPhase::Waiting,
            HuntPhase::Starting,
        ]
        .into_iter()
        .find(|p| any(*p))
        .unwrap_or(HuntPhase::Done)
    }

    /// In a race every target has its own pace. The one with the most tries left counts, because
    /// the hunt lasts as long as that one.
    pub fn current_cycle(&self) -> u32 {
        let started = self.lanes.iter().map(|l| l.cycle).filter(|c| *c > 0);
        started.min().unwrap_or(0)
    }

    /// The TPU that holds up the hunt, if nothing else is being asked for meanwhile.
    fn blocker(&self) -> Option<&str> {
        if self.lanes.iter().any(|l| l.phase == HuntPhase::Requesting) {
            return None;
        }
        self.lanes.iter().find_map(|l| l.blocked_by.as_deref())
    }

    /// Seconds until the next lane retries.
    pub fn remaining_wait_secs(&self, now: f64) -> Option<u32> {
        self.lanes.iter().filter_map(|l| l.remaining(now)).min()
    }

    pub fn elapsed(&self, now: f64) -> f64 {
        self.started_at
            .map(|s| (self.ended_at.unwrap_or(now) - s).max(0.0))
            .unwrap_or(0.0)
    }

    /// Time until the last allowed try at the observed pace, once there is a pace.
    pub fn worst_case_left(&self, now: f64) -> Option<f64> {
        if self.status != HuntStatus::Running {
            return None;
        }
        let left = |l: &Lane| {
            let pace = self.elapsed(now) / l.cycle as f64;
            pace * self.max_cycles.saturating_sub(l.cycle) as f64
        };
        let lanes = self.lanes.iter().filter(|l| l.cycle >= 2).map(left);
        lanes.reduce(f64::max)
    }

    pub fn count(&self, outcome: Outcome) -> u32 {
        self.lanes
            .iter()
            .flat_map(|l| &l.attempts)
            .filter(|a| a.outcome == outcome)
            .count() as u32
    }

    pub fn tries(&self) -> u32 {
        self.lanes.iter().map(|l| l.attempts.len()).sum::<usize>() as u32
    }

    fn labels_in(&self, phase: HuntPhase) -> String {
        self.lanes
            .iter()
            .filter(|l| l.phase == phase)
            .map(|l| accelerator_label(&l.key))
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn headline(&self, now: f64) -> String {
        match self.status {
            HuntStatus::Idle => "Ready to hunt".into(),
            HuntStatus::Locked => format!(
                "{} is yours",
                self.locked_key
                    .as_deref()
                    .map(accelerator_label)
                    .unwrap_or("The session")
            ),
            HuntStatus::Exhausted => "No capacity this time".into(),
            HuntStatus::Stopped => "Hunt stopped".into(),
            HuntStatus::BudgetBlocked => "Blocked by budget guardrail".into(),
            HuntStatus::AuthExpired => "Authentication expired".into(),
            HuntStatus::Failed => "The hunter quit early".into(),
            HuntStatus::Done => "Hunt finished".into(),
            HuntStatus::Running => match self.phase() {
                HuntPhase::Starting | HuntPhase::Done => "Starting the hunter".into(),
                HuntPhase::Requesting => "Asking Colab".into(),
                HuntPhase::Verifying => "Granted, checking the chip".into(),
                HuntPhase::Waiting if self.blocker().is_some() => {
                    "Another TPU is in the way".into()
                }
                HuntPhase::Waiting => match self.remaining_wait_secs(now) {
                    Some(s) if s > 0 => format!("Next try in {s}s"),
                    _ => "Retrying".into(),
                },
            },
        }
    }

    pub fn subline(&self, now: f64) -> String {
        let tries = self.tries();
        let plural = if tries == 1 { "try" } else { "tries" };
        match self.status {
            HuntStatus::Idle => {
                "Pick targets, choose a strategy, and start. Zero double-billing guaranteed.".into()
            }
            HuntStatus::Locked => {
                let name = self.locked_session.as_deref().unwrap_or("The session");
                let mut s = if tries == 0 {
                    format!("{name} was already running, so nothing new was allocated.")
                } else {
                    format!(
                        "{name} was granted after {tries} {plural} in {}. It is billing now.",
                        human_duration(self.elapsed(now))
                    )
                };
                if self.hw_verified == Some(true) {
                    s.push_str(" Hardware verified.");
                }
                s
            }
            HuntStatus::Exhausted if tries == 0 => {
                "No request was sent. The last lines in Activity say why.".into()
            }
            HuntStatus::Exhausted => format!(
                "No machine in {tries} {plural}. Raise the limit in Settings, or hunt again later."
            ),
            HuntStatus::Stopped => format!("Stopped after {tries} {plural}. Nothing was locked."),
            HuntStatus::BudgetBlocked => self
                .budget_blocked_reason
                .clone()
                .unwrap_or_else(|| "Compute-unit budget guardrail prevented allocation.".into()),
            HuntStatus::AuthExpired => "Re-authenticate with gcloud/colab and retry.".into(),
            HuntStatus::Failed => {
                if self.hw_verified == Some(false) {
                    self.hw_summary
                        .clone()
                        .unwrap_or_else(|| "Post-lock hardware check rejected the VM.".into())
                } else {
                    format!(
                        "Exit code {}. The last lines in Activity say why.",
                        self.returncode.unwrap_or(-1)
                    )
                }
            }
            HuntStatus::Done => "The hunter ended without locking a session.".into(),
            HuntStatus::Running => {
                if let Some(tpu) = self.blocker() {
                    return format!(
                        "Colab runs one TPU per account. Stop the TPU {tpu} session and the hunt goes on."
                    );
                }
                let cycle = self.current_cycle();
                if cycle == 0 && self.phase() == HuntPhase::Waiting {
                    return "The last request was a moment ago, and Colab takes a TPU request only every 5 minutes."
                        .into();
                }
                if cycle == 0 {
                    return "Checking for a session you already have.".into();
                }
                let mut s = format!("Cycle {cycle} of {}", self.max_cycles);
                let asking = self.labels_in(HuntPhase::Requesting);
                if !asking.is_empty() {
                    s.push_str(&format!(", waiting for an answer on {asking}"));
                } else if let Some(code) = self.lanes.iter().find_map(|l| l.last_http.as_ref()) {
                    s.push_str(&format!(", last answer HTTP {code}"));
                }
                if let Some(left) = self.worst_case_left(now) {
                    s.push_str(&format!(", up to {} left", human_duration(left)));
                }
                s
            }
        }
    }

    pub fn to_record(&self, when: String) -> HuntRecord {
        let mut hours = [(0u32, 0u32); 24];
        for a in self.lanes.iter().flat_map(|l| &l.attempts) {
            let slot = &mut hours[(a.hour as usize).min(23)];
            slot.0 += 1;
            slot.1 += (a.outcome == Outcome::Granted) as u32;
        }
        let dow = local_weekday();
        let mut by_target_hour = Vec::new();
        for lane in &self.lanes {
            let mut lh = [(0u32, 0u32); 24];
            for a in &lane.attempts {
                let slot = &mut lh[(a.hour as usize).min(23)];
                slot.0 += 1;
                slot.1 += (a.outcome == Outcome::Granted) as u32;
            }
            for (h, (t, l)) in lh.iter().enumerate() {
                if *t > 0 {
                    by_target_hour.push((lane.key.clone(), dow, h as u8, *t, *l));
                }
            }
        }
        HuntRecord {
            when,
            epoch: self.started_at.or_else(|| Some(now_unix())),
            weekday: Some(dow),
            strategy: Some(self.settings.strategy.as_str().to_string()),
            duration_s: self.elapsed(self.ended_at.unwrap_or(0.0)),
            targets: self.lanes.iter().map(|l| l.key.clone()).collect(),
            outcome: match self.status {
                HuntStatus::Locked => "locked",
                HuntStatus::Exhausted => "exhausted",
                HuntStatus::Stopped => "stopped",
                _ => "failed",
            }
            .into(),
            locked_key: match self.status {
                HuntStatus::Locked => self.locked_key.clone(),
                _ => None,
            },
            tries: self.tries(),
            refused: self.count(Outcome::Refused),
            timeouts: self.count(Outcome::TimedOut),
            by_hour: hours
                .iter()
                .enumerate()
                .filter(|(_, (t, _))| *t > 0)
                .map(|(h, (t, l))| (h as u8, *t, *l))
                .collect(),
            by_target_hour,
            cu_balance_start: None,
        }
    }
}
