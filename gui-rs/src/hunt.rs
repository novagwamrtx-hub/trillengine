//! Live model of a running hunt, rebuilt from the hunter's log lines.
//!
//! Every target gets its own lane with its own cycle, backoff and attempt history, because a
//! race runs all of them at once on independent timers.

use crate::config::{accelerator_label, HuntSettings};
use crate::parsers::{human_duration, LogEntry, LogEvent};
use crate::store::HuntRecord;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HuntStatus {
    #[default]
    Idle,
    Running,
    Locked,
    Exhausted,
    Stopped,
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
    pub attempts: Vec<Attempt>,
}

impl Lane {
    fn new(key: String, wait_secs: u32) -> Self {
        Self {
            key,
            cycle: 0,
            phase: HuntPhase::Starting,
            wait_secs,
            wait_until: None,
            last_http: None,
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

    /// Short state for a target card.
    pub fn status(&self, now: f64) -> String {
        match self.phase {
            HuntPhase::Starting => "Starting".into(),
            HuntPhase::Requesting => format!("Try {}: asking Colab", self.cycle),
            HuntPhase::Waiting => match self.remaining(now) {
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
                self.close_lanes(now);
                return;
            }
            LogEvent::Exhausted => {
                self.exhausted = true;
                self.close_lanes(now);
                return;
            }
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
                lane.settle(if ev == LogEvent::Timeout {
                    Outcome::TimedOut
                } else {
                    Outcome::Refused
                });
                // Mirror each script's own backoff so the countdown matches reality.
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
                lane.phase = HuntPhase::Waiting;
                lane.wait_until = Some(now + delay as f64);
            }
            LogEvent::Http => lane.last_http = Some(entry.tag.clone()),
            LogEvent::Alloc => {
                lane.settle(Outcome::Granted);
                lane.phase = HuntPhase::Verifying;
                lane.wait_until = None;
                let key = lane.key.clone();
                self.locked_key = Some(key);
            }
            LogEvent::JaxOk => lane.phase = HuntPhase::Verifying,
            LogEvent::Lock | LogEvent::Exhausted => {}
        }
    }

    fn close_lanes(&mut self, now: f64) {
        self.ended_at.get_or_insert(now);
        let locked = self.locked_key.clone();
        for lane in &mut self.lanes {
            lane.phase = HuntPhase::Done;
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
            self.status = if stopped {
                HuntStatus::Stopped
            } else if self.exhausted {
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

    pub fn current_cycle(&self) -> u32 {
        self.lanes.iter().map(|l| l.cycle).max().unwrap_or(0)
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
        let done = self.current_cycle();
        if self.status != HuntStatus::Running || done < 2 {
            return None;
        }
        let pace = self.elapsed(now) / done as f64;
        Some(pace * self.max_cycles.saturating_sub(done) as f64)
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
            HuntStatus::Failed => "The hunter quit early".into(),
            HuntStatus::Done => "Hunt finished".into(),
            HuntStatus::Running => match self.phase() {
                HuntPhase::Starting | HuntPhase::Done => "Starting the hunter".into(),
                HuntPhase::Requesting => "Asking Colab".into(),
                HuntPhase::Verifying => "Granted, checking the chip".into(),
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
                "Pick a target and start. The hunter retries politely until Colab grants one.".into()
            }
            HuntStatus::Locked => {
                let name = self.locked_session.as_deref().unwrap_or("The session");
                if tries == 0 {
                    format!("{name} was already running, so nothing new was allocated.")
                } else {
                    format!(
                        "{name} was granted after {tries} {plural} in {}. It is billing now.",
                        human_duration(self.elapsed(now))
                    )
                }
            }
            HuntStatus::Exhausted => format!(
                "All {} cycles were refused. Raise the limit in Settings, or try another hour.",
                self.max_cycles
            ),
            HuntStatus::Stopped => format!("Stopped after {tries} {plural}. Nothing was locked."),
            HuntStatus::Failed => format!(
                "Exit code {}. The last lines in Activity say why.",
                self.returncode.unwrap_or(-1)
            ),
            HuntStatus::Done => "The hunter ended without locking a session.".into(),
            HuntStatus::Running => {
                let cycle = self.current_cycle();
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
        HuntRecord {
            when,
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
        }
    }
}
