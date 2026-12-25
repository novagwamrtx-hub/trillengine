//! Playground conversation state and its streaming worker.

use crate::config::{reasoning_efforts, ChatSettings};
use crate::net::{self, NetError};
use crate::parsers::parse_metrics;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Long prompts prefill in silence, so allow a generous gap before giving up.
const SILENCE_LIMIT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MsgStatus {
    Streaming,
    Done,
    Stopped,
    Error(String),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReplyStats {
    pub first_token: Option<Duration>,
    pub total: Duration,
    /// Decode speed reported by the engine for this reply.
    pub engine_tok_s: Option<f64>,
    pub hit_limit: bool,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    pub reasoning: String,
    pub status: MsgStatus,
    pub stats: ReplyStats,
}

impl ChatMessage {
    fn user(text: String) -> Self {
        Self {
            role: Role::User,
            content: text,
            reasoning: String::new(),
            status: MsgStatus::Done,
            stats: ReplyStats::default(),
        }
    }

    fn pending() -> Self {
        Self {
            role: Role::Assistant,
            status: MsgStatus::Streaming,
            ..Self::user(String::new())
        }
    }
}

#[derive(Debug, Default)]
pub struct ChatState {
    pub messages: Vec<ChatMessage>,
}

impl ChatState {
    pub fn busy(&self) -> bool {
        self.messages
            .last()
            .is_some_and(|m| m.status == MsgStatus::Streaming)
    }

    pub fn transcript(&self) -> String {
        self.messages
            .iter()
            .map(|m| {
                let who = if m.role == Role::User { "You" } else { "Model" };
                format!("{who}:\n{}\n", m.content)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// One streamed `chat.completion.chunk`.
#[derive(Debug, Default, PartialEq)]
pub struct Delta {
    pub content: String,
    pub reasoning: String,
    pub finish: Option<String>,
    pub error: Option<String>,
}

pub fn parse_delta(payload: &str) -> Option<Delta> {
    let v: Value = serde_json::from_str(payload).ok()?;
    if let Some(err) = v.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string());
        return Some(Delta {
            error: Some(msg),
            ..Delta::default()
        });
    }
    let choice = v.pointer("/choices/0")?;
    let text = |key: &str| {
        choice
            .pointer(&format!("/delta/{key}"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let reasoning = {
        let rc = text("reasoning_content");
        if rc.is_empty() { text("reasoning") } else { rc }
    };
    Some(Delta {
        content: text("content"),
        reasoning,
        finish: choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(str::to_string),
        error: None,
    })
}

/// Request body for the conversation so far. Failed replies and the prompts that caused them
/// stay out of the context.
pub fn build_request(messages: &[ChatMessage], cfg: &ChatSettings, arch: &str) -> Value {
    let mut msgs = Vec::new();
    if !cfg.system.trim().is_empty() {
        msgs.push(json!({"role": "system", "content": cfg.system.trim()}));
    }
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::User => {
                let failed = messages.get(i + 1).is_some_and(|r| {
                    r.role == Role::Assistant
                        && matches!(r.status, MsgStatus::Error(_))
                        && r.content.is_empty()
                });
                if !failed {
                    msgs.push(json!({"role": "user", "content": m.content}));
                }
            }
            Role::Assistant if !m.content.is_empty() => {
                msgs.push(json!({"role": "assistant", "content": m.content}));
            }
            Role::Assistant => {}
        }
    }
    let mut body = json!({
        "messages": msgs,
        "stream": true,
        // Round through f64 text so 0.7 is sent as 0.7, not 0.699999988.
        "temperature": (cfg.temperature as f64 * 100.0).round() / 100.0,
        "max_tokens": cfg.max_tokens,
    });
    if reasoning_efforts(arch).contains(&cfg.effort.as_str()) {
        body["reasoning_effort"] = json!(cfg.effort);
    }
    body
}

#[derive(Clone)]
pub struct Chat {
    state: Arc<Mutex<ChatState>>,
    /// Bumped to cancel; a worker only touches state while its own epoch is current.
    epoch: Arc<AtomicU64>,
    ctx: egui::Context,
}

impl Chat {
    pub fn new(ctx: egui::Context) -> Self {
        Self {
            state: Arc::default(),
            epoch: Arc::default(),
            ctx,
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, ChatState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[allow(dead_code)]
    pub fn send(&self, text: &str, cfg: &ChatSettings, arch: &str, port: u16) {
        self.send_with_model(text, cfg, arch, None, port);
    }

    pub fn send_with_model(
        &self,
        text: &str,
        cfg: &ChatSettings,
        arch: &str,
        model_id: Option<&str>,
        port: u16,
    ) {
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        {
            let mut st = self.lock();
            if st.busy() {
                return;
            }
            st.messages.push(ChatMessage::user(text.to_string()));
        }
        self.spawn_reply(cfg, arch, model_id, port);
    }

    /// Drop the last reply and ask again.
    #[allow(dead_code)]
    pub fn retry(&self, cfg: &ChatSettings, arch: &str, port: u16) {
        self.retry_with_model(cfg, arch, None, port);
    }

    pub fn retry_with_model(
        &self,
        cfg: &ChatSettings,
        arch: &str,
        model_id: Option<&str>,
        port: u16,
    ) {
        {
            let mut st = self.lock();
            if st.busy() || st.messages.last().map(|m| m.role) != Some(Role::Assistant) {
                return;
            }
            st.messages.pop();
        }
        self.spawn_reply(cfg, arch, model_id, port);
    }

    pub fn stop(&self) {
        let mut st = self.lock();
        self.epoch.fetch_add(1, Ordering::AcqRel);
        if let Some(m) = st.messages.last_mut() {
            if m.status == MsgStatus::Streaming {
                m.status = MsgStatus::Stopped;
            }
        }
    }

    pub fn clear(&self) {
        self.stop();
        self.lock().messages.clear();
    }

    fn spawn_reply(&self, cfg: &ChatSettings, arch: &str, model_id: Option<&str>, port: u16) {
        let (body, epoch) = {
            let mut st = self.lock();
            let mut req = build_request(&st.messages, cfg, arch);
            if let Some(id) = model_id.filter(|s| !s.trim().is_empty()) {
                req["model"] = json!(id);
            }
            st.messages.push(ChatMessage::pending());
            (req.to_string(), self.epoch.fetch_add(1, Ordering::AcqRel) + 1)
        };
        let me = self.clone();
        std::thread::spawn(move || me.run_reply(body, port, epoch));
    }

    /// Edit the streaming reply, unless it has been cancelled. Returns whether it still runs.
    fn update(&self, epoch: u64, f: impl FnOnce(&mut ChatMessage)) -> bool {
        let mut st = self.lock();
        if self.epoch.load(Ordering::Acquire) != epoch {
            return false;
        }
        if let Some(m) = st.messages.last_mut() {
            f(m);
        }
        drop(st);
        self.ctx.request_repaint();
        true
    }

    fn run_reply(&self, body: String, port: u16, epoch: u64) {
        let started = Instant::now();
        let cancelled = || self.epoch.load(Ordering::Acquire) != epoch;
        let mut finished = false;
        let mut failure: Option<String> = None;

        let result = net::stream_sse(
            "/v1/chat/completions",
            port,
            &body,
            SILENCE_LIMIT,
            &cancelled,
            &mut |payload| {
                if payload.trim() == "[DONE]" {
                    finished = true;
                    return false;
                }
                let Some(d) = parse_delta(payload) else {
                    return true;
                };
                if d.error.is_some() {
                    failure = d.error;
                    return false;
                }
                finished |= d.finish.is_some();
                self.update(epoch, |m| {
                    if !(d.content.is_empty() && d.reasoning.is_empty()) {
                        m.stats.first_token.get_or_insert(started.elapsed());
                    }
                    m.content.push_str(&d.content);
                    m.reasoning.push_str(&d.reasoning);
                    m.stats.hit_limit |= d.finish.as_deref() == Some("length");
                    m.stats.total = started.elapsed();
                })
            },
        );
        if failure.is_none() {
            failure = match result {
                Ok(r) if !r.ok() => Some(r.error_text()),
                Ok(_) if !finished => Some("the reply was cut off".into()),
                Ok(_) | Err(NetError::Cancelled) => None,
                Err(NetError::Offline) => Some(format!("no engine is answering on :{port}")),
                Err(e) => Some(e.to_string()),
            };
        }
        let total = started.elapsed();
        let engine_tok_s = (failure.is_none() && !cancelled())
            .then(|| net::request("GET", "/metrics", port, None, Duration::from_secs(2)).ok())
            .flatten()
            .and_then(|r| parse_metrics(&r.body))
            .map(|m| m.decode_tok_s)
            .filter(|t| *t > 0.0);
        self.update(epoch, |m| {
            m.stats.total = total;
            m.stats.engine_tok_s = engine_tok_s;
            m.status = match failure {
                Some(e) => MsgStatus::Error(e),
                None => MsgStatus::Done,
            };
        });
    }
}
