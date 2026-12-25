//! Serve: pick a model and session, follow the rollout step by step, connect other tools.

use crate::app::{page_head, Action, TrillApp};
use crate::catalog::{assess_fit, resolve_model, FitStatus, HubModel, ModelBackend};
use crate::config::{accelerator_by_key, ModelPreset};
use crate::controller::{EngineOp, ServePhase, SharedState};
use crate::parsers::{human_duration, LogSource, SessionInfo};
use crate::theme::*;
use crate::views::activity::log_line;
use crate::widgets::*;
use egui::{Align, Align2, Layout, Pos2, Rect, Sense, StrokeKind, Ui, Vec2};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    Todo,
    Active,
    Done,
    Skipped,
    Failed,
}

/// States of: install, load the model, tunnel, live.
pub fn rollout_steps(snap: &SharedState) -> [Step; 4] {
    use ServePhase::*;
    let s = &snap.serve;
    let install = if s.skip_deploy { Step::Skipped } else { Step::Done };
    match s.phase {
        Idle => [Step::Todo; 4],
        Deploying => [Step::Active, Step::Todo, Step::Todo, Step::Todo],
        Launching => [
            install,
            Step::Active,
            if s.tunnel { Step::Done } else { Step::Active },
            Step::Todo,
        ],
        Serving if snap.live => [install, Step::Done, Step::Done, Step::Done],
        Serving => [
            install,
            Step::Done,
            if s.tunnel { Step::Done } else { Step::Active },
            Step::Active,
        ],
        Failed if s.failed_in == Deploying => [Step::Failed, Step::Todo, Step::Todo, Step::Todo],
        Failed if s.failed_in == Launching => [install, Step::Failed, Step::Todo, Step::Todo],
        Failed => [install, Step::Done, Step::Done, Step::Failed],
    }
}

/// `None` when the model fits, otherwise what to warn about.
#[allow(dead_code)]
pub fn fit_warning(preset: &ModelPreset, hw_key: &str) -> Option<String> {
    let acc = accelerator_by_key(hw_key)?;
    (preset.hbm_gib > acc.memory_gib)
        .then(|| format!("Needs {} GiB, {} has {}", preset.hbm_gib, acc.label, acc.memory_gib))
}

pub fn connect_snippet(tab: usize, base: &str, model: &str) -> String {
    match tab {
        0 => format!("OPENAI_BASE_URL={base}/v1\nOPENAI_API_KEY=local\nOPENAI_MODEL={model}"),
        1 => format!(
            "$env:ANTHROPIC_BASE_URL = \"{base}\"\n$env:ANTHROPIC_AUTH_TOKEN = \"local\"\n$env:ANTHROPIC_MODEL = \"{model}\"\nclaude"
        ),
        2 => format!(
            "\"provider\": {{\n  \"trill\": {{\n    \"npm\": \"@ai-sdk/openai-compatible\",\n    \"options\": {{ \"baseURL\": \"{base}/v1\" }},\n    \"models\": {{ \"{model}\": {{}} }}\n  }}\n}}"
        ),
        _ => format!("curl {base}/v1/models"),
    }
}

impl TrillApp {
    pub fn serve_view(&mut self, ui: &mut Ui, snap: &SharedState, now: f64) {
        let named = snap.active_session().is_some_and(|s| !s.orphan);
        page_head(ui, "Serve", |ui| {
            if snap.serve.phase.is_active() {
                if Btn::new("Stop serving", Kind::Danger).icon(Icon::Stop).show(ui).clicked() {
                    self.ctrl.stop_serve();
                }
                return;
            }
            let ready = named && !snap.live;
            let why = if named { "An engine is already live" } else { "Lock a session first" };
            let go = Btn::new("Deploy and serve", Kind::Primary)
                .icon(Icon::Play)
                .enabled(ready)
                .show(ui);
            let again = Btn::new("Relaunch only", Kind::Secondary).enabled(ready).show(ui);
            if go.clicked() {
                self.start_serve(snap, false);
            }
            if again.clicked() {
                self.start_serve(snap, true);
            }
            if ready {
                again.on_hover_text("Skip the install when trill-engine is already on the session");
            } else {
                go.on_hover_text(why);
                again.on_hover_text(why);
            }
        });

        let full_h = ui.available_height();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 12.0;
            let top = ui.cursor().min.y;
            if snap.idle_alert {
                let quiet = snap.last_work_at.map_or(0.0, |t| now - t);
                let msg = format!(
                    "No requests for {}. The session is still billing.",
                    human_duration(quiet)
                );
                banner(ui, Icon::Clock, WARN, &msg, |ui| {
                    if Btn::new("Stop session", Kind::Danger).height(30.0).show(ui).clicked() {
                        self.confirm_stop = snap.active_session().map(|s| s.name.clone());
                    }
                });
            }
            if snap.foreign_server {
                let msg = format!(
                    "Another program is answering on :{}. Close it, or change the port in Settings.",
                    self.s.serve_port
                );
                banner(ui, Icon::Warning, WARN, &msg, |_| {});
            }
            let r = row(ui, 252.0);
            let cols = split(r, &[1.15, 1.0], 12.0);
            card(ui, cols[0], |ui| self.model_card(ui, snap));
            card(ui, cols[1], |ui| self.sessions_card(ui, snap));

            let used = ui.cursor().min.y - top;
            let r = row(ui, (full_h - used - 2.0).max(300.0));
            let cols = split(r, &[1.15, 1.0], 12.0);
            card(ui, cols[0], |ui| self.rollout_card(ui, snap, now));
            card(ui, cols[1], |ui| self.connect_card(ui, snap));
        });
    }

    fn model_card(&mut self, ui: &mut Ui, snap: &SharedState) {
        ui.spacing_mut().item_spacing.y = 6.0;
        card_head(ui, "Model", |ui| {
            if Btn::new("Model Hub", Kind::Ghost)
                .icon(Icon::Hub)
                .height(24.0)
                .show(ui)
                .on_hover_text("Browse all TPU & GPU models or add from Hugging Face")
                .clicked()
            {
                self.open_hub();
            }
        });
        let locked = snap.serve.phase.is_active();
        let hw = snap.active_session().map(|s| s.hw_key.clone()).unwrap_or_default();

        // Build quick-pick list: pinned models + active selection if unpinned.
        let mut quick: Vec<HubModel> = self
            .s
            .pinned_models
            .iter()
            .filter_map(|id| snap.catalog.iter().find(|m| &m.id == id).cloned())
            .collect();
        let current = resolve_model(&snap.catalog, &self.s.preset);
        if !quick.iter().any(|m| m.id == current.id) {
            quick.insert(0, current);
        }
        if quick.is_empty() {
            quick.extend(snap.catalog.iter().take(3).cloned());
        }

        egui::ScrollArea::vertical()
            .id_salt("serve_models")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                for m in &quick {
                    let r = row(ui, 58.0);
                    let on = self.s.preset == m.id;
                    let sense = if locked { Sense::hover() } else { Sense::click() };
                    let resp = ui.interact(r, ui.id().with(&m.id), sense);
                    resp.widget_info(|| {
                        egui::WidgetInfo::selected(egui::WidgetType::RadioButton, !locked, on, &m.label)
                    });
                    let hover =
                        ui.ctx()
                            .animate_bool_with_time(resp.id, resp.hovered() && !locked, 0.14);
                    let (fill, edge) = if on {
                        (mix(PANEL, ICE, 0.09), tint(ICE, 0.65))
                    } else {
                        (mix(PANEL, RAISED, hover), mix(HAIRLINE, EDGE, hover))
                    };
                    ui.painter()
                        .rect(r, RADIUS, fill, stroke(1.0, edge), StrokeKind::Inside);
                    let c = r.left_center() + Vec2::new(18.0, 0.0);
                    ui.painter()
                        .circle_stroke(c, 6.0, stroke(1.5, if on { ICE } else { TEXT_3 }));
                    if on {
                        ui.painter().circle_filled(c, 3.0, ICE);
                    }
                    let fit = assess_fit(m, &hw);
                    let backend = fit.backend.unwrap_or_else(|| m.primary_backend());
                    let (note, color) = match fit.status {
                        FitStatus::Ready => (format!("{} · {:.1} GiB", backend.badge(), m.hbm_gib), TEXT_2),
                        FitStatus::Tight => (fit.note.clone(), WARN),
                        FitStatus::TooLarge => (fit.note.clone(), WARN),
                        FitStatus::Unsupported => (fit.note.clone(), BAD),
                    };
                    let n = text(
                        ui,
                        r.right_center() - Vec2::new(14.0, 0.0),
                        Align2::RIGHT_CENTER,
                        note,
                        body(12.0),
                        color,
                    );
                    let left = r.min + Vec2::new(36.0, 0.0);
                    elided(
                        ui,
                        left + Vec2::new(0.0, 10.0),
                        Align2::LEFT_TOP,
                        &m.label,
                        semibold(13.5),
                        TEXT,
                        (n.min.x - left.x - 12.0).max(40.0),
                    );
                    elided(
                        ui,
                        left + Vec2::new(0.0, 30.0),
                        Align2::LEFT_TOP,
                        &m.detail,
                        body(12.5),
                        TEXT_3,
                        (n.min.x - left.x - 12.0).max(40.0),
                    );
                    focus_ring(ui, r, &resp);
                    if resp.clicked() {
                        self.s.preset = m.id.clone();
                    }
                }
            });
    }

    fn sessions_card(&mut self, ui: &mut Ui, snap: &SharedState) {
        ui.spacing_mut().item_spacing.y = 6.0;
        card_head(ui, "Colab sessions", |ui| {
            if let Some(a) = &snap.session_action {
                ui.label(egui::RichText::new(a).font(body(12.5)).color(TEXT_2));
                ui.add(egui::Spinner::new().size(12.0).color(TEXT_3));
            }
        });
        if let Some(e) = &snap.sessions_error {
            para(ui, format!("Could not read sessions: {e}"), 12.5, WARN);
        }
        if snap.sessions.is_empty() {
            let (title, hint) = if snap.sessions_updated_at.is_none() && snap.sessions_error.is_none()
            {
                ("Checking Colab", "Looking for sessions on your account.")
            } else {
                ("No sessions running", "Start a hunt to lock one. Nothing is billing.")
            };
            empty_state(ui, Icon::Link, title, hint);
            return;
        }
        let active = snap.active_session().map(|s| s.endpoint.clone());
        egui::ScrollArea::vertical()
            .id_salt("sessions")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for s in &snap.sessions {
                    self.session_row(ui, snap, s, active.as_deref() == Some(&s.endpoint));
                }
            });
    }

    fn session_row(&mut self, ui: &mut Ui, snap: &SharedState, s: &SessionInfo, active: bool) {
        let r = row(ui, 58.0);
        let asking = self.confirm_stop.as_ref() == Some(&s.name) && !s.orphan;
        ui.painter().rect(
            r,
            RADIUS,
            if active { RAISED } else { PANEL },
            stroke(1.0, if asking { tint(BAD, 0.5) } else { HAIRLINE }),
            StrokeKind::Inside,
        );
        // Selecting sits underneath the buttons.
        if !s.orphan && snap.sessions.len() > 1 {
            let resp = ui.interact(r, ui.id().with(&s.endpoint), Sense::click());
            if resp.clicked() {
                self.ctrl.with(|st| st.selected_session = Some(s.name.clone()));
            }
            resp.on_hover_text("Use this session for serving");
        }
        dot(
            ui,
            r.left_center() + Vec2::new(18.0, 0.0),
            if s.orphan { WARN } else { GOOD },
        );
        let inner = r.shrink2(Vec2::new(10.0, 8.0));
        let free = snap.session_action.is_none();
        let used = inside_with(ui, inner, Layout::right_to_left(Align::Center), |ui| {
            if s.orphan {
                if let Some(acc) = accelerator_by_key(&s.hw_key) {
                    let b = Btn::new("Adopt", Kind::Secondary).height(28.0).enabled(free).show(ui);
                    if b.clicked() {
                        self.ctrl.adopt_session(acc.key.into(), acc.session.into());
                    }
                    b.on_hover_text(
                        "Started in a browser. Adopting gives it a local name, so it can serve.",
                    );
                }
            } else if asking {
                if Btn::new("Keep", Kind::Ghost).height(28.0).show(ui).clicked() {
                    self.confirm_stop = None;
                }
                if Btn::new("Stop it", Kind::Danger).height(28.0).show(ui).clicked() {
                    self.confirm_stop = None;
                    self.ctrl.stop_session(s.name.clone());
                }
            } else if Btn::new("Stop", Kind::Ghost)
                .height(28.0)
                .enabled(free)
                .show(ui)
                .on_hover_text("Shut the session down and end billing")
                .clicked()
            {
                self.confirm_stop = Some(s.name.clone());
            }
            inner.max.x - ui.available_rect_before_wrap().max.x
        });
        let left = r.min + Vec2::new(34.0, 0.0);
        let width = inner.max.x - used - left.x - 8.0;
        let name = if s.orphan { "Started in a browser" } else { &s.name };
        elided(
            ui,
            left + Vec2::new(0.0, 10.0),
            Align2::LEFT_TOP,
            name,
            semibold(13.5),
            TEXT,
            width,
        );
        let detail = if asking {
            "Everything on the machine is lost".to_string()
        } else {
            format!("{}, {}", s.hw_label, s.hw_memory)
        };
        elided(
            ui,
            left + Vec2::new(0.0, 30.0),
            Align2::LEFT_TOP,
            &detail,
            body(12.5),
            if asking { BAD } else { TEXT_3 },
            width,
        );
    }

    fn rollout_card(&mut self, ui: &mut Ui, snap: &SharedState, now: f64) {
        ui.spacing_mut().item_spacing.y = 0.0;
        let s = &snap.serve;
        let title = match (&s.session, &s.preset_id) {
            (Some(sess), Some(p)) => {
                let lbl = s
                    .model_label
                    .clone()
                    .unwrap_or_else(|| resolve_model(&snap.catalog, p).label);
                match s.backend {
                    Some(ModelBackend::Vllm) => format!("{lbl} (vLLM) on {sess}"),
                    Some(ModelBackend::LlamaCpp) => format!("{lbl} (llama.cpp) on {sess}"),
                    _ => format!("{lbl} on {sess}"),
                }
            }
            _ => "Rollout".to_string(),
        };
        card_head(ui, &title, |_| {});
        ui.add_space(8.0);
        let end = s.ended_at.unwrap_or(now);
        let since = |from: Option<f64>, to: Option<f64>| {
            from.map(|f| human_duration(to.unwrap_or(end) - f)).unwrap_or_default()
        };
        let port = self.s.serve_port;
        let steps = rollout_steps(snap);
        let external = snap.live && s.phase == ServePhase::Idle;
        let is_vllm = s.backend == Some(ModelBackend::Vllm);
        let is_llama = s.backend == Some(ModelBackend::LlamaCpp);
        let info = [
            (
                if is_vllm || is_llama { "Prepare runtime" } else { "Install trill-engine" },
                if is_llama {
                    "Downloads prebuilt CUDA llama-server once on the GPU"
                } else if is_vllm {
                    "vLLM installs automatically on the GPU if missing"
                } else {
                    "Upload the package and run the doctor"
                },
                since(s.started_at, s.launched_at),
            ),
            (
                "Load the model",
                "Download weights and compile, several minutes the first time",
                since(s.launched_at, s.live_at),
            ),
            ("Open the tunnel", "SSH forward to this PC, reconnects by itself", String::new()),
            (
                "Answer requests",
                "Ready for the playground and your tools",
                s.live_at.map(|t| format!("Up {}", human_duration(end - t))).unwrap_or_default(),
            ),
        ];
        for (i, ((label, hint, took), step)) in info.iter().zip(steps).enumerate() {
            let step = if external && i == 3 { Step::Done } else { step };
            let r = row(ui, 40.0);
            let c = Pos2::new(r.min.x + 10.0, r.center().y);
            if i < 3 {
                ui.painter().vline(
                    c.x,
                    (c.y + 11.0)..=(c.y + 29.0),
                    stroke(1.0, EDGE),
                );
            }
            let (icon, color) = match step {
                Step::Done => (Some(Icon::Check), GOOD),
                Step::Failed => (Some(Icon::Cross), BAD),
                Step::Active => (None, ICE),
                Step::Todo | Step::Skipped => (None, DIM),
            };
            match icon {
                Some(icon) => {
                    ui.painter().circle_filled(c, 9.0, tint(color, 0.18));
                    paint_icon(ui, c, icon, 10.0, color);
                }
                None if step == Step::Active && !self.s.reduce_motion => {
                    let at = Rect::from_center_size(c, Vec2::splat(16.0));
                    egui::Spinner::new().color(color).paint_at(ui, at);
                }
                None => {
                    ui.painter().circle_stroke(c, 7.0, stroke(1.5, color));
                }
            }
            let quiet = matches!(step, Step::Todo | Step::Skipped);
            let right = match step {
                Step::Skipped => "Skipped",
                Step::Active | Step::Done | Step::Failed if !took.is_empty() => took,
                _ => "",
            };
            let t = text(ui, r.right_center(), Align2::RIGHT_CENTER, right, body(12.5), TEXT_2);
            let name = text(
                ui,
                r.left_center() + Vec2::new(30.0, 0.0),
                Align2::LEFT_CENTER,
                label,
                if quiet { body(13.5) } else { semibold(13.5) },
                if quiet { TEXT_2 } else { TEXT },
            );
            elided(
                ui,
                Pos2::new(name.max.x + 12.0, r.center().y),
                Align2::LEFT_CENTER,
                hint,
                body(12.5),
                TEXT_3,
                t.min.x - name.max.x - 24.0,
            );
        }
        ui.add_space(10.0);
        divider(ui);
        ui.add_space(10.0);
        if let (ServePhase::Failed, Some(e)) = (s.phase, &s.error) {
            para(ui, format!("{e}. The log has the details."), 13.0, BAD);
            ui.add_space(8.0);
        }
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if !snap.live {
                let hint = match s.phase {
                    ServePhase::Failed => "Relaunch only skips the install and tries again.",
                    ServePhase::Idle => "Deploy and serve runs all four steps.",
                    _ => "Carry on with something else. You get a nudge when it is live.",
                };
                para(ui, hint, 13.0, TEXT_3);
                return;
            }
            if let Some(b) = snap
                .metrics
                .as_ref()
                .map(|m| m.backend.as_str())
                .filter(|b| b.eq_ignore_ascii_case("vllm") || b.eq_ignore_ascii_case("llamacpp"))
            {
                let name = if b.eq_ignore_ascii_case("llamacpp") {
                    "llama.cpp CUDA server"
                } else {
                    "vLLM OpenAI server"
                };
                para(
                    ui,
                    format!("{name} is live. Use Playground or the snippets on the right."),
                    13.0,
                    GOOD,
                );
                return;
            }
            let paused = snap.metrics.as_ref().is_some_and(|m| m.paused);
            let (label, icon, op) = if paused {
                ("Resume", Icon::Play, EngineOp::Wake)
            } else {
                ("Pause", Icon::Pause, EngineOp::Pause)
            };
            if Btn::new(label, Kind::Secondary).icon(icon).height(30.0).show(ui).clicked() {
                self.ctrl.engine_op(op);
            }
            if Btn::new("Clear cache", Kind::Secondary)
                .height(30.0)
                .show(ui)
                .on_hover_text("Drop cached prompt prefixes")
                .clicked()
            {
                self.ctrl.engine_op(EngineOp::ClearCache);
            }
            if Btn::new("Dashboard", Kind::Ghost)
                .icon(Icon::External)
                .height(30.0)
                .show(ui)
                .clicked()
            {
                self.run(&ui.ctx().clone(), Action::Dashboard, snap);
            }
        });
        if external {
            ui.add_space(8.0);
            para(
                ui,
                format!("The engine on :{port} was started outside this app."),
                12.5,
                TEXT_3,
            );
        }
        rollout_log(ui, snap);
    }

    fn connect_card(&mut self, ui: &mut Ui, snap: &SharedState) {
        ui.spacing_mut().item_spacing.y = 10.0;
        let model = snap
            .metrics
            .as_ref()
            .map(|m| m.model_id.clone())
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| resolve_model(&snap.catalog, &self.s.preset).model);
        let code = connect_snippet(self.connect_tab, &self.base_url(), &model);
        card_head(ui, "Connect your tools", |ui| {
            if Btn::new("Copy", Kind::Ghost).icon(Icon::Copy).height(26.0).show(ui).clicked() {
                self.copy(ui.ctx(), code.clone(), "Snippet");
            }
        });
        let tabs = ["OpenAI", "Claude Code", "OpenCode", "curl"];
        if let Some(i) = segmented(ui, &tabs, self.connect_tab, true) {
            self.connect_tab = i;
        }
        let mut r = ui.available_rect_before_wrap();
        let fits = code.lines().count() as f32 * 17.0 + 34.0;
        r.max.y = r.max.y.min(r.min.y + fits);
        let below = Rect::from_min_size(
            Pos2::new(r.min.x, r.max.y + 10.0),
            Vec2::new(r.width(), 36.0),
        );
        if ui.max_rect().contains_rect(below) {
            inside(ui, below, |ui| {
                para(
                    ui,
                    "The engine does not check API keys, so any value works. \
                     It is only reachable from this PC.",
                    12.5,
                    TEXT_3,
                )
            });
        }
        ui.painter()
            .rect(r, RADIUS, WELL, stroke(1.0, HAIRLINE), StrokeKind::Inside);
        inside(ui, r.shrink(12.0), |ui| {
            egui::ScrollArea::both()
                .id_salt("snippet")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(egui::RichText::new(&code).font(mono(12.5)).color(TEXT_2))
                            .selectable(true)
                            .extend(),
                    );
                });
        });
    }
}

/// Newest pipeline output, in whatever room is left.
fn rollout_log(ui: &mut Ui, snap: &SharedState) {
    let fit = ((ui.available_height() - 22.0) / 21.0).floor();
    if fit < 2.0 {
        return;
    }
    let rows: Vec<_> = snap
        .logs
        .iter()
        .rev()
        .filter(|e| matches!(e.source, LogSource::Deploy | LogSource::Serve | LogSource::Tunnel))
        .take(fit as usize)
        .collect();
    if rows.is_empty() {
        return;
    }
    ui.add_space(14.0);
    for e in rows.into_iter().rev() {
        let r = row(ui, 21.0);
        log_line(ui, r, e, false);
    }
}
