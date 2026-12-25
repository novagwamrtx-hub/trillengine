//! Playground: talk to the live engine and see how fast it answers.

use crate::app::{page_head, TrillApp, View};
use crate::catalog::resolve_model;
use crate::chat::{ChatMessage, MsgStatus, Role};
use crate::config::reasoning_efforts;
use crate::controller::SharedState;
use crate::theme::*;
use crate::views::markdown;
use crate::widgets::*;
use egui::{Align, Align2, Key, Layout, Pos2, Rect, RichText, StrokeKind, Ui, Vec2};

const STARTERS: [(&str, &str); 3] = [
    ("Code", "Write a Python function that merges overlapping intervals, with three tests."),
    ("Math", "A train leaves at 14:10 at 80 km/h, another at 14:40 at 110 km/h on the same track. When does the second catch the first?"),
    ("JSON", "Return a JSON array of five planets with name, radius_km and moons. JSON only."),
];

enum Ask {
    Retry,
    Copy(String),
}

impl TrillApp {
    fn arch(&self, snap: &SharedState) -> String {
        match &snap.metrics {
            Some(m) if !m.model_arch.is_empty() => m.model_arch.clone(),
            _ => resolve_model(&snap.catalog, &self.s.preset).id,
        }
    }

    fn live_model_id(&self, snap: &SharedState) -> Option<String> {
        snap.metrics
            .as_ref()
            .map(|m| m.model_id.clone())
            .filter(|m| !m.is_empty())
            .or_else(|| Some(resolve_model(&snap.catalog, &self.s.preset).model))
    }

    pub fn playground_view(&mut self, ui: &mut Ui, snap: &SharedState) {
        let (empty, busy) = {
            let st = self.ctrl.chat.lock();
            (st.messages.is_empty(), st.busy())
        };
        page_head(ui, "Playground", |ui| {
            let label = if self.chat_options { "Hide options" } else { "Options" };
            if Btn::new(label, Kind::Ghost).show(ui).clicked() {
                self.chat_options = !self.chat_options;
            }
            if !empty {
                if Btn::new("New chat", Kind::Secondary).show(ui).clicked() {
                    self.ctrl.chat.clear();
                    self.focus_composer = true;
                }
                if icon_btn(ui, Icon::Copy, "Copy the conversation").clicked() {
                    let t = self.ctrl.chat.lock().transcript();
                    self.copy(ui.ctx(), t, "Conversation");
                }
            }
        });

        let area = ui.available_rect_before_wrap();
        ui.allocate_rect(area, egui::Sense::hover());
        let (main, side) = if self.chat_options {
            let x = area.max.x - 248.0;
            (
                Rect::from_min_max(area.min, Pos2::new(x - 12.0, area.max.y)),
                Some(Rect::from_min_max(Pos2::new(x, area.min.y), area.max)),
            )
        } else {
            (area, None)
        };
        if let Some(r) = side {
            card(ui, r, |ui| self.chat_settings(ui, snap));
        }

        let composer_h = 92.0;
        let talk = Rect::from_min_max(main.min, Pos2::new(main.max.x, main.max.y - composer_h - 12.0));
        let composer = Rect::from_min_max(Pos2::new(main.min.x, talk.max.y + 12.0), main.max);
        paint_card(ui, talk);
        if empty {
            inside(ui, talk.shrink(16.0), |ui| self.chat_empty(ui, snap));
        } else {
            let ask = inside(ui, talk.shrink2(Vec2::new(4.0, 4.0)), |ui| self.transcript(ui));
            match ask {
                Some(Ask::Retry) => {
                    let arch = self.arch(snap);
                    let model_id = self.live_model_id(snap);
                    self.ctrl
                        .chat
                        .retry_with_model(&self.s.chat, &arch, model_id.as_deref(), self.s.serve_port);
                }
                Some(Ask::Copy(t)) => self.copy(ui.ctx(), t, "Text"),
                None => {}
            }
        }
        self.composer(ui, composer, snap, busy);
    }

    fn chat_empty(&mut self, ui: &mut Ui, snap: &SharedState) {
        if !snap.live {
            let port = self.s.serve_port;
            empty_state(
                ui,
                Icon::Chat,
                "No engine is live yet",
                &format!("Serve a model, or start one yourself on :{port}. The chat connects by itself."),
            );
            let c = ui.available_rect_before_wrap().center();
            let at = Rect::from_center_size(c + Vec2::new(0.0, 76.0), Vec2::new(120.0, 32.0));
            let go = inside(ui, at, |ui| {
                Btn::new("Go to Serve", Kind::Secondary).width(120.0).show(ui).clicked()
            });
            if go {
                self.go(View::Serve);
            }
            return;
        }
        empty_state(
            ui,
            Icon::Chat,
            "Say something to the model",
            "Or try one of these. Each reply shows time to first token and decode speed.",
        );
        let c = ui.available_rect_before_wrap().center();
        let bar = Rect::from_center_size(c + Vec2::new(0.0, 76.0), Vec2::new(300.0, 32.0));
        for ((label, prompt), r) in STARTERS.iter().zip(split(bar, &[1.0; 3], 8.0)) {
            let hit = inside(ui, r, |ui| {
                Btn::new(label, Kind::Secondary)
                    .width(r.width())
                    .show(ui)
                    .on_hover_text(*prompt)
                    .clicked()
            });
            if hit {
                self.chat_input = prompt.to_string();
                self.focus_composer = true;
            }
        }
    }

    fn transcript(&mut self, ui: &mut Ui) -> Option<Ask> {
        let mut ask = None;
        let st = self.ctrl.chat.lock();
        let last = st.messages.len().saturating_sub(1);
        ui.style_mut().interaction.selectable_labels = true;
        egui::ScrollArea::vertical()
            .id_salt("transcript")
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                egui::Frame::new()
                    .inner_margin(egui::Margin::symmetric(16, 14))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        for (i, m) in st.messages.iter().enumerate() {
                            if i > 0 {
                                ui.add_space(12.0);
                            }
                            let a = match m.role {
                                Role::User => {
                                    user_bubble(ui, m);
                                    None
                                }
                                Role::Assistant => reply(ui, m, i, i == last),
                            };
                            ask = a.or(ask.take());
                        }
                    });
            });
        ask
    }

    fn composer(&mut self, ui: &mut Ui, r: Rect, snap: &SharedState, busy: bool) {
        let id = egui::Id::new("composer");
        let focused = ui.memory(|m| m.has_focus(id));
        ui.painter().rect(
            r,
            RADIUS,
            PANEL,
            stroke(1.0, if focused { tint(ICE, 0.65) } else { EDGE }),
            StrokeKind::Inside,
        );
        // Enter sends, Shift+Enter is a new line. Taken before the text box can see it.
        let enter = focused
            && ui.input_mut(|i| {
                !i.modifiers.shift && i.consume_key(egui::Modifiers::NONE, Key::Enter)
            });
        let edit_r = Rect::from_min_max(r.min + Vec2::splat(6.0), Pos2::new(r.max.x - 56.0, r.max.y - 6.0));
        inside(ui, edit_r, |ui| {
            egui::ScrollArea::vertical().id_salt("composer-scroll").show(ui, |ui| {
                let resp = ui.add_sized(
                    edit_r.size() - Vec2::new(2.0, 2.0),
                    egui::TextEdit::multiline(&mut self.chat_input)
                        .id(id)
                        .hint_text(hint("Message the model. Enter sends, Shift+Enter adds a line."))
                        .font(body(14.0))
                        .frame(false)
                        .desired_rows(3)
                        .margin(egui::Margin::symmetric(8, 6)),
                );
                if std::mem::take(&mut self.focus_composer) {
                    resp.request_focus();
                }
            });
        });
        let btn_r = Rect::from_min_size(r.max - Vec2::splat(46.0), Vec2::splat(36.0));
        let can_send = snap.live && !self.chat_input.trim().is_empty();
        let (icon, kind, on, tip) = if busy {
            (Icon::Stop, Kind::Secondary, true, "Stop the reply")
        } else if snap.live {
            (Icon::Send, Kind::Primary, can_send, "Send")
        } else {
            (Icon::Send, Kind::Primary, false, "No engine is live")
        };
        let clicked = inside(ui, btn_r, |ui| {
            Btn::new("", kind).icon(icon).height(36.0).enabled(on).show(ui).on_hover_text(tip).clicked()
        });
        if busy {
            if clicked {
                self.ctrl.chat.stop();
            }
        } else if can_send && (clicked || enter) {
            let arch = self.arch(snap);
            let model_id = self.live_model_id(snap);
            let text = std::mem::take(&mut self.chat_input);
            self.ctrl.chat.send_with_model(
                &text,
                &self.s.chat,
                &arch,
                model_id.as_deref(),
                self.s.serve_port,
            );
            self.focus_composer = true;
        }
    }

    fn chat_settings(&mut self, ui: &mut Ui, snap: &SharedState) {
        ui.spacing_mut().item_spacing.y = 6.0;
        let label = |ui: &mut Ui, s: &str| {
            ui.label(RichText::new(s).font(body(12.5)).color(TEXT_2));
        };
        let model = snap
            .metrics
            .as_ref()
            .map(|m| m.model_id.rsplit('/').next().unwrap_or("").to_string())
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| "None live".into());
        label(ui, "Model");
        let r = row(ui, 20.0);
        elided(ui, r.left_center(), Align2::LEFT_CENTER, &model, semibold(13.5), TEXT, r.width());
        ui.add_space(8.0);

        label(ui, "System prompt");
        ui.add(
            egui::TextEdit::multiline(&mut self.s.chat.system)
                .hint_text(hint("Optional"))
                .font(body(13.0))
                .background_color(WELL)
                .margin(egui::Margin::symmetric(10, 8))
                .desired_rows(5)
                .desired_width(f32::INFINITY),
        );
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            label(ui, "Temperature");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(format!("{:.2}", self.s.chat.temperature)).font(body(12.5)));
            });
        });
        ui.spacing_mut().slider_width = ui.available_width();
        ui.add(
            egui::Slider::new(&mut self.s.chat.temperature, 0.0..=2.0)
                .step_by(0.05)
                .trailing_fill(true)
                .handle_shape(egui::style::HandleShape::Rect { aspect_ratio: 0.45 })
                .show_value(false),
        );
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            label(ui, "Longest reply");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(
                    egui::DragValue::new(&mut self.s.chat.max_tokens)
                        .range(16..=131_072)
                        .speed(32)
                        .suffix(" tokens"),
                );
            });
        });
        ui.add_space(8.0);

        let arch = self.arch(snap);
        let efforts = reasoning_efforts(&arch);
        if !efforts.is_empty() {
            label(ui, "Reasoning effort");
            let known = efforts.contains(&self.s.chat.effort.as_str());
            let shown = if known { self.s.chat.effort.as_str() } else { "Engine default" };
            egui::ComboBox::from_id_salt("effort")
                .width(ui.available_width())
                .selected_text(shown)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.s.chat.effort, String::new(), "Engine default");
                    for e in efforts {
                        ui.selectable_value(&mut self.s.chat.effort, e.to_string(), *e);
                    }
                });
        }
    }
}

/// Right-aligned and only as wide as its text.
fn user_bubble(ui: &mut Ui, m: &ChatMessage) {
    let max = ui.available_width() * 0.82 - 28.0;
    let galley = ui.fonts(|f| f.layout(m.content.clone(), body(14.0), TEXT, max));
    let size = galley.size() + Vec2::new(28.0, 18.0);
    let line = row(ui, size.y);
    let r = Rect::from_min_size(Pos2::new(line.max.x - size.x, line.min.y), size);
    ui.painter().rect_filled(r, RADIUS, RAISED);
    ui.put(
        r.shrink2(Vec2::new(14.0, 9.0)),
        egui::Label::new(galley).selectable(true),
    );
}

fn reply(ui: &mut Ui, m: &ChatMessage, i: usize, last: bool) -> Option<Ask> {
    let mut ask = None;
    let streaming = m.status == MsgStatus::Streaming;
    if !m.reasoning.is_empty() {
        let thinking = streaming && m.content.is_empty();
        let title = if thinking { "Thinking" } else { "Thought process" };
        egui::CollapsingHeader::new(RichText::new(title).font(body(13.0)).color(TEXT_2))
            .id_salt(("reasoning", i))
            .default_open(thinking)
            .show(ui, |ui| para(ui, m.reasoning.trim(), 13.0, TEXT_3));
    }
    if !m.content.is_empty() {
        ask = markdown::show(ui, &m.content, i).map(Ask::Copy);
    } else if streaming && m.reasoning.is_empty() {
        ui.horizontal(|ui| {
            ui.add(egui::Spinner::new().size(14.0).color(ICE));
            ui.label(RichText::new("Reading the prompt").font(body(13.0)).color(TEXT_3));
        });
    }
    if let MsgStatus::Error(e) = &m.status {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(Icon::Warning.glyph()).font(icon_font(13.0)).color(BAD));
            ui.label(RichText::new(format!("Reply failed: {e}")).font(body(13.5)).color(BAD));
        });
    }
    if streaming {
        return ask;
    }
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(RichText::new(stats_line(m)).font(body(12.5)).color(TEXT_3));
        ui.add_space(6.0);
        if !m.content.is_empty() && icon_btn(ui, Icon::Copy, "Copy reply").clicked() {
            ask = Some(Ask::Copy(m.content.clone()));
        }
        if last && icon_btn(ui, Icon::Refresh, "Ask again").clicked() {
            ask = Some(Ask::Retry);
        }
    });
    ask
}

pub fn stats_line(m: &ChatMessage) -> String {
    let mut parts = Vec::new();
    if m.status == MsgStatus::Stopped {
        parts.push("Stopped".to_string());
    }
    if let Some(t) = m.stats.first_token {
        parts.push(format!("First token {} ms", t.as_millis()));
    }
    if let Some(t) = m.stats.engine_tok_s {
        parts.push(format!("{} tok/s", compact(t as f32, 1)));
    }
    if !m.stats.total.is_zero() {
        parts.push(format!("{:.1} s total", m.stats.total.as_secs_f32()));
    }
    if m.stats.hit_limit {
        parts.push("hit the length limit".to_string());
    }
    parts.join(", ")
}
