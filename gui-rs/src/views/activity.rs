//! Activity: everything the app and its children said, filterable and searchable.

use crate::app::{level_mark, page_head, TrillApp};
use crate::controller::{log_text, SharedState};
use crate::parsers::{LogEntry, LogLevel, LogSource};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align2, Color32, Pos2, Rect, Sense, Ui, Vec2};
use std::sync::Arc;

const SOURCES: [(LogSource, &str); 5] = [
    (LogSource::System, "App"),
    (LogSource::Hunt, "Hunt"),
    (LogSource::Deploy, "Deploy"),
    (LogSource::Serve, "Engine"),
    (LogSource::Tunnel, "Tunnel"),
];
const ROW_H: f32 = 22.0;

#[derive(Debug, Clone)]
pub struct LogView {
    pub query: String,
    /// `None` shows every source.
    pub source: Option<LogSource>,
    pub problems: bool,
    pub follow: bool,
    pub selected: Option<u64>,
}

impl Default for LogView {
    fn default() -> Self {
        Self {
            query: String::new(),
            source: None,
            problems: false,
            follow: true,
            selected: None,
        }
    }
}

impl LogView {
    pub fn matches(&self, e: &LogEntry, query_lower: &str) -> bool {
        self.source.is_none_or(|s| s == e.source)
            && (!self.problems || matches!(e.level, LogLevel::Warn | LogLevel::Error))
            && (query_lower.is_empty()
                || e.text.to_lowercase().contains(query_lower)
                || e.tag.to_lowercase().contains(query_lower))
    }
}

pub fn level_color(level: LogLevel) -> Color32 {
    match level {
        LogLevel::Muted => DIM,
        other => level_mark(other).1,
    }
}

/// `time  ●  [TAG]  text` on one line.
pub fn log_line(ui: &Ui, r: Rect, e: &LogEntry, with_tag: bool) {
    let t = text(ui, r.left_center(), Align2::LEFT_CENTER, &e.ts, mono(12.0), TEXT_3);
    ui.painter()
        .circle_filled(Pos2::new(t.max.x + 13.0, r.center().y), 3.0, level_color(e.level));
    let mut x = t.max.x + 26.0;
    if with_tag {
        text(ui, Pos2::new(x, r.center().y), Align2::LEFT_CENTER, &e.tag, mono(12.0), TEXT_3);
        x += 58.0;
    }
    let ink = match e.level {
        LogLevel::Error => BAD,
        LogLevel::Warn | LogLevel::Ok => TEXT,
        _ => TEXT_2,
    };
    elided(
        ui,
        Pos2::new(x, r.center().y),
        Align2::LEFT_CENTER,
        &e.text,
        mono(12.0),
        ink,
        r.max.x - x,
    );
}

impl TrillApp {
    pub fn activity_view(&mut self, ui: &mut Ui, snap: &SharedState) {
        let q = self.logs.query.trim().to_lowercase();
        let rows: Vec<&Arc<LogEntry>> = snap
            .logs
            .iter()
            .filter(|e| self.logs.matches(e, &q))
            .collect();

        page_head(ui, "Activity", |ui| {
            if Btn::new("Clear", Kind::Ghost).icon(Icon::Trash).show(ui).clicked() {
                self.ctrl.clear_logs();
                self.logs.selected = None;
            }
            let any = !rows.is_empty();
            if Btn::new("Save", Kind::Ghost).icon(Icon::Save).enabled(any).show(ui).clicked() {
                self.ctrl.save_log(&log_text(rows.iter().copied()));
            }
            if Btn::new("Copy", Kind::Ghost).icon(Icon::Copy).enabled(any).show(ui).clicked() {
                self.copy(ui.ctx(), log_text(rows.iter().copied()), "Log");
            }
            field(
                ui,
                egui::TextEdit::singleline(&mut self.logs.query).hint_text(hint("Search the log")),
                200.0,
            );
        });

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if chip(ui, "Everything", None, self.logs.source.is_none()).clicked() {
                self.logs.source = None;
            }
            for (src, label) in SOURCES {
                let n = snap.logs.iter().filter(|e| e.source == src).count();
                if n > 0 || self.logs.source == Some(src) {
                    let on = self.logs.source == Some(src);
                    if chip(ui, label, Some(n), on).clicked() {
                        self.logs.source = (!on).then_some(src);
                    }
                }
            }
            ui.add_space(8.0);
            if chip(ui, "Problems only", None, self.logs.problems).clicked() {
                self.logs.problems = !self.logs.problems;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                switch(ui, &mut self.logs.follow, "Follow");
            });
        });
        ui.add_space(4.0);

        let chosen = self
            .logs
            .selected
            .and_then(|id| rows.iter().find(|e| e.id == id).map(|e| Arc::clone(e)));
        let area = ui.available_rect_before_wrap();
        let detail_h = if chosen.is_some() { 116.0 } else { 0.0 };
        let gap = if chosen.is_some() { 12.0 } else { 0.0 };
        let list = Rect::from_min_max(area.min, area.max - Vec2::new(0.0, detail_h + gap));
        paint_card(ui, list);
        if rows.is_empty() {
            let (title, hint) = if snap.logs.is_empty() {
                ("Nothing logged yet", "Hunts, deploys and the engine all write here.")
            } else {
                ("No lines match", "Loosen the filters or the search.")
            };
            inside(ui, list.shrink(16.0), |ui| empty_state(ui, Icon::Search, title, hint));
        } else {
            inside(ui, list.shrink2(Vec2::new(6.0, 8.0)), |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                egui::ScrollArea::vertical()
                    .id_salt("log")
                    .auto_shrink([false, false])
                    .stick_to_bottom(self.logs.follow)
                    .show_rows(ui, ROW_H, rows.len(), |ui, range| {
                        for e in &rows[range] {
                            let (r, resp) = ui.allocate_exact_size(
                                Vec2::new(ui.available_width(), ROW_H),
                                Sense::click(),
                            );
                            let on = self.logs.selected == Some(e.id);
                            if on || resp.hovered() {
                                ui.painter().rect_filled(
                                    r,
                                    RADIUS_SM,
                                    if on { RAISED_HOVER } else { HOVER },
                                );
                            }
                            log_line(ui, r.shrink2(Vec2::new(10.0, 0.0)), e, true);
                            if resp.clicked() {
                                self.logs.selected = (!on).then_some(e.id);
                            }
                        }
                    });
            });
        }
        if let Some(e) = chosen {
            let r = Rect::from_min_max(Pos2::new(area.min.x, area.max.y - detail_h), area.max);
            card(ui, r, |ui| {
                card_head(ui, &format!("{} at {}", e.tag, e.ts), |ui| {
                    if icon_btn(ui, Icon::Cross, "Close").clicked() {
                        self.logs.selected = None;
                    }
                    if icon_btn(ui, Icon::Copy, "Copy this line").clicked() {
                        self.copy(ui.ctx(), e.text.clone(), "Line");
                    }
                });
                egui::ScrollArea::vertical().id_salt("detail").show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&e.text).font(mono(12.5)).color(TEXT_2),
                        )
                        .selectable(true)
                        .wrap(),
                    );
                });
            });
        }
    }
}
