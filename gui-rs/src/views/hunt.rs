//! Hunt: choose targets, strategy & budget guardrails, watch every try land, and learn best windows.

use crate::app::{page_head, preset_combo, TrillApp, View};
use crate::config::{accelerator_by_key, accelerator_label, HuntStrategy, WorkloadPreset, ACCELERATORS};
use crate::controller::SharedState;
use crate::hunt::{rank_roi_for_workload, HuntPhase, HuntStatus, HuntTracker, Lane, Outcome};
use crate::parsers::{human_duration, LogSource};
use crate::process::tool_found;
use crate::store::{best_windows, heatmap_from_history, hours_from_history};
use crate::theme::*;
use crate::views::activity::log_line;
use crate::widgets::*;
use egui::{Align2, Color32, Pos2, Rect, Sense, StrokeKind, Ui, Vec2};

const REFUSED: Color32 = Color32::from_rgb(0x66, 0x70, 0x7F);
const DAYS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

impl TrillApp {
    pub fn hunt_view(&mut self, ui: &mut Ui, snap: &SharedState, now: f64) {
        page_head(ui, "Hunt", |ui| {
            if snap.hunt_running {
                if Btn::new("Stop hunt", Kind::Danger).icon(Icon::Stop).show(ui).clicked() {
                    self.ctrl.stop_hunt();
                }
            } else if Btn::new("Start hunt", Kind::Primary).icon(Icon::Play).show(ui).clicked() {
                self.start_hunt(false);
            }
            let picked = segmented(
                ui,
                &["One target", "Race several"],
                self.s.race as usize,
                !snap.hunt_running,
            );
            if let Some(i) = picked {
                self.s.race = i == 1;
                if !self.s.race {
                    self.s.targets.truncate(1);
                }
            }
        });

        let full_h = ui.available_height();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 12.0;
            let top = ui.cursor().min.y;
            self.hunt_banners(ui, snap);
            self.target_cards(ui, snap, now);
            self.autopilot_roi_bar(ui, snap);
            self.hunt_status(ui, snap, now);

            let used = ui.cursor().min.y - top;
            let r = row(ui, (full_h - used - 2.0).max(248.0));
            let cols = split(r, &[1.15, 1.0], 12.0);
            card(ui, cols[0], |ui| self.hunt_log(ui, snap));
            card(ui, cols[1], |ui| past_hunts(ui, snap, now));
        });
    }

    fn hunt_banners(&mut self, ui: &mut Ui, snap: &SharedState) {
        if !tool_found(&self.ctrl.tools.colab) && !self.ctrl.offline {
            banner(
                ui,
                Icon::Warning,
                WARN,
                "The colab command was not found. Install it with: uv tool install google-colab-cli",
                |_| {},
            );
        }
        if let Some(cmd) = &snap.hunt.remediation {
            let msg = format!("Authentication expired. Run: {cmd}");
            let cmd_copy = cmd.clone();
            banner(ui, Icon::Warning, BAD, &msg, |ui| {
                if Btn::new("Copy fix", Kind::Secondary).height(30.0).show(ui).clicked() {
                    self.copy(ui.ctx(), cmd_copy, "Auth command");
                }
            });
        }
        if let Some(reason) = &snap.hunt.budget_blocked_reason {
            banner(ui, Icon::Warning, WARN, reason, |ui| {
                if Btn::new("Settings", Kind::Ghost).height(30.0).show(ui).clicked() {
                    self.go(View::Settings);
                }
            });
        }
        let orphans: Vec<_> = snap.sessions.iter().filter(|s| s.orphan).collect();
        if !orphans.is_empty() {
            let burn: f32 = orphans
                .iter()
                .filter_map(|s| accelerator_by_key(&s.hw_key).map(|a| a.est_cu_per_hr))
                .sum();
            let msg = format!(
                "{} orphan browser session(s) detected (~{burn:.1} CU/hr est.). Adopt or stop in Serve.",
                orphans.len()
            );
            banner(ui, Icon::Warning, WARN, &msg, |ui| {
                if Btn::new("Open Serve", Kind::Secondary).height(30.0).show(ui).clicked() {
                    self.go(View::Serve);
                }
            });
        }
        if let Some(ext) = snap.external.first() {
            let msg = format!(
                "{} is already hunting outside this app (PID {})",
                ext.script, ext.pid
            );
            banner(ui, Icon::Warning, WARN, &msg, |ui| {
                if Btn::new("Dismiss", Kind::Ghost).height(30.0).show(ui).clicked() {
                    self.ctrl.dismiss_external();
                }
                if Btn::new("Start anyway", Kind::Secondary).height(30.0).show(ui).clicked() {
                    self.start_hunt(true);
                }
            });
        }
    }

    fn target_cards(&mut self, ui: &mut Ui, snap: &SharedState, now: f64) {
        // Two compact rows keep all 7 TPU/GPU targets readable even at 960x640.
        let top_row = &ACCELERATORS[..4];
        let bot_row = &ACCELERATORS[4..];
        let draw_row = |ui: &mut Ui, items: &[crate::config::AcceleratorSpec], app: &mut TrillApp| {
            let r = row(ui, 88.0);
            let weights: Vec<f32> = vec![1.0; items.len()];
            for (acc, r) in items.iter().zip(split(r, &weights, 10.0)) {
                let on = app.s.targets.iter().any(|t| t == acc.key);
                let sense = if snap.hunt_running { Sense::hover() } else { Sense::click() };
                let resp = ui.interact(r, ui.id().with(acc.key), sense);
                resp.widget_info(|| {
                    egui::WidgetInfo::selected(
                        egui::WidgetType::Checkbox,
                        !snap.hunt_running,
                        on,
                        acc.label,
                    )
                });
                let hover = ui.ctx().animate_bool_with_time(
                    resp.id,
                    resp.hovered() && !snap.hunt_running,
                    0.14,
                );
                let (fill, edge) = if on {
                    (mix(PANEL, ICE, 0.09), tint(ICE, 0.65))
                } else {
                    (mix(PANEL, RAISED, hover), mix(HAIRLINE, EDGE, hover))
                };
                ui.painter()
                    .rect(r, RADIUS, fill, stroke(1.0, edge), StrokeKind::Inside);
                let inner = r.shrink2(Vec2::new(12.0, 10.0));
                let ink = if on || !snap.hunt_running { TEXT } else { TEXT_3 };
                text(ui, inner.left_top(), Align2::LEFT_TOP, acc.label, semibold(14.0), ink);
                if on {
                    paint_icon(
                        ui,
                        Pos2::new(inner.max.x - 6.0, inner.min.y + 8.0),
                        Icon::Check,
                        12.0,
                        ICE,
                    );
                } else {
                    text(
                        ui,
                        inner.right_top() + Vec2::new(0.0, 1.0),
                        Align2::RIGHT_TOP,
                        format!("~{:.1}/hr", acc.est_cu_per_hr),
                        body(11.0),
                        TEXT_3,
                    );
                }
                elided(
                    ui,
                    inner.left_top() + Vec2::new(0.0, 21.0),
                    Align2::LEFT_TOP,
                    &format!("{} · {:.0} TF/CU", acc.memory, acc.tflops_per_cu()),
                    body(12.0),
                    TEXT_2,
                    inner.width(),
                );
                let lane = snap.hunt.lane(acc.key).filter(|_| snap.hunt_running);
                let last = lane.map_or_else(
                    || format!("~{:.1} tok/s/CU · {}", acc.tok_s_per_cu(), acc.spec),
                    |l| l.status(now),
                );
                elided(
                    ui,
                    inner.left_bottom(),
                    Align2::LEFT_BOTTOM,
                    &last,
                    body(11.5),
                    if lane.is_some() { TEXT } else { TEXT_3 },
                    inner.width(),
                );
                focus_ring(ui, r, &resp);
                if resp.clicked() {
                    app.toggle_target(acc.key, on);
                }
                if !snap.hunt_running {
                    resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                }
            }
        };
        draw_row(ui, top_row, self);
        ui.add_space(2.0);
        draw_row(ui, bot_row, self);
    }

    fn autopilot_roi_bar(&mut self, ui: &mut Ui, snap: &SharedState) {
        let r = row(ui, 42.0);
        card(ui, r, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.label(
                    egui::RichText::new("Auto-Pilot ROI")
                        .font(semibold(12.5))
                        .color(ICE),
                );
                egui::ComboBox::from_id_salt("autopilot-workload")
                    .width(136.0)
                    .selected_text(self.s.hunt.workload.label())
                    .show_ui(ui, |ui| {
                        for wp in WorkloadPreset::ALL {
                            ui.selectable_value(&mut self.s.hunt.workload, wp, wp.label());
                        }
                    });
                let ranked = rank_roi_for_workload(self.s.hunt.workload);
                let best = ranked.first();
                let badge = snap
                    .hunt
                    .winner_roi_summary
                    .clone()
                    .or_else(|| best.map(|b| format!("Best: {}", b.format_short())))
                    .unwrap_or_else(|| "No fit".into());
                let badge_color = if snap.hunt.winner_roi_summary.is_some() {
                    GOOD
                } else if best.is_some_and(|b| b.fits) {
                    TEXT
                } else {
                    WARN
                };
                ui.label(
                    egui::RichText::new(badge)
                        .font(body(12.0))
                        .color(badge_color),
                )
                .on_hover_text(
                    "Analytical [MODELLED] ROI estimate. Serving-core hooks (turbo_kv, adaptive_spec, chunked_scheduler) are module-ready, not yet wired in engine.py.",
                );
                if let Some(b) = best.filter(|b| b.fits) {
                    let already = self.s.targets.len() == 1 && self.s.targets[0] == b.key;
                    if !snap.hunt_running
                        && !already
                        && Btn::new("Use best", Kind::Ghost).height(24.0).show(ui).clicked()
                    {
                        self.s.race = false;
                        self.s.targets = vec![b.key.into()];
                    }
                }
            });
        });
    }

    fn toggle_target(&mut self, key: &str, on: bool) {
        if !self.s.race {
            self.s.targets = vec![key.into()];
        } else if !on {
            self.s.targets.push(key.into());
        } else if self.s.targets.len() > 1 {
            self.s.targets.retain(|t| t != key);
        }
    }

    fn hunt_status(&mut self, ui: &mut Ui, snap: &SharedState, now: f64) {
        let h = &snap.hunt;
        let started = h.status != HuntStatus::Idle;
        let lanes = h.lanes.len().max(1);
        let lane_h = if lanes > 1 { 20.0 } else { 26.0 };
        let ledger_h = lanes as f32 * lane_h;
        let height = 32.0 + 58.0 + 14.0 + ledger_h + 8.0 + 18.0 + 16.0 + 30.0;
        let r = row(ui, height);
        card(ui, r, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let head = row(ui, 58.0);
            let stats_w = if started { 330.0 } else { 0.0 };
            let left = Rect::from_min_max(
                head.min,
                Pos2::new(head.max.x - stats_w - 16.0, head.max.y),
            );
            let color = match h.status {
                HuntStatus::Locked => GOOD,
                HuntStatus::Failed => BAD,
                _ => TEXT,
            };
            elided(
                ui,
                left.left_top() - Vec2::new(0.0, 4.0),
                Align2::LEFT_TOP,
                &h.headline(now),
                semibold(26.0),
                color,
                left.width(),
            );
            elided(
                ui,
                left.left_top() + Vec2::new(0.0, 35.0),
                Align2::LEFT_TOP,
                &h.subline(now),
                body(13.5),
                TEXT_2,
                left.width(),
            );
            if started {
                let right = Rect::from_min_max(
                    Pos2::new(head.max.x - stats_w, head.min.y + 2.0),
                    head.max,
                );
                let stats = [
                    ("Elapsed", human_duration(h.elapsed(now))),
                    ("Tries", h.tries().to_string()),
                    ("Refused", h.count(Outcome::Refused).to_string()),
                    ("Timed out", h.count(Outcome::TimedOut).to_string()),
                ];
                for ((label, value), c) in
                    stats.iter().zip(split(right, &[1.35, 0.8, 1.0, 1.0], 12.0))
                {
                    figure(ui, c, label, value, 18.0);
                }
            }
            ui.add_space(14.0);

            let area = row(ui, ledger_h);
            ledger(ui, area, h, lane_h, self.s.hunt.max_cycles, self.s.reduce_motion);
            ui.add_space(8.0);
            let legend = row(ui, 18.0);
            ledger_legend(ui, legend);
            ui.add_space(16.0);

            let foot = row(ui, 30.0);
            inside_with(
                ui,
                foot,
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    if h.status == HuntStatus::Locked && !snap.serve.phase.is_active() && !snap.live
                    {
                        if Btn::new("Deploy and serve", Kind::Primary)
                            .icon(Icon::Serve)
                            .height(30.0)
                            .enabled(snap.active_session().is_some_and(|s| !s.orphan))
                            .show(ui)
                            .clicked()
                        {
                            self.start_serve(snap, false);
                        }
                    } else {
                        switch(ui, &mut self.s.auto_serve, "When it locks, deploy and serve")
                            .on_hover_text(
                                "The model is loading by the time you come back. \
                                 The session bills from the moment it locks either way.",
                            );
                    }
                    preset_combo(ui, &mut self.s.preset, &snap.catalog, 170.0);
                    ui.add_space(6.0);
                    egui::ComboBox::from_id_salt("hunt-strategy")
                        .width(106.0)
                        .selected_text(self.s.hunt.strategy.label())
                        .show_ui(ui, |ui| {
                            for st in HuntStrategy::ALL {
                                ui.selectable_value(&mut self.s.hunt.strategy, st, st.label());
                            }
                        });
                    if self.s.hunt.max_units > 0 || self.s.hunt.min_reserve_units > 0 {
                        let cap = if self.s.hunt.max_units > 0 {
                            format!("Cap {} CU", self.s.hunt.max_units)
                        } else {
                            "No cap".into()
                        };
                        let res = if self.s.hunt.min_reserve_units > 0 {
                            format!(" · Res {}", self.s.hunt.min_reserve_units)
                        } else {
                            String::new()
                        };
                        ui.label(egui::RichText::new(format!("{cap}{res}")).font(body(11.5)).color(TEXT_3));
                    } else if let Some(h) = snap.runway_hours() {
                        ui.label(
                            egui::RichText::new(format!("Runway {}", human_duration(h * 3600.0)))
                                .font(body(11.5))
                                .color(if h < 2.0 { WARN } else { TEXT_3 }),
                        );
                    }
                },
            );
        });
    }

    fn hunt_log(&mut self, ui: &mut Ui, snap: &SharedState) {
        card_head(ui, "Latest activity", |ui| {
            if Btn::new("Open log", Kind::Ghost).height(26.0).show(ui).clicked() {
                self.go(View::Activity);
            }
        });
        ui.add_space(2.0);
        let rect = ui.available_rect_before_wrap();
        let fit = (rect.height() / 22.0).floor().max(1.0) as usize;
        let rows: Vec<_> = snap
            .logs
            .iter()
            .rev()
            .filter(|e| matches!(e.source, LogSource::Hunt | LogSource::System))
            .take(fit)
            .collect();
        if rows.is_empty() {
            empty_state(ui, Icon::Activity, "Quiet so far", "Each answer from Colab shows up here.");
            return;
        }
        ui.spacing_mut().item_spacing.y = 0.0;
        for e in rows.into_iter().rev() {
            let r = row(ui, 22.0);
            log_line(ui, r, e, false);
        }
    }
}

/// One cell per try, one row per target. It fills left to right, so it is the progress bar and
/// the history at the same time.
fn ledger(
    ui: &mut Ui,
    area: Rect,
    h: &HuntTracker,
    lane_h: f32,
    planned: u32,
    still: bool,
) {
    let idle = [Lane {
        key: String::new(),
        cycle: 0,
        phase: HuntPhase::Starting,
        wait_secs: 0,
        wait_until: None,
        last_http: None,
        error_class: None,
        circuit_state: "closed".into(),
        attempts: Vec::new(),
    }];
    let lanes: &[Lane] = if h.lanes.is_empty() { &idle } else { &h.lanes };
    let total = if h.max_cycles > 0 { h.max_cycles } else { planned }.max(1) as usize;
    let label_w = if lanes.len() > 1 { 84.0 } else { 0.0 };
    let width = area.width() - label_w;
    let pitch = (width / total as f32).clamp(5.0, 26.0);
    let shown = ((width / pitch) as usize).min(total);
    let gap = if pitch < 8.0 { 1.5 } else { 2.0 };
    let pulse = if still {
        1.0
    } else {
        0.65 + 0.35 * (ui.input(|i| i.time) * 3.2).sin() as f32
    };
    let pointer = ui.ctx().pointer_hover_pos();
    let mut tip: Option<String> = None;

    for (li, lane) in lanes.iter().enumerate() {
        let y = area.min.y + li as f32 * lane_h;
        if label_w > 0.0 {
            text(
                ui,
                Pos2::new(area.min.x, y + lane_h / 2.0),
                Align2::LEFT_CENTER,
                accelerator_label(&lane.key),
                body(12.5),
                TEXT_2,
            );
        }
        // Long hunts scroll: keep the newest try in view with some room ahead of it.
        let first = (lane.attempts.len() + shown / 8).saturating_sub(shown).min(total - shown);
        for i in 0..shown {
            let slot = Rect::from_min_size(
                Pos2::new(area.min.x + label_w + i as f32 * pitch, y + 2.0),
                Vec2::new(pitch - gap, lane_h - 4.0),
            );
            let attempt = lane.attempts.get(first + i);
            // Outcomes differ in height as well as colour.
            let (color, inset) = match attempt.map(|a| a.outcome) {
                None => (white(12), 0.0),
                Some(Outcome::Refused) => (REFUSED, 0.0),
                Some(Outcome::TimedOut) => (WARN, slot.height() * 0.28),
                Some(Outcome::Pending) => (tint(ICE, pulse), 0.0),
                Some(Outcome::Granted) => (GOOD, -2.0),
            };
            let cell = slot.shrink2(Vec2::new(0.0, inset));
            ui.painter().rect_filled(cell, 2.0, color);
            if let (Some(a), Some(p)) = (attempt, pointer) {
                if slot.expand2(Vec2::new(gap / 2.0, 2.0)).contains(p) {
                    let what = match a.outcome {
                        Outcome::Refused => "refused",
                        Outcome::TimedOut => "timed out",
                        Outcome::Pending => "waiting for an answer",
                        Outcome::Granted => "granted",
                    };
                    tip = Some(format!("Try {}, {:02}:00 hour: {what}", a.cycle, a.hour));
                }
            }
        }
    }
    let resp = ui.interact(area, ui.id().with("ledger"), Sense::hover());
    if let Some(t) = tip {
        resp.on_hover_text_at_pointer(t);
    }
}

fn ledger_legend(ui: &Ui, r: Rect) {
    let mut x = r.min.x;
    for (label, color) in [
        ("Refused", REFUSED),
        ("Timed out", WARN),
        ("Asking now", ICE),
        ("Granted", GOOD),
        ("Still to try", white(26)),
    ] {
        let c = Rect::from_center_size(Pos2::new(x + 4.0, r.center().y), Vec2::new(8.0, 10.0));
        ui.painter().rect_filled(c, 2.0, color);
        let t = text(
            ui,
            Pos2::new(x + 15.0, r.center().y),
            Align2::LEFT_CENTER,
            label,
            body(12.0),
            TEXT_3,
        );
        x = t.max.x + 18.0;
    }
}

fn past_hunts(ui: &mut Ui, snap: &SharedState, now: f64) {
    let hist = &snap.history;
    let locked = hist.iter().filter(|r| r.outcome == "locked").count();
    let best = if hist.is_empty() {
        None
    } else {
        best_windows(hist, None, 1).into_iter().next()
    };
    card_head(ui, "Past hunts", |ui| {
        if let Some((hour, mean, _, _)) = best {
            ui.label(
                egui::RichText::new(format!("Best {hour:02}:00 ({:.0}%)", mean * 100.0))
                    .font(body(12.0))
                    .color(GOOD),
            );
            ui.add_space(6.0);
        }
        if !hist.is_empty() {
            ui.label(
                egui::RichText::new(format!("{locked} of {} locked", hist.len()))
                    .font(body(12.5))
                    .color(TEXT_3),
            );
        }
    });
    if hist.is_empty() {
        empty_state(
            ui,
            Icon::Clock,
            "No finished hunts yet",
            "Results collect here, so you can see which hours Colab actually grants.",
        );
        return;
    }
    ui.spacing_mut().item_spacing.y = 0.0;
    hour_strip(ui, snap);
    ui.add_space(4.0);
    weekday_heatmap(ui, snap, now);
    ui.add_space(8.0);
    egui::ScrollArea::vertical()
        .id_salt("past-hunts")
        .auto_shrink([false, false])
        .show_rows(ui, 24.0, hist.len(), |ui, range| {
            for rec in &hist[range] {
                let r = row(ui, 24.0);
                let color = match rec.outcome.as_str() {
                    "locked" => GOOD,
                    "failed" => BAD,
                    "exhausted" => WARN,
                    _ => REFUSED,
                };
                ui.painter()
                    .circle_filled(r.left_center() + Vec2::new(5.0, 0.0), 3.5, color);
                let when = text(
                    ui,
                    r.right_center(),
                    Align2::RIGHT_CENTER,
                    &rec.when,
                    body(12.5),
                    TEXT_3,
                );
                let targets = rec
                    .locked_key
                    .as_deref()
                    .map(|k| accelerator_label(k).to_string())
                    .unwrap_or_else(|| {
                        rec.targets
                            .iter()
                            .map(|t| accelerator_label(t))
                            .collect::<Vec<_>>()
                            .join(", ")
                    });
                let tries = if rec.tries == 1 { "try" } else { "tries" };
                let line = format!(
                    "{targets} {} after {} {tries}, {}",
                    if rec.outcome == "exhausted" { "refused" } else { &rec.outcome },
                    rec.tries,
                    human_duration(rec.duration_s)
                );
                elided(
                    ui,
                    r.left_center() + Vec2::new(17.0, 0.0),
                    Align2::LEFT_CENTER,
                    &line,
                    body(13.0),
                    TEXT_2,
                    when.min.x - r.min.x - 27.0,
                );
            }
        });
}

/// Tries by local hour, with a mark on hours that produced a lock.
fn hour_strip(ui: &mut Ui, snap: &SharedState) {
    let hours = hours_from_history(&snap.history);
    let peak = hours.iter().map(|h| h.0).max().unwrap_or(0).max(1) as f32;
    let caption = row(ui, 18.0);
    text(
        ui,
        caption.left_center(),
        Align2::LEFT_CENTER,
        "Tries by hour of day, a dot marks a lock",
        body(12.0),
        TEXT_3,
    );
    let r = row(ui, 56.0);
    let bars = Rect::from_min_max(r.min + Vec2::new(0.0, 12.0), r.max - Vec2::new(0.0, 16.0));
    let slots = split(bars, &[1.0; 24], 2.0);
    let pointer = ui.ctx().pointer_hover_pos();
    let mut tip = None;
    for (hour, (slot, (tries, locks))) in slots.iter().zip(hours).enumerate() {
        let h = if tries == 0 {
            1.0
        } else {
            (tries as f32 / peak * slot.height()).max(3.0)
        };
        let bar = Rect::from_min_max(Pos2::new(slot.min.x, slot.max.y - h), slot.max);
        let color = if tries == 0 { white(20) } else { SERIES_1 };
        ui.painter().rect_filled(
            bar,
            egui::CornerRadius {
                nw: 2,
                ne: 2,
                sw: 0,
                se: 0,
            },
            color,
        );
        if locks > 0 {
            ui.painter()
                .circle_filled(Pos2::new(slot.center().x, bar.min.y - 5.0), 3.0, GOOD);
        }
        if hour % 6 == 0 {
            text(
                ui,
                Pos2::new(slot.min.x, bars.max.y + 3.0),
                Align2::LEFT_TOP,
                format!("{hour:02}:00"),
                body(11.0),
                TEXT_3,
            );
        }
        if pointer.is_some_and(|p| {
            slot.x_range().expand(1.0).contains(p.x) && r.y_range().contains(p.y)
        }) {
            tip = Some(format!("{hour:02}:00 to {hour:02}:59: {tries} tries, {locks} locked"));
        }
    }
    let resp = ui.interact(r, ui.id().with("hours"), Sense::hover());
    if let Some(t) = tip {
        resp.on_hover_text_at_pointer(t);
    }
}

/// Compact 7x24 Bayesian availability heatmap (weekday x local hour).
fn weekday_heatmap(ui: &mut Ui, snap: &SharedState, now: f64) {
    let map = heatmap_from_history(&snap.history, None, now);
    let r = row(ui, 42.0);
    let label_w = 28.0;
    let grid = Rect::from_min_max(Pos2::new(r.min.x + label_w, r.min.y), r.max);
    let cell_w = grid.width() / 24.0;
    let cell_h = grid.height() / 7.0;
    let pointer = ui.ctx().pointer_hover_pos();
    let mut tip = None;
    for (d, row_vals) in map.iter().enumerate() {
        if d % 2 == 0 {
            text(
                ui,
                Pos2::new(r.min.x, grid.min.y + (d as f32 + 0.5) * cell_h),
                Align2::LEFT_CENTER,
                DAYS[d],
                body(9.0),
                TEXT_3,
            );
        }
        for (h, &p) in row_vals.iter().enumerate() {
            let cell = Rect::from_min_size(
                Pos2::new(grid.min.x + h as f32 * cell_w + 0.5, grid.min.y + d as f32 * cell_h + 0.5),
                Vec2::new((cell_w - 1.0).max(1.0), (cell_h - 1.0).max(1.0)),
            );
            let alpha = ((p.clamp(0.05, 0.95) - 0.05) / 0.90).clamp(0.08, 1.0);
            let color = mix(white(16), GOOD, alpha * 0.85);
            ui.painter().rect_filled(cell, 1.0, color);
            if pointer.is_some_and(|pt| cell.contains(pt)) {
                tip = Some(format!("{} {:02}:00: {:.0}% posterior avail.", DAYS[d], h, p * 100.0));
            }
        }
    }
    let resp = ui.interact(grid, ui.id().with("heatmap"), Sense::hover());
    if let Some(t) = tip {
        resp.on_hover_text_at_pointer(t);
    }
}
