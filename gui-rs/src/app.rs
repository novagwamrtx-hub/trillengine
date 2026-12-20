//! Main `eframe::App` — Obsidian Glass layout faithful to `trill_hunt_ui_concept.jpg`.

use crate::config::{accelerator_by_key, HuntSettings, ACCELERATORS, MODEL_PRESETS, SERVE_PORT};
use crate::controller::{Controller, ServePhase, SharedState};
use crate::parsers::{now_unix, HuntStatus, LogLevel};
use crate::process::{dashboard_url, open_browser};
use crate::theme::{
    self, apply_obsidian_theme, font_body, font_meta, font_mono, font_mono_small, font_section,
    font_title, paint_glow_dot, paint_progress_bar, paint_sparkline, panel_frame, AMBER, BG_CANVAS,
    BG_PANEL, BG_SURFACE, BG_SURFACE_HOVER, BORDER_STRONG, BORDER_SUBTLE, CYAN, CYAN_BORDER,
    CYAN_SOFT, EMERALD, HAIRLINE, RED, TEXT_FAINT, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};
use egui::{
    Align, Color32, CornerRadius, Key, Layout, Pos2, Rect, RichText, ScrollArea, Sense, Stroke,
    TextureHandle, TextureOptions, Ui, Vec2,
};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PaletteAction {
    StartV6e1,
    StartParallelApex,
    StopHunt,
    RefreshStatus,
    DeployAndServe,
    OpenDashboard,
    StopActiveSession,
    ClearLog,
    ToggleBeep,
}

struct PaletteItem {
    action: PaletteAction,
    label: &'static str,
    hint: &'static str,
}

const PALETTE_ITEMS: &[PaletteItem] = &[
    PaletteItem {
        action: PaletteAction::StartV6e1,
        label: "Start TPU v6e-1 Hunt",
        hint: "hunt_tpu_v6e1.py",
    },
    PaletteItem {
        action: PaletteAction::StartParallelApex,
        label: "Start Parallel Apex Hunt",
        hint: "v6e1 · g4 · a100 · v5e1",
    },
    PaletteItem {
        action: PaletteAction::StopHunt,
        label: "Stop Active Hunt",
        hint: "tree-kill child",
    },
    PaletteItem {
        action: PaletteAction::RefreshStatus,
        label: "Refresh Usage & Sessions",
        hint: "colab usage/sessions",
    },
    PaletteItem {
        action: PaletteAction::DeployAndServe,
        label: "Deploy & Serve :8000",
        hint: "deploy · serve · tunnel",
    },
    PaletteItem {
        action: PaletteAction::OpenDashboard,
        label: "Open :8000/dashboard",
        hint: "browser",
    },
    PaletteItem {
        action: PaletteAction::StopActiveSession,
        label: "Stop Active Session",
        hint: "colab stop",
    },
    PaletteItem {
        action: PaletteAction::ClearLog,
        label: "Clear Activity Log",
        hint: "timeline",
    },
    PaletteItem {
        action: PaletteAction::ToggleBeep,
        label: "Toggle Beep on Lock",
        hint: "audio chime",
    },
];

pub struct TrillApp {
    ctrl: Arc<Controller>,
    emblem: Option<TextureHandle>,
    // Selection state
    selected_targets: Vec<String>,
    parallel_mode: bool,
    selected_preset_idx: usize,
    settings: HuntSettings,
    auto_scroll: bool,
    // Overlays
    settings_open: bool,
    palette_open: bool,
    palette_query: String,
    palette_index: usize,
    palette_focus_pending: bool,
    confirm_stop_session: Option<String>,
}

impl TrillApp {
    pub fn new(cc: &eframe::CreationContext<'_>, emblem_rgba: Option<(Vec<u8>, [usize; 2])>) -> Self {
        apply_obsidian_theme(&cc.egui_ctx);
        let emblem = emblem_rgba.map(|(rgba, size)| {
            let color_image = egui::ColorImage::from_rgba_unmultiplied(size, &rgba);
            cc.egui_ctx
                .load_texture("trill-emblem", color_image, TextureOptions::LINEAR)
        });
        let ctrl = Controller::new(cc.egui_ctx.clone());
        Self {
            ctrl,
            emblem,
            selected_targets: vec!["v6e1".to_string()],
            parallel_mode: false,
            selected_preset_idx: 0,
            settings: HuntSettings::default(),
            auto_scroll: true,
            settings_open: false,
            palette_open: false,
            palette_query: String::new(),
            palette_index: 0,
            palette_focus_pending: false,
            confirm_stop_session: None,
        }
    }

    fn snapshot(&self) -> SharedState {
        self.ctrl
            .state
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    fn toggle_palette(&mut self) {
        self.palette_open = !self.palette_open;
        if self.palette_open {
            self.palette_query.clear();
            self.palette_index = 0;
            self.palette_focus_pending = true;
            self.settings_open = false;
        }
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        let open_k = ctx.input_mut(|i| i.consume_key(egui::Modifiers::CTRL, Key::K))
            || ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::K));
        if open_k {
            self.toggle_palette();
        }
        if self.palette_open && ctx.input(|i| i.key_pressed(Key::Escape)) {
            self.palette_open = false;
        } else if self.settings_open && ctx.input(|i| i.key_pressed(Key::Escape)) {
            self.settings_open = false;
        }
    }

    fn filtered_palette(&self) -> Vec<&'static PaletteItem> {
        let q = self.palette_query.trim().to_ascii_lowercase();
        PALETTE_ITEMS
            .iter()
            .filter(|item| {
                q.is_empty()
                    || item.label.to_ascii_lowercase().contains(&q)
                    || item.hint.to_ascii_lowercase().contains(&q)
            })
            .collect()
    }

    fn execute_palette_action(&mut self, action: PaletteAction, snap: &SharedState) {
        self.palette_open = false;
        match action {
            PaletteAction::StartV6e1 => {
                self.parallel_mode = false;
                self.selected_targets = vec!["v6e1".to_string()];
                self.ctrl
                    .start_hunt(vec!["v6e1".to_string()], false, self.settings, false);
            }
            PaletteAction::StartParallelApex => {
                let all = vec![
                    "v6e1".to_string(),
                    "g4".to_string(),
                    "a100".to_string(),
                    "v5e1".to_string(),
                ];
                self.parallel_mode = true;
                self.selected_targets = all.clone();
                self.ctrl.start_hunt(all, true, self.settings, false);
            }
            PaletteAction::StopHunt => self.ctrl.stop_hunt(),
            PaletteAction::RefreshStatus => self.ctrl.refresh_status_async(),
            PaletteAction::DeployAndServe => {
                if let Some(sess) = snap.active_session().filter(|s| !s.orphan) {
                    let preset = MODEL_PRESETS[self.selected_preset_idx].id.to_string();
                    self.ctrl.start_serve(sess.name.clone(), preset, false);
                } else {
                    self.ctrl.log_system(
                        "WARN",
                        LogLevel::Warn,
                        "No named active session available to deploy",
                    );
                }
            }
            PaletteAction::OpenDashboard => open_browser(&dashboard_url()),
            PaletteAction::StopActiveSession => {
                if let Some(sess) = snap.active_session().filter(|s| !s.orphan) {
                    self.confirm_stop_session = Some(sess.name.clone());
                } else {
                    self.ctrl
                        .log_system("SYS", LogLevel::Muted, "No named active session to stop");
                }
            }
            PaletteAction::ClearLog => self.ctrl.clear_logs(),
            PaletteAction::ToggleBeep => {
                self.settings.beep_on_lock = !self.settings.beep_on_lock;
                self.ctrl.set_beep_on_lock(self.settings.beep_on_lock);
                self.ctrl.log_system(
                    "SYS",
                    LogLevel::Muted,
                    if self.settings.beep_on_lock {
                        "Beep on lock enabled"
                    } else {
                        "Beep on lock muted"
                    },
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // Top Bar
    // ------------------------------------------------------------------

    fn draw_top_bar(&mut self, ui: &mut Ui, snap: &SharedState, time_secs: f64) {
        let pulse = ((time_secs * 2.2).sin() * 0.5 + 0.5) as f32;

        ui.horizontal(|ui| {
            ui.set_height(38.0);

            // Emblem + Wordmark
            if let Some(tex) = &self.emblem {
                let (rect, _) = ui.allocate_exact_size(Vec2::splat(28.0), Sense::hover());
                ui.painter().image(
                    tex.id(),
                    rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(7),
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 32)),
                    egui::StrokeKind::Inside,
                );
            }
            ui.add_space(2.0);
            ui.label(
                RichText::new("TrillEngine")
                    .font(font_title())
                    .color(TEXT_PRIMARY)
                    .strong(),
            );

            ui.add_space(10.0);
            let sep_rect = ui.allocate_space(Vec2::new(1.0, 20.0)).1;
            ui.painter().line_segment(
                [
                    Pos2::new(sep_rect.center().x, sep_rect.min.y),
                    Pos2::new(sep_rect.center().x, sep_rect.max.y),
                ],
                Stroke::new(1.0_f32, HAIRLINE),
            );
            ui.add_space(10.0);

            // Right-side elements measure first so command bar fills smoothly
            let right_reserve = 205.0;
            let cmd_w = (ui.available_width() - right_reserve).clamp(180.0, 480.0);

            let (cmd_rect, cmd_resp) =
                ui.allocate_exact_size(Vec2::new(cmd_w, 32.0), Sense::click());
            let cmd_bg = if cmd_resp.hovered() {
                BG_SURFACE_HOVER
            } else {
                BG_SURFACE
            };
            ui.painter()
                .rect_filled(cmd_rect, CornerRadius::same(9), cmd_bg);
            ui.painter().rect_stroke(
                cmd_rect,
                CornerRadius::same(9),
                Stroke::new(
                    1.0_f32,
                    if cmd_resp.hovered() {
                        BORDER_STRONG
                    } else {
                        BORDER_SUBTLE
                    },
                ),
                egui::StrokeKind::Inside,
            );
            // Tiny magnifying glass icon drawn cleanly with vector primitives
            let icon_c = Pos2::new(cmd_rect.min.x + 15.0, cmd_rect.center().y - 1.0);
            ui.painter()
                .circle_stroke(icon_c, 4.5, Stroke::new(1.3_f32, TEXT_MUTED));
            ui.painter().line_segment(
                [
                    Pos2::new(icon_c.x + 3.2, icon_c.y + 3.2),
                    Pos2::new(icon_c.x + 6.4, icon_c.y + 6.4),
                ],
                Stroke::new(1.3_f32, TEXT_MUTED),
            );
            ui.painter().text(
                Pos2::new(cmd_rect.min.x + 28.0, cmd_rect.center().y),
                egui::Align2::LEFT_CENTER,
                "Search engine, commands…",
                font_body(),
                TEXT_MUTED,
            );
            let kbd_rect = Rect::from_min_size(
                Pos2::new(cmd_rect.max.x - 52.0, cmd_rect.center().y - 9.0),
                Vec2::new(42.0, 18.0),
            );
            ui.painter().rect_filled(
                kbd_rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(255, 255, 255, 10),
            );
            ui.painter().text(
                kbd_rect.center(),
                egui::Align2::CENTER_CENTER,
                "Ctrl K",
                font_mono_small(),
                TEXT_MUTED,
            );
            if cmd_resp.clicked() {
                self.toggle_palette();
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                // Settings gear button
                let gear_resp = ui
                    .add_sized(
                        [32.0, 32.0],
                        egui::Button::new(RichText::new("⚙").size(15.0).color(if self.settings_open {
                            CYAN
                        } else {
                            TEXT_SECONDARY
                        }))
                        .fill(if self.settings_open {
                            CYAN_SOFT
                        } else {
                            BG_SURFACE
                        })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if self.settings_open {
                                CYAN_BORDER
                            } else {
                                BORDER_SUBTLE
                            },
                        ))
                        .corner_radius(CornerRadius::same(9)),
                    )
                    .on_hover_text("Hunter settings");
                if gear_resp.clicked() {
                    self.settings_open = !self.settings_open;
                    self.palette_open = false;
                }

                // Refresh button (discreet)
                let ref_label = if snap.refreshing { "…" } else { "↻" };
                let ref_resp = ui
                    .add_sized(
                        [32.0, 32.0],
                        egui::Button::new(RichText::new(ref_label).size(14.0).color(TEXT_SECONDARY))
                            .fill(BG_SURFACE)
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(9)),
                    )
                    .on_hover_text("Refresh Colab usage & sessions");
                if ref_resp.clicked() && !snap.refreshing {
                    self.ctrl.refresh_status_async();
                }

                // Live Colab CU Balance pill
                let (bal_text, dot_col, bal_tip) = if let Some(bal) = snap.usage.balance {
                    let rate_s = snap
                        .usage
                        .rate
                        .map(|r| format!("{r:.1} CU/hr"))
                        .unwrap_or_else(|| "—".into());
                    let active_s = snap
                        .usage
                        .assignments
                        .map(|a| a.to_string())
                        .unwrap_or_else(|| "0".into());
                    (
                        format!("{bal:.1} CU"),
                        if snap.usage.ok { EMERALD } else { AMBER },
                        format!("Rate: {rate_s} · Active assignments: {active_s}"),
                    )
                } else if snap.refreshing {
                    ("— CU".to_string(), TEXT_MUTED, "Fetching Colab usage…".into())
                } else {
                    (
                        "— CU".to_string(),
                        AMBER,
                        snap.usage
                            .error
                            .clone()
                            .unwrap_or_else(|| "Colab usage unavailable".into()),
                    )
                };

                let pill_w = 104.0;
                let (pill_rect, pill_resp) =
                    ui.allocate_exact_size(Vec2::new(pill_w, 30.0), Sense::click());
                ui.painter().rect_filled(
                    pill_rect,
                    CornerRadius::same(15),
                    if pill_resp.hovered() {
                        BG_SURFACE_HOVER
                    } else {
                        BG_SURFACE
                    },
                );
                ui.painter().rect_stroke(
                    pill_rect,
                    CornerRadius::same(15),
                    Stroke::new(1.0_f32, BORDER_SUBTLE),
                    egui::StrokeKind::Inside,
                );
                let dot_p = Pos2::new(pill_rect.min.x + 15.0, pill_rect.center().y);
                let dot_pulse = if snap.usage.ok || snap.hunt_running {
                    pulse
                } else {
                    0.0
                };
                paint_glow_dot(ui.painter(), dot_p, 3.6, dot_col, dot_pulse);
                ui.painter().text(
                    Pos2::new(pill_rect.min.x + 28.0, pill_rect.center().y),
                    egui::Align2::LEFT_CENTER,
                    bal_text,
                    font_body(),
                    TEXT_PRIMARY,
                );
                pill_resp.on_hover_text(bal_tip);
            });
        });
    }

    // ------------------------------------------------------------------
    // Accelerator Selector & Hunt Controls + Progress Bar
    // ------------------------------------------------------------------

    fn draw_hunt_controls(&mut self, ui: &mut Ui, snap: &SharedState, time_secs: f64) {
        let now = now_unix();
        let hunt_running = snap.hunt_running;

        ui.horizontal(|ui| {
            // Segmented accelerator pills container
            egui::Frame::new()
                .fill(BG_PANEL)
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(11))
                .inner_margin(egui::Margin::symmetric(4, 4))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    for acc in ACCELERATORS {
                        let is_selected = self.selected_targets.iter().any(|k| k == acc.key);
                        let (rect, resp) =
                            ui.allocate_exact_size(Vec2::new(112.0, 30.0), Sense::click());
                        let fill = if is_selected {
                            CYAN_SOFT
                        } else if resp.hovered() {
                            BG_SURFACE_HOVER
                        } else {
                            Color32::TRANSPARENT
                        };
                        let stroke = if is_selected {
                            Stroke::new(1.0_f32, CYAN_BORDER)
                        } else {
                            Stroke::NONE
                        };
                        ui.painter()
                            .rect_filled(rect, CornerRadius::same(8), fill);
                        if stroke.width > 0.0 {
                            ui.painter().rect_stroke(
                                rect,
                                CornerRadius::same(8),
                                stroke,
                                egui::StrokeKind::Inside,
                            );
                        }

                        // Subtle radio/check indicator matching concept mockup
                        let dot_c = Pos2::new(rect.min.x + 15.0, rect.center().y);
                        if self.parallel_mode {
                            let sq = Rect::from_center_size(dot_c, Vec2::splat(10.0));
                            ui.painter().rect_stroke(
                                sq,
                                CornerRadius::same(2),
                                Stroke::new(1.1_f32, if is_selected { CYAN } else { TEXT_FAINT }),
                                egui::StrokeKind::Inside,
                            );
                            if is_selected {
                                ui.painter().rect_filled(
                                    sq.shrink(2.5),
                                    CornerRadius::same(1),
                                    CYAN,
                                );
                            }
                        } else if is_selected {
                            paint_glow_dot(ui.painter(), dot_c, 3.3, CYAN, 0.35);
                        } else {
                            ui.painter()
                                .circle_stroke(dot_c, 3.8, Stroke::new(1.0_f32, TEXT_FAINT));
                        }

                        ui.painter().text(
                            Pos2::new(rect.min.x + 28.0, rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            acc.label,
                            font_body(),
                            if is_selected { TEXT_PRIMARY } else { TEXT_SECONDARY },
                        );

                        let tip = format!(
                            "{} ({}) · {}\n{} · Session: {}",
                            acc.label,
                            acc.kind.to_ascii_uppercase(),
                            acc.memory,
                            acc.spec,
                            acc.session
                        );
                        let resp = resp.on_hover_text(tip);
                        if resp.clicked() && !hunt_running {
                            if self.parallel_mode {
                                if is_selected && self.selected_targets.len() > 1 {
                                    self.selected_targets.retain(|k| k != acc.key);
                                } else if !is_selected {
                                    self.selected_targets.push(acc.key.to_string());
                                }
                            } else {
                                self.selected_targets = vec![acc.key.to_string()];
                            }
                        }
                    }
                });

            ui.add_space(6.0);

            // Subtle Parallel toggle
            let par_resp = ui
                .add_sized(
                    [78.0, 32.0],
                    egui::Button::new(
                        RichText::new("Parallel")
                            .font(font_meta())
                            .color(if self.parallel_mode {
                                CYAN
                            } else {
                                TEXT_MUTED
                            }),
                    )
                    .fill(if self.parallel_mode {
                        CYAN_SOFT
                    } else {
                        BG_SURFACE
                    })
                    .stroke(Stroke::new(
                        1.0_f32,
                        if self.parallel_mode {
                            CYAN_BORDER
                        } else {
                            BORDER_SUBTLE
                        },
                    ))
                    .corner_radius(CornerRadius::same(9)),
                )
                .on_hover_text(
                    "Off: single target (hunt_tpu_v6e1.py for v6e-1).\nOn: multi-target parallel race via hunt_apex.py.",
                );
            if par_resp.clicked() && !hunt_running {
                self.parallel_mode = !self.parallel_mode;
                if !self.parallel_mode && self.selected_targets.len() > 1 {
                    self.selected_targets.truncate(1);
                }
            }

            // Primary Start Hunt / Stop Hunt pill on the right
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (btn_text, btn_fill, btn_stroke, text_col) = if hunt_running {
                    (
                        "Stop Hunt",
                        Color32::from_rgb(0x2A, 0x16, 0x18),
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(239, 68, 68, 165)),
                        Color32::from_rgb(0xFC, 0xA5, 0xA5),
                    )
                } else {
                    (
                        "Start Hunt",
                        Color32::from_rgb(0x1C, 0x22, 0x2C),
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 42)),
                        TEXT_PRIMARY,
                    )
                };
                let resp = ui.add_sized(
                    [116.0, 34.0],
                    egui::Button::new(
                        RichText::new(btn_text)
                            .font(font_body())
                            .color(text_col)
                            .strong(),
                    )
                    .fill(btn_fill)
                    .stroke(btn_stroke)
                    .corner_radius(CornerRadius::same(10)),
                );
                if resp.clicked() {
                    if hunt_running {
                        self.ctrl.stop_hunt();
                    } else {
                        self.ctrl.start_hunt(
                            self.selected_targets.clone(),
                            self.parallel_mode,
                            self.settings,
                            false,
                        );
                    }
                }
            });
        });

        ui.add_space(10.0);

        // Full-width glowing ice-cyan progress bar
        let locked = snap.hunt.status == HuntStatus::Locked;
        let prog_w = ui.available_width();
        paint_progress_bar(
            ui,
            prog_w,
            5.0,
            snap.hunt.progress(),
            hunt_running,
            locked,
            time_secs,
        );

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let status_text = snap.hunt.status_line(now);
            let status_col = if locked {
                EMERALD
            } else if hunt_running {
                TEXT_SECONDARY
            } else if snap.hunt.status == HuntStatus::Failed {
                RED
            } else {
                TEXT_MUTED
            };
            ui.label(RichText::new(status_text).font(font_meta()).color(status_col));

            if let Some(ext) = &snap.external_warning {
                if let Some(first) = ext.first() {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let dismiss = ui.add(
                            egui::Button::new(RichText::new("Dismiss").font(font_meta()).color(TEXT_MUTED))
                                .frame(false),
                        );
                        if dismiss.clicked() {
                            self.ctrl.dismiss_external_warning();
                        }
                        let force_btn = ui.add(
                            egui::Button::new(RichText::new("Start Anyway").font(font_meta()).color(AMBER))
                                .fill(Color32::from_rgba_unmultiplied(245, 158, 11, 24))
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(245, 158, 11, 100)))
                                .corner_radius(CornerRadius::same(6)),
                        );
                        if force_btn.clicked() {
                            self.ctrl.start_hunt(
                                self.selected_targets.clone(),
                                self.parallel_mode,
                                self.settings,
                                true,
                            );
                        }
                        ui.label(
                            RichText::new(format!("External {} (PID {}) active", first.script, first.pid))
                                .font(font_meta())
                                .color(AMBER),
                        );
                    });
                }
            } else if let Some((msg, lvl, expires)) = &snap.notice {
                if now < *expires {
                    let c = match lvl {
                        LogLevel::Ok => EMERALD,
                        LogLevel::Warn => AMBER,
                        LogLevel::Error => RED,
                        _ => TEXT_MUTED,
                    };
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(RichText::new(msg).font(font_meta()).color(c));
                    });
                }
            }
        });
    }

    // ------------------------------------------------------------------
    // Left Panel: Live Activity Timeline
    // ------------------------------------------------------------------

    fn draw_activity_panel(&mut self, ui: &mut Ui, snap: &SharedState, height: f32) {
        let panel_w = ui.available_width();
        panel_frame().show(ui, |ui| {
            ui.set_width((panel_w - 36.0).max(200.0));
            ui.set_min_height(height - 32.0);
            ui.set_max_height(height - 32.0);

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Live Activity")
                        .font(font_section())
                        .color(TEXT_PRIMARY)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let clear_btn = ui.add(
                        egui::Button::new(
                            RichText::new("Clear").font(font_meta()).color(TEXT_MUTED),
                        )
                        .frame(false),
                    );
                    if clear_btn.clicked() {
                        self.ctrl.clear_logs();
                    }

                    let copy_btn = ui.add(
                        egui::Button::new(
                            RichText::new("Copy").font(font_meta()).color(TEXT_MUTED),
                        )
                        .frame(false),
                    );
                    if copy_btn.clicked() {
                        let text = self.ctrl.copyable_log_text();
                        ui.ctx().copy_text(text);
                        if let Ok(mut st) = self.ctrl.state.lock() {
                            st.set_notice("Log copied", LogLevel::Ok);
                        }
                    }

                    let auto_col = if self.auto_scroll { CYAN } else { TEXT_FAINT };
                    let auto_btn = ui
                        .add(
                            egui::Button::new(
                                RichText::new(if self.auto_scroll {
                                    "Auto"
                                } else {
                                    "Paused"
                                })
                                .font(font_meta())
                                .color(auto_col),
                            )
                            .frame(false),
                        )
                        .on_hover_text("Toggle auto-scroll to newest activity");
                    if auto_btn.clicked() {
                        self.auto_scroll = !self.auto_scroll;
                    }
                });
            });

            ui.add_space(10.0);

            let scroll_h = (ui.available_height()).max(120.0);
            ScrollArea::vertical()
                .id_salt("activity-timeline")
                .max_height(scroll_h)
                .stick_to_bottom(self.auto_scroll)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let count = snap.logs.len();
                    if count == 0 {
                        ui.add_space(24.0);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new("No activity yet. Start a hunt or refresh status.")
                                    .font(font_body())
                                    .color(TEXT_FAINT),
                            );
                        });
                        return;
                    }

                    for (idx, entry) in snap.logs.iter().enumerate() {
                        let is_first = idx == 0;
                        let is_last = idx + 1 == count;
                        let (dot_col, tag_col, text_col) = match entry.level {
                            LogLevel::Ok => (EMERALD, EMERALD, TEXT_PRIMARY),
                            LogLevel::Info => (CYAN, CYAN, TEXT_SECONDARY),
                            LogLevel::Warn => (AMBER, AMBER, TEXT_PRIMARY),
                            LogLevel::Error => (RED, RED, Color32::from_rgb(0xFC, 0xA5, 0xA5)),
                            LogLevel::Muted => (TEXT_FAINT, TEXT_MUTED, TEXT_MUTED),
                        };

                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            // Hairline timeline rail + glowing dot
                            let (rail_rect, _) =
                                ui.allocate_exact_size(Vec2::new(14.0, 22.0), Sense::hover());
                            let cx = rail_rect.center().x;
                            let cy = rail_rect.center().y;
                            if !is_first {
                                ui.painter().line_segment(
                                    [Pos2::new(cx, rail_rect.min.y - 4.0), Pos2::new(cx, cy - 4.0)],
                                    Stroke::new(1.0_f32, HAIRLINE),
                                );
                            }
                            if !is_last {
                                ui.painter().line_segment(
                                    [Pos2::new(cx, cy + 4.0), Pos2::new(cx, rail_rect.max.y + 4.0)],
                                    Stroke::new(1.0_f32, HAIRLINE),
                                );
                            }
                            paint_glow_dot(
                                ui.painter(),
                                Pos2::new(cx, cy),
                                2.8,
                                dot_col,
                                if matches!(entry.level, LogLevel::Ok | LogLevel::Warn) {
                                    0.4
                                } else {
                                    0.0
                                },
                            );

                            ui.label(
                                RichText::new(&entry.ts)
                                    .font(font_mono_small())
                                    .color(TEXT_FAINT),
                            );
                            ui.label(RichText::new("·").font(font_mono_small()).color(TEXT_FAINT));
                            ui.label(
                                RichText::new(format!("[{}]", entry.tag))
                                    .font(font_mono_small())
                                    .color(tag_col),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&entry.text)
                                        .font(font_mono())
                                        .color(text_col),
                                )
                                .wrap(),
                            );
                        });
                    }
                });
        });
    }

    // ------------------------------------------------------------------
    // Right Panel: Session Status + Live :8000 Telemetry + Deploy & Serve
    // ------------------------------------------------------------------

    fn draw_session_panel(&mut self, ui: &mut Ui, snap: &SharedState, height: f32) {
        let active_sess = snap.active_session();
        let selected_acc = self
            .selected_targets
            .first()
            .and_then(|k| accelerator_by_key(k));

        let hw_val = active_sess
            .map(|s| s.hw_label.clone())
            .or_else(|| selected_acc.map(|a| format!("{} (target)", a.label)))
            .unwrap_or_else(|| "—".into());
        let sess_val = active_sess
            .map(|s| {
                if s.orphan {
                    "? (orphan)".to_string()
                } else {
                    s.name.clone()
                }
            })
            .unwrap_or_else(|| "None active".into());
        let hbm_val = if let Some(m) = &snap.metrics {
            if m.hbm_limit_gib > 0.0 {
                format!("{:.1} / {:.1} GiB", m.hbm_used_gib, m.hbm_limit_gib)
            } else {
                format!("{:.1} GiB", m.hbm_used_gib)
            }
        } else {
            active_sess
                .map(|s| s.hw_memory.clone())
                .or_else(|| selected_acc.map(|a| a.memory.to_string()))
                .unwrap_or_else(|| "—".into())
        };
        let rate_val = snap
            .usage
            .rate
            .map(|r| format!("{r:.2} CU/hr"))
            .unwrap_or_else(|| "—".into());
        let tunnel_val = if snap.serve.live {
            match (&snap.serve.session, &snap.serve.preset_id) {
                (Some(s), Some(p)) => format!("Live · :{SERVE_PORT} ({s} · {p})"),
                (Some(s), None) => format!("Live · :{SERVE_PORT} ({s})"),
                _ => format!("Live · 127.0.0.1:{SERVE_PORT}"),
            }
        } else if snap.serve.tunnel {
            match &snap.serve.session {
                Some(s) => format!("Connecting · :{SERVE_PORT} ({s})"),
                None => format!("Connecting · :{SERVE_PORT}"),
            }
        } else {
            "Closed".into()
        };
        let tunnel_col = if snap.serve.live {
            EMERALD
        } else if snap.serve.tunnel {
            AMBER
        } else {
            TEXT_MUTED
        };

        let panel_w = ui.available_width();
        panel_frame().show(ui, |ui| {
            ui.set_width((panel_w - 36.0).max(200.0));
            ui.set_min_height(height - 32.0);
            ui.set_max_height(height - 32.0);

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Session Status")
                        .font(font_section())
                        .color(TEXT_PRIMARY)
                        .strong(),
                );
                if let Some(s) = active_sess {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (lbl, col) = if s.orphan {
                            ("Orphan", AMBER)
                        } else {
                            ("Live", EMERALD)
                        };
                        ui.label(RichText::new(lbl).font(font_meta()).color(col));
                        let (drect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        paint_glow_dot(ui.painter(), drect.center(), 2.8, col, 0.35);
                    });
                }
            });

            ui.add_space(10.0);

            kv_row(ui, "Hardware", &hw_val, TEXT_PRIMARY);
            kv_divider(ui);
            kv_row(
                ui,
                "Session",
                &sess_val,
                if active_sess.is_some() {
                    TEXT_PRIMARY
                } else {
                    TEXT_MUTED
                },
            );
            kv_divider(ui);
            kv_row(ui, "HBM", &hbm_val, TEXT_PRIMARY);
            kv_divider(ui);
            kv_row(ui, "CU/hr", &rate_val, TEXT_PRIMARY);
            kv_divider(ui);
            kv_row(ui, &format!("Tunnel (:{SERVE_PORT})"), &tunnel_val, tunnel_col);

            // Live :8000 Telemetry Strip
            ui.add_space(12.0);
            if let Some(m) = &snap.metrics {
                egui::Frame::new()
                    .fill(BG_SURFACE)
                    .stroke(Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(34, 197, 94, 65),
                    ))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(11, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.label(
                                    RichText::new("DECODE")
                                        .font(font_mono_small())
                                        .color(TEXT_FAINT),
                                );
                                ui.label(
                                    RichText::new(format!("{:.1} tok/s", m.decode_tok_s))
                                        .font(font_mono())
                                        .color(CYAN)
                                        .strong(),
                                );
                            });
                            ui.add_space(10.0);
                            ui.vertical(|ui| {
                                ui.label(
                                    RichText::new("SPEC ACCEPT")
                                        .font(font_mono_small())
                                        .color(TEXT_FAINT),
                                );
                                ui.label(
                                    RichText::new(format!("{:.0}%", m.spec_accept_pct))
                                        .font(font_mono())
                                        .color(EMERALD)
                                        .strong(),
                                );
                            });
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let history: Vec<f32> =
                                    snap.decode_history.iter().copied().collect();
                                paint_sparkline(ui, Vec2::new(82.0, 28.0), &history, CYAN);
                            });
                        });
                    });
            } else {
                egui::Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 5))
                    .stroke(Stroke::new(1.0_f32, HAIRLINE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(11, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("TELEMETRY")
                                    .font(font_mono_small())
                                    .color(TEXT_FAINT),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("Waiting for :{SERVE_PORT}/metrics"))
                                        .font(font_meta())
                                        .color(TEXT_FAINT),
                                );
                            });
                        });
                    });
            }

            // Bottom anchored controls
            let bottom_needed = 114.0;
            let spare = (ui.available_height() - bottom_needed).max(8.0);
            ui.add_space(spare);

            // Subtle Model Preset selector
            ui.horizontal(|ui| {
                ui.label(RichText::new("Model").font(font_meta()).color(TEXT_MUTED));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let cur = MODEL_PRESETS[self.selected_preset_idx].label;
                    egui::ComboBox::from_id_salt("model-preset")
                        .width((ui.available_width()).max(180.0))
                        .selected_text(RichText::new(cur).font(font_meta()).color(TEXT_PRIMARY))
                        .show_ui(ui, |ui| {
                            for (i, p) in MODEL_PRESETS.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.selected_preset_idx,
                                    i,
                                    RichText::new(p.label).font(font_meta()),
                                );
                            }
                        });
                });
            });

            ui.add_space(8.0);

            // Full-width refined `>_ Deploy & Serve :8000` button
            let named_sess = active_sess.filter(|s| !s.orphan).map(|s| s.name.clone());
            let serve_active = snap.serve.phase.is_active();
            let (cta_text, cta_fill, cta_stroke, cta_color) = if serve_active {
                let phase_lbl = match snap.serve.phase {
                    ServePhase::Deploying => "Stop (Deploying…)",
                    ServePhase::Launching => "Stop (Launching…)",
                    ServePhase::Serving => "Stop Serving :8000",
                    _ => "Stop Serving",
                };
                (
                    phase_lbl,
                    Color32::from_rgb(0x28, 0x17, 0x1A),
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(239, 68, 68, 145)),
                    Color32::from_rgb(0xFC, 0xA5, 0xA5),
                )
            } else {
                (
                    ">_  Deploy & Serve :8000",
                    BG_SURFACE_HOVER,
                    Stroke::new(1.0_f32, BORDER_STRONG),
                    TEXT_PRIMARY,
                )
            };

            let cta_enabled = serve_active || named_sess.is_some();
            let cta_resp = ui.add_enabled(
                cta_enabled,
                egui::Button::new(
                    RichText::new(cta_text)
                        .font(font_body())
                        .color(if cta_enabled { cta_color } else { TEXT_FAINT })
                        .strong(),
                )
                .min_size(Vec2::new(ui.available_width(), 38.0))
                .fill(if cta_enabled { cta_fill } else { BG_SURFACE })
                .stroke(if cta_enabled {
                    cta_stroke
                } else {
                    Stroke::new(1.0_f32, HAIRLINE)
                })
                .corner_radius(CornerRadius::same(10)),
            );
            let cta_resp = if !cta_enabled {
                cta_resp.on_disabled_hover_text("Lock or detect a named Colab session first")
            } else {
                cta_resp
            };
            if cta_resp.clicked() {
                if serve_active {
                    self.ctrl.stop_serve();
                } else if let Some(sess_name) = named_sess.clone() {
                    let preset_id = MODEL_PRESETS[self.selected_preset_idx].id.to_string();
                    self.ctrl.start_serve(sess_name, preset_id, false);
                }
            }

            // Discreet footer row: Open Dashboard + Stop Session confirmation
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if snap.serve.live {
                    let open_btn = ui.add(
                        egui::Button::new(
                            RichText::new(format!("Open :{SERVE_PORT}/dashboard"))
                                .font(font_meta())
                                .color(CYAN),
                        )
                        .frame(false),
                    );
                    if open_btn.clicked() {
                        open_browser(&dashboard_url());
                    }
                } else if let Some(err) = &snap.serve.error {
                    ui.label(RichText::new(err).font(font_meta()).color(RED));
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some(target_sess) = self.confirm_stop_session.clone() {
                        let no = ui.add(
                            egui::Button::new(
                                RichText::new("Cancel").font(font_meta()).color(TEXT_MUTED),
                            )
                            .frame(false),
                        );
                        if no.clicked() {
                            self.confirm_stop_session = None;
                        }
                        let yes = ui.add(
                            egui::Button::new(
                                RichText::new(format!("Confirm Stop {target_sess}"))
                                    .font(font_meta())
                                    .color(RED),
                            )
                            .fill(Color32::from_rgba_unmultiplied(239, 68, 68, 22))
                            .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(239, 68, 68, 120)))
                            .corner_radius(CornerRadius::same(6)),
                        );
                        if yes.clicked() {
                            self.confirm_stop_session = None;
                            self.ctrl.stop_session(target_sess);
                        }
                    } else if let Some(sess_name) = named_sess {
                        let busy = snap.session_action.is_some();
                        let stop_btn = ui.add_enabled(
                            !busy,
                            egui::Button::new(
                                RichText::new(
                                    snap.session_action
                                        .as_deref()
                                        .unwrap_or("Stop Session"),
                                )
                                .font(font_meta())
                                .color(TEXT_MUTED),
                            )
                            .frame(false),
                        );
                        if stop_btn.clicked() {
                            self.confirm_stop_session = Some(sess_name);
                        }
                    }
                });
            });
        });
    }

    // ------------------------------------------------------------------
    // Settings Popover
    // ------------------------------------------------------------------

    fn draw_settings_window(&mut self, ctx: &egui::Context) {
        if !self.settings_open {
            return;
        }
        let mut open = self.settings_open;
        egui::Window::new("Hunter Settings")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(290.0)
            .anchor(egui::Align2::RIGHT_TOP, Vec2::new(-22.0, 58.0))
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_STRONG))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(egui::Margin::symmetric(16, 14)),
            )
            .show(ctx, |ui| {
                egui::Grid::new("settings-grid")
                    .num_columns(2)
                    .spacing([14.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Max cycles").font(font_meta()).color(TEXT_SECONDARY));
                        ui.add(egui::DragValue::new(&mut self.settings.max_cycles).range(1..=1000));
                        ui.end_row();

                        ui.label(RichText::new("Wait (s)").font(font_meta()).color(TEXT_SECONDARY));
                        ui.add(egui::DragValue::new(&mut self.settings.wait).range(5..=600));
                        ui.end_row();

                        ui.label(RichText::new("Max wait (s)").font(font_meta()).color(TEXT_SECONDARY));
                        ui.add(egui::DragValue::new(&mut self.settings.max_wait).range(5..=900));
                        ui.end_row();

                        ui.label(
                            RichText::new("Request timeout (s)")
                                .font(font_meta())
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.settings.request_timeout).range(15..=600),
                        );
                        ui.end_row();

                        ui.label(
                            RichText::new("Grace window (s)")
                                .font(font_meta())
                                .color(TEXT_SECONDARY),
                        );
                        ui.add(egui::DragValue::new(&mut self.settings.grace_seconds).range(5..=120));
                        ui.end_row();
                    });
                self.settings = self.settings.normalize();

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);

                if ui
                    .checkbox(
                        &mut self.settings.beep_on_lock,
                        RichText::new("Beep on Lock chime")
                            .font(font_meta())
                            .color(TEXT_PRIMARY),
                    )
                    .changed()
                {
                    self.ctrl.set_beep_on_lock(self.settings.beep_on_lock);
                }

                ui.add_space(4.0);
                if ui
                    .add(
                        egui::Button::new(RichText::new("Reset defaults").font(font_meta()).color(TEXT_MUTED))
                            .frame(false),
                    )
                    .clicked()
                {
                    self.settings = HuntSettings::default();
                    self.ctrl.set_beep_on_lock(self.settings.beep_on_lock);
                }
            });
        self.settings_open = open;
    }

    // ------------------------------------------------------------------
    // Ctrl+K Command Palette Modal
    // ------------------------------------------------------------------

    fn draw_command_palette(&mut self, ctx: &egui::Context, snap: &SharedState) {
        if !self.palette_open {
            return;
        }
        // Backdrop dim
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("palette-backdrop"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let (_, resp) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter().rect_filled(
                    screen,
                    CornerRadius::ZERO,
                    Color32::from_rgba_unmultiplied(4, 6, 10, 155),
                );
                if resp.clicked() {
                    self.palette_open = false;
                }
            });

        let filtered = self.filtered_palette();
        if !filtered.is_empty() && self.palette_index >= filtered.len() {
            self.palette_index = filtered.len() - 1;
        }

        // Keyboard navigation inside modal
        let down = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::ArrowDown));
        let up = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::ArrowUp));
        let enter = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Enter));

        if !filtered.is_empty() {
            if down {
                self.palette_index = (self.palette_index + 1) % filtered.len();
            }
            if up {
                self.palette_index = (self.palette_index + filtered.len() - 1) % filtered.len();
            }
            if enter {
                let act = filtered[self.palette_index].action;
                self.execute_palette_action(act, snap);
                return;
            }
        }

        egui::Window::new("Command Palette")
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .order(egui::Order::Tooltip)
            .fixed_size(Vec2::new(480.0, 320.0))
            .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 86.0))
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_STRONG))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ctx, |ui| {
                let edit = egui::TextEdit::singleline(&mut self.palette_query)
                    .hint_text("Type a command…")
                    .font(font_body())
                    .desired_width(f32::INFINITY)
                    .margin(egui::Margin::symmetric(10, 8));
                let edit_resp = ui.add(edit);
                if self.palette_focus_pending {
                    edit_resp.request_focus();
                    self.palette_focus_pending = false;
                }
                if edit_resp.changed() {
                    self.palette_index = 0;
                }

                ui.add_space(8.0);
                ScrollArea::vertical()
                    .id_salt("palette-list")
                    .max_height(240.0)
                    .show(ui, |ui| {
                        if filtered.is_empty() {
                            ui.label(
                                RichText::new("No matching commands")
                                    .font(font_meta())
                                    .color(TEXT_FAINT),
                            );
                            return;
                        }
                        for (idx, item) in filtered.iter().enumerate() {
                            let selected = idx == self.palette_index;
                            let (rect, resp) = ui.allocate_exact_size(
                                Vec2::new(ui.available_width(), 34.0),
                                Sense::click(),
                            );
                            if selected || resp.hovered() {
                                ui.painter().rect_filled(
                                    rect,
                                    CornerRadius::same(8),
                                    if selected { CYAN_SOFT } else { BG_SURFACE_HOVER },
                                );
                                if selected {
                                    ui.painter().rect_stroke(
                                        rect,
                                        CornerRadius::same(8),
                                        Stroke::new(1.0_f32, CYAN_BORDER),
                                        egui::StrokeKind::Inside,
                                    );
                                }
                            }
                            ui.painter().text(
                                Pos2::new(rect.min.x + 12.0, rect.center().y),
                                egui::Align2::LEFT_CENTER,
                                item.label,
                                font_body(),
                                if selected { TEXT_PRIMARY } else { TEXT_SECONDARY },
                            );
                            ui.painter().text(
                                Pos2::new(rect.max.x - 12.0, rect.center().y),
                                egui::Align2::RIGHT_CENTER,
                                item.hint,
                                font_mono_small(),
                                TEXT_FAINT,
                            );
                            if resp.clicked() {
                                self.execute_palette_action(item.action, snap);
                                break;
                            }
                        }
                    });
            });
    }
}

impl eframe::App for TrillApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_global_shortcuts(ctx);
        let snap = self.snapshot();
        let time_secs = ctx.input(|i| i.time);

        // Smooth 60fps animation while hunting/waiting; gentle 1Hz tick otherwise
        if snap.hunt_running || snap.serve.phase.is_active() {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else {
            ctx.request_repaint_after(Duration::from_millis(500));
        }

        let _ = theme::BG_CANVAS;

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::symmetric(22, 18)),
            )
            .show(ctx, |ui| {
                self.draw_top_bar(ui, &snap, time_secs);
                ui.add_space(16.0);
                self.draw_hunt_controls(ui, &snap, time_secs);
                ui.add_space(16.0);

                // Two balanced glass panels
                let avail_w = ui.available_width();
                let avail_h = ui.available_height().max(260.0);
                let gap = 16.0;
                let col_w = ((avail_w - gap) * 0.5).max(280.0);

                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, avail_h),
                        Layout::top_down(Align::LEFT),
                        |ui| {
                            self.draw_activity_panel(ui, &snap, avail_h);
                        },
                    );
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, avail_h),
                        Layout::top_down(Align::LEFT),
                        |ui| {
                            self.draw_session_panel(ui, &snap, avail_h);
                        },
                    );
                });
            });

        self.draw_settings_window(ctx);
        self.draw_command_palette(ctx, &snap);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // Cleanly terminate ONLY child process trees spawned by this app.
        self.ctrl.shutdown();
    }
}

fn kv_row(ui: &mut Ui, key: &str, value: &str, val_color: Color32) {
    ui.horizontal(|ui| {
        ui.set_height(24.0);
        ui.label(RichText::new(key).font(font_body()).color(TEXT_MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(value).font(font_body()).color(val_color));
        });
    });
}

fn kv_divider(ui: &mut Ui) {
    let rect = ui.allocate_space(Vec2::new(ui.available_width(), 1.0)).1;
    ui.painter().line_segment(
        [Pos2::new(rect.min.x, rect.center().y), Pos2::new(rect.max.x, rect.center().y)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 10)),
    );
}
