//! Settings: every value says what it changes, and everything is saved as you go.

use crate::app::{page_head, TrillApp};
use crate::config::{AppSettings, HuntSettings, HuntStrategy};
use crate::process::{open_folder, tool_found};
use crate::theme::*;
use crate::widgets::*;
use egui::{Align, Align2, DragValue, Layout, Rect, Ui, Vec2};

/// Label and explanation on the left, control on the right.
fn setting(ui: &mut Ui, label: &str, help: &str, control: impl FnOnce(&mut Ui)) {
    let r = row(ui, 50.0);
    let right = Rect::from_min_max(egui::pos2(r.max.x - 250.0, r.min.y), r.max);
    let w = right.min.x - r.min.x - 16.0;
    elided(
        ui,
        r.left_top() + Vec2::new(0.0, 6.0),
        Align2::LEFT_TOP,
        label,
        body(13.5),
        TEXT,
        w,
    );
    elided(
        ui,
        r.left_top() + Vec2::new(0.0, 26.0),
        Align2::LEFT_TOP,
        help,
        body(12.5),
        TEXT_3,
        w,
    );
    inside_with(ui, right, Layout::right_to_left(Align::Center), control);
}

fn section(ui: &mut Ui, title: &str, rows: usize, f: impl FnOnce(&mut Ui)) {
    let r = row(ui, 32.0 + 24.0 + 4.0 + rows as f32 * 50.0);
    card(ui, r, |ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        card_head(ui, title, |_| {});
        ui.add_space(4.0);
        f(ui);
    });
}

impl TrillApp {
    pub fn settings_view(&mut self, ui: &mut Ui) {
        page_head(ui, "Settings", |ui| {
            let fresh = AppSettings {
                targets: self.s.targets.clone(),
                race: self.s.race,
                preset: self.s.preset.clone(),
                view: self.s.view.clone(),
                window: self.s.window,
                chat: self.s.chat.clone(),
                ..AppSettings::default()
            };
            let changed = self.s != fresh;
            if Btn::new("Reset to defaults", Kind::Ghost).enabled(changed).show(ui).clicked() {
                self.s = fresh;
                ui.ctx().set_zoom_factor(1.0);
            }
        });
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.set_max_width(820.0);
            ui.spacing_mut().item_spacing.y = 12.0;
            let mut h: HuntSettings = self.s.hunt;
            section(ui, "Hunting", 9, |ui| {
                setting(
                    ui,
                    "Strategy preset",
                    "Adaptive Thompson Sampling, cost-efficiency ranking, or polite single-target",
                    |ui| {
                        egui::ComboBox::from_id_salt("settings-strategy")
                            .width(130.0)
                            .selected_text(h.strategy.label())
                            .show_ui(ui, |ui| {
                                for st in HuntStrategy::ALL {
                                    ui.selectable_value(&mut h.strategy, st, st.label());
                                }
                            });
                    },
                );
                setting(
                    ui,
                    "Max Compute-Unit cap",
                    "Hard spend cap per hunt (0 = unlimited)",
                    |ui| {
                        ui.add(DragValue::new(&mut h.max_units).range(0..=100_000).suffix(" CU"));
                    },
                );
                setting(
                    ui,
                    "Minimum CU reserve",
                    "Refuses to allocate if balance would dip below this floor",
                    |ui| {
                        ui.add(DragValue::new(&mut h.min_reserve_units).range(0..=100_000).suffix(" CU"));
                    },
                );
                setting(
                    ui,
                    "Verify hardware on lock",
                    "Confirms chip identity, HBM floor & tensor health (rejects downgraded VMs)",
                    |ui| {
                        switch(ui, &mut h.verify_hw, "");
                    },
                );
                setting(
                    ui,
                    "Tries before giving up",
                    "A TPU gets one try every 5 minutes, all that Colab accepts: 120 tries take 10 hours",
                    |ui| {
                        ui.add(DragValue::new(&mut h.max_cycles).range(1..=1000));
                    },
                );
                setting(ui, "First wait after a refusal", "For GPUs. Shorter waits risk rate limits", |ui| {
                    ui.add(DragValue::new(&mut h.wait).range(5..=600).suffix(" s"));
                });
                setting(ui, "Longest wait", "For GPUs. Waits grow after repeated refusals, up to this", |ui| {
                    ui.add(DragValue::new(&mut h.max_wait).range(5..=900).suffix(" s"));
                });
                setting(
                    ui,
                    "Give Colab this long to answer",
                    "At least 285 s for a TPU and 60 s for a GPU: machines arrive late",
                    |ui| {
                        ui.add(DragValue::new(&mut h.request_timeout).range(60..=600).suffix(" s"));
                    },
                );
                setting(
                    ui,
                    "Hold out for a better chip",
                    "In a race, keep asking this long after a lesser chip is granted. A request that is open may always finish",
                    |ui| {
                        ui.add(DragValue::new(&mut h.grace_seconds).range(1..=120).suffix(" s"));
                    },
                );
            });
            section(ui, "Alerts", 2, |ui| {
                setting(ui, "Chime when a session locks", "The taskbar button flashes either way", |ui| {
                    switch(ui, &mut h.beep_on_lock, "");
                });
                setting(
                    ui,
                    "Warn when a session sits idle",
                    "Minutes without a request while it is billing, 0 turns this off",
                    |ui| {
                        ui.add(
                            DragValue::new(&mut self.s.idle_alert_min).range(0..=1440).suffix(" min"),
                        );
                    },
                );
            });
            self.s.hunt = h.normalize();
            section(ui, "Serving", 1, |ui| {
                setting(
                    ui,
                    "Local port",
                    "Where your tools reach the engine, used from the next launch",
                    |ui| {
                        ui.add(DragValue::new(&mut self.s.serve_port).range(1024..=65535).speed(1));
                    },
                );
            });
            section(ui, "Interface", 2, |ui| {
                setting(ui, "Zoom", "Ctrl + and Ctrl − work everywhere", |ui| {
                    let steps = ["90%", "100%", "115%", "130%"];
                    let values = [0.9f32, 1.0, 1.15, 1.3];
                    let cur = values
                        .iter()
                        .position(|v| (v - self.s.zoom).abs() < 0.04)
                        .unwrap_or(usize::MAX);
                    if let Some(i) = segmented(ui, &steps, cur, true) {
                        ui.ctx().set_zoom_factor(values[i]);
                        self.s.zoom = values[i];
                    }
                });
                setting(ui, "Reduce motion", "Stops the pulsing and spinning marks", |ui| {
                    switch(ui, &mut self.s.reduce_motion, "");
                });
            });
            self.tools_section(ui);
            ui.add_space(4.0);
        });
    }

    fn tools_section(&mut self, ui: &mut Ui) {
        let t = &self.ctrl.tools;
        let tools = [
            ("Python", t.python.clone()),
            ("Colab command", t.colab.clone()),
            ("SSH", t.ssh.clone()),
            ("Engine scripts", t.scripts.join("hunt_tpu_v6e1.py").display().to_string()),
        ];
        let folder = self.ctrl.store.dir().to_path_buf();
        section(ui, "This PC", tools.len() + 1, |ui| {
            for (name, path) in &tools {
                let ok = tool_found(path);
                setting(ui, name, path, |ui| {
                    let (label, icon, color) = if ok {
                        ("Found", Icon::Check, GOOD)
                    } else {
                        ("Missing", Icon::Warning, WARN)
                    };
                    ui.label(egui::RichText::new(label).font(body(13.0)).color(TEXT_2));
                    ui.label(egui::RichText::new(icon.glyph()).font(icon_font(12.0)).color(color));
                });
            }
            setting(ui, "Settings, history and saved logs", &folder.display().to_string(), |ui| {
                if Btn::new("Open folder", Kind::Secondary)
                    .icon(Icon::Folder)
                    .height(30.0)
                    .show(ui)
                    .clicked()
                {
                    let _ = std::fs::create_dir_all(&folder);
                    open_folder(&folder);
                }
            });
        });
    }
}
