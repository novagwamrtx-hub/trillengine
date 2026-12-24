//! Telemetry: what the engine reports about itself, over the last hour.

use crate::app::{page_head, TrillApp, View};
use crate::controller::{Sample, SharedState};
use crate::theme::*;
use crate::widgets::*;
use egui::{Rect, Ui, Vec2};

const RANGES: [(&str, f64); 3] = [("5 min", 300.0), ("15 min", 900.0), ("1 hour", 3600.0)];

pub fn to_csv<'a>(samples: impl Iterator<Item = &'a Sample>) -> String {
    let mut out =
        String::from("unix_time,decode_tok_s,prefill_tok_s,hbm_gib,spec_accept_pct,active,queued\n");
    for s in samples {
        out.push_str(&format!(
            "{:.0},{:.1},{:.1},{:.2},{:.1},{},{}\n",
            s.t, s.decode, s.prefill, s.hbm, s.accept, s.active, s.queued
        ));
    }
    out
}

impl TrillApp {
    pub fn telemetry_view(&mut self, ui: &mut Ui, snap: &SharedState, now: f64) {
        let has_data = !snap.samples.is_empty();
        page_head(ui, "Telemetry", |ui| {
            if has_data {
                if Btn::new("Copy as CSV", Kind::Secondary).icon(Icon::Copy).show(ui).clicked() {
                    self.copy(ui.ctx(), to_csv(snap.samples.iter()), "Table");
                }
                let names = RANGES.map(|r| r.0);
                if let Some(i) = segmented(ui, &names, self.range, true) {
                    self.range = i;
                }
            }
        });
        if !has_data {
            let area = ui.available_rect_before_wrap();
            card(ui, area, |ui| {
                empty_state(
                    ui,
                    Icon::Telemetry,
                    "Nothing measured yet",
                    "Charts start as soon as an engine is live. The last hour is kept.",
                );
                let c = ui.available_rect_before_wrap().center();
                let at = Rect::from_center_size(c + Vec2::new(0.0, 66.0), Vec2::new(120.0, 32.0));
                if inside(ui, at, |ui| {
                    Btn::new("Go to Serve", Kind::Secondary).width(120.0).show(ui).clicked()
                }) {
                    self.go(View::Serve);
                }
            });
            return;
        }

        let m = snap.metrics.clone().unwrap_or_default();
        let dash = |s: String| if snap.metrics.is_some() { s } else { "–".into() };
        let r = row(ui, 74.0);
        let tiles = [
            ("Decode", dash(format!("{} tok/s", compact(m.decode_tok_s as f32, 1)))),
            ("Prefill", dash(format!("{} tok/s", compact(m.prefill_tok_s as f32, 0)))),
            ("Drafts accepted", dash(format!("{:.0}%", m.spec_accept_pct))),
            ("Prefix cache hits", dash(format!("{:.0}%", m.prefix_hit_pct))),
            ("Requests served", dash(compact(m.total_requests as f32, 0))),
        ];
        for ((label, value), c) in tiles.iter().zip(split(r, &[1.0; 5], 12.0)) {
            paint_card(ui, c);
            figure(ui, c.shrink2(Vec2::new(14.0, 13.0)), label, value, 19.0);
        }
        ui.add_space(4.0);

        let span = RANGES[self.range].1;
        let from = now - span;
        // More points than pixels adds nothing, so thin long ranges.
        let window: Vec<&Sample> = snap.samples.iter().filter(|s| s.t >= from).collect();
        let stride = (window.len() / 600).max(1);
        let line = |f: fn(&Sample) -> f32| -> Vec<(f64, f32)> {
            window.iter().step_by(stride).map(|s| (s.t, f(s))).collect()
        };
        let one = |name, points| {
            vec![Series {
                name,
                color: SERIES_1,
                points,
            }]
        };
        let hbm_limit = (m.hbm_limit_gib > 0.0).then_some(("Limit", m.hbm_limit_gib as f32));
        let base = LineChart {
            title: "",
            unit: "",
            decimals: 0,
            series: Vec::new(),
            limit: None,
            max: None,
            from,
            to: now,
        };
        let charts = [
            LineChart {
                title: "Decode speed",
                unit: " tok/s",
                decimals: 1,
                series: one("Decode", line(|s| s.decode)),
                ..base
            },
            LineChart {
                title: "Prefill speed",
                unit: " tok/s",
                series: one("Prefill", line(|s| s.prefill)),
                ..base
            },
            LineChart {
                title: "HBM in use",
                unit: " GiB",
                decimals: 1,
                series: one("HBM", line(|s| s.hbm)),
                limit: hbm_limit,
                max: hbm_limit.map(|l| nice_ceiling(l.1)),
                ..base
            },
            LineChart {
                title: "Requests",
                // Counts, so keep the halfway line on a whole number.
                max: Some(
                    window
                        .iter()
                        .map(|s| s.active.max(s.queued))
                        .fold(4.0, f32::max)
                        .div_euclid(2.0)
                        .mul_add(2.0, 2.0),
                ),
                series: vec![
                    Series {
                        name: "Active",
                        color: SERIES_1,
                        points: line(|s| s.active),
                    },
                    Series {
                        name: "Queued",
                        color: SERIES_2,
                        points: line(|s| s.queued),
                    },
                ],
                ..base
            },
        ];
        let area = ui.available_rect_before_wrap();
        let h = ((area.height() - 12.0) / 2.0).max(150.0);
        // Set by whichever chart is hovered and drawn by all of them on the next frame.
        let mut hover = None;
        for (i, pair) in charts.chunks(2).enumerate() {
            let line = Rect::from_min_size(
                area.min + Vec2::new(0.0, i as f32 * (h + 12.0)),
                Vec2::new(area.width(), h),
            );
            for (chart, r) in pair.iter().zip(split(line, &[1.0, 1.0], 12.0)) {
                let mut t = self.hover_t;
                let before = t;
                chart.show(ui, r, &mut t);
                if t != before || ui.rect_contains_pointer(r) {
                    hover = t;
                }
            }
        }
        if hover != self.hover_t {
            ui.ctx().request_repaint();
        }
        self.hover_t = hover;
    }
}
