//! Pure Obsidian Glass design tokens & custom painters faithful to `trill_hunt_ui_concept.jpg`.

use egui::{Color32, CornerRadius, FontId, Pos2, Rect, Stroke, Ui, Vec2};

// Surface palette
pub const BG_CANVAS: Color32 = Color32::from_rgb(0x0A, 0x0C, 0x10);
pub const BG_PANEL: Color32 = Color32::from_rgb(0x11, 0x13, 0x18);
pub const BG_SURFACE: Color32 = Color32::from_rgb(0x15, 0x18, 0x1F);
pub const BG_SURFACE_HOVER: Color32 = Color32::from_rgb(0x1B, 0x20, 0x29);
pub const BG_TRACK: Color32 = Color32::from_rgb(0x18, 0x1C, 0x24);

// Borders (1px hairline rgba(255,255,255,0.08))
pub const BORDER_SUBTLE: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 20);
pub const BORDER_STRONG: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 36);
pub const HAIRLINE: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 18);

// Accents
pub const CYAN: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);
pub const CYAN_SOFT: Color32 = Color32::from_rgba_premultiplied(0x0C, 0x22, 0x2E, 0x95);
pub const CYAN_BORDER: Color32 = Color32::from_rgba_premultiplied(0x38, 0xBD, 0xF8, 0xB8);
pub const EMERALD: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
pub const AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
pub const RED: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);

// 4-step neutral typography scale
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xF3, 0xF4, 0xF6);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xB4, 0xBC, 0xC8);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x78, 0x82, 0x91);
pub const TEXT_FAINT: Color32 = Color32::from_rgb(0x52, 0x5A, 0x67);

// Typography helpers (4 clean steps)
pub fn font_title() -> FontId {
    FontId::proportional(16.0)
}
pub fn font_section() -> FontId {
    FontId::proportional(14.0)
}
pub fn font_body() -> FontId {
    FontId::proportional(13.0)
}
pub fn font_meta() -> FontId {
    FontId::proportional(11.5)
}
pub fn font_mono() -> FontId {
    FontId::monospace(12.0)
}
pub fn font_mono_small() -> FontId {
    FontId::monospace(11.0)
}

pub fn apply_obsidian_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.dark_mode = true;
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.faint_bg_color = BG_SURFACE;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.selection.bg_fill = Color32::from_rgba_premultiplied(56, 189, 248, 70);
    visuals.selection.stroke = Stroke::new(1.0_f32, CYAN);
    visuals.window_corner_radius = CornerRadius::same(14);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.menu_corner_radius = CornerRadius::same(10);

    let r = CornerRadius::same(9);
    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = r;

    visuals.widgets.inactive.bg_fill = BG_SURFACE;
    visuals.widgets.inactive.weak_bg_fill = BG_SURFACE;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = r;

    visuals.widgets.hovered.bg_fill = BG_SURFACE_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_SURFACE_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = r;

    visuals.widgets.active.bg_fill = Color32::from_rgb(0x1E, 0x24, 0x30);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(0x1E, 0x24, 0x30);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, CYAN_BORDER);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.active.corner_radius = r;

    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.scroll.bar_width = 6.0;
    style.spacing.scroll.floating = true;
    ctx.set_style(style);
}

pub fn panel_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(egui::Margin::symmetric(18, 16))
}

/// Draw a glowing status dot (subtle halo + crisp core).
pub fn paint_glow_dot(painter: &egui::Painter, center: Pos2, radius: f32, color: Color32, pulse: f32) {
    let glow_alpha = (38.0 + pulse * 38.0).clamp(0.0, 90.0) as u8;
    let outer = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), glow_alpha);
    let mid = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), glow_alpha + 40);
    painter.circle_filled(center, radius * 2.25, outer);
    painter.circle_filled(center, radius * 1.45, mid);
    painter.circle_filled(center, radius, color);
}

/// Smooth 60fps ice-cyan progress bar with sliding specular glint.
pub fn paint_progress_bar(
    ui: &mut Ui,
    width: f32,
    height: f32,
    progress: f32,
    running: bool,
    locked: bool,
    time_secs: f64,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::hover());
    let painter = ui.painter();
    let rad = CornerRadius::same((height * 0.5) as u8);

    // Track
    painter.rect_filled(rect, rad, BG_TRACK);
    painter.rect_stroke(
        rect,
        rad,
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
        egui::StrokeKind::Inside,
    );

    let accent = if locked { EMERALD } else { CYAN };

    if locked {
        painter.rect_filled(rect, rad, Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 200));
        return;
    }

    let min_fill = if running { 0.14 } else { 0.0 };
    let frac = progress.clamp(min_fill, 1.0);
    if frac > 0.001 {
        let fill_w = (rect.width() * frac).max(height);
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
        let base_col = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 145);
        painter.rect_filled(fill_rect, rad, base_col);
        // Brighter leading halo
        let glow_rect = Rect::from_min_size(
            Pos2::new(fill_rect.max.x - (fill_w * 0.35).min(48.0), fill_rect.min.y),
            Vec2::new((fill_w * 0.35).min(48.0), fill_rect.height()),
        );
        painter.rect_filled(
            glow_rect,
            rad,
            Color32::from_rgba_unmultiplied(220, 245, 255, 190),
        );
    }

    // Subtle sliding ice-cyan glint while hunting
    if running {
        let glint_w = (rect.width() * 0.18).clamp(60.0, 150.0);
        let phase = ((time_secs * 0.55) % 1.35) as f32;
        let x0 = rect.min.x + phase * (rect.width() + glint_w) - glint_w;
        let x1 = (x0 + glint_w).min(rect.max.x);
        let cx0 = x0.max(rect.min.x);
        if x1 > cx0 {
            let mid = (cx0 + x1) * 0.5;
            let g_soft = Rect::from_min_max(Pos2::new(cx0, rect.min.y), Pos2::new(x1, rect.max.y));
            painter.rect_filled(g_soft, rad, Color32::from_rgba_unmultiplied(56, 189, 248, 85));
            let core_hw = ((x1 - cx0) * 0.28).max(4.0);
            let g_core = Rect::from_min_max(
                Pos2::new((mid - core_hw).max(rect.min.x), rect.min.y),
                Pos2::new((mid + core_hw).min(rect.max.x), rect.max.y),
            );
            painter.rect_filled(g_core, rad, Color32::from_rgba_unmultiplied(230, 248, 255, 195));
        }
    }
}

/// Tiny crisp sparkline for live `decode_tok_s` telemetry.
pub fn paint_sparkline(ui: &mut Ui, size: Vec2, samples: &[f32], color: Color32) {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(
        rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(255, 255, 255, 8),
    );
    if samples.len() < 2 {
        let y = rect.center().y;
        painter.line_segment(
            [Pos2::new(rect.min.x + 3.0, y), Pos2::new(rect.max.x - 3.0, y)],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 60)),
        );
        return;
    }
    let max_val = samples
        .iter()
        .copied()
        .fold(1.0f32, f32::max)
        .max(1.0);
    let pad = 3.0;
    let w = (rect.width() - pad * 2.0).max(1.0);
    let h = (rect.height() - pad * 2.0).max(1.0);
    let n = (samples.len() - 1) as f32;
    let pts: Vec<Pos2> = samples
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let x = rect.min.x + pad + (i as f32 / n) * w;
            let norm = (v / max_val).clamp(0.0, 1.0);
            let y = rect.max.y - pad - norm * h;
            Pos2::new(x, y)
        })
        .collect();
    painter.add(egui::Shape::line(pts.clone(), Stroke::new(1.5_f32, color)));
    if let Some(last) = pts.last() {
        painter.circle_filled(*last, 2.2, color);
    }
}
