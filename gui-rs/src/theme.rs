//! Design tokens. Obsidian surfaces, one ice accent, and status colours that always travel
//! with a word or an icon.

use egui::{Color32, CornerRadius, FontData, FontFamily, FontId, FontTweak, Stroke, Vec2};
use std::sync::Arc;

pub const CANVAS: Color32 = Color32::from_rgb(0x0B, 0x0D, 0x11);
pub const SIDEBAR: Color32 = Color32::from_rgb(0x0E, 0x10, 0x15);
pub const PANEL: Color32 = Color32::from_rgb(0x12, 0x15, 0x1B);
pub const RAISED: Color32 = Color32::from_rgb(0x1A, 0x1E, 0x26);
pub const RAISED_HOVER: Color32 = Color32::from_rgb(0x22, 0x27, 0x31);
pub const WELL: Color32 = Color32::from_rgb(0x0D, 0x0F, 0x14);

pub const HAIRLINE: Color32 = white(16);
pub const EDGE: Color32 = white(30);
pub const HOVER: Color32 = white(10);

pub const ICE: Color32 = Color32::from_rgb(0x7D, 0xD3, 0xF3);
pub const ICE_HOVER: Color32 = Color32::from_rgb(0xA3, 0xE1, 0xF8);
pub const ON_ICE: Color32 = Color32::from_rgb(0x08, 0x1A, 0x22);

/// Data marks. Checked for contrast and colour-vision separation on `PANEL`.
pub const SERIES_1: Color32 = Color32::from_rgb(0x3A, 0xA5, 0xD8);
pub const SERIES_2: Color32 = Color32::from_rgb(0xE7, 0x66, 0x24);

pub const GOOD: Color32 = Color32::from_rgb(0x4A, 0xD2, 0x95);
pub const WARN: Color32 = Color32::from_rgb(0xF0, 0xB4, 0x4C);
pub const BAD: Color32 = Color32::from_rgb(0xF4, 0x7C, 0x76);

pub const TEXT: Color32 = Color32::from_rgb(0xEE, 0xF1, 0xF5);
pub const TEXT_2: Color32 = Color32::from_rgb(0xAE, 0xB6, 0xC2);
/// Quietest readable text: 4.9:1 on `PANEL`.
pub const TEXT_3: Color32 = Color32::from_rgb(0x82, 0x8B, 0x99);
/// Decoration only, never text.
pub const DIM: Color32 = Color32::from_rgb(0x3C, 0x44, 0x50);

pub const RADIUS: CornerRadius = CornerRadius::same(8);
pub const RADIUS_SM: CornerRadius = CornerRadius::same(5);

/// White at `a`/255 opacity. egui colours are premultiplied, so every channel carries the alpha.
pub const fn white(a: u8) -> Color32 {
    Color32::from_rgba_premultiplied(a, a, a, a)
}

pub fn stroke(width: f32, color: Color32) -> Stroke {
    Stroke::new(width, color)
}

/// `c` at the given opacity, blended the way the eye expects.
pub fn tint(c: Color32, opacity: f32) -> Color32 {
    c.gamma_multiply(opacity)
}

pub fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    a.lerp_to_gamma(b, t.clamp(0.0, 1.0))
}

const SEMIBOLD: &str = "semibold";
const ICONS: &str = "icons";

pub fn body(size: f32) -> FontId {
    FontId::proportional(size)
}
pub fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(SEMIBOLD.into()))
}
pub fn mono(size: f32) -> FontId {
    // Consolas is drawn small for its point size.
    FontId::monospace(size + 1.0)
}
pub fn icon_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(ICONS.into()))
}

/// Use the fonts Windows already has: Segoe UI in two real weights, Consolas, and the
/// system icon set. Anything missing falls back to egui's bundled fonts.
fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let dir = std::env::var_os("SystemRoot")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "C:\\Windows".into())
        .join("Fonts");
    let mut load = |name: &str, files: &[&str], tweak: FontTweak| -> bool {
        let Some(bytes) = files.iter().find_map(|f| std::fs::read(dir.join(f)).ok()) else {
            return false;
        };
        fonts
            .font_data
            .insert(name.into(), Arc::new(FontData::from_owned(bytes).tweak(tweak)));
        true
    };
    let sans = load("ui", &["segoeui.ttf"], FontTweak::default());
    let semi = load("ui-semibold", &["seguisb.ttf"], FontTweak::default());
    let code = load(
        "code",
        &["consola.ttf", "CascadiaMono.ttf"],
        FontTweak::default(),
    );
    let icons = load(
        ICONS,
        &["SegoeIcons.ttf", "segmdl2.ttf"],
        FontTweak::default(),
    );

    let fallback_sans = fonts.families[&FontFamily::Proportional].clone();
    if sans {
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .insert(0, "ui".into());
    }
    if code {
        fonts
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .insert(0, "code".into());
    }
    let mut semi_family = fallback_sans.clone();
    if sans {
        semi_family.insert(0, "ui".into());
    }
    if semi {
        semi_family.insert(0, "ui-semibold".into());
    }
    fonts
        .families
        .insert(FontFamily::Name(SEMIBOLD.into()), semi_family);
    let mut icon_family = fallback_sans;
    if icons {
        icon_family.insert(0, ICONS.into());
    }
    fonts
        .families
        .insert(FontFamily::Name(ICONS.into()), icon_family);
    ctx.set_fonts(fonts);
}

pub fn apply(ctx: &egui::Context) {
    install_fonts(ctx);
    ctx.set_theme(egui::Theme::Dark);

    let mut v = egui::Visuals::dark();
    v.panel_fill = CANVAS;
    v.window_fill = PANEL;
    v.extreme_bg_color = WELL;
    v.faint_bg_color = RAISED;
    v.override_text_color = Some(TEXT);
    v.hyperlink_color = ICE;
    v.selection.bg_fill = tint(ICE, 0.28);
    v.selection.stroke = stroke(1.5, ICE);
    v.window_corner_radius = RADIUS;
    v.menu_corner_radius = RADIUS;
    v.window_stroke = stroke(1.0, EDGE);
    v.window_shadow = egui::Shadow::NONE;
    v.popup_shadow = egui::Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: Color32::from_black_alpha(130),
    };
    v.text_cursor.stroke = stroke(1.5, ICE);
    v.striped = false;

    let w = &mut v.widgets;
    for (state, fill, edge) in [
        (&mut w.noninteractive, PANEL, HAIRLINE),
        (&mut w.inactive, RAISED, HAIRLINE),
        (&mut w.hovered, RAISED_HOVER, EDGE),
        (&mut w.active, RAISED_HOVER, ICE),
        (&mut w.open, RAISED_HOVER, EDGE),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = stroke(1.0, edge);
        state.fg_stroke = stroke(1.0, TEXT_2);
        state.corner_radius = RADIUS_SM;
        state.expansion = 0.0;
    }

    ctx.all_styles_mut(|s| {
        s.visuals = v.clone();
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(12.0, 6.0);
        s.spacing.interact_size.y = 30.0;
        s.spacing.scroll = egui::style::ScrollStyle::thin();
        s.spacing.slider_rail_height = 4.0;
        s.interaction.tooltip_delay = 0.35;
        s.interaction.selectable_labels = false;
        for (style, font) in [
            (egui::TextStyle::Body, body(13.5)),
            (egui::TextStyle::Button, body(13.5)),
            (egui::TextStyle::Small, body(12.0)),
            (egui::TextStyle::Monospace, mono(12.5)),
            (egui::TextStyle::Heading, semibold(22.0)),
        ] {
            s.text_styles.insert(style, font);
        }
    });
}
