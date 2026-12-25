//! Shared building blocks. Layout works on explicit rectangles so panels cannot push each
//! other around when their content changes.

use crate::theme::*;
use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Layout, Pos2, Rect, Response, Sense, Shape,
    StrokeKind, Ui, UiBuilder, Vec2, WidgetInfo, WidgetType,
};

// ----------------------------------------------------------------------
// Icons (Segoe Fluent Icons code points)
// ----------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Icon {
    Hunt,
    Hub,
    Serve,
    Chat,
    Telemetry,
    Activity,
    Settings,
    Search,
    Refresh,
    Copy,
    Play,
    Stop,
    Pause,
    Check,
    Cross,
    Warning,
    Send,
    External,
    Save,
    Trash,
    Folder,
    Link,
    Clock,
    Plus,
    Pin,
}

impl Icon {
    pub fn glyph(self) -> &'static str {
        match self {
            Icon::Hunt => "\u{F272}",
            Icon::Hub => "\u{E8F1}",
            Icon::Serve => "\u{E945}",
            Icon::Chat => "\u{E8BD}",
            Icon::Telemetry => "\u{E9D9}",
            Icon::Activity => "\u{EA37}",
            Icon::Settings => "\u{E713}",
            Icon::Search => "\u{E721}",
            Icon::Refresh => "\u{E72C}",
            Icon::Copy => "\u{E8C8}",
            Icon::Play => "\u{E768}",
            Icon::Stop => "\u{E71A}",
            Icon::Pause => "\u{E769}",
            Icon::Check => "\u{E73E}",
            Icon::Cross => "\u{E711}",
            Icon::Warning => "\u{E7BA}",
            Icon::Send => "\u{E724}",
            Icon::External => "\u{E8A7}",
            Icon::Save => "\u{E74E}",
            Icon::Trash => "\u{E74D}",
            Icon::Folder => "\u{E838}",
            Icon::Link => "\u{E71B}",
            Icon::Clock => "\u{E823}",
            Icon::Plus => "\u{E710}",
            Icon::Pin => "\u{E718}",
        }
    }
}

pub fn paint_icon(ui: &Ui, center: Pos2, icon: Icon, size: f32, color: Color32) {
    ui.painter().text(
        center,
        Align2::CENTER_CENTER,
        icon.glyph(),
        icon_font(size),
        color,
    );
}

// ----------------------------------------------------------------------
// Layout
// ----------------------------------------------------------------------

/// Split a rectangle into columns by weight.
pub fn split(rect: Rect, weights: &[f32], gap: f32) -> Vec<Rect> {
    let total: f32 = weights.iter().sum();
    let usable = rect.width() - gap * (weights.len().saturating_sub(1)) as f32;
    let mut x = rect.min.x;
    weights
        .iter()
        .map(|w| {
            let width = usable * w / total;
            let r = Rect::from_min_size(Pos2::new(x, rect.min.y), Vec2::new(width, rect.height()));
            x += width + gap;
            r
        })
        .collect()
}

/// Reserve a full-width row.
pub fn row(ui: &mut Ui, height: f32) -> Rect {
    let width = ui.available_width();
    ui.allocate_exact_size(Vec2::new(width, height), Sense::hover())
        .0
}

/// Run `f` in a top-down child confined to `rect`.
pub fn inside<R>(ui: &mut Ui, rect: Rect, f: impl FnOnce(&mut Ui) -> R) -> R {
    inside_with(ui, rect, Layout::top_down(Align::Min), f)
}

pub fn inside_with<R>(
    ui: &mut Ui,
    rect: Rect,
    layout: Layout,
    f: impl FnOnce(&mut Ui) -> R,
) -> R {
    let mut child = ui.new_child(
        UiBuilder::new()
            .id_salt((rect.min.x as i32, rect.min.y as i32))
            .max_rect(rect)
            .layout(layout),
    );
    child.set_clip_rect(ui.clip_rect().intersect(rect.expand(3.0)));
    f(&mut child)
}

pub fn paint_card(ui: &Ui, rect: Rect) {
    ui.painter().rect(
        rect,
        RADIUS,
        PANEL,
        stroke(1.0, HAIRLINE),
        StrokeKind::Inside,
    );
}

/// Panel with 16 px padding.
pub fn card<R>(ui: &mut Ui, rect: Rect, f: impl FnOnce(&mut Ui) -> R) -> R {
    paint_card(ui, rect);
    inside(ui, rect.shrink(16.0), f)
}

/// Card heading on the left with optional controls on the right.
pub fn card_head(ui: &mut Ui, title: &str, right: impl FnOnce(&mut Ui)) {
    let r = row(ui, 24.0);
    text(ui, r.left_center(), Align2::LEFT_CENTER, title, semibold(14.0), TEXT);
    inside_with(ui, r, Layout::right_to_left(Align::Center), right);
}

pub fn divider(ui: &mut Ui) {
    let r = row(ui, 1.0);
    ui.painter()
        .hline(r.x_range(), r.center().y, stroke(1.0, HAIRLINE));
}

// ----------------------------------------------------------------------
// Text
// ----------------------------------------------------------------------

pub fn text(
    ui: &Ui,
    pos: Pos2,
    align: Align2,
    s: impl ToString,
    font: FontId,
    color: Color32,
) -> Rect {
    ui.painter().text(pos, align, s, font, color)
}

/// Single line cut with an ellipsis at `max_w`. Returns the painted rectangle.
pub fn elided(
    ui: &Ui,
    pos: Pos2,
    align: Align2,
    s: &str,
    font: FontId,
    color: Color32,
    max_w: f32,
) -> Rect {
    let mut job = egui::text::LayoutJob::simple_singleline(s.to_owned(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(max_w.max(8.0));
    let galley = ui.fonts(|f| f.layout_job(job));
    let rect = align.anchor_size(pos, galley.size());
    ui.painter().galley(rect.min, galley, color);
    rect
}

pub fn text_width(ui: &Ui, s: &str, font: FontId) -> f32 {
    ui.fonts(|f| f.layout_no_wrap(s.to_owned(), font, TEXT).size().x)
}

/// Wrapped paragraph.
pub fn para(ui: &mut Ui, s: impl Into<String>, size: f32, color: Color32) -> Response {
    ui.add(egui::Label::new(egui::RichText::new(s).font(body(size)).color(color)).wrap())
}

/// Centred message for a panel with nothing to show yet.
pub fn empty_state(ui: &mut Ui, icon: Icon, title: &str, hint: &str) {
    let area = ui.available_rect_before_wrap();
    let c = area.center();
    paint_icon(ui, c - Vec2::new(0.0, 34.0), icon, 22.0, DIM);
    text(
        ui,
        c - Vec2::new(0.0, 6.0),
        Align2::CENTER_CENTER,
        title,
        semibold(14.0),
        TEXT_2,
    );
    let galley = ui.fonts(|f| {
        let mut job = egui::text::LayoutJob::simple(
            hint.to_owned(),
            body(13.0),
            TEXT_3,
            (area.width() - 24.0).clamp(60.0, 380.0),
        );
        job.halign = Align::Center;
        f.layout_job(job)
    });
    ui.painter()
        .galley(c + Vec2::new(0.0, 10.0), galley, TEXT_3);
}

// ----------------------------------------------------------------------
// Controls
// ----------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Primary,
    Secondary,
    Ghost,
    Danger,
}

pub fn focus_ring(ui: &Ui, rect: Rect, resp: &Response) {
    if resp.has_focus() {
        ui.painter().rect_stroke(
            rect.expand(2.0),
            CornerRadius::same(9),
            stroke(1.5, ICE),
            StrokeKind::Outside,
        );
    }
}

pub struct Btn<'a> {
    label: &'a str,
    icon: Option<Icon>,
    kind: Kind,
    enabled: bool,
    height: f32,
    width: Option<f32>,
}

impl<'a> Btn<'a> {
    pub fn new(label: &'a str, kind: Kind) -> Self {
        Self {
            label,
            icon: None,
            kind,
            enabled: true,
            height: 32.0,
            width: None,
        }
    }
    pub fn icon(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }
    pub fn enabled(mut self, on: bool) -> Self {
        self.enabled = on;
        self
    }
    pub fn height(mut self, h: f32) -> Self {
        self.height = h;
        self
    }
    pub fn width(mut self, w: f32) -> Self {
        self.width = Some(w);
        self
    }

    pub fn show(self, ui: &mut Ui) -> Response {
        let font = if matches!(self.kind, Kind::Primary | Kind::Danger) {
            semibold(13.5)
        } else {
            body(13.5)
        };
        let label_w = if self.label.is_empty() {
            0.0
        } else {
            text_width(ui, self.label, font.clone())
        };
        let icon_w = if self.icon.is_some() { 16.0 } else { 0.0 };
        let gap = if label_w > 0.0 && icon_w > 0.0 { 8.0 } else { 0.0 };
        let pad = if label_w == 0.0 {
            (self.height - icon_w) / 2.0
        } else if self.kind == Kind::Ghost {
            10.0
        } else {
            14.0
        };
        let content = label_w + icon_w + gap;
        let size = Vec2::new(self.width.unwrap_or(content + pad * 2.0), self.height);
        let sense = if self.enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let (rect, resp) = ui.allocate_exact_size(size, sense);
        resp.widget_info(|| {
            WidgetInfo::labeled(WidgetType::Button, self.enabled, self.label)
        });
        if !ui.is_rect_visible(rect) {
            return resp;
        }
        let hover = ui.ctx().animate_bool_with_time(
            resp.id,
            self.enabled && (resp.hovered() || resp.has_focus()),
            0.14,
        );
        let (fill, edge, ink) = match self.kind {
            Kind::Primary => (mix(ICE, ICE_HOVER, hover), Color32::TRANSPARENT, ON_ICE),
            Kind::Secondary => (mix(RAISED, RAISED_HOVER, hover), EDGE, TEXT),
            Kind::Ghost => (tint(HOVER, hover), Color32::TRANSPARENT, mix(TEXT_2, TEXT, hover)),
            Kind::Danger => (tint(BAD, 0.12 + 0.10 * hover), tint(BAD, 0.45), BAD),
        };
        let fade = if self.enabled { 1.0 } else { 0.4 };
        // Pressing nudges the face down a pixel, so the click has a physical answer.
        let face = if resp.is_pointer_button_down_on() {
            rect.translate(Vec2::new(0.0, 1.0))
        } else {
            rect
        };
        ui.painter().rect(
            face,
            RADIUS,
            fill.gamma_multiply(fade),
            stroke(1.0, edge.gamma_multiply(fade)),
            StrokeKind::Inside,
        );
        let ink = ink.gamma_multiply(fade);
        let mut x = face.center().x - content / 2.0;
        if let Some(icon) = self.icon {
            paint_icon(ui, Pos2::new(x + 8.0, face.center().y), icon, 14.0, ink);
            x += icon_w + gap;
        }
        if label_w > 0.0 {
            text(
                ui,
                Pos2::new(x, face.center().y - 0.5),
                Align2::LEFT_CENTER,
                self.label,
                font,
                ink,
            );
        }
        focus_ring(ui, rect, &resp);
        if self.enabled {
            resp.on_hover_cursor(egui::CursorIcon::PointingHand)
        } else {
            resp
        }
    }
}

pub fn icon_btn(ui: &mut Ui, icon: Icon, tip: &str) -> Response {
    let r = Btn::new("", Kind::Ghost).icon(icon).height(28.0).show(ui);
    r.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, tip));
    r.on_hover_text(tip)
}

/// Mutually exclusive options. Returns the clicked index.
pub fn segmented(ui: &mut Ui, options: &[&str], current: usize, enabled: bool) -> Option<usize> {
    let font = body(13.0);
    let labels: Vec<f32> = options
        .iter()
        .map(|o| text_width(ui, o, font.clone()))
        .collect();
    // Tighten the padding before letting anything be cut off.
    let spare = ui.available_width() - 6.0 - labels.iter().sum::<f32>();
    let pad = (spare / options.len() as f32).clamp(8.0, 24.0);
    let widths: Vec<f32> = labels.iter().map(|w| w + pad).collect();
    let total = widths.iter().sum::<f32>() + 6.0;
    let (rect, base) = ui.allocate_exact_size(Vec2::new(total, 32.0), Sense::hover());
    ui.painter().rect(
        rect,
        RADIUS,
        WELL,
        stroke(1.0, HAIRLINE),
        StrokeKind::Inside,
    );
    let mut x = rect.min.x + 3.0;
    let mut clicked = None;
    for (i, (label, w)) in options.iter().zip(&widths).enumerate() {
        let r = Rect::from_min_size(Pos2::new(x, rect.min.y + 3.0), Vec2::new(*w, 26.0));
        x += w;
        let sense = if enabled { Sense::click() } else { Sense::hover() };
        let resp = ui.interact(r, base.id.with(i), sense);
        let on = i == current;
        resp.widget_info(|| {
            WidgetInfo::selected(WidgetType::RadioButton, enabled, on, *label)
        });
        if on {
            ui.painter().rect_filled(r, RADIUS_SM, RAISED_HOVER);
        }
        let ink = match (enabled, on || resp.hovered()) {
            (false, _) => TEXT_3,
            (true, true) => TEXT,
            (true, false) => TEXT_2,
        };
        text(ui, r.center(), Align2::CENTER_CENTER, label, font.clone(), ink);
        focus_ring(ui, r, &resp);
        if resp.clicked() {
            clicked = Some(i);
        }
    }
    clicked
}

/// Switch followed by its label. Returns true when toggled.
pub fn switch(ui: &mut Ui, on: &mut bool, label: &str) -> Response {
    let font = body(13.5);
    let label_w = if label.is_empty() {
        0.0
    } else {
        text_width(ui, label, font.clone()) + 10.0
    };
    let (rect, mut resp) =
        ui.allocate_exact_size(Vec2::new(34.0 + label_w, 24.0), Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    resp.widget_info(|| WidgetInfo::selected(WidgetType::Checkbox, true, *on, label));
    let t = ui.ctx().animate_bool_with_time(resp.id, *on, 0.14);
    let track = Rect::from_center_size(
        Pos2::new(rect.min.x + 17.0, rect.center().y),
        Vec2::new(34.0, 18.0),
    );
    ui.painter().rect(
        track,
        CornerRadius::same(9),
        mix(RAISED, ICE, t),
        stroke(1.0, mix(EDGE, ICE, t)),
        StrokeKind::Inside,
    );
    ui.painter().circle_filled(
        Pos2::new(track.min.x + 9.0 + 16.0 * t, track.center().y),
        5.5,
        mix(TEXT_2, ON_ICE, t),
    );
    if !label.is_empty() {
        text(
            ui,
            Pos2::new(track.max.x + 10.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            font,
            TEXT,
        );
    }
    focus_ring(ui, track, &resp);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Small on/off filter.
pub fn chip(ui: &mut Ui, label: &str, count: Option<usize>, on: bool) -> Response {
    let font = body(12.5);
    let shown = match count {
        Some(n) => format!("{label}  {n}"),
        None => label.to_string(),
    };
    let w = text_width(ui, &shown, font.clone()) + 20.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 26.0), Sense::click());
    resp.widget_info(|| WidgetInfo::selected(WidgetType::Checkbox, true, on, label));
    let hover = resp.hovered();
    let (fill, edge, ink) = if on {
        (tint(ICE, 0.14), tint(ICE, 0.5), TEXT)
    } else if hover {
        (HOVER, EDGE, TEXT)
    } else {
        (Color32::TRANSPARENT, HAIRLINE, TEXT_2)
    };
    ui.painter()
        .rect(rect, RADIUS, fill, stroke(1.0, edge), StrokeKind::Inside);
    text(ui, rect.center(), Align2::CENTER_CENTER, shown, font, ink);
    focus_ring(ui, rect, &resp);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Placeholder text, quieter than anything typed.
pub fn hint(s: &str) -> egui::RichText {
    egui::RichText::new(s).color(TEXT_3)
}

/// Text field with the app's fill, edge and focus treatment.
pub fn field(ui: &mut Ui, edit: egui::TextEdit<'_>, width: f32) -> Response {
    ui.add(
        edit.desired_width(width)
            .background_color(WELL)
            .margin(egui::Margin::symmetric(10, 7)),
    )
}

// ----------------------------------------------------------------------
// Status
// ----------------------------------------------------------------------

pub fn dot(ui: &Ui, center: Pos2, color: Color32) {
    ui.painter().circle_filled(center, 6.5, tint(color, 0.18));
    ui.painter().circle_filled(center, 3.5, color);
}

/// Label above a value.
pub fn figure(ui: &Ui, rect: Rect, label: &str, value: &str, size: f32) {
    elided(
        ui,
        rect.left_top(),
        Align2::LEFT_TOP,
        label,
        body(12.5),
        TEXT_3,
        rect.width(),
    );
    elided(
        ui,
        rect.left_top() + Vec2::new(0.0, 19.0),
        Align2::LEFT_TOP,
        value,
        semibold(size),
        TEXT,
        rect.width(),
    );
}

/// Banner for something that needs a decision. Buttons go in `actions` (right to left).
pub fn banner(
    ui: &mut Ui,
    icon: Icon,
    color: Color32,
    message: &str,
    actions: impl FnOnce(&mut Ui),
) {
    let r = row(ui, 44.0);
    ui.painter().rect(
        r,
        RADIUS,
        tint(color, 0.09),
        stroke(1.0, tint(color, 0.35)),
        StrokeKind::Inside,
    );
    paint_icon(ui, Pos2::new(r.min.x + 22.0, r.center().y), icon, 15.0, color);
    let inner = Rect::from_min_max(
        Pos2::new(r.min.x + 42.0, r.min.y + 6.0),
        Pos2::new(r.max.x - 8.0, r.max.y - 6.0),
    );
    let used = inside_with(ui, inner, Layout::right_to_left(Align::Center), |ui| {
        actions(ui);
        inner.max.x - ui.available_rect_before_wrap().max.x
    });
    elided(
        ui,
        inner.left_center(),
        Align2::LEFT_CENTER,
        message,
        body(13.5),
        TEXT,
        inner.width() - used - 12.0,
    );
}

// ----------------------------------------------------------------------
// Line chart
// ----------------------------------------------------------------------

pub struct Series<'a> {
    pub name: &'a str,
    pub color: Color32,
    /// `(unix seconds, value)`, oldest first.
    pub points: Vec<(f64, f32)>,
}

pub struct LineChart<'a> {
    pub title: &'a str,
    pub unit: &'a str,
    pub decimals: usize,
    pub series: Vec<Series<'a>>,
    /// Named reference value, drawn dashed.
    pub limit: Option<(&'a str, f32)>,
    /// Fixed top of the axis, otherwise fitted to the data.
    pub max: Option<f32>,
    pub from: f64,
    pub to: f64,
}

/// Smallest round number that is at least `v` and still reads well when halved.
pub fn nice_ceiling(v: f32) -> f32 {
    if !(v.is_finite() && v > 0.0) {
        return 1.0;
    }
    let base = 10f32.powf(v.log10().floor());
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
        .iter()
        .map(|m| m * base)
        .find(|c| *c >= v * 0.999)
        .unwrap_or(10.0 * base)
}

pub fn compact(v: f32, decimals: usize) -> String {
    if v.abs() >= 10_000.0 {
        format!("{:.1}K", v / 1000.0)
    } else if v.abs() >= 1000.0 {
        let n = v.round() as i64;
        format!("{},{:03}", n / 1000, n % 1000)
    } else if v.fract().abs() < 0.001 {
        format!("{v:.0}")
    } else {
        let decimals = if v < 10.0 { decimals.max(1) } else { decimals };
        format!("{v:.decimals$}")
    }
}

impl LineChart<'_> {
    /// Draw into `rect`. `hover_t` is shared so every chart shows the same moment.
    pub fn show(&self, ui: &mut Ui, rect: Rect, hover_t: &mut Option<f64>) {
        paint_card(ui, rect);
        let r = rect.shrink2(Vec2::new(16.0, 12.0));
        text(ui, r.left_top(), Align2::LEFT_TOP, self.title, semibold(13.5), TEXT);

        let plot = Rect::from_min_max(
            Pos2::new(r.min.x + 40.0, r.min.y + 30.0),
            Pos2::new(r.max.x, r.max.y - 18.0),
        );
        if plot.width() < 40.0 || plot.height() < 20.0 {
            return;
        }
        let peak = self
            .series
            .iter()
            .flat_map(|s| s.points.iter().map(|p| p.1))
            .chain(self.limit.map(|l| l.1))
            .fold(0.0f32, f32::max);
        let top = self.max.unwrap_or_else(|| nice_ceiling(peak * 1.05));
        let span = (self.to - self.from).max(1.0);
        let at = |t: f64, v: f32| {
            Pos2::new(
                plot.min.x + ((t - self.from) / span) as f32 * plot.width(),
                plot.max.y - (v / top).clamp(0.0, 1.0) * plot.height(),
            )
        };
        let p = ui.painter().with_clip_rect(rect);

        for f in [0.0, 0.5, 1.0] {
            let y = plot.max.y - f * plot.height();
            p.hline(plot.x_range(), y, stroke(1.0, HAIRLINE));
            p.text(
                Pos2::new(plot.min.x - 8.0, y),
                Align2::RIGHT_CENTER,
                compact(top * f, self.decimals),
                body(11.5),
                TEXT_3,
            );
        }
        let minutes = (span / 60.0).round();
        for (x, align, label) in [
            (plot.min.x, Align2::LEFT_TOP, format!("{minutes} min ago")),
            (plot.max.x, Align2::RIGHT_TOP, "now".to_string()),
        ] {
            p.text(Pos2::new(x, plot.max.y + 4.0), align, label, body(11.5), TEXT_3);
        }

        for s in &self.series {
            // Break the line where polling stopped, instead of drawing a slope nobody measured.
            for run in s.points.chunk_by(|a, b| b.0 - a.0 < 12.0) {
                let pts: Vec<Pos2> = run.iter().map(|&(t, v)| at(t, v)).collect();
                if self.series.len() == 1 && pts.len() > 1 {
                    let mut mesh = egui::Mesh::default();
                    let wash = tint(s.color, 0.10);
                    for q in &pts {
                        let i = mesh.vertices.len() as u32;
                        mesh.colored_vertex(*q, wash);
                        mesh.colored_vertex(Pos2::new(q.x, plot.max.y), wash);
                        if i >= 2 {
                            mesh.add_triangle(i - 2, i - 1, i);
                            mesh.add_triangle(i - 1, i, i + 1);
                        }
                    }
                    p.add(Shape::mesh(mesh));
                }
                p.add(Shape::line(pts, stroke(2.0, s.color)));
            }
        }
        if let Some((name, v)) = self.limit {
            let y = at(self.to, v).y;
            p.extend(Shape::dashed_line(
                &[Pos2::new(plot.min.x, y), Pos2::new(plot.max.x, y)],
                stroke(1.5, TEXT_3),
                6.0,
                4.0,
            ));
            p.text(
                Pos2::new(plot.max.x, y + 3.0),
                Align2::RIGHT_TOP,
                format!("{name} {}", compact(v, self.decimals)),
                body(11.5),
                TEXT_2,
            );
        }

        let resp = ui.interact(plot, ui.id().with(self.title), Sense::hover());
        if let Some(pos) = resp.hover_pos() {
            *hover_t =
                Some(self.from + ((pos.x - plot.min.x) / plot.width()) as f64 * span);
        }
        // Header readout: the hovered moment, or the latest value.
        let nearest = |s: &Series| match *hover_t {
            Some(t) => s
                .points
                .iter()
                .min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs()))
                .filter(|q| (q.0 - t).abs() < span * 0.03 + 4.0)
                .copied(),
            None => s.points.last().copied(),
        };
        let mut x = r.max.x;
        for s in self.series.iter().rev() {
            let q = nearest(s);
            let value = q.map_or("–".into(), |q| {
                format!("{}{}", compact(q.1, self.decimals), self.unit)
            });
            let label = if self.series.len() > 1 {
                format!("{} {value}", s.name)
            } else {
                value
            };
            let t = p.text(
                Pos2::new(x, r.min.y),
                Align2::RIGHT_TOP,
                label,
                body(13.0),
                TEXT_2,
            );
            x = t.min.x - 16.0;
            if self.series.len() > 1 {
                p.circle_filled(Pos2::new(t.min.x - 9.0, t.center().y), 4.0, s.color);
                x -= 10.0;
            }
            if let Some(q) = q {
                let c = at(q.0, q.1);
                if hover_t.is_some() {
                    p.vline(c.x, plot.y_range(), stroke(1.0, EDGE));
                }
                p.circle_filled(c, 6.0, PANEL);
                p.circle_filled(c, 4.0, s.color);
            }
        }
        if let Some(t) = *hover_t {
            let ago = (self.to - t).max(0.0);
            p.text(
                Pos2::new(plot.center().x, plot.max.y + 4.0),
                Align2::CENTER_TOP,
                format!("{} ago", crate::parsers::human_duration(ago)),
                body(11.5),
                TEXT_2,
            );
        }
    }
}
