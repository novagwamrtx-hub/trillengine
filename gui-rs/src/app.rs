//! Application shell: navigation, command palette, toasts, shortcuts and saved settings.

use crate::catalog::{resolve_model, HubModel};
use crate::config::{AppSettings, ACCELERATORS};
use crate::controller::{Controller, EngineOp, SharedState};
use crate::hunt::HuntPhase;
use crate::parsers::{human_duration, now_unix, LogLevel};
use crate::process::open_browser;
use crate::theme::*;
use crate::views::activity::LogView;
use crate::views::hub::HubUiState;
use crate::widgets::*;
use egui::{Align, Align2, Color32, Key, Layout, Modifiers, Pos2, Rect, Sense, StrokeKind, Ui, Vec2};
use std::sync::Arc;
use std::time::Duration;

const SIDEBAR_W: f32 = 216.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum View {
    Hunt,
    Hub,
    Serve,
    Playground,
    Telemetry,
    Activity,
    Settings,
}

impl View {
    pub const ALL: [View; 7] = [
        View::Hunt,
        View::Hub,
        View::Serve,
        View::Playground,
        View::Telemetry,
        View::Activity,
        View::Settings,
    ];

    pub fn label(self) -> &'static str {
        match self {
            View::Hunt => "Hunt",
            View::Hub => "Hub",
            View::Serve => "Serve",
            View::Playground => "Playground",
            View::Telemetry => "Telemetry",
            View::Activity => "Activity",
            View::Settings => "Settings",
        }
    }

    fn icon(self) -> Icon {
        match self {
            View::Hunt => Icon::Hunt,
            View::Hub => Icon::Hub,
            View::Serve => Icon::Serve,
            View::Playground => Icon::Chat,
            View::Telemetry => Icon::Telemetry,
            View::Activity => Icon::Activity,
            View::Settings => Icon::Settings,
        }
    }

    pub fn id(self) -> String {
        self.label().to_ascii_lowercase()
    }

    pub fn from_id(id: &str) -> View {
        View::ALL
            .into_iter()
            .find(|v| v.id() == id)
            .unwrap_or(View::Hunt)
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum Action {
    Go(View),
    HuntOne(&'static str),
    HuntAll,
    StopHunt,
    Refresh,
    Serve(String),
    Relaunch,
    StopServe,
    Engine(EngineOp),
    Dashboard,
    CopyUrl,
    StopSession,
    NewChat,
    ClearLog,
}

pub struct Command {
    pub label: String,
    pub hint: String,
    pub action: Action,
    /// Why it cannot run right now.
    pub blocked: Option<&'static str>,
}

/// Best subsequence match, higher is better; `None` when a letter is missing.
/// Consecutive letters and letters that start a word score most, long gaps cost a little.
pub fn fuzzy_score(query: &str, text: &str) -> Option<i32> {
    let text: Vec<char> = text.to_lowercase().chars().collect();
    let starts_word = |i: usize| i == 0 || !text[i - 1].is_alphanumeric();
    // `best[i]` is the top score with the latest query letter placed on text[i].
    let mut best: Option<Vec<Option<i32>>> = None;
    for q in query.to_lowercase().chars().filter(|c| !c.is_whitespace()) {
        let next = (0..text.len())
            .map(|i| {
                if text[i] != q {
                    return None;
                }
                let here = if starts_word(i) { 5 } else { 1 };
                match &best {
                    None => Some(here),
                    Some(prev) => (0..i)
                        .filter_map(|k| {
                            let gap = i - k - 1;
                            let step = if gap == 0 { here.max(6) } else { here };
                            Some(prev[k]? + step - gap.min(4) as i32 / 2)
                        })
                        .max(),
                }
            })
            .collect();
        best = Some(next);
    }
    let score = match best {
        None => 0,
        Some(b) => b.into_iter().flatten().max()?,
    };
    // Between equal matches, prefer the shorter label.
    Some(score * 8 - text.len() as i32 / 8)
}

#[derive(Default)]
struct Palette {
    open: bool,
    query: String,
    index: usize,
    focus: bool,
}

pub struct TrillApp {
    pub ctrl: Arc<Controller>,
    /// Live settings, edited directly by the views.
    pub s: AppSettings,
    saved: AppSettings,
    save_at: Option<f64>,
    pub view: View,
    emblem: Option<egui::TextureHandle>,
    palette: Palette,
    /// Session waiting for a second click before `colab stop`.
    pub confirm_stop: Option<String>,
    pub chat_input: String,
    pub chat_options: bool,
    pub focus_composer: bool,
    pub logs: LogView,
    pub range: usize,
    pub hover_t: Option<f64>,
    pub connect_tab: usize,
    pub hub: HubUiState,
    /// Free vertical span of the sidebar, measured while drawing it.
    toast_top: f32,
    toast_bottom: f32,
    #[cfg(any(test, feature = "devtools"))]
    pub shot: Option<crate::demo::Shot>,
}

impl TrillApp {
    pub fn new(
        ctx: &egui::Context,
        ctrl: Arc<Controller>,
        settings: AppSettings,
        emblem: Option<(Vec<u8>, [usize; 2])>,
    ) -> Self {
        apply(ctx);
        ctx.set_zoom_factor(settings.zoom);
        let emblem = emblem.map(|(rgba, size)| {
            ctx.load_texture(
                "emblem",
                egui::ColorImage::from_rgba_unmultiplied(size, &rgba),
                egui::TextureOptions::LINEAR,
            )
        });
        Self {
            ctrl,
            view: View::from_id(&settings.view),
            saved: settings.clone(),
            s: settings,
            save_at: None,
            emblem,
            palette: Palette::default(),
            confirm_stop: None,
            chat_input: String::new(),
            chat_options: true,
            focus_composer: true,
            logs: LogView::default(),
            range: 1,
            hover_t: None,
            connect_tab: 0,
            hub: HubUiState::default(),
            toast_top: 0.0,
            toast_bottom: 0.0,
            #[cfg(any(test, feature = "devtools"))]
            shot: None,
        }
    }

    #[cfg(any(test, feature = "devtools"))]
    pub fn open_palette_for_capture(&mut self) {
        self.palette.open = true;
        self.palette.query = "serve".into();
    }

    pub fn go(&mut self, view: View) {
        self.view = view;
        self.s.view = view.id();
        self.focus_composer = view == View::Playground;
        self.confirm_stop = None;
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.s.serve_port)
    }

    pub fn copy(&self, ctx: &egui::Context, text: String, what: &str) {
        ctx.copy_text(text);
        self.ctrl.toast(LogLevel::Ok, format!("{what} copied"));
    }

    // ------------------------------------------------------------------
    // Commands
    // ------------------------------------------------------------------

    pub fn commands(&self, snap: &SharedState) -> Vec<Command> {
        let named = snap.active_session().is_some_and(|s| !s.orphan);
        let serving = snap.serve.phase.is_active();
        let when = |ok: bool, why: &'static str| if ok { None } else { Some(why) };
        let hunt_free = when(!snap.hunt_running, "A hunt is running");
        let can_serve = if !named {
            Some("Needs a session")
        } else {
            when(!serving && !snap.live, "Already serving")
        };
        let live = when(snap.live, "No engine is live");
        let mut out = Vec::new();
        let mut add = |label: String, hint: &str, action, blocked| {
            out.push(Command {
                label,
                hint: hint.to_string(),
                action,
                blocked,
            })
        };
        for (i, v) in View::ALL.into_iter().enumerate() {
            add(
                format!("Go to {}", v.label()),
                &format!("Ctrl {}", i + 1),
                Action::Go(v),
                None,
            );
        }
        for a in ACCELERATORS {
            add(format!("Hunt {}", a.label), a.memory, Action::HuntOne(a.key), hunt_free);
        }
        add("Race every accelerator".into(), "First grant wins", Action::HuntAll, hunt_free);
        add(
            "Stop the hunt".into(),
            "",
            Action::StopHunt,
            when(snap.hunt_running, "No hunt is running"),
        );
        for m in snap.catalog.iter() {
            add(
                format!("Deploy and serve {}", m.label),
                &m.detail,
                Action::Serve(m.id.clone()),
                can_serve,
            );
        }
        add(
            "Relaunch without deploying".into(),
            "Skips the install",
            Action::Relaunch,
            can_serve,
        );
        add(
            "Stop serving".into(),
            "Keeps the session",
            Action::StopServe,
            when(serving, "Not serving"),
        );
        let paused = snap.metrics.as_ref().is_some_and(|m| m.paused);
        if paused {
            add("Resume the engine".into(), "", Action::Engine(EngineOp::Wake), live);
        } else {
            add("Pause the engine".into(), "", Action::Engine(EngineOp::Pause), live);
        }
        add("Clear the prefix cache".into(), "", Action::Engine(EngineOp::ClearCache), live);
        add("Open the web dashboard".into(), "In your browser", Action::Dashboard, live);
        add("Copy the API address".into(), "", Action::CopyUrl, None);
        add(
            "Refresh balance and sessions".into(),
            "F5",
            Action::Refresh,
            when(!snap.refreshing, "Already refreshing"),
        );
        add(
            "Stop the Colab session".into(),
            "Ends billing",
            Action::StopSession,
            when(named, "No session to stop"),
        );
        add("Start a new chat".into(), "", Action::NewChat, None);
        add("Clear the activity log".into(), "", Action::ClearLog, None);
        out
    }

    pub fn run(&mut self, ctx: &egui::Context, action: Action, snap: &SharedState) {
        match action {
            Action::Go(v) => self.go(v),
            Action::HuntOne(key) => {
                self.s.race = false;
                self.s.targets = vec![key.into()];
                self.go(View::Hunt);
                self.start_hunt(false);
            }
            Action::HuntAll => {
                self.s.race = true;
                self.s.targets = ACCELERATORS.iter().map(|a| a.key.into()).collect();
                self.go(View::Hunt);
                self.start_hunt(false);
            }
            Action::StopHunt => self.ctrl.stop_hunt(),
            Action::Refresh => self.ctrl.refresh(),
            Action::Serve(id) => {
                self.s.preset = id;
                self.start_serve(snap, false);
            }
            Action::Relaunch => self.start_serve(snap, true),
            Action::StopServe => self.ctrl.stop_serve(),
            Action::Engine(op) => self.ctrl.engine_op(op),
            Action::Dashboard => open_browser(&format!("{}/dashboard", self.base_url())),
            Action::CopyUrl => self.copy(ctx, format!("{}/v1", self.base_url()), "API address"),
            Action::StopSession => {
                self.go(View::Serve);
                self.confirm_stop = snap.active_session().map(|s| s.name.clone());
            }
            Action::NewChat => {
                self.ctrl.chat.clear();
                self.go(View::Playground);
            }
            Action::ClearLog => self.ctrl.clear_logs(),
        }
    }

    pub fn start_hunt(&mut self, force: bool) {
        self.ctrl.sync_settings(&self.s);
        self.ctrl
            .start_hunt(self.s.targets.clone(), self.s.race, force);
    }

    pub fn start_serve(&mut self, snap: &SharedState, skip_deploy: bool) {
        if let Some(sess) = snap.active_session().filter(|s| !s.orphan) {
            self.ctrl.sync_settings(&self.s);
            self.ctrl
                .start_serve(sess.name.clone(), self.s.preset.clone(), skip_deploy);
            self.go(View::Serve);
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context, snap: &SharedState) {
        const DIGITS: [Key; 7] = [
            Key::Num1,
            Key::Num2,
            Key::Num3,
            Key::Num4,
            Key::Num5,
            Key::Num6,
            Key::Num7,
        ];
        for (key, view) in DIGITS.into_iter().zip(View::ALL) {
            if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, key)) {
                self.go(view);
                self.palette.open = false;
            }
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::K)) {
            self.palette = Palette {
                open: !self.palette.open,
                focus: true,
                ..Palette::default()
            };
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::F5)) && !snap.refreshing {
            self.ctrl.refresh();
        }
        if self.palette.open && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
            self.palette.open = false;
        }
        // Ctrl +/- zoom is built into egui; remember where it ends up.
        self.s.zoom = ctx.zoom_factor().clamp(0.8, 1.6);
    }

    // ------------------------------------------------------------------
    // Sidebar
    // ------------------------------------------------------------------

    fn sidebar(&mut self, ui: &mut Ui, snap: &SharedState) {
        ui.spacing_mut().item_spacing.y = 2.0;
        let brand = row(ui, 32.0);
        if let Some(tex) = &self.emblem {
            let r = Rect::from_min_size(brand.min + Vec2::new(4.0, 3.0), Vec2::splat(26.0));
            egui::Image::new((tex.id(), r.size()))
                .corner_radius(RADIUS_SM)
                .paint_at(ui, r);
        }
        text(
            ui,
            brand.left_center() + Vec2::new(40.0, 0.0),
            Align2::LEFT_CENTER,
            "TrillEngine",
            semibold(15.0),
            TEXT,
        );
        ui.add_space(12.0);

        let (r, resp) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 32.0), Sense::click());
        resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Search commands")
        });
        ui.painter().rect(
            r,
            RADIUS,
            WELL,
            stroke(1.0, if resp.hovered() { EDGE } else { HAIRLINE }),
            StrokeKind::Inside,
        );
        paint_icon(ui, r.left_center() + Vec2::new(16.0, 0.0), Icon::Search, 12.0, TEXT_3);
        text(
            ui,
            r.left_center() + Vec2::new(31.0, -0.5),
            Align2::LEFT_CENTER,
            "Commands",
            body(13.0),
            TEXT_3,
        );
        text(
            ui,
            r.right_center() - Vec2::new(10.0, 0.5),
            Align2::RIGHT_CENTER,
            "Ctrl K",
            body(12.0),
            TEXT_3,
        );
        focus_ring(ui, r, &resp);
        if resp.clicked() {
            self.palette = Palette {
                open: true,
                focus: true,
                ..Palette::default()
            };
        }
        ui.add_space(12.0);

        let now = now_unix();
        for v in View::ALL {
            if v == View::Settings {
                break;
            }
            let badge = match v {
                View::Hunt if snap.hunt_running => Some((
                    match (snap.hunt.phase(), snap.hunt.remaining_wait_secs(now)) {
                        (HuntPhase::Waiting, Some(s)) if s > 0 => format!("{s}s"),
                        (HuntPhase::Verifying, _) => "Granted".into(),
                        _ => "Asking".into(),
                    },
                    ICE,
                )),
                View::Serve if snap.live => Some(("Live".into(), GOOD)),
                View::Serve if snap.serve.phase.is_active() => Some(("Starting".into(), ICE)),
                View::Serve if snap.serve.error.is_some() => Some(("Failed".into(), BAD)),
                _ => None,
            };
            self.nav_item(ui, v, badge);
        }

        let footer_h = 36.0 + 10.0 + 78.0;
        self.toast_top = ui.cursor().min.y + 8.0;
        ui.add_space((ui.available_height() - footer_h).max(8.0));
        self.toast_bottom = ui.cursor().min.y - 8.0;
        self.nav_item(ui, View::Settings, None);
        ui.add_space(8.0);
        self.balance(ui, snap);
    }

    fn nav_item(&mut self, ui: &mut Ui, v: View, badge: Option<(String, Color32)>) {
        let (r, resp) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 36.0), Sense::click());
        let on = self.view == v;
        resp.widget_info(|| {
            egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, on, v.label())
        });
        let hover = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
        ui.painter()
            .rect_filled(r, RADIUS, if on { RAISED } else { tint(HOVER, hover) });
        let ink = if on { TEXT } else { mix(TEXT_2, TEXT, hover) };
        paint_icon(
            ui,
            r.left_center() + Vec2::new(18.0, 0.0),
            v.icon(),
            15.0,
            if on { ICE } else { ink },
        );
        text(
            ui,
            r.left_center() + Vec2::new(36.0, -0.5),
            Align2::LEFT_CENTER,
            v.label(),
            if on { semibold(13.5) } else { body(13.5) },
            ink,
        );
        if let Some((label, color)) = badge {
            let t = text(
                ui,
                r.right_center() - Vec2::new(10.0, 0.5),
                Align2::RIGHT_CENTER,
                label,
                body(12.0),
                TEXT_2,
            );
            ui.painter()
                .circle_filled(Pos2::new(t.min.x - 9.0, r.center().y), 3.0, color);
        }
        focus_ring(ui, r, &resp);
        if resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
            self.go(v);
        }
    }

    fn balance(&mut self, ui: &mut Ui, snap: &SharedState) {
        let r = row(ui, 78.0);
        paint_card(ui, r);
        let inner = r.shrink2(Vec2::new(12.0, 10.0));
        text(ui, inner.left_top(), Align2::LEFT_TOP, "Compute units", body(12.0), TEXT_3);
        let value = snap
            .usage
            .balance
            .map_or("–".to_string(), |b| compact(b as f32, 1));
        text(
            ui,
            inner.left_top() + Vec2::new(0.0, 15.0),
            Align2::LEFT_TOP,
            value,
            semibold(18.0),
            TEXT,
        );
        let (line, color) = if let (false, Some(e)) = (snap.usage.ok, &snap.usage.error) {
            (e.clone(), WARN)
        } else if let Some(h) = snap.runway_hours() {
            let rate = snap.usage.rate.unwrap_or(0.0);
            (
                format!("{rate:.1}/hr, {} left", human_duration(h * 3600.0)),
                if h < 2.0 { WARN } else { TEXT_2 },
            )
        } else if snap.usage.ok {
            ("Nothing is billing".into(), TEXT_2)
        } else {
            ("Checking".into(), TEXT_3)
        };
        elided(
            ui,
            inner.left_bottom(),
            Align2::LEFT_BOTTOM,
            &line,
            body(12.0),
            color,
            inner.width(),
        );
        let hover = ui.interact(inner, ui.id().with("balance"), Sense::hover());
        if let (false, Some(e)) = (snap.usage.ok, &snap.usage.error) {
            hover.on_hover_text(e);
        }
        let corner = Rect::from_min_size(
            Pos2::new(r.max.x - 34.0, r.min.y + 6.0),
            Vec2::splat(28.0),
        );
        let clicked = inside(ui, corner, |ui| {
            if snap.refreshing {
                ui.add(egui::Spinner::new().size(14.0).color(TEXT_3));
                false
            } else {
                icon_btn(ui, Icon::Refresh, "Refresh balance and sessions (F5)").clicked()
            }
        });
        if clicked {
            self.ctrl.refresh();
        }
    }

    // ------------------------------------------------------------------
    // Overlays
    // ------------------------------------------------------------------

    fn show_palette(&mut self, ctx: &egui::Context, snap: &SharedState) {
        if !self.palette.open {
            return;
        }
        let q = self.palette.query.trim().to_string();
        let mut hits: Vec<(i32, Command)> = self
            .commands(snap)
            .into_iter()
            .filter_map(|c| Some((fuzzy_score(&q, &c.label)?, c)))
            .collect();
        // Runnable commands first, then best match; the sort is stable for equal scores.
        hits.sort_by_key(|(score, c)| (c.blocked.is_some(), if q.is_empty() { 0 } else { -score }));

        let step = ctx.input_mut(|i| {
            i.consume_key(Modifiers::NONE, Key::ArrowDown) as i32
                - i.consume_key(Modifiers::NONE, Key::ArrowUp) as i32
        });
        if !hits.is_empty() {
            let n = hits.len() as i32;
            self.palette.index = (self.palette.index as i32 + step).rem_euclid(n) as usize;
        }
        let enter = ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        let mut chosen = enter.then_some(self.palette.index);

        let modal = egui::Modal::new("palette".into())
            .area(
                egui::Modal::default_area("palette".into())
                    .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 96.0)),
            )
            .backdrop_color(Color32::from_black_alpha(140))
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(stroke(1.0, EDGE))
                    .corner_radius(RADIUS)
                    .inner_margin(8),
            )
            .show(ctx, |ui| {
                ui.set_width(540.0);
                let edit = field(
                    ui,
                    egui::TextEdit::singleline(&mut self.palette.query)
                        .hint_text(hint("Type a command"))
                        .font(body(15.0)),
                    f32::INFINITY,
                );
                if std::mem::take(&mut self.palette.focus) {
                    edit.request_focus();
                }
                if edit.changed() {
                    self.palette.index = 0;
                }
                ui.add_space(4.0);
                egui::ScrollArea::vertical().max_height(372.0).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    if hits.is_empty() {
                        let r = row(ui, 60.0);
                        text(
                            ui,
                            r.center(),
                            Align2::CENTER_CENTER,
                            "No command matches that",
                            body(13.5),
                            TEXT_3,
                        );
                    }
                    for (i, (_, c)) in hits.iter().enumerate() {
                        let (r, resp) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width(), 34.0),
                            Sense::click(),
                        );
                        resp.widget_info(|| {
                            egui::WidgetInfo::labeled(
                                egui::WidgetType::Button,
                                c.blocked.is_none(),
                                &c.label,
                            )
                        });
                        if resp.hovered() && ui.input(|i| i.pointer.is_moving()) {
                            self.palette.index = i;
                        }
                        if i == self.palette.index {
                            ui.painter().rect_filled(r, RADIUS_SM, RAISED_HOVER);
                            if step != 0 {
                                ui.scroll_to_rect(r, None);
                            }
                        }
                        text(
                            ui,
                            r.left_center() + Vec2::new(12.0, 0.0),
                            Align2::LEFT_CENTER,
                            &c.label,
                            body(13.5),
                            if c.blocked.is_some() { TEXT_3 } else { TEXT },
                        );
                        text(
                            ui,
                            r.right_center() - Vec2::new(12.0, 0.0),
                            Align2::RIGHT_CENTER,
                            c.blocked.unwrap_or(&c.hint),
                            body(12.5),
                            TEXT_3,
                        );
                        if resp.clicked() {
                            chosen = Some(i);
                        }
                    }
                });
            });
        if let Some((_, cmd)) = chosen.and_then(|i| hits.into_iter().nth(i)) {
            match cmd.blocked {
                None => {
                    self.palette.open = false;
                    self.run(ctx, cmd.action, snap);
                }
                Some(why) => self.ctrl.toast(LogLevel::Warn, format!("{}: {why}", cmd.label)),
            }
        } else if modal.backdrop_response.clicked() {
            self.palette.open = false;
        }
    }

    /// Notices stack in the sidebar's free space, where they cannot cover a control.
    fn show_toasts(&self, ctx: &egui::Context, snap: &SharedState, now: f64) {
        let mut bottom = self.toast_bottom;
        let mut dismissed = None;
        for t in snap.toasts.iter().rev().filter(|t| t.until > now) {
            let (icon, color) = level_mark(t.level);
            let width = SIDEBAR_W - 24.0;
            let galley = ctx.fonts(|f| {
                let mut job = egui::text::LayoutJob::simple(
                    t.text.clone(),
                    body(13.0),
                    TEXT,
                    width - 46.0,
                );
                job.wrap.max_rows = 6;
                f.layout_job(job)
            });
            let height = galley.size().y + 18.0;
            let top = bottom - height;
            if top < self.toast_top {
                break;
            }
            let resp = egui::Area::new(egui::Id::new(("toast", t.id)))
                .order(egui::Order::Foreground)
                .fixed_pos(Pos2::new(12.0, top))
                .show(ctx, |ui| {
                    let (r, resp) =
                        ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
                    ui.painter().rect(
                        r,
                        RADIUS,
                        mix(SIDEBAR, color, if resp.hovered() { 0.18 } else { 0.10 }),
                        stroke(1.0, tint(color, 0.35)),
                        StrokeKind::Inside,
                    );
                    paint_icon(ui, r.min + Vec2::new(17.0, 18.0), icon, 12.0, color);
                    ui.painter()
                        .galley(r.min + Vec2::new(32.0, 9.0), galley, TEXT);
                    resp
                })
                .inner;
            if resp.on_hover_text("Click to dismiss").clicked() {
                dismissed = Some(t.id);
            }
            bottom = top - 8.0;
        }
        if dismissed.is_some() || snap.toasts.iter().any(|t| t.until <= now) {
            self.ctrl.with(|st| {
                st.toasts
                    .retain(|t| t.until > now && Some(t.id) != dismissed)
            });
        }
    }

    // ------------------------------------------------------------------
    // Housekeeping
    // ------------------------------------------------------------------

    /// Hand changes to background work at once; write the file once edits settle.
    fn persist(&mut self, now: f64) {
        if self.s != self.saved {
            self.ctrl.sync_settings(&self.s);
            let due = *self.save_at.get_or_insert(now + 1.0);
            if now >= due {
                self.save_now();
            }
        }
    }

    fn save_now(&mut self) {
        self.save_at = None;
        self.saved = self.s.clone();
        if !self.ctrl.offline {
            if let Err(e) = self.ctrl.store.save_settings(&self.s) {
                self.ctrl
                    .toast(LogLevel::Error, format!("Could not save settings: {e}"));
            }
        }
    }

    /// Only animate when someone is looking, so an overnight hunt costs next to nothing.
    fn schedule_repaint(&self, ctx: &egui::Context, snap: &SharedState) {
        let (focused, minimized) =
            ctx.input(|i| (i.focused, i.viewport().minimized == Some(true)));
        let animating = focused
            && !self.s.reduce_motion
            && self.view == View::Hunt
            && snap.hunt_running
            && matches!(snap.hunt.phase(), HuntPhase::Requesting | HuntPhase::Verifying);
        let ticking = snap.hunt_running || snap.serve.phase.is_active() || !snap.toasts.is_empty();
        ctx.request_repaint_after(if minimized {
            Duration::from_secs(5)
        } else if animating {
            Duration::from_millis(33)
        } else if ticking || self.save_at.is_some() {
            Duration::from_millis(250)
        } else {
            Duration::from_secs(1)
        });
    }
}

pub fn level_mark(level: LogLevel) -> (Icon, Color32) {
    match level {
        LogLevel::Ok => (Icon::Check, GOOD),
        LogLevel::Info | LogLevel::Muted => (Icon::Activity, ICE),
        LogLevel::Warn => (Icon::Warning, WARN),
        LogLevel::Error => (Icon::Cross, BAD),
    }
}

/// Page title with controls on the right.
pub fn page_head(ui: &mut Ui, title: &str, right: impl FnOnce(&mut Ui)) {
    let r = row(ui, 36.0);
    text(ui, r.left_center(), Align2::LEFT_CENTER, title, semibold(22.0), TEXT);
    inside_with(ui, r, Layout::right_to_left(Align::Center), right);
    ui.add_space(8.0);
}

/// Model picker shared by Hunt and Serve.
pub fn preset_combo(ui: &mut Ui, preset: &mut String, catalog: &[HubModel], width: f32) {
    let selected_label = resolve_model(catalog, preset).label;
    egui::ComboBox::from_id_salt("preset")
        .width(width)
        .selected_text(selected_label)
        .show_ui(ui, |ui| {
            for m in catalog {
                ui.selectable_value(preset, m.id.clone(), &m.label);
            }
        });
}

impl TrillApp {
    /// Draw one frame. Separate from `eframe` so tests can drive it without a window.
    pub fn frame(&mut self, ctx: &egui::Context) {
        let snap = self.ctrl.snapshot();
        let now = now_unix();
        self.shortcuts(ctx, &snap);
        if let Some(size) = ctx.input(|i| {
            let v = i.viewport();
            (v.maximized != Some(true) && v.minimized != Some(true))
                .then_some(v.inner_rect)
                .flatten()
                .map(|r| r.size())
        }) {
            // Stored in physical-independent points at zoom 1, which is what the builder expects.
            self.s.window = [size.x * ctx.zoom_factor(), size.y * ctx.zoom_factor()];
        }

        egui::SidePanel::left("nav")
            .exact_width(SIDEBAR_W)
            .resizable(false)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(SIDEBAR)
                    .inner_margin(egui::Margin::symmetric(12, 14)),
            )
            .show(ctx, |ui| self.sidebar(ui, &snap));

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(CANVAS)
                    .inner_margin(egui::Margin::symmetric(24, 18)),
            )
            .show(ctx, |ui| match self.view {
                View::Hunt => self.hunt_view(ui, &snap, now),
                View::Hub => self.hub_view(ui, &snap),
                View::Serve => self.serve_view(ui, &snap, now),
                View::Playground => self.playground_view(ui, &snap),
                View::Telemetry => self.telemetry_view(ui, &snap, now),
                View::Activity => self.activity_view(ui, &snap),
                View::Settings => self.settings_view(ui),
            });

        self.show_palette(ctx, &snap);
        self.show_toasts(ctx, &snap, now);
        self.persist(now);
        self.schedule_repaint(ctx, &snap);
        #[cfg(any(test, feature = "devtools"))]
        crate::demo::capture(self, ctx);
    }
}

impl eframe::App for TrillApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.frame(ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if self.s != self.saved {
            self.save_now();
        }
        self.ctrl.shutdown();
    }
}
