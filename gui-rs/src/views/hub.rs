//! Model Hub: browse curated TrillEngine (TPU/GPU), llama.cpp (GGUF CUDA), and vLLM (GPU)
//! models, or search Hugging Face live with real-time per-quant hardware compatibility.

use crate::app::{page_head, TrillApp, View};
use crate::catalog::{
    assess_fit, format_ctx, hardware_profile, FitAssessment, FitStatus, GgufVariant, HfSearchItem,
    HubModel, ModelBackend, HARDWARE_PROFILES,
};
use crate::controller::{HfInspectState, HfSearchState, SharedState};
use crate::parsers::LogLevel;
use crate::theme::*;
use crate::widgets::*;
use egui::{Align, Align2, Color32, Key, Layout, Pos2, Rect, Sense, StrokeKind, Ui, Vec2};
use std::collections::HashMap;

pub struct HubUiState {
    /// `0` = My Hub (built-in + saved), `1` = Live Hugging Face search.
    pub tab: usize,
    /// Empty = follow active session; `"all"` = show all without hardware filter; else hw_key.
    pub hw_filter: String,
    /// `0` = All, `1` = Trill JAX, `2` = llama.cpp, `3` = vLLM GPU.
    pub backend_filter: usize,
    pub fits_only: bool,
    pub search: String,
    // Live Hugging Face state
    pub hf_query: String,
    /// `0` = All, `1` = GGUF, `2` = Safetensors.
    pub hf_mode: usize,
    /// `0` = Downloads, `1` = Trending, `2` = Likes.
    pub hf_sort: usize,
    pub hf_bootstrapped: bool,
    /// Selected GGUF variant index per live HF repo ID.
    pub hf_variant_pick: HashMap<String, usize>,
    // Inline "paste any release link to try" bar
    pub try_url: String,
    pub try_variant: usize,
    pub try_auto_key: String,
    // Add-by-repo modal state
    pub add_open: bool,
    pub add_repo: String,
    pub add_label: String,
    pub add_quant: String,
    pub add_vram: String,
    pub add_ctx: String,
    pub add_vllm_args: String,
    /// `0` = llama.cpp, `1` = vLLM GPU, `2` = Trill JAX.
    pub add_backend: usize,
    pub last_populated_repo: String,
}

impl Default for HubUiState {
    fn default() -> Self {
        Self {
            tab: 0,
            hw_filter: String::new(),
            backend_filter: 0,
            fits_only: false,
            search: String::new(),
            hf_query: String::new(),
            hf_mode: 0,
            hf_sort: 0,
            hf_bootstrapped: false,
            hf_variant_pick: HashMap::new(),
            try_url: String::new(),
            try_variant: 0,
            try_auto_key: String::new(),
            add_open: false,
            add_repo: String::new(),
            add_label: String::new(),
            add_quant: "BF16".into(),
            add_vram: "16.0".into(),
            add_ctx: "32768".into(),
            add_vllm_args: String::new(),
            add_backend: 0,
            last_populated_repo: String::new(),
        }
    }
}

impl HubUiState {
    fn open_add_modal(&mut self) {
        self.add_open = true;
        self.add_repo.clear();
        self.add_label.clear();
        self.add_quant = "Q6_K_XL".into();
        self.add_vram = "25.4".into();
        self.add_ctx = "131072".into();
        self.add_vllm_args.clear();
        self.add_backend = 0;
        self.last_populated_repo.clear();
    }

    fn populate_from(&mut self, m: &HubModel) {
        self.add_repo = m.model.clone();
        self.add_label = m.label.clone();
        self.add_quant = m.quant.clone();
        self.add_vram = format!("{:.1}", m.hbm_gib);
        self.add_ctx = m.max_model_len.to_string();
        self.add_vllm_args = m.vllm_args.join(" ");
        self.add_backend = match m.primary_backend() {
            ModelBackend::LlamaCpp => 0,
            ModelBackend::Vllm => 1,
            ModelBackend::Trill => 2,
        };
        self.last_populated_repo = m.model.clone();
    }

    fn hf_mode_str(&self) -> &'static str {
        match self.hf_mode {
            1 => "gguf",
            2 => "safetensors",
            _ => "all",
        }
    }

    fn hf_sort_str(&self) -> &'static str {
        match self.hf_sort {
            1 => "trending",
            2 => "likes",
            _ => "downloads",
        }
    }
}

impl TrillApp {
    fn trigger_hf_search(&mut self) {
        self.hub.hf_bootstrapped = true;
        self.ctrl.search_hf(
            self.hub.hf_query.clone(),
            self.hub.hf_mode_str().into(),
            self.hub.hf_sort_str().into(),
        );
    }

    pub fn hub_view(&mut self, ui: &mut Ui, snap: &SharedState) {
        let active_sess = snap.active_session().cloned();
        let active_hw = active_sess
            .as_ref()
            .map(|s| s.hw_key.as_str())
            .unwrap_or("");
        let target_hw: String = match self.hub.hw_filter.as_str() {
            "" => active_hw.to_string(),
            "all" => String::new(),
            other => other.to_string(),
        };

        page_head(ui, "Model Hub", |ui| {
            if Btn::new("Custom Model", Kind::Secondary)
                .icon(Icon::Plus)
                .show(ui)
                .clicked()
            {
                self.ctrl.clear_hf_inspect();
                self.hub.open_add_modal();
            }
            if let Some(i) = segmented(ui, &["My Hub", "Live Hugging Face"], self.hub.tab, true) {
                self.hub.tab = i;
                if i == 1 && !self.hub.hf_bootstrapped && !self.ctrl.offline {
                    self.trigger_hf_search();
                }
            }
            if let Some(sess) = &active_sess {
                let hw_text = format!("Active: {} · {}", sess.hw_label, sess.hw_memory);
                let pill_w = text_width(ui, &hw_text, body(12.5)) + 28.0;
                let (r, _) = ui.allocate_exact_size(Vec2::new(pill_w, 30.0), Sense::hover());
                ui.painter().rect(
                    r,
                    RADIUS,
                    PANEL,
                    stroke(1.0, HAIRLINE),
                    StrokeKind::Inside,
                );
                dot(
                    ui,
                    r.left_center() + Vec2::new(13.0, 0.0),
                    if sess.orphan { WARN } else { GOOD },
                );
                text(
                    ui,
                    r.left_center() + Vec2::new(24.0, -0.5),
                    Align2::LEFT_CENTER,
                    hw_text,
                    body(12.5),
                    TEXT_2,
                );
            }
        });

        let named_session = active_sess.as_ref().filter(|s| !s.orphan);
        let serving_busy = snap.serve.phase.is_active() || snap.live;

        // Quick "Paste any release link to try" bar + inline preview card
        self.hub_try_link_strip(
            ui,
            snap,
            &target_hw,
            named_session.map(|s| s.hw_key.as_str()),
            serving_busy,
        );
        ui.add_space(10.0);

        let bar_h = if self.hub.tab == 1 { 136.0 } else { 102.0 };
        let bar_r = row(ui, bar_h);
        card(ui, bar_r, |ui| {
            ui.spacing_mut().item_spacing.y = 9.0;
            // Row 1: hardware target chips (shared between My Hub & Live HF)
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let active_label = match active_sess.as_ref().and_then(|s| hardware_profile(&s.hw_key)) {
                    Some(hw) => format!("Active ({})", hw.short),
                    None => "Active".into(),
                };
                if chip(ui, &active_label, None, self.hub.hw_filter.is_empty()).clicked() {
                    self.hub.hw_filter.clear();
                }
                if chip(ui, "All hardware", None, self.hub.hw_filter == "all").clicked() {
                    self.hub.hw_filter = "all".into();
                }
                for hw in HARDWARE_PROFILES {
                    if chip(ui, hw.short, None, self.hub.hw_filter == hw.key).clicked() {
                        self.hub.hw_filter = hw.key.to_string();
                    }
                }
            });

            if self.hub.tab == 0 {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    field(
                        ui,
                        egui::TextEdit::singleline(&mut self.hub.search)
                            .hint_text(hint("Search models, repos, tags...")),
                        230.0,
                    );
                    if let Some(i) = segmented(
                        ui,
                        &["All", "Trill JAX", "llama.cpp", "vLLM GPU"],
                        self.hub.backend_filter,
                        true,
                    ) {
                        self.hub.backend_filter = i;
                    }
                    switch(ui, &mut self.hub.fits_only, "Fits hardware");
                });
            } else {
                // Live Hugging Face search controls
                let loading = matches!(snap.hf_search, HfSearchState::Loading(_));
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let edit = field(
                        ui,
                        egui::TextEdit::singleline(&mut self.hub.hf_query)
                            .hint_text(hint("Search Hugging Face live (e.g. Muse-Glimmer-1.5, Qwen3, GGUF)...")),
                        310.0,
                    );
                    let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if Btn::new(if loading { "Searching" } else { "Search HF" }, Kind::Primary)
                        .icon(Icon::Search)
                        .enabled(!loading)
                        .show(ui)
                        .clicked()
                        || (enter && !loading)
                    {
                        self.trigger_hf_search();
                    }
                    if let Some(i) = segmented(ui, &["All", "GGUF", "Safetensors"], self.hub.hf_mode, !loading) {
                        self.hub.hf_mode = i;
                        self.trigger_hf_search();
                    }
                    if let Some(i) = segmented(ui, &["Downloads", "Trending", "Likes"], self.hub.hf_sort, !loading) {
                        self.hub.hf_sort = i;
                        self.trigger_hf_search();
                    }
                    switch(ui, &mut self.hub.fits_only, "Fits");
                });

                // Quick discovery presets
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let quick: &[(&str, &str, usize, usize)] = &[
                        ("Trending", "", 0, 1),
                        ("Muse Glimmer 1.5", "Muse-Glimmer-1.5", 1, 0),
                        ("Qwen3", "Qwen3", 0, 0),
                        ("DeepSeek", "DeepSeek", 0, 0),
                        ("Mistral / Devstral", "Devstral", 0, 0),
                        ("Gemma 3", "gemma-3", 0, 0),
                        ("Top GGUF", "", 1, 0),
                    ];
                    for &(label, q, mode, sort) in quick {
                        let active_q = self.hub.hf_query.eq_ignore_ascii_case(q)
                            && self.hub.hf_mode == mode
                            && self.hub.hf_sort == sort;
                        if chip(ui, label, None, active_q).clicked() && !loading {
                            self.hub.hf_query = q.to_string();
                            self.hub.hf_mode = mode;
                            self.hub.hf_sort = sort;
                            self.trigger_hf_search();
                        }
                    }
                });
            }
        });

        ui.add_space(10.0);

        if self.hub.tab == 0 {
            self.hub_local_grid(
                ui,
                snap,
                &target_hw,
                named_session.map(|s| s.hw_key.as_str()),
                serving_busy,
            );
        } else {
            self.hub_live_hf_grid(
                ui,
                snap,
                &target_hw,
                named_session.map(|s| s.hw_key.as_str()),
                serving_busy,
            );
        }

        self.show_add_hf_modal(ui.ctx(), snap, &target_hw);
    }

    fn hub_try_link_strip(
        &mut self,
        ui: &mut Ui,
        snap: &SharedState,
        target_hw: &str,
        active_named_hw: Option<&str>,
        serving_busy: bool,
    ) {
        let inspecting = matches!(snap.hf_inspect, HfInspectState::Loading(_));
        let strip_r = row(ui, 56.0);
        ui.painter().rect(
            strip_r,
            RADIUS,
            PANEL,
            stroke(1.0, if self.hub.try_url.trim().is_empty() { HAIRLINE } else { tint(ICE, 0.45) }),
            StrokeKind::Inside,
        );
        inside(ui, strip_r.shrink2(Vec2::new(14.0, 10.0)), |ui| {
            let full_w = ui.available_width();
            let btn_w = 112.0;
            let edit_w = (full_w - btn_w - 30.0).max(160.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                paint_icon(
                    ui,
                    ui.cursor().min + Vec2::new(8.0, 17.0),
                    Icon::Link,
                    14.0,
                    ICE,
                );
                ui.add_space(16.0);
                let edit = field(
                    ui,
                    egui::TextEdit::singleline(&mut self.hub.try_url).hint_text(hint(
                        "Paste any Hugging Face release or .gguf file link to try it (e.g. https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)",
                    )),
                    edit_w,
                );
                let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                let has_text = !self.hub.try_url.trim().is_empty();
                let go = Btn::new(if inspecting { "Checking" } else { "Try link" }, Kind::Primary)
                    .icon(Icon::Play)
                    .width(btn_w)
                    .enabled(!inspecting && has_text)
                    .show(ui);
                if (go.clicked() || (enter && has_text)) && !inspecting {
                    self.hub.try_auto_key.clear();
                    self.ctrl.inspect_hf_repo(self.hub.try_url.clone());
                }
            });
        });

        // Show live status or ready-to-launch inline card when not inside the modal
        if self.hub.add_open {
            return;
        }
        match &snap.hf_inspect {
            HfInspectState::Idle => {}
            HfInspectState::Loading(what) => {
                ui.add_space(8.0);
                let r = row(ui, 42.0);
                card(ui, r, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(egui::Spinner::new().size(14.0).color(ICE));
                        para(ui, format!("Inspecting release {what}…"), 13.0, TEXT_2);
                    });
                });
            }
            HfInspectState::Error(err) => {
                ui.add_space(8.0);
                banner(ui, Icon::Warning, WARN, &format!("Could not inspect link: {err}"), |ui| {
                    if Btn::new("Dismiss", Kind::Ghost).height(28.0).show(ui).clicked() {
                        self.ctrl.clear_hf_inspect();
                    }
                });
            }
            HfInspectState::Ready(item) => {
                let auto_key = format!("{}@{}", item.model, target_hw);
                if self.hub.try_auto_key != auto_key {
                    self.hub.try_variant = item.best_variant_for_hardware(target_hw);
                    self.hub.try_auto_key = auto_key;
                }
                let variant = item.variants.get(self.hub.try_variant).cloned();
                let model = item.to_hub_model(variant.as_ref());
                let fit = assess_fit(&model, target_hw);
                let backend = fit.backend.unwrap_or_else(|| model.primary_backend());

                ui.add_space(8.0);
                let card_h = if item.variants.is_empty() { 114.0 } else { 146.0 };
                let r = row(ui, card_h);
                ui.painter().rect(
                    r,
                    RADIUS,
                    mix(PANEL, ICE, 0.06),
                    stroke(1.0, tint(ICE, 0.55)),
                    StrokeKind::Inside,
                );
                inside(ui, r.shrink2(Vec2::new(14.0, 12.0)), |ui| {
                    ui.spacing_mut().item_spacing.y = 5.0;

                    // Header row
                    let top = row(ui, 22.0);
                    let used_right = inside_with(ui, top, Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if icon_btn(ui, Icon::Cross, "Dismiss").clicked() {
                            self.ctrl.clear_hf_inspect();
                        }
                        draw_pill(ui, backend.badge(), backend_color(backend));
                        draw_pill(ui, &model.quant, TEXT_2);
                        draw_pill(ui, "Ready to try", ICE);
                        top.max.x - ui.available_rect_before_wrap().max.x
                    });
                    elided(
                        ui,
                        top.left_center(),
                        Align2::LEFT_CENTER,
                        &model.label,
                        semibold(14.5),
                        TEXT,
                        (top.width() - used_right - 10.0).max(40.0),
                    );

                    // Repo + fit row
                    let mid = row(ui, 20.0);
                    let (dot_col, note_col) = match fit.status {
                        FitStatus::Ready => (GOOD, GOOD),
                        FitStatus::Tight => (WARN, WARN),
                        FitStatus::TooLarge => (BAD, BAD),
                        FitStatus::Unsupported => (DIM, TEXT_3),
                    };
                    let note_rect = text(
                        ui,
                        mid.right_center(),
                        Align2::RIGHT_CENTER,
                        &fit.note,
                        body(12.5),
                        note_col,
                    );
                    ui.painter().circle_filled(
                        Pos2::new(note_rect.min.x - 8.0, mid.center().y),
                        3.5,
                        dot_col,
                    );
                    let sub = format!(
                        "{}  ·  {:.1} GiB  ·  {} ctx",
                        model.model,
                        model.hbm_gib,
                        model.context_label()
                    );
                    elided(
                        ui,
                        mid.left_center(),
                        Align2::LEFT_CENTER,
                        &sub,
                        mono(11.5),
                        TEXT_2,
                        (note_rect.min.x - mid.min.x - 18.0).max(40.0),
                    );

                    // Optional GGUF quant selector row
                    if !item.variants.is_empty() {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            para(ui, "Quant:", 12.0, TEXT_3);
                            for (idx, v) in item.variants.iter().take(7).enumerate() {
                                let on = idx == self.hub.try_variant;
                                let v_fit = assess_fit(&item.to_hub_model(Some(v)), target_hw);
                                let lbl = format!("{} ({:.0}G)", v.quant, v.hbm_gib);
                                let font = body(11.5);
                                let w = text_width(ui, &lbl, font.clone()) + 14.0;
                                if ui.available_width() < w {
                                    break;
                                }
                                let (cr, resp) = ui.allocate_exact_size(Vec2::new(w, 22.0), Sense::click());
                                let (fill, edge, ink) = if on {
                                    (tint(ICE, 0.18), tint(ICE, 0.65), TEXT)
                                } else if !target_hw.is_empty() && !v_fit.status.runnable() {
                                    (WELL, HAIRLINE, TEXT_3)
                                } else if resp.hovered() {
                                    (HOVER, EDGE, TEXT)
                                } else {
                                    (WELL, HAIRLINE, TEXT_2)
                                };
                                ui.painter().rect(
                                    cr,
                                    RADIUS_SM,
                                    fill,
                                    stroke(1.0, edge),
                                    StrokeKind::Inside,
                                );
                                text(ui, cr.center(), Align2::CENTER_CENTER, lbl, font, ink);
                                if resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                                    self.hub.try_variant = idx;
                                }
                            }
                        });
                    }

                    // Bottom action bar
                    let bot = row(ui, 30.0);
                    inside_with(ui, bot, Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let can_serve_now = active_named_hw.is_some_and(|hw| {
                            !serving_busy && assess_fit(&model, hw).status.runnable()
                        });
                        let try_btn = Btn::new("Try now", Kind::Primary)
                            .icon(Icon::Play)
                            .height(28.0)
                            .enabled(can_serve_now)
                            .show(ui);
                        if try_btn.clicked() {
                            let id = model.id.clone();
                            self.ctrl.add_custom_model(model.clone());
                            self.s.preset = id.clone();
                            if !self.s.pinned_models.iter().any(|p| p == &id) {
                                self.s.pinned_models.push(id);
                            }
                            self.hub.try_url.clear();
                            self.start_serve(snap, false);
                        } else if !can_serve_now {
                            let tip = if serving_busy {
                                "Stop the currently running engine first"
                            } else if active_named_hw.is_none() {
                                "Lock a Colab session in Hunt first"
                            } else {
                                "Pick a smaller quant or switch to a compatible GPU/TPU"
                            };
                            try_btn.on_hover_text(tip);
                        }
                        if Btn::new("Save to Hub", Kind::Secondary)
                            .height(28.0)
                            .show(ui)
                            .clicked()
                        {
                            let id = model.id.clone();
                            self.ctrl.add_custom_model(model.clone());
                            self.s.preset = id.clone();
                            if !self.s.pinned_models.iter().any(|p| p == &id) {
                                self.s.pinned_models.push(id);
                            }
                            self.hub.try_url.clear();
                        }
                        if Btn::new("Edit flags", Kind::Ghost)
                            .height(28.0)
                            .show(ui)
                            .clicked()
                        {
                            self.hub.add_open = true;
                            self.hub.populate_from(&model);
                        }
                    });
                });
            }
        }
    }

    fn hub_local_grid(
        &mut self,
        ui: &mut Ui,
        snap: &SharedState,
        target_hw: &str,
        active_named_hw: Option<&str>,
        serving_busy: bool,
    ) {
        let q = self.hub.search.trim().to_ascii_lowercase();
        let mut items: Vec<(HubModel, FitAssessment)> = snap
            .catalog
            .iter()
            .filter_map(|m| {
                match self.hub.backend_filter {
                    1 if !m.supports(ModelBackend::Trill) => return None,
                    2 if !m.supports(ModelBackend::LlamaCpp) => return None,
                    3 if !m.supports(ModelBackend::Vllm) => return None,
                    _ => {}
                }
                if !q.is_empty() {
                    let hay = format!(
                        "{} {} {} {} {} {}",
                        m.label,
                        m.model,
                        m.family,
                        m.quant,
                        m.detail,
                        m.tags.join(" ")
                    )
                    .to_ascii_lowercase();
                    if !hay.contains(&q) {
                        return None;
                    }
                }
                let fit = assess_fit(m, target_hw);
                if self.hub.fits_only && !target_hw.is_empty() && !fit.status.runnable() {
                    return None;
                }
                Some((m.clone(), fit))
            })
            .collect();

        items.sort_by(|(ma, fa), (mb, fb)| {
            fa.status
                .sort_rank()
                .cmp(&fb.status.sort_rank())
                .then_with(|| {
                    let pa = self.s.pinned_models.iter().any(|id| id == &ma.id);
                    let pb = self.s.pinned_models.iter().any(|id| id == &mb.id);
                    pb.cmp(&pa)
                })
                .then_with(|| ma.label.to_ascii_lowercase().cmp(&mb.label.to_ascii_lowercase()))
        });

        let runnable_cnt = items.iter().filter(|(_, f)| f.status.runnable()).count();
        let summary = if let Some(hw) = hardware_profile(target_hw) {
            format!(
                "Showing {} model{} · {} compatible with {} ({})",
                items.len(),
                if items.len() == 1 { "" } else { "s" },
                runnable_cnt,
                hw.label,
                hw.memory_label
            )
        } else {
            format!(
                "Showing {} model{} across TrillEngine (TPU/GPU), llama.cpp (GGUF CUDA), and vLLM (NVIDIA GPU)",
                items.len(),
                if items.len() == 1 { "" } else { "s" }
            )
        };
        para(ui, summary, 12.5, TEXT_3);
        ui.add_space(6.0);

        egui::ScrollArea::vertical()
            .id_salt("hub_grid")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 12.0;
                if items.is_empty() {
                    let r = row(ui, 220.0);
                    card(ui, r, |ui| {
                        empty_state(
                            ui,
                            Icon::Hub,
                            "No models match your filters",
                            "Turn off 'Fits hardware', switch hardware target, or search Live Hugging Face.",
                        );
                    });
                    return;
                }

                let cols_n = if ui.available_width() >= 820.0 { 2 } else { 1 };
                for pair in items.chunks(cols_n) {
                    let r = row(ui, 152.0);
                    let rects = if cols_n == 2 {
                        split(r, &[1.0, 1.0], 12.0)
                    } else {
                        vec![r]
                    };
                    for ((m, fit), cell) in pair.iter().zip(rects) {
                        self.hub_model_card(ui, cell, m, fit, snap, active_named_hw, serving_busy);
                    }
                }
            });
    }

    fn hub_live_hf_grid(
        &mut self,
        ui: &mut Ui,
        snap: &SharedState,
        target_hw: &str,
        active_named_hw: Option<&str>,
        serving_busy: bool,
    ) {
        match &snap.hf_search {
            HfSearchState::Idle => {
                let r = row(ui, 220.0);
                card(ui, r, |ui| {
                    empty_state(
                        ui,
                        Icon::Search,
                        "Search Hugging Face live",
                        "No API key required for public models. Pick a chip above or type a query to discover models and quants that fit your hardware.",
                    );
                });
            }
            HfSearchState::Loading(msg) => {
                let r = row(ui, 160.0);
                card(ui, r, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(46.0);
                        ui.add(egui::Spinner::new().size(20.0).color(ICE));
                        ui.add_space(10.0);
                        para(ui, msg.clone(), 13.5, TEXT_2);
                    });
                });
            }
            HfSearchState::Error(err) => {
                banner(ui, Icon::Warning, WARN, &format!("Hugging Face search error: {err}"), |ui| {
                    if Btn::new("Retry", Kind::Secondary).height(28.0).show(ui).clicked() {
                        self.trigger_hf_search();
                    }
                });
            }
            HfSearchState::Ready(list) => {
                let mut rows: Vec<(HfSearchItem, Option<GgufVariant>, HubModel, FitAssessment)> = list
                    .iter()
                    .filter_map(|item| {
                        let pick_idx = self.hub.hf_variant_pick.get(&item.repo).copied().unwrap_or(0);
                        let variant = item.variants.get(pick_idx).cloned();
                        let model = item.to_hub_model(variant.as_ref());
                        let fit = assess_fit(&model, target_hw);
                        if self.hub.fits_only && !target_hw.is_empty() && !fit.status.runnable() {
                            return None;
                        }
                        Some((item.clone(), variant, model, fit))
                    })
                    .collect();

                rows.sort_by(|(ia, _, _, fa), (ib, _, _, fb)| {
                    fa.status
                        .sort_rank()
                        .cmp(&fb.status.sort_rank())
                        .then_with(|| ib.downloads.cmp(&ia.downloads))
                });

                let runnable_cnt = rows.iter().filter(|(_, _, _, f)| f.status.runnable()).count();
                let summary = if let Some(hw) = hardware_profile(target_hw) {
                    format!(
                        "Live Hugging Face · {} result{} ({} compatible with {} · no API key needed for public repos)",
                        rows.len(),
                        if rows.len() == 1 { "" } else { "s" },
                        runnable_cnt,
                        hw.label
                    )
                } else {
                    format!(
                        "Live Hugging Face · {} result{} (click any GGUF quant chip to check exact VRAM fit)",
                        rows.len(),
                        if rows.len() == 1 { "" } else { "s" }
                    )
                };
                para(ui, summary, 12.5, TEXT_3);
                ui.add_space(6.0);

                egui::ScrollArea::vertical()
                    .id_salt("hub_live_grid")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 12.0;
                        if rows.is_empty() {
                            let r = row(ui, 200.0);
                            card(ui, r, |ui| {
                                empty_state(
                                    ui,
                                    Icon::Search,
                                    "No live results match your hardware filter",
                                    "Try turning off 'Fits', selecting a different quant chip, or searching another model family.",
                                );
                            });
                            return;
                        }
                        let cols_n = if ui.available_width() >= 820.0 { 2 } else { 1 };
                        for pair in rows.chunks(cols_n) {
                            let has_variants = pair.iter().any(|(it, _, _, _)| !it.variants.is_empty());
                            let r = row(ui, if has_variants { 184.0 } else { 152.0 });
                            let rects = if cols_n == 2 {
                                split(r, &[1.0, 1.0], 12.0)
                            } else {
                                vec![r]
                            };
                            for ((item, _, model, fit), cell) in pair.iter().zip(rects) {
                                self.hub_live_card(
                                    ui,
                                    cell,
                                    item,
                                    model,
                                    fit,
                                    snap,
                                    active_named_hw,
                                    serving_busy,
                                );
                            }
                        }
                    });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hub_live_card(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        item: &HfSearchItem,
        m: &HubModel,
        fit: &FitAssessment,
        snap: &SharedState,
        active_named_hw: Option<&str>,
        serving_busy: bool,
    ) {
        let already_saved = snap.catalog.iter().any(|c| c.model.eq_ignore_ascii_case(&m.model));
        ui.painter()
            .rect(rect, RADIUS, PANEL, stroke(1.0, HAIRLINE), StrokeKind::Inside);

        let inner = rect.shrink2(Vec2::new(14.0, 12.0));
        inside(ui, inner, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;

            // Row 1: Title + backend/quant pills
            let top = row(ui, 22.0);
            let backend = fit.backend.unwrap_or_else(|| m.primary_backend());
            let used_right = inside_with(ui, top, Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                draw_pill(ui, backend.badge(), backend_color(backend));
                draw_pill(ui, &m.quant, TEXT_2);
                top.max.x - ui.available_rect_before_wrap().max.x
            });
            elided(
                ui,
                top.left_center(),
                Align2::LEFT_CENTER,
                &m.label,
                semibold(14.0),
                TEXT,
                (top.width() - used_right - 10.0).max(40.0),
            );

            // Row 2: HF repo ID (mono)
            let repo_r = row(ui, 16.0);
            elided(
                ui,
                repo_r.left_center(),
                Align2::LEFT_CENTER,
                &m.model,
                mono(11.0),
                TEXT_3,
                repo_r.width(),
            );

            // Row 3: Detail
            let det_r = row(ui, 18.0);
            elided(
                ui,
                det_r.left_center(),
                Align2::LEFT_CENTER,
                &item.detail,
                body(12.5),
                TEXT_2,
                det_r.width(),
            );

            // Optional Row 3b: Clickable GGUF quant selector chips!
            if !item.variants.is_empty() {
                let pick = self.hub.hf_variant_pick.get(&item.repo).copied().unwrap_or(0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for (idx, v) in item.variants.iter().take(5).enumerate() {
                        let on = idx == pick;
                        let lbl = format!("{} ({:.0}G)", v.quant, v.hbm_gib);
                        let font = body(11.0);
                        let w = text_width(ui, &lbl, font.clone()) + 12.0;
                        if ui.available_width() < w {
                            break;
                        }
                        let (r, resp) = ui.allocate_exact_size(Vec2::new(w, 22.0), Sense::click());
                        let (fill, edge, ink) = if on {
                            (tint(ICE, 0.16), tint(ICE, 0.55), TEXT)
                        } else if resp.hovered() {
                            (HOVER, EDGE, TEXT)
                        } else {
                            (WELL, HAIRLINE, TEXT_2)
                        };
                        ui.painter()
                            .rect(r, RADIUS_SM, fill, stroke(1.0, edge), StrokeKind::Inside);
                        text(ui, r.center(), Align2::CENTER_CENTER, lbl, font, ink);
                        if resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                            self.hub.hf_variant_pick.insert(item.repo.clone(), idx);
                        }
                    }
                });
            }

            // Row 4: Specs (left) + Fit status (right)
            let fit_r = row(ui, 22.0);
            let (dot_col, note_col) = match fit.status {
                FitStatus::Ready => (GOOD, GOOD),
                FitStatus::Tight => (WARN, WARN),
                FitStatus::TooLarge => (BAD, BAD),
                FitStatus::Unsupported => (DIM, TEXT_3),
            };
            let note_rect = text(
                ui,
                fit_r.right_center(),
                Align2::RIGHT_CENTER,
                &fit.note,
                body(12.0),
                note_col,
            );
            ui.painter().circle_filled(
                Pos2::new(note_rect.min.x - 8.0, fit_r.center().y),
                3.5,
                dot_col,
            );
            let specs = format!("{:.1} GiB · {} ctx", m.hbm_gib, m.context_label());
            elided(
                ui,
                fit_r.left_center(),
                Align2::LEFT_CENTER,
                &specs,
                body(12.0),
                TEXT_2,
                (note_rect.min.x - fit_r.min.x - 18.0).max(40.0),
            );

            ui.add_space(4.0);

            // Row 5: Tags + Save / Serve actions
            let bot = row(ui, 28.0);
            let act_w = inside_with(ui, bot, Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let can_serve_now = active_named_hw.is_some_and(|hw| {
                    !serving_busy && assess_fit(m, hw).status.runnable()
                });
                let serve_btn = Btn::new("Serve", Kind::Primary)
                    .icon(Icon::Play)
                    .height(26.0)
                    .enabled(can_serve_now)
                    .show(ui);
                if serve_btn.clicked() {
                    let id = m.id.clone();
                    if !already_saved {
                        self.ctrl.add_custom_model(m.clone());
                    }
                    self.s.preset = id.clone();
                    if !self.s.pinned_models.iter().any(|p| p == &id) {
                        self.s.pinned_models.push(id);
                    }
                    self.start_serve(snap, false);
                } else if !can_serve_now {
                    let tip = if serving_busy {
                        "An engine is already running"
                    } else if active_named_hw.is_none() {
                        "Lock a Colab session in Hunt first"
                    } else {
                        "Not compatible with active session"
                    };
                    serve_btn.on_hover_text(tip);
                }

                let save_lbl = if already_saved { "Saved" } else { "Save" };
                let save_kind = if already_saved { Kind::Ghost } else { Kind::Secondary };
                if Btn::new(save_lbl, save_kind)
                    .height(26.0)
                    .enabled(!already_saved)
                    .show(ui)
                    .clicked()
                {
                    let id = m.id.clone();
                    self.ctrl.add_custom_model(m.clone());
                    self.s.preset = id.clone();
                    if !self.s.pinned_models.iter().any(|p| p == &id) {
                        self.s.pinned_models.push(id);
                    }
                }
                bot.max.x - ui.available_rect_before_wrap().max.x
            });

            let tag_limit_x = bot.max.x - act_w - 8.0;
            let mut tx = bot.min.x;
            for tag in m.tags.iter().take(3) {
                let tw = text_width(ui, tag, body(11.0)) + 12.0;
                if tx + tw > tag_limit_x {
                    break;
                }
                let tr = Rect::from_min_size(Pos2::new(tx, bot.center().y - 9.0), Vec2::new(tw, 18.0));
                ui.painter().rect(
                    tr,
                    RADIUS_SM,
                    WELL,
                    stroke(1.0, HAIRLINE),
                    StrokeKind::Inside,
                );
                text(ui, tr.center(), Align2::CENTER_CENTER, tag, body(11.0), TEXT_3);
                tx += tw + 5.0;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn hub_model_card(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        m: &HubModel,
        fit: &FitAssessment,
        snap: &SharedState,
        active_named_hw: Option<&str>,
        serving_busy: bool,
    ) {
        let selected = self.s.preset == m.id;
        let pinned = self.s.pinned_models.iter().any(|id| id == &m.id);
        let edge = if selected {
            tint(ICE, 0.65)
        } else if fit.status == FitStatus::Ready {
            HAIRLINE
        } else {
            tint(HAIRLINE, 0.7)
        };
        let fill = if selected {
            mix(PANEL, ICE, 0.06)
        } else {
            PANEL
        };
        ui.painter()
            .rect(rect, RADIUS, fill, stroke(1.0, edge), StrokeKind::Inside);

        let inner = rect.shrink2(Vec2::new(14.0, 12.0));
        inside(ui, inner, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;

            let top = row(ui, 22.0);
            let backend = fit.backend.unwrap_or_else(|| m.primary_backend());
            let used_right = inside_with(ui, top, Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                draw_pill(ui, backend.badge(), backend_color(backend));
                draw_pill(ui, &m.quant, TEXT_2);
                if m.custom {
                    draw_pill(ui, "Custom", WARN);
                }
                top.max.x - ui.available_rect_before_wrap().max.x
            });
            elided(
                ui,
                top.left_center(),
                Align2::LEFT_CENTER,
                &m.label,
                semibold(14.5),
                TEXT,
                (top.width() - used_right - 10.0).max(40.0),
            );

            let repo_r = row(ui, 16.0);
            elided(
                ui,
                repo_r.left_center(),
                Align2::LEFT_CENTER,
                &m.model,
                mono(11.0),
                TEXT_3,
                repo_r.width(),
            );

            let det_r = row(ui, 18.0);
            elided(
                ui,
                det_r.left_center(),
                Align2::LEFT_CENTER,
                &m.detail,
                body(12.5),
                TEXT_2,
                det_r.width(),
            );

            let fit_r = row(ui, 22.0);
            let (dot_col, note_col) = match fit.status {
                FitStatus::Ready => (GOOD, GOOD),
                FitStatus::Tight => (WARN, WARN),
                FitStatus::TooLarge => (BAD, BAD),
                FitStatus::Unsupported => (DIM, TEXT_3),
            };
            let note_rect = text(
                ui,
                fit_r.right_center(),
                Align2::RIGHT_CENTER,
                &fit.note,
                body(12.0),
                note_col,
            );
            ui.painter().circle_filled(
                Pos2::new(note_rect.min.x - 8.0, fit_r.center().y),
                3.5,
                dot_col,
            );
            let specs = format!("{:.1} GiB · {} ctx", m.hbm_gib, m.context_label());
            elided(
                ui,
                fit_r.left_center(),
                Align2::LEFT_CENTER,
                &specs,
                body(12.0),
                TEXT_2,
                (note_rect.min.x - fit_r.min.x - 18.0).max(40.0),
            );

            ui.add_space(4.0);

            let bot = row(ui, 28.0);
            let act_w = inside_with(ui, bot, Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                let can_serve_now = active_named_hw.is_some_and(|hw| {
                    !serving_busy && assess_fit(m, hw).status.runnable()
                });
                let serve_btn = Btn::new("Serve", Kind::Primary)
                    .icon(Icon::Play)
                    .height(26.0)
                    .enabled(can_serve_now)
                    .show(ui);
                if serve_btn.clicked() {
                    self.s.preset = m.id.clone();
                    if !pinned {
                        self.s.pinned_models.push(m.id.clone());
                    }
                    self.start_serve(snap, false);
                } else if !can_serve_now {
                    let tip = if serving_busy {
                        "An engine is already running"
                    } else if let Some(hw) = active_named_hw {
                        match assess_fit(m, hw).status {
                            FitStatus::Unsupported => "Backend not supported on active session",
                            FitStatus::TooLarge => "Exceeds active session VRAM/HBM",
                            _ => "Not runnable right now",
                        }
                    } else {
                        "Lock a Colab session in Hunt first"
                    };
                    serve_btn.on_hover_text(tip);
                }

                let sel_label = if selected { "Selected" } else { "Select" };
                let sel_kind = if selected { Kind::Ghost } else { Kind::Secondary };
                if Btn::new(sel_label, sel_kind)
                    .height(26.0)
                    .enabled(!selected)
                    .show(ui)
                    .clicked()
                {
                    self.s.preset = m.id.clone();
                    if !pinned {
                        self.s.pinned_models.push(m.id.clone());
                    }
                    self.ctrl
                        .toast(LogLevel::Ok, format!("Selected {} for Serve", m.label));
                }

                let pin_tip = if pinned {
                    "Unpin from Serve quick-pick"
                } else {
                    "Pin to Serve quick-pick"
                };
                if Btn::new("", if pinned { Kind::Secondary } else { Kind::Ghost })
                    .icon(Icon::Pin)
                    .height(26.0)
                    .show(ui)
                    .on_hover_text(pin_tip)
                    .clicked()
                {
                    if pinned {
                        if self.s.pinned_models.len() > 1 {
                            self.s.pinned_models.retain(|id| id != &m.id);
                        }
                    } else {
                        self.s.pinned_models.push(m.id.clone());
                    }
                }

                if m.custom
                    && icon_btn(ui, Icon::Trash, "Remove custom model from Hub").clicked()
                {
                    self.ctrl.remove_custom_model(&m.id);
                    self.s.pinned_models.retain(|id| id != &m.id);
                    if self.s.preset == m.id {
                        self.s.preset = "muse".into();
                    }
                }

                bot.max.x - ui.available_rect_before_wrap().max.x
            });

            let tag_limit_x = bot.max.x - act_w - 8.0;
            let mut tx = bot.min.x;
            for tag in m.tags.iter().take(3) {
                let tw = text_width(ui, tag, body(11.0)) + 12.0;
                if tx + tw > tag_limit_x {
                    break;
                }
                let tr = Rect::from_min_size(Pos2::new(tx, bot.center().y - 9.0), Vec2::new(tw, 18.0));
                ui.painter().rect(
                    tr,
                    RADIUS_SM,
                    WELL,
                    stroke(1.0, HAIRLINE),
                    StrokeKind::Inside,
                );
                text(ui, tr.center(), Align2::CENTER_CENTER, tag, body(11.0), TEXT_3);
                tx += tw + 5.0;
            }
        });
    }

    fn show_add_hf_modal(&mut self, ctx: &egui::Context, snap: &SharedState, target_hw: &str) {
        if !self.hub.add_open {
            return;
        }
        if let HfInspectState::Ready(item) = &snap.hf_inspect {
            let m = item.to_hub_model(item.variants.first());
            if self.hub.last_populated_repo != m.model {
                self.hub.populate_from(&m);
            }
        }
        let mut close = false;
        let modal = egui::Modal::new("add_hf_model".into())
            .area(
                egui::Modal::default_area("add_hf_model".into())
                    .anchor(Align2::CENTER_CENTER, Vec2::ZERO),
            )
            .backdrop_color(Color32::from_black_alpha(150))
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .stroke(stroke(1.0, EDGE))
                    .corner_radius(RADIUS)
                    .inner_margin(18),
            )
            .show(ctx, |ui| {
                ui.set_width(520.0);
                ui.spacing_mut().item_spacing.y = 10.0;

                card_head(ui, "Add model from Hugging Face", |ui| {
                    if icon_btn(ui, Icon::Cross, "Close").clicked() {
                        close = true;
                    }
                });
                para(
                    ui,
                    "Paste any Hugging Face repo ID (append :QUANT for GGUF, e.g. \
                     unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q6_K_XL) and click Inspect.",
                    12.5,
                    TEXT_3,
                );

                let inspecting = matches!(snap.hf_inspect, HfInspectState::Loading(_));
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let edit = field(
                        ui,
                        egui::TextEdit::singleline(&mut self.hub.add_repo)
                            .hint_text(hint("unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q6_K_XL")),
                        386.0,
                    );
                    let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    let btn = Btn::new(if inspecting { "Checking" } else { "Inspect" }, Kind::Secondary)
                        .enabled(!inspecting && !self.hub.add_repo.trim().is_empty())
                        .show(ui);
                    if btn.clicked() || (enter && !inspecting && !self.hub.add_repo.trim().is_empty()) {
                        self.hub.last_populated_repo.clear();
                        self.ctrl.inspect_hf_repo(self.hub.add_repo.clone());
                    }
                });

                match &snap.hf_inspect {
                    HfInspectState::Loading(repo) => {
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new().size(13.0).color(ICE));
                            para(ui, format!("Fetching metadata for {repo}…"), 12.5, TEXT_2);
                        });
                    }
                    HfInspectState::Error(err) => {
                        para(ui, format!("Inspect failed: {err} (you can still fill fields manually)"), 12.5, WARN);
                    }
                    HfInspectState::Ready(item) => {
                        let m = item.to_hub_model(item.variants.first());
                        para(
                            ui,
                            format!(
                                "Detected {} · {:.1} GiB · {} · {} ctx",
                                m.family,
                                m.hbm_gib,
                                m.quant,
                                format_ctx(m.max_model_len)
                            ),
                            12.5,
                            GOOD,
                        );
                    }
                    HfInspectState::Idle => {}
                }

                divider(ui);

                let r1 = row(ui, 50.0);
                let c1 = split(r1, &[1.2, 1.3], 10.0);
                inside(ui, c1[0], |ui| {
                    para(ui, "Display name", 12.0, TEXT_3);
                    field(
                        ui,
                        egui::TextEdit::singleline(&mut self.hub.add_label)
                            .hint_text(hint("Muse Glimmer 1.5 Q6_K_XL")),
                        f32::INFINITY,
                    );
                });
                inside(ui, c1[1], |ui| {
                    para(ui, "Backend", 12.0, TEXT_3);
                    if let Some(i) = segmented(
                        ui,
                        &["llama.cpp", "vLLM GPU", "Trill JAX"],
                        self.hub.add_backend,
                        true,
                    ) {
                        self.hub.add_backend = i;
                    }
                });

                let r2 = row(ui, 50.0);
                let c2 = split(r2, &[1.0, 1.0, 1.0], 10.0);
                inside(ui, c2[0], |ui| {
                    para(ui, "Weights (GiB)", 12.0, TEXT_3);
                    field(ui, egui::TextEdit::singleline(&mut self.hub.add_vram), f32::INFINITY);
                });
                inside(ui, c2[1], |ui| {
                    para(ui, "Max context", 12.0, TEXT_3);
                    field(ui, egui::TextEdit::singleline(&mut self.hub.add_ctx), f32::INFINITY);
                });
                inside(ui, c2[2], |ui| {
                    para(ui, "Quantization", 12.0, TEXT_3);
                    field(ui, egui::TextEdit::singleline(&mut self.hub.add_quant), f32::INFINITY);
                });

                if self.hub.add_backend != 2 {
                    let hint_txt = if self.hub.add_backend == 0 {
                        "--spec-type draft-dflash2"
                    } else {
                        "--quantization awq_marlin --reasoning-parser qwen3"
                    };
                    para(ui, "Extra server flags (optional, space-separated)", 12.0, TEXT_3);
                    field(
                        ui,
                        egui::TextEdit::singleline(&mut self.hub.add_vllm_args)
                            .hint_text(hint(hint_txt)),
                        f32::INFINITY,
                    );
                }

                let candidate = self.draft_custom_model(snap);
                if !target_hw.is_empty() {
                    let fit = assess_fit(&candidate, target_hw);
                    let col = match fit.status {
                        FitStatus::Ready => GOOD,
                        FitStatus::Tight => WARN,
                        FitStatus::TooLarge => BAD,
                        FitStatus::Unsupported => TEXT_3,
                    };
                    if let Some(hw) = hardware_profile(target_hw) {
                        para(ui, format!("On {}: {}", hw.label, fit.note), 12.5, col);
                    }
                }

                ui.add_space(4.0);
                let actions = row(ui, 34.0);
                inside_with(ui, actions, Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let valid = self.hub.add_repo.trim().contains('/');
                    if Btn::new("Add to Hub", Kind::Primary)
                        .icon(Icon::Check)
                        .enabled(valid)
                        .show(ui)
                        .clicked()
                    {
                        let m = self.draft_custom_model(snap);
                        let id = m.id.clone();
                        self.ctrl.add_custom_model(m);
                        self.s.preset = id.clone();
                        if !self.s.pinned_models.iter().any(|p| p == &id) {
                            self.s.pinned_models.push(id);
                        }
                        close = true;
                    }
                    if Btn::new("Cancel", Kind::Ghost).show(ui).clicked() {
                        close = true;
                    }
                });
            });

        if close || modal.backdrop_response.clicked() {
            self.hub.add_open = false;
            self.ctrl.clear_hf_inspect();
        }
    }

    fn draft_custom_model(&self, snap: &SharedState) -> HubModel {
        let base = match &snap.hf_inspect {
            HfInspectState::Ready(item) => item.to_hub_model(item.variants.first()),
            _ => HubModel::default(),
        };
        let repo = self.hub.add_repo.trim().to_string();
        let vram = self
            .hub
            .add_vram
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.1)
            .unwrap_or(base.hbm_gib);
        let ctx = self
            .hub
            .add_ctx
            .trim()
            .parse::<u32>()
            .ok()
            .unwrap_or(base.max_model_len);
        let backend = match self.hub.add_backend {
            0 => ModelBackend::LlamaCpp,
            1 => ModelBackend::Vllm,
            _ => ModelBackend::Trill,
        };
        let quant = if self.hub.add_quant.trim().is_empty() {
            base.quant
        } else {
            self.hub.add_quant.trim().to_string()
        };
        let vllm_args: Vec<String> = self
            .hub
            .add_vllm_args
            .split_whitespace()
            .map(str::to_string)
            .collect();
        let label = self.hub.add_label.trim().to_string();
        let detail = if !base.detail.is_empty() && base.model == repo {
            base.detail
        } else {
            format!("{}, {}, {} ctx", backend.label(), quant, format_ctx(ctx))
        };
        HubModel {
            id: String::new(),
            label,
            detail,
            family: base.family,
            model: repo,
            drafter: String::new(),
            quant,
            max_model_len: ctx,
            hbm_gib: vram,
            kv_headroom_gib: (vram * 0.14).clamp(2.0, 6.0),
            tags: base.tags,
            backends: vec![backend],
            vllm_args,
            custom: true,
        }
        .sanitize()
    }

    /// Shortcut to jump from Serve to Model Hub.
    pub fn open_hub(&mut self) {
        self.go(View::Hub);
    }
}

fn backend_color(b: ModelBackend) -> Color32 {
    match b {
        ModelBackend::Trill => ICE,
        ModelBackend::LlamaCpp => WARN,
        ModelBackend::Vllm => GOOD,
    }
}

fn draw_pill(ui: &mut Ui, label: &str, color: Color32) {
    let font = body(11.0);
    let w = text_width(ui, label, font.clone()) + 12.0;
    let (r, _) = ui.allocate_exact_size(Vec2::new(w, 19.0), Sense::hover());
    ui.painter().rect(
        r,
        RADIUS_SM,
        tint(color, 0.13),
        stroke(1.0, tint(color, 0.35)),
        StrokeKind::Inside,
    );
    text(ui, r.center(), Align2::CENTER_CENTER, label, font, color);
}
