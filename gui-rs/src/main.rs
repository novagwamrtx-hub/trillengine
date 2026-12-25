#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod catalog;
mod chat;
mod config;
mod controller;
#[cfg(any(test, feature = "devtools"))]
#[cfg_attr(not(feature = "devtools"), allow(dead_code))]
mod demo;
mod hunt;
mod net;
mod parsers;
mod process;
mod store;
mod theme;
mod views;
mod widgets;

#[cfg(test)]
mod tests;

use config::{EMBLEM_JPEG, MIN_WINDOW_SIZE};
use controller::Controller;
use egui::{IconData, ViewportBuilder};
use parsers::LogLevel;
use std::sync::Arc;
use store::Store;

fn decode_emblem() -> Option<(Vec<u8>, [usize; 2])> {
    let img = image::load_from_memory_with_format(EMBLEM_JPEG, image::ImageFormat::Jpeg).ok()?;
    let rgba = img
        .resize_exact(128, 128, image::imageops::FilterType::Lanczos3)
        .to_rgba8();
    let (w, h) = rgba.dimensions();
    Some((rgba.into_raw(), [w as usize, h as usize]))
}

fn main() -> eframe::Result<()> {
    store::install_crash_log();
    let store = Store::new(store::data_dir());
    #[allow(unused_mut)]
    let (mut settings, mut warning) = store.load_settings();

    #[cfg(feature = "devtools")]
    let demo = demo::Args::parse();
    #[cfg(feature = "devtools")]
    if let Some(d) = demo.as_ref().filter(|d| !d.real()) {
        settings = d.settings();
        warning = None;
    }
    #[cfg(feature = "devtools")]
    let offline = demo.as_ref().is_some_and(|d| !d.real());
    #[cfg(not(feature = "devtools"))]
    let offline = false;

    let emblem = decode_emblem();
    let mut viewport = ViewportBuilder::default()
        .with_title("TrillEngine")
        .with_inner_size(settings.window)
        .with_min_inner_size(MIN_WINDOW_SIZE);
    if let Some((rgba, [w, h])) = &emblem {
        viewport = viewport.with_icon(Arc::new(IconData {
            rgba: rgba.clone(),
            width: *w as u32,
            height: *h as u32,
        }));
    }
    #[cfg(feature = "devtools")]
    if demo.as_ref().is_some_and(|d| d.shot.is_some()) {
        // Captures render off-screen so they never cover what the user is doing.
        viewport = viewport
            .with_position([-6000.0, -6000.0])
            .with_active(false)
            .with_taskbar(false)
            .with_decorations(false);
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        vsync: !offline,
        ..Default::default()
    };
    eframe::run_native(
        "TrillEngine",
        options,
        Box::new(move |cc| {
            // Match the native title bar to the app.
            cc.egui_ctx
                .send_viewport_cmd(egui::ViewportCommand::SetTheme(egui::SystemTheme::Dark));
            let ctrl = Controller::new(cc.egui_ctx.clone(), store, settings.clone(), offline);
            if let Some(w) = warning {
                ctrl.log("WARN", LogLevel::Warn, w.clone());
                ctrl.toast(LogLevel::Warn, w);
            }
            #[allow(unused_mut)]
            let mut app = app::TrillApp::new(&cc.egui_ctx, ctrl, settings, emblem);
            #[cfg(feature = "devtools")]
            if let Some(d) = demo {
                d.fill(&mut app);
            }
            Ok(Box::new(app))
        }),
    )
}
