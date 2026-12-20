#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod config;
mod controller;
mod parsers;
mod process;
mod theme;

#[cfg(test)]
mod tests;

use config::{EMBLEM_JPEG, MIN_WINDOW_SIZE, WINDOW_SIZE};
use egui::{IconData, ViewportBuilder};
use std::sync::Arc;

fn decode_emblem() -> Option<(Vec<u8>, [usize; 2])> {
    let img = image::load_from_memory_with_format(EMBLEM_JPEG, image::ImageFormat::Jpeg).ok()?;
    let rgba = img.resize_exact(128, 128, image::imageops::FilterType::Lanczos3).to_rgba8();
    let (w, h) = rgba.dimensions();
    Some((rgba.into_raw(), [w as usize, h as usize]))
}

fn make_icon(emblem: &Option<(Vec<u8>, [usize; 2])>) -> Option<Arc<IconData>> {
    let (rgba, [w, h]) = emblem.as_ref()?;
    Some(Arc::new(IconData {
        rgba: rgba.clone(),
        width: *w as u32,
        height: *h as u32,
    }))
}

fn main() -> eframe::Result<()> {
    let emblem = decode_emblem();
    let icon = make_icon(&emblem);

    let mut viewport = ViewportBuilder::default()
        .with_title("TrillEngine Hunt")
        .with_inner_size(WINDOW_SIZE)
        .with_min_inner_size(MIN_WINDOW_SIZE)
        .with_active(true);

    if let Some(icon_data) = icon {
        viewport = viewport.with_icon(icon_data);
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        vsync: true,
        ..Default::default()
    };

    eframe::run_native(
        "TrillEngine Hunt",
        options,
        Box::new(move |cc| Ok(Box::new(app::TrillApp::new(cc, emblem)))),
    )
}
