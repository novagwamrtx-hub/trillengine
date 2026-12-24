//! Just enough Markdown for model replies: headings, lists, bold, inline code, fenced blocks.
//! Forgiving by design, since half-finished markup arrives while a reply is streaming.

use crate::theme::*;
use crate::widgets::*;
use egui::{text::LayoutJob, FontId, TextFormat, Ui};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    Text(String),
    Heading(String),
    /// Nesting depth, marker, text.
    Item(usize, String, String),
    Code(String, String),
    Rule,
}

pub fn parse(src: &str) -> Vec<Block> {
    let mut out: Vec<Block> = Vec::new();
    let mut lines = src.lines();
    let mut open = false;
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        if let Some(lang) = trimmed.strip_prefix("```") {
            let code: Vec<&str> = lines
                .by_ref()
                .take_while(|l| !l.trim_start().starts_with("```"))
                .collect();
            out.push(Block::Code(lang.trim().to_string(), code.join("\n")));
            open = false;
            continue;
        }
        if trimmed.is_empty() {
            open = false;
            continue;
        }
        let hashes = trimmed.bytes().take_while(|b| *b == b'#').count();
        if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
            out.push(Block::Heading(trimmed[hashes..].trim().to_string()));
            open = false;
            continue;
        }
        if trimmed.len() >= 3 && ["-", "*", "_"].iter().any(|c| trimmed.replace(c, "").is_empty()) {
            out.push(Block::Rule);
            open = false;
            continue;
        }
        if let Some((marker, rest)) = list_item(trimmed) {
            out.push(Block::Item(indent / 2, marker, rest.to_string()));
            open = true;
            continue;
        }
        match out.last_mut() {
            Some(Block::Text(t)) | Some(Block::Item(_, _, t)) if open => {
                t.push('\n');
                t.push_str(trimmed);
            }
            _ => {
                out.push(Block::Text(trimmed.to_string()));
                open = true;
            }
        }
    }
    out
}

fn list_item(s: &str) -> Option<(String, &str)> {
    for b in ["- ", "* ", "+ "] {
        if let Some(rest) = s.strip_prefix(b) {
            return Some(("•".into(), rest));
        }
    }
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    let rest = s.get(digits..)?;
    if (1..=3).contains(&digits) && (rest.starts_with(". ") || rest.starts_with(") ")) {
        return Some((format!("{}.", &s[..digits]), &rest[2..]));
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Span {
    Plain,
    Bold,
    Code,
}

/// Split a line into styled spans. An unclosed marker stays literal.
pub fn spans(s: &str) -> Vec<(Span, &str)> {
    let mut out = Vec::new();
    let mut rest = s;
    let mut plain_from = 0;
    let mut at = 0;
    while !rest.is_empty() {
        let hit = [("**", Span::Bold), ("`", Span::Code)]
            .into_iter()
            .find_map(|(mark, kind)| {
                let body = rest.strip_prefix(mark)?;
                let end = body.find(mark).filter(|e| *e > 0)?;
                Some((kind, &body[..end], end + mark.len() * 2))
            });
        let step = match hit {
            Some((kind, body, len)) => {
                if at > plain_from {
                    out.push((Span::Plain, &s[plain_from..at]));
                }
                out.push((kind, body));
                plain_from = at + len;
                len
            }
            None => rest.chars().next().map_or(1, char::len_utf8),
        };
        at += step;
        rest = &rest[step..];
    }
    if at > plain_from {
        out.push((Span::Plain, &s[plain_from..at]));
    }
    out
}

fn job(s: &str, font: FontId, color: egui::Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    for (kind, t) in spans(s) {
        let size = font.size;
        let format = match kind {
            Span::Plain => TextFormat {
                line_height: Some(size * 1.5),
                ..TextFormat::simple(font.clone(), color)
            },
            Span::Bold => TextFormat {
                line_height: Some(size * 1.5),
                ..TextFormat::simple(semibold(size), TEXT)
            },
            // Natural height, centred in the taller line, which lands on the same baseline.
            Span::Code => TextFormat {
                background: RAISED,
                valign: egui::Align::Center,
                ..TextFormat::simple(mono(size - 1.0), TEXT)
            },
        };
        job.append(t, 0.0, format);
    }
    job
}

/// Render `src`. Returns code the user asked to copy.
pub fn show(ui: &mut Ui, src: &str, id: usize) -> Option<String> {
    let mut copied = None;
    ui.spacing_mut().item_spacing.y = 8.0;
    for (i, block) in parse(src).into_iter().enumerate() {
        match block {
            Block::Text(t) => {
                ui.add(egui::Label::new(job(&t, body(14.0), TEXT)).wrap());
            }
            Block::Heading(t) => {
                ui.add_space(4.0);
                ui.add(egui::Label::new(job(&t, semibold(15.5), TEXT)).wrap());
            }
            Block::Item(depth, marker, t) => {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.add_space(4.0 + depth as f32 * 18.0);
                    ui.add(
                        egui::Label::new(job(&marker, body(14.0), TEXT_3)).selectable(false),
                    );
                    ui.add(egui::Label::new(job(&t, body(14.0), TEXT)).wrap());
                });
            }
            Block::Rule => divider(ui),
            Block::Code(lang, code) => {
                egui::Frame::new()
                    .fill(WELL)
                    .stroke(stroke(1.0, HAIRLINE))
                    .corner_radius(RADIUS)
                    .inner_margin(egui::Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;
                        ui.horizontal(|ui| {
                            let name = if lang.is_empty() { "code" } else { &lang };
                            ui.label(egui::RichText::new(name).font(body(12.0)).color(TEXT_3));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if icon_btn(ui, Icon::Copy, "Copy code").clicked() {
                                        copied = Some(code.clone());
                                    }
                                },
                            );
                        });
                        egui::ScrollArea::horizontal()
                            .id_salt(("code", id, i))
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(code.as_str())
                                            .font(mono(12.5))
                                            .color(TEXT_2),
                                    )
                                    .extend(),
                                );
                            });
                    });
            }
        }
    }
    copied
}
