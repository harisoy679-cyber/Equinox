//! Modern dark theme.

use eframe::egui::{self, Color32, CornerRadius, Stroke};

pub fn apply(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    let mut v = egui::Visuals::dark();
    let accent = Color32::from_rgb(99, 102, 241);
    let surface = Color32::from_rgb(30, 34, 51);
    v.panel_fill = Color32::from_rgb(15, 17, 28);
    v.window_fill = surface;
    v.extreme_bg_color = Color32::from_rgb(9, 10, 18);
    v.selection.bg_fill = accent;
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = CornerRadius::same(12);
    }
    v.widgets.inactive.weak_bg_fill = surface;
    v.widgets.inactive.bg_fill = surface;
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(45, 50, 74);
    v.widgets.active.weak_bg_fill = accent;
    ctx.set_visuals(v);
}
