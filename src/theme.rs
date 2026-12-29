//! Black and honey-yellow theme (colours and shapes only).

use eframe::egui::{self, Color32, CornerRadius, Stroke};

pub fn apply(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    let accent = Color32::from_rgb(209, 154, 28);
    let surface = Color32::from_rgb(22, 22, 22);
    let text = Color32::from_rgb(240, 240, 240);
    let soft = Color32::from_rgb(160, 160, 166);

    let mut v = egui::Visuals::dark();
    v.panel_fill = Color32::BLACK;
    v.window_fill = surface;
    v.faint_bg_color = surface;
    v.extreme_bg_color = Color32::from_rgb(36, 36, 36);
    v.window_corner_radius = CornerRadius::same(20);
    v.menu_corner_radius = CornerRadius::same(16);
    v.hyperlink_color = accent;
    v.selection.bg_fill = accent;
    v.selection.stroke = Stroke::new(1.0_f32, Color32::BLACK);
    v.slider_trailing_fill = true;

    let styles = [
        (&mut v.widgets.noninteractive, surface, soft),
        (&mut v.widgets.inactive, surface, text),
        (&mut v.widgets.hovered, Color32::from_rgb(40, 40, 40), text),
        (&mut v.widgets.active, accent, Color32::BLACK),
        (&mut v.widgets.open, Color32::from_rgb(32, 32, 32), text),
    ];
    for (w, fill, ink) in styles {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.bg_stroke = Stroke::NONE;
        w.fg_stroke = Stroke::new(1.5_f32, ink);
        w.corner_radius = CornerRadius::same(18);
    }
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(40, 40, 40));
    ctx.set_visuals(v);
}
