use craft_sim::CraftCondition;
use eframe::egui;

use crate::theme::{Palette, condition_dot_color, condition_effect_cn, condition_label_cn};

#[derive(Debug, Clone, PartialEq)]
pub struct ChartPoint {
    pub step: u16,
    pub progress_pct: f32,
    pub quality_pct: f32,
    pub winrate_pct: f32,
    pub durability_pct: f32,
    pub cp_pct: f32,
    pub condition: CraftCondition,
    pub action_cn: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ChartSourceMode {
    #[default]
    Live,
    Replay,
}

/// Compute pixel X coordinates for chart points, mapping proportionally by actual `step`
/// when step numbers are strictly increasing, and falling back to index spacing otherwise.
pub fn compute_chart_x_positions(points: &[ChartPoint], min_x: f32, width: f32) -> Vec<f32> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![min_x + width * 0.5];
    }
    let first_step = points[0].step;
    let last_step = points[n - 1].step;
    let strictly_increasing =
        last_step > first_step && points.windows(2).all(|w| w[1].step > w[0].step);
    if strictly_increasing {
        let span = f32::from(last_step - first_step);
        points
            .iter()
            .map(|pt| min_x + width * (f32::from(pt.step - first_step) / span))
            .collect()
    } else {
        let denom = (n - 1) as f32;
        (0..n)
            .map(|idx| min_x + width * (idx as f32 / denom))
            .collect()
    }
}

/// Pure-vector Go-style telemetry chart rendered via `egui::Painter`.
/// Returns the currently hovered point index (if any) and also highlights `external_highlight_idx`
/// for bidirectional hover sync with the replay step detail table.
pub fn draw_telemetry_chart(
    ui: &mut egui::Ui,
    points: &[ChartPoint],
    show_durability: bool,
    show_cp: bool,
    height: f32,
    external_highlight_idx: Option<usize>,
    p: Palette,
) -> Option<usize> {
    let avail_w = ui.available_width().max(180.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(avail_w, height), egui::Sense::hover());
    if !ui.is_rect_visible(rect) {
        return None;
    }

    let painter = ui.painter_at(rect);

    let pad_left = 40.0_f32;
    let pad_right = 14.0_f32;
    let pad_top = 12.0_f32;
    let pad_bottom = 24.0_f32;

    let plot_rect = egui::Rect::from_min_max(
        egui::pos2(rect.min.x + pad_left, rect.min.y + pad_top),
        egui::pos2(
            (rect.max.x - pad_right).max(rect.min.x + pad_left + 40.0),
            (rect.max.y - pad_bottom).max(rect.min.y + pad_top + 40.0),
        ),
    );

    // Plot backdrop
    painter.rect_filled(plot_rect, egui::CornerRadius::same(4), p.chart_bg);

    // Horizontal percentage grid lines (0%, 25%, 50%, 75%, 100%)
    let grid_stroke = egui::Stroke::new(1.0_f32, p.chart_grid);
    let mono_small = egui::FontId::monospace(10.5);
    for pct in [0, 25, 50, 75, 100] {
        let frac = pct as f32 / 100.0;
        let y = plot_rect.min.y + plot_rect.height() * (1.0 - frac);
        painter.line_segment(
            [
                egui::pos2(plot_rect.min.x, y),
                egui::pos2(plot_rect.max.x, y),
            ],
            grid_stroke,
        );
        let galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(format!("{pct:>3}%"), mono_small.clone(), p.text_muted)
        });
        painter.galley(
            egui::pos2(
                rect.min.x + 2.0,
                (y - galley.size().y * 0.5).clamp(rect.min.y, rect.max.y - galley.size().y),
            ),
            galley,
            p.text_muted,
        );
    }

    // Crisp plot border
    painter.rect_stroke(
        plot_rect,
        egui::CornerRadius::same(4),
        egui::Stroke::new(1.0_f32, p.border),
        egui::StrokeKind::Inside,
    );

    if points.is_empty() {
        let galley = ui.fonts_mut(|f| {
            f.layout_no_wrap(
                "等待制作开始，或从左侧记录列表选择历史炉次复盘…".to_string(),
                egui::FontId::proportional(12.5),
                p.text_muted,
            )
        });
        painter.galley(
            egui::pos2(
                plot_rect.center().x - galley.size().x * 0.5,
                plot_rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            p.text_muted,
        );
        return None;
    }

    let n = points.len();
    let xs = compute_chart_x_positions(points, plot_rect.min.x, plot_rect.width());
    let x_for = |idx: usize| -> f32 { xs[idx] };
    let y_for = |pct: f32| -> f32 {
        let clamped = pct.clamp(0.0, 100.0) / 100.0;
        plot_rect.min.y + plot_rect.height() * (1.0 - clamped)
    };

    // Vertical step ticks (at most ~8 labels, preventing label collision)
    let tick_stride = (n / 7).max(1);
    let mut last_label_right = f32::NEG_INFINITY;
    for (i, pt) in points.iter().enumerate() {
        let is_edge = i == 0 || i == n - 1;
        if is_edge || i % tick_stride == 0 {
            let x = x_for(i);
            painter.line_segment(
                [
                    egui::pos2(x, plot_rect.max.y),
                    egui::pos2(x, plot_rect.max.y + 4.0),
                ],
                grid_stroke,
            );
            let galley = ui.fonts_mut(|f| {
                f.layout_no_wrap(format!("#{}", pt.step), mono_small.clone(), p.text_muted)
            });
            let lx = (x - galley.size().x * 0.5)
                .clamp(plot_rect.min.x - 4.0, rect.max.x - galley.size().x - 2.0);
            if lx >= last_label_right + 4.0 || (i == n - 1 && lx >= last_label_right + 2.0) {
                last_label_right = lx + galley.size().x;
                painter.galley(egui::pos2(lx, plot_rect.max.y + 5.0), galley, p.text_muted);
            }
        }
    }

    // Flat translucent area fill beneath the Winrate curve (minimalist solid polygon, zero gradient)
    if n >= 2 {
        let fill_color = p
            .chart_winrate
            .gamma_multiply(if p.dark { 0.16 } else { 0.14 });
        let mut area_mesh = egui::Mesh::default();
        let baseline_y = plot_rect.max.y;
        let uv = egui::epaint::WHITE_UV;
        for (i, pt) in points.iter().enumerate() {
            let x = x_for(i);
            let y_top = y_for(pt.winrate_pct);
            area_mesh.vertices.push(egui::epaint::Vertex {
                pos: egui::pos2(x, y_top),
                uv,
                color: fill_color,
            });
            area_mesh.vertices.push(egui::epaint::Vertex {
                pos: egui::pos2(x, baseline_y),
                uv,
                color: fill_color,
            });
        }
        for i in 0..(n - 1) {
            let tl = (i * 2) as u32;
            let bl = tl + 1;
            let tr = tl + 2;
            let br = tl + 3;
            area_mesh
                .indices
                .extend_from_slice(&[tl, bl, tr, tr, bl, br]);
        }
        painter.add(egui::Shape::mesh(area_mesh));
    }

    let draw_series = |color: egui::Color32, width: f32, extract: &dyn Fn(&ChartPoint) -> f32| {
        if n == 1 {
            let center = egui::pos2(x_for(0), y_for(extract(&points[0])));
            painter.circle_filled(center, width + 1.4, p.surface);
            painter.circle_filled(center, width + 0.4, color);
            return;
        }
        let coords: Vec<egui::Pos2> = points
            .iter()
            .enumerate()
            .map(|(i, pt)| egui::pos2(x_for(i), y_for(extract(pt))))
            .collect();
        painter.add(egui::Shape::line(coords, egui::Stroke::new(width, color)));
    };

    // Optional subtle auxiliary resource overlays (clearly colored to match legend chips)
    if show_durability {
        draw_series(p.chart_durability.gamma_multiply(0.75), 1.4, &|pt| {
            pt.durability_pct
        });
    }
    if show_cp {
        draw_series(p.chart_cp.gamma_multiply(0.75), 1.4, &|pt| pt.cp_pct);
    }

    // Primary telemetry curves: Progress (2.0px), Quality (2.0px), Winrate (2.3px)
    draw_series(p.progress, 2.0, &|pt| pt.progress_pct);
    draw_series(p.quality, 2.0, &|pt| pt.quality_pct);
    draw_series(p.chart_winrate, 2.3, &|pt| pt.winrate_pct);

    let pointer_hover_idx = resp
        .hover_pos()
        .filter(|pos| plot_rect.contains(*pos))
        .and_then(|pointer| {
            (0..n).min_by(|&a, &b| {
                (x_for(a) - pointer.x)
                    .abs()
                    .total_cmp(&(x_for(b) - pointer.x).abs())
            })
        });
    let active_idx = pointer_hover_idx.or(external_highlight_idx.filter(|&i| i < n));

    // Condition-colored orb markers on the Winrate curve
    for (i, pt) in points.iter().enumerate() {
        let x = x_for(i);
        let y_win = y_for(pt.winrate_pct);
        let dot_col = condition_dot_color(pt.condition);
        let is_hl = active_idx == Some(i);
        let radius = if is_hl {
            5.2
        } else if pt.condition == CraftCondition::Normal {
            2.9
        } else {
            4.3
        };
        let center = egui::pos2(x, y_win);
        if is_hl {
            painter.circle_filled(center, radius + 2.4, p.accent.gamma_multiply(0.28));
        }
        painter.circle_filled(center, radius + 1.3, p.surface);
        painter.circle_filled(center, radius, dot_col);
    }

    // Interactive / table-synced vertical crosshair & tooltip
    if let Some(idx) = active_idx {
        let pt = &points[idx];
        let x = x_for(idx);
        painter.line_segment(
            [
                egui::pos2(x, plot_rect.min.y),
                egui::pos2(x, plot_rect.max.y),
            ],
            egui::Stroke::new(1.1_f32, p.border_strong),
        );
        if pointer_hover_idx.is_some() {
            let tip = format!(
                "#{} {} [{} · {}]\n进展 {:.1}% · 品质 {:.1}% · 满品率 {:.1}%\n耐久 {:.0}% · CP {:.0}%",
                pt.step,
                pt.action_cn,
                condition_label_cn(pt.condition),
                condition_effect_cn(pt.condition),
                pt.progress_pct,
                pt.quality_pct,
                pt.winrate_pct,
                pt.durability_pct,
                pt.cp_pct,
            );
            resp.on_hover_text(tip);
        }
    }

    pointer_hover_idx
}
