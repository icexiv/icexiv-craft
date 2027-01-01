//! Offline 8-theme high-fidelity FFXIV UI dataset & visual verification generator (`ui_synth_gen`).
//!
//! Usage:
//!   ui_synth_gen --game-dir <path> --out-dir <path> [--compare-gt <real_png>]
//!                [--themes 0,1,2,3,4,5,6,7] [--scales 1.0,1.5,2.0]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use rayon::prelude::*;

use ui_synth_lab::SynthEngine;
use ui_synth_lab::ground_truth::{
    CharacterGroundTruth, CharacterPageKind, DatasetManifest, NotebookGroundTruth, NotebookKind,
    SynthesisGroundTruth, SynthesisMode, WksMissionGroundTruth,
};
use ui_synth_lab::metrics::{
    build_11_conditions_strip, build_comparison_panel, build_grid_contact_sheet,
    compute_fidelity_metrics, locate_synthesis_origin_2x,
};
use ui_synth_lab::scenes::backgrounds::{
    StressBackground, crop_background, generate_background, paste_window_onto_frame,
};
use ui_synth_lab::scenes::character::{CharacterParams, CharacterRenderer};
use ui_synth_lab::scenes::notebook::{NotebookParams, NotebookRenderer};
use ui_synth_lab::scenes::synthesis::{SynthesisBuffSpec, SynthesisParams, SynthesisRenderer};
use ui_synth_lab::scenes::wks_mission::{WksMissionParams, WksMissionRenderer};
use ui_synth_lab::uicolor::UiTheme;

struct CliArgs {
    game_dir: PathBuf,
    out_dir: PathBuf,
    compare_gt: Option<PathBuf>,
    themes: Vec<UiTheme>,
    scales: Vec<f32>,
    skip_dataset: bool,
}

fn parse_args() -> Result<CliArgs> {
    let mut game_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut compare_gt: Option<PathBuf> = None;
    let mut themes: Vec<UiTheme> = UiTheme::ALL.to_vec();
    let mut scales: Vec<f32> = vec![1.0, 1.5, 2.0];
    let mut skip_dataset = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--game-dir" => {
                game_dir = Some(PathBuf::from(
                    args.next().context("--game-dir requires a value")?,
                ));
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(
                    args.next().context("--out-dir requires a value")?,
                ));
            }
            "--compare-gt" => {
                compare_gt = Some(PathBuf::from(
                    args.next().context("--compare-gt requires a value")?,
                ));
            }
            "--themes" => {
                let raw = args.next().context("--themes requires a csv value")?;
                themes = raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| {
                        let id: u8 = s.trim().parse().context("invalid theme id")?;
                        UiTheme::from_id(id).with_context(|| format!("theme id out of range: {id}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
            }
            "--scales" => {
                let raw = args.next().context("--scales requires a csv value")?;
                scales = raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<f32>().context("invalid scale"))
                    .collect::<Result<Vec<_>>>()?;
            }
            "--skip-dataset" => {
                skip_dataset = true;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: ui_synth_gen --game-dir <path> --out-dir <path> [--compare-gt <png>] [--themes 0..7] [--scales 1.0,1.5,2.0] [--skip-dataset]"
                );
                std::process::exit(0);
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
    }

    Ok(CliArgs {
        game_dir: game_dir.context("missing required --game-dir")?,
        out_dir: out_dir.context("missing required --out-dir")?,
        compare_gt,
        themes,
        scales,
        skip_dataset,
    })
}

struct ScaleFrameLayout {
    frame_w: u32,
    frame_h: u32,
    synth_origin: (i32, i32),
    wks_origin: (i32, i32),
    recipe_origin: (i32, i32),
}

fn frame_layout_for_scale(ui_scale: f32) -> ScaleFrameLayout {
    if ui_scale <= 1.1 {
        ScaleFrameLayout {
            frame_w: 1280,
            frame_h: 720,
            synth_origin: (160, 120),
            wks_origin: (271, 151),
            recipe_origin: (190, 35),
        }
    } else if ui_scale <= 1.6 {
        ScaleFrameLayout {
            frame_w: 1920,
            frame_h: 1080,
            synth_origin: (420, 220),
            wks_origin: (406, 227),
            recipe_origin: (285, 52),
        }
    } else {
        ScaleFrameLayout {
            frame_w: 2560,
            frame_h: 1440,
            synth_origin: (820, 260),
            wks_origin: (542, 303),
            recipe_origin: (380, 70),
        }
    }
}

fn sample_buffs_for_case(case_idx: usize) -> Vec<SynthesisBuffSpec> {
    match case_idx % 5 {
        0 => vec![],
        1 => vec![
            SynthesisBuffSpec::inner_quiet(3),
            SynthesisBuffSpec::new("坚信", 216_125, "5"),
        ],
        2 => vec![
            SynthesisBuffSpec::inner_quiet(6),
            SynthesisBuffSpec::new("掌握", 211_651, "6"),
            SynthesisBuffSpec::new("崇敬", 216_126, "3"),
        ],
        3 => vec![
            SynthesisBuffSpec::inner_quiet(10),
            SynthesisBuffSpec::new("改革", 211_652, "4"),
            SynthesisBuffSpec::new("阔步", 216_105, "2"),
            SynthesisBuffSpec::new("掌握", 211_651, "4"),
        ],
        _ => vec![
            SynthesisBuffSpec::inner_quiet(8),
            SynthesisBuffSpec::new("最终确认", 216_124, "5"),
            SynthesisBuffSpec::new("改革", 211_652, "3"),
        ],
    }
}

struct SynthTask {
    sample_id: String,
    params: SynthesisParams,
    bg: StressBackground,
    frame_w: u32,
    frame_h: u32,
    origin_px: (i32, i32),
}

struct NotebookTask {
    sample_id: String,
    params: NotebookParams,
    bg: StressBackground,
    frame_w: u32,
    frame_h: u32,
    origin_px: (i32, i32),
    adversarial_synth_prior_origin: Option<(i32, i32)>,
}

struct CharacterTask {
    sample_id: String,
    params: CharacterParams,
    bg: StressBackground,
    frame_w: u32,
    frame_h: u32,
    origin_px: (i32, i32),
}

struct WksMissionTask {
    sample_id: String,
    params: WksMissionParams,
    bg: StressBackground,
    frame_w: u32,
    frame_h: u32,
    origin_px: (i32, i32),
}

fn render_window_on_padded_backdrop(
    bg_kind: StressBackground,
    win_w: u32,
    win_h: u32,
    pad_x: u32,
    pad_y: u32,
    render_fn: impl FnOnce(&image::RgbImage) -> image::RgbImage,
) -> image::RgbImage {
    let full_w = win_w + pad_x * 2;
    let full_h = win_h + pad_y * 2;
    let full_bg = generate_background(bg_kind, full_w, full_h);
    let win_bg = crop_background(&full_bg, pad_x as i32, pad_y as i32, win_w, win_h);
    let win_img = render_fn(&win_bg);
    paste_window_onto_frame(&full_bg, &win_img, pad_x as i32, pad_y as i32)
}

fn run_compare_gt(engine: &SynthEngine, gt_path: &Path, out_dir: &Path) -> Result<()> {
    let t0 = Instant::now();
    let full_ss = image::open(gt_path)
        .with_context(|| format!("failed to open GT screenshot {}", gt_path.display()))?
        .to_rgb8();
    let (wx, wy, corner_err) = locate_synthesis_origin_2x(&full_ss, &engine.synthesis)?;
    let (pw, ph) = SynthesisRenderer::pixel_size(true, 2.0);
    let gt_win = crop_background(&full_ss, wx as i32, wy as i32, pw, ph);
    gt_win.save(out_dir.join("gt_t0_exact.png"))?;

    let gt_params = SynthesisParams {
        theme: UiTheme::Dark,
        ui_scale: 2.0,
        mode: SynthesisMode::NormalHq,
        focused: true,
        buff_expanded: true,
        recipe_name: "犎牛哔叽".to_string(),
        item_icon_id: 21_601,
        step: 1,
        durability: 40,
        durability_max: 40,
        progress: 0,
        progress_max: 2700,
        quality: 0,
        quality_max: 10_200,
        hq_pct: 1,
        condition_idx: 0,
        condition_phase: 0.0,
        buffs: vec![],
    };
    let syn_win = engine.synthesis.render_window(&gt_win, &gt_params);
    syn_win.save(out_dir.join("synth_t0_exact.png"))?;

    let metrics = compute_fidelity_metrics(&gt_win, &syn_win, wx, wy, corner_err);
    fs::write(
        out_dir.join("compare_gt_metrics.json"),
        serde_json::to_string_pretty(&metrics)?,
    )?;

    let panel = build_comparison_panel(&gt_win, &syn_win, &metrics, &engine.fonts);
    panel.save(out_dir.join("compare_gt_t0.png"))?;

    println!(
        "[compare-gt] origin=({wx},{wy}) corner_err={:.2} | MAE={:.2} PSNR={:.2}dB FullZNCC={:.4} | div={:.4} bevel={:.4} dur={:.4} blocks={:.4} cond={:.4} prog={:.4} qual={:.4} hq={:.4} step={:.4} ({:.2}s)",
        metrics.corner_match_mae,
        metrics.mae_rgb,
        metrics.psnr_db,
        metrics.full_window_zncc,
        metrics.divider_line_zncc,
        metrics.buff_bevel_zncc,
        metrics.dur_40_40_zncc,
        metrics.dur_blocks_zncc,
        metrics.cond_orb_txt_zncc,
        metrics.prog_0_2700_zncc,
        metrics.qual_0_10200_zncc,
        metrics.hq_pill_zncc,
        metrics.step_1_zncc,
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn generate_galleries(engine: &SynthEngine, out_dir: &Path) -> Result<()> {
    let t0 = Instant::now();
    let sample_buffs = vec![
        SynthesisBuffSpec::inner_quiet(10),
        SynthesisBuffSpec::new("坚信", 216_125, "5"),
        SynthesisBuffSpec::new("掌握", 211_651, "6"),
        SynthesisBuffSpec::new("崇敬", 216_126, "3"),
    ];

    // 1. All 8 themes panorama (2x4 grid) — full-bleed padded backdrop so backgrounds fill the tile cleanly
    let panorama_panels: Vec<(image::RgbImage, String)> = UiTheme::ALL
        .par_iter()
        .enumerate()
        .map(|(i, &theme)| {
            let bg_kind = StressBackground::ALL[i % StressBackground::ALL.len()];
            let (pw, ph) = SynthesisRenderer::pixel_size(true, 2.0);
            let mode = match i % 3 {
                0 => SynthesisMode::NormalHq,
                1 => SynthesisMode::Collectable,
                _ => SynthesisMode::TrialSynthesis,
            };
            let cond_idx = [0u8, 1, 2, 4, 5, 6, 7, 10][i];
            let dur = [40u32, 30, 20, 10, 35, 25, 15, 10][i];
            let params = SynthesisParams {
                theme,
                ui_scale: 2.0,
                mode,
                focused: true,
                buff_expanded: true,
                recipe_name: if mode == SynthesisMode::Collectable {
                    "收藏用犎牛哔叽工作帽".to_string()
                } else {
                    "犎牛哔叽".to_string()
                },
                item_icon_id: if mode == SynthesisMode::Collectable {
                    56_713
                } else {
                    21_601
                },
                step: (i as u16) + 1,
                durability: dur,
                durability_max: 40,
                progress: 400 + (i as u32) * 280,
                progress_max: 2700,
                quality: 1200 + (i as u32) * 1100,
                quality_max: 10_200,
                hq_pct: (12 + i * 11).min(100) as u32,
                condition_idx: cond_idx,
                condition_phase: if cond_idx == 2 { 0.16 } else { 0.0 },
                buffs: sample_buffs.clone(),
            };
            let img = render_window_on_padded_backdrop(bg_kind, pw, ph, 24, 24, |win_bg| {
                engine.synthesis.render_window(win_bg, &params)
            });
            let lbl = format!(
                "{} ({}) | {} | {}",
                theme.code(),
                theme.name_cn(),
                mode.slug(),
                bg_kind.label_en()
            );
            (img, lbl)
        })
        .collect();
    let panorama = build_grid_contact_sheet(&panorama_panels, 4, 500, 403, &engine.fonts);
    panorama.save(out_dir.join("all_8_themes_panorama.png"))?;

    // 2. Modes showcase (T1 Light, T7 ClearPink Collectable+Robust+SplitBW, T0 TrialSynthesis)
    let (pw, ph) = SynthesisRenderer::pixel_size(true, 2.0);
    let showcase_specs = [
        (
            StressBackground::DarkNight,
            SynthesisParams {
                theme: UiTheme::Light,
                ui_scale: 2.0,
                mode: SynthesisMode::NormalHq,
                step: 4,
                durability: 30,
                durability_max: 40,
                progress: 1350,
                progress_max: 2700,
                quality: 5100,
                quality_max: 10_200,
                hq_pct: 42,
                condition_idx: 1,
                buffs: sample_buffs.clone(),
                ..Default::default()
            },
            "T1 Light (浅色) | NormalHQ | Good | 30/40 | 4 Buffs".to_string(),
        ),
        (
            StressBackground::SharpSplitBw,
            SynthesisParams {
                theme: UiTheme::ClearPink,
                ui_scale: 2.0,
                mode: SynthesisMode::Collectable,
                recipe_name: "收藏用犎牛哔叽工作帽".to_string(),
                item_icon_id: 56_713,
                step: 7,
                durability: 10,
                durability_max: 40,
                progress: 2100,
                progress_max: 2700,
                quality: 8400,
                quality_max: 10_200,
                hq_pct: 84,
                condition_idx: 10,
                buffs: sample_buffs.clone(),
                ..Default::default()
            },
            "T7 ClearPink (透明粉/SplitBW) | Collectable | Robust | 10/40".to_string(),
        ),
        (
            StressBackground::DarkNight,
            SynthesisParams {
                theme: UiTheme::Dark,
                ui_scale: 2.0,
                mode: SynthesisMode::TrialSynthesis,
                step: 2,
                durability: 20,
                durability_max: 40,
                progress: 900,
                progress_max: 2700,
                quality: 3200,
                quality_max: 10_200,
                hq_pct: 18,
                condition_idx: 5,
                buffs: sample_buffs,
                ..Default::default()
            },
            "T0 Dark (暗色) | TrialSynthesis (Comp1019) | Sturdy | 20/40".to_string(),
        ),
    ];
    let showcase_panels: Vec<(image::RgbImage, String)> = showcase_specs
        .par_iter()
        .map(|(bg_kind, p, lbl)| {
            let img = render_window_on_padded_backdrop(*bg_kind, pw, ph, 24, 24, |win_bg| {
                engine.synthesis.render_window(win_bg, p)
            });
            (img, lbl.clone())
        })
        .collect();
    let showcase = build_grid_contact_sheet(&showcase_panels, 3, 500, 403, &engine.fonts);
    showcase.save(out_dir.join("modes_showcase.png"))?;

    // 3. 11-condition orb gallery strip (generous cell width, zero clipping)
    let cond_strip = build_11_conditions_strip(&engine.synthesis);
    cond_strip.save(out_dir.join("conditions_11_strip.png"))?;

    // 4. Notebooks preview (WKSRecipeNotebook + RecipeNoteBook across themes, preserving exact aspect ratio)
    let nb_specs = [
        (
            NotebookParams::default_wks(UiTheme::Dark, 1.5),
            StressBackground::DarkNight,
            "WKSRecipeNotebook | T0 Dark (暗色)".to_string(),
        ),
        (
            NotebookParams::default_wks(UiTheme::ClearWhite, 1.5),
            StressBackground::SharpSplitBw,
            "WKSRecipeNotebook | T4 ClearWhite (透明白/SplitBW)".to_string(),
        ),
        (
            NotebookParams::default_recipe_note(UiTheme::Light, 1.5),
            StressBackground::BrightSnow,
            "RecipeNoteBook | T1 Light (浅色)".to_string(),
        ),
        (
            NotebookParams::default_recipe_note(UiTheme::ClearPink, 1.5),
            StressBackground::HighFreqColor,
            "RecipeNoteBook | T7 ClearPink (透明粉/Natural3D)".to_string(),
        ),
    ];
    // Render each notebook onto a full-bleed backdrop matching the target 640x460 tile aspect ratio
    // so windows keep their true aspect ratio without stretching or misaligned white blocks.
    let target_aspect = 640.0f32 / 460.0f32;
    let nb_panels: Vec<(image::RgbImage, String)> = nb_specs
        .par_iter()
        .map(|(p, bg_k, lbl)| {
            let (w, h) = NotebookRenderer::pixel_size(p.kind, p.ui_scale);
            let min_pad = 24u32;
            let base_w = w + min_pad * 2;
            let base_h = h + min_pad * 2;
            let (full_w, full_h) = if (base_w as f32 / base_h as f32) > target_aspect {
                (base_w, ((base_w as f32) / target_aspect).round() as u32)
            } else {
                (((base_h as f32) * target_aspect).round() as u32, base_h)
            };
            let pad_x = (full_w.saturating_sub(w)) / 2;
            let pad_y = (full_h.saturating_sub(h)) / 2;
            let img = render_window_on_padded_backdrop(*bg_k, w, h, pad_x, pad_y, |win_bg| {
                engine.notebook.render_window(win_bg, p)
            });
            (img, lbl.clone())
        })
        .collect();
    let nb_sheet = build_grid_contact_sheet(&nb_panels, 2, 640, 460, &engine.fonts);
    nb_sheet.save(out_dir.join("notebooks_preview.png"))?;

    // 5. Character window 8-theme preview (2x4 grid, 8 DoH jobs across 4 stress backgrounds)
    let char_stat_presets: &[(u8, u16, u16, u16)] = &[
        (100, 5634, 5629, 764),
        (100, 5412, 5280, 742),
        (90, 4210, 4055, 658),
        (86, 3840, 3620, 612),
        (100, 5580, 5495, 756),
        (100, 5634, 5629, 764),
        (95, 4890, 4710, 704),
        (70, 2150, 1980, 512),
    ];
    let char_panels: Vec<(image::RgbImage, String)> = UiTheme::ALL
        .par_iter()
        .enumerate()
        .map(|(i, &theme)| {
            let bg_kind = StressBackground::ALL[i % StressBackground::ALL.len()];
            let (lvl, craft, ctrl, cp) = char_stat_presets[i];
            let p = CharacterParams::doh_status(theme, 1.5, i, lvl, craft, ctrl, cp);
            let (w, h) = CharacterRenderer::pixel_size(p.ui_scale);
            let img = render_window_on_padded_backdrop(bg_kind, w, h, 24, 24, |win_bg| {
                engine.character.render_window(win_bg, &p)
            });
            let lbl = format!(
                "{} ({}) | {} Lv.{} | {}/{}/{} | {}",
                theme.code(),
                theme.name_cn(),
                p.job_name_cn,
                lvl,
                craft,
                ctrl,
                cp,
                bg_kind.label_en()
            );
            (img, lbl)
        })
        .collect();
    let char_sheet = build_grid_contact_sheet(&char_panels, 4, 560, 480, &engine.fonts);
    char_sheet.save(out_dir.join("character_8_themes.png"))?;

    // 6. WKSMission 8-theme preview (2x4 grid, alternating UIColor[1] & WhiteTitle across 4 backgrounds)
    let mission_panels: Vec<(image::RgbImage, String)> = UiTheme::ALL
        .par_iter()
        .enumerate()
        .map(|(i, &theme)| {
            let bg_kind = StressBackground::ALL[i % StressBackground::ALL.len()];
            let p = if i % 2 == 0 {
                WksMissionParams::positive_uicolor1(theme, 1.0)
            } else {
                WksMissionParams::positive_white_title(theme, 1.0)
            };
            let (w, h) =
                WksMissionRenderer::pixel_size(p.panel_width_log, p.panel_height_log, p.ui_scale);
            let img = render_window_on_padded_backdrop(bg_kind, w, h, 24, 24, |win_bg| {
                engine.wks_mission.render_window(win_bg, &p)
            });
            let lbl = format!(
                "{} ({}) | {} | {}",
                theme.code(),
                theme.name_cn(),
                p.variant.slug(),
                bg_kind.label_en()
            );
            (img, lbl)
        })
        .collect();
    let mission_sheet = build_grid_contact_sheet(&mission_panels, 4, 600, 400, &engine.fonts);
    mission_sheet.save(out_dir.join("wks_mission_8_themes.png"))?;

    // 7. WKSRecipeNotebook TL 105 8-theme preview (2x4 grid showing separated N36 Row2 & N43 N4/N12/N15)
    let wks_tl105_panels: Vec<(image::RgbImage, String)> = UiTheme::ALL
        .par_iter()
        .enumerate()
        .map(|(i, &theme)| {
            let bg_kind = StressBackground::ALL[i % StressBackground::ALL.len()];
            let p = NotebookParams::default_wks(theme, 1.5);
            let (w, h) = NotebookRenderer::pixel_size(p.kind, p.ui_scale);
            let img = render_window_on_padded_backdrop(bg_kind, w, h, 24, 24, |win_bg| {
                engine.notebook.render_window(win_bg, &p)
            });
            let lbl = format!(
                "{} ({}) | WKSRecipeNotebook TL105 | {}",
                theme.code(),
                theme.name_cn(),
                bg_kind.label_en()
            );
            (img, lbl)
        })
        .collect();
    let wks_tl105_sheet = build_grid_contact_sheet(&wks_tl105_panels, 4, 580, 340, &engine.fonts);
    wks_tl105_sheet.save(out_dir.join("wks_notebook_tl105.png"))?;

    println!(
        "[galleries] saved panorama, modes_showcase, conditions_11_strip, notebooks_preview, character_8_themes, wks_mission_8_themes, wks_notebook_tl105 ({:.2}s)",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn generate_dataset(engine: &SynthEngine, cli: &CliArgs) -> Result<()> {
    let t0 = Instant::now();
    let ds_dir = cli.out_dir.join("dataset");
    let synth_img_dir = ds_dir.join("synthesis");
    let nb_img_dir = ds_dir.join("notebooks");
    let char_img_dir = ds_dir.join("character");
    let mission_img_dir = ds_dir.join("wks_mission");
    fs::create_dir_all(&synth_img_dir)?;
    fs::create_dir_all(&nb_img_dir)?;
    fs::create_dir_all(&char_img_dir)?;
    fs::create_dir_all(&mission_img_dir)?;

    let mut synth_tasks = Vec::new();
    let mut nb_tasks = Vec::new();
    let mut char_tasks = Vec::new();
    let mut mission_tasks = Vec::new();

    // Canonical 1.5x 11-condition sweep per theme + multi-scale (1.0x / 2.0x) stress sweep
    let dur_presets: [(u32, u32); 6] = [(40, 40), (30, 40), (20, 40), (10, 40), (50, 70), (15, 70)];
    let modes_cycle = [
        SynthesisMode::NormalHq,
        SynthesisMode::NormalHq,
        SynthesisMode::Collectable,
        SynthesisMode::TrialSynthesis,
    ];

    for &theme in &cli.themes {
        // A. 11 conditions at primary scale (1.5 if requested, else first scale)
        let primary_scale = if cli.scales.iter().any(|&s| (s - 1.5).abs() < 0.05) {
            1.5
        } else {
            cli.scales[0]
        };
        let lay_p = frame_layout_for_scale(primary_scale);
        let (fw, fh, syn_origin) = (lay_p.frame_w, lay_p.frame_h, lay_p.synth_origin);
        for cond_idx in 0..11u8 {
            // 为 Excellent（TL=37 彩虹轮播）覆盖多相位，防止回归只测单一相位
            let phases: &[f32] = if cond_idx == 2 {
                &[0.00, 0.16, 0.38, 0.62, 0.85]
            } else {
                &[0.0]
            };
            for (pi, &phase) in phases.iter().enumerate() {
                let bg =
                    StressBackground::ALL[(cond_idx as usize + theme.id() as usize + pi) % 4];
                let (dur, dur_max) = dur_presets[(cond_idx as usize) % dur_presets.len()];
                let mode = modes_cycle[(cond_idx as usize + pi) % modes_cycle.len()];
                let prog_max = 2700 + u32::from(cond_idx % 3) * 1100;
                let prog = ((prog_max as f32) * (0.15 + 0.06 * f32::from(cond_idx))) as u32;
                let qual_max = 10_200 + u32::from(cond_idx % 2) * 2400;
                let qual = ((qual_max as f32) * (0.10 + 0.07 * f32::from(cond_idx))) as u32;
                let hq_pct = (10 + u32::from(cond_idx) * 8).min(100);
                let sample_id = if cond_idx == 2 {
                    format!(
                        "{}_s{:03}_c{:02}_p{:02}_{}_{}",
                        theme.code(),
                        (primary_scale * 100.0).round() as u32,
                        cond_idx,
                        (phase * 100.0).round() as u32,
                        mode.slug(),
                        bg.slug()
                    )
                } else {
                    format!(
                        "{}_s{:03}_c{:02}_{}_{}",
                        theme.code(),
                        (primary_scale * 100.0).round() as u32,
                        cond_idx,
                        mode.slug(),
                        bg.slug()
                    )
                };
                synth_tasks.push(SynthTask {
                    sample_id,
                    params: SynthesisParams {
                        theme,
                        ui_scale: primary_scale,
                        mode,
                        focused: true,
                        buff_expanded: true,
                        recipe_name: if mode == SynthesisMode::Collectable {
                            "收藏用犎牛哔叽工作帽".to_string()
                        } else {
                            "犎牛哔叽".to_string()
                        },
                        item_icon_id: if mode == SynthesisMode::Collectable {
                            56_713
                        } else {
                            21_601
                        },
                        step: u16::from(cond_idx) + 1,
                        durability: dur,
                        durability_max: dur_max,
                        progress: prog,
                        progress_max: prog_max,
                        quality: qual,
                        quality_max: qual_max,
                        hq_pct,
                        condition_idx: cond_idx,
                        condition_phase: phase,
                        buffs: sample_buffs_for_case(cond_idx as usize),
                    },
                    bg,
                    frame_w: fw,
                    frame_h: fh,
                    origin_px: syn_origin,
                });
            }
        }

        // B. Other scales (e.g. 1.0x and 2.0x) across all 4 stress backgrounds
        for &scale in &cli.scales {
            if (scale - primary_scale).abs() < 0.05 {
                continue;
            }
            let lay_s = frame_layout_for_scale(scale);
            let (fw, fh, syn_origin) = (lay_s.frame_w, lay_s.frame_h, lay_s.synth_origin);
            for (bi, &bg) in StressBackground::ALL.iter().enumerate() {
                let cond_idx = ((theme.id() as usize * 3 + bi * 2) % 11) as u8;
                let mode = modes_cycle[bi % modes_cycle.len()];
                let (dur, dur_max) = dur_presets[(bi + theme.id() as usize) % dur_presets.len()];
                let sample_id = format!(
                    "{}_s{:03}_bg{}_{}_{}",
                    theme.code(),
                    (scale * 100.0).round() as u32,
                    bi,
                    mode.slug(),
                    bg.slug()
                );
                synth_tasks.push(SynthTask {
                    sample_id,
                    params: SynthesisParams {
                        theme,
                        ui_scale: scale,
                        mode,
                        focused: true,
                        buff_expanded: true,
                        recipe_name: "犎牛哔叽".to_string(),
                        item_icon_id: 21_601,
                        step: (bi as u16) + 2,
                        durability: dur,
                        durability_max: dur_max,
                        progress: 650 + (bi as u32) * 450,
                        progress_max: 2700,
                        quality: 1800 + (bi as u32) * 2100,
                        quality_max: 10_200,
                        hq_pct: (20 + bi * 22).min(100) as u32,
                        condition_idx: cond_idx,
                        condition_phase: if cond_idx == 2 {
                            [0.00, 0.25, 0.55, 0.82][(theme.id() as usize + bi) % 4]
                        } else {
                            0.0
                        },
                        buffs: sample_buffs_for_case(bi + 1),
                    },
                    bg,
                    frame_w: fw,
                    frame_h: fh,
                    origin_px: syn_origin,
                });
            }
        }

        // C. WKSRecipeNotebook (all 4 stress backgrounds at 1.5x + DarkNight at 2.0x + adversarial overlap)
        //    and RecipeNoteBook (DarkNight + BrightSnow at 1.5x)
        let lay15 = frame_layout_for_scale(1.5);
        let (fw15, fh15, wks_o15, rec_o15) = (
            lay15.frame_w,
            lay15.frame_h,
            lay15.wks_origin,
            lay15.recipe_origin,
        );
        for &bg in &StressBackground::ALL {
            nb_tasks.push(NotebookTask {
                sample_id: format!("{}_wks_s150_{}", theme.code(), bg.slug()),
                params: NotebookParams::default_wks(theme, 1.5),
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: wks_o15,
                adversarial_synth_prior_origin: None,
            });
        }
        // Adversarial overlap group: place WKSRecipeNotebook dead-center over the Synthesis prior box
        // so WKS's top divider + `8/20` / `6/44` material fractions fall right inside Synthesis numeric ROIs!
        for &(tag, syn_dx_log, syn_dy_log, bg) in &[
            ("center", 131.0f32, 19.0f32, StressBackground::DarkNight),
            (
                "frac_align",
                48.0f32,
                -20.0f32,
                StressBackground::SharpSplitBw,
            ),
        ] {
            let syn_ox = wks_o15.0 + (syn_dx_log * 1.5).round() as i32;
            let syn_oy = wks_o15.1 + (syn_dy_log * 1.5).round() as i32;
            nb_tasks.push(NotebookTask {
                sample_id: format!("{}_wks_adv_{}_s150_{}", theme.code(), tag, bg.slug()),
                params: NotebookParams::default_wks(theme, 1.5),
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: wks_o15,
                adversarial_synth_prior_origin: Some((syn_ox, syn_oy)),
            });
        }
        if cli.scales.iter().any(|&s| (s - 2.0).abs() < 0.05) {
            let lay20 = frame_layout_for_scale(2.0);
            nb_tasks.push(NotebookTask {
                sample_id: format!("{}_wks_s200_dark_night", theme.code()),
                params: NotebookParams::default_wks(theme, 2.0),
                bg: StressBackground::DarkNight,
                frame_w: lay20.frame_w,
                frame_h: lay20.frame_h,
                origin_px: lay20.wks_origin,
                adversarial_synth_prior_origin: None,
            });
        }
        for &bg in &[StressBackground::DarkNight, StressBackground::BrightSnow] {
            nb_tasks.push(NotebookTask {
                sample_id: format!("{}_recipe_s150_{}", theme.code(), bg.slug()),
                params: NotebookParams::default_recipe_note(theme, 1.5),
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: rec_o15,
                adversarial_synth_prior_origin: None,
            });
        }

        // D. Character (`Character.uld` + `CharacterStatus/Profile/Class.uld`) at 1.5x (1920x1080):
        //    8 positive DoH jobs (covering all 4 backgrounds, varied levels & stats)
        //    + 4 negative non-status tabs (`Profile` & `Classes`, must yield 0.0% FP)
        let char_origin = (408, 72);
        let char_cases: &[(usize, u8, u16, u16, u16)] = &[
            (0, 100, 5634, 5629, 764),
            (1, 100, 5412, 5280, 742),
            (2, 90, 4210, 4055, 658),
            (3, 86, 3840, 3620, 612),
            (4, 100, 5580, 5495, 756),
            (5, 100, 5634, 5629, 764),
            (6, 95, 4890, 4710, 704),
            (7, 70, 2150, 1980, 512),
        ];
        for (ci, &(job_idx, lvl, craft, ctrl, cp)) in char_cases.iter().enumerate() {
            let bg = StressBackground::ALL[(ci + theme.id() as usize) % 4];
            let p = CharacterParams::doh_status(theme, 1.5, job_idx, lvl, craft, ctrl, cp);
            char_tasks.push(CharacterTask {
                sample_id: format!("{}_char_pos_{}_{}", theme.code(), p.job_code, bg.slug()),
                params: p,
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: char_origin,
            });
        }
        for (ni, &(page, bg)) in [
            (CharacterPageKind::Profile, StressBackground::DarkNight),
            (CharacterPageKind::Profile, StressBackground::SharpSplitBw),
            (CharacterPageKind::Classes, StressBackground::BrightSnow),
            (CharacterPageKind::Classes, StressBackground::HighFreqColor),
        ]
        .iter()
        .enumerate()
        {
            let p = CharacterParams::negative_page(page, theme, 1.5);
            char_tasks.push(CharacterTask {
                sample_id: format!("{}_char_{}_{}_{}", theme.code(), page.slug(), ni, bg.slug()),
                params: p,
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: char_origin,
            });
        }

        // E. WKSMission (`WKSMission.uld`) at 1.5x (1920x1080):
        //    4 positive UIColor[1] + 4 positive WhiteTitle (all 4 stress backgrounds)
        //    + 2 negative narrow 440x302 + 2 negative confusable titles (`当前任务`, `宇宙制作笔记`)
        let mission_origin = (218, 58);
        for &bg in &StressBackground::ALL {
            mission_tasks.push(WksMissionTask {
                sample_id: format!("{}_mission_uicolor1_{}", theme.code(), bg.slug()),
                params: WksMissionParams::positive_uicolor1(theme, 1.5),
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: mission_origin,
            });
            mission_tasks.push(WksMissionTask {
                sample_id: format!("{}_mission_white_{}", theme.code(), bg.slug()),
                params: WksMissionParams::positive_white_title(theme, 1.5),
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: mission_origin,
            });
        }
        for &bg in &[StressBackground::DarkNight, StressBackground::SharpSplitBw] {
            mission_tasks.push(WksMissionTask {
                sample_id: format!("{}_mission_neg_narrow440_{}", theme.code(), bg.slug()),
                params: WksMissionParams::negative_narrow_info(theme, 1.5),
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: mission_origin,
            });
        }
        for &(tag, title, bg) in &[
            ("cur", "当前任务", StressBackground::BrightSnow),
            ("nb", "宇宙制作笔记", StressBackground::HighFreqColor),
        ] {
            mission_tasks.push(WksMissionTask {
                sample_id: format!("{}_mission_neg_{}_{}", theme.code(), tag, bg.slug()),
                params: WksMissionParams::negative_confusable_title(theme, 1.5, title),
                bg,
                frame_w: fw15,
                frame_h: fh15,
                origin_px: mission_origin,
            });
        }
    }

    // Render all Synthesis samples in parallel
    let synth_gts: Vec<SynthesisGroundTruth> = synth_tasks
        .par_iter()
        .map(|task| -> Result<SynthesisGroundTruth> {
            let full_bg = generate_background(task.bg, task.frame_w, task.frame_h);
            let (ww, wh) =
                SynthesisRenderer::pixel_size(task.params.buff_expanded, task.params.ui_scale);
            let win_bg = crop_background(&full_bg, task.origin_px.0, task.origin_px.1, ww, wh);
            let win_img = engine.synthesis.render_window(&win_bg, &task.params);
            let full_frame =
                paste_window_onto_frame(&full_bg, &win_img, task.origin_px.0, task.origin_px.1);
            let rel_path = format!("synthesis/{}.png", task.sample_id);
            full_frame.save(ds_dir.join(&rel_path))?;
            Ok(engine.synthesis.build_ground_truth(
                task.sample_id.clone(),
                rel_path,
                &task.params,
                task.bg,
                task.frame_w,
                task.frame_h,
                task.origin_px,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    // Render all Notebook samples in parallel
    let nb_gts: Vec<NotebookGroundTruth> = nb_tasks
        .par_iter()
        .map(|task| -> Result<NotebookGroundTruth> {
            let full_bg = generate_background(task.bg, task.frame_w, task.frame_h);
            let (ww, wh) = NotebookRenderer::pixel_size(task.params.kind, task.params.ui_scale);
            let win_bg = crop_background(&full_bg, task.origin_px.0, task.origin_px.1, ww, wh);
            let win_img = engine.notebook.render_window(&win_bg, &task.params);
            let full_frame =
                paste_window_onto_frame(&full_bg, &win_img, task.origin_px.0, task.origin_px.1);
            let rel_path = format!("notebooks/{}.png", task.sample_id);
            full_frame.save(ds_dir.join(&rel_path))?;
            Ok(engine.notebook.build_ground_truth(
                task.sample_id.clone(),
                rel_path,
                &task.params,
                task.bg,
                task.frame_w,
                task.frame_h,
                task.origin_px,
                task.adversarial_synth_prior_origin,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    // Render all Character samples in parallel
    let char_gts: Vec<CharacterGroundTruth> = char_tasks
        .par_iter()
        .map(|task| -> Result<CharacterGroundTruth> {
            let full_bg = generate_background(task.bg, task.frame_w, task.frame_h);
            let (ww, wh) = CharacterRenderer::pixel_size(task.params.ui_scale);
            let win_bg = crop_background(&full_bg, task.origin_px.0, task.origin_px.1, ww, wh);
            let win_img = engine.character.render_window(&win_bg, &task.params);
            let full_frame =
                paste_window_onto_frame(&full_bg, &win_img, task.origin_px.0, task.origin_px.1);
            let rel_path = format!("character/{}.png", task.sample_id);
            full_frame.save(ds_dir.join(&rel_path))?;
            Ok(engine.character.build_ground_truth(
                task.sample_id.clone(),
                rel_path,
                &task.params,
                task.bg,
                task.frame_w,
                task.frame_h,
                task.origin_px,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    // Render all WKSMission samples in parallel
    let mission_gts: Vec<WksMissionGroundTruth> = mission_tasks
        .par_iter()
        .map(|task| -> Result<WksMissionGroundTruth> {
            let full_bg = generate_background(task.bg, task.frame_w, task.frame_h);
            let (ww, wh) = WksMissionRenderer::pixel_size(
                task.params.panel_width_log,
                task.params.panel_height_log,
                task.params.ui_scale,
            );
            let win_bg = crop_background(&full_bg, task.origin_px.0, task.origin_px.1, ww, wh);
            let win_img = engine.wks_mission.render_window(&win_bg, &task.params);
            let full_frame =
                paste_window_onto_frame(&full_bg, &win_img, task.origin_px.0, task.origin_px.1);
            let rel_path = format!("wks_mission/{}.png", task.sample_id);
            full_frame.save(ds_dir.join(&rel_path))?;
            Ok(engine.wks_mission.build_ground_truth(
                task.sample_id.clone(),
                rel_path,
                &task.params,
                task.bg,
                task.frame_w,
                task.frame_h,
                task.origin_px,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    let manifest = DatasetManifest {
        version: env!("CARGO_PKG_VERSION").to_string(),
        game_version: engine.reader.game_version().to_string(),
        synthesis_samples: synth_gts,
        notebook_samples: nb_gts,
        character_samples: char_gts,
        wks_mission_samples: mission_gts,
    };
    fs::write(
        ds_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    let wks_cnt = manifest
        .notebook_samples
        .iter()
        .filter(|n| n.kind == NotebookKind::WksRecipeNotebook)
        .count();
    let rec_cnt = manifest.notebook_samples.len() - wks_cnt;
    println!(
        "[dataset] generated {} synthesis + {} WKSRecipeNotebook + {} RecipeNoteBook + {} Character + {} WKSMission frames -> {} ({:.2}s)",
        manifest.synthesis_samples.len(),
        wks_cnt,
        rec_cnt,
        manifest.character_samples.len(),
        manifest.wks_mission_samples.len(),
        ds_dir.display(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = parse_args()?;
    fs::create_dir_all(&cli.out_dir)?;

    let t0 = Instant::now();
    let engine = SynthEngine::open(&cli.game_dir)?;
    println!(
        "[init] opened SqPack {} (game_ver={}) in {:.2}s | ULD leftovers: Synthesis={} WKS={} RecipeNote={} Char={} CharStatus={} CharProf={} CharClass={} WKSMission={}",
        engine.reader.sqpack_dir().display(),
        engine.reader.game_version(),
        t0.elapsed().as_secs_f32(),
        engine.synthesis.uld.total_leftover_bytes(),
        engine.notebook.wks_uld.total_leftover_bytes(),
        engine.notebook.recipe_uld.total_leftover_bytes(),
        engine.character.char_uld.total_leftover_bytes(),
        engine.character.status_uld.total_leftover_bytes(),
        engine.character.profile_uld.total_leftover_bytes(),
        engine.character.class_uld.total_leftover_bytes(),
        engine.wks_mission.uld.total_leftover_bytes(),
    );
    anyhow::ensure!(
        engine.synthesis.uld.total_leftover_bytes() == 0,
        "Synthesis.uld had non-zero leftover bytes!"
    );
    anyhow::ensure!(
        engine.notebook.wks_uld.total_leftover_bytes() == 0,
        "WKSRecipeNotebook.uld had non-zero leftover bytes!"
    );
    anyhow::ensure!(
        engine.notebook.recipe_uld.total_leftover_bytes() == 0,
        "RecipeNoteBook.uld had non-zero leftover bytes!"
    );
    anyhow::ensure!(
        engine.character.char_uld.total_leftover_bytes() == 0
            && engine.character.status_uld.total_leftover_bytes() == 0
            && engine.character.profile_uld.total_leftover_bytes() == 0
            && engine.character.class_uld.total_leftover_bytes() == 0,
        "Character*.uld had non-zero leftover bytes!"
    );
    anyhow::ensure!(
        engine.wks_mission.uld.total_leftover_bytes() == 0,
        "WKSMission.uld had non-zero leftover bytes!"
    );

    // Verify translucent themes T3..T7 achieve authentic ~88-92% upper-window effective opacity
    let mut opacities = Vec::new();
    for theme in [
        UiTheme::ClearBlue,
        UiTheme::ClearWhite,
        UiTheme::ClearGreen,
        UiTheme::ClearBlack,
        UiTheme::ClearPink,
    ] {
        let op = engine
            .synthesis
            .measure_upper_body_effective_opacity(theme, true);
        anyhow::ensure!(
            (0.80..=0.95).contains(&op),
            "{} upper window effective opacity {:.4} outside 0.80..=0.95",
            theme.code(),
            op
        );
        opacities.push(format!("T{}={:.3}", theme.id(), op));
    }
    println!(
        "[opacity] T3..T7 upper-window effective opacity: {}",
        opacities.join(" ")
    );

    if let Some(gt_path) = &cli.compare_gt {
        run_compare_gt(&engine, gt_path, &cli.out_dir)?;
    }

    generate_galleries(&engine, &cli.out_dir)?;

    if !cli.skip_dataset {
        generate_dataset(&engine, &cli)?;
    }

    Ok(())
}
