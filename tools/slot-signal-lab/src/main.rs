#![forbid(unsafe_code)]

mod headless;
mod live;
mod model;
mod recording;
mod sim;
mod theme;
mod ui;

use std::path::PathBuf;

use anyhow::Result;
use craft_sim::DoHJob;
use eframe::egui;

use crate::model::DataSourceMode;
use crate::ui::{LabLaunchOptions, LabState, SlotSignalLabApp};

fn parse_job_arg(s: &str) -> Option<DoHJob> {
    match s.trim().to_ascii_uppercase().as_str() {
        "CRP" | "刻木" | "刻木匠" => Some(DoHJob::Crp),
        "BSM" | "锻铁" | "锻铁匠" => Some(DoHJob::Bsm),
        "ARM" | "铸甲" | "铸甲匠" => Some(DoHJob::Arm),
        "GSM" | "雕金" | "雕金匠" => Some(DoHJob::Gsm),
        "LTW" | "制革" | "制革匠" => Some(DoHJob::Ltw),
        "WVR" | "裁衣" | "裁衣匠" => Some(DoHJob::Wvr),
        "ALC" | "炼金" | "炼金术士" => Some(DoHJob::Alc),
        "CUL" | "烹调" | "烹调师" => Some(DoHJob::Cul),
        _ => None,
    }
}

fn print_help() {
    println!(
        "slot-signal-lab — FFXIV 热键栏槽位视觉信号调试示波器\n\
         \n\
         用法:\n\
         \tslot-signal-lab [选项]\n\
         \n\
         选项:\n\
         \t--sim                   内置多阶段模拟演示模式（无需打开 FFXIV）\n\
         \t--replay <file.jsonl>   离线回放指定 .jsonl 信号录制文件\n\
         \t--render-preview <dir>  严格无头导出浅色与深色验收截图 PNG（不弹窗）\n\
         \t--output <file.jsonl>   指定录制输出路径（默认写入系统临时目录）\n\
         \t--job <CRP|...|CUL>     指定初始生产职业（默认按配置或裁衣匠）\n\
         \t--interval-ms <50..500> 采样间隔毫秒（默认 100）\n\
         \t--light / --dark        初始浅色（默认）或深色主题\n\
         \t-h, --help              显示此帮助信息"
    );
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let mut args = std::env::args().skip(1);
    let mut render_preview_dir: Option<PathBuf> = None;
    let mut opts = LabLaunchOptions::default();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--sim" => {
                opts.mode = DataSourceMode::Sim;
            }
            "--replay" => {
                let path = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--replay 需要指定 .jsonl 文件路径"))?;
                opts.mode = DataSourceMode::Replay;
                opts.replay_path = Some(PathBuf::from(path));
            }
            "--render-preview" => {
                let dir = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--render-preview 需要指定输出目录"))?;
                render_preview_dir = Some(PathBuf::from(dir));
            }
            "--output" => {
                let path = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--output 需要指定 .jsonl 输出路径"))?;
                opts.output_path = Some(PathBuf::from(path));
            }
            "--job" => {
                let raw = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--job 需要指定职业代码，如 WVR"))?;
                opts.initial_job = parse_job_arg(&raw)
                    .ok_or_else(|| anyhow::anyhow!("无法识别职业参数: {raw}"))?;
                opts.job_explicit = true;
            }
            "--interval-ms" => {
                let raw = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--interval-ms 需要整数毫秒值"))?;
                let ms: u64 = raw.parse()?;
                opts.interval_ms = ms.clamp(50, 500);
            }
            "--dark" => opts.dark_mode = true,
            "--light" => opts.dark_mode = false,
            other => {
                anyhow::bail!("未知参数: {other}（使用 --help 查看用法）");
            }
        }
    }

    if let Some(out_dir) = render_preview_dir {
        let written = headless::render_preview_pair(&out_dir)?;
        for path in written {
            println!("{}", path.display());
        }
        return Ok(());
    }

    let state = LabState::new(opts);
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("slot-signal-lab · 热键栏视觉信号示波器")
            .with_inner_size([1440.0, 920.0])
            .with_min_inner_size([1080.0, 720.0]),
        ..Default::default()
    };

    eframe::run_native(
        "slot-signal-lab",
        native_options,
        Box::new(move |cc| {
            theme::setup_fonts(&cc.egui_ctx);
            theme::apply_theme(&cc.egui_ctx, state.dark_mode);
            Ok(Box::new(SlotSignalLabApp::new(state)))
        }),
    )
    .map_err(|err| anyhow::anyhow!("eframe 启动失败: {err}"))?;

    Ok(())
}
