// Prevent an extra console window on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app_meta;
mod atomic_io;
mod changelog;
mod chart;
mod config;
mod icon_cache;
mod local_api_bridge;
mod overlay_builders;
mod render_audit;
mod runtime;
mod sim_sandbox;
mod state;
mod theme;
mod ui;

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use eframe::egui;
use ffprofile::default_data_locator;
use platform::default_overlay_backend_with_config;
use rl_models::{APP_MAX_ABI, ModelManager};
use telemetry::{HistoryDb, resolve_history_db_path};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use updater::{BuildIdentity, UpdateChannel, UpdateCheckOutcome, Updater, cleanup_old_binary};

use crate::app_meta::{
    CN_LATEST_URL, app_platform_host_config, app_updater_config, current_build_identity,
};
use crate::atomic_io::{AtomicTempFile, DEFAULT_PERSIST_ATTEMPTS, DEFAULT_PERSIST_BACKOFF};

use crate::config::ThemeMode;
use crate::sim_sandbox::SimScene;
use crate::state::AppState;
use crate::theme::apply_theme;

#[derive(Debug, Clone, PartialEq, Eq)]
enum CliAction {
    RunGui {
        cleanup_old: Option<PathBuf>,
        updated_from: Option<String>,
        sim_mode: bool,
        sim_scene: SimScene,
    },
    PrintHelp,
    PrintVersion,
    CheckUpdate {
        channel: UpdateChannel,
    },
    SelfCheck,
    CleanupOnly(PathBuf),
    RenderAudit(PathBuf),
    RenderSimQa(PathBuf),
    RenderUxQa(PathBuf),
    ExportJsonl {
        out: Option<PathBuf>,
        days: Option<u32>,
        db: Option<PathBuf>,
    },
}

fn parse_cli_args<I: IntoIterator<Item = String>>(args: I) -> Result<CliAction, String> {
    let list: Vec<String> = args.into_iter().collect();
    let mut i = 0;
    let mut cleanup_old: Option<PathBuf> = None;
    let mut updated_from: Option<String> = None;
    let mut exit_after_cleanup = false;
    let mut sim_mode = false;
    let mut sim_scene = SimScene::Live;

    while i < list.len() {
        let arg = list[i].as_str();
        if let Some(val) = arg.strip_prefix("--sim-scene=") {
            sim_scene = SimScene::from_cli(val)?;
            sim_mode = true;
            i += 1;
            continue;
        }
        match arg {
            "--help" | "-h" => return Ok(CliAction::PrintHelp),
            "--version" | "-V" => return Ok(CliAction::PrintVersion),
            "--self-check" => return Ok(CliAction::SelfCheck),
            "--sim" => {
                sim_mode = true;
            }
            "--sim-scene" => {
                let val = list.get(i + 1).ok_or_else(|| {
                    "--sim-scene 需要提供场景参数 (live|idle|complete|broken|missing-hotbar)"
                        .to_string()
                })?;
                sim_scene = SimScene::from_cli(val)?;
                sim_mode = true;
                i += 1;
            }
            "--render-audit" => {
                let dir = list
                    .get(i + 1)
                    .ok_or_else(|| "--render-audit 需要提供输出目录参数".to_string())?;
                return Ok(CliAction::RenderAudit(PathBuf::from(dir)));
            }
            "--render-qa" | "--render-sim-qa" => {
                let dir = list
                    .get(i + 1)
                    .ok_or_else(|| format!("{arg} 需要提供输出目录参数"))?;
                return Ok(CliAction::RenderSimQa(PathBuf::from(dir)));
            }
            "--render-ux-qa" => {
                let dir = list
                    .get(i + 1)
                    .ok_or_else(|| "--render-ux-qa 需要提供输出目录参数".to_string())?;
                return Ok(CliAction::RenderUxQa(PathBuf::from(dir)));
            }
            "export-jsonl" => {
                let mut out: Option<PathBuf> = None;
                let mut days: Option<u32> = None;
                let mut db: Option<PathBuf> = None;
                let mut j = i + 1;
                while j < list.len() {
                    match list[j].as_str() {
                        "--out" | "-o" => {
                            let val = list
                                .get(j + 1)
                                .ok_or_else(|| "--out 需要提供输出文件路径".to_string())?;
                            out = Some(PathBuf::from(val));
                            j += 2;
                        }
                        "--days" => {
                            let val = list
                                .get(j + 1)
                                .ok_or_else(|| "--days 需要提供正整数天数".to_string())?;
                            let parsed = val
                                .parse::<u32>()
                                .map_err(|_| format!("无效的天数参数: {val}"))?;
                            days = Some(parsed);
                            j += 2;
                        }
                        "--db" => {
                            let val = list
                                .get(j + 1)
                                .ok_or_else(|| "--db 需要提供 SQLite 路径".to_string())?;
                            db = Some(PathBuf::from(val));
                            j += 2;
                        }
                        other => return Err(format!("export-jsonl 未知参数: {other}")),
                    }
                }
                return Ok(CliAction::ExportJsonl { out, days, db });
            }
            "--check-update" => {
                let mut channel = UpdateChannel::Stable;
                if i + 2 < list.len() && list[i + 1] == "--channel" {
                    channel = match list[i + 2].as_str() {
                        "stable" => UpdateChannel::Stable,
                        "dev" | "nightly" => UpdateChannel::Dev,
                        other => return Err(format!("未知更新通道: {other}")),
                    };
                }
                return Ok(CliAction::CheckUpdate { channel });
            }
            "--cleanup-old-binary" => {
                let val = list
                    .get(i + 1)
                    .ok_or_else(|| "--cleanup-old-binary 需要提供路径参数".to_string())?;
                cleanup_old = Some(PathBuf::from(val));
                i += 1;
            }
            "--exit-after-cleanup" => {
                exit_after_cleanup = true;
            }
            "--updated-from" => {
                let val = list
                    .get(i + 1)
                    .ok_or_else(|| "--updated-from 需要提供版本参数".to_string())?;
                updated_from = Some(val.clone());
                i += 1;
            }
            other => return Err(format!("未知命令行参数: {other}")),
        }
        i += 1;
    }

    if exit_after_cleanup {
        let path = cleanup_old
            .ok_or_else(|| "--exit-after-cleanup 必须配合 --cleanup-old-binary 使用".to_string())?;
        return Ok(CliAction::CleanupOnly(path));
    }

    Ok(CliAction::RunGui {
        cleanup_old,
        updated_from,
        sim_mode,
        sim_scene,
    })
}

fn format_help_text() -> String {
    let ver = current_build_identity().version;
    format!(
        "\
icexiv-craft-helper {ver}
Pure-Rust 100% external read-only FFXIV RL crafting assistant

USAGE:
  icexiv-craft-helper [OPTIONS]
  icexiv-craft-helper export-jsonl [--out <path>] [--days <N>] [--db <path>]

OPTIONS:
  -h, --help
      显示此帮助信息并退出
  -V, --version
      显示版本、构建通道与更新端点信息
  --sim
      启动纯本地交互式 UI 调试沙盒模式（无需启动 FF14；复用真实 SH-Det 求解器与
      CN 7.55 球表模拟器，隔离内存 SQLite 历史库，绝不写回用户 config.json / history.db，
      且禁用一切真实遥测网络上传）
  --sim-scene <live|idle|complete|broken|missing-hotbar>
      指定 --sim 启动时的初始场景预设（默认: live）
        live            制作中（高难水道部件中盘，带真实历史曲线与球色点）
        idle            待机等待制作界面态
        complete        100% 满品终态
        broken          耐久归零炸炉终态
        missing-hotbar  模拟 Hero 推荐技能未放置快捷栏告警态
  --self-check
      无头自检（平台后端、浮层渲染器、本地模型库与自动更新配置）
  --check-update [--channel <stable|dev>]
      检查上游更新清单（默认 stable）
  --render-audit <out_dir>
      无头软件渲染核心页面 QA 截图（不弹出窗口）
  --render-qa <out_dir>
      无头软件渲染 --sim 沙盒与正常模式对比 QA 截图（不弹出窗口）

SUBCOMMANDS:
  export-jsonl [--out <path>] [--days <N>] [--db <path>]
      从本地 history.db 导出零 PII JSONL 制作记录（默认输出至 stdout）"
    )
}

fn format_version_banner(identity: &BuildIdentity) -> String {
    let short_commit = crate::app_meta::identity_commit_short(identity);
    let mut out = format!(
        "{}\nChannel: {} / {}\nUI shell: egui (eframe)\nICXV max ABI: v{}\nUpdate endpoint: {}",
        crate::app_meta::format_cli_version_line(&identity.version, short_commit.as_deref()),
        identity.channel.label(),
        identity.distribution.label(),
        APP_MAX_ABI,
        CN_LATEST_URL,
    );
    if let Some(build) = identity.build {
        out.push_str(&format!("\nbuild: #{build}"));
        if let Some(attempt) = identity.attempt {
            out.push_str(&format!(" (attempt {attempt})"));
        }
    }
    if let Some(commit) = &identity.commit {
        out.push_str(&format!("\ncommit: {commit}"));
    }
    if let Some(published_at) = &identity.published_at {
        out.push_str(&format!("\nbuilt_at: {published_at}"));
    }
    out
}

fn run_headless_self_check() -> Result<String, String> {
    let identity = current_build_identity();
    let locator = default_data_locator();
    let cfg_dirs = locator.locate_config_dirs(None);
    let overlay = default_overlay_backend_with_config(app_platform_host_config());
    let overlay_status = overlay.status();
    overlay.shutdown();

    let mgr = ModelManager::with_defaults().map_err(|e| e.to_string())?;
    let local_dev_models = mgr.discover_local_dev_models();

    Ok(format!(
        "icexiv-craft-helper self-check OK\n  version: {} ({})\n  ui_shell: egui (eframe)\n  icxv_max_abi: v{}\n  overlay_backend: {} (enabled={}, connected={})\n  ffxiv_config_dirs_found: {}\n  local_dev_models_found: {}\n  local_api_default_port: {} (disabled by default)",
        identity.version,
        identity.distribution.label(),
        APP_MAX_ABI,
        overlay_status.backend,
        overlay_status.enabled,
        overlay_status.connected,
        cfg_dirs.len(),
        local_dev_models.len(),
        local_api::DEFAULT_LOCAL_API_PORT,
    ))
}

fn run_export_jsonl(
    out: Option<&std::path::Path>,
    days: Option<u32>,
    db_override: Option<&std::path::Path>,
) -> Result<usize, String> {
    let db_path = resolve_history_db_path(db_override);
    let db = HistoryDb::open(&db_path).map_err(|e| e.to_string())?;
    if let Some(out_path) = out {
        let parent = out_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let mut tmp = AtomicTempFile::new_in(parent, "export-jsonl").map_err(|e| e.to_string())?;
        let count = {
            let file = tmp.as_file_mut().map_err(|e| e.to_string())?;
            let mut writer = io::BufWriter::new(file);
            let count = db
                .export_jsonl(days, None, &mut writer)
                .map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
            count
        };
        tmp.sync_all().map_err(|e| e.to_string())?;
        tmp.persist_with_retry(out_path, DEFAULT_PERSIST_ATTEMPTS, DEFAULT_PERSIST_BACKOFF)
            .map_err(|e| e.to_string())?;
        Ok(count)
    } else {
        let stdout = io::stdout();
        let mut handle = io::BufWriter::new(stdout.lock());
        db.export_jsonl(days, None, &mut handle)
            .map_err(|e| e.to_string())
    }
}

/// Maximum size of a single application log file before rotation (2 MiB).
const LOG_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Maximum number of log files retained (active `.log` + `.log.1` + `.log.2` = 3 files total).
const LOG_MAX_FILES: usize = 3;

fn default_log_file_path() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("icexiv-craft-helper")
        .join("logs")
        .join("icexiv-craft-helper.log")
}

/// Pure-std bounded rotating file writer keeping at most `max_files` files (active file plus
/// `max_files - 1` rotated `.1`, `.2`, ... backups), rotating cleanly when writing would exceed
/// `max_bytes`.
struct RotatingFileWriter {
    base_path: PathBuf,
    max_bytes: u64,
    max_files: usize,
    current_size: u64,
    file: Option<File>,
}

impl RotatingFileWriter {
    fn new(base_path: PathBuf, max_bytes: u64, max_files: usize) -> io::Result<Self> {
        if let Some(parent) = base_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&base_path)?;
        let current_size = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            base_path,
            max_bytes: max_bytes.max(1),
            max_files: max_files.max(1),
            current_size,
            file: Some(file),
        })
    }

    fn rotated_path(base_path: &Path, index: usize) -> PathBuf {
        let mut name = base_path.as_os_str().to_os_string();
        name.push(format!(".{index}"));
        PathBuf::from(name)
    }

    fn rotate(&mut self) -> io::Result<()> {
        // Explicitly close the active file handle before renaming (required on Windows).
        if let Some(mut f) = self.file.take() {
            let _ = f.flush();
        }
        let max_backups = self.max_files.saturating_sub(1);
        if max_backups > 0 {
            let oldest = Self::rotated_path(&self.base_path, max_backups);
            if oldest.exists() {
                let _ = fs::remove_file(&oldest);
            }
            for idx in (1..max_backups).rev() {
                let src = Self::rotated_path(&self.base_path, idx);
                let dst = Self::rotated_path(&self.base_path, idx + 1);
                if src.exists() {
                    let _ = fs::rename(&src, &dst);
                }
            }
            if self.base_path.exists() {
                let first_backup = Self::rotated_path(&self.base_path, 1);
                let _ = fs::rename(&self.base_path, &first_backup);
            }
        }
        let fresh = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.base_path)?;
        self.file = Some(fresh);
        self.current_size = 0;
        Ok(())
    }
}

impl Write for RotatingFileWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.current_size > 0
            && self.current_size.saturating_add(buf.len() as u64) > self.max_bytes
        {
            self.rotate()?;
        }
        if self.file.is_none() {
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.base_path)?;
            self.current_size = file.metadata().map(|m| m.len()).unwrap_or(0);
            self.file = Some(file);
        }
        let written = self
            .file
            .as_mut()
            .expect("rotating log file handle open")
            .write(buf)?;
        self.current_size = self.current_size.saturating_add(written as u64);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(file) = self.file.as_mut() {
            file.flush()?;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct RotatingLogMakeWriter {
    inner: Arc<Mutex<RotatingFileWriter>>,
}

struct LockedRotatingLogWriter<'a> {
    guard: MutexGuard<'a, RotatingFileWriter>,
}

impl Write for LockedRotatingLogWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.guard.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.guard.flush()
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for RotatingLogMakeWriter {
    type Writer = LockedRotatingLogWriter<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        LockedRotatingLogWriter { guard }
    }
}

fn init_gui_logging(sim_mode: bool) {
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));

    if !sim_mode && !crate::config::is_cargo_test_process() {
        let log_path = default_log_file_path();
        match RotatingFileWriter::new(log_path.clone(), LOG_MAX_FILE_BYTES, LOG_MAX_FILES) {
            Ok(writer) => {
                let make_writer = RotatingLogMakeWriter {
                    inner: Arc::new(Mutex::new(writer)),
                };
                let stderr_layer = tracing_subscriber::fmt::layer().with_writer(io::stderr);
                let file_layer = tracing_subscriber::fmt::layer()
                    .with_ansi(false)
                    .with_writer(make_writer);
                let _ = tracing_subscriber::registry()
                    .with(env_filter)
                    .with(stderr_layer)
                    .with(file_layer)
                    .try_init();
                return;
            }
            Err(err) => {
                let _ = tracing_subscriber::fmt()
                    .with_env_filter(env_filter)
                    .try_init();
                tracing::warn!(
                    path = %log_path.display(),
                    error = %err,
                    "failed to initialize rotating file logger; continuing with stderr logging only"
                );
                return;
            }
        }
    }

    let _ = tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .try_init();
}

pub(crate) const APP_ICON_PNG: &[u8] = include_bytes!("../assets/icexiv-craft-helper.png");

/// Decode the embedded application PNG into an `egui::IconData` for the native window/taskbar icon.
fn load_app_icon() -> egui::IconData {
    let decoded = image::load_from_memory_with_format(APP_ICON_PNG, image::ImageFormat::Png)
        .expect("embedded icexiv-craft-helper app icon must be a valid PNG")
        .into_rgba8();
    let (width, height) = decoded.dimensions();
    egui::IconData {
        rgba: decoded.into_raw(),
        width,
        height,
    }
}

/// Wayland/Hyprland anti-ANR `eframe::NativeOptions`:
/// - `vsync: false` prevents `eglSwapBuffers` from blocking `xdg_wm_base.ping` on hidden workspaces.
/// - Explicit `app_id = "icexiv-craft-helper"` and clean window title `"icexiv-craft-helper"`.
#[cfg(test)]
fn build_native_options() -> eframe::NativeOptions {
    build_native_options_for_mode(false)
}

fn build_native_options_for_mode(sim_mode: bool) -> eframe::NativeOptions {
    let title = if sim_mode {
        "icexiv-craft-helper [SIM 沙盒]"
    } else {
        "icexiv-craft-helper"
    };
    eframe::NativeOptions {
        vsync: false,
        viewport: egui::ViewportBuilder::default()
            .with_app_id("icexiv-craft-helper")
            .with_title(title)
            .with_icon(load_app_icon())
            .with_inner_size([1180.0, 820.0])
            .with_min_inner_size([800.0, 640.0]),
        ..Default::default()
    }
}

#[cfg(not(test))]
const UPDATE_EXIT_WATCHDOG_MS: u64 = 1_500;

fn spawn_update_exit_watchdog() {
    #[cfg(not(test))]
    {
        let _ = std::thread::Builder::new()
            .name("icexiv-update-exit-watchdog".to_string())
            .spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(UPDATE_EXIT_WATCHDOG_MS));
                std::process::exit(0);
            });
    }
}

struct DesktopApp {
    state: AppState,
    last_theme: ThemeMode,
    last_ui_zoom: f32,
    last_ui_font_family: Option<String>,
    exit_for_update_dispatched: bool,
}

impl DesktopApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        updated_from: Option<String>,
        sim_mode: bool,
        sim_scene: SimScene,
    ) -> Self {
        let mut state = if sim_mode {
            AppState::new_for_sim(sim_scene)
        } else {
            AppState::new_for_gui(updated_from)
        };
        let last_ui_font_family = state.config.ui_font_family.clone();
        theme::apply_fonts(&cc.egui_ctx, last_ui_font_family.as_deref());
        state.set_egui_ctx(cc.egui_ctx.clone());
        let last_theme = state.config.theme_mode;
        apply_theme(&cc.egui_ctx, last_theme);
        let last_ui_zoom = config::sanitize_ui_zoom(state.config.ui_zoom);
        cc.egui_ctx.set_zoom_factor(last_ui_zoom);
        Self {
            state,
            last_theme,
            last_ui_zoom,
            last_ui_font_family,
            exit_for_update_dispatched: false,
        }
    }

    fn dispatch_update_exit_if_needed(&mut self, ctx: &egui::Context) -> bool {
        if !self.state.should_exit_for_update {
            return false;
        }
        if !self.exit_for_update_dispatched {
            self.exit_for_update_dispatched = true;
            // Arm the fallback watchdog before any teardown so an unexpected hang can never
            // leave the old process stuck alive after the new version was launched.
            spawn_update_exit_watchdog();
            self.state.prepare_for_exit();
            // Do NOT send `ViewportCommand::Visible(false)` here: on Windows `ShowWindow(SW_HIDE)`
            // suppresses subsequent `WM_PAINT` redraws so `ViewportCommand::Close` is never processed
            // cleanly on the next frame.
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            ctx.request_repaint();
        }
        true
    }

    fn cancel_close_if_applying(&mut self, ctx: &egui::Context) -> bool {
        if !self.state.should_exit_for_update
            && matches!(
                self.state.updater_state,
                crate::state::UpdaterUiState::Applying { .. }
            )
            && ctx.input(|i| i.viewport().close_requested())
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.state.set_notice("正在替换程序，请稍候…");
            return true;
        }
        false
    }
}

impl eframe::App for DesktopApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.state
            .sync_system_theme(ctx.system_theme().map(|t| t == egui::Theme::Dark));
        self.state.poll_live_updates(ctx);
        self.state.poll_icon_updates(ctx);
        if self.state.config.theme_mode != self.last_theme {
            self.last_theme = self.state.config.theme_mode;
            apply_theme(ctx, self.last_theme);
        }
        let target_zoom = config::sanitize_ui_zoom(self.state.config.ui_zoom);
        if (target_zoom - self.last_ui_zoom).abs() > 1e-4 {
            self.last_ui_zoom = target_zoom;
            ctx.set_zoom_factor(target_zoom);
        }
        if self.state.config.ui_font_family != self.last_ui_font_family {
            self.last_ui_font_family = self.state.config.ui_font_family.clone();
            theme::apply_fonts(ctx, self.last_ui_font_family.as_deref());
        }
        if self.dispatch_update_exit_if_needed(ctx) {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label("正在重启至新版本…");
                });
            });
            return;
        }
        let _ = self.cancel_close_if_applying(ctx);
        ui::show(ctx, &mut self.state);
        let _ = self.dispatch_update_exit_if_needed(ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.state.prepare_for_exit();
    }
}

#[cfg(all(target_os = "windows", not(debug_assertions)))]
fn attach_parent_console_if_needed() {
    use windows::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

fn main() {
    #[cfg(target_os = "windows")]
    {
        platform::windows::ensure_per_monitor_v2_dpi_awareness();
        platform::windows::disable_process_eco_qos();
    }

    let action = match parse_cli_args(std::env::args().skip(1)) {
        Ok(act) => act,
        Err(err) => {
            #[cfg(all(target_os = "windows", not(debug_assertions)))]
            attach_parent_console_if_needed();
            eprintln!("error: {err}");
            std::process::exit(2);
        }
    };

    #[cfg(all(target_os = "windows", not(debug_assertions)))]
    if !matches!(action, CliAction::RunGui { .. }) {
        attach_parent_console_if_needed();
    }

    match action {
        CliAction::PrintHelp => {
            println!("{}", format_help_text());
        }
        CliAction::PrintVersion => {
            println!("{}", format_version_banner(&current_build_identity()));
        }
        CliAction::SelfCheck => match run_headless_self_check() {
            Ok(report) => println!("{report}"),
            Err(err) => {
                eprintln!("self-check failed: {err}");
                std::process::exit(1);
            }
        },
        CliAction::CleanupOnly(path) => match cleanup_old_binary(&path) {
            Ok(removed) => println!("cleanup_old_binary: removed={removed}"),
            Err(err) => {
                eprintln!("cleanup failed: {err}");
                std::process::exit(1);
            }
        },
        CliAction::RenderAudit(out_dir) => match render_audit::run_render_audit(&out_dir) {
            Ok(files) => {
                println!("render-audit OK ({} PNGs):", files.len());
                for f in files {
                    println!("  {}", f.display());
                }
            }
            Err(err) => {
                eprintln!("render-audit failed: {err}");
                std::process::exit(1);
            }
        },
        CliAction::RenderSimQa(out_dir) => match render_audit::run_sim_qa(&out_dir) {
            Ok(files) => {
                println!("render-qa OK ({} PNGs):", files.len());
                for f in files {
                    println!("  {}", f.display());
                }
            }
            Err(err) => {
                eprintln!("render-qa failed: {err}");
                std::process::exit(1);
            }
        },
        CliAction::RenderUxQa(out_dir) => match render_audit::run_ux_qa_screenshots(&out_dir) {
            Ok(files) => {
                println!("render-ux-qa OK ({} PNGs):", files.len());
                for f in files {
                    println!("  {}", f.display());
                }
            }
            Err(err) => {
                eprintln!("render-ux-qa failed: {err}");
                std::process::exit(1);
            }
        },
        CliAction::ExportJsonl { out, days, db } => {
            match run_export_jsonl(out.as_deref(), days, db.as_deref()) {
                Ok(count) => {
                    if let Some(path) = out {
                        println!(
                            "export-jsonl OK: exported {count} zero-PII sessions to {}",
                            path.display()
                        );
                    }
                }
                Err(err) => {
                    eprintln!("export-jsonl failed: {err}");
                    std::process::exit(1);
                }
            }
        }
        CliAction::CheckUpdate { channel } => {
            match Updater::new(app_updater_config(false)).and_then(|u| u.check_for_updates(channel))
            {
                Ok(UpdateCheckOutcome::UpToDate { current_version }) => {
                    println!("icexiv-craft-helper {current_version} 已是最新。");
                }
                Ok(UpdateCheckOutcome::UnpublishedChannel(ch)) => {
                    println!("{}通道尚未发布版本。", ch.label());
                }
                Ok(UpdateCheckOutcome::Available(avail)) => {
                    println!(
                        "发现新版本: {} ({}, 来源: {})\n{}",
                        avail.release.display_version(),
                        avail.asset.filename,
                        avail.manifest_source.label(),
                        avail.release.release_notes
                    );
                }
                Ok(UpdateCheckOutcome::ManualUpdateOnly { release, reason }) => {
                    println!(
                        "发现新版本 {}：{}",
                        release.display_version(),
                        reason.message()
                    );
                }
                Err(err) => {
                    eprintln!("检查更新失败: {err}");
                    std::process::exit(1);
                }
            }
        }
        CliAction::RunGui {
            cleanup_old,
            updated_from,
            sim_mode,
            sim_scene,
        } => {
            init_gui_logging(sim_mode);

            if !sim_mode && let Some(old_path) = cleanup_old {
                let _ = std::thread::Builder::new()
                    .name("icexiv-cleanup-old-bin".to_string())
                    .spawn(move || match cleanup_old_binary(&old_path) {
                        Ok(removed) => {
                            tracing::info!(
                                path = %old_path.display(),
                                removed,
                                "background cleanup_old_binary completed"
                            );
                        }
                        Err(err) => {
                            tracing::warn!(
                                path = %old_path.display(),
                                error = %err,
                                "background cleanup_old_binary failed"
                            );
                        }
                    });
            }

            let options = build_native_options_for_mode(sim_mode);
            let app_name = if sim_mode {
                "icexiv-craft-helper [SIM 沙盒]"
            } else {
                "icexiv-craft-helper"
            };
            if let Err(err) = eframe::run_native(
                app_name,
                options,
                Box::new(move |cc| {
                    Ok(Box::new(DesktopApp::new(
                        cc,
                        updated_from,
                        sim_mode,
                        sim_scene,
                    )))
                }),
            ) {
                eprintln!("GUI error: {err}");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::config::{AppConfig, OverlayPresetMode, ThemeMode};
    use crate::runtime::{
        CharacterStatsDebouncer, LiveCopilotPipeline, SharedWorkerConfig,
        validate_character_stats_for_level, validate_character_stats_sanity,
    };
    use crate::state::{Message, NavPage};
    use craft_rl::SpeedPreferenceMode;
    use craft_sim::{
        CraftCondition, CraftSessionOutcome, CrafterProfile, DoHJob, ExpertAction,
        damaged_waterway_component_preset,
    };
    use ffprofile::GeometryCalibration;
    use local_api::{LocalApiServer, http_get_raw};
    use vision::{
        CharacterStatsReading, HotbarGcdReading, ObservedCraftingBuffs, SynthesisObservation,
        SynthesisWindowRois, ValuePair,
    };

    #[test]
    fn cli_arg_parsing_covers_all_headless_flags() {
        assert_eq!(
            parse_cli_args(["--version".to_string()]).expect("version"),
            CliAction::PrintVersion
        );
        assert_eq!(
            parse_cli_args(["--self-check".to_string()]).expect("self-check"),
            CliAction::SelfCheck
        );
        assert_eq!(
            parse_cli_args(["--render-audit".to_string(), "/tmp/qa".to_string()])
                .expect("render-audit"),
            CliAction::RenderAudit(PathBuf::from("/tmp/qa"))
        );
        assert_eq!(
            parse_cli_args([
                "--check-update".to_string(),
                "--channel".to_string(),
                "dev".to_string(),
            ])
            .expect("check-update"),
            CliAction::CheckUpdate {
                channel: UpdateChannel::Dev,
            }
        );
        assert_eq!(
            parse_cli_args([
                "--cleanup-old-binary".to_string(),
                "/tmp/icexiv-craft-helper.old.exe".to_string(),
                "--exit-after-cleanup".to_string(),
            ])
            .expect("cleanup"),
            CliAction::CleanupOnly(PathBuf::from("/tmp/icexiv-craft-helper.old.exe"))
        );
        assert_eq!(
            parse_cli_args([
                "export-jsonl".to_string(),
                "--out".to_string(),
                "/tmp/out.jsonl".to_string(),
                "--days".to_string(),
                "30".to_string(),
            ])
            .expect("export-jsonl"),
            CliAction::ExportJsonl {
                out: Some(PathBuf::from("/tmp/out.jsonl")),
                days: Some(30),
                db: None,
            }
        );
        assert_eq!(
            parse_cli_args(["--help".to_string()]).expect("help"),
            CliAction::PrintHelp
        );
        assert_eq!(
            parse_cli_args(["-h".to_string()]).expect("short help"),
            CliAction::PrintHelp
        );
        assert_eq!(
            parse_cli_args(["--sim".to_string()]).expect("sim default"),
            CliAction::RunGui {
                cleanup_old: None,
                updated_from: None,
                sim_mode: true,
                sim_scene: SimScene::Live,
            }
        );
        assert_eq!(
            parse_cli_args([
                "--sim".to_string(),
                "--sim-scene".to_string(),
                "missing-hotbar".to_string(),
            ])
            .expect("sim missing-hotbar"),
            CliAction::RunGui {
                cleanup_old: None,
                updated_from: None,
                sim_mode: true,
                sim_scene: SimScene::MissingHotbar,
            }
        );
        assert_eq!(
            parse_cli_args(["--sim-scene=broken".to_string()]).expect("sim-scene="),
            CliAction::RunGui {
                cleanup_old: None,
                updated_from: None,
                sim_mode: true,
                sim_scene: SimScene::Broken,
            }
        );
        assert_eq!(
            parse_cli_args(["--render-qa".to_string(), "/tmp/sim-qa".to_string()])
                .expect("render-qa"),
            CliAction::RenderSimQa(PathBuf::from("/tmp/sim-qa"))
        );
        assert!(
            parse_cli_args(["--sim-scene".to_string(), "invalid-scene".to_string()]).is_err(),
            "unknown --sim-scene must return error"
        );
        let help = format_help_text();
        assert!(help.contains("--sim"));
        assert!(help.contains("--sim-scene"));
        assert!(help.contains("missing-hotbar"));
    }

    #[test]
    fn headless_self_check_succeeds_without_display() {
        let report = run_headless_self_check().expect("self check");
        assert!(report.contains("icexiv-craft-helper self-check OK"));
        assert!(report.contains("enabled=false, connected=false"));
    }

    #[test]
    fn version_banner_advertises_craft_helper_and_endpoint() {
        let banner = format_version_banner(&current_build_identity());
        assert!(banner.contains("icexiv-craft-helper "));
        assert!(banner.contains("https://icexiv.top/downloads/icexiv-craft-helper.json"));
    }

    #[test]
    fn app_icon_decodes_clean_rgba_with_alpha_channel() {
        let icon = load_app_icon();
        assert_eq!(icon.width, 256);
        assert_eq!(icon.height, 256);
        assert_eq!(
            icon.rgba.len(),
            (icon.width as usize) * (icon.height as usize) * 4
        );

        let total_pixels = (icon.width as usize) * (icon.height as usize);
        let mut opaque_or_visible = 0usize;
        let mut transparent = 0usize;
        let mut has_color_variance = false;
        let (pixels, remainder) = icon.rgba.as_chunks::<4>();
        assert!(remainder.is_empty());
        for px in pixels {
            if px[3] > 0 {
                opaque_or_visible += 1;
                if px[0] != px[2] {
                    has_color_variance = true;
                }
            } else {
                transparent += 1;
            }
        }
        assert!(
            opaque_or_visible > total_pixels / 5,
            "icon must not be empty or nearly transparent (visible={opaque_or_visible}/{total_pixels})"
        );
        assert!(
            transparent > total_pixels / 10,
            "icon must preserve transparent background (transparent={transparent}/{total_pixels})"
        );
        assert!(
            has_color_variance,
            "icon must contain expected colored artwork"
        );
        // Corners should remain transparent so no square backdrop bleeds through.
        let corner_alpha = |x: usize, y: usize| icon.rgba[(y * icon.width as usize + x) * 4 + 3];
        assert_eq!(corner_alpha(0, 0), 0);
        assert_eq!(corner_alpha(255, 0), 0);
        assert_eq!(corner_alpha(0, 255), 0);
        assert_eq!(corner_alpha(255, 255), 0);
    }

    #[test]
    fn native_options_prevent_wayland_anr() {
        let opts = build_native_options();
        assert!(!opts.vsync, "Wayland anti-ANR requires vsync = false");
        assert_eq!(opts.viewport.app_id.as_deref(), Some("icexiv-craft-helper"));
        assert_eq!(opts.viewport.title.as_deref(), Some("icexiv-craft-helper"));
        let icon = opts
            .viewport
            .icon
            .as_ref()
            .expect("viewport must attach embedded app icon");
        assert_eq!((icon.width, icon.height), (256, 256));
        assert_eq!(icon.rgba.len(), 256 * 256 * 4);
    }

    #[test]
    fn app_state_new_has_zero_hardcoded_demo_craft_data() {
        let state = AppState::new_isolated(None);
        assert!(!state.live.is_crafting);
        assert!(state.live.recipe_name.is_empty());
        assert!(state.live.recommendations.is_empty());
        assert!(state.live_points.is_empty());
        assert_eq!(NavPage::ALL.len(), 2);
        assert_eq!(NavPage::ALL, [NavPage::Live, NavPage::Settings]);
    }

    #[test]
    fn theme_and_overlay_preset_persist_and_sync() {
        let tmp = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_cfg_test_{}.json",
            std::process::id()
        ));
        let mut cfg = AppConfig::default();
        assert_eq!(cfg.theme_mode, ThemeMode::Light);
        assert_eq!(cfg.overlay_preset, OverlayPresetMode::Clean);
        assert!(
            !cfg.chart_show_durability && !cfg.chart_show_cp,
            "chart durability% and CP% overlays must default to false"
        );
        assert!(cfg.history_enabled);
        assert_eq!(cfg.history_max_days, None);
        assert_eq!(cfg.history_max_mb, Some(50));

        cfg.theme_mode = ThemeMode::Dark;
        cfg.overlay_preset = OverlayPresetMode::Debug;
        cfg.selected_job = DoHJob::Cul;
        cfg.history_max_days = Some(90);
        cfg.history_max_mb = Some(200);
        cfg.save_to(&tmp).expect("save config");

        let reloaded = AppConfig::load_from(&tmp);
        assert_eq!(reloaded.theme_mode, ThemeMode::Dark);
        assert_eq!(reloaded.overlay_preset, OverlayPresetMode::Debug);
        assert_eq!(reloaded.selected_job, DoHJob::Cul);
        assert_eq!(reloaded.history_max_days, Some(90));
        assert_eq!(reloaded.history_max_mb, Some(200));

        // Backward compatibility with legacy config.json missing history_* fields
        std::fs::write(&tmp, r#"{"theme_mode":"dark","telemetry_opt_in":false}"#)
            .expect("write legacy config");
        let legacy = AppConfig::load_from(&tmp);
        assert_eq!(legacy.theme_mode, ThemeMode::Dark);
        assert!(legacy.history_enabled);
        assert_eq!(legacy.history_max_days, None);
        assert_eq!(legacy.history_max_mb, Some(50));
        assert!(!legacy.chart_show_durability);
        assert!(!legacy.chart_show_cp);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn character_stats_sanity_blocks_dropped_digit_ocr() {
        assert!(validate_character_stats_sanity(5633, 559, 748).is_err());
        assert!(validate_character_stats_sanity(5633, 5594, 748).is_ok());
        assert!(validate_character_stats_sanity(480, 420, 310).is_ok());
        assert!(validate_character_stats_for_level(50, 480, 420, 310).is_ok());
        assert!(validate_character_stats_for_level(100, 563, 551, 664).is_err());
        assert!(validate_character_stats_for_level(100, 5634, 5514, 1664).is_err());
        assert!(validate_character_stats_for_level(100, 5634, 5514, 664).is_ok());
    }

    #[test]
    fn character_stats_debouncer_requires_two_identical_valid_frames() {
        let mut debouncer = CharacterStatsDebouncer::default();
        let mk = |craft: u16, ctrl: u16, cp: u16| CharacterStatsReading {
            window_open: true,
            job: None,
            level: None,
            craftsmanship: Some(craft),
            control: Some(ctrl),
            max_cp: Some(cp),
            confidence: 0.96,
            relocation_offset: (0.0, 0.0),
            elapsed_ms: 2.0,
        };

        // 1. Single-frame glitch never triggers
        assert!(
            debouncer
                .observe(DoHJob::Gsm, 100, &mk(5634, 5514, 664))
                .is_none()
        );
        assert!(
            debouncer
                .observe(DoHJob::Gsm, 100, &mk(5634, 5594, 664))
                .is_none()
        );

        // 2. Two consecutive invalid Lv.100 readings (double dropped digit) are blocked
        assert!(
            debouncer
                .observe(DoHJob::Gsm, 100, &mk(563, 551, 664))
                .is_none()
        );
        assert!(
            debouncer
                .observe(DoHJob::Gsm, 100, &mk(563, 551, 664))
                .is_none()
        );

        // 3. Two consecutive identical valid frames trigger auto-sync
        assert!(
            debouncer
                .observe(DoHJob::Gsm, 100, &mk(5634, 5514, 664))
                .is_none()
        );
        let synced = debouncer
            .observe(DoHJob::Gsm, 100, &mk(5634, 5514, 664))
            .expect("2 consecutive identical valid frames must trigger sync");
        assert_eq!(synced.craftsmanship, 5634);
        assert_eq!(synced.control, 5514);
        assert_eq!(synced.max_cp, 664);

        // 4. 3rd consecutive identical frame while window stays open does NOT duplicate
        assert!(
            debouncer
                .observe(DoHJob::Gsm, 100, &mk(5634, 5514, 664))
                .is_none()
        );

        // 5. Eating food while window stays open triggers after 2 matching new frames
        assert!(
            debouncer
                .observe(DoHJob::Gsm, 100, &mk(5634, 5629, 764))
                .is_none()
        );
        let food_synced = debouncer
            .observe(DoHJob::Gsm, 100, &mk(5634, 5629, 764))
            .expect("new stats after food must trigger after 2 frames");
        assert_eq!(food_synced.max_cp, 764);

        // 6. Job switch between frames resets streak and does not mix jobs
        assert!(
            debouncer
                .observe(DoHJob::Wvr, 100, &mk(5634, 5629, 764))
                .is_none()
        );
        let wvr_synced = debouncer
            .observe(DoHJob::Wvr, 100, &mk(5634, 5629, 764))
            .expect("same stats on different job must sync after 2 frames");
        assert_eq!(wvr_synced.craftsmanship, 5634);

        // 7. Apply to AppState updates profile, inputs, and user-facing status banner
        let mut state = AppState::new_isolated(None);
        state.config_path = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_autosync_test_{}.json",
            std::process::id()
        ));
        state.config.selected_job = DoHJob::Gsm;
        let rev_before = state.solver_rev;
        state.apply_auto_synced_character_stats(DoHJob::Gsm, synced);
        assert_eq!(
            state.config.crafter_profiles.get(DoHJob::Gsm).craftsmanship,
            5634
        );
        assert_eq!(state.config.crafter_profiles.get(DoHJob::Gsm).control, 5514);
        assert_eq!(state.config.crafter_profiles.get(DoHJob::Gsm).cp, 664);
        assert_eq!(state.stats_craft_input, "5634");
        assert!(state.solver_rev > rev_before);
        let status = state.stats_sync_status.as_deref().unwrap_or("");
        assert!(
            status.contains("已自动同步") && status.contains("雕金匠") && status.contains("5634"),
            "unexpected auto-sync status: {status}"
        );
        let _ = std::fs::remove_file(&state.config_path);
    }

    #[test]
    fn specialist_toggle_syncs_and_triggers_pipeline_resolve_and_zero_step_qi() {
        // 1. Default AppConfig must have specialist = false for all 8 jobs
        let cfg = AppConfig::default();
        for job in DoHJob::ALL {
            assert!(
                !cfg.crafter_profiles.get(job).is_specialist(),
                "AppConfig::default() must disable specialist for {job:?}"
            );
        }

        // 2. Toggling specialist bumps solver_rev and persists
        let mut state = AppState::new_isolated(None);
        state.config_path = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_spec_toggle_{}.json",
            std::process::id()
        ));
        state.config = AppConfig::default();
        let rev0 = state.solver_rev;
        state.update(Message::ToggleSpecialist(true));
        assert!(state.active_profile().is_specialist());
        assert_eq!(state.solver_rev, rev0 + 1);
        let reloaded = AppConfig::load_from(&state.config_path);
        assert!(reloaded.active_profile().is_specialist());

        // 3. Pipeline consumes same-step QuickInnovation even when hotbar GCD dims,
        //    and immediately re-solves when specialist is toggled off
        let mut prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        prof.set_specialist(true);
        let init_spec = damaged_waterway_component_preset(&prof);
        let mut pipeline = LiveCopilotPipeline::new(init_spec, 0);
        let mut worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: prof.clone(),
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let obs1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let p1 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs1.clone(),
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("step 1");
        assert!(p1.tracked_state.buffs.quick_innovation_available);

        // 3. Pipeline handles same-step QuickInnovation strictly via explicit GCD cycle:
        //    - During `gcd_dim`, stays frozen in `Casting` (no legacy zero_step_specialist_passthrough!)
        //    - After GCD recovers to bright -> 1-frame `PostGcdSettle` -> commits `(s_1, QuickInnovation, Exact)`
        //      and updates `pending_state` to `s_1'` (`innovation = 1`, `quick_innovation_available = false`).
        let obs1_qi = SynthesisObservation {
            observed_buffs: Some(ObservedCraftingBuffs {
                innovation: 1,
                confidence: 0.96,
                ..Default::default()
            }),
            ..obs1.clone()
        };
        let gcd_dim = Some(HotbarGcdReading {
            gcd_active: true,
            dimmed_slots: 12,
            eligible_slots: 14,
            dimmed_ratio: 12.0 / 14.0,
            median_v_ratio: 0.55,
            baseline_ready: true,
            elapsed_ms: 0.5,
        });
        let gcd_bright = Some(HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 14,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.5,
        });
        // Frame A: GCD dimmed -> Casting frozen (0 DB writes)
        let p_cast = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs1_qi.clone(),
                None,
                gcd_dim,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_250,
                None,
            )
            .expect("casting dim");
        assert!(p_cast.casting_transition.is_casting_transition);
        assert!(p_cast.persist_ops.is_empty());

        // Frame B: GCD recovers to bright -> 1-frame PostGcdSettle wait (0 DB writes)
        let p_recover = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs1_qi.clone(),
                None,
                gcd_bright,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_470,
                None,
            )
            .expect("post-gcd settle wait");
        assert!(p_recover.casting_transition.is_casting_transition);
        assert!(p_recover.persist_ops.is_empty());

        // Frame C: Settled post-GCD frame -> commits `(seq=1, step=1, QuickInnovation, Exact)`!
        let p1_qi = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs1_qi,
                None,
                gcd_bright,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_690,
                None,
            )
            .expect("step 1 quick innovation");
        assert!(!p1_qi.casting_transition.is_casting_transition);
        assert_eq!(p1_qi.tracked_state.buffs.innovation, 1);
        assert!(!p1_qi.tracked_state.buffs.quick_innovation_available);
        assert_eq!(p1_qi.inferred_action, Some(ExpertAction::QuickInnovation));
        assert_eq!(
            p1_qi.inferred_action_confidence,
            Some(craft_session::ActionConfidence::Exact)
        );
        assert!(
            p1_qi
                .solve_output
                .as_ref()
                .expect("solved")
                .recommendations
                .iter()
                .all(|r| r.action != ExpertAction::QuickInnovation)
        );

        // Toggle specialist OFF -> solver_rev bumps and pipeline re-solves immediately with zero specialist skills
        worker_cfg.profile.set_specialist(false);
        worker_cfg.solver_rev += 1;
        let p_off = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs1,
                None,
                gcd_bright,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_600,
                None,
            )
            .expect("specialist off resolve");
        assert!(!p_off.spec.specialist);
        assert!(!p_off.tracked_state.buffs.heart_and_soul_available);
        assert!(!p_off.tracked_state.buffs.quick_innovation_available);
        assert_eq!(p_off.tracked_state.buffs.careful_observation_charges, 0);
        for rec in &p_off.solve_output.as_ref().expect("solved").recommendations {
            assert!(!matches!(
                rec.action,
                ExpertAction::QuickInnovation
                    | ExpertAction::HeartAndSoul
                    | ExpertAction::CarefulObservation
            ));
        }

        let _ = std::fs::remove_file(&state.config_path);
    }

    #[test]
    fn missing_from_hotbar_renders_warning_and_clears_after_hotbar_bind() {
        for dark in [false, true] {
            let mut s = AppState::audit_live_state(dark, false);
            // Simulate Top-1 & #2 missing from hotbar while .DAT is loaded
            s.live.recommendations[0].keybind = None;
            s.live.recommendations[0].missing_from_hotbar = true;
            s.live.recommendations[1].keybind = None;
            s.live.recommendations[1].missing_from_hotbar = true;

            let (_, out_missing) = render_audit::render_state_to_image(&mut s, 1180, 820);
            let texts = render_audit::collect_text_shapes(&out_missing);
            assert!(
                texts.iter().any(|t| t.text == "未在快捷栏"),
                "dark={dark}: missing-from-hotbar pill must be rendered"
            );
            assert!(
                texts
                    .iter()
                    .any(|t| t.text.contains("未在当前职业快捷栏找到")),
                "dark={dark}: Hero missing-from-hotbar warning strip must be rendered"
            );
            assert!(
                texts
                    .iter()
                    .any(|t| t.text == "专家技能" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH),
                "dark={dark}: Decision card specialist toggle must be rendered in main pane"
            );
            assert!(
                texts
                    .iter()
                    .all(|t| !(t.text == "专家" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH + 1.0)),
                "dark={dark}: Sidebar profile summary must not show specialist tag"
            );
            assert!(
                texts.iter().all(|t| !t.text.contains("同步三围 (C)")),
                "dark={dark}: manual topbar sync button must be removed"
            );
            for t in &texts {
                assert!(
                    !(t.rect.width() < 30.0 && t.rect.height() > 72.0),
                    "dark={dark}: vertical text collapse on {:?} rect={:?}",
                    t.text,
                    t.rect
                );
                assert!(
                    t.rect.max.x <= 1182.0,
                    "dark={dark}: right-edge overflow on {:?} rect={:?}",
                    t.text,
                    t.rect
                );
            }

            // Simulate hot-reload after dragging skill onto hotbar: warning disappears & keybind shows
            s.live.recommendations[0].keybind = Some("HB2:6".to_string());
            s.live.recommendations[0].missing_from_hotbar = false;
            s.live.recommendations[1].keybind = Some("6".to_string());
            s.live.recommendations[1].missing_from_hotbar = false;

            let (_, out_bound) = render_audit::render_state_to_image(&mut s, 1180, 820);
            let bound_texts = render_audit::collect_text_shapes(&out_bound);
            assert!(
                bound_texts.iter().all(|t| t.text != "未在快捷栏"),
                "dark={dark}: missing pill must clear once bound on hotbar"
            );
            assert!(
                bound_texts
                    .iter()
                    .all(|t| !t.text.contains("未在当前职业快捷栏找到")),
                "dark={dark}: Hero warning strip must clear once bound on hotbar"
            );
            assert!(
                bound_texts.iter().any(|t| t.text == "HB2:6"),
                "dark={dark}: real keybind badge must appear once bound"
            );
        }
    }

    #[test]
    fn model_hot_switch_gates_capabilities_and_blocks_future_abi() {
        let mut state = AppState::audit_settings_state(false);
        assert!(
            state
                .active_model
                .capabilities
                .supports_step_penalty_slider()
        );
        assert!(state.active_model.capabilities.supports_expected_steps());

        // Attempting to activate ABI v3 future model must be blocked safely
        state.update(Message::ActivateModel("craft-rl-v3-nextgen".to_string()));
        assert_eq!(state.active_model.abi_version, 1);
        assert!(
            state
                .model_status_banner
                .as_deref()
                .is_some_and(|b| b.contains("不兼容"))
        );

        // Attempting to activate a manifest model whose local file is missing/stale must fail
        // cleanly without pretending to switch or unloading the active model
        state.update(Message::ActivateModel("craft-rl-v1-compat".to_string()));
        assert_eq!(state.active_model.id, "craft-rl-v1");
        assert!(
            state
                .model_status_banner
                .as_deref()
                .is_some_and(|b| b.contains("缺失或校验失败"))
        );

        // Writing a real synthetic ICXV v1 weight file matching the compat entry enables hot-swap
        let tmp_dir =
            std::env::temp_dir().join(format!("icexiv-helper-hotswap-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let compat_path = tmp_dir.join("craft-rl-v1-compat.icxv");
        let head_spec = craft_rl::HeadSpec {
            entries: vec![
                craft_rl::HeadSpecEntry {
                    head_kind: craft_rl::HeadKind::URaw,
                    offset: 0,
                    dim: 1,
                    transform: craft_rl::HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                craft_rl::HeadSpecEntry {
                    head_kind: craft_rl::HeadKind::ESteps,
                    offset: 1,
                    dim: 1,
                    transform: craft_rl::HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 80.0,
                },
                craft_rl::HeadSpecEntry {
                    head_kind: craft_rl::HeadKind::PComp,
                    offset: 2,
                    dim: 1,
                    transform: craft_rl::HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                craft_rl::HeadSpecEntry {
                    head_kind: craft_rl::HeadKind::PFull,
                    offset: 3,
                    dim: 1,
                    transform: craft_rl::HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                craft_rl::HeadSpecEntry {
                    head_kind: craft_rl::HeadKind::EQualityRatio,
                    offset: 4,
                    dim: 1,
                    transform: craft_rl::HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                craft_rl::HeadSpecEntry {
                    head_kind: craft_rl::HeadKind::PTier1,
                    offset: 5,
                    dim: 1,
                    transform: craft_rl::HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                craft_rl::HeadSpecEntry {
                    head_kind: craft_rl::HeadKind::PTier2,
                    offset: 6,
                    dim: 1,
                    transform: craft_rl::HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
                craft_rl::HeadSpecEntry {
                    head_kind: craft_rl::HeadKind::PTier3,
                    offset: 7,
                    dim: 1,
                    transform: craft_rl::HeadTransform::Sigmoid,
                    flags: 1,
                    range_min: 0.0,
                    range_max: 1.0,
                },
            ],
        };
        let ckpt = craft_rl::IcxvCheckpoint {
            header: craft_rl::IcxvHeader {
                abi_version: craft_rl::ICXV_ABI_VERSION_V1,
                header_size: craft_rl::ICXV_HEADER_SIZE as u16,
                tlv_count: 3,
                flags: craft_rl::ICXV_FLAG_HAS_HEAD_ACT,
                weight_dtype: craft_rl::WeightDtype::Fp16,
                backbone_id: craft_rl::BackboneId::PreLnSilu,
                reserved0: 0,
                feature_dim: craft_rl::ICXV_FEATURE_DIM_V1 as u16,
                hidden_dim: 192,
                ff_dim: 192,
                num_blocks: 3,
                num_actions: craft_rl::RL_NUM_ACTIONS as u16,
                num_value_logits: 8,
                reserved1: 0,
                feature_mask_lo: craft_rl::ICXV_DEFAULT_FEATURE_MASK_LO,
                feature_mask_hi: craft_rl::ICXV_DEFAULT_FEATURE_MASK_HI,
                tensor_offset: 0,
                tensor_bytes: 0,
            },
            action_table: craft_rl::canonical_action_table_v1(),
            feature_schema: craft_rl::canonical_feature_schema_v1(),
            head_spec,
            film_spec: None,
            metadata_json: None,
            weights: craft_rl::IcxvWeights {
                stem: craft_rl::LinearParams::zeros(192, craft_rl::ICXV_FEATURE_DIM_V1),
                film: None,
                blocks: (0..3)
                    .map(|_| craft_rl::BlockParams::PreLnSilu {
                        ln: craft_rl::LayerNormParams::identity(192),
                        fc1: craft_rl::LinearParams::zeros(192, 192),
                        fc2: craft_rl::LinearParams::zeros(192, 192),
                    })
                    .collect(),
                head_ln: craft_rl::LayerNormParams::identity(192),
                policy: craft_rl::LinearParams::zeros(craft_rl::RL_NUM_ACTIONS, 192),
                value: craft_rl::LinearParams::zeros(8, 192),
            },
            fnv1a_64: 0,
            sha256: [0u8; 32],
        };
        let bytes = ckpt.to_bytes().expect("serialize synthetic icxv");
        let sha = rl_models::sha256_hex(&bytes);
        let size = bytes.len() as u64;
        std::fs::write(&compat_path, &bytes).expect("write synth icxv");
        if let Some(ref mut manifest) = state.model_manifest
            && let Some(entry) = manifest
                .models
                .iter_mut()
                .find(|m| m.id == "craft-rl-v1-compat")
        {
            entry.sha256 = sha;
            entry.size_bytes = size;
            entry.fnv1a_64 = None;
        }
        state
            .local_model_paths
            .insert("craft-rl-v1-compat".to_string(), compat_path);

        // Switching to the reduced-capability ICXV v1 compat entry dynamically disables
        // step_penalty_slider and expected_steps while keeping splendorous_175 enabled
        state.update(Message::ActivateModel("craft-rl-v1-compat".to_string()));
        assert_eq!(state.active_model.id, "craft-rl-v1-compat");
        assert_eq!(state.active_model.abi_version, 1);
        assert!(state.active_model.loaded_in_memory);
        assert!(
            !state
                .active_model
                .capabilities
                .supports_step_penalty_slider()
        );
        assert!(!state.active_model.capabilities.supports_expected_steps());
        assert!(state.active_model.capabilities.supports_splendorous_175());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn e2e_headless_pipeline_updates_app_state_overlay_and_local_api() {
        let mut state = AppState::new_isolated(None);
        let server = Arc::new(LocalApiServer::start(0).expect("ephemeral local api"));
        let addr = server.bound_addr();
        state.local_api_server = Some(Arc::clone(&server));
        state.config.local_api_enabled = true;
        state.live.monitoring = true;
        state.sync_local_api_health_and_bindings();

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            ..CrafterProfile::default()
        };
        let init_spec = damaged_waterway_component_preset(&profile);
        let mut pipeline = LiveCopilotPipeline::new(init_spec, 0);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: profile.clone(),
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 1,
            solver_rev: 0,
            reset_seq: 0,
            local_api: Some(Arc::clone(&server)),
            overlay: None,
        };

        let obs = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair {
                current: 60,
                max: 60,
            }),
            progress: Some(ValuePair {
                current: 0,
                max: 11250,
            }),
            quality: Some(ValuePair {
                current: 0,
                max: 31520,
            }),
            cp: Some(ValuePair {
                current: 764,
                max: 764,
            }),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.99,
        };

        let rl_eval = state.model_store.current_handle();
        let payload = pipeline
            .ingest_sample(
                "headless-test",
                "FFXIV",
                obs,
                None,
                None,
                8.5,
                6.2,
                (3366, 1319),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                rl_eval,
                1_700_000_000_000,
                None,
            )
            .expect("pipeline ingest");

        // Publish state to Local API just like the background thread does
        let bindings = crate::local_api_bridge::build_bindings_snapshot(
            DoHJob::Wvr,
            state.dat_snapshot.as_ref(),
            payload.frame_size,
            GeometryCalibration::default(),
        );
        server.update_bindings(bindings.clone());
        let (api_snap, ended) = crate::local_api_bridge::build_state_snapshot(
            true,
            payload.observation.window_open,
            DoHJob::Wvr,
            &profile,
            &payload.spec,
            &payload.tracked_state,
            payload.solve_output.as_ref(),
            false,
            false,
            payload.finished_session,
            &bindings,
        );
        server.publish_state(api_snap, ended);

        // Apply to AppState
        state.apply_runtime_sample(payload);
        assert!(state.live.is_crafting);
        assert_eq!(state.live.step, 1);
        assert_eq!(state.live.progress.max, 11250);
        assert_eq!(state.live.quality.max, 31520);
        assert!(!state.live.recommendations.is_empty());
        assert_eq!(state.live_points.len(), 1);

        // Overlay scene reflects real live state
        let hud = state.build_overlay_hud_snapshot();
        assert!(hud.is_crafting);
        assert_eq!(hud.step, Some(1));
        assert!(!hud.recommendations.is_empty());

        // Local API serves the live solved state cleanly
        let (st_code, body) = http_get_raw(addr, "/v1/state", None).expect("http /v1/state");
        assert_eq!(st_code, 200);
        assert!(body.contains("\"window_open\":true"));
        assert!(body.contains("\"is_settled\":true"));

        server.shutdown();
    }

    #[test]
    fn headless_egui_geometry_and_pixel_regression_across_pages() {
        let mut light = AppState::audit_live_state(false, false);
        let mut dark = AppState::audit_live_state(true, false);
        let (img_light, _) = render_audit::render_state_to_image(&mut light, 1180, 820);
        assert!(
            light.config.speed_auto,
            "rendering slider must not unexpectedly flip Auto speed mode to Manual"
        );
        let (img_dark, _) = render_audit::render_state_to_image(&mut dark, 1180, 820);

        let avg_luma = |img: &image::RgbaImage| -> f64 {
            let sum: f64 = img
                .pixels()
                .map(|px| f64::from(px[0]) + f64::from(px[1]) + f64::from(px[2]))
                .sum();
            sum / (img.pixels().len() as f64 * 3.0)
        };
        let light_luma = avg_luma(&img_light);
        let dark_luma = avg_luma(&img_dark);
        assert!(light_luma > 180.0, "light theme too dark: {light_luma}");
        assert!(dark_luma < 65.0, "dark theme too bright: {dark_luma}");

        // Geometry regression across both pages (Live active, Live replay, Live idle, Settings Light/Dark)
        let mut states = [
            AppState::audit_live_state(false, false),
            AppState::audit_live_replay_state(false),
            AppState::audit_live_idle_state(false),
            AppState::audit_settings_state(false),
            AppState::audit_settings_state(true),
        ];
        for s in &mut states {
            let (img, out) = render_audit::render_state_to_image(s, 1180, 820);
            assert_eq!((img.width(), img.height()), (1180, 820));
            let texts = render_audit::collect_text_shapes(&out);
            assert!(!texts.is_empty());
            if s.page == NavPage::Live {
                assert!(
                    texts.iter().all(|t| !t.text.contains("手动配方")),
                    "manual recipe drawer must be completely removed from Live page"
                );
            }
            if s.page == NavPage::Settings {
                assert!(
                    texts.iter().any(|t| t.text == "外观主题"),
                    "Settings General tab must render 外观主题 card"
                );
                assert!(
                    texts.iter().any(|t| t.text == "悬浮浮层"),
                    "Settings General tab must render 悬浮浮层 card"
                );
                s.settings_tab = crate::state::SettingsTab::Advanced;
                let (_, out_adv) = render_audit::render_state_to_image(s, 1180, 820);
                let adv_texts = render_audit::collect_text_shapes(&out_adv);
                assert!(
                    adv_texts.iter().any(|t| t.text.contains("本地制作记录")),
                    "Settings Advanced tab must render 本地制作记录 card"
                );
                assert!(
                    adv_texts.iter().any(|t| t.text.contains("匿名数据反馈")),
                    "Settings Advanced tab must render 匿名数据反馈 card"
                );
                s.settings_tab = crate::state::SettingsTab::General;
            }
            for t in &texts {
                assert!(
                    !(t.rect.width() < 30.0 && t.rect.height() > 72.0),
                    "vertical text collapse on {:?}: {:?} rect={:?}",
                    s.page,
                    t.text,
                    t.rect
                );
                assert!(
                    t.rect.max.x <= 1182.0,
                    "right-edge overflow on {:?}: {:?} rect={:?}",
                    s.page,
                    t.text,
                    t.rect
                );
            }
        }

        // Verify Hero decision card vertical stability (0.0px jitter when numbers update between steps)
        let mut s1 = AppState::audit_live_state(false, false);
        let (_, out1) = render_audit::render_state_to_image(&mut s1, 1180, 820);
        let strategy_y1 = render_audit::collect_text_shapes(&out1)
            .into_iter()
            .find(|t| t.text == "策略")
            .map(|t| t.rect.min.y)
            .expect("strategy label present");

        s1.live.step = 15;
        s1.live.solve_elapsed_ms = 20.3;
        s1.live.solve_elapsed_us = 20_300;
        s1.live.simulations = 2_280;
        if let Some(top1) = s1.live.recommendations.first_mut() {
            top1.win_prob = 0.873;
            top1.expected_quality = 30980;
        }
        let (_, out2) = render_audit::render_state_to_image(&mut s1, 1180, 820);
        let strategy_y2 = render_audit::collect_text_shapes(&out2)
            .into_iter()
            .find(|t| t.text == "策略")
            .map(|t| t.rect.min.y)
            .expect("strategy label present");

        assert!(
            (strategy_y1 - strategy_y2).abs() < 0.5,
            "Hero decision card jittered vertically: {strategy_y1} vs {strategy_y2}"
        );
    }

    #[test]
    fn telemetry_opt_in_default_false_persists_and_wires_sqlite_history_and_export() {
        let tmp_cfg = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_tel_cfg_{}.json",
            std::process::id()
        ));
        let tmp_db = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_tel_hist_{}.db",
            std::process::id()
        ));
        let tmp_export = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_tel_export_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_db);
        let _ = std::fs::remove_file(&tmp_export);

        let mut cfg = AppConfig::default();
        assert!(!cfg.telemetry_opt_in);
        cfg.telemetry_opt_in = true;
        cfg.save_to(&tmp_cfg).expect("save telemetry config");
        let reloaded = AppConfig::load_from(&tmp_cfg);
        assert!(reloaded.telemetry_opt_in);
        let _ = std::fs::remove_file(&tmp_cfg);

        let mut state = AppState::audit_settings_state(false);
        state.config_path = tmp_cfg.clone();
        state.config.history_enabled = true;
        state.config.telemetry_opt_in = false;
        let db = Arc::new(HistoryDb::open(&tmp_db).expect("open isolated history.db"));
        state.history_db = Arc::clone(&db);
        state.telemetry = telemetry::TelemetryManager::new(
            Arc::clone(&db),
            telemetry::TelemetryConfig {
                opt_in: false,
                endpoint_override: Some("http://127.0.0.1:1/v1/craft-telemetry".to_string()),
                allow_insecure_http: true,
                connect_timeout: std::time::Duration::from_millis(100),
                request_timeout: std::time::Duration::from_millis(200),
                ..telemetry::TelemetryConfig::default()
            },
        )
        .expect("isolated telemetry manager");
        state.refresh_history_cache();

        let spec = craft_sim::damaged_waterway_component_preset(&state.effective_profile());
        let mk_step = |step: u16| craft_session::SessionStepRecord {
            seq: step,
            step,
            dt_ms: u32::from(step) * 2000,
            condition: CraftCondition::Normal,
            progress: u32::from(step) * 2500,
            quality: u32::from(step) * 6000,
            durability: 60u16.saturating_sub(step * 5),
            cp: 764u16.saturating_sub(step * 18),
            buffs: craft_sim::ExpertBuffs::default(),
            steady_hand_left: 0,
            steady_hand_charges: 0,
            material_miracle_left: 0,
            material_miracle_charges: 0,
            physics_residual_ok: true,
            inferred_action: Some(ExpertAction::MuscleMemory),
            inferred_action_confidence: Some(craft_session::ActionConfidence::Exact),
            action_succeeded: Some(true),
            is_terminal: false,
            terminal_inferred: false,
            mode: Some("auto".to_string()),
            speed_pref: Some(0.48),
            top3: vec![craft_session::SessionTopAction {
                action: ExpertAction::MuscleMemory,
                winrate: 0.91,
                expected_quality: 31520,
                completion_prob: 0.99,
            }],
            winrate: Some(0.91),
            root_u: Some(0.91),
            root_est_steps: Some(12.0),
            solve_ms: Some(19.5),
            solve_sims: Some(2100),
        };
        let steps: Vec<_> = (1..=4).map(mk_step).collect();
        let now_s = telemetry::unix_now_secs();
        let mut final_st = craft_sim::ExpertState::initial(&spec);
        final_st.step = 4;
        final_st.progress = 11250;
        final_st.quality = 31520;
        state.execute_session_persist_ops(&[
            craft_session::SessionPersistOp::Begin {
                session_id: "craft_test_export_0001".to_string(),
                started_at: now_s.saturating_sub(30),
                spec: spec.clone(),
                steps: steps.clone(),
                final_progress: 11250,
                final_quality: 31520,
                total_steps: 4,
            },
            craft_session::SessionPersistOp::Finalize {
                session_id: "craft_test_export_0001".to_string(),
                outcome: craft_session::SessionTerminalKind::Completed,
                ended_at: now_s,
                spec,
                final_state: final_st,
                steps,
                final_progress: 11250,
                final_quality: 31520,
                total_steps: 4,
            },
        ]);
        assert_eq!(state.history_stats.total_sessions, 1);
        assert_eq!(state.telemetry_status().pending_count, 1);
        assert_eq!(state.telemetry_status().uploaded_count, 0);

        // CLI export-jsonl produces lossless zero-PII JSONL
        let exported =
            run_export_jsonl(Some(&tmp_export), None, Some(&tmp_db)).expect("export jsonl");
        assert_eq!(exported, 1);
        let exported_text = std::fs::read_to_string(&tmp_export).expect("read exported jsonl");
        for line in exported_text.lines() {
            telemetry::validate_zero_pii_json(line).expect("exported line zero PII");
        }

        // Switching to Replay selects the session and loads its curve
        state.update(Message::SetChartMode(crate::chart::ChartSourceMode::Replay));
        assert_eq!(state.replay_points.len(), 4);

        let preview = state.telemetry_preview_json();
        telemetry::validate_zero_pii_json(&preview).expect("preview zero PII");

        state.update(Message::ClearHistoryDb);
        assert_eq!(state.history_stats.total_sessions, 0);
        assert_eq!(state.telemetry_status().pending_count, 0);

        let _ = std::fs::remove_file(&tmp_cfg);
        let _ = std::fs::remove_file(&tmp_db);
        let _ = std::fs::remove_file(tmp_db.with_extension("db-wal"));
        let _ = std::fs::remove_file(tmp_db.with_extension("db-shm"));
        let _ = std::fs::remove_file(&tmp_export);
    }

    #[test]
    fn terminal_completed_full_quality_frame_keeps_winrate_100_across_chart_overlay_and_ui() {
        let mut state = AppState::new_isolated(None);
        state.live.monitoring = true;

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let init_spec = damaged_waterway_component_preset(&profile);
        let mut pipeline = LiveCopilotPipeline::new(init_spec.clone(), 0);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(init_spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        let obs1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let p1 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs1,
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("step 1");
        state.apply_runtime_sample(p1);

        // Terminal frame #22: progress 100% + quality 100%, no legal actions (recommendations empty)
        let obs22 = SynthesisObservation {
            window_open: true,
            step: Some(22),
            durability: Some(ValuePair::new(20, 60)),
            progress: Some(ValuePair::new(11250, 11250)),
            quality: Some(ValuePair::new(31520, 31520)),
            cp: Some(ValuePair::new(112, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        // Jump from step 1 -> step 22 terminal: 1st frame arms large-step jump confirmation,
        // 2nd frame enters PendingTerminal, 3rd frame finalizes idempotently with 100% winrate.
        let p22_arm = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs22.clone(),
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_800,
                None,
            )
            .expect("step 22 arm");
        state.apply_runtime_sample(p22_arm);

        let p22 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs22.clone(),
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                2_000,
                None,
            )
            .expect("step 22 terminal");
        assert!(p22.solve_output.is_none());
        assert_eq!(
            p22.session_snapshot.phase,
            craft_session::SessionPhase::Crafting
        );
        assert!(p22.session_snapshot.pending_terminal);
        state.apply_runtime_sample(p22);

        // 2nd confirming terminal frame finalizes idempotently with 100% winrate
        let p22_confirm = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs22,
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                2_250,
                None,
            )
            .expect("step 22 confirm");
        assert_eq!(
            p22_confirm.session_snapshot.phase,
            craft_session::SessionPhase::Finalized
        );
        assert!(matches!(
            p22_confirm.finished_session,
            Some((CraftSessionOutcome::Completed, _))
        ));
        state.apply_runtime_sample(p22_confirm);
        let last_pt = state
            .live_points
            .last()
            .expect("terminal chart point must exist");
        assert_eq!(last_pt.step, 22);
        assert!((last_pt.progress_pct - 100.0).abs() < 1e-3);
        assert!((last_pt.quality_pct - 100.0).abs() < 1e-3);
        assert!(
            (last_pt.winrate_pct - 100.0).abs() < 1e-3,
            "completed full-quality terminal point must stay at 100%, got {}",
            last_pt.winrate_pct
        );
        assert_eq!(last_pt.action_cn, "制作完成（满品）");

        let term = state
            .live
            .terminal_outcome
            .expect("terminal outcome must be recorded");
        assert!(term.completed && term.reached_goal);
        assert!((term.win_prob - 1.0).abs() < 1e-6);

        // Overlay HUD & sparkline parity
        let hud = state.build_overlay_hud_snapshot();
        assert_eq!(hud.win_prob, Some(1.0));
        let spark = hud.sparkline.as_ref().expect("sparkline must exist");
        assert_eq!(spark.series[0].label, "胜率");
        assert!((spark.series[0].values.last().copied().unwrap_or(0.0) - 1.0).abs() < 1e-6);
        assert!(
            spark
                .summary_label
                .as_deref()
                .unwrap_or("")
                .contains("胜率 100%")
        );
        let ovl_scene = crate::overlay_builders::build_expert_copilot_scene(&hud);
        assert!(ovl_scene.items.iter().any(|item| matches!(
            &item.primitive,
            overlay::OverlayPrimitive::HudStrip {
                action_name,
                metrics_line,
                ..
            } if action_name.contains("制作完成") && !metrics_line.contains("待机中")
        )));

        // Main UI headless render check in both Light and Dark themes
        for dark in [false, true] {
            state.config.theme_mode = if dark {
                ThemeMode::Dark
            } else {
                ThemeMode::Light
            };
            let (_, out) = render_audit::render_state_to_image(&mut state, 1180, 820);
            let texts = render_audit::collect_text_shapes(&out);
            assert!(
                texts.iter().any(|t| t.text == "制作完成"),
                "dark={dark}: decision card must display 制作完成"
            );
            assert!(
                texts.iter().any(|t| t.text == "满品完工"),
                "dark={dark}: decision card must display 满品完工"
            );
            assert!(
                texts.iter().any(|t| t.text.contains("已满品")),
                "dark={dark}: topbar badge must display 已满品"
            );
            assert!(
                texts.iter().all(|t| !t.text.contains("等待进入制作界面")),
                "dark={dark}: completed terminal frame must never fall back to idle text"
            );
        }
    }

    #[test]
    fn closed_window_inferred_completion_writes_terminal_point_with_winrate_100() {
        let mut state = AppState::new_isolated(None);
        state.live.monitoring = true;

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let init_spec = damaged_waterway_component_preset(&profile);
        let mut pipeline = LiveCopilotPipeline::new(init_spec.clone(), 0);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(init_spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        // Step #21: quality already maxed, 1 BasicSynthesis away from finishing
        let obs21 = SynthesisObservation {
            window_open: true,
            step: Some(21),
            durability: Some(ValuePair::new(20, 60)),
            progress: Some(ValuePair::new(10900, 11250)),
            quality: Some(ValuePair::new(31520, 31520)),
            cp: Some(ValuePair::new(180, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let p21 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs21.clone(),
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("step 21");
        state.apply_runtime_sample(p21);

        // Trigger casting signal right before synthesis window closes
        let gcd_dim = Some(HotbarGcdReading {
            gcd_active: true,
            dimmed_slots: 12,
            eligible_slots: 14,
            dimmed_ratio: 12.0 / 14.0,
            median_v_ratio: 0.55,
            baseline_ready: true,
            elapsed_ms: 0.5,
        });
        let p_cast = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs21,
                None,
                gcd_dim,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_200,
                None,
            )
            .expect("casting");
        state.apply_runtime_sample(p_cast);

        // 3 consecutive closed frames -> inferred Completed
        let closed_obs = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };
        let mut saw_completed = false;
        for i in 0..3 {
            let p_closed = pipeline
                .ingest_sample(
                    "test",
                    "FFXIV",
                    closed_obs.clone(),
                    None,
                    None,
                    5.0,
                    3.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &worker_cfg,
                    None,
                    1_450 + i * 220,
                    None,
                )
                .expect("closed frame");
            if matches!(
                p_closed.finished_session,
                Some((CraftSessionOutcome::Completed, _))
            ) {
                saw_completed = true;
            }
            state.apply_runtime_sample(p_closed);
        }
        assert!(
            saw_completed,
            "pipeline must infer Completed after closed streak"
        );

        let last_pt = state
            .live_points
            .last()
            .expect("inferred terminal point must be written to live_points");
        assert_eq!(last_pt.step, 22);
        assert!((last_pt.progress_pct - 100.0).abs() < 1e-3);
        assert!((last_pt.quality_pct - 100.0).abs() < 1e-3);
        assert!(
            (last_pt.winrate_pct - 100.0).abs() < 1e-3,
            "closed-window inferred completion must write 100% winrate, got {}",
            last_pt.winrate_pct
        );

        let hud = state.build_overlay_hud_snapshot();
        assert!(!hud.is_crafting);
        assert!(
            hud.sparkline.is_none(),
            "idle/unidentified HUD snapshot must not attach stale previous-craft sparkline"
        );
    }

    #[test]
    fn broken_durability_zero_terminal_point_writes_winrate_0() {
        let mut state = AppState::new_isolated(None);
        state.live.monitoring = true;

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let init_spec = damaged_waterway_component_preset(&profile);
        let mut pipeline = LiveCopilotPipeline::new(init_spec.clone(), 0);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(init_spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        let obs1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let p1 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs1,
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("step 1");
        state.apply_runtime_sample(p1);

        // Durability hits 0 before progress reaches max_progress -> Broken
        let obs_broken = SynthesisObservation {
            window_open: true,
            step: Some(12),
            durability: Some(ValuePair::new(0, 60)),
            progress: Some(ValuePair::new(6200, 11250)),
            quality: Some(ValuePair::new(18000, 31520)),
            cp: Some(ValuePair::new(120, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        // Jump from step 1 -> step 12 broken requires 2 frames for large-step jump invariant
        for k in 0..2u64 {
            let p_broken = pipeline
                .ingest_sample(
                    "test",
                    "FFXIV",
                    obs_broken.clone(),
                    None,
                    None,
                    5.0,
                    3.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &worker_cfg,
                    None,
                    2_000 + k * 250,
                    None,
                )
                .expect("broken step");
            state.apply_runtime_sample(p_broken);
        }

        let last_pt = state.live_points.last().expect("broken point");
        assert_eq!(last_pt.step, 12);
        assert!(last_pt.progress_pct < 100.0);
        assert_eq!(last_pt.winrate_pct, 0.0);
        assert_eq!(last_pt.action_cn, "制作失败（炸炉）");

        let hud = state.build_overlay_hud_snapshot();
        assert_eq!(hud.win_prob, Some(0.0));
        let spark = hud.sparkline.as_ref().expect("sparkline");
        assert_eq!(spark.series[0].values.last().copied(), Some(0.0));
        let ovl_scene = crate::overlay_builders::build_expert_copilot_scene(&hud);
        assert!(ovl_scene.items.iter().any(|item| matches!(
            &item.primitive,
            overlay::OverlayPrimitive::HudStrip { action_name, .. }
                if action_name.contains("制作失败")
        )));

        let (_, out) = render_audit::render_state_to_image(&mut state, 1180, 820);
        let texts = render_audit::collect_text_shapes(&out);
        assert!(texts.iter().any(|t| t.text == "制作失败"));
        assert!(texts.iter().any(|t| t.text == "耐久归零 · 炸炉"));
    }

    #[test]
    fn terminal_winrate_utility_and_jsonl_replay_parity() {
        use craft_rl::{ExpertOnlineSolver, ExpertSolverConfig, ExpertSolverEngine};
        use craft_sim::{
            ExpertRecipeSpec, ExpertState, UtilityWeights, terminal_winrate,
            unified_terminal_reward,
        };
        use std::collections::BTreeMap;
        use telemetry::{
            CraftLogSession, SessionEndEvent, SessionStartEvent, StepSnapshotEvent,
            TELEMETRY_SCHEMA_VERSION, TelemetryCrafterStats, TelemetryObservation,
            TelemetryRecipeMeta, TelemetrySolverInput,
        };
        use vision::SynthesisLayoutKind;

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };

        // 1. Expert hard threshold: hit => 1.0, miss => 0.0, broken => 0.0
        let expert_spec = damaged_waterway_component_preset(&profile);
        let mut st_hit = ExpertState::initial(&expert_spec);
        st_hit.step = 22;
        st_hit.progress = expert_spec.max_progress;
        st_hit.quality = expert_spec.target_quality.unwrap();
        assert_eq!(terminal_winrate(&st_hit, &expert_spec), Some(1.0));
        let solver = ExpertOnlineSolver::with_engine(
            ExpertSolverEngine::HeuristicMcts,
            None,
            ExpertSolverConfig::default(),
        );
        let solved_term = solver.solve(&st_hit, &expert_spec);
        assert_eq!(solved_term.win_prob, 1.0);
        assert_eq!(solved_term.predicted_completion_prob, 1.0);

        let mut st_miss = st_hit;
        st_miss.quality = expert_spec.target_quality.unwrap() - 1;
        assert_eq!(terminal_winrate(&st_miss, &expert_spec), Some(0.0));

        let mut st_broken = ExpertState::initial(&expert_spec);
        st_broken.durability = 0;
        st_broken.progress = expert_spec.max_progress / 2;
        assert_eq!(terminal_winrate(&st_broken, &expert_spec), Some(0.0));

        // 2. Normal HQ: maxed => 1.0, partial => actual unified_terminal_reward in (0, 1)
        let mut hq_spec: ExpertRecipeSpec = damaged_waterway_component_preset(&profile);
        hq_spec.is_expert = false;
        hq_spec.target_quality = None;
        hq_spec.max_quality = 10_000;
        hq_spec.quality_tiers = [10_000, 10_000, 10_000];
        hq_spec.utility_weights = UtilityWeights::hq_with_full_bonus(0.25);

        let mut st_hq_full = ExpertState::initial(&hq_spec);
        st_hq_full.progress = hq_spec.max_progress;
        st_hq_full.quality = 10_000;
        assert_eq!(terminal_winrate(&st_hq_full, &hq_spec), Some(1.0));

        let mut st_hq_part = st_hq_full;
        st_hq_part.quality = 7_500;
        let expected_part = unified_terminal_reward(
            &st_hq_part,
            &hq_spec,
            hq_spec.effective_quality_tiers(),
            hq_spec.effective_utility_weights(),
        );
        assert!(expected_part > 0.0 && expected_part < 1.0);
        assert_eq!(terminal_winrate(&st_hq_part, &hq_spec), Some(expected_part));

        // 3. JSONL replay parity: closed-window SessionEnd(Completed) & Broken
        let make_session =
            |end_outcome: CraftSessionOutcome, end_prog: u32, end_qual: u32, end_dur: u16| {
                let mut snap_st = ExpertState::initial(&expert_spec);
                snap_st.step = 21;
                snap_st.progress = 10900;
                snap_st.quality = 31520;
                snap_st.durability = 20;
                snap_st.cp = 140;
                CraftLogSession {
                    path: None,
                    schema_version: TELEMETRY_SCHEMA_VERSION,
                    start: SessionStartEvent {
                        ts_ms: 1_000,
                        session_id: "replay-test".to_string(),
                        job: DoHJob::Wvr,
                        level: 100,
                        crafter_stats: TelemetryCrafterStats::from_profile(
                            &profile,
                            expert_spec.max_cp,
                        ),
                        recipe: TelemetryRecipeMeta::from_spec(&expert_spec),
                        action_mask_bits: 0,
                    },
                    snapshots: vec![StepSnapshotEvent {
                        ts_ms: 1_500,
                        seq: 1,
                        step: 21,
                        observation: TelemetryObservation {
                            durability: Some(ValuePair::new(20, 60)),
                            progress: Some(ValuePair::new(10900, 11250)),
                            quality: Some(ValuePair::new(31520, 31520)),
                            cp: Some(ValuePair::new(140, 764)),
                            condition: Some(CraftCondition::Normal),
                            condition_confidence: Some(0.99),
                            text_match_diag: None,
                            observed_buffs: None,
                            hotbar_gcd: None,
                            layout_kind: SynthesisLayoutKind::Collectable,
                            relocation_offset: (0.0, 0.0),
                            capture_ms: 5.0,
                            read_ms: 3.0,
                        },
                        solver_input: TelemetrySolverInput {
                            state: snap_st,
                            base_progress: expert_spec.base_progress,
                            base_quality: expert_spec.base_quality,
                            max_cp: expert_spec.max_cp,
                            auto_calibrated: false,
                            splendorous_good_bonus: false,
                        },
                        solver_output: None,
                    }],
                    transitions: Vec::new(),
                    end: Some(SessionEndEvent {
                        ts_ms: 2_000,
                        outcome: end_outcome,
                        total_steps: 22,
                        final_progress: end_prog,
                        final_quality: end_qual,
                        target_quality: expert_spec.target_quality,
                        reached_target_quality: end_qual >= expert_spec.target_quality.unwrap(),
                        final_durability: end_dur,
                        final_cp: 120,
                        duration_secs: 10.0,
                        followed_top1_steps: 20,
                        total_transition_steps: 21,
                        condition_counts: BTreeMap::new(),
                    }),
                }
            };

        let pts_ok = crate::state::chart_points_from_craft_log(&make_session(
            CraftSessionOutcome::Completed,
            11250,
            31520,
            10,
        ));
        let last_ok = pts_ok.last().expect("replay completed point");
        assert_eq!(last_ok.step, 22);
        assert!((last_ok.winrate_pct - 100.0).abs() < 1e-3);

        let pts_fail = crate::state::chart_points_from_craft_log(&make_session(
            CraftSessionOutcome::Failed,
            10900,
            31520,
            0,
        ));
        let last_fail = pts_fail.last().expect("replay broken point");
        assert_eq!(last_fail.step, 22);
        assert_eq!(last_fail.winrate_pct, 0.0);
    }

    #[test]
    fn sim_sandbox_five_scene_presets_and_zero_production_pollution() {
        use crate::sim_sandbox::SimScene;

        // 1. Live (default): midgame waterway craft with real chart points, buffs, and simulated keybinds
        let mut s = AppState::new_for_sim(SimScene::Live);
        assert!(s.sim_mode);
        assert_eq!(s.history_db.path(), std::path::Path::new(":memory:"));
        assert_eq!(
            s.history_recent.len(),
            4,
            "sandbox must pre-populate 4 realistic history sessions"
        );
        assert!(s.live.is_crafting);
        assert_eq!(s.live.recipe_name, "损毁的水道部件");
        assert!(
            s.live.step >= 8,
            "live preset should pre-roll into midgame, got step {}",
            s.live.step
        );
        assert!(
            s.live_points.len() >= 8,
            "live preset should accumulate real chart history points"
        );
        assert!(!s.live.recommendations.is_empty());
        assert!(
            s.live.recommendations[0].keybind.is_some()
                && !s.live.recommendations[0].missing_from_hotbar
        );
        assert!(s.live.terminal_outcome.is_none());

        // Render sim Light & Dark and verify bottom sandbox bar renders cleanly without overflow/collapse
        for dark in [false, true] {
            s.config.theme_mode = if dark {
                ThemeMode::Dark
            } else {
                ThemeMode::Light
            };
            let (_, out) = render_audit::render_state_to_image(&mut s, 1180, 820);
            let texts = render_audit::collect_text_shapes(&out);
            assert!(
                texts.iter().any(|t| t.text == "SIM 沙盒"),
                "dark={dark}: --sim must render bottom sandbox bar"
            );
            assert!(
                texts.iter().any(|t| t.text == "▶ 执行推荐"),
                "dark={dark}: --sim must render step button"
            );
            for t in &texts {
                assert!(
                    !(t.rect.width() < 30.0 && t.rect.height() > 72.0),
                    "dark={dark}: vertical collapse on {:?} rect={:?}",
                    t.text,
                    t.rect
                );
                assert!(
                    t.rect.max.x <= 1182.0,
                    "dark={dark}: right-edge overflow on {:?} rect={:?}",
                    t.text,
                    t.rect
                );
            }
        }

        // 2. Idle preset: waiting state, empty live chart
        s.update(Message::SimSelectScene(SimScene::Idle));
        assert!(!s.live.is_crafting);
        assert!(s.live.recommendations.is_empty());
        assert!(s.live_points.is_empty());

        // 3. Complete preset: 100% full-quality terminal state with 100% winrate
        s.update(Message::SimSelectScene(SimScene::Complete));
        assert!(s.live.is_crafting);
        assert!(s.live.recommendations.is_empty());
        let term_ok = s
            .live
            .terminal_outcome
            .expect("complete preset must set terminal_outcome");
        assert!(term_ok.completed && term_ok.reached_goal);
        assert!((term_ok.win_prob - 1.0).abs() < 1e-6);
        assert!(
            s.live_points
                .last()
                .is_some_and(|p| (p.winrate_pct - 100.0).abs() < 1e-3),
            "complete preset chart must terminate at 100% winrate"
        );

        // 4. Broken preset: durability 0 terminal state with 0% winrate
        s.update(Message::SimSelectScene(SimScene::Broken));
        assert!(s.live.is_crafting);
        assert_eq!(s.live.durability.current, 0);
        let term_fail = s
            .live
            .terminal_outcome
            .expect("broken preset must set terminal_outcome");
        assert!(!term_fail.completed);
        assert_eq!(term_fail.win_prob, 0.0);
        assert!(
            s.live_points.last().is_some_and(|p| p.winrate_pct == 0.0),
            "broken preset chart must terminate at 0% winrate"
        );

        // 5. Missing-hotbar preset: Hero Top-1 removed from simulated hotbar -> warning rendered
        s.update(Message::SimSelectScene(SimScene::MissingHotbar));
        assert!(s.live.is_crafting);
        let top1 = s.live.top1().expect("missing-hotbar must have Top-1 rec");
        assert!(top1.keybind.is_none());
        assert!(top1.missing_from_hotbar);
        s.config.theme_mode = ThemeMode::Light;
        let (_, out_miss) = render_audit::render_state_to_image(&mut s, 1180, 820);
        let miss_texts = render_audit::collect_text_shapes(&out_miss);
        assert!(miss_texts.iter().any(|t| t.text == "未在快捷栏"));
        assert!(
            miss_texts
                .iter()
                .any(|t| t.text.contains("未在当前职业快捷栏找到"))
        );

        // 6. Normal production mode MUST have zero sandbox bar pollution
        let mut normal = AppState::audit_live_state(false, false);
        assert!(!normal.sim_mode);
        let (_, out_norm) = render_audit::render_state_to_image(&mut normal, 1180, 820);
        let norm_texts = render_audit::collect_text_shapes(&out_norm);
        assert!(
            norm_texts
                .iter()
                .all(|t| t.text != "SIM 沙盒" && t.text != "▶ 执行推荐"),
            "production mode must never render sandbox bar controls"
        );
    }

    #[test]
    fn sim_sandbox_step_to_terminal_writes_isolated_db_never_touches_real_config_or_db() {
        use crate::sim_sandbox::{SimRecipeKind, SimScene};

        // Sentinel config path that does NOT exist -> persist_config in --sim must NEVER create it!
        let sentinel_cfg = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_sim_never_write_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&sentinel_cfg);

        // Record real default history.db metadata (if present) before sandbox runs
        let real_db_path = telemetry::default_history_db_path();
        let real_db_meta_before = std::fs::metadata(&real_db_path)
            .ok()
            .map(|m| (m.len(), m.modified().ok()));

        let mut s = AppState::new_for_sim(SimScene::Live);
        s.config_path = sentinel_cfg.clone();
        s.config.history_enabled = true;
        // Enable telemetry opt-in in sandbox -> disable_network must still send 0 real HTTP requests
        s.update(Message::SetTelemetryOptIn(true));
        s.update(Message::SetThemeMode(ThemeMode::Dark));
        s.update(Message::ToggleSpecialist(true));
        s.update(Message::SetSpeedManualU(0.80));

        assert!(
            !sentinel_cfg.exists(),
            "--sim mode must never write config.json to disk"
        );
        assert_eq!(
            s.telemetry.flush_blocking().attempted,
            0,
            "--sim mode must completely suppress real telemetry network uploads"
        );

        let initial_sessions = s.history_stats.total_sessions;
        assert_eq!(initial_sessions, 4);

        // Start a Normal 750 craft from Step #1 and step recommended until terminal
        s.update(Message::SimNewCraft(SimRecipeKind::Normal750));
        assert!(s.live.is_crafting);
        assert_eq!(s.live.step, 1);
        assert!(!s.live.recommendations.is_empty());

        let mut reached_terminal = false;
        for _ in 0..64 {
            if s.live.terminal_outcome.is_some() {
                reached_terminal = true;
                break;
            }
            s.update(Message::SimStepRecommended);
        }
        assert!(
            reached_terminal,
            "stepping recommended actions must reach terminal state cleanly"
        );
        assert_eq!(
            s.history_stats.total_sessions,
            initial_sessions + 1,
            "completed sandbox craft must be persisted into isolated in-memory SQLite DB"
        );
        assert_eq!(
            s.history_recent.len(),
            5,
            "newly finished craft must appear immediately in history replay list"
        );
        // Selecting the newly recorded session loads its replay curve cleanly
        let newest_id = s.history_recent[0].id.clone();
        s.update(Message::SelectReplaySession(newest_id));
        assert!(
            !s.replay_points.is_empty(),
            "replay curve for newly finished sandbox session must be non-empty"
        );

        // Verify zero writes to disk config or real history.db
        assert!(
            !sentinel_cfg.exists(),
            "--sim mode must never write config.json even after full craft"
        );
        let real_db_meta_after = std::fs::metadata(&real_db_path)
            .ok()
            .map(|m| (m.len(), m.modified().ok()));
        assert_eq!(
            real_db_meta_before, real_db_meta_after,
            "--sim mode must never touch real ~/.local/share/icexiv-craft-helper/history.db"
        );
    }

    #[test]
    fn sim_sandbox_condition_switch_updates_state_chart_and_solver_immediately() {
        use crate::sim_sandbox::{SIM_CONDITIONS, SimScene};

        let mut s = AppState::new_for_sim(SimScene::Live);
        assert!(s.live.is_crafting);
        assert!(s.live.terminal_outcome.is_none());

        for cond in SIM_CONDITIONS {
            s.update(Message::SimSetCondition(cond));
            assert_eq!(
                s.live.condition, cond,
                "live condition must update immediately to {cond:?}"
            );
            assert_eq!(
                s.live_points.last().map(|p| p.condition),
                Some(cond),
                "latest chart point orb condition must sync immediately to {cond:?}"
            );
            assert!(
                !s.live.recommendations.is_empty(),
                "solver must produce live recommendations after switching to {cond:?}"
            );
            // Switching to Robust (强韧) must be tracked natively and solve cleanly
            if cond == CraftCondition::Robust {
                assert_eq!(
                    s.sim_sandbox
                        .as_ref()
                        .and_then(|sb| sb.state)
                        .map(|st| st.condition),
                    Some(CraftCondition::Robust),
                    "switching to Robust on CN 7.55 waterway must sync CraftCondition::Robust"
                );
            }
        }

        // Verify strategy slider & specialist toggle immediately re-solve
        s.update(Message::ToggleSpecialist(false));
        assert!(s.live.recommendations.iter().all(|r| !matches!(
            r.action,
            ExpertAction::HeartAndSoul
                | ExpertAction::QuickInnovation
                | ExpertAction::CarefulObservation
        )));
        s.update(Message::SetSpeedManualU(0.90));
        assert!(!s.config.speed_auto);
        assert!(!s.live.recommendations.is_empty());
        assert!(
            s.live
                .effective_speed_u
                .is_some_and(|u| (u - 0.90).abs() < 0.02),
            "manual speed slider must immediately propagate into sandbox solve output"
        );
    }

    #[test]
    fn v4_ui_refinements_decoupled_override_sidebar_history_buff_row_and_condition_tooltips() {
        use crate::chart::ChartSourceMode;
        use crate::runtime::CharacterStatsSyncResult;
        use crate::theme::{condition_effect_cn, condition_label_cn};

        // 1. All 11 craft conditions have verbatim CN 7.55 EXD labels & hover descriptions
        for c in CraftCondition::ALL {
            assert_eq!(condition_label_cn(c), c.name_cn());
            assert!(!condition_effect_cn(c).is_empty());
        }
        assert_eq!(condition_label_cn(CraftCondition::Normal), "通常");
        assert_eq!(condition_label_cn(CraftCondition::GoodOmen), "好兆头");
        assert_eq!(condition_label_cn(CraftCondition::Robust), "强韧");
        assert_eq!(condition_effect_cn(CraftCondition::Normal), "通常状态。");
        assert!(condition_effect_cn(CraftCondition::Good).contains("1.75"));
        assert_eq!(
            condition_effect_cn(CraftCondition::GoodOmen),
            "下个工次必定出现高品质状态。"
        );
        assert_eq!(
            condition_effect_cn(CraftCondition::Robust),
            "耐久消耗减半，下个工次必定出现结实状态。"
        );

        // 2. Manual stats override is strictly decoupled from background auto-sync
        let mut s = AppState::audit_live_state(false, false);
        let tmp_cfg = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_v4_override_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp_cfg);
        s.config_path = tmp_cfg.clone();

        assert!(!s.is_manual_stats_override());
        assert!(s.is_splendorous_auto_detected());
        assert!(s.effective_profile().splendorous_good_bonus);

        // Enter manual override and customize values
        s.update(Message::EnterManualStatsOverride);
        assert!(s.is_manual_stats_override());
        s.update(Message::UpdateStatCraftsmanship("5700".to_string()));
        s.update(Message::UpdateStatControl("5680".to_string()));
        s.update(Message::UpdateStatMaxCp("772".to_string()));
        s.update(Message::ToggleSplendorous(false));

        let eff = s.effective_profile();
        assert_eq!(eff.craftsmanship, 5700);
        assert_eq!(eff.control, 5680);
        assert_eq!(eff.cp, 772);
        assert!(!eff.splendorous_good_bonus);

        // Background OCR auto-sync updates the auto slot silently WITHOUT overwriting manual override!
        s.apply_auto_synced_character_stats(
            DoHJob::Wvr,
            CharacterStatsSyncResult {
                job: DoHJob::Wvr,
                level: Some(100),
                craftsmanship: 5610,
                control: 5590,
                max_cp: 740,
                confidence: 0.98,
            },
        );
        assert_eq!(s.config.active_profile().craftsmanship, 5610);
        assert_eq!(s.config.active_profile().control, 5590);
        assert_eq!(s.config.active_profile().cp, 740);
        let eff_still = s.effective_profile();
        assert_eq!(eff_still.craftsmanship, 5700);
        assert_eq!(eff_still.control, 5680);
        assert_eq!(eff_still.cp, 772);
        assert!(!eff_still.splendorous_good_bonus);

        // Reset clears manual override and immediately restores auto-synced values + auto-detected 1.75x
        s.update(Message::ResetManualStatsOverride);
        assert!(!s.is_manual_stats_override());
        let eff_reset = s.effective_profile();
        assert_eq!(eff_reset.craftsmanship, 5610);
        assert_eq!(eff_reset.control, 5590);
        assert_eq!(eff_reset.cp, 740);
        assert!(eff_reset.splendorous_good_bonus);
        let _ = std::fs::remove_file(&tmp_cfg);

        // 3. Layout regression: Buff pills sit strictly on a lower row than Durability/CP,
        //    no [实时走势|历史复盘] toggle in chart header, no 专家证 checkbox in stats bar,
        //    and sidebar history navigation switches seamlessly between Live, Replay, and Settings.
        let mut live_s = AppState::audit_live_state(false, false);
        let (_, out_live) = render_audit::render_state_to_image(&mut live_s, 1180, 820);
        let live_texts = render_audit::collect_text_shapes(&out_live);
        assert!(live_texts.iter().any(|t| t.text == "最近记录"));
        assert!(live_texts.iter().any(|t| t.text == "#14"));
        assert!(live_texts.iter().any(|t| t.text == "修正"));
        assert!(live_texts.iter().any(|t| t.text == "1.75×"));
        assert!(
            live_texts
                .iter()
                .all(|t| t.text != "历史复盘" && t.text != "实时走势" && t.text != "专家证"),
            "old chart replay toggle and duplicate 专家证 checkbox must be removed"
        );
        let dur_y = live_texts
            .iter()
            .find(|t| t.text.starts_with("耐 "))
            .map(|t| t.rect.min.y)
            .expect("durability row");
        let buff_y = live_texts
            .iter()
            .find(|t| t.text.starts_with("内静"))
            .map(|t| t.rect.min.y)
            .expect("buff pill");
        assert!(
            buff_y > dur_y + 10.0,
            "buff row (y={buff_y}) must be strictly below durability/CP row (y={dur_y})"
        );

        // Override mode renders profile editor modal with 恢复自动 / 高品质倍率 (自动/1.75×/1.50×) / 保存 / 取消
        // and does NOT include specialist toggle (specialist lives in the Decision Recommendation card).
        let mut ov_s = AppState::audit_live_override_state(false);
        let (_, out_ov) = render_audit::render_state_to_image(&mut ov_s, 1180, 820);
        let ov_texts = render_audit::collect_text_shapes(&out_ov);
        assert!(ov_texts.iter().any(|t| t.text == "手动修正"));
        assert!(ov_texts.iter().any(|t| t.text == "恢复自动"));
        assert!(ov_texts.iter().any(|t| t.text == "高品质倍率"));
        assert!(ov_texts.iter().any(|t| t.text == "1.75×"));
        assert!(ov_texts.iter().any(|t| t.text == "1.50×"));
        assert!(
            ov_texts
                .iter()
                .all(|t| t.text != "专家技" && t.text != "专家证")
        );
        // Verify specialist toggle is NOT inside the centered profile editor modal area
        let modal_header = ov_texts
            .iter()
            .find(|t| t.text == "角色属性与职业设置")
            .expect("profile editor modal header");
        let modal_save = ov_texts
            .iter()
            .find(|t| t.text == "保存")
            .expect("profile editor modal save button");
        assert!(
            ov_texts.iter().all(|t| !(t.text == "专家技能"
                && t.rect.min.y >= modal_header.rect.min.y
                && t.rect.max.y <= modal_save.rect.max.y)),
            "specialist toggle must not appear inside the profile editor modal"
        );

        // History detail view from Settings switches back to main area & renders Return button
        let mut rep_s = AppState::audit_live_state(false, false);
        rep_s.update(Message::Navigate(NavPage::Settings));
        assert_eq!(rep_s.page, NavPage::Settings);
        let first_id = rep_s.history_recent[0].id.clone();
        rep_s.update(Message::SelectReplaySession(first_id));
        assert_eq!(rep_s.page, NavPage::Live);
        assert_eq!(rep_s.chart_mode, ChartSourceMode::Replay);
        let (_, out_rep) = render_audit::render_state_to_image(&mut rep_s, 1180, 820);
        let rep_texts = render_audit::collect_text_shapes(&out_rep);
        assert!(rep_texts.iter().any(|t| t.text == "返回当前实时"));
        rep_s.update(Message::SelectLiveSession);
        assert_eq!(rep_s.chart_mode, ChartSourceMode::Live);
    }

    #[test]
    fn ui_polish_no_duplicate_idle_card_scroll_drag_off_switches_icons_and_nonlinear_history_curves()
     {
        use crate::chart::{ChartPoint, compute_chart_x_positions};
        use crate::icon_cache::{cdn_icon_url, resolve_recipe_icon_id};
        use crate::state::chart_points_from_history_session;
        use crate::ui::DESKTOP_SCROLL_SOURCE;

        // 1. Scroll source strictly disables mouse left-click drag-to-scroll on desktop
        const {
            assert!(!DESKTOP_SCROLL_SOURCE.drag);
            assert!(DESKTOP_SCROLL_SOURCE.mouse_wheel);
            assert!(DESKTOP_SCROLL_SOURCE.scroll_bar);
        }

        // 2. Idle Live page has ZERO duplicate status/stats text inside left card
        let mut idle = AppState::audit_live_idle_state(false);
        let (_, out_idle) = render_audit::render_state_to_image(&mut idle, 1180, 820);
        let idle_texts = render_audit::collect_text_shapes(&out_idle);
        assert!(
            idle_texts
                .iter()
                .all(|t| !t.text.contains("按 C 打开角色页")),
            "duplicate crafter stats/sync prompt must be removed from idle left card"
        );
        let sidebar_conn_count = idle_texts
            .iter()
            .filter(|t| {
                t.text.contains("已连接 FF14")
                    && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                    && t.rect.max.y < 820.0 - crate::ui::STATUS_BAR_HEIGHT
            })
            .count();
        assert_eq!(
            sidebar_conn_count, 0,
            "FF14 connection status must not be duplicated inside sidebar craft status panel"
        );
        let status_bar_conn_count = idle_texts
            .iter()
            .filter(|t| {
                t.text.contains("已连接 FF14")
                    && t.rect.min.y >= 820.0 - crate::ui::STATUS_BAR_HEIGHT
            })
            .count();
        assert_eq!(
            status_bar_conn_count, 1,
            "FF14 connection status should appear cleanly once in the bottom status bar"
        );
        // Bottom text buttons "设置" / "深色外观" / "浅色外观" replaced by top-left icon buttons
        assert!(
            idle_texts
                .iter()
                .all(|t| t.text != "设置" && t.text != "深色外观" && t.text != "浅色外观"),
            "sidebar bottom text buttons must be replaced by header icon buttons"
        );

        // 3. Overlay toggle switch has zero horizontal width jitter between OFF and ON
        let mut live = AppState::audit_live_state(false, false);
        live.overlay_enabled = false;
        let (_, out_off) = render_audit::render_state_to_image(&mut live, 1180, 820);
        let preset_x_off = render_audit::collect_text_shapes(&out_off)
            .into_iter()
            .find(|t| t.text == "简洁")
            .map(|t| t.rect.min.x)
            .expect("preset toggle visible when overlay off");

        live.overlay_enabled = true;
        let (_, out_on) = render_audit::render_state_to_image(&mut live, 1180, 820);
        let preset_x_on = render_audit::collect_text_shapes(&out_on)
            .into_iter()
            .find(|t| t.text == "简洁")
            .map(|t| t.rect.min.x)
            .expect("preset toggle visible when overlay on");
        assert!(
            (preset_x_off - preset_x_on).abs() < 0.5,
            "overlay toggle switch must not shift neighboring controls: off={preset_x_off}, on={preset_x_on}"
        );

        // 4. Multi-step history chart curves: proportional step X mapping, food CP normalization,
        //    and non-linear real craft progression in --sim seed history
        let sparse_pts = vec![
            ChartPoint {
                step: 1,
                progress_pct: 0.0,
                quality_pct: 0.0,
                winrate_pct: 80.0,
                durability_pct: 100.0,
                cp_pct: 100.0,
                condition: CraftCondition::Normal,
                action_cn: "坚信".to_string(),
            },
            ChartPoint {
                step: 5,
                progress_pct: 40.0,
                quality_pct: 10.0,
                winrate_pct: 85.0,
                durability_pct: 70.0,
                cp_pct: 82.0,
                condition: CraftCondition::Sturdy,
                action_cn: "高速制作".to_string(),
            },
            ChartPoint {
                step: 11,
                progress_pct: 100.0,
                quality_pct: 100.0,
                winrate_pct: 100.0,
                durability_pct: 30.0,
                cp_pct: 45.0,
                condition: CraftCondition::Good,
                action_cn: "模范制作".to_string(),
            },
        ];
        let xs = compute_chart_x_positions(&sparse_pts, 100.0, 500.0);
        assert_eq!(xs.len(), 3);
        assert!((xs[0] - 100.0).abs() < 1e-3);
        assert!((xs[1] - 300.0).abs() < 1e-3); // (5-1)/(11-1) = 0.4 -> 100 + 200
        assert!((xs[2] - 600.0).abs() < 1e-3);

        // Verify --sim top history session (`sim_seed_04`) is NOT a degenerate straight diagonal line
        let mut sim = AppState::new_for_sim(crate::sim_sandbox::SimScene::Live);
        let top_id = sim.history_recent[0].id.clone();
        sim.select_replay_session(&top_id);
        assert!(sim.replay_points.len() >= 10);
        let diverges = sim
            .replay_points
            .iter()
            .any(|pt| (pt.progress_pct - pt.quality_pct).abs() > 25.0);
        assert!(
            diverges,
            "history replay progress and quality curves must diverge realistically across craft phases"
        );

        // Verify food-boosted CP (step.cp = 764 > rec.cp = 664) normalizes cleanly instead of pegging flat
        let mut rec = sim.selected_replay_record.clone().expect("replay record");
        rec.cp = 664;
        rec.steps[0].cp = 764;
        rec.steps[1].cp = 700;
        let pts = chart_points_from_history_session(&rec);
        assert!((pts[0].cp_pct - 100.0).abs() < 1e-2);
        assert!(
            pts[1].cp_pct < 95.0 && pts[1].cp_pct > 85.0,
            "step 2 CP% should scale against max observed CP (764), got {}",
            pts[1].cp_pct
        );

        // Verify Plan A crafter profile summary sits inside the left sidebar bottom
        // and job/level is NOT duplicated elsewhere
        let idle_job_count = idle_texts
            .iter()
            .filter(|t| t.text.starts_with("裁衣匠 Lv."))
            .count();
        assert_eq!(
            idle_job_count, 1,
            "job/level should appear once in sidebar profile summary, not duplicated elsewhere"
        );
        let idle_fix_rect = idle_texts
            .iter()
            .find(|t| t.text == "修正")
            .map(|t| t.rect)
            .expect("修正 button present in sidebar profile summary");
        assert!(
            idle_fix_rect.max.x <= crate::ui::SIDEBAR_WIDTH + 1.0
                && idle_fix_rect.max.y <= 820.0 - crate::ui::STATUS_BAR_HEIGHT,
            "crafter profile 修正 button ({idle_fix_rect:?}) must be anchored inside sidebar bottom above status bar"
        );
        let _idle_chart_y = idle_texts
            .iter()
            .find(|t| t.text == "进展 · 品质 · 胜率走势")
            .map(|t| t.rect.min.y)
            .expect("telemetry chart header present");

        // 5. Real FFXIV item icon resolution & CDN URL formatting + cached icon render
        let icon_id = resolve_recipe_icon_id(Some(38251), "损毁的水道部件")
            .expect("waterway recipe 38251 must resolve real item icon_id");
        assert!(icon_id > 0);
        assert_eq!(
            cdn_icon_url(icon_id),
            format!("https://cdn.icexiv.top/assets/icons/{icon_id}.webp")
        );
        live.icon_cache.insert_decoded(
            icon_id,
            egui::ColorImage::filled([32, 32], egui::Color32::from_rgb(0x3B, 0x82, 0xF6)),
        );
        let (img_with_icon, _) = render_audit::render_state_to_image(&mut live, 1180, 820);
        assert_eq!((img_with_icon.width(), img_with_icon.height()), (1180, 820));
    }

    #[test]
    fn cargo_test_default_paths_are_strictly_isolated_in_temp_dir() {
        let tmp = std::env::temp_dir();
        let real_xdg_roots: Vec<PathBuf> = [
            dirs::data_local_dir().map(|d| d.join("icexiv-craft-helper")),
            dirs::config_dir().map(|d| d.join("icexiv-craft-helper")),
            dirs::cache_dir().map(|d| d.join("icexiv-craft-helper")),
        ]
        .into_iter()
        .flatten()
        .collect();

        let paths: Vec<(&str, PathBuf)> = vec![
            (
                "telemetry::default_history_db_path",
                telemetry::default_history_db_path(),
            ),
            (
                "AppConfig::default_config_path",
                AppConfig::default_config_path(),
            ),
            (
                "icon_cache::default_icon_cache_dir",
                crate::icon_cache::default_icon_cache_dir(),
            ),
            (
                "rl_models::default_models_dir",
                rl_models::default_models_dir().expect("isolated models dir"),
            ),
            (
                "ModelManagerConfig::default().cache_dir",
                rl_models::ModelManagerConfig::default().cache_dir,
            ),
            (
                "app_updater_config().staging_root",
                app_updater_config(false).staging_root,
            ),
        ];

        for (label, path) in &paths {
            assert!(
                path.starts_with(&tmp),
                "{label} must live under temp_dir ({}), got {}",
                tmp.display(),
                path.display()
            );
            for real in &real_xdg_roots {
                assert!(
                    !path.starts_with(real),
                    "{label} must never resolve inside real user dir ({}), got {}",
                    real.display(),
                    path.display()
                );
            }
        }

        let iso = AppState::new_isolated(None);
        assert!(iso.isolated_mode);
        assert!(iso.config_path.starts_with(&tmp));
        assert_eq!(iso.history_db.path(), std::path::Path::new(":memory:"));
        assert!(
            iso.dat_snapshot.is_none()
                && iso.detected_config_dirs.is_empty()
                && iso.detected_game_dirs.is_empty(),
            "AppState::new_isolated must never scan host FFXIV directories"
        );
    }

    #[test]
    fn recent_history_records_only_after_crafting_actually_starts() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_history_trigger_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create isolated temp dir");
        let tmp_db = tmp_dir.join("history.db");

        let mut state = AppState::new_isolated(None);
        state.config.history_enabled = true;
        state.live.monitoring = true;
        let db = Arc::new(HistoryDb::open(&tmp_db).expect("open isolated history.db"));
        state.history_db = Arc::clone(&db);
        state.telemetry = telemetry::TelemetryManager::new(
            Arc::clone(&db),
            telemetry::TelemetryConfig {
                opt_in: false,
                disable_network: true,
                ..telemetry::TelemetryConfig::default()
            },
        )
        .expect("isolated telemetry manager");
        state.refresh_history_cache();
        assert!(state.history_recent.is_empty());
        assert_eq!(state.history_stats.total_sessions, 0);

        let mut profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        profile.set_specialist(true);
        let spec = damaged_waterway_component_preset(&profile);
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 0);
        let mut worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: profile.clone(),
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        let ingest = |pl: &mut LiveCopilotPipeline,
                      cfg: &SharedWorkerConfig,
                      obs: SynthesisObservation,
                      buff_empty: Option<bool>,
                      ts_ms: u64| {
            pl.ingest_sample(
                "test",
                "FFXIV",
                obs,
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                buff_empty,
                false,
                None,
                cfg,
                None,
                ts_ms,
                None,
            )
            .expect("pipeline ingest")
        };

        let obs_step1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let obs_closed = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };

        // ── Scenario 1: Open synthesis window at Step #1 without taking any action ──
        // Multiple frames (and toggling specialist checkbox before acting) must NOT write to history.db
        let p_open1 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_step1.clone(),
            Some(true),
            1_000,
        );
        state.apply_runtime_sample(p_open1);
        assert!(state.live.is_crafting);
        assert_eq!(state.live.step, 1);
        assert_eq!(state.history_db.storage_stats().unwrap().total_sessions, 0);
        assert!(state.history_recent.is_empty());

        // Toggling specialist UI flag while sitting idle on step #1 must still NOT trigger recording
        worker_cfg.profile.set_specialist(false);
        worker_cfg.solver_rev += 1;
        let p_open2 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_step1.clone(),
            Some(true),
            1_400,
        );
        state.apply_runtime_sample(p_open2);
        state.refresh_history_cache();
        assert_eq!(state.history_db.storage_stats().unwrap().total_sessions, 0);
        assert!(state.history_recent.is_empty());

        // ── Scenario 2: Close / abort synthesis window directly from Step #1 without acting ──
        for i in 0..3 {
            let p_close = ingest(
                &mut pipeline,
                &worker_cfg,
                obs_closed.clone(),
                None,
                2_000 + i * 250,
            );
            assert!(
                p_close.finished_session.is_none(),
                "unstarted step #1 close must not emit finished_session"
            );
            assert!(
                p_close.persist_ops.is_empty(),
                "unstarted step #1 close must not emit DB persist_ops"
            );
            state.apply_runtime_sample(p_close);
        }
        assert!(!state.live.is_crafting);
        assert_eq!(state.history_db.storage_stats().unwrap().total_sessions, 0);
        assert!(state.history_recent.is_empty());
        assert_eq!(state.telemetry_status().pending_count, 0);

        // Even opening with HQ starting quality (> 0 at step #1) and closing without acting must NOT record
        let obs_step1_hq = SynthesisObservation {
            quality: Some(ValuePair::new(4200, 31520)),
            ..obs_step1.clone()
        };
        let p_hq1 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_step1_hq.clone(),
            Some(true),
            4_000,
        );
        state.apply_runtime_sample(p_hq1);
        let p_hq2 = ingest(&mut pipeline, &worker_cfg, obs_step1_hq, Some(true), 4_300);
        state.apply_runtime_sample(p_hq2);
        assert_eq!(state.history_db.storage_stats().unwrap().total_sessions, 0);
        assert!(state.history_recent.is_empty());
        for i in 0..3 {
            let p_close = ingest(
                &mut pipeline,
                &worker_cfg,
                obs_closed.clone(),
                None,
                4_600 + i * 250,
            );
            assert!(p_close.finished_session.is_none());
            assert!(p_close.persist_ops.is_empty());
            state.apply_runtime_sample(p_close);
        }
        assert_eq!(state.history_db.storage_stats().unwrap().total_sessions, 0);
        assert!(state.history_recent.is_empty());

        // ── Scenario 3a: Start crafting (Step #1 -> Step #2+) and abort mid-craft ──
        let p_a1 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_step1.clone(),
            Some(true),
            6_000,
        );
        state.apply_runtime_sample(p_a1);
        assert_eq!(state.history_db.storage_stats().unwrap().total_sessions, 0);
        assert!(state.history_recent.is_empty());

        // Execute first crafting action (e.g. Muscle Memory -> Step #2, progress gained, durability/CP spent)
        let obs_step2 = SynthesisObservation {
            window_open: true,
            step: Some(2),
            durability: Some(ValuePair::new(50, 60)),
            progress: Some(ValuePair::new(2700, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(758, 764)),
            condition: Some(CraftCondition::Malleable),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs {
                muscle_memory: 5,
                confidence: 0.98,
                ..Default::default()
            }),
            confidence: 0.99,
        };
        // StepOnly mode (no hotbar): requires 2 consecutive stable frames of craft_step == 2
        let p_a2_1 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_step2.clone(),
            Some(false),
            6_250,
        );
        state.apply_runtime_sample(p_a2_1);
        assert_eq!(
            state.history_db.storage_stats().unwrap().total_sessions,
            0,
            "1st unconfirmed step-2 frame must wait for 2-frame stability in StepOnly mode"
        );
        let p_a2 = ingest(&mut pipeline, &worker_cfg, obs_step2, Some(false), 6_500);
        state.apply_runtime_sample(p_a2);
        assert_eq!(
            state.history_db.storage_stats().unwrap().total_sessions,
            1,
            "2-frame stable step #2 must materialize the session in history.db"
        );
        assert_eq!(state.history_recent.len(), 1);
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::InProgress
        );
        assert_eq!(state.history_recent[0].total_steps, 2);

        // Close window mid-craft for >10s -> stays Suspended (InProgress) without 10s Aborted timeout!
        for i in 0..4 {
            let p_close = ingest(
                &mut pipeline,
                &worker_cfg,
                obs_closed.clone(),
                None,
                7_000 + i * 3_500,
            );
            assert_eq!(
                p_close.session_snapshot.phase,
                craft_session::SessionPhase::Suspended
            );
            state.apply_runtime_sample(p_close);
        }
        assert_eq!(state.history_recent.len(), 1);
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::InProgress
        );

        // Explicit disconnect (e.g. stop monitoring / shutdown) cleanly finalizes as Aborted
        // internally in history.db while completely hidden from sidebar `history_recent` and counters!
        let tr_disc = pipeline.disconnect(22_000);
        state.apply_session_disconnect(tr_disc);
        assert_eq!(
            state.history_recent.len(),
            0,
            "aborted session must be hidden from sidebar recent history"
        );
        assert_eq!(
            state.history_stats.total_sessions, 0,
            "aborted session must not inflate sidebar total craft count"
        );
        let raw_db_rows = state.history_db.list_recent_sessions(10).expect("raw rows");
        assert_eq!(raw_db_rows.len(), 1);
        assert_eq!(raw_db_rows[0].outcome, telemetry::HistoryOutcome::Aborted);
        assert_eq!(raw_db_rows[0].total_steps, 2);
        let aborted_rec = state
            .history_db
            .load_session(&raw_db_rows[0].id)
            .expect("load aborted session")
            .expect("aborted session exists");
        // `(s_t, a_t)` model: step 1 decision committed; s_2 stayed pending_state with no action taken
        assert_eq!(aborted_rec.steps.len(), 1);
        assert_eq!(aborted_rec.steps[0].seq, 1);
        assert_eq!(aborted_rec.steps[0].step, 1);

        // ── Scenario 3b: Start crafting (Step #1 -> Step #2 -> Completed) ──
        let p_c1 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_step1.clone(),
            Some(true),
            16_000,
        );
        state.apply_runtime_sample(p_c1);
        // Still zero visible sessions until an action is taken in the new craft
        assert_eq!(state.history_recent.len(), 0);

        let obs_c2 = SynthesisObservation {
            window_open: true,
            step: Some(2),
            durability: Some(ValuePair::new(50, 60)),
            progress: Some(ValuePair::new(2700, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(758, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs {
                muscle_memory: 5,
                confidence: 0.98,
                ..Default::default()
            }),
            confidence: 0.99,
        };
        let p_c2_1 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_c2.clone(),
            Some(false),
            16_250,
        );
        state.apply_runtime_sample(p_c2_1);
        let p_c2 = ingest(&mut pipeline, &worker_cfg, obs_c2, Some(false), 16_500);
        state.apply_runtime_sample(p_c2);
        assert_eq!(state.history_recent.len(), 1);
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::InProgress
        );

        let obs_c_done = SynthesisObservation {
            window_open: true,
            step: Some(18),
            durability: Some(ValuePair::new(15, 60)),
            progress: Some(ValuePair::new(11250, 11250)),
            quality: Some(ValuePair::new(31520, 31520)),
            cp: Some(ValuePair::new(140, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        // Large step jump (2 -> 18) + terminal state requires 2-frame jump confirmation + 2-frame PendingTerminal confirmation
        for k in 0..3u64 {
            let p_c_done = ingest(
                &mut pipeline,
                &worker_cfg,
                obs_c_done.clone(),
                Some(true),
                18_000 + k * 250,
            );
            state.apply_runtime_sample(p_c_done);
        }
        assert_eq!(state.history_recent.len(), 1);
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::Completed
        );
        assert!(state.history_recent[0].reached_full_quality());
        assert_eq!(state.history_recent[0].total_steps, 18);

        let done_id = state.history_recent[0].id.clone();
        let done_rec = state
            .history_db
            .load_session(&done_id)
            .expect("load completed session")
            .expect("completed session exists");
        assert_eq!(done_rec.steps.len(), 3);
        assert_eq!(done_rec.steps[0].step, 1);
        assert_eq!(done_rec.steps[1].step, 2);
        assert_eq!(done_rec.steps[2].step, 18);
        assert_eq!(done_rec.steps[2].effective_winrate(), Some(1.0));

        // Selecting replay works seamlessly for the completed session
        state.update(Message::SelectReplaySession(done_id));
        assert_eq!(state.replay_points.len(), 3);

        // ── Scenario 3c: Same-step 0-step specialist action (QuickInnovation) on Step #1 ──
        for i in 0..3 {
            let p_close = ingest(
                &mut pipeline,
                &worker_cfg,
                obs_closed.clone(),
                None,
                20_000 + i * 250,
            );
            state.apply_runtime_sample(p_close);
        }
        worker_cfg.profile.set_specialist(true);
        worker_cfg.solver_rev += 1;
        let p_s1 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_step1.clone(),
            Some(true),
            22_000,
        );
        state.apply_runtime_sample(p_s1);
        assert_eq!(state.history_recent.len(), 1);

        // ── Scenario 3c: Same-step 0-step specialist action (QuickInnovation) via GCD-driven mode ──
        let obs_s1_qi = SynthesisObservation {
            observed_buffs: Some(ObservedCraftingBuffs {
                innovation: 1,
                confidence: 0.97,
                ..Default::default()
            }),
            ..obs_step1
        };
        let gcd_dim = Some(HotbarGcdReading {
            gcd_active: true,
            dimmed_slots: 8,
            eligible_slots: 8,
            dimmed_ratio: 1.0,
            median_v_ratio: 0.55,
            baseline_ready: true,
            elapsed_ms: 0.4,
        });
        let gcd_bright = Some(HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 8,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.4,
        });
        let p_qi_cast = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs_s1_qi.clone(),
                None,
                gcd_dim,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                22_200,
                None,
            )
            .expect("qi cast");
        state.apply_runtime_sample(p_qi_cast);
        let p_qi_rec = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs_s1_qi.clone(),
                None,
                gcd_bright,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                22_400,
                None,
            )
            .expect("qi recover");
        state.apply_runtime_sample(p_qi_rec);
        let p_s1_qi = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs_s1_qi,
                None,
                gcd_bright,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                22_620,
                None,
            )
            .expect("qi settled");
        state.apply_runtime_sample(p_s1_qi);
        assert_eq!(
            state.history_recent.len(),
            2,
            "same-step QuickInnovation via GCD-driven mode is a real crafting action and must start recording"
        );
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::InProgress
        );

        for i in 0..4 {
            let p_close = ingest(
                &mut pipeline,
                &worker_cfg,
                obs_closed.clone(),
                None,
                23_000 + i * 3_500,
            );
            assert_eq!(
                p_close.session_snapshot.phase,
                craft_session::SessionPhase::Suspended
            );
            state.apply_runtime_sample(p_close);
        }
        assert_eq!(state.history_recent.len(), 2);

        // Explicit disconnect cleanly finalizes the Suspended session as hidden Aborted in UI
        // (only the 1 completed session stays visible in sidebar `history_recent`).
        let tr_disc2 = pipeline.disconnect(38_000);
        state.apply_session_disconnect(tr_disc2);
        assert_eq!(state.history_recent.len(), 1);
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::Completed
        );
        let raw_after = state
            .history_db
            .list_recent_sessions(10)
            .expect("raw after");
        assert_eq!(raw_after[0].outcome, telemetry::HistoryOutcome::Aborted);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    #[ignore = "requires live running FF14 window (strictly read-only headless probe)"]
    fn live_ffxiv_readonly_worker_probe() {
        let mut state = AppState::new(None);
        // 1. Verify zero hardcoded fake startup data
        assert!(!state.live.is_crafting);
        assert!(state.live.recipe_name.is_empty());
        assert!(state.live.recommendations.is_empty());

        // 2. Verify real .DAT and real RL model auto-loaded
        assert!(
            state.dat_snapshot.is_some(),
            "AppState::new must auto-load real FFXIV .DAT snapshot"
        );
        assert!(
            state.dat_mapped_skill_count >= 25,
            "expected real mapped crafting skills, got {}",
            state.dat_mapped_skill_count
        );
        assert!(
            state.model_store.current().is_some(),
            "AppState::new must auto-load local RL model into ActiveModelStore"
        );
        println!(
            "[LIVE PROBE] DAT={} ({} skills), Model={} (abi v{})",
            state.dat_status_summary,
            state.dat_mapped_skill_count,
            state.active_model.id,
            state.active_model.abi_version
        );

        // 3. Single-frame direct read-only probe
        let snap = state.dat_snapshot.as_ref().unwrap();
        let probe = crate::runtime::LiveCraftRuntime::probe_live_frame_once(
            snap,
            state.config.roi_calibration,
            u32::from(state.active_profile().cp),
        )
        .expect("live probe must capture real FF14 frame");
        assert!(probe.frame_size.0 > 640 && probe.frame_size.1 > 480);
        assert!(
            probe.mean_luma > 1.0,
            "frame must contain real non-black pixels"
        );
        println!(
            "[LIVE PROBE] Single-frame OK: backend={} window={}({}) dims={}x{} capture={:.1}ms luma={:.1} window_open={} read={:.1}ms",
            probe.backend,
            probe.window_native_id,
            probe.window_class,
            probe.frame_size.0,
            probe.frame_size.1,
            probe.capture_ms,
            probe.mean_luma,
            probe.window_open,
            probe.read_ms
        );

        // 4. Full background worker thread -> AppState channel integration check (headless)
        state.start_monitoring();
        let ctx = egui::Context::default();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while std::time::Instant::now() < deadline && !state.live.window_connected {
            std::thread::sleep(std::time::Duration::from_millis(80));
            state.poll_live_updates(&ctx);
        }
        assert!(
            state.live.window_connected,
            "background worker did not report connected FF14 window: {}",
            state.live.window_status_text
        );
        assert!(state.live.frame_size.is_some());
        println!(
            "[LIVE PROBE] Background worker OK: connected={} status='{}' is_crafting={}",
            state.live.window_connected, state.live.window_status_text, state.live.is_crafting
        );
        state.stop_monitoring();
    }

    #[test]
    fn apply_data_paths_rejects_invalid_and_missing_dat_without_fake_success() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_path_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
        let mut state = AppState::new_isolated(None);
        state.config_path = tmp_dir.join("config.json");

        // 1. Nonexistent path must NOT report fake success and must bump dat_snapshot_rev
        let rev0 = state.dat_snapshot_rev;
        let missing = tmp_dir.join("nonexistent-dir");
        state.update(Message::SetConfigDirOverride(format!(
            "\"{}\"",
            missing.display()
        )));
        state.update(Message::ApplyDataPaths);

        assert!(state.dat_snapshot.is_none());
        assert!(state.dat_snapshot_rev > rev0);
        assert!(
            state
                .dat_load_error
                .as_deref()
                .is_some_and(|e| e.contains("目录不存在")),
            "expected explicit missing-dir error, got: {:?}",
            state.dat_load_error
        );
        assert!(
            state
                .notice_banner
                .as_deref()
                .is_some_and(|b| b.contains("未生效") && b.contains("目录不存在")),
            "must not show fake success banner, got: {:?}",
            state.notice_banner
        );
        // Quoted input must be cleaned
        assert!(!state.config_dir_input.contains('"'));

        // 2. Valid config dir with FFXIV.cfg + FFXIV_CHR* missing .DAT files must report real error
        let rev1 = state.dat_snapshot_rev;
        let cfg_root = tmp_dir
            .join("FF14")
            .join("最终幻想XIV")
            .join("game")
            .join("My Games")
            .join("FINAL FANTASY XIV - A Realm Reborn");
        let chr_dir = cfg_root.join("FFXIV_CHR0040000000000001");
        std::fs::create_dir_all(&chr_dir).expect("mkdir chr");
        std::fs::write(cfg_root.join("FFXIV.cfg"), b"[Display]\nScreenWidth 1920\n")
            .expect("write cfg");

        state.update(Message::SetConfigDirOverride(format!(
            "\"{}\"",
            chr_dir.display()
        )));
        state.update(Message::ApplyDataPaths);

        assert!(state.dat_snapshot.is_none());
        assert!(state.dat_snapshot_rev > rev1);
        // Smart level resolution should have normalized input to parent config root
        assert_eq!(state.active_config_dir.as_deref(), Some(cfg_root.as_path()));
        assert_eq!(
            state.config.selected_character_id.as_deref(),
            Some("FFXIV_CHR0040000000000001")
        );
        assert!(
            state
                .dat_load_error
                .as_deref()
                .is_some_and(|e| e.contains(".DAT")),
            "expected missing .DAT error, got: {:?}",
            state.dat_load_error
        );
        assert!(
            state
                .notice_banner
                .as_deref()
                .is_some_and(|b| b.contains("未生效")),
            "must not show fake success banner, got: {:?}",
            state.notice_banner
        );

        // 3. ResetDataPathsToAuto clears manual overrides and re-syncs inputs to auto-detected paths
        state.update(Message::ResetDataPathsToAuto);
        assert!(state.config.ffxiv_config_dir_override.is_none());
        assert!(state.config.ffxiv_game_dir_override.is_none());
        let expected_cfg = state
            .detected_config_dirs
            .first()
            .map(|d| d.path.display().to_string())
            .unwrap_or_default();
        let expected_game = state
            .detected_game_dirs
            .first()
            .map(|d| d.path.display().to_string())
            .unwrap_or_default();
        assert_eq!(state.config_dir_input, expected_cfg);
        assert_eq!(state.game_dir_input, expected_game);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn capture_backend_preference_persists_and_backward_compat_config_json() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_craft_helper_cap_pref_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
        let cfg_path = tmp_dir.join("config.json");

        // Legacy config without capture_backend_preference defaults to Auto
        std::fs::write(&cfg_path, r#"{"theme_mode":"light"}"#).expect("write legacy");
        let legacy = AppConfig::load_from(&cfg_path);
        assert_eq!(
            legacy.capture_backend_preference,
            platform::CaptureBackendPreference::Auto
        );

        // Switching preference via Message persists cleanly
        let mut state = AppState::new_isolated(None);
        state.config_path = cfg_path.clone();
        state.isolated_mode = false;
        state.update(Message::SetCaptureBackendPreference(
            platform::CaptureBackendPreference::PrintWindow,
        ));
        assert_eq!(
            state.config.capture_backend_preference,
            platform::CaptureBackendPreference::PrintWindow
        );
        let reloaded = AppConfig::load_from(&cfg_path);
        assert_eq!(
            reloaded.capture_backend_preference,
            platform::CaptureBackendPreference::PrintWindow
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn no_dat_guidance_banner_settings_copy_and_overlay_warning() {
        let mut state = AppState::audit_live_idle_state(false);
        state.dat_snapshot = None;
        state.detected_config_dirs.clear();
        state.detected_game_dirs.clear();
        state.characters.clear();
        state.dat_diagnostics.clear();
        state.dat_mapped_skill_count = 0;
        state.dat_status_summary = "未检测到角色配置目录".to_string();
        state.dat_load_error = None;

        // 1. Live page shows prominent no-DAT callout & CTA button
        let (_, out_live) = render_audit::render_state_to_image(&mut state, 1180, 820);
        let live_texts = render_audit::collect_text_shapes(&out_live);
        assert!(
            live_texts
                .iter()
                .any(|t| t.text.contains("尚未检测到 FF14 角色配置目录")),
            "expected no-DAT guidance banner on Live page"
        );
        assert!(
            live_texts.iter().any(|t| t.text == "前往设置配置目录"),
            "expected CTA button to Settings on Live page"
        );

        // 2. Overlay snapshot clearly explains missing .DAT directory
        let hud = state.build_overlay_hud_snapshot();
        assert!(!hud.dat_loaded);
        assert!(
            hud.info_hint
                .as_deref()
                .is_some_and(|h| h.contains("未加载 FF14 角色配置目录")),
            "overlay must explicitly inform user when .DAT is missing"
        );

        // 3. Clicking CTA switches to Settings and requests auto-scroll into view even at 1180x820
        state.update(Message::NavigateToFfxivPathsSettings);
        assert_eq!(state.page, NavPage::Settings);
        assert!(state.scroll_to_ffxiv_paths);
        let (_, out_scrolled) = render_audit::render_state_to_image(&mut state, 1180, 820);
        assert!(!state.scroll_to_ffxiv_paths);
        let scrolled_texts = render_audit::collect_text_shapes(&out_scrolled);
        assert!(
            scrolled_texts
                .iter()
                .any(|t| t.text == "FFXIV 目录与角色档案"),
            "auto-scroll must bring FFXIV directory card into view"
        );
        assert!(
            scrolled_texts
                .iter()
                .any(|t| t.text == "保存路径并重新扫描"),
            "auto-scroll must bring path action bar into view"
        );

        // 4. Settings Tab 2 (游戏与目录) renders clean Chinese copy & capture selector, zero banned jargon/paths
        let mut settings = AppState::audit_settings_state(false);
        settings.settings_tab = crate::state::SettingsTab::Game;
        let (_, out_settings) = render_audit::render_state_to_image(&mut settings, 1180, 960);
        let stexts = render_audit::collect_text_shapes(&out_settings);
        assert!(stexts.iter().any(|t| t.text == "FFXIV 目录与角色档案"));
        assert!(stexts.iter().any(|t| t.text == "抓帧方案"));
        assert!(stexts.iter().any(|t| t.text == "保存路径并重新扫描"));
        assert!(stexts.iter().any(|t| t.text == "恢复自动探测"));
        for banned in [
            "配置覆盖",
            "游戏覆盖",
            "ExplicitOverride",
            "AutoDetected",
            "~/.config/icexiv-craft-helper/config.json",
            "~/.local/share/icexiv-craft-helper/history.db",
        ] {
            assert!(
                stexts.iter().all(|t| !t.text.contains(banned)),
                "banned legacy copy/path leaked in Settings UI: {banned}"
            );
        }
    }

    #[test]
    fn commit1_job_switching_and_per_job_manual_stats_override() {
        let mut s = AppState::audit_live_idle_state(false);
        assert_eq!(s.config.selected_job, craft_sim::DoHJob::Wvr);

        // Manually enter override for Wvr
        s.update(Message::EnterManualStatsOverride);
        s.update(Message::UpdateStatCraftsmanship("5800".to_string()));
        assert!(s.is_manual_stats_override());
        assert_eq!(s.effective_profile().craftsmanship, 5800);

        // Switch to Blacksmith (Bsm): must NOT inherit Wvr's manual override!
        s.update(Message::SelectJob(craft_sim::DoHJob::Bsm));
        assert_eq!(s.config.selected_job, craft_sim::DoHJob::Bsm);
        assert!(!s.is_manual_stats_override());
        assert_ne!(s.effective_profile().craftsmanship, 5800);

        // Switch back to Wvr: Wvr's manual override is preserved!
        s.update(Message::SelectJob(craft_sim::DoHJob::Wvr));
        assert!(s.is_manual_stats_override());
        assert_eq!(s.effective_profile().craftsmanship, 5800);
    }

    #[test]
    fn commit1_overlay_decoupling_anchor_idle_hide_missing_hotbar_and_fixed_width() {
        let mut s = AppState::audit_live_state(false, false);

        // 1. P0-05: Turning off craft_hud while hotbar_highlight is ON must emit ZERO HudCard,
        //    while LAYER_HOTBAR_HIGHLIGHT still carries highlight rects!
        if let Some(top1) = s.live.recommendations.first_mut() {
            top1.hotbar_slot_rect = Some(ffprofile::PixelRect {
                x: 400.0,
                y: 800.0,
                width: 44.0,
                height: 44.0,
            });
        }
        s.update(Message::ToggleOverlayLayer {
            layer: "craft_hud",
            enabled: false,
        });
        s.update(Message::ToggleOverlayLayer {
            layer: "hotbar_highlight",
            enabled: true,
        });
        let mask = s.config.overlay_layers.to_mask();
        assert!(!mask.is_enabled(crate::overlay_builders::LAYER_CRAFT_HUD));
        assert!(mask.is_enabled(crate::overlay_builders::LAYER_HOTBAR_HIGHLIGHT));
        let hud = s.build_overlay_hud_snapshot();
        let scene = crate::overlay_builders::build_expert_copilot_scene(&hud);
        let filtered = scene.filter_by_mask(mask);
        assert!(
            filtered.items.iter().all(|i| !matches!(
                i.primitive,
                overlay::OverlayPrimitive::HudCard { .. }
                    | overlay::OverlayPrimitive::HudStrip { .. }
            )),
            "HUD card/strip must not be rendered when craft_hud is disabled"
        );
        assert!(
            filtered.count_in_layer(crate::overlay_builders::LAYER_HOTBAR_HIGHLIGHT) > 0,
            "Hotbar highlight must stay visible when craft_hud is disabled"
        );

        // 2. P0-06: Anchor switching & idle auto-hide
        s.update(Message::ToggleOverlayLayer {
            layer: "craft_hud",
            enabled: true,
        });
        s.update(Message::SetOverlayAnchor(
            crate::config::OverlayAnchor::BottomLeft,
        ));
        assert_eq!(
            s.build_overlay_hud_snapshot().anchor,
            overlay::HudAnchor::BottomLeft
        );

        let mut idle = AppState::audit_live_idle_state(false);
        idle.dat_snapshot = None;
        idle.sim_mode = true; // simulate dat_loaded = true
        idle.update(Message::SetOverlayHideWhenIdle(true));
        let idle_scene =
            crate::overlay_builders::build_expert_copilot_scene(&idle.build_overlay_hud_snapshot());
        assert!(
            idle_scene.is_empty(),
            "idle overlay must auto-hide when overlay_hide_when_idle is true"
        );
        idle.update(Message::SetOverlayHideWhenIdle(false));
        let idle_capsule =
            crate::overlay_builders::build_expert_copilot_scene(&idle.build_overlay_hud_snapshot());
        assert_eq!(idle_capsule.len(), 1);
        if let overlay::OverlayPrimitive::HudStrip {
            height,
            metrics_line,
            sparkline,
            ..
        } = &idle_capsule.items[0].primitive
        {
            assert!(
                *height <= 40.0,
                "idle fallback must be a compact ~36px single-line pill, got {height}"
            );
            assert!(
                metrics_line.is_empty() && sparkline.is_none(),
                "idle pill must be single-line without metrics or sparkline"
            );
        } else {
            panic!("expected compact HudStrip idle pill");
        }

        // 3. P0-07 & P1-10: Missing-from-hotbar alert + fixed strip width/height under long warning
        let normal_scene =
            crate::overlay_builders::build_expert_copilot_scene(&s.build_overlay_hud_snapshot());
        let (normal_w, normal_h) = normal_scene
            .items
            .iter()
            .find_map(|i| match i.primitive {
                overlay::OverlayPrimitive::HudStrip { width, height, .. } => Some((width, height)),
                _ => None,
            })
            .expect("normal HudStrip");
        assert!(
            (72.0..=84.0).contains(&normal_h),
            "horizontal HUD strip height must stay compact (~74-84px), got {normal_h}"
        );

        if let Some(top1) = s.live.recommendations.first_mut() {
            top1.missing_from_hotbar = true;
            top1.keybind = None;
        }
        s.live.low_winrate_warning = Some(
            "开局满品率极低，请立刻核对食物、药水、主手 1.75x 肝武配置以及当前生产职业三围是否正确！"
                .to_string(),
        );
        let warn_scene =
            crate::overlay_builders::build_expert_copilot_scene(&s.build_overlay_hud_snapshot());
        let (warn_w, warn_h) = warn_scene
            .items
            .iter()
            .find_map(|i| match i.primitive {
                overlay::OverlayPrimitive::HudStrip { width, height, .. } => Some((width, height)),
                _ => None,
            })
            .expect("warn HudStrip");
        assert!(
            (normal_w - warn_w).abs() < 0.5 && (normal_h - warn_h).abs() < 0.5,
            "HUD strip dimensions must stay fixed under long warning text ({normal_w}x{normal_h} vs {warn_w}x{warn_h})"
        );
    }

    #[test]
    fn commit1_overlay_enabled_persistence_system_theme_and_confirmations() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_craft_commit1_cfg_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let cfg_path = tmp_dir.join("config.json");

        let mut s = AppState::audit_settings_state(false);
        s.config_path = cfg_path.clone();
        s.sim_mode = false;

        // P1-11: overlay_enabled persists to config.json
        assert!(!s.config.overlay_enabled);
        s.update(Message::ToggleOverlay);
        assert!(s.overlay_enabled);
        assert!(s.config.overlay_enabled);
        let reloaded = AppConfig::load_from(&cfg_path);
        assert!(reloaded.overlay_enabled);

        // P0-09: ThemeMode::System honors detected OS dark mode
        s.update(Message::SetThemeMode(ThemeMode::System));
        s.sync_system_theme(Some(true));
        assert!(s.is_dark_effective());
        assert!(s.palette().dark);
        s.sync_system_theme(Some(false));
        assert!(!s.is_dark_effective());
        assert!(!s.palette().dark);

        // P0-08: Destructive confirmation for clear history & retention tightening
        let initial_sessions = s.history_stats.total_sessions;
        assert!(initial_sessions > 0);
        s.update(Message::RequestClearHistoryDb);
        assert!(s.confirm_clear_history_at.is_some());
        assert_eq!(s.history_stats.total_sessions, initial_sessions);
        s.update(Message::CancelClearHistoryDb);
        assert!(s.confirm_clear_history_at.is_none());

        s.update(Message::SetHistoryMaxDays(Some(30)));
        assert_eq!(
            s.pending_retention_change,
            Some(crate::state::PendingRetentionChange::MaxDays(Some(30)))
        );
        assert_eq!(s.config.history_max_days, Some(90));
        s.update(Message::CancelRetentionChange);
        assert!(s.pending_retention_change.is_none());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn commit1_model_cold_start_discovers_installed_models_dir() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_craft_commit1_models_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let models_dir = tmp_dir.join("models");
        let cache_dir = tmp_dir.join("cache");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::create_dir_all(&cache_dir).unwrap();

        let cfg = rl_models::ModelManagerConfig {
            models_dir: models_dir.clone(),
            cache_dir: cache_dir.clone(),
            dev_rl_dir: Some(tmp_dir.join("no-dev-dir")),
            ..Default::default()
        };
        let mgr = rl_models::ModelManager::new(cfg).unwrap();
        assert!(mgr.discover_installed_models().is_empty());
        assert!(mgr.load_cached_manifest().is_none());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn commit2_settings_four_tabs_history_filter_delete_stats_validation_and_notices() {
        // 1. Settings 4 tabs render cleanly with zero banned jargon across all tabs
        for tab in crate::state::SettingsTab::ALL {
            let mut s = AppState::audit_settings_state(false);
            s.settings_tab = tab;
            let (_, out) = render_audit::render_state_to_image(&mut s, 1180, 920);
            let texts = render_audit::collect_text_shapes(&out);
            assert!(
                texts.iter().any(|t| t.text == tab.label()),
                "Settings tab {:?} label missing",
                tab
            );
            assert!(
                texts.iter().any(|t| t.text == "返回实时助手"),
                "Back button missing on Settings tab {:?}",
                tab
            );
            for banned in [
                "ExplicitOverride",
                "EorzeaConfig",
                "SQLite",
                "WAL",
                "ADDON.DAT 布局框",
                "视觉 OCR ROI",
                "ROI 校准偏移",
                "配置覆盖",
                "游戏覆盖",
                "~/.config/icexiv-craft-helper/config.json",
                "~/.local/share/icexiv-craft-helper/history.db",
            ] {
                assert!(
                    texts.iter().all(|t| !t.text.contains(banned)),
                    "banned jargon '{banned}' leaked on Settings tab {:?}",
                    tab
                );
            }
        }

        // 2. Readable multi-character label formatting
        let sample_ch = ffprofile::CharacterDir {
            id: "FFXIV_CHR0000000000021D92".to_string(),
            path: PathBuf::from(r"D:\最终幻想XIV\FFXIV_CHR0000000000021D92"),
            modified: Some(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_798_218_600)),
        };
        let lbl = crate::state::format_character_button_label(0, &sample_ch);
        assert!(lbl.starts_with("角色 1 (…21D92)"));
        assert!(lbl.contains("活跃"));

        // 3. History filtering, pagination, single delete, and replay step table
        let mut live = AppState::audit_live_replay_state(false);
        let total_before = live.history_stats.total_sessions;
        assert!(total_before >= 3);
        let full_count = live
            .history_recent
            .iter()
            .filter(|r| crate::state::HistoryFilter::FullQuality.matches(r))
            .count();
        let broken_count = live
            .history_recent
            .iter()
            .filter(|r| crate::state::HistoryFilter::Broken.matches(r))
            .count();
        assert!(full_count >= 1);
        assert!(broken_count >= 1);
        live.update(Message::LoadMoreHistory);
        assert_eq!(live.history_display_limit, 60);

        let (_, out_replay) = render_audit::render_state_to_image(&mut live, 1180, 960);
        let replay_texts = render_audit::collect_text_shapes(&out_replay);
        assert!(
            replay_texts.iter().any(|t| t.text == "步骤明细表"),
            "Replay detail view must render 步骤明细表"
        );
        assert!(
            replay_texts
                .iter()
                .all(|t| !t.text.contains("引擎 RL-PUCT") && !t.text.contains("引擎 RL-SH")),
            "Replay detail view must not leak 引擎 RL-PUCT / RL-SH"
        );

        let del_id = live.selected_replay_id.clone().expect("selected replay");
        live.update(Message::DeleteReplaySession(del_id));
        assert_eq!(live.history_stats.total_sessions, total_before - 1);
        assert_eq!(live.chart_mode, crate::chart::ChartSourceMode::Live);

        // Verify sidebar never shows any 中断 (Aborted) badge or row even if history.db has one
        assert!(
            replay_texts.iter().all(|t| t.text != "中断"),
            "sidebar and replay UI must never render 中断 badges"
        );
        assert!(
            live.history_recent
                .iter()
                .all(|r| r.outcome != telemetry::HistoryOutcome::Aborted),
            "history_recent must exclude all Aborted rows"
        );

        // 4. Manual stats validation & cancel/apply flow
        live.update(Message::EnterManualStatsOverride);
        assert!(live.stats_editing);
        live.update(Message::UpdateStatCraftsmanship("50".to_string()));
        assert!(live.stats_validation_error.is_some());
        live.update(Message::ApplyManualStatsEdit);
        assert!(live.stats_editing, "invalid stats must stay in edit mode");
        live.update(Message::UpdateStatCraftsmanship("5800".to_string()));
        live.update(Message::ApplyManualStatsEdit);
        assert!(!live.stats_editing);
        assert_eq!(live.effective_profile().craftsmanship, 5800);

        // 5. Notice banner auto-dismisses info after 4s, keeps error until dismissed
        live.set_notice("操作成功");
        if let Some(ref mut nb) = live.notice_banner {
            nb.created_at = std::time::Instant::now() - std::time::Duration::from_secs(5);
        }
        let ctx = egui::Context::default();
        live.tick_ephemeral_timers(&ctx);
        assert!(live.notice_banner.is_none());

        live.set_error_notice("严重错误");
        if let Some(ref mut nb) = live.notice_banner {
            nb.created_at = std::time::Instant::now() - std::time::Duration::from_secs(10);
        }
        live.tick_ephemeral_timers(&ctx);
        assert!(live.notice_banner.is_some());
    }

    #[test]
    fn winfix2_step1_ocr_noise_never_writes_history_and_cp_jitter_never_triggers_signal_b() {
        let mut state = AppState::new_isolated(None);
        state.config.selected_job = DoHJob::Wvr;
        state.config.active_profile_mut().cp = 664;
        state.config.active_profile_mut().craftsmanship = 5300;
        state.config.active_profile_mut().control = 5100;

        let profile = state.effective_profile();
        let spec =
            craft_session::recipe_spec_from_id(38124, &profile).expect("cosmic rope spec 38124");
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let mut pipeline = LiveCopilotPipeline::new(spec, 0);
        let obs_closed = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };

        let ingest = |pl: &mut LiveCopilotPipeline, obs: SynthesisObservation, ts_ms: u64| {
            pl.ingest_sample(
                "mock-win",
                "FFXIV",
                obs,
                None,
                None,
                2.0,
                1.0,
                (1626, 828),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                true,
                None,
                &worker_cfg,
                None,
                ts_ms,
                None,
            )
            .expect("ingest")
        };

        // 1. Reproduce Video 3: Step #1 with OCR-clipped 2/6522 progress & 2/12522 quality & CP=12/12
        let obs_noise_1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(80, 80)),
            progress: Some(ValuePair::new(2, 6522)),
            quality: Some(ValuePair::new(2, 12522)),
            cp: Some(ValuePair::new(12, 12)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.85,
        };
        for ts in [1_000u64, 1_300, 1_600] {
            let p = ingest(&mut pipeline, obs_noise_1.clone(), ts);
            state.apply_runtime_sample(p);
        }
        assert_eq!(
            state.history_db.storage_stats().unwrap().total_sessions,
            0,
            "step #1 OCR noise (progress=2/6522, quality=2/12522, cp=12/12) must NEVER write to history.db"
        );

        // 2. Reproduce Video 1: Idle CP OCR jitter (664 -> 666, 664 -> 660, 664 -> 12) must NOT trigger Signal B
        for (idx, cp_val) in [664u32, 666, 664, 660, 664, 12, 664].iter().enumerate() {
            let obs_cp = SynthesisObservation {
                window_open: true,
                step: Some(1),
                durability: Some(ValuePair::new(80, 80)),
                progress: Some(ValuePair::new(0, 4500)),
                quality: Some(ValuePair::new(0, 10500)),
                cp: Some(ValuePair::new(*cp_val, 664)),
                condition: Some(CraftCondition::Normal),
                crafter_level: Some(100),
                observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
                confidence: 0.90,
            };
            let p = ingest(&mut pipeline, obs_cp, 2_000 + idx as u64 * 200);
            assert!(
                !p.casting_transition.is_casting_transition,
                "idle CP jitter ({cp_val}) must NOT trigger Signal B settling: {:?}",
                p.casting_transition
            );
            state.apply_runtime_sample(p);
        }

        // Close without executing any skill -> still 0 rows in history.db
        for i in 0..4 {
            let p_close = ingest(&mut pipeline, obs_closed.clone(), 4_000 + i * 250);
            state.apply_runtime_sample(p_close);
        }
        assert_eq!(
            state.history_db.storage_stats().unwrap().total_sessions,
            0,
            "closing an unstarted noisy craft must leave history.db completely empty"
        );
    }

    #[test]
    fn winfix2_panel_drag_grace_and_reopen_stitching_never_splits_history() {
        let mut state = AppState::new_isolated(None);
        state.config.selected_job = DoHJob::Wvr;
        state.config.active_profile_mut().cp = 664;
        state.config.active_profile_mut().craftsmanship = 5300;
        state.config.active_profile_mut().control = 5100;

        let profile = state.effective_profile();
        let spec =
            craft_session::recipe_spec_from_id(38124, &profile).expect("cosmic rope spec 38124");
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let mut pipeline = LiveCopilotPipeline::new(spec, 0);
        let obs_closed = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };

        let feed = |pipeline: &mut LiveCopilotPipeline,
                    state: &mut AppState,
                    obs: SynthesisObservation,
                    offset: (f32, f32),
                    ts: u64| {
            let mut p = pipeline
                .ingest_sample(
                    "mock-win",
                    "FFXIV",
                    obs,
                    None,
                    None,
                    2.0,
                    1.0,
                    (1626, 828),
                    None,
                    SynthesisWindowRois::default().with_normal_hq_offset(),
                    Some(true),
                    true,
                    None,
                    &worker_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("ingest");
            p.synthesis_relocation_offset = offset;
            state.apply_runtime_sample(p);
        };

        // Start cosmic rope craft (4500/10500/80) -> Step 1 -> Step 21
        let obs_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(80, 80)),
            progress: Some(ValuePair::new(0, 4500)),
            quality: Some(ValuePair::new(0, 10500)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.96,
        };
        let obs_s21 = SynthesisObservation {
            window_open: true,
            step: Some(21),
            durability: Some(ValuePair::new(30, 80)),
            progress: Some(ValuePair::new(2430, 4500)),
            quality: Some(ValuePair::new(10500, 10500)),
            cp: Some(ValuePair::new(210, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.96,
        };
        feed(&mut pipeline, &mut state, obs_s1, (0.0, 0.0), 1_000);
        // Large step jump 1 -> 21 confirmed by 2 consecutive frames
        feed(
            &mut pipeline,
            &mut state,
            obs_s21.clone(),
            (0.0, 0.0),
            1_750,
        );
        feed(
            &mut pipeline,
            &mut state,
            obs_s21.clone(),
            (0.0, 0.0),
            2_000,
        );
        assert_eq!(state.history_recent.len(), 1);
        assert_eq!(state.live.recipe_id, Some(38124));
        assert_eq!(
            state.live.recipe_category,
            crate::state::RecipeCategory::Cosmic
        );
        let original_session_id = state.history_recent[0].id.clone();

        // Phase A: Short 2.4s panel drag (< 4.5s grace window) -> must NOT finalize or split!
        for i in 0..8 {
            feed(
                &mut pipeline,
                &mut state,
                obs_closed.clone(),
                (0.0, 0.0),
                2_500 + i * 300,
            );
        }
        assert_eq!(state.history_recent.len(), 1);
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::InProgress,
            "2.4s drag dropout must stay InProgress during grace window"
        );
        feed(
            &mut pipeline,
            &mut state,
            obs_s21.clone(),
            (180.0, 90.0),
            5_200,
        );
        assert_eq!(state.history_recent.len(), 1);
        assert_eq!(state.history_recent[0].id, original_session_id);
        assert_eq!(state.live.synthesis_relocation_offset, (180.0, 90.0));

        // Phase B: Long 12.0s+ occlusion -> stays Suspended indefinitely (NEVER aborts/splits on 10s timeout!),
        // and re-entering the SAME craft at step 22 seamlessly resumes the exact same `original_session_id`!
        for i in 0..5 {
            feed(
                &mut pipeline,
                &mut state,
                obs_closed.clone(),
                (0.0, 0.0),
                6_000 + i * 3_000,
            );
        }
        assert_eq!(
            state.history_recent.len(),
            1,
            "12s+ occlusion must keep the suspended craft InProgress without Aborted split"
        );
        assert_eq!(state.history_recent[0].id, original_session_id);
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::InProgress
        );

        let obs_s22 = SynthesisObservation {
            step: Some(22),
            durability: Some(ValuePair::new(20, 80)),
            progress: Some(ValuePair::new(3600, 4500)),
            cp: Some(ValuePair::new(192, 664)),
            ..obs_s21
        };
        // StepOnly mode requires 2 consecutive frames to advance 21 -> 22
        feed(
            &mut pipeline,
            &mut state,
            obs_s22.clone(),
            (210.0, 110.0),
            20_000,
        );
        feed(&mut pipeline, &mut state, obs_s22, (210.0, 110.0), 20_250);
        assert_eq!(
            state.history_recent.len(),
            1,
            "re-acquiring same craft after >10s occlusion must NOT split history"
        );
        assert_eq!(
            state.history_recent[0].id, original_session_id,
            "same craft resumed after >10s occlusion must keep exact same session_id"
        );
        assert_eq!(
            state.history_recent[0].outcome,
            telemetry::HistoryOutcome::InProgress
        );
        assert_eq!(state.history_recent[0].total_steps, 22);

        // Explicit disconnect cleanly finalizes as hidden Aborted (never surfaces as 中断 in UI sidebar)
        let tr_disc = pipeline.disconnect(25_000);
        state.apply_session_disconnect(tr_disc);
        assert_eq!(
            state.history_recent.len(),
            0,
            "aborted craft must not surface as 中断 in UI sidebar"
        );
        let raw_mid = state.history_db.list_recent_sessions(5).expect("raw mid");
        assert_eq!(raw_mid.len(), 1);
        assert_eq!(raw_mid[0].outcome, telemetry::HistoryOutcome::Aborted);
    }

    #[test]
    fn winfix2_debug_overlay_includes_character_parameter_exp_and_live_followed_synthesis() {
        let mk_entry_bytes = |name: &str, x_pct: f32, y_pct: f32, w: u16, h: u16, scale: f32| {
            let mut b = [0u8; 32];
            b[0..4].copy_from_slice(&icexiv_data::dat::addon::addon_name_crc(name).to_le_bytes());
            b[4..8].copy_from_slice(&x_pct.to_le_bytes());
            b[8..12].copy_from_slice(&y_pct.to_le_bytes());
            b[12..16].copy_from_slice(&scale.to_le_bytes());
            b[16..20].copy_from_slice(&0u32.to_le_bytes());
            b[20..22].copy_from_slice(&w.to_le_bytes());
            b[22..24].copy_from_slice(&h.to_le_bytes());
            b[24] = icexiv_data::dat::AddonAnchor::Center as u8;
            b[25] = 0;
            b[27] = 255;
            b
        };
        let entries = [
            mk_entry_bytes("Synthesis", 50.0, 45.0, 476, 379, 1.0),
            mk_entry_bytes("Character", 22.0, 48.0, 736, 622, 0.85),
            mk_entry_bytes("RecipeNote", 50.0, 48.0, 680, 560, 1.0),
            mk_entry_bytes("WKSRecipeNotebook", 50.0, 50.0, 660, 540, 1.0),
            mk_entry_bytes("_ParameterWidget", 50.0, 88.0, 512, 44, 1.0),
        ];
        let mut raw_addon = vec![0u8; 0x70];
        raw_addon[16..20].copy_from_slice(b"ADDN");
        raw_addon[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for eb in &entries {
            raw_addon.extend_from_slice(eb);
        }
        raw_addon.extend_from_slice(&16u32.to_le_bytes());
        raw_addon.extend_from_slice(&1u32.to_le_bytes());
        raw_addon.extend_from_slice(&2u16.to_le_bytes());
        raw_addon.extend_from_slice(&4u16.to_le_bytes());
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
        for _ in 0..4 {
            raw_addon.extend_from_slice(&0u32.to_le_bytes());
        }
        let addon =
            icexiv_data::dat::AddonData::parse(&raw_addon).expect("parse synthetic ADDON.DAT");

        let cfg = icexiv_data::dat::FfxivCfg {
            screen_width: 1626,
            screen_height: 828,
            ..Default::default()
        };

        let snap = ffprofile::FfxivProfileSnapshot {
            config_dir: PathBuf::from("mock"),
            character_dir: PathBuf::from("mock/FFXIV_CHR_TEST"),
            character_id: "FFXIV_CHR_TEST".to_string(),
            cfg,
            addon,
            hotbar: icexiv_data::dat::HotbarData::default(),
            common: icexiv_data::dat::CommonDat::default(),
            keybind: icexiv_data::dat::KeybindData::default(),
            control_mode: ffprofile::ControlMode::KeyboardMouse,
            control0: None,
            control1: None,
            gearset: None,
            file_timestamps: Default::default(),
            loaded_at: std::time::SystemTime::now(),
        };

        let mut state = AppState::new_isolated(None);
        state.config.overlay_preset = crate::config::OverlayPresetMode::Debug;
        state.config.overlay_layers =
            crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Debug);
        state.dat_snapshot = Some(snap);
        state.live.frame_size = Some((1626, 828));
        state.live.cp = ValuePair::new(580, 664);

        // A. When Synthesis and Character are NOT open: hide all unopened popup frames & ROIs
        //    (Character / RecipeNote / WKSRecipeNotebook / Synthesis), keeping only persistent HUD widgets.
        state.live.is_crafting = false;
        state.live.character_panel_open = false;
        state.live.synthesis_window_rect = None;
        state.live.last_observation = Some(SynthesisObservation {
            window_open: false,
            cp: Some(ValuePair::new(580, 664)),
            ..Default::default()
        });
        let closed_scene = state.build_live_overlay_scene();
        let closed_layout_labels: Vec<&str> = closed_scene
            .items
            .iter()
            .filter(|i| i.layer == crate::overlay_builders::LAYER_ADDON_LAYOUT)
            .filter_map(|i| match &i.primitive {
                overlay::OverlayPrimitive::Label { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let closed_roi_labels: Vec<&str> = closed_scene
            .items
            .iter()
            .filter(|i| i.layer == crate::overlay_builders::LAYER_VISION_ROIS)
            .filter_map(|i| match &i.primitive {
                overlay::OverlayPrimitive::Label { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        for forbidden in [
            "Character",
            "角色面板",
            "RecipeNote",
            "制作笔记",
            "WKSRecipeNotebook",
            "宇宙制作笔记",
            "Synthesis",
            "制作作业",
            "ROI: 作业精度",
            "ROI: 加工精度",
            "ROI: 制作力",
            "状态页角标",
        ] {
            assert!(
                closed_layout_labels.iter().all(|t| !t.contains(forbidden)),
                "unopened popup '{forbidden}' must be hidden from LAYER_ADDON_LAYOUT: {closed_layout_labels:?}"
            );
            assert!(
                closed_roi_labels.iter().all(|t| !t.contains(forbidden)),
                "unopened popup '{forbidden}' must be hidden from LAYER_VISION_ROIS: {closed_roi_labels:?}"
            );
        }
        assert!(
            closed_layout_labels
                .iter()
                .any(|t| t.contains("状态栏 (_ParameterWidget)"))
        );
        assert!(
            closed_layout_labels
                .iter()
                .all(|t| !t.contains("_Exp") && !t.contains("经验条"))
        );
        assert!(closed_roi_labels.iter().any(|t| t.contains("CP 580/664")));
        assert!(
            closed_roi_labels
                .iter()
                .all(|t| !t.contains("_Exp") && !t.contains("经验条"))
        );

        // B. When Synthesis and Character ARE detected open: draw both boxes & ROIs (still hiding RecipeNote/WKS).
        state.live.is_crafting = true;
        state.live.character_panel_open = true;
        state.live.recipe_name = "统一规格的强化绳索".to_string();
        let dragged_rect = ffprofile::PixelRect::new(720.0, 260.0, 476.0, 379.0);
        state.live.synthesis_window_rect = Some(dragged_rect);
        state.live.synthesis_relocation_offset = (140.0, 85.0);
        state.live.synthesis_rois = SynthesisWindowRois::default().with_normal_hq_offset();
        state.live.last_observation = Some(SynthesisObservation {
            window_open: true,
            step: Some(12),
            durability: Some(ValuePair::new(50, 80)),
            progress: Some(ValuePair::new(1500, 4500)),
            quality: Some(ValuePair::new(6200, 10500)),
            cp: Some(ValuePair::new(580, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.97,
        });

        let scene = state.build_live_overlay_scene();
        let layout_labels: Vec<&str> = scene
            .items
            .iter()
            .filter(|i| i.layer == crate::overlay_builders::LAYER_ADDON_LAYOUT)
            .filter_map(|i| match &i.primitive {
                overlay::OverlayPrimitive::Label { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            layout_labels
                .iter()
                .any(|t| t.contains("制作作业 (Synthesis)") && t.contains("已跟随(+140,+85)")),
            "Synthesis layout box must follow dragged rect and show offset, got: {layout_labels:?}"
        );
        assert!(
            layout_labels
                .iter()
                .any(|t| t.contains("角色面板 (Character)")),
            "missing Character layout box: {layout_labels:?}"
        );
        assert!(
            layout_labels
                .iter()
                .any(|t| t.contains("状态栏 (_ParameterWidget)")),
            "missing _ParameterWidget layout box: {layout_labels:?}"
        );
        assert!(
            layout_labels
                .iter()
                .all(|t| !t.contains("_Exp") && !t.contains("经验条")),
            "_Exp must no longer appear in Debug Overlay layout: {layout_labels:?}"
        );

        let roi_labels: Vec<&str> = scene
            .items
            .iter()
            .filter(|i| i.layer == crate::overlay_builders::LAYER_VISION_ROIS)
            .filter_map(|i| match &i.primitive {
                overlay::OverlayPrimitive::Label { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        for expected in [
            "ROI: 职业",
            "ROI: 等级",
            "ROI: 作业精度",
            "ROI: 加工精度",
            "ROI: 制作力",
            "CP 580/664",
        ] {
            assert!(
                roi_labels.iter().any(|t| t.contains(expected)),
                "missing auxiliary Vision ROI label '{expected}' in {roi_labels:?}"
            );
        }
    }

    #[test]
    fn winfix2_settings_path_inputs_display_detected_paths_without_fake_examples() {
        let mut state = AppState::audit_settings_state(false);
        state.settings_tab = crate::state::SettingsTab::Game;
        state.config.ffxiv_config_dir_override = None;
        state.config.ffxiv_game_dir_override = None;
        let detected_cfg = PathBuf::from(
            r"D:\WeGameApps\最终幻想XIV\game\My Games\FINAL FANTASY XIV - A Realm Reborn",
        );
        let detected_game = PathBuf::from(r"D:\WeGameApps\最终幻想XIV");
        state.detected_config_dirs = vec![ffprofile::LocatedPath {
            path: detected_cfg.clone(),
            source: ffprofile::LocationSource::RunningProcess,
        }];
        state.detected_game_dirs = vec![ffprofile::LocatedPath {
            path: detected_game.clone(),
            source: ffprofile::LocationSource::RunningProcess,
        }];
        state.sync_detected_path_inputs();

        assert_eq!(state.config_dir_input, detected_cfg.display().to_string());
        assert_eq!(state.game_dir_input, detected_game.display().to_string());
        assert!(state.config.ffxiv_config_dir_override.is_none());
        assert!(state.config.ffxiv_game_dir_override.is_none());

        let (_, out) = render_audit::render_state_to_image(&mut state, 1180, 960);
        let texts = render_audit::collect_text_shapes(&out);
        assert!(
            texts.iter().any(|t| t.text.contains("自动探测")),
            "expected '自动探测' badge next to auto-detected path inputs"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.text.contains(r"D:\WeGameApps\最终幻想XIV")),
            "expected real auto-detected path rendered directly inside input"
        );
        assert!(
            texts.iter().any(|t| t.text == "浏览…"),
            "expected native folder picker browse button on Tab 2"
        );
        assert!(
            texts.iter().all(|t| t.text != "有未保存的路径修改"),
            "auto-detected prefilled paths must not falsely show unsaved badge"
        );
        for forbidden in ["当前配置目录：", "当前游戏目录：", r"如 D:\最终幻想XIV"]
        {
            assert!(
                texts.iter().all(|t| !t.text.contains(forbidden)),
                "redundant or fake path copy must not appear in Settings UI: {forbidden}"
            );
        }
    }

    #[test]
    fn settings_game_dir_primary_above_optional_config_dir_and_native_font_warning() {
        let mut state = AppState::audit_settings_state(false);
        state.settings_tab = crate::state::SettingsTab::Game;
        state.config.ffxiv_game_dir_override = None;
        state.config.ffxiv_config_dir_override = None;
        state.detected_game_dirs = vec![ffprofile::LocatedPath {
            path: PathBuf::from(r"D:\Games\FFXIV"),
            source: ffprofile::LocationSource::StandardPath,
        }];
        state.detected_config_dirs = vec![ffprofile::LocatedPath {
            path: PathBuf::from(r"D:\Games\FFXIV\game\My Games\FINAL FANTASY XIV - A Realm Reborn"),
            source: ffprofile::LocationSource::StandardPath,
        }];
        state.sync_detected_path_inputs();

        let (_, out) = render_audit::render_state_to_image(&mut state, 1180, 960);
        let texts = render_audit::collect_text_shapes(&out);

        let game_label = texts
            .iter()
            .find(|t| t.text == "FF14 游戏安装目录")
            .expect("primary FF14 游戏安装目录 label must render");
        let cfg_label = texts
            .iter()
            .find(|t| t.text == "角色配置目录（可选覆盖）")
            .expect("secondary optional 角色配置目录 label must render");
        assert!(
            game_label.rect.min.y < cfg_label.rect.min.y,
            "FF14 游戏安装目录 (y={}) must be placed above 角色配置目录（可选覆盖）(y={})",
            game_label.rect.min.y,
            cfg_label.rect.min.y
        );
        assert!(
            texts
                .iter()
                .any(|t| t.text.contains("未加载游戏资源") || t.text.contains("SqPack")),
            "expected SqPack resource readiness badge next to game directory input"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.text.contains("未激活游戏原生字体（请配置游戏安装目录）")),
            "expected native game font warning copy when SqPack native font is unloaded"
        );
    }

    #[test]
    fn winfix3_exclusive_fullscreen_screenmode1_detection_and_banners() {
        let mk_snap = |mode: u32| {
            let cfg = icexiv_data::dat::FfxivCfg::parse(&format!(
                "UiBaseScale\t2\nUiHighScale\t0\nScreenMode\t{mode}\n"
            ))
            .expect("parse cfg");
            ffprofile::FfxivProfileSnapshot {
                config_dir: PathBuf::from("mock"),
                character_dir: PathBuf::from("mock/FFXIV_CHR_MODE"),
                character_id: "FFXIV_CHR_MODE".to_string(),
                cfg,
                addon: icexiv_data::dat::AddonData::default(),
                hotbar: icexiv_data::dat::HotbarData::default(),
                common: icexiv_data::dat::CommonDat::default(),
                keybind: icexiv_data::dat::KeybindData::default(),
                control_mode: ffprofile::ControlMode::KeyboardMouse,
                control0: None,
                control1: None,
                gearset: None,
                file_timestamps: Default::default(),
                loaded_at: std::time::SystemTime::now(),
            }
        };

        // FFXIV.cfg ScreenMode mapping:
        //   0 = 普通窗口模式 (Windowed)
        //   1 = 全屏模式（独占全屏 / Exclusive Fullscreen）
        //   2 = 窗口全屏模式（无边框 / Borderless Windowed）
        // ScreenMode=0 (windowed) and ScreenMode=2 (borderless windowed) must NOT trigger warning.
        for mode in [0u32, 2u32] {
            let mut s = AppState::audit_live_idle_state(false);
            s.dat_snapshot = Some(mk_snap(mode));
            assert!(!s.is_ffxiv_exclusive_fullscreen());
            let (_, out) = render_audit::render_state_to_image(&mut s, 1180, 820);
            let texts = render_audit::collect_text_shapes(&out);
            assert!(
                texts.iter().all(|t| !t.text.contains("独占全屏")),
                "ScreenMode={mode} must not show exclusive fullscreen banner on home"
            );

            let mut settings = AppState::audit_settings_state(false);
            settings.settings_tab = crate::state::SettingsTab::Game;
            settings.dat_snapshot = Some(mk_snap(mode));
            let (_, set_out) = render_audit::render_state_to_image(&mut settings, 1180, 960);
            let set_texts = render_audit::collect_text_shapes(&set_out);
            assert!(
                set_texts
                    .iter()
                    .all(|t| !t.text.contains("全屏模式（独占全屏）")),
                "ScreenMode={mode} must not show exclusive fullscreen banner on Settings -> 游戏与目录"
            );
        }

        // Fallback path when raw_values omits "ScreenMode" and only `cfg.screen_mode` is set.
        for (mode, expected) in [(0u32, false), (1u32, true), (2u32, false)] {
            let mut s = AppState::audit_live_idle_state(false);
            let mut snap = mk_snap(0);
            snap.cfg = icexiv_data::dat::FfxivCfg {
                screen_mode: mode,
                ..Default::default()
            };
            s.dat_snapshot = Some(snap);
            assert_eq!(
                s.is_ffxiv_exclusive_fullscreen(),
                expected,
                "fallback cfg.screen_mode={mode} should report exclusive_fullscreen={expected}"
            );
        }

        // ScreenMode=1 (exclusive fullscreen) MUST show clear guidance on Home idle AND Settings Tab 2
        let mut home = AppState::audit_live_idle_state(false);
        home.dat_snapshot = Some(mk_snap(1));
        assert!(home.is_ffxiv_exclusive_fullscreen());
        let (_, home_out) = render_audit::render_state_to_image(&mut home, 1180, 820);
        let home_texts = render_audit::collect_text_shapes(&home_out);
        assert!(
            home_texts
                .iter()
                .any(|t| t.text.contains("全屏模式（独占全屏）")),
            "expected exclusive fullscreen headline on home idle"
        );
        assert!(
            home_texts
                .iter()
                .any(|t| t.text.contains("窗口全屏模式（无边框）")),
            "expected borderless/windowed recommendation on home idle"
        );

        let mut settings = AppState::audit_settings_state(false);
        settings.settings_tab = crate::state::SettingsTab::Game;
        settings.dat_snapshot = Some(mk_snap(1));
        let (_, set_out) = render_audit::render_state_to_image(&mut settings, 1180, 960);
        let set_texts = render_audit::collect_text_shapes(&set_out);
        assert!(
            set_texts
                .iter()
                .any(|t| t.text.contains("全屏模式（独占全屏）")),
            "expected exclusive fullscreen banner on Settings -> 游戏与目录"
        );
        assert!(
            set_texts
                .iter()
                .any(|t| t.text.contains("独占全屏模式不可抓帧或叠加浮层")),
            "expected exclusive fullscreen note in 抓帧方案 card"
        );
    }

    #[test]
    fn collectible_goal_mode_persistence_worker_sig_and_headless_settings_render() {
        use craft_rl::CollectibleGoalMode;
        use std::cell::Cell;

        // 1. Legacy config JSON omitting `collectible_goal_mode` defaults cleanly to MultiTier.
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv-goal-mode-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp test dir");
        let cfg_path = tmp_dir.join("legacy_config.json");
        std::fs::write(&cfg_path, r#"{"speed_auto": true, "speed_manual_u": 0.5}"#)
            .expect("write legacy config");
        let loaded_legacy = crate::config::AppConfig::load_from(&cfg_path);
        assert_eq!(
            loaded_legacy.collectible_goal_mode,
            CollectibleGoalMode::MultiTier
        );

        // 2. Switching to TopTier persists cleanly, bumps solver_rev, and reloads as TopTier.
        let mut settings = AppState::audit_settings_state(false);
        settings.config_path = tmp_dir.join("persisted_config.json");
        settings.sim_mode = false;
        settings.settings_tab = crate::state::SettingsTab::Model;
        let rev_before = settings.solver_rev;
        settings.update(Message::SetCollectibleGoalMode(
            CollectibleGoalMode::TopTier,
        ));
        assert_eq!(
            settings.config.collectible_goal_mode,
            CollectibleGoalMode::TopTier
        );
        assert_ne!(settings.solver_rev, rev_before);
        let reloaded = crate::config::AppConfig::load_from(&settings.config_path);
        assert_eq!(reloaded.collectible_goal_mode, CollectibleGoalMode::TopTier);

        // 3. Changing `collectible_goal_mode` in SharedWorkerConfig invalidates SolveConfigSignature
        //    and triggers immediate re-solve in LiveCopilotPipeline without state change.
        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let init_spec = damaged_waterway_component_preset(&prof);
        let mut pipeline = LiveCopilotPipeline::new(init_spec, 0);
        let mut worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: prof,
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let obs = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            ..SynthesisObservation::default()
        };
        let solve_calls = Cell::new(0usize);
        let on_solve = |_step: u16| solve_calls.set(solve_calls.get() + 1);
        let _ = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs.clone(),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                1000,
                Some(&on_solve),
            )
            .expect("first ingest");
        assert_eq!(solve_calls.get(), 1);

        // Identical frame + identical config must hit cache (0 extra solves).
        let _ = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs.clone(),
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                1200,
                Some(&on_solve),
            )
            .expect("second ingest cached");
        assert_eq!(solve_calls.get(), 1);

        // Toggling collectible_goal_mode alone (even with unchanged solver_rev) MUST trigger re-solve!
        worker_cfg.collectible_goal_mode = CollectibleGoalMode::TopTier;
        let _ = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                1400,
                Some(&on_solve),
            )
            .expect("third ingest after goal mode toggle");
        assert_eq!(
            solve_calls.get(),
            2,
            "toggling collectible_goal_mode must invalidate SolveConfigSignature and trigger re-solve"
        );

        // 4. Headless egui render check on Settings -> 模型与更新 in both MultiTier and TopTier states.
        for (mode, expected_hint) in [
            (CollectibleGoalMode::MultiTier, "默认多档保底权重"),
            (CollectibleGoalMode::TopTier, "冲最高档模式"),
        ] {
            let mut ui_state = AppState::audit_settings_state(false);
            ui_state.settings_tab = crate::state::SettingsTab::Model;
            ui_state.config.collectible_goal_mode = mode;
            let (img, out) = render_audit::render_state_to_image(&mut ui_state, 1180, 960);
            assert_eq!(img.width(), 1180);
            assert_eq!(img.height(), 960);
            let texts = render_audit::collect_text_shapes(&out);
            for required in ["多档收藏目标", "多档保底", "冲最高档", expected_hint] {
                assert!(
                    texts.iter().any(|t| t.text.contains(required)),
                    "Settings Tab Model ({mode:?}) missing text '{required}'"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn duty_steady_hand_live_charges_debounce_gcd_freeze_and_solver_block() {
        use craft_rl::{CraftStateExtView, encode_icxv_features_v1_from_spec};
        use craft_sim::{CraftCondition, CrafterProfile, DoHJob, ExpertAction};
        use ffprofile::DutyActionLayoutMode;
        use vision::{
            DutySteadyHandObservation, DutySteadyHandObservationSource, HotbarGcdReading,
            SynthesisObservation, SynthesisWindowRois, ValuePair,
        };

        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 664,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let mut cosmic_spec = damaged_waterway_component_preset(&prof);
        cosmic_spec.recipe_id = Some(38124);
        cosmic_spec.name_cn = "统一规格的强化纤维".to_string();
        cosmic_spec.max_progress = 12300;
        cosmic_spec.max_quality = 2500;
        cosmic_spec.target_quality = Some(2500);
        cosmic_spec.max_durability = 60;
        cosmic_spec.max_cp = 664;
        cosmic_spec.is_expert = false;
        cosmic_spec.stellar_steady_hand_charges = 2;

        let worker_cfg = runtime::SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: prof,
            pinned_spec: Some(cosmic_spec.clone()),
            speed_preference: craft_rl::SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: ffprofile::GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 1,
            solver_rev: 1,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        };

        let mut pipeline = runtime::LiveCopilotPipeline::new(cosmic_spec.clone(), 1);
        let obs_step1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, 12300)),
            quality: Some(ValuePair::new(0, 2500)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };

        let mk_duty = |mode: DutyActionLayoutMode,
                       charges: Option<u8>,
                       src: DutySteadyHandObservationSource| {
            let availability_state = match src {
                DutySteadyHandObservationSource::GreyedOutIcon
                | DutySteadyHandObservationSource::SingleSlotLayout => {
                    vision::IconAvailabilityState::Disabled
                }
                DutySteadyHandObservationSource::ChargeFractionOcr
                    if charges.is_some_and(|c| c > 0) =>
                {
                    vision::IconAvailabilityState::Bright
                }
                _ => vision::IconAvailabilityState::Unknown,
            };
            DutySteadyHandObservation {
                layout_mode: mode,
                layout_confidence: 0.90,
                observed_charges: charges,
                ocr_fraction: charges.map(|c| (c, 2)),
                icon_mean_value: if charges == Some(0) { 0.29 } else { 0.58 },
                icon_p90_value: if charges == Some(0) { 0.45 } else { 0.90 },
                icon_mean_chroma: if charges == Some(0) { 0.11 } else { 0.23 },
                icon_p90_chroma: if charges == Some(0) { 0.18 } else { 0.35 },
                source: src,
                confidence: 0.85,
                detected_icon_kind: vision::DutyActionIconKind::Unknown,
                icon_kind_confidence: 0.0,
                availability_state,
            }
        };

        // 1. Opening frame establishes Craft #1 with default 2 charges
        let p0 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                None,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("open craft 1");
        assert_eq!(p0.tracked_state.steady_hand_charges, 2);

        // 2. GCD-dimming freeze guardrail: even 3 consecutive frames reporting `0/2` during
        //    `gcd_active == true` MUST NOT zero `steady_hand_charges`!
        let gcd_on = HotbarGcdReading {
            gcd_active: true,
            dimmed_slots: 6,
            eligible_slots: 8,
            dimmed_ratio: 6.0 / 8.0,
            median_v_ratio: 0.52,
            baseline_ready: true,
            elapsed_ms: 0.4,
        };
        let obs_zero = mk_duty(
            DutyActionLayoutMode::Dual,
            Some(0),
            DutySteadyHandObservationSource::GreyedOutIcon,
        );
        for k in 0..3u64 {
            let pg = pipeline
                .ingest_sample_with_duty(
                    "mock",
                    "FFXIV",
                    obs_step1.clone(),
                    None,
                    Some(gcd_on),
                    Some(obs_zero),
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &worker_cfg,
                    None,
                    1_200 + k * 220,
                    None,
                )
                .expect("gcd frame");
            assert_eq!(
                pg.tracked_state.steady_hand_charges, 2,
                "GCD dimming must freeze steady_hand_charges and never falsely zero it"
            );
            assert!(
                !pg.cosmic_duty_state.action_contents_exhausted
                    && pg.cosmic_duty_state.effective_usable(),
                "GCD dimming must freeze _ActionContents dimming debounce"
            );
        }

        // 3. Settled (non-GCD): 1st frame of `GreyedOutIcon` is debounced (still usable),
        //    2nd consecutive frame confirms `action_contents_exhausted = true`, blocks SteadyHand
        //    in LitAs1 solver input (`f[54]=0.0, f[55]=0.0`), while keeping tracker legal charges intact!
        let gcd_off = HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 8,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.4,
        };
        let p_deb1 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                None,
                Some(gcd_off),
                Some(obs_zero),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                2_200,
                None,
            )
            .expect("debounce 1");
        assert!(
            !p_deb1.cosmic_duty_state.action_contents_exhausted
                && p_deb1.cosmic_duty_state.effective_usable(),
            "1st frame must wait for 2-frame consecutive confirmation"
        );

        let p_deb2 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                None,
                Some(gcd_off),
                Some(obs_zero),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                2_760,
                None,
            )
            .expect("debounce 2");
        assert!(p_deb2.cosmic_duty_state.action_contents_exhausted);
        assert!(!p_deb2.cosmic_duty_state.effective_usable());
        assert_eq!(
            p_deb2.tracked_state.steady_hand_charges, 2,
            "tracker must preserve legal action tracking charges without mutating from _ActionContents"
        );
        let solver_state_dim = p_deb2
            .cosmic_duty_state
            .apply_lit_as_1_to_solver_state(p_deb2.tracked_state);
        assert_eq!(solver_state_dim.steady_hand_charges, 0);
        let feat = encode_icxv_features_v1_from_spec(
            CraftStateExtView::from_state(&solver_state_dim),
            &p_deb2.spec,
            0.5,
        );
        assert_eq!(
            feat[54], 0.0,
            "RL ICXV input feature f[54] (steady_hand_charges) must be 0.0"
        );
        assert_eq!(
            feat[55], 0.0,
            "RL ICXV input feature f[55] (steady_hand_available) must be 0.0"
        );
        let solve = p_deb2.solve_output.expect("re-solved after dimming sync");
        assert!(
            solve
                .recommendations
                .iter()
                .all(|r| r.action != ExpertAction::StellarSteadyHand),
            "solver must hard-block StellarSteadyHand when action_contents_exhausted == true"
        );

        // 4. Second craft starts (reset): auto-initializes per-craft budget cleanly,
        //    and 2-frame Bright does NOT overwrite live tracker count from noisy `x/y` OCR!
        let mut cfg_craft2 = worker_cfg.clone();
        cfg_craft2.reset_seq = 2;
        let obs_one = mk_duty(
            DutyActionLayoutMode::Dual,
            Some(1),
            DutySteadyHandObservationSource::ChargeFractionOcr,
        );
        let p_c2_f1 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                None,
                Some(gcd_off),
                Some(obs_one),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg_craft2,
                None,
                4_000,
                None,
            )
            .expect("craft 2 frame 1");
        assert!(!p_c2_f1.cosmic_duty_state.action_contents_exhausted);
        assert!(p_c2_f1.cosmic_duty_state.effective_usable());
        assert_eq!(p_c2_f1.tracked_state.steady_hand_charges, 2);

        let p_c2_f2 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                None,
                Some(gcd_off),
                Some(obs_one),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg_craft2,
                None,
                4_250,
                None,
            )
            .expect("craft 2 frame 2");
        assert!(!p_c2_f2.cosmic_duty_state.action_contents_exhausted);
        assert!(p_c2_f2.cosmic_duty_state.effective_usable());
        assert_eq!(
            p_c2_f2.tracked_state.steady_hand_charges, 2,
            "live charge tracking relies on 0.50x bright/dim + per-craft budget, never overwriting tracker from x/y OCR"
        );
        let solver_state_bright = p_c2_f2
            .cosmic_duty_state
            .apply_lit_as_1_to_solver_state(p_c2_f2.tracked_state);
        assert_eq!(
            solver_state_bright.steady_hand_charges, 1,
            "LitAs1 solver boundary collapses usable charges to binary 1"
        );

        // 5. Single-slot layout (`SingleSlotLayout`) marks exhausted after 2 frames
        let obs_single = mk_duty(
            DutyActionLayoutMode::Single,
            Some(0),
            DutySteadyHandObservationSource::SingleSlotLayout,
        );
        for k in 0..2u64 {
            let ps = pipeline
                .ingest_sample_with_duty(
                    "mock",
                    "FFXIV",
                    obs_step1.clone(),
                    None,
                    Some(gcd_off),
                    Some(obs_single),
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg_craft2,
                    None,
                    5_000 + k * 250,
                    None,
                )
                .expect("single slot frame");
            if k == 1 {
                assert!(ps.cosmic_duty_state.action_contents_exhausted);
                assert!(!ps.cosmic_duty_state.effective_usable());
                assert_eq!(ps.duty_action_layout_mode, DutyActionLayoutMode::Single);
            }
        }

        // 6. Debug Overlay `_ActionContents` left-slot label displays `特殊1 · 1/2` and `特殊1 · 不可用(0/2)`
        let mut s = AppState::audit_live_state(false, false);
        let mk_entry = |name: &str, x_pct: f32, y_pct: f32, w: u16, h: u16, scale: f32| {
            let mut b = [0u8; 32];
            b[0..4].copy_from_slice(&icexiv_data::dat::addon::addon_name_crc(name).to_le_bytes());
            b[4..8].copy_from_slice(&x_pct.to_le_bytes());
            b[8..12].copy_from_slice(&y_pct.to_le_bytes());
            b[12..16].copy_from_slice(&scale.to_le_bytes());
            b[16..20].copy_from_slice(&0u32.to_le_bytes());
            b[20..22].copy_from_slice(&w.to_le_bytes());
            b[22..24].copy_from_slice(&h.to_le_bytes());
            b[24] = icexiv_data::dat::AddonAnchor::Center as u8;
            b[25] = 3;
            b[27] = 255;
            b
        };
        let mut raw_addon = vec![0u8; 0x70];
        raw_addon[16..20].copy_from_slice(b"ADDN");
        raw_addon[0x60..0x64].copy_from_slice(&1u32.to_le_bytes());
        raw_addon.extend_from_slice(&mk_entry("_ActionContents", 50.0, 74.0, 180, 120, 1.3));
        raw_addon.extend_from_slice(&16u32.to_le_bytes());
        raw_addon.extend_from_slice(&1u32.to_le_bytes());
        raw_addon.extend_from_slice(&2u16.to_le_bytes());
        raw_addon.extend_from_slice(&1u16.to_le_bytes());
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
        let addon = icexiv_data::dat::AddonData::parse(&raw_addon).expect("parse addon");
        s.dat_snapshot = Some(ffprofile::FfxivProfileSnapshot {
            config_dir: PathBuf::from("mock"),
            character_dir: PathBuf::from("mock/SYNTH"),
            character_id: "SYNTH".to_string(),
            cfg: icexiv_data::dat::FfxivCfg {
                screen_width: 1440,
                screen_height: 820,
                ..Default::default()
            },
            addon,
            hotbar: Default::default(),
            common: Default::default(),
            keybind: Default::default(),
            control_mode: ffprofile::ControlMode::KeyboardMouse,
            control0: None,
            control1: None,
            gearset: None,
            file_timestamps: Default::default(),
            loaded_at: std::time::SystemTime::now(),
        });
        s.live.frame_size = Some((1440, 820));
        s.live.duty_action_layout_mode = DutyActionLayoutMode::Dual;
        s.live.cosmic_steady_hand_max_charges = 2;
        s.config.overlay_preset = crate::config::OverlayPresetMode::Debug;
        s.config.overlay_layers =
            crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Debug);

        s.live.cosmic_steady_hand_charges = 1;
        let scene_1 = s.build_live_overlay_scene();
        let has_1_of_2 = scene_1.items.iter().any(|item| {
            matches!(
                &item.primitive,
                overlay::OverlayPrimitive::Label { text, .. } if text.contains("特殊1 · 1/2")
            )
        });
        assert!(has_1_of_2, "Debug overlay left slot must label 特殊1 · 1/2");

        s.live.cosmic_steady_hand_charges = 0;
        let scene_0 = s.build_live_overlay_scene();
        let has_0_of_2 = scene_0.items.iter().any(|item| {
            matches!(
                &item.primitive,
                overlay::OverlayPrimitive::Label { text, .. } if text.contains("特殊1 · 不可用(0/2)")
            )
        });
        assert!(
            has_0_of_2,
            "Debug overlay left slot must label 特殊1 · 不可用(0/2)"
        );
    }

    #[test]
    fn fix792_unidentified_recipe_guard_pq_fallback_and_unexpanded_alts() {
        let mut s = AppState::new_isolated(None);
        s.config.theme_mode = crate::ThemeMode::Dark;
        s.live.monitoring = true;
        s.live.window_connected = true;
        let profile = s.effective_profile();
        let init_spec = damaged_waterway_component_preset(&profile);
        let mut pipeline = runtime::LiveCopilotPipeline::new(init_spec, 0);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::default(),
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        // 1. Unknown/ambiguous (p, q) with durability=None MUST NOT leak placeholder waterway spec or solve!
        let obs_unidentified = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: None,
            progress: Some(ValuePair::new(0, 99999)),
            quality: Some(ValuePair::new(0, 88888)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.94,
        };
        let p_unid = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_unidentified,
                None,
                None,
                1.2,
                2.5,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("unidentified sample");
        assert!(
            !p_unid.recipe_identified,
            "unidentified frame must keep recipe_identified = false"
        );
        assert!(
            p_unid.solve_output.is_none(),
            "unidentified frame must never run solver on placeholder waterway spec"
        );

        s.live_points.clear();
        s.apply_runtime_sample(p_unid);
        assert!(s.live.is_crafting);
        assert!(!s.live.recipe_identified);
        assert!(s.live.low_winrate_warning.is_none());
        assert!(s.live.recommendations.is_empty());

        let hud_unid = s.build_overlay_hud_snapshot();
        assert_eq!(hud_unid.recipe_name, "正在识别配方…");
        assert!(hud_unid.warning_banner.is_none());
        assert!(hud_unid.recommendations.is_empty());

        // Headless egui render check for unidentified recipe state
        s.page = NavPage::Live;
        let (img_unid, out_unid) = render_audit::render_state_to_image(&mut s, 1180, 820);
        let texts_unid = render_audit::collect_text_shapes(&out_unid);
        assert!(
            texts_unid.iter().any(|t| t.text.contains("正在识别配方")),
            "unidentified live view must display 正在识别配方"
        );
        assert!(
            !texts_unid.iter().any(|t| t.text.contains("损毁的水道部件")),
            "unidentified live view must NEVER leak 损毁的水道部件"
        );
        assert!(
            !texts_unid.iter().any(|t| t.text.contains("11250")),
            "unidentified live view must NEVER leak placeholder waterway limits"
        );
        // Verify footer sync hint lives in left card while capture latency lives cleanly in bottom status bar
        if let (Some(hint), Some(lat)) = (
            texts_unid.iter().find(|t| t.text.contains("未同步")),
            texts_unid.iter().find(|t| t.text.ends_with("ms")),
        ) {
            assert!(
                !hint.rect.intersects(lat.rect),
                "footer sync hint {:?} must never overlap capture latency {:?}",
                hint.rect,
                lat.rect
            );
            assert!(
                lat.rect.min.y >= 820.0 - crate::ui::STATUS_BAR_HEIGHT,
                "capture latency must live in the bottom status bar, got {:?}",
                lat.rect
            );
        }

        // 2. Unique 2D (5622, 14204) with durability=None MUST safely resolve to 35-durability spec!
        let obs_pq_unique = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: None,
            progress: Some(ValuePair::new(0, 5622)),
            quality: Some(ValuePair::new(0, 14204)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.94,
        };
        let p_pq = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_pq_unique,
                None,
                None,
                1.2,
                2.5,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_500,
                None,
            )
            .expect("unique pq sample");
        assert!(p_pq.recipe_identified);
        assert_eq!(p_pq.spec.max_durability, 35);
        assert_eq!(p_pq.spec.max_progress, 5622);
        assert_eq!(p_pq.spec.max_quality, 14204);
        assert!(p_pq.solve_output.is_some());

        // 3. Unexpanded #2/#3 alternatives (visits == 0) render `先验 X% · 未展开` instead of `满品 0% · 均品 0`
        let mut s_alt = AppState::audit_live_state(true, false);
        s_alt.page = NavPage::Live;
        s_alt.live.recipe_identified = true;
        s_alt.live.recipe_name = "附加属性用的部件".to_string();
        s_alt.live.recipe_category = state::RecipeCategory::NormalHq;
        s_alt.live.step = 1;
        s_alt.live.condition = CraftCondition::Normal;
        s_alt.live.progress = ValuePair::new(0, 5622);
        s_alt.live.quality = ValuePair::new(0, 14204);
        s_alt.live.target_quality = 14204;
        s_alt.live.durability = ValuePair::new(35, 35);
        s_alt.live.cp = ValuePair::new(664, 664);
        s_alt.live.active_buffs.clear();
        s_alt.live.solve_elapsed_ms = 2.0;
        s_alt.live.solve_elapsed_us = 2_000;
        s_alt.live.simulations = 431;
        s_alt.live.expected_remaining_steps = Some(19.0);
        s_alt.live.recommendations = vec![
            state::RecommendationView {
                action: ExpertAction::Reflect,
                name_cn: ExpertAction::Reflect.name_cn().to_string(),
                keybind: Some("1".to_string()),
                hotbar_slot_rect: None,
                missing_from_hotbar: false,
                reason_tag: "稳健开局叠内静".to_string(),
                win_prob: 0.996,
                expected_quality: 14204,
                completion_prob: 0.999,
                visits: 431,
                policy_prior: Some(0.94),
                delta_cp: -6,
                delta_durability: -10,
                expected_remaining_steps: Some(19.0),
            },
            state::RecommendationView {
                action: ExpertAction::MuscleMemory,
                name_cn: ExpertAction::MuscleMemory.name_cn().to_string(),
                keybind: Some("2".to_string()),
                hotbar_slot_rect: None,
                missing_from_hotbar: false,
                reason_tag: "抢进展开局".to_string(),
                win_prob: 0.0,
                expected_quality: 0,
                completion_prob: 0.0,
                visits: 0,
                policy_prior: Some(0.04),
                delta_cp: -6,
                delta_durability: -10,
                expected_remaining_steps: None,
            },
            state::RecommendationView {
                action: ExpertAction::Veneration,
                name_cn: ExpertAction::Veneration.name_cn().to_string(),
                keybind: Some("3".to_string()),
                hotbar_slot_rect: None,
                missing_from_hotbar: false,
                reason_tag: "进展增益".to_string(),
                win_prob: 0.0,
                expected_quality: 0,
                completion_prob: 0.0,
                visits: 0,
                policy_prior: Some(0.01),
                delta_cp: -18,
                delta_durability: 0,
                expected_remaining_steps: None,
            },
        ];

        let (img_alt, out_alt) = render_audit::render_state_to_image(&mut s_alt, 1180, 820);
        let texts_alt = render_audit::collect_text_shapes(&out_alt);
        assert!(
            texts_alt
                .iter()
                .any(|t| t.text.contains("先验 4% · 未展开")),
            "unexpanded #2 must show 先验 4% · 未展开"
        );
        assert!(
            texts_alt
                .iter()
                .any(|t| t.text.contains("先验 1% · 未展开")),
            "unexpanded #3 must show 先验 1% · 未展开"
        );
        assert!(
            !texts_alt
                .iter()
                .any(|t| t.text.contains("满品 0% · 均品 0")),
            "unexpanded #2/#3 must NEVER render misleading 满品 0% · 均品 0"
        );

        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX792_PNG_DIR") {
            let dir = std::path::PathBuf::from(dump_dir);
            let _ = std::fs::create_dir_all(&dir);
            img_unid
                .save(dir.join("fix792-unidentified-recipe.png"))
                .expect("save unidentified png");
            img_alt
                .save(dir.join("fix792-unexpanded-alts.png"))
                .expect("save unexpanded png");
        }
    }

    #[test]
    fn topbar_model_selector_plain_copy_label_and_dropdown_audit() {
        let forbidden = [
            "基础模式",
            "推荐模型",
            "获取推荐模型",
            "内置基础求解",
            "未下模型",
            "内置启发式",
        ];

        // 1. Unloaded state (light mode, no local models): topbar shows `模型：` + `无`
        let mut s_none = AppState::audit_live_state(false, false);
        s_none.active_model = state::ActiveModelInfo::unloaded_heuristic();
        s_none.local_model_paths.clear();
        s_none.installed_models_meta.clear();
        s_none.model_manifest = None;
        s_none.updater_state = state::UpdaterUiState::Idle;

        assert_eq!(s_none.active_model.compact_badge(), "无");
        assert_eq!(s_none.active_model.tech_summary(), "未加载模型");

        let (_, out_closed) = render_audit::render_state_to_image(&mut s_none, 1180, 820);
        let texts_closed = render_audit::collect_text_shapes(&out_closed);
        for bad in forbidden {
            assert!(
                !texts_closed.iter().any(|t| t.text.contains(bad)),
                "topbar closed unloaded must not contain '{bad}'"
            );
        }
        let label_none = texts_closed
            .iter()
            .find(|t| t.text == "模型：" && t.rect.min.y < 80.0)
            .expect("topbar must render '模型：' label");
        let combo_none = texts_closed
            .iter()
            .find(|t| t.text == "无" && t.rect.min.y < 80.0)
            .expect("topbar unloaded combobox must render '无'");
        assert!(
            label_none.rect.max.x < combo_none.rect.min.x,
            "模型： label ({:?}) must sit to the left of 无 combobox ({:?})",
            label_none.rect,
            combo_none.rect
        );
        assert!(
            (label_none.rect.center().y - combo_none.rect.center().y).abs() <= 4.0,
            "模型： label and 无 combobox must be vertically centered: label={:?} combo={:?}",
            label_none.rect,
            combo_none.rect
        );

        // 2. Clicking the unloaded combobox opens dropdown with `管理模型...` only (no invented copy)
        let click_pos = combo_none.rect.center();
        let (img_none_open, out_none_open) =
            render_audit::render_state_with_click_to_image(&mut s_none, 1180, 820, click_pos);
        let texts_open = render_audit::collect_text_shapes(&out_none_open);
        assert!(
            texts_open.iter().any(|t| t.text == "管理模型..."),
            "open unloaded dropdown must show '管理模型...'; got {:?}",
            texts_open
                .iter()
                .filter(|t| t.rect.min.y < 220.0)
                .map(|t| &t.text)
                .collect::<Vec<_>>()
        );
        for bad in forbidden {
            assert!(
                !texts_open.iter().any(|t| t.text.contains(bad)),
                "open unloaded dropdown must not contain '{bad}'"
            );
        }

        // 3. Narrow window (960x680): topbar items stay on one row with zero overlap
        let (_, out_narrow) = render_audit::render_state_to_image(&mut s_none, 960, 680);
        let texts_narrow = render_audit::collect_text_shapes(&out_narrow);
        let label_narrow = texts_narrow
            .iter()
            .find(|t| t.text == "模型：" && t.rect.min.y < 80.0)
            .expect("narrow topbar must render '模型：'");
        let combo_narrow = texts_narrow
            .iter()
            .find(|t| t.text == "无" && t.rect.min.y < 80.0)
            .expect("narrow topbar must render '无'");
        assert!(label_narrow.rect.max.x < combo_narrow.rect.min.x);
        assert!(
            (label_narrow.rect.center().y - combo_narrow.rect.center().y).abs() <= 4.0,
            "narrow topbar label and combobox must stay vertically aligned"
        );

        // 4. Dark mode loaded model state: topbar shows `模型：` + loaded badge, dropdown lists `无`, model, and `管理模型...`
        let mut s_dark = AppState::audit_live_state(true, false);
        let loaded_badge = s_dark.active_model.compact_badge();
        assert!(s_dark.active_model.loaded_in_memory);
        assert_ne!(loaded_badge, "无");
        let (img_dark, out_dark) = render_audit::render_state_to_image(&mut s_dark, 1180, 820);
        let texts_dark = render_audit::collect_text_shapes(&out_dark);
        let label_dark = texts_dark
            .iter()
            .find(|t| t.text == "模型：" && t.rect.min.y < 80.0)
            .expect("dark topbar must render '模型：'");
        let combo_dark = texts_dark
            .iter()
            .find(|t| t.text == loaded_badge && t.rect.min.y < 80.0)
            .expect("dark topbar must render loaded model badge");
        assert!(label_dark.rect.max.x < combo_dark.rect.min.x);
        assert!((label_dark.rect.center().y - combo_dark.rect.center().y).abs() <= 4.0);

        let (_, out_dark_open) = render_audit::render_state_with_click_to_image(
            &mut s_dark,
            1180,
            820,
            combo_dark.rect.center(),
        );
        let texts_dark_open = render_audit::collect_text_shapes(&out_dark_open);
        assert!(
            texts_dark_open
                .iter()
                .any(|t| t.text == "无" && t.rect.min.y > 40.0 && t.rect.min.y < 240.0),
            "loaded dropdown must include '无' option"
        );
        assert!(
            texts_dark_open.iter().any(|t| t.text == "管理模型..."),
            "loaded dropdown must include '管理模型...'"
        );

        // 5. Message::UnloadModel clears model_store and resets compact_badge to `无`
        s_dark.update(Message::UnloadModel);
        assert!(!s_dark.active_model.loaded_in_memory);
        assert_eq!(s_dark.active_model.compact_badge(), "无");
        assert!(s_dark.model_store.current().is_none());
        assert!(s_dark.config.active_model_id.is_none());

        // 6. Settings -> Model tab unloaded state uses plain copy with zero invented strings
        let mut s_settings = AppState::audit_settings_state(false);
        s_settings.settings_tab = state::SettingsTab::Model;
        s_settings.active_model = state::ActiveModelInfo::unloaded_heuristic();
        s_settings.model_manifest = None;
        let (_, out_settings_empty) =
            render_audit::render_state_to_image(&mut s_settings, 1180, 900);
        let texts_settings_empty = render_audit::collect_text_shapes(&out_settings_empty);
        assert!(
            texts_settings_empty
                .iter()
                .any(|t| t.text.contains("未加载模型"))
        );
        assert!(
            texts_settings_empty
                .iter()
                .any(|t| t.text.contains("获取模型列表"))
        );
        for bad in forbidden {
            assert!(
                !texts_settings_empty.iter().any(|t| t.text.contains(bad)),
                "settings model tab (empty) must not contain '{bad}'"
            );
        }

        // With manifest loaded, default badge uses `默认` rather than `推荐`
        let mut s_settings_manifest = AppState::audit_settings_state(false);
        s_settings_manifest.settings_tab = state::SettingsTab::Model;
        let (_, out_settings_manifest) =
            render_audit::render_state_to_image(&mut s_settings_manifest, 1180, 960);
        let texts_settings_manifest = render_audit::collect_text_shapes(&out_settings_manifest);
        assert!(
            texts_settings_manifest.iter().any(|t| t.text == "默认"),
            "settings model list must label default_model_id as '默认'"
        );
        assert!(
            !texts_settings_manifest.iter().any(|t| t.text == "推荐"),
            "settings model list must not invent '推荐' badge"
        );

        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX805_PNG_DIR") {
            let dir = std::path::PathBuf::from(dump_dir);
            let _ = std::fs::create_dir_all(&dir);
            img_none_open
                .save(dir.join("fix805-model-dropdown-none.png"))
                .expect("save fix805-model-dropdown-none.png");
            img_dark
                .save(dir.join("fix805-model-dropdown-dark.png"))
                .expect("save fix805-model-dropdown-dark.png");
        }
    }

    #[test]
    fn settings_and_live_zero_invented_legacy_format_copy_audit() {
        let banned = [
            "ICXV",
            "EXPV",
            "旧版缓存",
            "已失效",
            "旧版模型",
            "检测到新版模型",
            "不支持速度调节",
            "客户端上限 ABI",
        ];

        // 1. Stale/incompatible EXPV local cache file + previously configured active_model_id:
        //    must be silently ignored both on local scan and on silent ManifestRefreshed (ZERO banner).
        let tmp_dir =
            std::env::temp_dir().join(format!("icexiv-fix813-expv-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let expv_path = tmp_dir.join("legacy-expv.bin");
        let mut fake_expv = b"EXPV".to_vec();
        fake_expv.resize(128, 0);
        std::fs::write(&expv_path, &fake_expv).expect("write synthetic EXPV file");

        let manifest_json = include_str!("../../../models/manifest.json");
        let real_manifest: rl_models::ModelManifest =
            serde_json::from_str(manifest_json).expect("parse models/manifest.json");

        let mut s_settings = AppState::audit_settings_state(false);
        s_settings.settings_tab = state::SettingsTab::Model;
        s_settings.active_model = state::ActiveModelInfo::unloaded_heuristic();
        s_settings.local_model_paths.clear();
        s_settings.installed_models_meta.clear();
        s_settings.model_manifest = None;
        s_settings.model_status_banner = None;
        s_settings.config.active_model_id = Some("craft-rl-v1".to_string());
        s_settings.config.active_model_path = Some(expv_path.clone());
        s_settings.updater_state = state::UpdaterUiState::Idle;

        s_settings.load_local_models_catalog();
        assert!(
            s_settings.model_status_banner.is_none(),
            "stale EXPV cache file must be silently ignored, got banner: {:?}",
            s_settings.model_status_banner
        );

        s_settings.push_test_net_event(state::NetEvent::ManifestRefreshed {
            silent: true,
            result: Ok((
                rl_models::FetchedManifest {
                    manifest: real_manifest.clone(),
                    source: rl_models::MirrorSource::CnCdn,
                    from_cache: false,
                },
                std::collections::HashMap::new(),
            )),
        });
        let dummy_ctx = eframe::egui::Context::default();
        s_settings.poll_net_events(&dummy_ctx);
        assert!(
            s_settings.model_status_banner.is_none(),
            "silent ManifestRefreshed with stale active_model_id must not show invented banner, got: {:?}",
            s_settings.model_status_banner
        );

        // Render Settings -> Model tab headlessly (matching the unloaded + manifest-present state)
        s_settings.active_model = state::ActiveModelInfo::unloaded_heuristic();
        s_settings.local_model_paths.clear();
        s_settings.model_manifest = Some(real_manifest.clone());
        s_settings.model_status_banner = None;
        let (img_settings, out_settings) =
            render_audit::render_state_to_image(&mut s_settings, 1180, 900);
        let texts_settings = render_audit::collect_text_shapes(&out_settings);
        assert!(texts_settings.iter().any(|t| t.text == "未加载模型"));
        assert!(texts_settings.iter().any(|t| t.text == "无"));
        assert!(
            texts_settings
                .iter()
                .any(|t| t.text == "Craft RL v1（38 动作）"),
            "manifest entry should render clean title from models/manifest.json; got {:?}",
            texts_settings.iter().map(|t| &t.text).collect::<Vec<_>>()
        );
        assert!(texts_settings.iter().any(|t| t.text == "下载并启用"));
        for bad in banned {
            assert!(
                !texts_settings.iter().any(|t| t.text.contains(bad)),
                "settings model tab must not contain '{bad}'"
            );
        }

        // 2. Settings -> Advanced tab (loaded model): visible `模型参数：` must not leak ICXV / ABI
        let mut s_adv = AppState::audit_settings_state(false);
        s_adv.settings_tab = state::SettingsTab::Advanced;
        let (_, out_adv) = render_audit::render_state_to_image(&mut s_adv, 1180, 960);
        let texts_adv = render_audit::collect_text_shapes(&out_adv);
        for bad in banned {
            assert!(
                !texts_adv.iter().any(|t| t.text.contains(bad)),
                "settings advanced tab must not contain '{bad}'"
            );
        }
        assert!(!s_adv.active_model.tech_summary().contains("ICXV"));
        assert!(!s_adv.active_model.tech_summary().contains("ABI"));

        // 3. Topbar dropdown labels for real manifest entry must not leak ICXV or duplicate title
        let mut s_loaded = AppState::audit_live_state(false, false);
        s_loaded.model_manifest = Some(real_manifest);
        s_loaded.local_model_paths.insert(
            "craft-rl-v1".to_string(),
            std::path::PathBuf::from("craft-rl-v1.icxv"),
        );
        for opt in s_loaded.local_compatible_models() {
            for bad in banned {
                assert!(
                    !opt.label.contains(bad),
                    "dropdown model label '{}' must not contain '{bad}'",
                    opt.label
                );
            }
        }

        // 4. Live page unloaded state: decision area shows plain `未加载模型`, never `旧版模型` or `不支持速度调节`
        let mut s_live_unloaded = AppState::audit_live_state(false, false);
        s_live_unloaded.active_model = state::ActiveModelInfo::unloaded_heuristic();
        let (_, out_live_unloaded) =
            render_audit::render_state_to_image(&mut s_live_unloaded, 1180, 820);
        let texts_live_unloaded = render_audit::collect_text_shapes(&out_live_unloaded);
        assert!(
            texts_live_unloaded.iter().any(|t| t.text == "未加载模型"),
            "unloaded live decision card must show plain '未加载模型'"
        );
        for bad in banned {
            assert!(
                !texts_live_unloaded.iter().any(|t| t.text.contains(bad)),
                "unloaded live page must not contain '{bad}'"
            );
        }

        // 5. Live page with reduced-capability loaded model (no step_penalty_slider):
        //    must hide slider cleanly without ever saying `旧版模型` or `不支持速度调节`
        let mut s_live_compat = AppState::audit_live_state(false, true);
        let (_, out_live_compat) =
            render_audit::render_state_to_image(&mut s_live_compat, 1180, 820);
        let texts_live_compat = render_audit::collect_text_shapes(&out_live_compat);
        for bad in banned {
            assert!(
                !texts_live_compat.iter().any(|t| t.text.contains(bad)),
                "reduced-capability live page must not contain '{bad}'"
            );
        }

        if let Ok(out_path) = std::env::var("ICEXIV_DUMP_FIX813_PNG_PATH") {
            let p = std::path::PathBuf::from(out_path);
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            img_settings
                .save(&p)
                .expect("save fix813-settings-models.png");
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn fix816_gcd_driven_transition_model_missed_gcd_mid_edits_exp_freeze_and_honest_replay_ui() {
        use craft_session::ActionConfidence as SessConf;
        use runtime::{TrackingDriveMode, TurnGatePhase};
        use telemetry::ActionConfidence as HistConf;

        let mut state = AppState::new_isolated(None);
        state.config.selected_job = DoHJob::Wvr;
        state.live.monitoring = true;
        state.config.active_profile_mut().level = 100;
        state.config.active_profile_mut().craftsmanship = 5634;
        state.config.active_profile_mut().control = 5629;
        state.config.active_profile_mut().cp = 764;
        state.config.active_profile_mut().set_specialist(true);

        let profile = state.effective_profile();
        let spec = damaged_waterway_component_preset(&profile);
        let mut worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: profile.clone(),
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 0);

        let gcd_bright = Some(HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 8,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.4,
        });
        let gcd_dim = Some(HotbarGcdReading {
            gcd_active: true,
            dimmed_slots: 8,
            eligible_slots: 8,
            dimmed_ratio: 1.0,
            median_v_ratio: 0.52,
            baseline_ready: true,
            elapsed_ms: 0.4,
        });

        let ingest = |pl: &mut LiveCopilotPipeline,
                      cfg: &SharedWorkerConfig,
                      obs: SynthesisObservation,
                      gcd: Option<HotbarGcdReading>,
                      ts_ms: u64| {
            pl.ingest_sample(
                "mock",
                "FFXIV",
                obs,
                None,
                gcd,
                2.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                cfg,
                None,
                ts_ms,
                None,
            )
            .expect("ingest")
        };

        let obs_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, spec.max_progress)),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let mk_crp_gearset_snap = || {
            let mut gs = ffprofile::GearsetData {
                current_gearset_index: 3,
                has_unsaved_changes: false,
                ..Default::default()
            };
            gs.entries[3].id = 3;
            gs.entries[3].name = "刻木匠".to_string();
            gs.entries[3].class_job_id = DoHJob::Crp.class_job_id();
            gs.entries[3].flags = ffprofile::GEARSET_FLAG_EXISTS;
            gs.entries[3].items[0].item_id = 49_148;
            ffprofile::FfxivProfileSnapshot {
                config_dir: PathBuf::new(),
                character_id: "TEST_RULE4".to_string(),
                character_dir: PathBuf::new(),
                cfg: icexiv_data::dat::FfxivCfg::default(),
                common: icexiv_data::dat::CommonDat::default(),
                hotbar: icexiv_data::dat::HotbarData::default(),
                keybind: icexiv_data::dat::KeybindData::default(),
                addon: icexiv_data::dat::AddonData::default(),
                control_mode: ffprofile::ControlMode::KeyboardMouse,
                control0: None,
                control1: None,
                gearset: Some(gs),
                file_timestamps: Default::default(),
                loaded_at: std::time::SystemTime::now(),
            }
        };

        // 1. Open s_1 -> Staging (0 DB writes) + Rule 4: synced `GEARSET.DAT` showing CRP while window_open MUST NOT switch job!
        let p_open = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_s1.clone(),
            gcd_bright,
            1_000,
        );
        assert_eq!(
            p_open.casting_transition.drive_mode,
            TrackingDriveMode::GcdDriven
        );
        assert_eq!(p_open.casting_transition.gate_phase, TurnGatePhase::Settled);
        assert!(p_open.persist_ops.is_empty());
        state.apply_runtime_sample(p_open);
        state.apply_dat_reloaded(mk_crp_gearset_snap());
        assert_eq!(
            state.config.selected_job,
            DoHJob::Wvr,
            "GEARSET.DAT auto-switch must be frozen while craft window is open"
        );
        assert_eq!(
            state.live_points.len(),
            1,
            "live chart splices pending_state s_1"
        );

        // 2. Idle OCR jitter on s_1 -> completely frozen (0 mutations, 0 DB writes, job still frozen WVR)
        let obs_jitter = SynthesisObservation {
            progress: Some(ValuePair::new(777, spec.max_progress)),
            durability: Some(ValuePair::new(45, 60)),
            ..obs_s1.clone()
        };
        let p_jit = ingest(&mut pipeline, &worker_cfg, obs_jitter, gcd_bright, 1_220);
        assert!(p_jit.persist_ops.is_empty());
        assert_eq!(
            p_jit.tracked_state.progress, 0,
            "idle OCR jitter must NOT mutate progress"
        );
        assert_eq!(
            p_jit.tracked_state.durability, 60,
            "idle OCR jitter must NOT mutate durability"
        );
        state.apply_runtime_sample(p_jit);
        assert_eq!(state.config.selected_job, DoHJob::Wvr);

        // 3. Misclick non-crafting skill: GCD dim -> bright -> PostGcdSettle stays extinguished
        //    within the 500ms wait cap (no premature re-light of old A!), then returns to Settled
        //    after >= 500ms with 0 DB writes!
        let p_mis1 = ingest(&mut pipeline, &worker_cfg, obs_s1.clone(), gcd_dim, 1_500);
        assert!(p_mis1.casting_transition.is_casting_transition);
        assert!(p_mis1.persist_ops.is_empty());
        let p_mis2 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_s1.clone(),
            gcd_bright,
            1_720,
        );
        assert!(p_mis2.casting_transition.is_casting_transition);
        assert_eq!(
            p_mis2.casting_transition.gate_phase,
            TurnGatePhase::PostGcdSettle
        );
        assert!(p_mis2.persist_ops.is_empty());
        let p_mis2b = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_s1.clone(),
            gcd_bright,
            1_940,
        );
        assert!(p_mis2b.casting_transition.is_casting_transition);
        assert_eq!(
            p_mis2b.casting_transition.gate_phase,
            TurnGatePhase::PostGcdSettle
        );
        assert!(p_mis2b.persist_ops.is_empty());
        let p_mis3 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_s1.clone(),
            gcd_bright,
            2_280,
        );
        assert!(!p_mis3.casting_transition.is_casting_transition);
        assert_eq!(p_mis3.casting_transition.gate_phase, TurnGatePhase::Settled);
        assert!(
            p_mis3.persist_ops.is_empty(),
            "misclicked non-crafting skill must emit 0 DB writes"
        );
        state.apply_runtime_sample(p_mis3);
        assert_eq!(state.history_db.storage_stats().unwrap().total_sessions, 0);

        // 4. 0-step QuickInnovation via GCD dim -> bright -> PostGcdSettle:
        //    commits seq=1, step=1, QuickInnovation (Exact) and switches pending_state to s_1'
        let obs_s1_qi = SynthesisObservation {
            observed_buffs: Some(ObservedCraftingBuffs {
                innovation: 1,
                confidence: 0.98,
                ..Default::default()
            }),
            ..obs_s1.clone()
        };
        let _ = ingest(&mut pipeline, &worker_cfg, obs_s1.clone(), gcd_dim, 2_500);
        let _ = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_s1_qi.clone(),
            gcd_bright,
            2_720,
        );
        let p_qi = ingest(&mut pipeline, &worker_cfg, obs_s1_qi, gcd_bright, 2_810);
        assert_eq!(p_qi.inferred_action, Some(ExpertAction::QuickInnovation));
        assert_eq!(p_qi.inferred_action_confidence, Some(SessConf::Exact));
        state.apply_runtime_sample(p_qi);
        let sess_id = state.history_recent[0].id.clone();

        // 5. Mid-craft manual stats edit (LOWERING CP from 764 -> 664!) ->
        //    Memory-only re-solve, ZERO DB writes while idle; syncs active DB header on next commit!
        state.config.active_profile_mut().cp = 664;
        let mut lowered_spec = spec.clone();
        lowered_spec.max_cp = 664;
        worker_cfg.profile.cp = 664;
        worker_cfg.pinned_spec = Some(lowered_spec.clone());
        worker_cfg.solver_rev += 1;
        let p_edit = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_s1.clone(),
            gcd_bright,
            2_860,
        );
        assert_eq!(
            p_edit.spec.max_cp, 664,
            "lowering max_cp mid-craft must take effect unconditionally"
        );
        assert!(
            p_edit.persist_ops.is_empty(),
            "mid-craft stat edit while idle must emit 0 DB writes"
        );
        state.apply_runtime_sample(p_edit);

        // 6. MissedGcdSync +1 step (MuscleMemory, step 1 -> step 2 without GCD, 2 stable frames):
        //    Appends seq=2, step=1 (does NOT overwrite seq=1!), syncs DB header cp=664!
        let mm_out = craft_sim::ExpertSim::apply_step(
            &{
                let mut s = craft_sim::ExpertState::initial(&lowered_spec);
                s.cp = 764;
                s.buffs.innovation = 1;
                s.buffs.quick_innovation_available = false;
                s
            },
            &lowered_spec,
            ExpertAction::MuscleMemory,
            true,
            CraftCondition::Sturdy,
        )
        .expect("mm");
        let obs_s2 = SynthesisObservation {
            window_open: true,
            step: Some(2),
            durability: Some(ValuePair::new(u32::from(mm_out.next_state.durability), 60)),
            progress: Some(ValuePair::new(
                mm_out.next_state.progress,
                spec.max_progress,
            )),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(u32::from(mm_out.next_state.cp), 664)),
            condition: Some(CraftCondition::Sturdy),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs {
                muscle_memory: 5,
                confidence: 0.98,
                ..Default::default()
            }),
            confidence: 0.99,
        };
        let p_m1 = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_s2.clone(),
            gcd_bright,
            3_100,
        );
        assert!(
            p_m1.persist_ops.is_empty(),
            "MissedGcdSync requires 2 consecutive stable frames"
        );
        let p_m2 = ingest(&mut pipeline, &worker_cfg, obs_s2, gcd_bright, 3_320);
        assert!(p_m2.casting_transition.missed_gcd_sync);
        assert_eq!(p_m2.inferred_action, Some(ExpertAction::MuscleMemory));
        assert_eq!(p_m2.inferred_action_confidence, Some(SessConf::Exact));
        state.apply_runtime_sample(p_m2);

        // 7. MissedGcdSync +2 steps (step 2 -> step 4 without GCD, 2 stable frames):
        //    Strictly stores `None` (no two-step blind guessing)!
        let obs_s4 = SynthesisObservation {
            window_open: true,
            step: Some(4),
            durability: Some(ValuePair::new(40, 60)),
            progress: Some(ValuePair::new(
                mm_out.next_state.progress + 1200,
                spec.max_progress,
            )),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(620, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let _ = ingest(
            &mut pipeline,
            &worker_cfg,
            obs_s4.clone(),
            gcd_bright,
            3_600,
        );
        let p_jump = ingest(&mut pipeline, &worker_cfg, obs_s4, gcd_bright, 3_820);
        assert!(p_jump.casting_transition.missed_gcd_sync);
        assert_eq!(
            p_jump.inferred_action, None,
            "step_diff >= 2 must strictly record None"
        );
        assert_eq!(p_jump.inferred_action_confidence, None);
        state.apply_runtime_sample(p_jump);

        // Verify SQLite record: same session_id (no split), header cp synced to 664,
        // seq 1,2 both step=1 (no overwrite!), seq 3 has step=2 & inferred_action=None!
        let rec = state
            .history_db
            .load_session(&sess_id)
            .expect("load")
            .expect("session exists");
        assert_eq!(
            rec.cp, 664,
            "active session DB header must sync lowered manual CP"
        );
        assert_eq!(rec.steps.len(), 3);
        assert_eq!(
            (
                rec.steps[0].seq,
                rec.steps[0].step,
                rec.steps[0].inferred_action,
                rec.steps[0].inferred_action_confidence
            ),
            (
                1,
                1,
                Some(ExpertAction::QuickInnovation),
                Some(HistConf::Exact)
            )
        );
        assert_eq!(
            (
                rec.steps[1].seq,
                rec.steps[1].step,
                rec.steps[1].inferred_action,
                rec.steps[1].inferred_action_confidence
            ),
            (
                2,
                1,
                Some(ExpertAction::MuscleMemory),
                Some(HistConf::Exact)
            )
        );
        assert_eq!(
            (
                rec.steps[2].seq,
                rec.steps[2].step,
                rec.steps[2].inferred_action,
                rec.steps[2].inferred_action_confidence
            ),
            (3, 2, None, None)
        );

        // 8. Rule 4 recovery: once craft window closes, pending `GEARSET.DAT` auto-job-switch immediately resumes!
        let obs_closed = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };
        let pc = ingest(&mut pipeline, &worker_cfg, obs_closed, None, 4_200);
        state.apply_runtime_sample(pc);
        assert_eq!(
            state.config.selected_job,
            DoHJob::Crp,
            "GEARSET.DAT auto-switch must resume once craft window closes"
        );

        // 9. Honest Replay Step Detail UI + Sidebar complete vs incomplete badges (Light & Dark)
        for dark in [false, true] {
            let mut replay_state = AppState::audit_live_replay_state(dark);
            replay_state.config.chart_show_durability = true;
            replay_state.config.chart_show_cp = true;
            let (img, out) = render_audit::render_state_to_image(&mut replay_state, 1180, 1220);
            let texts = render_audit::collect_text_shapes(&out);
            for required in [
                "步骤明细表",
                "步骤",
                "工次",
                "释放技能",
                "快速改革",
                "坚信",
                "仓促?",
                "—",
                "终局",
                "满品",
                "中途",
                "不完整",
            ] {
                assert!(
                    texts
                        .iter()
                        .any(|t| t.text == required || t.text.contains(required)),
                    "dark={dark}: replay UI missing expected label '{required}'"
                );
            }
            if !dark && let Ok(out_path) = std::env::var("ICEXIV_DUMP_FIX816_PNG_PATH") {
                let p = std::path::PathBuf::from(out_path);
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                img.save(&p).expect("save fix816-replay-steps.png");
            }
        }
    }

    #[test]
    fn fix820_equal_height_upper_cards_status_bar_commit_hash_and_clean_sidebar() {
        // 1. CLI --version banner with and without commit hash
        let mut id_with_hash = current_build_identity();
        id_with_hash.version = "0.1.0".to_string();
        id_with_hash.commit = Some("f605daf1234567890abcdef1234567890abcdef1".to_string());
        let banner_with = format_version_banner(&id_with_hash);
        assert_eq!(
            banner_with.lines().next(),
            Some("icexiv-craft-helper 0.1.0 (f605daf)"),
            "CLI --version headline must match `icexiv-craft-helper 0.1.0 (<short>)`: {banner_with}"
        );

        let mut id_without_hash = id_with_hash.clone();
        id_without_hash.commit = None;
        let banner_without = format_version_banner(&id_without_hash);
        assert_eq!(
            banner_without.lines().next(),
            Some("icexiv-craft-helper 0.1.0"),
            "CLI --version headline without hash must omit parens: {banner_without}"
        );

        // 2. Settings -> Model tab updater version badge shows `v<pkg> · <short>`
        let mut settings_model = AppState::audit_settings_state(false);
        settings_model.settings_tab = state::SettingsTab::Model;
        let expected_badge = settings_model.version_badge_text();
        let expected_prefix = format!("v{} · ", env!("CARGO_PKG_VERSION"));
        assert!(
            expected_badge.starts_with(&expected_prefix),
            "settings updater badge must include short commit hash with prefix '{expected_prefix}': {expected_badge}"
        );
        let (_, out_settings) = render_audit::render_state_to_image(&mut settings_model, 1180, 900);
        let settings_texts = render_audit::collect_text_shapes(&out_settings);
        assert!(
            settings_texts.iter().any(|t| t.text == expected_badge),
            "settings updater card must display '{expected_badge}'"
        );

        // Helper to locate painted full-width Decision & Chart card RectShapes in right main pane
        let find_full_width_cards =
            |out: &eframe::egui::FullOutput, p: crate::theme::Palette, width: u32| {
                let rects = render_audit::collect_rect_shapes(out);
                let radius = eframe::egui::CornerRadius::same(crate::theme::RADIUS_CARD);
                let main_left = crate::ui::SIDEBAR_WIDTH;
                let min_full_w = (width as f32 - main_left) * 0.85;
                let mut candidates: Vec<eframe::egui::Rect> = rects
                    .into_iter()
                    .filter(|r| {
                        r.fill == p.surface
                            && r.stroke_color == p.border
                            && r.corner_radius == radius
                            && r.rect.min.x >= main_left
                            && r.rect.height() >= 120.0
                            && r.rect.width() >= min_full_w
                    })
                    .map(|r| r.rect)
                    .collect();
                candidates.sort_by(|a, b| a.min.y.total_cmp(&b.min.y));
                let decision = candidates
                    .first()
                    .copied()
                    .expect("full-width decision card rect must be painted");
                let chart = candidates
                    .get(1)
                    .copied()
                    .expect("full-width chart card rect must be painted");
                (decision, chart)
            };

        let banned_status_words = ["GCD 驱动", "仅工次", "ICXV", "EXPV", "旧版模型"];

        let assert_case = |label: &str,
                           state: &mut AppState,
                           w: u32,
                           h: u32,
                           expect_conn: &str,
                           expect_ms: Option<&str>,
                           expect_version: &str|
         -> image::RgbaImage {
            let p = state.palette();
            let (img, out) = render_audit::render_state_to_image(state, w, h);
            let (decision_rect, chart_rect) = find_full_width_cards(&out, p, w);
            assert!(
                (decision_rect.min.x - chart_rect.min.x).abs() <= 0.5,
                "{label}: full-width cards min.x mismatch: decision={decision_rect:?}, chart={chart_rect:?}"
            );
            assert!(
                (decision_rect.max.x - chart_rect.max.x).abs() <= 0.5,
                "{label}: full-width cards max.x mismatch: decision={decision_rect:?}, chart={chart_rect:?}"
            );
            assert!(
                decision_rect.max.y + 4.0 <= chart_rect.min.y,
                "{label}: decision card overlapped chart card: decision={decision_rect:?}, chart={chart_rect:?}"
            );

            let texts = render_audit::collect_text_shapes(&out);
            let bar_top = h as f32 - crate::ui::STATUS_BAR_HEIGHT;

            // Sidebar top header must NOT show old `v0.1.0` version label
            assert!(
                texts.iter().any(|t| {
                    t.text == "icexiv-craft-helper"
                        && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                        && t.rect.max.y <= 60.0
                }),
                "{label}: sidebar title must remain visible at top-left"
            );
            assert!(
                texts.iter().all(|t| {
                    !(t.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                        && t.rect.max.y <= 60.0
                        && t.text.starts_with("v0."))
                }),
                "{label}: old version string must be removed from sidebar top-left header"
            );

            // Bottom 24px status bar: visible, unoccluded, clean copy, zero overlap
            let bar_texts: Vec<_> = texts
                .iter()
                .filter(|t| t.rect.min.y >= bar_top - 1.0 && t.rect.max.y <= h as f32 + 1.0)
                .collect();
            for bt in &bar_texts {
                for bad in banned_status_words {
                    assert!(
                        !bt.text.contains(bad),
                        "{label}: status bar must never contain invented copy '{bad}': {:?}",
                        bt.text
                    );
                }
            }
            let conn_item = bar_texts
                .iter()
                .find(|t| t.text == expect_conn)
                .unwrap_or_else(|| {
                    panic!(
                        "{label}: status bar missing '{expect_conn}'; got {:?}",
                        bar_texts.iter().map(|t| &t.text).collect::<Vec<_>>()
                    )
                });
            let ver_item = bar_texts
                .iter()
                .find(|t| t.text == expect_version)
                .unwrap_or_else(|| {
                    panic!(
                        "{label}: status bar missing version '{expect_version}'; got {:?}",
                        bar_texts.iter().map(|t| &t.text).collect::<Vec<_>>()
                    )
                });
            assert!(
                conn_item.rect.max.x + 8.0 <= ver_item.rect.min.x,
                "{label}: status bar left {:?} overlapped right {:?}",
                conn_item.rect,
                ver_item.rect
            );
            if let Some(ms) = expect_ms {
                let ms_item = bar_texts.iter().find(|t| t.text == ms).unwrap_or_else(|| {
                    panic!(
                        "{label}: status bar missing capture latency '{ms}'; got {:?}",
                        bar_texts.iter().map(|t| &t.text).collect::<Vec<_>>()
                    )
                });
                assert!(
                    ms_item.rect.max.x + 8.0 <= ver_item.rect.min.x,
                    "{label}: status bar latency {:?} overlapped version {:?}",
                    ms_item.rect,
                    ver_item.rect
                );
                // Capture latency must NOT remain inside the sidebar crafter profile block!
                assert!(
                    texts.iter().all(|t| {
                        !(t.text.ends_with("ms")
                            && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                            && t.rect.max.y < bar_top)
                    }),
                    "{label}: capture latency must be moved out of sidebar into bottom status bar"
                );
            }
            img
        };

        let ver_with_hash = AppState::audit_live_state(false, false).version_badge_text();

        // Case 1: Idle Light (connected) 1180x820
        let mut idle_light = AppState::audit_live_idle_state(false);
        assert_case(
            "idle-light-1180",
            &mut idle_light,
            1180,
            820,
            "已连接 FF14 (3366×1319)",
            Some("· 10.8ms"),
            &ver_with_hash,
        );

        // Case 2: Idle Dark (disconnected, gray status dot) 1180x820
        let mut idle_dark = AppState::audit_live_idle_state(true);
        idle_dark.live.window_connected = false;
        idle_dark.live.frame_size = None;
        idle_dark.live.capture_ms = None;
        idle_dark.live.window_status_text = "请启动 FF14 游戏窗口".to_string();
        let img_dark_idle = assert_case(
            "idle-dark-disconnected-1180",
            &mut idle_dark,
            1180,
            820,
            "未检测到 FF14",
            None,
            &ver_with_hash,
        );

        // Case 3: Idle Paused 1180x820
        let mut idle_paused = AppState::audit_live_idle_state(false);
        idle_paused.live.monitoring = false;
        idle_paused.live.window_connected = false;
        idle_paused.live.capture_ms = None;
        assert_case(
            "idle-paused-1180",
            &mut idle_paused,
            1180,
            820,
            "监控已暂停",
            None,
            &ver_with_hash,
        );

        // Case 4: Identifying recipe 1180x820
        let mut identifying = AppState::audit_live_state(false, false);
        identifying.live.recipe_identified = false;
        identifying.live.recommendations.clear();
        assert_case(
            "identifying-1180",
            &mut identifying,
            1180,
            820,
            "已连接 FF14 (3366×1319)",
            Some("· 11.4ms"),
            &ver_with_hash,
        );

        // Case 5: Active crafting without buffs 1180x820
        let mut active_nobuff = AppState::audit_live_state(false, false);
        active_nobuff.live.active_buffs.clear();
        assert_case(
            "active-nobuff-1180",
            &mut active_nobuff,
            1180,
            820,
            "已连接 FF14 (3366×1319)",
            Some("· 11.4ms"),
            &ver_with_hash,
        );

        // Case 6: Active crafting Light with Buffs + #2/#3 alts 1180x820
        let mut active_light = AppState::audit_live_state(false, false);
        active_light.overlay_enabled = true;
        if std::env::var_os("ICEXIV_DUMP_FIX820_PNG_DIR").is_some() {
            active_light.prefetch_visible_icons_blocking(std::time::Duration::from_secs(4));
        }
        let img_light_active = assert_case(
            "active-light-1180",
            &mut active_light,
            1180,
            820,
            "已连接 FF14 (3366×1319)",
            Some("· 11.4ms"),
            &ver_with_hash,
        );

        // Case 7: Active crafting with multi-line buffs (7 buffs) + #2/#3 alts 1180x820
        let mut active_multibuff = AppState::audit_live_state(false, false);
        active_multibuff.live.active_buffs = vec![
            "内静 10".to_string(),
            "改革 4".to_string(),
            "崇敬 4".to_string(),
            "掌握 7".to_string(),
            "俭约 4".to_string(),
            "阔步 1".to_string(),
            "最终确认 5".to_string(),
        ];
        assert_case(
            "active-multibuff-1180",
            &mut active_multibuff,
            1180,
            820,
            "已连接 FF14 (3366×1319)",
            Some("· 11.4ms"),
            &ver_with_hash,
        );

        // Case 8: Narrow window 960x680 (idle & active multi-line buffs + #2/#3 alts)
        let mut narrow_idle = AppState::audit_live_idle_state(false);
        assert_case(
            "narrow-idle-960x680",
            &mut narrow_idle,
            960,
            680,
            "已连接 FF14 (3366×1319)",
            Some("· 10.8ms"),
            &ver_with_hash,
        );
        assert_case(
            "narrow-active-multibuff-960x680",
            &mut active_multibuff,
            960,
            680,
            "已连接 FF14 (3366×1319)",
            Some("· 11.4ms"),
            &ver_with_hash,
        );

        // Case 9: Clean fallback when commit hash is absent
        let mut no_hash = AppState::audit_live_idle_state(false);
        no_hash.identity.commit = None;
        let expected_no_hash = format!("v{}", env!("CARGO_PKG_VERSION"));
        assert_case(
            "no-hash-fallback-1180",
            &mut no_hash,
            1180,
            820,
            "已连接 FF14 (3366×1319)",
            Some("· 10.8ms"),
            &expected_no_hash,
        );

        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX820_PNG_DIR") {
            let dir = PathBuf::from(dump_dir);
            std::fs::create_dir_all(&dir).expect("create fix820 dump dir");
            img_light_active
                .save(dir.join("fix820-statusbar-light-active.png"))
                .expect("save fix820-statusbar-light-active.png");
            img_dark_idle
                .save(dir.join("fix820-statusbar-dark-idle.png"))
                .expect("save fix820-statusbar-dark-idle.png");
        }
    }

    #[test]
    fn fix820_sticky_topbar_stays_fixed_on_scroll_across_live_replay_and_settings() {
        let find_y = |texts: &[render_audit::CollectedText], needle: &str| -> f32 {
            texts
                .iter()
                .find(|t| t.text == needle || t.text.contains(needle))
                .unwrap_or_else(|| {
                    panic!(
                        "expected text '{needle}' not found; saw {:?}",
                        texts.iter().take(40).map(|t| &t.text).collect::<Vec<_>>()
                    )
                })
                .rect
                .min
                .y
        };

        // 1. Replay view with a long 26-step timeline table scrolling downward at 1180x620
        let mut replay = AppState::audit_live_replay_state(false);
        if let Some(ref mut rec) = replay.selected_replay_record {
            let base = rec.steps.first().cloned().expect("replay base step");
            rec.steps = (1..=26u16)
                .map(|idx| {
                    let mut st = base.clone();
                    st.seq = idx;
                    st.step = idx;
                    st.progress = u32::from(idx) * 400;
                    st.quality = u32::from(idx) * 1100;
                    st.is_terminal = idx == 26;
                    st
                })
                .collect();
            rec.total_steps = 25;
        }
        let scroll_pt = eframe::egui::pos2(720.0, 340.0);
        let (before_replay, after_replay) = render_audit::render_state_before_and_after_scroll(
            &mut replay,
            1180,
            620,
            scroll_pt,
            -120.0,
        );
        let b_rep_texts = render_audit::collect_text_shapes(&before_replay);
        let a_rep_texts = render_audit::collect_text_shapes(&after_replay);
        let topbar_y_before = find_y(&b_rep_texts, "暂停监控");
        let topbar_y_after = find_y(&a_rep_texts, "暂停监控");
        let model_y_before = find_y(&b_rep_texts, "模型：");
        let model_y_after = find_y(&a_rep_texts, "模型：");
        let chart_hdr_before = find_y(&b_rep_texts, "复盘走势");
        let chart_hdr_after = find_y(&a_rep_texts, "复盘走势");
        assert!(
            chart_hdr_after < chart_hdr_before - 40.0,
            "replay content must scroll upward: before={chart_hdr_before}, after={chart_hdr_after}"
        );
        assert!(
            (topbar_y_after - topbar_y_before).abs() <= 0.5 && topbar_y_after < 60.0,
            "replay sticky topbar must stay fixed: before={topbar_y_before}, after={topbar_y_after}"
        );
        assert!(
            (model_y_after - model_y_before).abs() <= 0.5,
            "replay sticky topbar model selector must stay fixed: before={model_y_before}, after={model_y_after}"
        );
        let bar_y_after = find_y(&a_rep_texts, "已连接 FF14");
        assert!(
            bar_y_after >= 620.0 - crate::ui::STATUS_BAR_HEIGHT - 1.0,
            "status bar must remain pinned at bottom after replay scroll: y={bar_y_after}"
        );

        // 2a. Live page in a short narrow viewport (960x480) with synthetic populated FF14 config
        //     (deterministic regardless of whether the host machine has FF14 installed)
        let mut live_short = AppState::audit_live_state(false, false);
        live_short.dat_snapshot = Some(ffprofile::FfxivProfileSnapshot {
            config_dir: PathBuf::from("mock"),
            character_dir: PathBuf::from("mock/SYNTH"),
            character_id: "SYNTH".to_string(),
            cfg: Default::default(),
            addon: Default::default(),
            hotbar: Default::default(),
            common: Default::default(),
            keybind: Default::default(),
            control_mode: ffprofile::ControlMode::KeyboardMouse,
            control0: None,
            control1: None,
            gearset: None,
            file_timestamps: Default::default(),
            loaded_at: std::time::SystemTime::now(),
        });
        live_short.dat_load_error = None;
        let (before_live, after_live) = render_audit::render_state_before_and_after_scroll(
            &mut live_short,
            960,
            480,
            eframe::egui::pos2(600.0, 280.0),
            -110.0,
        );
        let b_live_texts = render_audit::collect_text_shapes(&before_live);
        let a_live_texts = render_audit::collect_text_shapes(&after_live);
        let live_top_before = find_y(&b_live_texts, "暂停监控");
        let live_top_after = find_y(&a_live_texts, "暂停监控");
        let live_body_before = find_y(&b_live_texts, "进展 · 品质 · 胜率走势");
        let live_body_after = find_y(&a_live_texts, "进展 · 品质 · 胜率走势");
        assert!(
            live_body_after < live_body_before - 40.0,
            "live short viewport content must scroll upward: before={live_body_before}, after={live_body_after}"
        );
        assert!(
            (live_top_after - live_top_before).abs() <= 0.5 && live_top_after < 60.0,
            "live sticky topbar must stay fixed when scrolling short viewport: before={live_top_before}, after={live_top_after}"
        );

        // 2b. Live page simulating CI host with NO FF14 config dir (no-DAT banner visible above Decision card)
        let mut live_no_dat = AppState::audit_live_state(false, false);
        live_no_dat.dat_snapshot = None;
        live_no_dat.dat_load_error = None;
        let (before_no_dat, after_no_dat) = render_audit::render_state_before_and_after_scroll(
            &mut live_no_dat,
            960,
            480,
            eframe::egui::pos2(600.0, 280.0),
            -90.0,
        );
        let b_nd_texts = render_audit::collect_text_shapes(&before_no_dat);
        let a_nd_texts = render_audit::collect_text_shapes(&after_no_dat);
        let nd_top_before = find_y(&b_nd_texts, "暂停监控");
        let nd_top_after = find_y(&a_nd_texts, "暂停监控");
        let nd_hero_before = find_y(&b_nd_texts, "坯料加工");
        let nd_hero_after = find_y(&a_nd_texts, "坯料加工");
        assert!(
            nd_hero_after < nd_hero_before - 40.0,
            "live no-DAT viewport content must scroll upward: before={nd_hero_before}, after={nd_hero_after}"
        );
        assert!(
            (nd_top_after - nd_top_before).abs() <= 0.5 && nd_top_after < 60.0,
            "live no-DAT sticky topbar must stay fixed: before={nd_top_before}, after={nd_top_after}"
        );

        // 3. Settings page scrolling downward at 1180x480 keeps both topbar & settings tabs sticky
        let mut settings_short = AppState::audit_settings_state(false);
        settings_short.settings_tab = state::SettingsTab::Advanced;
        let (before_set, after_set) = render_audit::render_state_before_and_after_scroll(
            &mut settings_short,
            1180,
            480,
            eframe::egui::pos2(720.0, 300.0),
            -110.0,
        );
        let b_set_texts = render_audit::collect_text_shapes(&before_set);
        let a_set_texts = render_audit::collect_text_shapes(&after_set);
        let set_top_before = find_y(&b_set_texts, "开始监控");
        let set_top_after = find_y(&a_set_texts, "开始监控");
        let set_hdr_before = find_y(&b_set_texts, "返回实时助手");
        let set_hdr_after = find_y(&a_set_texts, "返回实时助手");
        let set_body_before = find_y(&b_set_texts, "匿名数据反馈");
        let set_body_after = find_y(&a_set_texts, "匿名数据反馈");
        assert!(
            set_body_after < set_body_before - 40.0,
            "settings content must scroll upward: before={set_body_before}, after={set_body_after}"
        );
        assert!(
            (set_top_after - set_top_before).abs() <= 0.5,
            "settings sticky topbar must stay fixed: before={set_top_before}, after={set_top_after}"
        );
        assert!(
            (set_hdr_after - set_hdr_before).abs() <= 0.5,
            "settings tab header bar must stay fixed: before={set_hdr_before}, after={set_hdr_after}"
        );
    }

    #[test]
    fn fix821_clean_vs_debug_overlay_layering_and_shared_key_readings() {
        use crate::config::OverlayLayerFlags;
        use crate::overlay_builders::{
            LAYER_ADDON_LAYOUT, LAYER_CRAFT_HUD, LAYER_HOTBAR_HIGHLIGHT, LAYER_KEY_READINGS,
            LAYER_VISION_ROIS,
        };

        // 1. Backward-compatible config deserialization: legacy JSON without `key_readings` defaults to true
        let legacy_json = r#"{"craft_hud":true,"hotbar_highlight":true,"addon_layout":false,"vision_roi":false,"custom_rect":false}"#;
        let parsed_flags: OverlayLayerFlags =
            serde_json::from_str(legacy_json).expect("deserialize legacy OverlayLayerFlags");
        assert!(parsed_flags.key_readings);
        assert_eq!(
            parsed_flags,
            OverlayLayerFlags::from_preset(OverlayPresetMode::Clean)
        );
        assert_eq!(
            OverlayPresetMode::Clean.description(),
            "简洁：推荐卡片、高亮键与关键识别读数"
        );
        assert_eq!(
            OverlayPresetMode::Debug.description(),
            "调试：额外显示窗口外框与布局网格"
        );

        // 2. Full rich scenario (Synthesis open + Character 3-stats + _ParameterWidget + _ActionContents + _Exp + 3 Hotbars)
        let state = render_audit::build_fix821_overlay_comparison_state();
        let full_scene = state.build_live_overlay_scene();

        let clean_mask = OverlayLayerFlags::from_preset(OverlayPresetMode::Clean).to_mask();
        let debug_mask = OverlayLayerFlags::from_preset(OverlayPresetMode::Debug).to_mask();
        let clean_scene = full_scene.filter_by_mask(clean_mask);
        let debug_scene = full_scene.filter_by_mask(debug_mask);

        fn collect_labels(sc: &overlay::OverlayScene) -> Vec<&str> {
            sc.items
                .iter()
                .filter_map(|i| match &i.primitive {
                    overlay::OverlayPrimitive::Label { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect()
        }

        let clean_labels = collect_labels(&clean_scene);
        let debug_labels = collect_labels(&debug_scene);

        // 2a. Clean mode MUST contain HUD strip, hotbar highlight, and ALL key readings
        assert!(
            clean_scene.items.iter().any(|i| i.layer == LAYER_CRAFT_HUD
                && matches!(i.primitive, overlay::OverlayPrimitive::HudStrip { .. })),
            "Clean overlay must keep the recommendation HUD strip"
        );
        assert!(
            clean_scene.count_in_layer(LAYER_HOTBAR_HIGHLIGHT) > 0,
            "Clean overlay must keep the recommended skill highlight"
        );
        assert!(
            clean_scene.count_in_layer(LAYER_KEY_READINGS) > 0,
            "Clean overlay must include shared key recognition boxes"
        );

        let expected_key_readings = [
            "#1",
            "进展 0/5622",
            "品质 0/14204",
            "耐久 35/35",
            "高品质",
            "CP 664/664",
            "特殊1 · 1/2",
            "作业 5634",
            "加工 5629",
            "CP 764",
        ];
        for expected in expected_key_readings {
            assert!(
                clean_labels.contains(&expected),
                "Clean overlay missing key reading '{expected}': {clean_labels:?}"
            );
        }

        // 2b. Clean mode MUST NOT contain hotbar grids, crosshairs, window outer frames, calibration headers, or debug ROIs
        assert!(
            clean_scene
                .items
                .iter()
                .all(|i| !matches!(i.primitive, overlay::OverlayPrimitive::Grid { .. })),
            "Clean overlay must NOT render hotbar grids"
        );
        assert!(
            clean_scene
                .items
                .iter()
                .all(|i| !matches!(i.primitive, overlay::OverlayPrimitive::Crosshair { .. })),
            "Clean overlay must NOT render debug crosshairs"
        );
        assert_eq!(clean_scene.count_in_layer(LAYER_ADDON_LAYOUT), 0);
        assert_eq!(clean_scene.count_in_layer(LAYER_VISION_ROIS), 0);
        for forbidden in [
            "HB1",
            "HB2",
            "HB3",
            "视觉标定",
            "制作作业 (Synthesis)",
            "角色面板 (Character)",
            "状态栏 (_ParameterWidget)",
            "经验条 (_Exp)",
            "经验条:",
            "锚点: 作业中止",
            "ROI: CP条",
            "ROI: HQ%",
            "状态球",
            "状态页角标",
            "任务指令 (_ActionContents",
            "特殊2",
        ] {
            assert!(
                clean_labels.iter().all(|t| !t.contains(forbidden)),
                "Clean overlay must NOT contain debug label '{forbidden}': {clean_labels:?}"
            );
        }

        // 2c. Debug mode MUST share the EXACT SAME key readings (zero duplicates!) AND overlay all outer frames, grids & debug ROIs
        for expected in expected_key_readings {
            let count = debug_labels.iter().filter(|&&t| t == expected).count();
            assert_eq!(
                count, 1,
                "Debug overlay must share key reading '{expected}' exactly once without duplication (got {count}): {debug_labels:?}"
            );
        }
        assert!(
            debug_scene
                .items
                .iter()
                .any(|i| matches!(i.primitive, overlay::OverlayPrimitive::Grid { .. })),
            "Debug overlay must include hotbar grids"
        );
        for expected_debug in [
            "HB1",
            "HB2",
            "HB3",
            "视觉标定 已识别",
            "制作作业 (Synthesis)",
            "角色面板 (Character)",
            "状态栏 (_ParameterWidget)",
            "锚点: 作业中止",
            "ROI: CP条",
            "ROI: HQ%",
            "状态球",
            "状态页角标",
            "任务指令 (_ActionContents",
            "特殊2",
        ] {
            assert!(
                debug_labels.iter().any(|t| t.contains(expected_debug)),
                "Debug overlay missing expected debug element '{expected_debug}': {debug_labels:?}"
            );
        }
        assert!(
            debug_labels
                .iter()
                .all(|t| !t.contains("_Exp") && !t.contains("经验条")),
            "Debug overlay must NOT include removed _Exp elements: {debug_labels:?}"
        );

        // 3. Idle + Character panel open (pressing C outside crafting): Clean mode draws job, level, and 3-stat readings
        let mut char_only_state = render_audit::build_fix821_overlay_comparison_state();
        char_only_state.live.is_crafting = false;
        char_only_state.live.synthesis_window_rect = None;
        char_only_state.live.last_observation = Some(SynthesisObservation {
            window_open: false,
            ..Default::default()
        });
        let char_clean_scene = char_only_state
            .build_live_overlay_scene()
            .filter_by_mask(clean_mask);
        let char_clean_labels = collect_labels(&char_clean_scene);
        for expected in ["裁衣匠", "Lv.100", "作业 5634", "加工 5629", "CP 764"] {
            assert!(
                char_clean_labels.contains(&expected),
                "Idle Character-open Clean mode must show '{expected}': {char_clean_labels:?}"
            );
        }
        for forbidden in [
            "进展",
            "品质",
            "耐久",
            "CP 664/664",
            "角色面板",
            "HB1",
            "经验条",
        ] {
            assert!(
                char_clean_labels.iter().all(|t| !t.contains(forbidden)),
                "Idle Character-open Clean mode must hide '{forbidden}': {char_clean_labels:?}"
            );
        }

        // 4. Optional headless comparison PNG dump when requested via env var
        if let Ok(out_dir) = std::env::var("ICEXIV_DUMP_FIX821_DIR") {
            let dir = std::path::PathBuf::from(out_dir);
            render_audit::render_fix821_overlay_comparison_pair(
                &dir.join("fix821-overlay-clean.png"),
                &dir.join("fix821-overlay-debug.png"),
            )
            .expect("render fix821 Clean vs Debug overlay PNGs");
        }
    }

    #[test]
    fn required_quality_37805_38243_ui_badge_overlay_and_history_never_mislabel_collectable() {
        use craft_session::{
            RecipeDatabase, identify_recipe_from_limits_with_layout, recipe_spec_from_id,
        };
        use craft_sim::{CraftCondition, CrafterProfile, DoHJob, ExpertAction, ExpertState};
        use vision::{SynthesisLayoutKind, SynthesisObservation, ValuePair};

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5514,
            cp: 664,
            manipulation: true,
            heart_and_soul: false,
            quick_innovation: false,
            food: None,
            potion: None,
            splendorous_good_bonus: true,
        };

        // 1. RecipeCategory classification across all recipe types
        let spec_37805 = recipe_spec_from_id(37805, &profile).expect("37805");
        let spec_38243 = recipe_spec_from_id(38243, &profile).expect("38243");
        let spec_hq = recipe_spec_from_id(37813, &profile).expect("37813 奥阔亚麻布");
        let db = RecipeDatabase::embedded();
        let true_coll_rec = db
            .recipes()
            .iter()
            .find(|r| {
                !r.is_expert
                    && !r.is_cosmic
                    && r.max_level_scaling == 0
                    && db.is_item_collectable(r.item_id)
                    && db.rlvl(r.recipe_level).is_some_and(|rl| rl.job_level >= 90)
            })
            .expect("true collectable recipe in embedded DB");
        let spec_coll = recipe_spec_from_id(true_coll_rec.id, &profile).expect("true collectable");
        let true_coll_job = DoHJob::from_job_index(true_coll_rec.job_id).expect("valid job");

        assert!(!spec_37805.is_collectable);
        assert_eq!(spec_37805.target_quality, Some(14_200));
        assert_eq!(
            state::RecipeCategory::from_spec(&spec_37805, false),
            state::RecipeCategory::RequiredQuality(14_200)
        );
        assert_eq!(
            state::RecipeCategory::from_spec(&spec_37805, false).label(),
            "需品质 14200"
        );

        assert!(!spec_38243.is_collectable);
        assert_eq!(
            state::RecipeCategory::from_spec(&spec_38243, false),
            state::RecipeCategory::RequiredQuality(14_200)
        );
        assert_eq!(
            state::RecipeCategory::from_spec(&spec_hq, false),
            state::RecipeCategory::NormalHq
        );
        assert_eq!(
            state::RecipeCategory::from_spec(&spec_coll, false),
            state::RecipeCategory::Collectable
        );
        assert_eq!(
            state::RecipeCategory::from_spec(&spec_coll, false).label(),
            "收藏品"
        );

        // 2. End-to-end live pipeline with compact orange-box layout (5622/14204/35 WVR):
        //    Live UI badge, Overlay HUD source tag, and SQLite sessions.is_collectable must ALL agree!
        let mut state = AppState::new_isolated(None);
        state.config.selected_job = DoHJob::Wvr;
        state.live.monitoring = true;
        state.page = NavPage::Live;
        let matched_req_q = identify_recipe_from_limits_with_layout(
            (5622, 14_204, 35),
            &profile,
            Some(DoHJob::Wvr),
            Some(ValuePair::new(664, 664)),
            Some(CraftCondition::Normal),
            true,
            Some(true),
        )
        .expect("match 5622/14204/35");
        let mut pipeline = LiveCopilotPipeline::new(matched_req_q, 0);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: profile.clone(),
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let obs_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(35, 35)),
            progress: Some(ValuePair::new(0, 5622)),
            quality: Some(ValuePair::new(0, 14_204)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.96,
        };
        let mut obs_s2 = obs_s1.clone();
        obs_s2.step = Some(2);
        obs_s2.durability = Some(ValuePair::new(25, 35));
        obs_s2.quality = Some(ValuePair::new(1_200, 14_204));
        obs_s2.cp = Some(ValuePair::new(658, 664));

        let compact_rois = SynthesisWindowRois::default();
        assert_eq!(
            SynthesisLayoutKind::from_rois(&compact_rois, true),
            SynthesisLayoutKind::Collectable
        );

        for (obs, ts) in [
            (&obs_s1, 1_000u64),
            (&obs_s2, 3_500u64),
            (&obs_s2, 3_800u64),
        ] {
            let payload = pipeline
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    obs.clone(),
                    None,
                    None,
                    2.0,
                    1.0,
                    (1920, 1080),
                    None,
                    compact_rois,
                    Some(true),
                    false,
                    None,
                    &worker_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("payload");
            state.apply_runtime_sample(payload);
        }

        assert_eq!(
            state.live.recipe_category,
            state::RecipeCategory::RequiredQuality(14_200)
        );
        // Overlay HUD tag must show 需品质 14200, never 收藏品
        let hud = state.build_overlay_hud_snapshot();
        let src_tag = hud.recipe_source_tag.as_deref().unwrap_or("");
        assert!(
            src_tag.contains("需品质 14200"),
            "overlay source tag must show 需品质 14200, got: {src_tag}"
        );
        assert!(
            !src_tag.contains("收藏品"),
            "overlay source tag must NOT contain 收藏品, got: {src_tag}"
        );

        // Live UI headless render must show `需品质 14200` and NEVER `收藏品`
        let (_, live_out) = render_audit::render_state_to_image(&mut state, 1180, 820);
        let live_texts = render_audit::collect_text_shapes(&live_out);
        assert!(
            live_texts.iter().any(|t| t.text.contains("需品质 14200")),
            "live UI must display 需品质 14200 badge"
        );
        assert!(
            !live_texts.iter().any(|t| t.text == "收藏品"),
            "live UI must NOT display 收藏品 badge for 37805/38243"
        );

        // Persisted SQLite history session must have is_collectable == false & target_quality == Some(14200)
        let saved_summary = state
            .history_recent
            .first()
            .expect("active session must be persisted in history_db");
        assert!(
            !saved_summary.is_collectable,
            "SQLite sessions.is_collectable must be false for 37805/38243"
        );
        let saved_rec = state
            .history_db
            .load_session(&saved_summary.id)
            .expect("load session")
            .expect("session exists");
        assert!(!saved_rec.is_collectable);
        assert_eq!(saved_rec.target_quality, Some(14_200));
        assert_eq!(
            ui::live::history_record_category_badge(&saved_rec).as_deref(),
            Some("需品质 14200")
        );

        // Legacy DB row compatibility: even if an older DB row had stale is_collectable=true
        // with target_quality=Some(14200), replay badge still shows 需品质 14200 (never 收藏品).
        let mut legacy_rec = saved_rec.clone();
        legacy_rec.is_collectable = true;
        assert_eq!(
            ui::live::history_record_category_badge(&legacy_rec).as_deref(),
            Some("需品质 14200")
        );

        // 3. Contrast with a true collectable (`always_collectable == true`):
        //    Live UI renders `收藏品`, Overlay HUD shows `收藏品`, and SQLite persists `is_collectable == true`.
        let mut coll_state = AppState::new_isolated(None);
        coll_state.config.selected_job = true_coll_job;
        coll_state.live.monitoring = true;
        coll_state.page = NavPage::Live;
        let mut coll_pipeline = LiveCopilotPipeline::new(spec_coll.clone(), 0);
        let coll_worker_cfg = SharedWorkerConfig {
            job: true_coll_job,
            pinned_spec: Some(spec_coll.clone()),
            ..worker_cfg
        };
        let coll_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(spec_coll.max_durability),
                u32::from(spec_coll.max_durability),
            )),
            progress: Some(ValuePair::new(0, spec_coll.max_progress)),
            quality: Some(ValuePair::new(0, spec_coll.max_quality)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.96,
        };
        let mut coll_s2 = coll_s1.clone();
        coll_s2.step = Some(2);
        coll_s2.durability = Some(ValuePair::new(
            u32::from(spec_coll.max_durability.saturating_sub(10)),
            u32::from(spec_coll.max_durability),
        ));
        coll_s2.quality = Some(ValuePair::new(1_000, spec_coll.max_quality));
        coll_s2.cp = Some(ValuePair::new(658, 664));
        for (obs, ts) in [
            (&coll_s1, 1_000u64),
            (&coll_s2, 3_500u64),
            (&coll_s2, 3_800u64),
        ] {
            let payload = coll_pipeline
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    obs.clone(),
                    None,
                    None,
                    2.0,
                    1.0,
                    (1920, 1080),
                    None,
                    compact_rois,
                    Some(true),
                    false,
                    None,
                    &coll_worker_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("collectable payload");
            coll_state.apply_runtime_sample(payload);
        }

        assert_eq!(
            coll_state.live.recipe_category,
            state::RecipeCategory::Collectable
        );
        let coll_hud = coll_state.build_overlay_hud_snapshot();
        assert!(
            coll_hud
                .recipe_source_tag
                .as_deref()
                .is_some_and(|s| s.contains("收藏品"))
        );
        let (_, coll_out) = render_audit::render_state_to_image(&mut coll_state, 1180, 820);
        let coll_texts = render_audit::collect_text_shapes(&coll_out);
        assert!(
            coll_texts.iter().any(|t| t.text == "收藏品"),
            "live UI must display 收藏品 badge for true always_collectable recipe"
        );
        let coll_summary = coll_state
            .history_recent
            .first()
            .expect("collectable session persisted");
        assert!(coll_summary.is_collectable);
        let coll_rec = coll_state
            .history_db
            .load_session(&coll_summary.id)
            .expect("load collectable session")
            .expect("collectable session exists");
        assert!(coll_rec.is_collectable);
        assert_eq!(
            ui::live::history_record_category_badge(&coll_rec).as_deref(),
            Some("收藏品")
        );
        let _ = (ExpertState::initial(&spec_37805), ExpertAction::Reflect);
    }

    #[test]
    fn fix823_overlay_dirty_check_purity_and_clean_layer_masking() {
        use crate::config::{OverlayLayerFlags, OverlayPresetMode};
        use crate::overlay_builders::{
            LAYER_ADDON_LAYOUT, LAYER_CRAFT_HUD, LAYER_HOTBAR_HIGHLIGHT, LAYER_KEY_READINGS,
            LAYER_VISION_ROIS,
        };

        // 1. Clean mode: build_live_overlay_scene() MUST skip LAYER_ADDON_LAYOUT & LAYER_VISION_ROIS
        //    directly (without needing external filter_by_mask), while preserving LAYER_KEY_READINGS!
        let mut state = render_audit::build_fix821_overlay_comparison_state();
        state.live.monitoring = true;
        state.config.overlay_preset = OverlayPresetMode::Clean;
        state.config.overlay_layers = OverlayLayerFlags::from_preset(OverlayPresetMode::Clean);

        state.live.capture_ms = Some(14.2);
        let clean_a = state.build_live_overlay_scene();
        assert_eq!(
            clean_a.count_in_layer(LAYER_ADDON_LAYOUT),
            0,
            "Clean mode must skip building LAYER_ADDON_LAYOUT"
        );
        assert_eq!(
            clean_a.count_in_layer(LAYER_VISION_ROIS),
            0,
            "Clean mode must skip building LAYER_VISION_ROIS"
        );
        assert!(
            clean_a.count_in_layer(LAYER_KEY_READINGS) > 0,
            "Clean mode must preserve Item 821 LAYER_KEY_READINGS"
        );
        assert!(clean_a.count_in_layer(LAYER_CRAFT_HUD) > 0);
        assert!(clean_a.count_in_layer(LAYER_HOTBAR_HIGHLIGHT) > 0);

        // Fluctuating capture_ms must produce an IDENTICAL OverlayScene (zero dirty-check pollution).
        state.live.capture_ms = Some(37.9);
        let clean_b = state.build_live_overlay_scene();
        assert_eq!(
            clean_a, clean_b,
            "OverlayScene must stay equal across capture_ms jitter"
        );
        for item in &clean_a.items {
            if let overlay::OverlayPrimitive::HudCard { rows, .. } = &item.primitive {
                assert!(
                    rows.iter().all(|r| !r.value.contains("抓帧")),
                    "HudCard status line must not embed fluctuating capture_latency_ms"
                );
            }
        }

        // 2. Debug mode: 1% confidence jitter inside the same 5% bucket (97% vs 96% -> 95%)
        //    must produce an IDENTICAL OverlayScene.
        state.config.overlay_preset = OverlayPresetMode::Debug;
        state.config.overlay_layers = OverlayLayerFlags::from_preset(OverlayPresetMode::Debug);
        if let Some(ref mut obs) = state.live.last_observation {
            obs.confidence = 0.96;
        }
        let debug_a = state.build_live_overlay_scene();
        assert!(debug_a.count_in_layer(LAYER_ADDON_LAYOUT) > 0);
        assert!(debug_a.count_in_layer(LAYER_VISION_ROIS) > 0);
        if let Some(ref mut obs) = state.live.last_observation {
            obs.confidence = 0.97;
        }
        state.live.capture_ms = Some(9.1);
        let debug_b = state.build_live_overlay_scene();
        assert_eq!(
            debug_a, debug_b,
            "1% confidence jitter within a 5% bucket must not bust OverlayScene equality"
        );

        // 3. Paused monitoring + hide_when_idle=false must NOT hardcode "等待进入制作…".
        state.live.monitoring = false;
        state.live.is_crafting = false;
        state.live.window_status_text = "监控已暂停，点击「开始监控」恢复实机识别".to_string();
        state.config.overlay_hide_when_idle = false;
        let paused_scene =
            overlay_builders::build_expert_copilot_scene(&state.build_overlay_hud_snapshot());
        let paused_texts: Vec<&str> = paused_scene
            .items
            .iter()
            .filter_map(|i| match &i.primitive {
                overlay::OverlayPrimitive::HudStrip {
                    action_name,
                    reason_tag,
                    metrics_line,
                    ..
                } => Some(
                    [
                        Some(action_name.as_str()),
                        reason_tag.as_deref(),
                        (!metrics_line.is_empty()).then_some(metrics_line.as_str()),
                    ]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>(),
                ),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(
            paused_texts.iter().all(|t| !t.contains("等待进入制作")),
            "Paused HUD strip must not hardcode waiting-to-craft copy: {paused_texts:?}"
        );
        assert!(
            paused_texts.iter().any(|t| t.contains("监控已暂停")),
            "Paused HUD strip must reflect paused status: {paused_texts:?}"
        );
    }

    #[test]
    fn fix823_stop_monitoring_suspends_overlay_preserves_config_and_clears_stale_state() {
        let mut state = AppState::new_isolated(None);
        state.config.overlay_enabled = true;
        state.overlay_enabled = true;

        // Start a real loopback LocalApiServer on ephemeral port to verify idle reset on stop.
        let server = Arc::new(local_api::LocalApiServer::start(0).expect("start local api"));
        state.local_api_server = Some(Arc::clone(&server));

        // Simulate active crafting state on LocalApiServer as well so we verify clear_to_idle().
        let active_profile = state.effective_profile();
        let active_spec = damaged_waterway_component_preset(&active_profile);
        let active_state = craft_sim::ExpertState::initial(&active_spec);
        let active_bindings = local_api_bridge::build_bindings_snapshot_with_scale(
            state.config.selected_job,
            state.dat_snapshot.as_ref(),
            (1920, 1080),
            state.config.roi_calibration,
            state.live.buffer_to_game_scale,
        );
        let (active_snap, _) = local_api_bridge::build_state_snapshot(
            true,
            true,
            state.config.selected_job,
            &active_profile,
            &active_spec,
            &active_state,
            None,
            false,
            true,
            None,
            &active_bindings,
        );
        server.publish_state(active_snap, None);

        // Simulate active crafting state with transient warnings/banners/metrics populated.
        state.live.monitoring = true;
        state.live.window_connected = true;
        state.live.window_temporarily_hidden = true;
        state.live.is_crafting = true;
        state.live.recipe_identified = true;
        state.live.low_winrate_warning = Some("低胜率告警".to_string());
        state.live.capture_ms = Some(19.5);
        state.live.in_deterministic_kill_zone = true;
        state.live.expected_remaining_steps = Some(7.5);
        state.overlay_backend.set_enabled(true);
        state.overlay_backend.set_paused(false);
        assert!(state.overlay_backend.is_enabled());
        assert!(!state.overlay_backend.is_paused());
        assert!(state.effective_overlay_active());

        // Stop monitoring: overlay host MUST pause immediately WITHOUT disabling or mutating config.overlay_enabled!
        state.stop_monitoring();

        assert!(!state.live.monitoring);
        assert!(
            state.config.overlay_enabled,
            "stop_monitoring must NOT mutate config.overlay_enabled"
        );
        assert!(
            state.overlay_enabled,
            "stop_monitoring must NOT mutate user overlay_enabled toggle"
        );
        assert!(
            !state.effective_overlay_active(),
            "effective_overlay_active must be false while monitoring is paused"
        );
        assert!(
            state.overlay_backend.is_enabled(),
            "overlay_backend enabled preference must remain intact on stop_monitoring"
        );
        assert!(
            state.overlay_backend.is_paused(),
            "overlay_backend must be paused immediately on stop_monitoring"
        );

        // All stale live fields & debouncers MUST be cleared.
        assert!(!state.live.window_connected);
        assert!(!state.live.window_temporarily_hidden);
        assert!(!state.live.is_crafting);
        assert!(!state.live.recipe_identified);
        assert!(state.live.low_winrate_warning.is_none());
        assert!(state.live.capture_ms.is_none());
        assert!(!state.live.in_deterministic_kill_zone);
        assert!(state.live.expected_remaining_steps.is_none());
        assert!(state.live.recommendations.is_empty());

        // Local API HTTP /v1/state must reflect idle & monitoring=false.
        let base_url = format!("http://{}", server.bound_addr());
        let state_body = reqwest::blocking::get(format!("{base_url}/v1/state"))
            .expect("GET /v1/state")
            .text()
            .expect("read state response body");
        let state_json: serde_json::Value =
            serde_json::from_str(&state_body).expect("parse state json");
        assert_eq!(state_json["monitoring"], serde_json::json!(false));
        assert_eq!(state_json["window_open"], serde_json::json!(false));
        assert_eq!(state_json["craft_status"], serde_json::json!("idle"));
        assert!(state_json["recipe"].is_null());
        assert!(state_json["craft_state"].is_null());
        assert!(state_json["recommendation"].is_null());

        // Resuming monitoring unpauses overlay_backend while keeping enabled preference intact.
        state.start_monitoring();
        assert!(state.live.monitoring);
        assert!(state.effective_overlay_active());
        assert!(state.overlay_backend.is_enabled());
        assert!(!state.overlay_backend.is_paused());
        state.stop_monitoring();
        assert!(state.overlay_backend.is_enabled());
        assert!(state.overlay_backend.is_paused());
    }

    #[test]
    fn fix823_telemetry_status_caching_and_invalidation() {
        let mut state = AppState::new_isolated(None);
        assert_eq!(state.telemetry_status().pending_count, 0);

        // Write directly to history_db without notifying AppState cache.
        let now_s = telemetry::unix_now_secs();
        let profile = state.effective_profile();
        let spec = damaged_waterway_component_preset(&profile);
        let mk_steps = |n: u16| -> Vec<telemetry::HistoryStep> {
            (1..=n)
                .map(|step| telemetry::HistoryStep {
                    seq: step,
                    step,
                    dt: u32::from(step) * 2000,
                    condition: CraftCondition::Normal,
                    progress: u32::from(step) * 2500,
                    quality: u32::from(step) * 6000,
                    durability: 60u16.saturating_sub(step * 5),
                    cp: 764u16.saturating_sub(step * 18),
                    buffs_mask: 0,
                    physics_residual_ok: true,
                    inferred_action: Some(ExpertAction::BasicSynthesis),
                    inferred_action_confidence: Some(telemetry::ActionConfidence::Exact),
                    action_succeeded: Some(true),
                    is_terminal: false,
                    terminal_inferred: false,
                    mode: Some("auto".to_string()),
                    speed_pref: Some(0.5),
                    top3: Vec::new(),
                    winrate: Some(0.9),
                    root_u: Some(0.9),
                    root_est_steps: Some(4.0),
                    solve_ms: Some(19.2),
                    solve_sims: Some(2060),
                })
                .collect()
        };
        let sess =
            state.build_new_history_session("fix823_cache_test_01".to_string(), now_s, &spec, 0);
        state
            .history_db
            .insert_completed_session(
                &sess,
                telemetry::HistoryOutcome::Completed,
                now_s + 5,
                &mk_steps(4),
                spec.max_progress,
                spec.max_quality,
                4,
                &state.config.history_retention_policy(),
            )
            .expect("insert completed session");

        // Within 5s TTL, telemetry_status() returns cached snapshot without hitting SQLite.
        assert_eq!(
            state.telemetry_status().pending_count,
            0,
            "telemetry_status() must serve cached value without per-frame SQLite query"
        );
        assert!(
            !state.refresh_telemetry_status_if_stale(),
            "refresh_telemetry_status_if_stale must no-op within 5s TTL"
        );
        assert_eq!(state.telemetry_status().pending_count, 0);

        // Backdate cache past TTL -> refresh_telemetry_status_if_stale picks up the new row.
        state.telemetry_status_refreshed_at =
            std::time::Instant::now() - std::time::Duration::from_secs(6);
        assert!(state.refresh_telemetry_status_if_stale());
        assert_eq!(state.telemetry_status().pending_count, 1);

        // Entering Settings tab refreshes immediately even when cache is fresh.
        let sess2 = state.build_new_history_session(
            "fix823_cache_test_02".to_string(),
            now_s + 10,
            &spec,
            0,
        );
        state
            .history_db
            .insert_completed_session(
                &sess2,
                telemetry::HistoryOutcome::Completed,
                now_s + 15,
                &mk_steps(4),
                spec.max_progress,
                spec.max_quality,
                4,
                &state.config.history_retention_policy(),
            )
            .expect("insert second session");
        assert_eq!(state.telemetry_status().pending_count, 1);
        state.update(Message::Navigate(state::NavPage::Settings));
        assert_eq!(state.telemetry_status().pending_count, 2);

        // Clearing history refreshes cached telemetry_status immediately.
        state.update(Message::ClearHistoryDb);
        assert_eq!(state.telemetry_status().pending_count, 0);
    }

    #[test]
    fn telemetry_install_id_generation_reset_preview_and_invalid_override_consistency() {
        let mut state = AppState::new_isolated(None);
        assert!(!state.config.telemetry_opt_in);
        assert!(state.config.install_id.is_none());

        // Preview JSON transparently includes a valid UUID v4 install_id even before opt-in.
        let preview_before = state.telemetry_preview_json();
        telemetry::validate_zero_pii_json(&preview_before).expect("preview zero PII");
        let parsed_before: telemetry::CraftTelemetryReportV1 =
            serde_json::from_str(&preview_before).expect("parse preview");
        assert!(
            parsed_before
                .install_id
                .as_deref()
                .is_some_and(telemetry::is_valid_uuid_v4)
        );
        assert!(telemetry::is_valid_uuid_v4(&parsed_before.session_id));

        // First opt-in auto-generates a pure random UUID v4 install_id and surfaces it in preview.
        state.update(Message::SetTelemetryOptIn(true));
        assert!(state.config.telemetry_opt_in);
        let id1 = state
            .config
            .install_id
            .clone()
            .expect("install_id generated on first opt-in");
        assert!(telemetry::is_valid_uuid_v4(&id1));
        assert_eq!(state.telemetry.install_id().as_deref(), Some(id1.as_str()));
        let parsed_after: telemetry::CraftTelemetryReportV1 =
            serde_json::from_str(&state.telemetry_preview_json()).expect("parse preview");
        assert_eq!(parsed_after.install_id.as_deref(), Some(id1.as_str()));

        // Resetting anonymous ID generates a fresh distinct UUID v4 and updates preview + manager.
        state.update(Message::ResetTelemetryInstallId);
        let id2 = state
            .config
            .install_id
            .clone()
            .expect("install_id present after reset");
        assert!(telemetry::is_valid_uuid_v4(&id2));
        assert_ne!(id1, id2);
        assert_eq!(state.telemetry.install_id().as_deref(), Some(id2.as_str()));
        let parsed_reset: telemetry::CraftTelemetryReportV1 =
            serde_json::from_str(&state.telemetry_preview_json()).expect("parse preview");
        assert_eq!(parsed_reset.install_id.as_deref(), Some(id2.as_str()));

        // Invalid non-HTTPS endpoint override surfaces cleanly and keeps switch & status consistent.
        let bad_cfg = telemetry::TelemetryConfig {
            opt_in: true,
            endpoint_override: Some("http://craft.icexiv.top/api/telemetry".to_string()),
            allow_insecure_http: false,
            ..telemetry::TelemetryConfig::default()
        };
        let err = telemetry::TelemetryManager::new(Arc::clone(&state.history_db), bad_cfg)
            .expect_err("non-HTTPS non-loopback override must fail");
        state.telemetry_endpoint_error = Some(err.to_string());
        state.config.telemetry_endpoint_override =
            Some("http://craft.icexiv.top/api/telemetry".to_string());
        state.config.telemetry_opt_in = false;
        state.telemetry.set_opt_in(false);
        state.refresh_history_cache();
        assert_eq!(
            state.config.telemetry_opt_in,
            state.telemetry_status().opt_in
        );

        // Re-enabling opt-in clears the invalid override cleanly.
        state.update(Message::SetTelemetryOptIn(true));
        assert!(state.telemetry_endpoint_error.is_none());
        assert!(state.config.telemetry_endpoint_override.is_none());
        assert!(state.config.telemetry_opt_in);
        assert!(state.telemetry_status().opt_in);
    }

    #[test]
    fn telemetry_session_persist_populates_rl_ready_fields_and_buffs_mask_bits() {
        let mut state = AppState::new_isolated(None);
        state.dat_available_actions_mask = (1u64 << ExpertAction::MuscleMemory.bit_index())
            | (1u64 << ExpertAction::MaterialMiracle.bit_index());
        let mut spec = damaged_waterway_component_preset(&state.effective_profile());
        spec.material_miracle_charges = 2;
        spec.stellar_steady_hand_charges = 1;
        spec.quality_tiers = [10000, 20000, 31500];

        let buffs = craft_sim::ExpertBuffs {
            final_appraisal: 4,
            ..Default::default()
        };
        let mk_step = |step: u16, rec: ExpertAction, actual: ExpertAction, ok: bool| {
            craft_session::SessionStepRecord {
                seq: step,
                step,
                dt_ms: u32::from(step) * 2000,
                condition: CraftCondition::Sturdy,
                progress: u32::from(step) * 2500,
                quality: 500 + u32::from(step - 1) * 4000,
                durability: 60u16.saturating_sub(step * 5),
                cp: 764u16.saturating_sub(step * 18),
                buffs,
                steady_hand_left: 2,
                steady_hand_charges: 1,
                material_miracle_left: 43,
                material_miracle_charges: 2,
                physics_residual_ok: true,
                inferred_action: Some(actual),
                inferred_action_confidence: Some(craft_session::ActionConfidence::Exact),
                action_succeeded: Some(ok),
                is_terminal: false,
                terminal_inferred: false,
                mode: Some("auto".to_string()),
                speed_pref: Some(0.48),
                top3: vec![craft_session::SessionTopAction {
                    action: rec,
                    winrate: 0.91,
                    expected_quality: 31520,
                    completion_prob: 0.99,
                }],
                winrate: Some(0.91),
                root_u: Some(0.89),
                root_est_steps: Some(14.5),
                solve_ms: Some(19.8),
                solve_sims: Some(2160),
            }
        };
        let steps = vec![
            mk_step(
                1,
                ExpertAction::MuscleMemory,
                ExpertAction::MuscleMemory,
                true,
            ),
            mk_step(
                2,
                ExpertAction::Veneration,
                ExpertAction::RapidSynthesis,
                false,
            ),
            mk_step(
                3,
                ExpertAction::BasicSynthesis,
                ExpertAction::BasicSynthesis,
                true,
            ),
        ];
        let now_s = telemetry::unix_now_secs();
        let mut final_st = craft_sim::ExpertState::initial(&spec);
        final_st.step = 4;
        final_st.progress = spec.max_progress;
        final_st.quality = 31500;
        state.execute_session_persist_ops(&[
            craft_session::SessionPersistOp::Begin {
                session_id: "craft_rl_ready_01".to_string(),
                started_at: now_s - 20,
                spec: spec.clone(),
                steps: steps.clone(),
                final_progress: spec.max_progress,
                final_quality: 31500,
                total_steps: 4,
            },
            craft_session::SessionPersistOp::Finalize {
                session_id: "craft_rl_ready_01".to_string(),
                outcome: craft_session::SessionTerminalKind::Completed,
                ended_at: now_s,
                spec: spec.clone(),
                final_state: final_st,
                steps,
                final_progress: spec.max_progress,
                final_quality: 31500,
                total_steps: 4,
            },
        ]);

        let rec = state
            .history_db
            .load_session("craft_rl_ready_01")
            .unwrap()
            .expect("session stored");
        let rep = rec.to_telemetry_report();
        assert!(telemetry::is_valid_uuid_v4(&rep.session_id));
        assert_eq!(rep.recipe.initial_quality, 500);
        assert_eq!(rep.recipe.max_progress, spec.max_progress);
        assert_eq!(rep.recipe.max_quality, spec.max_quality);
        assert_eq!(rep.recipe.max_durability, spec.max_durability);
        assert_eq!(rep.recipe.material_miracle_charges, 2);
        assert_eq!(rep.recipe.collectible_thresholds, [10000, 20000, 31500]);
        assert_eq!(
            rep.crafter.available_actions_mask,
            state.dat_available_actions_mask
        );
        assert_eq!(rep.solver.threads, 1);
        assert!((rep.solver.mean_step_ms - 19.8).abs() < 0.01);
        assert_eq!(rep.solver.mean_sims_per_step, 2160);
        assert_eq!(rep.outcome.start_step, 1);
        assert_eq!(rep.outcome.user_override_count, 1);
        assert_eq!(rep.steps[1].action_succeeded, Some(false));
        assert_eq!(
            rep.steps[0].action_conf,
            telemetry::TelemetryActionConf::Exact
        );
        assert_eq!(rep.steps[0].root_u, Some(0.89));
        assert_eq!(rep.steps[0].root_est_steps, Some(14.5));

        let (dec_buffs, dec_extras) = telemetry::decode_buffs_mask_full(rep.steps[0].buffs_mask);
        assert_eq!(dec_buffs.final_appraisal, 4);
        assert_eq!(dec_extras.steady_hand_left, 2);
        assert_eq!(dec_extras.steady_hand_charges, 1);
        assert_eq!(dec_extras.material_miracle_left, 43);
        assert_eq!(dec_extras.material_miracle_charges, 2);

        let json = serde_json::to_string(&rep).expect("serialize");
        telemetry::validate_zero_pii_json(&json).expect("zero PII");
    }

    #[test]
    fn fix823_recipe_keep_preserves_session_max_cp_and_poll_backoff_intervals() {
        // 1. Dynamic worker poll intervals & UI fallback repaint intervals.
        assert_eq!(
            runtime::compute_worker_poll_interval_ms(true, true, true),
            220
        );
        assert_eq!(
            runtime::compute_worker_poll_interval_ms(true, true, false),
            550
        );
        assert_eq!(
            runtime::compute_worker_poll_interval_ms(true, false, false),
            1000
        );
        assert_eq!(
            runtime::compute_worker_poll_interval_ms(false, false, false),
            1000
        );

        assert_eq!(
            state::compute_ui_fallback_repaint_ms(false, true, true),
            200
        );
        assert_eq!(
            state::compute_ui_fallback_repaint_ms(false, true, false),
            250
        );
        assert_eq!(
            state::compute_ui_fallback_repaint_ms(false, false, true),
            400
        );
        assert_eq!(state::compute_ui_fallback_repaint_ms(true, true, true), 400);

        // 2. LimitsDecision::Keep preserves session max_cp across transient obs.cp == None frames,
        //    while honoring explicit manual stat edits.
        let mut profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 620,
            manipulation: true,
            ..Default::default()
        };
        let init_spec = damaged_waterway_component_preset(&profile);
        let mut pipeline = runtime::LiveCopilotPipeline::new(init_spec.clone(), 0);
        let mut cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: profile.clone(),
            pinned_spec: None,
            speed_preference: craft_rl::SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::default(),
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let mut obs = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(init_spec.max_durability),
                u32::from(init_spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, init_spec.max_progress)),
            quality: Some(ValuePair::new(0, init_spec.max_quality)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.98,
        };

        // Frame 1: Switch -> locks recipe with food CP 764.
        let p1 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs.clone(),
                None,
                None,
                5.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("frame 1");
        assert!(p1.recipe_identified);
        assert_eq!(p1.spec.max_cp, 764);

        // Frame 2: Keep with transient obs.cp == None -> MUST keep max_cp == 764 (no flip back to 620!).
        obs.cp = None;
        let p2 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs.clone(),
                None,
                None,
                5.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_220,
                None,
            )
            .expect("frame 2");
        assert_eq!(
            p2.spec.max_cp, 764,
            "transient obs.cp == None on LimitsDecision::Keep must preserve active session max_cp"
        );

        // Frame 3: Explicit manual CP edit (620 -> 600) while obs.cp == None -> honored immediately!
        profile.cp = 600;
        cfg.profile = profile;
        cfg.solver_rev += 1;
        let p3 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs,
                None,
                None,
                5.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_440,
                None,
            )
            .expect("frame 3");
        assert_eq!(
            p3.spec.max_cp, 600,
            "explicit manual CP edit must override locked session max_cp"
        );

        // Frame 4: After disconnect(), food CP from a prior craft must not leak via ObservedCpDebouncer
        // into a fresh craft of the same recipe with obs.cp == None, and a pre-set stop_flag must
        // cooperatively cancel solver search without caching partial output.
        let _ = pipeline.disconnect(1_660);
        let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
        pipeline.set_stop_flag(Some(Arc::clone(&cancel_flag)));
        let obs_after_disconnect = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(init_spec.max_durability),
                u32::from(init_spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, init_spec.max_progress)),
            quality: Some(ValuePair::new(0, init_spec.max_quality)),
            cp: None,
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.98,
        };
        let p4 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs_after_disconnect,
                None,
                None,
                5.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_880,
                None,
            )
            .expect("frame 4");
        assert_eq!(
            p4.spec.max_cp, 600,
            "ObservedCpDebouncer must be reset on disconnect before starting a new craft"
        );
        assert!(
            p4.solve_output.is_none(),
            "cancelled solve_with_cancel must not cache partial solve output"
        );
    }

    #[test]
    fn fix824_routine_notices_stay_in_status_bar_and_never_open_floating_card() {
        let mut s = AppState::audit_live_state(false, false);
        s.set_notice("已删除该条制作记录");
        s.update(Message::MarkVersionCopied);
        assert!(
            !s.should_show_update_card(),
            "routine notices and copy feedback must not open the bottom-right floating update card"
        );
        let (w, h) = (1180u32, 820u32);
        let bar_top = h as f32 - crate::ui::STATUS_BAR_HEIGHT;
        let (_, out) = render_audit::render_state_to_image(&mut s, w, h);
        let texts = render_audit::collect_text_shapes(&out);
        let notice_txt = texts
            .iter()
            .find(|t| t.text.contains("已删除该条制作记录"))
            .expect("routine notice should render quietly inline in the status bar");
        assert!(
            notice_txt.rect.min.y >= bar_top - 1.0 && notice_txt.rect.max.y <= h as f32 + 1.0,
            "routine notice ({:?}) must stay strictly inside bottom status bar (top={bar_top})",
            notice_txt.rect
        );
    }

    #[test]
    fn fix824_update_card_dismiss_reopen_and_persistence() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv-fix824-dismiss-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
        let cfg_path = tmp_dir.join("config.json");

        let make_release =
            |ver: &str, tag: &str, commit: &str, notes: &str| updater::ChannelRelease {
                version: ver.to_string(),
                tag: tag.to_string(),
                commit: commit.to_string(),
                build: Some(25),
                attempt: Some(1),
                published_at: "2026-12-28T05:00:00Z".to_string(),
                release_notes: notes.to_string(),
                release_notes_url: Some(format!(
                    "https://github.com/icexiv/icexiv-craft/releases/tag/{tag}"
                )),
                min_updater_version: "0.1.0".to_string(),
                assets: std::collections::BTreeMap::new(),
            };

        let rel_v020 = make_release(
            "0.2.0",
            "v0.2.0",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "### 新增\n- 右下角更新提示卡片 ([d3b78de](https://github.com/icexiv/icexiv-craft/commit/d3b78de))\n",
        );

        let mut s = AppState::new_isolated(None);
        s.isolated_mode = false;
        s.config_path = cfg_path.clone();
        s.incoming_update_release = Some(rel_v020.clone());
        s.updater_state = state::UpdaterUiState::Available {
            version: rel_v020.display_version(),
            notes: rel_v020.release_notes.clone(),
            filename: "icexiv-craft-helper-v0.2.0-linux-x86_64.tar.gz".to_string(),
            size_bytes: 12_500_000,
            source_label: "国内镜像".to_string(),
            archive_url_label: "https://cdn.icexiv.top/releases/icexiv-craft/v0.2.0/pkg.tar.gz"
                .to_string(),
        };

        assert!(s.should_show_update_card());
        assert_eq!(s.update_card_title().as_deref(), Some("发现新版本 v0.2.0"));

        // Dismiss -> persisted to config.json
        s.update(Message::DismissUpdateCard);
        assert!(s.is_current_update_dismissed());
        assert!(!s.should_show_update_card());
        assert_eq!(
            s.config.dismissed_update_id.as_deref(),
            Some("v0.2.0:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );

        // Reload config on a fresh state with the same release -> stays dismissed
        let reloaded_cfg = crate::config::AppConfig::load_from(&cfg_path);
        assert_eq!(
            reloaded_cfg.dismissed_update_id.as_deref(),
            Some("v0.2.0:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        let mut s2 = AppState::new_isolated(None);
        s2.config = reloaded_cfg;
        s2.incoming_update_release = Some(rel_v020.clone());
        s2.updater_state = s.updater_state.clone();
        assert!(
            !s2.should_show_update_card(),
            "same dismissed update must not re-pop on next launch"
        );

        // Clicking status bar pill re-opens the Update Card
        s2.update(Message::ReopenUpdateCard);
        assert!(s2.should_show_update_card());

        // Newer release arrives -> pops again even without manual reopen
        let rel_v030 = make_release(
            "0.3.0",
            "v0.3.0",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "### 修复\n- 下一版本修复\n",
        );
        s2.update_card_force_open = false;
        s2.incoming_update_release = Some(rel_v030.clone());
        s2.updater_state = state::UpdaterUiState::Available {
            version: rel_v030.display_version(),
            notes: rel_v030.release_notes.clone(),
            filename: "icexiv-craft-helper-v0.3.0-linux-x86_64.tar.gz".to_string(),
            size_bytes: 12_800_000,
            source_label: "国内镜像".to_string(),
            archive_url_label: "https://cdn.icexiv.top/releases/icexiv-craft/v0.3.0/pkg.tar.gz"
                .to_string(),
        };
        assert!(
            s2.should_show_update_card(),
            "newer release must automatically pop even if older release was dismissed"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn fix824_headless_notifications_geometry_non_overlap_and_qa_pngs() {
        let (w, h) = (1180u32, 820u32);
        let bar_top = h as f32 - crate::ui::STATUS_BAR_HEIGHT;

        let find_main_cards = |out: &eframe::egui::FullOutput,
                               p: crate::theme::Palette|
         -> (eframe::egui::Rect, eframe::egui::Rect) {
            let rects = render_audit::collect_rect_shapes(out);
            let radius = eframe::egui::CornerRadius::same(crate::theme::RADIUS_CARD);
            let main_left = crate::ui::SIDEBAR_WIDTH;
            let min_full_w = (w as f32 - main_left) * 0.85;
            let mut candidates: Vec<eframe::egui::Rect> = rects
                .into_iter()
                .filter(|r| {
                    r.fill == p.surface
                        && r.stroke_color == p.border
                        && r.corner_radius == radius
                        && r.rect.min.x >= main_left
                        && r.rect.height() >= 150.0
                        && r.rect.width() >= min_full_w
                })
                .map(|r| r.rect)
                .collect();
            candidates.sort_by(|a, b| a.min.y.total_cmp(&b.min.y));
            assert!(
                candidates.len() >= 2,
                "expected 2 full-width main cards (Decision + Chart), got {candidates:?}"
            );
            (candidates[0], candidates[1])
        };

        let incoming_release = updater::ChannelRelease {
            version: "0.2.0".to_string(),
            tag: "v0.2.0".to_string(),
            commit: "940336b2168469100e4922330825716ed5b3c5c3".to_string(),
            build: Some(26),
            attempt: Some(1),
            published_at: "2026-12-28T05:00:00Z".to_string(),
            release_notes: "### 新增\n- 右下角版本更新提示卡片，发现新版本时不再引起主界面位移 ([d3b78de](https://github.com/icexiv/icexiv-craft/commit/d3b78de))\n- 内置更新日志查看器，支持点击提交编号跳转 GitHub ([66f6e1f](https://github.com/icexiv/icexiv-craft/commit/66f6e1f))\n\n### 修复\n- 区分需品质普通配方与收藏品配方的目标品质判定 ([940336b](https://github.com/icexiv/icexiv-craft/commit/940336b))\n".to_string(),
            release_notes_url: Some("https://github.com/icexiv/icexiv-craft/releases/tag/v0.2.0".to_string()),
            min_updater_version: "0.1.0".to_string(),
            assets: std::collections::BTreeMap::new(),
        };

        // 0. Baseline light state without any notifications (to verify zero layout shift)
        let mut baseline = AppState::audit_live_state(false, false);
        let p_light = baseline.palette();
        let (_, base_out) = render_audit::render_state_to_image(&mut baseline, w, h);
        let (base_top, base_bottom) = find_main_cards(&base_out, p_light);

        // 1. Light theme: Version Update Card ONLY above bottom status bar (no generic toast)
        let mut light_state = AppState::audit_live_state(false, false);
        light_state.incoming_update_release = Some(incoming_release.clone());
        light_state.updater_state = state::UpdaterUiState::Available {
            version: incoming_release.display_version(),
            notes: incoming_release.release_notes.clone(),
            filename: "icexiv-craft-helper-v0.2.0-windows-x86_64.zip".to_string(),
            size_bytes: 13_200_000,
            source_label: "国内镜像".to_string(),
            archive_url_label: "https://cdn.icexiv.top/releases/icexiv-craft/v0.2.0/pkg.zip"
                .to_string(),
        };

        let (img_light, out_light) = render_audit::render_state_to_image(&mut light_state, w, h);
        let (notif_top, notif_bottom) = find_main_cards(&out_light, p_light);
        assert!(
            (base_top.min.y - notif_top.min.y).abs() <= 0.5
                && (base_top.max.y - notif_top.max.y).abs() <= 0.5
                && (base_bottom.min.y - notif_bottom.min.y).abs() <= 0.5
                && (base_bottom.max.y - notif_bottom.max.y).abs() <= 0.5,
            "showing bottom-right update card must cause zero layout shift on main cards"
        );

        let light_texts = render_audit::collect_text_shapes(&out_light);
        let upd_title = light_texts
            .iter()
            .find(|t| t.text == "发现新版本 v0.2.0")
            .expect("update card title must be visible");
        let upd_btn = light_texts
            .iter()
            .find(|t| t.text == "立即更新")
            .expect("update card primary action must be visible");
        let _notes_btn = light_texts
            .iter()
            .find(|t| t.text == "更新内容")
            .expect("update card changelog action must be visible");
        let _later_btn = light_texts
            .iter()
            .find(|t| t.text == "稍后")
            .expect("update card dismiss action must be visible");

        assert!(
            upd_title.rect.max.y < upd_btn.rect.min.y,
            "update card title ({:?}) must sit above action row ({:?})",
            upd_title.rect,
            upd_btn.rect
        );
        assert!(
            upd_btn.rect.max.y <= bar_top - 4.0,
            "update card bottom ({}) must stay strictly above status bar top ({bar_top})",
            upd_btn.rect.max.y
        );

        // 2. Dark theme: dismissed update pill next to v0.1.0 · <sha7> in status bar (no floating overlay)
        let mut dark_state = AppState::audit_live_state(true, false);
        dark_state.incoming_update_release = Some(incoming_release.clone());
        dark_state.updater_state = light_state.updater_state.clone();
        dark_state.update(Message::DismissUpdateCard);
        let expected_ver = dark_state.version_badge_text();

        let (img_dark, out_dark) = render_audit::render_state_to_image(&mut dark_state, w, h);
        let dark_texts = render_audit::collect_text_shapes(&out_dark);
        assert!(
            dark_texts.iter().all(|t| t.text != "立即更新"),
            "dismissed update card must not render when collapsed to status bar pill"
        );
        let bar_texts: Vec<_> = dark_texts
            .iter()
            .filter(|t| t.rect.min.y >= bar_top - 1.0 && t.rect.max.y <= h as f32 + 1.0)
            .collect();
        let pill_txt = bar_texts
            .iter()
            .find(|t| t.text == "有更新")
            .expect("status bar must show dismissed update pill '有更新'");
        let ver_txt = bar_texts
            .iter()
            .find(|t| t.text == expected_ver)
            .expect("status bar must show version text next to update pill");
        assert!(
            pill_txt.rect.max.x + 4.0 <= ver_txt.rect.min.x,
            "status bar update pill ({:?}) must sit cleanly to the left of version ({:?})",
            pill_txt.rect,
            ver_txt.rect
        );

        // 3a. Light theme: Changelog modal (IncomingUpdate tab) using synthetic release notes
        //     to deterministically verify formatted bullets and clickable commit hash pills.
        let mut modal_state = AppState::audit_live_state(false, false);
        modal_state.incoming_update_release = Some(incoming_release);
        modal_state.updater_state = light_state.updater_state.clone();
        modal_state.update(Message::DismissUpdateCard);
        modal_state.update(Message::OpenChangelogModal(
            state::ChangelogModalTab::IncomingUpdate,
        ));

        let (_, out_incoming_modal) = render_audit::render_state_to_image(&mut modal_state, w, h);
        let incoming_modal_texts = render_audit::collect_text_shapes(&out_incoming_modal);
        assert!(
            incoming_modal_texts.iter().any(|t| t.text == "更新日志"),
            "changelog modal header must be visible"
        );
        assert!(
            incoming_modal_texts.iter().any(|t| t.text == "新增"),
            "incoming changelog modal must render 新增 section"
        );
        assert!(
            incoming_modal_texts.iter().any(|t| t.text == "修复"),
            "incoming changelog modal must render 修复 section"
        );
        let incoming_commit_pill = incoming_modal_texts
            .iter()
            .find(|t| t.text == "d3b78de")
            .expect("incoming changelog modal must render clickable commit hash pill d3b78de");
        assert!(
            incoming_modal_texts.iter().any(|t| t.text == "66f6e1f"),
            "incoming changelog modal must render clickable commit hash pill 66f6e1f"
        );
        assert!(
            incoming_modal_texts.iter().any(|t| t.text == "940336b"),
            "incoming changelog modal must render clickable commit hash pill 940336b"
        );
        assert!(
            incoming_modal_texts
                .iter()
                .all(|t| !t.text.contains("覆盖层")),
            "changelog modal must consistently use 浮层 rather than 覆盖层"
        );

        // Verify clicking the commit hash pill emits OpenUrl with the exact GitHub commit URL
        let click_ctx = eframe::egui::Context::default();
        crate::theme::setup_fonts(&click_ctx);
        crate::theme::apply_theme(&click_ctx, modal_state.config.theme_mode);
        let click_pos = incoming_commit_pill.rect.center();
        let mut collected_urls: Vec<String> = Vec::new();
        for frame_idx in 0..5 {
            let mut raw = eframe::egui::RawInput {
                screen_rect: Some(eframe::egui::Rect::from_min_size(
                    eframe::egui::Pos2::ZERO,
                    eframe::egui::vec2(w as f32, h as f32),
                )),
                time: Some((frame_idx + 1) as f64 * 0.016),
                ..Default::default()
            };
            match frame_idx {
                2 => {
                    raw.events
                        .push(eframe::egui::Event::PointerMoved(click_pos));
                    raw.events.push(eframe::egui::Event::PointerButton {
                        pos: click_pos,
                        button: eframe::egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: eframe::egui::Modifiers::NONE,
                    });
                }
                3 => {
                    raw.events
                        .push(eframe::egui::Event::PointerMoved(click_pos));
                    raw.events.push(eframe::egui::Event::PointerButton {
                        pos: click_pos,
                        button: eframe::egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: eframe::egui::Modifiers::NONE,
                    });
                }
                _ => {}
            }
            let out = click_ctx.run(raw, |ctx| {
                ui::show(ctx, &mut modal_state);
            });
            for cmd in out.platform_output.commands {
                if let eframe::egui::OutputCommand::OpenUrl(open) = cmd {
                    collected_urls.push(open.url);
                }
            }
        }
        assert!(
            collected_urls
                .iter()
                .any(|u| u == "https://github.com/icexiv/icexiv-craft/commit/d3b78de"),
            "clicking commit hash pill must emit OpenUrl for commit d3b78de, got: {collected_urls:?}"
        );

        // 3b. Light theme: Real embedded CHANGELOG.md tab renders cleanly (every parsed section of
        //     the selected release entry, v0.1.0 in the version list, and clickable commit hash
        //     pills upon scrolling into view) and uses consistent 浮层 terminology (no brittle
        //     hardcoded section names or historic hash pins).
        modal_state.update(Message::SetChangelogModalTab(
            state::ChangelogModalTab::CurrentHistory,
        ));
        let embedded_entries = changelog::embedded_changelog_versions();
        let selected_idx = modal_state
            .changelog_selected_version
            .as_deref()
            .and_then(|id| embedded_entries.iter().position(|e| e.id == id))
            .or_else(|| {
                changelog::resolve_default_version_index(
                    embedded_entries,
                    &modal_state.identity.version,
                )
            })
            .expect("embedded changelog must contain at least one release entry");
        let selected_entry = &embedded_entries[selected_idx];
        let expected_sections: Vec<&str> = selected_entry
            .blocks
            .iter()
            .filter_map(|b| match b {
                changelog::ChangelogBlock::H3(heading) => Some(heading.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            !expected_sections.is_empty(),
            "selected embedded changelog entry {} must contain at least one section",
            selected_entry.id
        );

        let (img_modal, out_modal) = render_audit::render_state_to_image(&mut modal_state, w, h);
        let modal_texts = render_audit::collect_text_shapes(&out_modal);
        assert!(
            modal_texts.iter().any(|t| t.text == "更新日志"),
            "embedded changelog modal header must be visible"
        );
        let mut seen_sections: std::collections::HashSet<String> = expected_sections
            .iter()
            .filter(|section| modal_texts.iter().any(|t| t.text == **section))
            .map(|section| (*section).to_string())
            .collect();
        assert!(
            modal_texts.iter().all(|t| !t.text.contains("覆盖层")),
            "embedded changelog modal must consistently use 浮层 rather than 覆盖层"
        );

        // Drive an interactive egui context, scrolling down inside the modal if a long release
        // pushes later section headings or clickable commit hash pills below the initial viewport.
        let emb_click_ctx = eframe::egui::Context::default();
        crate::theme::setup_fonts(&emb_click_ctx);
        crate::theme::apply_theme(&emb_click_ctx, modal_state.config.theme_mode);
        let modal_center = eframe::egui::pos2(w as f32 * 0.5, h as f32 * 0.5);
        let left_list_pos = modal_texts
            .iter()
            .find(|t| t.text == format!("v{}", env!("CARGO_PKG_VERSION")))
            .map(|t| t.rect.center())
            .unwrap_or_else(|| eframe::egui::pos2(w as f32 * 0.22, h as f32 * 0.5));
        let mut saw_v010 = modal_texts.iter().any(|t| t.text == "v0.1.0");
        let mut visible_commit_pill: Option<(String, eframe::egui::Pos2)> = modal_texts
            .iter()
            .find(|t| changelog::is_commit_hash_label(&t.text))
            .map(|t| (t.text.clone(), t.rect.center()));
        let mut frame_idx = 0usize;
        for _ in 0..24 {
            frame_idx += 1;
            let all_sections_seen = expected_sections
                .iter()
                .all(|section| seen_sections.contains(*section));
            let mut raw = eframe::egui::RawInput {
                screen_rect: Some(eframe::egui::Rect::from_min_size(
                    eframe::egui::Pos2::ZERO,
                    eframe::egui::vec2(w as f32, h as f32),
                )),
                time: Some(frame_idx as f64 * 0.016),
                ..Default::default()
            };
            if frame_idx >= 3 && (visible_commit_pill.is_none() || !all_sections_seen) {
                raw.events
                    .push(eframe::egui::Event::PointerMoved(modal_center));
                raw.events.push(eframe::egui::Event::MouseWheel {
                    unit: eframe::egui::MouseWheelUnit::Point,
                    delta: eframe::egui::vec2(0.0, -140.0),
                    modifiers: eframe::egui::Modifiers::NONE,
                });
            } else if frame_idx >= 3 && !saw_v010 {
                // Scroll the left version list when older releases (v0.1.0) sit below the fold
                raw.events
                    .push(eframe::egui::Event::PointerMoved(left_list_pos));
                raw.events.push(eframe::egui::Event::MouseWheel {
                    unit: eframe::egui::MouseWheelUnit::Point,
                    delta: eframe::egui::vec2(0.0, -140.0),
                    modifiers: eframe::egui::Modifiers::NONE,
                });
            }
            let out = emb_click_ctx.run(raw, |ctx| {
                ui::show(ctx, &mut modal_state);
            });
            let cur_texts = render_audit::collect_text_shapes(&out);
            assert!(
                cur_texts.iter().all(|t| !t.text.contains("覆盖层")),
                "embedded changelog modal must consistently use 浮层 rather than 覆盖层"
            );
            for section in &expected_sections {
                if cur_texts.iter().any(|t| t.text == *section) {
                    seen_sections.insert((*section).to_string());
                }
            }
            if cur_texts.iter().any(|t| t.text == "v0.1.0") {
                saw_v010 = true;
            }
            if let Some(pill) = cur_texts.iter().find(|t| {
                changelog::is_commit_hash_label(&t.text) && t.rect.bottom() < h as f32 * 0.72
            }) {
                visible_commit_pill = Some((pill.text.clone(), pill.rect.center()));
            }
            if saw_v010
                && visible_commit_pill.is_some()
                && expected_sections
                    .iter()
                    .all(|section| seen_sections.contains(*section))
                && frame_idx >= 3
            {
                break;
            }
        }
        // Let ScrollArea finish smooth-scroll animation (advance virtual clock), then sample stationary pill rect.
        let mut t_sec = frame_idx as f64 * 0.016;
        for _ in 0..4 {
            t_sec += 0.5;
            let raw = eframe::egui::RawInput {
                screen_rect: Some(eframe::egui::Rect::from_min_size(
                    eframe::egui::Pos2::ZERO,
                    eframe::egui::vec2(w as f32, h as f32),
                )),
                time: Some(t_sec),
                ..Default::default()
            };
            let out = emb_click_ctx.run(raw, |ctx| {
                ui::show(ctx, &mut modal_state);
            });
            let cur_texts = render_audit::collect_text_shapes(&out);
            for section in &expected_sections {
                if cur_texts.iter().any(|t| t.text == *section) {
                    seen_sections.insert((*section).to_string());
                }
            }
            if let Some(pill) = cur_texts.iter().find(|t| {
                changelog::is_commit_hash_label(&t.text)
                    && t.rect.top() > h as f32 * 0.25
                    && t.rect.bottom() < h as f32 * 0.72
            }) {
                visible_commit_pill = Some((pill.text.clone(), pill.rect.center()));
            }
        }
        for section in &expected_sections {
            assert!(
                seen_sections.contains(*section),
                "embedded changelog modal for {} must render section heading {section:?}, saw: {seen_sections:?}",
                selected_entry.id
            );
        }
        assert!(
            saw_v010,
            "embedded changelog modal must render v0.1.0 release badge"
        );
        let (emb_pill_text, emb_click_pos) = visible_commit_pill
            .expect("embedded changelog modal must render at least one clickable commit hash pill");

        // Verify clicking the rendered embedded changelog commit hash pill emits OpenUrl
        let expected_emb_url =
            format!("https://github.com/icexiv/icexiv-craft/commit/{emb_pill_text}");
        let mut emb_urls: Vec<String> = Vec::new();
        for step in 0..4 {
            t_sec += 0.016;
            let mut raw = eframe::egui::RawInput {
                screen_rect: Some(eframe::egui::Rect::from_min_size(
                    eframe::egui::Pos2::ZERO,
                    eframe::egui::vec2(w as f32, h as f32),
                )),
                time: Some(t_sec),
                ..Default::default()
            };
            match step {
                1 => {
                    raw.events
                        .push(eframe::egui::Event::PointerMoved(emb_click_pos));
                    raw.events.push(eframe::egui::Event::PointerButton {
                        pos: emb_click_pos,
                        button: eframe::egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: eframe::egui::Modifiers::NONE,
                    });
                }
                2 => {
                    raw.events
                        .push(eframe::egui::Event::PointerMoved(emb_click_pos));
                    raw.events.push(eframe::egui::Event::PointerButton {
                        pos: emb_click_pos,
                        button: eframe::egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: eframe::egui::Modifiers::NONE,
                    });
                }
                _ => {}
            }
            let out = emb_click_ctx.run(raw, |ctx| {
                ui::show(ctx, &mut modal_state);
            });
            for cmd in out.platform_output.commands {
                if let eframe::egui::OutputCommand::OpenUrl(open) = cmd {
                    emb_urls.push(open.url);
                }
            }
        }
        assert!(
            emb_urls.iter().any(|u| u == &expected_emb_url),
            "clicking embedded changelog commit pill must emit OpenUrl {expected_emb_url}, got: {emb_urls:?}"
        );

        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX824_PNG_DIR") {
            let dir = PathBuf::from(dump_dir);
            std::fs::create_dir_all(&dir).expect("create fix824 dump dir");
            img_light
                .save(dir.join("fix824-update-card-light.png"))
                .expect("save fix824-update-card-light.png");
            img_dark
                .save(dir.join("fix824-update-card-dark.png"))
                .expect("save fix824-update-card-dark.png");
            img_modal
                .save(dir.join("fix824-changelog-modal-light.png"))
                .expect("save fix824-changelog-modal-light.png");
        }
    }

    #[test]
    fn fix825_hud_strip_auto_dock_obstacle_avoidance_and_hysteresis() {
        use crate::config::{HudDockSide, HudMode, ResolvedDockSide};
        use crate::overlay_builders::{
            HUD_STRIP_HEIGHT, HUD_STRIP_MAX_WIDTH, HUD_STRIP_MIN_WIDTH, HudPlacementInput,
            resolve_hud_strip_placement,
        };
        use ffprofile::PixelRect;

        let syn_mid = PixelRect::new(560.0, 220.0, 476.0, 379.0);

        // 1. Clean viewport with zero obstacles: aligns flush with Synthesis width, docks Top on tie
        let res_top = resolve_hud_strip_placement(&HudPlacementInput {
            mode: HudMode::DockSynthesis,
            dock_side: HudDockSide::Auto,
            free_anchor: [0.5, 0.14],
            viewport_size: (1600.0, 900.0),
            scale: 1.0,
            synthesis_rect: Some(syn_mid),
            obstacles: &[],
            last_resolved_side: None,
            is_idle_pill: false,
        });
        assert_eq!(res_top.resolved_side, ResolvedDockSide::Top);
        assert!((res_top.rect.width - 476.0).abs() < 0.5);
        assert!((res_top.rect.height - HUD_STRIP_HEIGHT).abs() < 0.5);
        assert!((res_top.rect.x - syn_mid.x).abs() < 0.5);
        assert!((res_top.rect.y - (syn_mid.y - 10.0 - HUD_STRIP_HEIGHT)).abs() < 0.5);

        // 2. Width clamping when Synthesis is wider than max (600px -> clamped to 520px & centered)
        let syn_wide = PixelRect::new(500.0, 220.0, 600.0, 420.0);
        let res_wide = resolve_hud_strip_placement(&HudPlacementInput {
            mode: HudMode::DockSynthesis,
            dock_side: HudDockSide::Auto,
            free_anchor: [0.5, 0.14],
            viewport_size: (1920.0, 1080.0),
            scale: 1.0,
            synthesis_rect: Some(syn_wide),
            obstacles: &[],
            last_resolved_side: None,
            is_idle_pill: false,
        });
        assert!((res_wide.rect.width - HUD_STRIP_MAX_WIDTH).abs() < 0.5);
        assert!(
            ((res_wide.rect.x + res_wide.rect.width * 0.5) - (syn_wide.x + syn_wide.width * 0.5))
                .abs()
                < 0.5,
            "clamped strip must remain horizontally centered on Synthesis"
        );

        // Narrow Synthesis (300px -> clamped up to 380px & centered)
        let syn_narrow = PixelRect::new(600.0, 220.0, 300.0, 260.0);
        let res_narrow = resolve_hud_strip_placement(&HudPlacementInput {
            mode: HudMode::DockSynthesis,
            dock_side: HudDockSide::Auto,
            free_anchor: [0.5, 0.14],
            viewport_size: (1600.0, 900.0),
            scale: 1.0,
            synthesis_rect: Some(syn_narrow),
            obstacles: &[],
            last_resolved_side: None,
            is_idle_pill: false,
        });
        assert!((res_narrow.rect.width - HUD_STRIP_MIN_WIDTH).abs() < 0.5);
        assert!(
            ((res_narrow.rect.x + res_narrow.rect.width * 0.5)
                - (syn_narrow.x + syn_narrow.width * 0.5))
                .abs()
                < 0.5
        );

        // 3. Top blocked by viewport top edge -> decisively flips to Bottom even if last_resolved == Top
        let syn_near_top = PixelRect::new(560.0, 28.0, 476.0, 379.0);
        let res_edge = resolve_hud_strip_placement(&HudPlacementInput {
            mode: HudMode::DockSynthesis,
            dock_side: HudDockSide::Auto,
            free_anchor: [0.5, 0.14],
            viewport_size: (1600.0, 900.0),
            scale: 1.0,
            synthesis_rect: Some(syn_near_top),
            obstacles: &[],
            last_resolved_side: Some(ResolvedDockSide::Top),
            is_idle_pill: false,
        });
        assert_eq!(res_edge.resolved_side, ResolvedDockSide::Bottom);
        assert!((res_edge.rect.y - (syn_near_top.y + syn_near_top.height + 10.0)).abs() < 0.5);

        // 4. Top blocked by a visible hotbar obstacle -> flips cleanly to Bottom
        let top_hotbar = PixelRect::new(520.0, 140.0, 540.0, 54.0);
        let res_obs = resolve_hud_strip_placement(&HudPlacementInput {
            mode: HudMode::DockSynthesis,
            dock_side: HudDockSide::Auto,
            free_anchor: [0.5, 0.14],
            viewport_size: (1600.0, 900.0),
            scale: 1.0,
            synthesis_rect: Some(syn_mid),
            obstacles: &[top_hotbar],
            last_resolved_side: Some(ResolvedDockSide::Top),
            is_idle_pill: false,
        });
        assert_eq!(res_obs.resolved_side, ResolvedDockSide::Bottom);
        assert_eq!(res_obs.overlap_area, 0.0);

        // 5. Hysteresis stability: tiny borderline graze (~200 px^2 < 450 px^2 margin) must NOT flip side!
        let tiny_top_graze = PixelRect::new(560.0, 128.0, 20.0, 14.0); // overlaps Top candidate by ~200px^2
        let res_hyst_hold = resolve_hud_strip_placement(&HudPlacementInput {
            mode: HudMode::DockSynthesis,
            dock_side: HudDockSide::Auto,
            free_anchor: [0.5, 0.14],
            viewport_size: (1600.0, 900.0),
            scale: 1.0,
            synthesis_rect: Some(syn_mid),
            obstacles: &[tiny_top_graze],
            last_resolved_side: Some(ResolvedDockSide::Top),
            is_idle_pill: false,
        });
        assert_eq!(
            res_hyst_hold.resolved_side,
            ResolvedDockSide::Top,
            "borderline graze below hysteresis margin must keep current dock side without jitter"
        );

        // Same stability when previously on Bottom with equal clear space (120px^2 top bias < 450px^2 margin)
        let res_hyst_bot = resolve_hud_strip_placement(&HudPlacementInput {
            mode: HudMode::DockSynthesis,
            dock_side: HudDockSide::Auto,
            free_anchor: [0.5, 0.14],
            viewport_size: (1600.0, 900.0),
            scale: 1.0,
            synthesis_rect: Some(syn_mid),
            obstacles: &[],
            last_resolved_side: Some(ResolvedDockSide::Bottom),
            is_idle_pill: false,
        });
        assert_eq!(
            res_hyst_bot.resolved_side,
            ResolvedDockSide::Bottom,
            "hysteresis must prevent gratuitous flipping back from Bottom when scores are within margin"
        );
    }

    #[test]
    fn fix825_hidden_mode_omits_craft_hud_preserves_hotbar_and_key_readings() {
        use crate::config::{HudMode, OverlayLayerFlags, OverlayPresetMode};
        use crate::overlay_builders::{
            LAYER_CRAFT_HUD, LAYER_HOTBAR_HIGHLIGHT, LAYER_KEY_READINGS,
        };

        let mut state = render_audit::build_fix821_overlay_comparison_state();
        state.config.overlay_preset = OverlayPresetMode::Clean;
        state.config.overlay_layers = OverlayLayerFlags::from_preset(OverlayPresetMode::Clean);
        state.update(Message::SetHudMode(HudMode::Hidden));

        let scene = state.build_live_overlay_scene();
        assert_eq!(
            scene.count_in_layer(LAYER_CRAFT_HUD),
            0,
            "Hidden mode must completely suppress LAYER_CRAFT_HUD"
        );
        assert!(
            scene.count_in_layer(LAYER_HOTBAR_HIGHLIGHT) > 0,
            "Hidden mode must preserve hotbar skill highlight"
        );
        assert!(
            scene.count_in_layer(LAYER_KEY_READINGS) > 0,
            "Hidden mode must preserve Item 821 LAYER_KEY_READINGS"
        );

        // Switching back to DockSynthesis immediately restores LAYER_CRAFT_HUD strip
        state.update(Message::SetHudMode(HudMode::DockSynthesis));
        let restored = state.build_live_overlay_scene();
        assert_eq!(restored.count_in_layer(LAYER_CRAFT_HUD), 1);
    }

    #[test]
    fn fix825_free_position_normalized_clamping_across_resolutions() {
        use crate::config::{HudDockSide, HudMode};
        use crate::overlay_builders::{
            HUD_VIEWPORT_MARGIN, HudPlacementInput, free_anchor_from_top_left,
            resolve_hud_strip_placement,
        };

        for (vw, vh, scale) in [
            (1280.0, 720.0, 1.0),
            (1920.0, 1080.0, 1.0),
            (2560.0, 1440.0, 1.0),
            (3840.0, 2160.0, 2.0),
        ] {
            let margin = HUD_VIEWPORT_MARGIN * scale;
            // Out-of-bounds anchors clamp strictly inside [margin, vp - margin]
            let tl = resolve_hud_strip_placement(&HudPlacementInput {
                mode: HudMode::FreePosition,
                dock_side: HudDockSide::Auto,
                free_anchor: [-0.5, -2.0],
                viewport_size: (vw, vh),
                scale,
                synthesis_rect: None,
                obstacles: &[],
                last_resolved_side: None,
                is_idle_pill: false,
            });
            assert!((tl.rect.x - margin).abs() < 0.5);
            assert!((tl.rect.y - margin).abs() < 0.5);

            let br = resolve_hud_strip_placement(&HudPlacementInput {
                mode: HudMode::FreePosition,
                dock_side: HudDockSide::Auto,
                free_anchor: [1.8, 3.0],
                viewport_size: (vw, vh),
                scale,
                synthesis_rect: None,
                obstacles: &[],
                last_resolved_side: None,
                is_idle_pill: false,
            });
            assert!((br.rect.x + br.rect.width - (vw - margin)).abs() < 0.5);
            assert!((br.rect.y + br.rect.height - (vh - margin)).abs() < 0.5);

            // Round-trip anchor -> top-left -> anchor stays invariant (zero resolution drift!)
            let anchor = [0.73, 0.28];
            let placed = resolve_hud_strip_placement(&HudPlacementInput {
                mode: HudMode::FreePosition,
                dock_side: HudDockSide::Auto,
                free_anchor: anchor,
                viewport_size: (vw, vh),
                scale,
                synthesis_rect: None,
                obstacles: &[],
                last_resolved_side: None,
                is_idle_pill: false,
            });
            let round_trip = free_anchor_from_top_left(
                placed.rect.x,
                placed.rect.y,
                placed.rect.width,
                placed.rect.height,
                (vw, vh),
                scale,
            );
            assert!((round_trip[0] - anchor[0]).abs() < 1e-4);
            assert!((round_trip[1] - anchor[1]).abs() < 1e-4);
        }
    }

    #[test]
    fn fix825_config_serde_backwards_compatibility_and_zero_redundant_hud_fields() {
        use crate::config::{AppConfig, HudDockSide, HudMode, default_hud_free_anchor};

        // 1. Legacy config JSON without `hud_mode`, `hud_dock_side`, or `hud_free_anchor` loads cleanly
        let legacy_json = r#"{
            "theme_mode": "dark",
            "overlay_enabled": true,
            "overlay_preset": "clean",
            "overlay_opacity": 0.85,
            "overlay_anchor": "top_right",
            "overlay_margin_x": 24.0,
            "overlay_margin_y": 24.0
        }"#;
        let parsed: AppConfig =
            serde_json::from_str(legacy_json).expect("legacy config JSON must deserialize cleanly");
        assert_eq!(parsed.hud_mode, HudMode::DockSynthesis);
        assert_eq!(parsed.hud_dock_side, HudDockSide::Auto);
        assert_eq!(parsed.hud_free_anchor, default_hud_free_anchor());
        assert!(parsed.overlay_enabled);

        // Round-trip serialization preserves explicit new HUD placement fields
        let mut custom = parsed;
        custom.hud_mode = HudMode::FreePosition;
        custom.hud_dock_side = HudDockSide::Bottom;
        custom.hud_free_anchor = [0.25, 0.80];
        let serialized = serde_json::to_string(&custom).expect("serialize AppConfig");
        let reloaded: AppConfig =
            serde_json::from_str(&serialized).expect("re-deserialize AppConfig");
        assert_eq!(reloaded.hud_mode, HudMode::FreePosition);
        assert_eq!(reloaded.hud_dock_side, HudDockSide::Bottom);
        assert_eq!(reloaded.hud_free_anchor, [0.25, 0.80]);

        // 2. Active HudStrip omits ALL redundant game-panel fields (no recipe name, progress/quality
        //    bars, durability, CP, buffs, status-normal, #2/#3, or capture latency)
        let mut state = render_audit::build_fix821_overlay_comparison_state();
        state.live.capture_ms = Some(17.4);
        state.live.active_buffs = vec!["内静 5".to_string(), "改革 3".to_string()];
        let scene = state.build_live_overlay_scene();
        let strip = scene
            .items
            .iter()
            .find_map(|i| match &i.primitive {
                overlay::OverlayPrimitive::HudStrip {
                    action_name,
                    keycap,
                    reason_tag,
                    metrics_line,
                    winrate_label,
                    width,
                    height,
                    sparkline,
                    ..
                } => Some((
                    action_name.as_str(),
                    keycap.as_deref(),
                    reason_tag.as_deref(),
                    metrics_line.as_str(),
                    winrate_label.as_deref(),
                    *width,
                    *height,
                    sparkline.is_some(),
                )),
                _ => None,
            })
            .expect("active scene must emit HudStrip");

        assert_eq!(strip.0, "坚信");
        assert_eq!(strip.1, Some("3"));
        assert!((380.0..=520.0).contains(&strip.5));
        assert!((74.0..=84.0).contains(&strip.6));
        assert!(strip.7, "active strip should carry right-half sparkline");
        assert_eq!(strip.4, Some("96%"));
        let all_text = format!(
            "{} {} {} {}",
            strip.0,
            strip.1.unwrap_or(""),
            strip.2.unwrap_or(""),
            strip.3
        );
        for forbidden in [
            "统一规格的强化纤维",
            "状态正常",
            "抓帧",
            "内静",
            "改革",
            "CP",
            "耐久",
            "#2",
            "#3",
        ] {
            assert!(
                !all_text.contains(forbidden),
                "HudStrip must not duplicate game-panel field '{forbidden}': {all_text}"
            );
        }
    }

    #[test]
    fn fix825_headless_qa_renders_three_pngs_and_settings_virtual_canvas() {
        let out_dir = std::env::var_os("ICEXIV_FIX825_QA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::temp_dir().join(format!("icexiv-fix825-qa-{}", std::process::id()))
            });
        let files = render_audit::render_fix825_qa_suite(&out_dir)
            .expect("headless render_fix825_qa_suite must succeed");
        assert_eq!(files.len(), 3);
        for p in &files {
            let meta = std::fs::metadata(p).expect("rendered PNG exists");
            assert!(
                meta.len() > 2_000,
                "rendered PNG must be non-trivial: {p:?}"
            );
        }
    }

    #[test]
    fn fix826_plan_a_layout_overhaul_geometry_and_profile_editor() {
        fn assert_no_pairwise_overlap(
            label: &str,
            texts: &[render_audit::CollectedText],
            max_x: f32,
            max_y: f32,
        ) {
            for t in texts {
                assert!(
                    t.rect.max.x <= max_x + 2.0,
                    "{label}: right-edge overflow on {:?} rect={:?} (max_x={max_x})",
                    t.text,
                    t.rect
                );
                assert!(
                    t.rect.max.y <= max_y + 2.0,
                    "{label}: bottom-edge overflow on {:?} rect={:?} (max_y={max_y})",
                    t.text,
                    t.rect
                );
                assert!(
                    !(t.rect.width() < 28.0 && t.rect.height() > 64.0),
                    "{label}: vertical text collapse on {:?} rect={:?}",
                    t.text,
                    t.rect
                );
            }
            for (i, a) in texts.iter().enumerate() {
                for b in &texts[(i + 1)..] {
                    // Shrink slightly by 1px so adjacent tight glyphs/labels with touching bounding boxes don't false-positive.
                    let ra = a.rect.shrink(1.0);
                    let rb = b.rect.shrink(1.0);
                    if ra.is_positive() && rb.is_positive() && ra.intersects(rb) {
                        panic!(
                            "{label}: text overlap between {:?} ({:?}) and {:?} ({:?})",
                            a.text, a.rect, b.text, b.rect
                        );
                    }
                }
            }
        }

        fn find_exact<'a>(
            texts: &'a [render_audit::CollectedText],
            needle: &str,
        ) -> &'a render_audit::CollectedText {
            texts.iter().find(|t| t.text == needle).unwrap_or_else(|| {
                panic!(
                    "expected text '{needle}' not found; saw {:?}",
                    texts.iter().map(|t| &t.text).collect::<Vec<_>>()
                )
            })
        }

        fn find_prefix<'a>(
            texts: &'a [render_audit::CollectedText],
            prefix: &str,
        ) -> &'a render_audit::CollectedText {
            texts
                .iter()
                .find(|t| t.text.starts_with(prefix))
                .unwrap_or_else(|| {
                    panic!(
                        "expected prefix '{prefix}' not found; saw {:?}",
                        texts.iter().map(|t| &t.text).collect::<Vec<_>>()
                    )
                })
        }

        // 1. Minimum native window size updated to 800x640
        let opts = build_native_options();
        assert_eq!(opts.viewport.min_inner_size, Some(egui::vec2(800.0, 640.0)));

        // 2. Active craft at BOTH wide (1180x780) and minimum window (800x640)
        // Item 828: Strategy bar stays cleanly on ONE single horizontal row at both widths!
        for (label, w, h) in [
            ("wide-1180x780", 1180u32, 780u32),
            ("min-800x640", 800u32, 640u32),
        ] {
            let mut state = AppState::audit_live_state(false, false);
            state.overlay_enabled = true;
            let p = state.palette();
            let (_, out) = render_audit::render_state_to_image(&mut state, w, h);
            let texts = render_audit::collect_text_shapes(&out);
            let bar_top = h as f32 - crate::ui::STATUS_BAR_HEIGHT;

            // Global zero overlap & bounds assertion across the entire screen
            assert_no_pairwise_overlap(label, &texts, w as f32, h as f32);

            // Clutter-free main surface: NO old inline 1.75x 肝武 toggle, NO verbose "步数权重 " prefix,
            // and NO duplicate top「当前实时」pill when active craft is merged into bottom Live Status Card!
            assert!(
                texts.iter().all(|t| !t.text.contains("步数权重")
                    && t.text != "1.75x 肝武"
                    && t.text != "专家技"
                    && t.text != "当前实时"),
                "{label}: main surface must not contain old inline toggles, verbose 步数权重 prefix, or duplicate top 当前实时 box"
            );

            // Specialist toggle sits cleanly on the Decision Recommendation header row,
            // and the permanent Cosmic duty-action limit control sits in the strategy section below it.
            let dec_title = find_exact(&texts, "决策推荐");
            let spec_toggle = find_exact(&texts, "专家技能");
            let cosmic_limit_lbl = find_exact(&texts, "宇宙技能限制");
            assert!(
                spec_toggle.rect.min.x > crate::ui::SIDEBAR_WIDTH
                    && (spec_toggle.rect.center().y - dec_title.rect.center().y).abs() <= 4.0
                    && spec_toggle.rect.max.x <= w as f32 - 8.0,
                "{label}: 专家技能 toggle must align on Decision header row: dec={:?} spec={:?}",
                dec_title.rect,
                spec_toggle.rect
            );
            assert!(
                cosmic_limit_lbl.rect.min.x > crate::ui::SIDEBAR_WIDTH
                    && cosmic_limit_lbl.rect.min.y > dec_title.rect.max.y,
                "{label}: permanent 宇宙技能限制 control must sit inside Decision strategy section below header: limit={:?} dec={:?}",
                cosmic_limit_lbl.rect,
                dec_title.rect
            );
            assert!(
                texts
                    .iter()
                    .all(|t| t.text != "宇宙技能每炉上限" && t.text != "本炉剩余"),
                "{label}: legacy Cosmic limit dropdown and 本炉剩余 controls must be removed"
            );
            assert!(
                texts
                    .iter()
                    .all(|t| !(t.text == "专家" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH + 1.0)),
                "{label}: bottom-left character profile must not render 专家 tag"
            );

            // Sidebar bottom merged live status card & character profile strictly inside sidebar & above status bar
            for needle in [
                "#14",
                "结实",
                "高难配方",
                "内静 7",
                "改革 3",
                "掌握 5",
                "裁衣匠 Lv.100",
                "1.75×",
                "修正",
            ] {
                let item = find_exact(&texts, needle);
                assert!(
                    item.rect.max.x <= crate::ui::SIDEBAR_WIDTH + 1.0 && item.rect.max.y <= bar_top,
                    "{label}: '{needle}' must be anchored inside sidebar bottom: {:?}",
                    item.rect
                );
            }
            let res_row = find_prefix(&texts, "耐 35/60 · CP 446/764");
            assert!(
                res_row.rect.max.x <= crate::ui::SIDEBAR_WIDTH + 1.0
                    && res_row.rect.max.y <= bar_top,
                "{label}: resource row must stay inside sidebar bottom: {:?}",
                res_row.rect
            );
            let stats_row = find_prefix(&texts, "作业 5634 · 加工 5629 · CP 764");
            assert!(
                stats_row.rect.max.x <= crate::ui::SIDEBAR_WIDTH + 1.0
                    && stats_row.rect.max.y <= bar_top,
                "{label}: profile stats must stay inside sidebar bottom: {:?}",
                stats_row.rect
            );

            // Topbar: all controls on one row, strictly left-to-right non-overlapping
            let t_pause = find_exact(&texts, "暂停监控");
            let t_overlay = find_exact(&texts, "悬浮浮层");
            let t_clean = find_exact(&texts, "简洁");
            let t_debug = find_exact(&texts, "调试");
            let t_status = find_exact(&texts, "制作中");
            let t_model_lbl = find_exact(&texts, "模型：");
            let t_model_val = find_prefix(&texts, "Craft RL");
            let topbar_items = [
                t_pause,
                t_overlay,
                t_clean,
                t_debug,
                t_status,
                t_model_lbl,
                t_model_val,
            ];
            for pair in topbar_items.windows(2) {
                assert!(
                    pair[0].rect.max.x + 2.0 <= pair[1].rect.min.x,
                    "{label}: topbar items overlapped: {:?} ({:?}) vs {:?} ({:?})",
                    pair[0].text,
                    pair[0].rect,
                    pair[1].text,
                    pair[1].rect
                );
                assert!(
                    (pair[0].rect.center().y - pair[1].rect.center().y).abs() <= 4.0,
                    "{label}: topbar items misaligned vertically: {:?} vs {:?}",
                    pair[0].rect,
                    pair[1].rect
                );
            }

            // Flexible single-row Strategy Bar assertions (zero overlap, generous track >= 90px at 800x640!)
            let s_lbl = find_exact(&texts, "策略");
            let s_auto = texts
                .iter()
                .find(|t| {
                    t.text == "自动" && (t.rect.center().y - s_lbl.rect.center().y).abs() <= 4.0
                })
                .expect("expected Strategy Bar 自动 toggle");
            let s_manual = find_exact(&texts, "手动");
            let s_stance = find_exact(&texts, "自动·均衡");
            let s_safe = find_exact(&texts, "求稳");
            let s_fast = find_exact(&texts, "省步");
            let expected_pct = format!("{:.2}%", state.current_lambda_pct_per_step());
            let s_pct = find_exact(&texts, &expected_pct);

            // Group 1 and Group 2 must sit on ONE single horizontal row with zero internal break
            for item in [s_auto, s_manual, s_stance, s_safe, s_fast, s_pct] {
                assert!(
                    (s_lbl.rect.center().y - item.rect.center().y).abs() <= 4.0,
                    "{label}: strategy bar must fit cleanly on a single row: {:?} vs {:?}",
                    s_lbl.rect,
                    item.rect
                );
            }
            // Strict left-to-right non-overlap across Group 1 -> Group 2 (with room for shield & bolt icons)
            assert!(
                s_stance.rect.max.x + 12.0 <= s_safe.rect.min.x,
                "{label}: strategy Group 1 overlapped Group 2: {:?} vs {:?}",
                s_stance.rect,
                s_safe.rect
            );
            assert!(
                s_fast.rect.max.x + 12.0 <= s_pct.rect.min.x,
                "{label}: strategy 省步/bolt overlapped readout: {:?} vs {:?}",
                s_fast.rect,
                s_pct.rect
            );
            assert!(
                s_pct.rect.max.x <= w as f32 - 8.0,
                "{label}: strategy readout clipped right edge: {:?} (w={w})",
                s_pct.rect
            );
            // Slider span between 求稳 and 省步 equals track_w + 2*(slider_gap=5 + thumb_pad=7.5) = track_w + 25px
            let slider_span = s_fast.rect.min.x - s_safe.rect.max.x;
            let approx_track_w = slider_span - (crate::theme::STRATEGY_SLIDER_PAD_X * 2.0 + 10.0);
            assert!(
                approx_track_w >= 90.0,
                "{label}: strategy slider track too cramped ({approx_track_w:.1}px < 90px; span={slider_span:.1}px)"
            );

            // Full-width Decision Card & Chart Card alignment (and compact Decision Card height!)
            let rects = render_audit::collect_rect_shapes(&out);
            let card_r = egui::CornerRadius::same(crate::theme::RADIUS_CARD);
            let min_full_w = (w as f32 - crate::ui::SIDEBAR_WIDTH) * 0.85;
            let mut full_cards: Vec<egui::Rect> = rects
                .into_iter()
                .filter(|r| {
                    r.fill == p.surface
                        && r.stroke_color == p.border
                        && r.corner_radius == card_r
                        && r.rect.min.x >= crate::ui::SIDEBAR_WIDTH
                        && r.rect.height() >= 150.0
                        && r.rect.width() >= min_full_w
                })
                .map(|r| r.rect)
                .collect();
            full_cards.sort_by(|a, b| a.min.y.total_cmp(&b.min.y));
            assert!(
                full_cards.len() >= 2,
                "{label}: expected 2 full-width right-pane cards (Decision + Chart), got {full_cards:?}"
            );
            assert!(
                full_cards[0].height() <= 245.0,
                "{label}: Decision card (with permanent Cosmic limit row) should stay sleek & compact (<=245px), got {:.1}px",
                full_cards[0].height()
            );
            assert!(
                (full_cards[0].min.x - full_cards[1].min.x).abs() <= 0.5
                    && (full_cards[0].max.x - full_cards[1].max.x).abs() <= 0.5,
                "{label}: Decision and Chart cards must align horizontally: {:?}",
                full_cards
            );
            assert!(
                full_cards[0].max.y + 4.0 <= full_cards[1].min.y,
                "{label}: Decision card overlapped Chart card: {:?}",
                full_cards
            );

            // Chart title must not collide with any legend chip
            let chart_title = find_exact(&texts, "进展 · 品质 · 胜率走势");
            for leg in ["进展", "品质", "胜率", "耐久%", "CP%"] {
                let chip = texts
                    .iter()
                    .find(|t| t.text == leg && t.rect.min.x >= crate::ui::SIDEBAR_WIDTH)
                    .unwrap_or_else(|| panic!("{label}: missing chart legend '{leg}'"));
                assert!(
                    !chart_title.rect.intersects(chip.rect),
                    "{label}: chart title {:?} collided with legend '{leg}' {:?}",
                    chart_title.rect,
                    chip.rect
                );
            }
        }

        // 3. Collapsed clickable active-craft status pill at bottom-left on Replay & Settings pages
        for (label, page_setup) in [("replay", false), ("settings", true)] {
            let mut s = AppState::audit_live_state(false, false);
            if page_setup {
                s.update(Message::Navigate(NavPage::Settings));
            } else {
                let first_id = s.history_recent[0].id.clone();
                s.update(Message::SelectReplaySession(first_id));
            }
            let (_, out) = render_audit::render_state_to_image(&mut s, 1000, 720);
            let texts = render_audit::collect_text_shapes(&out);
            let recent_lbl = texts
                .iter()
                .find(|t| t.text == "最近记录" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
                .expect("最近记录 header");
            let active_pill = texts
                .iter()
                .find(|t| {
                    t.text.starts_with("制作中 · ") && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                })
                .unwrap_or_else(|| {
                    panic!(
                        "{label}: active craft must collapse into a single status pill in sidebar"
                    )
                });
            assert!(
                active_pill.rect.min.y > recent_lbl.rect.max.y + 40.0,
                "{label}: collapsed active craft pill must sit at the bottom of the sidebar below history"
            );
            assert!(
                texts.iter().all(|t| {
                    !(t.text.starts_with("耐 35/60") && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
                }),
                "{label}: full live progress/resource rows must collapse on Replay/Settings"
            );
        }

        // 4. Profile Editor Modal (1000x720 Dark theme) + Job switch + Cancel rollback
        let mut edit_dark = AppState::audit_live_override_state(true);
        let (_, out_modal) = render_audit::render_state_to_image(&mut edit_dark, 1000, 720);
        let modal_texts = render_audit::collect_text_shapes(&out_modal);
        for req in [
            "角色属性与职业设置",
            "生产职业",
            "等级",
            "制作力 (CP)",
            "作业精度",
            "加工精度",
            "高品质倍率",
            "1.75×",
            "1.50×",
            "恢复自动",
            "取消",
            "保存",
        ] {
            assert!(
                modal_texts.iter().any(|t| t.text == req),
                "profile editor modal missing '{req}'"
            );
        }
        assert!(
            modal_texts.iter().all(|t| t.text != "专家技"),
            "profile editor modal must not contain specialist toggle"
        );
        // Switching job inside modal keeps modal open & updates job inputs cleanly
        edit_dark.update(Message::SelectJob(DoHJob::Bsm));
        assert!(
            edit_dark.stats_editing,
            "switching job inside profile editor modal must keep modal open"
        );
        assert_eq!(edit_dark.config.selected_job, DoHJob::Bsm);
        edit_dark.update(Message::CancelManualStatsEdit);
        assert!(!edit_dark.stats_editing);

        // Zero layout shift when toggling 专家技能 ON <-> OFF in Decision Recommendation header,
        // and cancelling profile edit modal never touches specialist state.
        let mut toggle_shift_state = AppState::audit_live_state(false, false);
        toggle_shift_state
            .config
            .active_profile_mut()
            .set_specialist(true);
        let (_, out_on) = render_audit::render_state_to_image(&mut toggle_shift_state, 1180, 780);
        let texts_on = render_audit::collect_text_shapes(&out_on);
        let spec_on = find_exact(&texts_on, "专家技能").rect;
        let dec_on = find_exact(&texts_on, "决策推荐").rect;

        toggle_shift_state.update(Message::ToggleSpecialist(false));
        let (_, out_off) = render_audit::render_state_to_image(&mut toggle_shift_state, 1180, 780);
        let texts_off = render_audit::collect_text_shapes(&out_off);
        let spec_off = find_exact(&texts_off, "专家技能").rect;
        let dec_off = find_exact(&texts_off, "决策推荐").rect;
        assert!(
            (spec_on.min.x - spec_off.min.x).abs() <= 0.1
                && (spec_on.min.y - spec_off.min.y).abs() <= 0.1
                && (dec_on.min.y - dec_off.min.y).abs() <= 0.1,
            "toggling specialist must cause 0px layout shift: on={spec_on:?} off={spec_off:?}"
        );

        // Cancel reverts newly created override when user opened 修正 and clicked 取消,
        // while preserving specialist state untouched.
        let mut cancel_test = AppState::audit_live_state(false, false);
        assert!(!cancel_test.is_manual_stats_override());
        assert!(cancel_test.active_profile().is_specialist());
        cancel_test.update(Message::EnterManualStatsOverride);
        assert!(cancel_test.is_manual_stats_override());
        cancel_test.update(Message::UpdateStatCraftsmanship("5999".to_string()));
        cancel_test.update(Message::CancelManualStatsEdit);
        assert!(!cancel_test.stats_editing);
        assert!(
            !cancel_test.is_manual_stats_override(),
            "cancelling profile edit must restore prior non-overridden state"
        );
        assert!(
            cancel_test.active_profile().is_specialist(),
            "cancelling profile edit must not alter specialist state"
        );

        // 5. Optional QA PNG dump when ICEXIV_DUMP_FIX826_PNG_DIR / ICEXIV_DUMP_FIX828_PNG_DIR is set
        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX826_PNG_DIR") {
            let written = render_audit::render_fix826_plan_a_qa_pngs(&PathBuf::from(dump_dir))
                .expect("render fix826 Plan A QA PNGs");
            assert_eq!(written.len(), 3);
        }
        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX828_PNG_DIR") {
            let written = render_audit::render_fix828_strategy_qa_pngs(&PathBuf::from(dump_dir))
                .expect("render fix828 strategy slider QA PNGs");
            assert_eq!(written.len(), 3);
        }
    }

    #[test]
    fn fix829_unified_sidebar_live_card_and_clean_idle_decision_card() {
        fn assert_no_overlap(label: &str, texts: &[render_audit::CollectedText], w: u32, h: u32) {
            for t in texts {
                assert!(
                    t.rect.max.x <= w as f32 + 2.0 && t.rect.max.y <= h as f32 + 2.0,
                    "{label}: out-of-bounds text {:?} rect={:?} ({w}x{h})",
                    t.text,
                    t.rect
                );
            }
            for (i, a) in texts.iter().enumerate() {
                for b in &texts[(i + 1)..] {
                    let ra = a.rect.shrink(1.0);
                    let rb = b.rect.shrink(1.0);
                    if ra.is_positive() && rb.is_positive() && ra.intersects(rb) {
                        panic!(
                            "{label}: text overlap between {:?} ({:?}) and {:?} ({:?})",
                            a.text, a.rect, b.text, b.rect
                        );
                    }
                }
            }
        }

        // 1. Idle light mode (both 960x720 and 800x640):
        //    - Exactly ONE "当前实时" in sidebar, anchored at bottom-left BELOW "最近记录" & history list, ABOVE profile
        //    - Highlighted with ded2a1d selected blue accent tint on Live page
        //    - Ultra-compact idle body shows "待机" + single subtitle "等待进入制作 · 快捷栏 34"
        //    - Right Decision card has ZERO empty "#2", "#3", or "—" placeholder rows
        for (label, w, h) in [
            ("idle-960x720", 960u32, 720u32),
            ("idle-800x640", 800u32, 640u32),
        ] {
            let mut idle = render_audit::build_fix829_idle_light_state();
            let p = idle.palette();
            let active_card_fill = p
                .accent_soft
                .gamma_multiply(if p.dark { 0.45 } else { 0.55 });
            let (_, out) = render_audit::render_state_to_image(&mut idle, w, h);
            let texts = render_audit::collect_text_shapes(&out);
            let rects = render_audit::collect_rect_shapes(&out);
            assert_no_overlap(label, &texts, w, h);

            let live_titles: Vec<_> = texts
                .iter()
                .filter(|t| t.text == "当前实时" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
                .collect();
            assert_eq!(
                live_titles.len(),
                1,
                "{label}: expected exactly ONE unified 当前实时 card in sidebar, got {live_titles:?}"
            );
            let recent_hdr = texts
                .iter()
                .find(|t| t.text == "最近记录" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
                .expect("最近记录");
            let profile_hdr = texts
                .iter()
                .find(|t| t.text == "裁衣匠 Lv.100" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
                .expect("裁衣匠 Lv.100");
            assert!(
                recent_hdr.rect.min.y < 90.0,
                "{label}: 最近记录 should start immediately below top brand header, got y={}",
                recent_hdr.rect.min.y
            );
            assert!(
                live_titles[0].rect.min.y > recent_hdr.rect.max.y + 80.0
                    && live_titles[0].rect.max.y < profile_hdr.rect.min.y,
                "{label}: 当前实时 ({:?}) must sit below history and above profile ({:?})",
                live_titles[0].rect,
                profile_hdr.rect
            );

            // Ultra-compact idle card internals + selected blue tint
            assert!(
                texts.iter().any(|t| {
                    t.text == "待机"
                        && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                        && (t.rect.center().y - live_titles[0].rect.center().y).abs() <= 6.0
                }),
                "{label}: idle unified card must show right-aligned 待机 tag"
            );
            assert!(
                texts.iter().any(|t| {
                    t.text == "等待进入制作 · 快捷栏 34" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                }),
                "{label}: idle unified card must show ultra-compact subtitle 等待进入制作 · 快捷栏 34"
            );
            assert!(
                rects.iter().any(|r| {
                    r.fill == active_card_fill
                        && r.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                        && r.rect.contains(live_titles[0].rect.center())
                }),
                "{label}: unified bottom-left live card must render with selected blue tint on Live page"
            );

            // Clean idle Decision card: ZERO "#2", "#3", or "—" placeholder rows
            assert!(
                texts
                    .iter()
                    .any(|t| t.text == "等待进入制作界面…"
                        && t.rect.min.x >= crate::ui::SIDEBAR_WIDTH),
                "{label}: idle Decision card must show 等待进入制作界面…"
            );
            assert!(
                texts.iter().all(|t| {
                    !(t.rect.min.x >= crate::ui::SIDEBAR_WIDTH
                        && (t.text == "#2" || t.text == "#3" || t.text == "—"))
                }),
                "{label}: idle Decision card must NOT render empty #2/#3/— placeholder rows"
            );
        }

        // 2. Active craft light mode (1180x780):
        //    - NO duplicate top "当前实时" entry; ultra-compact bottom-left live card starts with
        //      single header line (dot + icon + recipe name + #14 + condition badge) below "最近记录"
        //      and above profile, with selected blue highlight
        //    - Right Decision card stays sleek (<=215px) and DOES show "#2" and "#3" candidate rows
        let mut active = AppState::audit_live_state(false, false);
        active.overlay_enabled = true;
        let p_active = active.palette();
        let active_card_fill =
            p_active
                .accent_soft
                .gamma_multiply(if p_active.dark { 0.45 } else { 0.55 });
        let (_, out_active) = render_audit::render_state_to_image(&mut active, 1180, 780);
        let active_texts = render_audit::collect_text_shapes(&out_active);
        let active_rects = render_audit::collect_rect_shapes(&out_active);
        assert_no_overlap("active-1180x780", &active_texts, 1180, 780);

        assert!(
            active_texts
                .iter()
                .all(|t| !(t.text == "当前实时" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)),
            "active craft sidebar must replace top 当前实时 with the ultra-compact bottom live card header"
        );
        let active_recent = active_texts
            .iter()
            .find(|t| t.text == "最近记录" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
            .expect("最近记录");
        let active_step = active_texts
            .iter()
            .find(|t| t.text == "#14" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
            .expect("#14 in bottom-left live card");
        let active_cond = active_texts
            .iter()
            .find(|t| t.text == "结实" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
            .expect("结实 in bottom-left live card");
        let active_profile = active_texts
            .iter()
            .find(|t| t.text == "裁衣匠 Lv.100" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
            .expect("裁衣匠 Lv.100");
        assert!(
            active_step.rect.min.y > active_recent.rect.max.y + 80.0
                && active_step.rect.max.y < active_profile.rect.min.y,
            "active craft live card must sit below history and above profile"
        );
        assert!(
            (active_step.rect.center().y - active_cond.rect.center().y).abs() <= 4.0,
            "active craft #step and condition badge must share single compact header row"
        );
        assert!(
            active_rects.iter().any(|r| {
                r.fill == active_card_fill
                    && r.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                    && r.rect.contains(active_step.rect.center())
            }),
            "active craft bottom-left live card must render with selected blue tint"
        );
        assert!(
            active_texts
                .iter()
                .any(|t| t.text == "#2" && t.rect.min.x >= crate::ui::SIDEBAR_WIDTH)
                && active_texts
                    .iter()
                    .any(|t| t.text == "#3" && t.rect.min.x >= crate::ui::SIDEBAR_WIDTH),
            "active craft Decision card must still render #2 and #3 candidate rows"
        );

        // 3. Clicking the bottom-left collapsed live pill from Replay & Settings switches back to Live
        for (label, is_crafting, go_settings) in [
            ("idle-from-replay", false, false),
            ("idle-from-settings", false, true),
            ("active-from-replay", true, false),
            ("active-from-settings", true, true),
        ] {
            let mut s = if is_crafting {
                AppState::audit_live_state(false, false)
            } else {
                render_audit::build_fix829_idle_light_state()
            };
            if go_settings {
                s.update(Message::Navigate(NavPage::Settings));
                assert_eq!(s.page, NavPage::Settings);
            } else {
                let first_id = s.history_recent[0].id.clone();
                s.update(Message::SelectReplaySession(first_id));
                assert_eq!(s.chart_mode, crate::chart::ChartSourceMode::Replay);
            }

            let p = s.palette();
            let (_, before_out) = render_audit::render_state_to_image(&mut s, 960, 720);
            let before_texts = render_audit::collect_text_shapes(&before_out);
            let before_rects = render_audit::collect_rect_shapes(&before_out);
            let pill_prefix = if is_crafting {
                "制作中 · "
            } else {
                "当前实时 · 待机"
            };
            let live_pill = before_texts
                .iter()
                .find(|t| t.text.starts_with(pill_prefix) && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
                .unwrap_or_else(|| {
                    panic!("{label}: missing bottom-left collapsed live pill starting with '{pill_prefix}'")
                });
            if !is_crafting {
                // Neutral (non-active) styling while idle on Replay/Settings
                assert!(
                    before_rects.iter().any(|r| {
                        r.fill == p.surface_alt
                            && r.rect.max.x <= crate::ui::SIDEBAR_WIDTH
                            && r.rect.contains(live_pill.rect.center())
                    }),
                    "{label}: idle bottom-left live pill must use neutral styling on Replay/Settings"
                );
            }

            // Synthetic click directly on the bottom-left collapsed live pill switches back to Live!
            let click_pos = live_pill.rect.center();
            let _ = render_audit::render_state_with_click_to_image(&mut s, 960, 720, click_pos);
            assert_eq!(
                s.page,
                NavPage::Live,
                "{label}: clicking bottom-left live pill must return to NavPage::Live"
            );
            assert_eq!(
                s.chart_mode,
                crate::chart::ChartSourceMode::Live,
                "{label}: clicking bottom-left live pill must return to ChartSourceMode::Live"
            );
        }

        // 4. Optional QA PNG dumps when ICEXIV_DUMP_FIX829_PNG_DIR / ICEXIV_DUMP_FIX830_PNG_DIR is set
        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX829_PNG_DIR") {
            let written =
                render_audit::render_fix829_unified_sidebar_qa_pngs(&PathBuf::from(dump_dir))
                    .expect("render fix829 unified sidebar QA PNGs");
            assert_eq!(written.len(), 2);
        }
        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX830_PNG_DIR") {
            let written =
                render_audit::render_fix830_merged_ded2a1d_qa_pngs(&PathBuf::from(dump_dir))
                    .expect("render fix830 merged ded2a1d QA PNGs");
            assert_eq!(written.len(), 3);
        }
    }

    #[test]
    fn strategy_bar_flexible_layout_planner_single_row_and_wrap_threshold() {
        let g1 = 198.0_f32;
        let g2_fixed = 143.0_f32;

        // 800x640 minimum window (~512px inner card width): stays on ONE row with generous track (~157px)
        let min_win = crate::ui::live::plan_strategy_bar_layout(512.0, g1, g2_fixed);
        assert!(min_win.single_row, "800x640 must fit on a single row");
        assert!(
            min_win.track_w >= 140.0 && min_win.track_w <= 170.0,
            "800x640 track width should smoothly fill right gap (~140..170px), got {:.1}",
            min_win.track_w
        );

        // 1180x780 wide window (~892px inner card width): stays inline and caps cleanly at 240px
        let wide_win = crate::ui::live::plan_strategy_bar_layout(892.0, g1, g2_fixed);
        assert!(wide_win.single_row, "1180x780 must fit on a single row");
        assert!(
            (wide_win.track_w - crate::ui::live::STRATEGY_MAX_TRACK_W).abs() < 1e-4,
            "wide window track width should cap at 240px, got {:.1}",
            wide_win.track_w
        );

        // Tight width right at 72px threshold still stays on one row
        let threshold_in = g1 + 12.0 + g2_fixed + 2.0 + 72.0;
        let at_thresh = crate::ui::live::plan_strategy_bar_layout(threshold_in, g1, g2_fixed);
        assert!(at_thresh.single_row);
        assert!((at_thresh.track_w - 72.0).abs() < 1e-4);

        // Narrower than 72px remaining track cleanly wraps Group 2 onto Row 2
        let wrapped = crate::ui::live::plan_strategy_bar_layout(threshold_in - 1.0, g1, g2_fixed);
        assert!(
            !wrapped.single_row,
            "remaining track < 72px must wrap Group 2 onto Row 2"
        );
        assert!(wrapped.track_w >= 72.0 && wrapped.track_w <= 240.0);
    }

    #[test]
    fn sidebar_resizable_panel_zero_self_widening_across_12_frames_and_drag() {
        use telemetry::{HistoryOutcome, HistorySessionSummary, TraceCompleteness};

        const LONG_RECIPE_NAME: &str = "强化菜刀用的握柄材料 等 3 个同参配方";
        let sidebar_id = egui::Id::new("icexiv_sidebar");

        fn populate_long_history(state: &mut AppState) {
            state.history_recent.clear();
            for i in 0..16u32 {
                let outcome = match i % 3 {
                    0 => HistoryOutcome::Completed,
                    1 => HistoryOutcome::Broken,
                    _ => HistoryOutcome::Completed,
                };
                let completeness = if i % 4 == 0 {
                    TraceCompleteness {
                        started_mid_craft: true,
                        first_step: Some(5),
                        ..TraceCompleteness::default()
                    }
                } else {
                    TraceCompleteness::default()
                };
                state.history_recent.push(HistorySessionSummary {
                    id: format!("long-hist-{i:02}"),
                    started_at: 1_766_900_000 - i64::from(i) * 300,
                    ended_at: Some(1_766_900_090 - i64::from(i) * 300),
                    recipe_id: Some(36_000 + i),
                    recipe_name: LONG_RECIPE_NAME.to_string(),
                    is_expert: i % 2 == 0,
                    is_collectable: i % 2 == 1,
                    job_id: 14,
                    outcome,
                    final_progress: 6600,
                    max_progress: 6600,
                    final_quality: if outcome == HistoryOutcome::Completed {
                        12_500
                    } else {
                        4_200
                    },
                    max_quality: 12_500,
                    target_quality: Some(12_500),
                    max_durability: 60,
                    total_steps: 24 + (i % 9) as u16,
                    uploaded_at: None,
                    completeness,
                });
            }
            state.history_stats.total_sessions = 48;
        }

        fn run_frame(
            ctx: &egui::Context,
            state: &mut AppState,
            width: u32,
            height: u32,
            time: f64,
            pixels_per_point: f32,
            events: Vec<egui::Event>,
        ) -> f32 {
            ctx.set_pixels_per_point(pixels_per_point);
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width as f32, height as f32),
                )),
                time: Some(time),
                events,
                ..Default::default()
            };
            let _ = ctx.run(raw, |ctx| {
                crate::ui::show(ctx, state);
            });
            egui::containers::panel::PanelState::load(ctx, egui::Id::new("icexiv_sidebar"))
                .expect("icexiv_sidebar PanelState must exist after frame")
                .rect
                .width()
        }

        fn drag_sidebar_divider(
            ctx: &egui::Context,
            state: &mut AppState,
            from_x: f32,
            to_x: f32,
            t: &mut f64,
            ppp: f32,
        ) -> f32 {
            let y = 320.0_f32;
            // Hover on the divider edge first
            *t += 0.016;
            let _ = run_frame(
                ctx,
                state,
                1180,
                780,
                *t,
                ppp,
                vec![egui::Event::PointerMoved(egui::pos2(from_x, y))],
            );
            // Press primary button on divider
            *t += 0.016;
            let _ = run_frame(
                ctx,
                state,
                1180,
                780,
                *t,
                ppp,
                vec![
                    egui::Event::PointerMoved(egui::pos2(from_x, y)),
                    egui::Event::PointerButton {
                        pos: egui::pos2(from_x, y),
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
            );
            // Drag smoothly in two steps to target_x
            let mid_x = (from_x + to_x) * 0.5;
            for x in [mid_x, to_x, to_x] {
                *t += 0.016;
                let _ = run_frame(
                    ctx,
                    state,
                    1180,
                    780,
                    *t,
                    ppp,
                    vec![egui::Event::PointerMoved(egui::pos2(x, y))],
                );
            }
            // Release primary button
            *t += 0.016;
            run_frame(
                ctx,
                state,
                1180,
                780,
                *t,
                ppp,
                vec![
                    egui::Event::PointerMoved(egui::pos2(to_x, y)),
                    egui::Event::PointerButton {
                        pos: egui::pos2(to_x, y),
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
            )
        }

        // Sweep pointer across sidebar (header, filter, overflowing history + scrollbar, bottom live card, profile) and main pane.
        let pointer_sweep = [
            egui::pos2(80.0, 22.0),
            egui::pos2(120.0, 120.0),
            egui::pos2(195.0, 220.0),
            egui::pos2(110.0, 310.0),
            egui::pos2(420.0, 240.0),
            egui::pos2(140.0, 560.0),
            egui::pos2(120.0, 680.0),
            egui::pos2(600.0, 400.0),
            egui::pos2(180.0, 480.0),
            egui::pos2(90.0, 620.0),
            egui::pos2(360.0, 150.0),
            egui::pos2(115.0, 720.0),
        ];

        // Test Idle, Active Craft, Identifying Craft, and Replay modes (including longest 4-char
        // job 炼金术士 + 1.75x + 专家 + long recipe name), at 1.0x, 1.25x, and 1.5x DPI!
        for (label, mode, ppp) in [
            ("idle-1.0x", "idle", 1.0_f32),
            ("active-craft-1.0x", "active", 1.0_f32),
            ("active-craft-1.25x", "active", 1.25_f32),
            ("active-craft-1.5x", "active", 1.5_f32),
            ("identifying-1.0x", "identifying", 1.0_f32),
            ("replay-1.0x", "replay", 1.0_f32),
        ] {
            let mut state = match mode {
                "active" | "identifying" | "replay" => {
                    let mut s = AppState::audit_live_state(false, false);
                    s.live.recipe_name = LONG_RECIPE_NAME.to_string();
                    s.live.cosmic_steady_hand_charges = 2;
                    s.live.material_miracle_charges = 1;
                    // Longest 4-char job name ("炼金术士") with both 1.75x & 专家 tags
                    s.config.selected_job = DoHJob::Alc;
                    let prof = s.config.active_profile_mut();
                    prof.level = 100;
                    prof.splendorous_good_bonus = true;
                    prof.set_specialist(true);
                    if mode == "identifying" {
                        s.live.recipe_identified = false;
                    }
                    s
                }
                _ => render_audit::build_fix829_idle_light_state(),
            };
            populate_long_history(&mut state);
            if mode == "replay" {
                let first_id = state.history_recent[0].id.clone();
                state.update(Message::SelectReplaySession(first_id));
            }

            let ctx = egui::Context::default();
            theme::setup_fonts(&ctx);
            apply_theme(&ctx, state.config.theme_mode);

            let mut t = 0.0_f64;
            let mut widths = Vec::with_capacity(12);
            for (idx, pos) in pointer_sweep.iter().enumerate() {
                t += 0.016;
                let w = run_frame(
                    &ctx,
                    &mut state,
                    1180,
                    780,
                    t,
                    ppp,
                    vec![egui::Event::PointerMoved(*pos)],
                );
                widths.push(w);
                assert!(
                    w <= crate::ui::SIDEBAR_WIDTH + 0.5,
                    "{label}: frame {} widened beyond default {:.1}px: w={:.2}px (widths={widths:?})",
                    idx + 1,
                    crate::ui::SIDEBAR_WIDTH,
                    w
                );
            }
            println!("[sidebar-stability] {label} default frames 1..12 = {widths:?}");
            assert!(
                (widths[11] - widths[1]).abs() <= 0.1,
                "{label}: sidebar width drifted between frame 2 ({:.2}) and frame 12 ({:.2}): {widths:?}",
                widths[1],
                widths[11]
            );
            assert!(
                (widths[11] - crate::ui::SIDEBAR_WIDTH).abs() <= 0.5,
                "{label}: sidebar should remain at default {:.1}px, got {:.2}px ({widths:?})",
                crate::ui::SIDEBAR_WIDTH,
                widths[11]
            );

            // Drag divider wider to 276px and verify it stays strictly pinned across 12 pointer-movement frames
            let after_wide_drag =
                drag_sidebar_divider(&ctx, &mut state, widths[11], 276.0, &mut t, ppp);
            assert!(
                (after_wide_drag - 276.0).abs() <= 1.0,
                "{label}: dragging divider to 276px failed, got {after_wide_drag:.2}px"
            );
            let mut wide_widths = Vec::with_capacity(12);
            for pos in &pointer_sweep {
                t += 0.016;
                wide_widths.push(run_frame(
                    &ctx,
                    &mut state,
                    1180,
                    780,
                    t,
                    ppp,
                    vec![egui::Event::PointerMoved(*pos)],
                ));
            }
            println!("[sidebar-stability] {label} dragged-276 frames 1..12 = {wide_widths:?}");
            assert!(
                (wide_widths[11] - wide_widths[0]).abs() <= 0.1,
                "{label}: dragged width 276px crept across 12 frames: {wide_widths:?}"
            );

            // Drag divider down to minimum width (SIDEBAR_MIN_WIDTH = 204px) and verify zero bounce-back or widening!
            let after_min_drag = drag_sidebar_divider(
                &ctx,
                &mut state,
                wide_widths[11],
                crate::ui::SIDEBAR_MIN_WIDTH,
                &mut t,
                ppp,
            );
            assert!(
                (after_min_drag - crate::ui::SIDEBAR_MIN_WIDTH).abs() <= 1.0,
                "{label}: dragging divider to min {:.1}px failed, got {after_min_drag:.2}px",
                crate::ui::SIDEBAR_MIN_WIDTH
            );
            let mut min_widths = Vec::with_capacity(12);
            for pos in &pointer_sweep {
                t += 0.016;
                min_widths.push(run_frame(
                    &ctx,
                    &mut state,
                    1180,
                    780,
                    t,
                    ppp,
                    vec![egui::Event::PointerMoved(*pos)],
                ));
            }
            println!("[sidebar-stability] {label} min-204 frames 1..12 = {min_widths:?}");
            assert!(
                (min_widths[11] - min_widths[0]).abs() <= 0.1,
                "{label}: min-width {:.1}px crept across 12 frames: {min_widths:?}",
                crate::ui::SIDEBAR_MIN_WIDTH
            );
            assert!(
                (min_widths[11] - crate::ui::SIDEBAR_MIN_WIDTH).abs() <= 1.0,
                "{label}: sidebar refused to stay pinned at min width {:.1}px, got {min_widths:?}",
                crate::ui::SIDEBAR_MIN_WIDTH
            );

            // Also verify 210px custom width stays pinned across 12 frames
            let after_210_drag =
                drag_sidebar_divider(&ctx, &mut state, min_widths[11], 210.0, &mut t, ppp);
            assert!(
                (after_210_drag - 210.0).abs() <= 1.0,
                "{label}: dragging divider to 210px failed, got {after_210_drag:.2}px"
            );
            let mut w210 = Vec::with_capacity(12);
            for pos in &pointer_sweep {
                t += 0.016;
                w210.push(run_frame(
                    &ctx,
                    &mut state,
                    1180,
                    780,
                    t,
                    ppp,
                    vec![egui::Event::PointerMoved(*pos)],
                ));
            }
            println!("[sidebar-stability] {label} custom-210 frames 1..12 = {w210:?}");
            assert!(
                (w210[11] - w210[0]).abs() <= 0.1,
                "{label}: custom 210px width crept across 12 frames: {w210:?}"
            );
            let _ = sidebar_id;
        }
    }

    #[test]
    fn gcd_transition_zero_vertical_layout_shift_and_sidebar_logo_alignment() {
        let find_layout_rects =
            |out: &eframe::egui::FullOutput, p: crate::theme::Palette, width: u32| {
                let rects = render_audit::collect_rect_shapes(out);
                let card_radius = eframe::egui::CornerRadius::same(crate::theme::RADIUS_CARD);
                let ctrl_radius = eframe::egui::CornerRadius::same(crate::theme::RADIUS_CONTROL);
                let main_left = crate::ui::SIDEBAR_WIDTH;
                let min_full_w = (width as f32 - main_left) * 0.85;

                let mut main_cards: Vec<eframe::egui::Rect> = rects
                    .iter()
                    .filter(|r| {
                        r.fill == p.surface
                            && r.stroke_color == p.border
                            && r.corner_radius == card_radius
                            && r.rect.min.x >= main_left
                            && r.rect.width() >= min_full_w
                    })
                    .map(|r| r.rect)
                    .collect();
                main_cards.sort_by(|a, b| a.min.y.total_cmp(&b.min.y));
                assert!(
                    main_cards.len() >= 3,
                    "expected topbar + decision + chart cards at {width}px, found {main_cards:?}"
                );
                let topbar = main_cards[0];
                let decision = main_cards[1];
                let chart = main_cards[2];

                let live_fill = p
                    .accent_soft
                    .gamma_multiply(if p.dark { 0.45 } else { 0.55 });
                let sidebar_live_card = rects
                    .iter()
                    .find(|r| {
                        r.fill == live_fill
                            && r.corner_radius == ctrl_radius
                            && r.rect.max.x <= main_left + 1.0
                            && r.rect.height() >= 80.0
                    })
                    .map(|r| r.rect)
                    .expect("left sidebar active live card rect must be painted");

                (topbar, decision, chart, sidebar_live_card)
            };

        for (w, h) in [(1180u32, 780u32), (800u32, 640u32)] {
            // 1. Active Normal state
            let mut state_normal = AppState::audit_live_state(false, false);
            state_normal.live.is_settling = false;
            state_normal.live.settling_detail = None;
            state_normal.live.in_deterministic_kill_zone = false;
            let p = state_normal.palette();
            let (img_normal, out_normal) =
                render_audit::render_state_to_image(&mut state_normal, w, h);
            let (top_normal, dec_normal, chart_normal, side_normal) =
                find_layout_rects(&out_normal, p, w);

            // 2. Active GCD Transition state (`is_casting_transition = true` -> `is_settling = true`)
            let mut state_gcd = AppState::audit_live_state(false, false);
            state_gcd.live.is_settling = true;
            state_gcd.live.settling_detail = Some("GCD 变暗 8/8".to_string());
            let (_, out_gcd) = render_audit::render_state_to_image(&mut state_gcd, w, h);
            let (top_gcd, dec_gcd, chart_gcd, side_gcd) = find_layout_rects(&out_gcd, p, w);

            // 3. Active Settled state (next step settled, deterministic kill-zone toggled ON,
            //    different skill name, long reason tag, different expected remaining steps)
            let mut state_settled = AppState::audit_live_state(false, false);
            state_settled.live.is_settling = false;
            state_settled.live.settling_detail = None;
            state_settled.live.step += 1;
            state_settled.live.in_deterministic_kill_zone = true;
            state_settled.live.auto_stance_label = Some("自动·极速".to_string());
            if let Some(top1) = state_settled.live.recommendations.first_mut() {
                top1.name_cn = "比尔格的祝福".to_string();
                top1.reason_tag = "确定性满品斩杀收尾 · 稳定推进".to_string();
                top1.win_prob = 1.0;
                top1.expected_remaining_steps = Some(2.0);
            }
            let (_, out_settled) = render_audit::render_state_to_image(&mut state_settled, w, h);
            let (top_settled, dec_settled, chart_settled, side_settled) =
                find_layout_rects(&out_settled, p, w);

            // Strict <= 0.1px vertical invariance assertions across ALL 3 states!
            assert!(
                (dec_normal.height() - dec_gcd.height()).abs() <= 0.1
                    && (dec_normal.height() - dec_settled.height()).abs() <= 0.1,
                "{w}x{h}: Decision card height shifted across Normal/GCD/Settled: normal={:.2}, gcd={:.2}, settled={:.2}",
                dec_normal.height(),
                dec_gcd.height(),
                dec_settled.height()
            );
            assert!(
                (chart_normal.min.y - chart_gcd.min.y).abs() <= 0.1
                    && (chart_normal.min.y - chart_settled.min.y).abs() <= 0.1,
                "{w}x{h}: Trend Chart top Y bounced across Normal/GCD/Settled: normal={:.2}, gcd={:.2}, settled={:.2}",
                chart_normal.min.y,
                chart_gcd.min.y,
                chart_settled.min.y
            );
            assert!(
                (top_normal.height() - top_gcd.height()).abs() <= 0.1
                    && (top_normal.height() - top_settled.height()).abs() <= 0.1,
                "{w}x{h}: Sticky Topbar height shifted across Normal/GCD/Settled: normal={:.2}, gcd={:.2}, settled={:.2}",
                top_normal.height(),
                top_gcd.height(),
                top_settled.height()
            );
            assert!(
                (side_normal.height() - side_gcd.height()).abs() <= 0.1,
                "{w}x{h}: Left sidebar live card height shifted across Normal <-> GCD: normal={:.2}, gcd={:.2}",
                side_normal.height(),
                side_gcd.height()
            );
            assert!(
                (side_normal.height() - side_settled.height()).abs() <= 0.1,
                "{w}x{h}: Left sidebar live card height shifted across Normal <-> Settled: normal={:.2}, settled={:.2}",
                side_normal.height(),
                side_settled.height()
            );

            // Verify top-left sidebar header displays crisp app logo + untruncated "icexiv-craft-helper"
            let texts_normal = render_audit::collect_text_shapes(&out_normal);
            let title_item = texts_normal
                .iter()
                .find(|t| t.text == "icexiv-craft-helper" && t.rect.max.y <= 50.0)
                .expect("sidebar top-left title 'icexiv-craft-helper' must be visible untruncated");
            assert!(
                title_item.rect.min.x >= 30.0,
                "{w}x{h}: title min.x={:.1} should leave space on left for 18x18 app logo",
                title_item.rect.min.x
            );
            assert!(
                title_item.rect.max.x <= crate::ui::SIDEBAR_WIDTH - 56.0,
                "{w}x{h}: title max.x={:.1} must not collide with theme/settings icon buttons",
                title_item.rect.max.x
            );

            // Verify GCD badge appears inside header row (not as an extra vertical banner)
            let texts_gcd = render_audit::collect_text_shapes(&out_gcd);
            let gcd_badge = texts_gcd
                .iter()
                .find(|t| t.text == "技能结算中")
                .expect("GCD transition must display compact header badge '技能结算中'");
            assert!(
                gcd_badge.rect.min.y >= dec_gcd.min.y
                    && gcd_badge.rect.max.y <= dec_gcd.min.y + 40.0,
                "{w}x{h}: GCD badge must sit inside fixed Decision header row: badge={:?}, dec={:?}",
                gcd_badge.rect,
                dec_gcd
            );

            // Optional QA screenshot dump for visual logo + layout inspection
            if (w, h) == (1180, 780)
                && let Ok(out_path) = std::env::var("ICEXIV_DUMP_FIX833_PNG_PATH")
            {
                let p = std::path::PathBuf::from(out_path);
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                img_normal.save(&p).expect("save fix833 screenshot");
            }
        }
    }

    fn make_fix834_model_entry(
        id: &str,
        version: &str,
        display_name: &str,
        released_at: &str,
        abi_version: u32,
        sha256: &str,
        deprecated: bool,
    ) -> rl_models::ModelEntry {
        rl_models::ModelEntry {
            id: id.to_string(),
            version: version.to_string(),
            display_name: display_name.to_string(),
            summary: Some(format!("{display_name} summary")),
            notes_url: None,
            released_at: released_at.to_string(),
            abi_version,
            format: "icxv".to_string(),
            arch: rl_models::ModelArch {
                feature_dim: 128,
                hidden_dim: 192,
                num_res_blocks: 3,
                action_dim: 38,
                value_heads: 8,
                param_count: 257_518,
            },
            capabilities: rl_models::ModelCapabilities::from_icxv_abi_version(abi_version),
            sha256: sha256.to_string(),
            fnv1a_64: None,
            size_bytes: 522_032,
            filename: format!("{id}.icxv"),
            urls: rl_models::ModelUrls {
                cn_cdn: Some(format!(
                    "https://cdn.icexiv.top/releases/icexiv-craft/model-{version}/{id}.icxv"
                )),
                github_release: None,
            },
            benchmarks: rl_models::ModelBenchmarks::default(),
            min_app_version: "0.2.0".to_string(),
            deprecated,
        }
    }

    #[test]
    fn fix834_update_detection_logic_app_and_model_states() {
        let sha_v1 = "1111111111111111111111111111111111111111111111111111111111111111";
        let sha_v1_retrain = "2222222222222222222222222222222222222222222222222222222222222222";
        let sha_v1_1 = "3333333333333333333333333333333333333333333333333333333333333333";
        let sha_v2_incompat = "4444444444444444444444444444444444444444444444444444444444444444";

        // 1. No-update state: Idle updater, no manifest, no local models
        let mut s = AppState::audit_live_state(false, false);
        s.updater_state = state::UpdaterUiState::Idle;
        s.model_manifest = None;
        s.local_model_paths.clear();
        s.installed_models_meta.clear();
        s.active_model = state::ActiveModelInfo::unloaded_heuristic();
        assert!(!s.has_app_update());
        assert!(!s.has_model_update());
        assert!(!s.has_any_update());
        assert_eq!(s.settings_gear_tooltip(false), "设置");

        // Non-update updater states must stay false
        for non_upd in [
            state::UpdaterUiState::Checking,
            state::UpdaterUiState::UpToDate,
            state::UpdaterUiState::Error("network error".to_string()),
        ] {
            s.updater_state = non_upd;
            assert!(!s.has_app_update());
            assert!(!s.has_any_update());
        }

        // 2. App-update-only states (Available, Downloading, Staged, ManualOnly)
        for upd_state in [
            state::UpdaterUiState::Available {
                version: "v0.3.0".to_string(),
                notes: "bugfix".to_string(),
                filename: "app.zip".to_string(),
                size_bytes: 1024,
                source_label: "国内镜像".to_string(),
                archive_url_label: "https://cdn.icexiv.top/releases/icexiv-craft/v0.3.0/app.zip"
                    .to_string(),
            },
            state::UpdaterUiState::Downloading {
                version: "v0.3.0".to_string(),
                downloaded_bytes: 512,
                total_bytes: 1024,
                progress: 50,
                source_label: "国内镜像".to_string(),
            },
            state::UpdaterUiState::Staged {
                version: "v0.3.0".to_string(),
                sha256_verified: true,
            },
            state::UpdaterUiState::ManualOnly {
                version: "v0.3.0".to_string(),
                reason: "请手动下载".to_string(),
            },
        ] {
            s.updater_state = upd_state;
            assert!(s.has_app_update());
            assert!(!s.has_model_update());
            assert!(s.has_any_update());
            assert_eq!(s.settings_gear_tooltip(false), "设置 · 有新版应用可用");
            assert_eq!(s.settings_gear_tooltip(true), "返回实时助手");
        }

        // 3. Model-undownloaded state: compatible default model exists in manifest, not downloaded locally
        s.updater_state = state::UpdaterUiState::UpToDate;
        let entry_v1 = make_fix834_model_entry(
            "craft-rl-v1",
            "v1",
            "Craft RL v1",
            "2026-12-26T00:00:00Z",
            1,
            sha_v1,
            false,
        );
        s.model_manifest = Some(rl_models::ModelManifest {
            schema_version: 1,
            generated_at: "2026-12-28T00:00:00Z".to_string(),
            base_mirrors: Default::default(),
            default_model_id: "craft-rl-v1".to_string(),
            models: vec![entry_v1.clone()],
        });
        assert!(!s.has_app_update());
        assert!(s.has_model_update());
        assert!(s.has_any_update());
        assert_eq!(s.settings_gear_tooltip(false), "设置 · 有新版模型可用");
        assert!(s.model_selector_tooltip().contains("默认推荐模型"));

        // 4. Up-to-date once downloaded locally (matching ID & sha256)
        s.local_model_paths.insert(
            "craft-rl-v1".to_string(),
            PathBuf::from("/tmp/craft-rl-v1.icxv"),
        );
        let info_v1 = state::ActiveModelInfo::from_entry(
            &entry_v1,
            Some(PathBuf::from("/tmp/craft-rl-v1.icxv")),
            true,
        );
        s.installed_models_meta
            .insert("craft-rl-v1".to_string(), info_v1.clone());
        s.active_model = info_v1;
        assert!(!s.has_model_update());
        assert!(!s.has_any_update());
        assert_eq!(s.settings_gear_tooltip(false), "设置");

        // 5. Same-ID digest refresh (remote manifest updates sha256 for craft-rl-v1) -> triggers model update
        let entry_v1_retrain = make_fix834_model_entry(
            "craft-rl-v1",
            "v1",
            "Craft RL v1",
            "2026-12-28T00:00:00Z",
            1,
            sha_v1_retrain,
            false,
        );
        s.model_manifest = Some(rl_models::ModelManifest {
            schema_version: 1,
            generated_at: "2026-12-28T06:00:00Z".to_string(),
            base_mirrors: Default::default(),
            default_model_id: "craft-rl-v1".to_string(),
            models: vec![entry_v1_retrain],
        });
        assert!(s.has_model_update());

        // 6. Newer compatible model available in manifest while local only has v1
        let entry_v1_1 = make_fix834_model_entry(
            "craft-rl-v1.1",
            "v1.1",
            "Craft RL v1.1",
            "2026-12-28T12:00:00Z",
            1,
            sha_v1_1,
            false,
        );
        let entry_v2_incompat = make_fix834_model_entry(
            "craft-rl-v2",
            "v2",
            "Craft RL v2 (ABI v2)",
            "2026-12-28T14:00:00Z",
            rl_models::APP_MAX_ABI + 1,
            sha_v2_incompat,
            false,
        );
        // Even if default_model_id is still craft-rl-v1 (already local), newer compatible v1.1 triggers update!
        s.model_manifest = Some(rl_models::ModelManifest {
            schema_version: 1,
            generated_at: "2026-12-28T14:00:00Z".to_string(),
            base_mirrors: Default::default(),
            default_model_id: "craft-rl-v1".to_string(),
            models: vec![
                entry_v2_incompat.clone(),
                entry_v1_1.clone(),
                entry_v1.clone(),
            ],
        });
        assert!(s.has_model_update());
        assert!(s.model_selector_tooltip().contains("新版兼容模型"));

        // Combined App + Model update tooltip
        s.updater_state = state::UpdaterUiState::Staged {
            version: "v0.3.0".to_string(),
            sha256_verified: true,
        };
        assert!(s.has_app_update());
        assert!(s.has_model_update());
        assert!(s.has_any_update());
        assert_eq!(s.settings_gear_tooltip(false), "设置 · 应用与模型均有更新");

        // 7. Once v1.1 is downloaded (and default_model_id = v1.1), model dot extinguishes even if
        //    incompatible v2 is in manifest and older v1 is NOT locally downloaded!
        s.updater_state = state::UpdaterUiState::UpToDate;
        s.local_model_paths.clear();
        s.installed_models_meta.clear();
        s.local_model_paths.insert(
            "craft-rl-v1.1".to_string(),
            PathBuf::from("/tmp/craft-rl-v1.1.icxv"),
        );
        let info_v1_1 = state::ActiveModelInfo::from_entry(
            &entry_v1_1,
            Some(PathBuf::from("/tmp/craft-rl-v1.1.icxv")),
            true,
        );
        s.installed_models_meta
            .insert("craft-rl-v1.1".to_string(), info_v1_1.clone());
        s.active_model = info_v1_1;
        s.model_manifest = Some(rl_models::ModelManifest {
            schema_version: 1,
            generated_at: "2026-12-28T15:00:00Z".to_string(),
            base_mirrors: Default::default(),
            default_model_id: "craft-rl-v1.1".to_string(),
            models: vec![entry_v2_incompat, entry_v1_1, entry_v1],
        });
        assert!(!s.has_model_update());
        assert!(!s.has_any_update());
    }

    #[test]
    fn fix834_brand_link_opens_product_page_url() {
        let mut state = AppState::audit_live_state(false, false);
        let (w, h) = (1180u32, 780u32);
        let (_, out) = render_audit::render_state_to_image(&mut state, w, h);
        let texts = render_audit::collect_text_shapes(&out);
        let title_item = texts
            .iter()
            .find(|t| t.text == "icexiv-craft-helper" && t.rect.max.y <= 50.0)
            .expect("sidebar top-left brand title must be visible");

        // Click both on the brand text AND on the 18x18 logo area on its left
        let logo_click_pos = egui::pos2(title_item.rect.min.x - 12.0, title_item.rect.center().y);
        let text_click_pos = title_item.rect.center();

        for (label, click_pos) in [("logo", logo_click_pos), ("title", text_click_pos)] {
            let mut s = AppState::audit_live_state(false, false);
            let ctx = egui::Context::default();
            theme::setup_fonts(&ctx);
            apply_theme(&ctx, s.config.theme_mode);
            let mut urls = Vec::new();
            let mut saw_pointer_cursor = false;
            for frame_idx in 0..5 {
                let mut raw = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(w as f32, h as f32),
                    )),
                    time: Some((frame_idx + 1) as f64 * 0.016),
                    ..Default::default()
                };
                match frame_idx {
                    1 => {
                        raw.events.push(egui::Event::PointerMoved(click_pos));
                    }
                    2 => {
                        raw.events.push(egui::Event::PointerMoved(click_pos));
                        raw.events.push(egui::Event::PointerButton {
                            pos: click_pos,
                            button: egui::PointerButton::Primary,
                            pressed: true,
                            modifiers: egui::Modifiers::NONE,
                        });
                    }
                    3 => {
                        raw.events.push(egui::Event::PointerMoved(click_pos));
                        raw.events.push(egui::Event::PointerButton {
                            pos: click_pos,
                            button: egui::PointerButton::Primary,
                            pressed: false,
                            modifiers: egui::Modifiers::NONE,
                        });
                    }
                    _ => {}
                }
                let out = ctx.run(raw, |ctx| {
                    ui::show(ctx, &mut s);
                });
                if frame_idx >= 1
                    && out.platform_output.cursor_icon == egui::CursorIcon::PointingHand
                {
                    saw_pointer_cursor = true;
                }
                for cmd in out.platform_output.commands {
                    if let egui::OutputCommand::OpenUrl(open) = cmd {
                        urls.push(open.url);
                    }
                }
            }
            assert!(
                saw_pointer_cursor,
                "{label}: hovering top-left brand link must set PointingHand cursor"
            );
            assert!(
                urls.iter().any(|u| u == ui::PRODUCT_PAGE_URL),
                "{label}: clicking top-left brand link must open {}, got: {urls:?}",
                ui::PRODUCT_PAGE_URL
            );
        }
    }

    #[test]
    fn fix834_red_dots_visual_qa_zero_layout_shift_and_screenshots() {
        let sha_v1 = "1111111111111111111111111111111111111111111111111111111111111111";
        let sha_v1_1 = "3333333333333333333333333333333333333333333333333333333333333333";
        let entry_v1 = make_fix834_model_entry(
            "craft-rl-v1",
            "v1",
            "Craft RL v1",
            "2026-12-26T00:00:00Z",
            1,
            sha_v1,
            false,
        );
        let entry_v1_1 = make_fix834_model_entry(
            "craft-rl-v1.1",
            "v1.1",
            "Craft RL v1.1",
            "2026-12-28T12:00:00Z",
            1,
            sha_v1_1,
            false,
        );

        let (w, h) = (1180u32, 780u32);

        // 1. Light theme: Live screen with local v1 + newer remote v1.1 available ->
        //    Verify zero layout shift vs no-update state, and capture opened Model dropdown screenshot!
        let mut s_no_upd = AppState::audit_live_state(false, false);
        s_no_upd.updater_state = state::UpdaterUiState::UpToDate;
        s_no_upd.local_model_paths.clear();
        s_no_upd.installed_models_meta.clear();
        s_no_upd.local_model_paths.insert(
            "craft-rl-v1".to_string(),
            PathBuf::from("/tmp/craft-rl-v1.icxv"),
        );
        let info_v1 = state::ActiveModelInfo::from_entry(
            &entry_v1,
            Some(PathBuf::from("/tmp/craft-rl-v1.icxv")),
            true,
        );
        s_no_upd
            .installed_models_meta
            .insert("craft-rl-v1".to_string(), info_v1.clone());
        s_no_upd.active_model = info_v1.clone();
        s_no_upd.model_manifest = Some(rl_models::ModelManifest {
            schema_version: 1,
            generated_at: "2026-12-28T12:00:00Z".to_string(),
            base_mirrors: Default::default(),
            default_model_id: "craft-rl-v1".to_string(),
            models: vec![entry_v1.clone()],
        });
        assert!(!s_no_upd.has_any_update());

        let mut s_light = AppState::audit_live_state(false, false);
        s_light.updater_state = state::UpdaterUiState::UpToDate;
        s_light.local_model_paths.clear();
        s_light.installed_models_meta.clear();
        s_light.local_model_paths.insert(
            "craft-rl-v1".to_string(),
            PathBuf::from("/tmp/craft-rl-v1.icxv"),
        );
        s_light
            .installed_models_meta
            .insert("craft-rl-v1".to_string(), info_v1.clone());
        s_light.active_model = info_v1.clone();
        s_light.model_manifest = Some(rl_models::ModelManifest {
            schema_version: 1,
            generated_at: "2026-12-28T12:00:00Z".to_string(),
            base_mirrors: Default::default(),
            default_model_id: "craft-rl-v1.1".to_string(),
            models: vec![entry_v1_1.clone(), entry_v1.clone()],
        });
        assert!(s_light.has_model_update());
        assert!(s_light.has_any_update());

        let (_, out_no_upd) = render_audit::render_state_to_image(&mut s_no_upd, w, h);
        let (_, out_light_closed) = render_audit::render_state_to_image(&mut s_light, w, h);

        // Zero layout shift: topbar model badge & sidebar title have identical rects with/without dots!
        let texts_no_upd = render_audit::collect_text_shapes(&out_no_upd);
        let texts_light = render_audit::collect_text_shapes(&out_light_closed);
        let model_badge_no_upd = texts_no_upd
            .iter()
            .find(|t| t.text.contains("Craft RL") && t.rect.max.y <= 70.0)
            .expect("topbar model badge (no update)");
        let model_badge_upd = texts_light
            .iter()
            .find(|t| t.text.contains("Craft RL") && t.rect.max.y <= 70.0)
            .expect("topbar model badge (with update)");
        assert!(
            (model_badge_no_upd.rect.min.x - model_badge_upd.rect.min.x).abs() <= 0.1
                && (model_badge_no_upd.rect.min.y - model_badge_upd.rect.min.y).abs() <= 0.1
                && (model_badge_no_upd.rect.width() - model_badge_upd.rect.width()).abs() <= 0.1,
            "red dot must cause zero layout shift on topbar model selector: no_upd={:?}, upd={:?}",
            model_badge_no_upd.rect,
            model_badge_upd.rect
        );

        // Verify no red dots in no-update state
        let light_dot_col = crate::theme::update_dot_color(s_light.palette());
        let no_upd_dots: Vec<_> = render_audit::collect_circle_shapes(&out_no_upd)
            .into_iter()
            .filter(|c| c.fill == light_dot_col && (c.radius - 3.0).abs() <= 0.1)
            .collect();
        assert!(
            no_upd_dots.is_empty(),
            "no-update state must render zero update red dots, found: {no_upd_dots:?}"
        );

        // Click top-right Model selector trigger to open the dropdown menu!
        let dropdown_trigger_pos = model_badge_upd.rect.center();
        let (img_light_dropdown, out_light_dropdown) =
            render_audit::render_state_with_click_to_image(
                &mut s_light,
                w,
                h,
                dropdown_trigger_pos,
            );
        let dropdown_texts = render_audit::collect_text_shapes(&out_light_dropdown);
        let manage_item = dropdown_texts
            .iter()
            .find(|t| t.text == "管理模型...")
            .expect("opened model dropdown must show '管理模型...' row");
        let light_dots: Vec<_> = render_audit::collect_circle_shapes(&out_light_dropdown)
            .into_iter()
            .filter(|c| c.fill == light_dot_col && (c.radius - 3.0).abs() <= 0.1)
            .collect();
        assert!(
            light_dots
                .iter()
                .any(|c| c.center.x <= ui::SIDEBAR_WIDTH && c.center.y <= 45.0),
            "expected 6px red dot on sidebar gear button, dots={light_dots:?}"
        );
        assert!(
            light_dots
                .iter()
                .any(|c| c.center.x > w as f32 - 80.0 && c.center.y <= 55.0),
            "expected 6px red dot on top-right model selector button, dots={light_dots:?}"
        );
        assert!(
            light_dots.iter().any(|c| {
                c.center.x >= manage_item.rect.max.x
                    && (c.center.y - manage_item.rect.center().y).abs() <= 6.0
            }),
            "expected 6px red dot trailing '管理模型...' row ({:?}), dots={light_dots:?}",
            manage_item.rect
        );

        // 2. Dark theme: Settings page showing ⚙ red dot + "模型与更新" tab red dot!
        let mut s_dark = AppState::audit_settings_state(true);
        s_dark.settings_tab = state::SettingsTab::General;
        s_dark.config.dismissed_update_id = s_dark.current_update_id();
        s_dark.local_model_paths.clear();
        s_dark.installed_models_meta.clear();
        s_dark.local_model_paths.insert(
            "craft-rl-v1".to_string(),
            PathBuf::from("/tmp/craft-rl-v1.icxv"),
        );
        s_dark
            .installed_models_meta
            .insert("craft-rl-v1".to_string(), info_v1.clone());
        s_dark.active_model = info_v1;
        s_dark.model_manifest = Some(rl_models::ModelManifest {
            schema_version: 1,
            generated_at: "2026-12-28T12:00:00Z".to_string(),
            base_mirrors: Default::default(),
            default_model_id: "craft-rl-v1.1".to_string(),
            models: vec![entry_v1_1, entry_v1],
        });
        assert!(s_dark.has_app_update());
        assert!(s_dark.has_model_update());
        assert!(s_dark.has_any_update());

        let (img_dark_settings, out_dark_settings) =
            render_audit::render_state_to_image(&mut s_dark, w, h);
        let dark_texts = render_audit::collect_text_shapes(&out_dark_settings);
        let model_tab = dark_texts
            .iter()
            .find(|t| t.text == "模型与更新")
            .expect("Settings header must show '模型与更新' tab");
        let dark_dot_col = crate::theme::update_dot_color(s_dark.palette());
        let dark_dots: Vec<_> = render_audit::collect_circle_shapes(&out_dark_settings)
            .into_iter()
            .filter(|c| c.fill == dark_dot_col && (c.radius - 3.0).abs() <= 0.1)
            .collect();
        assert!(
            dark_dots
                .iter()
                .any(|c| c.center.x <= ui::SIDEBAR_WIDTH && c.center.y <= 45.0),
            "dark settings: expected 6px red dot on sidebar gear button, dots={dark_dots:?}"
        );
        assert!(
            dark_dots.iter().any(|c| {
                c.center.x >= model_tab.rect.max.x - 4.0
                    && c.center.x <= model_tab.rect.max.x + 14.0
                    && c.center.y >= model_tab.rect.min.y - 10.0
                    && c.center.y <= model_tab.rect.max.y
            }),
            "dark settings: expected 6px red dot at top-right of '模型与更新' tab ({:?}), dots={dark_dots:?}",
            model_tab.rect
        );

        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_FIX834_PNG_DIR") {
            let dir = PathBuf::from(dump_dir);
            std::fs::create_dir_all(&dir).expect("create fix834 dump dir");
            img_light_dropdown
                .save(dir.join("fix834-red-dots-dropdown-light.png"))
                .expect("save fix834-red-dots-dropdown-light.png");
            img_dark_settings
                .save(dir.join("fix834-red-dots-settings-dark.png"))
                .expect("save fix834-red-dots-settings-dark.png");
        }
    }

    #[test]
    fn item836_config_downgrade_unknown_enums_preserves_all_user_settings() {
        let dir =
            std::env::temp_dir().join(format!("icexiv_item836_downgrade_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir downgrade test");
        let cfg_path = dir.join("config.json");

        // Simulate a future v0.2 config.json where ALL 10 embedded enums have unknown future
        // variants (plus null/unknown collection entries and schema_version = 2), alongside real
        // user settings that MUST survive rollback intact.
        let future_json = r#"{
            "schema_version": 2,
            "theme_mode": "high_contrast_future",
            "overlay_enabled": true,
            "overlay_preset": "ultra_minimal_v2",
            "overlay_opacity": 0.75,
            "overlay_anchor": "center_screen_v2",
            "hud_mode": "floating_island_v2",
            "hud_dock_side": "left_rail_v2",
            "capture_backend_preference": "screen_capture_kit_v2",
            "speed_auto": false,
            "speed_manual_u": 0.35,
            "collectible_goal_mode": "adaptive_tier_v2",
            "active_model_id": "craft-rl-v2-beta",
            "local_api_enabled": true,
            "local_api_port": 19191,
            "ffxiv_config_dir_override": "/custom/ffxiv/cfg",
            "selected_character_id": "FFXIV_CHR0040000123456789",
            "selected_job": "FutureArtisan",
            "synced_jobs": ["Wvr", "FutureArtisan", "Gsm"],
            "manual_stats_overrides": {
                "Wvr": { "level": 100, "craftsmanship": 5810, "control": 5790, "cp": 770, "splendorous_good_bonus": true },
                "FutureArtisan": { "level": 100, "craftsmanship": 9999, "control": 9999, "cp": 999 }
            },
            "update_channel": "beta_future",
            "mirror_preference": "cloudflare_r2_v2",
            "history_max_mb": 120,
            "telemetry_opt_in": true,
            "future_unknown_field": { "nested": [1, 2, 3] }
        }"#;
        fs::write(&cfg_path, future_json).expect("write future config.json");

        let (cfg, warning) = AppConfig::load_from_with_report(&cfg_path);
        assert!(
            warning.is_none(),
            "downgrade with unknown enum variants must not trigger corrupt warning: {warning:?}"
        );
        assert_eq!(cfg.schema_version, 2);

        // Every unknown enum gracefully fell back to its safe default
        assert_eq!(cfg.theme_mode, ThemeMode::Light);
        assert_eq!(cfg.overlay_preset, OverlayPresetMode::Clean);
        assert_eq!(cfg.overlay_anchor, crate::config::OverlayAnchor::TopLeft);
        assert_eq!(cfg.hud_mode, crate::config::HudMode::DockSynthesis);
        assert_eq!(cfg.hud_dock_side, crate::config::HudDockSide::Auto);
        assert_eq!(
            cfg.capture_backend_preference,
            platform::CaptureBackendPreference::Auto
        );
        assert_eq!(
            cfg.collectible_goal_mode,
            craft_rl::CollectibleGoalMode::MultiTier
        );
        assert_eq!(cfg.selected_job, DoHJob::Wvr);
        assert_eq!(cfg.update_channel, UpdateChannel::Stable);
        assert_eq!(
            cfg.mirror_preference,
            crate::config::MirrorPreference::CnFirst
        );

        // All non-enum user settings & valid collection entries survived untouched
        assert!(cfg.overlay_enabled);
        assert!((cfg.overlay_opacity - 0.75).abs() < 1e-5);
        assert!(!cfg.speed_auto);
        assert!((cfg.speed_manual_u - 0.35).abs() < 1e-5);
        assert_eq!(cfg.active_model_id.as_deref(), Some("craft-rl-v2-beta"));
        assert!(cfg.local_api_enabled);
        assert_eq!(cfg.local_api_port, 19191);
        assert_eq!(
            cfg.ffxiv_config_dir_override,
            Some(PathBuf::from("/custom/ffxiv/cfg"))
        );
        assert_eq!(
            cfg.selected_character_id.as_deref(),
            Some("FFXIV_CHR0040000123456789")
        );
        assert!(cfg.synced_jobs.contains(&DoHJob::Wvr));
        assert!(cfg.synced_jobs.contains(&DoHJob::Gsm));
        assert_eq!(cfg.synced_jobs.len(), 2);
        assert_eq!(cfg.manual_stats_overrides.len(), 1);
        assert_eq!(cfg.manual_stats_overrides[&DoHJob::Wvr].craftsmanship, 5810);
        assert_eq!(cfg.history_max_mb, Some(120));
        assert!(cfg.telemetry_opt_in);

        // Fresh default config serializes schema_version = 1
        let fresh = AppConfig::default();
        assert_eq!(fresh.schema_version, crate::config::CONFIG_SCHEMA_VERSION);
        let serialized = serde_json::to_string(&fresh).expect("serialize default");
        assert!(serialized.contains("\"schema_version\":1"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn item836_corrupt_config_creates_backup_and_read_failure_blocks_clobber() {
        let dir =
            std::env::temp_dir().join(format!("icexiv_item836_corrupt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir corrupt test");
        let cfg_path = dir.join("config.json");

        // 1. Corrupt non-empty JSON -> quarantined to config.json.corrupt.<ts> + warning
        let broken = r#"{"theme_mode": "dark", "speed_manual_u": "#;
        fs::write(&cfg_path, broken).expect("write corrupt config");
        let (cfg, warning) = AppConfig::load_from_with_report(&cfg_path);
        assert_eq!(cfg.schema_version, crate::config::CONFIG_SCHEMA_VERSION);
        let warn = warning.expect("corrupt config must return ConfigLoadWarning");
        assert!(!warn.read_failed);
        assert!(warn.message.contains("损坏"));
        let backup = warn.backup_path.expect("corrupt backup path");
        assert!(backup.exists(), "backup file must exist on disk");
        let backup_name = backup.file_name().unwrap().to_string_lossy();
        assert!(
            backup_name.starts_with("config.json.corrupt."),
            "unexpected corrupt backup filename: {backup_name}"
        );
        assert_eq!(fs::read_to_string(&backup).unwrap(), broken);

        // 2. Non-NotFound read error (directory at path triggers EISDIR on all OSes/UIDs) ->
        //    returns read_failed = true and blocks AppState::persist_config() from clobbering!
        let unreadable_dir_cfg = dir.join("unreadable.json");
        fs::create_dir_all(&unreadable_dir_cfg).expect("mkdir unreadable sentinel");
        let (_cfg2, io_warn) = AppConfig::load_from_with_report(&unreadable_dir_cfg);
        let io_warn = io_warn.expect("unreadable config must return warning");
        assert!(io_warn.read_failed);
        assert!(io_warn.backup_path.is_none());

        let protected_file = dir.join("protected.json");
        fs::write(&protected_file, "DO_NOT_CLOBBER").expect("write sentinel");
        let mut st = AppState::new_isolated(None);
        st.config_path = protected_file.clone();
        st.config_read_failed = true;
        st.update(Message::SetThemeMode(ThemeMode::Dark));
        assert_eq!(
            fs::read_to_string(&protected_file).unwrap(),
            "DO_NOT_CLOBBER",
            "persist_config must not overwrite config file when startup read_failed is true"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn item836_debounced_slider_updates_coalesce_until_flush_or_exit() {
        let dir =
            std::env::temp_dir().join(format!("icexiv_item836_debounce_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir debounce test");
        let cfg_path = dir.join("config.json");

        let mut st = AppState::new_isolated(None);
        st.config_path = cfg_path.clone();
        st.sim_mode = false;
        assert!(!cfg_path.exists());

        // Rapid continuous drag updates must coalesce with 0 immediate disk writes
        for step in 1..=12 {
            st.update(Message::SetSpeedManualU(step as f32 * 0.05));
            st.update(Message::SetOverlayOpacity(0.30 + step as f32 * 0.05));
            st.update(Message::SetHudFreeAnchor([
                0.20 + step as f32 * 0.03,
                0.15 + step as f32 * 0.02,
            ]));
        }
        assert!(
            !cfg_path.exists(),
            "continuous slider/drag controls must NOT synchronously write config.json"
        );
        assert!(st.config_dirty_since.is_some());

        // Before 350ms idle elapses, flush_config_if_due does nothing
        assert!(!st.flush_config_if_due(std::time::Duration::from_millis(350)));
        assert!(!cfg_path.exists());

        // Once 350ms idle elapses, flush_config_if_due writes final coalesced state once
        st.config_dirty_since =
            Some(std::time::Instant::now() - std::time::Duration::from_millis(400));
        assert!(st.flush_config_if_due(std::time::Duration::from_millis(350)));
        assert!(st.config_dirty_since.is_none());
        assert!(cfg_path.exists());

        let reloaded = AppConfig::load_from(&cfg_path);
        assert!((reloaded.speed_manual_u - 0.60).abs() < 1e-4);
        assert!((reloaded.overlay_opacity - 0.90).abs() < 1e-4);
        assert!((reloaded.hud_free_anchor[0] - 0.56).abs() < 1e-4);
        assert!((reloaded.hud_free_anchor[1] - 0.39).abs() < 1e-4);

        // Immediate flush on exit (`flush_pending_config_save`) persists even before 350ms
        st.update(Message::SetSpeedManualU(0.85));
        assert!(st.config_dirty_since.is_some());
        st.flush_pending_config_save();
        assert!(st.config_dirty_since.is_none());
        let reloaded_exit = AppConfig::load_from(&cfg_path);
        assert!((reloaded_exit.speed_manual_u - 0.85).abs() < 1e-4);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn item836_manual_stats_keystrokes_do_not_write_disk_before_apply() {
        let dir =
            std::env::temp_dir().join(format!("icexiv_item836_stats_edit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir stats edit test");
        let cfg_path = dir.join("config.json");

        let mut st = AppState::audit_live_state(false, false);
        st.config_path = cfg_path.clone();
        st.sim_mode = false;
        st.config.save_to(&cfg_path).expect("save baseline config");
        let baseline_disk = fs::read_to_string(&cfg_path).expect("read baseline");

        // Enter edit mode + type partial/valid keystrokes + toggle Good multiplier -> zero disk writes!
        st.update(Message::EnterManualStatsOverride);
        st.update(Message::UpdateStatLevel("99".to_string()));
        st.update(Message::UpdateStatCraftsmanship("5900".to_string()));
        st.update(Message::UpdateStatControl("5850".to_string()));
        st.update(Message::UpdateStatMaxCp("785".to_string()));
        st.update(Message::ToggleSplendorous(true));

        assert_eq!(
            fs::read_to_string(&cfg_path).expect("read mid-edit"),
            baseline_disk,
            "mid-edit stats keystrokes must NOT persist partial edits to disk before Apply"
        );

        // Cancel restores in-memory state and leaves disk untouched
        st.update(Message::CancelManualStatsEdit);
        assert!(!st.stats_editing);
        assert!(!st.is_manual_stats_override());
        assert_eq!(
            fs::read_to_string(&cfg_path).expect("read after cancel"),
            baseline_disk
        );

        // Re-edit and click Apply -> persists cleanly to disk
        st.update(Message::EnterManualStatsOverride);
        st.update(Message::UpdateStatLevel("99".to_string()));
        st.update(Message::UpdateStatCraftsmanship("5900".to_string()));
        st.update(Message::UpdateStatControl("5850".to_string()));
        st.update(Message::UpdateStatMaxCp("785".to_string()));
        st.update(Message::ApplyManualStatsEdit);
        assert!(!st.stats_editing);

        let applied = AppConfig::load_from(&cfg_path);
        let ov = applied
            .manual_stats_overrides
            .get(&applied.selected_job)
            .expect("applied manual override persisted");
        assert_eq!(ov.level, 99);
        assert_eq!(ov.craftsmanship, 5900);
        assert_eq!(ov.control, 5850);
        assert_eq!(ov.cp, 785);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn item836_rotating_file_logger_rotates_cleanly_at_max_bytes() {
        let dir =
            std::env::temp_dir().join(format!("icexiv_item836_log_rotate_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let base_log = dir.join("icexiv-craft-helper.log");

        // Cap at 3 files x 100 bytes
        let mut writer = RotatingFileWriter::new(base_log.clone(), 100, 3).expect("open log");
        for idx in 0..8u32 {
            writeln!(writer, "entry-{idx:02}: {}", "x".repeat(40)).expect("write log line");
        }
        writer.flush().expect("flush log");
        drop(writer);

        let rot1 = RotatingFileWriter::rotated_path(&base_log, 1);
        let rot2 = RotatingFileWriter::rotated_path(&base_log, 2);
        let rot3 = RotatingFileWriter::rotated_path(&base_log, 3);
        assert!(base_log.exists(), "active log file must exist");
        assert!(rot1.exists(), "first rotated log (.1) must exist");
        assert!(rot2.exists(), "second rotated log (.2) must exist");
        assert!(
            !rot3.exists(),
            "must never exceed max_files=3 (.3 must not exist)"
        );

        for path in [&base_log, &rot1, &rot2] {
            let len = fs::metadata(path).unwrap().len();
            assert!(
                len > 0 && len <= 100,
                "log file {} expected 1..=100 bytes, got {len}",
                path.display()
            );
        }
        let active_text = fs::read_to_string(&base_log).unwrap();
        assert!(
            active_text.contains("entry-07"),
            "latest log entry must reside in active log file: {active_text}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn item836_export_jsonl_writes_atomically_without_stray_temp_files() {
        let dir =
            std::env::temp_dir().join(format!("icexiv_item836_export_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir export test");
        let db_path = dir.join("history.db");
        let out_path = dir.join("exported.jsonl");

        let db = HistoryDb::open(&db_path).expect("open temp history db");
        drop(db);

        let count = run_export_jsonl(Some(&out_path), None, Some(&db_path)).expect("export jsonl");
        assert_eq!(count, 0);
        assert!(out_path.exists());

        let stray: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(
            stray.is_empty(),
            "stray temp files after export-jsonl: {stray:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn item836_startup_history_recovery_surfaces_notice_and_avoids_tmp_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "icexiv_item836_history_recovery_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir recovery test");
        let db_path = dir.join("history.db");
        fs::write(&db_path, b"not a valid sqlite database payload").expect("write corrupt db");

        let (db, notice, is_persistent) =
            crate::state::resolve_startup_history_db(HistoryDb::open_with_recovery(&db_path));
        assert!(is_persistent, "recovered history.db must remain persistent");
        let msg = notice.expect("corrupt DB recovery must surface UI notice");
        assert!(
            msg.contains("history.db.corrupt."),
            "recovery notice must name quarantined backup file: {msg}"
        );
        assert!(db.visible_storage_stats().is_ok());

        let banner = crate::state::build_startup_notice_banner(None, Some(msg.clone()), None)
            .expect("startup error banner");
        assert!(banner.is_error);
        assert_eq!(banner.text, msg);

        // Combining config warning + history recovery notice preserves both messages.
        let combined = crate::state::build_startup_notice_banner(
            Some(crate::config::ConfigLoadWarning {
                message: "配置文件已损坏".to_string(),
                backup_path: None,
                read_failed: false,
            }),
            Some(msg.clone()),
            Some("0.1.0".to_string()),
        )
        .expect("combined startup banner");
        assert!(combined.is_error);
        assert!(combined.text.contains("配置文件已损坏"));
        assert!(combined.text.contains("history.db.corrupt."));

        // Unrecoverable error degrades gracefully to volatile in-memory DB with error notice.
        let (fallback_db, err_notice, fallback_persistent) =
            crate::state::resolve_startup_history_db(Err("permission denied".to_string()));
        assert!(!fallback_persistent);
        let err_msg = err_notice.expect("unrecoverable open must surface error notice");
        assert!(err_msg.contains("permission denied"));
        assert!(fallback_db.visible_storage_stats().is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn item836_startup_updater_cleanup_guard_skips_sim_isolated_and_test_modes() {
        assert!(!crate::state::should_run_startup_updater_cleanup(
            true, false, false
        ));
        assert!(!crate::state::should_run_startup_updater_cleanup(
            false, true, false
        ));
        assert!(!crate::state::should_run_startup_updater_cleanup(
            false, false, true
        ));
        assert!(crate::state::should_run_startup_updater_cleanup(
            false, false, false
        ));
    }

    #[test]
    fn item836_config_update_channel_uses_default_leniently() {
        let missing: AppConfig = serde_json::from_str("{}").expect("empty json");
        assert_eq!(missing.update_channel, updater::UpdateChannel::default());

        let unknown: AppConfig =
            serde_json::from_str(r#"{"update_channel":"future_canary"}"#).expect("unknown channel");
        assert_eq!(unknown.update_channel, updater::UpdateChannel::default());

        let dev: AppConfig =
            serde_json::from_str(r#"{"update_channel":"dev"}"#).expect("dev channel");
        assert_eq!(dev.update_channel, updater::UpdateChannel::Dev);
    }

    #[test]
    fn item841_settled_split_brain_tricks_of_the_trade_resyncs_condition_and_resolves() {
        use std::cell::Cell;
        use vision::{HotbarGcdReading, ObservedCraftingBuffs};

        let mut profile = CrafterProfile {
            level: 100,
            craftsmanship: 5300,
            control: 5100,
            cp: 668,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        profile.set_specialist(true);
        let spec = damaged_waterway_component_preset(&profile);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 0);
        let gcd_bright = Some(HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 8,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.4,
        });

        let solve_count = Cell::new(0usize);
        let on_solve = |_step: u16| {
            solve_count.set(solve_count.get() + 1);
        };

        // Reproduce exact screenshot state: Step #54 Good, 15/60, 2740/11250, 4975/31520, CP 466/668, IQ=4.
        let obs_step54_good = SynthesisObservation {
            window_open: true,
            step: Some(54),
            durability: Some(ValuePair::new(15, 60)),
            progress: Some(ValuePair::new(2740, spec.max_progress)),
            quality: Some(ValuePair::new(4975, spec.max_quality)),
            cp: Some(ValuePair::new(466, 668)),
            condition: Some(CraftCondition::Good),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs {
                inner_quiet: 4,
                confidence: 0.94,
                ..Default::default()
            }),
            confidence: 0.96,
        };
        let p0 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_step54_good,
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                Some(&on_solve),
            )
            .expect("initial lock");
        assert_eq!(p0.tracked_state.step, 54);
        assert_eq!(p0.tracked_state.condition, CraftCondition::Good);
        assert_eq!(p0.tracked_state.cp, 466);
        assert_eq!(solve_count.get(), 1);
        assert!(p0.solve_output.is_some());

        // Player casts TricksOfTheTrade: P/Q/D unchanged, CP 466 -> 486 (+20), Good -> Sturdy,
        // while GCD misses (stays bright) and raw_obs.step stays clamped at 54!
        let obs_step54_sturdy_after_tricks = SynthesisObservation {
            window_open: true,
            step: Some(54),
            durability: Some(ValuePair::new(15, 60)),
            progress: Some(ValuePair::new(2740, spec.max_progress)),
            quality: Some(ValuePair::new(4975, spec.max_quality)),
            cp: Some(ValuePair::new(486, 668)),
            condition: Some(CraftCondition::Sturdy),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs {
                inner_quiet: 4,
                confidence: 0.94,
                ..Default::default()
            }),
            confidence: 0.96,
        };

        // Frame 1: debounced (no premature mutation, no re-solve, no DB write)
        let p1 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_step54_sturdy_after_tricks.clone(),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_220,
                Some(&on_solve),
            )
            .expect("frame 1");
        assert_eq!(p1.tracked_state.condition, CraftCondition::Good);
        assert_eq!(solve_count.get(), 1, "1st diverged frame must not re-solve");
        assert!(p1.persist_ops.is_empty());

        // Frame 2: 2-frame divergence confirmed -> MUST sync condition to Sturdy, CP to 486,
        // immediately re-solve, and NEVER recommend Good-only skills!
        let p2 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_step54_sturdy_after_tricks.clone(),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_440,
                Some(&on_solve),
            )
            .expect("frame 2");
        assert_eq!(p2.tracked_state.condition, CraftCondition::Sturdy);
        assert_eq!(p2.tracked_state.cp, 486);
        assert_eq!(
            p2.tracked_state.buffs.careful_observation_charges, 3,
            "TricksOfTheTrade (+20 CP) on clamped step must NOT deduct CarefulObservation charges"
        );
        assert_eq!(
            solve_count.get(),
            2,
            "2nd confirming frame must trigger immediate re-solve"
        );
        let solve_out = p2
            .solve_output
            .as_ref()
            .expect("re-solved output must be present");
        assert!(!solve_out.recommendations.is_empty());
        for rec in &solve_out.recommendations {
            assert!(
                !matches!(
                    rec.action,
                    ExpertAction::TricksOfTheTrade
                        | ExpertAction::PreciseTouch
                        | ExpertAction::IntensiveSynthesis
                ),
                "illegal Good-only skill {:?} must NEVER be recommended on Sturdy!",
                rec.action
            );
        }

        // Frame 3: idle on synced Sturdy state -> strictly frozen (0 re-solves, 0 DB writes)
        let p3 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_step54_sturdy_after_tricks,
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_660,
                Some(&on_solve),
            )
            .expect("frame 3");
        assert_eq!(solve_count.get(), 2, "settled idle frame must not re-solve");
        assert!(p3.persist_ops.is_empty());
    }

    #[test]
    fn item841_single_frame_orb_flicker_causes_zero_mutation_db_or_resolve() {
        use std::cell::Cell;
        use vision::ObservedCraftingBuffs;

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5300,
            control: 5100,
            cp: 668,
            manipulation: true,
            heart_and_soul: false,
            quick_innovation: false,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let spec = damaged_waterway_component_preset(&profile);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 0);
        let solve_count = Cell::new(0usize);
        let on_solve = |_step: u16| {
            solve_count.set(solve_count.get() + 1);
        };

        let obs_good = SynthesisObservation {
            window_open: true,
            step: Some(54),
            durability: Some(ValuePair::new(15, 60)),
            progress: Some(ValuePair::new(2740, spec.max_progress)),
            quality: Some(ValuePair::new(4975, spec.max_quality)),
            cp: Some(ValuePair::new(466, 668)),
            condition: Some(CraftCondition::Good),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs {
                inner_quiet: 4,
                confidence: 0.94,
                ..Default::default()
            }),
            confidence: 0.96,
        };
        let p0 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_good.clone(),
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                Some(&on_solve),
            )
            .expect("initial");
        let initial_state = p0.tracked_state;
        assert_eq!(solve_count.get(), 1);

        // Single-frame flicker Good -> Sturdy -> Good -> Centered -> Good
        let sequence = [
            CraftCondition::Sturdy,
            CraftCondition::Good,
            CraftCondition::Centered,
            CraftCondition::Good,
        ];
        for (idx, cond) in sequence.into_iter().enumerate() {
            let obs_f = SynthesisObservation {
                condition: Some(cond),
                ..obs_good.clone()
            };
            let p = pipeline
                .ingest_sample(
                    "mock",
                    "FFXIV",
                    obs_f,
                    None,
                    None,
                    2.0,
                    1.0,
                    (1371, 1000),
                    None,
                    SynthesisWindowRois::default(),
                    Some(false),
                    false,
                    None,
                    &worker_cfg,
                    None,
                    1_220 + idx as u64 * 220,
                    Some(&on_solve),
                )
                .expect("flicker frame");
            assert_eq!(
                p.tracked_state, initial_state,
                "single-frame orb flicker ({cond:?}) must cause ZERO tracker mutation"
            );
            assert!(
                p.persist_ops.is_empty(),
                "single-frame orb flicker ({cond:?}) must cause ZERO DB writes"
            );
            assert_eq!(
                solve_count.get(),
                1,
                "single-frame orb flicker ({cond:?}) must cause ZERO re-solves"
            );
        }
    }

    #[test]
    fn item841_settled_high_confidence_inner_quiet_self_heals_drift() {
        use std::cell::Cell;
        use vision::ObservedCraftingBuffs;

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5300,
            control: 5100,
            cp: 668,
            manipulation: true,
            heart_and_soul: false,
            quick_innovation: false,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let spec = damaged_waterway_component_preset(&profile);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 0);
        let solve_count = Cell::new(0usize);
        let on_solve = |_step: u16| {
            solve_count.set(solve_count.get() + 1);
        };

        let obs_iq4 = SynthesisObservation {
            window_open: true,
            step: Some(54),
            durability: Some(ValuePair::new(15, 60)),
            progress: Some(ValuePair::new(2740, spec.max_progress)),
            quality: Some(ValuePair::new(4975, spec.max_quality)),
            cp: Some(ValuePair::new(486, 668)),
            condition: Some(CraftCondition::Sturdy),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs {
                inner_quiet: 4,
                confidence: 0.94,
                ..Default::default()
            }),
            confidence: 0.96,
        };
        let p0 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_iq4.clone(),
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                Some(&on_solve),
            )
            .expect("initial");
        assert_eq!(p0.tracked_state.buffs.inner_quiet, 4);
        assert_eq!(solve_count.get(), 1);

        let obs_iq8 = SynthesisObservation {
            observed_buffs: Some(ObservedCraftingBuffs {
                inner_quiet: 8,
                confidence: 0.95,
                ..Default::default()
            }),
            ..obs_iq4
        };

        // Frame 1: debounced (still IQ=4, no re-solve, 0 DB writes)
        let p1 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_iq8.clone(),
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_220,
                Some(&on_solve),
            )
            .expect("iq8 frame 1");
        assert_eq!(p1.tracked_state.buffs.inner_quiet, 4);
        assert_eq!(solve_count.get(), 1);
        assert!(p1.persist_ops.is_empty());

        // Frame 2: confirmed high-confidence InnerQuiet=8 self-heals drifted 4 -> 8 and re-solves!
        let p2 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_iq8.clone(),
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_440,
                Some(&on_solve),
            )
            .expect("iq8 frame 2");
        assert_eq!(
            p2.tracked_state.buffs.inner_quiet, 8,
            "2-frame high-confidence InnerQuiet=8 must self-heal drifted IQ=4 -> 8"
        );
        assert_eq!(solve_count.get(), 2);
        assert!(
            p2.persist_ops.is_empty(),
            "same-step buff self-heal must not emit bogus DB step writes"
        );

        // Frame 3: idle again -> 0 re-solves
        let p3 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_iq8,
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_660,
                Some(&on_solve),
            )
            .expect("iq8 frame 3");
        assert_eq!(p3.tracked_state.buffs.inner_quiet, 8);
        assert_eq!(solve_count.get(), 2);
        assert!(p3.persist_ops.is_empty());
    }

    #[test]
    fn item841_gcd_watchdog_demotes_after_two_missed_syncs_or_two_timeouts() {
        use runtime::{TrackingDriveMode, TurnGatePhase};
        use vision::{HotbarGcdReading, ObservedCraftingBuffs};

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5300,
            control: 5100,
            cp: 668,
            manipulation: true,
            heart_and_soul: false,
            quick_innovation: false,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let spec = damaged_waterway_component_preset(&profile);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let gcd_bright = Some(HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 6,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.3,
        });
        let gcd_dim = Some(HotbarGcdReading {
            gcd_active: true,
            dimmed_slots: 6,
            eligible_slots: 6,
            dimmed_ratio: 1.0,
            median_v_ratio: 0.50,
            baseline_ready: true,
            elapsed_ms: 0.3,
        });

        let mk_obs = |step: u16, dur: u32, prog: u32, cp: u32| SynthesisObservation {
            window_open: true,
            step: Some(step),
            durability: Some(ValuePair::new(dur, 60)),
            progress: Some(ValuePair::new(prog, spec.max_progress)),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(cp, 668)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.96,
        };

        // Case A: 2 consecutive MissedGcdSync transitions auto-demote to StepOnly!
        let mut p_miss = LiveCopilotPipeline::new(spec.clone(), 0);
        let r0 = p_miss
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, 60, 0, 668),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("open");
        assert_eq!(
            r0.casting_transition.drive_mode,
            TrackingDriveMode::GcdDriven
        );

        // 1st MissedGcdSync (step 1 -> 2 without GCD, 2 stable frames)
        let _ = p_miss
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(2, 50, 900, 668),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_220,
                None,
            )
            .expect("miss1 f1");
        let r_m1 = p_miss
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(2, 50, 900, 668),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_440,
                None,
            )
            .expect("miss1 f2");
        assert!(r_m1.casting_transition.missed_gcd_sync);
        assert!(!p_miss.is_gcd_demoted_for_session());
        assert_eq!(
            r_m1.casting_transition.drive_mode,
            TrackingDriveMode::GcdDriven
        );

        // 2nd consecutive MissedGcdSync (step 2 -> 3 without GCD, 2 stable frames) -> demotes!
        let _ = p_miss
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(3, 40, 1800, 668),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_660,
                None,
            )
            .expect("miss2 f1");
        let r_m2 = p_miss
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(3, 40, 1800, 668),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_880,
                None,
            )
            .expect("miss2 f2");
        assert!(r_m2.casting_transition.missed_gcd_sync);
        assert!(p_miss.is_gcd_demoted_for_session());
        assert!(p_miss.take_need_gcd_force_demote());
        assert_eq!(
            r_m2.casting_transition.drive_mode,
            TrackingDriveMode::StepOnly
        );

        // Subsequent spurious GCD dimming MUST NOT enter Casting once demoted!
        let r_after = p_miss
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(3, 40, 1800, 668),
                None,
                gcd_dim,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                2_100,
                None,
            )
            .expect("after demote");
        assert_eq!(
            r_after.casting_transition.drive_mode,
            TrackingDriveMode::StepOnly
        );
        assert_eq!(
            r_after.casting_transition.gate_phase,
            TurnGatePhase::Settled
        );
        assert!(!r_after.casting_transition.is_casting_transition);

        // Case B: 2 CASTING_GATE_TIMEOUT_MS timeouts in one craft auto-demote to StepOnly!
        let mut p_to = LiveCopilotPipeline::new(spec.clone(), 0);
        let _ = p_to
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, 60, 0, 668),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("open timeout test");

        // Timeout #1: enter Casting at 2_000, still dimmed at 5_500 (> 3_200ms)
        let r_c1 = p_to
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, 60, 0, 668),
                None,
                gcd_dim,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                2_000,
                None,
            )
            .expect("cast1");
        assert!(r_c1.casting_transition.is_casting_transition);
        let r_to1 = p_to
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, 60, 0, 668),
                None,
                gcd_dim,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                5_500,
                None,
            )
            .expect("timeout1");
        assert_eq!(r_to1.casting_transition.gate_phase, TurnGatePhase::Settled);
        assert!(!p_to.is_gcd_demoted_for_session());

        // Clear suppression with bright frame, then Timeout #2 at 6_000 -> 9_500 -> demotes!
        let _ = p_to
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, 60, 0, 668),
                None,
                gcd_bright,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                5_800,
                None,
            )
            .expect("clear suppress");
        let r_c2 = p_to
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, 60, 0, 668),
                None,
                gcd_dim,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                6_000,
                None,
            )
            .expect("cast2");
        assert!(r_c2.casting_transition.is_casting_transition);
        let r_to2 = p_to
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, 60, 0, 668),
                None,
                gcd_dim,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                9_500,
                None,
            )
            .expect("timeout2");
        assert!(p_to.is_gcd_demoted_for_session());
        assert!(p_to.take_need_gcd_force_demote());
        assert_eq!(
            r_to2.casting_transition.drive_mode,
            TrackingDriveMode::StepOnly
        );
        assert_eq!(r_to2.casting_transition.gate_phase, TurnGatePhase::Settled);
    }

    #[test]
    fn item841_pipeline_step_alternatives_continuity_rescue_end_to_end() {
        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5300,
            control: 5100,
            cp: 668,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let mut spec = damaged_waterway_component_preset(&profile);
        spec.specialist = true;
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 0);
        let obs_s53 = SynthesisObservation {
            window_open: true,
            step: Some(53),
            durability: Some(ValuePair::new(25, 60)),
            progress: Some(ValuePair::new(2740, spec.max_progress)),
            quality: Some(ValuePair::new(4000, spec.max_quality)),
            cp: Some(ValuePair::new(480, 668)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.96,
        };
        let r0 = pipeline
            .ingest_sample_with_duty_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_s53.clone(),
                &[],
                None,
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("open step 53");
        assert_eq!(r0.tracked_state.step, 53);

        // Two consecutive frames where raw step OCR regresses to 5 (clipped '4'),
        // while `step_alternatives` carries 54 (`prev_step + 1`).
        let obs_clipped_5 = SynthesisObservation {
            step: Some(5),
            durability: Some(ValuePair::new(15, 60)),
            quality: Some(ValuePair::new(4975, spec.max_quality)),
            cp: Some(ValuePair::new(462, 668)),
            ..obs_s53
        };
        let r1 = pipeline
            .ingest_sample_with_duty_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_clipped_5.clone(),
                &[54],
                None,
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_100,
                None,
            )
            .expect("clipped f1");
        assert_eq!(
            r1.tracked_state.step, 53,
            "1st frame must wait for 2-frame step_advance_streak"
        );

        let r2 = pipeline
            .ingest_sample_with_duty_and_step_alternatives(
                "mock",
                "FFXIV",
                obs_clipped_5,
                &[54],
                None,
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_200,
                None,
            )
            .expect("clipped f2");
        assert_eq!(
            r2.tracked_state.step, 54,
            "step_alternatives=[54] must rescue clipped step 5 -> 54 end-to-end in LiveCopilotPipeline"
        );
        assert_eq!(r2.tracked_state.durability, 15);
        assert_eq!(r2.tracked_state.quality, 4975);
    }

    #[test]
    fn item841_watchdog_force_demote_locks_real_hotbar_gcd_detector() {
        use vision::{ActionDispatch, HotbarGcdDetector, SkillDispatchTable};

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5300,
            control: 5100,
            cp: 668,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let mut spec = damaged_waterway_component_preset(&profile);
        spec.specialist = true;
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        // Construct a real HotbarGcdDetector with 4 visible in-frame slots and warm up its baseline.
        let mk_slot = |idx: u8| ActionDispatch::HotbarClick {
            bar: 0,
            slot: idx,
            projected_rect: ffprofile::PixelRect::new(
                100.0 + f32::from(idx) * 60.0,
                800.0,
                48.0,
                48.0,
            ),
        };
        let table = SkillDispatchTable::from_entries(
            DoHJob::Wvr,
            (1371, 1000),
            vec![
                (ExpertAction::BasicSynthesis, mk_slot(0)),
                (ExpertAction::CarefulSynthesis, mk_slot(1)),
                (ExpertAction::BasicTouch, mk_slot(2)),
                (ExpertAction::Veneration, mk_slot(3)),
            ],
        );
        let mut gcd_detector = Some(HotbarGcdDetector::from_dispatch_table(&table));
        let bright_frame =
            image::RgbaImage::from_pixel(1371, 1000, image::Rgba([210, 210, 210, 255]));
        let dim_frame = image::RgbaImage::from_pixel(1371, 1000, image::Rgba([70, 70, 70, 255]));
        let _ = gcd_detector
            .as_mut()
            .unwrap()
            .observe_frame(&bright_frame, Some(668));
        let g_warm = gcd_detector
            .as_mut()
            .unwrap()
            .observe_frame(&bright_frame, Some(668));
        assert!(g_warm.baseline_ready);
        assert!(!g_warm.gcd_active);

        let mk_obs = |step: u16, dur: u32, prog: u32| SynthesisObservation {
            window_open: true,
            step: Some(step),
            durability: Some(ValuePair::new(dur, 60)),
            progress: Some(ValuePair::new(prog, spec.max_progress)),
            quality: Some(ValuePair::new(0, spec.max_quality)),
            cp: Some(ValuePair::new(668, 668)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.96,
        };

        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 0);
        // Open craft in GcdDriven mode using live detector output.
        let g0 = gcd_detector
            .as_mut()
            .unwrap()
            .observe_frame(&bright_frame, Some(668));
        let _ = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                mk_obs(1, 60, 0),
                None,
                Some(g0),
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("open");
        runtime::sync_gcd_detector_with_pipeline(&mut pipeline, &mut gcd_detector);
        assert!(!gcd_detector.as_ref().unwrap().is_demoted());

        // Trigger 2 MissedGcdSync transitions (steps 1 -> 2 -> 3 while hotbar stays bright).
        for (step, dur, prog, t1, t2) in [
            (2u16, 50u32, 900u32, 1_200u64, 1_300u64),
            (3u16, 40u32, 1800u32, 1_600u64, 1_700u64),
        ] {
            for ts in [t1, t2] {
                let g = gcd_detector
                    .as_mut()
                    .unwrap()
                    .observe_frame(&bright_frame, Some(668));
                let _ = pipeline
                    .ingest_sample(
                        "mock",
                        "FFXIV",
                        mk_obs(step, dur, prog),
                        None,
                        Some(g),
                        2.0,
                        1.0,
                        (1371, 1000),
                        None,
                        SynthesisWindowRois::default(),
                        Some(true),
                        false,
                        None,
                        &worker_cfg,
                        None,
                        ts,
                        None,
                    )
                    .expect("miss step");
                runtime::sync_gcd_detector_with_pipeline(&mut pipeline, &mut gcd_detector);
            }
        }

        // Production sync helper MUST have called `det.force_demote()`.
        let det = gcd_detector.as_mut().unwrap();
        assert!(
            det.is_demoted(),
            "watchdog demotion must call HotbarGcdDetector::force_demote()"
        );
        // Subsequent frames (bright or dimmed) must permanently report baseline_ready == false & gcd_active == false.
        let g_after_bright = det.observe_frame(&bright_frame, Some(668));
        assert!(!g_after_bright.baseline_ready);
        assert!(!g_after_bright.gcd_active);
        let g_after_dim = det.observe_frame(&dim_frame, Some(668));
        assert!(!g_after_dim.baseline_ready);
        assert!(!g_after_dim.gcd_active);
    }

    #[test]
    fn item841_settled_inner_quiet_self_heals_with_low_non_iq_slot_confidence() {
        use std::cell::Cell;
        use vision::{BuffSlotLayout, CraftingBuffKind, ObservedBuffSlot, ObservedCraftingBuffs};

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5300,
            control: 5100,
            cp: 668,
            manipulation: true,
            heart_and_soul: true,
            quick_innovation: true,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        };
        let mut spec = damaged_waterway_component_preset(&profile);
        spec.specialist = true;
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: Some(spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        let mut pipeline = LiveCopilotPipeline::new(spec.clone(), 0);
        let solve_count = Cell::new(0usize);
        let on_solve = |_s: u16| solve_count.set(solve_count.get() + 1);

        let obs_iq4 = SynthesisObservation {
            window_open: true,
            step: Some(54),
            durability: Some(ValuePair::new(15, 60)),
            progress: Some(ValuePair::new(2740, spec.max_progress)),
            quality: Some(ValuePair::new(4975, spec.max_quality)),
            cp: Some(ValuePair::new(466, 668)),
            condition: Some(CraftCondition::Sturdy),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs {
                inner_quiet: 4,
                confidence: 0.94,
                ..Default::default()
            }),
            confidence: 0.96,
        };
        let r0 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_iq4.clone(),
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                Some(&on_solve),
            )
            .expect("open iq4");
        assert_eq!(r0.tracked_state.buffs.inner_quiet, 4);
        assert_eq!(solve_count.get(), 1);

        // Panel has an unrelated unrecognized buff slot (unrecognized_slots == 1, overall confidence == 0.42),
        // so `is_high_confidence()` is FALSE, while InnerQuiet 8 slot is confident (`has_confident_inner_quiet() == true`).
        let partial_iq8 = ObservedCraftingBuffs {
            inner_quiet: 8,
            unrecognized_slots: 1,
            confidence: 0.42,
            slots: vec![ObservedBuffSlot {
                row: 0,
                col: 0,
                kind: CraftingBuffKind::InnerQuiet,
                label_cn: "内静".to_string(),
                value: Some(8),
                name_score: 0.82,
                value_confidence: 0.80,
                layout: BuffSlotLayout::default_at(0, 0),
            }],
            ..Default::default()
        };
        assert!(!partial_iq8.is_high_confidence());
        assert!(partial_iq8.has_confident_inner_quiet());

        let obs_iq8 = SynthesisObservation {
            observed_buffs: Some(partial_iq8),
            ..obs_iq4
        };
        // Frame 1: debounced, stays at IQ 4 with 0 re-solves
        let r1 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_iq8.clone(),
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_100,
                Some(&on_solve),
            )
            .expect("iq8 f1");
        assert_eq!(r1.tracked_state.buffs.inner_quiet, 4);
        assert_eq!(solve_count.get(), 1);

        // Frame 2: 2-frame settled divergence confirmed -> self-heals IQ 4 -> 8 and re-solves!
        let r2 = pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_iq8,
                None,
                None,
                2.0,
                1.0,
                (1371, 1000),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &worker_cfg,
                None,
                1_200,
                Some(&on_solve),
            )
            .expect("iq8 f2");
        assert_eq!(
            r2.tracked_state.buffs.inner_quiet, 8,
            "confident InnerQuiet slot must self-heal in Settled even when unrelated buff slots lower panel confidence"
        );
        assert_eq!(solve_count.get(), 2);
    }

    #[test]
    fn item841_hidden_hotbar_excluded_from_gcd_and_overlay_highlight() {
        use vision::{ActionDispatch, HotbarGcdDetector, SkillDispatchTable};

        let visible_rect = ffprofile::PixelRect::new(200.0, 800.0, 48.0, 48.0);
        let hidden_rect = ffprofile::PixelRect::new(260.0, 800.0, 48.0, 48.0);
        let shortcut_vis = ffprofile::Shortcut {
            key: icexiv_data::dat::XivKeyCode(0x31), // '1'
            modifiers: icexiv_data::dat::KeyModifiers::default(),
        };
        let shortcut_hid = ffprofile::Shortcut {
            key: icexiv_data::dat::XivKeyCode(0x32), // '2'
            modifiers: icexiv_data::dat::KeyModifiers::default(),
        };

        let table = SkillDispatchTable::from_entries(
            DoHJob::Wvr,
            (1920, 1080),
            vec![
                (
                    ExpertAction::BasicSynthesis,
                    ActionDispatch::Keybind {
                        shortcut: shortcut_vis,
                        bar: 0,
                        slot: 0,
                        projected_rect: Some(visible_rect),
                    },
                ),
                (
                    ExpertAction::BasicTouch,
                    ActionDispatch::Keybind {
                        shortcut: shortcut_hid,
                        bar: 1,
                        slot: 0,
                        projected_rect: Some(hidden_rect),
                    },
                ),
            ],
        )
        .with_hotbar_hud_visibility(0, true)
        .with_hotbar_hud_visibility(1, false);

        // 1. HotbarGcdDetector excludes hidden hotbar 1 and keeps visible hotbar 0.
        let det = HotbarGcdDetector::from_dispatch_table(&table);
        assert_eq!(det.slot_count(), 1);
        assert!(det.slots().all(|s| s.bar == 0));

        // 2. Helper UI keybind/overlay resolver preserves keybind label on hidden bar
        //    but suppresses its projected overlay highlight rect!
        let (kb_vis, rect_vis) =
            state::resolve_action_keybind_and_rect(ExpertAction::BasicSynthesis, Some(&table));
        assert!(kb_vis.is_some());
        assert_eq!(rect_vis, Some(visible_rect));

        let (kb_hid, rect_hid) =
            state::resolve_action_keybind_and_rect(ExpertAction::BasicTouch, Some(&table));
        assert!(kb_hid.is_some());
        assert_eq!(
            rect_hid, None,
            "hidden hotbar keybind must keep keybind label but suppress overlay highlight rect"
        );
    }

    #[test]
    fn default_rl_solver_budget_is_20ms_1t() {
        assert_eq!(runtime::DEFAULT_RL_SOLVER_BUDGET_MS, 20);
        assert_eq!(runtime::DEFAULT_HEURISTIC_SOLVER_BUDGET_MS, 180);
        assert_eq!(runtime::DEFAULT_SOLVER_THREADS, 1);

        let state = AppState::audit_live_state(false, false);
        assert!((state.live.solve_elapsed_ms - 19.8).abs() < 0.01);
        assert_eq!(state.live.solve_elapsed_us, 19_800);
        assert_eq!(state.live.simulations, 2_160);
        let visits_sum: u64 = state.live.recommendations.iter().map(|r| r.visits).sum();
        assert!(
            visits_sum <= state.live.simulations,
            "audit recommendation visits ({visits_sum}) must not exceed simulations ({})",
            state.live.simulations
        );
        let preview_parsed: telemetry::CraftTelemetryReportV1 =
            serde_json::from_str(&state.telemetry_preview_json()).expect("parse preview");
        assert_eq!(preview_parsed.solver.threads, 1);

        state.model_store.clear();
        let heur_info = state.telemetry_solver_info();
        assert_eq!(heur_info.budget_ms, 180);
        assert_eq!(heur_info.threads, 1);
    }

    #[test]
    fn control_dat_restores_hotbar_highlight_preview_gamepad_notice_and_side_fixes() {
        use ffprofile::{ControlDat, ControlMode, GeometryCalibration};
        use icexiv_data::dat::{
            AddonAnchor, AddonData, CommonDat, FfxivCfg, HotbarData, KeybindData,
        };
        use overlay::{Color, OverlayPrimitive, StrokeStyle};
        use overlay_builders::{LAYER_ADDON_LAYOUT, LAYER_HOTBAR_HIGHLIGHT, LAYER_KEY_READINGS};

        let mk_entry = |name: &str, x_pct: f32, y_pct: f32, w: u16, h: u16, flags: u32, vis: u8| {
            let mut b = [0u8; 32];
            b[0..4].copy_from_slice(&icexiv_data::dat::addon::addon_name_crc(name).to_le_bytes());
            b[4..8].copy_from_slice(&x_pct.to_le_bytes());
            b[8..12].copy_from_slice(&y_pct.to_le_bytes());
            b[12..16].copy_from_slice(&1.0f32.to_le_bytes());
            b[16..20].copy_from_slice(&flags.to_le_bytes());
            b[20..22].copy_from_slice(&w.to_le_bytes());
            b[22..24].copy_from_slice(&h.to_le_bytes());
            b[24] = AddonAnchor::Center as u8;
            b[25] = vis;
            b[27] = 255;
            b
        };

        // Simulate a player who NEVER switched HUD layouts: ALL default_entries have vis = 0
        // except stale _ActionBar07 vis = 1 (which CONTROL0.DAT hides!).
        let entries = [
            mk_entry("Synthesis", 50.0, 35.0, 476, 379, 0, 0),
            mk_entry("_ActionContents", 75.0, 58.0, 180, 120, 0, 0),
            mk_entry("_ParameterWidget", 50.0, 74.0, 512, 44, 0, 0),
            mk_entry("_Exp", 50.0, 96.0, 486, 44, 0, 0),
            mk_entry("_ActionBar", 50.0, 88.0, 624, 72, 0x0100, 0),
            mk_entry("_ActionBar01", 50.0, 82.0, 624, 72, 0x0100, 0),
            mk_entry("_ActionBar02", 50.0, 76.0, 624, 72, 0x0100, 0),
            mk_entry("_ActionBar07", 80.0, 82.0, 624, 72, 0x0100, 1),
        ];
        let mut raw_addon = vec![0u8; 0x70];
        raw_addon[16..20].copy_from_slice(b"ADDN");
        raw_addon[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for e in &entries {
            raw_addon.extend_from_slice(e);
        }
        let addon = AddonData::parse(&raw_addon).expect("addon");

        // Build synthetic HOTBAR.DAT with BasicSynthesis on bar 0 slot 0 & BasicTouch on bar 7 slot 0
        let (t_syn, id_syn) =
            vision::action_binding_id(DoHJob::Wvr, ExpertAction::BasicSynthesis).unwrap();
        let (t_touch, id_touch) =
            vision::action_binding_id(DoHJob::Wvr, ExpertAction::BasicTouch).unwrap();
        let hb_entries = [
            (id_syn, DoHJob::Wvr.class_job_id(), 0u8, 0u8, t_syn),
            (id_touch, DoHJob::Wvr.class_job_id(), 7u8, 0u8, t_touch),
        ];
        let hb_payload_len = hb_entries.len() * 8;
        let mut hb_raw = Vec::with_capacity(16 + hb_payload_len);
        hb_raw.extend_from_slice(&0x0004_0002u32.to_le_bytes());
        hb_raw.extend_from_slice(&(hb_payload_len as u32).to_le_bytes());
        hb_raw.extend_from_slice(&(hb_payload_len as u32).to_le_bytes());
        hb_raw.extend_from_slice(&0u32.to_le_bytes());
        for &(cmd_id, class_job_id, hb_id, slot_id, cmd_type) in &hb_entries {
            let mut slot = [0u8; 8];
            slot[0..4].copy_from_slice(&cmd_id.to_le_bytes());
            slot[4] = class_job_id;
            slot[5] = hb_id;
            slot[6] = slot_id;
            slot[7] = cmd_type.to_raw();
            for b in &mut slot {
                *b ^= 0x31;
            }
            hb_raw.extend_from_slice(&slot);
        }
        let hotbar = HotbarData::parse(&hb_raw).expect("hotbar");

        // Build synthetic KEYBIND.DAT binding HOTBAR_1_1='1' and HOTBAR_8_1='2'
        let mut kb_plain = Vec::new();
        for &(name, val) in &[
            ("HOTBAR_1_1", "31.00,00.00,"),
            ("HOTBAR_8_1", "32.00,00.00,"),
        ] {
            kb_plain.push(b'T');
            kb_plain.extend_from_slice(&((name.len() + 1) as u16).to_le_bytes());
            kb_plain.extend_from_slice(name.as_bytes());
            kb_plain.push(0);
            kb_plain.push(b'C');
            kb_plain.extend_from_slice(&((val.len() + 1) as u16).to_le_bytes());
            kb_plain.extend_from_slice(val.as_bytes());
            kb_plain.push(0);
        }
        let mut kb_raw = Vec::with_capacity(17 + kb_plain.len());
        kb_raw.extend_from_slice(&0x0065_0003u32.to_le_bytes());
        kb_raw.extend_from_slice(&0x6000u32.to_le_bytes());
        kb_raw.extend_from_slice(&(kb_plain.len() as u32).to_le_bytes());
        kb_raw.extend_from_slice(&0u32.to_le_bytes());
        kb_raw.push(0xFF);
        for b in kb_plain {
            kb_raw.push(b ^ 0x73);
        }
        let keybind = KeybindData::parse(&kb_raw).expect("keybind");

        let cfg = FfxivCfg::parse(
            "UiBaseScale\t2\nUiHighScale\t1\nScreenWidth\t2560\nScreenHeight\t1440\nScreenMode\t2\n",
        )
        .expect("cfg");
        let common = CommonDat::parse("HotbarCommon01\t0\nHotbarCommon08\t0\n").expect("common");

        let mut snap = ffprofile::FfxivProfileSnapshot {
            config_dir: PathBuf::from("mock"),
            character_dir: PathBuf::from("mock/FFXIV_CHR_ZERO_VIS"),
            character_id: "FFXIV_CHR_ZERO_VIS".to_string(),
            cfg,
            common,
            hotbar,
            keybind,
            addon,
            control_mode: ControlMode::KeyboardMouse,
            control0: Some(ControlDat {
                hotbar_disp: Some(0b00_0000_0111), // bars 1/2/3 visible, bar 8 hidden!
                chara_param_disp: Some(true),
                exp_disp: Some(true),
            }),
            control1: Some(ControlDat {
                hotbar_disp: Some(0),
                chara_param_disp: Some(true),
                exp_disp: Some(true),
            }),
            gearset: None,
            file_timestamps: Default::default(),
            loaded_at: std::time::SystemTime::now(),
        };

        // 1. Virtual HUD preview includes HB1/HB2/HB3, ParameterWidget, and excludes bar 8 & removed _Exp
        let (_, obstacles, loaded) = overlay_builders::collect_virtual_hud_elements(
            Some(&snap),
            (3840, 2160),
            &GeometryCalibration::default(),
            1.0,
            None,
            false,
            false,
        );
        assert!(loaded);
        let labels: Vec<&str> = obstacles.iter().map(|o| o.label.as_str()).collect();
        assert!(
            labels.contains(&"HB1"),
            "HB1 must appear in preview: {labels:?}"
        );
        assert!(
            labels.contains(&"HB2"),
            "HB2 must appear in preview: {labels:?}"
        );
        assert!(
            labels.contains(&"HB3"),
            "HB3 must appear in preview: {labels:?}"
        );
        assert!(
            !labels.contains(&"HB8"),
            "hidden HB8 must not appear: {labels:?}"
        );
        assert!(labels.contains(&"参数栏"));
        assert!(!labels.contains(&"经验条"));

        // Hiding CharaParamDisp removes 参数栏 from virtual preview
        snap.control0 = Some(ControlDat {
            hotbar_disp: Some(0b00_0000_0111),
            chara_param_disp: Some(false),
            exp_disp: Some(false),
        });
        let (_, obstacles_hidden_hud, _) = overlay_builders::collect_virtual_hud_elements(
            Some(&snap),
            (3840, 2160),
            &GeometryCalibration::default(),
            1.0,
            None,
            false,
            false,
        );
        let hidden_labels: Vec<&str> = obstacles_hidden_hud
            .iter()
            .map(|o| o.label.as_str())
            .collect();
        assert!(!hidden_labels.contains(&"参数栏"));
        assert!(!hidden_labels.contains(&"经验条"));

        // Restore CharaParamDisp & ExpDisp = true
        snap.control0 = Some(ControlDat {
            hotbar_disp: Some(0b00_0000_0111),
            chara_param_disp: Some(true),
            exp_disp: Some(true),
        });

        // 2. Concise mode overlay emits LAYER_HOTBAR_HIGHLIGHT for BasicSynthesis on bar 0 (vis=0 in ADDON.DAT!)
        let mut state = AppState::audit_live_state(false, false);
        state.config.selected_job = DoHJob::Wvr;
        state.config.overlay_preset = crate::config::OverlayPresetMode::Clean;
        state.config.overlay_layers =
            crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Clean);
        state.dat_snapshot = Some(snap.clone());
        state.live.frame_size = Some((3840, 2160));
        state.live.is_crafting = true;
        state.live.cosmic_steady_hand_charges = 1;
        state.live.cosmic_steady_hand_max_charges = 1;
        state.live.last_observation = Some(vision::SynthesisObservation {
            window_open: true,
            ..Default::default()
        });
        state.live.recommendations[0].action = ExpertAction::BasicSynthesis;
        state.live.recommendations[0].name_cn = "制作".to_string();
        state.live.recommendations[1].action = ExpertAction::BasicTouch;
        state.live.recommendations[1].name_cn = "加工".to_string();
        state.refresh_recommendation_keybinds();
        state.rebuild_dat_diagnostics();

        // Live resolution 3840x2160 overrides stale FFXIV.cfg 2560x1440 in summary
        assert!(
            state.dat_status_summary.contains("3840×2160"),
            "summary must show live connected resolution 3840×2160, got: {}",
            state.dat_status_summary
        );
        assert!(
            !state.dat_status_summary.contains("2560×1440"),
            "summary must not display stale windowed 2560×1440 when live 4K frame is connected"
        );

        assert!(
            state.live.recommendations[0].hotbar_slot_rect.is_some(),
            "visible bar 0 must keep highlight rect even when ADDON.DAT vis==0"
        );
        assert!(
            state.live.recommendations[1].hotbar_slot_rect.is_none(),
            "bar 7 hidden in CONTROL0.DAT must suppress highlight rect even when ADDON.DAT vis==1"
        );

        let concise_scene = state.build_live_overlay_scene();
        assert!(
            concise_scene
                .items
                .iter()
                .any(|item| item.layer == LAYER_HOTBAR_HIGHLIGHT),
            "Concise overlay scene must emit LAYER_HOTBAR_HIGHLIGHT when CONTROL0.DAT shows hotbar"
        );

        // 3. In concise mode when duty action is NOT recommended, `特殊1` uses restrained dashed neutral style
        let has_muted_duty_rect = concise_scene.items.iter().any(|item| {
            item.layer == LAYER_KEY_READINGS
                && matches!(
                    item.primitive,
                    OverlayPrimitive::Rect {
                        stroke: Some((col, _, StrokeStyle::Dashed { .. })),
                        ..
                    } if col.r == 148 && col.g == 163 && col.b == 184
                )
        });
        assert!(
            has_muted_duty_rect,
            "non-recommended 特殊1 in concise mode must use restrained muted dashed style instead of bright amber"
        );

        // When recommended as Top-1, `特殊1` switches to amber solid stroke
        state.live.recommendations[0].action = ExpertAction::StellarSteadyHand;
        let rec_duty_scene = state.build_live_overlay_scene();
        let has_amber_duty_rect = rec_duty_scene.items.iter().any(|item| {
            item.layer == LAYER_KEY_READINGS
                && matches!(
                    item.primitive,
                    OverlayPrimitive::Rect {
                        stroke: Some((col, _, StrokeStyle::Solid)),
                        ..
                    } if col.r == Color::AMBER.r && col.g == Color::AMBER.g && col.b == Color::AMBER.b
                )
        });
        assert!(
            has_amber_duty_rect,
            "recommended 特殊1 must highlight with amber solid stroke"
        );

        // 4. Debug overlay places HB1 label inside bar_rect (y >= bar_rect.y) rather than -19px above
        let debug_scene = overlay_builders::build_addon_layout_scene_with_visibility(
            &snap,
            DoHJob::Wvr,
            (3840, 2160),
            &GeometryCalibration::default(),
            1.0,
            None,
            (0.0, 0.0),
            overlay_builders::DebugOverlayWindowVisibility::default(),
        );
        let proj = ffprofile::AddonGeometryProjector::new(
            &snap.addon,
            &snap.cfg,
            (3840, 2160),
            GeometryCalibration::default(),
        );
        let hb1_rect = proj.project_entry(snap.addon.action_bar(0).unwrap());
        let hb1_label_y = debug_scene
            .items
            .iter()
            .find_map(|item| match &item.primitive {
                OverlayPrimitive::Label { text, y, .. }
                    if item.layer == LAYER_ADDON_LAYOUT && text.starts_with("HB1 ") =>
                {
                    Some(*y)
                }
                _ => None,
            })
            .expect("HB1 debug label");
        assert!(
            hb1_label_y >= hb1_rect.y && hb1_label_y <= hb1_rect.y + 8.0,
            "HB1 label y ({hb1_label_y}) must sit inside bar_rect top ({})",
            hb1_rect.y
        );

        // 5. Gamepad mode (PadMode == 1) triggers clean warning banner in both Live and Settings -> 游戏与目录
        let mut kb_home = AppState::audit_live_idle_state(false);
        kb_home.dat_snapshot = Some(snap.clone());
        assert!(!kb_home.is_ffxiv_gamepad_mode());
        let (_, kb_out) = render_audit::render_state_to_image(&mut kb_home, 1180, 820);
        assert!(
            render_audit::collect_text_shapes(&kb_out)
                .iter()
                .all(|t| !t.text.contains("手柄模式")),
            "PadMode=0 must not render gamepad mode notice"
        );

        let mut pad_snap = snap;
        pad_snap.control_mode = ControlMode::Gamepad;

        let mut pad_home = AppState::audit_live_idle_state(false);
        pad_home.dat_snapshot = Some(pad_snap.clone());
        assert!(pad_home.is_ffxiv_gamepad_mode());
        let (_, pad_home_out) = render_audit::render_state_to_image(&mut pad_home, 1180, 820);
        let pad_home_texts = render_audit::collect_text_shapes(&pad_home_out);
        assert!(
            pad_home_texts
                .iter()
                .any(|t| t.text.contains("当前角色为手柄模式")),
            "PadMode=1 must render gamepad notice on Live page"
        );

        let mut pad_settings = AppState::audit_settings_state(false);
        pad_settings.settings_tab = crate::state::SettingsTab::Game;
        pad_settings.dat_snapshot = Some(pad_snap);
        let (_, pad_set_out) = render_audit::render_state_to_image(&mut pad_settings, 1180, 960);
        let pad_set_texts = render_audit::collect_text_shapes(&pad_set_out);
        assert!(
            pad_set_texts
                .iter()
                .any(|t| t.text.contains("当前角色为手柄模式")),
            "PadMode=1 must render gamepad notice in Settings -> 游戏与目录"
        );
        assert!(
            pad_set_texts
                .iter()
                .any(|t| t.text.contains("手柄十字热键栏")),
            "Settings gamepad notice must explain cross hotbar / KB+M scope"
        );
    }

    #[test]
    fn issue1_gearset_mainhand_ui_states_zero_overlap_and_zero_layout_shift() {
        use crate::config::GoodMultiplierOverride;

        let check_no_overlap =
            |label: &str, texts: &[render_audit::CollectedText], w: u32, h: u32| {
                for t in texts {
                    assert!(
                        t.rect.max.x <= w as f32 + 2.0 && t.rect.max.y <= h as f32 + 2.0,
                        "{label}: out-of-bounds text {:?} rect={:?} ({w}x{h})",
                        t.text,
                        t.rect
                    );
                    assert!(
                        !t.text.contains("辉煌"),
                        "{label}: stale CN term 辉煌 must be replaced with 卓越: {:?}",
                        t.text
                    );
                }
                for (i, a) in texts.iter().enumerate() {
                    for b in &texts[(i + 1)..] {
                        let ra = a.rect.shrink(1.0);
                        let rb = b.rect.shrink(1.0);
                        if ra.is_positive() && rb.is_positive() && ra.intersects(rb) {
                            panic!(
                                "{label}: text overlap between {:?} ({:?}) and {:?} ({:?})",
                                a.text, a.rect, b.text, b.rect
                            );
                        }
                    }
                }
            };

        // Compare vertical baseline of the stats row across synced 1.75× / 1.50× / unsynced / manual / in-craft
        // to prove strictly 0.0px vertical layout shift.
        for (w, h) in [(1180u32, 820u32), (800u32, 640u32)] {
            let mut baseline_stats_y: Option<f32> = None;
            for (label, setup, expected_needles) in [
                ("auto-175", 0u8, vec!["超空间缝针", "自动识别", "1.75×"]),
                ("auto-150", 1u8, vec!["卓越缝针", "自动识别", "1.50×"]),
                ("unsynced", 2u8, vec!["请保存当前套装", "1.50×"]),
                (
                    "manual-override",
                    3u8,
                    vec!["超空间缝针", "手动覆盖", "1.50×"],
                ),
                ("in-craft-fallback", 4u8, vec!["局内检测", "1.75×"]),
            ] {
                let mut s = AppState::audit_live_state(false, false);
                s.auto_splendorous_jobs.clear();
                s.config.active_profile_mut().splendorous_good_bonus = false;
                match setup {
                    0 => s.attach_synthetic_gearset(DoHJob::Wvr, 49_153, false, false),
                    1 => s.attach_synthetic_gearset(DoHJob::Wvr, 38_720, false, false),
                    2 => s.attach_synthetic_gearset(DoHJob::Wvr, 49_153, true, false),
                    3 => {
                        s.attach_synthetic_gearset(DoHJob::Wvr, 49_153, false, false);
                        s.update(Message::SetGoodMultiplierOverride(
                            GoodMultiplierOverride::Force150,
                        ));
                    }
                    _ => {
                        if let Some(ref mut snap) = s.dat_snapshot {
                            snap.gearset = None;
                        }
                        s.auto_splendorous_jobs.insert(DoHJob::Wvr);
                    }
                }
                let (_, out) = render_audit::render_state_to_image(&mut s, w, h);
                let texts = render_audit::collect_text_shapes(&out);
                check_no_overlap(&format!("{label}-{w}x{h}"), &texts, w, h);
                for needle in expected_needles {
                    assert!(
                        texts.iter().any(|t| t.text == needle),
                        "{label}-{w}x{h}: missing expected text '{needle}' in {:?}",
                        texts.iter().map(|t| &t.text).collect::<Vec<_>>()
                    );
                }
                let stats_y = texts
                    .iter()
                    .find(|t| t.text.starts_with("作业 5634"))
                    .map(|t| t.rect.min.y)
                    .expect("stats row");
                if let Some(prev_y) = baseline_stats_y {
                    assert!(
                        (stats_y - prev_y).abs() <= 0.5,
                        "{label}-{w}x{h}: layout shift detected (stats_y={stats_y}, prev_y={prev_y})"
                    );
                } else {
                    baseline_stats_y = Some(stats_y);
                }
            }
        }
    }

    #[test]
    fn ghost_unidentified_frame_from_idle_suppresses_hud_and_stale_sparkline() {
        use craft_session::SessionPhase;
        let mut state = AppState::new_isolated(None);
        state.live.monitoring = true;
        state.live.window_connected = true;
        state.config.overlay_hide_when_idle = true;

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let init_spec = damaged_waterway_component_preset(&profile);
        let mut pipeline = LiveCopilotPipeline::new(init_spec.clone(), 0);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        // 1. Complete a real craft so `state.live_points` is populated, then close window back to Idle.
        let obs_step1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let p1 = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                obs_step1,
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                1_000,
                None,
            )
            .expect("step 1");
        assert!(p1.recipe_identified);
        state.apply_runtime_sample(p1);
        assert!(state.live.is_crafting);
        assert!(!state.live_points.is_empty());

        // Close window cleanly back to Idle (Staging -> Idle after 3 closed frames).
        let closed_obs = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };
        for i in 0..3 {
            let p_closed = pipeline
                .ingest_sample(
                    "test",
                    "FFXIV",
                    closed_obs.clone(),
                    None,
                    None,
                    4.0,
                    2.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &worker_cfg,
                    None,
                    2_000 + i * 250,
                    None,
                )
                .expect("closed frame");
            state.apply_runtime_sample(p_closed);
        }
        assert!(!state.live.is_crafting);
        assert_eq!(state.live.session_phase, SessionPhase::Idle);
        assert!(
            !state.live_points.is_empty(),
            "previous craft live_points remain available for main-window chart"
        );

        // 2. Inject ghost frame (window_open=true, dur=None, prog=None, quality=86/9, step=16) from Idle.
        let ghost_obs = SynthesisObservation {
            window_open: true,
            step: Some(16),
            durability: None,
            progress: None,
            quality: Some(ValuePair::new(86, 9)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Poor),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.65,
        };
        let p_ghost = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                ghost_obs,
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                5_000,
                None,
            )
            .expect("ghost frame");
        assert!(!p_ghost.recipe_identified);
        state.apply_runtime_sample(p_ghost);

        assert!(
            !state.live.is_crafting,
            "unidentified ghost observation lacking dur & prog MUST NOT flip is_crafting=true"
        );
        assert!(!state.live.recipe_identified);

        let hud_ghost = state.build_overlay_hud_snapshot();
        assert!(!hud_ghost.is_crafting);
        assert!(!hud_ghost.dat_loaded);
        assert!(
            hud_ghost.sparkline.is_none(),
            "ghost/idle HUD snapshot MUST NOT emit stale previous-craft sparkline"
        );
        // Without a loaded FFXIV .DAT directory, Idle only emits the compact no-DAT guidance pill,
        // NEVER an active crafting「等待求解…」HUD strip or stale sparkline.
        let scene_ghost_no_dat = crate::overlay_builders::build_expert_copilot_scene(&hud_ghost);
        for item in &scene_ghost_no_dat.items {
            if let overlay::OverlayPrimitive::HudStrip {
                action_name,
                height,
                sparkline,
                ..
            } = &item.primitive
            {
                assert_eq!(
                    action_name, "未配置 FF14 目录",
                    "ghost observation from Idle without DAT may only show the idle no-DAT guidance pill, got '{action_name}'"
                );
                assert!(*height <= 40.0);
                assert!(sparkline.is_none());
            }
        }
        // With FFXIV .DAT loaded (real configured user), overlay_hide_when_idle suppresses all HudStrip primitives.
        let mut hud_ghost_with_dat = hud_ghost;
        hud_ghost_with_dat.dat_loaded = true;
        let scene_ghost_with_dat =
            crate::overlay_builders::build_expert_copilot_scene(&hud_ghost_with_dat);
        assert!(
            !scene_ghost_with_dat
                .items
                .iter()
                .any(|item| matches!(&item.primitive, overlay::OverlayPrimitive::HudStrip { .. })),
            "ghost observation from Idle with DAT loaded MUST NOT pop up floating「等待求解…」HUD strip"
        );

        // 3. Even when an unidentified frame DOES carry a progress limit (so is_crafting=true, recipe_identified=false),
        //    the HUD snapshot MUST STILL suppress stale previous-craft sparkline.
        let unid_with_prog = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: None,
            progress: Some(ValuePair::new(0, 99999)),
            quality: Some(ValuePair::new(0, 88888)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.90,
        };
        let p_unid = pipeline
            .ingest_sample(
                "test",
                "FFXIV",
                unid_with_prog,
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                6_000,
                None,
            )
            .expect("unidentified with progress");
        assert!(!p_unid.recipe_identified);
        state.apply_runtime_sample(p_unid);
        assert!(state.live.is_crafting);
        assert!(!state.live.recipe_identified);
        let hud_unid = state.build_overlay_hud_snapshot();
        assert!(
            hud_unid.sparkline.is_none(),
            "unidentified craft HUD MUST NEVER attach previous craft live_points as sparkline"
        );
    }

    #[test]
    fn suspended_and_close_debounce_ignore_incomplete_frames_and_still_timeout_to_idle() {
        use craft_session::SessionPhase;
        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let init_spec = damaged_waterway_component_preset(&profile);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        let make_active_pipeline = |start_ts: u64| -> LiveCopilotPipeline {
            let mut pipeline = LiveCopilotPipeline::new(init_spec.clone(), 0);
            let obs1 = SynthesisObservation {
                window_open: true,
                step: Some(1),
                durability: Some(ValuePair::new(60, 60)),
                progress: Some(ValuePair::new(0, 11250)),
                quality: Some(ValuePair::new(0, 31520)),
                cp: Some(ValuePair::new(764, 764)),
                condition: Some(CraftCondition::Normal),
                crafter_level: Some(100),
                observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
                confidence: 0.99,
            };
            let _ = pipeline
                .ingest_sample(
                    "test",
                    "FFXIV",
                    obs1,
                    None,
                    None,
                    4.0,
                    2.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &worker_cfg,
                    None,
                    start_ts,
                    None,
                )
                .expect("step 1");

            // Advance to step 2 (2 consecutive frames in StepOnly mode) -> Active
            let obs2 = SynthesisObservation {
                window_open: true,
                step: Some(2),
                durability: Some(ValuePair::new(50, 60)),
                progress: Some(ValuePair::new(1500, 11250)),
                quality: Some(ValuePair::new(0, 31520)),
                cp: Some(ValuePair::new(758, 764)),
                condition: Some(CraftCondition::Normal),
                crafter_level: Some(100),
                observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
                confidence: 0.99,
            };
            let mut last_phase = SessionPhase::Idle;
            for dt in [250u64, 500] {
                let p = pipeline
                    .ingest_sample(
                        "test",
                        "FFXIV",
                        obs2.clone(),
                        None,
                        None,
                        4.0,
                        2.0,
                        (1920, 1080),
                        None,
                        SynthesisWindowRois::default(),
                        Some(true),
                        false,
                        None,
                        &worker_cfg,
                        None,
                        start_ts + dt,
                        None,
                    )
                    .expect("step 2");
                last_phase = p.session_snapshot.phase;
            }
            assert_eq!(last_phase, SessionPhase::Crafting);
            pipeline
        };

        let bogus_incomplete = SynthesisObservation {
            window_open: true,
            step: Some(16),
            durability: None,
            progress: None,
            quality: Some(ValuePair::new(86, 9)),
            cp: Some(ValuePair::new(758, 764)),
            condition: Some(CraftCondition::Poor),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.65,
        };
        let closed_obs = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };

        // Case A: Suspended + periodic bogus `dur=None, prog=None` frames + closed frames past 10s (30s/60s):
        // Guard P1 MUST keep suppressing bogus frames without flashing HUD open, and Suspended MUST
        // persist indefinitely (zero 10s Aborted timeout) until explicit disconnect!
        let mut p_a = make_active_pipeline(1_000);
        let p_susp = p_a
            .ingest_sample(
                "test",
                "FFXIV",
                closed_obs.clone(),
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                10_000,
                None,
            )
            .expect("enter suspended");
        assert_eq!(p_susp.session_snapshot.phase, SessionPhase::Suspended);

        for ts in [12_000u64, 14_000, 16_000, 18_000, 35_000, 70_000] {
            let p_bogus = p_a
                .ingest_sample(
                    "test",
                    "FFXIV",
                    bogus_incomplete.clone(),
                    None,
                    None,
                    4.0,
                    2.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &worker_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("bogus frame in suspended");
            assert_eq!(
                p_bogus.session_snapshot.phase,
                SessionPhase::Suspended,
                "incomplete frame at ts={ts} must NOT resume Suspended to Active or time out"
            );
            assert!(
                !p_bogus.observation.window_open,
                "suppressed incomplete frame must not flash HUD open"
            );
            assert!(p_bogus.persist_ops.is_empty());
        }

        let p_still_susp = p_a
            .ingest_sample(
                "test",
                "FFXIV",
                closed_obs.clone(),
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                75_000,
                None,
            )
            .expect("closed frame past 60s");
        assert_eq!(
            p_still_susp.session_snapshot.phase,
            SessionPhase::Suspended,
            "Suspended must persist past 10s/60s occlusion without Aborted timeout"
        );
        assert!(p_still_susp.finished_session.is_none());

        // Explicit disconnect cleanly finalizes Suspended -> Idle (Aborted)
        let tr_disc = p_a.disconnect(76_000);
        assert_eq!(tr_disc.snapshot.phase, SessionPhase::Idle);
        assert!(matches!(
            tr_disc.snapshot.finished_session,
            Some((CraftSessionOutcome::AbortedOrUnknown, _))
        ));

        // Case B: While Suspended > 10s, AppState overlay HUD stays hidden with zero stale sparkline
        let mut p_b = make_active_pipeline(1_000);
        let mut app_state = AppState::new_isolated(None);
        app_state.live.monitoring = true;
        app_state.live.window_connected = true;
        app_state.config.overlay_hide_when_idle = true;
        let p_susp_b = p_b
            .ingest_sample(
                "test",
                "FFXIV",
                closed_obs.clone(),
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                30_000,
                None,
            )
            .expect("enter suspended B");
        assert_eq!(p_susp_b.session_snapshot.phase, SessionPhase::Suspended);
        app_state.apply_runtime_sample(p_susp_b);
        let hud_susp = app_state.build_overlay_hud_snapshot();
        assert!(!hud_susp.is_crafting);
        assert!(hud_susp.recommendations.is_empty());
        assert!(
            hud_susp.sparkline.is_none(),
            "overlay HUD must stay hidden with zero stale sparkline while Suspended"
        );
        for ts in [32_000u64, 45_000, 90_000] {
            let p = p_b
                .ingest_sample(
                    "test",
                    "FFXIV",
                    bogus_incomplete.clone(),
                    None,
                    None,
                    4.0,
                    2.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &worker_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("bogus frame B");
            assert_eq!(p.session_snapshot.phase, SessionPhase::Suspended);
            assert!(!p.observation.window_open);
            app_state.apply_runtime_sample(p);
            let hud_bg = app_state.build_overlay_hud_snapshot();
            assert!(!hud_bg.is_crafting);
            assert!(hud_bg.sparkline.is_none());
        }

        // Case C: Staging with closed_streak == 1 ignores bogus `dur=None, prog=None` frames without resetting debounce
        let mut p_c = LiveCopilotPipeline::new(init_spec, 0);
        let obs1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(60, 60)),
            progress: Some(ValuePair::new(0, 11250)),
            quality: Some(ValuePair::new(0, 31520)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let p_stg = p_c
            .ingest_sample(
                "test",
                "FFXIV",
                obs1,
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                None,
                50_000,
                None,
            )
            .expect("enter staging");
        assert_eq!(p_stg.session_snapshot.phase, SessionPhase::Crafting);
        assert!(!p_stg.session_snapshot.has_started);

        // 1 closed frame -> closed_streak = 1
        let p_c1 = p_c
            .ingest_sample(
                "test",
                "FFXIV",
                closed_obs.clone(),
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                50_250,
                None,
            )
            .expect("staging closed 1");
        assert_eq!(p_c1.session_snapshot.phase, SessionPhase::Crafting);
        assert!(!p_c1.session_snapshot.has_started);

        // 2 bogus incomplete frames must NOT promote Staging -> Active or reset closed_streak
        for ts in [50_500u64, 50_750] {
            let p_bg = p_c
                .ingest_sample(
                    "test",
                    "FFXIV",
                    bogus_incomplete.clone(),
                    None,
                    None,
                    4.0,
                    2.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &worker_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("bogus in staging");
            assert_eq!(p_bg.session_snapshot.phase, SessionPhase::Crafting);
            assert!(!p_bg.session_snapshot.has_started);
        }

        // Only 2 more closed frames needed to reach total 3 -> Idle
        let p_c2 = p_c
            .ingest_sample(
                "test",
                "FFXIV",
                closed_obs.clone(),
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                51_000,
                None,
            )
            .expect("staging closed 2");
        assert_eq!(p_c2.session_snapshot.phase, SessionPhase::Crafting);
        assert!(!p_c2.session_snapshot.has_started);

        let p_c3 = p_c
            .ingest_sample(
                "test",
                "FFXIV",
                closed_obs,
                None,
                None,
                4.0,
                2.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                None,
                false,
                None,
                &worker_cfg,
                None,
                51_250,
                None,
            )
            .expect("staging closed 3");
        assert_eq!(
            p_c3.session_snapshot.phase,
            SessionPhase::Idle,
            "Staging closed_streak must NOT be reset by incomplete frames"
        );
    }

    struct ScopedTestTempDir(PathBuf);

    impl ScopedTestTempDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "icexiv-craft-helper-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create isolated test temp dir");
            Self(dir)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for ScopedTestTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn changelog_unread_dot_fresh_install_upgrade_ack_and_persistence() {
        let mk_id = |ver: &str, commit: Option<&str>| {
            BuildIdentity::from_metadata(ver, commit, Some("stable"), None, None, false, None, None)
        };

        // 1. Fresh first-time install (no config.json on disk):
        //    must initialize `last_seen_changelog_version` to current version -> NO false red dot,
        //    and persist baseline so future upgrades ARE detected.
        let tmp_fresh = ScopedTestTempDir::new("cl-fresh");
        let cfg_fresh = tmp_fresh.path().join("config.json");
        assert!(!cfg_fresh.exists());

        let state_v011 =
            AppState::new_with_config_path_for_test(cfg_fresh.clone(), mk_id("0.1.1", None), None);
        assert!(
            !state_v011.has_unread_changelog(),
            "fresh install must not show spurious unread changelog red dot"
        );
        assert_eq!(
            state_v011.config.last_seen_changelog_version.as_deref(),
            Some("0.1.1")
        );
        assert!(
            cfg_fresh.exists(),
            "fresh install should persist initialized last_seen_changelog_version baseline"
        );
        let reloaded_fresh = crate::config::AppConfig::load_from(&cfg_fresh);
        assert_eq!(
            reloaded_fresh.last_seen_changelog_version.as_deref(),
            Some("0.1.1")
        );

        // Relaunch same version -> still NO red dot
        let relaunched_v011 =
            AppState::new_with_config_path_for_test(cfg_fresh.clone(), mk_id("0.1.1", None), None);
        assert!(!relaunched_v011.has_unread_changelog());

        // 2. Upgrade to newer version 0.1.2 -> red dot lights up!
        let mut upgraded_v012 =
            AppState::new_with_config_path_for_test(cfg_fresh.clone(), mk_id("0.1.2", None), None);
        assert!(
            upgraded_v012.has_unread_changelog(),
            "upgrading from 0.1.1 to 0.1.2 must light up unread changelog red dot"
        );
        assert_eq!(
            upgraded_v012.config.last_seen_changelog_version.as_deref(),
            Some("0.1.1")
        );

        // Opening changelog modal immediately clears red dot and persists 0.1.2
        upgraded_v012.update(Message::OpenChangelogModal(
            state::ChangelogModalTab::CurrentHistory,
        ));
        assert!(
            !upgraded_v012.has_unread_changelog(),
            "opening changelog modal must immediately extinguish red dot"
        );
        assert_eq!(
            upgraded_v012.config.last_seen_changelog_version.as_deref(),
            Some("0.1.2")
        );
        let reloaded_v012 = crate::config::AppConfig::load_from(&cfg_fresh);
        assert_eq!(
            reloaded_v012.last_seen_changelog_version.as_deref(),
            Some("0.1.2")
        );

        // Relaunch 0.1.2 -> remains read until next version
        let relaunched_v012 =
            AppState::new_with_config_path_for_test(cfg_fresh, mk_id("0.1.2", None), None);
        assert!(!relaunched_v012.has_unread_changelog());

        // 3. Legacy user upgrading from old config.json lacking `last_seen_changelog_version`:
        //    backward-compatible deserialization + red dot lights up!
        let tmp_legacy = ScopedTestTempDir::new("cl-legacy");
        let cfg_legacy = tmp_legacy.path().join("config.json");
        std::fs::write(
            &cfg_legacy,
            r#"{"schema_version": 1, "theme_mode": "dark"}"#,
        )
        .expect("write legacy config");

        let mut legacy_state =
            AppState::new_with_config_path_for_test(cfg_legacy.clone(), mk_id("0.1.1", None), None);
        assert_eq!(legacy_state.config.theme_mode, config::ThemeMode::Dark);
        assert_eq!(legacy_state.config.last_seen_changelog_version, None);
        assert!(
            legacy_state.has_unread_changelog(),
            "legacy config without last_seen_changelog_version must light up red dot"
        );
        // Opening via IncomingUpdate entry point also marks read & persists
        legacy_state.update(Message::OpenChangelogModal(
            state::ChangelogModalTab::IncomingUpdate,
        ));
        assert!(!legacy_state.has_unread_changelog());
        let reloaded_legacy = crate::config::AppConfig::load_from(&cfg_legacy);
        assert_eq!(
            reloaded_legacy.last_seen_changelog_version.as_deref(),
            Some("0.1.1")
        );

        // 4. Self-updater launch with `--updated-from 0.1.0` on missing config still lights red dot
        let tmp_upd = ScopedTestTempDir::new("cl-updated-from");
        let cfg_upd = tmp_upd.path().join("config.json");
        let updated_state = AppState::new_with_config_path_for_test(
            cfg_upd,
            mk_id("0.1.1", None),
            Some("0.1.0".to_string()),
        );
        assert!(
            updated_state.has_unread_changelog(),
            "--updated-from relaunch must light up unread changelog red dot"
        );

        // 5. Rolling dev-build commit upgrade lights up red dot again
        let tmp_dev = ScopedTestTempDir::new("cl-dev");
        let cfg_dev = tmp_dev.path().join("config.json");
        let dev_a = BuildIdentity::from_metadata(
            "dev-build",
            Some("1111111aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            Some("dev"),
            Some(10),
            None,
            false,
            None,
            None,
        );
        let dev_b = BuildIdentity::from_metadata(
            "dev-build",
            Some("2222222bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
            Some("dev"),
            Some(11),
            None,
            false,
            None,
            None,
        );
        let state_dev_a = AppState::new_with_config_path_for_test(cfg_dev.clone(), dev_a, None);
        assert!(!state_dev_a.has_unread_changelog());
        let mut state_dev_b = AppState::new_with_config_path_for_test(cfg_dev.clone(), dev_b, None);
        assert!(
            state_dev_b.has_unread_changelog(),
            "upgrading rolling dev-build commit must re-trigger unread changelog red dot"
        );
        state_dev_b.update(Message::OpenChangelogModal(
            state::ChangelogModalTab::CurrentHistory,
        ));
        assert!(!state_dev_b.has_unread_changelog());
    }

    #[test]
    fn changelog_modal_split_layout_status_bar_button_red_dot_and_qa_pngs() {
        let w = 1180u32;
        let h = 820u32;
        let bar_top = h as f32 - ui::STATUS_BAR_HEIGHT;
        let tmp_dir = ScopedTestTempDir::new("cl-qa");

        // 1. Light theme: Main UI with unread red dot vs read (zero layout shift!)
        let cfg_light = tmp_dir.path().join("light_config.json");
        let mut light_read = AppState::audit_live_state(false, false);
        light_read.config_path = cfg_light.clone();
        light_read.config.last_seen_changelog_version = Some(light_read.changelog_version_token());
        assert!(!light_read.has_unread_changelog());

        let (_, out_light_read) = render_audit::render_state_to_image(&mut light_read, w, h);
        let read_texts = render_audit::collect_text_shapes(&out_light_read);
        let read_btn = read_texts
            .iter()
            .find(|t| t.text == "更新日志" && t.rect.min.y >= bar_top - 1.0)
            .expect("status bar must render '更新日志' button in read state");
        let read_ver = read_texts
            .iter()
            .find(|t| t.text == light_read.version_badge_text() && t.rect.min.y >= bar_top - 1.0)
            .expect("status bar must render version text in read state");
        assert!(
            read_ver.rect.max.x + 4.0 <= read_btn.rect.min.x,
            "version text ({:?}) must sit cleanly to the left of '更新日志' button ({:?})",
            read_ver.rect,
            read_btn.rect
        );
        let light_dot_col = crate::theme::update_dot_color(light_read.palette());
        let read_bar_dots: Vec<_> = render_audit::collect_circle_shapes(&out_light_read)
            .into_iter()
            .filter(|c| {
                c.fill == light_dot_col
                    && (c.radius - 3.0).abs() <= 0.1
                    && c.center.y >= bar_top - 1.0
            })
            .collect();
        assert!(
            read_bar_dots.is_empty(),
            "read state must show zero red dots in status bar, got: {read_bar_dots:?}"
        );

        // Simulate upgrade from older version 0.1.0 -> unread red dot ON!
        let mut light_unread = AppState::audit_live_state(false, false);
        light_unread.config_path = cfg_light.clone();
        light_unread.config.last_seen_changelog_version = Some("0.1.0".to_string());
        assert!(light_unread.has_unread_changelog());

        let (img_light_unread, out_light_unread) =
            render_audit::render_state_to_image(&mut light_unread, w, h);
        let unread_texts = render_audit::collect_text_shapes(&out_light_unread);
        let unread_btn = unread_texts
            .iter()
            .find(|t| t.text == "更新日志" && t.rect.min.y >= bar_top - 1.0)
            .expect("status bar must render '更新日志' button in unread state");
        let unread_ver = unread_texts
            .iter()
            .find(|t| t.text == light_unread.version_badge_text() && t.rect.min.y >= bar_top - 1.0)
            .expect("status bar must render version text in unread state");
        // Strictly zero layout shift between dot ON and dot OFF
        assert!(
            (read_btn.rect.min.x - unread_btn.rect.min.x).abs() <= 0.1
                && (read_btn.rect.width() - unread_btn.rect.width()).abs() <= 0.1
                && (read_ver.rect.min.x - unread_ver.rect.min.x).abs() <= 0.1,
            "unread red dot must cause zero layout shift in status bar"
        );
        let unread_bar_dots: Vec<_> = render_audit::collect_circle_shapes(&out_light_unread)
            .into_iter()
            .filter(|c| {
                c.fill == light_dot_col
                    && (c.radius - 3.0).abs() <= 0.1
                    && c.center.y >= bar_top
                    && c.center.x >= unread_btn.rect.min.x
            })
            .collect();
        assert_eq!(
            unread_bar_dots.len(),
            1,
            "unread state must paint exactly one 6px red dot on status-bar '更新日志' button, got: {unread_bar_dots:?}"
        );

        // 2. Click status-bar '更新日志' button -> opens modal, extinguishes red dot, persists!
        let (img_light_modal_v011, out_light_modal_v011) =
            render_audit::render_state_with_click_to_image(
                &mut light_unread,
                w,
                h,
                unread_btn.rect.center(),
            );
        assert_eq!(
            light_unread.changelog_modal,
            Some(state::ChangelogModalTab::CurrentHistory),
            "clicking status-bar '更新日志' button must open changelog modal"
        );
        assert!(
            !light_unread.has_unread_changelog(),
            "clicking status-bar '更新日志' button must immediately clear unread state"
        );
        let persisted_light = crate::config::AppConfig::load_from(&cfg_light);
        assert_eq!(
            persisted_light.last_seen_changelog_version.as_deref(),
            Some(light_unread.changelog_version_token().as_str()),
            "clicking status-bar '更新日志' button must persist last_seen_changelog_version"
        );

        // Verify two-column split layout & default selected current running version
        let expected_running_ver = env!("CARGO_PKG_VERSION");
        assert_eq!(
            light_unread.changelog_selected_version.as_deref(),
            Some(expected_running_ver),
            "modal must default to currently running version {expected_running_ver}"
        );
        let modal_v011_texts = render_audit::collect_text_shapes(&out_light_modal_v011);
        assert!(
            modal_v011_texts
                .iter()
                .all(|t| !t.text.contains("本文件记录") && !t.text.contains("Keep a Changelog")),
            "modal must strictly ignore non-version preamble text"
        );
        let embedded_versions = crate::changelog::embedded_changelog_versions();
        let prev_release = embedded_versions
            .iter()
            .find(|v| !v.is_unreleased && v.id != expected_running_ver)
            .expect("embedded changelog must contain at least one prior release");
        let prev_release_label = format!("v{}", prev_release.id);
        let running_release_label = format!("v{expected_running_ver}");
        let left_prev = modal_v011_texts
            .iter()
            .find(|t| t.text == prev_release_label && t.rect.min.y < bar_top)
            .unwrap_or_else(|| panic!("left version list must show {prev_release_label}"));
        let left_running = modal_v011_texts
            .iter()
            .find(|t| t.text == running_release_label && t.rect.min.y < bar_top)
            .unwrap_or_else(|| panic!("left version list must show {running_release_label}"));
        let right_current_badge = modal_v011_texts
            .iter()
            .find(|t| t.text == "当前版本")
            .expect("right detail pane must show 当前版本 badge for running version");
        let has_embedded_unreleased = embedded_versions.iter().any(|v| v.id == "unreleased");
        if has_embedded_unreleased {
            let left_unrel = modal_v011_texts
                .iter()
                .find(|t| t.text == "未发布" && t.rect.min.y < bar_top)
                .expect("left version list must show 未发布 when Unreleased is populated");
            assert!(
                left_unrel.rect.max.x + 20.0 < right_current_badge.rect.min.x,
                "未发布 entry must stay strictly left of right detail pane"
            );
        }
        let right_current_section = modal_v011_texts
            .iter()
            .find(|t| {
                matches!(t.text.as_str(), "新增" | "优化" | "修复")
                    && t.rect.min.x > left_prev.rect.max.x + 20.0
            })
            .expect("right detail pane must render current version section headings");
        assert!(
            left_prev.rect.max.x + 20.0 < right_current_badge.rect.min.x
                && left_running.rect.max.x + 20.0 < right_current_section.rect.min.x,
            "left version list must stay strictly left of right detail pane"
        );
        // Status bar red dot must be extinguished immediately while modal is open
        let modal_bar_dots: Vec<_> = render_audit::collect_circle_shapes(&out_light_modal_v011)
            .into_iter()
            .filter(|c| {
                c.fill == light_dot_col && (c.radius - 3.0).abs() <= 0.1 && c.center.y >= bar_top
            })
            .collect();
        assert!(
            modal_bar_dots.is_empty(),
            "status bar red dot must extinguish immediately once modal opens"
        );

        // 3. Click prior release in left version list -> right pane switches with zero modal shift
        let find_modal_frame = |out: &eframe::egui::FullOutput, p: crate::theme::Palette| {
            let r_modal = eframe::egui::CornerRadius::same(crate::theme::RADIUS_CARD + 2);
            render_audit::collect_rect_shapes(out)
                .into_iter()
                .find(|r| {
                    r.fill == p.surface
                        && r.stroke_color == p.border_strong
                        && r.corner_radius == r_modal
                        && r.rect.width() >= 500.0
                })
                .map(|r| r.rect)
                .expect("changelog modal outer frame rect")
        };
        let modal_rect_v011 = find_modal_frame(&out_light_modal_v011, light_unread.palette());

        let (img_light_modal_v010, out_light_modal_v010) =
            render_audit::render_state_with_click_to_image(
                &mut light_unread,
                w,
                h,
                left_prev.rect.center(),
            );
        assert_eq!(
            light_unread.changelog_selected_version.as_deref(),
            Some(prev_release.id.as_str()),
            "clicking {prev_release_label} row in left list must switch selected version to {}",
            prev_release.id
        );
        let modal_rect_v010 = find_modal_frame(&out_light_modal_v010, light_unread.palette());
        assert!(
            (modal_rect_v011.min.x - modal_rect_v010.min.x).abs() <= 0.5
                && (modal_rect_v011.min.y - modal_rect_v010.min.y).abs() <= 0.5
                && (modal_rect_v011.width() - modal_rect_v010.width()).abs() <= 0.5
                && (modal_rect_v011.height() - modal_rect_v010.height()).abs() <= 0.5,
            "switching versions must cause zero modal layout jitter: v011={modal_rect_v011:?}, v010={modal_rect_v010:?}"
        );
        let modal_v010_texts = render_audit::collect_text_shapes(&out_light_modal_v010);
        let expected_prev_snippet = prev_release
            .blocks
            .iter()
            .find_map(|b| match b {
                crate::changelog::ChangelogBlock::Bullet(spans)
                | crate::changelog::ChangelogBlock::Paragraph(spans) => {
                    spans.iter().find_map(|s| match s {
                        crate::changelog::InlineSpan::Text(t)
                        | crate::changelog::InlineSpan::Bold(t)
                        | crate::changelog::InlineSpan::Code(t) => {
                            let trimmed = t.trim();
                            (!trimmed.is_empty())
                                .then(|| trimmed.chars().take(10).collect::<String>())
                        }
                        _ => None,
                    })
                }
                _ => None,
            })
            .unwrap_or_default();
        assert!(
            !expected_prev_snippet.is_empty()
                && modal_v010_texts
                    .iter()
                    .any(|t| t.text.contains(&expected_prev_snippet)),
            "switching to {prev_release_label} must display its release notes in right pane (expected snippet {expected_prev_snippet:?})"
        );

        // 4. Dark theme: Main UI with unread red dot, then open modal, then close modal (dot stays off)
        let cfg_dark = tmp_dir.path().join("dark_config.json");
        let mut dark_state = AppState::audit_live_state(true, false);
        dark_state.config_path = cfg_dark;
        dark_state.config.last_seen_changelog_version = Some("0.1.0".to_string());
        let dark_dot_col = crate::theme::update_dot_color(dark_state.palette());

        let (img_dark_unread, out_dark_unread) =
            render_audit::render_state_to_image(&mut dark_state, w, h);
        let dark_unread_texts = render_audit::collect_text_shapes(&out_dark_unread);
        let dark_btn = dark_unread_texts
            .iter()
            .find(|t| t.text == "更新日志" && t.rect.min.y >= bar_top - 1.0)
            .expect("dark status bar must render '更新日志' button");
        let dark_unread_dots: Vec<_> = render_audit::collect_circle_shapes(&out_dark_unread)
            .into_iter()
            .filter(|c| {
                c.fill == dark_dot_col && (c.radius - 3.0).abs() <= 0.1 && c.center.y >= bar_top
            })
            .collect();
        assert_eq!(
            dark_unread_dots.len(),
            1,
            "dark unread state must paint 1 red dot on status-bar '更新日志' button"
        );

        let (img_dark_modal, out_dark_modal) = render_audit::render_state_with_click_to_image(
            &mut dark_state,
            w,
            h,
            dark_btn.rect.center(),
        );
        assert!(!dark_state.has_unread_changelog());
        let dark_modal_texts = render_audit::collect_text_shapes(&out_dark_modal);
        assert!(
            dark_modal_texts
                .iter()
                .all(|t| !t.text.contains("本文件记录") && !t.text.contains("Keep a Changelog"))
        );
        assert!(dark_modal_texts.iter().any(|t| t.text == "当前版本"));

        dark_state.update(Message::CloseChangelogModal);
        let (img_dark_read, out_dark_read) =
            render_audit::render_state_to_image(&mut dark_state, w, h);
        let dark_read_dots: Vec<_> = render_audit::collect_circle_shapes(&out_dark_read)
            .into_iter()
            .filter(|c| {
                c.fill == dark_dot_col && (c.radius - 3.0).abs() <= 0.1 && c.center.y >= bar_top
            })
            .collect();
        assert!(
            dark_read_dots.is_empty(),
            "after closing changelog modal, dark status-bar red dot must remain extinguished"
        );

        if let Ok(dump_dir) = std::env::var("ICEXIV_DUMP_CHANGELOG_QA_DIR") {
            let dir = PathBuf::from(dump_dir);
            std::fs::create_dir_all(&dir).expect("create changelog QA dump dir");
            img_light_unread
                .save(dir.join("01-light-main-unread-dot.png"))
                .expect("save 01-light-main-unread-dot.png");
            img_light_modal_v011
                .save(dir.join("02-light-changelog-modal-v011.png"))
                .expect("save 02-light-changelog-modal-v011.png");
            img_light_modal_v010
                .save(dir.join("03-light-changelog-modal-v010.png"))
                .expect("save 03-light-changelog-modal-v010.png");
            img_dark_unread
                .save(dir.join("04-dark-main-unread-dot.png"))
                .expect("save 04-dark-main-unread-dot.png");
            img_dark_modal
                .save(dir.join("05-dark-changelog-modal.png"))
                .expect("save 05-dark-changelog-modal.png");
            img_dark_read
                .save(dir.join("06-dark-main-read-no-dot.png"))
                .expect("save 06-dark-main-read-no-dot.png");
        }
    }

    #[test]
    fn layer_hotbar_highlight_has_no_interior_fill_and_preserves_outer_and_inner_strokes() {
        use overlay::OverlayPrimitive;
        use overlay_builders::{LAYER_HOTBAR_HIGHLIGHT, build_expert_copilot_scene};

        let state = render_audit::build_fix821_overlay_comparison_state();
        let hud = state.build_overlay_hud_snapshot();
        assert!(
            hud.recommendations
                .first()
                .and_then(|r| r.hotbar_slot_rect)
                .is_some(),
            "precondition: top-1 recommendation must have hotbar_slot_rect"
        );

        let scene = build_expert_copilot_scene(&hud);
        let rects: Vec<_> = scene
            .items
            .iter()
            .filter(|item| item.layer == LAYER_HOTBAR_HIGHLIGHT)
            .filter_map(|item| match &item.primitive {
                OverlayPrimitive::Rect { fill, stroke, .. } => Some((fill, stroke)),
                _ => None,
            })
            .collect();
        assert!(
            rects.len() >= 2,
            "top-1 highlight must emit outer gold frame + inner white frame (got {})",
            rects.len()
        );
        for (i, (fill, stroke)) in rects.iter().enumerate() {
            assert!(
                fill.is_none(),
                "LAYER_HOTBAR_HIGHLIGHT rect #{i} must have fill: None so BitBlt capture never tints HOTBAR_INNER"
            );
            assert!(
                stroke.is_some(),
                "LAYER_HOTBAR_HIGHLIGHT rect #{i} must preserve its stroke"
            );
        }
    }

    #[test]
    fn suspended_preserves_live_craft_telemetry_in_state_layer() {
        use craft_rl::SpeedPreferenceMode;
        use craft_session::SessionPhase;
        use craft_sim::{
            CraftCondition, CrafterProfile, DoHJob, damaged_waterway_component_preset,
        };
        use ffprofile::GeometryCalibration;
        use runtime::{LiveCopilotPipeline, SharedWorkerConfig};
        use state::AppState;
        use vision::{ObservedCraftingBuffs, SynthesisObservation, SynthesisWindowRois, ValuePair};

        let profile = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let init_spec = damaged_waterway_component_preset(&profile);
        let worker_cfg = SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile,
            pinned_spec: None,
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 0,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };

        let mut pipeline = LiveCopilotPipeline::new(init_spec, 0);
        let mut app_state = AppState::new_isolated(None);
        app_state.live.monitoring = true;
        app_state.live.window_connected = true;
        app_state.config.overlay_hide_when_idle = true;

        let open_obs = |step: u16, prog: u32, qual: u32, dur: u32, cp: u32| SynthesisObservation {
            window_open: true,
            step: Some(step),
            durability: Some(ValuePair::new(dur, 60)),
            progress: Some(ValuePair::new(prog, 11250)),
            quality: Some(ValuePair::new(qual, 31520)),
            cp: Some(ValuePair::new(cp, 764)),
            condition: Some(CraftCondition::Sturdy),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        // Feed step 1 + 2 consecutive frames at step 2 so session enters Active cleanly.
        for (ts, obs) in [
            (1_000u64, open_obs(1, 0, 0, 60, 764)),
            (1_500u64, open_obs(2, 1800, 4200, 50, 708)),
            (2_000u64, open_obs(2, 1800, 4200, 50, 708)),
        ] {
            let p = pipeline
                .ingest_sample(
                    "test",
                    "FFXIV",
                    obs,
                    None,
                    None,
                    4.0,
                    2.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &worker_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("ingest active frame");
            app_state.apply_runtime_sample(p);
        }
        assert_eq!(app_state.live.session_phase, SessionPhase::Crafting);
        assert!(app_state.live.is_crafting);
        assert!(app_state.live.recipe_identified);
        let active_name = app_state.live.recipe_name.clone();
        let active_icon = app_state.live.item_icon_id;
        let active_cat = app_state.live.recipe_category;
        let active_step = app_state.live.step;
        let active_prog = app_state.live.progress;
        let active_qual = app_state.live.quality;
        let active_dur = app_state.live.durability;
        let active_cp = app_state.live.cp;
        let active_buffs = app_state.live.active_buffs.clone();
        assert!(!active_name.is_empty());
        assert_eq!(active_prog, ValuePair::new(1800, 11250));
        assert_eq!(active_qual, ValuePair::new(4200, 31520));

        // Cover/hide crafting window -> enters SessionPhase::Suspended
        let closed_obs = SynthesisObservation {
            window_open: false,
            ..SynthesisObservation::default()
        };
        let mut entered_suspended = false;
        for ts in [3_500u64, 4_500, 5_500, 6_500] {
            let p = pipeline
                .ingest_sample(
                    "test",
                    "FFXIV",
                    closed_obs.clone(),
                    None,
                    None,
                    4.0,
                    2.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    None,
                    false,
                    None,
                    &worker_cfg,
                    None,
                    ts,
                    None,
                )
                .expect("ingest closed frame");
            app_state.apply_runtime_sample(p);
            if app_state.live.session_phase == SessionPhase::Suspended {
                entered_suspended = true;
                break;
            }
        }
        assert!(entered_suspended, "must enter SessionPhase::Suspended");
        assert!(!app_state.live.is_crafting);
        assert!(app_state.live.has_suspended_craft_data());
        assert_eq!(app_state.live.recipe_name, active_name);
        assert_eq!(app_state.live.item_icon_id, active_icon);
        assert_eq!(app_state.live.recipe_category, active_cat);
        assert_eq!(app_state.live.step, active_step);
        assert_eq!(app_state.live.progress, active_prog);
        assert_eq!(app_state.live.quality, active_qual);
        assert_eq!(app_state.live.durability, active_dur);
        assert_eq!(app_state.live.cp, active_cp);
        assert_eq!(app_state.live.active_buffs, active_buffs);

        // Floating HUD must still stay hidden with zero stale sparkline while Suspended
        let hud = app_state.build_overlay_hud_snapshot();
        assert!(!hud.is_crafting);
        assert!(hud.recommendations.is_empty());
        assert!(hud.sparkline.is_none());
    }

    #[test]
    fn suspended_bottom_left_card_keeps_full_content_with_zero_layout_shift_light_and_dark() {
        use craft_session::SessionPhase;
        use state::{AppState, NavPage};

        for dark in [false, true] {
            let theme_lbl = if dark { "dark" } else { "light" };
            let mut active = AppState::audit_live_state(dark, false);
            let (_, out_active) = render_audit::render_state_to_image(&mut active, 1180, 820);
            let active_texts = render_audit::collect_text_shapes(&out_active);

            let mut suspended = AppState::audit_live_state(dark, false);
            suspended.live.session_phase = SessionPhase::Suspended;
            suspended.live.is_crafting = false;
            suspended.live.recommendations.clear();
            suspended.live.window_status_text = "制作挂起 · 等待制作窗恢复 (#14)".to_string();
            let (_, out_susp) = render_audit::render_state_to_image(&mut suspended, 1180, 820);
            let susp_texts = render_audit::collect_text_shapes(&out_susp);

            fn sidebar_texts(
                texts: &[render_audit::CollectedText],
            ) -> Vec<&render_audit::CollectedText> {
                texts
                    .iter()
                    .filter(|t| t.rect.min.x < 240.0 && t.rect.min.y > 520.0)
                    .collect()
            }
            let active_bot = sidebar_texts(&active_texts);
            let susp_bot = sidebar_texts(&susp_texts);

            // Top bar switches 制作中 -> 挂起中
            assert!(
                susp_texts
                    .iter()
                    .any(|t| t.rect.min.y < 48.0 && t.text == "挂起中"),
                "{theme_lbl}: top bar must show 挂起中 badge"
            );

            // Bottom-left card preserves ALL live fields and swaps condition badge to 挂起
            for expected in [
                "损毁的水道部件",
                "#14",
                "挂起",
                "进展",
                "6840/11250 (61%)",
                "品质",
                "17420/31520 (55%)",
                "耐 35/60 · CP 446/764",
                "高难配方",
                "内静 7",
                "改革 3",
                "掌握 5",
            ] {
                assert!(
                    susp_bot.iter().any(|t| t.text == expected),
                    "{theme_lbl}: suspended bottom-left card must preserve `{expected}` (got: {:?})",
                    susp_bot.iter().map(|t| t.text.as_str()).collect::<Vec<_>>()
                );
            }
            assert!(
                susp_bot.iter().all(|t| t.text != "等待制作窗恢复"
                    && t.text != "当前实时"
                    && t.text != "结实"),
                "{theme_lbl}: suspended bottom-left card must not collapse to idle placeholder or show active condition"
            );

            // Zero vertical layout shift between Active and Suspended across card rows + footer
            for anchor in [
                "损毁的水道部件",
                "进展",
                "品质",
                "耐 35/60 · CP 446/764",
                "高难配方",
                "裁衣匠 Lv.100",
            ] {
                let ay = active_bot
                    .iter()
                    .find(|t| t.text == anchor)
                    .unwrap_or_else(|| panic!("{theme_lbl}: missing active `{anchor}`"))
                    .rect
                    .min
                    .y;
                let sy = susp_bot
                    .iter()
                    .find(|t| t.text == anchor)
                    .unwrap_or_else(|| panic!("{theme_lbl}: missing suspended `{anchor}`"))
                    .rect
                    .min
                    .y;
                assert!(
                    (ay - sy).abs() <= 0.1,
                    "{theme_lbl}: `{anchor}` shifted vertically from {ay:.2} to {sy:.2} (delta {:.2}px)",
                    (ay - sy).abs()
                );
            }

            // Collapsed live pill on non-live page preserves recipe name + step with Suspended status
            suspended.page = NavPage::Settings;
            let (_, out_collapsed) = render_audit::render_state_to_image(&mut suspended, 1180, 820);
            let collapsed_texts = render_audit::collect_text_shapes(&out_collapsed);
            assert!(
                collapsed_texts.iter().any(|t| {
                    t.rect.min.x < 240.0
                        && t.text.contains("挂起")
                        && t.text.contains("损毁的水道部件")
                }),
                "{theme_lbl}: collapsed live pill must show suspended recipe name"
            );
        }

        // Empty-data Suspended fallback still degrades gracefully to compact placeholder
        let mut empty_susp = AppState::new_isolated(None);
        empty_susp.live.monitoring = true;
        empty_susp.live.window_connected = true;
        empty_susp.live.session_phase = SessionPhase::Suspended;
        empty_susp.live.is_crafting = false;
        assert!(!empty_susp.live.has_suspended_craft_data());
        let (_, out_empty) = render_audit::render_state_to_image(&mut empty_susp, 1180, 820);
        let empty_texts = render_audit::collect_text_shapes(&out_empty);
        assert!(
            empty_texts
                .iter()
                .any(|t| t.rect.min.x < 240.0 && t.text == "当前实时")
        );
        assert!(
            empty_texts
                .iter()
                .any(|t| t.rect.min.x < 240.0 && t.text == "挂起 #0")
        );
        assert!(
            empty_texts
                .iter()
                .any(|t| t.rect.min.x < 240.0 && t.text == "等待制作窗恢复")
        );
    }

    #[test]
    fn desktop_app_update_exit_close_without_hide_and_applying_cancels_close() {
        let mut s = AppState::audit_live_state(false, false);
        s.updater_state = state::UpdaterUiState::Applying {
            version: "v0.1.4".to_string(),
        };
        assert!(s.has_app_update());
        assert!(s.has_pending_update());

        // Applying state renders cleanly in Settings -> Model & Update tab and Update Card.
        s.page = NavPage::Settings;
        s.settings_tab = state::SettingsTab::Model;
        s.update_card_force_open = true;
        let (_, out) = render_audit::render_state_to_image(&mut s, 1180, 820);
        let texts = render_audit::collect_text_shapes(&out);
        assert!(
            texts.iter().any(|t| t.text.contains("正在替换并重启")),
            "Applying UI must show disabled applying status text"
        );

        // RelaunchFailed state renders cleanly in Settings -> Model & Update tab and Update Card.
        s.updater_state = state::UpdaterUiState::RelaunchFailed {
            version: "v0.1.4".to_string(),
            plan: updater::RelaunchPlan {
                executable: PathBuf::from("/tmp/icexiv-craft-helper"),
                args: vec!["--updated-from".to_string(), "0.1.3".to_string()],
            },
            error: "permission denied".to_string(),
        };
        assert!(s.has_app_update());
        assert!(s.has_pending_update());
        let (_, out_rf) = render_audit::render_state_to_image(&mut s, 1180, 820);
        let texts_rf = render_audit::collect_text_shapes(&out_rf);
        assert!(
            texts_rf
                .iter()
                .any(|t| t.text.contains("新版本已替换完成") && t.text.contains("自动启动失败")),
            "RelaunchFailed UI must explain disk swap succeeded and auto-relaunch failed"
        );
        assert!(
            texts_rf.iter().any(|t| t.text == "重试启动"),
            "RelaunchFailed UI must offer retry relaunch action"
        );

        // Applying state must intercept ViewportEvent::Close with ViewportCommand::CancelClose.
        let ctx_close = egui::Context::default();
        let mut app_close = DesktopApp {
            state: AppState::new_isolated(None),
            last_theme: ThemeMode::Light,
            last_ui_zoom: config::UI_ZOOM_DEFAULT,
            last_ui_font_family: None,
            exit_for_update_dispatched: false,
        };
        app_close.state.updater_state = state::UpdaterUiState::Applying {
            version: "v0.1.4".to_string(),
        };
        let mut close_input = egui::RawInput::default();
        close_input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .events
            .push(egui::ViewportEvent::Close);
        let close_out = ctx_close.run(close_input.clone(), |ctx| {
            assert!(app_close.cancel_close_if_applying(ctx));
        });
        let close_cmds = &close_out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .expect("root viewport output")
            .commands;
        assert!(
            close_cmds.contains(&egui::ViewportCommand::CancelClose),
            "Applying state must emit CancelClose when close is requested: {close_cmds:?}"
        );
        assert_eq!(
            app_close.state.notice_banner.as_deref(),
            Some("正在替换程序，请稍候…")
        );

        // Non-Applying states must not intercept user close requests.
        app_close.state.updater_state = state::UpdaterUiState::Idle;
        let idle_close_out = ctx_close.run(close_input, |ctx| {
            assert!(!app_close.cancel_close_if_applying(ctx));
        });
        let idle_cmds = &idle_close_out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .expect("root viewport output")
            .commands;
        assert!(
            !idle_cmds.contains(&egui::ViewportCommand::CancelClose),
            "Idle state must not emit CancelClose: {idle_cmds:?}"
        );

        // DesktopApp::dispatch_update_exit_if_needed sends Close once and NEVER Visible(false).
        let ctx = egui::Context::default();
        let mut app = DesktopApp {
            state: AppState::new_isolated(None),
            last_theme: ThemeMode::Light,
            last_ui_zoom: config::UI_ZOOM_DEFAULT,
            last_ui_font_family: None,
            exit_for_update_dispatched: false,
        };
        assert!(!app.dispatch_update_exit_if_needed(&ctx));
        assert!(!app.exit_for_update_dispatched);

        app.state.should_exit_for_update = true;
        let full_out = ctx.run(egui::RawInput::default(), |ctx| {
            assert!(app.dispatch_update_exit_if_needed(ctx));
            assert!(app.exit_for_update_dispatched);
            // Second call on same/next frame must not duplicate commands.
            assert!(app.dispatch_update_exit_if_needed(ctx));
        });
        let cmds = &full_out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .expect("root viewport output")
            .commands;
        assert!(
            !cmds.contains(&egui::ViewportCommand::Visible(false)),
            "update exit must NOT send Visible(false) (suppresses WM_PAINT on Windows): {cmds:?}"
        );
        assert!(
            cmds.contains(&egui::ViewportCommand::Close),
            "update exit must dispatch Close command: {cmds:?}"
        );
        assert_eq!(
            cmds.iter()
                .filter(|c| matches!(c, egui::ViewportCommand::Close))
                .count(),
            1,
            "Close command must be dispatched only once"
        );
    }

    #[test]
    fn cosmic_duty_config_serde_backward_compat_and_persistence() {
        let dir = std::env::temp_dir().join(format!(
            "icexiv-cosmic-cfg-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("config.json");

        // 1. Legacy JSON without Cosmic duty fields defaults to `enabled = true, limit = 1`
        let legacy_json = r#"{"schema_version": 1, "speed_auto": true}"#;
        std::fs::write(&path, legacy_json).expect("write legacy json");
        let (loaded, origin, warn) = AppConfig::load_from_with_status(&path);
        assert_eq!(origin, config::ConfigLoadOrigin::Loaded);
        assert!(warn.is_none());
        assert!(loaded.cosmic_duty_limit_enabled);
        assert_eq!(loaded.cosmic_duty_per_craft_limit, 1);

        // 2. Legacy string enum migration without explicit `cosmic_duty_limit_enabled`
        for (raw_str, expected_enabled, expected_limit) in [
            ("unlimited", false, 1u8),
            ("auto", true, 1),
            ("one", true, 1),
            ("zero", true, 0),
            ("two", true, 2),
        ] {
            let json =
                format!(r#"{{"schema_version": 1, "cosmic_duty_per_craft_limit": "{raw_str}"}}"#);
            std::fs::write(&path, json).expect("write legacy string json");
            let (reloaded, orig, w) = AppConfig::load_from_with_status(&path);
            assert_eq!(orig, config::ConfigLoadOrigin::Loaded);
            assert!(w.is_none());
            assert_eq!(
                reloaded.cosmic_duty_limit_enabled, expected_enabled,
                "legacy '{raw_str}' enabled mismatch"
            );
            assert_eq!(
                reloaded.cosmic_duty_per_craft_limit, expected_limit,
                "legacy '{raw_str}' limit mismatch"
            );
        }

        // 3. Explicit `cosmic_duty_limit_enabled: true` takes precedence over legacy `"unlimited"`
        let explicit_json = r#"{"schema_version": 1, "cosmic_duty_limit_enabled": true, "cosmic_duty_per_craft_limit": "unlimited"}"#;
        std::fs::write(&path, explicit_json).expect("write explicit json");
        let (reloaded, orig, w) = AppConfig::load_from_with_status(&path);
        assert_eq!(orig, config::ConfigLoadOrigin::Loaded);
        assert!(w.is_none());
        assert!(reloaded.cosmic_duty_limit_enabled);
        assert_eq!(reloaded.cosmic_duty_per_craft_limit, 1);

        // 4. Numeric values round-trip cleanly and clamp strictly to `0..=99`
        for (enabled, limit) in [(true, 0u8), (true, 1), (true, 5), (true, 99), (false, 2)] {
            let cfg = AppConfig {
                cosmic_duty_limit_enabled: enabled,
                cosmic_duty_per_craft_limit: limit,
                ..AppConfig::default()
            };
            cfg.save_to(&path).expect("save config");
            let (reloaded, orig, w) = AppConfig::load_from_with_status(&path);
            assert_eq!(orig, config::ConfigLoadOrigin::Loaded);
            assert!(w.is_none());
            assert_eq!(reloaded.cosmic_duty_limit_enabled, enabled);
            assert_eq!(reloaded.cosmic_duty_per_craft_limit, limit);
        }

        let overflow_json = r#"{"schema_version": 1, "cosmic_duty_limit_enabled": true, "cosmic_duty_per_craft_limit": 250}"#;
        std::fs::write(&path, overflow_json).expect("write overflow json");
        let (reloaded, _, w) = AppConfig::load_from_with_status(&path);
        assert!(w.is_none());
        assert_eq!(reloaded.cosmic_duty_per_craft_limit, 99);

        let negative_json = r#"{"schema_version": 1, "cosmic_duty_limit_enabled": true, "cosmic_duty_per_craft_limit": -5}"#;
        std::fs::write(&path, negative_json).expect("write negative json");
        let (reloaded, _, w) = AppConfig::load_from_with_status(&path);
        assert!(w.is_none());
        assert_eq!(reloaded.cosmic_duty_per_craft_limit, 0);

        // 5. Unknown future string falls back leniently to `enabled = true, limit = 1`
        let future_json = r#"{"schema_version": 1, "cosmic_duty_per_craft_limit": "future_mode"}"#;
        std::fs::write(&path, future_json).expect("write future json");
        let (reloaded, orig, w) = AppConfig::load_from_with_status(&path);
        assert_eq!(orig, config::ConfigLoadOrigin::Loaded);
        assert!(w.is_none());
        assert!(reloaded.cosmic_duty_limit_enabled);
        assert_eq!(reloaded.cosmic_duty_per_craft_limit, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cosmic_duty_pipeline_live_limit_toggle_stepper_use_count_dimming_and_next_craft_reset() {
        use craft_session::{CosmicDutyActionKind, recipe_spec_from_id};
        use craft_sim::{CraftCondition, CrafterProfile, DoHJob, ExpertAction};
        use ffprofile::DutyActionLayoutMode;
        use vision::{
            DutySteadyHandObservation, DutySteadyHandObservationSource, HotbarGcdReading,
            IconAvailabilityState, ObservedCraftingBuffs, SynthesisObservation,
            SynthesisWindowRois, ValuePair,
        };

        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        // Real ICXR v5 Cosmic mission U1392 (r37984: SSH x2)
        let u1392_spec = recipe_spec_from_id(37_984, &prof).expect("r37984 U1392 spec");
        assert_eq!(u1392_spec.stellar_steady_hand_charges, 2);

        let mut cfg = SharedWorkerConfig {
            job: DoHJob::Crp,
            profile: prof,
            pinned_spec: Some(u1392_spec.clone()),
            speed_preference: craft_rl::SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: 1,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 1,
            solver_rev: 1,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        };

        let mut pipeline = LiveCopilotPipeline::new(u1392_spec.clone(), cfg.reset_seq);
        let obs_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(u1392_spec.max_durability),
                u32::from(u1392_spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, u1392_spec.max_progress)),
            quality: Some(ValuePair::new(0, u1392_spec.max_quality)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let gcd_off = HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 8,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.3,
        };
        let mk_avail_obs = |avail: IconAvailabilityState| DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Dual,
            layout_confidence: 0.92,
            observed_charges: None,
            ocr_fraction: None,
            icon_mean_value: if avail == IconAvailabilityState::Disabled {
                0.29
            } else {
                0.61
            },
            icon_p90_value: if avail == IconAvailabilityState::Disabled {
                0.45
            } else {
                0.90
            },
            icon_mean_chroma: if avail == IconAvailabilityState::Disabled {
                0.11
            } else {
                0.24
            },
            icon_p90_chroma: if avail == IconAvailabilityState::Disabled {
                0.18
            } else {
                0.35
            },
            source: if avail == IconAvailabilityState::Disabled {
                DutySteadyHandObservationSource::GreyedOutIcon
            } else {
                DutySteadyHandObservationSource::Unknown
            },
            confidence: 0.85,
            detected_icon_kind: vision::DutyActionIconKind::Unknown,
            icon_kind_confidence: 0.0,
            availability_state: avail,
        };

        // 1. Craft #1 opening with default `limit_enabled = true, per_craft_limit = 1`
        let p0 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail_obs(IconAvailabilityState::Bright)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("open craft 1");
        assert_eq!(
            p0.cosmic_duty_state.action_kind,
            Some(CosmicDutyActionKind::StellarSteadyHand)
        );
        assert_eq!(p0.cosmic_duty_state.effective_limit(), 1);
        assert_eq!(p0.cosmic_duty_state.effective_remaining(), 1);
        assert!(p0.cosmic_duty_state.effective_usable());

        // 2. Stepper `-` to `0` at Step #1 immediately blocks StellarSteadyHand & re-solves
        cfg.cosmic_duty_per_craft_limit = 0;
        cfg.solver_rev += 1;
        let p_zero = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail_obs(IconAvailabilityState::Bright)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_250,
                None,
            )
            .expect("limit -> 0");
        assert_eq!(p_zero.cosmic_duty_state.effective_remaining(), 0);
        assert!(!p_zero.cosmic_duty_state.effective_usable());
        assert!(
            p_zero
                .solve_output
                .as_ref()
                .expect("solved")
                .recommendations
                .iter()
                .all(|r| r.action != ExpertAction::StellarSteadyHand)
        );

        // Restore limit = 1
        cfg.cosmic_duty_per_craft_limit = 1;
        cfg.solver_rev += 1;
        let p_one = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail_obs(IconAvailabilityState::Bright)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_500,
                None,
            )
            .expect("limit -> 1");
        assert_eq!(p_one.cosmic_duty_state.effective_remaining(), 1);
        assert!(p_one.cosmic_duty_state.effective_usable());

        // 3. Real in-craft StellarSteadyHand cast (2-frame Step-2 transition) increments `used_this_craft` ONCE
        let obs_s2_ssh = SynthesisObservation {
            step: Some(2),
            observed_buffs: Some(ObservedCraftingBuffs {
                cosmic_steady_hand: 3,
                confidence: 0.99,
                ..Default::default()
            }),
            ..obs_s1.clone()
        };
        for ts in [2_000u64, 2_250] {
            let _ = pipeline
                .ingest_sample_with_duty(
                    "mock",
                    "FFXIV",
                    obs_s2_ssh.clone(),
                    None,
                    None,
                    Some(mk_avail_obs(IconAvailabilityState::Bright)),
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(false),
                    false,
                    None,
                    &cfg,
                    None,
                    ts,
                    None,
                )
                .expect("step 2 ssh");
        }
        assert_eq!(pipeline.cosmic_duty_state().used_this_craft, 1);
        assert_eq!(pipeline.cosmic_duty_state().effective_remaining(), 0);
        assert!(!pipeline.cosmic_duty_state().effective_usable());

        // Repeated settled frame on Step 2 does NOT double-increment
        let p_s2_rep = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_s2_ssh.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail_obs(IconAvailabilityState::Bright)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &cfg,
                None,
                2_500,
                None,
            )
            .expect("step 2 repeat");
        assert_eq!(p_s2_rep.cosmic_duty_state.used_this_craft, 1);
        assert_eq!(p_s2_rep.cosmic_duty_state.effective_remaining(), 0);

        // 4. Mid-craft `+` from 1 to 2 (and even 5 > max 2) takes immediate effect & re-solves!
        cfg.cosmic_duty_per_craft_limit = 5;
        cfg.solver_rev += 1;
        let p_mid_up = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_s2_ssh.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail_obs(IconAvailabilityState::Bright)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &cfg,
                None,
                2_750,
                None,
            )
            .expect("mid-craft bump to 5");
        assert_eq!(p_mid_up.cosmic_duty_state.per_craft_limit, 5);
        assert_eq!(p_mid_up.cosmic_duty_state.effective_limit(), 2);
        assert_eq!(p_mid_up.cosmic_duty_state.effective_remaining(), 1);
        assert!(p_mid_up.cosmic_duty_state.effective_usable());
        assert!(p_mid_up.solve_output.is_some());

        // 5. 2-frame `_ActionContents` dimming sets `action_contents_exhausted = true` even when limit_enabled = false
        cfg.cosmic_duty_limit_enabled = false;
        cfg.solver_rev += 1;
        for ts in [3_000u64, 3_250] {
            let _ = pipeline
                .ingest_sample_with_duty(
                    "mock",
                    "FFXIV",
                    obs_s2_ssh.clone(),
                    None,
                    Some(gcd_off),
                    Some(mk_avail_obs(IconAvailabilityState::Disabled)),
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(false),
                    false,
                    None,
                    &cfg,
                    None,
                    ts,
                    None,
                )
                .expect("dimmed frame");
        }
        assert!(pipeline.cosmic_duty_state().action_contents_exhausted);
        assert_eq!(pipeline.cosmic_duty_state().effective_remaining(), 0);
        assert!(!pipeline.cosmic_duty_state().effective_usable());

        // Bright recovery restores usability cleanly (2-frame debounce)
        for ts in [3_500u64, 3_750] {
            let _ = pipeline
                .ingest_sample_with_duty(
                    "mock",
                    "FFXIV",
                    obs_s2_ssh.clone(),
                    None,
                    Some(gcd_off),
                    Some(mk_avail_obs(IconAvailabilityState::Bright)),
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(false),
                    false,
                    None,
                    &cfg,
                    None,
                    ts,
                    None,
                )
                .expect("bright recovery");
        }
        assert!(!pipeline.cosmic_duty_state().action_contents_exhausted);
        assert_eq!(pipeline.cosmic_duty_state().effective_remaining(), 1);
        assert!(pipeline.cosmic_duty_state().effective_usable());

        // 6. Manual in-game 2nd StellarSteadyHand hits physical ceiling `recipe_max_charges == 2`
        let obs_s3_manual_ssh = SynthesisObservation {
            step: Some(3),
            observed_buffs: Some(ObservedCraftingBuffs {
                cosmic_steady_hand: 3,
                confidence: 0.99,
                ..Default::default()
            }),
            ..obs_s1.clone()
        };
        let mut p_s3 = None;
        for ts in [4_050u64, 4_300] {
            p_s3 = Some(
                pipeline
                    .ingest_sample_with_duty(
                        "mock",
                        "FFXIV",
                        obs_s3_manual_ssh.clone(),
                        None,
                        None,
                        Some(mk_avail_obs(IconAvailabilityState::Bright)),
                        1.0,
                        1.0,
                        (1920, 1080),
                        None,
                        SynthesisWindowRois::default(),
                        Some(false),
                        false,
                        None,
                        &cfg,
                        None,
                        ts,
                        None,
                    )
                    .expect("step 3 manual ssh"),
            );
        }
        let p_s3 = p_s3.unwrap();
        assert_eq!(p_s3.inferred_action, Some(ExpertAction::StellarSteadyHand));
        assert!(p_s3.efficiency_alert.is_none());
        assert_eq!(p_s3.cosmic_duty_state.used_this_craft, 2);
        assert_eq!(p_s3.cosmic_duty_state.effective_remaining(), 0);
        assert!(!p_s3.cosmic_duty_state.effective_usable());

        // 7. Starting next craft (reset_seq bumps) auto-resets `used_this_craft = 0` & exhaustion cleanly
        cfg.cosmic_duty_limit_enabled = true;
        cfg.cosmic_duty_per_craft_limit = 1;
        cfg.reset_seq = 2;
        let p_next = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_s1.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail_obs(IconAvailabilityState::Bright)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                5_000,
                None,
            )
            .expect("next craft reset");
        assert!(!p_next.cosmic_duty_state.action_contents_exhausted);
        assert_eq!(p_next.cosmic_duty_state.used_this_craft, 0);
        assert_eq!(p_next.cosmic_duty_state.effective_limit(), 1);
        assert_eq!(p_next.cosmic_duty_state.effective_remaining(), 1);
        assert!(p_next.cosmic_duty_state.effective_usable());
    }

    #[test]
    fn cosmic_duty_ui_controls_layout_zero_shift_and_headless_verify_pngs() {
        use crate::sim_sandbox::SimRecipeKind;
        use craft_session::CosmicDutyCraftState;

        fn assert_no_overlap(label: &str, texts: &[render_audit::CollectedText], w: f32, h: f32) {
            for t in texts {
                assert!(
                    t.rect.min.x >= -1.0
                        && t.rect.min.y >= -1.0
                        && t.rect.max.x <= w + 1.0
                        && t.rect.max.y <= h + 1.0,
                    "{label}: text '{}' escaped viewport {w}x{h}: {:?}",
                    t.text,
                    t.rect
                );
            }
            for (i, a) in texts.iter().enumerate() {
                for b in &texts[(i + 1)..] {
                    let inter = a.rect.intersect(b.rect);
                    let overlap_w = (inter.max.x - inter.min.x).max(0.0);
                    let overlap_h = (inter.max.y - inter.min.y).max(0.0);
                    assert!(
                        overlap_w <= 1.5 || overlap_h <= 1.5,
                        "{label}: overlapping text '{}' {:?} vs '{}' {:?}",
                        a.text,
                        a.rect,
                        b.text,
                        b.rect
                    );
                }
            }
        }

        // 1. Normal craft (light & dark): permanent `宇宙技能限制` row is present, greyed out,
        //    renders checkbox UNCHECKED without mutating persisted `config.cosmic_duty_limit_enabled == true`,
        //    and removes legacy `宇宙技能每炉上限` / `本炉剩余` completely.
        let mut normal_light = AppState::audit_live_state(false, false);
        normal_light.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        normal_light.live.recipe_category = crate::state::RecipeCategory::NormalHq;
        normal_light.live.recipe_name = "雀翎巧匠头带".to_string();
        normal_light.live.cosmic_duty_state = CosmicDutyCraftState::default();
        assert!(normal_light.config.cosmic_duty_limit_enabled);
        let (img_norm_light, out_norm_light) =
            render_audit::render_state_to_image(&mut normal_light, 1180, 780);
        let tn_l = render_audit::collect_text_shapes(&out_norm_light);
        let rn_l = render_audit::collect_rect_shapes(&out_norm_light);
        assert_no_overlap("normal_disabled_light", &tn_l, 1180.0, 780.0);
        // Persisted config MUST remain untouched (`true`) even though checkbox renders unchecked!
        assert!(normal_light.config.cosmic_duty_limit_enabled);
        assert!(
            tn_l.iter()
                .all(|t| t.text != "宇宙技能每炉上限" && t.text != "本炉剩余"),
            "legacy Cosmic controls must be removed"
        );
        let cb_lbl_n = tn_l
            .iter()
            .find(|t| t.text == "宇宙技能限制")
            .expect("宇宙技能限制 on normal craft");
        let used_n = tn_l
            .iter()
            .find(|t| t.text == "已用 —")
            .expect("已用 — on normal craft");
        let hero_n = tn_l
            .iter()
            .find(|t| t.text == "满品率")
            .expect("Hero KPI on normal craft");
        assert!(
            tn_l.iter()
                .all(|t| !t.text.starts_with("宇宙稳手") && !t.text.starts_with("奇迹之材")),
            "normal craft must not render Cosmic skill badge"
        );
        // Verify checkbox box to the left of `宇宙技能限制` uses disabled_bg (NOT accent_solid!)
        let p_light = normal_light.palette();
        let cb_box_n = rn_l
            .iter()
            .find(|r| {
                r.rect.max.x <= cb_lbl_n.rect.min.x
                    && r.rect.min.x >= cb_lbl_n.rect.min.x - 26.0
                    && (r.rect.center().y - cb_lbl_n.rect.center().y).abs() <= 4.0
                    && (r.rect.width() - 14.5).abs() <= 1.5
            })
            .expect("disabled checkbox rect on normal craft");
        assert_eq!(
            cb_box_n.fill, p_light.disabled_bg,
            "normal craft checkbox must render unchecked + disabled_bg"
        );

        let mut normal_dark = AppState::audit_live_state(true, false);
        normal_dark.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        normal_dark.live.recipe_category = crate::state::RecipeCategory::NormalHq;
        normal_dark.live.recipe_name = "雀翎巧匠头带".to_string();
        normal_dark.live.cosmic_duty_state = CosmicDutyCraftState::default();
        let (img_norm_dark, out_norm_dark) =
            render_audit::render_state_to_image(&mut normal_dark, 1180, 780);
        let tn_d = render_audit::collect_text_shapes(&out_norm_dark);
        assert_no_overlap("normal_disabled_dark", &tn_d, 1180.0, 780.0);
        let used_nd = tn_d
            .iter()
            .find(|t| t.text == "已用 —")
            .expect("已用 — on dark normal craft");

        // 2. Cosmic `宇宙稳手` craft (light, limit_enabled = true, limit = 1, pool = 2/2 -> `已用 0 [宇宙稳手 2/2]`):
        //    ZERO (0.0px) layout shift compared to Normal craft on `宇宙技能限制`, `已用`, and Hero KPI!
        let mut cosmic_en_light = AppState::audit_live_state(false, false);
        cosmic_en_light.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        cosmic_en_light.live.recipe_id = Some(37_984);
        cosmic_en_light.live.recipe_name = "应对环境用的折叠帐篷".to_string();
        cosmic_en_light.live.recipe_category = crate::state::RecipeCategory::Cosmic;
        cosmic_en_light.live.cosmic_steady_hand_charges = 2;
        cosmic_en_light.live.cosmic_steady_hand_max_charges = 2;
        let u1392_spec =
            craft_session::recipe_spec_from_id(37_984, &cosmic_en_light.effective_profile())
                .expect("r37984");
        cosmic_en_light.live.cosmic_duty_state =
            CosmicDutyCraftState::for_spec(&u1392_spec, true, 1);
        cosmic_en_light
            .live
            .cosmic_duty_state
            .sync_observed_pool_fraction(2, 2);
        let (img_cosmic_en_light, out_cosmic_en_light) =
            render_audit::render_state_to_image(&mut cosmic_en_light, 1180, 780);
        let tc_l = render_audit::collect_text_shapes(&out_cosmic_en_light);
        let rc_l = render_audit::collect_rect_shapes(&out_cosmic_en_light);
        assert_no_overlap("cosmic_normal_light", &tc_l, 1180.0, 780.0);

        let cb_lbl_c = tc_l
            .iter()
            .find(|t| t.text == "宇宙技能限制")
            .expect("宇宙技能限制 on cosmic craft");
        let used_c = tc_l
            .iter()
            .find(|t| t.text == "已用 0")
            .expect("已用 0 on cosmic craft");
        let hero_c = tc_l
            .iter()
            .find(|t| t.text == "满品率")
            .expect("Hero KPI on cosmic craft");
        assert!(
            (cb_lbl_n.rect.min.x - cb_lbl_c.rect.min.x).abs() <= 0.5
                && (cb_lbl_n.rect.min.y - cb_lbl_c.rect.min.y).abs() <= 0.5
                && (used_n.rect.min.x - used_c.rect.min.x).abs() <= 0.5
                && (used_n.rect.center().y - used_c.rect.center().y).abs() <= 2.0
                && (hero_n.rect.min.y - hero_c.rect.min.y).abs() <= 0.5,
            "Normal <-> Cosmic transition must have 0.0px layout shift: cb_n={:?} cb_c={:?} used_n={:?} used_c={:?} hero_n={:?} hero_c={:?}",
            cb_lbl_n.rect,
            cb_lbl_c.rect,
            used_n.rect,
            used_c.rect,
            hero_n.rect,
            hero_c.rect
        );
        // Active checked checkbox uses accent_solid fill; decision & sidebar pills show `宇宙稳手 2/2`
        let cb_box_c = rc_l
            .iter()
            .find(|r| {
                r.rect.max.x <= cb_lbl_c.rect.min.x
                    && r.rect.min.x >= cb_lbl_c.rect.min.x - 26.0
                    && (r.rect.center().y - cb_lbl_c.rect.center().y).abs() <= 4.0
                    && (r.rect.width() - 14.5).abs() <= 1.5
            })
            .expect("checked checkbox rect on cosmic craft");
        assert_eq!(cb_box_c.fill, p_light.accent_solid);
        assert!(
            tc_l.iter()
                .any(|t| t.text == "宇宙稳手 2/2" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH),
            "decision row must display [宇宙稳手 2/2]"
        );
        assert!(
            tc_l.iter()
                .any(|t| t.text == "宇宙稳手 2/2" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH),
            "sidebar must display 宇宙稳手 2/2"
        );
        assert!(
            tc_l.iter().all(|t| !t.text.contains("可用")),
            "no Cosmic UI label should display 可用 M anymore"
        );

        // Changing stepper from 1 -> 99 (1 digit -> 2 digits) causes 0.0px shift on `已用 0`!
        cosmic_en_light.config.cosmic_duty_per_craft_limit = 99;
        let (_, out_99) = render_audit::render_state_to_image(&mut cosmic_en_light, 1180, 780);
        let t99 = render_audit::collect_text_shapes(&out_99);
        let used_99 = t99
            .iter()
            .find(|t| t.text == "已用 0")
            .expect("已用 0 at limit 99");
        assert!(
            (used_c.rect.min.x - used_99.rect.min.x).abs() <= 0.5,
            "1-digit -> 2-digit stepper value must cause 0.0px shift: {:?} vs {:?}",
            used_c.rect,
            used_99.rect
        );
        cosmic_en_light.config.cosmic_duty_per_craft_limit = 1;

        // 2b. Core pain-point scenario (light): limit = 1, used = 0, but in-game pool is 0/2 ->
        //     must clearly show `已用 0 [宇宙稳手 0/2]` in amber warning style (0.0px shift!).
        let mut cosmic_zero_light = AppState::audit_live_state(false, false);
        cosmic_zero_light.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        cosmic_zero_light.live.recipe_id = Some(37_984);
        cosmic_zero_light.live.recipe_name = "应对环境用的折叠帐篷".to_string();
        cosmic_zero_light.live.recipe_category = crate::state::RecipeCategory::Cosmic;
        cosmic_zero_light.live.cosmic_steady_hand_charges = 0;
        cosmic_zero_light.live.cosmic_steady_hand_max_charges = 2;
        cosmic_zero_light.live.cosmic_duty_state =
            CosmicDutyCraftState::for_spec(&u1392_spec, true, 1);
        cosmic_zero_light
            .live
            .cosmic_duty_state
            .sync_observed_pool_fraction(0, 2);
        let (img_cosmic_zero_light, out_cosmic_zero_light) =
            render_audit::render_state_to_image(&mut cosmic_zero_light, 1180, 780);
        let tcz = render_audit::collect_text_shapes(&out_cosmic_zero_light);
        let rcz = render_audit::collect_rect_shapes(&out_cosmic_zero_light);
        assert_no_overlap("cosmic_zero_pool_light", &tcz, 1180.0, 780.0);
        let used_z = tcz
            .iter()
            .find(|t| t.text == "已用 0")
            .expect("已用 0 on zero-pool cosmic craft");
        assert!(
            (used_n.rect.min.x - used_z.rect.min.x).abs() <= 0.5
                && (used_c.rect.min.y - used_z.rect.min.y).abs() <= 0.5
                && (used_n.rect.center().y - used_z.rect.center().y).abs() <= 2.0,
            "zero-pool state must have 0.0px shift: used_n={:?} used_c={:?} used_z={:?}",
            used_n.rect,
            used_c.rect,
            used_z.rect
        );
        let zero_pill_txt = tcz
            .iter()
            .find(|t| t.text == "宇宙稳手 0/2" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH)
            .expect("decision row must display [宇宙稳手 0/2]");
        let zero_pill_bg = rcz.iter().find(|r| {
            r.rect.contains(zero_pill_txt.rect.center()) && r.fill == p_light.winrate_soft
        });
        assert!(
            zero_pill_bg.is_some(),
            "[宇宙稳手 0/2] must render in amber warning fill (winrate_soft)"
        );
        assert!(
            tcz.iter()
                .any(|t| t.text == "宇宙稳手 0/2" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH),
            "sidebar must display 宇宙稳手 0/2"
        );
        assert!(
            tcz.iter().all(|t| t.text != "局内已耗尽"),
            "redundant separate 局内已耗尽 pill should not be rendered alongside [宇宙稳手 0/2]"
        );

        // 2c. Occluded / unknown `_ActionContents` scenario (dark): limit = 1, used = 0,
        //     `observed_pool_remaining == None` -> must show `已用 0 [宇宙稳手 —/2]` without
        //     fabricating a charge count, with 0.0px layout shift vs dark normal craft!
        let mut cosmic_unknown_dark = AppState::audit_live_state(true, false);
        cosmic_unknown_dark.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        cosmic_unknown_dark.live.recipe_id = Some(37_984);
        cosmic_unknown_dark.live.recipe_name = "应对环境用的折叠帐篷".to_string();
        cosmic_unknown_dark.live.recipe_category = crate::state::RecipeCategory::Cosmic;
        cosmic_unknown_dark.live.cosmic_steady_hand_charges = 2;
        cosmic_unknown_dark.live.cosmic_steady_hand_max_charges = 2;
        cosmic_unknown_dark.live.cosmic_duty_state =
            CosmicDutyCraftState::for_spec(&u1392_spec, true, 1);
        let (img_cosmic_unknown_dark, out_cosmic_unknown_dark) =
            render_audit::render_state_to_image(&mut cosmic_unknown_dark, 1180, 780);
        let tcu = render_audit::collect_text_shapes(&out_cosmic_unknown_dark);
        assert_no_overlap("cosmic_unknown_pool_dark", &tcu, 1180.0, 780.0);
        let used_u = tcu
            .iter()
            .find(|t| t.text == "已用 0")
            .expect("已用 0 on unknown-pool cosmic craft");
        assert!(
            (used_nd.rect.min.x - used_u.rect.min.x).abs() <= 0.5
                && (used_nd.rect.center().y - used_u.rect.center().y).abs() <= 2.0,
            "unknown-pool dark state must have 0.0px shift: used_nd={:?} used_u={:?}",
            used_nd.rect,
            used_u.rect
        );
        assert!(
            tcu.iter()
                .any(|t| t.text == "宇宙稳手 —/2" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH),
            "decision row must display [宇宙稳手 —/2] when _ActionContents is occluded"
        );
        assert!(
            tcu.iter()
                .any(|t| t.text == "宇宙稳手 —/2" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH),
            "sidebar must display 宇宙稳手 —/2 when _ActionContents is occluded"
        );

        // 3. Interactive `--sim` CosmicSteadyHand at both 1180x780 & narrow 800x640:
        //    no overlap, immediate re-solve when setting limit to 0 or toggling limit off.
        let mut sim_cosmic = AppState::new_for_sim(crate::sim_sandbox::SimScene::Live);
        sim_cosmic.config.theme_mode = ThemeMode::Light;
        sim_cosmic.update(Message::SimNewCraft(SimRecipeKind::CosmicSteadyHand));
        assert!(sim_cosmic.live.cosmic_duty_state.effective_usable());
        assert_eq!(sim_cosmic.live.cosmic_duty_state.effective_remaining(), 1);
        for (lbl, w, h) in [
            ("cosmic-1180x780", 1180u32, 780u32),
            ("cosmic-800x640", 800, 640),
        ] {
            let (_, out_c) = render_audit::render_state_to_image(&mut sim_cosmic, w, h);
            let tc = render_audit::collect_text_shapes(&out_c);
            assert_no_overlap(lbl, &tc, w as f32, h as f32);
            for needle in ["宇宙技能限制", "已用 0", "专家技能", "宇宙稳手 2/2"] {
                assert!(
                    tc.iter()
                        .any(|t| t.text == needle && t.rect.min.x > crate::ui::SIDEBAR_WIDTH),
                    "{lbl}: expected '{needle}' in main Decision pane"
                );
            }
        }
        sim_cosmic.update(Message::SetCosmicDutyPerCraftLimit(0));
        assert!(!sim_cosmic.live.cosmic_duty_state.effective_usable());
        assert!(
            sim_cosmic
                .live
                .recommendations
                .iter()
                .all(|r| r.action != craft_sim::ExpertAction::StellarSteadyHand)
        );
        // Unchecking limit switch immediately ignores per_craft_limit == 0 and unlocks SSH
        sim_cosmic.update(Message::SetCosmicDutyLimitEnabled(false));
        assert!(sim_cosmic.live.cosmic_duty_state.effective_usable());
        assert_eq!(sim_cosmic.live.cosmic_duty_state.effective_remaining(), 2);

        // 4. Dark Cosmic craft with limit unchecked (不限次), 4-charge recipe (U1396 r38199):
        //    start_x = 4 -> cur_x = 3 => `已用 1 [宇宙稳手 3/4]`, checkbox unchecked (clickable),
        //    stepper greyed out (`disabled_bg`), sidebar shows `宇宙稳手 3/4`.
        let mut cosmic_off_dark = AppState::audit_live_state(true, false);
        cosmic_off_dark.attach_synthetic_gearset(craft_sim::DoHJob::Wvr, 49_153, false, false);
        cosmic_off_dark.config.cosmic_duty_limit_enabled = false;
        cosmic_off_dark.config.cosmic_duty_per_craft_limit = 1;
        let u1396_spec =
            craft_session::recipe_spec_from_id(38_199, &cosmic_off_dark.effective_profile())
                .expect("r38199");
        cosmic_off_dark.live.recipe_id = Some(38_199);
        cosmic_off_dark.live.recipe_name = u1396_spec.name_cn.clone();
        cosmic_off_dark.live.recipe_category = crate::state::RecipeCategory::Cosmic;
        cosmic_off_dark.live.cosmic_steady_hand_charges = 3;
        cosmic_off_dark.live.cosmic_steady_hand_max_charges = 4;
        cosmic_off_dark.live.cosmic_duty_state =
            CosmicDutyCraftState::for_spec(&u1396_spec, false, 1);
        cosmic_off_dark
            .live
            .cosmic_duty_state
            .sync_observed_pool_fraction(4, 4);
        cosmic_off_dark
            .live
            .cosmic_duty_state
            .sync_observed_pool_fraction(3, 4);
        let (_img_cosmic_off_dark, out_cosmic_off_dark) =
            render_audit::render_state_to_image(&mut cosmic_off_dark, 1180, 780);
        let tcd = render_audit::collect_text_shapes(&out_cosmic_off_dark);
        let rcd = render_audit::collect_rect_shapes(&out_cosmic_off_dark);
        assert_no_overlap("cosmic_limit_off_dark", &tcd, 1180.0, 780.0);
        assert!(tcd.iter().any(|t| t.text == "已用 1"));
        assert!(
            tcd.iter()
                .any(|t| t.text == "宇宙稳手 3/4" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH)
        );
        assert!(
            tcd.iter()
                .any(|t| t.text == "宇宙稳手 3/4" && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH)
        );
        let p_dark = cosmic_off_dark.palette();
        let cb_lbl_off = tcd
            .iter()
            .find(|t| t.text == "宇宙技能限制")
            .expect("宇宙技能限制 dark off");
        let stepper_val_off = tcd
            .iter()
            .find(|t| {
                t.text == "1"
                    && t.rect.min.x > cb_lbl_off.rect.max.x
                    && (t.rect.center().y - cb_lbl_off.rect.center().y).abs() <= 4.0
            })
            .expect("stepper value 1 dark off");
        let stepper_box_off = rcd
            .iter()
            .find(|r| {
                r.rect.contains(stepper_val_off.rect.center())
                    && (r.rect.width() - 70.0).abs() <= 2.0
                    && (r.rect.height() - 22.0).abs() <= 2.0
            })
            .expect("stepper outer rect dark off");
        assert_eq!(
            stepper_box_off.fill, p_dark.disabled_bg,
            "unchecked limit must grey out the stepper with disabled_bg"
        );
        let _ = img_norm_light;

        // 5. Headless 4-PNG capture when `ICEXIV_WRITE_ITEM944_UI_DIR` is set
        //    (2 light + 2 dark covering 2/2, amber 0/2, unknown —/2, and non-cosmic disabled 已用 —).
        if let Ok(out_dir_str) = std::env::var("ICEXIV_WRITE_ITEM944_UI_DIR") {
            let out_dir = std::path::PathBuf::from(out_dir_str);
            std::fs::create_dir_all(&out_dir).expect("create item944-ui dir");
            img_cosmic_en_light
                .save(out_dir.join("cosmic-normal-light.png"))
                .expect("save cosmic-normal-light.png");
            img_cosmic_zero_light
                .save(out_dir.join("cosmic-zero-pool-light.png"))
                .expect("save cosmic-zero-pool-light.png");
            img_cosmic_unknown_dark
                .save(out_dir.join("cosmic-unknown-pool-dark.png"))
                .expect("save cosmic-unknown-pool-dark.png");
            img_norm_dark
                .save(out_dir.join("normal-disabled-dark.png"))
                .expect("save normal-disabled-dark.png");
        }
    }

    #[test]
    fn cosmic_bug2_stop_and_start_monitoring_clears_live_cosmic_duty_state() {
        use craft_session::{CosmicDutyActionKind, CosmicDutyCraftState};

        let mut state = AppState::new_isolated(None);
        let u1392_spec = craft_session::recipe_spec_from_id(37_984, &state.effective_profile())
            .expect("U1392 r37984");
        state.live.cosmic_duty_state = CosmicDutyCraftState::for_spec(&u1392_spec, true, 1);
        state.live.cosmic_duty_state.sync_uses_this_craft(1);
        assert_eq!(
            state.live.cosmic_duty_state.action_kind,
            Some(CosmicDutyActionKind::StellarSteadyHand)
        );
        assert_eq!(state.live.cosmic_duty_state.used_this_craft, 1);

        // User changes persistent limit to 2 while monitoring
        state.update(Message::SetCosmicDutyPerCraftLimit(2));
        assert_eq!(state.config.cosmic_duty_per_craft_limit, 2);
        assert_eq!(state.live.cosmic_duty_state.per_craft_limit, 2);
        assert_eq!(state.live.cosmic_duty_state.effective_remaining(), 1);

        // Stopping monitoring resets live.cosmic_duty_state to Default while preserving persisted config
        state.stop_monitoring();
        assert_eq!(
            state.live.cosmic_duty_state,
            CosmicDutyCraftState::default(),
            "stop_monitoring must reset live.cosmic_duty_state to Default"
        );
        assert_eq!(state.config.cosmic_duty_per_craft_limit, 2);

        // Starting monitoring starts clean with persisted limit (2) and used = 0
        state.start_monitoring();
        let fresh_cfg = state.build_worker_config();
        state.stop_monitoring();
        assert!(fresh_cfg.cosmic_duty_limit_enabled);
        assert_eq!(fresh_cfg.cosmic_duty_per_craft_limit, 2);

        // Feed fresh_cfg into a brand-new LiveCopilotPipeline on U1392: used == 0, limit == 2
        let mut fresh_pipeline = runtime::LiveCopilotPipeline::new(u1392_spec.clone(), 0);
        let mut pinned_cfg = fresh_cfg;
        pinned_cfg.pinned_spec = Some(u1392_spec.clone());
        let obs_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(u1392_spec.max_durability),
                u32::from(u1392_spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, u1392_spec.max_progress)),
            quality: Some(ValuePair::new(0, u1392_spec.max_quality)),
            cp: Some(ValuePair::new(
                u32::from(u1392_spec.max_cp),
                u32::from(u1392_spec.max_cp),
            )),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(vision::ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let p_new = fresh_pipeline
            .ingest_sample(
                "mock",
                "FFXIV",
                obs_s1,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &pinned_cfg,
                None,
                1_000,
                None,
            )
            .expect("new craft after restart");
        assert_eq!(p_new.cosmic_duty_state.used_this_craft, 0);
        assert_eq!(p_new.cosmic_duty_state.effective_limit(), 2);
        assert_eq!(p_new.cosmic_duty_state.effective_remaining(), 2);
        assert!(p_new.cosmic_duty_state.effective_usable());

        // ClearHistoryDb also resets live.cosmic_duty_state cleanly
        state.live.cosmic_duty_state = CosmicDutyCraftState::for_spec(&u1392_spec, true, 2);
        state.update(Message::ClearHistoryDb);
        assert_eq!(
            state.live.cosmic_duty_state,
            CosmicDutyCraftState::default()
        );
    }

    #[test]
    fn cosmic_bug3_entering_suspended_clears_duty_availability_pending() {
        use ffprofile::DutyActionLayoutMode;
        use vision::{
            DutyActionIconKind, DutySteadyHandObservation, DutySteadyHandObservationSource,
            HotbarGcdReading, IconAvailabilityState, ObservedCraftingBuffs,
        };

        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 664,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let u1392_spec = craft_session::recipe_spec_from_id(37_984, &prof).expect("r37984");
        let cfg = SharedWorkerConfig {
            job: DoHJob::Crp,
            profile: prof,
            pinned_spec: Some(u1392_spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: 1,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 1,
            solver_rev: 1,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        };
        let mut pipeline = runtime::LiveCopilotPipeline::new(u1392_spec.clone(), 0);
        let gcd_off = HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 8,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.4,
        };
        let mk_avail = |avail: IconAvailabilityState| DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Dual,
            layout_confidence: 0.96,
            observed_charges: None,
            ocr_fraction: None,
            icon_mean_value: if avail == IconAvailabilityState::Disabled {
                0.29
            } else {
                0.61
            },
            icon_p90_value: if avail == IconAvailabilityState::Disabled {
                0.45
            } else {
                0.90
            },
            icon_mean_chroma: if avail == IconAvailabilityState::Disabled {
                0.11
            } else {
                0.24
            },
            icon_p90_chroma: if avail == IconAvailabilityState::Disabled {
                0.18
            } else {
                0.35
            },
            detected_icon_kind: DutyActionIconKind::StellarSteadyHand,
            icon_kind_confidence: 0.95,
            availability_state: avail,
            source: if avail == IconAvailabilityState::Disabled {
                DutySteadyHandObservationSource::GreyedOutIcon
            } else {
                DutySteadyHandObservationSource::ChargeFractionOcr
            },
            confidence: 0.95,
        };
        let obs_open = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(u1392_spec.max_durability),
                u32::from(u1392_spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, u1392_spec.max_progress)),
            quality: Some(ValuePair::new(0, u1392_spec.max_quality)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let obs_closed = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };

        // 1. Open craft in settled Bright state, then advance 1 real action (Step 2 Veneration)
        //    so the craft is started (`db_opened == true`) and window occlusion enters `Suspended`.
        let p0 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_open.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail(IconAvailabilityState::Bright)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("open");
        assert_eq!(p0.cosmic_duty_state.effective_remaining(), 1);
        assert!(!p0.cosmic_duty_state.action_contents_exhausted);

        let obs_step2 = SynthesisObservation {
            step: Some(2),
            cp: Some(ValuePair::new(646, 664)),
            observed_buffs: Some(ObservedCraftingBuffs {
                veneration: 4,
                confidence: 0.99,
                ..Default::default()
            }),
            ..obs_open
        };
        for ts in [1_100u64, 1_180] {
            let p_s2 = pipeline
                .ingest_sample_with_duty(
                    "mock",
                    "FFXIV",
                    obs_step2.clone(),
                    None,
                    Some(gcd_off),
                    Some(mk_avail(IconAvailabilityState::Bright)),
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    SynthesisWindowRois::default(),
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    ts,
                    None,
                )
                .expect("step 2 veneration");
            assert!(!p_s2.cosmic_duty_state.action_contents_exhausted);
        }

        // 2. Pre-occlusion 1-frame Disabled noise (count = 1, must NOT commit yet)
        let p_pre = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step2.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail(IconAvailabilityState::Disabled)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_250,
                None,
            )
            .expect("pre-occlusion noise");
        assert!(!p_pre.cosmic_duty_state.action_contents_exhausted);

        // 3. Window occluded -> enters SessionPhase::Suspended (must clear duty_availability_pending!)
        let p_susp = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_closed,
                None,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &cfg,
                None,
                1_500,
                None,
            )
            .expect("suspended");
        assert_eq!(
            p_susp.session_snapshot.phase,
            craft_session::SessionPhase::Suspended
        );
        assert!(!p_susp.cosmic_duty_state.action_contents_exhausted);

        // 4. Resume same craft with 1 frame of Disabled noise: MUST NOT combine with pre-occlusion frame!
        let p_res1 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step2.clone(),
                None,
                Some(gcd_off),
                Some(mk_avail(IconAvailabilityState::Disabled)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_750,
                None,
            )
            .expect("resume noise 1");
        assert!(
            !p_res1.cosmic_duty_state.action_contents_exhausted,
            "1 pre-occlusion frame + 1 post-resume frame across Suspended must NOT flip action_contents_exhausted"
        );
        assert!(p_res1.cosmic_duty_state.effective_usable());

        // 5. A 2nd consecutive Disabled frame after resume DOES confirm exhaustion cleanly
        let p_res2 = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step2,
                None,
                Some(gcd_off),
                Some(mk_avail(IconAvailabilityState::Disabled)),
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                2_000,
                None,
            )
            .expect("resume confirm 2");
        assert!(p_res2.cosmic_duty_state.action_contents_exhausted);
        assert!(!p_res2.cosmic_duty_state.effective_usable());
    }

    #[test]
    fn cosmic_xy_diff_pipeline_debouncing_suspended_reset_and_zero_pool() {
        use ffprofile::DutyActionLayoutMode;
        use vision::{
            DutyActionIconKind, DutySteadyHandObservation, DutySteadyHandObservationSource,
            HotbarGcdReading, IconAvailabilityState, ObservedCraftingBuffs,
        };

        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 664,
            manipulation: true,
            ..CrafterProfile::default()
        };
        // U1396 (CRP r38199): StellarSteadyHand max_charges = 4
        let u1396_spec = craft_session::recipe_spec_from_id(38_199, &prof).expect("r38199");
        assert_eq!(u1396_spec.stellar_steady_hand_charges, 4);

        let mut cfg = SharedWorkerConfig {
            job: DoHJob::Crp,
            profile: prof,
            pinned_spec: Some(u1396_spec.clone()),
            speed_preference: SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: 2,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 1,
            solver_rev: 1,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        };
        let mut pipeline = runtime::LiveCopilotPipeline::new(u1396_spec.clone(), 0);
        let gcd_off = HotbarGcdReading {
            gcd_active: false,
            dimmed_slots: 0,
            eligible_slots: 8,
            dimmed_ratio: 0.0,
            median_v_ratio: 1.0,
            baseline_ready: true,
            elapsed_ms: 0.4,
        };
        let mk_frac = |cur: u8, max: u8| DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Dual,
            layout_confidence: 0.85,
            observed_charges: Some(cur),
            ocr_fraction: Some((cur, max)),
            icon_mean_value: if cur == 0 { 0.29 } else { 0.56 },
            icon_p90_value: if cur == 0 { 0.45 } else { 0.85 },
            icon_mean_chroma: if cur == 0 { 0.10 } else { 0.20 },
            icon_p90_chroma: if cur == 0 { 0.16 } else { 0.30 },
            detected_icon_kind: if cur == 0 {
                DutyActionIconKind::Unknown
            } else {
                DutyActionIconKind::StellarSteadyHand
            },
            icon_kind_confidence: if cur == 0 { 0.0 } else { 0.80 },
            availability_state: if cur == 0 {
                IconAvailabilityState::Disabled
            } else {
                IconAvailabilityState::Bright
            },
            source: DutySteadyHandObservationSource::ChargeFractionOcr,
            confidence: 0.88,
        };
        let obs_s1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(u1396_spec.max_durability),
                u32::from(u1396_spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, u1396_spec.max_progress)),
            quality: Some(ValuePair::new(0, u1396_spec.max_quality)),
            cp: Some(ValuePair::new(664, 664)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: Some(ObservedCraftingBuffs::confirmed_empty()),
            confidence: 0.99,
        };
        let obs_s2 = SynthesisObservation {
            step: Some(2),
            cp: Some(ValuePair::new(646, 664)),
            observed_buffs: Some(ObservedCraftingBuffs {
                veneration: 4,
                confidence: 0.99,
                ..Default::default()
            }),
            ..obs_s1
        };
        let obs_closed = SynthesisObservation {
            window_open: false,
            ..Default::default()
        };

        let feed = |pipe: &mut runtime::LiveCopilotPipeline,
                    obs: SynthesisObservation,
                    duty: Option<DutySteadyHandObservation>,
                    ts: u64,
                    c: &SharedWorkerConfig| {
            pipe.ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs,
                None,
                Some(gcd_off),
                duty,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                c,
                None,
                ts,
                None,
            )
            .expect("ingest")
        };

        // 1. Anchor `4/4` over 2 frames: start_x = 4, cur_x = 4, used = 0, effective = 2
        let p1 = feed(
            &mut pipeline,
            obs_s1.clone(),
            Some(mk_frac(4, 4)),
            1_000,
            &cfg,
        );
        assert_eq!(p1.cosmic_duty_state.start_charges_observed, None);
        let p2 = feed(
            &mut pipeline,
            obs_s1.clone(),
            Some(mk_frac(4, 4)),
            1_100,
            &cfg,
        );
        assert_eq!(p2.cosmic_duty_state.start_charges_observed, Some(4));
        assert_eq!(p2.cosmic_duty_state.observed_pool_remaining, Some(4));
        assert_eq!(p2.cosmic_duty_state.used_this_craft, 0);
        assert_eq!(p2.cosmic_duty_state.effective_remaining(), 2);

        // Advance to Step 2 so `db_opened == true` (allows entering Suspended cleanly)
        let _ = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(4, 4)),
            1_200,
            &cfg,
        );
        let _ = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(4, 4)),
            1_300,
            &cfg,
        );

        // 2. Single-frame OCR noise `3/4` then back to `4/4` must NOT pollute state
        let p_n1 = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(3, 4)),
            1_400,
            &cfg,
        );
        assert_eq!(p_n1.cosmic_duty_state.used_this_craft, 0);
        let p_n2 = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(4, 4)),
            1_500,
            &cfg,
        );
        assert_eq!(p_n2.cosmic_duty_state.used_this_craft, 0);

        // 3. Genuine 2-frame `3/4` updates used_this_craft = 1, effective_remaining = 1
        let _ = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(3, 4)),
            1_600,
            &cfg,
        );
        let p_u1 = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(3, 4)),
            1_700,
            &cfg,
        );
        assert_eq!(p_u1.cosmic_duty_state.observed_pool_remaining, Some(3));
        assert_eq!(p_u1.cosmic_duty_state.used_this_craft, 1);
        assert_eq!(p_u1.cosmic_duty_state.effective_remaining(), 1);

        // 4. Upward 2-frame OCR glitch `4/4` is strictly rejected (monotonic non-increasing)
        let _ = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(4, 4)),
            1_800,
            &cfg,
        );
        let p_up = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(4, 4)),
            1_900,
            &cfg,
        );
        assert_eq!(p_up.cosmic_duty_state.observed_pool_remaining, Some(3));
        assert_eq!(p_up.cosmic_duty_state.used_this_craft, 1);

        // 5. 1 pre-occlusion `2/4` frame -> Suspended clears `duty_charge_value_pending` ->
        //    1 post-resume `2/4` frame must NOT combine across Suspended!
        let _ = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(2, 4)),
            2_000,
            &cfg,
        );
        assert_eq!(pipeline.cosmic_duty_state().used_this_craft, 1);
        let p_susp = pipeline
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_closed,
                None,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(false),
                false,
                None,
                &cfg,
                None,
                2_100,
                None,
            )
            .expect("suspended");
        assert_eq!(
            p_susp.session_snapshot.phase,
            craft_session::SessionPhase::Suspended
        );

        let p_res1 = feed(
            &mut pipeline,
            obs_s2.clone(),
            Some(mk_frac(2, 4)),
            2_200,
            &cfg,
        );
        assert_eq!(
            p_res1.cosmic_duty_state.used_this_craft, 1,
            "entering Suspended must clear duty_charge_value_pending"
        );
        let p_res2 = feed(&mut pipeline, obs_s2, Some(mk_frac(2, 4)), 2_300, &cfg);
        assert_eq!(p_res2.cosmic_duty_state.observed_pool_remaining, Some(2));
        assert_eq!(p_res2.cosmic_duty_state.used_this_craft, 2);
        assert_eq!(p_res2.cosmic_duty_state.effective_remaining(), 0);
        assert!(!p_res2.cosmic_duty_state.effective_usable());

        // 6. New craft (reset_seq bumps) with limit = 1 and 2-frame `0/4` at start ->
        //    used = 0, pool = 0, effective = 0, exhausted = true, solver never recommends SSH!
        cfg.cosmic_duty_per_craft_limit = 1;
        cfg.reset_seq = 2;
        let _ = feed(
            &mut pipeline,
            obs_s1.clone(),
            Some(mk_frac(0, 4)),
            3_000,
            &cfg,
        );
        let p_zero = feed(&mut pipeline, obs_s1, Some(mk_frac(0, 4)), 3_100, &cfg);
        assert_eq!(p_zero.cosmic_duty_state.start_charges_observed, Some(0));
        assert_eq!(p_zero.cosmic_duty_state.observed_pool_remaining, Some(0));
        assert_eq!(p_zero.cosmic_duty_state.used_this_craft, 0);
        assert!(p_zero.cosmic_duty_state.action_contents_exhausted);
        assert_eq!(p_zero.cosmic_duty_state.effective_remaining(), 0);
        assert!(!p_zero.cosmic_duty_state.effective_usable());
        if let Some(ref out) = p_zero.solve_output {
            assert!(
                out.recommendations
                    .iter()
                    .all(|r| r.action != craft_sim::ExpertAction::StellarSteadyHand),
                "solver must never recommend StellarSteadyHand when pool is 0/4"
            );
        }
    }

    #[test]
    fn cosmic_bug4_overlay_duty_charges_align_with_per_craft_budget() {
        use craft_session::CosmicDutyCraftState;
        use ffprofile::DutyActionLayoutMode;

        let mut s = AppState::new_isolated(None);
        let mk_entry = |name: &str, x_pct: f32, y_pct: f32, w: u16, h: u16, scale: f32| {
            let mut b = vec![0u8; 28];
            let hash = icexiv_data::dat::addon_name_crc(name);
            b[0..4].copy_from_slice(&hash.to_le_bytes());
            b[4..8].copy_from_slice(&x_pct.to_le_bytes());
            b[8..12].copy_from_slice(&y_pct.to_le_bytes());
            b[12..16].copy_from_slice(&scale.to_le_bytes());
            b[16..20].copy_from_slice(&0u32.to_le_bytes());
            b[20..22].copy_from_slice(&w.to_le_bytes());
            b[22..24].copy_from_slice(&h.to_le_bytes());
            b[24] = icexiv_data::dat::AddonAnchor::Center as u8;
            b[25] = 3;
            b[27] = 255;
            b
        };
        let mut raw_addon = vec![0u8; 0x70];
        raw_addon[16..20].copy_from_slice(b"ADDN");
        raw_addon[0x60..0x64].copy_from_slice(&1u32.to_le_bytes());
        raw_addon.extend_from_slice(&mk_entry("_ActionContents", 50.0, 74.0, 180, 120, 1.3));
        raw_addon.extend_from_slice(&16u32.to_le_bytes());
        raw_addon.extend_from_slice(&1u32.to_le_bytes());
        raw_addon.extend_from_slice(&2u16.to_le_bytes());
        raw_addon.extend_from_slice(&1u16.to_le_bytes());
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
        raw_addon.extend_from_slice(&0u32.to_le_bytes());
        let addon = icexiv_data::dat::AddonData::parse(&raw_addon).expect("parse addon");
        s.dat_snapshot = Some(ffprofile::FfxivProfileSnapshot {
            config_dir: PathBuf::from("mock"),
            character_dir: PathBuf::from("mock/SYNTH"),
            character_id: "SYNTH".to_string(),
            cfg: icexiv_data::dat::FfxivCfg {
                screen_width: 1440,
                screen_height: 820,
                ..Default::default()
            },
            addon,
            hotbar: Default::default(),
            common: Default::default(),
            keybind: Default::default(),
            control_mode: ffprofile::ControlMode::KeyboardMouse,
            control0: None,
            control1: None,
            gearset: None,
            file_timestamps: Default::default(),
            loaded_at: std::time::SystemTime::now(),
        });
        s.live.frame_size = Some((1440, 820));
        s.live.duty_action_layout_mode = DutyActionLayoutMode::Dual;
        s.live.is_crafting = true;
        s.live.recipe_identified = true;
        s.live.last_observation = Some(SynthesisObservation {
            window_open: true,
            step: Some(1),
            ..Default::default()
        });
        s.config.overlay_preset = crate::config::OverlayPresetMode::Debug;
        s.config.overlay_layers =
            crate::config::OverlayLayerFlags::from_preset(crate::config::OverlayPresetMode::Debug);

        let mut spec = damaged_waterway_component_preset(&s.effective_profile());
        spec.stellar_steady_hand_charges = 3;
        spec.material_miracle_charges = 0;
        // Raw tracker shows 3/3 while per-craft limit caps to 1
        s.live.cosmic_steady_hand_charges = 3;
        s.live.cosmic_steady_hand_max_charges = 3;

        let overlay_label_contains = |st: &AppState, needle: &str| -> bool {
            let scene = st.build_live_overlay_scene();
            scene.items.iter().any(|item| {
                matches!(
                    &item.primitive,
                    overlay::OverlayPrimitive::Label { text, .. } if text.contains(needle)
                )
            })
        };

        // 1. limit_enabled=true, limit=1 on 3-charge recipe: overlay MUST show 1/3 (not 3/3!)
        s.live.cosmic_duty_state = CosmicDutyCraftState::for_spec(&spec, true, 1);
        assert!(
            overlay_label_contains(&s, "特殊1 · 1/3"),
            "limit=1 must show 特殊1 · 1/3 on overlay"
        );
        assert!(!overlay_label_contains(&s, "特殊1 · 3/3"));

        // 2. After 1 use, overlay MUST show 不可用(0/3); bumping limit to 2 immediately shows 1/3
        s.live.cosmic_steady_hand_charges = 2;
        s.live.cosmic_duty_state.sync_uses_this_craft(1);
        assert!(
            overlay_label_contains(&s, "特殊1 · 不可用(0/3)"),
            "used=1 at limit=1 must show 特殊1 · 不可用(0/3)"
        );
        s.live.cosmic_duty_state.sync_limit_config(true, 2);
        assert!(overlay_label_contains(&s, "特殊1 · 1/3"));

        // 3. limit_enabled=false with 1 use -> shows physical remaining 2/3; after 3 uses -> 不可用(0/3)
        s.live.cosmic_duty_state = CosmicDutyCraftState::for_spec(&spec, false, 1);
        s.live.cosmic_duty_state.sync_uses_this_craft(1);
        assert!(
            overlay_label_contains(&s, "特殊1 · 2/3"),
            "limit off with used=1/max=3 must show 特殊1 · 2/3"
        );
        s.live.cosmic_duty_state.sync_uses_this_craft(3);
        assert!(
            overlay_label_contains(&s, "特殊1 · 不可用(0/3)"),
            "limit off with used=3/max=3 must show 特殊1 · 不可用(0/3)"
        );

        // 4. Exhausted `_ActionContents` -> 不可用(0/3) even when limit_enabled=false
        s.live.cosmic_duty_state = CosmicDutyCraftState::for_spec(&spec, false, 2);
        s.live.cosmic_duty_state.set_action_contents_exhausted(true);
        assert!(overlay_label_contains(&s, "特殊1 · 不可用(0/3)"));
    }

    #[test]
    fn cosmic_bug5_rl_features_consistent_for_cosmic_collectable_and_hq() {
        use craft_rl::{CraftStateExtView, StaticFeatureContextV1};
        use craft_sim::{ExpertState, UtilityWeights};

        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 664,
            manipulation: true,
            ..CrafterProfile::default()
        };

        // 1. Cosmic collectable U1392 (r37984, refin [50, 60, 85])
        let coll_spec = craft_session::recipe_spec_from_id(37_984, &prof).expect("r37984");
        let coll_st = ExpertState::initial(&coll_spec);
        let coll_ctx = StaticFeatureContextV1::from_spec(&coll_spec, 0.5, false);
        let coll_f = coll_ctx.encode(CraftStateExtView::from_state_and_spec(&coll_st, &coll_spec));
        assert_eq!(coll_f[121], 0.0, "w_hq must be 0.0 for cosmic collectable");
        assert!((coll_f[122] - 0.30).abs() < 1e-5);
        assert!((coll_f[123] - 0.40).abs() < 1e-5);
        assert!((coll_f[124] - 0.30).abs() < 1e-5);
        assert_eq!(coll_f[127], 1.0, "is_multi_tier must be 1.0");
        assert_eq!(
            coll_spec
                .effective_utility_weights()
                .effective_max_quality_goal(&coll_spec, coll_spec.effective_quality_tiers()),
            coll_spec.max_quality,
            "goal_q must remain 100% max_quality for full 1000-pt score"
        );

        // 2. Cosmic Normal HQ (r38124)
        let hq_spec = craft_session::recipe_spec_from_id(38_124, &prof).expect("r38124");
        let hq_st = ExpertState::initial(&hq_spec);
        let hq_ctx = StaticFeatureContextV1::from_spec(&hq_spec, 0.5, false);
        let hq_f = hq_ctx.encode(CraftStateExtView::from_state_and_spec(&hq_st, &hq_spec));
        assert_eq!(
            hq_spec.utility_weights,
            UtilityWeights::hq_with_full_bonus(0.25)
        );
        assert!((hq_f[121] - 0.75).abs() < 1e-5, "w_hq must be 0.75");
        assert_eq!(hq_f[122], 0.0);
        assert_eq!(hq_f[123], 0.0);
        assert!((hq_f[124] - 0.25).abs() < 1e-5);
        assert_eq!(hq_f[127], 0.0, "is_multi_tier must be 0.0 for Normal HQ");
    }

    #[test]
    fn experimental_cosmic_mission_config_default_off_and_roundtrip_isolated() {
        let dir = std::env::temp_dir().join(format!(
            "icexiv-cosmic-cfg-test-{}-{}",
            std::process::id(),
            telemetry::unix_timestamp_ms()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let cfg_path = dir.join("config.json");

        // 1. Legacy config without experimental field defaults to false
        std::fs::write(&cfg_path, r#"{"schema_version": 1}"#).expect("write legacy");
        let (loaded, _, _) = config::AppConfig::load_from_with_status(&cfg_path);
        assert!(!loaded.experimental_cosmic_mission_mode);

        // 2. Roundtrip true -> reload -> true
        let mut cfg = config::AppConfig::default();
        assert!(!cfg.experimental_cosmic_mission_mode);
        cfg.experimental_cosmic_mission_mode = true;
        cfg.save_to(&cfg_path).expect("save");
        let (reloaded, _, _) = config::AppConfig::load_from_with_status(&cfg_path);
        assert!(reloaded.experimental_cosmic_mission_mode);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn experimental_cosmic_mission_pipeline_gating_clean_start_and_fallback() {
        use craft_session::{CosmicFallbackReason, CosmicMissionState};
        use craft_sim::{CraftCondition, CrafterProfile, DoHJob};
        use ffprofile::GeometryCalibration;
        use runtime::{LiveCopilotPipeline, SharedWorkerConfig};
        use vision::{SynthesisObservation, SynthesisWindowRois, ValuePair};

        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };
        let u1060_spec = craft_session::recipe_spec_from_id(37_520, &prof).expect("r37520 U1060");
        let mut cfg = SharedWorkerConfig {
            job: DoHJob::Crp,
            profile: prof,
            pinned_spec: Some(u1060_spec.clone()),
            speed_preference: craft_rl::SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: 1,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        };
        let obs_step1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(
                u32::from(u1060_spec.max_durability),
                u32::from(u1060_spec.max_durability),
            )),
            progress: Some(ValuePair::new(0, u1060_spec.max_progress)),
            quality: Some(ValuePair::new(0, u1060_spec.max_quality)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.99,
        };

        // 1. Toggle OFF: cosmic_mission_snapshot stays strictly Idle & empty
        let mut pl = LiveCopilotPipeline::new(u1060_spec.clone(), cfg.reset_seq);
        let p_off = pl
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                None,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                1_000,
                None,
            )
            .expect("off frame");
        assert_eq!(
            p_off.cosmic_mission_snapshot.state,
            CosmicMissionState::Idle
        );
        assert!(p_off.cosmic_mission_snapshot.directive.is_none());

        // 2. Toggle ON without WKSMission armed -> clean mid-craft fallback (never guesses!)
        cfg.experimental_cosmic_mission_mode = true;
        cfg.reset_seq = 2;
        let p_fb = pl
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                None,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                2_000,
                None,
            )
            .expect("fallback frame");
        assert!(matches!(
            p_fb.cosmic_mission_snapshot.state,
            CosmicMissionState::FallbackSingleCraft {
                mission_id: Some(1060),
                reason: CosmicFallbackReason::MidCraftJoin,
                ..
            }
        ));
        assert!(p_fb.cosmic_mission_snapshot.directive.is_none());

        // 3. WKSMission board 2f open clears stale FallbackSingleCraft and immediately enters
        //    ArmedFromMissionBoard(board_open=true), then 2f closed enters waiting-for-craft
        //    ready state (board_open=false) -> Step #1 enters Active!
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, 5_000);
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, 5_200);
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: true,
                armed_at_ms: 5_200,
            }
        );
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Crp, 5_400);
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Crp, 5_600);
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms: 5_600,
            }
        );
        cfg.reset_seq = 3;
        let p_act = pl
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                None,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                6_000,
                None,
            )
            .expect("active frame");
        assert!(p_act.cosmic_mission_snapshot.state.is_active());
        assert!(p_act.cosmic_mission_snapshot.directive.is_some());

        // 4. Fast WKSMission open -> immediate Synthesis open (0 closed idle frames):
        //    `flush_cosmic_mission_board_closed_on_craft_open` must arm ArmedFromMissionBoard
        //    before CraftOpened so fast clicks never fall back to single-craft mode!
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, 9_000);
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, 9_220);
        assert!(pl.is_cosmic_mission_board_tracking_active());
        assert!(pl.flush_cosmic_mission_board_closed_on_craft_open(9_400));
        assert!(!pl.is_cosmic_mission_board_tracking_active());
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms: 9_400,
            }
        );
        cfg.reset_seq = 4;
        let p_fast = pl
            .ingest_sample_with_duty(
                "mock",
                "FFXIV",
                obs_step1,
                None,
                None,
                None,
                1.0,
                1.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &cfg,
                None,
                9_500,
                None,
            )
            .expect("fast-open active frame");
        assert!(p_fast.cosmic_mission_snapshot.state.is_active());
        assert!(p_fast.cosmic_mission_snapshot.directive.is_some());
    }

    #[test]
    fn experimental_cosmic_mission_headless_ui_render_and_visual_qa() {
        let out_dir = std::env::var_os("ICEXIV_COSMIC_QA_OUT_DIR").map(std::path::PathBuf::from);
        if let Some(ref d) = out_dir {
            std::fs::create_dir_all(d).expect("create QA out dir");
        }

        for (theme_slug, dark) in [("light", false), ("dark", true)] {
            // 1a. Settings -> Experimental top-level tab (light & dark, single-row 5-tab bar)
            let mut s_set = state::AppState::audit_settings_state(dark);
            s_set.settings_tab = state::SettingsTab::Experimental;
            s_set.config.experimental_cosmic_mission_mode = true;
            let (img_set, out_set) = render_audit::render_state_to_image(&mut s_set, 1180, 860);
            let texts_set = render_audit::collect_text_shapes(&out_set);
            let expected_tabs = [
                "常规与浮层",
                "游戏与目录",
                "模型与更新",
                "记录与高级",
                "实验性",
            ];
            let mut tab_ys = Vec::new();
            for lbl in expected_tabs {
                let item = texts_set.iter().find(|t| t.text == lbl).unwrap_or_else(|| {
                    panic!("Settings header must render tab {lbl} ({theme_slug})")
                });
                assert!(
                    item.rect.max.x <= 1180.0,
                    "Settings tab {lbl} must not overflow canvas ({theme_slug}): {:?}",
                    item.rect
                );
                tab_ys.push(item.rect.center().y);
            }
            let min_y = tab_ys.iter().copied().fold(f32::INFINITY, f32::min);
            let max_y = tab_ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (max_y - min_y) <= 2.0,
                "All 5 Settings tabs must remain on one row without wrapping ({theme_slug}): {tab_ys:?}"
            );
            assert!(
                texts_set.iter().any(|t| t.text.contains("实验性功能")),
                "Settings Experimental tab must render 实验性功能 card ({theme_slug})"
            );
            assert!(
                texts_set
                    .iter()
                    .any(|t| t.text.contains("宇宙探索任务级模式")),
                "Settings Experimental tab must render cosmic mission toggle ({theme_slug})"
            );
            if let Some(ref d) = out_dir {
                img_set
                    .save(d.join(format!("settings-experimental-{theme_slug}.png")))
                    .expect("save settings experimental png");
            }

            // 1b. Settings -> Advanced tab must no longer embed 实验性功能 card
            let mut s_adv = state::AppState::audit_settings_state(dark);
            s_adv.settings_tab = state::SettingsTab::Advanced;
            s_adv.config.experimental_cosmic_mission_mode = true;
            let (_img_adv, out_adv) = render_audit::render_state_to_image(&mut s_adv, 1180, 860);
            let texts_adv = render_audit::collect_text_shapes(&out_adv);
            assert!(
                !texts_adv.iter().any(|t| t.text.contains("实验性功能")),
                "Settings Advanced tab must not render 实验性功能 card after splitting Experimental tab ({theme_slug})"
            );

            // 2. Live U1060 Active (right slim mission strip + left collapsible sidebar tree)
            let mut s_u1060 = state::AppState::new_for_sim(sim_sandbox::SimScene::CosmicU1060);
            s_u1060.config.theme_mode = if dark {
                config::ThemeMode::Dark
            } else {
                config::ThemeMode::Light
            };
            let (img_u1060, out_u1060) =
                render_audit::render_state_to_image(&mut s_u1060, 1180, 820);
            let texts_u1060 = render_audit::collect_text_shapes(&out_u1060);
            assert!(
                texts_u1060.iter().any(|t| t.text.contains("宇宙任务")),
                "Active U1060 must render right-pane cosmic mission strip ({theme_slug})"
            );
            assert!(
                texts_u1060.iter().any(|t| t.text.contains("补分目标")),
                "Active U1060 Craft #2 must render dynamic makeup target badge ({theme_slug})"
            );
            assert!(
                texts_u1060.iter().any(|t| t.text == "达标率"),
                "Active U1060 Craft #2 hero card must display 达标率 instead of 满品率 ({theme_slug})"
            );
            assert!(
                texts_u1060.iter().any(|t| t.text == "预估 / 目标")
                    && texts_u1060.iter().any(|t| t.text.contains("(60%)")),
                "Active U1060 Craft #2 hero card must display explicit makeup quality target (60%) ({theme_slug})"
            );
            assert!(
                texts_u1060
                    .iter()
                    .any(|t| t.text.contains("任务模式自动调度")),
                "Active Cosmic mission must show auto-managed duty row without conflicting controls ({theme_slug})"
            );
            assert!(
                texts_u1060
                    .iter()
                    .any(|t| t.text == "已用 0" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH),
                "Active U1060 Craft #2 decision row must show unified 已用 0 ({theme_slug})"
            );
            assert!(
                texts_u1060
                    .iter()
                    .any(|t| t.text == "宇宙稳手 0/1" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH)
                    && texts_u1060
                        .iter()
                        .any(|t| t.text == "宇宙稳手 0/1"
                            && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH),
                "Active U1060 Craft #2 must show unified [宇宙稳手 0/1] in both decision row and sidebar ({theme_slug})"
            );
            assert!(
                texts_u1060
                    .iter()
                    .all(|t| t.text != "局内已耗尽" && !t.text.contains("可用")),
                "Active U1060 Craft #2 must not render legacy 局内已耗尽 or 可用 M labels ({theme_slug})"
            );
            if let Some(ref d) = out_dir {
                img_u1060
                    .save(d.join(format!("cosmic-u1060-active-{theme_slug}.png")))
                    .expect("save u1060 png");
            }

            // 3. Live U1396 Mastery 3-Stage Active (Stage 2 1.5x)
            let mut s_u1396 = state::AppState::new_for_sim(sim_sandbox::SimScene::CosmicU1396);
            s_u1396.config.theme_mode = if dark {
                config::ThemeMode::Dark
            } else {
                config::ThemeMode::Light
            };
            let (img_u1396, out_u1396) =
                render_audit::render_state_to_image(&mut s_u1396, 1180, 820);
            let texts_u1396 = render_audit::collect_text_shapes(&out_u1396);
            assert!(
                texts_u1396.iter().any(|t| t.text.contains("阶段2")),
                "U1396 Stage 2 must display 阶段2 multiplier in mission strip ({theme_slug})"
            );
            assert!(
                texts_u1396
                    .iter()
                    .any(|t| t.text == "已用 0" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH),
                "U1396 Stage 2 decision row must show unified 已用 0 ({theme_slug})"
            );
            assert!(
                texts_u1396
                    .iter()
                    .any(|t| t.text == "宇宙稳手 4/4" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH)
                    && texts_u1396
                        .iter()
                        .any(|t| t.text == "宇宙稳手 4/4"
                            && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH),
                "U1396 Stage 2 must show unified [宇宙稳手 4/4] in both decision row and sidebar ({theme_slug})"
            );
            assert!(
                texts_u1396
                    .iter()
                    .all(|t| !t.text.contains("可用") && !t.text.contains("池余")),
                "U1396 Stage 2 must NOT show legacy 可用 M or 池余 labels ({theme_slug})"
            );
            if let Some(ref d) = out_dir {
                img_u1396
                    .save(d.join(format!("cosmic-u1396-stage2-{theme_slug}.png")))
                    .expect("save u1396 png");
            }

            // 4. Live FallbackSingleCraft (soft amber banner + manual single-craft duty controls intact)
            let mut s_fb = state::AppState::new_for_sim(sim_sandbox::SimScene::CosmicFallback);
            s_fb.config.theme_mode = if dark {
                config::ThemeMode::Dark
            } else {
                config::ThemeMode::Light
            };
            let (img_fb, out_fb) = render_audit::render_state_to_image(&mut s_fb, 1180, 820);
            let texts_fb = render_audit::collect_text_shapes(&out_fb);
            assert!(
                texts_fb.iter().any(|t| t.text.contains("单炉回退")),
                "Fallback scene must render amber 单炉回退 strip ({theme_slug})"
            );
            assert!(
                texts_fb.iter().any(|t| t.text.contains("宇宙技能限制")),
                "Fallback scene must restore standard single-craft 宇宙技能限制 controls ({theme_slug})"
            );
            assert!(
                texts_fb
                    .iter()
                    .any(|t| t.text == "已用 0" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH)
                    && texts_fb.iter().any(
                        |t| t.text == "宇宙稳手 1/1" && t.rect.min.x > crate::ui::SIDEBAR_WIDTH
                    )
                    && texts_fb
                        .iter()
                        .any(|t| t.text == "宇宙稳手 1/1"
                            && t.rect.max.x <= crate::ui::SIDEBAR_WIDTH),
                "Fallback scene must display unified 已用 0 [宇宙稳手 1/1] ({theme_slug})"
            );
            if let Some(ref d) = out_dir {
                img_fb
                    .save(d.join(format!("cosmic-fallback-{theme_slug}.png")))
                    .expect("save fallback png");
            }

            // 4b. Live ArmedFromMissionBoard (board_open=true & board_open=false, light & dark)
            let mut s_armed = state::AppState::audit_live_idle_state(dark);
            s_armed.dat_snapshot = Some(ffprofile::FfxivProfileSnapshot {
                config_dir: std::path::PathBuf::from("mock"),
                character_dir: std::path::PathBuf::from("mock/ARMED"),
                character_id: "ARMED".to_string(),
                cfg: icexiv_data::dat::FfxivCfg {
                    screen_width: 3357,
                    screen_height: 1284,
                    screen_mode: 2,
                    ..Default::default()
                },
                addon: Default::default(),
                hotbar: Default::default(),
                common: Default::default(),
                keybind: Default::default(),
                control_mode: ffprofile::ControlMode::KeyboardMouse,
                control0: None,
                control1: None,
                gearset: None,
                file_timestamps: Default::default(),
                loaded_at: std::time::SystemTime::now(),
            });
            s_armed.config.experimental_cosmic_mission_mode = true;
            s_armed.live.cosmic_mission = craft_session::CosmicMissionUiSnapshot {
                state: craft_session::CosmicMissionState::ArmedFromMissionBoard {
                    board_open: true,
                    armed_at_ms: telemetry::unix_timestamp_ms().saturating_sub(2_000),
                },
                directive: None,
                history: Vec::new(),
            };
            let (img_armed_open, out_armed_open) =
                render_audit::render_state_to_image(&mut s_armed, 1180, 820);
            let texts_open = render_audit::collect_text_shapes(&out_armed_open);
            let open_tag = texts_open
                .iter()
                .find(|t| t.text == "宇宙任务")
                .unwrap_or_else(|| {
                    panic!("Armed(open) strip must render 宇宙任务 badge ({theme_slug})")
                });
            let open_msg = texts_open
                .iter()
                .find(|t| t.text == "已就绪 · 检测到探索任务面板")
                .unwrap_or_else(|| {
                    panic!(
                        "Armed(open) strip must render 已就绪 · 检测到探索任务面板 ({theme_slug})"
                    )
                });
            let open_hint = texts_open
                .iter()
                .find(|t| t.text == "点击「开始」接取任务后自动追踪")
                .unwrap_or_else(|| {
                    panic!(
                        "Armed(open) strip must render 点击「开始」接取任务后自动追踪 ({theme_slug})"
                    )
                });
            let open_cancel = texts_open
                .iter()
                .find(|t| t.text == "取消")
                .unwrap_or_else(|| {
                    panic!("Armed(open) strip must render 取消 button ({theme_slug})")
                });
            assert!(
                !texts_open
                    .iter()
                    .any(|t| t.text.contains("剩余") && t.text.ends_with("s）")),
                "Armed(open) strip must not display countdown ({theme_slug})"
            );
            let open_ys = [
                open_tag.rect.center().y,
                open_msg.rect.center().y,
                open_hint.rect.center().y,
                open_cancel.rect.center().y,
            ];
            let open_min_y = open_ys.iter().copied().fold(f32::INFINITY, f32::min);
            let open_max_y = open_ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (open_max_y - open_min_y) <= 2.5,
                "Armed(open) strip elements must align on one horizontal row ({theme_slug}): {open_ys:?}"
            );
            assert!(
                open_cancel.rect.max.x <= 1180.0
                    && open_msg.rect.max.x < open_hint.rect.min.x
                    && open_hint.rect.max.x < open_cancel.rect.min.x,
                "Armed(open) strip must not overlap or overflow ({theme_slug}): msg={:?} hint={:?} cancel={:?}",
                open_msg.rect,
                open_hint.rect,
                open_cancel.rect
            );
            if let Some(ref d) = out_dir {
                img_armed_open
                    .save(d.join(format!("cosmic-armed-open-{theme_slug}.png")))
                    .expect("save armed open png");
            }

            s_armed.live.cosmic_mission = craft_session::CosmicMissionUiSnapshot {
                state: craft_session::CosmicMissionState::ArmedFromMissionBoard {
                    board_open: false,
                    armed_at_ms: telemetry::unix_timestamp_ms().saturating_sub(7_000),
                },
                directive: None,
                history: Vec::new(),
            };
            let (img_armed, out_armed) =
                render_audit::render_state_to_image(&mut s_armed, 1180, 820);
            let texts_armed = render_audit::collect_text_shapes(&out_armed);
            let armed_tag = texts_armed
                .iter()
                .find(|t| t.text == "宇宙任务")
                .unwrap_or_else(|| panic!("Armed strip must render 宇宙任务 badge ({theme_slug})"));
            let armed_msg = texts_armed
                .iter()
                .find(|t| t.text == "已就绪 · 等待开炉")
                .unwrap_or_else(|| {
                    panic!("Armed strip must render 已就绪 · 等待开炉 ({theme_slug})")
                });
            let armed_hint = texts_armed
                .iter()
                .find(|t| t.text == "打开宇宙制作笔记或直接开炉即可追踪")
                .unwrap_or_else(|| {
                    panic!(
                        "Armed strip must render 打开宇宙制作笔记或直接开炉即可追踪 ({theme_slug})"
                    )
                });
            let armed_cancel = texts_armed
                .iter()
                .find(|t| t.text == "取消")
                .unwrap_or_else(|| panic!("Armed strip must render 取消 button ({theme_slug})"));
            assert!(
                !texts_armed.iter().any(|t| t.text.contains("剩余")),
                "Armed(closed) strip must not display any countdown ({theme_slug})"
            );
            let armed_ys = [
                armed_tag.rect.center().y,
                armed_msg.rect.center().y,
                armed_hint.rect.center().y,
                armed_cancel.rect.center().y,
            ];
            let armed_min_y = armed_ys.iter().copied().fold(f32::INFINITY, f32::min);
            let armed_max_y = armed_ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (armed_max_y - armed_min_y) <= 2.5,
                "Armed strip elements must align on one horizontal row ({theme_slug}): {armed_ys:?}"
            );
            assert!(
                armed_cancel.rect.max.x <= 1180.0
                    && armed_msg.rect.max.x < armed_hint.rect.min.x
                    && armed_hint.rect.max.x < armed_cancel.rect.min.x,
                "Armed strip must not overlap or overflow ({theme_slug}): msg={:?} hint={:?} cancel={:?}",
                armed_msg.rect,
                armed_hint.rect,
                armed_cancel.rect
            );
            if let Some(ref d) = out_dir {
                img_armed
                    .save(d.join(format!("cosmic-armed-{theme_slug}.png")))
                    .expect("save armed png");
            }

            // 5. Toggle OFF: zero mission strip, zero extra UI
            s_u1060.update(state::Message::SetExperimentalCosmicMissionMode(false));
            let (_, out_off) = render_audit::render_state_to_image(&mut s_u1060, 1180, 820);
            let texts_off = render_audit::collect_text_shapes(&out_off);
            assert!(
                !texts_off
                    .iter()
                    .any(|t| t.text == "宇宙任务" || t.text == "单炉回退"),
                "When experimental toggle is OFF, cosmic mission strip must be completely hidden ({theme_slug})"
            );
        }
    }

    #[test]
    fn experimental_cosmic_mission_armed_state_persists_without_ttl() {
        use craft_session::CosmicMissionState;
        use craft_sim::DoHJob;
        use runtime::LiveCopilotPipeline;

        let prof = craft_sim::CrafterProfile::default();
        let u1060_spec = craft_session::recipe_spec_from_id(37_520, &prof).expect("r37520");
        let mut pl = LiveCopilotPipeline::new(u1060_spec, 1);

        // 1. Open (2f) immediately arms board_open=true; Close (2f) transitions to board_open=false.
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, 1_000);
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, 1_200);
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: true,
                armed_at_ms: 1_200,
            }
        );
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Crp, 1_400);
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Crp, 1_600);
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms: 1_600,
            }
        );

        // 2. Long idle tick while board_open=false MUST NOT expire ArmedFromMissionBoard.
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Crp, 1_600 + 30 * 60_000);
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms: 1_600,
            }
        );

        // 3. Re-open WKSMission (2f): transitions back to board_open=true and also never expires.
        let reopen_base = 1_600 + 30 * 60_000 + 1_000;
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, reopen_base);
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, reopen_base + 200);
        assert!(pl.is_cosmic_mission_board_tracking_active());
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: true,
                armed_at_ms: reopen_base + 200,
            }
        );
        pl.ingest_cosmic_out_of_craft(true, None, DoHJob::Crp, reopen_base + 60 * 60_000);
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: true,
                armed_at_ms: reopen_base + 200,
            }
        );

        // 4. Close again (2f) stays armed indefinitely in waiting-for-craft state.
        let close2_base = reopen_base + 60 * 60_000 + 1_000;
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Crp, close2_base);
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Crp, close2_base + 200);
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms: close2_base + 200,
            }
        );
        pl.ingest_cosmic_out_of_craft(false, None, DoHJob::Crp, close2_base + 60 * 60_000);
        assert_eq!(
            *pl.cosmic_mission_machine().state(),
            CosmicMissionState::ArmedFromMissionBoard {
                board_open: false,
                armed_at_ms: close2_base + 200,
            }
        );
    }

    #[test]
    fn experimental_cosmic_mission_craft_opened_disambiguation_race_recovery() {
        use std::collections::BTreeMap;

        use craft_session::{
            CosmicMissionState, RecipeDatabase, RecipeDisambiguationHints, identify_recipe_detailed,
        };
        use craft_sim::{CraftCondition, CrafterProfile, DoHJob};
        use ffprofile::{DutyActionLayoutMode, GeometryCalibration};
        use runtime::{LiveCopilotPipeline, SharedWorkerConfig};
        use vision::{
            DutyActionIconKind, DutySteadyHandObservation, DutySteadyHandObservationSource,
            IconAvailabilityState, SynthesisObservation, SynthesisWindowRois, TextMatchCandidate,
            TextMatchResult, ValuePair,
        };

        let db = RecipeDatabase::embedded();
        let prof = CrafterProfile {
            level: 100,
            craftsmanship: 5634,
            control: 5629,
            cp: 764,
            manipulation: true,
            ..CrafterProfile::default()
        };

        // Find a real (job, P, Q, D) Cosmic collision group where:
        // - Multiple distinct Cosmic missions share (job, P, Q, D) and non-collectable layout,
        // - The default Frame-1 recipe guess belongs to mission A,
        // - A second colliding Cosmic recipe belongs to mission B with a distinct name AND
        //   different duty charges (the exact case that used to lock wrong mission or hit
        //   `DutyChargeMismatch -> FallbackSingleCraft` on Frame 1!).
        type CollisionKey = (u8, u32, u32, u16, bool);
        type CollisionEntry = (u32, u16, u8, u8, String);
        let mut groups: BTreeMap<CollisionKey, Vec<CollisionEntry>> = BTreeMap::new();
        for r in db.recipes() {
            let Some(mid) = r.cosmic_mission_id else {
                continue;
            };
            if r.max_level_scaling != 0 {
                continue;
            }
            let Some(rl) = db.rlvl(r.recipe_level) else {
                continue;
            };
            let max_p = rl.max_progress * u32::from(r.progress_factor) / 100;
            let max_q = rl.max_quality * u32::from(r.quality_factor) / 100;
            let max_d =
                (u32::from(rl.max_durability) * u32::from(r.durability_factor) / 100) as u16;
            if max_p == 0 || max_d == 0 {
                continue;
            }
            let is_col = db.is_item_collectable(r.item_id);
            let name = db.item_name(r.item_id).unwrap_or("").to_string();
            if name.is_empty() {
                continue;
            }
            groups
                .entry((r.job_id, max_p, max_q, max_d, is_col))
                .or_default()
                .push((
                    r.id,
                    mid,
                    r.stellar_steady_hand_charges,
                    r.material_miracle_charges,
                    name,
                ));
        }

        let mut picked = None;
        for ((job_idx, max_p, max_q, max_d, is_col), list) in groups {
            if list.len() < 2 {
                continue;
            }
            let Some(job) = DoHJob::from_job_index(job_idx) else {
                continue;
            };
            let Some(default_res) = identify_recipe_detailed(
                (max_p, max_q, max_d),
                &prof,
                Some(job),
                Some(ValuePair::new(764, 764)),
                Some(CraftCondition::Normal),
                true,
                Some(is_col),
                &RecipeDisambiguationHints::default(),
            ) else {
                continue;
            };
            let Some(default_rid) = default_res.spec.recipe_id else {
                continue;
            };
            let default_mid = db
                .cosmic_mission_for_recipe(default_rid)
                .map(|m| m.mission_id);
            let default_charges = (
                default_res.spec.stellar_steady_hand_charges,
                default_res.spec.material_miracle_charges,
            );
            let default_name = default_res.spec.name_cn.clone();

            if let Some((true_rid, true_mid, true_ssh, true_mm, true_name)) =
                list.into_iter().find(|&(rid, mid, ssh, mm, ref name)| {
                    rid != default_rid
                        && Some(mid) != default_mid
                        && *name != default_name
                        && (ssh, mm) != default_charges
                        && (ssh > 0 || mm > 0)
                        && db
                            .cosmic_mission(mid)
                            .and_then(|m| m.recipe_entry(rid))
                            .is_some_and(|e| {
                                e.role != craft_session::CosmicRecipeRole::Final
                                    || !db.cosmic_mission(mid).unwrap().recipes.iter().any(|x| {
                                        x.role == craft_session::CosmicRecipeRole::Intermediate
                                    })
                            })
                })
            {
                picked = Some((
                    job,
                    is_col,
                    max_p,
                    max_q,
                    max_d,
                    default_rid,
                    true_rid,
                    true_mid,
                    true_ssh,
                    true_mm,
                    true_name,
                ));
                break;
            }
        }

        let (
            job,
            is_col,
            max_p,
            max_q,
            max_d,
            default_rid,
            true_rid,
            true_mid,
            true_ssh,
            true_mm,
            true_name,
        ) = picked
            .expect("RecipeDatabase must contain a duty-charge-divergent Cosmic collision group");

        let mut test_rois = SynthesisWindowRois::default();
        if !is_col {
            test_rois.progress.y += SynthesisWindowRois::NORMAL_HQ_PQ_DY;
        }
        let (true_duty_charges, true_icon_kind) = if true_ssh > 0 {
            (true_ssh, DutyActionIconKind::StellarSteadyHand)
        } else {
            (true_mm, DutyActionIconKind::MaterialMiracle)
        };

        let mut cfg = SharedWorkerConfig {
            job,
            profile: prof.clone(),
            pinned_spec: None,
            speed_preference: craft_rl::SpeedPreferenceMode::Auto,
            collectible_goal_mode: craft_rl::CollectibleGoalMode::MultiTier,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: 1,
            experimental_cosmic_mission_mode: true,
            cosmic_mission_finish_seq: 0,
            calibration: GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: 0,
            solver_rev: 1,
            reset_seq: 1,
            local_api: None,
            overlay: None,
        };
        let obs_step1 = SynthesisObservation {
            window_open: true,
            step: Some(1),
            durability: Some(ValuePair::new(u32::from(max_d), u32::from(max_d))),
            progress: Some(ValuePair::new(0, max_p)),
            quality: Some(ValuePair::new(0, max_q)),
            cp: Some(ValuePair::new(764, 764)),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.99,
        };
        let duty_obs = DutySteadyHandObservation {
            layout_mode: DutyActionLayoutMode::Dual,
            layout_confidence: 0.88,
            observed_charges: Some(true_duty_charges),
            ocr_fraction: Some((true_duty_charges, true_duty_charges)),
            icon_mean_value: 0.56,
            icon_p90_value: 0.85,
            icon_mean_chroma: 0.20,
            icon_p90_chroma: 0.30,
            detected_icon_kind: true_icon_kind,
            icon_kind_confidence: 0.88,
            availability_state: IconAvailabilityState::Bright,
            source: DutySteadyHandObservationSource::ChargeFractionOcr,
            confidence: 0.92,
        };
        // Moderate-confidence N47 match (requires 2 consecutive frames to lock!)
        let title_2f = TextMatchResult {
            best: TextMatchCandidate {
                index: 0,
                label: true_name.clone(),
                score: 0.52,
                raw_zncc: 0.52,
            },
            second: Some(TextMatchCandidate {
                index: 1,
                label: "次佳候选".to_string(),
                score: 0.44,
                raw_zncc: 0.44,
            }),
            aspect_ratio: 4.0,
            bbox_size: (96, 24),
        };

        // Scenario 1: Frame 1 collides -> deferred while 2-frame disambiguation resolves on Frame 2.
        let init_spec = craft_session::recipe_spec_from_id(default_rid, &prof).unwrap();
        let mut pl = LiveCopilotPipeline::new(init_spec.clone(), cfg.reset_seq);
        pl.ingest_cosmic_out_of_craft(true, None, job, 1_000);
        pl.ingest_cosmic_out_of_craft(true, None, job, 1_200);
        pl.ingest_cosmic_out_of_craft(false, None, job, 1_400);
        pl.ingest_cosmic_out_of_craft(false, None, job, 1_600);

        let p1 = pl
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                &[],
                None,
                None,
                Some(duty_obs),
                None,
                Some(&title_2f),
                1.0,
                1.0,
                (1920, 1080),
                None,
                test_rois,
                Some(true),
                false,
                None,
                &cfg,
                None,
                2_000,
                None,
            )
            .expect("frame 1");
        assert!(
            !p1.cosmic_mission_snapshot.state.is_fallback(),
            "Frame 1 must NOT spuriously fallback before 2-frame disambiguation locks: {:?}",
            p1.cosmic_mission_snapshot.state
        );
        assert!(
            matches!(
                p1.cosmic_mission_snapshot.state,
                CosmicMissionState::ArmedFromMissionBoard { .. }
            ),
            "Frame 1 must defer CraftOpened while collision disambiguation is pending: {:?}",
            p1.cosmic_mission_snapshot.state
        );

        let p2 = pl
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                &[],
                None,
                None,
                Some(duty_obs),
                None,
                Some(&title_2f),
                1.0,
                1.0,
                (1920, 1080),
                None,
                test_rois,
                Some(true),
                false,
                None,
                &cfg,
                None,
                2_220,
                None,
            )
            .expect("frame 2");
        assert_eq!(p2.spec.recipe_id, Some(true_rid));
        let active = p2
            .cosmic_mission_snapshot
            .state
            .active()
            .expect("Frame 2 must transition cleanly to Active after disambiguation");
        assert_eq!(active.mission_id, true_mid);
        assert!(p2.cosmic_mission_snapshot.directive.is_some());

        // Scenario 2: Deferral elapses (3 frames with no hints -> Frame 3 opens wrong default recipe),
        // then Frame 4 (still Step #1, progress == 0) receives high-conf N47 title for true recipe ->
        // pipeline restores pre-open snapshot and cleanly re-runs CraftOpened into the true mission!
        cfg.reset_seq = 2;
        let mut pl2 = LiveCopilotPipeline::new(init_spec, cfg.reset_seq);
        pl2.ingest_cosmic_out_of_craft(true, None, job, 10_000);
        pl2.ingest_cosmic_out_of_craft(true, None, job, 10_200);
        pl2.ingest_cosmic_out_of_craft(false, None, job, 10_400);
        pl2.ingest_cosmic_out_of_craft(false, None, job, 10_600);

        for f in 0..3u64 {
            let _ = pl2
                .ingest_sample_with_full_observations(
                    "mock",
                    "FFXIV",
                    obs_step1.clone(),
                    &[],
                    None,
                    None,
                    None,
                    None,
                    None,
                    1.0,
                    1.0,
                    (1920, 1080),
                    None,
                    test_rois,
                    Some(true),
                    false,
                    None,
                    &cfg,
                    None,
                    11_000 + f * 220,
                    None,
                )
                .expect("pre-hint frame");
        }
        // Frame 3 committed the default (wrong) colliding recipe.
        assert_ne!(
            pl2.cosmic_mission_machine()
                .state()
                .active()
                .map(|m| m.mission_id),
            Some(true_mid)
        );

        let title_high_conf = TextMatchResult {
            best: TextMatchCandidate {
                index: 0,
                label: true_name,
                score: 0.78,
                raw_zncc: 0.78,
            },
            second: Some(TextMatchCandidate {
                index: 1,
                label: "次佳候选".to_string(),
                score: 0.42,
                raw_zncc: 0.42,
            }),
            aspect_ratio: 4.0,
            bbox_size: (96, 24),
        };
        let _p4 = pl2
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_step1.clone(),
                &[],
                None,
                None,
                Some(duty_obs),
                None,
                Some(&title_high_conf),
                1.0,
                1.0,
                (1920, 1080),
                None,
                test_rois,
                Some(true),
                false,
                None,
                &cfg,
                None,
                11_800,
                None,
            )
            .expect("late disambiguation frame 1");
        let p5 = pl2
            .ingest_sample_with_full_observations(
                "mock",
                "FFXIV",
                obs_step1,
                &[],
                None,
                None,
                Some(duty_obs),
                None,
                Some(&title_high_conf),
                1.0,
                1.0,
                (1920, 1080),
                None,
                test_rois,
                Some(true),
                false,
                None,
                &cfg,
                None,
                12_020,
                None,
            )
            .expect("late disambiguation frame 2");
        assert_eq!(p5.spec.recipe_id, Some(true_rid));
        let active2 = p5.cosmic_mission_snapshot.state.active().expect(
            "Late Step #1 disambiguation must restore snapshot and enter true Active mission",
        );
        assert_eq!(active2.mission_id, true_mid);
        assert!(p5.cosmic_mission_snapshot.directive.is_some());
    }

    #[test]
    fn experimental_cosmic_notebook_collision_narrowing() {
        use std::collections::BTreeMap;

        use craft_session::{CosmicRecipeRole, RecipeDatabase};
        use craft_sim::DoHJob;
        use ffprofile::PixelRect;
        use runtime::{CosmicNotebookResolveOutcome, resolve_cosmic_notebook_observation_detailed};
        use vision::WksRecipeNotebookReading;

        let db = RecipeDatabase::embedded();
        // Find a real same-job (P, D, Q) Cosmic collision group where one mission has a unique
        // `supply_count` among colliding non-final recipes.
        type NotebookKey = (u8, u32, u16, u32);
        type NotebookEntry = (u16, u32, u16);
        let mut groups: BTreeMap<NotebookKey, Vec<NotebookEntry>> = BTreeMap::new();
        for r in db.recipes() {
            let Some(mid) = r.cosmic_mission_id else {
                continue;
            };
            let Some(mission) = db.cosmic_mission(mid) else {
                continue;
            };
            let Some(entry) = mission.recipe_entry(r.id) else {
                continue;
            };
            let has_inter = mission
                .recipes
                .iter()
                .any(|e| e.role == CosmicRecipeRole::Intermediate);
            if has_inter && entry.role == CosmicRecipeRole::Final {
                continue;
            }
            let Some(rl) = db.rlvl(r.recipe_level) else {
                continue;
            };
            let max_p = rl.max_progress * u32::from(r.progress_factor) / 100;
            let max_d =
                (u32::from(rl.max_durability) * u32::from(r.durability_factor) / 100) as u16;
            let max_q = rl.max_quality * u32::from(r.quality_factor) / 100;
            if max_p == 0 || max_d == 0 || mission.supply_count == 0 {
                continue;
            }
            groups
                .entry((r.job_id, max_p, max_d, max_q))
                .or_default()
                .push((mid, r.id, mission.supply_count));
        }

        let mut picked = None;
        for ((job_idx, max_p, max_d, max_q), list) in groups {
            let mut distinct_mids: Vec<u16> = list.iter().map(|&(m, _, _)| m).collect();
            distinct_mids.sort_unstable();
            distinct_mids.dedup();
            if distinct_mids.len() < 2 {
                continue;
            }
            // Pick a candidate whose `supply_count` is strictly unique in this collision group.
            if let Some(&(target_mid, target_rid, target_supply)) =
                list.iter().find(|&&(m, _, sup)| {
                    list.iter()
                        .filter(|&&(om, _, osup)| om != m && osup == sup)
                        .count()
                        == 0
                })
                && let Some(job) = DoHJob::from_job_index(job_idx)
            {
                picked = Some((
                    job,
                    max_p,
                    max_d,
                    max_q,
                    target_mid,
                    target_rid,
                    target_supply,
                ));
                break;
            }
        }

        let (job, max_p, max_d, max_q, target_mid, target_rid, target_supply) = picked
            .expect("RecipeDatabase must contain a supply-distinguishable Cosmic collision group");

        let nb = WksRecipeNotebookReading {
            rect: PixelRect::new(100.0, 100.0, 738.0, 417.0),
            eff_scale: 1.0,
            title_score: 0.88,
            n53_divider_verified: true,
            difficulty: max_p,
            durability: max_d,
            max_quality: max_q,
            craftable_count: target_supply,
            held_nq: 0,
            held_hq_or_collectable: 0,
            material_req_per_craft: Some(1),
            material_owned_nq: Some(target_supply),
            material_owned_hq: Some(0),
            material_self_consistent: true,
        };
        match resolve_cosmic_notebook_observation_detailed(&nb, job, &db, None) {
            CosmicNotebookResolveOutcome::Matched(obs) => {
                assert_eq!(obs.mission_id, target_mid);
                assert_eq!(obs.recipe_id, target_rid);
                assert_eq!(obs.craftable_count, target_supply);
            }
            other => panic!(
                "expected supply_count narrowing to converge to mission U{target_mid}, got {other:?}"
            ),
        }
    }

    #[test]
    fn experimental_cosmic_debug_overlay_draws_mission_and_notebook_boxes_only_in_debug() {
        use config::{OverlayLayerFlags, OverlayPresetMode};
        use ffprofile::{FfxivProfileSnapshot, PixelRect};
        use overlay::OverlayPrimitive;
        use runtime::CosmicWindowsDebugSnapshot;
        use vision::WksRecipeNotebookReading;

        let mut s = state::AppState::audit_live_idle_state(true);
        s.dat_snapshot = Some(FfxivProfileSnapshot {
            config_dir: std::path::PathBuf::from("mock"),
            character_dir: std::path::PathBuf::from("mock/DBG"),
            character_id: "DBG".to_string(),
            cfg: icexiv_data::dat::FfxivCfg {
                screen_width: 1920,
                screen_height: 1080,
                screen_mode: 2,
                ..Default::default()
            },
            addon: Default::default(),
            hotbar: Default::default(),
            common: Default::default(),
            keybind: Default::default(),
            control_mode: ffprofile::ControlMode::KeyboardMouse,
            control0: None,
            control1: None,
            gearset: None,
            file_timestamps: Default::default(),
            loaded_at: std::time::SystemTime::now(),
        });
        s.live.frame_size = Some((1920, 1080));
        s.live.is_crafting = false;
        s.live.last_observation = None;
        s.config.experimental_cosmic_mission_mode = true;
        s.live.cosmic_windows_debug = Some(CosmicWindowsDebugSnapshot {
            mission_board_rect: Some(PixelRect::new(465.0, 219.0, 990.0, 642.0)),
            mission_board_scale: 1.0,
            mission_board_detection: Some((0.74, 0.22)),
            mission_board_confirmed_open: true,
            notebook_rect: Some(PixelRect::new(591.0, 331.0, 738.0, 417.0)),
            notebook_scale: 1.0,
            notebook_reading: Some(WksRecipeNotebookReading {
                rect: PixelRect::new(591.0, 331.0, 738.0, 417.0),
                eff_scale: 1.0,
                title_score: 0.85,
                n53_divider_verified: true,
                difficulty: 5600,
                durability: 60,
                max_quality: 10800,
                craftable_count: 2,
                held_nq: 0,
                held_hq_or_collectable: 1,
                material_req_per_craft: Some(1),
                material_owned_nq: Some(2),
                material_owned_hq: Some(0),
                material_self_consistent: true,
            }),
            notebook_resolution_tag: Some("U1060".to_string()),
        });

        let collect_labels = |scene: &overlay::OverlayScene| -> Vec<String> {
            scene
                .items
                .iter()
                .filter_map(|p| match &p.primitive {
                    OverlayPrimitive::Label { text, .. } => Some(text.clone()),
                    _ => None,
                })
                .collect()
        };

        // 1. Clean overlay mode: NEVER draws WKSMission / WKSRecipeNotebook debug boxes.
        s.config.overlay_preset = OverlayPresetMode::Clean;
        s.config.overlay_layers = OverlayLayerFlags::from_preset(OverlayPresetMode::Clean);
        let clean_labels = collect_labels(&s.build_live_overlay_scene());
        assert!(
            clean_labels
                .iter()
                .all(|t| !t.contains("探索任务") && !t.contains("宇宙笔记")),
            "Clean overlay mode must NOT draw cosmic debug boxes: {clean_labels:?}"
        );

        // 2. Debug overlay mode while Idle: draws BOTH WKSMission & WKSRecipeNotebook boxes & labels!
        s.config.overlay_preset = OverlayPresetMode::Debug;
        s.config.overlay_layers = OverlayLayerFlags::from_preset(OverlayPresetMode::Debug);
        let debug_labels = collect_labels(&s.build_live_overlay_scene());
        assert!(
            debug_labels
                .iter()
                .any(|t| t.contains("探索任务") && t.contains("已识别 0.74")),
            "Debug overlay must show WKSMission detection label: {debug_labels:?}"
        );
        assert!(
            debug_labels.iter().any(|t| t.contains("宇宙笔记")
                && t.contains("可做 2 / 持有 1")
                && t.contains("U1060")),
            "Debug overlay must show WKSRecipeNotebook live reading label: {debug_labels:?}"
        );

        // 3. Experimental cosmic toggle OFF in Debug mode: draws ZERO cosmic debug boxes.
        s.config.experimental_cosmic_mission_mode = false;
        let off_labels = collect_labels(&s.build_live_overlay_scene());
        assert!(
            off_labels
                .iter()
                .all(|t| !t.contains("探索任务") && !t.contains("宇宙笔记")),
            "Debug overlay must NOT draw cosmic boxes when experimental mode is OFF: {off_labels:?}"
        );
    }

    #[test]
    fn gearset_dat_edge_triggered_job_auto_switch_respects_manual_override_combat_ignore_and_unsaved_hint()
     {
        use crate::state::GearsetUnsyncedReason;
        use ffprofile::{GEARSET_FLAG_EXISTS, GEARSET_INDEX_NONE, GearsetData};

        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_gearset_autoswitch_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let cfg_dir = tmp_dir.join("ffxiv_cfg");
        let char_id = "FFXIV_CHR0000000000000001";
        let char_dir = cfg_dir.join(char_id);
        std::fs::create_dir_all(&char_dir).expect("create temp char dir");
        std::fs::write(
            cfg_dir.join("FFXIV.cfg"),
            "<FINAL FANTASY XIV Config File>\nScreenWidth\t1920\nScreenHeight\t1080\n",
        )
        .expect("write FFXIV.cfg");

        let mk_snap_with_gearset = |idx: u8,
                                    unsaved: bool,
                                    entries: &[(u8, u8, u32, &str)]|
         -> ffprofile::FfxivProfileSnapshot {
            let mut gs = GearsetData {
                current_gearset_index: idx,
                has_unsaved_changes: unsaved,
                ..Default::default()
            };
            for &(slot, cj, mh_id, name) in entries {
                let e = &mut gs.entries[usize::from(slot)];
                e.id = slot;
                e.class_job_id = cj;
                e.name = name.to_string();
                e.flags = GEARSET_FLAG_EXISTS;
                e.items[0].item_id = mh_id;
            }
            ffprofile::FfxivProfileSnapshot {
                config_dir: cfg_dir.clone(),
                character_id: char_id.to_string(),
                character_dir: char_dir.clone(),
                cfg: icexiv_data::dat::FfxivCfg {
                    screen_width: 1920,
                    screen_height: 1080,
                    ..Default::default()
                },
                common: icexiv_data::dat::CommonDat::default(),
                hotbar: icexiv_data::dat::HotbarData::default(),
                keybind: icexiv_data::dat::KeybindData::default(),
                addon: icexiv_data::dat::AddonData::default(),
                control_mode: ffprofile::ControlMode::KeyboardMouse,
                control0: None,
                control1: None,
                gearset: Some(gs),
                file_timestamps: Default::default(),
                loaded_at: std::time::SystemTime::now(),
            }
        };

        let slots = [
            (0u8, 24u8, 10_000u32, "白魔法师"),
            (1u8, 16u8, 20_000u32, "采矿工"),
            (2u8, DoHJob::Wvr.class_job_id(), 49_153u32, "裁衣匠"), // 1.75x
            (3u8, DoHJob::Crp.class_job_id(), 38_715u32, "刻木匠"), // 1.50x
        ];

        let mut state = AppState::new_isolated(None);
        state.config_path = tmp_dir.join("config.json");
        state.config.selected_job = DoHJob::Bsm;

        // 1. Startup / hot-reload with synced WVR (1.75x) -> switches to WVR + syncs 1.75x
        state.apply_dat_reloaded(mk_snap_with_gearset(2, false, &slots));
        assert_eq!(state.config.selected_job, DoHJob::Wvr);
        assert!(state.resolve_main_hand().effective_175);

        // 2. Manual dropdown override -> subsequent unchanged reload MUST NOT overwrite it
        state.update(Message::SelectJob(DoHJob::Alc));
        assert_eq!(state.config.selected_job, DoHJob::Alc);
        state.apply_dat_reloaded(mk_snap_with_gearset(2, false, &slots));
        assert_eq!(
            state.config.selected_job,
            DoHJob::Alc,
            "unchanged GEARSET.DAT reload must not override manual job selection"
        );

        // 3. Switching to combat (WHM) or gatherer (MIN) gearsets is ignored, preserving Alc
        state.apply_dat_reloaded(mk_snap_with_gearset(0, false, &slots));
        assert_eq!(state.config.selected_job, DoHJob::Alc);
        state.apply_dat_reloaded(mk_snap_with_gearset(1, false, &slots));
        assert_eq!(state.config.selected_job, DoHJob::Alc);

        // 4. Switching back to WVR (slot 2) triggers a fresh edge -> switches to WVR + 1.75x
        state.apply_dat_reloaded(mk_snap_with_gearset(2, false, &slots));
        assert_eq!(state.config.selected_job, DoHJob::Wvr);
        assert!(state.resolve_main_hand().effective_175);

        // 5. Switching to CRP (slot 3, 1.50x) switches job + drops multiplier to 1.50x
        state.apply_dat_reloaded(mk_snap_with_gearset(3, false, &slots));
        assert_eq!(state.config.selected_job, DoHJob::Crp);
        assert!(!state.resolve_main_hand().effective_175);

        // 6. Unsaved changes (`has_unsaved_changes = true`) keeps current job & shows clear prompt
        state.apply_dat_reloaded(mk_snap_with_gearset(2, true, &slots));
        assert_eq!(state.config.selected_job, DoHJob::Crp);
        let mh_unsaved = state.resolve_main_hand();
        assert_eq!(
            mh_unsaved.gearset_unsynced,
            Some(GearsetUnsyncedReason::UnsavedChanges)
        );
        assert_eq!(
            mh_unsaved.gearset_unsynced.unwrap().sidebar_label_cn(),
            "请保存当前套装"
        );

        // 7. No active saved gearset (`0xFF`) keeps current job & shows clear prompt
        state.apply_dat_reloaded(mk_snap_with_gearset(GEARSET_INDEX_NONE, false, &slots));
        assert_eq!(state.config.selected_job, DoHJob::Crp);
        let mh_none = state.resolve_main_hand();
        assert_eq!(
            mh_none.gearset_unsynced,
            Some(GearsetUnsyncedReason::NoActiveGearset)
        );
        assert_eq!(
            mh_none.gearset_unsynced.unwrap().sidebar_label_cn(),
            "未保存套装"
        );

        // 8. Rule 4 freeze while crafting: reload does not switch while `is_crafting == true`
        state.live.is_crafting = true;
        state.apply_dat_reloaded(mk_snap_with_gearset(2, false, &slots));
        assert_eq!(
            state.config.selected_job,
            DoHJob::Crp,
            "must remain frozen while synthesis window is open"
        );
        // Once crafting ends, edge fires immediately on next closed check
        state.live.is_crafting = false;
        assert!(state.sync_job_from_gearset_if_changed(false));
        assert_eq!(state.config.selected_job, DoHJob::Wvr);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn character_panel_full_calibration_syncs_job_level_and_three_stats() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "icexiv_char_full_calib_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let mut debouncer = CharacterStatsDebouncer::default();
        let reading = CharacterStatsReading {
            window_open: true,
            job: Some(DoHJob::Ltw),
            level: Some(62),
            craftsmanship: Some(820),
            control: Some(760),
            max_cp: Some(410),
            confidence: 0.96,
            relocation_offset: (0.0, 0.0),
            elapsed_ms: 2.5,
        };

        // Even though fallback job/level is WVR Lv.100, OCR'd Lv.62 governs level-aware sanity
        // and requires 2 consecutive identical frames before emitting.
        assert!(debouncer.observe(DoHJob::Wvr, 100, &reading).is_none());
        let synced = debouncer
            .observe(DoHJob::Wvr, 100, &reading)
            .expect("2 identical frames must emit full job/level/stats calibration");
        assert_eq!(synced.job, DoHJob::Ltw);
        assert_eq!(synced.level, Some(62));
        assert_eq!(synced.craftsmanship, 820);
        assert_eq!(synced.control, 760);
        assert_eq!(synced.max_cp, 410);

        let mut state = AppState::new_isolated(None);
        state.config_path = tmp_dir.join("config.json");
        state.config.selected_job = DoHJob::Wvr;
        state.apply_auto_synced_character_stats(synced.job, synced);

        assert_eq!(state.config.selected_job, DoHJob::Ltw);
        let ltw = state.config.crafter_profiles.get(DoHJob::Ltw);
        assert_eq!(ltw.level, 62);
        assert_eq!(ltw.craftsmanship, 820);
        assert_eq!(ltw.control, 760);
        assert_eq!(ltw.cp, 410);
        assert_eq!(state.stats_level_input, "62");
        assert!(state.config.synced_jobs.contains(&DoHJob::Ltw));
        let status = state.stats_sync_status.as_deref().unwrap_or("");
        assert!(
            status.contains("制革匠") && status.contains("Lv.62") && status.contains("820"),
            "unexpected full calibration status: {status}"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn secondary_hotbar_highlight_config_defaults_and_legacy_deserialization() {
        use config::{AppConfig, ConfigLoadOrigin};

        // 1. Default is enabled (true)
        let def = AppConfig::default();
        assert!(
            def.overlay_show_secondary_highlight,
            "overlay_show_secondary_highlight must default to true"
        );

        // 2. Legacy JSON omitting the field deserializes as true
        let legacy_json = r#"{
            "schema_version": 1,
            "overlay_enabled": true,
            "overlay_show_sparkline": true
        }"#;
        let parsed_legacy: AppConfig =
            serde_json::from_str(legacy_json).expect("legacy config json should parse");
        assert!(
            parsed_legacy.overlay_show_secondary_highlight,
            "legacy config missing overlay_show_secondary_highlight must default to true"
        );

        // 3. Explicit null falls back safely to true
        let null_json = r#"{"overlay_show_secondary_highlight": null}"#;
        let parsed_null: AppConfig =
            serde_json::from_str(null_json).expect("null field should fall back to true");
        assert!(parsed_null.overlay_show_secondary_highlight);

        // 4. Temp-file roundtrip: legacy load -> default true; save false -> reload false
        let temp_dir = std::env::temp_dir().join(format!(
            "icexiv-secondary-hl-cfg-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");
        let cfg_path = temp_dir.join("config.json");

        std::fs::write(&cfg_path, legacy_json).expect("write legacy config");
        let (loaded_legacy, origin, warn) = AppConfig::load_from_with_status(&cfg_path);
        assert_eq!(origin, ConfigLoadOrigin::Loaded);
        assert!(warn.is_none());
        assert!(loaded_legacy.overlay_show_secondary_highlight);

        let mut disabled = loaded_legacy;
        disabled.overlay_show_secondary_highlight = false;
        disabled.save_to(&cfg_path).expect("save disabled config");

        let (reloaded, origin2, warn2) = AppConfig::load_from_with_status(&cfg_path);
        assert_eq!(origin2, ConfigLoadOrigin::Loaded);
        assert!(warn2.is_none());
        assert!(
            !reloaded.overlay_show_secondary_highlight,
            "persisted overlay_show_secondary_highlight=false must reload as false"
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn secondary_hotbar_highlight_toggle_suppresses_blue_box_and_keeps_primary_gold() {
        use config::OverlayPresetMode;
        use overlay::{Color, OverlayPrimitive, StrokeStyle};
        use overlay_builders::{
            LAYER_HOTBAR_HIGHLIGHT, LAYER_KEY_READINGS, build_expert_copilot_scene,
        };
        use state::Message;

        let temp_dir = std::env::temp_dir().join(format!(
            "icexiv-secondary-hl-scene-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");

        let mut state = render_audit::build_fix821_overlay_comparison_state();
        state.config_path = temp_dir.join("config.json");

        let top1_rect = state
            .live
            .recommendations
            .first()
            .and_then(|r| r.hotbar_slot_rect)
            .expect("precondition: top-1 hotbar_slot_rect");
        let top2_rect = state
            .live
            .recommendations
            .get(1)
            .and_then(|r| r.hotbar_slot_rect)
            .expect("precondition: top-2 hotbar_slot_rect");
        assert!(
            (top1_rect.x - top2_rect.x).abs() > 4.0 || (top1_rect.y - top2_rect.y).abs() > 4.0,
            "precondition: top-1 and top-2 slots must be distinct"
        );

        // 1. Default ON: emits Top-1 outer+inner solid rects, Top-1 label, AND Top-2 cyan dashed rect
        assert!(state.config.overlay_show_secondary_highlight);
        let scene_on = build_expert_copilot_scene(&state.build_overlay_hud_snapshot());
        let hl_items_on: Vec<_> = scene_on
            .items
            .iter()
            .filter(|item| item.layer == LAYER_HOTBAR_HIGHLIGHT)
            .collect();
        let dashed_cyan_on = hl_items_on
            .iter()
            .filter(|item| {
                matches!(
                    item.primitive,
                    OverlayPrimitive::Rect {
                        stroke: Some((col, _, StrokeStyle::Dashed { .. })),
                        ..
                    } if col.r == Color::CYAN.r && col.g == Color::CYAN.g && col.b == Color::CYAN.b
                )
            })
            .count();
        let solid_rects_on = hl_items_on
            .iter()
            .filter(|item| {
                matches!(
                    item.primitive,
                    OverlayPrimitive::Rect {
                        stroke: Some((_, _, StrokeStyle::Solid)),
                        ..
                    }
                )
            })
            .count();
        let labels_on = hl_items_on
            .iter()
            .filter(|item| matches!(item.primitive, OverlayPrimitive::Label { .. }))
            .count();
        assert_eq!(
            dashed_cyan_on, 1,
            "default ON must emit 1 cyan dashed top-2 rect"
        );
        assert_eq!(
            solid_rects_on, 2,
            "default ON must emit 2 solid top-1 rects (outer+inner)"
        );
        assert_eq!(labels_on, 1, "default ON must emit 1 top-1 label");

        // 2. Toggle OFF via Message: suppresses cyan dashed rect while keeping Top-1 gold frame & label
        state.update(Message::SetOverlayShowSecondaryHighlight(false));
        assert!(!state.config.overlay_show_secondary_highlight);

        // Switching presets must preserve user's secondary-highlight preference
        state.update(Message::SetOverlayPreset(OverlayPresetMode::Clean));
        assert!(!state.config.overlay_show_secondary_highlight);
        state.update(Message::SetOverlayPreset(OverlayPresetMode::Debug));
        assert!(!state.config.overlay_show_secondary_highlight);

        let scene_off = build_expert_copilot_scene(&state.build_overlay_hud_snapshot());
        let hl_items_off: Vec<_> = scene_off
            .items
            .iter()
            .filter(|item| item.layer == LAYER_HOTBAR_HIGHLIGHT)
            .collect();
        let dashed_off = hl_items_off
            .iter()
            .filter(|item| {
                matches!(
                    item.primitive,
                    OverlayPrimitive::Rect {
                        stroke: Some((_, _, StrokeStyle::Dashed { .. })),
                        ..
                    }
                )
            })
            .count();
        let solid_rects_off = hl_items_off
            .iter()
            .filter(|item| {
                matches!(
                    item.primitive,
                    OverlayPrimitive::Rect {
                        stroke: Some((_, _, StrokeStyle::Solid)),
                        ..
                    }
                )
            })
            .count();
        let labels_off = hl_items_off
            .iter()
            .filter(|item| matches!(item.primitive, OverlayPrimitive::Label { .. }))
            .count();
        assert_eq!(
            dashed_off, 0,
            "when overlay_show_secondary_highlight is false, zero dashed top-2 boxes may be emitted"
        );
        assert_eq!(
            solid_rects_off, 2,
            "disabling secondary highlight must preserve primary Top-1 outer+inner solid frames"
        );
        assert_eq!(
            labels_off, 1,
            "disabling secondary highlight must preserve primary Top-1 label"
        );

        if let Ok(audit_dir) = std::env::var("ICEXIV_SECONDARY_HL_AUDIT_DIR") {
            let dir = std::path::PathBuf::from(audit_dir);
            let _ = std::fs::create_dir_all(&dir);
            let (w, h) = (1600u32, 900u32);
            let viewport = overlay::OverlayViewport::for_offline_preview(w, h, w, h);
            let renderer = theme::build_overlay_renderer();
            let mask = config::OverlayLayerFlags::from_preset(OverlayPresetMode::Clean).to_mask();
            for (fname, scene) in [
                ("overlay-secondary-on.png", &scene_on),
                ("overlay-secondary-off.png", &scene_off),
            ] {
                let rendered = renderer.render_to_size(scene, mask, &viewport, (w, h));
                let mut canvas = image::RgbaImage::from_pixel(w, h, image::Rgba([18, 22, 30, 255]));
                for y in 0..h {
                    for x in 0..w {
                        let idx = ((y * w + x) * 4) as usize;
                        let sr = f32::from(rendered.rgba_premul[idx]);
                        let sg = f32::from(rendered.rgba_premul[idx + 1]);
                        let sb = f32::from(rendered.rgba_premul[idx + 2]);
                        let sa = f32::from(rendered.rgba_premul[idx + 3]) / 255.0;
                        let dst = canvas.get_pixel_mut(x, y);
                        dst[0] = (sr + f32::from(dst[0]) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                        dst[1] = (sg + f32::from(dst[1]) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                        dst[2] = (sb + f32::from(dst[2]) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                        dst[3] = 255;
                    }
                }
                canvas
                    .save(dir.join(fname))
                    .expect("save overlay secondary comparison png");
            }
        }

        // 3. Duty action Top-2 accent in LAYER_KEY_READINGS also respects secondary highlight toggle
        if let Some(top2) = state.live.recommendations.get_mut(1) {
            top2.action = craft_sim::ExpertAction::StellarSteadyHand;
        }
        let duty_label_color = |s: &state::AppState| -> Color {
            s.build_live_overlay_scene()
                .items
                .into_iter()
                .find_map(|item| {
                    if item.layer == LAYER_KEY_READINGS
                        && let OverlayPrimitive::Label {
                            text, text_color, ..
                        } = item.primitive
                        && text.contains("特殊1")
                    {
                        return Some(text_color);
                    }
                    None
                })
                .expect("特殊1 label must exist in LAYER_KEY_READINGS")
        };
        let col_off = duty_label_color(&state);
        assert_ne!(
            (col_off.r, col_off.g, col_off.b),
            (Color::AMBER.r, Color::AMBER.g, Color::AMBER.b),
            "when secondary highlight is OFF and StellarSteadyHand is only Top-2, 特殊1 should stay muted"
        );
        state.update(Message::SetOverlayShowSecondaryHighlight(true));
        let col_on = duty_label_color(&state);
        assert_eq!(
            (col_on.r, col_on.g, col_on.b),
            (Color::AMBER.r, Color::AMBER.g, Color::AMBER.b),
            "when secondary highlight is ON and StellarSteadyHand is Top-2, 特殊1 uses amber accent"
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn settings_overlay_secondary_highlight_headless_layout_and_click() {
        let temp_dir = std::env::temp_dir().join(format!(
            "icexiv-secondary-hl-ui-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");

        for (dark, w, h) in [
            (false, 1180u32, 960u32),
            (true, 1180u32, 960u32),
            (false, 800u32, 640u32),
        ] {
            let mut s = state::AppState::audit_settings_state(dark);
            s.config_path = temp_dir.join(format!("config-{dark}-{w}.json"));
            s.overlay_enabled = true;
            let (img, out) = render_audit::render_state_to_image(&mut s, w, h);
            if let Ok(audit_dir) = std::env::var("ICEXIV_SECONDARY_HL_AUDIT_DIR") {
                let dir = std::path::PathBuf::from(audit_dir);
                let _ = std::fs::create_dir_all(&dir);
                let theme_slug = if dark { "dark" } else { "light" };
                img.save(dir.join(format!("settings-overlay-{theme_slug}-{w}x{h}.png")))
                    .expect("save settings overlay audit png");
            }
            let texts = render_audit::collect_text_shapes(&out);

            let sec_label = texts
                .iter()
                .find(|t| t.text == "备选技能蓝框")
                .unwrap_or_else(|| panic!("备选技能蓝框 missing at dark={dark} {w}x{h}"));
            assert!(
                sec_label.rect.min.x >= 0.0
                    && sec_label.rect.max.x <= w as f32
                    && sec_label.rect.min.y >= 0.0
                    && sec_label.rect.max.y <= h as f32,
                "备选技能蓝框 rect {:?} out of bounds {w}x{h}",
                sec_label.rect
            );

            // Check no text overlap with any sibling text shape
            for other in &texts {
                if std::ptr::eq(sec_label, other) {
                    continue;
                }
                let inter = sec_label.rect.intersect(other.rect);
                assert!(
                    !inter.is_positive() || inter.width() <= 0.5 || inter.height() <= 0.5,
                    "备选技能蓝框 ({:?}) overlaps '{}' ({:?}) at dark={dark} {w}x{h}",
                    sec_label.rect,
                    other.text,
                    other.rect
                );
            }
        }

        // Verify clicking the toggle flips config from true -> false
        let mut clickable = state::AppState::audit_settings_state(false);
        clickable.config_path = temp_dir.join("config-click.json");
        clickable.overlay_enabled = true;
        assert!(clickable.config.overlay_show_secondary_highlight);
        let (_, out_before) = render_audit::render_state_to_image(&mut clickable, 1180, 960);
        let target_pos = render_audit::collect_text_shapes(&out_before)
            .into_iter()
            .find(|t| t.text == "备选技能蓝框")
            .expect("备选技能蓝框 text")
            .rect
            .center();
        let _ =
            render_audit::render_state_with_click_to_image(&mut clickable, 1180, 960, target_pos);
        assert!(
            !clickable.config.overlay_show_secondary_highlight,
            "clicking 备选技能蓝框 toggle must turn overlay_show_secondary_highlight off"
        );

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn issue12_overlay_single_opacity_bold_fonts_and_ui_zoom_settings() {
        let temp_dir = std::env::temp_dir().join(format!(
            "icexiv-issue12-font-zoom-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");

        // 1. Live overlay scene must keep scene.opacity == 1.0 even when overlay_opacity < 1.0
        //    so backend.set_opacity applies user opacity exactly once (no opacity^2 bug).
        let mut state = render_audit::build_fix821_overlay_comparison_state();
        state.config_path = temp_dir.join("config-ov.json");
        state.config.overlay_opacity = 0.65;
        let scene = state.build_live_overlay_scene();
        assert!(
            (scene.opacity - 1.0).abs() < 1e-5,
            "build_live_overlay_scene must keep opacity=1.0 so backend applies opacity once, got {}",
            scene.opacity
        );

        // Hotbar recommendation label must use bold=true, warm-white text, and amber border
        let hotbar_label = scene
            .items
            .iter()
            .find_map(|item| {
                if item.layer == overlay_builders::LAYER_HOTBAR_HIGHLIGHT
                    && let overlay::OverlayPrimitive::Label {
                        text_color,
                        border_color,
                        bold,
                        ..
                    } = &item.primitive
                {
                    Some((*text_color, *border_color, *bold))
                } else {
                    None
                }
            })
            .expect("hotbar recommendation label must exist");
        assert!(hotbar_label.2, "hotbar recommendation label must be bold");
        assert_eq!(hotbar_label.0, overlay::Color::rgb(255, 253, 245));
        assert!(
            hotbar_label.1.is_some(),
            "hotbar recommendation label must carry explicit accent border_color"
        );

        // 2. Light visuals use default Linear coverage curve & setup_fonts registers bold families
        let ctx = egui::Context::default();
        theme::setup_fonts(&ctx);
        theme::apply_theme(&ctx, ThemeMode::Light);
        assert_eq!(
            ctx.style_of(egui::Theme::Light)
                .visuals
                .text_alpha_from_coverage,
            egui::epaint::AlphaFromCoverage::Linear
        );
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            ctx.fonts(|f| {
                assert!(
                    f.families().contains(&theme::bold_family()),
                    "custom bold font family must be registered"
                );
                assert!(
                    f.families().contains(&theme::bold_mono_family()),
                    "custom bold_mono font family must be registered"
                );
            });
        });

        // 3. ui_zoom config backward-compat, sanitization, persistence, and Settings UI click
        let legacy: config::AppConfig = serde_json::from_str("{}").expect("legacy json");
        assert!((legacy.ui_zoom - 1.0).abs() < 1e-5);
        let bad: config::AppConfig =
            serde_json::from_str(r#"{"ui_zoom": "invalid"}"#).expect("invalid zoom fallback");
        assert!((bad.ui_zoom - 1.0).abs() < 1e-5);
        let clamped_hi: config::AppConfig =
            serde_json::from_str(r#"{"ui_zoom": 9.9}"#).expect("clamp high");
        assert!((clamped_hi.ui_zoom - config::UI_ZOOM_MAX).abs() < 1e-5);

        let mut settings = state::AppState::audit_settings_state(false);
        settings.config_path = temp_dir.join("config-zoom.json");
        assert!((settings.config.ui_zoom - 1.0).abs() < 1e-5);
        let (_, out_before) = render_audit::render_state_to_image(&mut settings, 1180, 900);
        let texts_before = render_audit::collect_text_shapes(&out_before);
        assert!(
            texts_before.iter().any(|t| t.text == "界面缩放"),
            "Settings General tab must show 界面缩放"
        );
        let pos_125 = texts_before
            .iter()
            .find(|t| t.text == "125%")
            .expect("125% zoom preset button")
            .rect
            .center();
        let _ = render_audit::render_state_with_click_to_image(&mut settings, 1180, 900, pos_125);
        assert!(
            (settings.config.ui_zoom - 1.25).abs() < 1e-4,
            "clicking 125% preset must update config.ui_zoom to 1.25, got {}",
            settings.config.ui_zoom
        );
        let raw_saved = std::fs::read_to_string(&settings.config_path).expect("read saved config");
        let reloaded: config::AppConfig =
            serde_json::from_str(&raw_saved).expect("reparse saved config");
        assert!((reloaded.ui_zoom - 1.25).abs() < 1e-4);

        if let Ok(vis_dir) = std::env::var("ICEXIV_ISSUE12_VISUAL_DIR") {
            let dir = std::path::PathBuf::from(vis_dir);
            std::fs::create_dir_all(&dir).expect("create visual verify dir");
            let renderer = theme::build_overlay_renderer();
            let make_busy_bg = |w: u32, h: u32| -> image::RgbaImage {
                let mut bg = image::RgbaImage::new(w, h);
                for y in 0..h {
                    for x in 0..w {
                        // Simulate busy FF14 scene: left dark dungeon stone, right bright Limsa sky/plaza,
                        // plus colorful skill-icon grid tiles along the hotbar strip.
                        let is_bright_half = x > w / 2;
                        let checker = ((x / 16) + (y / 16)) % 2 == 0;
                        let (mut r, mut g, mut b) = if is_bright_half {
                            if checker {
                                (152u8, 168u8, 184u8)
                            } else {
                                (124u8, 140u8, 158u8)
                            }
                        } else if checker {
                            (38u8, 44u8, 56u8)
                        } else {
                            (26u8, 32u8, 42u8)
                        };
                        // Hotbar icon tile strip across middle-bottom
                        let slot_y0 = (h as f32 * 0.44) as u32;
                        let slot_y1 = (h as f32 * 0.56) as u32;
                        if y >= slot_y0 && y < slot_y1 {
                            let tile = (x / 46) % 6;
                            let (tr, tg, tb): (u8, u8, u8) = match tile {
                                0 => (168, 118, 48),
                                1 => (62, 134, 196),
                                2 => (154, 62, 84),
                                3 => (64, 146, 98),
                                4 => (126, 86, 172),
                                _ => (182, 142, 74),
                            };
                            r = ((u16::from(r) + u16::from(tr) * 2) / 3) as u8;
                            g = ((u16::from(g) + u16::from(tg) * 2) / 3) as u8;
                            b = ((u16::from(b) + u16::from(tb) * 2) / 3) as u8;
                        }
                        bg.put_pixel(x, y, image::Rgba([r, g, b, 255]));
                    }
                }
                bg
            };
            let composite = |bg: &mut image::RgbaImage, rendered: &overlay::RenderedFrame| {
                let w = bg.width().min(rendered.width);
                let h = bg.height().min(rendered.height);
                for y in 0..h {
                    for x in 0..w {
                        let idx = ((y * rendered.width + x) * 4) as usize;
                        let sr = f32::from(rendered.rgba_premul[idx]);
                        let sg = f32::from(rendered.rgba_premul[idx + 1]);
                        let sb = f32::from(rendered.rgba_premul[idx + 2]);
                        let sa = f32::from(rendered.rgba_premul[idx + 3]) / 255.0;
                        let dst = bg.get_pixel_mut(x, y);
                        dst[0] = (sr + f32::from(dst[0]) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                        dst[1] = (sg + f32::from(dst[1]) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                        dst[2] = (sb + f32::from(dst[2]) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                        dst[3] = 255;
                    }
                }
            };

            let build_demo_scene = || {
                let mut s = overlay::OverlayScene::new();
                let l0 = overlay::OverlayLayer::new(0);
                // 3 recommended labels over dark & bright busy backgrounds
                let badges = [
                    (
                        36.0f32,
                        92.0f32,
                        "掌握  [Alt+2]",
                        overlay::Color::rgb(255, 253, 245),
                        overlay::Color::rgb(248, 198, 76),
                    ),
                    (
                        240.0,
                        92.0,
                        "比尔格的祝福  [Alt+4]",
                        overlay::Color::rgb(218, 255, 228),
                        overlay::Color::GREEN,
                    ),
                    (
                        490.0,
                        92.0,
                        "精修  [Shift+1]",
                        overlay::Color::rgb(255, 224, 224),
                        overlay::Color::CORAL,
                    ),
                    (
                        400.0,
                        152.0,
                        "掌握  [Alt+2]",
                        overlay::Color::rgb(255, 253, 245),
                        overlay::Color::rgb(248, 198, 76),
                    ),
                ];
                for (bx, by, txt, fg, accent) in badges {
                    s.push(
                        l0,
                        overlay::OverlayPrimitive::Rect {
                            space: overlay::CoordSpace::WindowFramePixel,
                            x: bx + 6.0,
                            y: by + 44.0,
                            width: 44.0,
                            height: 44.0,
                            fill: None,
                            stroke: Some((
                                accent.with_alpha(248),
                                3.0,
                                overlay::StrokeStyle::Solid,
                            )),
                            radius: 6.0,
                        },
                    );
                    s.push(
                        l0,
                        overlay::OverlayPrimitive::Label {
                            space: overlay::CoordSpace::WindowFramePixel,
                            x: bx,
                            y: by,
                            text: txt.to_string(),
                            text_color: fg,
                            bg_color: overlay::Color::rgba(11, 15, 23, 248),
                            font_size: 15.0,
                            padding: (9.5, 4.5),
                            radius: 5.0,
                            border_color: Some(accent.with_alpha(236)),
                            bold: true,
                        },
                    );
                }
                s.push(
                    l0,
                    overlay::OverlayPrimitive::HudStrip {
                        space: overlay::CoordSpace::WindowFramePixel,
                        x: 36.0,
                        y: 256.0,
                        width: 480.0,
                        height: 80.0,
                        bg_color: overlay::Color::rgba(11, 15, 23, 240),
                        border_color: overlay::Color::rgb(248, 198, 76).with_alpha(195),
                        accent_color: overlay::Color::rgb(248, 198, 76),
                        action_name: "掌握".to_string(),
                        keycap: Some("Alt+2".to_string()),
                        reason_tag: Some("稳健推进".to_string()),
                        metrics_line: "满品 96% · 完工 100% · 剩 14 步".to_string(),
                        metrics_color: None,
                        winrate_label: Some("96%".to_string()),
                        winrate_color: Some(overlay::Color::AMBER),
                        sparkline: Some(overlay::HudSparkline::new(vec![
                            overlay::SparklineSeries::new(
                                "胜率",
                                vec![0.42, 0.58, 0.72, 0.85, 0.96],
                                overlay::Color::AMBER,
                            )
                            .with_fill(overlay::Color::AMBER.with_alpha(38)),
                            overlay::SparklineSeries::new(
                                "品质",
                                vec![0.05, 0.24, 0.48, 0.76, 0.92],
                                overlay::Color::VIOLET,
                            ),
                        ])),
                    },
                );
                s
            };

            let demo_scene = build_demo_scene();
            for (tag, dpi, opacity) in [
                ("overlay-100dpi-op90.png", 1.0f32, 0.90f32),
                ("overlay-100dpi-op65.png", 1.0f32, 0.65f32),
                ("overlay-125dpi-op90.png", 1.25f32, 0.90f32),
            ] {
                let lw = 720u32;
                let lh = 380u32;
                let pw = (lw as f32 * dpi).round() as u32;
                let ph = (lh as f32 * dpi).round() as u32;
                let vp = overlay::OverlayViewport::from_target_and_frame(0, 0, lw, lh, dpi, lw, lh);
                let mut frame = overlay::RenderedFrame::transparent(pw, ph);
                renderer.render_to_size_with_opacity_into(
                    &demo_scene,
                    opacity,
                    overlay::LayerMask::all(),
                    &vp,
                    (pw, ph),
                    &mut frame,
                );
                let mut bg = make_busy_bg(pw, ph);
                composite(&mut bg, &frame);
                bg.save(dir.join(tag)).expect("save overlay visual png");
            }
        }

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn issue12_ui_font_family_config_fallback_and_settings_selector() {
        let temp_dir = std::env::temp_dir().join(format!(
            "icexiv-issue12-font-picker-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");

        // 1. Config serde backward-compat, whitespace normalization, __system__ sentinel, and invalid fallback
        let legacy: config::AppConfig = serde_json::from_str("{}").expect("legacy json");
        assert_eq!(legacy.ui_font_family, None);
        let blank: config::AppConfig =
            serde_json::from_str(r#"{"ui_font_family": "   "}"#).expect("blank json");
        assert_eq!(blank.ui_font_family, None);
        let invalid: config::AppConfig =
            serde_json::from_str(r#"{"ui_font_family": 42}"#).expect("invalid json");
        assert_eq!(invalid.ui_font_family, None);
        let sys_sentinel: config::AppConfig =
            serde_json::from_str(r#"{"ui_font_family": "  __SYSTEM__  "}"#)
                .expect("system sentinel json");
        assert_eq!(
            sys_sentinel.ui_font_family.as_deref(),
            Some(config::UI_FONT_SYSTEM_DEFAULT)
        );
        let trimmed: config::AppConfig =
            serde_json::from_str(r#"{"ui_font_family": "  Microsoft YaHei  "}"#)
                .expect("trimmed json");
        assert_eq!(trimmed.ui_font_family.as_deref(), Some("Microsoft YaHei"));

        // 2. System CJK font discovery is deduplicated and skips pure symbol/Latin noise
        let families = theme::available_system_font_families();
        for (i, a) in families.iter().enumerate() {
            assert!(!a.trim().is_empty());
            for b in &families[i + 1..] {
                assert!(
                    !a.eq_ignore_ascii_case(b),
                    "duplicate font family listed: {a} vs {b}"
                );
            }
        }

        // 3. Missing/uninstalled font family safely falls back to built-in default for egui + overlay
        let ctx = egui::Context::default();
        theme::apply_fonts(&ctx, Some("NonExistentFontFamily_XYZ_999"));
        let default_ov = theme::overlay_font_set_for(None);
        let fallback_ov = theme::overlay_font_set_for(Some("NonExistentFontFamily_XYZ_999"));
        assert_eq!(default_ov.regular.is_some(), fallback_ov.regular.is_some());
        if let (Some(a), Some(b)) = (&default_ov.regular, &fallback_ov.regular) {
            assert_eq!(a.bytes.len(), b.bytes.len());
            assert_eq!(a.face_index, b.face_index);
        }

        // 4. Message::SetUiFontFamily hot-reloads & persists to isolated temp config
        let mut settings = state::AppState::audit_settings_state(false);
        settings.config_path = temp_dir.join("config-font.json");
        settings.set_egui_ctx(ctx.clone());
        let chosen = families
            .first()
            .cloned()
            .unwrap_or_else(|| "Microsoft YaHei".to_string());
        settings.update(Message::SetUiFontFamily(Some(format!("  {chosen}  "))));
        assert_eq!(
            settings.config.ui_font_family.as_deref(),
            Some(chosen.as_str())
        );
        let saved_raw = std::fs::read_to_string(&settings.config_path).expect("read saved config");
        let reloaded: config::AppConfig =
            serde_json::from_str(&saved_raw).expect("parse saved config");
        assert_eq!(reloaded.ui_font_family.as_deref(), Some(chosen.as_str()));

        // Switching to system default sentinel persists cleanly
        settings.update(Message::SetUiFontFamily(Some(
            config::UI_FONT_SYSTEM_DEFAULT.to_string(),
        )));
        assert_eq!(
            settings.config.ui_font_family.as_deref(),
            Some(config::UI_FONT_SYSTEM_DEFAULT)
        );
        let saved_sys =
            std::fs::read_to_string(&settings.config_path).expect("read saved system config");
        let reloaded_sys: config::AppConfig =
            serde_json::from_str(&saved_sys).expect("parse saved system config");
        assert_eq!(
            reloaded_sys.ui_font_family.as_deref(),
            Some(config::UI_FONT_SYSTEM_DEFAULT)
        );

        // Switching back to None restores built-in Sarasa UI SC default and persists
        settings.update(Message::SetUiFontFamily(None));
        assert_eq!(settings.config.ui_font_family, None);
        let saved_raw2 =
            std::fs::read_to_string(&settings.config_path).expect("read saved config 2");
        let reloaded2: config::AppConfig =
            serde_json::from_str(&saved_raw2).expect("parse saved config 2");
        assert_eq!(reloaded2.ui_font_family, None);

        // 5. Headless Settings render check: 界面字体 row renders cleanly with zero overlap/clipping
        for (dark, w, h) in [
            (false, 1180u32, 900u32),
            (true, 1180, 900),
            (false, 800, 640),
        ] {
            let mut s = state::AppState::audit_settings_state(dark);
            s.config_path = temp_dir.join(format!("config-render-{dark}-{w}.json"));
            let (img, out) = render_audit::render_state_to_image(&mut s, w, h);
            let texts = render_audit::collect_text_shapes(&out);
            let font_lbl = texts
                .iter()
                .find(|t| t.text == "界面字体")
                .expect("界面字体 label must render in Settings General tab");
            assert!(
                texts
                    .iter()
                    .any(|t| t.text.contains("内置默认（Sarasa UI SC）")),
                "built-in default Sarasa UI SC combo label must render"
            );
            assert!(
                font_lbl.rect.min.x >= 0.0
                    && font_lbl.rect.max.x <= w as f32
                    && font_lbl.rect.min.y >= 0.0
                    && font_lbl.rect.max.y <= h as f32,
                "界面字体 rect {:?} out of bounds {w}x{h}",
                font_lbl.rect
            );
            for other in &texts {
                if std::ptr::eq(font_lbl, other) {
                    continue;
                }
                let inter = font_lbl.rect.intersect(other.rect);
                assert!(
                    !inter.is_positive() || inter.width() <= 0.5 || inter.height() <= 0.5,
                    "界面字体 ({:?}) overlaps '{}' ({:?}) at dark={dark} {w}x{h}",
                    font_lbl.rect,
                    other.text,
                    other.rect
                );
            }
            if w == 1180
                && let Ok(out_dir) = std::env::var("ICEXIV_FONT_SELECTOR_AUDIT_DIR")
            {
                let dir = std::path::PathBuf::from(out_dir);
                let _ = std::fs::create_dir_all(&dir);
                let fname = if dark {
                    "settings-font-dark.png"
                } else {
                    "settings-font-light.png"
                };
                img.save(dir.join(fname))
                    .expect("save settings font selector png");
            }
        }

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn model_selector_renders_summary_and_opens_notes_url_without_jitter() {
        let sha_a = "609ab4ae67c7cbeb361bc010d4bcb33fe4b1e76573232878f16b5dc8a2526882";
        let sha_b = "89c2706bff044cdb38f8a70aff5123ea63cb18fae8145d5271f05e482261bf3a";

        let mut with_notes = make_fix834_model_entry(
            "craft-rl-v1-1231",
            "v1-1231",
            "Craft RL v1-1231 (38 动作)",
            "2026-12-31T01:45:00Z",
            1,
            sha_a,
            false,
        );
        with_notes.summary = Some("默认通用模型：改善强韧状态与高难配方表现。".to_string());
        with_notes.notes_url = Some("https://craft.icexiv.top/docs/models/v1#v1-1231".to_string());

        let mut without_notes = make_fix834_model_entry(
            "craft-rl-v1",
            "v1",
            "Craft RL v1 (38 动作)",
            "2026-12-27T21:35:00Z",
            1,
            sha_b,
            false,
        );
        without_notes.summary = None;
        without_notes.notes_url = None;

        let mut s = AppState::audit_settings_state(false);
        s.settings_tab = state::SettingsTab::Model;
        s.active_model = state::ActiveModelInfo::unloaded_heuristic();
        s.local_model_paths.clear();
        s.model_manifest = Some(rl_models::ModelManifest {
            schema_version: 1,
            generated_at: "2027-01-01T00:00:00Z".to_string(),
            base_mirrors: Default::default(),
            default_model_id: "craft-rl-v1-1231".to_string(),
            models: vec![with_notes, without_notes],
        });

        let (_, out) = render_audit::render_state_to_image(&mut s, 1180, 960);
        let texts = render_audit::collect_text_shapes(&out);
        assert!(
            texts.iter().any(|t| t
                .text
                .contains("默认通用模型：改善强韧状态与高难配方表现。")),
            "settings model card must display model summary when present"
        );
        let notes_btns: Vec<_> = texts.iter().filter(|t| t.text == "说明 ↗").collect();
        assert_eq!(
            notes_btns.len(),
            1,
            "only entries with valid https notes_url should show 说明 ↗ button"
        );

        // Clicking 说明 ↗ must emit OpenUrl with the exact notes_url
        let click_pos = notes_btns[0].rect.center();
        let click_ctx = eframe::egui::Context::default();
        crate::theme::setup_fonts(&click_ctx);
        crate::theme::apply_theme(&click_ctx, s.config.theme_mode);
        let mut collected_urls = Vec::new();
        for frame in 0..5 {
            let mut raw = eframe::egui::RawInput {
                screen_rect: Some(eframe::egui::Rect::from_min_size(
                    eframe::egui::Pos2::ZERO,
                    eframe::egui::vec2(1180.0, 960.0),
                )),
                time: Some((frame + 1) as f64 * 0.016),
                ..Default::default()
            };
            match frame {
                2 => {
                    raw.events
                        .push(eframe::egui::Event::PointerMoved(click_pos));
                    raw.events.push(eframe::egui::Event::PointerButton {
                        pos: click_pos,
                        button: eframe::egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: eframe::egui::Modifiers::NONE,
                    });
                }
                3 => {
                    raw.events
                        .push(eframe::egui::Event::PointerMoved(click_pos));
                    raw.events.push(eframe::egui::Event::PointerButton {
                        pos: click_pos,
                        button: eframe::egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: eframe::egui::Modifiers::NONE,
                    });
                }
                _ => {}
            }
            let out = click_ctx.run(raw, |ctx| {
                ui::show(ctx, &mut s);
            });
            for cmd in out.platform_output.commands {
                if let eframe::egui::OutputCommand::OpenUrl(open) = cmd {
                    collected_urls.push(open.url);
                }
            }
        }
        assert!(
            collected_urls
                .iter()
                .any(|u| u == "https://craft.icexiv.top/docs/models/v1#v1-1231"),
            "clicking 说明 ↗ must emit OpenUrl for notes_url, got: {collected_urls:?}"
        );
    }

    #[test]
    fn icxv_abi_v2_model_import_pipeline_cosmic_dualbox_and_sim_sandbox_e2e() {
        use craft_rl::{
            AfterstateActivation, AfterstateFeatureVersion, AfterstateNnue, HybridSearchDefaults,
            IcxvCheckpointV2, NNUE_H2_DIM_V21, PiTiny, WeightDtype,
        };
        use vision::{SynthesisObservation, SynthesisWindowRois, ValuePair};

        // 1. Build a synthetic ICXV abi=2 (Plan B shape: 296->256->Pairwise128->64->32->2+11 + PiTiny)
        let value = AfterstateNnue::new_random_with_arch(
            AfterstateFeatureVersion::V2_1,
            NNUE_H2_DIM_V21,
            AfterstateActivation::LeakyRelu,
            true,
            true,
            7701,
        );
        let policy = PiTiny::new_random(7703);
        let ckpt = IcxvCheckpointV2::from_models(
            &value,
            Some(&policy),
            WeightDtype::Fp16,
            HybridSearchDefaults::default(),
            Some(r#"{"abi_version":2,"note":"helper-e2e-test"}"#.to_string()),
        )
        .expect("build abi=2 checkpoint");
        let bytes = ckpt.to_bytes().expect("serialize abi=2 checkpoint");

        let tmp_dir =
            std::env::temp_dir().join(format!("icexiv-helper-v2-e2e-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let v2_path = tmp_dir.join("craft-rl-v2.icxv");
        std::fs::write(&v2_path, &bytes).expect("write v2 checkpoint");

        // 2. Import via AppState (Message::ImportLocalModel) -> verifies APP_MAX_ABI == 2,
        //    ActiveModelStore hot-swap, badge, tech_summary, engine_badge, and telemetry model_abi.
        assert_eq!(rl_models::APP_MAX_ABI, 2);
        let mut state = AppState::new_isolated(None);
        state.update(Message::SetLocalImportPath(
            v2_path.to_string_lossy().into_owned(),
        ));
        state.update(Message::ImportLocalModel);

        assert_eq!(state.active_model.abi_version, 2);
        assert!(state.active_model.loaded_in_memory);
        assert_eq!(state.active_model.compact_badge(), "Craft RL v2");
        assert!(state.active_model.tech_summary().contains("Hybrid"));
        assert!(!state.active_model.tech_summary().contains("ICXV"));
        assert!(!state.active_model.tech_summary().contains("ABI"));
        assert_eq!(state.live.engine_badge, "Hybrid-v2");
        assert_eq!(state.telemetry_model_info().abi_version, 2);
        assert!(
            state
                .model_store
                .current()
                .and_then(|m| m.v2_hybrid())
                .is_some(),
            "ActiveModelStore must hold V2Hybrid handle"
        );

        // 3. Exercise LiveCopilotPipeline single-craft inference with V2Hybrid handle
        let spec = craft_sim::damaged_waterway_component_preset(&state.effective_profile());
        let mut pipeline = runtime::LiveCopilotPipeline::new(spec.clone(), 0);
        let worker_cfg = runtime::SharedWorkerConfig {
            job: DoHJob::Wvr,
            profile: state.effective_profile(),
            pinned_spec: Some(spec.clone()),
            speed_preference: state.config.speed_mode(),
            collectible_goal_mode: state.config.collectible_goal_mode,
            cosmic_duty_limit_enabled: true,
            cosmic_duty_per_craft_limit: craft_session::COSMIC_DUTY_LIMIT_DEFAULT,
            experimental_cosmic_mission_mode: false,
            cosmic_mission_finish_seq: 0,
            calibration: ffprofile::GeometryCalibration::default(),
            capture_backend_preference: platform::CaptureBackendPreference::Auto,
            snapshot: None,
            snapshot_rev: 0,
            model_rev: state.model_rev,
            solver_rev: state.solver_rev,
            reset_seq: 0,
            local_api: None,
            overlay: None,
        };
        let obs = SynthesisObservation {
            window_open: true,
            step: Some(1),
            progress: Some(ValuePair {
                current: 0,
                max: spec.max_progress,
            }),
            quality: Some(ValuePair {
                current: 0,
                max: spec.max_quality,
            }),
            durability: Some(ValuePair {
                current: u32::from(spec.max_durability),
                max: u32::from(spec.max_durability),
            }),
            cp: Some(ValuePair {
                current: u32::from(spec.max_cp),
                max: u32::from(spec.max_cp),
            }),
            condition: Some(CraftCondition::Normal),
            crafter_level: Some(100),
            observed_buffs: None,
            confidence: 0.99,
        };
        let payload = pipeline
            .ingest_sample(
                "headless-v2",
                "FFXIV",
                obs,
                None,
                None,
                5.0,
                3.0,
                (1920, 1080),
                None,
                SynthesisWindowRois::default(),
                Some(true),
                false,
                None,
                &worker_cfg,
                state.model_store.current_handle(),
                1_700_000_000_000,
                None,
            )
            .expect("v2 pipeline ingest");
        let solve_out = payload
            .solve_output
            .as_ref()
            .expect("v2 pipeline must produce solve_output");
        assert!(!solve_out.recommendations.is_empty());
        assert_eq!(solve_out.auto_stance_label, "Hybrid-MCTS v2");

        // 4. Exercise SimSandbox (`--sim`) across single-craft, Cosmic cap1-litas1, and Cosmic DualBox
        let mut sandbox = sim_sandbox::SimSandbox::new();
        let profile = state.effective_profile();
        let handle = state.model_store.current_handle();

        // Single-craft Live scene
        let live_out = sandbox.load_scene(
            sim_sandbox::SimScene::Live,
            DoHJob::Wvr,
            &profile,
            handle.clone(),
            craft_rl::SpeedPreferenceMode::Auto,
        );
        assert_eq!(live_out.live.engine_badge, "Hybrid-v2");
        assert!(!live_out.live.recommendations.is_empty());

        // Cosmic cap1-litas1 (mission mode disabled, cosmic recipe with duty limit=1)
        sandbox.experimental_cosmic_mission_mode = false;
        sandbox.cosmic_duty_limit_enabled = true;
        sandbox.cosmic_duty_per_craft_limit = 1;
        let cap1_out = sandbox.start_new_craft(
            sim_sandbox::SimRecipeKind::CosmicSteadyHand,
            DoHJob::Wvr,
            &profile,
            handle.clone(),
            craft_rl::SpeedPreferenceMode::Auto,
        );
        assert_eq!(cap1_out.live.engine_badge, "Hybrid-v2");
        assert!(!cap1_out.live.recommendations.is_empty());

        // Cosmic Exploration DualBox (U1067 2-craft chain)
        sandbox.experimental_cosmic_mission_mode = true;
        let dualbox_out = sandbox.load_scene(
            sim_sandbox::SimScene::CosmicU1067,
            DoHJob::Wvr,
            &profile,
            handle,
            craft_rl::SpeedPreferenceMode::Auto,
        );
        assert_eq!(dualbox_out.live.engine_badge, "Hybrid-v2");
        assert!(!dualbox_out.live.recommendations.is_empty());

        // 5. Unload cleanly resets engine_badge back to Heuristic
        state.update(Message::UnloadModel);
        assert_eq!(state.active_model.abi_version, 0);
        assert_eq!(state.live.engine_badge, "Heuristic");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
