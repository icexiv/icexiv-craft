//! Application-specific identity, endpoints, and host configurations injected into
//! the generic `updater` and `platform` crates.

use platform::{PlatformHostConfig, WindowSelector};
use updater::{BuildIdentity, MirrorSource, UpdaterConfig};

pub const APP_NAME: &str = "icexiv-craft-helper";
pub const APP_OVERLAY_NAMESPACE: &str = "icexiv-craft-helper-overlay";

/// Short compile-time git commit hash (7 chars, plus `-dirty` when built from a dirty local tree),
/// or empty string when git metadata is unavailable.
pub const APP_COMMIT_SHORT: &str = match option_env!("ICEXIV_EMBEDDED_COMMIT_SHORT") {
    Some(v) => v,
    None => "",
};

/// Full compile-time git commit SHA (40 hex chars when available), or empty string when unavailable.
pub const APP_COMMIT_FULL: &str = match option_env!("ICEXIV_EMBEDDED_COMMIT_FULL") {
    Some(v) => v,
    None => "",
};

/// Domestic primary release manifest endpoint (`icexiv.top`).
pub const CN_LATEST_URL: &str = "https://icexiv.top/downloads/icexiv-craft-helper.json";

/// Domestic CDN release mirror prefix (`cdn.icexiv.top`).
#[allow(dead_code)]
pub const CN_CDN_BASE_URL: &str = "https://cdn.icexiv.top/releases/icexiv-craft";

/// Fallback GitHub Release manifest endpoint (stable latest).
pub const GITHUB_LATEST_URL: &str =
    "https://github.com/icexiv/icexiv-craft/releases/latest/download/icexiv-craft-helper.json";

/// Fallback GitHub Release manifest endpoint for the rolling `dev-build` channel.
pub const GITHUB_DEV_LATEST_URL: &str =
    "https://github.com/icexiv/icexiv-craft/releases/download/dev-build/icexiv-craft-helper.json";

pub fn app_commit_short() -> Option<&'static str> {
    let trimmed = APP_COMMIT_SHORT.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

pub fn app_commit_full() -> Option<&'static str> {
    let trimmed = APP_COMMIT_FULL.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

pub fn shorten_commit_hash(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(stem) = trimmed.strip_suffix("-dirty") {
        let short: String = stem.chars().take(7).collect();
        format!("{short}-dirty")
    } else {
        trimmed.chars().take(7).collect()
    }
}

/// Resolve the displayable short commit hash for a [`BuildIdentity`], preserving any `-dirty`
/// suffix embedded by `build.rs` when the identity matches the current binary's commit.
pub fn identity_commit_short(identity: &BuildIdentity) -> Option<String> {
    let id_commit = identity
        .commit
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    if let Some(embedded_full) = app_commit_full()
        && id_commit.eq_ignore_ascii_case(embedded_full)
        && let Some(embedded_short) = app_commit_short()
    {
        return Some(embedded_short.to_string());
    }
    Some(shorten_commit_hash(id_commit))
}

/// Format CLI `--version` headline:
/// - with hash: `icexiv-craft-helper 0.1.0 (f605daf)`
/// - without hash: `icexiv-craft-helper 0.1.0`
pub fn format_cli_version_line(version: &str, commit_short: Option<&str>) -> String {
    let ver = version.trim().trim_start_matches('v');
    match commit_short.map(str::trim).filter(|s| !s.is_empty()) {
        Some(short) => format!("{APP_NAME} {ver} ({short})"),
        None => format!("{APP_NAME} {ver}"),
    }
}

/// Format UI version badge (bottom status bar & Settings updater card):
/// - with hash: `v0.1.0 · f605daf`
/// - without hash: `v0.1.0`
pub fn format_version_badge(version: &str, commit_short: Option<&str>) -> String {
    let trimmed = version.trim();
    let base = if trimmed.starts_with("dev") || trimmed.starts_with("nightly") {
        trimmed.to_string()
    } else {
        format!("v{}", trimmed.trim_start_matches('v'))
    };
    match commit_short.map(str::trim).filter(|s| !s.is_empty()) {
        Some(short) => format!("{base} · {short}"),
        None => base,
    }
}

/// Build compile-time [`BuildIdentity`] from `ICEXIV_CRAFT_HELPER_BUILD_*` env vars,
/// automatically falling back to `build.rs`-embedded git commit metadata.
pub fn current_build_identity() -> BuildIdentity {
    let exe = std::env::current_exe().ok();
    BuildIdentity::from_metadata(
        option_env!("ICEXIV_CRAFT_HELPER_BUILD_VERSION").unwrap_or(env!("CARGO_PKG_VERSION")),
        option_env!("ICEXIV_CRAFT_HELPER_BUILD_COMMIT")
            .filter(|s| !s.is_empty())
            .or_else(app_commit_full),
        option_env!("ICEXIV_CRAFT_HELPER_BUILD_CHANNEL"),
        option_env!("ICEXIV_CRAFT_HELPER_BUILD_NUMBER").and_then(|v| v.parse().ok()),
        option_env!("ICEXIV_CRAFT_HELPER_BUILD_ATTEMPT").and_then(|v| v.parse().ok()),
        cfg!(feature = "nix-package"),
        option_env!("ICEXIV_CRAFT_HELPER_BUILD_DISTRIBUTION"),
        exe.as_deref(),
    )
    .with_published_at(option_env!("ICEXIV_CRAFT_HELPER_BUILD_TIMESTAMP").filter(|s| !s.is_empty()))
}

/// Build an [`UpdaterConfig`] with all `icexiv-craft-helper` URLs, staging dir, User-Agent,
/// and platform hints injected.
pub fn app_updater_config(prefer_github: bool) -> UpdaterConfig {
    let endpoints = if prefer_github {
        vec![
            (MirrorSource::Github, GITHUB_LATEST_URL.to_string()),
            (MirrorSource::CnCdn, CN_LATEST_URL.to_string()),
            (MirrorSource::Github, GITHUB_DEV_LATEST_URL.to_string()),
        ]
    } else {
        vec![
            (MirrorSource::CnCdn, CN_LATEST_URL.to_string()),
            (MirrorSource::Github, GITHUB_LATEST_URL.to_string()),
            (MirrorSource::Github, GITHUB_DEV_LATEST_URL.to_string()),
        ]
    };
    let mut cfg = UpdaterConfig::for_app(APP_NAME, current_build_identity(), endpoints);
    cfg.readonly_macos_volume_hint = Some(
        "当前运行在只读卷（{path}），请先将 icexiv-craft-helper.app 拖入 /Applications 后再自动更新。"
            .to_string(),
    );
    cfg.manual_download_hint = Some("https://icexiv.top 或 GitHub Release".to_string());
    cfg
}

/// Windows native FFXIV positive-identity matcher (`FFXIVGAME` class or `ffxiv_dx11.exe` / `ffxiv.exe`).
#[cfg(any(target_os = "windows", test))]
pub fn ffxiv_window_selector_windows() -> WindowSelector {
    WindowSelector::Any {
        classes: vec![
            "FFXIVGAME".to_string(),
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
        ],
        title_guarded_classes: Vec::new(),
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    }
}

/// Linux (Hyprland / Wayland / Wine / Proton) FFXIV positive-identity matcher.
#[cfg(any(target_os = "linux", test))]
pub fn ffxiv_window_selector_linux() -> WindowSelector {
    WindowSelector::Any {
        classes: vec![
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
            "FFXIVGAME".to_string(),
            "steam_app_39210".to_string(),
            "steam_app_312060".to_string(),
        ],
        title_guarded_classes: vec!["wine*".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    }
}

/// macOS (XIV on Mac / official wrapper) FFXIV positive-identity matcher.
#[cfg(any(target_os = "macos", test))]
pub fn ffxiv_window_selector_macos() -> WindowSelector {
    WindowSelector::Any {
        classes: vec![
            "FINAL FANTASY XIV ONLINE".to_string(),
            "ffxiv_dx11.exe".to_string(),
            "ffxiv.exe".to_string(),
        ],
        title_guarded_classes: vec!["XIV on Mac".to_string(), "wine*".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
    }
}

/// Platform-native strict positive-identity FFXIV window matcher.
pub fn ffxiv_window_selector() -> WindowSelector {
    #[cfg(target_os = "windows")]
    {
        ffxiv_window_selector_windows()
    }
    #[cfg(target_os = "linux")]
    {
        ffxiv_window_selector_linux()
    }
    #[cfg(target_os = "macos")]
    {
        ffxiv_window_selector_macos()
    }
}

/// Build a [`PlatformHostConfig`] for `icexiv-craft-helper` window capture & click-through overlay.
pub fn app_platform_host_config() -> PlatformHostConfig {
    PlatformHostConfig {
        app_name: APP_NAME.to_string(),
        overlay_namespace: APP_OVERLAY_NAMESPACE.to_string(),
        screen_capture_permission_hint: Some(
            "请在「系统设置 → 隐私与安全性 → 录屏与系统录音」中授权 icexiv-craft-helper"
                .to_string(),
        ),
        initial_target: Some(ffxiv_window_selector()),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use platform::{WindowInfo, score_window_candidate};

    use super::{
        APP_COMMIT_FULL, APP_COMMIT_SHORT, ffxiv_window_selector_linux,
        ffxiv_window_selector_macos, ffxiv_window_selector_windows, format_cli_version_line,
        format_version_badge, shorten_commit_hash,
    };

    #[test]
    fn commit_hash_formatting_and_build_embedding() {
        assert_eq!(
            format_cli_version_line("0.1.0", Some("f605daf")),
            "icexiv-craft-helper 0.1.0 (f605daf)"
        );
        assert_eq!(
            format_cli_version_line("0.1.0", None),
            "icexiv-craft-helper 0.1.0"
        );
        assert_eq!(
            format_cli_version_line("v0.1.0", Some("")),
            "icexiv-craft-helper 0.1.0"
        );
        assert_eq!(
            format_version_badge("0.1.0", Some("f605daf")),
            "v0.1.0 · f605daf"
        );
        assert_eq!(format_version_badge("0.1.0", None), "v0.1.0");
        assert_eq!(
            format_version_badge("dev-build", Some("f605daf")),
            "dev-build · f605daf"
        );
        assert_eq!(
            shorten_commit_hash("f605daf1234567890abcdef1234567890abcdef1"),
            "f605daf"
        );
        assert_eq!(
            shorten_commit_hash("f605daf1234567890-dirty"),
            "f605daf-dirty"
        );
        // Inside this git workspace, build.rs must embed both short and full commit hashes.
        assert!(
            APP_COMMIT_SHORT.len() >= 7,
            "APP_COMMIT_SHORT must be embedded from git: {APP_COMMIT_SHORT:?}"
        );
        assert_eq!(
            APP_COMMIT_FULL.len(),
            40,
            "APP_COMMIT_FULL must be a 40-char SHA: {APP_COMMIT_FULL:?}"
        );
    }

    fn mk_win(
        class: &str,
        process_name: Option<&str>,
        process_path: Option<&str>,
        title: &str,
    ) -> WindowInfo {
        WindowInfo {
            native_id: "0x100".to_string(),
            class: class.to_string(),
            title: title.to_string(),
            process_name: process_name.map(ToOwned::to_owned),
            process_path: process_path.map(PathBuf::from),
            width: 1920,
            height: 1080,
            visible: true,
        }
    }

    #[test]
    fn windows_ffxiv_selector_accepts_native_and_rejects_non_game_windows() {
        let sel = ffxiv_window_selector_windows();

        assert!(
            score_window_candidate(
                &mk_win(
                    "FFXIVGAME",
                    Some("ffxiv_dx11.exe"),
                    Some(r"D:\最终幻想XIV\game\ffxiv_dx11.exe"),
                    "最终幻想XIV"
                ),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(
                &mk_win("FFXIVGAME", Some("ffxiv.exe"), None, "FINAL FANTASY XIV"),
                &sel
            )
            .is_some()
        );

        for bad in [
            mk_win(
                "CabinetWClass",
                Some("explorer.exe"),
                Some(r"C:\Windows\explorer.exe"),
                "My Games\\FINAL FANTASY XIV - A Realm Reborn",
            ),
            mk_win(
                "CASCADIA_HOSTING_WINDOW_CLASS",
                Some("WindowsTerminal.exe"),
                None,
                "最终幻想XIV",
            ),
            mk_win(
                "Chrome_WidgetWin_1",
                Some("Code.exe"),
                None,
                "FINAL FANTASY XIV - Visual Studio Code",
            ),
            mk_win("TWINCONTROL", Some("wegame.exe"), None, "最终幻想XIV"),
            mk_win(
                "TXGuiFoundation",
                Some("QQ.exe"),
                None,
                "最终幻想XIV 讨论群",
            ),
            mk_win(
                "wine64-preloader",
                Some("wine64-preloader"),
                None,
                "FINAL FANTASY XIV",
            ),
            mk_win(
                "ImGui Platform",
                Some("ffxiv_dx11.exe"),
                Some(r"D:\最终幻想XIV\game\ffxiv_dx11.exe"),
                "最终幻想XIV",
            ),
        ] {
            assert!(
                score_window_candidate(&bad, &sel).is_none(),
                "Windows selector must reject non-FFXIV window: {bad:?}"
            );
        }

        // Renamed FFXIVGAME main window (e.g. via Dalamud title plugin) must still outrank
        // any non-FFXIVGAME same-process auxiliary window carrying the exact default title.
        let main_renamed = mk_win(
            "FFXIVGAME",
            Some("ffxiv_dx11.exe"),
            Some(r"D:\最终幻想XIV\game\ffxiv_dx11.exe"),
            "FF14 - Custom Title",
        );
        let aux_same_pid = mk_win(
            "AuxPluginHostWindow",
            Some("ffxiv_dx11.exe"),
            Some(r"D:\最终幻想XIV\game\ffxiv_dx11.exe"),
            "最终幻想XIV",
        );
        let main_score = score_window_candidate(&main_renamed, &sel).expect("main window score");
        let aux_score = score_window_candidate(&aux_same_pid, &sel).expect("aux window score");
        assert!(
            main_score > aux_score,
            "FFXIVGAME class ({main_score}) must strictly outrank same-PID aux window ({aux_score})"
        );
    }

    #[test]
    fn linux_ffxiv_selector_accepts_whitelist_and_cmdline_proof_and_rejects_terminals() {
        let sel = ffxiv_window_selector_linux();

        assert!(
            score_window_candidate(
                &mk_win(
                    "ffxiv_dx11.exe",
                    Some("ffxiv_dx11.exe"),
                    None,
                    "FINAL FANTASY XIV"
                ),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(
                &mk_win("steam_app_39210", Some("steam_app_39210"), None, ""),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(
                &mk_win("steam_app_312060", None, None, "FINAL FANTASY XIV"),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(
                &mk_win(
                    "wine-generic",
                    Some("wine-generic"),
                    Some("/home/user/LinuxGames/ffxiv/game/ffxiv_dx11.exe"),
                    "",
                ),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(
                &mk_win(
                    "wine64-preloader",
                    Some("wine64-preloader"),
                    None,
                    "FINAL FANTASY XIV"
                ),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(&mk_win("wine64-preloader", None, None, "最终幻想XIV"), &sel)
                .is_some()
        );

        for bad in [
            mk_win(
                "kitty",
                Some("kitty"),
                None,
                "~/LinuxGames/ffxiv/game/sqpack (find: Linux)",
            ),
            mk_win(
                "com.mitchellh.ghostty",
                Some("ghostty"),
                None,
                "My Games/FINAL FANTASY XIV - A Realm Reborn",
            ),
            mk_win("Alacritty", Some("alacritty"), None, "FINAL FANTASY XIV"),
            mk_win(
                "org.wezfurlong.wezterm",
                Some("wezterm"),
                None,
                "最终幻想XIV",
            ),
            mk_win("foot", Some("foot"), None, "FINAL FANTASY XIV"),
            mk_win(
                "wine64-preloader",
                Some("wine64-preloader"),
                None,
                "My Games/FINAL FANTASY XIV - A Realm Reborn",
            ),
            mk_win(
                "wine64-preloader",
                Some("wine64-preloader"),
                None,
                "XIVLauncher",
            ),
        ] {
            assert!(
                score_window_candidate(&bad, &sel).is_none(),
                "Linux selector must reject non-FFXIV window: {bad:?}"
            );
        }
    }

    #[test]
    fn macos_ffxiv_selector_accepts_game_and_rejects_finder_terminals_and_launcher_settings() {
        let sel = ffxiv_window_selector_macos();

        assert!(
            score_window_candidate(
                &mk_win(
                    "FINAL FANTASY XIV ONLINE",
                    Some("FINAL FANTASY XIV ONLINE"),
                    None,
                    "FINAL FANTASY XIV",
                ),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(
                &mk_win("XIV on Mac", Some("XIV on Mac"), None, "FINAL FANTASY XIV"),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(
                &mk_win("XIV on Mac", Some("XIV on Mac"), None, "最终幻想XIV"),
                &sel
            )
            .is_some()
        );
        assert!(
            score_window_candidate(
                &mk_win(
                    "wine64-preloader",
                    Some("wine64-preloader"),
                    None,
                    "FINAL FANTASY XIV"
                ),
                &sel
            )
            .is_some()
        );

        for bad in [
            mk_win(
                "XIV on Mac",
                Some("XIV on Mac"),
                None,
                "XIV on Mac Settings",
            ),
            mk_win("XIV on Mac", Some("XIV on Mac"), None, "XIV on Mac"),
            mk_win("XIV on Mac", Some("XIV on Mac"), None, ""),
            mk_win(
                "Finder",
                Some("Finder"),
                None,
                "FINAL FANTASY XIV - A Realm Reborn",
            ),
            mk_win("iTerm2", Some("iTerm2"), None, "FINAL FANTASY XIV"),
            mk_win("Terminal", Some("Terminal"), None, "最终幻想XIV"),
            mk_win("Code", Some("Code"), None, "FINAL FANTASY XIV"),
        ] {
            assert!(
                score_window_candidate(&bad, &sel).is_none(),
                "macOS selector must reject non-FFXIV window: {bad:?}"
            );
        }
    }
}
