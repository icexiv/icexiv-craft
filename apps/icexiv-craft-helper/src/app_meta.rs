//! Application-specific identity, endpoints, and host configurations injected into
//! the generic `updater` and `platform` crates.

use platform::{PlatformHostConfig, WindowSelector};
use updater::{BuildIdentity, MirrorSource, UpdaterConfig};

pub const APP_NAME: &str = "icexiv-craft-helper";
pub const APP_OVERLAY_NAMESPACE: &str = "icexiv-craft-helper-overlay";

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

/// Build compile-time [`BuildIdentity`] from `ICEXIV_CRAFT_HELPER_BUILD_*` env vars.
pub fn current_build_identity() -> BuildIdentity {
    let exe = std::env::current_exe().ok();
    BuildIdentity::from_metadata(
        option_env!("ICEXIV_CRAFT_HELPER_BUILD_VERSION").unwrap_or(env!("CARGO_PKG_VERSION")),
        option_env!("ICEXIV_CRAFT_HELPER_BUILD_COMMIT").filter(|s| !s.is_empty()),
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

/// Cross-platform FFXIV window matcher (Linux Wine/Wayland class, Win32 class, CN/Global titles).
pub fn ffxiv_window_selector() -> WindowSelector {
    WindowSelector::Any {
        classes: vec!["ffxiv_dx11.exe".to_string(), "FFXIVGAME".to_string()],
        titles: vec!["最终幻想XIV".to_string(), "FINAL FANTASY XIV".to_string()],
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
