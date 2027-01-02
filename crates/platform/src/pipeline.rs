//! Shared cross-platform window selection, frame post-processing, pluggable capture pipeline,
//! and unified overlay coordinator built on top of [`crate::primitives`].

use std::borrow::Cow;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use image::RgbaImage;
use overlay::{
    LayerMask, OverlayFontFace, OverlayFontSet, OverlayHostStatus, OverlayRenderer, OverlayScene,
    OverlayViewport, RenderedFrame,
};

use crate::primitives::{
    ClientSizeHint, CropRect, FrameSource, OverlaySurface, PixelFormat, RawFrame, WindowInspector,
    WindowSnapshot,
};
use crate::{
    CaptureBackendPreference, CaptureDegradedInfo, CapturedFrame, OverlayBackend, PlatformError,
    PlatformHostConfig, TargetWindowGeometry, WindowCapturer, WindowInfo, WindowSelector,
};

// ═══════════════════════════════════════════════════════════════════════════════
// 1. Cross-platform window priority matching & browser filtering
// ═══════════════════════════════════════════════════════════════════════════════

/// Common browser executable/class tokens filtered out on title-only matches so guide web pages
/// never steal capture or overlay attachment from the target game window.
const BROWSER_TOKENS: &[&str] = &[
    "chrome",
    "google-chrome",
    "chromium",
    "msedge",
    "edge",
    "firefox",
    "firefox-esr",
    "librewolf",
    "waterfox",
    "zen",
    "zen-browser",
    "brave",
    "brave-browser",
    "vivaldi",
    "opera",
    "safari",
    "webkit",
    "arc",
    "floorp",
    "thorium",
    "qqbrowser",
    "360chrome",
    "360se",
    "sogouexplorer",
    "ucbrowser",
    "quark",
    "2345explorer",
    "maxthon",
    "yandex",
    "yandex-browser",
    "msedgewebview2",
    "edgewebview2",
    "mozillawindowclass",
];

fn normalize_exec_token(raw: &str) -> String {
    let trimmed = raw.trim();
    let basename = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    basename
        .strip_suffix(".exe")
        .unwrap_or(&basename)
        .to_string()
}

fn token_is_browser(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("chrome_widgetwin") || lower.starts_with("mozilla") {
        return true;
    }
    let norm = normalize_exec_token(trimmed);
    BROWSER_TOKENS.contains(&norm.as_str())
}

/// Returns `true` if the window class or process name belongs to a known web browser.
pub fn is_browser_window(class: &str, process_name: Option<&str>) -> bool {
    token_is_browser(class) || process_name.is_some_and(token_is_browser)
}

/// Returns `true` if the window class belongs to an ImGui multi-viewport auxiliary window
/// (such as Dalamud plugin popups hosted inside `ffxiv_dx11.exe`) that must never steal
/// capture or overlay binding from the real game window.
pub fn is_imgui_auxiliary_window(class: &str) -> bool {
    let lower = class.trim().to_ascii_lowercase();
    lower == "imgui platform" || lower.starts_with("imgui platform")
}

fn parse_hex_id(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

fn native_id_matches(a: &str, b: &str) -> bool {
    let ta = a.trim();
    let tb = b.trim();
    if ta.is_empty() || tb.is_empty() {
        return false;
    }
    if ta.eq_ignore_ascii_case(tb) {
        return true;
    }
    matches!((parse_hex_id(ta), parse_hex_id(tb)), (Some(x), Some(y)) if x == y)
}

fn path_exec_filename(path: &Path) -> Option<&str> {
    let raw = path.to_str()?.trim().trim_end_matches(['/', '\\']);
    let name = raw.rsplit(['/', '\\']).next()?.trim();
    (!name.is_empty()).then_some(name)
}

fn token_matches_exact_identity(candidate: &str, needle: &str) -> bool {
    let c = candidate.trim();
    let n = needle.trim();
    if c.is_empty() || n.is_empty() {
        return false;
    }
    if c.eq_ignore_ascii_case(n) {
        return true;
    }
    let c_base = c.rsplit(['/', '\\']).next().unwrap_or(c).trim();
    let n_base = n.rsplit(['/', '\\']).next().unwrap_or(n).trim();
    if c_base.eq_ignore_ascii_case(n_base) {
        return true;
    }
    // Only strip `.exe` when the configured needle itself did not explicitly specify `.exe`.
    if !n_base.to_ascii_lowercase().ends_with(".exe") {
        let norm_needle = normalize_exec_token(n_base);
        if !norm_needle.is_empty() && normalize_exec_token(c_base) == norm_needle {
            return true;
        }
    }
    false
}

fn token_matches_guarded_identity(candidate: &str, pattern: &str) -> bool {
    let c = candidate.trim();
    let p = pattern.trim();
    if c.is_empty() || p.is_empty() {
        return false;
    }
    if let Some(prefix) = p.strip_suffix('*') {
        let prefix = prefix.trim();
        if prefix.is_empty() {
            return false;
        }
        let prefix_lower = prefix.to_ascii_lowercase();
        let c_base = c.rsplit(['/', '\\']).next().unwrap_or(c).trim();
        return c.to_ascii_lowercase().starts_with(&prefix_lower)
            || c_base.to_ascii_lowercase().starts_with(&prefix_lower);
    }
    token_matches_exact_identity(c, p)
}

fn process_path_matches_needle(process_path: Option<&Path>, needle: &str) -> bool {
    let Some(filename) = process_path.and_then(path_exec_filename) else {
        return false;
    };
    token_matches_exact_identity(filename, needle)
}

fn guarded_identity_matches(
    pattern: &str,
    class: &str,
    process_name: Option<&str>,
    process_path: Option<&Path>,
) -> bool {
    token_matches_guarded_identity(class, pattern)
        || process_name.is_some_and(|proc_name| token_matches_guarded_identity(proc_name, pattern))
        || process_path
            .and_then(path_exec_filename)
            .is_some_and(|filename| token_matches_guarded_identity(filename, pattern))
}

fn exact_title_matches(needle: &str, title: &str) -> bool {
    let n = needle.trim();
    let t = title.trim();
    !n.is_empty() && !t.is_empty() && t.eq_ignore_ascii_case(n)
}

fn title_match_tier(needle: &str, title: &str) -> Option<i32> {
    let n = needle.trim();
    if n.is_empty() || title.is_empty() {
        return None;
    }
    if title.trim().eq_ignore_ascii_case(n) {
        Some(300)
    } else if title.contains(n) || title.to_ascii_lowercase().contains(&n.to_ascii_lowercase()) {
        Some(100)
    } else {
        None
    }
}

/// Score a candidate window against a [`WindowSelector`].
///
/// Priority order:
/// 1. Exact `NativeId` (`10_000+`)
/// 2. Executable filename proof from `process_path` (`2_000+`, e.g. `/proc/<pid>/cmdline` or
///    Win32 full image path matching `ffxiv_dx11.exe` / `ffxiv.exe`)
/// 3. Strong window class / `process_name` match (`1_000+`, e.g. `FFXIVGAME`, `ffxiv_dx11.exe`,
///    `steam_app_39210`, `FINAL FANTASY XIV ONLINE`)
/// 4. Guarded wrapper/launcher identity (`title_guarded_classes`, e.g. `XIV on Mac`, `wine*`)
///    **only** when the window title exactly equals one of `titles` (`800+`)
///
/// [`WindowSelector::Any`] strictly requires positive identity proof and **never** falls back
/// to unguarded title-only substring matching, ensuring terminals, file managers, editors,
/// browsers, and launchers cannot hijack capture or overlay attachment.
pub fn score_window_candidate(window: &WindowInfo, selector: &WindowSelector) -> Option<i32> {
    let browser = is_browser_window(&window.class, window.process_name.as_deref());
    let has_area = window.width > 0 && window.height > 0;
    let vis_bonus = if window.visible && has_area {
        100
    } else if window.visible {
        40
    } else {
        0
    };
    let area_bonus =
        ((u64::from(window.width) * u64::from(window.height)).min(8_000_000) / 100_000) as i32;

    match selector {
        WindowSelector::NativeId(id) => {
            native_id_matches(&window.native_id, id).then_some(10_000 + vis_bonus + area_bonus)
        }
        WindowSelector::Class(needle) => {
            if is_imgui_auxiliary_window(&window.class) || (!window.visible && !has_area) {
                return None;
            }
            let path_hit = process_path_matches_needle(window.process_path.as_deref(), needle);
            let direct_class_hit = token_matches_exact_identity(&window.class, needle);
            let class_hit = direct_class_hit
                || window
                    .process_name
                    .as_deref()
                    .is_some_and(|proc_name| token_matches_exact_identity(proc_name, needle));
            let direct_class_bonus = if direct_class_hit { 400 } else { 0 };
            if path_hit {
                let class_bonus = if class_hit { 200 } else { 0 };
                Some(2_000 + class_bonus + direct_class_bonus + vis_bonus + area_bonus)
            } else if class_hit {
                Some(1_000 + direct_class_bonus + vis_bonus + area_bonus)
            } else {
                None
            }
        }
        WindowSelector::Title(needle) => {
            if browser || is_imgui_auxiliary_window(&window.class) || (!window.visible && !has_area)
            {
                return None;
            }
            title_match_tier(needle, &window.title).map(|base| base + vis_bonus + area_bonus)
        }
        WindowSelector::Any {
            classes,
            title_guarded_classes,
            titles,
        } => {
            if is_imgui_auxiliary_window(&window.class) || (!window.visible && !has_area) {
                return None;
            }
            let path_hit = classes
                .iter()
                .any(|c| process_path_matches_needle(window.process_path.as_deref(), c));
            let direct_class_hit = classes
                .iter()
                .any(|c| token_matches_exact_identity(&window.class, c));
            let class_hit = direct_class_hit
                || classes.iter().any(|c| {
                    window
                        .process_name
                        .as_deref()
                        .is_some_and(|proc_name| token_matches_exact_identity(proc_name, c))
                });
            let exact_title_hit = titles.iter().any(|t| exact_title_matches(t, &window.title));

            if path_hit || class_hit {
                let base = match (path_hit, class_hit) {
                    (true, true) => 2_200,
                    (true, false) => 2_000,
                    (false, true) => 1_000,
                    (false, false) => unreachable!(),
                };
                // Reward explicit OS window class match (e.g. `FFXIVGAME`) over process-only
                // auxiliary windows in the same PID even when a title-renaming plugin is active.
                let direct_class_bonus = if direct_class_hit { 400 } else { 0 };
                let title_bonus = if exact_title_hit { 200 } else { 0 };
                return Some(base + direct_class_bonus + title_bonus + vis_bonus + area_bonus);
            }

            let guarded_hit = title_guarded_classes.iter().any(|pattern| {
                guarded_identity_matches(
                    pattern,
                    &window.class,
                    window.process_name.as_deref(),
                    window.process_path.as_deref(),
                )
            });
            if guarded_hit && exact_title_hit {
                return Some(800 + vis_bonus + area_bonus);
            }

            None
        }
    }
}

/// Re-validate that a queried [`WindowSnapshot`] still satisfies `selector`.
///
/// Preserves binding across temporary minimize/unmap transitions (where reported size may be
/// `0x0`), while immediately failing when the window's identity or title no longer matches.
pub fn snapshot_matches_selector(snapshot: &WindowSnapshot, selector: &WindowSelector) -> bool {
    let mut info = snapshot.to_window_info();
    info.visible = true;
    info.width = info.width.max(1);
    info.height = info.height.max(1);
    score_window_candidate(&info, selector).is_some()
}

/// Select the highest-priority matching window from `windows`.
pub fn select_best_window<'a>(
    windows: &'a [WindowInfo],
    selector: &WindowSelector,
) -> Option<&'a WindowInfo> {
    windows
        .iter()
        .filter_map(|w| score_window_candidate(w, selector).map(|score| (score, w)))
        .max_by_key(|(score, _)| *score)
        .map(|(_, w)| w)
}

/// Check if a candidate title/class matches a [`WindowSelector`] using the shared priority matcher.
pub fn matches_window_selector(selector: &WindowSelector, class: &str, title: &str) -> bool {
    let synthetic = WindowInfo {
        native_id: String::new(),
        class: class.to_string(),
        title: title.to_string(),
        process_name: None,
        process_path: None,
        width: 1,
        height: 1,
        visible: true,
    };
    score_window_candidate(&synthetic, selector).is_some()
}

// ═══════════════════════════════════════════════════════════════════════════════
// 2. Unified pixel post-processing (client crop + BGRA->RGBA + scratch buffer reuse)
// ═══════════════════════════════════════════════════════════════════════════════

/// Compute pure client-area [`CropRect`] inside a frame captured from outer window bounds
/// (for example Windows `DWMWA_EXTENDED_FRAME_BOUNDS` captured by WGC).
///
/// Returns `None` when the client rect already matches the full captured frame or is empty.
pub fn compute_client_crop(
    frame_origin: (i32, i32),
    frame_size: (u32, u32),
    client_origin: (i32, i32),
    client_size: (u32, u32),
) -> Option<CropRect> {
    let (fw, fh) = frame_size;
    let (cw, ch) = client_size;
    if fw == 0 || fh == 0 || cw == 0 || ch == 0 {
        return None;
    }
    let dx = (client_origin.0 - frame_origin.0).max(0) as u32;
    let dy = (client_origin.1 - frame_origin.1).max(0) as u32;
    if dx >= fw || dy >= fh {
        return None;
    }
    let width = cw.min(fw - dx);
    let height = ch.min(fh - dy);
    if width == 0 || height == 0 {
        return None;
    }
    if dx == 0 && dy == 0 && width == fw && height == fh {
        return None;
    }
    Some(CropRect {
        x: dx,
        y: dy,
        width,
        height,
    })
}

/// Resolve the exact client-area [`CropRect`] inside a Windows WGC captured frame,
/// reconciling `DWMWA_EXTENDED_FRAME_BOUNDS`, `GetWindowRect`, and `GetClientRect` +
/// `ClientToScreen` across windowed (with title bar), maximized (`IsZoomed`), borderless,
/// and mixed-DPI displays.
///
/// - When `captured_size == client_size`, returns `None` (no crop; prevents over-cropping
///   if the capture backend already returned client-only dimensions).
/// - Distinguishes genuine uniform mixed-DPI scaling (`sx ≈ sy`, both far from `1.0`) from
///   1:1 physical-pixel border discrepancies (such as Windows 10/11 maximized windows where
///   `GetWindowRect` overhangs by ~8px on all sides `(-8, -8, W+8, H+8)`, `DWMWA_EXTENDED_FRAME_BOUNDS`
///   is `(0, 0, W, H)`, and WGC may deliver `(W+16, H+16)`, `(W, H+8)` with the top 8px overhang
///   retained while left/right/bottom invisible borders are stripped, or `(W, H)`).
/// - In 1:1 physical-pixel space (`captured_size >= client_size`), always preserves exact
///   `client_size` dimensions and resolves horizontal & vertical crop origins per-axis,
///   anchoring the bottom border to eliminate the maximized 8px vertical shift.
pub fn resolve_windows_client_crop(
    captured_size: (u32, u32),
    dwm_bounds: Option<(i32, i32, i32, i32)>,
    window_rect: Option<(i32, i32, i32, i32)>,
    client_origin: (i32, i32),
    client_size: (u32, u32),
) -> Option<CropRect> {
    let (fw, fh) = captured_size;
    let (cw, ch) = client_size;
    if fw == 0 || fh == 0 || cw == 0 || ch == 0 {
        return None;
    }
    if fw == cw && fh == ch {
        return None;
    }

    let valid_outer = |r: Option<(i32, i32, i32, i32)>| -> Option<(i32, i32, i32, i32, u32, u32)> {
        let (l, t, right, b) = r?;
        if right > l && b > t {
            Some((l, t, right, b, (right - l) as u32, (b - t) as u32))
        } else {
            None
        }
    };

    let dwm = valid_outer(dwm_bounds);
    let win = valid_outer(window_rect);

    let chosen_outer = match (dwm, win) {
        (Some(d), Some(w)) => {
            let dwm_err = d.4.abs_diff(fw) + d.5.abs_diff(fh);
            let win_err = w.4.abs_diff(fw) + w.5.abs_diff(fh);
            if win_err + 2 < dwm_err {
                Some(w)
            } else {
                Some(d)
            }
        }
        (Some(d), None) => Some(d),
        (None, Some(w)) => Some(w),
        (None, None) => None,
    };

    // 1. Detect genuine uniform mixed-DPI virtualization (both axes scaled together away from 1.0,
    //    e.g. 1.25x / 1.5x / 2.0x). A small single-axis or border-only delta (e.g. 1048 vs 1040,
    //    or 1920x1040 vs 1936x1056 on a maximized window) is NOT mixed-DPI scaling and must stay
    //    in exact 1:1 physical pixels so `client_size` is never distorted.
    if let Some((outer_x, outer_y, _, _, outer_w, outer_h)) = chosen_outer {
        let sx = f64::from(fw) / f64::from(outer_w.max(1));
        let sy = f64::from(fh) / f64::from(outer_h.max(1));
        let is_uniform_dpi_scale = (0.4..=4.0).contains(&sx)
            && (0.4..=4.0).contains(&sy)
            && (sx - sy).abs() <= 0.08
            && (sx - 1.0).abs() > 0.08
            && (sy - 1.0).abs() > 0.08;
        if is_uniform_dpi_scale {
            let dx = (f64::from((client_origin.0 - outer_x).max(0)) * sx)
                .round()
                .max(0.0) as u32;
            let dy = (f64::from((client_origin.1 - outer_y).max(0)) * sy)
                .round()
                .max(0.0) as u32;
            let scaled_w = (f64::from(cw) * sx).round().max(1.0) as u32;
            let scaled_h = (f64::from(ch) * sy).round().max(1.0) as u32;
            if dx < fw && dy < fh {
                let width = scaled_w.min(fw - dx);
                let height = scaled_h.min(fh - dy);
                if width > 0 && height > 0 && !(dx == 0 && dy == 0 && width == fw && height == fh) {
                    return Some(CropRect {
                        x: dx,
                        y: dy,
                        width,
                        height,
                    });
                }
            }
        }
    }

    // 2. Exact 1:1 physical-pixel space (`captured_size >= client_size`):
    //    resolve horizontal and vertical crop offsets independently so maximized windows
    //    never under-crop the top 8px offscreen border or stretch `client_size`.
    if fw >= cw && fh >= ch {
        let max_dx = fw - cw;
        let max_dy = fh - ch;
        let client_bottom = client_origin.1.saturating_add(ch as i32);

        let fit_origin_x = |outer: (i32, i32, i32, i32, u32, u32)| -> Option<u32> {
            let (l, _, _, _, ow, _) = outer;
            if ow.abs_diff(fw) <= 2 && client_origin.0 >= l {
                let dx = (client_origin.0 - l) as u32;
                if dx <= max_dx {
                    return Some(dx);
                }
            }
            None
        };

        let dx = match (dwm, win) {
            (Some(d), Some(w)) => {
                let d_err = d.4.abs_diff(fw);
                let w_err = w.4.abs_diff(fw);
                if w_err < d_err {
                    fit_origin_x(w).or_else(|| fit_origin_x(d))
                } else {
                    fit_origin_x(d).or_else(|| fit_origin_x(w))
                }
            }
            (Some(d), None) => fit_origin_x(d),
            (None, Some(w)) => fit_origin_x(w),
            (None, None) => None,
        }
        .unwrap_or(max_dx / 2);

        let fit_origin_y = |outer: (i32, i32, i32, i32, u32, u32)| -> Option<u32> {
            let (_, t, _, _, _, oh) = outer;
            if oh.abs_diff(fh) <= 2 && client_origin.1 >= t {
                let dy = (client_origin.1 - t) as u32;
                if dy <= max_dy {
                    return Some(dy);
                }
            }
            None
        };

        let dy = match (dwm, win) {
            (Some(d), Some(w)) => {
                let d_err = d.5.abs_diff(fh);
                let w_err = w.5.abs_diff(fh);
                if w_err < d_err {
                    fit_origin_y(w).or_else(|| fit_origin_y(d))
                } else {
                    fit_origin_y(d).or_else(|| fit_origin_y(w))
                }
            }
            (Some(d), None) => fit_origin_y(d),
            (None, Some(w)) => fit_origin_y(w),
            (None, None) => None,
        }
        .unwrap_or_else(|| {
            // Hybrid maximized WGC frame (e.g. `1920x1048` where L/R/B invisible borders were
            // stripped while the top 8px offscreen border remained), unclipped DWM bounds, or
            // fallback when outer rects are unavailable: anchor the bottom border and strip the
            // remaining top non-client area (`fh - ch - bottom_border`).
            let bottom_border = if let Some((_, _, _, b, ow, _)) = dwm
                && ow.abs_diff(fw) <= 2
            {
                (b - client_bottom).max(0) as u32
            } else if let Some((_, _, _, b, ow, _)) = win
                && ow.abs_diff(fw) <= 2
            {
                (b - client_bottom).max(0) as u32
            } else {
                dx
            };
            max_dy.saturating_sub(bottom_border.min(max_dy))
        });

        if dx == 0 && dy == 0 && cw == fw && ch == fh {
            return None;
        }
        return Some(CropRect {
            x: dx,
            y: dy,
            width: cw,
            height: ch,
        });
    }

    chosen_outer.and_then(|(outer_x, outer_y, _, _, _, _)| {
        compute_client_crop((outer_x, outer_y), (fw, fh), client_origin, (cw, ch))
    })
}

/// Result of resolving macOS CoreGraphics client-area cropping and effective buffer-to-game scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacosClientCropResult {
    /// Pure client-area crop inside the raw `CGWindowListCreateImage` buffer (`None` if no crop is needed).
    pub client_crop: Option<CropRect>,
    /// Effective ratio between captured buffer pixels and game logical pixels (e.g. `2.0` on Retina with 1x Wine,
    /// `1.0` when game renders at native backing pixels).
    pub buffer_to_game_scale: f32,
}

/// Resolve pure client-area [`CropRect`] and effective `buffer_to_game_scale` for a macOS
/// `CGWindowListCreateImage` frame (`kCGWindowImageBoundsIgnoreFraming`).
///
/// On macOS in windowed mode (`ScreenMode == 0`), `CGWindowListCreateImage` captures the full outer
/// window frame including the top macOS title bar (typically 22–36 logical pt, e.g. 32pt on macOS 26/27
/// or 28pt on macOS 13–15, scaled by backing factor on Retina/HiDPI displays) with zero L/R/B framing
/// when `kCGWindowImageBoundsIgnoreFraming` is set.
///
/// - When `client_hint` is `None`, or `screen_mode != 0` (fullscreen / borderless), returns no crop.
/// - Handles 1× displays, integer Retina (`2.0×`), non-integer HiDPI (`1.25×` / `1.5×` / `1.75×`),
///   and Wine Retina native mode (where `FFXIV.cfg` `ScreenWidth`/`ScreenHeight` already match backing pixels).
/// - Strictly validates that the top height excess falls within a plausible macOS title bar range
///   (`16.0..=56.0` logical pt) and width matches `client_hint.width` (within rounding tolerance), so
///   borderless overrides or manually resized windows are never wrongly cropped.
pub fn resolve_macos_client_crop(
    captured_size: (u32, u32),
    logical_window_size: Option<(u32, u32)>,
    client_hint: Option<ClientSizeHint>,
) -> MacosClientCropResult {
    const MIN_TITLEBAR_LOGICAL_PT: f32 = 16.0;
    const MAX_TITLEBAR_LOGICAL_PT: f32 = 56.0;

    let (fw, fh) = captured_size;
    let backing_scale = match logical_window_size {
        Some((lw, _)) if lw > 0 && fw > 0 => {
            let ratio = fw as f32 / lw as f32;
            if ratio.is_finite() && ratio > 0.25 {
                ratio
            } else {
                1.0
            }
        }
        _ => 1.0,
    };

    if fw == 0 || fh == 0 {
        return MacosClientCropResult {
            client_crop: None,
            buffer_to_game_scale: backing_scale,
        };
    }

    let Some(hint) = client_hint.filter(|h| h.width > 0 && h.height > 0) else {
        return MacosClientCropResult {
            client_crop: None,
            buffer_to_game_scale: backing_scale,
        };
    };

    // Fullscreen (1) or borderless windowed (2): no OS title bar to crop.
    if hint.screen_mode != 0 {
        let native_match = fw.abs_diff(hint.width) <= 2 && fh.abs_diff(hint.height) <= 2;
        return MacosClientCropResult {
            client_crop: None,
            buffer_to_game_scale: if native_match { 1.0 } else { backing_scale },
        };
    }

    // Windowed mode (`ScreenMode == 0`):
    // Case A: game renders directly at buffer pixel resolution (1x display OR Wine Retina native mode).
    if fw.abs_diff(hint.width) <= 2 {
        if fh > hint.height {
            let top_bar_px = fh - hint.height;
            let top_bar_pt = top_bar_px as f32 / backing_scale;
            if (MIN_TITLEBAR_LOGICAL_PT..=MAX_TITLEBAR_LOGICAL_PT).contains(&top_bar_pt) {
                return MacosClientCropResult {
                    client_crop: Some(CropRect {
                        x: 0,
                        y: top_bar_px,
                        width: fw,
                        height: hint.height,
                    }),
                    buffer_to_game_scale: 1.0,
                };
            }
        } else if fh.abs_diff(hint.height) <= 2 {
            // Already pure client area (e.g. borderless override or macOS fullscreen space).
            return MacosClientCropResult {
                client_crop: None,
                buffer_to_game_scale: 1.0,
            };
        }
    }

    // Case B: backing buffer is scaled relative to `FFXIV.cfg` logical size (Retina 2x or fractional HiDPI).
    let scale_x = fw as f32 / hint.width as f32;
    let scale_matches_backing = match logical_window_size {
        Some((lw, _)) if lw > 0 => (scale_x - backing_scale).abs() <= 0.08,
        _ => (0.5..=4.0).contains(&scale_x),
    };
    if scale_x.is_finite() && (0.5..=4.0).contains(&scale_x) && scale_matches_backing {
        let expected_h_px = (hint.height as f32 * scale_x).round().max(1.0) as u32;
        if fh > expected_h_px {
            let top_bar_px = fh - expected_h_px;
            let top_bar_pt = top_bar_px as f32 / scale_x;
            if (MIN_TITLEBAR_LOGICAL_PT..=MAX_TITLEBAR_LOGICAL_PT).contains(&top_bar_pt) {
                return MacosClientCropResult {
                    client_crop: Some(CropRect {
                        x: 0,
                        y: top_bar_px,
                        width: fw,
                        height: expected_h_px,
                    }),
                    buffer_to_game_scale: scale_x,
                };
            }
        } else if fh.abs_diff(expected_h_px) <= 3 {
            return MacosClientCropResult {
                client_crop: None,
                buffer_to_game_scale: scale_x,
            };
        }
    }

    MacosClientCropResult {
        client_crop: None,
        buffer_to_game_scale: backing_scale,
    }
}

/// Shared pixel post-processor that crops pure client regions, converts `Bgra8` -> `Rgba8`,
/// and reuses an internal scratch buffer across frames.
#[derive(Debug, Default)]
pub struct FramePostProcessor {
    scratch_rgba: Vec<u8>,
}

impl FramePostProcessor {
    pub fn new() -> Self {
        Self {
            scratch_rgba: Vec::new(),
        }
    }

    /// Return current capacity of the reusable scratch buffer (useful for allocation tests).
    pub fn scratch_capacity(&self) -> usize {
        self.scratch_rgba.capacity()
    }

    /// Return raw pointer of the reusable scratch buffer (useful for buffer-reuse assertions).
    pub fn scratch_ptr(&self) -> *const u8 {
        self.scratch_rgba.as_ptr()
    }

    /// Resolve and validate the effective crop rectangle within `(raw.width, raw.height)`.
    fn resolve_crop(raw: &RawFrame) -> Result<CropRect, PlatformError> {
        if raw.width == 0 || raw.height == 0 {
            return Err(PlatformError::CaptureFailed("原始帧尺寸为空".to_string()));
        }
        let min_stride = raw
            .width
            .checked_mul(4)
            .ok_or_else(|| PlatformError::CaptureFailed("原始帧行跨度溢出".to_string()))?;
        if raw.stride < min_stride {
            return Err(PlatformError::CaptureFailed(format!(
                "原始帧行跨度无效: {} < {}",
                raw.stride, min_stride
            )));
        }
        let required = (raw.stride as usize)
            .checked_mul(raw.height as usize)
            .ok_or_else(|| PlatformError::CaptureFailed("原始帧字节大小溢出".to_string()))?;
        if raw.bytes.len() < required {
            return Err(PlatformError::CaptureFailed(format!(
                "原始帧缓冲不足: {} < {}",
                raw.bytes.len(),
                required
            )));
        }

        let crop = match raw.client_crop {
            Some(c) => {
                let x = c.x.min(raw.width);
                let y = c.y.min(raw.height);
                let width = c.width.min(raw.width.saturating_sub(x));
                let height = c.height.min(raw.height.saturating_sub(y));
                CropRect {
                    x,
                    y,
                    width,
                    height,
                }
            }
            None => CropRect {
                x: 0,
                y: 0,
                width: raw.width,
                height: raw.height,
            },
        };
        if crop.width == 0 || crop.height == 0 {
            return Err(PlatformError::CaptureFailed(
                "客户区裁切结果尺寸为空".to_string(),
            ));
        }
        Ok(crop)
    }

    /// Crop and convert `raw` into the internal reusable RGBA8 scratch buffer without reallocating
    /// once warmed up for a given frame size.
    pub fn process_into_scratch(
        &mut self,
        raw: &RawFrame,
    ) -> Result<(u32, u32, &[u8]), PlatformError> {
        let crop = Self::resolve_crop(raw)?;
        let out_row_bytes = (crop.width as usize)
            .checked_mul(4)
            .ok_or_else(|| PlatformError::CaptureFailed("输出行宽溢出".to_string()))?;
        let out_len = out_row_bytes
            .checked_mul(crop.height as usize)
            .ok_or_else(|| PlatformError::CaptureFailed("输出缓冲大小溢出".to_string()))?;

        if self.scratch_rgba.len() != out_len {
            self.scratch_rgba.resize(out_len, 0);
        }

        let stride = raw.stride as usize;
        let x_off = (crop.x as usize) * 4;

        for row in 0..(crop.height as usize) {
            let src_start = (crop.y as usize + row) * stride + x_off;
            let src_row = &raw.bytes[src_start..src_start + out_row_bytes];
            let dst_start = row * out_row_bytes;
            let dst_row = &mut self.scratch_rgba[dst_start..dst_start + out_row_bytes];

            match raw.format {
                PixelFormat::Rgba8 => {
                    dst_row.copy_from_slice(src_row);
                }
                PixelFormat::Bgra8 => {
                    let (src_px, _) = src_row.as_chunks::<4>();
                    let (dst_px, _) = dst_row.as_chunks_mut::<4>();
                    for (s, d) in src_px.iter().zip(dst_px.iter_mut()) {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                        d[3] = 255;
                    }
                }
            }
        }

        Ok((crop.width, crop.height, &self.scratch_rgba))
    }

    /// Convert a [`RawFrame`] into an owned [`RgbaImage`] with zero redundant full-frame allocations.
    ///
    /// - Tightly packed `Rgba8` without crop moves `raw.bytes` directly without touching pixels.
    /// - `Bgra8` (and cropped `Rgba8`/`Bgra8`) compacts and swizzles `raw.bytes` in-place before
    ///   moving it directly into [`RgbaImage::from_raw`], avoiding a scratch copy + `to_vec()`.
    pub fn process(&mut self, mut raw: RawFrame) -> Result<RgbaImage, PlatformError> {
        let crop = Self::resolve_crop(&raw)?;
        let out_row_bytes = (crop.width as usize)
            .checked_mul(4)
            .ok_or_else(|| PlatformError::CaptureFailed("输出行宽溢出".to_string()))?;
        let out_len = out_row_bytes
            .checked_mul(crop.height as usize)
            .ok_or_else(|| PlatformError::CaptureFailed("输出缓冲大小溢出".to_string()))?;
        let stride = raw.stride as usize;
        let x_off = (crop.x as usize) * 4;
        let tight_no_crop = crop.x == 0
            && crop.y == 0
            && crop.width == raw.width
            && crop.height == raw.height
            && stride == out_row_bytes;

        if tight_no_crop {
            if raw.format == PixelFormat::Bgra8 {
                let (pixels, _) = raw.bytes[..out_len].as_chunks_mut::<4>();
                for px in pixels {
                    px.swap(0, 2);
                    px[3] = 255;
                }
            }
            raw.bytes.truncate(out_len);
            return RgbaImage::from_raw(crop.width, crop.height, raw.bytes).ok_or_else(|| {
                PlatformError::CaptureFailed("RGBA 图像缓冲尺寸不匹配".to_string())
            });
        }

        // In-place compaction: for every `row >= 0`, destination offset `row * out_row_bytes`
        // is guaranteed `<= (crop.y + row) * stride + x_off` because `out_row_bytes <= stride`.
        for row in 0..(crop.height as usize) {
            let src_start = (crop.y as usize + row) * stride + x_off;
            let dst_start = row * out_row_bytes;
            if src_start != dst_start {
                raw.bytes
                    .copy_within(src_start..src_start + out_row_bytes, dst_start);
            }
            if raw.format == PixelFormat::Bgra8 {
                let (pixels, _) =
                    raw.bytes[dst_start..dst_start + out_row_bytes].as_chunks_mut::<4>();
                for px in pixels {
                    px.swap(0, 2);
                    px[3] = 255;
                }
            }
        }
        raw.bytes.truncate(out_len);
        RgbaImage::from_raw(crop.width, crop.height, raw.bytes)
            .ok_or_else(|| PlatformError::CaptureFailed("RGBA 图像缓冲尺寸不匹配".to_string()))
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// 3. Pluggable CapturePipeline (auto-open, priority fallback, self-heal)
// ═══════════════════════════════════════════════════════════════════════════════

const DEFAULT_GEOMETRY_CACHE_TTL: Duration = Duration::from_millis(100);
const DEFAULT_RECOVERY_PROBE_INTERVAL: Duration = Duration::from_secs(5);

/// Pluggable read-only window capture pipeline shared across all operating systems.
pub struct CapturePipeline<I: WindowInspector> {
    inspector: I,
    sources: Vec<Box<dyn FrameSource>>,
    unsupported_sources: Vec<bool>,
    pipeline_name: &'static str,
    preference: CaptureBackendPreference,
    active_source_idx: Option<usize>,
    bound_selector: Option<WindowSelector>,
    bound_window: Option<WindowInfo>,
    last_backend_id: Option<&'static str>,
    last_backend_name: Option<&'static str>,
    last_elapsed: Option<Duration>,
    last_buffer_to_game_scale: f32,
    stop_flag: Option<Arc<AtomicBool>>,
    client_size_hint: Option<ClientSizeHint>,
    last_target_geometry: Option<(String, TargetWindowGeometry, Instant)>,
    geometry_cache_ttl: Duration,
    degraded_info: Option<CaptureDegradedInfo>,
    degraded_since: Option<Instant>,
    last_recovery_probe: Option<Instant>,
    recovery_probe_interval: Duration,
    post_processor: FramePostProcessor,
}

impl<I: WindowInspector> CapturePipeline<I> {
    pub fn new(
        pipeline_name: &'static str,
        inspector: I,
        sources: Vec<Box<dyn FrameSource>>,
    ) -> Self {
        let source_count = sources.len();
        Self {
            inspector,
            sources,
            unsupported_sources: vec![false; source_count],
            pipeline_name,
            preference: CaptureBackendPreference::Auto,
            active_source_idx: None,
            bound_selector: None,
            bound_window: None,
            last_backend_id: None,
            last_backend_name: None,
            last_elapsed: None,
            last_buffer_to_game_scale: 1.0,
            stop_flag: None,
            client_size_hint: None,
            last_target_geometry: None,
            geometry_cache_ttl: DEFAULT_GEOMETRY_CACHE_TTL,
            degraded_info: None,
            degraded_since: None,
            last_recovery_probe: None,
            recovery_probe_interval: DEFAULT_RECOVERY_PROBE_INTERVAL,
            post_processor: FramePostProcessor::new(),
        }
    }

    pub fn with_preference(mut self, preference: CaptureBackendPreference) -> Self {
        self.preference = preference;
        self
    }

    /// Configure the TTL for caching `query_window()` geometry between `capture_frame()`
    /// and a same-frame `target_geometry()` call (default `100ms`).
    pub fn with_geometry_cache_ttl(mut self, ttl: Duration) -> Self {
        self.geometry_cache_ttl = ttl;
        self
    }

    /// Configure how frequently `Auto` mode probes higher-priority capture backends to recover
    /// after a temporary fallback (default `5s`).
    pub fn with_recovery_probe_interval(mut self, interval: Duration) -> Self {
        self.recovery_probe_interval = interval;
        self
    }

    /// Return degradation details when `Auto` mode is temporarily running on a lower-priority backend.
    pub fn degraded_info(&self) -> Option<&CaptureDegradedInfo> {
        self.degraded_info.as_ref()
    }

    /// Install an optional cooperative cancellation flag propagated to every [`FrameSource`].
    pub fn set_stop_flag(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.stop_flag = stop.clone();
        for src in &mut self.sources {
            src.set_stop_flag(stop.clone());
        }
    }

    /// Propagate an optional expected client-area hint to every [`FrameSource`].
    pub fn set_client_size_hint(&mut self, hint: Option<ClientSizeHint>) {
        self.client_size_hint = hint;
        for src in &mut self.sources {
            src.set_client_size_hint(hint);
        }
    }

    /// Return the most recently observed target window geometry cached during `capture_frame()`.
    pub fn last_target_geometry(&self) -> Option<TargetWindowGeometry> {
        let bound = self.bound_window.as_ref()?;
        let (cached_id, geom, _) = self.last_target_geometry.as_ref()?;
        (cached_id == &bound.native_id).then_some(*geom)
    }

    /// Explicitly clear any cached target geometry so the next `target_geometry()` queries live OS state.
    pub fn invalidate_geometry_cache(&mut self) {
        self.last_target_geometry = None;
    }

    fn is_stopped(&self) -> bool {
        self.stop_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    pub fn preference(&self) -> CaptureBackendPreference {
        self.preference
    }

    pub fn set_preference(&mut self, preference: CaptureBackendPreference) {
        if self.preference == preference {
            return;
        }
        self.close_active_source();
        self.last_backend_id = None;
        self.last_backend_name = None;
        self.clear_degraded_state();
        self.preference = preference;
    }

    pub fn inspector(&self) -> &I {
        &self.inspector
    }

    pub fn active_backend_id(&self) -> Option<&'static str> {
        self.last_backend_id
            .or_else(|| self.active_source_idx.map(|i| self.sources[i].backend_id()))
    }

    pub fn active_backend_display_name(&self) -> Option<&'static str> {
        self.last_backend_name.or_else(|| {
            self.active_source_idx
                .map(|i| self.sources[i].display_name())
        })
    }

    pub fn last_elapsed(&self) -> Option<Duration> {
        self.last_elapsed
    }

    pub fn last_buffer_to_game_scale(&self) -> f32 {
        self.last_buffer_to_game_scale
    }

    fn close_active_source(&mut self) {
        if let Some(idx) = self.active_source_idx.take()
            && let Some(src) = self.sources.get_mut(idx)
        {
            src.close();
        }
    }

    fn resolve_locked_source_idx(&self) -> Result<Option<usize>, PlatformError> {
        let Some(target_id) = self.preference.backend_id() else {
            return Ok(None);
        };
        self.sources
            .iter()
            .position(|src| src.backend_id() == target_id)
            .map(Some)
            .ok_or_else(|| {
                PlatformError::Unsupported(format!(
                    "当前平台未启用所选抓帧方案 {}（请切换为自动或其他可用方案）",
                    self.preference.display_label()
                ))
            })
    }

    fn open_preferred_source(&mut self, native_id: &str) -> Result<usize, PlatformError> {
        if let Some(locked_idx) = self.resolve_locked_source_idx()? {
            match self.sources[locked_idx].open(native_id) {
                Ok(()) => {
                    self.active_source_idx = Some(locked_idx);
                    self.last_backend_id = Some(self.sources[locked_idx].backend_id());
                    self.last_backend_name = Some(self.sources[locked_idx].display_name());
                    return Ok(locked_idx);
                }
                Err(err @ PlatformError::PermissionDenied(_)) => {
                    self.sources[locked_idx].close();
                    return Err(err);
                }
                Err(err) => {
                    self.sources[locked_idx].close();
                    return Err(PlatformError::CaptureFailed(format!(
                        "所选抓帧方案 {} 初始化失败: {err}（可在设置中切换其他方案或改回自动）",
                        self.preference.display_label()
                    )));
                }
            }
        }
        self.open_first_available_from(0, native_id)
    }

    fn clear_degraded_state(&mut self) {
        self.degraded_info = None;
        self.degraded_since = None;
        self.last_recovery_probe = None;
    }

    fn primary_supported_source_idx(&self) -> Option<usize> {
        self.unsupported_sources
            .iter()
            .position(|&unsupported| !unsupported)
    }

    fn record_degradation_if_needed(&mut self, active_idx: usize, reason: Option<String>) {
        let Some(primary_idx) = self.primary_supported_source_idx() else {
            self.clear_degraded_state();
            return;
        };
        if active_idx <= primary_idx {
            self.clear_degraded_state();
            return;
        }
        let now = Instant::now();
        let primary_id = self.sources[primary_idx].backend_id();
        let primary_name = self.sources[primary_idx].display_name();
        let active_name = self.sources[active_idx].display_name();
        let resolved_reason = reason
            .or_else(|| self.degraded_info.as_ref().map(|d| d.reason.clone()))
            .unwrap_or_else(|| "高优先级抓帧后端暂不可用".to_string());
        if self.degraded_since.is_none() {
            self.degraded_since = Some(now);
            tracing::warn!(
                primary_backend = primary_id,
                fallback_backend = self.sources[active_idx].backend_id(),
                reason = %resolved_reason,
                probe_interval_secs = self.recovery_probe_interval.as_secs_f32(),
                "capture pipeline temporarily degraded from {primary_name} to {active_name}; periodic recovery enabled"
            );
        }
        self.last_recovery_probe = Some(now);
        self.degraded_info = Some(CaptureDegradedInfo {
            primary_backend_id: primary_id,
            primary_backend_name: primary_name,
            reason: resolved_reason,
        });
    }

    fn open_first_available_from(
        &mut self,
        start_idx: usize,
        native_id: &str,
    ) -> Result<usize, PlatformError> {
        if self.sources.is_empty() {
            return Err(PlatformError::Unsupported(
                "未配置可用的抓帧后端".to_string(),
            ));
        }
        let mut last_err: Option<PlatformError> = None;
        let mut first_transient_err: Option<String> = None;
        for idx in start_idx..self.sources.len() {
            if self.unsupported_sources.get(idx).copied().unwrap_or(false) {
                continue;
            }
            match self.sources[idx].open(native_id) {
                Ok(()) => {
                    self.active_source_idx = Some(idx);
                    self.last_backend_id = Some(self.sources[idx].backend_id());
                    self.last_backend_name = Some(self.sources[idx].display_name());
                    self.record_degradation_if_needed(idx, first_transient_err);
                    return Ok(idx);
                }
                Err(err @ PlatformError::PermissionDenied(_)) => {
                    self.sources[idx].close();
                    return Err(err);
                }
                Err(err @ PlatformError::Unsupported(_)) => {
                    self.sources[idx].close();
                    if let Some(slot) = self.unsupported_sources.get_mut(idx) {
                        *slot = true;
                    }
                    last_err = Some(err);
                }
                Err(err) => {
                    self.sources[idx].close();
                    if first_transient_err.is_none() {
                        first_transient_err = Some(err.to_string());
                    }
                    last_err = Some(err);
                }
            }
        }
        Err(last_err
            .unwrap_or_else(|| PlatformError::CaptureFailed("所有抓帧后端均打开失败".to_string())))
    }

    fn try_recover_higher_priority_source(
        &mut self,
        active_idx: usize,
        native_id: &str,
    ) -> Result<Option<(RawFrame, &'static str, &'static str)>, PlatformError> {
        let Some(primary_idx) = self.primary_supported_source_idx() else {
            self.clear_degraded_state();
            return Ok(None);
        };
        if active_idx <= primary_idx {
            self.clear_degraded_state();
            return Ok(None);
        }
        if let Some(last_probe) = self.last_recovery_probe
            && last_probe.elapsed() < self.recovery_probe_interval
        {
            return Ok(None);
        }
        self.last_recovery_probe = Some(Instant::now());

        let mut latest_reason: Option<String> = None;
        for idx in primary_idx..active_idx {
            if self.unsupported_sources.get(idx).copied().unwrap_or(false) {
                continue;
            }
            match self.sources[idx].open(native_id) {
                Ok(()) => match self.sources[idx].grab() {
                    Ok(raw) => {
                        let old_id = self.sources[active_idx].backend_id();
                        self.sources[active_idx].close();
                        self.active_source_idx = Some(idx);
                        let id = self.sources[idx].backend_id();
                        let name = self.sources[idx].display_name();
                        self.record_degradation_if_needed(idx, latest_reason);
                        tracing::info!(
                            recovered_backend = id,
                            previous_backend = old_id,
                            "capture pipeline recovered higher-priority backend {name}"
                        );
                        return Ok(Some((raw, id, name)));
                    }
                    Err(err @ PlatformError::PermissionDenied(_)) => {
                        self.sources[idx].close();
                        return Err(err);
                    }
                    Err(err @ PlatformError::Unsupported(_)) => {
                        self.sources[idx].close();
                        if let Some(slot) = self.unsupported_sources.get_mut(idx) {
                            *slot = true;
                        }
                        latest_reason = Some(err.to_string());
                    }
                    Err(err) => {
                        self.sources[idx].close();
                        latest_reason = Some(err.to_string());
                    }
                },
                Err(err @ PlatformError::PermissionDenied(_)) => {
                    self.sources[idx].close();
                    return Err(err);
                }
                Err(err @ PlatformError::Unsupported(_)) => {
                    self.sources[idx].close();
                    if let Some(slot) = self.unsupported_sources.get_mut(idx) {
                        *slot = true;
                    }
                    latest_reason = Some(err.to_string());
                }
                Err(err) => {
                    self.sources[idx].close();
                    latest_reason = Some(err.to_string());
                }
            }
        }
        // Re-evaluate degradation status (a permanently unsupported higher backend may have
        // promoted `active_idx` to become the effective primary).
        self.record_degradation_if_needed(active_idx, latest_reason);
        Ok(None)
    }

    fn grab_with_fallback(
        &mut self,
        native_id: &str,
    ) -> Result<(RawFrame, &'static str, &'static str), PlatformError> {
        if self.sources.is_empty() {
            return Err(PlatformError::Unsupported(
                "未配置可用的抓帧后端".to_string(),
            ));
        }

        // Locked preference mode: strictly use only the chosen backend with clear diagnostics.
        if let Some(locked_idx) = self.resolve_locked_source_idx()? {
            self.clear_degraded_state();
            if self.active_source_idx != Some(locked_idx) {
                self.close_active_source();
                self.open_preferred_source(native_id)?;
            }
            return match self.sources[locked_idx].grab() {
                Ok(raw) => {
                    let id = self.sources[locked_idx].backend_id();
                    let name = self.sources[locked_idx].display_name();
                    Ok((raw, id, name))
                }
                Err(err @ PlatformError::PermissionDenied(_)) => Err(err),
                Err(err) => {
                    self.sources[locked_idx].close();
                    self.active_source_idx = None;
                    Err(PlatformError::CaptureFailed(format!(
                        "所选抓帧方案 {} 抓帧失败: {err}（可在设置中切换其他方案或改回自动）",
                        self.preference.display_label()
                    )))
                }
            };
        }

        let start_idx = match self.active_source_idx {
            Some(idx) => {
                if let Some(recovered) = self.try_recover_higher_priority_source(idx, native_id)? {
                    return Ok(recovered);
                }
                idx
            }
            None => self.open_first_available_from(0, native_id)?,
        };

        // Try current active source first.
        match self.sources[start_idx].grab() {
            Ok(raw) => {
                let id = self.sources[start_idx].backend_id();
                let name = self.sources[start_idx].display_name();
                Ok((raw, id, name))
            }
            Err(err @ PlatformError::PermissionDenied(_)) => Err(err),
            Err(first_err) => {
                if matches!(first_err, PlatformError::Unsupported(_))
                    && let Some(slot) = self.unsupported_sources.get_mut(start_idx)
                {
                    *slot = true;
                }
                let degrade_reason = first_err.to_string();
                self.sources[start_idx].close();
                self.active_source_idx = None;
                let mut last_err = first_err;

                // Automatically fall back to lower-priority sources first, then retry any
                // higher-priority supported sources if a fallback backend itself failed.
                let candidates = ((start_idx + 1)..self.sources.len()).chain(0..start_idx);
                for idx in candidates {
                    if self.unsupported_sources.get(idx).copied().unwrap_or(false) {
                        continue;
                    }
                    match self.sources[idx].open(native_id) {
                        Ok(()) => match self.sources[idx].grab() {
                            Ok(raw) => {
                                self.active_source_idx = Some(idx);
                                let id = self.sources[idx].backend_id();
                                let name = self.sources[idx].display_name();
                                self.record_degradation_if_needed(idx, Some(degrade_reason));
                                return Ok((raw, id, name));
                            }
                            Err(err @ PlatformError::PermissionDenied(_)) => {
                                self.sources[idx].close();
                                return Err(err);
                            }
                            Err(err @ PlatformError::Unsupported(_)) => {
                                self.sources[idx].close();
                                if let Some(slot) = self.unsupported_sources.get_mut(idx) {
                                    *slot = true;
                                }
                                last_err = err;
                            }
                            Err(err) => {
                                self.sources[idx].close();
                                last_err = err;
                            }
                        },
                        Err(err @ PlatformError::PermissionDenied(_)) => {
                            self.sources[idx].close();
                            return Err(err);
                        }
                        Err(err @ PlatformError::Unsupported(_)) => {
                            self.sources[idx].close();
                            if let Some(slot) = self.unsupported_sources.get_mut(idx) {
                                *slot = true;
                            }
                            last_err = err;
                        }
                        Err(err) => {
                            self.sources[idx].close();
                            last_err = err;
                        }
                    }
                }
                Err(last_err)
            }
        }
    }
    fn ensure_bound_window_valid(&mut self) -> Result<WindowInfo, PlatformError> {
        let bound = self
            .bound_window
            .clone()
            .ok_or_else(|| PlatformError::WindowNotFound("尚未连接目标窗口".to_string()))?;

        let Some(selector) = self.bound_selector.clone() else {
            return Ok(bound);
        };

        match self.inspector.query_window(&bound.native_id) {
            Ok(snap) if snapshot_matches_selector(&snap, &selector) => {
                self.last_target_geometry =
                    Some((bound.native_id.clone(), snap.client_rect, Instant::now()));
                Ok(bound)
            }
            Ok(_) | Err(PlatformError::WindowNotFound(_)) => {
                self.close_active_source();
                self.bound_window = None;
                self.last_target_geometry = None;
                self.connect(&selector)
            }
            Err(err) => {
                self.last_target_geometry = None;
                Err(err)
            }
        }
    }
}

impl<I: WindowInspector> WindowCapturer for CapturePipeline<I> {
    fn backend_name(&self) -> &'static str {
        self.active_backend_id()
            .or_else(|| self.preference.backend_id())
            .unwrap_or(self.pipeline_name)
    }

    fn list_candidate_windows(&self) -> Result<Vec<WindowInfo>, PlatformError> {
        self.inspector.list_windows()
    }

    fn connect(&mut self, selector: &WindowSelector) -> Result<WindowInfo, PlatformError> {
        let windows = self.inspector.list_windows()?;
        let matched = select_best_window(&windows, selector)
            .cloned()
            .ok_or_else(|| PlatformError::WindowNotFound(selector.display_label()))?;

        self.close_active_source();
        self.bound_window = None;
        self.last_target_geometry = None;
        self.open_preferred_source(&matched.native_id)?;
        self.bound_selector = Some(selector.clone());
        self.bound_window = Some(matched.clone());
        Ok(matched)
    }

    fn capture_frame(&mut self) -> Result<CapturedFrame, PlatformError> {
        if self.is_stopped() {
            return Err(PlatformError::CaptureFailed("抓帧已取消".to_string()));
        }
        let bound = self.ensure_bound_window_valid()?;
        let start = Instant::now();

        let (raw, backend_id, display_name) = match self.grab_with_fallback(&bound.native_id) {
            Ok(res) => res,
            Err(err @ PlatformError::PermissionDenied(_)) => {
                self.last_target_geometry = None;
                return Err(err);
            }
            Err(first_err) => {
                self.last_target_geometry = None;
                if self.is_stopped() {
                    return Err(first_err);
                }
                // Self-heal once if the window handle/address changed.
                if let Some(selector) = self.bound_selector.clone()
                    && self.connect(&selector).is_ok()
                    && let Some(rebound) = self.bound_window.clone()
                    && let Ok(res) = self.grab_with_fallback(&rebound.native_id)
                {
                    res
                } else {
                    return Err(first_err);
                }
            }
        };

        let raw_frame_size = (raw.width, raw.height);
        let client_crop = raw.client_crop;
        let scale = if raw.buffer_to_game_scale.is_finite() && raw.buffer_to_game_scale > 0.0 {
            raw.buffer_to_game_scale
        } else {
            1.0
        };
        let image = self.post_processor.process(raw)?;
        let elapsed = start.elapsed();

        self.last_backend_id = Some(backend_id);
        self.last_backend_name = Some(display_name);
        self.last_elapsed = Some(elapsed);
        self.last_buffer_to_game_scale = scale;

        Ok(CapturedFrame {
            image,
            backend: backend_id,
            backend_name: Cow::Borrowed(display_name),
            elapsed,
            buffer_to_game_scale: scale,
            raw_frame_size,
            client_crop,
            degraded: self.degraded_info.clone(),
        })
    }

    fn target_geometry(&self) -> Result<Option<TargetWindowGeometry>, PlatformError> {
        let Some(bound) = &self.bound_window else {
            return Ok(None);
        };
        if !self.geometry_cache_ttl.is_zero()
            && let Some((ref cached_id, geom, cached_at)) = self.last_target_geometry
            && cached_id == &bound.native_id
            && cached_at.elapsed() < self.geometry_cache_ttl
        {
            return Ok(Some(geom));
        }
        match self.inspector.query_window(&bound.native_id) {
            Ok(snap) => {
                if let Some(selector) = &self.bound_selector
                    && !snapshot_matches_selector(&snap, selector)
                {
                    return Ok(None);
                }
                Ok(Some(snap.client_rect))
            }
            Err(PlatformError::WindowNotFound(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn disconnect(&mut self) {
        self.close_active_source();
        self.bound_window = None;
        self.bound_selector = None;
        self.last_target_geometry = None;
        self.clear_degraded_state();
    }

    fn set_capture_preference(&mut self, preference: CaptureBackendPreference) {
        CapturePipeline::set_preference(self, preference);
    }

    fn capture_preference(&self) -> CaptureBackendPreference {
        self.preference
    }

    fn set_stop_flag(&mut self, stop: Option<Arc<AtomicBool>>) {
        CapturePipeline::set_stop_flag(self, stop);
    }

    fn set_client_size_hint(&mut self, hint: Option<ClientSizeHint>) {
        CapturePipeline::set_client_size_hint(self, hint);
    }

    fn last_target_geometry(&self) -> Option<TargetWindowGeometry> {
        CapturePipeline::last_target_geometry(self)
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// 4. Unified OverlayCoordinator (renderer + dirty check + focus/minimize hide)
// ═══════════════════════════════════════════════════════════════════════════════

/// Optional platform event watcher to wake the overlay coordinator immediately on geometry changes
/// (for example Hyprland `socket2`).
pub trait OverlayEventWatcher: Send {
    fn poll_geometry_changed(&mut self) -> Result<bool, PlatformError>;
}

/// Snapshot of user/application inputs fed into [`OverlayCoordinatorCore::step`].
#[derive(Debug, Clone)]
pub struct OverlayCoordinatorInput {
    pub enabled: bool,
    pub target_selector: WindowSelector,
    pub scene: OverlayScene,
    pub scene_generation: u64,
    pub opacity: f32,
    pub layer_mask: LayerMask,
    pub frame_size_hint: Option<(u32, u32)>,
    pub target_foreground_hint: Option<bool>,
    pub font_bytes: Option<Arc<[u8]>>,
    pub font_set: Option<OverlayFontSet>,
    pub font_generation: u64,
}

impl Default for OverlayCoordinatorInput {
    fn default() -> Self {
        Self {
            enabled: false,
            target_selector: WindowSelector::default(),
            scene: OverlayScene::new(),
            scene_generation: 0,
            opacity: 0.88,
            layer_mask: LayerMask::all(),
            frame_size_hint: None,
            target_foreground_hint: None,
            font_bytes: None,
            font_set: None,
            font_generation: 0,
        }
    }
}

/// Synchronous, headlessly testable core state machine for the cross-platform overlay coordinator.
///
/// Owns `OverlayRenderer`, dirty tracking, focus/minimize hiding (`!is_foreground || is_minimized`),
/// and viewport computation, and delegates only `set_rect` / `set_visible` / `present` to `OverlaySurface`.
pub struct OverlayCoordinatorCore {
    renderer: OverlayRenderer,
    frame_buf: RenderedFrame,
    applied_font_gen: u64,
    bound_selector: Option<WindowSelector>,
    bound_native_id: Option<String>,
    last_discovery_attempt: Option<Instant>,
    last_rendered_key: Option<(u64, RenderViewportKey, (u32, u32))>,
    surface_visible: bool,
    frame_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RenderViewportKey {
    win_x: i32,
    win_y: i32,
    win_w: u32,
    win_h: u32,
    mon_x: i32,
    mon_y: i32,
    mon_w: u32,
    mon_h: u32,
    scale_bits: u32,
    frame_w: u32,
    frame_h: u32,
}

impl RenderViewportKey {
    fn from_viewport(vp: &OverlayViewport, rect: TargetWindowGeometry) -> Self {
        Self {
            win_x: rect.x,
            win_y: rect.y,
            win_w: rect.width,
            win_h: rect.height,
            mon_x: vp.mon_x.round() as i32,
            mon_y: vp.mon_y.round() as i32,
            mon_w: vp.mon_w.round() as u32,
            mon_h: vp.mon_h.round() as u32,
            scale_bits: (vp.mon_scale as f32).to_bits(),
            frame_w: vp.frame_w,
            frame_h: vp.frame_h,
        }
    }
}

impl OverlayCoordinatorCore {
    pub fn new(renderer: OverlayRenderer) -> Self {
        Self {
            renderer,
            frame_buf: RenderedFrame {
                width: 0,
                height: 0,
                rgba_premul: Vec::new(),
                is_fully_transparent: true,
            },
            applied_font_gen: 0,
            bound_selector: None,
            bound_native_id: None,
            last_discovery_attempt: None,
            last_rendered_key: None,
            surface_visible: false,
            frame_count: 0,
        }
    }

    pub fn reset_render_cache(&mut self) {
        self.last_rendered_key = None;
        self.last_discovery_attempt = None;
        self.surface_visible = false;
        self.renderer.reset_cache();
        self.frame_buf = RenderedFrame {
            width: 0,
            height: 0,
            rgba_premul: Vec::new(),
            is_fully_transparent: true,
        };
    }

    fn resolve_snapshot(
        &mut self,
        inspector: &dyn WindowInspector,
        selector: &WindowSelector,
        discovery_backoff: Duration,
    ) -> Result<Option<WindowSnapshot>, PlatformError> {
        if self.bound_selector.as_ref() != Some(selector) {
            self.bound_selector = Some(selector.clone());
            self.bound_native_id = None;
            self.last_discovery_attempt = None;
            self.last_rendered_key = None;
        }

        // Fast path: query the bound window directly without re-enumerating all OS windows,
        // and re-validate that it still satisfies `selector` to prevent permanent sticky binding.
        if let Some(ref native_id) = self.bound_native_id {
            match inspector.query_window(native_id) {
                Ok(snap) if snapshot_matches_selector(&snap, selector) => return Ok(Some(snap)),
                Ok(_) | Err(PlatformError::WindowNotFound(_)) => {
                    self.bound_native_id = None;
                    self.last_rendered_key = None;
                    self.last_discovery_attempt = None;
                }
                Err(err) => return Err(err),
            }
        }

        if let Some(last) = self.last_discovery_attempt
            && last.elapsed() < discovery_backoff
        {
            return Ok(None);
        }
        self.last_discovery_attempt = Some(Instant::now());

        let windows = inspector.list_windows()?;
        let Some(matched) = select_best_window(&windows, selector) else {
            return Ok(None);
        };
        let native_id = matched.native_id.clone();
        match inspector.query_window(&native_id) {
            Ok(snap) if snapshot_matches_selector(&snap, selector) => {
                self.bound_native_id = Some(native_id);
                Ok(Some(snap))
            }
            Ok(_) | Err(PlatformError::WindowNotFound(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn build_viewport_and_canvas(
        snapshot: &WindowSnapshot,
        frame_size_hint: Option<(u32, u32)>,
        surface: &mut dyn OverlaySurface,
    ) -> Result<(OverlayViewport, (u32, u32)), PlatformError> {
        let rect = snapshot.client_rect;
        let dpi_scale = if snapshot.dpi_scale.is_finite() && snapshot.dpi_scale > 0.0 {
            snapshot.dpi_scale
        } else if rect.dpi_scale.is_finite() && rect.dpi_scale > 0.0 {
            rect.dpi_scale
        } else {
            1.0
        };
        let (fw_hint, fh_hint) = frame_size_hint.unwrap_or((0, 0));

        if surface.is_output_bound()
            && let Some(ref mon) = snapshot.monitor
        {
            let base = OverlayViewport::from_target_and_frame(
                rect.x,
                rect.y,
                rect.width,
                rect.height,
                mon.scale as f32,
                fw_hint,
                fh_hint,
            );
            let vp = base.with_monitor_bounds(
                f64::from(mon.x),
                f64::from(mon.y),
                mon.logical_width,
                mon.logical_height,
                mon.scale,
                true,
            );
            let fallback_size = vp.logical_canvas_size();
            surface.set_output(Some(&mon.name), fallback_size)?;
            let canvas_size = surface.status().canvas_size.unwrap_or(fallback_size);
            return Ok((vp, canvas_size));
        }

        if surface.uses_physical_pixels() {
            // Surface coordinates and pixel buffer are physical pixels (e.g. Win32 Per-Monitor V2).
            // Preserve exact unrounded `f64` logical dimensions (`rect / dpi_scale`) so
            // `CoordSpace::WindowFramePixel` maps 1:1 onto exact physical pixels `(rect.width, rect.height)`
            // with zero vertical/horizontal aspect-ratio rounding drift at 125%/150%/175% DPI.
            let dpi = f64::from(dpi_scale);
            let logical_w = (f64::from(rect.width.max(1)) / dpi).max(1.0);
            let logical_h = (f64::from(rect.height.max(1)) / dpi).max(1.0);
            let frame_hint = (fw_hint > 0 && fh_hint > 0).then_some((fw_hint, fh_hint));
            let resolved_frame = match frame_hint {
                Some((fw, fh))
                    if fw.abs_diff(rect.width) <= 64 && fh.abs_diff(rect.height) <= 64 =>
                {
                    (fw, fh)
                }
                _ => (rect.width.max(1), rect.height.max(1)),
            };
            let vp = OverlayViewport::new(
                (f64::from(rect.x), f64::from(rect.y), logical_w, logical_h),
                (f64::from(rect.x), f64::from(rect.y), logical_w, logical_h),
                dpi,
                resolved_frame,
                rect.width > 0 && rect.height > 0,
            );
            let canvas_size = (rect.width.max(1), rect.height.max(1));
            return Ok((vp, canvas_size));
        }

        let vp = OverlayViewport::from_target_and_frame(
            rect.x,
            rect.y,
            rect.width,
            rect.height,
            dpi_scale,
            fw_hint,
            fh_hint,
        );
        let canvas_size = surface
            .status()
            .canvas_size
            .unwrap_or_else(|| vp.logical_canvas_size());
        Ok((vp, canvas_size))
    }

    /// Execute one coordination tick and return the updated [`OverlayHostStatus`].
    pub fn step(
        &mut self,
        inspector: &dyn WindowInspector,
        surface: &mut dyn OverlaySurface,
        input: &OverlayCoordinatorInput,
        discovery_backoff: Duration,
    ) -> OverlayHostStatus {
        let view = CoordinatorStepView {
            enabled: input.enabled,
            target_selector: &input.target_selector,
            scene: &input.scene,
            scene_generation: input.scene_generation,
            opacity: input.opacity,
            layer_mask: input.layer_mask,
            frame_size_hint: input.frame_size_hint,
            target_foreground_hint: input.target_foreground_hint,
            font_bytes: input.font_bytes.as_deref(),
            font_set: input.font_set.as_ref(),
            font_generation: input.font_generation,
        };
        self.step_view(inspector, surface, view, discovery_backoff)
    }

    fn step_view(
        &mut self,
        inspector: &dyn WindowInspector,
        surface: &mut dyn OverlaySurface,
        input: CoordinatorStepView<'_>,
        discovery_backoff: Duration,
    ) -> OverlayHostStatus {
        let backend = surface.backend_name();
        let target_label = input.target_selector.display_label();

        if input.font_generation != self.applied_font_gen {
            if let Some(font_set) = input.font_set {
                self.renderer.set_font_set(font_set);
            } else if let Some(bytes) = input.font_bytes {
                self.renderer.set_font_bytes(bytes);
            }
            self.applied_font_gen = input.font_generation;
            self.last_rendered_key = None;
        }

        if !input.enabled {
            if self.surface_visible {
                let _ = surface.set_visible(false);
                self.surface_visible = false;
            }
            self.last_rendered_key = None;
            let st = surface.status();
            return OverlayHostStatus {
                enabled: false,
                backend,
                connected: st.connected,
                surface_active: false,
                target_window_class: target_label,
                target_found: false,
                target_visible: false,
                bound_output: st.bound_output,
                viewport: None,
                last_error: st.last_error,
                frame_count: self.frame_count,
            };
        }

        if let Err(err) = surface.poll_events() {
            let st = surface.status();
            return OverlayHostStatus {
                enabled: true,
                backend,
                connected: st.connected,
                surface_active: st.surface_active,
                target_window_class: target_label,
                target_found: false,
                target_visible: false,
                bound_output: st.bound_output,
                viewport: None,
                last_error: Some(err.to_string()),
                frame_count: self.frame_count,
            };
        }

        let snapshot =
            match self.resolve_snapshot(inspector, input.target_selector, discovery_backoff) {
                Ok(snap) => snap,
                Err(err) => {
                    if self.surface_visible {
                        let _ = surface.set_visible(false);
                        self.surface_visible = false;
                        self.last_rendered_key = None;
                    }
                    let st = surface.status();
                    return OverlayHostStatus {
                        enabled: true,
                        backend,
                        connected: st.connected,
                        surface_active: st.surface_active,
                        target_window_class: target_label,
                        target_found: false,
                        target_visible: false,
                        bound_output: st.bound_output,
                        viewport: None,
                        last_error: Some(err.to_string()),
                        frame_count: self.frame_count,
                    };
                }
            };

        let Some(snap) = snapshot else {
            if self.surface_visible {
                let _ = surface.set_visible(false);
                self.surface_visible = false;
                self.last_rendered_key = None;
                self.frame_count = self.frame_count.saturating_add(1);
            }
            let st = surface.status();
            return OverlayHostStatus {
                enabled: true,
                backend,
                connected: st.connected,
                surface_active: st.surface_active && self.surface_visible,
                target_window_class: target_label,
                target_found: false,
                target_visible: false,
                bound_output: st.bound_output,
                viewport: None,
                last_error: st.last_error,
                frame_count: self.frame_count,
            };
        };

        let app_fg_ok = input.target_foreground_hint.unwrap_or(true);
        let should_show = snap.client_rect.visible
            && snap.is_foreground
            && !snap.is_minimized
            && app_fg_ok
            && snap.client_rect.width > 0
            && snap.client_rect.height > 0;

        if !should_show {
            if self.surface_visible {
                let _ = surface.set_visible(false);
                self.surface_visible = false;
                self.last_rendered_key = None;
                self.frame_count = self.frame_count.saturating_add(1);
            }
            let st = surface.status();
            return OverlayHostStatus {
                enabled: true,
                backend,
                connected: st.connected,
                surface_active: st.surface_active && self.surface_visible,
                target_window_class: target_label,
                target_found: true,
                target_visible: false,
                bound_output: st.bound_output,
                viewport: None,
                last_error: st.last_error,
                frame_count: self.frame_count,
            };
        }

        let (vp, canvas_size) =
            match Self::build_viewport_and_canvas(&snap, input.frame_size_hint, surface) {
                Ok(pair) => pair,
                Err(err) => {
                    let st = surface.status();
                    return OverlayHostStatus {
                        enabled: true,
                        backend,
                        connected: st.connected,
                        surface_active: st.surface_active,
                        target_window_class: target_label,
                        target_found: true,
                        target_visible: false,
                        bound_output: st.bound_output,
                        viewport: None,
                        last_error: Some(err.to_string()),
                        frame_count: self.frame_count,
                    };
                }
            };

        if !vp.visible {
            if self.surface_visible {
                let _ = surface.set_visible(false);
                self.surface_visible = false;
                self.last_rendered_key = None;
                self.frame_count = self.frame_count.saturating_add(1);
            }
            let st = surface.status();
            return OverlayHostStatus {
                enabled: true,
                backend,
                connected: st.connected,
                surface_active: st.surface_active && self.surface_visible,
                target_window_class: target_label,
                target_found: true,
                target_visible: false,
                bound_output: st.bound_output,
                viewport: Some(vp),
                last_error: st.last_error,
                frame_count: self.frame_count,
            };
        }

        let render_key = (
            input.scene_generation,
            RenderViewportKey::from_viewport(&vp, snap.client_rect),
            canvas_size,
        );
        let mut last_error = None;

        if self.last_rendered_key.as_ref() != Some(&render_key) || !self.surface_visible {
            let (_cur_dirty, damage) = self.renderer.render_to_size_with_opacity_into(
                input.scene,
                input.opacity,
                input.layer_mask,
                &vp,
                canvas_size,
                &mut self.frame_buf,
            );

            if let Err(err) = surface
                .set_rect(snap.client_rect)
                .and_then(|()| surface.set_visible(true))
                .and_then(|()| surface.present_with_damage(&self.frame_buf, damage))
            {
                self.last_rendered_key = None;
                last_error = Some(err.to_string());
            } else {
                self.last_rendered_key = Some(render_key);
                self.surface_visible = true;
                self.frame_count = self.frame_count.saturating_add(1);
            }
        }

        let st = surface.status();
        OverlayHostStatus {
            enabled: true,
            backend,
            connected: st.connected,
            surface_active: st.surface_active && self.surface_visible,
            target_window_class: target_label,
            target_found: true,
            target_visible: true,
            bound_output: st.bound_output,
            viewport: Some(vp),
            last_error: last_error.or(st.last_error),
            frame_count: self.frame_count,
        }
    }
}

struct CoordinatorStepView<'a> {
    enabled: bool,
    target_selector: &'a WindowSelector,
    scene: &'a OverlayScene,
    scene_generation: u64,
    opacity: f32,
    layer_mask: LayerMask,
    frame_size_hint: Option<(u32, u32)>,
    target_foreground_hint: Option<bool>,
    font_bytes: Option<&'a [u8]>,
    font_set: Option<&'a OverlayFontSet>,
    font_generation: u64,
}

type InspectorFactory = Box<dyn Fn() -> Box<dyn WindowInspector> + Send + Sync>;
type SurfaceFactory = Box<
    dyn Fn(&PlatformHostConfig) -> Result<Box<dyn OverlaySurface>, PlatformError> + Send + Sync,
>;
type EventWatcherFactory =
    Box<dyn Fn() -> Result<Box<dyn OverlayEventWatcher>, PlatformError> + Send + Sync>;

#[derive(Clone)]
struct SharedCoordinatorInput {
    enabled: bool,
    paused: bool,
    target_selector: WindowSelector,
    scene: Arc<OverlayScene>,
    scene_generation: u64,
    recreate_generation: u64,
    opacity: f32,
    layer_mask: LayerMask,
    frame_size_hint: Option<(u32, u32)>,
    target_foreground_hint: Option<bool>,
    font_bytes: Option<Arc<[u8]>>,
    font_set: Option<OverlayFontSet>,
    font_generation: u64,
}

impl SharedCoordinatorInput {
    fn new(target_selector: WindowSelector) -> Self {
        Self {
            enabled: false,
            paused: false,
            target_selector,
            scene: Arc::new(OverlayScene::new()),
            scene_generation: 0,
            recreate_generation: 0,
            opacity: 0.88,
            layer_mask: LayerMask::all(),
            frame_size_hint: None,
            target_foreground_hint: None,
            font_bytes: None,
            font_set: None,
            font_generation: 0,
        }
    }

    fn is_active(&self) -> bool {
        self.enabled && !self.paused
    }
}

struct CoordinatorShared {
    config: PlatformHostConfig,
    input: SharedCoordinatorInput,
    shutdown: bool,
    status: OverlayHostStatus,
}

const OVERLAY_SHUTDOWN_GRACE_MS: u64 = 75;

struct FlagOnDrop(Arc<AtomicBool>);

impl Drop for FlagOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct OverlayWorkerHandle {
    handle: JoinHandle<()>,
    finished: Arc<AtomicBool>,
}

/// Thread-safe [`OverlayBackend`] powered by [`OverlayCoordinatorCore`], [`WindowInspector`],
/// and [`OverlaySurface`].
///
/// Safe by default: starts disabled and never instantiates an OS surface or spawns a background
/// thread until `set_enabled(true)` (while unpaused) is called. When disabled or paused, destroys
/// the native surface and blocks on a [`Condvar`] (0 wakeups/sec, 0.0% CPU).
pub struct OverlayCoordinator {
    backend: &'static str,
    tick_interval: Duration,
    discovery_backoff: Duration,
    shared: Arc<Mutex<CoordinatorShared>>,
    wake: Arc<Condvar>,
    inspector_factory: Arc<InspectorFactory>,
    surface_factory: Arc<SurfaceFactory>,
    watcher_factory: Option<Arc<EventWatcherFactory>>,
    worker: Mutex<Option<OverlayWorkerHandle>>,
}

impl OverlayCoordinator {
    pub fn new(
        backend: &'static str,
        config: PlatformHostConfig,
        inspector_factory: InspectorFactory,
        surface_factory: SurfaceFactory,
    ) -> Self {
        let initial_target = config.initial_target.clone().unwrap_or_default();
        let target_label = initial_target.display_label();
        let input = SharedCoordinatorInput::new(initial_target);
        let status = OverlayHostStatus {
            backend,
            target_window_class: target_label,
            ..OverlayHostStatus::default()
        };
        Self {
            backend,
            tick_interval: Duration::from_millis(60),
            discovery_backoff: Duration::from_millis(1000),
            shared: Arc::new(Mutex::new(CoordinatorShared {
                config,
                input,
                shutdown: false,
                status,
            })),
            wake: Arc::new(Condvar::new()),
            inspector_factory: Arc::new(inspector_factory),
            surface_factory: Arc::new(surface_factory),
            watcher_factory: None,
            worker: Mutex::new(None),
        }
    }

    pub fn with_tick_interval(mut self, interval: Duration) -> Self {
        self.tick_interval = interval;
        self
    }

    pub fn with_discovery_backoff(mut self, backoff: Duration) -> Self {
        self.discovery_backoff = backoff;
        self
    }

    pub fn with_event_watcher(mut self, watcher_factory: EventWatcherFactory) -> Self {
        self.watcher_factory = Some(Arc::new(watcher_factory));
        self
    }

    /// Temporarily pause or resume overlay presentation without altering `enabled`.
    ///
    /// When `paused == true`, the worker thread immediately destroys the native surface (releasing
    /// `/dev/shm` buffers) and sleeps cleanly on a [`Condvar`] with zero CPU usage.
    pub fn set_paused(&self, paused: bool) {
        let should_start = if let Ok(mut g) = self.shared.lock() {
            if g.input.paused == paused {
                return;
            }
            g.input.paused = paused;
            if paused {
                g.status.connected = false;
                g.status.surface_active = false;
                g.status.bound_output = None;
                g.status.target_visible = false;
                g.status.last_error = None;
            }
            self.wake.notify_all();
            !paused && g.input.enabled && !g.shutdown
        } else {
            false
        };
        if should_start {
            self.ensure_worker_started();
        }
    }

    /// Whether overlay presentation is currently paused.
    pub fn is_paused(&self) -> bool {
        self.shared.lock().map(|g| g.input.paused).unwrap_or(false)
    }

    /// Set or clear (`None`) the external target-window foreground hint.
    ///
    /// Passing `None` resets any latched hint so the platform inspector's live foreground state
    /// drives overlay visibility immediately.
    pub fn set_target_foreground_hint(&self, is_foreground: Option<bool>) {
        if let Ok(mut g) = self.shared.lock()
            && g.input.target_foreground_hint != is_foreground
        {
            g.input.target_foreground_hint = is_foreground;
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            self.wake.notify_all();
        }
    }

    /// Clear any latched external target-window foreground hint (`None`).
    pub fn clear_target_foreground_hint(&self) {
        self.set_target_foreground_hint(None);
    }

    /// Request an asynchronous teardown and fresh recreation of the native overlay surface.
    ///
    /// Bumps a monotonic recreation generation counter so rapid retries never race with the
    /// background coordinator thread and bypass reconnect backoff immediately.
    pub fn request_surface_recreate(&self) {
        let should_start = if let Ok(mut g) = self.shared.lock() {
            g.input.recreate_generation = g.input.recreate_generation.wrapping_add(1);
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            g.status.last_error = None;
            self.wake.notify_all();
            g.input.is_active() && !g.shutdown
        } else {
            false
        };
        if should_start {
            self.ensure_worker_started();
        }
    }

    fn ensure_worker_started(&self) {
        let Ok(mut guard) = self.worker.lock() else {
            return;
        };
        if guard.is_some() {
            return;
        }
        let shared = Arc::clone(&self.shared);
        let wake = Arc::clone(&self.wake);
        let inspector_factory = Arc::clone(&self.inspector_factory);
        let surface_factory = Arc::clone(&self.surface_factory);
        let watcher_factory = self.watcher_factory.clone();
        let tick = self.tick_interval;
        let discovery_backoff = self.discovery_backoff;

        let thread_name = self
            .shared
            .lock()
            .map(|g| {
                let ns = g.config.overlay_namespace.trim();
                if ns.is_empty() {
                    "desktop-overlay".to_string()
                } else {
                    ns.to_string()
                }
            })
            .unwrap_or_else(|_| "desktop-overlay".to_string());

        let finished = Arc::new(AtomicBool::new(false));
        let finished_bg = Arc::clone(&finished);

        if let Ok(handle) = thread::Builder::new().name(thread_name).spawn(move || {
            let _done_guard = FlagOnDrop(finished_bg);
            run_coordinator_loop(
                shared,
                wake,
                inspector_factory,
                surface_factory,
                watcher_factory,
                tick,
                discovery_backoff,
            );
        }) {
            *guard = Some(OverlayWorkerHandle { handle, finished });
        }
    }
}

impl Drop for OverlayCoordinator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl OverlayBackend for OverlayCoordinator {
    fn backend_name(&self) -> &'static str {
        self.backend
    }

    fn set_enabled(&self, enabled: bool) {
        let should_start = if let Ok(mut g) = self.shared.lock() {
            g.input.enabled = enabled;
            g.status.enabled = enabled;
            if !enabled {
                g.status.connected = false;
                g.status.surface_active = false;
                g.status.bound_output = None;
                g.status.target_visible = false;
                g.status.last_error = None;
            }
            self.wake.notify_all();
            enabled && !g.input.paused && !g.shutdown
        } else {
            false
        };
        if should_start {
            self.ensure_worker_started();
        }
    }

    fn is_enabled(&self) -> bool {
        self.shared.lock().map(|g| g.input.enabled).unwrap_or(false)
    }

    fn set_paused(&self, paused: bool) {
        OverlayCoordinator::set_paused(self, paused);
    }

    fn is_paused(&self) -> bool {
        OverlayCoordinator::is_paused(self)
    }

    fn set_target(&self, selector: WindowSelector) {
        if let Ok(mut g) = self.shared.lock()
            && g.input.target_selector != selector
        {
            g.status.target_window_class = selector.display_label();
            g.input.target_selector = selector;
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            self.wake.notify_all();
        }
    }

    fn update_scene(&self, scene: OverlayScene) {
        if let Ok(mut g) = self.shared.lock()
            && *g.input.scene != scene
        {
            g.input.scene = Arc::new(scene);
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            self.wake.notify_all();
        }
    }

    fn set_opacity(&self, opacity: f32) {
        let clamped = opacity.clamp(0.0, 1.0);
        if let Ok(mut g) = self.shared.lock()
            && (g.input.opacity - clamped).abs() > 1e-4
        {
            g.input.opacity = clamped;
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            self.wake.notify_all();
        }
    }

    fn set_layer_mask(&self, mask: LayerMask) {
        if let Ok(mut g) = self.shared.lock()
            && g.input.layer_mask != mask
        {
            g.input.layer_mask = mask;
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            self.wake.notify_all();
        }
    }

    fn set_frame_size_hint(&self, frame_size: Option<(u32, u32)>) {
        if let Ok(mut g) = self.shared.lock()
            && g.input.frame_size_hint != frame_size
        {
            g.input.frame_size_hint = frame_size;
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            self.wake.notify_all();
        }
    }

    fn set_font_bytes(&self, bytes: Option<Arc<[u8]>>) {
        if let Ok(mut g) = self.shared.lock() {
            g.input.font_bytes = bytes.clone();
            g.input.font_set = bytes.map(|b| OverlayFontSet {
                regular: Some(OverlayFontFace::new(b, 0)),
                ..Default::default()
            });
            g.input.font_generation = g.input.font_generation.wrapping_add(1);
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            self.wake.notify_all();
        }
    }

    fn set_font_set(&self, fonts: OverlayFontSet) {
        if let Ok(mut g) = self.shared.lock() {
            g.input.font_bytes = fonts.regular.as_ref().map(|f| Arc::clone(&f.bytes));
            g.input.font_set = Some(fonts);
            g.input.font_generation = g.input.font_generation.wrapping_add(1);
            g.input.scene_generation = g.input.scene_generation.wrapping_add(1);
            self.wake.notify_all();
        }
    }

    fn set_target_foreground(&self, is_foreground: bool) {
        self.set_target_foreground_hint(Some(is_foreground));
    }

    fn set_target_foreground_hint(&self, is_foreground: Option<bool>) {
        OverlayCoordinator::set_target_foreground_hint(self, is_foreground);
    }

    fn clear_target_foreground_hint(&self) {
        OverlayCoordinator::clear_target_foreground_hint(self);
    }

    fn request_surface_recreate(&self) {
        OverlayCoordinator::request_surface_recreate(self);
    }

    fn status(&self) -> OverlayHostStatus {
        self.shared
            .lock()
            .map(|g| g.status.clone())
            .unwrap_or_default()
    }

    fn shutdown(&self) {
        if let Ok(mut g) = self.shared.lock() {
            g.input.enabled = false;
            g.shutdown = true;
            g.status.enabled = false;
            g.status.connected = false;
            g.status.surface_active = false;
            g.status.bound_output = None;
            g.status.target_visible = false;
            self.wake.notify_all();
        }
        let worker_opt = self.worker.lock().ok().and_then(|mut w| w.take());
        if let Some(OverlayWorkerHandle { handle, finished }) = worker_opt {
            let deadline = Instant::now() + Duration::from_millis(OVERLAY_SHUTDOWN_GRACE_MS);
            let mut exited = finished.load(Ordering::Acquire);
            while !exited && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(2));
                exited = finished.load(Ordering::Acquire);
            }
            if exited {
                let _ = handle.join();
            } else {
                tracing::warn!(
                    backend = self.backend,
                    grace_ms = OVERLAY_SHUTDOWN_GRACE_MS,
                    "overlay worker still unwinding past shutdown grace window; handing join off to detached reaper"
                );
                let _ = thread::Builder::new()
                    .name("overlay-worker-reaper".to_string())
                    .spawn(move || {
                        let _ = handle.join();
                    });
            }
        }
    }
}

fn wait_for_tick_or_change(
    shared: &Mutex<CoordinatorShared>,
    wake: &Condvar,
    timeout: Duration,
    last_scene_gen: u64,
    last_recreate_gen: u64,
) {
    let Ok(g) = shared.lock() else {
        return;
    };
    if g.shutdown
        || !g.input.is_active()
        || g.input.scene_generation != last_scene_gen
        || g.input.recreate_generation != last_recreate_gen
    {
        return;
    }
    let _ = wake.wait_timeout(g, timeout);
}

fn run_coordinator_loop(
    shared: Arc<Mutex<CoordinatorShared>>,
    wake: Arc<Condvar>,
    inspector_factory: Arc<InspectorFactory>,
    surface_factory: Arc<SurfaceFactory>,
    watcher_factory: Option<Arc<EventWatcherFactory>>,
    tick: Duration,
    discovery_backoff: Duration,
) {
    const RECONNECT_BACKOFF: Duration = Duration::from_secs(2);
    const EVENT_FALLBACK_POLL: Duration = Duration::from_millis(1000);

    let inspector = (inspector_factory)();
    let mut core = OverlayCoordinatorCore::new(OverlayRenderer::new_with_system_fonts());
    let mut surface: Option<Box<dyn OverlaySurface>> = None;
    let mut watcher: Option<Box<dyn OverlayEventWatcher>> = None;
    let mut last_connect_attempt = Instant::now() - RECONNECT_BACKOFF;
    let mut last_geo_poll = Instant::now() - EVENT_FALLBACK_POLL;
    let mut last_scene_gen = u64::MAX;
    let mut last_recreate_gen = shared
        .lock()
        .map(|g| g.input.recreate_generation)
        .unwrap_or(0);

    loop {
        let (config, input, shutdown) = {
            let Ok(g) = shared.lock() else {
                break;
            };
            if !g.shutdown && !g.input.is_active() {
                // Release native surface, /dev/shm buffers, and cached Pixmap before blocking.
                drop(g);
                if let Some(mut s) = surface.take() {
                    s.shutdown();
                }
                watcher = None;
                core.reset_render_cache();

                let Ok(mut g) = shared.lock() else {
                    break;
                };
                if !g.input.is_active() {
                    g.status.connected = false;
                    g.status.surface_active = false;
                    g.status.bound_output = None;
                    g.status.target_visible = false;
                    g.status.last_error = None;
                }
                while !g.shutdown && !g.input.is_active() {
                    match wake.wait(g) {
                        Ok(next_g) => g = next_g,
                        Err(_) => return,
                    }
                }
                if g.shutdown {
                    break;
                }
                last_connect_attempt = Instant::now() - RECONNECT_BACKOFF;
                last_geo_poll = Instant::now() - EVENT_FALLBACK_POLL;
                last_scene_gen = u64::MAX;
                last_recreate_gen = g.input.recreate_generation;
                (g.config.clone(), g.input.clone(), g.shutdown)
            } else {
                (g.config.clone(), g.input.clone(), g.shutdown)
            }
        };
        if shutdown {
            break;
        }
        if !input.is_active() {
            continue;
        }

        if input.recreate_generation != last_recreate_gen {
            last_recreate_gen = input.recreate_generation;
            if let Some(mut s) = surface.take() {
                s.shutdown();
            }
            watcher = None;
            core.reset_render_cache();
            last_connect_attempt = Instant::now() - RECONNECT_BACKOFF;
            last_geo_poll = Instant::now() - EVENT_FALLBACK_POLL;
            last_scene_gen = u64::MAX;
        }

        if surface.is_none() {
            if last_connect_attempt.elapsed() < RECONNECT_BACKOFF {
                wait_for_tick_or_change(&shared, &wake, tick, last_scene_gen, last_recreate_gen);
                continue;
            }
            last_connect_attempt = Instant::now();
            match (surface_factory)(&config) {
                Ok(s) => {
                    surface = Some(s);
                    watcher = watcher_factory.as_ref().and_then(|f| (f)().ok());
                    core.reset_render_cache();
                    last_geo_poll = Instant::now() - EVENT_FALLBACK_POLL;
                }
                Err(err) => {
                    if let Ok(mut g) = shared.lock()
                        && g.input.is_active()
                    {
                        g.status.connected = false;
                        g.status.surface_active = false;
                        g.status.last_error = Some(err.to_string());
                    }
                    wait_for_tick_or_change(
                        &shared,
                        &wake,
                        tick,
                        last_scene_gen,
                        last_recreate_gen,
                    );
                    continue;
                }
            }
        }

        let Some(surf) = surface.as_deref_mut() else {
            wait_for_tick_or_change(&shared, &wake, tick, last_scene_gen, last_recreate_gen);
            continue;
        };

        // When an event watcher is configured (e.g. Hyprland socket2), throttle inspector queries
        // unless an event arrived, the scene changed, or the fallback timer expired.
        let mut should_step = watcher_factory.is_none()
            || last_geo_poll.elapsed() >= EVENT_FALLBACK_POLL
            || input.scene_generation != last_scene_gen;

        if let Some(w) = watcher.as_mut() {
            match w.poll_geometry_changed() {
                Ok(true) => should_step = true,
                Ok(false) => {}
                Err(_) => {
                    watcher = watcher_factory.as_ref().and_then(|f| (f)().ok());
                    should_step = true;
                }
            }
        }

        if !should_step {
            if let Err(err) = surf.poll_events() {
                surf.shutdown();
                surface = None;
                watcher = None;
                if let Ok(mut g) = shared.lock()
                    && g.input.is_active()
                {
                    g.status.connected = false;
                    g.status.surface_active = false;
                    g.status.bound_output = None;
                    g.status.last_error = Some(err.to_string());
                }
                continue;
            }
            wait_for_tick_or_change(&shared, &wake, tick, last_scene_gen, last_recreate_gen);
            continue;
        }

        last_geo_poll = Instant::now();
        last_scene_gen = input.scene_generation;

        let view = CoordinatorStepView {
            enabled: input.is_active(),
            target_selector: &input.target_selector,
            scene: input.scene.as_ref(),
            scene_generation: input.scene_generation,
            opacity: input.opacity,
            layer_mask: input.layer_mask,
            frame_size_hint: input.frame_size_hint,
            target_foreground_hint: input.target_foreground_hint,
            font_bytes: input.font_bytes.as_deref(),
            font_set: input.font_set.as_ref(),
            font_generation: input.font_generation,
        };
        let status = core.step_view(inspector.as_ref(), surf, view, discovery_backoff);
        let disconnected = !status.connected && status.last_error.is_some();

        if let Ok(mut g) = shared.lock()
            && g.input.is_active()
        {
            g.status = status;
        }

        if disconnected {
            surf.shutdown();
            surface = None;
            watcher = None;
            core.reset_render_cache();
        }

        wait_for_tick_or_change(&shared, &wake, tick, last_scene_gen, last_recreate_gen);
    }

    if let Some(mut s) = surface.take() {
        s.shutdown();
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// 5. Cross-platform testable Win32 overlay Z-order & foreground helpers
// ═══════════════════════════════════════════════════════════════════════════════

/// Desired Win32 visibility/Z-order operation computed by [`Win32OverlayZOrderState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Win32VisibilityAction {
    /// No Win32 Z-order or visibility call needed.
    None,
    /// Hide the layered window (`ShowWindow(hwnd, SW_HIDE)`).
    Hide,
    /// Show the window before geometry is known (`ShowWindow(hwnd, SW_SHOWNOACTIVATE)`).
    ShowNoRect,
    /// Re-assert `HWND_TOPMOST` position, size, and visibility in one atomic call
    /// (`SetWindowPos(hwnd, Some(HWND_TOPMOST), x, y, width, height, SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW)`).
    PromoteTopmost {
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
}

/// Pure Z-order and visibility state machine shared by `WindowsOverlaySurface` and cross-platform tests.
///
/// Guarantees:
/// - `on_set_visible(false)` invalidates `topmost_asserted` and `needs_post_present_topmost`
///   while preserving `rect` so `UpdateLayeredWindow` never loses its screen origin.
/// - Every `hidden -> visible` transition re-asserts `HWND_TOPMOST | SWP_SHOWWINDOW` even when
///   `rect` is identical to the previous visible geometry.
/// - The first `present()` after any `hidden -> visible` transition re-promotes `HWND_TOPMOST`
///   once after `UpdateLayeredWindow` commits pixels so borderless-fullscreen DX11 windows do not
///   bury the newly revealed layered surface.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Win32OverlayZOrderState {
    rect: Option<TargetWindowGeometry>,
    visible: bool,
    topmost_asserted: bool,
    needs_post_present_topmost: bool,
}

impl Win32OverlayZOrderState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn rect(&self) -> Option<TargetWindowGeometry> {
        self.rect
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    pub fn is_topmost_asserted(&self) -> bool {
        self.topmost_asserted
    }

    pub fn on_set_rect(&mut self, rect: TargetWindowGeometry) -> Win32VisibilityAction {
        if rect.width == 0 || rect.height == 0 {
            return Win32VisibilityAction::None;
        }
        let rect_changed = self.rect != Some(rect);
        self.rect = Some(rect);
        if !self.visible {
            // Defer SetWindowPos(HWND_TOPMOST | SWP_SHOWWINDOW) until the window transitions to visible.
            self.topmost_asserted = false;
            return Win32VisibilityAction::None;
        }
        if rect_changed || !self.topmost_asserted {
            Win32VisibilityAction::PromoteTopmost {
                x: rect.x,
                y: rect.y,
                width: rect.width as i32,
                height: rect.height as i32,
            }
        } else {
            Win32VisibilityAction::None
        }
    }

    pub fn on_set_visible(&mut self, visible: bool) -> Win32VisibilityAction {
        if !visible {
            let was_visible = self.visible;
            self.visible = false;
            self.topmost_asserted = false;
            self.needs_post_present_topmost = false;
            return if was_visible {
                Win32VisibilityAction::Hide
            } else {
                Win32VisibilityAction::None
            };
        }

        let was_hidden = !self.visible;
        self.visible = true;
        if was_hidden {
            self.topmost_asserted = false;
            self.needs_post_present_topmost = true;
        }
        if was_hidden || !self.topmost_asserted {
            if let Some(rect) = self.rect.filter(|r| r.width > 0 && r.height > 0) {
                Win32VisibilityAction::PromoteTopmost {
                    x: rect.x,
                    y: rect.y,
                    width: rect.width as i32,
                    height: rect.height as i32,
                }
            } else if was_hidden {
                Win32VisibilityAction::ShowNoRect
            } else {
                Win32VisibilityAction::None
            }
        } else {
            Win32VisibilityAction::None
        }
    }

    pub fn on_post_present(
        &mut self,
        frame_width: u32,
        frame_height: u32,
    ) -> Win32VisibilityAction {
        if !self.visible {
            return Win32VisibilityAction::None;
        }
        if self.needs_post_present_topmost || !self.topmost_asserted {
            let (x, y) = self.rect.map(|r| (r.x, r.y)).unwrap_or((0, 0));
            let width = self
                .rect
                .map(|r| r.width)
                .filter(|&w| w > 0)
                .unwrap_or(frame_width) as i32;
            let height = self
                .rect
                .map(|r| r.height)
                .filter(|&h| h > 0)
                .unwrap_or(frame_height) as i32;
            if width > 0 && height > 0 {
                return Win32VisibilityAction::PromoteTopmost {
                    x,
                    y,
                    width,
                    height,
                };
            }
        }
        Win32VisibilityAction::None
    }

    pub fn record_promote_result(&mut self, succeeded: bool, from_post_present: bool) {
        self.topmost_asserted = succeeded;
        if from_post_present && succeeded {
            self.needs_post_present_topmost = false;
        }
    }

    pub fn reset(&mut self) {
        self.rect = None;
        self.visible = false;
        self.topmost_asserted = false;
        self.needs_post_present_topmost = false;
    }
}

/// Default consecutive layered-window commit failures before `WindowsOverlaySurface` reports
/// `connected = false` so [`OverlayCoordinator`] tears down and recreates a fresh `HWND`.
pub const WIN32_OVERLAY_PRESENT_FAILURE_THRESHOLD: u32 = 3;

/// Tracks consecutive layered-window commit failures (`UpdateLayeredWindow` /
/// `UpdateLayeredWindowIndirect` / backing DIB allocation) for Win32 overlay self-healing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Win32OverlayPresentHealth {
    consecutive_failures: u32,
    failure_threshold: u32,
}

impl Default for Win32OverlayPresentHealth {
    fn default() -> Self {
        Self::new(WIN32_OVERLAY_PRESENT_FAILURE_THRESHOLD)
    }
}

impl Win32OverlayPresentHealth {
    pub fn new(failure_threshold: u32) -> Self {
        Self {
            consecutive_failures: 0,
            failure_threshold: failure_threshold.max(1),
        }
    }

    pub fn consecutive_failures(&self) -> u32 {
        self.consecutive_failures
    }

    pub fn record_success(&mut self) {
        self.consecutive_failures = 0;
    }

    /// Record a present failure and return `true` once the failure threshold is reached.
    pub fn record_failure(&mut self) -> bool {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.needs_recreate()
    }

    /// Force a full `UpdateLayeredWindow` commit after any prior commit error instead of an
    /// incremental `prcDirty` upload (or skipping when damage is empty).
    pub fn should_force_full_commit(&self) -> bool {
        self.consecutive_failures > 0
    }

    /// Returns `true` when the surface should mark itself disconnected for coordinator recreation.
    pub fn needs_recreate(&self) -> bool {
        self.consecutive_failures >= self.failure_threshold
    }

    pub fn reset(&mut self) {
        self.consecutive_failures = 0;
    }
}

/// Decision returned when a live `WgcSession` receives no `FrameArrived` on the current poll.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgcStaleFrameDecision {
    /// Window is alive and healthy; reuse the cached CPU frame without tearing down WGC.
    ReuseCachedFrame,
    /// `FrameArrived` appears stalled; cleanly rebuild the WGC session.
    RebuildSession(&'static str),
}

/// Evaluate whether a live `WgcSession` that saw no new `FrameArrived` on this poll should reuse
/// its cached frame or trigger a clean session rebuild.
///
/// - If client dimensions changed or `GraphicsCaptureItem::Size()` diverged from the frame pool
///   and no new frame arrived within `resize_stale_timeout`, rebuild promptly.
/// - If the target window is foreground and no new frame arrived within `foreground_stale_timeout`,
///   rebuild once so a silent `FrameArrived` stall (e.g. external overlay / DWM MPO transition)
///   cannot freeze capture forever, while background static windows remain untouched.
pub fn evaluate_wgc_stale_frame(
    since_last_new_frame: Duration,
    client_size_changed: bool,
    item_size_changed: bool,
    target_is_foreground: bool,
    resize_stale_timeout: Duration,
    foreground_stale_timeout: Duration,
) -> WgcStaleFrameDecision {
    if (client_size_changed || item_size_changed) && since_last_new_frame >= resize_stale_timeout {
        return WgcStaleFrameDecision::RebuildSession(
            "WGC 目标窗口尺寸变更后长期未收到新帧，触发会话重建",
        );
    }
    if target_is_foreground && since_last_new_frame >= foreground_stale_timeout {
        return WgcStaleFrameDecision::RebuildSession(
            "WGC 前台窗口长期未收到新帧（疑似 FrameArrived 停发），触发会话重建",
        );
    }
    WgcStaleFrameDecision::ReuseCachedFrame
}

/// Windows inspector self-window filter: skip invalid (`pid == 0`) handles and any `HWND`
/// belonging to the current process before calling `GetWindowTextW` / `GetClassNameW` / `OpenProcess`.
///
/// On Windows, calling `GetWindowTextW` across threads on an `HWND` owned by the current process
/// issues a synchronous `SendMessageW(WM_GETTEXT)` with no timeout, which permanently deadlocks if
/// the UI thread has stopped pumping messages and is waiting in `Drop` / `shutdown()`.
pub fn should_skip_window_pid(pid: u32, current_pid: u32) -> bool {
    pid == 0 || pid == current_pid
}

/// Windows overlay foreground rule: treat the target window as overlay-visible when it is not
/// minimized and the active foreground window is the target window itself, another window in the
/// same target process (e.g. Dalamud ImGui multi-viewport popups hosted in `ffxiv_dx11.exe`), or
/// any window owned by the current helper process (so side-by-side settings changes immediately
/// preview on top).
pub fn is_windows_target_overlay_foreground(
    target_hwnd_raw: usize,
    target_pid: u32,
    fg_hwnd_raw: usize,
    fg_pid: u32,
    current_pid: u32,
    target_minimized: bool,
) -> bool {
    if target_minimized || target_hwnd_raw == 0 || fg_hwnd_raw == 0 {
        return false;
    }
    fg_hwnd_raw == target_hwnd_raw
        || (fg_pid != 0 && (fg_pid == current_pid || (target_pid != 0 && fg_pid == target_pid)))
}
