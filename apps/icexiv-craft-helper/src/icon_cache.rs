//! Asynchronous FFXIV item icon loader backed by `cdn.icexiv.top` with local disk cache
//! and per-context `egui` GPU/software texture caching (strictly zero UI-thread blocking).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use craft_session::RecipeDatabase;
use eframe::egui;

use crate::theme::Palette;

/// Official IceXIV CDN icon base URL (`https://cdn.icexiv.top/assets/icons/{icon_id}.webp`).
pub const ICON_CDN_BASE: &str = "https://cdn.icexiv.top/assets/icons";

/// Maximum accepted icon payload size (bytes) to guard against malformed responses.
const MAX_ICON_BYTES: usize = 512 * 1024;

/// Cooldown before retrying a failed icon fetch (allows automatic recovery when network returns).
pub const FAILED_RETRY_COOLDOWN: Duration = Duration::from_secs(60);

/// Build the canonical IceXIV CDN URL for an FFXIV `Item.Icon` ID (unpadded decimal `.webp`).
pub fn cdn_icon_url(icon_id: u32) -> String {
    format!("{ICON_CDN_BASE}/{icon_id}.webp")
}

/// Default local disk cache directory (`~/.cache/icexiv-craft-helper/icons`).
///
/// Under `cargo test`, automatically redirects to a process-scoped temporary directory so tests
/// never read or write the user's real icon cache.
pub fn default_icon_cache_dir() -> PathBuf {
    if crate::config::is_cargo_test_process() {
        return crate::config::test_isolated_root_dir()
            .join("cache")
            .join("icons");
    }
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("icexiv-craft-helper")
        .join("icons")
}

/// Resolve an FFXIV item `icon_id` from `RecipeDatabase` by `recipe_id` or fallback `recipe_name`.
pub fn resolve_recipe_icon_id(recipe_id: Option<u32>, recipe_name: &str) -> Option<u32> {
    let db = RecipeDatabase::global();
    recipe_id
        .and_then(|rid| db.recipe_icon_id(rid))
        .or_else(|| db.icon_id_by_item_name(recipe_name))
}

fn cache_file_path(cache_dir: &Path, icon_id: u32) -> PathBuf {
    cache_dir.join(format!("{icon_id}.webp"))
}

fn decode_webp_to_color_image(bytes: &[u8]) -> Option<egui::ColorImage> {
    let dyn_img = image::load_from_memory_with_format(bytes, image::ImageFormat::WebP).ok()?;
    let rgba = dyn_img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 || w > 512 || h > 512 {
        return None;
    }
    Some(egui::ColorImage::from_rgba_unmultiplied(
        [w as usize, h as usize],
        rgba.as_raw(),
    ))
}

fn load_icon_from_disk(cache_dir: &Path, icon_id: u32) -> Option<egui::ColorImage> {
    let path = cache_file_path(cache_dir, icon_id);
    let bytes = fs::read(&path).ok()?;
    decode_webp_to_color_image(&bytes)
}

fn fetch_and_cache_icon(
    client: &reqwest::blocking::Client,
    cache_dir: &Path,
    icon_id: u32,
) -> Option<egui::ColorImage> {
    if let Some(img) = load_icon_from_disk(cache_dir, icon_id) {
        return Some(img);
    }
    let url = cdn_icon_url(icon_id);
    let resp = client.get(&url).send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = resp.bytes().ok()?;
    if bytes.is_empty() || bytes.len() > MAX_ICON_BYTES {
        return None;
    }
    let img = decode_webp_to_color_image(&bytes)?;
    if fs::create_dir_all(cache_dir).is_ok() {
        let final_path = cache_file_path(cache_dir, icon_id);
        let tmp_path = cache_dir.join(format!("{icon_id}.webp.tmp.{}", std::process::id()));
        if fs::write(&tmp_path, &bytes).is_ok() {
            let _ = fs::rename(&tmp_path, &final_path);
        }
    }
    Some(img)
}

fn build_http_client(timeout: Duration) -> Option<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(timeout)
        .user_agent(concat!("icexiv-craft-helper/", env!("CARGO_PKG_VERSION")))
        .build()
        .ok()
}

/// Non-blocking item icon cache storing decoded RGBA images in memory and persisting `.webp`
/// files on disk under `cache_dir`.
pub struct ItemIconCache {
    cache_dir: PathBuf,
    network_enabled: bool,
    decoded: HashMap<u32, Arc<egui::ColorImage>>,
    pending: HashSet<u32>,
    failed: HashMap<u32, Instant>,
    req_tx: Option<Sender<u32>>,
    res_rx: Option<Receiver<(u32, Option<Arc<egui::ColorImage>>)>>,
}

impl Default for ItemIconCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ItemIconCache {
    pub fn new() -> Self {
        Self::with_dir(default_icon_cache_dir(), true)
    }

    pub fn with_dir(cache_dir: PathBuf, network_enabled: bool) -> Self {
        Self {
            cache_dir,
            network_enabled,
            decoded: HashMap::new(),
            pending: HashSet::new(),
            failed: HashMap::new(),
            req_tx: None,
            res_rx: None,
        }
    }

    /// Insert a pre-decoded image directly into memory cache (useful for deterministic tests).
    #[cfg(test)]
    pub fn insert_decoded(&mut self, icon_id: u32, image: egui::ColorImage) {
        self.pending.remove(&icon_id);
        self.failed.remove(&icon_id);
        self.decoded.insert(icon_id, Arc::new(image));
    }

    pub fn get_decoded(&self, icon_id: u32) -> Option<Arc<egui::ColorImage>> {
        self.decoded.get(&icon_id).cloned()
    }

    #[cfg(test)]
    pub fn is_pending(&self, icon_id: u32) -> bool {
        self.pending.contains(&icon_id)
    }

    #[cfg(test)]
    pub fn set_failed_at_for_test(&mut self, icon_id: u32, at: Instant) {
        self.failed.insert(icon_id, at);
    }

    pub fn is_in_failure_cooldown(&self, icon_id: u32, now: Instant) -> bool {
        self.failed.get(&icon_id).is_some_and(|&failed_at| {
            now.saturating_duration_since(failed_at) < FAILED_RETRY_COOLDOWN
        })
    }

    fn ensure_worker(&mut self) {
        if self.req_tx.is_some() {
            return;
        }
        let (req_tx, req_rx) = mpsc::channel::<u32>();
        let (res_tx, res_rx) = mpsc::channel::<(u32, Option<Arc<egui::ColorImage>>)>();
        let cache_dir = self.cache_dir.clone();
        let network_enabled = self.network_enabled;

        let _ = thread::Builder::new()
            .name("icexiv-icon-fetcher".to_string())
            .spawn(move || {
                let client = if network_enabled {
                    build_http_client(Duration::from_secs(6))
                } else {
                    None
                };
                while let Ok(icon_id) = req_rx.recv() {
                    let result = if let Some(img) = load_icon_from_disk(&cache_dir, icon_id) {
                        Some(Arc::new(img))
                    } else if let Some(ref http) = client {
                        fetch_and_cache_icon(http, &cache_dir, icon_id).map(Arc::new)
                    } else {
                        None
                    };
                    if res_tx.send((icon_id, result)).is_err() {
                        break;
                    }
                }
            });

        self.req_tx = Some(req_tx);
        self.res_rx = Some(res_rx);
    }

    /// Enqueue an asynchronous disk-cache / CDN fetch for `icon_id` without blocking UI.
    /// Failed fetches automatically become eligible for retry after [`FAILED_RETRY_COOLDOWN`] (60s).
    pub fn request_icon(&mut self, icon_id: u32) {
        let now = Instant::now();
        if icon_id == 0
            || self.decoded.contains_key(&icon_id)
            || self.pending.contains(&icon_id)
            || self.is_in_failure_cooldown(icon_id, now)
        {
            return;
        }
        self.failed.remove(&icon_id);
        self.ensure_worker();
        if let Some(ref tx) = self.req_tx
            && tx.send(icon_id).is_ok()
        {
            self.pending.insert(icon_id);
        }
    }

    /// Drain any completed background icon loads. Returns `true` if at least one icon loaded.
    pub fn poll(&mut self) -> bool {
        let Some(ref rx) = self.res_rx else {
            return false;
        };
        let mut changed = false;
        while let Ok((icon_id, res)) = rx.try_recv() {
            self.pending.remove(&icon_id);
            match res {
                Some(img) => {
                    self.failed.remove(&icon_id);
                    self.decoded.insert(icon_id, img);
                    changed = true;
                }
                None => {
                    self.failed.insert(icon_id, Instant::now());
                }
            }
        }
        changed
    }

    /// Synchronously prefetch a small list of icons for headless QA rendering (`render_audit`),
    /// bounded by `total_budget` so offline environments fail fast and gracefully.
    pub fn prefetch_blocking(&mut self, icon_ids: &[u32], total_budget: Duration) {
        let start = Instant::now();
        let client = build_http_client(Duration::from_secs(4));
        for &icon_id in icon_ids {
            if icon_id == 0 || self.decoded.contains_key(&icon_id) {
                continue;
            }
            if let Some(img) = load_icon_from_disk(&self.cache_dir, icon_id) {
                self.decoded.insert(icon_id, Arc::new(img));
                self.pending.remove(&icon_id);
                self.failed.remove(&icon_id);
                continue;
            }
            if start.elapsed() >= total_budget {
                break;
            }
            if let Some(ref http) = client
                && let Some(img) = fetch_and_cache_icon(http, &self.cache_dir, icon_id)
            {
                self.decoded.insert(icon_id, Arc::new(img));
                self.pending.remove(&icon_id);
                self.failed.remove(&icon_id);
            }
        }
    }
}

/// Paint an FFXIV item icon (or a clean rounded placeholder while loading/offline) inside `rect`.
pub fn paint_item_icon_in_rect(
    ui: &mut egui::Ui,
    cache: &mut ItemIconCache,
    icon_id: Option<u32>,
    rect: egui::Rect,
    p: Palette,
) {
    let radius = egui::CornerRadius::same(4);
    if let Some(id) = icon_id.filter(|&v| v > 0) {
        cache.request_icon(id);
        if let Some(color_img) = cache.get_decoded(id) {
            let tex_key = egui::Id::new(("icexiv_item_icon_tex", id));
            let tex: egui::TextureHandle = if let Some(existing) = ui
                .ctx()
                .data(|d| d.get_temp::<egui::TextureHandle>(tex_key))
            {
                existing
            } else {
                let loaded = ui.ctx().load_texture(
                    format!("item_icon_{id}"),
                    (*color_img).clone(),
                    egui::TextureOptions::LINEAR,
                );
                ui.ctx()
                    .data_mut(|d| d.insert_temp(tex_key, loaded.clone()));
                loaded
            };
            if ui.is_rect_visible(rect) {
                ui.painter().rect_filled(rect, radius, p.surface_alt);
                egui::Image::new((tex.id(), rect.size()))
                    .corner_radius(radius)
                    .paint_at(ui, rect);
                ui.painter().rect_stroke(
                    rect,
                    radius,
                    egui::Stroke::new(1.0_f32, p.border.gamma_multiply(0.85)),
                    egui::StrokeKind::Inside,
                );
            }
            return;
        }
    }

    if ui.is_rect_visible(rect) {
        ui.painter().rect(
            rect,
            radius,
            p.surface_alt,
            egui::Stroke::new(1.0_f32, p.border),
            egui::StrokeKind::Inside,
        );
        // Subtle geometric diamond emblem so loading/offline placeholders look clean & intentional
        let c = rect.center();
        let r = (rect.width().min(rect.height()) * 0.24).clamp(2.5, 6.0);
        let pts = vec![
            egui::pos2(c.x, c.y - r),
            egui::pos2(c.x + r, c.y),
            egui::pos2(c.x, c.y + r),
            egui::pos2(c.x - r, c.y),
        ];
        ui.painter().add(egui::Shape::convex_polygon(
            pts,
            p.text_muted.gamma_multiply(0.28),
            egui::Stroke::NONE,
        ));
    }
}

/// Allocate and draw an inline square FFXIV item icon (or rounded placeholder) at `size × size`.
pub fn draw_item_icon(
    ui: &mut egui::Ui,
    cache: &mut ItemIconCache,
    icon_id: Option<u32>,
    size: f32,
    p: Palette,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    paint_item_icon_in_rect(ui, cache, icon_id, rect, p);
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdn_icon_url_uses_unpadded_webp_path() {
        assert_eq!(
            cdn_icon_url(20001),
            "https://cdn.icexiv.top/assets/icons/20001.webp"
        );
        assert_eq!(
            cdn_icon_url(654),
            "https://cdn.icexiv.top/assets/icons/654.webp"
        );
    }

    #[test]
    fn disk_cache_and_in_memory_cache_work_without_network() {
        let dir = std::env::temp_dir().join(format!(
            "icexiv_craft_icon_cache_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = ItemIconCache::with_dir(dir.clone(), false);
        assert!(cache.get_decoded(20001).is_none());

        let synthetic = egui::ColorImage::filled([16, 16], egui::Color32::from_rgb(64, 160, 240));
        cache.insert_decoded(20001, synthetic);
        assert!(cache.get_decoded(20001).is_some());

        // Offline request for missing icon must never panic or block
        cache.request_icon(999999);
        let deadline = Instant::now() + Duration::from_secs(1);
        while cache.is_pending(999999) && Instant::now() < deadline {
            cache.poll();
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!cache.is_pending(999999));
        let now = Instant::now();
        assert!(cache.is_in_failure_cooldown(999999, now));
        // Once 60s cooldown elapses, icon is eligible to retry automatically
        cache.set_failed_at_for_test(999999, now - FAILED_RETRY_COOLDOWN - Duration::from_secs(1));
        assert!(!cache.is_in_failure_cooldown(999999, now));
        let _ = fs::remove_dir_all(&dir);
    }
}
