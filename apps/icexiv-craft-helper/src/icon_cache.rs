//! Asynchronous FFXIV item icon loader preferring local SqPack (`060000`) via a shared
//! `Arc<SqPackReader>`, falling back to local disk cache / `cdn.icexiv.top` only when no local
//! game directory is activated (e.g. `--sim`), with per-context `egui` GPU/software texture
//! caching (strictly zero UI-thread blocking).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use craft_session::RecipeDatabase;
use eframe::egui;
use ffprofile::SqPackReader;

use crate::atomic_io::atomic_write_bytes;
use crate::theme::Palette;

/// Official IceXIV CDN icon base URL (`https://cdn.icexiv.top/assets/icons/{icon_id}.webp`).
pub const ICON_CDN_BASE: &str = "https://cdn.icexiv.top/assets/icons";

/// Maximum accepted icon payload size (bytes) to guard against malformed responses.
const MAX_ICON_BYTES: usize = 512 * 1024;

/// Maximum number of cached `.webp` icon files retained on disk.
pub const MAX_CACHED_ICON_FILES: usize = 2_000;

/// Maximum total byte footprint of cached `.webp` icon files retained on disk (50 MiB).
pub const MAX_CACHED_ICON_BYTES: u64 = 50 * 1024 * 1024;

/// Lazy pruning cadence (number of disk cache writes between directory sweeps).
const PRUNE_EVERY_N_WRITES: usize = 32;

/// Minimum age before sweeping an unrecognized or same-PID temp file during lazy pruning.
const ORPHAN_TEMP_MAX_AGE: Duration = Duration::from_secs(60);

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

fn is_orphan_temp_icon_file(name: &str, mtime: Option<SystemTime>, now: SystemTime) -> bool {
    let current_pid = std::process::id();
    let is_stale = mtime
        .and_then(|t| now.duration_since(t).ok())
        .is_some_and(|age| age >= ORPHAN_TEMP_MAX_AGE);

    if let Some((_, pid_str)) = name.rsplit_once(".webp.tmp.") {
        return pid_str.parse::<u32>().ok() != Some(current_pid) || is_stale;
    }
    if let Some(rest) = name.strip_prefix(".icon-")
        && let Some((_, tail)) = rest.split_once(".tmp.")
    {
        let pid_str = tail.split('.').next().unwrap_or("");
        return pid_str.parse::<u32>().ok() != Some(current_pid) || is_stale;
    }
    false
}

/// Sweep orphaned `.tmp.*` files and lazily prune the oldest `.webp` files whenever `cache_dir`
/// exceeds `max_files` or `max_bytes`. Returns the total number of files removed.
pub(crate) fn prune_icon_cache_dir(cache_dir: &Path, max_files: usize, max_bytes: u64) -> usize {
    let Ok(read_dir) = fs::read_dir(cache_dir) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;
    let mut icons: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total_bytes: u64 = 0;

    for entry in read_dir.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let mtime = meta.modified().ok();
        if is_orphan_temp_icon_file(&name, mtime, now) {
            if fs::remove_file(&path).is_ok() {
                removed += 1;
            }
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) == Some("webp") {
            let len = meta.len();
            total_bytes = total_bytes.saturating_add(len);
            icons.push((path, len, mtime.unwrap_or(SystemTime::UNIX_EPOCH)));
        }
    }

    if icons.len() <= max_files && total_bytes <= max_bytes {
        return removed;
    }

    icons.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    let mut remaining_files = icons.len();
    for (path, len, _) in icons {
        if remaining_files <= max_files && total_bytes <= max_bytes {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            removed += 1;
            remaining_files = remaining_files.saturating_sub(1);
            total_bytes = total_bytes.saturating_sub(len);
        }
    }
    removed
}

pub(crate) fn write_icon_bytes_atomic(
    cache_dir: &Path,
    icon_id: u32,
    bytes: &[u8],
) -> std::io::Result<()> {
    let final_path = cache_file_path(cache_dir, icon_id);
    atomic_write_bytes(&final_path, &format!("icon-{icon_id}"), bytes)
}

fn fetch_and_cache_icon(
    client: &reqwest::blocking::Client,
    cache_dir: &Path,
    icon_id: u32,
) -> Option<(egui::ColorImage, bool)> {
    if let Some(img) = load_icon_from_disk(cache_dir, icon_id) {
        return Some((img, false));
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
    let wrote_disk = match write_icon_bytes_atomic(cache_dir, icon_id, &bytes) {
        Ok(()) => true,
        Err(err) => {
            tracing::debug!(
                icon_id,
                cache_dir = %cache_dir.display(),
                error = %err,
                "failed to persist icon to disk cache"
            );
            false
        }
    };
    Some((img, wrote_disk))
}

fn build_http_client(timeout: Duration) -> Option<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(timeout)
        .user_agent(concat!("icexiv-craft-helper/", env!("CARGO_PKG_VERSION")))
        .build()
        .ok()
}

fn decode_icon_from_sqpack(reader: &SqPackReader, icon_id: u32) -> Option<egui::ColorImage> {
    let tex = reader.read_icon_rgba8(icon_id).ok()?;
    if tex.width == 0 || tex.height == 0 || tex.width > 512 || tex.height > 512 {
        return None;
    }
    Some(egui::ColorImage::from_rgba_unmultiplied(
        [tex.width as usize, tex.height as usize],
        &tex.rgba,
    ))
}

/// Non-blocking item icon cache storing decoded RGBA images in memory:
/// - When an `Arc<SqPackReader>` is attached, decodes local `060000` icons directly in background
///   (zero network I/O and zero disk cache writes).
/// - When no game directory is active (e.g. `--sim`), falls back to disk cache (`cache_dir`) / CDN.
pub struct ItemIconCache {
    cache_dir: PathBuf,
    network_enabled: bool,
    sqpack_reader: Arc<RwLock<Option<Arc<SqPackReader>>>>,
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
            sqpack_reader: Arc::new(RwLock::new(None)),
            decoded: HashMap::new(),
            pending: HashSet::new(),
            failed: HashMap::new(),
            req_tx: None,
            res_rx: None,
        }
    }

    /// Attach or replace the shared local [`SqPackReader`] for direct `060000` icon decoding.
    ///
    /// Immediately clears the `failed` cooldown map and re-queues previously failed icon IDs
    /// (plus any caller-supplied `visible_ids`) so offline/CDN failures recover immediately on
    /// SqPack hot activation.
    pub fn set_sqpack_reader(&mut self, reader: Arc<SqPackReader>, visible_ids: &[u32]) {
        if let Ok(mut guard) = self.sqpack_reader.write() {
            *guard = Some(reader);
        }
        let mut requeue: Vec<u32> = self.failed.keys().copied().collect();
        self.failed.clear();
        requeue.extend_from_slice(visible_ids);
        requeue.sort_unstable();
        requeue.dedup();
        for id in requeue {
            self.request_icon(id);
        }
    }

    /// Whether a local [`SqPackReader`] is currently attached.
    #[allow(dead_code)]
    pub fn has_sqpack_reader(&self) -> bool {
        self.sqpack_reader
            .read()
            .map(|g| g.is_some())
            .unwrap_or(false)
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
        let sqpack_slot = Arc::clone(&self.sqpack_reader);

        let _ = thread::Builder::new()
            .name("icexiv-icon-fetcher".to_string())
            .spawn(move || {
                let _ =
                    prune_icon_cache_dir(&cache_dir, MAX_CACHED_ICON_FILES, MAX_CACHED_ICON_BYTES);
                let mut client: Option<reqwest::blocking::Client> = None;
                let mut client_initialized = false;
                let mut writes_since_prune = 0usize;
                while let Ok(icon_id) = req_rx.recv() {
                    let active_sqpack = sqpack_slot.read().ok().and_then(|g| g.clone());
                    let result = if let Some(ref reader) = active_sqpack {
                        decode_icon_from_sqpack(reader, icon_id).map(Arc::new)
                    } else if let Some(img) = load_icon_from_disk(&cache_dir, icon_id) {
                        Some(Arc::new(img))
                    } else if network_enabled {
                        if !client_initialized {
                            client_initialized = true;
                            client = build_http_client(Duration::from_secs(6));
                        }
                        client.as_ref().and_then(|http| {
                            fetch_and_cache_icon(http, &cache_dir, icon_id).map(|(img, wrote)| {
                                if wrote {
                                    writes_since_prune += 1;
                                    if writes_since_prune >= PRUNE_EVERY_N_WRITES {
                                        writes_since_prune = 0;
                                        let _ = prune_icon_cache_dir(
                                            &cache_dir,
                                            MAX_CACHED_ICON_FILES,
                                            MAX_CACHED_ICON_BYTES,
                                        );
                                    }
                                }
                                Arc::new(img)
                            })
                        })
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
        let active_sqpack = self.sqpack_reader.read().ok().and_then(|g| g.clone());
        let client = if active_sqpack.is_none() && self.network_enabled {
            build_http_client(Duration::from_secs(4))
        } else {
            None
        };
        for &icon_id in icon_ids {
            if icon_id == 0 || self.decoded.contains_key(&icon_id) {
                continue;
            }
            if let Some(ref reader) = active_sqpack {
                if let Some(img) = decode_icon_from_sqpack(reader, icon_id) {
                    self.decoded.insert(icon_id, Arc::new(img));
                    self.pending.remove(&icon_id);
                    self.failed.remove(&icon_id);
                }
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
                && let Some((img, _wrote)) = fetch_and_cache_icon(http, &self.cache_dir, icon_id)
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

    #[test]
    fn icon_cache_prunes_oldest_files_by_count_bytes_and_sweeps_orphan_temps() {
        let dir = std::env::temp_dir().join(format!(
            "icexiv_craft_icon_cache_prune_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create icon cache test dir");

        // Orphaned temp files from another PID (both legacy `.webp.tmp.<pid>` and new `.icon-...`)
        let dead_pid = std::process::id().wrapping_add(100_000);
        let legacy_orphan = dir.join(format!("1001.webp.tmp.{dead_pid}"));
        let new_orphan = dir.join(format!(".icon-1002.tmp.{dead_pid}.deadbeef.1"));
        fs::write(&legacy_orphan, b"partial-legacy").expect("write legacy orphan");
        fs::write(&new_orphan, b"partial-new").expect("write new orphan");

        // Write 5 `.webp` files with distinct timestamps (staggered slightly for deterministic ordering)
        for idx in 1u32..=5 {
            let payload = vec![idx as u8; 100];
            write_icon_bytes_atomic(&dir, idx, &payload).expect("atomic icon write");
            thread::sleep(Duration::from_millis(15));
        }

        // Atomic write must not leave any stray `.tmp.` files behind
        let stray_temps: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                name.contains(".tmp.") && !name.contains(&dead_pid.to_string())
            })
            .collect();
        assert!(
            stray_temps.is_empty(),
            "unexpected stray temp files: {stray_temps:?}"
        );

        // Prune to max 3 files: sweeps both orphans + evicts oldest 2 icons (1.webp, 2.webp)
        let removed_count = prune_icon_cache_dir(&dir, 3, 10 * 1024);
        assert_eq!(removed_count, 4);
        assert!(!legacy_orphan.exists());
        assert!(!new_orphan.exists());
        assert!(!cache_file_path(&dir, 1).exists());
        assert!(!cache_file_path(&dir, 2).exists());
        assert!(cache_file_path(&dir, 3).exists());
        assert!(cache_file_path(&dir, 4).exists());
        assert!(cache_file_path(&dir, 5).exists());

        // Prune by byte budget (150 bytes with 100-byte files -> only newest 1 file survives)
        let removed_bytes = prune_icon_cache_dir(&dir, 100, 150);
        assert_eq!(removed_bytes, 2);
        assert!(!cache_file_path(&dir, 3).exists());
        assert!(!cache_file_path(&dir, 4).exists());
        assert!(cache_file_path(&dir, 5).exists());

        // Dropping an unpersisted AtomicTempFile cleans up its temp file immediately
        {
            let mut tmp = crate::atomic_io::AtomicTempFile::new_in(&dir, "icon-drop-test")
                .expect("create temp");
            tmp.write_all(b"aborted").expect("write temp");
        }
        let leftover_drop_temps: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains("icon-drop-test"))
            .collect();
        assert!(
            leftover_drop_temps.is_empty(),
            "dropped AtomicTempFile must remove its temporary file"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sqpack_hot_activation_clears_failed_cooldowns_and_decodes_local_icons_when_env_set() {
        let Some(sqpack_dir) = std::env::var_os("ICEXIV_FFXIV_SQPACK_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
        else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "icexiv_craft_icon_cache_sqpack_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut cache = ItemIconCache::with_dir(dir.clone(), false);

        // Pre-populate failed cooldown as if offline before game directory was activated
        cache.request_icon(1953);
        let deadline = Instant::now() + Duration::from_secs(1);
        while cache.is_pending(1953) && Instant::now() < deadline {
            cache.poll();
            thread::sleep(Duration::from_millis(5));
        }
        assert!(cache.is_in_failure_cooldown(1953, Instant::now()));

        // Hot-activate real local SqPack: must clear failed cooldown and decode 1953 + visible 22614
        let reader = Arc::new(SqPackReader::open(&sqpack_dir).expect("open real SqPack"));
        cache.set_sqpack_reader(reader, &[22614]);
        assert!(!cache.is_in_failure_cooldown(1953, Instant::now()));

        let deadline = Instant::now() + Duration::from_secs(3);
        while (cache.get_decoded(1953).is_none() || cache.get_decoded(22614).is_none())
            && Instant::now() < deadline
        {
            cache.poll();
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            cache.get_decoded(1953).is_some(),
            "1953 must decode from SqPack"
        );
        assert!(
            cache.get_decoded(22614).is_some(),
            "22614 must decode from SqPack"
        );
        assert!(
            !cache_file_path(&dir, 1953).exists(),
            "SqPack icons must not write CDN webp cache"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
