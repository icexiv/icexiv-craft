//! Event-driven directory watcher for FFXIV `.DAT` and `FFXIV.cfg` hot-reload.
//!
//! Watches ONLY the two target directories (`<config_dir>` and `<character_dir>`)
//! non-recursively via `notify::RecommendedWatcher` (Linux `inotify`, Windows
//! `ReadDirectoryChangesW`, macOS `FSEvents`), filters strictly to the tracked
//! filename whitelist, and coalesces burst writes with a pure-std `recv_timeout`
//! trailing-edge debounce loop (zero periodic wakeups when idle).

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use notify::event::{AccessKind, AccessMode, MetadataKind, ModifyKind};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};

/// Default trailing-edge debounce window after the last relevant filesystem event.
pub const DEFAULT_DEBOUNCE_DURATION: Duration = Duration::from_millis(200);

/// Default maximum wait cap from the first dirty event to prevent starvation under continuous writes.
pub const DEFAULT_MAX_WAIT_DURATION: Duration = Duration::from_millis(1_000);

/// Lightweight fallback polling interval used ONLY when the OS filesystem watcher fails to initialize.
pub const FALLBACK_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Tracked configuration files under `<config_dir>` (matched ASCII case-insensitively).
pub const WATCHED_CONFIG_FILES: &[&str] = &["FFXIV.cfg"];

/// Tracked character `.DAT` files under `<character_dir>` (matched ASCII case-insensitively).
pub const WATCHED_CHARACTER_FILES: &[&str] = &[
    "COMMON.DAT",
    "CONTROL0.DAT",
    "CONTROL1.DAT",
    "HOTBAR.DAT",
    "KEYBIND.DAT",
    "ADDON.DAT",
    "GEARSET.DAT",
];

/// Directory + filename whitelist filter for [`DatFileWatcher`].
#[derive(Debug, Clone)]
pub(crate) struct WatchFilter {
    config_dir: PathBuf,
    config_dir_canon: Option<PathBuf>,
    character_dir: PathBuf,
    character_dir_canon: Option<PathBuf>,
}

impl WatchFilter {
    pub(crate) fn new(config_dir: PathBuf, character_dir: PathBuf) -> Self {
        let config_dir_canon = std::fs::canonicalize(&config_dir).ok();
        let character_dir_canon = std::fs::canonicalize(&character_dir).ok();
        Self {
            config_dir,
            config_dir_canon,
            character_dir,
            character_dir_canon,
        }
    }

    pub(crate) fn matches_event(&self, event: &Event) -> bool {
        // Windows ReadDirectoryChangesW buffer overflow / backend rescan notice:
        // always trigger a debounced reload even if `paths` is empty.
        if event.need_rescan() {
            return true;
        }
        if !is_relevant_event_kind(event.kind) {
            return false;
        }
        event.paths.iter().any(|path| self.matches_path(path))
    }

    fn matches_path(&self, path: &Path) -> bool {
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        let parent = path.parent();
        let has_parent = parent.is_some_and(|p| !p.as_os_str().is_empty());

        if WATCHED_CONFIG_FILES
            .iter()
            .any(|expected| file_name.eq_ignore_ascii_case(expected))
        {
            if !has_parent {
                return true;
            }
            if let Some(p) = parent
                && dir_matches(p, &self.config_dir, self.config_dir_canon.as_deref())
            {
                return true;
            }
        }

        if WATCHED_CHARACTER_FILES
            .iter()
            .any(|expected| file_name.eq_ignore_ascii_case(expected))
        {
            if !has_parent {
                return true;
            }
            if let Some(p) = parent
                && dir_matches(p, &self.character_dir, self.character_dir_canon.as_deref())
            {
                return true;
            }
        }

        false
    }
}

pub(crate) fn is_relevant_event_kind(kind: EventKind) -> bool {
    match kind {
        EventKind::Create(_) | EventKind::Remove(_) => true,
        // Ignore pure atime updates so our own read-only reloads never self-trigger.
        EventKind::Modify(ModifyKind::Metadata(MetadataKind::AccessTime)) => false,
        EventKind::Modify(_) => true,
        // Linux inotify IN_CLOSE_WRITE signals a writer flushed and closed the file.
        EventKind::Access(AccessKind::Close(AccessMode::Write)) => true,
        _ => false,
    }
}

fn dir_matches(event_parent: &Path, target: &Path, target_canon: Option<&Path>) -> bool {
    if path_eq_platform(event_parent, target) {
        return true;
    }
    if let Some(canon) = target_canon
        && path_eq_platform(event_parent, canon)
    {
        return true;
    }
    false
}

#[cfg(target_os = "windows")]
fn path_eq_platform(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    let norm = |p: &Path| {
        let s = p.to_string_lossy();
        s.strip_prefix(r"\\?\")
            .unwrap_or(&s)
            .trim_end_matches(['\\', '/'])
            .to_ascii_lowercase()
    };
    norm(a) == norm(b)
}

#[cfg(not(target_os = "windows"))]
fn path_eq_platform(a: &Path, b: &Path) -> bool {
    a == b
}

/// Pure-std `recv_timeout` trailing-edge debounce state machine.
///
/// - When idle (`deadline == None`), blocks completely in `rx.recv()` (0 CPU, 0 wakeups).
/// - On any whitelisted event or `event.need_rescan()`, schedules
///   `deadline = min(now + debounce, first_dirty_at + max_wait)`.
/// - Ignores non-whitelisted files immediately without setting or extending `deadline`.
/// - When `deadline` expires, clears debounce state and invokes `on_dirty()`.
/// - Exits cleanly as soon as the sender channel disconnects.
pub(crate) fn run_debounce_loop<F>(
    rx: Receiver<notify::Result<Event>>,
    filter: WatchFilter,
    debounce: Duration,
    max_wait: Duration,
    mut on_dirty: F,
) where
    F: FnMut(),
{
    let mut deadline: Option<Instant> = None;
    let mut first_dirty_at: Option<Instant> = None;

    loop {
        let recv_res = match deadline {
            None => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some(dl) => match dl.checked_duration_since(Instant::now()) {
                Some(rem) if !rem.is_zero() => rx.recv_timeout(rem),
                _ => Err(RecvTimeoutError::Timeout),
            },
        };

        match recv_res {
            Ok(Ok(event)) => {
                if filter.matches_event(&event) {
                    let now = Instant::now();
                    let first = *first_dirty_at.get_or_insert(now);
                    let next = (now + debounce).min(first + max_wait);
                    deadline = Some(next);
                }
            }
            Ok(Err(_err)) => {
                // Backend error (e.g. queue overflow); stay alive and wait for subsequent events or rescan.
            }
            Err(RecvTimeoutError::Timeout) => {
                deadline = None;
                first_dirty_at = None;
                on_dirty();
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
}

/// Event-driven directory watcher for `<config_dir>` (`FFXIV.cfg`) and `<character_dir>` (tracked `.DAT` files).
///
/// Dropping `DatFileWatcher` drops the underlying OS watcher first (releasing directory handles immediately)
/// and joins its debounce thread cleanly so no background resources leak on character switch or stop/pause.
pub struct DatFileWatcher {
    watcher: Option<RecommendedWatcher>,
    debounce_thread: Option<JoinHandle<()>>,
    fallback_mode: bool,
    fallback_reason: Option<String>,
    last_fallback_poll: Instant,
}

impl DatFileWatcher {
    /// Starts watching `config_dir` and `character_dir` with default timings (`200ms` debounce / `1000ms` max wait).
    ///
    /// If OS watcher creation or directory registration fails (e.g. restricted sandbox,
    /// exhausted inotify watches, or unsupported filesystem), degrades gracefully to a
    /// lightweight fallback timer without panicking or blocking startup.
    pub fn start<F>(config_dir: PathBuf, character_dir: PathBuf, on_dirty: F) -> Self
    where
        F: FnMut() + Send + 'static,
    {
        Self::start_with_timings(
            config_dir,
            character_dir,
            DEFAULT_DEBOUNCE_DURATION,
            DEFAULT_MAX_WAIT_DURATION,
            on_dirty,
        )
    }

    /// Starts watching `config_dir` and `character_dir` with custom debounce / max-wait durations.
    pub fn start_with_timings<F>(
        config_dir: PathBuf,
        character_dir: PathBuf,
        debounce: Duration,
        max_wait: Duration,
        on_dirty: F,
    ) -> Self
    where
        F: FnMut() + Send + 'static,
    {
        match Self::try_start_os_watcher(config_dir, character_dir, debounce, max_wait, on_dirty) {
            Ok(w) => w,
            Err(reason) => Self {
                watcher: None,
                debounce_thread: None,
                fallback_mode: true,
                fallback_reason: Some(reason),
                last_fallback_poll: Instant::now(),
            },
        }
    }

    fn try_start_os_watcher<F>(
        config_dir: PathBuf,
        character_dir: PathBuf,
        debounce: Duration,
        max_wait: Duration,
        on_dirty: F,
    ) -> Result<Self, String>
    where
        F: FnMut() + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<notify::Result<Event>>();
        let mut watcher = notify::recommended_watcher(move |res| {
            let _ = tx.send(res);
        })
        .map_err(|e| format!("failed to create OS watcher: {e}"))?;

        watcher
            .watch(&config_dir, RecursiveMode::NonRecursive)
            .map_err(|e| format!("failed to watch config_dir ({}): {e}", config_dir.display()))?;

        if !path_eq_platform(&config_dir, &character_dir) {
            watcher
                .watch(&character_dir, RecursiveMode::NonRecursive)
                .map_err(|e| {
                    format!(
                        "failed to watch character_dir ({}): {e}",
                        character_dir.display()
                    )
                })?;
        }

        let filter = WatchFilter::new(config_dir, character_dir);
        let debounce_thread = thread::Builder::new()
            .name("ffprofile-dat-watcher".to_string())
            .spawn(move || {
                run_debounce_loop(rx, filter, debounce, max_wait, on_dirty);
            })
            .map_err(|e| format!("failed to spawn debounce thread: {e}"))?;

        Ok(Self {
            watcher: Some(watcher),
            debounce_thread: Some(debounce_thread),
            fallback_mode: false,
            fallback_reason: None,
            last_fallback_poll: Instant::now(),
        })
    }

    /// Returns `true` when backed by an active OS filesystem watcher (event-driven, zero periodic polling).
    pub const fn is_event_driven(&self) -> bool {
        !self.fallback_mode
    }

    /// Returns the initialization error if degraded to lightweight fallback polling.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Lightweight fallback timer check used ONLY when OS watcher creation failed.
    /// Always returns `false` in normal event-driven mode.
    pub fn poll_fallback_due(&mut self) -> bool {
        if !self.fallback_mode {
            return false;
        }
        let now = Instant::now();
        if now.duration_since(self.last_fallback_poll) >= FALLBACK_POLL_INTERVAL {
            self.last_fallback_poll = now;
            true
        } else {
            false
        }
    }
}

impl Drop for DatFileWatcher {
    fn drop(&mut self) {
        // Drop the OS watcher first so directory handles are released immediately
        // and the event channel closes, unblocking `rx.recv()` in the debounce thread.
        self.watcher.take();
        if let Some(handle) = self.debounce_thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use notify::event::{CreateKind, DataChange, Flag};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};

    fn test_filter() -> WatchFilter {
        WatchFilter::new(
            PathBuf::from("/ffxiv_cfg"),
            PathBuf::from("/ffxiv_cfg/FFXIV_CHR0040000000000001"),
        )
    }

    fn make_event(kind: EventKind, path: &str) -> Event {
        Event::new(kind).add_path(PathBuf::from(path))
    }

    #[test]
    fn debounce_coalesces_rapid_create_write_and_multi_dat_events_into_one_callback() {
        let (tx, rx) = mpsc::channel();
        let fired = Arc::new(AtomicUsize::new(0));
        let fired_bg = Arc::clone(&fired);

        let handle = thread::spawn(move || {
            run_debounce_loop(
                rx,
                test_filter(),
                Duration::from_millis(30),
                Duration::from_millis(200),
                move || {
                    fired_bg.fetch_add(1, Ordering::SeqCst);
                },
            );
        });

        // Simulate FFXIV burst: CreateFileW + multiple WriteFile + multiple .DAT + lowercase ffxiv.cfg
        let events = [
            make_event(
                EventKind::Create(CreateKind::File),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/COMMON.DAT",
            ),
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/COMMON.DAT",
            ),
            make_event(
                EventKind::Access(AccessKind::Close(AccessMode::Write)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/COMMON.DAT",
            ),
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/control0.dat",
            ),
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/HOTBAR.DAT",
            ),
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/gearset.dat",
            ),
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/ffxiv.cfg",
            ),
        ];

        for ev in events {
            tx.send(Ok(ev)).unwrap();
            thread::sleep(Duration::from_millis(5));
        }

        // Wait past the 30ms trailing edge
        thread::sleep(Duration::from_millis(80));
        drop(tx);
        handle.join().unwrap();

        assert_eq!(
            fired.load(Ordering::SeqCst),
            1,
            "rapid multi-file burst must coalesce into exactly 1 callback"
        );
    }

    #[test]
    fn non_whitelisted_files_and_read_access_produce_zero_callbacks() {
        let (tx, rx) = mpsc::channel();
        let fired = Arc::new(AtomicUsize::new(0));
        let fired_bg = Arc::clone(&fired);

        let handle = thread::spawn(move || {
            run_debounce_loop(
                rx,
                test_filter(),
                Duration::from_millis(15),
                Duration::from_millis(80),
                move || {
                    fired_bg.fetch_add(1, Ordering::SeqCst);
                },
            );
        });

        let ignored = [
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/UISAVE.DAT",
            ),
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/MACRO.DAT",
            ),
            make_event(
                EventKind::Create(CreateKind::File),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/chat.log",
            ),
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/log/00000000.log",
            ),
            // Wrong directory for COMMON.DAT (in config_dir instead of character_dir)
            make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/COMMON.DAT",
            ),
            // Pure read access / atime on whitelisted file must NOT trigger reload
            make_event(
                EventKind::Access(AccessKind::Open(AccessMode::Read)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/COMMON.DAT",
            ),
            make_event(
                EventKind::Access(AccessKind::Close(AccessMode::Read)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/COMMON.DAT",
            ),
            make_event(
                EventKind::Modify(ModifyKind::Metadata(MetadataKind::AccessTime)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/COMMON.DAT",
            ),
        ];

        for ev in ignored {
            tx.send(Ok(ev)).unwrap();
        }

        thread::sleep(Duration::from_millis(60));
        drop(tx);
        handle.join().unwrap();

        assert_eq!(
            fired.load(Ordering::SeqCst),
            0,
            "non-whitelisted files and read-only access events must produce 0 callbacks"
        );
    }

    #[test]
    fn max_wait_cap_prevents_starvation_under_continuous_writes() {
        let (tx, rx) = mpsc::channel();
        let fired = Arc::new(AtomicUsize::new(0));
        let fired_bg = Arc::clone(&fired);

        let handle = thread::spawn(move || {
            run_debounce_loop(
                rx,
                test_filter(),
                Duration::from_millis(45),
                Duration::from_millis(90),
                move || {
                    fired_bg.fetch_add(1, Ordering::SeqCst);
                },
            );
        });

        // Send a whitelisted write every 15ms (< 45ms debounce) for ~240ms (> 2 * 90ms max_wait).
        // Without max_wait, debounce would reset forever and fire 0 times until writes stop.
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(240) {
            tx.send(Ok(make_event(
                EventKind::Modify(ModifyKind::Data(DataChange::Content)),
                "/ffxiv_cfg/FFXIV_CHR0040000000000001/HOTBAR.DAT",
            )))
            .unwrap();
            thread::sleep(Duration::from_millis(15));
        }

        let count_during_writes = fired.load(Ordering::SeqCst);
        assert!(
            count_during_writes >= 2,
            "max_wait cap must fire during continuous writes (got {count_during_writes})"
        );

        drop(tx);
        handle.join().unwrap();
    }

    #[test]
    fn need_rescan_event_triggers_reload_even_without_paths() {
        let (tx, rx) = mpsc::channel();
        let fired = Arc::new(AtomicUsize::new(0));
        let fired_bg = Arc::clone(&fired);

        let handle = thread::spawn(move || {
            run_debounce_loop(
                rx,
                test_filter(),
                Duration::from_millis(20),
                Duration::from_millis(100),
                move || {
                    fired_bg.fetch_add(1, Ordering::SeqCst);
                },
            );
        });

        let mut rescan = Event::new(EventKind::Any);
        rescan.attrs.set_flag(Flag::Rescan);
        assert!(rescan.need_rescan());
        tx.send(Ok(rescan)).unwrap();

        thread::sleep(Duration::from_millis(60));
        drop(tx);
        handle.join().unwrap();

        assert_eq!(
            fired.load(Ordering::SeqCst),
            1,
            "event.need_rescan() must trigger reload callback"
        );
    }

    #[test]
    fn missing_directories_degrade_gracefully_to_fallback_without_panic() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing_cfg = tmp.path().join("does_not_exist");
        let missing_chr = missing_cfg.join("FFXIV_CHR0040000000000001");

        let mut watcher = DatFileWatcher::start(missing_cfg, missing_chr, || {});
        assert!(!watcher.is_event_driven());
        assert!(watcher.fallback_reason().is_some());
        assert!(!watcher.poll_fallback_due());
    }

    #[test]
    fn real_tempdir_watcher_detects_dat_and_ignores_unrelated_files() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let config_dir = tmp.path().to_path_buf();
        let char_dir = config_dir.join("FFXIV_CHR0040000000000099");
        std::fs::create_dir_all(&char_dir).expect("create char dir");
        std::fs::write(config_dir.join("FFXIV.cfg"), "ScreenWidth\t1920\n").expect("write cfg");
        std::fs::write(char_dir.join("CONTROL0.DAT"), "HotbarDisp\t3\n").expect("write control0");

        let signal = Arc::new((Mutex::new(0usize), Condvar::new()));
        let signal_bg = Arc::clone(&signal);

        let watcher = DatFileWatcher::start_with_timings(
            config_dir.clone(),
            char_dir.clone(),
            Duration::from_millis(40),
            Duration::from_millis(200),
            move || {
                let (lock, cvar) = &*signal_bg;
                let mut count = lock.lock().unwrap();
                *count += 1;
                cvar.notify_all();
            },
        );
        assert!(
            watcher.is_event_driven(),
            "tempdir OS watcher should be active: {:?}",
            watcher.fallback_reason()
        );

        // 1. Write non-whitelisted files -> must NOT trigger callback.
        std::fs::write(char_dir.join("UISAVE.DAT"), b"ignored").expect("write uisave");
        std::fs::write(char_dir.join("MACRO.DAT"), b"ignored").expect("write macro");
        thread::sleep(Duration::from_millis(120));
        assert_eq!(
            *signal.0.lock().unwrap(),
            0,
            "non-whitelisted writes must not wake watcher"
        );

        // 2. Write whitelisted CONTROL0.DAT -> must wake callback promptly.
        std::fs::write(char_dir.join("CONTROL0.DAT"), "HotbarDisp\t895\n")
            .expect("update control0");

        let (lock, cvar) = &*signal;
        let guard = lock.lock().unwrap();
        let (guard, timeout) = cvar
            .wait_timeout_while(guard, Duration::from_secs(2), |c| *c == 0)
            .unwrap();
        assert!(
            !timeout.timed_out() && *guard >= 1,
            "CONTROL0.DAT modification must trigger real OS watcher callback"
        );
        let count_after_ctrl0 = *guard;
        drop(guard);

        // 3. Write whitelisted GEARSET.DAT -> must wake callback promptly.
        std::fs::write(
            char_dir.join("GEARSET.DAT"),
            crate::gearset::GearsetData::default().to_bytes(),
        )
        .expect("update gearset");
        let guard = lock.lock().unwrap();
        let (guard, timeout) = cvar
            .wait_timeout_while(guard, Duration::from_secs(2), |c| *c <= count_after_ctrl0)
            .unwrap();
        assert!(
            !timeout.timed_out() && *guard > count_after_ctrl0,
            "GEARSET.DAT modification must trigger real OS watcher callback"
        );
        let count_after_gearset = *guard;
        drop(guard);

        // 4. Write whitelisted FFXIV.cfg -> must wake callback again.
        std::fs::write(config_dir.join("FFXIV.cfg"), "ScreenWidth\t2560\n").expect("update cfg");
        let guard = lock.lock().unwrap();
        let (guard, timeout) = cvar
            .wait_timeout_while(guard, Duration::from_secs(2), |c| *c <= count_after_gearset)
            .unwrap();
        assert!(
            !timeout.timed_out() && *guard > count_after_gearset,
            "FFXIV.cfg modification must trigger real OS watcher callback"
        );
        drop(guard);

        // 5. Dropping watcher must exit its thread cleanly without blocking.
        drop(watcher);
    }
}
