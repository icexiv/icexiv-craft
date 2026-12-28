//! Pure-std atomic file writing helpers (`create_new` unique temp file in target directory,
//! `File::sync_all()`, automatic cleanup on drop/error, and Windows sharing-violation retry).

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Default retry count for Windows antivirus / indexer sharing-violation errors on rename.
pub const DEFAULT_PERSIST_ATTEMPTS: usize = 5;

/// Default backoff delay between persist retry attempts.
pub const DEFAULT_PERSIST_BACKOFF: Duration = Duration::from_millis(25);

/// Returns `true` for transient OS I/O errors commonly caused on Windows by real-time AV,
/// search indexing, or cloud-sync holding a brief handle on a file (`ERROR_ACCESS_DENIED = 5`,
/// `ERROR_SHARING_VIOLATION = 32`, `ERROR_LOCK_VIOLATION = 33`).
pub fn is_retryable_io_error(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::PermissionDenied | io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
    ) {
        return true;
    }
    matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

/// Unique temporary file created in the same directory as the destination target.
///
/// Automatically deletes the temporary file on [`Drop`] unless [`Self::persist_with_retry`]
/// succeeds, preventing orphaned `.tmp` files on error or panic.
pub struct AtomicTempFile {
    file: Option<File>,
    path: PathBuf,
    synced: bool,
    persisted: bool,
}

impl AtomicTempFile {
    /// Create a new uniquely named temporary file inside `dir` using `O_EXCL` (`create_new`).
    pub fn new_in(dir: &Path, prefix: &str) -> io::Result<Self> {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let safe_prefix: String = prefix
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let safe_prefix = if safe_prefix.is_empty() {
            "tmp"
        } else {
            safe_prefix.as_str()
        };

        for _ in 0..64 {
            let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let filename = format!(".{safe_prefix}.tmp.{pid}.{nanos:x}.{seq}");
            let candidate = dir.join(filename);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    return Ok(Self {
                        file: Some(file),
                        path: candidate,
                        synced: false,
                        persisted: false,
                    });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }

        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "failed to allocate unique temp file in {} after 64 attempts",
                dir.display()
            ),
        ))
    }

    pub fn as_file_mut(&mut self) -> io::Result<&mut File> {
        self.synced = false;
        self.file
            .as_mut()
            .ok_or_else(|| io::Error::other("atomic temp file handle already closed"))
    }

    pub fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        let file = self.as_file_mut()?;
        file.write_all(bytes)?;
        file.flush()
    }

    /// Flush file contents and metadata to durable storage (`fsync` / `FlushFileBuffers`).
    pub fn sync_all(&mut self) -> io::Result<()> {
        if let Some(file) = self.file.as_mut() {
            file.flush()?;
            file.sync_all()?;
            self.synced = true;
            Ok(())
        } else {
            Err(io::Error::other("atomic temp file handle already closed"))
        }
    }

    /// Sync (if not already synced), close the open handle, and atomically rename onto `target`
    /// with bounded retry backoff for transient Windows sharing/permission errors.
    pub fn persist_with_retry(
        mut self,
        target: &Path,
        max_attempts: usize,
        backoff: Duration,
    ) -> io::Result<()> {
        if let Some(mut file) = self.file.take() {
            file.flush()?;
            if !self.synced {
                file.sync_all()?;
                self.synced = true;
            }
            drop(file);
        }

        let attempts = max_attempts.max(1);
        for attempt in 0..attempts {
            match fs::rename(&self.path, target) {
                Ok(()) => {
                    self.persisted = true;
                    return Ok(());
                }
                Err(err) if is_retryable_io_error(&err) && attempt + 1 < attempts => {
                    thread::sleep(backoff);
                }
                Err(err) => return Err(err),
            }
        }

        unreachable!("persist_with_retry loop always returns on final attempt")
    }
}

impl Drop for AtomicTempFile {
    fn drop(&mut self) {
        if !self.persisted {
            let _ = self.file.take();
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Atomically write `bytes` to `target` using a same-directory unique temp file, `sync_all()`,
/// and Windows-safe retry backoff on rename.
pub fn atomic_write_bytes(target: &Path, prefix: &str, bytes: &[u8]) -> io::Result<()> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = AtomicTempFile::new_in(parent, prefix)?;
    tmp.write_all(bytes)?;
    tmp.sync_all()?;
    tmp.persist_with_retry(target, DEFAULT_PERSIST_ATTEMPTS, DEFAULT_PERSIST_BACKOFF)
}
