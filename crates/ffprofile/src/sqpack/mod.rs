//! Unified synchronous FFXIV local SqPack resource access layer.
//!
//! Provides:
//! - [`resolve_sqpack_dir`]: single canonical `game/sqpack` resolver validating `<sqpack>/ffxiv`.
//! - [`SqPackReader`]: synchronous, lock-free positioned-I/O SqPack reader built on
//!   persistent `Arc<File>` handles (`read_exact_at` on Unix, `seek_read` on Windows)
//!   with a shared 32 MiB index cache and zero async-runtime dependency.
//! - [`LazyFontAtlas`]: on-demand `.fdt` + `font*.tex` / `font_chn_*.tex` glyph atlas.

mod font_atlas;

use std::collections::HashMap;
use std::fs::File;
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll, Waker};

use icexiv_data::fdt::{self, Fdt};
use icexiv_data::sqpack::{PackSource, ReadAt, SqPack};
use icexiv_data::tex::Tex;
use thiserror::Error;

pub use font_atlas::{FontAtlasLayout, GlyphBitmap, LazyFontAtlas};

/// Default shared SqPack index cache budget (32 MiB).
pub const DEFAULT_INDEX_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Default per-resource extraction byte limit (32 MiB).
pub const DEFAULT_MAX_READ_BYTES: usize = 32 * 1024 * 1024;

/// Default decoded RGBA8 texture output byte limit (32 MiB).
pub const DEFAULT_MAX_TEX_DECODE_BYTES: usize = 32 * 1024 * 1024;

/// Decoded RGBA8 texture mip returned by [`SqPackReader::read_tex_rgba8`] and
/// [`SqPackReader::read_icon_rgba8`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Errors produced by [`SqPackReader`] and [`LazyFontAtlas`].
#[derive(Debug, Error)]
pub enum SqPackError {
    #[error("invalid or missing sqpack directory: {0}")]
    MissingSqpackDir(PathBuf),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid icon id: {0}")]
    InvalidIconId(u32),
    #[error("failed to read SqPack resource `{resource}`: {message}")]
    Read { resource: String, message: String },
    #[error("failed to decode TEX `{resource}`: {message}")]
    Tex { resource: String, message: String },
    #[error("failed to parse FDT `{resource}`: {message}")]
    Fdt { resource: String, message: String },
}

/// Strip surrounding whitespace and paired quotes (e.g. Windows Explorer "Copy as path").
fn sanitize_dir_path(dir: &Path) -> PathBuf {
    let Some(raw) = dir.to_str() else {
        return dir.to_path_buf();
    };
    let mut s = raw.trim();
    loop {
        let stripped = s
            .strip_prefix('"')
            .and_then(|inner| inner.strip_suffix('"'))
            .or_else(|| {
                s.strip_prefix('\'')
                    .and_then(|inner| inner.strip_suffix('\''))
            })
            .map(str::trim);
        match stripped {
            Some(next) if next != s => s = next,
            _ => break,
        }
    }
    if s.is_empty() {
        dir.to_path_buf()
    } else {
        PathBuf::from(s)
    }
}

/// Single canonical resolver from a candidate FFXIV installation root, `game/` directory,
/// or `sqpack/` directory to a validated `<sqpack>` directory containing `<sqpack>/ffxiv`.
pub fn resolve_sqpack_dir(dir: &Path) -> Option<PathBuf> {
    let clean = sanitize_dir_path(dir);
    let candidates = [
        clean.join("game").join("sqpack"),
        clean.join("sqpack"),
        clean,
    ];
    candidates
        .into_iter()
        .find(|cand| cand.is_dir() && cand.join("ffxiv").is_dir())
}

/// Build the canonical FFXIV SqPack resource path for an icon ID.
pub fn icon_tex_path(icon_id: u32, high_res: bool) -> String {
    let folder = (icon_id / 1000) * 1000;
    if high_res {
        format!("ui/icon/{folder:06}/{icon_id:06}_hr1.tex")
    } else {
        format!("ui/icon/{folder:06}/{icon_id:06}.tex")
    }
}

/// Apply `_hr1.tex` suffix to a `.tex` resource path when `high_res` is true.
fn with_tex_hr_suffix(path: &str, high_res: bool) -> String {
    if !high_res {
        return path.to_string();
    }
    if path.ends_with("_hr1.tex") {
        path.to_string()
    } else if let Some(stem) = path.strip_suffix(".tex") {
        format!("{stem}_hr1.tex")
    } else {
        format!("{path}_hr1.tex")
    }
}

/// Resolve an `.uld` `ashd0101` asset path with FFXIV's exact 7-bit `theme_flag` bitmask
/// redirection (`%simg%02d/%s`, verified at `ffxiv_dx11.exe@0x140668e31`).
pub fn resolve_themed_uld_tex_path(
    base_path: &str,
    theme_flag: u32,
    theme_id: u8,
    high_res: bool,
) -> String {
    let redirected =
        if theme_id > 0 && theme_id <= 7 && (theme_flag & (1u32 << (theme_id - 1))) != 0 {
            if let Some((dir, file)) = base_path.rsplit_once('/') {
                format!("{dir}/img{theme_id:02}/{file}")
            } else {
                format!("img{theme_id:02}/{base_path}")
            }
        } else {
            base_path.to_string()
        };
    with_tex_hr_suffix(&redirected, high_res)
}

/// Build an `ui/uld/` texture path from a texture stem (e.g. `"Synthesis"` or `"WindowA_Line"`).
pub fn uld_tex_path(stem: &str, theme_id: u8, high_res: bool) -> String {
    let base = format!("ui/uld/{stem}.tex");
    let flag = if theme_id > 0 && theme_id <= 7 {
        1u32 << (theme_id - 1)
    } else {
        0
    };
    resolve_themed_uld_tex_path(&base, flag, theme_id, high_res)
}

/// Read `<game>/ffxivgame.ver` adjacent to `sqpack_dir`, falling back to `"local-sqpack"`.
pub fn read_game_version(sqpack_dir: &Path) -> String {
    if let Some(game_dir) = sqpack_dir.parent()
        && let Ok(ver) = std::fs::read_to_string(game_dir.join("ffxivgame.ver"))
    {
        let trimmed = ver.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    "local-sqpack".to_string()
}

/// Poll an immediately-ready future backed by [`SyncLocalPackSource`] without any async runtime.
pub fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let mut pinned = pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match pinned.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => unreachable!("SyncLocalPackSource futures always resolve immediately"),
    }
}

fn is_valid_container_name(name: &str) -> bool {
    !name.is_empty()
        && name.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        })
}

/// An opened local SqPack container backed by a persistent `Arc<File>` handle for
/// lock-free positioned random I/O.
#[derive(Clone, Debug)]
pub struct SyncLocalFile {
    file: Arc<File>,
    size: u64,
}

impl ReadAt for SyncLocalFile {
    type Error = io::Error;

    fn len(&self) -> u64 {
        self.size
    }

    async fn read_at(&self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        let count = u64::try_from(length)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "length overflow"))?;
        if offset.checked_add(count).is_none_or(|end| end > self.size) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read exceeds container length",
            ));
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(length).map_err(io::Error::other)?;
        buf.resize(length, 0);
        if length > 0 {
            positioned_read_exact(&self.file, &mut buf, offset)?;
        }
        Ok(buf)
    }
}

#[cfg(unix)]
fn positioned_read_exact(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn positioned_read_exact(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
            Ok(n) => {
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "offset overflow")
                })?;
                buf = &mut buf[n..];
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn positioned_read_exact(_file: &File, _buf: &mut [u8], _offset: u64) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "local SqPack reads require Unix or Windows positioned I/O",
    ))
}

/// Synchronous local [`PackSource`] with persistent `Arc<File>` handle caching.
#[derive(Debug)]
pub struct SyncLocalPackSource {
    root: PathBuf,
    files: RwLock<HashMap<String, Option<SyncLocalFile>>>,
}

impl SyncLocalPackSource {
    pub fn new(root: &Path) -> io::Result<Self> {
        let root = root.canonicalize()?;
        if !root.metadata()?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sqpack root must be a directory",
            ));
        }
        Ok(Self {
            root,
            files: RwLock::new(HashMap::new()),
        })
    }

    fn open_sync(&self, name: &str) -> io::Result<Option<SyncLocalFile>> {
        if !is_valid_container_name(name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid relative container name",
            ));
        }
        if let Ok(guard) = self.files.read()
            && let Some(cached) = guard.get(name)
        {
            return Ok(cached.clone());
        }

        let resolved = match self.root.join(name).canonicalize() {
            Ok(p) => p,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                if let Ok(mut guard) = self.files.write() {
                    guard.insert(name.to_owned(), None);
                }
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        if !resolved.starts_with(&self.root) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "container escapes sqpack root",
            ));
        }
        let file = match File::open(&resolved) {
            Ok(f) => f,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                if let Ok(mut guard) = self.files.write() {
                    guard.insert(name.to_owned(), None);
                }
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "container must be a regular file",
            ));
        }
        let handle = SyncLocalFile {
            file: Arc::new(file),
            size: meta.len(),
        };
        if let Ok(mut guard) = self.files.write() {
            guard.insert(name.to_owned(), Some(handle.clone()));
        }
        Ok(Some(handle))
    }
}

impl PackSource for SyncLocalPackSource {
    type Error = io::Error;
    type File = SyncLocalFile;

    async fn open(&self, file: &str) -> io::Result<Option<SyncLocalFile>> {
        self.open_sync(file)
    }
}

/// Unified synchronous FFXIV SqPack reader shared across `craft-session`, `vision`, and desktop UI.
///
/// Safe to share across threads via `Arc<SqPackReader>`: container file handles stay open in
/// [`SyncLocalPackSource`] and use positioned reads, while parsed SqPack index tables are cached
/// inside [`SqPack`] up to 32 MiB.
pub struct SqPackReader {
    sqpack_dir: PathBuf,
    game_version: String,
    pack: SqPack<SyncLocalPackSource>,
}

impl std::fmt::Debug for SqPackReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqPackReader")
            .field("sqpack_dir", &self.sqpack_dir)
            .field("game_version", &self.game_version)
            .finish()
    }
}

impl SqPackReader {
    /// Open a local FFXIV SqPack root from a game install directory, `game/`, or `game/sqpack/`.
    pub fn open(dir: &Path) -> Result<Self, SqPackError> {
        let sqpack_dir = resolve_sqpack_dir(dir)
            .ok_or_else(|| SqPackError::MissingSqpackDir(dir.to_path_buf()))?;
        let game_version = read_game_version(&sqpack_dir);
        let source = SyncLocalPackSource::new(&sqpack_dir)?;
        let pack = SqPack::new(source)
            .with_index_cache(Some(DEFAULT_INDEX_CACHE_BYTES))
            .with_max_read_bytes(Some(DEFAULT_MAX_READ_BYTES));
        Ok(Self {
            sqpack_dir,
            game_version,
            pack,
        })
    }

    /// Canonical resolved `<game>/sqpack` path.
    pub fn sqpack_dir(&self) -> &Path {
        &self.sqpack_dir
    }

    /// Game version string read from `<game>/ffxivgame.ver` (or `"local-sqpack"`).
    pub fn game_version(&self) -> &str {
        &self.game_version
    }

    /// Access the underlying `icexiv_data::sqpack::SqPack` (e.g. for `Excel` sheet decoding).
    pub fn raw_pack(&self) -> &SqPack<SyncLocalPackSource> {
        &self.pack
    }

    /// Synchronously extract raw bytes for an internal SqPack resource path
    /// (e.g. `common/font/ChnAXIS_180.fdt` or `exd/item.exh`).
    pub fn read_bytes(&self, resource: &str) -> Result<Vec<u8>, SqPackError> {
        block_on_ready(self.pack.read(resource)).map_err(|err| SqPackError::Read {
            resource: resource.to_string(),
            message: err.to_string(),
        })
    }

    /// Synchronously extract and decode mip 0 of a `.tex` resource into straight-alpha RGBA8.
    pub fn read_tex_rgba8(&self, resource: &str) -> Result<DecodedTexture, SqPackError> {
        let bytes = self.read_bytes(resource)?;
        let tex = Tex::parse(&bytes).map_err(|err| SqPackError::Tex {
            resource: resource.to_string(),
            message: err.to_string(),
        })?;
        let mip = tex.mip(0).map_err(|err| SqPackError::Tex {
            resource: resource.to_string(),
            message: err.to_string(),
        })?;
        let rgba = mip
            .decode_rgba8(DEFAULT_MAX_TEX_DECODE_BYTES)
            .map_err(|err| SqPackError::Tex {
                resource: resource.to_string(),
                message: err.to_string(),
            })?;
        Ok(DecodedTexture {
            width: u32::from(mip.width()),
            height: u32::from(mip.height()),
            rgba,
        })
    }

    /// Synchronously decode an FFXIV UI icon (`060000`) into RGBA8, preferring `_hr1.tex`
    /// and automatically falling back to standard `.tex`.
    pub fn read_icon_rgba8(&self, icon_id: u32) -> Result<DecodedTexture, SqPackError> {
        if icon_id == 0 {
            return Err(SqPackError::InvalidIconId(icon_id));
        }
        let hr_path = icon_tex_path(icon_id, true);
        match self.read_tex_rgba8(&hr_path) {
            Ok(tex) => Ok(tex),
            Err(hr_err) => {
                let sd_path = icon_tex_path(icon_id, false);
                self.read_tex_rgba8(&sd_path).map_err(|_| hr_err)
            }
        }
    }

    /// Synchronously decode an FFXIV `.uld` texture (`060000`) into RGBA8 using the exact
    /// `ashd0101` 7-bit `theme_flag` redirection (`%simg%02d/%s`), preferring `_hr1.tex` when
    /// `high_res` is true and returning `(texture, scale_div)` where `scale_div` is `2` for
    /// `_hr1.tex` and `1` for standard `.tex`.
    pub fn read_uld_tex_rgba8(
        &self,
        base_path: &str,
        theme_flag: u32,
        theme_id: u8,
        high_res: bool,
    ) -> Result<(DecodedTexture, u32), SqPackError> {
        let is_redirected =
            theme_id > 0 && theme_id <= 7 && (theme_flag & (1u32 << (theme_id - 1))) != 0;

        if high_res {
            let p = resolve_themed_uld_tex_path(base_path, theme_flag, theme_id, true);
            if let Ok(tex) = self.read_tex_rgba8(&p) {
                return Ok((tex, 2));
            }
        }
        let sd_path = resolve_themed_uld_tex_path(base_path, theme_flag, theme_id, false);
        let sd_err = match self.read_tex_rgba8(&sd_path) {
            Ok(tex) => return Ok((tex, 1)),
            Err(err) => err,
        };
        if is_redirected {
            if high_res {
                let p = with_tex_hr_suffix(base_path, true);
                if let Ok(tex) = self.read_tex_rgba8(&p) {
                    return Ok((tex, 2));
                }
            }
            if let Ok(tex) = self.read_tex_rgba8(base_path) {
                return Ok((tex, 1));
            }
        }
        Err(sd_err)
    }

    /// Synchronously read and parse an FFXIV `.fdt` (`fcsv0100`) bitmap font index.
    pub fn read_fdt(&self, resource: &str) -> Result<Fdt, SqPackError> {
        let bytes = self.read_bytes(resource)?;
        fdt::parse(&bytes).map_err(|err| SqPackError::Fdt {
            resource: resource.to_string(),
            message: err.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn resolve_sqpack_dir_validates_ffxiv_subdir_across_levels() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        // Bare sqpack without ffxiv/ must be rejected
        let empty_sqpack = root.join("empty/game/sqpack");
        fs::create_dir_all(&empty_sqpack).unwrap();
        assert_eq!(resolve_sqpack_dir(&root.join("empty")), None);
        assert_eq!(resolve_sqpack_dir(&empty_sqpack), None);

        // Valid sqpack/ffxiv resolves from root, game/, and sqpack/
        let valid_root = root.join("valid");
        let valid_game = valid_root.join("game");
        let valid_sqpack = valid_game.join("sqpack");
        fs::create_dir_all(valid_sqpack.join("ffxiv")).unwrap();

        assert_eq!(resolve_sqpack_dir(&valid_root), Some(valid_sqpack.clone()));
        assert_eq!(resolve_sqpack_dir(&valid_game), Some(valid_sqpack.clone()));
        assert_eq!(
            resolve_sqpack_dir(&valid_sqpack),
            Some(valid_sqpack.clone())
        );

        // Quoted paths are cleaned
        let quoted = PathBuf::from(format!("\"{}\"", valid_root.display()));
        assert_eq!(resolve_sqpack_dir(&quoted), Some(valid_sqpack));
    }

    #[test]
    fn icon_tex_path_formats_standard_and_hr1_buckets() {
        assert_eq!(icon_tex_path(1953, true), "ui/icon/001000/001953_hr1.tex");
        assert_eq!(icon_tex_path(1953, false), "ui/icon/001000/001953.tex");
        assert_eq!(icon_tex_path(61277, true), "ui/icon/061000/061277_hr1.tex");
        assert_eq!(icon_tex_path(22614, false), "ui/icon/022000/022614.tex");
    }

    #[test]
    fn themed_uld_tex_path_follows_7bit_theme_flag_bitmask() {
        // WindowA_Gradation.tex has theme_flag = 0x7c (bits 2..6 -> themes 3..7 only)
        assert_eq!(
            resolve_themed_uld_tex_path("ui/uld/WindowA_Gradation.tex", 0x7c, 0, true),
            "ui/uld/WindowA_Gradation_hr1.tex"
        );
        assert_eq!(
            resolve_themed_uld_tex_path("ui/uld/WindowA_Gradation.tex", 0x7c, 1, true),
            "ui/uld/WindowA_Gradation_hr1.tex"
        );
        assert_eq!(
            resolve_themed_uld_tex_path("ui/uld/WindowA_Gradation.tex", 0x7c, 2, true),
            "ui/uld/WindowA_Gradation_hr1.tex"
        );
        assert_eq!(
            resolve_themed_uld_tex_path("ui/uld/WindowA_Gradation.tex", 0x7c, 3, true),
            "ui/uld/img03/WindowA_Gradation_hr1.tex"
        );
        assert_eq!(
            resolve_themed_uld_tex_path("ui/uld/WindowA_Gradation.tex", 0x7c, 7, false),
            "ui/uld/img07/WindowA_Gradation.tex"
        );
        // OperationGuide.tex has theme_flag = 0x00 -> never redirects
        assert_eq!(
            resolve_themed_uld_tex_path("ui/uld/OperationGuide.tex", 0x00, 7, true),
            "ui/uld/OperationGuide_hr1.tex"
        );
        // Helper by stem
        assert_eq!(
            uld_tex_path("Synthesis", 0, true),
            "ui/uld/Synthesis_hr1.tex"
        );
        assert_eq!(
            uld_tex_path("Synthesis", 7, true),
            "ui/uld/img07/Synthesis_hr1.tex"
        );
    }

    #[test]
    fn sync_local_pack_source_supports_concurrent_positioned_reads_and_blocks_escapes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let payload: Vec<u8> = (0u8..=255u8).collect();
        fs::write(dir.path().join("sample.dat"), &payload).unwrap();

        let source = Arc::new(SyncLocalPackSource::new(dir.path()).expect("open source"));
        assert!(block_on_ready(source.open("../escape.dat")).is_err());
        assert!(
            block_on_ready(source.open("missing.dat"))
                .unwrap()
                .is_none()
        );

        let file = block_on_ready(source.open("sample.dat"))
            .unwrap()
            .expect("sample.dat");
        assert_eq!(file.len(), 256);

        std::thread::scope(|s| {
            for offset in [0u64, 32, 64, 128, 192, 224] {
                let f = file.clone();
                s.spawn(move || {
                    let bytes = block_on_ready(f.read_at(offset, 32)).expect("read_at");
                    let expected: Vec<u8> = (offset..offset + 32).map(|v| v as u8).collect();
                    assert_eq!(bytes, expected);
                });
            }
        });
    }

    #[test]
    fn real_sqpack_reads_chn_axis_fdts_and_icons_when_env_set() {
        let Some(dir) = std::env::var_os("ICEXIV_FFXIV_SQPACK_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
        else {
            return;
        };
        let reader = Arc::new(SqPackReader::open(&dir).expect("open real SqPack"));
        assert!(!reader.game_version().is_empty());

        for fdt_path in [
            "common/font/ChnAXIS_180.fdt",
            "common/font/ChnAXIS_360.fdt",
            "common/font/AXIS_18.fdt",
        ] {
            let atlas = LazyFontAtlas::open(reader.clone(), fdt_path)
                .unwrap_or_else(|e| panic!("open {fdt_path}: {e}"));
            assert_eq!(
                atlas.loaded_sheet_count(),
                0,
                "must be lazy before extraction"
            );
            let probe = if fdt_path.contains("ChnAXIS") {
                '改'
            } else {
                '5'
            };
            let bm = atlas
                .extract_glyph_bitmap(probe)
                .unwrap_or_else(|| panic!("extract '{probe}' from {fdt_path}"));
            assert!(bm.width > 0 && bm.height > 0);
            assert!(
                bm.alpha.iter().any(|&a| a > 128),
                "glyph alpha must have foreground pixels"
            );
            assert_eq!(
                atlas.loaded_sheet_count(),
                1,
                "only 1 sheet decoded for 1 char"
            );
            if fdt_path.contains("ChnAXIS") {
                let vocab = "通常高品质最高品质低品质结实高效安定长持续大进展良兆改革崇敬阔步俭约长期俭约内静掌握最终确认专心致志工匠的绝技宇宙稳手木工匠锻铁匠铸甲匠雕金匠制革匠裁衣匠炼金术士烹调师制作笔记宇宙探索制作笔记开始制作简易制作可制作数量作业精度加工精度0123456789";
                for c in vocab.chars() {
                    assert!(
                        atlas.glyph(c).is_some(),
                        "{fdt_path} must contain glyph for '{c}'"
                    );
                }
            }
        }

        for icon_id in [1953u32, 61277, 1984, 1996, 1998, 1999, 22614] {
            let tex = reader
                .read_icon_rgba8(icon_id)
                .unwrap_or_else(|e| panic!("read icon {icon_id}: {e}"));
            assert!(tex.width >= 40 && tex.height >= 40);
            assert_eq!(tex.rgba.len(), (tex.width * tex.height * 4) as usize);
        }
    }
}
