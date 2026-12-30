//! FF14 数字字体模板库：优先运行期只读热加载本机游戏 SqPack 原生 `.fdt` + `font1..7.tex`，
//! 无游戏目录或离线/CI 环境自动回退至零版权纯程序化三字族规范原型。
//!
//! 仓库与发行包不携带任何 FF14 版权字体/纹理资产。

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::future::Future;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::OnceLock;
use std::task::{Context, Poll, Waker};

use icexiv_data::sqpack::{PackSource, ReadAt, SqPack};
use icexiv_data::tex::Tex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::text_match::{resample_bilinear, shared_cjk_font};

/// DP 解码器规范化高度（16px，平衡抗锯齿细节与 ~1ms 单帧性能预算）
pub const CANON_H: usize = 16;

/// 基础数字与分数符号表
const DIGIT_SYMBOLS: [char; 11] = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '/'];

/// 字体族枚举：对应 FF14 三大 UI 数字字体族
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DigitFontFamily {
    /// `TrumpGothic` 窄高无衬线体（进展 / 品质数值）
    Condensed,
    /// `Meidinger` 宽方几何体（耐久 / 工次 / 优质率 / `_ParameterWidget` CP）
    Geometric,
    /// `AXIS` 标准无衬线体（角色面板属性 / 经验条等级 / Buff 数值 / 常规）
    Regular,
    /// 自动跨字族择优（向后兼容无字族旧 API）
    #[default]
    Auto,
}

/// 单个字形灰度模板（高度恒为 `CANON_H = 16`）
#[derive(Debug, Clone)]
pub struct GlyphTemplate {
    pub ch: char,
    pub w: usize,
    pub raw: Vec<f32>,
    pub l2_sq: f32,
    pub inv_l2_sq: f32,
    pub inv_l2: f32,
}

impl GlyphTemplate {
    pub fn from_gray(ch: char, src: &[f32], sw: usize, sh: usize, tw: usize) -> Self {
        let tw = tw.max(2);
        let raw = resample_bilinear(src, sw, sh, tw, CANON_H);
        let l2_sq: f32 = raw.iter().map(|v| v * v).sum();
        let inv_l2_sq = if l2_sq > 1e-6 { 1.0 / l2_sq } else { 0.0 };
        let inv_l2 = if l2_sq > 1e-6 {
            1.0 / l2_sq.sqrt()
        } else {
            0.0
        };
        Self {
            ch,
            w: tw,
            raw,
            l2_sq,
            inv_l2_sq,
            inv_l2,
        }
    }
}

/// 单个字族的预展开模板集合（热路径零堆分配）
#[derive(Debug, Clone)]
pub struct FamilyBank {
    /// 基础宽度模板（不含 `/`、`:`、`,`，用于单字备选候选打分）
    pub base_digits: Vec<GlyphTemplate>,
    /// 基础热路径模板（不含 `/` / `:`，含 `,` 吸收模板）
    pub base_no_delim: Vec<GlyphTemplate>,
    /// 基础热路径模板（含 `/` 与 `,`）
    pub base_with_slash: Vec<GlyphTemplate>,
    /// 基础热路径模板（含 `:` 与 `,`）
    pub base_with_colon: Vec<GlyphTemplate>,
    /// `w±1` 宽容精搜模板（不含 `/` / `:`，低置信时触发）
    pub expanded_no_delim: Vec<GlyphTemplate>,
    /// `w±1` 宽容精搜模板（含 `/`）
    pub expanded_with_slash: Vec<GlyphTemplate>,
    /// `w±1` 宽容精搜模板（含 `:`）
    pub expanded_with_colon: Vec<GlyphTemplate>,
}

impl FamilyBank {
    pub fn build(base: Vec<GlyphTemplate>) -> Self {
        let mut base_digits = Vec::new();
        let mut base_no_delim = Vec::new();
        let mut base_with_slash = Vec::new();
        let mut base_with_colon = Vec::new();

        let mut expanded_no_delim = Vec::new();
        let mut expanded_with_slash = Vec::new();
        let mut expanded_with_colon = Vec::new();

        for t in base {
            let mut group = vec![t.clone()];
            if t.ch == ':' {
                group.push(GlyphTemplate::from_gray(
                    t.ch,
                    &t.raw,
                    t.w,
                    CANON_H,
                    t.w + 1,
                ));
            } else if (t.ch == '/' && t.w >= 5) || (t.ch != ',' && t.w >= 6) {
                group.push(GlyphTemplate::from_gray(
                    t.ch,
                    &t.raw,
                    t.w,
                    CANON_H,
                    t.w - 1,
                ));
                group.push(GlyphTemplate::from_gray(
                    t.ch,
                    &t.raw,
                    t.w,
                    CANON_H,
                    t.w + 1,
                ));
            }

            if t.ch.is_ascii_digit() {
                base_digits.push(t.clone());
            }

            match t.ch {
                '/' => {
                    base_with_slash.push(t);
                    expanded_with_slash.extend(group);
                }
                ':' => {
                    base_with_colon.push(t);
                    expanded_with_colon.extend(group);
                }
                _ => {
                    base_no_delim.push(t.clone());
                    base_with_slash.push(t.clone());
                    base_with_colon.push(t);
                    expanded_no_delim.extend(group.iter().cloned());
                    expanded_with_slash.extend(group.iter().cloned());
                    expanded_with_colon.extend(group);
                }
            }
        }

        Self {
            base_digits,
            base_no_delim,
            base_with_slash,
            base_with_colon,
            expanded_no_delim,
            expanded_with_slash,
            expanded_with_colon,
        }
    }

    pub fn select_templates(
        &self,
        allow_slash: bool,
        allow_colon: bool,
        expanded: bool,
    ) -> &[GlyphTemplate] {
        match (allow_slash, allow_colon, expanded) {
            (true, _, false) => &self.base_with_slash,
            (true, _, true) => &self.expanded_with_slash,
            (false, true, false) => &self.base_with_colon,
            (false, true, true) => &self.expanded_with_colon,
            (false, false, false) => &self.base_no_delim,
            (false, false, true) => &self.expanded_no_delim,
        }
    }
}

/// 完整三字族数字模板库
#[derive(Debug, Clone)]
pub struct FontBank {
    pub is_native: bool,
    pub condensed: FamilyBank,
    pub geometric: FamilyBank,
    /// 右倾斜体 `Meidinger`（用于 `_ParameterWidget` HUD 参数条 CP 数值）
    pub geometric_italic: FamilyBank,
    pub regular: FamilyBank,
    /// 右倾斜体 `AXIS`（用于「内静」等 Buff 图标右上角斜体堆叠层数角标）
    pub regular_italic: FamilyBank,
    /// 低置信度方体无衬线兜底（兼容等宽方体数字与合成无抗锯齿回归图，仅低置信时触发）
    pub blocky_regular: FamilyBank,
    /// 低置信度细高方体兜底（仅低置信时触发）
    pub blocky_condensed: FamilyBank,
    /// 低置信度超宽方体兜底（仅低置信时触发）
    pub blocky_wide: FamilyBank,
}

impl FontBank {
    pub fn bank_for(&self, family: DigitFontFamily) -> &FamilyBank {
        match family {
            DigitFontFamily::Condensed => &self.condensed,
            DigitFontFamily::Geometric => &self.geometric,
            DigitFontFamily::Regular | DigitFontFamily::Auto => &self.regular,
        }
    }
}

/// 原生字体热加载结果摘要（便于日志诊断）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeFontLoadSummary {
    pub already_loaded: bool,
    pub condensed_glyphs: usize,
    pub geometric_glyphs: usize,
    pub regular_glyphs: usize,
}

#[derive(Debug, Error)]
pub enum FontBankError {
    #[error("invalid or missing sqpack directory: {0}")]
    MissingSqpackDir(PathBuf),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("failed to read SqPack resource `{resource}`: {message}")]
    SqPackRead { resource: String, message: String },
    #[error("failed to parse FDT font `{resource}`")]
    InvalidFdt { resource: String },
    #[error("failed to decode font texture `{resource}`: {message}")]
    InvalidTex { resource: String, message: String },
    #[error("incomplete native glyph extraction for family `{family}` (got {count} digits)")]
    IncompleteFamily { family: &'static str, count: usize },
}

static NATIVE_FONT_BANK: OnceLock<FontBank> = OnceLock::new();
static OFFLINE_FONT_BANK: OnceLock<FontBank> = OnceLock::new();

/// 获取当前生效的数字模板库（若已热加载原生游戏字体则优先返回，否则自动返回零版权离线规范原型）
pub fn active_font_bank() -> &'static FontBank {
    NATIVE_FONT_BANK.get().unwrap_or_else(offline_font_bank)
}

/// 获取零版权离线规范原型模板库（供离线回归测试显式调用）
pub fn offline_font_bank() -> &'static FontBank {
    OFFLINE_FONT_BANK.get_or_init(build_offline_font_bank)
}

/// 当前是否已成功加载本机游戏原生 `.fdt` + `.tex` 字体库
pub fn is_native_font_bank_loaded() -> bool {
    NATIVE_FONT_BANK.get().is_some()
}

/// 从用户本机 FF14 游戏目录（支持传入游戏根目录、`game/` 或 `game/sqpack/`）只读提取
/// `TrumpGothic`、`Meidinger`、`AXIS` 三组数字灰度位图并一次性热加载进 `OnceLock`。
pub fn init_native_font_bank(
    game_or_sqpack_dir: &Path,
) -> Result<NativeFontLoadSummary, FontBankError> {
    if let Some(existing) = NATIVE_FONT_BANK.get() {
        return Ok(NativeFontLoadSummary {
            already_loaded: true,
            condensed_glyphs: existing.condensed.base_digits.len(),
            geometric_glyphs: existing.geometric.base_digits.len(),
            regular_glyphs: existing.regular.base_digits.len(),
        });
    }

    let bank = load_native_font_bank_from_dir(game_or_sqpack_dir)?;
    let summary = NativeFontLoadSummary {
        already_loaded: false,
        condensed_glyphs: bank.condensed.base_digits.len(),
        geometric_glyphs: bank.geometric.base_digits.len(),
        regular_glyphs: bank.regular.base_digits.len(),
    };
    let _ = NATIVE_FONT_BANK.set(bank);
    Ok(summary)
}

/// 纯函数加载本机 SqPack 原生字体库（不写入全局 `OnceLock`，便于隔离测试与基准评测）
pub fn load_native_font_bank_from_dir(
    game_or_sqpack_dir: &Path,
) -> Result<FontBank, FontBankError> {
    let sqpack_dir = resolve_sqpack_dir(game_or_sqpack_dir)
        .ok_or_else(|| FontBankError::MissingSqpackDir(game_or_sqpack_dir.to_path_buf()))?;
    let source = SyncLocalSource::new(&sqpack_dir)?;
    let sqpack = SqPack::new(source)
        .with_index_cache(Some(32 * 1024 * 1024))
        .with_max_read_bytes(Some(32 * 1024 * 1024));

    let read_res = |path: &str| -> Result<Vec<u8>, FontBankError> {
        block_on_ready(sqpack.read(path)).map_err(|e| FontBankError::SqPackRead {
            resource: path.to_string(),
            message: e.to_string(),
        })
    };

    let load_fdt_candidates =
        |candidates: &[&str]| -> Result<BTreeMap<char, FdtGlyphEntry>, FontBankError> {
            let mut last_err = None;
            for &path in candidates {
                match read_res(path) {
                    Ok(bytes) => {
                        if let Some(entries) = parse_fdt_glyphs(&bytes)
                            && entries.keys().filter(|c| c.is_ascii_digit()).count() == 10
                        {
                            return Ok(entries);
                        }
                        last_err = Some(FontBankError::InvalidFdt {
                            resource: path.to_string(),
                        });
                    }
                    Err(e) => last_err = Some(e),
                }
            }
            Err(last_err.unwrap_or_else(|| FontBankError::InvalidFdt {
                resource: candidates.first().copied().unwrap_or_default().to_string(),
            }))
        };

    let tg_fdt = load_fdt_candidates(&[
        "common/font/TrumpGothic_34.fdt",
        "common/font/TrumpGothic_23.fdt",
        "common/font/TrumpGothic_68.fdt",
    ])?;
    let md_fdt = load_fdt_candidates(&[
        "common/font/Meidinger_20.fdt",
        "common/font/Meidinger_40.fdt",
        "common/font/Meidinger_16.fdt",
    ])?;
    let ax_fdt = load_fdt_candidates(&[
        "common/font/AXIS_18.fdt",
        "common/font/AXIS_14.fdt",
        "common/font/AXIS_36.fdt",
    ])?;

    // 按需只解码用到的 font{1..=7}.tex 页（通常仅 2 页，耗时 < 15ms）
    let mut needed_sheets = Vec::new();
    for map in [&tg_fdt, &md_fdt, &ax_fdt] {
        for g in map.values() {
            let sheet = usize::from(g.tex_idx / 4) + 1;
            if (1..=7).contains(&sheet) && !needed_sheets.contains(&sheet) {
                needed_sheets.push(sheet);
            }
        }
    }

    let mut tex_cache: HashMap<usize, (usize, usize, Vec<u8>)> = HashMap::new();
    for sheet in needed_sheets {
        let path = format!("common/font/font{sheet}.tex");
        let bytes = read_res(&path)?;
        let mip =
            Tex::parse(&bytes)
                .and_then(|t| t.mip(0))
                .map_err(|e| FontBankError::InvalidTex {
                    resource: path.clone(),
                    message: e.to_string(),
                })?;
        let rgba = mip
            .decode_rgba8(32 * 1024 * 1024)
            .map_err(|e| FontBankError::InvalidTex {
                resource: path,
                message: e.to_string(),
            })?;
        tex_cache.insert(
            sheet,
            (usize::from(mip.width()), usize::from(mip.height()), rgba),
        );
    }

    let condensed = extract_native_family_bank(&tg_fdt, None, &tex_cache, 0.0, "TrumpGothic")?;
    let geometric =
        extract_native_family_bank(&md_fdt, Some(&tg_fdt), &tex_cache, 0.0, "Meidinger")?;
    let geometric_italic =
        extract_native_family_bank(&md_fdt, Some(&tg_fdt), &tex_cache, 0.20, "MeidingerItalic")?;
    let regular = extract_native_family_bank(&ax_fdt, None, &tex_cache, 0.0, "AXIS")?;
    let regular_italic = extract_native_family_bank(&ax_fdt, None, &tex_cache, 0.20, "AXISItalic")?;

    Ok(FontBank {
        is_native: true,
        condensed,
        geometric,
        geometric_italic,
        regular,
        regular_italic,
        blocky_regular: build_blocky_bank(BlockyStyle::Regular),
        blocky_condensed: build_blocky_bank(BlockyStyle::Condensed),
        blocky_wide: build_blocky_bank(BlockyStyle::Wide),
    })
}

fn resolve_sqpack_dir(dir: &Path) -> Option<PathBuf> {
    let candidates = [
        dir.join("game").join("sqpack"),
        dir.join("sqpack"),
        dir.to_path_buf(),
    ];
    candidates
        .into_iter()
        .find(|cand| cand.is_dir() && cand.join("ffxiv").is_dir())
}

// ═══════════════════════════════════════════════════════════
// Sync local PackSource for icexiv-data (zero tokio dependency!)
// ═══════════════════════════════════════════════════════════

#[derive(Clone, Debug)]
struct SyncLocalSource {
    root: PathBuf,
}

impl SyncLocalSource {
    fn new(root: &Path) -> io::Result<Self> {
        let root = root.canonicalize()?;
        if !root.metadata()?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sqpack root must be a directory",
            ));
        }
        Ok(Self { root })
    }
}

#[derive(Clone, Debug)]
struct SyncLocalFile {
    path: PathBuf,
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
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; length];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }
}

impl PackSource for SyncLocalSource {
    type Error = io::Error;
    type File = SyncLocalFile;

    async fn open(&self, name: &str) -> io::Result<Option<SyncLocalFile>> {
        if name.is_empty()
            || !name.split('/').all(|part| {
                !part.is_empty()
                    && part != "."
                    && part != ".."
                    && part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid container path",
            ));
        }
        let path = match self.root.join(name).canonicalize() {
            Ok(p) => p,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        if !path.starts_with(&self.root) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "container escapes sqpack root",
            ));
        }
        let meta = match path.metadata() {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "container must be a regular file",
            ));
        }
        Ok(Some(SyncLocalFile {
            path,
            size: meta.len(),
        }))
    }
}

fn block_on_ready<F: Future>(fut: F) -> F::Output {
    let mut pinned = pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match pinned.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => unreachable!("SyncLocalSource futures always resolve immediately"),
    }
}

// ═══════════════════════════════════════════════════════════
// FFXIV `.fdt` + `font1..7.tex` glyph parser
// ═══════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy)]
struct FdtGlyphEntry {
    tex_idx: u16,
    u: usize,
    v: usize,
    w: usize,
    h: usize,
}

fn read_u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn read_u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn parse_fdt_glyphs(data: &[u8]) -> Option<BTreeMap<char, FdtGlyphEntry>> {
    if data.len() < 0x60 || &data[0..8] != b"fcsv0100" {
        return None;
    }
    let fthd_off = read_u32_le(data, 0x08) as usize;
    if fthd_off + 32 > data.len() || &data[fthd_off..fthd_off + 4] != b"fthd" {
        return None;
    }
    let font_count = read_u32_le(data, fthd_off + 4) as usize;
    let mut pos = fthd_off + 32;
    let mut map = BTreeMap::new();
    for _ in 0..font_count {
        if pos + 16 > data.len() {
            break;
        }
        let raw_cp = read_u32_le(data, pos);
        let tex_idx = read_u16_le(data, pos + 6);
        let u = usize::from(read_u16_le(data, pos + 8));
        let v = usize::from(read_u16_le(data, pos + 10));
        let w = usize::from(data[pos + 12]);
        let h = usize::from(data[pos + 13]);
        pos += 16;

        if raw_cp > 0 && raw_cp < 0x80 {
            let ch = (raw_cp as u8) as char;
            if ch.is_ascii_digit() || matches!(ch, '/' | ',' | ':') {
                map.insert(
                    ch,
                    FdtGlyphEntry {
                        tex_idx,
                        u,
                        v,
                        w,
                        h,
                    },
                );
            }
        }
    }
    Some(map)
}

fn extract_glyph_bitmap(
    g: FdtGlyphEntry,
    tex_cache: &HashMap<usize, (usize, usize, Vec<u8>)>,
) -> Option<(usize, usize, Vec<u8>)> {
    if g.w == 0 || g.h == 0 {
        return None;
    }
    let sheet = usize::from(g.tex_idx / 4) + 1;
    let ch_idx = usize::from(g.tex_idx % 4);
    let (tw, th, rgba) = tex_cache.get(&sheet)?;
    if g.u + g.w > *tw || g.v + g.h > *th {
        return None;
    }
    let mut buf = vec![0u8; g.w * g.h];
    for y in 0..g.h {
        let src_row = (g.v + y) * *tw + g.u;
        let dst_row = y * g.w;
        for x in 0..g.w {
            buf[dst_row + x] = rgba[(src_row + x) * 4 + ch_idx];
        }
    }
    Some((g.w, g.h, buf))
}

fn extract_native_family_bank(
    primary: &BTreeMap<char, FdtGlyphEntry>,
    slash_override: Option<&BTreeMap<char, FdtGlyphEntry>>,
    tex_cache: &HashMap<usize, (usize, usize, Vec<u8>)>,
    shear: f32,
    family_name: &'static str,
) -> Result<FamilyBank, FontBankError> {
    let mut raw_glyphs: Vec<(char, usize, usize, Vec<u8>)> = Vec::new();
    let mut global_min_y = usize::MAX;
    let mut global_max_y = 0usize;

    for ch in DIGIT_SYMBOLS {
        let entry = if ch == '/' {
            slash_override
                .and_then(|m| m.get(&'/'))
                .or_else(|| primary.get(&'/'))
        } else {
            primary.get(&ch)
        };
        if let Some(&g) = entry
            && let Some((gw, gh, buf)) = extract_glyph_bitmap(g, tex_cache)
        {
            if ch.is_ascii_digit() {
                for y in 0..gh {
                    for x in 0..gw {
                        if buf[y * gw + x] >= 96 {
                            global_min_y = global_min_y.min(y);
                            global_max_y = global_max_y.max(y);
                        }
                    }
                }
            }
            raw_glyphs.push((ch, gw, gh, buf));
        }
    }

    let digit_count = raw_glyphs.iter().filter(|g| g.0.is_ascii_digit()).count();
    if digit_count < 10 || global_min_y >= global_max_y {
        return Err(FontBankError::IncompleteFamily {
            family: family_name,
            count: digit_count,
        });
    }

    let mut templates = Vec::new();
    for (ch, gw, gh, buf) in raw_glyphs {
        let (sy0, sy1) = if ch == '/' && slash_override.is_some() {
            let mut my0 = gh;
            let mut my1 = 0usize;
            for y in 0..gh {
                for x in 0..gw {
                    if buf[y * gw + x] >= 48 {
                        my0 = my0.min(y);
                        my1 = my1.max(y);
                    }
                }
            }
            if my0 < my1 { (my0, my1) } else { (0, gh - 1) }
        } else {
            (global_min_y, global_max_y.min(gh - 1))
        };

        let ch_h = sy1 - sy0 + 1;
        let x_thr = if ch == '/' && slash_override.is_some() {
            48u8
        } else {
            96u8
        };
        let mut min_x = gw;
        let mut max_x = 0usize;
        for y in sy0..=sy1 {
            for x in 0..gw {
                if buf[y * gw + x] >= x_thr {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                }
            }
        }
        if min_x > max_x {
            for y in sy0..=sy1 {
                for x in 0..gw {
                    if buf[y * gw + x] >= 48 {
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                    }
                }
            }
        }
        if min_x > max_x {
            continue;
        }
        let cw = max_x - min_x + 1;
        let extra = (shear.abs() * ch_h as f32).ceil() as usize;
        let sw = cw + extra;
        let mut fbuf = vec![0.0f32; sw * ch_h];
        if shear.abs() < 1e-4 {
            for y in 0..ch_h {
                for x in 0..cw {
                    fbuf[y * sw + x] = f32::from(buf[(sy0 + y) * gw + (min_x + x)]) / 255.0;
                }
            }
        } else {
            for y in 0..ch_h {
                let shift = (1.0 - y as f32 / ch_h.max(1) as f32) * shear * ch_h as f32;
                for x in 0..sw {
                    let sx = x as f32 - shift;
                    if sx >= 0.0 && sx < cw as f32 {
                        let x0 = (sx.floor() as usize).min(cw - 1);
                        let x1 = (x0 + 1).min(cw - 1);
                        let wx = sx - x0 as f32;
                        let v0 = f32::from(buf[(sy0 + y) * gw + (min_x + x0)]) / 255.0;
                        let v1 = f32::from(buf[(sy0 + y) * gw + (min_x + x1)]) / 255.0;
                        fbuf[y * sw + x] = v0 * (1.0 - wx) + v1 * wx;
                    }
                }
            }
        }

        let tw = if ch == '/' && slash_override.is_some() {
            (0.44 * CANON_H as f32).round() as usize
        } else {
            ((sw as f32 / ch_h as f32) * CANON_H as f32)
                .round()
                .max(4.0) as usize
        };
        templates.push(GlyphTemplate::from_gray(ch, &fbuf, sw, ch_h, tw));
    }

    // 补充 `,`（千分位逗号吸收）与 `:`（MM:SS 倒计时冒号）规范模板
    templates.push(make_comma_template());
    templates.push(make_colon_template());
    // 为 Regular / AXISItalic 字族补充内静斜体衬线 `1`（避免与 `2`/`7` 混淆）
    if family_name == "AXIS" || family_name == "AXISItalic" {
        templates.push(make_italic_serif_one_template());
    }

    Ok(FamilyBank::build(templates))
}

// ═══════════════════════════════════════════════════════════
// Zero-Copyright Procedural Offline Prototype Banks
// ═══════════════════════════════════════════════════════════

#[allow(clippy::too_many_arguments)]
fn draw_seg(buf: &mut [f32], w: usize, h: usize, x0: f32, y0: f32, x1: f32, y1: f32, rad: f32) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = (dx * dx + dy * dy).max(1e-6);
    for y in 0..h {
        let py = y as f32 + 0.5;
        for x in 0..w {
            let px = x as f32 + 0.5;
            let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
            let dist = ((px - (x0 + t * dx)).powi(2) + (py - (y0 + t * dy)).powi(2)).sqrt();
            let cov = (rad + 0.65 - dist).clamp(0.0, 1.0);
            let idx = y * w + x;
            if cov > buf[idx] {
                buf[idx] = cov;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_arc(
    buf: &mut [f32],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    a0: f32,
    a1: f32,
    rad: f32,
) {
    let steps = 20usize;
    let mut prev_x = cx + rx * a0.cos();
    let mut prev_y = cy + ry * a0.sin();
    for i in 1..=steps {
        let a = a0 + (a1 - a0) * (i as f32 / steps as f32);
        let nx = cx + rx * a.cos();
        let ny = cy + ry * a.sin();
        draw_seg(buf, w, h, prev_x, prev_y, nx, ny, rad);
        prev_x = nx;
        prev_y = ny;
    }
}

fn make_comma_template() -> GlyphTemplate {
    let bw = 12usize;
    let bh = 36usize;
    let mut buf = vec![0.0f32; bw * bh];
    draw_seg(&mut buf, bw, bh, 7.0, 27.5, 4.5, 34.0, 1.7);
    GlyphTemplate::from_gray(',', &buf, bw, bh, 3)
}

fn make_colon_template() -> GlyphTemplate {
    let bw = 10usize;
    let bh = 36usize;
    let mut buf = vec![0.0f32; bw * bh];
    draw_seg(&mut buf, bw, bh, 5.0, 10.5, 5.0, 12.0, 2.0);
    draw_seg(&mut buf, bw, bh, 5.0, 24.0, 5.0, 25.5, 2.0);
    GlyphTemplate::from_gray(':', &buf, bw, bh, 3)
}

fn make_italic_serif_one_template() -> GlyphTemplate {
    let bw = 20usize;
    let bh = 36usize;
    let mut buf = vec![0.0f32; bw * bh];
    // 顶部微左勾 + 微右倾主干 + 底部横脚（对应内静角标衬线斜体 `1`）
    draw_seg(&mut buf, bw, bh, 7.5, 4.5, 13.0, 2.2, 1.9);
    draw_seg(&mut buf, bw, bh, 12.5, 2.5, 8.2, 32.5, 2.0);
    draw_seg(&mut buf, bw, bh, 3.0, 33.0, 14.5, 33.0, 1.9);
    GlyphTemplate::from_gray('1', &buf, bw, bh, 7)
}

fn shear_gray_buf(src: &[f32], cw: usize, ch: usize, shear: f32) -> (Vec<f32>, usize) {
    let extra = (shear.abs() * ch as f32).ceil() as usize;
    let sw = cw + extra;
    let mut out = vec![0.0f32; sw * ch];
    for y in 0..ch {
        let shift = (1.0 - y as f32 / ch.max(1) as f32) * shear * ch as f32;
        for x in 0..sw {
            let sx = x as f32 - shift;
            if sx >= 0.0 && sx < cw as f32 {
                let x0 = (sx.floor() as usize).min(cw - 1);
                let x1 = (x0 + 1).min(cw - 1);
                let wx = sx - x0 as f32;
                out[y * sw + x] = src[y * cw + x0] * (1.0 - wx) + src[y * cw + x1] * wx;
            }
        }
    }
    (out, sw)
}

/// 生成高质量零版权纯程序化三字族规范原型模板库
pub fn build_offline_font_bank() -> FontBank {
    let condensed = build_offline_condensed_bank();
    let (geometric, geometric_italic) = build_offline_geometric_banks();
    let (regular, regular_italic) = build_offline_regular_banks();
    FontBank {
        is_native: false,
        condensed,
        geometric,
        geometric_italic,
        regular,
        regular_italic,
        blocky_regular: build_blocky_bank(BlockyStyle::Regular),
        blocky_condensed: build_blocky_bank(BlockyStyle::Condensed),
        blocky_wide: build_blocky_bank(BlockyStyle::Wide),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockyStyle {
    Condensed,
    Regular,
    Wide,
}

/// 等宽方体兜底模板（仅在原生/规范字族低置信回退时使用，热路径零开销）
fn build_blocky_bank(style: BlockyStyle) -> FamilyBank {
    let bh = 36usize;
    let mut out = Vec::new();
    for ch in DIGIT_SYMBOLS {
        let (w_norm, bw, r) = match style {
            BlockyStyle::Condensed => match ch {
                '1' => (0.20, 8usize, 1.75f32),
                '/' => (0.31, 13usize, 1.35f32),
                _ => (0.37, 15usize, 1.45f32),
            },
            BlockyStyle::Regular => match ch {
                '1' => (0.24, 9usize, 1.50f32),
                '/' => (0.60, 22usize, 1.65f32),
                _ => (0.65, 24usize, 1.75f32),
            },
            BlockyStyle::Wide => match ch {
                '1' => (0.24, 9usize, 1.55f32),
                '/' => (0.48, 18usize, 1.75f32),
                _ => (1.42, 50usize, 1.95f32),
            },
        };
        let mut buf = vec![0.0f32; bw * bh];
        let l = r + 0.6;
        let ri = bw as f32 - r - 0.6;
        let t = r + 0.6;
        let b = bh as f32 - r - 0.6;
        let m = bh as f32 * 0.50;
        let cx = bw as f32 * 0.50;
        match ch {
            '0' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
                draw_seg(&mut buf, bw, bh, l, t, l, b, r);
                draw_seg(&mut buf, bw, bh, ri, t, ri, b, r);
            }
            '1' => {
                let x1 = if style == BlockyStyle::Condensed {
                    2.6
                } else {
                    cx
                };
                draw_seg(&mut buf, bw, bh, x1, t, x1, b, r);
            }
            '2' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                draw_seg(&mut buf, bw, bh, ri, t, ri, m, r);
                if style == BlockyStyle::Condensed {
                    draw_seg(&mut buf, bw, bh, ri, m - 2.0, l, b, r);
                } else {
                    draw_seg(&mut buf, bw, bh, l, m, ri, m, r);
                    draw_seg(&mut buf, bw, bh, l, m, l, b, r);
                }
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
            }
            '3' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                let mid_l = if style == BlockyStyle::Condensed {
                    cx - 1.5
                } else {
                    l
                };
                draw_seg(&mut buf, bw, bh, mid_l, m, ri, m, r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
                draw_seg(&mut buf, bw, bh, ri, t, ri, b, r);
            }
            '4' => {
                draw_seg(&mut buf, bw, bh, l, t, l, m + 1.5, r);
                draw_seg(&mut buf, bw, bh, l, m, ri, m, r);
                draw_seg(&mut buf, bw, bh, ri, t, ri, b, r);
            }
            '5' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                draw_seg(&mut buf, bw, bh, l, t, l, m, r);
                draw_seg(&mut buf, bw, bh, l, m, ri, m, r);
                draw_seg(&mut buf, bw, bh, ri, m, ri, b, r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
            }
            '6' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                draw_seg(&mut buf, bw, bh, l, t, l, b, r);
                draw_seg(&mut buf, bw, bh, l, m, ri, m, r);
                draw_seg(&mut buf, bw, bh, ri, m, ri, b, r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
            }
            '7' => {
                let (t7, ri7) = if style == BlockyStyle::Condensed {
                    (1.80, bw as f32 - 1.80)
                } else {
                    (t, ri)
                };
                draw_seg(&mut buf, bw, bh, l, t7, ri7, t7, r);
                draw_seg(&mut buf, bw, bh, ri7, t7, ri7, b, r);
            }
            '8' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                let mid_r = if style == BlockyStyle::Condensed {
                    r * 0.80
                } else {
                    r
                };
                draw_seg(&mut buf, bw, bh, l, m, ri, m, mid_r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
                draw_seg(&mut buf, bw, bh, l, t, l, b, r);
                draw_seg(&mut buf, bw, bh, ri, t, ri, b, r);
            }
            '9' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                draw_seg(&mut buf, bw, bh, l, t, l, m + 3.0, r);
                draw_seg(&mut buf, bw, bh, l, m, ri, m, r);
                draw_seg(&mut buf, bw, bh, ri, t, ri, b, r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
            }
            '/' => {
                draw_seg(&mut buf, bw, bh, ri, t, l, b, r);
            }
            _ => {}
        }
        let tw = (w_norm * CANON_H as f32).round().max(3.0) as usize;
        out.push(GlyphTemplate::from_gray(ch, &buf, bw, bh, tw));
    }
    if style == BlockyStyle::Condensed {
        // 补充紧凑斜边 `4` 与方体 `2`（兼容混合圆弧/斜边/方体紧凑场景）
        let bw = 16usize;
        let r = 1.25f32;
        let l = 0.8f32;
        let ri = bw as f32 - 0.8;
        let t = 1.2f32;
        let b = bh as f32 - 1.2;
        let m = bh as f32 * 0.50;
        let vx = bw as f32 - 2.6;
        let bar_y = bh as f32 * 0.67;
        let mut buf4 = vec![0.0f32; bw * bh];
        draw_seg(&mut buf4, bw, bh, vx - 1.5, t, l, bar_y, r);
        draw_seg(&mut buf4, bw, bh, l, bar_y, ri, bar_y, r * 1.15);
        draw_seg(&mut buf4, bw, bh, vx, t, vx, b, r);
        out.push(GlyphTemplate::from_gray('4', &buf4, bw, bh, 7));

        let bw2 = 15usize;
        let l2 = r + 0.6;
        let ri2 = bw2 as f32 - r - 0.6;
        let mut buf2 = vec![0.0f32; bw2 * bh];
        draw_seg(&mut buf2, bw2, bh, l2, t, ri2, t, r);
        draw_seg(&mut buf2, bw2, bh, ri2, t, ri2, m, r);
        draw_seg(&mut buf2, bw2, bh, l2, m, ri2, m, r);
        draw_seg(&mut buf2, bw2, bh, l2, m, l2, b, r);
        draw_seg(&mut buf2, bw2, bh, l2, b, ri2, b, r);
        out.push(GlyphTemplate::from_gray('2', &buf2, bw2, bh, 6));
    }
    out.push(make_comma_template());
    out.push(make_colon_template());
    FamilyBank::build(out)
}

/// 精调的离线窄高无衬线字族（对齐 `TrumpGothic` 几何比例与圆弧特征，零游戏资产）
fn build_offline_condensed_bank() -> FamilyBank {
    use std::f32::consts::{FRAC_PI_2, PI};
    let bh = 36usize;
    let mut out = Vec::new();
    for ch in DIGIT_SYMBOLS {
        let (w_norm, bw, r) = match ch {
            '1' => (0.31, 13usize, 1.75f32),
            '/' => (0.38, 15usize, 1.45f32),
            _ => (0.39, 16usize, 1.72f32),
        };
        let mut buf = vec![0.0f32; bw * bh];
        let l = r + 0.9;
        let ri = bw as f32 - r - 0.9;
        let t = r + 0.9;
        let b = bh as f32 - r - 0.9;
        let cx = (l + ri) * 0.5;
        let rx = (ri - l) * 0.5;
        let m = bh as f32 * 0.49;
        let ry_top = 4.4f32;
        let ry_bot = 4.6f32;

        match ch {
            '0' => {
                draw_arc(
                    &mut buf,
                    bw,
                    bh,
                    cx,
                    t + ry_top,
                    rx,
                    ry_top,
                    PI,
                    2.0 * PI,
                    r,
                );
                draw_arc(&mut buf, bw, bh, cx, b - ry_bot, rx, ry_bot, 0.0, PI, r);
                draw_seg(&mut buf, bw, bh, l, t + ry_top, l, b - ry_bot, r);
                draw_seg(&mut buf, bw, bh, ri, t + ry_top, ri, b - ry_bot, r);
            }
            '1' => {
                // 短左斜顶勾 + 居中偏右竖干（避免顶部横展过宽与 `7` 混淆）
                let stem = ri - 1.2;
                draw_seg(&mut buf, bw, bh, l + 0.4, t + 4.2, stem, t + 0.3, r);
                draw_seg(&mut buf, bw, bh, stem, t, stem, b, r * 1.05);
            }
            '2' => {
                draw_arc(
                    &mut buf,
                    bw,
                    bh,
                    cx,
                    t + ry_top,
                    rx,
                    ry_top,
                    PI,
                    2.0 * PI,
                    r,
                );
                draw_seg(&mut buf, bw, bh, l, t + ry_top, l, t + 8.0, r);
                draw_seg(&mut buf, bw, bh, ri, t + ry_top, ri, m - 2.0, r);
                draw_seg(&mut buf, bw, bh, ri, m - 2.0, l + 0.2, b - 1.2, r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
            }
            '3' => {
                draw_arc(
                    &mut buf,
                    bw,
                    bh,
                    cx,
                    t + ry_top,
                    rx,
                    ry_top,
                    PI,
                    2.0 * PI,
                    r,
                );
                draw_seg(&mut buf, bw, bh, l, t + ry_top, l, t + 7.0, r);
                draw_seg(&mut buf, bw, bh, ri, t + ry_top, ri, m - 2.4, r);
                draw_seg(&mut buf, bw, bh, cx - 1.2, m, ri - 1.6, m, r);
                draw_seg(&mut buf, bw, bh, ri, m + 2.4, ri, b - ry_bot, r);
                draw_arc(&mut buf, bw, bh, cx, b - ry_bot, rx, ry_bot, 0.0, PI, r);
                draw_seg(&mut buf, bw, bh, l, b - 7.5, l, b - ry_bot, r);
            }
            '4' => {
                let vx = ri - 2.2;
                let bar_y = m + 5.8;
                draw_seg(&mut buf, bw, bh, vx, t, l, bar_y, r);
                draw_seg(&mut buf, bw, bh, l, bar_y, ri + 0.3, bar_y, r);
                draw_seg(&mut buf, bw, bh, vx, t, vx, b, r);
            }
            '5' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                draw_seg(&mut buf, bw, bh, l, t, l, m - 1.2, r);
                draw_arc(
                    &mut buf,
                    bw,
                    bh,
                    cx,
                    m + 2.2,
                    rx,
                    3.6,
                    PI * 1.15,
                    2.0 * PI,
                    r,
                );
                draw_seg(&mut buf, bw, bh, ri, m + 2.2, ri, b - ry_bot, r);
                draw_arc(&mut buf, bw, bh, cx, b - ry_bot, rx, ry_bot, 0.0, PI, r);
                draw_seg(&mut buf, bw, bh, l, b - 7.5, l, b - ry_bot, r);
            }
            '6' => {
                draw_arc(
                    &mut buf,
                    bw,
                    bh,
                    cx,
                    t + ry_top,
                    rx,
                    ry_top,
                    PI,
                    2.0 * PI,
                    r,
                );
                draw_seg(&mut buf, bw, bh, ri, t + ry_top, ri, t + 6.5, r);
                draw_seg(&mut buf, bw, bh, l, t + ry_top, l, b - ry_bot, r);
                draw_arc(&mut buf, bw, bh, cx, m + 2.6, rx, 3.6, PI, 2.0 * PI, r);
                draw_seg(&mut buf, bw, bh, ri, m + 2.6, ri, b - ry_bot, r);
                draw_arc(&mut buf, bw, bh, cx, b - ry_bot, rx, ry_bot, 0.0, PI, r);
            }
            '7' => {
                draw_seg(&mut buf, bw, bh, l - 0.3, t, ri + 0.3, t, r);
                draw_seg(&mut buf, bw, bh, ri, t + 0.5, l + 2.5, b, r);
            }
            '8' => {
                draw_arc(
                    &mut buf,
                    bw,
                    bh,
                    cx,
                    t + ry_top,
                    rx * 0.92,
                    ry_top,
                    PI,
                    2.0 * PI,
                    r,
                );
                draw_seg(&mut buf, bw, bh, l + 0.8, t + ry_top, l + 1.4, m - 2.0, r);
                draw_seg(&mut buf, bw, bh, ri - 0.8, t + ry_top, ri - 1.4, m - 2.0, r);
                draw_seg(&mut buf, bw, bh, l + 1.4, m, ri - 1.4, m, r * 1.20);
                draw_seg(&mut buf, bw, bh, l + 1.4, m + 2.0, l, b - ry_bot, r);
                draw_seg(&mut buf, bw, bh, ri - 1.4, m + 2.0, ri, b - ry_bot, r);
                draw_arc(&mut buf, bw, bh, cx, b - ry_bot, rx, ry_bot, 0.0, PI, r);
            }
            '9' => {
                // 上封闭椭环 + 明确开放的左下空腔 + 底右弧尾（彻底与 `0` 拉开距离）
                draw_arc(
                    &mut buf,
                    bw,
                    bh,
                    cx,
                    t + ry_top,
                    rx,
                    ry_top,
                    PI,
                    2.0 * PI,
                    r,
                );
                draw_seg(&mut buf, bw, bh, l, t + ry_top, l, m - 2.0, r);
                draw_arc(&mut buf, bw, bh, cx, m - 2.0, rx, 3.6, 0.0, PI, r);
                draw_seg(&mut buf, bw, bh, ri, t + ry_top, ri, b - ry_bot, r);
                draw_arc(
                    &mut buf,
                    bw,
                    bh,
                    cx,
                    b - ry_bot,
                    rx,
                    ry_bot,
                    0.0,
                    FRAC_PI_2 + 0.95,
                    r,
                );
            }
            '/' => {
                draw_seg(&mut buf, bw, bh, ri, t + 0.8, l, b - 0.5, r);
            }
            _ => {}
        }

        let tw = (w_norm * CANON_H as f32).round().max(4.0) as usize;
        out.push(GlyphTemplate::from_gray(ch, &buf, bw, bh, tw));
    }

    out.push(make_comma_template());
    out.push(make_colon_template());
    FamilyBank::build(out)
}

/// 精调的离线宽方几何字族（对齐 `Meidinger` 实测 `1.23` 宽体几何比例与斜体 HUD 变体，零游戏资产）
fn build_offline_geometric_banks() -> (FamilyBank, FamilyBank) {
    let bh = 36usize;
    let mut upright = Vec::new();
    let mut italic = Vec::new();

    for ch in DIGIT_SYMBOLS {
        let (w_norm, bw, r) = match ch {
            '1' => (0.68, 24usize, 2.35f32),
            '/' => (0.44, 16usize, 2.00f32),
            _ => (1.23, 44usize, 2.50f32),
        };
        let mut buf = vec![0.0f32; bw * bh];
        let l = r + 1.0;
        let ri = bw as f32 - r - 1.0;
        let t = r + 1.0;
        let b = bh as f32 - r - 1.0;
        let m = bh as f32 * 0.48;
        let cx = bw as f32 * 0.50;
        let c = 5.0f32;

        match ch {
            '0' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l + c, t, r);
                draw_seg(&mut buf, bw, bh, ri - c, t, ri, t + c, r);
                draw_seg(&mut buf, bw, bh, l, b - c, l + c, b, r);
                draw_seg(&mut buf, bw, bh, ri - c, b, ri, b - c, r);
            }
            '1' => {
                draw_seg(&mut buf, bw, bh, l + 1.0, t + 6.0, ri - 2.0, t, r);
                draw_seg(&mut buf, bw, bh, ri - 2.0, t, ri - 2.0, b, r);
            }
            '2' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l, t + c * 0.8, l + c, t, r);
                draw_seg(&mut buf, bw, bh, ri - c, t, ri, t + c, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, m - c * 0.7, r);
                draw_seg(&mut buf, bw, bh, ri - c, m, l + c, m + 2.5, r);
                draw_seg(&mut buf, bw, bh, l, m + 5.0, l, b, r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
            }
            '3' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l, t + c * 0.75, l + c, t, r);
                draw_seg(&mut buf, bw, bh, ri - c, t, ri, t + c, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, m - c * 0.7, r);
                draw_seg(&mut buf, bw, bh, cx - 3.0, m, ri - c * 0.7, m, r);
                draw_seg(&mut buf, bw, bh, ri, m + c * 0.7, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, b - c, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l, b - c * 0.75, l + c, b, r);
            }
            '4' => {
                // Match native Meidinger '4': right-aligned vertical stem + low crossbar (~69% H)
                let vx = ri - 4.2;
                let bar_y = bh as f32 * 0.69;
                draw_seg(&mut buf, bw, bh, vx, t, l + 0.5, bar_y, r);
                draw_seg(&mut buf, bw, bh, l + 0.5, bar_y, ri, bar_y, r);
                draw_seg(&mut buf, bw, bh, vx, t, vx, b, r);
            }
            '5' => {
                let m5 = bh as f32 * 0.42;
                draw_seg(&mut buf, bw, bh, l + 0.5, t, ri - 0.5, t, r);
                draw_seg(&mut buf, bw, bh, l + 0.8, t, l + 0.8, m5, r);
                draw_seg(&mut buf, bw, bh, l + 0.8, m5, ri - c, m5, r);
                draw_seg(&mut buf, bw, bh, ri - c, m5, ri, m5 + c, r);
                draw_seg(&mut buf, bw, bh, ri, m5 + c, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, b - c, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l + 0.5, b - c * 0.55, l + c, b, r);
            }
            '6' => {
                let m6 = bh as f32 * 0.48;
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l + c, t, r);
                draw_seg(&mut buf, bw, bh, ri - c, t, ri, t + c * 0.65, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l, b - c, r);
                draw_seg(&mut buf, bw, bh, l, b - c, l + c, b, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, ri - c, b, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, m6 + c, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, ri - c, m6, ri, m6 + c, r);
                draw_seg(&mut buf, bw, bh, l, m6, ri - c, m6, r);
            }
            '7' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                draw_seg(&mut buf, bw, bh, ri, t, cx - 2.5, b, r);
            }
            '8' => {
                // Match native Meidinger '8': slightly narrower upper bowl, pinched waist,
                // and pronounced center crossbar to separate cleanly from hollow '0'.
                let l_top = l + 1.4;
                let r_top = ri - 1.4;
                let pinch = 3.2f32;
                draw_seg(&mut buf, bw, bh, l_top + c, t, r_top - c, t, r);
                draw_seg(&mut buf, bw, bh, l_top, t + c, l_top + c, t, r);
                draw_seg(&mut buf, bw, bh, r_top - c, t, r_top, t + c, r);
                draw_seg(&mut buf, bw, bh, l_top, t + c, l_top, m - c * 0.7, r);
                draw_seg(&mut buf, bw, bh, r_top, t + c, r_top, m - c * 0.7, r);
                draw_seg(&mut buf, bw, bh, l_top, m - c * 0.7, l + pinch, m, r);
                draw_seg(&mut buf, bw, bh, r_top, m - c * 0.7, ri - pinch, m, r);
                draw_seg(&mut buf, bw, bh, l + pinch, m, ri - pinch, m, r * 1.12);
                draw_seg(&mut buf, bw, bh, l + pinch, m, l, m + c * 0.75, r);
                draw_seg(&mut buf, bw, bh, ri - pinch, m, ri, m + c * 0.75, r);
                draw_seg(&mut buf, bw, bh, l, m + c * 0.75, l, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, m + c * 0.75, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, l, b - c, l + c, b, r);
                draw_seg(&mut buf, bw, bh, ri - c, b, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
            }
            '9' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l + c, t, r);
                draw_seg(&mut buf, bw, bh, ri - c, t, ri, t + c, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l, m - c * 0.7, r);
                draw_seg(&mut buf, bw, bh, l + c, m, ri, m, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, b - c, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
            }
            '/' => {
                draw_seg(&mut buf, bw, bh, ri, t + 1.0, l, b, r * 0.9);
            }
            _ => {}
        }

        let tw = (w_norm * CANON_H as f32).round().max(4.0) as usize;
        upright.push(GlyphTemplate::from_gray(ch, &buf, bw, bh, tw));

        let (ibuf, isw) = shear_gray_buf(&buf, bw, bh, 0.20);
        let itw = ((isw as f32 / bh as f32) * CANON_H as f32).round().max(4.0) as usize;
        italic.push(GlyphTemplate::from_gray(ch, &ibuf, isw, bh, itw));
    }

    upright.push(make_comma_template());
    upright.push(make_colon_template());
    italic.push(make_comma_template());
    italic.push(make_colon_template());

    (FamilyBank::build(upright), FamilyBank::build(italic))
}

/// 精调的离线标准无衬线字族（含直立与右倾 0.20 斜体变体，优先开源 CJK/无衬线字体，缺字体时无缝回退 SDF）
fn build_offline_regular_banks() -> (FamilyBank, FamilyBank) {
    build_offline_regular_banks_with_font(shared_cjk_font())
}

fn build_offline_regular_banks_with_font(
    font: Option<&ab_glyph::FontArc>,
) -> (FamilyBank, FamilyBank) {
    let mut out = Vec::new();
    let mut italic = Vec::new();
    let mut ttf_digit_y_bounds: Option<(f32, f32)> = None;
    if let Some(f) = font {
        use ab_glyph::{Font, PxScale, ScaleFont, point};
        let scale = PxScale::from(48.0f32);
        let scaled = f.as_scaled(scale);
        let baseline = scaled.ascent().ceil() + 4.0;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for ch in '0'..='9' {
            let gid = f.glyph_id(ch);
            let g = gid.with_scale_and_position(scale, point(4.0, baseline));
            if let Some(outlined) = f.outline_glyph(g) {
                let b = outlined.px_bounds();
                min_y = min_y.min(b.min.y);
                max_y = max_y.max(b.max.y);
            }
        }
        if min_y.is_finite() && max_y > min_y + 4.0 {
            ttf_digit_y_bounds = Some((min_y, max_y));
        }
    }

    for ch in DIGIT_SYMBOLS {
        if let Some(f) = font
            && let Some((y_top, y_bot)) = ttf_digit_y_bounds
        {
            use ab_glyph::{Font, PxScale, ScaleFont, point};
            let scale = PxScale::from(48.0f32);
            let scaled = f.as_scaled(scale);
            let baseline = scaled.ascent().ceil() + 4.0;
            let gid = f.glyph_id(ch);
            let g = gid.with_scale_and_position(scale, point(4.0, baseline));
            if let Some(outlined) = f.outline_glyph(g) {
                let b = outlined.px_bounds();
                let bw = (b.max.x - b.min.x).ceil().max(4.0) as usize;
                let bh = (y_bot - y_top).ceil().max(4.0) as usize;
                let y_off = (b.min.y - y_top).round() as i32;
                let mut buf = vec![0.0f32; bw * bh];
                outlined.draw(|gx, gy, cov| {
                    let x = gx as usize;
                    let y = gy as i32 + y_off;
                    if x < bw && y >= 0 && (y as usize) < bh {
                        let idx = y as usize * bw + x;
                        buf[idx] = buf[idx].max(cov);
                    }
                });
                let tw = ((bw as f32 / bh as f32).clamp(0.28, 0.78) * CANON_H as f32)
                    .round()
                    .max(4.0) as usize;
                out.push(GlyphTemplate::from_gray(ch, &buf, bw, bh, tw));
                let (ibuf, isw) = shear_gray_buf(&buf, bw, bh, 0.20);
                let itw = ((isw as f32 / bh as f32).clamp(0.32, 0.96) * CANON_H as f32)
                    .round()
                    .max(4.0) as usize;
                italic.push(GlyphTemplate::from_gray(ch, &ibuf, isw, bh, itw));
                continue;
            }
        }

        // 无系统字体时的纯 SDF 常规无衬线回退（几何比例与笔划粗细对齐 AXIS/无衬线，
        // 避免无 CJK 字体的 Linux CI 环境下 `1`/`7` 匹配得分过低而被窄体误切为 3 位）
        let bh = 36usize;
        let (w_norm, bw, r) = match ch {
            '1' => (0.48, 18usize, 2.35f32),
            '/' => (0.44, 16usize, 1.85f32),
            '7' => (0.62, 24usize, 2.35f32),
            _ => (0.62, 24usize, 2.15f32),
        };
        let mut buf = vec![0.0f32; bw * bh];
        let l = r + 0.8;
        let ri = bw as f32 - r - 0.8;
        let t = r + 0.8;
        let b = bh as f32 - r - 0.8;
        let m = bh as f32 * 0.49;
        let cx = bw as f32 * 0.50;
        let c = 2.6f32;
        match ch {
            '0' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l + c, t, r);
                draw_seg(&mut buf, bw, bh, ri - c, t, ri, t + c, r);
                draw_seg(&mut buf, bw, bh, l, b - c, l + c, b, r);
                draw_seg(&mut buf, bw, bh, ri - c, b, ri, b - c, r);
            }
            '1' => {
                // 靠右垂直竖干 + 清晰左上斜衬线（对齐 FF14 工次/通用无衬线 `1`）
                let stem_x = ri - 0.5;
                draw_seg(&mut buf, bw, bh, l + 0.4, t + 6.5, stem_x, t + 0.2, r);
                draw_seg(&mut buf, bw, bh, stem_x, t, stem_x, b, r);
            }
            '2' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l, t + c * 0.8, l + c, t, r);
                draw_seg(&mut buf, bw, bh, ri - c, t, ri, t + c, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, m - 1.5, r);
                draw_seg(&mut buf, bw, bh, ri, m - 1.5, l, b, r);
                draw_seg(&mut buf, bw, bh, l, b, ri, b, r);
            }
            '3' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l, t + c * 0.8, l + c, t, r);
                draw_seg(&mut buf, bw, bh, ri - c, t, ri, t + c, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, m - c * 0.7, r);
                draw_seg(&mut buf, bw, bh, cx - 2.6, m, ri - c * 0.7, m, r);
                draw_seg(&mut buf, bw, bh, ri, m + c * 0.7, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, b - c, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l, b - c * 0.8, l + c, b, r);
            }
            '4' => {
                let vx = ri - 4.0;
                draw_seg(&mut buf, bw, bh, vx, t, l, m + 5.0, r);
                draw_seg(&mut buf, bw, bh, l, m + 5.0, ri, m + 5.0, r);
                draw_seg(&mut buf, bw, bh, vx, t, vx, b, r);
            }
            '5' => {
                draw_seg(&mut buf, bw, bh, l, t, ri, t, r);
                draw_seg(&mut buf, bw, bh, l, t, l, m, r);
                draw_seg(&mut buf, bw, bh, l, m, ri - c, m, r);
                draw_seg(&mut buf, bw, bh, ri, m + c, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
            }
            '6' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l, b - c, r);
                draw_seg(&mut buf, bw, bh, l, m, ri - c, m, r);
                draw_seg(&mut buf, bw, bh, ri, m + c, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
            }
            '7' => {
                // 贯通平顶横杠 + 清晰向左下斜折（对齐 FF14/常规无衬线 `7`）
                draw_seg(&mut buf, bw, bh, l - 0.4, t, ri + 0.4, t, r);
                draw_seg(&mut buf, bw, bh, ri, t + 0.4, l + 2.8, b, r);
            }
            '8' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l + c, m, ri - c, m, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l, b - c, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, b - c, r);
            }
            '9' => {
                draw_seg(&mut buf, bw, bh, l + c, t, ri - c, t, r);
                draw_seg(&mut buf, bw, bh, l, t + c, l, m - c, r);
                draw_seg(&mut buf, bw, bh, l + c, m, ri, m, r);
                draw_seg(&mut buf, bw, bh, ri, t + c, ri, b - c, r);
                draw_seg(&mut buf, bw, bh, l + c, b, ri - c, b, r);
            }
            '/' => {
                draw_seg(&mut buf, bw, bh, ri, t + 1.0, l, b, r * 0.9);
            }
            _ => {}
        }
        let tw = (w_norm * CANON_H as f32).round().max(4.0) as usize;
        out.push(GlyphTemplate::from_gray(ch, &buf, bw, bh, tw));
        let (ibuf, isw) = shear_gray_buf(&buf, bw, bh, 0.20);
        let itw = ((isw as f32 / bh as f32) * CANON_H as f32).round().max(4.0) as usize;
        italic.push(GlyphTemplate::from_gray(ch, &ibuf, isw, bh, itw));
    }

    if let Some(f) = font
        && let Some((y_top, y_bot)) = ttf_digit_y_bounds
    {
        use ab_glyph::{Font, PxScale, ScaleFont, point};
        let scale = PxScale::from(48.0f32);
        let scaled = f.as_scaled(scale);
        let baseline = scaled.ascent().ceil() + 4.0;
        let gid = f.glyph_id(':');
        let g = gid.with_scale_and_position(scale, point(4.0, baseline));
        if let Some(outlined) = f.outline_glyph(g) {
            let b = outlined.px_bounds();
            let bw = (b.max.x - b.min.x).ceil().max(4.0) as usize;
            let bh = (y_bot - y_top).ceil().max(4.0) as usize;
            let y_off = (b.min.y - y_top).round() as i32;
            let mut buf = vec![0.0f32; bw * bh];
            outlined.draw(|gx, gy, cov| {
                let x = gx as usize;
                let y = gy as i32 + y_off;
                if x < bw && y >= 0 && (y as usize) < bh {
                    let idx = y as usize * bw + x;
                    buf[idx] = buf[idx].max(cov);
                }
            });
            out.push(GlyphTemplate::from_gray(':', &buf, bw, bh, 3));
        }
    }

    out.push(make_italic_serif_one_template());
    out.push(make_comma_template());
    out.push(make_colon_template());
    italic.push(make_italic_serif_one_template());
    italic.push(make_comma_template());
    italic.push(make_colon_template());
    (FamilyBank::build(out), FamilyBank::build(italic))
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;
    use crate::digit_ocr::{DigitReadMode, read_uint_with_bank};

    fn render_ascii_seq(
        glyphs: &[&[&str]],
        gap: u32,
        fg: Rgba<u8>,
        bg: Rgba<u8>,
        pad: u32,
    ) -> RgbaImage {
        let h = glyphs.iter().map(|g| g.len() as u32).max().unwrap_or(1);
        let total_w: u32 = glyphs
            .iter()
            .map(|g| g.iter().map(|r| r.len() as u32).max().unwrap_or(1))
            .sum::<u32>()
            + gap * (glyphs.len().saturating_sub(1) as u32);
        let mut img = RgbaImage::from_pixel(total_w + pad * 2, h + pad * 2, bg);
        let mut cur_x = pad;
        for g in glyphs {
            let gw = g.iter().map(|r| r.len() as u32).max().unwrap_or(1);
            let y_off = pad + (h - g.len() as u32) / 2;
            for (y, row) in g.iter().enumerate() {
                for (x, b) in row.bytes().enumerate() {
                    if b == b'#' {
                        img.put_pixel(cur_x + x as u32, y_off + y as u32, fg);
                    }
                }
            }
            cur_x += gw + gap;
        }
        img
    }

    /// 显式验证无系统 CJK 字体时的纯 SDF 离线回退字库（对应 Ubuntu CI 最小环境），
    /// 防止 `17` 被 `DigitFontFamily::Auto` 下的窄体字族误切为 `712`。
    #[test]
    fn offline_sdf_regular_bank_without_system_font_discriminates_1_and_7_and_17() {
        let condensed = build_offline_condensed_bank();
        let (geometric, geometric_italic) = build_offline_geometric_banks();
        let (regular_sdf, regular_italic_sdf) = build_offline_regular_banks_with_font(None);
        let sdf_only_bank = FontBank {
            is_native: false,
            condensed,
            geometric,
            geometric_italic,
            regular: regular_sdf,
            regular_italic: regular_italic_sdf,
            blocky_regular: build_blocky_bank(BlockyStyle::Regular),
            blocky_condensed: build_blocky_bank(BlockyStyle::Condensed),
            blocky_wide: build_blocky_bank(BlockyStyle::Wide),
        };

        const FF14_STEP_ONE: &[&str] = &[
            "........###",
            ".......####",
            ".....######",
            "...########",
            "###########",
            "######..###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
            "........###",
        ];
        const FF14_SEVEN: &[&str] = &[
            "#############",
            "#############",
            "..........##.",
            ".........###.",
            ".........##..",
            "........###..",
            "........##...",
            ".......###...",
            "......###....",
            "......##.....",
            ".....###.....",
            ".....##......",
            "....###......",
            "....##.......",
            "...###.......",
            "...###.......",
            "..###........",
            "..###........",
            "..###........",
            "..##.........",
            "..##.........",
        ];

        let fg = Rgba([238, 240, 244, 255]);
        let bg = Rgba([38, 38, 42, 255]);
        let cases: &[(&[&[&str]], u32)] = &[
            (&[FF14_STEP_ONE], 1),
            (&[FF14_STEP_ONE, FF14_STEP_ONE], 11),
            (&[FF14_SEVEN], 7),
            (&[FF14_SEVEN, FF14_SEVEN], 77),
            (&[FF14_STEP_ONE, FF14_SEVEN], 17),
            (&[FF14_SEVEN, FF14_STEP_ONE], 71),
        ];

        for &(glyphs, expected) in cases {
            let img = render_ascii_seq(glyphs, 4, fg, bg, 6);
            for family in [DigitFontFamily::Auto, DigitFontFamily::Regular] {
                let res =
                    read_uint_with_bank(&img, DigitReadMode::DarkPanel, family, &sdf_only_bank)
                        .unwrap_or_else(|| {
                            panic!("SDF-only bank failed to read {expected} ({family:?})")
                        });
                assert_eq!(
                    res.value, expected,
                    "SDF-only bank misread {expected} under {family:?}: got {} (conf={:.3})",
                    res.value, res.confidence
                );
            }
        }
    }

    #[test]
    fn offline_sdf_regular_bank_without_system_font_reads_duty_fractions_0_to_4() {
        use crate::digit_ocr::read_fraction_with_bank;

        let condensed = build_offline_condensed_bank();
        let (geometric, geometric_italic) = build_offline_geometric_banks();
        let (regular_sdf, regular_italic_sdf) = build_offline_regular_banks_with_font(None);
        let sdf_only_bank = FontBank {
            is_native: false,
            condensed,
            geometric,
            geometric_italic,
            regular: regular_sdf,
            regular_italic: regular_italic_sdf,
            blocky_regular: build_blocky_bank(BlockyStyle::Regular),
            blocky_condensed: build_blocky_bank(BlockyStyle::Condensed),
            blocky_wide: build_blocky_bank(BlockyStyle::Wide),
        };

        const G0_LARGE: &[&str] = &[
            "..######..",
            ".##....##.",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            "##......##",
            ".##....##.",
            "..######..",
        ];
        const G2_LARGE: &[&str] = &[
            ".########.",
            "##......##",
            "........##",
            "........##",
            ".......##.",
            "......##..",
            ".....##...",
            "....##....",
            "...##.....",
            "..##......",
            ".##.......",
            "##........",
            "##........",
            "##########",
            "##########",
            "##########",
        ];
        const GSLASH_LARGE: &[&str] = &[
            "........##",
            ".......##.",
            ".......##.",
            "......##..",
            "......##..",
            ".....##...",
            ".....##...",
            "....##....",
            "....##....",
            "...##.....",
            "...##.....",
            "..##......",
            "..##......",
            ".##.......",
            ".##.......",
            "##........",
        ];
        const G1: &[&str] = &[
            "...##...", "..###...", ".####...", "...##...", "...##...", "...##...", "...##...",
            "...##...", "...##...", "...##...", "...##...", ".######.",
        ];
        const G2: &[&str] = &[
            ".######.", "##....##", "......##", "......##", ".....##.", "....##..", "...##...",
            "..##....", ".##.....", "##......", "########", "########",
        ];
        const G3: &[&str] = &[
            ".######.", "##....##", "......##", "......##", ".....##.", "..#####.", ".....##.",
            "......##", "......##", "##....##", ".######.", "..####..",
        ];
        const G4: &[&str] = &[
            ".....##.", "....###.", "...####.", "..##.##.", ".##..##.", "##...##.", "########",
            "########", ".....##.", ".....##.", ".....##.", ".....##.",
        ];
        const GSLASH: &[&str] = &[
            "......##", "......##", ".....##.", ".....##.", "....##..", "....##..", "...##...",
            "...##...", "..##....", "..##....", ".##.....", "##......",
        ];

        let draw_hud_frac = |left: &[&str],
                             slash: &[&str],
                             right: &[&str],
                             step: u32,
                             w: u32,
                             h: u32|
         -> RgbaImage {
            let mut img = RgbaImage::from_pixel(w, h, Rgba([150, 120, 88, 255]));
            let glyphs = [left, slash, right];
            for (gi, g) in glyphs.iter().enumerate() {
                let gx0 = 5u32 + (gi as u32) * step;
                let gy0 = 5u32;
                for (y, row) in g.iter().enumerate() {
                    for (x, b) in row.bytes().enumerate() {
                        if b == b'#' {
                            for oy in -1i32..=1 {
                                for ox in -1i32..=1 {
                                    let px = (gx0 + x as u32) as i32 + ox;
                                    let py = (gy0 + y as u32) as i32 + oy;
                                    if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                                        img.put_pixel(
                                            px as u32,
                                            py as u32,
                                            Rgba([18, 18, 22, 255]),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                for (y, row) in g.iter().enumerate() {
                    for (x, b) in row.bytes().enumerate() {
                        if b == b'#' {
                            img.put_pixel(
                                gx0 + x as u32,
                                gy0 + y as u32,
                                Rgba([248, 248, 250, 255]),
                            );
                        }
                    }
                }
            }
            img
        };

        for (label, img, exp_c, exp_m) in [
            (
                "0/2_16px",
                draw_hud_frac(G0_LARGE, GSLASH_LARGE, G2_LARGE, 12, 46, 26),
                0u32,
                2u32,
            ),
            ("1/2", draw_hud_frac(G1, GSLASH, G2, 10, 40, 23), 1, 2),
            ("2/2", draw_hud_frac(G2, GSLASH, G2, 10, 40, 23), 2, 2),
            ("3/4", draw_hud_frac(G3, GSLASH, G4, 10, 40, 23), 3, 4),
            ("4/4", draw_hud_frac(G4, GSLASH, G4, 10, 40, 23), 4, 4),
        ] {
            let r = read_fraction_with_bank(
                &img,
                DigitReadMode::HudOverlay,
                DigitFontFamily::Regular,
                &sdf_only_bank,
            )
            .unwrap_or_else(|| panic!("[{label}] SDF-only Regular failed to read"));
            assert_eq!(
                (r.pair.current, r.pair.max),
                (exp_c, exp_m),
                "[{label}] SDF-only Regular misread: {r:?}"
            );
        }
    }
}
