//! Zero-leftover binary `.uld` parser (`uldh0100` / `atkh0100` / `ashd0101` / `tphd0100` /
//! `cohd0100` / `tlhd0100` / `wdhd0100`) and Timeline keyframe evaluator.
//!
//! Verified to leave `leftover == 0` across all components, timelines, and widgets of CN 7.55
//! `Synthesis.uld`, `WKSRecipeNotebook.uld`, and `RecipeNoteBook.uld`.

use std::collections::{HashMap, HashSet};

use thiserror::Error;

/// Errors returned while decoding `.uld` binary payloads.
#[derive(Debug, Error)]
pub enum UldError {
    #[error("invalid ULD data: {0}")]
    InvalidData(&'static str),
    #[error("truncated ULD buffer at offset {offset:#x} (need {need} bytes, have {have})")]
    Truncated {
        offset: usize,
        need: usize,
        have: usize,
    },
    #[error("unexpected section magic at offset {offset:#x}: {magic:?}")]
    UnexpectedMagic { offset: usize, magic: [u8; 4] },
}

fn check_range(raw: &[u8], off: usize, len: usize) -> Result<&[u8], UldError> {
    let end = off
        .checked_add(len)
        .ok_or(UldError::InvalidData("offset overflow"))?;
    raw.get(off..end).ok_or(UldError::Truncated {
        offset: off,
        need: len,
        have: raw.len().saturating_sub(off),
    })
}

fn r_u8(raw: &[u8], off: usize) -> Result<u8, UldError> {
    Ok(check_range(raw, off, 1)?[0])
}
fn r_i8(raw: &[u8], off: usize) -> Result<i8, UldError> {
    Ok(check_range(raw, off, 1)?[0] as i8)
}
fn r_u16(raw: &[u8], off: usize) -> Result<u16, UldError> {
    let s = check_range(raw, off, 2)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}
fn r_i16(raw: &[u8], off: usize) -> Result<i16, UldError> {
    let s = check_range(raw, off, 2)?;
    Ok(i16::from_le_bytes([s[0], s[1]]))
}
fn r_u32(raw: &[u8], off: usize) -> Result<u32, UldError> {
    let s = check_range(raw, off, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn r_i32(raw: &[u8], off: usize) -> Result<i32, UldError> {
    let s = check_range(raw, off, 4)?;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn r_f32(raw: &[u8], off: usize) -> Result<f32, UldError> {
    let s = check_range(raw, off, 4)?;
    Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Asset table entry from `ashd0101` (56 B) or `ashd0100` (48 B).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UldAsset {
    pub id: u32,
    pub path: String,
    /// 7-bit `ColorThemeType` bitmask (`bit k` -> `theme_id = k + 1` redirects to `%simg%02d/%s`).
    pub theme_flag: u32,
}

/// One sprite sub-rectangle inside a `PartsList` (`tphd0100`, 12 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UldPart {
    pub idx: usize,
    pub asset_id: u32,
    pub u: u16,
    pub v: u16,
    pub w: u16,
    pub h: u16,
}

/// A named list of sprite parts (`tphd0100`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UldPartsList {
    pub id: u32,
    pub parts: Vec<UldPart>,
}

/// `AtkImageNode` subclass payload (`type == 2`, +12 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageNodeData {
    pub parts_list_id: u32,
    pub part_id: u32,
    pub flip_h: u8,
    pub flip_v: u8,
    /// `1` = Tile/Stretch, `2` = Clamp, `3` = `D3D11_TEXTURE_ADDRESS_MIRROR`.
    pub wrap: u8,
    pub blend_mode: u8,
}

/// `AtkTextNode` subclass payload (`type == 3`, +24 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextNodeData {
    pub text_id: u32,
    pub color_raw: u32,
    pub edge_raw: u32,
    /// `col = alignment % 3` (0=Left, 1=Center, 2=Right); `row = alignment / 3` (0=Top, 1=Middle, 2=Bottom).
    pub alignment: u8,
    pub unk09: u8,
    /// `0=AXIS/ChnAXIS, 1=MiedingerMid, 2=Meidinger, 3=TrumpGothic, 4=Jupiter`.
    pub font_type: u8,
    pub font_size: u8,
    pub text_flags: u8,
    pub text_flags2: u8,
    pub char_spacing: i8,
    pub line_spacing: u8,
    /// `bit1 (0x02)`: `color_raw` is a `UIColor` row ID; `bit2 (0x04)`: `edge_raw` is a `UIColor` row ID.
    pub sheet_flags: u8,
}

impl TextNodeData {
    pub const fn uses_uicolor_fg(&self) -> bool {
        (self.sheet_flags & 0x02) != 0
    }

    pub const fn uses_uicolor_edge(&self) -> bool {
        (self.sheet_flags & 0x04) != 0
    }

    pub const fn has_edge(&self) -> bool {
        (self.text_flags & 0x04) != 0
    }

    /// `text_flags & 0x80` (`Emboss` / DropShadow): renders a 1 logical px downward drop shadow
    /// without a full 12-tap halo.
    pub const fn has_drop_shadow(&self) -> bool {
        (self.text_flags & 0x80) != 0
    }

    /// Decode raw straight RGBA when `sheet_flags & 0x02 == 0` (stored as ABGR/RGBA LE u32).
    pub const fn raw_color_rgba(raw: u32) -> [u8; 4] {
        [
            (raw & 0xFF) as u8,
            ((raw >> 8) & 0xFF) as u8,
            ((raw >> 16) & 0xFF) as u8,
            ((raw >> 24) & 0xFF) as u8,
        ]
    }
}

/// `AtkNineGridNode` subclass payload (`type == 4`, +20 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NineGridNodeData {
    pub parts_list_id: u32,
    pub part_id: u32,
    /// `0` = Divide (single part split into 9 slices), `1` = Compose (9 consecutive parts `part_id..+9`).
    pub parts_type: u8,
    /// `0` = Scale (bilinear stretch), `1` = Tile.
    pub render_type: u8,
    pub top: i16,
    pub bottom: i16,
    pub left: i16,
    pub right: i16,
    pub blend_mode: u8,
    pub unk13: u8,
}

/// `AtkCounterNode` subclass payload (`type == 5`, +16 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CounterNodeData {
    pub parts_list_id: u32,
    pub part_id: u32,
    pub number_width: u8,
    pub comma_width: u8,
    pub separator_width: u8,
    pub alignment: u8,
}

/// Component instance node payload (`type >= 1000`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentInstData {
    pub component_id: u32,
    pub raw_extra: Vec<u8>,
    /// Optional `exd/addon` text override stored at `+12` (e.g. Button / Window title).
    pub text_id_override: Option<u32>,
}

/// Typed subclass payload of a [`UldNode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UldNodePayload {
    Res,
    Image(ImageNodeData),
    Text(TextNodeData),
    NineGrid(NineGridNodeData),
    Counter(CounterNodeData),
    Collision,
    Component(ComponentInstData),
    Unknown(Vec<u8>),
}

/// Node visibility/layout flags (`UldNode::flags`).
pub const NODE_FLAG_VISIBLE: u16 = 0x0010;
pub const NODE_FLAG_ENABLED: u16 = 0x0020;
pub const NODE_FLAG_CLIP: u16 = 0x0040;
pub const NODE_FLAG_FILL: u16 = 0x0080;

/// Single ULD scene graph node (88 B base + subclass payload).
#[derive(Debug, Clone, PartialEq)]
pub struct UldNode {
    pub id: u32,
    pub parent_id: u32,
    pub next_sibling: u32,
    pub prev_sibling: u32,
    pub child_id: u32,
    pub type_id: i32,
    pub size: u32,
    pub x: i16,
    pub y: i16,
    pub w: u16,
    pub h: u16,
    pub rot_deg: f32,
    pub sx: f32,
    pub sy: f32,
    pub ox: i16,
    pub oy: i16,
    pub prio: u16,
    pub flags: u16,
    pub mul_rgb: [u16; 3],
    pub add_rgb: [i16; 3],
    pub alpha: u8,
    pub clip_cnt: u8,
    pub timeline_id: u16,
    pub payload: UldNodePayload,
}

impl UldNode {
    pub const fn is_visible(&self) -> bool {
        (self.flags & NODE_FLAG_VISIBLE) != 0
    }

    pub fn as_image(&self) -> Option<&ImageNodeData> {
        match &self.payload {
            UldNodePayload::Image(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_text(&self) -> Option<&TextNodeData> {
        match &self.payload {
            UldNodePayload::Text(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_ninegrid(&self) -> Option<&NineGridNodeData> {
        match &self.payload {
            UldNodePayload::NineGrid(d) => Some(d),
            _ => None,
        }
    }
}

/// Reusable UI component definition (`cohd0100`).
#[derive(Debug, Clone, PartialEq)]
pub struct UldComponent {
    pub id: u32,
    pub flags: [u8; 3],
    pub comp_type: u8,
    pub node_count: u32,
    pub size: u16,
    pub node_off: u16,
    pub comp_extra: Vec<u8>,
    pub leftover: usize,
    pub nodes: Vec<UldNode>,
}

impl UldComponent {
    pub fn node(&self, id: u32) -> Option<&UldNode> {
        self.nodes.iter().find(|n| n.id == id)
    }
}

/// Top-level widget instance tree (`wdhd0100`).
#[derive(Debug, Clone, PartialEq)]
pub struct UldWidget {
    pub id: u32,
    pub align: u32,
    pub x: i16,
    pub y: i16,
    pub node_count: u16,
    pub size: u16,
    pub leftover: usize,
    pub nodes: Vec<UldNode>,
}

impl UldWidget {
    pub fn node(&self, id: u32) -> Option<&UldNode> {
        self.nodes.iter().find(|n| n.id == id)
    }
}

/// Decoded keyframe value in `tlhd0100`.
#[derive(Debug, Clone, PartialEq)]
pub enum KeyValue {
    /// `usage=0, type=1` -> `(x, y)` logical position.
    Position(f32, f32),
    /// `usage=1, type=0` -> rotation in radians.
    RotationRad(f32),
    /// `usage=2, type=1` -> `(sx, sy)` scale factors.
    Scale(f32, f32),
    /// `usage=3, type=6` -> `0..=255` alpha.
    Alpha(u8),
    /// `usage=4, type=24` -> `(mul_rgb, add_rgb)`.
    Color { mul_rgb: [u16; 3], add_rgb: [i16; 3] },
    /// `usage=5, type=12` -> part index override.
    PartId(u32),
    /// `usage=5/6, type=18` -> `UIColor` row or direct color ref `(uicolor_row, flag)`.
    TextColorRef { row: u16, flag: u16 },
    /// `usage=0, type=25` -> label/jump instruction `(label_id, jump_cmd, jump_target)`.
    Label {
        label_id: u16,
        jump_cmd: u8,
        jump_target: u8,
    },
    /// Unclassified raw keyframe payload.
    Raw(Vec<u8>),
}

/// Single keyframe inside a [`KeyGroup`].
#[derive(Debug, Clone, PartialEq)]
pub struct KeyFrame {
    pub time: u32,
    pub size: u16,
    /// `0` = step/hold, `>= 1` = linear/bezier interpolation.
    pub interp: u8,
    pub unk: u8,
    pub value: KeyValue,
}

/// One animated property channel inside a [`FrameSet`].
#[derive(Debug, Clone, PartialEq)]
pub struct KeyGroup {
    pub usage: u16,
    pub key_type: u16,
    pub size: u16,
    pub keyframes: Vec<KeyFrame>,
}

/// One timeline track segment (`[start, end]` inclusive frame range).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameSet {
    pub start: u32,
    pub end: u32,
    pub size: u32,
    pub keygroups: Vec<KeyGroup>,
}

/// Complete animation timeline (`tlhd0100`).
#[derive(Debug, Clone, PartialEq)]
pub struct UldTimeline {
    pub id: u32,
    pub size: u32,
    pub fs1: Vec<FrameSet>,
    pub fs2: Vec<FrameSet>,
    pub leftover: usize,
}

/// Evaluated property overrides at a specific timeline frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EvaluatedTimeline {
    pub active: bool,
    pub position: Option<(f32, f32)>,
    pub rotation_rad: Option<f32>,
    pub scale: Option<(f32, f32)>,
    pub alpha: Option<u8>,
    pub mul_rgb: Option<[u16; 3]>,
    pub add_rgb: Option<[i16; 3]>,
    pub part_id: Option<u32>,
    pub text_uicolor: Option<u16>,
    pub edge_uicolor: Option<u16>,
}

impl UldTimeline {
    /// Look up the start frame of a label ID (`101..=111`, etc.) in `fs2`.
    pub fn find_label_frame(&self, label_id: u16) -> Option<u32> {
        for fs in &self.fs2 {
            for kg in &fs.keygroups {
                for kf in &kg.keyframes {
                    if let KeyValue::Label {
                        label_id: lid, ..
                    } = kf.value
                        && lid == label_id
                    {
                        return Some(kf.time);
                    }
                }
            }
        }
        None
    }

    /// Evaluate all animated property channels at `frame` (`1.0`-based).
    pub fn evaluate(&self, frame: f32) -> EvaluatedTimeline {
        let mut out = EvaluatedTimeline::default();
        for fs in &self.fs1 {
            if frame < fs.start as f32 || frame > fs.end as f32 {
                continue;
            }
            out.active = true;
            for kg in &fs.keygroups {
                if kg.keyframes.is_empty() {
                    continue;
                }
                let (k0, k1, t) = locate_keyframe_span(&kg.keyframes, frame);
                match (&k0.value, &k1.value) {
                    (KeyValue::Position(x0, y0), KeyValue::Position(x1, y1)) => {
                        out.position = Some((lerp(*x0, *x1, t), lerp(*y0, *y1, t)));
                    }
                    (KeyValue::RotationRad(r0), KeyValue::RotationRad(r1)) => {
                        out.rotation_rad = Some(lerp(*r0, *r1, t));
                    }
                    (KeyValue::Scale(sx0, sy0), KeyValue::Scale(sx1, sy1)) => {
                        out.scale = Some((lerp(*sx0, *sx1, t), lerp(*sy0, *sy1, t)));
                    }
                    (KeyValue::Alpha(a0), KeyValue::Alpha(a1)) => {
                        let a = lerp(f32::from(*a0), f32::from(*a1), t)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        out.alpha = Some(a);
                    }
                    (
                        KeyValue::Color {
                            mul_rgb: m0,
                            add_rgb: a0,
                        },
                        KeyValue::Color {
                            mul_rgb: m1,
                            add_rgb: a1,
                        },
                    ) => {
                        out.mul_rgb = Some([
                            lerp(f32::from(m0[0]), f32::from(m1[0]), t)
                                .round()
                                .clamp(0.0, 65535.0) as u16,
                            lerp(f32::from(m0[1]), f32::from(m1[1]), t)
                                .round()
                                .clamp(0.0, 65535.0) as u16,
                            lerp(f32::from(m0[2]), f32::from(m1[2]), t)
                                .round()
                                .clamp(0.0, 65535.0) as u16,
                        ]);
                        out.add_rgb = Some([
                            lerp(f32::from(a0[0]), f32::from(a1[0]), t)
                                .round()
                                .clamp(-255.0, 255.0) as i16,
                            lerp(f32::from(a0[1]), f32::from(a1[1]), t)
                                .round()
                                .clamp(-255.0, 255.0) as i16,
                            lerp(f32::from(a0[2]), f32::from(a1[2]), t)
                                .round()
                                .clamp(-255.0, 255.0) as i16,
                        ]);
                    }
                    (KeyValue::PartId(p0), _) => {
                        out.part_id = Some(*p0);
                    }
                    (KeyValue::TextColorRef { row, .. }, _) => {
                        if kg.usage == 5 {
                            out.text_uicolor = Some(*row);
                        } else if kg.usage == 6 {
                            out.edge_uicolor = Some(*row);
                        }
                    }
                    _ => {}
                }
            }
        }
        out
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn locate_keyframe_span(kfs: &[KeyFrame], frame: f32) -> (&KeyFrame, &KeyFrame, f32) {
    debug_assert!(!kfs.is_empty());
    if frame <= kfs[0].time as f32 || kfs.len() == 1 {
        return (&kfs[0], &kfs[0], 0.0);
    }
    for pair in kfs.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        if frame <= b.time as f32 {
            if a.interp == 0 || b.time <= a.time {
                return (a, a, 0.0);
            }
            let t = ((frame - a.time as f32) / (b.time - a.time) as f32).clamp(0.0, 1.0);
            return (a, b, t);
        }
    }
    let last = kfs.last().expect("non-empty");
    (last, last, 0.0)
}

/// Complete parsed `.uld` document.
#[derive(Debug, Clone)]
pub struct UldFile {
    pub magic: String,
    pub byte_size: usize,
    pub assets: Vec<UldAsset>,
    pub parts_lists: Vec<UldPartsList>,
    pub components: Vec<UldComponent>,
    pub timelines: Vec<UldTimeline>,
    pub widgets: Vec<UldWidget>,
    pub wdhd_end: usize,
    asset_index: HashMap<u32, usize>,
    parts_list_index: HashMap<u32, usize>,
    component_index: HashMap<u32, usize>,
    timeline_index: HashMap<u32, usize>,
}

impl UldFile {
    /// Parse a raw `.uld` file buffer with full bounds checking and leftover tracking.
    pub fn parse(raw: &[u8]) -> Result<Self, UldError> {
        let hdr = check_range(raw, 0, 16)?;
        if &hdr[0..4] != b"uldh" {
            return Err(UldError::UnexpectedMagic {
                offset: 0,
                magic: [hdr[0], hdr[1], hdr[2], hdr[3]],
            });
        }
        let magic = String::from_utf8_lossy(&hdr[0..8]).into_owned();
        let off_atk0 = r_u32(raw, 8)? as usize;
        let off_atk1 = r_u32(raw, 12)? as usize;

        let mut assets = Vec::new();
        let mut parts_lists = Vec::new();
        let mut components = Vec::new();
        let mut timelines = Vec::new();
        let mut widgets = Vec::new();
        let mut wdhd_end = 0usize;

        for base in [off_atk0, off_atk1] {
            if base == 0 {
                continue;
            }
            let ah = check_range(raw, base, 32)?;
            if &ah[0..4] != b"atkh" {
                return Err(UldError::UnexpectedMagic {
                    offset: base,
                    magic: [ah[0], ah[1], ah[2], ah[3]],
                });
            }
            for i in 0..6usize {
                let rel = r_u32(raw, base + 8 + i * 4)? as usize;
                if rel == 0 {
                    continue;
                }
                let o = base
                    .checked_add(rel)
                    .ok_or(UldError::InvalidData("section offset overflow"))?;
                let tag = check_range(raw, o, 4)?;
                match tag {
                    b"ashd" => assets = parse_ashd(raw, o)?,
                    b"tphd" => parts_lists = parse_tphd(raw, o)?,
                    b"cohd" => components = parse_cohd(raw, o)?,
                    b"tlhd" => timelines = parse_tlhd(raw, o)?,
                    b"wdhd" => {
                        let (ws, end) = parse_wdhd(raw, o)?;
                        widgets = ws;
                        wdhd_end = end;
                    }
                    _ => {}
                }
            }
        }

        let asset_index = assets
            .iter()
            .enumerate()
            .map(|(i, a)| (a.id, i))
            .collect();
        let parts_list_index = parts_lists
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id, i))
            .collect();
        let component_index = components
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id, i))
            .collect();
        let timeline_index = timelines
            .iter()
            .enumerate()
            .map(|(i, t)| (t.id, i))
            .collect();

        Ok(Self {
            magic,
            byte_size: raw.len(),
            assets,
            parts_lists,
            components,
            timelines,
            widgets,
            wdhd_end,
            asset_index,
            parts_list_index,
            component_index,
            timeline_index,
        })
    }

    pub fn asset(&self, id: u32) -> Option<&UldAsset> {
        self.asset_index.get(&id).map(|&i| &self.assets[i])
    }

    pub fn parts_list(&self, id: u32) -> Option<&UldPartsList> {
        self.parts_list_index
            .get(&id)
            .map(|&i| &self.parts_lists[i])
    }

    pub fn part(&self, parts_list_id: u32, part_idx: usize) -> Option<UldPart> {
        self.parts_list(parts_list_id)?
            .parts
            .get(part_idx)
            .copied()
    }

    pub fn component(&self, id: u32) -> Option<&UldComponent> {
        self.component_index.get(&id).map(|&i| &self.components[i])
    }

    pub fn timeline(&self, id: u32) -> Option<&UldTimeline> {
        self.timeline_index.get(&id).map(|&i| &self.timelines[i])
    }

    pub fn primary_widget(&self) -> Option<&UldWidget> {
        self.widgets.first()
    }

    /// Verify zero leftover bytes across every component, timeline, and widget, and `wdhd_end == byte_size`.
    pub fn total_leftover_bytes(&self) -> usize {
        let c: usize = self.components.iter().map(|x| x.leftover).sum();
        let t: usize = self.timelines.iter().map(|x| x.leftover).sum();
        let w: usize = self.widgets.iter().map(|x| x.leftover).sum();
        let tail = self.byte_size.saturating_sub(self.wdhd_end);
        c + t + w + tail
    }
}

/// Return child node IDs of `parent_id` in FFXIV's exact bottom-to-top draw order
/// (walking `prev_sibling` starting from `parent.child_id`, with `next_sibling` fallback).
pub fn children_bottom_to_top(nodes: &[UldNode], parent_id: u32) -> Vec<u32> {
    let by_id: HashMap<u32, &UldNode> = nodes.iter().map(|n| (n.id, n)).collect();
    let Some(parent) = by_id.get(&parent_id) else {
        return Vec::new();
    };
    if parent.child_id == 0 || !by_id.contains_key(&parent.child_id) {
        return Vec::new();
    }

    let mut ordered = Vec::new();
    let mut seen = HashSet::new();
    let mut cur = parent.child_id;
    while cur != 0 && by_id.contains_key(&cur) && seen.insert(cur) {
        ordered.push(cur);
        cur = by_id[&cur].prev_sibling;
    }

    let expected_count = nodes.iter().filter(|n| n.parent_id == parent_id).count();
    if ordered.len() < expected_count {
        let mut cur = parent.child_id;
        while cur != 0 && by_id.contains_key(&cur) {
            if seen.insert(cur) {
                ordered.push(cur);
            }
            cur = by_id[&cur].next_sibling;
        }
    }
    ordered
}

fn parse_ashd(raw: &[u8], off: usize) -> Result<Vec<UldAsset>, UldError> {
    let sig = check_range(raw, off, 8)?;
    let is_0101 = &sig[4..8] == b"0101";
    let entry_size = if is_0101 { 56usize } else { 48usize };
    let path_len = if is_0101 { 48usize } else { 44usize };
    let count = r_u32(raw, off + 8)? as usize;
    let mut p = off + 16;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let _ = check_range(raw, p, entry_size)?;
        let id = r_u32(raw, p)?;
        let path_bytes = &raw[p + 4..p + 4 + path_len];
        let nul = path_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(path_bytes.len());
        let path = String::from_utf8_lossy(&path_bytes[..nul]).into_owned();
        let theme_flag = if is_0101 { r_u32(raw, p + 52)? } else { 0 };
        out.push(UldAsset {
            id,
            path,
            theme_flag,
        });
        p += entry_size;
    }
    Ok(out)
}

fn parse_tphd(raw: &[u8], off: usize) -> Result<Vec<UldPartsList>, UldError> {
    let _ = check_range(raw, off, 16)?;
    let count = r_u32(raw, off + 8)? as usize;
    let mut p = off + 16;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let pl_start = p;
        let id = r_u32(raw, p)?;
        let part_cnt = r_u32(raw, p + 4)? as usize;
        let pl_sz = r_u32(raw, p + 8)? as usize;
        if pl_sz < 12 {
            return Err(UldError::InvalidData("parts_list size < 12"));
        }
        let _ = check_range(raw, pl_start, pl_sz)?;
        p += 12;
        let mut parts = Vec::with_capacity(part_cnt);
        for idx in 0..part_cnt {
            let asset_id = r_u32(raw, p)?;
            let u = r_u16(raw, p + 4)?;
            let v = r_u16(raw, p + 6)?;
            let w = r_u16(raw, p + 8)?;
            let h = r_u16(raw, p + 10)?;
            parts.push(UldPart {
                idx,
                asset_id,
                u,
                v,
                w,
                h,
            });
            p += 12;
        }
        out.push(UldPartsList { id, parts });
        p = pl_start + pl_sz;
    }
    Ok(out)
}

fn parse_node(raw: &[u8], pos: usize) -> Result<(UldNode, usize), UldError> {
    let _ = check_range(raw, pos, 0x58)?;
    let id = r_u32(raw, pos)?;
    let parent_id = r_u32(raw, pos + 4)?;
    let next_sibling = r_u32(raw, pos + 8)?;
    let prev_sibling = r_u32(raw, pos + 12)?;
    let child_id = r_u32(raw, pos + 16)?;
    let type_id = r_i32(raw, pos + 20)?;
    let size = r_u32(raw, pos + 24)?;
    let size_usize = size as usize;
    if size_usize < 0x58 {
        return Err(UldError::InvalidData("node size < 0x58"));
    }
    let _ = check_range(raw, pos, size_usize)?;

    let x = r_i16(raw, pos + 0x2c)?;
    let y = r_i16(raw, pos + 0x2e)?;
    let w = r_u16(raw, pos + 0x30)?;
    let h = r_u16(raw, pos + 0x32)?;
    let rot_deg = r_f32(raw, pos + 0x34)?;
    let sx = r_f32(raw, pos + 0x38)?;
    let sy = r_f32(raw, pos + 0x3c)?;
    let ox = r_i16(raw, pos + 0x40)?;
    let oy = r_i16(raw, pos + 0x42)?;
    let prio = r_u16(raw, pos + 0x44)?;
    let flags = r_u16(raw, pos + 0x46)?;
    let mul_rgb = [
        r_u16(raw, pos + 0x48)?,
        r_u16(raw, pos + 0x4a)?,
        r_u16(raw, pos + 0x4c)?,
    ];
    let add_rgb = [
        r_i16(raw, pos + 0x4e)?,
        r_i16(raw, pos + 0x50)?,
        r_i16(raw, pos + 0x52)?,
    ];
    let alpha = r_u8(raw, pos + 0x54)?;
    let clip_cnt = r_u8(raw, pos + 0x55)?;
    let timeline_id = r_u16(raw, pos + 0x56)?;

    let ex_off = pos + 0x58;
    let ex_len = size_usize - 0x58;
    let payload = match type_id {
        1 => UldNodePayload::Res,
        2 if ex_len >= 12 => UldNodePayload::Image(ImageNodeData {
            parts_list_id: r_u32(raw, ex_off)?,
            part_id: r_u32(raw, ex_off + 4)?,
            flip_h: r_u8(raw, ex_off + 8)?,
            flip_v: r_u8(raw, ex_off + 9)?,
            wrap: r_u8(raw, ex_off + 10)?,
            blend_mode: r_u8(raw, ex_off + 11)?,
        }),
        3 if ex_len >= 24 => UldNodePayload::Text(TextNodeData {
            text_id: r_u32(raw, ex_off)?,
            color_raw: r_u32(raw, ex_off + 4)?,
            alignment: r_u8(raw, ex_off + 8)?,
            unk09: r_u8(raw, ex_off + 9)?,
            font_type: r_u8(raw, ex_off + 10)?,
            font_size: r_u8(raw, ex_off + 11)?,
            edge_raw: r_u32(raw, ex_off + 12)?,
            text_flags: r_u8(raw, ex_off + 16)?,
            text_flags2: r_u8(raw, ex_off + 17)?,
            char_spacing: r_i8(raw, ex_off + 18)?,
            line_spacing: r_u8(raw, ex_off + 19)?,
            sheet_flags: r_u8(raw, ex_off + 20)?,
        }),
        4 if ex_len >= 20 => UldNodePayload::NineGrid(NineGridNodeData {
            parts_list_id: r_u32(raw, ex_off)?,
            part_id: r_u32(raw, ex_off + 4)?,
            parts_type: r_u8(raw, ex_off + 8)?,
            render_type: r_u8(raw, ex_off + 9)?,
            top: r_i16(raw, ex_off + 10)?,
            bottom: r_i16(raw, ex_off + 12)?,
            left: r_i16(raw, ex_off + 14)?,
            right: r_i16(raw, ex_off + 16)?,
            blend_mode: r_u8(raw, ex_off + 18)?,
            unk13: r_u8(raw, ex_off + 19)?,
        }),
        5 if ex_len >= 16 => UldNodePayload::Counter(CounterNodeData {
            parts_list_id: r_u32(raw, ex_off)?,
            part_id: r_u32(raw, ex_off + 4)?,
            number_width: r_u8(raw, ex_off + 8)?,
            comma_width: r_u8(raw, ex_off + 9)?,
            separator_width: r_u8(raw, ex_off + 10)?,
            alignment: r_u8(raw, ex_off + 11)?,
        }),
        8 => UldNodePayload::Collision,
        t if t >= 1000 => {
            let extra = raw[ex_off..ex_off + ex_len].to_vec();
            let text_id_override = if ex_len >= 16 {
                let tid = r_u32(raw, ex_off + 12)?;
                (tid != 0).then_some(tid)
            } else {
                None
            };
            UldNodePayload::Component(ComponentInstData {
                component_id: t as u32,
                raw_extra: extra,
                text_id_override,
            })
        }
        _ => UldNodePayload::Unknown(raw[ex_off..ex_off + ex_len].to_vec()),
    };

    Ok((
        UldNode {
            id,
            parent_id,
            next_sibling,
            prev_sibling,
            child_id,
            type_id,
            size,
            x,
            y,
            w,
            h,
            rot_deg,
            sx,
            sy,
            ox,
            oy,
            prio,
            flags,
            mul_rgb,
            add_rgb,
            alpha,
            clip_cnt,
            timeline_id,
            payload,
        },
        pos + size_usize,
    ))
}

fn parse_cohd(raw: &[u8], off: usize) -> Result<Vec<UldComponent>, UldError> {
    let _ = check_range(raw, off, 16)?;
    let count = r_u32(raw, off + 8)? as usize;
    let mut p = off + 16;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let c_start = p;
        let _ = check_range(raw, c_start, 16)?;
        let id = r_u32(raw, p)?;
        let flags = [r_u8(raw, p + 4)?, r_u8(raw, p + 5)?, r_u8(raw, p + 6)?];
        let comp_type = r_u8(raw, p + 7)?;
        let node_count = r_u32(raw, p + 8)?;
        let size = r_u16(raw, p + 12)?;
        let node_off = r_u16(raw, p + 14)?;
        let size_usize = usize::from(size);
        let node_off_usize = usize::from(node_off);
        if node_off_usize < 16 || node_off_usize > size_usize {
            return Err(UldError::InvalidData("invalid component node_off"));
        }
        let _ = check_range(raw, c_start, size_usize)?;
        let comp_extra = raw[c_start + 16..c_start + node_off_usize].to_vec();
        let mut np = c_start + node_off_usize;
        let mut nodes = Vec::with_capacity(node_count as usize);
        for _ in 0..node_count {
            let (nd, next_p) = parse_node(raw, np)?;
            nodes.push(nd);
            np = next_p;
        }
        let c_end = c_start + size_usize;
        let leftover = c_end.saturating_sub(np);
        out.push(UldComponent {
            id,
            flags,
            comp_type,
            node_count,
            size,
            node_off,
            comp_extra,
            leftover,
            nodes,
        });
        p = c_end;
    }
    Ok(out)
}

fn parse_framesets(
    raw: &[u8],
    count: usize,
    mut p: usize,
) -> Result<(Vec<FrameSet>, usize), UldError> {
    let mut fsets = Vec::with_capacity(count);
    for _ in 0..count {
        let fs_start = p;
        let _ = check_range(raw, fs_start, 16)?;
        let start = r_u32(raw, p)?;
        let end = r_u32(raw, p + 4)?;
        let fs_size = r_u32(raw, p + 8)? as usize;
        let kg_cnt = r_u32(raw, p + 12)? as usize;
        if fs_size < 16 {
            return Err(UldError::InvalidData("frameset size < 16"));
        }
        let _ = check_range(raw, fs_start, fs_size)?;
        p += 16;
        let mut keygroups = Vec::with_capacity(kg_cnt);
        for _ in 0..kg_cnt {
            let kg_start = p;
            let _ = check_range(raw, kg_start, 8)?;
            let usage = r_u16(raw, p)?;
            let key_type = r_u16(raw, p + 2)?;
            let kg_size = r_u16(raw, p + 4)? as usize;
            let kf_cnt = r_u16(raw, p + 6)? as usize;
            if kg_size < 8 {
                return Err(UldError::InvalidData("keygroup size < 8"));
            }
            let _ = check_range(raw, kg_start, kg_size)?;
            p += 8;
            let mut keyframes = Vec::with_capacity(kf_cnt);
            for _ in 0..kf_cnt {
                let _ = check_range(raw, p, 8)?;
                let time = r_u32(raw, p)?;
                let kf_size = r_u16(raw, p + 4)?;
                let interp = r_u8(raw, p + 6)?;
                let unk = r_u8(raw, p + 7)?;
                let kf_sz_usize = usize::from(kf_size);
                if kf_sz_usize < 8 {
                    return Err(UldError::InvalidData("keyframe size < 8"));
                }
                let val_raw = check_range(raw, p + 8, kf_sz_usize - 8)?;
                let value = decode_key_value(usage, key_type, val_raw)?;
                keyframes.push(KeyFrame {
                    time,
                    size: kf_size,
                    interp,
                    unk,
                    value,
                });
                p += kf_sz_usize;
            }
            keygroups.push(KeyGroup {
                usage,
                key_type,
                size: kg_size as u16,
                keyframes,
            });
            p = kg_start + kg_size;
        }
        fsets.push(FrameSet {
            start,
            end,
            size: fs_size as u32,
            keygroups,
        });
        p = fs_start + fs_size;
    }
    Ok((fsets, p))
}

fn decode_key_value(usage: u16, key_type: u16, val: &[u8]) -> Result<KeyValue, UldError> {
    match (usage, key_type) {
        (0, 1) if val.len() >= 16 => Ok(KeyValue::Position(r_f32(val, 8)?, r_f32(val, 12)?)),
        (1, 0) if val.len() >= 12 => Ok(KeyValue::RotationRad(r_f32(val, 8)?)),
        (2, 1) if val.len() >= 16 => Ok(KeyValue::Scale(r_f32(val, 8)?, r_f32(val, 12)?)),
        (3, 6) if val.len() >= 12 => Ok(KeyValue::Alpha(r_u8(val, 8)?)),
        (4, 24) if val.len() >= 20 => Ok(KeyValue::Color {
            mul_rgb: [r_u16(val, 8)?, r_u16(val, 10)?, r_u16(val, 12)?],
            add_rgb: [r_i16(val, 14)?, r_i16(val, 16)?, r_i16(val, 18)?],
        }),
        (5, 12) if val.len() >= 12 => Ok(KeyValue::PartId(r_u32(val, 8)?)),
        (5 | 6, 18) if val.len() >= 12 => Ok(KeyValue::TextColorRef {
            row: r_u16(val, 8)?,
            flag: r_u16(val, 10)?,
        }),
        (0, 25) if val.len() >= 12 => Ok(KeyValue::Label {
            label_id: r_u16(val, 8)?,
            jump_cmd: r_u8(val, 10)?,
            jump_target: r_u8(val, 11)?,
        }),
        _ => Ok(KeyValue::Raw(val.to_vec())),
    }
}

fn parse_tlhd(raw: &[u8], off: usize) -> Result<Vec<UldTimeline>, UldError> {
    let _ = check_range(raw, off, 16)?;
    let count = r_u32(raw, off + 8)? as usize;
    let mut p = off + 16;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let t_start = p;
        let _ = check_range(raw, t_start, 12)?;
        let id = r_u32(raw, p)?;
        let tsize = r_u32(raw, p + 4)? as usize;
        let fc1 = usize::from(r_u16(raw, p + 8)?);
        let fc2 = usize::from(r_u16(raw, p + 10)?);
        if tsize < 12 {
            return Err(UldError::InvalidData("timeline size < 12"));
        }
        let _ = check_range(raw, t_start, tsize)?;
        let (fs1, p1) = parse_framesets(raw, fc1, p + 12)?;
        let (fs2, p2) = parse_framesets(raw, fc2, p1)?;
        let t_end = t_start + tsize;
        let leftover = t_end.saturating_sub(p2);
        out.push(UldTimeline {
            id,
            size: tsize as u32,
            fs1,
            fs2,
            leftover,
        });
        p = t_end;
    }
    Ok(out)
}

fn parse_wdhd(raw: &[u8], off: usize) -> Result<(Vec<UldWidget>, usize), UldError> {
    let _ = check_range(raw, off, 16)?;
    let count = r_u32(raw, off + 8)? as usize;
    let mut p = off + 16;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let w_start = p;
        let _ = check_range(raw, w_start, 16)?;
        let id = r_u32(raw, p)?;
        let align = r_u32(raw, p + 4)?;
        let x = r_i16(raw, p + 8)?;
        let y = r_i16(raw, p + 10)?;
        let node_count = r_u16(raw, p + 12)?;
        let size = r_u16(raw, p + 14)?;
        let size_usize = usize::from(size);
        if size_usize < 16 {
            return Err(UldError::InvalidData("widget size < 16"));
        }
        let _ = check_range(raw, w_start, size_usize)?;
        let mut np = w_start + 16;
        let mut nodes = Vec::with_capacity(usize::from(node_count));
        for _ in 0..node_count {
            let (nd, next_p) = parse_node(raw, np)?;
            nodes.push(nd);
            np = next_p;
        }
        let w_end = w_start + size_usize;
        let leftover = w_end.saturating_sub(np);
        out.push(UldWidget {
            id,
            align,
            x,
            y,
            node_count,
            size,
            leftover,
            nodes,
        });
        p = w_end;
    }
    Ok((out, p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_interpolates_color_scale_position_and_finds_labels() {
        let tl = UldTimeline {
            id: 37,
            size: 100,
            fs1: vec![FrameSet {
                start: 1,
                end: 20,
                size: 80,
                keygroups: vec![
                    KeyGroup {
                        usage: 4,
                        key_type: 24,
                        size: 64,
                        keyframes: vec![
                            KeyFrame {
                                time: 1,
                                size: 28,
                                interp: 1,
                                unk: 0,
                                value: KeyValue::Color {
                                    mul_rgb: [100, 100, 100],
                                    add_rgb: [32, 48, 64],
                                },
                            },
                            KeyFrame {
                                time: 11,
                                size: 28,
                                interp: 1,
                                unk: 0,
                                value: KeyValue::Color {
                                    mul_rgb: [50, 100, 100],
                                    add_rgb: [64, 96, 128],
                                },
                            },
                        ],
                    },
                    KeyGroup {
                        usage: 0,
                        key_type: 1,
                        size: 56,
                        keyframes: vec![
                            KeyFrame {
                                time: 1,
                                size: 24,
                                interp: 1,
                                unk: 0,
                                value: KeyValue::Position(211.0, 190.0),
                            },
                            KeyFrame {
                                time: 11,
                                size: 24,
                                interp: 1,
                                unk: 0,
                                value: KeyValue::Position(211.0, 326.0),
                            },
                        ],
                    },
                ],
            }],
            fs2: vec![FrameSet {
                start: 1,
                end: 20,
                size: 40,
                keygroups: vec![KeyGroup {
                    usage: 0,
                    key_type: 25,
                    size: 28,
                    keyframes: vec![KeyFrame {
                        time: 1,
                        size: 20,
                        interp: 0,
                        unk: 0,
                        value: KeyValue::Label {
                            label_id: 101,
                            jump_cmd: 0,
                            jump_target: 0,
                        },
                    }],
                }],
            }],
            leftover: 0,
        };

        assert_eq!(tl.find_label_frame(101), Some(1));
        assert_eq!(tl.find_label_frame(999), None);

        let mid = tl.evaluate(6.0);
        assert!(mid.active);
        assert_eq!(mid.mul_rgb, Some([75, 100, 100]));
        assert_eq!(mid.add_rgb, Some([48, 72, 96]));
        assert_eq!(mid.position, Some((211.0, 258.0)));

        let outside = tl.evaluate(25.0);
        assert!(!outside.active);
    }

    #[test]
    fn uld_parser_rejects_truncated_and_bad_magic_buffers() {
        assert!(matches!(
            UldFile::parse(&[]),
            Err(UldError::Truncated { .. })
        ));
        assert!(matches!(
            UldFile::parse(b"BAD!0100\x10\x00\x00\x00\x00\x00\x00\x00"),
            Err(UldError::UnexpectedMagic { offset: 0, .. })
        ));
    }

    #[test]
    fn uld_parser_roundtrips_minimal_binary_with_zero_leftover() {
        let mut buf = Vec::new();
        // uldh0100 (16 B): atk0 @ 0x10, atk1 @ 0x70
        buf.extend_from_slice(b"uldh0100");
        buf.extend_from_slice(&0x10u32.to_le_bytes());
        buf.extend_from_slice(&0x78u32.to_le_bytes());
        assert_eq!(buf.len(), 0x10);

        // atk0 (32 B header): ashd at rel 0x20 (abs 0x30)
        buf.extend_from_slice(b"atkh0100");
        buf.extend_from_slice(&0x20u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 20]);
        assert_eq!(buf.len(), 0x30);

        // ashd0101 (16 B header + 1 * 56 B entry = 72 B -> ends at 0x78)
        buf.extend_from_slice(b"ashd0101");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        let mut path = [0u8; 48];
        let src = b"ui/uld/Synthesis.tex";
        path[..src.len()].copy_from_slice(src);
        buf.extend_from_slice(&path);
        buf.extend_from_slice(&0x7du32.to_le_bytes());
        assert_eq!(buf.len(), 0x78);

        // atk1 (32 B header): wdhd at rel 0x20 (abs 0x98)
        buf.extend_from_slice(b"atkh0100");
        buf.extend_from_slice(&0x20u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 20]);
        assert_eq!(buf.len(), 0x98);

        // wdhd0100 (16 B header + 1 widget: 16 B hdr + 1 Res node 88 B = 104 B)
        buf.extend_from_slice(b"wdhd0100");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // wid
        buf.extend_from_slice(&0x100u32.to_le_bytes()); // align
        buf.extend_from_slice(&25i16.to_le_bytes());
        buf.extend_from_slice(&120i16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // node_count
        buf.extend_from_slice(&104u16.to_le_bytes()); // widget size = 16 + 88

        // 1 Res node (88 B)
        let mut node = [0u8; 88];
        node[0..4].copy_from_slice(&1u32.to_le_bytes()); // id=1
        node[20..24].copy_from_slice(&1i32.to_le_bytes()); // type=Res
        node[24..28].copy_from_slice(&88u32.to_le_bytes()); // size=88
        node[0x30..0x32].copy_from_slice(&476u16.to_le_bytes());
        node[0x32..0x34].copy_from_slice(&380u16.to_le_bytes());
        node[0x46..0x48].copy_from_slice(&NODE_FLAG_VISIBLE.to_le_bytes());
        node[0x54] = 255;
        buf.extend_from_slice(&node);

        let uld = UldFile::parse(&buf).expect("parse minimal uld");
        assert_eq!(uld.total_leftover_bytes(), 0);
        assert_eq!(uld.assets.len(), 1);
        assert_eq!(uld.asset(7).unwrap().path, "ui/uld/Synthesis.tex");
        assert_eq!(uld.asset(7).unwrap().theme_flag, 0x7d);
        let w = uld.primary_widget().unwrap();
        assert_eq!(w.nodes.len(), 1);
        assert_eq!(w.node(1).unwrap().w, 476);
        assert_eq!(w.node(1).unwrap().h, 380);
        assert!(w.node(1).unwrap().is_visible());
    }

    #[test]
    fn children_bottom_to_top_walks_prev_sibling_order() {
        let mk = |id, parent, prev, next, child| UldNode {
            id,
            parent_id: parent,
            next_sibling: next,
            prev_sibling: prev,
            child_id: child,
            type_id: 1,
            size: 88,
            x: 0,
            y: 0,
            w: 10,
            h: 10,
            rot_deg: 0.0,
            sx: 1.0,
            sy: 1.0,
            ox: 0,
            oy: 0,
            prio: 0,
            flags: NODE_FLAG_VISIBLE,
            mul_rgb: [100, 100, 100],
            add_rgb: [0, 0, 0],
            alpha: 255,
            clip_cnt: 0,
            timeline_id: 0,
            payload: UldNodePayload::Res,
        };
        let nodes = vec![
            mk(1, 0, 0, 0, 10),
            mk(10, 1, 20, 0, 0),
            mk(20, 1, 30, 10, 0),
            mk(30, 1, 0, 20, 0),
        ];
        assert_eq!(children_bottom_to_top(&nodes, 1), vec![10, 20, 30]);
    }
}
