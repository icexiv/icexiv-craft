#!/usr/bin/env python3
"""Reproducibly build embedded subsetted Sarasa UI SC (Regular + SemiBold) fonts.

Usage:
    nix shell nixpkgs#python3Packages.fonttools -c python3 scripts/subset_sarasa_ui_sc.py

By default, locates `nixpkgs#sarasa-gothic` via `nix build --no-link --print-out-paths`
(or `--sarasa-dir <path>`), extracts the `Sarasa UI SC` Regular and SemiBold faces,
subsets them with `pyftsubset` to cover:
  1. Printable ASCII + common punctuation + UI / arrow / math / box / currency symbols
  2. Full GB2312 Level-1 (3,755 common Simplified Chinese characters)
  3. Every unique character scanned from `apps/icexiv-craft-helper/src`,
     `apps/icexiv-craft-helper/CHANGELOG.md`, `crates/`, and
     `crates/craft-session/data/recipes.icexiv.gz` (FFXIV item, tool & Cosmic mission names)

Outputs deterministic gzip-9 compressed TTFs (`mtime=0`) into:
  - apps/icexiv-craft-helper/assets/fonts/SarasaUiSC-Regular-sub.ttf.gz
  - apps/icexiv-craft-helper/assets/fonts/SarasaUiSC-SemiBold-sub.ttf.gz
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Set

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "apps" / "icexiv-craft-helper" / "assets" / "fonts"
RECIPES_GZ = REPO_ROOT / "crates" / "craft-session" / "data" / "recipes.icexiv.gz"

TARGET_FAMILY = "Sarasa UI SC"


def collect_base_symbols() -> Set[int]:
    """Printable ASCII + common CJK/UI punctuation, arrows, math, box, currency symbols."""
    cps: Set[int] = set()
    # Printable ASCII
    cps.update(range(0x0020, 0x007F))
    # Latin-1 Supplement punctuation / math / currency / symbols
    cps.update(
        ord(c)
        for c in (
            "\u00A0"  # NBSP
            "£¥§©«¬®°±²³µ¶·»¼½¾×÷"
        )
    )
    # Greek letters used in stats / formulas
    cps.update(ord(c) for c in "ΔΣΩαβγδεθλμπρστφω")
    # General punctuation & currency
    cps.update(range(0x2010, 0x2028))  # ‐ ‑ ‒ – — ― ‖ ‗ ‘ ’ ‚ ‛ “ ” „ ‟ † ‡ • ‣ ․ ‥ … ‧
    cps.update(ord(c) for c in "‰′″‹›※‼‾€№™")
    # Roman numerals & circled numbers
    cps.update(range(0x2160, 0x216C))  # Ⅰ..Ⅻ
    cps.update(range(0x2170, 0x217C))  # ⅰ..ⅻ
    cps.update(range(0x2460, 0x2474))  # ①..⑳
    # Arrows
    cps.update(range(0x2190, 0x219A))  # ← ↑ → ↓ ↔ ↕ ↖ ↗ ↘ ↙
    cps.update(ord(c) for c in "↩↪⇐⇑⇒⇓⇔")
    # Math operators
    cps.update(ord(c) for c in "∀∂∃∅∇∈∉∋∏∑−∓∗∘∙√∝∞∠∧∨∩∪∫≈≠≡≤≥≪≫⊕⊗⊥⋅")
    # Box drawing (light/heavy/double) & geometric UI shapes & dingbats
    cps.update(range(0x2500, 0x2580))
    cps.update(ord(c) for c in "■□▪▫▬▲△▴▵▶▷▸▹▼▽▾▿◀◁◂◃◆◇◈◉○◌●◐◑◒◓◔◕◦★☆☐☑☒⚠⚡⚪⚫✓✔✕✖✗✘✦✧✩✪✱✳✴❄❌❗❓➕➖➗➜➔➡")
    # CJK Symbols & Punctuation
    cps.update(range(0x3000, 0x3020))  # 　、。〃〄々〆〇〈〉《》「」『』【】〒〓〔〕〖〗〘〙〚〛〜〝〞〟
    # Fullwidth ASCII punctuation & currency
    cps.update(range(0xFF01, 0xFF5F))  # ！＂＃＄％＆＇（）＊＋，－．／０..９：；＜＝＞？＠Ａ..Ｚ［＼］＾＿｀ａ..ｚ｛｜｝～
    cps.update(ord(c) for c in "￠￡￢￣￤￥￦")
    # Temperature & common units
    cps.update(ord(c) for c in "℃℉")
    return cps


def collect_gb2312_level1() -> Set[int]:
    """Full GB2312 Level-1 set: 3,755 common Simplified Chinese characters."""
    cps: Set[int] = set()
    for zone in range(16, 56):  # rows 16..=55
        b1 = 0xA0 + zone
        for pos in range(1, 95):  # cols 1..=94
            if zone == 55 and pos >= 90:
                continue  # 5 unused slots in row 55
            b2 = 0xA0 + pos
            ch = bytes([b1, b2]).decode("gb2312")
            assert len(ch) == 1
            cps.add(ord(ch))
    assert len(cps) == 3755, f"expected 3755 GB2312 L1 chars, got {len(cps)}"
    return cps


def scan_source_trees(paths: Iterable[Path]) -> Set[int]:
    """Collect all unique non-control Unicode codepoints from source & doc files."""
    cps: Set[int] = set()
    allowed_suffixes = {".rs", ".md", ".toml", ".txt", ".json"}
    for root in paths:
        if not root.exists():
            continue
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for f in files:
            if not f.is_file() or f.suffix.lower() not in allowed_suffixes:
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for ch in text:
                cp = ord(ch)
                if cp >= 0x20 and not (0xD800 <= cp <= 0xDFFF):
                    cps.add(cp)
    return cps


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read_bytes(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise ValueError(f"unexpected EOF at {self.pos}+{n} > {len(self.data)}")
        out = self.data[self.pos : end]
        self.pos = end
        return out

    def read_u8(self) -> int:
        return self.read_bytes(1)[0]

    def read_u16(self) -> int:
        return struct.unpack("<H", self.read_bytes(2))[0]

    def read_u32(self) -> int:
        return struct.unpack("<I", self.read_bytes(4))[0]

    def read_str(self) -> str:
        length = self.read_u16()
        return self.read_bytes(length).decode("utf-8")


def scan_recipes_snapshot(path: Path) -> tuple[Set[int], int]:
    """Parse `crates/craft-session/data/recipes.icexiv.gz` (ICXR v1-v5) and extract all strings."""
    if not path.exists():
        raise FileNotFoundError(f"missing recipe snapshot: {path}")
    raw = gzip.decompress(path.read_bytes())
    cur = _Cursor(raw)
    magic = cur.read_bytes(4)
    if magic != b"ICXR":
        raise ValueError(f"unexpected recipe snapshot magic: {magic!r}")
    version = cur.read_u32()
    if not (1 <= version <= 5):
        raise ValueError(f"unsupported recipe snapshot version: {version}")

    strings: list[str] = []
    strings.append(cur.read_str())  # game_version

    # rlvls
    rlvl_len = cur.read_u32()
    for _ in range(rlvl_len):
        cur.read_bytes(2 + 1 + 1 + 4 + 4 + 2 * 6)

    # level_adjust
    adj_len = cur.read_u32()
    cur.read_bytes(adj_len * 2)

    # recipes
    recipe_len = cur.read_u32()
    recipe_entry_bytes = 4 + 4 + 1 + 2 + 1 + 2 + 2 + 2 + 4 + 2 + 2 + 1 + 1
    if version >= 3:
        recipe_entry_bytes += 1
    if version >= 5:
        recipe_entry_bytes += 2
    cur.read_bytes(recipe_len * recipe_entry_bytes)

    # items
    item_len = cur.read_u32()
    for _ in range(item_len):
        _id = cur.read_u32()
        _always_collectable = cur.read_u8()
        if version >= 2:
            _icon_id = cur.read_u32()
        strings.append(cur.read_str())

    # good_175_tool_ids + doh_main_hand_tools
    if version >= 4:
        gct_len = cur.read_u32()
        cur.read_bytes(gct_len * 4)
        tool_len = cur.read_u32()
        for _ in range(tool_len):
            _item_id = cur.read_u32()
            _icon_id = cur.read_u32()
            strings.append(cur.read_str())

    # cosmic_missions
    if version >= 5:
        mission_len = cur.read_u32()
        for _ in range(mission_len):
            _mission_id = cur.read_u16()
            strings.append(cur.read_str())  # name_cn
            cur.read_bytes(1 + 1 + 1 + 2 + 1 + 1 + 4 + 4 + 4 + 2 + 4 + 1)
            deliv_len = cur.read_u8()
            cur.read_bytes(deliv_len * (4 + 1))
            stage_len = cur.read_u8()
            cur.read_bytes(stage_len * (4 + 2 + 2 + 1))
            rec_len = cur.read_u8()
            for _ in range(rec_len):
                _recipe_id = cur.read_u32()
                _role = cur.read_u8()
                _item_id = cur.read_u32()
                _amount = cur.read_u8()
                rflags = cur.read_u8()
                _mat_qual = cur.read_u8()
                _req_qual = cur.read_u32()
                _eval_cat = cur.read_u8()
                if (rflags & 4) != 0:
                    cur.read_bytes(6)

    cps: Set[int] = set()
    for s in strings:
        for ch in s:
            cp = ord(ch)
            if cp >= 0x20:
                cps.add(cp)
    return cps, len(strings)


def read_sfnt_family_names(data: bytes, offset: int) -> dict[int, str]:
    """Read English (or first decodable) name table entries from an SFNT face at `offset`."""
    _sfnt_ver, num_tables = struct.unpack_from(">IH", data, offset)
    name_offset = None
    for i in range(num_tables):
        rec_off = offset + 12 + i * 16
        tag = data[rec_off : rec_off + 4]
        if tag == b"name":
            name_offset = struct.unpack_from(">I", data, rec_off + 8)[0]
            break
    if name_offset is None:
        return {}
    _fmt, count, str_offset = struct.unpack_from(">HHH", data, name_offset)
    string_storage = name_offset + str_offset
    names: dict[int, str] = {}
    for i in range(count):
        rec_off = name_offset + 6 + i * 12
        platform_id, encoding_id, lang_id, name_id, length, off = struct.unpack_from(
            ">HHHHHH", data, rec_off
        )
        raw = data[string_storage + off : string_storage + off + length]
        decoded = None
        if platform_id == 3 and lang_id == 0x0409:
            try:
                decoded = raw.decode("utf-16-be")
            except UnicodeDecodeError:
                pass
        elif platform_id == 1 and encoding_id == 0 and lang_id == 0 and name_id not in names:
            try:
                decoded = raw.decode("mac_roman")
            except UnicodeDecodeError:
                pass
        if decoded is not None:
            if platform_id == 3 or name_id not in names:
                names[name_id] = decoded
    return names


def find_ttc_face_index(ttc_path: Path, target_family: str) -> int:
    """Locate the face index of `target_family` inside a TrueType Collection (.ttc)."""
    data = ttc_path.read_bytes()
    tag = data[:4]
    if tag != b"ttcf":
        raise ValueError(f"{ttc_path} is not a TTC file (magic={tag!r})")
    _major, _minor, num_fonts = struct.unpack_from(">HHI", data, 4)
    offsets = struct.unpack_from(f">{num_fonts}I", data, 12)
    for idx, off in enumerate(offsets):
        names = read_sfnt_family_names(data, off)
        typographic_fam = names.get(16) or names.get(1)
        if typographic_fam == target_family:
            return idx
    raise RuntimeError(f"family {target_family!r} not found in {ttc_path} ({num_fonts} faces)")


def read_ttf_num_glyphs(ttf_path: Path) -> int:
    """Read `maxp.numGlyphs` from a standalone TrueType (.ttf) file."""
    data = ttf_path.read_bytes()
    _sfnt_ver, num_tables = struct.unpack_from(">IH", data, 0)
    for i in range(num_tables):
        rec_off = 12 + i * 16
        tag = data[rec_off : rec_off + 4]
        if tag == b"maxp":
            maxp_off = struct.unpack_from(">I", data, rec_off + 8)[0]
            return struct.unpack_from(">H", data, maxp_off + 4)[0]
    raise RuntimeError(f"maxp table not found in {ttf_path}")


def resolve_sarasa_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    out = subprocess.check_output(
        ["nix", "build", "--no-link", "--print-out-paths", "nixpkgs#sarasa-gothic"],
        text=True,
    ).strip()
    first = out.splitlines()[0].strip()
    return Path(first)


def locate_font_source(sarasa_dir: Path, weight: str) -> tuple[Path, int | None]:
    """Return `(path, ttc_face_index_or_None)` for `Regular` or `SemiBold`."""
    # Prefer standalone TTF if supplied directly, otherwise extract from nixpkgs TTC.
    ttf_candidates = [
        sarasa_dir / f"SarasaUiSC-{weight}.ttf",
        sarasa_dir / "share" / "fonts" / "truetype" / f"SarasaUiSC-{weight}.ttf",
    ]
    for cand in ttf_candidates:
        if cand.is_file():
            return cand, None

    ttc_candidates = [
        sarasa_dir / f"Sarasa-{weight}.ttc",
        sarasa_dir / "share" / "fonts" / "truetype" / f"Sarasa-{weight}.ttc",
    ]
    for cand in ttc_candidates:
        if cand.is_file():
            idx = find_ttc_face_index(cand, TARGET_FAMILY)
            return cand, idx

    raise FileNotFoundError(
        f"could not find SarasaUiSC-{weight}.ttf or Sarasa-{weight}.ttc under {sarasa_dir}"
    )


def run_pyftsubset(
    src_path: Path,
    font_number: int | None,
    unicodes_file: Path,
    out_ttf: Path,
    strip_hinting: bool,
) -> None:
    pyftsubset = shutil.which("pyftsubset")
    if not pyftsubset:
        raise RuntimeError(
            "pyftsubset not found on PATH; run inside `nix shell nixpkgs#python3Packages.fonttools`"
        )
    cmd = [
        pyftsubset,
        str(src_path),
        f"--unicodes-file={unicodes_file}",
        f"--output-file={out_ttf}",
        "--layout-features=kern,liga,locl,ccmp,palt,vpal",
        "--name-IDs=*",
        "--name-legacy",
        "--name-languages=*",
        "--notdef-glyph",
        "--notdef-outline",
        "--recommended-glyphs",
        "--no-subset-tables+=FFTM",
    ]
    if strip_hinting:
        cmd.append("--no-hinting")
    if font_number is not None:
        cmd.append(f"--font-number={font_number}")
    subprocess.run(cmd, check=True)


def write_deterministic_gzip(src_ttf: Path, dst_gz: Path) -> int:
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    raw = src_ttf.read_bytes()
    with dst_gz.open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, compresslevel=9, mtime=0) as gz:
            gz.write(raw)
    return dst_gz.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sarasa-dir",
        help="Path to nix sarasa-gothic store output or directory containing Sarasa TTC/TTF files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help=f"Output directory (default: {OUT_DIR})",
    )
    parser.add_argument(
        "--keep-hinting",
        action="store_true",
        help="Preserve TrueType bytecode hinting (ab_glyph/epaint ignore hinting; stripped by default).",
    )
    args = parser.parse_args()

    sarasa_dir = resolve_sarasa_dir(args.sarasa_dir)
    print(f"Using sarasa-gothic directory: {sarasa_dir}")

    base_cps = collect_base_symbols()
    gb_cps = collect_gb2312_level1()
    src_cps = scan_source_trees(
        [
            REPO_ROOT / "apps" / "icexiv-craft-helper" / "src",
            REPO_ROOT / "apps" / "icexiv-craft-helper" / "CHANGELOG.md",
            REPO_ROOT / "crates",
        ]
    )
    recipe_cps, recipe_str_count = scan_recipes_snapshot(RECIPES_GZ)

    all_cps = sorted(base_cps | gb_cps | src_cps | recipe_cps)
    print(
        f"Codepoints: base={len(base_cps)}, gb2312_l1={len(gb_cps)}, "
        f"source_trees={len(src_cps)}, recipes_snapshot={len(recipe_cps)} ({recipe_str_count} strings) "
        f"-> union={len(all_cps)}"
    )

    total_raw = 0
    total_gz = 0
    with tempfile.TemporaryDirectory(prefix="sarasa-subset-") as tmp:
        tmp_dir = Path(tmp)
        unicodes_file = tmp_dir / "unicodes.txt"
        unicodes_file.write_text(
            "\n".join(f"U+{cp:04X}" for cp in all_cps) + "\n", encoding="utf-8"
        )

        for weight in ("Regular", "SemiBold"):
            src_path, face_idx = locate_font_source(sarasa_dir, weight)
            out_ttf = tmp_dir / f"SarasaUiSC-{weight}-sub.ttf"
            out_gz = args.out_dir / f"SarasaUiSC-{weight}-sub.ttf.gz"
            print(
                f"Subsetting {TARGET_FAMILY} {weight} from {src_path.name}"
                + (f" (face #{face_idx})" if face_idx is not None else "")
                + "..."
            )
            run_pyftsubset(
                src_path=src_path,
                font_number=face_idx,
                unicodes_file=unicodes_file,
                out_ttf=out_ttf,
                strip_hinting=not args.keep_hinting,
            )
            raw_bytes = out_ttf.stat().st_size
            gz_bytes = write_deterministic_gzip(out_ttf, out_gz)
            num_glyphs = read_ttf_num_glyphs(out_ttf)
            total_raw += raw_bytes
            total_gz += gz_bytes
            print(
                f"  -> {out_gz.relative_to(REPO_ROOT)}: "
                f"{num_glyphs} glyphs, raw={raw_bytes:,} B ({raw_bytes / 1048576:.2f} MiB), "
                f"gz9={gz_bytes:,} B ({gz_bytes / 1048576:.2f} MiB)"
            )

    print(
        f"Combined: raw={total_raw:,} B ({total_raw / 1048576:.2f} MiB), "
        f"gz9={total_gz:,} B ({total_gz / 1048576:.2f} MiB)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
