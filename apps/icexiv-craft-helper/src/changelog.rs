//! Embedded app-scoped changelog and dependency-free Markdown parser for the
//! bottom-right Update Card preview and In-App Changelog Viewer modal.

use std::sync::OnceLock;

pub const EMBEDDED_CHANGELOG_MD: &str = include_str!("../CHANGELOG.md");
pub const GITHUB_REPO_URL: &str = "https://github.com/icexiv/icexiv-craft";
pub const GITHUB_RELEASES_URL: &str = "https://github.com/icexiv/icexiv-craft/releases";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineSpan {
    Text(String),
    Bold(String),
    Code(String),
    Link {
        label: String,
        url: String,
        /// True for short commit hashes (`940336b`) and issue/PR refs (`#42`)
        /// rendered as subtle muted monospace clickable pills.
        is_ref: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChangelogBlock {
    H2 {
        title: String,
        date: Option<String>,
        is_unreleased: bool,
    },
    H3(String),
    Bullet(Vec<InlineSpan>),
    Paragraph(Vec<InlineSpan>),
}

/// Structured version entry parsed from a Keep-a-Changelog `## [...]` section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangelogVersionEntry {
    /// Canonical normalized version key used for matching and selection (e.g. `"unreleased"`, `"0.1.1"`).
    pub id: String,
    /// Compact label for the left version list sidebar (e.g. `"未发布"`, `"v0.1.1"`).
    pub list_label: String,
    /// Display title for the right content header (e.g. `"未发布变更 (Unreleased)"`, `"v0.1.1"`).
    pub title: String,
    /// Optional release date (e.g. `"2026-12-29"`).
    pub date: Option<String>,
    /// True when this section is `## [Unreleased]`.
    pub is_unreleased: bool,
    /// Structured content blocks inside this version section (H3 headings, bullets, paragraphs).
    pub blocks: Vec<ChangelogBlock>,
}

/// Lazily parsed version list from the embedded `CHANGELOG.md` (parsed once per process).
pub fn embedded_changelog_versions() -> &'static [ChangelogVersionEntry] {
    static PARSED: OnceLock<Vec<ChangelogVersionEntry>> = OnceLock::new();
    PARSED
        .get_or_init(|| parse_changelog_versions(EMBEDDED_CHANGELOG_MD))
        .as_slice()
}

/// Normalize a version string for canonical matching (`"v0.1.1"` / `"0.1.1"` -> `"0.1.1"`).
pub fn normalize_version_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("unreleased") {
        return "unreleased".to_string();
    }
    trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed)
        .trim()
        .to_ascii_lowercase()
}

/// Check whether a [`ChangelogVersionEntry`] corresponds to the given running version string.
pub fn version_entry_matches(entry: &ChangelogVersionEntry, running_version: &str) -> bool {
    let key = normalize_version_key(running_version);
    !key.is_empty() && entry.id == key
}

/// Pick the default version index when opening the changelog modal:
/// selects the current running version if present in the list, otherwise the top-most entry.
pub fn resolve_default_version_index(
    entries: &[ChangelogVersionEntry],
    running_version: &str,
) -> Option<usize> {
    if entries.is_empty() {
        return None;
    }
    entries
        .iter()
        .position(|entry| version_entry_matches(entry, running_version))
        .or(Some(0))
}

/// Pick the default version ID when opening the changelog modal.
pub fn resolve_default_version_id(
    entries: &[ChangelogVersionEntry],
    running_version: &str,
) -> Option<String> {
    resolve_default_version_index(entries, running_version).map(|idx| entries[idx].id.clone())
}

/// Build a stable target identifier for dismissing a specific release or dev commit.
pub fn update_target_id(tag: &str, version: &str, commit: &str) -> String {
    let tag_t = tag.trim();
    let commit_t = commit.trim();
    if !commit_t.is_empty() {
        format!("{tag_t}:{commit_t}")
    } else {
        format!("{tag_t}:{}", version.trim())
    }
}

/// Format the bottom-right Update Card title:
/// - Stable: `发现新版本 vX.Y.Z`
/// - Dev:    `发现新开发版 · <sha7>`
pub fn format_update_card_title(version: &str, tag: Option<&str>, commit: Option<&str>) -> String {
    let ver = version.trim();
    let is_dev = tag == Some("dev-build")
        || matches!(ver, "dev-build" | "dev" | "nightly")
        || ver.starts_with("dev-")
        || ver.starts_with("dev ")
        || ver.starts_with("nightly");
    if is_dev {
        let sha7 = commit
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.chars().take(7).collect::<String>())
            .or_else(|| extract_short_sha_from_label(ver));
        match sha7 {
            Some(sha) => format!("发现新开发版 · {sha}"),
            None => "发现新开发版".to_string(),
        }
    } else {
        format!("发现新版本 v{}", ver.trim_start_matches('v'))
    }
}

fn extract_short_sha_from_label(label: &str) -> Option<String> {
    if let Some(start) = label.find('(')
        && let Some(end) = label[start + 1..].find(')')
    {
        let inner = label[start + 1..start + 1 + end].trim();
        if is_commit_hash_label(inner) {
            return Some(inner.chars().take(7).collect());
        }
    }
    None
}

pub fn is_commit_hash_label(label: &str) -> bool {
    let trimmed = label.trim().trim_matches('`');
    (7..=40).contains(&trimmed.len()) && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn is_issue_ref_label(label: &str) -> bool {
    let trimmed = label.trim();
    trimmed
        .strip_prefix('#')
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

fn is_safe_https_url(url: &str) -> bool {
    let trimmed = url.trim();
    trimmed.starts_with("https://") && trimmed.len() > "https://".len()
}

/// Strip HTML comments `<!-- ... -->` from a line or text block.
fn strip_html_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 4..];
        if let Some(end) = after.find("-->") {
            rest = &after[end + 3..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Detect Markdown reference link definitions such as Keep-a-Changelog trailing links:
/// `[Unreleased]: https://github.com/...`, `[0.1.0]: https://github.com/...`.
fn is_markdown_link_definition(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(after_open) = trimmed.strip_prefix('[') else {
        return false;
    };
    let Some(close_idx) = after_open.find("]:") else {
        return false;
    };
    let label = after_open[..close_idx].trim();
    if label.is_empty() || label.contains('[') || label.contains(']') {
        return false;
    }
    let rest = after_open[close_idx + 2..].trim();
    if rest.is_empty() {
        return false;
    }
    let dest = rest.split_whitespace().next().unwrap_or("");
    let dest_unwrapped = dest
        .strip_prefix('<')
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or(dest);
    dest_unwrapped.starts_with("https://") || dest_unwrapped.starts_with("http://")
}

struct ParsedVersionHeader {
    id: String,
    list_label: String,
    title: String,
    date: Option<String>,
    is_unreleased: bool,
}

/// Strictly parse a Keep-a-Changelog version section header of the form:
/// `## [Unreleased]`, `## [0.1.1] - 2026-12-29`, `## [v0.1.0] - 2026-12-28`, etc.
/// Returns `None` for non-version `## ...` headings (without `[...]`).
fn parse_version_section_header(raw_after_h2: &str) -> Option<ParsedVersionHeader> {
    let trimmed = raw_after_h2.trim();
    let after_open = trimmed.strip_prefix('[')?;
    let close_idx = after_open.find(']')?;
    let inner = after_open[..close_idx].trim();
    if inner.is_empty() {
        return None;
    }
    let tail = after_open[close_idx + 1..].trim();
    let date = tail
        .strip_prefix('-')
        .or_else(|| tail.strip_prefix('–'))
        .or_else(|| tail.strip_prefix('—'))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let is_unreleased = inner.eq_ignore_ascii_case("unreleased");
    let id = normalize_version_key(inner);
    if id.is_empty() {
        return None;
    }
    let (list_label, title) = if is_unreleased {
        ("未发布".to_string(), "未发布变更 (Unreleased)".to_string())
    } else if id.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        let display = format!("v{id}");
        (display.clone(), display)
    } else {
        (inner.to_string(), inner.to_string())
    };

    Some(ParsedVersionHeader {
        id,
        list_label,
        title,
        date,
        is_unreleased,
    })
}

fn has_substantive_entries(blocks: &[ChangelogBlock]) -> bool {
    blocks
        .iter()
        .any(|b| matches!(b, ChangelogBlock::Bullet(_) | ChangelogBlock::Paragraph(_)))
}

/// Prune empty `### ...` subgroup headings that have no following bullet/paragraph content.
fn prune_empty_h3_headings(blocks: Vec<ChangelogBlock>) -> Vec<ChangelogBlock> {
    let mut out = Vec::with_capacity(blocks.len());
    let mut iter = blocks.into_iter().peekable();
    while let Some(block) = iter.next() {
        if matches!(block, ChangelogBlock::H3(_)) {
            let next_is_content = iter.peek().is_some_and(|n| {
                matches!(n, ChangelogBlock::Bullet(_) | ChangelogBlock::Paragraph(_))
            });
            if !next_is_content {
                continue;
            }
        }
        out.push(block);
    }
    out
}

/// Parse a Keep-a-Changelog `CHANGELOG.md` into structured per-version entries (`## [...]`).
///
/// Strict filtering rules:
/// - Everything before the first `## [...]` heading (e.g. `# 更新日志`, intro prose) is ignored.
/// - Non-version `## ...` headings (without `[...]`) end the current version section and their
///   content is ignored.
/// - Keep-a-Changelog trailing reference link definitions (`[Unreleased]: https://...`, etc.)
///   are strictly ignored.
/// - `## [Unreleased]` is omitted when it has no substantive entries (whitespace/comments/empty
///   subheadings only), and placed first in the list when it has substantive content.
pub fn parse_changelog_versions(md: &str) -> Vec<ChangelogVersionEntry> {
    let cleaned = strip_html_comments(md);
    let mut entries: Vec<ChangelogVersionEntry> = Vec::new();
    let mut current: Option<ChangelogVersionEntry> = None;

    let finish_current = |current: &mut Option<ChangelogVersionEntry>,
                          entries: &mut Vec<ChangelogVersionEntry>| {
        if let Some(mut entry) = current.take() {
            entry.blocks = prune_empty_h3_headings(entry.blocks);
            if entry.is_unreleased && !has_substantive_entries(&entry.blocks) {
                return;
            }
            entries.push(entry);
        }
    };

    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if is_markdown_link_definition(line) {
            continue;
        }
        if line.starts_with("# ") {
            // Top-level heading is outside version content.
            continue;
        }
        if let Some(rest) = line.strip_prefix("## ") {
            finish_current(&mut current, &mut entries);
            if let Some(hdr) = parse_version_section_header(rest) {
                current = Some(ChangelogVersionEntry {
                    id: hdr.id,
                    list_label: hdr.list_label,
                    title: hdr.title,
                    date: hdr.date,
                    is_unreleased: hdr.is_unreleased,
                    blocks: Vec::new(),
                });
            }
            continue;
        }

        let Some(entry) = current.as_mut() else {
            // Strictly ignore preamble or any content outside a `## [...]` version section.
            continue;
        };

        if let Some(rest) = line.strip_prefix("### ") {
            let heading = rest.trim();
            if !heading.is_empty() {
                entry.blocks.push(ChangelogBlock::H3(heading.to_string()));
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
            let spans = parse_inline_spans(rest.trim());
            if !spans.is_empty() {
                entry.blocks.push(ChangelogBlock::Bullet(spans));
            }
            continue;
        }
        let spans = parse_inline_spans(line);
        if !spans.is_empty() {
            entry.blocks.push(ChangelogBlock::Paragraph(spans));
        }
    }

    finish_current(&mut current, &mut entries);

    // Ensure `Unreleased` (if present with substantive content) is always first.
    if let Some(unrel_idx) = entries.iter().position(|e| e.is_unreleased)
        && unrel_idx > 0
    {
        let unrel = entries.remove(unrel_idx);
        entries.insert(0, unrel);
    }

    entries
}

/// Parse incoming release notes from an update manifest: if structured with `## [...]` version
/// sections, extract the first version section's blocks (excluding non-version preamble & link
/// definitions); otherwise fall back to flat Markdown blocks (typical GitHub Release body).
pub fn parse_incoming_release_notes(md: &str) -> Vec<ChangelogBlock> {
    let versions = parse_changelog_versions(md);
    if let Some(first) = versions.into_iter().next() {
        return first.blocks;
    }
    parse_markdown_changelog(md)
}

/// Parse Markdown changelog / release notes into structured blocks with clickable inline links.
pub fn parse_markdown_changelog(md: &str) -> Vec<ChangelogBlock> {
    let cleaned = strip_html_comments(md);
    let mut blocks = Vec::new();
    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() || is_markdown_link_definition(line) {
            continue;
        }
        if line.starts_with("# ") {
            // Skip top-level `# 更新日志` heading (already shown in modal title bar).
            continue;
        }
        if let Some(rest) = line.strip_prefix("## ") {
            blocks.push(parse_h2_heading(rest.trim()));
            continue;
        }
        if let Some(rest) = line.strip_prefix("### ") {
            let heading = rest.trim();
            if !heading.is_empty() {
                blocks.push(ChangelogBlock::H3(heading.to_string()));
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
            let spans = parse_inline_spans(rest.trim());
            if !spans.is_empty() {
                blocks.push(ChangelogBlock::Bullet(spans));
            }
            continue;
        }
        let spans = parse_inline_spans(line);
        if !spans.is_empty() {
            blocks.push(ChangelogBlock::Paragraph(spans));
        }
    }
    blocks
}

fn parse_h2_heading(raw: &str) -> ChangelogBlock {
    let mut title = raw.trim().to_string();
    let mut date = None;

    if let Some(after_open) = raw.strip_prefix('[')
        && let Some(close_idx) = after_open.find(']')
    {
        let inner = after_open[..close_idx].trim();
        let tail = after_open[close_idx + 1..].trim();
        title = inner.to_string();
        if let Some(d) = tail
            .strip_prefix('-')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            date = Some(d.to_string());
        }
    }

    let is_unreleased = title.eq_ignore_ascii_case("unreleased");
    let display_title = if is_unreleased {
        "未发布变更 (Unreleased)".to_string()
    } else if title.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("v{title}")
    } else {
        title
    };

    ChangelogBlock::H2 {
        title: display_title,
        date,
        is_unreleased,
    }
}

/// Parse inline Markdown spans: `[label](https://...)`, `` `code` ``, `**bold**`, and bare `#123`.
/// Recognizes `([sha7](https://...))` and unwraps the outer parentheses so trailing commit pills
/// render cleanly without redundant punctuation.
pub fn parse_inline_spans(input: &str) -> Vec<InlineSpan> {
    let mut spans: Vec<InlineSpan> = Vec::new();
    let mut buf = String::new();
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    let flush_text = |buf: &mut String, spans: &mut Vec<InlineSpan>| {
        if !buf.is_empty() {
            spans.push(InlineSpan::Text(std::mem::take(buf)));
        }
    };

    while i < len {
        // 1. Check wrapped reference link group `([label](url))` or `([a](url1), [b](url2), ...)`
        if bytes[i] == b'('
            && let Some((ref_spans, next_i)) = try_parse_wrapped_ref_group(input, i)
        {
            let trimmed_end = buf.trim_end_matches(' ').len();
            buf.truncate(trimmed_end);
            flush_text(&mut buf, &mut spans);
            spans.extend(ref_spans);
            i = next_i;
            continue;
        }

        // 2. Check standard markdown link `[label](url)`
        if bytes[i] == b'['
            && let Some((label, url, next_i)) = try_parse_md_link(input, i)
            && is_safe_https_url(&url)
        {
            let clean_label = label.trim().trim_matches('`').to_string();
            let is_ref = is_commit_hash_label(&clean_label) || is_issue_ref_label(&clean_label);
            if is_ref {
                let trimmed_end = buf.trim_end_matches(' ').len();
                buf.truncate(trimmed_end);
            }
            flush_text(&mut buf, &mut spans);
            spans.push(InlineSpan::Link {
                label: clean_label,
                url,
                is_ref,
            });
            i = next_i;
            continue;
        }

        // 3. Inline code span `` `code` ``
        if bytes[i] == b'`'
            && let Some(rel_end) = input[i + 1..].find('`')
        {
            let code = &input[i + 1..i + 1 + rel_end];
            if !code.is_empty() {
                flush_text(&mut buf, &mut spans);
                spans.push(InlineSpan::Code(code.to_string()));
                i = i + 1 + rel_end + 1;
                continue;
            }
        }

        // 4. Bold `**text**`
        if i + 1 < len
            && bytes[i] == b'*'
            && bytes[i + 1] == b'*'
            && let Some(rel_end) = input[i + 2..].find("**")
        {
            let bold = &input[i + 2..i + 2 + rel_end];
            if !bold.is_empty() {
                flush_text(&mut buf, &mut spans);
                spans.push(InlineSpan::Bold(bold.to_string()));
                i = i + 2 + rel_end + 2;
                continue;
            }
        }

        // 5. Bare GitHub issue/PR reference `#123`
        if bytes[i] == b'#' {
            let prev_ok = i == 0
                || matches!(
                    bytes[i - 1],
                    b' ' | b'(' | b'[' | b',' | b':' | b';' | b'\t'
                );
            let mut j = i + 1;
            while j < len && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if prev_ok && j > i + 1 {
                let digits = &input[i + 1..j];
                let trimmed_end = buf.trim_end_matches(' ').len();
                buf.truncate(trimmed_end);
                flush_text(&mut buf, &mut spans);
                spans.push(InlineSpan::Link {
                    label: format!("#{digits}"),
                    url: format!("{GITHUB_REPO_URL}/issues/{digits}"),
                    is_ref: true,
                });
                i = j;
                continue;
            }
        }

        let ch = input[i..].chars().next().expect("valid utf8 boundary");
        buf.push(ch);
        i += ch.len_utf8();
    }

    flush_text(&mut buf, &mut spans);
    spans
}

fn try_parse_wrapped_ref_group(input: &str, start: usize) -> Option<(Vec<InlineSpan>, usize)> {
    let bytes = input.as_bytes();
    if bytes.get(start) != Some(&b'(') {
        return None;
    }
    let mut cursor = start + 1;
    let mut refs = Vec::new();
    loop {
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        let (label, url, next_i) = try_parse_md_link(input, cursor)?;
        let clean_label = label.trim().trim_matches('`').to_string();
        let is_ref = is_commit_hash_label(&clean_label) || is_issue_ref_label(&clean_label);
        if !is_ref || !is_safe_https_url(&url) {
            return None;
        }
        refs.push(InlineSpan::Link {
            label: clean_label,
            url,
            is_ref: true,
        });
        cursor = next_i;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        match bytes.get(cursor) {
            Some(&b',') => {
                cursor += 1;
            }
            Some(&b')') => {
                return Some((refs, cursor + 1));
            }
            _ => return None,
        }
    }
}

fn try_parse_md_link(input: &str, start: usize) -> Option<(String, String, usize)> {
    if input.as_bytes().get(start) != Some(&b'[') {
        return None;
    }
    let after_open = &input[start + 1..];
    let close_bracket = after_open.find("](")?;
    let label = &after_open[..close_bracket];
    if label.is_empty() || label.contains('\n') {
        return None;
    }
    let url_start = start + 1 + close_bracket + 2;
    let after_paren = &input[url_start..];
    let close_paren = after_paren.find(')')?;
    let url = after_paren[..close_paren].trim();
    if url.is_empty() || url.contains(char::is_whitespace) {
        return None;
    }
    Some((
        label.to_string(),
        url.to_string(),
        url_start + close_paren + 1,
    ))
}

/// Extract concise plain-text preview lines from `manifest.release_notes` for the compact Update Card.
pub fn extract_release_notes_preview(
    md: &str,
    max_bullets: usize,
    max_chars_per_line: usize,
) -> Vec<String> {
    if max_bullets == 0 {
        return Vec::new();
    }
    let blocks = parse_markdown_changelog(md);
    let mut bullets = Vec::new();
    for block in &blocks {
        if let ChangelogBlock::Bullet(spans) = block {
            let line = spans_to_plain_preview(spans);
            if !line.is_empty() {
                bullets.push(truncate_chars(&line, max_chars_per_line));
                if bullets.len() >= max_bullets {
                    return bullets;
                }
            }
        }
    }
    if !bullets.is_empty() {
        return bullets;
    }
    for block in &blocks {
        if let ChangelogBlock::Paragraph(spans) = block {
            let line = spans_to_plain_preview(spans);
            if !line.is_empty() {
                bullets.push(truncate_chars(&line, max_chars_per_line));
                if bullets.len() >= max_bullets {
                    break;
                }
            }
        }
    }
    bullets
}

fn spans_to_plain_preview(spans: &[InlineSpan]) -> String {
    let mut out = String::new();
    for span in spans {
        match span {
            InlineSpan::Text(s) | InlineSpan::Bold(s) | InlineSpan::Code(s) => out.push_str(s),
            InlineSpan::Link { label, is_ref, .. } => {
                if !*is_ref {
                    out.push_str(label);
                }
            }
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let mut s: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    s.push('…');
    s
}

#[cfg(test)]
mod tests {
    use super::{
        ChangelogBlock, EMBEDDED_CHANGELOG_MD, InlineSpan, embedded_changelog_versions,
        extract_release_notes_preview, format_update_card_title, normalize_version_key,
        parse_changelog_versions, parse_incoming_release_notes, parse_inline_spans,
        parse_markdown_changelog, resolve_default_version_id, resolve_default_version_index,
        update_target_id, version_entry_matches,
    };

    #[test]
    fn embedded_changelog_parses_versions_without_preamble() {
        assert!(!EMBEDDED_CHANGELOG_MD.trim().is_empty());
        let versions = embedded_changelog_versions();
        assert!(
            versions.len() >= 2,
            "embedded CHANGELOG must contain multiple version sections, got {}",
            versions.len()
        );
        assert!(
            versions
                .iter()
                .any(|v| v.id == "0.1.1" && v.date.as_deref() == Some("2026-12-29")),
            "embedded CHANGELOG must parse v0.1.1 with date"
        );
        assert!(
            versions
                .iter()
                .any(|v| v.id == "0.1.0" && v.date.as_deref() == Some("2026-12-28")),
            "embedded CHANGELOG must parse v0.1.0 with date"
        );
        // Strictly no non-version preamble text in any parsed version entry
        for v in versions {
            for block in &v.blocks {
                assert!(
                    !matches!(block, ChangelogBlock::H2 { .. }),
                    "version blocks must not contain nested H2 headings"
                );
                let text = match block {
                    ChangelogBlock::Paragraph(spans) | ChangelogBlock::Bullet(spans) => spans
                        .iter()
                        .map(|s| match s {
                            InlineSpan::Text(t)
                            | InlineSpan::Bold(t)
                            | InlineSpan::Code(t)
                            | InlineSpan::Link { label: t, .. } => t.as_str(),
                        })
                        .collect::<String>(),
                    ChangelogBlock::H3(h) => h.clone(),
                    ChangelogBlock::H2 { title, .. } => title.clone(),
                };
                assert!(
                    !text.contains("本文件记录") && !text.contains("Keep a Changelog"),
                    "non-version preamble leaked into version {}: {text}",
                    v.id
                );
            }
        }
        let has_commit_pill = versions.iter().any(|v| {
            v.blocks.iter().any(|b| match b {
                ChangelogBlock::Bullet(spans) => spans.iter().any(|s| {
                    matches!(
                        s,
                        InlineSpan::Link {
                            is_ref: true,
                            url,
                            ..
                        } if url.starts_with("https://github.com/icexiv/icexiv-craft/commit/")
                    )
                }),
                _ => false,
            })
        });
        assert!(
            has_commit_pill,
            "embedded CHANGELOG bullets must parse clickable commit hash links"
        );
    }

    #[test]
    fn parse_changelog_versions_strips_preamble_trailing_links_and_empty_unreleased() {
        let md = r#"# 更新日志

本文件记录客户端的用户可见变更。格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

- 导语中的无关列表项也必须忽略

## [Unreleased]

<!-- 暂无未发布变更 -->

### 新增

## [0.2.0] - 2026-12-30

### 新增
- 支持新特性 A ([1234567](https://github.com/icexiv/icexiv-craft/commit/1234567))

### 修复
- 修复问题 B

## [0.1.0] - 2026-12-28

首个正式版发布。

### 新增
- 初始版本

## 非版本尾部章节
- 这段也不应归入 0.1.0

[Unreleased]: https://github.com/icexiv/icexiv-craft/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/icexiv/icexiv-craft/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/icexiv/icexiv-craft/releases/tag/v0.1.0
"#;
        let versions = parse_changelog_versions(md);
        assert_eq!(versions.len(), 2, "empty Unreleased must be hidden");
        assert_eq!(versions[0].id, "0.2.0");
        assert_eq!(versions[0].list_label, "v0.2.0");
        assert_eq!(versions[0].title, "v0.2.0");
        assert_eq!(versions[0].date.as_deref(), Some("2026-12-30"));
        assert!(!versions[0].is_unreleased);
        assert_eq!(versions[0].blocks.len(), 4); // H3 新增, Bullet, H3 修复, Bullet

        assert_eq!(versions[1].id, "0.1.0");
        assert_eq!(versions[1].date.as_deref(), Some("2026-12-28"));
        assert_eq!(versions[1].blocks.len(), 3); // Paragraph, H3 新增, Bullet
        // Ensure trailing non-version section and reference links are excluded from 0.1.0
        for b in &versions[1].blocks {
            let debug = format!("{b:?}");
            assert!(
                !debug.contains("非版本尾部章节")
                    && !debug.contains("不应归入")
                    && !debug.contains("compare/v0.2.0"),
                "leaked trailing content into 0.1.0: {debug}"
            );
        }
    }

    #[test]
    fn parse_changelog_versions_keeps_populated_unreleased_first() {
        let md = r#"# Changelog

All notable changes will be documented in this file.

## [Unreleased]

### 优化
- 弹窗改为左右分栏

### 修复
<!-- 空分组应自动裁剪 -->

## [v0.1.1] - 2026-12-29

### 修复
- 修复热键栏识别

[unreleased]: https://github.com/icexiv/icexiv-craft/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/icexiv/icexiv-craft/releases/tag/v0.1.1
"#;
        let versions = parse_changelog_versions(md);
        assert_eq!(versions.len(), 2);
        assert!(versions[0].is_unreleased);
        assert_eq!(versions[0].id, "unreleased");
        assert_eq!(versions[0].list_label, "未发布");
        assert_eq!(versions[0].title, "未发布变更 (Unreleased)");
        assert_eq!(versions[0].date, None);
        // Empty `### 修复` should be pruned, leaving only `### 优化` + 1 bullet
        assert_eq!(versions[0].blocks.len(), 2);
        assert!(matches!(&versions[0].blocks[0], ChangelogBlock::H3(h) if h == "优化"));

        assert_eq!(versions[1].id, "0.1.1");
        assert_eq!(versions[1].list_label, "v0.1.1");
        assert_eq!(versions[1].date.as_deref(), Some("2026-12-29"));
    }

    #[test]
    fn parse_changelog_versions_handles_empty_and_no_version_inputs() {
        assert!(parse_changelog_versions("").is_empty());
        assert!(parse_changelog_versions("   \n\n  ").is_empty());
        assert!(parse_changelog_versions("# 更新日志\n\n本文件记录变更。\n").is_empty());
        assert!(
            parse_changelog_versions(
                "## [Unreleased]\n\n<!-- empty -->\n[Unreleased]: https://example.com\n"
            )
            .is_empty()
        );
    }

    #[test]
    fn default_version_selection_matches_running_version_or_falls_back_to_top() {
        let md = r#"# 更新日志
## [Unreleased]
### 新增
- 开发中特性

## [0.1.1] - 2026-12-29
### 新增
- 0.1.1 特性

## [0.1.0] - 2026-12-28
### 新增
- 0.1.0 特性
"#;
        let versions = parse_changelog_versions(md);
        assert_eq!(normalize_version_key("v0.1.1"), "0.1.1");
        assert_eq!(normalize_version_key("V0.1.0"), "0.1.0");
        assert!(version_entry_matches(&versions[1], "0.1.1"));
        assert!(version_entry_matches(&versions[1], "v0.1.1"));
        assert!(!version_entry_matches(&versions[0], "0.1.1"));

        // Running version exists -> select it
        assert_eq!(resolve_default_version_index(&versions, "0.1.1"), Some(1));
        assert_eq!(
            resolve_default_version_id(&versions, "v0.1.0").as_deref(),
            Some("0.1.0")
        );
        // Running version not in list (e.g. dev-build or newer version) -> select top entry (index 0)
        assert_eq!(
            resolve_default_version_index(&versions, "dev-build"),
            Some(0)
        );
        assert_eq!(resolve_default_version_index(&versions, "0.2.0"), Some(0));
        assert_eq!(resolve_default_version_index(&[], "0.1.1"), None);
    }

    #[test]
    fn incoming_release_notes_supports_both_flat_and_versioned_markdown() {
        let flat = "### 新增\n- 特性一\n[0.2.0]: https://github.com/icexiv/icexiv-craft/releases/tag/v0.2.0\n";
        let flat_blocks = parse_incoming_release_notes(flat);
        assert_eq!(flat_blocks.len(), 2);
        assert!(matches!(&flat_blocks[0], ChangelogBlock::H3(h) if h == "新增"));

        let versioned =
            "# Changelog\n\n导语应忽略\n\n## [0.2.0] - 2026-12-30\n### 修复\n- 修复项\n";
        let ver_blocks = parse_incoming_release_notes(versioned);
        assert_eq!(ver_blocks.len(), 2);
        assert!(matches!(&ver_blocks[0], ChangelogBlock::H3(h) if h == "修复"));
    }

    #[test]
    fn embedded_changelog_legacy_block_parser_still_works() {
        let blocks = parse_markdown_changelog(EMBEDDED_CHANGELOG_MD);
        assert!(
            blocks.iter().any(|b| matches!(
                b,
                ChangelogBlock::H2 {
                    is_unreleased: true,
                    ..
                }
            )),
            "embedded CHANGELOG must contain an Unreleased section"
        );
        assert!(
            blocks
                .iter()
                .any(|b| matches!(b, ChangelogBlock::H3(s) if s == "新增")),
            "embedded CHANGELOG must contain 新增 section"
        );
    }

    #[test]
    fn inline_parser_handles_code_bold_links_commit_pills_and_issue_refs() {
        let spans = parse_inline_spans(
            "修复 `required_quality` 判定 **重要** #42 ([940336b](https://github.com/icexiv/icexiv-craft/commit/940336b))",
        );
        assert!(
            spans
                .iter()
                .any(|s| matches!(s, InlineSpan::Code(c) if c == "required_quality"))
        );
        assert!(
            spans
                .iter()
                .any(|s| matches!(s, InlineSpan::Bold(b) if b == "重要"))
        );
        assert!(spans.iter().any(|s| matches!(
            s,
            InlineSpan::Link {
                label,
                url,
                is_ref: true
            } if label == "#42" && url == "https://github.com/icexiv/icexiv-craft/issues/42"
        )));
        assert!(spans.iter().any(|s| matches!(
            s,
            InlineSpan::Link {
                label,
                url,
                is_ref: true
            } if label == "940336b" && url == "https://github.com/icexiv/icexiv-craft/commit/940336b"
        )));

        // Multi-commit parenthetical group unwraps cleanly without stray parens or commas
        let multi = parse_inline_spans(
            "优化样式 ([14ebc89](https://github.com/icexiv/icexiv-craft/commit/14ebc89), [6457a44](https://github.com/icexiv/icexiv-craft/commit/6457a44))",
        );
        assert_eq!(
            multi,
            vec![
                InlineSpan::Text("优化样式".to_string()),
                InlineSpan::Link {
                    label: "14ebc89".to_string(),
                    url: "https://github.com/icexiv/icexiv-craft/commit/14ebc89".to_string(),
                    is_ref: true,
                },
                InlineSpan::Link {
                    label: "6457a44".to_string(),
                    url: "https://github.com/icexiv/icexiv-craft/commit/6457a44".to_string(),
                    is_ref: true,
                },
            ]
        );
    }

    #[test]
    fn update_card_title_and_preview_extraction() {
        assert_eq!(
            format_update_card_title("0.2.0", Some("v0.2.0"), Some("abcdef1234567890")),
            "发现新版本 v0.2.0"
        );
        assert_eq!(
            format_update_card_title("dev-build", Some("dev-build"), Some("66f6e1f0117ea3c3")),
            "发现新开发版 · 66f6e1f"
        );
        assert_eq!(
            format_update_card_title("dev-build (940336b)", None, None),
            "发现新开发版 · 940336b"
        );
        assert_eq!(
            update_target_id("v0.2.0", "0.2.0", "abcdef1234"),
            "v0.2.0:abcdef1234"
        );

        let notes = "### 新增\n- 支持右下角更新通知卡片 ([d3b78de](https://github.com/icexiv/icexiv-craft/commit/d3b78de))\n- 内置 Markdown 更新日志查看器 #18\n- 第三条更新内容\n- 第四条应被截断\n";
        let preview = extract_release_notes_preview(notes, 3, 24);
        assert_eq!(preview.len(), 3);
        assert!(!preview[0].contains("d3b78de"));
        assert!(!preview[1].contains("#18"));
    }
}
