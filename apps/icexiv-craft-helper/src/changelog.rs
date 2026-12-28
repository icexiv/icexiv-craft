//! Embedded app-scoped changelog and dependency-free Markdown parser for the
//! bottom-right Update Card preview and In-App Changelog Viewer modal.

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

/// Parse Markdown changelog / release notes into structured blocks with clickable inline links.
pub fn parse_markdown_changelog(md: &str) -> Vec<ChangelogBlock> {
    let cleaned = strip_html_comments(md);
    let mut blocks = Vec::new();
    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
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
        // 1. Check wrapped reference link `([label](url))`
        if bytes[i] == b'('
            && i + 1 < len
            && bytes[i + 1] == b'['
            && let Some((label, url, next_i)) = try_parse_md_link(input, i + 1)
            && next_i < len
            && bytes[next_i] == b')'
        {
            let clean_label = label.trim().trim_matches('`').to_string();
            let is_ref = is_commit_hash_label(&clean_label) || is_issue_ref_label(&clean_label);
            if is_ref && is_safe_https_url(&url) {
                let trimmed_end = buf.trim_end_matches(' ').len();
                buf.truncate(trimmed_end);
                flush_text(&mut buf, &mut spans);
                spans.push(InlineSpan::Link {
                    label: clean_label,
                    url,
                    is_ref: true,
                });
                i = next_i + 1;
                continue;
            }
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
        ChangelogBlock, EMBEDDED_CHANGELOG_MD, InlineSpan, extract_release_notes_preview,
        format_update_card_title, parse_inline_spans, parse_markdown_changelog, update_target_id,
    };

    #[test]
    fn embedded_changelog_parses_sections_bullets_and_commit_links() {
        assert!(!EMBEDDED_CHANGELOG_MD.trim().is_empty());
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
        let has_commit_pill = blocks.iter().any(|b| match b {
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
        });
        assert!(
            has_commit_pill,
            "embedded CHANGELOG bullets must parse clickable commit hash links"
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
