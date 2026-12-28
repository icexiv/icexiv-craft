#!/usr/bin/env python3
"""Package icexiv-craft-helper release binaries and generate eorzea.json-aligned manifest JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PLATFORMS = (
    "linux-x86_64",
    "windows-x86_64",
    "macos-aarch64",
    "macos-x86_64",
)
PLATFORM_LABELS = {
    "windows-x86_64": "Windows (x86_64)",
    "linux-x86_64": "Linux (x86_64)",
    "macos-aarch64": "macOS (Apple Silicon, 实验性)",
    "macos-x86_64": "macOS (Intel, 实验性)",
}
CHANNELS = ("stable", "dev")
DEV_FIXED_VERSIONS = ("dev-build", "dev")
DEFAULT_CDN_BASE_URL = "https://cdn.icexiv.top/releases/icexiv-craft"
DEFAULT_GITHUB_REPO = "icexiv/icexiv-craft"
DEFAULT_MIN_UPDATER_VERSION = "0.1.0"
# Historical migration offset: legacy repo icexiv/icexiv-craft-helper published
# dev build 3 to https://icexiv.top/downloads/icexiv-craft-helper.json before
# migrating to icexiv/icexiv-craft where github.run_number restarted at 1.
LEGACY_BUILD_NUMBER_OFFSET = 10
REPO_ROOT = Path(__file__).resolve().parents[1]
APP_ASSETS_DIR = REPO_ROOT / "apps" / "icexiv-craft-helper" / "assets"
APP_CHANGELOG_PATH = REPO_ROOT / "apps" / "icexiv-craft-helper" / "CHANGELOG.md"
MACOS_ICON_PATH = APP_ASSETS_DIR / "icexiv-craft-helper.icns"
LINUX_ICON_PATH = APP_ASSETS_DIR / "icexiv-craft-helper.png"
LINUX_DESKTOP_PATH = APP_ASSETS_DIR / "icexiv-craft-helper.desktop"
CLIENT_CHANGELOG_PATHS = (
    "apps/icexiv-craft-helper",
    "crates/platform",
    "crates/overlay",
    "crates/vision",
    "crates/craft-session",
    "crates/updater",
    "crates/local-api",
)
_CHANGELOG_HEADING_RE = re.compile(r"^##\s+\[([^\]]+)\](?:\s*-\s*.*)?\s*$")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")
_ISSUE_REF_RE = re.compile(r"(?<![A-Za-z0-9_/\[\-])#(\d+)\b")
_COMMIT_LINE_RE = re.compile(r"^(?:-\s+)?`?([0-9a-fA-F]{7,40})`?\s+(.+)$")
_CONVENTIONAL_PREFIX_RE = re.compile(r"^([a-zA-Z]+)(?:\([^)]*\))?!?:\s*(.+)$")


def effective_build_number(
    run_number: int, *, offset: int = LEGACY_BUILD_NUMBER_OFFSET
) -> int:
    """Compute monotonic client release build number after legacy repo migration."""
    if isinstance(run_number, bool) or not isinstance(run_number, int) or run_number <= 0:
        raise ValueError(f"run_number must be a positive integer, got {run_number!r}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"offset must be a non-negative integer, got {offset!r}")
    return run_number + offset


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_version_label(version: str) -> str:
    if version in DEV_FIXED_VERSIONS or version.startswith(("v", "dev-")):
        return version
    return f"v{version}"


def expected_archive_filename(platform: str, version: str) -> str:
    if platform not in PLATFORMS:
        raise ValueError(f"invalid platform: {platform}")
    stem = f"icexiv-craft-helper-{archive_version_label(version)}-{platform}"
    if platform.startswith("windows"):
        return f"{stem}.zip"
    if platform.startswith("macos"):
        return f"{stem}.app.tar.gz"
    return f"{stem}.tar.gz"


def _workspace_package_version() -> str:
    cargo_toml = REPO_ROOT / "Cargo.toml"
    if cargo_toml.is_file():
        data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
        ws_ver = data.get("workspace", {}).get("package", {}).get("version")
        if isinstance(ws_ver, str) and ws_ver.strip():
            return ws_ver.strip().split("-")[0]
    return "0.1.0"


def _macos_short_version(version: str) -> str:
    candidate = version.lstrip("v").split("-")[0]
    if re.fullmatch(r"\d+(?:\.\d+){1,2}", candidate):
        return candidate
    return _workspace_package_version()


def package(
    target: Path,
    platform: str,
    version: str,
    output: Path,
    *,
    strip_binary: bool = True,
) -> Path:
    if platform not in PLATFORMS or not re.fullmatch(r"[A-Za-z0-9._+-]+", version):
        raise ValueError(f"invalid platform or version: {platform} / {version}")
    output.mkdir(parents=True, exist_ok=True)
    windows = platform.startswith("windows")
    binary = "icexiv-craft-helper"
    source = target / (binary + (".exe" if windows else ""))
    if not source.is_file():
        raise ValueError(f"missing binary: {source}")

    if not windows:
        source.chmod(0o755)
        if strip_binary and shutil.which("strip"):
            subprocess.run(["strip", str(source)], check=False)

    archive_path = output / expected_archive_filename(platform, version)
    if windows:
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(source, source.name)
        return archive_path

    if platform.startswith("macos"):
        if not MACOS_ICON_PATH.is_file():
            raise ValueError(f"missing macOS app icon: {MACOS_ICON_PATH}")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "icexiv-craft-helper.app" / "Contents"
            (bundle / "MacOS").mkdir(parents=True, exist_ok=True)
            (bundle / "Resources").mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, bundle / "MacOS" / "icexiv-craft-helper")
            (bundle / "MacOS" / "icexiv-craft-helper").chmod(0o755)
            shutil.copy2(MACOS_ICON_PATH, bundle / "Resources" / "icexiv-craft-helper.icns")
            with (bundle / "Info.plist").open("wb") as fp:
                plistlib.dump(
                    {
                        "CFBundleExecutable": "icexiv-craft-helper",
                        "CFBundleName": "icexiv-craft-helper",
                        "CFBundleDisplayName": "icexiv-craft-helper",
                        "CFBundleIdentifier": "top.icexiv.craft-helper",
                        "CFBundlePackageType": "APPL",
                        "CFBundleIconFile": "icexiv-craft-helper.icns",
                        "CFBundleShortVersionString": _macos_short_version(version),
                        "CFBundleVersion": (
                            os.environ.get("BUILD_NUMBER")
                            or os.environ.get("ICEXIV_CRAFT_HELPER_BUILD_NUMBER")
                            or os.environ.get("GITHUB_RUN_NUMBER", "1")
                        ),
                        "NSHighResolutionCapable": True,
                    },
                    fp,
                )
            with tarfile.open(archive_path, "w:gz") as tf:
                tf.add(bundle.parent, arcname="icexiv-craft-helper.app")
            return archive_path

    if not LINUX_ICON_PATH.is_file():
        raise ValueError(f"missing Linux app icon: {LINUX_ICON_PATH}")
    if not LINUX_DESKTOP_PATH.is_file():
        raise ValueError(f"missing Linux desktop entry: {LINUX_DESKTOP_PATH}")
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(source, arcname=source.name)
        tf.add(LINUX_DESKTOP_PATH, arcname=LINUX_DESKTOP_PATH.name)
        tf.add(LINUX_ICON_PATH, arcname=LINUX_ICON_PATH.name)
    return archive_path


def release_files(directory: Path) -> list[Path]:
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and p.name.startswith("icexiv-craft-helper-")
        and p.name.endswith((".zip", ".tar.gz", ".app.tar.gz"))
    )


def render_dev_release_title(
    commit: str, build: int | None = None, *, version: str = "dev-build"
) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError(f"commit must be a 40-char hex SHA: {commit}")
    if build is not None and (
        isinstance(build, bool) or not isinstance(build, int) or build <= 0
    ):
        raise ValueError(f"build must be a positive integer: {build!r}")
    if version not in DEV_FIXED_VERSIONS:
        raise ValueError(f"dev version must be one of {DEV_FIXED_VERSIONS}: {version!r}")
    return f"icexiv-craft-helper {version} ({commit[:7]})"


def _normalize_changelog_key(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.lower() == "unreleased":
        return "unreleased"
    return cleaned.lstrip("v")


def _has_meaningful_changelog_content(body: str) -> bool:
    without_comments = _HTML_COMMENT_RE.sub("", body)
    for raw_line in without_comments.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        return True
    return False


def parse_changelog_sections(text: str) -> dict[str, str]:
    """Parse Keep a Changelog `## [version]` sections into a normalized dict."""
    sections: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        m = _CHANGELOG_HEADING_RE.match(line.strip())
        if m:
            if current_key is not None:
                sections[current_key] = "\n".join(buf).strip()
            current_key = _normalize_changelog_key(m.group(1))
            buf = []
        elif current_key is not None:
            buf.append(line)
    if current_key is not None:
        sections[current_key] = "\n".join(buf).strip()
    return sections


def extract_changelog_section(text: str, version_or_tag: str) -> str | None:
    """Return non-empty body for a `[version]` or `[Unreleased]` section, else None."""
    key = _normalize_changelog_key(version_or_tag)
    body = parse_changelog_sections(text).get(key)
    if body is None or not _has_meaningful_changelog_content(body):
        return None
    return body


def extract_stable_release_notes(
    text: str,
    version_or_tag: str,
    *,
    changelog_path: Path | str = APP_CHANGELOG_PATH,
) -> str:
    """Extract the exact `[X.Y.Z]` section for a stable release tag; fail if missing/empty."""
    ver = _normalize_changelog_key(version_or_tag)
    if not ver or ver == "unreleased":
        raise ValueError(f"invalid stable version/tag for changelog lookup: {version_or_tag!r}")
    body = extract_changelog_section(text, ver)
    if body is None:
        raise ValueError(
            f"Missing or empty changelog section [{ver}] in {changelog_path}. "
            f"Add user-facing notes under `## [{ver}]` before publishing stable release v{ver}."
        )
    return body


def load_stable_release_notes(
    version_or_tag: str,
    *,
    changelog_path: Path = APP_CHANGELOG_PATH,
) -> str:
    if not changelog_path.is_file():
        raise ValueError(f"missing changelog file: {changelog_path}")
    return extract_stable_release_notes(
        changelog_path.read_text(encoding="utf-8"),
        version_or_tag,
        changelog_path=changelog_path,
    )


def load_unreleased_notes(*, changelog_path: Path = APP_CHANGELOG_PATH) -> str | None:
    if not changelog_path.is_file():
        return None
    return extract_changelog_section(changelog_path.read_text(encoding="utf-8"), "Unreleased")


def linkify_issue_refs(text: str, *, github_repo: str = DEFAULT_GITHUB_REPO) -> str:
    """Convert bare `#123` references into clickable GitHub links without touching existing links."""
    out: list[str] = []
    pos = 0
    for match in _MARKDOWN_LINK_RE.finditer(text):
        prefix = text[pos : match.start()]
        out.append(
            _ISSUE_REF_RE.sub(
                lambda m: f"[#{m.group(1)}](https://github.com/{github_repo}/issues/{m.group(1)})",
                prefix,
            )
        )
        out.append(match.group(0))
        pos = match.end()
    tail = text[pos:]
    out.append(
        _ISSUE_REF_RE.sub(
            lambda m: f"[#{m.group(1)}](https://github.com/{github_repo}/issues/{m.group(1)})",
            tail,
        )
    )
    return "".join(out)


def linkify_commit_line(line: str, *, github_repo: str = DEFAULT_GITHUB_REPO) -> str:
    """Format a commit bullet with a clickable short commit hash link and `#PR/#Issue` links."""
    stripped = line.strip()
    if not stripped:
        return ""
    if "](https://" in stripped:
        body = stripped[2:].strip() if stripped.startswith("- ") else stripped
        return f"- {linkify_issue_refs(body, github_repo=github_repo)}"
    m = _COMMIT_LINE_RE.match(stripped)
    if m:
        sha, subject = m.group(1), m.group(2).strip()
        short = sha[:7]
        linked_subject = linkify_issue_refs(subject, github_repo=github_repo)
        return f"- [{short}](https://github.com/{github_repo}/commit/{sha}) {linked_subject}"
    body = stripped[2:].strip() if stripped.startswith("- ") else stripped
    return f"- {linkify_issue_refs(body, github_repo=github_repo)}"


def is_client_facing_path(path: str) -> bool:
    normalized = path.replace("\\", "/").lstrip("./")
    return any(
        normalized == prefix or normalized.startswith(f"{prefix}/")
        for prefix in CLIENT_CHANGELOG_PATHS
    )


def filter_client_commits(commits: list[dict]) -> list[dict]:
    """Filter commit dicts (`sha`, `subject`, `files`) to client-facing paths only."""
    result: list[dict] = []
    for item in commits:
        files = item.get("files") or []
        if any(is_client_facing_path(f) for f in files):
            result.append(item)
    return result


def categorize_commit_subject(subject: str) -> tuple[str, str]:
    text = subject.strip()
    m = _CONVENTIONAL_PREFIX_RE.match(text)
    if m:
        kind = m.group(1).lower()
        desc = m.group(2).strip()
        if kind == "feat":
            return ("新增", desc)
        if kind == "fix":
            return ("修复", desc)
        return ("优化", desc)
    return ("优化", text)


def format_changelog_draft(
    commits: list[dict],
    *,
    github_repo: str = DEFAULT_GITHUB_REPO,
) -> str:
    """Render categorized Markdown changelog draft for client-facing commits."""
    filtered = filter_client_commits(commits)
    buckets: dict[str, list[str]] = {"新增": [], "修复": [], "优化": []}
    for item in filtered:
        sha = str(item["sha"]).strip()
        subject = str(item["subject"]).strip()
        if not sha or not subject:
            continue
        category, desc = categorize_commit_subject(subject)
        linked_desc = linkify_issue_refs(desc, github_repo=github_repo)
        short = sha[:7]
        commit_link = f"[{short}](https://github.com/{github_repo}/commit/{sha})"
        buckets[category].append(f"- {linked_desc} ({commit_link})")

    lines = ["## [Unreleased]"]
    any_entry = False
    for section in ("新增", "修复", "优化"):
        entries = buckets[section]
        if not entries:
            continue
        any_entry = True
        lines.append("")
        lines.append(f"### {section}")
        lines.extend(entries)
    if not any_entry:
        lines.append("")
        lines.append("<!-- 暂无客户端相关变更 -->")
    return "\n".join(lines) + "\n"


def _resolve_default_since_ref(repo_root: Path) -> str | None:
    for cmd in (
        ["git", "describe", "--tags", "--abbrev=0", "--exclude=dev-build"],
        ["git", "describe", "--tags", "--abbrev=0"],
    ):
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    return None


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    """Return True if `ref` resolves to a valid commit in `repo_root`."""
    proc = subprocess.run(
        ["git", "rev-parse", "-q", "--verify", f"{ref}^{{commit}}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def collect_git_commits(
    repo_root: Path,
    *,
    since: str | None = None,
    until: str = "HEAD",
    max_count: int = 50,
) -> list[dict]:
    """Collect non-merge commits with changed file paths from git log."""
    since_ref = since if since is not None else _resolve_default_since_ref(repo_root)
    if since_ref and not _git_ref_exists(repo_root, since_ref):
        since_ref = None
    rev_spec = f"{since_ref}..{until}" if since_ref else until
    cmd = [
        "git",
        "log",
        "--no-merges",
        f"--max-count={max_count}",
        "--name-only",
        "--pretty=format:__COMMIT__%H%x1f%s",
        rev_spec,
        "--",
        *CLIENT_CHANGELOG_PATHS,
    ]
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(f"git log failed: {proc.stderr.strip()}")
    commits: list[dict] = []
    current: dict | None = None
    for raw_line in proc.stdout.splitlines():
        if raw_line.startswith("__COMMIT__"):
            if current is not None:
                commits.append(current)
            payload = raw_line[len("__COMMIT__") :]
            sha, _, subject = payload.partition("\x1f")
            current = {"sha": sha.strip(), "subject": subject.strip(), "files": []}
        else:
            path = raw_line.strip()
            if path and current is not None:
                current["files"].append(path)
    if current is not None:
        commits.append(current)
    return commits


def render_dev_manifest_notes(
    commit: str,
    build: int | None = None,
    *,
    changes: list[str] | None = None,
    unreleased_notes: str | None = None,
    max_items: int = 10,
    github_repo: str = DEFAULT_GITHUB_REPO,
) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError(f"commit must be a 40-char hex SHA: {commit}")
    if build is not None and (
        isinstance(build, bool) or not isinstance(build, int) or build <= 0
    ):
        raise ValueError(f"build must be a positive integer: {build!r}")
    lines = [f"Dev 构建（{commit[:7]}）"]
    unreleased_clean = (
        unreleased_notes.strip()
        if unreleased_notes and _has_meaningful_changelog_content(unreleased_notes)
        else ""
    )
    cleaned = [
        linkify_commit_line(line, github_repo=github_repo)
        for line in (changes or [])
        if line.strip()
    ]
    if unreleased_clean:
        lines.append("")
        lines.append(unreleased_clean)
        if cleaned:
            lines.append("")
            lines.append("### 近期提交")
            lines.extend(cleaned[:max_items])
    else:
        for entry in cleaned[:max_items]:
            lines.append(entry)
    return "\n".join(lines)


def _format_workflow_run_link(workflow_run_url: str | None) -> str | None:
    if workflow_run_url is None:
        return None
    url = workflow_run_url.strip()
    if not url:
        return None
    if not url.startswith("https://"):
        raise ValueError(f"workflow_run_url must use https://: {workflow_run_url!r}")
    match = re.search(r"/actions/runs/(\d+)(?:/.*)?$", url)
    if match:
        return f"[Actions Run #{match.group(1)}]({url})"
    return f"[查看 GitHub Actions 构建日志]({url})"


def render_dev_release_body(
    directory: Path,
    *,
    commit: str,
    build: int | None = None,
    attempt: int | None = None,
    published_at: str,
    version: str = "dev-build",
    changes: list[str] | None = None,
    unreleased_notes: str | None = None,
    github_repo: str = DEFAULT_GITHUB_REPO,
    workflow_run_url: str | None = None,
) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError(f"commit must be a 40-char hex SHA: {commit}")
    if build is not None and (
        isinstance(build, bool) or not isinstance(build, int) or build <= 0
    ):
        raise ValueError(f"build must be a positive integer: {build!r}")
    if attempt is not None and (
        isinstance(attempt, bool) or not isinstance(attempt, int) or attempt <= 0
    ):
        raise ValueError(f"attempt must be a positive integer: {attempt!r}")
    if version not in DEV_FIXED_VERSIONS:
        raise ValueError(f"dev version must be one of {DEV_FIXED_VERSIONS}: {version!r}")

    run_link = _format_workflow_run_link(workflow_run_url)
    short_sha = commit[:7]
    rows: list[str] = []
    found_platforms: set[str] = set()
    for path in release_files(directory):
        platform = next((p for p in PLATFORMS if f"-{p}." in path.name), None)
        if not platform:
            continue
        found_platforms.add(platform)
        size_mib = path.stat().st_size / (1024 * 1024)
        digest = sha256_file(path)
        rows.append(
            f"| {PLATFORM_LABELS.get(platform, platform)} | `{path.name}` | {size_mib:.2f} MiB | `{digest}` |"
        )
    if not {"linux-x86_64", "windows-x86_64"}.issubset(found_platforms):
        raise ValueError("required linux-x86_64 and windows-x86_64 packages are missing")

    cleaned_changes = [
        linkify_commit_line(line, github_repo=github_repo)
        for line in (changes or [])
        if line.strip()
    ]
    if cleaned_changes:
        changes_block = "\n".join(cleaned_changes)
    else:
        changes_block = (
            f"- [{short_sha}](https://github.com/{github_repo}/commit/{commit}) Rolling dev-build"
        )

    meta_lines = [
        f"- **Commit**: [`{short_sha}`](https://github.com/{github_repo}/commit/{commit}) (`{commit}`)",
    ]
    if run_link is not None:
        meta_lines.append(f"- **构建记录**: {run_link}")
    meta_lines.extend(
        [
            f"- **Built at (UTC)**: `{published_at}`",
            "- **安装说明**: Windows 解压 ZIP 后运行 `icexiv-craft-helper.exe`；Linux 解压 `.tar.gz` 后运行；macOS 解压 `.app.tar.gz`（实验性构建，未签名或公证）。",
        ]
    )

    unreleased_block = ""
    if unreleased_notes and _has_meaningful_changelog_content(unreleased_notes):
        unreleased_block = f"### 待发布变更（Unreleased）\n\n{unreleased_notes.strip()}\n\n"

    return (
        f"滚动开发版（`{version}`），每次推送 `main` 自动清空旧附件并覆盖为最新构建，文件名保持固定不含 commit hash。\n\n"
        + "\n".join(meta_lines)
        + "\n\n"
        + unreleased_block
        + "### 近期变更\n\n"
        f"{changes_block}\n\n"
        "### 资产与 SHA-256 校验\n\n"
        "| 平台 | 文件名 | 大小 | SHA-256 |\n"
        "| :--- | :--- | ---: | :--- |\n"
        + "\n".join(rows)
        + "\n"
    )


def build_manifest(
    directory: Path,
    *,
    channel: str,
    commit: str,
    version: str,
    tag: str,
    build: int,
    published_at: str,
    attempt: int | None = None,
    release_notes: str = "",
    github_repo: str = DEFAULT_GITHUB_REPO,
    cdn_base_url: str = DEFAULT_CDN_BASE_URL,
    min_updater_version: str = DEFAULT_MIN_UPDATER_VERSION,
    existing_manifest: dict | None = None,
) -> dict:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError(f"commit must be a 40-char hex SHA: {commit}")
    if channel not in CHANNELS:
        raise ValueError(f"invalid channel: {channel}")
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", tag):
        raise ValueError(f"invalid tag: {tag}")
    if isinstance(build, bool) or not isinstance(build, int) or build <= 0:
        raise ValueError(f"build must be a positive integer: {build!r}")
    if attempt is not None and (
        isinstance(attempt, bool) or not isinstance(attempt, int) or attempt <= 0
    ):
        raise ValueError(f"attempt must be a positive integer: {attempt!r}")
    if channel == "dev":
        if version not in DEV_FIXED_VERSIONS:
            raise ValueError(
                f"dev version must be fixed ({', '.join(DEV_FIXED_VERSIONS)}), got {version!r}"
            )
        if tag != "dev-build":
            raise ValueError(f"dev channel tag must be 'dev-build', got {tag!r}")

    manifest = (
        json.loads(json.dumps(existing_manifest))
        if existing_manifest is not None
        else {"schema": 1, "source": "cdn", "channels": {"stable": None, "dev": None}}
    )
    if manifest.get("schema") != 1 or manifest.get("source") != "cdn":
        raise ValueError("existing manifest must have schema == 1 and source == 'cdn'")
    previous = manifest["channels"].get(channel)
    if previous and previous.get("build") is not None and int(previous["build"]) > build:
        raise ValueError("refusing to overwrite a newer channel build")

    assets: dict[str, dict] = {}
    cdn_base = cdn_base_url.rstrip("/")
    for path in release_files(directory):
        platform = next((p for p in PLATFORMS if f"-{p}." in path.name), None)
        if not platform or platform in assets:
            raise ValueError(f"invalid or duplicate platform package: {path.name}")
        want_name = expected_archive_filename(platform, version)
        if path.name != want_name:
            raise ValueError(
                f"unexpected archive filename for {channel} ({version}): got {path.name!r}, expected {want_name!r}"
            )
        digest = sha256_file(path)
        size = path.stat().st_size
        assets[platform] = {
            "filename": path.name,
            "url": f"{cdn_base}/{tag}/{path.name}",
            "fallback_url": f"https://github.com/{github_repo}/releases/download/{tag}/{path.name}",
            "sha256": digest,
            "size": size,
            "experimental": platform.startswith("macos"),
        }

    if not {"linux-x86_64", "windows-x86_64"}.issubset(assets):
        raise ValueError("required linux-x86_64 and windows-x86_64 packages are missing")

    channel_entry: dict = {
        "version": version,
        "tag": tag,
        "commit": commit,
        "build": build,
        "published_at": published_at,
        "release_notes": release_notes,
        "release_notes_url": f"https://github.com/{github_repo}/releases/tag/{tag}",
        "min_updater_version": min_updater_version,
        "assets": assets,
    }
    if attempt is not None:
        channel_entry["attempt"] = attempt
    manifest["channels"][channel] = channel_entry
    return manifest


def write_manifest_atomic(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_dry_run() -> int:
    """End-to-end 4-platform packaging & eorzea.json-aligned manifest validation without side effects."""
    with tempfile.TemporaryDirectory(prefix="icexiv-craft-helper-dryrun-") as tmp_str:
        tmp = Path(tmp_str)
        stable_dist = tmp / "dist-stable"
        dev_dist = tmp / "dist-dev"
        version = "0.1.0"
        tag = f"v{version}"
        commit = "0123456789abcdef0123456789abcdef01234567"
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for plat in PLATFORMS:
            target = tmp / f"target-{plat}"
            target.mkdir(parents=True, exist_ok=True)
            bin_name = (
                "icexiv-craft-helper.exe" if plat.startswith("windows") else "icexiv-craft-helper"
            )
            (target / bin_name).write_bytes(
                f"icexiv-craft-helper dry-run binary ({plat})".encode()
            )
            package(target, plat, version, stable_dist, strip_binary=False)
            package(target, plat, "dev-build", dev_dist, strip_binary=False)

        stable_manifest = build_manifest(
            stable_dist,
            channel="stable",
            commit=commit,
            version=version,
            tag=tag,
            build=1,
            attempt=1,
            published_at=now_utc,
            release_notes="Dry-run verification build for icexiv-craft-helper v0.1.0.",
        )
        dev_title = render_dev_release_title(commit)
        dev_notes = render_dev_manifest_notes(
            commit, changes=["- 0123456 dry-run dev-build verification"]
        )
        dev_body = render_dev_release_body(
            dev_dist,
            commit=commit,
            published_at=now_utc,
            changes=["- 0123456 dry-run dev-build verification"],
            workflow_run_url=f"https://github.com/{DEFAULT_GITHUB_REPO}/actions/runs/1234567890",
        )
        merged = build_manifest(
            dev_dist,
            channel="dev",
            commit=commit,
            version="dev-build",
            tag="dev-build",
            build=11,
            attempt=1,
            published_at=now_utc,
            release_notes=dev_notes,
            existing_manifest=stable_manifest,
        )

        assert merged["schema"] == 1
        assert merged["source"] == "cdn"
        assert set(merged["channels"].keys()) == {"stable", "dev"}
        assert dev_title == f"icexiv-craft-helper dev-build ({commit[:7]})"
        assert dev_notes.splitlines()[0] == f"Dev 构建（{commit[:7]}）"
        assert merged["channels"]["dev"]["build"] == 11
        for ch_name, ch_tag in (("stable", tag), ("dev", "dev-build")):
            ch = merged["channels"][ch_name]
            assert ch is not None
            assert set(ch["assets"].keys()) == set(PLATFORMS)
            for entry in ch["assets"].values():
                fname = entry["filename"]
                assert entry["url"] == f"{DEFAULT_CDN_BASE_URL}/{ch_tag}/{fname}"
                assert (
                    entry["fallback_url"]
                    == f"https://github.com/{DEFAULT_GITHUB_REPO}/releases/download/{ch_tag}/{fname}"
                )
                assert len(entry["sha256"]) == 64
                assert entry["size"] > 0
        assert "icexiv-craft-helper-dev-build-linux-x86_64.tar.gz" in dev_body
        assert "[Actions Run #1234567890]" in dev_body
        assert "#11" not in dev_body

        print(f"CN CDN 1:1 base: {DEFAULT_CDN_BASE_URL}/<tag>/<filename>")
        print("Mirror workflow: icexiv/.github/.github/workflows/mirror-release.yml@main")
        print(json.dumps(merged, ensure_ascii=False, indent=2))
        print(
            "dry-run OK: verified 4 platforms (stable + dev-build), SHA-256 digests, and eorzea.json-aligned schema."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="icexiv-craft-helper release packaging and manifest tool"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run end-to-end synthetic 4-platform packaging and manifest validation",
    )
    sub = parser.add_subparsers(dest="command")

    pack = sub.add_parser("package")
    pack.add_argument("--target", type=Path, required=True)
    pack.add_argument("--platform", required=True, choices=PLATFORMS)
    pack.add_argument("--version", required=True)
    pack.add_argument("--output", type=Path, default=Path("dist"))

    man = sub.add_parser("manifest")
    man.add_argument("--directory", type=Path, required=True)
    man.add_argument("--channel", choices=CHANNELS, required=True)
    man.add_argument("--commit", required=True)
    man.add_argument("--version", required=True)
    man.add_argument("--tag", required=True)
    man.add_argument("--build", type=int, required=True)
    man.add_argument("--attempt", type=int, default=None)
    man.add_argument(
        "--published-at",
        default=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    man.add_argument("--release-notes", default="")
    man.add_argument("--release-notes-file", type=Path, default=None)
    man.add_argument("--cdn-base-url", default=DEFAULT_CDN_BASE_URL)
    man.add_argument("--output", type=Path, required=True)

    body = sub.add_parser("release-body")
    body.add_argument("--channel", choices=CHANNELS, default="dev")
    body.add_argument("--directory", type=Path, default=None)
    body.add_argument("--commit", default=None)
    body.add_argument("--build", type=int, default=None)
    body.add_argument("--attempt", type=int, default=None)
    body.add_argument("--version", default="dev-build")
    body.add_argument(
        "--published-at",
        default=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    body.add_argument("--workflow-run-url", default=None)
    body.add_argument("--changes-file", type=Path, default=None)
    body.add_argument("--changelog", type=Path, default=None)
    body.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO)
    body.add_argument("--output", type=Path, required=True)
    body.add_argument("--notes-output", type=Path, default=None)

    draft = sub.add_parser(
        "changelog-draft",
        help="Generate categorized Markdown changelog draft from client-facing git commits",
    )
    draft.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Git repository root")
    draft.add_argument("--since", default=None, help="Starting git tag or ref (exclusive)")
    draft.add_argument("--until", default="HEAD", help="Ending git ref (inclusive)")
    draft.add_argument("--max-count", type=int, default=50)
    draft.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO)
    draft.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.dry_run:
        return run_dry_run()
    if args.command == "package":
        archive = package(args.target, args.platform, args.version, args.output)
        print(f"packaged: {archive}")
        return 0
    if args.command == "manifest":
        existing = (
            json.loads(args.output.read_text(encoding="utf-8"))
            if args.output.is_file()
            else None
        )
        notes = args.release_notes
        if args.release_notes_file is not None and args.release_notes_file.is_file():
            notes = args.release_notes_file.read_text(encoding="utf-8").strip()
        manifest = build_manifest(
            args.directory,
            channel=args.channel,
            commit=args.commit,
            version=args.version,
            tag=args.tag,
            build=args.build,
            attempt=args.attempt,
            published_at=args.published_at,
            release_notes=notes,
            cdn_base_url=args.cdn_base_url,
            existing_manifest=existing,
        )
        write_manifest_atomic(args.output, manifest)
        print(f"wrote manifest: {args.output}")
        return 0
    if args.command == "release-body":
        if args.channel == "stable":
            changelog_path = args.changelog or APP_CHANGELOG_PATH
            stable_notes = load_stable_release_notes(
                args.version, changelog_path=changelog_path
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(stable_notes + "\n", encoding="utf-8")
            if args.notes_output is not None:
                args.notes_output.parent.mkdir(parents=True, exist_ok=True)
                args.notes_output.write_text(stable_notes + "\n", encoding="utf-8")
            print(f"wrote stable release body: {args.output}")
            return 0

        if args.directory is None or not args.commit:
            raise ValueError("dev release-body requires --directory and --commit")
        changes: list[str] = []
        if args.changes_file is not None and args.changes_file.is_file():
            changes = args.changes_file.read_text(encoding="utf-8").splitlines()
        unreleased = (
            load_unreleased_notes(changelog_path=args.changelog)
            if args.changelog is not None
            else None
        )
        rendered_body = render_dev_release_body(
            args.directory,
            commit=args.commit,
            build=args.build,
            attempt=args.attempt,
            published_at=args.published_at,
            version=args.version,
            changes=changes,
            unreleased_notes=unreleased,
            github_repo=args.github_repo,
            workflow_run_url=args.workflow_run_url,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered_body, encoding="utf-8")
        if args.notes_output is not None:
            args.notes_output.parent.mkdir(parents=True, exist_ok=True)
            args.notes_output.write_text(
                render_dev_manifest_notes(
                    args.commit,
                    args.build,
                    changes=changes,
                    unreleased_notes=unreleased,
                    github_repo=args.github_repo,
                )
                + "\n",
                encoding="utf-8",
            )
        print(f"wrote release body: {args.output}")
        return 0
    if args.command == "changelog-draft":
        commits = collect_git_commits(
            args.repo_root,
            since=args.since,
            until=args.until,
            max_count=args.max_count,
        )
        rendered = format_changelog_draft(commits, github_repo=args.github_repo)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
            print(f"wrote changelog draft: {args.output}")
        else:
            sys.stdout.write(rendered)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
