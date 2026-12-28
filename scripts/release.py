#!/usr/bin/env python3
"""Package icexiv-craft-helper release binaries and generate eorzea.json-aligned manifest JSON."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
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
# Historical migration offset:
# 1. Legacy repo icexiv/icexiv-craft-helper published up to dev build 3 before migrating.
# 2. Original release-client.yml in icexiv/icexiv-craft reached github.run_number 33
#    (effective build 43 with +10 offset) before splitting out build-client.yml.
# Because GitHub Actions github.run_number restarts at 1 for a new workflow file,
# a +100 offset guarantees build-client.yml run #1 emits build 101 (> 43) and stays
# strictly monotonically increasing for mirror_release.py and the client updater.
LEGACY_BUILD_NUMBER_OFFSET = 100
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


def workspace_package_version(repo_root: Path = REPO_ROOT) -> str:
    cargo_toml = repo_root / "Cargo.toml"
    if cargo_toml.is_file():
        data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
        ws_ver = data.get("workspace", {}).get("package", {}).get("version")
        if isinstance(ws_ver, str) and ws_ver.strip():
            return ws_ver.strip().split("-")[0]
    return "0.1.0"


def _workspace_package_version() -> str:
    return workspace_package_version()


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
    binary_version: str | None = None,
    binary_channel: str | None = None,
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
    if binary_version is not None:
        cleaned_bv = binary_version.strip().lstrip("v")
        if not cleaned_bv or not re.fullmatch(r"[A-Za-z0-9._+-]+", cleaned_bv):
            raise ValueError(f"invalid binary_version: {binary_version!r}")
        channel_entry["binary_version"] = cleaned_bv
    if binary_channel is not None:
        if binary_channel not in CHANNELS:
            raise ValueError(f"invalid binary_channel: {binary_channel!r}")
        channel_entry["binary_channel"] = binary_channel
    manifest["channels"][channel] = channel_entry
    return manifest


def _normalize_tar_member_name(name: str) -> str:
    cleaned = name.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/")


def _validate_safe_archive_path(name: str) -> str:
    cleaned = name.replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ":" in cleaned:
        raise ValueError(f"unsafe archive member path: {name!r}")
    parts = [p for p in cleaned.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"unsafe archive member path: {name!r}")
    return "/".join(parts)


def evaluate_promote_candidate(
    manifest: dict,
    *,
    expected_commit: str,
    target_version: str,
    required_platforms: tuple[str, ...] = PLATFORMS,
) -> tuple[bool, str]:
    """Check whether a dev-build manifest can be promoted losslessly to a formal stable release."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", expected_commit):
        return (False, f"invalid expected commit SHA: {expected_commit!r}")
    normalized_target = target_version.strip().lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[.-][0-9A-Za-z.-]+)?", normalized_target):
        return (False, f"invalid target version: {target_version!r}")

    if not isinstance(manifest, dict) or manifest.get("schema") != 1:
        return (False, "dev-build manifest missing schema == 1")
    channels = manifest.get("channels")
    if not isinstance(channels, dict):
        return (False, "dev-build manifest missing channels object")
    dev = channels.get("dev")
    if not isinstance(dev, dict):
        return (False, "dev-build manifest has no dev channel entry")

    dev_commit = str(dev.get("commit") or "").strip()
    if dev_commit.lower() != expected_commit.lower():
        return (
            False,
            f"commit mismatch: dev-build has {dev_commit or '<missing>'}, expected {expected_commit}",
        )

    dev_version = str(dev.get("version") or "").strip()
    if dev_version not in DEV_FIXED_VERSIONS:
        return (False, f"unexpected dev-build version label: {dev_version!r}")

    binary_version = dev.get("binary_version")
    if not isinstance(binary_version, str) or binary_version.strip().lstrip("v") != normalized_target:
        return (
            False,
            f"binary_version mismatch: dev-build has {binary_version!r}, expected {normalized_target!r}",
        )

    binary_channel = dev.get("binary_channel")
    if binary_channel != "stable":
        return (
            False,
            f"binary_channel mismatch: dev-build has {binary_channel!r}, expected 'stable'",
        )

    assets = dev.get("assets")
    if not isinstance(assets, dict):
        return (False, "dev-build manifest missing assets mapping")

    missing = [plat for plat in required_platforms if plat not in assets]
    if missing:
        return (False, f"dev-build missing required platform archive(s): {', '.join(missing)}")

    for plat in required_platforms:
        entry = assets.get(plat)
        if not isinstance(entry, dict):
            return (False, f"dev-build asset entry for {plat} is invalid")
        expected_name = expected_archive_filename(plat, dev_version)
        if entry.get("filename") != expected_name:
            return (
                False,
                f"dev-build asset filename mismatch for {plat}: got {entry.get('filename')!r}, expected {expected_name!r}",
            )
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            return (False, f"dev-build asset for {plat} has invalid sha256: {digest!r}")
        size = entry.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            return (False, f"dev-build asset for {plat} has invalid size: {size!r}")

    return (
        True,
        f"eligible: dev-build commit {expected_commit[:7]} matches all {len(required_platforms)} platforms with channel-neutral binary v{normalized_target}",
    )


def _verify_windows_archive(archive_path: Path) -> None:
    with zipfile.ZipFile(archive_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"corrupt zip entry {bad!r} in {archive_path.name}")
        names = {info.filename: info for info in zf.infolist()}
        exe_info = names.get("icexiv-craft-helper.exe")
        if exe_info is None or exe_info.file_size <= 0:
            raise ValueError(f"missing or empty icexiv-craft-helper.exe in {archive_path.name}")


def _verify_linux_archive(archive_path: Path) -> None:
    found_bin = False
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            norm = _validate_safe_archive_path(member.name)
            if member.isfile():
                extracted = tf.extractfile(member)
                if extracted is None:
                    raise ValueError(f"cannot read member {member.name!r} from {archive_path.name}")
                # Stream-read to verify gzip/tar integrity without loading huge binaries into RAM.
                while extracted.read(65536):
                    pass
                if norm == "icexiv-craft-helper":
                    if member.size <= 0:
                        raise ValueError(f"empty icexiv-craft-helper binary in {archive_path.name}")
                    if (member.mode & 0o111) == 0:
                        raise ValueError(
                            f"Linux binary in {archive_path.name} is missing execute permission (mode={oct(member.mode)})"
                        )
                    found_bin = True
    if not found_bin:
        raise ValueError(f"missing icexiv-craft-helper binary in {archive_path.name}")


def _repackage_macos_app_tarball(
    src_archive: Path,
    dst_archive: Path,
    *,
    short_version: str,
    bundle_version: str,
) -> None:
    """Repackage a macOS .app.tar.gz updating Info.plist versions while preserving POSIX modes, symlinks, and exact binary bytes."""
    plist_target = "icexiv-craft-helper.app/Contents/Info.plist"
    binary_target = "icexiv-craft-helper.app/Contents/MacOS/icexiv-craft-helper"
    icon_target = "icexiv-craft-helper.app/Contents/Resources/icexiv-craft-helper.icns"

    dst_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_archive.with_name(dst_archive.name + ".tmp")

    plist_updated = False
    src_binary_sha: str | None = None
    src_binary_mode: int | None = None
    found_icon = False

    try:
        with tarfile.open(src_archive, "r:gz") as src_tf, tarfile.open(tmp_dst, "w:gz") as dst_tf:
            for member in src_tf.getmembers():
                norm = _validate_safe_archive_path(member.name)
                new_info = copy.copy(member)
                new_info.pax_headers = dict(member.pax_headers) if member.pax_headers else {}

                if norm == plist_target and member.isfile():
                    raw_fp = src_tf.extractfile(member)
                    if raw_fp is None:
                        raise ValueError(f"unable to read {plist_target} from {src_archive.name}")
                    plist_data = plistlib.loads(raw_fp.read())
                    if not isinstance(plist_data, dict):
                        raise ValueError(f"invalid Info.plist root object in {src_archive.name}")
                    plist_data["CFBundleShortVersionString"] = short_version
                    plist_data["CFBundleVersion"] = bundle_version
                    updated_bytes = plistlib.dumps(plist_data)
                    new_info.size = len(updated_bytes)
                    new_info.pax_headers.pop("size", None)
                    dst_tf.addfile(new_info, io.BytesIO(updated_bytes))
                    plist_updated = True
                elif member.isfile():
                    raw_fp = src_tf.extractfile(member)
                    if raw_fp is None:
                        raise ValueError(f"unable to read {member.name!r} from {src_archive.name}")
                    if norm == binary_target:
                        payload = raw_fp.read()
                        if not payload:
                            raise ValueError(f"empty macOS binary in {src_archive.name}")
                        src_binary_sha = hashlib.sha256(payload).hexdigest()
                        src_binary_mode = member.mode & 0o777
                        if (src_binary_mode & 0o111) == 0:
                            raise ValueError(
                                f"macOS binary in {src_archive.name} is missing execute permission (mode={oct(member.mode)})"
                            )
                        dst_tf.addfile(new_info, io.BytesIO(payload))
                    else:
                        if norm == icon_target:
                            found_icon = True
                        dst_tf.addfile(new_info, raw_fp)
                else:
                    # Directories, symlinks, hardlinks: preserve TarInfo verbatim (mode, linkname, type).
                    dst_tf.addfile(new_info)

        if not plist_updated:
            raise ValueError(f"missing {plist_target} in {src_archive.name}")
        if src_binary_sha is None or src_binary_mode is None:
            raise ValueError(f"missing {binary_target} in {src_archive.name}")
        if not found_icon:
            raise ValueError(f"missing {icon_target} in {src_archive.name}")

        # Post-write verification: re-read repackaged archive to confirm exact binary bytes, mode, and Info.plist.
        with tarfile.open(tmp_dst, "r:gz") as verify_tf:
            by_name = {_normalize_tar_member_name(m.name): m for m in verify_tf.getmembers()}
            plist_member = by_name.get(plist_target)
            bin_member = by_name.get(binary_target)
            if plist_member is None or bin_member is None:
                raise ValueError(f"repackaged {dst_archive.name} missing required bundle members")
            plist_fp = verify_tf.extractfile(plist_member)
            bin_fp = verify_tf.extractfile(bin_member)
            assert plist_fp is not None and bin_fp is not None
            verified_plist = plistlib.loads(plist_fp.read())
            if verified_plist.get("CFBundleShortVersionString") != short_version:
                raise ValueError("repackaged Info.plist CFBundleShortVersionString mismatch")
            if verified_plist.get("CFBundleVersion") != bundle_version:
                raise ValueError("repackaged Info.plist CFBundleVersion mismatch")
            dst_binary_sha = hashlib.sha256(bin_fp.read()).hexdigest()
            if dst_binary_sha != src_binary_sha:
                raise ValueError("repackaged macOS binary bytes diverged from source")
            if (bin_member.mode & 0o777) != src_binary_mode:
                raise ValueError(
                    f"repackaged macOS binary mode changed: expected {oct(src_binary_mode)}, got {oct(bin_member.mode & 0o777)}"
                )

        tmp_dst.replace(dst_archive)
    except Exception:
        if tmp_dst.exists():
            tmp_dst.unlink()
        raise


def promote_assets(
    source_dir: Path,
    *,
    dev_manifest: dict,
    commit: str,
    version: str,
    tag: str,
    build: int,
    published_at: str,
    output_dir: Path,
    attempt: int | None = None,
    changelog_path: Path = APP_CHANGELOG_PATH,
    github_repo: str = DEFAULT_GITHUB_REPO,
    cdn_base_url: str = DEFAULT_CDN_BASE_URL,
    manifest_output: Path | None = None,
    body_output: Path | None = None,
    notes_output: Path | None = None,
) -> dict:
    """Verify same-commit dev-build archives and promote them losslessly to a formal stable release."""
    normalized_version = version.strip().lstrip("v")
    eligible, reason = evaluate_promote_candidate(
        dev_manifest,
        expected_commit=commit,
        target_version=normalized_version,
    )
    if not eligible:
        raise ValueError(f"cannot promote dev-build: {reason}")

    stable_notes = load_stable_release_notes(
        normalized_version, changelog_path=changelog_path
    )
    dev_assets = dev_manifest["channels"]["dev"]["assets"]

    output_dir.mkdir(parents=True, exist_ok=True)
    short_version = _macos_short_version(normalized_version)
    bundle_version = str(build)

    for plat in PLATFORMS:
        asset = dev_assets[plat]
        src_path = source_dir / asset["filename"]
        if not src_path.is_file():
            raise ValueError(f"missing downloaded dev-build archive for {plat}: {src_path}")

        actual_size = src_path.stat().st_size
        expected_size = int(asset["size"])
        if actual_size != expected_size:
            raise ValueError(
                f"size mismatch for {src_path.name}: expected {expected_size}, got {actual_size}"
            )
        actual_sha = sha256_file(src_path)
        expected_sha = str(asset["sha256"]).lower()
        if actual_sha.lower() != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {src_path.name}: expected {expected_sha}, got {actual_sha}"
            )

        dst_path = output_dir / expected_archive_filename(plat, normalized_version)
        if plat.startswith("windows"):
            _verify_windows_archive(src_path)
            shutil.copyfile(src_path, dst_path)
            if sha256_file(dst_path).lower() != expected_sha:
                raise ValueError(f"copied Windows archive SHA-256 mismatch: {dst_path.name}")
        elif plat.startswith("macos"):
            _repackage_macos_app_tarball(
                src_path,
                dst_path,
                short_version=short_version,
                bundle_version=bundle_version,
            )
        else:
            _verify_linux_archive(src_path)
            shutil.copyfile(src_path, dst_path)
            if sha256_file(dst_path).lower() != expected_sha:
                raise ValueError(f"copied Linux archive SHA-256 mismatch: {dst_path.name}")

    manifest = build_manifest(
        output_dir,
        channel="stable",
        commit=commit,
        version=normalized_version,
        tag=tag,
        build=build,
        attempt=attempt,
        published_at=published_at,
        release_notes=stable_notes,
        github_repo=github_repo,
        cdn_base_url=cdn_base_url,
        binary_version=normalized_version,
        binary_channel="stable",
    )

    write_manifest_atomic(output_dir / "icexiv-craft-helper.json", manifest)
    if manifest_output is not None:
        write_manifest_atomic(manifest_output, manifest)
    if body_output is not None:
        body_output.parent.mkdir(parents=True, exist_ok=True)
        body_output.write_text(stable_notes + "\n", encoding="utf-8")
    if notes_output is not None:
        notes_output.parent.mkdir(parents=True, exist_ok=True)
        notes_output.write_text(stable_notes + "\n", encoding="utf-8")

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
    man.add_argument("--binary-version", default=None)
    man.add_argument("--binary-channel", choices=CHANNELS, default=None)
    man.add_argument("--output", type=Path, required=True)

    sub.add_parser(
        "workspace-version",
        help="Print Cargo workspace package version (SemVer) from Cargo.toml",
    )

    check_promote = sub.add_parser(
        "check-promote",
        help="Check whether a dev-build manifest is eligible for zero-rebuild promotion",
    )
    check_promote.add_argument("--manifest", type=Path, required=True)
    check_promote.add_argument("--commit", required=True)
    check_promote.add_argument("--version", required=True)

    promote = sub.add_parser(
        "promote-assets",
        help="Verify dev-build archives and repackage them into a formal stable release",
    )
    promote.add_argument("--source-dir", type=Path, required=True)
    promote.add_argument("--dev-manifest", type=Path, required=True)
    promote.add_argument("--commit", required=True)
    promote.add_argument("--version", required=True)
    promote.add_argument("--tag", required=True)
    promote.add_argument("--build", type=int, required=True)
    promote.add_argument("--attempt", type=int, default=None)
    promote.add_argument(
        "--published-at",
        default=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    promote.add_argument("--changelog", type=Path, default=APP_CHANGELOG_PATH)
    promote.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO)
    promote.add_argument("--cdn-base-url", default=DEFAULT_CDN_BASE_URL)
    promote.add_argument("--output-dir", type=Path, required=True)
    promote.add_argument("--manifest-output", type=Path, default=None)
    promote.add_argument("--body-output", type=Path, default=None)
    promote.add_argument("--notes-output", type=Path, default=None)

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
    if args.command == "workspace-version":
        print(workspace_package_version())
        return 0
    if args.command == "check-promote":
        if not args.manifest.is_file():
            print(f"not eligible: missing manifest {args.manifest}", file=sys.stderr)
            return 2
        try:
            dev_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"not eligible: invalid JSON in {args.manifest}: {exc}", file=sys.stderr)
            return 2
        eligible, reason = evaluate_promote_candidate(
            dev_manifest,
            expected_commit=args.commit,
            target_version=args.version,
        )
        print(reason)
        return 0 if eligible else 2
    if args.command == "promote-assets":
        if not args.dev_manifest.is_file():
            raise ValueError(f"missing dev manifest: {args.dev_manifest}")
        dev_manifest = json.loads(args.dev_manifest.read_text(encoding="utf-8"))
        manifest = promote_assets(
            args.source_dir,
            dev_manifest=dev_manifest,
            commit=args.commit,
            version=args.version,
            tag=args.tag,
            build=args.build,
            attempt=args.attempt,
            published_at=args.published_at,
            output_dir=args.output_dir,
            changelog_path=args.changelog,
            github_repo=args.github_repo,
            cdn_base_url=args.cdn_base_url,
            manifest_output=args.manifest_output,
            body_output=args.body_output,
            notes_output=args.notes_output,
        )
        print(
            f"promoted {len(manifest['channels']['stable']['assets'])} platform archives for {args.tag} to {args.output_dir}"
        )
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
            binary_version=args.binary_version,
            binary_channel=args.binary_channel,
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
