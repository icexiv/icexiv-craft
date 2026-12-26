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
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PLATFORMS = (
    "linux-x86_64",
    "windows-x86_64",
    "macos-aarch64",
    "macos-x86_64",
)
CHANNELS = ("stable", "dev")
DEFAULT_CDN_BASE_URL = "https://cdn.icexiv.top/releases/icexiv-craft"
DEFAULT_GITHUB_REPO = "icexiv/icexiv-craft"
DEFAULT_MIN_UPDATER_VERSION = "0.1.0"
# Historical migration offset: legacy repo icexiv/icexiv-craft-helper published
# dev build 3 to https://icexiv.top/downloads/icexiv-craft-helper.json before
# migrating to icexiv/icexiv-craft where github.run_number restarted at 1.
LEGACY_BUILD_NUMBER_OFFSET = 10
DEV_VERSION_RE = re.compile(r"^dev-([0-9a-fA-F]{7,40})-([1-9][0-9]*)-([1-9][0-9]*)$")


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
    if version.startswith(("v", "dev-")):
        return version
    return f"v{version}"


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

    stem = f"{binary}-{archive_version_label(version)}-{platform}"
    if windows:
        archive_path = output / f"{stem}.zip"
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(source, source.name)
        return archive_path

    if platform.startswith("macos"):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "icexiv-craft-helper.app" / "Contents"
            (bundle / "MacOS").mkdir(parents=True, exist_ok=True)
            (bundle / "Resources").mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, bundle / "MacOS" / "icexiv-craft-helper")
            (bundle / "MacOS" / "icexiv-craft-helper").chmod(0o755)
            with (bundle / "Info.plist").open("wb") as fp:
                plistlib.dump(
                    {
                        "CFBundleExecutable": "icexiv-craft-helper",
                        "CFBundleName": "icexiv-craft-helper",
                        "CFBundleDisplayName": "icexiv-craft-helper",
                        "CFBundleIdentifier": "top.icexiv.craft-helper",
                        "CFBundlePackageType": "APPL",
                        "CFBundleShortVersionString": version.lstrip("v").split("-")[0],
                        "CFBundleVersion": (
                            os.environ.get("BUILD_NUMBER")
                            or os.environ.get("ICEXIV_CRAFT_HELPER_BUILD_NUMBER")
                            or os.environ.get("GITHUB_RUN_NUMBER", "1")
                        ),
                        "NSHighResolutionCapable": True,
                    },
                    fp,
                )
            archive_path = output / f"{stem}.app.tar.gz"
            with tarfile.open(archive_path, "w:gz") as tf:
                tf.add(bundle.parent, arcname="icexiv-craft-helper.app")
            return archive_path

    archive_path = output / f"{stem}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(source, arcname=source.name)
    return archive_path


def release_files(directory: Path) -> list[Path]:
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and p.name.startswith("icexiv-craft-helper-")
        and p.name.endswith((".zip", ".tar.gz", ".app.tar.gz"))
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
    if channel == "dev":
        match = DEV_VERSION_RE.fullmatch(version)
        if not match:
            raise ValueError(
                f"dev version must match dev-<sha>-<build>-<attempt>: {version!r}"
            )
        commit_prefix, version_build, _attempt = match.groups()
        if not commit.lower().startswith(commit_prefix.lower()):
            raise ValueError(
                f"dev version commit prefix {commit_prefix!r} does not match commit {commit!r}"
            )
        if int(version_build) != build:
            raise ValueError(
                f"dev version build {version_build} does not match --build {build}"
            )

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
        dist_dir = tmp / "dist"
        version = "0.1.0"
        tag = f"v{version}"
        commit = "0123456789abcdef0123456789abcdef01234567"
        for plat in PLATFORMS:
            target = tmp / f"target-{plat}"
            target.mkdir(parents=True, exist_ok=True)
            bin_name = (
                "icexiv-craft-helper.exe" if plat.startswith("windows") else "icexiv-craft-helper"
            )
            (target / bin_name).write_bytes(
                f"icexiv-craft-helper dry-run binary ({plat})".encode()
            )
            package(target, plat, version, dist_dir, strip_binary=False)

        manifest = build_manifest(
            dist_dir,
            channel="stable",
            commit=commit,
            version=version,
            tag=tag,
            build=1,
            published_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            release_notes="Dry-run verification build for icexiv-craft-helper v0.1.0.",
        )

        assert manifest["schema"] == 1
        assert manifest["source"] == "cdn"
        assert set(manifest["channels"].keys()) == {"stable", "dev"}
        stable = manifest["channels"]["stable"]
        assert stable is not None
        assert set(stable["assets"].keys()) == set(PLATFORMS)
        for entry in stable["assets"].values():
            fname = entry["filename"]
            assert entry["url"] == f"{DEFAULT_CDN_BASE_URL}/{tag}/{fname}"
            assert (
                entry["fallback_url"]
                == f"https://github.com/{DEFAULT_GITHUB_REPO}/releases/download/{tag}/{fname}"
            )
            assert len(entry["sha256"]) == 64
            assert entry["size"] > 0

        print(f"CN CDN 1:1 base: {DEFAULT_CDN_BASE_URL}/<tag>/<filename>")
        print("Mirror workflow: icexiv/.github/.github/workflows/mirror-release.yml@main")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(
            "dry-run OK: verified 4 platforms, SHA-256 digests, and eorzea.json-aligned schema."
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
    man.add_argument(
        "--published-at",
        default=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    man.add_argument("--release-notes", default="")
    man.add_argument("--cdn-base-url", default=DEFAULT_CDN_BASE_URL)
    man.add_argument("--output", type=Path, required=True)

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
        manifest = build_manifest(
            args.directory,
            channel=args.channel,
            commit=args.commit,
            version=args.version,
            tag=args.tag,
            build=args.build,
            published_at=args.published_at,
            release_notes=args.release_notes,
            cdn_base_url=args.cdn_base_url,
            existing_manifest=existing,
        )
        write_manifest_atomic(args.output, manifest)
        print(f"wrote manifest: {args.output}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
