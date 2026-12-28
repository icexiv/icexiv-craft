import json
import os
import plistlib
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import release  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


class ReleaseScriptTests(unittest.TestCase):
    def test_dry_run_validates_all_platforms(self) -> None:
        self.assertEqual(release.run_dry_run(), 0)

    def test_eorzea_aligned_schema_and_1to1_cdn_urls(self) -> None:
        self.assertEqual(
            release.DEFAULT_CDN_BASE_URL,
            "https://cdn.icexiv.top/releases/icexiv-craft",
        )
        self.assertEqual(release.DEFAULT_GITHUB_REPO, "icexiv/icexiv-craft")
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            dist = tmp / "dist"
            for plat in ("linux-x86_64", "windows-x86_64"):
                t = tmp / plat
                t.mkdir()
                name = (
                    "icexiv-craft-helper.exe"
                    if plat.startswith("windows")
                    else "icexiv-craft-helper"
                )
                (t / name).write_bytes(b"cdn-mirror-test")
                release.package(t, plat, "0.2.0", dist, strip_binary=False)

            manifest = release.build_manifest(
                dist,
                channel="stable",
                commit="c" * 40,
                version="0.2.0",
                tag="v0.2.0",
                build=2,
                attempt=1,
                published_at="2026-12-25T12:00:00Z",
                release_notes="cdn mirror test",
            )
            self.assertEqual(manifest["schema"], 1)
            self.assertEqual(manifest["source"], "cdn")
            self.assertEqual(set(manifest["channels"].keys()), {"stable", "dev"})
            self.assertIsNone(manifest["channels"]["dev"])
            stable = manifest["channels"]["stable"]
            self.assertEqual(stable["published_at"], "2026-12-25T12:00:00Z")
            self.assertEqual(stable["attempt"], 1)
            for plat, entry in stable["assets"].items():
                fname = entry["filename"]
                self.assertIn("-v0.2.0-", fname)
                self.assertEqual(
                    entry["url"],
                    f"https://cdn.icexiv.top/releases/icexiv-craft/v0.2.0/{fname}",
                )
                self.assertEqual(
                    entry["fallback_url"],
                    f"https://github.com/icexiv/icexiv-craft/releases/download/v0.2.0/{fname}",
                )
                self.assertGreater(entry["size"], 0)
                self.assertEqual(entry["experimental"], plat.startswith("macos"))

    def test_dev_channel_preserves_stable_and_uses_fixed_dev_build_naming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stable_dist = tmp / "stable"
            dev_dist = tmp / "dev"
            for plat in release.PLATFORMS:
                t = tmp / f"bin-{plat}"
                t.mkdir()
                name = (
                    "icexiv-craft-helper.exe"
                    if plat.startswith("windows")
                    else "icexiv-craft-helper"
                )
                (t / name).write_bytes(f"bin-{plat}".encode())
                release.package(t, plat, "0.1.0", stable_dist, strip_binary=False)
                release.package(t, plat, "dev-build", dev_dist, strip_binary=False)

            first = release.build_manifest(
                stable_dist,
                channel="stable",
                commit="a" * 40,
                version="0.1.0",
                tag="v0.1.0",
                build=10,
                attempt=1,
                published_at="2026-12-25T00:00:00Z",
                release_notes="v0.1.0",
            )
            merged = release.build_manifest(
                dev_dist,
                channel="dev",
                commit="b" * 40,
                version="dev-build",
                tag="dev-build",
                build=19,
                attempt=2,
                published_at="2026-12-27T12:00:00Z",
                release_notes="Dev 构建（bbbbbbb）",
                existing_manifest=first,
            )
            self.assertEqual(merged["channels"]["stable"]["version"], "0.1.0")
            dev = merged["channels"]["dev"]
            self.assertEqual(dev["version"], "dev-build")
            self.assertEqual(dev["tag"], "dev-build")
            self.assertEqual(dev["commit"], "b" * 40)
            self.assertEqual(dev["build"], 19)
            self.assertEqual(dev["attempt"], 2)
            expected_files = {
                "linux-x86_64": "icexiv-craft-helper-dev-build-linux-x86_64.tar.gz",
                "windows-x86_64": "icexiv-craft-helper-dev-build-windows-x86_64.zip",
                "macos-aarch64": "icexiv-craft-helper-dev-build-macos-aarch64.app.tar.gz",
                "macos-x86_64": "icexiv-craft-helper-dev-build-macos-x86_64.app.tar.gz",
            }
            self.assertEqual(set(dev["assets"].keys()), set(expected_files.keys()))
            for plat, fname in expected_files.items():
                entry = dev["assets"][plat]
                self.assertEqual(entry["filename"], fname)
                self.assertNotIn("bbbbbbb", fname)
                self.assertNotIn("-19-", fname)
                self.assertEqual(
                    entry["url"],
                    f"https://cdn.icexiv.top/releases/icexiv-craft/dev-build/{fname}",
                )
                self.assertEqual(
                    entry["fallback_url"],
                    f"https://github.com/icexiv/icexiv-craft/releases/download/dev-build/{fname}",
                )

    def test_refuses_older_build_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            dist = tmp / "dist"
            for plat in ("linux-x86_64", "windows-x86_64"):
                t = tmp / plat
                t.mkdir()
                name = (
                    "icexiv-craft-helper.exe"
                    if plat.startswith("windows")
                    else "icexiv-craft-helper"
                )
                (t / name).write_bytes(b"bin")
                release.package(t, plat, "0.1.0", dist, strip_binary=False)

            first = release.build_manifest(
                dist,
                channel="stable",
                commit="a" * 40,
                version="0.1.0",
                tag="v0.1.0",
                build=10,
                published_at="2026-12-25T00:00:00Z",
                release_notes="v0.1.0",
            )
            with self.assertRaises(ValueError):
                release.build_manifest(
                    dist,
                    channel="stable",
                    commit="b" * 40,
                    version="0.1.0",
                    tag="v0.1.0",
                    build=9,
                    published_at="2026-12-25T00:00:00Z",
                    release_notes="older",
                    existing_manifest=first,
                )

    def test_dev_manifest_rejects_hashed_version_and_hashed_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            dist = tmp / "dist"
            for plat in ("linux-x86_64", "windows-x86_64"):
                t = tmp / plat
                t.mkdir()
                name = (
                    "icexiv-craft-helper.exe"
                    if plat.startswith("windows")
                    else "icexiv-craft-helper"
                )
                (t / name).write_bytes(b"bin")
                release.package(t, plat, "dev-aaaaaaa-13-1", dist, strip_binary=False)

            with self.assertRaisesRegex(ValueError, "dev version must be fixed"):
                release.build_manifest(
                    dist,
                    channel="dev",
                    commit="a" * 40,
                    version="dev-aaaaaaa-13-1",
                    tag="dev-build",
                    build=13,
                    published_at="2026-12-26T14:00:00Z",
                )

            with self.assertRaisesRegex(ValueError, "unexpected archive filename"):
                release.build_manifest(
                    dist,
                    channel="dev",
                    commit="a" * 40,
                    version="dev-build",
                    tag="dev-build",
                    build=13,
                    published_at="2026-12-26T14:00:00Z",
                )

    def test_dev_release_title_body_and_cli_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            dist = tmp / "dist"
            for plat in release.PLATFORMS:
                t = tmp / plat
                t.mkdir()
                name = (
                    "icexiv-craft-helper.exe"
                    if plat.startswith("windows")
                    else "icexiv-craft-helper"
                )
                (t / name).write_bytes(f"payload-{plat}".encode())
                release.package(t, plat, "dev-build", dist, strip_binary=False)

            commit = "f87de5d1234567890abcdef1234567890abcdef0"
            self.assertEqual(
                release.render_dev_release_title(commit),
                "icexiv-craft-helper dev-build (f87de5d)",
            )
            self.assertEqual(
                release.render_dev_release_title(commit, 19),
                "icexiv-craft-helper dev-build (f87de5d)",
            )

            changes_file = tmp / "changes.txt"
            changes_file.write_text(
                "- `f87de5d` fix(windows): resolve maximized crop offset\n"
                "- `75eacb1` fix(windows): resolve live retest issues\n",
                encoding="utf-8",
            )
            body_out = tmp / "release-body.md"
            notes_out = tmp / "release-notes.txt"
            run_url = "https://github.com/icexiv/icexiv-craft/actions/runs/52076662602"
            rc = release.main(
                [
                    "release-body",
                    "--directory",
                    str(dist),
                    "--commit",
                    commit,
                    "--published-at",
                    "2026-12-27T12:00:00Z",
                    "--workflow-run-url",
                    run_url,
                    "--changes-file",
                    str(changes_file),
                    "--output",
                    str(body_out),
                    "--notes-output",
                    str(notes_out),
                ]
            )
            self.assertEqual(rc, 0)
            body = body_out.read_text(encoding="utf-8")
            notes = notes_out.read_text(encoding="utf-8")
            self.assertIn(commit, body)
            self.assertIn(f"**构建记录**: [Actions Run #52076662602]({run_url})", body)
            self.assertNotIn("#19", body)
            self.assertNotIn("**Build**", body)
            self.assertIn("2026-12-27T12:00:00Z", body)
            self.assertIn("icexiv-craft-helper-dev-build-linux-x86_64.tar.gz", body)
            self.assertIn("icexiv-craft-helper-dev-build-windows-x86_64.zip", body)
            self.assertIn("icexiv-craft-helper-dev-build-macos-aarch64.app.tar.gz", body)
            self.assertIn("icexiv-craft-helper-dev-build-macos-x86_64.app.tar.gz", body)
            self.assertIn("fix(windows): resolve maximized crop offset", body)
            self.assertIn("Dev 构建（f87de5d）", notes)
            self.assertNotIn("#19", notes)
            self.assertIn("fix(windows): resolve maximized crop offset", notes)

            # Generic https URL falls back to readable label; omitted URL hides the line.
            generic_url = "https://github.com/icexiv/icexiv-craft/actions"
            body_generic = release.render_dev_release_body(
                dist,
                commit=commit,
                published_at="2026-12-27T12:00:00Z",
                workflow_run_url=generic_url,
            )
            self.assertIn(
                f"**构建记录**: [查看 GitHub Actions 构建日志]({generic_url})",
                body_generic,
            )
            body_no_url = release.render_dev_release_body(
                dist,
                commit=commit,
                published_at="2026-12-27T12:00:00Z",
            )
            self.assertNotIn("**构建记录**", body_no_url)
            with self.assertRaisesRegex(ValueError, "workflow_run_url"):
                release.render_dev_release_body(
                    dist,
                    commit=commit,
                    published_at="2026-12-27T12:00:00Z",
                    workflow_run_url="http://insecure.example/runs/1",
                )

            manifest_out = tmp / "manifest.json"
            rc2 = release.main(
                [
                    "manifest",
                    "--directory",
                    str(dist),
                    "--channel",
                    "dev",
                    "--commit",
                    commit,
                    "--version",
                    "dev-build",
                    "--tag",
                    "dev-build",
                    "--build",
                    "19",
                    "--attempt",
                    "1",
                    "--published-at",
                    "2026-12-27T12:00:00Z",
                    "--release-notes-file",
                    str(notes_out),
                    "--output",
                    str(manifest_out),
                ]
            )
            self.assertEqual(rc2, 0)
            parsed = json.loads(manifest_out.read_text(encoding="utf-8"))
            self.assertEqual(parsed["channels"]["dev"]["version"], "dev-build")
            self.assertEqual(parsed["channels"]["dev"]["build"], 19)
            self.assertEqual(parsed["channels"]["dev"]["attempt"], 1)
            self.assertIn("Dev 构建（f87de5d）", parsed["channels"]["dev"]["release_notes"])
            self.assertNotIn("#19", parsed["channels"]["dev"]["release_notes"])

    def test_effective_build_number_migration_offset_is_monotonic_and_synced(self) -> None:
        self.assertEqual(release.LEGACY_BUILD_NUMBER_OFFSET, 10)
        b1 = release.effective_build_number(1)
        b2 = release.effective_build_number(2)
        b3 = release.effective_build_number(3)
        # Legacy icexiv/icexiv-craft-helper published up to dev build 3.
        self.assertGreater(b1, 3)
        self.assertEqual(b1, 11)
        self.assertEqual(b2, 12)
        self.assertEqual(b3, 13)
        for bad in (0, -1, True):
            with self.assertRaises(ValueError):
                release.effective_build_number(bad)

        workflow = (REPO_ROOT / ".github" / "workflows" / "release-client.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            f"legacy_build_offset={release.LEGACY_BUILD_NUMBER_OFFSET}",
            workflow,
        )
        self.assertIn('--build "${{ needs.plan.outputs.build }}"', workflow)
        self.assertNotIn('--build "$GITHUB_RUN_NUMBER"', workflow)
        self.assertNotIn("ICEXIV_CRAFT_HELPER_BUILD_NUMBER: ${{ github.run_number }}", workflow)

    def test_macos_bundle_uses_effective_build_number_and_numeric_short_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            (bin_dir / "icexiv-craft-helper").write_bytes(b"fake-macho")
            dist = tmp / "dist"
            with mock.patch.dict(
                os.environ,
                {"BUILD_NUMBER": "19", "GITHUB_RUN_NUMBER": "9"},
                clear=False,
            ):
                archive = release.package(
                    bin_dir,
                    "macos-x86_64",
                    "dev-build",
                    dist,
                    strip_binary=False,
                )
            self.assertEqual(
                archive.name, "icexiv-craft-helper-dev-build-macos-x86_64.app.tar.gz"
            )
            with tarfile.open(archive, "r:gz") as tf:
                plist_file = tf.extractfile("icexiv-craft-helper.app/Contents/Info.plist")
                self.assertIsNotNone(plist_file)
                plist = plistlib.load(plist_file)
                icns_file = tf.extractfile(
                    "icexiv-craft-helper.app/Contents/Resources/icexiv-craft-helper.icns"
                )
                self.assertIsNotNone(icns_file)
                icns_bytes = icns_file.read()
            self.assertEqual(plist["CFBundleVersion"], "19")
            self.assertRegex(plist["CFBundleShortVersionString"], r"^\d+\.\d+\.\d+$")
            self.assertEqual(plist["CFBundleIconFile"], "icexiv-craft-helper.icns")
            self.assertEqual(icns_bytes[:4], b"icns")
            self.assertEqual(struct.unpack(">I", icns_bytes[4:8])[0], len(icns_bytes))

    def test_linux_tarball_includes_desktop_entry_and_icon_and_ico_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            (bin_dir / "icexiv-craft-helper").write_bytes(b"fake-elf")
            dist = tmp / "dist"
            archive = release.package(
                bin_dir,
                "linux-x86_64",
                "dev-build",
                dist,
                strip_binary=False,
            )
            with tarfile.open(archive, "r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("icexiv-craft-helper", names)
                self.assertIn("icexiv-craft-helper.desktop", names)
                self.assertIn("icexiv-craft-helper.png", names)
                desktop = tf.extractfile("icexiv-craft-helper.desktop").read().decode("utf-8")
                png = tf.extractfile("icexiv-craft-helper.png").read()
            self.assertIn("Icon=icexiv-craft-helper", desktop)
            self.assertIn("StartupWMClass=icexiv-craft-helper", desktop)
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", png[16:24]), (256, 256))

        ico = (
            REPO_ROOT / "apps" / "icexiv-craft-helper" / "assets" / "icexiv-craft-helper.ico"
        ).read_bytes()
        reserved, kind, count = struct.unpack("<HHH", ico[:6])
        self.assertEqual((reserved, kind), (0, 1))
        frames = []
        for idx in range(count):
            bw, bh = struct.unpack("<BB", ico[6 + idx * 16 : 8 + idx * 16])
            frames.append((bw or 256, bh or 256))
        self.assertEqual(
            frames,
            [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
        )

    def test_release_client_workflow_dev_build_overwrite_and_macos_latest(self) -> None:
        workflow = (REPO_ROOT / ".github" / "workflows" / "release-client.yml").read_text(
            encoding="utf-8"
        )
        # Keep macos-latest; never pin macos-15 or other numeric runner labels.
        self.assertIsNone(re.search(r"macos-\d+", workflow))
        self.assertEqual(len(re.findall(r"runs-on:\s*macos-latest\b", workflow)), 1)
        self.assertEqual(len(re.findall(r"os:\s*macos-latest\b", workflow)), 0)
        self.assertIn("targets: aarch64-apple-darwin, x86_64-apple-darwin", workflow)
        self.assertIn("name: macos-aarch64", workflow)
        self.assertIn("name: macos-x86_64", workflow)

        # Fixed dev-build version (no commit hash or build number in archive filename).
        self.assertIn('version="dev-build"', workflow)
        self.assertNotIn('version="dev-${GITHUB_SHA::7}', workflow)
        self.assertIn("ICEXIV_CRAFT_HELPER_BUILD_TIMESTAMP:", workflow)

        # Clear previous dev-build assets BEFORE softprops/action-gh-release uploads new assets.
        clear_idx = workflow.index("Clear previous dev-build release assets")
        delete_idx = workflow.index("deleteReleaseAsset")
        upload_idx = workflow.index("uses: softprops/action-gh-release@v2")
        self.assertLess(clear_idx, delete_idx)
        self.assertLess(delete_idx, upload_idx)

        # Dynamic Release title (without build counter) and body_path + Actions run URL wired for dev-build updates.
        self.assertIn('release_name="icexiv-craft-helper dev-build (${GITHUB_SHA::7})"', workflow)
        self.assertNotIn("· #${build_number}", workflow)
        self.assertIn(
            '--workflow-run-url "https://github.com/${{ github.repository }}/actions/runs/${{ github.run_id }}"',
            workflow,
        )
        self.assertIn("name: ${{ needs.plan.outputs.release_name }}", workflow)
        self.assertIn("body_path:", workflow)
        self.assertIn("manifest/release-body.md", workflow)
        self.assertEqual(
            workflow.count("icexiv-craft-helper.app/Contents/Resources/icexiv-craft-helper.icns"),
            2,
        )
        # Changelog wiring for both dev and stable channels.
        self.assertIn("--changelog apps/icexiv-craft-helper/CHANGELOG.md", workflow)
        self.assertIn("--channel stable", workflow)
        self.assertIn("--channel dev", workflow)
        self.assertIn("body_path: manifest/release-body.md", workflow)
        self.assertIn("generate_release_notes: false", workflow)

    def test_app_changelog_exists_and_has_valid_release_sections(self) -> None:
        self.assertTrue(
            release.APP_CHANGELOG_PATH.is_file(),
            f"missing {release.APP_CHANGELOG_PATH}",
        )
        raw = release.APP_CHANGELOG_PATH.read_text(encoding="utf-8")
        sections = release.parse_changelog_sections(raw)
        self.assertIn("unreleased", sections)
        v010 = release.load_stable_release_notes("0.1.0")
        self.assertIn("### 新增", v010)
        self.assertIn("### 修复", v010)
        self.assertIn("### 优化", v010)
        self.assertIn("https://github.com/icexiv/icexiv-craft/commit/", v010)

    def test_changelog_section_parser_and_missing_stable_error(self) -> None:
        sample = (
            "# 更新日志\n\n"
            "## [Unreleased]\n\n"
            "### 新增\n"
            "- 新增右下角通知卡片 ([d3b78de](https://github.com/icexiv/icexiv-craft/commit/d3b78de))\n\n"
            "## [0.2.0] - 2026-12-30\n\n"
            "### 修复\n"
            "- 修复收藏品品质判定 ([940336b](https://github.com/icexiv/icexiv-craft/commit/940336b))\n\n"
            "## [0.1.0] - 2026-12-28\n\n"
            "### 新增\n"
            "<!-- empty section -->\n"
        )
        unreleased = release.extract_changelog_section(sample, "Unreleased")
        self.assertIsNotNone(unreleased)
        assert unreleased is not None
        self.assertIn("新增右下角通知卡片", unreleased)

        v020 = release.extract_stable_release_notes(sample, "v0.2.0")
        self.assertIn("### 修复", v020)
        self.assertIn("修复收藏品品质判定", v020)
        self.assertNotIn("新增右下角通知卡片", v020)
        self.assertEqual(v020, release.extract_stable_release_notes(sample, "0.2.0"))

        # Missing version must fail loudly.
        with self.assertRaisesRegex(ValueError, r"Missing or empty changelog section \[0\.3\.0\]"):
            release.extract_stable_release_notes(sample, "v0.3.0")

        # Heading-only / comment-only version section must also fail loudly.
        with self.assertRaisesRegex(ValueError, r"Missing or empty changelog section \[0\.1\.0\]"):
            release.extract_stable_release_notes(sample, "v0.1.0")

        # CLI stable release-body writes exact section to both body and manifest notes.
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cl_path = tmp / "CHANGELOG.md"
            cl_path.write_text(sample, encoding="utf-8")
            body_out = tmp / "release-body.md"
            notes_out = tmp / "release-notes.txt"
            rc = release.main(
                [
                    "release-body",
                    "--channel",
                    "stable",
                    "--version",
                    "v0.2.0",
                    "--changelog",
                    str(cl_path),
                    "--output",
                    str(body_out),
                    "--notes-output",
                    str(notes_out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(body_out.read_text(encoding="utf-8").strip(), v020)
            self.assertEqual(notes_out.read_text(encoding="utf-8").strip(), v020)

            with self.assertRaisesRegex(ValueError, r"Missing or empty changelog section \[0\.9\.0\]"):
                release.main(
                    [
                        "release-body",
                        "--channel",
                        "stable",
                        "--version",
                        "0.9.0",
                        "--changelog",
                        str(cl_path),
                        "--output",
                        str(body_out),
                    ]
                )

    def test_dev_build_combines_unreleased_and_incremental_commits_with_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            dist = tmp / "dist"
            for plat in ("linux-x86_64", "windows-x86_64"):
                t = tmp / plat
                t.mkdir()
                name = (
                    "icexiv-craft-helper.exe"
                    if plat.startswith("windows")
                    else "icexiv-craft-helper"
                )
                (t / name).write_bytes(b"dev-bin")
                release.package(t, plat, "dev-build", dist, strip_binary=False)

            cl_path = tmp / "CHANGELOG.md"
            cl_path.write_text(
                "# 更新日志\n\n"
                "## [Unreleased]\n\n"
                "### 新增\n"
                "- 右下角更新提示卡片 ([d3b78de](https://github.com/icexiv/icexiv-craft/commit/d3b78de))\n",
                encoding="utf-8",
            )
            changes_path = tmp / "changes.txt"
            changes_path.write_text(
                "- `940336b2168469100e4922330825716ed5b3c5c3` fix(recipe,ui): separate required_quality (#42)\n",
                encoding="utf-8",
            )
            body_out = tmp / "release-body.md"
            notes_out = tmp / "release-notes.txt"
            commit = "66f6e1f0117ea3c3ea482eb083e1b80c24a4a7b0"

            rc = release.main(
                [
                    "release-body",
                    "--channel",
                    "dev",
                    "--directory",
                    str(dist),
                    "--commit",
                    commit,
                    "--published-at",
                    "2026-12-28T05:00:00Z",
                    "--changes-file",
                    str(changes_path),
                    "--changelog",
                    str(cl_path),
                    "--output",
                    str(body_out),
                    "--notes-output",
                    str(notes_out),
                ]
            )
            self.assertEqual(rc, 0)
            body = body_out.read_text(encoding="utf-8")
            notes = notes_out.read_text(encoding="utf-8")

            self.assertIn("### 待发布变更（Unreleased）", body)
            self.assertIn("右下角更新提示卡片", body)
            self.assertIn(
                "[940336b](https://github.com/icexiv/icexiv-craft/commit/940336b2168469100e4922330825716ed5b3c5c3)",
                body,
            )
            self.assertIn("[#42](https://github.com/icexiv/icexiv-craft/issues/42)", body)

            self.assertTrue(notes.startswith("Dev 构建（66f6e1f）"))
            self.assertIn("右下角更新提示卡片", notes)
            self.assertIn("### 近期提交", notes)
            self.assertIn(
                "[940336b](https://github.com/icexiv/icexiv-craft/commit/940336b2168469100e4922330825716ed5b3c5c3)",
                notes,
            )
            self.assertIn("[#42](https://github.com/icexiv/icexiv-craft/issues/42)", notes)

    def test_changelog_draft_path_filtering_categorization_and_links(self) -> None:
        self.assertTrue(release.is_client_facing_path("apps/icexiv-craft-helper/src/main.rs"))
        self.assertTrue(release.is_client_facing_path("crates/overlay/src/lib.rs"))
        self.assertTrue(release.is_client_facing_path("crates/updater/src/lib.rs"))
        self.assertTrue(release.is_client_facing_path("crates/local-api/src/lib.rs"))
        self.assertFalse(release.is_client_facing_path("apps/icexiv-craft-rl/src/main.rs"))
        self.assertFalse(release.is_client_facing_path("crates/craft-rl/src/model.rs"))
        self.assertFalse(release.is_client_facing_path("scripts/train_rl.py"))

        commits = [
            {
                "sha": "66ed087000000000000000000000000000000000",
                "subject": "feat(training): add R2 zero-cost regularizer",
                "files": ["crates/craft-rl/src/train.rs", "scripts/train.py"],
            },
            {
                "sha": "d3b78de11b054bfee56a8a213de77fab30bc6ae2",
                "subject": "feat(helper): add bottom status bar (#18)",
                "files": ["apps/icexiv-craft-helper/src/ui/mod.rs"],
            },
            {
                "sha": "940336b2168469100e4922330825716ed5b3c5c3",
                "subject": "fix(recipe,ui): separate required_quality recipes from collectables #21",
                "files": ["crates/craft-session/src/recipe_lookup.rs"],
            },
            {
                "sha": "6fde142f35c432571aa4b05969c8b7a2ba42514b",
                "subject": "refactor(overlay): unify key readings layer",
                "files": ["crates/overlay/src/lib.rs"],
            },
        ]
        draft = release.format_changelog_draft(commits)
        self.assertNotIn("regularizer", draft)
        self.assertIn("### 新增", draft)
        self.assertIn("### 修复", draft)
        self.assertIn("### 优化", draft)
        self.assertIn(
            "[d3b78de](https://github.com/icexiv/icexiv-craft/commit/d3b78de11b054bfee56a8a213de77fab30bc6ae2)",
            draft,
        )
        self.assertIn("[#18](https://github.com/icexiv/icexiv-craft/issues/18)", draft)
        self.assertIn("[#21](https://github.com/icexiv/icexiv-craft/issues/21)", draft)

        # Self-contained temp git repo CLI smoke test (safe on shallow CI clones).
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo = tmp / "repo"
            repo.mkdir()

            def git(*args: str) -> str:
                proc = subprocess.run(
                    ["git", *args],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return proc.stdout.strip()

            git("init")
            git("config", "user.name", "Release Test")
            git("config", "user.email", "release-test@example.com")
            git("config", "commit.gpgsign", "false")

            (repo / "README.md").write_text("base\n", encoding="utf-8")
            git("add", "README.md")
            git("commit", "-m", "chore: initial base commit")
            base_sha = git("rev-parse", "HEAD")

            # Training-only commit should be excluded from client changelog draft.
            train_file = repo / "crates/craft-rl/src/train.rs"
            train_file.parent.mkdir(parents=True, exist_ok=True)
            train_file.write_text("// training change\n", encoding="utf-8")
            git("add", "crates/craft-rl/src/train.rs")
            git("commit", "-m", "feat(training): add synthetic regularizer")

            # Client-facing feat commit should be categorized under 新增 with commit & issue links.
            ui_file = repo / "apps/icexiv-craft-helper/src/ui/live.rs"
            ui_file.parent.mkdir(parents=True, exist_ok=True)
            ui_file.write_text("// ui change\n", encoding="utf-8")
            git("add", "apps/icexiv-craft-helper/src/ui/live.rs")
            git("commit", "-m", "feat(helper): upgrade strategy slider (#42)")
            ui_sha = git("rev-parse", "HEAD")

            # Client-facing fix commit should be categorized under 修复.
            sess_file = repo / "crates/craft-session/src/recipe_lookup.rs"
            sess_file.parent.mkdir(parents=True, exist_ok=True)
            sess_file.write_text("// session fix\n", encoding="utf-8")
            git("add", "crates/craft-session/src/recipe_lookup.rs")
            git("commit", "-m", "fix(session): handle collectable goal")
            sess_sha = git("rev-parse", "HEAD")

            out = tmp / "draft.md"
            rc = release.main(
                [
                    "changelog-draft",
                    "--repo-root",
                    str(repo),
                    "--since",
                    base_sha,
                    "--output",
                    str(out),
                ]
            )
            self.assertEqual(rc, 0)
            rendered = out.read_text(encoding="utf-8")
            self.assertTrue(rendered.startswith("## [Unreleased]"))
            self.assertNotIn("synthetic regularizer", rendered)
            self.assertIn("### 新增", rendered)
            self.assertIn("### 修复", rendered)
            self.assertIn(
                f"[{ui_sha[:7]}](https://github.com/icexiv/icexiv-craft/commit/{ui_sha})",
                rendered,
            )
            self.assertIn(
                f"[{sess_sha[:7]}](https://github.com/icexiv/icexiv-craft/commit/{sess_sha})",
                rendered,
            )
            self.assertIn(
                "[#42](https://github.com/icexiv/icexiv-craft/issues/42)",
                rendered,
            )

            # Absent --since ref (e.g. shallow clone) must gracefully fall back to HEAD instead of failing.
            out_fallback = tmp / "draft-fallback.md"
            rc_fallback = release.main(
                [
                    "changelog-draft",
                    "--repo-root",
                    str(repo),
                    "--since",
                    "deadbeefdeadbeef",
                    "--output",
                    str(out_fallback),
                ]
            )
            self.assertEqual(rc_fallback, 0)
            fallback_rendered = out_fallback.read_text(encoding="utf-8")
            self.assertIn(ui_sha[:7], fallback_rendered)
            self.assertNotIn("synthetic regularizer", fallback_rendered)


if __name__ == "__main__":
    unittest.main()
