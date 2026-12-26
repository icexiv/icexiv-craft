import os
import plistlib
import re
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
                published_at="2026-12-25T12:00:00Z",
                release_notes="cdn mirror test",
            )
            self.assertEqual(manifest["schema"], 1)
            self.assertEqual(manifest["source"], "cdn")
            self.assertEqual(set(manifest["channels"].keys()), {"stable", "dev"})
            self.assertIsNone(manifest["channels"]["dev"])
            stable = manifest["channels"]["stable"]
            self.assertEqual(stable["published_at"], "2026-12-25T12:00:00Z")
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

    def test_dev_channel_preserves_stable_and_uses_dev_naming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            stable_dist = tmp / "stable"
            dev_dist = tmp / "dev"
            for plat in ("linux-x86_64", "windows-x86_64"):
                t = tmp / f"bin-{plat}"
                t.mkdir()
                name = (
                    "icexiv-craft-helper.exe"
                    if plat.startswith("windows")
                    else "icexiv-craft-helper"
                )
                (t / name).write_bytes(b"bin")
                release.package(t, plat, "0.1.0", stable_dist, strip_binary=False)
                release.package(t, plat, "dev-aaaaaaa-12-1", dev_dist, strip_binary=False)

            first = release.build_manifest(
                stable_dist,
                channel="stable",
                commit="a" * 40,
                version="0.1.0",
                tag="v0.1.0",
                build=10,
                published_at="2026-12-25T00:00:00Z",
                release_notes="v0.1.0",
            )
            merged = release.build_manifest(
                dev_dist,
                channel="dev",
                commit="a" * 40,
                version="dev-aaaaaaa-12-1",
                tag="dev-build",
                build=12,
                published_at="2026-12-25T01:00:00Z",
                release_notes="dev build",
                existing_manifest=first,
            )
            self.assertEqual(merged["channels"]["stable"]["version"], "0.1.0")
            self.assertEqual(merged["channels"]["dev"]["version"], "dev-aaaaaaa-12-1")
            linux_dev = merged["channels"]["dev"]["assets"]["linux-x86_64"]
            self.assertEqual(
                linux_dev["filename"],
                "icexiv-craft-helper-dev-aaaaaaa-12-1-linux-x86_64.tar.gz",
            )
            self.assertEqual(
                linux_dev["url"],
                "https://cdn.icexiv.top/releases/icexiv-craft/dev-build/icexiv-craft-helper-dev-aaaaaaa-12-1-linux-x86_64.tar.gz",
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
        self.assertIn("--build \"${{ needs.plan.outputs.build }}\"", workflow)
        self.assertNotIn("--build \"$GITHUB_RUN_NUMBER\"", workflow)
        self.assertNotIn("ICEXIV_CRAFT_HELPER_BUILD_NUMBER: ${{ github.run_number }}", workflow)

    def test_dev_manifest_enforces_version_and_build_consistency(self) -> None:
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

            with self.assertRaisesRegex(ValueError, "does not match --build"):
                release.build_manifest(
                    dist,
                    channel="dev",
                    commit="a" * 40,
                    version="dev-aaaaaaa-3-1",
                    tag="dev-build",
                    build=13,
                    published_at="2026-12-26T14:00:00Z",
                )

            with self.assertRaisesRegex(ValueError, "commit prefix"):
                release.build_manifest(
                    dist,
                    channel="dev",
                    commit="a" * 40,
                    version="dev-bbbbbbb-13-1",
                    tag="dev-build",
                    build=13,
                    published_at="2026-12-26T14:00:00Z",
                )

    def test_macos_bundle_uses_effective_build_number_for_cfbundle_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            (bin_dir / "icexiv-craft-helper").write_bytes(b"fake-macho")
            dist = tmp / "dist"
            with mock.patch.dict(
                os.environ,
                {"BUILD_NUMBER": "13", "GITHUB_RUN_NUMBER": "3"},
                clear=False,
            ):
                archive = release.package(
                    bin_dir,
                    "macos-x86_64",
                    "dev-aaaaaaa-13-1",
                    dist,
                    strip_binary=False,
                )
            with tarfile.open(archive, "r:gz") as tf:
                plist_file = tf.extractfile("icexiv-craft-helper.app/Contents/Info.plist")
                self.assertIsNotNone(plist_file)
                plist = plistlib.load(plist_file)
            self.assertEqual(plist["CFBundleVersion"], "13")

    def test_release_client_merges_macos_targets_into_single_macos_latest_job(self) -> None:
        workflow = (REPO_ROOT / ".github" / "workflows" / "release-client.yml").read_text(
            encoding="utf-8"
        )
        self.assertIsNone(re.search(r"macos-\d+", workflow))
        self.assertEqual(len(re.findall(r"runs-on:\s*macos-latest\b", workflow)), 1)
        self.assertEqual(len(re.findall(r"os:\s*macos-latest\b", workflow)), 0)
        self.assertIn("targets: aarch64-apple-darwin, x86_64-apple-darwin", workflow)
        self.assertIn("name: macos-aarch64", workflow)
        self.assertIn("name: macos-x86_64", workflow)


if __name__ == "__main__":
    unittest.main()
