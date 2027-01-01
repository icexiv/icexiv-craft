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
        self.assertEqual(release.LEGACY_BUILD_NUMBER_OFFSET, 100)
        b1 = release.effective_build_number(1)
        b2 = release.effective_build_number(2)
        b3 = release.effective_build_number(3)
        # Original release-client.yml reached run_number 33 (effective build 43) before splitting build-client.yml.
        self.assertGreater(b1, 43)
        self.assertEqual(b1, 101)
        self.assertEqual(b2, 102)
        self.assertEqual(b3, 103)
        for bad in (0, -1, True):
            with self.assertRaises(ValueError):
                release.effective_build_number(bad)

        for wf_name in ("build-client.yml", "release-client.yml"):
            workflow = (REPO_ROOT / ".github" / "workflows" / wf_name).read_text(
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

    def test_decoupled_client_workflows_runner_hygiene_and_nonblocking_mirror(self) -> None:
        build_wf = (REPO_ROOT / ".github" / "workflows" / "build-client.yml").read_text(
            encoding="utf-8"
        )
        release_wf = (REPO_ROOT / ".github" / "workflows" / "release-client.yml").read_text(
            encoding="utf-8"
        )
        ci_wf = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )

        # Security: NEVER use self-hosted runners in ci.yml or pull_request workflows.
        self.assertNotIn("self-hosted", ci_wf)
        self.assertNotIn("pull_request:", build_wf)
        self.assertNotIn("pull_request:", release_wf)

        # Decoupling: build-client handles main push + workflow_call; release-client handles v* tags only.
        self.assertIn("branches: [main]", build_wf)
        self.assertIn("workflow_call:", build_wf)
        self.assertNotIn('tags: ["v*"]', build_wf)
        self.assertIn('tags: ["v*"]', release_wf)
        self.assertNotIn("branches: [main]", release_wf)

        # Mac mini self-hosted runner with repo variable override and macos-15 hosted fallback.
        self.assertIn("vars.MACOS_RELEASE_RUNNER", build_wf)
        self.assertIn('["self-hosted","macOS","ARM64","icexiv-craft-release"]', build_wf)
        self.assertIn("macos-15", build_wf)
        self.assertIn("macos-latest", build_wf)
        self.assertIn("runs-on: ${{ fromJSON(needs.plan.outputs.macos_runs_on) }}", build_wf)
        self.assertIn("/usr/bin/xcrun --sdk macosx --show-sdk-path", build_wf)
        self.assertIn("rustup target add aarch64-apple-darwin x86_64-apple-darwin", build_wf)
        self.assertIn("rm -rf dist && mkdir -p dist", build_wf)
        self.assertIn("targets: aarch64-apple-darwin, x86_64-apple-darwin", build_wf)
        self.assertIn("name: macos-aarch64", build_wf)
        self.assertIn("name: macos-x86_64", build_wf)

        # Channel-neutral binary compilation for lossless zero-rebuild promotion.
        self.assertIn(
            "ICEXIV_CRAFT_HELPER_BUILD_VERSION: ${{ needs.plan.outputs.binary_version }}",
            build_wf,
        )
        self.assertIn(
            "ICEXIV_CRAFT_HELPER_BUILD_CHANNEL: ${{ needs.plan.outputs.binary_channel }}",
            build_wf,
        )
        self.assertIn('--binary-version "${{ needs.plan.outputs.binary_version }}"', build_wf)
        self.assertIn('--binary-channel "${{ needs.plan.outputs.binary_channel }}"', build_wf)
        self.assertIn("ICEXIV_CRAFT_HELPER_BUILD_TIMESTAMP:", build_wf)

        # Fixed dev-build version (no commit hash or build number in archive filename).
        self.assertIn('version="dev-build"', build_wf)
        self.assertNotIn('version="dev-${GITHUB_SHA::7}', build_wf)

        # Clear previous dev-build assets BEFORE softprops/action-gh-release uploads new assets.
        clear_idx = build_wf.index("Clear previous dev-build release assets")
        delete_idx = build_wf.index("deleteReleaseAsset")
        upload_idx = build_wf.index("uses: softprops/action-gh-release@v2")
        self.assertLess(clear_idx, delete_idx)
        self.assertLess(delete_idx, upload_idx)

        # Dynamic Release title (without build counter) and body_path + Actions run URL wired for dev-build updates.
        self.assertIn('release_name="icexiv-craft-helper dev-build (${commit::7})"', build_wf)
        self.assertNotIn("· #${build_number}", build_wf)
        self.assertIn(
            '--workflow-run-url "https://github.com/${{ github.repository }}/actions/runs/${{ github.run_id }}"',
            build_wf,
        )
        self.assertIn("name: ${{ needs.plan.outputs.release_name }}", build_wf)
        self.assertIn("body_path: manifest/release-body.md", build_wf)
        self.assertIn("generate_release_notes: false", build_wf)
        self.assertEqual(
            build_wf.count("icexiv-craft-helper.app/Contents/Resources/icexiv-craft-helper.icns"),
            2,
        )
        self.assertIn("--changelog apps/icexiv-craft-helper/CHANGELOG.md", build_wf)
        self.assertIn("--channel stable", build_wf)
        self.assertIn("--channel dev", build_wf)

        # release-client.yml promote fast-path + fallback workflow_call wiring.
        self.assertIn("force_rebuild:", release_wf)
        self.assertIn("scripts/release.py check-promote", release_wf)
        self.assertIn("scripts/release.py promote-assets", release_wf)
        self.assertIn("uses: ./.github/workflows/build-client.yml", release_wf)
        self.assertIn("--changelog apps/icexiv-craft-helper/CHANGELOG.md", release_wf)

        # Non-blocking mirror job conditions in BOTH workflows (optional macOS failure must not skip CDN mirror).
        self.assertIn(
            "if: always() && !cancelled() && needs.plan.result == 'success' && needs.release.result == 'success'",
            build_wf,
        )
        self.assertIn(
            "if: always() && !cancelled() && needs.plan.result == 'success' && needs.promote.result == 'success'",
            release_wf,
        )

        # Mirror jobs route to self-hosted Mac mini by default with ubuntu-latest hosted fallback.
        for wf in (build_wf, release_wf):
            self.assertIn("runs-on: ${{ needs.plan.outputs.mirror_runs_on }}", wf)
            self.assertIn(
                'mirror_runs_on=\'["self-hosted","macOS","ARM64","icexiv-craft-release"]\'',
                wf,
            )
            self.assertIn('mirror_runs_on=\'["ubuntu-latest"]\'', wf)
        self.assertIn("vars.MACOS_RELEASE_RUNNER", release_wf)
        # Promote job stays on fast ubuntu-latest (GitHub-to-GitHub), reserving Mac mini for builds and TOS mirror.
        promote_section = release_wf[release_wf.index("  promote:") : release_wf.index("  mirror:")]
        self.assertIn("runs-on: ubuntu-latest", promote_section)

    def _extract_build_client_plan_script(self) -> str:
        build_wf = (REPO_ROOT / ".github" / "workflows" / "build-client.yml").read_text(
            encoding="utf-8"
        )
        match = re.search(
            r"(?ms)^      - id: plan\n.*?^        run: \|\n(.*?)^  build:\n",
            build_wf,
        )
        self.assertIsNotNone(match, "failed to locate plan step run block in build-client.yml")
        assert match is not None
        lines = match.group(1).splitlines()
        dedented = [line[10:] if line.startswith(" " * 10) else line for line in lines]
        return "\n".join(dedented) + "\n"

    def _run_build_client_plan(self, extra_env: dict[str, str]) -> dict[str, str]:
        script = self._extract_build_client_plan_script()
        with tempfile.TemporaryDirectory() as tmp_str:
            out_file = Path(tmp_str) / "github_output.txt"
            out_file.touch()
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "GITHUB_OUTPUT": str(out_file),
                "GITHUB_RUN_NUMBER": "35",
                "GITHUB_SHA": "1bfc527000000000000000000000000000000000",
                "GITHUB_EVENT_NAME": "",
                "GITHUB_REF": "",
                "INPUT_PUBLISH_DEV": "",
                "INPUT_CHANNEL": "",
                "INPUT_VERSION": "",
                "INPUT_TAG": "",
                "INPUT_RELEASE_NAME": "",
                "INPUT_BUILD_NUMBER": "",
                "INPUT_PUBLISHED_AT": "2026-12-29T12:00:00Z",
                "INPUT_COMMIT": "",
                "INPUT_PUBLISH": "",
                "INPUT_MACOS_RUNNER": "",
                "VAR_MACOS_RELEASE_RUNNER": "",
            }
            env.update(extra_env)
            proc = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", script],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"build-client.yml plan script failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
            )
            outputs: dict[str, str] = {}
            for line in out_file.read_text(encoding="utf-8").splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    outputs[k] = v
            return outputs

    def test_build_client_plan_handles_workflow_call_from_tag_push_and_dispatch(self) -> None:
        build_wf = (REPO_ROOT / ".github" / "workflows" / "build-client.yml").read_text(
            encoding="utf-8"
        )
        # Never rely on GITHUB_EVENT_NAME / github.event_name == workflow_call: GitHub Actions
        # preserves the caller's trigger event name (e.g. "push" or "workflow_dispatch").
        self.assertNotRegex(build_wf, r"GITHUB_EVENT_NAME.*workflow_call")
        self.assertNotRegex(build_wf, r"github\.event_name.*workflow_call")

        commit = "1bfc527abcdef0123456789abcdef01234567890"

        # 1. Exact v0.1.2 regression: release-client.yml triggered by tag push invokes build-client.yml
        #    via workflow_call, so GITHUB_EVENT_NAME is "push" and GITHUB_REF is "refs/tags/v0.1.2".
        out_tag_push = self._run_build_client_plan(
            {
                "GITHUB_EVENT_NAME": "push",
                "GITHUB_REF": "refs/tags/v0.1.2",
                "INPUT_CHANNEL": "stable",
                "INPUT_VERSION": "0.1.2",
                "INPUT_TAG": "v0.1.2",
                "INPUT_RELEASE_NAME": "icexiv-craft-helper v0.1.2",
                "INPUT_BUILD_NUMBER": "135",
                "INPUT_COMMIT": commit,
                "INPUT_PUBLISH": "true",
            }
        )
        self.assertEqual(out_tag_push["publish"], "true")
        self.assertEqual(out_tag_push["channel"], "stable")
        self.assertEqual(out_tag_push["tag"], "v0.1.2")
        self.assertEqual(out_tag_push["version"], "0.1.2")
        self.assertEqual(out_tag_push["binary_version"], "0.1.2")
        self.assertEqual(out_tag_push["binary_channel"], "stable")
        self.assertEqual(out_tag_push["release_name"], "icexiv-craft-helper v0.1.2")
        self.assertEqual(out_tag_push["build"], "135")
        self.assertEqual(out_tag_push["commit"], commit)

        # 2. Minimal workflow_call env (GITHUB_EVENT_NAME=push + GITHUB_REF=refs/tags/v0.1.2 + INPUT_CHANNEL=stable).
        out_minimal = self._run_build_client_plan(
            {
                "GITHUB_EVENT_NAME": "push",
                "GITHUB_REF": "refs/tags/v0.1.2",
                "INPUT_CHANNEL": "stable",
            }
        )
        self.assertEqual(out_minimal["publish"], "true")
        self.assertEqual(out_minimal["channel"], "stable")
        self.assertEqual(out_minimal["tag"], "v0.1.2")
        self.assertEqual(out_minimal["version"], "0.1.2")
        self.assertEqual(out_minimal["binary_version"], "0.1.2")

        # 3. release-client.yml triggered by workflow_dispatch on main -> fallback workflow_call must stay stable.
        out_caller_dispatch = self._run_build_client_plan(
            {
                "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_REF": "refs/heads/main",
                "INPUT_CHANNEL": "stable",
                "INPUT_VERSION": "0.1.2",
                "INPUT_TAG": "v0.1.2",
                "INPUT_RELEASE_NAME": "icexiv-craft-helper v0.1.2",
                "INPUT_PUBLISH": "true",
            }
        )
        self.assertEqual(out_caller_dispatch["publish"], "true")
        self.assertEqual(out_caller_dispatch["channel"], "stable")
        self.assertEqual(out_caller_dispatch["tag"], "v0.1.2")

        # 4. workflow_call with explicit publish=false respects caller opt-out.
        out_dry_call = self._run_build_client_plan(
            {
                "GITHUB_EVENT_NAME": "push",
                "GITHUB_REF": "refs/tags/v0.1.2",
                "INPUT_CHANNEL": "stable",
                "INPUT_VERSION": "0.1.2",
                "INPUT_TAG": "v0.1.2",
                "INPUT_PUBLISH": "false",
            }
        )
        self.assertEqual(out_dry_call["publish"], "false")
        self.assertEqual(out_dry_call["channel"], "stable")
        self.assertEqual(out_dry_call["tag"], "v0.1.2")

        # 5. Direct push to main still publishes dev-build with channel-neutral workspace SemVer binary.
        out_main_push = self._run_build_client_plan(
            {
                "GITHUB_EVENT_NAME": "push",
                "GITHUB_REF": "refs/heads/main",
            }
        )
        self.assertEqual(out_main_push["publish"], "true")
        self.assertEqual(out_main_push["channel"], "dev")
        self.assertEqual(out_main_push["tag"], "dev-build")
        self.assertEqual(out_main_push["version"], "dev-build")
        self.assertEqual(out_main_push["binary_channel"], "stable")
        self.assertEqual(out_main_push["binary_version"], release.workspace_package_version())

        # 6. Direct workflow_dispatch on main with publish_dev=false stays unpublished.
        out_dispatch_nopub = self._run_build_client_plan(
            {
                "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_REF": "refs/heads/main",
                "INPUT_PUBLISH_DEV": "false",
            }
        )
        self.assertEqual(out_dispatch_nopub["publish"], "false")
        self.assertEqual(out_dispatch_nopub["channel"], "none")

    def _build_dev_release_fixture(
        self,
        tmp: Path,
        *,
        commit: str,
        binary_version: str | None = "0.2.0",
        binary_channel: str | None = "stable",
        include_platforms: tuple[str, ...] = release.PLATFORMS,
        inject_macos_symlink: bool = False,
    ) -> tuple[Path, Path, dict, dict[str, bytes]]:
        dev_dist = tmp / "dev-assets"
        bin_payloads: dict[str, bytes] = {}
        for plat in include_platforms:
            t = tmp / f"target-{plat}"
            t.mkdir(parents=True, exist_ok=True)
            bin_name = (
                "icexiv-craft-helper.exe"
                if plat.startswith("windows")
                else "icexiv-craft-helper"
            )
            payload = f"channel-neutral-binary-{plat}-{commit[:7]}".encode()
            bin_payloads[plat] = payload
            (t / bin_name).write_bytes(payload)
            with mock.patch.dict(os.environ, {"BUILD_NUMBER": "101"}, clear=False):
                archive = release.package(t, plat, "dev-build", dev_dist, strip_binary=False)
            if inject_macos_symlink and plat == "macos-aarch64":
                # Re-wrap with an extra symlink entry to prove promote preserves symlinks verbatim.
                tmp_tar = archive.with_suffix(".symlink.tmp")
                with tarfile.open(archive, "r:gz") as src_tf, tarfile.open(tmp_tar, "w:gz") as dst_tf:
                    for member in src_tf.getmembers():
                        fp = src_tf.extractfile(member) if member.isfile() else None
                        dst_tf.addfile(member, fp)
                    sym = tarfile.TarInfo("icexiv-craft-helper.app/Contents/Resources/current-icon.icns")
                    sym.type = tarfile.SYMTYPE
                    sym.linkname = "icexiv-craft-helper.icns"
                    sym.mode = 0o777
                    dst_tf.addfile(sym)
                tmp_tar.replace(archive)

        manifest = release.build_manifest(
            dev_dist,
            channel="dev",
            commit=commit,
            version="dev-build",
            tag="dev-build",
            build=101,
            attempt=1,
            published_at="2026-12-28T12:00:00Z",
            release_notes=f"Dev 构建（{commit[:7]}）",
            binary_version=binary_version,
            binary_channel=binary_channel,
        )
        manifest_path = dev_dist / "icexiv-craft-helper.json"
        release.write_manifest_atomic(manifest_path, manifest)
        return dev_dist, manifest_path, manifest, bin_payloads

    def test_evaluate_promote_candidate_and_cli_check_promote(self) -> None:
        commit = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            _, manifest_path, manifest, _ = self._build_dev_release_fixture(
                tmp,
                commit=commit,
                binary_version="0.2.0",
                binary_channel="stable",
            )

            ok, reason = release.evaluate_promote_candidate(
                manifest, expected_commit=commit, target_version="0.2.0"
            )
            self.assertTrue(ok, reason)
            self.assertEqual(
                release.main(
                    [
                        "check-promote",
                        "--manifest",
                        str(manifest_path),
                        "--commit",
                        commit,
                        "--version",
                        "0.2.0",
                    ]
                ),
                0,
            )

            # Reject commit mismatch.
            ok, reason = release.evaluate_promote_candidate(
                manifest, expected_commit="f" * 40, target_version="0.2.0"
            )
            self.assertFalse(ok)
            self.assertIn("commit mismatch", reason)

            # Reject binary_version mismatch.
            ok, reason = release.evaluate_promote_candidate(
                manifest, expected_commit=commit, target_version="0.3.0"
            )
            self.assertFalse(ok)
            self.assertIn("binary_version mismatch", reason)

            # Reject legacy/pre-refactor dev-build manifest lacking binary_version/binary_channel.
            legacy_manifest = json.loads(json.dumps(manifest))
            legacy_manifest["channels"]["dev"].pop("binary_version")
            legacy_manifest["channels"]["dev"].pop("binary_channel")
            ok, reason = release.evaluate_promote_candidate(
                legacy_manifest, expected_commit=commit, target_version="0.2.0"
            )
            self.assertFalse(ok)
            self.assertIn("binary_version mismatch", reason)

            # Reject binary compiled with BUILD_CHANNEL=dev.
            dev_ch_manifest = json.loads(json.dumps(manifest))
            dev_ch_manifest["channels"]["dev"]["binary_channel"] = "dev"
            ok, reason = release.evaluate_promote_candidate(
                dev_ch_manifest, expected_commit=commit, target_version="0.2.0"
            )
            self.assertFalse(ok)
            self.assertIn("binary_channel mismatch", reason)

            # Reject when any macOS archive is missing (only 3 of 4 platforms).
            missing_macos = json.loads(json.dumps(manifest))
            missing_macos["channels"]["dev"]["assets"].pop("macos-x86_64")
            ok, reason = release.evaluate_promote_candidate(
                missing_macos, expected_commit=commit, target_version="0.2.0"
            )
            self.assertFalse(ok)
            self.assertIn("macos-x86_64", reason)
            missing_path = tmp / "missing-macos.json"
            release.write_manifest_atomic(missing_path, missing_macos)
            self.assertEqual(
                release.main(
                    [
                        "check-promote",
                        "--manifest",
                        str(missing_path),
                        "--commit",
                        commit,
                        "--version",
                        "0.2.0",
                    ]
                ),
                2,
            )

    def test_promote_assets_repackages_all_platforms_preserves_macos_perms_and_builds_manifest(
        self,
    ) -> None:
        commit = "1234567890abcdef1234567890abcdef12345678"
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            dev_dist, dev_manifest_path, dev_manifest, payloads = (
                self._build_dev_release_fixture(
                    tmp,
                    commit=commit,
                    binary_version="0.2.0",
                    binary_channel="stable",
                    inject_macos_symlink=True,
                )
            )
            changelog = tmp / "CHANGELOG.md"
            changelog.write_text(
                "# 更新日志\n\n"
                "## [0.2.0] - 2026-12-29\n\n"
                "### 新增\n"
                "- 零重编译同提交晋升正式发布\n",
                encoding="utf-8",
            )
            out_dir = tmp / "promoted-dist"
            manifest_out = tmp / "manifest" / "manifest.json"
            body_out = tmp / "manifest" / "release-body.md"
            notes_out = tmp / "manifest" / "release-notes.txt"

            rc = release.main(
                [
                    "promote-assets",
                    "--source-dir",
                    str(dev_dist),
                    "--dev-manifest",
                    str(dev_manifest_path),
                    "--commit",
                    commit,
                    "--version",
                    "0.2.0",
                    "--tag",
                    "v0.2.0",
                    "--build",
                    "134",
                    "--attempt",
                    "1",
                    "--published-at",
                    "2026-12-29T08:00:00Z",
                    "--changelog",
                    str(changelog),
                    "--output-dir",
                    str(out_dir),
                    "--manifest-output",
                    str(manifest_out),
                    "--body-output",
                    str(body_out),
                    "--notes-output",
                    str(notes_out),
                ]
            )
            self.assertEqual(rc, 0)

            formal_manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
            self.assertEqual(
                formal_manifest,
                json.loads((out_dir / "icexiv-craft-helper.json").read_text(encoding="utf-8")),
            )
            stable = formal_manifest["channels"]["stable"]
            self.assertIsNone(formal_manifest["channels"]["dev"])
            self.assertEqual(stable["version"], "0.2.0")
            self.assertEqual(stable["tag"], "v0.2.0")
            self.assertEqual(stable["commit"], commit)
            self.assertEqual(stable["build"], 134)
            self.assertEqual(stable["attempt"], 1)
            self.assertEqual(stable["binary_version"], "0.2.0")
            self.assertEqual(stable["binary_channel"], "stable")
            self.assertIn("零重编译同提交晋升正式发布", stable["release_notes"])
            self.assertEqual(
                body_out.read_text(encoding="utf-8").strip(),
                stable["release_notes"],
            )
            self.assertEqual(
                notes_out.read_text(encoding="utf-8").strip(),
                stable["release_notes"],
            )

            dev_assets = dev_manifest["channels"]["dev"]["assets"]
            self.assertEqual(set(stable["assets"].keys()), set(release.PLATFORMS))

            # Linux & Windows archives are copied cleanly with identical SHA-256 and renamed filenames.
            for plat in ("linux-x86_64", "windows-x86_64"):
                entry = stable["assets"][plat]
                expected_name = release.expected_archive_filename(plat, "0.2.0")
                self.assertEqual(entry["filename"], expected_name)
                promoted_file = out_dir / expected_name
                self.assertTrue(promoted_file.is_file())
                self.assertEqual(entry["sha256"], dev_assets[plat]["sha256"])
                self.assertEqual(entry["sha256"], release.sha256_file(promoted_file))
                self.assertEqual(entry["size"], promoted_file.stat().st_size)
                self.assertEqual(
                    entry["url"],
                    f"https://cdn.icexiv.top/releases/icexiv-craft/v0.2.0/{expected_name}",
                )

            # macOS .app.tar.gz archives update Info.plist while preserving 0o755 +x, symlinks, and exact binary bytes.
            for plat in ("macos-aarch64", "macos-x86_64"):
                entry = stable["assets"][plat]
                expected_name = release.expected_archive_filename(plat, "0.2.0")
                self.assertEqual(entry["filename"], expected_name)
                promoted_file = out_dir / expected_name
                self.assertTrue(promoted_file.is_file())
                self.assertEqual(entry["sha256"], release.sha256_file(promoted_file))
                self.assertEqual(entry["size"], promoted_file.stat().st_size)

                with tarfile.open(promoted_file, "r:gz") as tf:
                    members = {m.name: m for m in tf.getmembers()}
                    plist_member = members["icexiv-craft-helper.app/Contents/Info.plist"]
                    plist = plistlib.loads(tf.extractfile(plist_member).read())
                    self.assertEqual(plist["CFBundleShortVersionString"], "0.2.0")
                    self.assertEqual(plist["CFBundleVersion"], "134")
                    self.assertEqual(plist["CFBundleIdentifier"], "top.icexiv.craft-helper")
                    self.assertEqual(plist["CFBundleIconFile"], "icexiv-craft-helper.icns")

                    bin_member = members[
                        "icexiv-craft-helper.app/Contents/MacOS/icexiv-craft-helper"
                    ]
                    self.assertEqual(bin_member.mode & 0o777, 0o755)
                    self.assertEqual(tf.extractfile(bin_member).read(), payloads[plat])

                    icon_member = members[
                        "icexiv-craft-helper.app/Contents/Resources/icexiv-craft-helper.icns"
                    ]
                    self.assertTrue(icon_member.isfile())

                    if plat == "macos-aarch64":
                        sym_member = members[
                            "icexiv-craft-helper.app/Contents/Resources/current-icon.icns"
                        ]
                        self.assertTrue(sym_member.issym())
                        self.assertEqual(sym_member.linkname, "icexiv-craft-helper.icns")

    def test_promote_assets_rejects_sha256_mismatch_and_missing_changelog(self) -> None:
        commit = "abcdef0123456789abcdef0123456789abcdef01"
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            dev_dist, _, dev_manifest, _ = self._build_dev_release_fixture(
                tmp,
                commit=commit,
                binary_version="0.2.0",
                binary_channel="stable",
            )
            changelog = tmp / "CHANGELOG.md"
            changelog.write_text(
                "# 更新日志\n\n## [0.2.0] - 2026-12-29\n\n### 修复\n- 校验测试\n",
                encoding="utf-8",
            )

            # Corrupt 1 byte of the Windows archive (keeping identical file size) -> must fail SHA-256 check!
            win_file = dev_dist / release.expected_archive_filename("windows-x86_64", "dev-build")
            raw = bytearray(win_file.read_bytes())
            raw[-1] ^= 0xFF
            win_file.write_bytes(bytes(raw))

            out_dir = tmp / "promoted-bad"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                release.promote_assets(
                    dev_dist,
                    dev_manifest=dev_manifest,
                    commit=commit,
                    version="0.2.0",
                    tag="v0.2.0",
                    build=135,
                    published_at="2026-12-29T08:00:00Z",
                    output_dir=out_dir,
                    changelog_path=changelog,
                )
            self.assertFalse((out_dir / "icexiv-craft-helper.json").exists())

            # Missing changelog section must fail before promoting.
            empty_cl = tmp / "EMPTY_CHANGELOG.md"
            empty_cl.write_text("# 更新日志\n\n## [Unreleased]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"Missing or empty changelog section \[0\.2\.0\]"):
                release.promote_assets(
                    dev_dist,
                    dev_manifest=dev_manifest,
                    commit=commit,
                    version="0.2.0",
                    tag="v0.2.0",
                    build=135,
                    published_at="2026-12-29T08:00:00Z",
                    output_dir=tmp / "promoted-nocl",
                    changelog_path=empty_cl,
                )

    def test_app_changelog_exists_and_has_valid_release_sections(self) -> None:
        self.assertTrue(
            release.APP_CHANGELOG_PATH.is_file(),
            f"missing {release.APP_CHANGELOG_PATH}",
        )
        raw = release.APP_CHANGELOG_PATH.read_text(encoding="utf-8")
        sections = release.parse_changelog_sections(raw)
        self.assertIn("unreleased", sections)
        ws_ver = release.workspace_package_version()
        current_notes = release.load_stable_release_notes(ws_ver)
        self.assertTrue(
            any(h in current_notes for h in ("### 新增", "### 优化", "### 修复")),
            f"current release notes for {ws_ver} must include at least one changelog category heading",
        )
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
