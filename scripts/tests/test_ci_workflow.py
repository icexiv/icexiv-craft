import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class CiWorkflowTests(unittest.TestCase):
    def test_ci_workflow_split_jobs_concurrency_and_macos_latest(self) -> None:
        workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )

        # Keep macos-latest; never pin macos-15 or other numeric runner labels.
        self.assertIsNone(re.search(r"macos-\d+", workflow))
        self.assertEqual(len(re.findall(r"runs-on:\s*macos-latest\b", workflow)), 1)

        # Top-level triggers and concurrency.
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("group: ci-${{ github.ref }}", workflow)
        self.assertIn("cancel-in-progress: true", workflow)

        # Split job layout.
        for job_header in (
            "  python-tooling:",
            "  rust-linux:",
            "  rust-windows:",
            "  rust-macos-check:",
        ):
            self.assertIn(job_header, workflow)

        # Linux runs full workspace checks + manifest verification + self-check.
        linux_block = workflow.split("  rust-linux:", 1)[1].split("  rust-windows:", 1)[0]
        self.assertIn("runs-on: ubuntu-22.04", linux_block)
        self.assertIn("cargo fmt --all -- --check", linux_block)
        self.assertIn("cargo check --workspace --all-targets --locked", linux_block)
        self.assertIn("cargo clippy --workspace --all-targets --locked -- -D warnings", linux_block)
        self.assertIn("cargo test --workspace --locked", linux_block)
        self.assertIn("--verify models/manifest.json --metadata-only", linux_block)
        self.assertIn("cargo run --locked -p icexiv-craft-helper -- --self-check", linux_block)

        # Windows runs platform-focused clippy/test + workspace check + self-check, no fmt/manifest.
        windows_block = workflow.split("  rust-windows:", 1)[1].split("  rust-macos-check:", 1)[0]
        self.assertIn("runs-on: windows-latest", windows_block)
        self.assertNotIn("cargo fmt", windows_block)
        self.assertNotIn("model_manifest", windows_block)
        self.assertIn("cargo check --workspace --all-targets --locked", windows_block)
        self.assertIn(
            "cargo clippy -p platform -p ffprofile -p overlay -p updater -p icexiv-craft-helper --all-targets --locked -- -D warnings",
            windows_block,
        )
        self.assertIn(
            "cargo test -p platform -p ffprofile -p overlay -p updater -p icexiv-craft-helper --locked",
            windows_block,
        )
        self.assertIn("cargo run --locked -p icexiv-craft-helper -- --self-check", windows_block)

        # macOS is PR / manual only, non-blocking, lightweight cargo check.
        macos_block = workflow.split("  rust-macos-check:", 1)[1]
        self.assertIn(
            "if: github.event_name == 'pull_request' || github.event_name == 'workflow_dispatch'",
            macos_block,
        )
        self.assertIn("runs-on: macos-latest", macos_block)
        self.assertIn("continue-on-error: true", macos_block)
        self.assertIn("cargo check --workspace --all-targets --locked", macos_block)
        self.assertNotIn("cargo test", macos_block)
        self.assertNotIn("cargo clippy", macos_block)


if __name__ == "__main__":
    unittest.main()
