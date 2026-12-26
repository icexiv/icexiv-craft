import contextlib
import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

from scripts import publish_models


REPO_ROOT = Path(__file__).resolve().parents[2]


def make_synthetic_expv_v5(hidden_dim: int = 16, num_blocks: int = 1) -> bytes:
    feature_dim = 64
    action_dim = 35
    value_heads = 4
    action_csv = ",".join(f"Action{i}" for i in range(action_dim)).encode("utf-8")
    param_count = publish_models.expected_param_count(
        feature_dim, hidden_dim, num_blocks, action_dim, value_heads
    )
    header = struct.pack(
        "<4s7I",
        publish_models.EXPV_MAGIC,
        5,
        feature_dim,
        hidden_dim,
        num_blocks,
        action_dim,
        value_heads,
        len(action_csv),
    )
    payload = header + action_csv + (b"\x00\x00\x00\x00" * param_count)
    crc = publish_models.fnv1a_64(payload)
    return payload + struct.pack("<Q", crc)


def make_synthetic_workspace(root: Path, release_tag: str = "model-v1") -> tuple[Path, Path, bytes]:
    bin_bytes = make_synthetic_expv_v5()
    header = publish_models.inspect_expv_bytes(bin_bytes)
    weights_path = root / "artifacts" / "v1" / "craft-rl-v1.bin"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_bytes(bin_bytes)

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    reg_path = models_dir / "registry.toml"
    reg_path.write_text(
        f"""schema_version = 1
release_tag = "{release_tag}"
generated_at = "2026-12-26T00:00:00Z"

[base_mirrors]
cn_cdn = "https://cdn.icexiv.top/releases/icexiv-craft"
github_release = "https://github.com/icexiv/icexiv-craft/releases/download"

[[models]]
id = "craft-rl-v1"
version = "v1"
display_name = "Synthetic Craft RL v1"
summary = "Test checkpoint"
released_at = "2026-12-26T00:00:00Z"
source_path = "artifacts/v1/craft-rl-v1.bin"
published_filename = "craft-rl-v1.bin"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.1.0"
deprecated = false
default = true

[models.benchmarks]
suite = "unit"
""",
        encoding="utf-8",
    )

    manifest = {
        "schema_version": 1,
        "generated_at": "2026-12-26T00:00:00Z",
        "base_mirrors": {
            "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft",
            "github_release": "https://github.com/icexiv/icexiv-craft/releases/download",
        },
        "default_model_id": "craft-rl-v1",
        "models": [
            {
                "id": "craft-rl-v1",
                "version": "v1",
                "display_name": "Synthetic Craft RL v1",
                "summary": "Test checkpoint",
                "released_at": "2026-12-26T00:00:00Z",
                "abi_version": header.abi_version,
                "format": "expv",
                "arch": {
                    "feature_dim": header.feature_dim,
                    "hidden_dim": header.hidden_dim,
                    "num_res_blocks": header.num_res_blocks,
                    "action_dim": header.action_dim,
                    "value_heads": header.value_heads,
                    "param_count": header.param_count,
                },
                "capabilities": [
                    "expert_puct",
                    "unified_utility",
                    "splendorous_175",
                    "cosmic_steady_hand",
                    "step_penalty_slider",
                    "expected_steps",
                    "auto_speed_mode",
                ],
                "sha256": header.sha256,
                "fnv1a_64": header.fnv1a_64,
                "size_bytes": header.size_bytes,
                "filename": "craft-rl-v1.bin",
                "urls": {
                    "cn_cdn": f"https://cdn.icexiv.top/releases/icexiv-craft/{release_tag}/craft-rl-v1.bin",
                    "github_release": f"https://github.com/icexiv/icexiv-craft/releases/download/{release_tag}/craft-rl-v1.bin",
                },
                "benchmarks": {"suite": "unit"},
                "min_app_version": "0.1.0",
                "deprecated": False,
            }
        ],
    }
    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return reg_path, manifest_path, bin_bytes


class PublishModelsTest(unittest.TestCase):
    def test_validate_committed_manifest_metadata_and_optional_local_weights(self) -> None:
        has_local_weights = (REPO_ROOT / "artifacts" / "v1" / "craft-rl-v1.bin").is_file()
        manifest, _reg, records = publish_models.validate_manifest_and_weights(
            REPO_ROOT,
            REPO_ROOT / "models" / "registry.toml",
            REPO_ROOT / "models" / "manifest.json",
            verify_weights=has_local_weights,
        )
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["default_model_id"], "craft-rl-v1")
        self.assertEqual(
            manifest["base_mirrors"]["cn_cdn"],
            "https://cdn.icexiv.top/releases/icexiv-craft",
        )
        self.assertEqual(
            manifest["base_mirrors"]["github_release"],
            "https://github.com/icexiv/icexiv-craft/releases/download",
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["id"], "craft-rl-v1")
        self.assertEqual(records[0]["filename"], "craft-rl-v1.bin")
        self.assertEqual(manifest["models"][0]["version"], "v1")
        self.assertEqual(
            records[0]["tos_key"],
            "releases/icexiv-craft/model-v1/craft-rl-v1.bin",
        )
        urls = manifest["models"][0]["urls"]
        self.assertEqual(
            urls["cn_cdn"],
            "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.bin",
        )
        self.assertEqual(
            urls["github_release"],
            "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.bin",
        )

    def test_stage_dist_and_1to1_model_tag_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, bin_bytes = make_synthetic_workspace(root)
            manifest, _reg, records = publish_models.validate_manifest_and_weights(
                root, reg_path, manifest_path
            )
            dist_dir = root / "dist"
            out_manifest = publish_models.stage_dist(
                manifest, records, dist_dir, release_tag="model-v1-1226"
            )
            self.assertTrue(out_manifest.is_file())
            staged = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(staged["models"]), 1)
            for m in staged["models"]:
                staged_bin = dist_dir / m["filename"]
                self.assertTrue(staged_bin.is_file())
                self.assertEqual(
                    hashlib.sha256(staged_bin.read_bytes()).hexdigest(),
                    hashlib.sha256(bin_bytes).hexdigest(),
                )
                self.assertEqual(
                    m["urls"]["cn_cdn"],
                    f"https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1226/{m['filename']}",
                )
                self.assertEqual(
                    m["urls"]["github_release"],
                    f"https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1226/{m['filename']}",
                )

    def test_default_tos_endpoint_uses_s3_compatible_host(self) -> None:
        self.assertEqual(
            publish_models.DEFAULT_TOS_ENDPOINT,
            "https://tos-s3-cn-beijing.volces.com",
        )

    def test_model_version_and_model_release_tag_validation(self) -> None:
        for valid in ("v1", "v1.1", "v1-1226", "v1.1-0115", "v2", "v2-0229"):
            publish_models.validate_model_version(valid)
            self.assertEqual(
                publish_models.model_version_from_release_tag(f"model-{valid}"),
                valid,
            )
        for invalid in ("1.0.0", "v1.0.0", "v1.0", "models-v1", "model-v1", "rl-v1", "v1-1399", "v1-0230"):
            with self.assertRaises(ValueError):
                publish_models.validate_model_version(invalid)
        for bad_tag in ("v1", "v0.1.0", "dev-build", "rl-v1", "model-", "model-v0", "model-v1.0.0", "model-v1-1399"):
            with self.assertRaises(ValueError):
                publish_models.validate_model_release_tag(bad_tag)

    def test_reject_asymmetric_cdn_url_and_mismatched_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, _bin = make_synthetic_workspace(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["models"][0]["urls"]["cn_cdn"] = (
                "https://cdn.icexiv.top/releases/icexiv-craft/model-v9/craft-rl-v1.bin"
            )
            bad_manifest = root / "bad_manifest.json"
            bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "1:1"):
                publish_models.validate_manifest_and_weights(root, reg_path, bad_manifest)

    def test_reject_incompatible_capability(self) -> None:
        header = publish_models.ExpvHeader(
            abi_version=3,
            feature_dim=62,
            hidden_dim=128,
            num_res_blocks=3,
            action_dim=34,
            value_heads=3,
            param_count=113_957,
            size_bytes=456_334,
            fnv1a_64="0" * 16,
            sha256="0" * 64,
        )
        with self.assertRaisesRegex(ValueError, "cosmic_steady_hand"):
            publish_models.validate_capabilities(
                "test-abi3",
                ["expert_puct", "unified_utility", "splendorous_175", "cosmic_steady_hand"],
                header,
            )

    def test_reject_corrupted_expv_checksum(self) -> None:
        v1_bytes = bytearray(make_synthetic_expv_v5())
        v1_bytes[100] ^= 0xFF
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            publish_models.inspect_expv_bytes(bytes(v1_bytes))

    def test_reject_mismatched_release_tag_base_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, _bin = make_synthetic_workspace(root)
            manifest, _reg, records = publish_models.validate_manifest_and_weights(
                root, reg_path, manifest_path
            )
            dist_dir = root / "dist"
            with self.assertRaisesRegex(ValueError, "conflicts with manifest version"):
                publish_models.stage_dist(manifest, records, dist_dir, release_tag="model-v2")

    def test_dry_run_plan_includes_virtual_addressing_style(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, _bin = make_synthetic_workspace(root)
            _manifest, _reg, records = publish_models.validate_manifest_and_weights(
                root, reg_path, manifest_path
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                publish_models.print_publish_plan(
                    records,
                    Path("dist"),
                    "model-v1",
                    publish_models.DEFAULT_DEPLOY_HOST,
                    "manual",
                    dry_run=True,
                )
            out = buf.getvalue()
            self.assertIn("aws configure set default.s3.addressing_style virtual", out)
            self.assertIn("s3://icexiv/releases/icexiv-craft/model-v1/", out)


if __name__ == "__main__":
    unittest.main()
