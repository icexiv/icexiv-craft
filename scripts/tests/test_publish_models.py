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


def _pack_tlv(tag: int, flags: int, payload: bytes) -> bytes:
    pad = (4 - (len(payload) % 4)) % 4
    return struct.pack("<HHI", tag, flags, len(payload)) + payload + (b"\x00" * pad)


def make_synthetic_icxv_v1(
    *,
    hidden_dim: int = 16,
    ff_dim: int = 16,
    num_blocks: int = 1,
    weight_dtype: int = publish_models.WEIGHT_DTYPE_FP16,
    backbone_id: int = publish_models.BACKBONE_PRELN_SILU,
    value_logits: int = 8,
    has_film: bool = False,
) -> bytes:
    feature_dim = 128
    action_dim = 38
    action_csv = ",".join(f"Action{i}" for i in range(action_dim)).encode("utf-8")

    # Minimal valid FEATURE_SCHEMA TLV: 1 group covering all 128 dims
    feat_schema = struct.pack("<HHHHHH", 1, 1, 1, 0, feature_dim, 1)

    # Minimal valid HEAD_SPEC TLV covering value_logits
    if value_logits == 8:
        entries = []
        for idx in range(8):
            entries.append(struct.pack("<HHHBBff", idx + 1, idx, 1, 1, 1, 0.0, 1.0))
        head_spec = struct.pack("<HH", 8, 0) + b"".join(entries)
    else:
        entries = [
            struct.pack("<HHHBBff", 1, 0, 16, 4, 1, -0.08, 1.08),
            struct.pack("<HHHBBff", 4, 16, 16, 4, 1, 0.0, 1.2),
        ]
        for idx in range(6):
            entries.append(struct.pack("<HHHBBff", idx + 2 if idx < 2 else idx + 3, 32 + idx, 1, 1, 1, 0.0, 1.0))
        head_spec = struct.pack("<HH", len(entries), 0) + b"".join(entries)

    tlvs = [
        _pack_tlv(publish_models.TLV_TAG_ACTION_TABLE, publish_models.TLV_FLAG_REQUIRED, action_csv),
        _pack_tlv(publish_models.TLV_TAG_FEATURE_SCHEMA, publish_models.TLV_FLAG_REQUIRED, feat_schema),
        _pack_tlv(publish_models.TLV_TAG_HEAD_SPEC, publish_models.TLV_FLAG_REQUIRED, head_spec),
    ]
    film_spec_tuple: tuple[int, int, int] | None = None
    flags = publish_models.ICXV_FLAG_HAS_HEAD_ACT
    if has_film:
        flags |= publish_models.ICXV_FLAG_HAS_FILM
        cond_dim = 5
        film_hidden = 16
        apply_mask = (1 << (num_blocks + 1)) - 1
        film_payload = struct.pack("<HHIf", cond_dim, film_hidden, apply_mask, 0.5) + struct.pack(
            f"<{cond_dim}H", *range(cond_dim)
        )
        tlvs.append(_pack_tlv(publish_models.TLV_TAG_FILM_SPEC, publish_models.TLV_FLAG_REQUIRED, film_payload))
        film_spec_tuple = (cond_dim, film_hidden, apply_mask)

    tlv_blob = b"".join(tlvs)
    raw_end = publish_models.ICXV_HEADER_SIZE + len(tlv_blob)
    tensor_offset = ((raw_end + 15) // 16) * 16
    tlv_pad = b"\x00" * (tensor_offset - raw_end)

    tensor_bytes, _param_count = publish_models.expected_icxv_tensor_layout(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        ff_dim=ff_dim,
        num_blocks=num_blocks,
        action_dim=action_dim,
        value_logits=value_logits,
        weight_dtype=weight_dtype,
        backbone_id=backbone_id,
        film_spec=film_spec_tuple,
    )

    header = struct.pack(
        "<4sHHHHBBHHHHHHHIQQQQ",
        publish_models.ICXV_MAGIC,
        1,
        publish_models.ICXV_HEADER_SIZE,
        len(tlvs),
        flags,
        weight_dtype,
        backbone_id,
        0,
        feature_dim,
        hidden_dim,
        ff_dim,
        num_blocks,
        action_dim,
        value_logits,
        0,
        0x0FFF,
        0,
        tensor_offset,
        tensor_bytes,
    )
    body = header + tlv_blob + tlv_pad + (b"\x00" * tensor_bytes)
    fnv = publish_models.fnv1a_64(body)
    sha = hashlib.sha256(body).digest()
    return body + struct.pack("<Q", fnv) + sha


def make_synthetic_icxv_v2(
    *,
    v_h2_dim: int = 64,
    weight_dtype: int = publish_models.WEIGHT_DTYPE_FP16,
    has_policy: bool = True,
    has_v_pairwise: bool = True,
    has_v_cond_dueling: bool = True,
) -> bytes:
    v_in_dim = 296
    v_h1_dim = 256
    v_h3_dim = 32
    pi_in_dim = 272 if has_policy else 0
    pi_h1_dim = 112 if has_policy else 0
    pi_h2_dim = 56 if has_policy else 0
    num_actions = 38
    v_feature_version = 1
    pi_feature_version = 2 if has_policy else 0
    v_activation = 2
    pi_activation = 2 if has_policy else 0

    flags = 0
    if has_policy:
        flags |= publish_models.ICXV_V2_FLAG_HAS_POLICY
    if has_v_pairwise:
        flags |= publish_models.ICXV_V2_FLAG_V_PAIRWISE
    if has_v_cond_dueling:
        flags |= publish_models.ICXV_V2_FLAG_V_COND_DUELING

    action_csv = ",".join(f"Action{i}" for i in range(num_actions)).encode("utf-8")
    hybrid_spec = {
        "search_defaults": {
            "c_puct": 1.05,
            "fpu_reduction": 0.04,
            "root_1ply_blend": 0.25,
            "max_mix": 0.80,
            "seconds_scale": 75.0,
            "broken_penalty_seconds": 160.0,
        },
        "value_feature_blocks": [{"name": "all_v", "offset": 0, "dim": v_in_dim}],
        "policy_feature_blocks": [{"name": "all_pi", "offset": 0, "dim": pi_in_dim}]
        if has_policy
        else [],
    }
    hybrid_spec_bytes = json.dumps(hybrid_spec).encode("utf-8")
    meta_bytes = json.dumps({"abi_version": 2, "note": "synthetic-v2"}).encode("utf-8")

    tlvs = [
        _pack_tlv(publish_models.TLV_TAG_ACTION_TABLE, publish_models.TLV_FLAG_REQUIRED, action_csv),
        _pack_tlv(publish_models.TLV_TAG_HYBRID_SPEC, publish_models.TLV_FLAG_REQUIRED, hybrid_spec_bytes),
        _pack_tlv(publish_models.TLV_TAG_METADATA_JSON, 0, meta_bytes),
    ]
    tlv_blob = b"".join(tlvs)
    raw_end = publish_models.ICXV_HEADER_SIZE + len(tlv_blob)
    tensor_offset = ((raw_end + 15) // 16) * 16
    tlv_pad = b"\x00" * (tensor_offset - raw_end)

    tensor_bytes, _param_count = publish_models.expected_icxv_v2_tensor_layout(
        v_in_dim=v_in_dim,
        v_h1_dim=v_h1_dim,
        v_h2_dim=v_h2_dim,
        v_h3_dim=v_h3_dim,
        pi_in_dim=pi_in_dim,
        pi_h1_dim=pi_h1_dim,
        pi_h2_dim=pi_h2_dim,
        num_actions=num_actions,
        weight_dtype=weight_dtype,
        has_policy=has_policy,
        has_v_pairwise=has_v_pairwise,
        has_v_cond_dueling=has_v_cond_dueling,
    )

    header = struct.pack(
        "<4sHHHHBBBBHHHHHHHHHH12sQQ",
        publish_models.ICXV_MAGIC,
        2,
        publish_models.ICXV_HEADER_SIZE,
        len(tlvs),
        flags,
        weight_dtype,
        publish_models.BACKBONE_HYBRID_AFTERSTATE_NNUE,
        v_activation,
        pi_activation,
        v_in_dim,
        v_h1_dim,
        v_h2_dim,
        v_h3_dim,
        pi_in_dim,
        pi_h1_dim,
        pi_h2_dim,
        num_actions,
        v_feature_version,
        pi_feature_version,
        b"\x00" * 12,
        tensor_offset,
        tensor_bytes,
    )
    body = header + tlv_blob + tlv_pad + (b"\x00" * tensor_bytes)
    fnv = publish_models.fnv1a_64(body)
    sha = hashlib.sha256(body).digest()
    return body + struct.pack("<Q", fnv) + sha


def make_synthetic_workspace(
    root: Path,
    *,
    version: str = "v1",
    release_tag: str | None = None,
    filename: str | None = None,
    has_film: bool = False,
    value_logits: int = 8,
    backbone_id: int = publish_models.BACKBONE_PRELN_SILU,
) -> tuple[Path, Path, bytes]:
    tag = release_tag or f"model-{version}"
    fname = filename or f"craft-rl-{version}.icxv"
    bin_bytes = make_synthetic_icxv_v1(
        has_film=has_film,
        value_logits=value_logits,
        backbone_id=backbone_id,
    )
    header = publish_models.inspect_icxv_bytes(bin_bytes)
    weights_path = root / "artifacts" / "v1" / fname
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_bytes(bin_bytes)

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    reg_path = models_dir / "registry.toml"
    reg_path.write_text(
        f"""schema_version = 1
release_tag = "{tag}"
generated_at = "2026-12-28T00:00:00Z"

[base_mirrors]
cn_cdn = "https://cdn.icexiv.top/releases/icexiv-craft"
github_release = "https://github.com/icexiv/icexiv-craft/releases/download"

[[models]]
id = "craft-rl-{version}"
version = "{version}"
display_name = "Synthetic Craft RL {version}"
summary = "Test checkpoint"
released_at = "2026-12-28T00:00:00Z"
source_path = "artifacts/v1/{fname}"
published_filename = "{fname}"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.2.0"
deprecated = false
default = true

[models.benchmarks]
suite = "unit"
""",
        encoding="utf-8",
    )

    manifest = {
        "schema_version": 1,
        "generated_at": "2026-12-28T00:00:00Z",
        "base_mirrors": {
            "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft",
            "github_release": "https://github.com/icexiv/icexiv-craft/releases/download",
        },
        "default_model_id": f"craft-rl-{version}",
        "models": [
            {
                "id": f"craft-rl-{version}",
                "version": version,
                "display_name": f"Synthetic Craft RL {version}",
                "summary": "Test checkpoint",
                "released_at": "2026-12-28T00:00:00Z",
                "abi_version": header.abi_version,
                "format": "icxv",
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
                "filename": fname,
                "urls": {
                    "cn_cdn": f"https://cdn.icexiv.top/releases/icexiv-craft/{tag}/{fname}",
                    "github_release": f"https://github.com/icexiv/icexiv-craft/releases/download/{tag}/{fname}",
                },
                "benchmarks": {"suite": "unit"},
                "min_app_version": "0.2.0",
                "deprecated": False,
            }
        ],
    }
    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return reg_path, manifest_path, bin_bytes


class PublishModelsTest(unittest.TestCase):
    def test_validate_committed_manifest_metadata_and_optional_local_weights(self) -> None:
        has_local_weights = (
            (REPO_ROOT / "artifacts" / "v1" / "craft-rl-v1.icxv").is_file()
            and (REPO_ROOT / "artifacts" / "v1" / "craft-rl-v1-1231.icxv").is_file()
            and (REPO_ROOT / "artifacts" / "v2_planb" / "release-ready" / "craft-rl-v2.icxv").is_file()
            and (REPO_ROOT / "artifacts" / "v2" / "craft-rl-v2-0102.icxv").is_file()
        )
        manifest, _reg, records = publish_models.validate_manifest_and_weights(
            REPO_ROOT,
            REPO_ROOT / "models" / "registry.toml",
            REPO_ROOT / "models" / "manifest.json",
            verify_weights=has_local_weights,
        )
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["default_model_id"], "craft-rl-v2-0102")
        self.assertEqual(
            manifest["base_mirrors"]["cn_cdn"],
            "https://cdn.icexiv.top/releases/icexiv-craft",
        )
        self.assertEqual(
            manifest["base_mirrors"]["github_release"],
            "https://github.com/icexiv/icexiv-craft/releases/download",
        )
        self.assertEqual(len(records), 4)
        by_id = {rec["id"]: rec for rec in records}
        man_by_id = {entry["id"]: entry for entry in manifest["models"]}

        self.assertEqual(by_id["craft-rl-v1"]["filename"], "craft-rl-v1.icxv")
        self.assertEqual(man_by_id["craft-rl-v1"]["version"], "v1")
        self.assertEqual(man_by_id["craft-rl-v1"]["format"], "icxv")
        self.assertEqual(man_by_id["craft-rl-v1"]["abi_version"], 1)
        self.assertEqual(
            man_by_id["craft-rl-v1"]["notes_url"],
            "https://craft.icexiv.top/docs/models/v1",
        )
        self.assertEqual(
            by_id["craft-rl-v1"]["tos_key"],
            "releases/icexiv-craft/model-v1/craft-rl-v1.icxv",
        )
        v1_urls = man_by_id["craft-rl-v1"]["urls"]
        self.assertEqual(
            v1_urls["cn_cdn"],
            "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv",
        )
        self.assertEqual(
            v1_urls["github_release"],
            "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv",
        )

        self.assertEqual(by_id["craft-rl-v1-1231"]["filename"], "craft-rl-v1-1231.icxv")
        self.assertEqual(man_by_id["craft-rl-v1-1231"]["version"], "v1-1231")
        self.assertEqual(man_by_id["craft-rl-v1-1231"]["format"], "icxv")
        self.assertEqual(man_by_id["craft-rl-v1-1231"]["abi_version"], 1)
        self.assertEqual(
            man_by_id["craft-rl-v1-1231"]["notes_url"],
            "https://craft.icexiv.top/docs/models/v1#v1-1231",
        )
        self.assertEqual(
            by_id["craft-rl-v1-1231"]["tos_key"],
            "releases/icexiv-craft/model-v1-1231/craft-rl-v1-1231.icxv",
        )
        v1_1231_urls = man_by_id["craft-rl-v1-1231"]["urls"]
        self.assertEqual(
            v1_1231_urls["cn_cdn"],
            "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1231/craft-rl-v1-1231.icxv",
        )
        self.assertEqual(
            v1_1231_urls["github_release"],
            "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1231/craft-rl-v1-1231.icxv",
        )

        self.assertEqual(by_id["craft-rl-v2"]["filename"], "craft-rl-v2.icxv")
        self.assertEqual(man_by_id["craft-rl-v2"]["version"], "v2")
        self.assertEqual(man_by_id["craft-rl-v2"]["format"], "icxv")
        self.assertEqual(man_by_id["craft-rl-v2"]["abi_version"], 2)
        self.assertEqual(man_by_id["craft-rl-v2"]["min_app_version"], "0.2.0")
        self.assertEqual(
            man_by_id["craft-rl-v2"]["notes_url"],
            "https://craft.icexiv.top/docs/models/v2",
        )
        self.assertEqual(
            by_id["craft-rl-v2"]["tos_key"],
            "releases/icexiv-craft/model-v2/craft-rl-v2.icxv",
        )
        v2_urls = man_by_id["craft-rl-v2"]["urls"]
        self.assertEqual(
            v2_urls["cn_cdn"],
            "https://cdn.icexiv.top/releases/icexiv-craft/model-v2/craft-rl-v2.icxv",
        )
        self.assertEqual(
            v2_urls["github_release"],
            "https://github.com/icexiv/icexiv-craft/releases/download/model-v2/craft-rl-v2.icxv",
        )

        self.assertEqual(by_id["craft-rl-v2-0102"]["filename"], "craft-rl-v2-0102.icxv")
        self.assertEqual(man_by_id["craft-rl-v2-0102"]["version"], "v2-0102")
        self.assertEqual(man_by_id["craft-rl-v2-0102"]["format"], "icxv")
        self.assertEqual(man_by_id["craft-rl-v2-0102"]["abi_version"], 2)
        self.assertEqual(man_by_id["craft-rl-v2-0102"]["min_app_version"], "0.2.0")
        self.assertEqual(
            man_by_id["craft-rl-v2-0102"]["notes_url"],
            "https://craft.icexiv.top/docs/models/v2#v2-0102",
        )
        self.assertEqual(
            by_id["craft-rl-v2-0102"]["tos_key"],
            "releases/icexiv-craft/model-v2-0102/craft-rl-v2-0102.icxv",
        )
        v2_0102_urls = man_by_id["craft-rl-v2-0102"]["urls"]
        self.assertEqual(
            v2_0102_urls["cn_cdn"],
            "https://cdn.icexiv.top/releases/icexiv-craft/model-v2-0102/craft-rl-v2-0102.icxv",
        )
        self.assertEqual(
            v2_0102_urls["github_release"],
            "https://github.com/icexiv/icexiv-craft/releases/download/model-v2-0102/craft-rl-v2-0102.icxv",
        )

    def test_dual_arch_icxv_inspection_model_a_and_model_b(self) -> None:
        # Model A: PreLnSilu, FP16, no FiLM, scalar (num_value_logits=8)
        raw_a = make_synthetic_icxv_v1(
            hidden_dim=192,
            ff_dim=192,
            num_blocks=3,
            weight_dtype=publish_models.WEIGHT_DTYPE_FP16,
            backbone_id=publish_models.BACKBONE_PRELN_SILU,
            value_logits=8,
            has_film=False,
        )
        hdr_a = publish_models.inspect_icxv_bytes(raw_a)
        self.assertEqual(hdr_a.abi_version, 1)
        self.assertEqual(hdr_a.value_heads, 8)
        self.assertFalse(hdr_a.has_film)
        self.assertEqual(hdr_a.param_count, 257_518)

        # Model B: PreLnSwiGlu, FP16, FiLM, HL-Gauss (num_value_logits=38)
        raw_b = make_synthetic_icxv_v1(
            hidden_dim=64,
            ff_dim=96,
            num_blocks=2,
            weight_dtype=publish_models.WEIGHT_DTYPE_FP16,
            backbone_id=publish_models.BACKBONE_PRELN_SWIGLU,
            value_logits=38,
            has_film=True,
        )
        hdr_b = publish_models.inspect_icxv_bytes(raw_b)
        self.assertEqual(hdr_b.abi_version, 1)
        self.assertEqual(hdr_b.value_heads, 38)
        self.assertTrue(hdr_b.has_film)

    def test_stage_dist_exact_tag_match_and_date_hotfix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, bin_bytes = make_synthetic_workspace(
                root, version="v1-1230", release_tag="model-v1-1230"
            )
            manifest, _reg, records = publish_models.validate_manifest_and_weights(
                root, reg_path, manifest_path
            )
            dist_dir = root / "dist"
            out_manifest = publish_models.stage_dist(
                manifest, records, dist_dir, release_tag="model-v1-1230"
            )
            self.assertTrue(out_manifest.is_file())
            staged = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(staged["models"]), 1)
            m = staged["models"][0]
            staged_icxv = dist_dir / m["filename"]
            self.assertTrue(staged_icxv.is_file())
            self.assertEqual(
                hashlib.sha256(staged_icxv.read_bytes()).hexdigest(),
                hashlib.sha256(bin_bytes).hexdigest(),
            )
            self.assertEqual(
                m["urls"]["cn_cdn"],
                f"https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1230/{m['filename']}",
            )
            self.assertEqual(
                m["urls"]["github_release"],
                f"https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1230/{m['filename']}",
            )

    def test_default_tos_endpoint_uses_s3_compatible_host(self) -> None:
        self.assertEqual(
            publish_models.DEFAULT_TOS_ENDPOINT,
            "https://tos-s3-cn-beijing.volces.com",
        )

    def test_model_version_ordering_and_release_tag_validation(self) -> None:
        ordered = ["v1", "v1-1228", "v1-1230", "v1.1", "v1.1-0115", "v1.2", "v1.10", "v2"]
        parsed = [publish_models.parse_model_version(v) for v in ordered]
        keys = [p.sort_key() for p in parsed]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(ordered))
        for raw, p in zip(ordered, parsed):
            self.assertEqual(str(p), raw)
            self.assertEqual(p.release_tag(), f"model-{raw}")
            self.assertEqual(publish_models.model_version_from_release_tag(f"model-{raw}"), raw)

        for invalid in (
            "1.0.0",
            "v0",
            "v01",
            "v1.0",
            "v1.0-1230",
            "v1.01",
            "v1.0.0",
            "models-v1",
            "model-v1",
            "rl-v1",
            "v1-1301",
            "v1-0230",
            "v1-0431",
            "v1-0010",
            "v1-0100",
        ):
            with self.assertRaises(ValueError, msg=f"should reject {invalid!r}"):
                publish_models.validate_model_version(invalid)
        for bad_tag in (
            "v1",
            "v0.1.0",
            "dev-build",
            "rl-v1",
            "model-",
            "model-v0",
            "model-v1.0",
            "model-v1.0.0",
            "model-v1-0230",
            "model-v1-1301",
        ):
            with self.assertRaises(ValueError, msg=f"should reject {bad_tag!r}"):
                publish_models.validate_model_release_tag(bad_tag)

    def test_reject_asymmetric_cdn_url_and_mismatched_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, _bin = make_synthetic_workspace(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["models"][0]["urls"]["cn_cdn"] = (
                "https://cdn.icexiv.top/releases/icexiv-craft/model-v9/craft-rl-v1.icxv"
            )
            bad_manifest = root / "bad_manifest.json"
            bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "1:1"):
                publish_models.validate_manifest_and_weights(root, reg_path, bad_manifest)

    def test_reject_tag_mismatch_with_version_including_mmdd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, _bin = make_synthetic_workspace(root, version="v1")
            manifest, _reg, records = publish_models.validate_manifest_and_weights(
                root, reg_path, manifest_path
            )
            dist_dir = root / "dist"
            with self.assertRaisesRegex(ValueError, "must strictly equal model-v1"):
                publish_models.stage_dist(manifest, records, dist_dir, release_tag="model-v1-1230")
            with self.assertRaisesRegex(ValueError, "must strictly equal model-v1"):
                publish_models.stage_dist(manifest, records, dist_dir, release_tag="model-v2")

    def test_reject_major_ne_abi_and_legacy_expv_magic(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid ICXV magic"):
            publish_models.inspect_icxv_bytes(b"EXPV" + b"\x00" * 120)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, _bin = make_synthetic_workspace(root, version="v1")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["models"][0]["version"] = "v2"
            bad_manifest = root / "bad_ver.json"
            bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "version major v2 != abi_version 1"):
                publish_models.validate_manifest_and_weights(root, reg_path, bad_manifest)

    def test_reject_corrupted_icxv_checksums(self) -> None:
        raw = bytearray(make_synthetic_icxv_v1())
        raw[100] ^= 0xFF
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            publish_models.inspect_icxv_bytes(bytes(raw))

        # Corrupt only trailer SHA-256 while keeping FNV-1a valid
        raw2 = bytearray(make_synthetic_icxv_v1())
        raw2[-1] ^= 0x01
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            publish_models.inspect_icxv_bytes(bytes(raw2))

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
            self.assertIn("craft-rl-v1.icxv", out)

    def _make_multi_model_workspace(self, root: Path) -> tuple[Path, Path, bytes, bytes]:
        bin_v1 = make_synthetic_icxv_v1(hidden_dim=16, ff_dim=16, num_blocks=1)
        bin_1228 = make_synthetic_icxv_v1(hidden_dim=24, ff_dim=24, num_blocks=1)
        hdr_v1 = publish_models.inspect_icxv_bytes(bin_v1)
        hdr_1228 = publish_models.inspect_icxv_bytes(bin_1228)

        models_dir = root / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        reg_path = models_dir / "registry.toml"
        reg_path.write_text(
            """schema_version = 1
release_tag = "model-v1-1228"
generated_at = "2026-12-28T12:00:00Z"

[base_mirrors]
cn_cdn = "https://cdn.icexiv.top/releases/icexiv-craft"
github_release = "https://github.com/icexiv/icexiv-craft/releases/download"

[[models]]
id = "craft-rl-v1"
version = "v1"
display_name = "Synthetic Craft RL v1"
summary = "Historical baseline checkpoint"
released_at = "2026-12-27T21:35:00Z"
source_path = "artifacts/v1/craft-rl-v1.icxv"
published_filename = "craft-rl-v1.icxv"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.2.0"
deprecated = false
default = false

[models.benchmarks]
suite = "unit-v1"

[[models]]
id = "craft-rl-v1-1228"
version = "v1-1228"
display_name = "Synthetic Craft RL v1-1228"
summary = "Current hotfix checkpoint"
released_at = "2026-12-28T12:00:00Z"
source_path = "artifacts/v1/craft-rl-v1-1228.icxv"
published_filename = "craft-rl-v1-1228.icxv"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.2.0"
deprecated = false
default = true

[models.benchmarks]
suite = "unit-v1-1228"
""",
            encoding="utf-8",
        )

        caps = [
            "expert_puct",
            "unified_utility",
            "splendorous_175",
            "cosmic_steady_hand",
            "step_penalty_slider",
            "expected_steps",
            "auto_speed_mode",
        ]
        manifest = {
            "schema_version": 1,
            "generated_at": "2026-12-28T12:00:00Z",
            "base_mirrors": {
                "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft",
                "github_release": "https://github.com/icexiv/icexiv-craft/releases/download",
            },
            "default_model_id": "craft-rl-v1-1228",
            "models": [
                {
                    "id": "craft-rl-v1",
                    "version": "v1",
                    "display_name": "Synthetic Craft RL v1",
                    "summary": "Historical baseline checkpoint",
                    "released_at": "2026-12-27T21:35:00Z",
                    "abi_version": hdr_v1.abi_version,
                    "format": "icxv",
                    "arch": {
                        "feature_dim": hdr_v1.feature_dim,
                        "hidden_dim": hdr_v1.hidden_dim,
                        "num_res_blocks": hdr_v1.num_res_blocks,
                        "action_dim": hdr_v1.action_dim,
                        "value_heads": hdr_v1.value_heads,
                        "param_count": hdr_v1.param_count,
                    },
                    "capabilities": caps,
                    "sha256": hdr_v1.sha256,
                    "fnv1a_64": hdr_v1.fnv1a_64,
                    "size_bytes": hdr_v1.size_bytes,
                    "filename": "craft-rl-v1.icxv",
                    "urls": {
                        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv",
                        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv",
                    },
                    "benchmarks": {"suite": "unit-v1"},
                    "min_app_version": "0.2.0",
                    "deprecated": False,
                },
                {
                    "id": "craft-rl-v1-1228",
                    "version": "v1-1228",
                    "display_name": "Synthetic Craft RL v1-1228",
                    "summary": "Current hotfix checkpoint",
                    "released_at": "2026-12-28T12:00:00Z",
                    "abi_version": hdr_1228.abi_version,
                    "format": "icxv",
                    "arch": {
                        "feature_dim": hdr_1228.feature_dim,
                        "hidden_dim": hdr_1228.hidden_dim,
                        "num_res_blocks": hdr_1228.num_res_blocks,
                        "action_dim": hdr_1228.action_dim,
                        "value_heads": hdr_1228.value_heads,
                        "param_count": hdr_1228.param_count,
                    },
                    "capabilities": caps,
                    "sha256": hdr_1228.sha256,
                    "fnv1a_64": hdr_1228.fnv1a_64,
                    "size_bytes": hdr_1228.size_bytes,
                    "filename": "craft-rl-v1-1228.icxv",
                    "urls": {
                        "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1228/craft-rl-v1-1228.icxv",
                        "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1228/craft-rl-v1-1228.icxv",
                    },
                    "benchmarks": {"suite": "unit-v1-1228"},
                    "min_app_version": "0.2.0",
                    "deprecated": False,
                },
            ],
        }
        manifest_path = models_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return reg_path, manifest_path, bin_v1, bin_1228

    def test_multi_model_coexistence_stage_only_current_tag_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, _bin_v1, bin_1228 = self._make_multi_model_workspace(root)
            staged_weights = root / "staged-weights"
            staged_weights.mkdir()
            (staged_weights / "craft-rl-v1-1228.icxv").write_bytes(bin_1228)

            manifest, _reg, records = publish_models.validate_manifest_and_weights(
                root,
                reg_path,
                manifest_path,
                weights_dir=staged_weights,
                target_tag="model-v1-1228",
            )
            self.assertEqual(len(records), 2)

            dist_dir = root / "dist"
            out_manifest = publish_models.stage_dist(
                manifest, records, dist_dir, release_tag="model-v1-1228"
            )
            self.assertEqual(
                sorted(p.name for p in dist_dir.iterdir()),
                ["craft-rl-v1-1228.icxv", "manifest.json"],
            )
            self.assertEqual(
                hashlib.sha256((dist_dir / "craft-rl-v1-1228.icxv").read_bytes()).hexdigest(),
                hashlib.sha256(bin_1228).hexdigest(),
            )

            staged = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(len(staged["models"]), 2)
            by_id = {m["id"]: m for m in staged["models"]}
            self.assertEqual(
                by_id["craft-rl-v1"]["urls"]["cn_cdn"],
                "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv",
            )
            self.assertEqual(
                by_id["craft-rl-v1"]["urls"]["github_release"],
                "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv",
            )
            self.assertEqual(
                by_id["craft-rl-v1-1228"]["urls"]["cn_cdn"],
                "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1228/craft-rl-v1-1228.icxv",
            )
            self.assertEqual(
                by_id["craft-rl-v1-1228"]["urls"]["github_release"],
                "https://github.com/icexiv/icexiv-craft/releases/download/model-v1-1228/craft-rl-v1-1228.icxv",
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                publish_models.print_publish_plan(
                    records,
                    dist_dir,
                    "model-v1-1228",
                    publish_models.DEFAULT_DEPLOY_HOST,
                    "run-42",
                    dry_run=True,
                )
            out = buf.getvalue()
            self.assertIn("[retained historical: model-v1]", out)
            self.assertIn("s3://icexiv/releases/icexiv-craft/model-v1/craft-rl-v1.icxv", out)
            self.assertIn(
                "s3://icexiv/releases/icexiv-craft/model-v1-1228/craft-rl-v1-1228.icxv", out
            )

    def test_multi_model_coexistence_rejects_unmatched_tag_and_stale_historical_weight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg_path, manifest_path, bin_v1, bin_1228 = self._make_multi_model_workspace(root)
            staged_weights = root / "staged-weights"
            staged_weights.mkdir()
            (staged_weights / "craft-rl-v1-1228.icxv").write_bytes(bin_1228)

            # Unmatched --tag must fail in validate_manifest_and_weights
            with self.assertRaisesRegex(ValueError, "no model entry matches --tag"):
                publish_models.validate_manifest_and_weights(
                    root,
                    reg_path,
                    manifest_path,
                    weights_dir=staged_weights,
                    target_tag="model-v1-1230",
                )

            # Unmatched --tag must also fail in stage_dist
            manifest, _reg, records = publish_models.validate_manifest_and_weights(
                root,
                reg_path,
                manifest_path,
                weights_dir=staged_weights,
                target_tag="model-v1-1228",
            )
            with self.assertRaisesRegex(ValueError, "must strictly match at least one model-\\* entry"):
                publish_models.stage_dist(
                    manifest, records, root / "dist", release_tag="model-v1-1230"
                )

            # Historical metadata tampering must still fail under target_tag filtering
            tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
            tampered["models"][0]["urls"]["cn_cdn"] = (
                "https://cdn.icexiv.top/releases/icexiv-craft/model-v1-1228/craft-rl-v1.icxv"
            )
            bad_manifest = root / "bad_hist_manifest.json"
            bad_manifest.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "1:1"):
                publish_models.validate_manifest_and_weights(
                    root,
                    reg_path,
                    bad_manifest,
                    weights_dir=staged_weights,
                    target_tag="model-v1-1228",
                )

            # Mixing historical .icxv into staged-weights must be rejected to prevent contamination
            (staged_weights / "craft-rl-v1.icxv").write_bytes(bin_v1)
            with self.assertRaisesRegex(ValueError, "historical weight file"):
                publish_models.validate_manifest_and_weights(
                    root,
                    reg_path,
                    manifest_path,
                    weights_dir=staged_weights,
                    target_tag="model-v1-1228",
                )

    def test_icxv_abi_v2_inspection_capabilities_and_staging(self) -> None:
        raw_v2 = make_synthetic_icxv_v2()
        hdr = publish_models.inspect_icxv_bytes(raw_v2)
        self.assertEqual(hdr.abi_version, 2)
        self.assertEqual(hdr.backbone_id, publish_models.BACKBONE_HYBRID_AFTERSTATE_NNUE)
        self.assertEqual(hdr.feature_dim, 296)
        self.assertEqual(hdr.hidden_dim, 256)
        self.assertEqual(hdr.num_res_blocks, 0)
        self.assertEqual(hdr.action_dim, 38)
        self.assertEqual(hdr.value_heads, 2)
        self.assertEqual(hdr.param_count, 125_867)

        caps = [
            "expert_puct",
            "unified_utility",
            "splendorous_175",
            "cosmic_steady_hand",
            "step_penalty_slider",
            "expected_steps",
            "auto_speed_mode",
        ]
        publish_models.validate_capabilities("craft-rl-v2", caps, hdr)
        publish_models.validate_capabilities("craft-rl-v2", caps + ["hybrid_mcts"], hdr)

        # Corrupted checksum must fail for abi=2 as well
        bad_v2 = bytearray(raw_v2)
        bad_v2[128] ^= 0xAA
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            publish_models.inspect_icxv_bytes(bytes(bad_v2))

        # Full workspace validation + staging for model-v2 coexisting with historical v1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_v1 = make_synthetic_icxv_v1(hidden_dim=16, ff_dim=16, num_blocks=1)
            hdr_v1 = publish_models.inspect_icxv_bytes(bin_v1)

            models_dir = root / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            staged_weights = root / "staged-v2"
            staged_weights.mkdir()
            (staged_weights / "craft-rl-v2.icxv").write_bytes(raw_v2)

            reg_path = models_dir / "registry.toml"
            reg_path.write_text(
                """schema_version = 1
release_tag = "model-v2"
generated_at = "2027-01-02T00:00:00Z"

[base_mirrors]
cn_cdn = "https://cdn.icexiv.top/releases/icexiv-craft"
github_release = "https://github.com/icexiv/icexiv-craft/releases/download"

[[models]]
id = "craft-rl-v1"
version = "v1"
display_name = "Synthetic Craft RL v1"
summary = "Historical v1"
released_at = "2026-12-27T21:35:00Z"
source_path = "artifacts/v1/craft-rl-v1.icxv"
published_filename = "craft-rl-v1.icxv"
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
default = false

[models.benchmarks]
suite = "unit-v1"

[[models]]
id = "craft-rl-v2"
version = "v2"
display_name = "Craft RL v2 (Route4 V_as+PiTiny · ICXV v2 FP16 · 38 动作)"
summary = "Synthetic v2"
notes_url = "https://craft.icexiv.top/docs/models/v2"
released_at = "2027-01-02T00:00:00Z"
source_path = "artifacts/v2/craft-rl-v2.icxv"
published_filename = "craft-rl-v2.icxv"
capabilities = [
  "expert_puct",
  "unified_utility",
  "splendorous_175",
  "cosmic_steady_hand",
  "step_penalty_slider",
  "expected_steps",
  "auto_speed_mode",
]
min_app_version = "0.2.0"
deprecated = false
default = true

[models.benchmarks]
suite = "unit-v2"
pure_latency_us = 1.03
""",
                encoding="utf-8",
            )
            manifest = {
                "schema_version": 1,
                "generated_at": "2027-01-02T00:00:00Z",
                "base_mirrors": {
                    "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft",
                    "github_release": "https://github.com/icexiv/icexiv-craft/releases/download",
                },
                "default_model_id": "craft-rl-v2",
                "models": [
                    {
                        "id": "craft-rl-v1",
                        "version": "v1",
                        "display_name": "Synthetic Craft RL v1",
                        "summary": "Historical v1",
                        "released_at": "2026-12-27T21:35:00Z",
                        "abi_version": 1,
                        "format": "icxv",
                        "arch": {
                            "feature_dim": hdr_v1.feature_dim,
                            "hidden_dim": hdr_v1.hidden_dim,
                            "num_res_blocks": hdr_v1.num_res_blocks,
                            "action_dim": hdr_v1.action_dim,
                            "value_heads": hdr_v1.value_heads,
                            "param_count": hdr_v1.param_count,
                        },
                        "capabilities": caps,
                        "sha256": hdr_v1.sha256,
                        "fnv1a_64": hdr_v1.fnv1a_64,
                        "size_bytes": hdr_v1.size_bytes,
                        "filename": "craft-rl-v1.icxv",
                        "urls": {
                            "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v1/craft-rl-v1.icxv",
                            "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v1/craft-rl-v1.icxv",
                        },
                        "benchmarks": {"suite": "unit-v1"},
                        "min_app_version": "0.1.0",
                        "deprecated": False,
                    },
                    {
                        "id": "craft-rl-v2",
                        "version": "v2",
                        "display_name": "Craft RL v2 (Route4 V_as+PiTiny · ICXV v2 FP16 · 38 动作)",
                        "summary": "Synthetic v2",
                        "notes_url": "https://craft.icexiv.top/docs/models/v2",
                        "released_at": "2027-01-02T00:00:00Z",
                        "abi_version": 2,
                        "format": "icxv",
                        "arch": {
                            "feature_dim": 296,
                            "hidden_dim": 256,
                            "num_res_blocks": 0,
                            "action_dim": 38,
                            "value_heads": 2,
                            "param_count": 125_867,
                        },
                        "capabilities": caps,
                        "sha256": hdr.sha256,
                        "fnv1a_64": hdr.fnv1a_64,
                        "size_bytes": hdr.size_bytes,
                        "filename": "craft-rl-v2.icxv",
                        "urls": {
                            "cn_cdn": "https://cdn.icexiv.top/releases/icexiv-craft/model-v2/craft-rl-v2.icxv",
                            "github_release": "https://github.com/icexiv/icexiv-craft/releases/download/model-v2/craft-rl-v2.icxv",
                        },
                        "benchmarks": {"suite": "unit-v2", "pure_latency_us": 1.03},
                        "min_app_version": "0.2.0",
                        "deprecated": False,
                    },
                ],
            }
            manifest_path = models_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            man_out, _reg_out, records = publish_models.validate_manifest_and_weights(
                root,
                reg_path,
                manifest_path,
                weights_dir=staged_weights,
                target_tag="model-v2",
            )
            self.assertEqual(len(records), 2)
            dist_dir = root / "dist"
            publish_models.stage_dist(man_out, records, dist_dir, release_tag="model-v2")
            self.assertEqual(
                sorted(p.name for p in dist_dir.iterdir()),
                ["craft-rl-v2.icxv", "manifest.json"],
            )


if __name__ == "__main__":
    unittest.main()
