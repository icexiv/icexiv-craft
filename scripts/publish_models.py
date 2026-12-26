#!/usr/bin/env python3
"""Validate EXPV weights & 1:1 symmetric manifest.json (model-* tags), stage dist/, and preview TOS/deploy plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import struct
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

MANIFEST_SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 256 * 1024
EXPV_MAGIC = b"EXPV"
DEFAULT_DEPLOY_HOST = "deploy@icexiv.top"
DEFAULT_TOS_BUCKET = "icexiv"
DEFAULT_TOS_ENDPOINT = "https://tos-s3-cn-beijing.volces.com"
DEFAULT_REPO_NAME = "icexiv-craft"
DEFAULT_MANIFEST_NAME = "icexiv-craft-rl"
MODEL_RELEASE_TAG_PREFIX = "model-"

MODEL_VERSION_RE = re.compile(
    r"^v[1-9][0-9]*(?:\.[1-9][0-9]*)?(?:-(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01]))?$"
)
MAX_DAYS_BY_MONTH = {
    1: 31,
    2: 29,
    3: 31,
    4: 30,
    5: 31,
    6: 30,
    7: 31,
    8: 31,
    9: 30,
    10: 31,
    11: 30,
    12: 31,
}


def validate_model_version(value: str, label: str = "version") -> None:
    if not isinstance(value, str):
        raise ValueError(f"invalid {label} {value!r}: expected v<major>[.<minor>][-MMDD]")
    match = MODEL_VERSION_RE.match(value)
    if not match:
        raise ValueError(
            f"invalid {label} {value!r}: expected v<major>[.<minor>][-MMDD] (e.g. v1, v1.1, v1-1226)"
        )
    mm, dd = match.group(1), match.group(2)
    if mm is not None and dd is not None:
        if int(dd) > MAX_DAYS_BY_MONTH[int(mm)]:
            raise ValueError(f"invalid {label} {value!r}: invalid calendar date {mm}{dd}")


def model_version_from_release_tag(tag: str, label: str = "release_tag") -> str:
    if not isinstance(tag, str) or not tag.startswith(MODEL_RELEASE_TAG_PREFIX):
        raise ValueError(
            f"invalid {label} {tag!r}: expected {MODEL_RELEASE_TAG_PREFIX}v<major>[.<minor>][-MMDD] "
            "(e.g. model-v1, model-v1.1, model-v1-1226)"
        )
    version = tag[len(MODEL_RELEASE_TAG_PREFIX) :]
    validate_model_version(version, label=label)
    return version


def validate_model_release_tag(tag: str, label: str = "release_tag") -> None:
    model_version_from_release_tag(tag, label=label)


VALID_ABI_SPECS = {
    1: (56, 34, 3),
    2: (60, 34, 3),
    3: (62, 34, 3),
    4: (63, 35, 3),
    5: (64, 35, 4),
}

CAPABILITY_RULES = {
    "expert_puct": (1, 56, 34, 3),
    "unified_utility": (2, 60, 34, 3),
    "splendorous_175": (3, 62, 34, 3),
    "cosmic_steady_hand": (4, 63, 35, 3),
    "step_penalty_slider": (5, 64, 35, 4),
    "expected_steps": (5, 64, 35, 4),
    "auto_speed_mode": (5, 64, 35, 4),
}


@dataclass(frozen=True)
class ExpvHeader:
    abi_version: int
    feature_dim: int
    hidden_dim: int
    num_res_blocks: int
    action_dim: int
    value_heads: int
    param_count: int
    size_bytes: int
    fnv1a_64: str
    sha256: str


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 0x0100000001B3) & mask
    return h


def expected_param_count(
    feature_dim: int,
    hidden_dim: int,
    num_res_blocks: int,
    action_dim: int,
    value_heads: int,
) -> int:
    stem_linear = feature_dim * hidden_dim + hidden_dim
    stem_ln = 2 * hidden_dim
    res_block = 2 * (hidden_dim * hidden_dim + hidden_dim) + 4 * hidden_dim
    head_ln = 2 * hidden_dim
    policy_head = hidden_dim * action_dim + action_dim
    value_head = hidden_dim * value_heads + value_heads
    return (
        stem_linear
        + stem_ln
        + num_res_blocks * res_block
        + head_ln
        + policy_head
        + value_head
    )


def inspect_expv_bytes(data: bytes) -> ExpvHeader:
    if len(data) < 40:
        raise ValueError("EXPV binary truncated (< 40 bytes)")
    payload = data[:-8]
    (recorded_crc,) = struct.unpack("<Q", data[-8:])
    actual_crc = fnv1a_64(payload)
    if recorded_crc != actual_crc:
        raise ValueError(
            f"EXPV FNV-1a 64 checksum mismatch: recorded {recorded_crc:016x} != actual {actual_crc:016x}"
        )
    if payload[:4] != EXPV_MAGIC:
        raise ValueError(f"invalid EXPV magic {payload[:4]!r}")

    abi_version, feature_dim, hidden_dim, num_res_blocks, action_dim, value_heads, csv_len = (
        struct.unpack("<7I", payload[4:32])
    )
    expected_spec = VALID_ABI_SPECS.get(abi_version)
    if expected_spec != (feature_dim, action_dim, value_heads):
        raise ValueError(
            f"unsupported EXPV tuple (abi={abi_version}, f={feature_dim}, a={action_dim}, vh={value_heads})"
        )
    if hidden_dim == 0 or hidden_dim > 256:
        raise ValueError(f"unsupported hidden_dim={hidden_dim}")

    csv_start = 32
    csv_end = csv_start + csv_len
    if csv_end > len(payload):
        raise ValueError("unexpected EOF in EXPV action CSV header")
    action_csv = payload[csv_start:csv_end].decode("utf-8")
    action_names = action_csv.split(",") if action_csv else []
    if len(action_names) != action_dim:
        raise ValueError(
            f"action CSV count {len(action_names)} != action_dim {action_dim}"
        )

    param_count = expected_param_count(
        feature_dim, hidden_dim, num_res_blocks, action_dim, value_heads
    )
    expected_payload_bytes = param_count * 4
    actual_payload_bytes = len(payload) - csv_end
    if actual_payload_bytes != expected_payload_bytes:
        raise ValueError(
            f"EXPV parameter payload mismatch: got {actual_payload_bytes}B, expected {expected_payload_bytes}B"
        )

    return ExpvHeader(
        abi_version=abi_version,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        num_res_blocks=num_res_blocks,
        action_dim=action_dim,
        value_heads=value_heads,
        param_count=param_count,
        size_bytes=len(data),
        fnv1a_64=f"{actual_crc:016x}",
        sha256=hashlib.sha256(data).hexdigest(),
    )


def validate_capabilities(model_id: str, capabilities: list[str], header: ExpvHeader) -> None:
    if not capabilities:
        raise ValueError(f"model {model_id!r}: capabilities must not be empty")
    seen: set[str] = set()
    for cap in capabilities:
        if cap in seen:
            raise ValueError(f"model {model_id!r}: duplicate capability {cap!r}")
        seen.add(cap)
        rule = CAPABILITY_RULES.get(cap)
        if rule is None:
            raise ValueError(f"model {model_id!r}: unknown capability {cap!r}")
        min_abi, min_f, min_a, min_vh = rule
        if (
            header.abi_version < min_abi
            or header.feature_dim < min_f
            or header.action_dim < min_a
            or header.value_heads < min_vh
        ):
            raise ValueError(
                f"model {model_id!r}: capability {cap!r} requires abi>={min_abi}, f>={min_f}, a>={min_a}, vh>={min_vh}, "
                f"but binary has abi={header.abi_version}, f={header.feature_dim}, a={header.action_dim}, vh={header.value_heads}"
            )
    if "expert_puct" not in seen:
        raise ValueError(f"model {model_id!r}: missing base capability 'expert_puct'")


def validate_manifest_and_weights(
    repo_root: Path,
    registry_path: Path,
    manifest_path: Path,
    *,
    weights_dir: Path | None = None,
    verify_weights: bool = True,
) -> tuple[dict, dict, list[dict]]:
    raw_manifest = manifest_path.read_bytes()
    if len(raw_manifest) > MAX_MANIFEST_BYTES:
        raise ValueError(
            f"manifest {manifest_path} is {len(raw_manifest)} bytes (> {MAX_MANIFEST_BYTES})"
        )
    manifest = json.loads(raw_manifest.decode("utf-8"))
    registry = tomllib.loads(registry_path.read_text(encoding="utf-8"))

    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"unexpected schema_version: {manifest.get('schema_version')!r}")
    validate_model_release_tag(registry.get("release_tag", ""), label="registry release_tag")

    mirrors = manifest.get("base_mirrors", {})
    for k in ("cn_cdn", "github_release"):
        val = mirrors.get(k, "")
        if not isinstance(val, str) or not val.startswith("https://"):
            raise ValueError(f"base_mirrors.{k} must be an https:// URL, got {val!r}")
    reg_mirrors = registry.get("base_mirrors", {})
    if mirrors != reg_mirrors:
        raise ValueError(
            f"base_mirrors mismatch: manifest={mirrors!r} vs registry={reg_mirrors!r}"
        )

    reg_models = registry.get("models", [])
    man_models = manifest.get("models", [])
    if len(reg_models) != len(man_models):
        raise ValueError(
            f"model count mismatch: manifest={len(man_models)} vs registry={len(reg_models)}"
        )

    man_by_id = {}
    for entry in man_models:
        mid = entry["id"]
        if mid in man_by_id:
            raise ValueError(f"duplicate model id in manifest: {mid!r}")
        man_by_id[mid] = entry

    default_id = manifest.get("default_model_id")
    if default_id not in man_by_id or man_by_id[default_id].get("deprecated"):
        raise ValueError(f"invalid default_model_id: {default_id!r}")

    cn_prefix = mirrors["cn_cdn"].rstrip("/") + "/"
    gh_prefix = mirrors["github_release"].rstrip("/") + "/"

    records = []
    seen_filenames: set[str] = set()
    for reg in reg_models:
        mid = reg["id"]
        entry = man_by_id.get(mid)
        if entry is None:
            raise ValueError(f"registry model {mid!r} missing from manifest")
        validate_model_version(entry.get("version", ""), label=f"model {mid!r} version")
        if entry.get("version") != reg.get("version"):
            raise ValueError(
                f"model {mid!r}: version mismatch manifest={entry.get('version')!r} vs registry={reg.get('version')!r}"
            )
        filename = entry["filename"]
        if filename != reg["published_filename"] or not filename.endswith(".bin") or "/" in filename:
            raise ValueError(f"model {mid!r}: invalid filename {filename!r}")
        if filename in seen_filenames:
            raise ValueError(f"duplicate published filename: {filename!r}")
        seen_filenames.add(filename)

        if entry["capabilities"] != reg["capabilities"]:
            raise ValueError(f"model {mid!r}: capabilities mismatch between manifest and registry")

        if weights_dir is not None:
            source_path = weights_dir / filename
        else:
            source_path = Path(reg["source_path"])
            if not source_path.is_absolute():
                source_path = repo_root / source_path

        if verify_weights:
            data = source_path.read_bytes()
            header = inspect_expv_bytes(data)
            validate_capabilities(mid, entry["capabilities"], header)

            if entry["abi_version"] != header.abi_version:
                raise ValueError(
                    f"model {mid!r}: abi_version {entry['abi_version']} != binary {header.abi_version}"
                )
            expected_arch = {
                "feature_dim": header.feature_dim,
                "hidden_dim": header.hidden_dim,
                "num_res_blocks": header.num_res_blocks,
                "action_dim": header.action_dim,
                "value_heads": header.value_heads,
                "param_count": header.param_count,
            }
            if entry["arch"] != expected_arch:
                raise ValueError(f"model {mid!r}: arch mismatch {entry['arch']} != {expected_arch}")
            if entry["size_bytes"] != header.size_bytes:
                raise ValueError(
                    f"model {mid!r}: size_bytes {entry['size_bytes']} != binary {header.size_bytes}"
                )
            if entry["sha256"] != header.sha256:
                raise ValueError(
                    f"model {mid!r}: sha256 {entry['sha256']} != binary {header.sha256}"
                )
            if entry.get("fnv1a_64") != header.fnv1a_64:
                raise ValueError(
                    f"model {mid!r}: fnv1a_64 {entry.get('fnv1a_64')} != binary {header.fnv1a_64}"
                )

        urls = entry["urls"]
        cn_url = urls.get("cn_cdn", "")
        gh_url = urls.get("github_release", "")
        if not cn_url.startswith(cn_prefix):
            raise ValueError(f"model {mid!r}: invalid cn_cdn URL {cn_url!r}")
        if not gh_url.startswith(gh_prefix):
            raise ValueError(f"model {mid!r}: invalid github_release URL {gh_url!r}")

        cn_rel = cn_url[len(cn_prefix) :]
        gh_rel = gh_url[len(gh_prefix) :]
        if (
            cn_rel != gh_rel
            or cn_rel.count("/") != 1
            or not cn_rel.endswith("/" + filename)
        ):
            raise ValueError(
                f"model {mid!r}: urls.cn_cdn ({cn_url!r}) and urls.github_release ({gh_url!r}) must share an exact 1:1 <tag>/{filename} path"
            )
        tag = cn_rel.split("/", 1)[0]
        tag_version = model_version_from_release_tag(tag, label=f"model {mid!r} URL tag")
        if tag_version.split("-", 1)[0] != entry["version"].split("-", 1)[0]:
            raise ValueError(
                f"model {mid!r}: URL tag {tag!r} (version {tag_version!r}) conflicts with manifest version {entry['version']!r}"
            )

        records.append(
            {
                "id": mid,
                "source_path": source_path,
                "filename": filename,
                "abi_version": entry["abi_version"],
                "size_bytes": entry["size_bytes"],
                "sha256": entry["sha256"],
                "fnv1a_64": entry.get("fnv1a_64"),
                "tag": tag,
                "tos_key": f"releases/{DEFAULT_REPO_NAME}/{tag}/{filename}",
            }
        )

    return manifest, registry, records


def stage_dist(
    manifest: dict,
    records: list[dict],
    dist_dir: Path,
    release_tag: str | None,
) -> Path:
    dist_dir.mkdir(parents=True, exist_ok=True)
    for old in dist_dir.iterdir():
        if old.is_file() and (old.name.endswith(".bin") or old.name == "manifest.json"):
            old.unlink()

    staged_manifest = json.loads(json.dumps(manifest))
    cn_base = staged_manifest["base_mirrors"]["cn_cdn"].rstrip("/")
    gh_base = staged_manifest["base_mirrors"]["github_release"].rstrip("/")
    if release_tag:
        tag_version = model_version_from_release_tag(release_tag, label="release_tag")
        tag_base = tag_version.split("-", 1)[0]
        for entry in staged_manifest["models"]:
            entry_version = entry.get("version", "")
            entry_base = entry_version.split("-", 1)[0]
            if tag_base != entry_base:
                raise ValueError(
                    f"model {entry['id']!r}: --tag {release_tag!r} (version {tag_version!r}) conflicts with manifest version "
                    f"{entry_version!r} (update models/registry.toml and models/manifest.json first)"
                )
            if tag_version != entry_version:
                print(
                    f"warning: model {entry['id']!r}: --tag {release_tag!r} differs from manifest "
                    f"version {entry_version!r}; rewriting release URLs to tag {release_tag!r}",
                    file=sys.stderr,
                )
            fname = entry["filename"]
            entry["urls"]["cn_cdn"] = f"{cn_base}/{release_tag}/{fname}"
            entry["urls"]["github_release"] = f"{gh_base}/{release_tag}/{fname}"

    for rec in records:
        dst = dist_dir / rec["filename"]
        shutil.copy2(rec["source_path"], dst)
        copied_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        if copied_sha != rec["sha256"]:
            raise ValueError(f"post-copy SHA-256 mismatch for {dst}")

    out_manifest = dist_dir / "manifest.json"
    tmp_manifest = dist_dir / "manifest.json.tmp"
    encoded = json.dumps(staged_manifest, ensure_ascii=False, indent=2) + "\n"
    if len(encoded.encode("utf-8")) > MAX_MANIFEST_BYTES:
        raise ValueError("staged manifest.json exceeds 256 KiB limit")
    tmp_manifest.write_text(encoded, encoding="utf-8")
    tmp_manifest.replace(out_manifest)
    return out_manifest


def print_publish_plan(
    records: list[dict],
    dist_dir: Path,
    release_tag: str,
    deploy_host: str,
    run_id: str,
    dry_run: bool,
) -> None:
    mode = "DRY-RUN" if dry_run else "STAGED"
    print(f"=== {DEFAULT_REPO_NAME} RL model publish ({mode}) ===")
    print(f"Verified {len(records)} canonical EXPV checkpoints -> {dist_dir}/ (tag={release_tag})")
    for rec in records:
        tos_key = f"releases/{DEFAULT_REPO_NAME}/{release_tag}/{rec['filename']}"
        print(
            f"  - {rec['id']:<22} abi=v{rec['abi_version']} {rec['size_bytes']:>7}B "
            f"{rec['filename']:<19} sha256={rec['sha256'][:12]}... "
            f"tos=s3://{DEFAULT_TOS_BUCKET}/{tos_key}"
        )

    tmp_remote = f"{DEFAULT_MANIFEST_NAME}.json.{run_id}.tmp"
    manifest_src = dist_dir / "manifest.json"
    print("\n--- Org Reusable Workflow (CI) ---")
    print("uses: icexiv/.github/.github/workflows/mirror-release.yml@main")
    print("\n--- Equivalent S3-Compatible Volcengine TOS Upload ---")
    print("aws configure set default.s3.addressing_style virtual")
    print(
        f"aws s3 cp {shlex.quote(str(dist_dir))}/ "
        f"{shlex.quote(f's3://{DEFAULT_TOS_BUCKET}/releases/{DEFAULT_REPO_NAME}/{release_tag}/')} "
        f"--recursive --endpoint-url {shlex.quote(DEFAULT_TOS_ENDPOINT)} "
        "--cache-control 'public, max-age=31536000, immutable'"
    )
    print("\n--- Atomic Manifest Deploy Commands ---")
    print(
        f"rsync -t --chmod=F644 {shlex.quote(str(manifest_src))} "
        f"{shlex.quote(f'{deploy_host}:{tmp_remote}')}"
    )
    print(
        f"ssh {shlex.quote(deploy_host)} "
        f"{shlex.quote(f'publish-manifest {tmp_remote}')}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate EXPV checkpoints (model-* tags), stage dist/ release artifacts, and preview 1:1 TOS/deploy commands."
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--registry", type=Path, default=Path("models/registry.toml"))
    parser.add_argument("--manifest", type=Path, default=Path("models/manifest.json"))
    parser.add_argument("--weights-dir", type=Path, default=None, help="Optional directory containing published *.bin files")
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--tag", default=None, help="Override 1:1 model-* release tag in dist/manifest.json")
    parser.add_argument("--deploy-host", default=DEFAULT_DEPLOY_HOST)
    parser.add_argument("--run-id", default="manual")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest & weights, stage dist/ artifacts, and print TOS/deploy commands without network calls",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify manifest.json and EXPV weights without modifying dist/",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Verify manifest schema, registry alignment, model-* tags, and 1:1 URLs without reading local .bin weights",
    )
    args = parser.parse_args()

    repo_root = args.root.resolve()
    registry_path = args.registry if args.registry.is_absolute() else repo_root / args.registry
    manifest_path = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    dist_dir = args.dist if args.dist.is_absolute() else repo_root / args.dist
    weights_dir = None
    if args.weights_dir is not None:
        weights_dir = (
            args.weights_dir if args.weights_dir.is_absolute() else repo_root / args.weights_dir
        )

    manifest, registry, records = validate_manifest_and_weights(
        repo_root,
        registry_path,
        manifest_path,
        weights_dir=weights_dir,
        verify_weights=not args.metadata_only,
    )

    if args.verify_only or args.metadata_only:
        mode = "metadata-only" if args.metadata_only else "full-expv"
        print(
            f"OK: verified {manifest_path} ({len(records)} models, default={manifest['default_model_id']}, mode={mode})"
        )
        return 0

    effective_tag = args.tag or registry["release_tag"]
    stage_dist(manifest, records, dist_dir, args.tag)
    print_publish_plan(
        records, dist_dir, effective_tag, args.deploy_host, args.run_id, dry_run=args.dry_run
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
