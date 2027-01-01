#![forbid(unsafe_code)]

//! Model release registry loading, `manifest.json` generation, and strict disk/ICXV verification.
//!
//! Pure `ModelManifest` schema types, version/tag validation, and UTC timestamp sorting are
//! re-exported directly from [`craft_rl::manifest`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use craft_rl::{
    HybridV2Model, ICXV_ABI_VERSION_V1, ICXV_ABI_VERSION_V2, ICXV_MAGIC, IcxvCheckpoint,
    IcxvCheckpointV2, IcxvModel,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

pub use craft_rl::manifest::{
    BaseMirrors, CANONICAL_FORMAT, CompatibilityStatus, DEFAULT_CN_CDN_BASE,
    DEFAULT_GITHUB_RELEASE_BASE, ICXV_FORMAT, ICXV_MAX_ABI as MAX_SUPPORTED_ABI,
    MANIFEST_SCHEMA_VERSION, MAX_MANIFEST_BYTES, MAX_MODEL_BYTES, MODEL_RELEASE_TAG_PREFIX,
    ManifestValidationError, ModelArch, ModelBenchmarks, ModelCapabilities, ModelCapability,
    ModelEntry as ManifestModel, ModelEntry, ModelManifest, ModelUrls, ModelVersion,
    check_icxv_version_abi_gate, compare_models_by_released_at_desc,
    compare_models_by_version_desc, is_safe_token, is_valid_sha256, model_version_from_release_tag,
    parse_model_release_tag, parse_model_version, parse_rfc3339_utc,
    release_tag_from_model_version, validate_model_release_tag, validate_model_version,
};

#[derive(Debug, Clone, Deserialize)]
pub struct RegistryConfig {
    pub schema_version: u32,
    pub release_tag: String,
    pub generated_at: String,
    #[serde(default = "BaseMirrors::default_mirrors")]
    pub base_mirrors: BaseMirrors,
    pub models: Vec<RegistryModelEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RegistryModelEntry {
    pub id: String,
    pub version: String,
    pub display_name: String,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub notes_url: Option<String>,
    pub released_at: String,
    pub source_path: String,
    pub published_filename: String,
    pub capabilities: Vec<String>,
    pub min_app_version: String,
    pub benchmarks: ModelBenchmarks,
    #[serde(default)]
    pub deprecated: bool,
    #[serde(default)]
    pub default: bool,
}

/// Compute lowercase 64-character SHA-256 hex digest.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn format_fnv1a_64(checksum: u64) -> String {
    format!("{checksum:016x}")
}

fn validate_https_url(label: &str, url: &str) -> Result<(), String> {
    if !url.starts_with("https://")
        || url.len() <= "https://".len()
        || url.contains(char::is_whitespace)
    {
        return Err(format!("{label} must be a valid https:// URL, got {url:?}"));
    }
    Ok(())
}

fn require_mirror_urls(mirrors: &BaseMirrors) -> Result<(&str, &str), String> {
    let cn_cdn = mirrors
        .cn_cdn
        .as_deref()
        .ok_or_else(|| "base_mirrors.cn_cdn is required".to_string())?;
    let github_release = mirrors
        .github_release
        .as_deref()
        .ok_or_else(|| "base_mirrors.github_release is required".to_string())?;
    validate_https_url("base_mirrors.cn_cdn", cn_cdn)?;
    validate_https_url("base_mirrors.github_release", github_release)?;
    Ok((cn_cdn, github_release))
}

fn validate_filename(filename: &str) -> Result<(), String> {
    if filename.is_empty()
        || !filename.ends_with(".icxv")
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains("..")
    {
        return Err(format!(
            "invalid published filename {filename:?}: must be a flat *.icxv basename"
        ));
    }
    Ok(())
}

pub fn build_model_urls(
    mirrors: &BaseMirrors,
    release_tag: &str,
    filename: &str,
) -> Result<ModelUrls, String> {
    let (cn_cdn, github_release) = require_mirror_urls(mirrors)?;
    validate_model_release_tag(release_tag)?;
    validate_filename(filename)?;
    let cn_cdn_base = cn_cdn.trim_end_matches('/');
    let gh_base = github_release.trim_end_matches('/');
    Ok(ModelUrls {
        cn_cdn: Some(format!("{cn_cdn_base}/{release_tag}/{filename}")),
        github_release: Some(format!("{gh_base}/{release_tag}/{filename}")),
    })
}

/// Strictly validate declared capabilities against parsed `ICXV` abi=1 binary header dimensions.
pub fn validate_capabilities_against_binary(
    model_id: &str,
    capabilities: &[String],
    ckpt: &IcxvCheckpoint,
) -> Result<(), String> {
    validate_capabilities_against_dims(
        model_id,
        capabilities,
        u32::from(ckpt.header.abi_version),
        usize::from(ckpt.header.feature_dim),
        usize::from(ckpt.header.num_actions),
        usize::from(ckpt.header.num_value_logits),
    )
}

/// Strictly validate declared capabilities against parsed `ICXV` abi=2 binary header dimensions.
pub fn validate_capabilities_against_binary_v2(
    model_id: &str,
    capabilities: &[String],
    ckpt: &IcxvCheckpointV2,
) -> Result<(), String> {
    let arch = ModelArch::from_icxv_v2(ckpt);
    validate_capabilities_against_dims(
        model_id,
        capabilities,
        u32::from(ckpt.header.abi_version),
        arch.feature_dim,
        arch.action_dim,
        arch.value_heads,
    )
}

fn inspect_icxv_checkpoint_for_manifest(
    model_id: &str,
    bin_path: &Path,
    bytes: &[u8],
) -> Result<(u32, ModelArch, u64), String> {
    if bytes.len() < 6 || bytes[0..4] != ICXV_MAGIC {
        return Err(format!(
            "model {model_id:?}: ICXV validation failed for {}: invalid ICXV header",
            bin_path.display()
        ));
    }
    let header_abi = u16::from_le_bytes([bytes[4], bytes[5]]);
    match header_abi {
        ICXV_ABI_VERSION_V1 => {
            let ckpt = IcxvCheckpoint::from_bytes(bytes).map_err(|e| {
                format!(
                    "model {model_id:?}: ICXV validation failed for {}: {e}",
                    bin_path.display()
                )
            })?;
            let model = IcxvModel::try_from_checkpoint(ckpt.clone()).map_err(|e| {
                format!(
                    "model {model_id:?}: ICXV runtime validation failed for {}: {e}",
                    bin_path.display()
                )
            })?;
            let arch = ModelArch::from_icxv(&ckpt, model.num_params());
            Ok((u32::from(ckpt.header.abi_version), arch, ckpt.fnv1a_64))
        }
        ICXV_ABI_VERSION_V2 => {
            let ckpt = IcxvCheckpointV2::from_bytes(bytes).map_err(|e| {
                format!(
                    "model {model_id:?}: ICXV v2 validation failed for {}: {e}",
                    bin_path.display()
                )
            })?;
            let _model = HybridV2Model::from_icxv_v2(ckpt.clone()).map_err(|e| {
                format!(
                    "model {model_id:?}: ICXV v2 runtime validation failed for {}: {e}",
                    bin_path.display()
                )
            })?;
            let arch = ModelArch::from_icxv_v2(&ckpt);
            Ok((u32::from(ckpt.header.abi_version), arch, ckpt.fnv1a_64))
        }
        other => Err(format!(
            "model {model_id:?}: unsupported ICXV abi_version {other} (supported 1..={MAX_SUPPORTED_ABI}) in {}",
            bin_path.display()
        )),
    }
}

fn validate_capabilities_against_dims(
    model_id: &str,
    capabilities: &[String],
    abi_version: u32,
    feature_dim: usize,
    num_actions: usize,
    num_value_logits: usize,
) -> Result<(), String> {
    if capabilities.is_empty() {
        return Err(format!(
            "model {model_id:?}: capabilities list must not be empty"
        ));
    }
    if abi_version == 0 || abi_version > MAX_SUPPORTED_ABI {
        return Err(format!(
            "model {model_id:?}: unsupported ICXV abi_version {abi_version} (supported 1..={MAX_SUPPORTED_ABI})"
        ));
    }

    let min_value_logits = if abi_version >= 2 { 2 } else { 8 };
    let mut seen = BTreeSet::new();
    for cap in capabilities {
        if !seen.insert(cap.as_str()) {
            return Err(format!("model {model_id:?}: duplicate capability {cap:?}"));
        }
        match cap.as_str() {
            "expert_puct"
            | "unified_utility"
            | "splendorous_175"
            | "cosmic_steady_hand"
            | "step_penalty_slider"
            | "expected_steps"
            | "auto_speed_mode"
            | "full_38_actions" => {
                if abi_version < 1
                    || feature_dim < 128
                    || num_actions < 38
                    || num_value_logits < min_value_logits
                {
                    return Err(format!(
                        "model {model_id:?}: capability '{cap}' requires ICXV abi_version >= 1, feature_dim >= 128, action_dim >= 38, value_logits >= {min_value_logits}, but binary has abi_version={abi_version} feature_dim={feature_dim} action_dim={num_actions} value_logits={num_value_logits}"
                    ));
                }
            }
            "hybrid_mcts" => {
                if abi_version < 2 || feature_dim < 128 || num_actions < 38 || num_value_logits < 2
                {
                    return Err(format!(
                        "model {model_id:?}: capability '{cap}' requires ICXV abi_version >= 2, feature_dim >= 128, action_dim >= 38, value_logits >= 2, but binary has abi_version={abi_version} feature_dim={feature_dim} action_dim={num_actions} value_logits={num_value_logits}"
                    ));
                }
            }
            unknown => {
                return Err(format!(
                    "model {model_id:?}: unknown capability {unknown:?} in registry"
                ));
            }
        }
    }

    if !seen.contains("expert_puct") {
        return Err(format!(
            "model {model_id:?}: base capability 'expert_puct' is required"
        ));
    }

    Ok(())
}

fn is_valid_fnv1a_64(value: &str) -> bool {
    value.len() == 16
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn load_manifest(path: &Path) -> Result<ModelManifest, String> {
    let raw =
        fs::read(path).map_err(|e| format!("failed to read manifest {}: {e}", path.display()))?;
    if raw.len() > MAX_MANIFEST_BYTES {
        return Err(format!(
            "manifest {} is {} bytes, exceeding {} byte limit",
            path.display(),
            raw.len(),
            MAX_MANIFEST_BYTES
        ));
    }
    serde_json::from_slice::<ModelManifest>(&raw)
        .map_err(|e| format!("failed to parse manifest JSON {}: {e}", path.display()))
}

pub fn load_registry(path: &Path) -> Result<RegistryConfig, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read registry {}: {e}", path.display()))?;
    toml::from_str::<RegistryConfig>(&raw)
        .map_err(|e| format!("failed to parse registry {}: {e}", path.display()))
}

pub fn generate_manifest(
    registry: &RegistryConfig,
    repo_root: &Path,
    release_tag_override: Option<&str>,
) -> Result<ModelManifest, String> {
    generate_manifest_with_existing(registry, repo_root, release_tag_override, None)
}

pub fn generate_manifest_with_existing(
    registry: &RegistryConfig,
    repo_root: &Path,
    release_tag_override: Option<&str>,
    existing_manifest: Option<&ModelManifest>,
) -> Result<ModelManifest, String> {
    if registry.schema_version != MANIFEST_SCHEMA_VERSION {
        return Err(format!(
            "unsupported registry schema_version {}, expected {MANIFEST_SCHEMA_VERSION}",
            registry.schema_version
        ));
    }
    require_mirror_urls(&registry.base_mirrors)?;
    if registry.models.is_empty() {
        return Err("registry contains no models".to_string());
    }

    let release_tag = release_tag_override.unwrap_or(&registry.release_tag);
    validate_model_release_tag(release_tag)?;

    let mut existing_by_id = BTreeMap::new();
    if let Some(existing) = existing_manifest {
        if existing.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(format!(
                "existing manifest schema_version mismatch: got {}, expected {MANIFEST_SCHEMA_VERSION}",
                existing.schema_version
            ));
        }
        for m in &existing.models {
            if existing_by_id.insert(m.id.as_str(), m).is_some() {
                return Err(format!(
                    "duplicate model id {:?} in existing manifest",
                    m.id
                ));
            }
        }
    }

    let mut seen_ids = BTreeSet::new();
    let mut seen_filenames = BTreeSet::new();
    let mut default_ids = Vec::new();
    let mut matched_release_tag_count = 0usize;
    let mut models = Vec::with_capacity(registry.models.len());

    for entry in &registry.models {
        if entry.id.trim().is_empty() {
            return Err("registry contains a model with an empty id".to_string());
        }
        if !seen_ids.insert(entry.id.as_str()) {
            return Err(format!("duplicate model id {:?} in registry", entry.id));
        }
        validate_model_version(&entry.version)?;
        validate_filename(&entry.published_filename)?;
        if !seen_filenames.insert(entry.published_filename.as_str()) {
            return Err(format!(
                "duplicate published_filename {:?} in registry",
                entry.published_filename
            ));
        }
        if entry.default {
            if entry.deprecated {
                return Err(format!(
                    "default model {:?} must not be marked deprecated",
                    entry.id
                ));
            }
            default_ids.push(entry.id.clone());
        }

        let entry_tag = release_tag_from_model_version(&entry.version)?;
        let is_target_release = entry_tag == release_tag;
        if is_target_release {
            matched_release_tag_count += 1;
        }
        let urls = build_model_urls(
            &registry.base_mirrors,
            &entry_tag,
            &entry.published_filename,
        )?;
        let capabilities = ModelCapabilities::new(
            entry
                .capabilities
                .iter()
                .map(|s| ModelCapability::from(s.as_str())),
        );

        let bin_path = resolve_repo_path(repo_root, &entry.source_path);
        let (abi_version, arch, sha256, fnv1a_64, size_bytes) = if !is_target_release
            && !bin_path.exists()
            && let Some(existing) = existing_by_id.get(entry.id.as_str())
        {
            if existing.version != entry.version {
                return Err(format!(
                    "model {:?}: cannot reuse existing manifest entry due to version mismatch (existing {:?} vs registry {:?})",
                    entry.id, existing.version, entry.version
                ));
            }
            if existing.filename != entry.published_filename {
                return Err(format!(
                    "model {:?}: cannot reuse existing manifest entry due to filename mismatch (existing {:?} vs registry {:?})",
                    entry.id, existing.filename, entry.published_filename
                ));
            }
            if existing.format != ICXV_FORMAT {
                return Err(format!(
                    "model {:?}: cannot reuse existing manifest entry with unexpected format {:?}",
                    entry.id, existing.format
                ));
            }
            if existing.capabilities != capabilities {
                return Err(format!(
                    "model {:?}: cannot reuse existing manifest entry due to capabilities mismatch",
                    entry.id
                ));
            }
            check_icxv_version_abi_gate(&entry.version, existing.abi_version, MAX_SUPPORTED_ABI)
                .map_err(|e| format!("model {:?}: {e}", entry.id))?;
            validate_capabilities_against_dims(
                &entry.id,
                &entry.capabilities,
                existing.abi_version,
                existing.arch.feature_dim,
                existing.arch.action_dim,
                existing.arch.value_heads,
            )?;
            if existing.arch.hidden_dim == 0 || existing.arch.param_count == 0 {
                return Err(format!(
                    "model {:?}: existing manifest entry has invalid arch {:?}",
                    entry.id, existing.arch
                ));
            }
            if !is_valid_sha256(&existing.sha256) {
                return Err(format!(
                    "model {:?}: existing manifest entry has invalid sha256 {:?}",
                    entry.id, existing.sha256
                ));
            }
            if existing.size_bytes == 0 || existing.size_bytes > MAX_MODEL_BYTES {
                return Err(format!(
                    "model {:?}: existing manifest entry has invalid size_bytes {}",
                    entry.id, existing.size_bytes
                ));
            }
            if let Some(fnv) = existing.fnv1a_64.as_deref()
                && !is_valid_fnv1a_64(fnv)
            {
                return Err(format!(
                    "model {:?}: existing manifest entry has invalid fnv1a_64 {:?}",
                    entry.id, fnv
                ));
            }

            (
                existing.abi_version,
                existing.arch.clone(),
                existing.sha256.clone(),
                existing.fnv1a_64.clone(),
                existing.size_bytes,
            )
        } else {
            let bytes = fs::read(&bin_path).map_err(|e| {
                format!(
                    "failed to read weights for {:?} at {}: {e}",
                    entry.id,
                    bin_path.display()
                )
            })?;
            let (abi_version, arch, fnv_raw) =
                inspect_icxv_checkpoint_for_manifest(&entry.id, &bin_path, &bytes)?;
            check_icxv_version_abi_gate(&entry.version, abi_version, MAX_SUPPORTED_ABI)
                .map_err(|e| format!("model {:?}: {e}", entry.id))?;
            validate_capabilities_against_dims(
                &entry.id,
                &entry.capabilities,
                abi_version,
                arch.feature_dim,
                arch.action_dim,
                arch.value_heads,
            )?;

            let sha256 = sha256_hex(&bytes);
            let fnv1a_64 = Some(format_fnv1a_64(fnv_raw));
            let size_bytes = bytes.len() as u64;
            (abi_version, arch, sha256, fnv1a_64, size_bytes)
        };

        let normalized_summary = entry
            .summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let normalized_notes_url = match entry
            .notes_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(url) => {
                validate_https_url("notes_url", url)?;
                Some(url.to_string())
            }
            None => None,
        };

        models.push(ModelEntry {
            id: entry.id.clone(),
            version: entry.version.clone(),
            display_name: entry.display_name.clone(),
            summary: normalized_summary,
            notes_url: normalized_notes_url,
            released_at: entry.released_at.clone(),
            abi_version,
            format: ICXV_FORMAT.to_string(),
            arch,
            capabilities,
            sha256,
            fnv1a_64,
            size_bytes,
            filename: entry.published_filename.clone(),
            urls,
            benchmarks: entry.benchmarks.clone(),
            min_app_version: entry.min_app_version.clone(),
            deprecated: entry.deprecated,
        });
    }

    if matched_release_tag_count == 0 {
        return Err(format!(
            "registry release_tag {release_tag:?} does not match any model version in registry"
        ));
    }

    if default_ids.len() != 1 {
        return Err(format!(
            "registry must designate exactly one default model, found {}",
            default_ids.len()
        ));
    }

    let manifest = ModelManifest {
        schema_version: MANIFEST_SCHEMA_VERSION,
        generated_at: registry.generated_at.clone(),
        base_mirrors: registry.base_mirrors.clone(),
        default_model_id: default_ids.remove(0),
        models,
    };

    let serialized = serialize_manifest(&manifest)?;
    if serialized.len() > MAX_MANIFEST_BYTES {
        return Err(format!(
            "generated manifest is {} bytes, exceeding the {} byte contract limit",
            serialized.len(),
            MAX_MANIFEST_BYTES
        ));
    }
    Ok(manifest)
}

pub fn serialize_manifest(manifest: &ModelManifest) -> Result<String, String> {
    let mut json = serde_json::to_string_pretty(manifest)
        .map_err(|e| format!("failed to serialize manifest JSON: {e}"))?;
    json.push('\n');
    Ok(json)
}

pub fn write_manifest(manifest: &ModelManifest, output_path: &Path) -> Result<(), String> {
    let json = serialize_manifest(manifest)?;
    if json.len() > MAX_MANIFEST_BYTES {
        return Err(format!(
            "manifest size {} exceeds limit {}",
            json.len(),
            MAX_MANIFEST_BYTES
        ));
    }
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    let tmp = output_path.with_extension("json.tmp");
    fs::write(&tmp, json.as_bytes())
        .map_err(|e| format!("failed to write temporary manifest {}: {e}", tmp.display()))?;
    fs::rename(&tmp, output_path).map_err(|e| {
        format!(
            "failed to atomically replace {}: {e}",
            output_path.display()
        )
    })?;
    Ok(())
}

/// Strictly verify an existing `manifest.json` against the schema, registry metadata,
/// and the actual `.icxv` checkpoints on disk (ICXV 64B header, TLV, 40B dual trailer FNV-1a-64 + SHA-256,
/// full-file SHA-256, exact size, capability/ABI rules, and 1:1 mirror URLs).
pub fn verify_manifest_file(
    manifest_path: &Path,
    registry: &RegistryConfig,
    repo_root: &Path,
    weights_dir_override: Option<&Path>,
) -> Result<ModelManifest, String> {
    verify_manifest_file_with_options(
        manifest_path,
        registry,
        repo_root,
        weights_dir_override,
        true,
    )
}

pub fn verify_manifest_file_with_options(
    manifest_path: &Path,
    registry: &RegistryConfig,
    repo_root: &Path,
    weights_dir_override: Option<&Path>,
    verify_weights: bool,
) -> Result<ModelManifest, String> {
    verify_manifest_file_for_release(
        manifest_path,
        registry,
        repo_root,
        weights_dir_override,
        verify_weights,
        None,
    )
}

pub fn verify_manifest_file_for_release(
    manifest_path: &Path,
    registry: &RegistryConfig,
    repo_root: &Path,
    weights_dir_override: Option<&Path>,
    verify_weights: bool,
    release_tag_filter: Option<&str>,
) -> Result<ModelManifest, String> {
    let manifest = load_manifest(manifest_path)?;

    verify_manifest_struct_for_release(
        &manifest,
        registry,
        repo_root,
        weights_dir_override,
        verify_weights,
        release_tag_filter,
    )?;
    Ok(manifest)
}

pub fn verify_manifest_struct(
    manifest: &ModelManifest,
    registry: &RegistryConfig,
    repo_root: &Path,
    weights_dir_override: Option<&Path>,
) -> Result<(), String> {
    verify_manifest_struct_for_release(
        manifest,
        registry,
        repo_root,
        weights_dir_override,
        true,
        None,
    )
}

pub fn verify_manifest_struct_with_options(
    manifest: &ModelManifest,
    registry: &RegistryConfig,
    repo_root: &Path,
    weights_dir_override: Option<&Path>,
    verify_weights: bool,
) -> Result<(), String> {
    verify_manifest_struct_for_release(
        manifest,
        registry,
        repo_root,
        weights_dir_override,
        verify_weights,
        None,
    )
}

pub fn verify_manifest_struct_for_release(
    manifest: &ModelManifest,
    registry: &RegistryConfig,
    repo_root: &Path,
    weights_dir_override: Option<&Path>,
    verify_weights: bool,
    release_tag_filter: Option<&str>,
) -> Result<(), String> {
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION {
        return Err(format!(
            "manifest schema_version mismatch: got {}, expected {MANIFEST_SCHEMA_VERSION}",
            manifest.schema_version
        ));
    }
    let (base_cn_cdn, base_gh_release) = require_mirror_urls(&manifest.base_mirrors)?;
    if manifest.base_mirrors != registry.base_mirrors {
        return Err("manifest base_mirrors do not match registry base_mirrors".to_string());
    }
    if manifest.models.is_empty() {
        return Err("manifest contains no models".to_string());
    }
    validate_model_release_tag(&registry.release_tag)?;
    if let Some(target_tag) = release_tag_filter {
        validate_model_release_tag(target_tag)?;
    }

    let mut manifest_by_id = BTreeMap::new();
    let mut seen_filenames = BTreeSet::new();
    for m in &manifest.models {
        if manifest_by_id.insert(m.id.as_str(), m).is_some() {
            return Err(format!("duplicate model id {:?} in manifest", m.id));
        }
        validate_filename(&m.filename)?;
        if !seen_filenames.insert(m.filename.as_str()) {
            return Err(format!("duplicate filename {:?} in manifest", m.filename));
        }
    }

    let Some(default_model) = manifest_by_id.get(manifest.default_model_id.as_str()) else {
        return Err(format!(
            "default_model_id {:?} does not exist in manifest models",
            manifest.default_model_id
        ));
    };
    if default_model.deprecated {
        return Err(format!(
            "default_model_id {:?} is marked deprecated",
            manifest.default_model_id
        ));
    }

    if manifest.models.len() != registry.models.len() {
        return Err(format!(
            "manifest model count ({}) does not match registry count ({})",
            manifest.models.len(),
            registry.models.len()
        ));
    }

    let mut expected_default = None;
    let mut matched_filter_count = 0usize;
    let mut historical_filenames = BTreeSet::new();

    for reg in &registry.models {
        if reg.default && expected_default.replace(reg.id.as_str()).is_some() {
            return Err("registry designates more than one default model".to_string());
        }
        let Some(entry) = manifest_by_id.get(reg.id.as_str()) else {
            return Err(format!("registry model {:?} missing from manifest", reg.id));
        };

        if entry.format != ICXV_FORMAT {
            return Err(format!(
                "model {:?}: unexpected format {:?}, expected {:?}",
                entry.id, entry.format, ICXV_FORMAT
            ));
        }
        let parsed_version = parse_model_version(&entry.version)?;
        if parsed_version.major != entry.abi_version {
            return Err(format!(
                "model {:?}: version major v{} does not match abi_version {}",
                entry.id, parsed_version.major, entry.abi_version
            ));
        }
        if entry.version != reg.version {
            return Err(format!(
                "model {:?}: version mismatch (manifest {:?} vs registry {:?})",
                entry.id, entry.version, reg.version
            ));
        }
        if entry.filename != reg.published_filename {
            return Err(format!(
                "model {:?}: filename mismatch (manifest {:?} vs registry {:?})",
                entry.id, entry.filename, reg.published_filename
            ));
        }
        let reg_caps = ModelCapabilities::new(
            reg.capabilities
                .iter()
                .map(|s| ModelCapability::from(s.as_str())),
        );
        if entry.capabilities != reg_caps {
            return Err(format!(
                "model {:?}: capabilities mismatch between manifest and registry",
                entry.id
            ));
        }
        if entry.min_app_version != reg.min_app_version {
            return Err(format!(
                "model {:?}: min_app_version mismatch (manifest {:?} vs registry {:?})",
                entry.id, entry.min_app_version, reg.min_app_version
            ));
        }
        if entry.deprecated != reg.deprecated {
            return Err(format!(
                "model {:?}: deprecated flag mismatch (manifest {} vs registry {})",
                entry.id, entry.deprecated, reg.deprecated
            ));
        }
        let reg_summary = reg
            .summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let man_summary = entry
            .summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if man_summary != reg_summary {
            return Err(format!(
                "model {:?}: summary mismatch between manifest and registry",
                entry.id
            ));
        }
        let reg_notes_url = reg
            .notes_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let man_notes_url = entry
            .notes_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(url) = man_notes_url {
            validate_https_url("notes_url", url)?;
        }
        if man_notes_url != reg_notes_url {
            return Err(format!(
                "model {:?}: notes_url mismatch (manifest {:?} vs registry {:?})",
                entry.id, man_notes_url, reg_notes_url
            ));
        }

        if !is_valid_sha256(&entry.sha256) {
            return Err(format!(
                "model {:?}: invalid sha256 {:?}",
                entry.id, entry.sha256
            ));
        }
        if entry.size_bytes == 0 || entry.size_bytes > MAX_MODEL_BYTES {
            return Err(format!(
                "model {:?}: invalid size_bytes {}",
                entry.id, entry.size_bytes
            ));
        }

        let entry_tag = release_tag_from_model_version(&entry.version)?;
        let matches_filter = match release_tag_filter {
            Some(target_tag) => entry_tag == target_tag,
            None => true,
        };
        if matches_filter {
            matched_filter_count += 1;
        } else {
            historical_filenames.insert(entry.filename.as_str());
        }

        if verify_weights && matches_filter {
            let bin_path = match weights_dir_override {
                Some(dir) => dir.join(&entry.filename),
                None => resolve_repo_path(repo_root, &reg.source_path),
            };
            let bytes = fs::read(&bin_path).map_err(|e| {
                format!(
                    "model {:?}: failed to read weights at {}: {e}",
                    entry.id,
                    bin_path.display()
                )
            })?;
            let (actual_abi, actual_arch, actual_fnv_raw) =
                inspect_icxv_checkpoint_for_manifest(&entry.id, &bin_path, &bytes)?;
            let entry_cap_strings: Vec<String> = entry
                .capabilities
                .iter()
                .map(|c| c.as_str().to_string())
                .collect();
            validate_capabilities_against_dims(
                &entry.id,
                &entry_cap_strings,
                actual_abi,
                actual_arch.feature_dim,
                actual_arch.action_dim,
                actual_arch.value_heads,
            )?;

            if entry.abi_version != actual_abi {
                return Err(format!(
                    "model {:?}: abi_version mismatch (manifest {} vs binary {})",
                    entry.id, entry.abi_version, actual_abi
                ));
            }
            if entry.arch != actual_arch {
                return Err(format!(
                    "model {:?}: arch mismatch (manifest {:?} vs binary {:?})",
                    entry.id, entry.arch, actual_arch
                ));
            }
            let actual_size = bytes.len() as u64;
            if entry.size_bytes != actual_size {
                return Err(format!(
                    "model {:?}: size_bytes mismatch (manifest {} vs binary {})",
                    entry.id, entry.size_bytes, actual_size
                ));
            }
            let actual_fnv = format_fnv1a_64(actual_fnv_raw);
            if entry.fnv1a_64.as_deref() != Some(actual_fnv.as_str()) {
                return Err(format!(
                    "model {:?}: fnv1a_64 mismatch (manifest {:?} vs binary {})",
                    entry.id, entry.fnv1a_64, actual_fnv
                ));
            }
            let actual_sha = sha256_hex(&bytes);
            if entry.sha256 != actual_sha {
                return Err(format!(
                    "model {:?}: sha256 mismatch (manifest {} vs binary {})",
                    entry.id, entry.sha256, actual_sha
                ));
            }
        }

        let cn_url = entry
            .urls
            .cn_cdn
            .as_deref()
            .ok_or_else(|| format!("model {:?}: urls.cn_cdn is required", entry.id))?;
        let gh_url = entry
            .urls
            .github_release
            .as_deref()
            .ok_or_else(|| format!("model {:?}: urls.github_release is required", entry.id))?;
        validate_https_url("urls.cn_cdn", cn_url)?;
        validate_https_url("urls.github_release", gh_url)?;

        let cn_prefix = format!("{}/", base_cn_cdn.trim_end_matches('/'));
        let gh_prefix = format!("{}/", base_gh_release.trim_end_matches('/'));
        let expected_suffix = format!("/{}", entry.filename);
        let Some(cn_rel) = cn_url.strip_prefix(&cn_prefix) else {
            return Err(format!(
                "model {:?}: urls.cn_cdn {:?} does not match base_mirrors.cn_cdn",
                entry.id, cn_url
            ));
        };
        let Some(gh_rel) = gh_url.strip_prefix(&gh_prefix) else {
            return Err(format!(
                "model {:?}: urls.github_release {:?} does not match base_mirrors.github_release",
                entry.id, gh_url
            ));
        };
        if !cn_rel.ends_with(&expected_suffix)
            || !gh_rel.ends_with(&expected_suffix)
            || cn_rel != gh_rel
            || cn_rel.matches('/').count() != 1
        {
            return Err(format!(
                "model {:?}: urls.cn_cdn ({:?}) and urls.github_release ({:?}) must share an exact 1:1 <tag>/{} path",
                entry.id, cn_url, gh_url, entry.filename
            ));
        }
        let url_tag = cn_rel.split('/').next().unwrap_or("");
        let tag_version = parse_model_release_tag(url_tag)?;
        if tag_version != parsed_version {
            return Err(format!(
                "model {:?}: release URL tag {:?} (version {:?}) conflicts with manifest version {:?} (tag must equal model-{})",
                entry.id,
                url_tag,
                tag_version.to_string(),
                entry.version,
                entry.version
            ));
        }
    }

    if let Some(target_tag) = release_tag_filter {
        if matched_filter_count == 0 {
            return Err(format!(
                "release_tag filter {target_tag:?} does not match any model entry in manifest"
            ));
        }
        if verify_weights && let Some(dir) = weights_dir_override {
            for historical_file in &historical_filenames {
                let stray_path = dir.join(historical_file);
                if stray_path.symlink_metadata().is_ok() {
                    return Err(format!(
                        "weights directory {} contains historical weight file {:?} that does not match release_tag {:?} (remove stale historical weights to prevent cross-tag contamination)",
                        dir.display(),
                        historical_file,
                        target_tag
                    ));
                }
            }
        }
    }

    if expected_default != Some(manifest.default_model_id.as_str()) {
        return Err(format!(
            "manifest default_model_id {:?} does not match registry default {:?}",
            manifest.default_model_id, expected_default
        ));
    }

    Ok(())
}

fn resolve_repo_path(repo_root: &Path, relative_or_abs: &str) -> PathBuf {
    let p = Path::new(relative_or_abs);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        repo_root.join(p)
    }
}
