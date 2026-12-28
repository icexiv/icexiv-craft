#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;

use icexiv_craft_rl::manifest::{
    generate_manifest_with_existing, load_manifest, load_registry,
    verify_manifest_file_for_release, write_manifest,
};

fn print_usage() {
    eprintln!(
        "Usage:
  model_manifest [--generate] [options]
    --registry <FILE>           Model registry TOML (default: models/registry.toml)
    --output <FILE>             Manifest JSON output path (default: models/manifest.json)
    --existing-manifest <FILE>  Optional existing manifest.json to reuse historical model hashes/arch when local source_path is absent
    --release-tag <TAG>         Override target GitHub Release tag from registry (e.g. model-v1, model-v1-1230, model-v1.1)
    --root <DIR>                Repository root directory (default: .)

  model_manifest --verify <MANIFEST_JSON> [options]
    --registry <FILE>           Model registry TOML (default: models/registry.toml)
    --weights-dir <DIR>         Optional staged weights directory (uses published filenames)
    --release-tag <TAG>         Only verify local .icxv weights for models matching <TAG> (multi-model catalog)
    --metadata-only             Verify schema, registry alignment, model-* tags, and 1:1 URLs without local .icxv weights
    --root <DIR>                Repository root directory (default: .)
"
    );
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut verify_path: Option<PathBuf> = None;
    let mut registry_path = PathBuf::from("models/registry.toml");
    let mut output_path = PathBuf::from("models/manifest.json");
    let mut existing_manifest_path: Option<PathBuf> = None;
    let mut release_tag: Option<String> = None;
    let mut repo_root = PathBuf::from(".");
    let mut weights_dir: Option<PathBuf> = None;
    let mut metadata_only = false;

    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        let next_val = |idx: &mut usize| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {key}"))
        };
        match key {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "--generate" => {}
            "--verify" => verify_path = Some(PathBuf::from(next_val(&mut i)?)),
            "--registry" => registry_path = PathBuf::from(next_val(&mut i)?),
            "--output" => output_path = PathBuf::from(next_val(&mut i)?),
            "--existing-manifest" => {
                existing_manifest_path = Some(PathBuf::from(next_val(&mut i)?));
            }
            "--release-tag" => release_tag = Some(next_val(&mut i)?.to_string()),
            "--root" => repo_root = PathBuf::from(next_val(&mut i)?),
            "--weights-dir" => weights_dir = Some(PathBuf::from(next_val(&mut i)?)),
            "--metadata-only" => metadata_only = true,
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let resolved_registry = if registry_path.is_absolute() {
        registry_path
    } else {
        repo_root.join(&registry_path)
    };
    let registry = load_registry(&resolved_registry)?;

    if let Some(manifest_path) = verify_path {
        if existing_manifest_path.is_some() {
            return Err("--existing-manifest is only valid in --generate mode".to_string());
        }
        let resolved_manifest = if manifest_path.is_absolute() {
            manifest_path
        } else {
            repo_root.join(&manifest_path)
        };
        let manifest = verify_manifest_file_for_release(
            &resolved_manifest,
            &registry,
            &repo_root,
            weights_dir.as_deref(),
            !metadata_only,
            release_tag.as_deref(),
        )?;
        println!(
            "OK: verified {} ({} models, default={}, schema_version={}, mode={}, release_tag={})",
            resolved_manifest.display(),
            manifest.models.len(),
            manifest.default_model_id,
            manifest.schema_version,
            if metadata_only {
                "metadata-only"
            } else {
                "full-icxv"
            },
            release_tag.as_deref().unwrap_or("all"),
        );
        for m in &manifest.models {
            println!(
                "  - {:<24} abi=v{} {:>3}d/{:>3}h/{}b/{}a/{}v {:>7}B sha256={} fnv1a={}",
                m.id,
                m.abi_version,
                m.arch.feature_dim,
                m.arch.hidden_dim,
                m.arch.num_res_blocks,
                m.arch.action_dim,
                m.arch.value_heads,
                m.size_bytes,
                &m.sha256[..12],
                m.fnv1a_64.as_deref().unwrap_or("-"),
            );
        }
    } else {
        let existing_manifest = match existing_manifest_path {
            Some(path) => {
                let resolved_existing = if path.is_absolute() {
                    path
                } else {
                    repo_root.join(&path)
                };
                Some(load_manifest(&resolved_existing)?)
            }
            None => None,
        };
        let manifest = generate_manifest_with_existing(
            &registry,
            &repo_root,
            release_tag.as_deref(),
            existing_manifest.as_ref(),
        )?;
        let resolved_output = if output_path.is_absolute() {
            output_path
        } else {
            repo_root.join(&output_path)
        };
        write_manifest(&manifest, &resolved_output)?;
        println!(
            "Generated {} ({} models, default={}, schema_version={})",
            resolved_output.display(),
            manifest.models.len(),
            manifest.default_model_id,
            manifest.schema_version,
        );
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
