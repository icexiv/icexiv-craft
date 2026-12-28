//! Build script for `icexiv-craft-helper`.
//!
//! On Windows targets, compiles `resources.rc` (referencing `assets/icexiv-craft-helper.ico`)
//! using the Windows SDK `rc.exe` / `llvm-rc` (MSVC) or `windres` (GNU) without adding any
//! extra build-dependency crates to `Cargo.lock`, and links the resulting resource object
//! exclusively into the `icexiv-craft-helper` binary target.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=resources.rc");
    println!("cargo:rerun-if-changed=assets/icexiv-craft-helper.ico");

    emit_git_commit_metadata();

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let rc_file = manifest_dir.join("resources.rc");
    let ico_file = manifest_dir.join("assets").join("icexiv-craft-helper.ico");
    assert!(
        rc_file.is_file(),
        "missing Windows resource script: {}",
        rc_file.display()
    );
    assert!(
        ico_file.is_file(),
        "missing Windows icon file: {}",
        ico_file.display()
    );

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env == "gnu" {
        compile_and_link_gnu(&rc_file, &out_dir);
    } else {
        compile_and_link_msvc(&rc_file, &out_dir);
    }
}

fn compile_and_link_msvc(rc_file: &Path, out_dir: &Path) {
    let rc_tool = find_msvc_rc_tool().unwrap_or_else(|| {
        panic!(
            "failed to locate Windows resource compiler (`rc.exe` or `llvm-rc`). \
             Install Windows 10/11 SDK or set `RC` to the path of rc.exe / llvm-rc."
        )
    });

    let res_path = out_dir.join("icexiv-craft-helper.res");
    let status = Command::new(&rc_tool)
        .arg("/fo")
        .arg(&res_path)
        .arg(rc_file)
        .status()
        .unwrap_or_else(|err| {
            panic!(
                "failed to spawn Windows resource compiler `{}`: {err}",
                rc_tool.display()
            )
        });
    assert!(
        status.success(),
        "Windows resource compiler `{}` failed with status {status} while compiling {}",
        rc_tool.display(),
        rc_file.display()
    );
    assert!(
        res_path.is_file(),
        "Windows resource compiler succeeded but did not produce {}",
        res_path.display()
    );

    println!(
        "cargo:rustc-link-arg-bin=icexiv-craft-helper={}",
        res_path.display()
    );
}

fn compile_and_link_gnu(rc_file: &Path, out_dir: &Path) {
    let windres = find_gnu_windres_tool().unwrap_or_else(|| {
        panic!(
            "failed to locate GNU resource compiler (`windres`). \
             Install MinGW binutils or set `RC` to the path of windres."
        )
    });

    let obj_path = out_dir.join("icexiv-craft-helper-res.o");
    let status = Command::new(&windres)
        .args(["-O", "coff", "-i"])
        .arg(rc_file)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|err| {
            panic!(
                "failed to spawn GNU resource compiler `{}`: {err}",
                windres.display()
            )
        });
    assert!(
        status.success(),
        "GNU resource compiler `{}` failed with status {status} while compiling {}",
        windres.display(),
        rc_file.display()
    );
    assert!(
        obj_path.is_file(),
        "GNU resource compiler succeeded but did not produce {}",
        obj_path.display()
    );

    println!(
        "cargo:rustc-link-arg-bin=icexiv-craft-helper={}",
        obj_path.display()
    );
}

fn rc_override_from_env() -> Option<PathBuf> {
    let target = env::var("TARGET").unwrap_or_default();
    let target_underscored = target.replace('-', "_");
    for key in [
        format!("RC_{target}"),
        format!("RC_{target_underscored}"),
        "RC".to_string(),
    ] {
        if let Some(val) = env::var_os(&key)
            && !val.is_empty()
        {
            return Some(PathBuf::from(val));
        }
    }
    None
}

fn find_in_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn host_sdk_arch_order() -> &'static [&'static str] {
    let host = env::var("HOST").unwrap_or_default();
    if host.starts_with("aarch64") {
        &["arm64", "x64", "x86"]
    } else if host.starts_with("x86_64") {
        &["x64", "x86"]
    } else {
        &["x86", "x64"]
    }
}

fn parse_sdk_version(name: &str) -> Option<Vec<u32>> {
    let parts: Option<Vec<u32>> = name.split('.').map(|p| p.parse::<u32>().ok()).collect();
    parts.filter(|v| !v.is_empty())
}

fn find_rc_in_kit_root(kit_root: &Path, arches: &[&str]) -> Option<PathBuf> {
    let bin_root = kit_root.join("bin");
    if !bin_root.is_dir() {
        return None;
    }

    // Prefer explicit WindowsSDKVersion if present.
    if let Ok(sdk_ver) = env::var("WindowsSDKVersion") {
        let trimmed = sdk_ver.trim_matches(['\\', '/']);
        if !trimmed.is_empty() {
            for arch in arches {
                let candidate = bin_root.join(trimmed).join(arch).join("rc.exe");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    // Scan versioned subdirectories (e.g. `10.0.26100.0`), newest version first.
    if let Ok(entries) = fs::read_dir(&bin_root) {
        let mut versions: Vec<(Vec<u32>, PathBuf)> = entries
            .flatten()
            .filter_map(|entry| {
                if !entry.file_type().ok()?.is_dir() {
                    return None;
                }
                let name = entry.file_name().into_string().ok()?;
                let parsed = parse_sdk_version(&name)?;
                Some((parsed, entry.path()))
            })
            .collect();
        versions.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, ver_dir) in versions {
            for arch in arches {
                let candidate = ver_dir.join(arch).join("rc.exe");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    // Legacy unversioned `bin/<arch>/rc.exe` layout.
    for arch in arches {
        let candidate = bin_root.join(arch).join("rc.exe");
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    None
}

fn query_windows_kit_root_from_registry() -> Option<PathBuf> {
    let output = Command::new("reg.exe")
        .args([
            "query",
            r"HKLM\SOFTWARE\Microsoft\Windows Kits\Installed Roots",
            "/v",
            "KitsRoot10",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        if let Some((_, rhs)) = line.split_once("REG_SZ") {
            let trimmed = rhs.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

fn find_msvc_rc_tool() -> Option<PathBuf> {
    if let Some(override_rc) = rc_override_from_env() {
        return Some(override_rc);
    }

    if let Some(found) = find_in_path(&["rc.exe", "llvm-rc.exe", "llvm-rc"]) {
        return Some(found);
    }

    let arches = host_sdk_arch_order();

    if let Some(sdk_dir) = env::var_os("WindowsSdkDir")
        && let Some(found) = find_rc_in_kit_root(Path::new(&sdk_dir), arches)
    {
        return Some(found);
    }

    for env_key in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Some(pf) = env::var_os(env_key) {
            for kit in ["10", "8.1"] {
                let kit_root = Path::new(&pf).join("Windows Kits").join(kit);
                if let Some(found) = find_rc_in_kit_root(&kit_root, arches) {
                    return Some(found);
                }
            }
        }
    }

    if let Some(reg_root) = query_windows_kit_root_from_registry()
        && let Some(found) = find_rc_in_kit_root(&reg_root, arches)
    {
        return Some(found);
    }

    None
}

fn find_gnu_windres_tool() -> Option<PathBuf> {
    if let Some(override_rc) = rc_override_from_env() {
        return Some(override_rc);
    }
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| "x86_64".to_string());
    let prefixed = format!("{arch}-w64-mingw32-windres");
    let prefixed_exe = format!("{prefixed}.exe");
    find_in_path(&[
        prefixed_exe.as_str(),
        prefixed.as_str(),
        "windres.exe",
        "windres",
    ])
}

fn emit_git_commit_metadata() {
    println!("cargo:rerun-if-env-changed=ICEXIV_BUILD_COMMIT");
    println!("cargo:rerun-if-env-changed=ICEXIV_CRAFT_HELPER_BUILD_COMMIT");
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");

    let env_commit = [
        "ICEXIV_BUILD_COMMIT",
        "ICEXIV_CRAFT_HELPER_BUILD_COMMIT",
        "GITHUB_SHA",
    ]
    .into_iter()
    .find_map(|key| {
        env::var(key)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    });

    if let Some(raw) = env_commit {
        let short = shorten_commit(&raw);
        println!("cargo:rustc-env=ICEXIV_EMBEDDED_COMMIT_FULL={raw}");
        println!("cargo:rustc-env=ICEXIV_EMBEDDED_COMMIT_SHORT={short}");
        return;
    }

    let Some(manifest_dir) = env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from) else {
        println!("cargo:rustc-env=ICEXIV_EMBEDDED_COMMIT_FULL=");
        println!("cargo:rustc-env=ICEXIV_EMBEDDED_COMMIT_SHORT=");
        return;
    };

    track_git_head_for_rerun(&manifest_dir);

    let full = run_git(&manifest_dir, &["rev-parse", "HEAD"]).unwrap_or_default();
    let mut short = run_git(&manifest_dir, &["rev-parse", "--short=7", "HEAD"]).unwrap_or_default();
    if short.is_empty() && !full.is_empty() {
        short = shorten_commit(&full);
    }

    if !short.is_empty() && is_git_dirty(&manifest_dir) && !short.ends_with("-dirty") {
        short.push_str("-dirty");
    }

    println!("cargo:rustc-env=ICEXIV_EMBEDDED_COMMIT_FULL={full}");
    println!("cargo:rustc-env=ICEXIV_EMBEDDED_COMMIT_SHORT={short}");
}

fn shorten_commit(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(stem) = trimmed.strip_suffix("-dirty") {
        let short: String = stem.chars().take(7).collect();
        format!("{short}-dirty")
    } else {
        trimmed.chars().take(7).collect()
    }
}

fn run_git(cwd: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn is_git_dirty(cwd: &Path) -> bool {
    let Ok(output) = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(cwd)
        .output()
    else {
        return false;
    };
    output.status.success() && !String::from_utf8_lossy(&output.stdout).trim().is_empty()
}

fn resolve_git_path(cwd: &Path, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() { p } else { cwd.join(p) }
}

fn track_git_head_for_rerun(manifest_dir: &Path) {
    let Some(git_dir_raw) = run_git(manifest_dir, &["rev-parse", "--git-dir"]) else {
        return;
    };
    let git_dir = resolve_git_path(manifest_dir, &git_dir_raw);
    let git_common_dir = run_git(manifest_dir, &["rev-parse", "--git-common-dir"])
        .map(|raw| resolve_git_path(manifest_dir, &raw))
        .unwrap_or_else(|| git_dir.clone());

    let head_path = git_dir.join("HEAD");
    if head_path.is_file() {
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(head_contents) = fs::read_to_string(&head_path)
            && let Some(ref_rel) = head_contents.trim().strip_prefix("ref:")
        {
            let ref_rel = ref_rel.trim();
            if !ref_rel.is_empty() {
                let candidate_local = git_dir.join(ref_rel);
                let candidate_common = git_common_dir.join(ref_rel);
                if candidate_local.is_file() {
                    println!("cargo:rerun-if-changed={}", candidate_local.display());
                } else if candidate_common.is_file() {
                    println!("cargo:rerun-if-changed={}", candidate_common.display());
                } else if let Some(parent) = candidate_common.parent()
                    && parent.is_dir()
                {
                    // When a branch ref is currently packed in `packed-refs`, the next `git commit`
                    // creates the loose ref file inside this directory without modifying HEAD or packed-refs.
                    println!("cargo:rerun-if-changed={}", parent.display());
                }
            }
        }
    }

    let index_path = git_dir.join("index");
    if index_path.is_file() {
        println!("cargo:rerun-if-changed={}", index_path.display());
    }

    let packed_refs = git_common_dir.join("packed-refs");
    if packed_refs.is_file() {
        println!("cargo:rerun-if-changed={}", packed_refs.display());
    }
}
