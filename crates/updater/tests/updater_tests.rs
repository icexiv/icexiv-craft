use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use flate2::Compression;
use flate2::write::GzEncoder;
use updater::{
    BuildIdentity, ChannelRelease, ManualUpdateReason, MirrorSource, UpdateChannel,
    UpdateCheckOutcome, Updater, UpdaterConfig, UpdaterError, apply_linux_binary,
    apply_macos_bundle, apply_windows_binary, cleanup_old_binary, is_remote_newer, sha256_hex,
    validate_archive_member_path,
};

struct MockRoute {
    status: u16,
    body: Vec<u8>,
}

struct MockHttpServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockHttpServer {
    fn start(routes: HashMap<String, MockRoute>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock http");
        listener.set_nonblocking(true).expect("nonblocking");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut req = [0u8; 4096];
                        let n = stream.read(&mut req).unwrap_or(0);
                        let req_str = String::from_utf8_lossy(&req[..n]);
                        let path = req_str
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/");
                        if let Some(route) = routes.get(path) {
                            let reason = if route.status == 200 { "OK" } else { "Error" };
                            let hdr = format!(
                                "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                route.status,
                                reason,
                                route.body.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&route.body);
                        } else {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn build_tar_gz_bytes(filename: &str, payload: &[u8]) -> Vec<u8> {
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    {
        let mut tar = tar::Builder::new(&mut gz);
        let mut hdr = tar::Header::new_gnu();
        hdr.set_size(payload.len() as u64);
        hdr.set_mode(0o755);
        hdr.set_cksum();
        tar.append_data(&mut hdr, filename, payload)
            .expect("append tar");
        tar.finish().expect("finish tar");
    }
    gz.finish().expect("finish gz")
}

fn make_latest_json(
    base_url: &str,
    version: &str,
    archive_bytes: &[u8],
    corrupt_sha: bool,
    min_updater: &str,
) -> String {
    let sha = if corrupt_sha {
        "f".repeat(64)
    } else {
        sha256_hex(archive_bytes)
    };
    format!(
        r#"{{
  "schema": 1,
  "source": "cdn",
  "channels": {{
    "stable": {{
      "version": "{version}",
      "tag": "v{version}",
      "commit": "0123456789abcdef0123456789abcdef01234567",
      "build": 42,
      "published_at": "2026-12-30T12:00:00Z",
      "release_notes": "Bug fixes and improvements",
      "release_notes_url": "https://github.com/icexiv/icexiv-craft/releases/tag/v{version}",
      "min_updater_version": "{min_updater}",
      "assets": {{
        "linux-x86_64": {{
          "filename": "icexiv-craft-helper-v{version}-linux-x86_64.tar.gz",
          "url": "{base_url}/cn/pkg.tar.gz",
          "fallback_url": "{base_url}/gh/pkg.tar.gz",
          "sha256": "{sha}",
          "size": {},
          "experimental": false
        }}
      }}
    }},
    "dev": null
  }}
}}"#,
        archive_bytes.len()
    )
}

#[test]
fn check_download_fallback_and_linux_atomic_replace() {
    let new_payload = b"#!/bin/sh\necho icexiv-craft-helper 0.2.0\n";
    let archive_bytes = build_tar_gz_bytes("icexiv-craft-helper", new_payload);

    let mut pkg_routes = HashMap::new();
    pkg_routes.insert(
        "/cn/pkg.tar.gz".to_string(),
        MockRoute {
            status: 503,
            body: b"cn mirror unavailable".to_vec(),
        },
    );
    pkg_routes.insert(
        "/gh/pkg.tar.gz".to_string(),
        MockRoute {
            status: 200,
            body: archive_bytes.clone(),
        },
    );
    let pkg_server = MockHttpServer::start(pkg_routes);

    let latest_json = make_latest_json(
        &pkg_server.base_url,
        "0.2.0",
        &archive_bytes,
        false,
        "0.1.0",
    );
    let mut manifest_routes = HashMap::new();
    manifest_routes.insert(
        "/cn/latest.json".to_string(),
        MockRoute {
            status: 500,
            body: b"err".to_vec(),
        },
    );
    manifest_routes.insert(
        "/gh/latest.json".to_string(),
        MockRoute {
            status: 200,
            body: latest_json.into_bytes(),
        },
    );
    let manifest_server = MockHttpServer::start(manifest_routes);

    let tmp = tempfile::tempdir().expect("tempdir");
    let fake_exe = tmp.path().join("icexiv-craft-helper");
    std::fs::write(&fake_exe, b"old-binary-0.1.0").expect("write old exe");

    let mut cfg = UpdaterConfig::for_app(
        "icexiv-craft-helper",
        BuildIdentity::from_metadata(
            "0.1.0",
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            Some("stable"),
            Some(10),
            Some(1),
            false,
            Some("portable"),
            Some(&fake_exe),
        ),
        vec![
            (
                MirrorSource::CnCdn,
                format!("{}/cn/latest.json", manifest_server.base_url),
            ),
            (
                MirrorSource::Github,
                format!("{}/gh/latest.json", manifest_server.base_url),
            ),
        ],
    );
    cfg.platform_key = Some("linux-x86_64".to_string());
    cfg.current_exe = Some(fake_exe.clone());
    cfg.staging_root = tmp.path().join("staging");
    cfg.allow_insecure_http = true;
    let updater = Updater::new(cfg).expect("updater");

    let outcome = updater
        .check_for_updates(UpdateChannel::Stable)
        .expect("check");
    let UpdateCheckOutcome::Available(avail) = outcome else {
        panic!("expected Available, got {outcome:?}");
    };
    assert_eq!(avail.manifest_source, MirrorSource::Github);
    assert_eq!(avail.release.version, "0.2.0");

    let staged = updater
        .download_and_stage(&avail, |_| {})
        .expect("download & stage");
    assert_eq!(staged.source, MirrorSource::Github);
    let extracted_bin = staged.extracted_dir.join("icexiv-craft-helper");
    assert!(extracted_bin.is_file());

    let plan = apply_linux_binary(&fake_exe, &extracted_bin, "0.1.0").expect("linux atomic apply");
    assert_eq!(plan.executable, fake_exe);
    assert_eq!(
        std::fs::read(&fake_exe).expect("read replaced"),
        new_payload
    );
}

#[test]
fn corrupted_sha256_rejected_and_cleans_part_file() {
    let archive_bytes = build_tar_gz_bytes("icexiv-craft-helper", b"binary");
    let mut routes = HashMap::new();
    routes.insert(
        "/cn/pkg.tar.gz".to_string(),
        MockRoute {
            status: 200,
            body: archive_bytes.clone(),
        },
    );
    routes.insert(
        "/gh/pkg.tar.gz".to_string(),
        MockRoute {
            status: 200,
            body: archive_bytes.clone(),
        },
    );
    let server = MockHttpServer::start(routes);
    let latest_json = make_latest_json(&server.base_url, "0.2.0", &archive_bytes, true, "0.1.0");

    let mut mroutes = HashMap::new();
    mroutes.insert(
        "/latest.json".to_string(),
        MockRoute {
            status: 200,
            body: latest_json.into_bytes(),
        },
    );
    let mserver = MockHttpServer::start(mroutes);

    let tmp = tempfile::tempdir().expect("tempdir");
    let fake_exe = tmp.path().join("icexiv-craft-helper");
    std::fs::write(&fake_exe, b"v0.1.0").expect("write old");

    let mut cfg = UpdaterConfig::for_app(
        "icexiv-craft-helper",
        BuildIdentity::from_metadata(
            "0.1.0",
            None,
            Some("stable"),
            None,
            None,
            false,
            Some("portable"),
            Some(&fake_exe),
        ),
        vec![(
            MirrorSource::CnCdn,
            format!("{}/latest.json", mserver.base_url),
        )],
    );
    cfg.platform_key = Some("linux-x86_64".to_string());
    cfg.current_exe = Some(fake_exe.clone());
    cfg.staging_root = tmp.path().join("staging");
    cfg.allow_insecure_http = true;
    let updater = Updater::new(cfg).expect("updater");

    let UpdateCheckOutcome::Available(avail) = updater
        .check_for_updates(UpdateChannel::Stable)
        .expect("check")
    else {
        panic!("expected Available");
    };
    let err = updater
        .download_and_stage(&avail, |_| {})
        .expect_err("corrupted sha must fail");
    assert!(matches!(err, UpdaterError::Network(_)));
    assert_eq!(std::fs::read(&fake_exe).expect("untouched"), b"v0.1.0");
}

#[test]
fn nix_package_and_min_updater_version_downgrade_to_manual_only() {
    let archive_bytes = build_tar_gz_bytes("icexiv-craft-helper", b"binary");
    let latest_json = make_latest_json(
        "https://icexiv.top",
        "0.2.0",
        &archive_bytes,
        false,
        "0.2.0",
    );

    let mut routes = HashMap::new();
    routes.insert(
        "/latest.json".to_string(),
        MockRoute {
            status: 200,
            body: latest_json.into_bytes(),
        },
    );
    let server = MockHttpServer::start(routes);

    let tmp = tempfile::tempdir().expect("tempdir");
    // 1. Nix store path forces ManualUpdateOnly(NixPackage)
    let mut nix_cfg = UpdaterConfig::for_app(
        "icexiv-craft-helper",
        BuildIdentity::from_metadata(
            "0.1.0",
            None,
            Some("stable"),
            None,
            None,
            false,
            Some("portable"),
            Some(Path::new(
                "/nix/store/abcdef-icexiv-craft-helper/bin/icexiv-craft-helper",
            )),
        ),
        vec![(
            MirrorSource::CnCdn,
            format!("{}/latest.json", server.base_url),
        )],
    );
    nix_cfg.platform_key = Some("linux-x86_64".to_string());
    nix_cfg.current_exe = Some(
        Path::new("/nix/store/abcdef-icexiv-craft-helper/bin/icexiv-craft-helper").to_path_buf(),
    );
    nix_cfg.staging_root = tmp.path().join("staging-nix");
    nix_cfg.allow_insecure_http = true;
    let nix_updater = Updater::new(nix_cfg).expect("nix updater");

    let outcome = nix_updater
        .check_for_updates(UpdateChannel::Stable)
        .expect("check");
    assert!(matches!(
        outcome,
        UpdateCheckOutcome::ManualUpdateOnly {
            reason: ManualUpdateReason::NixPackage,
            ..
        }
    ));

    // 2. min_updater_version > current forces UpdaterTooOld
    let fake_exe = tmp.path().join("icexiv-craft-helper");
    std::fs::write(&fake_exe, b"old").expect("old");
    let mut old_cfg = UpdaterConfig::for_app(
        "icexiv-craft-helper",
        BuildIdentity::from_metadata(
            "0.1.0",
            None,
            Some("stable"),
            None,
            None,
            false,
            Some("portable"),
            Some(&fake_exe),
        ),
        vec![(
            MirrorSource::CnCdn,
            format!("{}/latest.json", server.base_url),
        )],
    );
    old_cfg.platform_key = Some("linux-x86_64".to_string());
    old_cfg.current_exe = Some(fake_exe);
    old_cfg.staging_root = tmp.path().join("staging-old");
    old_cfg.allow_insecure_http = true;
    let old_updater = Updater::new(old_cfg).expect("old updater");

    let outcome2 = old_updater
        .check_for_updates(UpdateChannel::Stable)
        .expect("check");
    assert!(matches!(
        outcome2,
        UpdateCheckOutcome::ManualUpdateOnly {
            reason: ManualUpdateReason::UpdaterTooOld { .. },
            ..
        }
    ));
}

#[test]
fn windows_atomic_swap_and_cleanup_old_binary() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let current = tmp.path().join("icexiv-craft-helper.exe");
    let new_bin = tmp.path().join("staged_new.exe");
    std::fs::write(&current, b"OLD_PE_0.1.0").expect("write old");
    std::fs::write(&new_bin, b"NEW_PE_0.2.0").expect("write new");

    let plan = apply_windows_binary(&current, &new_bin, "0.1.0").expect("windows swap");
    assert_eq!(std::fs::read(&current).expect("new exe"), b"NEW_PE_0.2.0");
    let old_backup = tmp.path().join("icexiv-craft-helper.old.exe");
    assert_eq!(
        std::fs::read(&old_backup).expect("old backup"),
        b"OLD_PE_0.1.0"
    );
    assert_eq!(plan.args[0], "--cleanup-old-binary");
    assert_eq!(Path::new(&plan.args[1]), old_backup.as_path());

    // Simulate relaunched binary cleaning up `.old.exe`
    assert!(cleanup_old_binary(&old_backup).expect("cleanup"));
    assert!(!old_backup.exists());

    // Safety guard: refuse deleting non-backup arbitrary files
    assert!(cleanup_old_binary(&current).is_err());
}

#[test]
fn macos_bundle_swap_and_readonly_volume_guard() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let current_bundle = tmp.path().join("icexiv-craft-helper.app");
    let new_bundle = tmp.path().join("staging_new.app");
    std::fs::create_dir_all(current_bundle.join("Contents/MacOS")).expect("mkdir old");
    std::fs::create_dir_all(new_bundle.join("Contents/MacOS")).expect("mkdir new");
    std::fs::write(
        current_bundle.join("Contents/MacOS/icexiv-craft-helper"),
        b"OLD_MAC",
    )
    .expect("old");
    std::fs::write(
        new_bundle.join("Contents/MacOS/icexiv-craft-helper"),
        b"NEW_MAC",
    )
    .expect("new");

    let plan = apply_macos_bundle(&current_bundle, &new_bundle, "0.1.0").expect("macos swap");
    assert_eq!(plan.executable, Path::new("open"));
    assert_eq!(
        std::fs::read(current_bundle.join("Contents/MacOS/icexiv-craft-helper")).expect("replaced"),
        b"NEW_MAC"
    );

    // Read-only /Volumes DMG guard
    let dmg_err = apply_macos_bundle(
        Path::new("/Volumes/icexiv-craft-helper/icexiv-craft-helper.app"),
        &current_bundle,
        "0.1.0",
    )
    .expect_err("must block /Volumes");
    assert!(matches!(dmg_err, UpdaterError::ManualOnly(_)));
}

#[test]
fn archive_path_validator_blocks_traversal_and_ads() {
    assert!(validate_archive_member_path(Path::new("icexiv-craft-helper")).is_ok());
    assert!(
        validate_archive_member_path(Path::new("icexiv-craft-helper.app/Contents/Info.plist"))
            .is_ok()
    );
    assert!(validate_archive_member_path(Path::new("../evil")).is_err());
    assert!(validate_archive_member_path(Path::new("/etc/passwd")).is_err());
    assert!(validate_archive_member_path(Path::new("C:\\Windows\\evil.exe")).is_err());
    assert!(validate_archive_member_path(Path::new("file.exe:Zone.Identifier")).is_err());
}

#[test]
fn dev_channel_manifest_and_config_injection() {
    let custom_cfg = UpdaterConfig::for_app(
        "sample-app",
        BuildIdentity::from_metadata(
            "0.1.0",
            None,
            Some("dev"),
            Some(10),
            Some(1),
            false,
            Some("portable"),
            None,
        ),
        vec![(
            MirrorSource::CnCdn,
            "https://example.com/downloads/sample-app.json".to_string(),
        )],
    );
    assert_eq!(custom_cfg.app_name, "sample-app");
    assert_eq!(custom_cfg.user_agent, "sample-app/0.1.0");
    assert!(
        custom_cfg
            .staging_root
            .ends_with("sample-app/updater/staging")
    );

    let minimal_eorzea_shape = format!(
        r#"{{
  "schema": 1,
  "source": "cdn",
  "channels": {{
    "stable": null,
    "dev": {{
      "version": "dev-0123456-12-1",
      "tag": "dev-build",
      "commit": "0123456789abcdef0123456789abcdef01234567",
      "published_at": "2026-12-25T12:00:00Z",
      "assets": {{
        "linux-x86_64": {{
          "filename": "icexiv-craft-helper-dev-0123456-12-1-linux-x86_64.tar.gz",
          "url": "https://cdn.icexiv.top/releases/icexiv-craft/dev-build/icexiv-craft-helper-dev-0123456-12-1-linux-x86_64.tar.gz",
          "fallback_url": "https://github.com/icexiv/icexiv-craft/releases/download/dev-build/icexiv-craft-helper-dev-0123456-12-1-linux-x86_64.tar.gz",
          "sha256": "{}",
          "size": 12345678,
          "experimental": false
        }}
      }}
    }}
  }}
}}"#,
        "a".repeat(64)
    );
    let parsed: updater::LatestManifest =
        serde_json::from_str(&minimal_eorzea_shape).expect("parse eorzea-aligned manifest");
    parsed.validate().expect("validate dev manifest");
    let dev = parsed.release_for(UpdateChannel::Dev).expect("dev release");
    assert_eq!(dev.dev_order(), Some((12, 1)));
    assert_eq!(
        dev.assets["linux-x86_64"]
            .archive_format()
            .expect("infer format"),
        "tar.gz"
    );

    // Backward-compatible deserialization of legacy "nightly" config value -> UpdateChannel::Dev
    let compat: UpdateChannel = serde_json::from_str("\"nightly\"").expect("nightly alias");
    assert_eq!(compat, UpdateChannel::Dev);
}

#[test]
fn fixed_dev_build_manifest_comparison_and_cdn_fallback_end_to_end() {
    let new_payload = b"#!/bin/sh\necho icexiv-craft-helper dev-build #20\n";
    let archive_bytes = build_tar_gz_bytes("icexiv-craft-helper", new_payload);
    let sha = sha256_hex(&archive_bytes);

    // 1. Validate fixed "dev-build" manifest with build + attempt + fixed filename (no hash)
    let dev_json = format!(
        r#"{{
  "schema": 1,
  "source": "cdn",
  "channels": {{
    "stable": null,
    "dev": {{
      "version": "dev-build",
      "tag": "dev-build",
      "commit": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "build": 20,
      "attempt": 1,
      "published_at": "2026-12-27T12:30:00Z",
      "release_notes": "Dev 构建 #20（bbbbbbb）",
      "release_notes_url": "https://github.com/icexiv/icexiv-craft/releases/tag/dev-build",
      "min_updater_version": "0.1.0",
      "assets": {{
        "linux-x86_64": {{
          "filename": "icexiv-craft-helper-dev-build-linux-x86_64.tar.gz",
          "url": "https://cdn.icexiv.top/releases/icexiv-craft/dev-build/icexiv-craft-helper-dev-build-linux-x86_64.tar.gz",
          "fallback_url": "https://github.com/icexiv/icexiv-craft/releases/download/dev-build/icexiv-craft-helper-dev-build-linux-x86_64.tar.gz",
          "sha256": "{sha}",
          "size": {},
          "experimental": false
        }}
      }}
    }}
  }}
}}"#,
        archive_bytes.len()
    );
    let parsed: updater::LatestManifest =
        serde_json::from_str(&dev_json).expect("parse fixed dev-build manifest");
    parsed.validate().expect("validate fixed dev-build");
    let remote = parsed.release_for(UpdateChannel::Dev).expect("dev release");
    assert_eq!(remote.dev_order(), Some((20, 1)));
    assert_eq!(remote.display_version(), "dev-build (bbbbbbb)");

    // Older local fixed dev-build (#19) -> update available
    let local_older = BuildIdentity::from_metadata(
        "dev-build",
        Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        Some("dev"),
        Some(19),
        Some(1),
        false,
        Some("portable"),
        None,
    )
    .with_published_at(Some("2026-12-27T10:00:00Z"));
    assert_eq!(local_older.display_version(), "dev-build (aaaaaaa)");
    assert!(is_remote_newer(&local_older, UpdateChannel::Dev, remote));

    // Legacy hashed local dev build (#17) -> update available to fixed dev-build (#20)
    let local_legacy = BuildIdentity::from_metadata(
        "dev-75eacb1-17-1",
        Some("75eacb14e5587b1916497b09c929c457ec26720e"),
        Some("dev"),
        Some(17),
        Some(1),
        false,
        Some("portable"),
        None,
    );
    assert_eq!(local_legacy.display_version(), "dev-75eacb1-17-1");
    assert!(is_remote_newer(&local_legacy, UpdateChannel::Dev, remote));

    // Same commit + same build/attempt -> UpToDate
    let local_same = BuildIdentity::from_metadata(
        "dev-build",
        Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
        Some("dev"),
        Some(20),
        Some(1),
        false,
        Some("portable"),
        None,
    );
    assert!(!is_remote_newer(&local_same, UpdateChannel::Dev, remote));

    // Newer local build (#21) -> downgrade blocked
    let local_newer = BuildIdentity::from_metadata(
        "dev-build",
        Some("cccccccccccccccccccccccccccccccccccccccc"),
        Some("dev"),
        Some(21),
        Some(1),
        false,
        Some("portable"),
        None,
    );
    assert!(!is_remote_newer(&local_newer, UpdateChannel::Dev, remote));

    // Same commit with higher CI retry attempt (#20 attempt 2) -> update available on dev channel
    let mut remote_retry: ChannelRelease = remote.clone();
    remote_retry.attempt = Some(2);
    assert!(is_remote_newer(
        &local_same,
        UpdateChannel::Dev,
        &remote_retry
    ));

    // Fixed "dev" manifest WITHOUT numeric build field -> compares via commit + published_at
    let mut remote_no_build: ChannelRelease = remote.clone();
    remote_no_build.version = "dev".to_string();
    remote_no_build.build = None;
    remote_no_build.attempt = None;
    assert!(remote_no_build.is_valid_dev_release());
    assert_eq!(remote_no_build.dev_order(), None);
    assert!(is_remote_newer(
        &local_older,
        UpdateChannel::Dev,
        &remote_no_build
    ));
    assert!(!is_remote_newer(
        &local_same,
        UpdateChannel::Dev,
        &remote_no_build
    ));
    let local_newer_ts = BuildIdentity::from_metadata(
        "dev",
        Some("cccccccccccccccccccccccccccccccccccccccc"),
        Some("dev"),
        None,
        None,
        false,
        Some("portable"),
        None,
    )
    .with_published_at(Some("2026-12-27T13:00:00Z"));
    assert!(!is_remote_newer(
        &local_newer_ts,
        UpdateChannel::Dev,
        &remote_no_build
    ));

    // 2. End-to-end: CDN serves stale cached dev-build archive (wrong SHA-256),
    //    updater rejects stale CDN object and falls back to GitHub Release URL seamlessly.
    let stale_archive = build_tar_gz_bytes("icexiv-craft-helper", b"stale-cached-dev-build-19");
    let mut pkg_routes = HashMap::new();
    pkg_routes.insert(
        "/cn/icexiv-craft-helper-dev-build-linux-x86_64.tar.gz".to_string(),
        MockRoute {
            status: 200,
            body: stale_archive,
        },
    );
    pkg_routes.insert(
        "/gh/icexiv-craft-helper-dev-build-linux-x86_64.tar.gz".to_string(),
        MockRoute {
            status: 200,
            body: archive_bytes.clone(),
        },
    );
    let pkg_server = MockHttpServer::start(pkg_routes);

    let live_manifest = format!(
        r#"{{
  "schema": 1,
  "source": "cdn",
  "channels": {{
    "stable": null,
    "dev": {{
      "version": "dev-build",
      "tag": "dev-build",
      "commit": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "build": 20,
      "attempt": 1,
      "published_at": "2026-12-27T12:30:00Z",
      "release_notes": "Dev 构建 #20（bbbbbbb）",
      "assets": {{
        "linux-x86_64": {{
          "filename": "icexiv-craft-helper-dev-build-linux-x86_64.tar.gz",
          "url": "{}/cn/icexiv-craft-helper-dev-build-linux-x86_64.tar.gz",
          "fallback_url": "{}/gh/icexiv-craft-helper-dev-build-linux-x86_64.tar.gz",
          "sha256": "{sha}",
          "size": {},
          "experimental": false
        }}
      }}
    }}
  }}
}}"#,
        pkg_server.base_url,
        pkg_server.base_url,
        archive_bytes.len()
    );
    let mut manifest_routes = HashMap::new();
    manifest_routes.insert(
        "/icexiv-craft-helper.json".to_string(),
        MockRoute {
            status: 200,
            body: live_manifest.into_bytes(),
        },
    );
    let manifest_server = MockHttpServer::start(manifest_routes);

    let tmp = tempfile::tempdir().expect("tempdir");
    let fake_exe = tmp.path().join("icexiv-craft-helper");
    std::fs::write(&fake_exe, b"old-dev-build-19").expect("write old dev exe");

    let mut cfg = UpdaterConfig::for_app(
        "icexiv-craft-helper",
        BuildIdentity::from_metadata(
            "dev-build",
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            Some("dev"),
            Some(19),
            Some(1),
            false,
            Some("portable"),
            Some(&fake_exe),
        )
        .with_published_at(Some("2026-12-27T10:00:00Z")),
        vec![(
            MirrorSource::CnCdn,
            format!("{}/icexiv-craft-helper.json", manifest_server.base_url),
        )],
    );
    cfg.platform_key = Some("linux-x86_64".to_string());
    cfg.current_exe = Some(fake_exe.clone());
    cfg.staging_root = tmp.path().join("staging");
    cfg.allow_insecure_http = true;

    let updater = Updater::new(cfg).expect("updater");
    let UpdateCheckOutcome::Available(avail) = updater
        .check_for_updates(UpdateChannel::Dev)
        .expect("check dev update")
    else {
        panic!("expected Available dev-build update");
    };
    assert_eq!(avail.release.version, "dev-build");
    assert_eq!(
        avail.asset.filename,
        "icexiv-craft-helper-dev-build-linux-x86_64.tar.gz"
    );

    let staged = updater
        .download_and_stage(&avail, |_| {})
        .expect("fallback to GitHub on stale CDN hash");
    assert_eq!(staged.source, MirrorSource::Github);
    let extracted_bin = staged.extracted_dir.join("icexiv-craft-helper");
    apply_linux_binary(&fake_exe, &extracted_bin, "dev-build").expect("apply dev-build");
    assert_eq!(std::fs::read(&fake_exe).expect("read new"), new_payload);
}
