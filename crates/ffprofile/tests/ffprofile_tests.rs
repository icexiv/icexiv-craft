use ffprofile::{
    ConfigDirResolveError, LocatedPath, LocationSource, config_dir_from_process_path,
    config_dirs_from_game_dir, discover_characters, game_dir_from_process_path,
    is_valid_config_dir, locate_windows_config_dirs_from_roots, parse_eorzea_config,
    parse_steam_libraryfolders_vdf, parse_xivlauncher_game_path, resolve_config_dir_input,
    sanitize_path_input,
};
#[cfg(target_os = "linux")]
use ffprofile::{FfxivDataLocator, LinuxDataLocator};

#[test]
fn parse_eorzea_config_extracts_game_path_and_prefix() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cfg_path = tmp.path().join("config.toml");
    std::fs::write(
        &cfg_path,
        r#"
game_path = "/games/ffxiv"
prefix = "/games/wine-prefix"
gamemode = true
"#,
    )
    .expect("write config");
    let parsed = parse_eorzea_config(&cfg_path).expect("parse eorzea config");
    assert_eq!(
        parsed.game_path.as_deref(),
        Some(std::path::Path::new("/games/ffxiv"))
    );
    assert_eq!(
        parsed.prefix.as_deref(),
        Some(std::path::Path::new("/games/wine-prefix"))
    );
}

#[cfg(target_os = "linux")]
#[test]
fn linux_locator_discovers_eorzea_prefix_and_sqpack() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path();
    let eorzea_dir = home.join(".eorzea");
    let prefix_cfg = eorzea_dir.join(
        "prefix/drive_c/users/steamuser/Documents/My Games/FINAL FANTASY XIV - A Realm Reborn",
    );
    let game_dir = home.join("MyFfxiv");
    let sqpack = game_dir.join("game/sqpack");

    std::fs::create_dir_all(&prefix_cfg).expect("mkdir cfg");
    std::fs::write(prefix_cfg.join("FFXIV.cfg"), b"dummy").expect("write cfg");
    std::fs::create_dir_all(sqpack.join("ffxiv")).expect("mkdir sqpack/ffxiv");
    std::fs::write(
        eorzea_dir.join("config.toml"),
        format!("game_path = \"{}\"\n", game_dir.display()),
    )
    .expect("write eorzea config");

    let locator = LinuxDataLocator::with_home(home.to_path_buf());
    let cfg_dirs = locator.locate_config_dirs(None);
    assert_eq!(cfg_dirs.len(), 1);
    assert_eq!(cfg_dirs[0].path, prefix_cfg);
    assert_eq!(cfg_dirs[0].source, LocationSource::EorzeaConfig);

    let installs = locator.locate_game_installs(None);
    assert_eq!(installs.len(), 1);
    assert_eq!(installs[0].path, game_dir);
    assert_eq!(locator.locate_sqpack_dir(&installs[0].path), Some(sqpack));
}

#[cfg(target_os = "linux")]
#[test]
fn linux_locator_prefers_eorzea_game_subdir_my_games() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path();
    let eorzea_dir = home.join(".eorzea");
    let custom_game = home.join("CustomFfxivMount");
    let nested_cfg = custom_game.join("game/My Games/FINAL FANTASY XIV - A Realm Reborn");
    let legacy_cfg = custom_game.join("My Games/FINAL FANTASY XIV - A Realm Reborn");

    std::fs::create_dir_all(&eorzea_dir).expect("mkdir eorzea");
    std::fs::create_dir_all(&nested_cfg).expect("mkdir nested cfg");
    std::fs::create_dir_all(&legacy_cfg).expect("mkdir legacy cfg");
    std::fs::write(nested_cfg.join("FFXIV.cfg"), b"nested").expect("write nested");
    std::fs::write(legacy_cfg.join("FFXIV.cfg"), b"legacy").expect("write legacy");
    std::fs::write(
        eorzea_dir.join("config.toml"),
        format!("game_path = \"{}\"\n", custom_game.display()),
    )
    .expect("write eorzea config");

    let locator = LinuxDataLocator::with_home(home.to_path_buf());
    let cfg_dirs = locator.locate_config_dirs(None);
    assert_eq!(cfg_dirs.len(), 2);
    assert_eq!(cfg_dirs[0].path, nested_cfg);
    assert_eq!(cfg_dirs[0].source, LocationSource::EorzeaConfig);
    assert_eq!(cfg_dirs[1].path, legacy_cfg);
    assert_eq!(cfg_dirs[1].source, LocationSource::EorzeaConfig);
}

#[test]
fn config_dir_validation_and_character_discovery() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(!is_valid_config_dir(dir.path()));

    let chr_a = dir.path().join("FFXIV_CHR0040000000000001");
    let chr_b = dir.path().join("FFXIV_CHR0040000000000002");
    std::fs::create_dir_all(&chr_a).unwrap();
    std::fs::create_dir_all(&chr_b).unwrap();
    std::fs::create_dir_all(dir.path().join("not_a_char")).unwrap();

    assert!(is_valid_config_dir(dir.path()));
    let chars = discover_characters(dir.path()).expect("discover");
    assert_eq!(chars.len(), 2);
    assert!(chars.iter().any(|c| c.id == "FFXIV_CHR0040000000000001"));
    assert!(chars.iter().any(|c| c.id == "FFXIV_CHR0040000000000002"));
}

#[test]
fn parse_steam_vdf_and_xivlauncher_game_path() {
    let vdf = r#"
"libraryfolders"
{
    "0"
    {
        "path"        "C:\\Program Files (x86)\\Steam"
        "label"       ""
    }
    "1"
    {
        "path"        "E:\\SteamLibrary"
    }
    "2"        "F:\\Games\\Steam"
}
"#;
    let libs = parse_steam_libraryfolders_vdf(vdf);
    assert_eq!(libs.len(), 3);
    assert_eq!(
        libs[0],
        std::path::PathBuf::from(r"C:\Program Files (x86)\Steam")
    );
    assert_eq!(libs[1], std::path::PathBuf::from(r"E:\SteamLibrary"));
    assert_eq!(libs[2], std::path::PathBuf::from(r"F:\Games\Steam"));

    let xl_json = r#"{
        "GamePath": "D:\\Games\\FINAL FANTASY XIV - A Realm Reborn",
        "IsAutologin": false
    }"#;
    assert_eq!(
        parse_xivlauncher_game_path(xl_json),
        Some(std::path::PathBuf::from(
            r"D:\Games\FINAL FANTASY XIV - A Realm Reborn"
        ))
    );
}

#[test]
fn resolve_config_dir_input_handles_all_five_levels_and_quoted_paths() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let game_root = tmp.path().join("FF14").join("最终幻想XIV");
    let game_dir = game_root.join("game");
    let my_games_dir = game_dir.join("My Games");
    let config_root = my_games_dir.join("FINAL FANTASY XIV - A Realm Reborn");
    let chr_dir = config_root.join("FFXIV_CHR0040000000000001");

    std::fs::create_dir_all(&chr_dir).expect("mkdir chr");
    std::fs::write(config_root.join("FFXIV.cfg"), b"dummy").expect("write cfg");

    // 1. Specific FFXIV_CHR* directory -> parent config root + preferred character ID
    let r1 = resolve_config_dir_input(&chr_dir).expect("resolve chr dir");
    assert_eq!(r1.config_dir, config_root);
    assert_eq!(
        r1.preferred_character_id.as_deref(),
        Some("FFXIV_CHR0040000000000001")
    );

    // 2. Direct config root (FINAL FANTASY XIV - A Realm Reborn)
    let r2 = resolve_config_dir_input(&config_root).expect("resolve config root");
    assert_eq!(r2.config_dir, config_root);
    assert_eq!(r2.preferred_character_id, None);

    // 3. My Games directory
    let r3 = resolve_config_dir_input(&my_games_dir).expect("resolve my games");
    assert_eq!(r3.config_dir, config_root);
    assert_eq!(r3.preferred_character_id, None);

    // 4. game directory
    let r4 = resolve_config_dir_input(&game_dir).expect("resolve game dir");
    assert_eq!(r4.config_dir, config_root);
    assert_eq!(r4.preferred_character_id, None);

    // 5. Game root directory (X:\FF14\最终幻想XIV)
    let r5 = resolve_config_dir_input(&game_root).expect("resolve game root");
    assert_eq!(r5.config_dir, config_root);
    assert_eq!(r5.preferred_character_id, None);

    // 6. Double-quoted path copied from Windows Explorer ("...") with surrounding spaces
    let quoted_str = format!("  \"{}\"  ", chr_dir.display());
    let sanitized = sanitize_path_input(&quoted_str).expect("sanitize quoted");
    assert_eq!(sanitized, chr_dir);
    let r6 = resolve_config_dir_input(std::path::Path::new(&quoted_str))
        .expect("resolve quoted chr dir");
    assert_eq!(r6.config_dir, config_root);
    assert_eq!(
        r6.preferred_character_id.as_deref(),
        Some("FFXIV_CHR0040000000000001")
    );

    // 7. Windows-style quoted string stripping even without filesystem check
    assert_eq!(
        sanitize_path_input(r#"  "D:\最终幻想XIV"  "#),
        Some(std::path::PathBuf::from(r"D:\最终幻想XIV"))
    );
    assert_eq!(sanitize_path_input("   \"\"   "), None);

    // 8. Nonexistent and invalid directories return explicit errors
    let missing = tmp.path().join("does-not-exist");
    assert!(matches!(
        resolve_config_dir_input(&missing),
        Err(ConfigDirResolveError::NotFound(_))
    ));
    let empty_dir = tmp.path().join("empty");
    std::fs::create_dir_all(&empty_dir).expect("mkdir empty");
    assert!(matches!(
        resolve_config_dir_input(&empty_dir),
        Err(ConfigDirResolveError::InvalidConfigDir(_))
    ));
}

#[test]
fn windows_locator_links_game_dirs_and_running_process_path() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let game_root = tmp.path().join("Games").join("最终幻想XIV");
    let game_dir = game_root.join("game");
    let sqpack_dir = game_dir.join("sqpack");
    let cn_cfg_dir = game_dir.join("My Games/FINAL FANTASY XIV - A Realm Reborn");
    std::fs::create_dir_all(sqpack_dir.join("ffxiv")).expect("mkdir sqpack/ffxiv");
    std::fs::create_dir_all(&cn_cfg_dir).expect("mkdir cn cfg");
    std::fs::write(cn_cfg_dir.join("FFXIV.cfg"), b"cfg").expect("write cfg");

    // 1. Direct game-dir linkage
    assert_eq!(
        config_dirs_from_game_dir(&game_root),
        vec![cn_cfg_dir.clone()]
    );
    assert_eq!(
        config_dirs_from_game_dir(&game_dir),
        vec![cn_cfg_dir.clone()]
    );

    // 2. Windows locator helper discovers config from explicit_game and auto-scanned game installs
    let from_explicit =
        locate_windows_config_dirs_from_roots(None, Some(&game_root), &[], &[], &[]);
    assert_eq!(from_explicit.len(), 1);
    assert_eq!(from_explicit[0].path, cn_cfg_dir);
    assert_eq!(from_explicit[0].source, LocationSource::ExplicitOverride);
    assert_eq!(from_explicit[0].source.label_cn(), "手动指定");

    let installs = vec![LocatedPath {
        path: game_root.clone(),
        source: LocationSource::StandardPath,
    }];
    let from_installs = locate_windows_config_dirs_from_roots(None, None, &[], &[], &installs);
    assert_eq!(from_installs.len(), 1);
    assert_eq!(from_installs[0].path, cn_cfg_dir);
    assert_eq!(from_installs[0].source, LocationSource::StandardPath);
    assert_eq!(from_installs[0].source.label_cn(), "自动检测");

    // 3. Running ffxiv_dx11.exe process path auto-derives config dir and game root
    let exe_path = game_dir.join("ffxiv_dx11.exe");
    assert_eq!(
        config_dir_from_process_path(&exe_path),
        Some(cn_cfg_dir.clone())
    );
    assert_eq!(game_dir_from_process_path(&exe_path), Some(game_root));
    assert_eq!(
        LocationSource::RunningProcess.label_cn(),
        "从运行中的游戏定位"
    );
}

#[test]
fn xlcore_ini_and_config_dir_reverse_locate_game_sqpack() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let game_root = tmp.path().join("custom_ffxiv");
    let sqpack = game_root.join("game").join("sqpack");
    let cn_cfg = game_root
        .join("game")
        .join("My Games")
        .join("FINAL FANTASY XIV - A Realm Reborn");
    std::fs::create_dir_all(sqpack.join("ffxiv")).expect("mkdir sqpack/ffxiv");
    std::fs::create_dir_all(&cn_cfg).expect("mkdir cn_cfg");

    // 1. game_dir_from_config_dir climbs from CN config dir to game root
    assert_eq!(
        ffprofile::game_dir_from_config_dir(&cn_cfg),
        Some(game_root.clone())
    );
    assert_eq!(
        ffprofile::game_dir_from_config_dir(&cn_cfg.join("FFXIV_CHR0040000000000001")),
        Some(game_root.clone())
    );

    // 2. parse_xlcore_launcher_ini_game_path parses GamePath=...
    let ini = format!(
        "# XIVLauncher Core\nIsAutologin=false\nGamePath={}\n",
        game_root.display()
    );
    assert_eq!(
        ffprofile::parse_xlcore_launcher_ini_game_path(&ini),
        Some(game_root.clone())
    );

    // 3. LinuxDataLocator discovers game install via ~/.xlcore/launcher.ini and Steam libraryfolders.vdf
    #[cfg(target_os = "linux")]
    {
        let fake_home = tmp.path().join("fake_home");
        let xlcore_dir = fake_home.join(".xlcore");
        std::fs::create_dir_all(&xlcore_dir).expect("mkdir xlcore");
        std::fs::write(xlcore_dir.join("launcher.ini"), &ini).expect("write launcher.ini");

        let steam_lib = tmp.path().join("steam_lib");
        let steam_game = steam_lib.join("steamapps/common/FINAL FANTASY XIV Online");
        std::fs::create_dir_all(steam_game.join("game/sqpack/ffxiv"))
            .expect("mkdir steam sqpack/ffxiv");
        let steam_vdf_dir = fake_home.join(".local/share/Steam/steamapps");
        std::fs::create_dir_all(&steam_vdf_dir).expect("mkdir vdf dir");
        std::fs::write(
            steam_vdf_dir.join("libraryfolders.vdf"),
            format!(
                "\"libraryfolders\"\n{{\n  \"0\"\n  {{\n    \"path\"\t\t\"{}\"\n  }}\n}}\n",
                steam_lib.display()
            ),
        )
        .expect("write vdf");

        let loc = ffprofile::LinuxDataLocator::with_home(fake_home);
        let installs = loc.locate_game_installs(None);
        assert!(
            installs
                .iter()
                .any(|p| p.path == game_root && p.source == LocationSource::XivLauncher),
            "expected xlcore launcher.ini game install in {installs:?}"
        );
        assert!(
            installs
                .iter()
                .any(|p| p.path == steam_game && p.source == LocationSource::Steam),
            "expected Steam library game install in {installs:?}"
        );
    }
}
