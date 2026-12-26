#[cfg(target_os = "linux")]
use ffprofile::{FfxivDataLocator, LinuxDataLocator, LocationSource};
use ffprofile::{
    discover_characters, is_valid_config_dir, parse_eorzea_config, parse_steam_libraryfolders_vdf,
    parse_xivlauncher_game_path,
};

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
    std::fs::create_dir_all(&sqpack).expect("mkdir sqpack");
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
