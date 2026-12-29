use std::path::PathBuf;

use craft_sim::{DoHJob, ExpertAction as Action};
use ffprofile::{
    AddonGeometryProjector, ControlDat, ControlMode, DatFile, FfxivProfileSnapshot, FileTimestamps,
    GeometryCalibration,
};
use icexiv_data::dat::{
    AddonAnchor, AddonData, CommonDat, FfxivCfg, HotbarCommandType, HotbarData, HotbarGridLayout,
    KeyModifiers, KeybindData, Shortcut, XivKeyCode, addon_name_crc,
};
use vision::{ActionDispatch, SkillDispatchTable, action_binding_id, resolve_hotbar_action};

fn build_synthetic_hotbar(entries: &[(u32, u8, u8, u8, HotbarCommandType)]) -> Vec<u8> {
    let payload_len = entries.len() * 8;
    let mut raw = Vec::with_capacity(16 + payload_len);
    raw.extend_from_slice(&0x0004_0002u32.to_le_bytes());
    raw.extend_from_slice(&(payload_len as u32).to_le_bytes());
    raw.extend_from_slice(&(payload_len as u32).to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    for &(cmd_id, job_id, bar_id, slot_id, cmd_type) in entries {
        let mut slot = [0u8; 8];
        slot[0..4].copy_from_slice(&cmd_id.to_le_bytes());
        slot[4] = job_id;
        slot[5] = bar_id;
        slot[6] = slot_id;
        slot[7] = cmd_type.to_raw();
        for b in &mut slot {
            *b ^= 0x31;
        }
        raw.extend_from_slice(&slot);
    }
    raw
}

fn build_synthetic_keybind(entries: &[(&str, &str)]) -> Vec<u8> {
    let mut plain = Vec::new();
    for &(name, val) in entries {
        plain.push(b'T');
        let name_len = (name.len() + 1) as u16;
        plain.extend_from_slice(&name_len.to_le_bytes());
        plain.extend_from_slice(name.as_bytes());
        plain.push(0);

        plain.push(b'C');
        let val_len = (val.len() + 1) as u16;
        plain.extend_from_slice(&val_len.to_le_bytes());
        plain.extend_from_slice(val.as_bytes());
        plain.push(0);
    }

    let mut raw = Vec::with_capacity(17 + plain.len());
    raw.extend_from_slice(&0x0065_0003u32.to_le_bytes());
    raw.extend_from_slice(&0x6000u32.to_le_bytes());
    raw.extend_from_slice(&(plain.len() as u32).to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    raw.push(0xFF);
    for b in plain {
        raw.push(b ^ 0x73);
    }
    raw
}

#[allow(clippy::too_many_arguments)]
fn encode_addon_entry(
    name: &str,
    x_pct: f32,
    y_pct: f32,
    scale: f32,
    flags: u32,
    width: u16,
    height: u16,
    anchor: AddonAnchor,
    vis: u8,
) -> [u8; 32] {
    let mut buf = [0u8; 32];
    buf[0..4].copy_from_slice(&addon_name_crc(name).to_le_bytes());
    buf[4..8].copy_from_slice(&x_pct.to_le_bytes());
    buf[8..12].copy_from_slice(&y_pct.to_le_bytes());
    buf[12..16].copy_from_slice(&scale.to_le_bytes());
    buf[16..20].copy_from_slice(&flags.to_le_bytes());
    buf[20..22].copy_from_slice(&width.to_le_bytes());
    buf[22..24].copy_from_slice(&height.to_le_bytes());
    buf[24] = anchor as u8;
    buf[25] = vis;
    buf[27] = 255;
    buf
}

fn build_synthetic_addon(entries: &[[u8; 32]]) -> Vec<u8> {
    let mut raw = vec![0u8; 0x70];
    raw[16..20].copy_from_slice(b"ADDN");
    raw[0x60..0x64].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        raw.extend_from_slice(entry);
    }
    raw.extend_from_slice(&16u32.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..4 {
        raw.extend_from_slice(&[0u8; 0x40]);
        raw.extend_from_slice(&entries[0]);
    }
    raw
}

#[test]
fn synthetic_hotbar_keybind_addon_and_dispatch_end_to_end() {
    let cfg = FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t0\n").expect("cfg parse");
    let common = CommonDat::parse("HotbarCommon01\t0\nHotbarCommon02\t0\nHotbarCommon05\t1\n")
        .expect("common parse");

    let (t_syn, id_syn) = action_binding_id(DoHJob::Crp, Action::BasicSynthesis).unwrap();
    let (t_inno, id_inno) = action_binding_id(DoHJob::Crp, Action::Innovation).unwrap();
    let (t_hasty, id_hasty) = action_binding_id(DoHJob::Crp, Action::HastyTouch).unwrap();

    let hotbar_bytes = build_synthetic_hotbar(&[
        (id_syn, DoHJob::Crp.class_job_id(), 0, 0, t_syn),
        (id_inno, DoHJob::Crp.class_job_id(), 1, 0, t_inno),
        (id_hasty, DoHJob::Crp.class_job_id(), 1, 5, t_hasty),
        (100002, 0, 4, 2, HotbarCommandType::CraftAction),
    ]);
    let hotbar = HotbarData::parse(&hotbar_bytes).expect("hotbar parse");

    let keybind_bytes = build_synthetic_keybind(&[
        ("HOTBAR_1_1", "31.00,00.00,"),
        ("HOTBAR_2_1", "31.02,00.00,"),
        ("HOTBAR_3_1", "31.04,00.00,"),
        ("HOTBAR_3_0", "52.01,00.00,"),
        ("OK", "60.00,85.00,"),
    ]);
    let keybind = KeybindData::parse(&keybind_bytes).expect("keybind parse");

    assert_eq!(keybind.hotbar_shortcut(0, 0).unwrap().to_string(), "1");
    assert_eq!(keybind.hotbar_shortcut(1, 0).unwrap().to_string(), "Ctrl+1");
    assert_eq!(keybind.hotbar_shortcut(2, 0).unwrap().to_string(), "Alt+1");
    assert_eq!(
        keybind.hotbar_shortcut(2, 9).unwrap().to_string(),
        "Shift+R"
    );
    assert_eq!(
        keybind
            .confirm_binding()
            .unwrap()
            .primary
            .unwrap()
            .modifiers,
        KeyModifiers::default()
    );
    assert_eq!(
        keybind.confirm_binding().unwrap().secondary.unwrap().key,
        XivKeyCode(0x85)
    );

    let addon_bytes = build_synthetic_addon(&[
        encode_addon_entry(
            "Synthesis",
            50.0,
            20.0,
            1.0,
            0,
            480,
            380,
            AddonAnchor::TopCenter,
            1,
        ),
        encode_addon_entry(
            "_ActionBar",
            50.0,
            95.0,
            1.0,
            0x0100,
            624,
            72,
            AddonAnchor::BottomCenter,
            1,
        ),
        encode_addon_entry(
            "_ActionBar01",
            50.0,
            85.0,
            1.0,
            0x0201,
            331,
            121,
            AddonAnchor::BottomCenter,
            1,
        ),
        encode_addon_entry(
            "_ActionBar04",
            80.0,
            90.0,
            1.0,
            0x0504,
            120,
            330,
            AddonAnchor::BottomRight,
            1,
        ),
    ]);
    let addon = AddonData::parse(&addon_bytes).expect("addon parse");
    assert_eq!(addon.current_hud_layout, 2);
    assert_eq!(
        addon.action_bar(0).unwrap().hotbar_layout(),
        Some(HotbarGridLayout::Grid1x12)
    );
    assert_eq!(
        addon.action_bar(1).unwrap().hotbar_layout(),
        Some(HotbarGridLayout::Grid2x6)
    );
    assert_eq!(
        addon.action_bar(4).unwrap().hotbar_layout(),
        Some(HotbarGridLayout::Grid6x2)
    );

    let projector = AddonGeometryProjector::new(
        &addon,
        &cfg,
        (1920, 1080),
        GeometryCalibration {
            dx: 10.0,
            dy: -5.0,
            eff_scale: 1.0,
        },
    );
    let syn_rect = projector.project_addon("Synthesis").unwrap();
    assert!((syn_rect.x - (960.0 + 10.0 - 240.0)).abs() < 0.01);
    assert!((syn_rect.y - (216.0 - 5.0)).abs() < 0.01);

    let slot0 = projector.project_hotbar_slot(1, 0).unwrap();
    let slot6 = projector.project_hotbar_slot(1, 6).unwrap();
    assert!(slot6.y > slot0.y);
    assert!((slot6.x - slot0.x).abs() < 0.01);

    let snapshot = FfxivProfileSnapshot {
        config_dir: Default::default(),
        character_id: "SYNTHETIC".to_string(),
        character_dir: Default::default(),
        cfg,
        common,
        hotbar,
        keybind,
        addon,
        control_mode: ControlMode::KeyboardMouse,
        control0: Some(ControlDat::with_hotbar_disp((1 << 0) | (1 << 1) | (1 << 4))),
        control1: None,
        gearset: None,
        file_timestamps: FileTimestamps::default(),
        loaded_at: std::time::SystemTime::now(),
    };

    let table = SkillDispatchTable::build(
        DoHJob::Crp,
        &snapshot,
        (1920, 1080),
        GeometryCalibration::default(),
    );
    assert!(matches!(
        table.get(Action::BasicSynthesis),
        ActionDispatch::Keybind {
            bar: 0,
            slot: 0,
            ..
        }
    ));
    assert!(matches!(
        table.get(Action::Innovation),
        ActionDispatch::Keybind {
            bar: 1,
            slot: 0,
            ..
        }
    ));
    assert!(matches!(
        table.get(Action::HastyTouch),
        ActionDispatch::HotbarClick {
            bar: 1,
            slot: 5,
            ..
        }
    ));
    assert!(matches!(
        table.get(Action::DaringTouch),
        ActionDispatch::HotbarClick {
            bar: 1,
            slot: 5,
            ..
        }
    ));
    assert!(matches!(
        table.get(Action::BasicTouch),
        ActionDispatch::HotbarClick {
            bar: 4,
            slot: 2,
            ..
        }
    ));

    let mask = table.action_mask();
    assert!(mask.has(Action::BasicSynthesis));
    assert!(mask.has(Action::Innovation));
    assert!(mask.has(Action::HastyTouch));
    assert!(mask.has(Action::DaringTouch));
    assert!(mask.has(Action::BasicTouch));
    assert!(!mask.has(Action::ByregotsBlessing));

    let mask_lv95 = table.action_mask_for_level(95);
    assert!(mask_lv95.has(Action::HastyTouch));
    assert!(!mask_lv95.has(Action::DaringTouch));
    let mask_lv96 = table.action_mask_for_level(96);
    assert!(mask_lv96.has(Action::HastyTouch));
    assert!(mask_lv96.has(Action::DaringTouch));
}

#[test]
fn geometry_projector_applies_ui_high_scale_and_hotbar_grid_centers() {
    let addon_bytes = build_synthetic_addon(&[
        encode_addon_entry(
            "Synthesis",
            46.0624,
            5.2352,
            1.0,
            0,
            476,
            379,
            AddonAnchor::TopCenter,
            0,
        ),
        encode_addon_entry(
            "_ActionBar",
            50.1337,
            94.9924,
            0.9,
            0x0100,
            624,
            72,
            AddonAnchor::BottomCenter,
            1,
        ),
        encode_addon_entry(
            "_ActionBar01",
            88.2032,
            88.8552,
            0.8,
            0x0201,
            331,
            121,
            AddonAnchor::BottomRight,
            1,
        ),
        encode_addon_entry(
            "_ActionBar02",
            66.1192,
            95.2941,
            0.9,
            0x0302,
            241,
            170,
            AddonAnchor::BottomCenter,
            1,
        ),
        encode_addon_entry(
            "_ActionBar04",
            77.2965,
            101.4706,
            0.8,
            0x0404,
            162,
            260,
            AddonAnchor::BottomRight,
            1,
        ),
        encode_addon_entry(
            "_ActionBar05",
            94.0116,
            95.9559,
            0.8,
            0x0505,
            117,
            358,
            AddonAnchor::BottomRight,
            1,
        ),
        encode_addon_entry(
            "_ActionBar09",
            100.2616,
            61.2491,
            1.0,
            0x0609,
            72,
            618,
            AddonAnchor::MiddleRight,
            1,
        ),
        encode_addon_entry(
            "ChatLog",
            0.0,
            99.6206,
            2.0 / 3.0,
            0,
            689,
            401,
            AddonAnchor::BottomLeft,
            0,
        ),
    ]);
    let addon = AddonData::parse(&addon_bytes).expect("addon parse");

    // 各档 UiHighScale 需在满足 FF14 最低分辨率门槛的画面上生效（150% >= 1728x972, 200% >= 2304x1296, 300% >= 3456x1944）
    for (ui_high, frame_size, expected_mult) in [
        (0u32, (3366u32, 1319u32), 1.0f32),
        (1, (3366, 1319), 1.5),
        (2, (2880, 1620), 2.0),
        (3, (3840, 2160), 3.0),
        // 分屏窄窗 1671×1319 低于 150% 门槛 (1728×972)，自动回退至 1.0
        (1, (1671, 1319), 1.0),
    ] {
        let cfg = FfxivCfg::parse(&format!("UiBaseScale\t2\nUiHighScale\t{ui_high}\n"))
            .expect("cfg parse");
        let proj =
            AddonGeometryProjector::new(&addon, &cfg, frame_size, GeometryCalibration::default());

        let syn = proj.project_addon("Synthesis").unwrap();
        assert!((syn.width - 476.0 * expected_mult).abs() < 0.05);
        assert!((syn.height - 379.0 * expected_mult).abs() < 0.05);
        let (syn_cx, _) = syn.center();
        assert!((syn_cx - 0.460624 * frame_size.0 as f32).abs() < 0.05);
        assert!((syn.y - 0.052352 * frame_size.1 as f32).abs() < 0.05);

        // 1x12 (_ActionBar)
        let hb0_rect = proj.project_addon("_ActionBar").unwrap();
        let s0 = proj.project_hotbar_slot(0, 0).unwrap();
        let s11 = proj.project_hotbar_slot(0, 11).unwrap();
        let eff_hb1 = 0.9 * expected_mult;
        assert!((s0.width - 45.0 * eff_hb1).abs() < 0.05);
        assert!((s0.height - 44.0 * eff_hb1).abs() < 0.05);
        assert!((s0.center().0 - (hb0_rect.x + 70.0 * eff_hb1)).abs() < 0.05);
        assert!((s0.center().1 - (hb0_rect.y + 36.0 * eff_hb1)).abs() < 0.05);
        assert!((s11.center().0 - s0.center().0 - 11.0 * 45.0 * eff_hb1).abs() < 0.1);
        assert!((s11.center().1 - s0.center().1).abs() < 0.01);

        // 2x6 (_ActionBar01)
        let hb1_rect = proj.project_addon("_ActionBar01").unwrap();
        let b1_0 = proj.project_hotbar_slot(1, 0).unwrap();
        let b1_1 = proj.project_hotbar_slot(1, 1).unwrap();
        let b1_6 = proj.project_hotbar_slot(1, 6).unwrap();
        let b1_11 = proj.project_hotbar_slot(1, 11).unwrap();
        let eff_hb2 = 0.8 * expected_mult;
        assert!((b1_0.center().0 - (hb1_rect.x + 70.0 * eff_hb2)).abs() < 0.05);
        assert!((b1_0.center().1 - (hb1_rect.y + 36.0 * eff_hb2)).abs() < 0.05);
        assert!((b1_1.center().0 - b1_0.center().0 - 45.0 * eff_hb2).abs() < 0.05);
        assert!((b1_6.center().1 - b1_0.center().1 - 49.0 * eff_hb2).abs() < 0.05);
        assert!((b1_11.center().0 - (hb1_rect.x + 295.0 * eff_hb2)).abs() < 0.1);
        assert!((b1_11.center().1 - (hb1_rect.y + 85.0 * eff_hb2)).abs() < 0.1);

        // 3x4 (_ActionBar02)
        let hb2_rect = proj.project_addon("_ActionBar02").unwrap();
        let b2_0 = proj.project_hotbar_slot(2, 0).unwrap();
        let b2_1 = proj.project_hotbar_slot(2, 1).unwrap();
        let b2_4 = proj.project_hotbar_slot(2, 4).unwrap();
        let b2_11 = proj.project_hotbar_slot(2, 11).unwrap();
        let eff_hb3 = 0.9 * expected_mult;
        assert!((b2_0.center().0 - (hb2_rect.x + 70.0 * eff_hb3)).abs() < 0.05);
        assert!((b2_0.center().1 - (hb2_rect.y + 36.0 * eff_hb3)).abs() < 0.05);
        assert!((b2_1.center().0 - b2_0.center().0 - 45.0 * eff_hb3).abs() < 0.05);
        assert!((b2_4.center().1 - b2_0.center().1 - 49.0 * eff_hb3).abs() < 0.05);
        assert!((b2_11.center().0 - (hb2_rect.x + 205.0 * eff_hb3)).abs() < 0.1);
        assert!((b2_11.center().1 - (hb2_rect.y + 134.0 * eff_hb3)).abs() < 0.1);

        // 4x3 (_ActionBar04)
        let hb4_rect = proj.project_addon("_ActionBar04").unwrap();
        let b4_0 = proj.project_hotbar_slot(4, 0).unwrap();
        let b4_1 = proj.project_hotbar_slot(4, 1).unwrap();
        let b4_3 = proj.project_hotbar_slot(4, 3).unwrap();
        let b4_11 = proj.project_hotbar_slot(4, 11).unwrap();
        let eff_hb5 = 0.8 * expected_mult;
        assert!((b4_0.center().0 - (hb4_rect.x + 36.0 * eff_hb5)).abs() < 0.05);
        assert!((b4_0.center().1 - (hb4_rect.y + 36.0 * eff_hb5)).abs() < 0.05);
        assert!((b4_1.center().0 - b4_0.center().0 - 45.0 * eff_hb5).abs() < 0.05);
        assert!((b4_3.center().1 - b4_0.center().1 - 49.0 * eff_hb5).abs() < 0.05);
        assert!((b4_11.center().0 - (hb4_rect.x + 126.0 * eff_hb5)).abs() < 0.1);
        assert!((b4_11.center().1 - (hb4_rect.y + 183.0 * eff_hb5)).abs() < 0.1);

        // 6x2 (_ActionBar05)
        let hb5_rect = proj.project_addon("_ActionBar05").unwrap();
        let b5_0 = proj.project_hotbar_slot(5, 0).unwrap();
        let b5_1 = proj.project_hotbar_slot(5, 1).unwrap();
        let b5_2 = proj.project_hotbar_slot(5, 2).unwrap();
        let b5_11 = proj.project_hotbar_slot(5, 11).unwrap();
        let eff_hb6 = 0.8 * expected_mult;
        assert!((b5_0.center().0 - (hb5_rect.x + 36.0 * eff_hb6)).abs() < 0.05);
        assert!((b5_0.center().1 - (hb5_rect.y + 36.0 * eff_hb6)).abs() < 0.05);
        assert!((b5_1.center().0 - b5_0.center().0 - 45.0 * eff_hb6).abs() < 0.05);
        assert!((b5_2.center().1 - b5_0.center().1 - 49.0 * eff_hb6).abs() < 0.05);
        assert!((b5_11.center().0 - (hb5_rect.x + 81.0 * eff_hb6)).abs() < 0.1);
        assert!((b5_11.center().1 - (hb5_rect.y + 281.0 * eff_hb6)).abs() < 0.1);

        // 12x1 (_ActionBar09): lock at top (26,0) shifts slots +14 logic px, dy=45.0, grid.height=540.0
        let hb9_rect = proj.project_addon("_ActionBar09").unwrap();
        let (hb9_grid, hb9_layout) = proj.project_hotbar_grid(9).unwrap();
        let b9_0 = proj.project_hotbar_slot(9, 0).unwrap();
        let b9_1 = proj.project_hotbar_slot(9, 1).unwrap();
        let b9_11 = proj.project_hotbar_slot(9, 11).unwrap();
        let eff_hb10 = 1.0 * expected_mult;
        assert_eq!(hb9_layout, HotbarGridLayout::Grid12x1);
        assert!((hb9_grid.height - 540.0 * eff_hb10).abs() < 0.1);
        assert!((b9_0.center().0 - (hb9_rect.x + 36.0 * eff_hb10)).abs() < 0.05);
        assert!((b9_0.center().1 - (hb9_rect.y + 50.0 * eff_hb10)).abs() < 0.05);
        assert!((b9_1.center().0 - (hb9_rect.x + 36.0 * eff_hb10)).abs() < 0.05);
        assert!((b9_1.center().1 - (hb9_rect.y + 95.0 * eff_hb10)).abs() < 0.05);
        assert!((b9_11.center().0 - (hb9_rect.x + 36.0 * eff_hb10)).abs() < 0.1);
        assert!((b9_11.center().1 - (hb9_rect.y + 545.0 * eff_hb10)).abs() < 0.1);
        assert!((b9_1.center().1 - b9_0.center().1 - 45.0 * eff_hb10).abs() < 0.05);
    }

    let cfg_150 = FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t1\n").expect("cfg parse");
    let proj_150 = AddonGeometryProjector::new(
        &addon,
        &cfg_150,
        (3366, 1319),
        GeometryCalibration::default(),
    );
    let chat = proj_150.project_addon("ChatLog").unwrap();
    assert!((chat.width - 689.0).abs() < 0.1);
    assert!((chat.height - 401.0).abs() < 0.1);

    for layout in [
        HotbarGridLayout::Grid1x12,
        HotbarGridLayout::Grid2x6,
        HotbarGridLayout::Grid3x4,
        HotbarGridLayout::Grid4x3,
        HotbarGridLayout::Grid6x2,
        HotbarGridLayout::Grid12x1,
    ] {
        let (pl, pr, pt, pb) = layout.grid_padding_fractions();
        assert!(pl >= 0.0 && pr >= 0.0 && pt >= 0.0 && pb >= 0.0);
        assert!(pl + pr < 1.0 && pt + pb < 1.0);
    }
}

#[test]
fn all_eight_doh_jobs_action_ids_roundtrip() {
    for job in DoHJob::ALL {
        for action in [
            Action::BasicSynthesis,
            Action::BasicTouch,
            Action::MasterMend,
            Action::Observe,
            Action::TricksOfTheTrade,
            Action::WasteNot,
            Action::Veneration,
            Action::StandardTouch,
            Action::GreatStrides,
            Action::Innovation,
            Action::WasteNot2,
            Action::ByregotsBlessing,
            Action::PreciseTouch,
            Action::MuscleMemory,
            Action::CarefulSynthesis,
            Action::Manipulation,
            Action::PrudentTouch,
            Action::AdvancedTouch,
            Action::Reflect,
            Action::PreparatoryTouch,
            Action::Groundwork,
            Action::DelicateSynthesis,
            Action::IntensiveSynthesis,
            Action::CarefulObservation,
            Action::HeartAndSoul,
            Action::PrudentSynthesis,
            Action::TrainedFinesse,
            Action::RefinedTouch,
            Action::QuickInnovation,
            Action::ImmaculateMend,
            Action::TrainedPerfection,
            Action::RapidSynthesis,
            Action::HastyTouch,
        ] {
            let (cmd_type, cmd_id) = action_binding_id(job, action).expect("mapping exists");
            assert_eq!(
                resolve_hotbar_action(job, cmd_type, cmd_id),
                Some(action),
                "roundtrip mismatch for {job:?} {action:?}"
            );
        }
    }
}

#[test]
fn serde_roundtrip_preserves_dat_types_and_dispatch() {
    let cfg = FfxivCfg::parse("Language\t4\nUiBaseScale\t2\nUiHighScale\t1\n").expect("cfg");
    let cfg_json = serde_json::to_string(&cfg).expect("serialize cfg");
    let cfg_back: FfxivCfg = serde_json::from_str(&cfg_json).expect("deserialize cfg");
    assert_eq!(cfg_back, cfg);

    let common = CommonDat::parse("HotbarLock\t1\nHotbarCommon01\t1\n").expect("common");
    let common_json = serde_json::to_string(&common).expect("serialize common");
    let common_back: CommonDat = serde_json::from_str(&common_json).expect("deserialize common");
    assert_eq!(common_back, common);

    let addon_bytes = build_synthetic_addon(&[encode_addon_entry(
        "Synthesis",
        50.0,
        20.0,
        1.0,
        0,
        480,
        380,
        AddonAnchor::TopCenter,
        1,
    )]);
    let addon = AddonData::parse(&addon_bytes).expect("addon");
    let addon_json = serde_json::to_string(&addon).expect("serialize addon");
    let addon_back: AddonData = serde_json::from_str(&addon_json).expect("deserialize addon");
    assert_eq!(addon_back, addon);
    assert_eq!(
        addon_back.get_by_name("Synthesis"),
        addon.get_by_name("Synthesis")
    );

    let dispatch = ActionDispatch::Keybind {
        shortcut: Shortcut {
            key: XivKeyCode(b'1'),
            modifiers: KeyModifiers {
                shift: false,
                ctrl: true,
                alt: false,
            },
        },
        bar: 1,
        slot: 0,
        projected_rect: None,
    };
    let dispatch_json = serde_json::to_string(&dispatch).expect("serialize dispatch");
    let dispatch_back: ActionDispatch =
        serde_json::from_str(&dispatch_json).expect("deserialize dispatch");
    assert_eq!(dispatch_back, dispatch);
}

#[test]
fn snapshot_load_and_from_file_roundtrip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let char_dir = dir.path().join("FFXIV_CHR0040000000000001");
    std::fs::create_dir_all(&char_dir).expect("create char dir");

    let cfg_path = dir.path().join("FFXIV.cfg");
    std::fs::write(
        &cfg_path,
        "Language\t4\nScreenWidth\t1920\nScreenHeight\t1080\n",
    )
    .unwrap();
    std::fs::write(char_dir.join("COMMON.DAT"), "HotbarCommon01\t0\n").unwrap();
    std::fs::write(
        char_dir.join("HOTBAR.DAT"),
        build_synthetic_hotbar(&[(
            100001,
            DoHJob::Crp.class_job_id(),
            0,
            0,
            HotbarCommandType::CraftAction,
        )]),
    )
    .unwrap();
    std::fs::write(
        char_dir.join("KEYBIND.DAT"),
        build_synthetic_keybind(&[("HOTBAR_1_1", "31.00,00.00,")]),
    )
    .unwrap();
    std::fs::write(
        char_dir.join("ADDON.DAT"),
        build_synthetic_addon(&[encode_addon_entry(
            "Synthesis",
            50.0,
            20.0,
            1.0,
            0,
            480,
            380,
            AddonAnchor::TopCenter,
            1,
        )]),
    )
    .unwrap();

    let direct_cfg = FfxivCfg::from_file(&cfg_path).expect("cfg from_file");
    assert_eq!(direct_cfg.language, Some(4));

    let mut snap =
        FfxivProfileSnapshot::load(dir.path(), "FFXIV_CHR0040000000000001").expect("snapshot load");
    assert_eq!(snap.cfg.screen_width, 1920);
    assert!(!snap.has_any_file_changed());
    assert!(!snap.reload_if_changed().expect("no-op reload"));
    assert!(snap.timestamps().ffxiv_cfg.0.is_some());
    assert!(snap.timestamps().ffxiv_cfg.1.is_some());
}

#[test]
fn real_local_ffxiv_config_read_only_verification() {
    let Some(config_dir) = std::env::var_os("ICEXIV_TEST_FFXIV_CONFIG_DIR").map(PathBuf::from)
    else {
        return;
    };
    if !config_dir.is_dir() {
        return;
    }

    let mut char_ids: Vec<String> = std::fs::read_dir(&config_dir)
        .expect("read config dir")
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().to_str().map(str::to_string))
        .filter(|n| n.starts_with("FFXIV_CHR"))
        .collect();
    char_ids.sort();
    assert!(!char_ids.is_empty(), "应至少发现一个 FFXIV_CHR 角色目录");

    let snapshot =
        FfxivProfileSnapshot::load(&config_dir, &char_ids[0]).expect("load local snapshot");
    assert_eq!(snapshot.cfg.language, Some(4));
    assert_eq!(snapshot.cfg.region, Some(4));

    let frame_size = (snapshot.cfg.screen_width, snapshot.cfg.screen_height);
    for job in DoHJob::ALL {
        let table =
            SkillDispatchTable::build(job, &snapshot, frame_size, GeometryCalibration::default());
        let (kb, click, _missing) = table.summary_counts();
        let missing_core = table.missing_core_actions(100);
        assert!(
            kb + click >= 30,
            "{} 仅解析出 {} 个技能（期望 >= 30）",
            job.name_cn(),
            kb + click
        );
        assert!(
            missing_core.is_empty(),
            "{} 缺失核心制作技能: {missing_core:?}",
            job.name_cn()
        );
    }
}

#[test]
fn stellar_steady_hand_general_action_26_hotbar_contents_act_l_and_visual_mode() {
    use ffprofile::{DutyActionLayoutMode, PixelRect};
    use image::{Rgba, RgbaImage};
    use vision::{detect_duty_action_layout_mode, duty_action_1_shortcut};

    // 1. GeneralAction 26 (Duty Action 1) resolves to StellarSteadyHand; 27 (Duty Action 2 / Cosmic Return) does NOT!
    assert_eq!(
        resolve_hotbar_action(DoHJob::Wvr, HotbarCommandType::GeneralAction, 26),
        Some(Action::StellarSteadyHand)
    );
    assert_eq!(
        resolve_hotbar_action(DoHJob::Wvr, HotbarCommandType::GeneralAction, 27),
        None
    );

    // 2. Build synthetic snapshot with `_ActionContents` (180x120 centered at 1920x1080)
    let cfg = FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t0\n").expect("cfg");
    let common = CommonDat::parse("HotbarCommon01\t0\n").expect("common");
    let addon_bytes = build_synthetic_addon(&[
        encode_addon_entry(
            "_ActionContents",
            50.0,
            50.0,
            1.0,
            0,
            180,
            120,
            AddonAnchor::Center,
            3,
        ),
        encode_addon_entry(
            "_ActionBar",
            50.0,
            90.0,
            1.0,
            0,
            520,
            48,
            AddonAnchor::Center,
            3,
        ),
    ]);
    let addon = AddonData::parse(&addon_bytes).expect("addon");

    // 2a. Unbound HOTBAR_CONTENTS_ACT_L & not on regular hotbar -> HotbarClick on `_ActionContents` left slot (bar=255, slot=0)
    let empty_hb = HotbarData::parse(&build_synthetic_hotbar(&[])).expect("hb");
    let empty_kb = KeybindData::parse(&build_synthetic_keybind(&[])).expect("kb");
    assert!(duty_action_1_shortcut(&empty_kb).is_none());
    let snap_unbound = FfxivProfileSnapshot {
        config_dir: PathBuf::new(),
        character_id: "SYNTHETIC".to_string(),
        character_dir: PathBuf::new(),
        cfg: cfg.clone(),
        common,
        addon: addon.clone(),
        hotbar: empty_hb.clone(),
        keybind: empty_kb,
        control_mode: ControlMode::KeyboardMouse,
        control0: Some(ControlDat::with_hotbar_disp((1 << 0) | (1 << 1) | (1 << 4))),
        control1: None,
        gearset: None,
        file_timestamps: FileTimestamps::default(),
        loaded_at: std::time::SystemTime::now(),
    };
    let table_unbound = SkillDispatchTable::build_with_scale_and_duty_mode(
        DoHJob::Wvr,
        &snap_unbound,
        (1920, 1080),
        GeometryCalibration::default(),
        1.0,
        DutyActionLayoutMode::Dual,
    );
    let proj =
        AddonGeometryProjector::new(&addon, &cfg, (1920, 1080), GeometryCalibration::default());
    let expected_dual0 = proj
        .project_duty_action_slot(DutyActionLayoutMode::Dual, 0)
        .expect("dual slot 0");
    assert_eq!(
        table_unbound.get(Action::StellarSteadyHand),
        &ActionDispatch::HotbarClick {
            bar: 255,
            slot: 0,
            projected_rect: expected_dual0,
        },
        "unbound StellarSteadyHand must fallback to _ActionContents HotbarClick, never Missing"
    );
    assert_eq!(
        table_unbound.get(Action::MaterialMiracle),
        &ActionDispatch::HotbarClick {
            bar: 255,
            slot: 0,
            projected_rect: expected_dual0,
        },
        "unbound MaterialMiracle must also fallback to _ActionContents slot 0 HotbarClick"
    );

    // 2b. Bound `HOTBAR_CONTENTS_ACT_L` (e.g. `47,0`) -> Keybind on `_ActionContents` left slot with exact rect
    let bound_kb = KeybindData::parse(&build_synthetic_keybind(&[(
        "HOTBAR_CONTENTS_ACT_L",
        "47.0,0.0",
    )]))
    .expect("kb bound");
    let sc1 = duty_action_1_shortcut(&bound_kb).expect("HOTBAR_CONTENTS_ACT_L shortcut");
    assert_eq!(sc1.key, XivKeyCode(0x47)); // 'G'
    let snap_bound = FfxivProfileSnapshot {
        keybind: bound_kb,
        ..snap_unbound.clone()
    };
    let table_bound = SkillDispatchTable::build_with_scale_and_duty_mode(
        DoHJob::Wvr,
        &snap_bound,
        (1920, 1080),
        GeometryCalibration::default(),
        1.0,
        DutyActionLayoutMode::Dual,
    );
    assert_eq!(
        table_bound.get(Action::StellarSteadyHand),
        &ActionDispatch::Keybind {
            shortcut: sc1,
            bar: 255,
            slot: 0,
            projected_rect: Some(expected_dual0),
        }
    );
    assert_eq!(
        table_bound.get(Action::MaterialMiracle),
        &ActionDispatch::Keybind {
            shortcut: sc1,
            bar: 255,
            slot: 0,
            projected_rect: Some(expected_dual0),
        }
    );

    // 2c. Regular hotbar slot with GeneralAction 26 AND keyboard shortcut beats `_ActionContents`
    let reg_hb = HotbarData::parse(&build_synthetic_hotbar(&[(
        26,
        DoHJob::Wvr.class_job_id(),
        0,
        2,
        HotbarCommandType::GeneralAction,
    )]))
    .expect("reg hb");
    let reg_kb = KeybindData::parse(&build_synthetic_keybind(&[
        ("HOTBAR_1_3", "33.0,0.0"),
        ("HOTBAR_CONTENTS_ACT_L", "47.0,0.0"),
    ]))
    .expect("reg kb");
    let snap_reg = FfxivProfileSnapshot {
        hotbar: reg_hb,
        keybind: reg_kb,
        ..snap_unbound
    };
    let table_reg = SkillDispatchTable::build_with_scale_and_duty_mode(
        DoHJob::Wvr,
        &snap_reg,
        (1920, 1080),
        GeometryCalibration::default(),
        1.0,
        DutyActionLayoutMode::Dual,
    );
    assert!(matches!(
        table_reg.get(Action::StellarSteadyHand),
        ActionDispatch::Keybind {
            bar: 0,
            slot: 2,
            ..
        }
    ));
    assert!(matches!(
        table_reg.get(Action::MaterialMiracle),
        ActionDispatch::Keybind {
            bar: 0,
            slot: 2,
            ..
        }
    ));

    // 3. Visual single vs dual discriminator (0.05ms)
    let widget = PixelRect::new(100.0, 100.0, 180.0, 120.0);
    let draw_button = |img: &mut RgbaImage, lx: u32, ly: u32| {
        for dy in 0..48u32 {
            for dx in 0..48u32 {
                let border = !(4..44).contains(&dx) || !(4..44).contains(&dy);
                let px = if border {
                    Rgba([230, 192, 96, 255])
                } else if (dx + dy) % 6 < 3 {
                    Rgba([84, 156, 212, 255])
                } else {
                    Rgba([42, 62, 108, 255])
                };
                img.put_pixel(100 + lx + dx, 100 + ly + dy, px);
            }
        }
    };

    let mut dual_img = RgbaImage::from_pixel(400, 320, Rgba([34, 38, 44, 255]));
    draw_button(&mut dual_img, 38, 26);
    draw_button(&mut dual_img, 93, 26);
    let (m_dual, c_dual) =
        detect_duty_action_layout_mode(&dual_img, widget, DutyActionLayoutMode::Single);
    assert_eq!(m_dual, DutyActionLayoutMode::Dual);
    assert!(c_dual >= 0.55);

    let mut single_img = RgbaImage::from_pixel(400, 320, Rgba([34, 38, 44, 255]));
    draw_button(&mut single_img, 68, 26);
    let (m_single, c_single) =
        detect_duty_action_layout_mode(&single_img, widget, DutyActionLayoutMode::Dual);
    assert_eq!(m_single, DutyActionLayoutMode::Single);
    assert!(c_single >= 0.55);

    // Occluded/blank frame falls back safely to prior
    let flat_img = RgbaImage::from_pixel(400, 320, Rgba([34, 38, 44, 255]));
    let (m_flat, _) = detect_duty_action_layout_mode(&flat_img, widget, DutyActionLayoutMode::Dual);
    assert_eq!(m_flat, DutyActionLayoutMode::Dual);
}

#[test]
fn duty_action_steady_hand_charges_fraction_greyed_out_and_single_slot_regression() {
    use ffprofile::{DutyActionLayoutMode, PixelRect};
    use image::{Rgba, RgbaImage};
    use vision::{DutySteadyHandObservationSource, detect_duty_steady_hand_charges};

    // Scale 1.44x (matches real 69x69 slot inside 259x173 `_ActionContents`)
    let scale = 1.44f32;
    let wx = 80.0f32;
    let wy = 60.0f32;
    let widget = PixelRect::new(wx, wy, 180.0 * scale, 120.0 * scale);

    let draw_slot = |img: &mut RgbaImage, lx: f32, ly: f32, greyed: bool| {
        let sx = (wx + lx * scale).round() as u32;
        let sy = (wy + ly * scale).round() as u32;
        let sw = (48.0 * scale).round() as u32;
        let sh = (48.0 * scale).round() as u32;
        for dy in 0..sh {
            for dx in 0..sw {
                let border = dx < 5 || dx + 5 >= sw || dy < 5 || dy + 5 >= sh;
                let px = if border {
                    if greyed {
                        Rgba([140, 134, 118, 255])
                    } else {
                        Rgba([228, 192, 98, 255])
                    }
                } else if greyed {
                    // Low-saturation greyed-out unavailable icon body
                    let g = if (dx + dy) % 7 < 3 { 78 } else { 62 };
                    Rgba([g, g, g + 2, 255])
                } else {
                    // Warm golden-amber hand icon body (high saturation)
                    if (dx + dy) % 7 < 4 {
                        Rgba([196, 132, 86, 255])
                    } else {
                        Rgba([148, 86, 54, 255])
                    }
                };
                img.put_pixel(sx + dx, sy + dy, px);
            }
        }
        (sx, sy, sw, sh)
    };

    // Crisp outlined HUD glyph templates (8x12) for '0', '1', '2', '/'
    const G0: &[&str] = &[
        "..####..", ".##..##.", "##....##", "##....##", "##....##", "##....##", "##....##",
        "##....##", "##....##", "##....##", ".##..##.", "..####..",
    ];
    const G1: &[&str] = &[
        "...##...", "..###...", ".####...", "...##...", "...##...", "...##...", "...##...",
        "...##...", "...##...", "...##...", "...##...", ".######.",
    ];
    const G2: &[&str] = &[
        ".######.", "##....##", "......##", "......##", ".....##.", "....##..", "...##...",
        "..##....", ".##.....", "##......", "########", "########",
    ];
    const GSLASH: &[&str] = &[
        "......##", "......##", ".....##.", ".....##.", "....##..", "....##..", "...##...",
        "...##...", "..##....", "..##....", ".##.....", "##......",
    ];

    let draw_hud_fraction = |img: &mut RgbaImage, sx: u32, sy: u32, sw: u32, sh: u32, cur: u8| {
        let glyphs: [&[&str]; 3] = [
            match cur {
                0 => G0,
                1 => G1,
                _ => G2,
            },
            GSLASH,
            G2,
        ];
        // Place strictly in bottom-right [0.46..0.93, 0.70..0.90] with 1px dark outline
        let base_x = sx + (sw * 48) / 100;
        let base_y = sy + (sh * 70) / 100;
        for (gi, g) in glyphs.iter().enumerate() {
            let gx0 = base_x + (gi as u32) * 10;
            // First draw 1px dark outline
            for (y, row) in g.iter().enumerate() {
                for (x, b) in row.bytes().enumerate() {
                    if b == b'#' {
                        for oy in -1i32..=1 {
                            for ox in -1i32..=1 {
                                let px = (gx0 + x as u32) as i32 + ox;
                                let py = (base_y + y as u32) as i32 + oy;
                                if px >= 0 && py >= 0 {
                                    img.put_pixel(px as u32, py as u32, Rgba([22, 22, 26, 255]));
                                }
                            }
                        }
                    }
                }
            }
            // Then draw bright white glyph stroke
            for (y, row) in g.iter().enumerate() {
                for (x, b) in row.bytes().enumerate() {
                    if b == b'#' {
                        img.put_pixel(
                            gx0 + x as u32,
                            base_y + y as u32,
                            Rgba([248, 248, 250, 255]),
                        );
                    }
                }
            }
        }
    };

    // 1. Dual-slot bright left slot with `1/2` -> must read Some(1) via ChargeFractionOcr
    let mut img_1_of_2 = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    let (sx, sy, sw, sh) = draw_slot(&mut img_1_of_2, 38.0, 26.0, false);
    draw_slot(&mut img_1_of_2, 93.0, 26.0, false);
    draw_hud_fraction(&mut img_1_of_2, sx, sy, sw, sh, 1);
    let obs_1 = detect_duty_steady_hand_charges(&img_1_of_2, widget, 2, DutyActionLayoutMode::Dual);
    assert_eq!(obs_1.layout_mode, DutyActionLayoutMode::Dual);
    assert_eq!(
        obs_1.observed_charges,
        Some(1),
        "1/2 must read 1: {obs_1:?}"
    );
    assert_eq!(obs_1.ocr_fraction, Some((1, 2)));
    assert_eq!(
        obs_1.source,
        DutySteadyHandObservationSource::ChargeFractionOcr
    );

    // 2. Dual-slot bright left slot with `2/2` -> must read Some(2)
    let mut img_2_of_2 = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    let (sx2, sy2, sw2, sh2) = draw_slot(&mut img_2_of_2, 38.0, 26.0, false);
    draw_slot(&mut img_2_of_2, 93.0, 26.0, false);
    draw_hud_fraction(&mut img_2_of_2, sx2, sy2, sw2, sh2, 2);
    let obs_2 = detect_duty_steady_hand_charges(&img_2_of_2, widget, 2, DutyActionLayoutMode::Dual);
    assert_eq!(
        obs_2.observed_charges,
        Some(2),
        "2/2 must read 2: {obs_2:?}"
    );

    // 3. Dual-slot `0/2` -> must read Some(0)
    let mut img_0_of_2 = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    let (sx0, sy0, sw0, sh0) = draw_slot(&mut img_0_of_2, 38.0, 26.0, true);
    draw_slot(&mut img_0_of_2, 93.0, 26.0, false);
    draw_hud_fraction(&mut img_0_of_2, sx0, sy0, sw0, sh0, 0);
    let obs_0 = detect_duty_steady_hand_charges(&img_0_of_2, widget, 2, DutyActionLayoutMode::Dual);
    assert_eq!(
        obs_0.observed_charges,
        Some(0),
        "0/2 must read 0: {obs_0:?}"
    );

    // 4. Dual-slot greyed-out unavailable icon with NO readable digits -> GreyedOutIcon => Some(0)
    let mut img_grey = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    draw_slot(&mut img_grey, 38.0, 26.0, true);
    draw_slot(&mut img_grey, 93.0, 26.0, false);
    let obs_grey =
        detect_duty_steady_hand_charges(&img_grey, widget, 2, DutyActionLayoutMode::Dual);
    assert_eq!(
        obs_grey.observed_charges,
        Some(0),
        "greyed-out left slot must read 0: {obs_grey:?}"
    );
    assert_eq!(
        obs_grey.source,
        DutySteadyHandObservationSource::GreyedOutIcon
    );

    // 5. Single-slot `_ActionContents` (only Return, no Steady Hand) -> SingleSlotLayout => Some(0)
    let mut img_single = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    draw_slot(&mut img_single, 68.0, 26.0, false);
    let obs_single =
        detect_duty_steady_hand_charges(&img_single, widget, 2, DutyActionLayoutMode::Dual);
    assert_eq!(obs_single.layout_mode, DutyActionLayoutMode::Single);
    assert_eq!(obs_single.observed_charges, Some(0));
    assert_eq!(
        obs_single.source,
        DutySteadyHandObservationSource::SingleSlotLayout
    );

    // 6. Flat/occluded frame -> Unknown (None), never false-zeros!
    let flat_img = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    let obs_flat =
        detect_duty_steady_hand_charges(&flat_img, widget, 2, DutyActionLayoutMode::Dual);
    assert_eq!(obs_flat.observed_charges, None);
    assert_eq!(obs_flat.source, DutySteadyHandObservationSource::Unknown);
}
