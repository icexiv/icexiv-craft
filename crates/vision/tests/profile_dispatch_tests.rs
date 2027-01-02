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

#[test]
fn duty_action_real_50pct_multiply_dim_catches_steady_hand_and_material_miracle_where_hsv_s_fails()
{
    use ffprofile::{DutyActionLayoutMode, PixelRect};
    use image::{Rgba, RgbaImage};
    use vision::{
        DutySteadyHandObservationSource, IconSampleRegion, detect_duty_action_charges,
        detect_duty_steady_hand_charges, rgb_to_hsv, sample_icon_luminance_chroma,
    };

    let scale = 1.44f32;
    let wx = 80.0f32;
    let wy = 60.0f32;
    let widget = PixelRect::new(wx, wy, 180.0 * scale, 120.0 * scale);

    let draw_slot_rgb = |img: &mut RgbaImage,
                         lx: f32,
                         ly: f32,
                         border_rgb: [u8; 3],
                         body_hi: [u8; 3],
                         body_mid: [u8; 3],
                         body_lo: [u8; 3]|
     -> PixelRect {
        let sx = (wx + lx * scale).round() as u32;
        let sy = (wy + ly * scale).round() as u32;
        let sw = (48.0 * scale).round() as u32;
        let sh = (48.0 * scale).round() as u32;
        for dy in 0..sh {
            for dx in 0..sw {
                let border = dx < 5 || dx + 5 >= sw || dy < 5 || dy + 5 >= sh;
                let phase = (dx + dy) % 10;
                let rgb = if border {
                    border_rgb
                } else if phase < 2 {
                    body_hi
                } else if phase < 8 {
                    body_mid
                } else {
                    body_lo
                };
                img.put_pixel(sx + dx, sy + dy, Rgba([rgb[0], rgb[1], rgb[2], 255]));
            }
        }
        PixelRect::new(sx as f32, sy as f32, sw as f32, sh as f32)
    };

    let mul50 = |rgb: [u8; 3]| -> [u8; 3] {
        [
            (f32::from(rgb[0]) * 0.50).round() as u8,
            (f32::from(rgb[1]) * 0.50).round() as u8,
            (f32::from(rgb[2]) * 0.50).round() as u8,
        ]
    };

    // 1. StellarSteadyHand (001953): bright mean_V≈0.58, p90≈0.90, p10≈0.16, mean_Chroma≈0.23, HSV S≈0.40+.
    //    Under real DX11 MultiplyRGB=50 (0.50×), HSV S stays ~0.40 (old S<0.14 completely misses!).
    let ssh_hi = [230u8, 195, 138];
    let ssh_mid = [148u8, 120, 88];
    let ssh_lo = [42u8, 34, 24];
    let ssh_dim_hi = mul50(ssh_hi);
    let ssh_dim_mid = mul50(ssh_mid);
    let ssh_dim_lo = mul50(ssh_lo);
    let (_, ssh_dim_s, _) = rgb_to_hsv(ssh_dim_mid[0], ssh_dim_mid[1], ssh_dim_mid[2]);
    assert!(
        ssh_dim_s > 0.35,
        "real 0.50x multiply preserves high HSV S={ssh_dim_s:.3}, proving old S<0.14 fails"
    );

    let mut ssh_bright_img = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    let left_rect = draw_slot_rgb(
        &mut ssh_bright_img,
        38.0,
        26.0,
        [228, 192, 98],
        ssh_hi,
        ssh_mid,
        ssh_lo,
    );
    draw_slot_rgb(
        &mut ssh_bright_img,
        93.0,
        26.0,
        [228, 192, 98],
        [220, 186, 138],
        [150, 126, 94],
        [52, 44, 32],
    );
    let obs_ssh_bright =
        detect_duty_steady_hand_charges(&ssh_bright_img, widget, 2, DutyActionLayoutMode::Dual);
    assert_ne!(
        obs_ssh_bright.source,
        DutySteadyHandObservationSource::GreyedOutIcon,
        "bright Steady Hand without digits must never false-zero: {obs_ssh_bright:?}"
    );
    assert_eq!(
        obs_ssh_bright.effective_availability_state(),
        vision::IconAvailabilityState::Bright,
        "bright Steady Hand without digits must report Bright availability_state: {obs_ssh_bright:?}"
    );

    let mut ssh_dim_img = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    draw_slot_rgb(
        &mut ssh_dim_img,
        38.0,
        26.0,
        [164, 140, 92],
        ssh_dim_hi,
        ssh_dim_mid,
        ssh_dim_lo,
    );
    draw_slot_rgb(
        &mut ssh_dim_img,
        93.0,
        26.0,
        [228, 192, 98],
        [220, 186, 138],
        [150, 126, 94],
        [52, 44, 32],
    );
    let obs_ssh_dim =
        detect_duty_steady_hand_charges(&ssh_dim_img, widget, 2, DutyActionLayoutMode::Dual);
    assert_eq!(
        obs_ssh_dim.source,
        DutySteadyHandObservationSource::GreyedOutIcon,
        "0.50x multiply dimmed Steady Hand must hit GreyedOutIcon: {obs_ssh_dim:?}"
    );
    assert_eq!(
        obs_ssh_dim.effective_availability_state(),
        vision::IconAvailabilityState::Disabled,
        "0.50x multiply dimmed Steady Hand must report Disabled availability_state: {obs_ssh_dim:?}"
    );
    assert_eq!(obs_ssh_dim.observed_charges, Some(0));
    assert!((obs_ssh_dim.icon_mean_value - 0.29).abs() < 0.04);
    assert!((obs_ssh_dim.icon_mean_chroma - 0.115).abs() < 0.04);

    // 2. MaterialMiracle (061277, BC7): bright mean_V≈0.794, p90≈1.00, p10≈0.44, mean_Chroma≈0.404 -> 0.50× V≈0.398, Chroma≈0.202, S≈0.51.
    let mm_hi = [254u8, 188, 124];
    let mm_mid = [208u8, 154, 102];
    let mm_lo = [114u8, 86, 56];
    let mm_dim_hi = mul50(mm_hi);
    let mm_dim_mid = mul50(mm_mid);
    let mm_dim_lo = mul50(mm_lo);
    let (_, mm_dim_s, _) = rgb_to_hsv(mm_dim_mid[0], mm_dim_mid[1], mm_dim_mid[2]);
    assert!(mm_dim_s > 0.45);

    let mut mm_dim_img = RgbaImage::from_pixel(440, 320, Rgba([34, 38, 44, 255]));
    draw_slot_rgb(
        &mut mm_dim_img,
        38.0,
        26.0,
        [164, 140, 92],
        mm_dim_hi,
        mm_dim_mid,
        mm_dim_lo,
    );
    draw_slot_rgb(
        &mut mm_dim_img,
        93.0,
        26.0,
        [228, 192, 98],
        [220, 186, 138],
        [150, 126, 94],
        [52, 44, 32],
    );
    let obs_mm_dim = detect_duty_action_charges(
        &mm_dim_img,
        widget,
        Action::MaterialMiracle,
        2,
        DutyActionLayoutMode::Dual,
        255,
        None,
        None,
    );
    assert_eq!(
        obs_mm_dim.source,
        DutySteadyHandObservationSource::GreyedOutIcon,
        "0.50x multiply dimmed MaterialMiracle must hit GreyedOutIcon: {obs_mm_dim:?}"
    );
    assert_eq!(obs_mm_dim.observed_charges, Some(0));

    // 3. Semi-transparent `_ActionContents` (alpha < 220): cold-start disables absolute threshold -> Unknown;
    //    providing a known bright baseline still reliably detects the 0.50× drop!
    let obs_translucent_cold = detect_duty_action_charges(
        &ssh_dim_img,
        widget,
        Action::StellarSteadyHand,
        2,
        DutyActionLayoutMode::Dual,
        180,
        None,
        None,
    );
    assert_eq!(
        obs_translucent_cold.source,
        DutySteadyHandObservationSource::Unknown,
        "translucent _ActionContents (alpha=180) must disable cold-start absolute threshold"
    );

    let bright_base = sample_icon_luminance_chroma(
        &ssh_bright_img,
        left_rect,
        IconSampleRegion::DUTY_ACTION_BODY,
    )
    .expect("bright baseline");
    let obs_translucent_rel = detect_duty_action_charges(
        &ssh_dim_img,
        widget,
        Action::StellarSteadyHand,
        2,
        DutyActionLayoutMode::Dual,
        180,
        Some(bright_base),
        None,
    );
    assert_eq!(
        obs_translucent_rel.source,
        DutySteadyHandObservationSource::GreyedOutIcon,
        "relative bright baseline must still catch 0.50x dim on translucent bar"
    );
}

#[test]
fn specialist_availability_detector_from_profile_snapshot_collects_multi_bar_preserves_alpha_and_integrates_gcd_gain()
 {
    use ffprofile::PixelRect;
    use image::{Rgba, RgbaImage};
    use vision::{
        HotbarGcdDetector, HotbarSpecialistAvailabilityDetector, IconAvailabilityConfig,
        IconAvailabilityState, SkillDispatchTable, shipped_job_invariant_hotbar_bright_v,
    };

    let cfg = FfxivCfg::parse("UiBaseScale\t2\nUiHighScale\t0\n").expect("cfg");
    let common = CommonDat::parse(
        "HotbarCommon01\t0\nHotbarCommon02\t0\nHotbarCommon03\t0\nHotbarCommon04\t0\n",
    )
    .expect("common");

    let (t_co, id_co) = action_binding_id(DoHJob::Wvr, Action::CarefulObservation).unwrap();
    let (t_hs, id_hs) = action_binding_id(DoHJob::Wvr, Action::HeartAndSoul).unwrap();
    let (t_qi, id_qi) = action_binding_id(DoHJob::Wvr, Action::QuickInnovation).unwrap();
    let (t_tp, id_tp) = action_binding_id(DoHJob::Wvr, Action::TrainedPerfection).unwrap();
    let (t_inno, id_inno) = action_binding_id(DoHJob::Wvr, Action::Innovation).unwrap();
    let (t_ven, id_ven) = action_binding_id(DoHJob::Wvr, Action::Veneration).unwrap();
    let (t_cs, id_cs) = action_binding_id(DoHJob::Wvr, Action::CarefulSynthesis).unwrap();

    // Bar 0 (visible, alpha=255): CO, HS, QI, Innovation, Veneration, CarefulSynthesis, TrainedPerfection
    // Bar 1 (visible, alpha=160): duplicate CO & QI
    // Bar 2 (hidden via CONTROL0): duplicate CO (must be ignored)
    // Bar 3 (visible, alpha=255, placed partially off right edge): HS on slot 11 (clipped, must be ignored)
    let job_id = DoHJob::Wvr.class_job_id();
    let hotbar = HotbarData::parse(&build_synthetic_hotbar(&[
        (id_co, job_id, 0, 0, t_co),
        (id_hs, job_id, 0, 1, t_hs),
        (id_qi, job_id, 0, 2, t_qi),
        (id_inno, job_id, 0, 3, t_inno),
        (id_ven, job_id, 0, 4, t_ven),
        (id_cs, job_id, 0, 5, t_cs),
        (id_tp, job_id, 0, 6, t_tp),
        (id_co, job_id, 1, 0, t_co),
        (id_qi, job_id, 1, 1, t_qi),
        (id_co, job_id, 2, 0, t_co),
        (id_hs, job_id, 3, 11, t_hs),
    ]))
    .expect("hotbar");

    let e_bar0 = encode_addon_entry(
        "_ActionBar",
        40.0,
        75.0,
        1.0,
        0x0100,
        624,
        72,
        AddonAnchor::Center,
        3,
    );
    let mut e_bar1 = encode_addon_entry(
        "_ActionBar01",
        40.0,
        86.0,
        1.0,
        0x0100,
        624,
        72,
        AddonAnchor::Center,
        3,
    );
    e_bar1[27] = 160; // semi-transparent bar
    let e_bar2 = encode_addon_entry(
        "_ActionBar02",
        40.0,
        64.0,
        1.0,
        0x0100,
        624,
        72,
        AddonAnchor::Center,
        3,
    );
    let e_bar3 = encode_addon_entry(
        "_ActionBar03",
        99.0,
        50.0,
        1.0,
        0x0100,
        624,
        72,
        AddonAnchor::Center,
        3,
    );

    let addon =
        AddonData::parse(&build_synthetic_addon(&[e_bar0, e_bar1, e_bar2, e_bar3])).expect("addon");
    let keybind = KeybindData::parse(&build_synthetic_keybind(&[])).expect("kb");

    let snap = FfxivProfileSnapshot {
        config_dir: PathBuf::new(),
        character_id: "SYNTHETIC".to_string(),
        character_dir: PathBuf::new(),
        cfg,
        common,
        addon,
        hotbar,
        keybind,
        control_mode: ControlMode::KeyboardMouse,
        // Bars 0, 1, 3 visible; bar 2 hidden
        control0: Some(ControlDat::with_hotbar_disp((1 << 0) | (1 << 1) | (1 << 3))),
        control1: None,
        gearset: None,
        file_timestamps: FileTimestamps::default(),
        loaded_at: std::time::SystemTime::now(),
    };

    let frame_size = (1280, 720);
    let mut spec_det = HotbarSpecialistAvailabilityDetector::from_profile_snapshot(
        DoHJob::Wvr,
        &snap,
        frame_size,
        GeometryCalibration::default(),
        1.0,
        IconAvailabilityConfig::default(),
    );

    // Must collect 6 slots: bar0 (CO, HS, QI, TP) + bar1 (CO, QI); bar2 hidden & bar3 clipped excluded
    assert_eq!(spec_det.slot_count(), 6);
    assert!(spec_det.slots().all(|s| s.bar != 2 && s.bar != 3));
    assert!(
        spec_det
            .slots()
            .filter(|s| s.bar == 0)
            .all(|s| s.alpha == 255)
    );
    assert!(
        spec_det
            .slots()
            .filter(|s| s.bar == 1)
            .all(|s| s.alpha == 160)
    );

    // Warm up HotbarGcdDetector at 0.85× screen brightness gain
    let table = SkillDispatchTable::build(
        DoHJob::Wvr,
        &snap,
        frame_size,
        GeometryCalibration::default(),
    );
    let mut gcd_det = HotbarGcdDetector::from_dispatch_table(&table);
    let screen_gain = 0.85f32;
    let mut frame = RgbaImage::from_pixel(frame_size.0, frame_size.1, Rgba([18, 20, 24, 255]));
    let fill = |img: &mut RgbaImage, r: PixelRect, rgb: [u8; 3]| {
        let x0 = r.x.floor().max(0.0) as u32;
        let y0 = r.y.floor().max(0.0) as u32;
        let x1 = (r.x + r.width).ceil().min(frame_size.0 as f32) as u32;
        let y1 = (r.y + r.height).ceil().min(frame_size.1 as f32) as u32;
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, Rgba([rgb[0], rgb[1], rgb[2], 255]));
            }
        }
    };
    for slot in gcd_det.slots() {
        let ref_v = shipped_job_invariant_hotbar_bright_v(slot.action).unwrap_or(0.60);
        let v_u8 = (ref_v * screen_gain * 255.0).round().clamp(0.0, 255.0) as u8;
        fill(
            &mut frame,
            slot.rect,
            [v_u8, v_u8.saturating_sub(30), v_u8.saturating_sub(60)],
        );
    }
    let _ = gcd_det.observe_frame(&frame, Some(600));
    let _ = gcd_det.observe_frame(&frame, Some(600));
    let gain = gcd_det
        .bright_reference_gain()
        .expect("gcd detector must report bright_reference_gain");
    assert!(
        (gain - screen_gain).abs() < 0.03,
        "expected bright_reference_gain ≈ {screen_gain}, got {gain}"
    );

    // Paint specialist slots: CO bright on bar 0 (scaled 0.85×), HS 0.50× dimmed on bar 0 (scaled 0.85×*0.50),
    // QI bright on bar 0.
    let scale_rgb = |rgb: [u8; 3], f: f32| -> [u8; 3] {
        [
            (f32::from(rgb[0]) * f).round() as u8,
            (f32::from(rgb[1]) * f).round() as u8,
            (f32::from(rgb[2]) * f).round() as u8,
        ]
    };
    let slots_snapshot: Vec<_> = spec_det.slots().copied().collect();
    for s in slots_snapshot {
        match (s.action, s.bar) {
            (Action::CarefulObservation, 0) => {
                fill(&mut frame, s.rect, scale_rgb([164, 140, 114], screen_gain))
            }
            (Action::CarefulObservation, 1) => fill(
                &mut frame,
                s.rect,
                scale_rgb([164, 140, 114], screen_gain * 0.50),
            ),
            (Action::HeartAndSoul, 0) => fill(
                &mut frame,
                s.rect,
                scale_rgb([136, 110, 85], screen_gain * 0.50),
            ),
            (Action::QuickInnovation, _) => {
                fill(&mut frame, s.rect, scale_rgb([174, 118, 67], screen_gain))
            }
            (Action::TrainedPerfection, 0) => fill(
                &mut frame,
                s.rect,
                scale_rgb([190, 134, 79], screen_gain * 0.50),
            ),
            _ => {}
        }
    }

    let reading = spec_det.observe_frame(&frame, None, Some(gain), false);
    assert_eq!(
        reading.careful_observation.state,
        IconAvailabilityState::Bright
    );
    assert_eq!(
        reading.heart_and_soul.state,
        IconAvailabilityState::Disabled
    );
    assert_eq!(
        reading.quick_innovation.state,
        IconAvailabilityState::Bright
    );
    assert_eq!(
        reading.trained_perfection.state,
        IconAvailabilityState::Disabled
    );
}

#[test]
fn duty_action_left_slot_icon_classification_and_multi_candidate_max_charges() {
    use ffprofile::{DutyActionLayoutMode, PixelRect};
    use image::{Rgba, RgbaImage};
    use vision::{
        DutyActionIconKind, DutySteadyHandObservationSource, classify_duty_action_left_slot_icon,
        detect_duty_action_charges_for_candidates,
    };

    let scale = 1.5f32;
    let wx = 60.0f32;
    let wy = 40.0f32;
    let widget = PixelRect::new(wx, wy, 180.0 * scale, 120.0 * scale);

    // 4×4 网格单元格 RGB 近似：还原 SSH (底左暖亮、顶右暗) vs MM (中右亮金、顶右高彩橙红、底左冷暗) 的空间特征
    let paint_pattern_slot =
        |img: &mut RgbaImage, lx: f32, ly: f32, cells: &[[u8; 3]; 16], mul: f32| -> PixelRect {
            let sx = (wx + lx * scale).round() as u32;
            let sy = (wy + ly * scale).round() as u32;
            let sw = (48.0 * scale).round() as u32;
            let sh = (48.0 * scale).round() as u32;
            for dy in 0..sh {
                for dx in 0..sw {
                    let fx = dx as f32 / sw as f32;
                    let fy = dy as f32 / sh as f32;
                    let border = dx < 5 || dx + 5 >= sw || dy < 5 || dy + 5 >= sh;
                    let rgb = if border {
                        if mul < 0.75 {
                            [164u8, 140, 92]
                        } else {
                            [228u8, 192, 98]
                        }
                    } else {
                        let gx = (((fx - 0.14) / 0.72) * 4.0).floor().clamp(0.0, 3.0) as usize;
                        let gy = (((fy - 0.14) / 0.66) * 4.0).floor().clamp(0.0, 3.0) as usize;
                        let base = cells[gy * 4 + gx];
                        let delta: i16 = if (dx + dy) % 7 < 3 { 14 } else { -14 };
                        [
                            (i16::from(base[0]) + delta).clamp(0, 255) as u8,
                            (i16::from(base[1]) + delta).clamp(0, 255) as u8,
                            (i16::from(base[2]) + delta).clamp(0, 255) as u8,
                        ]
                    };
                    let eff_mul = if border { 1.0 } else { mul };
                    img.put_pixel(
                        sx + dx,
                        sy + dy,
                        Rgba([
                            (f32::from(rgb[0]) * eff_mul).round().clamp(0.0, 255.0) as u8,
                            (f32::from(rgb[1]) * eff_mul).round().clamp(0.0, 255.0) as u8,
                            (f32::from(rgb[2]) * eff_mul).round().clamp(0.0, 255.0) as u8,
                            255,
                        ]),
                    );
                }
            }
            PixelRect::new(sx as f32, sy as f32, sw as f32, sh as f32)
        };

    // Row-major 4×4 synthetic RGB patches matching real SSH (001953: mean_v≈0.58, mean_chroma≈0.23)
    // vs real MM (061277: mean_v≈0.79, mean_chroma≈0.40) clean cells
    let ssh_cells: [[u8; 3]; 16] = [
        [72, 65, 50],
        [136, 112, 82],
        [130, 112, 82],
        [46, 42, 32],
        [156, 134, 100],
        [178, 146, 112],
        [174, 148, 112],
        [130, 112, 84],
        [178, 152, 116],
        [120, 104, 80],
        [120, 104, 80],
        [120, 104, 80],
        [226, 214, 180],
        [120, 104, 80],
        [120, 104, 80],
        [120, 104, 80],
    ];
    let mm_cells: [[u8; 3]; 16] = [
        [118, 86, 86],
        [184, 148, 122],
        [192, 138, 100],
        [142, 44, 24],
        [134, 100, 88],
        [244, 229, 198],
        [250, 234, 184],
        [226, 188, 92],
        [130, 103, 94],
        [180, 140, 100],
        [180, 140, 100],
        [180, 140, 100],
        [164, 167, 171],
        [180, 140, 100],
        [180, 140, 100],
        [180, 140, 100],
    ];
    // Blue Return-like icon (unrelated to both SSH and MM)
    let blue_cells: [[u8; 3]; 16] = [[80, 110, 210]; 16];

    let paint_badge_text = |img: &mut RgbaImage, slot: PixelRect, cur: u8, max_c: u8| {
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
        let glyph_for = |v: u8| match v {
            0 => G0,
            1 => G1,
            _ => G2,
        };
        let glyphs: [&[&str]; 3] = [glyph_for(cur), GSLASH, glyph_for(max_c)];
        let sx = slot.x.round() as u32;
        let sy = slot.y.round() as u32;
        let sw = slot.width.round() as u32;
        let sh = slot.height.round() as u32;
        let base_x = sx + (sw * 48) / 100;
        let base_y = sy + (sh * 70) / 100;
        for (gi, g) in glyphs.iter().enumerate() {
            let gx0 = base_x + (gi as u32) * 10;
            for (y, row) in g.iter().enumerate() {
                for (x, b) in row.bytes().enumerate() {
                    if b == b'#' {
                        for oy in -1i32..=1 {
                            for ox in -1i32..=1 {
                                let px = (gx0 + x as u32) as i32 + ox;
                                let py = (base_y + y as u32) as i32 + oy;
                                if px >= 0
                                    && py >= 0
                                    && (px as u32) < img.width()
                                    && (py as u32) < img.height()
                                {
                                    img.put_pixel(px as u32, py as u32, Rgba([22, 22, 26, 255]));
                                }
                            }
                        }
                    }
                }
            }
            for (y, row) in g.iter().enumerate() {
                for (x, b) in row.bytes().enumerate() {
                    if b == b'#' {
                        let px = gx0 + x as u32;
                        let py = base_y + y as u32;
                        if px < img.width() && py < img.height() {
                            img.put_pixel(px, py, Rgba([248, 248, 250, 255]));
                        }
                    }
                }
            }
        }
    };

    let multi_cands = [
        (Action::MaterialMiracle, 1u8),
        (Action::StellarSteadyHand, 2u8),
    ];

    // 1. Dual slot with MaterialMiracle icon + bright `1/1` badge in bottom-right
    let mut mm_img = RgbaImage::from_pixel(440, 320, Rgba([28, 32, 38, 255]));
    let mm_slot = paint_pattern_slot(&mut mm_img, 38.0, 26.0, &mm_cells, 1.0);
    paint_pattern_slot(&mut mm_img, 93.0, 26.0, &blue_cells, 1.0);
    paint_badge_text(&mut mm_img, mm_slot, 1, 1);

    let (mm_cls, mm_conf) = classify_duty_action_left_slot_icon(&mm_img, mm_slot, false);
    assert_eq!(
        mm_cls,
        DutyActionIconKind::MaterialMiracle,
        "MaterialMiracle left-slot icon must classify cleanly despite bright 1/1 badge (conf={mm_conf:.3})"
    );
    assert!(mm_conf >= 0.65);

    let obs_mm = detect_duty_action_charges_for_candidates(
        &mm_img,
        widget,
        &multi_cands,
        DutyActionLayoutMode::Dual,
        255,
        None,
        None,
    );
    assert_eq!(obs_mm.layout_mode, DutyActionLayoutMode::Dual);
    assert_eq!(
        obs_mm.detected_icon_kind,
        DutyActionIconKind::MaterialMiracle
    );
    assert_eq!(
        obs_mm.source,
        DutySteadyHandObservationSource::ChargeFractionOcr
    );
    assert_eq!(obs_mm.ocr_fraction, Some((1, 1)));
    assert_eq!(obs_mm.observed_charges, Some(1));

    // 2. Dual slot with StellarSteadyHand icon + `2/2` badge -> matches second candidate max_charges=2!
    let mut ssh_img = RgbaImage::from_pixel(440, 320, Rgba([28, 32, 38, 255]));
    let ssh_slot = paint_pattern_slot(&mut ssh_img, 38.0, 26.0, &ssh_cells, 1.0);
    paint_pattern_slot(&mut ssh_img, 93.0, 26.0, &blue_cells, 1.0);
    paint_badge_text(&mut ssh_img, ssh_slot, 2, 2);

    let obs_ssh = detect_duty_action_charges_for_candidates(
        &ssh_img,
        widget,
        &multi_cands,
        DutyActionLayoutMode::Dual,
        255,
        None,
        None,
    );
    assert_eq!(obs_ssh.layout_mode, DutyActionLayoutMode::Dual);
    assert_eq!(
        obs_ssh.detected_icon_kind,
        DutyActionIconKind::StellarSteadyHand
    );
    assert_eq!(
        obs_ssh.source,
        DutySteadyHandObservationSource::ChargeFractionOcr
    );
    assert_eq!(obs_ssh.ocr_fraction, Some((2, 2)));
    assert_eq!(obs_ssh.observed_charges, Some(2));

    // 3. Greyed-out / 0.50× dimmed icon -> icon classifier safely returns Unknown while GreyedOutIcon/0 works
    let (disabled_cls, _) = classify_duty_action_left_slot_icon(&mm_img, mm_slot, true);
    assert_eq!(disabled_cls, DutyActionIconKind::Unknown);

    let mut dim_img = RgbaImage::from_pixel(440, 320, Rgba([28, 32, 38, 255]));
    paint_pattern_slot(&mut dim_img, 38.0, 26.0, &ssh_cells, 0.50);
    paint_pattern_slot(&mut dim_img, 93.0, 26.0, &blue_cells, 1.0);
    let obs_dim = detect_duty_action_charges_for_candidates(
        &dim_img,
        widget,
        &[(Action::StellarSteadyHand, 2)],
        DutyActionLayoutMode::Dual,
        255,
        None,
        None,
    );
    assert_eq!(
        obs_dim.source,
        DutySteadyHandObservationSource::GreyedOutIcon
    );
    assert_eq!(obs_dim.observed_charges, Some(0));
    assert_eq!(obs_dim.detected_icon_kind, DutyActionIconKind::Unknown);

    // 4. Unrelated blue icon -> safely Unknown (never misclassified as SSH or MM)
    let mut blue_img = RgbaImage::from_pixel(440, 320, Rgba([28, 32, 38, 255]));
    let blue_slot = paint_pattern_slot(&mut blue_img, 38.0, 26.0, &blue_cells, 1.0);
    assert_eq!(
        classify_duty_action_left_slot_icon(&blue_img, blue_slot, false).0,
        DutyActionIconKind::Unknown
    );

    // 5. Single-slot layout (no left crafting duty action) -> SingleSlotLayout, observed_charges=Some(0), Unknown icon
    let mut single_img = RgbaImage::from_pixel(440, 320, Rgba([28, 32, 38, 255]));
    paint_pattern_slot(&mut single_img, 68.0, 26.0, &blue_cells, 1.0);
    let obs_single = detect_duty_action_charges_for_candidates(
        &single_img,
        widget,
        &multi_cands,
        DutyActionLayoutMode::Dual,
        255,
        None,
        None,
    );
    assert_eq!(obs_single.layout_mode, DutyActionLayoutMode::Single);
    assert_eq!(
        obs_single.source,
        DutySteadyHandObservationSource::SingleSlotLayout
    );
    assert_eq!(obs_single.observed_charges, Some(0));
    assert_eq!(obs_single.detected_icon_kind, DutyActionIconKind::Unknown);
}

#[test]
fn duty_action_dx11_bottom_aligned_badge_and_top_margin_neighbor_border_regression() {
    use ffprofile::{DutyActionLayoutMode, PixelRect};
    use image::{Rgba, RgbaImage};
    use vision::{
        DutySteadyHandObservationSource, IconAvailabilityState,
        detect_duty_action_charges_for_candidates,
    };

    // Real DX11 1.50x `_ActionContents` (270x180 widget, 72x72 slots)
    let scale = 1.50f32;
    let wx = 80.0f32;
    let wy = 60.0f32;
    let widget = PixelRect::new(wx, wy, 180.0 * scale, 120.0 * scale);

    let draw_slot = |img: &mut RgbaImage, lx: f32, ly: f32, dimmed: bool| -> (u32, u32, u32, u32) {
        let sx = (wx + lx * scale).round() as u32;
        let sy = (wy + ly * scale).round() as u32;
        let sw = (48.0 * scale).round() as u32;
        let sh = (48.0 * scale).round() as u32;
        for dy in 0..sh {
            for dx in 0..sw {
                let border = dx < 5 || dx + 5 >= sw || dy < 5 || dy + 5 >= sh;
                let px = if border {
                    if dimmed {
                        Rgba([144, 124, 80, 255])
                    } else {
                        Rgba([228, 192, 98, 255])
                    }
                } else {
                    let phase = (dx + dy) % 10;
                    if dimmed {
                        if phase < 2 {
                            Rgba([115, 98, 69, 255])
                        } else if phase < 8 {
                            Rgba([74, 60, 44, 255])
                        } else {
                            Rgba([21, 17, 12, 255])
                        }
                    } else if phase < 2 {
                        Rgba([230, 195, 138, 255])
                    } else if phase < 8 {
                        Rgba([148, 120, 88, 255])
                    } else {
                        Rgba([42, 34, 24, 255])
                    }
                };
                img.put_pixel(sx + dx, sy + dy, px);
            }
        }
        (sx, sy, sw, sh)
    };

    // High-contrast neighboring panel bottom border overlapping `_ActionContents` top margin y=[4..16]
    let draw_top_neighbor_border = |img: &mut RgbaImage| {
        let x0 = (wx + 20.0 * scale).round() as u32;
        let x1 = (wx + 160.0 * scale).round() as u32;
        let y0 = (wy + 3.0 * scale).round() as u32;
        let y1 = (wy + 18.0 * scale).round() as u32;
        for y in y0..y1 {
            for x in x0..x1 {
                let stripe = if ((x + y) / 2) % 2 == 0 { 220 } else { 42 };
                img.put_pixel(x, y, Rgba([stripe, stripe.saturating_sub(15), 40, 255]));
            }
        }
    };

    // Crisp 8x12 outlined digits extending down to y = 0.985 of the slot (matching real CN 7.55 DX11),
    // which previously lost the bottom bar of `2` under the old [0.42..0.95, 0.65..0.93] crop.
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
    const G3: &[&str] = &[
        ".######.", "##....##", "......##", "......##", ".....##.", "..#####.", ".....##.",
        "......##", "......##", "##....##", ".######.", "..####..",
    ];
    const G4: &[&str] = &[
        ".....##.", "....###.", "...####.", "..##.##.", ".##..##.", "##...##.", "########",
        "########", ".....##.", ".....##.", ".....##.", ".....##.",
    ];
    const GSLASH: &[&str] = &[
        "......##", "......##", ".....##.", ".....##.", "....##..", "....##..", "...##...",
        "...##...", "..##....", "..##....", ".##.....", "##......",
    ];

    let glyph_for = |d: u8| -> &'static [&'static str] {
        match d {
            0 => G0,
            1 => G1,
            2 => G2,
            3 => G3,
            _ => G4,
        }
    };

    let draw_bottom_aligned_fraction =
        |img: &mut RgbaImage, sx: u32, sy: u32, sw: u32, sh: u32, cur: u8, max: u8| {
            let glyphs = [glyph_for(cur), GSLASH, glyph_for(max)];
            // Place at [0.49..0.94, 0.78..0.985]: old crop stopping at y=0.93 slices off the base of `2`!
            let base_x = sx + (sw * 49) / 100;
            let base_y = sy + (sh * 78) / 100;
            for (gi, g) in glyphs.iter().enumerate() {
                let gx0 = base_x + (gi as u32) * 10;
                for (y, row) in g.iter().enumerate() {
                    for (x, b) in row.bytes().enumerate() {
                        if b == b'#' {
                            for oy in -1i32..=1 {
                                for ox in -1i32..=1 {
                                    let px = (gx0 + x as u32) as i32 + ox;
                                    let py = (base_y + y as u32) as i32 + oy;
                                    if px >= 0 && py >= 0 {
                                        img.put_pixel(
                                            px as u32,
                                            py as u32,
                                            Rgba([18, 18, 22, 255]),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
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

    // 1. Bottom-aligned `2/2`, `1/2`, `0/2` (dimmed), `4/4`, `3/4` with noisy top neighbor border
    for (cur, max, dimmed) in [
        (2u8, 2u8, false),
        (1, 2, false),
        (0, 2, true),
        (4, 4, false),
        (3, 4, false),
    ] {
        let mut img = RgbaImage::from_pixel(460, 320, Rgba([34, 38, 44, 255]));
        draw_top_neighbor_border(&mut img);
        let (sx, sy, sw, sh) = draw_slot(&mut img, 38.0, 26.0, dimmed);
        draw_slot(&mut img, 93.0, 26.0, false);
        draw_bottom_aligned_fraction(&mut img, sx, sy, sw, sh, cur, max);

        let obs = detect_duty_action_charges_for_candidates(
            &img,
            widget,
            &[(Action::StellarSteadyHand, max)],
            DutyActionLayoutMode::Single, // deliberately wrong prior to prove visual Dual detection!
            255,
            None,
            None,
        );
        assert_eq!(
            obs.layout_mode,
            DutyActionLayoutMode::Dual,
            "{cur}/{max}: must detect Dual despite noisy top margin"
        );
        assert!(
            obs.layout_confidence >= 0.70,
            "{cur}/{max}: Dual confidence must stay >= 0.70 with noisy top margin, got {:.2}",
            obs.layout_confidence
        );
        assert_eq!(
            obs.source,
            DutySteadyHandObservationSource::ChargeFractionOcr,
            "{cur}/{max}: must hit ChargeFractionOcr: {obs:?}"
        );
        assert_eq!(
            obs.ocr_fraction,
            Some((cur, max)),
            "{cur}/{max}: exact fraction mismatch: {obs:?}"
        );
        assert_eq!(obs.observed_charges, Some(cur));
        if dimmed {
            assert_eq!(obs.availability_state, IconAvailabilityState::Disabled);
        } else {
            assert_eq!(obs.availability_state, IconAvailabilityState::Bright);
        }
    }

    // 2. Dimmed dual-slot with no readable digits + noisy top margin -> still hits GreyedOutIcon
    let mut dim_img = RgbaImage::from_pixel(460, 320, Rgba([34, 38, 44, 255]));
    draw_top_neighbor_border(&mut dim_img);
    draw_slot(&mut dim_img, 38.0, 26.0, true);
    draw_slot(&mut dim_img, 93.0, 26.0, false);
    let obs_dim = detect_duty_action_charges_for_candidates(
        &dim_img,
        widget,
        &[(Action::StellarSteadyHand, 2)],
        DutyActionLayoutMode::Single,
        255,
        None,
        None,
    );
    assert_eq!(obs_dim.layout_mode, DutyActionLayoutMode::Dual);
    assert!(obs_dim.layout_confidence >= 0.65);
    assert_eq!(
        obs_dim.source,
        DutySteadyHandObservationSource::GreyedOutIcon
    );
    assert_eq!(obs_dim.observed_charges, Some(0));
}

#[test]
fn duty_action_outlined_badge_recovers_antialiased_one_and_translucent_scales() {
    use craft_sim::ExpertAction as Action;
    use ffprofile::{DutyActionLayoutMode, PixelRect};
    use image::{Rgba, RgbaImage};
    use vision::{DutySteadyHandObservationSource, detect_duty_action_charges_for_candidates};

    const G0: &[&str] = &[
        "..####..", ".##..##.", "##....##", "##....##", "##....##", "##....##", "##....##",
        "##....##", "##....##", "##....##", ".##..##.", "..####..",
    ];
    // Thin 1px-stem `1` and `/` matching 1.0x~1.25x anti-aliased FFXIV AXIS strokes
    const G1_THIN: &[&str] = &[
        "...#....", "..##....", "...#....", "...#....", "...#....", "...#....", "...#....",
        "...#....", "...#....", "...#....", "...#....", "..###...",
    ];
    const G2: &[&str] = &[
        ".######.", "##....##", "......##", "......##", ".....##.", "....##..", "...##...",
        "..##....", ".##.....", "##......", "########", "########",
    ];
    const G3: &[&str] = &[
        ".######.", "##....##", "......##", "......##", ".....##.", "..#####.", ".....##.",
        "......##", "......##", "##....##", ".######.", "..####..",
    ];
    const G4: &[&str] = &[
        ".....##.", "....###.", "...####.", "..##.##.", ".##..##.", "##...##.", "########",
        "########", ".....##.", ".....##.", ".....##.", ".....##.",
    ];
    const GSLASH_THIN: &[&str] = &[
        "......#.", "......#.", ".....#..", ".....#..", "....#...", "....#...", "...#....",
        "...#....", "..#.....", "..#.....", ".#......", "#.......",
    ];

    let glyph_for = |d: u8| -> &'static [&'static str] {
        match d {
            0 => G0,
            1 => G1_THIN,
            2 => G2,
            3 => G3,
            _ => G4,
        }
    };

    let build_scene = |scale: f32,
                       bg: Rgba<u8>,
                       cur: u8,
                       max: u8,
                       num_luma: u8,
                       slash_luma: u8,
                       den_luma: u8,
                       draw_text: bool|
     -> (RgbaImage, PixelRect) {
        let wx = 40.0f32;
        let wy = 30.0f32;
        let widget = PixelRect::new(wx, wy, 180.0 * scale, 120.0 * scale);
        let fw = (wx + widget.width + 60.0).ceil() as u32;
        let fh = (wy + widget.height + 60.0).ceil() as u32;
        let mut img = RgbaImage::from_pixel(fw, fh, bg);

        let draw_slot = |img: &mut RgbaImage, lx: f32, ly: f32| -> (u32, u32, u32, u32) {
            let sx = (wx + lx * scale).round() as u32;
            let sy = (wy + ly * scale).round() as u32;
            let sw = (48.0 * scale).round() as u32;
            let sh = (48.0 * scale).round() as u32;
            for dy in 0..sh {
                for dx in 0..sw {
                    let border = dx < 4 || dx + 4 >= sw || dy < 4 || dy + 4 >= sh;
                    let px = if border {
                        Rgba([232, 198, 108, 255])
                    } else if (dx + dy) % 8 < 4 {
                        // Bright golden icon body (`mean_v >= 0.65`) so old `mean_v < 0.48` fallback never fired
                        Rgba([218, 184, 122, 255])
                    } else {
                        Rgba([162, 134, 92, 255])
                    };
                    img.put_pixel(sx + dx, sy + dy, px);
                }
            }
            (sx, sy, sw, sh)
        };

        let (sx, sy, sw, sh) = draw_slot(&mut img, 38.0, 26.0);
        draw_slot(&mut img, 93.0, 26.0);

        if draw_text {
            let glyphs = [
                (glyph_for(cur), num_luma),
                (GSLASH_THIN, slash_luma),
                (glyph_for(max), den_luma),
            ];
            let target_h = (sh as f32 * 0.21).round().clamp(9.0, 14.0) as u32;
            let target_w = (sw as f32 * 0.14).round().clamp(6.0, 9.0) as u32;
            let step_x = target_w + 1;
            let total_w = step_x * 2 + target_w;
            let base_x = sx + sw.saturating_sub(total_w + 2);
            let base_y = sy + sh.saturating_sub(target_h + 1);

            for (gi, &(g, _)) in glyphs.iter().enumerate() {
                let gx0 = base_x + (gi as u32) * step_x;
                for ty in 0..target_h {
                    let sy_g = ((ty as usize) * g.len()) / (target_h as usize);
                    let row = g[sy_g].as_bytes();
                    for tx in 0..target_w {
                        let sx_g = ((tx as usize) * row.len()) / (target_w as usize);
                        if row[sx_g] == b'#' {
                            for oy in -1i32..=1 {
                                for ox in -1i32..=1 {
                                    let px = (gx0 + tx) as i32 + ox;
                                    let py = (base_y + ty) as i32 + oy;
                                    if px >= 0 && py >= 0 && (px as u32) < fw && (py as u32) < fh {
                                        img.put_pixel(
                                            px as u32,
                                            py as u32,
                                            Rgba([20, 20, 24, 255]),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (gi, &(g, luma)) in glyphs.iter().enumerate() {
                let gx0 = base_x + (gi as u32) * step_x;
                for ty in 0..target_h {
                    let sy_g = ((ty as usize) * g.len()) / (target_h as usize);
                    let row = g[sy_g].as_bytes();
                    for tx in 0..target_w {
                        let sx_g = ((tx as usize) * row.len()) / (target_w as usize);
                        if row[sx_g] == b'#' {
                            img.put_pixel(gx0 + tx, base_y + ty, Rgba([luma, luma, luma, 255]));
                        }
                    }
                }
            }
        }
        (img, widget)
    };

    // 1. Bright icon with anti-aliased dim thin `1`/`/` (luma 182/186 vs thick denominator 248):
    //    `HudOverlay` luma_floor = 248 - 29 = 219 previously erased `1` and `/` completely!
    for (scale, bg, cur, max) in [
        (1.00f32, Rgba([34, 38, 44, 255]), 1u8, 2u8), // Dark theme, 100% scale, 1/2
        (1.00f32, Rgba([232, 224, 210, 255]), 1, 2),  // Light theme, 100% scale, 1/2
        (1.25f32, Rgba([34, 38, 44, 255]), 1, 3),     // Dark theme, 125% scale, 1/3
        (1.25f32, Rgba([28, 46, 72, 255]), 1, 4),     // Classic blue theme, 125% scale, 1/4
        (1.50f32, Rgba([34, 38, 44, 255]), 1, 2),     // 150% scale, 1/2
        (1.00f32, Rgba([34, 38, 44, 255]), 2, 2),     // 100% scale, 2/2
    ] {
        let (img, widget) = build_scene(scale, bg, cur, max, 182, 186, 248, true);
        let obs = detect_duty_action_charges_for_candidates(
            &img,
            widget,
            &[(Action::StellarSteadyHand, max)],
            DutyActionLayoutMode::Dual,
            255,
            None,
            None,
        );
        assert_eq!(
            obs.source,
            DutySteadyHandObservationSource::ChargeFractionOcr,
            "scale={scale} {cur}/{max} dim thin strokes must hit ChargeFractionOcr: {obs:?}"
        );
        assert_eq!(
            obs.ocr_fraction,
            Some((cur, max)),
            "scale={scale} {cur}/{max} fraction mismatch: {obs:?}"
        );
    }

    // 2. Semi-transparent HUD (`addon_alpha = 180`, peak white 166 < 188 HudOverlay cutoff)
    for (cur, max) in [(1u8, 2u8), (2, 2), (0, 2)] {
        let (img, widget) = build_scene(
            1.25,
            Rgba([220, 215, 205, 255]),
            cur,
            max,
            156,
            158,
            166,
            true,
        );
        let obs = detect_duty_action_charges_for_candidates(
            &img,
            widget,
            &[(Action::StellarSteadyHand, max)],
            DutyActionLayoutMode::Dual,
            180,
            None,
            None,
        );
        assert_eq!(
            obs.source,
            DutySteadyHandObservationSource::ChargeFractionOcr,
            "translucent HUD {cur}/{max} must hit ChargeFractionOcr: {obs:?}"
        );
        assert_eq!(
            obs.ocr_fraction,
            Some((cur, max)),
            "translucent HUD {cur}/{max} mismatch: {obs:?}"
        );
    }

    // 3. Negative control: bright golden icon with NO text must NOT fabricate ChargeFractionOcr
    let (no_text_img, widget) = build_scene(1.25, Rgba([232, 224, 210, 255]), 1, 2, 0, 0, 0, false);
    let obs_empty = detect_duty_action_charges_for_candidates(
        &no_text_img,
        widget,
        &[(Action::StellarSteadyHand, 2)],
        DutyActionLayoutMode::Dual,
        255,
        None,
        None,
    );
    assert_ne!(
        obs_empty.source,
        DutySteadyHandObservationSource::ChargeFractionOcr,
        "bright icon with no text must not fabricate OCR: {obs_empty:?}"
    );
    assert_eq!(obs_empty.ocr_fraction, None);
}
