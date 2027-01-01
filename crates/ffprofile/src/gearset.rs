//! Thin re-export of `icexiv_data::dat::gearset` plus DoH Soul Crystal helpers
//! for `ffprofile` consumers.
//!
//! Binary `GEARSET.DAT` decoding (`UserFileEvent`, `file_id = 5`, XOR `0x73`) is
//! implemented upstream in `icexiv-data::dat::gearset`.

pub use icexiv_data::dat::gearset::{
    ENTRY_SIZE_LEGACY as GEARSET_ENTRY_SIZE_LEGACY, ENTRY_SIZE_V6D as GEARSET_ENTRY_SIZE_V6D,
    FILE_ID as GEARSET_FILE_ID, GEARSET_FLAG_DISPLAY_FACEWEAR, GEARSET_FLAG_DISPLAY_HEADGEAR,
    GEARSET_FLAG_DISPLAY_WEAPON, GEARSET_FLAG_EXISTS, GEARSET_FLAG_HAS_EQUIP_MISMATCH,
    GEARSET_FLAG_VISOR_TOGGLED, GearsetData, GearsetEntry, GearsetEquipSlot, GearsetItem,
    INDEX_NONE as GEARSET_INDEX_NONE, ITEM_COUNT as GEARSET_ITEM_COUNT,
    ITEM_SIZE as GEARSET_ITEM_SIZE, SLOT_COUNT as GEARSET_SLOT_COUNT,
    USER_SLOT_LIMIT as GEARSET_USER_SLOT_LIMIT, VERSION_FACEWEAR_FLAG as GEARSET_CURRENT_VERSION,
    VERSION_GLAMOUR_PLATE as GEARSET_VERSION_GLAMOUR_PLATE,
    VERSION_GLASSES as GEARSET_VERSION_GLASSES, XOR_KEY as GEARSET_XOR_KEY,
    XOR_MARKER as GEARSET_XOR_MARKER,
};

/// Minimum FFXIV `ClassJob` row ID for Disciples of the Hand (CRP = 8).
pub const DOH_CLASS_JOB_ID_MIN: u8 = 8;
/// Maximum FFXIV `ClassJob` row ID for Disciples of the Hand (CUL = 15).
pub const DOH_CLASS_JOB_ID_MAX: u8 = 15;
/// Base `Item` row ID for the 8 DoH specialist crystals ("Soul of the Crafter"):
/// - `8`  (CRP / 刻木匠): `10337` (Soul of the Carpenter)
/// - `9`  (BSM / 锻铁匠): `10338` (Soul of the Blacksmith)
/// - `10` (ARM / 铸甲匠): `10339` (Soul of the Armorer)
/// - `11` (GSM / 雕金匠): `10340` (Soul of the Goldsmith)
/// - `12` (LTW / 制革匠): `10341` (Soul of the Leatherworker)
/// - `13` (WVR / 裁衣匠): `10342` (Soul of the Weaver)
/// - `14` (ALC / 炼金术士): `10343` (Soul of the Alchemist)
/// - `15` (CUL / 烹调师): `10344` (Soul of the Culinarian)
pub const DOH_SOUL_CRYSTAL_ITEM_ID_BASE: u32 = 10_337;

/// Returns the expected FFXIV `Item` row ID for a DoH specialist Soul Crystal
/// (`ClassJob` `8..=15` -> `10337..=10344`), or `None` for non-DoH jobs.
pub const fn doh_soul_crystal_item_id(class_job_id: u8) -> Option<u32> {
    if class_job_id >= DOH_CLASS_JOB_ID_MIN && class_job_id <= DOH_CLASS_JOB_ID_MAX {
        Some(DOH_SOUL_CRYSTAL_ITEM_ID_BASE + (class_job_id - DOH_CLASS_JOB_ID_MIN) as u32)
    } else {
        None
    }
}

/// Returns the normalized base `Item` row ID stored in `entry`'s `SoulCrystal` slot (`items[13]`).
pub const fn gearset_soul_crystal_base_item_id(entry: &GearsetEntry) -> u32 {
    entry.soul_crystal().base_item_id()
}

/// Returns `true` when `entry`'s `SoulCrystal` slot (`items[13]`) is non-empty (`base_item_id != 0`).
///
/// Combat jobs also equip job soul crystals in this slot; use [`gearset_is_doh_specialist`]
/// to check specifically for a DoH crafter specialist crystal.
pub const fn gearset_has_soul_crystal(entry: &GearsetEntry) -> bool {
    gearset_soul_crystal_base_item_id(entry) != 0
}

/// Returns `true` iff `entry` belongs to a DoH crafting job (`class_job_id` in `8..=15`) AND its
/// `SoulCrystal` slot (`items[13]`) holds that job's matching Soul of the Crafter item ID
/// (`10337..=10344`). Combat and gatherer gearsets always return `false`.
pub const fn gearset_is_doh_specialist(entry: &GearsetEntry) -> bool {
    match doh_soul_crystal_item_id(entry.class_job_id) {
        Some(expected_item_id) => gearset_soul_crystal_base_item_id(entry) == expected_item_id,
        None => false,
    }
}

/// Extension helpers on [`GearsetEntry`] for `SoulCrystal` & DoH specialist queries.
pub trait GearsetEntryExt {
    /// Normalized base `Item` row ID in the `SoulCrystal` slot (`0` when empty).
    fn soul_crystal_base_item_id(&self) -> u32;
    /// Whether any soul crystal is equipped in the `SoulCrystal` slot.
    fn has_soul_crystal(&self) -> bool;
    /// Whether this entry is a DoH (`8..=15`) gearset equipping its matching Soul of the Crafter.
    fn is_doh_specialist(&self) -> bool;
}

impl GearsetEntryExt for GearsetEntry {
    fn soul_crystal_base_item_id(&self) -> u32 {
        gearset_soul_crystal_base_item_id(self)
    }

    fn has_soul_crystal(&self) -> bool {
        gearset_has_soul_crystal(self)
    }

    fn is_doh_specialist(&self) -> bool {
        gearset_is_doh_specialist(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{DatFile, ProfileLoadError};

    #[test]
    fn dat_file_loads_upstream_gearset_and_rejects_empty_or_corrupt_files() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("GEARSET.DAT");

        let mut gs = GearsetData {
            current_gearset_index: 23,
            has_unsaved_changes: false,
            ..Default::default()
        };
        gs.entries[23].id = 23;
        gs.entries[23].name = "裁衣匠 751".to_string();
        gs.entries[23].class_job_id = 13;
        gs.entries[23].flags = GEARSET_FLAG_EXISTS;
        gs.entries[23].items[GearsetEquipSlot::MainHand.index()].item_id = 49_153;
        gs.entries[23].items[GearsetEquipSlot::SoulCrystal.index()].item_id = 10_342;
        std::fs::write(&path, gs.to_bytes()).expect("write gearset");

        let loaded = GearsetData::from_file(&path).expect("load GEARSET.DAT via DatFile");
        let active = loaded.synced_active_gearset().expect("synced gearset");
        assert_eq!(active.class_job_id, 13);
        assert_eq!(active.main_hand_base_item_id(), 49_153);
        assert_eq!(active.soul_crystal_base_item_id(), 10_342);
        assert!(active.has_soul_crystal());
        assert!(active.is_doh_specialist());

        std::fs::write(&path, b"").expect("truncate");
        let empty_err = GearsetData::from_file(&path).expect_err("0-byte file must fail");
        assert!(matches!(
            empty_err,
            ProfileLoadError::InvalidFormat {
                file: "GEARSET.DAT",
                ..
            }
        ));

        std::fs::write(&path, b"corrupt-gearset-bytes").expect("corrupt");
        let corrupt_err = GearsetData::from_file(&path).expect_err("corrupt file must fail");
        assert!(matches!(
            corrupt_err,
            ProfileLoadError::InvalidFormat {
                file: "GEARSET.DAT",
                ..
            }
        ));
    }

    #[test]
    fn doh_specialist_detection_verifies_exact_crystal_and_rejects_combat_and_mismatches() {
        // All 8 DoH jobs (8..=15) map to Soul of the Crafter item IDs 10337..=10344
        for cj in 8u8..=15u8 {
            let expected_id = 10_337 + u32::from(cj - 8);
            assert_eq!(doh_soul_crystal_item_id(cj), Some(expected_id));

            let mut entry = GearsetEntry {
                id: 0,
                class_job_id: cj,
                flags: GEARSET_FLAG_EXISTS,
                ..Default::default()
            };
            // Empty soul crystal slot -> not specialist
            assert_eq!(entry.soul_crystal_base_item_id(), 0);
            assert!(!entry.has_soul_crystal());
            assert!(!entry.is_doh_specialist());

            // Matching Soul of the Crafter -> specialist
            entry.items[GearsetEquipSlot::SoulCrystal.index()].item_id = expected_id;
            assert_eq!(entry.soul_crystal_base_item_id(), expected_id);
            assert!(entry.has_soul_crystal());
            assert!(entry.is_doh_specialist());

            // Wrong DoH job's crystal in this slot -> rejected
            let other_id = if expected_id == 10_337 {
                10_342
            } else {
                10_337
            };
            entry.items[GearsetEquipSlot::SoulCrystal.index()].item_id = other_id;
            assert!(entry.has_soul_crystal());
            assert!(!entry.is_doh_specialist());
        }

        // Combat job (WHM = 24) with combat Soul Crystal (4547) must NEVER be misjudged as DoH specialist
        let mut whm = GearsetEntry {
            id: 1,
            class_job_id: 24,
            flags: GEARSET_FLAG_EXISTS,
            ..Default::default()
        };
        whm.items[GearsetEquipSlot::SoulCrystal.index()].item_id = 4547;
        assert_eq!(doh_soul_crystal_item_id(24), None);
        assert!(whm.has_soul_crystal());
        assert!(!whm.is_doh_specialist());

        // Even if a non-DoH entry somehow carried a crafter crystal ID, non-DoH is always false
        whm.items[GearsetEquipSlot::SoulCrystal.index()].item_id = 10_342;
        assert!(!whm.is_doh_specialist());

        // Gatherer (MIN = 16) -> always false
        let min = GearsetEntry {
            id: 2,
            class_job_id: 16,
            flags: GEARSET_FLAG_EXISTS,
            ..Default::default()
        };
        assert_eq!(doh_soul_crystal_item_id(16), None);
        assert!(!min.has_soul_crystal());
        assert!(!min.is_doh_specialist());
    }
}
