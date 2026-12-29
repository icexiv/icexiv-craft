//! Thin re-export of `icexiv_data::dat::gearset` for `ffprofile` consumers.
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
        std::fs::write(&path, gs.to_bytes()).expect("write gearset");

        let loaded = GearsetData::from_file(&path).expect("load GEARSET.DAT via DatFile");
        let active = loaded.synced_active_gearset().expect("synced gearset");
        assert_eq!(active.class_job_id, 13);
        assert_eq!(active.main_hand_base_item_id(), 49_153);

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
}
