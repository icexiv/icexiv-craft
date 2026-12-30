//! FFXIV crafting recipe database backed directly by `icexiv-data` SqPack Excel decoding,
//! with a compact reproducible gzipped binary snapshot for offline/CI/`--sim` environments.
//!
//! Decoded official FFXIV Excel sheets:
//! - `RecipeLevelTable`
//! - `GathererCrafterLvAdjustTable`
//! - `Recipe`
//! - `Item` (CN/EN name + `CanBeHq`/`AlwaysCollectable`/`IsCollectable` + DoH MainHand tools)
//! - `GathererCrafterTool` (`1.75×` Good-condition DoH tool IDs)
//! - `WKSMissionUnit`, `WKSMissionToDo`, `WKSMissionToDoEvalutionItem`, `WKSMissionToDoEvalutionRefin`,
//!   `WKSMissionToDoRecover`, `WKSItemInfo`, `WKSMissionSupplyItem`, `WKSMissionRecipe`
//!   (full Cosmic Exploration mission metadata + Stellar Steady Hand / Material Miracle charges)

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use icexiv_data::excel::{ColumnType, Excel, Exh, Language, Value};
use icexiv_data::sqpack::{SqPack, local::Local};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cosmic::{
    CosmicDeliverable, CosmicMissionRecipeEntry, CosmicMissionRecord, CosmicMissionStage,
    CosmicRecipeRole,
};

/// Optional environment variable pointing to a local FFXIV `game/sqpack` directory
/// for live Excel decoding via `icexiv-data`.
pub const SQPACK_DIR_ENV_VAR: &str = "ICEXIV_FFXIV_SQPACK_DIR";

/// Official FFXIV Action row ID for Stellar Steady Hand (`宇宙稳手`).
pub const STELLAR_STEADY_HAND_ACTION_ID: u32 = 46_843;

/// Official FFXIV Action row ID for Material Miracle (`材料奇迹`).
pub const MATERIAL_MIRACLE_ACTION_ID: u32 = 41_269;

const SNAPSHOT_MAGIC: &[u8; 4] = b"ICXR";
/// Snapshot format version:
/// - v1: base tables + recipes + items
/// - v2: adds `ItemRecord.icon_id`
/// - v3: adds `RecipeRecord.material_miracle_charges` extracted from `WKSMissionToDo` (action 41269)
/// - v4: adds `good_175_tool_ids` (`GathererCrafterTool`) + `doh_main_hand_tools` (`Item` DoH MainHand metadata)
/// - v5: adds `RecipeRecord.cosmic_mission_id` + full static `cosmic_missions` (`WKSMissionUnit` & linked EXD tables)
const SNAPSHOT_FORMAT_VERSION: u32 = 5;

const EMBEDDED_SNAPSHOT_GZ: &[u8] = include_bytes!("../data/recipes.icexiv.gz");

#[derive(Debug, Error)]
pub enum RecipeDbError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("SqPack / Excel read error ({sheet}): {message}")]
    Excel {
        sheet: &'static str,
        message: String,
    },
    #[error(
        "Excel schema mismatch in {sheet} column {column}: expected {expected:?}, got {actual:?}"
    )]
    SchemaMismatch {
        sheet: &'static str,
        column: usize,
        expected: ColumnType,
        actual: Option<ColumnType>,
    },
    #[error("invalid offline recipe snapshot: {0}")]
    InvalidSnapshot(String),
}

/// One row from FFXIV `RecipeLevelTable`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeLevelRecord {
    pub rlvl: u16,
    pub job_level: u8,
    pub stars: u8,
    pub max_progress: u32,
    pub max_quality: u32,
    pub progress_div: u32,
    pub quality_div: u32,
    pub progress_mod: u32,
    pub quality_mod: u32,
    pub max_durability: u16,
    pub conditions_flag: u16,
}

/// Minimal crafted-item metadata extracted from FFXIV `Item`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ItemRecord {
    pub id: u32,
    pub name: String,
    pub always_collectable: bool,
    pub icon_id: u32,
}

/// Compact DoH MainHand tool metadata extracted from FFXIV `Item`
/// (`EquipSlotCategory == 1` and `ItemUICategory` in `{12, 14, 16, 18, 20, 22, 24, 26}`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DohToolRecord {
    pub item_id: u32,
    pub name: String,
    pub icon_id: u32,
}

/// One valid DoH crafting recipe extracted from FFXIV `Recipe` + `WKSMission*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeRecord {
    pub id: u32,
    pub item_id: u32,
    pub job_id: u8,
    pub recipe_level: u16,
    pub max_level_scaling: u8,
    pub progress_factor: u16,
    pub quality_factor: u16,
    pub durability_factor: u16,
    pub required_quality: u32,
    pub req_craftsmanship: u16,
    pub req_control: u16,
    pub is_expert: bool,
    pub is_cosmic: bool,
    pub stellar_steady_hand_charges: u8,
    /// Cosmic Exploration `MaterialMiracle` (`材料奇迹`, Action ID 41269) charges extracted from `WKSMissionToDo`.
    pub material_miracle_charges: u8,
    /// Owning Cosmic Exploration `WKSMissionUnit.RowId` (`None` for non-Cosmic recipes or v1-v4 snapshots).
    #[serde(default)]
    pub cosmic_mission_id: Option<u16>,
}

/// Complete FFXIV crafting recipe catalog loaded from local SqPack (`icexiv-data`)
/// or from the reproducible offline snapshot.
#[derive(Debug, Clone)]
pub struct RecipeDatabase {
    game_version: String,
    rlvls: Vec<RecipeLevelRecord>,
    level_adjust: Vec<u16>,
    recipes: Vec<RecipeRecord>,
    items: Vec<ItemRecord>,
    /// Sorted `Item` row IDs from `GathererCrafterTool` with `col[0] == 1 && col[1] == 25` (`1.75×` Good bonus).
    good_175_tool_ids: Vec<u32>,
    /// Sorted compact metadata for all DoH MainHand tools (`EquipSlotCategory == 1`, `ItemUICategory` in `{12,14,16,18,20,22,24,26}`).
    doh_main_hand_tools: Vec<DohToolRecord>,
    /// Sorted static metadata for all Cosmic Exploration crafting missions (`WKSMissionUnit`).
    cosmic_missions: Vec<CosmicMissionRecord>,
    /// O(1) lookup from `mission_id` -> index in `cosmic_missions` (`u16::MAX` = absent).
    cosmic_mission_index_by_id: Vec<u16>,
    /// O(1) lookup from `recipe_id` -> index in `cosmic_missions`.
    cosmic_mission_index_by_recipe: HashMap<u32, u16>,
}

static ACTIVE_DB: OnceLock<RwLock<Arc<RecipeDatabase>>> = OnceLock::new();
static EMBEDDED_DB: OnceLock<Arc<RecipeDatabase>> = OnceLock::new();

impl RecipeDatabase {
    /// Load the embedded offline snapshot generated from real FFXIV game data via `icexiv-data`.
    pub fn embedded() -> Arc<Self> {
        EMBEDDED_DB
            .get_or_init(|| {
                Arc::new(
                    Self::from_gzip_bytes(EMBEDDED_SNAPSHOT_GZ)
                        .expect("embedded recipes.icexiv.gz must be valid"),
                )
            })
            .clone()
    }

    /// Return the active global recipe database.
    ///
    /// On first access, if `ICEXIV_FFXIV_SQPACK_DIR` points to a valid FFXIV `game/sqpack`
    /// directory, loads live data through `icexiv-data`; otherwise uses [`Self::embedded`].
    pub fn global() -> Arc<Self> {
        let cell = ACTIVE_DB.get_or_init(|| {
            let db = std::env::var_os(SQPACK_DIR_ENV_VAR)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .and_then(|dir| Self::from_sqpack_dir(&dir).ok())
                .map(Arc::new)
                .unwrap_or_else(Self::embedded);
            RwLock::new(db)
        });
        cell.read()
            .map(|guard| guard.clone())
            .unwrap_or_else(|_| Self::embedded())
    }

    /// Replace the active global database with a freshly loaded instance (e.g. from local SqPack).
    pub fn install_global(db: Arc<Self>) {
        let cell = ACTIVE_DB.get_or_init(|| RwLock::new(db.clone()));
        if let Ok(mut guard) = cell.write() {
            *guard = db;
        }
    }

    /// Attempt to load live FFXIV Excel sheets from `sqpack_dir` and activate them globally.
    pub fn activate_sqpack_dir(sqpack_dir: &Path) -> Result<Arc<Self>, RecipeDbError> {
        let db = Arc::new(Self::from_sqpack_dir(sqpack_dir)?);
        Self::install_global(db.clone());
        Ok(db)
    }

    /// Load directly from a local FFXIV `game/sqpack` (or `game/` parent) directory using `icexiv-data`.
    pub fn from_sqpack_dir(dir: &Path) -> Result<Self, RecipeDbError> {
        let sqpack_dir = resolve_sqpack_dir(dir);
        let game_version = read_game_version(&sqpack_dir);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(Self::load_from_sqpack_async(&sqpack_dir, game_version))
    }

    async fn load_from_sqpack_async(
        sqpack_dir: &Path,
        game_version: String,
    ) -> Result<Self, RecipeDbError> {
        let source = Local::new(sqpack_dir).await?;
        let pack = SqPack::new(source);

        // 1. RecipeLevelTable
        let rlvl_sheet =
            pack.open_sheet("RecipeLevelTable")
                .await
                .map_err(|e| RecipeDbError::Excel {
                    sheet: "RecipeLevelTable",
                    message: e.to_string(),
                })?;
        expect_columns(
            "RecipeLevelTable",
            rlvl_sheet.header(),
            &[
                (0, ColumnType::UInt8),
                (1, ColumnType::UInt8),
                (3, ColumnType::UInt16),
                (4, ColumnType::UInt32),
                (5, ColumnType::UInt8),
                (6, ColumnType::UInt8),
                (7, ColumnType::UInt8),
                (8, ColumnType::UInt8),
                (9, ColumnType::UInt16),
                (10, ColumnType::UInt16),
            ],
        )?;
        let mut rlvl_map: BTreeMap<u16, RecipeLevelRecord> = BTreeMap::new();
        let mut max_rlvl = 0u16;
        let mut pages = rlvl_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "RecipeLevelTable",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "RecipeLevelTable",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                let id = u16::try_from(row.id()).unwrap_or(u16::MAX);
                max_rlvl = max_rlvl.max(id);
                let rec = RecipeLevelRecord {
                    rlvl: id,
                    job_level: field_u32(&row, 0, "RecipeLevelTable")? as u8,
                    stars: field_u32(&row, 1, "RecipeLevelTable")? as u8,
                    max_progress: field_u32(&row, 3, "RecipeLevelTable")?,
                    max_quality: field_u32(&row, 4, "RecipeLevelTable")?,
                    progress_div: field_u32(&row, 5, "RecipeLevelTable")?,
                    quality_div: field_u32(&row, 6, "RecipeLevelTable")?,
                    progress_mod: field_u32(&row, 7, "RecipeLevelTable")?,
                    quality_mod: field_u32(&row, 8, "RecipeLevelTable")?,
                    max_durability: field_u32(&row, 9, "RecipeLevelTable")? as u16,
                    conditions_flag: field_u32(&row, 10, "RecipeLevelTable")? as u16,
                };
                rlvl_map.insert(id, rec);
            }
        }
        let mut rlvls = vec![RecipeLevelRecord::default(); usize::from(max_rlvl) + 1];
        for (id, rec) in rlvl_map {
            rlvls[usize::from(id)] = rec;
        }

        // 2. GathererCrafterLvAdjustTable (col 0 = RecipeLevel for DoH)
        let adj_sheet = pack
            .open_sheet("GathererCrafterLvAdjustTable")
            .await
            .map_err(|e| RecipeDbError::Excel {
                sheet: "GathererCrafterLvAdjustTable",
                message: e.to_string(),
            })?;
        expect_columns(
            "GathererCrafterLvAdjustTable",
            adj_sheet.header(),
            &[(0, ColumnType::UInt16)],
        )?;
        let mut level_adjust = vec![0u16; 101];
        let mut pages = adj_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "GathererCrafterLvAdjustTable",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "GathererCrafterLvAdjustTable",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                let idx = row.id() as usize;
                if idx < level_adjust.len() {
                    level_adjust[idx] = field_u32(&row, 0, "GathererCrafterLvAdjustTable")? as u16;
                }
            }
        }

        // 3. Recipe (all valid DoH recipes + extra raw columns needed for Cosmic mission enrichment)
        let recipe_sheet = pack
            .open_sheet("Recipe")
            .await
            .map_err(|e| RecipeDbError::Excel {
                sheet: "Recipe",
                message: e.to_string(),
            })?;
        expect_columns(
            "Recipe",
            recipe_sheet.header(),
            &[
                (1, ColumnType::Int32),
                (2, ColumnType::UInt16),
                (3, ColumnType::UInt16),
                (4, ColumnType::Int32),
                (5, ColumnType::UInt8),
                (6, ColumnType::Int32),
                (8, ColumnType::Int32),
                (10, ColumnType::Int32),
                (12, ColumnType::Int32),
                (14, ColumnType::Int32),
                (16, ColumnType::Int32),
                (18, ColumnType::Int32),
                (20, ColumnType::Int32),
                (25, ColumnType::UInt8),
                (26, ColumnType::UInt16),
                (27, ColumnType::UInt16),
                (28, ColumnType::UInt16),
                (29, ColumnType::UInt32),
                (30, ColumnType::UInt16),
                (31, ColumnType::UInt16),
                (44, ColumnType::UInt8),
                (45, ColumnType::UInt16),
            ],
        )?;
        let mut recipes = Vec::new();
        let mut recipe_extras: HashMap<u32, RawRecipeExtra> = HashMap::new();
        let mut needed_items: BTreeSet<u32> = BTreeSet::new();
        let mut pages = recipe_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "Recipe",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "Recipe",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                let job_id_raw = field_u32(&row, 1, "Recipe")?;
                let item_id = field_u32(&row, 4, "Recipe")?;
                if item_id == 0 || job_id_raw >= 8 {
                    continue;
                }
                let rid = row.id();
                let recipe_level = field_u32(&row, 2, "Recipe")? as u16;
                let max_level_scaling = field_u32(&row, 3, "Recipe")? as u8;
                let amount_result = field_u32(&row, 5, "Recipe")? as u8;
                let mut ingredients = [0u32; 8];
                for (slot, ing_slot) in ingredients.iter_mut().enumerate() {
                    *ing_slot = field_u32(&row, 6 + slot * 2, "Recipe")?;
                }
                let material_quality_factor = field_u32(&row, 25, "Recipe")? as u8;
                let progress_factor = field_u32(&row, 26, "Recipe")? as u16;
                let quality_factor = field_u32(&row, 27, "Recipe")? as u16;
                let durability_factor = field_u32(&row, 28, "Recipe")? as u16;
                let required_quality = field_u32(&row, 29, "Recipe")?;
                let req_craftsmanship = field_u32(&row, 30, "Recipe")? as u16;
                let req_control = field_u32(&row, 31, "Recipe")? as u16;
                let is_expert = field_bool(&row, 43, "Recipe")?;
                let collectable_meta_key = field_u32(&row, 44, "Recipe")? as u8;
                let collectable_meta = field_u32(&row, 45, "Recipe")? as u16;

                needed_items.insert(item_id);
                recipe_extras.insert(
                    rid,
                    RawRecipeExtra {
                        item_id,
                        amount_result,
                        ingredients,
                        material_quality_factor,
                        required_quality,
                        collectable_meta_key,
                        collectable_meta,
                    },
                );
                recipes.push(RecipeRecord {
                    id: rid,
                    item_id,
                    job_id: job_id_raw as u8,
                    recipe_level,
                    max_level_scaling,
                    progress_factor,
                    quality_factor,
                    durability_factor,
                    required_quality,
                    req_craftsmanship,
                    req_control,
                    is_expert,
                    is_cosmic: false,
                    stellar_steady_hand_charges: 0,
                    material_miracle_charges: 0,
                    cosmic_mission_id: None,
                });
            }
        }
        recipes.sort_by_key(|r| r.id);

        // 4. GathererCrafterTool (structured 1.75× Good-condition DoH tool IDs: col[0] == 1 && col[1] == 25)
        let mut good_175_tool_ids: Vec<u32> = Vec::new();
        if let Ok(gct_sheet) = pack.open_sheet("GathererCrafterTool").await {
            expect_columns(
                "GathererCrafterTool",
                gct_sheet.header(),
                &[(0, ColumnType::UInt8), (1, ColumnType::UInt8)],
            )?;
            let mut pages = gct_sheet
                .pages(Language::None)
                .map_err(|e| RecipeDbError::Excel {
                    sheet: "GathererCrafterTool",
                    message: e.to_string(),
                })?;
            while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
                sheet: "GathererCrafterTool",
                message: e.to_string(),
            })? {
                for row in page.rows() {
                    let effect_type = field_u32(&row, 0, "GathererCrafterTool")?;
                    let effect_param = field_u32(&row, 1, "GathererCrafterTool")?;
                    if effect_type == 1 && effect_param == 25 {
                        good_175_tool_ids.push(row.id());
                    }
                }
            }
            good_175_tool_ids.sort_unstable();
            good_175_tool_ids.dedup();
        }

        // 5. Item (items referenced by valid recipes + compact DoH MainHand tool metadata)
        let item_sheet = pack
            .open_sheet("Item")
            .await
            .map_err(|e| RecipeDbError::Excel {
                sheet: "Item",
                message: e.to_string(),
            })?;
        expect_columns(
            "Item",
            item_sheet.header(),
            &[
                (10, ColumnType::UInt16),
                (15, ColumnType::UInt8),
                (17, ColumnType::UInt8),
            ],
        )?;
        let item_lang = choose_preferred_language(item_sheet.header());
        let mut items = Vec::with_capacity(needed_items.len());
        let mut item_flags: HashMap<u32, (bool, bool)> = HashMap::with_capacity(needed_items.len());
        let mut doh_main_hand_tools: Vec<DohToolRecord> = Vec::with_capacity(1024);
        let mut pages = item_sheet
            .pages(item_lang)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "Item",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "Item",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                let id = row.id();
                let is_needed_recipe_item = needed_items.contains(&id);
                let ui_cat = field_u32(&row, 15, "Item")?;
                let equip_slot = field_u32(&row, 17, "Item")?;
                let is_doh_main_hand =
                    equip_slot == 1 && matches!(ui_cat, 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26);
                if !is_needed_recipe_item && !is_doh_main_hand {
                    continue;
                }
                let name9 = field_string(&row, 9, "Item")?;
                let name = if !name9.is_empty() {
                    name9
                } else {
                    field_string(&row, 0, "Item")?
                };
                let icon_id = field_u32(&row, 10, "Item")?;
                if is_needed_recipe_item {
                    let can_be_hq = field_bool(&row, 27, "Item")?;
                    let always_collectable = field_bool(&row, 37, "Item")?;
                    let is_collectable = always_collectable || field_bool(&row, 38, "Item")?;
                    item_flags.insert(id, (can_be_hq, is_collectable));
                    items.push(ItemRecord {
                        id,
                        name: name.clone(),
                        always_collectable,
                        icon_id,
                    });
                }
                if is_doh_main_hand {
                    doh_main_hand_tools.push(DohToolRecord {
                        item_id: id,
                        name,
                        icon_id,
                    });
                }
            }
        }
        items.sort_by_key(|it| it.id);
        doh_main_hand_tools.sort_by_key(|t| t.item_id);

        // 6. Cosmic Exploration missions + recipe linkage
        let (cosmic_missions, cosmic_recipe_links) =
            load_wks_cosmic_missions(&pack, &recipe_extras, &item_flags).await?;
        for r in &mut recipes {
            if let Some(&(mission_id, ssh_charges, mm_charges)) = cosmic_recipe_links.get(&r.id) {
                r.is_cosmic = true;
                r.cosmic_mission_id = Some(mission_id);
                r.stellar_steady_hand_charges = ssh_charges;
                r.material_miracle_charges = mm_charges;
            }
        }
        let (cosmic_mission_index_by_id, cosmic_mission_index_by_recipe) =
            build_cosmic_indexes(&cosmic_missions);

        Ok(Self {
            game_version,
            rlvls,
            level_adjust,
            recipes,
            items,
            good_175_tool_ids,
            doh_main_hand_tools,
            cosmic_missions,
            cosmic_mission_index_by_id,
            cosmic_mission_index_by_recipe,
        })
    }

    pub fn game_version(&self) -> &str {
        &self.game_version
    }

    pub fn rlvls(&self) -> &[RecipeLevelRecord] {
        &self.rlvls
    }

    pub fn rlvl(&self, rlvl: u16) -> Option<RecipeLevelRecord> {
        self.rlvls.get(usize::from(rlvl)).copied()
    }

    pub fn level_adjust(&self, level: u8) -> Option<u16> {
        self.level_adjust
            .get(usize::from(level))
            .copied()
            .filter(|&v| v > 0)
    }

    pub fn recipes(&self) -> &[RecipeRecord] {
        &self.recipes
    }

    pub fn recipe(&self, recipe_id: u32) -> Option<RecipeRecord> {
        self.recipes
            .binary_search_by_key(&recipe_id, |r| r.id)
            .ok()
            .map(|idx| self.recipes[idx])
    }

    /// Resolve a recipe's `RecipeLevelTable.ClassJobLevel` (used by `TrainedEye` `job_level >= recipe_job_level + 10`).
    pub fn recipe_job_level(&self, recipe_id: u32) -> Option<u8> {
        let r = self.recipe(recipe_id)?;
        self.rlvl(r.recipe_level).map(|rl| rl.job_level)
    }

    pub fn items(&self) -> &[ItemRecord] {
        &self.items
    }

    /// Sorted `Item` row IDs from `GathererCrafterTool` that grant the `1.75×` Good bonus.
    pub fn good_175_tool_ids(&self) -> &[u32] {
        &self.good_175_tool_ids
    }

    /// Returns `true` if `raw_item_id` (plain, HQ `+1_000_000`, or Collectable `+500_000`)
    /// is listed in `GathererCrafterTool` with the `1.75×` Good quality bonus (`col[0]==1 && col[1]==25`).
    pub fn is_good_175_tool(&self, raw_item_id: u32) -> bool {
        let base_id = raw_item_id % 500_000;
        base_id > 0 && self.good_175_tool_ids.binary_search(&base_id).is_ok()
    }

    /// Sorted compact DoH MainHand tool metadata (`Item` rows with `EquipSlotCategory == 1`
    /// and `ItemUICategory` in `{12, 14, 16, 18, 20, 22, 24, 26}`).
    pub fn doh_main_hand_tools(&self) -> &[DohToolRecord] {
        &self.doh_main_hand_tools
    }

    /// Look up compact DoH MainHand tool metadata (`name`, `icon_id`) by raw or base `item_id`.
    pub fn doh_main_hand_tool(&self, raw_item_id: u32) -> Option<&DohToolRecord> {
        let base_id = raw_item_id % 500_000;
        if base_id == 0 {
            return None;
        }
        self.doh_main_hand_tools
            .binary_search_by_key(&base_id, |t| t.item_id)
            .ok()
            .map(|idx| &self.doh_main_hand_tools[idx])
    }

    /// All Cosmic Exploration crafting mission records sorted ascending by `mission_id`.
    pub fn cosmic_missions(&self) -> &[CosmicMissionRecord] {
        &self.cosmic_missions
    }

    /// O(1) lookup of a Cosmic Exploration crafting mission by `WKSMissionUnit.RowId`.
    #[inline]
    pub fn cosmic_mission(&self, mission_id: u16) -> Option<&CosmicMissionRecord> {
        let idx = *self
            .cosmic_mission_index_by_id
            .get(usize::from(mission_id))?;
        (idx != u16::MAX)
            .then(|| self.cosmic_missions.get(usize::from(idx)))
            .flatten()
    }

    /// O(1) lookup of the owning Cosmic Exploration mission for any valid Cosmic `recipe_id`.
    #[inline]
    pub fn cosmic_mission_for_recipe(&self, recipe_id: u32) -> Option<&CosmicMissionRecord> {
        let &idx = self.cosmic_mission_index_by_recipe.get(&recipe_id)?;
        self.cosmic_missions.get(usize::from(idx))
    }

    /// O(1) lookup returning both the owning [`CosmicMissionRecord`] and the matching
    /// [`CosmicMissionRecipeEntry`] for a Cosmic `recipe_id`.
    #[inline]
    pub fn cosmic_recipe_entry(
        &self,
        recipe_id: u32,
    ) -> Option<(&CosmicMissionRecord, &CosmicMissionRecipeEntry)> {
        let mission = self.cosmic_mission_for_recipe(recipe_id)?;
        let entry = mission.recipe_entry(recipe_id)?;
        Some((mission, entry))
    }

    pub fn item(&self, item_id: u32) -> Option<&ItemRecord> {
        self.items
            .binary_search_by_key(&item_id, |it| it.id)
            .ok()
            .map(|idx| &self.items[idx])
    }

    pub fn item_name(&self, item_id: u32) -> Option<&str> {
        self.item(item_id)
            .map(|it| it.name.as_str())
            .filter(|s| !s.is_empty())
    }

    pub fn is_item_collectable(&self, item_id: u32) -> bool {
        self.item(item_id).is_some_and(|it| it.always_collectable)
    }

    pub fn item_icon_id(&self, item_id: u32) -> Option<u32> {
        self.item(item_id)
            .map(|it| it.icon_id)
            .filter(|&icon| icon > 0)
    }

    pub fn recipe_icon_id(&self, recipe_id: u32) -> Option<u32> {
        let recipe = self.recipe(recipe_id)?;
        self.item_icon_id(recipe.item_id)
    }

    /// Resolve a crafted item's icon ID by exact or prefix item name (fallback when `recipe_id` is absent).
    pub fn icon_id_by_item_name(&self, name: &str) -> Option<u32> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        let base = trimmed
            .split(" 等 ")
            .next()
            .map(str::trim)
            .unwrap_or(trimmed);
        self.items
            .iter()
            .find(|it| it.icon_id > 0 && (it.name == trimmed || it.name == base))
            .map(|it| it.icon_id)
    }

    /// Encode this database into the deterministic compact gzipped binary snapshot (`ICXR` v5).
    pub fn to_gzip_bytes(&self) -> Result<Vec<u8>, RecipeDbError> {
        let mut raw = Vec::with_capacity(640 * 1024);
        raw.extend_from_slice(SNAPSHOT_MAGIC);
        write_u32(&mut raw, SNAPSHOT_FORMAT_VERSION);
        write_str(&mut raw, &self.game_version)?;

        write_u32(&mut raw, self.rlvls.len() as u32);
        for r in &self.rlvls {
            write_u16(&mut raw, r.rlvl);
            raw.push(r.job_level);
            raw.push(r.stars);
            write_u32(&mut raw, r.max_progress);
            write_u32(&mut raw, r.max_quality);
            write_u16(&mut raw, r.progress_div as u16);
            write_u16(&mut raw, r.quality_div as u16);
            write_u16(&mut raw, r.progress_mod as u16);
            write_u16(&mut raw, r.quality_mod as u16);
            write_u16(&mut raw, r.max_durability);
            write_u16(&mut raw, r.conditions_flag);
        }

        write_u32(&mut raw, self.level_adjust.len() as u32);
        for &v in &self.level_adjust {
            write_u16(&mut raw, v);
        }

        write_u32(&mut raw, self.recipes.len() as u32);
        for r in &self.recipes {
            write_u32(&mut raw, r.id);
            write_u32(&mut raw, r.item_id);
            raw.push(r.job_id);
            write_u16(&mut raw, r.recipe_level);
            raw.push(r.max_level_scaling);
            write_u16(&mut raw, r.progress_factor);
            write_u16(&mut raw, r.quality_factor);
            write_u16(&mut raw, r.durability_factor);
            write_u32(&mut raw, r.required_quality);
            write_u16(&mut raw, r.req_craftsmanship);
            write_u16(&mut raw, r.req_control);
            let flags = u8::from(r.is_expert) | (u8::from(r.is_cosmic) << 1);
            raw.push(flags);
            raw.push(r.stellar_steady_hand_charges);
            raw.push(r.material_miracle_charges);
            write_u16(&mut raw, r.cosmic_mission_id.unwrap_or(0));
        }

        write_u32(&mut raw, self.items.len() as u32);
        for it in &self.items {
            write_u32(&mut raw, it.id);
            raw.push(u8::from(it.always_collectable));
            write_u32(&mut raw, it.icon_id);
            write_str(&mut raw, &it.name)?;
        }

        write_u32(&mut raw, self.good_175_tool_ids.len() as u32);
        for &id in &self.good_175_tool_ids {
            write_u32(&mut raw, id);
        }

        write_u32(&mut raw, self.doh_main_hand_tools.len() as u32);
        for tool in &self.doh_main_hand_tools {
            write_u32(&mut raw, tool.item_id);
            write_u32(&mut raw, tool.icon_id);
            write_str(&mut raw, &tool.name)?;
        }

        write_u32(&mut raw, self.cosmic_missions.len() as u32);
        for m in &self.cosmic_missions {
            write_u16(&mut raw, m.mission_id);
            write_str(&mut raw, &m.name_cn)?;
            raw.push(m.primary_job);
            raw.push(m.secondary_job);
            raw.push(m.rank);
            write_u16(&mut raw, m.time_limit_secs);
            let flags = u8::from(m.is_emergency)
                | (u8::from(m.is_mastery_3stage) << 1)
                | (u8::from(m.is_level_synced) << 2);
            raw.push(flags);
            raw.push(m.todo_mode);
            write_u32(&mut raw, m.bronze_score);
            write_u32(&mut raw, m.silver_score);
            write_u32(&mut raw, m.gold_score);
            write_u16(&mut raw, m.supply_count);
            write_u32(&mut raw, m.duty_action_id);
            raw.push(m.duty_action_charges);

            let deliv_len = u8::try_from(m.deliverables.len()).map_err(|_| {
                RecipeDbError::InvalidSnapshot("too many cosmic deliverables (>255)".to_string())
            })?;
            raw.push(deliv_len);
            for d in &m.deliverables {
                write_u32(&mut raw, d.item_id);
                raw.push(d.required_qty);
            }

            let stage_len = u8::try_from(m.stages.len()).map_err(|_| {
                RecipeDbError::InvalidSnapshot("too many cosmic stages (>255)".to_string())
            })?;
            raw.push(stage_len);
            for s in &m.stages {
                write_u32(&mut raw, s.target_score);
                write_u16(&mut raw, s.score_multiplier_pct);
                write_u16(&mut raw, s.recover_time_secs);
                raw.push(s.recover_charges);
            }

            let rec_len = u8::try_from(m.recipes.len()).map_err(|_| {
                RecipeDbError::InvalidSnapshot("too many cosmic recipes (>255)".to_string())
            })?;
            raw.push(rec_len);
            for r in &m.recipes {
                write_u32(&mut raw, r.recipe_id);
                raw.push(r.role.as_u8());
                write_u32(&mut raw, r.item_id);
                raw.push(r.amount_result);
                let rflags = u8::from(r.can_be_hq)
                    | (u8::from(r.is_collectable) << 1)
                    | (u8::from(r.refin_thresholds.is_some()) << 2);
                raw.push(rflags);
                raw.push(r.material_quality_factor);
                write_u32(&mut raw, r.required_quality);
                raw.push(r.eval_category);
                if let Some([low, mid, high]) = r.refin_thresholds {
                    write_u16(&mut raw, low);
                    write_u16(&mut raw, mid);
                    write_u16(&mut raw, high);
                }
            }
        }

        let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
        encoder.write_all(&raw)?;
        Ok(encoder.finish()?)
    }

    /// Decode a compact gzipped binary snapshot (`ICXR` v1 / v2 / v3 / v4 / v5).
    pub fn from_gzip_bytes(bytes: &[u8]) -> Result<Self, RecipeDbError> {
        let mut decoder = GzDecoder::new(bytes);
        let mut raw = Vec::new();
        decoder.read_to_end(&mut raw)?;

        let mut cur = CursorReader::new(&raw);
        let magic = cur.read_bytes(4)?;
        if magic != SNAPSHOT_MAGIC {
            return Err(RecipeDbError::InvalidSnapshot(format!(
                "bad magic: {magic:?}"
            )));
        }
        let version = cur.read_u32()?;
        if !(1..=SNAPSHOT_FORMAT_VERSION).contains(&version) {
            return Err(RecipeDbError::InvalidSnapshot(format!(
                "unsupported snapshot version {version}"
            )));
        }
        let game_version = cur.read_str()?;

        let rlvl_len = cur.read_u32()? as usize;
        let mut rlvls = Vec::with_capacity(rlvl_len);
        for _ in 0..rlvl_len {
            let rlvl = cur.read_u16()?;
            let job_level = cur.read_u8()?;
            let stars = cur.read_u8()?;
            let max_progress = cur.read_u32()?;
            let max_quality = cur.read_u32()?;
            let progress_div = u32::from(cur.read_u16()?);
            let quality_div = u32::from(cur.read_u16()?);
            let progress_mod = u32::from(cur.read_u16()?);
            let quality_mod = u32::from(cur.read_u16()?);
            let max_durability = cur.read_u16()?;
            let conditions_flag = cur.read_u16()?;
            rlvls.push(RecipeLevelRecord {
                rlvl,
                job_level,
                stars,
                max_progress,
                max_quality,
                progress_div,
                quality_div,
                progress_mod,
                quality_mod,
                max_durability,
                conditions_flag,
            });
        }

        let adj_len = cur.read_u32()? as usize;
        let mut level_adjust = Vec::with_capacity(adj_len);
        for _ in 0..adj_len {
            level_adjust.push(cur.read_u16()?);
        }

        let recipe_len = cur.read_u32()? as usize;
        let mut recipes = Vec::with_capacity(recipe_len);
        for _ in 0..recipe_len {
            let id = cur.read_u32()?;
            let item_id = cur.read_u32()?;
            let job_id = cur.read_u8()?;
            let recipe_level = cur.read_u16()?;
            let max_level_scaling = cur.read_u8()?;
            let progress_factor = cur.read_u16()?;
            let quality_factor = cur.read_u16()?;
            let durability_factor = cur.read_u16()?;
            let required_quality = cur.read_u32()?;
            let req_craftsmanship = cur.read_u16()?;
            let req_control = cur.read_u16()?;
            let flags = cur.read_u8()?;
            let stellar_steady_hand_charges = cur.read_u8()?;
            let material_miracle_charges = if version >= 3 { cur.read_u8()? } else { 0 };
            let cosmic_mission_id = if version >= 5 {
                let mid = cur.read_u16()?;
                (mid != 0).then_some(mid)
            } else {
                None
            };
            recipes.push(RecipeRecord {
                id,
                item_id,
                job_id,
                recipe_level,
                max_level_scaling,
                progress_factor,
                quality_factor,
                durability_factor,
                required_quality,
                req_craftsmanship,
                req_control,
                is_expert: (flags & 1) != 0,
                is_cosmic: (flags & 2) != 0,
                stellar_steady_hand_charges,
                material_miracle_charges,
                cosmic_mission_id,
            });
        }

        let item_len = cur.read_u32()? as usize;
        let mut items = Vec::with_capacity(item_len);
        for _ in 0..item_len {
            let id = cur.read_u32()?;
            let always_collectable = cur.read_u8()? != 0;
            let icon_id = if version >= 2 { cur.read_u32()? } else { 0 };
            let name = cur.read_str()?;
            items.push(ItemRecord {
                id,
                name,
                always_collectable,
                icon_id,
            });
        }

        let (good_175_tool_ids, doh_main_hand_tools) = if version >= 4 {
            let gct_len = cur.read_u32()? as usize;
            let mut gct = Vec::with_capacity(gct_len);
            for _ in 0..gct_len {
                gct.push(cur.read_u32()?);
            }
            let tool_len = cur.read_u32()? as usize;
            let mut tools = Vec::with_capacity(tool_len);
            for _ in 0..tool_len {
                let item_id = cur.read_u32()?;
                let icon_id = cur.read_u32()?;
                let name = cur.read_str()?;
                tools.push(DohToolRecord {
                    item_id,
                    name,
                    icon_id,
                });
            }
            (gct, tools)
        } else {
            (Vec::new(), Vec::new())
        };

        let cosmic_missions = if version >= 5 {
            let mission_len = cur.read_u32()? as usize;
            let mut missions = Vec::with_capacity(mission_len);
            for _ in 0..mission_len {
                let mission_id = cur.read_u16()?;
                let name_cn = cur.read_str()?;
                let primary_job = cur.read_u8()?;
                let secondary_job = cur.read_u8()?;
                let rank = cur.read_u8()?;
                let time_limit_secs = cur.read_u16()?;
                let flags = cur.read_u8()?;
                let todo_mode = cur.read_u8()?;
                let bronze_score = cur.read_u32()?;
                let silver_score = cur.read_u32()?;
                let gold_score = cur.read_u32()?;
                let supply_count = cur.read_u16()?;
                let duty_action_id = cur.read_u32()?;
                let duty_action_charges = cur.read_u8()?;

                let deliv_len = usize::from(cur.read_u8()?);
                let mut deliverables = Vec::with_capacity(deliv_len);
                for _ in 0..deliv_len {
                    let item_id = cur.read_u32()?;
                    let required_qty = cur.read_u8()?;
                    deliverables.push(CosmicDeliverable {
                        item_id,
                        required_qty,
                    });
                }

                let stage_len = usize::from(cur.read_u8()?);
                let mut stages = Vec::with_capacity(stage_len);
                for _ in 0..stage_len {
                    let target_score = cur.read_u32()?;
                    let score_multiplier_pct = cur.read_u16()?;
                    let recover_time_secs = cur.read_u16()?;
                    let recover_charges = cur.read_u8()?;
                    stages.push(CosmicMissionStage {
                        target_score,
                        score_multiplier_pct,
                        recover_time_secs,
                        recover_charges,
                    });
                }

                let rec_len = usize::from(cur.read_u8()?);
                let mut mission_recipes = Vec::with_capacity(rec_len);
                for _ in 0..rec_len {
                    let recipe_id = cur.read_u32()?;
                    let role_raw = cur.read_u8()?;
                    let role = CosmicRecipeRole::from_u8(role_raw).ok_or_else(|| {
                        RecipeDbError::InvalidSnapshot(format!(
                            "invalid cosmic recipe role: {role_raw}"
                        ))
                    })?;
                    let item_id = cur.read_u32()?;
                    let amount_result = cur.read_u8()?;
                    let rflags = cur.read_u8()?;
                    let material_quality_factor = cur.read_u8()?;
                    let required_quality = cur.read_u32()?;
                    let eval_category = cur.read_u8()?;
                    let refin_thresholds = if (rflags & 4) != 0 {
                        Some([cur.read_u16()?, cur.read_u16()?, cur.read_u16()?])
                    } else {
                        None
                    };
                    mission_recipes.push(CosmicMissionRecipeEntry {
                        recipe_id,
                        role,
                        item_id,
                        amount_result,
                        can_be_hq: (rflags & 1) != 0,
                        is_collectable: (rflags & 2) != 0,
                        material_quality_factor,
                        required_quality,
                        eval_category,
                        refin_thresholds,
                    });
                }

                missions.push(CosmicMissionRecord {
                    mission_id,
                    name_cn,
                    primary_job,
                    secondary_job,
                    rank,
                    time_limit_secs,
                    is_emergency: (flags & 1) != 0,
                    is_mastery_3stage: (flags & 2) != 0,
                    is_level_synced: (flags & 4) != 0,
                    todo_mode,
                    bronze_score,
                    silver_score,
                    gold_score,
                    supply_count,
                    duty_action_id,
                    duty_action_charges,
                    deliverables,
                    stages,
                    recipes: mission_recipes,
                });
            }
            missions
        } else {
            Vec::new()
        };

        if cur.remaining() != 0 {
            return Err(RecipeDbError::InvalidSnapshot(format!(
                "{} trailing bytes after snapshot payload",
                cur.remaining()
            )));
        }

        let (cosmic_mission_index_by_id, cosmic_mission_index_by_recipe) =
            build_cosmic_indexes(&cosmic_missions);

        Ok(Self {
            game_version,
            rlvls,
            level_adjust,
            recipes,
            items,
            good_175_tool_ids,
            doh_main_hand_tools,
            cosmic_missions,
            cosmic_mission_index_by_id,
            cosmic_mission_index_by_recipe,
        })
    }

    pub fn write_gzip_file(&self, path: &Path) -> Result<usize, RecipeDbError> {
        let bytes = self.to_gzip_bytes()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &bytes)?;
        Ok(bytes.len())
    }

    pub fn read_gzip_file(path: &Path) -> Result<Self, RecipeDbError> {
        let bytes = fs::read(path)?;
        Self::from_gzip_bytes(&bytes)
    }
}

struct RawRecipeExtra {
    item_id: u32,
    amount_result: u8,
    ingredients: [u32; 8],
    material_quality_factor: u8,
    required_quality: u32,
    collectable_meta_key: u8,
    collectable_meta: u16,
}

#[derive(Debug, Clone, Copy, Default)]
struct RawWksToDo {
    action_id: u32,
    charges: u8,
    mode: u8,
    target_score: u32,
    deliverables: [(u16, u8); 3],
    eval_item_group_id: u16,
    score_multiplier_pct: u16,
    recover_id: u16,
}

fn build_cosmic_indexes(missions: &[CosmicMissionRecord]) -> (Vec<u16>, HashMap<u32, u16>) {
    let max_id = missions.iter().map(|m| m.mission_id).max().unwrap_or(0);
    let mut by_id = if missions.is_empty() {
        Vec::new()
    } else {
        vec![u16::MAX; usize::from(max_id) + 1]
    };
    let mut by_recipe = HashMap::with_capacity(missions.len() * 2);
    for (idx, m) in missions.iter().enumerate() {
        if let Ok(slot) = u16::try_from(idx) {
            if let Some(cell) = by_id.get_mut(usize::from(m.mission_id)) {
                *cell = slot;
            }
            for r in &m.recipes {
                by_recipe.insert(r.recipe_id, slot);
            }
        }
    }
    (by_id, by_recipe)
}

async fn load_wks_cosmic_missions(
    pack: &SqPack<Local>,
    recipe_extras: &HashMap<u32, RawRecipeExtra>,
    item_flags: &HashMap<u32, (bool, bool)>,
) -> Result<(Vec<CosmicMissionRecord>, HashMap<u32, (u16, u8, u8)>), RecipeDbError> {
    let mut missions: Vec<CosmicMissionRecord> = Vec::new();
    let mut recipe_links: HashMap<u32, (u16, u8, u8)> = HashMap::new();

    // 1. WKSMissionRecipe: cols 0..5 hold up to 5 linked Recipe IDs per mission recipe row
    let Ok(wr_sheet) = pack.open_sheet("WKSMissionRecipe").await else {
        return Ok((missions, recipe_links));
    };
    let mut wks_recipes: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut pages = wr_sheet
        .pages(Language::None)
        .map_err(|e| RecipeDbError::Excel {
            sheet: "WKSMissionRecipe",
            message: e.to_string(),
        })?;
    while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
        sheet: "WKSMissionRecipe",
        message: e.to_string(),
    })? {
        for row in page.rows() {
            let mut rids = Vec::new();
            for ci in 0..5 {
                let rid = field_u32(&row, ci, "WKSMissionRecipe")?;
                if rid > 0 {
                    rids.push(rid);
                }
            }
            if !rids.is_empty() {
                wks_recipes.insert(row.id(), rids);
            }
        }
    }

    // 2. WKSItemInfo: col[0] = Item.RowId, col[2] = WKSItemSubCategory (3=intermediate, 4=final, 5=bait)
    let mut wks_item_infos: HashMap<u16, (u32, u8)> = HashMap::new();
    if let Ok(wi_sheet) = pack.open_sheet("WKSItemInfo").await {
        expect_columns(
            "WKSItemInfo",
            wi_sheet.header(),
            &[(0, ColumnType::UInt32), (2, ColumnType::UInt8)],
        )?;
        let mut pages = wi_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "WKSItemInfo",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "WKSItemInfo",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                if let Ok(id) = u16::try_from(row.id()) {
                    let item_id = field_u32(&row, 0, "WKSItemInfo")?;
                    let sub_cat = field_u32(&row, 2, "WKSItemInfo")? as u8;
                    wks_item_infos.insert(id, (item_id, sub_cat));
                }
            }
        }
    }

    // 3. WKSMissionSupplyItem: 3 interleaved pairs (WKSItemInfo ID, qty) in cols 0..6
    let mut wks_supplies: HashMap<u16, [(u16, u16); 3]> = HashMap::new();
    if let Ok(ws_sheet) = pack.open_sheet("WKSMissionSupplyItem").await {
        expect_columns(
            "WKSMissionSupplyItem",
            ws_sheet.header(),
            &[
                (0, ColumnType::UInt16),
                (1, ColumnType::UInt16),
                (2, ColumnType::UInt16),
                (3, ColumnType::UInt16),
                (4, ColumnType::UInt16),
                (5, ColumnType::UInt16),
            ],
        )?;
        let mut pages = ws_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "WKSMissionSupplyItem",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "WKSMissionSupplyItem",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                if let Ok(id) = u16::try_from(row.id()) {
                    let pairs = [
                        (
                            field_u32(&row, 0, "WKSMissionSupplyItem")? as u16,
                            field_u32(&row, 1, "WKSMissionSupplyItem")? as u16,
                        ),
                        (
                            field_u32(&row, 2, "WKSMissionSupplyItem")? as u16,
                            field_u32(&row, 3, "WKSMissionSupplyItem")? as u16,
                        ),
                        (
                            field_u32(&row, 4, "WKSMissionSupplyItem")? as u16,
                            field_u32(&row, 5, "WKSMissionSupplyItem")? as u16,
                        ),
                    ];
                    wks_supplies.insert(id, pairs);
                }
            }
        }
    }

    // 4. WKSMissionToDoRecover: col[0] = recover_time_secs, col[1] = recover_charges
    let mut wks_recovers: HashMap<u16, (u16, u8)> = HashMap::new();
    if let Ok(rec_sheet) = pack.open_sheet("WKSMissionToDoRecover").await {
        expect_columns(
            "WKSMissionToDoRecover",
            rec_sheet.header(),
            &[(0, ColumnType::UInt16), (1, ColumnType::UInt8)],
        )?;
        let mut pages = rec_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "WKSMissionToDoRecover",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "WKSMissionToDoRecover",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                if let Ok(id) = u16::try_from(row.id()) {
                    let secs = field_u32(&row, 0, "WKSMissionToDoRecover")? as u16;
                    let charges = field_u32(&row, 1, "WKSMissionToDoRecover")? as u8;
                    wks_recovers.insert(id, (secs, charges));
                }
            }
        }
    }

    // 5. WKSMissionToDoEvalutionRefin: cols 0..3 = [low, mid, high] percent thresholds
    let mut wks_refins: HashMap<u16, [u16; 3]> = HashMap::new();
    if let Ok(refin_sheet) = pack.open_sheet("WKSMissionToDoEvalutionRefin").await {
        expect_columns(
            "WKSMissionToDoEvalutionRefin",
            refin_sheet.header(),
            &[
                (0, ColumnType::UInt16),
                (1, ColumnType::UInt16),
                (2, ColumnType::UInt16),
            ],
        )?;
        let mut pages = refin_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "WKSMissionToDoEvalutionRefin",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "WKSMissionToDoEvalutionRefin",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                if let Ok(id) = u16::try_from(row.id()) {
                    wks_refins.insert(
                        id,
                        [
                            field_u32(&row, 0, "WKSMissionToDoEvalutionRefin")? as u16,
                            field_u32(&row, 1, "WKSMissionToDoEvalutionRefin")? as u16,
                            field_u32(&row, 2, "WKSMissionToDoEvalutionRefin")? as u16,
                        ],
                    );
                }
            }
        }
    }

    // 6. WKSMissionToDoEvalutionItem (Variant 2 subrows): parent row.id() -> Vec<WKSItemInfo.RowId>
    let mut wks_eval_items: HashMap<u16, Vec<u16>> = HashMap::new();
    if let Ok(ev_sheet) = pack.open_sheet("WKSMissionToDoEvalutionItem").await {
        expect_columns(
            "WKSMissionToDoEvalutionItem",
            ev_sheet.header(),
            &[(0, ColumnType::UInt16)],
        )?;
        let mut pages = ev_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "WKSMissionToDoEvalutionItem",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "WKSMissionToDoEvalutionItem",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                if let Ok(group_id) = u16::try_from(row.id()) {
                    let wi_id = field_u32(&row, 0, "WKSMissionToDoEvalutionItem")? as u16;
                    if wi_id > 0 {
                        wks_eval_items.entry(group_id).or_default().push(wi_id);
                    }
                }
            }
        }
    }

    // 7. WKSMissionToDo: all objective, duty-action, deliverable, eval, multiplier & recovery fields
    let mut wks_todos: HashMap<u16, RawWksToDo> = HashMap::new();
    if let Ok(wt_sheet) = pack.open_sheet("WKSMissionToDo").await {
        expect_columns(
            "WKSMissionToDo",
            wt_sheet.header(),
            &[
                (0, ColumnType::UInt32),
                (1, ColumnType::UInt8),
                (2, ColumnType::UInt8),
                (3, ColumnType::UInt32),
                (4, ColumnType::UInt16),
                (5, ColumnType::UInt16),
                (6, ColumnType::UInt16),
                (7, ColumnType::UInt16),
                (8, ColumnType::UInt16),
                (9, ColumnType::UInt16),
                (15, ColumnType::UInt16),
                (19, ColumnType::UInt16),
                (20, ColumnType::UInt16),
            ],
        )?;
        let mut pages = wt_sheet
            .pages(Language::None)
            .map_err(|e| RecipeDbError::Excel {
                sheet: "WKSMissionToDo",
                message: e.to_string(),
            })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "WKSMissionToDo",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                if let Ok(id) = u16::try_from(row.id()) {
                    let raw = RawWksToDo {
                        action_id: field_u32(&row, 0, "WKSMissionToDo")?,
                        charges: field_u32(&row, 1, "WKSMissionToDo")? as u8,
                        mode: field_u32(&row, 2, "WKSMissionToDo")? as u8,
                        target_score: field_u32(&row, 3, "WKSMissionToDo")?,
                        deliverables: [
                            (
                                field_u32(&row, 4, "WKSMissionToDo")? as u16,
                                field_u32(&row, 5, "WKSMissionToDo")? as u8,
                            ),
                            (
                                field_u32(&row, 6, "WKSMissionToDo")? as u16,
                                field_u32(&row, 7, "WKSMissionToDo")? as u8,
                            ),
                            (
                                field_u32(&row, 8, "WKSMissionToDo")? as u16,
                                field_u32(&row, 9, "WKSMissionToDo")? as u8,
                            ),
                        ],
                        eval_item_group_id: field_u32(&row, 15, "WKSMissionToDo")? as u16,
                        score_multiplier_pct: field_u32(&row, 19, "WKSMissionToDo")? as u16,
                        recover_id: field_u32(&row, 20, "WKSMissionToDo")? as u16,
                    };
                    wks_todos.insert(id, raw);
                }
            }
        }
    }

    // 8. WKSMissionUnit: join all crafting units (1,224 single-job DoH + 16 dual-class DoL+DoH)
    if let Ok(wu_sheet) = pack.open_sheet("WKSMissionUnit").await {
        expect_columns(
            "WKSMissionUnit",
            wu_sheet.header(),
            &[
                (2, ColumnType::UInt16),
                (3, ColumnType::UInt16),
                (8, ColumnType::UInt8),
                (9, ColumnType::UInt16),
                (11, ColumnType::UInt32),
                (12, ColumnType::UInt32),
                (13, ColumnType::UInt16),
                (14, ColumnType::UInt16),
                (15, ColumnType::UInt16),
                (19, ColumnType::UInt16),
                (20, ColumnType::UInt8),
                (21, ColumnType::UInt16),
            ],
        )?;
        let lang = choose_preferred_language(wu_sheet.header());
        let mut pages = wu_sheet.pages(lang).map_err(|e| RecipeDbError::Excel {
            sheet: "WKSMissionUnit",
            message: e.to_string(),
        })?;
        while let Some(page) = pages.next().await.map_err(|e| RecipeDbError::Excel {
            sheet: "WKSMissionUnit",
            message: e.to_string(),
        })? {
            for row in page.rows() {
                let primary_job = field_u32(&row, 2, "WKSMissionUnit")? as u8;
                let secondary_job = field_u32(&row, 3, "WKSMissionUnit")? as u8;
                let mr_id = field_u32(&row, 21, "WKSMissionUnit")?;
                let is_crafting =
                    (9..=16).contains(&primary_job) || (9..=16).contains(&secondary_job);
                if !is_crafting || mr_id == 0 {
                    continue;
                }
                let Ok(mission_id) = u16::try_from(row.id()) else {
                    continue;
                };

                let name_cn = field_string(&row, 0, "WKSMissionUnit")?;
                let is_emergency = field_bool(&row, 5, "WKSMissionUnit")?;
                let is_mastery_3stage = field_bool(&row, 6, "WKSMissionUnit")?;
                let rank = field_u32(&row, 8, "WKSMissionUnit")? as u8;
                let time_limit_secs = field_u32(&row, 9, "WKSMissionUnit")? as u16;
                let silver_score = field_u32(&row, 11, "WKSMissionUnit")?;
                let gold_score = field_u32(&row, 12, "WKSMissionUnit")?;
                let todo_ids = [
                    field_u32(&row, 13, "WKSMissionUnit")? as u16,
                    field_u32(&row, 14, "WKSMissionUnit")? as u16,
                    field_u32(&row, 15, "WKSMissionUnit")? as u16,
                ];
                let supply_id = field_u32(&row, 19, "WKSMissionUnit")? as u16;
                let is_level_synced = field_u32(&row, 20, "WKSMissionUnit")? != 0;

                let todo_slots: Vec<RawWksToDo> = todo_ids
                    .iter()
                    .filter(|&&tid| tid > 0)
                    .filter_map(|tid| wks_todos.get(tid).copied())
                    .collect();
                let todo0 = todo_slots.first().copied();

                let todo_mode = if is_emergency || todo_slots.iter().any(|t| t.mode == 5) {
                    5
                } else {
                    todo0.map_or(0, |t| t.mode)
                };
                let bronze_score =
                    todo0.map_or(0, |t| if t.mode == 4 { t.target_score } else { 0 });

                let mut ssh_charges = 0u8;
                let mut mm_charges = 0u8;
                for t in &todo_slots {
                    match t.action_id {
                        STELLAR_STEADY_HAND_ACTION_ID => {
                            ssh_charges = ssh_charges.max(t.charges);
                        }
                        MATERIAL_MIRACLE_ACTION_ID => {
                            mm_charges = mm_charges.max(t.charges);
                        }
                        _ => {}
                    }
                }
                let (duty_action_id, duty_action_charges) = if ssh_charges > 0 {
                    (STELLAR_STEADY_HAND_ACTION_ID, ssh_charges)
                } else if mm_charges > 0 {
                    (MATERIAL_MIRACLE_ACTION_ID, mm_charges)
                } else {
                    (0, 0)
                };

                let mut deliverables = Vec::new();
                if todo_mode == 3
                    && let Some(t0) = todo0
                {
                    for &(wi_id, qty) in &t0.deliverables {
                        if wi_id > 0
                            && qty > 0
                            && let Some(&(item_id, _)) = wks_item_infos.get(&wi_id)
                        {
                            deliverables.push(CosmicDeliverable {
                                item_id,
                                required_qty: qty,
                            });
                        }
                    }
                }

                let mut stages = Vec::new();
                if is_mastery_3stage {
                    for t in &todo_slots {
                        let (recover_time_secs, recover_charges) =
                            wks_recovers.get(&t.recover_id).copied().unwrap_or((0, 0));
                        stages.push(CosmicMissionStage {
                            target_score: t.target_score,
                            score_multiplier_pct: t.score_multiplier_pct,
                            recover_time_secs,
                            recover_charges,
                        });
                    }
                }

                let mut eval_category_by_item: HashMap<u32, u8> = HashMap::new();
                for t in &todo_slots {
                    if t.eval_item_group_id > 0
                        && let Some(wi_ids) = wks_eval_items.get(&t.eval_item_group_id)
                    {
                        for &wi_id in wi_ids {
                            if let Some(&(item_id, sub_cat)) = wks_item_infos.get(&wi_id) {
                                eval_category_by_item.insert(item_id, sub_cat);
                            }
                        }
                    }
                }

                let valid_rids: Vec<u32> = wks_recipes
                    .get(&mr_id)
                    .map(|rids| {
                        rids.iter()
                            .copied()
                            .filter(|rid| recipe_extras.contains_key(rid))
                            .collect()
                    })
                    .unwrap_or_default();

                let mut used_as_ingredient: HashSet<u32> = HashSet::new();
                for &rid in &valid_rids {
                    if let Some(extra) = recipe_extras.get(&rid) {
                        for &ing_id in &extra.ingredients {
                            if ing_id > 0 {
                                used_as_ingredient.insert(ing_id);
                            }
                        }
                    }
                }

                // Resolve crafting supply box count: prefer supply entry directly consumed as a
                // recipe ingredient, else non-bait WKSItemInfo (sub_category != 5), else first non-zero.
                let supply_count = wks_supplies
                    .get(&supply_id)
                    .map(|pairs| {
                        let by_ing = pairs.iter().find_map(|&(wi_id, qty)| {
                            if wi_id == 0 || qty == 0 {
                                return None;
                            }
                            let (item_id, _) = wks_item_infos.get(&wi_id).copied()?;
                            used_as_ingredient.contains(&item_id).then_some(qty)
                        });
                        if let Some(q) = by_ing {
                            return q;
                        }
                        let non_bait = pairs.iter().find_map(|&(wi_id, qty)| {
                            if wi_id == 0 || qty == 0 {
                                return None;
                            }
                            let (_, sub_cat) = wks_item_infos.get(&wi_id).copied()?;
                            (sub_cat != 5).then_some(qty)
                        });
                        if let Some(q) = non_bait {
                            return q;
                        }
                        pairs
                            .iter()
                            .find_map(|&(wi_id, qty)| (wi_id > 0 && qty > 0).then_some(qty))
                            .unwrap_or(0)
                    })
                    .unwrap_or(0);

                let mut mission_recipes = Vec::with_capacity(valid_rids.len());
                for &rid in &valid_rids {
                    let extra = &recipe_extras[&rid];
                    let (can_be_hq, is_collectable) = item_flags
                        .get(&extra.item_id)
                        .copied()
                        .unwrap_or((false, false));
                    let eval_category = eval_category_by_item
                        .get(&extra.item_id)
                        .copied()
                        .unwrap_or(0);
                    let role = if used_as_ingredient.contains(&extra.item_id) || eval_category == 3
                    {
                        CosmicRecipeRole::Intermediate
                    } else if todo_mode == 3 {
                        CosmicRecipeRole::Final
                    } else {
                        CosmicRecipeRole::Repeatable
                    };
                    let refin_thresholds = if is_collectable && extra.collectable_meta_key == 7 {
                        wks_refins.get(&extra.collectable_meta).copied()
                    } else {
                        None
                    };
                    mission_recipes.push(CosmicMissionRecipeEntry {
                        recipe_id: rid,
                        role,
                        item_id: extra.item_id,
                        amount_result: extra.amount_result,
                        can_be_hq,
                        is_collectable,
                        material_quality_factor: extra.material_quality_factor,
                        required_quality: extra.required_quality,
                        eval_category,
                        refin_thresholds,
                    });
                    recipe_links.insert(rid, (mission_id, ssh_charges, mm_charges));
                }

                missions.push(CosmicMissionRecord {
                    mission_id,
                    name_cn,
                    primary_job,
                    secondary_job,
                    rank,
                    time_limit_secs,
                    is_emergency,
                    is_mastery_3stage,
                    is_level_synced,
                    todo_mode,
                    bronze_score,
                    silver_score,
                    gold_score,
                    supply_count,
                    duty_action_id,
                    duty_action_charges,
                    deliverables,
                    stages,
                    recipes: mission_recipes,
                });
            }
        }
    }

    missions.sort_by_key(|m| m.mission_id);
    Ok((missions, recipe_links))
}

fn resolve_sqpack_dir(dir: &Path) -> PathBuf {
    let nested_game_sqpack = dir.join("game").join("sqpack");
    if nested_game_sqpack.is_dir() {
        return nested_game_sqpack;
    }
    let nested_sqpack = dir.join("sqpack");
    if nested_sqpack.is_dir() {
        return nested_sqpack;
    }
    dir.to_path_buf()
}

fn read_game_version(sqpack_dir: &Path) -> String {
    if let Some(game_dir) = sqpack_dir.parent() {
        let ver_path = game_dir.join("ffxivgame.ver");
        if let Ok(text) = fs::read_to_string(ver_path) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    "unknown".to_string()
}

fn choose_preferred_language(header: &Exh) -> Language {
    for preferred in [
        Language::ChineseSimplified,
        Language::English,
        Language::Japanese,
        Language::None,
    ] {
        if header.languages().contains(&preferred) {
            return preferred;
        }
    }
    header
        .languages()
        .first()
        .copied()
        .unwrap_or(Language::None)
}

fn expect_columns(
    sheet: &'static str,
    header: &Exh,
    checks: &[(usize, ColumnType)],
) -> Result<(), RecipeDbError> {
    for &(col, expected) in checks {
        let actual = header.columns().get(col).map(|c| c.data_type);
        if actual != Some(expected) {
            return Err(RecipeDbError::SchemaMismatch {
                sheet,
                column: col,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

fn field_u32(
    row: &icexiv_data::excel::Row<'_, '_>,
    col: usize,
    sheet: &'static str,
) -> Result<u32, RecipeDbError> {
    let val = row.field(col).map_err(|e| RecipeDbError::Excel {
        sheet,
        message: e.to_string(),
    })?;
    Ok(match val {
        Value::UInt8(x) => u32::from(x),
        Value::UInt16(x) => u32::from(x),
        Value::UInt32(x) => x,
        Value::Int8(x) => x.max(0) as u32,
        Value::Int16(x) => x.max(0) as u32,
        Value::Int32(x) => x.max(0) as u32,
        Value::Bool(b) => u32::from(b),
        _ => 0,
    })
}

fn field_bool(
    row: &icexiv_data::excel::Row<'_, '_>,
    col: usize,
    sheet: &'static str,
) -> Result<bool, RecipeDbError> {
    let val = row.field(col).map_err(|e| RecipeDbError::Excel {
        sheet,
        message: e.to_string(),
    })?;
    Ok(matches!(val, Value::Bool(true)))
}

fn field_string(
    row: &icexiv_data::excel::Row<'_, '_>,
    col: usize,
    sheet: &'static str,
) -> Result<String, RecipeDbError> {
    let val = row.field(col).map_err(|e| RecipeDbError::Excel {
        sheet,
        message: e.to_string(),
    })?;
    Ok(match val {
        Value::String(bytes) => String::from_utf8_lossy(bytes).into_owned(),
        _ => String::new(),
    })
}

fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_str(out: &mut Vec<u8>, s: &str) -> Result<(), RecipeDbError> {
    let bytes = s.as_bytes();
    let len = u16::try_from(bytes.len())
        .map_err(|_| RecipeDbError::InvalidSnapshot("string too long (>65535B)".to_string()))?;
    write_u16(out, len);
    out.extend_from_slice(bytes);
    Ok(())
}

struct CursorReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CursorReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], RecipeDbError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| RecipeDbError::InvalidSnapshot("cursor overflow".to_string()))?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| RecipeDbError::InvalidSnapshot("unexpected EOF".to_string()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, RecipeDbError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, RecipeDbError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, RecipeDbError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_str(&mut self) -> Result<String, RecipeDbError> {
        let len = usize::from(self.read_u16()?);
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(ToString::to_string)
            .map_err(|e| RecipeDbError::InvalidSnapshot(format!("invalid UTF-8 string: {e}")))
    }
}
