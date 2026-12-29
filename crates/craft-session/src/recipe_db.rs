//! FFXIV crafting recipe database backed directly by `icexiv-data` SqPack Excel decoding,
//! with a compact reproducible gzipped binary snapshot for offline/CI/`--sim` environments.
//!
//! Decoded official FFXIV Excel sheets:
//! - `RecipeLevelTable`
//! - `GathererCrafterLvAdjustTable`
//! - `Recipe`
//! - `Item` (CN/EN name + `AlwaysCollectable`/`IsCollectable`)
//! - `WKSMissionUnit`, `WKSMissionRecipe`, `WKSMissionToDo` (Cosmic Exploration + Stellar Steady Hand / Material Miracle charges)

use std::collections::{BTreeMap, BTreeSet};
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
const SNAPSHOT_FORMAT_VERSION: u32 = 4;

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
    /// Note: embedded v2 offline snapshot decodes this as `0` until regenerated from live SqPack (v3).
    pub material_miracle_charges: u8,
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

        // 3. Cosmic Exploration (WKSMissionRecipe + WKSMissionToDo + WKSMissionUnit)
        let cosmic_by_recipe = load_wks_cosmic_links(&pack).await?;

        // 4. Recipe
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
                (26, ColumnType::UInt16),
                (27, ColumnType::UInt16),
                (28, ColumnType::UInt16),
                (29, ColumnType::UInt32),
                (30, ColumnType::UInt16),
                (31, ColumnType::UInt16),
            ],
        )?;
        let mut recipes = Vec::new();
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
                let progress_factor = field_u32(&row, 26, "Recipe")? as u16;
                let quality_factor = field_u32(&row, 27, "Recipe")? as u16;
                let durability_factor = field_u32(&row, 28, "Recipe")? as u16;
                let required_quality = field_u32(&row, 29, "Recipe")?;
                let req_craftsmanship = field_u32(&row, 30, "Recipe")? as u16;
                let req_control = field_u32(&row, 31, "Recipe")? as u16;
                let is_expert = field_bool(&row, 43, "Recipe")?;
                let cosmic_charges = cosmic_by_recipe.get(&rid).copied();
                let (ssh_charges, mm_charges) = cosmic_charges.unwrap_or((0, 0));

                needed_items.insert(item_id);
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
                    is_cosmic: cosmic_charges.is_some(),
                    stellar_steady_hand_charges: ssh_charges,
                    material_miracle_charges: mm_charges,
                });
            }
        }
        recipes.sort_by_key(|r| r.id);

        // 5. GathererCrafterTool (structured 1.75× Good-condition DoH tool IDs: col[0] == 1 && col[1] == 25)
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

        // 6. Item (items referenced by valid recipes + compact DoH MainHand tool metadata)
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
                    let always_collectable = field_bool(&row, 37, "Item")?;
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

        Ok(Self {
            game_version,
            rlvls,
            level_adjust,
            recipes,
            items,
            good_175_tool_ids,
            doh_main_hand_tools,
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

    /// Encode this database into the deterministic compact gzipped binary snapshot (`ICXR` v3).
    pub fn to_gzip_bytes(&self) -> Result<Vec<u8>, RecipeDbError> {
        let mut raw = Vec::with_capacity(512 * 1024);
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

        let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
        encoder.write_all(&raw)?;
        Ok(encoder.finish()?)
    }

    /// Decode a compact gzipped binary snapshot (`ICXR` v1 / v2 / v3).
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

        if cur.remaining() != 0 {
            return Err(RecipeDbError::InvalidSnapshot(format!(
                "{} trailing bytes after snapshot payload",
                cur.remaining()
            )));
        }

        Ok(Self {
            game_version,
            rlvls,
            level_adjust,
            recipes,
            items,
            good_175_tool_ids,
            doh_main_hand_tools,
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

async fn load_wks_cosmic_links(
    pack: &SqPack<Local>,
) -> Result<BTreeMap<u32, (u8, u8)>, RecipeDbError> {
    let mut recipe_to_charges: BTreeMap<u32, (u8, u8)> = BTreeMap::new();

    // WKSMissionRecipe: cols 0..5 hold up to 5 linked Recipe IDs per mission recipe row
    let Ok(wr_sheet) = pack.open_sheet("WKSMissionRecipe").await else {
        return Ok(recipe_to_charges);
    };
    let mut wks_recipes: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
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

    // WKSMissionToDo: col 0 = special action ID (46843 = Stellar Steady Hand, 41269 = Material Miracle), col 1 = charges
    let mut todo_duty_actions: BTreeMap<u32, (u8, u8)> = BTreeMap::new();
    if let Ok(wt_sheet) = pack.open_sheet("WKSMissionToDo").await {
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
                let action_id = field_u32(&row, 0, "WKSMissionToDo")?;
                let charges = field_u32(&row, 1, "WKSMissionToDo")? as u8;
                match action_id {
                    STELLAR_STEADY_HAND_ACTION_ID => {
                        let entry = todo_duty_actions.entry(row.id()).or_insert((0, 0));
                        entry.0 = entry.0.max(charges);
                    }
                    MATERIAL_MIRACLE_ACTION_ID => {
                        let entry = todo_duty_actions.entry(row.id()).or_insert((0, 0));
                        entry.1 = entry.1.max(charges);
                    }
                    _ => {}
                }
            }
        }
    }

    // WKSMissionUnit: col 13 = MissionToDo[0], col 21 = MissionRecipe
    if let Ok(wu_sheet) = pack.open_sheet("WKSMissionUnit").await {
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
                let todo_id = field_u32(&row, 13, "WKSMissionUnit")?;
                let mr_id = field_u32(&row, 21, "WKSMissionUnit")?;
                let (ssh_charges, mm_charges) =
                    todo_duty_actions.get(&todo_id).copied().unwrap_or((0, 0));
                if let Some(rids) = wks_recipes.get(&mr_id) {
                    for &rid in rids {
                        let entry = recipe_to_charges.entry(rid).or_insert((0, 0));
                        entry.0 = entry.0.max(ssh_charges);
                        entry.1 = entry.1.max(mm_charges);
                    }
                }
            }
        }
    }

    Ok(recipe_to_charges)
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
