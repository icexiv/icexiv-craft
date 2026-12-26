use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::types::DoHJob;

/// 食物或药水引用（保留用于配置与历史日志 JSON 兼容）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ConsumableSelection {
    pub item_id: u32,
    pub hq: bool,
}

/// 单个生产职业的属性配置
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrafterProfile {
    pub level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub cp: u16,
    pub manipulation: bool,
    #[serde(default)]
    pub heart_and_soul: bool,
    #[serde(default)]
    pub quick_innovation: bool,
    #[serde(default)]
    pub food: Option<ConsumableSelection>,
    #[serde(default)]
    pub potion: Option<ConsumableSelection>,
    /// 肝武 / 宇宙工具主手被动：高品质 (`Good`) 状态下品质提升倍率由 `1.50×` 提高至 `1.75×`
    #[serde(default)]
    pub splendorous_good_bonus: bool,
}

impl Default for CrafterProfile {
    fn default() -> Self {
        Self {
            level: 100,
            craftsmanship: 4900,
            control: 4800,
            cp: 620,
            manipulation: true,
            heart_and_soul: false,
            quick_innovation: false,
            food: None,
            potion: None,
            splendorous_good_bonus: false,
        }
    }
}

impl CrafterProfile {
    /// 是否开启当前职业的专家证（允许使用专心致志 / 快速改革 / 设计变动）
    pub fn is_specialist(&self) -> bool {
        self.heart_and_soul || self.quick_innovation
    }

    /// 统一开关当前职业的专家证状态
    pub fn set_specialist(&mut self, specialist: bool) {
        self.heart_and_soul = specialist;
        self.quick_innovation = specialist;
    }

    /// 返回当前生效的 `(作业精度, 加工精度, 制作力)`（角色面板读数已含食物/药水加成）
    pub fn effective_stats(&self) -> (u16, u16, u16) {
        (self.craftsmanship, self.control, self.cp)
    }
}

/// 8 个能工巧匠的独立属性档案集合（支持 JSON 持久化）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrafterProfileSet {
    pub profiles: [CrafterProfile; 8],
}

impl Default for CrafterProfileSet {
    fn default() -> Self {
        Self {
            profiles: std::array::from_fn(|_| CrafterProfile::default()),
        }
    }
}

impl CrafterProfileSet {
    pub fn get(&self, job: DoHJob) -> &CrafterProfile {
        &self.profiles[job.index()]
    }

    pub fn get_mut(&mut self, job: DoHJob) -> &mut CrafterProfile {
        &mut self.profiles[job.index()]
    }

    pub fn load_from_file(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| e.to_string())
    }
}
