use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::types::DoHJob;

/// 食物或药水引用（保留用于配置与历史日志 JSON 兼容）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct ConsumableSelection {
    pub item_id: u32,
    pub hq: bool,
}

/// 单个生产职业的属性配置
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CrafterProfile {
    pub level: u8,
    pub craftsmanship: u16,
    pub control: u16,
    pub cp: u16,
    pub manipulation: bool,
    pub heart_and_soul: bool,
    pub quick_innovation: bool,
    pub food: Option<ConsumableSelection>,
    pub potion: Option<ConsumableSelection>,
    /// 肝武 / 宇宙工具主手被动：高品质 (`Good`) 状态下品质提升倍率由 `1.50×` 提高至 `1.75×`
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

fn deserialize_profiles_array<'de, D>(deserializer: D) -> Result<[CrafterProfile; 8], D::Error>
where
    D: serde::Deserializer<'de>,
{
    let mut vec = Vec::<CrafterProfile>::deserialize(deserializer)?;
    vec.resize_with(8, CrafterProfile::default);
    vec.truncate(8);
    vec.try_into()
        .map_err(|_| serde::de::Error::custom("expected 8 crafter profiles"))
}

/// 8 个能工巧匠的独立属性档案集合（支持 JSON 持久化）
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CrafterProfileSet {
    #[serde(deserialize_with = "deserialize_profiles_array")]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_json_deserialization_uses_defaults_for_consumable_profile_and_set() {
        // ConsumableSelection partial / empty JSON
        let empty_cons: ConsumableSelection =
            serde_json::from_str("{}").expect("empty ConsumableSelection");
        assert_eq!(
            empty_cons,
            ConsumableSelection {
                item_id: 0,
                hq: false
            }
        );

        let partial_cons: ConsumableSelection =
            serde_json::from_str(r#"{"item_id": 44091, "future_flag": true}"#)
                .expect("partial ConsumableSelection");
        assert_eq!(
            partial_cons,
            ConsumableSelection {
                item_id: 44091,
                hq: false,
            }
        );

        // CrafterProfile partial / empty JSON
        let empty_profile: CrafterProfile =
            serde_json::from_str("{}").expect("empty CrafterProfile");
        assert_eq!(empty_profile, CrafterProfile::default());

        let partial_profile: CrafterProfile = serde_json::from_str(
            r#"{"craftsmanship": 5600, "food": {"item_id": 44091}, "unknown_v2": 99}"#,
        )
        .expect("partial CrafterProfile");
        let default_profile = CrafterProfile::default();
        assert_eq!(partial_profile.craftsmanship, 5600);
        assert_eq!(partial_profile.level, default_profile.level);
        assert_eq!(partial_profile.control, default_profile.control);
        assert_eq!(partial_profile.cp, default_profile.cp);
        assert_eq!(partial_profile.manipulation, default_profile.manipulation);
        assert_eq!(
            partial_profile.food,
            Some(ConsumableSelection {
                item_id: 44091,
                hq: false,
            })
        );

        // CrafterProfileSet empty / partial-length array JSON
        let empty_set: CrafterProfileSet =
            serde_json::from_str("{}").expect("empty CrafterProfileSet");
        assert_eq!(empty_set, CrafterProfileSet::default());

        let short_set: CrafterProfileSet =
            serde_json::from_str(r#"{"profiles": [{"level": 90, "cp": 650}, {"control": 5100}]}"#)
                .expect("short CrafterProfileSet array");
        assert_eq!(short_set.profiles[0].level, 90);
        assert_eq!(short_set.profiles[0].cp, 650);
        assert_eq!(
            short_set.profiles[0].craftsmanship,
            default_profile.craftsmanship
        );
        assert_eq!(short_set.profiles[1].control, 5100);
        assert_eq!(short_set.profiles[1].level, default_profile.level);
        for profile in &short_set.profiles[2..] {
            assert_eq!(*profile, default_profile);
        }
    }
}
