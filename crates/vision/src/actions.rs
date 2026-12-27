use craft_sim::{DoHJob, ExpertAction};
use ffprofile::HotbarCommandType;

/// 8 职业制作技能权威 ID 映射表（顺序固定为 CRP, BSM, ARM, GSM, LTW, WVR, ALC, CUL）
/// 数据经 XIVAPI v2 `CraftAction` / `Action` 表与本机 8 职业 `HOTBAR.DAT` 双重核准。
pub const fn action_binding_id(
    job: DoHJob,
    action: ExpertAction,
) -> Option<(HotbarCommandType, u32)> {
    let idx = job.index();
    let (cmd_type, ids): (HotbarCommandType, [u32; 8]) = match action {
        // ── CraftAction (cmd_type = 9) ──
        ExpertAction::BasicSynthesis => (
            HotbarCommandType::CraftAction,
            [
                100001, 100015, 100030, 100075, 100045, 100060, 100090, 100105,
            ],
        ),
        ExpertAction::BasicTouch => (
            HotbarCommandType::CraftAction,
            [
                100002, 100016, 100031, 100076, 100046, 100061, 100091, 100106,
            ],
        ),
        ExpertAction::MasterMend => (
            HotbarCommandType::CraftAction,
            [
                100003, 100017, 100032, 100077, 100047, 100062, 100092, 100107,
            ],
        ),
        ExpertAction::StandardTouch => (
            HotbarCommandType::CraftAction,
            [
                100004, 100018, 100034, 100078, 100048, 100064, 100093, 100109,
            ],
        ),
        ExpertAction::Observe => (
            HotbarCommandType::CraftAction,
            [
                100010, 100023, 100040, 100082, 100053, 100070, 100099, 100113,
            ],
        ),
        ExpertAction::PreciseTouch => (
            HotbarCommandType::CraftAction,
            [
                100128, 100129, 100130, 100131, 100132, 100133, 100134, 100135,
            ],
        ),
        ExpertAction::CarefulSynthesis => (
            HotbarCommandType::CraftAction,
            [
                100203, 100204, 100205, 100206, 100207, 100208, 100209, 100210,
            ],
        ),
        ExpertAction::PrudentTouch => (
            HotbarCommandType::CraftAction,
            [
                100227, 100228, 100229, 100230, 100231, 100232, 100233, 100234,
            ],
        ),
        ExpertAction::PreparatoryTouch => (
            HotbarCommandType::CraftAction,
            [
                100299, 100300, 100301, 100302, 100303, 100304, 100305, 100306,
            ],
        ),
        ExpertAction::IntensiveSynthesis => (
            HotbarCommandType::CraftAction,
            [
                100315, 100316, 100317, 100318, 100319, 100320, 100321, 100322,
            ],
        ),
        ExpertAction::DelicateSynthesis => (
            HotbarCommandType::CraftAction,
            [
                100323, 100324, 100325, 100326, 100327, 100328, 100329, 100330,
            ],
        ),
        ExpertAction::ByregotsBlessing => (
            HotbarCommandType::CraftAction,
            [
                100339, 100340, 100341, 100342, 100343, 100344, 100345, 100346,
            ],
        ),
        // 仓促在触发"冒进预备"时自动变为冒进，因此热键栏对应同一槽位
        ExpertAction::HastyTouch | ExpertAction::DaringTouch => (
            HotbarCommandType::CraftAction,
            [
                100355, 100356, 100357, 100358, 100359, 100360, 100361, 100362,
            ],
        ),
        ExpertAction::RapidSynthesis => (
            HotbarCommandType::CraftAction,
            [
                100363, 100364, 100365, 100366, 100367, 100368, 100369, 100370,
            ],
        ),
        ExpertAction::TricksOfTheTrade => (
            HotbarCommandType::CraftAction,
            [
                100371, 100372, 100373, 100374, 100375, 100376, 100377, 100378,
            ],
        ),
        ExpertAction::MuscleMemory => (
            HotbarCommandType::CraftAction,
            [
                100379, 100380, 100381, 100382, 100383, 100384, 100385, 100386,
            ],
        ),
        ExpertAction::Reflect => (
            HotbarCommandType::CraftAction,
            [
                100387, 100388, 100389, 100390, 100391, 100392, 100393, 100394,
            ],
        ),
        ExpertAction::CarefulObservation => (
            HotbarCommandType::CraftAction,
            [
                100395, 100396, 100397, 100398, 100399, 100400, 100401, 100402,
            ],
        ),
        ExpertAction::Groundwork => (
            HotbarCommandType::CraftAction,
            [
                100403, 100404, 100405, 100406, 100407, 100408, 100409, 100410,
            ],
        ),
        ExpertAction::AdvancedTouch => (
            HotbarCommandType::CraftAction,
            [
                100411, 100412, 100413, 100414, 100415, 100416, 100417, 100418,
            ],
        ),
        ExpertAction::HeartAndSoul => (
            HotbarCommandType::CraftAction,
            [
                100419, 100420, 100421, 100422, 100423, 100424, 100425, 100426,
            ],
        ),
        ExpertAction::PrudentSynthesis => (
            HotbarCommandType::CraftAction,
            [
                100427, 100428, 100429, 100430, 100431, 100432, 100433, 100434,
            ],
        ),
        ExpertAction::TrainedFinesse => (
            HotbarCommandType::CraftAction,
            [
                100435, 100436, 100437, 100438, 100439, 100440, 100441, 100442,
            ],
        ),
        ExpertAction::RefinedTouch => (
            HotbarCommandType::CraftAction,
            [
                100443, 100444, 100445, 100446, 100447, 100448, 100449, 100450,
            ],
        ),
        ExpertAction::QuickInnovation => (
            HotbarCommandType::CraftAction,
            [
                100459, 100460, 100461, 100462, 100463, 100464, 100465, 100466,
            ],
        ),
        ExpertAction::ImmaculateMend => (
            HotbarCommandType::CraftAction,
            [
                100467, 100468, 100469, 100470, 100471, 100472, 100473, 100474,
            ],
        ),
        ExpertAction::TrainedPerfection => (
            HotbarCommandType::CraftAction,
            [
                100475, 100476, 100477, 100478, 100479, 100480, 100481, 100482,
            ],
        ),
        // ── Action (cmd_type = 1) ──
        ExpertAction::GreatStrides => (
            HotbarCommandType::Action,
            [260, 261, 262, 263, 265, 264, 266, 267],
        ),
        ExpertAction::Manipulation => (
            HotbarCommandType::Action,
            [4574, 4575, 4576, 4577, 4578, 4579, 4580, 4581],
        ),
        ExpertAction::WasteNot => (
            HotbarCommandType::Action,
            [4631, 4632, 4633, 4634, 4635, 4636, 4637, 4638],
        ),
        ExpertAction::WasteNot2 => (
            HotbarCommandType::Action,
            [4639, 4640, 4641, 4642, 4643, 4644, 19002, 19003],
        ),
        ExpertAction::Innovation => (
            HotbarCommandType::Action,
            [19004, 19005, 19006, 19007, 19008, 19009, 19010, 19011],
        ),
        ExpertAction::Veneration => (
            HotbarCommandType::Action,
            [19297, 19298, 19299, 19300, 19301, 19302, 19303, 19304],
        ),
        // 宇宙稳手（所有职业共用 ID 46843；实机通常由任务指令 1 / GeneralAction 26 触发）
        ExpertAction::StellarSteadyHand => (HotbarCommandType::Action, [46843; 8]),
        ExpertAction::FinalAppraisal => (
            HotbarCommandType::Action,
            [19012, 19013, 19014, 19015, 19016, 19017, 19018, 19019],
        ),
        ExpertAction::TrainedEye => (
            HotbarCommandType::CraftAction,
            [
                100283, 100284, 100285, 100286, 100287, 100288, 100289, 100290,
            ],
        ),
        // 材料奇迹（所有职业共用 ID 41269；实机宇宙探索中通过任务指令触发）
        ExpertAction::MaterialMiracle => (HotbarCommandType::Action, [41269; 8]),
    };

    Some((cmd_type, ids[idx]))
}

/// 反向解析热键栏槽位为 [`ExpertAction`]
pub fn resolve_hotbar_action(
    job: DoHJob,
    cmd_type: HotbarCommandType,
    cmd_id: u32,
) -> Option<ExpertAction> {
    // 兼容：若热键栏里放的是 DaringTouch 原始 ID (100451..=100458)，也识别出来
    if cmd_type == HotbarCommandType::CraftAction && cmd_id == 100451 + job.index() as u32 {
        return Some(ExpertAction::DaringTouch);
    }
    // 宇宙探索任务指令 1（GeneralAction ID 26，左格）映射到 StellarSteadyHand
    if cmd_type == HotbarCommandType::GeneralAction && cmd_id == 26 {
        return Some(ExpertAction::StellarSteadyHand);
    }

    ExpertAction::ALL
        .iter()
        .copied()
        .filter(|&a| a != ExpertAction::DaringTouch)
        .find(|&action| action_binding_id(job, action) == Some((cmd_type, cmd_id)))
}

/// 识别常见于生产热键栏的扩展制作技能中文名（最终确认、工匠的神速技巧；已纳入 38 动作全集 [`ExpertAction`]）
pub fn auxiliary_craft_action_name_cn(
    job: DoHJob,
    cmd_type: HotbarCommandType,
    cmd_id: u32,
) -> Option<&'static str> {
    let idx = job.index() as u32;
    match cmd_type {
        HotbarCommandType::Action if cmd_id == 19012 + idx => Some("最终确认"),
        HotbarCommandType::CraftAction if cmd_id == 100283 + idx => Some("工匠的神速技巧"),
        _ => None,
    }
}

/// 技能解锁等级（与 FF14 7.x 一致）
pub const fn action_level_requirement(action: ExpertAction) -> u8 {
    action.level_requirement()
}
