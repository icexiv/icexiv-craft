//! Real-game FFXIV CN macro timing (`<wait.2>` / `<wait.3>`) and 15-line segment exporter.

use craft_sim::ExpertAction;
use serde::{Deserialize, Serialize};

/// Default FFXIV in-game macro line limit per macro slot.
pub const DEFAULT_MACRO_MAX_LINES: usize = 15;

/// Real FFXIV in-game macro `<wait.N>` duration (in seconds) verified on CN live client.
///
/// Distinct from `ExpertAction::animation_seconds()`, which keeps `MasterMend` /
/// `ImmaculateMend` / `Observe` / `TricksOfTheTrade` at 2s for `MaterialMiracle` timer parity.
///
/// Rule verified against EXD sheets:
/// - Only `Action`-sheet pure buffs (ID < 100000) execute cleanly with `<wait.2>`:
///   `WasteNot`, `WasteNot2`, `Veneration`, `Innovation`, `GreatStrides`, `Manipulation`,
///   `FinalAppraisal`, `StellarSteadyHand`, `MaterialMiracle`.
/// - All `CraftAction`-sheet actions (ID 100xxx) — including `TrainedPerfection`,
///   `HeartAndSoul`, `CarefulObservation`, `QuickInnovation`, `MasterMend`, `ImmaculateMend`,
///   `Observe`, `TricksOfTheTrade`, and every synthesis/touch skill — require `<wait.3>`.
#[inline]
pub const fn macro_wait_seconds(action: ExpertAction) -> u8 {
    match action {
        ExpertAction::WasteNot
        | ExpertAction::WasteNot2
        | ExpertAction::Veneration
        | ExpertAction::Innovation
        | ExpertAction::GreatStrides
        | ExpertAction::Manipulation
        | ExpertAction::FinalAppraisal
        | ExpertAction::StellarSteadyHand
        | ExpertAction::MaterialMiracle => 2,
        _ => 3,
    }
}

/// Computes the total real-game macro duration in seconds for a sequence of actions.
#[inline]
pub fn macro_total_seconds(actions: &[ExpertAction]) -> u32 {
    actions
        .iter()
        .map(|&act| u32::from(macro_wait_seconds(act)))
        .sum()
}

/// Formatting options for exporting an action sequence to FFXIV CN in-game macros.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroExportOptions {
    /// Maximum number of lines per in-game macro slot (default: `15`, clamped to `>= 2`).
    pub max_lines_per_macro: usize,
    /// Append `/echo 宏{i}完成，请按宏{i+1} <se.{n}>` as the last line of each non-final segment
    /// when a rotation exceeds one macro slot (default: `true`).
    pub emit_next_macro_echo: bool,
    /// Sound effect number (`1..=16`) for the inter-macro prompt (default: `Some(1)` -> `<se.1>`).
    pub next_macro_se: Option<u8>,
    /// Append a completion `/echo` line on the final segment whenever at least one line remains
    /// in that segment (default: `true`). Never triggers an extra macro split.
    pub emit_finish_echo: bool,
    /// Sound effect number (`1..=16`) for the completion echo (default: `Some(2)` -> `<se.2>`).
    pub finish_se: Option<u8>,
    /// Completion echo message text (default: `"制作完成"`).
    pub finish_message: String,
}

impl Default for MacroExportOptions {
    fn default() -> Self {
        Self {
            max_lines_per_macro: DEFAULT_MACRO_MAX_LINES,
            emit_next_macro_echo: true,
            next_macro_se: Some(1),
            emit_finish_echo: true,
            finish_se: Some(2),
            finish_message: "制作完成".to_string(),
        }
    }
}

/// A single ready-to-copy FFXIV in-game macro segment (guaranteed `<= max_lines_per_macro` lines).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroSegment {
    /// 1-based segment index (`1..=total`).
    pub index: usize,
    /// Total number of segments in the exported macro set.
    pub total: usize,
    /// Number of `/ac` skill lines contained in this segment.
    pub action_count: usize,
    /// Sum of `macro_wait_seconds` across the actions in this segment.
    pub duration_seconds: u32,
    /// Individual macro lines (without trailing newline).
    pub lines: Vec<String>,
    /// Multiline text joined with `"\n"`, ready to paste into an FFXIV macro slot.
    pub text: String,
}

#[inline]
fn format_echo_line(message: &str, se: Option<u8>) -> String {
    match se {
        Some(n) => format!("/echo {message} <se.{n}>"),
        None => format!("/echo {message}"),
    }
}

/// Formats a sequence of [`ExpertAction`]s into one or more FFXIV CN in-game macro segments
/// using [`ExpertAction::name_cn()`] and [`macro_wait_seconds()`].
///
/// Splitting behavior (for default `max_lines_per_macro = 15`):
/// - Empty input returns an empty `Vec`.
/// - `actions.len() <= 15`: single macro segment; appends completion `/echo` if
///   `emit_finish_echo` is `true` and `actions.len() < 15` (an exact 15-action macro fits in
///   one slot without spilling into a second macro).
/// - `actions.len() > 15`: non-final segments take 14 actions + line 15
///   `/echo 宏{i}完成，请按宏{i+1} <se.1>` (or 15 actions if `emit_next_macro_echo == false`),
///   and the final segment holds the remaining `<= 15` actions plus optional completion `/echo`
///   if space permits.
pub fn format_cn_macros(
    actions: &[ExpertAction],
    options: &MacroExportOptions,
) -> Vec<MacroSegment> {
    if actions.is_empty() {
        return Vec::new();
    }

    let max_lines = options.max_lines_per_macro.max(2);
    let non_final_cap = if options.emit_next_macro_echo {
        max_lines - 1
    } else {
        max_lines
    };

    let mut slices: Vec<&[ExpertAction]> = Vec::new();
    let mut pos = 0usize;
    let total_actions = actions.len();
    while pos < total_actions {
        let rem = total_actions - pos;
        let take = if rem <= max_lines { rem } else { non_final_cap };
        slices.push(&actions[pos..pos + take]);
        pos += take;
    }

    let total_segments = slices.len();
    let mut segments = Vec::with_capacity(total_segments);

    for (idx0, chunk) in slices.into_iter().enumerate() {
        let seg_index = idx0 + 1;
        let is_last = seg_index == total_segments;
        let mut lines = Vec::with_capacity(chunk.len() + 1);
        for &act in chunk {
            lines.push(format!(
                "/ac \"{}\" <wait.{}>",
                act.name_cn(),
                macro_wait_seconds(act)
            ));
        }

        if !is_last {
            if options.emit_next_macro_echo {
                let msg = format!("宏{seg_index}完成，请按宏{}", seg_index + 1);
                lines.push(format_echo_line(&msg, options.next_macro_se));
            }
        } else if options.emit_finish_echo && lines.len() < max_lines {
            lines.push(format_echo_line(&options.finish_message, options.finish_se));
        }

        let duration_seconds = macro_total_seconds(chunk);
        let text = lines.join("\n");
        segments.push(MacroSegment {
            index: seg_index,
            total: total_segments,
            action_count: chunk.len(),
            duration_seconds,
            lines,
            text,
        });
    }

    segments
}
