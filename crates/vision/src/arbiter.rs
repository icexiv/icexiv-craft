//! Unified Multi-Window Competition Arbiter (`WindowArbiter`, Layer L3).
//!
//! Eliminates one-way short-circuiting (`if !synthesis_window_open`) between mutually exclusive
//! crafting windows (`{Synthesis} ⊥ {WKSRecipeNotebook, RecipeNote, WksMission}`):
//! - Evaluates each candidate window hypothesis using three normalized signals:
//!   `identity_score`, `negative_margin`, and `structure_score`.
//! - When `Synthesis` has weak positive identity (`< 0.72`) or an unrecognized recipe while
//!   overlapping a projected rival prior rectangle, triggers same-frame rival evaluation
//!   and resolves competition deterministically so `WKSRecipeNotebook` / `RecipeNote` /
//!   `WKSMission` can never hijack `Synthesis`.

use ffprofile::PixelRect;
use serde::{Deserialize, Serialize};

use crate::cosmic_windows::WksMissionBoardDetection;
use crate::craft_log::{CraftLogDetection, CraftLogWindowKind};
use crate::reader::FrameReadOutput;

/// Mutually exclusive window categories arbitrated by [`WindowArbiter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArbitratedWindowKind {
    Synthesis,
    WksRecipeNotebook,
    RecipeNote,
    WksMission,
}

impl ArbitratedWindowKind {
    pub const fn is_notebook(self) -> bool {
        matches!(self, Self::WksRecipeNotebook | Self::RecipeNote)
    }

    pub const fn is_wks_mission(self) -> bool {
        matches!(self, Self::WksMission)
    }

    pub const fn is_rival_of_synthesis(self) -> bool {
        !matches!(self, Self::Synthesis)
    }

    pub const fn from_craft_log_kind(kind: CraftLogWindowKind) -> Self {
        match kind {
            CraftLogWindowKind::WKSRecipeNotebook => Self::WksRecipeNotebook,
            CraftLogWindowKind::RecipeNote => Self::RecipeNote,
        }
    }
}

/// Scored candidate window hypothesis entering [`WindowArbiter::arbitrate`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowHypothesis {
    pub kind: ArbitratedWindowKind,
    pub rect: PixelRect,
    /// Positive text/label identity score (`0.0..=1.0`).
    pub identity_score: f32,
    /// Margin over negative-vocabulary / rival window labels (`0.0..=1.0`).
    pub negative_margin: f32,
    /// Structural landmark support (e.g., `D4` divider / button corroboration, `0.0..=1.0`).
    pub structure_score: f32,
    /// Weighted competition score (`0.55 * id + 0.30 * neg_margin + 0.15 * structure`).
    pub combined_score: f32,
}

impl WindowHypothesis {
    /// Construct a normalized hypothesis and compute its weighted competition score.
    pub fn new(
        kind: ArbitratedWindowKind,
        rect: PixelRect,
        identity_score: f32,
        negative_margin: f32,
        structure_score: f32,
    ) -> Self {
        let id = identity_score.clamp(0.0, 1.0);
        let neg = negative_margin.clamp(0.0, 1.0);
        let st = structure_score.clamp(0.0, 1.0);
        let combined_score = (0.55 * id + 0.30 * neg + 0.15 * st).clamp(0.0, 1.0);
        Self {
            kind,
            rect,
            identity_score: id,
            negative_margin: neg,
            structure_score: st,
            combined_score,
        }
    }

    /// Build a `Synthesis` hypothesis from a [`FrameReadOutput`] when `window_open` is true.
    pub fn from_synthesis_read(out: &FrameReadOutput) -> Option<Self> {
        if !out.observation.window_open {
            return None;
        }
        let rect = out.synthesis_window_rect?;
        Some(Self::new(
            ArbitratedWindowKind::Synthesis,
            rect,
            out.identity_score,
            out.negative_margin,
            out.structure_score,
        ))
    }

    /// Build a notebook hypothesis from a [`CraftLogDetection`].
    pub fn from_craft_log_detection(det: &CraftLogDetection) -> Self {
        Self::new(
            ArbitratedWindowKind::from_craft_log_kind(det.kind),
            det.rect,
            det.score,
            det.negative_margin,
            det.structure_score,
        )
    }

    /// Build a `WksMission` hypothesis from a [`WksMissionBoardDetection`].
    pub fn from_wks_mission_detection(det: &WksMissionBoardDetection) -> Self {
        Self::new(
            ArbitratedWindowKind::WksMission,
            det.rect,
            det.score,
            det.margin,
            det.structure_score,
        )
    }
}

/// Output of [`WindowArbiter::arbitrate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowArbitrationDecision {
    pub active: Option<ArbitratedWindowKind>,
    pub winner: Option<WindowHypothesis>,
    pub rejected: Vec<(WindowHypothesis, String)>,
}

impl WindowArbitrationDecision {
    pub const fn synthesis_active(&self) -> bool {
        matches!(self.active, Some(ArbitratedWindowKind::Synthesis))
    }

    pub const fn notebook_active(&self) -> bool {
        matches!(
            self.active,
            Some(ArbitratedWindowKind::WksRecipeNotebook | ArbitratedWindowKind::RecipeNote)
        )
    }

    pub const fn wks_mission_active(&self) -> bool {
        matches!(self.active, Some(ArbitratedWindowKind::WksMission))
    }
}

/// Compute Intersection-over-Union (`IoU`, `0.0..=1.0`) between two pixel rectangles.
pub fn rect_overlap_iou(a: PixelRect, b: PixelRect) -> f32 {
    if a.width <= 0.0 || a.height <= 0.0 || b.width <= 0.0 || b.height <= 0.0 {
        return 0.0;
    }
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let inter = (x1 - x0) * (y1 - y0);
    let union = a.width * a.height + b.width * b.height - inter;
    if union <= 1e-6 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

/// Fraction of rectangle `a` covered by rectangle `b` (`intersection / area(a)`).
fn rect_containment_ratio(a: PixelRect, b: PixelRect) -> f32 {
    let area_a = a.width * a.height;
    if area_a <= 1e-6 || b.width <= 0.0 || b.height <= 0.0 {
        return 0.0;
    }
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    (((x1 - x0) * (y1 - y0)) / area_a).clamp(0.0, 1.0)
}

/// Multi-window competition arbiter enforcing `{Synthesis} ⊥ {WKSRecipeNotebook, RecipeNote}`.
#[derive(Debug, Clone, Copy)]
pub struct WindowArbiter {
    /// Minimum `Synthesis` `identity_score` above which non-overlapping steady-state frames
    /// skip notebook probing (zero overhead when `Synthesis` is strongly confirmed).
    pub strong_synthesis_identity_min: f32,
    /// Minimum `IoU` or containment overlap with a projected notebook prior that triggers
    /// same-frame notebook verification when the recipe is not yet locked/recognized.
    pub overlap_challenge_iou_min: f32,
    /// Minimum notebook `identity_score` required to veto a competing `Synthesis` hypothesis
    /// when `Synthesis` itself is weak or overlapping.
    pub notebook_veto_identity_min: f32,
    /// Margin by which `Synthesis` must beat a confirmed notebook hypothesis to retain win
    /// when both fire in the same frame.
    pub synthesis_override_margin: f32,
}

impl Default for WindowArbiter {
    fn default() -> Self {
        Self {
            strong_synthesis_identity_min: 0.72,
            overlap_challenge_iou_min: 0.10,
            notebook_veto_identity_min: 0.58,
            synthesis_override_margin: 0.12,
        }
    }
}

impl WindowArbiter {
    /// Decide whether a positive `Synthesis` read should be challenged in the same frame by
    /// running `CraftLogReader` (`WKSRecipeNotebook` / `RecipeNote`).
    ///
    /// Returns `true` when:
    /// 1. `syn_identity_score < strong_synthesis_identity_min` (e.g., weak or degraded CJK match), OR
    /// 2. `!recipe_recognized` AND `syn_rect` overlaps any projected notebook prior rectangle
    ///    (`IoU >= overlap_challenge_iou_min` or containment `>= 0.25`).
    pub fn should_challenge_synthesis(
        &self,
        syn_rect: PixelRect,
        syn_identity_score: f32,
        recipe_recognized: bool,
        notebook_prior_rects: &[PixelRect],
    ) -> bool {
        if syn_identity_score < self.strong_synthesis_identity_min {
            return true;
        }
        if !recipe_recognized {
            for &nb_rect in notebook_prior_rects {
                if rect_overlap_iou(syn_rect, nb_rect) >= self.overlap_challenge_iou_min
                    || rect_containment_ratio(syn_rect, nb_rect) >= 0.25
                {
                    return true;
                }
            }
        }
        false
    }

    /// Arbitrate between an optional `Synthesis` hypothesis and zero or more mutually exclusive
    /// rival hypotheses (`WksRecipeNotebook`, `RecipeNote`, `WksMission`).
    ///
    /// In FFXIV, `Synthesis` and `RecipeNote`/`WKSRecipeNotebook`/`WKSMission` are mutually
    /// exclusive in the live crafting flow: when a rival window passes its strict CJK positive
    /// landmark (`identity_score >= notebook_veto_identity_min`), it vetoes any competing
    /// `Synthesis` hypothesis unless `Synthesis` both clears strong identity AND decisively
    /// outscores the rival hypothesis by `synthesis_override_margin` without spatial overlap.
    pub fn arbitrate(
        &self,
        synthesis_hyp: Option<WindowHypothesis>,
        rival_hyps: &[WindowHypothesis],
    ) -> WindowArbitrationDecision {
        let mut best_rival: Option<WindowHypothesis> = None;
        let mut rejected: Vec<(WindowHypothesis, String)> = Vec::new();

        for &hyp in rival_hyps {
            if !hyp.kind.is_rival_of_synthesis() {
                rejected.push((hyp, "non_rival_in_rival_list".to_string()));
                continue;
            }
            match best_rival {
                None => best_rival = Some(hyp),
                Some(cur) if hyp.combined_score > cur.combined_score => {
                    rejected.push((cur, "outscored_by_rival_window".to_string()));
                    best_rival = Some(hyp);
                }
                Some(_) => {
                    rejected.push((hyp, "outscored_by_rival_window".to_string()));
                }
            }
        }

        match (synthesis_hyp, best_rival) {
            (None, None) => WindowArbitrationDecision {
                active: None,
                winner: None,
                rejected,
            },
            (Some(syn), None) => WindowArbitrationDecision {
                active: Some(syn.kind),
                winner: Some(syn),
                rejected,
            },
            (None, Some(rival)) => WindowArbitrationDecision {
                active: Some(rival.kind),
                winner: Some(rival),
                rejected,
            },
            (Some(syn), Some(rival)) => {
                let overlapping = rect_overlap_iou(syn.rect, rival.rect)
                    >= self.overlap_challenge_iou_min
                    || rect_containment_ratio(syn.rect, rival.rect) >= 0.25;
                let rival_confirmed = rival.identity_score >= self.notebook_veto_identity_min;
                let synthesis_decisive = syn.identity_score >= self.strong_synthesis_identity_min
                    && syn.combined_score >= rival.combined_score + self.synthesis_override_margin;

                if rival_confirmed && (!synthesis_decisive || overlapping) {
                    // When overlapping, only allow Synthesis to beat a confirmed rival window if
                    // Synthesis has overwhelmingly stronger identity & combined score (e.g.
                    // genuine Synthesis sitting over stale frame memory during 1-frame fade).
                    if overlapping
                        && syn.identity_score >= 0.85
                        && syn.combined_score >= rival.combined_score + 0.18
                    {
                        rejected.push((rival, "vetoed_by_decisive_synthesis".to_string()));
                        WindowArbitrationDecision {
                            active: Some(syn.kind),
                            winner: Some(syn),
                            rejected,
                        }
                    } else {
                        rejected.push((syn, "vetoed_by_confirmed_rival".to_string()));
                        WindowArbitrationDecision {
                            active: Some(rival.kind),
                            winner: Some(rival),
                            rejected,
                        }
                    }
                } else if syn.combined_score >= rival.combined_score {
                    rejected.push((rival, "outscored_by_synthesis".to_string()));
                    WindowArbitrationDecision {
                        active: Some(syn.kind),
                        winner: Some(syn),
                        rejected,
                    }
                } else {
                    rejected.push((syn, "outscored_by_rival".to_string()));
                    WindowArbitrationDecision {
                        active: Some(rival.kind),
                        winner: Some(rival),
                        rejected,
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iou_identical_disjoint_and_partial() {
        let a = PixelRect::new(100.0, 100.0, 400.0, 300.0);
        assert!((rect_overlap_iou(a, a) - 1.0).abs() < 1e-5);
        let b = PixelRect::new(600.0, 100.0, 400.0, 300.0);
        assert_eq!(rect_overlap_iou(a, b), 0.0);
        let c = PixelRect::new(300.0, 100.0, 400.0, 300.0);
        // inter = 200*300 = 60000, union = 120000 + 120000 - 60000 = 180000 => 1/3
        assert!((rect_overlap_iou(a, c) - (1.0 / 3.0)).abs() < 1e-4);
    }

    #[test]
    fn should_challenge_triggers_on_weak_identity_or_unrecognized_overlap() {
        let arbiter = WindowArbiter::default();
        let syn = PixelRect::new(400.0, 300.0, 476.0, 379.0);
        let wks_overlap = PixelRect::new(320.0, 260.0, 738.0, 417.0);
        let recipe_far = PixelRect::new(1200.0, 50.0, 600.0, 400.0);

        // Strong identity + recognized recipe => zero overhead, no challenge
        assert!(!arbiter.should_challenge_synthesis(syn, 0.85, true, &[wks_overlap]));
        // Strong identity + unrecognized recipe + non-overlapping notebook => no challenge
        assert!(!arbiter.should_challenge_synthesis(syn, 0.85, false, &[recipe_far]));
        // Strong identity + unrecognized recipe + overlapping WKS => MUST challenge
        assert!(arbiter.should_challenge_synthesis(syn, 0.85, false, &[wks_overlap]));
        // Weak identity => MUST challenge regardless of recipe/overlap
        assert!(arbiter.should_challenge_synthesis(syn, 0.55, true, &[recipe_far]));
    }

    #[test]
    fn confirmed_wks_notebook_vetoes_overlapping_synthesis_false_positive() {
        let arbiter = WindowArbiter::default();
        let syn_rect = PixelRect::new(400.0, 300.0, 476.0, 379.0);
        let wks_rect = PixelRect::new(320.0, 260.0, 738.0, 417.0);

        let syn_fp =
            WindowHypothesis::new(ArbitratedWindowKind::Synthesis, syn_rect, 0.45, 0.10, 0.65);
        let wks_true = WindowHypothesis::new(
            ArbitratedWindowKind::WksRecipeNotebook,
            wks_rect,
            0.78,
            0.35,
            0.90,
        );

        let decision = arbiter.arbitrate(Some(syn_fp), &[wks_true]);
        assert_eq!(
            decision.active,
            Some(ArbitratedWindowKind::WksRecipeNotebook)
        );
        assert!(decision.notebook_active());
        assert!(!decision.synthesis_active());
        assert_eq!(decision.rejected.len(), 1);
        assert_eq!(decision.rejected[0].0.kind, ArbitratedWindowKind::Synthesis);
    }

    #[test]
    fn decisive_synthesis_wins_when_no_notebook_is_detected() {
        let arbiter = WindowArbiter::default();
        let syn_rect = PixelRect::new(400.0, 300.0, 476.0, 379.0);
        let syn =
            WindowHypothesis::new(ArbitratedWindowKind::Synthesis, syn_rect, 0.86, 0.42, 0.92);

        let decision = arbiter.arbitrate(Some(syn), &[]);
        assert_eq!(decision.active, Some(ArbitratedWindowKind::Synthesis));
        assert!(decision.synthesis_active());
        assert!(decision.rejected.is_empty());
    }

    #[test]
    fn confirmed_wks_mission_vetoes_overlapping_synthesis_false_positive() {
        let arbiter = WindowArbiter::default();
        let syn_rect = PixelRect::new(500.0, 260.0, 476.0, 379.0);
        let mission_rect = PixelRect::new(465.0, 219.0, 990.0, 642.0);

        let syn_fp =
            WindowHypothesis::new(ArbitratedWindowKind::Synthesis, syn_rect, 0.48, 0.12, 0.60);
        let mission_true = WindowHypothesis::new(
            ArbitratedWindowKind::WksMission,
            mission_rect,
            0.80,
            0.32,
            0.88,
        );

        let decision = arbiter.arbitrate(Some(syn_fp), &[mission_true]);
        assert_eq!(decision.active, Some(ArbitratedWindowKind::WksMission));
        assert!(decision.wks_mission_active());
        assert!(!decision.synthesis_active());
        assert!(!decision.notebook_active());
        assert_eq!(decision.rejected.len(), 1);
        assert_eq!(decision.rejected[0].0.kind, ArbitratedWindowKind::Synthesis);
    }
}
