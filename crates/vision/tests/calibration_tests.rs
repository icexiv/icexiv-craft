use ffprofile::PixelRect;
use vision::{
    AnchorPrior, NormalizedRect, ParameterWidgetRois, SynthesisWindowRois, WindowCalibration,
};

#[test]
fn calibration_is_invariant_across_resolutions_and_scales() {
    let rois = SynthesisWindowRois::default();
    assert!(rois.abort_button.is_valid());
    assert!(rois.durability.is_valid());
    assert!(rois.progress.is_valid());
    assert!(rois.quality.is_valid());
    assert!(rois.hq_rate.is_valid());
    assert!(rois.condition_orb.is_valid());
    assert!(rois.condition_text.is_valid());
    assert!(rois.step_count.is_valid());

    // 空间拓扑不变量：状态球位于状态文字左侧；进展位于品质上方；耐久位于进展左侧
    assert!(rois.condition_orb.x + rois.condition_orb.width <= rois.condition_text.x + 1e-3);
    assert!(rois.progress.y + rois.progress.height <= rois.quality.y + 1e-3);
    assert!(rois.durability.x + rois.durability.width < rois.progress.x);

    // 模拟 1.5x UI 缩放下的制作窗口位于 (800, 120)，基准 476×379
    let true_cal = WindowCalibration {
        origin_x: 800.0,
        origin_y: 120.0,
        eff_scale: 1.5,
        base_width: 476.0,
        base_height: 379.0,
    };

    // 模拟视觉匹配到 "作业中止" 锚点按钮
    let detected_anchor = true_cal.to_pixel_rect(rois.abort_button);
    let recovered =
        WindowCalibration::calibrate_from_anchor(detected_anchor, rois.abort_button, 476.0, 379.0);

    assert!((recovered.origin_x - true_cal.origin_x).abs() < 0.01);
    assert!((recovered.origin_y - true_cal.origin_y).abs() < 0.01);
    assert!((recovered.eff_scale - true_cal.eff_scale).abs() < 1e-4);

    // 验证所有内部 ROI 的像素映射完全一致，并支持逆映射回归一化坐标
    for roi in [
        rois.abort_button,
        rois.durability,
        rois.progress,
        rois.quality,
        rois.hq_rate,
        rois.condition_orb,
        rois.condition_text,
        rois.step_count,
    ] {
        let px = recovered.to_pixel_rect(roi);
        let norm = recovered.to_normalized_rect(px);
        assert!((norm.x - roi.x).abs() < 1e-4);
        assert!((norm.y - roi.y).abs() < 1e-4);
        assert!((norm.width - roi.width).abs() < 1e-4);
        assert!((norm.height - roi.height).abs() < 1e-4);
    }

    // 验证 _ParameterWidget CP ROI 合法性与缩放投影一致性
    let pw_rois = ParameterWidgetRois::default();
    assert!(pw_rois.cp_value.is_valid());
    assert!(pw_rois.cp_bar.is_valid());
    assert!(pw_rois.cp_value.x > 0.5 && pw_rois.cp_bar.x > 0.5);
    let pw_cal = WindowCalibration {
        origin_x: 548.0,
        origin_y: 1181.0,
        eff_scale: 1.5,
        base_width: 512.0,
        base_height: 44.0,
    };
    let cp_px = pw_cal.to_pixel_rect(pw_rois.cp_value);
    let cp_norm = pw_cal.to_normalized_rect(cp_px);
    assert!((cp_norm.x - pw_rois.cp_value.x).abs() < 1e-4);
    assert!((cp_norm.y - pw_rois.cp_value.y).abs() < 1e-4);
}

#[test]
fn prior_generates_bounded_anchor_search_region() {
    let prior = AnchorPrior {
        projected_window: PixelRect::new(1000.0, 60.0, 476.0, 379.0),
        base_width: 476.0,
        base_height: 379.0,
    };
    let cal = WindowCalibration::from_prior(prior);
    let search = cal.anchor_search_region(
        NormalizedRect::new(0.73, 0.86, 0.22, 0.09),
        32.0,
        1920,
        1080,
    );
    assert!(search.x >= 0.0 && search.y >= 0.0);
    assert!(search.x + search.width <= 1920.0);
    assert!(search.y + search.height <= 1080.0);
    assert!(search.width > 100.0 && search.height > 60.0);
}

#[test]
fn normal_hq_offset_aligns_hq_rate_below_quality_bar_and_covers_percent() {
    let default_rois = SynthesisWindowRois::default();
    let normal = default_rois.with_normal_hq_offset();
    assert!(normal.progress.is_valid());
    assert!(normal.quality.is_valid());
    assert!(normal.hq_rate.is_valid());
    // NormalHq 下 hq_rate 必须比收藏品默认位置更靠下，避免压住品质条，同时右侧加宽以完整覆盖「%」
    assert!(normal.hq_rate.y > default_rois.hq_rate.y + 0.02);
    assert!(normal.hq_rate.width > default_rois.hq_rate.width + 0.02);
    assert!(normal.hq_rate.x + normal.hq_rate.width >= 0.54);
    let center_y = normal.hq_rate.y + normal.hq_rate.height * 0.5;
    assert!((center_y - 0.425).abs() < 0.01);
}

#[test]
fn recipe_title_n47_roi_is_layout_invariant_and_avoids_step_labels() {
    let default_rois = SynthesisWindowRois::default();
    let normal_rois = default_rois.with_normal_hq_offset();
    assert!(default_rois.recipe_title.is_valid());
    assert_eq!(
        default_rois.recipe_title,
        NormalizedRect::new(0.122, 0.034, 0.693, 0.069)
    );
    // N47 位于 TimelineId=0，跨普通 HQ / 收藏品 Compact / 折叠态 / 制作模拟器 100% 不变
    assert_eq!(normal_rois.recipe_title, default_rois.recipe_title);
    // 严格位于「工次」标签 (y >= 38 / 379) 上方与工次数字 / Debug `#step` (x >= 390 / 476) 左侧
    let right_logical_x = (default_rois.recipe_title.x + default_rois.recipe_title.width) * 476.0;
    let bottom_logical_y = (default_rois.recipe_title.y + default_rois.recipe_title.height) * 379.0;
    assert!(
        right_logical_x <= 389.0,
        "recipe_title right edge {right_logical_x:.1} must stay left of step badge x>=390"
    );
    assert!(
        bottom_logical_y <= 39.5,
        "recipe_title bottom edge {bottom_logical_y:.1} must stay clear of 工次 y>=38"
    );
}
