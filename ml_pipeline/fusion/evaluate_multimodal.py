"""Đánh giá đối chứng Test 2025: Model 4 Đơn lẻ vs Hợp Nhất 4 Mô Hình & Xuất Báo cáo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_pipeline.core.config.settings import (
    FOREST_SEG_DATA_DIR,
    MODEL_ARTIFACT_DIRS,
    REPORTS_DIR,
    SYNCED_DATA_DIR,
)
from ml_pipeline.sync.temporal_aligner import aggregate_10m_to_daily
from ml_pipeline.fusion.meta_fusion import SpatialMaskedMetaLearner
from ml_pipeline.fusion.spatial_eval import build_spatial_neighbor_map, evaluate_rigid_and_spatial


def assemble_split_fusion_frame(
    split_name: str,
    weather_preds_df: pd.DataFrame,
    forest_mask_df: pd.DataFrame,
    thermal_scores_df: pd.DataFrame,
    smoke_daily_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Ghép đầu ra của cả 4 mô hình trên một tập thời gian (`val2024` hoặc `test2025`)."""
    fm = forest_mask_df[["grid_id", "forest_mask_ratio"]].drop_duplicates("grid_id").rename(
        columns={"forest_mask_ratio": "forest_density"}
    )
    th = thermal_scores_df[["grid_id", "issue_date", "thermal_anomaly_score"]].drop_duplicates(["grid_id", "issue_date"])

    df = weather_preds_df.merge(fm, on="grid_id", how="left").merge(th, on=["grid_id", "issue_date"], how="left")
    if smoke_daily_df is not None and not smoke_daily_df.empty:
        sm = smoke_daily_df[["grid_id", "issue_date", "smoke_prob"]].drop_duplicates(["grid_id", "issue_date"])
        df = df.merge(sm, on=["grid_id", "issue_date"], how="left")
    else:
        df["smoke_prob"] = 0.0

    df["forest_density"] = pd.to_numeric(df["forest_density"], errors="coerce").fillna(0.0).astype(np.float32)
    df["thermal_anomaly_score"] = pd.to_numeric(df["thermal_anomaly_score"], errors="coerce").fillna(0.0).astype(np.float32)
    df["smoke_prob"] = pd.to_numeric(df["smoke_prob"], errors="coerce").fillna(0.0).astype(np.float32)
    df["weather_risk_prob"] = pd.to_numeric(df["weather_risk_prob"], errors="coerce").fillna(0.0).astype(np.float32)
    df["split"] = split_name
    return df


def _load_optional_metrics(model_key: str) -> dict[str, Any]:
    p = MODEL_ARTIFACT_DIRS[model_key] / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def run_multimodal_evaluation(reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    """Chạy Meta-Fusion trên Val 2024 và đối chứng chính thức trên Test Out-of-Time 2025."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    fm_df = pd.read_parquet(FOREST_SEG_DATA_DIR / "forest_mask_grid.parquet")
    w_val = pd.read_parquet(MODEL_ARTIFACT_DIRS["weather_risk"] / "weather_preds_val2024.parquet")
    w_test = pd.read_parquet(MODEL_ARTIFACT_DIRS["weather_risk"] / "weather_preds_test2025.parquet")
    t_val = pd.read_parquet(MODEL_ARTIFACT_DIRS["thermal_anom"] / "thermal_scores_val2024.parquet")
    t_test = pd.read_parquet(MODEL_ARTIFACT_DIRS["thermal_anom"] / "thermal_scores_test2025.parquet")

    smoke_daily = None
    smoke_10m_path = SYNCED_DATA_DIR / "smoke_10m.parquet"
    if smoke_10m_path.is_file():
        s10 = pd.read_parquet(smoke_10m_path)
        if not s10.empty:
            smoke_daily = aggregate_10m_to_daily(s10, value_cols=["smoke_prob"], agg_funcs={"smoke_prob": "max"})

    val_frame = assemble_split_fusion_frame("val_2024", w_val, fm_df, t_val, smoke_daily)
    test_frame = assemble_split_fusion_frame("test_2025", w_test, fm_df, t_test, smoke_daily)

    meta = SpatialMaskedMetaLearner.fit_on_val_oof(val_frame, label_col="label_clean", forest_veto_threshold=0.20)
    meta.save(MODEL_ARTIFACT_DIRS["fusion"] / "meta_fusion.pkl")

    fused_test = meta.predict_with_attribution(test_frame)
    w_metrics = _load_optional_metrics("weather_risk")
    th_m4 = float(w_metrics.get("val_optimal_threshold", 0.5))
    th_fus = float(meta.optimal_threshold)

    nmap = build_spatial_neighbor_map()
    eval_m4 = evaluate_rigid_and_spatial(fused_test, score_col="weather_risk_prob", threshold=th_m4, neighbor_map=nmap)
    eval_fus = evaluate_rigid_and_spatial(fused_test, score_col="fusion_wildfire_prob", threshold=th_fus, neighbor_map=nmap)

    fp_m4 = eval_m4["rigid"]["fp"]
    fp_fus = eval_fus["rigid"]["fp"]
    sp_fp_m4 = eval_m4["spatial_r1_30km"]["spatial_fp"]
    sp_fp_fus = eval_fus["spatial_r1_30km"]["spatial_fp"]
    vetoed_mask = ~fused_test["spatial_veto_passed"]
    vetoed_count = int(vetoed_mask.sum())
    raw_false_vetoed = (
        int((vetoed_mask & (fused_test["label_raw"] == 1) & (fused_test["label_clean"] == 0)).sum())
        if "label_raw" in fused_test.columns
        else 0
    )

    report = {
        "evaluation_split": "Test Out-of-Time 2025 (Causal <= 16:00 ICT)",
        "standalone_models": {
            "model1_forest_seg": _load_optional_metrics("forest_seg"),
            "model2_smoke_det": _load_optional_metrics("smoke_det"),
            "model3_thermal_anom": _load_optional_metrics("thermal_anom"),
            "model4_weather_risk": w_metrics,
        },
        "comparison_test_2025": {
            "model4_only": eval_m4,
            "multimodal_fusion": eval_fus,
            "false_positive_reduction": {
                "rigid_fp_model4": fp_m4,
                "rigid_fp_fusion": fp_fus,
                "rigid_fp_reduction_pct": round(100.0 * (fp_m4 - fp_fus) / max(1, fp_m4), 2),
                "spatial_fp_model4": sp_fp_m4,
                "spatial_fp_fusion": sp_fp_fus,
                "spatial_fp_reduction_pct": round(100.0 * (sp_fp_m4 - sp_fp_fus) / max(1, sp_fp_m4), 2),
                "spatial_veto_suppressed_rows": vetoed_count,
                "raw_non_forest_thermal_vetoed": raw_false_vetoed,
            },
        },
        "mean_attribution_on_test_alerts": {
            c: round(float(fused_test.loc[fused_test["fusion_wildfire_prob"] >= th_fus, c].mean()), 4)
            if (fused_test["fusion_wildfire_prob"] >= th_fus).any()
            else 0.0
            for c in ("attr_forest_mask", "attr_smoke_det", "attr_thermal_anom", "attr_weather_risk")
        },
    }
    (reports_dir / "multimodal_evaluation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_summary(report, reports_dir / "multimodal_evaluation_summary.md")
    return report


def _write_markdown_summary(r: dict[str, Any], out_md: Path) -> None:
    m4 = r["comparison_test_2025"]["model4_only"]
    fu = r["comparison_test_2025"]["multimodal_fusion"]
    m4_r, fu_r = m4["rigid"], fu["rigid"]
    m4_s, fu_s = m4["spatial_r1_30km"], fu["spatial_r1_30km"]
    fpr = r["comparison_test_2025"]["false_positive_reduction"]
    s1 = r["standalone_models"]["model1_forest_seg"]
    s2 = r["standalone_models"]["model2_smoke_det"]
    s3 = r["standalone_models"]["model3_thermal_anom"]
    s4 = r["standalone_models"]["model4_weather_risk"]
    attr = r["mean_attribution_on_test_alerts"]

    md = (
        "# Báo cáo Đánh giá Đa Mô hình AI Cảnh Báo Cháy Rừng (Test Out-of-Time 2025)\n\n"
        "## 1. Hiệu năng từng mô hình thành phần\n"
        f"- **Model 1 (U-Net ResNet34 Sentinel-2):** Test IoU=`{s1.get('test_metrics', {}).get('iou', 'N/A')}`, "
        f"Dice=`{s1.get('test_metrics', {}).get('dice', 'N/A')}`, PixelAcc=`{s1.get('test_metrics', {}).get('pixel_acc', 'N/A')}`\n"
        f"- **Model 2 (YOLOv8n FASDD + ConvNeXt FIgLib):** YOLO mAP50=`{s2.get('test_mAP50', 'N/A')}`, "
        f"YOLO F1=`{s2.get('test_f1', 'N/A')}`, FIgLib PR-AUC=`{s2.get('figlib_pr_auc', 'N/A')}`, FIgLib F1=`{s2.get('figlib_f1', 'N/A')}`\n"
        f"- **Model 3 (Isolation Forest + Autoencoder):** Active Thermal PR-AUC=`{s3.get('test_2025_active_thermal_detection', {}).get('pr_auc', 'N/A')}`, "
        f"ROC-AUC=`{s3.get('test_2025_active_thermal_detection', {}).get('roc_auc', 'N/A')}`, "
        f"F1=`{s3.get('test_2025_active_thermal_detection', {}).get('f1', 'N/A')}` | Next-day Causal PR-AUC=`{s3.get('test_2025_nextday_causal_signal', {}).get('pr_auc', 'N/A')}`\n"
        f"- **Model 4 (LightGBM + CatBoost + Platt Calibration):** Test PR-AUC=`{s4.get('test_2025_metrics', {}).get('pr_auc', 'N/A')}`, "
        f"ROC-AUC=`{s4.get('test_2025_metrics', {}).get('roc_auc', 'N/A')}`, Brier=`{s4.get('test_2025_metrics', {}).get('brier_score', 'N/A')}` "
        f"(giảm từ uncalibrated `{s4.get('test_2025_uncalibrated_brier', 'N/A')}`)\n\n"
        "## 2. Đối chứng Test 2025: Model 4 Đơn lẻ vs Hợp nhất 4 Mô hình\n\n"
        "| Phương pháp & Chuẩn | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | False Positives |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        f"| **(a) Model 4 Đơn lẻ (Rigid, th={m4['threshold']})** | {m4_r['precision']:.4f} | {m4_r['recall']:.4f} | {m4_r['f1_score']:.4f} | {m4_r['pr_auc']:.4f} | {m4_r['roc_auc']:.4f} | {m4_r['fp']} |\n"
        f"| **(b) Hợp nhất 4 Mô hình (Rigid, th={fu['threshold']})** | {fu_r['precision']:.4f} | {fu_r['recall']:.4f} | {fu_r['f1_score']:.4f} | {fu_r['pr_auc']:.4f} | {fu_r['roc_auc']:.4f} | {fu_r['fp']} |\n"
        f"| **(a) Model 4 Đơn lẻ (Spatial r=1 ~30km)** | {m4_s['precision']:.4f} | {m4_s['recall']:.4f} | {m4_s['f1_score']:.4f} | {m4_s['pr_auc']:.4f} | {m4_s['roc_auc']:.4f} | {m4_s['spatial_fp']} |\n"
        f"| **(b) Hợp nhất 4 Mô hình (Spatial r=1 ~30km)** | {fu_s['precision']:.4f} | {fu_s['recall']:.4f} | {fu_s['f1_score']:.4f} | {fu_s['pr_auc']:.4f} | {fu_s['roc_auc']:.4f} | {fu_s['spatial_fp']} |\n\n"
        "## 3. Hiệu quả Giảm Báo Động Giả & Đóng Góp Mô Hình (Model Attribution)\n"
        f"- **Tỷ lệ giảm False Positives (Rigid):** `{fpr['rigid_fp_reduction_pct']}%` ({fpr['rigid_fp_model4']} -> {fpr['rigid_fp_fusion']})\n"
        f"- **Tỷ lệ giảm False Positives (Spatial r=1 ~30km):** `{fpr['spatial_fp_reduction_pct']}%` ({fpr['spatial_fp_model4']} -> {fpr['spatial_fp_fusion']})\n"
        f"- **Số dòng ngoài vùng rừng bị Forest Mask phủ quyết (`< 0.20`):** `{fpr['spatial_veto_suppressed_rows']}` (trong đó loại trực tiếp `{fpr['raw_non_forest_thermal_vetoed']}` điểm dị nhiệt phi rừng/công nghiệp)\n"
        f"- **Đóng góp trung bình trên các cảnh báo Test 2025:** Weather=`{attr['attr_weather_risk']}`, Thermal=`{attr['attr_thermal_anom']}`, "
        f"ForestMask=`{attr['attr_forest_mask']}`, Smoke=`{attr['attr_smoke_det']}`\n"
    )
    out_md.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 3 Meta-Fusion & Comparison Report")
    args = parser.parse_args()
    rep = run_multimodal_evaluation()
    print(json.dumps(rep["comparison_test_2025"], indent=2))
