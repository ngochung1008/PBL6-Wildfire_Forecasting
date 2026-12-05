"""Evaluation-Only Summary across all trained production models (01, 02a, 02b, 03, 04).

Strictly NO training. Loads saved *_prod.* checkpoints and evaluates on the
independent Test splits (or extracts exact test confusion counts from saved
Modal GPU metrics JSONs for 01 & 02a).

Outputs:
  - reports/all_models_evaluation_summary.json
  - reports/ALL_MODELS_EVALUATION_SUMMARY.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
OUT_JSON = REPORTS_DIR / "all_models_evaluation_summary.json"
OUT_MD = REPORTS_DIR / "ALL_MODELS_EVALUATION_SUMMARY.md"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc - conf)
    return float(ece)


def full_binary_metrics(
    name: str,
    source: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    extra_notes: str = "",
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "model_branch": name,
        "eval_source": source,
        "test_samples": int(len(y_true)),
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "specificity": round(float(spec), 5),
        "fpr": round(float(fpr), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(compute_ece(y_true, y_prob), 5),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "notes": extra_notes,
    }


def eval_stage_01_from_json() -> dict[str, Any]:
    m = json.loads((PROJECT_ROOT / "models/forest_seg/metrics_prod.json").read_text(encoding="utf-8"))
    pc = m["test_gated"]["per_class"]
    neg_px = int(pc["non_burnable"]["support_px"])
    pos_px = int(pc["dense_forest"]["support_px"]) + int(pc["surface_fuel"]["support_px"])
    fg = m["test_fuel_gate"]
    rec = float(fg["recall"])
    prec = float(fg["precision"])
    tp = int(round(rec * pos_px))
    fn = pos_px - tp
    fp = int(round(tp * (1.0 - prec) / prec))
    tn = neg_px - fp
    spec = tn / neg_px
    fpr = fp / neg_px
    acc = (tp + tn) / (pos_px + neg_px)
    bal_acc = 0.5 * (rec + spec)
    f1 = 2 * prec * rec / (prec + rec)
    return {
        "model_branch": "01_forest_segmentation (Fuel Gate)",
        "eval_source": "Modal GPU Test (69 Sentinel-2 L2A patches, pixel-level)",
        "test_samples": pos_px + neg_px,
        "threshold": float(fg["threshold"]),
        "accuracy": round(acc, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "specificity": round(spec, 5),
        "fpr": round(fpr, 5),
        "f1": round(f1, 5),
        "roc_auc": None,
        "pr_auc": None,
        "brier": None,
        "ece": round(float(m["calibration"]["ece_after"]), 5),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "notes": f"Fuel IoU={fg['iou']:.4f}, mIoU={m['test_gated']['miou']:.4f}",
    }


def eval_stage_02a_from_json() -> dict[str, Any]:
    m = json.loads((PROJECT_ROOT / "models/smoke_det/metrics_smoke_prod.json").read_text(encoding="utf-8"))
    sp = m["convnext_balanced_splits"]["test"]
    pos_n = int(sp["1"])
    neg_n = int(sp["0"])
    cm = m["convnext_test_metrics"]
    rec = float(cm["smoke_recall"])
    fpr = float(cm["hard_negative_false_alarm_rate"])
    tp = int(round(rec * pos_n))
    fn = pos_n - tp
    fp = int(round(fpr * neg_n))
    tn = neg_n - fp
    spec = tn / neg_n
    bal_acc = 0.5 * (rec + spec)
    return {
        "model_branch": "02a_smoke_detection (YOLO11s + ConvNeXt)",
        "eval_source": "Modal GPU Test (716 ROI crops / 526 images)",
        "test_samples": pos_n + neg_n,
        "threshold": float(m["calibration"]["smoke_threshold"]),
        "accuracy": round(float(cm["accuracy"]), 5),
        "balanced_accuracy": round(bal_acc, 5),
        "precision": round(float(cm["smoke_precision"]), 5),
        "recall": round(rec, 5),
        "specificity": round(spec, 5),
        "fpr": round(fpr, 5),
        "f1": round(float(cm["f1"]), 5),
        "roc_auc": None,
        "pr_auc": None,
        "brier": None,
        "ece": round(float(m["calibration"]["ece_after"]), 5),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "notes": f"YOLO mAP50={m['yolo_metrics']['map50']:.4f}",
    }


def _predict_02b_branch(branch: dict[str, Any], df_test: pd.DataFrame) -> np.ndarray:
    X = df_test[branch["feature_cols"]].astype(np.float32)
    p_raw = 0.5 * branch["lgb"].predict_proba(X)[:, 1] + 0.5 * branch["second_model"].predict_proba(X)[:, 1]
    ctype = branch["calibrator_type"]
    cal = branch["calibrator"]
    if ctype == "isotonic":
        return np.clip(cal.predict(p_raw), 0.0, 1.0)
    if ctype == "platt":
        lp = logit(np.clip(p_raw, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
        return np.clip(cal.predict_proba(lp)[:, 1], 0.0, 1.0)
    return np.clip(p_raw, 0.0, 1.0)


def eval_stage_02b() -> list[dict[str, Any]]:
    bundle = joblib.load(PROJECT_ROOT / "models/smoke_sensor/smoke_sensor_prod.joblib")

    iot_df = pd.read_parquet(PROJECT_ROOT / "data/02b_smoke_sensor_aerosol/processed/iot_features.parquet")
    iot_test = iot_df.loc[iot_df["split"] == "test"].reset_index(drop=True)
    p_iot = _predict_02b_branch(bundle["iot_branch"], iot_test)
    m_iot = full_binary_metrics(
        "02b_smoke_sensor (IoT Branch)",
        "Local CPU Test (split == 'test')",
        iot_test["Fire Alarm"].to_numpy(dtype=np.int32),
        p_iot,
        float(bundle["iot_branch"]["threshold"]),
        f"calibrator={bundle['iot_branch']['calibrator_type']}",
    )

    sat_df = pd.read_parquet(PROJECT_ROOT / "data/02b_smoke_sensor_aerosol/processed/satellite_aerosol_features.parquet")
    sat_test = sat_df.loc[sat_df["split"] == "test"].reset_index(drop=True)
    p_sat = _predict_02b_branch(bundle["sat_branch"], sat_test)
    m_sat = full_binary_metrics(
        "02b_smoke_sensor (Satellite Aerosol)",
        "Local CPU Test (split == 'test')",
        sat_test["smoke_aerosol_label"].to_numpy(dtype=np.int32),
        p_sat,
        float(bundle["sat_branch"]["threshold"]),
        f"calibrator={bundle['sat_branch']['calibrator_type']}",
    )
    return [m_iot, m_sat]


def eval_stage_03() -> dict[str, Any]:
    bundle = joblib.load(PROJECT_ROOT / "models/thermal_fire/thermal_detector_prod.joblib")
    df = pd.read_parquet(PROJECT_ROOT / "data/03_thermal_fire_detection/processed/thermal_grid_features.parquet")
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(bundle["ecoregion_map"]).fillna(-1).astype(np.float32)
    test_df = df.loc[df["year"] >= 2025].reset_index(drop=True)
    X_test = test_df[bundle["feature_cols"]].astype(np.float32)
    y_test = test_df["verified_wildfire_ignition"].to_numpy(dtype=np.int32)

    if "cat_model" in bundle and "ensemble_weights" in bundle:
        ew = bundle["ensemble_weights"]
        p_raw = (
            float(ew["lgbm"]) * bundle["lgbm_model"].predict_proba(X_test)[:, 1]
            + float(ew["xgb"]) * bundle["xgb_model"].predict_proba(X_test)[:, 1]
            + float(ew["catboost"]) * bundle["cat_model"].predict_proba(X_test)[:, 1]
        )
        w_note = f"LGB={ew['lgbm']}/XGB={ew['xgb']}/CAT={ew['catboost']}"
    else:
        w = float(bundle["lgbm_weight"])
        p_raw = w * bundle["lgbm_model"].predict_proba(X_test)[:, 1] + (1.0 - w) * bundle["xgb_model"].predict_proba(X_test)[:, 1]
        w_note = f"lgbm_w={w}"

    cal = bundle["calibrator"]
    ctype = bundle["calibrator_type"]
    if ctype == "isotonic" and cal is not None:
        p_cal = np.clip(cal.predict(p_raw), 0.0, 1.0)
    elif ctype == "platt" and cal is not None:
        p_cal = np.clip(cal.predict_proba(p_raw.reshape(-1, 1))[:, 1], 0.0, 1.0)
    else:
        p_cal = np.clip(p_raw, 0.0, 1.0)

    return full_binary_metrics(
        "03_thermal_fire_detection (MODIS/VIIRS Independent GT)",
        "Local CPU Test (year >= 2025, all rows)",
        y_test,
        p_cal,
        float(bundle["decision_threshold"]),
        f"calibrator={ctype}, {w_note}",
    )


def eval_stage_04() -> list[dict[str, Any]]:
    bundle = joblib.load(PROJECT_ROOT / "models/weather_risk/weather_forecaster_prod.joblib")
    df = pd.read_parquet(PROJECT_ROOT / "data/04_weather_risk_forecasting/processed/weather_forecast_grid_features.parquet")
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(bundle["ecoregion_map"]).fillna(-1).astype(np.float32)
    test_df = df.loc[df["year"] >= 2025].reset_index(drop=True)
    X_test = test_df[bundle["feature_cols"]].astype(np.float32)

    results = []
    for h_name, t_col in [("24h", "target_fire_24h"), ("48h", "target_fire_48h"), ("72h", "target_fire_72h")]:
        hb = bundle["horizons"][h_name]
        if "cat_model" in hb and "ensemble_weights" in hb:
            ew = hb["ensemble_weights"]
            p_raw = (
                float(ew["lgbm"]) * hb["lgbm_model"].predict_proba(X_test)[:, 1]
                + float(ew["xgb"]) * hb["xgb_model"].predict_proba(X_test)[:, 1]
                + float(ew["catboost"]) * hb["cat_model"].predict_proba(X_test)[:, 1]
            )
            w_note = f"LGB={ew['lgbm']}/XGB={ew['xgb']}/CAT={ew['catboost']}"
        else:
            w = float(hb["lgbm_weight"])
            p_raw = w * hb["lgbm_model"].predict_proba(X_test)[:, 1] + (1.0 - w) * hb["xgb_model"].predict_proba(X_test)[:, 1]
            w_note = f"lgbm_w={w}"
        p_cal = np.clip(hb["calibrator"].predict(p_raw), 0.0, 1.0)
        y_test = test_df[t_col].to_numpy(dtype=np.int32)
        th = float(hb.get("optimal_threshold", 0.21))
        results.append(
            full_binary_metrics(
                f"04_weather_risk ({h_name} Horizon, 3-Model Ensemble)",
                "Local CPU Test (year >= 2025)",
                y_test,
                p_cal,
                th,
                f"calibrator=isotonic, {w_note}",
            )
        )
    return results


def _fmt(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def main() -> None:
    print("[Eval] Running evaluation-only summary across all stages (01, 02a, 02b, 03, 04)...")
    rows: list[dict[str, Any]] = [
        eval_stage_01_from_json(),
        eval_stage_02a_from_json(),
        *eval_stage_02b(),
        eval_stage_03(),
        *eval_stage_04(),
    ]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fusion_metrics_path = PROJECT_ROOT / "models/fusion/metrics_fusion_prod.json"
    fusion_m = json.loads(fusion_metrics_path.read_text(encoding="utf-8")) if fusion_metrics_path.exists() else {}
    OUT_JSON.write_text(
        json.dumps({"models": rows, "stage_05_multimodal_fusion": fusion_m}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_lines = [
        "# Tổng hợp Đánh giá Độc lập Tất cả Mô hình (`01`, `02a`, `02b`, `03`, `04`, `05`)",
        "",
        "Báo cáo **Evaluation-Only** (100% Pure Real Data, Zero Simulation) trên tập Test độc lập của từng nhánh và chuẩn tác chiến Kiểm lâm của Nhánh `05_multimodal_fusion`.",
        "",
        "## 1. Bảng Chỉ số Chính Các Nhánh Thành phần (`01`, `02a`, `02b`, `03`, `04`)",
        "",
        "| Nhánh Mô hình | Tập Test (N) | Ngưỡng | Accuracy | Bal. Acc | Precision | Recall | Specificity | FPR | F1-Score | ROC-AUC | PR-AUC | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        md_lines.append(
            f"| {r['model_branch']} | {r['test_samples']:,} | {r['threshold']} | "
            f"{_fmt(r['accuracy'])} | {_fmt(r['balanced_accuracy'])} | {_fmt(r['precision'])} | "
            f"{_fmt(r['recall'])} | {_fmt(r['specificity'])} | {_fmt(r['fpr'])} | "
            f"{_fmt(r['f1'])} | {_fmt(r['roc_auc'])} | {_fmt(r['pr_auc'])} | "
            f"{_fmt(r['brier'])} | {_fmt(r['ece'], 5)} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Ma trận Nhầm lẫn (Confusion Matrix tại ngưỡng tối ưu)",
            "",
            "| Nhánh Mô hình | TP | FP | TN | FN | Ghi chú |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in rows:
        cm = r["confusion_matrix"]
        md_lines.append(
            f"| {r['model_branch']} | {cm['TP']:,} | {cm['FP']:,} | {cm['TN']:,} | {cm['FN']:,} | {r['notes']} |"
        )

    if fusion_m:
        md_lines.extend(
            [
                "",
                "## 3. Đánh giá Chuẩn Tác chiến Kiểm lâm — Nhánh `05_multimodal_fusion` (100% Dữ liệu Thật, `Test 2025 H2–2026`, `N = 230,460`)",
                "",
                "| Kênh & Hệ quy chiếu Đánh giá | Recall | Precision | False-Alert (`1-P`) | **F1-Score** | ROC-AUC | PR-AUC | Cảnh báo TB/ngày |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        chA = fusion_m.get("channel_A_active_wildfire", {})
        if chA:
            c_all = chA.get("test_metrics_ecoregion_tuned", {})
            c_cln = chA.get("test_metrics_clean_ecoregion_tuned", {})
            ev_all = chA.get("operational_event_window_all_460", {}).get("event_window_3x3_pm24h", {})
            ev_for = chA.get("operational_event_window_forested_ge_030", {}).get("event_window_3x3_pm24h", {})
            md_lines.append(
                f"| **Kênh A — Cell-Level (Tập Đầy đủ, Uncertain=0)** | {c_all.get('recall',0)*100:.2f}% | {c_all.get('precision',0)*100:.2f}% | {c_all.get('false_alert_share',0)*100:.2f}% | **{c_all.get('f1',0)*100:.2f}%** | {c_all.get('roc_auc',0):.4f} | {c_all.get('pr_auc',0):.4f} | — |"
            )
            md_lines.append(
                f"| **Kênh A — Cell-Level (PU-Clean, loại Uncertain=-1)** | {c_cln.get('recall',0)*100:.2f}% | {c_cln.get('precision',0)*100:.2f}% | {c_cln.get('false_alert_share',0)*100:.2f}% | **{c_cln.get('f1',0)*100:.2f}%** | {c_cln.get('roc_auc',0):.4f} | {c_cln.get('pr_auc',0):.4f} | — |"
            )
            md_lines.append(
                f"| **Kênh A — Event-Window 3×3 / ±24h (Toàn 460 ô, PU-Clean)** | {ev_all.get('event_recall',0)*100:.2f}% | {ev_all.get('event_precision',0)*100:.2f}% | {ev_all.get('event_false_alert_share',0)*100:.2f}% | **{ev_all.get('event_f1',0)*100:.2f}%** | — | — | {ev_all.get('avg_daily_alerts',0)} ô/ngày |"
            )
            md_lines.append(
                f"| **Kênh A — Event-Window 3×3 / ±24h (Vùng Rừng >= 0.30)** | {ev_for.get('event_recall',0)*100:.2f}% | {ev_for.get('event_precision',0)*100:.2f}% | {ev_for.get('event_false_alert_share',0)*100:.2f}% | **{ev_for.get('event_f1',0)*100:.2f}%** | — | — | {ev_for.get('avg_daily_alerts',0)} ô/ngày |"
            )
        for h_name in ("24h", "48h", "72h"):
            hb = fusion_m.get("channel_B_forecast_risk", {}).get(h_name, {})
            if hb:
                cm = hb.get("test_metrics_ecoregion_tuned", {})
                ev_all = hb.get("operational_event_window_all_460", {}).get("event_window_3x3_pm24h", {})
                ev_for = hb.get("operational_event_window_forested_ge_030", {}).get("event_window_3x3_pm24h", {})
                md_lines.append(
                    f"| **Kênh B +{h_name} — Cell-Level (Toàn 460 ô)** | {cm.get('recall',0)*100:.2f}% | {cm.get('precision',0)*100:.2f}% | {cm.get('false_alert_share',0)*100:.2f}% | **{cm.get('f1',0)*100:.2f}%** | {cm.get('roc_auc',0):.4f} | {cm.get('pr_auc',0):.4f} | — |"
                )
                md_lines.append(
                    f"| **Kênh B +{h_name} — Event-Window 3×3 / ±24h (Toàn 460 ô)** | {ev_all.get('event_recall',0)*100:.2f}% | {ev_all.get('event_precision',0)*100:.2f}% | {ev_all.get('event_false_alert_share',0)*100:.2f}% | **{ev_all.get('event_f1',0)*100:.2f}%** | — | — | {ev_all.get('avg_daily_alerts',0)} ô/ngày |"
                )
                md_lines.append(
                    f"| **Kênh B +{h_name} — Event-Window 3×3 / ±24h (Vùng Rừng >= 0.30)** | {ev_for.get('event_recall',0)*100:.2f}% | {ev_for.get('event_precision',0)*100:.2f}% | {ev_for.get('event_false_alert_share',0)*100:.2f}% | **{ev_for.get('event_f1',0)*100:.2f}%** | — | — | {ev_for.get('avg_daily_alerts',0)} ô/ngày |"
                )

    md_text = "\n".join(md_lines) + "\n"
    OUT_MD.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"Saved JSON -> {OUT_JSON}")
    print(f"Saved Markdown -> {OUT_MD}")


if __name__ == "__main__":
    main()
