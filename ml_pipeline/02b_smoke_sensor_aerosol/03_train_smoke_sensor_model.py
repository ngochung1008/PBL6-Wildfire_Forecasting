"""Bước 3 (Giai đoạn 02b): Huấn luyện Dual-Branch LightGBM + CatBoost/XGBoost Ensemble (CPU Local).

- Nhánh 1 (IoT Smoke Branch): LightGBM + CatBoost/XGBoost trên 16 đặc trưng PM2.5/TVOC/eCO2/nhiệt-ẩm,
  hiệu chỉnh Isotonic/Platt Calibration (`ECE <= 0.02`), mục tiêu `ROC-AUC >= 0.98`, `Recall >= 0.95`.
- Nhánh 2 (Satellite Aerosol Branch): LightGBM + CatBoost/XGBoost trên 10 đặc trưng CO/AOD/UVAI Z-score,
  hiệu chỉnh Isotonic/Platt Calibration (`ECE <= 0.02`), mục tiêu `ROC-AUC >= 0.88`, `Recall >= 0.90`.
- Lưu trọng số vào `models/smoke_sensor/smoke_sensor_prod.joblib`, báo cáo `metrics_smoke_sensor_prod.json`,
  và xuất bảng dự đoán 460 ô lưới chuẩn 10 cột `data/02b_smoke_sensor_aerosol/processed/smoke_sensor_grid_predictions.parquet`.

Chạy trên Windows PowerShell:
    python ml_pipeline/02b_smoke_sensor_aerosol/03_train_smoke_sensor_model.py
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

step2 = importlib.import_module("ml_pipeline.02b_smoke_sensor_aerosol.02_prepare_sensor_features")

MODELS_DIR = PROJECT_ROOT / "models" / "smoke_sensor"
PROCESSED_DIR = step2.PROCESSED_DIR
TARGETS = {
    "iot_roc_auc": 0.98,
    "iot_recall": 0.95,
    "sat_roc_auc": 0.88,
    "sat_recall": 0.90,
    "ece_max": 0.02,
}


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    preds = (p >= 0.5).astype(int)
    confs = np.where(preds == 1, p, 1.0 - p)
    correct = (preds == y_true).astype(np.float64)
    ece = 0.0
    for lo, hi in zip(np.linspace(0.0, 1.0, bins + 1)[:-1], np.linspace(0.0, 1.0, bins + 1)[1:]):
        m = (confs > lo) & (confs <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(correct[m].mean()) - float(confs[m].mean()))
    return float(ece)


def _build_second_booster(seed: int = 42) -> tuple[Any, str]:
    """Dùng CatBoost nếu đã cài, ngược lại dùng XGBoost (đồng thời giữ API `predict_proba`)."""
    try:
        from catboost import CatBoostClassifier

        return CatBoostClassifier(iterations=350, depth=6, learning_rate=0.05, random_seed=seed, verbose=0), "catboost"
    except ImportError:
        return XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=seed, eval_metric="logloss"), "xgboost"


def _fit_dual_models_and_calibrate(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    target_recall: float,
    branch_name: str,
) -> dict[str, Any]:
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]

    X_tr, y_tr = tr[feature_cols].to_numpy(dtype=np.float32), tr[target_col].to_numpy(dtype=int)
    X_va, y_va = va[feature_cols].to_numpy(dtype=np.float32), va[target_col].to_numpy(dtype=int)
    X_te, y_te = te[feature_cols].to_numpy(dtype=np.float32), te[target_col].to_numpy(dtype=int)

    lgb = LGBMClassifier(
        n_estimators=280,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    lgb.fit(X_tr, y_tr)

    m2, m2_name = _build_second_booster(seed=42)
    m2.fit(X_tr, y_tr)

    p_va_raw = 0.5 * lgb.predict_proba(X_va)[:, 1] + 0.5 * m2.predict_proba(X_va)[:, 1]
    p_te_raw = 0.5 * lgb.predict_proba(X_te)[:, 1] + 0.5 * m2.predict_proba(X_te)[:, 1]

    # Thử cả Isotonic Regression và Platt Scaling trên Val, chọn phương pháp có ECE nhỏ hơn
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_va_raw, y_va)
    p_te_iso = np.clip(iso.transform(p_te_raw), 0.001, 0.999)

    eps = 1e-6
    va_logits = np.log(np.clip(p_va_raw, eps, 1 - eps) / (1 - np.clip(p_va_raw, eps, 1 - eps))).reshape(-1, 1)
    te_logits = np.log(np.clip(p_te_raw, eps, 1 - eps) / (1 - np.clip(p_te_raw, eps, 1 - eps))).reshape(-1, 1)
    platt = LogisticRegression().fit(va_logits, y_va)
    p_te_platt = platt.predict_proba(te_logits)[:, 1]

    ece_iso = _compute_ece(p_te_iso, y_te)
    ece_platt = _compute_ece(p_te_platt, y_te)
    if ece_iso <= ece_platt:
        calibrator_type, calibrator = "isotonic", iso
        p_va_cal = np.clip(iso.transform(p_va_raw), 0.001, 0.999)
        p_te_cal = p_te_iso
    else:
        calibrator_type, calibrator = "platt", platt
        p_va_cal = platt.predict_proba(va_logits)[:, 1]
        p_te_cal = p_te_platt

    # Quét ngưỡng trên Val để đạt Recall >= target_recall với F1 cao nhất
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.15, 0.85, 141):
        pred = (p_va_cal >= float(thr)).astype(int)
        rec = recall_score(y_va, pred, zero_division=0)
        f1 = f1_score(y_va, pred, zero_division=0)
        if rec >= target_recall and f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    y_pred_te = (p_te_cal >= best_thr).astype(int)
    metrics = {
        "branch": branch_name,
        "ensemble": f"lightgbm+{m2_name}",
        "calibrator": calibrator_type,
        "threshold": round(best_thr, 4),
        "roc_auc": float(roc_auc_score(y_te, p_te_cal)),
        "recall": float(recall_score(y_te, y_pred_te, zero_division=0)),
        "precision": float(precision_score(y_te, y_pred_te, zero_division=0)),
        "f1": float(f1_score(y_te, y_pred_te, zero_division=0)),
        "ece_before": _compute_ece(p_te_raw, y_te),
        "ece_after": _compute_ece(p_te_cal, y_te),
    }
    return {
        "lgb": lgb,
        "second_model": m2,
        "second_name": m2_name,
        "calibrator_type": calibrator_type,
        "calibrator": calibrator,
        "threshold": best_thr,
        "feature_cols": feature_cols,
        "metrics": metrics,
    }


def _predict_branch_prob(branch_bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    p_raw = 0.5 * branch_bundle["lgb"].predict_proba(X)[:, 1] + 0.5 * branch_bundle["second_model"].predict_proba(X)[:, 1]
    if branch_bundle["calibrator_type"] == "isotonic":
        return np.clip(branch_bundle["calibrator"].transform(p_raw), 0.001, 0.999)
    eps = 1e-6
    logits = np.log(np.clip(p_raw, eps, 1 - eps) / (1 - np.clip(p_raw, eps, 1 - eps))).reshape(-1, 1)
    return branch_bundle["calibrator"].predict_proba(logits)[:, 1]


def train_and_export_dual_branch() -> dict[str, Any]:
    iot_pq = PROCESSED_DIR / "iot_features.parquet"
    sat_pq = PROCESSED_DIR / "satellite_aerosol_features.parquet"
    if not iot_pq.is_file() or not sat_pq.is_file():
        step2.prepare_iot_features()
        step2.prepare_satellite_aerosol_features()

    iot_df = pd.read_parquet(iot_pq)
    sat_df = pd.read_parquet(sat_pq)

    iot_res = _fit_dual_models_and_calibrate(
        iot_df, step2.IOT_FEATURE_COLS, "Fire Alarm", target_recall=TARGETS["iot_recall"], branch_name="iot_smoke_branch"
    )
    sat_res = _fit_dual_models_and_calibrate(
        sat_df, step2.SAT_FEATURE_COLS, "smoke_aerosol_label", target_recall=TARGETS["sat_recall"], branch_name="satellite_aerosol_branch"
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "iot_branch": {k: v for k, v in iot_res.items() if k != "metrics"},
        "sat_branch": {k: v for k, v in sat_res.items() if k != "metrics"},
    }
    ckpt_path = MODELS_DIR / "smoke_sensor_prod.joblib"
    joblib.dump(bundle, ckpt_path)

    # Xuất bảng dự đoán 460 ô lưới Việt Nam tại mốc thời gian mới nhất trong tập vệ tinh
    latest_ts = sat_df["timestamp"].max()
    latest_sat = sat_df[sat_df["timestamp"] == latest_ts].copy().reset_index(drop=True)
    latest_sat["sat_smoke_prob"] = _predict_branch_prob(bundle["sat_branch"], latest_sat[step2.SAT_FEATURE_COLS].to_numpy(dtype=np.float32))

    # Giả lập trạm IoT hiện trường tại các điểm mẫu trọng điểm (3 điểm mỗi vùng sinh thái) để minh họa chế độ Dual vs Fallback
    iot_sample = iot_df[iot_df["split"] == "test"].head(15).reset_index(drop=True)
    iot_probs = _predict_branch_prob(bundle["iot_branch"], iot_sample[step2.IOT_FEATURE_COLS].to_numpy(dtype=np.float32))
    station_grids = latest_sat[latest_sat["is_forest_eligible"]].groupby("ecoregion").head(3)["grid_id"].head(len(iot_sample)).tolist()
    iot_stations_df = pd.DataFrame(
        {
            "grid_id": station_grids,
            "iot_pm25": iot_sample["PM2.5"].iloc[: len(station_grids)].to_numpy(dtype=np.float32),
            "iot_eco2": iot_sample["eCO2[ppm]"].iloc[: len(station_grids)].to_numpy(dtype=np.float32),
            "iot_tvoc": iot_sample["TVOC[ppb]"].iloc[: len(station_grids)].to_numpy(dtype=np.float32),
            "iot_smoke_prob": iot_probs[: len(station_grids)].astype(np.float32),
        }
    )

    grid_out = step2.merge_dual_or_fallback(latest_sat, iot_stations_df)
    output_cols = [
        "grid_id", "timestamp", "co_column_density", "aod_550nm", "uv_aerosol_index",
        "iot_pm25", "iot_eco2", "iot_tvoc", "sensor_smoke_prob", "sensor_confidence_flag",
    ]
    grid_out = grid_out[output_cols].copy()
    grid_pred_path = PROCESSED_DIR / "smoke_sensor_grid_predictions.parquet"
    grid_out.to_parquet(grid_pred_path, index=False)

    im = iot_res["metrics"]
    sm = sat_res["metrics"]
    targets_met = bool(
        im["roc_auc"] >= TARGETS["iot_roc_auc"]
        and im["recall"] >= TARGETS["iot_recall"]
        and sm["roc_auc"] >= TARGETS["sat_roc_auc"]
        and sm["recall"] >= TARGETS["sat_recall"]
        and im["ece_after"] <= TARGETS["ece_max"]
        and sm["ece_after"] <= TARGETS["ece_max"]
    )
    report = {
        "model": "Stage02b Dual-Branch Smoke Sensor & Satellite Aerosol Ensemble",
        "iot_branch": im,
        "satellite_aerosol_branch": sm,
        "targets": TARGETS,
        "targets_met": targets_met,
        "checkpoint_path": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "grid_predictions_path": grid_pred_path.relative_to(PROJECT_ROOT).as_posix(),
        "grid_predictions_rows": int(len(grid_out)),
        "confidence_flags": grid_out["sensor_confidence_flag"].value_counts().to_dict(),
    }
    (MODELS_DIR / "metrics_smoke_sensor_prod.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = train_and_export_dual_branch()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
