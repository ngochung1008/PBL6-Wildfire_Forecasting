"""Step 3 (Upgraded Zero-Cheating): Train 3-Model Ensemble (LightGBM + XGBoost + CatBoost)
with Isotonic Calibration on independent `gt_real_fire` labels (excluding Uncertain=-1 during training).

Temporal Split (anti-leakage):
  - Train: 2000-2022 (excluding gt_real_fire == -1)
  - Val:   2023-2024 (excluding gt_real_fire == -1)
  - Test:  2025-2026 (reported on BOTH clean labeled Test AND full natural Test)

Outputs:
  - models/thermal_fire/thermal_detector_prod.joblib
  - models/thermal_fire/metrics_thermal_prod.json
  - data/03_thermal_fire_detection/processed/thermal_grid_predictions.parquet
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_STAGE_DIR = PROJECT_ROOT / "data" / "03_thermal_fire_detection"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"
FEATURES_PATH = PROCESSED_DIR / "thermal_grid_features.parquet"
FOREST_GRID_PATH = (
    PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
)

MODEL_DIR = PROJECT_ROOT / "models" / "thermal_fire"
MODEL_OUT_PATH = MODEL_DIR / "thermal_detector_prod.joblib"
METRICS_OUT_PATH = MODEL_DIR / "metrics_thermal_prod.json"
PRED_OUT_PATH = PROCESSED_DIR / "thermal_grid_predictions.parquet"

NUMERIC_FEATURE_COLS = [
    "hotspot_count",
    "frp_max",
    "frp_sum",
    "frp_mean",
    "t4_max",
    "t4_mean",
    "t5_mean",
    "delta_t_max",
    "delta_t_mean",
    "norm_thermal_ratio_max",
    "night_fire_ratio",
    "viirs_ratio",
    "conf_mean",
    "conf_max",
    "unique_sensors",
    "unique_acq_slots",
    "treecover2000_mean",
    "prev_1d_hotspots",
    "prev_2d_hotspots",
    "prev_3d_hotspots",
    "prev_7d_active_days",
    "prev_14d_active_days",
    "persistence_24h",
    "persistence_72h",
    "persistence_hours",
    "neighbor_fire_count_3x3",
    "neighbor_active_cells_3x3",
    "forest_ratio",
    "surface_fuel_ratio",
    "fuel_ratio",
    "fuel_prob_mean",
    "grid_lat",
    "grid_lon",
    "month",
    "sin_doy",
    "cos_doy",
]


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


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(prec, 5),
        "false_alert_share": round(1.0 - prec, 5),
        "specificity": round(float(spec), 5),
        "fpr": round(float(fpr), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(compute_ece(y_true, y_prob), 5),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def alert_level_from_prob(prob: float) -> str:
    if prob >= 0.70:
        return "critical"
    if prob >= 0.45:
        return "high"
    if prob >= 0.20:
        return "watch"
    return "normal"


def main() -> None:
    print("[Step 3] Loading upgraded thermal_grid_features.parquet...")
    df = pd.read_parquet(FEATURES_PATH)

    eco_categories = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {name: idx for idx, name in enumerate(eco_categories)}
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)
    feature_cols = NUMERIC_FEATURE_COLS + ["ecoregion_id"]

    # Exclude Uncertain (-1) strictly from Train & Val gradient updates
    train_mask = (df["year"] <= 2022) & (df["gt_real_fire"] != -1)
    val_mask = (df["year"] >= 2023) & (df["year"] <= 2024) & (df["gt_real_fire"] != -1)
    test_clean_mask = (df["year"] >= 2025) & (df["gt_real_fire"] != -1)
    test_all_mask = df["year"] >= 2025

    X_train = df.loc[train_mask, feature_cols].astype(np.float32)
    y_train = df.loc[train_mask, "gt_real_fire"].to_numpy(dtype=np.int32)
    X_val = df.loc[val_mask, feature_cols].astype(np.float32)
    y_val = df.loc[val_mask, "gt_real_fire"].to_numpy(dtype=np.int32)
    X_test_clean = df.loc[test_clean_mask, feature_cols].astype(np.float32)
    y_test_clean = df.loc[test_clean_mask, "gt_real_fire"].to_numpy(dtype=np.int32)
    X_test_all = df.loc[test_all_mask, feature_cols].astype(np.float32)
    y_test_all = df.loc[test_all_mask, "verified_wildfire_ignition"].to_numpy(dtype=np.int32)

    print(
        f"  Temporal Split -> Train(2000-2022 clean): {len(X_train):,} (pos={y_train.mean():.3f}) | "
        f"Val(2023-2024 clean): {len(X_val):,} (pos={y_val.mean():.3f}) | "
        f"Test clean: {len(X_test_clean):,} | Test all: {len(X_test_all):,}"
    )

    print("[Step 3] Training 3-Model Ensemble (LightGBM + XGBoost + CatBoost)...")
    lgbm_model = lgb.LGBMClassifier(
        n_estimators=800,
        learning_rate=0.04,
        num_leaves=63,
        colsample_bytree=0.80,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=2.5,
        min_child_samples=50,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    xgb_model = xgb.XGBClassifier(
        n_estimators=800,
        learning_rate=0.04,
        max_depth=7,
        colsample_bytree=0.80,
        subsample=0.80,
        reg_alpha=1.0,
        reg_lambda=2.5,
        min_child_weight=15,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    cat_model = CatBoostClassifier(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=4.0,
        eval_metric="Logloss",
        random_seed=42,
        thread_count=-1,
        verbose=False,
    )
    cat_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)

    p_val_lgb = lgbm_model.predict_proba(X_val)[:, 1]
    p_val_xgb = xgb_model.predict_proba(X_val)[:, 1]
    p_val_cat = cat_model.predict_proba(X_val)[:, 1]

    # Grid search optimal ensemble weights on Val PR-AUC + ROC-AUC
    best_weights = (0.35, 0.35, 0.30)
    best_score = -1.0
    for w_l in (0.25, 0.35, 0.45):
        for w_x in (0.25, 0.35, 0.45):
            w_c = round(1.0 - w_l - w_x, 2)
            if w_c < 0.15 or w_c > 0.50:
                continue
            p_b = w_l * p_val_lgb + w_x * p_val_xgb + w_c * p_val_cat
            sc = 0.5 * roc_auc_score(y_val, p_b) + 0.5 * average_precision_score(y_val, p_b)
            if sc > best_score:
                best_score = sc
                best_weights = (w_l, w_x, w_c)

    w_l, w_x, w_c = best_weights
    p_val_raw = w_l * p_val_lgb + w_x * p_val_xgb + w_c * p_val_cat

    def _blend_pred(X_in: pd.DataFrame) -> np.ndarray:
        return (
            w_l * lgbm_model.predict_proba(X_in)[:, 1]
            + w_x * xgb_model.predict_proba(X_in)[:, 1]
            + w_c * cat_model.predict_proba(X_in)[:, 1]
        )

    p_test_clean_raw = _blend_pred(X_test_clean)
    p_test_all_raw = _blend_pred(X_test_all)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_val_raw, y_val)
    p_val_cal = np.clip(iso.predict(p_val_raw), 0.0, 1.0)
    p_test_clean_cal = np.clip(iso.predict(p_test_clean_raw), 0.0, 1.0)
    p_test_all_cal = np.clip(iso.predict(p_test_all_raw), 0.0, 1.0)

    # Optimize F1 threshold on Val (clean)
    best_thresh = 0.40
    best_f1 = -1.0
    for th in np.linspace(0.20, 0.70, 51):
        f1_v = f1_score(y_val, (p_val_cal >= th).astype(np.int32), zero_division=0)
        if f1_v > best_f1:
            best_f1 = f1_v
            best_thresh = float(round(th, 4))

    val_cal_m = evaluate_predictions(y_val, p_val_cal, best_thresh)
    test_clean_m = evaluate_predictions(y_test_clean, p_test_clean_cal, best_thresh)
    test_all_m = evaluate_predictions(y_test_all, p_test_all_cal, best_thresh)

    print(
        f"  Weights (LGB/XGB/CAT)={best_weights} | th={best_thresh}\n"
        f"  Test Clean (excl Uncertain=-1): ROC-AUC={test_clean_m['roc_auc']:.4f} | PR-AUC={test_clean_m['pr_auc']:.4f} | "
        f"Recall={test_clean_m['recall']:.4f} | Precision={test_clean_m['precision']:.4f} | F1={test_clean_m['f1']:.4f} | ECE={test_clean_m['ece']:.5f}\n"
        f"  Test ALL (incl Uncertain as 0): ROC-AUC={test_all_m['roc_auc']:.4f} | PR-AUC={test_all_m['pr_auc']:.4f} | "
        f"Recall={test_all_m['recall']:.4f} | Precision={test_all_m['precision']:.4f} | F1={test_all_m['f1']:.4f}"
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "lgbm_model": lgbm_model,
        "xgb_model": xgb_model,
        "cat_model": cat_model,
        "ensemble_weights": {"lgbm": w_l, "xgb": w_x, "catboost": w_c},
        "lgbm_weight": w_l,
        "calibrator": iso,
        "calibrator_type": "isotonic",
        "feature_cols": feature_cols,
        "ecoregion_map": eco_map,
        "decision_threshold": best_thresh,
        "alert_thresholds": {"watch": 0.20, "high": 0.45, "critical": 0.70},
        "label_design": "independent_gt_real_fire_zero_circularity",
    }
    joblib.dump(bundle, MODEL_OUT_PATH, compress=3)

    lgb_imp = lgbm_model.feature_importances_ / (lgbm_model.feature_importances_.sum() + 1e-9)
    xgb_imp = xgb_model.feature_importances_ / (xgb_model.feature_importances_.sum() + 1e-9)
    cat_imp = cat_model.get_feature_importance()
    cat_imp = cat_imp / (cat_imp.sum() + 1e-9)
    blend_imp = w_l * lgb_imp + w_x * xgb_imp + w_c * cat_imp
    top_features = [
        {"feature": col, "importance": round(float(val), 5)}
        for col, val in sorted(zip(feature_cols, blend_imp), key=lambda x: x[1], reverse=True)[:12]
    ]

    metrics_payload = {
        "stage": "03_thermal_fire_detection",
        "model_family": "LightGBM + XGBoost + CatBoost Ensemble (Zero-Circularity Labels)",
        "calibrator": "isotonic",
        "ensemble_weights": {"lgbm": w_l, "xgb": w_x, "catboost": w_c},
        "decision_threshold": best_thresh,
        "feature_count": len(feature_cols),
        "splits": {
            "train_2000_2022_clean": int(len(X_train)),
            "val_2023_2024_clean": int(len(X_val)),
            "test_2025_2026_clean": int(len(X_test_clean)),
            "test_2025_2026_all": int(len(X_test_all)),
        },
        "val_calibrated": val_cal_m,
        "test_calibrated_clean": test_clean_m,
        "test_calibrated_all": test_all_m,
        "top_features": top_features,
    }
    METRICS_OUT_PATH.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export latest 460-cell prediction table
    forest_df = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"])
    latest_rows = df.sort_values("date").groupby("grid_id", as_index=False).last()
    latest_probs = np.clip(iso.predict(_blend_pred(latest_rows[feature_cols].astype(np.float32))), 0.0, 1.0)
    latest_rows["thermal_fire_prob"] = np.round(latest_probs, 5).astype(np.float32)
    latest_rows["timestamp"] = pd.to_datetime(latest_rows["date"]).dt.strftime("%Y-%m-%dT00:00:00Z")

    pred_out = forest_df.merge(
        latest_rows[["grid_id", "timestamp", "thermal_fire_prob", "frp_max", "persistence_hours"]],
        on="grid_id",
        how="left",
    )
    pred_out["thermal_fire_prob"] = pred_out["thermal_fire_prob"].fillna(0.0).astype(np.float32)
    pred_out["frp_max"] = pred_out["frp_max"].fillna(0.0).astype(np.float32)
    pred_out["persistence_hours"] = pred_out["persistence_hours"].fillna(0.0).astype(np.float32)
    pred_out["timestamp"] = pred_out["timestamp"].fillna("2026-11-13T00:00:00Z")
    pred_out["alert_level"] = [alert_level_from_prob(float(p)) for p in pred_out["thermal_fire_prob"]]
    pred_out = pred_out.sort_values("grid_id").reset_index(drop=True)
    pred_out.to_parquet(PRED_OUT_PATH, index=False)

    print(f"[Step 3] Saved Stage 03 upgraded model -> {MODEL_OUT_PATH}")
    print(f"[Step 3] Saved metrics -> {METRICS_OUT_PATH}")


if __name__ == "__main__":
    main()
