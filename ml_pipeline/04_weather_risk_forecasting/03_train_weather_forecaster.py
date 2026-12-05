"""Step 3 (Upgraded Zero-Leakage): Train Multi-Horizon (24h, 48h, 72h) 3-Model Ensemble
(LightGBM + XGBoost + CatBoost) with Class-Balanced / Uncertain-Aware Sample Weighting
and Isotonic Calibration for 04_weather_risk_forecasting on local CPU.

Temporal Split (strictly causal):
  - Train: 2001-2022
  - Val:   2023-2024
  - Test:  2025-2026 (100% ALL natural unbalanced rows, N = 313,720)

Outputs:
  - models/weather_risk/weather_forecaster_prod.joblib
  - models/weather_risk/metrics_weather_prod.json
  - data/04_weather_risk_forecasting/processed/weather_risk_grid_predictions.parquet
"""

from __future__ import annotations

import gc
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
DATA_STAGE_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"
FEATURES_PATH = PROCESSED_DIR / "weather_forecast_grid_features.parquet"

MODEL_DIR = PROJECT_ROOT / "models" / "weather_risk"
MODEL_OUT_PATH = MODEL_DIR / "weather_forecaster_prod.joblib"
METRICS_OUT_PATH = MODEL_DIR / "metrics_weather_prod.json"
PRED_OUT_PATH = PROCESSED_DIR / "weather_risk_grid_predictions.parquet"

HORIZONS = [
    ("24h", "target_fire_24h"),
    ("48h", "target_fire_48h"),
    ("72h", "target_fire_72h"),
]

NON_FEATURE_COLS = {
    "grid_id",
    "issue_date",
    "year",
    "ecoregion",
    "target_fire_24h",
    "target_fire_48h",
    "target_fire_72h",
}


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


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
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


def risk_level_from_prob(prob: float) -> str:
    if prob >= 0.45:
        return "critical"
    if prob >= 0.21:
        return "high"
    if prob >= 0.08:
        return "watch"
    return "normal"


def main() -> None:
    print("[Step 3] Loading upgraded weather_forecast_grid_features.parquet...")
    df = pd.read_parquet(FEATURES_PATH)

    eco_categories = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {name: idx for idx, name in enumerate(eco_categories)}
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.float32)

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    print(f"  Using {len(feature_cols)} leak-free physical & drought features.")

    # Use VIIRS+MODIS sensor-consistent modern era (2012-2022, 1.85M rows) so training matches 2023-2026 Val/Test regime
    train_mask = (df["year"] >= 2012) & (df["year"] <= 2022)
    val_mask = (df["year"] >= 2023) & (df["year"] <= 2024)
    test_mask = df["year"] >= 2025

    X_train = df.loc[train_mask, feature_cols].astype(np.float32)
    X_val = df.loc[val_mask, feature_cols].astype(np.float32)
    X_test = df.loc[test_mask, feature_cols].astype(np.float32)
    train_years = df.loc[train_mask, "year"].to_numpy(dtype=np.int16)
    train_cloud = df.loc[train_mask, "cloud_obscured"].to_numpy(dtype=np.int8) if "cloud_obscured" in df.columns else np.zeros(int(train_mask.sum()), dtype=np.int8)

    latest_date = str(df["issue_date"].max())
    latest_mask = df["issue_date"] == latest_date
    latest_df = df.loc[latest_mask].copy().reset_index(drop=True)
    X_latest = latest_df[feature_cols].astype(np.float32)

    y_targets = {
        h_name: (
            df.loc[train_mask, t_col].to_numpy(dtype=np.int32),
            df.loc[val_mask, t_col].to_numpy(dtype=np.int32),
            df.loc[test_mask, t_col].to_numpy(dtype=np.int32),
        )
        for h_name, t_col in HORIZONS
    }

    splits_info = {
        "train_2001_2022": int(train_mask.sum()),
        "val_2023_2024": int(val_mask.sum()),
        "test_2025_2026": int(test_mask.sum()),
    }
    del df
    gc.collect()

    print(
        f"  Temporal Split -> Train(2001-2022): {splits_info['train_2001_2022']:,} | "
        f"Val(2023-2024): {splits_info['val_2023_2024']:,} | "
        f"Test(2025-2026): {splits_info['test_2025_2026']:,}"
    )

    models_bundle: dict[str, Any] = {}
    metrics_by_horizon: dict[str, Any] = {}

    for h_name, _ in HORIZONS:
        y_train, y_val, y_test = y_targets[h_name]
        cache_path = MODEL_DIR / f"_cache_stage04_{h_name}.joblib"
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            print(f"\n[Step 3] Resuming cached Horizon {h_name} from {cache_path}...", flush=True)
            cached = joblib.load(cache_path)
            models_bundle[h_name] = cached["model_bundle"]
            metrics_by_horizon[h_name] = cached["metrics"]
            latest_df[f"risk_prob_{h_name}"] = cached["latest_probs"]
            continue

        pos_rate = float(y_train.mean())
        # Keep 100% of positive rows + 45% of negative rows (~900k rows) for fast CPU training;
        # Val (336k) & Test (313k) remain 100% untouched natural distribution!
        rng = np.random.default_rng(42)
        tr_keep = np.where((y_train == 1) | (rng.random(len(y_train)) < 0.45))[0]
        X_tr_sub = X_train.iloc[tr_keep]
        y_tr_sub = y_train[tr_keep]
        cloud_tr_sub = train_cloud[tr_keep]

        # Mild class-balanced weighting + downweight cloud-obscured uncertain negatives (0.70)
        pos_w = float(np.clip(np.sqrt((1.0 - float(y_tr_sub.mean())) / max(float(y_tr_sub.mean()), 1e-4)) * 0.70, 1.1, 2.2))
        sw_tr = np.where(y_tr_sub == 1, pos_w, np.where(cloud_tr_sub == 1, 0.70, 1.0)).astype(np.float32)

        print(
            f"\n[Step 3] Training Horizon {h_name} 3-Model Ensemble (n_tr={len(X_tr_sub):,}, pos_w={pos_w:.2f}) | "
            f"pos_val={y_val.mean():.4f}, pos_test={y_test.mean():.4f}...",
            flush=True,
        )

        # 1. LightGBM
        lgbm_model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.06,
            num_leaves=63,
            max_bin=127,
            force_col_wise=True,
            subsample_for_bin=100000,
            colsample_bytree=0.75,
            reg_alpha=1.5,
            reg_lambda=3.0,
            min_child_samples=80,
            random_state=42,
            n_jobs=8,
            verbose=-1,
        )
        lgbm_model.fit(
            X_tr_sub,
            y_tr_sub,
            sample_weight=sw_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        print(f"    -> LightGBM done (best_iter={lgbm_model.best_iteration_})", flush=True)

        # 2. XGBoost (hist, max_bin=128)
        xgb_model = xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.06,
            max_depth=6,
            colsample_bytree=0.75,
            subsample=0.80,
            reg_alpha=1.5,
            reg_lambda=3.0,
            min_child_weight=25,
            tree_method="hist",
            max_bin=128,
            eval_metric="logloss",
            early_stopping_rounds=25,
            random_state=42,
            n_jobs=8,
        )
        xgb_model.fit(
            X_tr_sub,
            y_tr_sub,
            sample_weight=sw_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        print(f"    -> XGBoost done (best_iter={xgb_model.best_iteration})", flush=True)

        # 3. CatBoost (Symmetric trees, border_count=64)
        cat_keep = np.where((y_tr_sub == 1) | (rng.random(len(y_tr_sub)) < 0.55))[0]
        cat_model = CatBoostClassifier(
            iterations=350,
            learning_rate=0.075,
            depth=6,
            border_count=64,
            rsm=0.75,
            l2_leaf_reg=5.0,
            eval_metric="Logloss",
            random_seed=42,
            thread_count=8,
            verbose=False,
        )
        cat_model.fit(
            X_tr_sub.iloc[cat_keep],
            y_tr_sub[cat_keep],
            sample_weight=sw_tr[cat_keep],
            eval_set=(X_val, y_val),
            early_stopping_rounds=25,
            verbose=False,
        )
        print(f"    -> CatBoost done (best_iter={cat_model.get_best_iteration()})", flush=True)
        del X_tr_sub, y_tr_sub, sw_tr, cloud_tr_sub
        gc.collect()

        p_val_lgb = lgbm_model.predict_proba(X_val)[:, 1]
        p_val_xgb = xgb_model.predict_proba(X_val)[:, 1]
        p_val_cat = cat_model.predict_proba(X_val)[:, 1]

        # Optimize 3-model blend weights on Val PR-AUC (primary metric for precision/F1)
        best_weights = (0.35, 0.35, 0.30)
        best_pr = -1.0
        for w_l in (0.20, 0.30, 0.40, 0.50):
            for w_x in (0.20, 0.30, 0.40, 0.50):
                w_c = round(1.0 - w_l - w_x, 2)
                if w_c < 0.15 or w_c > 0.50:
                    continue
                p_b = w_l * p_val_lgb + w_x * p_val_xgb + w_c * p_val_cat
                pr_v = average_precision_score(y_val, p_b)
                if pr_v > best_pr:
                    best_pr = pr_v
                    best_weights = (w_l, w_x, w_c)

        w_l, w_x, w_c = best_weights
        p_val_raw = w_l * p_val_lgb + w_x * p_val_xgb + w_c * p_val_cat
        p_test_raw = (
            w_l * lgbm_model.predict_proba(X_test)[:, 1]
            + w_x * xgb_model.predict_proba(X_test)[:, 1]
            + w_c * cat_model.predict_proba(X_test)[:, 1]
        )

        # Calibrate on UNWEIGHTED Val (2023-2024) so probabilities match true natural prevalence
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_val_raw, y_val)
        p_val_cal = np.clip(iso.predict(p_val_raw), 0.0, 1.0)
        p_test_cal = np.clip(iso.predict(p_test_raw), 0.0, 1.0)

        # Optimize F1 threshold strictly on Val (2023-2024)
        best_th = 0.25
        best_f1 = -1.0
        for th in np.linspace(0.15, 0.55, 41):
            f1_v = f1_score(y_val, (p_val_cal >= th).astype(np.int32), zero_division=0)
            if f1_v > best_f1:
                best_f1 = f1_v
                best_th = float(round(th, 4))

        val_cal_m = evaluate_probs(y_val, p_val_cal, best_th)
        test_cal_m = evaluate_probs(y_test, p_test_cal, best_th)
        test_at_021 = evaluate_probs(y_test, p_test_cal, 0.21)

        print(
            f"  [{h_name}] Weights(LGB/XGB/CAT)={best_weights} | opt_th={best_th}\n"
            f"    Test Calibrated (@opt_th): ROC-AUC={test_cal_m['roc_auc']:.5f} | PR-AUC={test_cal_m['pr_auc']:.5f} | "
            f"Recall={test_cal_m['recall']:.4f} | Precision={test_cal_m['precision']:.4f} | F1={test_cal_m['f1']:.4f} | ECE={test_cal_m['ece']:.5f}\n"
            f"    CM (@opt_th): {test_cal_m['confusion_matrix']}"
        )

        p_latest_raw = (
            w_l * lgbm_model.predict_proba(X_latest)[:, 1]
            + w_x * xgb_model.predict_proba(X_latest)[:, 1]
            + w_c * cat_model.predict_proba(X_latest)[:, 1]
        )
        latest_df[f"risk_prob_{h_name}"] = np.round(np.clip(iso.predict(p_latest_raw), 0.0, 1.0), 5).astype(np.float32)

        lgb_imp = lgbm_model.feature_importances_ / (lgbm_model.feature_importances_.sum() + 1e-9)
        xgb_imp = xgb_model.feature_importances_ / (xgb_model.feature_importances_.sum() + 1e-9)
        cat_imp = cat_model.get_feature_importance()
        cat_imp = cat_imp / (cat_imp.sum() + 1e-9)
        blend_imp = w_l * lgb_imp + w_x * xgb_imp + w_c * cat_imp
        top_feats = [
            {"feature": col, "importance": round(float(val), 5)}
            for col, val in sorted(zip(feature_cols, blend_imp), key=lambda x: x[1], reverse=True)[:12]
        ]

        models_bundle[h_name] = {
            "lgbm_model": lgbm_model,
            "xgb_model": xgb_model,
            "cat_model": cat_model,
            "ensemble_weights": {"lgbm": w_l, "xgb": w_x, "catboost": w_c},
            "lgbm_weight": w_l,
            "calibrator": iso,
            "optimal_threshold": best_th,
        }
        metrics_by_horizon[h_name] = {
            "ensemble_weights": {"lgbm": w_l, "xgb": w_x, "catboost": w_c},
            "optimal_threshold": best_th,
            "val_calibrated": val_cal_m,
            "test_calibrated": test_cal_m,
            "test_at_021": test_at_021,
            "top_features": top_feats,
        }
        joblib.dump(
            {
                "model_bundle": models_bundle[h_name],
                "metrics": metrics_by_horizon[h_name],
                "latest_probs": latest_df[f"risk_prob_{h_name}"].to_numpy(),
            },
            cache_path,
            compress=3,
        )
        gc.collect()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    full_bundle = {
        "stage": "04_weather_risk_forecasting",
        "model_family": "Multi-Horizon LightGBM + XGBoost + CatBoost Ensemble",
        "feature_cols": feature_cols,
        "ecoregion_map": eco_map,
        "horizons": models_bundle,
    }
    joblib.dump(full_bundle, MODEL_OUT_PATH, compress=3)

    targets_met = {
        "roc_auc_24h_ge_0_85": metrics_by_horizon["24h"]["test_calibrated"]["roc_auc"] >= 0.85,
        "roc_auc_48h_ge_0_85": metrics_by_horizon["48h"]["test_calibrated"]["roc_auc"] >= 0.85,
        "roc_auc_72h_ge_0_85": metrics_by_horizon["72h"]["test_calibrated"]["roc_auc"] >= 0.85,
        "ece_24h_le_0_02": metrics_by_horizon["24h"]["test_calibrated"]["ece"] <= 0.02,
        "ece_48h_le_0_02": metrics_by_horizon["48h"]["test_calibrated"]["ece"] <= 0.02,
        "ece_72h_le_0_02": metrics_by_horizon["72h"]["test_calibrated"]["ece"] <= 0.02,
    }

    metrics_payload = {
        "stage": "04_weather_risk_forecasting",
        "model_family": "Multi-Horizon LightGBM + XGBoost + CatBoost Ensemble (Drought + VPD + 3x3 Inertia)",
        "calibrator": "isotonic",
        "feature_count": len(feature_cols),
        "splits": splits_info,
        "horizons": metrics_by_horizon,
        "targets_met": targets_met,
    }
    METRICS_OUT_PATH.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export 460-cell predictions for latest date
    latest_df["timestamp"] = f"{latest_date}T00:00:00Z"
    latest_df["fwi_index"] = latest_df["fwi"].round(3).astype(np.float32)
    latest_df["oni_index"] = latest_df["oni"].round(3).astype(np.float32)
    latest_df["ndvi_forest"] = latest_df["ndvi_forest"].round(4).astype(np.float32)
    max_risk = np.maximum.reduce(
        [
            latest_df["risk_prob_24h"].to_numpy(),
            latest_df["risk_prob_48h"].to_numpy(),
            latest_df["risk_prob_72h"].to_numpy(),
        ]
    )
    latest_df["weather_risk_level"] = [risk_level_from_prob(float(p)) for p in max_risk]

    pred_out = latest_df[
        [
            "grid_id",
            "timestamp",
            "risk_prob_24h",
            "risk_prob_48h",
            "risk_prob_72h",
            "fwi_index",
            "ndvi_forest",
            "oni_index",
            "weather_risk_level",
        ]
    ].sort_values("grid_id").reset_index(drop=True)
    assert len(pred_out) == 460, f"Expected 460 cells, got {len(pred_out)}"
    pred_out.to_parquet(PRED_OUT_PATH, index=False)

    print(f"\n[Step 3] Saved Stage 04 upgraded model -> {MODEL_OUT_PATH}")
    print(f"[Step 3] Saved metrics -> {METRICS_OUT_PATH}")
    print(f"  Targets met: {targets_met}")


if __name__ == "__main__":
    main()
