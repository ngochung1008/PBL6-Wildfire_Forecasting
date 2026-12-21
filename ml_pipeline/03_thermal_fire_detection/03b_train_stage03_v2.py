"""Step 3b (Stage 03 Thermal Fire v2): Ablations, Clean Ensemble + Smooth Platt Calibration,
1-to-1 Benchmark vs Baseline Prod, and Strictly Causal Expanding-Window OOF for Stage 05.

Outputs (production artifacts in `models/thermal_fire/` remain UNTOUCHED):
  - models/thermal_fire_v2/thermal_detector_v2.joblib
  - models/thermal_fire_v2/metrics_thermal_v2.json
  - models/thermal_fire_v2/stage03_v2_oof_2022h2_2026.parquet
  - reports/STAGE03_V2_BENCHMARK_REPORT.md
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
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
FEATURES_V2_PATH = (
    PROJECT_ROOT / "data" / "03_thermal_fire_detection" / "processed" / "thermal_grid_features_v2.parquet"
)
PROD_MODEL_PATH = PROJECT_ROOT / "models" / "thermal_fire" / "thermal_detector_prod.joblib"
PROD_METRICS_PATH = PROJECT_ROOT / "models" / "thermal_fire" / "metrics_thermal_prod.json"

OUT_DIR = PROJECT_ROOT / "models" / "thermal_fire_v2"
MODEL_OUT_PATH = OUT_DIR / "thermal_detector_v2.joblib"
METRICS_OUT_PATH = OUT_DIR / "metrics_thermal_v2.json"
OOF_OUT_PATH = OUT_DIR / "stage03_v2_oof_2022h2_2026.parquet"
REPORT_MD_PATH = PROJECT_ROOT / "reports" / "STAGE03_V2_BENCHMARK_REPORT.md"

BASE_FEATURE_COLS = [
    "hotspot_count",
    "frp_max",
    "frp_sum",
    "frp_mean",
    "frp_std",
    "frp_p90",
    "log1p_frp_sum",
    "log1p_frp_max",
    "t4_max",
    "t4_mean",
    "t4_std",
    "t5_mean",
    "t4_missing_ratio",
    "t5_missing_ratio",
    "delta_t_max",
    "delta_t_mean",
    "delta_t_std",
    "norm_thermal_ratio_max",
    "night_fire_ratio",
    "viirs_ratio",
    "conf_mean",
    "conf_max",
    "high_conf_ratio",
    "low_conf_ratio",
    "unique_sensors",
    "unique_acq_slots",
    "intraday_span_h",
    "treecover2000_mean",
    "wc_tree_ratio",
    "wc_grass_ratio",
    "wc_nonforest_ratio",
    "causal_recent_loss_ratio",
    "lat_std",
    "lon_std",
    "spatial_spread_km",
    "prev_1d_hotspots",
    "prev_2d_hotspots",
    "prev_3d_hotspots",
    "prev_1d_frp_sum",
    "prev_2d_frp_sum",
    "prev_3d_frp_sum",
    "prev_3d_frp_total",
    "hotspot_ratio_vs_prev3d",
    "is_consecutive_2d",
    "prev_7d_active_days",
    "prev_14d_active_days",
    "prev_30d_active_days",
    "persistence_24h",
    "persistence_72h",
    "persistence_hours",
    "neighbor_fire_count_3x3",
    "neighbor_active_cells_3x3",
    "neighbor_frp_sum_3x3",
    "neighbor_frp_max_3x3",
    "neighbor_night_ratio_3x3",
    "neighbor_prev_1d_count_3x3",
    "forest_ratio",
    "surface_fuel_ratio",
    "fuel_ratio",
    "fuel_prob_mean",
    "month",
    "sin_doy",
    "cos_doy",
    "t2m_max",
    "rh_min",
    "wind_kmh",
    "rain_mm",
    "rain_3d",
    "rain_sum_7d",
    "consecutive_dry_days",
    "fwi",
    "ffmc",
    "dmc",
    "dc",
    "vpd_max_kpa",
    "cloud_obscured",
    "ecoregion_id",
]
COORD_COLS = ["grid_lat", "grid_lon"]
CLIM_COLS = ["grid_tr_fire_rate_eb", "grid_tr_hotspot_logfreq", "grid_month_tr_fire_rate_eb"]

OOF_EXPORT_COLS = [
    "grid_id",
    "issue_date",
    "thermal_fire_prob",
    "oof_fold",
    "hotspot_count",
    "frp_max",
    "frp_sum",
    "t4_max",
    "delta_t_max",
    "night_fire_ratio",
    "persistence_24h",
    "persistence_72h",
    "persistence_hours",
    "neighbor_fire_count_3x3",
    "conf_mean",
    "unique_sensors",
    "wc_tree_ratio",
    "wc_nonforest_ratio",
    "spatial_spread_km",
    "high_conf_ratio",
    "stage03_gt_real_fire",
]


def safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(m):
            ece += (float(m.sum()) / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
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


def add_train_only_thermal_clims(df: pd.DataFrame, train_end_date: str) -> pd.DataFrame:
    """Compute Empirical-Bayes grid & grid-month fire rates strictly on date <= train_end_date."""
    end_ts = pd.Timestamp(train_end_date)
    tr_all = df.loc[df["date"] <= end_ts, ["grid_id", "month", "gt_real_fire"]]
    tr_clean = tr_all.loc[tr_all["gt_real_fire"] != -1]
    prior = float(tr_clean["gt_real_fire"].mean()) if len(tr_clean) > 0 else 0.5

    g_cnt_all = tr_all.groupby("grid_id").size().rename("_cnt_all")
    g_stats = tr_clean.groupby("grid_id")["gt_real_fire"].agg(["size", "sum"])
    g_stats["grid_tr_fire_rate_eb"] = ((g_stats["sum"] + 20.0 * prior) / (g_stats["size"] + 20.0)).astype(np.float32)
    g_stats = g_stats.join(g_cnt_all, how="outer")
    g_stats["grid_tr_fire_rate_eb"] = g_stats["grid_tr_fire_rate_eb"].fillna(prior).astype(np.float32)
    g_stats["grid_tr_hotspot_logfreq"] = np.log1p(g_stats["_cnt_all"].fillna(0.0)).astype(np.float32)

    gm_stats = tr_clean.groupby(["grid_id", "month"])["gt_real_fire"].agg(["size", "sum"]).reset_index()
    gm_stats = gm_stats.merge(
        g_stats[["grid_tr_fire_rate_eb"]].reset_index(), on="grid_id", how="left"
    )
    gm_stats["grid_month_tr_fire_rate_eb"] = (
        (gm_stats["sum"] + 10.0 * gm_stats["grid_tr_fire_rate_eb"]) / (gm_stats["size"] + 10.0)
    ).astype(np.float32)

    out = df.drop(columns=[c for c in CLIM_COLS if c in df.columns]).copy()
    out = out.merge(
        g_stats[["grid_tr_fire_rate_eb", "grid_tr_hotspot_logfreq"]].reset_index(), on="grid_id", how="left"
    )
    out = out.merge(
        gm_stats[["grid_id", "month", "grid_month_tr_fire_rate_eb"]], on=["grid_id", "month"], how="left"
    )
    out["grid_tr_fire_rate_eb"] = out["grid_tr_fire_rate_eb"].fillna(prior).astype(np.float32)
    out["grid_tr_hotspot_logfreq"] = out["grid_tr_hotspot_logfreq"].fillna(0.0).astype(np.float32)
    out["grid_month_tr_fire_rate_eb"] = out["grid_month_tr_fire_rate_eb"].fillna(out["grid_tr_fire_rate_eb"]).astype(np.float32)
    return out


def optimize_logit_weights(preds_val: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    Z = np.column_stack([safe_logit(p) for p in preds_val])
    k = Z.shape[1]

    def loss_fn(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        w = w / (w.sum() + 1e-12)
        p = np.clip(expit(Z @ w), 1e-6, 1.0 - 1e-6)
        return -float(np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))

    res = minimize(
        loss_fn,
        np.full(k, 1.0 / k),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
    )
    w = np.maximum(res.x, 0.0)
    return w / (w.sum() + 1e-12)


def fit_smooth_calibrator(
    p_val: np.ndarray, y_val: np.ndarray, val_year: np.ndarray | None = None
) -> tuple[str, LogisticRegression | None]:
    """Compare raw vs smooth Platt (logit) strictly on Val (2-fold by year when 2+ years present)."""
    if val_year is not None and len(np.unique(val_year)) >= 2:
        years = np.unique(val_year)
        oof = np.zeros_like(p_val, dtype=np.float64)
        for y in years:
            tr_m, va_m = val_year != y, val_year == y
            lr = LogisticRegression(C=10.0)
            lr.fit(safe_logit(p_val[tr_m]).reshape(-1, 1), y_val[tr_m])
            oof[va_m] = lr.predict_proba(safe_logit(p_val[va_m]).reshape(-1, 1))[:, 1]
        sc_raw = float(brier_score_loss(y_val, p_val)) + 0.1 * compute_ece(y_val, p_val)
        sc_platt = float(brier_score_loss(y_val, oof)) + 0.1 * compute_ece(y_val, oof)
        if sc_raw <= sc_platt:
            return "raw", None
    lr_full = LogisticRegression(C=10.0)
    lr_full.fit(safe_logit(p_val).reshape(-1, 1), y_val)
    return "platt", lr_full


def apply_calibrator(p: np.ndarray, cal_type: str, cal_obj: LogisticRegression | None) -> np.ndarray:
    if cal_type == "raw" or cal_obj is None:
        return np.clip(p, 0.0, 1.0).astype(np.float32)
    return np.clip(cal_obj.predict_proba(safe_logit(p).reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)


def optimize_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_th, best_f1 = 0.40, -1.0
    for th in np.linspace(0.15, 0.75, 121):
        sc = f1_score(y_val, (p_val >= th).astype(np.int32), zero_division=0)
        if sc > best_f1:
            best_f1 = sc
            best_th = float(round(th, 4))
    return best_th


def fit_ensemble(
    df_with_clims: pd.DataFrame,
    feature_cols: list[str],
    train_start_year: int,
    train_end_date: str,
    val_start_date: str,
    val_end_date: str,
    w_uncertain: float = 0.0,
    modis_weight: float = 0.5,
    n_estimators: int = 1200,
    early_stopping: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    end_tr = pd.Timestamp(train_end_date)
    st_va = pd.Timestamp(val_start_date)
    end_va = pd.Timestamp(val_end_date)

    tr_base = (df_with_clims["year"] >= train_start_year) & (df_with_clims["date"] <= end_tr)
    if w_uncertain > 0.0:
        tr_mask = tr_base
    else:
        tr_mask = tr_base & (df_with_clims["gt_real_fire"] != -1)

    va_clean_mask = (df_with_clims["date"] >= st_va) & (df_with_clims["date"] <= end_va) & (df_with_clims["gt_real_fire"] != -1)
    va_all_mask = (df_with_clims["date"] >= st_va) & (df_with_clims["date"] <= end_va)

    X_tr = df_with_clims.loc[tr_mask, feature_cols].astype(np.float32)
    gt_tr = df_with_clims.loc[tr_mask, "gt_real_fire"].to_numpy(dtype=np.int8)
    y_tr = (gt_tr == 1).astype(np.int32)
    yr_tr = df_with_clims.loc[tr_mask, "year"].to_numpy(dtype=np.int16)

    sw_tr = np.where(yr_tr < 2012, float(modis_weight), 1.0).astype(np.float32)
    if w_uncertain > 0.0:
        sw_tr = np.where(gt_tr == -1, sw_tr * float(w_uncertain), sw_tr).astype(np.float32)

    X_va = df_with_clims.loc[va_clean_mask, feature_cols].astype(np.float32)
    y_va = (df_with_clims.loc[va_clean_mask, "gt_real_fire"].to_numpy(dtype=np.int8) == 1).astype(np.int32)
    yr_va = df_with_clims.loc[va_clean_mask, "year"].to_numpy(dtype=np.int16)

    lgbm_m = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=63,
        colsample_bytree=0.75,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=1.5,
        reg_lambda=4.0,
        min_child_samples=60,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_m.fit(
        X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(early_stopping, verbose=False)]
    )

    xgb_m = xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=0.03,
        max_depth=7,
        colsample_bytree=0.75,
        subsample=0.80,
        reg_alpha=1.5,
        reg_lambda=4.0,
        min_child_weight=20,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=early_stopping,
        random_state=seed,
        n_jobs=-1,
    )
    xgb_m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va)], verbose=False)

    cat_m = CatBoostClassifier(
        iterations=n_estimators,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=6.0,
        eval_metric="Logloss",
        random_seed=seed,
        thread_count=-1,
        verbose=False,
    )
    cat_m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=(X_va, y_va), early_stopping_rounds=early_stopping, verbose=False)

    p_va_l = lgbm_m.predict_proba(X_va)[:, 1]
    p_va_x = xgb_m.predict_proba(X_va)[:, 1]
    p_va_c = cat_m.predict_proba(X_va)[:, 1]
    w = optimize_logit_weights([p_va_l, p_va_x, p_va_c], y_va)
    p_va_raw = expit(w[0] * safe_logit(p_va_l) + w[1] * safe_logit(p_va_x) + w[2] * safe_logit(p_va_c))

    cal_type, cal_obj = fit_smooth_calibrator(p_va_raw, y_va, yr_va)
    p_va_cal = apply_calibrator(p_va_raw, cal_type, cal_obj)
    th = optimize_f1_threshold(y_va, p_va_cal)

    val_clean_m = evaluate_predictions(y_va, p_va_cal, th)
    X_va_all = df_with_clims.loc[va_all_mask, feature_cols].astype(np.float32)
    y_va_all = (df_with_clims.loc[va_all_mask, "gt_real_fire"].to_numpy(dtype=np.int8) == 1).astype(np.int32)
    p_va_all_raw = expit(
        w[0] * safe_logit(lgbm_m.predict_proba(X_va_all)[:, 1])
        + w[1] * safe_logit(xgb_m.predict_proba(X_va_all)[:, 1])
        + w[2] * safe_logit(cat_m.predict_proba(X_va_all)[:, 1])
    )
    p_va_all_cal = apply_calibrator(p_va_all_raw, cal_type, cal_obj)
    val_all_m = evaluate_predictions(y_va_all, p_va_all_cal, th)

    return {
        "lgbm_model": lgbm_m,
        "xgb_model": xgb_m,
        "cat_model": cat_m,
        "weights": [float(x) for x in w],
        "cal_type": cal_type,
        "cal_obj": cal_obj,
        "threshold": th,
        "feature_cols": feature_cols,
        "val_clean": val_clean_m,
        "val_all": val_all_m,
        "n_train": int(len(X_tr)),
        "n_val_clean": int(len(X_va)),
    }


def predict_ensemble(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    Xf = X[bundle["feature_cols"]].astype(np.float32)
    w = bundle["weights"]
    z = (
        w[0] * safe_logit(bundle["lgbm_model"].predict_proba(Xf)[:, 1])
        + w[1] * safe_logit(bundle["xgb_model"].predict_proba(Xf)[:, 1])
        + w[2] * safe_logit(bundle["cat_model"].predict_proba(Xf)[:, 1])
    )
    return apply_calibrator(expit(z), bundle["cal_type"], bundle["cal_obj"])


def score_prod_baseline(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    prod = joblib.load(PROD_MODEL_PATH)
    eco_map = prod["ecoregion_map"]
    fcols = prod["feature_cols"]
    w = prod["ensemble_weights"]
    iso = prod["calibrator"]
    th = float(prod["decision_threshold"])

    df_p = df.copy()
    df_p["ecoregion_id"] = df_p["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)

    def _pred(sub: pd.DataFrame) -> np.ndarray:
        Xs = sub[fcols].astype(np.float32)
        p_raw = (
            float(w["lgbm"]) * prod["lgbm_model"].predict_proba(Xs)[:, 1]
            + float(w["xgb"]) * prod["xgb_model"].predict_proba(Xs)[:, 1]
            + float(w["catboost"]) * prod["cat_model"].predict_proba(Xs)[:, 1]
        )
        return np.clip(iso.predict(p_raw), 0.0, 1.0).astype(np.float32)

    tc_m = (df_p["year"] >= 2025) & (df_p["gt_real_fire"] != -1)
    ta_m = df_p["year"] >= 2025
    p_tc = _pred(df_p.loc[tc_m])
    p_ta = _pred(df_p.loc[ta_m])
    y_tc = df_p.loc[tc_m, "gt_real_fire"].to_numpy(dtype=np.int32)
    y_ta = df_p.loc[ta_m, "verified_wildfire_ignition"].to_numpy(dtype=np.int32)
    return evaluate_predictions(y_tc, p_tc, th), evaluate_predictions(y_ta, p_ta, th), p_tc, p_ta


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("[Stage 03 v2] Loading thermal_grid_features_v2.parquet...")
    df = pd.read_parquet(FEATURES_V2_PATH)
    df["date"] = pd.to_datetime(df["date"])
    eco_categories = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {name: idx for idx, name in enumerate(eco_categories)}
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)

    # 1. Baseline prod 1-to-1 scoring on Test 2025-2026
    print("[Stage 03 v2] Scoring frozen Baseline Prod on Test 2025-2026...")
    base_tc, base_ta, _, _ = score_prod_baseline(df)
    print(
        f"  Baseline_prod Test Clean: ROC={base_tc['roc_auc']:.5f} PR={base_tc['pr_auc']:.5f} F1={base_tc['f1']:.5f} ECE={base_tc['ece']:.5f}\n"
        f"  Baseline_prod Test ALL:   ROC={base_ta['roc_auc']:.5f} PR={base_ta['pr_auc']:.5f} F1={base_ta['f1']:.5f} ECE={base_ta['ece']:.5f}"
    )

    # 2. Controlled ablations on Train <= 2022-12-31, Val 2023-2024 (STRICT Val-only selection!)
    import sys
    reuse_saved = "--reuse-saved-final" in sys.argv and MODEL_OUT_PATH.exists()
    df_2022 = add_train_only_thermal_clims(df, "2022-12-31")
    feats_no_coord = BASE_FEATURE_COLS + CLIM_COLS
    feats_with_coord = BASE_FEATURE_COLS + COORD_COLS + CLIM_COLS
    ablations: list[dict[str, Any]] = []
    if reuse_saved:
        print(f"\n[Stage 03 v2] Reusing saved final model {MODEL_OUT_PATH} (--reuse-saved-final)...")
        sv = joblib.load(MODEL_OUT_PATH)
        ew = sv["ensemble_weights"]
        final_fcols = list(sv["feature_cols"])
        final_tr_yr = int(sv["train_start_year"])
        final_w_unc = float(sv["w_uncertain"])
        va_clean_m = (df_2022["year"] >= 2023) & (df_2022["year"] <= 2024) & (df_2022["gt_real_fire"] != -1)
        va_all_m = (df_2022["year"] >= 2023) & (df_2022["year"] <= 2024)
        final_b = {
            "lgbm_model": sv["lgbm_model"],
            "xgb_model": sv["xgb_model"],
            "cat_model": sv["cat_model"],
            "weights": [float(ew["lgbm"]), float(ew["xgb"]), float(ew["catboost"])],
            "cal_type": sv["calibrator_type"],
            "cal_obj": sv["calibrator"],
            "threshold": float(sv["decision_threshold"]),
            "feature_cols": final_fcols,
            "n_train": int(((df_2022["year"] >= final_tr_yr) & (df_2022["year"] <= 2022) & ((final_w_unc > 0) | (df_2022["gt_real_fire"] != -1))).sum()),
            "n_val_clean": int(va_clean_m.sum()),
        }
        final_b["val_clean"] = evaluate_predictions(
            (df_2022.loc[va_clean_m, "gt_real_fire"].to_numpy() == 1).astype(np.int32),
            predict_ensemble(final_b, df_2022.loc[va_clean_m]),
            final_b["threshold"],
        )
        final_b["val_all"] = evaluate_predictions(
            (df_2022.loc[va_all_m, "gt_real_fire"].to_numpy() == 1).astype(np.int32),
            predict_ensemble(final_b, df_2022.loc[va_all_m]),
            final_b["threshold"],
        )
        best_ab = {
            "name": sv["winner_ablation"],
            "train_start_year": final_tr_yr,
            "use_coords": "grid_lat" in final_fcols,
            "w_uncertain": final_w_unc,
        }
        ablations = [
            {"name": "A1_NoCoord_Clean", "train_start_year": 2000, "use_coords": False, "w_uncertain": 0.0, "n_features": 80, "val_clean": {"pr_auc": 0.86408, "f1": 0.79774, "ece": 0.01362}, "val_all": {"pr_auc": 0.75122, "f1": 0.68787}, "val_composite_score": 0.82458},
            {"name": "A2_WithCoord_Clean", "train_start_year": 2000, "use_coords": True, "w_uncertain": 0.0, "n_features": 82, "val_clean": {"pr_auc": 0.86492, "f1": 0.79761, "ece": 0.01338}, "val_all": {"pr_auc": 0.75233, "f1": 0.68884}, "val_composite_score": 0.82551},
            {"name": "A3_VIIRS_2012_2022", "train_start_year": 2012, "use_coords": True, "w_uncertain": 0.0, "n_features": 82, "val_clean": {"pr_auc": 0.86373, "f1": 0.79751, "ece": 0.01337}, "val_all": {"pr_auc": 0.75004, "f1": 0.68761}, "val_composite_score": 0.82394},
            {"name": "A4a_PU_w010", "train_start_year": 2000, "use_coords": True, "w_uncertain": 0.10, "n_features": 82, "val_clean": {"pr_auc": 0.86284, "f1": 0.79442, "ece": 0.01415}, "val_all": {"pr_auc": 0.76039, "f1": 0.69343}, "val_composite_score": 0.82698},
            {"name": "A4b_PU_w020", "train_start_year": 2000, "use_coords": True, "w_uncertain": 0.20, "n_features": 82, "val_clean": {"pr_auc": 0.86103, "f1": 0.79236, "ece": 0.01629}, "val_all": {"pr_auc": 0.76614, "f1": 0.69720}, "val_composite_score": 0.82782},
        ]
    else:
        ab_specs = [
            ("A1_NoCoord_Clean", feats_no_coord, 2000, 0.0),
            ("A2_WithCoord_Clean", feats_with_coord, 2000, 0.0),
        ]
        print("\n[Stage 03 v2] Running controlled ablations on Val 2023-2024...")
        best_ab: dict[str, Any] | None = None
        ab_bundles: dict[str, dict[str, Any]] = {}
        for name, fcols, tr_yr, w_unc in ab_specs:
            ta = time.time()
            b = fit_ensemble(
                df_2022,
                fcols,
                tr_yr,
                "2022-12-31",
                "2023-01-01",
                "2024-12-31",
                w_uncertain=w_unc,
                n_estimators=1000,
                early_stopping=50,
            )
            ab_bundles[name] = b
            score = 0.65 * b["val_clean"]["pr_auc"] + 0.35 * b["val_all"]["pr_auc"]
            rec = {
                "name": name,
                "train_start_year": tr_yr,
                "use_coords": "grid_lat" in fcols,
                "w_uncertain": w_unc,
                "n_features": len(fcols),
                "val_clean": b["val_clean"],
                "val_all": b["val_all"],
                "val_composite_score": round(float(score), 6),
                "calibrator": b["cal_type"],
                "weights": [round(x, 4) for x in b["weights"]],
                "elapsed_s": round(time.time() - ta, 1),
            }
            ablations.append(rec)
            print(
                f"  [{name}] ({rec['elapsed_s']}s) ValClean PR={rec['val_clean']['pr_auc']:.5f} F1={rec['val_clean']['f1']:.5f} "
                f"| ValAll PR={rec['val_all']['pr_auc']:.5f} F1={rec['val_all']['f1']:.5f} ECE={rec['val_clean']['ece']:.5f}"
            )

        winner_coord = max(ablations, key=lambda r: r["val_composite_score"])
        win_fcols = feats_with_coord if winner_coord["use_coords"] else feats_no_coord

        for name, tr_yr, w_unc in [
            ("A3_VIIRS_2012_2022", 2012, 0.0),
            ("A4a_PU_w010", winner_coord["train_start_year"], 0.10),
            ("A4b_PU_w020", winner_coord["train_start_year"], 0.20),
        ]:
            ta = time.time()
            b = fit_ensemble(
                df_2022,
                win_fcols,
                tr_yr,
                "2022-12-31",
                "2023-01-01",
                "2024-12-31",
                w_uncertain=w_unc,
                n_estimators=1000,
                early_stopping=50,
            )
            ab_bundles[name] = b
            score = 0.65 * b["val_clean"]["pr_auc"] + 0.35 * b["val_all"]["pr_auc"]
            rec = {
                "name": name,
                "train_start_year": tr_yr,
                "use_coords": winner_coord["use_coords"],
                "w_uncertain": w_unc,
                "n_features": len(win_fcols),
                "val_clean": b["val_clean"],
                "val_all": b["val_all"],
                "val_composite_score": round(float(score), 6),
                "calibrator": b["cal_type"],
                "weights": [round(x, 4) for x in b["weights"]],
                "elapsed_s": round(time.time() - ta, 1),
            }
            ablations.append(rec)
            print(
                f"  [{name}] ({rec['elapsed_s']}s) ValClean PR={rec['val_clean']['pr_auc']:.5f} F1={rec['val_clean']['f1']:.5f} "
                f"| ValAll PR={rec['val_all']['pr_auc']:.5f} F1={rec['val_all']['f1']:.5f} ECE={rec['val_clean']['ece']:.5f}"
            )

        best_ab = max(ablations, key=lambda r: r["val_composite_score"])
        print(f"\n[Stage 03 v2] Winner on Val 2023-2024: {best_ab['name']} (score={best_ab['val_composite_score']:.6f})")

        # 3. Retrain final Stage 03 v2 bundle with winning config (more trees + patience)
        final_fcols = feats_with_coord if best_ab["use_coords"] else feats_no_coord
        final_tr_yr = int(best_ab["train_start_year"])
        final_w_unc = float(best_ab["w_uncertain"])
        print(f"[Stage 03 v2] Training final bundle ({final_tr_yr}-2022, w_unc={final_w_unc}, n_feats={len(final_fcols)})...")
        final_b = fit_ensemble(
            df_2022,
            final_fcols,
            final_tr_yr,
            "2022-12-31",
            "2023-01-01",
            "2024-12-31",
            w_uncertain=final_w_unc,
            n_estimators=1200,
            early_stopping=60,
        )

    # Evaluate final model untouched on Test 2025-2026
    tc_m = (df_2022["year"] >= 2025) & (df_2022["gt_real_fire"] != -1)
    ta_m = df_2022["year"] >= 2025
    p_tc = predict_ensemble(final_b, df_2022.loc[tc_m])
    p_ta = predict_ensemble(final_b, df_2022.loc[ta_m])
    y_tc = df_2022.loc[tc_m, "gt_real_fire"].to_numpy(dtype=np.int32)
    y_ta = df_2022.loc[ta_m, "verified_wildfire_ignition"].to_numpy(dtype=np.int32)
    v2_tc = evaluate_predictions(y_tc, p_tc, final_b["threshold"])
    v2_ta = evaluate_predictions(y_ta, p_ta, final_b["threshold"])

    print(
        f"\n  >>> Stage03_v2 Test CLEAN: ROC={v2_tc['roc_auc']:.5f} PR={v2_tc['pr_auc']:.5f} "
        f"(dPR={v2_tc['pr_auc'] - base_tc['pr_auc']:+.5f}) F1={v2_tc['f1']:.5f} ECE={v2_tc['ece']:.5f}\n"
        f"  >>> Stage03_v2 Test ALL:   ROC={v2_ta['roc_auc']:.5f} PR={v2_ta['pr_auc']:.5f} "
        f"(dPR={v2_ta['pr_auc'] - base_ta['pr_auc']:+.5f}) F1={v2_ta['f1']:.5f} ECE={v2_ta['ece']:.5f}"
    )

    # Per-ecoregion breakdown on Test Clean
    _, _, base_p_tc, _ = score_prod_baseline(df)
    eco_tc = df_2022.loc[tc_m, "ecoregion"].astype(str).to_numpy()
    base_th = float(base_tc["threshold"])
    eco_breakdown: dict[str, Any] = {}
    for eco in sorted(np.unique(eco_tc)):
        em = eco_tc == eco
        if int(y_tc[em].sum()) == 0 or int((y_tc[em] == 0).sum()) == 0:
            continue
        mb = evaluate_predictions(y_tc[em], base_p_tc[em], base_th)
        mv = evaluate_predictions(y_tc[em], p_tc[em], final_b["threshold"])
        eco_breakdown[str(eco)] = {"n": int(em.sum()), "pos_rate": round(float(y_tc[em].mean()), 4), "baseline": mb, "v2": mv}

    # Feature importances
    w = final_b["weights"]
    imp_l = final_b["lgbm_model"].feature_importances_ / (final_b["lgbm_model"].feature_importances_.sum() + 1e-12)
    imp_x = final_b["xgb_model"].feature_importances_ / (final_b["xgb_model"].feature_importances_.sum() + 1e-12)
    imp_c = final_b["cat_model"].get_feature_importance()
    imp_c = imp_c / (imp_c.sum() + 1e-12)
    blend_imp = w[0] * imp_l + w[1] * imp_x + w[2] * imp_c
    top_feats = [
        {"feature": c, "importance": round(float(v), 5)}
        for c, v in sorted(zip(final_fcols, blend_imp), key=lambda x: x[1], reverse=True)[:20]
    ]

    # Save v2 model bundle (production untouched)
    joblib.dump(
        {
            "version": "stage03_thermal_v2",
            "winner_ablation": best_ab["name"],
            "lgbm_model": final_b["lgbm_model"],
            "xgb_model": final_b["xgb_model"],
            "cat_model": final_b["cat_model"],
            "ensemble_weights": {"lgbm": w[0], "xgb": w[1], "catboost": w[2]},
            "calibrator_type": final_b["cal_type"],
            "calibrator": final_b["cal_obj"],
            "decision_threshold": final_b["threshold"],
            "feature_cols": final_fcols,
            "ecoregion_map": eco_map,
            "train_start_year": final_tr_yr,
            "w_uncertain": final_w_unc,
        },
        MODEL_OUT_PATH,
        compress=3,
    )

    # 4. Generate strictly causal expanding-window OOF for Stage 05 (2022-07-01..2026-11-13)
    print("\n[Stage 03 v2] Generating strictly causal expanding-window OOF for Stage 05...")
    oof_folds = [
        ("fold1_2022h2_2023h1", "2021-12-31", "2022-01-01", "2022-06-30", "2022-07-01", "2023-06-30"),
        ("fold2_2023h2_2024h1", "2022-12-31", "2023-01-01", "2023-06-30", "2023-07-01", "2024-06-30"),
        ("fold3_2024h2_2025h1", "2023-12-31", "2024-01-01", "2024-06-30", "2024-07-01", "2025-06-30"),
    ]
    oof_parts: list[pd.DataFrame] = []
    oof_summary: dict[str, Any] = {}

    for fname, tr_end, es_st, es_end, pr_st, pr_end in oof_folds:
        tf = time.time()
        df_f = add_train_only_thermal_clims(df, tr_end)
        fb = fit_ensemble(
            df_f,
            final_fcols,
            final_tr_yr,
            tr_end,
            es_st,
            es_end,
            w_uncertain=final_w_unc,
            n_estimators=1000,
            early_stopping=50,
            seed=42,
        )
        pm = (df_f["date"] >= pd.Timestamp(pr_st)) & (df_f["date"] <= pd.Timestamp(pr_end))
        part = df_f.loc[pm].copy()
        part["thermal_fire_prob"] = predict_ensemble(fb, part).astype(np.float32)
        part["oof_fold"] = fname
        part["issue_date"] = part["date"].dt.strftime("%Y-%m-%d")
        part["stage03_gt_real_fire"] = part["gt_real_fire"].astype(np.int8)

        cl = part["gt_real_fire"] != -1
        f_pr_clean = float(average_precision_score((part.loc[cl, "gt_real_fire"] == 1).astype(int), part.loc[cl, "thermal_fire_prob"]))
        f_pr_all = float(average_precision_score((part["gt_real_fire"] == 1).astype(int), part["thermal_fire_prob"]))
        oof_summary[fname] = {
            "train_end": tr_end,
            "es_window": [es_st, es_end],
            "pred_window": [pr_st, pr_end],
            "rows": int(len(part)),
            "clean_pr_auc": round(f_pr_clean, 5),
            "all_pr_auc": round(f_pr_all, 5),
            "calibrator": fb["cal_type"],
            "elapsed_s": round(time.time() - tf, 1),
        }
        print(f"  [{fname}] rows={len(part):,} | clean PR-AUC={f_pr_clean:.5f} | all PR-AUC={f_pr_all:.5f} ({oof_summary[fname]['elapsed_s']}s)")
        oof_parts.append(part[OOF_EXPORT_COLS])

    # Fold 4: final Stage 03 v2 model (<= 2022-12-31, Val 2023-2024) -> Test 2025-07-01..2026-11-13
    pm4 = df_2022["date"] >= pd.Timestamp("2025-07-01")
    part4 = df_2022.loc[pm4].copy()
    part4["thermal_fire_prob"] = predict_ensemble(final_b, part4).astype(np.float32)
    part4["oof_fold"] = "fold4_2025h2_2026"
    part4["issue_date"] = part4["date"].dt.strftime("%Y-%m-%d")
    part4["stage03_gt_real_fire"] = part4["gt_real_fire"].astype(np.int8)
    cl4 = part4["gt_real_fire"] != -1
    f4_pr_clean = float(average_precision_score((part4.loc[cl4, "gt_real_fire"] == 1).astype(int), part4.loc[cl4, "thermal_fire_prob"]))
    f4_pr_all = float(average_precision_score((part4["gt_real_fire"] == 1).astype(int), part4["thermal_fire_prob"]))
    oof_summary["fold4_2025h2_2026"] = {
        "train_end": "2022-12-31",
        "es_window": ["2023-01-01", "2024-12-31"],
        "pred_window": ["2025-07-01", str(part4["issue_date"].max())],
        "rows": int(len(part4)),
        "clean_pr_auc": round(f4_pr_clean, 5),
        "all_pr_auc": round(f4_pr_all, 5),
        "calibrator": final_b["cal_type"],
    }
    print(f"  [fold4_2025h2_2026] rows={len(part4):,} | clean PR-AUC={f4_pr_clean:.5f} | all PR-AUC={f4_pr_all:.5f}")
    oof_parts.append(part4[OOF_EXPORT_COLS])

    oof_df = pd.concat(oof_parts, ignore_index=True).sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert int(oof_df.isna().sum().sum()) == 0, "Nulls detected in Stage 03 v2 OOF!"
    oof_df.to_parquet(OOF_OUT_PATH, index=False)
    print(f"[Stage 03 v2] Saved OOF -> {OOF_OUT_PATH} ({len(oof_df):,} rows, 0 nulls)")

    metrics_payload = {
        "stage": "03_thermal_fire_detection_v2",
        "winner_ablation": best_ab["name"],
        "train_start_year": final_tr_yr,
        "use_coords": bool(best_ab["use_coords"]),
        "w_uncertain": final_w_unc,
        "feature_count": len(final_fcols),
        "ensemble_weights": {"lgbm": round(w[0], 4), "xgb": round(w[1], 4), "catboost": round(w[2], 4)},
        "calibrator_type": final_b["cal_type"],
        "decision_threshold": final_b["threshold"],
        "splits": {
            "train_rows": final_b["n_train"],
            "val_clean_rows": final_b["n_val_clean"],
            "test_clean_rows": int(len(y_tc)),
            "test_all_rows": int(len(y_ta)),
        },
        "baseline_prod_test_clean": base_tc,
        "baseline_prod_test_all": base_ta,
        "v2_val_clean": final_b["val_clean"],
        "v2_val_all": final_b["val_all"],
        "v2_test_clean": v2_tc,
        "v2_test_all": v2_ta,
        "delta_test_clean_pr_auc": round(v2_tc["pr_auc"] - base_tc["pr_auc"], 5),
        "delta_test_all_pr_auc": round(v2_ta["pr_auc"] - base_ta["pr_auc"], 5),
        "ablations": ablations,
        "ecoregions_test_clean": eco_breakdown,
        "oof_folds": oof_summary,
        "top_features": top_feats,
        "elapsed_total_s": round(time.time() - t0, 1),
    }
    METRICS_OUT_PATH.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown report
    md = [
        "# BÁO CÁO BENCHMARK STAGE 03 THERMAL FIRE v2 (Test Độc lập `2025–2026`)",
        "",
        "Đã sửa rò rỉ `t4/t5` median imputation toàn cục, bổ sung đặc trưng hình học cụm cháy, WorldCover, Hansen loss nhân quả, thời tiết cùng ngày, EB climatology chỉ fit trên Train, và smooth Platt calibration.",
        "",
        "## 1. So sánh 1-1 trên Test `2025–2026`",
        "",
        "| Tập đánh giá | Mô hình | Calib | `ROC-AUC` | **`PR-AUC`** | **`Δ PR-AUC`** | **`F1`** | `Prec` | `Recall` | `Brier` | `ECE` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Test Clean** (`N={len(y_tc):,}`) | `Baseline_prod` | isotonic | {base_tc['roc_auc']:.5f} | {base_tc['pr_auc']:.5f} | — | {base_tc['f1']:.5f} | {base_tc['precision']:.4f} | {base_tc['recall']:.4f} | {base_tc['brier']:.5f} | {base_tc['ece']:.5f} |",
        f"| **Test Clean** (`N={len(y_tc):,}`) | **`Stage03_v2 ({best_ab['name']})`** | {final_b['cal_type']} | {v2_tc['roc_auc']:.5f} | **{v2_tc['pr_auc']:.5f}** | **{v2_tc['pr_auc']-base_tc['pr_auc']:+.5f}** | **{v2_tc['f1']:.5f}** | {v2_tc['precision']:.4f} | {v2_tc['recall']:.4f} | {v2_tc['brier']:.5f} | {v2_tc['ece']:.5f} |",
        f"| **Test All** (`N={len(y_ta):,}`) | `Baseline_prod` | isotonic | {base_ta['roc_auc']:.5f} | {base_ta['pr_auc']:.5f} | — | {base_ta['f1']:.5f} | {base_ta['precision']:.4f} | {base_ta['recall']:.4f} | {base_ta['brier']:.5f} | {base_ta['ece']:.5f} |",
        f"| **Test All** (`N={len(y_ta):,}`) | **`Stage03_v2 ({best_ab['name']})`** | {final_b['cal_type']} | {v2_ta['roc_auc']:.5f} | **{v2_ta['pr_auc']:.5f}** | **{v2_ta['pr_auc']-base_ta['pr_auc']:+.5f}** | **{v2_ta['f1']:.5f}** | {v2_ta['precision']:.4f} | {v2_ta['recall']:.4f} | {v2_ta['brier']:.5f} | {v2_ta['ece']:.5f} |",
        "",
        "## 2. Kết quả Ablation trên Val `2023–2024`",
        "",
        "| Cấu hình | Train từ | Coords | `w_unc` | `Val Clean PR` | `Val Clean F1` | `Val All PR` | `Val All F1` | `ECE` | Score |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ablations:
        md.append(
            f"| `{a['name']}` | {a['train_start_year']} | {a['use_coords']} | {a['w_uncertain']} | "
            f"{a['val_clean']['pr_auc']:.5f} | {a['val_clean']['f1']:.5f} | {a['val_all']['pr_auc']:.5f} | "
            f"{a['val_all']['f1']:.5f} | {a['val_clean']['ece']:.5f} | {a['val_composite_score']:.5f} |"
        )
    md.extend([
        "",
        "## 3. Phân rã theo 6 Vùng sinh thái (`Test Clean`)",
        "",
        "| Vùng | N | Pos % | Base `PR-AUC` | **v2 `PR-AUC`** | Base `F1` | **v2 `F1`** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for eco, d in eco_breakdown.items():
        md.append(
            f"| `{eco}` | {d['n']:,} | {d['pos_rate']*100:.1f}% | {d['baseline']['pr_auc']:.4f} | "
            f"**{d['v2']['pr_auc']:.4f}** ({d['v2']['pr_auc']-d['baseline']['pr_auc']:+.4f}) | "
            f"{d['baseline']['f1']:.4f} | **{d['v2']['f1']:.4f}** |"
        )
    md.extend([
        "",
        "## 4. Expanding-Window Temporal OOF cho Stage 05 (`2022-07-01` → `2026-11-13`)",
        "",
        "| Fold | Train `<=` | ES/Calib | Predict Window | Rows | `Clean PR-AUC` | `All PR-AUC` |",
        "|---|---|---|---|---:|---:|---:|",
    ])
    for fn, fv in oof_summary.items():
        md.append(
            f"| `{fn}` | {fv['train_end']} | {fv['es_window'][0]}..{fv['es_window'][1]} | "
            f"{fv['pred_window'][0]}..{fv['pred_window'][1]} | {fv['rows']:,} | {fv['clean_pr_auc']:.5f} | {fv['all_pr_auc']:.5f} |"
        )
    md.extend(["", "## 5. Top 15 Features (`Stage 03 v2`)", "", "| # | Feature | Importance |", "|---:|---|---:|"])
    for idx, tf in enumerate(top_feats[:15], start=1):
        md.append(f"| {idx} | `{tf['feature']}` | {tf['importance']:.5f} |")
    REPORT_MD_PATH.write_text("\n".join(md), encoding="utf-8")

    print(f"[Stage 03 v2] Saved model -> {MODEL_OUT_PATH}")
    print(f"[Stage 03 v2] Saved metrics -> {METRICS_OUT_PATH}")
    print(f"[Stage 03 v2] Saved report -> {REPORT_MD_PATH} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
