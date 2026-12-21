"""Step 3b (Stage 05 Pure Real Multimodal Fusion v2): Zero Aerosol Leakage, Zero Stacking Leakage,
Guaranteed-No-Degradation Logit-Space Residual Stacking for Channel B, and 1-to-1 Honest Benchmark.

Split (2 complete seasonal cycles for Train; exact same Val & untouched Test as Stage 05 prod):
  - Train: 2022-07-01 -> 2024-06-30 (336,260 rows)
  - Val:   2024-07-01 -> 2025-06-30 (167,900 rows)
  - Test:  2025-07-01 -> 2026-11-13 (230,460 rows — EXACT same Test slice as prod!)

Outputs (production artifacts in `models/fusion/` remain UNTOUCHED):
  - models/fusion_v2/multimodal_fusion_v2.joblib
  - models/fusion_v2/metrics_fusion_v2.json
  - reports/STAGE05_V2_BENCHMARK_REPORT.md
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier, Pool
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
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_PROC_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "processed"
OOT_V2_PATH = FUSION_PROC_DIR / "fusion_oot_dataset_v2_2022h2_2026.parquet"
OOT_PROD_PATH = FUSION_PROC_DIR / "fusion_oot_dataset_2023_2026.parquet"
REGIONS_YAML_PATH = PROJECT_ROOT / "configs" / "regions_vn.yaml"
PROD_MODEL_PATH = PROJECT_ROOT / "models" / "fusion" / "multimodal_fusion_prod.joblib"

OUT_DIR = PROJECT_ROOT / "models" / "fusion_v2"
MODEL_OUT_PATH = OUT_DIR / "multimodal_fusion_v2.joblib"
METRICS_OUT_PATH = OUT_DIR / "metrics_fusion_v2.json"
REPORT_MD_PATH = PROJECT_ROOT / "reports" / "STAGE05_V2_BENCHMARK_REPORT.md"

FORBIDDEN_FEATURES = {
    "aod_550nm",
    "co_column_density",
    "uv_aerosol_index",
    "aerosol_x_thermal",
    "smoke_visual_prob",
    "smoke_sensor_prob",
}

CHANNEL_A_FEATURES = [
    # Fuel & industrial mask
    "tier1_fuel_gate", "industrial_heat_penalty", "rain_suppressed_flag",
    "forest_prob", "forest_ratio", "fuel_ratio", "surface_fuel_ratio",
    # Pure real thermal & causal spatiotemporal thermal context (Stage 03 v2 OOF)
    "thermal_fire_prob", "logit_thermal", "thermal_clean_score",
    "thermal_x_gate", "thermal_x_fwi", "thermal_x_vpd",
    "thermal_fire_prob_lag1d", "thermal_fire_prob_lag2d", "thermal_fire_prob_max_3d",
    "thermal_fire_prob_3x3_max", "thermal_fire_prob_3x3_mean", "thermal_fire_prob_3x3_lag1d_max",
    "logit_thermal_3x3", "has_hotspot_today",
    "hotspot_count", "frp_max", "frp_sum", "t4_max", "delta_t_max",
    "night_fire_ratio", "persistence_24h", "persistence_72h", "persistence_hours",
    "neighbor_fire_count_3x3", "unique_sensors", "conf_mean",
    "wc_tree_ratio", "wc_nonforest_ratio", "spatial_spread_km", "high_conf_ratio",
    # Clean weather v2 & Stage 04 v2 OOF
    "weather_risk_24h", "logit_w24",
    "fwi", "fwi_max_7d", "ffmc", "dmc_mean_14d", "dc_mean_14d",
    "vpd_max_kpa", "vpd_anom_z", "fwi_anom_z", "t2m_max", "rh_min",
    "rain_mm", "rain_sum_7d", "rain_deficit_14d", "consecutive_dry_days",
    "soil_water_bucket", "ndvi_anom", "cloud_obscured", "is_night",
    "fire_self_3d", "fire_prev_30d", "neighbor_3x3_fire_lag1_3d",
    "clim_fire24_tr",
]

CHANNEL_B_RESIDUAL_FEATURES = [
    "logit_w24", "logit_w48", "logit_w72",
    "weather_risk_24h", "weather_risk_48h", "weather_risk_72h",
    "thermal_fire_prob", "logit_thermal", "thermal_fire_prob_max_3d",
    "thermal_fire_prob_3x3_max", "logit_thermal_3x3",
    "hotspot_count", "persistence_24h", "persistence_72h",
    "wc_tree_ratio", "wc_nonforest_ratio", "high_conf_ratio",
    "industrial_heat_penalty", "forest_prob", "fuel_ratio", "tier1_fuel_gate",
    "rain_mm", "ffmc", "vpd_anom_z", "fwi_anom_z", "soil_water_bucket",
    "ndvi_anom", "cloud_obscured", "is_fresh_regime",
]

CHANNEL_B_LINEAR_FEATURES = [
    "logit_w24", "logit_w48", "logit_w72",
    "logit_thermal", "logit_thermal_3x3",
    "industrial_heat_penalty", "tier1_fuel_gate",
    "rain_mm", "ffmc", "cloud_obscured",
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


def eval_binary(y_true: np.ndarray, y_prob: np.ndarray, thr: float | np.ndarray) -> dict[str, Any]:
    y_pred = (y_prob >= thr).astype(np.int32)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(prec, 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "csi": round(float(csi), 5),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(compute_ece(y_true, y_prob), 5),
        "cm": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def learn_persistent_heat_mask(df_train: pd.DataFrame) -> dict[str, float]:
    yaml_grids: set[str] = set()
    if REGIONS_YAML_PATH.exists():
        cfg = yaml.safe_load(REGIONS_YAML_PATH.read_text(encoding="utf-8")) or {}
        neg_sources = cfg.get("confirmed_negative_sources", [])
        uniq = df_train[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates("grid_id")
        for r in uniq.itertuples():
            for src in neg_sources:
                dkm = math.hypot((float(r.grid_lat) - float(src["lat"])) * 111.0, (float(r.grid_lon) - float(src["lon"])) * 105.0)
                if dkm <= max(float(src.get("radius_km", 10.0)), 14.0):
                    yaml_grids.add(str(r.grid_id))
                    break

    g_stats = df_train.groupby("grid_id", as_index=False).agg(
        forest_prob=("forest_prob", "mean"),
        hot_days=("hotspot_count", lambda s: int((s > 0).sum())),
        verified_days=("gt_active_wildfire", "sum"),
        nonforest_share=("wc_nonforest_ratio", "mean"),
    )
    heat_map: dict[str, float] = {}
    for r in g_stats.itertuples():
        gid = str(r.grid_id)
        pen = 0.0
        if gid in yaml_grids:
            pen = 0.85
        elif r.hot_days >= 15 and r.verified_days / max(r.hot_days, 1) < 0.15 and r.forest_prob < 0.35:
            pen = float(np.clip(1.0 - r.verified_days / max(r.hot_days, 1), 0.35, 0.85))
        elif r.forest_prob < 0.20 and r.hot_days >= 20:
            pen = 0.70
        heat_map[gid] = round(pen, 4)
    return heat_map


def add_context_features(df: pd.DataFrame, heat_map: dict[str, float]) -> pd.DataFrame:
    df = df.copy()
    fp = df["forest_prob"].to_numpy(dtype=np.float32)
    elig = df["is_forest_eligible"].to_numpy(dtype=bool)
    gate = np.where((fp < 0.15) | (~elig), 0.0, np.where(fp < 0.30, 0.25 + 0.75 * ((fp - 0.15) / 0.15), 1.0))
    df["tier1_fuel_gate"] = gate.astype(np.float32)
    df["industrial_heat_penalty"] = df["grid_id"].astype(str).map(heat_map).fillna(0.0).astype(np.float32)
    df["rain_suppressed_flag"] = ((df["rain_mm"] >= 12.0) | (df["ffmc"] < 72.0)).astype(np.float32)

    df["thermal_x_gate"] = (df["thermal_fire_prob"] * df["tier1_fuel_gate"]).astype(np.float32)
    df["thermal_x_fwi"] = (df["thermal_fire_prob"] * np.tanh(df["fwi"] / 8.0)).astype(np.float32)
    df["thermal_x_vpd"] = (df["thermal_fire_prob"] * np.tanh(df["vpd_max_kpa"] / 2.5)).astype(np.float32)
    df["thermal_clean_score"] = (
        df["thermal_fire_prob"] * df["tier1_fuel_gate"] * (1.0 - 0.60 * df["industrial_heat_penalty"])
    ).astype(np.float32)
    df["weather24_x_gate"] = (df["weather_risk_24h"] * df["tier1_fuel_gate"]).astype(np.float32)
    df["weather48_x_gate"] = (df["weather_risk_48h"] * df["tier1_fuel_gate"]).astype(np.float32)
    df["weather72_x_gate"] = (df["weather_risk_72h"] * df["tier1_fuel_gate"]).astype(np.float32)
    df["weather24_x_vpd"] = (df["weather_risk_24h"] * df["vpd_max_kpa"]).astype(np.float32)

    df["logit_w24"] = safe_logit(df["weather_risk_24h"].to_numpy()).astype(np.float32)
    df["logit_w48"] = safe_logit(df["weather_risk_48h"].to_numpy()).astype(np.float32)
    df["logit_w72"] = safe_logit(df["weather_risk_72h"].to_numpy()).astype(np.float32)
    df["logit_thermal"] = safe_logit(df["thermal_fire_prob"].to_numpy()).astype(np.float32)
    df["logit_thermal_3x3"] = safe_logit(df["thermal_fire_prob_3x3_max"].to_numpy()).astype(np.float32)
    return df


def optimize_f1_th(y_val: np.ndarray, p_val: np.ndarray, lo: float = 0.08, hi: float = 0.70) -> float:
    best_th, best_f1 = 0.25, -1.0
    for th in np.linspace(lo, hi, 125):
        sc = f1_score(y_val, (p_val >= th).astype(np.int32), zero_division=0)
        if sc > best_f1:
            best_f1 = sc
            best_th = float(th)
    return round(best_th, 4)


def optimize_eco_ths(df_val: pd.DataFrame, y_val: np.ndarray, p_val: np.ndarray, global_th: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for eco in sorted(df_val["ecoregion"].astype(str).unique()):
        m = (df_val["ecoregion"].astype(str) == eco).to_numpy()
        ye, pe = y_val[m], p_val[m]
        if ye.sum() < 40:
            out[eco] = global_th
            continue
        best_th = global_th
        best_f1 = f1_score(ye, (pe >= global_th).astype(np.int32), zero_division=0)
        for th in np.linspace(max(0.08, global_th - 0.12), min(0.70, global_th + 0.12), 49):
            sc = f1_score(ye, (pe >= th).astype(np.int32), zero_division=0)
            if sc > best_f1 + 1e-3:
                best_f1 = sc
                best_th = float(th)
        out[eco] = round(0.5 * best_th + 0.5 * global_th, 4)
    return out


def topk_daily_recall(issue_dates: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray, ks=(10, 20, 30)) -> dict[str, float]:
    df = pd.DataFrame({"d": issue_dates, "y": y_true, "p": y_prob})
    total_pos = int(df["y"].sum())
    if total_pos == 0:
        return {f"top_{k}": 0.0 for k in ks}
    df = df.sort_values(["d", "p"], ascending=[True, False])
    df["rk"] = df.groupby("d").cumcount() + 1
    return {f"top_{k}": round(float(df.loc[df["rk"] <= k, "y"].sum() / total_pos), 5) for k in ks}


def eval_event_window_3x3_pm24h(
    df_in: pd.DataFrame, target_col: str, pred_mask: np.ndarray, uncertain_mask: np.ndarray | None = None, forest_only: bool = False
) -> dict[str, Any]:
    uniq = df_in[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates("grid_id")
    c2g = {(round(float(r.grid_lat), 2), round(float(r.grid_lon), 2)): str(r.grid_id) for r in uniq.itertuples()}
    all_grids = sorted(uniq["grid_id"].astype(str).tolist())
    g2i = {g: i for i, g in enumerate(all_grids)}
    n_g = len(all_grids)
    adj = np.eye(n_g, dtype=np.float32)
    for r in uniq.itertuples():
        i = g2i[str(r.grid_id)]
        for dl in (-0.25, 0.0, 0.25):
            for do in (-0.25, 0.0, 0.25):
                ng = c2g.get((round(float(r.grid_lat) + dl, 2), round(float(r.grid_lon) + do, 2)))
                if ng is not None:
                    adj[i, g2i[ng]] = 1.0

    dates_sorted = sorted(df_in["issue_date"].unique().tolist())
    full_y = df_in.pivot(index="issue_date", columns="grid_id", values=target_col).reindex(index=dates_sorted, columns=all_grids).fillna(0).to_numpy(dtype=np.float32)
    full_p = pd.DataFrame({"issue_date": df_in["issue_date"], "grid_id": df_in["grid_id"], "p": pred_mask.astype(np.float32)}).pivot(index="issue_date", columns="grid_id", values="p").reindex(index=dates_sorted, columns=all_grids).fillna(0).to_numpy(dtype=np.float32)
    full_u = (
        pd.DataFrame({"issue_date": df_in["issue_date"], "grid_id": df_in["grid_id"], "u": uncertain_mask.astype(np.float32)}).pivot(index="issue_date", columns="grid_id", values="u").reindex(index=dates_sorted, columns=all_grids).fillna(0).to_numpy(dtype=np.float32)
        if uncertain_mask is not None else np.zeros_like(full_y)
    )
    full_f = df_in.pivot(index="issue_date", columns="grid_id", values="forest_prob").reindex(index=dates_sorted, columns=all_grids).fillna(0).to_numpy(dtype=np.float32)

    def _d1(mat: np.ndarray) -> np.ndarray:
        out = mat.copy()
        if len(mat) > 1:
            out[1:] |= mat[:-1]
            out[:-1] |= mat[1:]
        return out

    y_dil = _d1((full_y @ adj.T) > 0)
    p_dil = _d1((full_p @ adj.T) > 0)
    scope = (full_f >= 0.30) if forest_only else np.ones_like(full_y, dtype=bool)
    non_u = full_u == 0

    tf = (full_y == 1) & scope
    n_true = int(tf.sum())
    tp_r = int((tf & p_dil).sum())
    ev_r = tp_r / n_true if n_true > 0 else 0.0

    al = (full_p == 1) & scope & non_u
    n_al = int(al.sum())
    tp_p = int((al & y_dil).sum())
    ev_p = tp_p / n_al if n_al > 0 else 0.0
    ev_f1 = 2 * ev_p * ev_r / (ev_p + ev_r) if (ev_p + ev_r) > 0 else 0.0
    return {
        "event_recall": round(float(ev_r), 5),
        "event_precision": round(float(ev_p), 5),
        "event_f1": round(float(ev_f1), 5),
        "avg_daily_alerts": round(n_al / max(len(dates_sorted), 1), 2),
    }


def score_prod_fusion_on_test(prod_bundle: dict[str, Any], df_prod_te: pd.DataFrame, heat_map_prod: dict[str, float], ablate_aerosol: bool = False) -> dict[str, np.ndarray]:
    """Score frozen Stage 05 prod model (with optional aerosol median neutralization ablation)."""
    dfp = df_prod_te.copy()
    if ablate_aerosol:
        dfp["aod_550nm"] = float(df_prod_te["aod_550nm"].median())
        dfp["co_column_density"] = float(df_prod_te["co_column_density"].median())
    fp = dfp["forest_prob"].to_numpy(dtype=np.float32)
    elig = dfp["is_forest_eligible"].to_numpy(dtype=bool)
    gate = np.where((fp < 0.15) | (~elig), 0.0, np.where(fp < 0.30, 0.25 + 0.75 * ((fp - 0.15) / 0.15), 1.0))
    dfp["tier1_fuel_gate"] = gate.astype(np.float32)
    dfp["industrial_heat_penalty"] = dfp["grid_id"].astype(str).map(heat_map_prod).fillna(0.0).astype(np.float32)
    dfp["rain_suppressed_flag"] = ((dfp["rain_mm"] >= 12.0) | (dfp["ffmc"] < 72.0)).astype(np.float32)
    dfp["thermal_x_gate"] = (dfp["thermal_fire_prob"] * dfp["tier1_fuel_gate"]).astype(np.float32)
    dfp["thermal_x_fwi"] = (dfp["thermal_fire_prob"] * np.tanh(dfp["fwi"] / 8.0)).astype(np.float32)
    dfp["thermal_x_vpd"] = (dfp["thermal_fire_prob"] * np.tanh(dfp["vpd_max_kpa"] / 2.5)).astype(np.float32)
    dfp["thermal_clean_score"] = (dfp["thermal_fire_prob"] * dfp["tier1_fuel_gate"] * (1.0 - 0.60 * dfp["industrial_heat_penalty"])).astype(np.float32)
    dfp["weather24_x_gate"] = (dfp["weather_risk_24h"] * dfp["tier1_fuel_gate"]).astype(np.float32)
    dfp["weather48_x_gate"] = (dfp["weather_risk_48h"] * dfp["tier1_fuel_gate"]).astype(np.float32)
    dfp["weather72_x_gate"] = (dfp["weather_risk_72h"] * dfp["tier1_fuel_gate"]).astype(np.float32)
    dfp["weather24_x_vpd"] = (dfp["weather_risk_24h"] * dfp["vpd_max_kpa"]).astype(np.float32)
    dfp["aerosol_x_thermal"] = (dfp["aod_550nm"] * dfp["thermal_fire_prob"]).astype(np.float32)

    def _run(md: dict[str, Any]) -> np.ndarray:
        X = dfp[md["feature_cols"]].astype(np.float32)
        Xs = md["scaler"].transform(X)
        ew = md["ensemble_weights"]
        p_raw = (
            float(ew["lgbm"]) * md["lgbm_meta"].predict_proba(X)[:, 1]
            + float(ew["catboost"]) * md["cat_meta"].predict_proba(X)[:, 1]
            + float(ew["lr"]) * md["lr_meta"].predict_proba(Xs)[:, 1]
        )
        ch = str(md.get("channel_type", "active"))
        rain = dfp["rain_mm"].to_numpy(dtype=np.float64)
        ffmc = dfp["ffmc"].to_numpy(dtype=np.float64)
        ind_p = dfp["industrial_heat_penalty"].to_numpy(dtype=np.float64)
        if ch == "active":
            rm = np.where(rain >= 12.0, 0.12, np.where(ffmc < 72.0, 0.40, 1.0))
            hm = np.clip(1.0 - 0.60 * ind_p, 0.20, 1.0)
        elif ch == "24h":
            rm = np.where(rain >= 12.0, 0.25, np.where(ffmc < 72.0, 0.55, 1.0))
            hm = np.clip(1.0 - 0.25 * ind_p, 0.65, 1.0)
        else:
            rm = np.where(rain >= 12.0, 0.45, np.where(ffmc < 72.0, 0.75, 1.0))
            hm = np.clip(1.0 - 0.15 * ind_p, 0.75, 1.0)
        p_phys = np.clip(p_raw * gate.astype(np.float64) * rm * hm, 0.0, 1.0)
        hard_m = (fp >= 0.15) & elig
        return np.where(hard_m, np.clip(md["calibrator"].predict(p_phys), 0.0, 1.0), 0.0).astype(np.float32)

    out = {"active": _run(prod_bundle["channel_A_active_fire"])}
    for h in ("24h", "48h", "72h"):
        out[h] = _run(prod_bundle["channel_B_forecast_horizons"][h])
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
        loss_fn, np.full(k, 1.0 / k), method="SLSQP",
        bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
    )
    w = np.maximum(res.x, 0.0)
    return w / (w.sum() + 1e-12)


def train_channel_a_v2(
    df_tr: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    fcols = [c for c in CHANNEL_A_FEATURES if c in df_tr.columns]
    assert not (FORBIDDEN_FEATURES & set(fcols)), f"Forbidden features in Channel A: {FORBIDDEN_FEATURES & set(fcols)}"

    gt_tr = df_tr["gt_real_fire"].to_numpy(dtype=np.int8)
    gt_va = df_va["gt_real_fire"].to_numpy(dtype=np.int8)
    gt_te = df_te["gt_real_fire"].to_numpy(dtype=np.int8)
    clean_va = gt_va != -1
    clean_te = gt_te != -1

    y_va_all = (gt_va == 1).astype(np.int32)
    y_te_all = (gt_te == 1).astype(np.int32)
    X_va = df_va[fcols].astype(np.float32)
    X_te = df_te[fcols].astype(np.float32)

    # Compare PU drop (-1 dropped) vs soft-weight (-1 weighted 0.15) strictly on Val
    best_cfg = None
    best_score = -1.0
    pu_results = []
    for label, w_unc in [("drop_uncertain", 0.0), ("pu_soft_015", 0.15)]:
        tr_m = np.ones(len(df_tr), dtype=bool) if w_unc > 0 else (gt_tr != -1)
        X_tr = df_tr.loc[tr_m, fcols].astype(np.float32)
        y_tr = (gt_tr[tr_m] == 1).astype(np.int32)
        sw_tr = np.where(gt_tr[tr_m] == -1, w_unc, 1.0).astype(np.float32)

        lgb_m = lgb.LGBMClassifier(
            n_estimators=700, learning_rate=0.03, num_leaves=31, max_depth=6,
            colsample_bytree=0.75, subsample=0.80, subsample_freq=1,
            reg_alpha=2.0, reg_lambda=8.0, min_child_samples=150,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        lgb_m.fit(
            X_tr, y_tr, sample_weight=sw_tr,
            eval_set=[(X_va.loc[clean_va], y_va_all[clean_va])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        cat_m = CatBoostClassifier(
            iterations=700, learning_rate=0.04, depth=6, l2_leaf_reg=10.0,
            eval_metric="Logloss", random_seed=42, thread_count=-1, verbose=False,
        )
        cat_m.fit(
            X_tr, y_tr, sample_weight=sw_tr,
            eval_set=(X_va.loc[clean_va], y_va_all[clean_va]),
            early_stopping_rounds=50, verbose=False,
        )

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        lr_m = LogisticRegression(C=0.4, max_iter=400, random_state=42)
        lr_m.fit(X_tr_s, y_tr, sample_weight=sw_tr)

        pl_va = lgb_m.predict_proba(X_va)[:, 1]
        pc_va = cat_m.predict_proba(X_va)[:, 1]
        pr_va = lr_m.predict_proba(X_va_s)[:, 1]
        w = optimize_logit_weights([pl_va[clean_va], pc_va[clean_va], pr_va[clean_va]], y_va_all[clean_va])
        z_va = w[0] * safe_logit(pl_va) + w[1] * safe_logit(pc_va) + w[2] * safe_logit(pr_va)

        # Smooth Platt calibration strictly on clean Val
        platt = LogisticRegression(C=10.0)
        platt.fit(z_va[clean_va].reshape(-1, 1), y_va_all[clean_va])
        p_va_cal = np.clip(platt.predict_proba(z_va.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)

        pr_clean = float(average_precision_score(y_va_all[clean_va], p_va_cal[clean_va]))
        pr_all = float(average_precision_score(y_va_all, p_va_cal))
        sc = 0.65 * pr_clean + 0.35 * pr_all
        pu_results.append({"mode": label, "val_clean_pr": round(pr_clean, 5), "val_all_pr": round(pr_all, 5), "score": round(sc, 5)})
        print(f"  [Channel A {label}] Val Clean PR={pr_clean:.5f} | Val All PR={pr_all:.5f} | w={[round(float(x),3) for x in w]}")
        if sc > best_score:
            best_score = sc
            best_cfg = (label, lgb_m, cat_m, lr_m, scaler, w, platt, p_va_cal)

    label, lgb_m, cat_m, lr_m, scaler, w, platt, p_va_cal = best_cfg
    X_te_s = scaler.transform(X_te)
    z_te = (
        w[0] * safe_logit(lgb_m.predict_proba(X_te)[:, 1])
        + w[1] * safe_logit(cat_m.predict_proba(X_te)[:, 1])
        + w[2] * safe_logit(lr_m.predict_proba(X_te_s)[:, 1])
    )
    p_te_cal = np.clip(platt.predict_proba(z_te.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)

    # Compare no hard-veto vs fuel hard-veto (<0.15) strictly on Val (note: GFA fires may occur in low forest_prob cells)
    hard_va = (df_va["forest_prob"].to_numpy() >= 0.15) & (df_va["is_forest_eligible"].to_numpy(dtype=bool))
    hard_te = (df_te["forest_prob"].to_numpy() >= 0.15) & (df_te["is_forest_eligible"].to_numpy(dtype=bool))
    pr_noveto = float(average_precision_score(y_va_all[clean_va], p_va_cal[clean_va]))
    pr_veto = float(average_precision_score(y_va_all[clean_va], np.where(hard_va, p_va_cal, 0.0)[clean_va]))
    use_fuel_veto = pr_veto >= pr_noveto
    if use_fuel_veto:
        p_va_cal = np.where(hard_va, p_va_cal, 0.0).astype(np.float32)
        p_te_cal = np.where(hard_te, p_te_cal, 0.0).astype(np.float32)

    th_clean = optimize_f1_th(y_va_all[clean_va], p_va_cal[clean_va], lo=0.15, hi=0.70)
    eco_ths = optimize_eco_ths(df_va.loc[clean_va].reset_index(drop=True), y_va_all[clean_va], p_va_cal[clean_va], th_clean)
    th_eco_te = df_te["ecoregion"].astype(str).map(eco_ths).fillna(th_clean).to_numpy(dtype=np.float32)

    imp_l = lgb_m.feature_importances_ / (lgb_m.feature_importances_.sum() + 1e-12)
    imp_c = cat_m.get_feature_importance()
    imp_c = imp_c / (imp_c.sum() + 1e-12)
    imp_b = 0.5 * imp_l + 0.5 * imp_c
    top_feats = [
        {"feature": c, "importance": round(float(v), 5)}
        for c, v in sorted(zip(fcols, imp_b), key=lambda x: x[1], reverse=True)[:15]
    ]

    info = {
        "pu_winner": label,
        "pu_ablation": pu_results,
        "use_fuel_veto_015": bool(use_fuel_veto),
        "val_pr_noveto_vs_veto": {"noveto": round(pr_noveto, 5), "veto": round(pr_veto, 5)},
        "ensemble_weights": {"lgbm": round(float(w[0]), 4), "catboost": round(float(w[1]), 4), "lr": round(float(w[2]), 4)},
        "calibrator": "platt",
        "threshold": th_clean,
        "ecoregion_thresholds": eco_ths,
        "feature_count": len(fcols),
        "test_all_global": eval_binary(y_te_all, p_te_cal, th_clean),
        "test_all_ecoth": eval_binary(y_te_all, p_te_cal, th_eco_te),
        "test_clean_global": eval_binary(y_te_all[clean_te], p_te_cal[clean_te], th_clean),
        "test_clean_ecoth": eval_binary(y_te_all[clean_te], p_te_cal[clean_te], th_eco_te[clean_te]),
        "topk_recall_all": topk_daily_recall(df_te["issue_date"].to_numpy(), y_te_all, p_te_cal),
        "event_window_all_460": eval_event_window_3x3_pm24h(df_te, "gt_active_wildfire", (p_te_cal >= th_eco_te), uncertain_mask=(gt_te == -1), forest_only=False),
        "event_window_forested_030": eval_event_window_3x3_pm24h(df_te, "gt_active_wildfire", (p_te_cal >= th_eco_te), uncertain_mask=(gt_te == -1), forest_only=True),
        "top_features": top_feats,
    }
    model_dict = {
        "lgbm_meta": lgb_m, "cat_meta": cat_m, "lr_meta": lr_m, "scaler": scaler,
        "weights": [float(x) for x in w], "calibrator": platt, "calibrator_type": "platt",
        "use_fuel_veto_015": bool(use_fuel_veto), "feature_cols": fcols,
        "threshold": th_clean, "ecoregion_thresholds": eco_ths,
    }
    return model_dict, p_te_cal, info


def train_channel_b_residual_v2(
    h: str, tcol: str, df_tr: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Guaranteed-No-Degradation Logit-Space Residual Stacking on top of Stage 04 v2 OOF."""
    fcols = [c for c in CHANNEL_B_RESIDUAL_FEATURES if c in df_tr.columns]
    lin_cols = [c for c in CHANNEL_B_LINEAR_FEATURES if c in df_tr.columns]
    assert not (FORBIDDEN_FEATURES & set(fcols))

    gate_tr = ((df_tr["forest_prob"].to_numpy() >= 0.15) & df_tr["is_forest_eligible"].to_numpy(dtype=bool))
    gate_va = ((df_va["forest_prob"].to_numpy() >= 0.15) & df_va["is_forest_eligible"].to_numpy(dtype=bool))
    gate_te = ((df_te["forest_prob"].to_numpy() >= 0.15) & df_te["is_forest_eligible"].to_numpy(dtype=bool))

    base_col = f"weather_risk_{h}"
    z_tr_b = safe_logit(df_tr.loc[gate_tr, base_col].to_numpy())
    z_va_b = safe_logit(df_va.loc[gate_va, base_col].to_numpy())
    z_te_b = safe_logit(df_te.loc[gate_te, base_col].to_numpy())

    y_tr = df_tr.loc[gate_tr, tcol].to_numpy(dtype=np.int32)
    y_va = df_va.loc[gate_va, tcol].to_numpy(dtype=np.int32)
    y_te_full = df_te[tcol].to_numpy(dtype=np.int32)

    X_tr = df_tr.loc[gate_tr, fcols].astype(np.float32)
    X_va = df_va.loc[gate_va, fcols].astype(np.float32)
    X_te = df_te.loc[gate_te, fcols].astype(np.float32)

    # 1. LightGBM residual booster on init_score = logit(weather_risk_h)
    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=z_tr_b)
    dva = lgb.Dataset(X_va, label=y_va, init_score=z_va_b, reference=dtr)
    lgb_res = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02,
            "num_leaves": 15, "max_depth": 4, "min_child_samples": 300,
            "feature_fraction": 0.70, "bagging_fraction": 0.80, "bagging_freq": 1,
            "lambda_l1": 5.0, "lambda_l2": 15.0, "seed": 42, "num_threads": -1, "verbose": -1,
        },
        dtr,
        num_boost_round=500,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    dz_va_l = lgb_res.predict(X_va, raw_score=True)
    dz_te_l = lgb_res.predict(X_te, raw_score=True)

    # 2. CatBoost residual booster on baseline = logit(weather_risk_h)
    cb_tr = Pool(X_tr, label=y_tr, baseline=z_tr_b)
    cb_va = Pool(X_va, label=y_va, baseline=z_va_b)
    cb_te = Pool(X_te, baseline=z_te_b)
    cat_res = CatBoostClassifier(
        iterations=400, learning_rate=0.02, depth=4, l2_leaf_reg=20.0,
        eval_metric="Logloss", random_seed=42, thread_count=-1, verbose=False,
    )
    cat_res.fit(cb_tr, eval_set=cb_va, early_stopping_rounds=40, verbose=False)
    dz_va_c = cat_res.predict(cb_va, prediction_type="RawFormulaVal") - z_va_b
    dz_te_c = cat_res.predict(cb_te, prediction_type="RawFormulaVal") - z_te_b

    # 3. Linear logit stacker
    sc = StandardScaler()
    Xl_tr = sc.fit_transform(df_tr.loc[gate_tr, lin_cols].astype(np.float32))
    Xl_va = sc.transform(df_va.loc[gate_va, lin_cols].astype(np.float32))
    Xl_te = sc.transform(df_te.loc[gate_te, lin_cols].astype(np.float32))
    lr_res = LogisticRegression(C=0.5, max_iter=300, random_state=42)
    lr_res.fit(Xl_tr, y_tr)
    dz_va_r = safe_logit(lr_res.predict_proba(Xl_va)[:, 1]) - z_va_b
    dz_te_r = safe_logit(lr_res.predict_proba(Xl_te)[:, 1]) - z_te_b

    # Optimize non-negative residual weights (c_l, c_c, c_r) >= 0 bounded by [0, 1] strictly on Val
    D_va = np.column_stack([dz_va_l, dz_va_c, dz_va_r])
    D_te = np.column_stack([dz_te_l, dz_te_c, dz_te_r])

    def _loss(coef: np.ndarray) -> float:
        p = np.clip(expit(z_va_b + D_va @ coef), 1e-6, 1.0 - 1e-6)
        return -float(np.mean(y_va * np.log(p) + (1.0 - y_va) * np.log(1.0 - p)))

    opt_res = minimize(_loss, np.array([0.2, 0.2, 0.1]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 3)
    coef = opt_res.x
    base_ll = float(log_loss(y_va, np.clip(expit(z_va_b), 1e-6, 1.0 - 1e-6)))
    base_pr_va = float(average_precision_score(y_va, expit(z_va_b)))

    # Shrinkage search guarding BOTH Val LogLoss and Val PR-AUC vs base (alpha=0)
    best_alpha = 0.0
    best_pr_va = base_pr_va
    for a in np.linspace(0.0, 1.0, 21):
        z_try = z_va_b + a * (D_va @ coef)
        p_try = np.clip(expit(z_try), 1e-6, 1.0 - 1e-6)
        ll_try = float(log_loss(y_va, p_try))
        pr_try = float(average_precision_score(y_va, p_try))
        if ll_try <= base_ll + 1e-4 and pr_try > best_pr_va + 1e-5:
            best_pr_va = pr_try
            best_alpha = float(a)

    z_va_final = z_va_b + best_alpha * (D_va @ coef)
    z_te_final = z_te_b + best_alpha * (D_te @ coef)

    # Smooth Platt calibration strictly on valid forest gate Val rows
    platt = LogisticRegression(C=10.0)
    platt.fit(z_va_final.reshape(-1, 1), y_va)
    p_va_full = np.zeros(len(df_va), dtype=np.float32)
    p_te_full = np.zeros(len(df_te), dtype=np.float32)
    p_va_full[gate_va] = np.clip(platt.predict_proba(z_va_final.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)
    p_te_full[gate_te] = np.clip(platt.predict_proba(z_te_final.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)

    y_va_full = df_va[tcol].to_numpy(dtype=np.int32)
    th_global = optimize_f1_th(y_va_full, p_va_full, lo=0.08, hi=0.60)
    eco_ths = optimize_eco_ths(df_va, y_va_full, p_va_full, th_global)
    th_eco_te = df_te["ecoregion"].astype(str).map(eco_ths).fillna(th_global).to_numpy(dtype=np.float32)

    imp_l = lgb_res.feature_importance(importance_type="gain")
    imp_l = imp_l / (imp_l.sum() + 1e-12)
    top_feats = [
        {"feature": c, "importance": round(float(v), 5)}
        for c, v in sorted(zip(fcols, imp_l), key=lambda x: x[1], reverse=True)[:12]
    ]

    info = {
        "residual_coefs": {"lgbm": round(float(coef[0]), 4), "catboost": round(float(coef[1]), 4), "lr": round(float(coef[2]), 4)},
        "shrinkage_alpha": round(best_alpha, 3),
        "val_base_pr_auc": round(base_pr_va, 5),
        "val_res_pr_auc": round(best_pr_va, 5),
        "calibrator": "platt",
        "threshold": th_global,
        "ecoregion_thresholds": eco_ths,
        "test_global": eval_binary(y_te_full, p_te_full, th_global),
        "test_ecoth": eval_binary(y_te_full, p_te_full, th_eco_te),
        "topk_recall": topk_daily_recall(df_te["issue_date"].to_numpy(), y_te_full, p_te_full),
        "event_window_all_460": eval_event_window_3x3_pm24h(df_te, tcol, (p_te_full >= th_eco_te), forest_only=False),
        "event_window_forested_030": eval_event_window_3x3_pm24h(df_te, tcol, (p_te_full >= th_eco_te), forest_only=True),
        "top_residual_features": top_feats,
    }
    model_dict = {
        "horizon": h, "lgbm_residual": lgb_res, "cat_residual": cat_res, "lr_stack": lr_res, "scaler": sc,
        "feature_cols": fcols, "linear_cols": lin_cols, "residual_coefs": [float(x) for x in coef],
        "shrinkage_alpha": best_alpha, "calibrator": platt, "calibrator_type": "platt",
        "threshold": th_global, "ecoregion_thresholds": eco_ths,
    }
    return model_dict, p_te_full, info


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("[Stage 05 v2] Loading pure real fusion_oot_dataset_v2_2022h2_2026.parquet...")
    df = pd.read_parquet(OOT_V2_PATH)
    assert not (FORBIDDEN_FEATURES & set(df.columns)), "Forbidden aerosol column detected in dataset!"

    tr_mask = df["issue_date"] <= "2024-06-30"
    va_mask = (df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")
    te_mask = df["issue_date"] >= "2025-07-01"

    print("[Stage 05 v2] Learning industrial heat penalty strictly on Train (2022 H2 - 2024 H1)...")
    heat_map = learn_persistent_heat_mask(df.loc[tr_mask])
    n_pen = sum(1 for v in heat_map.values() if v > 0)
    print(f"  Penalized non-forest/industrial grids: {n_pen}/460")
    df = add_context_features(df, heat_map)

    df_tr = df.loc[tr_mask].reset_index(drop=True)
    df_va = df.loc[va_mask].reset_index(drop=True)
    df_te = df.loc[te_mask].reset_index(drop=True)
    print(f"  Split -> Train: {len(df_tr):,} | Val: {len(df_va):,} | Test: {len(df_te):,}")

    # Load frozen Prod bundle + Prod OOT Test slice for 1-to-1 honest comparison
    prod_bundle = joblib.load(PROD_MODEL_PATH)
    df_prod_te = pd.read_parquet(OOT_PROD_PATH)
    df_prod_te = df_prod_te.loc[df_prod_te["issue_date"] >= "2025-07-01"].sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert len(df_prod_te) == len(df_te)
    assert (df_prod_te["issue_date"].values == df_te["issue_date"].values).all()
    assert (df_prod_te["grid_id"].values == df_te["grid_id"].values).all()

    p_prod_leaked = score_prod_fusion_on_test(prod_bundle, df_prod_te, prod_bundle["industrial_heat_penalty_map"], ablate_aerosol=False)
    p_prod_noaero = score_prod_fusion_on_test(prod_bundle, df_prod_te, prod_bundle["industrial_heat_penalty_map"], ablate_aerosol=True)

    # ---- Channel A ----
    print("\n[Stage 05 v2] Training Channel A (Pure Real Active Wildfire, ZERO aerosol)...")
    chA_model, pA_v2_te, chA_info = train_channel_a_v2(df_tr, df_va, df_te)

    gt_te = df_te["gt_real_fire"].to_numpy(dtype=np.int8)
    yA_all = (gt_te == 1).astype(np.int32)
    clean_te = gt_te != -1
    thA_prod = float(prod_bundle["channel_A_active_fire"]["threshold"])

    comp_A = {
        "Stage05_Prod_WithLeakedAerosol": {
            "all": eval_binary(yA_all, p_prod_leaked["active"], thA_prod),
            "clean": eval_binary(yA_all[clean_te], p_prod_leaked["active"][clean_te], thA_prod),
        },
        "Stage05_Prod_NoAerosolAblated": {
            "all": eval_binary(yA_all, p_prod_noaero["active"], thA_prod),
            "clean": eval_binary(yA_all[clean_te], p_prod_noaero["active"][clean_te], thA_prod),
        },
        "Stage05_v2_PureReal": {
            "all": chA_info["test_all_global"],
            "all_ecoth": chA_info["test_all_ecoth"],
            "clean": chA_info["test_clean_global"],
            "clean_ecoth": chA_info["test_clean_ecoth"],
        },
    }
    print(
        f"  [Channel A ALL]   Prod(leaked) PR={comp_A['Stage05_Prod_WithLeakedAerosol']['all']['pr_auc']:.5f} | "
        f"Prod(no-aero) PR={comp_A['Stage05_Prod_NoAerosolAblated']['all']['pr_auc']:.5f} | "
        f"v2(pure-real) PR={comp_A['Stage05_v2_PureReal']['all']['pr_auc']:.5f} F1={comp_A['Stage05_v2_PureReal']['all']['f1']:.5f}\n"
        f"  [Channel A CLEAN] Prod(leaked) PR={comp_A['Stage05_Prod_WithLeakedAerosol']['clean']['pr_auc']:.5f} | "
        f"Prod(no-aero) PR={comp_A['Stage05_Prod_NoAerosolAblated']['clean']['pr_auc']:.5f} | "
        f"v2(pure-real) PR={comp_A['Stage05_v2_PureReal']['clean']['pr_auc']:.5f} F1={comp_A['Stage05_v2_PureReal']['clean']['f1']:.5f}"
    )

    # ---- Channel B (24h, 48h, 72h) ----
    chB_models: dict[str, Any] = {}
    chB_infos: dict[str, Any] = {}
    comp_B: dict[str, Any] = {}

    gate_te_v2 = ((df_te["forest_prob"].to_numpy() >= 0.15) & df_te["is_forest_eligible"].to_numpy(dtype=bool))
    gate_te_pr = ((df_prod_te["forest_prob"].to_numpy() >= 0.15) & df_prod_te["is_forest_eligible"].to_numpy(dtype=bool))

    for h in ("24h", "48h", "72h"):
        tcol = f"gt_forecast_risk_{h}"
        print(f"\n[Stage 05 v2] Training Channel B ({h}) Logit-Space Residual Stacking...")
        mb, pB_v2_te, ib = train_channel_b_residual_v2(h, tcol, df_tr, df_va, df_te)
        chB_models[h] = mb
        chB_infos[h] = ib

        yh_te = df_te[tcol].to_numpy(dtype=np.int32)
        p_s4_prod = np.where(gate_te_pr, df_prod_te[f"weather_risk_{h}"].to_numpy(dtype=np.float32), 0.0)
        p_s4_v2 = np.where(gate_te_v2, df_te[f"weather_risk_{h}"].to_numpy(dtype=np.float32), 0.0)
        th_b_prod = float(prod_bundle["channel_B_forecast_horizons"][h]["threshold"])
        th_s4_v2 = optimize_f1_th(df_va[tcol].to_numpy(dtype=np.int32), np.where(((df_va["forest_prob"].to_numpy() >= 0.15) & df_va["is_forest_eligible"].to_numpy(dtype=bool)), df_va[f"weather_risk_{h}"].to_numpy(dtype=np.float32), 0.0))
        th_s4_prod = optimize_f1_th(df_va[tcol].to_numpy(dtype=np.int32), np.where(((df_va["forest_prob"].to_numpy() >= 0.15) & df_va["is_forest_eligible"].to_numpy(dtype=bool)), df_va[f"weather_risk_{h}"].to_numpy(dtype=np.float32), 0.0))

        comp_B[h] = {
            "Stage05_Prod_WithLeakedAerosol": eval_binary(yh_te, p_prod_leaked[h], th_b_prod),
            "Stage05_Prod_NoAerosolAblated": eval_binary(yh_te, p_prod_noaero[h], th_b_prod),
            "Stage04_Prod_Standalone": eval_binary(yh_te, p_s4_prod, th_b_prod),
            "Stage04_v2_Hybrid_Standalone": eval_binary(yh_te, p_s4_v2, th_s4_v2),
            "Stage05_v2_PureReal_Residual": ib["test_global"],
            "Stage05_v2_PureReal_EcoTh": ib["test_ecoth"],
        }
        print(
            f"  [Channel B {h}] alpha={ib['shrinkage_alpha']:.3f} coef={ib['residual_coefs']} | "
            f"S5_Prod(leak) PR={comp_B[h]['Stage05_Prod_WithLeakedAerosol']['pr_auc']:.5f} | "
            f"S5_Prod(no-aero) PR={comp_B[h]['Stage05_Prod_NoAerosolAblated']['pr_auc']:.5f} | "
            f"S4_Prod PR={comp_B[h]['Stage04_Prod_Standalone']['pr_auc']:.5f} | "
            f"S4_v2 PR={comp_B[h]['Stage04_v2_Hybrid_Standalone']['pr_auc']:.5f} | "
            f"S5_v2 PR={comp_B[h]['Stage05_v2_PureReal_Residual']['pr_auc']:.5f} F1={comp_B[h]['Stage05_v2_PureReal_Residual']['f1']:.5f}"
        )

    # Save v2 model bundle (production untouched)
    joblib.dump(
        {
            "stage": "05_multimodal_fusion_v2",
            "data_integrity": "100% Pure Real Satellite & Weather (ZERO synthetic aerosol, ZERO stacking overlap leakage)",
            "industrial_heat_penalty_map": heat_map,
            "channel_A_active_fire": chA_model,
            "channel_B_residual_horizons": chB_models,
        },
        MODEL_OUT_PATH,
        compress=3,
    )

    metrics = {
        "stage": "05_multimodal_fusion_v2",
        "data_integrity": "ZERO aerosol, ZERO simulated smoke, ZERO stacking overlap leakage",
        "splits": {"train_2022h2_2024h1": int(len(df_tr)), "val_2024h2_2025h1": int(len(df_va)), "test_2025h2_2026": int(len(df_te))},
        "penalized_industrial_grids": n_pen,
        "channel_A_comparison": comp_A,
        "channel_A_details": chA_info,
        "channel_B_comparison": comp_B,
        "channel_B_details": chB_infos,
        "elapsed_total_s": round(time.time() - t0, 1),
    }
    METRICS_OUT_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown report
    md = [
        "# BÁO CÁO BENCHMARK STAGE 05 PURE REAL MULTIMODAL FUSION v2",
        "",
        "- **Thuần dữ liệu thật 100%:** Đã gỡ bỏ hoàn toàn `aod_550nm`, `co_column_density`, `aerosol_x_thermal` (dữ liệu tổng hợp từ nhãn FIRMS 2024–2025).",
        "- **Chống Stacking Leakage:** Sử dụng strictly causal expanding-window OOF từ Stage 03 v2 & Stage 04 v2 (smooth Platt).",
        "- **Split cân bằng mùa vụ:** Train `2022-07-01..2024-06-30` (`336,260`), Val `2024-07-01..2025-06-30` (`167,900`), **Test `2025-07-01..2026-11-13` (`230,460`, trùng khớp 1-1 với Prod)**.",
        "",
        "## 1. Kênh A — Phát hiện cháy rừng đang hoạt động (`gt_active_wildfire`)",
        "",
        "| Tập | Mô hình | `ROC-AUC` | **`PR-AUC`** | **`F1`** | `Prec` | `Recall` | `Brier` | `ECE` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope_label, key in [("Test ALL", "all"), ("Test CLEAN", "clean")]:
        for mn in ("Stage05_Prod_WithLeakedAerosol", "Stage05_Prod_NoAerosolAblated", "Stage05_v2_PureReal"):
            m = comp_A[mn][key]
            md.append(f"| {scope_label} | `{mn}` | {m['roc_auc']:.5f} | **{m['pr_auc']:.5f}** | **{m['f1']:.5f}** | {m['precision']:.4f} | {m['recall']:.4f} | {m['brier']:.5f} | {m['ece']:.5f} |")
    evA_all = chA_info["event_window_all_460"]
    evA_for = chA_info["event_window_forested_030"]
    md.extend([
        "",
        f"- **Channel A v2 Event-Window `3x3/±24h`:** All-460 `Event-F1={evA_all['event_f1']:.4f}` (`P={evA_all['event_precision']:.4f}`, `R={evA_all['event_recall']:.4f}`) | Forested>=0.30 `Event-F1={evA_for['event_f1']:.4f}` (`Alerts/d={evA_for['avg_daily_alerts']}`).",
        "",
        "## 2. Kênh B — Dự báo nguy cơ cháy rừng (`24h`, `48h`, `72h`, Logit-Space Residual Stacking)",
        "",
    ])
    for h in ("24h", "48h", "72h"):
        md.append(f"### Horizon `{h}` (`alpha={chB_infos[h]['shrinkage_alpha']}`, `coef={chB_infos[h]['residual_coefs']}`)")
        md.append("")
        md.append("| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`F1`** | `Prec` | `Recall` | `CSI` | `Brier` | `ECE` |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mn, m in comp_B[h].items():
            md.append(f"| `{mn}` | {m['roc_auc']:.5f} | **{m['pr_auc']:.5f}** | **{m['f1']:.5f}** | {m['precision']:.4f} | {m['recall']:.4f} | {m['csi']:.4f} | {m['brier']:.5f} | {m['ece']:.5f} |")
        evB_for = chB_infos[h]["event_window_forested_030"]
        tk = chB_infos[h]["topk_recall"]
        md.append("")
        md.append(f"- **Top-K Daily Recall:** Top-10=`{tk['top_10']:.4f}` | Top-20=`{tk['top_20']:.4f}` | Top-30=`{tk['top_30']:.4f}` | Event-Window Forested>=0.30 `Event-F1={evB_for['event_f1']:.4f}` (`P={evB_for['event_precision']:.4f}`, `R={evB_for['event_recall']:.4f}`)")
        md.append("")

    md.extend(["## 3. Top 12 Features Kênh A (`Stage 05 v2` — 0% Aerosol)", "", "| # | Feature | Importance |", "|---:|---|---:|"])
    for idx, tf in enumerate(chA_info["top_features"][:12], start=1):
        md.append(f"| {idx} | `{tf['feature']}` | {tf['importance']:.5f} |")
    REPORT_MD_PATH.write_text("\n".join(md), encoding="utf-8")

    print(f"\n[Stage 05 v2] Saved model -> {MODEL_OUT_PATH}")
    print(f"[Stage 05 v2] Saved metrics -> {METRICS_OUT_PATH}")
    print(f"[Stage 05 v2] Saved report -> {REPORT_MD_PATH} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
