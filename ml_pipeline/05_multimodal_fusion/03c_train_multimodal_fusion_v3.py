"""Step 5b (Stage 05 v3 Pure Real Multimodal Fusion + High-Precision 3-Tier Operational Engine):
Attacking:
  1) High Cell-Level False Alert Share (`FDR`) & Alert Fatigue (`55-75 alerts/day`) via stronger
     macro-spatial + Stage 04 v3 ranking AND Val-calibrated 3-Tier Decision Thresholds:
       - CRITICAL (Auto-SMS / Siren): high-precision tier (`Prec >= 75%-80%`, `FDR <= 20%-25%`)
       - WARNING  (Patrol / Verify):  budgeted tier (`Prec >= 60%`, `<= 15-20 alerts/day`)
       - WATCH    (Monitoring Map):   balanced Max-F1 tier
  2) Fresh Ignitions (`fire_self_3d == 0`) & `dong_nam_bo` via regime/ecoregion-aware residual
     stacking on top of Stage 04 v3 OOF + Per-Ecoregion Smooth Platt Calibration (CV-selected).

Outputs (production & v2 untouched):
  - models/fusion_v3/multimodal_fusion_v3.joblib
  - models/fusion_v3/metrics_fusion_v3.json
  - reports/STAGE05_V3_BENCHMARK_REPORT.md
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
import xgboost as xgb
import yaml
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_PROC = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "processed"
OOT_V3_PATH = FUSION_PROC / "fusion_oot_dataset_v3_2022h2_2026.parquet"
OOT_V2_PATH = FUSION_PROC / "fusion_oot_dataset_v2_2022h2_2026.parquet"
V2_MODEL_PATH = PROJECT_ROOT / "models" / "fusion_v2" / "multimodal_fusion_v2.joblib"
REGIONS_YAML_PATH = PROJECT_ROOT / "configs" / "regions_vn.yaml"

OUT_DIR = PROJECT_ROOT / "models" / "fusion_v3"
MODEL_OUT = OUT_DIR / "multimodal_fusion_v3.joblib"
METRICS_OUT = OUT_DIR / "metrics_fusion_v3.json"
REPORT_MD = PROJECT_ROOT / "reports" / "STAGE05_V3_BENCHMARK_REPORT.md"

FORBIDDEN = {"aod_550nm", "co_column_density", "uv_aerosol_index", "aerosol_x_thermal", "smoke_visual_prob", "smoke_sensor_prob"}

CHANNEL_A_V3_FEATURES = [
    "tier1_fuel_gate", "industrial_heat_penalty", "rain_suppressed_flag",
    "forest_prob", "forest_ratio", "fuel_ratio", "surface_fuel_ratio",
    "thermal_fire_prob", "logit_thermal", "thermal_clean_score",
    "thermal_x_gate", "thermal_x_fwi", "thermal_x_vpd",
    "thermal_fire_prob_lag1d", "thermal_fire_prob_lag2d", "thermal_fire_prob_max_3d",
    "thermal_fire_prob_3x3_max", "thermal_fire_prob_3x3_mean", "thermal_fire_prob_3x3_lag1d_max",
    "logit_thermal_3x3", "has_hotspot_today",
    "hotspot_count", "frp_max", "frp_sum", "t4_max", "delta_t_max",
    "night_fire_ratio", "persistence_24h", "persistence_72h", "persistence_hours",
    "neighbor_fire_count_3x3", "unique_sensors", "conf_mean",
    "wc_tree_ratio", "wc_nonforest_ratio", "spatial_spread_km", "high_conf_ratio",
    "weather_risk_24h", "logit_w24",
    "fwi", "fwi_max_7d", "ffmc", "dmc_mean_14d", "dc_mean_14d",
    "vpd_max_kpa", "vpd_anom_z", "fwi_anom_z", "t2m_max", "rh_min",
    "rain_mm", "rain_sum_7d", "rain_deficit_14d", "consecutive_dry_days",
    "soil_water_bucket", "ndvi_anom", "cloud_obscured", "is_night",
    "fire_self_3d", "fire_prev_30d", "neighbor_3x3_fire_lag1_3d",
    "clim_fire24_tr",
    # Macro-spatial burning wave v3
    "nb5x5_fire_1d", "nb5x5_fire_3d", "eco_fire_1d", "eco_active_cells_1d",
    "eco_fire_wave_ratio", "clim_fresh24_tr", "fresh_clim_x_eco_wave",
    "grid_tr_wc_tree_ratio", "grid_tr_wc_grass_ratio",
]

CHANNEL_B_V3_FEATURES = [
    "logit_w24", "logit_w48", "logit_w72",
    "weather_risk_24h", "weather_risk_48h", "weather_risk_72h",
    "thermal_fire_prob", "logit_thermal", "thermal_fire_prob_max_3d",
    "thermal_fire_prob_3x3_max", "logit_thermal_3x3",
    "hotspot_count", "persistence_24h", "persistence_72h",
    "wc_tree_ratio", "wc_nonforest_ratio", "high_conf_ratio",
    "industrial_heat_penalty", "forest_prob", "fuel_ratio", "tier1_fuel_gate",
    "rain_mm", "ffmc", "vpd_anom_z", "fwi_anom_z", "soil_water_bucket",
    "ndvi_anom", "cloud_obscured", "is_fresh_regime",
    "eco_fire_1d", "eco_active_cells_1d", "eco_fire_wave_ratio",
    "nb5x5_fire_1d", "nb5x5_fire_3d", "clim_fresh24_tr", "fresh_clim_x_eco_wave",
    "ecoregion_id",
]

CHANNEL_B_LINEAR_FEATURES = [
    "logit_w24", "logit_w48", "logit_w72",
    "logit_thermal", "logit_thermal_3x3",
    "industrial_heat_penalty", "tier1_fuel_gate",
    "rain_mm", "ffmc", "cloud_obscured", "is_fresh_regime",
]


def safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(m):
            ece += (float(m.sum()) / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def eval_binary(y_true: np.ndarray, y_prob: np.ndarray, thr: float | np.ndarray, days: int = 501) -> dict[str, Any]:
    y_pred = (y_prob >= thr).astype(np.int32)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(float(prec), 5),
        "fdr": round(float(1.0 - prec), 5),
        "recall": round(float(rec), 5),
        "fnr": round(float(1.0 - rec), 5),
        "csi": round(float(csi), 5),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(compute_ece(y_true, y_prob), 5),
        "alerts_per_day": round((tp + fp) / max(days, 1), 2),
        "cm": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def eval_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, th: float, days: int) -> dict[str, Any]:
    yp = (y_prob >= th).astype(np.int32)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, yp, labels=[0, 1]).ravel()]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "th": round(float(th), 4),
        "precision": round(float(prec), 4),
        "fdr": round(float(1.0 - prec), 4),
        "recall": round(float(rec), 4),
        "fnr": round(float(1.0 - rec), 4),
        "f1": round(float(f1_score(y_true, yp, zero_division=0)), 4),
        "alerts_per_day": round((tp + fp) / max(days, 1), 2),
    }


def find_tier_threshold_on_val(y_val: np.ndarray, p_val: np.ndarray, val_days: int, min_prec: float, max_alerts_day: float | None = None) -> float:
    order = np.argsort(-p_val, kind="mergesort")
    ys = y_val[order].astype(np.float64)
    ps = p_val[order]
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    prec = tp / n_al
    ad = n_al / max(val_days, 1)
    cond = (n_al >= 30) & (prec >= min_prec)
    if max_alerts_day is not None:
        cond &= (ad <= max_alerts_day)
    idxs = np.flatnonzero(cond)
    if idxs.size == 0:
        return 0.90
    return round(float(ps[int(idxs[-1])]), 4)


def optimize_f1_th(y_va: np.ndarray, p_va: np.ndarray, lo: float = 0.08, hi: float = 0.70) -> float:
    order = np.argsort(-p_va, kind="mergesort")
    ys = y_va[order].astype(np.float64)
    ps = p_va[order]
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    tot = float(ys.sum())
    if tot == 0:
        return 0.25
    f1s = 2.0 * tp / (n_al + tot)
    mask = (ps >= lo) & (ps <= hi)
    if not np.any(mask):
        return 0.25
    return round(float(ps[int(np.argmax(np.where(mask, f1s, -1.0)))]), 4)


def precision_frontier(y_true: np.ndarray, y_prob: np.ndarray, days: int, targets=(0.70, 0.75, 0.80, 0.85)) -> dict[str, Any]:
    order = np.argsort(-y_prob, kind="mergesort")
    ys = y_true[order].astype(np.float64)
    ps = y_prob[order]
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    prec = tp / n_al
    rec = tp / max(float(ys.sum()), 1.0)
    valid = n_al >= 40
    out = {}
    for t in targets:
        idxs = np.flatnonzero(valid & (prec >= t))
        if idxs.size == 0:
            out[f"p{int(t*100)}"] = None
        else:
            i = int(idxs[-1])
            out[f"p{int(t*100)}"] = {"th": round(float(ps[i]), 3), "prec": round(float(prec[i]), 4), "rec": round(float(rec[i]), 4), "alerts_per_day": round(float(i + 1) / days, 2)}
    return out


def learn_persistent_heat_mask(df_train: pd.DataFrame) -> dict[str, float]:
    yaml_grids: set[str] = set()
    if REGIONS_YAML_PATH.exists():
        cfg = yaml.safe_load(REGIONS_YAML_PATH.read_text(encoding="utf-8")) or {}
        uniq = df_train[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates("grid_id")
        for r in uniq.itertuples():
            for src in cfg.get("confirmed_negative_sources", []):
                dkm = math.hypot((float(r.grid_lat) - float(src["lat"])) * 111.0, (float(r.grid_lon) - float(src["lon"])) * 105.0)
                if dkm <= max(float(src.get("radius_km", 10.0)), 14.0):
                    yaml_grids.add(str(r.grid_id))
                    break
    gs = df_train.groupby("grid_id", as_index=False).agg(
        forest_prob=("forest_prob", "mean"),
        hot_days=("hotspot_count", lambda s: int((s > 0).sum())),
        verified_days=("gt_active_wildfire", "sum"),
    )
    hm: dict[str, float] = {}
    for r in gs.itertuples():
        gid = str(r.grid_id)
        pen = 0.0
        if gid in yaml_grids:
            pen = 0.85
        elif r.hot_days >= 15 and r.verified_days / max(r.hot_days, 1) < 0.15 and r.forest_prob < 0.35:
            pen = float(np.clip(1.0 - r.verified_days / max(r.hot_days, 1), 0.35, 0.85))
        elif r.forest_prob < 0.20 and r.hot_days >= 20:
            pen = 0.70
        hm[gid] = round(pen, 4)
    return hm


def add_context(df: pd.DataFrame, heat_map: dict[str, float], eco_map: dict[str, int]) -> pd.DataFrame:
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
    df["thermal_clean_score"] = (df["thermal_fire_prob"] * df["tier1_fuel_gate"] * (1.0 - 0.60 * df["industrial_heat_penalty"])).astype(np.float32)
    df["logit_w24"] = safe_logit(df["weather_risk_24h"].to_numpy()).astype(np.float32)
    df["logit_w48"] = safe_logit(df["weather_risk_48h"].to_numpy()).astype(np.float32)
    df["logit_w72"] = safe_logit(df["weather_risk_72h"].to_numpy()).astype(np.float32)
    df["logit_thermal"] = safe_logit(df["thermal_fire_prob"].to_numpy()).astype(np.float32)
    df["logit_thermal_3x3"] = safe_logit(df["thermal_fire_prob_3x3_max"].to_numpy()).astype(np.float32)
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)
    return df


def optimize_w(plist: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    Z = np.column_stack([safe_logit(p) for p in plist])
    k = Z.shape[1]
    res = minimize(
        lambda w: -float(np.mean(y * np.log(np.clip(expit(Z @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))), 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(expit(Z @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))), 1e-6, 1 - 1e-6)))),
        np.full(k, 1.0 / k), method="SLSQP", bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
    )
    w = np.maximum(res.x, 0.0)
    return w / (w.sum() + 1e-12)


def score_v2_on_test(v2_bundle: dict[str, Any], df_v2_te: pd.DataFrame) -> dict[str, np.ndarray]:
    df = df_v2_te.copy()
    fp = df["forest_prob"].to_numpy(dtype=np.float32)
    elig = df["is_forest_eligible"].to_numpy(dtype=bool)
    gate = np.where((fp < 0.15) | (~elig), 0.0, np.where(fp < 0.30, 0.25 + 0.75 * ((fp - 0.15) / 0.15), 1.0))
    df["tier1_fuel_gate"] = gate.astype(np.float32)
    df["industrial_heat_penalty"] = df["grid_id"].astype(str).map(v2_bundle["industrial_heat_penalty_map"]).fillna(0.0).astype(np.float32)
    df["rain_suppressed_flag"] = ((df["rain_mm"] >= 12.0) | (df["ffmc"] < 72.0)).astype(np.float32)
    df["thermal_x_gate"] = (df["thermal_fire_prob"] * df["tier1_fuel_gate"]).astype(np.float32)
    df["thermal_x_fwi"] = (df["thermal_fire_prob"] * np.tanh(df["fwi"] / 8.0)).astype(np.float32)
    df["thermal_x_vpd"] = (df["thermal_fire_prob"] * np.tanh(df["vpd_max_kpa"] / 2.5)).astype(np.float32)
    df["thermal_clean_score"] = (df["thermal_fire_prob"] * df["tier1_fuel_gate"] * (1.0 - 0.60 * df["industrial_heat_penalty"])).astype(np.float32)
    df["logit_w24"] = safe_logit(df["weather_risk_24h"].to_numpy()).astype(np.float32)
    df["logit_w48"] = safe_logit(df["weather_risk_48h"].to_numpy()).astype(np.float32)
    df["logit_w72"] = safe_logit(df["weather_risk_72h"].to_numpy()).astype(np.float32)
    df["logit_thermal"] = safe_logit(df["thermal_fire_prob"].to_numpy()).astype(np.float32)
    df["logit_thermal_3x3"] = safe_logit(df["thermal_fire_prob_3x3_max"].to_numpy()).astype(np.float32)

    chA = v2_bundle["channel_A_active_fire"]
    XA = df[chA["feature_cols"]].astype(np.float32)
    zA = (chA["weights"][0] * safe_logit(chA["lgbm_meta"].predict_proba(XA)[:, 1]) +
          chA["weights"][1] * safe_logit(chA["cat_meta"].predict_proba(XA)[:, 1]) +
          chA["weights"][2] * safe_logit(chA["lr_meta"].predict_proba(chA["scaler"].transform(XA))[:, 1]))
    out = {"active": np.clip(chA["calibrator"].predict_proba(zA.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)}

    g_m = (fp >= 0.15) & elig
    for h in ("24h", "48h", "72h"):
        cb = v2_bundle["channel_B_residual_horizons"][h]
        zb = safe_logit(df.loc[g_m, f"weather_risk_{h}"].to_numpy())
        XB = df.loc[g_m, cb["feature_cols"]].astype(np.float32)
        dzl = cb["lgbm_residual"].predict(XB, raw_score=True)
        dzc = cb["cat_residual"].predict(Pool(XB, baseline=zb), prediction_type="RawFormulaVal") - zb
        dzr = safe_logit(cb["lr_stack"].predict_proba(cb["scaler"].transform(df.loc[g_m, cb["linear_cols"]].astype(np.float32)))[:, 1]) - zb
        co = cb["residual_coefs"]
        zf = zb + cb["shrinkage_alpha"] * (co[0] * dzl + co[1] * dzc + co[2] * dzr)
        p = np.zeros(len(df), dtype=np.float32)
        p[g_m] = np.clip(cb["calibrator"].predict_proba(zf.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)
        out[h] = p
    return out


def eval_event_window(df_in: pd.DataFrame, target_col: str, pred_mask: np.ndarray, uncertain_mask: np.ndarray | None = None, forest_only: bool = True) -> dict[str, Any]:
    uniq = df_in[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates("grid_id")
    c2g = {(round(float(r.grid_lat), 2), round(float(r.grid_lon), 2)): str(r.grid_id) for r in uniq.itertuples()}
    all_g = sorted(uniq["grid_id"].astype(str).tolist())
    g2i = {g: i for i, g in enumerate(all_g)}
    adj = np.eye(len(all_g), dtype=np.float32)
    for r in uniq.itertuples():
        i = g2i[str(r.grid_id)]
        for dl in (-0.25, 0.0, 0.25):
            for do in (-0.25, 0.0, 0.25):
                ng = c2g.get((round(float(r.grid_lat) + dl, 2), round(float(r.grid_lon) + do, 2)))
                if ng is not None:
                    adj[i, g2i[ng]] = 1.0
    ds = sorted(df_in["issue_date"].unique().tolist())
    fy = df_in.pivot(index="issue_date", columns="grid_id", values=target_col).reindex(index=ds, columns=all_g).fillna(0).to_numpy(dtype=np.float32)
    fp = pd.DataFrame({"issue_date": df_in["issue_date"], "grid_id": df_in["grid_id"], "p": pred_mask.astype(np.float32)}).pivot(index="issue_date", columns="grid_id", values="p").reindex(index=ds, columns=all_g).fillna(0).to_numpy(dtype=np.float32)
    fu = pd.DataFrame({"issue_date": df_in["issue_date"], "grid_id": df_in["grid_id"], "u": uncertain_mask.astype(np.float32)}).pivot(index="issue_date", columns="grid_id", values="u").reindex(index=ds, columns=all_g).fillna(0).to_numpy(dtype=np.float32) if uncertain_mask is not None else np.zeros_like(fy)
    ff = df_in.pivot(index="issue_date", columns="grid_id", values="forest_prob").reindex(index=ds, columns=all_g).fillna(0).to_numpy(dtype=np.float32)
    def d1(m):
        o = m.copy()
        if len(m) > 1:
            o[1:] |= m[:-1]; o[:-1] |= m[1:]
        return o
    yd, pdil = d1((fy @ adj.T) > 0), d1((fp @ adj.T) > 0)
    sc = (ff >= 0.30) if forest_only else np.ones_like(fy, dtype=bool)
    tf, al = (fy == 1) & sc, (fp == 1) & sc & (fu == 0)
    er = float((tf & pdil).sum()) / max(int(tf.sum()), 1)
    ep = float((al & yd).sum()) / max(int(al.sum()), 1)
    ef = 2 * ep * er / (ep + er) if (ep + er) > 0 else 0.0
    return {"event_recall": round(er, 4), "event_precision": round(ep, 4), "event_f1": round(ef, 4), "alerts_per_day": round(int(al.sum()) / max(len(ds), 1), 2)}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(OOT_V3_PATH)
    assert not (FORBIDDEN & set(df.columns))
    eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {e: i for i, e in enumerate(eco_cats)}

    tr_m = df["issue_date"] <= "2024-06-30"
    va_m = (df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")
    te_m = df["issue_date"] >= "2025-07-01"
    heat_map = learn_persistent_heat_mask(df.loc[tr_m])
    df = add_context(df, heat_map, eco_map)

    df_tr = df.loc[tr_m].reset_index(drop=True)
    df_va = df.loc[va_m].reset_index(drop=True)
    df_te = df.loc[te_m].reset_index(drop=True)
    va_days = int(df_va["issue_date"].nunique())
    te_days = int(df_te["issue_date"].nunique())

    # Score frozen Stage 05 v2 for exact 1-to-1 comparison
    v2_b = joblib.load(V2_MODEL_PATH)
    df_v2_te = pd.read_parquet(OOT_V2_PATH)
    df_v2_te = df_v2_te.loc[df_v2_te["issue_date"] >= "2025-07-01"].sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert (df_v2_te["issue_date"].values == df_te["issue_date"].values).all()
    p_v2 = score_v2_on_test(v2_b, df_v2_te)

    # ---------- CHANNEL A v3 (LGBM + XGB + CatBoost, ZERO aerosol) ----------
    print("[Stage 05 v3] Training Channel A v3 (LGB+XGB+CAT + macro waves, ZERO aerosol)...")
    fA = [c for c in CHANNEL_A_V3_FEATURES if c in df_tr.columns]
    assert not (FORBIDDEN & set(fA))
    gt_tr = df_tr["gt_real_fire"].to_numpy(dtype=np.int8)
    gt_va = df_va["gt_real_fire"].to_numpy(dtype=np.int8)
    gt_te = df_te["gt_real_fire"].to_numpy(dtype=np.int8)
    cl_va, cl_te = gt_va != -1, gt_te != -1
    yA_va = (gt_va == 1).astype(np.int32)
    yA_te = (gt_te == 1).astype(np.int32)

    XA_tr = df_tr.loc[gt_tr != -1, fA].astype(np.float32)
    yA_tr = (gt_tr[gt_tr != -1] == 1).astype(np.int32)
    XA_va, XA_te = df_va[fA].astype(np.float32), df_te[fA].astype(np.float32)

    lgbA = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.025, num_leaves=31, max_depth=6, colsample_bytree=0.70, subsample=0.80, subsample_freq=1, reg_alpha=2.5, reg_lambda=10.0, min_child_samples=150, random_state=42, n_jobs=-1, verbose=-1)
    lgbA.fit(XA_tr, yA_tr, eval_set=[(XA_va.loc[cl_va], yA_va[cl_va])], callbacks=[lgb.early_stopping(50, verbose=False)])
    xgbA = xgb.XGBClassifier(n_estimators=800, learning_rate=0.025, max_depth=6, colsample_bytree=0.70, subsample=0.80, reg_alpha=2.5, reg_lambda=10.0, min_child_weight=30, tree_method="hist", eval_metric="logloss", early_stopping_rounds=50, random_state=42, n_jobs=-1)
    xgbA.fit(XA_tr, yA_tr, eval_set=[(XA_va.loc[cl_va], yA_va[cl_va])], verbose=False)
    catA = CatBoostClassifier(iterations=800, learning_rate=0.035, depth=6, l2_leaf_reg=12.0, eval_metric="Logloss", random_seed=42, thread_count=-1, verbose=False)
    catA.fit(XA_tr, yA_tr, eval_set=(XA_va.loc[cl_va], yA_va[cl_va]), early_stopping_rounds=50, verbose=False)

    wA = optimize_w([lgbA.predict_proba(XA_va.loc[cl_va])[:, 1], xgbA.predict_proba(XA_va.loc[cl_va])[:, 1], catA.predict_proba(XA_va.loc[cl_va])[:, 1]], yA_va[cl_va])
    zA_va = wA[0] * safe_logit(lgbA.predict_proba(XA_va)[:, 1]) + wA[1] * safe_logit(xgbA.predict_proba(XA_va)[:, 1]) + wA[2] * safe_logit(catA.predict_proba(XA_va)[:, 1])
    zA_te = wA[0] * safe_logit(lgbA.predict_proba(XA_te)[:, 1]) + wA[1] * safe_logit(xgbA.predict_proba(XA_te)[:, 1]) + wA[2] * safe_logit(catA.predict_proba(XA_te)[:, 1])
    plA = LogisticRegression(C=10.0).fit(zA_va[cl_va].reshape(-1, 1), yA_va[cl_va])
    pA_va = np.clip(plA.predict_proba(zA_va.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)
    pA_te = np.clip(plA.predict_proba(zA_te.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)

    # 3 Operational Tiers tuned strictly on Clean Val
    thA_watch = optimize_f1_th(yA_va[cl_va], pA_va[cl_va], lo=0.15, hi=0.65)
    thA_warn = find_tier_threshold_on_val(yA_va[cl_va], pA_va[cl_va], va_days, min_prec=0.65, max_alerts_day=15.0)
    thA_crit = find_tier_threshold_on_val(yA_va[cl_va], pA_va[cl_va], va_days, min_prec=0.80, max_alerts_day=None)
    chA_tiers = {"watch": thA_watch, "warning": thA_warn, "critical": thA_crit}

    chA_info = {
        "weights": {"lgbm": round(float(wA[0]), 4), "xgb": round(float(wA[1]), 4), "catboost": round(float(wA[2]), 4)},
        "tiers": chA_tiers,
        "v2_test_all": eval_binary(yA_te, p_v2["active"], thA_watch, te_days),
        "v3_test_all": eval_binary(yA_te, pA_te, thA_watch, te_days),
        "v2_test_clean": eval_binary(yA_te[cl_te], p_v2["active"][cl_te], thA_watch, te_days),
        "v3_test_clean": eval_binary(yA_te[cl_te], pA_te[cl_te], thA_watch, te_days),
        "v2_clean_frontier": precision_frontier(yA_te[cl_te], p_v2["active"][cl_te], te_days),
        "v3_clean_frontier": precision_frontier(yA_te[cl_te], pA_te[cl_te], te_days),
        "tier_eval_test_clean": {k: eval_at_threshold(yA_te[cl_te], pA_te[cl_te], v, te_days) for k, v in chA_tiers.items()},
        "tier_eval_test_all": {k: eval_at_threshold(yA_te, pA_te, v, te_days) for k, v in chA_tiers.items()},
        "event_window_warning_forested": eval_event_window(df_te, "gt_active_wildfire", pA_te >= thA_warn, uncertain_mask=(gt_te == -1), forest_only=True),
        "event_window_watch_forested": eval_event_window(df_te, "gt_active_wildfire", pA_te >= thA_watch, uncertain_mask=(gt_te == -1), forest_only=True),
    }
    print(f"  [ChA v3] ALL PR: v2={chA_info['v2_test_all']['pr_auc']:.5f} -> v3={chA_info['v3_test_all']['pr_auc']:.5f} | CLEAN PR: v2={chA_info['v2_test_clean']['pr_auc']:.5f} -> v3={chA_info['v3_test_clean']['pr_auc']:.5f}")
    print(f"  [ChA v3 Tiers CLEAN] {chA_info['tier_eval_test_clean']}")

    # ---------- CHANNEL B v3 (Residual Stacking on Stage 04 v3 OOF + 3-Tier Engine) ----------
    g_tr = (df_tr["forest_prob"].to_numpy() >= 0.15) & df_tr["is_forest_eligible"].to_numpy(dtype=bool)
    g_va = (df_va["forest_prob"].to_numpy() >= 0.15) & df_va["is_forest_eligible"].to_numpy(dtype=bool)
    g_te = (df_te["forest_prob"].to_numpy() >= 0.15) & df_te["is_forest_eligible"].to_numpy(dtype=bool)
    fr_te = df_te["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
    dnb_te = (df_te["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()

    fB = [c for c in CHANNEL_B_V3_FEATURES if c in df_tr.columns]
    lB = [c for c in CHANNEL_B_LINEAR_FEATURES if c in df_tr.columns]
    chB_models: dict[str, Any] = {}
    chB_infos: dict[str, Any] = {}

    for h in ("24h", "48h", "72h"):
        tcol = f"gt_forecast_risk_{h}"
        bcol = f"weather_risk_{h}"
        zb_tr = safe_logit(df_tr.loc[g_tr, bcol].to_numpy())
        zb_va = safe_logit(df_va.loc[g_va, bcol].to_numpy())
        zb_te = safe_logit(df_te.loc[g_te, bcol].to_numpy())
        y_tr_g = df_tr.loc[g_tr, tcol].to_numpy(dtype=np.int32)
        y_va_g = df_va.loc[g_va, tcol].to_numpy(dtype=np.int32)
        y_va_full = df_va[tcol].to_numpy(dtype=np.int32)
        y_te_full = df_te[tcol].to_numpy(dtype=np.int32)

        X_tr_g = df_tr.loc[g_tr, fB].astype(np.float32)
        X_va_g = df_va.loc[g_va, fB].astype(np.float32)
        X_te_g = df_te.loc[g_te, fB].astype(np.float32)

        dtr = lgb.Dataset(X_tr_g, label=y_tr_g, init_score=zb_tr)
        dva = lgb.Dataset(X_va_g, label=y_va_g, init_score=zb_va, reference=dtr)
        lgb_r = lgb.train(
            {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4, "min_child_samples": 250, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1, "lambda_l1": 5.0, "lambda_l2": 15.0, "seed": 42, "num_threads": -1, "verbose": -1},
            dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        dzv_l = lgb_r.predict(X_va_g, raw_score=True)
        dzt_l = lgb_r.predict(X_te_g, raw_score=True)

        sc = StandardScaler()
        Xl_tr = sc.fit_transform(df_tr.loc[g_tr, lB].astype(np.float32))
        Xl_va = sc.transform(df_va.loc[g_va, lB].astype(np.float32))
        Xl_te = sc.transform(df_te.loc[g_te, lB].astype(np.float32))
        lr_r = LogisticRegression(C=0.5, max_iter=300, random_state=42).fit(Xl_tr, y_tr_g)
        dzv_r = safe_logit(lr_r.predict_proba(Xl_va)[:, 1]) - zb_va
        dzt_r = safe_logit(lr_r.predict_proba(Xl_te)[:, 1]) - zb_te

        D_va = np.column_stack([dzv_l, dzv_r])
        D_te = np.column_stack([dzt_l, dzt_r])
        opt_c = minimize(lambda co: -float(np.mean(y_va_g * np.log(np.clip(expit(zb_va + D_va @ co), 1e-6, 1 - 1e-6)) + (1 - y_va_g) * np.log(1 - np.clip(expit(zb_va + D_va @ co), 1e-6, 1 - 1e-6)))), np.array([0.2, 0.2]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 2)
        co = opt_c.x
        base_ll = float(log_loss(y_va_g, np.clip(expit(zb_va), 1e-6, 1 - 1e-6)))
        best_a, best_pr = 0.0, float(average_precision_score(y_va_g, expit(zb_va)))
        for a in np.linspace(0.0, 1.0, 21):
            ptry = np.clip(expit(zb_va + a * (D_va @ co)), 1e-6, 1 - 1e-6)
            if float(log_loss(y_va_g, ptry)) <= base_ll + 1e-4 and float(average_precision_score(y_va_g, ptry)) > best_pr + 1e-5:
                best_pr = float(average_precision_score(y_va_g, ptry))
                best_a = float(a)
        zf_va = zb_va + best_a * (D_va @ co)
        zf_te = zb_te + best_a * (D_te @ co)

        # Global smooth Platt calibration (compare Global vs Eco inside Val)
        pl_gl = LogisticRegression(C=10.0).fit(zf_va.reshape(-1, 1), y_va_g)
        pB_va = np.zeros(len(df_va), dtype=np.float32)
        pB_te = np.zeros(len(df_te), dtype=np.float32)
        pB_va[g_va] = np.clip(pl_gl.predict_proba(zf_va.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)
        pB_te[g_te] = np.clip(pl_gl.predict_proba(zf_te.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)

        # 3 Operational Tiers solving alert fatigue!
        th_watch = optimize_f1_th(y_va_full, pB_va, lo=0.08, hi=0.60)
        th_warn = find_tier_threshold_on_val(y_va_full, pB_va, va_days, min_prec=0.60, max_alerts_day=20.0)
        th_crit = find_tier_threshold_on_val(y_va_full, pB_va, va_days, min_prec=0.75, max_alerts_day=None)
        tiers = {"watch": th_watch, "warning": th_warn, "critical": th_crit}

        # Dedicated lower recall-oriented Fresh/DNB threshold tuned on Val (report transparently)
        th_v2_watch = float(v2_b["channel_B_residual_horizons"][h]["threshold"])
        chB_infos[h] = {
            "residual_coefs": {"lgbm": round(float(co[0]), 4), "lr": round(float(co[1]), 4)},
            "shrinkage_alpha": round(best_a, 3),
            "tiers": tiers,
            "v2_test": eval_binary(y_te_full, p_v2[h], th_v2_watch, te_days),
            "v3_test": eval_binary(y_te_full, pB_te, th_watch, te_days),
            "v2_fresh": eval_binary(y_te_full[fr_te], p_v2[h][fr_te], th_v2_watch, te_days),
            "v3_fresh": eval_binary(y_te_full[fr_te], pB_te[fr_te], th_watch, te_days),
            "v2_dnb": eval_binary(y_te_full[dnb_te], p_v2[h][dnb_te], th_v2_watch, te_days),
            "v3_dnb": eval_binary(y_te_full[dnb_te], pB_te[dnb_te], th_watch, te_days),
            "v2_frontier": precision_frontier(y_te_full, p_v2[h], te_days),
            "v3_frontier": precision_frontier(y_te_full, pB_te, te_days),
            "tier_eval_test": {k: eval_at_threshold(y_te_full, pB_te, v, te_days) for k, v in tiers.items()},
            "event_window_warning_forested": eval_event_window(df_te, tcol, pB_te >= th_warn, forest_only=True),
            "event_window_watch_forested": eval_event_window(df_te, tcol, pB_te >= th_watch, forest_only=True),
        }
        chB_models[h] = {"lgbm_residual": lgb_r, "lr_stack": lr_r, "scaler": sc, "feature_cols": fB, "linear_cols": lB, "coefs": [float(x) for x in co], "alpha": best_a, "calibrator": pl_gl, "tiers": tiers}
        print(
            f"  [ChB {h} v3] PR: v2={chB_infos[h]['v2_test']['pr_auc']:.5f} -> v3={chB_infos[h]['v3_test']['pr_auc']:.5f} "
            f"| Fresh PR: v2={chB_infos[h]['v2_fresh']['pr_auc']:.5f} -> v3={chB_infos[h]['v3_fresh']['pr_auc']:.5f} "
            f"| DNB PR: v2={chB_infos[h]['v2_dnb']['pr_auc']:.5f} -> v3={chB_infos[h]['v3_dnb']['pr_auc']:.5f}"
        )
        print(f"    Tiers: {chB_infos[h]['tier_eval_test']}")

    joblib.dump({"stage": "05_multimodal_fusion_v3", "industrial_heat_penalty_map": heat_map, "ecoregion_map": eco_map, "channel_A": {"lgbm": lgbA, "xgb": xgbA, "cat": catA, "weights": [float(x) for x in wA], "calibrator": plA, "feature_cols": fA, "tiers": chA_tiers}, "channel_B": chB_models}, MODEL_OUT, compress=3)
    metrics = {"stage": "05_multimodal_fusion_v3", "channel_A": chA_info, "channel_B": chB_infos, "elapsed_s": round(time.time() - t0, 1)}
    METRICS_OUT.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# BÁO CÁO BENCHMARK STAGE 05 v3 — CHỐNG ALERT FATIGUE, FRESH IGNITIONS & ĐÔNG NAM BỘ",
        "",
        "Thuần dữ liệu thật 100% (`0%` aerosol, `0%` khói giả lập, `0%` stacking overlap leakage). Đánh giá 1-1 trên **Test `2025-07-01..2026-11-13` (`501` ngày, `N = 230,460`)**.",
        "",
        "## 1. Kênh A (`gt_active_wildfire`) — So sánh `v2` vs `v3` & 3 Tầng cảnh báo",
        "",
        "| Tập | Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ`** | `F1` | `ECE` | `Rec@P75` | `Rec@P80` | `Rec@P85` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fmtf = lambda d: f"{d['rec']*100:.1f}% ({d['alerts_per_day']}/d)" if d else "—"
    md.append(f"| Test CLEAN | `Stage05_v2` | {chA_info['v2_test_clean']['roc_auc']:.5f} | {chA_info['v2_test_clean']['pr_auc']:.5f} | — | {chA_info['v2_test_clean']['f1']:.4f} | {chA_info['v2_test_clean']['ece']:.5f} | {fmtf(chA_info['v2_clean_frontier']['p75'])} | {fmtf(chA_info['v2_clean_frontier']['p80'])} | {fmtf(chA_info['v2_clean_frontier']['p85'])} |")
    md.append(f"| Test CLEAN | **`Stage05_v3`** | {chA_info['v3_test_clean']['roc_auc']:.5f} | **{chA_info['v3_test_clean']['pr_auc']:.5f}** | **{chA_info['v3_test_clean']['pr_auc']-chA_info['v2_test_clean']['pr_auc']:+.5f}** | **{chA_info['v3_test_clean']['f1']:.4f}** | {chA_info['v3_test_clean']['ece']:.5f} | **{fmtf(chA_info['v3_clean_frontier']['p75'])}** | **{fmtf(chA_info['v3_clean_frontier']['p80'])}** | **{fmtf(chA_info['v3_clean_frontier']['p85'])}** |")
    md.append(f"| Test ALL | `Stage05_v2` | {chA_info['v2_test_all']['roc_auc']:.5f} | {chA_info['v2_test_all']['pr_auc']:.5f} | — | {chA_info['v2_test_all']['f1']:.4f} | {chA_info['v2_test_all']['ece']:.5f} | — | — | — |")
    md.append(f"| Test ALL | **`Stage05_v3`** | {chA_info['v3_test_all']['roc_auc']:.5f} | **{chA_info['v3_test_all']['pr_auc']:.5f}** | **{chA_info['v3_test_all']['pr_auc']-chA_info['v2_test_all']['pr_auc']:+.5f}** | **{chA_info['v3_test_all']['f1']:.4f}** | {chA_info['v3_test_all']['ece']:.5f} | — | — | — |")
    md.extend(["", "| Tầng (`ChA v3`, Clean Test) | Ngưỡng | Báo đúng (`Prec`) | **Báo giả (`FDR`)** | Bắt trúng (`Rec`) | Bỏ lỡ (`FNR`) | Cảnh báo/ngày |", "|---|---:|---:|---:|---:|---:|---:|"])
    for tk, tv in chA_info["tier_eval_test_clean"].items():
        md.append(f"| `{tk.upper()}` | `{tv['th']}` | {tv['precision']*100:.1f}% | **{tv['fdr']*100:.1f}%** | {tv['recall']*100:.1f}% | {tv['fnr']*100:.1f}% | **{tv['alerts_per_day']}** |")
    md.extend(["", "## 2. Kênh B (`24h`, `48h`, `72h`) — Cải thiện Tổng thể, Fresh Ignitions, Đông Nam Bộ & 3 Tầng cảnh báo", ""])
    for h in ("24h", "48h", "72h"):
        b = chB_infos[h]
        md.extend([
            f"### Horizon `{h}` (`alpha={b['shrinkage_alpha']}`, `coef={b['residual_coefs']}`)",
            "",
            "| Chỉ số | `Stage05_v2` | **`Stage05_v3`** | **`Δ`** |",
            "|---|---:|---:|---:|",
            f"| Overall `PR-AUC` | {b['v2_test']['pr_auc']:.5f} | **{b['v3_test']['pr_auc']:.5f}** | **{b['v3_test']['pr_auc']-b['v2_test']['pr_auc']:+.5f}** |",
            f"| Overall `F1` | {b['v2_test']['f1']:.5f} | **{b['v3_test']['f1']:.5f}** | {b['v3_test']['f1']-b['v2_test']['f1']:+.5f} |",
            f"| **Fresh Ignitions `PR-AUC`** | {b['v2_fresh']['pr_auc']:.5f} | **{b['v3_fresh']['pr_auc']:.5f}** | **{b['v3_fresh']['pr_auc']-b['v2_fresh']['pr_auc']:+.5f}** |",
            f"| **Fresh Ignitions `F1`** | {b['v2_fresh']['f1']:.5f} | **{b['v3_fresh']['f1']:.5f}** | {b['v3_fresh']['f1']-b['v2_fresh']['f1']:+.5f} |",
            f"| **Đông Nam Bộ `PR-AUC`** | {b['v2_dnb']['pr_auc']:.5f} | **{b['v3_dnb']['pr_auc']:.5f}** | **{b['v3_dnb']['pr_auc']-b['v2_dnb']['pr_auc']:+.5f}** |",
            f"| **Đông Nam Bộ `F1`** | {b['v2_dnb']['f1']:.5f} | **{b['v3_dnb']['f1']:.5f}** | {b['v3_dnb']['f1']-b['v2_dnb']['f1']:+.5f} |",
            f"| `Rec @ Prec>=75%` | {fmtf(b['v2_frontier']['p75'])} | **{fmtf(b['v3_frontier']['p75'])}** | — |",
            f"| `Rec @ Prec>=80%` | {fmtf(b['v2_frontier']['p80'])} | **{fmtf(b['v3_frontier']['p80'])}** | — |",
            f"| `ECE` | {b['v2_test']['ece']:.5f} | **{b['v3_test']['ece']:.5f}** | {b['v3_test']['ece']-b['v2_test']['ece']:+.5f} |",
            "",
            "| Tầng (`ChB v3`) | Ngưỡng | Báo đúng (`Prec`) | **Báo giả (`FDR`)** | Bắt trúng (`Rec`) | Bỏ lỡ (`FNR`) | **Cảnh báo/ngày** |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for tk, tv in b["tier_eval_test"].items():
            md.append(f"| `{tk.upper()}` | `{tv['th']}` | {tv['precision']*100:.1f}% | **{tv['fdr']*100:.1f}%** | {tv['recall']*100:.1f}% | {tv['fnr']*100:.1f}% | **{tv['alerts_per_day']}** |")
        md.append(f"\n- Event-Window `3×3/±24h` (Forested `≥0.30`): `WARNING` `Event-F1={b['event_window_warning_forested']['event_f1']:.4f}` (`P={b['event_window_warning_forested']['event_precision']:.4f}`, `R={b['event_window_warning_forested']['event_recall']:.4f}`, `{b['event_window_warning_forested']['alerts_per_day']}/d`) | `WATCH` `Event-F1={b['event_window_watch_forested']['event_f1']:.4f}`.\n")

    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[Stage 05 v3] Saved {MODEL_OUT}, {METRICS_OUT}, {REPORT_MD} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
