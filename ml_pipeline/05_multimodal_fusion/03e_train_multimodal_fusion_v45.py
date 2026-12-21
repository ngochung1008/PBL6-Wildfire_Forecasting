"""Step 3 (Stage 05 v4.5): Rich Peak-Afternoon Open-Meteo NWP + Train 2022H2-2023 Backfill
+ Multi-GBDT Fresh-Boosted Residual Stacker (strictly isolated under models/fusion_v45/).

STRICT GOVERNANCE:
  - Val (2024-07-01..2025-06-30) and Test (2025-07-01..2026-11-13) remain 100% pure
    `previous-runs-api` forecasts. `historical-forecast-api` is ONLY allowed to backfill
    Train rows (`issue_date <= 2023-12-31`) in M2 (and M3 if M2 wins on Val PR-AUC).
  - Never overwrites production, v2, v3, or v4 artifacts.

Outputs:
  - models/fusion_v45/multimodal_fusion_v45.joblib
  - models/fusion_v45/metrics_fusion_v45.json
  - reports/STAGE05_V45_RICH_NWP_REPORT.md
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
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_V3_PATH = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "processed" / "fusion_oot_dataset_v3_2022h2_2026.parquet"
FUSION_V3_METRICS = PROJECT_ROOT / "models" / "fusion_v3" / "metrics_fusion_v3.json"
BASE_NPZ = PROJECT_ROOT / "models" / "weather_risk_v2" / "baseline_preds.npz"
S4_V2_PATH = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features_v2.parquet"

EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"
LUNAR_PATH = EXT_DIR / "vn_lunar_calendar_2012_2026.parquet"
OSM_PATH = EXT_DIR / "osm_vietnam_460grid.parquet"
WC_PATH = EXT_DIR / "worldcover_edge_460grid.parquet"
NWP_BASE_PATH = EXT_DIR / "openmeteo_nwp_t1_t3_2022h2_2026.parquet"
NWP_RICH_PATH = EXT_DIR / "openmeteo_nwp_rich_2024_2026.parquet"
NWP_HIST_PATH = EXT_DIR / "openmeteo_nwp_hist_train_2022h2_2023.parquet"
REGIONS_YAML_PATH = PROJECT_ROOT / "configs" / "regions_vn.yaml"

OUT_DIR = PROJECT_ROOT / "models" / "fusion_v45"
MODEL_OUT = OUT_DIR / "multimodal_fusion_v45.joblib"
METRICS_OUT = OUT_DIR / "metrics_fusion_v45.json"
REPORT_MD = PROJECT_ROOT / "reports" / "STAGE05_V45_RICH_NWP_REPORT.md"

BASE_B_COLS = [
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
HUMAN_COLS = [
    "lunar_day", "sin_lunar_day", "cos_lunar_day", "is_mung1_ram", "near_mung1_ram",
    "days_to_tet", "is_tet_window", "is_post_tet_burning", "days_to_thanh_minh",
    "is_thanh_minh_window", "is_holiday_30_4", "is_vn_burning_festival",
    "log1p_osm_track_path_km", "log1p_osm_minor_road_km", "log1p_osm_hamlet_village_count",
    "log1p_osm_worship_cemetery_count", "log1p_osm_tourism_camp_count",
    "log1p_osm_power_infra_count", "log1p_osm_farmland_orchard_count",
    "osm_track_km_3x3", "osm_hamlet_3x3", "osm_worship_3x3",
    "wc_tree_frac", "wc_shrub_frac", "wc_grass_frac", "wc_crop_frac", "wc_built_frac",
    "wc_edge_forest_crop", "wc_edge_forest_grass", "wc_edge_forest_built",
    "wc_edge_forest_total", "wc_forest_fragmentation",
    "wc_edge_forest_crop_3x3", "wc_crop_frac_3x3",
    "wc_edge_crop_x_vpd", "wc_edge_crop_x_eco_wave", "wc_edge_crop_x_thanh_minh",
    "osm_track_x_fwi", "osm_worship_x_mung1_ram",
]
NWP_BASE_COLS = [
    "nwp_has_data", "nwp_rain_t1", "nwp_t2m_t1", "nwp_rh_t1", "nwp_wind_t1", "nwp_vpd_t1",
    "nwp_rain_t2", "nwp_t2m_t2", "nwp_vpd_t2",
    "nwp_rain_t3", "nwp_t2m_t3", "nwp_vpd_t3",
    "nwp_rain_sum_3d_fwd", "nwp_will_rain_t1", "nwp_rain_suppress_t1",
    "nwp_rain_delta", "nwp_vpd_delta", "nwp_t2m_delta",
]
NWP_RICH_COLS = [
    "nwp_aft_vpd_mean_t1", "nwp_aft_vpd_max_t1", "nwp_aft_rh_min_t1", "nwp_aft_rh_mean_t1",
    "nwp_aft_gust_mean_t1", "nwp_gust_max_t1",
    "nwp_aft_swrad_mean_t1", "nwp_swrad_sum_t1", "nwp_aft_cloud_mean_t1",
    "nwp_dry_hours_rh45_t1", "nwp_dry_hours_rh35_t1", "nwp_high_vpd_hours_t1",
    "nwp_night_rh_max_t1", "nwp_et0_sum_t1",
    "nwp_ffdi_proxy_t1", "nwp_et0_minus_rain_t1",
    # Causal physical interactions & 3x3 spatial NWP context
    "nwp_vpd_peak_delta", "nwp_et0_x_eco_wave", "nwp_ffdi_x_osm_track",
    "nwp_ffdi_x_wc_edge_crop", "nwp_dry_hours_x_fwi",
    "nwp_aft_vpd_max_t1_3x3", "nwp_et0_sum_t1_3x3", "nwp_rain_t1_3x3",
]
LIN_COLS = [
    "logit_w24", "logit_w48", "logit_w72", "logit_thermal", "logit_thermal_3x3",
    "industrial_heat_penalty", "tier1_fuel_gate", "rain_mm", "ffmc", "cloud_obscured", "is_fresh_regime",
]


def sl(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / len(y)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def opt_f1_th(yv: np.ndarray, pv: np.ndarray) -> float:
    o = np.argsort(-pv, kind="mergesort")
    ys, ps = yv[o].astype(np.float64), pv[o]
    tp = np.cumsum(ys)
    f1s = 2.0 * tp / (np.arange(1, len(ys) + 1) + max(float(ys.sum()), 1.0))
    m = (ps >= 0.08) & (ps <= 0.60)
    return round(float(ps[int(np.argmax(np.where(m, f1s, -1.0)))]), 4) if np.any(m) else 0.25


def find_tier_th(yv: np.ndarray, pv: np.ndarray, val_days: int, min_prec: float, max_ad: float | None = None, floor_th: float = 0.0) -> float:
    o = np.argsort(-pv, kind="mergesort")
    ys, ps = yv[o].astype(np.float64), pv[o]
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    c = (n_al >= 30) & (tp / n_al >= min_prec) & (ps >= floor_th)
    if max_ad is not None:
        c &= (n_al / max(val_days, 1) <= max_ad)
    ix = np.flatnonzero(c)
    return round(float(ps[int(ix[-1])]), 4) if ix.size > 0 else round(max(0.90, floor_th), 4)


def rec_at_prec(y: np.ndarray, p: np.ndarray, target_p: float) -> float | None:
    o = np.argsort(-p, kind="mergesort")
    ys = y[o].astype(np.float64)
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    ix = np.flatnonzero((n_al >= 40) & (tp / n_al >= target_p))
    return round(float(tp[int(ix[-1])] / max(float(ys.sum()), 1.0)), 4) if ix.size > 0 else None


def eval_counts(y: np.ndarray, p: np.ndarray, th: float, days: int) -> dict[str, Any]:
    yp = (p >= th).astype(np.int32)
    tp = int(((yp == 1) & (y == 1)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    tot = tp + fp
    prec = tp / tot if tot else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {
        "th": round(float(th), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "f1": round(float(f1), 5),
        "precision": round(float(prec), 4),
        "fdr": round(float(1.0 - prec), 4),
        "recall": round(float(rec), 4),
        "fnr": round(float(1.0 - rec), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece": round(compute_ece(y, p), 5),
        "rec_p75": rec_at_prec(y, p, 0.75),
        "rec_p80": rec_at_prec(y, p, 0.80),
        "alerts": tot,
        "alerts_per_day": round(tot / max(days, 1), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def learn_heat_map(df_tr: pd.DataFrame) -> dict[str, float]:
    yaml_g = set()
    if REGIONS_YAML_PATH.exists():
        cfg = yaml.safe_load(REGIONS_YAML_PATH.read_text(encoding="utf-8")) or {}
        uniq = df_tr[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates("grid_id")
        for r in uniq.itertuples():
            for src in cfg.get("confirmed_negative_sources", []):
                if math.hypot((float(r.grid_lat) - float(src["lat"])) * 111.0, (float(r.grid_lon) - float(src["lon"])) * 105.0) <= max(float(src.get("radius_km", 10.0)), 14.0):
                    yaml_g.add(str(r.grid_id))
                    break
    gs = df_tr.groupby("grid_id", as_index=False).agg(fp=("forest_prob", "mean"), hd=("hotspot_count", lambda s: int((s > 0).sum())), vd=("gt_active_wildfire", "sum"))
    hm = {}
    for r in gs.itertuples():
        g = str(r.grid_id)
        if g in yaml_g:
            hm[g] = 0.85
        elif r.hd >= 15 and r.vd / max(r.hd, 1) < 0.15 and r.fp < 0.35:
            hm[g] = round(float(np.clip(1.0 - r.vd / max(r.hd, 1), 0.35, 0.85)), 4)
        elif r.fp < 0.20 and r.hd >= 20:
            hm[g] = 0.70
        else:
            hm[g] = 0.0
    return hm


def build_adj_3x3(grids: list[str]) -> np.ndarray:
    coords = np.array([[int(g.split("_")[2]) / 100.0, int(g.split("_")[3]) / 100.0] for g in grids], dtype=np.float32)
    return ((np.abs(coords[:, 0:1] - coords[:, 0:1].T) <= 0.26) & (np.abs(coords[:, 1:2] - coords[:, 1:2].T) <= 0.26)).astype(np.float32)


def add_spatial_3x3_means(df: pd.DataFrame, cols: list[str], adj: np.ndarray, n_g: int) -> None:
    deg = np.maximum(adj.sum(axis=1), 1.0)
    w_mat = adj / deg[:, None]
    n_d = len(df) // n_g
    assert n_d * n_g == len(df), "Grid must be dense (n_d * n_g)"
    for c in cols:
        vals = df[c].to_numpy(dtype=np.float32).reshape(n_d, n_g)
        valid = (~np.isnan(vals)).astype(np.float32)
        num = np.nan_to_num(vals, nan=0.0) @ w_mat.T
        den = valid @ w_mat.T
        out = np.where(den > 0.2, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
        df[f"{c}_3x3"] = out.reshape(-1)


def prepare_dataset(
    base_df: pd.DataFrame,
    nwp_base: pd.DataFrame,
    nwp_rich: pd.DataFrame,
    nwp_hist: pd.DataFrame | None,
    heat_map: dict[str, float],
    eco_map: dict[str, int],
    adj: np.ndarray,
    n_g: int,
) -> pd.DataFrame:
    df = base_df.copy()
    # Base previous-runs (2024..2026)
    df = df.merge(nwp_base, on=["issue_date", "grid_id"], how="left")
    df = df.merge(nwp_rich, on=["issue_date", "grid_id"], how="left")

    # Optional TRAIN-ONLY backfill (STRICT: issue_date <= 2023-12-31 ONLY!)
    if nwp_hist is not None:
        hist_tr = nwp_hist[nwp_hist["issue_date"] <= "2023-12-31"].copy()
        overlap_cols = [c for c in hist_tr.columns if c not in ("issue_date", "grid_id") and c in df.columns]
        hm_df = df[["issue_date", "grid_id"]].merge(hist_tr[["issue_date", "grid_id"] + overlap_cols], on=["issue_date", "grid_id"], how="left")
        m_tr_bf = (df["issue_date"] <= "2023-12-31").to_numpy()
        for c in overlap_cols:
            cur = df[c].to_numpy(dtype=np.float32)
            fill = hm_df[c].to_numpy(dtype=np.float32)
            # Only touch rows <= 2023-12-31 where previous-runs is NaN
            df[c] = np.where(m_tr_bf & np.isnan(cur), fill, cur).astype(np.float32)

    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    # Human x weather interactions (identical to v4)
    vpd = df["vpd_max_kpa"].to_numpy(dtype=np.float32)
    fwi = df["fwi"].to_numpy(dtype=np.float32)
    log_eco = np.log1p(np.maximum(df["eco_fire_1d"].to_numpy(dtype=np.float32), 0.0))
    df["wc_edge_crop_x_vpd"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * vpd).astype(np.float32)
    df["wc_edge_crop_x_eco_wave"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * log_eco).astype(np.float32)
    df["wc_edge_crop_x_thanh_minh"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * df["is_thanh_minh_window"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["osm_track_x_fwi"] = (df["log1p_osm_track_path_km"].to_numpy(dtype=np.float32) * np.tanh(fwi / 10.0)).astype(np.float32)
    df["osm_worship_x_mung1_ram"] = (df["log1p_osm_worship_cemetery_count"].to_numpy(dtype=np.float32) * df["near_mung1_ram"].to_numpy(dtype=np.float32)).astype(np.float32)

    # Base NWP deltas
    df["nwp_has_data"] = df["nwp_rain_t1"].notna().astype(np.float32)
    df["nwp_rain_delta"] = (df["nwp_rain_t1"] - df["rain_mm"]).astype(np.float32)
    df["nwp_vpd_delta"] = (df["nwp_vpd_t1"] - df["vpd_max_kpa"]).astype(np.float32)
    df["nwp_t2m_delta"] = (df["nwp_t2m_t1"] - df["t2m_max"]).astype(np.float32)
    df["nwp_rain_suppress_t1"] = np.where(df["nwp_rain_t1"].notna(), (df["nwp_rain_t1"] >= 5.0).astype(np.float32), 0.0).astype(np.float32)

    # Rich NWP derived physical composites (using nwp_rain_t1 from openmeteo_nwp_t1_t3)
    rain_t1_pos = np.maximum(df["nwp_rain_t1"].to_numpy(dtype=np.float32), 0.0)
    df["nwp_ffdi_proxy_t1"] = np.where(
        df["nwp_aft_vpd_max_t1"].notna() & df["nwp_rain_t1"].notna(),
        df["nwp_aft_vpd_max_t1"].to_numpy(dtype=np.float32)
        * np.log1p(np.maximum(df["nwp_gust_max_t1"].to_numpy(dtype=np.float32), 0.0))
        * np.exp(-0.15 * rain_t1_pos),
        np.nan,
    ).astype(np.float32)
    df["nwp_et0_minus_rain_t1"] = (df["nwp_et0_sum_t1"] - df["nwp_rain_t1"]).astype(np.float32)

    # Rich NWP causal interactions + 3x3 spatial means
    df["nwp_vpd_peak_delta"] = (df["nwp_aft_vpd_max_t1"] - df["vpd_max_kpa"]).astype(np.float32)
    df["nwp_et0_x_eco_wave"] = (df["nwp_et0_sum_t1"].to_numpy(dtype=np.float32) * log_eco).astype(np.float32)
    df["nwp_ffdi_x_osm_track"] = (df["nwp_ffdi_proxy_t1"].to_numpy(dtype=np.float32) * df["log1p_osm_track_path_km"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["nwp_ffdi_x_wc_edge_crop"] = (df["nwp_ffdi_proxy_t1"].to_numpy(dtype=np.float32) * df["wc_edge_forest_crop"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["nwp_dry_hours_x_fwi"] = (df["nwp_dry_hours_rh45_t1"].to_numpy(dtype=np.float32) * np.tanh(fwi / 10.0)).astype(np.float32)
    add_spatial_3x3_means(df, ["nwp_aft_vpd_max_t1", "nwp_et0_sum_t1", "nwp_rain_t1"], adj, n_g)

    for c in [x for x in (NWP_BASE_COLS + NWP_RICH_COLS) if x != "nwp_has_data"]:
        df[c] = df[c].fillna(0.0).astype(np.float32)

    fp = df["forest_prob"].to_numpy(dtype=np.float32)
    elig = df["is_forest_eligible"].to_numpy(dtype=bool)
    df["tier1_fuel_gate"] = np.where((fp < 0.15) | (~elig), 0.0, np.where(fp < 0.30, 0.25 + 0.75 * ((fp - 0.15) / 0.15), 1.0)).astype(np.float32)
    df["industrial_heat_penalty"] = df["grid_id"].map(heat_map).fillna(0.0).astype(np.float32)
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.float32)
    df["is_fresh_regime"] = (df["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0).astype(np.float32)
    df["logit_w24"] = sl(df["weather_risk_24h"].to_numpy())
    df["logit_w48"] = sl(df["weather_risk_48h"].to_numpy())
    df["logit_w72"] = sl(df["weather_risk_72h"].to_numpy())
    df["logit_thermal"] = sl(df["thermal_fire_prob"].to_numpy())
    df["logit_thermal_3x3"] = sl(df["thermal_fire_prob_3x3_max"].to_numpy())
    return df


def fit_simple_residual(
    h: str, fcols: list[str], df_tr: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame,
    g_tr: np.ndarray, g_va: np.ndarray, g_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    tcol, bcol = f"gt_forecast_risk_{h}", f"weather_risk_{h}"
    zb_tr = sl(df_tr.loc[g_tr, bcol].to_numpy())
    zb_va = sl(df_va.loc[g_va, bcol].to_numpy())
    zb_te = sl(df_te.loc[g_te, bcol].to_numpy())
    y_tr_g = df_tr.loc[g_tr, tcol].to_numpy(dtype=np.int32)
    y_va_g = df_va.loc[g_va, tcol].to_numpy(dtype=np.int32)

    X_tr = df_tr.loc[g_tr, fcols].astype(np.float32)
    X_va = df_va.loc[g_va, fcols].astype(np.float32)
    X_te = df_te.loc[g_te, fcols].astype(np.float32)

    dtr = lgb.Dataset(X_tr, label=y_tr_g, init_score=zb_tr)
    dva = lgb.Dataset(X_va, label=y_va_g, init_score=zb_va, reference=dtr)
    m_lgb = lgb.train(
        {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4,
         "min_child_samples": 250, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
         "lambda_l1": 5.0, "lambda_l2": 15.0, "seed": 42, "num_threads": -1, "verbose": -1},
        dtr, num_boost_round=600, valid_sets=[dva], callbacks=[lgb.early_stopping(45, verbose=False)],
    )
    dzv_l = m_lgb.predict(X_va, raw_score=True)
    dzt_l = m_lgb.predict(X_te, raw_score=True)

    sc = StandardScaler()
    Xl_tr = sc.fit_transform(df_tr.loc[g_tr, LIN_COLS].astype(np.float32))
    Xl_va = sc.transform(df_va.loc[g_va, LIN_COLS].astype(np.float32))
    Xl_te = sc.transform(df_te.loc[g_te, LIN_COLS].astype(np.float32))
    m_lr = LogisticRegression(C=0.5, max_iter=300, random_state=42).fit(Xl_tr, y_tr_g)
    dzv_r = sl(m_lr.predict_proba(Xl_va)[:, 1]) - zb_va
    dzt_r = sl(m_lr.predict_proba(Xl_te)[:, 1]) - zb_te

    Dv = np.column_stack([dzv_l, dzv_r])
    Dt = np.column_stack([dzt_l, dzt_r])
    co = minimize(
        lambda c: -float(np.mean(y_va_g * np.log(np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)) + (1 - y_va_g) * np.log(1 - np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)))),
        np.array([0.3, 0.2]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 2,
    ).x
    base_ll = float(log_loss(y_va_g, np.clip(expit(zb_va), 1e-6, 1 - 1e-6)))
    best_a, best_pr = 0.0, float(average_precision_score(y_va_g, expit(zb_va)))
    for a in np.linspace(0.0, 1.0, 21):
        ptry = np.clip(expit(zb_va + a * (Dv @ co)), 1e-6, 1 - 1e-6)
        if float(log_loss(y_va_g, ptry)) <= base_ll + 1e-4 and float(average_precision_score(y_va_g, ptry)) > best_pr + 1e-5:
            best_pr = float(average_precision_score(y_va_g, ptry))
            best_a = float(a)

    zf_va = zb_va + best_a * (Dv @ co)
    zf_te = zb_te + best_a * (Dt @ co)
    pl = LogisticRegression(C=10.0).fit(zf_va.reshape(-1, 1), y_va_g)
    pv = np.zeros(len(df_va), dtype=np.float32)
    pt = np.zeros(len(df_te), dtype=np.float32)
    pv[g_va] = np.clip(pl.predict_proba(zf_va.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)
    pt[g_te] = np.clip(pl.predict_proba(zf_te.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)

    imp = m_lgb.feature_importance(importance_type="gain")
    imp = imp / (imp.sum() + 1e-12)
    top_f = [{"feature": c, "importance": round(float(v), 5)} for c, v in sorted(zip(fcols, imp), key=lambda x: x[1], reverse=True)[:15]]
    return pv, pt, {
        "val_pr_auc": float(average_precision_score(df_va[tcol].to_numpy(dtype=np.int32), pv)),
        "alpha": round(best_a, 3),
        "coefs": [round(float(x), 4) for x in co],
        "top_features": top_f,
        "bundle": {"kind": "simple", "lgbm": m_lgb, "lr": m_lr, "scaler": sc, "platt": pl, "feature_cols": fcols, "alpha": best_a, "coefs": [float(x) for x in co]},
    }


def fit_multi_gbdt_freshboost(
    h: str, fcols: list[str], df_tr: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame,
    g_tr: np.ndarray, g_va: np.ndarray, g_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    tcol, bcol = f"gt_forecast_risk_{h}", f"weather_risk_{h}"
    zb_tr = sl(df_tr.loc[g_tr, bcol].to_numpy())
    zb_va = sl(df_va.loc[g_va, bcol].to_numpy())
    zb_te = sl(df_te.loc[g_te, bcol].to_numpy())
    y_tr_g = df_tr.loc[g_tr, tcol].to_numpy(dtype=np.int32)
    y_va_g = df_va.loc[g_va, tcol].to_numpy(dtype=np.int32)
    is_fr_tr = df_tr.loc[g_tr, "is_fresh_regime"].to_numpy(dtype=np.float32)
    w_fresh = np.where(is_fr_tr == 1.0, 2.0, 1.0).astype(np.float32)

    X_tr = df_tr.loc[g_tr, fcols].astype(np.float32)
    X_va = df_va.loc[g_va, fcols].astype(np.float32)
    X_te = df_te.loc[g_te, fcols].astype(np.float32)

    # 1) LightGBM residual
    dtr = lgb.Dataset(X_tr, label=y_tr_g, init_score=zb_tr)
    dva = lgb.Dataset(X_va, label=y_va_g, init_score=zb_va, reference=dtr)
    m_lgb = lgb.train(
        {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 23, "max_depth": 5,
         "min_child_samples": 220, "feature_fraction": 0.60, "bagging_fraction": 0.80, "bagging_freq": 1,
         "lambda_l1": 4.0, "lambda_l2": 18.0, "seed": 42, "num_threads": -1, "verbose": -1},
        dtr, num_boost_round=800, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    dzv_l = m_lgb.predict(X_va, raw_score=True)
    dzt_l = m_lgb.predict(X_te, raw_score=True)

    # 2) Fresh-weighted LightGBM residual (2x focus on Fresh Ignitions!)
    dtr_fr = lgb.Dataset(X_tr, label=y_tr_g, weight=w_fresh, init_score=zb_tr)
    dva_fr = lgb.Dataset(X_va, label=y_va_g, init_score=zb_va, reference=dtr_fr)
    m_lgb_fr = lgb.train(
        {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4,
         "min_child_samples": 250, "feature_fraction": 0.60, "bagging_fraction": 0.80, "bagging_freq": 1,
         "lambda_l1": 5.0, "lambda_l2": 20.0, "seed": 107, "num_threads": -1, "verbose": -1},
        dtr_fr, num_boost_round=700, valid_sets=[dva_fr], callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    dzv_lf = m_lgb_fr.predict(X_va, raw_score=True)
    dzt_lf = m_lgb_fr.predict(X_te, raw_score=True)

    # 3) XGBoost residual
    dx_tr = xgb.DMatrix(X_tr, label=y_tr_g, base_margin=zb_tr)
    dx_va = xgb.DMatrix(X_va, label=y_va_g, base_margin=zb_va)
    dx_te = xgb.DMatrix(X_te, base_margin=zb_te)
    m_xgb = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "logloss", "learning_rate": 0.02, "max_depth": 4,
         "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.60,
         "reg_alpha": 4.0, "reg_lambda": 20.0, "tree_method": "hist", "seed": 42, "nthread": -1},
        dx_tr, num_boost_round=800, evals=[(dx_va, "va")], early_stopping_rounds=50, verbose_eval=False,
    )
    dzv_x = m_xgb.predict(dx_va, output_margin=True) - zb_va
    dzt_x = m_xgb.predict(dx_te, output_margin=True) - zb_te

    # 4) CatBoost residual
    from catboost import Pool
    cp_tr = Pool(X_tr, label=y_tr_g, baseline=zb_tr)
    cp_va = Pool(X_va, label=y_va_g, baseline=zb_va)
    cp_te = Pool(X_te, baseline=zb_te)
    m_cat = CatBoostClassifier(
        iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=15.0,
        loss_function="Logloss", eval_metric="Logloss", random_seed=42, verbose=0, thread_count=-1,
    )
    m_cat.fit(cp_tr, eval_set=cp_va, early_stopping_rounds=50, verbose=False)
    dzv_c = m_cat.predict(cp_va, prediction_type="RawFormulaVal") - zb_va
    dzt_c = m_cat.predict(cp_te, prediction_type="RawFormulaVal") - zb_te

    # 5) Linear residual stacker
    sc = StandardScaler()
    Xl_tr = sc.fit_transform(df_tr.loc[g_tr, LIN_COLS].astype(np.float32))
    Xl_va = sc.transform(df_va.loc[g_va, LIN_COLS].astype(np.float32))
    Xl_te = sc.transform(df_te.loc[g_te, LIN_COLS].astype(np.float32))
    m_lr = LogisticRegression(C=0.5, max_iter=300, random_state=42).fit(Xl_tr, y_tr_g)
    dzv_r = sl(m_lr.predict_proba(Xl_va)[:, 1]) - zb_va
    dzt_r = sl(m_lr.predict_proba(Xl_te)[:, 1]) - zb_te

    Dv = np.column_stack([dzv_l, dzv_lf, dzv_x, dzv_c, dzv_r])
    Dt = np.column_stack([dzt_l, dzt_lf, dzt_x, dzt_c, dzt_r])
    names = ["lgb", "lgb_fresh", "xgb", "cat", "lr"]
    co = minimize(
        lambda c: -float(np.mean(y_va_g * np.log(np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)) + (1 - y_va_g) * np.log(1 - np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)))),
        np.array([0.25, 0.15, 0.25, 0.25, 0.10]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 5,
    ).x
    base_ll = float(log_loss(y_va_g, np.clip(expit(zb_va), 1e-6, 1 - 1e-6)))
    best_a, best_pr = 0.0, float(average_precision_score(y_va_g, expit(zb_va)))
    for a in np.linspace(0.0, 1.2, 25):
        ptry = np.clip(expit(zb_va + a * (Dv @ co)), 1e-6, 1 - 1e-6)
        if float(log_loss(y_va_g, ptry)) <= base_ll + 2e-4 and float(average_precision_score(y_va_g, ptry)) > best_pr + 1e-5:
            best_pr = float(average_precision_score(y_va_g, ptry))
            best_a = float(a)

    zf_va = zb_va + best_a * (Dv @ co)
    zf_te = zb_te + best_a * (Dt @ co)
    pl = LogisticRegression(C=10.0).fit(zf_va.reshape(-1, 1), y_va_g)
    pv = np.zeros(len(df_va), dtype=np.float32)
    pt = np.zeros(len(df_te), dtype=np.float32)
    pv[g_va] = np.clip(pl.predict_proba(zf_va.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)
    pt[g_te] = np.clip(pl.predict_proba(zf_te.reshape(-1, 1))[:, 1], 0.0, 1.0).astype(np.float32)

    imp = m_lgb.feature_importance(importance_type="gain")
    imp = imp / (imp.sum() + 1e-12)
    top_f = [{"feature": c, "importance": round(float(v), 5)} for c, v in sorted(zip(fcols, imp), key=lambda x: x[1], reverse=True)[:15]]
    return pv, pt, {
        "val_pr_auc": float(average_precision_score(df_va[tcol].to_numpy(dtype=np.int32), pv)),
        "alpha": round(best_a, 3),
        "coefs": {n: round(float(x), 4) for n, x in zip(names, co)},
        "top_features": top_f,
        "bundle": {"kind": "multi", "lgbm": m_lgb, "lgbm_fresh": m_lgb_fr, "xgb": m_xgb, "cat": m_cat, "lr": m_lr, "scaler": sc, "platt": pl, "feature_cols": fcols, "alpha": best_a, "coefs": [float(x) for x in co]},
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)

    print("[Fusion v4.5] Loading base + externals + Rich NWP + HistTrain ...")
    base = pd.read_parquet(FUSION_V3_PATH)
    base["issue_date"] = base["issue_date"].astype(str)
    base["grid_id"] = base["grid_id"].astype(str)

    lunar = pd.read_parquet(LUNAR_PATH)
    osm = pd.read_parquet(OSM_PATH)
    wc = pd.read_parquet(WC_PATH)
    base = base.merge(lunar, on="issue_date", how="left").merge(osm, on="grid_id", how="left").merge(wc, on="grid_id", how="left")
    base = base.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    nwp_base = pd.read_parquet(NWP_BASE_PATH)
    nwp_base["issue_date"] = nwp_base["issue_date"].astype(str)
    nwp_base["grid_id"] = nwp_base["grid_id"].astype(str)

    nwp_rich = pd.read_parquet(NWP_RICH_PATH)
    nwp_rich["issue_date"] = nwp_rich["issue_date"].astype(str)
    nwp_rich["grid_id"] = nwp_rich["grid_id"].astype(str)

    nwp_hist = pd.read_parquet(NWP_HIST_PATH)
    nwp_hist["issue_date"] = nwp_hist["issue_date"].astype(str)
    nwp_hist["grid_id"] = nwp_hist["grid_id"].astype(str)

    grids = sorted(base["grid_id"].unique().tolist())
    n_g = len(grids)
    adj = build_adj_3x3(grids)

    tr_mask_base = base["issue_date"] <= "2024-06-30"
    hm = learn_heat_map(base.loc[tr_mask_base])
    eco_map = {e: i for i, e in enumerate(sorted(base["ecoregion"].astype(str).unique().tolist()))}

    df_24 = prepare_dataset(base, nwp_base, nwp_rich, None, hm, eco_map, adj, n_g)
    df_bf = prepare_dataset(base, nwp_base, nwp_rich, nwp_hist, hm, eco_map, adj, n_g)

    tr_m = df_24["issue_date"] <= "2024-06-30"
    va_m = (df_24["issue_date"] >= "2024-07-01") & (df_24["issue_date"] <= "2025-06-30")
    te_m = df_24["issue_date"] >= "2025-07-01"

    # Strict audit: Val and Test MUST be 100% identical between df_24 and df_bf (ZERO hist-forecast leakage!)
    assert np.allclose(df_24.loc[va_m, "nwp_aft_vpd_max_t1"].to_numpy(), df_bf.loc[va_m, "nwp_aft_vpd_max_t1"].to_numpy(), equal_nan=True)
    assert np.allclose(df_24.loc[te_m, "nwp_aft_vpd_max_t1"].to_numpy(), df_bf.loc[te_m, "nwp_aft_vpd_max_t1"].to_numpy(), equal_nan=True)

    cov_24 = {k: round(float(df_24.loc[m, "nwp_has_data"].mean()) * 100.0, 2) for k, m in (("train", tr_m), ("val", va_m), ("test", te_m))}
    cov_bf = {k: round(float(df_bf.loc[m, "nwp_has_data"].mean()) * 100.0, 2) for k, m in (("train", tr_m), ("val", va_m), ("test", te_m))}
    print(f"[Fusion v4.5] NWP coverage 2024only={cov_24} | BackfillTrain={cov_bf}")

    tr24, va24, te24 = df_24.loc[tr_m].reset_index(drop=True), df_24.loc[va_m].reset_index(drop=True), df_24.loc[te_m].reset_index(drop=True)
    trbf = df_bf.loc[tr_m].reset_index(drop=True)
    # va and te are verified identical
    va_days = va24["issue_date"].nunique()
    te_days = te24["issue_date"].nunique()
    g_tr = (tr24["forest_prob"].to_numpy() >= 0.15) & tr24["is_forest_eligible"].to_numpy(dtype=bool)
    g_va = (va24["forest_prob"].to_numpy() >= 0.15) & va24["is_forest_eligible"].to_numpy(dtype=bool)
    g_te = (te24["forest_prob"].to_numpy() >= 0.15) & te24["is_forest_eligible"].to_numpy(dtype=bool)
    fr_te = te24["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
    dnb_te = (te24["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()

    cols_v4 = [c for c in (BASE_B_COLS + HUMAN_COLS + NWP_BASE_COLS) if c in tr24.columns]
    cols_v45 = [c for c in (BASE_B_COLS + HUMAN_COLS + NWP_BASE_COLS + NWP_RICH_COLS) if c in tr24.columns]

    # Diagnostic correlations on Test Fresh 24h
    probe = [
        "nwp_aft_vpd_max_t1", "nwp_aft_rh_min_t1", "nwp_dry_hours_rh45_t1", "nwp_high_vpd_hours_t1",
        "nwp_et0_sum_t1", "nwp_gust_max_t1", "nwp_aft_swrad_mean_t1", "nwp_aft_cloud_mean_t1",
        "nwp_ffdi_proxy_t1", "nwp_et0_minus_rain_t1", "nwp_night_rh_max_t1", "nwp_aft_vpd_max_t1_3x3",
    ]
    y24_fr = te24.loc[fr_te, "gt_forecast_risk_24h"]
    corrs = {c: round(float(te24.loc[fr_te, c].corr(y24_fr)), 4) for c in probe}
    print(f"[Fusion v4.5] Test Fresh corr(rich_feat, y_24h): {corrs}")

    # Load Baseline Stage 04 + Stage 05 v3 metrics for full historical table
    m3 = json.loads(FUSION_V3_METRICS.read_text(encoding="utf-8"))
    base_npz = np.load(BASE_NPZ)
    s4_v2 = pd.read_parquet(S4_V2_PATH, columns=["issue_date", "grid_id", "year", "target_fire_24h", "target_fire_48h", "target_fire_72h"])
    s4_v2["issue_date"] = pd.to_datetime(s4_v2["issue_date"]).dt.strftime("%Y-%m-%d")
    s4_v2["grid_id"] = s4_v2["grid_id"].astype(str)
    s4_va = s4_v2[s4_v2["year"].isin([2023, 2024])].reset_index(drop=True)
    s4_te = s4_v2[s4_v2["year"] >= 2025].reset_index(drop=True)
    for h in ("24h", "48h", "72h"):
        s4_va[f"base_{h}"] = base_npz[f"val_{h}"]
        s4_te[f"base_{h}"] = base_npz[f"test_{h}"]
    te_base_aligned = te24[["issue_date", "grid_id"]].merge(s4_te[["issue_date", "grid_id", "base_24h", "base_48h", "base_72h"]], on=["issue_date", "grid_id"], how="left")

    results: dict[str, Any] = {"coverage_2024only": cov_24, "coverage_backfill": cov_bf, "test_fresh_corrs": corrs, "horizons": {}}
    saved_models: dict[str, Any] = {}
    saved_p24_m3: np.ndarray | None = None
    saved_p24_m0: np.ndarray | None = None

    for h in ("24h", "48h", "72h"):
        print(f"\n=== Horizon {h} ===")
        tcol = f"gt_forecast_risk_{h}"
        yv = va24[tcol].to_numpy(dtype=np.int32)
        yt = te24[tcol].to_numpy(dtype=np.int32)

        h_res: dict[str, Any] = {}
        pv0, pt0, inf0 = fit_simple_residual(h, cols_v4, tr24, va24, te24, g_tr, g_va, g_te)
        pv1, pt1, inf1 = fit_simple_residual(h, cols_v45, tr24, va24, te24, g_tr, g_va, g_te)
        pv2, pt2, inf2 = fit_simple_residual(h, cols_v45, trbf, va24, te24, g_tr, g_va, g_te)

        # Pick data regime strictly by Val PR-AUC (ZERO peeking at Test!)
        if inf2["val_pr_auc"] >= inf1["val_pr_auc"]:
            chosen_name, chosen_tr = "BackfillTrain", trbf
        else:
            chosen_name, chosen_tr = "2024only", tr24
        print(f"  Val-selected regime for M3: {chosen_name} (M1 val_pr={inf1['val_pr_auc']:.5f} vs M2 val_pr={inf2['val_pr_auc']:.5f})")

        pv3, pt3, inf3 = fit_multi_gbdt_freshboost(h, cols_v45, chosen_tr, va24, te24, g_tr, g_va, g_te)

        # Monotonic 3-tier thresholds strictly on Val (WATCH < WARNING < CRITICAL)
        th_watch = opt_f1_th(yv, pv3)
        th_warn = find_tier_th(yv, pv3, va_days, min_prec=0.60, max_ad=20.0, floor_th=th_watch + 0.02)
        th_crit = find_tier_th(yv, pv3, va_days, min_prec=0.80, max_ad=12.0, floor_th=th_warn + 0.01)
        if th_crit <= th_warn:
            th_crit = round(min(0.95, th_warn + 0.05), 4)
        tiers_m3 = {"watch": th_watch, "warning": th_warn, "critical": th_crit}

        for nm, pv, pt, inf in (
            ("M0_Stage05_v4", pv0, pt0, inf0),
            ("M1_v45_RichNWP_2024only", pv1, pt1, inf1),
            ("M2_v45_RichNWP_BackfillTrain", pv2, pt2, inf2),
            ("M3_v45_MultiGBDT_FreshBoost", pv3, pt3, inf3),
        ):
            th = opt_f1_th(yv, pv)
            h_res[nm] = {
                "all": eval_counts(yt, pt, th, te_days),
                "fresh": eval_counts(yt[fr_te], pt[fr_te], th, te_days),
                "dnb": eval_counts(yt[dnb_te], pt[dnb_te], th, te_days),
                "meta": {k: v for k, v in inf.items() if k != "bundle"},
            }
            print(f"  {nm:30s} | PR={h_res[nm]['all']['pr_auc']:.5f} (val={inf['val_pr_auc']:.5f}) | F1={h_res[nm]['all']['f1']:.5f} | FreshPR={h_res[nm]['fresh']['pr_auc']:.5f} | DNB_PR={h_res[nm]['dnb']['pr_auc']:.5f} | ECE={h_res[nm]['all']['ece']:.5f}")

        # Matched alert count vs M0 (v4)
        m0_tot = h_res["M0_Stage05_v4"]["all"]["alerts"]
        th_m3_match_all = float(np.sort(pt3)[-m0_tot])
        m0_fr_tot = h_res["M0_Stage05_v4"]["fresh"]["alerts"]
        th_m3_match_fr = float(np.sort(pt3[fr_te])[-m0_fr_tot])
        h_res["M3_matched_v4_all"] = eval_counts(yt, pt3, th_m3_match_all, te_days)
        h_res["M3_matched_v4_fresh"] = eval_counts(yt[fr_te], pt3[fr_te], th_m3_match_fr, te_days)

        # Baseline Stage 04 counts
        th_b = opt_f1_th(s4_va[f"target_fire_{h}"].to_numpy(dtype=np.int32), s4_va[f"base_{h}"].to_numpy(dtype=np.float32))
        pb_te_g = np.where(g_te, te_base_aligned[f"base_{h}"].to_numpy(dtype=np.float32), 0.0).astype(np.float32)
        h_res["Baseline_prod"] = {
            "all": eval_counts(yt, pb_te_g, th_b, te_days),
            "fresh": eval_counts(yt[fr_te], pb_te_g[fr_te], th_b, te_days),
        }

        # Monotonic 3-tier eval on M3
        h_res["tiers_m3"] = tiers_m3
        h_res["chosen_regime"] = chosen_name
        h_res["tier_eval_m3"] = {
            tk: {"all": eval_counts(yt, pt3, tv, te_days), "fresh": eval_counts(yt[fr_te], pt3[fr_te], tv, te_days)}
            for tk, tv in tiers_m3.items()
        }

        if h == "24h":
            saved_p24_m3 = pt3.copy()
            saved_p24_m0 = pt0.copy()

        results["horizons"][h] = h_res
        saved_models[h] = {**inf3["bundle"], "chosen_regime": chosen_name, "tiers": tiers_m3}

    # 24h Fresh 1x1 and 3x3 zone-level table (M0 v4 vs M3 v4.5)
    assert saved_p24_m3 is not None and saved_p24_m0 is not None
    n_d = te_days
    Y24 = te24["gt_forecast_risk_24h"].to_numpy(dtype=np.int32).reshape(n_d, n_g)
    FR24 = fr_te.reshape(n_d, n_g)
    Y24_3x3 = ((Y24 @ adj.astype(np.int32)) > 0).astype(np.int32)
    zone_rows = []
    for th in (0.20, 0.15, 0.12, 0.10):
        row = {"th": th}
        for lbl, vec in (("v4", saved_p24_m0), ("v45", saved_p24_m3)):
            P = vec.reshape(n_d, n_g)
            A = (P >= th).astype(np.int32)
            A_3x3 = ((A @ adj.astype(np.int32)) > 0).astype(np.int32)
            tp1 = int(((A == 1) & (Y24 == 1) & FR24).sum())
            al1 = int(((A == 1) & FR24).sum())
            pf = int(((Y24 == 1) & FR24).sum())
            tp3 = int(((A_3x3 == 1) & (Y24 == 1) & FR24).sum())
            pr3 = int(((A == 1) & FR24 & (Y24_3x3 == 1)).sum()) / max(al1, 1)
            row[lbl] = {
                "fresh_alerts_d": round(al1 / n_d, 2),
                "rec_1x1": round(tp1 / pf * 100.0, 2),
                "prec_1x1": round(tp1 / max(al1, 1) * 100.0, 2),
                "rec_3x3": round(tp3 / pf * 100.0, 2),
                "prec_3x3": round(pr3 * 100.0, 2),
            }
        zone_rows.append(row)
    results["fresh_24h_zone_3x3"] = zone_rows

    # Save artifacts
    joblib.dump({"stage": "05_multimodal_fusion_v45", "channel_B": saved_models, "heat_map": hm, "eco_map": eco_map}, MODEL_OUT, compress=3)
    METRICS_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write Markdown Report
    md: list[str] = [
        "# BÁO CÁO STAGE 05 v4.5 — DỰ BÁO `Open-Meteo Rich NWP` (GIỜ CAO ĐIỂM `12h–16h`) & `TRAIN BACKFILL 2022–2023`",
        "",
        f"- **Độ phủ NWP (`2024only`):** Train `{cov_24['train']}%` | Val `{cov_24['val']}%` | Test `{cov_24['test']}%`.",
        f"- **Độ phủ NWP (`BackfillTrain`):** Train `{cov_bf['train']}%` | Val `{cov_bf['val']}%` (**100% `previous-runs`**) | Test `{cov_bf['test']}%` (**100% `previous-runs`**).",
        f"- **Test độc lập:** `2025-07-01..2026-11-13` (`{te_days}` ngày, `N = {len(te24):,}`). Thuần dữ liệu thật, không ghi đè production/`v2`/`v3`/`v4`.",
        "",
    ]

    for h in ("24h", "48h", "72h"):
        hr = results["horizons"][h]
        p0 = hr["M0_Stage05_v4"]["all"]["pr_auc"]
        md += [
            f"## 1. Ablation `4` nhánh — Horizon `{h}` (Chế độ Val chọn cho `M3`: **`{hr['chosen_regime']}`**)",
            "",
            "| Cấu hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for nm in ("M0_Stage05_v4", "M1_v45_RichNWP_2024only", "M2_v45_RichNWP_BackfillTrain", "M3_v45_MultiGBDT_FreshBoost"):
            a, f, d = hr[nm]["all"], hr[nm]["fresh"], hr[nm]["dnb"]
            rp75 = f"{a['rec_p75']*100:.1f}%" if a["rec_p75"] is not None else "—"
            rp80 = f"{a['rec_p80']*100:.1f}%" if a["rec_p80"] is not None else "—"
            md.append(f"| `{nm}` | {a['roc_auc']:.5f} | **{a['pr_auc']:.5f}** | **{a['pr_auc']-p0:+.5f}** | {a['f1']:.5f} | {a['ece']:.5f} | **{f['pr_auc']:.5f}** | **{d['pr_auc']:.5f}** | {rp75} | {rp80} |")
        md.append("")
        md.append(f"- `M3` blend weights: `{hr['M3_v45_MultiGBDT_FreshBoost']['meta']['coefs']}` | `alpha={hr['M3_v45_MultiGBDT_FreshBoost']['meta']['alpha']}`")
        md.append("")

        # Historical TP/FP/FN comparison table
        md += [
            f"### Bảng số lượng tuyệt đối (`{h}`) — `Baseline → v2 → v3 → v4 → v4.5` (ALL & Fresh)",
            "",
            "| Mô hình (ALL) | Tổng báo (`/d`) | **Báo đúng (`TP`)** | **Báo giả (`FP`)** | **Còn thiếu (`FN`)** | `Prec` | `Rec` | `F1` | `PR-AUC` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for lbl, d in (
            ("Baseline gốc", hr["Baseline_prod"]["all"]),
            ("Stage 05 v2", {**m3["channel_B"][h]["v2_test"]["cm"], "alerts": m3["channel_B"][h]["v2_test"]["cm"]["TP"]+m3["channel_B"][h]["v2_test"]["cm"]["FP"], "alerts_per_day": m3["channel_B"][h]["v2_test"]["alerts_per_day"], "tp": m3["channel_B"][h]["v2_test"]["cm"]["TP"], "fp": m3["channel_B"][h]["v2_test"]["cm"]["FP"], "fn": m3["channel_B"][h]["v2_test"]["cm"]["FN"], "precision": m3["channel_B"][h]["v2_test"]["precision"], "recall": m3["channel_B"][h]["v2_test"]["recall"], "f1": m3["channel_B"][h]["v2_test"]["f1"], "pr_auc": m3["channel_B"][h]["v2_test"]["pr_auc"]}),
            ("Stage 05 v3", {**m3["channel_B"][h]["v3_test"]["cm"], "alerts": m3["channel_B"][h]["v3_test"]["cm"]["TP"]+m3["channel_B"][h]["v3_test"]["cm"]["FP"], "alerts_per_day": m3["channel_B"][h]["v3_test"]["alerts_per_day"], "tp": m3["channel_B"][h]["v3_test"]["cm"]["TP"], "fp": m3["channel_B"][h]["v3_test"]["cm"]["FP"], "fn": m3["channel_B"][h]["v3_test"]["cm"]["FN"], "precision": m3["channel_B"][h]["v3_test"]["precision"], "recall": m3["channel_B"][h]["v3_test"]["recall"], "f1": m3["channel_B"][h]["v3_test"]["f1"], "pr_auc": m3["channel_B"][h]["v3_test"]["pr_auc"]}),
            ("Stage 05 v4 (M0)", hr["M0_Stage05_v4"]["all"]),
            ("**Stage 05 v4.5 (M3)**", hr["M3_v45_MultiGBDT_FreshBoost"]["all"]),
            ("↳ v4.5 (cùng số báo v4)", hr["M3_matched_v4_all"]),
        ):
            md.append(f"| {lbl} | {d['alerts']:,} ({d['alerts_per_day']:.1f}/d) | **{d['tp']:,}** | {d['fp']:,} | {d['fn']:,} | {d['precision']*100:.1f}% | {d['recall']*100:.1f}% | {d['f1']:.4f} | {d['pr_auc']:.5f} |")
        md.append("")
        md += [
            "| Mô hình (Riêng Fresh) | Tổng báo (`/d`) | **Báo đúng (`TP`)** | **Báo giả (`FP`)** | **Còn thiếu (`FN`)** | `Prec` | `Rec` | `F1` | `Fresh PR` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for lbl, d in (
            ("Baseline gốc", hr["Baseline_prod"]["fresh"]),
            ("Stage 05 v2", {"alerts": m3["channel_B"][h]["v2_fresh"]["cm"]["TP"]+m3["channel_B"][h]["v2_fresh"]["cm"]["FP"], "alerts_per_day": m3["channel_B"][h]["v2_fresh"]["alerts_per_day"], "tp": m3["channel_B"][h]["v2_fresh"]["cm"]["TP"], "fp": m3["channel_B"][h]["v2_fresh"]["cm"]["FP"], "fn": m3["channel_B"][h]["v2_fresh"]["cm"]["FN"], "precision": m3["channel_B"][h]["v2_fresh"]["precision"], "recall": m3["channel_B"][h]["v2_fresh"]["recall"], "f1": m3["channel_B"][h]["v2_fresh"]["f1"], "pr_auc": m3["channel_B"][h]["v2_fresh"]["pr_auc"]}),
            ("Stage 05 v3", {"alerts": m3["channel_B"][h]["v3_fresh"]["cm"]["TP"]+m3["channel_B"][h]["v3_fresh"]["cm"]["FP"], "alerts_per_day": m3["channel_B"][h]["v3_fresh"]["alerts_per_day"], "tp": m3["channel_B"][h]["v3_fresh"]["cm"]["TP"], "fp": m3["channel_B"][h]["v3_fresh"]["cm"]["FP"], "fn": m3["channel_B"][h]["v3_fresh"]["cm"]["FN"], "precision": m3["channel_B"][h]["v3_fresh"]["precision"], "recall": m3["channel_B"][h]["v3_fresh"]["recall"], "f1": m3["channel_B"][h]["v3_fresh"]["f1"], "pr_auc": m3["channel_B"][h]["v3_fresh"]["pr_auc"]}),
            ("Stage 05 v4 (M0)", hr["M0_Stage05_v4"]["fresh"]),
            ("**Stage 05 v4.5 (M3)**", hr["M3_v45_MultiGBDT_FreshBoost"]["fresh"]),
            ("↳ v4.5 (cùng số báo v4)", hr["M3_matched_v4_fresh"]),
        ):
            md.append(f"| {lbl} | {d['alerts']:,} ({d['alerts_per_day']:.1f}/d) | **{d['tp']:,}** | {d['fp']:,} | {d['fn']:,} | {d['precision']*100:.1f}% | {d['recall']*100:.1f}% | {d['f1']:.4f} | {d['pr_auc']:.5f} |")
        md.append("")

        # Monotonic 3-tier table
        md += [
            f"### 3 Tầng cảnh báo đơn điệu (`WATCH < WARNING < CRITICAL`, `{h}` `v4.5 M3`)",
            "",
            "| Tầng | Ngưỡng | ALL `Prec / FDR` | ALL `Rec` (`TP`) | Ô báo/ngày | Fresh `Rec` (`TP`) | Fresh `Prec` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for tk in ("watch", "warning", "critical"):
            da, df_ = hr["tier_eval_m3"][tk]["all"], hr["tier_eval_m3"][tk]["fresh"]
            md.append(f"| `{tk.upper()}` | `{hr['tiers_m3'][tk]:.4f}` | {da['precision']*100:.1f}% / {da['fdr']*100:.1f}% | {da['recall']*100:.1f}% ({da['tp']:,}) | {da['alerts_per_day']:.2f} | {df_['recall']*100:.1f}% ({df_['tp']:,}) | {df_['precision']*100:.1f}% |")
        md.append("")

    # 24h Fresh 1x1 & 3x3 table
    md += [
        "## 2. Đánh giá `24h` Cháy mới (`Fresh`) ở cấp `1×1` và vùng `3×3` (`v4` vs `v4.5`)",
        "",
        "| Ngưỡng `p_24h` | Fresh `/d` (`v4` → `v4.5`) | `1×1 Rec` (`v4` → **`v4.5`**) | `1×1 Prec` (`v4` → **`v4.5`**) | `3×3 Rec` (`v4` → **`v4.5`**) | `3×3 Prec` (`v4` → **`v4.5`**) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in zone_rows:
        a, b = r["v4"], r["v45"]
        md.append(f"| `{r['th']:.2f}` | {a['fresh_alerts_d']:.1f} → {b['fresh_alerts_d']:.1f} | {a['rec_1x1']:.1f}% → **{b['rec_1x1']:.1f}%** | {a['prec_1x1']:.1f}% → **{b['prec_1x1']:.1f}%** | {a['rec_3x3']:.1f}% → **{b['rec_3x3']:.1f}%** | {a['prec_3x3']:.1f}% → **{b['prec_3x3']:.1f}%** |")
    md.append("")

    # Top 15 features (24h M3)
    md += [
        "## 3. Top 15 đặc trưng quan trọng nhất (`24h`, `M3_v45` LightGBM gain share)",
        "",
        "| # | Feature | Gain Share |",
        "|---:|---|---:|",
    ]
    for i, item in enumerate(results["horizons"]["24h"]["M3_v45_MultiGBDT_FreshBoost"]["meta"]["top_features"], 1):
        md.append(f"| {i} | `{item['feature']}` | {item['importance']:.5f} |")
    md.append("")

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Fusion v4.5] ALL DONE in {time.time()-t0:.1f}s -> {MODEL_OUT}, {METRICS_OUT}, {REPORT_MD}")


if __name__ == "__main__":
    main()
