"""Step 5 (Stage 05 v4 Controlled Ablation): Measure exact real-world lift on untouched Test 2025 H2-2026
of 4 newly acquired external data sources:
  - Lunar Calendar & Vietnamese Burning Festivals (`vn_lunar_calendar_2012_2026.parquet`)
  - OpenStreetMap Vietnam Infrastructure (`osm_vietnam_460grid.parquet`)
  - ESA WorldCover 2021 10m Forest-Cropland Edge Density (`worldcover_edge_460grid.parquet`)
  - Open-Meteo Previous-Runs / Historical Forecast NWP `t+1..t+3` (`openmeteo_nwp_t1_t3_2022h2_2026.parquet`)

Runs 4 strictly apples-to-apples Residual Stacking ablations on top of Stage 04 v3 OOF (ZERO aerosol, ZERO leakage):
  - `M0_Stage05_v3` (baseline without the 4 new sources)
  - `M1_v4_HumanOnly` (`+ Lunar + OSM + WorldCover Edge`)
  - `M2_v4_NWPOnly` (`+ Open-Meteo t+1..t+3 NWP Forecast`)
  - `M3_v4_Full_Human_plus_NWP` (`+ All 4 sources`)

Evaluates BOTH on full Fusion Test (`2025-07-01..2026-11-13`, N=230,460) AND strictly on the
exact Open-Meteo non-null Test date slice so NWP impact is measured with 100% honesty!

Outputs:
  - models/fusion_v4/multimodal_fusion_v4.joblib
  - models/fusion_v4/metrics_fusion_v4.json
  - reports/STAGE05_V4_HUMAN_NWP_REPORT.md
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
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_V3_PATH = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "processed" / "fusion_oot_dataset_v3_2022h2_2026.parquet"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"
LUNAR_PATH = EXT_DIR / "vn_lunar_calendar_2012_2026.parquet"
OSM_PATH = EXT_DIR / "osm_vietnam_460grid.parquet"
WC_PATH = EXT_DIR / "worldcover_edge_460grid.parquet"
NWP_PATH = EXT_DIR / "openmeteo_nwp_t1_t3_2022h2_2026.parquet"
REGIONS_YAML_PATH = PROJECT_ROOT / "configs" / "regions_vn.yaml"

OUT_DIR = PROJECT_ROOT / "models" / "fusion_v4"
MODEL_OUT = OUT_DIR / "multimodal_fusion_v4.joblib"
METRICS_OUT = OUT_DIR / "metrics_fusion_v4.json"
REPORT_MD = PROJECT_ROOT / "reports" / "STAGE05_V4_HUMAN_NWP_REPORT.md"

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
NWP_COLS = [
    "nwp_has_data", "nwp_rain_t1", "nwp_t2m_t1", "nwp_rh_t1", "nwp_wind_t1", "nwp_vpd_t1",
    "nwp_rain_t2", "nwp_t2m_t2", "nwp_vpd_t2",
    "nwp_rain_t3", "nwp_t2m_t3", "nwp_vpd_t3",
    "nwp_rain_sum_3d_fwd", "nwp_will_rain_t1", "nwp_rain_suppress_t1",
    "nwp_rain_delta", "nwp_vpd_delta", "nwp_t2m_delta",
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


def rec_at_prec(y: np.ndarray, p: np.ndarray, target_p: float) -> float | None:
    o = np.argsort(-p, kind="mergesort")
    ys = y[o].astype(np.float64)
    tp = np.cumsum(ys)
    n_al = np.arange(1, len(ys) + 1, dtype=np.float64)
    idxs = np.flatnonzero((n_al >= 40) & (tp / n_al >= target_p))
    return round(float(tp[int(idxs[-1])] / max(float(ys.sum()), 1.0)), 4) if idxs.size > 0 else None


def eval_m(y: np.ndarray, p: np.ndarray, th: float) -> dict[str, Any]:
    yp = (p >= th).astype(np.int32)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "f1": round(float(f1_score(y, yp, zero_division=0)), 5),
        "precision": round(float(precision_score(y, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(y, yp, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece": round(compute_ece(y, p), 5),
        "rec_p75": rec_at_prec(y, p, 0.75),
        "rec_p80": rec_at_prec(y, p, 0.80),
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


def run_residual_ablation(
    h: str, fcols: list[str], df_tr: pd.DataFrame, df_va: pd.DataFrame, df_te: pd.DataFrame,
    g_tr: np.ndarray, g_va: np.ndarray, g_te: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    tcol, bcol = f"gt_forecast_risk_{h}", f"weather_risk_{h}"
    zb_tr = sl(df_tr.loc[g_tr, bcol].to_numpy())
    zb_va = sl(df_va.loc[g_va, bcol].to_numpy())
    zb_te = sl(df_te.loc[g_te, bcol].to_numpy())
    y_tr_g = df_tr.loc[g_tr, tcol].to_numpy(dtype=np.int32)
    y_va_g = df_va.loc[g_va, tcol].to_numpy(dtype=np.int32)
    y_va_f = df_va[tcol].to_numpy(dtype=np.int32)

    X_tr = df_tr.loc[g_tr, fcols].astype(np.float32)
    X_va = df_va.loc[g_va, fcols].astype(np.float32)
    X_te = df_te.loc[g_te, fcols].astype(np.float32)

    dtr = lgb.Dataset(X_tr, label=y_tr_g, init_score=zb_tr)
    dva = lgb.Dataset(X_va, label=y_va_g, init_score=zb_va, reference=dtr)
    m_lgb = lgb.train(
        {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4,
         "min_child_samples": 250, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
         "lambda_l1": 5.0, "lambda_l2": 15.0, "seed": 42, "num_threads": -1, "verbose": -1},
        dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)],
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
    co = minimize(lambda c: -float(np.mean(y_va_g * np.log(np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)) + (1 - y_va_g) * np.log(1 - np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)))), np.array([0.2, 0.2]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 2).x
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
    th = opt_f1_th(y_va_f, pv)

    imp = m_lgb.feature_importance(importance_type="gain")
    imp = imp / (imp.sum() + 1e-12)
    top_f = [{"feature": c, "importance": round(float(v), 5)} for c, v in sorted(zip(fcols, imp), key=lambda x: x[1], reverse=True)[:15]]
    return pt, {"th": th, "alpha": round(best_a, 3), "coefs": [round(float(x), 4) for x in co], "top_features": top_f, "bundle": {"lgbm": m_lgb, "lr": m_lr, "scaler": sc, "platt": pl, "feature_cols": fcols, "alpha": best_a, "coefs": [float(x) for x in co], "th": th}}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)

    print("[Fusion v4] Loading Fusion v3 base + 4 external datasets ...")
    df = pd.read_parquet(FUSION_V3_PATH)
    df["issue_date"] = df["issue_date"].astype(str)
    df["grid_id"] = df["grid_id"].astype(str)

    lunar = pd.read_parquet(LUNAR_PATH)
    osm = pd.read_parquet(OSM_PATH)
    wc = pd.read_parquet(WC_PATH)
    nwp = pd.read_parquet(NWP_PATH)
    nwp["issue_date"] = nwp["issue_date"].astype(str)
    nwp["grid_id"] = nwp["grid_id"].astype(str)

    df = df.merge(lunar, on="issue_date", how="left")
    df = df.merge(osm, on="grid_id", how="left")
    df = df.merge(wc, on="grid_id", how="left")
    df = df.merge(nwp, on=["issue_date", "grid_id"], how="left")
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    # Human x weather interactions
    vpd = df["vpd_max_kpa"].to_numpy(dtype=np.float32)
    fwi = df["fwi"].to_numpy(dtype=np.float32)
    log_eco = np.log1p(np.maximum(df["eco_fire_1d"].to_numpy(dtype=np.float32), 0.0))
    df["wc_edge_crop_x_vpd"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * vpd).astype(np.float32)
    df["wc_edge_crop_x_eco_wave"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * log_eco).astype(np.float32)
    df["wc_edge_crop_x_thanh_minh"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * df["is_thanh_minh_window"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["osm_track_x_fwi"] = (df["log1p_osm_track_path_km"].to_numpy(dtype=np.float32) * np.tanh(fwi / 10.0)).astype(np.float32)
    df["osm_worship_x_mung1_ram"] = (df["log1p_osm_worship_cemetery_count"].to_numpy(dtype=np.float32) * df["near_mung1_ram"].to_numpy(dtype=np.float32)).astype(np.float32)

    # NWP derived forecast deltas (strictly causal: predicted t+1 minus observed t)
    df["nwp_has_data"] = df["nwp_rain_t1"].notna().astype(np.float32)
    df["nwp_rain_delta"] = (df["nwp_rain_t1"] - df["rain_mm"]).fillna(0.0).astype(np.float32)
    df["nwp_vpd_delta"] = (df["nwp_vpd_t1"] - df["vpd_max_kpa"]).fillna(0.0).astype(np.float32)
    df["nwp_t2m_delta"] = (df["nwp_t2m_t1"] - df["t2m_max"]).fillna(0.0).astype(np.float32)
    df["nwp_rain_suppress_t1"] = np.where(df["nwp_rain_t1"].notna(), (df["nwp_rain_t1"] >= 5.0).astype(np.float32), 0.0).astype(np.float32)
    for c in [x for x in NWP_COLS if x != "nwp_has_data"]:
        df[c] = df[c].fillna(0.0).astype(np.float32)

    # Context columns
    tr_m = df["issue_date"] <= "2024-06-30"
    va_m = (df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")
    te_m = df["issue_date"] >= "2025-07-01"
    hm = learn_heat_map(df.loc[tr_m])
    eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {e: i for i, e in enumerate(eco_cats)}

    fp = df["forest_prob"].to_numpy(dtype=np.float32)
    elig = df["is_forest_eligible"].to_numpy(dtype=bool)
    df["tier1_fuel_gate"] = np.where((fp < 0.15) | (~elig), 0.0, np.where(fp < 0.30, 0.25 + 0.75 * ((fp - 0.15) / 0.15), 1.0)).astype(np.float32)
    df["industrial_heat_penalty"] = df["grid_id"].map(hm).fillna(0.0).astype(np.float32)
    df["logit_w24"] = sl(df["weather_risk_24h"].to_numpy()).astype(np.float32)
    df["logit_w48"] = sl(df["weather_risk_48h"].to_numpy()).astype(np.float32)
    df["logit_w72"] = sl(df["weather_risk_72h"].to_numpy()).astype(np.float32)
    df["logit_thermal"] = sl(df["thermal_fire_prob"].to_numpy()).astype(np.float32)
    df["logit_thermal_3x3"] = sl(df["thermal_fire_prob_3x3_max"].to_numpy()).astype(np.float32)
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)

    df_tr, df_va, df_te = df.loc[tr_m].reset_index(drop=True), df.loc[va_m].reset_index(drop=True), df.loc[te_m].reset_index(drop=True)
    g_tr = (df_tr["forest_prob"].to_numpy() >= 0.15) & df_tr["is_forest_eligible"].to_numpy(dtype=bool)
    g_va = (df_va["forest_prob"].to_numpy() >= 0.15) & df_va["is_forest_eligible"].to_numpy(dtype=bool)
    g_te = (df_te["forest_prob"].to_numpy() >= 0.15) & df_te["is_forest_eligible"].to_numpy(dtype=bool)

    fr_te = df_te["fire_self_3d"].to_numpy() == 0.0
    dnb_te = (df_te["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()
    nwp_te_m = df_te["nwp_has_data"].to_numpy() == 1.0

    print(f"[Fusion v4] NWP coverage -> Train: {df_tr['nwp_has_data'].mean()*100:.1f}% | Val: {df_va['nwp_has_data'].mean()*100:.1f}% | Test: {nwp_te_m.mean()*100:.1f}%")

    # Quick raw correlations of NEW features on Test Fresh Ignitions
    fr_sub = df_te.loc[fr_te]
    new_corrs = {c: round(float(fr_sub[c].corr(fr_sub["gt_forecast_risk_24h"])), 4) for c in ["nwp_rain_t1", "nwp_vpd_t1", "nwp_rain_delta", "nwp_vpd_delta", "nwp_t2m_t1", "wc_edge_forest_crop", "wc_forest_fragmentation", "log1p_osm_track_path_km", "log1p_osm_hamlet_village_count", "is_post_tet_burning", "is_thanh_minh_window"] if fr_sub[c].std() > 1e-6}
    print(f"[Fusion v4] Test Fresh corr(new_feat, y_24h): {new_corrs}")

    ab_defs = [
        ("M0_Stage05_v3", BASE_B_COLS),
        ("M1_v4_HumanOnly", BASE_B_COLS + HUMAN_COLS),
        ("M2_v4_NWPOnly", BASE_B_COLS + NWP_COLS),
        ("M3_v4_Full_Human_plus_NWP", BASE_B_COLS + HUMAN_COLS + NWP_COLS),
    ]
    results: dict[str, Any] = {"nwp_coverage": {"train_pct": round(float(df_tr["nwp_has_data"].mean()*100), 2), "val_pct": round(float(df_va["nwp_has_data"].mean()*100), 2), "test_pct": round(float(nwp_te_m.mean()*100), 2)}, "test_fresh_corrs": new_corrs, "horizons": {}}
    saved_bundles: dict[str, Any] = {}

    md = [
        "# BÁO CÁO ABLATION STAGE 05 v4 — DỮ LIỆU CON NGƯỜI (`Lunar + OSM + WorldCover Edge`) & DỰ BÁO `NWP (t+1..t+3)`",
        "",
        f"- **Độ phủ Open-Meteo NWP thực tế:** Train `{results['nwp_coverage']['train_pct']}%` | Val `{results['nwp_coverage']['val_pct']}%` | Test `{results['nwp_coverage']['test_pct']}%`.",
        f"- **Test `2025-07-01..2026-11-13` (`N = {len(df_te):,}`)** | Thuần dữ liệu thật 100%, 0% aerosol giả lập, 0% stacking leakage.",
        "",
    ]

    for h in ("24h", "48h", "72h"):
        yh = df_te[f"gt_forecast_risk_{h}"].to_numpy(dtype=np.int32)
        md.append(f"## Horizon `{h}` — Controlled 4-Way Ablation (Test Full `N={len(df_te):,}`)")
        md.append("")
        md.append("| Cấu hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs M0`** | **`F1`** | `ECE` | **`Fresh PR`** | **`Fresh F1`** | **`ĐNB PR`** | **`ĐNB F1`** | `Rec@P75` | `Rec@P80` |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        htbl: dict[str, Any] = {}
        m0_pr = None
        for mname, cols in ab_defs:
            cols_ok = [c for c in cols if c in df_tr.columns]
            pt, meta = run_residual_ablation(h, cols_ok, df_tr, df_va, df_te, g_tr, g_va, g_te)
            ma = eval_m(yh, pt, meta["th"])
            mf = eval_m(yh[fr_te], pt[fr_te], meta["th"])
            mdnb = eval_m(yh[dnb_te], pt[dnb_te], meta["th"])
            mnwp = eval_m(yh[nwp_te_m], pt[nwp_te_m], meta["th"]) if nwp_te_m.sum() > 1000 else None
            if m0_pr is None:
                m0_pr = ma["pr_auc"]
            htbl[mname] = {"all": ma, "fresh": mf, "dnb": mdnb, "nwp_slice": mnwp, "meta": {k: v for k, v in meta.items() if k != "bundle"}}
            if mname == "M3_v4_Full_Human_plus_NWP":
                saved_bundles[h] = meta["bundle"]
            r75 = f"{ma['rec_p75']*100:.1f}%" if ma["rec_p75"] is not None else "—"
            r80 = f"{ma['rec_p80']*100:.1f}%" if ma["rec_p80"] is not None else "—"
            md.append(f"| `{mname}` | {ma['roc_auc']:.5f} | **{ma['pr_auc']:.5f}** | **{ma['pr_auc']-m0_pr:+.5f}** | **{ma['f1']:.5f}** | {ma['ece']:.5f} | **{mf['pr_auc']:.5f}** | {mf['f1']:.4f} | **{mdnb['pr_auc']:.5f}** | {mdnb['f1']:.4f} | {r75} | {r80} |")
        md.append("")

        # Print exact Open-Meteo non-null slice comparison when relevant
        if nwp_te_m.sum() > 1000 and nwp_te_m.mean() < 0.99:
            md.append(f"### Horizon `{h}` — Chỉ trên lát Test có Open-Meteo NWP thực (`N={int(nwp_te_m.sum()):,}`)")
            md.append("")
            md.append("| Cấu hình | `PR-AUC` | `F1` | `ECE` |")
            md.append("|---|---:|---:|---:|")
            for mname, _ in ab_defs:
                mn = htbl[mname]["nwp_slice"]
                if mn:
                    md.append(f"| `{mname}` | **{mn['pr_auc']:.5f}** | {mn['f1']:.5f} | {mn['ece']:.5f} |")
            md.append("")

        # Top features in M3
        if h == "24h":
            md.extend(["### Top 15 Residual Features (`M3_v4_Full`, `24h`)", "", "| # | Feature | Gain Share |", "|---:|---|---:|"])
            for i, tf in enumerate(htbl["M3_v4_Full_Human_plus_NWP"]["meta"]["top_features"], 1):
                md.append(f"| {i} | `{tf['feature']}` | {tf['importance']:.5f} |")
            md.append("")
        results["horizons"][h] = htbl

    joblib.dump({"stage": "05_multimodal_fusion_v4", "channel_B": saved_bundles, "heat_map": hm, "eco_map": eco_map}, MODEL_OUT, compress=3)
    METRICS_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"[Fusion v4] Saved -> {MODEL_OUT}, {METRICS_OUT}, {REPORT_MD} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
