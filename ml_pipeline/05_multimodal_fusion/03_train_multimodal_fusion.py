"""Step 3 (Commercial Operations & Physical Post-Processing Upgrade — Zero-Cheating, Pure Real Data):
Train Three-Tier Pure Real-Data Fusion Meta-Learner (`LightGBM` monotonic + `CatBoost` + `LogisticRegression`
+ `Isotonic Calibration`) enhanced with 3 Physical Suppression Layers:
  1. Persistent Non-Forest / Industrial Heat Mask (`industrial_heat_penalty`) learned strictly on Train (2023-2024 H1)
     + `configs/regions_vn.yaml` industrial/stubble sources (ZERO Test leakage).
  2. Strict Fuel Gate: hard lock to 0.0 (`NORMAL`) when `forest_prob < 0.15`, smooth attenuation ramp for
     `0.15 <= forest_prob < 0.30` (mixed agro-forest fringe).
  3. Physical Rain-Suppression Gate: attenuates false alarms when `rain_mm >= 12.0 mm/24h` or `FFMC < 72.0`.
  4. Multi-Tier Commercial Threshold Optimization (`NORMAL` / `WATCH` / `WARNING` / `CRITICAL`) & Top-K Daily Rank
     strictly tuned on 12-month `Val (2024-07-01 -> 2025-06-30)` and evaluated untouched on `Test (N = 230,460)`.

Outputs:
  - models/fusion/multimodal_fusion_prod.joblib
  - models/fusion/metrics_fusion_prod.json
  - data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.parquet
  - data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_PROC_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "processed"
OOT_DATASET_PATH = FUSION_PROC_DIR / "fusion_oot_dataset_2023_2026.parquet"
REGIONS_YAML_PATH = PROJECT_ROOT / "configs" / "regions_vn.yaml"

MODEL_DIR = PROJECT_ROOT / "models" / "fusion"
MODEL_OUT_PATH = MODEL_DIR / "multimodal_fusion_prod.joblib"
METRICS_OUT_PATH = MODEL_DIR / "metrics_fusion_prod.json"
ALERTS_PARQUET_PATH = FUSION_PROC_DIR / "vietnam_460_commercial_alerts.parquet"
ALERTS_JSON_PATH = FUSION_PROC_DIR / "vietnam_460_commercial_alerts.json"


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


def eval_binary_preds(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray, threshold_info: Any) -> dict[str, Any]:
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    return {
        "threshold": threshold_info,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 5),
        "precision": round(prec, 5),
        "false_alert_share": round(1.0 - prec, 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "specificity": round(float(spec), 5),
        "fpr": round(float(fpr), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(compute_ece(y_true, y_prob), 5),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def eval_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    return eval_binary_preds(y_true, y_prob, y_pred, round(float(threshold), 4))


def learn_persistent_heat_mask(df_train: pd.DataFrame) -> dict[str, float]:
    """Learn Persistent Non-Forest / Industrial Heat Mask strictly on Train (2023-2024 H1) + regions_vn.yaml.
    ZERO Test data touched.
    Returns: dict[grid_id -> industrial_heat_penalty in [0.0, 0.85]]
    """
    neg_sources: list[dict[str, Any]] = []
    if REGIONS_YAML_PATH.exists():
        cfg = yaml.safe_load(REGIONS_YAML_PATH.read_text(encoding="utf-8")) or {}
        neg_sources = cfg.get("confirmed_negative_sources", [])

    penalties: dict[str, float] = {}
    for gid, grp in df_train.groupby("grid_id", sort=False):
        gid_s = str(gid)
        la = float(grp["grid_lat"].iloc[0])
        lo = float(grp["grid_lon"].iloc[0])

        # 1. Known industrial/agricultural negative source overlap from regions_vn.yaml
        yaml_pen = 0.0
        for src in neg_sources:
            dist_km = math.hypot((la - float(src["lat"])) * 111.0, (lo - float(src["lon"])) * 105.0)
            if dist_km <= max(float(src.get("radius_km", 10.0)), 14.0):
                yaml_pen = 0.65
                break

        # 2. Wet-season / low-fuel persistent non-GFA hotspot frequency on Train ONLY
        # Strictly penalize ONLY grids with high non-forestry hotspots AND ZERO/negligible GFA forest fire scars
        hs = grp["hotspot_count"].to_numpy() > 0
        n_hs = int(hs.sum())
        if n_hs == 0:
            penalties[gid_s] = round(yaml_pen, 4)
            continue

        wet_or_lowfuel = (
            (grp["rain_mm"].to_numpy() >= 5.0)
            | (grp["ffmc"].to_numpy() < 75.0)
            | (grp["forest_prob"].to_numpy() < 0.30)
        )
        gfa_days = int((grp["gfa_fire_count"].to_numpy() > 0).sum())
        no_real_fire = (grp["gfa_fire_count"].to_numpy() == 0) & (grp["gt_active_wildfire"].to_numpy() == 0)

        wet_fp_hs = int((hs & wet_or_lowfuel & no_real_fire).sum())
        total_fp_hs = int((hs & no_real_fire).sum())
        real_fire_days = int((grp["gt_active_wildfire"].to_numpy() == 1).sum())

        wet_fp_rate = wet_fp_hs / (n_hs + 5.0)
        fp_ratio = total_fp_hs / (n_hs + 5.0)

        # Penalize ONLY true persistent industrial/agricultural burn grids (zero GFA scars + predominantly non-fire hotspots)
        if gfa_days == 0 and wet_fp_hs >= 6 and real_fire_days <= 2:
            data_pen = min(0.75, 0.35 + 0.55 * wet_fp_rate)
        elif gfa_days == 0 and total_fp_hs >= 15 and real_fire_days <= 3 and fp_ratio >= 0.70:
            data_pen = min(0.65, 0.30 + 0.45 * fp_ratio)
        else:
            data_pen = 0.0

        penalties[gid_s] = round(float(max(yaml_pen, data_pen)), 4)

    return penalties


def apply_physical_post_processing(
    probs: np.ndarray,
    df_in: pd.DataFrame,
    channel_type: str = "active",
) -> np.ndarray:
    """Apply 3 physical suppression layers strictly grounded in fire physics:
      1) Strict Fuel Gate: hard lock < 0.15 -> 0.0; smooth attenuation ramp on [0.15, 0.30).
      2) Physical Rain-Suppression Gate: heavy rain >= 12 mm/24h or wet fine fuel FFMC < 72.
      3) Persistent Industrial/Agro Heat Mask penalty (Channel A).
    """
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    fp = df_in["forest_prob"].to_numpy(dtype=np.float64)
    elig = df_in["is_forest_eligible"].to_numpy(dtype=bool)
    rain = df_in["rain_mm"].to_numpy(dtype=np.float64)
    ffmc = df_in["ffmc"].to_numpy(dtype=np.float64)
    ind_pen = df_in["industrial_heat_penalty"].to_numpy(dtype=np.float64)

    # 1. Strict Fuel Gate (<0.15 hard zero, [0.15, 0.30) smooth ramp)
    fuel_mult = np.where(
        (fp < 0.15) | (~elig),
        0.0,
        np.where(fp < 0.30, 0.25 + 0.75 * ((fp - 0.15) / 0.15), 1.0),
    )

    # 2. Physical Rain-Suppression Gate (stronger on Channel A & 24h; softer on 48h/72h since rain today can dry by day +3)
    if channel_type == "active":
        rain_mult = np.where(rain >= 12.0, 0.12, np.where(ffmc < 72.0, 0.40, 1.0))
        heat_mult = np.clip(1.0 - 0.60 * ind_pen, 0.20, 1.0)
    elif channel_type == "24h":
        rain_mult = np.where(rain >= 12.0, 0.25, np.where(ffmc < 72.0, 0.55, 1.0))
        heat_mult = np.clip(1.0 - 0.25 * ind_pen, 0.65, 1.0)
    else:
        # 48h / 72h: rain today moderately dampens risk, but dry spell can resume by +48h/+72h
        rain_mult = np.where(rain >= 12.0, 0.45, np.where(ffmc < 72.0, 0.75, 1.0))
        heat_mult = np.clip(1.0 - 0.15 * ind_pen, 0.75, 1.0)

    return np.clip(p * fuel_mult * rain_mult * heat_mult, 0.0, 1.0).astype(np.float32)


def add_tier2_context_features(df: pd.DataFrame, heat_penalty_map: dict[str, float]) -> pd.DataFrame:
    """Engineer Tier 1 Strict Fuel Gate, Industrial Heat Penalty & Tier 2 Real-Data Interactions."""
    df = df.copy()
    fp = df["forest_prob"].to_numpy(dtype=np.float32)
    elig = df["is_forest_eligible"].to_numpy(dtype=bool)
    gate = np.where(
        (fp < 0.15) | (~elig),
        0.0,
        np.where(fp < 0.30, 0.25 + 0.75 * ((fp - 0.15) / 0.15), 1.0),
    )
    df["tier1_fuel_gate"] = gate.astype(np.float32)
    df["industrial_heat_penalty"] = (
        df["grid_id"].astype(str).map(heat_penalty_map).fillna(0.0).astype(np.float32)
    )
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
    df["aerosol_x_thermal"] = (df["aod_550nm"] * df["thermal_fire_prob"]).astype(np.float32)
    return df


ACTIVE_FEATURE_SPEC: list[tuple[str, int]] = [
    ("tier1_fuel_gate", 1),
    ("industrial_heat_penalty", -1),
    ("rain_suppressed_flag", -1),
    ("thermal_clean_score", 1),
    ("forest_prob", 1),
    ("fuel_ratio", 1),
    ("thermal_fire_prob", 1),
    ("thermal_x_gate", 1),
    ("thermal_x_fwi", 1),
    ("thermal_x_vpd", 1),
    ("aerosol_x_thermal", 1),
    ("weather_risk_24h", 1),
    ("hotspot_count", 1),
    ("frp_max", 1),
    ("delta_t_max", 1),
    ("persistence_24h", 1),
    ("persistence_72h", 1),
    ("persistence_hours", 1),
    ("neighbor_fire_count_3x3", 1),
    ("neighbor_3x3_fire_lag1_3d", 1),
    ("vpd_max_kpa", 1),
    ("vpd_mean_7d", 1),
    ("vpd_x_fuel", 1),
    ("fwi", 1),
    ("fwi_max_7d", 1),
    ("ffmc", 1),
    ("ffmc_max_7d", 1),
    ("dmc_mean_14d", 1),
    ("dc_mean_14d", 1),
    ("t2m_max", 1),
    ("rh_min", -1),
    ("rain_mm", -1),
    ("rain_sum_7d", -1),
    ("rain_deficit_14d", 1),
    ("consecutive_dry_days", 1),
    ("ndvi_forest", 0),
    ("oni", 0),
    ("soil_moisture", -1),
    ("co_column_density", 0),
    ("aod_550nm", 0),
    ("is_night", 0),
    ("cloud_obscured", 0),
]

FORECAST_FEATURE_SPEC: list[tuple[str, int]] = [
    ("tier1_fuel_gate", 1),
    ("industrial_heat_penalty", -1),
    ("rain_suppressed_flag", -1),
    ("forest_prob", 1),
    ("forest_ratio", 1),
    ("surface_fuel_ratio", 1),
    ("fuel_ratio", 1),
    ("weather_risk_24h", 1),
    ("weather_risk_48h", 1),
    ("weather_risk_72h", 1),
    ("weather24_x_gate", 1),
    ("weather48_x_gate", 1),
    ("weather72_x_gate", 1),
    ("weather24_x_vpd", 1),
    ("thermal_fire_prob", 1),
    ("hotspot_count", 1),
    ("persistence_24h", 1),
    ("persistence_72h", 1),
    ("neighbor_fire_count_3x3", 1),
    ("neighbor_3x3_fire_lag1_3d", 1),
    ("neighbor_3x3_fire_lag1_7d", 1),
    ("fire_momentum_3d_vs_30d", 1),
    ("vpd_max_kpa", 1),
    ("vpd_mean_7d", 1),
    ("vpd_max_7d", 1),
    ("vpd_x_fuel", 1),
    ("fwi_x_fuel", 1),
    ("vpd_x_dry_days", 1),
    ("fwi", 1),
    ("fwi_mean_7d", 1),
    ("fwi_max_7d", 1),
    ("fwi_mean_14d", 1),
    ("ffmc", 1),
    ("ffmc_max_7d", 1),
    ("dmc_mean_14d", 1),
    ("dc_mean_14d", 1),
    ("isi", 1),
    ("bui", 1),
    ("t2m_max", 1),
    ("rh_min", -1),
    ("wind_kmh", 1),
    ("rain_mm", -1),
    ("rain_sum_7d", -1),
    ("rain_sum_14d", -1),
    ("rain_sum_30d", -1),
    ("rain_deficit_14d", 1),
    ("rain_deficit_30d", 1),
    ("consecutive_dry_days", 1),
    ("ndvi_forest", 0),
    ("oni", 0),
    ("soil_moisture", -1),
    ("co_column_density", 0),
    ("aod_550nm", 0),
    ("population_log", 0),
    ("road_dist_km", 0),
]


def evaluate_topk_and_spatial_3x3(df_in: pd.DataFrame, probs: np.ndarray, target_col: str, pred_mask: np.ndarray) -> dict[str, Any]:
    """Compute Operational Top-K Daily Alert Budget (Top-10, Top-20, Top-30) and 3x3 Spatial Capture Rate."""
    work = df_in[["issue_date", "grid_id", "grid_lat", "grid_lon", target_col]].copy()
    work["prob"] = probs
    work["pred"] = pred_mask.astype(np.int8)

    n_days = int(work["issue_date"].nunique())
    avg_daily_alerts = round(float(work["pred"].sum()) / max(n_days, 1), 2)

    uniq = work[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates("grid_id")
    coord_to_gid = {(round(float(r.grid_lat), 2), round(float(r.grid_lon), 2)): str(r.grid_id) for r in uniq.itertuples()}
    nb_map: dict[str, set[str]] = {}
    for r in uniq.itertuples():
        g = str(r.grid_id)
        s = {g}
        for dl in (-0.25, 0.0, 0.25):
            for do in (-0.25, 0.0, 0.25):
                ng = coord_to_gid.get((round(float(r.grid_lat) + dl, 2), round(float(r.grid_lon) + do, 2)))
                if ng:
                    s.add(ng)
        nb_map[g] = s

    pos_rows = work.loc[work[target_col] == 1]
    total_pos = len(pos_rows)
    if total_pos == 0:
        return {"avg_daily_alerts_at_threshold": avg_daily_alerts, "total_positive_grid_days": 0}

    by_day_pred: dict[str, set[str]] = {}
    by_day_topk: dict[int, dict[str, set[str]]] = {10: {}, 20: {}, 30: {}}
    for dt, grp in work.groupby("issue_date", sort=False):
        by_day_pred[dt] = set(grp.loc[grp["pred"] == 1, "grid_id"].astype(str))
        top_sorted = grp.nlargest(30, "prob")["grid_id"].astype(str).tolist()
        for k in (10, 20, 30):
            by_day_topk[k][dt] = set(top_sorted[:k])

    hit_th_3x3 = 0
    hit_topk_exact = {10: 0, 20: 0, 30: 0}
    hit_topk_3x3 = {10: 0, 20: 0, 30: 0}
    for r in pos_rows.itertuples():
        dt = r.issue_date
        g = str(r.grid_id)
        nbs = nb_map.get(g, {g})
        if by_day_pred.get(dt, set()) & nbs:
            hit_th_3x3 += 1
        for k in (10, 20, 30):
            tk = by_day_topk[k].get(dt, set())
            if g in tk:
                hit_topk_exact[k] += 1
            if tk & nbs:
                hit_topk_3x3[k] += 1

    return {
        "test_days": n_days,
        "avg_daily_alerts_at_threshold": avg_daily_alerts,
        "total_positive_grid_days": int(total_pos),
        "spatial_3x3_recall_at_threshold": round(hit_th_3x3 / total_pos, 5),
        "top_k_budget_recall": {
            f"top_{k}_per_day": {
                "exact_cell_recall": round(hit_topk_exact[k] / total_pos, 5),
                "spatial_3x3_recall": round(hit_topk_3x3[k] / total_pos, 5),
            }
            for k in (10, 20, 30)
        },
    }


def evaluate_operational_event_window(
    df_in: pd.DataFrame,
    probs: np.ndarray,
    target_col: str,
    pred_mask: np.ndarray,
    uncertain_mask: np.ndarray | None = None,
    forest_only: bool = False,
) -> dict[str, Any]:
    """Compute Operational Forestry Evaluation:
      1) Strict Cell-Level metrics (optional forest_prob >= 0.30 filter & clean PU mask).
      2) Event-Window (3x3 spatial neighbors & ±24h temporal tolerance) Precision, Recall, and F1-Score:
         - Avoids penalizing a 1-day-early or adjacent-grid alert in the same forest massif as a False Positive.
    """
    work = df_in[["issue_date", "grid_id", "grid_lat", "grid_lon", "forest_prob", target_col]].copy()
    work["prob"] = probs.astype(np.float32)
    work["pred"] = pred_mask.astype(np.int8)
    work["is_uncertain"] = uncertain_mask.astype(bool) if uncertain_mask is not None else False

    if forest_only:
        work = work.loc[work["forest_prob"] >= 0.30].copy().reset_index(drop=True)

    # 1. Cell-level clean metrics (excluding uncertain rows if provided)
    eval_cell_df = work.loc[~work["is_uncertain"]] if uncertain_mask is not None else work
    y_c = eval_cell_df[target_col].to_numpy(dtype=np.int32)
    p_c = eval_cell_df["prob"].to_numpy(dtype=np.float32)
    yhat_c = eval_cell_df["pred"].to_numpy(dtype=np.int32)
    cell_metrics = eval_binary_preds(y_c, p_c, yhat_c, "applied")

    # 2. Vectorized 3x3 spatial + ±24h temporal Event-Window evaluation
    uniq = df_in[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates("grid_id")
    coord_to_gid = {(round(float(r.grid_lat), 2), round(float(r.grid_lon), 2)): str(r.grid_id) for r in uniq.itertuples()}
    all_grids = sorted(uniq["grid_id"].astype(str).tolist())
    gid_to_idx = {g: i for i, g in enumerate(all_grids)}
    n_g = len(all_grids)

    # Build 460x460 3x3 spatial adjacency matrix (including self)
    adj = np.eye(n_g, dtype=np.float32)
    for r in uniq.itertuples():
        i = gid_to_idx[str(r.grid_id)]
        for dl in (-0.25, 0.0, 0.25):
            for do in (-0.25, 0.0, 0.25):
                ng = coord_to_gid.get((round(float(r.grid_lat) + dl, 2), round(float(r.grid_lon) + do, 2)))
                if ng is not None:
                    adj[i, gid_to_idx[ng]] = 1.0

    # Pivot full spatial grid matrices (T x 460) for true positives and predicted alerts
    dates_sorted = sorted(df_in["issue_date"].unique().tolist())
    full_y = (
        df_in.pivot(index="issue_date", columns="grid_id", values=target_col)
        .reindex(index=dates_sorted, columns=all_grids)
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )
    full_pred = (
        pd.DataFrame({"issue_date": df_in["issue_date"], "grid_id": df_in["grid_id"], "pred": pred_mask.astype(np.float32)})
        .pivot(index="issue_date", columns="grid_id", values="pred")
        .reindex(index=dates_sorted, columns=all_grids)
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )
    if uncertain_mask is not None:
        full_unc = (
            pd.DataFrame({"issue_date": df_in["issue_date"], "grid_id": df_in["grid_id"], "u": uncertain_mask.astype(np.float32)})
            .pivot(index="issue_date", columns="grid_id", values="u")
            .reindex(index=dates_sorted, columns=all_grids)
            .fillna(0)
            .to_numpy(dtype=np.float32)
        )
    else:
        full_unc = np.zeros_like(full_y)

    full_forest = (
        df_in.pivot(index="issue_date", columns="grid_id", values="forest_prob")
        .reindex(index=dates_sorted, columns=all_grids)
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )

    # Spatial 3x3 dilation: any positive / alert in 3x3 neighborhood on day t
    y_3x3 = (full_y @ adj.T) > 0
    pred_3x3 = (full_pred @ adj.T) > 0

    # Temporal ±24h dilation: [t-1, t, t+1]
    def _dilate_pm1d(mat: np.ndarray) -> np.ndarray:
        out = mat.copy()
        if len(mat) > 1:
            out[1:] |= mat[:-1]
            out[:-1] |= mat[1:]
        return out

    y_3x3_pm24 = _dilate_pm1d(y_3x3)
    pred_3x3_pm24 = _dilate_pm1d(pred_3x3)

    # Scope mask: Forested Zone >= 0.30 (if requested) AND non-uncertain for FP accounting
    scope_mask = (full_forest >= 0.30) if forest_only else np.ones_like(full_y, dtype=bool)
    non_unc_mask = full_unc == 0

    # Event-Window Recall: true fires inside scope covered by an alert in 3x3 & ±24h
    true_fires_in_scope = (full_y == 1) & scope_mask
    n_true = int(true_fires_in_scope.sum())
    tp_recall = int((true_fires_in_scope & pred_3x3_pm24).sum())
    ev_recall = tp_recall / n_true if n_true > 0 else 0.0

    # Event-Window Precision: alerts inside scope (excluding uncertain hotspots) matched by a real fire in 3x3 & ±24h
    alerts_in_scope = (full_pred == 1) & scope_mask & non_unc_mask
    n_alerts = int(alerts_in_scope.sum())
    tp_prec = int((alerts_in_scope & y_3x3_pm24).sum())
    fp_event = n_alerts - tp_prec
    ev_prec = tp_prec / n_alerts if n_alerts > 0 else 0.0
    ev_f1 = (2.0 * ev_prec * ev_recall / (ev_prec + ev_recall)) if (ev_prec + ev_recall) > 0 else 0.0

    n_days = max(len(dates_sorted), 1)
    return {
        "scope": "forested_zone_ge_030" if forest_only else "all_460_grids",
        "excluded_uncertain": bool(uncertain_mask is not None),
        "samples_evaluated": int(len(eval_cell_df)),
        "cell_level": cell_metrics,
        "event_window_3x3_pm24h": {
            "true_fire_grid_days": n_true,
            "captured_fires_tp": tp_recall,
            "missed_fires_fn": n_true - tp_recall,
            "evaluated_alerts": n_alerts,
            "verified_alerts_tp": tp_prec,
            "false_alerts_fp": fp_event,
            "avg_daily_alerts": round(n_alerts / n_days, 2),
            "event_recall": round(float(ev_recall), 5),
            "event_precision": round(float(ev_prec), 5),
            "event_false_alert_share": round(float(1.0 - ev_prec), 5),
            "event_f1": round(float(ev_f1), 5),
        },
    }


def select_commercial_threshold_on_val(
    df_val: pd.DataFrame,
    y_val: np.ndarray,
    p_val: np.ndarray,
    channel_type: str,
    target_col: str,
    uncertain_val_mask: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """Tune commercial decision threshold & 4-tier thresholds strictly on 12-month Val (2024-07..2025-06)."""
    if channel_type == "active":
        # Channel A: Optimize Max-F1 strictly on CLEAN Val (excluding Uncertain=-1, matching Stage 03 & PU standard)
        if uncertain_val_mask is not None:
            keep = ~uncertain_val_mask
            y_v = y_val[keep]
            p_v = p_val[keep]
        else:
            y_v = y_val
            p_v = p_val

        best_th = 0.35
        best_f1 = -1.0
        for th in np.linspace(0.20, 0.75, 111):
            y_p = (p_v >= th).astype(np.int32)
            f1_v = f1_score(y_v, y_p, zero_division=0)
            if f1_v > best_f1:
                best_f1 = f1_v
                best_th = float(round(th, 4))

        tier_ths = {
            "watch": round(max(0.14, best_th * 0.40), 4),
            "warning": round(best_th, 4),
            "critical": round(min(0.65, max(0.45, best_th * 1.35)), 4),
        }
    else:
        # Channel B Forecast (24h / 48h / 72h): Optimize Precision-aware F_0.85 on 12-month Val
        best_th = 0.28
        best_obj = -1.0
        for th in np.linspace(0.18, 0.60, 43):
            y_p = (p_val >= th).astype(np.int32)
            prec = precision_score(y_val, y_p, zero_division=0)
            rec = recall_score(y_val, y_p, zero_division=0)
            f1_v = f1_score(y_val, y_p, zero_division=0)
            fb_v = fbeta_score(y_val, y_p, beta=0.85, zero_division=0)
            obj = 0.50 * f1_v + 0.50 * fb_v
            if obj > best_obj and rec >= 0.35 and prec >= 0.42:
                best_obj = obj
                best_th = float(round(th, 4))

        tier_ths = {
            "watch": round(max(0.12, best_th * 0.50), 4),
            "warning": round(best_th, 4),
            "critical": round(min(0.80, best_th * 1.65), 4),
        }

    return best_th, tier_ths


def optimize_ecoregion_thresholds(
    df_val: pd.DataFrame, y_val: np.ndarray, p_val: np.ndarray, global_th: float, beta: float = 0.85
) -> dict[str, float]:
    """Optimize per-ecoregion thresholds on 12-month Val with shrinkage toward global_th."""
    eco_ths: dict[str, float] = {}
    for eco, grp_idx in df_val.groupby("ecoregion").groups.items():
        idx = np.asarray(grp_idx)
        y_e = y_val[idx]
        p_e = p_val[idx]
        if y_e.sum() < 30:
            eco_ths[str(eco)] = global_th
            continue
        best_th = global_th
        best_sc = fbeta_score(y_e, (p_e >= global_th).astype(np.int32), beta=beta, zero_division=0)
        lo = max(0.15, global_th - 0.08)
        hi = min(0.85, global_th + 0.08)
        for th in np.linspace(lo, hi, 33):
            sc = fbeta_score(y_e, (p_e >= th).astype(np.int32), beta=beta, zero_division=0)
            if sc > best_sc + 2e-3:
                best_sc = sc
                best_th = float(th)
        eco_ths[str(eco)] = round(0.50 * best_th + 0.50 * global_th, 4)
    return eco_ths


def apply_ecoregion_thresholds(df_in: pd.DataFrame, probs: np.ndarray, eco_ths: dict[str, float], fallback_th: float) -> np.ndarray:
    th_arr = df_in["ecoregion"].astype(str).map(eco_ths).fillna(fallback_th).to_numpy(dtype=np.float32)
    return (probs >= th_arr).astype(np.int32)


def train_monotonic_meta_channel(
    name: str,
    channel_type: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feat_spec: list[tuple[str, int]],
    target_col: str,
    uncertain_mask_train: np.ndarray | None,
    uncertain_mask_val: np.ndarray | None = None,
    uncertain_mask_test: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    feat_cols = [f[0] for f in feat_spec if f[0] in df_train.columns]
    mono_constraints = [f[1] for f in feat_spec if f[0] in df_train.columns]

    if uncertain_mask_train is not None:
        clean_tr = ~uncertain_mask_train
        X_train = df_train.loc[clean_tr, feat_cols].astype(np.float32)
        y_train = df_train.loc[clean_tr, target_col].to_numpy(dtype=np.int32)
    else:
        X_train = df_train[feat_cols].astype(np.float32)
        y_train = df_train[target_col].to_numpy(dtype=np.int32)

    X_val = df_val[feat_cols].astype(np.float32)
    y_val = df_val[target_col].to_numpy(dtype=np.int32)
    X_test = df_test[feat_cols].astype(np.float32)
    y_test = df_test[target_col].to_numpy(dtype=np.int32)

    # For clean Val early stopping & calibration on Channel A (PU-Learning standard)
    if uncertain_mask_val is not None:
        clean_va = ~uncertain_mask_val
        X_val_fit = X_val.loc[clean_va]
        y_val_fit = y_val[clean_va]
    else:
        clean_va = np.ones(len(df_val), dtype=bool)
        X_val_fit = X_val
        y_val_fit = y_val

    lgbm_meta = lgb.LGBMClassifier(
        n_estimators=450,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        monotone_constraints=mono_constraints,
        colsample_bytree=0.75,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=3.0,
        reg_lambda=8.0,
        min_child_samples=200,
        random_state=42,
        n_jobs=8,
        verbose=-1,
    )
    lgbm_meta.fit(
        X_train,
        y_train,
        eval_set=[(X_val_fit, y_val_fit)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )

    cat_meta = CatBoostClassifier(
        iterations=450,
        learning_rate=0.04,
        depth=5,
        l2_leaf_reg=10.0,
        eval_metric="Logloss",
        random_seed=42,
        thread_count=8,
        verbose=False,
    )
    cat_meta.fit(X_train, y_train, eval_set=(X_val_fit, y_val_fit), early_stopping_rounds=35, verbose=False)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)
    lr_meta = LogisticRegression(C=0.4, max_iter=300, random_state=42)
    lr_meta.fit(X_tr_s, y_train)

    p_val_lgb = lgbm_meta.predict_proba(X_val)[:, 1]
    p_val_cat = cat_meta.predict_proba(X_val)[:, 1]
    p_val_lr = lr_meta.predict_proba(X_va_s)[:, 1]

    p_test_lgb = lgbm_meta.predict_proba(X_test)[:, 1]
    p_test_cat = cat_meta.predict_proba(X_test)[:, 1]
    p_test_lr = lr_meta.predict_proba(X_te_s)[:, 1]

    best_w = (0.45, 0.45, 0.10)
    best_pr = -1.0
    for wl in (0.30, 0.45, 0.55, 0.65):
        for wc in (0.25, 0.35, 0.45, 0.55):
            wr = round(1.0 - wl - wc, 2)
            if wr < 0.05 or wr > 0.25:
                continue
            p_b = wl * p_val_lgb + wc * p_val_cat + wr * p_val_lr
            pr_v = average_precision_score(y_val[clean_va], p_b[clean_va])
            if pr_v > best_pr:
                best_pr = pr_v
                best_w = (wl, wc, wr)

    wl, wc, wr = best_w
    p_val_raw = wl * p_val_lgb + wc * p_val_cat + wr * p_val_lr
    p_test_raw = wl * p_test_lgb + wc * p_test_cat + wr * p_test_lr

    p_val_phys = apply_physical_post_processing(p_val_raw, df_val, channel_type=channel_type)
    p_test_phys = apply_physical_post_processing(p_test_raw, df_test, channel_type=channel_type)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_val_phys[clean_va], y_val[clean_va])

    hard_val_mask = (df_val["forest_prob"].to_numpy() >= 0.15) & (df_val["is_forest_eligible"].to_numpy(dtype=bool))
    hard_test_mask = (df_test["forest_prob"].to_numpy() >= 0.15) & (df_test["is_forest_eligible"].to_numpy(dtype=bool))

    p_val_cal = np.where(hard_val_mask, np.clip(iso.predict(p_val_phys), 0.0, 1.0), 0.0)
    p_test_cal = np.where(hard_test_mask, np.clip(iso.predict(p_test_phys), 0.0, 1.0), 0.0)

    best_th, tier_ths = select_commercial_threshold_on_val(
        df_val, y_val, p_val_cal, channel_type, target_col, uncertain_val_mask=uncertain_mask_val
    )
    beta_eco = 1.0 if channel_type == "active" else 0.85
    df_val_eco = df_val.loc[clean_va].reset_index(drop=True)
    eco_ths = optimize_ecoregion_thresholds(df_val_eco, y_val[clean_va], p_val_cal[clean_va], best_th, beta=beta_eco)

    # 1. Standard ALL-rows Test evaluation (treating Uncertain as 0 — maximum strictness)
    val_metrics_global = eval_binary(y_val[clean_va], p_val_cal[clean_va], best_th)
    test_metrics_all_global = eval_binary(y_test, p_test_cal, best_th)
    y_pred_test_global = (p_test_cal >= best_th).astype(np.int32)
    y_pred_test_eco = apply_ecoregion_thresholds(df_test, p_test_cal, eco_ths, best_th)
    test_metrics_all_eco = eval_binary_preds(y_test, p_test_cal, y_pred_test_eco, eco_ths)

    # 2. PU-Clean Test evaluation (excluding Uncertain=-1, reported side-by-side for full transparency)
    if uncertain_mask_test is not None:
        clean_te = ~uncertain_mask_test
        test_metrics_clean_global = eval_binary(y_test[clean_te], p_test_cal[clean_te], best_th)
        test_metrics_clean_eco = eval_binary_preds(
            y_test[clean_te], p_test_cal[clean_te], y_pred_test_eco[clean_te], eco_ths
        )
    else:
        test_metrics_clean_global = test_metrics_all_global
        test_metrics_clean_eco = test_metrics_all_eco

    # 3. Operational Forestry Evaluation: All-460 vs Forested Zone (>=0.30) & Event-Window 3x3 / ±24h
    op_all_460 = evaluate_operational_event_window(
        df_test, p_test_cal, target_col, y_pred_test_eco, uncertain_mask=uncertain_mask_test, forest_only=False
    )
    op_forested_030 = evaluate_operational_event_window(
        df_test, p_test_cal, target_col, y_pred_test_eco, uncertain_mask=uncertain_mask_test, forest_only=True
    )
    op_topk_eco = evaluate_topk_and_spatial_3x3(df_test, p_test_cal, target_col, y_pred_test_eco)

    imp_lgb = lgbm_meta.feature_importances_ / (lgbm_meta.feature_importances_.sum() + 1e-9)
    imp_cat = cat_meta.get_feature_importance()
    imp_cat = imp_cat / (imp_cat.sum() + 1e-9)
    imp_blend = 0.5 * imp_lgb + 0.5 * imp_cat
    top_feats = [
        {"feature": c, "importance": round(float(v), 5)}
        for c, v in sorted(zip(feat_cols, imp_blend), key=lambda x: x[1], reverse=True)[:10]
    ]

    model_dict = {
        "lgbm_meta": lgbm_meta,
        "cat_meta": cat_meta,
        "lr_meta": lr_meta,
        "scaler": scaler,
        "ensemble_weights": {"lgbm": wl, "catboost": wc, "lr": wr},
        "lgbm_weight": wl,
        "calibrator": iso,
        "feature_cols": feat_cols,
        "channel_type": channel_type,
        "threshold": best_th,
        "tier_thresholds": tier_ths,
        "ecoregion_thresholds": eco_ths,
    }
    info_dict = {
        "channel": name,
        "ensemble_weights": {"lgbm": wl, "catboost": wc, "lr": wr},
        "threshold": best_th,
        "tier_thresholds": tier_ths,
        "ecoregion_thresholds": eco_ths,
        "val_metrics": val_metrics_global,
        "test_metrics": test_metrics_all_global,
        "test_metrics_ecoregion_tuned": test_metrics_all_eco,
        "test_metrics_clean_excl_uncertain": test_metrics_clean_global,
        "test_metrics_clean_ecoregion_tuned": test_metrics_clean_eco,
        "operational_event_window_all_460": op_all_460,
        "operational_event_window_forested_ge_030": op_forested_030,
        "operational_event_and_topk_metrics": op_topk_eco,
        "top_features": top_feats,
    }
    return model_dict, p_test_cal, info_dict


def predict_meta_channel(model_dict: dict[str, Any], df_in: pd.DataFrame) -> np.ndarray:
    X = df_in[model_dict["feature_cols"]].astype(np.float32)
    X_s = model_dict["scaler"].transform(X)
    ew = model_dict["ensemble_weights"]
    p_raw = (
        float(ew["lgbm"]) * model_dict["lgbm_meta"].predict_proba(X)[:, 1]
        + float(ew["catboost"]) * model_dict["cat_meta"].predict_proba(X)[:, 1]
        + float(ew["lr"]) * model_dict["lr_meta"].predict_proba(X_s)[:, 1]
    )
    ch_type = str(model_dict.get("channel_type", "active"))
    p_phys = apply_physical_post_processing(p_raw, df_in, channel_type=ch_type)
    hard_mask = (df_in["forest_prob"].to_numpy() >= 0.15) & (df_in["is_forest_eligible"].to_numpy(dtype=bool))
    return np.where(hard_mask, np.clip(model_dict["calibrator"].predict(p_phys), 0.0, 1.0), 0.0).astype(np.float32)


def decide_commercial_alert(
    row: pd.Series,
    chA_tiers: dict[str, float],
    chB_tiers: dict[str, float],
) -> tuple[str, str]:
    """Tier 3: Commercial 4-Level Decision Engine with Strict Physical Gates."""
    if (row["forest_prob"] < 0.15) or (not bool(row["is_forest_eligible"])):
        return "NORMAL", "NON_FOREST_FUEL_GATE_VETO"

    if float(row["rain_mm"]) >= 12.0:
        return "NORMAL", "PHYSICAL_HEAVY_RAIN_SUPPRESSION"
    if float(row["ffmc"]) < 72.0 and float(row["active_fire_prob"]) < chA_tiers["critical"]:
        return "NORMAL", "PHYSICAL_WET_FUEL_FFMC_SUPPRESSION"

    p_act = float(row["active_fire_prob"])
    p_24 = float(row["forecast_risk_24h"])
    p_48 = float(row["forecast_risk_48h"])
    p_72 = float(row["forecast_risk_72h"])
    p_max_fc = max(p_24, p_48, p_72)
    ind_pen = float(row.get("industrial_heat_penalty", 0.0))

    reasons: list[str] = []
    if ind_pen >= 0.40:
        reasons.append("INDUSTRIAL_HEAT_FILTER_ATTENUATED")
    if float(row["forest_prob"]) < 0.30:
        reasons.append("AGRO_FOREST_FRINGE_DAMPENED")

    if row["thermal_fire_prob"] >= 0.45 and row["is_night"] == 1:
        reasons.append("NIGHT_THERMAL_ANOMALY_CONFIRMED")
    elif row["thermal_fire_prob"] >= 0.45 and row["persistence_24h"] >= 1:
        reasons.append("PERSISTENT_THERMAL_HOTSPOT_CONFIRMED")
    elif row["thermal_fire_prob"] >= 0.38:
        reasons.append("ACTIVE_THERMAL_HOTSPOT")

    if p_max_fc >= chB_tiers["warning"]:
        reasons.append("ELEVATED_WEATHER_RISK_24H_72H")
    elif p_max_fc >= chB_tiers["watch"]:
        reasons.append("DRY_FUEL_WEATHER_WATCH")

    # 4-Level Commercial Decision Matrix
    if p_act >= chA_tiers["critical"] or (p_act >= chA_tiers["warning"] and p_max_fc >= chB_tiers["critical"]):
        return "CRITICAL", "|".join(reasons) or "CRITICAL_ACTIVE_WILDFIRE"
    if p_act >= chA_tiers["warning"] or p_max_fc >= chB_tiers["warning"]:
        return "WARNING", "|".join(reasons) or "HIGH_FIRE_WARNING"
    if p_act >= chA_tiers["watch"] or p_max_fc >= chB_tiers["watch"]:
        return "WATCH", "|".join(reasons) or "EARLY_WATCH_ADVISORY"
    return "NORMAL", "CLEAR_LOW_RISK"


def main() -> None:
    print("[Step 3] Loading Pure Real-Data fusion_oot_dataset_2023_2026.parquet...")
    df = pd.read_parquet(OOT_DATASET_PATH)

    # Strictly causal split: Learn Persistent Non-Forest Heat Mask ONLY on Train (2023-01-01..2024-06-30)!
    train_mask = df["issue_date"] <= "2024-06-30"
    val_mask = (df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")
    test_mask = df["issue_date"] >= "2025-07-01"

    print("[Step 3] Learning Persistent Non-Forest / Industrial Heat Mask strictly on Train (ZERO Test leakage)...")
    heat_penalty_map = learn_persistent_heat_mask(df.loc[train_mask])
    n_penalized = sum(1 for v in heat_penalty_map.values() if v > 0.0)
    print(f"  Penalized persistent non-forest/industrial grids: {n_penalized}/460")

    df = add_tier2_context_features(df, heat_penalty_map)

    df_train = df.loc[train_mask].reset_index(drop=True)
    df_val = df.loc[val_mask].reset_index(drop=True)
    df_test = df.loc[test_mask].reset_index(drop=True)

    print(
        f"  OOT Pure Real-Data Split -> Train(2023-2024 H1): {len(df_train):,} | "
        f"Val(12m 2024 H2-2025 H1): {len(df_val):,} | Test(2025 H2-2026): {len(df_test):,}"
    )

    # Channel A: Active Wildfire with PU-Clean Val/Test evaluation + Forested Zone & 3x3/±24h Event-Window
    print("\n[Step 3] Training Channel A: Active Wildfire (PU-Clean Val Max-F1 + Physical Gates + Event-Window)...")
    uncertain_tr_A = (df_train["gt_real_fire"].to_numpy() == -1)
    uncertain_va_A = (df_val["gt_real_fire"].to_numpy() == -1)
    uncertain_te_A = (df_test["gt_real_fire"].to_numpy() == -1)
    chA_model, _, chA_info = train_monotonic_meta_channel(
        "active_wildfire_channel_A",
        "active",
        df_train,
        df_val,
        df_test,
        ACTIVE_FEATURE_SPEC,
        "gt_active_wildfire",
        uncertain_tr_A,
        uncertain_mask_val=uncertain_va_A,
        uncertain_mask_test=uncertain_te_A,
    )
    tmA_all = chA_info["test_metrics_ecoregion_tuned"]
    tmA_clean = chA_info["test_metrics_clean_ecoregion_tuned"]
    evA_for = chA_info["operational_event_window_forested_ge_030"]["event_window_3x3_pm24h"]
    print(
        f"  [Channel A Test CLEAN (excl Uncertain=-1) th={chA_info['threshold']}] ROC-AUC={tmA_clean['roc_auc']:.5f} | PR-AUC={tmA_clean['pr_auc']:.5f} | "
        f"Recall={tmA_clean['recall']:.4f} | Precision={tmA_clean['precision']:.4f} | F1={tmA_clean['f1']:.4f} | CM={tmA_clean['confusion_matrix']}\n"
        f"  [Channel A Test ALL (Uncertain as 0)] Recall={tmA_all['recall']:.4f} | Precision={tmA_all['precision']:.4f} | F1={tmA_all['f1']:.4f} | CM={tmA_all['confusion_matrix']}\n"
        f"  [Channel A Event-Window 3x3/±24h Forested>=0.30] Event-Recall={evA_for['event_recall']:.4f} | Event-Precision={evA_for['event_precision']:.4f} | Event-F1={evA_for['event_f1']:.4f} | Alerts/d={evA_for['avg_daily_alerts']}"
    )

    # Channel B: Multi-Horizon Forecast Risk (24h, 48h, 72h)
    chB_models: dict[str, Any] = {}
    chB_infos: dict[str, Any] = {}
    uncertain_tr_B = (df_train["forecast_uncertain_flag"].to_numpy() == 1)

    for h_name, t_col in [
        ("24h", "gt_forecast_risk_24h"),
        ("48h", "gt_forecast_risk_48h"),
        ("72h", "gt_forecast_risk_72h"),
    ]:
        print(f"\n[Step 3] Training Channel B ({h_name}): Pure Real-Data Forecast + Physical Gates + Event-Window...")
        m_dict, _, info_dict = train_monotonic_meta_channel(
            f"forecast_risk_{h_name}_channel_B",
            h_name,
            df_train,
            df_val,
            df_test,
            FORECAST_FEATURE_SPEC,
            t_col,
            uncertain_tr_B,
            uncertain_mask_val=None,
            uncertain_mask_test=None,
        )
        chB_models[h_name] = m_dict
        chB_infos[h_name] = info_dict
        tm = info_dict["test_metrics"]
        tme = info_dict["test_metrics_ecoregion_tuned"]
        ev_for = info_dict["operational_event_window_forested_ge_030"]["event_window_3x3_pm24h"]
        ev_all = info_dict["operational_event_window_all_460"]["event_window_3x3_pm24h"]
        print(
            f"  [Channel B {h_name} Cell-Level Global th={info_dict['threshold']}] ROC-AUC={tm['roc_auc']:.5f} | PR-AUC={tm['pr_auc']:.5f} | "
            f"Recall={tm['recall']:.4f} | Precision={tm['precision']:.4f} | F1={tm['f1']:.4f} | CM={tm['confusion_matrix']}\n"
            f"  [Channel B {h_name} Event-Window 3x3/±24h (All 460)] Event-R={ev_all['event_recall']:.4f} | Event-P={ev_all['event_precision']:.4f} | Event-F1={ev_all['event_f1']:.4f}\n"
            f"  [Channel B {h_name} Event-Window 3x3/±24h (Forested>=0.30)] Event-R={ev_for['event_recall']:.4f} | Event-P={ev_for['event_precision']:.4f} | Event-F1={ev_for['event_f1']:.4f} | Alerts/d={ev_for['avg_daily_alerts']}"
        )

    # Save Production Fusion Bundle (with heat_penalty_map and multi-tier thresholds)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fusion_bundle = {
        "stage": "05_multimodal_fusion",
        "architecture": "Pure Real-Data Three-Tier Meta-Learner + Physical Suppression Gates (HeatMask/StrictFuel/RainGate)",
        "data_integrity": "100% Pure Real Satellite & Weather (ZERO simulated smoke, ZERO circular labels)",
        "tier1_fuel_gate_threshold": 0.15,
        "strict_fuel_ramp_upper": 0.30,
        "rain_suppression_mm": 12.0,
        "ffmc_suppression_threshold": 72.0,
        "industrial_heat_penalty_map": heat_penalty_map,
        "channel_A_active_fire": chA_model,
        "channel_B_forecast_horizons": chB_models,
    }
    joblib.dump(fusion_bundle, MODEL_OUT_PATH, compress=3)

    # Export 460-cell Commercial Alerts with industrial_heat_penalty & rank_daily (Top-K)
    latest_date = str(df["issue_date"].max())
    latest_df = df.loc[df["issue_date"] == latest_date].copy().reset_index(drop=True)
    assert len(latest_df) == 460, f"Expected 460 cells on {latest_date}, got {len(latest_df)}"

    latest_df["active_fire_prob"] = np.round(predict_meta_channel(chA_model, latest_df), 5)
    latest_df["forecast_risk_24h"] = np.round(predict_meta_channel(chB_models["24h"], latest_df), 5)
    latest_df["forecast_risk_48h"] = np.round(predict_meta_channel(chB_models["48h"], latest_df), 5)
    latest_df["forecast_risk_72h"] = np.round(predict_meta_channel(chB_models["72h"], latest_df), 5)

    # Compute combined operational risk score for daily Top-K ranking (1 = highest risk in Vietnam today)
    latest_df["_rank_score"] = np.maximum.reduce(
        [
            latest_df["active_fire_prob"].to_numpy(),
            latest_df["forecast_risk_24h"].to_numpy(),
            0.95 * latest_df["forecast_risk_48h"].to_numpy(),
            0.90 * latest_df["forecast_risk_72h"].to_numpy(),
        ]
    )
    latest_df["rank_daily"] = latest_df["_rank_score"].rank(ascending=False, method="first").astype(np.int32)

    chA_tiers = chA_model["tier_thresholds"]
    chB_tiers = chB_models["24h"]["tier_thresholds"]
    decisions = [decide_commercial_alert(row, chA_tiers, chB_tiers) for _, row in latest_df.iterrows()]
    latest_df["commercial_alert_level"] = [d[0] for d in decisions]
    latest_df["trigger_reasons"] = [d[1] for d in decisions]
    latest_df["timestamp"] = f"{latest_date}T00:00:00Z"

    export_cols = [
        "grid_id",
        "timestamp",
        "ecoregion",
        "grid_lat",
        "grid_lon",
        "forest_prob",
        "industrial_heat_penalty",
        "thermal_fire_prob",
        "active_fire_prob",
        "forecast_risk_24h",
        "forecast_risk_48h",
        "forecast_risk_72h",
        "rank_daily",
        "fwi",
        "vpd_max_kpa",
        "ndvi_forest",
        "oni",
        "commercial_alert_level",
        "trigger_reasons",
    ]
    alerts_out = latest_df[export_cols].sort_values("grid_id").reset_index(drop=True)
    alerts_out.to_parquet(ALERTS_PARQUET_PATH, index=False)
    alerts_out.to_json(ALERTS_JSON_PATH, orient="records", indent=2, force_ascii=False)

    alert_counts = {str(k): int(v) for k, v in alerts_out["commercial_alert_level"].value_counts().items()}

    metrics_payload = {
        "stage": "05_multimodal_fusion",
        "architecture": fusion_bundle["architecture"],
        "data_integrity": fusion_bundle["data_integrity"],
        "physical_gates": {
            "penalized_industrial_grids": n_penalized,
            "strict_fuel_hard_veto": 0.15,
            "strict_fuel_smooth_ramp_upper": 0.30,
            "rain_suppression_mm_24h": 12.0,
            "ffmc_suppression_threshold": 72.0,
        },
        "splits": {
            "train_2023_2024_h1": int(len(df_train)),
            "val_12m_2024_h2_2025_h1": int(len(df_val)),
            "test_2025_h2_2026": int(len(df_test)),
        },
        "channel_A_active_wildfire": chA_info,
        "channel_B_forecast_risk": chB_infos,
        "commercial_460_alerts_summary": alert_counts,
    }
    METRICS_OUT_PATH.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[Step 3] Saved Commercial Physical-Gated Fusion model -> {MODEL_OUT_PATH}")
    print(f"[Step 3] Saved Fusion metrics -> {METRICS_OUT_PATH}")
    print(f"[Step 3] Saved 460-cell Commercial Alerts ({latest_date}) -> {ALERTS_PARQUET_PATH}")
    print(f"  Commercial Alert Distribution ({latest_date}): {alert_counts}")


if __name__ == "__main__":
    main()
