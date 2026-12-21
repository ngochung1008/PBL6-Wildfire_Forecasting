"""Step 2b (Stage 05 Pure Real Multimodal Fusion v2): Build strictly non-leaking OOT dataset
(`2022-07-01 -> 2026-11-13`, 734,620 rows = 1,597 days x 460 grids).

Fixes vs Stage 05 prod (`02_build_fusion_dataset.py`):
  1. ZERO synthetic/leaked aerosol columns (`aod_550nm`, `co_column_density`, `uv_aerosol_index`,
     `aerosol_x_thermal` completely REMOVED and guarded by hard assertion!).
  2. ZERO drifted columns (`oni`, `soil_moisture`, `ndvi_forest`, `evi_forest` excluded in favor
     of Stage 04 v2 clean features: `soil_water_bucket`, `ndvi_anom`, weather z-score anomalies).
  3. ZERO stacking overlap leakage: joins strictly causal expanding-window OOF predictions from
     Stage 03 v2 (`stage03_v2_oof_2022h2_2026.parquet`) and Stage 04 v2 (`stage04_v2_oof_2022h2_2026.parquet`).
  4. Adds strictly causal spatiotemporal thermal features for Channel A (`thermal_fire_prob_lag1d/2d`,
     `thermal_fire_prob_max_3d`, `thermal_fire_prob_3x3_max/mean`, `thermal_fire_prob_3x3_lag1d_max`)
     to help detect cloud-obscured GFA fires.
  5. Verifies exact target equality against `fusion_oot_dataset_2023_2026.parquet` on Test
     (`2025-07-01 -> 2026-11-13`, N = 230,460).

Outputs:
  - data/05_multimodal_fusion/processed/fusion_oot_dataset_v2_2022h2_2026.parquet
  - data/05_multimodal_fusion/processed/fusion_oot_v2_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_PROC_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "processed"
PROD_OOT_PATH = FUSION_PROC_DIR / "fusion_oot_dataset_2023_2026.parquet"
OUT_PARQUET = FUSION_PROC_DIR / "fusion_oot_dataset_v2_2022h2_2026.parquet"
OUT_SUMMARY = FUSION_PROC_DIR / "fusion_oot_v2_summary.json"

FOREST_GRID_PATH = (
    PROJECT_ROOT / "data/01_forest_segmentation/processed/forest_model_predictions_grid.parquet"
)
WEATHER_V2_PATH = (
    PROJECT_ROOT / "data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_v2.parquet"
)
STAGE04_OOF_PATH = (
    PROJECT_ROOT / "models/weather_risk_v2/stage04_v2_oof_2022h2_2026.parquet"
)
STAGE03_OOF_PATH = (
    PROJECT_ROOT / "models/thermal_fire_v2/stage03_v2_oof_2022h2_2026.parquet"
)
GFA_ZIP_PATH = PROJECT_ROOT / "data/03_thermal_fire_detection/raw/gfa/SHP_ignitions.zip"
CATALOG_JSON_PATH = (
    PROJECT_ROOT / "data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.json"
)

FORBIDDEN_COLS = {
    "aod_550nm",
    "co_column_density",
    "uv_aerosol_index",
    "aerosol_x_thermal",
    "smoke_visual_prob",
    "smoke_sensor_prob",
    "oni",
    "soil_moisture",
    "ndvi_forest",
    "evi_forest",
}


def snap_to_grid_id(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    s_lat = np.round(lat / 0.25) * 0.25
    s_lon = np.round(lon / 0.25) * 0.25
    lat_int = np.round(s_lat * 100).astype(np.int32)
    lon_int = np.round(s_lon * 100).astype(np.int32)
    return np.array([f"VN_025_{la:04d}_{lo:05d}" for la, lo in zip(lat_int, lon_int)])


def load_gfa_verified_grid_days(valid_grid_ids: set[str]) -> pd.DataFrame:
    print("[Fusion v2 FE] Loading independent GFA 2022-2026 ignition shapefiles...")
    records = []
    for yr in (2022, 2023, 2024, 2025, 2026):
        vsi = f"/vsizip/{GFA_ZIP_PATH.as_posix()}/GFA_v20260408_ignitions_{yr}.shp"
        try:
            df = pyogrio.read_dataframe(
                vsi,
                read_geometry=False,
                columns=["lat", "lon", "size", "duration", "start_date", "end_date", "landcover"],
            )
        except Exception:
            continue
        vn_mask = (
            (df["lat"] >= 8.0)
            & (df["lat"] <= 24.0)
            & (df["lon"] >= 102.0)
            & (df["lon"] <= 110.0)
        )
        df = df.loc[vn_mask].copy()
        if len(df) == 0:
            continue
        df["grid_id"] = snap_to_grid_id(
            df["lat"].to_numpy(dtype=np.float64),
            df["lon"].to_numpy(dtype=np.float64),
        )
        df = df.loc[df["grid_id"].isin(valid_grid_ids)].copy()
        is_forest_lc = ~df["landcover"].astype(str).isin(["Urban and built-up", "Croplands"])
        df = df.loc[is_forest_lc | (df["size"] >= 0.8)].copy()

        starts = pd.to_datetime(df["start_date"], errors="coerce")
        ends = pd.to_datetime(df["end_date"], errors="coerce").fillna(starts)
        for gid, s_dt, e_dt, sz in zip(df["grid_id"], starts, ends, df["size"]):
            if pd.isna(s_dt):
                continue
            max_e = min(e_dt, s_dt + pd.Timedelta(days=14))
            for d in pd.date_range(s_dt, max_e, freq="D"):
                records.append((gid, d.strftime("%Y-%m-%d"), float(sz)))

    if not records:
        return pd.DataFrame(columns=["grid_id", "issue_date", "gfa_fire_count", "gfa_max_size"])
    gfa_df = pd.DataFrame(records, columns=["grid_id", "issue_date", "size"])
    gfa_agg = gfa_df.groupby(["grid_id", "issue_date"], as_index=False).agg(
        gfa_fire_count=("size", "size"), gfa_max_size=("size", "max")
    )
    print(f"  Extracted {len(gfa_agg):,} verified GFA grid-days (2022-2026).")
    return gfa_agg


def load_catalog_verified_grid_days(valid_grid_ids: set[str]) -> pd.DataFrame:
    records = []
    if CATALOG_JSON_PATH.exists():
        raw = json.loads(CATALOG_JSON_PATH.read_text(encoding="utf-8"))
        for ev in raw.get("events", []):
            gid = str(ev.get("grid_id", ""))
            if gid not in valid_grid_ids:
                continue
            s_dt = pd.to_datetime(ev.get("start_date"), errors="coerce")
            e_dt = pd.to_datetime(ev.get("end_date") or ev.get("start_date"), errors="coerce")
            if pd.isna(s_dt) or s_dt.year < 2022:
                continue
            max_e = min(e_dt, s_dt + pd.Timedelta(days=14))
            for d in pd.date_range(s_dt, max_e, freq="D"):
                records.append((gid, d.strftime("%Y-%m-%d")))
    if not records:
        return pd.DataFrame(columns=["grid_id", "issue_date", "catalog_event_hit"])
    out = pd.DataFrame(records, columns=["grid_id", "issue_date"]).drop_duplicates()
    out["catalog_event_hit"] = np.int8(1)
    return out


def build_queen8_adj(sorted_grids: list[str]) -> np.ndarray:
    n_g = len(sorted_grids)
    coords = []
    for gid in sorted_grids:
        parts = gid.split("_")
        coords.append((round(int(parts[2]) / 100.0, 2), round(int(parts[3]) / 100.0, 2)))
    c2i = {c: i for i, c in enumerate(coords)}
    adj = np.zeros((n_g, n_g), dtype=np.float32)
    for i, (la, lo) in enumerate(coords):
        for dl in (-0.25, 0.0, 0.25):
            for do in (-0.25, 0.0, 0.25):
                if dl == 0.0 and do == 0.0:
                    continue
                j = c2i.get((round(la + dl, 2), round(lo + do, 2)))
                if j is not None:
                    adj[i, j] = 1.0
    return adj


def main() -> None:
    print("[Fusion v2 FE] Loading canonical 460-cell Stage 01 forest mask...")
    forest_grid = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id", "is_forest_eligible"])
    forest_grid["grid_id"] = forest_grid["grid_id"].astype(str)
    valid_grid_ids = set(forest_grid["grid_id"].unique())
    assert len(valid_grid_ids) == 460

    print("[Fusion v2 FE] Loading clean weather_forecast_grid_features_v2.parquet (>= 2022-07-01)...")
    w_df = pd.read_parquet(WEATHER_V2_PATH)
    w_df["issue_date"] = pd.to_datetime(w_df["issue_date"]).dt.strftime("%Y-%m-%d")
    w_df["grid_id"] = w_df["grid_id"].astype(str)
    df = w_df.loc[w_df["issue_date"] >= "2022-07-01"].copy().reset_index(drop=True)
    del w_df
    print(f"  Loaded {len(df):,} rows ({df['issue_date'].min()} -> {df['issue_date'].max()})")

    # Merge forest mask & strictly causal OOF Stage 04 v2 and Stage 03 v2
    df = df.merge(forest_grid, on="grid_id", how="left")

    print("[Fusion v2 FE] Merging strictly causal Stage 04 v2 OOF...")
    s4 = pd.read_parquet(
        STAGE04_OOF_PATH,
        columns=["grid_id", "issue_date", "weather_risk_24h", "weather_risk_48h", "weather_risk_72h"],
    )
    s4["grid_id"] = s4["grid_id"].astype(str)
    s4["issue_date"] = s4["issue_date"].astype(str)
    df = df.merge(s4, on=["grid_id", "issue_date"], how="left")
    for c in ("weather_risk_24h", "weather_risk_48h", "weather_risk_72h"):
        assert int(df[c].isna().sum()) == 0, f"Missing Stage 04 OOF values in {c}!"

    print("[Fusion v2 FE] Merging strictly causal Stage 03 v2 OOF...")
    s3 = pd.read_parquet(STAGE03_OOF_PATH)
    s3["grid_id"] = s3["grid_id"].astype(str)
    s3["issue_date"] = s3["issue_date"].astype(str)
    s3 = s3.drop(columns=[c for c in ("oof_fold",) if c in s3.columns])
    df = df.merge(s3, on=["grid_id", "issue_date"], how="left")

    thermal_zero_cols = [
        "thermal_fire_prob",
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
    for c in thermal_zero_cols:
        df[c] = df[c].fillna(0.0).astype(np.float32)

    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    sorted_dates = sorted(df["issue_date"].unique().tolist())
    sorted_grids = sorted(df["grid_id"].unique().tolist())
    n_t, n_g = len(sorted_dates), len(sorted_grids)
    assert n_g == 460 and len(df) == n_t * n_g, f"Panel not dense: {len(df)} != {n_t} * {n_g}"

    # Strictly causal spatiotemporal thermal context (for cloud-obscured GFA fire recovery in Channel A)
    print("[Fusion v2 FE] Computing causal spatiotemporal thermal lags & 3x3 neighbor context...")
    adj = build_queen8_adj(sorted_grids)
    deg = np.maximum(adj.sum(axis=1), 1.0)
    tp = df["thermal_fire_prob"].to_numpy(dtype=np.float32).reshape(n_t, n_g)

    tp_lag1 = np.zeros_like(tp)
    tp_lag1[1:] = tp[:-1]
    tp_lag2 = np.zeros_like(tp)
    tp_lag2[2:] = tp[:-2]
    tp_max3 = np.maximum.reduce([tp, tp_lag1, tp_lag2])

    tp_3x3_mean = (tp @ adj.T) / deg[None, :]
    tp_3x3_max = np.zeros_like(tp)
    tp_3x3_lag1_max = np.zeros_like(tp)
    for i in range(n_g):
        nbs = np.flatnonzero(adj[i] > 0)
        if nbs.size > 0:
            tp_3x3_max[:, i] = tp[:, nbs].max(axis=1)
            tp_3x3_lag1_max[:, i] = tp_lag1[:, nbs].max(axis=1)

    df["thermal_fire_prob_lag1d"] = tp_lag1.reshape(-1).astype(np.float32)
    df["thermal_fire_prob_lag2d"] = tp_lag2.reshape(-1).astype(np.float32)
    df["thermal_fire_prob_max_3d"] = tp_max3.reshape(-1).astype(np.float32)
    df["thermal_fire_prob_3x3_max"] = tp_3x3_max.reshape(-1).astype(np.float32)
    df["thermal_fire_prob_3x3_mean"] = tp_3x3_mean.reshape(-1).astype(np.float32)
    df["thermal_fire_prob_3x3_lag1d_max"] = tp_3x3_lag1_max.reshape(-1).astype(np.float32)
    df["has_hotspot_today"] = (df["hotspot_count"] > 0).astype(np.int8)
    df["is_night"] = (df["night_fire_ratio"] >= 0.5).astype(np.int8)
    df["forest_prob"] = df["fuel_prob_mean"].astype(np.float32)

    # Independent physical verification sources (GFA + Catalog)
    gfa_agg = load_gfa_verified_grid_days(valid_grid_ids)
    cat_agg = load_catalog_verified_grid_days(valid_grid_ids)
    df = df.merge(gfa_agg, on=["grid_id", "issue_date"], how="left")
    df = df.merge(cat_agg, on=["grid_id", "issue_date"], how="left")
    df["gfa_fire_count"] = df["gfa_fire_count"].fillna(0).astype(np.int16)
    df["gfa_max_size"] = df["gfa_max_size"].fillna(0.0).astype(np.float32)
    df["catalog_event_hit"] = df["catalog_event_hit"].fillna(0).astype(np.int8)

    in_forest_core = (df["forest_prob"] >= 0.25) & (df["is_forest_eligible"].astype(bool))
    is_valid_forest_gate = (df["forest_prob"] >= 0.15) & (df["is_forest_eligible"].astype(bool))

    is_pos_active = (
        (df["gfa_fire_count"] > 0)
        | (df["catalog_event_hit"] == 1)
        | ((df["stage03_gt_real_fire"] == 1) & in_forest_core)
    )
    is_uncertain_active = (~is_pos_active) & (df["stage03_gt_real_fire"] == -1)
    df["gt_real_fire"] = np.where(is_pos_active, 1, np.where(is_uncertain_active, -1, 0)).astype(np.int8)
    df["gt_active_wildfire"] = (df["gt_real_fire"] == 1).astype(np.int8)

    df["gt_forecast_risk_24h"] = (is_valid_forest_gate & (df["target_fire_24h"] == 1)).astype(np.int8)
    df["gt_forecast_risk_48h"] = (is_valid_forest_gate & (df["target_fire_48h"] == 1)).astype(np.int8)
    df["gt_forecast_risk_72h"] = (is_valid_forest_gate & (df["target_fire_72h"] == 1)).astype(np.int8)
    df["forecast_uncertain_flag"] = ((df["stage03_gt_real_fire"] == -1) & (df["gt_forecast_risk_24h"] == 0)).astype(np.int8)

    # Hard check: ZERO synthetic/leaked/drifted columns
    leaked_present = sorted(FORBIDDEN_COLS & set(df.columns))
    assert not leaked_present, f"FORBIDDEN columns leaked into Fusion v2: {leaked_present}"

    keep_cols = [
        "grid_id", "issue_date", "year", "month", "ecoregion", "grid_lat", "grid_lon",
        "is_forest_eligible", "forest_prob", "forest_ratio", "surface_fuel_ratio", "fuel_ratio",
        "elevation_mean", "slope_mean", "population_log", "road_dist_km",
        # Strictly causal Stage 03 v2 OOF + real thermal features
        "thermal_fire_prob", "thermal_fire_prob_lag1d", "thermal_fire_prob_lag2d",
        "thermal_fire_prob_max_3d", "thermal_fire_prob_3x3_max", "thermal_fire_prob_3x3_mean",
        "thermal_fire_prob_3x3_lag1d_max", "has_hotspot_today",
        "hotspot_count", "frp_max", "frp_sum", "t4_max", "delta_t_max",
        "night_fire_ratio", "persistence_24h", "persistence_72h", "persistence_hours",
        "neighbor_fire_count_3x3", "conf_mean", "unique_sensors",
        "wc_tree_ratio", "wc_nonforest_ratio", "spatial_spread_km", "high_conf_ratio",
        # Strictly causal Stage 04 v2 OOF
        "weather_risk_24h", "weather_risk_48h", "weather_risk_72h",
        # Clean Stage 04 v2 weather & drought features (ZERO aerosol, ZERO drifted oni/soil_moisture/raw ndvi)
        "vpd_max_kpa", "vpd_mean_7d", "vpd_max_7d", "vpd_x_fuel", "fwi_x_fuel", "vpd_x_dry_days",
        "vpd_anom_z", "fwi_anom_z", "ffmc_anom_z", "t2m_anom_z", "rh_anom_z",
        "rain14_ratio_clim", "rain30_ratio_clim", "consecutive_hot_dry_days",
        "fwi", "fwi_mean_7d", "fwi_max_7d", "fwi_mean_14d", "fwi_max_14d",
        "ffmc", "ffmc_mean_7d", "ffmc_max_7d", "dmc", "dmc_mean_14d", "dc", "dc_mean_14d",
        "isi", "bui", "t2m_max", "t2m_max_7d", "rh_min", "wind_kmh",
        "rain_mm", "rain_3d", "rain_sum_7d", "rain_sum_14d", "rain_sum_30d",
        "rain_deficit_7d", "rain_deficit_14d", "rain_deficit_30d",
        "consecutive_dry_days", "days_since_rain_ge_5mm", "soil_water_bucket",
        "ndvi_anom", "has_dynamic_ndvi", "is_fresh_regime",
        "fire_self_1d", "fire_self_3d", "fire_prev_30d", "days_since_fire",
        "neighbor_3x3_fire_lag1_3d", "neighbor_3x3_fire_lag1_7d", "fire_momentum_3d_vs_30d",
        "clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr",
        "is_night", "cloud_obscured",
        # Independent ground-truth evidence & labels
        "gfa_fire_count", "gfa_max_size", "catalog_event_hit", "stage03_gt_real_fire",
        "gt_real_fire", "gt_active_wildfire",
        "gt_forecast_risk_24h", "gt_forecast_risk_48h", "gt_forecast_risk_72h",
        "forecast_uncertain_flag",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    # Double-check zero nulls
    total_nulls = int(df.isna().sum().sum())
    assert total_nulls == 0, f"Found {total_nulls} nulls in Fusion v2 dataset!"

    # Verify exact target equality against production Test slice (2025-07-01..2026-11-13)
    target_cols = ["gt_real_fire", "gt_active_wildfire", "gt_forecast_risk_24h", "gt_forecast_risk_48h", "gt_forecast_risk_72h"]
    target_diff: dict[str, int] = {}
    if PROD_OOT_PATH.exists():
        prod = pd.read_parquet(PROD_OOT_PATH, columns=["grid_id", "issue_date"] + target_cols)
        prod_te = prod.loc[prod["issue_date"] >= "2025-07-01"].sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
        v2_te = df.loc[df["issue_date"] >= "2025-07-01", ["grid_id", "issue_date"] + target_cols].sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
        assert len(prod_te) == len(v2_te), f"Test row count mismatch: {len(prod_te)} vs {len(v2_te)}"
        assert (prod_te["issue_date"].values == v2_te["issue_date"].values).all()
        assert (prod_te["grid_id"].values == v2_te["grid_id"].values).all()
        for tc in target_cols:
            n_diff = int((prod_te[tc].to_numpy() != v2_te[tc].to_numpy()).sum())
            target_diff[tc] = n_diff
        print(f"[Fusion v2 FE] Test target exact-match check vs Prod (N={len(v2_te):,}): {target_diff}")

    FUSION_PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)

    vc_gt = df["gt_real_fire"].value_counts().to_dict()
    summary = {
        "version": "v2_pure_real_zero_aerosol_zero_stacking_leak",
        "rows": int(len(df)),
        "unique_grid_ids": int(df["grid_id"].nunique()),
        "date_range": [str(df["issue_date"].min()), str(df["issue_date"].max())],
        "forbidden_cols_verified_absent": sorted(FORBIDDEN_COLS),
        "test_target_diff_vs_prod": target_diff,
        "gt_real_fire_counts": {str(k): int(v) for k, v in vc_gt.items()},
        "positive_rates": {
            "gt_active_wildfire": round(float(df["gt_active_wildfire"].mean()), 5),
            "gt_forecast_risk_24h": round(float(df["gt_forecast_risk_24h"].mean()), 5),
            "gt_forecast_risk_48h": round(float(df["gt_forecast_risk_48h"].mean()), 5),
            "gt_forecast_risk_72h": round(float(df["gt_forecast_risk_72h"].mean()), 5),
        },
        "total_nulls": total_nulls,
        "columns": keep_cols,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Fusion v2 FE] Saved {len(df):,} x {len(keep_cols)} pure real rows -> {OUT_PARQUET}")


if __name__ == "__main__":
    main()
