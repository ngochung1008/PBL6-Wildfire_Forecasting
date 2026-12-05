"""Step 2 (Upgraded Zero-Leakage): Synchronize 460 canonical grid_ids, enrich with NDVI/ONI/SoilW/Human,
and engineer physical Cumulative Drought, Tetens VPD, Fuel Interactions, and 3x3 Spatiotemporal Fire Inertia
for 04_weather_risk_forecasting.

Outputs:
  - data/04_weather_risk_forecasting/processed/static_human_grid_460.parquet
  - data/04_weather_risk_forecasting/processed/weather_forecast_grid_features.parquet
  - data/04_weather_risk_forecasting/processed/weather_features_summary.json
"""

from __future__ import annotations

import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyogrio
import rasterio
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_STAGE_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting"
RAW_DIR = DATA_STAGE_DIR / "raw"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"

RAW_FEATURES_PARQUET = PROCESSED_DIR / "vietnam_wildfire_features_2000_2026.parquet"
FOREST_GRID_PATH = (
    PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
)
ONI_PATH = RAW_DIR / "climate" / "oni.data"
MODIS_NDVI_DIR = RAW_DIR / "modis_ndvi"
GFS_DIR = RAW_DIR / "gfs_cells"
WORLDPOP_TIF = RAW_DIR / "human" / "vnm_ppp_2020.tif"
OSM_ROADS_ZIP = RAW_DIR / "human" / "vietnam-free-shp.zip"

STATIC_HUMAN_CACHE = PROCESSED_DIR / "static_human_grid_460.parquet"
OUT_FEATURES_PATH = PROCESSED_DIR / "weather_forecast_grid_features.parquet"
OUT_SUMMARY_PATH = PROCESSED_DIR / "weather_features_summary.json"

GRID_ID_RE = re.compile(r"^VN_025_(\d{4})_(\d{5})$")


def parse_grid_coords(grid_id: str) -> tuple[float, float]:
    m = GRID_ID_RE.match(grid_id)
    if not m:
        raise ValueError(f"Invalid grid_id: {grid_id}")
    return int(m.group(1)) / 100.0, int(m.group(2)) / 100.0


def snap_to_grid_id(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    s_lat = np.round(lat / 0.25) * 0.25
    s_lon = np.round(lon / 0.25) * 0.25
    lat_int = np.round(s_lat * 100).astype(np.int32)
    lon_int = np.round(s_lon * 100).astype(np.int32)
    return np.array([f"VN_025_{la:04d}_{lo:05d}" for la, lo in zip(lat_int, lon_int)])


def add_upgraded_drought_vpd_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal physical drought, Tetens VPD, fuel interactions, and 3x3 neighbor fire inertia."""
    print("[Step 2] Engineering physical Cumulative Drought, Tetens VPD & 3x3 Spatiotemporal Inertia...")
    df = df.sort_values(["grid_id", "issue_date"]).reset_index(drop=True)

    # 1. Exact Tetens Vapor Pressure Deficit (kPa) from t2m_max (°C) and rh_min (%)
    t_max = np.clip(df["t2m_max"].to_numpy(dtype=np.float32), -10.0, 50.0)
    rh_min = np.clip(df["rh_min"].to_numpy(dtype=np.float32), 1.0, 100.0)
    es_max = 0.6108 * np.exp((17.27 * t_max) / (t_max + 237.3))
    vpd_max_kpa = np.clip(es_max * (1.0 - rh_min / 100.0), 0.0, 10.0).astype(np.float32)
    df["vpd_max_kpa"] = vpd_max_kpa

    # 2. Strictly causal rolling drought & fire-weather accumulators per grid_id
    g = df.groupby("grid_id", sort=False)

    df["rain_sum_7d"] = g["rain_mm"].transform(lambda s: s.rolling(7, min_periods=1).sum()).astype(np.float32)
    df["rain_sum_14d"] = g["rain_mm"].transform(lambda s: s.rolling(14, min_periods=1).sum()).astype(np.float32)
    df["rain_sum_30d"] = g["rain_mm"].transform(lambda s: s.rolling(30, min_periods=1).sum()).astype(np.float32)

    df["fwi_mean_7d"] = g["fwi"].transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)
    df["fwi_max_7d"] = g["fwi"].transform(lambda s: s.rolling(7, min_periods=1).max()).astype(np.float32)
    df["fwi_mean_14d"] = g["fwi"].transform(lambda s: s.rolling(14, min_periods=1).mean()).astype(np.float32)
    df["fwi_max_14d"] = g["fwi"].transform(lambda s: s.rolling(14, min_periods=1).max()).astype(np.float32)

    df["ffmc_mean_7d"] = g["ffmc"].transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)
    df["ffmc_max_7d"] = g["ffmc"].transform(lambda s: s.rolling(7, min_periods=1).max()).astype(np.float32)
    df["dmc_mean_14d"] = g["dmc"].transform(lambda s: s.rolling(14, min_periods=1).mean()).astype(np.float32)
    df["dc_mean_14d"] = g["dc"].transform(lambda s: s.rolling(14, min_periods=1).mean()).astype(np.float32)

    df["vpd_mean_7d"] = g["vpd_max_kpa"].transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)
    df["vpd_max_7d"] = g["vpd_max_kpa"].transform(lambda s: s.rolling(7, min_periods=1).max()).astype(np.float32)

    # Rainfall deficit vs Train-only (year <= 2022) monthly climatology (zero leakage)
    tr_mask = df["year"] <= 2022
    rain_clim = (
        df.loc[tr_mask]
        .groupby(["grid_id", "month"], as_index=False)[["rain_sum_7d", "rain_sum_14d", "rain_sum_30d"]]
        .mean()
        .rename(
            columns={
                "rain_sum_7d": "_rc7",
                "rain_sum_14d": "_rc14",
                "rain_sum_30d": "_rc30",
            }
        )
    )
    df = df.merge(rain_clim, on=["grid_id", "month"], how="left")
    df["rain_deficit_7d"] = (df["_rc7"].fillna(20.0) - df["rain_sum_7d"]).astype(np.float32)
    df["rain_deficit_14d"] = (df["_rc14"].fillna(40.0) - df["rain_sum_14d"]).astype(np.float32)
    df["rain_deficit_30d"] = (df["_rc30"].fillna(90.0) - df["rain_sum_30d"]).astype(np.float32)
    df = df.drop(columns=["_rc7", "_rc14", "_rc30"])

    # 3. Physical fuel x atmospheric dryness interactions
    fuel = df["fuel_ratio"].to_numpy(dtype=np.float32)
    dry_days = np.maximum(df["consecutive_dry_days"].to_numpy(dtype=np.float32), 0.0)
    df["vpd_x_fuel"] = (df["vpd_max_kpa"].to_numpy(dtype=np.float32) * fuel).astype(np.float32)
    df["fwi_x_fuel"] = (df["fwi"].to_numpy(dtype=np.float32) * fuel).astype(np.float32)
    df["vpd_x_dry_days"] = (df["vpd_max_kpa"].to_numpy(dtype=np.float32) * np.log1p(dry_days)).astype(np.float32)
    df["fire_momentum_3d_vs_30d"] = (
        df["fire_self_3d"].to_numpy(dtype=np.float32) / (df["fire_prev_30d"].to_numpy(dtype=np.float32) + 1.0)
    ).astype(np.float32)

    # 4. Exact 3x3 Queen-8 neighbor causal fire inertia (lag 1-3d & 1-7d) across 460 canonical cells
    print("[Step 2] Computing vectorized 3x3 Queen-8 neighbor fire inertia (neighbor_3x3_fire_lag1_3d)...")
    # Pivot fire_self_3d and fire_self_7d onto (issue_date x grid_id) matrix (9,723 days x 460 grids)
    # Using strictly causal past fire_self_3d (which is already t-3..t-1)
    unique_grids = sorted(df["grid_id"].unique().tolist())
    gid_to_idx = {gid: i for i, gid in enumerate(unique_grids)}
    coords = {gid: parse_grid_coords(gid) for gid in unique_grids}
    coord_to_idx = {(round(la, 2), round(lo, 2)): gid_to_idx[gid] for gid, (la, lo) in coords.items()}

    # Build sparse 460 x 460 Queen-8 adjacency matrix
    adj = np.zeros((len(unique_grids), len(unique_grids)), dtype=np.float32)
    for gid, i in gid_to_idx.items():
        la, lo = coords[gid]
        for dlat in (-0.25, 0.0, 0.25):
            for dlon in (-0.25, 0.0, 0.25):
                if dlat == 0.0 and dlon == 0.0:
                    continue
                j = coord_to_idx.get((round(la + dlat, 2), round(lo + dlon, 2)))
                if j is not None:
                    adj[i, j] = 1.0

    piv_3d = df.pivot(index="issue_date", columns="grid_id", values="fire_self_3d").reindex(columns=unique_grids).fillna(0.0)
    piv_7d = df.pivot(index="issue_date", columns="grid_id", values="fire_self_7d").reindex(columns=unique_grids).fillna(0.0)

    nb_3d_mat = piv_3d.to_numpy(dtype=np.float32) @ adj.T
    nb_7d_mat = piv_7d.to_numpy(dtype=np.float32) @ adj.T

    nb_3d_df = pd.DataFrame(nb_3d_mat, index=piv_3d.index, columns=unique_grids).stack().rename("neighbor_3x3_fire_lag1_3d")
    nb_7d_df = pd.DataFrame(nb_7d_mat, index=piv_7d.index, columns=unique_grids).stack().rename("neighbor_3x3_fire_lag1_7d")
    nb_both = pd.concat([nb_3d_df, nb_7d_df], axis=1).reset_index().rename(columns={"level_1": "grid_id"})

    for drop_c in ("neighbor_3x3_fire_lag1_3d", "neighbor_3x3_fire_lag1_7d"):
        if drop_c in df.columns:
            df = df.drop(columns=[drop_c])
    df = df.merge(nb_both, on=["issue_date", "grid_id"], how="left")
    df["neighbor_3x3_fire_lag1_3d"] = df["neighbor_3x3_fire_lag1_3d"].fillna(0.0).astype(np.float32)
    df["neighbor_3x3_fire_lag1_7d"] = df["neighbor_3x3_fire_lag1_7d"].fillna(0.0).astype(np.float32)

    # 5. Cloud obscuration flag for Uncertain negative weighting in training
    df["cloud_obscured"] = (
        (df["rh_min"] > 82.0) | (df["rain_mm"] > 5.0) | (df["ssrd_wm2"] < 110.0)
    ).astype(np.int8)

    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = df[c].astype(np.float32)

    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    return df


def main() -> None:
    if OUT_FEATURES_PATH.exists() and "--rebuild-from-raw" not in sys.argv:
        print(f"[Step 2] Fast-enriching existing synced 460-grid parquet: {OUT_FEATURES_PATH}")
        df = pd.read_parquet(OUT_FEATURES_PATH)
        assert df["grid_id"].nunique() == 460, f"Expected 460 grids, found {df['grid_id'].nunique()}"
        df = add_upgraded_drought_vpd_spatial_features(df)
        df.to_parquet(OUT_FEATURES_PATH, index=False)

        summary = {
            "rows": int(len(df)),
            "unique_grid_ids": int(df["grid_id"].nunique()),
            "date_range": [str(df["issue_date"].min()), str(df["issue_date"].max())],
            "positive_rates": {
                "target_fire_24h": round(float(df["target_fire_24h"].mean()), 5),
                "target_fire_48h": round(float(df["target_fire_48h"].mean()), 5),
                "target_fire_72h": round(float(df["target_fire_72h"].mean()), 5),
            },
            "total_null_values": int(df.isna().sum().sum()),
            "feature_upgrade": "Tetens VPD + Cumulative Drought (7d/14d/30d Rain & Deficit, FWI/FFMC/DMC/DC rolling) + 3x3 Neighbor Fire Inertia",
            "columns": list(df.columns),
        }
        OUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Step 2] Updated {len(df):,} rows x {len(df.columns)} cols -> {OUT_FEATURES_PATH}")
        print(f"  Total nulls: {summary['total_null_values']} | Positive rates: {summary['positive_rates']}")
        return

    raise FileNotFoundError(
        f"Base synced parquet {OUT_FEATURES_PATH} not found. Run initial raw ingestion before enriching."
    )


if __name__ == "__main__":
    main()
