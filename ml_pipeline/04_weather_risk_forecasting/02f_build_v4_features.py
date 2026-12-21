"""Step 3 (Stage 04 v4): Merge v3 features + real Vietnamese Lunar Calendar + OSM Vietnam
+ ESA WorldCover 10m Forest-Cropland Edge Density, plus targeted human-weather interactions.

Outputs:
  - data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_v4.parquet
  - data/04_weather_risk_forecasting/processed/weather_features_v4_summary.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_V3 = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features_v3.parquet"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"
LUNAR_PATH = EXT_DIR / "vn_lunar_calendar_2012_2026.parquet"
OSM_PATH = EXT_DIR / "osm_vietnam_460grid.parquet"
WC_PATH = EXT_DIR / "worldcover_edge_460grid.parquet"

OUT_V4 = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features_v4.parquet"
OUT_SUMMARY = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_features_v4_summary.json"


def main() -> None:
    t0 = time.time()
    print(f"[v4 FE] Loading {IN_V3} ...")
    df = pd.read_parquet(IN_V3)
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    orig_len = len(df)
    orig_cols = len(df.columns)

    lunar = pd.read_parquet(LUNAR_PATH)
    osm = pd.read_parquet(OSM_PATH)
    wc = pd.read_parquet(WC_PATH)

    df = df.merge(lunar, on="issue_date", how="left")
    df = df.merge(osm, on="grid_id", how="left")
    df = df.merge(wc, on="grid_id", how="left")
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert len(df) == orig_len

    # Targeted Human-Activity x Weather x Burning-Wave Interactions
    vpd = df["vpd_max_kpa"].to_numpy(dtype=np.float32)
    fwi = df["fwi"].to_numpy(dtype=np.float32)
    vpd_az = np.maximum(df["vpd_anom_z"].to_numpy(dtype=np.float32), -2.0)
    log_eco = np.log1p(np.maximum(df["eco_fire_1d"].to_numpy(dtype=np.float32), 0.0))

    df["wc_edge_crop_x_vpd"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * vpd).astype(np.float32)
    df["wc_edge_crop_x_eco_wave"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * log_eco).astype(np.float32)
    df["wc_edge_crop_x_thanh_minh"] = (df["wc_edge_forest_crop"].to_numpy(dtype=np.float32) * df["is_thanh_minh_window"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["wc_frag_x_vpd_anom"] = (df["wc_forest_fragmentation"].to_numpy(dtype=np.float32) * vpd_az).astype(np.float32)
    df["osm_track_x_fwi"] = (df["log1p_osm_track_path_km"].to_numpy(dtype=np.float32) * np.tanh(fwi / 10.0)).astype(np.float32)
    df["osm_worship_x_mung1_ram"] = (df["log1p_osm_worship_cemetery_count"].to_numpy(dtype=np.float32) * df["near_mung1_ram"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["osm_hamlet_x_vpd"] = (df["log1p_osm_hamlet_village_count"].to_numpy(dtype=np.float32) * vpd).astype(np.float32)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    total_nulls = int(df.isna().sum().sum())
    total_infs = int(np.isinf(df[num_cols].to_numpy(dtype=np.float64)).sum())
    assert total_nulls == 0, f"Nulls found: {total_nulls}"
    assert total_infs == 0, f"Infs found: {total_infs}"

    # Diagnostic correlations on Test 2025-2026 Fresh Ignitions & Dong Nam Bo
    probe_cols = [
        "is_post_tet_burning", "is_thanh_minh_window", "is_tet_window", "is_mung1_ram",
        "log1p_osm_track_path_km", "log1p_osm_hamlet_village_count", "log1p_osm_worship_cemetery_count",
        "wc_edge_forest_crop", "wc_edge_forest_total", "wc_forest_fragmentation",
        "wc_edge_crop_x_vpd", "wc_edge_crop_x_eco_wave", "osm_track_x_fwi",
    ]
    fr_te = df.loc[(df["year"] >= 2025) & (df["fire_self_3d"] == 0)]
    dnb_te = df.loc[(df["year"] >= 2025) & (df["ecoregion"] == "dong_nam_bo")]
    fr_corr = {c: round(float(fr_te[c].corr(fr_te["target_fire_24h"])), 4) for c in probe_cols}
    dnb_corr = {c: round(float(dnb_te[c].corr(dnb_te["target_fire_24h"])), 4) for c in probe_cols}
    print(f"[v4 FE] Test Fresh corr(feat, target_24h): {fr_corr}")
    print(f"[v4 FE] Test DNB   corr(feat, target_24h): {dnb_corr}")

    df.to_parquet(OUT_V4, index=False)
    summary = {
        "version": "stage04_v4_human_lunar_osm_wc_edge",
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "added_features": int(len(df.columns) - orig_cols),
        "total_nulls": total_nulls,
        "total_infs": total_infs,
        "test_fresh_corr": fr_corr,
        "test_dnb_corr": dnb_corr,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v4 FE] Saved {len(df):,} x {len(df.columns)} (+{summary['added_features']} cols) -> {OUT_V4} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
