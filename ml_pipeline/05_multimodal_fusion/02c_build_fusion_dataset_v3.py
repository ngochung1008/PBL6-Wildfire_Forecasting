"""Step 5a (Stage 05 v3 Pure Real Multimodal Fusion): Build non-leaking OOT dataset v3
(`2022-07-01 -> 2026-11-13`, 734,620 rows) combining:
  - Stage 04 v3 macro-spatial waves + fresh-ignition EB climatologies
  - Strictly causal Stage 04 v3 OOF (`stage04_v3_oof_2022h2_2026.parquet`)
  - Strictly causal Stage 03 v2 OOF (`stage03_v2_oof_2022h2_2026.parquet`)
  - ZERO synthetic aerosol / simulated smoke / drifted columns (hard assertion)

Outputs:
  - data/05_multimodal_fusion/processed/fusion_oot_dataset_v3_2022h2_2026.parquet
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_PROC = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "processed"
FUSION_V2_PATH = FUSION_PROC / "fusion_oot_dataset_v2_2022h2_2026.parquet"
WEATHER_V3_PATH = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features_v3.parquet"
STAGE04_V3_OOF_PATH = PROJECT_ROOT / "models" / "weather_risk_v3" / "stage04_v3_oof_2022h2_2026.parquet"
PROD_OOT_PATH = FUSION_PROC / "fusion_oot_dataset_2023_2026.parquet"

OUT_V3_PATH = FUSION_PROC / "fusion_oot_dataset_v3_2022h2_2026.parquet"
OUT_SUMMARY = FUSION_PROC / "fusion_oot_v3_summary.json"

FORBIDDEN_COLS = {
    "aod_550nm", "co_column_density", "uv_aerosol_index", "aerosol_x_thermal",
    "smoke_visual_prob", "smoke_sensor_prob", "oni", "soil_moisture", "ndvi_forest", "evi_forest",
}
MACRO_V3_COLS = [
    "nb5x5_fire_1d", "nb5x5_fire_3d", "nb5x5_fire_7d", "nb5x5_frp_sum_3d",
    "nb5x5_vpd_mean", "nb5x5_fwi_mean", "nb5x5_rain_sum_7d_mean", "fwi_minus_nb5x5", "nb5x5_fire_share_of_7d",
    "nb7x7_fire_1d", "nb7x7_fire_3d", "nb7x7_active_cells_1d",
    "eco_fire_1d", "eco_fire_3d", "eco_fire_7d", "eco_active_cells_1d", "eco_frp_sum_1d", "eco_fire_wave_ratio",
    "eco_fwi_mean", "eco_vpd_mean", "eco_rain_7d_mean",
    "vn_fire_1d", "vn_active_cells_1d",
    "clim_eco_fresh24_tr", "clim_fresh24_tr", "clim_fresh48_tr", "clim_fresh72_tr", "clim_grid_fresh_share_tr",
    "sin_dow", "cos_dow", "is_weekend",
    "fresh_clim_x_vpd_anom", "fresh_clim_x_eco_wave", "eco_wave_x_fwi", "eco_wave_x_fuel", "nb5x5_x_vpd",
    "grid_tr_wc_tree_ratio", "grid_tr_wc_grass_ratio", "grid_tr_wc_nonforest_ratio",
]


def main() -> None:
    print("[Fusion v3 FE] Loading Fusion v2 base (already has Stage 03 v2 OOF + independent labels)...")
    f2 = pd.read_parquet(FUSION_V2_PATH)
    f2 = f2.drop(columns=["weather_risk_24h", "weather_risk_48h", "weather_risk_72h"])

    print("[Fusion v3 FE] Merging Stage 04 v3 OOF predictions...")
    s4 = pd.read_parquet(STAGE04_V3_OOF_PATH, columns=["grid_id", "issue_date", "weather_risk_24h", "weather_risk_48h", "weather_risk_72h"])
    s4["grid_id"] = s4["grid_id"].astype(str)
    s4["issue_date"] = s4["issue_date"].astype(str)
    df = f2.merge(s4, on=["grid_id", "issue_date"], how="left")
    for c in ("weather_risk_24h", "weather_risk_48h", "weather_risk_72h"):
        assert int(df[c].isna().sum()) == 0, f"Nulls in {c}!"

    print("[Fusion v3 FE] Merging macro-spatial burning waves & fresh climatologies...")
    w3 = pd.read_parquet(WEATHER_V3_PATH, columns=["grid_id", "issue_date"] + MACRO_V3_COLS)
    w3["grid_id"] = w3["grid_id"].astype(str)
    w3["issue_date"] = pd.to_datetime(w3["issue_date"]).dt.strftime("%Y-%m-%d")
    df = df.merge(w3, on=["grid_id", "issue_date"], how="left")
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    leaked = sorted(FORBIDDEN_COLS & set(df.columns))
    assert not leaked, f"FORBIDDEN cols found: {leaked}"
    total_nulls = int(df.isna().sum().sum())
    assert total_nulls == 0, f"Nulls found: {total_nulls}"

    # Verify exact 0-row target diff vs Prod on Test (N = 230,460)
    tcols = ["gt_real_fire", "gt_active_wildfire", "gt_forecast_risk_24h", "gt_forecast_risk_48h", "gt_forecast_risk_72h"]
    prod = pd.read_parquet(PROD_OOT_PATH, columns=["grid_id", "issue_date"] + tcols)
    prod_te = prod.loc[prod["issue_date"] >= "2025-07-01"].sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    v3_te = df.loc[df["issue_date"] >= "2025-07-01", ["grid_id", "issue_date"] + tcols].sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    diffs = {tc: int((prod_te[tc].to_numpy() != v3_te[tc].to_numpy()).sum()) for tc in tcols}
    print(f"[Fusion v3 FE] Test target exact-match vs Prod (N={len(v3_te):,}): {diffs}")
    assert all(v == 0 for v in diffs.values()), f"Target mismatch: {diffs}"

    df.to_parquet(OUT_V3_PATH, index=False)
    summary = {"version": "fusion_v3_pure_real_macro_waves", "rows": int(len(df)), "cols": int(len(df.columns)), "nulls": total_nulls, "test_target_diff": diffs}
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Fusion v3 FE] Saved {len(df):,} x {len(df.columns)} -> {OUT_V3_PATH}")


if __name__ == "__main__":
    main()
