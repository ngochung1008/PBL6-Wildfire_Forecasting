"""Step 2b (Stage 03 Thermal Fire v2): Clean, strictly causal feature engineering with ZERO leakage.

Keeps the exact same 460 canonical grid snap and independent physical ground-truth labels
(`gt_real_fire` in {-1, 0, 1}, `verified_wildfire_ignition`) as `02_prepare_thermal_features.py`
so Stage 03 v2 vs Stage 03 prod is 100% apples-to-apples.

Key upgrades vs v1 (`02_prepare_thermal_features.py`):
  1. Fixes global `t4`/`t5` median imputation leakage: computes per-`sensor_source` medians strictly
     on `year <= 2022` and adds explicit `t4_missing_ratio`, `t5_missing_ratio`.
  2. Extracts pixel-level WorldCover ratios (`wc_tree_ratio`, `wc_grass_ratio`, `wc_nonforest_ratio`)
     and strictly causal Hansen forest loss (`loss_yr_full < year` and within 5 years).
  3. Adds cluster geometry & intensity physics (`lat_std`, `lon_std`, `spatial_spread_km`,
     `frp_p90`, `frp_std`, `log1p_frp_sum`, `log1p_frp_max`, `delta_t_std`, `t4_std`,
     `high_conf_ratio`, `low_conf_ratio`, `intraday_span_h`).
  4. Adds causal multi-day FRP persistence, 30-day activity, hotspot surge ratio, and 3x3 Queen-8
     neighbor FRP / night ratio / lagged neighbor counts.
  5. Joins same-day (`issue_date == date`) physical ERA5/FWI weather context (2000-2026) with
     Train-only (`year <= 2022`) median imputation.

Outputs:
  - data/03_thermal_fire_detection/processed/thermal_grid_features_v2.parquet
  - data/03_thermal_fire_detection/processed/thermal_features_v2_summary.json
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_STAGE_DIR = PROJECT_ROOT / "data" / "03_thermal_fire_detection"
RAW_DIR = DATA_STAGE_DIR / "raw"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"

CLEAN_FIRES_PATH = PROCESSED_DIR / "clean_forest_fires_vn_2000_2026.parquet"
MODIS_RAW_PATH = RAW_DIR / "modis_2000_2026" / "modis_vnm_2000_2026.parquet"
VIIRS_RAW_PATH = RAW_DIR / "viirs_2012_2026" / "viirs_vnm_2012_2026.parquet"
GFA_ZIP_PATH = RAW_DIR / "gfa" / "SHP_ignitions.zip"
REGIONS_YAML_PATH = PROJECT_ROOT / "configs" / "regions_vn.yaml"
CATALOG_JSON_PATH = (
    PROJECT_ROOT / "data" / "05_multimodal_fusion" / "events" / "vietnam_real_wildfire_catalog_2000_2026.json"
)
FOREST_GRID_PATH = (
    PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
)
WEATHER_PATH = (
    PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features.parquet"
)

OUT_FEATURES_PATH = PROCESSED_DIR / "thermal_grid_features_v2.parquet"
OUT_SUMMARY_PATH = PROCESSED_DIR / "thermal_features_v2_summary.json"

GRID_ID_RE = re.compile(r"^VN_025_(\d{4})_(\d{5})$")

WEATHER_COLS = [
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
]


def snap_to_grid_id(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    snapped_lat = np.round(lat / 0.25) * 0.25
    snapped_lon = np.round(lon / 0.25) * 0.25
    lat_int = np.round(snapped_lat * 100).astype(np.int32)
    lon_int = np.round(snapped_lon * 100).astype(np.int32)
    grid_ids = pd.Series(
        [f"VN_025_{la:04d}_{lo:05d}" for la, lo in zip(lat_int, lon_int)],
        dtype="string",
    )
    return snapped_lat, snapped_lon, grid_ids


def parse_grid_coords(grid_id: str) -> tuple[float, float]:
    m = GRID_ID_RE.match(grid_id)
    if not m:
        raise ValueError(f"Invalid grid_id format: {grid_id}")
    return int(m.group(1)) / 100.0, int(m.group(2)) / 100.0


def confidence_to_numeric(series: pd.Series) -> np.ndarray:
    s = series.astype(str).str.strip().str.lower()
    mapped = s.replace({"l": "30", "low": "30", "n": "65", "nominal": "65", "h": "90", "high": "90"})
    return pd.to_numeric(mapped, errors="coerce").fillna(65.0).to_numpy(dtype=np.float32)


def acq_time_to_minutes(series: pd.Series) -> np.ndarray:
    s = series.astype(str).str.strip().str.zfill(4)
    hh = pd.to_numeric(s.str[:2], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    mm = pd.to_numeric(s.str[2:4], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    return hh * 60 + mm


def load_raw_thermal_lookup(
    path: Path,
    t4_col: str,
    t5_col: str,
    valid_grid_ids: set[str],
) -> pd.DataFrame:
    df = pd.read_parquet(
        path,
        columns=["latitude", "longitude", "acq_date", "acq_time", t4_col, t5_col],
    )
    _, _, gids = snap_to_grid_id(
        df["latitude"].to_numpy(dtype=np.float64),
        df["longitude"].to_numpy(dtype=np.float64),
    )
    df = df.loc[gids.isin(valid_grid_ids).to_numpy()].copy()
    df["lat_k"] = np.round(df["latitude"].to_numpy(dtype=np.float64), 5)
    df["lon_k"] = np.round(df["longitude"].to_numpy(dtype=np.float64), 5)
    df["acq_date_k"] = df["acq_date"].astype(str)
    df["acq_time_k"] = df["acq_time"].astype(str).str.strip().str.zfill(4)
    df = df.rename(columns={t4_col: "t4", t5_col: "t5"})
    df = df[["lat_k", "lon_k", "acq_date_k", "acq_time_k", "t4", "t5"]]
    df = df.drop_duplicates(subset=["lat_k", "lon_k", "acq_date_k", "acq_time_k"], keep="first")
    return df


def load_independent_gfa_grid_days(valid_grid_ids: set[str]) -> pd.DataFrame:
    print("[Step 2b] Loading independent Global Fire Atlas (GFA 2002-2026) polygons...")
    records: list[tuple[str, pd.Timestamp]] = []
    if not GFA_ZIP_PATH.exists():
        return pd.DataFrame(columns=["grid_id", "date", "gfa_verified"])

    for yr in range(2002, 2027):
        vsi = f"/vsizip/{GFA_ZIP_PATH.as_posix()}/GFA_v20260408_ignitions_{yr}.shp"
        try:
            df = pyogrio.read_dataframe(
                vsi,
                read_geometry=False,
                columns=["lat", "lon", "size", "start_date", "end_date", "landcover"],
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
        _, _, gids = snap_to_grid_id(
            df["lat"].to_numpy(dtype=np.float64),
            df["lon"].to_numpy(dtype=np.float64),
        )
        df["grid_id"] = gids.astype(str)
        df = df.loc[df["grid_id"].isin(valid_grid_ids)].copy()
        is_forest_lc = ~df["landcover"].astype(str).isin(["Urban and built-up", "Croplands"])
        df = df.loc[is_forest_lc | (df["size"] >= 0.8)].copy()

        starts = pd.to_datetime(df["start_date"], errors="coerce")
        ends = pd.to_datetime(df["end_date"], errors="coerce").fillna(starts)
        for gid, s_dt, e_dt in zip(df["grid_id"], starts, ends):
            if pd.isna(s_dt):
                continue
            max_e = min(e_dt, s_dt + pd.Timedelta(days=14))
            for d in pd.date_range(s_dt, max_e, freq="D"):
                records.append((gid, d))

    if not records:
        return pd.DataFrame(columns=["grid_id", "date", "gfa_verified"])

    out = pd.DataFrame(records, columns=["grid_id", "date"]).drop_duplicates()
    out["gfa_verified"] = np.int8(1)
    print(f"  Loaded {len(out):,} independent GFA verified (grid_id, date) pairs.")
    return out


def load_catalog_event_grid_days(valid_grid_ids: set[str]) -> pd.DataFrame:
    records: list[tuple[str, pd.Timestamp]] = []
    if not CATALOG_JSON_PATH.exists():
        return pd.DataFrame(columns=["grid_id", "date", "catalog_verified"])

    raw = json.loads(CATALOG_JSON_PATH.read_text(encoding="utf-8"))
    for ev in raw.get("events", []):
        gid = str(ev.get("grid_id", ""))
        if gid not in valid_grid_ids:
            continue
        s_dt = pd.to_datetime(ev.get("start_date"), errors="coerce")
        e_dt = pd.to_datetime(ev.get("end_date") or ev.get("start_date"), errors="coerce")
        if pd.isna(s_dt):
            continue
        max_e = min(e_dt, s_dt + pd.Timedelta(days=14))
        for d in pd.date_range(s_dt - pd.Timedelta(days=1), max_e + pd.Timedelta(days=1), freq="D"):
            records.append((gid, d))

    if not records:
        return pd.DataFrame(columns=["grid_id", "date", "catalog_verified"])

    out = pd.DataFrame(records, columns=["grid_id", "date"]).drop_duplicates()
    out["catalog_verified"] = np.int8(1)
    print(f"  Loaded {len(out):,} catalog verified Vietnam wildfire (grid_id, date) pairs.")
    return out


def identify_industrial_negative_grids(forest_grid: pd.DataFrame) -> set[str]:
    if not REGIONS_YAML_PATH.exists():
        return set()
    cfg = yaml.safe_load(REGIONS_YAML_PATH.read_text(encoding="utf-8")) or {}
    neg_sources = cfg.get("confirmed_negative_sources", [])
    neg_grids: set[str] = set()
    for _, row in forest_grid.iterrows():
        la, lo = float(row["grid_lat"]), float(row["grid_lon"])
        for src in neg_sources:
            dist_km = math.hypot((la - float(src["lat"])) * 111.0, (lo - float(src["lon"])) * 105.0)
            if dist_km <= max(float(src.get("radius_km", 10.0)), 14.0):
                neg_grids.add(str(row["grid_id"]))
                break
    return neg_grids


def main() -> None:
    print("[Step 2b] Loading canonical 460-cell forest grid...")
    forest_grid = pd.read_parquet(
        FOREST_GRID_PATH,
        columns=[
            "grid_id",
            "ecoregion",
            "forest_ratio",
            "surface_fuel_ratio",
            "fuel_ratio",
            "fuel_prob_mean",
        ],
    )
    valid_grid_ids = set(forest_grid["grid_id"].astype(str).unique())
    assert len(valid_grid_ids) == 460, f"Expected 460 grid cells, got {len(valid_grid_ids)}"

    coords = [parse_grid_coords(gid) for gid in forest_grid["grid_id"].astype(str)]
    forest_grid["grid_lat"] = [c[0] for c in coords]
    forest_grid["grid_lon"] = [c[1] for c in coords]

    print("[Step 2b] Loading clean_forest_fires_vn_2000_2026.parquet and snapping grid_ids...")
    fires = pd.read_parquet(CLEAN_FIRES_PATH)
    total_clean_rows = len(fires)
    _, _, snapped_gids = snap_to_grid_id(
        fires["latitude"].to_numpy(dtype=np.float64),
        fires["longitude"].to_numpy(dtype=np.float64),
    )
    fires["grid_id"] = snapped_gids
    fires = fires.loc[fires["grid_id"].isin(valid_grid_ids)].copy()
    matched_rows = len(fires)
    matched_unique_grids = fires["grid_id"].nunique()
    print(
        f"  Filtered to canonical 460 grids: {matched_rows:,}/{total_clean_rows:,} rows "
        f"({matched_rows / total_clean_rows * 100:.2f}%), unique grids={matched_unique_grids}/460"
    )

    fires["lat_k"] = np.round(fires["latitude"].to_numpy(dtype=np.float64), 5)
    fires["lon_k"] = np.round(fires["longitude"].to_numpy(dtype=np.float64), 5)
    fires["acq_date_k"] = fires["acq_date"].astype(str)
    fires["acq_time_k"] = fires["acq_time"].astype(str).str.strip().str.zfill(4)

    print("[Step 2b] Recovering physical t4 & t5 from raw MODIS and VIIRS archives...")
    modis_lookup = load_raw_thermal_lookup(MODIS_RAW_PATH, "brightness", "bright_t31", valid_grid_ids)
    viirs_lookup = load_raw_thermal_lookup(VIIRS_RAW_PATH, "bright_ti4", "bright_ti5", valid_grid_ids)

    is_viirs = fires["sensor_source"].astype(str).str.startswith("VIIRS")
    fires_viirs = fires.loc[is_viirs].merge(
        viirs_lookup, on=["lat_k", "lon_k", "acq_date_k", "acq_time_k"], how="left"
    )
    fires_modis = fires.loc[~is_viirs].merge(
        modis_lookup, on=["lat_k", "lon_k", "acq_date_k", "acq_time_k"], how="left"
    )
    fires = pd.concat([fires_viirs, fires_modis], ignore_index=True)

    # Record missingness BEFORE train-only imputation
    fires["t4_is_missing"] = fires["t4"].isna().astype(np.float32)
    fires["t5_is_missing"] = fires["t5"].isna().astype(np.float32)
    t4_recovery_rate = float((fires["t4_is_missing"] == 0).mean())
    t5_recovery_rate = float((fires["t5_is_missing"] == 0).mean())
    print(f"  Thermal recovery rate: t4={t4_recovery_rate * 100:.2f}%, t5={t5_recovery_rate * 100:.2f}%")

    # STRICT Train-only (year <= 2022) per-sensor median imputation (ZERO Val/Test leakage!)
    tr_fire_mask = fires["year"] <= 2022
    t4_med_map = fires.loc[tr_fire_mask].groupby("sensor_source")["t4"].median().to_dict()
    t5_med_map = fires.loc[tr_fire_mask].groupby("sensor_source")["t5"].median().to_dict()
    print(f"  Train-only t4 medians: { {k: round(float(v), 2) for k, v in t4_med_map.items()} }")
    print(f"  Train-only t5 medians: { {k: round(float(v), 2) for k, v in t5_med_map.items()} }")
    fires["t4"] = fires["t4"].fillna(fires["sensor_source"].map(t4_med_map)).fillna(320.0).astype(np.float32)
    fires["t5"] = fires["t5"].fillna(fires["sensor_source"].map(t5_med_map)).fillna(295.0).astype(np.float32)

    fires["delta_t"] = (fires["t4"] - fires["t5"]).astype(np.float32)
    fires["norm_thermal_ratio"] = (fires["delta_t"] / (fires["t4"] + fires["t5"] + 1e-6)).astype(np.float32)
    fires["conf_num"] = confidence_to_numeric(fires["confidence"])
    fires["high_conf_flag"] = (fires["conf_num"] >= 80.0).astype(np.float32)
    fires["low_conf_flag"] = (fires["conf_num"] <= 35.0).astype(np.float32)
    fires["is_night"] = (fires["daynight"].astype(str) == "N").astype(np.float32)
    fires["is_viirs"] = fires["sensor_source"].astype(str).str.startswith("VIIRS").astype(np.float32)
    fires["acq_min"] = acq_time_to_minutes(fires["acq_time"])

    # Pixel-level WorldCover & STRICTLY CAUSAL Hansen forest loss
    wc_num = pd.to_numeric(fires["wc_class"], errors="coerce").fillna(0).astype(np.int16)
    fires["wc_tree"] = (wc_num == 10).astype(np.float32)
    fires["wc_grass"] = (wc_num == 30).astype(np.float32)
    fires["wc_nonforest"] = (~wc_num.isin([10, 20, 30])).astype(np.float32)
    ly = pd.to_numeric(fires["lossyear"], errors="coerce").fillna(0).astype(np.int16)
    loss_yr_full = 2000 + ly
    yr_arr = fires["year"].to_numpy(dtype=np.int16)
    fires["causal_recent_loss"] = ((ly > 0) & (loss_yr_full < yr_arr) & ((yr_arr - loss_yr_full) <= 5)).astype(np.float32)

    fires["frp"] = pd.to_numeric(fires["frp"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(np.float32)
    fires["date"] = pd.to_datetime(fires["acq_date_k"])

    print("[Step 2b] Aggregating enriched spatiotemporal features by (grid_id, date)...")
    # Fast vectorized frp_p90 via sorted group calculation
    agg = (
        fires.groupby(["grid_id", "date"], as_index=False)
        .agg(
            year=("year", "first"),
            hotspot_count=("frp", "size"),
            frp_max=("frp", "max"),
            frp_sum=("frp", "sum"),
            frp_mean=("frp", "mean"),
            frp_std=("frp", "std"),
            t4_max=("t4", "max"),
            t4_mean=("t4", "mean"),
            t4_std=("t4", "std"),
            t5_mean=("t5", "mean"),
            t4_missing_ratio=("t4_is_missing", "mean"),
            t5_missing_ratio=("t5_is_missing", "mean"),
            delta_t_max=("delta_t", "max"),
            delta_t_mean=("delta_t", "mean"),
            delta_t_std=("delta_t", "std"),
            norm_thermal_ratio_max=("norm_thermal_ratio", "max"),
            night_fire_ratio=("is_night", "mean"),
            viirs_ratio=("is_viirs", "mean"),
            conf_mean=("conf_num", "mean"),
            conf_max=("conf_num", "max"),
            high_conf_ratio=("high_conf_flag", "mean"),
            low_conf_ratio=("low_conf_flag", "mean"),
            unique_sensors=("sensor_source", "nunique"),
            unique_acq_slots=("acq_time_k", "nunique"),
            treecover2000_mean=("treecover2000", "mean"),
            wc_tree_ratio=("wc_tree", "mean"),
            wc_grass_ratio=("wc_grass", "mean"),
            wc_nonforest_ratio=("wc_nonforest", "mean"),
            causal_recent_loss_ratio=("causal_recent_loss", "mean"),
            lat_std=("latitude", "std"),
            lon_std=("longitude", "std"),
            acq_min_min=("acq_min", "min"),
            acq_min_max=("acq_min", "max"),
        )
    )
    frp_p90 = fires.groupby(["grid_id", "date"])["frp"].quantile(0.9).reset_index().rename(columns={"frp": "frp_p90"})
    agg = agg.merge(frp_p90, on=["grid_id", "date"], how="left")

    for sc in ("frp_std", "t4_std", "delta_t_std", "lat_std", "lon_std"):
        agg[sc] = agg[sc].fillna(0.0).astype(np.float32)
    agg["frp_p90"] = agg["frp_p90"].fillna(agg["frp_max"]).astype(np.float32)
    agg["spatial_spread_km"] = (np.sqrt(agg["lat_std"] ** 2 + agg["lon_std"] ** 2) * 111.0).astype(np.float32)
    agg["log1p_frp_sum"] = np.log1p(agg["frp_sum"].clip(lower=0.0)).astype(np.float32)
    agg["log1p_frp_max"] = np.log1p(agg["frp_max"].clip(lower=0.0)).astype(np.float32)

    print("[Step 2b] Computing strictly causal 24h/72h/7d/14d/30d persistence & FRP lags...")
    lookup_active = agg[["grid_id", "date", "hotspot_count", "frp_sum"]].copy()

    for lag_days, cnt_col, frp_col in [
        (1, "prev_1d_hotspots", "prev_1d_frp_sum"),
        (2, "prev_2d_hotspots", "prev_2d_frp_sum"),
        (3, "prev_3d_hotspots", "prev_3d_frp_sum"),
    ]:
        shifted = lookup_active.copy()
        shifted["date"] = shifted["date"] + pd.Timedelta(days=lag_days)
        shifted = shifted.rename(columns={"hotspot_count": cnt_col, "frp_sum": frp_col})
        agg = agg.merge(shifted, on=["grid_id", "date"], how="left")
        agg[cnt_col] = agg[cnt_col].fillna(0).astype(np.int32)
        agg[frp_col] = agg[frp_col].fillna(0.0).astype(np.float32)

    agg["prev_3d_frp_total"] = (agg["prev_1d_frp_sum"] + agg["prev_2d_frp_sum"] + agg["prev_3d_frp_sum"]).astype(np.float32)
    agg["hotspot_ratio_vs_prev3d"] = (
        agg["hotspot_count"].astype(np.float32)
        / (agg["prev_1d_hotspots"] + agg["prev_2d_hotspots"] + agg["prev_3d_hotspots"] + 1.0).astype(np.float32)
    ).astype(np.float32)
    agg["is_consecutive_2d"] = ((agg["prev_1d_hotspots"] > 0) & (agg["prev_2d_hotspots"] > 0)).astype(np.int8)

    agg = agg.sort_values(["grid_id", "date"]).reset_index(drop=True)
    prev_7d_list = np.zeros(len(agg), dtype=np.int16)
    prev_14d_list = np.zeros(len(agg), dtype=np.int16)
    prev_30d_list = np.zeros(len(agg), dtype=np.int16)
    dates_d = agg["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    gids_arr = agg["grid_id"].to_numpy()
    s7 = s14 = s30 = 0
    for i in range(len(agg)):
        gi = gids_arr[i]
        di = dates_d[i]
        while s7 < i and (gids_arr[s7] != gi or di - dates_d[s7] > 7):
            s7 += 1
        while s14 < i and (gids_arr[s14] != gi or di - dates_d[s14] > 14):
            s14 += 1
        while s30 < i and (gids_arr[s30] != gi or di - dates_d[s30] > 30):
            s30 += 1
        prev_7d_list[i] = i - s7
        prev_14d_list[i] = i - s14
        prev_30d_list[i] = i - s30
    agg["prev_7d_active_days"] = prev_7d_list
    agg["prev_14d_active_days"] = prev_14d_list
    agg["prev_30d_active_days"] = prev_30d_list

    # Strictly FUTURE persistence (t+1, t+2) used ONLY for independent ground-truth labels, NEVER in X!
    for f_days, f_col in [(1, "_future_1d_hotspots"), (2, "_future_2d_hotspots")]:
        nxt = agg[["grid_id", "date", "hotspot_count"]].copy()
        nxt["date"] = nxt["date"] - pd.Timedelta(days=f_days)
        nxt = nxt.rename(columns={"hotspot_count": f_col})
        agg = agg.merge(nxt, on=["grid_id", "date"], how="left")
        agg[f_col] = agg[f_col].fillna(0).astype(np.int32)

    agg["persistence_24h"] = ((agg["prev_1d_hotspots"] > 0) | (agg["unique_acq_slots"] >= 2)).astype(np.int8)
    agg["persistence_72h"] = (
        (agg["prev_1d_hotspots"] > 0).astype(np.int8)
        + (agg["prev_2d_hotspots"] > 0).astype(np.int8)
        + (agg["prev_3d_hotspots"] > 0).astype(np.int8)
    )
    intraday_span_h = ((agg["acq_min_max"] - agg["acq_min_min"]) / 60.0).astype(np.float32)
    agg["intraday_span_h"] = np.round(intraday_span_h, 2).astype(np.float32)
    agg["persistence_hours"] = np.round(
        intraday_span_h + (agg["prev_1d_hotspots"] > 0).astype(np.float32) * 24.0, 2
    ).astype(np.float32)

    agg = agg.merge(forest_grid, on="grid_id", how="left")

    print("[Step 2b] Computing 3x3 Queen-8 neighbor counts, FRP, night ratio & lagged neighbor counts...")
    coord_lookup = agg[
        ["grid_lat", "grid_lon", "date", "hotspot_count", "frp_sum", "frp_max", "night_fire_ratio", "prev_1d_hotspots"]
    ].copy()
    neighbor_total = np.zeros(len(agg), dtype=np.int32)
    neighbor_cells = np.zeros(len(agg), dtype=np.int16)
    neighbor_frp_sum = np.zeros(len(agg), dtype=np.float32)
    neighbor_frp_max = np.zeros(len(agg), dtype=np.float32)
    neighbor_night_sum = np.zeros(len(agg), dtype=np.float32)
    neighbor_prev1d = np.zeros(len(agg), dtype=np.int32)

    base_keys = agg[["grid_lat", "grid_lon", "date"]]
    for dlat in (-0.25, 0.0, 0.25):
        for dlon in (-0.25, 0.0, 0.25):
            if dlat == 0.0 and dlon == 0.0:
                continue
            nb = coord_lookup.copy()
            nb["grid_lat"] = np.round(nb["grid_lat"] + dlat, 2)
            nb["grid_lon"] = np.round(nb["grid_lon"] + dlon, 2)
            nb = nb.rename(
                columns={
                    "hotspot_count": "_c",
                    "frp_sum": "_fs",
                    "frp_max": "_fm",
                    "night_fire_ratio": "_nr",
                    "prev_1d_hotspots": "_p1",
                }
            )
            m = base_keys.merge(nb, on=["grid_lat", "grid_lon", "date"], how="left")
            cnt_arr = m["_c"].fillna(0).to_numpy(dtype=np.int32)
            active_nb = (cnt_arr > 0).astype(np.int16)
            neighbor_total += cnt_arr
            neighbor_cells += active_nb
            neighbor_frp_sum += m["_fs"].fillna(0.0).to_numpy(dtype=np.float32)
            neighbor_frp_max = np.maximum(neighbor_frp_max, m["_fm"].fillna(0.0).to_numpy(dtype=np.float32))
            neighbor_night_sum += np.where(active_nb > 0, m["_nr"].fillna(0.0).to_numpy(dtype=np.float32), 0.0)
            neighbor_prev1d += m["_p1"].fillna(0).to_numpy(dtype=np.int32)

    agg["neighbor_fire_count_3x3"] = neighbor_total
    agg["neighbor_active_cells_3x3"] = neighbor_cells
    agg["neighbor_frp_sum_3x3"] = neighbor_frp_sum
    agg["neighbor_frp_max_3x3"] = neighbor_frp_max
    agg["neighbor_night_ratio_3x3"] = np.where(
        neighbor_cells > 0, neighbor_night_sum / np.maximum(neighbor_cells, 1), 0.0
    ).astype(np.float32)
    agg["neighbor_prev_1d_count_3x3"] = neighbor_prev1d

    agg["month"] = agg["date"].dt.month.astype(np.int8)
    agg["dayofyear"] = agg["date"].dt.dayofyear.astype(np.int16)
    agg["sin_doy"] = np.sin(2.0 * np.pi * agg["dayofyear"] / 365.25).astype(np.float32)
    agg["cos_doy"] = np.cos(2.0 * np.pi * agg["dayofyear"] / 365.25).astype(np.float32)

    print("[Step 2b] Joining same-day physical weather context (2000-2026)...")
    w_df = pd.read_parquet(WEATHER_PATH, columns=["grid_id", "issue_date"] + WEATHER_COLS)
    w_df["date"] = pd.to_datetime(w_df["issue_date"])
    w_df = w_df.drop(columns=["issue_date"]).drop_duplicates(subset=["grid_id", "date"], keep="last")
    agg = agg.merge(w_df, on=["grid_id", "date"], how="left")
    del w_df

    tr_w_mask = agg["year"] <= 2022
    weather_missing_before = {c: int(agg[c].isna().sum()) for c in WEATHER_COLS if agg[c].isna().sum() > 0}
    if weather_missing_before:
        print(f"  Weather missing before Train-only median fill: {weather_missing_before}")
    for c in WEATHER_COLS:
        med = float(agg.loc[tr_w_mask, c].median()) if agg.loc[tr_w_mask, c].notna().any() else 0.0
        agg[c] = agg[c].fillna(med).astype(np.float32)

    # =========================================================================
    # INDEPENDENT PHYSICAL GROUND TRUTH (EXACT MATCH TO v1, ZERO-CIRCULARITY)
    # =========================================================================
    gfa_df = load_independent_gfa_grid_days(valid_grid_ids)
    cat_df = load_catalog_event_grid_days(valid_grid_ids)
    neg_industrial_grids = identify_industrial_negative_grids(forest_grid)

    agg = agg.merge(gfa_df, on=["grid_id", "date"], how="left")
    agg = agg.merge(cat_df, on=["grid_id", "date"], how="left")
    agg["gfa_verified"] = agg["gfa_verified"].fillna(0).astype(np.int8)
    agg["catalog_verified"] = agg["catalog_verified"].fillna(0).astype(np.int8)

    in_forest_core = agg["fuel_prob_mean"] >= 0.25
    in_industrial_neg = agg["grid_id"].isin(neg_industrial_grids)

    is_real_fire = (
        (agg["gfa_verified"] == 1)
        | (agg["catalog_verified"] == 1)
        | ((agg["_future_1d_hotspots"] > 0) & in_forest_core & (~in_industrial_neg))
    )
    is_uncertain = (
        (~is_real_fire)
        & in_forest_core
        & (~in_industrial_neg)
        & (agg["_future_2d_hotspots"] == 0)
        & (agg["hotspot_count"] >= 2)
    )
    gt_real_fire = np.where(is_real_fire, 1, np.where(is_uncertain, -1, 0)).astype(np.int8)
    agg["gt_real_fire"] = gt_real_fire
    agg["verified_wildfire_ignition"] = (gt_real_fire == 1).astype(np.int8)

    # Drop all internal future/label-helper columns so ZERO leakage exists in output parquet
    agg = agg.drop(
        columns=[
            "_future_1d_hotspots",
            "_future_2d_hotspots",
            "gfa_verified",
            "catalog_verified",
            "acq_min_min",
            "acq_min_max",
        ]
    )
    agg = agg.sort_values(["date", "grid_id"]).reset_index(drop=True)

    num_cols = agg.select_dtypes(include=[np.number]).columns.tolist()
    total_nulls = int(agg.isna().sum().sum())
    total_infs = int(np.isinf(agg[num_cols].to_numpy(dtype=np.float64)).sum())
    assert total_nulls == 0, f"Found {total_nulls} nulls in output!"
    assert total_infs == 0, f"Found {total_infs} infs in output!"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(OUT_FEATURES_PATH, index=False)

    splits = {
        "train_2000_2022_clean": int(((agg["year"] <= 2022) & (agg["gt_real_fire"] != -1)).sum()),
        "val_2023_2024_clean": int(((agg["year"] >= 2023) & (agg["year"] <= 2024) & (agg["gt_real_fire"] != -1)).sum()),
        "test_2025_2026_clean": int(((agg["year"] >= 2025) & (agg["gt_real_fire"] != -1)).sum()),
        "test_2025_2026_all": int((agg["year"] >= 2025).sum()),
    }
    vc = agg["gt_real_fire"].value_counts().to_dict()
    summary = {
        "version": "v2_causal_no_leak",
        "total_clean_rows_input": int(total_clean_rows),
        "matched_460_grid_rows": int(matched_rows),
        "matched_unique_grid_ids": int(matched_unique_grids),
        "canonical_grid_coverage_pct": round(matched_unique_grids / 460.0 * 100.0, 2),
        "t4_recovery_rate_pct": round(t4_recovery_rate * 100.0, 2),
        "t5_recovery_rate_pct": round(t5_recovery_rate * 100.0, 2),
        "output_grid_day_rows": int(len(agg)),
        "feature_table_columns": int(len(agg.columns)),
        "total_nulls": total_nulls,
        "total_infs": total_infs,
        "date_range": [str(agg["date"].min().date()), str(agg["date"].max().date())],
        "splits": splits,
        "gt_real_fire_counts": {str(k): int(v) for k, v in vc.items()},
        "verified_wildfire_positive_rate": round(float(agg["verified_wildfire_ignition"].mean()), 4),
        "label_design": "Independent GFA + VN Catalog + Future t+1 Forest Persistence (exact match to v1)",
        "columns": list(agg.columns),
    }
    OUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Step 2b] Saved {len(agg):,} x {len(agg.columns)} clean v2 rows -> {OUT_FEATURES_PATH}")
    print(f"  Splits: {splits}")
    print(f"  gt_real_fire counts: {summary['gt_real_fire_counts']} | nulls={total_nulls} | infs={total_infs}")


if __name__ == "__main__":
    main()
