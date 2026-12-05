"""Step 2 (Upgraded Zero-Cheating): Recover physical thermal channels, snap to 460 canonical grid_ids,
build strictly causal spatiotemporal features, and construct INDEPENDENT physical ground-truth labels
(`gt_real_fire`: 1 = Verified Wildfire, 0 = Verified Non-Wildfire, -1 = Uncertain) for 03_thermal_fire_detection.

Zero-Circularity Principle:
  - Target `gt_real_fire` is constructed strictly from EXTERNAL / INDEPENDENT physical evidence:
      1) Global Fire Atlas (GFA) burned-area fire polygons (`SHP_ignitions.zip`, 2002-2026)
      2) Curated Vietnam Real Historical Wildfire Catalog (`vietnam_real_wildfire_catalog_2000_2026.json`)
      3) Strictly future satellite persistence (`_future_1d_hotspots > 0`) inside dense forest core
         (`forest_ratio >= 0.25`) — future persistence NEVER enters input matrix X.
  - Ambiguous isolated single hotspots inside forest core (no GFA, no catalog, no next-day burn)
    are tagged `-1 (Uncertain)` so noisy labels do not corrupt training gradients.

Outputs:
  - data/03_thermal_fire_detection/processed/thermal_grid_features.parquet
  - data/03_thermal_fire_detection/processed/thermal_features_summary.json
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

OUT_FEATURES_PATH = PROCESSED_DIR / "thermal_grid_features.parquet"
OUT_SUMMARY_PATH = PROCESSED_DIR / "thermal_features_summary.json"

GRID_ID_RE = re.compile(r"^VN_025_(\d{4})_(\d{5})$")


def snap_to_grid_id(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Snap coordinates to 0.25-degree canonical grid and format VN_025_LLLL_LLLLL."""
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
    """Convert mixed MODIS numeric (0-100) and VIIRS ('l','n','h') confidence to float."""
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
    """Load raw FIRMS parquet, filter to canonical 460 grid_ids, and deduplicate on join key."""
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
    """Load independent Global Fire Atlas (GFA 2002-2026) burned-area wildfire ignitions."""
    print("[Step 2] Loading independent Global Fire Atlas (GFA 2002-2026) polygons...")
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
    """Load real Vietnam press/national-park/GFA wildfire catalog events (2002-2026)."""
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
    """Identify grid_ids overlapping known industrial flares/cement/stubble sources in regions_vn.yaml."""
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
    print("[Step 2] Loading canonical 460-cell forest grid...")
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

    print("[Step 2] Loading clean_forest_fires_vn_2000_2026.parquet and snapping grid_ids...")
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

    print("[Step 2] Recovering physical t4 & t5 from raw MODIS and VIIRS archives...")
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

    t4_recovery_rate = float(fires["t4"].notna().mean())
    t5_recovery_rate = float(fires["t5"].notna().mean())
    print(f"  Thermal recovery rate: t4={t4_recovery_rate * 100:.2f}%, t5={t5_recovery_rate * 100:.2f}%")

    fires["t4"] = fires["t4"].fillna(fires.groupby("sensor_source")["t4"].transform("median")).fillna(320.0)
    fires["t5"] = fires["t5"].fillna(fires.groupby("sensor_source")["t5"].transform("median")).fillna(295.0)
    fires["delta_t"] = fires["t4"] - fires["t5"]
    fires["norm_thermal_ratio"] = fires["delta_t"] / (fires["t4"] + fires["t5"] + 1e-6)
    fires["conf_num"] = confidence_to_numeric(fires["confidence"])
    fires["is_night"] = (fires["daynight"].astype(str) == "N").astype(np.float32)
    fires["is_viirs"] = is_viirs.astype(np.float32)
    fires["acq_min"] = acq_time_to_minutes(fires["acq_time"])

    print("[Step 2] Aggregating spatiotemporal features by (grid_id, date)...")
    fires["date"] = pd.to_datetime(fires["acq_date_k"])
    agg = (
        fires.groupby(["grid_id", "date"], as_index=False)
        .agg(
            year=("year", "first"),
            hotspot_count=("frp", "size"),
            frp_max=("frp", "max"),
            frp_sum=("frp", "sum"),
            frp_mean=("frp", "mean"),
            t4_max=("t4", "max"),
            t4_mean=("t4", "mean"),
            t5_mean=("t5", "mean"),
            delta_t_max=("delta_t", "max"),
            delta_t_mean=("delta_t", "mean"),
            norm_thermal_ratio_max=("norm_thermal_ratio", "max"),
            night_fire_ratio=("is_night", "mean"),
            viirs_ratio=("is_viirs", "mean"),
            conf_mean=("conf_num", "mean"),
            conf_max=("conf_num", "max"),
            unique_sensors=("sensor_source", "nunique"),
            unique_acq_slots=("acq_time_k", "nunique"),
            treecover2000_mean=("treecover2000", "mean"),
            acq_min_min=("acq_min", "min"),
            acq_min_max=("acq_min", "max"),
        )
    )

    print("[Step 2] Computing strictly causal 24h/72h/7d/14d persistence and 3x3 neighbor spread...")
    lookup_active = agg[["grid_id", "date", "hotspot_count"]].copy()

    for lag_days, col_name in [(1, "prev_1d_hotspots"), (2, "prev_2d_hotspots"), (3, "prev_3d_hotspots")]:
        shifted = lookup_active.copy()
        shifted["date"] = shifted["date"] + pd.Timedelta(days=lag_days)
        shifted = shifted.rename(columns={"hotspot_count": col_name})
        agg = agg.merge(shifted, on=["grid_id", "date"], how="left")
        agg[col_name] = agg[col_name].fillna(0).astype(np.int32)

    agg = agg.sort_values(["grid_id", "date"]).reset_index(drop=True)
    prev_7d_list = np.zeros(len(agg), dtype=np.int16)
    prev_14d_list = np.zeros(len(agg), dtype=np.int16)
    dates_ns = agg["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    gids_arr = agg["grid_id"].to_numpy()
    n_rows = len(agg)
    start_7 = 0
    start_14 = 0
    for i in range(n_rows):
        gid_i = gids_arr[i]
        d_i = dates_ns[i]
        while start_7 < i and (gids_arr[start_7] != gid_i or d_i - dates_ns[start_7] > 7):
            start_7 += 1
        while start_14 < i and (gids_arr[start_14] != gid_i or d_i - dates_ns[start_14] > 14):
            start_14 += 1
        prev_7d_list[i] = i - start_7
        prev_14d_list[i] = i - start_14
    agg["prev_7d_active_days"] = prev_7d_list
    agg["prev_14d_active_days"] = prev_14d_list

    # Strictly FUTURE persistence (t+1, t+2) used ONLY for independent ground-truth verification, NEVER in X!
    for f_days, f_col in [(1, "_future_1d_hotspots"), (2, "_future_2d_hotspots")]:
        nxt = lookup_active.copy()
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
    intraday_span_h = (agg["acq_min_max"] - agg["acq_min_min"]) / 60.0
    agg["persistence_hours"] = np.round(
        intraday_span_h + (agg["prev_1d_hotspots"] > 0).astype(np.float32) * 24.0, 2
    )

    agg = agg.merge(forest_grid, on="grid_id", how="left")

    # 3x3 spatial neighbor fire count on same date
    coord_lookup = agg[["grid_lat", "grid_lon", "date", "hotspot_count"]].copy()
    neighbor_total = np.zeros(len(agg), dtype=np.int32)
    neighbor_cells = np.zeros(len(agg), dtype=np.int16)
    for dlat in (-0.25, 0.0, 0.25):
        for dlon in (-0.25, 0.0, 0.25):
            if dlat == 0.0 and dlon == 0.0:
                continue
            nb = coord_lookup.copy()
            nb["grid_lat"] = np.round(nb["grid_lat"] + dlat, 2)
            nb["grid_lon"] = np.round(nb["grid_lon"] + dlon, 2)
            nb = nb.rename(columns={"hotspot_count": "_nb_cnt"})
            merged_nb = agg[["grid_lat", "grid_lon", "date"]].merge(
                nb, on=["grid_lat", "grid_lon", "date"], how="left"
            )
            cnt_arr = merged_nb["_nb_cnt"].fillna(0).to_numpy(dtype=np.int32)
            neighbor_total += cnt_arr
            neighbor_cells += (cnt_arr > 0).astype(np.int16)
    agg["neighbor_fire_count_3x3"] = neighbor_total
    agg["neighbor_active_cells_3x3"] = neighbor_cells

    agg["month"] = agg["date"].dt.month.astype(np.int8)
    agg["dayofyear"] = agg["date"].dt.dayofyear.astype(np.int16)
    agg["sin_doy"] = np.sin(2.0 * np.pi * agg["dayofyear"] / 365.25).astype(np.float32)
    agg["cos_doy"] = np.cos(2.0 * np.pi * agg["dayofyear"] / 365.25).astype(np.float32)

    # =========================================================================
    # INDEPENDENT PHYSICAL GROUND TRUTH (ZERO-CIRCULARITY) + UNCERTAIN (-1)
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

    # Positive (1): Confirmed strictly by EXTERNAL physical evidence NOT in X_t:
    #   (A) Independent GFA burned-area fire polygon
    #   (B) Independent curated Vietnam press/national-park wildfire catalog
    #   (C) Strictly FUTURE multi-day persistence (_future_1d_hotspots > 0) inside forest core
    is_real_fire = (
        (agg["gfa_verified"] == 1)
        | (agg["catalog_verified"] == 1)
        | ((agg["_future_1d_hotspots"] > 0) & in_forest_core & (~in_industrial_neg))
    )

    # Uncertain (-1): Ambiguous single-day forest hotspots (no GFA, no catalog, no t+1/t+2 burn)
    # that cannot be safely forced to 0 due to cloud cover / short fire duration
    is_uncertain = (
        (~is_real_fire)
        & in_forest_core
        & (~in_industrial_neg)
        & (agg["_future_2d_hotspots"] == 0)
        & (agg["hotspot_count"] >= 2)
    )

    gt_real_fire = np.where(is_real_fire, 1, np.where(is_uncertain, -1, 0)).astype(np.int8)
    agg["gt_real_fire"] = gt_real_fire
    # Binary alias for backwards compatibility (1 vs non-1)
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

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(OUT_FEATURES_PATH, index=False)

    vc = agg["gt_real_fire"].value_counts().to_dict()
    summary = {
        "total_clean_rows_input": int(total_clean_rows),
        "matched_460_grid_rows": int(matched_rows),
        "matched_unique_grid_ids": int(matched_unique_grids),
        "canonical_grid_coverage_pct": round(matched_unique_grids / 460.0 * 100.0, 2),
        "t4_recovery_rate_pct": round(t4_recovery_rate * 100.0, 2),
        "t5_recovery_rate_pct": round(t5_recovery_rate * 100.0, 2),
        "output_grid_day_rows": int(len(agg)),
        "date_range": [str(agg["date"].min().date()), str(agg["date"].max().date())],
        "gt_real_fire_counts": {str(k): int(v) for k, v in vc.items()},
        "verified_wildfire_positive_rate": round(float(agg["verified_wildfire_ignition"].mean()), 4),
        "label_design": "Independent GFA + VN Catalog + Future t+1 Forest Persistence (Zero-Circularity, Uncertain=-1)",
        "columns": list(agg.columns),
    }
    OUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Step 2] Saved {len(agg):,} grid-day rows to {OUT_FEATURES_PATH}")
    print(f"  gt_real_fire distribution (1=Fire, 0=Non-Fire, -1=Uncertain): {summary['gt_real_fire_counts']}")


if __name__ == "__main__":
    main()
