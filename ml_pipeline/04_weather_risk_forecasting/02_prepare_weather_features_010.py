"""Step 2 (Grid 0.10° Upgrade — Zero-Leakage, Real CAMS, OSM Forest-Edge Road Density):
Build the unified 0.10° Vietnam mainland daily weather-risk dataset (`2023-01-01` to `2026-11-13`)
combining:
  1. Existing native 0.10° ERA5-Land + FWI features (`vietnam_wildfire_features_2000_2026.parquet`
     for 2,383 core cells) PLUS direct extraction from raw `era5_land_2000_2026/*.nc` for all
     remaining mainland Vietnam 0.10° cells (~410 delta/coastal cells -> full 2,793 cells).
  2. Stage 01 0.10° Forest Fuel Metrics (`forest_model_predictions_grid_010.parquet`).
  3. Static Human & Forest-Edge Road Density (`static_human_grid_010.parquet`) from
     WorldPop (`vnm_ppp_2020.tif`) + OSM Roads (`vietnam-free-shp.zip/gis_osm_roads_free_1.shp`).
  4. Real Daily CAMS Copernicus Aerosol (`cams_aerosol_features_010.parquet`) from Stage 02b.
  5. Re-aggregated 0.10° Stage 03 Thermal Fire Detection (`thermal_grid_features_010.parquet`)
     for strictly causal past fire lags (`fire_self_1d/3d/7d/30d`, `neighbor_3x3_fire_lag1_3d/7d`)
     and strictly forward targets (`target_fire_24h`, `target_fire_48h`, `target_fire_72h`).
  6. Strictly causal lagged ONI (NOAA ERSST v6) and Train-only (`year <= 2022`) monthly
     climatology baselines (`rain_deficit_7d/14d/30d`, `seasonal_fire_climatology`).

Outputs (all cached):
  - data/04_weather_risk_forecasting/processed/static_human_grid_010.parquet
  - data/04_weather_risk_forecasting/processed/_cache_era5_extra_010_2022_2026.parquet
  - data/04_weather_risk_forecasting/processed/_cache_climatology_010_pre2023.parquet
  - data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_010.parquet
  - data/04_weather_risk_forecasting/processed/weather_features_summary_010.json

Run:
    python ml_pipeline/04_weather_risk_forecasting/02_prepare_weather_features_010.py
"""

from __future__ import annotations

import gc
import json
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds_pa
import pyogrio
import rasterio
import shapely
import xarray as xr
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.core.physics import fwi as fwi_mod

DATA_04_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting"
RAW_DIR = DATA_04_DIR / "raw"
PROCESSED_DIR = DATA_04_DIR / "processed"

RAW_FEATURES_PARQUET = PROCESSED_DIR / "vietnam_wildfire_features_2000_2026.parquet"
ERA5_NC_DIR = RAW_DIR / "era5_land_2000_2026"
ONI_PATH = RAW_DIR / "climate" / "oni.data"
WORLDPOP_TIF = RAW_DIR / "human" / "vnm_ppp_2020.tif"
OSM_ROADS_ZIP = RAW_DIR / "human" / "vietnam-free-shp.zip"

FOREST_GRID_010_PATH = (
    PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid_010.parquet"
)
CAMS_FEATURES_010_PATH = (
    PROJECT_ROOT / "data" / "02b_smoke_sensor_aerosol" / "processed" / "cams_aerosol_features_010.parquet"
)
THERMAL_010_PATH = (
    PROJECT_ROOT / "data" / "03_thermal_fire_detection" / "processed" / "thermal_grid_features_010.parquet"
)

CACHE_STATIC_HUMAN_010 = PROCESSED_DIR / "static_human_grid_010.parquet"
CACHE_ERA5_EXTRA_010 = PROCESSED_DIR / "_cache_era5_extra_010_2022_2026.parquet"
CACHE_CLIM_PRE2023_010 = PROCESSED_DIR / "_cache_climatology_010_pre2023.parquet"
OUT_FEATURES_010 = PROCESSED_DIR / "weather_forecast_grid_features_010.parquet"
OUT_SUMMARY_010 = PROCESSED_DIR / "weather_features_summary_010.json"

SPINUP_START = "2022-11-15"
OUTPUT_START = "2023-01-01"
OUTPUT_END = "2026-11-13"

GRID_ID_010_RE = re.compile(r"^VN_010_(\d{4})_(\d{5})$")
FOREST_ACCESS_FCLASSES = {
    "track",
    "track_grade1",
    "track_grade2",
    "track_grade3",
    "track_grade4",
    "track_grade5",
    "unclassified",
    "path",
    "service",
    "tertiary",
    "secondary",
    "residential",
}


def parse_grid_coords_010(grid_id: str) -> tuple[float, float]:
    m = GRID_ID_010_RE.match(grid_id)
    if not m:
        raise ValueError(f"Invalid 0.10° grid_id: {grid_id}")
    return int(m.group(1)) / 100.0, int(m.group(2)) / 100.0


def build_static_human_and_forest_edge_roads_010(
    forest_grid: pd.DataFrame,
    out_path: Path = CACHE_STATIC_HUMAN_010,
    force: bool = False,
) -> pd.DataFrame:
    """Compute WorldPop population & OSM Forest-Edge Road Density for all 0.10° Vietnam land cells."""
    if out_path.is_file() and not force:
        df = pd.read_parquet(out_path)
        if len(df) == len(forest_grid) and "forest_edge_road_density" in df.columns and int(df.isna().sum().sum()) == 0:
            print(f"[Human/Roads 0.10°] Loaded cached {len(df):,} cells -> {out_path}")
            return df

    t0 = time.perf_counter()
    print("[Human/Roads 0.10°] Extracting WorldPop 2020 population per 0.10° cell...")
    pop_sums = np.zeros(len(forest_grid), dtype=np.float64)
    if WORLDPOP_TIF.is_file():
        with rasterio.open(WORLDPOP_TIF) as src:
            nodata = src.nodata
            for idx, row in enumerate(forest_grid.itertuples(index=False)):
                lat_c, lon_c = float(row.lat_center), float(row.lon_center)
                win = from_bounds(lon_c - 0.05, lat_c - 0.05, lon_c + 0.05, lat_c + 0.05, transform=src.transform)
                arr = src.read(1, window=win, boundless=True, fill_value=0.0).astype(np.float64)
                valid = np.isfinite(arr) & (arr > 0.0)
                if nodata is not None and np.isfinite(nodata):
                    valid &= arr != nodata
                pop_sums[idx] = float(arr[valid].sum()) if valid.any() else 0.0
    print(f"  WorldPop extraction done in {time.perf_counter() - t0:.1f}s (total pop={pop_sums.sum():,.0f})")

    print("[Human/Roads 0.10°] Streaming OSM Roads (gis_osm_roads_free_1.shp) for Forest-Edge Road Density...")
    t_road = time.perf_counter()
    vsi_roads = f"/vsizip/{OSM_ROADS_ZIP.as_posix()}/gis_osm_roads_free_1.shp"
    info = pyogrio.read_info(vsi_roads)
    total_feats = int(info["features"])
    chunk_size = 300_000

    valid_gids = set(forest_grid["grid_id"].astype(str).tolist())
    road_len_by_gid: dict[str, float] = {g: 0.0 for g in valid_gids}
    road_cnt_by_gid: dict[str, int] = {g: 0 for g in valid_gids}
    access_len_by_gid: dict[str, float] = {g: 0.0 for g in valid_gids}
    road_pts_set: set[tuple[int, int]] = set()

    for offset in range(0, total_feats, chunk_size):
        gdf = pyogrio.read_dataframe(
            vsi_roads,
            columns=["fclass"],
            skip_features=offset,
            max_features=chunk_size,
        )
        if len(gdf) == 0:
            break
        geoms = gdf.geometry.to_numpy()
        valid_g = ~shapely.is_empty(geoms) & (~shapely.is_missing(geoms))
        geoms = geoms[valid_g]
        fclasses = gdf["fclass"].astype(str).to_numpy()[valid_g]

        centroids = shapely.centroid(geoms)
        cx = shapely.get_x(centroids)
        cy = shapely.get_y(centroids)
        # Approximate geodesic length in km at Vietnam latitudes
        cos_lat = np.cos(np.radians(np.clip(cy, 8.0, 24.0)))
        km_per_deg = 111.195 * np.sqrt(0.5 * (1.0 + cos_lat * cos_lat))
        seg_len_km = shapely.length(geoms) * km_per_deg

        # Snap midpoints to 0.10° grid_id
        lat_i = (np.round(cy / 0.10) * 10).astype(np.int32)
        lon_i = (np.round(cx / 0.10) * 10).astype(np.int32)
        gids = [f"VN_010_{la:04d}_{lo:05d}" for la, lo in zip(lat_i.tolist(), lon_i.tolist())]
        is_access = np.isin(fclasses, list(FOREST_ACCESS_FCLASSES))

        tmp = pd.DataFrame(
            {
                "grid_id": gids,
                "len_km": seg_len_km.astype(np.float64),
                "acc_km": np.where(is_access, seg_len_km, 0.0).astype(np.float64),
            }
        )
        tmp = tmp.loc[tmp["grid_id"].isin(valid_gids)]
        if len(tmp) > 0:
            grp = tmp.groupby("grid_id").agg(len_sum=("len_km", "sum"), acc_sum=("acc_km", "sum"), cnt=("len_km", "size"))
            for gid, r in grp.iterrows():
                road_len_by_gid[gid] += float(r["len_sum"])
                access_len_by_gid[gid] += float(r["acc_sum"])
                road_cnt_by_gid[gid] += int(r["cnt"])

        # Collect thinned 0.01° road coordinate cloud for nearest-road distance tree
        in_vn = (cy >= 8.0) & (cy <= 24.0) & (cx >= 102.0) & (cx <= 110.0)
        if in_vn.any():
            r_lat_01 = np.round(cy[in_vn] * 100.0).astype(np.int32)
            r_lon_01 = np.round(cx[in_vn] * 100.0).astype(np.int32)
            road_pts_set.update(zip(r_lat_01.tolist(), r_lon_01.tolist()))

        del gdf, geoms, centroids, tmp
        if (offset // chunk_size) % 3 == 0 or offset + chunk_size >= total_feats:
            print(f"  Streamed {min(offset + chunk_size, total_feats):,}/{total_feats:,} OSM roads ({time.perf_counter() - t_road:.1f}s)")

    # Nearest-road distance (km) via cKDTree
    if road_pts_set:
        pts_arr = np.array(list(road_pts_set), dtype=np.float64) / 100.0
        cos_v = np.cos(np.radians(16.0))
        tree = cKDTree(np.column_stack([pts_arr[:, 0] * 111.195, pts_arr[:, 1] * 111.195 * cos_v]))
        cell_xy = np.column_stack(
            [
                forest_grid["lat_center"].to_numpy(dtype=np.float64) * 111.195,
                forest_grid["lon_center"].to_numpy(dtype=np.float64) * 111.195 * cos_v,
            ]
        )
        road_dist_km, _ = tree.query(cell_xy, k=1)
    else:
        road_dist_km = np.full(len(forest_grid), 5.0, dtype=np.float64)

    gids_ordered = forest_grid["grid_id"].astype(str).tolist()
    area_km2 = np.maximum(forest_grid["cell_area_km2"].to_numpy(dtype=np.float64), 10.0)
    f_ratio = np.clip(forest_grid["forest_ratio"].to_numpy(dtype=np.float64), 0.0, 1.0)
    fuel_ratio = np.clip(forest_grid["fuel_ratio"].to_numpy(dtype=np.float64), 0.0, 1.0)

    road_len = np.array([road_len_by_gid[g] for g in gids_ordered], dtype=np.float64)
    access_len = np.array([access_len_by_gid[g] for g in gids_ordered], dtype=np.float64)
    road_cnt = np.array([road_cnt_by_gid[g] for g in gids_ordered], dtype=np.int32)

    road_density = road_len / area_km2
    access_density = access_len / area_km2
    # Forest-Edge Interface index: 4 * f * (1 - f) peaks at 1.0 along 50/50 forest-human edges
    forest_edge_interface = 4.0 * f_ratio * (1.0 - f_ratio)
    forest_edge_road_density = road_density * forest_edge_interface
    forest_edge_access_road_density = access_density * np.where(
        fuel_ratio >= 0.05, np.maximum(forest_edge_interface, f_ratio), 0.0
    )
    forest_interior_road_density = road_density * f_ratio

    out = pd.DataFrame(
        {
            "grid_id": gids_ordered,
            "population": pop_sums.astype(np.float32),
            "population_density_km2": (pop_sums / area_km2).astype(np.float32),
            "population_log": np.log1p(pop_sums).astype(np.float32),
            "road_length_km": road_len.astype(np.float32),
            "road_segment_count": road_cnt,
            "road_density_km_per_km2": road_density.astype(np.float32),
            "forest_access_road_density": access_density.astype(np.float32),
            "forest_edge_interface": forest_edge_interface.astype(np.float32),
            "forest_edge_road_density": forest_edge_road_density.astype(np.float32),
            "forest_edge_access_road_density": forest_edge_access_road_density.astype(np.float32),
            "forest_interior_road_density": forest_interior_road_density.astype(np.float32),
            "road_dist_km": np.clip(road_dist_km, 0.0, 100.0).astype(np.float32),
        }
    )
    assert int(out.isna().sum().sum()) == 0, "Nulls in static_human_grid_010!"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(
        f"[Human/Roads 0.10°] Saved {len(out):,} cells -> {out_path} "
        f"(mean forest_edge_road_density={out['forest_edge_road_density'].mean():.4f} km/km², total {time.perf_counter() - t0:.1f}s)"
    )
    return out


def extract_era5_extra_cells_daily(
    missing_cells_df: pd.DataFrame,
    out_path: Path = CACHE_ERA5_EXTRA_010,
    force: bool = False,
) -> pd.DataFrame:
    """Extract daily 0.10° ERA5-Land weather + Canadian FWI for mainland cells missing from wildfire_features."""
    if len(missing_cells_df) == 0:
        return pd.DataFrame()
    if out_path.is_file() and not force:
        df = pd.read_parquet(out_path)
        if df["grid_id"].nunique() == len(missing_cells_df) and int(df.isna().sum().sum()) == 0:
            print(f"[ERA5 Extra 0.10°] Loaded cached {len(df):,} rows ({df['grid_id'].nunique()} cells) -> {out_path}")
            return df

    t0 = time.perf_counter()
    print(f"[ERA5 Extra 0.10°] Extracting 2022–2026 ERA5-Land for {len(missing_cells_df)} remaining mainland cells...")
    gids = missing_cells_df["grid_id"].astype(str).tolist()
    target_lats = missing_cells_df["lat_center"].to_numpy(dtype=np.float64)
    target_lons = missing_cells_df["lon_center"].to_numpy(dtype=np.float64)

    yearly_parts: list[pd.DataFrame] = []
    for yr in range(2022, 2027):
        nc_path = ERA5_NC_DIR / f"era5_land_vn_{yr}.nc"
        if not nc_path.is_file():
            continue
        with tempfile.TemporaryDirectory() as td:
            if zipfile.is_zipfile(nc_path):
                with zipfile.ZipFile(nc_path) as zf:
                    inner = zf.extract("data_0.nc", td)
                ds = xr.open_dataset(inner)
            else:
                ds = xr.open_dataset(nc_path)

            time_dim = "valid_time" if "valid_time" in ds.dims else "time"
            times = pd.to_datetime(ds[time_dim].values)
            lats = ds["latitude"].values.astype(np.float64)
            lons = ds["longitude"].values.astype(np.float64)

            # Build nearest valid-land index map on first timestep of t2m
            t2m_0 = ds["t2m"].isel({time_dim: 0}).values
            valid_mask = np.isfinite(t2m_0)
            v_r, v_c = np.where(valid_mask)
            valid_pts = np.column_stack([lats[v_r], lons[v_c]])
            tree = cKDTree(valid_pts)
            _, nn_idx = tree.query(np.column_stack([target_lats, target_lons]), k=1)
            sel_r = v_r[nn_idx]
            sel_c = v_c[nn_idx]

            # Filter dates >= SPINUP_START for 2022 to stay fast
            if yr == 2022:
                keep_t = np.where(times >= pd.Timestamp("2022-10-01"))[0]
            else:
                keep_t = np.arange(len(times))

            t_vals = times[keep_t]
            day_keys = pd.to_datetime(t_vals).floor("D")
            uniq_days, inv = np.unique(day_keys, return_inverse=True)

            # Load 6 variables at selected (sel_r, sel_c) -> shape (T, N_cells)
            t2m = ds["t2m"].values[keep_t][:, sel_r, sel_c].astype(np.float32) - 273.15
            d2m = ds["d2m"].values[keep_t][:, sel_r, sel_c].astype(np.float32) - 273.15
            u10 = ds["u10"].values[keep_t][:, sel_r, sel_c].astype(np.float32)
            v10 = ds["v10"].values[keep_t][:, sel_r, sel_c].astype(np.float32)
            tp = ds["tp"].values[keep_t][:, sel_r, sel_c].astype(np.float32) * 1000.0  # m -> mm
            ssrd = ds["ssrd"].values[keep_t][:, sel_r, sel_c].astype(np.float32)
            ds.close()

            # Compute RH (%) via Magnus-Tetens, wind (km/h), VPD (kPa)
            es = 0.6108 * np.exp((17.27 * t2m) / (t2m + 237.3))
            ea = 0.6108 * np.exp((17.27 * d2m) / (d2m + 237.3))
            rh = np.clip(100.0 * ea / np.maximum(es, 1e-4), 1.0, 100.0)
            vpd = np.clip(es - ea, 0.0, 10.0)
            wind_kmh = np.hypot(u10, v10) * 3.6
            # ERA5-Land ssrd is accumulated J/m^2 over step -> convert daily max to W/m^2
            n_days = len(uniq_days)
            n_cells = len(gids)

            d_t2m_max = np.zeros((n_days, n_cells), dtype=np.float32)
            d_t2m_mean = np.zeros((n_days, n_cells), dtype=np.float32)
            d_rh_min = np.zeros((n_days, n_cells), dtype=np.float32)
            d_wind = np.zeros((n_days, n_cells), dtype=np.float32)
            d_rain = np.zeros((n_days, n_cells), dtype=np.float32)
            d_vpd = np.zeros((n_days, n_cells), dtype=np.float32)
            d_ssrd = np.zeros((n_days, n_cells), dtype=np.float32)

            for di in range(n_days):
                m = inv == di
                d_t2m_max[di] = np.nanmax(t2m[m], axis=0)
                d_t2m_mean[di] = np.nanmean(t2m[m], axis=0)
                d_rh_min[di] = np.nanmin(rh[m], axis=0)
                d_wind[di] = np.nanmax(wind_kmh[m], axis=0)
                d_vpd[di] = np.nanmean(vpd[m], axis=0)
                # tp and ssrd in ERA5-Land are daily accumulations; max across day gives daily total
                d_rain[di] = np.clip(np.nanmax(tp[m], axis=0), 0.0, 500.0)
                d_ssrd[di] = np.clip(np.nanmax(ssrd[m], axis=0) / 86400.0, 0.0, 450.0)

            part = pd.DataFrame(
                {
                    "issue_date": np.repeat(uniq_days, n_cells),
                    "grid_id": np.tile(gids, n_days),
                    "t2m_max": d_t2m_max.reshape(-1),
                    "t2m_mean": d_t2m_mean.reshape(-1),
                    "rh_min": d_rh_min.reshape(-1),
                    "wind_kmh": d_wind.reshape(-1),
                    "rain_mm": d_rain.reshape(-1),
                    "vpd_mean": d_vpd.reshape(-1),
                    "ssrd_wm2": d_ssrd.reshape(-1),
                }
            )
            yearly_parts.append(part)
            print(f"  Extracted ERA5 {yr}: {n_days} days x {n_cells} cells ({time.perf_counter() - t0:.1f}s)")

    df = pd.concat(yearly_parts, ignore_index=True)
    df = df.sort_values(["issue_date", "grid_id"]).drop_duplicates(["issue_date", "grid_id"]).reset_index(drop=True)

    # Reindex strictly over full calendar spinup..OUTPUT_END and ffill any tail day cleanly
    all_days = pd.date_range("2022-10-01", OUTPUT_END, freq="D")
    idx_full = pd.MultiIndex.from_product([all_days, gids], names=["issue_date", "grid_id"])
    df = df.set_index(["issue_date", "grid_id"]).reindex(idx_full).reset_index()
    df = df.sort_values(["grid_id", "issue_date"]).reset_index(drop=True)
    w_cols = ["t2m_max", "t2m_mean", "rh_min", "wind_kmh", "rain_mm", "vpd_mean", "ssrd_wm2"]
    df[w_cols] = df.groupby("grid_id", sort=False)[w_cols].ffill().bfill()

    # Compute sequential Canadian FWI across all 410 cells simultaneously
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    n_days = len(all_days)
    n_cells = len(gids)
    t_mat = df["t2m_max"].to_numpy(dtype=np.float64).reshape(n_days, n_cells)
    rh_mat = df["rh_min"].to_numpy(dtype=np.float64).reshape(n_days, n_cells)
    w_mat = df["wind_kmh"].to_numpy(dtype=np.float64).reshape(n_days, n_cells)
    r_mat = df["rain_mm"].to_numpy(dtype=np.float64).reshape(n_days, n_cells)

    ffmc_a = np.zeros((n_days, n_cells), dtype=np.float32)
    dmc_a = np.zeros((n_days, n_cells), dtype=np.float32)
    dc_a = np.zeros((n_days, n_cells), dtype=np.float32)
    isi_a = np.zeros((n_days, n_cells), dtype=np.float32)
    bui_a = np.zeros((n_days, n_cells), dtype=np.float32)
    fwi_a = np.zeros((n_days, n_cells), dtype=np.float32)

    state = fwi_mod.FWIState.initial(n_cells)
    for di, dt in enumerate(all_days):
        state, res = fwi_mod.step(state, t_mat[di], rh_mat[di], w_mat[di], r_mat[di], int(dt.month))
        ffmc_a[di] = res["ffmc"]
        dmc_a[di] = res["dmc"]
        dc_a[di] = res["dc"]
        isi_a[di] = res["isi"]
        bui_a[di] = res["bui"]
        fwi_a[di] = res["fwi"]

    df["ffmc"] = ffmc_a.reshape(-1)
    df["dmc"] = dmc_a.reshape(-1)
    df["dc"] = dc_a.reshape(-1)
    df["isi"] = isi_a.reshape(-1)
    df["bui"] = bui_a.reshape(-1)
    df["fwi"] = fwi_a.reshape(-1)
    df = df.loc[df["issue_date"] >= pd.Timestamp(SPINUP_START)].reset_index(drop=True)

    # Approximate elevation_mean / slope_mean for delta/coastal extra cells as low-relief default (0 -> filled via nearest neighbor later)
    df["elevation_mean"] = np.float32(np.nan)
    df["slope_mean"] = np.float32(np.nan)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"[ERA5 Extra 0.10°] Saved {len(df):,} rows -> {out_path} ({time.perf_counter() - t0:.1f}s)")
    return df


def load_oni_lagged_monthly() -> pd.DataFrame:
    """Parse NOAA ONI monthly index and shift forward by +1 month so month t uses strictly past (t-1) ONI."""
    rows: list[tuple[int, int, float]] = []
    if ONI_PATH.is_file():
        for line in ONI_PATH.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 13 and parts[0].isdigit():
                yr = int(parts[0])
                for m_idx, val_s in enumerate(parts[1:], start=1):
                    v = float(val_s)
                    rows.append((yr, m_idx, np.nan if v <= -90.0 else v))
    oni = pd.DataFrame(rows, columns=["year", "month", "oni_raw"]).sort_values(["year", "month"]).reset_index(drop=True)
    oni["oni_raw"] = oni["oni_raw"].ffill().fillna(0.0)
    # Shift by 1 month: ONI assigned to (year, month) is strictly previous month's published value
    oni["oni_lag1m"] = oni["oni_raw"].shift(1).fillna(oni["oni_raw"]).astype(np.float32)
    return oni[["year", "month", "oni_lag1m"]]


def compute_pre2023_climatology_cache(force: bool = False) -> pd.DataFrame:
    """Compute strictly leak-free pre-2023 (year <= 2022) monthly rain & seasonal fire climatology on 0.10°."""
    if CACHE_CLIM_PRE2023_010.is_file() and not force:
        df = pd.read_parquet(CACHE_CLIM_PRE2023_010)
        if len(df) > 10_000 and int(df.isna().sum().sum()) == 0:
            print(f"[Climatology <=2022] Loaded cached {len(df):,} rows -> {CACHE_CLIM_PRE2023_010}")
            return df

    print("[Climatology <=2022] Aggregating pre-2023 rainfall & seasonal fire baseline from wildfire_features...")
    dataset = ds_pa.dataset(RAW_FEATURES_PARQUET, format="parquet")
    tbl = dataset.to_table(
        columns=["grid_id", "issue_date", "year", "rain_7d", "rain_14d", "rain_30d", "seasonal_fire_climatology", "elevation_mean", "slope_mean"],
        filter=ds_pa.field("year") <= 2022,
    )
    pre = tbl.to_pandas()
    pre["month"] = pd.to_datetime(pre["issue_date"]).dt.month.astype(np.int8)
    clim = (
        pre.groupby(["grid_id", "month"], as_index=False)
        .agg(
            clim_rain_7d=("rain_7d", "mean"),
            clim_rain_14d=("rain_14d", "mean"),
            clim_rain_30d=("rain_30d", "mean"),
            seasonal_fire_climatology=("seasonal_fire_climatology", "mean"),
            elevation_mean_ref=("elevation_mean", "first"),
            slope_mean_ref=("slope_mean", "first"),
        )
    )
    for c in ("clim_rain_7d", "clim_rain_14d", "clim_rain_30d", "seasonal_fire_climatology", "elevation_mean_ref", "slope_mean_ref"):
        clim[c] = clim[c].fillna(0.0).astype(np.float32)

    clim.to_parquet(CACHE_CLIM_PRE2023_010, index=False)
    del pre, tbl
    gc.collect()
    print(f"[Climatology <=2022] Saved {len(clim):,} (grid_id, month) rows -> {CACHE_CLIM_PRE2023_010}")
    return clim


def main(force: bool = False) -> None:
    t0 = time.perf_counter()
    forest_grid = pd.read_parquet(
        FOREST_GRID_010_PATH,
        columns=[
            "grid_id",
            "lat_center",
            "lon_center",
            "cell_area_km2",
            "ecoregion",
            "forest_ratio",
            "dense_forest_ratio",
            "surface_fuel_ratio",
            "fuel_ratio",
            "fuel_prob_mean",
            "hansen_loss_post2021_ratio",
            "is_forest_eligible",
        ],
    ).sort_values("grid_id").reset_index(drop=True)
    all_grid_ids = forest_grid["grid_id"].astype(str).tolist()
    valid_grid_set = set(all_grid_ids)
    print(f"[Weather 0.10°] Target grid: {len(all_grid_ids):,} Vietnam mainland cells ({OUTPUT_START}..{OUTPUT_END})")

    # 1. Static Human & OSM Forest-Edge Road Density
    static_human = build_static_human_and_forest_edge_roads_010(forest_grid, force=force)

    # 2. Pre-2023 leak-free climatology & terrain reference
    clim_df = compute_pre2023_climatology_cache(force=force)

    # 3. Load core 0.10° ERA5 weather (>= 2022-11-15 spinup) from vietnam_wildfire_features_2000_2026.parquet
    print("[Weather 0.10°] Reading 0.10° ERA5 core cells (2022-11-15..2026-11-13) from wildfire_features...")
    core_cols = [
        "grid_id",
        "issue_date",
        "elevation_mean",
        "slope_mean",
        "t2m_max",
        "t2m_mean",
        "rh_min",
        "wind_kmh",
        "ssrd_wm2",
        "rain_mm",
        "vpd_mean",
        "ffmc",
        "dmc",
        "dc",
        "isi",
        "bui",
        "fwi",
    ]
    dataset = ds_pa.dataset(RAW_FEATURES_PARQUET, format="parquet")
    core_tbl = dataset.to_table(
        columns=core_cols,
        filter=(ds_pa.field("issue_date") >= SPINUP_START) & (ds_pa.field("issue_date") <= OUTPUT_END),
    )
    core_df = core_tbl.to_pandas()
    del core_tbl
    core_df["issue_date"] = pd.to_datetime(core_df["issue_date"])
    core_df = core_df.loc[core_df["grid_id"].isin(valid_grid_set)].copy()
    core_gids = set(core_df["grid_id"].unique())
    print(f"  Loaded {len(core_df):,} core rows covering {len(core_gids):,} cells.")

    # 4. Extract missing mainland cells directly from raw ERA5-Land 0.10° NetCDF
    missing_cells = forest_grid.loc[~forest_grid["grid_id"].isin(core_gids)].copy()
    extra_df = extract_era5_extra_cells_daily(missing_cells, force=force)

    # Combine all 2,793 cells
    weather_df = pd.concat([core_df, extra_df], ignore_index=True) if len(extra_df) > 0 else core_df
    del core_df, extra_df
    gc.collect()

    # Fill terrain (elevation_mean, slope_mean) for extra cells via nearest core cell (cKDTree)
    terrain_ref = (
        clim_df[["grid_id", "elevation_mean_ref", "slope_mean_ref"]]
        .drop_duplicates("grid_id")
        .merge(forest_grid[["grid_id", "lat_center", "lon_center"]], on="grid_id", how="inner")
    )
    t_tree = cKDTree(terrain_ref[["lat_center", "lon_center"]].to_numpy(dtype=np.float64))
    _, t_nn = t_tree.query(forest_grid[["lat_center", "lon_center"]].to_numpy(dtype=np.float64), k=1)
    terrain_full = pd.DataFrame(
        {
            "grid_id": forest_grid["grid_id"].to_numpy(),
            "elev_nn": terrain_ref["elevation_mean_ref"].to_numpy(dtype=np.float32)[t_nn],
            "slope_nn": terrain_ref["slope_mean_ref"].to_numpy(dtype=np.float32)[t_nn],
        }
    )
    weather_df = weather_df.merge(terrain_full, on="grid_id", how="left")
    weather_df["elevation_mean"] = weather_df["elevation_mean"].fillna(weather_df["elev_nn"]).fillna(15.0).astype(np.float32)
    weather_df["slope_mean"] = weather_df["slope_mean"].fillna(weather_df["slope_nn"]).fillna(0.5).astype(np.float32)
    weather_df = weather_df.drop(columns=["elev_nn", "slope_nn"])

    # Ensure complete dense calendar grid for all 2,793 cells x (SPINUP_START..OUTPUT_END)
    full_days = pd.date_range(SPINUP_START, OUTPUT_END, freq="D")
    idx_full = pd.MultiIndex.from_product([all_grid_ids, full_days], names=["grid_id", "issue_date"])
    weather_df = (
        weather_df.drop_duplicates(["grid_id", "issue_date"])
        .set_index(["grid_id", "issue_date"])
        .reindex(idx_full)
        .reset_index()
    )
    weather_df = weather_df.sort_values(["grid_id", "issue_date"]).reset_index(drop=True)
    fill_wcols = ["t2m_max", "t2m_mean", "rh_min", "wind_kmh", "ssrd_wm2", "rain_mm", "vpd_mean", "ffmc", "dmc", "dc", "isi", "bui", "fwi", "elevation_mean", "slope_mean"]
    weather_df[fill_wcols] = weather_df.groupby("grid_id", sort=False)[fill_wcols].ffill().bfill()

    # 5. Strictly causal weather rolling features (Tetens VPD + Cumulative Drought + Consecutive Dry Days)
    print("[Weather 0.10°] Computing Tetens VPD, cumulative drought & consecutive dry days...")
    t_max = np.clip(weather_df["t2m_max"].to_numpy(dtype=np.float32), -10.0, 50.0)
    rh_min = np.clip(weather_df["rh_min"].to_numpy(dtype=np.float32), 1.0, 100.0)
    es_max = 0.6108 * np.exp((17.27 * t_max) / (t_max + 237.3))
    weather_df["vpd_max_kpa"] = np.clip(es_max * (1.0 - rh_min / 100.0), 0.0, 10.0).astype(np.float32)

    g = weather_df.groupby("grid_id", sort=False)
    weather_df["rain_3d"] = g["rain_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum()).astype(np.float32)
    weather_df["rain_sum_7d"] = g["rain_mm"].transform(lambda s: s.rolling(7, min_periods=1).sum()).astype(np.float32)
    weather_df["rain_sum_14d"] = g["rain_mm"].transform(lambda s: s.rolling(14, min_periods=1).sum()).astype(np.float32)
    weather_df["rain_sum_30d"] = g["rain_mm"].transform(lambda s: s.rolling(30, min_periods=1).sum()).astype(np.float32)
    weather_df["t2m_max_7d"] = g["t2m_max"].transform(lambda s: s.rolling(7, min_periods=1).max()).astype(np.float32)
    weather_df["fwi_mean_7d"] = g["fwi"].transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)
    weather_df["fwi_max_7d"] = g["fwi"].transform(lambda s: s.rolling(7, min_periods=1).max()).astype(np.float32)
    weather_df["fwi_mean_14d"] = g["fwi"].transform(lambda s: s.rolling(14, min_periods=1).mean()).astype(np.float32)
    weather_df["ffmc_mean_7d"] = g["ffmc"].transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)
    weather_df["dmc_mean_14d"] = g["dmc"].transform(lambda s: s.rolling(14, min_periods=1).mean()).astype(np.float32)
    weather_df["dc_mean_14d"] = g["dc"].transform(lambda s: s.rolling(14, min_periods=1).mean()).astype(np.float32)
    weather_df["vpd_mean_7d"] = g["vpd_max_kpa"].transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)
    weather_df["vpd_max_7d"] = g["vpd_max_kpa"].transform(lambda s: s.rolling(7, min_periods=1).max()).astype(np.float32)

    # Vectorized consecutive dry days (rain_mm < 1.0) per cell
    n_g = len(all_grid_ids)
    n_d = len(full_days)
    rain_mat = weather_df["rain_mm"].to_numpy(dtype=np.float32).reshape(n_g, n_d)
    cdd_mat = np.zeros_like(rain_mat, dtype=np.float32)
    for di in range(n_d):
        is_dry = (rain_mat[:, di] < 1.0).astype(np.float32)
        cdd_mat[:, di] = (cdd_mat[:, di - 1] + 1.0) * is_dry if di > 0 else is_dry
    weather_df["consecutive_dry_days"] = cdd_mat.reshape(-1)
    weather_df["aridity_index"] = (
        weather_df["vpd_max_kpa"].to_numpy(dtype=np.float32)
        / (weather_df["rain_sum_30d"].to_numpy(dtype=np.float32) / 30.0 + 0.5)
    ).astype(np.float32)

    # 6. Strictly causal fire lags & forward targets (24h / 48h / 72h) from Stage 03 0.10° thermal detections
    print("[Weather 0.10°] Computing strictly causal 0.10° fire inertia (self + 3x3 Queen-8) & forward targets...")
    th = pd.read_parquet(THERMAL_010_PATH, columns=["grid_id", "date", "hotspot_count", "verified_wildfire_ignition"])
    th = th.loc[(th["date"] >= pd.Timestamp(SPINUP_START)) & (th["date"] <= pd.Timestamp(OUTPUT_END) + pd.Timedelta(days=4))].copy()
    th_days = pd.date_range(SPINUP_START, pd.Timestamp(OUTPUT_END) + pd.Timedelta(days=3), freq="D")

    piv_fire = (
        th.pivot(index="date", columns="grid_id", values="hotspot_count")
        .reindex(index=th_days, columns=all_grid_ids)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )  # shape (T_ext, n_g)
    piv_bin = (piv_fire > 0).astype(np.int8)

    # Strictly PAST lags for issue_date t (uses strictly t-1, t-2, ... NEVER t or future!)
    T = n_d
    fire_1d = np.zeros((T, n_g), dtype=np.float32)
    fire_3d = np.zeros((T, n_g), dtype=np.float32)
    fire_7d = np.zeros((T, n_g), dtype=np.float32)
    fire_30d = np.zeros((T, n_g), dtype=np.float32)
    csum = np.vstack([np.zeros((1, n_g), dtype=np.float32), np.cumsum(piv_fire[:T], axis=0)])
    for t_i in range(T):
        if t_i >= 1:
            fire_1d[t_i] = piv_fire[t_i - 1]
            fire_3d[t_i] = csum[t_i] - csum[max(0, t_i - 3)]
            fire_7d[t_i] = csum[t_i] - csum[max(0, t_i - 7)]
            fire_30d[t_i] = csum[t_i] - csum[max(0, t_i - 30)]

    # Strictly causal 3x3 Queen-8 adjacency matrix on 0.10° grid (±0.10°)
    gid_to_idx = {gid: i for i, gid in enumerate(all_grid_ids)}
    coord_i_to_idx = {}
    coords_i = []
    for i, gid in enumerate(all_grid_ids):
        la, lo = parse_grid_coords_010(gid)
        li, lo_i = int(round(la * 100)), int(round(lo * 100))
        coord_i_to_idx[(li, lo_i)] = i
        coords_i.append((li, lo_i))

    adj_rows, adj_cols = [], []
    for i, (li, lo_i) in enumerate(coords_i):
        for dl in (-10, 0, 10):
            for do in (-10, 0, 10):
                if dl == 0 and do == 0:
                    continue
                j = coord_i_to_idx.get((li + dl, lo_i + do))
                if j is not None:
                    adj_rows.append(i)
                    adj_cols.append(j)
    from scipy.sparse import csr_matrix

    adj_sp = csr_matrix((np.ones(len(adj_rows), dtype=np.float32), (adj_rows, adj_cols)), shape=(n_g, n_g))
    nb_3d = (fire_3d @ adj_sp.T).astype(np.float32)
    nb_7d = (fire_7d @ adj_sp.T).astype(np.float32)

    # Strictly FORWARD targets: target_fire_24h = fire at t+1; 48h = any fire in {t+1, t+2}; 72h = {t+1, t+2, t+3}
    tgt_24h = piv_bin[1 : T + 1]
    tgt_48h = ((piv_bin[1 : T + 1] + piv_bin[2 : T + 2]) > 0).astype(np.int8)
    tgt_72h = ((piv_bin[1 : T + 1] + piv_bin[2 : T + 2] + piv_bin[3 : T + 3]) > 0).astype(np.int8)

    # Map back onto weather_df (currently ordered by grid_id, issue_date -> transpose (T, n_g) -> (n_g, T))
    weather_df["fire_self_1d"] = fire_1d.T.reshape(-1)
    weather_df["fire_self_3d"] = fire_3d.T.reshape(-1)
    weather_df["fire_self_7d"] = fire_7d.T.reshape(-1)
    weather_df["fire_prev_30d"] = fire_30d.T.reshape(-1)
    weather_df["fire_momentum_3d_vs_30d"] = (
        weather_df["fire_self_3d"].to_numpy(dtype=np.float32)
        / (weather_df["fire_prev_30d"].to_numpy(dtype=np.float32) + 1.0)
    ).astype(np.float32)
    weather_df["neighbor_3x3_fire_lag1_3d"] = nb_3d.T.reshape(-1)
    weather_df["neighbor_3x3_fire_lag1_7d"] = nb_7d.T.reshape(-1)
    weather_df["target_fire_24h"] = tgt_24h.T.reshape(-1)
    weather_df["target_fire_48h"] = tgt_48h.T.reshape(-1)
    weather_df["target_fire_72h"] = tgt_72h.T.reshape(-1)

    del piv_fire, piv_bin, fire_1d, fire_3d, fire_7d, fire_30d, nb_3d, nb_7d, tgt_24h, tgt_48h, tgt_72h
    gc.collect()

    # 7. Trim spinup -> exact OUTPUT_START..OUTPUT_END (2023-01-01..2026-11-13)
    weather_df = weather_df.loc[weather_df["issue_date"] >= pd.Timestamp(OUTPUT_START)].reset_index(drop=True)

    # 8. Time & seasonal features + pre-2023 rainfall deficit + lagged ONI
    weather_df["year"] = weather_df["issue_date"].dt.year.astype(np.int16)
    weather_df["month"] = weather_df["issue_date"].dt.month.astype(np.int8)
    doy = weather_df["issue_date"].dt.dayofyear.to_numpy(dtype=np.float32)
    weather_df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    weather_df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    weather_df["is_dry_season_vn"] = weather_df["month"].isin([12, 1, 2, 3, 4, 5]).astype(np.int8)
    weather_df["split"] = np.where(
        weather_df["issue_date"] <= pd.Timestamp("2024-06-30"),
        "train",
        np.where(weather_df["issue_date"] <= pd.Timestamp("2025-06-30"), "val", "test"),
    )

    # Join pre-2023 monthly climatology (fallback to ecoregion/month mean for the 410 extra cells -> ZERO nulls)
    clim_join = clim_df[["grid_id", "month", "clim_rain_7d", "clim_rain_14d", "clim_rain_30d", "seasonal_fire_climatology"]]
    weather_df = weather_df.merge(clim_join, on=["grid_id", "month"], how="left")
    weather_df["clim_rain_7d"] = weather_df["clim_rain_7d"].fillna(weather_df.groupby("month")["clim_rain_7d"].transform("median")).fillna(20.0)
    weather_df["clim_rain_14d"] = weather_df["clim_rain_14d"].fillna(weather_df.groupby("month")["clim_rain_14d"].transform("median")).fillna(40.0)
    weather_df["clim_rain_30d"] = weather_df["clim_rain_30d"].fillna(weather_df.groupby("month")["clim_rain_30d"].transform("median")).fillna(90.0)
    weather_df["seasonal_fire_climatology"] = weather_df["seasonal_fire_climatology"].fillna(0.0).astype(np.float32)

    weather_df["rain_deficit_7d"] = (weather_df["clim_rain_7d"] - weather_df["rain_sum_7d"]).astype(np.float32)
    weather_df["rain_deficit_14d"] = (weather_df["clim_rain_14d"] - weather_df["rain_sum_14d"]).astype(np.float32)
    weather_df["rain_deficit_30d"] = (weather_df["clim_rain_30d"] - weather_df["rain_sum_30d"]).astype(np.float32)
    weather_df = weather_df.drop(columns=["clim_rain_7d", "clim_rain_14d", "clim_rain_30d"])

    oni_df = load_oni_lagged_monthly()
    weather_df = weather_df.merge(oni_df, on=["year", "month"], how="left")
    weather_df["oni_lag1m"] = weather_df["oni_lag1m"].fillna(0.0).astype(np.float32)

    # 9. Merge Stage 01 0.10° Forest Fuel + Static Human & OSM Forest-Edge Road Density
    weather_df = weather_df.merge(
        forest_grid[
            [
                "grid_id",
                "lat_center",
                "lon_center",
                "ecoregion",
                "forest_ratio",
                "dense_forest_ratio",
                "surface_fuel_ratio",
                "fuel_ratio",
                "fuel_prob_mean",
                "hansen_loss_post2021_ratio",
                "is_forest_eligible",
            ]
        ],
        on="grid_id",
        how="left",
    )
    weather_df = weather_df.merge(static_human, on="grid_id", how="left")

    # Physical fuel x dryness x human-road interactions
    fuel = weather_df["fuel_ratio"].to_numpy(dtype=np.float32)
    dry_days = np.maximum(weather_df["consecutive_dry_days"].to_numpy(dtype=np.float32), 0.0)
    weather_df["vpd_x_fuel"] = (weather_df["vpd_max_kpa"].to_numpy(dtype=np.float32) * fuel).astype(np.float32)
    weather_df["fwi_x_fuel"] = (weather_df["fwi"].to_numpy(dtype=np.float32) * fuel).astype(np.float32)
    weather_df["vpd_x_dry_days"] = (weather_df["vpd_max_kpa"].to_numpy(dtype=np.float32) * np.log1p(dry_days)).astype(np.float32)
    weather_df["road_edge_x_vpd"] = (
        weather_df["forest_edge_road_density"].to_numpy(dtype=np.float32)
        * weather_df["vpd_max_kpa"].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    # 10. Merge Real Daily CAMS Copernicus Aerosol (02b, ZERO simulated data!)
    print("[Weather 0.10°] Joining real daily CAMS Copernicus aerosol features...")
    cams_cols = [
        "date",
        "grid_id",
        "pm2_5_mean",
        "pm2_5_max",
        "pm10_mean",
        "co_ugm3_mean",
        "aod_mean",
        "pm25_pm10_ratio",
        "pm2_5_anom_7d",
        "co_anom_7d",
        "aod_anom_7d",
        "pm25_z",
        "co_z",
        "aod_z",
        "cams_smoke_index",
    ]
    cams_df = pd.read_parquet(CAMS_FEATURES_010_PATH, columns=cams_cols).rename(columns={"date": "issue_date"})
    cams_df["issue_date"] = pd.to_datetime(cams_df["issue_date"])
    weather_df = weather_df.merge(cams_df, on=["issue_date", "grid_id"], how="left")
    del cams_df
    gc.collect()

    weather_df["cloud_obscured"] = (
        (weather_df["rh_min"] > 82.0) | (weather_df["rain_mm"] > 5.0) | (weather_df["ssrd_wm2"] < 110.0)
    ).astype(np.int8)

    for c in weather_df.select_dtypes(include=["float64"]).columns:
        weather_df[c] = weather_df[c].astype(np.float32)

    weather_df = weather_df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    null_counts = weather_df.isna().sum()
    bad_nulls = null_counts[null_counts > 0].to_dict()
    assert not bad_nulls, f"Null values detected in weather_forecast_grid_features_010: {bad_nulls}"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    weather_df.to_parquet(OUT_FEATURES_010, index=False)

    summary = {
        "resolution_deg": 0.10,
        "rows": int(len(weather_df)),
        "columns_count": int(len(weather_df.columns)),
        "unique_grid_ids": int(weather_df["grid_id"].nunique()),
        "date_range": [str(weather_df["issue_date"].min().date()), str(weather_df["issue_date"].max().date())],
        "n_days": int(weather_df["issue_date"].nunique()),
        "split_counts": {str(k): int(v) for k, v in weather_df["split"].value_counts().to_dict().items()},
        "positive_rates": {
            "target_fire_24h": round(float(weather_df["target_fire_24h"].mean()), 5),
            "target_fire_48h": round(float(weather_df["target_fire_48h"].mean()), 5),
            "target_fire_72h": round(float(weather_df["target_fire_72h"].mean()), 5),
        },
        "total_null_values": int(weather_df.isna().sum().sum()),
        "data_integrity": {
            "era5_010_native": True,
            "cams_copernicus_daily_real": True,
            "zero_simulated_aerosol": True,
            "zero_iot_lab_mixed": True,
            "osm_forest_edge_road_density": True,
            "climatology_train_cutoff": "year <= 2022",
            "cams_zscore_train_cutoff": "2024-06-30",
        },
        "feature_spot_checks": {
            "mean_forest_edge_road_density": round(float(weather_df["forest_edge_road_density"].mean()), 5),
            "mean_pm2_5": round(float(weather_df["pm2_5_mean"].mean()), 3),
            "mean_aod": round(float(weather_df["aod_mean"].mean()), 4),
            "mean_vpd_max_kpa": round(float(weather_df["vpd_max_kpa"].mean()), 4),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "columns": list(weather_df.columns),
    }
    OUT_SUMMARY_010.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Weather 0.10°] Saved {len(weather_df):,} rows x {len(weather_df.columns)} cols -> {OUT_FEATURES_010}")
    print(json.dumps({k: v for k, v in summary.items() if k != "columns"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(force="--force" in sys.argv)
