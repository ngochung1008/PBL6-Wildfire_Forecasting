"""Step 2b (Stage 04 v2 — Clean, Zero-Leakage, Regime-Consistent Features):
Builds `weather_forecast_grid_features_v2.parquet` (2012-2026, 2,498,260 rows)
WITHOUT overwriting production `weather_forecast_grid_features.parquet`.

Key improvements over v1:
  1. Verifies causal lag alignment of `clean_forest_fires_vn_2000_2026.parquet`
     against `fire_self_1d` and `target_fire_24h` (fails fast if t+1 leakage).
  2. Adds causal fire-intensity & 3x3 Queen-8 neighbor intensity features
     (`frp_sum_1d/3d/7d`, `frp_max_3d`, `night_fire_1d/3d`, `high_conf_fire_1d/3d`,
      `nb3x3_frp_sum_1d/3d`, `nb3x3_night_fire_3d`).
  3. Drops redundant / shifted columns (`rain_7d/14d/30d`, `vpd_mean`, `oni`,
     mixed `soil_moisture`, old `seasonal_fire_climatology`, raw `ndvi_forest`/`evi_forest`).
  4. Replaces mixed `soil_moisture` with a physics-consistent `soil_water_bucket`
     computed identically across 2011-2026.
  5. Computes strictly train-only (2012 <= year <= 2022) Empirical-Bayes fire
     climatologies and local monthly weather anomaly z-scores.
  6. Adds drought kinetics, interactions, and 3x3 Queen-8 weather context features
     targeting Fresh Ignitions and under-performing ecoregions.

Run on Windows PowerShell:
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/02b_build_clean_v2_features.py
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEATHER_PROC_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed"
THERMAL_PROC_DIR = PROJECT_ROOT / "data" / "03_thermal_fire_detection" / "processed"

IN_WEATHER_PATH = WEATHER_PROC_DIR / "weather_forecast_grid_features.parquet"
IN_CLEAN_FIRES_PATH = THERMAL_PROC_DIR / "clean_forest_fires_vn_2000_2026.parquet"

OUT_FEATURES_V2_PATH = WEATHER_PROC_DIR / "weather_forecast_grid_features_v2.parquet"
OUT_SUMMARY_V2_PATH = WEATHER_PROC_DIR / "weather_features_v2_summary.json"

GRID_ID_RE = re.compile(r"^VN_025_(\d{4})_(\d{5})$")

DROP_COLS = [
    "rain_7d",
    "rain_14d",
    "rain_30d",
    "vpd_mean",
    "oni",
    "soil_moisture",
    "seasonal_fire_climatology",
    "ndvi_forest",
    "evi_forest",
]


def parse_grid_coords(grid_id: str) -> tuple[float, float]:
    m = GRID_ID_RE.match(str(grid_id))
    if not m:
        raise ValueError(f"Invalid grid_id: {grid_id}")
    return int(m.group(1)) / 100.0, int(m.group(2)) / 100.0


def snap_to_canonical_grid_id(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    s_lat = np.round(lat / 0.25) * 0.25
    s_lon = np.round(lon / 0.25) * 0.25
    lat_int = np.round(s_lat * 100).astype(np.int32)
    lon_int = np.round(s_lon * 100).astype(np.int32)
    return np.fromiter(
        (f"VN_025_{la:04d}_{lo:05d}" for la, lo in zip(lat_int.tolist(), lon_int.tolist())),
        dtype=object,
        count=len(lat_int),
    )


def build_queen8_adjacency(unique_grids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n_g = len(unique_grids)
    gid_to_idx = {g: i for i, g in enumerate(unique_grids)}
    coords = {g: parse_grid_coords(g) for g in unique_grids}
    coord_to_idx = {(round(la, 2), round(lo, 2)): gid_to_idx[g] for g, (la, lo) in coords.items()}
    adj = np.zeros((n_g, n_g), dtype=np.float32)
    for g, i in gid_to_idx.items():
        la, lo = coords[g]
        for dl in (-0.25, 0.0, 0.25):
            for do in (-0.25, 0.0, 0.25):
                if dl == 0.0 and do == 0.0:
                    continue
                j = coord_to_idx.get((round(la + dl, 2), round(lo + do, 2)))
                if j is not None:
                    adj[i, j] = 1.0
    deg = np.maximum(adj.sum(axis=1), 1.0).astype(np.float32)
    return adj, deg


def compute_soil_water_bucket(rain_2d: np.ndarray, vpd_2d: np.ndarray) -> np.ndarray:
    """Vectorized over grids (T, G): sw[t] = clip(sw[t-1]*0.96 + 0.006*rain[t] - 0.008*vpd[t], 0.05, 0.55)."""
    n_t, n_g = rain_2d.shape
    sw = np.empty((n_t, n_g), dtype=np.float32)
    cur = np.full(n_g, 0.30, dtype=np.float32)
    for t in range(n_t):
        cur = cur * np.float32(0.96) + np.float32(0.006) * rain_2d[t] - np.float32(0.008) * vpd_2d[t]
        np.clip(cur, np.float32(0.05), np.float32(0.55), out=cur)
        sw[t] = cur
    return sw


def compute_rolling_sum_2d(mat: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling sum along axis=0 for (T, G) float32 array."""
    cs = np.cumsum(mat, axis=0, dtype=np.float64)
    out = cs.copy()
    if window < mat.shape[0]:
        out[window:] = cs[window:] - cs[:-window]
    return out.astype(np.float32)


def compute_rolling_max_2d(mat: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling max along axis=0 for small windows (e.g. 3)."""
    n_t = mat.shape[0]
    out = mat.copy()
    for lag in range(1, window):
        if lag < n_t:
            np.maximum(out[lag:], mat[:-lag], out=out[lag:])
    return out.astype(np.float32)


def compute_days_since_event_2d(event_2d: np.ndarray, cap: int = 90) -> np.ndarray:
    """Vectorized over grids (T, G): counts consecutive days since last True (0 on event day)."""
    n_t, n_g = event_2d.shape
    out = np.empty((n_t, n_g), dtype=np.float32)
    cnt = np.full(n_g, cap, dtype=np.int32)
    for t in range(n_t):
        ev = event_2d[t]
        cnt = np.where(ev, 0, np.minimum(cnt + 1, cap))
        out[t] = cnt
    return out


def compute_consecutive_cond_2d(cond_2d: np.ndarray, cap: int = 60) -> np.ndarray:
    """Vectorized over grids (T, G): counts consecutive True days."""
    n_t, n_g = cond_2d.shape
    out = np.empty((n_t, n_g), dtype=np.float32)
    cnt = np.zeros(n_g, dtype=np.int32)
    for t in range(n_t):
        c = cond_2d[t]
        cnt = np.where(c, np.minimum(cnt + 1, cap), 0)
        out[t] = cnt
    return out


def load_and_agg_clean_fires(valid_grid_ids: set[str]) -> pd.DataFrame:
    print("[v2 FE] Loading clean_forest_fires_vn_2000_2026.parquet (year >= 2011)...")
    cf = pd.read_parquet(
        IN_CLEAN_FIRES_PATH,
        columns=["latitude", "longitude", "acq_date", "frp", "confidence", "daynight", "year"],
        filters=[("year", ">=", 2011)],
    )
    print(f"  Raw rows (year >= 2011): {len(cf):,}")
    snapped = snap_to_canonical_grid_id(
        cf["latitude"].to_numpy(dtype=np.float64),
        cf["longitude"].to_numpy(dtype=np.float64),
    )
    mask = pd.Series(snapped).isin(valid_grid_ids).to_numpy()
    cf = cf.loc[mask].copy()
    cf["grid_id"] = snapped[mask].astype(str)
    print(f"  Matched canonical 460 grid rows: {len(cf):,} ({mask.mean() * 100:.2f}%)")

    conf_s = cf["confidence"].astype(str).str.strip().str.lower()
    conf_num = pd.to_numeric(conf_s, errors="coerce")
    is_high = conf_s.isin(["h", "high"]) | (conf_num >= 80.0)
    is_night = cf["daynight"].astype(str).str.strip().str.upper() == "N"

    cf["is_night"] = is_night.astype(np.int32)
    cf["is_high"] = is_high.astype(np.int32)
    cf["frp_clean"] = np.clip(pd.to_numeric(cf["frp"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32), 0.0, 2000.0)
    cf["issue_date"] = pd.to_datetime(cf["acq_date"]).dt.strftime("%Y-%m-%d")

    agg = (
        cf.groupby(["grid_id", "issue_date"], as_index=False)
        .agg(
            cf_count=("frp_clean", "size"),
            frp_sum_1d=("frp_clean", "sum"),
            frp_max_1d=("frp_clean", "max"),
            night_fire_1d=("is_night", "sum"),
            high_conf_fire_1d=("is_high", "sum"),
        )
    )
    for c in ("cf_count", "frp_sum_1d", "frp_max_1d", "night_fire_1d", "high_conf_fire_1d"):
        agg[c] = agg[c].astype(np.float32)
    del cf
    gc.collect()
    return agg


def main() -> None:
    print("[v2 FE] Loading weather_forecast_grid_features.parquet (year >= 2011 for warm-up)...")
    df = pd.read_parquet(IN_WEATHER_PATH, filters=[("year", ">=", 2011)])
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    unique_dates = sorted(df["issue_date"].unique().tolist())
    unique_grids = sorted(df["grid_id"].unique().tolist())
    n_t, n_g = len(unique_dates), len(unique_grids)
    assert n_g == 460, f"Expected 460 grids, got {n_g}"
    assert len(df) == n_t * n_g, f"Grid not dense: {len(df)} != {n_t} * {n_g}"
    print(f"  Loaded dense panel: T={n_t} days ({unique_dates[0]} -> {unique_dates[-1]}) x G={n_g} = {len(df):,} rows")

    # 1. Load & verify causal lag alignment of clean_forest_fires
    cf_agg = load_and_agg_clean_fires(set(unique_grids))
    dt_idx = pd.to_datetime(unique_dates)
    cf_agg_m1 = cf_agg.copy()
    cf_agg_m1["issue_date"] = (pd.to_datetime(cf_agg_m1["issue_date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    cf_agg_p1 = cf_agg.copy()
    cf_agg_p1["issue_date"] = (pd.to_datetime(cf_agg_p1["issue_date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")

    check_cols = ["grid_id", "issue_date", "year", "fire_self_1d", "target_fire_24h"]
    chk = df.loc[df["year"] >= 2023, check_cols].copy()
    chk_0 = chk.merge(cf_agg[["grid_id", "issue_date", "cf_count"]], on=["grid_id", "issue_date"], how="left").fillna(0.0)
    chk_m1 = chk.merge(cf_agg_m1[["grid_id", "issue_date", "cf_count"]], on=["grid_id", "issue_date"], how="left").fillna(0.0)
    chk_p1 = chk.merge(cf_agg_p1[["grid_id", "issue_date", "cf_count"]], on=["grid_id", "issue_date"], how="left").fillna(0.0)

    corr_0_self = float(chk_0["cf_count"].corr(chk_0["fire_self_1d"]))
    corr_0_tgt = float(chk_0["cf_count"].corr(chk_0["target_fire_24h"]))
    corr_m1_self = float(chk_m1["cf_count"].corr(chk_m1["fire_self_1d"]))
    corr_m1_tgt = float(chk_m1["cf_count"].corr(chk_m1["target_fire_24h"]))
    corr_p1_tgt = float(chk_p1["cf_count"].corr(chk_p1["target_fire_24h"]))
    print(
        "[v2 FE] CAUSAL LAG AUDIT (2023-2026):\n"
        f"  acq_date == issue_date    -> corr(fire_self_1d)={corr_0_self:.4f} | corr(target_24h)={corr_0_tgt:.4f}\n"
        f"  acq_date == issue_date-1d -> corr(fire_self_1d)={corr_m1_self:.4f} | corr(target_24h)={corr_m1_tgt:.4f}\n"
        f"  acq_date == issue_date+1d -> corr(target_24h)={corr_p1_tgt:.4f}"
    )
    # Fail fast if acq_date == issue_date somehow leaked t+1!
    use_shift = 0
    if corr_0_self < corr_m1_self and corr_m1_self > 0.5:
        print("  -> Selecting acq_date == issue_date - 1d (shifted +1d) to match fire_self_1d strictly causally.")
        cf_join = cf_agg_m1
        use_shift = -1
    elif corr_0_self >= 0.5 and corr_0_tgt < corr_p1_tgt:
        print("  -> Verified acq_date == issue_date matches fire_self_1d strictly causally (ZERO t+1 leakage).")
        cf_join = cf_agg
        use_shift = 0
    else:
        raise RuntimeError(
            f"Unexpected lag alignment between clean_forest_fires and weather panel! "
            f"corr_0_self={corr_0_self:.4f}, corr_0_tgt={corr_0_tgt:.4f}, "
            f"corr_m1_self={corr_m1_self:.4f}, corr_p1_tgt={corr_p1_tgt:.4f}"
        )

    del chk, chk_0, chk_m1, chk_p1, cf_agg_m1, cf_agg_p1
    gc.collect()

    # Merge causal clean_forest_fires daily aggregates
    df = df.merge(cf_join, on=["grid_id", "issue_date"], how="left")
    for c in ("cf_count", "frp_sum_1d", "frp_max_1d", "night_fire_1d", "high_conf_fire_1d"):
        df[c] = df[c].fillna(0.0).astype(np.float32)

    # Ensure exact sorted dense ordering before reshaping (T, G)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    # Build Queen-8 adjacency
    adj, deg = build_queen8_adjacency(unique_grids)
    adj_norm = adj / deg[:, None]

    # Helper to view/reshape a column into (T, G) float32
    def mat(col: str) -> np.ndarray:
        return df[col].to_numpy(dtype=np.float32).reshape(n_t, n_g)

    def assign_mat(col: str, arr: np.ndarray) -> None:
        df[col] = arr.astype(np.float32).reshape(-1)

    # 2. Physics-consistent soil water bucket (replaces mixed soil_moisture)
    print("[v2 FE] Computing consistent soil_water_bucket, FRP rolling stats & 3x3 context...")
    rain_2d = mat("rain_mm")
    vpd_2d = mat("vpd_max_kpa")
    fwi_2d = mat("fwi")
    ffmc_2d = mat("ffmc")
    t2m_2d = mat("t2m_max")
    rh_2d = mat("rh_min")
    rain7_2d = mat("rain_sum_7d")

    sw_bucket = compute_soil_water_bucket(rain_2d, vpd_2d)
    assign_mat("soil_water_bucket", sw_bucket)

    # Causal fire intensity rolling stats
    frp_sum1 = mat("frp_sum_1d")
    frp_max1 = mat("frp_max_1d")
    night1 = mat("night_fire_1d")
    high1 = mat("high_conf_fire_1d")

    frp_sum3 = compute_rolling_sum_2d(frp_sum1, 3)
    frp_sum7 = compute_rolling_sum_2d(frp_sum1, 7)
    frp_max3 = compute_rolling_max_2d(frp_max1, 3)
    night3 = compute_rolling_sum_2d(night1, 3)
    high3 = compute_rolling_sum_2d(high1, 3)

    assign_mat("frp_sum_3d", frp_sum3)
    assign_mat("frp_sum_7d", frp_sum7)
    assign_mat("frp_max_3d", frp_max3)
    assign_mat("log1p_frp_sum_3d", np.log1p(np.maximum(frp_sum3, 0.0)))
    assign_mat("night_fire_3d", night3)
    assign_mat("high_conf_fire_3d", high3)
    assign_mat("night_fire_ratio_3d", night3 / (mat("fire_self_3d") + 1.0))

    # 3x3 Queen-8 neighbor intensity & weather context
    assign_mat("nb3x3_frp_sum_1d", frp_sum1 @ adj.T)
    assign_mat("nb3x3_frp_sum_3d", frp_sum3 @ adj.T)
    assign_mat("nb3x3_night_fire_3d", night3 @ adj.T)

    nb_fwi_mean = fwi_2d @ adj_norm.T
    nb_vpd_mean = vpd_2d @ adj_norm.T
    nb_ffmc_mean = ffmc_2d @ adj_norm.T
    nb_rain7_mean = rain7_2d @ adj_norm.T

    # Vectorized neighbor max for fwi (excluding self)
    nb_fwi_max = np.zeros((n_t, n_g), dtype=np.float32)
    for i in range(n_g):
        nb_idx = np.flatnonzero(adj[i] > 0)
        if nb_idx.size > 0:
            nb_fwi_max[:, i] = fwi_2d[:, nb_idx].max(axis=1)

    assign_mat("nb3x3_fwi_mean", nb_fwi_mean)
    assign_mat("nb3x3_fwi_max", nb_fwi_max)
    assign_mat("nb3x3_vpd_mean", nb_vpd_mean)
    assign_mat("nb3x3_ffmc_mean", nb_ffmc_mean)
    assign_mat("nb3x3_rain_sum_7d_mean", nb_rain7_mean)
    assign_mat("fwi_minus_nb3x3", fwi_2d - nb_fwi_mean)

    # Trends (3d and 7d)
    for arr, name in [(vpd_2d, "vpd"), (ffmc_2d, "ffmc"), (t2m_2d, "t2m"), (rh_2d, "rh")]:
        if name in ("vpd", "ffmc"):
            tr3 = np.zeros_like(arr)
            tr3[3:] = arr[3:] - arr[:-3]
            assign_mat(f"{name}_trend_3d", tr3)
        tr7 = np.zeros_like(arr)
        tr7[7:] = arr[7:] - arr[:-7]
        assign_mat(f"{name}_trend_7d", tr7)

    # Days since rain >= 5mm / 10mm
    assign_mat("days_since_rain_ge_5mm", compute_days_since_event_2d(rain_2d >= 5.0, cap=90))
    assign_mat("days_since_rain_ge_10mm", compute_days_since_event_2d(rain_2d >= 10.0, cap=90))

    # 3. Handle NDVI anomaly & dynamic flag BEFORE cutting to year >= 2012
    print("[v2 FE] Computing strictly train-only (2012-2022) climatologies & anomalies...")
    df["has_dynamic_ndvi"] = ((df["year"] >= 2020) & (df["year"] <= 2025)).astype(np.int8)
    tr_mask = (df["year"] >= 2012) & (df["year"] <= 2022)
    tr_df = df.loc[tr_mask]

    # NDVI anomaly relative to grid-month baseline (static years become ~0)
    ndvi_base = (
        tr_df.groupby(["grid_id", "month"], as_index=False)["ndvi_forest"]
        .mean()
        .rename(columns={"ndvi_forest": "_ndvi_mu"})
    )
    df = df.merge(ndvi_base, on=["grid_id", "month"], how="left")
    df["ndvi_anom"] = (df["ndvi_forest"] - df["_ndvi_mu"].fillna(df["ndvi_forest"])).astype(np.float32)
    df = df.drop(columns=["_ndvi_mu"])

    # Strictly train-only Empirical-Bayes fire climatologies (alpha=30)
    alpha = 30.0
    eco_clim = (
        tr_df.groupby(["ecoregion", "month"], as_index=False)[["target_fire_24h", "target_fire_48h", "target_fire_72h"]]
        .mean()
        .rename(
            columns={
                "target_fire_24h": "clim_eco_fire24_tr",
                "target_fire_48h": "_eco48",
                "target_fire_72h": "_eco72",
            }
        )
    )
    gm_fire = (
        tr_df.groupby(["grid_id", "month"], as_index=False)
        .agg(
            _n=("target_fire_24h", "size"),
            _s24=("target_fire_24h", "sum"),
            _s48=("target_fire_48h", "sum"),
            _s72=("target_fire_72h", "sum"),
            ecoregion=("ecoregion", "first"),
        )
    )
    gm_fire = gm_fire.merge(eco_clim, on=["ecoregion", "month"], how="left")
    gm_fire["clim_fire24_tr"] = ((gm_fire["_s24"] + alpha * gm_fire["clim_eco_fire24_tr"]) / (gm_fire["_n"] + alpha)).astype(np.float32)
    gm_fire["clim_fire48_tr"] = ((gm_fire["_s48"] + alpha * gm_fire["_eco48"]) / (gm_fire["_n"] + alpha)).astype(np.float32)
    gm_fire["clim_fire72_tr"] = ((gm_fire["_s72"] + alpha * gm_fire["_eco72"]) / (gm_fire["_n"] + alpha)).astype(np.float32)

    df = df.merge(
        gm_fire[["grid_id", "month", "clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr", "clim_eco_fire24_tr"]],
        on=["grid_id", "month"],
        how="left",
    )
    for c in ("clim_fire24_tr", "clim_fire48_tr", "clim_fire72_tr", "clim_eco_fire24_tr"):
        df[c] = df[c].fillna(float(tr_df["target_fire_24h"].mean())).astype(np.float32)

    # Strictly train-only local monthly weather z-score anomalies & rain ratios
    z_specs = [
        ("t2m_max", "t2m_anom_z"),
        ("rh_min", "rh_anom_z"),
        ("vpd_max_kpa", "vpd_anom_z"),
        ("fwi", "fwi_anom_z"),
        ("ffmc", "ffmc_anom_z"),
    ]
    for col, z_name in z_specs:
        st = tr_df.groupby(["grid_id", "month"])[col].agg(["mean", "std"]).reset_index()
        st = st.rename(columns={"mean": "_mu", "std": "_sd"})
        df = df.merge(st, on=["grid_id", "month"], how="left")
        mu_fb = float(tr_df[col].mean())
        sd_fb = float(max(tr_df[col].std(), 1e-3))
        mu = df["_mu"].fillna(mu_fb).to_numpy(dtype=np.float32)
        sd = np.maximum(df["_sd"].fillna(sd_fb).to_numpy(dtype=np.float32), np.float32(1e-3))
        df[z_name] = np.clip((df[col].to_numpy(dtype=np.float32) - mu) / sd, -6.0, 6.0).astype(np.float32)
        df = df.drop(columns=["_mu", "_sd"])

    for rcol, rname in [("rain_sum_14d", "rain14_ratio_clim"), ("rain_sum_30d", "rain30_ratio_clim")]:
        st = tr_df.groupby(["grid_id", "month"])[rcol].mean().reset_index().rename(columns={rcol: "_rmu"})
        df = df.merge(st, on=["grid_id", "month"], how="left")
        rmu = df["_rmu"].fillna(float(tr_df[rcol].mean())).to_numpy(dtype=np.float32)
        df[rname] = np.clip((df[rcol].to_numpy(dtype=np.float32) + 1.0) / (np.maximum(rmu, 0.0) + 1.0), 0.0, 10.0).astype(np.float32)
        df = df.drop(columns=["_rmu"])

    # Consecutive hot-dry days (vpd_anom_z > 0.5 & rain_mm < 1.0)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    hot_dry_2d = (mat("vpd_anom_z") > 0.5) & (mat("rain_mm") < 1.0)
    assign_mat("consecutive_hot_dry_days", compute_consecutive_cond_2d(hot_dry_2d, cap=60))

    # Physical interactions & fresh ignition regime flag
    wind = df["wind_kmh"].to_numpy(dtype=np.float32)
    vpd = df["vpd_max_kpa"].to_numpy(dtype=np.float32)
    isi = df["isi"].to_numpy(dtype=np.float32)
    slope = df["slope_mean"].to_numpy(dtype=np.float32)
    fwi = df["fwi"].to_numpy(dtype=np.float32)
    ffmc = df["ffmc"].to_numpy(dtype=np.float32)
    vpd_az = df["vpd_anom_z"].to_numpy(dtype=np.float32)
    fuel_p = df["fuel_prob_mean"].to_numpy(dtype=np.float32)

    df["wind_x_vpd"] = (wind * vpd).astype(np.float32)
    df["wind_x_isi"] = (wind * isi).astype(np.float32)
    df["slope_x_wind"] = (slope * wind).astype(np.float32)
    df["fwi_x_vpd_anom"] = (fwi * np.clip(vpd_az, 0.0, 4.0)).astype(np.float32)
    df["dry_fuel_index"] = ((ffmc / 100.0) * fuel_p).astype(np.float32)
    df["is_fresh_regime"] = (df["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0).astype(np.int8)

    # 4. Drop redundant/drifted columns & cut strictly to year >= 2012
    existing_drops = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=existing_drops)
    df = df.loc[df["year"] >= 2012].sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    # Cast float64 -> float32
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = df[c].astype(np.float32)

    # Integrity checks
    assert len(df) == 2_498_260, f"Expected 2,498,260 rows for 2012-2026, got {len(df)}"
    assert df["grid_id"].nunique() == 460
    null_cnt = int(df.isna().sum().sum())
    num_arr = df.select_dtypes(include=[np.number]).to_numpy()
    inf_cnt = int(np.isinf(num_arr).sum())
    assert null_cnt == 0, f"Found {null_cnt} nulls!"
    assert inf_cnt == 0, f"Found {inf_cnt} infs!"

    meta_cols = {"grid_id", "issue_date", "year", "ecoregion", "target_fire_24h", "target_fire_48h", "target_fire_72h"}
    feature_cols = [c for c in df.columns if c not in meta_cols]

    OUT_FEATURES_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FEATURES_V2_PATH, index=False)

    summary: dict[str, Any] = {
        "rows": int(len(df)),
        "unique_dates": int(df["issue_date"].nunique()),
        "unique_grid_ids": int(df["grid_id"].nunique()),
        "date_range": [str(df["issue_date"].min()), str(df["issue_date"].max())],
        "total_columns": int(len(df.columns)),
        "feature_count": int(len(feature_cols)),
        "nulls": null_cnt,
        "infs": inf_cnt,
        "dropped_columns": existing_drops,
        "clean_fires_lag_audit": {
            "selected_shift_days": use_shift,
            "corr_d0_vs_fire_self_1d": round(corr_0_self, 5),
            "corr_d0_vs_target_24h": round(corr_0_tgt, 5),
            "corr_dm1_vs_fire_self_1d": round(corr_m1_self, 5),
            "corr_dm1_vs_target_24h": round(corr_m1_tgt, 5),
            "corr_dp1_vs_target_24h": round(corr_p1_tgt, 5),
        },
        "feature_cols": feature_cols,
    }
    OUT_SUMMARY_V2_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[v2 FE] SAVED {OUT_FEATURES_V2_PATH}\n"
        f"  rows={len(df):,} | total_cols={len(df.columns)} | features={len(feature_cols)} | nulls={null_cnt} | infs={inf_cnt}\n"
        f"  dropped={existing_drops}"
    )


if __name__ == "__main__":
    main()
