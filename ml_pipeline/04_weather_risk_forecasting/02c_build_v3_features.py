"""Step 1 (Stage 04 v3): Build macro-spatial burning-wave, multi-scale 5x5/7x7 rings,
strictly Train-only Fresh-Ignition EB climatologies, Train-only grid WorldCover fire profiles,
and human-calendar/wave interactions.

Strictly causal (zero future leakage), zero NaNs/Infs, preserves exact row order & targets
of `weather_forecast_grid_features_v2.parquet` (2,498,260 = 5,431 days x 460 grids).

Outputs:
  - data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_v3.parquet
  - data/04_weather_risk_forecasting/processed/weather_features_v3_summary.json
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_V2_PATH = (
    PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features_v2.parquet"
)
CLEAN_FIRES_PATH = (
    PROJECT_ROOT / "data" / "03_thermal_fire_detection" / "processed" / "clean_forest_fires_vn_2000_2026.parquet"
)
OUT_V3_PATH = (
    PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features_v3.parquet"
)
OUT_SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_features_v3_summary.json"
)


def parse_coords(sorted_grids: list[str]) -> list[tuple[float, float]]:
    out = []
    for gid in sorted_grids:
        p = gid.split("_")
        out.append((round(int(p[2]) / 100.0, 2), round(int(p[3]) / 100.0, 2)))
    return out


def build_chebyshev_ring_adj(coords: list[tuple[float, float]], max_step: int) -> np.ndarray:
    """Binary adjacency matrix for Chebyshev grid radius <= max_step (excluding self)."""
    n_g = len(coords)
    c2i = {c: i for i, c in enumerate(coords)}
    adj = np.zeros((n_g, n_g), dtype=np.float32)
    rng = range(-max_step, max_step + 1)
    for i, (la, lo) in enumerate(coords):
        for dl in rng:
            for do in rng:
                if dl == 0 and do == 0:
                    continue
                j = c2i.get((round(la + dl * 0.25, 2), round(lo + do * 0.25, 2)))
                if j is not None:
                    adj[i, j] = 1.0
    return adj


def build_leave_one_out_group_adj(labels: list[str]) -> np.ndarray:
    """Binary adjacency connecting all distinct cells sharing the same label (excluding self)."""
    n_g = len(labels)
    arr = np.asarray(labels)
    adj = (arr[:, None] == arr[None, :]).astype(np.float32)
    np.fill_diagonal(adj, 0.0)
    return adj


def load_train_only_grid_wc_profile(valid_grids: set[str], train_end_year: int = 2022) -> pd.DataFrame:
    """Compute strictly Train-only (<= 2022) per-grid WorldCover fire ratios from clean_forest_fires."""
    print("[v3 FE] Computing Train-only (<= 2022) grid WorldCover fire profile...")
    cf = pd.read_parquet(
        CLEAN_FIRES_PATH,
        columns=["latitude", "longitude", "year", "wc_class"],
    )
    cf = cf.loc[cf["year"] <= train_end_year].copy()
    s_lat = np.round(cf["latitude"].to_numpy(dtype=np.float64) / 0.25) * 0.25
    s_lon = np.round(cf["longitude"].to_numpy(dtype=np.float64) / 0.25) * 0.25
    la_i = np.round(s_lat * 100).astype(np.int32)
    lo_i = np.round(s_lon * 100).astype(np.int32)
    cf["grid_id"] = [f"VN_025_{a:04d}_{b:05d}" for a, b in zip(la_i.tolist(), lo_i.tolist())]
    cf = cf.loc[cf["grid_id"].isin(valid_grids)].copy()
    wc = pd.to_numeric(cf["wc_class"], errors="coerce").fillna(0).astype(np.int16)
    cf["wc_tree"] = (wc == 10).astype(np.float32)
    cf["wc_grass"] = (wc == 30).astype(np.float32)
    cf["wc_nonforest"] = (~wc.isin([10, 20, 30])).astype(np.float32)

    prior_tree = float(cf["wc_tree"].mean())
    prior_grass = float(cf["wc_grass"].mean())
    prior_nf = float(cf["wc_nonforest"].mean())
    g = cf.groupby("grid_id").agg(
        _n=("wc_tree", "size"),
        _st=("wc_tree", "sum"),
        _sg=("wc_grass", "sum"),
        _sn=("wc_nonforest", "sum"),
    )
    alpha = 20.0
    g["grid_tr_wc_tree_ratio"] = ((g["_st"] + alpha * prior_tree) / (g["_n"] + alpha)).astype(np.float32)
    g["grid_tr_wc_grass_ratio"] = ((g["_sg"] + alpha * prior_grass) / (g["_n"] + alpha)).astype(np.float32)
    g["grid_tr_wc_nonforest_ratio"] = ((g["_sn"] + alpha * prior_nf) / (g["_n"] + alpha)).astype(np.float32)
    out = g[["grid_tr_wc_tree_ratio", "grid_tr_wc_grass_ratio", "grid_tr_wc_nonforest_ratio"]].reset_index()
    print(f"  Profiled {len(out)}/460 grids (global priors: tree={prior_tree:.3f}, grass={prior_grass:.3f}, nf={prior_nf:.3f})")
    return out


def add_v3_features_inplace(df: pd.DataFrame, train_end_date: str = "2022-12-31") -> list[str]:
    """Add macro-spatial rings, ecoregion/national waves, fresh EB clims & interactions strictly causally."""
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    unique_grids = sorted(df["grid_id"].unique().tolist())
    unique_dates = sorted(df["issue_date"].unique().tolist())
    n_t, n_g = len(unique_dates), len(unique_grids)
    assert n_g == 460 and len(df) == n_t * n_g, f"Dense panel check failed: {len(df)} != {n_t}*{n_g}"

    def mat(col: str) -> np.ndarray:
        return df[col].to_numpy(dtype=np.float32).reshape(n_t, n_g)

    def put(col: str, arr: np.ndarray) -> None:
        df[col] = arr.astype(np.float32).reshape(-1)

    coords = parse_coords(unique_grids)
    eco_labels = df.iloc[:n_g]["ecoregion"].astype(str).tolist()

    adj5 = build_chebyshev_ring_adj(coords, max_step=2)
    adj5_norm = adj5 / np.maximum(adj5.sum(axis=1, keepdims=True), 1.0)
    adj7 = build_chebyshev_ring_adj(coords, max_step=3)
    adj_eco = build_leave_one_out_group_adj(eco_labels)
    adj_eco_norm = adj_eco / np.maximum(adj_eco.sum(axis=1, keepdims=True), 1.0)
    adj_vn = np.ones((n_g, n_g), dtype=np.float32) - np.eye(n_g, dtype=np.float32)

    f1 = mat("fire_self_1d")
    f3 = mat("fire_self_3d")
    f7 = mat("fire_self_7d")
    frp1 = mat("frp_sum_1d")
    frp3 = mat("frp_sum_3d")
    fwi = mat("fwi")
    vpd = mat("vpd_max_kpa")
    rain7 = mat("rain_sum_7d")
    active1 = (f1 > 0.0).astype(np.float32)

    # 1. Multi-scale 5x5 & 7x7 rings (strictly causal <= issue_date)
    nb5_f1 = f1 @ adj5.T
    nb5_f3 = f3 @ adj5.T
    nb5_f7 = f7 @ adj5.T
    nb5_fwi = fwi @ adj5_norm.T
    put("nb5x5_fire_1d", nb5_f1)
    put("nb5x5_fire_3d", nb5_f3)
    put("nb5x5_fire_7d", nb5_f7)
    put("nb5x5_frp_sum_3d", frp3 @ adj5.T)
    put("nb5x5_vpd_mean", vpd @ adj5_norm.T)
    put("nb5x5_fwi_mean", nb5_fwi)
    put("nb5x5_rain_sum_7d_mean", rain7 @ adj5_norm.T)
    put("fwi_minus_nb5x5", fwi - nb5_fwi)
    put("nb5x5_fire_share_of_7d", nb5_f1 / (nb5_f7 / 7.0 + 0.5))

    put("nb7x7_fire_1d", f1 @ adj7.T)
    put("nb7x7_fire_3d", f3 @ adj7.T)
    put("nb7x7_active_cells_1d", active1 @ adj7.T)

    # 2. Ecoregion & National Burning Wave (leave-one-cell-out!)
    eco_f1 = f1 @ adj_eco.T
    eco_f7 = f7 @ adj_eco.T
    put("eco_fire_1d", eco_f1)
    put("eco_fire_3d", f3 @ adj_eco.T)
    put("eco_fire_7d", eco_f7)
    put("eco_active_cells_1d", active1 @ adj_eco.T)
    put("eco_frp_sum_1d", frp1 @ adj_eco.T)
    put("eco_fire_wave_ratio", (eco_f1 + 1.0) / (eco_f7 / 7.0 + 1.0))
    put("eco_fwi_mean", fwi @ adj_eco_norm.T)
    put("eco_vpd_mean", vpd @ adj_eco_norm.T)
    put("eco_rain_7d_mean", rain7 @ adj_eco_norm.T)

    put("vn_fire_1d", f1 @ adj_vn.T)
    put("vn_active_cells_1d", active1 @ adj_vn.T)

    # 3. Strictly Train-only Fresh-Ignition EB Climatologies
    tr_end = train_end_date
    tr_df = df.loc[(df["year"] >= 2012) & (df["issue_date"] <= tr_end)]
    tr_fresh = tr_df.loc[tr_df["fire_self_3d"] == 0]

    alpha = 30.0
    eco_fr = (
        tr_fresh.groupby(["ecoregion", "month"], as_index=False)[["target_fire_24h", "target_fire_48h", "target_fire_72h"]]
        .mean()
        .rename(columns={"target_fire_24h": "clim_eco_fresh24_tr", "target_fire_48h": "_ef48", "target_fire_72h": "_ef72"})
    )
    gm_fr = (
        tr_fresh.groupby(["grid_id", "month"], as_index=False)
        .agg(
            _n=("target_fire_24h", "size"),
            _s24=("target_fire_24h", "sum"),
            _s48=("target_fire_48h", "sum"),
            _s72=("target_fire_72h", "sum"),
            ecoregion=("ecoregion", "first"),
        )
    )
    gm_fr = gm_fr.merge(eco_fr, on=["ecoregion", "month"], how="left")
    gm_fr["clim_fresh24_tr"] = ((gm_fr["_s24"] + alpha * gm_fr["clim_eco_fresh24_tr"]) / (gm_fr["_n"] + alpha)).astype(np.float32)
    gm_fr["clim_fresh48_tr"] = ((gm_fr["_s48"] + alpha * gm_fr["_ef48"]) / (gm_fr["_n"] + alpha)).astype(np.float32)
    gm_fr["clim_fresh72_tr"] = ((gm_fr["_s72"] + alpha * gm_fr["_ef72"]) / (gm_fr["_n"] + alpha)).astype(np.float32)

    # Per-grid fresh share among positive target_fire_24h events in Train
    tr_pos24 = tr_df.loc[tr_df["target_fire_24h"] == 1]
    gl_fresh_share = float((tr_pos24["fire_self_3d"] == 0).mean())
    gs = tr_pos24.groupby("grid_id")["fire_self_3d"].agg(
        _np="size",
        _nf=lambda s: int((s == 0).sum()),
    ).reset_index()
    gs["clim_grid_fresh_share_tr"] = ((gs["_nf"] + 15.0 * gl_fresh_share) / (gs["_np"] + 15.0)).astype(np.float32)

    df_m = df[["grid_id", "month"]].merge(
        gm_fr[["grid_id", "month", "clim_eco_fresh24_tr", "clim_fresh24_tr", "clim_fresh48_tr", "clim_fresh72_tr"]],
        on=["grid_id", "month"],
        how="left",
    )
    fb_f24 = float(tr_fresh["target_fire_24h"].mean())
    for c in ("clim_eco_fresh24_tr", "clim_fresh24_tr", "clim_fresh48_tr", "clim_fresh72_tr"):
        df[c] = df_m[c].fillna(fb_f24).to_numpy(dtype=np.float32)
    df_gs = df[["grid_id"]].merge(gs[["grid_id", "clim_grid_fresh_share_tr"]], on="grid_id", how="left")
    df["clim_grid_fresh_share_tr"] = df_gs["clim_grid_fresh_share_tr"].fillna(gl_fresh_share).to_numpy(dtype=np.float32)

    # 4. Human calendar & wave interactions
    dow = pd.to_datetime(df["issue_date"]).dt.dayofweek.to_numpy(dtype=np.float32)
    df["sin_dow"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    df["cos_dow"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    df["is_weekend"] = (dow >= 5).astype(np.float32)

    log_eco_f1 = np.log1p(np.maximum(df["eco_fire_1d"].to_numpy(dtype=np.float32), 0.0))
    df["fresh_clim_x_vpd_anom"] = (
        df["clim_fresh24_tr"].to_numpy(dtype=np.float32) * np.maximum(df["vpd_anom_z"].to_numpy(dtype=np.float32), -2.0)
    ).astype(np.float32)
    df["fresh_clim_x_eco_wave"] = (df["clim_fresh24_tr"].to_numpy(dtype=np.float32) * log_eco_f1).astype(np.float32)
    df["eco_wave_x_fwi"] = (log_eco_f1 * np.tanh(df["fwi"].to_numpy(dtype=np.float32) / 10.0)).astype(np.float32)
    df["eco_wave_x_fuel"] = (log_eco_f1 * df["fuel_prob_mean"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["nb5x5_x_vpd"] = (
        np.log1p(np.maximum(df["nb5x5_fire_3d"].to_numpy(dtype=np.float32), 0.0))
        * df["vpd_max_kpa"].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    return [
        "nb5x5_fire_1d", "nb5x5_fire_3d", "nb5x5_fire_7d", "nb5x5_frp_sum_3d",
        "nb5x5_vpd_mean", "nb5x5_fwi_mean", "nb5x5_rain_sum_7d_mean", "fwi_minus_nb5x5", "nb5x5_fire_share_of_7d",
        "nb7x7_fire_1d", "nb7x7_fire_3d", "nb7x7_active_cells_1d",
        "eco_fire_1d", "eco_fire_3d", "eco_fire_7d", "eco_active_cells_1d", "eco_frp_sum_1d", "eco_fire_wave_ratio",
        "eco_fwi_mean", "eco_vpd_mean", "eco_rain_7d_mean",
        "vn_fire_1d", "vn_active_cells_1d",
        "clim_eco_fresh24_tr", "clim_fresh24_tr", "clim_fresh48_tr", "clim_fresh72_tr", "clim_grid_fresh_share_tr",
        "sin_dow", "cos_dow", "is_weekend",
        "fresh_clim_x_vpd_anom", "fresh_clim_x_eco_wave", "eco_wave_x_fwi", "eco_wave_x_fuel", "nb5x5_x_vpd",
    ]


def main() -> None:
    t0 = time.time()
    print(f"[v3 FE] Loading {IN_V2_PATH} ...")
    df = pd.read_parquet(IN_V2_PATH)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    orig_cols = set(df.columns)
    orig_len = len(df)
    assert orig_len == 2_498_260, f"Unexpected v2 length: {orig_len}"

    new_cols = add_v3_features_inplace(df, train_end_date="2022-12-31")

    # Add Train-only WorldCover grid fire profile
    wc_df = load_train_only_grid_wc_profile(set(df["grid_id"].unique()), train_end_year=2022)
    wc_m = df[["grid_id"]].merge(wc_df, on="grid_id", how="left")
    for c in ("grid_tr_wc_tree_ratio", "grid_tr_wc_grass_ratio", "grid_tr_wc_nonforest_ratio"):
        fb = float(wc_df[c].mean())
        df[c] = wc_m[c].fillna(fb).to_numpy(dtype=np.float32)
        new_cols.append(c)

    # Sanity checks: zero nulls, zero infs, exact order preserved
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    total_nulls = int(df.isna().sum().sum())
    total_infs = int(np.isinf(df[num_cols].to_numpy(dtype=np.float64)).sum())
    assert total_nulls == 0, f"Nulls found: {total_nulls}"
    assert total_infs == 0, f"Infs found: {total_infs}"
    assert len(df) == orig_len

    # Quick diagnostic on Test 2025-2026 Fresh Ignitions correlations
    fresh_te = df.loc[(df["year"] >= 2025) & (df["fire_self_3d"] == 0)]
    fresh_corrs = {
        c: round(float(fresh_te[c].corr(fresh_te["target_fire_24h"])), 4)
        for c in ["eco_fire_1d", "eco_fire_3d", "eco_active_cells_1d", "nb5x5_fire_1d", "nb7x7_fire_1d", "clim_fresh24_tr", "fresh_clim_x_eco_wave", "eco_wave_x_fwi", "vn_fire_1d", "grid_tr_wc_nonforest_ratio"]
    }
    print(f"[v3 FE] Test 2025-2026 Fresh Ignitions corr(feature, target_24h): {fresh_corrs}")

    df.to_parquet(OUT_V3_PATH, index=False)
    gc.collect()

    summary = {
        "version": "stage04_v3_macro_spatial_fresh",
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "new_v3_features_count": len(new_cols),
        "new_v3_features": new_cols,
        "base_v2_columns": len(orig_cols),
        "total_nulls": total_nulls,
        "total_infs": total_infs,
        "test_fresh_corr_target_24h": fresh_corrs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v3 FE] Saved {len(df):,} x {len(df.columns)} (+{len(new_cols)} features) -> {OUT_V3_PATH} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
