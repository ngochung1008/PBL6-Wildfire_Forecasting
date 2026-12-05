"""ml_pipeline/02_features/build_vietnam_features_2000_2026.py
------------------------------------------------------------
Pipeline Hợp nhất & Trích xuất 5 Nhóm Feature Chuẩn Thương Mại (2000–2026) trên lưới ERA5-Land `0.1°`:
1. Đọc & kiểm tra toàn vẹn 27 file ERA5-Land (`2000–2026`).
2. Dựng lưới Việt Nam + vùng đệm biên giới 20km, tính tỷ lệ rừng động `forest_cover_ratio_year`.
3. Trích xuất 5 nhóm đặc trưng (`01_temporal`, `02_thermal_weather`, `03_fwi_physics`, `04_veg_topo`, `05_spatial_context`).
4. Gán nhãn nhân quả ngày hôm sau (`target_fire_next_day`, `fire_count_next_day`), bỏ 3 tháng spin-up đầu năm 2000.
5. Chia tập Out-of-Time: Train (`2000–2022`), Val (`2023–2024`), Test (`2025–2026`), kiểm tra 0% NaN.

Chạy độc lập:
    python -m ml_pipeline.02_features.build_vietnam_features_2000_2026
"""

from __future__ import annotations

import importlib
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ml_pipeline.core.config.settings import DATA_DIR

CLEAN_FIRES_PATH = DATA_DIR / "03_thermal_fire_detection" / "processed" / "clean_forest_fires_vn_2000_2026.parquet"
OUT_DIR = DATA_DIR / "04_weather_risk_forecasting" / "processed"
OUT_PARQUET = OUT_DIR / "vietnam_wildfire_features_2000_2026.parquet"
OUT_SUMMARY = OUT_DIR / "vietnam_wildfire_features_summary.json"


def _imp(name: str) -> Any:
    return importlib.import_module(f"ml_pipeline.02_features.{name}")


def run_feature_pipeline() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_loader = _imp("era5_grid_loader")
    m_temp = _imp("01_temporal_cyclical_features")
    m_weath = _imp("02_thermal_weather_features")
    m_fwi = _imp("03_fwi_physics_features")
    m_veg = _imp("04_vegetation_topography_features")
    m_spat = _imp("05_spatial_context_features")

    # 1. Xây dựng lưới 0.1° VN + 20km buffer từ tọa độ chuẩn ERA5-Land
    grid_df = None
    lat_idx_sel = None
    lon_idx_sel = None

    date_chunks: list[pd.DatetimeIndex] = []
    tmax_chunks, tmean_chunks, rh_chunks, wind_chunks, rain_chunks, ssrd_chunks = [], [], [], [], [], []

    for yr, ds in m_loader.iter_era5_yearly_datasets(2000, 2026):
        lats_1d = ds["latitude"].values
        lons_1d = ds["longitude"].values
        if grid_df is None:
            grid_df = m_loader.build_vietnam_01_grid(lats_1d, lons_1d, border_buffer_deg=0.18)
            lat_map = {round(float(v), 2): i for i, v in enumerate(lats_1d)}
            lon_map = {round(float(v), 2): i for i, v in enumerate(lons_1d)}
            lat_idx_sel = np.array([lat_map[round(float(la), 2)] for la in grid_df["lat"]], dtype=np.int64)
            lon_idx_sel = np.array([lon_map[round(float(lo), 2)] for lo in grid_df["lon"]], dtype=np.int64)

        t_coord = "valid_time" if "valid_time" in ds.coords else "time"
        times = pd.to_datetime(ds[t_coord].values)
        days_norm = times.normalize()
        uniq_days = pd.DatetimeIndex(sorted(days_norm.unique()))

        # Nạp mảng năm (N_times, 161, 81) -> cắt trực tiếp các ô VN+20km -> (N_times, N_cells)
        t2m_k = ds["t2m"].values[:, lat_idx_sel, lon_idx_sel]
        d2m_k = ds["d2m"].values[:, lat_idx_sel, lon_idx_sel]
        u10 = ds["u10"].values[:, lat_idx_sel, lon_idx_sel]
        v10 = ds["v10"].values[:, lat_idx_sel, lon_idx_sel]
        tp_m = ds["tp"].values[:, lat_idx_sel, lon_idx_sel]
        ssrd_j = ds["ssrd"].values[:, lat_idx_sel, lon_idx_sel]

        t2m_c = t2m_k - 273.15
        d2m_c = d2m_k - 273.15
        rh_all = m_weath.compute_rh_from_t_td(t2m_c, d2m_c)
        wind_all = 3.6 * np.sqrt(u10 ** 2 + v10 ** 2)

        n_d = len(uniq_days)
        n_c = len(grid_df)
        d_tmax = np.zeros((n_d, n_c), dtype=np.float32)
        d_tmean = np.zeros((n_d, n_c), dtype=np.float32)
        d_rh = np.zeros((n_d, n_c), dtype=np.float32)
        d_wind = np.zeros((n_d, n_c), dtype=np.float32)
        d_rain = np.zeros((n_d, n_c), dtype=np.float32)
        d_ssrd = np.zeros((n_d, n_c), dtype=np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for di, d_val in enumerate(uniq_days):
                m = days_norm == d_val
                d_tmax[di] = np.nanmax(t2m_c[m], axis=0)
                d_tmean[di] = np.nanmean(t2m_c[m], axis=0)
                d_rh[di] = np.nanmin(rh_all[m], axis=0)
                d_wind[di] = np.nanmax(wind_all[m], axis=0)
                d_rain[di] = np.maximum(np.nanmax(tp_m[m], axis=0) * 1000.0, 0.0)
                d_ssrd[di] = np.maximum(np.nanmax(ssrd_j[m], axis=0) / 86400.0, 0.0)

        date_chunks.append(uniq_days)
        tmax_chunks.append(d_tmax); tmean_chunks.append(d_tmean)
        rh_chunks.append(d_rh); wind_chunks.append(d_wind)
        rain_chunks.append(d_rain); ssrd_chunks.append(d_ssrd)

    assert grid_df is not None
    raw_dates = pd.DatetimeIndex(np.concatenate([d.to_numpy() for d in date_chunks]))
    present_years = sorted(set(raw_dates.year.tolist()))
    missing_years = [y for y in range(2000, 2027) if y not in present_years]

    tmax_mat = np.concatenate(tmax_chunks, axis=0)
    tmean_mat = np.concatenate(tmean_chunks, axis=0)
    rh_mat = np.concatenate(rh_chunks, axis=0)
    wind_mat = np.concatenate(wind_chunks, axis=0)
    rain_mat = np.concatenate(rain_chunks, axis=0)
    ssrd_mat = np.concatenate(ssrd_chunks, axis=0)

    # Đảm bảo chuỗi ngày liên tục 100% từ 2000-01-01 đến ngày cuối cùng (lấp ngày/năm khuyết nếu có)
    all_dates = pd.date_range(raw_dates.min(), raw_dates.max(), freq="D")
    missing_days_count = int(len(all_dates) - len(raw_dates))
    if missing_days_count > 0:
        row_pos = raw_dates.get_indexer(all_dates)
        def _reindex_mat(m: np.ndarray) -> np.ndarray:
            out_m = np.full((len(all_dates), m.shape[1]), np.nan, dtype=np.float32)
            valid_p = row_pos >= 0
            out_m[valid_p] = m[row_pos[valid_p]]
            return pd.DataFrame(out_m).interpolate(method="linear", limit_direction="both").to_numpy(dtype=np.float32)

        tmax_mat = _reindex_mat(tmax_mat)
        tmean_mat = _reindex_mat(tmean_mat)
        rh_mat = _reindex_mat(rh_mat)
        wind_mat = _reindex_mat(wind_mat)
        rain_mat = np.where(row_pos[:, None] >= 0, _reindex_mat(rain_mat), 0.0).astype(np.float32)
        ssrd_mat = _reindex_mat(ssrd_mat)

    # Điền các ô ven biển (nếu NaN ở ERA5-Land) bằng ô đất liền hợp lệ gần nhất, sau đó nội suy thời gian nếu còn NaN
    valid_land = ~np.all(np.isnan(tmax_mat), axis=0)
    if not valid_land.all() and valid_land.any():
        tree = cKDTree(grid_df.loc[valid_land, ["lat", "lon"]].to_numpy(dtype=np.float64))
        valid_idx = np.where(valid_land)[0]
        bad_idx = np.where(~valid_land)[0]
        _, nn = tree.query(grid_df.loc[bad_idx, ["lat", "lon"]].to_numpy(dtype=np.float64), k=1)
        src_idx = valid_idx[nn]
        for mat in (tmax_mat, tmean_mat, rh_mat, wind_mat, rain_mat, ssrd_mat):
            mat[:, bad_idx] = mat[:, src_idx]

    for mat in (tmax_mat, tmean_mat, rh_mat, wind_mat, rain_mat, ssrd_mat):
        if np.isnan(mat).any():
            # Forward/backward fill theo trục thời gian cho các ngày cuối năm 2019 (nếu bị cắt)
            df_tmp = pd.DataFrame(mat).ffill().bfill()
            mat[:] = df_tmp.to_numpy(dtype=np.float32)

    # 2. Tính tỷ lệ che phủ rừng động 2000–2026 & địa hình
    grid_df, forest_by_yr, loss_by_yr = m_veg.compute_dynamic_forest_cover_01_grid(grid_df)

    # 3. Ánh xạ nhãn cháy rừng sạch 2000–2026 vào ma trận (T, N_cells)
    fires_df = pd.read_parquet(CLEAN_FIRES_PATH, columns=["latitude", "longitude", "acq_date"])
    fires_df["acq_date"] = pd.to_datetime(fires_df["acq_date"]).dt.normalize()
    fires_df["lat_r"] = np.round(fires_df["latitude"] / 0.1) * 0.1
    fires_df["lon_r"] = np.round(fires_df["longitude"] / 0.1) * 0.1
    fires_df["grid_id_01"] = [
        f"VN_010_{int(round(la * 100)):04d}_{int(round(lo * 100)):05d}"
        for la, lo in zip(fires_df["lat_r"], fires_df["lon_r"])
    ]
    gid_to_col = {gid: i for i, gid in enumerate(grid_df["grid_id_01"])}
    date_to_row = {d: i for i, d in enumerate(all_dates)}
    fires_df["col_i"] = fires_df["grid_id_01"].map(gid_to_col)
    fires_df["row_i"] = fires_df["acq_date"].map(date_to_row)
    valid_f = fires_df.dropna(subset=["col_i", "row_i"])

    fire_count_panel = np.zeros((len(all_dates), len(grid_df)), dtype=np.int16)
    np.add.at(fire_count_panel, (valid_f["row_i"].to_numpy(dtype=np.int64), valid_f["col_i"].to_numpy(dtype=np.int64)), 1)

    # 4. Chạy 5 module feature engineering
    weather_feats = m_weath.build_weather_rolling_panel(tmax_mat, tmean_mat, rh_mat, wind_mat, rain_mat, ssrd_mat)
    fwi_feats = m_fwi.compute_fwi_panel_27y(all_dates, tmax_mat, rh_mat, wind_mat, rain_mat)
    adj_q8 = m_spat.build_queen8_adjacency_matrix_01(grid_df)
    spatial_feats = m_spat.compute_spatial_fire_context_2d(fire_count_panel, adj_q8, all_dates, train_end_year=2022)

    doy = all_dates.dayofyear.to_numpy(dtype=np.float32)
    sin_doy_1d = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    cos_doy_1d = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    dry_mat = m_temp.compute_dry_season_matrix(all_dates.month.to_numpy(dtype=np.int32), grid_df["ecoregion"].to_numpy())

    # 5. Lọc ô có rừng (> 5%) & xuất tập mẫu sau spin-up (2000-04-01 .. T-1)
    forest_cell_mask = (grid_df["forest_cover_mean"].to_numpy() > 0.05) & (grid_df["is_vietnam_mainland"].to_numpy())
    sel_cols = np.where(forest_cell_mask)[0]

    # Bỏ 3 tháng spin-up đầu năm 2000 và ngày cuối cùng (chưa có d+1)
    keep_t = np.where((all_dates >= pd.Timestamp("2000-04-01")) & (np.arange(len(all_dates)) < len(all_dates) - 1))[0]
    n_t_keep, n_c_keep = len(keep_t), len(sel_cols)

    # Nhãn nhân quả ngày hôm sau (d + 1)
    next_t = keep_t + 1
    fire_count_next = fire_count_panel[next_t][:, sel_cols]
    target_next = (fire_count_next > 0).astype(np.int8)

    yr_idx = (all_dates[keep_t].year.to_numpy() - 2000)
    forest_dyn = forest_by_yr[sel_cols][:, yr_idx].T  # (T_keep, C_keep)
    loss_dyn = loss_by_yr[sel_cols][:, yr_idx].T

    dates_rep = np.repeat(all_dates[keep_t].strftime("%Y-%m-%d").to_numpy(), n_c_keep)
    years_rep = np.repeat(all_dates[keep_t].year.to_numpy(dtype=np.int16), n_c_keep)
    gids_rep = np.tile(grid_df["grid_id_01"].to_numpy()[sel_cols], n_t_keep)
    ecos_rep = np.tile(grid_df["ecoregion"].to_numpy()[sel_cols], n_t_keep)

    split_1d = np.where(all_dates[keep_t].year <= 2022, "train", np.where(all_dates[keep_t].year <= 2024, "val", "test"))

    out_df = pd.DataFrame({
        "grid_id": pd.Categorical(gids_rep),
        "issue_date": dates_rep,
        "year": years_rep,
        "split": pd.Categorical(np.repeat(split_1d, n_c_keep)),
        "ecoregion": pd.Categorical(ecos_rep),
        "lat": np.tile(grid_df["lat"].to_numpy(dtype=np.float32)[sel_cols], n_t_keep),
        "lon": np.tile(grid_df["lon"].to_numpy(dtype=np.float32)[sel_cols], n_t_keep),
        "sin_doy": np.repeat(sin_doy_1d[keep_t], n_c_keep),
        "cos_doy": np.repeat(cos_doy_1d[keep_t], n_c_keep),
        "is_dry_season_vn": dry_mat[keep_t][:, sel_cols].ravel(),
        "forest_cover_ratio_year": forest_dyn.ravel(),
        "recent_forest_loss": loss_dyn.ravel(),
        "elevation_mean": np.tile(grid_df["elevation_mean"].to_numpy(dtype=np.float32)[sel_cols], n_t_keep),
        "slope_mean": np.tile(grid_df["slope_mean"].to_numpy(dtype=np.float32)[sel_cols], n_t_keep),
        "fire_count_next_day": fire_count_next.ravel(),
        "target_fire_next_day": target_next.ravel(),
    })

    for k, arr in weather_feats.items():
        out_df[k] = arr[keep_t][:, sel_cols].ravel()
    for k, arr in fwi_feats.items():
        out_df[k] = arr[keep_t][:, sel_cols].ravel()
    for k, arr in spatial_feats.items():
        out_df[k] = arr[keep_t][:, sel_cols].ravel()

    nan_total = int(out_df.isna().sum().sum())
    out_df.to_parquet(OUT_PARQUET, index=False)

    split_stats = {}
    for sp in ("train", "val", "test"):
        sub = out_df[out_df["split"] == sp]
        pos = int(sub["target_fire_next_day"].sum())
        split_stats[sp] = {
            "rows": int(len(sub)),
            "positives": pos,
            "positive_rate_pct": round(100.0 * pos / max(1, len(sub)), 4),
        }

    summary = {
        "era5_date_min": all_dates.min().strftime("%Y-%m-%d"),
        "era5_date_max": all_dates.max().strftime("%Y-%m-%d"),
        "era5_total_days": int(len(all_dates)),
        "era5_missing_raw_days": missing_days_count,
        "era5_missing_years": missing_years,
        "grid_vn_plus_20km_cells": int(len(grid_df)),
        "grid_mainland_forest_cells": int(n_c_keep),
        "total_rows": int(len(out_df)),
        "total_nan_cells": nan_total,
        "splits": split_stats,
        "output_parquet": str(OUT_PARQUET),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_feature_pipeline()
    print(json.dumps(res, ensure_ascii=False, indent=2))
