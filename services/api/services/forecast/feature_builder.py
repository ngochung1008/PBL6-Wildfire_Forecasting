"""services/api/services/forecast/feature_builder.py
---------------------------------------------------
Trích xuất vector 78 đặc trưng đồng bộ 100% với `weather_forecaster_prod.joblib`
từ `fusion_oot_dataset_2023_2026.parquet`, chuỗi 14 ngày (`window_df`), và climatology 460 ô,
kèm mật độ rừng Model 1 và đặc trưng dị thường nhiệt cho Model 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from services.api.core.model_registry import MultiModalBundle
from services.api.services.forecast.data_loader import get_weather_climatology
from services.api.services.forecast.geo_utils import GridSpatialIndex


@dataclass
class DailyFeaturePack:
    """Bộ ma trận đặc trưng Multi-Modal và dữ liệu thô đi kèm tại `issue_date`."""

    issue_date: pd.Timestamp
    today_df: pd.DataFrame
    weather_X: pd.DataFrame
    feature_matrix: np.ndarray  # (460, 78) float32
    forest_density: np.ndarray  # (460,) float32
    window_df: pd.DataFrame


def _compute_lag_deltas_from_window(
    window_df: pd.DataFrame,
    today_df: pd.DataFrame,
    issue_date: pd.Timestamp,
    grid_ids: list[str],
    spatial_index: GridSpatialIndex,
) -> Dict[str, np.ndarray]:
    """Tính các biến động học 1d/3d/7d nhân quả từ cửa sổ 14 ngày gần nhất."""
    n_cells = len(grid_ids)
    out: Dict[str, np.ndarray] = {}

    if window_df.empty:
        for k in ("delta_t2m_3d", "delta_rh_3d", "fwi_trend_3d", "fire_self_1d", "fire_self_3d", "fire_self_7d"):
            out[k] = np.zeros(n_cells, dtype=np.float32)
        for k in ("neighbor_fire_1d", "neighbor_fire_3d", "neighbor_fire_7d"):
            out[k] = np.zeros(n_cells, dtype=np.float32)
        return out

    past_df = window_df[window_df["date"] < issue_date].copy()
    d_3 = issue_date - pd.Timedelta(days=3)
    d_1 = issue_date - pd.Timedelta(days=1)
    d_7 = issue_date - pd.Timedelta(days=7)

    # 1. Delta 3 ngày cho t2m_max, rh_min, fwi
    ref_3d = past_df[past_df["date"] <= d_3].sort_values("date").groupby("grid_id").last()
    for src_col, dst_col in (("t2m_max", "delta_t2m_3d"), ("rh_min", "delta_rh_3d"), ("fwi", "fwi_trend_3d")):
        if src_col in today_df.columns and src_col in ref_3d.columns:
            now_v = pd.to_numeric(today_df[src_col], errors="coerce").to_numpy(dtype=np.float32)
            prev_v = pd.to_numeric(today_df["grid_id"].map(ref_3d[src_col]), errors="coerce").to_numpy(dtype=np.float32)
            diff = np.where(np.isfinite(now_v) & np.isfinite(prev_v), now_v - prev_v, 0.0)
            out[dst_col] = diff.astype(np.float32)
        else:
            out[dst_col] = np.zeros(n_cells, dtype=np.float32)

    # 2. Quán tính cháy tự thân 1d, 3d, 7d (chỉ từ quá khứ < issue_date)
    hs_col = "hotspot_count" if "hotspot_count" in past_df.columns else None
    if hs_col is not None and not past_df.empty:
        past_df["_hs"] = pd.to_numeric(past_df[hs_col], errors="coerce").fillna(0.0).astype(np.float32)
        s1 = past_df[past_df["date"] == d_1].groupby("grid_id")["_hs"].sum()
        s3 = past_df[past_df["date"] >= d_3].groupby("grid_id")["_hs"].sum()
        s7 = past_df[past_df["date"] >= d_7].groupby("grid_id")["_hs"].sum()
        f1 = pd.Series(grid_ids).map(s1).fillna(0.0).to_numpy(dtype=np.float32)
        f3 = pd.Series(grid_ids).map(s3).fillna(0.0).to_numpy(dtype=np.float32)
        f7 = pd.Series(grid_ids).map(s7).fillna(0.0).to_numpy(dtype=np.float32)
    else:
        f3 = (
            pd.to_numeric(today_df.get("fire_momentum_3d_vs_30d", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            * (pd.to_numeric(today_df.get("fire_prev_30d", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) + 1.0)
        ).astype(np.float32)
        f1 = np.where(pd.to_numeric(today_df.get("persistence_24h", 0.0), errors="coerce").fillna(0.0) > 0, np.maximum(1.0, f3 / 2.0), 0.0).astype(np.float32)
        f7 = np.maximum(f3, pd.to_numeric(today_df.get("fire_prev_30d", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) * 0.35).astype(np.float32)

    out["fire_self_1d"] = f1
    out["fire_self_3d"] = f3
    out["fire_self_7d"] = f7

    # 3. Lan truyền lân cận Queen-8 (3x3) bằng nhân ma trận 460x460
    adj = spatial_index.adj_q8
    out["neighbor_fire_1d"] = (adj @ f1).astype(np.float32)
    out["neighbor_fire_3d"] = (adj @ f3).astype(np.float32)
    out["neighbor_fire_7d"] = (adj @ f7).astype(np.float32)
    return out


def build_weather_feature_matrix_78(
    today_df: pd.DataFrame,
    window_df: pd.DataFrame,
    issue_date: pd.Timestamp,
    bundle: MultiModalBundle,
    spatial_index: GridSpatialIndex,
) -> pd.DataFrame:
    """Xây dựng ma trận 78 cột chuẩn khớp 100% với `weather_forecaster_prod.joblib`."""
    work = today_df.copy()
    grid_ids = list(spatial_index.grid_ids)
    n_cells = len(work)

    def _num(col: str, default: float | np.ndarray = 0.0) -> np.ndarray:
        fill_arr = (
            np.asarray(default, dtype=np.float32)
            if isinstance(default, np.ndarray)
            else np.full(n_cells, float(default), dtype=np.float32)
        )
        if col in work.columns:
            arr = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float32)
            return np.where(np.isfinite(arr), arr, fill_arr).astype(np.float32)
        return fill_arr

    # Thời gian & mùa vụ
    doy = float(issue_date.dayofyear)
    month_val = int(issue_date.month)
    if "month" not in work.columns or work["month"].isna().any():
        work["month"] = np.int32(month_val)
    work["sin_doy"] = np.float32(np.sin(2.0 * np.pi * doy / 365.25))
    work["cos_doy"] = np.float32(np.cos(2.0 * np.pi * doy / 365.25))

    # Ghép static_cells_df (population, population_log, road_dist_km) nếu thiếu
    if bundle.static_cells_df is not None and not bundle.static_cells_df.empty:
        s_cols = [c for c in ("population", "population_log", "road_dist_km") if c in bundle.static_cells_df.columns]
        if s_cols:
            s_lut = bundle.static_cells_df[["grid_id", *s_cols]].drop_duplicates("grid_id").set_index("grid_id")
            for c in s_cols:
                mapped = work["grid_id"].map(s_lut[c])
                if c not in work.columns:
                    work[c] = mapped
                else:
                    work[c] = pd.to_numeric(work[c], errors="coerce").fillna(mapped)

    if "population" not in work.columns or work["population"].isna().all():
        work["population"] = np.expm1(np.clip(_num("population_log", 0.0), 0.0, 15.0)).astype(np.float32)

    # Ghép climatology 460x12 (elevation_mean, slope_mean, seasonal_fire_climatology, is_dry_season_vn, ...)
    clim_df = get_weather_climatology()
    if clim_df is not None and not clim_df.empty:
        c_sub = clim_df[clim_df["month"] == month_val].drop_duplicates("grid_id").set_index("grid_id")
        for c in (
            "is_dry_season_vn",
            "elevation_mean",
            "slope_mean",
            "forest_cover_ratio_year",
            "recent_forest_loss",
            "seasonal_fire_climatology",
            "ssrd_wm2",
        ):
            if c in c_sub.columns:
                mapped = work["grid_id"].map(c_sub[c])
                if c not in work.columns:
                    work[c] = mapped
                else:
                    work[c] = pd.to_numeric(work[c], errors="coerce").fillna(mapped)

    # Fallback cho các cột climatology/tĩnh nếu chưa có
    if "is_dry_season_vn" not in work.columns or work["is_dry_season_vn"].isna().any():
        work["is_dry_season_vn"] = np.float32(1.0 if month_val in (12, 1, 2, 3, 4) else 0.0)
    if "ssrd_wm2" not in work.columns or work["ssrd_wm2"].isna().any():
        cloud_obs = _num("cloud_obscured", 0.0)
        dswrf_est = _num("dswrf", 0.0)
        fallback_ssrd = np.where(dswrf_est > 0, dswrf_est, np.where(cloud_obs > 0.5, 95.0, 215.0))
        work["ssrd_wm2"] = pd.to_numeric(work.get("ssrd_wm2"), errors="coerce").fillna(pd.Series(fallback_ssrd, index=work.index)).astype(np.float32)

    # Alias trực tiếp từ OOT
    if "fuel_prob_mean" not in work.columns:
        work["fuel_prob_mean"] = _num("forest_prob", _num("fuel_ratio", 0.5).mean())
    if "forest_cover_ratio_year" not in work.columns or work["forest_cover_ratio_year"].isna().any():
        work["forest_cover_ratio_year"] = pd.to_numeric(work.get("forest_cover_ratio_year"), errors="coerce").fillna(pd.Series(_num("forest_ratio", 0.5), index=work.index))
    if "recent_forest_loss" not in work.columns:
        work["recent_forest_loss"] = np.float32(0.005)
    if "t2m_mean" not in work.columns:
        work["t2m_mean"] = (_num("t2m_max", 28.0) - 4.0).astype(np.float32)
    if "rain_7d" not in work.columns:
        work["rain_7d"] = _num("rain_sum_7d", _num("rain_3d", 0.0) * 1.5)
    if "rain_14d" not in work.columns:
        work["rain_14d"] = _num("rain_sum_14d", _num("rain_7d", 0.0) * 1.8)
    if "rain_30d" not in work.columns:
        work["rain_30d"] = _num("rain_sum_30d", _num("rain_14d", 0.0) * 2.0)
    if "rain_sum_7d" not in work.columns:
        work["rain_sum_7d"] = _num("rain_7d", 0.0)
    if "rain_sum_14d" not in work.columns:
        work["rain_sum_14d"] = _num("rain_14d", 0.0)
    if "rain_sum_30d" not in work.columns:
        work["rain_sum_30d"] = _num("rain_30d", 0.0)
    if "aridity_index" not in work.columns:
        work["aridity_index"] = (np.maximum(_num("t2m_max", 28.0), 5.0) / np.maximum(_num("rain_sum_30d", 30.0) + 1.0, 1.0)).astype(np.float32)
    if "vpd_max_kpa" not in work.columns:
        t_m = np.clip(_num("t2m_max", 28.0), -10.0, 50.0)
        rh_m = np.clip(_num("rh_min", 65.0), 1.0, 100.0)
        es = 0.6108 * np.exp((17.27 * t_m) / (t_m + 237.3))
        work["vpd_max_kpa"] = np.clip(es * (1.0 - rh_m / 100.0), 0.0, 10.0).astype(np.float32)
    if "vpd_mean_7d" not in work.columns:
        work["vpd_mean_7d"] = _num("vpd_max_kpa", 1.0) * 0.85
    if "vpd_max_7d" not in work.columns:
        work["vpd_max_7d"] = _num("vpd_max_kpa", 1.0)
    if "vpd_x_fuel" not in work.columns:
        work["vpd_x_fuel"] = _num("vpd_max_kpa", 1.0) * _num("fuel_ratio", 0.5)
    if "fwi_x_fuel" not in work.columns:
        work["fwi_x_fuel"] = _num("fwi", 5.0) * _num("fuel_ratio", 0.5)
    if "vpd_x_dry_days" not in work.columns:
        work["vpd_x_dry_days"] = _num("vpd_max_kpa", 1.0) * np.log1p(np.maximum(_num("consecutive_dry_days", 0.0), 0.0))

    # Các chỉ số động học 1d/3d/7d từ cửa sổ 14 ngày
    dyn = _compute_lag_deltas_from_window(window_df, work, issue_date, grid_ids, spatial_index)
    for k, arr in dyn.items():
        if k not in work.columns or work[k].isna().any():
            work[k] = arr

    if "neighbor_3x3_fire_lag1_3d" not in work.columns:
        work["neighbor_3x3_fire_lag1_3d"] = dyn["neighbor_fire_3d"]
    if "neighbor_3x3_fire_lag1_7d" not in work.columns:
        work["neighbor_3x3_fire_lag1_7d"] = dyn["neighbor_fire_7d"]
    if "cloud_obscured" not in work.columns:
        work["cloud_obscured"] = (
            (_num("rh_min", 65.0) > 82.0) | (_num("rain_mm", 0.0) > 5.0) | (_num("ssrd_wm2", 200.0) < 110.0)
        ).astype(np.float32)

    eco_map = bundle.weather_model.ecoregion_map
    eco_series = work["ecoregion"].astype(str) if "ecoregion" in work.columns else pd.Series("other", index=work.index)
    work["ecoregion_id"] = eco_series.map(eco_map).fillna(-1).astype(np.float32)

    X = pd.DataFrame(index=work.index)
    for col in bundle.weather_feature_cols:
        if col in work.columns:
            X[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0).astype(np.float32)
        else:
            X[col] = np.float32(0.0)
    return X


def build_daily_feature_pack(
    df: pd.DataFrame,
    issue_date: pd.Timestamp,
    bundle: MultiModalBundle,
    spatial_index: GridSpatialIndex,
) -> DailyFeaturePack:
    """Cắt cửa sổ `<= issue_date` gồm 14 ngày và dựng ma trận 78 đặc trưng cho 460 ô lưới."""
    hist_df = df[df["date"] <= issue_date]
    unique_dates = pd.DatetimeIndex(sorted(hist_df["date"].unique()))[-14:]
    window_df = hist_df[hist_df["date"].isin(unique_dates)].copy()

    grid_ids = list(spatial_index.grid_ids)
    day_slice = hist_df[hist_df["date"] == issue_date].copy()
    today_df = (
        pd.DataFrame({"grid_id": grid_ids})
        .merge(day_slice.drop_duplicates("grid_id"), on="grid_id", how="left")
    )
    today_df["date"] = issue_date
    today_df["issue_date"] = issue_date.strftime("%Y-%m-%d")

    lat_map = {c.grid_id: c.lat_center for c in spatial_index.cells}
    lon_map = {c.grid_id: c.lon_center for c in spatial_index.cells}
    today_df["lat_center"] = pd.to_numeric(today_df.get("lat_center"), errors="coerce").fillna(
        today_df["grid_id"].map(lat_map)
    )
    today_df["lon_center"] = pd.to_numeric(today_df.get("lon_center"), errors="coerce").fillna(
        today_df["grid_id"].map(lon_map)
    )
    if "grid_lat" not in today_df.columns:
        today_df["grid_lat"] = today_df["lat_center"]
    else:
        today_df["grid_lat"] = pd.to_numeric(today_df["grid_lat"], errors="coerce").fillna(today_df["lat_center"])
    if "grid_lon" not in today_df.columns:
        today_df["grid_lon"] = today_df["lon_center"]
    else:
        today_df["grid_lon"] = pd.to_numeric(today_df["grid_lon"], errors="coerce").fillna(today_df["lon_center"])

    forest_density = np.array(
        [bundle.forest_mask_map.get(c.grid_id, float(c.forest_ratio)) for c in spatial_index.cells],
        dtype=np.float32,
    )
    if "forest_prob" not in today_df.columns:
        today_df["forest_prob"] = forest_density
    else:
        today_df["forest_prob"] = pd.to_numeric(today_df["forest_prob"], errors="coerce").fillna(
            pd.Series(forest_density, index=today_df.index)
        ).astype(np.float32)

    weather_X = build_weather_feature_matrix_78(today_df, window_df, issue_date, bundle, spatial_index)
    feature_matrix = weather_X.to_numpy(dtype=np.float32)

    return DailyFeaturePack(
        issue_date=issue_date,
        today_df=today_df,
        weather_X=weather_X,
        feature_matrix=feature_matrix,
        forest_density=forest_density,
        window_df=window_df,
    )
