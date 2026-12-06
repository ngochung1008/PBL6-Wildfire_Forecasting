"""services/api/services/forecast/feature_builder.py
---------------------------------------------------
Trích xuất đồng thời cho toàn bộ 2.793 ô lưới chuẩn Quốc gia `0.10°`:
1. Ma trận 87 đặc trưng dạng bảng đồng bộ 100% với `weather_forecaster_010_prod.joblib`.
2. Tensor chuỗi 14 ngày `(2793, seq_len=14, n_features=48)` với đệm biên nhân quả (`edge-replicate left pad`)
   đồng bộ 100% với mô hình PyTorch `weather_temporal_dl_010.pt` (`1D-CNN + BiGRU + Temporal Attention`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from services.api.core.model_registry import MultiModalBundle
from services.api.services.forecast.data_loader import get_weather_climatology
from services.api.services.forecast.geo_utils import GridSpatialIndex


@dataclass
class DailyFeaturePack:
    """Bộ ma trận đặc trưng Multi-Modal `0.10°` và tensor chuỗi 14 ngày tại `issue_date`."""

    issue_date: pd.Timestamp
    today_df: pd.DataFrame
    weather_X: pd.DataFrame
    feature_matrix: np.ndarray  # (2793, 87) float32
    dl_seq_tensor: Optional[np.ndarray]  # (2793, 14, 48) float32
    forest_density: np.ndarray  # (2793,) float32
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
        for k in (
            "delta_t2m_3d",
            "delta_rh_3d",
            "fwi_trend_3d",
            "fire_self_1d",
            "fire_self_3d",
            "fire_self_7d",
            "neighbor_fire_1d",
            "neighbor_fire_3d",
            "neighbor_fire_7d",
        ):
            out[k] = np.zeros(n_cells, dtype=np.float32)
        return out

    past_df = window_df[window_df["date"] < issue_date].copy()
    d_1 = issue_date - pd.Timedelta(days=1)
    d_3 = issue_date - pd.Timedelta(days=3)
    d_7 = issue_date - pd.Timedelta(days=7)

    ref_3d = past_df[past_df["date"] <= d_3].sort_values("date").groupby("grid_id").last() if not past_df.empty else pd.DataFrame()
    for src_col, dst_col in (("t2m_max", "delta_t2m_3d"), ("rh_min", "delta_rh_3d"), ("fwi", "fwi_trend_3d")):
        if src_col in today_df.columns and not ref_3d.empty and src_col in ref_3d.columns:
            now_v = pd.to_numeric(today_df[src_col], errors="coerce").to_numpy(dtype=np.float32)
            prev_v = pd.to_numeric(today_df["grid_id"].map(ref_3d[src_col]), errors="coerce").to_numpy(dtype=np.float32)
            out[dst_col] = np.where(np.isfinite(now_v) & np.isfinite(prev_v), now_v - prev_v, 0.0).astype(np.float32)
        else:
            out[dst_col] = np.zeros(n_cells, dtype=np.float32)

    if "hotspot_count" in past_df.columns and not past_df.empty:
        past_df["_hs"] = pd.to_numeric(past_df["hotspot_count"], errors="coerce").fillna(0.0).astype(np.float32)
        s1 = past_df[past_df["date"] == d_1].groupby("grid_id")["_hs"].sum()
        s3 = past_df[past_df["date"] >= d_3].groupby("grid_id")["_hs"].sum()
        s7 = past_df[past_df["date"] >= d_7].groupby("grid_id")["_hs"].sum()
        gid_s = pd.Series(grid_ids)
        f1 = gid_s.map(s1).fillna(0.0).to_numpy(dtype=np.float32)
        f3 = gid_s.map(s3).fillna(0.0).to_numpy(dtype=np.float32)
        f7 = gid_s.map(s7).fillna(0.0).to_numpy(dtype=np.float32)
    else:
        f1 = (
            pd.to_numeric(today_df["fire_self_1d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "fire_self_1d" in today_df.columns
            else np.zeros(n_cells, dtype=np.float32)
        )
        f3 = (
            pd.to_numeric(today_df["fire_self_3d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "fire_self_3d" in today_df.columns
            else np.zeros(n_cells, dtype=np.float32)
        )
        f7 = (
            pd.to_numeric(today_df["fire_self_7d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "fire_self_7d" in today_df.columns
            else np.zeros(n_cells, dtype=np.float32)
        )

    out["fire_self_1d"] = f1
    out["fire_self_3d"] = f3
    out["fire_self_7d"] = f7

    adj = spatial_index.adj_q8
    out["neighbor_fire_1d"] = (adj @ f1).astype(np.float32)
    out["neighbor_fire_3d"] = (adj @ f3).astype(np.float32)
    out["neighbor_fire_7d"] = (adj @ f7).astype(np.float32)
    return out


def _enrich_weather_columns(
    df_in: pd.DataFrame,
    window_df: pd.DataFrame,
    issue_date: pd.Timestamp,
    bundle: MultiModalBundle,
    spatial_index: GridSpatialIndex,
) -> pd.DataFrame:
    """Bổ sung đầy đủ đặc trưng tĩnh (rừng 10m, OSM bìa rừng, dân số, nền khí hậu) & tương tác vật lý."""
    work = df_in.copy()
    grid_ids = list(spatial_index.grid_ids)
    n_cells = len(work)

    def _num(col: str, default: float | np.ndarray | pd.Series = 0.0) -> np.ndarray:
        fill_arr = (
            np.asarray(default, dtype=np.float32)
            if isinstance(default, (np.ndarray, pd.Series))
            else np.full(n_cells, float(default), dtype=np.float32)
        )
        if col in work.columns:
            arr = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float32)
            return np.where(np.isfinite(arr), arr, fill_arr).astype(np.float32)
        return fill_arr

    doy = float(issue_date.dayofyear)
    month_val = int(issue_date.month)
    if "month" not in work.columns or work["month"].isna().any():
        work["month"] = np.int32(month_val)
    work["sin_doy"] = np.float32(np.sin(2.0 * np.pi * doy / 365.25))
    work["cos_doy"] = np.float32(np.cos(2.0 * np.pi * doy / 365.25))

    # 1. Ghép static_human_grid_010.parquet (dân số + mật độ đường bìa rừng OSM)
    if bundle.static_cells_df is not None and not bundle.static_cells_df.empty:
        s_cols = [c for c in bundle.static_cells_df.columns if c != "grid_id"]
        s_lut = bundle.static_cells_df.drop_duplicates("grid_id").set_index("grid_id")
        for c in s_cols:
            mapped = work["grid_id"].map(s_lut[c])
            if c not in work.columns:
                work[c] = mapped
            else:
                work[c] = work[c].where(work[c].notna(), mapped)

    # 2. Ghép nền khí hậu pre-2023 0.10° (`elevation_mean`, `slope_mean`, `seasonal_fire_climatology`, `rain_clim_*`)
    clim_df = get_weather_climatology()
    if clim_df is not None and not clim_df.empty:
        c_sub = clim_df[clim_df["month"] == month_val].drop_duplicates("grid_id").set_index("grid_id")
        for c in c_sub.columns:
            if c == "month":
                continue
            mapped = work["grid_id"].map(c_sub[c])
            if c not in work.columns:
                work[c] = mapped
            else:
                work[c] = work[c].where(work[c].notna(), mapped)

    if "is_dry_season_vn" not in work.columns or work["is_dry_season_vn"].isna().any():
        work["is_dry_season_vn"] = np.float32(1.0 if month_val in (12, 1, 2, 3, 4) else 0.0)

    # 3. Đảm bảo các cột rừng 10m & SegFormer
    if "forest_ratio" not in work.columns or work["forest_ratio"].isna().any():
        fr_arr = np.array([float(c.forest_ratio) for c in spatial_index.cells], dtype=np.float32)
        work["forest_ratio"] = _num("forest_ratio", fr_arr)
    if "fuel_ratio" not in work.columns or work["fuel_ratio"].isna().any():
        fl_arr = np.array([bundle.forest_fuel_map.get(c.grid_id, float(c.forest_ratio_land)) for c in spatial_index.cells], dtype=np.float32)
        work["fuel_ratio"] = _num("fuel_ratio", fl_arr)
    if "fuel_prob_mean" not in work.columns or work["fuel_prob_mean"].isna().any():
        fp_arr = np.array([bundle.forest_mask_map.get(c.grid_id, float(c.forest_ratio)) for c in spatial_index.cells], dtype=np.float32)
        work["fuel_prob_mean"] = _num("fuel_prob_mean", fp_arr)
    if "dense_forest_ratio" not in work.columns or work["dense_forest_ratio"].isna().any():
        work["dense_forest_ratio"] = _num("dense_forest_ratio", _num("forest_ratio", 0.35) * 0.85)
    if "surface_fuel_ratio" not in work.columns or work["surface_fuel_ratio"].isna().any():
        work["surface_fuel_ratio"] = np.clip(_num("fuel_ratio", 0.4) - _num("forest_ratio", 0.3), 0.0, 1.0).astype(np.float32)
    if "hansen_loss_post2021_ratio" not in work.columns or work["hansen_loss_post2021_ratio"].isna().any():
        work["hansen_loss_post2021_ratio"] = _num("hansen_loss_post2021_ratio", 0.005)
    if "is_forest_eligible" not in work.columns or work["is_forest_eligible"].isna().any():
        el_arr = np.array([float(bundle.forest_eligible_map.get(c.grid_id, True)) for c in spatial_index.cells], dtype=np.float32)
        work["is_forest_eligible"] = _num("is_forest_eligible", el_arr)

    # 4. Khí tượng & Hạn tích lũy
    if "t2m_mean" not in work.columns or work["t2m_mean"].isna().any():
        work["t2m_mean"] = _num("t2m_mean", _num("t2m_max", 28.0) - 4.0)
    if "ssrd_wm2" not in work.columns or work["ssrd_wm2"].isna().any():
        work["ssrd_wm2"] = _num("ssrd_wm2", _num("dswrf", 205.0))
    if "vpd_max_kpa" not in work.columns or work["vpd_max_kpa"].isna().any():
        t_m = np.clip(_num("t2m_max", 28.0), -10.0, 50.0)
        rh_m = np.clip(_num("rh_min", 65.0), 1.0, 100.0)
        es = 0.6108 * np.exp((17.27 * t_m) / (t_m + 237.3))
        work["vpd_max_kpa"] = _num("vpd_max_kpa", np.clip(es * (1.0 - rh_m / 100.0), 0.0, 10.0))
    if "vpd_mean" not in work.columns or work["vpd_mean"].isna().any():
        work["vpd_mean"] = _num("vpd_mean", _num("vpd_max_kpa", 1.2) * 0.72)
    if "rain_sum_7d" not in work.columns or work["rain_sum_7d"].isna().any():
        work["rain_sum_7d"] = _num("rain_sum_7d", _num("rain_3d", 0.0) * 1.8)
    if "rain_sum_14d" not in work.columns or work["rain_sum_14d"].isna().any():
        work["rain_sum_14d"] = _num("rain_sum_14d", _num("rain_sum_7d", 0.0) * 1.9)
    if "rain_sum_30d" not in work.columns or work["rain_sum_30d"].isna().any():
        work["rain_sum_30d"] = _num("rain_sum_30d", _num("rain_sum_14d", 0.0) * 2.0)
    if "rain_deficit_7d" not in work.columns or work["rain_deficit_7d"].isna().any():
        c7 = _num("clim_rain_7d", _num("clim_rain_daily", 4.0) * 7.0)
        work["rain_deficit_7d"] = _num("rain_deficit_7d", c7 - _num("rain_sum_7d", 0.0))
    if "rain_deficit_14d" not in work.columns or work["rain_deficit_14d"].isna().any():
        c14 = _num("clim_rain_14d", _num("clim_rain_daily", 4.0) * 14.0)
        work["rain_deficit_14d"] = _num("rain_deficit_14d", c14 - _num("rain_sum_14d", 0.0))
    if "rain_deficit_30d" not in work.columns or work["rain_deficit_30d"].isna().any():
        c30 = _num("clim_rain_30d", _num("clim_rain_daily", 4.0) * 30.0)
        work["rain_deficit_30d"] = _num("rain_deficit_30d", c30 - _num("rain_sum_30d", 0.0))
    if "aridity_index" not in work.columns or work["aridity_index"].isna().any():
        work["aridity_index"] = _num("aridity_index", np.maximum(_num("t2m_max", 28.0), 5.0) / np.maximum(_num("rain_sum_30d", 30.0) + 1.0, 1.0))

    for roll_c, base_c in (
        ("t2m_max_7d", "t2m_max"),
        ("fwi_mean_7d", "fwi"),
        ("fwi_max_7d", "fwi"),
        ("fwi_mean_14d", "fwi"),
        ("ffmc_mean_7d", "ffmc"),
        ("dmc_mean_14d", "dmc"),
        ("dc_mean_14d", "dc"),
        ("vpd_mean_7d", "vpd_max_kpa"),
        ("vpd_max_7d", "vpd_max_kpa"),
    ):
        if roll_c not in work.columns or work[roll_c].isna().any():
            work[roll_c] = _num(roll_c, _num(base_c, 0.0))

    # 5. Quán tính điểm nóng & lân cận 3x3
    dyn = _compute_lag_deltas_from_window(window_df, work, issue_date, grid_ids, spatial_index)
    for k, arr in dyn.items():
        if k not in work.columns or work[k].isna().any():
            work[k] = _num(k, arr)
    if "neighbor_3x3_fire_lag1_3d" not in work.columns or work["neighbor_3x3_fire_lag1_3d"].isna().any():
        work["neighbor_3x3_fire_lag1_3d"] = _num("neighbor_3x3_fire_lag1_3d", dyn["neighbor_fire_3d"])
    if "neighbor_3x3_fire_lag1_7d" not in work.columns or work["neighbor_3x3_fire_lag1_7d"].isna().any():
        work["neighbor_3x3_fire_lag1_7d"] = _num("neighbor_3x3_fire_lag1_7d", dyn["neighbor_fire_7d"])
    if "fire_momentum_3d_vs_30d" not in work.columns or work["fire_momentum_3d_vs_30d"].isna().any():
        work["fire_momentum_3d_vs_30d"] = _num(
            "fire_momentum_3d_vs_30d",
            _num("fire_self_3d", 0.0) / (_num("fire_prev_30d", 0.0) + 1.0),
        )

    # 6. Tương tác vật lý - giao thông bìa rừng & CAMS
    work["vpd_x_fuel"] = _num("vpd_x_fuel", _num("vpd_max_kpa", 1.0) * _num("fuel_ratio", 0.4))
    work["fwi_x_fuel"] = _num("fwi_x_fuel", _num("fwi", 5.0) * _num("fuel_ratio", 0.4))
    work["vpd_x_dry_days"] = _num(
        "vpd_x_dry_days",
        _num("vpd_max_kpa", 1.0) * np.log1p(np.maximum(_num("consecutive_dry_days", 0.0), 0.0)),
    )
    work["road_edge_x_vpd"] = _num(
        "road_edge_x_vpd",
        _num("forest_edge_road_density", 0.5) * _num("vpd_max_kpa", 1.0),
    )

    # Khí dung CAMS Copernicus
    pm25 = _num("pm2_5_mean", 16.0)
    pm10 = np.maximum(_num("pm10_mean", pm25 * 1.45), 1.0)
    co_v = _num("co_ugm3_mean", 260.0)
    aod_v = _num("aod_mean", 0.32)
    work["pm2_5_mean"] = pm25
    work["pm2_5_max"] = _num("pm2_5_max", pm25 * 1.35)
    work["pm10_mean"] = pm10
    work["co_ugm3_mean"] = co_v
    work["aod_mean"] = aod_v
    work["pm25_pm10_ratio"] = _num("pm25_pm10_ratio", np.clip(pm25 / pm10, 0.0, 1.5))
    work["pm2_5_anom_7d"] = _num("pm2_5_anom_7d", 0.0)
    work["co_anom_7d"] = _num("co_anom_7d", 0.0)
    work["aod_anom_7d"] = _num("aod_anom_7d", 0.0)
    work["pm25_z"] = _num("pm25_z", np.clip((pm25 - 19.4) / 14.0, -3.0, 8.0))
    work["co_z"] = _num("co_z", np.clip((co_v - 295.0) / 140.0, -3.0, 8.0))
    work["aod_z"] = _num("aod_z", np.clip((aod_v - 0.38) / 0.22, -3.0, 8.0))
    work["cams_smoke_index"] = _num(
        "cams_smoke_index",
        np.clip(0.45 * np.maximum(work["pm25_z"], 0.0) + 0.30 * np.maximum(work["co_z"], 0.0) + 0.25 * np.maximum(work["aod_z"], 0.0), 0.0, 10.0),
    )

    if "cloud_obscured" not in work.columns or work["cloud_obscured"].isna().any():
        work["cloud_obscured"] = _num(
            "cloud_obscured",
            ((_num("rh_min", 65.0) > 82.0) | (_num("rain_mm", 0.0) > 5.0) | (_num("ssrd_wm2", 200.0) < 110.0)).astype(np.float32),
        )
    if "oni_lag1m" not in work.columns or work["oni_lag1m"].isna().any():
        work["oni_lag1m"] = _num("oni_lag1m", _num("oni", 0.0))

    eco_codes = np.array([float(c.ecoregion_code) for c in spatial_index.cells], dtype=np.float32)
    work["ecoregion_code"] = _num("ecoregion_code", eco_codes)
    work["ecoregion_id"] = work["ecoregion_code"]
    return work


def _build_dl_sequence_tensor(
    window_df: pd.DataFrame,
    enriched_today_df: pd.DataFrame,
    issue_date: pd.Timestamp,
    bundle: MultiModalBundle,
    spatial_index: GridSpatialIndex,
) -> Optional[np.ndarray]:
    """Dựng tensor chuỗi `(2793, 14, 48)` với `edge-replicate left pad` khớp 100% lúc huấn luyện PyTorch."""
    if bundle.temporal_dl_model is None:
        return None
    dl_cols = list(bundle.temporal_dl_model.feature_cols)
    seq_len = int(bundle.temporal_dl_model.seq_len)
    n_cells = len(spatial_index.cells)
    n_feat = len(dl_cols)

    # Tạo ma trận fallback (n_cells, n_feat) từ ngày phát tin đã làm giàu đầy đủ
    today_fallback = np.zeros((n_cells, n_feat), dtype=np.float32)
    for f_idx, col in enumerate(dl_cols):
        if col in enriched_today_df.columns:
            today_fallback[:, f_idx] = (
                pd.to_numeric(enriched_today_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            )

    if window_df.empty:
        return np.repeat(today_fallback[:, None, :], seq_len, axis=1)

    target_days = pd.date_range(issue_date - pd.Timedelta(days=seq_len - 1), issue_date, freq="D")
    day_to_t = {d: t_idx for t_idx, d in enumerate(target_days)}
    gid_to_i = spatial_index.grid_id_to_index

    sub = window_df[window_df["date"].isin(target_days)].copy()
    if sub.empty:
        return np.repeat(today_fallback[:, None, :], seq_len, axis=1)

    seq_arr = np.full((n_cells, seq_len, n_feat), np.nan, dtype=np.float32)
    row_i = sub["grid_id"].map(gid_to_i).to_numpy()
    col_t = sub["date"].map(day_to_t).to_numpy()
    valid_m = pd.notna(row_i) & pd.notna(col_t)
    ri = row_i[valid_m].astype(np.int32)
    ct = col_t[valid_m].astype(np.int32)

    avail_cols = [c for c in dl_cols if c in sub.columns]
    if avail_cols:
        vals_mat = sub.loc[valid_m, avail_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        for j_sub, c_name in enumerate(avail_cols):
            f_idx = dl_cols.index(c_name)
            seq_arr[ri, ct, f_idx] = vals_mat[:, j_sub]

    # Luôn ghi đè bước cuối t = seq_len - 1 bằng today_fallback đã điền đầy đủ các biến tĩnh/khí hậu
    seq_arr[:, -1, :] = np.where(np.isfinite(seq_arr[:, -1, :]), seq_arr[:, -1, :], today_fallback)

    # Edge-replicate left-pad + forward fill dọc theo trục thời gian T=14
    # Đầu tiên tìm giá trị hợp lệ sớm nhất của mỗi (cell, feature) để đệm bên trái
    for t in range(seq_len - 2, -1, -1):
        missing_t = ~np.isfinite(seq_arr[:, t, :])
        seq_arr[:, t, :] = np.where(missing_t, seq_arr[:, t + 1, :], seq_arr[:, t, :])
    for t in range(1, seq_len):
        missing_t = ~np.isfinite(seq_arr[:, t, :])
        seq_arr[:, t, :] = np.where(missing_t, seq_arr[:, t - 1, :], seq_arr[:, t, :])

    return np.nan_to_num(seq_arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_daily_feature_pack(
    df: pd.DataFrame,
    issue_date: pd.Timestamp,
    bundle: MultiModalBundle,
    spatial_index: GridSpatialIndex,
) -> DailyFeaturePack:
    """Cắt cửa sổ `<= issue_date` 14 ngày, dựng ma trận 87 cột bảng + tensor chuỗi `(2793, 14, 48)`."""
    hist_df = df[df["date"] <= issue_date]
    unique_dates = pd.DatetimeIndex(sorted(hist_df["date"].unique()))[-14:]
    window_df = hist_df[hist_df["date"].isin(unique_dates)].copy()

    grid_ids = list(spatial_index.grid_ids)
    day_slice = hist_df[hist_df["date"] == issue_date].copy()
    today_df = pd.DataFrame({"grid_id": grid_ids}).merge(day_slice.drop_duplicates("grid_id"), on="grid_id", how="left")
    today_df["date"] = issue_date
    today_df["issue_date"] = issue_date.strftime("%Y-%m-%d")

    lats = spatial_index.lats
    lons = spatial_index.lons
    today_df["lat_center"] = (
        pd.to_numeric(today_df["lat_center"], errors="coerce").fillna(pd.Series(lats, index=today_df.index)).astype(np.float32)
        if "lat_center" in today_df.columns
        else pd.Series(lats, index=today_df.index, dtype=np.float32)
    )
    today_df["lon_center"] = (
        pd.to_numeric(today_df["lon_center"], errors="coerce").fillna(pd.Series(lons, index=today_df.index)).astype(np.float32)
        if "lon_center" in today_df.columns
        else pd.Series(lons, index=today_df.index, dtype=np.float32)
    )
    today_df["grid_lat"] = (
        pd.to_numeric(today_df["grid_lat"], errors="coerce").fillna(today_df["lat_center"]).astype(np.float32)
        if "grid_lat" in today_df.columns
        else today_df["lat_center"]
    )
    today_df["grid_lon"] = (
        pd.to_numeric(today_df["grid_lon"], errors="coerce").fillna(today_df["lon_center"]).astype(np.float32)
        if "grid_lon" in today_df.columns
        else today_df["lon_center"]
    )

    forest_density = np.array(
        [bundle.forest_mask_map.get(c.grid_id, float(c.forest_ratio)) for c in spatial_index.cells],
        dtype=np.float32,
    )
    if "forest_prob" not in today_df.columns:
        today_df["forest_prob"] = forest_density
    else:
        today_df["forest_prob"] = (
            pd.to_numeric(today_df["forest_prob"], errors="coerce")
            .fillna(pd.Series(forest_density, index=today_df.index))
            .astype(np.float32)
        )

    enriched_today = _enrich_weather_columns(today_df, window_df, issue_date, bundle, spatial_index)

    weather_X = pd.DataFrame(index=enriched_today.index)
    for col in bundle.weather_feature_cols:
        if col in enriched_today.columns:
            weather_X[col] = pd.to_numeric(enriched_today[col], errors="coerce").fillna(0.0).astype(np.float32)
        else:
            weather_X[col] = np.float32(0.0)

    feature_matrix = weather_X.to_numpy(dtype=np.float32)
    dl_seq_tensor = _build_dl_sequence_tensor(window_df, enriched_today, issue_date, bundle, spatial_index)

    return DailyFeaturePack(
        issue_date=issue_date,
        today_df=enriched_today,
        weather_X=weather_X,
        feature_matrix=feature_matrix,
        dl_seq_tensor=dl_seq_tensor,
        forest_density=forest_density,
        window_df=window_df,
    )
