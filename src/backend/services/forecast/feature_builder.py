"""src/backend/services/forecast/feature_builder.py
--------------------------------------------------
Trích xuất chính xác vector 51 đặc trưng (41 tĩnh gốc + 10 động học Δ1d/Δ3d)
cho cả 460 ô lưới tại ngày phát bản tin `issue_date`, đồng bộ tuyệt đối với
`src/ai/dataset.py` và `build_lgbm_dynamic_features` trong `src/ai/training/train.py`.

Lưu ý hợp đồng LightGBM đã chốt khi huấn luyện:
- 41 cột tĩnh đầu giữ giá trị thô (bảo toàn NaN cho cơ chế Missing Routing).
- 10 cột động học (`_d1`, `_d3`) được tính trên không gian sau `log1p -> median impute -> Z-score`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.backend.core.model_registry import ModelBundle
from src.backend.services.forecast.geo_utils import GridSpatialIndex

SATELLITE_LAG_DAYS = 2


@dataclass
class DailyFeaturePack:
    """Bộ ma trận đặc trưng 51 chiều và dữ liệu thô đi kèm tại `issue_date`."""

    issue_date: pd.Timestamp
    feature_matrix: np.ndarray  # (460, 51) float32
    static_raw_today: np.ndarray  # (460, 41) float32
    window_df: pd.DataFrame


def _causal_past_sum_2d(panel: np.ndarray, window: int, shift_days: int = SATELLITE_LAG_DAYS) -> np.ndarray:
    """Tổng trượt nhân quả trên ma trận `(N_cells, W)` với độ trễ vệ tinh `shift_days`."""
    clean = np.nan_to_num(panel, nan=0.0).astype(np.float32)
    n_days = clean.shape[1]
    shifted = np.pad(clean, ((0, 0), (shift_days, 0)), mode="constant")[:, :n_days] if shift_days > 0 else clean
    csum = np.cumsum(np.pad(shifted, ((0, 0), (1, 0)), mode="constant"), axis=1, dtype=np.float64)
    idx = np.arange(n_days)
    start = np.maximum(0, idx - window + 1)
    return (csum[:, idx + 1] - csum[:, start]).astype(np.float32)


def _causal_past_max_2d(panel: np.ndarray, window: int, shift_days: int = SATELLITE_LAG_DAYS) -> np.ndarray:
    """Cực đại trượt nhân quả trên ma trận `(N_cells, W)` với độ trễ vệ tinh `shift_days`."""
    clean = np.nan_to_num(panel, nan=0.0).astype(np.float32)
    n_days = clean.shape[1]
    shifted = np.pad(clean, ((0, 0), (shift_days, 0)), mode="constant")[:, :n_days] if shift_days > 0 else clean
    padded = np.pad(shifted, ((0, 0), (window - 1, 0)), mode="constant")
    views = np.lib.stride_tricks.sliding_window_view(padded, window_shape=window, axis=1)
    return views.max(axis=-1).astype(np.float32)


def _weather_rolling_mean_2d(panel: np.ndarray, window: int) -> np.ndarray:
    """Trung bình trượt nhân quả `[t - window + 1 .. t]` bỏ qua NaN cho biến khí tượng."""
    n_days = panel.shape[1]
    valid = np.isfinite(panel).astype(np.float64)
    clean = np.nan_to_num(panel, nan=0.0).astype(np.float64)
    csum = np.cumsum(np.pad(clean, ((0, 0), (1, 0)), mode="constant"), axis=1)
    ccnt = np.cumsum(np.pad(valid, ((0, 0), (1, 0)), mode="constant"), axis=1)
    idx = np.arange(n_days)
    start = np.maximum(0, idx - window + 1)
    cnt = ccnt[:, idx + 1] - ccnt[:, start]
    out = np.where(cnt > 0.0, (csum[:, idx + 1] - csum[:, start]) / np.maximum(cnt, 1.0), np.nan)
    return out.astype(np.float32)


def _neighbor_rh_mean(rh_panel: np.ndarray, adj_q8: np.ndarray, fallback_median: float) -> np.ndarray:
    """Tính trung bình `rh_min` của các ô tiếp giáp Queen-8 với fallback từ thống kê train."""
    rh_valid = np.isfinite(rh_panel).astype(np.float32)
    rh_clean = np.nan_to_num(rh_panel, nan=0.0).astype(np.float32)
    nbr_sum = adj_q8 @ rh_clean
    nbr_cnt = adj_q8 @ rh_valid
    self_fb = np.where(np.isfinite(rh_panel), rh_panel, fallback_median).astype(np.float32)
    return np.where(nbr_cnt > 0.0, nbr_sum / np.maximum(nbr_cnt, 1.0), self_fb).astype(np.float32)


def _build_aligned_panel_slice(
    df: pd.DataFrame,
    issue_date: pd.Timestamp,
    grid_ids: Tuple[str, ...],
    window_days: int = 40,
) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Cắt cửa sổ `<= issue_date` gồm tối đa `window_days` ngày và căn chỉnh đủ `(460, W)`."""
    hist_df = df[df["date"] <= issue_date]
    unique_dates = pd.DatetimeIndex(sorted(hist_df["date"].unique()))[-window_days:]
    sub = hist_df[hist_df["date"].isin(unique_dates)].copy()

    full_idx = pd.MultiIndex.from_product([list(grid_ids), unique_dates], names=["grid_id", "date"])
    aligned = sub.set_index(["grid_id", "date"]).reindex(full_idx).reset_index()
    return aligned, unique_dates


def _compute_static_41_panel(
    aligned_df: pd.DataFrame,
    unique_dates: pd.DatetimeIndex,
    spatial_index: GridSpatialIndex,
    bundle: ModelBundle,
) -> np.ndarray:
    """Tính toàn bộ 41 đặc trưng tĩnh dưới dạng tensor `(460, W, 41)` theo đúng thứ tự manifest."""
    n_cells = len(spatial_index.grid_ids)
    n_days = len(unique_dates)

    def _mat(col: str, default: float = np.nan) -> np.ndarray:
        if col not in aligned_df.columns:
            return np.full((n_cells, n_days), default, dtype=np.float32)
        return aligned_df[col].to_numpy(dtype=np.float32).reshape(n_cells, n_days)

    rh_p, ffmc_p, vpd_p = _mat("rh_min"), _mat("ffmc"), _mat("vpd_mean")
    rain3_p = np.nan_to_num(_mat("rain_3d", 0.0), nan=0.0).astype(np.float32)
    days_since_p = _mat("days_since_fire")

    label_p = _mat("label", np.nan)
    npix_p = _mat("n_pixels", 0.0)
    frp_p = _mat("frp_max", 0.0)
    nonf_p = _mat("label_nonforest", 0.0)
    lowc_p = _mat("label_lowconf", 0.0)

    fh7 = _causal_past_sum_2d(npix_p, 7)
    fh3 = _causal_past_sum_2d(npix_p, 3)
    fd3 = _causal_past_sum_2d(label_p, 3)
    fd7 = _causal_past_sum_2d(label_p, 7)
    fd14 = _causal_past_sum_2d(label_p, 14)

    train_rh_med = float(bundle.impute_medians[bundle.static_feature_cols.index("rh_min")])
    train_ffmc_med = float(bundle.impute_medians[bundle.static_feature_cols.index("ffmc")])

    adj_q8 = spatial_index.adj_q8
    adj_q8_norm = spatial_index.adj_q8_norm
    adj_reg_norm = spatial_index.adj_reg_norm
    has_nbr = (adj_q8.sum(axis=1) > 0.0)[:, None]

    nbr_fire_prev3 = (adj_q8 @ fh3).astype(np.float32)
    ffmc_filled = np.where(np.isfinite(ffmc_p), ffmc_p, train_ffmc_med).astype(np.float32)

    rh_3d = _weather_rolling_mean_2d(rh_p, 3)
    rh_7d = _weather_rolling_mean_2d(rh_p, 7)
    rain9 = (
        rain3_p
        + np.pad(rain3_p, ((0, 0), (3, 0)), mode="constant")[:, :n_days]
        + np.pad(rain3_p, ((0, 0), (6, 0)), mode="constant")[:, :n_days]
    ).astype(np.float32)

    doy = unique_dates.dayofyear.to_numpy(dtype=np.float32)
    cos_doy = np.broadcast_to(np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)[None, :], (n_cells, n_days))

    ffmc_n = np.clip(ffmc_p / 100.0, 0.0, None).astype(np.float32)
    vpd_pos = np.clip(vpd_p, 0.0, None).astype(np.float32)
    rain_pos = np.clip(rain3_p, 0.0, None).astype(np.float32)
    recency = (1.0 / (1.0 + np.clip(days_since_p, 0.0, None))).astype(np.float32)
    fire_sig = (np.log1p(np.clip(fh3, 0.0, None)) + recency).astype(np.float32)
    nbr_log = np.log1p(np.clip(nbr_fire_prev3, 0.0, None)).astype(np.float32)

    cols_map: Dict[str, np.ndarray] = {
        "rh_min": rh_p, "ffmc": ffmc_p, "days_since_fire": days_since_p,
        "fire_prev_30d": _mat("fire_prev_30d"), "vpd_mean": vpd_p,
        "gfa_climatology": _mat("gfa_climatology"), "tcdc_mean": _mat("tcdc_mean"),
        "dswrf": _mat("dswrf"), "rain_3d": _mat("rain_3d"),
        "forest_loss_ratio_2001_2020": _mat("forest_loss_ratio_2001_2020"),
        "sin_doy": _mat("sin_doy"), "tree_cover_mean": _mat("tree_cover_mean"),
        "t2m_max_7d": _mat("t2m_max_7d"), "slope_mean": _mat("slope_mean"),
        "vietnam_fraction": _mat("vietnam_fraction"), "lon_center": _mat("lon_center"),
        "lat_center": _mat("lat_center"), "fire_history_7d": fh7,
        "rh_min_rolling_3d_mean": rh_3d, "fire_history_3d": fh3,
        "fire_days_3d": fd3, "fire_days_7d": fd7, "fire_days_14d": fd14,
        "fire_frp_max_7d": _causal_past_max_2d(frp_p, 7),
        "nonforest_fire_7d": _causal_past_sum_2d(nonf_p, 7),
        "lowconf_fire_7d": _causal_past_sum_2d(lowc_p, 7),
        "neighbor_fire_prev_3d": nbr_fire_prev3,
        "neighbor_rh_min_mean": _neighbor_rh_mean(rh_p, adj_q8, train_rh_med),
        "neighbor_fire_7d": (adj_q8_norm @ fd7).astype(np.float32),
        "neighbor_pixels_3d": (adj_q8_norm @ fh3).astype(np.float32),
        "regional_fire_7d": (adj_reg_norm @ fd7).astype(np.float32),
        "neighbor_ffmc_mean": np.where(has_nbr, adj_q8_norm @ ffmc_filled, ffmc_filled).astype(np.float32),
        "rain_9d_sum": rain9, "rh_min_rolling_7d_mean": rh_7d,
        "rh_drop_vs_7d": (rh_p - rh_7d).astype(np.float32),
        "vpd_rolling_3d_mean": _weather_rolling_mean_2d(vpd_p, 3),
        "ffmc_rolling_3d_mean": _weather_rolling_mean_2d(ffmc_p, 3),
        "aridity_index": (vpd_p * ffmc_p / (np.clip(rh_p, 0.0, None) + 1.0)).astype(np.float32),
        "cos_doy": cos_doy,
        "active_fire_persistence": (fire_sig * ffmc_n * (1.0 + vpd_pos) / (1.0 + rain_pos)).astype(np.float32),
        "neighbor_spread_risk": (nbr_log * ffmc_n * (1.0 + vpd_pos)).astype(np.float32),
    }
    return np.stack([cols_map[name] for name in bundle.static_feature_cols], axis=-1).astype(np.float32)


def _compute_scaled_dynamic_10(raw_panel_41: np.ndarray, bundle: ModelBundle) -> np.ndarray:
    """Chuẩn hóa log1p + median impute + Z-score cho các ngày cuối để tính 10 biến Δ1d, Δ3d."""
    tail = raw_panel_41[:, -4:, :].copy()
    if tail.shape[1] < 4:
        pad_n = 4 - tail.shape[1]
        tail = np.concatenate([np.repeat(tail[:, :1, :], repeats=pad_n, axis=1), tail], axis=1)

    if bundle.log1p_indices:
        idx_arr = np.asarray(bundle.log1p_indices, dtype=np.int64)
        tail[:, :, idx_arr] = np.log1p(np.maximum(0.0, tail[:, :, idx_arr]))

    nan_mask = np.isnan(tail)
    if nan_mask.any():
        medians = np.broadcast_to(bundle.impute_medians[None, None, :], tail.shape)
        tail = np.where(nan_mask, medians, tail)

    scaled = np.clip(
        (tail - bundle.scaler_mean[None, None, :]) / bundle.scaler_std[None, None, :],
        -10.0,
        10.0,
    ).astype(np.float32)

    base_idx = [bundle.static_feature_cols.index(col) for col in bundle.dynamic_base_cols]
    d1 = scaled[:, -1, base_idx] - scaled[:, -2, base_idx]
    d3 = scaled[:, -1, base_idx] - scaled[:, -4, base_idx]
    return np.concatenate([d1, d3], axis=1).astype(np.float32)


def build_daily_feature_pack(
    df: pd.DataFrame,
    issue_date: pd.Timestamp,
    bundle: ModelBundle,
    spatial_index: GridSpatialIndex,
) -> DailyFeaturePack:
    """Xây dựng ma trận đặc trưng `(460, 51)` sẵn sàng cho suy luận LightGBM tại `issue_date`."""
    aligned_df, unique_dates = _build_aligned_panel_slice(df, issue_date, spatial_index.grid_ids, window_days=40)
    static_panel = _compute_static_41_panel(aligned_df, unique_dates, spatial_index, bundle)
    static_today = static_panel[:, -1, :].copy()
    dynamic_10 = _compute_scaled_dynamic_10(static_panel, bundle)
    feature_matrix = np.concatenate([static_today, dynamic_10], axis=1).astype(np.float32)
    return DailyFeaturePack(
        issue_date=issue_date,
        feature_matrix=feature_matrix,
        static_raw_today=static_today,
        window_df=aligned_df,
    )
