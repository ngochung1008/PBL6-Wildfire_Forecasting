"""src/ai/dataset.py
-----------------
Module nạp dữ liệu, kiến tạo nhãn Cửa sổ Nguy cơ 3 ngày (`target_fire_3d`),
trích xuất đặc trưng Không gian - Thời gian nhân quả (0% Data Leakage) và
cung cấp `FastSpatioTemporalPanelDataset` tốc độ cao cho PyTorch & LightGBM.

Quy tắc nhân quả thời gian nghiêm ngặt (Strict Temporal Causality):
- Mỗi dòng `(grid_id, date = t)` là bản tin dự báo phát lúc 16:00 ICT ngày `t`.
- `label[t]` là cháy rừng quan sát bởi MODIS Terra+Aqua vào ngày UTC `t + 1`.
- Do đó tại thời điểm phát dự báo 16:00 ICT ngày `t`, dữ liệu vệ tinh MODIS mới nhất
  đã hoàn tất thuộc về ngày UTC `t - 1`, tức tương ứng với `label[t - 2]` / `n_pixels[t - 2]`
  (`shift(2)` theo trục ngày phát dự báo, khớp 99.84% với quy ước `days_since_fire == 1`
  trong `src/ai/features/build_dataset.py`).
- Ngược lại, dự báo thời tiết GFS (`rh_min`, `vpd_mean`, `ffmc`,...) tại dòng `t` được lấy từ
  bản chạy GFS 00 UTC ngày `t` (đã có trước 16:00 ICT ngày `t`), nên cửa sổ trượt thời tiết
  `[t - k + 1 .. t]` (`shift(0)`) hoàn toàn nhân quả 100%.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# ==============================================================================
# 1. HẰNG SỐ ĐỊNH DANH & CHỐNG RÒ RỈ NHÃN (ANTI-LEAKAGE SCHEMA GUARD)
# ==============================================================================
INDEX_COLS: Tuple[str, str] = ("grid_id", "date")

# MODIS observations are available only through UTC t-1 when the forecast is
# issued at 16:00 ICT on t.  In this panel that observation is stored at row
# t-2; keep the value centralised so no causal fire feature can silently drift
# to an unsafe lag.
SATELLITE_OBSERVATION_LAG_DAYS = 2

FORBIDDEN_TARGET_COLS: frozenset[str] = frozenset(
    {
        "label",
        "label_train",
        "label_gfa",
        "label_lowconf",
        "label_nonforest",
        "n_pixels",
        "frp_max",
        "n_satellites",
        "target_fire_3d",
        "active_target",
    }
)

# 17 đặc trưng gốc trong dataset.parquet
BASE_FEATURE_COLS: List[str] = [
    "rh_min",
    "ffmc",
    "days_since_fire",
    "fire_prev_30d",
    "vpd_mean",
    "gfa_climatology",
    "tcdc_mean",
    "dswrf",
    "rain_3d",
    "forest_loss_ratio_2001_2020",
    "sin_doy",
    "tree_cover_mean",
    "t2m_max_7d",
    "slope_mean",
    "vietnam_fraction",
    "lon_center",
    "lat_center",
]

# Các đặc trưng Không gian - Thời gian nhân quả được bổ sung tự động trong dataset.py
ENGINEERED_SPATIOTEMPORAL_COLS: List[str] = [
    "fire_history_7d",  # Tổng điểm cháy (n_pixels) của chính ô đó trong 7 ngày nhân quả gần nhất
    "rh_min_rolling_3d_mean",  # Độ ẩm tối thiểu trung bình 3 ngày liên tiếp [t-2, t-1, t]
    "fire_history_3d",  # Tổng điểm cháy của chính ô đó trong 3 ngày nhân quả gần nhất
    "fire_days_3d",  # Số ngày xuất hiện cháy tại ô đó trong 3 ngày qua
    "fire_days_7d",  # Số ngày xuất hiện cháy tại ô đó trong 7 ngày qua
    "fire_days_14d",  # Số ngày xuất hiện cháy tại ô đó trong 14 ngày qua
    "fire_frp_max_7d",  # Công suất bức xạ lửa cực đại (MW) trong 7 ngày qua
    "nonforest_fire_7d",  # Hoạt động đốt nương rẫy ven rừng 7 ngày qua (mồi lửa lan vào rừng)
    "lowconf_fire_7d",  # Dị thường nhiệt mức thấp 7 ngày qua
    "neighbor_fire_prev_3d",  # Tổng số điểm cháy (n_pixels) của toàn bộ 8 ô láng giềng Queen trong 3 ngày trước
    "neighbor_rh_min_mean",  # Độ ẩm tối thiểu trung bình (rh_min) của 8 ô láng giềng Queen tiếp giáp
    "neighbor_fire_7d",  # Tỷ lệ cháy trung bình của 8 ô rừng lân cận (~28 km) trong 7 ngày qua
    "neighbor_pixels_3d",  # Mật độ điểm cháy trung bình của 8 ô lân cận trong 3 ngày qua
    "regional_fire_7d",  # Áp lực cháy vùng lân cận bán kính 0.5° (~55 km) trong 7 ngày qua
    "neighbor_ffmc_mean",  # Độ khô vật liệu cháy trung bình của các ô lân cận
    "rain_9d_sum",  # Tổng lượng mưa tích lũy 9 ngày chính xác (ghép 3 kỳ rain_3d liên tiếp)
    "rh_min_rolling_7d_mean",  # Nền độ ẩm tối thiểu 7 ngày
    "rh_drop_vs_7d",  # Độ sụt giảm độ ẩm đột ngột (gió phơn / khô hạn cấp tính)
    "vpd_rolling_3d_mean",  # Thiếu hụt áp suất hơi nước trung bình 3 ngày
    "ffmc_rolling_3d_mean",  # Chỉ số FFMC trung bình 3 ngày
    "aridity_index",  # Chỉ số khô hạn phi tuyến: (vpd_mean * ffmc) / (rh_min + 1)
    "cos_doy",  # Pha mùa vụ cos(2*pi*doy/365.25) bổ sung cho sin_doy
    "active_fire_persistence",  # Tương tác "cháy tiếp diễn sang ngày mai": lửa gần đây x độ khô / (1 + mưa)
    "neighbor_spread_risk",  # Nguy cơ lan từ ô lân cận: lửa láng giềng x độ khô (ffmc, vpd)
]

DEFAULT_FEATURE_COLS: List[str] = BASE_FEATURE_COLS + ENGINEERED_SPATIOTEMPORAL_COLS

# Từ khóa nhận diện cột đếm / lệch phải không âm -> áp dụng log1p trước Z-score
SKEWED_LOG1P_KEYWORDS: Tuple[str, ...] = (
    "fire_prev_",
    "fire_history_",
    "fire_days_",
    "fire_frp_",
    "nonforest_fire_",
    "lowconf_fire_",
    "neighbor_fire_",
    "neighbor_pixels_",
    "regional_fire_",
    "rain_",
    "gfa_climatology",
    "aridity_index",
    "days_since_fire",
    "active_fire_persistence",
    "neighbor_spread_risk",
)


def select_log1p_columns(feature_cols: Sequence[str]) -> List[int]:
    """Trả về chỉ số các cột đếm/lệch phải cần biến đổi `log1p`."""
    return [i for i, c in enumerate(feature_cols) if any(k in c for k in SKEWED_LOG1P_KEYWORDS)]


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Đặc trưng tương tác vật lý 24h (chỉ dùng thông tin nhân quả sẵn có tại thời điểm dự báo `t`)."""
    ffmc_n = (df["ffmc"].astype(np.float32) / 100.0).clip(lower=0.0)
    vpd = df["vpd_mean"].astype(np.float32).clip(lower=0.0)
    rain = df["rain_3d"].astype(np.float32).fillna(0.0).clip(lower=0.0)
    recency = 1.0 / (1.0 + df["days_since_fire"].astype(np.float32).clip(lower=0.0))
    fire_signal = np.log1p(df["fire_history_3d"].astype(np.float32).clip(lower=0.0)) + recency
    df["active_fire_persistence"] = (
        fire_signal * ffmc_n * (1.0 + vpd) / (1.0 + rain)
    ).astype(np.float32)
    nbr = np.log1p(df["neighbor_fire_prev_3d"].astype(np.float32).clip(lower=0.0))
    df["neighbor_spread_risk"] = (nbr * ffmc_n * (1.0 + vpd)).astype(np.float32)
    return df


# ==============================================================================
# 2. TÍNH TOÁN NHÃN CỬA SỔ NGUY CƠ 3 NGÀY & ĐẶC TRƯNG KHÔNG GIAN - THỜI GIAN
# ==============================================================================
def _causal_past_sum_2d(
    panel: np.ndarray,
    window: int,
    causal_shift: int = SATELLITE_OBSERVATION_LAG_DAYS,
) -> np.ndarray:
    """Tính tổng trượt nhân quả trên ma trận `(N_cells, N_days)` với độ trễ `causal_shift`."""
    n_cells, n_days = panel.shape
    clean = np.nan_to_num(panel, nan=0.0).astype(np.float32)
    if causal_shift > 0:
        shifted = np.pad(clean, ((0, 0), (causal_shift, 0)), mode="constant")[:, :n_days]
    else:
        shifted = clean
    csum = np.cumsum(np.pad(shifted, ((0, 0), (1, 0)), mode="constant"), axis=1, dtype=np.float64)
    idx = np.arange(n_days)
    start = np.maximum(0, idx - window + 1)
    return (csum[:, idx + 1] - csum[:, start]).astype(np.float32)


def _causal_past_max_2d(
    panel: np.ndarray,
    window: int,
    causal_shift: int = SATELLITE_OBSERVATION_LAG_DAYS,
) -> np.ndarray:
    """Tính cực đại trượt nhân quả trên ma trận `(N_cells, N_days)` với độ trễ `causal_shift`."""
    _, n_days = panel.shape
    clean = np.nan_to_num(panel, nan=0.0).astype(np.float32)
    if causal_shift > 0:
        shifted = np.pad(clean, ((0, 0), (causal_shift, 0)), mode="constant")[:, :n_days]
    else:
        shifted = clean
    padded = np.pad(shifted, ((0, 0), (window - 1, 0)), mode="constant")
    views = np.lib.stride_tricks.sliding_window_view(padded, window_shape=window, axis=1)
    return views.max(axis=-1).astype(np.float32)


def _weather_rolling_mean_2d(panel: np.ndarray, window: int) -> np.ndarray:
    """Trung bình trượt `[t - window + 1 .. t]` bỏ qua NaN cho chuỗi dự báo thời tiết GFS."""
    _, n_days = panel.shape
    valid = np.isfinite(panel).astype(np.float64)
    clean = np.nan_to_num(panel, nan=0.0).astype(np.float64)
    csum = np.cumsum(np.pad(clean, ((0, 0), (1, 0)), mode="constant"), axis=1)
    ccnt = np.cumsum(np.pad(valid, ((0, 0), (1, 0)), mode="constant"), axis=1)
    idx = np.arange(n_days)
    start = np.maximum(0, idx - window + 1)
    num = csum[:, idx + 1] - csum[:, start]
    cnt = ccnt[:, idx + 1] - ccnt[:, start]
    out = np.where(cnt > 0, num / np.maximum(cnt, 1.0), np.nan)
    return out.astype(np.float32)


def compute_target_fire_3d(df: pd.DataFrame, base_label_col: str = "label") -> pd.Series:
    """Tạo nhãn Cửa sổ Nguy cơ 3 ngày (`target_fire_3d`) bằng Rolling Max tiến `[t, t+1, t+2]` theo từng `grid_id`.

    - `target_fire_3d = 1.0` nếu ô rừng xuất hiện điểm cháy trong bất kỳ ngày nào thuộc `[t, t+1, t+2]` (72h tới).
    - `target_fire_3d = 0.0` nếu ngày hiện tại `t` có quan sát vệ tinh hợp lệ và không phát hiện cháy trong cửa sổ.
    - `target_fire_3d = NaN` nếu ngày `t` bị khuyết vệ tinh (`label[t]` là NaN) và không ghi nhận cháy ở `t+1, t+2`.
    """
    # Đảm bảo thứ tự (grid_id, date) trước khi tính rolling forward
    if not df["grid_id"].is_monotonic_increasing:
        df_sorted = df[[ "grid_id", "date", base_label_col ]].sort_values(["grid_id", "date"])
    else:
        df_sorted = df[[ "grid_id", "date", base_label_col ]]

    grp = df_sorted.groupby("grid_id", sort=False)[base_label_col]
    f0 = df_sorted[base_label_col].to_numpy(dtype=np.float32)
    f1 = grp.shift(-1).to_numpy(dtype=np.float32)
    f2 = grp.shift(-2).to_numpy(dtype=np.float32)

    stack = np.vstack([f0, f1, f2])
    any_fire = (stack == 1.0).any(axis=0)
    obs_count = np.isfinite(stack).sum(axis=0)
    # Hợp lệ khi có cháy xác thực trong 72h tới HOẶC ngày gốc t hợp lệ kèm ít nhất 2/3 ngày quan sát không cháy
    valid_window = any_fire | (np.isfinite(f0) & (obs_count >= 2))
    y_3d = np.where(valid_window, np.where(any_fire, 1.0, 0.0), np.nan).astype(np.float32)
    return pd.Series(y_3d, index=df_sorted.index, name="target_fire_3d").reindex(df.index)


def build_queen_contiguity_matrices(
    lats: np.ndarray,
    lons: np.ndarray,
    radius_deg: float = 0.26,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Xây dựng ma trận láng giềng tiếp giáp Queen's Contiguity (8 ô xung quanh trên lưới 0.25°).

    Parameters
    ----------
    lats, lons : np.ndarray
        Tọa độ tâm `lat_center`, `lon_center` kích thước `(N_cells,)` của các ô rừng (đã sắp xếp).
    radius_deg : float
        Ngưỡng khoảng cách theo cả vĩ độ và kinh độ (`0.26°` bao trọn 8 ô tiếp giáp `0.25°`).

    Returns
    -------
    adj_q8_binary : np.ndarray (float32, shape `(N_cells, N_cells)`)
        Ma trận kề nhị phân `0/1` chỉ gồm 8 ô xung quanh (không tính chính ô trung tâm).
    adj_q8_norm : np.ndarray (float32, shape `(N_cells, N_cells)`)
        Ma trận kề chuẩn hóa theo bậc hàng (`adj_q8_binary / max(deg, 1)`).
    adj_q8_inclusive : np.ndarray (bool, shape `(N_cells, N_cells)`)
        Ma trận vùng lân cận bán kính `r = 1 cell` bao gồm CHÍNH Ô ĐÓ và 8 ô tiếp giáp (`3x3` Queen).
    """
    lats_f = np.asarray(lats, dtype=np.float32)
    lons_f = np.asarray(lons, dtype=np.float32)
    dlat = np.abs(lats_f[:, None] - lats_f[None, :])
    dlon = np.abs(lons_f[:, None] - lons_f[None, :])
    self_mask = (dlat < 1e-5) & (dlon < 1e-5)

    adj_q8_inclusive = (dlat <= radius_deg) & (dlon <= radius_deg)
    # Đảm bảo đường chéo luôn True kể cả khi tọa độ có nhiễu số học cực nhỏ
    np.fill_diagonal(adj_q8_inclusive, True)

    adj_q8_binary = (adj_q8_inclusive & (~self_mask)).astype(np.float32)
    np.fill_diagonal(adj_q8_binary, 0.0)
    adj_deg = adj_q8_binary.sum(axis=1, keepdims=True)
    adj_q8_norm = np.where(adj_deg > 0, adj_q8_binary / np.maximum(adj_deg, 1.0), 0.0).astype(
        np.float32
    )
    return adj_q8_binary, adj_q8_norm, adj_q8_inclusive


def build_queen_neighbor_map(
    grid_ids: Sequence[str],
    lats: np.ndarray,
    lons: np.ndarray,
    radius_deg: float = 0.26,
) -> Dict[str, List[str]]:
    """Trả về danh sách mã `grid_id` của các ô láng giềng tiếp giáp Queen-8 cho từng ô rừng."""
    adj_bin, _, _ = build_queen_contiguity_matrices(lats, lons, radius_deg=radius_deg)
    gids = list(grid_ids)
    neighbor_map: Dict[str, List[str]] = {}
    for i, gid in enumerate(gids):
        nbr_idx = np.flatnonzero(adj_bin[i] > 0.5)
        neighbor_map[str(gid)] = [str(gids[j]) for j in nbr_idx]
    return neighbor_map


def _compute_queen_neighbor_rh_mean(
    rh_panel: np.ndarray,
    adj_q8_binary: np.ndarray,
    fallback_median: float,
) -> np.ndarray:
    """Tính `neighbor_rh_min_mean` với fallback đã fit trên train.

    ``fallback_median`` phải được tính từ giai đoạn train trước khi gọi hàm.
    Không được suy ra median từ toàn bộ panel ở đây, vì panel có cả Validation/Test
    và sẽ làm rò rỉ thống kê thời gian khi một ô bị cô lập hoặc thiếu quan sát.
    """
    rh_valid = np.isfinite(rh_panel).astype(np.float32)
    rh_clean = np.nan_to_num(rh_panel, nan=0.0).astype(np.float32)
    nbr_rh_sum = adj_q8_binary @ rh_clean
    nbr_rh_cnt = adj_q8_binary @ rh_valid
    fallback = float(fallback_median) if np.isfinite(fallback_median) else 50.0
    self_fallback = np.where(np.isfinite(rh_panel), rh_panel, fallback).astype(np.float32)
    return np.where(
        nbr_rh_cnt > 0.0,
        nbr_rh_sum / np.maximum(nbr_rh_cnt, 1.0),
        self_fallback,
    ).astype(np.float32)


def _fit_train_median(
    values: np.ndarray | pd.Series,
    dates: pd.Series,
    train_end_year: int = 2023,
    default: float = 0.0,
) -> float:
    """Fit một median chỉ trên feature có sẵn trong giai đoạn train.

    Đây là thống kê imputation, không phải feature theo từng ngày. Vì vậy nó phải
    tuân theo cùng data boundary với scaler ở ``build_chronological_splits`` và
    tuyệt đối không nhìn vào 2024--2025.
    """
    years = pd.to_datetime(dates, errors="coerce").dt.year.to_numpy()
    vals = np.asarray(values, dtype=np.float32)
    train_vals = vals[(years <= int(train_end_year)) & np.isfinite(vals)]
    if train_vals.size == 0:
        return float(default)
    median = float(np.median(train_vals))
    return median if np.isfinite(median) else float(default)


def engineer_spatiotemporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Bổ sung nhãn `target_fire_3d`, Spatial Lags Queen-8 (`neighbor_fire_prev_3d`, `neighbor_rh_min_mean`)
    cùng các đặc trưng động lực không gian - thời gian nhân quả.

    Toàn bộ phép tính được vector hóa trên cấu trúc Panel `(N_cells, N_days)` trong < 0.3 giây,
    cam kết 0% rò rỉ tương lai (Zero Target Leakage).
    """
    df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

    cell_codes, unique_cells = pd.factorize(df["grid_id"], sort=True)
    day_codes, unique_dates = pd.factorize(df["date"], sort=True)
    n_cells = len(unique_cells)
    n_days = len(unique_dates)
    is_complete_panel = (n_cells * n_days == len(df))

    # Các median này là tham số preprocessing được fit cố định trên train
    # (2021--2023), không được lấy từ toàn panel có chứa Validation/Test.
    train_rh_median = _fit_train_median(df["rh_min"], df["date"], default=50.0)
    train_ffmc_median = _fit_train_median(df["ffmc"], df["date"], default=85.0)

    # 1. Tính nhãn cửa sổ nguy cơ 3 ngày (72h tới)
    df["target_fire_3d"] = compute_target_fire_3d(df, base_label_col="label")

    if not is_complete_panel:
        # Fallback tổng quát bằng pandas groupby + ma trận Queen-8 cho bảng con không đầy đủ
        grp = df.groupby("grid_id", sort=False)
        npix_clean = df["n_pixels"].fillna(0.0) if "n_pixels" in df.columns else df["label"].fillna(0.0)
        lbl_clean = df["label"].fillna(0.0)
        frp_clean = df["frp_max"].fillna(0.0) if "frp_max" in df.columns else lbl_clean
        nonf_clean = df["label_nonforest"].fillna(0.0) if "label_nonforest" in df.columns else lbl_clean * 0.0
        lowc_clean = df["label_lowconf"].fillna(0.0) if "label_lowconf" in df.columns else lbl_clean * 0.0

        df["fire_history_7d"] = (
            npix_clean.groupby(df["grid_id"], sort=False)
            .transform(
                lambda s: s.shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)
                .rolling(7, min_periods=1)
                .sum()
            )
            .astype(np.float32)
        )
        df["fire_history_3d"] = (
            npix_clean.groupby(df["grid_id"], sort=False)
            .transform(
                lambda s: s.shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)
                .rolling(3, min_periods=1)
                .sum()
            )
            .astype(np.float32)
        )
        df["rh_min_rolling_3d_mean"] = (
            grp["rh_min"].transform(lambda s: s.rolling(3, min_periods=1).mean()).astype(np.float32)
        )
        df["fire_days_3d"] = (
            lbl_clean.groupby(df["grid_id"], sort=False)
            .transform(
                lambda s: s.shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)
                .rolling(3, min_periods=1)
                .sum()
            )
            .astype(np.float32)
        )
        df["fire_days_7d"] = (
            lbl_clean.groupby(df["grid_id"], sort=False)
            .transform(
                lambda s: s.shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)
                .rolling(7, min_periods=1)
                .sum()
            )
            .astype(np.float32)
        )
        df["fire_days_14d"] = (
            lbl_clean.groupby(df["grid_id"], sort=False)
            .transform(
                lambda s: s.shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)
                .rolling(14, min_periods=1)
                .sum()
            )
            .astype(np.float32)
        )
        df["fire_frp_max_7d"] = (
            frp_clean.groupby(df["grid_id"], sort=False)
            .transform(
                lambda s: s.shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)
                .rolling(7, min_periods=1)
                .max()
            )
            .astype(np.float32)
        )
        df["nonforest_fire_7d"] = (
            nonf_clean.groupby(df["grid_id"], sort=False)
            .transform(
                lambda s: s.shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)
                .rolling(7, min_periods=1)
                .sum()
            )
            .astype(np.float32)
        )
        df["lowconf_fire_7d"] = (
            lowc_clean.groupby(df["grid_id"], sort=False)
            .transform(
                lambda s: s.shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)
                .rolling(7, min_periods=1)
                .sum()
            )
            .astype(np.float32)
        )

        coords_df = df.groupby("grid_id", sort=True)[["lat_center", "lon_center"]].first()
        adj_q8, adj_q8_norm, _ = build_queen_contiguity_matrices(
            coords_df["lat_center"].to_numpy(dtype=np.float32),
            coords_df["lon_center"].to_numpy(dtype=np.float32),
        )
        fh3_grid = np.zeros((n_cells, n_days), dtype=np.float32)
        fh3_grid[cell_codes, day_codes] = df["fire_history_3d"].to_numpy(dtype=np.float32)
        fd7_grid = np.zeros((n_cells, n_days), dtype=np.float32)
        fd7_grid[cell_codes, day_codes] = df["fire_days_7d"].to_numpy(dtype=np.float32)
        rh_grid = np.full((n_cells, n_days), np.nan, dtype=np.float32)
        rh_grid[cell_codes, day_codes] = df["rh_min"].to_numpy(dtype=np.float32)

        df["neighbor_fire_prev_3d"] = (adj_q8 @ fh3_grid)[cell_codes, day_codes].astype(np.float32)
        df["neighbor_rh_min_mean"] = _compute_queen_neighbor_rh_mean(
            rh_grid, adj_q8, fallback_median=train_rh_median
        )[
            cell_codes, day_codes
        ]
        df["neighbor_fire_7d"] = (adj_q8_norm @ fd7_grid)[cell_codes, day_codes].astype(np.float32)
        df["neighbor_pixels_3d"] = (adj_q8_norm @ fh3_grid)[cell_codes, day_codes].astype(np.float32)
        # Nhánh panel thiếu vẫn phải dùng đúng vùng bán kính 0.50° và FFMC của
        # Queen-8, không được thay bằng feature của chính ô như implementation cũ.
        coords = coords_df[["lat_center", "lon_center"]].to_numpy(dtype=np.float32)
        dlat = np.abs(coords[:, None, 0] - coords[None, :, 0])
        dlon = np.abs(coords[:, None, 1] - coords[None, :, 1])
        self_mask = (dlat < 1e-5) & (dlon < 1e-5)
        adj_reg = ((dlat <= 0.51) & (dlon <= 0.51) & (~self_mask)).astype(np.float32)
        adj_reg_deg = adj_reg.sum(axis=1, keepdims=True)
        adj_reg_norm = np.where(
            adj_reg_deg > 0.0,
            adj_reg / np.maximum(adj_reg_deg, 1.0),
            0.0,
        ).astype(np.float32)
        df["regional_fire_7d"] = (adj_reg_norm @ fd7_grid)[cell_codes, day_codes].astype(np.float32)

        ffmc_grid = np.full((n_cells, n_days), np.nan, dtype=np.float32)
        ffmc_grid[cell_codes, day_codes] = df["ffmc"].to_numpy(dtype=np.float32)
        ffmc_filled = np.where(np.isfinite(ffmc_grid), ffmc_grid, train_ffmc_median).astype(np.float32)
        has_nbr = (adj_q8.sum(axis=1) > 0.0)[:, None]
        df["neighbor_ffmc_mean"] = np.where(
            has_nbr,
            adj_q8_norm @ ffmc_filled,
            ffmc_filled,
        )[cell_codes, day_codes].astype(np.float32)
        r3_clean = df["rain_3d"].fillna(0.0)
        df["rain_9d_sum"] = (
            r3_clean
            + r3_clean.groupby(df["grid_id"], sort=False).shift(3, fill_value=0.0)
            + r3_clean.groupby(df["grid_id"], sort=False).shift(6, fill_value=0.0)
        ).astype(np.float32)
        df["rh_min_rolling_7d_mean"] = (
            grp["rh_min"].transform(lambda s: s.rolling(7, min_periods=1).mean()).astype(np.float32)
        )
        df["rh_drop_vs_7d"] = (df["rh_min"] - df["rh_min_rolling_7d_mean"]).astype(np.float32)
        df["vpd_rolling_3d_mean"] = (
            grp["vpd_mean"].transform(lambda s: s.rolling(3, min_periods=1).mean()).astype(np.float32)
        )
        df["ffmc_rolling_3d_mean"] = (
            grp["ffmc"].transform(lambda s: s.rolling(3, min_periods=1).mean()).astype(np.float32)
        )
        df["aridity_index"] = (
            df["vpd_mean"] * df["ffmc"] / (df["rh_min"].clip(lower=0.0) + 1.0)
        ).astype(np.float32)
        doy = pd.to_datetime(df["date"]).dt.dayofyear.to_numpy(dtype=np.float32)
        df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
        return add_interaction_features(df)

    # 2. Nhánh Vector hóa tốc độ cao cho Panel hoàn chỉnh (460 ô × 1,794 ngày = 825,240 dòng)
    def _panel(col: str, default: float = 0.0) -> np.ndarray:
        if col not in df.columns:
            return np.full((n_cells, n_days), default, dtype=np.float32)
        return df[col].to_numpy(dtype=np.float32).reshape(n_cells, n_days)

    label_p = _panel("label", np.nan)
    npix_p = _panel("n_pixels", 0.0)
    frp_p = _panel("frp_max", 0.0)
    nonf_p = _panel("label_nonforest", 0.0)
    lowc_p = _panel("label_lowconf", 0.0)
    rh_p = _panel("rh_min", np.nan)
    vpd_p = _panel("vpd_mean", np.nan)
    ffmc_p = _panel("ffmc", np.nan)
    rain3_p = np.nan_to_num(_panel("rain_3d", 0.0), nan=0.0).astype(np.float32)

    # Đặc trưng lịch sử cháy nhân quả (shift=2 ngày phát dự báo = hết ngày UTC t-1)
    fire_history_7d = _causal_past_sum_2d(npix_p, window=7)
    fire_history_3d = _causal_past_sum_2d(npix_p, window=3)
    fire_days_3d = _causal_past_sum_2d(label_p, window=3)
    fire_days_7d = _causal_past_sum_2d(label_p, window=7)
    fire_days_14d = _causal_past_sum_2d(label_p, window=14)
    fire_frp_max_7d = _causal_past_max_2d(frp_p, window=7)
    nonforest_fire_7d = _causal_past_sum_2d(nonf_p, window=7)
    lowconf_fire_7d = _causal_past_sum_2d(lowc_p, window=7)

    # Ma trận kề không gian Queen's Contiguity (8 ô tiếp giáp 0.25°) và Vùng (0.50°)
    lats = df["lat_center"].to_numpy(dtype=np.float32)[::n_days]
    lons = df["lon_center"].to_numpy(dtype=np.float32)[::n_days]
    adj_q8, adj_q8_norm, _ = build_queen_contiguity_matrices(lats, lons, radius_deg=0.26)
    adj_q8_deg = adj_q8.sum(axis=1, keepdims=True)

    dlat = np.abs(lats[:, None] - lats[None, :])
    dlon = np.abs(lons[:, None] - lons[None, :])
    self_mask = (dlat < 1e-5) & (dlon < 1e-5)
    adj_reg = ((dlat <= 0.51) & (dlon <= 0.51) & (~self_mask)).astype(np.float32)
    adj_reg_deg = adj_reg.sum(axis=1, keepdims=True)
    adj_reg_norm = np.where(adj_reg_deg > 0, adj_reg / np.maximum(adj_reg_deg, 1.0), 0.0).astype(np.float32)

    # 2 đặc trưng Spatial Lags trọng tâm theo chuẩn Queen's Contiguity (8 ô xung quanh):
    # - neighbor_fire_prev_3d: Tổng điểm cháy (n_pixels) của toàn bộ các ô láng giềng trong 3 ngày trước
    # - neighbor_rh_min_mean : Độ ẩm tối thiểu trung bình (rh_min) của các ô láng giềng tiếp giáp
    neighbor_fire_prev_3d = (adj_q8 @ fire_history_3d).astype(np.float32)
    neighbor_rh_min_mean = _compute_queen_neighbor_rh_mean(
        rh_p, adj_q8, fallback_median=train_rh_median
    )

    neighbor_fire_7d = adj_q8_norm @ fire_days_7d
    neighbor_pixels_3d = adj_q8_norm @ fire_history_3d
    regional_fire_7d = adj_reg_norm @ fire_days_7d

    ffmc_filled = np.where(np.isfinite(ffmc_p), ffmc_p, train_ffmc_median).astype(np.float32)
    has_nbr = (adj_q8_deg.squeeze(-1) > 0)[:, None]
    neighbor_ffmc_mean = np.where(has_nbr, adj_q8_norm @ ffmc_filled, ffmc_filled).astype(np.float32)

    # Đặc trưng chuỗi thời tiết trượt nhân quả đến đúng ngày phát t
    rh_3d = _weather_rolling_mean_2d(rh_p, window=3)
    rh_7d = _weather_rolling_mean_2d(rh_p, window=7)
    vpd_3d = _weather_rolling_mean_2d(vpd_p, window=3)
    ffmc_3d = _weather_rolling_mean_2d(ffmc_p, window=3)
    rh_drop_vs_7d = (rh_p - rh_7d).astype(np.float32)

    doy_dates = pd.to_datetime(pd.Index(unique_dates)).dayofyear.to_numpy(dtype=np.float32)
    cos_doy_1d = np.cos(2.0 * np.pi * doy_dates / 365.25).astype(np.float32)
    cos_doy_panel = np.broadcast_to(cos_doy_1d[None, :], (n_cells, n_days))

    rain_9d_sum = (
        rain3_p
        + np.pad(rain3_p, ((0, 0), (3, 0)), mode="constant")[:, :n_days]
        + np.pad(rain3_p, ((0, 0), (6, 0)), mode="constant")[:, :n_days]
    ).astype(np.float32)

    df["fire_history_7d"] = fire_history_7d.ravel()
    df["rh_min_rolling_3d_mean"] = rh_3d.ravel()
    df["fire_history_3d"] = fire_history_3d.ravel()
    df["fire_days_3d"] = fire_days_3d.ravel()
    df["fire_days_7d"] = fire_days_7d.ravel()
    df["fire_days_14d"] = fire_days_14d.ravel()
    df["fire_frp_max_7d"] = fire_frp_max_7d.ravel()
    df["nonforest_fire_7d"] = nonforest_fire_7d.ravel()
    df["lowconf_fire_7d"] = lowconf_fire_7d.ravel()
    df["neighbor_fire_prev_3d"] = neighbor_fire_prev_3d.ravel()
    df["neighbor_rh_min_mean"] = neighbor_rh_min_mean.ravel()
    df["neighbor_fire_7d"] = neighbor_fire_7d.ravel()
    df["neighbor_pixels_3d"] = neighbor_pixels_3d.ravel()
    df["regional_fire_7d"] = regional_fire_7d.ravel()
    df["neighbor_ffmc_mean"] = neighbor_ffmc_mean.ravel()
    df["rain_9d_sum"] = rain_9d_sum.ravel()
    df["rh_min_rolling_7d_mean"] = rh_7d.ravel()
    df["rh_drop_vs_7d"] = rh_drop_vs_7d.ravel()
    df["vpd_rolling_3d_mean"] = vpd_3d.ravel()
    df["ffmc_rolling_3d_mean"] = ffmc_3d.ravel()
    df["aridity_index"] = (
        df["vpd_mean"] * df["ffmc"] / (df["rh_min"].clip(lower=0.0) + 1.0)
    ).astype(np.float32)
    df["cos_doy"] = cos_doy_panel.ravel()

    return add_interaction_features(df)


def detect_and_validate_features(df: pd.DataFrame) -> List[str]:
    """Xác thực schema và trích xuất danh sách cột đặc trưng an toàn (0% Target Leakage)."""
    missing_idx = [c for c in INDEX_COLS if c not in df.columns]
    if missing_idx:
        raise ValueError(f"Thiếu cột định danh bắt buộc trong dataset: {missing_idx}")

    if all(c in df.columns for c in DEFAULT_FEATURE_COLS):
        feature_cols = list(DEFAULT_FEATURE_COLS)
    elif all(c in df.columns for c in BASE_FEATURE_COLS):
        extras = [c for c in ENGINEERED_SPATIOTEMPORAL_COLS if c in df.columns]
        feature_cols = list(BASE_FEATURE_COLS) + extras
    else:
        feature_cols = [
            c for c in df.columns if c not in INDEX_COLS and c not in FORBIDDEN_TARGET_COLS
        ]

    leaked = set(feature_cols) & FORBIDDEN_TARGET_COLS
    if leaked:
        raise RuntimeError(f"PHÁT HIỆN RÒ RỈ NHÃN (DATA LEAKAGE): {leaked}")
    if not feature_cols:
        raise ValueError("Không tìm thấy cột đặc trưng hợp lệ nào để huấn luyện.")
    return feature_cols


def resolve_target_column(target_type: str) -> str:
    """Ánh xạ chế độ dự báo sang tên cột nhãn mục tiêu."""
    norm = target_type.strip().lower()
    if norm == "window_3d":
        return "target_fire_3d"
    if norm == "single_day":
        return "label"
    raise ValueError(f"target_type không hợp lệ: {target_type!r}. Chọn 'single_day' hoặc 'window_3d'.")


def load_and_prepare_dataset(
    data_path: Path,
    target_type: str,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, List[str], str, Dict[str, Any]]:
    """Đọc Parquet, tính `target_fire_3d` + đặc trưng không gian-thời gian và kiểm định dữ liệu."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp dữ liệu tại: {data_path}. "
            "Hãy kiểm tra `data/processed/dataset.parquet`."
        )

    size_mb = data_path.stat().st_size / (1024**2)
    df = pd.read_parquet(data_path)
    if "label" not in df.columns:
        raise ValueError("Cột nhãn gốc `label` không tồn tại trong dữ liệu.")

    df = engineer_spatiotemporal_features(df)
    target_col = resolve_target_column(target_type)
    feature_cols = detect_and_validate_features(df)

    n_rows, n_cols = df.shape
    n_cells = int(df["grid_id"].nunique())
    n_days = int(df["date"].nunique())
    start_date = str(df["date"].min())
    end_date = str(df["date"].max())

    valid_mask = df[target_col].notna()
    y_valid = df.loc[valid_mask, target_col].astype(np.int64)
    n_valid = int(valid_mask.sum())
    n_nan_labels = int((~valid_mask).sum())
    n_pos = int((y_valid == 1).sum())
    n_neg = int((y_valid == 0).sum())
    imbalance_ratio = float(n_neg / max(n_pos, 1))

    # Persist feature availability by chronological split. Missing satellite
    # history is handled by train-fit imputation/LightGBM routing, but a sharp
    # Val/Test-only increase is a production data-quality signal, not noise.
    issue_years = pd.to_datetime(df["date"], errors="raise").dt.year
    feature_missing_rate_by_split: Dict[str, Dict[str, float]] = {}
    for split_name, split_mask in (
        ("train_2021_2023", issue_years <= 2023),
        ("val_2024", issue_years == 2024),
        ("test_2025", issue_years >= 2025),
    ):
        rates = df.loc[split_mask, feature_cols].isna().mean()
        feature_missing_rate_by_split[split_name] = {
            col: round(float(rate), 6) for col, rate in rates.items() if float(rate) > 0.0
        }

    coords_audit = df.groupby("grid_id", sort=True)[["lat_center", "lon_center"]].first()
    adj_q8_audit, _, _ = build_queen_contiguity_matrices(
        coords_audit["lat_center"].to_numpy(dtype=np.float32),
        coords_audit["lon_center"].to_numpy(dtype=np.float32),
    )
    nbr_degrees = adj_q8_audit.sum(axis=1)
    mean_queen_neighbors = float(nbr_degrees.mean()) if len(nbr_degrees) > 0 else 0.0

    audit_info: Dict[str, Any] = {
        "file_path": str(data_path),
        "disk_size_mib": round(size_mb, 2),
        "target_type": target_type,
        "target_col": target_col,
        "shape": [n_rows, n_cols],
        "n_cells": n_cells,
        "n_days": n_days,
        "queen_contiguity_mean_neighbors": round(mean_queen_neighbors, 2),
        "queen_contiguity_max_neighbors": int(nbr_degrees.max()) if len(nbr_degrees) > 0 else 0,
        "date_range": [start_date, end_date],
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "total_rows": n_rows,
        "valid_labeled_rows": n_valid,
        "unlabeled_missing_satellite_rows": n_nan_labels,
        "n_negative_0": n_neg,
        "n_positive_1": n_pos,
        "positive_rate_pct": round(n_pos / max(n_valid, 1) * 100.0, 4),
        "imbalance_neg_per_pos": round(imbalance_ratio, 2),
        "satellite_observation_lag_days": SATELLITE_OBSERVATION_LAG_DAYS,
        "feature_missing_rate_by_split": feature_missing_rate_by_split,
    }

    target_desc = (
        "Cửa sổ Nguy cơ 72h tới (t -> t+2) [`target_fire_3d`]"
        if target_type == "window_3d"
        else "Điểm cháy đơn ngày (t+1) [`label`]"
    )
    logger.info("=" * 88)
    logger.info("BÁO CÁO KIỂM ĐỊNH DỮ LIỆU & KIẾN TẠO ĐẶC TRƯNG KHÔNG GIAN QUEEN-8 (SPATIAL LAGS)")
    logger.info(f"• Tệp dữ liệu       : {data_path} ({size_mb:.2f} MiB nén Parquet)")
    logger.info(f"• Mục tiêu dự báo   : {target_desc}")
    logger.info(
        f"• Kích thước ma trận: {n_rows:,} dòng × {n_cols} cột ({n_cells} ô rừng × {n_days:,} ngày)"
    )
    logger.info(
        f"• Đồ thị Queen-8    : 8 hướng tiếp giáp (0.25° ~ 28km) | Trung bình {mean_queen_neighbors:.2f} ô láng giềng/ô "
        f"(max={audit_info['queen_contiguity_max_neighbors']})"
    )
    logger.info(f"• Phạm vi thời gian : {start_date} -> {end_date}")
    logger.info(
        f"• Mẫu hợp lệ        : {n_valid:,} dòng | Bỏ qua {n_nan_labels:,} dòng khuyết vệ tinh"
    )
    logger.info(
        f"• Phân phối nhãn    : Nhãn 0 = {n_neg:,} ({100 - audit_info['positive_rate_pct']:.2f}%) | "
        f"Nhãn 1 = {n_pos:,} ({audit_info['positive_rate_pct']:.2f}%) -> Tỷ lệ 1 : {imbalance_ratio:.2f}"
    )
    logger.info(
        f"• Tổng số đặc trưng : {len(feature_cols)} biến (17 biến gốc + {len(feature_cols) - len(BASE_FEATURE_COLS)} biến Spatial-Temporal, "
        "gồm `neighbor_fire_prev_3d` & `neighbor_rh_min_mean`)"
    )
    logger.info("=" * 88)
    test_missing = feature_missing_rate_by_split["test_2025"]
    if test_missing:
        logger.warning(f"Feature NaN rate on Test 2025: {test_missing}")

    return df, feature_cols, target_col, audit_info


# ==============================================================================
# 3. DATASET CHUỖI THỜI GIAN 3D ZERO-COPY & PHÂN TÁCH CHRONOLOGICAL SPLITS
# ==============================================================================
class FastSpatioTemporalPanelDataset(Dataset):
    """Dataset cửa sổ trượt L ngày trên Tensor 3D liên tục `(N_cells, L - 1 + N_days, F)`."""

    def __init__(
        self,
        padded_panel_x: torch.Tensor,
        cell_indices: np.ndarray,
        day_indices: np.ndarray,
        labels: np.ndarray,
        seq_len: int,
    ) -> None:
        super().__init__()
        self.padded_panel_x = padded_panel_x
        self.cell_indices = torch.as_tensor(cell_indices, dtype=torch.long)
        self.day_indices = torch.as_tensor(day_indices, dtype=torch.long)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.seq_len = int(seq_len)
        self._offsets = torch.arange(self.seq_len, dtype=torch.long).unsqueeze(0)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        c = int(self.cell_indices[idx])
        d = int(self.day_indices[idx])
        x_seq = self.padded_panel_x[c, d : d + self.seq_len]
        y = self.labels[idx]
        return x_seq, y

    def __getitems__(self, indices: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        idx_t = torch.as_tensor(indices, dtype=torch.long)
        c_batch = self.cell_indices[idx_t].unsqueeze(1)
        t_batch = self.day_indices[idx_t].unsqueeze(1) + self._offsets
        x_batch = self.padded_panel_x[c_batch, t_batch]
        y_batch = self.labels[idx_t]
        return x_batch, y_batch


def passthrough_batch_collate(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hỗ trợ cả kết quả vector hóa từ `__getitems__` lẫn danh sách tuple chuẩn."""
    if isinstance(batch, tuple) and len(batch) == 2 and isinstance(batch[0], torch.Tensor):
        return batch
    xs, ys = zip(*batch)
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def build_chronological_splits(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    seq_len: int,
    train_end_year: int,
    val_year: int,
    test_year: int,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Chuẩn bị đồng thời dữ liệu Tabular (LightGBM) và Panel 3D chuẩn hóa (PyTorch)."""
    issue_dates = pd.to_datetime(df["date"], errors="raise")
    years = issue_dates.dt.year.to_numpy()
    valid_label = df[target_col].notna().to_numpy()

    # `label[t]` là kết quả quan sát của t+1; `target_fire_3d[t]` mở rộng tới
    # t+3. Purge các issue-date cuối split để Validation không vô tình nhìn nhãn
    # thuộc năm Test, và Train không nhìn nhãn thuộc năm Validation.
    forecast_horizon_days = 1 if target_col == "label" else 3
    train_target_cutoff = pd.Timestamp(year=int(train_end_year) + 1, month=1, day=1)
    val_target_cutoff = pd.Timestamp(year=int(test_year), month=1, day=1)
    target_dates = issue_dates + pd.Timedelta(days=forecast_horizon_days)
    train_mask = (years <= train_end_year) & (target_dates < train_target_cutoff) & valid_label
    val_mask = (years == val_year) & (target_dates < val_target_cutoff) & valid_label
    test_mask = (years >= test_year) & valid_label

    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("Một trong ba tập Train/Val/Test bị rỗng. Kiểm tra lại cấu hình năm chia tách.")

    for split_name, mask in [
        (f"Train (<={train_end_year}, purge={forecast_horizon_days}d)", train_mask),
        (f"Val ({val_year}, purge={forecast_horizon_days}d)", val_mask),
        (f"Test (>={test_year})", test_mask),
    ]:
        y_s = df.loc[mask, target_col].to_numpy(dtype=np.int64)
        pos_s = int((y_s == 1).sum())
        neg_s = int((y_s == 0).sum())
        logger.info(
            f"• {split_name:14s}: {len(y_s):7,d} mẫu hợp lệ | "
            f"Nguy cơ cháy = {pos_s:6,d} ({pos_s / len(y_s) * 100:5.2f}%) | "
            f"Tỷ lệ 1:{neg_s / max(pos_s, 1):.2f}"
        )

    raw_x = df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    raw_y = df[target_col].to_numpy(dtype=np.float32, copy=True)

    # Chuẩn hóa Z-score CHỈ fit trên train sau khi temporal purge. Không cho
    # các hàng cuối năm bị purge ảnh hưởng vào median/mean/std.
    train_year_rows = train_mask

    # log1p cho biến đếm/lệch phải không âm (phép biến đổi từng phần tử, không dùng thống kê -> không rò rỉ)
    log1p_idx = select_log1p_columns(feature_cols)
    x_tf = raw_x.copy()
    if log1p_idx:
        x_tf[:, log1p_idx] = np.log1p(np.maximum(0.0, x_tf[:, log1p_idx]))  # NaN được giữ nguyên

    x_for_stats = x_tf[train_year_rows]
    impute_medians = np.nanmedian(x_for_stats, axis=0).astype(np.float32)
    impute_medians = np.where(np.isnan(impute_medians), 0.0, impute_medians).astype(np.float32)

    x_imputed = np.where(np.isnan(x_tf), impute_medians[None, :], x_tf).astype(np.float32)
    scaler_mean = x_imputed[train_year_rows].mean(axis=0).astype(np.float32)
    scaler_std = x_imputed[train_year_rows].std(axis=0).astype(np.float32)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std).astype(np.float32)
    x_scaled = np.clip((x_imputed - scaler_mean[None, :]) / scaler_std[None, :], -10.0, 10.0).astype(
        np.float32
    )

    cell_codes, unique_cells = pd.factorize(df["grid_id"], sort=True)
    day_codes, unique_dates = pd.factorize(df["date"], sort=True)
    n_cells = len(unique_cells)
    n_days = len(unique_dates)
    n_features = len(feature_cols)

    if n_cells * n_days != len(df):
        panel_x = np.zeros((n_cells, n_days, n_features), dtype=np.float32)
        panel_x[cell_codes, day_codes] = x_scaled
        coords_df = df.groupby("grid_id", sort=True)[["lat_center", "lon_center"]].first()
        cell_lats = coords_df["lat_center"].to_numpy(dtype=np.float32)
        cell_lons = coords_df["lon_center"].to_numpy(dtype=np.float32)
    else:
        panel_x = x_scaled.reshape(n_cells, n_days, n_features)
        cell_lats = df["lat_center"].to_numpy(dtype=np.float32)[::n_days]
        cell_lons = df["lon_center"].to_numpy(dtype=np.float32)[::n_days]

    adj_q8_bin, _, adj_inclusive = build_queen_contiguity_matrices(
        cell_lats, cell_lons, radius_deg=0.26
    )

    pad_len = max(seq_len - 1, 0)
    if pad_len > 0:
        left_pad = np.repeat(panel_x[:, :1, :], repeats=pad_len, axis=1)
        padded_panel = np.concatenate([left_pad, panel_x], axis=1)
    else:
        padded_panel = panel_x
    padded_panel_t = torch.from_numpy(np.ascontiguousarray(padded_panel))

    return {
        "raw_x": raw_x,
        "raw_y": raw_y,
        "x_scaled": x_scaled,
        "padded_panel_t": padded_panel_t,
        "cell_codes": cell_codes.astype(np.int64),
        "day_codes": day_codes.astype(np.int64),
        "n_cells": int(n_cells),
        "n_days": int(n_days),
        "adj_queen_binary": adj_q8_bin,
        "adj_inclusive": adj_inclusive,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "forecast_horizon_days": int(forecast_horizon_days),
        "satellite_observation_lag_days": SATELLITE_OBSERVATION_LAG_DAYS,
        "train_target_cutoff": train_target_cutoff.strftime("%Y-%m-%d"),
        "val_target_cutoff": val_target_cutoff.strftime("%Y-%m-%d"),
        "impute_medians": impute_medians,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "log1p_idx": log1p_idx,
        "log1p_cols": [feature_cols[i] for i in log1p_idx],
    }
