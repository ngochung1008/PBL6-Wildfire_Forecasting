"""ml_pipeline/02_features/02_thermal_weather_features.py
----------------------------------------------------------
Chuyên đề 2: Đặc trưng Khí tượng Nhiệt - Ẩm - Gió - Bức xạ - Hạn hán từ ERA5-Land (2000–2026).

Ý nghĩa vật lý & công thức:
1. Nhiệt độ (°C): `t2m_max = max(t2m_06UTC, t2m_09UTC) - 273.15`, `t2m_mean = mean(...) - 273.15`.
2. Độ ẩm tương đối RH (%) từ nhiệt độ `T` và điểm sương `Td` (công thức Magnus-Tetens):
   `RH = 100 * exp(17.625 * Td / (243.04 + Td)) / exp(17.625 * T / (243.04 + T))`.
3. Chênh lệch áp suất hơi bão hòa `VPD (kPa) = 0.6108 * exp(17.27*T/(T+237.3)) * (1 - RH/100)`.
4. Tốc độ gió 10m (km/h): `wind_kmh = 3.6 * sqrt(u10^2 + v10^2)`.
5. Bức xạ mặt trời `ssrd_wm2`: `ssrd / 86400.0` (W/m²).
6. Chuỗi khô hạn liên tiếp (`consecutive_dry_days`, ngày có mưa < 1.0 mm) và tổng mưa 3/7/14/30 ngày.

Đầu vào: Ma trận `(T, N_cells)` hoặc DataFrame ERA5-Land theo ngày.
Đầu ra: Ma trận/DataFrame đầy đủ các biến khí tượng nhân quả `<= issue_date`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rh_from_t_td(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    """Tính độ ẩm tương đối RH (%) từ nhiệt độ T (°C) và điểm sương Td (°C)."""
    t = np.asarray(temp_c, dtype=np.float64)
    td = np.minimum(np.asarray(dewpoint_c, dtype=np.float64), t)
    es = np.exp((17.625 * t) / (243.04 + t))
    e = np.exp((17.625 * td) / (243.04 + td))
    rh = 100.0 * (e / np.maximum(es, 1e-8))
    return np.clip(rh, 5.0, 100.0).astype(np.float32)


def compute_vpd_kpa(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Tính VPD (kPa) theo công thức Tetens/Magnus chuẩn FAO-56."""
    t = np.asarray(temp_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 1.0, 100.0)
    es = 0.6108 * np.exp((17.27 * t) / (t + 237.3))
    vpd = es * (1.0 - rh / 100.0)
    return np.maximum(vpd, 0.0).astype(np.float32)


def _rolling_sum_2d(mat: np.ndarray, window: int) -> np.ndarray:
    """Tổng trượt nhân quả theo trục thời gian `axis=0` cho ma trận `(T, N_cells)`."""
    csum = np.cumsum(np.pad(mat.astype(np.float64), ((1, 0), (0, 0)), mode="constant"), axis=0)
    idx = np.arange(mat.shape[0])
    start = np.maximum(0, idx - window + 1)
    return (csum[idx + 1] - csum[start]).astype(np.float32)


def _rolling_max_2d(mat: np.ndarray, window: int) -> np.ndarray:
    """Cực đại trượt nhân quả theo trục thời gian `axis=0` cho ma trận `(T, N_cells)`."""
    padded = np.pad(mat, ((window - 1, 0), (0, 0)), mode="edge")
    views = np.lib.stride_tricks.sliding_window_view(padded, window_shape=window, axis=0)
    return views.max(axis=-1).astype(np.float32)


def compute_consecutive_dry_days_2d(rain_mm: np.ndarray, dry_threshold_mm: float = 1.0) -> np.ndarray:
    """Đếm số ngày khô hạn liên tiếp (`rain_mm < 1.0 mm`) cho toàn bộ `(T, N_cells)`."""
    t_len, n_cells = rain_mm.shape
    cdd = np.zeros((t_len, n_cells), dtype=np.int16)
    cur = np.zeros(n_cells, dtype=np.int16)
    for ti in range(t_len):
        is_dry = rain_mm[ti] < dry_threshold_mm
        cur = np.where(is_dry, cur + 1, 0).astype(np.int16)
        cdd[ti] = cur
    return cdd


def build_weather_rolling_panel(
    t2m_max: np.ndarray,
    t2m_mean: np.ndarray,
    rh_min: np.ndarray,
    wind_kmh: np.ndarray,
    rain_mm: np.ndarray,
    ssrd_wm2: np.ndarray,
) -> dict[str, np.ndarray]:
    """Tính toàn bộ biến trượt nhân quả 3/7/14/30 ngày và hạn hán từ ma trận ngày ERA5-Land."""
    vpd_mean = compute_vpd_kpa(t2m_mean, rh_min)
    rain_3d = _rolling_sum_2d(rain_mm, 3)
    rain_7d = _rolling_sum_2d(rain_mm, 7)
    rain_14d = _rolling_sum_2d(rain_mm, 14)
    rain_30d = _rolling_sum_2d(rain_mm, 30)
    t2m_max_7d = _rolling_max_2d(t2m_max, 7)
    cdd = compute_consecutive_dry_days_2d(rain_mm, dry_threshold_mm=1.0)
    aridity = (vpd_mean * (100.0 - rh_min) / (rain_3d + 1.0)).astype(np.float32)

    return {
        "t2m_max": t2m_max.astype(np.float32),
        "t2m_mean": t2m_mean.astype(np.float32),
        "rh_min": rh_min.astype(np.float32),
        "wind_kmh": wind_kmh.astype(np.float32),
        "ssrd_wm2": ssrd_wm2.astype(np.float32),
        "rain_mm": rain_mm.astype(np.float32),
        "vpd_mean": vpd_mean,
        "rain_3d": rain_3d,
        "rain_7d": rain_7d,
        "rain_14d": rain_14d,
        "rain_30d": rain_30d,
        "t2m_max_7d": t2m_max_7d,
        "consecutive_dry_days": cdd,
        "aridity_index": aridity,
    }
