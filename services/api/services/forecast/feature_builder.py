"""services/api/services/forecast/feature_builder.py
---------------------------------------------------
Trích xuất vector 23 đặc trưng nhân quả (`WEATHER_CAUSAL_FEATURES`) cho Model 4,
đặc trưng dị thường nhiệt cho Model 3, mật độ rừng Model 1 và chuỗi 14 ngày.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from ml_pipeline.models.weather_risk.weather_features import build_weather_feature_matrix
from services.api.core.model_registry import MultiModalBundle
from services.api.services.forecast.geo_utils import GridSpatialIndex


@dataclass
class DailyFeaturePack:
    """Bộ ma trận đặc trưng Multi-Modal và dữ liệu thô đi kèm tại `issue_date`."""

    issue_date: pd.Timestamp
    today_df: pd.DataFrame
    weather_X: pd.DataFrame
    feature_matrix: np.ndarray  # (460, 23) float32
    forest_density: np.ndarray  # (460,) float32
    window_df: pd.DataFrame


def build_daily_feature_pack(
    df: pd.DataFrame,
    issue_date: pd.Timestamp,
    bundle: MultiModalBundle,
    spatial_index: GridSpatialIndex,
) -> DailyFeaturePack:
    """Cắt cửa sổ `<= issue_date` gồm 14 ngày và dựng ma trận đầu vào cho 460 ô lưới."""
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

    # Điền tọa độ chuẩn từ spatial_index nếu ngày live/thiếu bị NaN
    lat_map = {c.grid_id: c.lat_center for c in spatial_index.cells}
    lon_map = {c.grid_id: c.lon_center for c in spatial_index.cells}
    today_df["lat_center"] = pd.to_numeric(today_df.get("lat_center"), errors="coerce").fillna(
        today_df["grid_id"].map(lat_map)
    )
    today_df["lon_center"] = pd.to_numeric(today_df.get("lon_center"), errors="coerce").fillna(
        today_df["grid_id"].map(lon_map)
    )

    weather_X = build_weather_feature_matrix(today_df, static_cells_df=bundle.static_cells_df)
    feature_matrix = weather_X.to_numpy(dtype=np.float32)

    forest_density = np.array(
        [
            bundle.forest_mask_map.get(c.grid_id, float(c.forest_ratio))
            for c in spatial_index.cells
        ],
        dtype=np.float32,
    )

    def _num_col(col_name: str, default_val: float) -> pd.Series:
        if col_name in today_df.columns:
            return pd.to_numeric(today_df[col_name], errors="coerce").fillna(default_val).astype(np.float32)
        return pd.Series(default_val, index=today_df.index, dtype=np.float32)

    # Bổ sung cột nhiệt fallback từ cửa sổ lịch sử cho Model 3 (Thermal Anomaly)
    if "frp_today_mw" not in today_df.columns:
        today_df["frp_today_mw"] = (_num_col("fire_frp_max_7d", 0.0) * 0.25).astype(np.float32)
    if "px_today" not in today_df.columns:
        today_df["px_today"] = (_num_col("fire_history_3d", 0.0) * 0.33).astype(np.float32)
    if "frp_rolling_3d_max" not in today_df.columns:
        today_df["frp_rolling_3d_max"] = _num_col("fire_frp_max_7d", 0.0)
    if "contextual_delta_bt_k" not in today_df.columns:
        t2m = _num_col("t2m_max_7d", 30.0)
        today_df["contextual_delta_bt_k"] = np.clip((t2m - 30.0) * 0.65, -10.0, 25.0).astype(np.float32)

    return DailyFeaturePack(
        issue_date=issue_date,
        today_df=today_df,
        weather_X=weather_X,
        feature_matrix=feature_matrix,
        forest_density=forest_density,
        window_df=window_df,
    )
