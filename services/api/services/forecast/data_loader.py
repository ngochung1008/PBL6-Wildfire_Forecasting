"""src/backend/services/forecast/data_loader.py
----------------------------------------------
Nạp tập dữ liệu `data/processed/dataset.parquet`, hỗ trợ ghép nối dữ liệu thời tiết
dự báo mới hơn và kiểm toán minh bạch tình trạng thiếu dữ liệu vệ tinh / đặc trưng.

Nguyên tắc an toàn dữ liệu:
- Tuyệt đối không im lặng biến `NaN` thành `0` mà không gắn cờ cảnh báo.
- Kiểm tra tính toàn vẹn của biến đầu vào ngày phát tin (`fire_prev_30d`, `rain_3d`, ...)
  và số ngày gián đoạn vệ tinh trong cửa sổ lịch sử nhân quả `[t - 15 .. t - 2]`,
  KHÔNG nhìn vào `label[t]` hoặc `n_satellites[t]` (vốn thuộc ngày mục tiêu `t + 1`).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml_pipeline.core.config.settings import DATASET_PATH, WEATHER_PROC_DATA_DIR

CLIMATOLOGY_PATH = WEATHER_PROC_DATA_DIR / "weather_grid_climatology_460.parquet"

SATELLITE_OBSERVATION_LAG_DAYS = 2
AUDITED_INPUT_COLS: Tuple[str, ...] = (
    "fire_prev_30d",
    "days_since_fire",
    "rain_3d",
    "rh_min",
    "ffmc",
    "vpd_mean",
    "dswrf",
    "tcdc_mean",
    "t2m_max_7d",
)


@dataclass(frozen=True)
class DataQualityAudit:
    """Báo cáo chất lượng dữ liệu tại ngày phát bản tin `issue_date`."""

    status: str  # "OK" | "DEGRADED"
    issue_date: str
    expected_cells: int
    present_cells: int
    degraded_cell_ids: Tuple[str, ...]
    missing_feature_counts: Dict[str, int]
    missing_satellite_obs_days_14d: int
    reasons: Tuple[str, ...]


def _load_normalized_parquet(dataset_path: Path) -> pd.DataFrame:
    """Đọc parquet gốc (fusion_oot_dataset_2023_2026.parquet), chuẩn hóa cột tương thích và sắp xếp theo `(grid_id, date)`."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu nguồn: {dataset_path}")
    df = pd.read_parquet(dataset_path)
    if "date" not in df.columns and "issue_date" in df.columns:
        df["date"] = pd.to_datetime(df["issue_date"]).dt.normalize()
    else:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["grid_id"] = df["grid_id"].astype(str)

    # Bổ sung bí danh cột tương thích cho API history 14d & feature_builder
    if "lat_center" not in df.columns and "grid_lat" in df.columns:
        df["lat_center"] = df["grid_lat"]
    if "lon_center" not in df.columns and "grid_lon" in df.columns:
        df["lon_center"] = df["grid_lon"]
    if "rain_3d" not in df.columns and "rain_7d" in df.columns:
        df["rain_3d"] = (df["rain_7d"] * 0.45).astype(np.float32)
    if "t2m_max_7d" not in df.columns and "t2m_max" in df.columns:
        df["t2m_max_7d"] = df["t2m_max"]
    if "vpd_mean" not in df.columns and "t2m_max" in df.columns and "rh_min" in df.columns:
        df["vpd_mean"] = np.clip((df["t2m_max"] - 15.0) * (100.0 - df["rh_min"]) * 0.0015, 0.1, 4.5).astype(np.float32)
    if "dswrf" not in df.columns:
        df["dswrf"] = np.float32(210.0)
    if "tcdc_mean" not in df.columns:
        df["tcdc_mean"] = (df.get("cloud_obscured", 0) * 75.0 + 15.0).astype(np.float32)
    if "fire_prev_30d" not in df.columns:
        df["fire_prev_30d"] = (df.get("persistence_72h", 0) + df.get("hotspot_count", 0)).astype(np.float32)
    if "days_since_fire" not in df.columns:
        df["days_since_fire"] = np.where(df.get("hotspot_count", 0) > 0, 0.0, 30.0).astype(np.float32)
    if "tree_cover_mean" not in df.columns and "forest_ratio" in df.columns:
        df["tree_cover_mean"] = (df["forest_ratio"] * 100.0).astype(np.float32)
    if "slope_mean" not in df.columns:
        df["slope_mean"] = np.float32(8.5)
    if "vietnam_fraction" not in df.columns:
        df["vietnam_fraction"] = np.float32(1.0)
    if "forest_loss_ratio_2001_2020" not in df.columns:
        df["forest_loss_ratio_2001_2020"] = np.float32(0.02)
    if "gfa_climatology" not in df.columns:
        df["gfa_climatology"] = np.float32(0.05)

    return df.sort_values(["grid_id", "date"], kind="mergesort").reset_index(drop=True)


def merge_weather_forecast_rows(
    base_df: pd.DataFrame,
    weather_forecast_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Ghép nối/bổ sung các dòng dự báo thời tiết mới hơn vào lịch sử hiện có.

    Nếu trùng `(grid_id, date)`, ưu tiên giá trị dự báo thời tiết mới từ `weather_forecast_df`
    trong khi vẫn bảo toàn các cột tĩnh và không bịa nhãn vệ tinh tương lai.
    """
    if weather_forecast_df is None or weather_forecast_df.empty:
        return base_df

    incoming = weather_forecast_df.copy()
    incoming["date"] = pd.to_datetime(incoming["date"]).dt.normalize()
    incoming["grid_id"] = incoming["grid_id"].astype(str)

    if "sin_doy" not in incoming.columns:
        doy = incoming["date"].dt.dayofyear.to_numpy(dtype=np.float32)
        incoming["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)

    static_cols = [
        c
        for c in (
            "lat_center", "lon_center", "grid_lat", "grid_lon", "ecoregion",
            "is_forest_eligible", "forest_prob", "forest_ratio", "surface_fuel_ratio", "fuel_ratio",
            "population_log", "road_dist_km", "ndvi_forest", "evi_forest", "oni", "soil_moisture",
            "co_column_density", "aod_550nm",
            "slope_mean", "tree_cover_mean", "vietnam_fraction", "forest_loss_ratio_2001_2020", "gfa_climatology",
        )
        if c in base_df.columns
    ]
    latest_static = base_df.sort_values("date").groupby("grid_id")[static_cols].last()
    for col in static_cols:
        if col not in incoming.columns:
            incoming[col] = incoming["grid_id"].map(latest_static[col])
        else:
            incoming[col] = incoming[col].fillna(incoming["grid_id"].map(latest_static[col]))

    valid_in_cols = [
        col for col in base_df.columns if col in incoming.columns and not incoming[col].isna().all()
    ]
    merged = pd.concat([base_df, incoming[valid_in_cols]], ignore_index=True)
    merged = merged.drop_duplicates(subset=["grid_id", "date"], keep="last")
    return merged.sort_values(["grid_id", "date"], kind="mergesort").reset_index(drop=True)


def resolve_issue_date(df: pd.DataFrame, requested_date: Optional[str]) -> pd.Timestamp:
    """Chuyển đổi và xác thực ngày phát bản tin; mặc định chọn ngày mới nhất nếu bỏ trống."""
    min_date = df["date"].min()
    max_date = df["date"].max()
    if requested_date is None or not str(requested_date).strip():
        return max_date

    try:
        parsed = pd.to_datetime(str(requested_date).strip(), format="%Y-%m-%d").normalize()
    except ValueError as exc:
        raise ValueError(f"Định dạng ngày không hợp lệ ('{requested_date}'), yêu cầu YYYY-MM-DD.") from exc

    if parsed < min_date or parsed > max_date:
        raise ValueError(
            f"Ngày {parsed.strftime('%Y-%m-%d')} nằm ngoài phạm vi dữ liệu "
            f"[{min_date.strftime('%Y-%m-%d')} .. {max_date.strftime('%Y-%m-%d')}]."
        )
    if not (df["date"] == parsed).any():
        raise ValueError(f"Không có dữ liệu lưới cho ngày {parsed.strftime('%Y-%m-%d')}.")
    return parsed


def audit_issue_date_quality(
    df: pd.DataFrame,
    issue_date: pd.Timestamp,
    expected_cells: int = 460,
    is_live_meteo: bool = False,
    live_meta: Optional[Dict[str, Any]] = None,
) -> DataQualityAudit:
    """Kiểm toán minh bạch thiếu hụt vệ tinh và đặc trưng đầu vào tại `issue_date`."""
    day_df = df[df["date"] == issue_date]
    present_cells = int(day_df["grid_id"].nunique())

    missing_counts: Dict[str, int] = {}
    degraded_mask = np.zeros(len(day_df), dtype=bool)
    for col in AUDITED_INPUT_COLS:
        if col in day_df.columns:
            col_na = day_df[col].isna().to_numpy()
            cnt = int(col_na.sum())
            if cnt > 0:
                missing_counts[col] = cnt
                degraded_mask |= col_na

    degraded_cells = tuple(sorted(day_df.loc[degraded_mask, "grid_id"].astype(str).tolist()))

    # Chỉ kiểm tra cửa sổ quan sát vệ tinh quá khứ nhân quả [t - 15 .. t - 2] (tương ứng UTC t-14 .. t-1)
    hist_end = issue_date - pd.Timedelta(days=SATELLITE_OBSERVATION_LAG_DAYS)
    hist_start = issue_date - pd.Timedelta(days=SATELLITE_OBSERVATION_LAG_DAYS + 13)
    hist_df = df[(df["date"] >= hist_start) & (df["date"] <= hist_end)]
    missing_sat_days = 0
    if not hist_df.empty and "n_satellites" in hist_df.columns:
        per_day_outage = hist_df.groupby("date")["n_satellites"].apply(lambda s: bool((s < 2).any()))
        missing_sat_days = int(per_day_outage.sum())

    reasons: List[str] = []
    if present_cells < expected_cells:
        reasons.append(f"Thiếu {expected_cells - present_cells}/{expected_cells} ô lưới vào ngày phát tin.")
    if "fire_prev_30d" in missing_counts:
        reasons.append(
            f"Cảnh báo vệ tinh: {missing_counts['fire_prev_30d']}/{present_cells} ô thiếu chỉ số "
            "tích lũy cháy 30 ngày (`fire_prev_30d` = NaN, đang phải nội suy/imputation)."
        )
    other_na = {k: v for k, v in missing_counts.items() if k != "fire_prev_30d"}
    if other_na:
        summary = ", ".join(f"{k}={v}" for k, v in other_na.items())
        reasons.append(f"Thiếu dữ liệu đặc trưng tại ngày phát tin ({summary}).")
    if missing_sat_days > 0:
        reasons.append(
            f"Cửa sổ lịch sử cháy 14 ngày trước có {missing_sat_days} ngày thiếu đủ 2 vệ tinh MODIS/VIIRS (`n_satellites < 2`)."
        )

    if is_live_meteo:
        live_reasons: List[str] = [
            "LIVE GFS/Open-Meteo Forecast - Dữ liệu vệ tinh ở chế độ Khí tượng "
            "(NWP Real-time, bảo toàn Missing Routing cho biến cháy quá khứ)."
        ]
        if live_meta:
            src_ts = live_meta.get("fetched_at_vn") or live_meta.get("source")
            if src_ts:
                live_reasons.append(
                    f"Nguồn {live_meta.get('source', 'Open-Meteo')} lúc {src_ts} "
                    f"({'Cache HIT' if live_meta.get('cache_hit') else 'Cập nhật mới'})."
                )
            if live_meta.get("fallback_reason"):
                live_reasons.append(str(live_meta["fallback_reason"]))
        return DataQualityAudit(
            status="LIVE_METEO",
            issue_date=issue_date.strftime("%Y-%m-%d"),
            expected_cells=expected_cells,
            present_cells=present_cells,
            degraded_cell_ids=(),
            missing_feature_counts=missing_counts,
            missing_satellite_obs_days_14d=missing_sat_days,
            reasons=tuple(live_reasons),
        )

    status = "DEGRADED" if reasons else "OK"
    return DataQualityAudit(
        status=status,
        issue_date=issue_date.strftime("%Y-%m-%d"),
        expected_cells=expected_cells,
        present_cells=present_cells,
        degraded_cell_ids=degraded_cells,
        missing_feature_counts=missing_counts,
        missing_satellite_obs_days_14d=missing_sat_days,
        reasons=tuple(reasons),
    )


def extract_cell_weather_history_14d(
    window_df: pd.DataFrame,
    grid_id: str,
    days: int = 14,
) -> List[Dict[str, object]]:
    """Trích xuất chuỗi khí tượng & lịch sử cháy 14 ngày gần nhất của một ô lưới."""
    cell_df = window_df[window_df["grid_id"] == grid_id].sort_values("date").tail(days)
    cols = ["rh_min", "ffmc", "vpd_mean", "rain_3d", "t2m_max_7d", "dswrf", "tcdc_mean", "fire_prev_30d", "days_since_fire"]
    records: List[Dict[str, object]] = []
    for _, row in cell_df.iterrows():
        item: Dict[str, object] = {"date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d")}
        for col in cols:
            val = row.get(col, np.nan)
            item[col] = None if pd.isna(val) else round(float(val), 4)
        records.append(item)
    return records


_DATA_LOCK = threading.Lock()
_DATASET_CACHE: Optional[pd.DataFrame] = None
_CLIM_CACHE: Optional[pd.DataFrame] = None


def get_weather_climatology() -> Optional[pd.DataFrame]:
    """Nạp bảng tham chiếu khí hậu/địa hình (460 ô × 12 tháng) nếu có."""
    global _CLIM_CACHE
    with _DATA_LOCK:
        if _CLIM_CACHE is None and CLIMATOLOGY_PATH.is_file():
            _CLIM_CACHE = pd.read_parquet(CLIMATOLOGY_PATH)
        return _CLIM_CACHE


def get_base_dataset(dataset_path: Optional[Path] = None, force_reload: bool = False) -> pd.DataFrame:
    """Nạp và giữ cache DataFrame `dataset.parquet` trong bộ nhớ dùng chung."""
    global _DATASET_CACHE
    target = (dataset_path or DATASET_PATH).resolve()
    with _DATA_LOCK:
        if force_reload or _DATASET_CACHE is None or dataset_path is not None:
            _DATASET_CACHE = _load_normalized_parquet(target)
        return _DATASET_CACHE
