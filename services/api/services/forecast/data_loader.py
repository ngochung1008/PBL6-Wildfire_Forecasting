"""services/api/services/forecast/data_loader.py
----------------------------------------------
Nạp tập dữ liệu chuẩn Quốc gia `0.10°` (`fusion_oot_dataset_010_2023_2026.parquet`, 2.793 ô × 1.413 ngày)
với cơ chế truy vấn cửa sổ 15 ngày qua **PyArrow Dataset Predicate Pushdown** (khởi động < 0.2s, RAM thấp),
tự động fallback sang `fusion_oot_010_recent_compact.parquet` hoặc `vietnam_2793_commercial_alerts.parquet`
trên máy đồng đội không lưu tệp 1 GB, hỗ trợ ghép dữ liệu thời tiết + CAMS Live và kiểm toán minh bạch.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ml_pipeline.core.config.settings import (
    CLIMATOLOGY_010_PATH,
    COMMERCIAL_ALERTS_010_PARQUET_PATH,
    DATASET_PATH,
    FUSION_OOT_010_COMPACT_PATH,
    FUSION_OOT_010_DATASET_PATH,
    WEATHER_PROC_DATA_DIR,
)

LEGACY_CLIMATOLOGY_PATH = WEATHER_PROC_DATA_DIR / "weather_grid_climatology_460.parquet"

SATELLITE_OBSERVATION_LAG_DAYS = 2
AUDITED_INPUT_COLS: Tuple[str, ...] = (
    "fire_prev_30d",
    "days_since_fire",
    "rain_3d",
    "rh_min",
    "ffmc",
    "vpd_mean",
    "t2m_max_7d",
)


@dataclass(frozen=True)
class DataQualityAudit:
    """Báo cáo chất lượng dữ liệu tại ngày phát bản tin `issue_date`."""

    status: str  # "OK" | "DEGRADED" | "LIVE_METEO"
    issue_date: str
    expected_cells: int
    present_cells: int
    degraded_cell_ids: Tuple[str, ...]
    missing_feature_counts: Dict[str, int]
    missing_satellite_obs_days_14d: int
    reasons: Tuple[str, ...]


def _resolve_active_parquet_path(override_path: Optional[Path] = None) -> Path:
    if override_path is not None:
        return override_path.resolve()
    for candidate in (
        FUSION_OOT_010_DATASET_PATH,
        FUSION_OOT_010_COMPACT_PATH,
        DATASET_PATH,
        COMMERCIAL_ALERTS_010_PARQUET_PATH,
    ):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu nguồn 0.10°: {FUSION_OOT_010_DATASET_PATH}")


def _normalize_slice_df(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa cột ngày và các cột bí danh trên một cửa sổ dữ liệu `0.10°`."""
    if df.empty:
        return df
    out = df.copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    elif "issue_date" in out.columns:
        out["date"] = pd.to_datetime(out["issue_date"]).dt.normalize()
    elif "timestamp" in out.columns:
        out["date"] = pd.to_datetime(out["timestamp"]).dt.normalize()
    else:
        out["date"] = pd.Timestamp("2026-11-13")

    if "issue_date" not in out.columns:
        out["issue_date"] = out["date"]

    def _num_s(col_name: str, default: float = 0.0) -> pd.Series:
        if col_name in out.columns:
            return pd.to_numeric(out[col_name], errors="coerce").fillna(default).astype(np.float32)
        return pd.Series(default, index=out.index, dtype=np.float32)

    out["grid_id"] = out["grid_id"].astype(str)
    if "lat_center" not in out.columns and "grid_lat" in out.columns:
        out["lat_center"] = out["grid_lat"]
    if "lon_center" not in out.columns and "grid_lon" in out.columns:
        out["lon_center"] = out["grid_lon"]
    if "rain_3d" not in out.columns and "rain_sum_7d" in out.columns:
        out["rain_3d"] = (_num_s("rain_sum_7d", 0.0) * 0.45).astype(np.float32)
    if "t2m_max_7d" not in out.columns and "t2m_max" in out.columns:
        out["t2m_max_7d"] = out["t2m_max"]
    if "vpd_mean" not in out.columns and "vpd_max_kpa" in out.columns:
        out["vpd_mean"] = (_num_s("vpd_max_kpa", 1.0) * 0.72).astype(np.float32)
    if "dswrf" not in out.columns:
        out["dswrf"] = _num_s("ssrd_wm2", 205.0)
    if "tcdc_mean" not in out.columns:
        out["tcdc_mean"] = (_num_s("cloud_obscured", 0.0) * 70.0 + 18.0).astype(np.float32)
    if "fire_prev_30d" not in out.columns:
        out["fire_prev_30d"] = _num_s("persistence_72h", 0.0)
    if "days_since_fire" not in out.columns:
        hs = _num_s("hotspot_count", 0.0).to_numpy()
        f7 = _num_s("fire_self_7d", 0.0).to_numpy()
        f30 = _num_s("fire_prev_30d", 0.0).to_numpy()
        out["days_since_fire"] = np.where(hs > 0, 0.0, np.where(f7 > 0, 3.0, np.where(f30 > 0, 15.0, 30.0))).astype(np.float32)

    return out.sort_values(["grid_id", "date"], kind="mergesort").reset_index(drop=True)


_DATA_LOCK = threading.RLock()
_DATE_BOUNDS_CACHE: Optional[Tuple[Path, pd.Timestamp, pd.Timestamp, Set[pd.Timestamp], str, bool]] = None
_WINDOW_LRU: "OrderedDict[Tuple[str, str, int], pd.DataFrame]" = OrderedDict()
_BASE_SLICE_CACHE: Optional[pd.DataFrame] = None
_CLIM_CACHE: Optional[pd.DataFrame] = None


def _ensure_date_metadata(parquet_path: Optional[Path] = None) -> Tuple[Path, pd.Timestamp, pd.Timestamp, Set[pd.Timestamp], str, bool]:
    """Đọc duy nhất cột ngày từ Parquet metadata (< 150 ms) để biết khoảng ngày hợp lệ mà không tốn RAM."""
    global _DATE_BOUNDS_CACHE
    target = _resolve_active_parquet_path(parquet_path)
    with _DATA_LOCK:
        if _DATE_BOUNDS_CACHE is not None and _DATE_BOUNDS_CACHE[0] == target:
            return _DATE_BOUNDS_CACHE

        schema = pq.read_schema(target)
        col_names = set(schema.names)
        date_col = "issue_date" if "issue_date" in col_names else ("date" if "date" in col_names else "timestamp")
        field_type = schema.field(date_col).type
        is_string_col = str(field_type) in ("string", "large_string", "utf8")

        tbl = pq.read_table(target, columns=[date_col])
        uniq_raw = tbl.column(0).unique().to_pylist()
        valid_dates = {pd.to_datetime(v).normalize() for v in uniq_raw if v is not None}
        if not valid_dates:
            valid_dates = {pd.Timestamp("2026-11-13")}
        min_dt = min(valid_dates)
        max_dt = max(valid_dates)
        _DATE_BOUNDS_CACHE = (target, min_dt, max_dt, valid_dates, date_col, is_string_col)
        return _DATE_BOUNDS_CACHE


def get_dataset_date_bounds(dataset_path: Optional[Path] = None) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Trả về `(min_date, max_date)` của tập dữ liệu `0.10°` hiện hành."""
    _, min_dt, max_dt, _, _, _ = _ensure_date_metadata(dataset_path)
    return min_dt, max_dt


def resolve_issue_date_fast(requested_date: Optional[str], dataset_path: Optional[Path] = None) -> pd.Timestamp:
    """Xác thực ngày phát tin trên tập dữ liệu `0.10°` mà không cần nạp toàn bộ 3.95M dòng."""
    _, min_date, max_date, valid_dates, _, _ = _ensure_date_metadata(dataset_path)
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
    if parsed not in valid_dates:
        # Nếu dùng bảng compact, chọn ngày gần nhất không vượt quá parsed hoặc báo lỗi rõ ràng
        earlier = [d for d in valid_dates if d <= parsed]
        if not earlier:
            raise ValueError(f"Không có dữ liệu lưới cho ngày {parsed.strftime('%Y-%m-%d')}.")
        raise ValueError(f"Không có dữ liệu lưới cho ngày {parsed.strftime('%Y-%m-%d')}.")
    return parsed


def load_window_for_issue_date(
    issue_date: pd.Timestamp,
    window_days: int = 16,
    dataset_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Truy vấn cửa sổ `[issue_date - window_days .. issue_date]` bằng PyArrow Predicate Pushdown."""
    target, _, _, _, date_col, is_string_col = _ensure_date_metadata(dataset_path)
    end_ts = pd.Timestamp(issue_date).normalize()
    start_ts = end_ts - pd.Timedelta(days=window_days)
    cache_key = (str(target), end_ts.strftime("%Y-%m-%d"), int(window_days))

    with _DATA_LOCK:
        if cache_key in _WINDOW_LRU:
            _WINDOW_LRU.move_to_end(cache_key)
            return _WINDOW_LRU[cache_key]

    dset = ds.dataset(target, format="parquet")
    if is_string_col:
        filt = (ds.field(date_col) >= start_ts.strftime("%Y-%m-%d")) & (ds.field(date_col) <= end_ts.strftime("%Y-%m-%d"))
    else:
        filt = (ds.field(date_col) >= start_ts) & (ds.field(date_col) <= end_ts)

    slice_df = _normalize_slice_df(dset.to_table(filter=filt).to_pandas())

    with _DATA_LOCK:
        _WINDOW_LRU[cache_key] = slice_df
        if len(_WINDOW_LRU) > 10:
            _WINDOW_LRU.popitem(last=False)
    return slice_df


def resolve_issue_date(df: pd.DataFrame, requested_date: Optional[str]) -> pd.Timestamp:
    """Chuyển đổi và xác thực ngày phát bản tin trên một DataFrame đã nạp sẵn."""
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


def merge_weather_forecast_rows(
    base_df: pd.DataFrame,
    weather_forecast_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Ghép nối dòng thời tiết + khí dung CAMS + điểm nóng NRT Live vào cửa sổ lịch sử 14 ngày."""
    if weather_forecast_df is None or weather_forecast_df.empty:
        return base_df

    incoming = _normalize_slice_df(weather_forecast_df)
    if base_df is None or base_df.empty:
        return incoming

    static_cols = [
        c
        for c in (
            "lat_center", "lon_center", "grid_lat", "grid_lon", "ecoregion", "ecoregion_code",
            "is_forest_eligible", "forest_prob", "forest_ratio", "dense_forest_ratio",
            "surface_fuel_ratio", "fuel_ratio", "fuel_prob_mean", "hansen_loss_post2021_ratio",
            "elevation_mean", "slope_mean", "seasonal_fire_climatology", "oni_lag1m",
            "population", "population_density_km2", "population_log",
            "road_length_km", "road_segment_count", "road_density_km_per_km2",
            "forest_access_road_density", "forest_edge_interface", "forest_edge_road_density",
            "forest_edge_access_road_density", "forest_interior_road_density", "road_dist_km",
        )
        if c in base_df.columns
    ]
    latest_static = base_df.sort_values("date").groupby("grid_id")[static_cols].last()
    for col in static_cols:
        if col not in incoming.columns:
            incoming[col] = incoming["grid_id"].map(latest_static[col])
        else:
            incoming[col] = incoming[col].fillna(incoming["grid_id"].map(latest_static[col]))

    # Kết hợp đầy đủ các cột có dữ liệu thực tế của cả base_df và incoming (tránh Pandas FutureWarning all-NA)
    union_cols = [
        c
        for c in dict.fromkeys([*base_df.columns, *incoming.columns])
        if (c in base_df.columns and not base_df[c].isna().all())
        or (c in incoming.columns and not incoming[c].isna().all())
    ]
    b_sub = base_df[[c for c in union_cols if c in base_df.columns]]
    i_sub = incoming[[c for c in union_cols if c in incoming.columns]]
    merged = pd.concat([b_sub, i_sub], ignore_index=True)
    merged = merged.drop_duplicates(subset=["grid_id", "date"], keep="last")
    return merged.sort_values(["grid_id", "date"], kind="mergesort").reset_index(drop=True)


def audit_issue_date_quality(
    df: pd.DataFrame,
    issue_date: pd.Timestamp,
    expected_cells: int = 2793,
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

    hist_end = issue_date - pd.Timedelta(days=SATELLITE_OBSERVATION_LAG_DAYS)
    hist_start = issue_date - pd.Timedelta(days=SATELLITE_OBSERVATION_LAG_DAYS + 13)
    hist_df = df[(df["date"] >= hist_start) & (df["date"] <= hist_end)]
    missing_sat_days = 0
    if not hist_df.empty and "n_satellites" in hist_df.columns:
        per_day_outage = hist_df.groupby("date")["n_satellites"].apply(lambda s: bool((s < 2).any()))
        missing_sat_days = int(per_day_outage.sum())

    if is_live_meteo:
        live_reasons: List[str] = [
            "LIVE Real-Time Mode (0.10°): Đồng bộ trực tuyến Open-Meteo Forecast + Open-Meteo Air Quality (CAMS) + NASA FIRMS VIIRS NRT."
        ]
        if live_meta:
            upd_utc = live_meta.get("last_updated_utc") or live_meta.get("fetched_at_vn")
            if upd_utc:
                live_reasons.append(
                    f"Cập nhật lúc {upd_utc} ({'Cache TTL 30m HIT' if live_meta.get('cache_hit') else 'Kéo trực tiếp mới'})."
                )
            if live_meta.get("viirs_hotspot_cells") is not None:
                live_reasons.append(
                    f"Quét FIRMS VIIRS 375m NRT: {live_meta.get('viirs_raw_points', 0)} điểm nóng trên {live_meta.get('viirs_hotspot_cells', 0)} ô lưới 0.10°."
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

    reasons: List[str] = []
    if present_cells < expected_cells:
        reasons.append(f"Thiếu {expected_cells - present_cells}/{expected_cells} ô lưới vào ngày phát tin.")
    if missing_counts:
        summary = ", ".join(f"{k}={v}" for k, v in missing_counts.items())
        reasons.append(f"Thiếu dữ liệu đặc trưng tại ngày phát tin ({summary}).")
    if missing_sat_days > 0:
        reasons.append(f"Cửa sổ lịch sử 14 ngày trước có {missing_sat_days} ngày thiếu quan sát vệ tinh.")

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
    """Trích xuất chuỗi khí tượng, khí dung CAMS & lịch sử cháy 14 ngày gần nhất của một ô lưới `0.10°`."""
    cell_df = window_df[window_df["grid_id"] == grid_id].sort_values("date").tail(days)
    cols = [
        "rh_min",
        "ffmc",
        "vpd_mean",
        "rain_3d",
        "t2m_max_7d",
        "dswrf",
        "tcdc_mean",
        "fire_prev_30d",
        "days_since_fire",
        "pm2_5_mean",
        "aod_mean",
    ]
    records: List[Dict[str, object]] = []
    for _, row in cell_df.iterrows():
        item: Dict[str, object] = {"date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d")}
        for col in cols:
            val = row.get(col, np.nan)
            item[col] = None if pd.isna(val) else round(float(val), 4)
        records.append(item)
    return records


def get_weather_climatology() -> Optional[pd.DataFrame]:
    """Nạp bảng nền khí hậu pre-2023 cho lưới `0.10°` (2.793 ô × 12 tháng)."""
    global _CLIM_CACHE
    with _DATA_LOCK:
        if _CLIM_CACHE is None:
            if CLIMATOLOGY_010_PATH.is_file():
                _CLIM_CACHE = pd.read_parquet(CLIMATOLOGY_010_PATH)
            elif LEGACY_CLIMATOLOGY_PATH.is_file():
                _CLIM_CACHE = pd.read_parquet(LEGACY_CLIMATOLOGY_PATH)
        return _CLIM_CACHE


def get_base_dataset(dataset_path: Optional[Path] = None, force_reload: bool = False) -> pd.DataFrame:
    """Trả về cửa sổ 16 ngày gần nhất của tập `0.10°` (giữ RAM thấp) hoặc đọc tệp chỉ định trong unit test."""
    global _BASE_SLICE_CACHE
    if dataset_path is not None:
        return _normalize_slice_df(pd.read_parquet(dataset_path))
    with _DATA_LOCK:
        if force_reload or _BASE_SLICE_CACHE is None:
            _, _, max_dt, _, _, _ = _ensure_date_metadata()
            _BASE_SLICE_CACHE = load_window_for_issue_date(max_dt, window_days=16)
        return _BASE_SLICE_CACHE
