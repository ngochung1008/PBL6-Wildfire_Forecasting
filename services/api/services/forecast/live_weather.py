"""src/backend/services/forecast/live_weather.py
---------------------------------------------
Cầu nối thời tiết thời gian thực (Open-Meteo NWP) phục vụ dự báo ngày mai:
1. Gom cụm không gian 460 ô lưới Việt Nam thành ~32 điểm đại diện (1.4°).
2. Gọi Open-Meteo API 1 lượt (past_days=21, forecast_days=2, Asia/Ho_Chi_Minh).
3. Nội suy nghịch đảo khoảng cách IDW (k=3) về toàn bộ 460 ô lưới.
4. Tính chuỗi chỉ số FFMC (FWI Engine), chuẩn hóa đơn vị VPD/DSWRF/Rain/T2mMax.
5. Lưu bộ nhớ đệm 6 giờ tại `storage/cache/` giúp truy xuất Live < 0.5 giây.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from ml_pipeline.core.physics.fwi_engine import FWIEngine
from services.api.services.forecast.geo_utils import GridSpatialIndex
from ml_pipeline.core.config.settings import STORAGE_DIR

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
CACHE_TTL_SECONDS = 21600  # 6 giờ
VN_TZ = timezone(timedelta(hours=7))
CLUSTER_STEP_DEG = 1.4

DAILY_VARS = (
    "temperature_2m_max,relative_humidity_2m_min,precipitation_sum,"
    "shortwave_radiation_sum,cloud_cover_mean,wind_speed_10m_max,vapour_pressure_deficit_max"
)

CACHE_DIR = STORAGE_DIR / "cache"
CACHE_PARQUET = CACHE_DIR / "openmeteo_live_cache.parquet"
CACHE_META_JSON = CACHE_DIR / "openmeteo_live_meta.json"

_MEM_CACHE: Dict[str, Any] = {"df": None, "meta": None, "saved_ts": 0.0}


def get_vn_today_str() -> str:
    """Ngày hiện tại theo múi giờ Việt Nam (UTC+7), làm ngày phát bản tin Live."""
    return datetime.now(VN_TZ).date().strftime("%Y-%m-%d")


def _build_clusters_and_idw(spatial_index: GridSpatialIndex) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gom 460 ô lưới thành cụm đại diện và tạo ma trận trọng số IDW (460, N_c)."""
    lats = spatial_index.lats.astype(np.float64)
    lons = spatial_index.lons.astype(np.float64)
    buckets: Dict[Tuple[int, int], List[int]] = {}
    for idx, (lat, lon) in enumerate(zip(lats, lons)):
        key = (int(round(lat / CLUSTER_STEP_DEG)), int(round(lon / CLUSTER_STEP_DEG)))
        buckets.setdefault(key, []).append(idx)

    c_lats = np.array([float(np.mean(lats[idxs])) for idxs in buckets.values()], dtype=np.float64)
    c_lons = np.array([float(np.mean(lons[idxs])) for idxs in buckets.values()], dtype=np.float64)

    d2 = (lats[:, None] - c_lats[None, :]) ** 2 + (lons[:, None] - c_lons[None, :]) ** 2
    k = min(3, len(c_lats))
    nn_idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
    w_full = np.zeros((len(lats), len(c_lats)), dtype=np.float64)
    rows = np.arange(len(lats))[:, None]
    weights = 1.0 / (d2[rows, nn_idx] + 0.02)
    weights /= weights.sum(axis=1, keepdims=True)
    w_full[rows, nn_idx] = weights
    return c_lats, c_lons, w_full


def _clean_series(values: Optional[List[Any]], n_days: int, default_val: float) -> np.ndarray:
    """Chuyển chuỗi API có thể chứa None thành mảng float64 đã nội suy biên."""
    if not values:
        return np.full(n_days, default_val, dtype=np.float64)
    arr = pd.to_numeric(pd.Series(values[:n_days]), errors="coerce").ffill().bfill()
    return np.nan_to_num(arr.to_numpy(dtype=np.float64), nan=default_val)


def _fetch_openmeteo_clusters(c_lats: np.ndarray, c_lons: np.ndarray) -> List[Dict[str, Any]]:
    """Gọi Open-Meteo batch HTTP GET (past_days=21, forecast_days=2) cho toàn bộ cụm."""
    params = {
        "latitude": ",".join(f"{v:.4f}" for v in c_lats),
        "longitude": ",".join(f"{v:.4f}" for v in c_lons),
        "daily": DAILY_VARS,
        "past_days": 21,
        "forecast_days": 2,
        "timezone": "Asia/Ho_Chi_Minh",
    }
    resp = requests.get(OPEN_METEO_URL, params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    return payload if isinstance(payload, list) else [payload]


def _compute_cluster_daily_variables(
    cluster_items: List[Dict[str, Any]], issue_date_str: str
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Tính chuỗi ngày và các ma trận khí tượng `(N_c, T)` đồng bộ đơn vị dataset."""
    raw_dates = [str(d) for d in cluster_items[0]["daily"]["time"]]
    keep_indices = [i for i, d in enumerate(raw_dates) if d <= issue_date_str] or list(range(len(raw_dates)))
    dates = [raw_dates[i] for i in keep_indices]
    n_c, n_t = len(cluster_items), len(dates)
    keys = (
        "rh_min",
        "ffmc",
        "vpd_mean",
        "vpd_max_kpa",
        "dswrf",
        "tcdc_mean",
        "rain_mm",
        "rain_3d",
        "rain_sum_7d",
        "t2m_max",
        "t2m_max_7d",
        "wind_kmh",
    )
    mats = {k: np.zeros((n_c, n_t), dtype=np.float64) for k in keys}
    for ci, item in enumerate(cluster_items):
        daily = item.get("daily", {})
        tmax = _clean_series(daily.get("temperature_2m_max"), len(raw_dates), 28.0)[keep_indices]
        rh = np.clip(_clean_series(daily.get("relative_humidity_2m_min"), len(raw_dates), 65.0)[keep_indices], 5.0, 100.0)
        rain = np.maximum(_clean_series(daily.get("precipitation_sum"), len(raw_dates), 0.0)[keep_indices], 0.0)
        sw = np.maximum(_clean_series(daily.get("shortwave_radiation_sum"), len(raw_dates), 15.0)[keep_indices], 0.0)
        cloud = np.clip(_clean_series(daily.get("cloud_cover_mean"), len(raw_dates), 50.0)[keep_indices], 0.0, 100.0)
        wind = np.maximum(_clean_series(daily.get("wind_speed_10m_max"), len(raw_dates), 8.0)[keep_indices], 0.0)
        vpd_max = np.maximum(_clean_series(daily.get("vapour_pressure_deficit_max"), len(raw_dates), 1.2)[keep_indices], 0.0)

        ffmc_val = 80.0
        for ti in range(n_t):
            ffmc_val = float(FWIEngine.compute_ffmc(tmax[ti], rh[ti], wind[ti], rain[ti], ffmc_prev=ffmc_val))
            mats["ffmc"][ci, ti] = ffmc_val

        mats["rh_min"][ci] = rh
        mats["vpd_max_kpa"][ci] = vpd_max
        mats["vpd_mean"][ci] = vpd_max * 0.55
        mats["dswrf"][ci] = sw * (1e6 / 32400.0)
        mats["tcdc_mean"][ci] = cloud
        mats["rain_mm"][ci] = rain
        mats["rain_3d"][ci] = pd.Series(rain).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float64)
        mats["rain_sum_7d"][ci] = pd.Series(rain).rolling(7, min_periods=1).sum().to_numpy(dtype=np.float64)
        mats["t2m_max"][ci] = tmax
        mats["t2m_max_7d"][ci] = pd.Series(tmax).rolling(7, min_periods=1).max().to_numpy(dtype=np.float64)
        mats["wind_kmh"][ci] = wind

    return dates, mats


def _project_to_460_dataframe(
    spatial_index: GridSpatialIndex, w_idw: np.ndarray, dates: List[str], cluster_mats: Dict[str, np.ndarray]
) -> pd.DataFrame:
    """Nội suy IDW sang `460 x T` dòng sẵn sàng ghép với `merge_weather_forecast_rows`."""
    n_cells, n_t = len(spatial_index.grid_ids), len(dates)
    dt_vals = pd.to_datetime(dates).normalize()
    data: Dict[str, Any] = {
        "grid_id": np.repeat(np.array(spatial_index.grid_ids, dtype=object), n_t),
        "date": np.tile(dt_vals.to_numpy(), n_cells),
    }
    for col, c_mat in cluster_mats.items():
        data[col] = (w_idw @ c_mat).astype(np.float32).reshape(-1)
    return pd.DataFrame(data)


def _read_disk_cache(issue_date_str: str, allow_stale: bool = False) -> Optional[Tuple[pd.DataFrame, Dict[str, Any]]]:
    """Đọc cache từ đĩa nếu còn hạn TTL (6h) và đúng ngày phát tin."""
    if not (CACHE_PARQUET.exists() and CACHE_META_JSON.exists()):
        return None
    try:
        meta = json.loads(CACHE_META_JSON.read_text(encoding="utf-8"))
        age = time.time() - float(meta.get("fetched_epoch", 0.0))
        same_day = meta.get("issue_date") == issue_date_str
        if not allow_stale and (age > CACHE_TTL_SECONDS or not same_day):
            return None
        df = pd.read_parquet(CACHE_PARQUET)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        meta["cache_hit"] = True
        meta["cache_age_sec"] = round(age, 1)
        return df, meta
    except Exception:
        return None


def _write_disk_cache(df: pd.DataFrame, meta: Dict[str, Any]) -> None:
    """Ghi kết quả Open-Meteo ra `storage/cache/` phục vụ các lần truy vấn sau."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_PARQUET, index=False)
    CACHE_META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def get_live_openmeteo_forecast(
    spatial_index: GridSpatialIndex, force_refresh: bool = False
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Lấy ma trận khí tượng Live Open-Meteo cho 460 ô lưới (ưu tiên RAM -> đĩa 6h -> API)."""
    issue_date_str, now = get_vn_today_str(), time.time()
    mem_age = now - float(_MEM_CACHE["saved_ts"])
    if (not force_refresh and _MEM_CACHE["df"] is not None and mem_age <= CACHE_TTL_SECONDS
            and _MEM_CACHE["meta"].get("issue_date") == issue_date_str):
        return _MEM_CACHE["df"], dict(_MEM_CACHE["meta"], cache_hit=True, cache_age_sec=round(mem_age, 1))

    if not force_refresh:
        disk = _read_disk_cache(issue_date_str, allow_stale=False)
        if disk is not None:
            _MEM_CACHE.update({"df": disk[0], "meta": disk[1], "saved_ts": float(disk[1].get("fetched_epoch", now))})
            return disk

    try:
        c_lats, c_lons, w_idw = _build_clusters_and_idw(spatial_index)
        items = _fetch_openmeteo_clusters(c_lats, c_lons)
        dates, c_mats = _compute_cluster_daily_variables(items, issue_date_str)
        df = _project_to_460_dataframe(spatial_index, w_idw, dates, c_mats)
        meta: Dict[str, Any] = {
            "source": "Open-Meteo GFS/ECMWF Real-time API",
            "issue_date": dates[-1],
            "target_date": (pd.to_datetime(dates[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "window_days": len(dates),
            "n_clusters": int(len(c_lats)),
            "fetched_epoch": round(now, 2),
            "fetched_at_vn": datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S ICT"),
            "cache_hit": False,
        }
        _write_disk_cache(df, meta)
        _MEM_CACHE.update({"df": df, "meta": meta, "saved_ts": now})
        return df, meta
    except Exception as exc:
        stale = _read_disk_cache(issue_date_str, allow_stale=True)
        if stale is not None:
            stale[1]["fallback_reason"] = f"Dùng cache dự phòng do lỗi Open-Meteo: {exc}"
            return stale
        raise RuntimeError(f"Không thể kết nối Open-Meteo và chưa có cache khả dụng: {exc}") from exc
