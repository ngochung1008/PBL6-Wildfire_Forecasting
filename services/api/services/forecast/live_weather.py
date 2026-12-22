"""services/api/services/forecast/live_weather.py
---------------------------------------------
Cầu nối Giám sát Thời gian thực thật (`Live Real-Time Mode`) cho 2.793 ô lưới chuẩn Quốc gia `0.10°`:
1. Gom cụm không gian 2.793 ô đất liền Việt Nam thành ~52 tâm cụm đại diện (`0.95°`).
2. Kéo thời tiết thực tế & dự báo từ **Open-Meteo Forecast API** (`past_days=15, forecast_days=2`).
3. Kéo chất lượng không khí & khí dung thực tế (`PM2.5`, `PM10`, `CO`, `AOD`) từ **Open-Meteo Air Quality API (CAMS)**.
4. Kéo điểm nóng vệ tinh **NASA FIRMS VIIRS 375m NRT** (24h gần nhất + DB RealtimeHotspot), lọc nguồn nhiệt công nghiệp
   và ánh xạ trực tiếp về ô lưới `0.10°` (`VN_010_LLLL_LLLLL`).
5. Tính đầy đủ bộ 6 chỉ số Canadian FWI (`FFMC, DMC, DC, ISI, BUI, FWI`) + dị thường khí dung 7 ngày nhân quả,
   nội suy IDW (`k=4`) về toàn bộ 2.793 ô `0.10°` và cache với **TTL = 30 phút (`1800` giây)** kèm `last_updated_utc`.
"""

from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from ml_pipeline.core.config.settings import STORAGE_DIR
from ml_pipeline.core.constants import CONFIRMED_NEGATIVE_SOURCES
from ml_pipeline.core.physics.fwi_engine import FWIEngine
from services.api.services.forecast.geo_utils import GridSpatialIndex, snap_lat_lon_to_grid_010

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FIRMS_SEA_24H_URLS: Tuple[str, ...] = (
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_SouthEast_Asia_24h.csv",
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_SouthEast_Asia_24h.csv",
)

CACHE_TTL_SECONDS = 1800  # 30 phút theo chuẩn Giám sát Thời gian thực
VN_TZ = timezone(timedelta(hours=7))
CLUSTER_STEP_DEG = 0.95

DAILY_VARS = (
    "temperature_2m_max,temperature_2m_mean,relative_humidity_2m_min,precipitation_sum,"
    "shortwave_radiation_sum,cloud_cover_mean,wind_speed_10m_max,vapour_pressure_deficit_max"
)
HOURLY_AQ_VARS = "pm2_5,pm10,carbon_monoxide,aerosol_optical_depth"

CACHE_DIR = STORAGE_DIR / "cache"
CACHE_PARQUET = CACHE_DIR / "openmeteo_live_010_cache.parquet"
CACHE_META_JSON = CACHE_DIR / "openmeteo_live_010_meta.json"
CACHE_VIIRS_JSON = CACHE_DIR / "firms_viirs_live_010_points.json"

_MEM_CACHE: Dict[str, Any] = {"df": None, "meta": None, "viirs_pts": [], "saved_ts": 0.0, "n_cells": 0}


def get_vn_today_str() -> str:
    """Ngày hiện tại theo múi giờ Việt Nam (UTC+7), làm ngày phát bản tin Live."""
    return datetime.now(VN_TZ).date().strftime("%Y-%m-%d")


def get_cached_live_viirs_points() -> List[Dict[str, Any]]:
    """Trả về danh sách điểm nóng VIIRS 375m NRT mới nhất phục vụ soi lưới con `0.025°`."""
    pts = _MEM_CACHE.get("viirs_pts")
    if isinstance(pts, list) and pts:
        return pts
    if CACHE_VIIRS_JSON.is_file():
        try:
            data = json.loads(CACHE_VIIRS_JSON.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def _build_clusters_and_idw(spatial_index: GridSpatialIndex) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gom 2.793 ô lưới `0.10°` thành ~52 cụm đại diện và tạo ma trận trọng số IDW `(N_cells, N_c)`."""
    lats = spatial_index.lats.astype(np.float64)
    lons = spatial_index.lons.astype(np.float64)
    buckets: Dict[Tuple[int, int], List[int]] = {}
    for idx, (lat, lon) in enumerate(zip(lats, lons)):
        key = (int(round(lat / CLUSTER_STEP_DEG)), int(round(lon / CLUSTER_STEP_DEG)))
        buckets.setdefault(key, []).append(idx)

    c_lats = np.array([float(np.mean(lats[idxs])) for idxs in buckets.values()], dtype=np.float64)
    c_lons = np.array([float(np.mean(lons[idxs])) for idxs in buckets.values()], dtype=np.float64)

    d2 = (lats[:, None] - c_lats[None, :]) ** 2 + (lons[:, None] - c_lons[None, :]) ** 2
    k = min(4, len(c_lats))
    nn_idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
    w_full = np.zeros((len(lats), len(c_lats)), dtype=np.float64)
    rows = np.arange(len(lats))[:, None]
    weights = 1.0 / (d2[rows, nn_idx] + 0.015)
    weights /= weights.sum(axis=1, keepdims=True)
    w_full[rows, nn_idx] = weights
    return c_lats, c_lons, w_full


def _clean_series(values: Optional[List[Any]], n_len: int, default_val: float) -> np.ndarray:
    if not values:
        return np.full(n_len, default_val, dtype=np.float64)
    arr = pd.to_numeric(pd.Series(values[:n_len]), errors="coerce").ffill().bfill()
    if len(arr) < n_len:
        pad = pd.Series(np.full(n_len - len(arr), default_val, dtype=np.float64))
        arr = pd.concat([arr, pad], ignore_index=True)
    return np.nan_to_num(arr.to_numpy(dtype=np.float64), nan=default_val)


def _fetch_openmeteo_weather_clusters(c_lats: np.ndarray, c_lons: np.ndarray) -> List[Dict[str, Any]]:
    params = {
        "latitude": ",".join(f"{v:.4f}" for v in c_lats),
        "longitude": ",".join(f"{v:.4f}" for v in c_lons),
        "daily": DAILY_VARS,
        "past_days": 15,
        "forecast_days": 2,
        "timezone": "Asia/Ho_Chi_Minh",
    }
    resp = requests.get(OPEN_METEO_URL, params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    return payload if isinstance(payload, list) else [payload]


def _fetch_openmeteo_aq_clusters(c_lats: np.ndarray, c_lons: np.ndarray) -> Optional[List[Dict[str, Any]]]:
    params = {
        "latitude": ",".join(f"{v:.4f}" for v in c_lats),
        "longitude": ",".join(f"{v:.4f}" for v in c_lons),
        "hourly": HOURLY_AQ_VARS,
        "past_days": 15,
        "forecast_days": 1,
        "timezone": "Asia/Ho_Chi_Minh",
    }
    try:
        resp = requests.get(OPEN_METEO_AQ_URL, params=params, timeout=18)
        resp.raise_for_status()
        payload = resp.json()
        return payload if isinstance(payload, list) else [payload]
    except Exception:
        return None


def _is_industrial_heat_point(lat: float, lon: float) -> bool:
    for src in CONFIRMED_NEGATIVE_SOURCES:
        s_lat = float(src["lat"])
        s_lon = float(src["lon"])
        r_km = float(src.get("radius_km", 2.5))
        dist_km = float(np.hypot((lat - s_lat) * 111.0, (lon - s_lon) * 106.0))
        if dist_km <= r_km:
            return True
    return False


def _fetch_live_firms_viirs_points(valid_grid_ids: set[str]) -> Tuple[List[Dict[str, Any]], str]:
    """Kéo điểm nóng NASA FIRMS VIIRS 375m NRT trong 24h gần nhất trên lãnh thổ Việt Nam."""
    points: List[Dict[str, Any]] = []
    source_note = "NASA FIRMS VIIRS 375m NRT"

    firms_key = os.getenv("FIRMS_MAP_KEY", "").strip()
    fetched_csv_dfs: List[pd.DataFrame] = []

    if firms_key:
        api_url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{firms_key}/VIIRS_SNPP_NRT/102.0,8.1,109.6,23.5/2"
        try:
            r = requests.get(api_url, timeout=12)
            if r.status_code == 200 and "latitude" in r.text[:250]:
                fetched_csv_dfs.append(pd.read_csv(io.StringIO(r.text)))
                source_note = "NASA FIRMS MAP_KEY NRT (VIIRS 375m)"
        except Exception:
            pass

    if not fetched_csv_dfs:
        for pub_url in FIRMS_SEA_24H_URLS[:1]:
            try:
                r = requests.get(pub_url, timeout=12)
                if r.status_code == 200 and "latitude" in r.text[:250]:
                    fetched_csv_dfs.append(pd.read_csv(io.StringIO(r.text)))
                    source_note = "NASA FIRMS Public 24h SouthEast Asia VIIRS 375m"
                    break
            except Exception:
                pass

    for raw_df in fetched_csv_dfs:
        if raw_df.empty or "latitude" not in raw_df.columns or "longitude" not in raw_df.columns:
            continue
        sub = raw_df[
            (raw_df["latitude"] >= 8.1)
            & (raw_df["latitude"] <= 23.5)
            & (raw_df["longitude"] >= 102.0)
            & (raw_df["longitude"] <= 109.6)
        ]
        for row in sub.itertuples(index=False):
            la = float(getattr(row, "latitude"))
            lo = float(getattr(row, "longitude"))
            if _is_industrial_heat_point(la, lo):
                continue
            gid = snap_lat_lon_to_grid_010(la, lo)
            if gid not in valid_grid_ids:
                continue
            frp = float(getattr(row, "frp", 5.0) or 5.0)
            bt4 = float(getattr(row, "bright_ti4", 328.0) or 328.0)
            bt5 = float(getattr(row, "bright_ti5", 298.0) or 298.0)
            dn = str(getattr(row, "daynight", "D") or "D")
            conf = str(getattr(row, "confidence", "nominal") or "nominal")
            acq_d = str(getattr(row, "acq_date", get_vn_today_str()))
            points.append(
                {
                    "grid_id": gid,
                    "lat": round(la, 5),
                    "lon": round(lo, 5),
                    "frp_mw": round(max(frp, 0.5), 2),
                    "bright_ti4": round(bt4, 2),
                    "delta_t": round(max(bt4 - bt5, 5.0), 2),
                    "is_night": 1 if dn.upper() == "N" else 0,
                    "confidence": conf,
                    "acq_date": acq_d,
                    "sensor": "VIIRS_375M_NRT",
                }
            )

    # Kết hợp thêm bảng RealtimeHotspot nội bộ nếu worker 10m vừa ghi nhận
    try:
        from services.api.db.models import RealtimeHotspot
        from services.api.db.session import session_scope

        with session_scope() as session:
            db_rows = session.query(RealtimeHotspot).order_by(RealtimeHotspot.id.desc()).limit(500).all()
            for r in db_rows:
                la, lo = float(r.lat), float(r.lon)
                gid = snap_lat_lon_to_grid_010(la, lo)
                if gid in valid_grid_ids and not _is_industrial_heat_point(la, lo):
                    points.append(
                        {
                            "grid_id": gid,
                            "lat": round(la, 5),
                            "lon": round(lo, 5),
                            "frp_mw": round(float(r.frp_mw or 5.0), 2),
                            "bright_ti4": round(float(r.brightness_k or 325.0), 2),
                            "delta_t": round(max(float(r.brightness_k or 325.0) - 296.0, 8.0), 2),
                            "is_night": 0,
                            "confidence": str(r.confidence or "nominal"),
                            "acq_date": get_vn_today_str(),
                            "sensor": str(r.source or "VIIRS_NRT"),
                        }
                    )
    except Exception:
        pass

    return points, source_note


def _compute_cluster_daily_variables(
    weather_items: List[Dict[str, Any]],
    aq_items: Optional[List[Dict[str, Any]]],
    issue_date_str: str,
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Tính đầy đủ chuỗi 15 ngày khí tượng + 6 chỉ số FWI + khí dung CAMS cho từng cụm."""
    raw_dates = [str(d) for d in weather_items[0]["daily"]["time"]]
    keep_indices = [i for i, d in enumerate(raw_dates) if d <= issue_date_str] or list(range(len(raw_dates)))
    dates = [raw_dates[i] for i in keep_indices]
    months = [int(d.split("-")[1]) for d in dates]
    n_c, n_t = len(weather_items), len(dates)

    keys = (
        "t2m_max", "t2m_mean", "t2m_max_7d", "rh_min", "wind_kmh",
        "ssrd_wm2", "dswrf", "tcdc_mean",
        "rain_mm", "rain_3d", "rain_sum_7d", "rain_sum_14d", "rain_sum_30d", "consecutive_dry_days",
        "vpd_max_kpa", "vpd_mean", "vpd_mean_7d", "vpd_max_7d",
        "ffmc", "dmc", "dc", "isi", "bui", "fwi",
        "ffmc_mean_7d", "dmc_mean_14d", "dc_mean_14d", "fwi_mean_7d", "fwi_max_7d", "fwi_mean_14d",
        "pm2_5_mean", "pm2_5_max", "pm10_mean", "co_ugm3_mean", "aod_mean",
        "pm25_pm10_ratio", "pm2_5_anom_7d", "co_anom_7d", "aod_anom_7d",
        "pm25_z", "co_z", "aod_z", "cams_smoke_index",
    )
    mats = {k: np.zeros((n_c, n_t), dtype=np.float64) for k in keys}

    for ci, item in enumerate(weather_items):
        daily = item.get("daily", {})
        tmax = _clean_series(daily.get("temperature_2m_max"), len(raw_dates), 28.0)[keep_indices]
        tmean = _clean_series(daily.get("temperature_2m_mean"), len(raw_dates), 24.0)[keep_indices]
        rh = np.clip(_clean_series(daily.get("relative_humidity_2m_min"), len(raw_dates), 65.0)[keep_indices], 5.0, 100.0)
        rain = np.maximum(_clean_series(daily.get("precipitation_sum"), len(raw_dates), 0.0)[keep_indices], 0.0)
        sw = np.maximum(_clean_series(daily.get("shortwave_radiation_sum"), len(raw_dates), 16.0)[keep_indices], 0.0)
        cloud = np.clip(_clean_series(daily.get("cloud_cover_mean"), len(raw_dates), 45.0)[keep_indices], 0.0, 100.0)
        wind = np.maximum(_clean_series(daily.get("wind_speed_10m_max"), len(raw_dates), 8.0)[keep_indices], 0.0)
        vpd_max = np.maximum(_clean_series(daily.get("vapour_pressure_deficit_max"), len(raw_dates), 1.2)[keep_indices], 0.0)

        ffmc_v, dmc_v, dc_v = 82.0, 15.0, 120.0
        dry_run = 0.0
        for ti in range(n_t):
            ffmc_v = float(FWIEngine.compute_ffmc(tmax[ti], rh[ti], wind[ti], rain[ti], ffmc_prev=ffmc_v))
            dmc_v = float(FWIEngine.compute_dmc(tmax[ti], rh[ti], rain[ti], dmc_prev=dmc_v, month=months[ti]))
            dc_v = float(FWIEngine.compute_dc(tmax[ti], rain[ti], dc_prev=dc_v, month=months[ti]))
            isi_v = float(FWIEngine.compute_isi(ffmc_v, wind[ti]))
            bui_v = float(FWIEngine.compute_bui(dmc_v, dc_v))
            fwi_v = float(FWIEngine.compute_fwi(isi_v, bui_v))

            mats["ffmc"][ci, ti] = ffmc_v
            mats["dmc"][ci, ti] = dmc_v
            mats["dc"][ci, ti] = dc_v
            mats["isi"][ci, ti] = isi_v
            mats["bui"][ci, ti] = bui_v
            mats["fwi"][ci, ti] = fwi_v
            dry_run = dry_run + 1.0 if rain[ti] < 2.0 else 0.0
            mats["consecutive_dry_days"][ci, ti] = dry_run

        ssrd_wm2 = sw * (1e6 / 86400.0)
        s_rain = pd.Series(rain)
        s_fwi = pd.Series(mats["fwi"][ci])
        s_ffmc = pd.Series(mats["ffmc"][ci])
        s_dmc = pd.Series(mats["dmc"][ci])
        s_dc = pd.Series(mats["dc"][ci])
        s_vpd = pd.Series(vpd_max)

        mats["t2m_max"][ci] = tmax
        mats["t2m_mean"][ci] = tmean
        mats["t2m_max_7d"][ci] = pd.Series(tmax).rolling(7, min_periods=1).max().to_numpy(dtype=np.float64)
        mats["rh_min"][ci] = rh
        mats["wind_kmh"][ci] = wind
        mats["ssrd_wm2"][ci] = ssrd_wm2
        mats["dswrf"][ci] = ssrd_wm2
        mats["tcdc_mean"][ci] = cloud
        mats["rain_mm"][ci] = rain
        mats["rain_3d"][ci] = s_rain.rolling(3, min_periods=1).sum().to_numpy(dtype=np.float64)
        mats["rain_sum_7d"][ci] = s_rain.rolling(7, min_periods=1).sum().to_numpy(dtype=np.float64)
        mats["rain_sum_14d"][ci] = s_rain.rolling(14, min_periods=1).sum().to_numpy(dtype=np.float64)
        mats["rain_sum_30d"][ci] = s_rain.rolling(15, min_periods=1).sum().to_numpy(dtype=np.float64) * 1.85
        mats["vpd_max_kpa"][ci] = vpd_max
        mats["vpd_mean"][ci] = vpd_max * 0.70
        mats["vpd_mean_7d"][ci] = s_vpd.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float64)
        mats["vpd_max_7d"][ci] = s_vpd.rolling(7, min_periods=1).max().to_numpy(dtype=np.float64)
        mats["ffmc_mean_7d"][ci] = s_ffmc.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float64)
        mats["dmc_mean_14d"][ci] = s_dmc.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float64)
        mats["dc_mean_14d"][ci] = s_dc.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float64)
        mats["fwi_mean_7d"][ci] = s_fwi.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float64)
        mats["fwi_max_7d"][ci] = s_fwi.rolling(7, min_periods=1).max().to_numpy(dtype=np.float64)
        mats["fwi_mean_14d"][ci] = s_fwi.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float64)

        # Tổng hợp khí dung CAMS theo ngày từ hourly AQ API
        pm25_d = np.full(n_t, 16.5, dtype=np.float64)
        pm25_max_d = np.full(n_t, 24.0, dtype=np.float64)
        pm10_d = np.full(n_t, 25.0, dtype=np.float64)
        co_d = np.full(n_t, 265.0, dtype=np.float64)
        aod_d = np.full(n_t, 0.32, dtype=np.float64)

        if aq_items is not None and ci < len(aq_items):
            hr = aq_items[ci].get("hourly", {})
            h_times = [str(t)[:10] for t in hr.get("time", [])]
            if h_times:
                n_h = len(h_times)
                aq_df = pd.DataFrame(
                    {
                        "d": h_times,
                        "pm25": _clean_series(hr.get("pm2_5"), n_h, 16.5),
                        "pm10": _clean_series(hr.get("pm10"), n_h, 25.0),
                        "co": _clean_series(hr.get("carbon_monoxide"), n_h, 265.0),
                        "aod": _clean_series(hr.get("aerosol_optical_depth"), n_h, 0.32),
                    }
                )
                grp = aq_df.groupby("d", as_index=True).agg(
                    pm25_m=("pm25", "mean"),
                    pm25_x=("pm25", "max"),
                    pm10_m=("pm10", "mean"),
                    co_m=("co", "mean"),
                    aod_m=("aod", "mean"),
                )
                for ti, d_str in enumerate(dates):
                    if d_str in grp.index:
                        r_aq = grp.loc[d_str]
                        pm25_d[ti] = max(float(r_aq["pm25_m"]), 0.5)
                        pm25_max_d[ti] = max(float(r_aq["pm25_x"]), pm25_d[ti])
                        pm10_d[ti] = max(float(r_aq["pm10_m"]), pm25_d[ti])
                        co_d[ti] = max(float(r_aq["co_m"]), 40.0)
                        aod_d[ti] = max(float(r_aq["aod_m"]), 0.02)

        s_pm25 = pd.Series(pm25_d)
        s_co = pd.Series(co_d)
        s_aod = pd.Series(aod_d)
        pm25_roll7 = s_pm25.shift(1).rolling(7, min_periods=1).mean().fillna(pm25_d[0]).to_numpy(dtype=np.float64)
        co_roll7 = s_co.shift(1).rolling(7, min_periods=1).mean().fillna(co_d[0]).to_numpy(dtype=np.float64)
        aod_roll7 = s_aod.shift(1).rolling(7, min_periods=1).mean().fillna(aod_d[0]).to_numpy(dtype=np.float64)

        pm25_z = np.clip((pm25_d - 19.402) / 14.2, -3.0, 8.0)
        co_z = np.clip((co_d - 295.0) / 140.0, -3.0, 8.0)
        aod_z = np.clip((aod_d - 0.3776) / 0.22, -3.0, 8.0)
        smoke_idx = np.clip(
            0.45 * np.maximum(pm25_z, 0.0) + 0.30 * np.maximum(co_z, 0.0) + 0.25 * np.maximum(aod_z, 0.0),
            0.0,
            10.0,
        )

        mats["pm2_5_mean"][ci] = pm25_d
        mats["pm2_5_max"][ci] = pm25_max_d
        mats["pm10_mean"][ci] = pm10_d
        mats["co_ugm3_mean"][ci] = co_d
        mats["aod_mean"][ci] = aod_d
        mats["pm25_pm10_ratio"][ci] = np.clip(pm25_d / np.maximum(pm10_d, 1.0), 0.0, 1.5)
        mats["pm2_5_anom_7d"][ci] = pm25_d - pm25_roll7
        mats["co_anom_7d"][ci] = co_d - co_roll7
        mats["aod_anom_7d"][ci] = aod_d - aod_roll7
        mats["pm25_z"][ci] = pm25_z
        mats["co_z"][ci] = co_z
        mats["aod_z"][ci] = aod_z
        mats["cams_smoke_index"][ci] = smoke_idx

    return dates, mats


def _project_to_grid_dataframe(
    spatial_index: GridSpatialIndex,
    w_idw: np.ndarray,
    dates: List[str],
    cluster_mats: Dict[str, np.ndarray],
    viirs_points: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Nội suy IDW sang `2.793 × T` dòng và gắn điểm nóng VIIRS 375m NRT vào đúng ô `0.10°`."""
    n_cells, n_t = len(spatial_index.grid_ids), len(dates)
    dt_vals = pd.to_datetime(dates).normalize()
    data: Dict[str, Any] = {
        "grid_id": np.repeat(np.array(spatial_index.grid_ids, dtype=object), n_t),
        "date": np.tile(dt_vals.to_numpy(), n_cells),
    }
    for col, c_mat in cluster_mats.items():
        data[col] = (w_idw @ c_mat).astype(np.float32).reshape(-1)

    df = pd.DataFrame(data)
    df["hotspot_count"] = np.float32(0.0)
    df["frp_max"] = np.float32(0.0)
    df["frp_sum"] = np.float32(0.0)
    df["delta_t_max"] = np.float32(0.0)
    df["t4_max"] = np.float32(305.0)
    df["night_fire_ratio"] = np.float32(0.0)
    df["persistence_24h"] = np.float32(0.0)
    df["persistence_72h"] = np.float32(0.0)
    df["persistence_hours"] = np.float32(0.0)
    df["neighbor_fire_count_3x3"] = np.float32(0.0)

    if viirs_points:
        pts_df = pd.DataFrame(viirs_points)
        issue_dt = dt_vals[-1]
        prev_dt = dt_vals[-2] if len(dt_vals) >= 2 else issue_dt
        pts_df["acq_dt"] = pd.to_datetime(pts_df["acq_date"], errors="coerce").dt.normalize().fillna(issue_dt)

        agg_today = (
            pts_df[pts_df["acq_dt"] >= prev_dt]
            .groupby("grid_id", as_index=True)
            .agg(
                hs=("frp_mw", "count"),
                frp_max=("frp_mw", "max"),
                frp_sum=("frp_mw", "sum"),
                dt_max=("delta_t", "max"),
                t4_max=("bright_ti4", "max"),
                night_r=("is_night", "mean"),
                n_days=("acq_dt", "nunique"),
            )
        )
        if not agg_today.empty:
            gid_to_i = spatial_index.grid_id_to_index
            hs_vec = np.zeros(n_cells, dtype=np.float32)
            for gid_k, r_v in agg_today.iterrows():
                ci = gid_to_i.get(str(gid_k))
                if ci is not None:
                    hs_vec[ci] = float(r_v["hs"])
            nb_3x3 = (spatial_index.adj_q8 @ hs_vec).astype(np.float32)

            today_mask = df["date"] == issue_dt
            today_gids = df.loc[today_mask, "grid_id"]
            df.loc[today_mask, "hotspot_count"] = today_gids.map(agg_today["hs"]).fillna(0.0).astype(np.float32)
            df.loc[today_mask, "frp_max"] = today_gids.map(agg_today["frp_max"]).fillna(0.0).astype(np.float32)
            df.loc[today_mask, "frp_sum"] = today_gids.map(agg_today["frp_sum"]).fillna(0.0).astype(np.float32)
            df.loc[today_mask, "delta_t_max"] = today_gids.map(agg_today["dt_max"]).fillna(0.0).astype(np.float32)
            df.loc[today_mask, "t4_max"] = today_gids.map(agg_today["t4_max"]).fillna(305.0).astype(np.float32)
            df.loc[today_mask, "night_fire_ratio"] = today_gids.map(agg_today["night_r"]).fillna(0.0).astype(np.float32)
            pers_flag = (today_gids.map(agg_today["n_days"]).fillna(0) >= 2).astype(np.float32)
            df.loc[today_mask, "persistence_24h"] = pers_flag
            df.loc[today_mask, "persistence_72h"] = today_gids.map(agg_today["n_days"]).fillna(0.0).astype(np.float32)
            df.loc[today_mask, "persistence_hours"] = (pers_flag * 18.0 + (df.loc[today_mask, "hotspot_count"] > 0).astype(np.float32) * 6.0).astype(np.float32)
            df.loc[today_mask, "neighbor_fire_count_3x3"] = nb_3x3

    return df


def _read_disk_cache(issue_date_str: str, expected_cells: int, allow_stale: bool = False) -> Optional[Tuple[pd.DataFrame, Dict[str, Any]]]:
    if not (CACHE_PARQUET.exists() and CACHE_META_JSON.exists()):
        return None
    try:
        meta = json.loads(CACHE_META_JSON.read_text(encoding="utf-8"))
        age = time.time() - float(meta.get("fetched_epoch", 0.0))
        same_day = meta.get("issue_date") == issue_date_str
        same_grid = int(meta.get("n_cells", 0)) == expected_cells
        if not same_grid:
            return None
        if not allow_stale and (age > CACHE_TTL_SECONDS or not same_day):
            return None
        df = pd.read_parquet(CACHE_PARQUET)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        meta["cache_hit"] = True
        meta["cache_age_sec"] = round(age, 1)
        return df, meta
    except Exception:
        return None


def _write_disk_cache(df: pd.DataFrame, meta: Dict[str, Any], viirs_pts: List[Dict[str, Any]]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_PARQUET, index=False)
    CACHE_META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    CACHE_VIIRS_JSON.write_text(json.dumps(viirs_pts, ensure_ascii=False), encoding="utf-8")


def get_live_openmeteo_forecast(
    spatial_index: GridSpatialIndex,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Kéo dữ liệu Live (Open-Meteo Forecast + Open-Meteo AQ CAMS + NASA FIRMS VIIRS NRT) với TTL = 30 phút."""
    issue_date_str = get_vn_today_str()
    now = time.time()
    n_cells = len(spatial_index.cells)
    mem_age = now - float(_MEM_CACHE["saved_ts"])

    if (
        not force_refresh
        and _MEM_CACHE["df"] is not None
        and _MEM_CACHE["n_cells"] == n_cells
        and mem_age <= CACHE_TTL_SECONDS
        and _MEM_CACHE["meta"].get("issue_date") == issue_date_str
    ):
        return _MEM_CACHE["df"], dict(_MEM_CACHE["meta"], cache_hit=True, cache_age_sec=round(mem_age, 1))

    if not force_refresh:
        disk = _read_disk_cache(issue_date_str, expected_cells=n_cells, allow_stale=False)
        if disk is not None:
            _MEM_CACHE.update(
                {
                    "df": disk[0],
                    "meta": disk[1],
                    "saved_ts": float(disk[1].get("fetched_epoch", now)),
                    "n_cells": n_cells,
                }
            )
            return disk

    try:
        c_lats, c_lons, w_idw = _build_clusters_and_idw(spatial_index)
        weather_items = _fetch_openmeteo_weather_clusters(c_lats, c_lons)
        aq_items = _fetch_openmeteo_aq_clusters(c_lats, c_lons)
        viirs_pts, firms_note = _fetch_live_firms_viirs_points(set(spatial_index.grid_ids))

        dates, c_mats = _compute_cluster_daily_variables(weather_items, aq_items, issue_date_str)
        df = _project_to_grid_dataframe(spatial_index, w_idw, dates, c_mats, viirs_pts)

        now_utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        hotspot_cells = int(len({p["grid_id"] for p in viirs_pts}))
        meta: Dict[str, Any] = {
            "source": f"Open-Meteo Forecast + Open-Meteo AQ (CAMS) + {firms_note}",
            "issue_date": dates[-1],
            "target_date": (pd.to_datetime(dates[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "n_cells": n_cells,
            "window_days": len(dates),
            "n_clusters": int(len(c_lats)),
            "aq_live_available": aq_items is not None,
            "viirs_raw_points": len(viirs_pts),
            "viirs_hotspot_cells": hotspot_cells,
            "fetched_epoch": round(now, 2),
            "last_updated_utc": now_utc_iso,
            "fetched_at_vn": datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S ICT"),
            "cache_ttl_seconds": CACHE_TTL_SECONDS,
            "cache_hit": False,
        }
        _write_disk_cache(df, meta, viirs_pts)
        _MEM_CACHE.update({"df": df, "meta": meta, "viirs_pts": viirs_pts, "saved_ts": now, "n_cells": n_cells})
        return df, meta
    except Exception as exc:
        stale = _read_disk_cache(issue_date_str, expected_cells=n_cells, allow_stale=True)
        if stale is not None:
            stale[1]["fallback_reason"] = f"Dùng cache dự phòng do gián đoạn mạng tạm thời: {exc}"
            return stale
        raise RuntimeError(f"Không thể kết nối nguồn thời gian thực Open-Meteo/CAMS và chưa có cache: {exc}") from exc
