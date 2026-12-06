"""services/api/services/forecast/subgrid.py
-------------------------------------------
Phân rã chi tiết (`Zoom Drill-Down`) một ô lưới `0.10°` (~11 km × 11 km) thành lưới con `4 × 4`
gồm **16 ô con `0.025° × 0.025°` (~2.7 km × 2.7 km)**:
1. Đọc trực tiếp tỷ lệ rừng & thực bì 10m thực tế (`forest_ratio_10m`, `surface_fuel_10m`, `fuel_prob_10m`)
   từ `subgrid_0025_forest_fuel.parquet` (tiền tính từ 17 mảnh ESA WorldCover 10m + Hansen GFC 30m + SegFormer).
2. Chiếu các tọa độ điểm nóng **VIIRS 375m / MODIS thực tế** (từ NASA FIRMS NRT ở chế độ Live hoặc
   `clean_forest_fires_vn_2000_2026.parquet` ở chế độ Lịch sử) vào đúng từng ô con `0.025°`.
3. Phân bổ xác suất cháy cục bộ (`local_active_prob`, `local_forecast_24h`, `local_probability`)
   theo mật độ nhiên liệu rừng 10m, loại trừ mặt nước/đô thị và cộng hưởng bức xạ nhiệt FRP tại chỗ.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ml_pipeline.core.config.settings import MODIS_FIRE_PIXELS_PATH, SUBGRID_0025_FUEL_PATH
from services.api.services.forecast.geo_utils import GridCellMeta
from services.api.services.forecast.live_weather import get_cached_live_viirs_points

_SUBGRID_LOCK = threading.Lock()
_SUBGRID_FUEL_LOOKUP: Optional[Dict[str, np.ndarray]] = None  # grid_id -> (16, 4) float32
_FIRE_META_CHECKED = False
_FIRE_DATE_IS_STRING = True


def _get_subgrid_fuel_lookup() -> Dict[str, np.ndarray]:
    """Nạp bảng nhiên liệu 10m cho 44.688 ô con `0.025°` (263 KB, < 15 ms)."""
    global _SUBGRID_FUEL_LOOKUP
    if _SUBGRID_FUEL_LOOKUP is not None:
        return _SUBGRID_FUEL_LOOKUP
    with _SUBGRID_LOCK:
        if _SUBGRID_FUEL_LOOKUP is not None:
            return _SUBGRID_FUEL_LOOKUP
        lut: Dict[str, np.ndarray] = {}
        if SUBGRID_0025_FUEL_PATH.is_file():
            df = pd.read_parquet(SUBGRID_0025_FUEL_PATH)
            df = df.sort_values(["grid_id", "sub_row", "sub_col"]).reset_index(drop=True)
            vals = df[["forest_ratio_10m", "surface_fuel_10m", "water_urban_10m", "fuel_prob_10m"]].to_numpy(dtype=np.float32)
            gids = df["grid_id"].to_numpy()
            for start in range(0, len(df), 16):
                if start + 16 <= len(df) and gids[start] == gids[start + 15]:
                    lut[str(gids[start])] = vals[start : start + 16]
        _SUBGRID_FUEL_LOOKUP = lut
        return lut


def _query_historical_viirs_in_box(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    issue_date_str: str,
) -> List[Dict[str, Any]]:
    """Đọc điểm nóng vệ tinh VIIRS/MODIS thực tế nằm trong khung `0.10°` cửa sổ `[t-2d .. t]`."""
    global _FIRE_META_CHECKED, _FIRE_DATE_IS_STRING
    if not MODIS_FIRE_PIXELS_PATH.is_file():
        return []

    end_dt = pd.Timestamp(issue_date_str).normalize()
    start_dt = end_dt - pd.Timedelta(days=2)

    if not _FIRE_META_CHECKED:
        schema = pq.read_schema(MODIS_FIRE_PIXELS_PATH)
        if "acq_date" in schema.names:
            _FIRE_DATE_IS_STRING = str(schema.field("acq_date").type) in ("string", "large_string", "utf8")
        _FIRE_META_CHECKED = True

    dset = ds.dataset(MODIS_FIRE_PIXELS_PATH, format="parquet")
    spatial_f = (
        (ds.field("longitude") >= min_lon - 0.002)
        & (ds.field("longitude") <= max_lon + 0.002)
        & (ds.field("latitude") >= min_lat - 0.002)
        & (ds.field("latitude") <= max_lat + 0.002)
    )
    if _FIRE_DATE_IS_STRING:
        date_f = (ds.field("acq_date") >= start_dt.strftime("%Y-%m-%d")) & (ds.field("acq_date") <= end_dt.strftime("%Y-%m-%d"))
    else:
        date_f = (ds.field("acq_date") >= start_dt) & (ds.field("acq_date") <= end_dt)

    try:
        tbl = dset.to_table(
            columns=["latitude", "longitude", "frp", "acq_date", "sensor_source", "confidence"],
            filter=spatial_f & date_f,
        )
        pdf = tbl.to_pandas()
    except Exception:
        return []

    pts: List[Dict[str, Any]] = []
    for row in pdf.itertuples(index=False):
        pts.append(
            {
                "lat": round(float(getattr(row, "latitude")), 5),
                "lon": round(float(getattr(row, "longitude")), 5),
                "frp_mw": round(max(float(getattr(row, "frp", 5.0) or 5.0), 0.5), 2),
                "acq_date": str(getattr(row, "acq_date"))[:10],
                "sensor": str(getattr(row, "sensor_source", "VIIRS_375M") or "VIIRS_375M"),
                "confidence": str(getattr(row, "confidence", "nominal") or "nominal"),
            }
        )
    return pts


def compute_cell_subgrid_0025(
    cell_meta: GridCellMeta,
    parent_cell_dict: Dict[str, Any],
    issue_date_str: str,
    target_date_str: str,
    thresholds: Dict[str, float],
    is_live: bool = False,
    last_updated_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Chia ô `0.10°` thành 16 ô con `0.025°` (~2.7 km) và phân bổ rủi ro dựa trên rừng 10m + điểm nóng VIIRS 375m."""
    gid = cell_meta.grid_id
    min_lon, min_lat, max_lon, max_lat = cell_meta.bounds
    step = 0.025

    lut = _get_subgrid_fuel_lookup()
    if gid in lut:
        fuel_16 = lut[gid].copy()  # (16, 4): [forest_ratio_10m, surface_fuel_10m, water_urban_10m, fuel_prob_10m]
    else:
        f_base = float(cell_meta.forest_ratio)
        fl_base = float(parent_cell_dict.get("forest_fuel_fraction", cell_meta.forest_ratio_land))
        sf_base = max(0.0, fl_base - f_base)
        fuel_16 = np.tile(np.array([[f_base, sf_base, max(0.0, 1.0 - fl_base) * 0.3, fl_base]], dtype=np.float32), (16, 1))

    # 2. Thu thập các điểm nóng VIIRS 375m thực tế bên trong khung [min_lon..max_lon, min_lat..max_lat]
    if is_live:
        raw_pts = [
            p
            for p in get_cached_live_viirs_points()
            if (min_lon - 0.002 <= float(p["lon"]) <= max_lon + 0.002)
            and (min_lat - 0.002 <= float(p["lat"]) <= max_lat + 0.002)
        ]
        hotspots = [
            {
                "lat": float(p["lat"]),
                "lon": float(p["lon"]),
                "frp_mw": float(p.get("frp_mw", 5.0)),
                "acq_date": str(p.get("acq_date", issue_date_str)),
                "sensor": str(p.get("sensor", "VIIRS_375M_NRT")),
                "confidence": str(p.get("confidence", "nominal")),
            }
            for p in raw_pts
        ]
    else:
        hotspots = _query_historical_viirs_in_box(min_lon, min_lat, max_lon, max_lat, issue_date_str)

    hs_count = np.zeros((4, 4), dtype=np.int32)
    frp_max_mat = np.zeros((4, 4), dtype=np.float32)
    frp_sum_mat = np.zeros((4, 4), dtype=np.float32)

    for hp in hotspots:
        r_i = int(np.clip(np.floor((hp["lat"] - min_lat) / step), 0, 3))
        c_i = int(np.clip(np.floor((hp["lon"] - min_lon) / step), 0, 3))
        hs_count[r_i, c_i] += 1
        frp_v = float(hp["frp_mw"])
        frp_sum_mat[r_i, c_i] += frp_v
        if frp_v > frp_max_mat[r_i, c_i]:
            frp_max_mat[r_i, c_i] = frp_v

    # Ma trận lan truyền nhiệt cục bộ sang các ô con 2.7 km kề cạnh (kernel 3×3 nội bộ)
    thermal_field = np.zeros((4, 4), dtype=np.float32)
    if hs_count.sum() > 0:
        direct_heat = np.log1p(frp_sum_mat) + 0.8 * hs_count.astype(np.float32)
        for r in range(4):
            for c in range(4):
                r0, r1 = max(0, r - 1), min(4, r + 2)
                c0, c1 = max(0, c - 1), min(4, c + 2)
                neigh_max = float(direct_heat[r0:r1, c0:c1].max())
                thermal_field[r, c] = 0.72 * direct_heat[r, c] + 0.28 * neigh_max
        if thermal_field.max() > 0:
            thermal_field = thermal_field / float(thermal_field.max())

    parent_act = float(parent_cell_dict.get("active_fire_prob", 0.0))
    parent_fc24 = float(parent_cell_dict.get("forecast_risk_24h", parent_cell_dict.get("probability", 0.0)))
    parent_prob = float(parent_cell_dict.get("probability", max(parent_act, parent_fc24)))

    fuel_prob_4x4 = fuel_16[:, 3].reshape(4, 4)
    water_urb_4x4 = fuel_16[:, 2].reshape(4, 4)
    eligible_4x4 = (fuel_prob_4x4 >= 0.12) & (water_urb_4x4 < 0.72)

    mean_elig_fuel = float(fuel_prob_4x4[eligible_4x4].mean()) if eligible_4x4.any() else 0.35
    mean_elig_fuel = max(mean_elig_fuel, 0.10)
    fuel_mod = np.where(eligible_4x4, np.clip(0.55 + 0.65 * (fuel_prob_4x4 / mean_elig_fuel), 0.30, 1.45), 0.0)

    t_watch = float(thresholds.get("watch", 0.08))
    t_high = float(thresholds.get("high", 0.13))
    t_crit = float(thresholds.get("critical", 0.45))

    subcells: List[Dict[str, Any]] = []
    for r in range(4):
        s_min_lat = round(min_lat + r * step, 6)
        s_max_lat = round(s_min_lat + step, 6)
        s_lat_c = round(s_min_lat + 0.5 * step, 6)
        for c in range(4):
            idx_16 = r * 4 + c
            s_min_lon = round(min_lon + c * step, 6)
            s_max_lon = round(s_min_lon + step, 6)
            s_lon_c = round(s_min_lon + 0.5 * step, 6)

            f_rat = float(fuel_16[idx_16, 0])
            sf_rat = float(fuel_16[idx_16, 1])
            wu_rat = float(fuel_16[idx_16, 2])
            fp_10m = float(fuel_16[idx_16, 3])
            h_cnt = int(hs_count[r, c])
            h_frp = float(frp_max_mat[r, c])
            tf_v = float(thermal_field[r, c])
            fm_v = float(fuel_mod[r, c])

            if not eligible_4x4[r, c]:
                loc_act = 0.0
                loc_fc24 = 0.0
            else:
                if hs_count.sum() > 0:
                    loc_act = float(np.clip(parent_act * fm_v * (0.35 + 1.15 * tf_v) + (0.18 * tf_v if h_cnt > 0 else 0.0), 0.0, 0.99))
                    loc_fc24 = float(np.clip(parent_fc24 * fm_v * (0.78 + 0.45 * tf_v), 0.0, 0.99))
                else:
                    loc_act = float(np.clip(parent_act * fm_v, 0.0, 0.99))
                    loc_fc24 = float(np.clip(parent_fc24 * fm_v, 0.0, 0.99))

            loc_prob = max(loc_act, loc_fc24)
            if loc_prob >= t_crit:
                r_tier, a_lvl = "CRITICAL", "CRITICAL"
            elif loc_prob >= t_high:
                r_tier, a_lvl = "HIGH", "WARNING"
            elif loc_prob >= t_watch:
                r_tier, a_lvl = "WATCH", "WATCH"
            else:
                r_tier, a_lvl = "LOW", "NORMAL"

            subcells.append(
                {
                    "subgrid_id": f"{gid}_R{r}C{c}",
                    "parent_grid_id": gid,
                    "sub_row": r,
                    "sub_col": c,
                    "min_lat": s_min_lat,
                    "min_lon": s_min_lon,
                    "max_lat": s_max_lat,
                    "max_lon": s_max_lon,
                    "lat_center": s_lat_c,
                    "lon_center": s_lon_c,
                    "forest_ratio_10m": round(f_rat, 4),
                    "surface_fuel_10m": round(sf_rat, 4),
                    "fuel_prob_10m": round(fp_10m, 4),
                    "water_urban_10m": round(wu_rat, 4),
                    "viirs_hotspot_count": h_cnt,
                    "frp_max_mw": round(h_frp, 2),
                    "local_active_prob": round(loc_act, 5),
                    "local_forecast_24h": round(loc_fc24, 5),
                    "local_probability": round(loc_prob, 5),
                    "risk_tier": r_tier,
                    "alert_level": a_lvl,
                }
            )

    return {
        "parent_grid_id": gid,
        "province": cell_meta.province,
        "region": cell_meta.region,
        "issue_date": issue_date_str,
        "target_date": target_date_str,
        "is_live": bool(is_live),
        "last_updated_utc": last_updated_utc,
        "parent_resolution_deg": 0.10,
        "subgrid_resolution_deg": 0.025,
        "parent_probability": round(parent_prob, 5),
        "parent_confidence_level": str(parent_cell_dict.get("confidence_level", "HIGH")),
        "parent_uncertainty_score": round(float(parent_cell_dict.get("uncertainty_score", 0.0)), 4),
        "total_viirs_hotspots": len(hotspots),
        "subcells": subcells,
        "hotspots": hotspots[:60],
    }
