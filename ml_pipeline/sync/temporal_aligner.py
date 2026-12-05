"""10-Minute & Daily Temporal-Spatial Synchronizer for Multi-Modal Wildfire AI.

Chuẩn hóa không gian (460 ô lưới `VN_025_*`) và đồng bộ thời gian giữa:
- Himawari-9 HSD (B01-B04 optical & B07/B13 thermal): chu kỳ 10 phút UTC
- NASA FIRMS VIIRS 375m: đồng bộ vào khung 10 phút gần nhất & khớp nhãn hằng ngày
- Sentinel-2 / ESA WorldCover Forest Mask (Model 1): gắn theo `grid_id` + sinh thái rừng
- Open-Meteo / FWI Daily (Model 4): khung nhân quả 16:00 ICT (`issue_date` = YYYY-MM-DD)
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ml_pipeline.core.config.settings import GRID_GEOJSON_PATH, VIETNAM_FOREST_ECOREGIONS
from ml_pipeline.core.constants import CELL_SIZE_DEG
from ml_pipeline.core.schemas.multimodal_schema import (
    DAILY_ISSUE_CUTOFF_HOUR_ICT,
    HIMAWARI_CADENCE_MINUTES,
    ICT_TZ,
    UTC_TZ,
    build_fusion_interaction_features,
    empty_dataframe_for_schema,
    validate_multimodal_df,
)


@lru_cache(maxsize=4)
def load_valid_grid_ids(grid_path: Path = GRID_GEOJSON_PATH) -> frozenset[str]:
    """Tải danh sách 460 `grid_id` hợp lệ từ bảng lưới chuẩn của Việt Nam (Parquet hoặc GeoJSON)."""
    p = Path(grid_path)
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p, columns=["grid_id"])
        return frozenset(df["grid_id"].astype(str).unique())
    raw = json.loads(p.read_text(encoding="utf-8"))
    return frozenset(str(feat["properties"]["grid_id"]) for feat in raw["features"])


def _assign_ecoregion_from_coords(lat: float, lon: float) -> str:
    """Ánh xạ tọa độ (lat, lon) về 1 trong 5 vùng sinh thái rừng Việt Nam."""
    for region_key, cfg in VIETNAM_FOREST_ECOREGIONS.items():
        lon_min, lat_min, lon_max, lat_max = cfg["bbox"]
        if lon_min <= lon <= lon_max and lat_min <= lat <= lat_max:
            return region_key
    return "other"


@lru_cache(maxsize=4)
def load_grid_metadata(grid_path: Path = GRID_GEOJSON_PATH) -> pd.DataFrame:
    """Trích bảng metadata 460 ô lưới (`grid_id, lat_center, lon_center, ecoregion, province`)."""
    p = Path(grid_path)
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
        rows: list[dict] = []
        for _, r in df.iterrows():
            gid = str(r["grid_id"])
            parts = gid.split("_")
            lat_min = int(parts[2]) / 100.0
            lon_min = int(parts[3]) / 100.0
            lat_c = float(lat_min + 0.125)
            lon_c = float(lon_min + 0.125)
            eco = str(r.get("ecoregion") or _assign_ecoregion_from_coords(lat_c, lon_c))
            rows.append(
                {
                    "grid_id": gid,
                    "lat_center": lat_c,
                    "lon_center": lon_c,
                    "lat_min": float(lat_min),
                    "lon_min": float(lon_min),
                    "ecoregion": eco if eco in VIETNAM_FOREST_ECOREGIONS else _assign_ecoregion_from_coords(lat_c, lon_c),
                    "province": str(r.get("province", "")),
                }
            )
        return pd.DataFrame(rows)
    raw = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for feat in raw["features"]:
        props = feat["properties"]
        gid = str(props["grid_id"])
        coords = feat["geometry"]["coordinates"][0]
        lons = [pt[0] for pt in coords]
        lats = [pt[1] for pt in coords]
        lat_c = float(0.5 * (min(lats) + max(lats)))
        lon_c = float(0.5 * (min(lons) + max(lons)))
        rows.append(
            {
                "grid_id": gid,
                "lat_center": lat_c,
                "lon_center": lon_c,
                "lat_min": float(min(lats)),
                "lon_min": float(min(lons)),
                "ecoregion": _assign_ecoregion_from_coords(lat_c, lon_c),
                "province": str(props.get("province", "")),
            }
        )
    return pd.DataFrame(rows)


def assign_vietnam_grid_id(
    lats: np.ndarray | pd.Series | Iterable[float],
    lons: np.ndarray | pd.Series | Iterable[float],
    valid_grid_ids: frozenset[str] | set[str] | None = None,
    cell_size: float = CELL_SIZE_DEG,
) -> np.ndarray:
    """Ánh xạ vector (lat, lon) sang `VN_025_{lat_sw}_{lon_sw}` khớp chính xác 460 ô lưới."""
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    if lat_arr.shape != lon_arr.shape:
        raise ValueError(f"lat/lon shape mismatch: {lat_arr.shape} vs {lon_arr.shape}")

    valid = load_valid_grid_ids() if valid_grid_ids is None else valid_grid_ids
    scale = int(round(1.0 / cell_size))  # 4 cho 0.25 deg
    step_hundredths = int(round(cell_size * 100))  # 25

    valid_mask = np.isfinite(lat_arr) & np.isfinite(lon_arr)
    out = np.full(lat_arr.shape, None, dtype=object)
    if not valid_mask.any():
        return out

    # Tránh sai số dấu phẩy động đúng tại biên 0.25 độ (ví dụ 8.75 -> floor(8.75 * 4))
    lat_units = np.floor(lat_arr[valid_mask] * scale + 1e-9).astype(np.int64) * step_hundredths
    lon_units = np.floor(lon_arr[valid_mask] * scale + 1e-9).astype(np.int64) * step_hundredths

    ids = np.array(
        [
            gid if (gid := f"VN_025_{la:04d}_{lo:05d}") in valid else None
            for la, lo in zip(lat_units.tolist(), lon_units.tolist())
        ],
        dtype=object,
    )
    out[valid_mask] = ids
    return out


def snap_to_10m_slot_utc(timestamps: pd.Series | Iterable | datetime | str) -> pd.DatetimeIndex:
    """Làm tròn xuống bội số 10 phút chuẩn UTC cho mọi mốc thời gian."""
    if isinstance(timestamps, (str, datetime, pd.Timestamp)):
        ts = pd.DatetimeIndex([pd.to_datetime(timestamps, utc=True)])
    else:
        ts = pd.DatetimeIndex(pd.to_datetime(list(timestamps) if not isinstance(timestamps, (pd.Series, pd.DatetimeIndex)) else timestamps, utc=True))
    return ts.floor(f"{HIMAWARI_CADENCE_MINUTES}min")


def utc_to_ict(timestamps: pd.Series | pd.DatetimeIndex | datetime | str) -> pd.DatetimeIndex:
    """Chuyển đổi chuỗi hoặc chỉ mục thời gian về múi giờ ICT (UTC+7)."""
    if isinstance(timestamps, (str, datetime, pd.Timestamp)):
        ts = pd.DatetimeIndex([pd.to_datetime(timestamps, utc=True)])
    else:
        ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    return ts.tz_convert(ICT_TZ)


def format_slot_id(ts_utc: datetime | pd.Timestamp) -> str:
    """Định dạng khóa slot chuẩn ``YYYYMMDD_HHMM`` (UTC) khớp Himawari-9 HSD."""
    ts = pd.Timestamp(ts_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize(UTC_TZ)
    else:
        ts = ts.tz_convert(UTC_TZ)
    ts_floor = ts.floor(f"{HIMAWARI_CADENCE_MINUTES}min")
    return ts_floor.strftime("%Y%m%d_%H%M")


def assign_causal_issue_date(
    utc_timestamps: pd.Series | pd.DatetimeIndex,
    cutoff_hour_ict: int = DAILY_ISSUE_CUTOFF_HOUR_ICT,
) -> pd.Series:
    """Gán `issue_date` nhân quả theo ngưỡng 16:00 ICT hằng ngày.

    - Mọi quan trắc ICT ``<= d 16:00:00`` thuộc lần phát hành dự báo ngày ``d``.
    - Mọi quan trắc ICT ``> d 16:00:00`` chỉ khả dụng từ lần phát hành ngày ``d + 1`` (chống rò rỉ tương lai).
    """
    ts_ict = utc_to_ict(utc_timestamps)
    # Trừ (cutoff + 1us) rồi cộng 1 ngày -> <= 16:00:00 nằm trong cùng issue_date d; > 16:00:00 sang d+1
    shifted = ts_ict - pd.Timedelta(hours=cutoff_hour_ict, microseconds=1) + pd.Timedelta(days=1)
    return pd.Series(shifted.strftime("%Y-%m-%d"), index=getattr(utc_timestamps, "index", None), dtype="object")


def assign_calendar_date_ict(utc_timestamps: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Chuyển timestamp UTC sang ngày dương lịch tại Việt Nam (`YYYY-MM-DD`, UTC+7)."""
    ts_ict = utc_to_ict(utc_timestamps)
    return pd.Series(ts_ict.strftime("%Y-%m-%d"), index=getattr(utc_timestamps, "index", None), dtype="object")


def sync_multimodal_to_grid_10m(
    forest_mask_df: pd.DataFrame,
    weather_daily_df: pd.DataFrame,
    smoke_10m_df: pd.DataFrame | None = None,
    thermal_10m_df: pd.DataFrame | None = None,
    target_slot_utc: datetime | str | None = None,
) -> pd.DataFrame:
    """Hợp nhất đầu ra 4 nguồn dữ liệu về chuẩn khung (grid_id, slot_10m_utc) để đưa vào Fusion.

    Bảo đảm không làm rớt bất kỳ ô lưới hợp lệ nào của Việt Nam khi một kênh vệ tinh tạm vắng mặt
    (khuyết -> mặc định xác suất 0.0 và bảo toàn kiểm tra schema).
    """
    if forest_mask_df.empty:
        return empty_dataframe_for_schema("multimodal_fusion")

    fm = forest_mask_df[["grid_id", "forest_mask_ratio"]].drop_duplicates("grid_id").copy()
    fm = fm.rename(columns={"forest_mask_ratio": "forest_density"})

    if target_slot_utc is None:
        if thermal_10m_df is not None and not thermal_10m_df.empty:
            slot_utc = pd.to_datetime(thermal_10m_df["slot_10m_utc"], utc=True).max()
        elif smoke_10m_df is not None and not smoke_10m_df.empty:
            slot_utc = pd.to_datetime(smoke_10m_df["slot_10m_utc"], utc=True).max()
        else:
            slot_utc = pd.Timestamp.now(tz=UTC_TZ)
        slot_utc = snap_to_10m_slot_utc(slot_utc)[0]
    else:
        slot_utc = snap_to_10m_slot_utc(target_slot_utc)[0]

    issue_date_str = str(assign_causal_issue_date(pd.DatetimeIndex([slot_utc])).iloc[0])

    base = fm.copy()
    base["slot_10m_utc"] = slot_utc
    base["issue_date"] = issue_date_str

    # Join Smoke 10m (nếu khớp slot; fallback 0.0)
    if smoke_10m_df is not None and not smoke_10m_df.empty:
        sm = smoke_10m_df.copy()
        sm["slot_10m_utc"] = snap_to_10m_slot_utc(sm["slot_10m_utc"])
        sm_slot = (
            sm[sm["slot_10m_utc"] == slot_utc]
            .groupby("grid_id", as_index=False)["smoke_prob"]
            .max()
        )
        base = base.merge(sm_slot, on="grid_id", how="left")
    else:
        base["smoke_prob"] = 0.0

    # Join Thermal 10m
    if thermal_10m_df is not None and not thermal_10m_df.empty:
        th = thermal_10m_df.copy()
        th["slot_10m_utc"] = snap_to_10m_slot_utc(th["slot_10m_utc"])
        th_slot = (
            th[th["slot_10m_utc"] == slot_utc]
            .groupby("grid_id", as_index=False)["thermal_anomaly_score"]
            .max()
        )
        base = base.merge(th_slot, on="grid_id", how="left")
    else:
        base["thermal_anomaly_score"] = 0.0

    # Join Weather Risk Daily theo (grid_id, issue_date), nếu chưa có ngày đó lấy ngày gần nhất <= issue_date
    if weather_daily_df is not None and not weather_daily_df.empty:
        wd = weather_daily_df[["grid_id", "issue_date", "weather_risk_prob"]].copy()
        wd["issue_date"] = wd["issue_date"].astype(str)
        wd_exact = wd[wd["issue_date"] == issue_date_str].drop_duplicates("grid_id")
        if wd_exact.empty:
            wd_past = wd[wd["issue_date"] <= issue_date_str].sort_values("issue_date")
            wd_exact = wd_past.groupby("grid_id", as_index=False).last()[["grid_id", "weather_risk_prob"]]
        else:
            wd_exact = wd_exact[["grid_id", "weather_risk_prob"]]
        base = base.merge(wd_exact, on="grid_id", how="left")
    else:
        base["weather_risk_prob"] = 0.0

    base = build_fusion_interaction_features(base)
    base["spatial_veto_passed"] = base["forest_density"] >= 0.20
    # Placeholder probabilities before Phase 3 Meta-Learner runs
    base["fusion_wildfire_prob"] = np.float32(0.0)
    base["attr_forest_mask"] = np.float32(0.0)
    base["attr_smoke_det"] = np.float32(0.0)
    base["attr_thermal_anom"] = np.float32(0.0)
    base["attr_weather_risk"] = np.float32(0.0)
    return validate_multimodal_df(base, "multimodal_fusion", strict=True)


def aggregate_10m_to_daily(
    obs_10m_df: pd.DataFrame,
    value_cols: list[str],
    agg_funcs: dict[str, str] | None = None,
    use_causal_cutoff: bool = True,
) -> pd.DataFrame:
    """Tổng hợp chuỗi 10 phút thành đặc trưng/tín hiệu theo (grid_id, issue_date)."""
    if obs_10m_df.empty:
        cols = ["grid_id", "issue_date", "n_slots_10m", *value_cols]
        return pd.DataFrame(columns=cols)

    df = obs_10m_df.copy()
    slots = snap_to_10m_slot_utc(df["slot_10m_utc"])
    df["issue_date"] = (
        assign_causal_issue_date(slots).values
        if use_causal_cutoff
        else assign_calendar_date_ict(slots).values
    )
    funcs = {c: (agg_funcs or {}).get(c, "max") for c in value_cols}
    funcs["slot_10m_utc"] = "nunique"
    grouped = df.groupby(["grid_id", "issue_date"], as_index=False).agg(funcs)
    return grouped.rename(columns={"slot_10m_utc": "n_slots_10m"})
