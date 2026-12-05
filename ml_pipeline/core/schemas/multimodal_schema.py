"""Canonical Multi-Modal Schemas & Validators for Vietnam Wildfire AI Fusion.

Định nghĩa hợp đồng dữ liệu chuẩn hóa giữa 4 mô hình AI và Bộ Hợp Nhất:
1. ``forest_mask_grid`` (Model 1 — Sentinel-2 + ESA WorldCover 10m Forest Mask)
2. ``smoke_obs_10m`` (Model 2 — Smoke Plume Detection 10m / Optical Satellite)
3. ``thermal_anom_10m`` (Model 3 — Himawari-9 B07-B13 10m + VIIRS 375m Thermal Anomaly)
4. ``weather_risk_daily`` (Model 4 — Daily Weather Risk & Cross-Verified Labels)
5. ``multimodal_fusion`` (Meta-Learner Feature Vector + Spatial Veto + Attribution)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

UTC_TZ = timezone.utc
ICT_TZ = timezone(timedelta(hours=7), name="Asia/Ho_Chi_Minh")
HIMAWARI_CADENCE_MINUTES = 10
DAILY_ISSUE_CUTOFF_HOUR_ICT = 16

FUSION_FEATURE_COLUMNS: tuple[str, ...] = (
    "forest_density",
    "smoke_prob",
    "thermal_anomaly_score",
    "weather_risk_prob",
    "forest_x_thermal",
    "forest_x_smoke",
    "thermal_x_weather",
    "smoke_x_weather",
)


@dataclass(slots=True)
class ForestMaskGridRecord:
    """Bản ghi Mặt nạ Rừng theo ô lưới 0.25° (đầu ra Model 1)."""

    grid_id: str
    ecoregion: str
    forest_mask_ratio: float
    tree_cover_10_ratio: float
    mangrove_95_ratio: float
    is_forest_eligible: bool
    pixel_count: int
    model_version: str
    updated_at_utc: datetime


@dataclass(slots=True)
class SmokeObservation10m:
    """Bản ghi phát hiện luồng khói chuẩn hóa khung 10 phút (đầu ra Model 2)."""

    grid_id: str
    slot_10m_utc: datetime
    timestamp_10m_ict: datetime
    issue_date: str
    source: str
    smoke_prob: float
    smoke_box_count: int
    max_box_conf: float
    cloud_fraction: float
    artifact_path: str
    quality_flag: str = "ok"


@dataclass(slots=True)
class ThermalAnomaly10m:
    """Bản ghi dị thường nhiệt chuẩn hóa khung 10 phút (đầu ra Model 3)."""

    grid_id: str
    slot_10m_utc: datetime
    timestamp_10m_ict: datetime
    issue_date: str
    bt_b07_k: float
    bt_b13_k: float
    delta_bt_k: float
    contextual_delta_bt_k: float
    viirs_frp_mw: float
    viirs_hotspot_count: int
    viirs_max_conf: float
    thermal_anomaly_score: float
    is_confirmed_negative_source: bool
    source: str = "fused_thermal"


@dataclass(slots=True)
class WeatherRiskDailyRecord:
    """Bản ghi rủi ro khí tượng hằng ngày & nhãn làm sạch 3 điều kiện (Model 4)."""

    grid_id: str
    issue_date: str
    target_date: str
    ffmc: float
    dmc: float
    dc: float
    isi: float
    bui: float
    fwi: float
    rh_min: float
    t2m_max: float
    wind_max: float
    rain_3d: float
    vpd_mean: float
    weather_risk_prob: float
    label_raw: float
    label_clean: float
    label_verification_tier: str
    rejection_reason: str = ""


@dataclass(slots=True)
class MultiModalFusionRecord:
    """Vector đầu vào & giải trình đóng góp cho Bộ Hợp Nhất Đa Mô Hình."""

    grid_id: str
    slot_10m_utc: datetime
    issue_date: str
    forest_density: float
    smoke_prob: float
    thermal_anomaly_score: float
    weather_risk_prob: float
    forest_x_thermal: float
    forest_x_smoke: float
    thermal_x_weather: float
    smoke_x_weather: float
    spatial_veto_passed: bool
    fusion_wildfire_prob: float
    attr_forest_mask: float
    attr_smoke_det: float
    attr_thermal_anom: float
    attr_weather_risk: float


# Đặc tả kiểu cột (logical type tag dùng cho cả pandas & pyarrow)
SCHEMA_SPECS: dict[str, dict[str, str]] = {
    "forest_mask_grid": {
        "grid_id": "string",
        "ecoregion": "string",
        "forest_mask_ratio": "float32",
        "tree_cover_10_ratio": "float32",
        "mangrove_95_ratio": "float32",
        "is_forest_eligible": "bool",
        "pixel_count": "int64",
        "model_version": "string",
        "updated_at_utc": "timestamp_utc",
    },
    "smoke_obs_10m": {
        "grid_id": "string",
        "slot_10m_utc": "timestamp_utc",
        "timestamp_10m_ict": "timestamp_ict",
        "issue_date": "string",
        "source": "string",
        "smoke_prob": "float32",
        "smoke_box_count": "int32",
        "max_box_conf": "float32",
        "cloud_fraction": "float32",
        "artifact_path": "string",
        "quality_flag": "string",
    },
    "thermal_anom_10m": {
        "grid_id": "string",
        "slot_10m_utc": "timestamp_utc",
        "timestamp_10m_ict": "timestamp_ict",
        "issue_date": "string",
        "bt_b07_k": "float32",
        "bt_b13_k": "float32",
        "delta_bt_k": "float32",
        "contextual_delta_bt_k": "float32",
        "viirs_frp_mw": "float32",
        "viirs_hotspot_count": "int32",
        "viirs_max_conf": "float32",
        "thermal_anomaly_score": "float32",
        "is_confirmed_negative_source": "bool",
        "source": "string",
    },
    "weather_risk_daily": {
        "grid_id": "string",
        "issue_date": "string",
        "target_date": "string",
        "ffmc": "float32",
        "dmc": "float32",
        "dc": "float32",
        "isi": "float32",
        "bui": "float32",
        "fwi": "float32",
        "rh_min": "float32",
        "t2m_max": "float32",
        "wind_max": "float32",
        "rain_3d": "float32",
        "vpd_mean": "float32",
        "weather_risk_prob": "float32",
        "label_raw": "float32",
        "label_clean": "float32",
        "label_verification_tier": "string",
        "rejection_reason": "string",
    },
    "multimodal_fusion": {
        "grid_id": "string",
        "slot_10m_utc": "timestamp_utc",
        "issue_date": "string",
        "forest_density": "float32",
        "smoke_prob": "float32",
        "thermal_anomaly_score": "float32",
        "weather_risk_prob": "float32",
        "forest_x_thermal": "float32",
        "forest_x_smoke": "float32",
        "thermal_x_weather": "float32",
        "smoke_x_weather": "float32",
        "spatial_veto_passed": "bool",
        "fusion_wildfire_prob": "float32",
        "attr_forest_mask": "float32",
        "attr_smoke_det": "float32",
        "attr_thermal_anom": "float32",
        "attr_weather_risk": "float32",
    },
}

_PA_TYPE_MAP: dict[str, pa.DataType] = {
    "string": pa.string(),
    "float32": pa.float32(),
    "int32": pa.int32(),
    "int64": pa.int64(),
    "bool": pa.bool_(),
    "timestamp_utc": pa.timestamp("ms", tz="UTC"),
    "timestamp_ict": pa.timestamp("ms", tz="Asia/Ho_Chi_Minh"),
}

_RANGE_CONSTRAINTS: dict[str, dict[str, tuple[float, float]]] = {
    "forest_mask_grid": {
        "forest_mask_ratio": (0.0, 1.0),
        "tree_cover_10_ratio": (0.0, 1.0),
        "mangrove_95_ratio": (0.0, 1.0),
    },
    "smoke_obs_10m": {
        "smoke_prob": (0.0, 1.0),
        "max_box_conf": (0.0, 1.0),
        "cloud_fraction": (0.0, 1.0),
    },
    "thermal_anom_10m": {
        "viirs_max_conf": (0.0, 1.0),
        "thermal_anomaly_score": (0.0, 1.0),
    },
    "multimodal_fusion": {
        "forest_density": (0.0, 1.0),
        "smoke_prob": (0.0, 1.0),
        "thermal_anomaly_score": (0.0, 1.0),
        "weather_risk_prob": (0.0, 1.0),
        "fusion_wildfire_prob": (0.0, 1.0),
    },
}


def pyarrow_schema_for(schema_name: str) -> pa.Schema:
    """Trả về `pyarrow.Schema` chuẩn cho tên schema đã đăng ký."""
    if schema_name not in SCHEMA_SPECS:
        raise KeyError(f"Unknown multimodal schema: {schema_name}")
    fields = [pa.field(col, _PA_TYPE_MAP[dtype]) for col, dtype in SCHEMA_SPECS[schema_name].items()]
    return pa.schema(fields)


def empty_dataframe_for_schema(schema_name: str) -> pd.DataFrame:
    """Khởi tạo DataFrame rỗng đúng chuẩn tên cột và dtype của schema."""
    if schema_name not in SCHEMA_SPECS:
        raise KeyError(f"Unknown multimodal schema: {schema_name}")
    cols: dict[str, pd.Series] = {}
    for col, tag in SCHEMA_SPECS[schema_name].items():
        if tag == "string":
            cols[col] = pd.Series(dtype="object")
        elif tag == "float32":
            cols[col] = pd.Series(dtype="float32")
        elif tag == "int32":
            cols[col] = pd.Series(dtype="int32")
        elif tag == "int64":
            cols[col] = pd.Series(dtype="int64")
        elif tag == "bool":
            cols[col] = pd.Series(dtype="bool")
        elif tag == "timestamp_utc":
            cols[col] = pd.Series(dtype="datetime64[ms, UTC]")
        elif tag == "timestamp_ict":
            cols[col] = pd.Series(dtype="datetime64[ms, Asia/Ho_Chi_Minh]")
    return pd.DataFrame(cols)


def records_to_dataframe(records: list[Any], schema_name: str) -> pd.DataFrame:
    """Chuyển danh sách dataclass records thành DataFrame và kiểm chuẩn."""
    if not records:
        return empty_dataframe_for_schema(schema_name)
    df = pd.DataFrame([asdict(r) for r in records])
    return validate_multimodal_df(df, schema_name, strict=True)


def build_fusion_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tính 4 đặc trưng tương tác đa mô hình một cách đồng nhất."""
    out = df.copy()
    forest = pd.to_numeric(out["forest_density"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    smoke = pd.to_numeric(out["smoke_prob"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    thermal = pd.to_numeric(out["thermal_anomaly_score"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    weather = pd.to_numeric(out["weather_risk_prob"], errors="coerce").fillna(0.0).clip(0.0, 1.0)

    out["forest_density"] = forest.astype(np.float32)
    out["smoke_prob"] = smoke.astype(np.float32)
    out["thermal_anomaly_score"] = thermal.astype(np.float32)
    out["weather_risk_prob"] = weather.astype(np.float32)
    out["forest_x_thermal"] = (forest * thermal).astype(np.float32)
    out["forest_x_smoke"] = (forest * smoke).astype(np.float32)
    out["thermal_x_weather"] = (thermal * weather).astype(np.float32)
    out["smoke_x_weather"] = (smoke * weather).astype(np.float32)
    return out


def validate_multimodal_df(
    df: pd.DataFrame,
    schema_name: str,
    strict: bool = True,
) -> pd.DataFrame:
    """Kiểm tra & ép kiểu DataFrame theo hợp đồng schema chuẩn hóa."""
    if schema_name not in SCHEMA_SPECS:
        raise KeyError(f"Unknown multimodal schema: {schema_name}")
    spec = SCHEMA_SPECS[schema_name]
    missing = [col for col in spec if col not in df.columns]
    if missing:
        raise ValueError(f"Schema '{schema_name}' missing columns: {missing}")

    out = df.copy()
    for col, tag in spec.items():
        if tag == "string":
            out[col] = out[col].fillna("").astype(str)
        elif tag == "float32":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
        elif tag == "int32":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(np.int32)
        elif tag == "int64":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(np.int64)
        elif tag == "bool":
            out[col] = out[col].fillna(False).astype(bool)
        elif tag == "timestamp_utc":
            ts = pd.to_datetime(out[col], utc=True, errors="coerce")
            out[col] = ts.dt.as_unit("ms")
        elif tag == "timestamp_ict":
            ts = pd.to_datetime(out[col], utc=True, errors="coerce").dt.tz_convert("Asia/Ho_Chi_Minh")
            out[col] = ts.dt.as_unit("ms")

    if strict and len(out) > 0:
        for col, (lo, hi) in _RANGE_CONSTRAINTS.get(schema_name, {}).items():
            vals = out[col].dropna()
            if len(vals) > 0 and ((vals < lo - 1e-6).any() or (vals > hi + 1e-6).any()):
                raise ValueError(
                    f"Schema '{schema_name}' column '{col}' outside [{lo}, {hi}]: "
                    f"min={vals.min()}, max={vals.max()}"
                )
    return out
