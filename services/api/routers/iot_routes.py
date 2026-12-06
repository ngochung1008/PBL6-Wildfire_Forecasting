"""services/api/routers/iot_routes.py
-------------------------------------
Mô-đun Edge Sensor IoT độc lập (`POST /api/v1/iot/ingest` & `GET /api/v1/iot/readings`).

Thiết kế tách biệt hoàn toàn với tập huấn luyện vệ tinh/khí tượng toàn quốc:
- Dữ liệu từ trạm cảm biến thực địa (PM1.0, PM2.5, TVOC, eCO2, Raw H2, Raw Ethanol, T, RH)
  được tiếp nhận, ánh xạ về ô lưới chuẩn 0.10° (`VN_010_LLLL_LLLLL`), chấm điểm tức thời
  bằng `iot_branch` của `models/smoke_sensor/smoke_sensor_prod.joblib` (kèm ngưỡng vật lý dự phòng)
  và lưu tách biệt vào nhật ký Edge Telemetry (`data/02b_smoke_sensor_aerosol/edge_telemetry/`).
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from services.api.core.model_registry import PROJECT_ROOT

router = APIRouter(prefix="/api/v1/iot", tags=["Edge IoT Smoke Sensors (Standalone)"])

IOT_MODEL_PATH = PROJECT_ROOT / "models" / "smoke_sensor" / "smoke_sensor_prod.joblib"
EDGE_LOG_PATH = PROJECT_ROOT / "data" / "02b_smoke_sensor_aerosol" / "edge_telemetry" / "iot_ingest_log.jsonl"

IOT_FEATURE_COLS = [
    "Temperature[C]",
    "Humidity[%]",
    "TVOC[ppb]",
    "eCO2[ppm]",
    "Raw H2",
    "Raw Ethanol",
    "Pressure[hPa]",
    "PM1.0",
    "PM2.5",
    "pm25_pm10_ratio",
    "nc_fine_ratio",
    "tvoc_log1p",
    "eco2_excess",
    "delta_tvoc",
    "delta_eco2",
    "delta_pm25",
]

_IOT_LOCK = threading.Lock()
_IOT_MODEL_BUNDLE: Optional[Dict[str, Any]] = None
_DEVICE_HISTORY: Dict[str, Deque[Dict[str, float]]] = defaultdict(lambda: deque(maxlen=5))
_RECENT_EVENTS: Deque[Dict[str, Any]] = deque(maxlen=200)


class IoTSensorReading(BaseModel):
    device_id: str = Field(..., min_length=2, max_length=64, examples=["NODE_HOANGLIEN_01"])
    lat: float = Field(..., ge=8.0, le=24.0, examples=[22.33])
    lon: float = Field(..., ge=102.0, le=110.0, examples=[103.82])
    timestamp_utc: Optional[str] = Field(default=None, description="ISO-8601 UTC timestamp; mặc định thời điểm hiện tại.")
    temperature_c: float = Field(..., ge=-20.0, le=120.0, examples=[34.2])
    humidity_pct: float = Field(..., ge=0.0, le=100.0, examples=[38.5])
    tvoc_ppb: float = Field(..., ge=0.0, examples=[420.0])
    eco2_ppm: float = Field(..., ge=300.0, examples=[850.0])
    raw_h2: float = Field(default=12900.0)
    raw_ethanol: float = Field(default=19800.0)
    pressure_hpa: float = Field(default=939.0, ge=500.0, le=1100.0)
    pm1_0: float = Field(..., ge=0.0, examples=[18.5])
    pm2_5: float = Field(..., ge=0.0, examples=[42.0])
    nc0_5: float = Field(default=1.2, ge=0.0)
    nc1_0: float = Field(default=0.8, ge=0.0)
    nc2_5: float = Field(default=0.2, ge=0.0)


class IoTIngestResponse(BaseModel):
    status: str
    device_id: str
    grid_id_010: str
    grid_id_025: str
    timestamp_utc: str
    smoke_prob: float
    alert_level: str
    fire_alarm_triggered: bool
    model_used: str
    inference_ms: float
    engineered_features: Dict[str, float]
    isolation_note: str


def _snap_grid_id(lat: float, lon: float, step: float, prefix: str) -> str:
    s_lat = round(round(lat / step) * step, 2)
    s_lon = round(round(lon / step) * step, 2)
    return f"{prefix}_{int(round(s_lat * 100)):04d}_{int(round(s_lon * 100)):05d}"


def _get_iot_branch() -> Dict[str, Any]:
    global _IOT_MODEL_BUNDLE
    if _IOT_MODEL_BUNDLE is not None:
        return _IOT_MODEL_BUNDLE

    with _IOT_LOCK:
        if _IOT_MODEL_BUNDLE is not None:
            return _IOT_MODEL_BUNDLE

        if IOT_MODEL_PATH.is_file():
            try:
                raw = joblib.load(IOT_MODEL_PATH)
                iot_branch = raw.get("iot_branch") if isinstance(raw, dict) else None
                if isinstance(iot_branch, dict) and (iot_branch.get("lgb") is not None or iot_branch.get("model") is not None):
                    _IOT_MODEL_BUNDLE = {
                        "lgb": iot_branch.get("lgb") or iot_branch.get("model"),
                        "second_model": iot_branch.get("second_model"),
                        "second_name": str(iot_branch.get("second_name", "xgb")),
                        "calibrator": iot_branch.get("calibrator"),
                        "feature_cols": list(iot_branch.get("feature_cols") or IOT_FEATURE_COLS),
                        "threshold": float(iot_branch.get("threshold", 0.50)),
                        "model_used": f"Edge IoT Ensemble (lgb+{iot_branch.get('second_name', 'xgb')}+{iot_branch.get('calibrator_type', 'isotonic')})",
                    }
                    return _IOT_MODEL_BUNDLE
            except Exception:
                pass

        _IOT_MODEL_BUNDLE = {
            "lgb": None,
            "second_model": None,
            "second_name": "",
            "calibrator": None,
            "feature_cols": list(IOT_FEATURE_COLS),
            "threshold": 0.50,
            "model_used": "Edge IoT Physical Gas/PM Threshold Fallback",
        }
        return _IOT_MODEL_BUNDLE


def _score_iot_reading(reading: IoTSensorReading) -> tuple[float, Dict[str, float], str, float]:
    """Compute strictly causal rolling deltas for this device and score smoke probability."""
    with _IOT_LOCK:
        hist = list(_DEVICE_HISTORY[reading.device_id])
        prev_tvoc = float(np.mean([h["tvoc"] for h in hist])) if hist else reading.tvoc_ppb
        prev_eco2 = float(np.mean([h["eco2"] for h in hist])) if hist else reading.eco2_ppm
        prev_pm25 = float(np.mean([h["pm25"] for h in hist])) if hist else reading.pm2_5
        _DEVICE_HISTORY[reading.device_id].append(
            {"tvoc": reading.tvoc_ppb, "eco2": reading.eco2_ppm, "pm25": reading.pm2_5}
        )

    pm25_pm10_ratio = float(reading.pm2_5 / max(reading.pm1_0, 1e-3))
    nc_fine_ratio = float(reading.nc0_5 / max(reading.nc1_0 + reading.nc2_5, 1e-3))
    tvoc_log1p = float(math.log1p(max(reading.tvoc_ppb, 0.0)))
    eco2_excess = float(reading.eco2_ppm - 400.0)
    delta_tvoc = float(reading.tvoc_ppb - prev_tvoc)
    delta_eco2 = float(reading.eco2_ppm - prev_eco2)
    delta_pm25 = float(reading.pm2_5 - prev_pm25)

    row = {
        "Temperature[C]": reading.temperature_c,
        "Humidity[%]": reading.humidity_pct,
        "TVOC[ppb]": reading.tvoc_ppb,
        "eCO2[ppm]": reading.eco2_ppm,
        "Raw H2": reading.raw_h2,
        "Raw Ethanol": reading.raw_ethanol,
        "Pressure[hPa]": reading.pressure_hpa,
        "PM1.0": reading.pm1_0,
        "PM2.5": reading.pm2_5,
        "pm25_pm10_ratio": pm25_pm10_ratio,
        "nc_fine_ratio": nc_fine_ratio,
        "tvoc_log1p": tvoc_log1p,
        "eco2_excess": eco2_excess,
        "delta_tvoc": delta_tvoc,
        "delta_eco2": delta_eco2,
        "delta_pm25": delta_pm25,
    }

    bundle = _get_iot_branch()
    lgb_m = bundle["lgb"]
    sec_m = bundle["second_model"]
    calibrator = bundle["calibrator"]
    threshold = float(bundle["threshold"])

    if lgb_m is not None:
        X = pd.DataFrame([{c: float(row.get(c, 0.0)) for c in bundle["feature_cols"]}], dtype=np.float32)
        p1 = float(lgb_m.predict_proba(X)[0, 1]) if hasattr(lgb_m, "predict_proba") else float(lgb_m.predict(X)[0])
        if sec_m is not None:
            p2 = float(sec_m.predict_proba(X)[0, 1]) if hasattr(sec_m, "predict_proba") else float(sec_m.predict(X)[0])
            raw_prob = 0.5 * p1 + 0.5 * p2
        else:
            raw_prob = p1
        if calibrator is not None:
            try:
                if hasattr(calibrator, "predict_proba"):
                    prob = float(calibrator.predict_proba(np.array([[raw_prob]], dtype=np.float32))[0, 1])
                else:
                    prob = float(calibrator.predict(np.array([raw_prob], dtype=np.float32))[0])
            except Exception:
                prob = raw_prob
        else:
            prob = raw_prob
    else:
        # Physical gas/particulate fallback score
        z = (
            0.015 * max(0.0, reading.pm2_5 - 35.0)
            + 0.0025 * max(0.0, reading.tvoc_ppb - 150.0)
            + 0.0020 * max(0.0, reading.eco2_ppm - 550.0)
            + 0.03 * max(0.0, reading.temperature_c - 38.0)
            - 2.2
        )
        prob = 1.0 / (1.0 + math.exp(-float(np.clip(z, -20.0, 20.0))))

    prob = float(np.clip(prob, 0.0, 1.0))
    eng = {
        "pm25_pm10_ratio": round(pm25_pm10_ratio, 4),
        "nc_fine_ratio": round(nc_fine_ratio, 4),
        "tvoc_log1p": round(tvoc_log1p, 4),
        "eco2_excess": round(eco2_excess, 2),
        "delta_tvoc": round(delta_tvoc, 2),
        "delta_eco2": round(delta_eco2, 2),
        "delta_pm25": round(delta_pm25, 2),
    }
    return prob, eng, str(bundle["model_used"]), threshold


@router.post(
    "/ingest",
    response_model=IoTIngestResponse,
    summary="Tiếp nhận & chấm điểm tức thời cảm biến khói IoT hiện trường (Edge Sensor độc lập)",
)
def ingest_iot_sensor_reading(payload: IoTSensorReading) -> IoTIngestResponse:
    t0 = time.perf_counter()
    ts_utc = payload.timestamp_utc or datetime.now(tz=timezone.utc).isoformat()
    grid_010 = _snap_grid_id(payload.lat, payload.lon, 0.10, "VN_010")
    grid_025 = _snap_grid_id(payload.lat, payload.lon, 0.25, "VN_025")

    smoke_prob, eng, model_used, threshold = _score_iot_reading(payload)
    if smoke_prob >= max(threshold, 0.70):
        alert_level = "CRITICAL"
    elif smoke_prob >= max(threshold, 0.45):
        alert_level = "WARNING"
    elif smoke_prob >= 0.20:
        alert_level = "WATCH"
    else:
        alert_level = "NORMAL"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    record = {
        "status": "ingested",
        "device_id": payload.device_id,
        "grid_id_010": grid_010,
        "grid_id_025": grid_025,
        "timestamp_utc": ts_utc,
        "smoke_prob": round(smoke_prob, 4),
        "alert_level": alert_level,
        "fire_alarm_triggered": bool(smoke_prob >= threshold),
        "model_used": model_used,
        "inference_ms": elapsed_ms,
        "engineered_features": eng,
        "isolation_note": "Stored in isolated Edge Sensor telemetry stream; NOT mixed into national satellite/weather training.",
    }

    with _IOT_LOCK:
        _RECENT_EVENTS.appendleft(record)
        try:
            EDGE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with EDGE_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({**record, "raw_input": payload.model_dump()}, ensure_ascii=False) + "\n")
        except Exception:
            pass

    return IoTIngestResponse(**record)


@router.get(
    "/readings",
    summary="Tra cứu các bản ghi cảm biến IoT Edge vừa tiếp nhận",
)
def list_recent_iot_readings(
    device_id: Optional[str] = Query(default=None, description="Lọc theo mã thiết bị Edge."),
    limit: int = Query(default=50, ge=1, le=200),
) -> Dict[str, Any]:
    with _IOT_LOCK:
        items = list(_RECENT_EVENTS)
    if device_id:
        items = [r for r in items if r["device_id"] == device_id]
    return {
        "count": len(items[:limit]),
        "readings": items[:limit],
        "isolation_note": "Independent Edge Sensor stream (excluded from national training sets).",
    }
