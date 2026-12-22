"""services/api/routers/verify_routes.py
-------------------------------------
Xác minh đa nguồn một nghi vấn cháy rừng: ảnh (upload/webcam) + cảm biến khói (tuỳ chọn) + vị trí/thời gian
-> điểm nóng vệ tinh, khí dung CAMS, dự báo v4, lớp phủ -> kết luận chung có ghi rõ từng nguồn.
Logic nằm ở ``vnfire.ops.multisource``. Giờ Việt Nam (UTC+7).
"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime
from typing import Any, Optional

from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image

from vnfire.ops import multisource as ms
from services.api.core.security import v4_access

router = APIRouter(prefix="/api/v4", tags=["v4 Xác minh đa nguồn"], dependencies=[Depends(v4_access)])


def _parse_time(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.strip().replace("Z", ""))
    except ValueError as exc:
        raise HTTPException(400, f"Thời gian không hợp lệ (dùng YYYY-MM-DDTHH:MM, giờ VN): {s}") from exc


def _image_result(pil: Image.Image, name: str) -> dict[str, Any]:
    from services.api.routers.forecast_routes import _classify_smoke_alert, _infer_smoke_on_pil

    t0 = time.perf_counter()
    res = _infer_smoke_on_pil(pil)
    lvl, tier, expl = _classify_smoke_alert(res["smoke_prob"], res["flame_prob"], res["forest_bg_fraction"], name, res)
    return {"alert_level": lvl, "confidence_tier": tier, "smoke_prob": res["smoke_prob"], "smoke_threshold": res["smoke_threshold"],
            "flame_colour_rule": res["flame_prob"], "yolo_best_conf": res["yolo_best_conf"], "boxes": res["boxes"],
            "image_size": res["image_size"], "model_used": res["model_used"], "explanation_vi": expl,
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1)}


def _iot_result(sensor_json: str, lat: Optional[float], lon: Optional[float]) -> dict[str, Any]:
    from services.api.routers.iot_routes import IoTSensorReading, _score_iot_reading

    try:
        payload = json.loads(sensor_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"sensor_json không phải JSON: {exc}") from exc
    payload.setdefault("device_id", "manual")
    if lat is not None and lon is not None:
        payload.setdefault("lat", lat)
        payload.setdefault("lon", lon)
    try:
        reading = IoTSensorReading(**payload)
    except Exception as exc:  # pydantic validation
        raise HTTPException(400, f"Số đo cảm biến thiếu/không hợp lệ: {exc}") from exc
    p, eng, model_used, thr = _score_iot_reading(reading)
    lvl = "CRITICAL" if p >= max(thr, 0.70) else "WARNING" if p >= max(thr, 0.45) else "WATCH" if p >= 0.20 else "NORMAL"
    return {"smoke_prob": round(float(p), 4), "alert_level": lvl, "fire_alarm_triggered": bool(p >= thr),
            "threshold": thr, "model_used": model_used}


@router.post("/verify", summary="Xác minh đa nguồn: ảnh/webcam + vị trí/thời gian (+ cảm biến) -> kết luận chung")
async def verify(
    file: Optional[UploadFile] = File(None, description="Ảnh hiện trường (upload hoặc khung hình webcam)"),
    lat: Optional[float] = Form(None, description="Vĩ độ; bỏ trống = lấy từ GPS trong ảnh (EXIF) nếu có"),
    lon: Optional[float] = Form(None, description="Kinh độ"),
    time_vn: Optional[str] = Form(None, description="YYYY-MM-DDTHH:MM giờ VN; bỏ trống = giờ chụp trong ảnh hoặc bây giờ"),
    sensor_json: Optional[str] = Form(None, description="Tuỳ chọn: số đo cảm biến khói (JSON theo /api/v1/iot/ingest)"),
    location_hint: Optional[str] = Form(None, description="Nguồn vị trí do client báo: manual | browser"),
) -> dict[str, Any]:
    t_start = time.perf_counter()
    image_result = None
    exif_lat = exif_lon = None
    exif_time = None
    if file is not None:
        raw = await file.read()
        if raw:
            try:
                pil0 = Image.open(io.BytesIO(raw))
                exif_lat, exif_lon, exif_time = ms.exif_location_time(pil0)
                pil = pil0.convert("RGB")
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(400, f"Định dạng ảnh không hợp lệ: {exc}") from exc
            image_result = await run_in_threadpool(_image_result, pil, file.filename or "anh")  # không chặn các request khác
    if lat is not None and lon is not None:
        loc_src = location_hint if location_hint in ("manual", "browser") else "manual"
    elif exif_lat is not None:
        lat, lon, loc_src = exif_lat, exif_lon, "exif"
    else:
        loc_src = "none"
    t = _parse_time(time_vn)
    if t is not None:
        t_src = "manual"
    elif exif_time is not None:
        t, t_src = exif_time, "exif"
    else:
        t, t_src = ms.now_vn(), "now"
    iot_result = await run_in_threadpool(_iot_result, sensor_json, lat, lon) if sensor_json else None
    # ms.assess gọi mạng (FIRMS, Open-Meteo...) -> chạy trong threadpool để API không đứng trong lúc xác minh
    out = await run_in_threadpool(lambda: ms.assess(image_result=image_result, iot_result=iot_result, lat=lat, lon=lon, t_vn=t,
                                                    location_source=loc_src, time_source=t_src))
    out["elapsed_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
    return out
