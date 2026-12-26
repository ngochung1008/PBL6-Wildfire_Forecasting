"""API chỉ đọc cho bộ chuyển đổi mô hình: Lựa chọn 1 = shared2 (v5U / X5s), Lựa chọn 2 = v5.0 + NWP."""

from __future__ import annotations

import json
from datetime import date as Date, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from services.api.core.security import admin_area, v4_access
from services.api.routers.v4_routes import _eval_grid
from services.api.services import shared2_store as store
from vnfire.config import OPS_MAX_LEAD, V4_PRED

router = APIRouter(prefix="/api/v4/shared2", tags=["Bộ chuyển đổi mô hình (shared2 và v5.0 + NWP)"], dependencies=[Depends(v4_access)])

Window = Literal["24h", "48h", "72h"]


def _guard(fn, *args) -> Any:
    try:
        return fn(*args)
    except store.PackError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/models", summary="Trạng thái sẵn sàng, nhãn, loại xác suất và giới hạn của từng mô hình")
def models() -> dict[str, Any]:
    s = _guard(store.summary)
    period = {"from": s["period"]["from"], "to": s["period"]["to"], "days": s["period"]["days"], "snpp_lost_from": s["period"]["snpp_lost_from"]}
    p = V4_PRED / "latest.json"
    as_of = json.loads(p.read_text(encoding="utf-8")).get("as_of") if p.is_file() else None
    out = []
    for key, info in store.MODEL_INFO.items():
        if key == "v50":
            live: dict[str, Any] = {
                "status": "ready" if as_of else "no_bulletin", "as_of": as_of, "reason": None if as_of else "Chưa có bản tin v5.0 nào.",
                "last_date": str(Date.fromisoformat(as_of) + timedelta(days=OPS_MAX_LEAD)) if as_of else None}
            limits = ["Khi đứng cạnh shared2 ở khung 48 và 72 giờ, xác suất là số quy đổi 1 − ∏(1 − p) từ các ngày đơn."]
        else:
            live = store.live_status(key)
            limits = ["Bản fold F5: học đến 31/12/2025, tinh chỉnh trên 01–07/2026. Chỉ so công bằng được trong 79 ngày 23/09–10/12/2026.",
                      "Không có tầm 4–7 ngày.", "Chưa được kiểm chứng ở mùa cao điểm tháng 3–4."]
        out.append({"key": key, **info, "thresholds": s["thresholds"][key], "archive": period, "live": live, "limits": limits})
    return {"models": out, "archive": period, "live_max_lead_days": {"shared2": 3, "v50": OPS_MAX_LEAD}, "threshold_source": s["threshold_source"]}


@router.get("/grid", summary="2.793 ô của lưới 0,1° (thứ tự ô dùng chung cho các mảng p, rank, level)")
def grid() -> dict[str, Any]:
    return {"n": len(_eval_grid()), "cells": _eval_grid()}


@router.get("/day", dependencies=[Depends(admin_area)], summary="Một ngày trong 79 ngày đối chiếu: dự báo từng ô, ô cháy thật (L0, LU) và điểm số ngày đó")
def day(
    date: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="Ngày đầu của khung dự báo, YYYY-MM-DD"),
    window: Window = Query("24h"),
    model: Literal["v5U", "X5s", "v50"] = Query("v5U"),
) -> dict[str, Any]:
    try:
        Date.fromisoformat(date)
    except ValueError as exc:
        raise HTTPException(400, f"Ngày {date} không tồn tại") from exc
    try:
        return _guard(store.archive_day, model, date, window)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc


@router.get("/live", summary="Bản tin hằng ngày của shared2; chưa có nguồn mới thì trả stale_data và không kèm xác suất")
def live(model: Literal["v5U", "X5s"] = Query("v5U"), window: Window = Query("24h")) -> dict[str, Any]:
    return {**_guard(store.live_day, model, window), "fallback": "v50"}


@router.get("/summary", dependencies=[Depends(admin_area)], summary="Bảng đối chiếu và nghiên cứu kết hợp đã kiểm chứng (đọc reports/shared2/summary.json)")
def summary() -> dict[str, Any]:
    return _guard(store.summary)
