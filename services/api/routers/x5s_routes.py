"""services/api/routers/x5s_routes.py
-----------------------------------
API của mô hình X5s (lưới 0,1°, 2.793 ô): trạng thái, thông tin mô hình, bản tin theo ngày và chi tiết 1 ô.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from services.api.services.forecast.x5s_service import X5sUnavailable, get_x5s_service

router = APIRouter(prefix="/api/v1/x5s", tags=["X5s 0.1° Forecast"])


@router.get("/status", summary="X5s đã sẵn sàng chưa (đủ dữ liệu, đã nạp mô hình)")
def get_x5s_status() -> Dict[str, Any]:
    return get_x5s_service().status()


@router.get("/meta", summary="Thông tin mô hình X5s, khoảng ngày chấm được, ngày mẫu và chỉ số đánh giá")
def get_x5s_meta() -> Dict[str, Any]:
    try:
        return get_x5s_service().meta()
    except X5sUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/daily", summary="Bản tin X5s cho 1 ngày: xác suất 24/48/72h, tầng A, tầng B cho 2.793 ô")
def get_x5s_daily(
    date: Optional[str] = Query(None, description="Ngày phát bản tin YYYY-MM-DD; bỏ trống = ngày muộn nhất chấm được."),
    op: str = Query("fp_v5", description="Ngưỡng tầng A: 'fp_v5' (mặc định) hoặc 'f1'."),
) -> Dict[str, Any]:
    try:
        return get_x5s_service().daily(date, op)
    except X5sUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/cell/{grid_id}", summary="Chuỗi thời tiết 14 ngày, 3 ngày đích và lịch sử cháy của 1 ô 0,1°")
def get_x5s_cell(
    grid_id: str,
    date: Optional[str] = Query(None, description="Ngày phát bản tin YYYY-MM-DD."),
) -> Dict[str, Any]:
    try:
        return get_x5s_service().cell_history(grid_id, date)
    except X5sUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
