"""src/backend/api/forecast_routes.py
----------------------------------
Các API REST nghiệp vụ dự báo cháy rừng hằng ngày, giải thích ô lưới chi tiết
và giao cắt tài sản không gian (GeoJSON).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from src.backend.api.schemas import (
    AssetIntersectRequest,
    AssetIntersectResponse,
    CellDetailResponse,
    DailyForecastResponse,
    DataQualitySchema,
)
from src.backend.services.forecast.data_loader import DataQualityAudit
from src.backend.services.forecast.service import get_forecast_service

router = APIRouter(prefix="/api/v1", tags=["Wildfire Forecast & Spatial Assets"])


def _to_quality_schema(audit: DataQualityAudit) -> DataQualitySchema:
    """Chuyển đổi DataQualityAudit sang Pydantic schema chuẩn hóa."""
    payload = asdict(audit)
    payload["degraded_cell_ids"] = list(audit.degraded_cell_ids)
    payload["reasons"] = list(audit.reasons)
    return DataQualitySchema(**payload)


@router.get(
    "/forecast/daily",
    response_model=DailyForecastResponse,
    summary="Dự báo nguy cơ cháy rừng toàn quốc (460 ô lưới 0.25°)",
)
def get_daily_forecast(
    date: Optional[str] = Query(
        None,
        description="Ngày phát bản tin (YYYY-MM-DD). Bỏ trống sẽ lấy ngày mới nhất trong dữ liệu.",
    ),
    live: bool = Query(
        False,
        description="Bật chế độ dự báo thời gian thực ngày mai qua Open-Meteo NWP.",
    ),
) -> DailyForecastResponse:
    """Trả về xác suất cháy ngày mai cho 460 ô lưới, Top 15 điểm nóng và cờ chất lượng dữ liệu."""
    service = get_forecast_service()
    try:
        scored = service.get_daily_forecast(requested_date=date, live=live)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return DailyForecastResponse(
        issue_date=scored.issue_date,
        target_date=scored.target_date,
        model_version=scored.model_version,
        data_quality=_to_quality_schema(scored.data_quality),
        summary=scored.summary,
        top_hotspots=scored.top_hotspots,
        cells=scored.cells,
    )


@router.get(
    "/forecast/cell/{grid_id}",
    response_model=CellDetailResponse,
    summary="Chi tiết chuỗi thời tiết 14 ngày & giải thích AI (TreeSHAP) cho 1 ô lưới",
)
def get_cell_forecast_detail(
    grid_id: str,
    date: Optional[str] = Query(
        None,
        description="Ngày phát bản tin (YYYY-MM-DD). Bỏ trống sẽ lấy ngày mới nhất.",
    ),
    live: bool = Query(
        False,
        description="Bật chế độ dự báo thời gian thực ngày mai qua Open-Meteo NWP.",
    ),
) -> CellDetailResponse:
    """Trả về diễn biến 14 ngày, Top 4 yếu tố tác động TreeSHAP và các ô lân cận trong ~30km."""
    service = get_forecast_service()
    try:
        detail = service.get_cell_detail(grid_id=grid_id, requested_date=date, live=live)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    detail["data_quality"] = _to_quality_schema(detail["data_quality"])
    return CellDetailResponse(**detail)


@router.post(
    "/assets/intersect",
    response_model=AssetIntersectResponse,
    summary="Giao cắt vùng tài sản rừng / hành lang lưới điện GeoJSON với bản đồ rủi ro",
)
def intersect_customer_asset(
    payload: AssetIntersectRequest,
    date: Optional[str] = Query(
        None,
        description="Ghi đè ngày phát bản tin (YYYY-MM-DD); mặc định lấy từ body hoặc ngày mới nhất.",
    ),
    live: bool = Query(
        False,
        description="Bật chế độ dự báo thời gian thực ngày mai qua Open-Meteo NWP.",
    ),
) -> AssetIntersectResponse:
    """Phân tích các ô lưới bị cắt trực tiếp và vùng đệm lân cận ~30km (Queen-8) quanh tài sản."""
    service = get_forecast_service()
    target_date = date or payload.date
    is_live = bool(live or payload.live)
    try:
        result = service.intersect_asset(
            geojson_obj=payload.geojson,
            requested_date=target_date,
            asset_name=payload.asset_name or "Tài sản khách hàng",
            live=is_live,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["data_quality"] = _to_quality_schema(result["data_quality"])
    return AssetIntersectResponse(**result)
