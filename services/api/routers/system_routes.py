"""services/api/routers/system_routes.py
-------------------------------------
Các API kiểm tra sức khỏe hệ thống, xác thực SHA-256 artifact và công bố
chỉ số kiểm toán mô hình Multi-Modal AI Fusion.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends

from services.api.core.model_registry import get_model_bundle
from services.api.core.security import admin_area
from services.api.schemas.forecast import (
    ArtifactStatusSchema,
    SystemAuditResponse,
    SystemHealthResponse,
)
from services.api.services.forecast.data_loader import get_dataset_date_bounds
from services.api.services.forecast.geo_utils import get_grid_spatial_index

router = APIRouter(prefix="/api/v1/system", tags=["System & Model Audit"])


@router.get(
    "/health",
    response_model=SystemHealthResponse,
    summary="Kiểm tra tình trạng sẵn sàng, dữ liệu và xác thực SHA-256 của mô hình",
)
def get_system_health() -> SystemHealthResponse:
    """Xác nhận mọi artifact bắt buộc đều khớp SHA-256 và dữ liệu đã nạp vào RAM."""
    bundle = get_model_bundle()
    spatial_index = get_grid_spatial_index()
    min_dt, max_dt = get_dataset_date_bounds()

    required_ok = all(rec.verified for rec in bundle.verified_artifacts if rec.required)
    artifacts = [ArtifactStatusSchema(**asdict(rec)) for rec in bundle.verified_artifacts]

    return SystemHealthResponse(
        status="healthy" if required_ok else "degraded",
        model_verified=required_ok,
        model_version=bundle.model_version,
        smoke_model_enabled=bundle.smoke_model_enabled,
        n_cells=len(spatial_index.cells),
        dataset_min_date=min_dt.strftime("%Y-%m-%d"),
        dataset_max_date=max_dt.strftime("%Y-%m-%d"),
        thresholds=bundle.thresholds,
        operational_modes=bundle.operational_modes,
        artifacts=artifacts,
    )


@router.get(
    "/audit",
    dependencies=[Depends(admin_area)],
    response_model=SystemAuditResponse,
    summary="Telemetry kiểm toán mô hình Multi-Modal (Out-of-Time Test 2025)",
)
def get_system_audit() -> SystemAuditResponse:
    """Trả về số liệu đánh giá từng mô hình thành phần và đối chứng Fusion."""
    bundle = get_model_bundle()
    return SystemAuditResponse(
        model_version=bundle.model_version,
        smoke_model_enabled=bundle.smoke_model_enabled,
        thresholds=bundle.thresholds,
        operational_modes=bundle.operational_modes,
        models_telemetry=bundle.models_telemetry,
        evaluation_report=bundle.evaluation_report,
    )
