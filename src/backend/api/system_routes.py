"""src/backend/api/system_routes.py
--------------------------------
Các API kiểm tra sức khỏe hệ thống, xác thực SHA-256 artifact và công bố
chỉ số kiểm toán mô hình từ `models/training_summary_all_single_day.json`.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict

from fastapi import APIRouter

from src.backend.api.schemas import (
    ArtifactStatusSchema,
    SystemAuditResponse,
    SystemHealthResponse,
)
from src.backend.core.model_registry import get_model_bundle
from src.backend.services.forecast.data_loader import get_base_dataset
from src.backend.services.forecast.geo_utils import get_grid_spatial_index

router = APIRouter(prefix="/api/v1/system", tags=["System & Model Audit"])


def _extract_model_telemetry(model_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Lọc các chỉ số kiểm toán trọng tâm (ROC-AUC, PR-AUC, Spatial F1, đa ngưỡng) cho API."""
    keys = (
        "model_name",
        "target_type",
        "platt_calibration",
        "optimal_threshold",
        "thresholds",
        "spatial_optimal_threshold",
        "spatial_thresholds",
        "val_metrics",
        "test_metrics",
        "val_spatial_metrics",
        "test_spatial_metrics",
        "val_multi_thresholds",
        "test_multi_thresholds",
        "val_spatial_multi_thresholds",
        "test_spatial_multi_thresholds",
        "top_15_features_gain",
    )
    return {k: model_dict[k] for k in keys if k in model_dict}


@router.get(
    "/health",
    response_model=SystemHealthResponse,
    summary="Kiểm tra tình trạng sẵn sàng, dữ liệu và xác thực SHA-256 của mô hình",
)
def get_system_health() -> SystemHealthResponse:
    """Xác nhận mọi artifact bắt buộc đều khớp SHA-256 và dữ liệu đã nạp vào RAM."""
    bundle = get_model_bundle()
    spatial_index = get_grid_spatial_index()
    df = get_base_dataset()

    required_ok = all(rec.verified for rec in bundle.verified_artifacts if rec.required)
    artifacts = [ArtifactStatusSchema(**asdict(rec)) for rec in bundle.verified_artifacts]

    return SystemHealthResponse(
        status="healthy" if required_ok else "degraded",
        model_verified=required_ok,
        target_type=str(bundle.manifest.get("target_type", "single_day")),
        n_cells=len(spatial_index.cells),
        dataset_min_date=df["date"].min().strftime("%Y-%m-%d"),
        dataset_max_date=df["date"].max().strftime("%Y-%m-%d"),
        artifacts=artifacts,
    )


@router.get(
    "/audit",
    response_model=SystemAuditResponse,
    summary="Telemetry kiểm toán mô hình (ROC-AUC, PR-AUC, Spatial F1, ngưỡng vận hành)",
)
def get_system_audit() -> SystemAuditResponse:
    """Đọc số liệu đánh giá Out-of-Time (Test 2025) và audit dữ liệu từ manifest + summary."""
    bundle = get_model_bundle()
    summary = bundle.training_summary
    raw_models = summary.get("models", {})
    telemetry = {name: _extract_model_telemetry(payload) for name, payload in raw_models.items()}

    return SystemAuditResponse(
        target_type=str(bundle.manifest.get("target_type", "single_day")),
        active_model="lgbm",
        manifest_created_at_utc=str(bundle.manifest.get("created_at_utc", "")),
        feature_contract=dict(bundle.manifest.get("feature_contract", {})),
        platt_calibration={"a": bundle.platt_a, "b": bundle.platt_b},
        thresholds=bundle.thresholds,
        spatial_thresholds=bundle.spatial_thresholds,
        data_audit=dict(summary.get("data_audit", {})),
        models_telemetry=telemetry,
    )

