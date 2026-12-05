"""services/api/schemas/forecast.py
----------------------------------
Lược đồ dữ liệu Pydantic v2 cho toàn bộ API dự báo cháy rừng Multi-Modal B2B.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


RiskTier = Literal["LOW", "WATCH", "HIGH", "CRITICAL"]
CommercialAlertLevel = Literal["NORMAL", "WATCH", "WARNING", "CRITICAL"]
QualityStatus = Literal["OK", "DEGRADED", "LIVE_METEO"]


class DataQualitySchema(BaseModel):
    """Báo cáo minh bạch tình trạng thiếu hụt vệ tinh và đặc trưng đầu vào."""

    status: QualityStatus
    issue_date: str
    expected_cells: int
    present_cells: int
    degraded_cell_ids: List[str]
    missing_feature_counts: Dict[str, int]
    missing_satellite_obs_days_14d: int
    reasons: List[str]


class ModalityBreakdownSchema(BaseModel):
    """Điểm số thành phần hoặc mức đóng góp của từng mô hình AI."""

    weather_risk: float
    thermal_anom: float
    forest_mask: float
    smoke_det: float


class GridForecastItemSchema(BaseModel):
    """Dự báo chi tiết cho một ô lưới 0.25°."""

    grid_id: str
    lat_center: float
    lon_center: float
    province: str
    region: str
    forest_ratio: float
    probability: float
    raw_probability: float
    risk_tier: RiskTier
    risk_label_vi: str
    neighbor_max_prob: float
    in_spatial_buffer_30km: bool
    spatial_veto_passed: bool = True
    data_quality: QualityStatus
    modality_scores: Optional[ModalityBreakdownSchema] = None
    modality_attribution: Optional[ModalityBreakdownSchema] = None
    active_fire_prob: float = 0.0
    forecast_risk_24h: float = 0.0
    forecast_risk_48h: float = 0.0
    forecast_risk_72h: float = 0.0
    smoke_visual_prob: float = 0.0
    smoke_sensor_prob: float = 0.0
    alert_level: CommercialAlertLevel = "NORMAL"
    trigger_reasons: str = "CLEAR_LOW_RISK"
    forest_fuel_fraction: float = 0.0
    industrial_heat_penalty: float = 0.0
    rank_daily: int = 0
    rh_min: Optional[float] = None
    ffmc: Optional[float] = None
    fwi: Optional[float] = None
    dmc: Optional[float] = None
    dc: Optional[float] = None
    vpd_mean: Optional[float] = None
    rain_mm: Optional[float] = None
    rain_3d: Optional[float] = None
    consecutive_dry_days: Optional[float] = None
    t2m_max: Optional[float] = None
    wind_kmh: Optional[float] = None
    fire_prev_30d: Optional[float] = None
    days_since_fire: Optional[float] = None


class ForecastSummarySchema(BaseModel):
    """Thống kê tổng hợp toàn quốc tại ngày phát bản tin."""

    total_cells: int
    tier_counts: Dict[str, int]
    alert_counts: Dict[str, int] = Field(default_factory=dict)
    spatial_buffer_cells: int
    max_probability: float
    mean_probability: float
    thresholds_used: Dict[str, float]


class DailyForecastResponse(BaseModel):
    """Phản hồi API `GET /api/v1/forecast/daily`."""

    issue_date: str
    target_date: str
    model_version: str
    data_quality: DataQualitySchema
    summary: ForecastSummarySchema
    top_hotspots: List[GridForecastItemSchema]
    cells: List[GridForecastItemSchema]


class WeatherHistoryPoint(BaseModel):
    """Một điểm trong chuỗi thời tiết - lịch sử cháy 14 ngày của ô lưới."""

    date: str
    rh_min: Optional[float] = None
    ffmc: Optional[float] = None
    vpd_mean: Optional[float] = None
    rain_3d: Optional[float] = None
    t2m_max_7d: Optional[float] = None
    dswrf: Optional[float] = None
    tcdc_mean: Optional[float] = None
    fire_prev_30d: Optional[float] = None
    days_since_fire: Optional[float] = None


class RiskDriverSchema(BaseModel):
    """Một yếu tố giải thích XAI (TreeSHAP) đóng góp vào xác suất cháy."""

    feature: str
    label_vi: str
    raw_value: Optional[float] = None
    shap_contribution: float
    direction: Literal["Tăng nguy cơ", "Giảm nguy cơ"]
    explanation_vi: str


class NeighborCellRiskSchema(BaseModel):
    """Thông tin rủi ro tóm tắt của ô tiếp giáp trong bán kính ~30km."""

    grid_id: str
    province: str
    probability: float
    risk_tier: RiskTier


class CellDetailResponse(BaseModel):
    """Phản hồi API `GET /api/v1/forecast/cell/{grid_id}`."""

    issue_date: str
    target_date: str
    cell: GridForecastItemSchema
    weather_history_14d: List[WeatherHistoryPoint]
    xai_top_drivers: List[RiskDriverSchema]
    base_log_odds: float
    predicted_log_odds: float
    neighbors_30km: List[NeighborCellRiskSchema]
    data_quality: DataQualitySchema


class AssetIntersectRequest(BaseModel):
    """Yêu cầu giao cắt tài sản lâm nghiệp hoặc hành lang lưới điện GeoJSON."""

    geojson: Dict[str, Any] = Field(..., description="Đối tượng GeoJSON FeatureCollection, Feature hoặc Geometry.")
    date: Optional[str] = Field(None, description="Ngày phát bản tin YYYY-MM-DD (mặc định ngày mới nhất).")
    asset_name: Optional[str] = Field("Tài sản khách hàng", description="Tên lô rừng hoặc tuyến dây.")
    live: bool = Field(False, description="Bật chế độ dự báo thời gian thực ngày mai qua Open-Meteo.")


class AssetIntersectResponse(BaseModel):
    """Phản hồi API `POST /api/v1/assets/intersect`."""

    asset_name: str
    issue_date: str
    target_date: str
    highest_risk_tier: RiskTier
    max_core_probability: float
    max_buffer_probability: float
    alert_triggered: bool
    core_cell_count: int
    buffer_30km_cell_count: int
    data_quality: DataQualitySchema
    core_cells: List[GridForecastItemSchema]
    buffer_30km_cells: List[GridForecastItemSchema]


class ArtifactStatusSchema(BaseModel):
    """Trạng thái xác thực SHA-256 cho một artifact mô hình."""

    path: str
    kind: str
    required: bool
    verified: bool
    size_bytes: int
    sha256: str


class SystemHealthResponse(BaseModel):
    """Phản hồi API `GET /api/v1/system/health`."""

    status: Literal["healthy", "degraded"]
    model_verified: bool
    model_version: str
    smoke_model_enabled: bool
    n_cells: int
    dataset_min_date: str
    dataset_max_date: str
    thresholds: Dict[str, float]
    operational_modes: Dict[str, Dict[str, Any]]
    artifacts: List[ArtifactStatusSchema]


class SystemAuditResponse(BaseModel):
    """Phản hồi API `GET /api/v1/system/audit`."""

    model_version: str
    smoke_model_enabled: bool
    thresholds: Dict[str, float]
    operational_modes: Dict[str, Dict[str, Any]]
    models_telemetry: Dict[str, Any]
    evaluation_report: Dict[str, Any]
