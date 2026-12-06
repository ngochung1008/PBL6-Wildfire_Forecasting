"""services/api/schemas/forecast.py
----------------------------------
Lược đồ dữ liệu Pydantic v2 cho toàn bộ API dự báo cháy rừng Multi-Modal B2B
trên hệ quy chiếu chuẩn Quốc gia `0.10°` (2.793 ô đất liền Việt Nam) & lưới con `0.025°` (~2.7 km).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


RiskTier = Literal["LOW", "WATCH", "HIGH", "CRITICAL"]
CommercialAlertLevel = Literal["NORMAL", "WATCH", "WARNING", "CRITICAL"]
ConfidenceLevel = Literal["HIGH", "MEDIUM", "LOW"]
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
    """Dự báo chi tiết cho một ô lưới chuẩn Quốc gia `0.10°` (~11 km × 11 km)."""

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
    dl_temporal_risk: float = 0.0
    dl_temporal_risk_48h: float = 0.0
    dl_temporal_risk_72h: float = 0.0
    uncertainty_score: float = 0.0
    confidence_level: ConfidenceLevel = "HIGH"
    conformal_lower_24h: float = 0.0
    conformal_upper_24h: float = 0.0
    cams_pm25: float = 0.0
    cams_aod: float = 0.0
    cams_co: float = 0.0
    cams_smoke_index: float = 0.0
    forest_edge_road_density: float = 0.0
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
    confidence_counts: Dict[str, int] = Field(default_factory=dict)
    spatial_buffer_cells: int
    max_probability: float
    mean_probability: float
    thresholds_used: Dict[str, float]


class DailyForecastResponse(BaseModel):
    """Phản hồi API `GET /api/v1/forecast/daily`."""

    issue_date: str
    target_date: str
    model_version: str
    resolution_deg: float = 0.10
    is_live: bool = False
    last_updated_utc: Optional[str] = None
    cache_ttl_seconds: Optional[int] = None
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
    pm2_5_mean: Optional[float] = None
    aod_mean: Optional[float] = None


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
    is_live: bool = False
    last_updated_utc: Optional[str] = None
    cell: GridForecastItemSchema
    weather_history_14d: List[WeatherHistoryPoint]
    xai_top_drivers: List[RiskDriverSchema]
    base_log_odds: float
    predicted_log_odds: float
    neighbors_30km: List[NeighborCellRiskSchema]
    data_quality: DataQualitySchema


class SubgridHotspotPointSchema(BaseModel):
    """Tọa độ điểm nóng vệ tinh VIIRS 375m / MODIS thực tế nằm trong ô con `0.025°`."""

    lat: float
    lon: float
    frp_mw: float
    acq_date: str
    sensor: str = "VIIRS_375M"
    confidence: str = "nominal"


class SubgridCellItemSchema(BaseModel):
    """Một ô lưới con `0.025° × 0.025°` (~2.7 km × 2.7 km) trong lưới `4 × 4` của ô `0.10°`."""

    subgrid_id: str
    parent_grid_id: str
    sub_row: int
    sub_col: int
    min_lat: float
    min_lon: float
    max_lat: float
    max_lon: float
    lat_center: float
    lon_center: float
    forest_ratio_10m: float
    surface_fuel_10m: float
    fuel_prob_10m: float
    water_urban_10m: float
    viirs_hotspot_count: int = 0
    frp_max_mw: float = 0.0
    local_active_prob: float = 0.0
    local_forecast_24h: float = 0.0
    local_probability: float = 0.0
    risk_tier: RiskTier = "LOW"
    alert_level: CommercialAlertLevel = "NORMAL"


class CellSubgridResponse(BaseModel):
    """Phản hồi API `GET /api/v1/forecast/cell/{grid_id}/subgrid` (16 ô con `0.025°` ~ 2.7 km)."""

    parent_grid_id: str
    province: str
    region: str
    issue_date: str
    target_date: str
    is_live: bool = False
    last_updated_utc: Optional[str] = None
    parent_resolution_deg: float = 0.10
    subgrid_resolution_deg: float = 0.025
    parent_probability: float
    parent_confidence_level: ConfidenceLevel = "HIGH"
    parent_uncertainty_score: float = 0.0
    total_viirs_hotspots: int = 0
    subcells: List[SubgridCellItemSchema]
    hotspots: List[SubgridHotspotPointSchema] = Field(default_factory=list)


class AssetIntersectRequest(BaseModel):
    """Yêu cầu giao cắt tài sản lâm nghiệp hoặc hành lang lưới điện GeoJSON."""

    geojson: Dict[str, Any] = Field(..., description="Đối tượng GeoJSON FeatureCollection, Feature hoặc Geometry.")
    date: Optional[str] = Field(None, description="Ngày phát bản tin YYYY-MM-DD (mặc định ngày mới nhất).")
    asset_name: Optional[str] = Field("Tài sản khách hàng", description="Tên lô rừng hoặc tuyến dây.")
    live: bool = Field(False, description="Bật chế độ dự báo thời gian thực qua Open-Meteo + CAMS + FIRMS.")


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
