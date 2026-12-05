"""services/api/schemas/saas.py
------------------------------
Pydantic schemas cho Auth (JWT/API Key), Organizations, Monitored Assets,
Realtime Hotspots (10m) và Alert Logs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


UserRole = Literal["super_admin", "org_admin", "operator"]


class OrganizationSchema(BaseModel):
    id: int
    name: str
    slug: str
    plan_tier: str


class UserSchema(BaseModel):
    id: int
    org_id: int
    email: str
    full_name: str
    role: UserRole
    api_key_prefix: Optional[str] = None
    is_active: bool


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=160)
    org_name: str = Field(..., min_length=2, max_length=200)
    org_slug: Optional[str] = None


class LoginRequest(BaseModel):
    email: str
    password: str


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserSchema
    organization: OrganizationSchema


class MeResponse(BaseModel):
    user: UserSchema
    organization: OrganizationSchema
    demo_mode: bool = False


class ApiKeyResponse(BaseModel):
    api_key: str
    api_key_prefix: str
    note: str = "Lưu lại API Key ngay, hệ thống chỉ hiển thị một lần."


class AlertChannelsSchema(BaseModel):
    telegram_chat_id: Optional[str] = ""
    webhook_url: Optional[str] = ""
    email: Optional[str] = ""


class AssetCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=200)
    asset_type: Literal["forest", "powerline", "protected_zone"] = "forest"
    geojson: Dict[str, Any]
    province: str = "Việt Nam"
    ecoregion: str = "other"
    alert_threshold: float = Field(0.21, ge=0.01, le=0.99)
    alert_channels: AlertChannelsSchema = Field(default_factory=AlertChannelsSchema)


class AssetChannelsUpdateRequest(BaseModel):
    alert_threshold: Optional[float] = Field(None, ge=0.01, le=0.99)
    alert_channels: Optional[AlertChannelsSchema] = None


class MonitoredAssetSchema(BaseModel):
    id: int
    org_id: int
    name: str
    asset_type: str
    geojson: Dict[str, Any]
    area_ha: float
    province: str
    ecoregion: str
    alert_threshold: float
    alert_channels: Dict[str, Any]
    created_at: str


class RealtimeHotspotSchema(BaseModel):
    id: int
    source: str
    slot_utc: str
    lat: float
    lon: float
    grid_id: str
    brightness_k: float
    frp_mw: float
    confidence: str
    persistence_count: int
    is_industrial_noise: bool
    noise_source_id: Optional[str] = None
    status: Literal["verified_multi_frame", "single_frame", "filtered_noise"]
    created_at: str


class RealtimeHotspotsResponse(BaseModel):
    total: int
    verified_count: int
    filtered_noise_count: int
    items: List[RealtimeHotspotSchema]


class AlertLogSchema(BaseModel):
    id: int
    org_id: int
    asset_id: int
    hotspot_id: Optional[int] = None
    severity: str
    channel: str
    recipient: str
    payload: Dict[str, Any]
    status: str
    created_at: str
