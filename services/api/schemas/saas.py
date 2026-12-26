"""services/api/schemas/saas.py
------------------------------
Pydantic schemas cho Auth (JWT/API Key), Organizations, Monitored Assets,
Realtime Hotspots (10m) và Alert Logs.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator


UserRole = Literal["admin", "user"]

USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,31}$")
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s.]+(\.[^@\s.]+)+$")


class OrganizationSchema(BaseModel):
    id: int
    name: str
    slug: str
    plan_tier: str


class UserSchema(BaseModel):
    id: int
    org_id: int
    username: str
    email: Optional[str] = None
    full_name: str
    role: UserRole
    api_key_prefix: Optional[str] = None
    is_active: bool


def check_new_password(v: str) -> str:
    """Một quy tắc chung cho đăng ký, Admin tạo tài khoản, đặt lại và tự đổi mật khẩu."""
    if len(v) < 8:
        raise ValueError("Mật khẩu cần ít nhất 8 ký tự.")
    if len(v.encode("utf-8")) > 72:
        raise ValueError("Mật khẩu quá dài (tối đa 72 byte).")  # giới hạn của bcrypt
    if len(set(v)) < 4:
        raise ValueError("Mật khẩu quá dễ đoán, hãy dùng nhiều ký tự khác nhau hơn.")
    return v


class RegisterRequest(BaseModel):
    """Không có trường `role`: gửi kèm cũng bị bỏ qua, tài khoản tự đăng ký luôn là `user`."""

    username: Optional[str] = None
    email: Optional[str] = Field(None, max_length=255)
    password: str = Field(..., max_length=200)
    full_name: Optional[str] = Field(None, max_length=160)
    org_name: Optional[str] = Field(None, max_length=200)
    org_slug: Optional[str] = Field(None, max_length=80)

    @field_validator("username", "email", "full_name", mode="after")
    @classmethod
    def _strip(cls, v: Optional[str]) -> Optional[str]:
        return (v.strip() or None) if v else None

    @field_validator("password")
    @classmethod
    def _password(cls, v: str) -> str:
        return check_new_password(v)

    @model_validator(mode="after")
    def _identity(self) -> "RegisterRequest":
        if self.email:
            self.email = self.email.lower()
            if not EMAIL_RE.match(self.email):
                raise ValueError("Email không đúng định dạng.")
        if self.username is None:
            if self.email is None:
                raise ValueError("Cần tên đăng nhập.")
            self.username = re.sub(r"[^a-z0-9._-]", "", self.email.split("@")[0]).lstrip("._-")[:32].ljust(3, "0")
        self.username = self.username.lower()
        if not USERNAME_RE.match(self.username):
            raise ValueError("Tên đăng nhập gồm 3–32 ký tự: chữ không dấu, số, dấu chấm, gạch nối, gạch dưới.")
        return self


class LoginRequest(BaseModel):
    """Đăng nhập bằng tên đăng nhập hoặc email."""

    username: Optional[str] = Field(None, max_length=255)
    email: Optional[str] = Field(None, max_length=255)
    password: str = Field(..., max_length=200)

    @property
    def identifier(self) -> str:
        return (self.username or self.email or "").strip().lower()


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., max_length=200)
    new_password: str = Field(..., max_length=200)

    _new = field_validator("new_password")(check_new_password)


class AuthTokenResponse(BaseModel):
    """Web dùng cookie HttpOnly nên `access_token` để trống; chỉ trả token cho máy gọi API (không có header X-VNFire-Client)."""

    access_token: Optional[str] = None
    token_type: str = "bearer"
    user: UserSchema
    organization: OrganizationSchema


class MeResponse(BaseModel):
    user: UserSchema
    organization: OrganizationSchema


class AuthConfigResponse(BaseModel):
    admin_gate: Literal["required", "off"]
    bookmarks_enabled: bool
    registration_enabled: bool


class SessionResponse(AuthConfigResponse):
    user: Optional[UserSchema] = None


class BookmarkIn(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    # khung bao Việt Nam, gồm cả Hoàng Sa và Trường Sa
    lat: float = Field(..., ge=5, le=24.5, allow_inf_nan=False)
    lon: float = Field(..., ge=101, le=118, allow_inf_nan=False)
    province: Optional[str] = Field(None, max_length=80)
    note: str = Field("", max_length=500)

    @field_validator("label")
    @classmethod
    def _label(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Tên điểm không được để trống.")
        return v.strip()


class BookmarkPatch(BaseModel):
    label: Optional[str] = Field(None, min_length=1, max_length=80)
    note: Optional[str] = Field(None, max_length=500)


class BookmarkSchema(BaseModel):
    id: int
    label: str
    lat: float
    lon: float
    province: Optional[str] = None
    note: str
    created_at: str
    updated_at: str


class BookmarkListResponse(BaseModel):
    items: List[BookmarkSchema]
    limit: int


class BookmarkImportRequest(BaseModel):
    items: List[BookmarkIn] = Field(..., max_length=200)


class BookmarkImportResponse(BookmarkListResponse):
    added: int
    duplicates: int
    over_limit: int


class AdminUserSchema(BaseModel):
    id: int
    username: str
    email: Optional[str] = None
    full_name: str
    role: UserRole
    is_active: bool
    created_at: str
    bookmarks: int


class AdminUsersResponse(BaseModel):
    total: int
    active: int
    locked: int
    admins: int
    capacity: int
    items: List[AdminUserSchema]


class AdminUserCreate(RegisterRequest):
    """Như đăng ký, thêm vai trò. Chỉ Admin gọi được."""

    username: str
    role: UserRole = "user"


class AdminUserPatch(BaseModel):
    is_active: Optional[StrictBool] = None
    role: Optional[UserRole] = None

    @model_validator(mode="after")
    def _some(self) -> "AdminUserPatch":
        if self.is_active is None and self.role is None:
            raise ValueError("Cần ít nhất một thay đổi.")
        return self


class AdminPasswordReset(BaseModel):
    password: str = Field(..., max_length=200)

    _new = field_validator("password")(check_new_password)


class AppSettingsSchema(BaseModel):
    admin_gate: Literal["required", "off"]
    bookmarks_enabled: bool


class AppSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    admin_gate: Optional[Literal["required", "off"]] = None
    bookmarks_enabled: Optional[StrictBool] = None

    @model_validator(mode="after")
    def _some(self) -> "AppSettingsPatch":
        if self.admin_gate is None and self.bookmarks_enabled is None:
            raise ValueError("Cần ít nhất một cài đặt.")
        return self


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
