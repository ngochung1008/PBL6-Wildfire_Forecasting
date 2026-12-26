"""services/api/models/db_models.py
---------------------------------
SQLAlchemy + GeoAlchemy2 ORM Models cho nền tảng SaaS B2B cảnh báo cháy rừng.
Hỗ trợ tự động PostGIS `Geometry(..., srid=4326)` trên PostgreSQL và fallback Text (WKT)
khi chạy cục bộ/test bằng SQLite.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base ORM class cho toàn bộ bảng dữ liệu SaaS."""


class SpatialGeometry(TypeDecorator):
    """Kiểu hình học tương thích kép: PostGIS Geometry (PostgreSQL) và WKT Text (SQLite)."""

    impl = Text
    cache_ok = True

    def __init__(self, geometry_type: str = "GEOMETRY", srid: int = 4326) -> None:
        super().__init__()
        self.geometry_type = geometry_type
        self.srid = srid

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            try:
                from geoalchemy2 import Geometry

                return dialect.type_descriptor(Geometry(self.geometry_type, srid=self.srid))
            except ImportError:
                pass
        return dialect.type_descriptor(Text())


class Organization(Base):
    __tablename__ = "organizations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    slug: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    plan_tier: Mapped[str] = mapped_column(String(40), default="enterprise", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    users: Mapped[list["User"]] = relationship(back_populates="organization", cascade="all, delete-orphan")
    assets: Mapped[list["MonitoredAsset"]] = relationship(back_populates="organization", cascade="all, delete-orphan")


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    username: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    email: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True, index=True)
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="user", nullable=False)  # admin | user
    token_version: Mapped[int] = mapped_column(Integer, default=0, nullable=False)  # tăng lên thì mọi phiên cũ hết hiệu lực
    api_key_hash: Mapped[Optional[str]] = mapped_column(String(128), unique=True, nullable=True, index=True)
    api_key_prefix: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    organization: Mapped["Organization"] = relationship(back_populates="users")
    bookmarks: Mapped[list["Bookmark"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Bookmark(Base):
    """Điểm quan tâm của một tài khoản."""

    __tablename__ = "bookmarks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(80), nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    province: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    note: Mapped[str] = mapped_column(String(500), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)

    user: Mapped["User"] = relationship(back_populates="bookmarks")


class AppSetting(Base):
    """Cài đặt đổi được lúc đang chạy (cổng Kiểm định, bật/tắt Điểm quan tâm) và vết của mật khẩu Admin đã áp từ biến môi trường."""

    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(255), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)


class MonitoredAsset(Base):
    __tablename__ = "monitored_assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    asset_type: Mapped[str] = mapped_column(String(40), default="forest", nullable=False)
    geom: Mapped[str] = mapped_column(SpatialGeometry("MULTIPOLYGON", srid=4326), nullable=False)
    geojson_raw: Mapped[str] = mapped_column(Text, nullable=False)
    area_ha: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    province: Mapped[str] = mapped_column(String(120), default="Việt Nam", nullable=False)
    ecoregion: Mapped[str] = mapped_column(String(80), default="other", nullable=False)
    alert_threshold: Mapped[float] = mapped_column(Float, default=0.21, nullable=False)
    alert_channels_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)

    organization: Mapped["Organization"] = relationship(back_populates="assets")
    alert_logs: Mapped[list["AlertLog"]] = relationship(back_populates="asset", cascade="all, delete-orphan")


class FireHotspotRealtime(Base):
    __tablename__ = "fire_hotspots_realtime"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False, index=True)  # HIMAWARI9_IR | VIIRS_SNPP | VIIRS_NOAA20
    slot_utc: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    geom: Mapped[str] = mapped_column(SpatialGeometry("POINT", srid=4326), nullable=False)
    grid_id: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    brightness_k: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    frp_mw: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    confidence: Mapped[str] = mapped_column(String(32), default="nominal", nullable=False)
    persistence_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    is_industrial_noise: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    noise_source_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    status: Mapped[str] = mapped_column(String(40), default="single_frame", nullable=False)  # verified_multi_frame | single_frame | filtered_noise
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class AlertLog(Base):
    __tablename__ = "alert_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    org_id: Mapped[int] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False, index=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("monitored_assets.id", ondelete="CASCADE"), nullable=False, index=True)
    hotspot_id: Mapped[Optional[int]] = mapped_column(ForeignKey("fire_hotspots_realtime.id", ondelete="SET NULL"), nullable=True)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)  # WATCH | HIGH | CRITICAL
    channel: Mapped[str] = mapped_column(String(30), nullable=False)  # telegram | webhook | email
    recipient: Mapped[str] = mapped_column(String(255), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="sent", nullable=False)  # sent | failed | cooldown_skipped | acknowledged
    acknowledged_by: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    acknowledged_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True)

    asset: Mapped["MonitoredAsset"] = relationship(back_populates="alert_logs")
