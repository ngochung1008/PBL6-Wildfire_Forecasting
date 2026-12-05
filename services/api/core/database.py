"""services/api/core/database.py
-----------------------------
Quản lý SQLAlchemy Engine, SessionLocal, khởi tạo schema và seed Demo Tenant B2B.
Tự động hỗ trợ PostgreSQL+PostGIS (production) và SQLite (local/testing fallback).
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from services.api.core.config import get_api_settings
from services.api.models.db_models import Base, MonitoredAsset, Organization, User

_ENGINE = None
_SESSION_FACTORY = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        settings = get_api_settings()
        url = settings.database_url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        if url.startswith("sqlite:///"):
            from pathlib import Path

            db_path = Path(url.replace("sqlite:///", "", 1))
            db_path.parent.mkdir(parents=True, exist_ok=True)
        _ENGINE = create_engine(url, connect_args=connect_args, future=True)
    return _ENGINE


def get_session_factory():
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        _SESSION_FACTORY = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False, expire_on_commit=False)
    return _SESSION_FACTORY


def reset_engine_for_tests(database_url: str | None = None) -> None:
    """Cho phép test suite chuyển sang DB cô lập (ví dụ SQLite riêng)."""
    global _ENGINE, _SESSION_FACTORY
    if _ENGINE is not None:
        _ENGINE.dispose()
    _ENGINE = None
    _SESSION_FACTORY = None
    if database_url is not None:
        get_api_settings().database_url = database_url


def get_db() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _hash_password_simple(raw: str) -> str:
    import bcrypt

    return bcrypt.hashpw(raw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def init_db(seed_demo: bool = True) -> None:
    """Tạo bảng (PostGIS hoặc SQLite fallback) và seed dữ liệu Demo Tenant nếu trống."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)

    if not seed_demo:
        return

    with session_scope() as db:
        existing_org = db.scalar(select(Organization).where(Organization.slug == "demo-forestry"))
        if existing_org is not None:
            return

        demo_org = Organization(
            name="Chi cục Kiểm lâm Tây Nguyên (Demo B2B)",
            slug="demo-forestry",
            plan_tier="enterprise",
        )
        db.add(demo_org)
        db.flush()

        demo_api_key = "ps_live_demo_vietnam_wildfire_2026"
        demo_user = User(
            org_id=demo_org.id,
            email="demo@pyrosentinel.vn",
            full_name="Cán bộ Trực ban Kiểm lâm",
            password_hash=_hash_password_simple("PyroSentinel@2026"),
            role="org_admin",
            api_key_hash=hashlib.sha256(demo_api_key.encode("utf-8")).hexdigest(),
            api_key_prefix=demo_api_key[:12],
            is_active=True,
        )
        db.add(demo_user)

        demo_poly = {
            "type": "Polygon",
            "coordinates": [[[107.72, 12.88], [108.32, 12.88], [108.32, 13.42], [107.72, 13.42], [107.72, 12.88]]],
        }
        demo_asset = MonitoredAsset(
            org_id=demo_org.id,
            name="Khu bảo tồn Chư Mom Ray - Đắk Lắk (Demo)",
            asset_type="forest",
            geom="MULTIPOLYGON(((107.72 12.88, 108.32 12.88, 108.32 13.42, 107.72 13.42, 107.72 12.88)))",
            geojson_raw=json.dumps(demo_poly),
            area_ha=390000.0,
            province="Đắk Lắk",
            ecoregion="tay_nguyen",
            alert_threshold=0.21,
            alert_channels_json=json.dumps({"telegram_chat_id": "", "webhook_url": "", "email": "demo@pyrosentinel.vn"}),
            is_active=True,
        )
        db.add(demo_asset)
