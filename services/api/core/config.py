"""services/api/core/config.py
---------------------------
Cấu hình Backend API đọc từ biến môi trường / `.env` qua `pydantic-settings`.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml_pipeline.core.config.settings import PROJECT_ROOT


class APISettings(BaseSettings):
    """Cấu hình vận hành chuẩn Production cho FastAPI Backend & SaaS Workers."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    # Origin được phép gọi kèm cookie, cách nhau dấu phẩy, THÊM vào danh sách mặc định bên dưới. "*" luôn bị bỏ qua.
    cors_origins: str = ""

    enable_smoke_model: bool = False
    model_registry_path: Path = PROJECT_ROOT / "configs" / "model_registry.yaml"
    regions_config_path: Path = PROJECT_ROOT / "configs" / "regions_vn.yaml"

    # SaaS Storage & Cache
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'storage' / 'wildfire_saas.db').as_posix()}"
    redis_url: str = "redis://localhost:6379/0"

    # Auth & Security
    # Không có giá trị mặc định: production thiếu khoá thì không khởi động, máy dev thì sinh khoá tạm (xem jwt_secret()).
    jwt_secret_key: str = ""
    jwt_expire_minutes: int = 720

    # Alerting & Near Real-Time
    alert_cooldown_minutes: int = 60
    telegram_bot_token: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = "alerts@pyrosentinel.vn"

    def resolve_path(self, p: str | Path) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@lru_cache(maxsize=1)
def get_api_settings() -> APISettings:
    return APISettings()


LIVE_ORIGIN = "https://phamngochung02122005--vnfire.us-east.modal.run"
LOCAL_ORIGINS = tuple(f"http://{h}:{p}" for h in ("localhost", "127.0.0.1") for p in (5173, 4173, 8000, 8001))
_LOCAL_ANY_PORT = re.compile(r"^http://(localhost|127\.0\.0\.1)(:\d{1,5})?$")


def is_production() -> bool:
    """Đang chạy trên Modal, hoặc APP_ENV=production. Production bật cookie Secure, bắt buộc khoá JWT và cổng Admin."""
    return bool(os.environ.get("MODAL_TASK_ID")) or get_api_settings().app_env.strip().lower() in ("production", "prod")


def allowed_origins() -> list[str]:
    extra = [o.strip().rstrip("/") for o in get_api_settings().cors_origins.split(",")]
    return list(dict.fromkeys([LIVE_ORIGIN, *LOCAL_ORIGINS, *(o for o in extra if o and "*" not in o)]))


def origin_allowed(origin: str | None) -> bool:
    if not origin:
        return False
    return origin in allowed_origins() or (not is_production() and bool(_LOCAL_ANY_PORT.match(origin)))


_WEAK_SECRET = re.compile(r"change[-_ ]?(me|in)", re.IGNORECASE)
_DEV_SECRET = secrets.token_hex(32)  # chỉ sống trong tiến trình này: khởi động lại thì phiên đăng nhập cũ hết hiệu lực


def jwt_secret() -> str:
    """Khoá ký phiên. Production không bao giờ dùng khoá mặc định, khoá mẫu hay khoá ngắn."""
    key = get_api_settings().jwt_secret_key.strip()
    if len(key) >= 32 and not _WEAK_SECRET.search(key):
        return key
    if is_production() or os.environ.get("VNFIRE_API_AUTH", "open").strip().lower() == "required":
        raise RuntimeError("Thiếu JWT_SECRET_KEY đủ mạnh (chuỗi ngẫu nhiên từ 32 ký tự): máy chủ từ chối khởi động.")
    logging.getLogger(__name__).debug("JWT_SECRET_KEY chưa đặt: dùng khoá tạm của tiến trình.")
    return _DEV_SECRET


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình YAML: {path}")
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
