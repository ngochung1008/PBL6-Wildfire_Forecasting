"""services/api/core/config.py
---------------------------
Cấu hình Backend API đọc từ biến môi trường / `.env` qua `pydantic-settings`.
"""

from __future__ import annotations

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
    cors_origins: str = "*"

    enable_smoke_model: bool = False
    model_registry_path: Path = PROJECT_ROOT / "configs" / "model_registry.yaml"
    regions_config_path: Path = PROJECT_ROOT / "configs" / "regions_vn.yaml"

    # SaaS Storage & Cache
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'storage' / 'wildfire_saas.db').as_posix()}"
    redis_url: str = "redis://localhost:6379/0"

    # Auth & Security
    jwt_secret_key: str = "pbl6-wildfire-dev-secret-change-in-prod-32bytes"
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


def load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình YAML: {path}")
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
