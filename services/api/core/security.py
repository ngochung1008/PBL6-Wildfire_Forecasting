"""services/api/core/security.py
-----------------------------
Xác thực & Phân quyền RBAC cho nền tảng SaaS B2B:
- Password hashing bằng `bcrypt`.
- JWT HS256 chuẩn RFC 7519 (không phụ thuộc ngoài dễ gãy) + `X-API-Key` header.
- Hỗ trợ Demo Tenant mode khi chưa đăng nhập cho UI công khai, và RBAC chặt chẽ cho CRUD/Admin.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Callable, Dict, Optional

import bcrypt
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.api.core.config import get_api_settings
from services.api.core.database import get_db
from services.api.models.db_models import Organization, User

_BEARER_SCHEME = HTTPBearer(auto_error=False)


def hash_password(raw_password: str) -> str:
    return bcrypt.hashpw(raw_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(raw_password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(raw_password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    raw_key = f"ps_live_{secrets.token_urlsafe(24)}"
    return raw_key, raw_key[:12], hash_api_key(raw_key)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def create_access_token(payload: Dict[str, Any], expires_minutes: Optional[int] = None) -> str:
    settings = get_api_settings()
    ttl = int(expires_minutes or settings.jwt_expire_minutes) * 60
    now = int(time.time())
    claims = {**payload, "iat": now, "exp": now + ttl}
    header_b64 = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    claims_b64 = _b64url_encode(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{claims_b64}".encode("ascii")
    sig = hmac.new(settings.jwt_secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{claims_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> Dict[str, Any]:
    settings = get_api_settings()
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Token không đúng định dạng JWT.")
    header_b64, claims_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{claims_b64}".encode("ascii")
    expected_sig = hmac.new(settings.jwt_secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(_b64url_decode(sig_b64), expected_sig):
        raise ValueError("Chữ ký JWT không hợp lệ.")
    claims = json.loads(_b64url_decode(claims_b64).decode("utf-8"))
    if int(claims.get("exp", 0)) < int(time.time()):
        raise ValueError("Phiên đăng nhập JWT đã hết hạn.")
    return claims


def _resolve_user_from_headers(
    db: Session,
    credentials: Optional[HTTPAuthorizationCredentials],
    x_api_key: Optional[str],
) -> Optional[User]:
    if x_api_key:
        key_hash = hash_api_key(x_api_key.strip())
        user = db.scalar(select(User).where(User.api_key_hash == key_hash, User.is_active.is_(True)))
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="X-API-Key không hợp lệ.")
        return user

    if credentials and credentials.scheme.lower() == "bearer":
        try:
            claims = decode_access_token(credentials.credentials)
            user_id = int(claims["sub"])
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"JWT không hợp lệ: {exc}") from exc
        user = db.scalar(select(User).where(User.id == user_id, User.is_active.is_(True)))
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Tài khoản không tồn tại hoặc đã bị khóa.")
        return user

    return None


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> User:
    user = _resolve_user_from_headers(db, credentials, x_api_key)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Yêu cầu xác thực Bearer JWT hoặc X-API-Key.",
        )
    return user


def get_demo_or_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> User:
    """Dùng cho các màn hình dashboard có hỗ trợ Demo Tenant khi người dùng chưa đăng nhập."""
    user = _resolve_user_from_headers(db, credentials, x_api_key)
    if user is not None:
        return user
    demo_org = db.scalar(select(Organization).where(Organization.slug == "demo-forestry"))
    if demo_org is not None:
        demo_user = db.scalar(select(User).where(User.org_id == demo_org.id, User.is_active.is_(True)))
        if demo_user is not None:
            return demo_user
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Chưa đăng nhập và không có Demo Tenant.")


def require_roles(*allowed_roles: str) -> Callable[[User], User]:
    def _checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed_roles and user.role != "super_admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Vai trò '{user.role}' không có quyền thực hiện thao tác này.",
            )
        return user

    return _checker


def v4_auth_required() -> bool:
    """``VNFIRE_API_AUTH=required`` (production): every /api/v4 call needs Bearer JWT or X-API-Key."""
    import os

    return os.environ.get("VNFIRE_API_AUTH", "open").strip().lower() == "required"


def v4_access(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """Router-level guard of the v4 API: open in demo mode, authenticated when ``VNFIRE_API_AUTH=required``."""
    if not v4_auth_required():
        return None
    user = _resolve_user_from_headers(db, credentials, x_api_key)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Yêu cầu xác thực Bearer JWT hoặc X-API-Key.")
    return user
