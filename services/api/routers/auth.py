"""Đăng ký, đăng nhập, đăng xuất và thông tin phiên. Web giữ phiên bằng cookie HttpOnly; API key/Bearer dành cho máy gọi máy."""

from __future__ import annotations

import re
import secrets
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from services.api.core.config import origin_allowed
from services.api.core.database import get_db, write_session
from services.api.core.security import (
    CLIENT_HEADER,
    LOGIN_FAILS,
    REGISTRATIONS,
    admin_gate,
    clear_session_cookie,
    client_ip,
    generate_api_key,
    get_current_user,
    get_optional_user,
    hash_password,
    issue_token,
    set_session_cookie,
    verify_password,
)
from services.api.models.db_models import Organization, User
from services.api.schemas.saas import (
    ApiKeyResponse,
    AuthConfigResponse,
    AuthTokenResponse,
    LoginRequest,
    MeResponse,
    OrganizationSchema,
    RegisterRequest,
    SessionResponse,
    UserSchema,
)

router = APIRouter(prefix="/api/v1/auth", tags=["Tài khoản"])

MAX_USERS = 500
# Băm giả để tên đăng nhập không tồn tại cũng tốn thời gian như tồn tại (không lộ tên nào có thật).
_DUMMY_HASH = hash_password(secrets.token_hex(16))


def _to_user_schema(user: User) -> UserSchema:
    return UserSchema(id=user.id, org_id=user.org_id, username=user.username, email=user.email, full_name=user.full_name,
                      role=user.role, api_key_prefix=user.api_key_prefix, is_active=user.is_active)  # type: ignore[arg-type]


def _to_org_schema(org: Organization) -> OrganizationSchema:
    return OrganizationSchema(id=org.id, name=org.name, slug=org.slug, plan_tier=org.plan_tier)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80] or "org"


def _reject_foreign_origin(request: Request) -> None:
    """Đăng nhập/đăng ký chưa có phiên để kiểm CSRF: nếu trình duyệt gửi Origin thì phải là origin được phép."""
    origin = request.headers.get("origin")
    if origin and not origin_allowed(origin):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Yêu cầu bị từ chối vì không đến từ trang VNFire.")


def _session_response(request: Request, response: Response, user: User, org: Organization) -> AuthTokenResponse:
    token = issue_token(user)
    set_session_cookie(response, token)
    from_web = request.headers.get(CLIENT_HEADER, "").lower() == "web"
    return AuthTokenResponse(access_token=None if from_web else token, user=_to_user_schema(user), organization=_to_org_schema(org))


@router.get("/config", response_model=AuthConfigResponse, summary="Trạng thái cổng Admin và đăng ký (công khai)")
def auth_config() -> AuthConfigResponse:
    return AuthConfigResponse(admin_gate=admin_gate(), registration_enabled=True)  # type: ignore[arg-type]


@router.get("/session", response_model=SessionResponse, summary="Phiên hiện tại; khách thì user = null (luôn trả 200)")
def session_info(user: Optional[User] = Depends(get_optional_user)) -> SessionResponse:
    return SessionResponse(admin_gate=admin_gate(), registration_enabled=True, user=_to_user_schema(user) if user else None)  # type: ignore[arg-type]


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED, summary="Đăng ký tài khoản thường")
def register(payload: RegisterRequest, request: Request, response: Response) -> AuthTokenResponse:
    _reject_foreign_origin(request)
    ip = client_ip(request)
    REGISTRATIONS.check(ip)
    REGISTRATIONS.hit(ip)
    pw_hash = hash_password(payload.password)  # băm trước khi giữ khoá ghi
    with write_session() as db:
        if (db.scalar(select(func.count(User.id))) or 0) >= MAX_USERS:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Hệ thống đã đủ số tài khoản, tạm ngừng nhận đăng ký.")
        if db.scalar(select(User.id).where(User.username == payload.username)) is not None:
            raise HTTPException(status.HTTP_409_CONFLICT, "Tên đăng nhập này đã có người dùng.")
        if payload.email and db.scalar(select(User.id).where(User.email == payload.email)) is not None:
            raise HTTPException(status.HTTP_409_CONFLICT, "Email đã được đăng ký.")
        base = slug = _slugify(payload.org_slug or payload.org_name or str(payload.username))
        i = 1
        while db.scalar(select(Organization.id).where(Organization.slug == slug)) is not None:
            i += 1
            slug = f"{base}-{i}"
        org = Organization(name=(payload.org_name or str(payload.username)).strip(), slug=slug, plan_tier="free")
        user = User(organization=org, username=payload.username, email=payload.email, full_name=payload.full_name or str(payload.username),
                    password_hash=pw_hash, role="user", is_active=True, token_version=0)
        db.add(user)
        db.flush()
    return _session_response(request, response, user, org)


@router.post("/login", response_model=AuthTokenResponse, summary="Đăng nhập bằng tên đăng nhập hoặc email")
def login(payload: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)) -> AuthTokenResponse:
    _reject_foreign_origin(request)
    ip = client_ip(request)
    LOGIN_FAILS.check(ip)
    ident = payload.identifier
    user = db.scalar(select(User).where(or_(User.username == ident, User.email == ident))) if ident else None
    ok = verify_password(payload.password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not ok:
        LOGIN_FAILS.hit(ip)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sai tên đăng nhập hoặc mật khẩu.")
    if not user.is_active:  # chỉ báo khi đã đúng mật khẩu
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Tài khoản đang bị khoá. Hãy liên hệ quản trị viên.")
    LOGIN_FAILS.clear(ip)
    return _session_response(request, response, user, user.organization)


@router.post("/logout", summary="Đăng xuất (xoá cookie phiên)")
def logout(response: Response, _: Optional[User] = Depends(get_optional_user)) -> dict[str, bool]:
    clear_session_cookie(response)
    return {"ok": True}


@router.get("/me", response_model=MeResponse, summary="Tài khoản đang đăng nhập; khách nhận 401")
def get_me(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> MeResponse:
    org = db.get(Organization, user.org_id)
    assert org is not None
    return MeResponse(user=_to_user_schema(user), organization=_to_org_schema(org))


@router.post("/api-keys", response_model=ApiKeyResponse, summary="Cấp lại X-API-Key cho máy gọi API")
def rotate_api_key(user: User = Depends(get_current_user)) -> ApiKeyResponse:
    raw_key, prefix, key_hash = generate_api_key()
    with write_session() as db:
        row = db.get(User, user.id)
        assert row is not None
        row.api_key_hash, row.api_key_prefix = key_hash, prefix
    return ApiKeyResponse(api_key=raw_key, api_key_prefix=prefix)
