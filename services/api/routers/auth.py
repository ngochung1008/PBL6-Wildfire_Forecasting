"""services/api/routers/auth.py
------------------------------
REST API xác thực JWT Bearer, đăng ký tổ chức, cấp phát `X-API-Key` và xem thông tin phiên.
"""

from __future__ import annotations

import re
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.api.core.database import get_db
from services.api.core.security import (
    create_access_token,
    generate_api_key,
    get_current_user,
    get_demo_or_current_user,
    hash_password,
    verify_password,
)
from services.api.models.db_models import Organization, User
from services.api.schemas.saas import (
    ApiKeyResponse,
    AuthTokenResponse,
    LoginRequest,
    MeResponse,
    OrganizationSchema,
    RegisterRequest,
    UserSchema,
)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication & Tenants"])


def _to_user_schema(user: User) -> UserSchema:
    return UserSchema(
        id=user.id,
        org_id=user.org_id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,  # type: ignore[arg-type]
        api_key_prefix=user.api_key_prefix,
        is_active=user.is_active,
    )


def _to_org_schema(org: Organization) -> OrganizationSchema:
    return OrganizationSchema(id=org.id, name=org.name, slug=org.slug, plan_tier=org.plan_tier)


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "org"


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def register_org_and_user(payload: RegisterRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    existing = db.scalar(select(User).where(User.email == payload.email.strip().lower()))
    if existing is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email đã được đăng ký.")

    base_slug = _slugify(payload.org_slug or payload.org_name)
    slug = base_slug
    idx = 1
    while db.scalar(select(Organization).where(Organization.slug == slug)) is not None:
        idx += 1
        slug = f"{base_slug}-{idx}"

    org = Organization(name=payload.org_name.strip(), slug=slug, plan_tier="enterprise")
    db.add(org)
    db.flush()

    user = User(
        org_id=org.id,
        email=payload.email.strip().lower(),
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role="org_admin",
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(org)
    db.refresh(user)

    token = create_access_token({"sub": str(user.id), "org_id": org.id, "role": user.role})
    return AuthTokenResponse(
        access_token=token,
        user=_to_user_schema(user),
        organization=_to_org_schema(org),
    )


@router.post("/login", response_model=AuthTokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    user = db.scalar(select(User).where(User.email == payload.email.strip().lower(), User.is_active.is_(True)))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sai email hoặc mật khẩu.")
    org = db.scalar(select(Organization).where(Organization.id == user.org_id))
    if org is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy tổ chức.")

    token = create_access_token({"sub": str(user.id), "org_id": org.id, "role": user.role})
    return AuthTokenResponse(
        access_token=token,
        user=_to_user_schema(user),
        organization=_to_org_schema(org),
    )


@router.get("/me", response_model=MeResponse)
def get_me(user: User = Depends(get_demo_or_current_user), db: Session = Depends(get_db)) -> MeResponse:
    org = db.scalar(select(Organization).where(Organization.id == user.org_id))
    assert org is not None
    return MeResponse(
        user=_to_user_schema(user),
        organization=_to_org_schema(org),
        demo_mode=(org.slug == "demo-forestry"),
    )


@router.post("/api-keys", response_model=ApiKeyResponse)
def rotate_api_key(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> ApiKeyResponse:
    raw_key, prefix, key_hash = generate_api_key()
    user.api_key_hash = key_hash
    user.api_key_prefix = prefix
    db.add(user)
    db.commit()
    return ApiKeyResponse(api_key=raw_key, api_key_prefix=prefix)
