"""services/api/core/security.py
-----------------------------
Xác thực và phân quyền:
- Mật khẩu băm bằng `bcrypt`; phiên là JWT HS256 nằm trong cookie `HttpOnly` (web) hoặc header Bearer / `X-API-Key` (máy gọi máy).
- Yêu cầu GHI xác thực bằng cookie phải có `Origin` hợp lệ và header `X-VNFire-Client: web` (chặn CSRF).
- Hai vai trò: `user` và `admin`. Cổng `admin_gate` (lưu trong DB, chưa đặt thì theo `VNFIRE_ADMIN_GATE`) khóa khu Kiểm định ở backend.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections import deque
from typing import Any, Dict, Optional

import bcrypt
from fastapi import Depends, Header, HTTPException, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.api.core.config import get_api_settings, is_production, jwt_secret, origin_allowed
from services.api.core.database import get_db, get_setting
from services.api.models.db_models import User

_BEARER_SCHEME = HTTPBearer(auto_error=False)
SESSION_COOKIE = "vnfire_session"
CLIENT_HEADER = "X-VNFire-Client"
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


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
    sig = hmac.new(jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{claims_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> Dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Token không đúng định dạng JWT.")
    header_b64, claims_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{claims_b64}".encode("ascii")
    expected_sig = hmac.new(jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(_b64url_decode(sig_b64), expected_sig):
        raise ValueError("Chữ ký JWT không hợp lệ.")
    claims = json.loads(_b64url_decode(claims_b64).decode("utf-8"))
    if int(claims.get("exp", 0)) < int(time.time()):
        raise ValueError("Phiên đăng nhập JWT đã hết hạn.")
    return claims


def issue_token(user: User) -> str:
    return create_access_token({"sub": str(user.id), "role": user.role, "tv": user.token_version})


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(SESSION_COOKIE, token, max_age=get_api_settings().jwt_expire_minutes * 60, path="/", httponly=True, samesite="lax", secure=is_production())


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax", secure=is_production())


def _user_from_token(db: Session, token: str) -> Optional[User]:
    """Vai trò luôn đọc lại từ DB, không tin vai trò ghi trong token."""
    claims = decode_access_token(token)
    user = db.scalar(select(User).where(User.id == int(claims["sub"]), User.is_active.is_(True)))
    return user if user is not None and int(claims.get("tv", -1)) == user.token_version else None


def check_csrf(request: Request) -> None:
    """Trình duyệt tự gửi cookie kể cả khi trang khác gọi, nên yêu cầu ghi phải chứng minh đến từ chính web VNFire."""
    if request.method in SAFE_METHODS:
        return
    if not origin_allowed(request.headers.get("origin")) or request.headers.get(CLIENT_HEADER, "").lower() != "web":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Yêu cầu bị từ chối vì không đến từ trang VNFire.")


def _resolve_user(db: Session, credentials: Optional[HTTPAuthorizationCredentials], x_api_key: Optional[str],
                  request: Optional[Request] = None) -> Optional[User]:
    if x_api_key:
        user = db.scalar(select(User).where(User.api_key_hash == hash_api_key(x_api_key.strip()), User.is_active.is_(True)))
        if user is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "X-API-Key không hợp lệ.")
        return user

    if credentials and credentials.scheme.lower() == "bearer":
        try:
            user = _user_from_token(db, credentials.credentials)
        except Exception as exc:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Phiên đăng nhập không hợp lệ hoặc đã hết hạn.") from exc
        if user is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Tài khoản không tồn tại, đã bị khóa hoặc phiên đã hết hiệu lực.")
        return user

    token = request.cookies.get(SESSION_COOKIE) if request is not None else None
    if token:
        try:
            user = _user_from_token(db, token)
        except Exception:  # noqa: BLE001 - cookie hỏng hoặc hết hạn: coi như khách
            return None
        if user is not None:
            check_csrf(request)
        return user
    return None


def get_optional_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> Optional[User]:
    return _resolve_user(db, credentials, x_api_key, request)


def get_current_user(user: Optional[User] = Depends(get_optional_user)) -> User:
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bạn cần đăng nhập để dùng chức năng này.")
    return user


# ─────────────────────────── cổng Admin ───────────────────────────
ADMIN_ONLY = "Khu vực Kiểm định & Quản trị yêu cầu tài khoản Admin"


def admin_gate(db: Optional[Session] = None) -> str:
    """`required` hoặc `off`. Công tắc Admin đặt trên web (DB) được ưu tiên, rồi tới `VNFIRE_ADMIN_GATE`;
    chưa đặt gì thì production khóa, máy dev mở. Giá trị lạ luôn hiểu là khóa."""
    v = ((get_setting(db, "admin_gate") if db is not None else None) or os.environ.get("VNFIRE_ADMIN_GATE", "")).strip().lower()
    if not v:
        return "required" if is_production() else "off"
    return "off" if v == "off" else "required"


def bookmarks_enabled(db: Session) -> bool:
    """Công tắc tổng của Điểm quan tâm; mặc định bật. Tắt chỉ chặn ghi, dữ liệu đã lưu vẫn còn nguyên."""
    return get_setting(db, "bookmarks_enabled") != "false"


def require_admin(user: Optional[User] = Depends(get_optional_user)) -> User:
    """Quản trị tài khoản: luôn cần Admin, kể cả khi cổng Kiểm định đang mở."""
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"{ADMIN_ONLY}. Bạn cần đăng nhập.")
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"{ADMIN_ONLY}. Tài khoản đang dùng là tài khoản thường.")
    return user


def admin_area(user: Optional[User] = Depends(get_optional_user), db: Session = Depends(get_db)) -> None:
    """Gắn vào route chỉ dùng ở khu Kiểm định & Quản trị."""
    if admin_gate(db) == "required":
        require_admin(user)


def legacy_saas_area(user: Optional[User] = Depends(get_optional_user), db: Session = Depends(get_db)) -> None:
    """API tài sản/cảnh báo B2B cũ, giao diện không dùng: production luôn cần Admin."""
    if is_production() or admin_gate(db) == "required":
        require_admin(user)


# ─────────────────────────── chặn dò mật khẩu, đăng ký hàng loạt ───────────────────────────
class RateLimiter:
    """Cửa sổ trượt trong bộ nhớ. Web chạy một container nên không cần kho chung."""

    def __init__(self, limit: int, window_s: int) -> None:
        self.limit, self.window_s = limit, window_s
        self._hits: Dict[str, deque] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> deque:
        q = self._hits.get(key, deque())
        while q and now - q[0] > self.window_s:
            q.popleft()
        return q

    def check(self, key: str) -> None:
        """Đã chạm trần thì trả 429 kèm số giây phải chờ."""
        now = time.monotonic()
        with self._lock:
            q = self._recent(key, now)
            if len(q) < self.limit:
                return
            wait = max(1, int(self.window_s - (now - q[0])) + 1)
        text = f"{-(-wait // 60)} phút" if wait >= 60 else f"{wait} giây"
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, f"Bạn thử quá nhiều lần. Vui lòng đợi khoảng {text} rồi thử lại.", headers={"Retry-After": str(wait)})

    def hit(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > 5000:  # dọn khóa cũ để bộ nhớ không phình
                self._hits = {k: q for k, q in self._hits.items() if q and now - q[-1] <= self.window_s}
            q = self._recent(key, now)
            q.append(now)
            self._hits[key] = q

    def clear(self, key: Optional[str] = None) -> None:
        with self._lock:
            self._hits.clear() if key is None else self._hits.pop(key, None)


LOGIN_FAILS = RateLimiter(limit=8, window_s=10 * 60)
REGISTRATIONS = RateLimiter(limit=5, window_s=60 * 60)
PASSWORD_FAILS = RateLimiter(limit=5, window_s=10 * 60)  # nhập sai mật khẩu hiện tại khi tự đổi mật khẩu, tính theo tài khoản


def client_ip(request: Request) -> str:
    """Trên Modal, `request.client.host` là IP thật và header X-Forwarded-For do khách gửi đã bị bỏ (đã kiểm 26/12/2026)."""
    return request.client.host if request.client else "unknown"


# ─────────────────────────── công tắc khóa toàn bộ API v4 (triển khai thương mại) ───────────────────────────
def v4_auth_required() -> bool:
    """``VNFIRE_API_AUTH=required``: mọi lời gọi /api/v4 cần đăng nhập (cookie, Bearer hoặc X-API-Key)."""
    return os.environ.get("VNFIRE_API_AUTH", "open").strip().lower() == "required"


def v4_access(
    request: Request = None,  # type: ignore[assignment]
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> Optional[User]:
    if not v4_auth_required():
        return None
    user = _resolve_user(db, credentials, x_api_key, request)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bạn cần đăng nhập để dùng API này.")
    return user
