"""Điểm quan tâm theo tài khoản (/api/v1/bookmarks) và quản trị tài khoản (/api/v1/admin/users)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from services.api.core.database import get_db, write_session
from services.api.core.security import get_current_user, require_admin
from services.api.models.db_models import Bookmark, User
from services.api.routers.auth import MAX_USERS
from services.api.schemas.saas import (
    AdminUserPatch,
    AdminUserSchema,
    AdminUsersResponse,
    BookmarkImportRequest,
    BookmarkImportResponse,
    BookmarkIn,
    BookmarkListResponse,
    BookmarkPatch,
    BookmarkSchema,
)

bookmarks_router = APIRouter(prefix="/api/v1/bookmarks", tags=["Điểm quan tâm"])
admin_router = APIRouter(prefix="/api/v1/admin", tags=["Quản trị tài khoản"], dependencies=[Depends(require_admin)])

MAX_BOOKMARKS = 100


def _iso(d: datetime) -> str:
    """SQLite trả giờ không kèm múi giờ; mọi mốc giờ trong DB là UTC."""
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).isoformat(timespec="seconds")


def _out(b: Bookmark) -> BookmarkSchema:
    return BookmarkSchema(id=b.id, label=b.label, lat=b.lat, lon=b.lon, province=b.province, note=b.note, created_at=_iso(b.created_at), updated_at=_iso(b.updated_at))


def _key(lat: float, lon: float, label: str) -> tuple[float, float, str]:
    """Trùng = cùng toạ độ (4 số lẻ, ~11 m) và cùng tên."""
    return round(lat, 4), round(lon, 4), label.strip().casefold()


def _list(db: Session, uid: int) -> list[Bookmark]:
    return list(db.scalars(select(Bookmark).where(Bookmark.user_id == uid).order_by(Bookmark.created_at.desc(), Bookmark.id.desc())))


def _own(db: Session, uid: int, bid: int) -> Bookmark:
    b = db.scalar(select(Bookmark).where(Bookmark.id == bid, Bookmark.user_id == uid))
    if b is None:  # điểm của người khác cũng trả 404: không lộ là có tồn tại
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Không tìm thấy điểm quan tâm này.")
    return b


def _new(uid: int, x: BookmarkIn) -> Bookmark:
    return Bookmark(user_id=uid, label=x.label, lat=round(x.lat, 6), lon=round(x.lon, 6), province=(x.province or "").strip() or None, note=x.note.strip())


@bookmarks_router.get("", response_model=BookmarkListResponse, summary="Danh sách điểm của tài khoản đang đăng nhập")
def list_bookmarks(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> BookmarkListResponse:
    return BookmarkListResponse(items=[_out(b) for b in _list(db, user.id)], limit=MAX_BOOKMARKS)


@bookmarks_router.post("", response_model=BookmarkSchema, status_code=status.HTTP_201_CREATED, summary="Lưu một điểm")
def add_bookmark(payload: BookmarkIn, user: User = Depends(get_current_user)) -> BookmarkSchema:
    with write_session() as db:
        have = _list(db, user.id)
        if len(have) >= MAX_BOOKMARKS:
            raise HTTPException(status.HTTP_409_CONFLICT, f"Mỗi tài khoản lưu tối đa {MAX_BOOKMARKS} điểm. Hãy xoá bớt điểm cũ.")
        if _key(payload.lat, payload.lon, payload.label) in {_key(b.lat, b.lon, b.label) for b in have}:
            raise HTTPException(status.HTTP_409_CONFLICT, "Điểm này đã có trong danh sách của bạn.")
        b = _new(user.id, payload)
        db.add(b)
        db.flush()
        return _out(b)


@bookmarks_router.post("/import", response_model=BookmarkImportResponse, summary="Nhập nhiều điểm đã lưu trên máy, bỏ qua điểm trùng")
def import_bookmarks(payload: BookmarkImportRequest, user: User = Depends(get_current_user)) -> BookmarkImportResponse:
    added = dup = over = 0
    with write_session() as db:
        have = _list(db, user.id)
        seen, n = {_key(b.lat, b.lon, b.label) for b in have}, len(have)
        for x in payload.items:
            k = _key(x.lat, x.lon, x.label)
            if k in seen:
                dup += 1
            elif n + added >= MAX_BOOKMARKS:
                over += 1
            else:
                seen.add(k)
                db.add(_new(user.id, x))
                added += 1
        db.flush()
        items = [_out(b) for b in _list(db, user.id)]
    return BookmarkImportResponse(items=items, limit=MAX_BOOKMARKS, added=added, duplicates=dup, over_limit=over)


@bookmarks_router.patch("/{bookmark_id}", response_model=BookmarkSchema, summary="Đổi tên hoặc ghi chú")
def update_bookmark(bookmark_id: int, payload: BookmarkPatch, user: User = Depends(get_current_user)) -> BookmarkSchema:
    with write_session() as db:
        b = _own(db, user.id, bookmark_id)
        if payload.label is not None:
            if not payload.label.strip():
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Tên điểm không được để trống.")
            b.label = payload.label.strip()
        if payload.note is not None:
            b.note = payload.note.strip()
        db.flush()
        return _out(b)


@bookmarks_router.delete("/{bookmark_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Xoá một điểm")
def delete_bookmark(bookmark_id: int, user: User = Depends(get_current_user)) -> None:
    with write_session() as db:
        db.delete(_own(db, user.id, bookmark_id))


# ─────────────────────────── quản trị ───────────────────────────
def _admin_out(u: User, n: int) -> AdminUserSchema:
    return AdminUserSchema(id=u.id, username=u.username, email=u.email, full_name=u.full_name, role=u.role, is_active=u.is_active,  # type: ignore[arg-type]
                           created_at=_iso(u.created_at), bookmarks=n)


@admin_router.get("/users", response_model=AdminUsersResponse, summary="Danh sách tài khoản (không có mật khẩu hay mã băm)")
def list_users(db: Session = Depends(get_db)) -> AdminUsersResponse:
    counts = dict(db.execute(select(Bookmark.user_id, func.count()).group_by(Bookmark.user_id)).all())
    users = list(db.scalars(select(User).order_by(User.role, User.created_at.desc(), User.id.desc())))
    return AdminUsersResponse(total=len(users), active=sum(u.is_active for u in users), admins=sum(u.role == "admin" for u in users),
                              capacity=MAX_USERS, items=[_admin_out(u, counts.get(u.id, 0)) for u in users])


@admin_router.patch("/users/{user_id}", response_model=AdminUserSchema, summary="Khoá hoặc mở khoá một tài khoản thường")
def set_user_active(user_id: int, payload: AdminUserPatch, me: User = Depends(require_admin)) -> AdminUserSchema:
    with write_session() as db:
        u = db.get(User, user_id)
        if u is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Không tìm thấy tài khoản.")
        if u.id == me.id or u.role == "admin":
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Không thể khoá tài khoản Admin.")
        if u.is_active != payload.is_active:
            u.is_active = payload.is_active
            u.token_version += 1  # khoá rồi mở lại thì phiên cũ vẫn không dùng được
        db.flush()
        n = db.scalar(select(func.count(Bookmark.id)).where(Bookmark.user_id == u.id)) or 0
        return _admin_out(u, n)
