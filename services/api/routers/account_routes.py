"""Điểm quan tâm theo tài khoản (/api/v1/bookmarks), quản trị tài khoản và công tắc tính năng (/api/v1/admin)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from services.api.core.database import get_db, put_setting, write_session
from services.api.core.security import admin_gate, bookmarks_enabled, get_current_user, hash_password, require_admin
from services.api.models.db_models import Bookmark, MonitoredAsset, User
from services.api.routers.auth import MAX_USERS, create_user, replace_password
from services.api.schemas.saas import (
    AdminPasswordReset,
    AdminUserCreate,
    AdminUserPatch,
    AdminUserSchema,
    AdminUsersResponse,
    AppSettingsPatch,
    AppSettingsSchema,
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


def bookmark_writer(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> User:
    """Mọi route ghi điểm quan tâm đi qua đây, để công tắc tổng chặn được hết. Đọc và dữ liệu cũ không bị ảnh hưởng."""
    if not bookmarks_enabled(db):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Tính năng Điểm quan tâm đang tạm tắt.")
    return user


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
def add_bookmark(payload: BookmarkIn, user: User = Depends(bookmark_writer)) -> BookmarkSchema:
    with write_session() as db:
        have = _list(db, user.id)
        if len(have) >= MAX_BOOKMARKS:
            raise HTTPException(status.HTTP_409_CONFLICT, f"Mỗi tài khoản lưu tối đa {MAX_BOOKMARKS} điểm. Hãy xóa bớt điểm cũ.")
        if _key(payload.lat, payload.lon, payload.label) in {_key(b.lat, b.lon, b.label) for b in have}:
            raise HTTPException(status.HTTP_409_CONFLICT, "Điểm này đã có trong danh sách của bạn.")
        b = _new(user.id, payload)
        db.add(b)
        db.flush()
        return _out(b)


@bookmarks_router.post("/import", response_model=BookmarkImportResponse, summary="Nhập nhiều điểm đã lưu trên máy, bỏ qua điểm trùng")
def import_bookmarks(payload: BookmarkImportRequest, user: User = Depends(bookmark_writer)) -> BookmarkImportResponse:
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
def update_bookmark(bookmark_id: int, payload: BookmarkPatch, user: User = Depends(bookmark_writer)) -> BookmarkSchema:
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


@bookmarks_router.delete("/{bookmark_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Xóa một điểm")
def delete_bookmark(bookmark_id: int, user: User = Depends(bookmark_writer)) -> None:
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
    return AdminUsersResponse(total=len(users), active=sum(u.is_active for u in users), locked=sum(not u.is_active for u in users), admins=sum(u.role == "admin" for u in users),
                              capacity=MAX_USERS, items=[_admin_out(u, counts.get(u.id, 0)) for u in users])


def _count(db: Session, uid: int) -> int:
    return db.scalar(select(func.count(Bookmark.id)).where(Bookmark.user_id == uid)) or 0


def _target(db: Session, me: User, user_id: int) -> User:
    """Đọc lại tài khoản cần sửa trong khóa ghi. Người thao tác cũng được kiểm lại: họ có thể vừa bị một Admin khác khóa."""
    actor = db.get(User, me.id)
    if actor is None or not actor.is_active or actor.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Tài khoản của bạn không còn quyền Admin.")
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Không tìm thấy tài khoản.")
    return u


def _keep_one_admin(db: Session, u: User) -> None:
    """Chặn khóa, hạ quyền hoặc xóa Admin đang hoạt động cuối cùng."""
    if u.role != "admin" or not u.is_active:
        return
    others = db.scalar(select(func.count(User.id)).where(User.role == "admin", User.is_active.is_(True), User.id != u.id)) or 0
    if not others:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Đây là tài khoản Admin hoạt động cuối cùng, cần giữ lại.")


@admin_router.post("/users", response_model=AdminUserSchema, status_code=status.HTTP_201_CREATED, summary="Tạo tài khoản")
def add_user(payload: AdminUserCreate) -> AdminUserSchema:
    pw_hash = hash_password(payload.password)
    with write_session() as db:
        return _admin_out(create_user(db, payload, pw_hash, payload.role), 0)


@admin_router.patch("/users/{user_id}", response_model=AdminUserSchema, summary="Khóa, mở khóa hoặc đổi vai trò")
def update_user(user_id: int, payload: AdminUserPatch, me: User = Depends(require_admin)) -> AdminUserSchema:
    with write_session() as db:
        u = _target(db, me, user_id)
        lock = payload.is_active is False and u.is_active
        demote = payload.role == "user" and u.role == "admin"
        if u.id == me.id and (lock or demote):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Bạn không thể tự khóa tài khoản đang dùng." if lock else "Bạn không thể tự hạ quyền tài khoản đang dùng.")
        if lock or demote:
            _keep_one_admin(db, u)
        if payload.is_active is not None and u.is_active != payload.is_active:
            u.is_active = payload.is_active
            u.token_version += 1  # khóa rồi mở lại thì phiên cũ vẫn không dùng được
        if payload.role is not None:
            u.role = payload.role  # vai trò luôn đọc từ DB nên có hiệu lực ngay với phiên đang mở
        db.flush()
        return _admin_out(u, _count(db, u.id))


@admin_router.patch("/users/{user_id}/password", response_model=AdminUserSchema, summary="Đặt lại mật khẩu cho tài khoản khác")
def reset_password(user_id: int, payload: AdminPasswordReset, me: User = Depends(require_admin)) -> AdminUserSchema:
    if user_id == me.id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Với tài khoản đang dùng, hãy chọn “Đổi mật khẩu” ở góc trên bên phải.")
    pw_hash = hash_password(payload.password)
    with write_session() as db:
        u = _target(db, me, user_id)
        replace_password(u, pw_hash)
        db.flush()
        return _admin_out(u, _count(db, u.id))


@admin_router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Xóa tài khoản cùng các điểm đã lưu")
def delete_user(user_id: int, me: User = Depends(require_admin)) -> None:
    with write_session() as db:
        u = _target(db, me, user_id)
        if u.id == me.id:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Bạn không thể tự xóa tài khoản đang dùng.")
        _keep_one_admin(db, u)
        org = u.organization
        db.delete(u)  # kéo theo bookmarks
        db.flush()
        used = db.scalar(select(User.id).where(User.org_id == org.id).limit(1)) or db.scalar(select(MonitoredAsset.id).where(MonitoredAsset.org_id == org.id).limit(1))
        if used is None:  # tổ chức tạo riêng cho tài khoản này, giờ không còn gì
            db.expire(org)
            db.delete(org)


@admin_router.patch("/settings", response_model=AppSettingsSchema, summary="Bật/tắt cổng Kiểm định và Điểm quan tâm, có hiệu lực ngay")
def update_settings(payload: AppSettingsPatch) -> AppSettingsSchema:
    with write_session() as db:
        if payload.admin_gate is not None:
            put_setting(db, "admin_gate", payload.admin_gate)
        if payload.bookmarks_enabled is not None:
            put_setting(db, "bookmarks_enabled", "true" if payload.bookmarks_enabled else "false")
        db.flush()
        return AppSettingsSchema(admin_gate=admin_gate(db), bookmarks_enabled=bookmarks_enabled(db))  # type: ignore[arg-type]
