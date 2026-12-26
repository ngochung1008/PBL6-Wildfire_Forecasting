"""services/api/core/database.py
-----------------------------
Engine SQLAlchemy, khởi tạo bảng, tài khoản Admin đầu tiên và quy tắc ghi an toàn cho SQLite.

Trên Modal, file SQLite nằm ở Volume riêng `vnfire-auth-db`. Ba điều giữ cho dữ liệu không mất và không hỏng:
- `journal_mode=DELETE`: WAL cần bộ nhớ chia sẻ mà Volume không có.
- Mọi thao tác ghi đi qua `write_session()`: một khóa chung, commit, đóng kết nối, rồi mới lưu Volume (hook), nên bản lưu
  không bao giờ chụp phải một giao dịch dở dang.
- Web chỉ chạy một container (`max_containers=1`), nên không có hai bản SQLite ghi đè nhau.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from sqlalchemy import create_engine, event, inspect, or_, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from services.api.core.config import get_api_settings, is_production
from services.api.models.db_models import AppSetting, Base, Organization, User

log = logging.getLogger(__name__)

_ENGINE = None
_SESSION_FACTORY = None
_WRITE_LOCK = threading.RLock()
_PERSIST_HOOK: Optional[Callable[[], None]] = None


def set_persist_hook(fn: Optional[Callable[[], None]]) -> None:
    """Hàm gọi sau mỗi lần ghi (trên Modal: `Volume.commit`)."""
    global _PERSIST_HOOK
    _PERSIST_HOOK = fn


def _persist() -> None:
    if _PERSIST_HOOK is None:
        return
    for attempt in (1, 2):
        try:
            _PERSIST_HOOK()
            return
        except Exception:  # noqa: BLE001
            # Dữ liệu đã nằm trong SQLite; Modal còn tự lưu Volume theo chu kỳ và khi container tắt.
            log.exception("Lưu Volume không thành công (lần %d)", attempt)


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        url = get_api_settings().database_url
        if url.startswith("sqlite"):
            if url.startswith("sqlite:///"):
                Path(url.replace("sqlite:///", "", 1)).parent.mkdir(parents=True, exist_ok=True)
            # NullPool: đóng hẳn file sau mỗi phiên, để lúc lưu Volume không còn kết nối nào giữ file.
            _ENGINE = create_engine(url, connect_args={"check_same_thread": False, "timeout": 15}, poolclass=NullPool)

            @event.listens_for(_ENGINE, "connect")
            def _pragmas(conn, _record) -> None:
                cur = conn.cursor()
                cur.execute("PRAGMA journal_mode=DELETE")
                cur.execute("PRAGMA synchronous=FULL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()
        else:
            _ENGINE = create_engine(url)
    return _ENGINE


def get_session_factory():
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        _SESSION_FACTORY = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False, expire_on_commit=False)
    return _SESSION_FACTORY


def reset_engine_for_tests(database_url: str | None = None) -> None:
    """Cho phép test chuyển sang DB cô lập, hoặc mở lại kết nối mới (mô phỏng container khởi động lại)."""
    global _ENGINE, _SESSION_FACTORY
    if _ENGINE is not None:
        _ENGINE.dispose()
    _ENGINE = None
    _SESSION_FACTORY = None
    if database_url is not None:
        get_api_settings().database_url = database_url


def get_db() -> Iterator[Session]:
    """Phiên chỉ đọc cho route. Muốn ghi thì dùng `write_session()`."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def write_session() -> Iterator[Session]:
    """Mọi thao tác ghi: giữ khóa -> commit -> đóng kết nối -> lưu Volume."""
    with _WRITE_LOCK:
        session = get_session_factory()()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
        _persist()


session_scope = write_session  # tên cũ, các worker đang dùng


# ─────────────────────────── khởi tạo ───────────────────────────
_LEGACY_DEMO = ("demo@pyrosentinel.vn",)  # tài khoản mẫu từng có mật khẩu công khai trong mã nguồn: bỏ khi nâng cấp


def _upgrade_legacy_users(engine) -> None:
    """DB SQLite ở máy dev tạo trước 26/12/2026 chưa có cột `username`: dựng lại bảng users, giữ người dùng thật, bỏ tài khoản mẫu."""
    insp = inspect(engine)
    if engine.dialect.name != "sqlite" or "users" not in insp.get_table_names():
        return
    if "username" in {c["name"] for c in insp.get_columns("users")}:
        return
    with engine.connect() as conn:
        conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
        rows = [dict(r) for r in conn.execute(text("SELECT * FROM users")).mappings()]
        conn.exec_driver_sql("DROP TABLE users")
        User.__table__.create(conn)
        for r in rows:
            if r["email"] in _LEGACY_DEMO:
                continue
            r.update(username=f"user{r['id']}", role="user", token_version=0)
            cols = [c.name for c in User.__table__.columns if c.name in r]
            conn.execute(text(f"INSERT INTO users ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})"), {c: r[c] for c in cols})
        if "monitored_assets" in insp.get_table_names():
            conn.execute(text("DELETE FROM monitored_assets WHERE org_id IN (SELECT id FROM organizations WHERE slug = 'demo-forestry')"))
        conn.execute(text("DELETE FROM organizations WHERE slug = 'demo-forestry'"))
        conn.commit()
    log.warning("Đã nâng cấp bảng users của DB cũ và bỏ tài khoản mẫu.")


def get_setting(db: Session, key: str) -> Optional[str]:
    """Giá trị đã lưu, hoặc None nếu chưa từng đặt (kể cả khi DB chưa có bảng)."""
    try:
        return db.scalar(select(AppSetting.value).where(AppSetting.key == key))
    except OperationalError:
        db.rollback()
        return None


def put_setting(db: Session, key: str, value: str) -> None:
    """Gọi bên trong `write_session()`."""
    row = db.get(AppSetting, key)
    if row is None:
        db.add(AppSetting(key=key, value=value))
    else:
        row.value = value


def new_token_version() -> int:
    """Số ngẫu nhiên, vì SQLite dùng lại id của tài khoản đã xóa: phiên của người cũ không được khớp với người mới."""
    return secrets.randbelow(2**31)


ADMIN_SEED = "admin_seed_hash"


def seed_admin() -> None:
    """Tạo tài khoản Admin từ biến môi trường, hoặc đặt lại mật khẩu khi biến môi trường ĐỔI so với lần áp trước.

    Mật khẩu đổi trên web không bị biến môi trường cũ ghi đè lúc khởi động lại. Không có biến thì không tạo gì, không có mật khẩu mặc định.
    """
    from services.api.core.security import hash_password, verify_password

    username = os.environ.get("VNFIRE_ADMIN_USERNAME", "").strip().lower()
    password = os.environ.get("VNFIRE_ADMIN_PASSWORD", "")
    email = os.environ.get("VNFIRE_ADMIN_EMAIL", "").strip().lower() or None
    if not username or not password:
        if is_production():
            log.error("Thiếu VNFIRE_ADMIN_USERNAME hoặc VNFIRE_ADMIN_PASSWORD: chưa có tài khoản Admin nào được tạo.")
        return
    with _WRITE_LOCK:
        with get_session_factory()() as db:
            has_admin = db.scalar(select(User.id).where(User.role == "admin", User.is_active.is_(True)).limit(1)) is not None
            user = db.scalar(select(User).where(User.username == username))
            applied = get_setting(db, ADMIN_SEED)
        if len(password) < 12:
            # Mật khẩu ngắn không bao giờ được dùng để tạo hay đặt lại Admin; đã có Admin thì web vẫn chạy với mật khẩu trong DB.
            if has_admin:
                log.warning("VNFIRE_ADMIN_PASSWORD ngắn hơn 12 ký tự: bỏ qua, giữ mật khẩu Admin đang có trong DB.")
                return
            raise RuntimeError("VNFIRE_ADMIN_PASSWORD phải có ít nhất 12 ký tự.")
        if has_admin and applied and verify_password(password, applied):
            return  # đã áp rồi: không ghi, không lưu Volume
        with write_session() as db:
            pw_hash = hash_password(password)
            put_setting(db, ADMIN_SEED, pw_hash)
            if not applied and user and user.role == "admin" and user.is_active and verify_password(password, user.password_hash):
                return  # DB có từ trước khi lưu vết: chỉ ghi vết, phiên đang mở vẫn dùng được
            user = db.scalar(select(User).where(or_(User.username == username, User.email == email) if email else User.username == username))
            if user is None:
                org = db.scalar(select(Organization).where(Organization.slug == "vnfire-admin")) or Organization(name="Quản trị VNFire", slug="vnfire-admin")
                user = User(organization=org, username=username, email=email, full_name="Quản trị viên", password_hash="", token_version=new_token_version())
                db.add(user)
            else:
                user.token_version += 1  # mật khẩu hoặc quyền vừa đổi: phiên cũ của tài khoản này hết hiệu lực
                user.api_key_hash = user.api_key_prefix = None
            user.role, user.is_active, user.password_hash = "admin", True, pw_hash


def init_db() -> None:
    """Tạo bảng còn thiếu và tài khoản Admin (từ biến môi trường)."""
    engine = get_engine()
    with _WRITE_LOCK:
        _upgrade_legacy_users(engine)
        Base.metadata.create_all(bind=engine)
    seed_admin()
