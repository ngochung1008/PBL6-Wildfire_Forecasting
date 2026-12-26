"""Tự đổi mật khẩu, quản trị tài khoản và hai công tắc tính năng (cổng Kiểm định, Điểm quan tâm).

Chạy: pytest tests/unit/test_account_admin.py -q
"""
from __future__ import annotations

import sqlite3

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select

from services.api.core import database, security
from services.api.models.db_models import Bookmark, Organization, User
from services.api.routers import account_routes, auth
from services.api.schemas.saas import AdminUserPatch
from tests.unit.test_accounts_security import ADMIN, LIVE, POINT, PW, WEB, app, client, env, signin, signup  # noqa: F401 (fixture dùng chung)

NEW = "Mat-khau-moi-77"
CHANGE = "/api/v1/auth/change-password"
USERS = "/api/v1/admin/users"
SETTINGS = "/api/v1/admin/settings"
AUDIT_URL = "/api/v4/shared2/summary"


def login_code(app, name: str, pw: str) -> int:
    return client(app).post("/api/v1/auth/login", json={"username": name, "password": pw}, headers=WEB).status_code


def uid(c) -> int:
    return c.get("/api/v1/auth/session").json()["user"]["id"]


def change(c, old: str, new: str, headers=WEB):
    return c.post(CHANGE, json={"current_password": old, "new_password": new}, headers=headers)


# ───────────────────────── tự đổi mật khẩu ─────────────────────────
@pytest.mark.parametrize("who", ["user", "admin"])
def test_change_own_password(app, who):
    if who == "user":
        name, old, c = "binh", PW, signup(app, "binh")
    else:
        (name, old), c = ADMIN, signin(app)
    other_device = signin(app, (name, old))
    assert change(c, "sai-mat-khau", NEW).status_code == 400
    assert change(c, old, old).status_code == 400
    for weak in ("ngan", "aaaaaaaaaa", "aB3-" * 19):
        assert change(c, old, weak).status_code == 422
    assert login_code(app, name, old) == 200  # các lần bị từ chối không đổi gì
    r = change(c, old, NEW)
    assert r.status_code == 200 and r.json()["access_token"] is None and "$2b$" not in r.text and "hash" not in r.text
    assert c.get("/api/v1/auth/me").status_code == 200  # phiên này được cấp lại
    assert other_device.get("/api/v1/auth/me").status_code == 401  # thiết bị khác bị đăng xuất
    assert login_code(app, name, old) == 401 and login_code(app, name, NEW) == 200


def test_change_password_rate_limit_is_per_account(app):
    c, other = signup(app, "binh"), signup(app, "chi")
    for _ in range(security.PASSWORD_FAILS.limit):
        assert change(c, "sai-mat-khau", NEW).status_code == 400
    r = change(c, PW, NEW)
    assert r.status_code == 429 and "quá nhiều lần" in r.json()["detail"] and int(r.headers["Retry-After"]) > 0
    assert change(other, PW, NEW).status_code == 200


def test_change_password_revokes_api_key(app):
    c = signup(app, "maymoc")
    key = c.post("/api/v1/auth/api-keys", headers=WEB).json()["api_key"]
    assert client(app).get("/api/v1/auth/me", headers={"X-API-Key": key}).status_code == 200
    assert change(c, PW, NEW).status_code == 200
    assert client(app).get("/api/v1/auth/me", headers={"X-API-Key": key}).status_code == 401


def test_web_password_survives_restart_but_new_env_password_wins(app, monkeypatch):
    c = signin(app)
    assert change(c, ADMIN[1], NEW).status_code == 200
    database.reset_engine_for_tests()
    database.init_db()  # biến môi trường vẫn là mật khẩu cũ: không được ghi đè
    assert login_code(app, ADMIN[0], NEW) == 200 and login_code(app, ADMIN[0], ADMIN[1]) == 401
    assert c.get("/api/v1/auth/me").status_code == 200
    monkeypatch.setenv("VNFIRE_ADMIN_PASSWORD", "ngan8kt1")  # quá ngắn: bỏ qua, web vẫn khởi động
    database.init_db()
    assert login_code(app, ADMIN[0], NEW) == 200 and login_code(app, ADMIN[0], "ngan8kt1") == 401
    monkeypatch.setenv("VNFIRE_ADMIN_PASSWORD", "Mat-Khau-Admin-Moi-2")
    database.init_db()
    assert login_code(app, ADMIN[0], "Mat-Khau-Admin-Moi-2") == 200 and login_code(app, ADMIN[0], NEW) == 401


def test_upgrade_from_db_without_seed_mark_keeps_sessions(app, env):  # noqa: F811
    c = signin(app)
    with sqlite3.connect(env) as raw:
        raw.execute("drop table app_settings")  # DB của bản v14
    assert client(app).get("/api/v1/auth/config").json()["bookmarks_enabled"] is True
    database.init_db()
    assert c.get("/api/v1/auth/me").status_code == 200
    assert change(c, ADMIN[1], NEW).status_code == 200
    database.init_db()
    assert login_code(app, ADMIN[0], NEW) == 200


# ───────────────────────── phân quyền, CSRF ─────────────────────────
def writes(target: int) -> list[tuple[str, str, dict | None]]:
    return [("POST", USERS, {"username": "moi", "password": PW}), ("PATCH", f"{USERS}/{target}", {"is_active": False}), ("PATCH", f"{USERS}/{target}", {"role": "admin"}),
            ("PATCH", f"{USERS}/{target}/password", {"password": NEW}), ("DELETE", f"{USERS}/{target}", None), ("PATCH", SETTINGS, {"admin_gate": "off"}),
            ("PATCH", SETTINGS, {"bookmarks_enabled": False})]


@pytest.mark.parametrize("gate", ["required", "off"])
def test_admin_writes_need_admin(app, gate):
    victim, user, adm = signup(app, "nannhan"), signup(app, "thuong"), signin(app)
    assert adm.patch(SETTINGS, json={"admin_gate": gate}, headers=WEB).status_code == 200
    for method, url, body in writes(uid(victim)):
        assert client(app).request(method, url, json=body, headers=WEB).status_code == 401, (method, url)
        assert user.request(method, url, json=body, headers=WEB).status_code == 403, (method, url)
    assert client(app).get(USERS).status_code == 401 and user.get(USERS).status_code == 403
    assert login_code(app, "nannhan", PW) == 200 and login_code(app, "moi", PW) == 401


@pytest.mark.parametrize("headers", [{}, {"X-VNFire-Client": "web"}, {"Origin": "https://xau.example", "X-VNFire-Client": "web"}, {"Origin": "http://127.0.0.1:8000"}])
def test_csrf_on_every_new_write(app, headers):
    victim, adm = signup(app, "nannhan"), signin(app)
    for method, url, body in writes(uid(victim)):
        r = adm.request(method, url, json=body, headers=headers)
        assert r.status_code == 403 and "không đến từ trang VNFire" in r.json()["detail"], (method, url)
    assert change(adm, ADMIN[1], NEW, headers).status_code == 403
    assert adm.get(USERS).json()["total"] == 2 and login_code(app, *ADMIN) == 200 and login_code(app, "nannhan", PW) == 200


# ───────────────────────── quản trị tài khoản ─────────────────────────
def test_admin_creates_users(app):
    adm = signin(app)
    r = adm.post(USERS, json={"username": "CanBo1", "email": "CanBo1@vnfire.test", "password": PW}, headers=WEB)
    assert r.status_code == 201 and (r.json()["username"], r.json()["role"], r.json()["email"]) == ("canbo1", "user", "canbo1@vnfire.test")
    assert "$2b$" not in r.text and "hash" not in r.text and "password" not in r.text
    r = adm.post(USERS, json={"username": "phoadmin", "password": PW, "role": "admin"}, headers=WEB)
    assert r.status_code == 201 and signin(app, ("phoadmin", PW)).get(USERS).status_code == 200
    assert signin(app, ("canbo1", PW)).get(USERS).status_code == 403
    for dup in ({"username": "CANBO1"}, {"username": "khac", "email": "canbo1@VNFIRE.test"}):
        assert adm.post(USERS, json={"password": PW, **dup}, headers=WEB).status_code == 409
    for bad in ({"username": "a"}, {"username": "x y z"}, {"email": "khong-phai"}, {"password": "ngan"}, {"role": "superadmin"}, {"username": None}):
        assert adm.post(USERS, json={"username": "tam", "password": PW, **bad}, headers=WEB).status_code == 422, bad
    d = adm.get(USERS).json()
    assert (d["total"], d["active"], d["locked"], d["admins"]) == (3, 3, 0, 2)


def test_admin_resets_password(app):
    user, adm = signup(app, "quen"), signin(app)
    i = uid(user)
    assert adm.patch(f"{USERS}/{i}/password", json={"password": "ngan"}, headers=WEB).status_code == 422
    r = adm.patch(f"{USERS}/{i}/password", json={"password": NEW}, headers=WEB)
    assert r.status_code == 200 and "$2b$" not in r.text
    assert user.get("/api/v1/auth/me").status_code == 401  # cookie cũ hết hiệu lực ngay
    assert login_code(app, "quen", PW) == 401 and login_code(app, "quen", NEW) == 200
    assert adm.patch(f"{USERS}/{uid(adm)}/password", json={"password": NEW}, headers=WEB).status_code == 400
    assert adm.patch(f"{USERS}/9999/password", json={"password": NEW}, headers=WEB).status_code == 404


def test_role_change_applies_to_open_session(app):
    user, adm = signup(app, "len"), signin(app)
    i = uid(user)
    assert user.get(USERS).status_code == 403
    assert adm.patch(f"{USERS}/{i}", json={"role": "admin"}, headers=WEB).json()["role"] == "admin"
    assert user.get(USERS).status_code == 200
    assert adm.patch(f"{USERS}/{i}", json={"role": "user"}, headers=WEB).json()["role"] == "user"
    assert user.get(USERS).status_code == 403
    assert adm.patch(f"{USERS}/{i}", json={}, headers=WEB).status_code == 422 and adm.patch(f"{USERS}/{i}", json={"role": "x"}, headers=WEB).status_code == 422


def test_lock_blocks_cookie_and_bearer(app):
    user, adm = signup(app, "bikhoa"), signin(app)
    tok = client(app).post("/api/v1/auth/login", json={"username": "bikhoa", "password": PW}).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    assert client(app).get("/api/v1/auth/me", headers=h).status_code == 200
    adm.patch(f"{USERS}/{uid(user)}", json={"is_active": False}, headers=WEB)
    assert user.get("/api/v1/auth/me").status_code == 401 and client(app).get("/api/v1/auth/me", headers=h).status_code == 401
    assert login_code(app, "bikhoa", PW) == 403 and adm.get(USERS).json()["locked"] == 1


def test_delete_user_removes_bookmarks_and_old_cookie_never_matches_a_new_user(app):
    user, keep, adm = signup(app, "giulai"), signup(app, "bixoa"), signin(app)
    user, keep = keep, user  # "bixoa" có id lớn nhất: SQLite sẽ cấp lại đúng id này cho tài khoản tạo sau
    for c in (user, keep):
        assert c.post("/api/v1/bookmarks", json=POINT, headers=WEB).status_code == 201
    i = uid(user)
    assert adm.delete(f"{USERS}/{i}", headers=WEB).status_code == 204
    assert user.get("/api/v1/auth/me").status_code == 401 and login_code(app, "bixoa", PW) == 401
    assert adm.delete(f"{USERS}/{i}", headers=WEB).status_code == 404
    with database.get_session_factory()() as db:
        assert db.scalar(select(func.count(Bookmark.id)).where(Bookmark.user_id == i)) == 0 and db.scalar(select(func.count(Bookmark.id))) == 1
        assert db.scalar(select(func.count(Organization.id))) == db.scalar(select(func.count(User.id))) == 2
    again = signup(app, "nguoimoi")
    assert uid(again) == i  # id được dùng lại thật
    assert user.get("/api/v1/auth/session").json()["user"] is None and again.get("/api/v1/bookmarks").json()["items"] == []


def test_safety_locks(app):
    adm = signin(app)
    me = uid(adm)
    for method, body in (("PATCH", {"is_active": False}), ("PATCH", {"role": "user"}), ("DELETE", None)):
        r = adm.request(method, f"{USERS}/{me}", json=body, headers=WEB)
        assert r.status_code == 400 and "không thể tự" in r.json()["detail"]
    assert adm.patch(f"{USERS}/{me}", json={"is_active": True, "role": "admin"}, headers=WEB).status_code == 200  # không đổi gì thì được
    second = adm.post(USERS, json={"username": "admin2", "password": PW, "role": "admin"}, headers=WEB).json()["id"]
    two = signin(app, ("admin2", PW))
    assert two.patch(f"{USERS}/{me}", json={"role": "user"}, headers=WEB).status_code == 200  # còn admin2 nên hạ được
    assert adm.get(USERS).status_code == 403 and adm.delete(f"{USERS}/{second}", headers=WEB).status_code == 403
    assert two.delete(f"{USERS}/{second}", headers=WEB).status_code == 400


def test_last_admin_guard_when_two_admins_race(app):
    """Hai Admin cùng khóa/hạ quyền/xóa nhau: yêu cầu tới sau đã qua cửa xác thực nhưng phải bị chặn trong khóa ghi."""
    adm = signin(app)
    second = adm.post(USERS, json={"username": "admin2", "password": PW, "role": "admin"}, headers=WEB).json()["id"]
    with database.get_session_factory()() as db:
        stale_two = db.get(User, second)  # admin2 lúc còn quyền
        one = db.get(User, uid(adm))
    assert adm.patch(f"{USERS}/{second}", json={"role": "user"}, headers=WEB).status_code == 200
    for act in (lambda: account_routes.update_user(one.id, AdminUserPatch(role="user"), stale_two), lambda: account_routes.update_user(one.id, AdminUserPatch(is_active=False), stale_two),
                lambda: account_routes.delete_user(one.id, stale_two)):
        with pytest.raises(HTTPException) as e:
            act()
        assert e.value.status_code == 403
    with database.get_session_factory()() as db, pytest.raises(HTTPException) as e:
        account_routes._keep_one_admin(db, db.get(User, one.id))
    assert e.value.status_code == 400 and "cuối cùng" in e.value.detail
    assert adm.get(USERS).json()["admins"] == 1


def test_capacity_applies_to_admin_created_users(app, monkeypatch):
    monkeypatch.setattr(auth, "MAX_USERS", 1)
    assert signin(app).post(USERS, json={"username": "them", "password": PW}, headers=WEB).status_code == 403


# ───────────────────────── công tắc tính năng ─────────────────────────
def test_settings_validation_and_partial_update(app):
    adm = signin(app)
    for bad in ({}, {"admin_gate": "mo"}, {"bookmarks_enabled": "tat"}, {"jwt_secret_key": "x"}, {"admin_gate": "off", "admin_seed_hash": "x"}):
        assert adm.patch(SETTINGS, json=bad, headers=WEB).status_code == 422, bad
    assert adm.patch(SETTINGS, json={"admin_gate": "required"}, headers=WEB).json() == {"admin_gate": "required", "bookmarks_enabled": True}
    assert adm.patch(SETTINGS, json={"bookmarks_enabled": False}, headers=WEB).json() == {"admin_gate": "required", "bookmarks_enabled": False}
    r = client(app).get("/api/v1/auth/config")
    assert r.json() == {"admin_gate": "required", "bookmarks_enabled": False, "registration_enabled": True} and "seed" not in r.text


def test_admin_gate_switch_overrides_env_and_survives_restart(app, monkeypatch):
    monkeypatch.setenv("VNFIRE_ADMIN_GATE", "required")
    adm, guest = signin(app), client(app)
    assert guest.get(AUDIT_URL).status_code == 401
    adm.patch(SETTINGS, json={"admin_gate": "off"}, headers=WEB)
    database.reset_engine_for_tests()
    database.init_db()
    assert guest.get("/api/v1/auth/config").json()["admin_gate"] == "off" and guest.get(AUDIT_URL).status_code == 200
    for method, url, body in [("GET", USERS, None), *writes(1)]:
        assert guest.request(method, url, json=body, headers=WEB).status_code == 401, (method, url)
    adm.patch(SETTINGS, json={"admin_gate": "required"}, headers=WEB)
    monkeypatch.setenv("VNFIRE_ADMIN_GATE", "off")  # đã gạt trên web thì biến môi trường không còn tác dụng
    assert guest.get(AUDIT_URL).status_code == 401


def test_bookmarks_switch_blocks_writes_but_keeps_data(app):
    user, adm = signup(app, "luudiem"), signin(app)
    bid = user.post("/api/v1/bookmarks", json=POINT, headers=WEB).json()["id"]
    adm.patch(SETTINGS, json={"bookmarks_enabled": False}, headers=WEB)
    for c in (user, adm):
        for method, url, body in (("POST", "", {**POINT, "label": "khác"}), ("POST", "/import", {"items": [POINT]}), ("PATCH", f"/{bid}", {"note": "x"}), ("DELETE", f"/{bid}", None)):
            r = c.request(method, f"/api/v1/bookmarks{url}", json=body, headers=WEB)
            assert r.status_code == 403 and r.json()["detail"] == "Tính năng Điểm quan tâm đang tạm tắt.", (method, url)
    assert client(app).post("/api/v1/bookmarks", json=POINT, headers=WEB).status_code == 401
    database.reset_engine_for_tests()
    database.init_db()
    assert user.get("/api/v1/auth/session").json()["bookmarks_enabled"] is False
    adm.patch(SETTINGS, json={"bookmarks_enabled": True}, headers=WEB)
    assert [(b["id"], b["label"], b["note"]) for b in user.get("/api/v1/bookmarks").json()["items"]] == [(bid, POINT["label"], POINT["note"])]
    assert user.patch(f"/api/v1/bookmarks/{bid}", json={"note": "sửa được"}, headers=WEB).status_code == 200


def test_every_new_write_is_persisted_to_volume(app):
    adm = signin(app)
    n = []
    database.set_persist_hook(lambda: n.append(1))
    i = adm.post(USERS, json={"username": "luu", "password": PW}, headers=WEB).json()["id"]
    adm.patch(f"{USERS}/{i}", json={"role": "admin"}, headers=WEB)
    adm.patch(f"{USERS}/{i}/password", json={"password": NEW}, headers=WEB)
    adm.delete(f"{USERS}/{i}", headers=WEB)
    adm.patch(SETTINGS, json={"admin_gate": "required"}, headers=WEB)
    change(adm, ADMIN[1], NEW)
    assert len(n) == 6
