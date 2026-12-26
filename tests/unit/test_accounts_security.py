"""Tài khoản, phiên cookie, CSRF, CORS, giới hạn tần suất, cổng Admin, điểm quan tâm và độ bền của SQLite.

Dùng app thật (đủ route, đủ middleware) nhưng không chạy lifespan nên không nạp mô hình.
Chạy: pytest tests/unit/test_accounts_security.py -q
"""
from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from services.api.core import config, database, security
from services.api.models.db_models import Bookmark, User
from services.api.routers import account_routes, auth

ROOT = Path(__file__).resolve().parents[2]
LIVE = config.LIVE_ORIGIN
LOCAL = "http://127.0.0.1:8000"
WEB = {"Origin": LOCAL, "X-VNFire-Client": "web"}
ADMIN = ("quantri", "Mat-Khau-Admin-Thu-1")
PW = "Mat-khau-2026"
POINT = {"label": "Trạm Ea Súp", "lat": 13.1, "lon": 107.9, "province": "Đắk Lắk", "note": "gần đường tuần tra"}

GATED = ["/api/v4/eval/day?date=2025-03-01", "/api/v4/reports/compare_kiemlam_nwp", "/api/v4/reports/fire_capture_check", "/api/v4/hindcast?as_of=2025-01-01&target=2025-01-02",
         "/api/v4/verification", "/api/v4/skill", "/api/v4/shared2/day?date=2026-10-15", "/api/v4/shared2/summary", "/api/v1/forecast/daily",
         "/api/v1/forecast/cell/VN_010_1", "/api/v1/forecast/cell/VN_010_1/subgrid", "/api/v1/forecast/backtest-events", "/api/v1/backtest/real-fires",
         "/api/v1/metrics/summary", "/api/v1/system/audit", "/api/v1/assets", "/api/v1/alerts", "/api/v1/hotspots/realtime", "/api/v1/admin/users"]


_TEMPLATE: list[bytes] = []  # DB vừa init_db() xong: chép lại cho từng test thay vì dựng bảng mỗi lần


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    old = config.get_api_settings().database_url
    for k in ("MODAL_TASK_ID", "VNFIRE_ADMIN_GATE", "VNFIRE_API_AUTH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(config.get_api_settings(), "app_env", "development")
    monkeypatch.setattr(config.get_api_settings(), "jwt_secret_key", "")
    monkeypatch.setattr(config.get_api_settings(), "cors_origins", "")
    monkeypatch.setenv("VNFIRE_ADMIN_USERNAME", ADMIN[0])
    monkeypatch.setenv("VNFIRE_ADMIN_PASSWORD", ADMIN[1])
    monkeypatch.setenv("VNFIRE_ADMIN_EMAIL", "admin@vnfire.test")
    salt = security.bcrypt.gensalt
    monkeypatch.setattr(security.bcrypt, "gensalt", lambda rounds=4: salt(4))  # băm nhẹ cho test chạy nhanh; bản thật dùng 12 vòng
    security.LOGIN_FAILS.clear()
    security.REGISTRATIONS.clear()
    security.PASSWORD_FAILS.clear()
    path = tmp_path / "auth.db"
    if _TEMPLATE:
        path.write_bytes(_TEMPLATE[0])
    database.reset_engine_for_tests(f"sqlite:///{path.as_posix()}")
    if not _TEMPLATE:
        database.init_db()
        _TEMPLATE.append(path.read_bytes())
    yield path
    database.set_persist_hook(None)
    database.reset_engine_for_tests(old)


@pytest.fixture(scope="module")
def app():
    from services.api.main import create_app

    return create_app()


def client(app, base: str = LOCAL) -> TestClient:
    return TestClient(app, base_url=base, raise_server_exceptions=False)


def signup(app, name: str) -> TestClient:
    c = client(app)
    r = c.post("/api/v1/auth/register", json={"username": name, "password": PW}, headers=WEB)
    assert r.status_code == 201, r.text
    return c


def signin(app, who=ADMIN, base: str = LOCAL, origin: str = LOCAL) -> TestClient:
    c = client(app, base)
    r = c.post("/api/v1/auth/login", json={"username": who[0], "password": who[1]}, headers={"Origin": origin, "X-VNFire-Client": "web"})
    assert r.status_code == 200, r.text
    return c


# ───────────────────────── bí mật và tài khoản mẫu ─────────────────────────
def test_no_hardcoded_credentials_left():
    bad = re.compile(r"PyroSentinel@|ps_live_demo|pbl6-wildfire-dev-secret|change-me-in-production")
    files = [*(ROOT / "services").rglob("*.py"), *(ROOT / "modal_apps").rglob("*.py"), *(ROOT / "apps/web/src").rglob("*.ts*"), ROOT / ".env.example", ROOT / "infra/docker/docker-compose.yml"]
    assert len(files) > 40
    assert [str(f) for f in files if bad.search(f.read_text(encoding="utf-8"))] == []


def test_demo_account_cannot_log_in(app):
    for ident in ("demo@pyrosentinel.vn", "demo"):
        assert client(app).post("/api/v1/auth/login", json={"email": ident, "password": "PyroSentinel" + "@2026"}).status_code == 401
    assert client(app).get("/api/v1/auth/me", headers={"X-API-Key": "ps_live_" + "demo_vietnam_wildfire_2026"}).status_code == 401
    with database.get_session_factory()() as db:
        assert [u.username for u in db.scalars(select(User))] == [ADMIN[0]]


def test_no_admin_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("VNFIRE_ADMIN_PASSWORD")
    database.reset_engine_for_tests(f"sqlite:///{(tmp_path / 'b.db').as_posix()}")
    database.init_db()
    with database.get_session_factory()() as db:
        assert db.scalar(select(User)) is None
    monkeypatch.setenv("VNFIRE_ADMIN_PASSWORD", "ngan")
    with pytest.raises(RuntimeError):
        database.init_db()


@pytest.mark.parametrize("key", ["", "ngan", "change-me-in-production-32bytes-min", "pbl6-dev-secret-change-in-prod-32bytes-xx"])
def test_production_refuses_weak_jwt_secret(monkeypatch, key):
    from services.api.main import create_app

    monkeypatch.setattr(config.get_api_settings(), "jwt_secret_key", key)
    assert len(config.jwt_secret()) == 64  # máy dev: khoá tạm ngẫu nhiên
    for name, value in (("MODAL_TASK_ID", "ta-1"), ("VNFIRE_API_AUTH", "required")):
        with monkeypatch.context() as m:
            m.setenv(name, value)
            with pytest.raises(RuntimeError):
                create_app()


def test_forged_and_expired_tokens(app):
    c = signin(app)
    good = c.cookies[security.SESSION_COOKIE]
    h, body, _ = good.split(".")
    none_alg = security._b64url_encode(b'{"alg":"none"}')
    with database.get_session_factory()() as db:
        uid = db.scalar(select(User.id))
    expired = security.create_access_token({"sub": str(uid), "tv": 0}, expires_minutes=-5)
    for bad in (f"{h}.{body}.AAAA", f"{none_alg}.{body}.", f"{none_alg}.{body}", expired, "x"):
        assert client(app).get("/api/v1/auth/me", headers={"Authorization": f"Bearer {bad}"}).status_code == 401
        g = client(app)
        g.cookies.set(security.SESSION_COOKIE, bad)
        assert g.get("/api/v1/auth/session").json()["user"] is None and g.get("/api/v1/auth/me").status_code == 401


# ───────────────────────── đăng ký, đăng nhập ─────────────────────────
def test_register_is_always_plain_user(app):
    c = client(app)
    r = c.post("/api/v1/auth/register", json={"username": "KeXau", "password": PW, "role": "admin", "is_active": True}, headers=WEB)
    assert r.status_code == 201 and r.json()["user"]["role"] == "user" and r.json()["user"]["username"] == "kexau"
    assert r.json()["access_token"] is None  # web chỉ dùng cookie HttpOnly
    assert "password" not in r.text and "$2b$" not in r.text
    assert c.get("/api/v1/admin/users").status_code == 403


@pytest.mark.parametrize("body", [
    {"username": "an", "password": PW}, {"username": "có dấu", "password": PW}, {"username": "a b c", "password": PW}, {"username": "x@y", "password": PW},
    {"username": "ngan", "password": "1234567"}, {"username": "lap", "password": "aaaaaaaaaa"}, {"username": "dai", "password": "aB3-" * 19},
    {"username": "mail", "password": PW, "email": "khong-phai-email"}, {"password": PW}])
def test_register_rejects_bad_input(app, body):
    assert client(app).post("/api/v1/auth/register", json=body, headers=WEB).status_code == 422


def test_register_duplicates_and_capacity(app, monkeypatch):
    signup(app, "lan")
    post = lambda b: client(app).post("/api/v1/auth/register", json={"password": PW, **b}, headers=WEB).status_code  # noqa: E731
    assert post({"username": "LAN"}) == 409 and post({"username": ADMIN[0]}) == 409
    assert post({"username": "khac", "email": "Admin@VNFire.test"}) == 409
    monkeypatch.setattr(auth, "MAX_USERS", 2)
    assert post({"username": "nguoimoi"}) == 403


def test_login_rate_limit(app):
    c = client(app)
    limit = security.LOGIN_FAILS.limit
    for i in range(limit):
        r = c.post("/api/v1/auth/login", json={"username": ADMIN[0] if i % 2 else "khongco", "password": "sai"}, headers=WEB)
        assert r.status_code == 401 and r.json()["detail"] == "Sai tên đăng nhập hoặc mật khẩu."
    r = c.post("/api/v1/auth/login", json={"username": ADMIN[0], "password": ADMIN[1]}, headers=WEB)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0 and "quá nhiều lần" in r.json()["detail"]
    # người dùng ở IP khác không bị vạ lây
    other = TestClient(app, base_url=LOCAL, client=("10.9.9.9", 1))
    assert other.post("/api/v1/auth/login", json={"username": ADMIN[0], "password": ADMIN[1]}, headers=WEB).status_code == 200


def test_register_rate_limit(app):
    for i in range(security.REGISTRATIONS.limit):
        signup(app, f"nguoi{i}")
    r = client(app).post("/api/v1/auth/register", json={"username": "them", "password": PW}, headers=WEB)
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_cookie_flags_and_logout(app, monkeypatch):
    r = client(app).post("/api/v1/auth/login", json={"username": ADMIN[0], "password": ADMIN[1]}, headers=WEB)
    flags = r.headers["set-cookie"].lower()
    assert "httponly" in flags and "samesite=lax" in flags and "secure" not in flags and r.headers["cache-control"] == "no-store"
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    monkeypatch.setattr(config.get_api_settings(), "jwt_secret_key", "k" * 20 + "0123456789abcdef")
    c = signin(app, base=LIVE, origin=LIVE)
    r = c.post("/api/v1/auth/login", json={"username": ADMIN[0], "password": ADMIN[1]}, headers={"Origin": LIVE, "X-VNFire-Client": "web"})
    assert "; secure" in r.headers["set-cookie"].lower()
    assert c.get("/api/v1/auth/me").json()["user"]["role"] == "admin"
    assert c.post("/api/v1/auth/logout", headers={"Origin": LIVE, "X-VNFire-Client": "web"}).status_code == 200
    assert c.get("/api/v1/auth/me").status_code == 401 and c.get("/api/v1/auth/session").json()["user"] is None


def test_password_rotation_and_lock_kill_old_sessions(app, monkeypatch):
    adm, user = signin(app), signup(app, "binh")
    uid = user.get("/api/v1/auth/me").json()["user"]["id"]
    for active in (False, True):
        r = adm.patch(f"/api/v1/admin/users/{uid}", json={"is_active": active}, headers=WEB)
        assert r.status_code == 200 and r.json()["is_active"] is active
        assert user.get("/api/v1/auth/me").status_code == 401
        r = client(app).post("/api/v1/auth/login", json={"username": "binh", "password": PW}, headers=WEB)
        assert r.status_code == (200 if active else 403)
    monkeypatch.setenv("VNFIRE_ADMIN_PASSWORD", "Mat-Khau-Admin-Moi-2")
    database.init_db()
    assert adm.get("/api/v1/auth/me").status_code == 401
    assert client(app).post("/api/v1/auth/login", json={"username": ADMIN[0], "password": ADMIN[1]}, headers=WEB).status_code == 401
    signin(app, (ADMIN[0], "Mat-Khau-Admin-Moi-2"))


# ───────────────────────── CSRF, CORS ─────────────────────────
@pytest.mark.parametrize("headers", [{}, {"Origin": LOCAL}, {"X-VNFire-Client": "web"}, {"Origin": "https://xau.example", "X-VNFire-Client": "web"},
                                     {"Origin": "null", "X-VNFire-Client": "web"}, {"Origin": LIVE + ".xau.example", "X-VNFire-Client": "web"},
                                     {"Origin": "http://localhost.xau.example", "X-VNFire-Client": "web"}])
def test_csrf_blocks_cookie_writes(app, headers):
    c = signin(app)
    assert c.post("/api/v1/bookmarks", json=POINT, headers=headers).status_code == 403
    assert c.post("/api/v1/auth/logout", headers=headers).status_code == 403
    assert c.get("/api/v1/bookmarks").json()["items"] == []
    assert c.post("/api/v1/bookmarks", json=POINT, headers=WEB).status_code == 201


def test_login_from_foreign_origin_is_blocked(app):
    r = client(app).post("/api/v1/auth/login", json={"username": ADMIN[0], "password": ADMIN[1]}, headers={"Origin": "https://xau.example"})
    assert r.status_code == 403 and "set-cookie" not in r.headers


def test_bearer_for_api_clients_needs_no_csrf_header(app):
    tok = client(app).post("/api/v1/auth/login", json={"email": "admin@vnfire.test", "password": ADMIN[1]}).json()["access_token"]
    c = client(app)
    assert c.post("/api/v1/bookmarks", json=POINT, headers={"Authorization": f"Bearer {tok}"}).status_code == 201


def test_cors_is_not_wildcard(app, monkeypatch):
    c = client(app)
    r = c.get("/api/v1/auth/config", headers={"Origin": "https://xau.example"})
    assert "access-control-allow-origin" not in r.headers
    for o in (LIVE, "http://localhost:5173"):
        r = c.get("/api/v1/auth/config", headers={"Origin": o})
        assert r.headers["access-control-allow-origin"] == o and r.headers["access-control-allow-credentials"] == "true"
    pre = c.options("/api/v1/bookmarks", headers={"Origin": "https://xau.example", "Access-Control-Request-Method": "POST"})
    assert pre.status_code == 400
    monkeypatch.setattr(config.get_api_settings(), "cors_origins", "*, https://*.a.vn, https://doitac.vn/")
    assert "*" not in "".join(config.allowed_origins()) and "https://doitac.vn" in config.allowed_origins()


# ───────────────────────── điểm quan tâm ─────────────────────────
def test_bookmark_crud_and_isolation(app):
    a, b = signup(app, "nguoia"), signup(app, "nguoib")
    assert client(app).get("/api/v1/bookmarks").status_code == 401
    bid = a.post("/api/v1/bookmarks", json=POINT, headers=WEB).json()["id"]
    assert a.post("/api/v1/bookmarks", json={**POINT, "label": " trạm ea súp "}, headers=WEB).status_code == 409
    assert b.get("/api/v1/bookmarks").json()["items"] == []
    assert b.patch(f"/api/v1/bookmarks/{bid}", json={"label": "chiếm"}, headers=WEB).status_code == 404
    assert b.delete(f"/api/v1/bookmarks/{bid}", headers=WEB).status_code == 404
    assert a.patch(f"/api/v1/bookmarks/{bid}", json={"label": "Trạm mới", "note": ""}, headers=WEB).json()["label"] == "Trạm mới"
    assert a.patch(f"/api/v1/bookmarks/{bid}", json={"label": "   "}, headers=WEB).status_code == 422
    for bad in ({"lat": 48.8}, {"lon": 2.3}, {"label": ""}, {"label": "   "}, {"note": "x" * 501}):
        assert a.post("/api/v1/bookmarks", json={**POINT, **bad}, headers=WEB).status_code == 422
    assert a.delete(f"/api/v1/bookmarks/{bid}", headers=WEB).status_code == 204 and a.get("/api/v1/bookmarks").json()["items"] == []


def test_bookmark_import_dedup_and_cap(app, monkeypatch):
    c = signup(app, "nhap")
    items = [{"label": f"Điểm {i}", "lat": 12 + i / 100, "lon": 108.0} for i in range(4)]
    r = c.post("/api/v1/bookmarks/import", json={"items": items + items[:2]}, headers=WEB).json()
    assert (r["added"], r["duplicates"], r["over_limit"], len(r["items"])) == (4, 2, 0, 4)
    r = c.post("/api/v1/bookmarks/import", json={"items": items}, headers=WEB).json()
    assert (r["added"], r["duplicates"]) == (0, 4)
    monkeypatch.setattr(account_routes, "MAX_BOOKMARKS", 5)
    more = [{"label": f"Thêm {i}", "lat": 13 + i / 100, "lon": 108.0} for i in range(3)]
    r = c.post("/api/v1/bookmarks/import", json={"items": more}, headers=WEB).json()
    assert (r["added"], r["over_limit"], len(r["items"])) == (1, 2, 5)
    assert c.post("/api/v1/bookmarks", json=POINT, headers=WEB).status_code == 409


# ───────────────────────── cổng Admin ─────────────────────────
def test_gate_default_is_closed_in_production(monkeypatch):
    assert security.admin_gate() == "off"  # máy dev
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    assert security.admin_gate() == "required"
    for v, want in (("off", "off"), ("OFF ", "off"), ("required", "required"), ("mo", "required")):
        monkeypatch.setenv("VNFIRE_ADMIN_GATE", v)
        assert security.admin_gate() == want


def test_gate_required(app, monkeypatch):
    monkeypatch.setenv("VNFIRE_ADMIN_GATE", "required")
    guest, user, adm = client(app), signup(app, "thuong"), signin(app)
    for url in GATED:
        g, u = guest.get(url), user.get(url)
        assert (g.status_code, u.status_code) == (401, 403), url
        assert "yêu cầu tài khoản Admin" in g.json()["detail"] and "yêu cầu tài khoản Admin" in u.json()["detail"]
    assert guest.post("/api/v1/assets/intersect", json={}).status_code == 401
    assert guest.get("/api/v1/auth/config").json() == {"admin_gate": "required", "bookmarks_enabled": True, "registration_enabled": True}
    for url in ("/api/v4/reports/compare_kiemlam_nwp", "/api/v4/shared2/day?date=2026-10-15", "/api/v4/shared2/summary", "/api/v1/admin/users"):
        assert adm.get(url).status_code == 200, url


def test_public_pages_stay_open_when_gate_required(app, monkeypatch):
    monkeypatch.setenv("VNFIRE_ADMIN_GATE", "required")
    c = client(app)
    urls = ["/api/v4/eval/summary", "/api/v4/shared2/models", "/api/v4/shared2/grid", "/api/v4/shared2/live", "/api/v4/status", "/api/v4/limits",
            "/api/v4/lookup/meta", "/api/v4/lookup/events?limit=5", "/api/v1/smoke/samples", "/api/v1/auth/session"]
    assert {u: c.get(u).status_code for u in urls} == {u: 200 for u in urls}
    for u in ("/api/v4/forecast?lead=1", "/api/v4/forecast-005?lead=1&min_level=3", "/api/v4/pixels?lead=1&top=5", "/api/v4/hotspots?hours=24", "/api/v4/province-matrix", "/api/v4/province-summary?lead=1"):
        assert c.get(u).status_code not in (401, 403), u


def test_gate_off_opens_audit_pages_but_not_account_admin(app, monkeypatch):
    monkeypatch.setenv("VNFIRE_ADMIN_GATE", "off")
    c = client(app)
    for url in ("/api/v4/reports/compare_kiemlam_nwp", "/api/v4/shared2/day?date=2026-10-15", "/api/v4/shared2/summary"):
        assert c.get(url).status_code == 200, url
    assert c.get("/api/v1/admin/users").status_code == 401 and signup(app, "thuong").get("/api/v1/admin/users").status_code == 403


def test_admin_user_list_and_limits(app):
    signup(app, "hoa").post("/api/v1/bookmarks", json=POINT, headers=WEB)
    adm = signin(app)
    r = adm.get("/api/v1/admin/users")
    d = r.json()
    assert (d["total"], d["active"], d["admins"]) == (2, 2, 1)
    assert "hash" not in r.text and "$2b$" not in r.text and "token" not in r.text
    row = {u["username"]: u for u in d["items"]}
    assert row["hoa"]["bookmarks"] == 1 and row["hoa"]["role"] == "user"
    assert adm.patch(f"/api/v1/admin/users/{row[ADMIN[0]]['id']}", json={"is_active": False}, headers=WEB).status_code == 400
    assert adm.patch("/api/v1/admin/users/999", json={"is_active": False}, headers=WEB).status_code == 404
    assert adm.patch(f"/api/v1/admin/users/{row['hoa']['id']}", json={"is_active": False}).status_code == 403  # thiếu header CSRF


# ───────────────────────── độ bền ─────────────────────────
def test_data_survives_restart_and_each_write_is_persisted(app, env):
    saved = []

    def hook():
        # lúc lưu Volume phải không còn giao dịch dở dang và file đọc được
        assert not Path(str(env) + "-journal").exists() and not Path(str(env) + "-wal").exists()
        with sqlite3.connect(env) as c:
            saved.append(c.execute("select (select count(*) from users), (select count(*) from bookmarks)").fetchone())

    database.set_persist_hook(hook)
    c = signup(app, "ben")
    bid = c.post("/api/v1/bookmarks", json=POINT, headers=WEB).json()["id"]
    c.patch(f"/api/v1/bookmarks/{bid}", json={"note": "sửa"}, headers=WEB)
    assert saved == [(2, 0), (2, 1), (2, 1)]
    database.init_db()
    assert len(saved) == 3  # khởi động lại mà không có gì đổi thì không lưu thừa
    database.reset_engine_for_tests()  # container mới: engine và kết nối mới, cùng file
    database.init_db()
    c2 = signin(app, ("ben", PW))
    assert [b["note"] for b in c2.get("/api/v1/bookmarks").json()["items"]] == ["sửa"]
    with sqlite3.connect(env) as raw:
        assert raw.execute("pragma journal_mode").fetchone()[0] == "delete"


def test_failed_persist_does_not_break_request(app):
    database.set_persist_hook(lambda: (_ for _ in ()).throw(OSError("volume")))
    assert signup(app, "vanok").get("/api/v1/auth/me").status_code == 200


def test_concurrent_writes(app):
    c = signup(app, "songsong")
    ck = c.cookies[security.SESSION_COOKIE]
    codes = []

    def w(k: int) -> None:
        x = client(app)
        x.cookies.set(security.SESSION_COOKIE, ck)
        for i in range(5):
            codes.append(x.post("/api/v1/bookmarks", json={"label": f"{k}-{i}", "lat": 12, "lon": 108}, headers=WEB).status_code)

    ts = [threading.Thread(target=w, args=(k,)) for k in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert codes == [201] * 30 and len(c.get("/api/v1/bookmarks").json()["items"]) == 30


def test_legacy_dev_db_is_upgraded(tmp_path):
    p = tmp_path / "old.db"
    with sqlite3.connect(p) as c:
        c.executescript("""
        create table organizations(id integer primary key, name varchar, slug varchar, plan_tier varchar, created_at datetime);
        create table users(id integer primary key, org_id integer, email varchar not null, full_name varchar, password_hash varchar, role varchar,
                           api_key_hash varchar, api_key_prefix varchar, is_active boolean, created_at datetime);
        create unique index ix_users_email on users(email);
        insert into organizations values (1,'Demo','demo-forestry','enterprise','2026-11-19 00:00:00'),(2,'Thật','that','enterprise','2026-11-19 00:00:00');
        insert into users values (1,1,'demo@pyrosentinel.vn','x','h','org_admin',null,null,1,'2026-11-19 00:00:00'),
                                 (2,2,'an@that.vn','An','h','org_admin',null,null,1,'2026-11-19 00:00:00');
        """)
    database.reset_engine_for_tests(f"sqlite:///{p.as_posix()}")
    database.init_db()
    with database.get_session_factory()() as db:
        assert {(u.username, u.email, u.role) for u in db.scalars(select(User))} == {("user2", "an@that.vn", "user"), (ADMIN[0], "admin@vnfire.test", "admin")}
        assert db.scalar(select(Bookmark)) is None
