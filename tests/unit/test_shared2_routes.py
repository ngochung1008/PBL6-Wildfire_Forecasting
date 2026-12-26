"""Bộ chuyển đổi mô hình: kho 79 ngày, số tổng hợp và đầu nối bản tin hằng ngày của shared2.

Chạy: pytest tests/unit/test_shared2_routes.py -q
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.api.core.security import v4_access
from services.api.routers import shared2_routes as R
from services.api.services import shared2_store as S
from vnfire.config import today_vn

pytestmark = pytest.mark.skipif(not (S.PACK_DIR / "predictions_79d.npz").is_file(), reason="chưa có reports/shared2/")
BASE = "/api/v4/shared2"


@pytest.fixture(autouse=True)
def no_daily_file(monkeypatch, tmp_path):
    """Mặc định: chưa có bản tin shared2 (không phụ thuộc máy đang chạy)."""
    monkeypatch.setenv("VNFIRE_SHARED2_DAILY", str(tmp_path / "none.json"))


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = FastAPI()
    app.include_router(R.router)
    app.dependency_overrides[v4_access] = lambda: None
    return TestClient(app)


def test_day_shape_and_consistency(client):
    n = client.get(f"{BASE}/grid").json()["n"]
    assert n == 2793
    for model in ("v5U", "X5s", "v50"):
        for w, k in S.WINDOWS.items():
            d = client.get(f"{BASE}/day", params={"date": "2026-10-15", "window": w, "model": model}).json()
            assert len(d["p"]) == len(d["rank"]) == len(d["level"]) == n
            assert sorted(d["rank"]) == list(range(1, n + 1)) and len(d["target_dates"]) == k
            p, r, lv = np.array(d["p"]), np.array(d["rank"]), np.array(d["level"])
            assert (np.diff(p[np.argsort(r)]) <= 0).all()
            assert (lv >= 3).sum() == d["alerts"] == (r <= d["alerts"]).sum() == d["scores"][model]["alerts"]
            assert d["label"] == ("L0" if model == "v50" else "LU")
            assert d["converted"] == (model == "v50" and k > 1)


def test_dates_outside_archive_are_clean_errors(client):
    def code(day, w="24h"):
        r = client.get(f"{BASE}/day", params={"date": day, "window": w})
        return r.status_code, r.json()["detail"]

    for d in ("2026-09-22", "2026-12-11", "2026-12-26", "2025-10-15"):
        c, msg = code(d)
        assert c == 404 and "23/09/2026 đến 10/12/2026" in msg
    assert client.get(f"{BASE}/day", params={"date": "2026-12-10"}).status_code == 200
    assert code("2026-12-10", "48h")[0] == 404 and "09/12/2026" in code("2026-12-10", "48h")[1]
    assert code("2026-12-09", "72h")[0] == 404 and "08/12/2026" in code("2026-12-09", "72h")[1]
    assert code("2026-13-40")[0] == 400
    assert client.get(f"{BASE}/day", params={"date": "abc"}).status_code == 422
    assert client.get(f"{BASE}/day", params={"date": "2026-10-15", "window": "96h"}).status_code == 422
    assert client.get(f"{BASE}/day", params={"date": "2026-10-15", "model": "OR"}).status_code == 422


def test_snpp_days(client):
    f = lambda d, w="24h": client.get(f"{BASE}/day", params={"date": d, "window": w}).json()["snpp_lost_days"]
    assert f("2026-10-15") == [] and f("2026-11-02") == []
    assert f("2026-11-20") == ["2026-11-20"]
    assert f("2026-11-02", "48h") == ["2026-11-03"]
    lost = [d for d in S.pack()["dates"].tolist() if f(d)]
    assert len(lost) == 38 and lost[0] == "2026-11-03"


def test_days_add_up_to_published_numbers():
    """Cộng điểm số từng ngày của API phải ra đúng bảng 79 ngày trong summary.json."""
    s, dates = S.summary(), S.pack()["dates"].tolist()
    for w, k in S.WINDOWS.items():
        days = [S.archive_day("v5U", d, w) for d in dates[: 79 - k + 1]]
        assert len(days) == s["period"]["days"][w]
        for m, ladder_key in (("v5U", "v5U"), ("X5s", "x5s"), ("v50", "v50")):
            sets = s["union"][w]["X5s" if m == "X5s" else "v5U"]
            for lab in ("L0", "LU"):
                pos = sum(len(d["truth"][lab]) for d in days)
                hits, alerts = sum(d["scores"][m][lab]["hits"] for d in days), sum(d["scores"][m]["alerts"] for d in days)
                ref = next(x for x in sets[lab]["sets"] if x["key"] == ("B" if m == "v50" else "A"))
                assert hits / pos == pytest.approx(ref["R"], abs=2e-6) and hits / alerts == pytest.approx(ref["P"], abs=2e-6)
                assert alerts / len(days) == pytest.approx(ref["cells_day"], abs=2e-6)
                k143 = sum(d["scores"][m][lab]["hits_k"] for d in days) / pos
                assert k143 == pytest.approx(next(x for x in sets[lab]["fixedK"] if x["K"] == 143)["R_B" if m == "v50" else "R_A"], abs=2e-6)


def test_summary_headline_numbers(client):
    s = client.get(f"{BASE}/summary").json()
    assert s["verified"]["md_rows_matched"] >= 200
    ap = {r["key"]: r["ap"] for r in s["ladder79"]}
    want = {"core": (0.183, 0.222), "v50": (0.205, 0.250), "L2": (0.242, 0.294), "v5U": (0.283, 0.342), "x5s": (0.286, 0.350), "u1": (0.284, 0.343)}
    for key, (l0, lu) in want.items():  # COMPARE_SHARED2.md, bảng PR-AUC cộng dồn 24h
        assert round(ap[key]["L0"]["24h"], 3) == l0 and round(ap[key]["LU"]["24h"], 3) == lu
    assert (s["snpp"]["groups"]["con"]["days"], s["snpp"]["groups"]["mat"]["days"]) == (41, 38)
    or143 = next(x for x in s["union"]["24h"]["X5s"]["L0"]["fixedK"] if x["K"] == 143)["OR"]
    assert round(100 * or143["est"], 1) == -2.2 and or143["ci"][1] < 0  # UNION_STUDY.md
    assert s["period"]["days"] == {"24h": 79, "48h": 78, "72h": 77}


def test_pack_uses_the_same_grid():
    from vnfire.grid import load_grid

    ids = "\n".join(load_grid()["grid_id"].astype(str))
    assert hashlib.sha256(ids.encode()).hexdigest() == S.summary()["grid_sha256"]


# ───────── đầu nối bản tin hằng ngày ─────────
def bulletin(as_of: date, **over) -> dict:
    p = np.linspace(0.9, 0.0, 2793).tolist()
    return {"schema": "shared2_daily.v1", "as_of": str(as_of), "issued_at_vn": f"{as_of}T18:40+07:00", "grid_sha256": S.summary()["grid_sha256"],
            "models": {"v5U": {w: p for w in S.WINDOWS}}, **over}


def put(monkeypatch, path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    monkeypatch.setenv("VNFIRE_SHARED2_DAILY", str(path))


def test_live_without_file_is_stale(client):
    r = client.get(f"{BASE}/live", params={"model": "v5U", "window": "24h"})
    j = r.json()
    assert r.status_code == 200 and j["status"] == "stale_data" and j["last_date"] == "2026-12-10" and j["fallback"] == "v50"
    assert j["forecast"] is None and all(x in j["reason"] for x in ("12_", "13_", "14_", "18_", "28_"))
    m = {x["key"]: x for x in client.get(f"{BASE}/models").json()["models"]}
    assert m["v5U"]["live"]["status"] == m["X5s"]["live"]["status"] == "stale_data"
    assert (m["v5U"]["label"], m["v50"]["label"], m["v5U"]["fold"]) == ("LU", "L0", "F5")
    assert (m["v5U"]["option"], m["X5s"]["option"], m["v50"]["option"]) == (1, 1, 2)


def test_live_old_file_never_becomes_today(client, monkeypatch, tmp_path):
    for i, d in enumerate((date(2026, 12, 9), date(2026, 12, 10), today_vn() - timedelta(days=2))):
        put(monkeypatch, tmp_path / f"old{i}.json", bulletin(d))
        j = client.get(f"{BASE}/live").json()
        assert j["status"] == "stale_data" and j["forecast"] is None and j["last_date"] >= "2026-12-10", d


def test_live_same_as_of_as_v50_is_not_stale(monkeypatch, tmp_path):
    """v5.0 phát hành 18:30 hằng ngày: bản tin as_of 25/12 là bản hiện hành từ tối 25/12 đến hết 26/12 (giờ VN)."""
    put(monkeypatch, tmp_path / "d.json", bulletin(date(2026, 12, 25)))
    for today, want in ((date(2026, 12, 25), "ready"), (date(2026, 12, 26), "ready"), (date(2026, 12, 27), "stale_data")):
        j = S.live_day("v5U", "24h", today)
        assert j["status"] == want, today
        assert (j["forecast"] or {}).get("date") == ("2026-12-26" if want == "ready" else None)


def test_live_fresh_file_is_served(client, monkeypatch, tmp_path):
    y = today_vn() - timedelta(days=1)
    put(monkeypatch, tmp_path / "ok.json", bulletin(y))
    j = client.get(f"{BASE}/live", params={"window": "48h"}).json()
    f = j["forecast"]
    assert j["status"] == "ready" and f["date"] == str(today_vn()) and len(f["target_dates"]) == 2 and f["truth"] is None
    assert f["alerts"] == sum(x >= 3 for x in f["level"]) > 0
    assert client.get(f"{BASE}/live", params={"model": "X5s"}).json()["status"] == "stale_data"  # file chỉ có v5U
    # cùng nội dung ở dạng .npz
    b = bulletin(y)
    np.savez(tmp_path / "ok.npz", as_of=b["as_of"], grid_sha256=b["grid_sha256"], **{f"p_v5U_{w}": np.array(v) for w, v in b["models"]["v5U"].items()})
    monkeypatch.setenv("VNFIRE_SHARED2_DAILY", str(tmp_path / "ok.npz"))
    g = client.get(f"{BASE}/live", params={"window": "48h"}).json()["forecast"]
    assert g["p"] == f["p"] and g["rank"] == f["rank"]


def test_live_bad_files_are_rejected(client, monkeypatch, tmp_path):
    y = today_vn() - timedelta(days=1)
    good = bulletin(y)
    short = {"v5U": {w: [0.1] * 10 for w in S.WINDOWS}}
    above1 = {"v5U": {w: [1.5] * 2793 for w in S.WINDOWS}}
    bad = [{**good, "grid_sha256": "x"}, {**good, "models": short}, {**good, "models": above1}, {**good, "models": {}}, {**good, "as_of": "hôm nay"},
           {**good, "schema": "khác"}, {**good, "models": {"v5U": {"24h": good["models"]["v5U"]["24h"]}}}, bulletin(today_vn() + timedelta(days=1)), [1]]
    for i, b in enumerate(bad):
        put(monkeypatch, tmp_path / f"bad{i}.json", b)
        j = client.get(f"{BASE}/live").json()
        assert j["status"] == "invalid_file" and j["forecast"] is None, i
    for name in ("cut.json", "cut.npz"):
        (tmp_path / name).write_text("{hỏng", encoding="utf-8")
        monkeypatch.setenv("VNFIRE_SHARED2_DAILY", str(tmp_path / name))
        assert client.get(f"{BASE}/live").json()["status"] == "invalid_file"
