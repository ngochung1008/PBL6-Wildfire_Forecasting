"""Kiểm thử API Tra cứu vụ cháy (v6, Chặng D) trên dữ liệu precompute ở data/v4/lookup/.

Bỏ qua nếu chưa có meta.json. Chạy: pytest tests/unit/test_lookup_routes.py -q
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.api.routers import lookup_routes as R

pytestmark = pytest.mark.skipif(not (R.LOOKUP / "meta.json").is_file(), reason="chưa có data/v4/lookup/meta.json")


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = FastAPI()
    app.include_router(R.router)
    app.dependency_overrides[R.v4_access] = lambda: None
    return TestClient(app)


def test_meta(client: TestClient) -> None:
    r = client.get("/api/v4/lookup/meta")
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["t_start"] <= "2013-01-01" and m["t_end"] >= "2026-12-01"
    assert {"v42", "v50"} <= {x["key"] for x in m["models"]}
    assert "Không có hindcast trước năm 2012" in m["note"]


def test_events_and_hidden_links(client: TestClient) -> None:
    r = client.get("/api/v4/lookup/events", params={"kind": "press", "tier": "all", "limit": 400})
    assert r.status_code == 200, r.text
    ev = r.json()["items"]
    assert len(ev) > 100
    bad = [e for e in ev if e.get("event_id") == "EV_2024_PHU_QUOC"]
    for e in bad:  # link chung bị ẩn, có ghi chú, không thuộc nhóm A
        assert not (e.get("source") or {}).get("url") and e["tier"] == "B"


def test_tiers(client: TestClient) -> None:
    """25/12/2026: mặc định (không truyền tier) chỉ trả nhóm A; nhóm C có cảnh báo ngày đăng báo / tâm tỉnh."""
    d = client.get("/api/v4/lookup/events", params={"limit": 400}).json()
    assert d["tier"] == "A" and d["total"] == d["tier_counts"]["A"] and {e["tier"] for e in d["items"]} == {"A"}
    for e in d["items"]:
        assert e["source"]["status"] == "link_ok" and e["date_precision"] == "day"
    g = client.get("/api/v4/lookup/events", params={"kind": "satellite_gfa", "limit": 5}).json()
    assert g["tier"] == "GFA" and all(e["kind"] == "satellite_gfa" for e in g["items"])
    c = client.get("/api/v4/lookup/events", params={"tier": "C", "limit": 400}).json()["items"]
    assert c and all(e["origin"].startswith("gnews") for e in c)
    assert any(e["date_basis"] == "pub_date" and "Ngày đăng báo" in e["date_note"] for e in c)
    assert any((e["geo_note"] or "").startswith("Vị trí: tâm tỉnh") for e in c if e["geo_level"] == "province")
    ids = {e["event_id"] for e in c}
    assert not ids & {"GN_8c37a0f04e", "GN_cc982a37a9", "GN_16be67534e", "GN_dee614bbfd"}  # trùng / bị loại khi sửa tay
    assert all(e["review_status"] != "accepted" for e in d["items"] + c)  # chưa vụ nào duyệt tay
    # vụ sau ngày cuối có dữ liệu vệ tinh: "ngoài dữ liệu", không phải "bỏ sót"
    last = R._sat_last()
    for e in d["items"] + c:
        if last is not None and e["fire_date"] > str(last.date()):
            assert e["sat_status"] == "no_data" and e["sat_detected"] is None
        if e["sat_status"] == "missed":
            assert e["sat_detected"] is False


def test_curated_records(client: TestClient) -> None:
    ns = client.get("/api/v4/lookup/query", params={"event_id": "gap_24"}).json()
    assert ns["event"]["tier"] == "A" and ns["event"]["fire_date"] == "2026-04-03" and ns["event"]["added_after_freeze"]
    assert ns["event"]["geo_level"] == "commune" and "alt_dates" not in ns
    old = client.get("/api/v4/lookup/query", params={"event_id": "GN_8c37a0f04e"}).json()  # tin trùng → vụ gốc
    assert old["event"]["event_id"] == "gap_24" and old["redirected_from"] == "GN_8c37a0f04e"
    nt = client.get("/api/v4/lookup/query", params={"event_id": "gap_25"}).json()["event"]
    assert nt["tier"] == "B" and "estimated_date" in nt["flags"] and nt["date_basis"] == "estimated"
    assert client.get("/api/v4/lookup/query", params={"event_id": "GN_cc982a37a9"}).status_code == 404
    c = client.get("/api/v4/lookup/events", params={"tier": "C", "q": "ha tinh"}).json()["items"]
    q = client.get("/api/v4/lookup/query", params={"event_id": c[0]["event_id"]}).json()
    rows = q["alt_dates"]["rows"]
    assert [r["offset"] for r in rows] == [-3, -2, -1, 0] and rows[-1]["date"] == q["date"]


def test_query_event_and_free_point(client: TestClient) -> None:
    ev = client.get("/api/v4/lookup/events", params={"q": "gap_05", "kind": "all"}).json()["items"]
    eid = ev[0]["event_id"] if ev else "gap_05"
    r = client.get("/api/v4/lookup/query", params={"event_id": eid})
    assert r.status_code == 200, r.text
    q = r.json()
    assert q["available"] and q["baseline"]["best3x3_median_pct"] == 7.4
    # điểm tự do, không có tin báo
    r2 = client.get("/api/v4/lookup/query", params={"date": "2013-11-20", "lat": 11.95, "lon": 108.45})
    assert r2.status_code == 200, r2.text
    j2 = r2.json()
    assert j2["available"] and (j2.get("events_near") or "Chưa có tin báo trong catalog nội bộ" in j2.get("press_note", ""))
    # ngày trước khi có hindcast
    r3 = client.get("/api/v4/lookup/query", params={"date": "2011-06-01", "lat": 11.95, "lon": 108.45})
    assert r3.status_code == 200 and not r3.json()["available"]
    assert "Không có hindcast trước năm 2012" in r3.json()["unavailable_reason"]


def test_matrix_finite() -> None:
    meta = json.loads((R.LOOKUP / "meta.json").read_text(encoding="utf-8"))
    for m in meta["models"]:
        a = np.load(R.LOOKUP / f"p_{m}_l1.npy", mmap_mode="r")
        assert a.shape == (meta["n_days"], meta["n_cells"])
        assert np.isfinite(np.asarray(a[-5:], dtype=np.float32)).all()
