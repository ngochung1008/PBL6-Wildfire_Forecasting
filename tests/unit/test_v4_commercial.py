"""Tests for the 0.05° product, portable calibrators, commercial switches (Open-Meteo key, OSM provinces, API auth)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest


def test_portable_isotonic_matches_sklearn(tmp_path):
    from sklearn.isotonic import IsotonicRegression

    from vnfire.models.forecaster import export_calibrators, load_calibrators

    rng = np.random.default_rng(0)
    p = rng.random(5000)
    y = (rng.random(5000) < p ** 2).astype(int)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    export_calibrators({"fire_core": {1: iso, 7: iso}}, tmp_path)
    cal = load_calibrators(tmp_path)
    grid = np.linspace(-0.2, 1.2, 4001)  # includes out-of-range values (clip)
    assert np.array_equal(cal["fire_core"][7].predict(grid), iso.predict(grid))


def test_open_meteo_commercial_switch(monkeypatch):
    from vnfire.config import open_meteo

    monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
    assert open_meteo("https://api.open-meteo.com/v1/forecast", {"a": 1}) == ("https://api.open-meteo.com/v1/forecast", {"a": 1})
    monkeypatch.setenv("OPEN_METEO_API_KEY", "k")
    url, params = open_meteo("https://previous-runs-api.open-meteo.com/v1/forecast", {"a": 1})
    assert url == "https://customer-previous-runs-api.open-meteo.com/v1/forecast" and params == {"a": 1, "apikey": "k"}


def test_osm_province_names_map_to_system_spelling():
    from vnfire.admin2025 import NEW_TO_OLD
    from vnfire.ingest.admin_osm import _key, clean_name

    assert clean_name("Thành phố Hồ Chí Minh") == "Hồ Chí Minh"
    assert clean_name("Tỉnh Thanh Hóa") == "Thanh Hóa"
    canon = {_key(n): n for n in NEW_TO_OLD}
    assert canon[_key("Thanh Hoá")] == "Thanh Hóa"  # accent placement variant
    assert canon[_key(clean_name("Tỉnh Đắk Lắk"))] == "Đắk Lắk"
    assert len(NEW_TO_OLD) == 34


def _toy_sub_map(n_cells: int) -> tuple[pd.DataFrame, dict]:
    sub = np.arange(4 * n_cells)
    g = np.tile([0.6, 0.3, 0.2, 0.05], n_cells).astype(np.float32)
    m = pd.DataFrame({"sub": sub, "cell_idx": sub // 4, "lat": 10.0 + sub * 0.05, "lon": 105.0, "S": g, "g": g,
                      "sub_id": [f"VN_005_{i}" for i in sub]})
    return m, {"thresholds": {"1": 0.01, "7": 0.02, "90": 0.03}}


def test_forecast_005_is_parent_times_g_with_nearest_lead_threshold():
    from vnfire.models.grid005 import forecast_005

    m, meta = _toy_sub_map(3)
    cells = pd.DataFrame({"cell_idx": np.repeat(np.arange(3), 2), "lead": np.tile([1, 60], 3),
                          "p_fire": np.array([0.1, 0.2, 0.05, 0.0, 0.3, 0.1], dtype=np.float32)})
    out = forecast_005(cells, m, meta)
    assert len(out) == 4 * len(cells)
    r = out[(out["cell_idx"] == 2) & (out["lead"] == 1)].sort_values("sub")
    assert np.allclose(r["p_fire"], 0.3 * np.array([0.6, 0.3, 0.2, 0.05]), atol=1e-6)
    assert np.allclose(out.loc[out["lead"] == 60, "threshold"], 0.03)  # nearest evaluated lead (90)
    assert np.allclose(out.loc[out["lead"] == 1, "threshold"], 0.01)
    assert ((out["p_fire"] >= out["threshold"]) == (out["alert"] == 1)).all()
    assert out["risk_level"].between(1, 5).all()


def test_subcell_geometry_quadrants():
    """Each 0.10° cell splits into 4 sub-cells whose centres are the cell centre ± 0.025°."""
    from vnfire.config import V4_STATIC
    from vnfire.models.grid005 import pixel_table

    if not (V4_STATIC / "pixels_1km.parquet").is_file() or not (V4_STATIC / "pixel_q_1km.parquet").is_file():
        pytest.skip("static 1 km tables not present")
    px = pixel_table()
    one = px[px["cell_idx"] == px["cell_idx"].iloc[0]]
    assert one["sub"].nunique() == 4 and one.groupby("sub").size().eq(25).all()
    c = one.groupby("sub")[["lat", "lon", "sub_lat", "sub_lon"]].mean()
    assert np.allclose(c["lat"], c["sub_lat"], atol=1e-3) and np.allclose(c["lon"], c["sub_lon"], atol=1e-3)


def test_v4_api_auth_switch(monkeypatch):
    from fastapi import HTTPException

    from services.api.core import security

    monkeypatch.setenv("VNFIRE_API_AUTH", "open")
    assert security.v4_access(credentials=None, x_api_key=None, db=None) is None
    monkeypatch.setenv("VNFIRE_API_AUTH", "required")
    with pytest.raises(HTTPException) as e:
        security.v4_access(credentials=None, x_api_key=None, db=None)
    assert e.value.status_code == 401


def test_sync_quota_parsing(monkeypatch):
    import subprocess

    from vnfire.ops import sync_local

    payload = {"metered_cost": "27.7", "billed_cost": "0", "adjustments": {"credits": "-21.31"},
               "metered_cost_breakdown": {"deployed_apps": "0.71", "ephemeral_apps": "20.6"}}

    class R:
        returncode, stdout, stderr = 0, json.dumps(payload), ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    q = sync_local.check_quota(30.0)
    assert q["credits_left_usd_est"] == pytest.approx(8.69) and q["month_billed_usd"] == 0.0


def test_hotspots_recent_window_and_forecast_link(tmp_path, monkeypatch):
    from vnfire.ops import hotspots as h

    now = pd.Timestamp("2026-12-21 18:00")
    monkeypatch.setattr(h, "now_vn", lambda: now.to_pydatetime())
    viirs = pd.DataFrame({
        "latitude": [12.0, 12.1, 20.0], "longitude": [108.0, 108.1, 104.0],
        "vn_datetime": pd.to_datetime(["2026-12-21 13:30", "2026-12-20 01:30", "2026-12-10 13:30"]),
        "satellite": ["N20", "N21", "N20"], "confidence": ["n", "h", "n"], "frp": [5.0, 9.0, 3.0],
        "daynight": ["D", "N", "D"], "fire_class": ["forest", "agro", "forest"], "cell_idx": [5, 7, 9],
    })
    viirs.to_parquet(tmp_path / "v.parquet")
    pred = tmp_path / "pred"
    (pred / "2026-12-20").mkdir(parents=True)
    pd.DataFrame({"cell_idx": [5, 7], "lead": [1, 1], "p_fire": [0.3, 0.01], "alert": [True, False],
                  "risk_level": [3, 1]}).to_parquet(pred / "2026-12-20" / "cells.parquet")
    monkeypatch.setattr(h, "VIIRS_NRT", tmp_path / "v.parquet")
    monkeypatch.setattr(h, "MODIS_NRT", tmp_path / "missing.parquet")
    monkeypatch.setattr(h, "V4_PRED", pred)
    monkeypatch.setattr(h, "_attach_place", lambda d: d.assign(grid_id="g", province="p"))
    df = h.build_recent(72)
    assert len(df) == 2  # điểm 10/12 nằm ngoài cửa sổ 72 giờ
    first = df.iloc[0]  # mới nhất trước
    assert first["cell_idx"] == 5 and bool(first["forecast_alert"]) and first["forecast_level"] == 3
    assert df.iloc[1]["forecast_level"] == -1  # cháy ngày 20/12 cần bản tin 19/12 -> không có


def test_hindcast_route_limits_lead_to_product_range():
    from fastapi import HTTPException

    from services.api.routers import v4_routes

    with pytest.raises(HTTPException) as e:
        v4_routes.hindcast(as_of="2026-07-31", target="2026-10-01", top=30)
    assert e.value.status_code == 400 and "7" in e.value.detail
