"""Unit tests for the v4 pipeline: time zone, calendar, fire-danger indices, label rules, live weather windows and
the as-of no-leakage guarantee.  Run:  python -m pytest tests/unit/test_v4_core.py -q
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest


# ----------------------------------------------------------------------------- calendar (Hồ Ngọc Đức, UTC+7)
@pytest.mark.parametrize(
    "lunar_year, expected",
    [(2007, date(2007, 2, 17)), (2020, date(2020, 1, 25)), (2023, date(2023, 1, 22)), (2024, date(2024, 2, 10)),
     (2025, date(2025, 1, 29)), (2026, date(2026, 2, 17)), (2027, date(2027, 2, 6))],
)
def test_tet_dates(lunar_year, expected):
    from vnfire.calendar_vn import tet_date

    assert tet_date(lunar_year) == expected


def test_lunar_conversion_and_features():
    from vnfire.calendar_vn import calendar_features, solar_to_lunar

    d, m, *_ = solar_to_lunar(date(2026, 10, 1))
    assert (d, m) == (21, 8)
    cf = calendar_features(pd.DatetimeIndex(["2026-02-17", "2026-09-02", "2026-04-05"])).reset_index(drop=True)
    assert cf.loc[0, "days_from_tet"] == 0
    assert cf.loc[1, "is_public_holiday"] == 1  # Quốc khánh 2/9
    assert cf.loc[2, "thanh_minh_term"] == 1  # Tiết Thanh minh (sun longitude 15–30°)


# ----------------------------------------------------------------------------- fire danger
def test_fwi_van_wagner_reference_day():
    """Van Wagner & Pickett (1985) standard test row: T=17, RH=42, W=25, rain=0, April, defaults 85/6/15."""
    from vnfire.features.fwi import run_fwi

    one = lambda v: np.array([[v]], dtype=np.float32)  # noqa: E731
    out, _ = run_fwi(one(17.0), one(42.0), one(25.0), one(0.0), np.array([4]), np.array([45.98]))
    got = {k: float(out[k][0, 0]) for k in ("ffmc", "dmc", "dc", "isi", "bui", "fwi")}
    ref = {"ffmc": 87.69, "dmc": 8.55, "dc": 19.01, "isi": 10.85, "bui": 8.49, "fwi": 10.10}
    for k, v in ref.items():
        assert got[k] == pytest.approx(v, abs=0.06), k


def test_nesterov_accumulates_and_resets():
    from vnfire.features.fwi import nesterov_class, run_nesterov

    T = np.full((4, 1), 30.0, dtype=np.float32)
    d = np.full((4, 1), 10.0, dtype=np.float32)
    rain = np.array([[0.0], [0.0], [6.0], [0.0]], dtype=np.float32)
    P, _ = run_nesterov(T, d, rain)
    assert P[1, 0] == pytest.approx(2 * 300.0)
    assert P[2, 0] == 0.0  # >= 5 mm resets (VN Kiểm lâm rule)
    assert P[3, 0] == pytest.approx(300.0)
    assert nesterov_class(np.array([500.0, 2000.0, 4000.0, 8000.0, 20000.0])).tolist() == [1, 2, 3, 4, 5]


# ----------------------------------------------------------------------------- FIRMS time + label rules
def test_firms_utc_to_vietnam_date():
    from vnfire.ingest.firms import to_vn_datetime

    out = to_vn_datetime(pd.Series(["2024-03-01", "2024-03-01"]), pd.Series([1830, 545]))
    assert str(out.iloc[0]) == "2024-03-02 01:30:00"  # S-NPP night pass belongs to the next VN day
    assert str(out.iloc[1]) == "2024-03-01 12:45:00"


def test_label_sensor_fallback_and_gaps(tmp_path):
    from vnfire.ingest.firms import rasterize_labels

    dates = pd.date_range("2024-01-01", periods=4)
    rows = []
    # day0: S-NPP fire; day1: S-NPP outage, NOAA-20 fire; day2: nothing from any sensor; day3: both see a fire
    rows += [("N", "2024-01-01", 0)]
    rows += [("N20", "2024-01-02", 1)]
    rows += [("N", "2024-01-04", 2), ("N20", "2024-01-04", 2)]
    pts = pd.DataFrame({
        "satellite": [r[0] for r in rows], "vn_date": pd.to_datetime([r[1] for r in rows]),
        "cell_idx": [r[2] for r in rows], "fire_class": pd.Categorical(["forest"] * len(rows)), "frp": 5.0,
    })
    rasterize_labels(dates, 3, pts, label_dir=tmp_path, modis=None)
    ff = np.load(tmp_path / "fire_forest.npy")
    valid = np.load(tmp_path / "label_valid.npy")
    sensor = np.load(tmp_path / "label_sensor.npy")
    assert ff[:, 0].tolist() == [1, 0, 0, 0]
    assert ff[1, 1] == 1  # NOAA-20 substitutes on the S-NPP outage day
    assert ff[3, 2] == 1  # no double counting when both sensors see it
    assert valid.tolist() == [True, True, False, True]  # a no-data day is not a "no fire" day
    assert sensor.tolist() == [1, 2, 0, 1]


# ----------------------------------------------------------------------------- live weather windows
def test_openmeteo_hourly_windows_match_cube_definitions():
    from vnfire.ingest.openmeteo_live import hourly_to_base

    idx = pd.date_range("2026-12-01 00:00", "2026-12-03 23:00", freq="h")
    one = lambda v: pd.DataFrame({0: np.full(len(idx), v, dtype=float)}, index=idx)  # noqa: E731
    H = {
        "temperature_2m": pd.DataFrame({0: idx.hour.astype(float)}, index=idx),  # T = local hour -> checks 07/13/16h
        "dew_point_2m": one(5.0), "wind_speed_10m": one(10.0), "precipitation": one(1.0),
        "shortwave_radiation": one(100.0), "soil_moisture_0_to_1cm": one(0.2), "soil_moisture_1_to_3cm": one(0.3),
        "soil_moisture_3_to_9cm": one(0.4),
    }
    dates, b = hourly_to_base(H)
    assert list(dates.strftime("%Y-%m-%d")) == ["2026-12-02", "2026-12-03"]
    assert b["t13"][0, 0] == 13 and b["t16"][0, 0] == 16 and b["t07"][0, 0] == 7
    assert b["rain_7to7"][0, 0] == 24  # 07h (D-1) -> 07h (D)
    assert b["rain_7to13"][0, 0] == 6 and b["rain_7to16"][0, 0] == 9
    assert b["srad"][0, 0] == pytest.approx(9 * 100 * 3600 / 1e6)
    assert b["swvl1"][0, 0] == pytest.approx((0.2 + 2 * 0.3 + 4 * 0.4) / 7)


# ----------------------------------------------------------------------------- as-of guarantee
def _tiny_store(tmp_path, n_days=200, n_cells=4):
    rng = np.random.default_rng(0)
    names = ["t13", "dry_days", "ff_7d", "ff_30d", "fwi", "nb1_ff_7d"]  # includes the inputs of the v4.1 derived features
    for n in names:
        np.save(tmp_path / f"{n}.npy", rng.random((n_days, n_cells)).astype(np.float32))
    (tmp_path / "clim").mkdir()
    (tmp_path / "clim_loyo").mkdir()
    for c in ("clim_ff", "clim_ff_nb1", "clim_fwi", "clim_rain_dayfrac"):
        np.save(tmp_path / "clim" / f"{c}.npy", rng.random((366, n_cells)).astype(np.float32))
        np.save(tmp_path / "clim_loyo" / f"{c}.npy", rng.random((12, 366, n_cells)).astype(np.float32))
    dates = pd.date_range("2025-01-01", periods=n_days)
    np.save(tmp_path / "dates.npy", dates.values.astype("datetime64[D]"))
    np.save(tmp_path / "y_fire.npy", (rng.random((n_days, n_cells)) < 0.1).astype(np.int8))
    np.save(tmp_path / "y_rain.npy", (rng.random((n_days, n_cells)) < 0.4).astype(np.int8))
    np.save(tmp_path / "label_valid.npy", np.ones(n_days, dtype=bool))
    (tmp_path / "meta.json").write_text(json.dumps({"state_features": names, "clim_features": ["clim_ff", "clim_ff_nb1", "clim_fwi", "clim_rain_dayfrac"]}))
    from vnfire.features.samples import FeatureStore

    return FeatureStore(feat_dir=tmp_path)


def test_no_future_information_in_features(tmp_path):
    """Hiding every day after the as-of date must not change a single feature value (any lead 1..90)."""
    store = _tiny_store(tmp_path)
    t0 = 120
    cells = np.arange(store.n_cells)
    for lead in (1, 7, 30, 90):
        full = store.make_X(np.full(len(cells), t0), cells, np.full(len(cells), lead), use_loyo=False)
        saved = store.F
        store.F = {k: v[: t0 + 1].copy() for k, v in saved.items()}
        try:
            hidden = store.make_X(np.full(len(cells), t0), cells, np.full(len(cells), lead), use_loyo=False)
        finally:
            store.F = saved
        np.testing.assert_array_equal(full, hidden)


def test_feature_layout_is_stable(tmp_path):
    store = _tiny_store(tmp_path)
    names = store.feature_names()
    X = store.make_X(np.array([50]), np.array([0]), np.array([3]))
    assert X.shape[1] == len(names)
    assert "lead_days" in names and X[0, names.index("lead_days")] == 3
    from vnfire.features.samples import DERIVED_FEATURES

    assert store.derived_ok and all(d in names for d in DERIVED_FEATURES)
    assert np.isfinite(X).all()
    assert len(store.feature_names(with_nwp=True)) == len(names) + 7


def test_forecaster_routes_by_lead(tmp_path):
    """v4.1: fire_core is served by a short-range booster (lead <= 14) and a long-range booster (lead > 14)."""
    import joblib
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    from vnfire.models.forecaster import Forecaster

    rng = np.random.default_rng(1)
    names = ["a", "b"]
    X = rng.random((400, 2)).astype(np.float32)
    y_s = (X[:, 0] > 0.5).astype(int)  # short model depends on column a
    y_l = (X[:, 1] > 0.5).astype(int)  # long model depends on column b
    p = dict(objective="binary", verbose=-1, num_leaves=4, min_data_in_leaf=5)
    for nm, y in (("fire_core_s", y_s), ("fire_core_l", y_l)):
        lgb.train(p, lgb.Dataset(X, y, feature_name=names), 20).save_model(str(tmp_path / f"{nm}.txt"))
    ident = IsotonicRegression(out_of_bounds="clip").fit([0, 1], [0, 1])
    joblib.dump({"fire_core": {1: ident, 30: ident}}, tmp_path / "calibrators.joblib")
    meta = {"feature_names": {"fire_core": names, "fire_core_s": names, "fire_core_l": names},
            "thresholds": {"fire_core": {"1": 0.5, "30": 0.5}},
            "routes": {"fire_core": [[14, "fire_core_s"], [90, "fire_core_l"]]}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    fc = Forecaster(tmp_path)
    assert fc.has("fire_core") and fc.booster_for("fire_core", 14) == "fire_core_s" and fc.booster_for("fire_core", 15) == "fire_core_l"
    probe = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    short = fc.predict("fire_core", probe, 1)
    long_ = fc.predict("fire_core", probe, 30)
    assert short[0] > short[1] and long_[1] > long_[0]
    mixed = fc.predict("fire_core", probe, np.array([1, 30]))
    np.testing.assert_allclose(mixed, [short[0], long_[1]])


def test_release_keeps_better_model_on_validation(tmp_path):
    """Per model, the release that scores better on the validation year is served (test data never used)."""
    import joblib

    from vnfire.models.release import select_against_prev

    new, prev = tmp_path / "v4", tmp_path / "v4_0"
    for d in (new, prev):
        d.mkdir()
    rep = lambda v: {"1": {"pr_auc": v}, "7": {"pr_auc": v}}  # noqa: E731
    (new / "fire_core_s.txt").write_text("new-short")
    (new / "fire_core_l.txt").write_text("new-long")
    (new / "fire_nwp.txt").write_text("new-nwp")
    (prev / "fire_core.txt").write_text("old-core")
    (prev / "fire_nwp.txt").write_text("old-nwp")
    joblib.dump({"fire_core": "cal-new-core", "fire_nwp": "cal-new-nwp"}, new / "calibrators.joblib")
    joblib.dump({"fire_core": "cal-old-core", "fire_nwp": "cal-old-nwp"}, prev / "calibrators.joblib")
    (new / "meta.json").write_text(json.dumps({
        "val_reports": {"fire_core": rep(0.20), "fire_nwp": rep(0.10)}, "thresholds": {"fire_core": {"1": 0.1}, "fire_nwp": {"1": 0.1}},
        "feature_names": {"fire_core": ["a"], "fire_core_s": ["a"], "fire_core_l": ["a"], "fire_nwp": ["a", "n"]},
        "routes": {"fire_core": [[14, "fire_core_s"], [90, "fire_core_l"]]}}))
    (prev / "meta.json").write_text(json.dumps({
        "val_reports": {"fire_core": rep(0.15), "fire_nwp": rep(0.12)}, "thresholds": {"fire_core": {"1": 0.2}, "fire_nwp": {"1": 0.3}},
        "feature_names": {"fire_core": ["a"], "fire_nwp": ["n"]}}))
    d = select_against_prev(new, prev)
    assert d["fire_core"]["served"] == "new" and d["fire_nwp"]["served"] == "prev"
    meta = json.loads((new / "meta.json").read_text())
    assert meta["routes"]["fire_core"] == [[14, "fire_core_s"], [90, "fire_core_l"]]
    assert (new / "fire_nwp.txt").read_text() == "old-nwp" and meta["thresholds"]["fire_nwp"] == {"1": 0.3}
    assert meta["feature_names"]["fire_nwp"] == ["n"]
    assert joblib.load(new / "calibrators.joblib") == {"fire_core": "cal-new-core", "fire_nwp": "cal-old-nwp"}


def test_aux_features_cut_at_1700_vn(tmp_path):
    """All-sensor feature day ends 17:00 VN: a 22:30 MODIS Terra pass counts for the NEXT day (as-of is 17:00)."""
    from vnfire.ingest.firms import rasterize_aux

    dates = pd.date_range("2026-03-01", periods=4)
    viirs = pd.DataFrame({"vn_datetime": pd.to_datetime(["2026-03-02 13:30", "2026-03-02 01:30"]),
                          "cell_idx": [0, 1], "satellite": ["N20", "N21"], "fire_class": ["agro", "forest"]})
    modis = pd.DataFrame({"vn_datetime": pd.to_datetime(["2026-03-02 16:59", "2026-03-02 17:00", "2026-03-02 22:30"]),
                          "cell_idx": [2, 2, 3], "satellite": ["Aqua", "Terra", "Terra"]})
    rasterize_aux(dates, 4, viirs, modis, tmp_path)
    v = np.load(tmp_path / "aux_viirs_all.npy")
    m = np.load(tmp_path / "aux_modis.npy")
    assert v[1, 0] == 1 and v[1, 1] == 1 and v.sum() == 2          # both VIIRS passes are before 17:00 -> same day
    assert m[1, 2] == 1 and m[2, 2] == 1 and m[2, 3] == 1 and m.sum() == 3  # 17:00 and 22:30 -> next day
    assert np.load(tmp_path / "aux_n_viirs.npy")[1] == 2 and np.load(tmp_path / "aux_n_modis.npy")[2] == 1


def test_province_2025_mapping_covers_all_63_old_provinces():
    from vnfire.admin2025 import NEW_TO_OLD, OLD_TO_NEW, new_province

    assert len(NEW_TO_OLD) == 34
    assert len(OLD_TO_NEW) == 63  # every old province belongs to exactly one new unit
    assert new_province("Bắc Giang") == "Bắc Ninh" and new_province("Kon Tum") == "Quảng Ngãi"
    assert new_province("Sơn La") == "Sơn La"


def test_province_shortlist_is_per_province_top_5pct():
    import pandas as pd

    from vnfire.ops.daily import add_province_topk

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"lead": 1, "province": ["A"] * 40 + ["B"] * 3, "p_fire": rng.random(43)})
    out = add_province_topk(df.copy())
    a = out[out.province == "A"]
    assert a["top_province"].sum() == 2  # ceil(5% of 40)
    assert set(a.loc[a.top_province == 1, "p_fire"]) == set(a["p_fire"].nlargest(2))
    assert out[out.province == "B"]["top_province"].sum() == 1  # at least one cell per province
    # national shortlist: same total size, best cell of every province always included
    assert out["shortlist"].sum() == out["top_province"].sum()
    assert out.loc[out.rank_in_province == 1, "shortlist"].all()


def test_multisource_reads_exif_gps_and_time():
    import io

    from PIL import Image

    from vnfire.ops.multisource import exif_location_time

    im = Image.new("RGB", (8, 8))
    ex = Image.Exif()
    gps = {1: "N", 2: (12.0, 30.0, 0.0), 3: "E", 4: (108.0, 15.0, 36.0)}
    ex[0x8825] = gps
    ex[306] = "2026:03:15 14:20:00"
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=ex)
    lat, lon, dt = exif_location_time(Image.open(io.BytesIO(buf.getvalue())))
    assert abs(lat - 12.5) < 1e-6 and abs(lon - 108.26) < 1e-6
    assert dt is not None and dt.hour == 14 and dt.day == 15


def test_multisource_rule_needs_two_independent_detections():
    from vnfire.ops.multisource import Source, combine

    img = Source("image", "detection", "ran", "positive", "")
    sat = Source("satellite", "detection", "ran", "positive", "")
    sat_neg = Source("satellite", "detection", "ran", "negative", "")
    v4_hi = Source("v4", "context", "ran", "positive", "")
    crop = Source("landcover", "context", "ran", "negative", "")
    assert combine([img, sat])["level"] == "CONFIRMED"
    one = combine([img, sat_neg, v4_hi])
    assert one["level"] == "SUSPECTED" and "nguy cơ cao" in one["explanation_vi"]
    assert combine([sat_neg, v4_hi])["level"] == "NO_EVIDENCE"  # context alone never claims a fire
    assert "ngoài rừng" in combine([img, sat, crop])["explanation_vi"]
    assert combine([Source("iot", "detection", "missing_input", "n/a", "", needs=["x"])])["level"] == "INSUFFICIENT"
