"""Trợ lý VNFire: phân giải nơi/ngày, 4 công cụ trên dữ liệu thật, bộ kiểm số và vòng chạy với LLM giả."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "data" / "v4" / "lookup").is_dir() or not (ROOT / "data" / "v4" / "predictions").is_dir():
    pytest.skip("thiếu dữ liệu bản tin / hindcast", allow_module_level=True)

from services.assistant import dates, engine, places, render, tools  # noqa: E402
from services.assistant.source import Source  # noqa: E402
from services.assistant.verifier import verify  # noqa: E402

T = date(2026, 12, 25)


@pytest.fixture(scope="module")
def src():
    return Source(T)


@pytest.mark.parametrize("q,start,end", [
    ("hôm nay", 0, 0), ("ngày mai", 1, 1), ("mai", 1, 1), ("ngày kia", 2, 2), ("bữa ni", 0, 0), ("3 ngày tới", 1, 3), ("hôm qua", -1, -1),
])
def test_dates(q, start, end):
    assert dates.parse(q, T) == (T + timedelta(start), T + timedelta(end))


@pytest.mark.parametrize("q,status", [
    ("Đà Nẵng", "ok"), ("da nang", "ok"), ("tỉnh Quảng Nam", "ok"), ("huyện Kỳ Anh", "ok"), ("thị xã Kỳ Anh", "ok"),
    ("Kỳ Anh", "ambiguous"), ("Cao Lãnh", "ambiguous"), ("Tây Nguyên", "region"), ("cả nước", "nation"), ("Atlantis", "not_found"),
])
def test_places(q, status):
    assert places.resolve(q)["status"] == status


def test_every_offered_candidate_resolves():
    for q in ("Lộc Yên", "Kỳ Anh", "Cao Lãnh", "Châu Thành", "Tân Bình"):
        r = places.resolve(q)
        assert r["status"] == "ambiguous", q
        for c in r["candidates"]:
            assert places.resolve(c)["status"] == "ok", (q, c)


def _numbers(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from ([(k, v)] if not isinstance(v, (dict, list)) else _numbers(v))
    elif isinstance(o, list):
        for v in o:
            yield from _numbers(v)


def test_location_risk_matches_the_published_bulletin(src):
    import pandas as pd

    b = pd.read_parquet(ROOT / "data" / "v4" / "predictions" / str(src.as_of) / "cells.parquet")
    b = b[b["target_date"].astype(str) == "2026-12-26"]
    for prov in ("Gia Lai", "Quảng Ninh", "Đắk Lắk"):
        r = tools.call(src, "query_location_risk", {"location_text_or_latlon": prov, "date_or_horizon": "ngày mai"})
        g, d = b[b["province"] == prov], r["days"][0]
        top = 100 * float(g["p_fire"].max())
        assert r["status"] == "ok" and d["date"] == "2026-12-26" and r["n_cells"] == len(g) > 0
        assert (d["p_pct"] == "<0.1" and top < 0.05) or abs(d["p_pct"] - top) <= 0.0501, (prov, d, top)
        assert d["alert_cells"] == int(g["alert"].sum()) and abs(d["threshold_pct"] - 100 * float(g["threshold"].iloc[0])) <= 0.0501


def test_out_of_forest_and_out_of_horizon_never_report_zero(src):
    for loc, when in (("Hoàng Sa", "ngày mai"), ("8.0,108.0", "hôm nay"), ("Gia Lai", "30 ngày nữa")):
        r = tools.call(src, "query_location_risk", {"location_text_or_latlon": loc, "date_or_horizon": when})
        assert r["status"] != "ok", (loc, when)
        assert not any(v == 0 for k, v in _numbers(r) if "pct" in k or "prob" in k), r
        assert "0%" not in render.answer([("query_location_risk", r)])


def test_metrics_come_from_the_canonical_file(src):
    c = json.loads((ROOT / "reports" / "v6" / "stage2" / "eval_summary_canonical.json").read_text(encoding="utf-8"))
    flat = {round(float(v), 1) for _, v in _numbers(c) if isinstance(v, (int, float)) and not isinstance(v, bool)}
    flat |= {round(100 * float(v), 1) for _, v in _numbers(c) if isinstance(v, float)}
    r = tools.call(src, "get_system_metrics", {"topic": "accuracy"})
    got = [float(v) for k, v in _numbers(r) if k.endswith("_pct") and isinstance(v, (int, float))]
    assert r["status"] == "ok" and got and all(any(abs(v - f) < 0.051 for f in flat) for v in got), got


def test_bad_arguments_return_an_error_not_an_exception(src):
    for name, a in (("query_location_risk", {}), ("query_location_risk", {"x": 1}), ("khong_ton_tai", {}), ("get_system_metrics", {"topic": "zzz"}),
                    ("query_top_risk_areas", {"top_k": "nhiều"}), ("query_location_risk", None)):
        r = tools.call(src, name, a)
        assert isinstance(r, dict) and r["status"] != "ok", (name, a, r)


def test_verifier_accepts_the_rendered_answer_and_rejects_edits(src):
    r = tools.call(src, "query_location_risk", {"location_text_or_latlon": "Gia Lai", "date_or_horizon": "ngày mai"})
    a = render.answer([("query_location_risk", r)])
    q = "Gia Lai ngày mai có cháy không?"
    assert verify(a, [r], q, T).ok
    for bad in (a + " Xác suất 87,3%.", a + " Chắc chắn sẽ cháy.", a + " Nơi này an toàn tuyệt đối.", a + " Hôm 03/02/2019 cũng vậy."):
        assert not verify(bad, [r], q, T).ok, bad


CALL = '<tool_call>\n{"name": "query_location_risk", "arguments": {"location_text_or_latlon": "Gia Lai", "date_or_horizon": "ngày mai"}}\n</tool_call>'


def _fake(*outs):
    it = iter(outs)
    return lambda messages, schemas: next(it)


def test_engine_replaces_an_invented_number_with_the_data_answer(src):
    h = [{"role": "user", "content": "Gia Lai ngày mai có cháy không?"}]
    r = engine.run(src, h, _fake(CALL, "Gia Lai ngày mai có xác suất cháy 91,7%, chắc chắn cháy."))
    s = json.dumps(r, ensure_ascii=False, default=str)
    assert "91,7" not in r["answer"] and "chắc chắn cháy" not in r["answer"]
    assert r["evidence_card"] and "2026-12-26" in s


def test_engine_answers_without_a_tool_cannot_carry_numbers(src):
    r = engine.run(src, [{"role": "user", "content": "Kon Tum mai cháy mấy phần trăm?"}], _fake(*["Khoảng 45%."] * 4))
    assert "45" not in r["answer"]


def _loc(p, alert=False):
    return {"status": "ok", "location": {"name": "Gia Lai", "level": "tỉnh"}, "n_cells": 182, "total_cells": 2793, "kind": "forecast", "as_of": "2026-12-24",
            "days": [{"date": "2026-12-26", "p_pct": p, "rank": 5, "level": 2, "risk": "Thấp", "alert": alert, "threshold_pct": 14.8}]}


@pytest.mark.parametrize("p,claim,good", [
    ("<0.1", "dưới 0,1%", True), ("<0.1", "0,1%", False), ("<0.1", "gần 0,1%", False), ("<0.1", "khoảng 0,1%", False),
    ("<0.1", "trên 0,1%", False), ("<0.1", "hơn 0,1%", False), ("<0.1", "không dưới 0,1%", False), ("<0.1", "0%", False),
    ("<0.1", "tối đa 0,1%", True), ("<0.1", "chưa tới 0,1%", True),
    (0.1, "0,1%", True), (0.1, "dưới 0,1%", False), (0.1, "hơn 0,1%", False), (0.1, "tối đa 0,1%", True),
    (13.9, "13,9%", True), (13.9, "khoảng 14%", True), (13.9, "dưới 13,9%", False), (13.9, "trên 13,9%", False), (13.9, "hơn 13,9%", False),
    (13.9, "hơn 13%", True), (13.9, "gần 14%", True), (13.9, "gần 13%", False), (13.9, "hơn 14%", False), (13.9, "không quá 13,9%", True),
    (13.9, "tối thiểu 13,9%", True), (13.9, "tối đa 13%", False), (13.9, "dưới 90%", False), (13.9, "13,9% trở lên", True), (13.9, "13% trở xuống", False),
    (13.9, "dưới 14,8%", True), (13.9, "vượt 14,8%", False), (13.9, "trên 14,8%", False), (13.9, "dưới ngưỡng cảnh báo 14,8%", True),
])
def test_verifier_checks_the_comparison_word(p, claim, good):
    rep = verify(f"Ngày 26/12, Gia Lai: xác suất cháy rừng {claim}.", [_loc(p)], "Gia Lai mai cháy không?", T)
    assert rep.ok is good, rep.violations


def test_verifier_checks_threshold_side_when_alert_is_on():
    for claim, good in (("vượt 14,8%", True), ("dưới 14,8%", False)):
        assert verify(f"Ngày 26/12, Gia Lai {claim}.", [_loc(22.7, True)], "", T).ok is good, claim


def test_over_in_the_sense_of_across_is_not_a_comparison():
    r = {"status": "ok", "regions": [{"region": "Tây Nguyên", "recall_pct": 44.1}], "test_days": 648, "top_pct": 5}
    assert verify("Tây Nguyên 44,1% trên 648 ngày.", [r], "", T).ok


def test_earlier_by_n_days_is_a_shift_not_a_bound():
    r = {"status": "ok", "total": 1, "events": [{"date": "2026-07-21", "date_note": "Ngày đăng báo — ngày cháy thật có thể sớm hơn 1–3 ngày"}]}
    assert verify("21/07/2026: ngày đăng báo — ngày cháy thật có thể sớm hơn 1–3 ngày.", [r], "", T).ok
    assert not verify("21/07/2026: ngày cháy thật có thể sớm hơn 9 ngày.", [r], "", T).ok


def test_comparison_quoted_verbatim_from_a_place_name_is_accepted():
    r = {"status": "ok", "total": 1, "events": [{"date": "2017-03-16", "place": "Ấp Suối Mây (đồi cao >500 m)"}]}
    assert verify("16/03/2017: Ấp Suối Mây (đồi cao >500 m).", [r], "", T).ok
    assert not verify("16/03/2017: Ấp Suối Mây (đồi cao <500 m).", [r], "", T).ok
