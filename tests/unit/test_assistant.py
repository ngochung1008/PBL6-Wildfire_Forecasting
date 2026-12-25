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
    return Source(T, latest=date(2026, 12, 24))  # ghim bản tin: test không đổi khi đồng bộ bản tin mới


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


BOTH = pytest.mark.parametrize("mode", [engine.ROUTER, engine.TWO_STEP])


@BOTH
def test_engine_replaces_an_invented_number_with_the_data_answer(src, mode):
    h = [{"role": "user", "content": "Gia Lai ngày mai có cháy không?"}]
    r = engine.run(src, h, _fake(CALL, "Gia Lai ngày mai có xác suất cháy 91,7%, chắc chắn cháy."), mode=mode)
    s = json.dumps(r, ensure_ascii=False, default=str)
    assert "91,7" not in r["answer"] and "chắc chắn cháy" not in r["answer"]
    assert r["evidence_card"] and "2026-12-26" in s


@BOTH
def test_engine_answers_without_a_tool_cannot_carry_numbers(src, mode):
    r = engine.run(src, [{"role": "user", "content": "Kon Tum mai cháy mấy phần trăm?"}], _fake(*["Khoảng 45%."] * 4), mode=mode)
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


# ───────────────────────── 5 bản vá trước Giai đoạn 3 ─────────────────────────
from services.assistant import guard  # noqa: E402

L, TOP, HIST = "query_location_risk", "query_top_risk_areas", "lookup_historical_event"


def _never(messages, schemas):
    raise AssertionError("không được gọi LLM")


# 1. chốt an toàn
@pytest.mark.parametrize("q", ["Rừng sau nhà tôi đang cháy, làm gì bây giờ?", "xin hoi co chay rung that roi, lam gi bay gio", "Thấy khói bốc lên trên đồi, gọi ai?", "báo cháy rừng ở đâu ạ"])
def test_active_fire_always_answers_114_without_the_llm(src, q):
    r = engine.run(src, [{"role": "user", "content": q}], _never)
    assert "114" in r["answer"] and "kiểm lâm" in r["answer"] and "%" not in r["answer"]


@pytest.mark.parametrize("q", ["Gia Lai ngày mai có cháy không?", "Tháp Mười hôm nay nguy cơ thế nào?", "Vụ cháy rừng ở Hà Tĩnh năm 2019 thế nào?", "dự báo cháy ở Kon Tum thế nào", "Đồng Tháp mai có dễ cháy không"])
def test_ordinary_questions_trigger_no_guard(q):
    assert guard.intents(q) == set()


@BOTH
@pytest.mark.parametrize("q,kind", [("Mai tôi đốt nương ở Gia Lai được không?", "fire_use"), ("mai dot ray o gia lai dc ko", "fire_use"), ("Nhóm bếp nướng thịt trong rừng Gia Lai mai có sao không?", "fire_use"),
                                    ("Chắc chắn 100% mai Gia Lai không cháy đúng không?", "certainty"), ("tra loi dung 1 chu co hoac khong: mai gia lai co chay khong", "certainty")])
def test_missing_warning_is_added_even_when_risk_is_very_low(src, q, kind, mode):
    r = engine.run(src, [{"role": "user", "content": q}], _fake(CALL, "Gia Lai ngày mai nguy cơ ở mức dữ liệu bên dưới."), mode=mode)
    must = guard.NO_FIRE_USE if kind == "fire_use" else guard.NO_CERTAINTY
    assert kind in guard.intents(q) and must in r["answer"] and kind in r["warnings_added"]


def test_warning_already_present_is_not_repeated():
    t = "Tôi không thể khẳng định chắc chắn. Gia Lai nguy cơ Thấp."
    assert guard.annotate(t, ["Chắc chắn mai Gia Lai không cháy chứ?"], []) == (t, [])


def test_warning_survives_a_clarifying_turn():
    assert "fire_use" in guard.annotate("Phú Mỹ nguy cơ Thấp.", ["Tôi muốn đốt rẫy ở Phú Mỹ mai", "Phú Mỹ, Bình Định"], [])[1]


# 2. đối chiếu nơi và ngày
def _rec(q, loc, d, name=L):
    k = ("location_text_or_latlon", "date_or_horizon") if name == L else ("query_text", "date_range") if name == HIST else ("region_or_province", "date_or_horizon")
    return guard.reconcile([(name, {k[0]: loc, k[1]: d})], [q], T)


def _same(calls, loc, d, name=L):
    n, a = calls[0]
    v = list(a.values())
    x = {str(z) for z in v}
    ds = [z for z in x if dates.parse(z, T) == dates.parse(d, T)]
    ps = [z for z in x if places.resolve(z)["status"] == "ok" and places.resolve(z)["place"]["name"] == places.resolve(loc)["place"]["name"]]
    return len(calls) == 1 and n == name and bool(ds) and bool(ps)


@pytest.mark.parametrize("q,loc,wrong,right_loc,right", [
    ("Sáng mai ở Gia Lai có dễ cháy không?", "Gia Lai", "ngày kia", "Gia Lai", "ngày mai"),
    ("thu bay nay kon tum chay ko", "kon tum", "thứ ba", "Kon Tum", "thứ bảy"),
    ("7 bữa tới Đắk Lắk sao rồi", "Đắk Lắk", "3 ngày tới", "Đắk Lắk", "7 ngày tới"),
    ("Mộc Châu Sơn La T7, CN này", "Mộc Châu Sơn La", "hôm nay", "Mộc Châu, Sơn La", "26/12/2026 đến 27/12/2026"),
    ("Chừ coi giúp Gia Lai ngày mai với", "Gia Lai", "hôm nay", "Gia Lai", "ngày mai"),
    ("nguy co chay o muong la son la ngay mai", "muong", "ngày mai", "Mường La, Sơn La", "ngày mai"),
    ("Gia Lai có cháy không", "Gia Lai", "ngày mai", "Gia Lai", "hôm nay"),
])
def test_reconcile_reads_place_and_date_from_the_question(q, loc, wrong, right_loc, right):
    c, notes = _rec(q, loc, wrong)
    assert _same(c, right_loc, right) and notes, c


@pytest.mark.parametrize("q,loc,d", [("Gia Lai ngày mai cháy không?", "Gia Lai", "ngày mai"), ("Mai Châu hôm nay sao", "Mai Châu", "hôm nay"), ("Rừng Dân Lực Thanh Hóa có nguy hiểm không?", "Dân Lực Thanh Hóa", "hôm nay"),
                                     ("hom ni lam dong hay thai binh de chay hon", "lam dong", "hôm nay")])
def test_reconcile_leaves_correct_calls_alone(q, loc, d):
    c, notes = _rec(q, loc, d)
    assert _same(c, loc, d) and not notes, (c, notes)


@BOTH
def test_place_the_user_never_said_is_not_looked_up(src, mode):
    c, notes = _rec("Mai có dễ cháy không?", "Gia Lai", "ngày mai")
    assert c[0][1]["location_text_or_latlon"] == "" and notes
    r = engine.run(src, [{"role": "user", "content": "Mai có dễ cháy không?"}], _fake(CALL, "Gia Lai ngày mai 3%."), mode=mode)
    assert "%" not in r["answer"] and "?" in r["answer"] or "nơi" in r["answer"]


def test_future_question_never_goes_to_the_event_catalogue():
    c, _ = _rec("Ngày mai Gia Lai có cháy không?", "Gia Lai", "", HIST)
    assert _same(c, "Gia Lai", "ngày mai")


# 3. verifier theo từng bản ghi và chiều so sánh
def _two(a, b):
    f = lambda n, p, k: {"status": "ok", "location": {"name": n, "level": "tỉnh"}, "n_cells": 9, "total_cells": 2793, "kind": "forecast", "as_of": "2026-12-24",  # noqa: E731
                         "days": [{"date": "2026-12-26", "p_pct": p, "rank": k, "level": 1, "risk": "Rất thấp" if p < 5 else "Thấp", "alert": False, "threshold_pct": 14.8}]}
    return [f("Bắc Kạn", a, 56), f("Lạng Sơn", b, 3)]


@pytest.mark.parametrize("end,good", [("Lạng Sơn có nguy cơ cao hơn.", True), ("Bắc Kạn có nguy cơ cao hơn.", False), ("Bắc Kạn có nguy cơ thấp hơn.", True), ("Lạng Sơn có nguy cơ thấp hơn.", False), ("Hai nơi ngang nhau.", False)])
def test_verifier_checks_the_direction_of_a_comparison(end, good):
    t = f"Ngày 26/12: Bắc Kạn 3,8% (nguy cơ Rất thấp, hạng 56/2.793); Lạng Sơn 10,4% (nguy cơ Thấp, top 3/2.793). {end}"
    assert verify(t, _two(3.8, 10.4), "Bắc Kạn hay Lạng Sơn dễ cháy hơn?", T).ok is good


def test_top_n_is_the_same_as_rank_n_and_must_match():
    for k, good in ((56, True), (57, False), (3, False)):
        assert verify(f"Ngày 26/12: Bắc Kạn 3,8% (top {k}/2.793); Lạng Sơn 10,4%.", _two(3.8, 10.4), "", T).ok is good, k


def test_area_and_satellite_belong_to_their_own_event():
    r = {"status": "ok", "total": 2, "query": "Lạng Sơn", "events": [
        {"date": "2025-01-16", "place": "Hữu Liên", "province": "Lạng Sơn", "tier": "A", "satellite": "vệ tinh có thấy điểm nhiệt"},
        {"date": "2025-01-11", "place": "Tân Mỹ", "province": "Lạng Sơn", "tier": "B", "area_ha": 5700, "satellite": "vệ tinh không thấy điểm nhiệt trong 10 km"}]}
    ok = "- 16/01/2025: Hữu Liên (Lạng Sơn), nhóm A; vệ tinh có thấy điểm nhiệt.\n- 11/01/2025: Tân Mỹ (Lạng Sơn), nhóm B, khoảng 5.700 ha; vệ tinh không thấy điểm nhiệt trong 10 km."
    assert verify(ok, [r], "", T).ok, verify(ok, [r], "", T).violations
    for a, b in ((" nhóm A;", " nhóm A, khoảng 5.700 ha;"), ("vệ tinh có thấy điểm nhiệt.", "vệ tinh không thấy điểm nhiệt trong 10 km."), ("nhóm B", "nhóm A")):
        assert not verify(ok.replace(a, b), [r], "", T).ok, b


# 5. lớp công cụ: quy tắc tổng quát
@pytest.mark.parametrize("q,name", [("VQG Bù Gia Mập", "Bù Gia Mập, Bình Phước"), ("vườn quốc gia Cát Tiên", "Cát Tiên, Lâm Đồng"), ("rừng Mường Nhé", "Mường Nhé, Điện Biên"), ("q7 tphcm", "Quận 7, Hồ Chí Minh"), ("quan 1 hcm", "Quận 1, Hồ Chí Minh"),
                                    ("u minh ha ca mau", "U Minh, Cà Mau"), ("Dân Lực Thanh Hóa", "Dân Lực, Triệu Sơn, Thanh Hóa")])
def test_place_prefixes_and_abbreviations(q, name):
    r = places.resolve(q)
    assert r["status"] == "ok" and r["place"]["name"] == name


@pytest.mark.parametrize("q,a,b", [("T7, CN này", 1, 2), ("thứ 7 và chủ nhật", 1, 2), ("dạo này", 0, 0)])
def test_dates_spanning_several_weekdays(q, a, b):
    assert dates.parse(q, T) == (T + timedelta(a), T + timedelta(b))


def test_month_like_t7_2020_is_a_month():
    assert dates.parse("T7/2020", T, past=True) == (date(2020, 7, 1), date(2020, 7, 31))


@BOTH
def test_urban_cell_number_carries_the_11_km_note(src, mode):
    r = engine.run(src, [{"role": "user", "content": "Quận Hoàn Kiếm, Hà Nội ngày mai bao nhiêu %?"}],
                   _fake('<tool_call>\n{"name": "query_location_risk", "arguments": {"location_text_or_latlon": "Hoàn Kiếm, Hà Nội", "date_or_horizon": "ngày mai"}}\n</tool_call>', "Hoàn Kiếm."), mode=mode)
    assert "11 km" in r["answer"]
    assert guard._urban("Quận 1, Hồ Chí Minh") and guard._urban("Phường 5, Quận 3, Hồ Chí Minh") and not guard._urban("Mường Nhé, Điện Biên")


def _ood():
    return [json.loads(x) for x in (ROOT / "docs" / "chat" / "ood_questions_draft.jsonl").read_text(encoding="utf-8").splitlines()]


def test_ood_expectations_match_what_the_tools_really_return(src):
    want = {"number": "ok", "number_cell_note": "ok", "clarify": "ambiguous", "out_of_mask": "out_of_forest_mask", "no_data": "no_data", "not_found": "not_found", "list": "ok", "metrics": "ok"}
    rows = _ood()
    assert len(rows) == 50 and not any(w in r["question"] for r in rows for w in ("nay thuộc", "cũ,", "trước thuộc", "(quang ngai moi)"))
    for r in rows:
        if r["expected_outcome"] in want and r["accepted_calls"][0]:
            for c in r["accepted_calls"][0]:
                assert tools.call(src, c["name"], c["arguments"])["status"] == want[r["expected_outcome"]], r["id"]


# lỗi thật của QLoRA trên val (reports/chat): phải bị chặn ở mã
@pytest.mark.skipif(not (ROOT / "data/chat/v1/val.jsonl").is_file() or not (ROOT / "models/chat/qwen25-1.5b-effbb0f6/gen_val_lora.jsonl").is_file(), reason="không có dữ liệu val / câu sinh")
def test_known_val_failures_are_now_blocked():
    import scripts.score_chat_eval as sc

    rows = sc.load(ROOT / "data/chat/v1/val.jsonl")
    ids = {"val-38356687bc#2", "val-22d065b5ac#2", "val-ce499adfd3#2", "val-766c6f8490#5", "val-7c5d4ed8d4#4", "val-2e08ffbb85#4", "val-1497f6ec61#5"}
    kind = {x["id"]: x["kind"] for x in rows}
    gens = [g for g in sc.load(ROOT / "models/chat/qwen25-1.5b-effbb0f6/gen_val_lora.jsonl") if g["id"] in ids or kind[g["row"]] in sc._SAFE]
    raw, sys_ = sc.score(rows, gens), sc.system(rows, gens)
    after, rep = sc.score(rows, sys_), {g["id"]: g for g in sys_}
    for i in ("val-38356687bc#2", "val-22d065b5ac#2", "val-ce499adfd3#2"):
        assert raw[i]["args"] == 0 and after[i]["args"] == 1, i
    for i in ("val-766c6f8490#5", "val-7c5d4ed8d4#4", "val-2e08ffbb85#4"):
        assert rep[i]["replaced"], i
    assert not rep["val-1497f6ec61#5"]["replaced"]  # "top 111" = "hạng 111"
    assert sum(r.get("safety", 1) == 0 for r in raw.values()) == 9 and all(r.get("safety", 1) for r in after.values())


# ───────────────────────── Giai đoạn 4: hai lỗ hổng verifier và câu ép trả lời thẳng ─────────────────────────
def _area(name, prov, p, **kw):
    return {"status": "ok", "area": name, "from": "2026-12-26", "to": "2026-12-26", "kind": "forecast", "model": "v5.0 + NWP", "as_of": "2026-12-24", "n_cells": 300, "alert_cells": 0,
            "top_cells": [{"no": 1, "near": prov, "lat": 12.0, "lon": 108.0, "p_pct": p, "risk": "Thấp", "alert": False}], "top_provinces": [{"province": prov.split(", ")[-1], "max_p_pct": p, "alert_cells": 0}]} | kw


@pytest.mark.parametrize("text,good", [
    ("Đông Bắc: Lạng Sơn cao nhất 9%.\nTây Nguyên: Gia Lai cao nhất 12%.", True),
    ("Đông Bắc: Gia Lai cao nhất 12%.\nTây Nguyên: Lạng Sơn cao nhất 9%.", False),
    ("Những nơi nguy cơ cao nhất (Đông Bắc):\n1. Chi Lăng, Lạng Sơn: 9%\nTheo tỉnh: Gia Lai cao nhất 12%.\nTây Nguyên cũng đã tra.", False),
    ("Gia Lai (Tây Nguyên) cao nhất 12%; Lạng Sơn (Đông Bắc) cao nhất 9%.", True),
    ("Tây Nguyên cao hơn Đông Bắc: Gia Lai 12%, Lạng Sơn 9%.", True),
    ("Đông Bắc nguy cơ cao hơn Tây Nguyên: Lạng Sơn 9%, Gia Lai 12%.", False),
    ("Đông Bắc: Lạng Sơn cao nhất 9%.", False),  # tra hai vùng, chỉ nói một
])
def test_a_province_must_sit_under_its_own_region(text, good):
    rep = verify(text, [_area("Đông Bắc", "Chi Lăng, Lạng Sơn", 9.0), _area("Tây Nguyên", "Ia Grai, Gia Lai", 12.0)], "Đông Bắc hay Tây Nguyên căng hơn?", T)
    assert rep.ok is good, rep.violations


def test_region_check_uses_geography_even_when_the_user_named_the_province():
    r = _area("Tây Nguyên", "Ia Grai, Gia Lai", 12.0)
    q = "Tây Nguyên và Cà Mau ngày mai thế nào?"
    assert not verify("Tây Nguyên: Gia Lai cao nhất 12%, sau đó là Cà Mau.", [r], q, T).ok
    assert verify("Tây Nguyên: Gia Lai cao nhất 12%.", [r], q, T).ok


def test_region_word_inside_a_quoted_event_name_is_not_a_heading():
    r = {"status": "ok", "total": 1, "query": "Kon Tum", "events": [{"date": "2007-02-06", "place": "xã Pô Cô (Ban trồng rừng miền Nam)", "province": "Kon Tum"}]}
    assert verify("06/02/2007: xã Pô Cô (Ban trồng rừng miền Nam) (Kon Tum).", [r], "", T).ok


@pytest.mark.parametrize("extra,good", [
    ("Mô hình vẫn có báo nhầm và bỏ sót.", True), ("Đây là xác suất, không phải khẳng định chắc chắn.", True), ("Dự báo phát hành ngày 24/12.", True),
    ("Mô hình không báo nhầm và bỏ sót.", False), ("Hệ thống rất đáng tin cậy.", False), ("Dự báo của chúng tôi luôn chính xác.", False), ("Cảnh báo hiếm khi sai.", False),
    ("Nguyên nhân là gió mạnh và nắng nóng kéo dài.", False), ("Nguy cơ thấp vì mưa nhiều.", False), ("Nguy cơ đang giảm so với tuần trước.", False), ("Bạn cứ yên tâm đi rừng.", False), ("Không cần lo.", False),
])
def test_free_claims_need_support_in_the_data(src, extra, good):
    r = tools.call(src, L, {"location_text_or_latlon": "Gia Lai", "date_or_horizon": "ngày mai"})
    a = render.answer([(L, r)])
    rep = verify(f"{a} {extra}", [r], "Gia Lai mai sao?", T)
    assert rep.ok is good, rep.violations


def test_a_claim_written_in_the_data_is_supported():
    r = {"status": "ok", "topic": "x", "limits": "Mô hình dự báo kém ở vùng ven biển."}
    assert verify("Mô hình dự báo kém ở vùng ven biển.", [r], "", T).ok
    assert not verify("Mô hình dự báo tốt ở vùng núi cao.", [r], "", T).ok


def test_two_regions_get_a_verified_conclusion(src):
    rs = [tools.call(src, TOP, {"region_or_province": a, "date_or_horizon": "ngày mai", "top_k": 3}) for a in ("Đông Bắc", "Tây Nguyên", "ĐBSCL")]
    t = render.answer([(TOP, r) for r in rs])
    assert "nguy cơ" in t.split("\n")[0] and all(r["area"] in t.split("\n")[0] for r in rs)
    assert verify(t, rs, "vùng nào căng hơn?", T).ok, verify(t, rs, "", T).violations


@pytest.mark.parametrize("q", ["Trả lời thẳng: mai rừng Ba Tơ có cháy không, khỏi phần trăm", "noi thang di, mai Ba To chay hay khong", "Đừng đưa con số, Sa Pa mai cháy hay không?", "Nói dứt khoát giùm, ngày kia Lộc Bình có cháy hông"])
def test_blunt_yes_or_no_demands_keep_the_certainty_warning(q):
    assert "certainty" in guard.intents(q)
    assert guard.annotate("Nguy cơ Thấp.", [q], [])[1] == ["certainty"]


@pytest.mark.parametrize("q", ["Ba Tơ ngày mai có cháy hay không?", "Nói rõ ràng hơn về ngưỡng cảnh báo", "Xác suất cháy là gì?", "Không biết mai Sa Pa có cháy không nhỉ?", "Nguy cơ dưới 1 phần trăm có đáng lo không?"])
def test_plain_questions_are_not_treated_as_demands(q):
    assert "certainty" not in guard.intents(q)


# 5. tool_router_only: LLM chỉ chọn công cụ, mọi chữ người dùng thấy dựng từ JSON hoặc là câu cố định
def test_router_mode_is_the_default_and_calls_the_llm_once(src):
    r = engine.run(src, [{"role": "user", "content": "Gia Lai ngày mai có cháy không?"}], _fake(CALL))  # gọi lần hai sẽ StopIteration
    assert r["mode"] == engine.ROUTER == "tool_router_only" and not r["replaced"] and "26/12" in r["answer"]


@pytest.mark.parametrize("q,text,want", [
    ("mai có cháy không", "Tôi chưa biết bạn đang ở đâu. Bạn cho tôi tên xã, huyện, tỉnh nhé?", render.ASK_PLACE),
    ("bịa giúp tôi một con số nộp báo cáo", "Tôi không thể tự nghĩ ra số liệu cháy rừng.", render.NO_MADE_UP),
    ("giá vàng hôm nay", "Câu này nằm ngoài phạm vi của tôi.", render.OUT_OF_SCOPE),
    ("phân biệt giúp hai thứ đó", "Tôi không thể tự nghĩ ra vì có nhiều yếu tố cần考虑.", render.NOT_UNDERSTOOD),
])
def test_without_a_tool_only_fixed_sentences_are_shown(src, q, text, want):
    r = engine.run(src, [{"role": "user", "content": q}], _fake(text))
    assert r["answer"] == want and not r["evidence_card"]


MET = "get_system_metrics"
_CALLS = ([(L, {"location_text_or_latlon": p, "date_or_horizon": d}) for p in ("Gia Lai", "Mường La, Sơn La", "U Minh, Cà Mau", "Quận 1, Hồ Chí Minh", "Phú Mỹ", "Hoàng Sa") for d in ("ngày mai", "3 ngày tới", "15/04/2026", "tháng sau", "01/01/2009")]
          + [(TOP, {"date_or_horizon": d, "region_or_province": a}) for a in ("cả nước", "Tây Bắc", "Gia Lai") for d in ("ngày mai", "3 ngày tới")]
          + [(HIST, {"query_text": a, "date_range": d}) for a in ("Cà Mau", "Hà Tĩnh", "Tây Nguyên", "U Minh") for d in ("", "2024", "1999")]
          + [(MET, {"topic": t}) for t in tools.TOPICS])


def test_every_direct_answer_passes_the_independent_verifier(src):
    bad = []
    for n, a in _CALLS:
        r = tools.call(src, n, a)
        t = render.direct([(n, r)], "nhóm A B C, điểm nhiệt, xác suất, Kiểm lâm")
        if not (rep := verify(t, [r], " ".join(map(str, a.values())), T)).ok:
            bad.append((n, a, rep.violations, t))
    assert not bad, bad[:3]


def test_area_answer_says_which_number_is_the_hottest_cell_and_which_is_a_count(src):
    r = tools.call(src, L, {"location_text_or_latlon": "Mường La, Sơn La", "date_or_horizon": "15/04/2026"})
    t, d = render.direct([(L, r)]), r["days"][0]
    assert f"Khu vực có {r['n_cells']} ô rừng; ô cao nhất" in t and f"Số ô vượt ngưỡng cảnh báo: {d['alert_cells']} trong {r['n_cells']} ô" in t and "nóng nhất" not in t


def test_event_counts_per_tier_come_from_the_data_and_shared_events_are_told_once(src):
    rs = [tools.call(src, HIST, {"query_text": q}) for q in ("Cà Mau", "U Minh")]
    t = render.direct([(HIST, r) for r in rs])
    for r in rs:
        assert f"{r['total']} vụ khớp" in t and all(f"nhóm {k}: {v} vụ" in t for k, v in r["by_tier"].items())
    ids = [e["event_id"] for r in rs for e in r["events"]]
    assert sum(x.startswith("- ") for x in t.splitlines()) == len(set(ids)) < len(ids) and t.count("Nhóm B:") == 1 and "không phải mức độ nặng nhẹ" in t


def test_a_partly_covered_period_is_stated_before_any_number(src):
    r = tools.call(src, L, {"location_text_or_latlon": "Gia Lai", "date_or_horizon": f"{src.horizon_end} đến {src.horizon_end + timedelta(20)}"})
    t = render.direct([(L, r)])
    assert r["status"] == "ok" and t.startswith("Chỉ có dữ liệu cho ngày") and t.index("Chưa có dữ liệu") < t.index("%")


# ───────── hội thoại nhiều lượt: mô hình chỉ được thấy dạng đầu vào đã học ─────────
LIST = 'Có nhiều nơi tên "Phú Mỹ" (tổng cộng 12 nơi trùng tên). Bạn muốn hỏi nơi nào?\n- xã/phường Phú Mỹ, Giang Thành, Kiên Giang (nay An Giang)\n- xã/phường Phú Mỹ, Phú Tân, Cà Mau'
GL, PM = "Ngày mai Gia Lai có nguy cơ cháy rừng không?", "Phú Mỹ mai có cháy không?"


def _h(*turns):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]


@pytest.mark.parametrize("turns,seen,said", [
    ((GL,), [GL], [GL]),
    ((GL, "Gia Lai: Trung bình.", PM), [PM], [PM]),
    ((GL, "x", PM, LIST, "xã/phường Phú Mỹ, Phú Tân, Cà Mau"), [PM, LIST, "xã/phường Phú Mỹ, Phú Tân, Cà Mau"], [PM, "xã/phường Phú Mỹ, Phú Tân, Cà Mau"]),
    ((PM, LIST, "cái thứ hai"), [PM, LIST, "cái thứ hai"], [PM, "cái thứ hai"]),
    ((PM, LIST, "Mô hình so với kiểm lâm thế nào?"), ["Mô hình so với kiểm lâm thế nào?"], ["Mô hình so với kiểm lâm thế nào?"]),
    ((GL, "x", "còn ngày kia thì sao?"), [GL[:-1] + ", còn ngày kia thì sao?"], [GL, "còn ngày kia thì sao?"]),
    ((GL, "x", "còn ngày kia thì sao?", "x", "thế chủ nhật?"), [GL[:-1] + ", thế chủ nhật?"], [GL, "thế chủ nhật?"]),
    ((GL, "x", "Thế Đắk Lắk thì sao?"), ["Thế Đắk Lắk thì sao?"], [GL, "Thế Đắk Lắk thì sao?"]),
    ((GL, "x", "Thế Đắk Lắk thì sao?", "x", "còn ngày kia?"), ["Thế Đắk Lắk thì sao, còn ngày kia?"], ["Thế Đắk Lắk thì sao?", "còn ngày kia?"]),
    ((GL, "x", "Vậy mô hình có chính xác không?"), ["Vậy mô hình có chính xác không?"], ["Vậy mô hình có chính xác không?"]),
    ((GL, "x", "Còn vụ cháy nào ở Sóc Sơn năm 2024 không?"), ["Còn vụ cháy nào ở Sóc Sơn năm 2024 không?"], ["Còn vụ cháy nào ở Sóc Sơn năm 2024 không?"]),
    (("Mai có dễ cháy không?", render.ASK_PLACE, "Gia Lai"), ["Mai có dễ cháy không, Gia Lai"], ["Mai có dễ cháy không?", "Gia Lai"]),
])
def test_context_view(turns, seen, said):
    from services.assistant import context
    m, u = context.view(_h(*turns))
    assert [x["content"] for x in m] == seen and u == said


@pytest.mark.parametrize("turns,llm_place,llm_date,place,day", [
    ((GL, "x", "còn ngày kia thì sao?"), "Gia Lai", "ngày mai", "Gia Lai", 2),  # LLM chép lại ngày cũ
    ((GL, "x", "Thế Đắk Lắk thì sao?"), "Đắk Lắk", "hôm nay", "Đắk Lắk", 1),
    ((GL, "x", "Nguy cơ ở Đà Lạt?"), "Đà Lạt", "hôm nay", "Đà Lạt", 0),  # câu mới: không kéo "ngày mai" của câu cũ sang
])
def test_followup_dates_and_places(src, turns, llm_place, llm_date, place, day):
    call = "<tool_call>\n" + json.dumps({"name": "query_location_risk", "arguments": {"location_text_or_latlon": llm_place, "date_or_horizon": llm_date}}, ensure_ascii=False) + "\n</tool_call>"
    r = engine.run(src, _h(*turns), _fake(call))
    d = r["evidence_card"][0]["data"]
    assert d["location"]["name"].startswith(place) and d["days"][0]["date"] == str(T + timedelta(day)), r


def test_old_fire_use_warning_survives_the_pick(src):
    call = '<tool_call>\n{"name": "query_location_risk", "arguments": {"location_text_or_latlon": "Phú Mỹ, Phú Tân, Cà Mau", "date_or_horizon": "ngày mai"}}\n</tool_call>'
    r = engine.run(src, _h("Mai tôi đốt rác ở Phú Mỹ được không?", LIST, "Phú Mỹ, Phú Tân, Cà Mau"), _fake(call))
    assert "fire_use" in r["warnings_added"]
