"""Kiểm thử bộ trích tin báo (scripts/press_events_extract.py) — chỉ chạy trong bộ nhớ, KHÔNG ghi file nào.

Mẫu: các bài Google News về Điện Biên 01–12/04/2026 trong data/v4/raw/press_news/gnews_raw.jsonl (vụ cháy xã Na Sang
chiều 03/04/2026, 4 người bị thương, sau đó có người tử vong). Bản cũ chọn bài "Một trong 3 nạn nhân bỏng nặng… đã tử
vong" làm bài chính, chép ngày đăng 04/04 làm ngày cháy và định vị ở tâm tỉnh (±55 km) vì "xã Na Sang" bị cắt còn "Na".

Thân bài được GIẢ LẬP (stub) bằng một câu trích như bài gốc của Báo Điện Biên Phủ ("khoảng 13h30 chiều 3/4…"); bộ kiểm
thử không truy cập mạng.
"""
from __future__ import annotations

import email.utils
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
X = pytest.importorskip("press_events_extract")

RAW = ROOT / "data" / "v4" / "raw" / "press_news" / "gnews_raw.jsonl"
NA_SANG_TITLE = "Cháy rừng tại xã Na Sang, 4 người bị thương"


@pytest.fixture(scope="module")
def geo():
    try:
        return X.Geocoder()
    except Exception as e:  # thiếu GADM trên máy CI
        pytest.skip(f"không nạp được gazetteer: {e}")


def _dien_bien_rows():
    if not RAW.exists():
        pytest.skip("không có gnews_raw.jsonl")
    out = []
    for r in X.read_gnews():
        d = (email.utils.parsedate_to_datetime(r["pub_date"]) + timedelta(hours=7)).date()
        t = r["title"] or ""
        if date(2026, 4, 1) <= d <= date(2026, 4, 12) and ("Điện Biên" in t or "Na Sang" in t):
            out.append(r)
    assert out, "mẫu Điện Biên trống"
    return out


@pytest.fixture(scope="module")
def sample():
    return _dien_bien_rows()


def _run(geo, rows, body_fetcher=None, monkeypatch=None):
    monkeypatch.setattr(X, "read_gnews", lambda: iter(rows))
    return X.gnews_events(geo, body_fetcher=body_fetcher)


def _stub_body(url: str) -> str:
    """Giả lập thân bài: chỉ bài Na Sang có đoạn nêu ngày xảy ra cháy."""
    return ("Khoảng 13h30 chiều 3/4, tại khu vực rừng thuộc tổ dân phố 1, xã Na Sang xảy ra cháy rừng. "
            "Trong quá trình tham gia chữa cháy, 4 người bị thương.")


def _na_sang(evs):
    hit = [e for e in evs if e["province"] and "Điện Biên" in e["province"] and e["n_articles"] >= 3]
    assert len(hit) == 1, [(e["title"], e["n_articles"]) for e in evs]
    return hit[0]


# ───────────────────────── các hàm nhỏ ─────────────────────────
def test_commune_regex_keeps_sang():
    assert X.COMMUNE_RE.findall(NA_SANG_TITLE) == ["Na Sang"]
    assert X.COMMUNE_RE.findall("xã Na Sang 4 người bị thương") == ["Na Sang"]
    assert X.COMMUNE_RE.findall("cháy từ xã Pá Khoang lan sang xã Nà Tấu") == ["Pá Khoang", "Nà Tấu"]
    assert X.COMMUNE_RE.findall("cháy xã Mường Phăng sang huyện Mường Ảng") == ["Mường Phăng"]


def test_classify_article():
    assert X.classify_article(NA_SANG_TITLE) == "report"
    assert X.classify_article("Một trong 3 nạn nhân bỏng nặng khi chữa cháy rừng ở Điện Biên đã tử vong") == "followup"
    assert X.classify_article("Cấp cứu 3 bệnh nhân bỏng nặng do chữa cháy rừng tại Điện Biên") == "followup"
    assert X.classify_article("Khởi tố vụ án gây cháy rừng ở Lai Châu") == "followup"
    assert X.classify_article("Cấp bằng Tổ quốc ghi công cho 2 công dân hy sinh khi chữa cháy rừng") == "followup"


def test_casualty_words_no_longer_boost():
    for w in ("nạn nhân", "tử vong", "bỏng"):
        assert w not in X.STRONG_EVENT


def test_province_from_unique_commune(geo):
    provs, dists = geo.find_in_text(NA_SANG_TITLE)
    assert [X.prov_key(p) for p in provs] == [X.prov_key("Điện Biên")]
    g = geo.geocode(provs, dists, X.COMMUNE_RE.findall(NA_SANG_TITLE))
    assert g["geo_level"] == "commune" and g["geo_err_km"] < 10
    assert abs(g["lat"] - 21.72) < 0.05 and abs(g["lon"] - 103.08) < 0.05


def test_date_from_text():
    pub = pd.Timestamp("2026-04-04")
    d, snip = X.date_from_text(_stub_body(""), pub)
    assert d == pd.Timestamp("2026-04-03") and "Na Sang" in snip
    assert X.date_from_text("Ngày 3/4 tỉnh họp bàn kế hoạch trồng cà phê.", pub) is None  # không nhắc tới cháy
    assert X.date_from_text("chiều 3/2 xảy ra cháy", pub) is None  # quá 10 ngày trước ngày đăng


# ───────────────────────── chạy thử trên mẫu Điện Biên ─────────────────────────
def test_dien_bien_without_body(geo, sample, monkeypatch):
    evs, stats = _run(geo, sample, None, monkeypatch)
    e = _na_sang(evs)
    assert e["title"] == NA_SANG_TITLE                    # bài báo cháy, không phải bài tử vong
    assert e["article_type"] == "report" and e["n_followups"] >= 2
    assert e["commune"] == "Na Sang" and e["geo_level"] == "commune" and e["geo_err_km"] < 10
    assert e["fire_date"] is None and e["fire_date_source"] == "none"   # không chép ngày đăng
    assert e["pub_date"] == pd.Timestamp("2026-04-04")
    assert e["fire_date_window"] == "2026-04-01/2026-04-04"
    assert e["pub_time_known"] is False                   # RSS ghi 14:00:00 GMT tròn giờ = không biết giờ
    assert e["review_status"] == "needs_review"


def test_dien_bien_with_body(geo, sample, monkeypatch):
    evs, stats = _run(geo, sample, _stub_body, monkeypatch)
    e = _na_sang(evs)
    assert e["title"] == NA_SANG_TITLE
    assert e["fire_date"] == pd.Timestamp("2026-04-03") and e["fire_date_source"] == "body_date"
    assert e["date_ref"] == pd.Timestamp("2026-04-03")
    assert e["fire_date_window"] == "2026-04-03/2026-04-03"
    assert stats["body_dates"] >= 1


def test_followups_never_representative(geo, sample, monkeypatch):
    evs, _ = _run(geo, sample, _stub_body, monkeypatch)
    for e in evs:
        if e["article_type"] == "report":
            assert X.classify_article(e["title"]) != "followup", e["title"]


def test_place_mismatch_not_merged(geo, monkeypatch):
    """Hai bài cùng tỉnh, cách 2 ngày nhưng khác xã → hai vụ."""
    rows = [{"title": "Cháy rừng tại xã Na Sang - Báo A", "link": "u1", "pub_date": "Sat, 04 Apr 2026 03:12:00 GMT",
             "source": "A", "source_url": "a", "window": ["2026-04-01", "2026-04-08"]},
            {"title": "Cháy rừng tại xã Nà Tấu, Điện Biên - Báo B", "link": "u2", "pub_date": "Mon, 06 Apr 2026 03:12:00 GMT",
             "source": "B", "source_url": "b", "window": ["2026-04-01", "2026-04-08"]}]
    evs, _ = _run(geo, rows, None, monkeypatch)
    assert sorted(e["commune"] for e in evs) == ["Na Sang", "Nà Tấu"]
    assert all(e["pub_time_known"] for e in evs)


# ───────────────────────── sửa tay + duyệt tay ─────────────────────────
def test_apply_curation():
    evs = [{"event_id": "S", "flags": []}, {"event_id": "G", "flags": []}, {"event_id": "T", "flags": []},
           {"event_id": "H", "flags": ["x"]}]
    cur = {"duplicates": {"G": "S"}, "exclude": {"T": "ceremony_not_fire"}, "flags": {"H": ["followup_article"]},
           "added_after_eval_freeze": ["S", "MISSING"]}
    warn = X.apply_curation(evs, cur)
    by = {e["event_id"]: e for e in evs}
    assert by["G"]["dup_of_event_id"] == "S" and by["S"]["merged_ids"] == ["G"]
    assert by["T"]["excluded_reason"] == "ceremony_not_fire"
    assert by["H"]["flags"] == ["x", "followup_article"]
    assert by["S"]["curated_after_freeze"] is True and by["G"]["curated_after_freeze"] is False
    assert any("MISSING" in w for w in warn)


def test_apply_review(tmp_path):
    df = pd.DataFrame({"event_id": ["A", "B", "C"], "review_status": ["needs_review"] * 3})
    log = tmp_path / "review_log.csv"
    log.write_text("event_id,review_status,reviewer,reviewed_at,note\n"
                   "A,accepted,u,2026-12-25,ok\nB,rejected,u,2026-12-25,not a fire\n", encoding="utf-8")
    out = X.apply_review(df.copy(), log)
    assert out.set_index("event_id")["review_status"].to_dict() == {"A": "accepted", "B": "rejected", "C": "needs_review"}
    assert out.set_index("event_id").loc["B", "excluded_reason"] == "rejected_in_review"
    log.write_text("event_id,review_status,reviewer,reviewed_at,note\nA,approved,u,2026-12-25,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        X.apply_review(df.copy(), log)
