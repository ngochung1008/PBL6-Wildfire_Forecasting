"""Ghi chú minh bạch về link nguồn của các vụ báo chí test trong reports/v6/stage2/eval_summary_canonical.json.

CHỈ THÊM hai khoá, không sửa khoá nào đã có (bộ số chính giữ nguyên):
  * press.link_check — vụ test nào có link mở được (HTTP 200), vụ nào lỗi / bị chặn, trung vị 3×3 khi bỏ các vụ đó
  * notes.press_links — câu ghi chú hiển thị ở trang Đánh giá

Kiểm tra link lấy từ cột http_status của data/v4/interim/press_events_v6.parquet (scripts/press_events_extract.py,
cache data/v4/interim/url_check_cache.json). Đây là thông tin, KHÔNG dùng để chọn lại bộ vụ: 16 vụ vẫn giữ nguyên.

stage3_build_eval_json.py gọi `link_check()` khi dựng lại JSON; chạy riêng file này để thêm vào JSON hiện có:
    PYTHONIOENCODING=utf-8 python -X utf8 scripts/eval_press_links.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CANON = ROOT / "reports" / "v6" / "stage2" / "eval_summary_canonical.json"
EVENTS = ROOT / "data" / "v4" / "interim" / "press_events_v6.parquet"
STATUS_TEXT = {403: "403, trang chặn truy cập tự động", 404: "404, không còn bài"}


def _vn(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def link_check(press_rows: list[dict], ev: pd.DataFrame, random_median: float, split: str = "test_2025plus") -> tuple[dict, str]:
    rows = [r for r in press_rows if r["split"] == split]
    ev = ev.set_index("event_id") if "event_id" in ev.columns else ev
    bad = []
    for r in rows:
        h = ev.loc[r["event_id"], "http_status"]
        if pd.isna(h) or int(h) != 200:
            bad.append({"event_id": r["event_id"], "fire_date": r["fire_date"], "province": r["province"],
                        "origin": r["origin"], "http_status": None if pd.isna(h) else int(h), "v50_3x3": r["v50_3x3"]})
    ok = [r["v50_3x3"] for r in rows if r["event_id"] not in {b["event_id"] for b in bad}]
    origins = pd.Series([r["origin"] for r in rows]).value_counts().to_dict()
    out = {"split": split, "n": len(rows), "origins": {k: int(v) for k, v in origins.items()},
           "n_link_ok": len(ok), "median_v50_3x3_link_ok": float(np.median(ok)) if ok else None, "broken": bad,
           "random_best3x3_median_pct": random_median}
    lst = "; ".join(f"{b['province']} {pd.Timestamp(b['fire_date']):%d/%m/%Y} "
                    f"({STATUS_TEXT.get(b['http_status'], 'lỗi mạng' if b['http_status'] is None else str(b['http_status']))})"
                    for b in bad)
    n_cat, n_man = origins.get("catalog", 0), origins.get("manual_seed", 0)
    text = (f"Nguồn {len(rows)} vụ: {n_man} vụ nhập tay + {n_cat} vụ catalog, chưa duyệt tay nội dung. "
            f"{len(bad)} vụ có link không mở được khi kiểm: {lst}. "
            f"Bỏ {len(bad)} vụ này, trung vị tốt nhất 3×3 của v5.0 là {_vn(out['median_v50_3x3_link_ok'])} % trên {len(ok)} vụ, "
            f"vẫn ngang mốc ngẫu nhiên {_vn(random_median)} %. Số chính vẫn tính trên đủ {len(rows)} vụ.") if bad else (
            f"Nguồn {len(rows)} vụ: {n_man} vụ nhập tay + {n_cat} vụ catalog, link đều mở được khi kiểm; chưa duyệt tay nội dung.")
    return out, text


def main() -> None:
    raw = CANON.read_text(encoding="utf-8")
    j = json.loads(raw)
    before = json.loads(raw)
    lc, text = link_check(j["press"]["rows"], pd.read_parquet(EVENTS), j["press"]["random_baseline"]["best3x3_median_pct"])
    j["press"]["link_check"] = lc
    j["notes"]["press_links"] = text
    # mọi khoá cũ phải y nguyên
    chk = json.loads(json.dumps(j))
    del chk["press"]["link_check"], chk["notes"]["press_links"]
    if chk != before:
        sys.exit("khoá cũ bị đổi — dừng, không ghi")
    CANON.write_text(json.dumps(j, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(text)
    print(json.dumps(lc, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
