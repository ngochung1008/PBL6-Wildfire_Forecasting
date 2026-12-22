"""Quét tin báo chí về cháy rừng Việt Nam 2012–2026 qua Google News RSS (công khai, không cần khoá).

Hai lượt quét, mỗi truy vấn giới hạn theo khoảng ngày (after:/before:):
  A. toàn quốc × từng tháng × vài cách viết ("cháy rừng", "vụ cháy rừng", "đám cháy rừng", "cháy rừng" + "kiểm lâm")
  B. từng tỉnh (63 tỉnh cũ, tên tỉnh mới sau 7/2025) × từng năm

Kết quả thô (mỗi dòng một bài, đã khử trùng theo link): data/v4/raw/press_news/gnews_raw.jsonl
Truy vấn đã chạy: data/v4/raw/press_news/done.txt → chạy lại sẽ bỏ qua, dừng giữa chừng không mất gì.

Bước sau (scripts/press_events_extract.py): lọc bài đúng là vụ cháy, rút ngày + xã/huyện/tỉnh, gắn ô 0,1°.

Chạy:  python -X utf8 scripts/crawl_press_fires.py [--phase A|B|AB] [--start 2012] [--end 2026]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.admin2025 import NEW_TO_OLD  # noqa: E402

OUT = ROOT / "data" / "v4" / "raw" / "press_news"
RAW = OUT / "gnews_raw.jsonl"
DONE = OUT / "done.txt"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
PHRASES_A = ['"cháy rừng"', '"vụ cháy rừng"', '"đám cháy rừng"', '"cháy rừng" "kiểm lâm"']


def provinces() -> list[str]:
    names = set(NEW_TO_OLD)
    for olds in NEW_TO_OLD.values():
        names.update(olds)
    fix = {"Hoà Bình": "Hòa Bình", "Bà Rịa-Vũng Tàu": "Bà Rịa - Vũng Tàu", "Hồ Chí Minh": "TP.HCM"}
    return sorted(fix.get(n, n) for n in names)


def month_windows(y0: int, y1: int):
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            a = date(y, m, 1)
            b = date(y + (m == 12), m % 12 + 1, 1)
            if a > date.today():
                return
            yield a, b


def fetch(q: str, a: date, b: date) -> list[dict]:
    full = f"{q} after:{a.isoformat()} before:{b.isoformat()}"
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": full, "hl": "vi", "gl": "VN", "ceid": "VN:vi"})
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "vi"})
            with urllib.request.urlopen(req, timeout=40) as r:
                xml = r.read()
            break
        except Exception as exc:  # 429/503/timeout: chờ lâu dần
            wait = 30 * (attempt + 1)
            print(f"  ! {exc} → chờ {wait}s", flush=True)
            time.sleep(wait)
    else:
        raise RuntimeError(f"bỏ cuộc: {full}")
    items = []
    for it in ET.fromstring(xml).iter("item"):
        src = it.find("source")
        items.append({
            "title": (it.findtext("title") or "").strip(),
            "link": it.findtext("link"),
            "pub_date": it.findtext("pubDate"),
            "source": src.text if src is not None else None,
            "source_url": src.get("url") if src is not None else None,
            "query": q, "window": [a.isoformat(), b.isoformat()],
        })
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="AB")
    ap.add_argument("--start", type=int, default=2012)
    ap.add_argument("--end", type=int, default=2026)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set(DONE.read_text(encoding="utf-8").splitlines()) if DONE.exists() else set()
    seen = set()
    if RAW.exists():
        for line in RAW.read_text(encoding="utf-8").splitlines():
            seen.add(json.loads(line)["link"])

    jobs: list[tuple[str, date, date]] = []
    if "A" in args.phase:
        jobs += [(p, a, b) for a, b in month_windows(args.start, args.end) for p in PHRASES_A]
    if "B" in args.phase:
        jobs += [(f'"cháy rừng" "{prov}"', date(y, 1, 1), min(date(y + 1, 1, 1), date.today()))
                 for y in range(args.start, args.end + 1) for prov in provinces()]
    todo = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}" not in done]
    print(f"{len(jobs)} truy vấn, còn {len(todo)}; đã có {len(seen)} bài", flush=True)
    t0 = time.time()
    with RAW.open("a", encoding="utf-8") as fo, DONE.open("a", encoding="utf-8") as fd:
        for i, (q, a, b) in enumerate(todo, 1):
            items = fetch(q, a, b)
            new = [x for x in items if x["link"] not in seen]
            for x in new:
                seen.add(x["link"])
                fo.write(json.dumps(x, ensure_ascii=False) + "\n")
            fo.flush()
            fd.write(f"{q}|{a}|{b}\n")
            fd.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {q} {a}: {len(items)} bài, mới {len(new)} · tổng {len(seen)} · {time.time() - t0:,.0f}s", flush=True)
            time.sleep(random.uniform(2.0, 4.0))


if __name__ == "__main__":
    main()
