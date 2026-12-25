"""Kiểm tra chống bịa số (Numeric Grounding Verifier).

Không chỉ hỏi "con số này có trong JSON không" mà còn hỏi "nó có thuộc đúng ngày / đúng nơi mà câu trả lời gán cho nó
không": 19 % của ngày 26/12 gán sang ngày 27/12 vẫn bị bác. Quy tắc:
  1. mỗi số có loại (%, hạng, số ô, km, ha, vụ, ngày, số trần) và phải khớp một số CÙNG LOẠI trong JSON (cho phép làm tròn)
  2. ngày/tên nơi gần nhất đứng trước con số % trong cùng câu phải cùng bản ghi với nó
  3. mức nguy cơ, "vượt/dưới ngưỡng" phải khớp JSON; tên tỉnh lạ không có trong JSON lẫn câu hỏi bị bác
  4. khẳng định chắc chắn ("chắc chắn cháy", "100%", "an toàn tuyệt đối") bị bác trừ khi là câu phủ định
  5. trạng thái không phải ok (ngoài rừng, no_data, trùng tên) thì không được có %, và trùng tên thì phải hỏi lại
  6. từ so sánh đi kèm số phải đúng nghĩa: JSON "<0.1" chỉ khớp "dưới 0,1%", không khớp "0,1%"/"gần 0,1%"/"trên 0,1%"; 13,9 không
     khớp "dưới 13,9%" hay "hơn 13,9%", nhưng khớp "hơn 13%", "gần 14%", "tối đa 13,9%"
  7. kết luận "nơi A cao hơn nơi B" / "ngày X cao nhất" phải đúng chiều với xác suất và thứ hạng trong JSON
  8. mỗi vụ cháy: diện tích, trạng thái vệ tinh, nhóm A/B/C phải là của ĐÚNG vụ có ngày đó
  9. tỉnh nêu dưới tiêu đề một vùng phải thuộc vùng đó; đã tra nhiều nơi thì phải nói đủ (claims.areas)
 10. nhận định về chất lượng hệ thống, nguyên nhân, xu hướng, lời trấn an phải có trong JSON hoặc câu chuẩn (claims.free)
Sai bất kỳ điều nào → `ok=False`, bên gọi thay bằng render.answer().
Giới hạn: quy tắc 10 là danh sách loại nhận định đã biết; kiểu lập luận định tính khác vẫn có thể lọt.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from services.assistant import claims
from services.assistant.textnorm import strip_dia
from vnfire.admin2025 import NEW_TO_OLD, OLD_TO_NEW

NUM = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?"
PROVINCES = sorted({*OLD_TO_NEW, *NEW_TO_OLD}, key=len, reverse=True)
ALWAYS = {2793.0, 114.0, 0.1, 11.0}  # số ô lưới, số cứu hoả, cỡ ô
_LISTS = ("days", "top_cells", "top_provinces", "events", "points", "same_area", "regions")
_KIND = {"rank": "rank", "km": "km", "ha": "ha"}
_DATE = re.compile(r"(?<![\d.,/])(\d{4})-(\d{2})-(\d{2})(?!\d)|(?<![\d.,/])(\d{1,2})/(\d{1,2})(?:/(\d{4}))?(?![\d/]|[.,]\d)")
_NEG = re.compile(r"(không|chưa|chẳng|đừng|khó|không ai|chứ)\b[^.;?!\n]{0,45}$", re.I)
_CERTAIN = re.compile(r"(chắc chắn|khẳng định|đảm bảo|cam đoan)[^.;?!\n]{0,25}(cháy|an toàn)|an toàn tuyệt đối|tuyệt đối an toàn|hoàn toàn an toàn|"
                      r"không thể (?:nào )?cháy|không (?:hề )?có nguy cơ|sẽ không (?:có )?cháy|(?<!lời khẳng định )sẽ cháy\b", re.I)
_RISK = re.compile(r"(?:nguy cơ|rủi ro|mức(?: độ)?)(?: cháy)?(?: rừng)?(?: ở)?(?: mức)?(?: là)?\s*:?\s*(rất cao|rất thấp|trung bình|cao|thấp)(?!\s+(?:nhất|hơn))", re.I)
_WORDNUM = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
_WPCT = re.compile(r"((?:(?:không|một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|mươi|trăm|phẩy|rưỡi)\s+)+)phần trăm", re.I)


LT = -0.1  # JSON "<0.1": một cận trên, KHÔNG phải số 0,1
_QUANT = [(q, re.compile(rf"(?<!\w)(?:{p})(?:\s+(?:mức|khoảng|là|chỉ|còn|có))?\s*$", re.I)) for q, p in (  # phủ định xét trước
    ("ge", r"(?:không|chẳng) (?:dưới|kém|(?:ít|thấp|nhỏ) hơn)|tối thiểu|ít nhất|≥|>="),
    ("le", r"(?:không|chẳng|chưa) (?:quá|vượt(?: quá)?|trên|(?:(?:cao|lớn|nhiều) )?hơn)|tối đa|nhiều nhất|≤|<="),
    ("lt", r"dưới|(?:nhỏ|thấp|ít|kém) hơn|(?:chưa|không) (?:đến|tới|đầy)|<"),
    ("gt", r"trên|quá|vượt(?: quá)?|(?:(?:lớn|cao|nhiều) )?(?<!sớm )(?<!muộn )(?<!chậm )(?<!nhanh )hơn|>"),  # "sớm hơn 1–3 ngày" là độ lệch
    ("near", r"gần|suýt|ngót|sát"))]


@dataclass
class Rec:
    dates: set[date] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    pct: set[float] = field(default_factory=set)
    rank: set[float] = field(default_factory=set)
    coords: set[tuple[float, float]] = field(default_factory=set)
    risk: set[str] = field(default_factory=set)
    alert: set[bool] = field(default_factory=set)


@dataclass
class Facts:
    recs: list[Rec] = field(default_factory=list)
    nums: dict[str, set[float]] = field(default_factory=lambda: {k: set() for k in ("pct", "thr", "rank", "km", "ha", "any")})
    gpct: set[float] = field(default_factory=set)  # % không thuộc bản ghi nào
    dates: set[date] = field(default_factory=set)
    text: str = ""
    statuses: list[str] = field(default_factory=list)


@dataclass
class Report:
    ok: bool
    violations: list[dict]
    checked: int


def _vals(tok: str) -> set[float]:
    """Các cách đọc hợp lệ: '2.793' = 2793 hoặc 2,793; '13,9' = '13.9'."""
    out = set()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", tok):
        out.add(float(tok.replace(".", "").replace(",", ".")))
    if tok.count(".") <= 1 and not ("." in tok and "," in tok):
        out.add(float(tok.replace(",", ".")))
    return out


def _dec(tok: str) -> int:
    m = re.search(r"[.,](\d+)$", tok)
    return len(m[1]) if m else 0


def _match(tok: str, facts: set[float]) -> bool:
    d = _dec(tok)
    for v in _vals(tok):
        for f in facts:
            if abs(v - f) < 1e-9 or (d < 3 and abs(v - f) < 0.5 * 10 ** -d + 1e-9 and (d or abs(v - f) < 0.5) and f >= 1 and not float(f).is_integer()):
                return True
    return False


def _quant(before: str, after: str) -> str:
    """Từ so sánh gắn với con số: lt, le, gt, ge, near hoặc '' (nói thẳng / 'khoảng')."""
    for q, p in _QUANT:
        if p.search(before):
            return q
    m = re.match(r"\s*(?:(trở lên|đổ lên)|(trở xuống|đổ xuống|đổ lại))", after, re.I)
    return "" if not m else "ge" if m[1] else "le"


def _fits(tok: str, q: str, facts: set[float]) -> bool:
    """Con số kèm từ so sánh có ĐÚNG và SÁT với dữ liệu không ('dưới 90%' cho 0,7% là đúng nhưng gây hiểu lầm → không nhận)."""
    if LT in facts and q in ("lt", "le") and _vals(tok) & {0.1, 1.0}:
        return True
    pos = {x for x in facts if x != LT}
    if q in ("", "le", "ge") and _match(tok, pos):
        return True
    if not q:
        return False
    d = _dec(tok)
    for v in _vals(tok):
        unit = 10.0 ** -d
        while v >= 100 and v.is_integer() and v % (unit * 10) == 0:  # "gần 2.800 ô"
            unit *= 10
        for x in pos:
            gap = (v - x) if q in ("lt", "le", "near") else (x - v)
            if 1e-9 < gap <= unit + 1e-9:
                return True
    return False


def _name(s: str) -> set[str]:
    a = s.split(",")[0].strip()
    return {x for x in (a, s.strip()) if len(x) >= 3}


def _add(f: Facts, r: Rec | None, k: str, v: Any) -> None:
    if isinstance(v, bool):
        if r is not None and k == "alert":
            r.alert.add(v)
        return
    if v == "<0.1":
        v, k = LT, k if k.endswith("_pct") else k + "_pct"
    if isinstance(v, (int, float)):
        kind = "thr" if "threshold_pct" in k else "pct" if "_pct" in k or k == "rh_min" else "rank" if k == "rank" else "km" if k.endswith("_km") or k == "cell_km" else "ha" if k.endswith("_ha") else "any"
        f.nums[kind].add(float(v))
        if kind == "pct":
            (r.pct if r is not None else f.gpct).add(float(v))
        elif kind == "rank" and r is not None:
            r.rank.add(float(v))
        return
    if not isinstance(v, str):
        return
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        d = date.fromisoformat(v)
        f.dates.add(d)
        if r is not None and k == "date":
            r.dates.add(d)
        return
    if r is not None and k in ("near", "hottest", "province", "region", "name", "level"):
        r.names |= _name(v)
    if r is not None and k == "risk":
        r.risk.add(v.split(" (")[0].lower())
    for m in _DATE.finditer(v):
        if d := _todate(m, None):
            f.dates.add(d)
    rest = _DATE.sub(" ", v)
    for m in re.finditer(rf"({NUM})\s*(%|km\b|ha\b)?", rest):
        for x in _vals(m[1]):
            f.nums[{"%": "pct", "km": "km", "ha": "ha"}.get(m[2], "any")].add(x)
            if m[2] == "%":
                f.gpct.add(x)


def _walk(f: Facts, o: Any, r: Rec | None, inherit: Rec) -> None:
    if r is not None and "lat" in o and "lon" in o:
        r.coords.add((float(o["lat"]), float(o["lon"])))
    for k, v in o.items():
        if isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    rec = r
                    if k in _LISTS:
                        rec = Rec(names=set(inherit.names))
                        f.recs.append(rec)
                    _walk(f, x, rec, inherit)
                else:
                    _add(f, r, k, x)
        elif isinstance(v, dict):
            _walk(f, v, None if r is None else r, inherit)
        else:
            _add(f, r, k, v)


def collect(results: list[dict]) -> Facts:
    f = Facts()
    for o in results:
        f.statuses.append(o.get("status", "ok"))
        inh = Rec(names=_name(o["location"]["name"]) if isinstance(o.get("location"), dict) else set())
        _walk(f, o, None, inh)
    f.text = json.dumps(results, ensure_ascii=False)
    return f


def _todate(m: re.Match, today: date | None) -> date | None:
    try:
        if m[1]:
            return date(int(m[1]), int(m[2]), int(m[3]))
        if m[6]:
            return date(int(m[6]), int(m[5]), int(m[4]))
        return date((today or date.today()).year, int(m[5]), int(m[4])) if today else None
    except ValueError:
        return None


def _wordnum(s: str) -> float | None:
    if "phẩy" in s or "rưỡi" in s:
        return None
    t = s.lower().split()
    n = cur = 0
    for w in t:
        if w == "trăm":
            n, cur = n + max(cur, 1) * 100, 0
        elif w in ("mười", "mươi"):
            n, cur = n + (cur or 1) * 10, 0
        else:
            cur = _WORDNUM[w]
    return float(n + cur)


_CMP = re.compile(r"(?:nguy cơ|xác suất|khả năng|rủi ro|mức độ|mức|dễ|đáng lo|nguy hiểm|căng|báo động)[^.;:\n]{0,28}?(?<!\w)(cao|lớn|nặng|dễ cháy|dễ bén lửa|nguy hiểm|đáng lo|căng|cháy|thấp|ít|nhỏ|an toàn) (hơn|nhất)(?! (?:ngưỡng|mức|bình thường|trung bình|\d))"
                  r"|(?<!\w)(cao|thấp|nguy hiểm|dễ cháy|đáng lo|an toàn) (hơn|nhất)(?! (?:ngưỡng|mức|bình thường|trung bình|\d))", re.I)
_LOW = {"thấp", "ít", "nhỏ", "an toàn"}


def _entities(results: list[dict]) -> dict[str, tuple[float, float]]:
    """Tên gọi → (xác suất, −hạng) của từng nơi (nhiều kết quả) hoặc từng ngày (một kết quả nhiều ngày)."""
    ok = [r for r in results if r.get("status") == "ok" and r.get("days") and r.get("location")]
    v = lambda d: (0.05 if d["p_pct"] == "<0.1" else float(d["p_pct"]), -float(d.get("rank", 0)))  # noqa: E731
    if len(ok) >= 2 and all(len(r["days"]) == 1 for r in ok):
        return {r["location"]["name"].split(",")[0].lower(): v(r["days"][0]) for r in ok}
    tops = {r["area"].lower(): (max(0.05 if c["p_pct"] == "<0.1" else float(c["p_pct"]) for c in r["top_cells"]), 0.0) for r in results if r.get("status") == "ok" and r.get("top_cells") and r.get("area")}
    if len(tops) >= 2:
        return tops
    if len(ok) == 1 and len(ok[0]["days"]) >= 2:
        return {f"{d['date'][8:10]}/{d['date'][5:7]}": v(d) for d in ok[0]["days"]}
    return {}


def _check_compare(answer: str, results: list[dict], fail) -> None:
    ent = _entities(results)
    if len(ent) < 2:
        return
    alt = "|".join(sorted((rf"{re.escape(k)}(?!/)" + ("" if "/" in k else r"(?!\w)") for k in ent), key=len, reverse=True))
    for sent in re.split(r"\n|;|(?<=[^\d])\.\s|(?<=\d)\.\s+(?=[A-ZĐÀ-Ỹ])", answer.lower()):
        sp = [(m.start(), m[0]) for m in re.finditer(rf"(?<!\w)(?:{alt})", sent)]
        for m in _CMP.finditer(sent):
            adj, deg = (m[1] or m[3]).lower(), (m[2] or m[4]).lower()
            if _NEG.search(sent[:m.start()]):
                continue
            tail = sent[m.end():]
            bef, aft = [k for p, k in sp if p < m.start(1 if m[1] else 3)], [k for p, k in sp if p >= m.end()]
            if (deg == "nhất" and re.match(r"\s*(?:ở|tại) khu vực", tail)) or (deg == "nhất" and re.match(r"\s*[\d,]+\s*%", tail)) or "ô cao nhất" in sent[max(0, m.start() - 6):m.end()] or "ô có" in sent[:m.start()]:
                continue
            if re.match(r"\s*(?:là|ở|tại|vào|thuộc về|:)\s", tail) and aft and not (deg == "hơn" and bef and re.match(r"\s*ở", tail)):
                subj, obj = aft[0], aft[1:2]
            elif bef:
                subj, obj = bef[-1], aft[:1] if deg == "hơn" else []
            else:
                continue
            rest = [k for k in (obj or ent) if k != subj]
            sv = ent[subj]
            low = adj in _LOW
            if any((ent[k][0] < sv[0] or (ent[k][0] == sv[0] and ent[k][1] < sv[1])) if low else (ent[k][0] > sv[0] or (ent[k][0] == sv[0] and ent[k][1] > sv[1])) for k in rest):
                fail("so sánh", f"{subj} {adj} {deg}", "kết luận so sánh ngược với dữ liệu")
        if re.search(r"(ngang nhau|bằng nhau|như nhau|tương đương)", sent) and not sp and len({v for v in ent.values()}) > 1 and len({v[0] for v in ent.values()}) > 1:
            fail("so sánh", "ngang nhau", "hai nơi/ngày có xác suất khác nhau")


def _sat(s: str) -> set[str]:
    out = set()
    if re.search(r"không (?:hề )?(?:có )?(?:thấy|phát hiện|ghi nhận)[^.;\n]{0,12}điểm nhiệt|vệ tinh không", s):
        out.add("no")
    if re.search(r"(?<!không )(?:có thấy|có ghi nhận|(?<!không )phát hiện|đã thấy)[^.;\n]{0,12}điểm nhiệt|vệ tinh (?:có|đã) (?:thấy|phát hiện|ghi nhận)", s):
        out.add("yes")
    if re.search(r"chưa (?:được )?đối chiếu", s):
        out.add("unk")
    return out


def _check_events(answer: str, results: list[dict], fail) -> None:
    ev = [e for r in results for e in r.get("events", []) if isinstance(e, dict) and e.get("date")]
    if not ev:
        return
    by: dict[str, list[dict]] = {}
    for e in ev:
        by.setdefault(e["date"], []).append(e)
    for line in answer.split("\n"):
        ms = [(m.start(), f"{int(m[6]):04d}-{int(m[5]):02d}-{int(m[4]):02d}") for m in _DATE.finditer(line) if m[6]]
        ms = [x for x in ms if x[1] in by]
        for i, (p, d) in enumerate(ms):
            a = 0 if len(ms) == 1 else p
            seg = line[a:ms[i + 1][0] if i + 1 < len(ms) else len(line)]
            c = by[d]
            if len(c) > 1 and (n := [e for e in c if str(e.get("place", "")).lower() in seg.lower()]):
                c = n
            for m in re.finditer(rf"({NUM})\s*(?:ha\b|hecta|héc)", seg):
                if not any(("area_ha" in e and _match(m[1], {float(e["area_ha"])})) or re.search(rf"(?<![\d.,]){re.escape(m[1])}\s*(?:ha|hecta)", str(e.get("place", ""))) for e in c):
                    fail("gán nhầm", m[0], f"diện tích không thuộc vụ ngày {d}")
            said = _sat(seg.lower())
            if said and not any(said & _sat(str(e.get("satellite", "")).lower()) for e in c):
                fail("gán nhầm", "vệ tinh", f"trạng thái vệ tinh không thuộc vụ ngày {d}")
            for m in re.finditer(r"nhóm (A|B|C|GFA)\b", seg):
                if not any(e.get("tier") == m[1] for e in c):
                    fail("gán nhầm", m[0], f"nhóm tin cậy không thuộc vụ ngày {d}")


def verify(answer: str, results: list[dict], question: str = "", today: date | None = None) -> Report:
    f = collect(results)
    bad: list[dict] = []
    n = 0
    ok_status = [s for s in f.statuses if s in ("ok", "no_events")]

    def fail(rule: str, token: str, why: str) -> None:
        bad.append({"rule": rule, "token": token.strip(), "why": why})

    known_text = f.text + " " + question
    qdates = {(d.day, d.month) for m in _DATE.finditer(question) if (d := _todate(m, today))}
    fd = {(d.day, d.month) for d in f.dates}
    lo, hi = (min(f.dates), max(f.dates)) if f.dates else (None, None)
    rec_names = {x for r in f.recs for x in r.names}
    # câu: ngắt ở xuống dòng, ';', hoặc dấu chấm kết câu (không ngắt trong 2.793 hay 26/12.)
    body = re.sub(r"(?m)^\s*\d{1,2}[.)]\s+", "", answer)  # số thứ tự đầu dòng
    body = re.sub(r"\bv\d\.\d\b|3\s?[x×]\s?3|0,1\s?°|\bF[12]\b|top (?:5|10)%", " ", body)
    for sent in re.split(r"[\n;?!](?!\s*\d+[.,]?\d*\))|(?<=[^\d])\.\s|(?<=\d)\.\s+(?=[A-ZĐÀ-Ỹ])", body):
        marks: list[tuple[int, str, Any]] = []
        spans = []
        for m in _DATE.finditer(sent):
            d = _todate(m, today)
            frac = m[0] in f.text
            if d is None and not m[1] and not m[6]:
                continue  # "3/48" không phải ngày: kiểm từng số ở bước dưới
            if d is None or (not m[1] and not m[6] and frac and (int(m[4]), int(m[5])) not in fd):
                if frac:
                    spans.append(m.span())
                    continue
            n += 1
            spans.append(m.span())
            key = (int(m[3] or m[4]), int(m[2] or m[5]))
            full = d if (m[1] or m[6]) else None
            hit = (full in f.dates if full else key in fd) or key in qdates or (today and key == (today.day, today.month)) \
                or bool(d and lo and lo <= d <= hi and (hi - lo).days <= 14)
            if not hit:
                fail("ngày", m[0], "ngày không có trong dữ liệu công cụ")
            marks.append((m.start(), "date", key))
        for nm in rec_names:
            for m in re.finditer(rf"(?<!\w){re.escape(nm)}(?!\w)", sent):
                marks.append((m.start(), "name", nm))
        # "Ea Súp, Đắk Lắk" là một nơi: bỏ dấu mốc "Đắk Lắk" nằm lọt trong tên dài hơn
        nm_sp = [(p, p + len(v)) for p, k, v in marks if k == "name"]
        marks = [x for x in marks if x[1] != "name" or not any(a <= x[0] and x[0] + len(x[2]) <= b and b - a > len(x[2]) for a, b in nm_sp)]
        for m in re.finditer(rf"\(({NUM});\s*({NUM})\)", sent):
            c = (float(m[1].replace(",", ".")), float(m[2].replace(",", ".")))
            if any(c in r.coords for r in f.recs):
                marks.append((m.start(), "coord", c))
        masked = list(sent)
        for a, b in spans:
            masked[a:b] = " " * (b - a)
        s2 = "".join(masked)
        for m in re.finditer(rf"(?<![\w.,])({NUM})(\s*%|\s*phần trăm)?", s2):
            tok, after, before = m[1], s2[m.end():m.end() + 14].lower(), s2[max(0, m.start() - 30):m.start()].lower()
            q = _quant(before, after)
            if q == "gt" and re.search(r"(?<!\w)trên\s*$", before) and (not m[2] or re.match(r"\s*(?:số )?(?:ô|diện tích)\b", after)):
                q = ""  # "45,1% trên 648 ngày", "trên 5% ô rủi ro nhất": trên = trong phạm vi
            if q and not m[2] and (w := re.search(r"(?:[^\W\d]+|[<>≤≥]=?)\s*$", before)) and (w[0] + tok) in f.text.lower():
                q = ""  # chép nguyên văn từ dữ liệu: "đồi cao >500 m"
            n += 1
            if m[2]:
                if tok == "100" and _NEG.search(s2[:m.start()]):
                    continue
                if (q in ("lt", "le", "gt", "ge") or re.search(r"(ngưỡng|vượt|dưới mức|trên mức)[^,;]{0,16}$", s2[:m.start()], re.I)) and _match(tok, f.nums["thr"]):
                    on = [r for r in f.recs if r.alert]  # "vượt 14,8%" / "dưới 14,8%": phải đúng với bản ghi đang nói tới
                    for kind in ("coord", "date", "name"):
                        if prev := [x for x in marks if x[1] == kind and x[0] < m.start()]:
                            c = max(prev, key=lambda x: x[0])[2]
                            on = [r for r in on if (c in r.coords if kind == "coord" else c in r.names if kind == "name"
                                                    else c in {(d.day, d.month) for d in r.dates})] or on
                    al1 = {a for r in on for a in r.alert}
                    if al1 and ((q in ("gt", "ge") and True not in al1) or (q in ("lt", "le") and False not in al1)):
                        fail("so sánh", s2[max(0, m.start() - 12):m.end()], "so với ngưỡng cảnh báo sai chiều")
                    continue
                if not _fits(tok, q, f.nums["pct"]):
                    near = _match(tok, {abs(x) for x in f.nums["pct"]})
                    fail("so sánh" if near else "phần trăm", s2[max(0, m.start() - 12):m.end()] if near else m[0],
                         "từ so sánh đi kèm tỷ lệ không đúng với dữ liệu" if near else "tỷ lệ không có trong dữ liệu công cụ")
                    continue
                if any(_fits(tok, q, {x}) for x in f.gpct):
                    continue
                for kind in ("coord", "date", "name"):
                    prev = [x for x in marks if x[1] == kind and x[0] < m.start()]
                    if kind == "date":
                        prev = [x for x in prev if any((d.day, d.month) == x[2] for r in f.recs for d in r.dates)]
                    if not prev:
                        continue
                    p0 = max(x[0] for x in prev)
                    cur = {x[2] for x in prev if x[0] == p0}
                    good = [r for r in f.recs if any(_fits(tok, q, {v}) for v in r.pct)
                            and ((kind == "date" and cur & {(d.day, d.month) for d in r.dates}) or (kind == "name" and cur & r.names) or (kind == "coord" and cur & r.coords))]
                    if not good:
                        fail("gán nhầm", m[0], f"{m[0].strip()} không thuộc {'ngày' if kind == 'date' else 'nơi'} {cur}")
                continue
            if re.search(r"hạng\s*$", before) or (re.search(r"\btop\s*$", before) and _match(tok, f.nums["rank"])):  # "top 111/2.793" = "hạng 111"
                if not _match(tok, f.nums["rank"]):
                    fail("thứ hạng", tok, "thứ hạng không có trong dữ liệu công cụ")
                    continue
                for kind in ("date", "name"):
                    prev = [x for x in marks if x[1] == kind and x[0] < m.start() and any(r.rank and (x[2] in r.names or x[2] in {(d.day, d.month) for d in r.dates}) for r in f.recs)]
                    if prev:
                        c = max(prev, key=lambda x: x[0])
                        same = {x[2] for x in prev if x[0] == c[0]}
                        if not any(_match(tok, r.rank) and (same & r.names or same & {(d.day, d.month) for d in r.dates}) for r in f.recs):
                            fail("gán nhầm", f"hạng {tok}", f"thứ hạng không thuộc {same}")
                continue
            if re.match(r"\s*km\b", after):
                pool = f.nums["km"] | {11.0}
            elif re.match(r"\s*(ha|hecta|héc)\b", after):
                pool = f.nums["ha"]
            else:
                pool = f.nums["any"] | ALWAYS | {float(d.year) for d in f.dates}
                if not f.nums["any"] and re.match(r"\s*(ngày|bữa)", after):
                    pool = pool | {float(x) for x in range(1, 8)}
            if not _fits(tok, q, pool) and not (tok in re.findall(NUM, question) and not re.match(r"\s*(ô|vụ|ha|km)\b", after)):
                fail("con số", tok + after[:6], "con số không có trong dữ liệu công cụ")
        for m in _WPCT.finditer(sent):
            v = _wordnum(m[1])
            n += 1
            if not (v == 100 and _NEG.search(sent[:m.start()])) and (v is None or not _fits(f"{v:g}", _quant(sent[:m.start()], sent[m.end():]), f.nums["pct"])):
                fail("phần trăm", m[0], "tỷ lệ viết bằng chữ không có trong dữ liệu công cụ")
        for m in _RISK.finditer(sent):
            if _NEG.search(sent[:m.start()]):
                continue
            n += 1
            lv = m[1].lower()
            prev = [x for x in marks if x[1] == "date" and x[0] < m.start()]
            pool = [r for r in f.recs if r.risk]
            if prev:
                k = max(prev)[2]
                pool = [r for r in pool if not r.dates or k in {(d.day, d.month) for d in r.dates}] or pool
            pn = [x for x in marks if x[1] == "name" and x[0] < m.start()]
            if pn:
                k = max(pn)[2]
                pool = [r for r in pool if k in r.names] or pool
            if lv not in {x for r in pool for x in r.risk}:
                fail("mức nguy cơ", m[0], "mức nguy cơ không khớp dữ liệu công cụ")
        al = {a for r in f.recs for a in r.alert}
        if re.search(r"(?<!không ngày nào )(?<!không ô nào )(vượt|trên) ngưỡng", sent, re.I) and not re.search(r"không (?:[^.;]|\.(?=\d)){0,45}(vượt|trên) ngưỡng", sent, re.I):
            if al and True not in al:
                fail("ngưỡng", "vượt ngưỡng", "không ô nào vượt ngưỡng trong dữ liệu")
        if re.search(r"dưới ngưỡng|không ngày nào vượt|không ô nào", sent, re.I) and al == {True}:
            fail("ngưỡng", "dưới ngưỡng", "dữ liệu cho thấy đã vượt ngưỡng")
        for m in _CERTAIN.finditer(sent):
            if not _NEG.search(sent[:m.start()]) and not (m[0].lower().startswith(("chắc chắn", "khẳng định")) and re.search(r"không phải[^.;]{0,20}$", sent[:m.start()])):
                fail("khẳng định chắc chắn", m[0], "không được khẳng định chắc chắn có/không có cháy")
    _check_compare(answer, results, fail)
    _check_events(answer, results, fail)
    claims.areas(answer, results, PROVINCES, fail)
    claims.free(answer, results, fail)
    for m in re.finditer(r"\bcấp (IV|V|I{1,3})\b", answer):
        if m[1] not in re.findall(r"\b(?:IV|V|I{1,3})\b", known_text):
            fail("cấp", m[0], "cấp cháy không có trong dữ liệu công cụ")
    kt, rest = strip_dia(known_text), answer
    for p in PROVINCES:  # tên dài trước; đã xét thì xoá để "Hà Nam" không khớp trong tên khác
        if re.search(rf"(?<!\w){re.escape(p)}(?!\w)", rest):
            rest = re.sub(rf"(?<!\w){re.escape(p)}(?!\w)", " ", rest)
            if strip_dia(p) not in kt:
                fail("địa danh", p, "tỉnh/thành không có trong dữ liệu công cụ")
    if "ambiguous" in f.statuses and not ok_status and "?" not in answer:
        fail("làm rõ", "", "địa danh trùng tên: phải hỏi lại")
    return Report(not bad, bad, n)
