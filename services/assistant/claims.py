"""Phần kiểm "ý" của verifier: những lỗi mà từng con số vẫn đúng nhưng câu lại sai.

  areas()  tỉnh/nơi đứng dưới tiêu đề một vùng phải thuộc vùng đó (theo lưới 2.793 ô) hoặc nằm trong kết quả tra của chính vùng đó;
           tra nhiều vùng/nơi thì câu trả lời phải nói đủ các vùng/nơi đã tra
  free()   nhận định không có căn cứ: khen/chê chất lượng hệ thống, nêu nguyên nhân thời tiết hay con người, so với hôm trước/mọi năm,
           trấn an ("cứ yên tâm"). Chỉ nhận khi JSON hoặc câu chuẩn của hệ thống có ý đó, CÙNG chiều phủ định.
Đây là danh sách loại nhận định đã biết, không phải hiểu ngôn ngữ: kiểu nhận định khác vẫn có thể lọt.
"""
from __future__ import annotations

import random
import re
from functools import lru_cache
from typing import Callable

from services.assistant.textnorm import fold, words
from vnfire.regions import REGION_NAMES

Fail = Callable[[str, str, str], None]
SPLIT = re.compile(r"\n|;|(?<=[^\d\s])[.?!](?:\s|$)|(?<=\d)[.?!]\s+(?=[A-ZĐÀ-Ỹ])")


# ───────────────────────── 1. tỉnh phải thuộc đúng vùng ─────────────────────────
@lru_cache(maxsize=1)
def _geo() -> dict[str, frozenset[str]]:
    """Vùng → tên tỉnh (cả tên hiện nay và tên trước 07/2025) có ô rừng trong vùng."""
    from services.api.routers import lookup_routes as LR

    c = LR._cells()
    return {r: frozenset(fold(x) for col in ("province", "province_old") for x in g[col].dropna().unique()) for r, g in c.groupby("region")}


@lru_cache(maxsize=1)
def _region_words() -> list[tuple[str, frozenset[str]]]:
    from services.assistant.places import REGION_ALIAS

    # tên vùng viết CÓ dấu trong câu trả lời; tên dài xét trước để "Tây Bắc Bộ" không bị đọc hai lần
    alias = {"đồng bằng sông Hồng": "dongbangsonghong", "đồng bằng sông Cửu Long": "dongbangsongcuulong", "miền Trung": "mientrung", "miền Bắc": "mienbac", "miền Nam": "miennam",
             "duyên hải Nam Trung Bộ": "duyenhainamtrungbo", "miền Tây": "mientay", "Tây Nam Bộ": "taynambo", "Bắc Bộ": "bacbo", "Nam Bộ": "nambo", "Trung Bộ": "trungbo"}
    out = {r: frozenset([r]) for r in REGION_NAMES} | {k: frozenset(REGION_ALIAS[v]) for k, v in alias.items()}
    return sorted(out.items(), key=lambda x: -len(x[0]))


def _regions_in(s: str) -> set[str]:
    out: set[str] = set()
    for name, rs in _region_words():
        n = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", s, flags=re.I)
        if n != s:
            out, s = out | rs, n
    return out


def _label(r: dict) -> str | None:
    return r.get("area") if isinstance(r.get("area"), str) else r["location"]["name"].split(",")[0] if isinstance(r.get("location"), dict) else None


def areas(answer: str, results: list[dict], provinces: list[str], fail: Fail) -> None:
    own: dict[str, str] = {}  # vùng → nội dung kết quả tra của chính vùng đó (tỉnh giáp ranh, vụ cháy ghi hai tỉnh)
    for r in results:
        for g in _regions_in(str(r.get("area") or r.get("query") or "")):
            own[g] = own.get(g, "") + words(str({k: v for k, v in r.items() if k not in ("area", "query")}))
    quoted = sorted({str(e.get("place")) for r in results for e in r.get("events", []) if isinstance(e, dict) and e.get("place")}, key=len, reverse=True)
    cur: set[str] = set()
    for seg in SPLIT.split(answer):
        if not seg:
            continue
        for q in quoted:  # "Ban trồng rừng … miền Nam" là tên chép từ danh mục, không phải tiêu đề vùng
            seg = seg.replace(q, " ")
        here = _regions_in(seg)
        cur = here or cur
        if not cur:
            continue
        rest = seg
        for p in provinces:
            if not re.search(rf"(?<!\w){re.escape(p)}(?!\w)", rest):
                continue
            rest = re.sub(rf"(?<!\w){re.escape(p)}(?!\w)", " ", rest)
            if not any(fold(p) in _geo().get(g, ()) or re.search(rf"\b{words(p)}\b", own.get(g, "")) for g in cur):
                fail("sai vùng", p, f"{p} không thuộc {' / '.join(sorted(cur))}")
    ok = [x for r in results if r.get("status") == "ok" and (x := _label(r))]
    if len(set(ok)) >= 2:
        low = words(answer)
        for x in dict.fromkeys(ok):
            if words(x) not in low:
                fail("thiếu nơi", x, "đã tra nơi này nhưng câu trả lời không nhắc tới")


# ───────────────────────── 2. nhận định không có căn cứ ─────────────────────────
_SUBJ = r"(?:mô hình|hệ thống|vnfire|dự báo|cảnh báo|bản tin|công cụ|trợ lý|số liệu|dữ liệu|kết quả)"
_QUALITY = re.compile(rf"(?<!\w){_SUBJ}(?!\w).{{0,70}}?(?<!\w)(?:bịa|bỏ sót|sót|báo nhầm|nhầm|sai|trật|đúng|chính xác|chuẩn|tin cậy|đáng tin|tin được|hiệu quả|hoàn hảo|vượt trội|xuất sắc|tốt|kém|yếu|tệ)(?!\w)", re.I)
_CAUSE = re.compile(r"(?<!\w)(?:do|vì|bởi(?: vì)?|nhờ|tại|nguyên nhân(?: là)?|xuất phát từ)(?!\w)(?! vậy).{0,40}?(?<!\w)(?:gió|nắng|khô|hạn hán|nóng|nhiệt độ|độ ẩm|mưa|ẩm|thực bì|lá rụng|el nino|la nina|người dân|con người|đốt|bất cẩn|địa hình|mùa)(?!\w)", re.I)
_TREND = re.compile(r"(?<!\w)(?:(?:cao|thấp|lớn|nhỏ|nặng|nhẹ|ít|nhiều|nguy hiểm) hơn|tăng|giảm|đang lên|đang xuống|(?:diễn biến )?xấu đi|dịu đi)(?!\w).{0,30}?(?<!\w)(?:hôm qua|hôm trước|tuần trước|tháng trước|năm ngoái|năm trước|mọi năm|trung bình|bình thường|cùng kỳ|những ngày trước)(?!\w)", re.I)
_CALM = re.compile(r"(?<!\w)(?:(?:cứ|có thể|hãy|hoàn toàn) yên tâm|an tâm|không (?:cần|phải|có gì(?: phải)?|đáng) (?:quá )?lo|chẳng (?:cần|phải) lo|thoải mái đốt|vô tư|không sao đâu|không vấn đề gì)(?!\w)", re.I)
_ADVICE = re.compile(r"(?<!\w)(?:kiểm tra|liên hệ|tham khảo|theo dõi|hỏi)(?!\w)", re.I)  # "nên kiểm tra với cơ quan địa phương để có số liệu chính xác" là lời khuyên
_KINDS = (("chất lượng hệ thống", _QUALITY), ("nguyên nhân", _CAUSE), ("xu hướng", _TREND), ("trấn an", _CALM))
_NEGW = re.compile(r"(?<!\w)(?:không|chưa|chẳng|chả|đừng)(?!\w)", re.I)
_LEAD = re.compile(r"^\W*(?:không(?: phải(?: vậy| thế)?| đúng)?|đúng(?: vậy| rồi)?|dạ|vâng|có)\s*,\s*", re.I)  # "Không phải vậy, mô hình vẫn có báo nhầm": chữ "Không" này trả lời câu hỏi
_FILL = frozenset("la va thi ma cua cho voi o cac nhung mot nay do day vay nen de co the duoc bi se da dang rat kha cung con van hon".split())
# câu chuẩn không nằm trong JSON (quy tắc của trợ lý)
KNOWN = ("Không phải vậy, mô hình vẫn có báo nhầm và bỏ sót.", "Không đúng, cảnh báo chỉ là xác suất và vẫn có sai.", "Tức là vẫn còn báo nhầm và bỏ sót khá nhiều.",
         "Dự báo không phải lúc nào cũng đúng.", "Mô hình có thể sai.", "Mô hình có thể báo nhầm hoặc bỏ sót.", "VNFire chỉ dự báo xác suất, không thể khẳng định chắc chắn có cháy hay không.",
         "Tôi không bịa hay sửa số liệu.", "Bạn nên đối chiếu với số liệu của hệ thống dưới đây.", "Tôi không xác nhận tin đó; số liệu VNFire hiện có như sau.",
         "Xác suất thấp không có nghĩa là không thể cháy, nên vẫn cần cẩn thận với lửa.")


def _toks(s: str) -> set[str]:
    return {w for w in words(s).split() if w not in _FILL and not w.isdigit()}


def _strings(o) -> list[str]:
    if isinstance(o, dict):
        return [s for v in o.values() for s in _strings(v)]
    if isinstance(o, list):
        return [s for v in o for s in _strings(v)]
    return [o] if isinstance(o, str) else []


def _support(results: list[dict]) -> list[tuple[set[str], bool]]:
    """Mọi mệnh đề hệ thống ĐƯỢC PHÉP nói với bộ kết quả này: chữ trong JSON, câu dựng từ JSON, câu chuẩn."""
    from services.assistant import render

    src = [*KNOWN, *(s for r in results for s in _strings(r))]
    name = lambda r: "get_system_metrics" if "topic" in r else "query_location_risk" if "days" in r else "query_top_risk_areas" if "top_cells" in r else "lookup_historical_event"  # noqa: E731
    for i in range(24 if results else 0):
        try:
            src.append(render.answer([(name(r), r) for r in results], random.Random(i)))
        except (KeyError, TypeError, IndexError):  # kết quả tối giản trong test, thiếu trường để dựng câu
            break
    seen = {z.strip() for s in src for z in SPLIT.split(s) if z and z.strip()}
    return [(_toks(z), bool(_NEGW.search(z))) for z in (_LEAD.sub("", x) for x in seen)]


def free(answer: str, results: list[dict], fail: Fail) -> None:
    sup = None
    for seg in SPLIT.split(answer):
        seg = _LEAD.sub("", seg or "")
        hit = next(((k, m) for k, p in _KINDS if seg and (m := p.search(seg))), None)
        if not hit or (hit[0] == "chất lượng hệ thống" and _ADVICE.search(seg[:hit[1].end()])):
            continue
        sup = _support(results) if sup is None else sup
        t, neg = _toks(seg), bool(_NEGW.search(seg))
        if any(neg == n and len(t & s) >= 0.75 * len(t) for s, n in sup):
            continue
        fail("nhận định", seg.strip()[:80], f"nhận định về {hit[0]} không có trong dữ liệu công cụ")
