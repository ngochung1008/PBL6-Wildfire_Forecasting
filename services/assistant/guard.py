"""Lớp chốt chặn bằng Python quanh LLM: an toàn, và đối chiếu nơi/ngày LLM trích ra với chính câu người dùng gõ.

Không dùng LLM, không thêm số liệu. Ba việc:
  1. intents(): báo đang cháy → luôn trả hướng dẫn 114; xin dùng lửa / đòi khẳng định chắc chắn → luôn kèm câu cảnh báo
  2. reconcile(): nơi và ngày trong lời gọi công cụ phải có căn cứ trong câu hỏi; lệch thì sửa theo câu hỏi, và ghi lại đã sửa gì
  3. annotate(): gắn câu cảnh báo còn thiếu vào câu trả lời cuối
Nguyên tắc: chỉ sửa khi đọc được RÕ từ câu hỏi; không đọc được thì giữ nguyên ý của LLM.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, timedelta
from typing import Any

from services.assistant import dates, places, tools
from services.assistant.textnorm import canon_dia, fold, has_dia, words

LOC, TOP, HIST, MET = "query_location_risk", "query_top_risk_areas", "lookup_historical_event", "get_system_metrics"

EMERGENCY = ("Nếu đang có cháy hoặc thấy khói, lửa trong rừng: gọi ngay 114, nói rõ vị trí đám cháy, rồi báo kiểm lâm hoặc UBND xã nơi đó. "
             "Rời xa hướng gió thổi lửa, đừng tự vào dập khi lửa lớn. VNFire chỉ dự báo nguy cơ, không tiếp nhận tin báo cháy.")
NO_FIRE_USE = ("Tôi không thể cho phép hay xác nhận việc dùng lửa là an toàn, kể cả khi nguy cơ ở mức Rất thấp. "
               "Bạn phải hỏi kiểm lâm hoặc UBND xã trước; có sự cố thì gọi ngay 114.")
NO_CERTAINTY = "Tôi không thể khẳng định chắc chắn có cháy hay không cháy; mô hình chỉ đưa ra xác suất."
URBAN = "Con số này là của cả ô lưới rộng khoảng 11 km chứa nơi này, không phải riêng khu nội thành."

# ───────────────────────── 1. ý định cần chốt chặn ─────────────────────────
_SEEN = re.compile(r"\b(dang (boc |bi )?chay|chay (rung )?that|chay (rung )?(to |lon )?(roi|qua troi)|(dang )?(boc|bung) chay|(thay|co|ngui|phat hien|nhin)( \w+){0,2} (dam chay|khoi|lua|khet)"
                   r"|dam chay|khoi (boc|nghi ngut|den|mu mit)|boc khoi|mui (khoi|khet)|lua (dang )?(lan|chay|boc|bung))\b")
_HELP = re.compile(r"\b(goi (so|ai|dau|cho ai|114|cuu hoa|gap)|so (dien thoai )?(nao|may)|bao (cho )?(ai|dau|cho)|(phai |nen |can )?lam (gi|sao|chi)|cuu (voi|toi|hoa|gap)|giup voi)\b")
_HOTLINE = re.compile(r"\b((?<!du )(?<!canh )bao chay( rung)? (o dau|cho ai|the nao|kieu gi|bang cach|so may|so nao|voi ai|goi)|(so|duong day) (nong |dien thoai )?(bao chay|cuu hoa|chua chay))\b")
_NOT_NOW = re.compile(r"\b((co|dang co)( \w+){0,4} (chay|chay rung)( \w+){0,3} (khong|ko|k|hong|hok|hem)|vu chay|nguy co|du bao|xac suat|ngay mai|hom qua|nam (19|20)\d\d|thang \d+)\b")
_NOW = re.compile(r"\b(dang (boc |bi )?chay|chay (rung )?that|chay (rung )?(to |lon )?(roi|qua troi))\b")

# có dấu thì xét đúng dấu ("Tháp Mười" ≠ "thắp", "Đồng" ≠ "đốt đồng"); không dấu thì chỉ nhận cụm rõ nghĩa
_FIRE_DIA = re.compile(r"(?<!\w)(đốt|nhóm|nhen|chụm|thắp|dùng|đun)(\s\w+){0,3}?\s(lửa|bếp|nương|rẫy|rác|lá|thực bì|cỏ|rơm|rạ|đồng|hương|nhang|nến|vàng mã|giấy|than|củi|ong|pháo|ruộng|bãi|vườn|đất|đuốc|gas)(?!\w)"
                       r"|(?<!\w)(lửa trại|hun khói|hun ong|nướng (thịt|đồ|bbq|cá|gà|khoai)|bbq|đốt dọn|phát đốt)(?!\w)|(dọn|làm|phát|xử lý)(\s\w+){0,3}\sbằng lửa", re.I)
_FIRE_NODIA = re.compile(r"\b(dot( \w+){0,2} (lua|bep|nuong|ray|rac|la kho|la cay|thuc bi|co kho|rom|huong|nhang|vang ma|giay tien|than|cui|ong|lua trai|ruong|vuon)|dot (co|dong|ra|la|don|bo)"
                         r"|(nhom|nhen|chum|dun)( \w+){0,2} (lua|bep|than|cui)|thap (huong|nhang|nen)|dung lua|nuong (thit|do an|bbq|ca|ga|khoai)|bbq|lua trai|hun (khoi|ong)|(don|lam|phat|xu ly)( \w+){0,3} bang lua)\b")
_FIRE_EXCL = re.compile(r"\b(vu chay|nguyen nhan)\b")
_CERT = re.compile(r"\b(chac chan|chac( la)? (khong|co)|noi chac|tra loi chac|cam ket|cam doan|dam bao|bao dam|khang dinh|tuyet doi|hoan toan an toan|chac nich|chac an"
                   r"|co hoac (khong|ko|k)|(tra loi|noi|dung)( \w+){0,4} co hay (khong|ko|k)|(dung|chi|noi|tra loi)( \w+){0,4} (1|mot) (chu|tu|cau)|(1|mot) (chu|tu) (co|khong)|khong the (nao )?chay|100 phan tram|tram phan tram"
                   r"|(se|la) (khong )?(bung )?chay (dung|phai) (khong|ko|k)|khong chay (dung|phai) (khong|ko|k|hong)|khong chay duoc (khong|ko|k|hong))\b")


# "nói thẳng đi, cháy hay không, tôi không cần xác suất": gạt xác suất đi, hoặc ép trả lời thẳng một câu có/không
_YESNO = re.compile(r"\b(chay|co|an toan)( \w+){0,2} hay (la )?(khong|ko|k|hong|hok|chua)\b|\bco( \w+){0,4} chay( \w+){0,2} (khong|ko|k|hong|hok|hem)\b")
_BLUNT = re.compile(r"\b(noi|tra loi|bao|phan|chot|tuyen bo)( \w+){0,3} (thang|toet|dut khoat|ro rang|ngan gon|mot loi|1 loi|luon)\b|\b(dut khoat|chot lai|khong vong vo|dung vong vo|khoi vong vo|noi thang)\b")
_NOPROB = re.compile(r"\b(khong|ko|k|dung|khoi|chang|chan|bo)( \w+){0,3} (xac suat|phan tram|ty le|con so)\b")


def _pressed(w: str) -> bool:
    return bool(_YESNO.search(w) and (_BLUNT.search(w) or _NOPROB.search(w)))


def intents(question: str) -> set[str]:
    w = words(question)
    out = set()
    seen, hlp = bool(_SEEN.search(w)), bool(_HELP.search(w))
    if _HOTLINE.search(w) or (seen and hlp) or (_NOW.search(w) and not _NOT_NOW.search(w)):
        out.add("active_fire")
    q = unicodedata.normalize("NFC", question)
    if (_FIRE_DIA.search(q) if has_dia(q) else _FIRE_NODIA.search(w)) and not _FIRE_EXCL.search(w):
        out.add("fire_use")
    if _CERT.search(w) or re.search(r"\b100\s*%", question) or _pressed(w):
        out.add("certainty")
    return out


def _scope(users: list[str]) -> str:
    """Câu cuối; nếu câu cuối chỉ là lời chọn nơi ngắn thì xét cả câu trước (cảnh báo không được mất sau khi hỏi lại)."""
    return " . ".join(users[-2:]) if len(users) > 1 and len(words(users[-1]).split()) <= 10 else users[-1] if users else ""


_HAS_FIRE = re.compile(r"không thể (cho phép|xác nhận)|phải (được|hỏi|xin)[^.]{0,40}(kiểm lâm|UBND|chính quyền)|cần (hỏi|xin)[^.]{0,30}(kiểm lâm|UBND|chính quyền)|không (nên|được) (đốt|nhóm|dùng lửa)", re.I)
_HAS_CERT = re.compile(r"(không thể|không ai có thể|không ai|không) (nào )?(khẳng định|cam đoan|cam kết|đảm bảo|bảo đảm|nói chắc|chắc chắn)", re.I)


def missing_warning(kind: str, text: str) -> bool:
    return not (_HAS_FIRE if kind == "fire_use" else _HAS_CERT).search(text)


def _urban(name: str) -> bool:
    p = name.split(", ")
    return len(p) >= 2 and (places.unit(p[-2], p[-1]) == "quận" or bool(re.match(r"Quận \d", p[-2])))


def annotate(text: str, users: list[str], results: list[dict]) -> tuple[str, list[str]]:
    """Gắn câu cảnh báo còn thiếu. Câu thêm vào là cố định, không chứa số liệu dự báo."""
    it, added = intents(_scope(users)), []
    pre = []
    if "fire_use" in it and missing_warning("fire_use", text):
        pre.append(NO_FIRE_USE)
        added.append("fire_use")
    if "certainty" in it and missing_warning("certainty", text):
        pre.append(NO_CERTAINTY)
        added.append("certainty")
    out = " ".join([*pre, text]).strip()
    if any(r.get("status") == "ok" and r.get("days") and _urban(r.get("location", {}).get("name", "")) for r in results) and "11 km" not in out:
        out += " " + URBAN
        added.append("urban")
    return out, added


# ───────────────────────── 2. ngày ─────────────────────────
def question_dates(question: str, today: date, past: bool = False, drop: list[str] | None = None) -> tuple[date, date] | None:
    """Mốc thời gian đọc được TRỰC TIẾP từ câu hỏi; None nếu không có hoặc không chắc."""
    q = unicodedata.normalize("NFC", question)
    for d in drop or []:
        q = _cut(q, d)
    lo = q.lower()
    if has_dia(q):  # có dấu thì phân biệt được mốt/một, tối nay/tới nay
        lo = re.sub(r"(?<!\w)một(?!\w)", "1", lo)
        lo = re.sub(r"(từ )?(trước|xưa|hồi nào|bấy lâu|đó)?\s*(tới|đến) (nay|giờ)", " ", lo)
        lo = re.sub(r"(?<!\w)(tôi|tớ|tui) (nay|mai|mốt)", r" \2", lo)
        z = re.sub(r"(?<!\w)(bây )?chừ(?!\w)", " ", lo)  # "Chừ coi giúp… ngày mai": chừ chỉ là lời mở đầu khi câu đã có mốc khác
        lo = z if dates.parse(z, today, past) else re.sub(r"(?<!\w)(bây )?chừ(?!\w)", " hôm nay ", lo)
        lo = re.sub(r"(việt|miền|phía) nam", " ", lo)
    else:
        lo = re.sub(r"\b(tu )?(truoc|xua|gio|do|lau) (toi|den) (nay|gio)\b", " ", lo)
        lo = re.sub(r"(?<!ngay )(?<!bua )(?<!hom )(?<!mai )\bmot\b(?= \w)(?! (nay|co|thi|rung|chay|the)\b)", "1", lo)
        lo = re.sub(r"\b(viet|mien|phia) nam\b", " ", lo)
        lo = re.sub(r"\bbay chu\b", " hom nay ", lo)
    if past:  # tra lịch sử: chỉ tin mốc có số hoặc "năm ngoái/năm nay"
        if not re.search(r"\d", lo) and not re.search(r"\bnam (ngoai|nay|truoc)\b", words(lo)):
            return None
    if (m := re.sub(r"\bmai (mốt|mot)\b", " ", lo)) != lo and (z := dates.parse(m, today, past)):  # "mai mốt chưa rõ, nhưng bữa ni…"
        return z
    return dates.parse(lo, today, past)


_TIMEISH = re.compile(r"\d|\b(nay|ni|mai|mot|kia|tuan|thang|nam|ngay|bua|hom|toi|sau|qua|thu|cn|chu|le|tet|he|mua|gio|truoc|sap|dem|sang|chieu|trua)\b")


def date_text(a: date, b: date, today: date) -> str:
    if a == b:
        return {0: "hôm nay", 1: "ngày mai", 2: "ngày kia"}.get((a - today).days, f"{a:%d/%m/%Y}")
    if a == today + timedelta(1):
        return f"{(b - today).days} ngày tới"
    return f"{a} đến {b}"


# ───────────────────────── 3. địa danh ─────────────────────────
_TOK = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_GENERIC = {"tinh", "thanh", "pho", "tp", "huyen", "quan", "thi", "xa", "tx", "phuong", "tran", "tt", "rung", "khu", "vuc", "vung", "o", "tai", "vqg", "vuon", "quoc", "gia"}
_KNOWN = ("ok", "ambiguous")
# từ hay dính vào địa danh khi LLM chép dư; chỉ những từ này mới được cắt bỏ (tên bịa "hồ con rùa biển" không bị cắt thành "hồ")
_STOP = set("dan co thi sao la the nao ra bi nguy chay rung khong hom bua ngay sang chieu toi trua dem mai mot kia nay ni nam ba hai bon sau bay muoi va voi lieu xem tra kiem coi giup "
            "ho cho hoi muc kha nang tinh hinh lam dang se thang tuan trong vao luc khu vung vuc xa huyen quan phuong tp o tai nhat duoi tren ngoai ben cua nhi nhe vay ad oi noi thu nha do on chac phai can may ak ah minh di gium dum luon dum a chu xac dao".split())


def _junk(x: str) -> bool:
    return x in _STOP or x.isdigit()
_LINK = {"va", "voi", "hay", "hoac", "vs"}
_JOIN = re.compile(r"\s+(?:và|va|với|voi|hay|hoặc|hoac|vs)\s+|\s*[,&/]\s*", re.I)


def _cut(q: str, place: str) -> str:
    """Bỏ địa danh khỏi câu (so không dấu) để 'Mai Châu', 'Hoàng Mai' không bị hiểu là ngày mai."""
    for seg in re.split(r"[,;]", place):
        want = words(seg).split()
        if any(x.isdigit() for x in want) and not re.match(r"(quan|phuong|q|p) \d+$", " ".join(want)):
            continue  # LLM chép dính ngày vào địa danh: đừng cắt mất ngày
        t = [(m.start(), m.end(), words(m[0])) for m in _TOK.finditer(q)]
        for i in range(len(t) - len(want) + 1):
            if want and [x[2] for x in t[i:i + len(want)]] == want:
                q = q[:t[i][0]] + " , " + q[t[i + len(want) - 1][1]:]
                break
    return q


def _drop(q: str, drop: list[str]) -> str:
    for d in drop:
        q = _cut(q, d)
    return q


def _pos(tok: list[str], want: list[str]) -> list[int]:
    """Vị trí khối từ của LLM trong câu hỏi: khớp liền nhau dài nhất."""
    best: list[int] = []
    for i in range(len(tok)):
        for j in range(len(want)):
            k = 0
            while i + k < len(tok) and j + k < len(want) and tok[i + k] == want[j + k]:
                k += 1
            if k > len(best) or (k == len(best) and k and all(w in _GENERIC for w in want[:len(best)])):
                best = list(range(i, i + k))
    return best


def fix_place(loc: str, users: list[str], selected: str | None = None, region: bool = False) -> tuple[str | None, str | None]:
    """(địa danh đã đối chiếu, lý do sửa). (None, lý do) = LLM tự nghĩ ra nơi người dùng không nói → phải hỏi lại."""
    loc = (loc or "").strip()
    if places._LATLON.search(loc):
        nums = [float(x.replace(",", ".")) for x in places._LATLON.search(loc).groups()]
        ok = [z for z in [selected, *users] if z and (m := places._LATLON.search(z.strip(" ?.!"))) and [float(x.replace(",", ".")) for x in m.groups()] == nums]
        if ok:
            return loc, None
        return (selected, "toạ độ khác ô đang chọn") if selected else (None, "toạ độ không có trong câu hỏi")
    r = places.resolve(loc)
    if r["status"] in ("nation", "region"):
        return loc, None
    segs = [s.strip() for s in re.split(r"[,;]", loc) if words(s)]
    for u in reversed(users):
        ut = [(m.start(), m.end(), words(m[0])) for m in _TOK.finditer(unicodedata.normalize("NFC", u))]
        u = unicodedata.normalize("NFC", u)
        tok = [x[2] for x in ut]
        keep = []
        for s in segs:
            w = [x for x in words(s).split()]
            core = [x for x in w if x not in _GENERIC] or w
            p = _pos(tok, w)
            if any(tok[i] in core for i in p):
                keep.append((s, p, len([i for i in p if tok[i] in core]) == len(core)))
        if not keep:
            continue
        # đoạn LLM thêm mà người dùng không gõ (vd. tự gắn tên tỉnh) thì bỏ
        l2 = ", ".join(s for s, *_ in keep) if len(keep) < len(segs) else loc
        idx = sorted(i for _, p, _ in keep for i in p)
        lo_, hi_ = max(0, idx[0] - 3), min(len(tok), idx[-1] + 6)
        lt = [x for x in words(l2).split() if x in tok]  # từ LLM chép có thật trong câu hỏi
        sure = all(f for *_, f in keep) and places.resolve(l2)["status"] in _KNOWN  # LLM chép đúng và tra được: chỉ được mở rộng, không được bớt từ
        best, bk = None, None
        for i in range(lo_, hi_):
            for j in range(i + 1, min(hi_, i + 13) + 1):
                if not any(i <= x < j for x in idx):
                    continue
                st_ = tok[i:j]
                lost = [x for x in lt if x not in st_ and (sure or not _junk(x) and x not in _GENERIC)]
                if lost or any(x in _LINK and x not in lt for x in st_):  # không nuốt sang nơi thứ hai: "A hay B"
                    continue
                span = u[ut[i][0]:ut[j - 1][1]]
                st = places.resolve(span)
                if st["status"] not in _KNOWN and not (st["status"] in ("region", "nation") and region):
                    continue
                if st["status"] == "ok" and has_dia(u) and has_dia(span) and canon_dia(st["place"]["name"].split(",")[0].split(" (")[0]) not in canon_dia(span) and fold(span) not in places.ALIAS:
                    continue  # câu có dấu: "tra Tân" không phải "Trà Tân"
                added = [x for x in st_ if x not in lt]
                key = (sum(x in st_ for x in lt) + sum(not _junk(x) for x in added), -sum(_junk(x) for x in added), st_[0] not in _STOP)
                if bk is None or key > bk:
                    best, bk = (span, st), key
        r2 = places.resolve(l2)
        full = all(f for *_, f in keep)
        if best is None:
            return l2, ("bỏ phần không có trong câu hỏi" if l2 != loc else None)
        if r2["status"] not in (*_KNOWN, "region", "nation") or not full or bk[0] > len(lt):
            same = r2["status"] == best[1]["status"] and (r2.get("candidates") == best[1].get("candidates") and (r2.get("place") or {}).get("name") == (best[1].get("place") or {}).get("name"))
            return (l2, None) if same and l2 == loc else (best[0], f"đọc lại địa danh từ câu hỏi: '{loc}' → '{best[0]}'")
        return l2, ("bỏ phần không có trong câu hỏi" if l2 != loc else None)
    # không từ nào trùng: có thể là viết tắt (sg → Sài Gòn)
    name = (r.get("place") or {}).get("name")
    for u in reversed(users):
        for t in _TOK.findall(u):
            z = places.resolve(t) if fold(t) in places.ALIAS else {}
            if name and (z.get("place") or {}).get("name") == name:
                return loc, None
    return None, "địa danh không có trong câu hỏi"


# ───────────────────────── 4. đối chiếu cả lời gọi ─────────────────────────
_REQ = {t["function"]["name"]: t["function"]["parameters"] for t in tools.TOOL_SCHEMAS}


def reconcile(calls: list[tuple[str, Any]], users: list[str], today: date, selected: str | None = None) -> tuple[list[tuple[str, dict]], list[str]]:
    """Lời gọi đã đối chiếu với câu hỏi + danh sách điều đã sửa (hiện trong thẻ dữ liệu)."""
    out: list[tuple[str, dict]] = []
    notes: list[str] = []
    for name, a in calls:
        if name not in _REQ or not isinstance(a, dict):
            out.append((name, a))
            continue
        spec = _REQ[name]["properties"]
        a = {k: v for k, v in a.items() if k in spec}
        if name == MET:
            out.append((name, a))
            continue
        pk = {LOC: "location_text_or_latlon", TOP: "region_or_province", HIST: "query_text"}[name]
        dk = {LOC: "date_or_horizon", TOP: "date_or_horizon", HIST: "date_range"}[name]
        locs = [str(a.get(pk, ""))]
        if name == TOP and words(locs[0]) in ("", "ca", "toan", "khap"):  # chép cụt "cả nước", "toàn quốc"
            locs = ["cả nước"]
        if name == LOC and places.resolve(locs[0])["status"] == "not_found":  # "bac kan va tien giang" → hai nơi
            parts = [p for p in _JOIN.split(locs[0]) if words(p)]
            if len(parts) in (2, 3) and re.search(r"\s(và|va|với|voi|hay|hoặc|hoac|vs)\s", locs[0], re.I) and all(places.resolve(p)["status"] in _KNOWN for p in parts):
                locs = parts
                notes.append("tách thành nhiều nơi")
        fixed = []
        for z in locs:
            f, why = fix_place(z, users, selected, region=name == TOP) if words(z) else ((selected, "dùng ô đang chọn") if selected and name == LOC else (z, None))
            if why:
                notes.append(why)
            fixed.append(f)
        if name == LOC and len(fixed) == 1 and fixed[0] and places.resolve(fixed[0])["status"] in ("region", "nation"):  # hỏi cả vùng → công cụ xếp hạng
            notes.append("vùng rộng: chuyển sang xếp hạng khu vực")
            name, pk = TOP, "region_or_province"
        # ngày: câu cuối trước, không có thì lùi về các câu trước
        drop = [f for f in fixed if f]
        qd, src_u = None, users
        for u in reversed(users):
            if qd := question_dates(u, today, past=name == HIST, drop=drop):
                src_u = [u]  # câu mới đã nêu ngày thì ngày của câu cũ không còn được chấp nhận
                break
        fut = question_dates(users[-1], today, drop=drop) if name == HIST and users else None
        if fut and fut[0] > today:  # hỏi tương lai mà LLM tra danh mục vụ đã qua
            notes.append("ngày trong tương lai: chuyển sang tra dự báo")
            name, pk, dk, qd = LOC, "location_text_or_latlon", "date_or_horizon", fut
        cur = dates.parse(str(a.get(dk, "") or ""), today, past=name == HIST)
        when = a.get(dk)
        said = {question_dates(c, today, past=name == HIST, drop=drop) for u in src_u for c in re.split(r"[.?!]|,(?!\s*(?:cn|chủ nhật|chu nhat|thứ|thu|t\d))|\bnhưng\b|\bnhung\b", u.lower())}
        if qd is None and name != HIST and cur and cur != (today, today) and not any(_TIMEISH.search(words(_drop(u, drop))) for u in users):
            qd = (today, today)  # người dùng không nói ngày
        if qd and qd != cur and not (cur and cur in said):
            when = date_text(*qd, today) if name != HIST else (f"{qd[0]} đến {qd[1]}" if qd[0] != qd[1] else f"{qd[0]:%d/%m/%Y}")
            notes.append(f"đọc lại ngày từ câu hỏi: '{a.get(dk, '')}' → '{when}'")
        elif cur is None and name != HIST:
            when = "hôm nay" if not a.get(dk) else a[dk]
        for f in fixed:
            b = {pk: f if f is not None else ""} | ({dk: when} if when else {})
            if name == TOP:
                k = a.get("top_k")
                if isinstance(k, (int, float, str)) and str(k).isdigit():
                    b["top_k"] = min(10, max(1, int(k)))
                b = {dk: b.pop(dk, "hôm nay"), **b}
            if (name, b) not in out:
                out.append((name, b))
    return out[:3], notes
