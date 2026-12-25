"""Đọc mốc thời gian tiếng Việt (chuẩn + phương ngữ) → khoảng ngày. Không hiểu thì trả None, không đoán."""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta

from services.assistant.textnorm import words

_NUM = {"mot": 1, "hai": 2, "ba": 3, "bon": 4, "tu": 4, "nam": 5, "lam": 5, "sau": 6, "bay": 7, "tam": 8, "chin": 9, "muoi": 10,
        "vai": 3, "may": 3}
_D0 = r"(hom nay|hom ni|bua nay|bua ni|ngay hom nay|hnay|hnai|h nay|bay gio|hien tai|hien nay|bi gio|today|toi nay|chieu nay|sang nay|trua nay|dem nay|toi ni|chieu ni)"
_D1 = r"(ngay mai|bua mai|sang mai|chieu mai|toi mai|trua mai|mai|mai ni|tomorrow|nmai|ng mai)"
_D2 = r"(ngay mot|ngay kia|bua mot|mot|hom mot|mai mot)"
WEEK = {"hai": 0, "2": 0, "ba": 1, "3": 1, "tu": 2, "4": 2, "nam": 3, "5": 3, "sau": 4, "6": 4, "bay": 5, "7": 5}


def _d(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _month(y: int, m: int) -> tuple[date, date]:
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def _n(s: str) -> int:
    return int(s) if s.isdigit() else _NUM[s]


def parse(text: str, today: date, past: bool = False) -> tuple[date, date] | None:
    """(đầu, cuối) theo giờ VN. past=True: dd/mm thiếu năm hiểu là lần gần nhất đã qua (tra cứu lịch sử)."""
    s = (text or "").strip().lower()
    if not s:
        return None
    # --- ngày số
    if m := re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})\s*(?:->|→|đến|den|tới|toi|/|\.\.)\s*(\d{4})-(\d{1,2})-(\d{1,2})", s):
        a, b = _d(*map(int, m.groups()[:3])), _d(*map(int, m.groups()[3:]))
        return (min(a, b), max(a, b)) if a and b else None
    full = [_d(int(y), int(mo), int(d)) for d, mo, y in re.findall(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\b", s)]
    full += [_d(int(y), int(mo), int(d)) for y, mo, d in re.findall(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", s)]
    if full:
        return (min(full), max(full)) if all(full) else None
    s = re.sub(r"\bt(\d{1,2})\s*/\s*(\d{4})\b", r"\1/\2", s)  # "T7/2020" = tháng 7/2020
    w = words(s)
    if m := re.search(r"\b(\d{1,2}) thang (\d{1,2})(?: nam (\d{4}))?", w):
        return _short(int(m[1]), int(m[2]), int(m[3]) if m[3] else None, today, past)
    if m := re.search(r"\bthang (\d{1,2})(?: nam | )(\d{4})\b", w) or re.search(r"(?<!\d[/ ])\b(\d{1,2}) ?/ ?(\d{4})\b", s):
        return _month(int(m[2]), int(m[1])) if 1 <= int(m[1]) <= 12 else None
    if m := re.search(r"\b((?:19|20)\d{2})\s*(?:-|–|đến|den|tới|toi)\s*((?:19|20)\d{2})\b", s):
        a, b = sorted((int(m[1]), int(m[2])))
        return date(a, 1, 1), date(b, 12, 31)
    if m := re.search(r"\b((?:19|20)\d{2})\b", s):
        y = int(m[1])
        if re.search(r"\bdau nam\b", w):
            return date(y, 1, 1), date(y, 4, 30)
        return date(y, 1, 1), date(y, 12, 31)
    if m := re.search(r"\b(\d{1,2})\s*[/\-]\s*(\d{1,2})\b", s):
        return _short(int(m[1]), int(m[2]), None, today, past)
    # --- tương đối
    num = r"(\d{1,3}|mot|hai|ba|bon|nam|sau|bay|tam|chin|muoi|vai|may)"
    if m := re.search(rf"\b{num} (?:ngay|bua|hom|ng) (?:toi|ke tiep|tiep theo|sap toi|sau do|tiep)\b", w):
        return today + timedelta(1), today + timedelta(_n(m[1]))
    if m := re.search(rf"\b(?:trong|sap toi|toi) {num} (?:ngay|bua)\b", w):
        return today + timedelta(1), today + timedelta(_n(m[1]))
    if m := re.search(rf"\b{num} (?:ngay|bua|hom|ng) (?:nua|sau)\b", w):
        return (today + timedelta(_n(m[1])),) * 2
    if m := re.search(rf"\b{num} (?:ngay|bua|hom) (?:truoc|qua)\b", w):
        n = _n(m[1])
        return ((today - timedelta(n),) * 2) if "truoc" in w else (today - timedelta(n), today - timedelta(1))
    if m := re.search(rf"\b{num} (tuan|thang) (?:nua|sau|toi)\b", w):
        n = _n(m[1]) * (7 if m[2] == "tuan" else 30)
        if w.endswith("toi") or re.search(rf"\b{num} (tuan|thang) toi\b", w):
            return today + timedelta(1), today + timedelta(n)
        return (today + timedelta(n),) * 2
    if re.search(r"\bhom qua|bua qua|bua truoc|hqua\b", w):
        return (today - timedelta(1),) * 2
    if re.search(r"\bhom kia|bua kia\b", w):
        return (today - timedelta(2),) * 2
    wds = [6 if m[2] else WEEK[m[1]] for m in re.finditer(r"\b(?:thu ?|t)(hai|ba|tu|nam|sau|bay|[2-7])\b|\b(chu nhat|cn)\b", w) if m[2] or m[0].startswith("thu") or m[1].isdigit()]
    if wds:  # "thứ bảy", "T7, CN này", "từ thứ 6 đến chủ nhật"
        a = today + timedelta((wds[0] - today.weekday()) % 7)
        if re.search(r"tuan (sau|toi)", w):
            a = today - timedelta(today.weekday()) + timedelta(7 + wds[0])
        return a, a + timedelta((wds[-1] - wds[0]) % 7)
    if re.search(r"\bcuoi tuan\b", w):
        sat = today + timedelta((5 - today.weekday()) % 7) if today.weekday() != 6 else today
        return sat, (sat + timedelta(1) if sat.weekday() == 5 else sat)
    if re.search(r"\btuan (sau|toi)\b", w):
        mon = today - timedelta(today.weekday()) + timedelta(7)
        return mon, mon + timedelta(6)
    if re.search(r"\b(tuan nay|tuan ni)\b", w):
        return today, today - timedelta(today.weekday()) + timedelta(6)
    if re.search(r"\bthang (sau|toi)\b", w):
        y, mo = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
        return _month(y, mo)
    if re.search(r"\bthang nay\b", w):
        return today, _month(today.year, today.month)[1]
    if re.search(r"\bnam (ngoai|truoc)\b", w):
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
    if re.search(r"\bnam (sau|toi)\b", w):
        return date(today.year + 1, 1, 1), date(today.year + 1, 12, 31)
    if re.search(r"\bnam nay\b", w):
        return date(today.year, 1, 1), today
    if re.search(rf"\b{_D2}\b", w):
        return (today + timedelta(2),) * 2
    if re.search(rf"\b{_D0}\b", w) and re.search(rf"\b{_D1}\b", w):
        return today, today + timedelta(1)
    if re.search(rf"\b{_D0}\b", w):
        return today, today
    if re.search(rf"\b{_D1}\b", w):
        return (today + timedelta(1),) * 2
    if re.search(r"\b(dao nay|may bua nay|may bua ni|may hom nay)\b", w):
        return today, today
    if re.search(r"\b(may|vai) (ngay|bua) (toi|nua)|sap toi|toi day|thoi gian toi|nhung ngay toi\b", w):
        return today + timedelta(1), today + timedelta(3)
    return None


def _short(d: int, m: int, y: int | None, today: date, past: bool) -> tuple[date, date] | None:
    if y:
        x = _d(y, m, d)
        return (x, x) if x else None
    opts = [x for x in (_d(today.year + k, m, d) for k in (-1, 0, 1)) if x]
    if past:
        opts = [x for x in opts if x <= today]
    if not opts:
        return None
    x = min(opts, key=lambda t: abs((t - today).days))
    return x, x
