"""Hội thoại nhiều lượt → đúng những dạng đầu vào mô hình đã học.

Dữ liệu huấn luyện chỉ có câu hỏi đơn và một kiểu hai lượt (tên trùng → người dùng chọn nơi). Đưa cả lịch sử vào thì mô hình
hay ngừng gọi công cụ ở câu thứ hai. Vì vậy Python quyết định mô hình được thấy gì:
  chọn nơi    câu trước là danh sách nơi, câu này nhắc một nơi trong đó → giữ nguyên lượt đó
  câu nối     "còn ngày kia thì sao?", "Gia Lai" sau khi được hỏi nơi nào → ghép với câu gốc thành một câu
  đổi nơi     "thế Đắk Lắk thì sao?" → chỉ câu này; ngày lấy tiếp từ câu gốc
  câu mới     chỉ câu này; nơi và ngày của câu cũ không được lẫn sang
"""
from __future__ import annotations

import re

from services.assistant import places
from services.assistant.textnorm import words

_FOLLOW = re.compile(r"^(roi |u |uh |a |da )*(con|the|vay)\b|\bthi sao\b")
_FILL = set("the vay roi con ve o tai u uh a da thi sao nhi nhe nao khong ko k hong co chay rung de nguy la bao nhieu do day khu vuc noi nay muc phan tram xac suat ra".split())
_TIME = re.compile(r"\b(hom (nay|qua)|ngay (mai|kia|mot|\d+)|bua (ni|nay|mai)|mai|mot|tuan|thu (hai|ba|tu|nam|sau|bay|\d)|chu nhat|cuoi tuan|\d+ (ngay|hom|bua)( toi| nua)?|thang \d+|nam \d+)\b")
_ASKED = "cho tôi biết xã, huyện, tỉnh"
_ORDINAL = re.compile(r"\b(cai|noi|cho|so|thu|dong) (dau( tien)?|cuoi( cung)?|nhat|hai|ba|bon|tu|nam|\d)\b")


def _listed(text: str) -> list[str]:
    return [m[1].strip() for m in re.finditer(r"^- (.+)$", text, re.M)] if "?" in text else []


def _picks(q: str, options: list[str]) -> bool:
    """Câu này nhắc tên một phần của nơi trong danh sách, hoặc 'cái thứ hai'."""
    w = f" {words(q)} "
    parts = {re.sub(r"^(xa phuong|xa|phuong|huyen|quan|thi xa|tp|tinh) ", "", words(p)) for o in options for p in re.split(r"[,()]", o)}
    return len(w.split()) <= 14 and (any(p and f" {p} " in w for p in parts) or bool(_ORDINAL.search(w)))


def _place(q: str) -> bool:
    """Câu nối có nêu nơi mới không: bỏ từ dẫn và từ cuối (rồi cả mốc thời gian), phần còn lại tra được địa danh."""
    for w in (words(q), _TIME.sub(" ", words(q))):
        t = w.split()
        while t and t[0] in _FILL:
            t.pop(0)
        while t and t[-1] in _FILL:
            t.pop()
        if t and places.resolve(" ".join(t))["status"] in ("ok", "ambiguous", "region", "nation"):
            return True
    return False


def _only_date(q: str) -> bool:
    w = words(q)
    return bool(_TIME.search(w)) and all(x in _FILL for x in _TIME.sub(" ", w).split())


def _join(a: str, b: str) -> str:
    return a.rstrip(" .?!,;") + ", " + b


def view(history: list[dict]) -> tuple[list[dict], list[str]]:
    """(các lượt đưa vào mô hình, các câu người dùng được dùng để đối chiếu nơi/ngày)."""
    if not history:
        return [], []
    cur = history[-1]
    q, before = cur["content"], history[:-1]
    users = [i for i, m in enumerate(before) if m["role"] == "user"]
    alone = [cur], [q]
    if not users:
        return alone
    last = before[-1]["content"] if before[-1]["role"] == "assistant" else ""
    if (opts := _listed(last)) and _picks(q, opts):
        i = users[-1]
        return [*before[i:], cur], [before[i]["content"], q]
    short = len(words(q).split()) <= 10
    asked = _ASKED in last and short and _place(q)  # trợ lý vừa hỏi nơi nào, người dùng gõ tên nơi
    only = _only_date(q)
    other = short and not only and bool(_FOLLOW.search(words(q))) and _place(q)
    if not (asked or only or other):
        return alone
    base = next((before[i]["content"] for i in reversed(users) if not _only_date(before[i]["content"]) or asked), None)  # lùi qua các câu nối chỉ đổi ngày
    if base is None:
        return alone
    if other and not asked:
        return [cur], [base, q]
    return [{"role": "user", "content": _join(base, q)}], [base, q]
