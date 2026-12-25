"""Chuẩn hoá chữ Việt: bỏ dấu, gộp hai kiểu đặt dấu (hoà/hòa), nhận biết câu có dấu hay không."""
from __future__ import annotations

import re
import unicodedata

_TONE = {"òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ", "òe": "oè", "óe": "oé", "ỏe": "oẻ", "õe": "oẽ",
         "ọe": "oẹ", "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ"}


def strip_dia(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def words(s: str) -> str:
    """'TP. Hồ Chí Minh' -> 'tp ho chi minh' (giữ ranh giới từ)."""
    return re.sub(r"[^a-z0-9]+", " ", strip_dia(s)).strip()


def fold(s: str) -> str:
    return words(s).replace(" ", "")


def canon_dia(s: str) -> str:
    """Chữ thường NFC, một kiểu đặt dấu, bỏ mọi ký tự không phải chữ/số — để so tên CÓ dấu."""
    s = unicodedata.normalize("NFC", s).lower()
    for a, b in _TONE.items():
        s = s.replace(a, b)
    return "".join(c for c in s if c.isalnum())


def has_dia(s: str) -> bool:
    s = unicodedata.normalize("NFC", s).lower()
    return strip_dia(s) != unicodedata.normalize("NFD", s)
