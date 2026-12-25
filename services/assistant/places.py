"""Giải mã địa danh → ô rừng 0,1°. Không bao giờ tự chọn khi một tên ứng với nhiều nơi.

Nguồn: bảng địa danh sẵn có của trang Tra cứu (63 tỉnh / 710 huyện / 11.163 xã, ranh giới TRƯỚC 7/2025) và bảng ghép
63 → 34 tỉnh (vnfire.admin2025). Xã mới lập sau 7/2025 không có trong bảng → `not_found`, không đoán.

Quy ước:
  * tên tỉnh đứng trần ("Gia Lai") = tỉnh hiện nay (34 đơn vị, gồm cả phần sáp nhập); tên tỉnh cũ ("Kon Tum") = đúng phần
    đất của tỉnh cũ, kèm ghi chú nay thuộc tỉnh nào
  * gõ có dấu thì ưu tiên khớp đúng dấu (Thạnh Hóa ≠ Thanh Hóa); gõ không dấu thì xét mọi tên trùng khi bỏ dấu
  * huyện = các ô chứa tâm ít nhất một xã của huyện đó (xấp xỉ, bảng không có đường ranh giới)
"""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from services.api.routers import lookup_routes as LR
from services.assistant.textnorm import canon_dia, fold, has_dia, words
from vnfire.admin2025 import NEW_TO_OLD, OLD_TO_NEW
from vnfire.regions import REGION_NAMES

OUTSIDE_KM = 150.0  # xa hơn mức này so với mọi ô rừng: coi là ngoài phạm vi hệ thống
CENTRAL = {"hanoi", "hochiminh", "danang", "haiphong", "cantho", "hue"}  # "thành phố X" = đơn vị cấp tỉnh

ALIAS: dict[str, str] = {
    "saigon": "Hồ Chí Minh", "sg": "Hồ Chí Minh", "hcm": "Hồ Chí Minh", "tphcm": "Hồ Chí Minh", "tphochiminh": "Hồ Chí Minh",
    "hcmc": "Hồ Chí Minh", "hn": "Hà Nội", "hue": "Huế", "tthue": "Thừa Thiên Huế", "thuathienhue": "Thừa Thiên Huế",
    "brvt": "Bà Rịa-Vũng Tàu", "daklak": "Đắk Lắk", "daclac": "Đắk Lắk", "darlac": "Đắk Lắk", "dacnong": "Đắk Nông",
    "gialaikontum": "Gia Lai", "bmt": "Buôn Ma Thuột", "banmethuot": "Buôn Ma Thuột", "banme": "Buôn Ma Thuột",
    "buonmethuot": "Buôn Ma Thuột", "dl": "Đà Lạt", "tpdl": "Đà Lạt", "yokdon": "Krông Na, Buôn Đôn, Đắk Lắk",
    "vuonquocgiayokdon": "Krông Na, Buôn Đôn, Đắk Lắk", "uminhha": "U Minh, Cà Mau", "taybacbo": "Tây Bắc",
}
# Hai huyện đảo không có trong bảng địa danh gốc (tâm gần đúng). Không có ô rừng trong lưới.
EXTRA = [("Hoàng Sa", "Hoàng Sa, Đà Nẵng", 16.5, 112.0), ("Trường Sa", "Trường Sa, Khánh Hòa", 8.64, 111.92)]

REGION_ALIAS: dict[str, list[str]] = {
    **{fold(r): [r] for r in REGION_NAMES},
    "taynguyen": ["Tây Nguyên"], "caonguyen": ["Tây Nguyên"], "dongbangsonghong": ["ĐB sông Hồng"], "dbsh": ["ĐB sông Hồng"],
    "dongbangsongcuulong": ["ĐBSCL"], "mientay": ["ĐBSCL"], "taynambo": ["ĐBSCL"], "miendong": ["Đông Nam Bộ"],
    "duyenhainamtrungbo": ["Nam Trung Bộ"], "mientrung": ["Bắc Trung Bộ", "Nam Trung Bộ"],
    "trungbo": ["Bắc Trung Bộ", "Nam Trung Bộ"], "mienbac": ["Tây Bắc", "Đông Bắc", "ĐB sông Hồng"],
    "bacbo": ["Tây Bắc", "Đông Bắc", "ĐB sông Hồng"], "miennam": ["Đông Nam Bộ", "ĐBSCL"], "nambo": ["Đông Nam Bộ", "ĐBSCL"],
    "taybacbo": ["Tây Bắc"], "vungtaybac": ["Tây Bắc"], "dongbacbo": ["Đông Bắc"],
}
NATION = {"canuoc", "toanquoc", "vietnam", "nuocta", "khapcanuoc"}

_LV = {"tinh": 0, "thanh pho": "tp", "tp": "tp", "huyen": 1, "quan": 1, "thi xa": 1, "tx": 1, "xa": 2, "phuong": 2,
       "thi tran": 2, "tt": 2}
_PREFIX = re.compile(r"^(tinh|thanh pho|tp|huyen|quan|thi xa|tx|xa|phuong|thi tran|tt)\s+(.+)$")
_FILLER = re.compile(r"^(vuon quoc gia|vqg|khu bao ton thien nhien|khu bao ton|khu du tru thien nhien|kbttn|kbt|rung (?:quoc gia|dac dung|phong ho|nguyen sinh|gia)|khu rung|khu du lich|kdl"
                     r"|o|tai|khu vuc|khu|vung|quanh|gan|dia ban|dia phan|rung|ben|mien nui|tren|duoi|ngoai|trong|phia|cho|xu|miet|dan|ba con|nguoi dan)\s+(?=\S)")
_LATLON = re.compile(r"(-?\d{1,3}(?:[.,]\d+)?)\s*°?\s*[NnBb]?\s*[,; ]\s*(-?\d{1,3}(?:[.,]\d+)?)\s*°?\s*[EeĐđ]?\s*$")


def _pretty(s: str) -> str:
    s = re.sub(r"(?<=[a-zà-ỹ])(?=\d)", " ", s).replace("(Thịxã)", " (thị xã)").replace("(Thànhphố)", " (thành phố)")
    s = re.sub(r"\b([AUYÔÝ])(?=[A-ZĐ][a-zà-ỹ])", r"\1 ", s)  # "ÝYên", "ALưới", "UMinh" trong bảng gốc
    return s


# Bảng gốc không ghi loại đơn vị cấp huyện; danh sách này chỉ để gọi đúng tên khi hiển thị (mặc định "huyện").
_QUAN = {"Hồ Chí Minh": "Bình Tân|Bình Thạnh|Gò Vấp|Phú Nhuận|Tân Bình|Tân Phú", "Hải Phòng": "Hồng Bàng|Lê Chân|Ngô Quyền|Kiến An|Hải An|Đồ Sơn|Dương Kinh",
         "Hà Nội": "Ba Đình|Hoàn Kiếm|Đống Đa|Hai Bà Trưng|Cầu Giấy|Thanh Xuân|Hoàng Mai|Tây Hồ|Long Biên|Hà Đông|Nam Từ Liêm|Bắc Từ Liêm",
         "Đà Nẵng": "Hải Châu|Thanh Khê|Sơn Trà|Ngũ Hành Sơn|Liên Chiểu|Cẩm Lệ", "Cần Thơ": "Ninh Kiều|Bình Thủy|Cái Răng|Ô Môn|Thốt Nốt"}
_CITY = ("Biên Hòa|Long Khánh|Thủ Dầu Một|Dĩ An|Thuận An|Vũng Tàu|Bà Rịa|Đà Lạt|Bảo Lộc|Buôn Ma Thuột|Pleiku|Gia Nghĩa|Nha Trang|Cam Ranh|Phan Rang-Tháp Chàm|"
         "Phan Thiết|Tuy Hoà|Qui Nhơn|Tam Kỳ|Hội An|Đông Hà|Đồng Hới|Vinh|Sầm Sơn|Tam Điệp|Phủ Lý|Việt Trì|Vĩnh Yên|Phúc Yên|Hạ Long|Cẩm Phả|Uông Bí|Móng Cái|"
         "Sông Công|Điện Biên Phủ|Chí Linh|Cao Lãnh (thành phố)|Sa Đéc|Mỹ Tho|Long Xuyên|Châu Đốc|Rạch Giá|Hà Tiên|Phú Quốc|Vị Thanh|Ngã Bảy|Tân An|Đồng Xoài|Thủ Đức")
_TOWN = ("Hồng Lĩnh|Cửa Lò|Thái Hòa|Hoàng Mai|Bỉm Sơn|Ba Đồn|Hương Trà|Hương Thủy|Điện Bàn|An Nhơn|Sông Cầu|Ninh Hòa|La Gi|Buôn Hồ|An Khê|Ayun Pa|Bình Long|Phước Long|"
         "Bến Cát|Tân Uyên|Trảng Bàng|Hoà Thành|Kiến Tường|Gò Công|Giá Rai|Ngã Năm|Vĩnh Châu|Bình Minh|Tân Châu|Quảng Yên|Đông Triều|Từ Sơn|Mỹ Hào|Phổ Yên|Nghĩa Lộ|"
         "Mường Lay|Quảng Trị|Sơn Tây|Kinh Môn|Phú Mỹ|Chơn Thành|Duy Tiên|Nghi Sơn")


@lru_cache(maxsize=2048)
def unit(name: str, old: str) -> str:
    k = fold(name)
    if k in {fold(x) for x in _QUAN.get(old, "").split("|")}:
        return "quận"
    if k == fold(old) or k in {fold(x) for x in _CITY.split("|")}:
        return "thành phố"
    # thị xã trùng tên với huyện ở tỉnh khác thì gọi trung tính
    if k in {fold(x) for x in _TOWN.split("|")}:
        return "thị xã" if len(table()[(table()["k"] == k) & (table()["level_rank"] == 1)]) == 1 else "huyện/thị xã"
    return "huyện"


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    g = LR._gazetteer()
    if g is None:
        raise RuntimeError("Thiếu data/v4/lookup/gazetteer.parquet")
    g = g[["name", "level_rank", "label", "lat", "lon"]].copy()
    ex = pd.DataFrame([{"name": n, "level_rank": 1, "label": lb, "lat": la, "lon": lo} for n, lb, la, lo in EXTRA
                       if not ((g["name"] == n) & (g["level_rank"] == 1)).any()])
    g = pd.concat([g, ex], ignore_index=True)
    g["name"], g["label"] = g["name"].map(_pretty), g["label"].map(_pretty)
    p = g["label"].str.split(", ")
    # "Ninh Tiến, Ninh Bình, Ninh Bình" (huyện trùng tên tỉnh) → ghi rõ là thành phố
    g["label"] = [f"{x[0]}, TP {x[1]}, {x[2]}" if len(x) == 3 and x[1] == x[2] else s for x, s in zip(p, g["label"])]
    g["old"] = np.where(g["level_rank"] == 0, g["name"], p.str[-1])
    g["dist"] = [x[-2] if len(x) >= 2 and lv else None for x, lv in zip(p, g["level_rank"])]
    g["new"] = [OLD_TO_NEW.get(o, o) for o in g["old"]]
    bare = g["name"].str.replace(r"\s*\(.*\)", "", regex=True)  # "Cao Lãnh (thành phố)" cũng là "Cao Lãnh"
    g["k"], g["kd"] = bare.map(fold), bare.map(canon_dia)
    g["k_old"], g["k_new"], g["k_dist"] = g["old"].map(fold), g["new"].map(fold), g["dist"].fillna("").map(fold)
    c = LR._cells()
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(c["la"], c["lo"]))}
    # ô chứa điểm: tâm ô là bội của 0,1° → làm tròn toạ độ tới 0,1°
    g["cell"] = [key.get((int(np.floor(a * 10 + 0.5)), int(np.floor(o * 10 + 0.5))), -1) for a, o in zip(g["lat"], g["lon"])]
    return g


@lru_cache(maxsize=1)
def _prov_old() -> dict[str, str]:
    return {fold(o): o for o in OLD_TO_NEW}


@lru_cache(maxsize=1)
def _prov_new() -> dict[str, str]:
    return {fold(n): n for n in NEW_TO_OLD}


def cell_at(lat: float, lon: float) -> tuple[int | None, int, float]:
    """(ô chứa điểm hoặc None, ô rừng gần nhất, khoảng cách km tới TÂM ô gần nhất)."""
    c = LR._cells()
    d = LR._km(lat, lon, c["lat_center"], c["lon_center"])
    j = int(np.argmin(d))
    inside = np.nonzero((c["la"].to_numpy() == int(np.floor(lat * 10 + 0.5))) & (c["lo"].to_numpy() == int(np.floor(lon * 10 + 0.5))))[0]
    return (int(inside[0]) if len(inside) else None), j, round(float(d[j]), 1)


@lru_cache(maxsize=1)
def near_label() -> list[str]:
    """Tên 'huyện, tỉnh hiện nay' của xã có tâm gần tâm ô nhất — chỉ để người đọc hình dung ô nằm ở đâu."""
    g = table()
    x = g[g["level_rank"] == 2]
    la, lo, pvs = x["lat"].to_numpy(), x["lon"].to_numpy(), x["new"].to_numpy()
    lb = [f"{d}, {n}" if fold(d) != fold(n) else str(n) for d, n in zip(x["dist"], x["new"])]
    c = LR._cells()
    out = []
    for a, b, pv in zip(c["lat_center"], c["lon_center"], c["province"]):
        d = (la - a) ** 2 + ((lo - b) * np.cos(np.radians(a))) ** 2
        if (pvs == pv).any():  # chỉ lấy xã cùng tỉnh với ô, tránh ghép "huyện tỉnh này, tỉnh kia"
            d = np.where(pvs == pv, d, np.inf)
        out.append(lb[int(np.argmin(d))])
    return out


def _province(name_key: str) -> dict[str, Any] | None:
    """Tỉnh hiện nay hoặc tỉnh cũ theo khoá bỏ dấu."""
    if name_key not in _prov_new() and name_key not in _prov_old():
        return None
    c = LR._cells()
    if name_key in _prov_new():
        n = _prov_new()[name_key]
        olds = [o for o in NEW_TO_OLD[n] if fold(o) != name_key]
        note = f"Tỉnh/thành hiện nay, gồm cả {', '.join(olds)} (cũ)." if olds else None
        cells = np.nonzero((c["province"] == n).to_numpy())[0]
        return {"name": n, "level": "tỉnh", "province": n, "note": note, "cells": cells}
    if name_key in _prov_old():
        o = _prov_old()[name_key]
        n = OLD_TO_NEW[o]
        old = c["province_old"].fillna("").map(fold).to_numpy()
        cells = np.nonzero(old == name_key)[0]
        return {"name": o, "level": "tỉnh cũ", "province": n, "note": f"{o} nay thuộc {n} (từ 01/07/2025).", "cells": cells}
    return None


def _from_row(r: pd.Series) -> dict[str, Any]:
    g = table()
    if r["level_rank"] == 1:
        cc = g[(g["level_rank"] == 2) & (g["dist"] == r["name"]) & (g["old"] == r["old"])]["cell"]
        cells = np.unique(cc[cc >= 0].to_numpy())
        if not len(cells) and r["cell"] >= 0:
            cells = np.array([r["cell"]])
        lv = "huyện"
    else:
        cells = np.array([r["cell"]]) if r["cell"] >= 0 else np.array([], dtype=int)
        lv = "xã"
    note = f"{r['old']} nay thuộc {r['new']} (từ 01/07/2025)." if fold(r["old"]) != fold(r["new"]) else None
    return {"name": r["label"], "level": lv, "province": r["new"], "note": note, "cells": cells,
            "lat": float(r["lat"]), "lon": float(r["lon"])}


@lru_cache(maxsize=1)
def _pool() -> pd.Series:
    g = table()
    return g[g["level_rank"] <= 1].drop_duplicates("k").set_index("k")["label"]


def _cand(rows: pd.DataFrame, limit: int = 6) -> list[str]:
    out = []
    for _, r in rows.sort_values(["level_rank", "label"]).iterrows():
        s = r["label"] if re.match(r"(Quận|Phường) \d", r["label"]) or "(" in r["name"] else f"{unit(r['name'], r['old']) if r['level_rank'] == 1 else 'xã/phường'} {r['label']}"
        s = s if fold(r["old"]) == fold(r["new"]) else f"{s} (nay {r['new']})"
        if s not in out:
            out.append(s)
    return out[:limit]


@lru_cache(maxsize=1)
def _labels() -> tuple[dict[str, int], dict[str, list[int]]]:
    """Nhãn đầy đủ → dòng, để lựa chọn đưa ra khi hỏi lại luôn tra ngược được đúng nơi đó."""
    exact: dict[str, int] = {}
    loose: dict[str, list[int]] = {}
    g = table()
    for i, (nm, old, lb, lv) in enumerate(zip(g["name"], g["old"], g["label"], g["level_rank"])):
        if lv > 0:
            pres = ("", unit(nm, old)) if lv == 1 else ("", "xã", "phường", "thị trấn")
            for p in pres:
                exact.setdefault(canon_dia(p + lb), i)
                loose.setdefault(fold(p + lb), []).append(i)
    return exact, loose


def _by_label(text: str) -> int | None:
    t = re.sub(r"\s*\(nay [^)]*\)", "", text)
    exact, loose = _labels()
    if (i := exact.get(canon_dia(t))) is not None:
        return i
    x = loose.get(fold(t), [])
    return x[0] if len(set(x)) == 1 and not has_dia(t) else None


def _segments(text: str) -> list[str]:
    t = re.sub(r"\([^)]*\)", " ", text)
    t = re.sub(r"(?<!\w)(?:(quận|quan|q)|(phường|phuong|p))[\s.]*(\d{1,2})(?!\w)", lambda m: f"{'Quận' if m[1] else 'Phường'} {m[3]},", t, flags=re.I).rstrip(", ")  # "q1 hcm"
    parts = re.split(r"[,;/]| - |\bthuộc\b|\bthuoc\b|\bở\b|\s(?=(?:tỉnh|tinh|huyện|huyen|thành phố|thanh pho|tp\.?|thị xã|thi xa)\s)", t, flags=re.I)
    return [p.strip(" .") for p in parts if p and p.strip(" .")]


def _strip(seg: str) -> tuple[Any, str, str]:
    """(gợi ý cấp, tên có dấu còn lại, tên bỏ dấu dạng từ)."""
    w = words(seg)
    raw = seg.strip()
    if w.replace(" ", "") in _index()[0]:  # "Tịnh Biên", "Vũng Liêm": cả cụm là tên thật, đừng cắt "tinh"/"vung"
        return (None, raw, w) if not re.match(r"(quan|phuong) \d+$", w) else (_LV[w.split()[0]], raw, w)
    while (m := _FILLER.match(w)) and words(raw.split(" ", len(m.group(1).split()))[-1]):
        raw = raw.split(" ", len(m.group(1).split()))[-1]
        w = words(raw)
        if w.replace(" ", "") in _index()[0]:  # bỏ tiền tố tới khi còn đúng một tên thật
            return None, raw, w
    hint = None
    if m := _PREFIX.match(w):
        n = len(m.group(1).split())
        tok = re.split(r"[\s.]+", raw)
        if m.group(2).isdigit():  # "quận 1", "phường 5": số là một phần của tên
            return _LV[m.group(1)], raw, w
        hint, raw, w = _LV[m.group(1)], " ".join(tok[n:]), m.group(2)
    return hint, raw, w


@lru_cache(maxsize=1)
def _index() -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """khoá bỏ dấu → vị trí dòng (huyện, xã); và cùng khoá sau khi gộp i/y."""
    a: dict[str, list[int]] = {}
    b: dict[str, list[int]] = {}
    g = table()
    for i, (k, lv) in enumerate(zip(g["k"], g["level_rank"])):
        if lv > 0:
            a.setdefault(k, []).append(i)
            b.setdefault(k.replace("y", "i"), []).append(i)
    return a, b


def _match(raw: str, w: str) -> pd.DataFrame:
    g, k = table(), w.replace(" ", "")
    a, b = _index()
    if k not in a:  # Quy/Qui Nhơn, Mỹ/Mĩ: hai cách viết i/y
        return g.iloc[b.get(k.replace("y", "i"), [])]
    hit = g.iloc[a[k]]
    if has_dia(raw):
        ex = hit[hit["kd"] == canon_dia(raw)]
        hit = ex if len(ex) else hit
    return hit


def _qualify(hit: pd.DataFrame, quals: list[str]) -> pd.DataFrame:
    for q in quals:
        k = fold(_strip(q)[1]) if _strip(q)[1] else fold(q)
        k = fold(ALIAS.get(k, k)) if k in ALIAS else k
        # tên tỉnh trong phần bổ nghĩa: tỉnh cũ hoặc tỉnh hiện nay; khớp tỉnh cũ trước (Long An ≠ cả Tây Ninh mới)
        for col in ("k_old", "k_new", "k_dist"):
            m = hit[hit[col] == k]
            if len(m):
                hit = m
                break
        else:
            return hit.iloc[0:0]
    return hit


@lru_cache(maxsize=4096)
def resolve(text: str) -> dict[str, Any]:
    """{'status': ok | ambiguous | not_found | region | nation | missing, ...}"""
    text = re.sub(r"huyện/thị xã", "huyện", re.sub(r"xã/phường", "xã", (text or "").strip(), flags=re.I), flags=re.I)
    if m := _LATLON.search(text):
        la, lo = (float(x.replace(",", ".")) for x in m.groups())
        if 100 <= la <= 115 and 5 <= lo <= 25:
            la, lo = lo, la
        if 5 <= la <= 25 and 100 <= lo <= 116:
            c, _, _ = cell_at(la, lo)
            return {"status": "ok", "place": {"name": f"Ô ({la:g}; {lo:g})".replace(".", ",") + (f" gần {near_label()[c]}" if c is not None else ""), "level": "toạ độ", "province": None, "note": None,
                                              "cells": np.array([c] if c is not None else [], dtype=int), "lat": la, "lon": lo}}
        return {"status": "outside", "query": text}
    if not words(text):
        return {"status": "missing"}
    if "," in text and (i := _by_label(text)) is not None:
        return {"status": "ok", "place": _from_row(table().iloc[i])}
    segs = _segments(text) or [text]
    hint, raw, w = _strip(segs[0])
    k = w.replace(" ", "")
    if k in ALIAS and hint in (None, 0, "tp"):
        al = ALIAS[k]
        if al in ("Tây Bắc",):
            return {"status": "region", "regions": [al], "name": al}
        segs = [*al.split(", "), *segs[1:]]
        raw, w = segs[0], words(segs[0])
        k = w.replace(" ", "")
        if len(segs) == 1 and fold(al) not in _prov_new() and fold(al) not in _prov_old():
            hint = 1
    if k in NATION and hint is None:
        return {"status": "nation", "name": "cả nước"}
    if k in REGION_ALIAS and hint is None:
        return {"status": "region", "regions": REGION_ALIAS[k], "name": raw}
    quals = segs[1:]
    # 1) cấp tỉnh
    if not quals and (hint in (None, 0) or (hint == "tp" and k in CENTRAL)):
        dia_ok = not has_dia(raw) or canon_dia(raw) in {canon_dia(x) for x in [*OLD_TO_NEW, *NEW_TO_OLD]}
        if dia_ok and (pv := _province(k)):
            return {"status": "ok", "place": pv}
    # 2) huyện / xã
    hit = _match(raw, w)
    if not len(hit) and not quals:  # "Châu Thành Long An": tách phần đuôi là tên tỉnh/huyện
        for raw_, w_ in dict.fromkeys([(raw, w), (segs[0], words(segs[0]))]):  # lần hai với cả cụm gốc: "Dân Lực Thanh Hóa" không phải "dân" + "Lực"
            if len(hit):
                break
            tok, rt = w_.split(), re.split(r"\s+", raw_)
            for i in range(1, len(tok)):
                tail = "".join(tok[i:])
                tail = fold(ALIAS.get(tail, tail))
                h2 = _match(" ".join(rt[:i]), " ".join(tok[:i]))
                if not len(h2) and "".join(tok[:i]) in ALIAS:  # "u minh ha ca mau"
                    al2 = ALIAS["".join(tok[:i])].split(",")[0]
                    h2 = _match(al2, words(al2))
                h2 = h2[(h2["k_old"] == tail) | (h2["k_new"] == tail) | (h2["k_dist"] == tail)] if len(h2) else h2
                if len(h2):
                    hit = h2
                    break
    if len(quals) and len(hit):
        hit = _qualify(hit, quals)
    if hint in (1, "tp"):
        hit = hit[hit["level_rank"] == 1]
    elif hint == 2:
        hit = hit[hit["level_rank"] == 2]
    if len(hit) > 1 and hint in (1, "tp"):  # "thị xã Kỳ Anh" ≠ "huyện Kỳ Anh"
        town = hit["name"].str.contains("(", regex=False)
        sel = hit[town] if re.match(r"(thanh pho|tp|thi xa|tx) ", words(segs[0])) else hit[~town] if words(segs[0]).startswith("huyen ") else hit
        hit = sel if len(sel) else hit
    d1 = hit[hit["level_rank"] == 1]
    if len(d1):  # xã trùng tên với chính huyện của nó (Sa Pa, Sa Pa) → lấy huyện
        own = set(zip(d1["k"], d1["old"]))
        hit = hit[(hit["level_rank"] == 1) | ~pd.Series(list(zip(hit["k_dist"], hit["old"])), index=hit.index).isin(own)]
    if len(hit) == 1:
        return {"status": "ok", "place": _from_row(hit.iloc[0])}
    if len(hit) > 1:
        return {"status": "ambiguous", "query": raw, "n_matches": int(len(hit)), "candidates": _cand(hit)}
    pool = _pool()
    near = [pool[x] for x in difflib.get_close_matches(k, pool.index.tolist(), n=3, cutoff=0.8)]
    return {"status": "not_found", "query": text, "suggestions": near}
