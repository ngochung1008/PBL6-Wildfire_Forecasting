"""Chặng A (v6): gộp vụ cháy báo chí → catalog sự kiện có ô 0,1°, split, đối chiếu vệ tinh. Chạy ở máy, $0.

Nguồn (CHỈ ĐỌC, không ghi đè):
  * data/v4/raw/press_news/gnews_raw.jsonl + done.txt   — crawler Google News RSS (có thể đang chạy, dòng cuối dở dang bị bỏ qua)
  * data/v4/raw/press_news/wildfires_vn_2000_2026.csv   — 50 vụ người dùng tra ngoài (found_via=gemini → needs_review)
  * data/v4/raw/press_news/manual_seed_events.csv       — vụ người dùng bổ sung sau (schema chuẩn)
  * data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.parquet — catalog cũ 229 vụ
  * data/v4/interim/firms_points.parquet (VIIRS 2012→), modis_points.parquet (MODIS 2000-11→)
  * data/v4/raw/gadm/gadm41_VNM_{2,3}.json.zip          — ranh giới huyện/xã CŨ (trước sáp nhập 2025) để geocode

Ghi ra:
  * data/v4/interim/press_events_v6.parquet + .csv (UTF-8 BOM để mở bằng Excel)
  * data/v4/interim/url_check_cache.json                — kết quả kiểm tra link (chạy lại không gọi mạng lần nữa)
  * reports/v6/stage_a_coverage.json, stage_a_tables.md — độ phủ theo split × vùng, năm, tháng

Sửa tay và duyệt tay (25/12/2026):
  * data/v4/raw/press_news/curation_v6.json  — gộp trùng, loại tin không phải một vụ cháy, thêm cờ, đánh dấu vụ thêm
    sau khi chốt bộ đánh giá (`curated_after_freeze`: không bao giờ vào bộ vụ báo chí của eval_summary_canonical.json)
  * data/v4/raw/press_news/review_log.csv    — nhật ký duyệt tay: needs_review → accepted / rejected

Ngày (25/12/2026): `published_at` = thời điểm đăng (RSS, giờ VN; `pub_time_known` = False khi RSS chỉ có ngày, giờ tròn
00 phút 00 giây). `fire_date` = ngày cháy CHỈ khi tìm được từ tiêu đề / thân bài / từ tương đối / nhập tay / catalog
(`fire_date_source`); KHÔNG bao giờ chép ngày đăng sang ngày cháy. Không biết thì để trống và ghi `fire_date_window`
= [ngày đăng − 3, ngày đăng] (bài hậu quả không tìm được vụ gốc: [ngày đăng − 30, ngày đăng]). `date_ref` = ngày cháy,
hoặc ngày đăng nếu không biết; chỉ dùng để chia split, khử trùng và đối chiếu vệ tinh.

Quy tắc chống rò rỉ: split theo ngày cháy — archive_2000_2011 / train_le2023 / val_2024 / test_2025plus.
Chỉ vụ báo chí split=train_le2023, ngày chính xác tới ngày, không non_forest/multi_site, geocode tới xã (hoặc huyện nhỏ)
mới được đánh dấu train_label_candidate; vẫn phải duyệt (review_status=accepted) trước khi dùng thật.

Chạy:  PYTHONIOENCODING=utf-8 python -X utf8 scripts/press_events_extract.py [--no-urls] [--recheck-urls] [--fetch-bodies]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import email.utils
import hashlib
import html
import json
import re
import sys
import unicodedata
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.admin2025 import NEW_TO_OLD  # noqa: E402
from vnfire.grid import grid_id_010, load_grid  # noqa: E402
from vnfire.regions import REGIONS  # noqa: E402

PRESS = ROOT / "data" / "v4" / "raw" / "press_news"
RAW, DONE = PRESS / "gnews_raw.jsonl", PRESS / "done.txt"
SEED50, SEED_MANUAL = PRESS / "wildfires_vn_2000_2026.csv", PRESS / "manual_seed_events.csv"
CATALOG = ROOT / "data" / "05_multimodal_fusion" / "events" / "vietnam_real_wildfire_catalog_2000_2026.parquet"
VIIRS, MODIS = ROOT / "data" / "v4" / "interim" / "firms_points.parquet", ROOT / "data" / "v4" / "interim" / "modis_points.parquet"
GADM = ROOT / "data" / "v4" / "raw" / "gadm"
OUT = ROOT / "data" / "v4" / "interim" / "press_events_v6.parquet"
URL_CACHE = ROOT / "data" / "v4" / "interim" / "url_check_cache.json"
CURATION, REVIEW_LOG = PRESS / "curation_v6.json", PRESS / "review_log.csv"
REVIEW_STATES = ("needs_review", "accepted", "rejected")
REP = ROOT / "reports" / "v6"
HINDCAST = ROOT / "reports" / "v4" / "hindcast"

SEED_COLS = ["seed_id", "fire_date", "date_precision", "end_date", "province", "province_2025", "district", "commune",
             "place_text", "lat", "lon", "area_ha", "cause_if_known", "title", "source_url", "source_name", "pub_date",
             "found_via", "note"]
# quy tắc người dùng chốt 22/12 cho bộ 50 vụ (khóa = fire_date + tỉnh cũ, vì có 2 dòng cùng ngày)
NON_FOREST = {("2015-03-02", "Đắk Nông"), ("2025-02-10", "Kiên Giang")}
MULTI_SITE = {("2002-04", "Cà Mau"), ("2010-02-12", "Lào Cai; Lai Châu"), ("2010-03-02", "Sơn La"),
              ("2010-06-15", "Hà Tĩnh"), ("2016-04-27", "Cà Mau"), ("2018-06-21", "Nghệ An"),
              ("2024-04-30", "Nghệ An"), ("2025-04-12", "Quảng Ninh"), ("2025-04-12", "Bắc Giang")}
# quy tắc người dùng chốt 22/12 cho 23 vụ gap-fill (manual_seed_events.csv): 2 xã / cụm 35 vụ / 5 điểm cháy cùng lúc
MULTI_SITE_IDS = {"gap_08", "gap_12", "gap_15"}
# tên nước ngoài khớp theo TỪ (\b); "Mỹ", "Pháp", "Úc"… trùng địa danh/từ Việt (Hòa Mỹ Tây, pháp luật) nên chỉ khớp khi
# đứng sau "ở/tại/nước/bang/của"
FOREIGN_RE = re.compile(
    r"\b(australia|california|canada|indonesia|amazon|hy lạp|thổ nhĩ kỳ|siberia|trung quốc|hàn quốc|nhật bản|bolivia|"
    r"brazil|chile|tây ban nha|bồ đào nha|israel|hawaii|los angeles|malaysia|singapore|châu âu|ấn độ|philippines|"
    r"argentina|mexico|italy|nam phi|maui|texas|oregon|quebec|alberta|đười ươi|thế giới|nsw|koala)\b"
    r"|\b(ở|tại|nước|bang|của|xứ)\s+(mỹ|úc|pháp|nga|đức|ý|anh|lào|campuchia|thái lan)\b")
DRILL = ["diễn tập", "giả định", "tập huấn", "hội thảo", "hội nghị", "tuyên truyền", "ra quân", "kế hoạch"]
WARNING_ONLY = ["cảnh báo", "nguy cơ", "cấp cực kỳ nguy hiểm", "cấp v", "cấp iv", "báo động"]
EVENT_WORDS = ["dập tắt", "khống chế", "thiêu rụi", "bùng phát", "cháy lớn", "cháy dữ dội", "ngùn ngụt", "xuyên đêm",
               "vụ cháy", "đám cháy", "cứu hỏa", "chữa cháy", "cháy lan", "cháy rụi", "trắng đêm", "khởi tố"]
# 23/12 (sau Phase A): "chữa cháy"/"cứu hỏa" hay nằm trong cụm "phòng cháy, chữa cháy" → chỉ coi là từ YẾU.
# 25/12: bỏ "nạn nhân", "tử vong", "bỏng", "khởi tố" khỏi từ MẠNH: đó là dấu hiệu bài HẬU QUẢ (classify_article), từng
# làm bài "nạn nhân tử vong" thắng bài báo cháy gốc (vụ Na Sang, Điện Biên 03/04/2026).
STRONG_EVENT = [w for w in EVENT_WORDS if w not in ("chữa cháy", "cứu hỏa", "khởi tố")] + [
    "xảy ra cháy", "xảy ra vụ", "bốc cháy", "đang cháy", "liên tiếp cháy", "liên tiếp xảy ra"]
ADMIN_ONLY = ["kiểm tra", "công điện", "quy định", "đôn đốc", "chỉ đạo", "tăng cường", "chủ động", "triển khai", "dự báo",
              "el niño", "el nino", "mùa khô", "hanh khô", "phương án", "chỉ thị", "yêu cầu", "chuyên trách", "biểu dương",
              "khen thưởng", "an toàn", "giải pháp", "nâng cao", "ứng dụng", "công nghệ", "camera", "flycam", "thiết bị",
              "sẵn sàng", "trực 24/24", "nắng nóng kéo dài", "trọng điểm", "lo cháy", "phòng ngừa", "phòng, chữa cháy"]
URBAN = ["cháy nhà", "cháy xe", "địa chỉ", "chung cư", "nhà dân", "nhà xưởng", "xưởng", "karaoke", "quán", "ki-ốt", "kiot",
         "cửa hàng", "khu trọ", "phòng trọ", "nhà máy", "tàu cá", "ô tô", "bãi rác",
         "thông tin về vụ cháy", "thông tin ban đầu vụ cháy", "số nhà", "ngõ", "khách sạn", "trường thpt", "khu công nghiệp",
         "phế liệu", "nhà thờ"]
ADMIN_ONLY += ["năng lực", "hiểm họa", "thói quen", "dễ cháy", "ngưỡng", "lo ngại", "thực tập", "ứng phó", "củng cố",
               "toàn tỉnh"]
RETRO_RE = re.compile(r"giám định|xử phạt|\btù\b|lãnh án|xét xử|tác phẩm|thắm xanh|động viên|giảm mạnh|số vụ cháy")
# Loại bài (25/12): "report" = bài báo cháy; "followup" = cập nhật hậu quả (thương vong, tố tụng, lễ ghi công) — không
# bao giờ làm bài chính, không cho ngày cháy; "admin" = hành chính / phòng ngừa.
REPORT_RE = re.compile(r"^(cháy|đám cháy|vụ cháy|xảy ra cháy|liên tiếp)|\b(xảy ra (vụ )?cháy|bùng phát|bốc cháy|đang cháy|"
                       r"khống chế|dập tắt|thiêu rụi|cháy lớn|cháy dữ dội|ngùn ngụt|xuyên đêm|trắng đêm|cháy lan|cháy rụi)\b")
FOLLOWUP_RE = re.compile(r"tử vong|nạn nhân|bỏng|cấp cứu|nguy kịch|bị thương|thiệt mạng|hy sinh|khởi tố|truy tố|xét xử|"
                         r"xử phạt|lãnh án|\btù\b|bắt giữ|ghi công|liệt sĩ|truy điệu|thăm hỏi|động viên|hỗ trợ gia đình|"
                         r"khen thưởng|tri ân")
ADMIN_FLAGS = {"admin_or_prevention", "drill_or_meeting", "warning_only", "prevention_only", "risk_only"}


def classify_article(title: str, flags=()) -> str:
    t = (title or "").lower().strip()
    if REPORT_RE.search(t):
        return "report"
    if FOLLOWUP_RE.search(t):
        return "followup"
    if ADMIN_FLAGS & set(flags):
        return "admin"
    return "report"


AGGREGATE = ["cả nước", "tháng đầu năm", "từ đầu năm", "toàn quốc", "các tỉnh", "bắc bộ", "nam bộ", "miền bắc", "miền trung",
             "tây nguyên"]


# ───────────────────────── chuẩn hoá tên ─────────────────────────
def norm(s: str | None) -> str:
    s = unicodedata.normalize("NFC", str(s or "")).lower()
    for a, b in (("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"), ("uỷ", "ủy"), ("uý", "úy"),
                 ("uỳ", "ùy"), ("uỵ", "ụy"), ("đăk", "đắk"), ("dak", "đắk")):
        s = s.replace(a, b)
    return re.sub(r"[\s\-\.'’,]", "", s)


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", norm(s)).replace("đ", "d")
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


ADMIN_PREFIX = re.compile(r"^(thành\s*phố|tp\.?|thị\s*xã|tx\.?|huyện|quận|h\.|xã|phường|thị\s*trấn|tt\.?)\s*", re.I)


def strip_admin(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+cũ$", "", s.strip(" .()"))
    return ADMIN_PREFIX.sub("", s).strip()


PROV_ALIAS = {"tphcm": "hồchíminh", "hcm": "hồchíminh", "sàigòn": "hồchíminh", "huế": "thừathiênhuế",
              "bàrịavũngtàu": "bàrịavũngtàu"}
REGION_OF = {norm(p): r for r, ps in REGIONS.items() for p in ps}


def prov_key(s: str) -> str:
    k = norm(strip_admin(s))
    return PROV_ALIAS.get(k, k)


def region_of(prov_old: str | None) -> str | None:
    return REGION_OF.get(prov_key(prov_old)) if prov_old else None


# ───────────────────────── gazetteer GADM (ranh giới cũ) ─────────────────────────
def load_gazetteer() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import geopandas as gpd

    out = []
    for lv in (2, 3):
        z = GADM / f"gadm41_VNM_{lv}.json.zip"
        g = gpd.read_file(f"zip://{z.as_posix()}!gadm41_VNM_{lv}.json")
        utm = g.to_crs(32648)
        pt = utm.representative_point().to_crs(4326)
        df = pd.DataFrame({"prov": g["NAME_1"].map(prov_key), "prov_name": g["NAME_1"],
                           "dist": g["NAME_2"].map(lambda x: norm(strip_admin(x))), "dist_name": g["NAME_2"],
                           "lat": pt.y.round(4), "lon": pt.x.round(4),
                           "r_km": np.sqrt(utm.area / 1e6 / np.pi).round(1)})
        if lv == 3:
            df["comm"] = g["NAME_3"].map(lambda x: norm(strip_admin(x)))
            df["comm_name"] = g["NAME_3"]
        out.append(df)
    dist, comm = out
    p = gpd.read_file(f"zip://{(GADM / 'gadm41_VNM_2.json.zip').as_posix()}!gadm41_VNM_2.json").dissolve("NAME_1")
    utm = p.to_crs(32648)
    pt = utm.representative_point().to_crs(4326)
    prov = pd.DataFrame({"prov": [prov_key(n) for n in p.index], "prov_name": p.index, "lat": pt.y.round(4).values,
                         "lon": pt.x.round(4).values, "r_km": np.sqrt(utm.area / 1e6 / np.pi).round(1).values})
    return prov, dist, comm


# 25/12: "sang" từng là từ dừng (để cắt "cháy lan sang xã B") nên "xã Na Sang" chỉ còn "Na". Nay chỉ dừng ở "sang" khi
# theo sau là đơn vị hành chính / địa danh, và dừng trước số ("xã Na Sang 4 người bị thương").
COMMUNE_RE = re.compile(r"(?:xã|phường|thị\s*trấn|tt\.)\s+((?:(?!\s+(?:lan|và|giáp|nguy)\b)"
                        r"(?!\s+sang\s+(?:xã|phường|huyện|tỉnh|thị|khu|địa|bản|thôn|rừng|tiểu|vùng)\b)(?!\s+\d)[^,;()/])+)",
                        re.I)
DIST_RE = re.compile(r"(?:TX\.|TP\.|huyện|thị xã|thành phố)\s*([^,;()/]+)", re.I)
OLD_DIST_RE = re.compile(r"huyện\s+([^,;()]+?)\s+cũ", re.I)
OLD_PROV_RE = re.compile(r"tỉnh\s+([^,;()]+?)\s+cũ", re.I)


def split_list(s) -> list[str]:
    return [x.strip() for x in re.split(r"[;/]", str(s or "")) if x.strip() and str(s) != "nan"]


class Geocoder:
    def __init__(self):
        self.prov, self.dist, self.comm = load_gazetteer()
        self.prov_keys = set(self.prov["prov"])
        d = self.dist[(self.dist["dist"].str.len() >= 4) & ~self.dist["dist"].isin(self.prov_keys)]
        self.dist_unique = d[~d["dist"].duplicated(keep=False)]
        c = self.comm[self.comm["comm"].str.len() >= 4]
        self.comm_unique = c[~c["comm"].duplicated(keep=False)]

    def resolve_prov(self, names: list[str]) -> list[str]:
        out = []
        for n in names:
            k = prov_key(n)
            if k in self.prov_keys:
                out.append(k)
            elif n in NEW_TO_OLD:
                out += [prov_key(o) for o in NEW_TO_OLD[n] if prov_key(o) in self.prov_keys]
            else:
                f = [p for p in self.prov_keys if fold(p) == fold(k)]
                out += f
        return list(dict.fromkeys(out))

    def _match(self, df: pd.DataFrame, col: str, name: str) -> pd.DataFrame:
        k = norm(strip_admin(name))
        if len(k) < 3:
            return df.iloc[0:0]
        hit = df[df[col] == k]
        return hit if len(hit) else df[df[col].map(fold) == fold(k)]

    def geocode(self, provs: list[str], dists: list[str], comms: list[str], strict_district: bool = False) -> dict:
        """Ưu tiên: xã (trong huyện gợi ý) → xã (trong tỉnh) → huyện → tỉnh. Trả lat/lon + mức + bán kính sai số."""
        pk = self.resolve_prov(provs)
        if not pk:
            return {"geo_level": "none", "geo_method": "province_not_found"}
        c_in = self.comm[self.comm["prov"].isin(pk)]
        d_in = self.dist[self.dist["prov"].isin(pk)]
        dkeys = []
        for d in dists:
            h = self._match(d_in, "dist", d)
            dkeys += h["dist"].tolist()
        for i, c in enumerate(comms):
            pool = c_in[c_in["dist"].isin(dkeys)] if dkeys else c_in
            h = self._match(pool, "comm", c)
            how = "commune_in_district" if dkeys else "commune_in_province"
            if not len(h) and dkeys and not strict_district:  # strict: ghi chú nêu rõ "huyện X cũ"
                h = self._match(c_in, "comm", c)
                how = "commune_in_province"
            if len(h):
                r = h.iloc[0]
                flags = ["ambiguous_commune"] if len(h) > 1 else []
                if i > 0:
                    flags.append(f"used_commune_#{i + 1}")
                return {"lat": r.lat, "lon": r.lon, "geo_level": "commune", "geo_err_km": r.r_km, "geo_method": how,
                        "province_gadm": r.prov_name, "district_gadm": r.dist_name, "commune_gadm": r.comm_name,
                        "geo_flags": flags}
            h = self._match(d_in, "dist", c)  # tên xã mới trùng tên huyện cũ (vd. Sông Hinh)
            if len(h):
                dkeys = dkeys or h["dist"].tolist()
        for c in comms:  # xã mới chứa trọn tên một xã cũ duy nhất trong tỉnh (vd. "Nam Cửa Việt" ⊃ "Cửa Việt")
            k = fold(strip_admin(c))
            h = c_in[c_in["comm"].map(lambda x: len(x) >= 6 and fold(x) in k and fold(x) != k)]
            if len(h) == 1:
                r = h.iloc[0]
                return {"lat": r.lat, "lon": r.lon, "geo_level": "commune", "geo_err_km": round(r.r_km * 2, 1),
                        "geo_method": "old_commune_contained_in_new_name", "province_gadm": r.prov_name,
                        "district_gadm": r.dist_name, "commune_gadm": r.comm_name,
                        "geo_flags": [f"new_commune_approx:{c}->{r.comm_name}"]}
        if dkeys:
            r = d_in[d_in["dist"] == dkeys[0]].iloc[0]
            return {"lat": r.lat, "lon": r.lon, "geo_level": "district", "geo_err_km": r.r_km, "geo_method": "district",
                    "province_gadm": r.prov_name, "district_gadm": r.dist_name, "geo_flags": []}
        r = self.prov[self.prov["prov"] == pk[0]].iloc[0]
        return {"lat": r.lat, "lon": r.lon, "geo_level": "province", "geo_err_km": r.r_km, "geo_method": "province",
                "province_gadm": r.prov_name, "geo_flags": ["multi_province"] if len(pk) > 1 else []}

    def find_in_text(self, text: str) -> tuple[list[str], list[str]]:
        """Tìm tên tỉnh (cũ + mới) và huyện (trong các tỉnh đó) xuất hiện trong tiêu đề."""
        t = norm(text)
        provs = [r.prov_name for r in self.prov.itertuples() if len(r.prov) >= 5 and r.prov in t]
        for new, olds in NEW_TO_OLD.items():
            if norm(new) in t and len(norm(new)) >= 3 and not any(prov_key(o) in map(prov_key, provs) for o in olds):
                provs += list(olds)
        provs = list(dict.fromkeys(provs))
        if not provs:  # tên huyện duy nhất cả nước (Sa Pa, Đà Lạt, U Minh Thượng…) → suy ra tỉnh
            hit = self.dist_unique[self.dist_unique["dist"].map(lambda k: k in t)]
            hit = hit.loc[hit["dist"].str.len().sort_values(ascending=False).index]  # "U Minh Thượng" thắng "U Minh"
            provs = hit["prov_name"].tolist()[:1]
        inferred = []
        if not provs:  # 25/12: tiêu đề chỉ có tên xã ("Cháy rừng tại xã Na Sang…") → tỉnh + huyện nếu tên xã duy nhất cả nước
            for c in COMMUNE_RE.findall(text):
                hit = self.comm_unique[self.comm_unique["comm"] == norm(strip_admin(c))]
                if len(hit) == 1:
                    provs, inferred = [hit.iloc[0]["prov_name"]], [hit.iloc[0]["dist_name"]]
                    break
        pk = self.resolve_prov(provs)
        d = self.dist[self.dist["prov"].isin(pk) & (self.dist["dist"].str.len() >= 4) & ~self.dist["dist"].isin(pk)]
        d = d.loc[d["dist"].str.len().sort_values(ascending=False).index]
        dists = []
        for r in d.itertuples():  # bỏ tên huyện là chuỗi con của tên dài hơn đã khớp
            if r.dist in t and not any(r.dist in norm(x) for x in dists):
                dists.append(r.dist_name)
        return provs, list(dict.fromkeys(dists + inferred))


# ───────────────────────── nguồn 1: seed (50 vụ + manual) ─────────────────────────
def read_seeds() -> pd.DataFrame:
    rows = []
    if SEED50.exists():
        for i, r in enumerate(csv.DictReader(SEED50.open(encoding="utf-8", newline="")), 1):
            prec = {"exact": "day", "month": "month", "approx": "day"}[r["date_precision"].strip()]
            rows.append({"seed_id": f"G50_{i:02d}", "fire_date": r["fire_date"], "date_precision": prec,
                         "approx_date": r["date_precision"].strip() == "approx", "end_date": None,
                         "province": r["province_old"], "province_2025": r["province_2025"], "district": r["district"],
                         "commune": None, "place_text": r["commune_or_location"],
                         "lat": None, "lon": None, "area_ha": r["approx_area_ha"], "cause_if_known": r["cause_if_known"],
                         "title": r["title"], "source_url": r["source_url"], "source_name": r["source_name"],
                         "pub_date": None, "found_via": "gemini", "note": r["notes"],
                         "_rule_key": (r["fire_date"], r["province_old"])})
    if SEED_MANUAL.exists():
        for r in csv.DictReader(SEED_MANUAL.open(encoding="utf-8-sig", newline="")):
            if not (r.get("source_url") or "").strip():
                print(f"  ! bỏ dòng seed không có source_url: {r.get('seed_id')}")
                continue
            r = {k: (r.get(k) or None) for k in SEED_COLS}
            r["approx_date"] = False
            r["seed_id"] = r["seed_id"] or "M_" + hashlib.md5(r["source_url"].encode()).hexdigest()[:8]
            r["_rule_key"] = None
            rows.append(r)
    return pd.DataFrame(rows)


ALIAS_RE = re.compile(r"\(xã\s+([^()]+?)\s+cũ\),?\s*xã\s+([^,;()]+)", re.I)


def seed_events(geo: Geocoder) -> list[dict]:
    ev = []
    seeds = read_seeds()
    alias = {}  # xã mới (sau 7/2025) → xã cũ, lấy từ ghi chú kiểu "(xã Khánh Sơn cũ), xã Thiên Nhẫn"
    for t in seeds["place_text"].fillna("").tolist() + seeds["note"].fillna("").tolist():
        for old, new in ALIAS_RE.findall(t):
            alias[norm(strip_admin(new))] = strip_admin(old)
    for r in seeds.to_dict("records"):
        text = f"{r['place_text'] or ''} ; {r['note'] or ''}"
        provs = split_list(r["province"])
        m = OLD_PROV_RE.search(text)
        flags = []
        if m:  # vd. "xã Sông Hinh (tỉnh Phú Yên cũ)" → tỉnh cũ thật là Phú Yên
            provs = [m.group(1).strip()]
            flags.append("province_from_note")
        dists = split_list(r["district"]) + [strip_admin(x) for x in DIST_RE.findall(text)]
        comms = [strip_admin(x) for x in COMMUNE_RE.findall(r["commune"] or "")]
        if not comms:  # manual_seed_events.csv ghi tên xã trần ("Tân Mỹ; Tân Thanh")
            comms = [strip_admin(x) for x in split_list(r["commune"])]
        start = re.search(r"khởi phát\s+(?:xã|phường)\s+([^,;()]+)", r["place_text"] or "", re.I)
        comms += ([strip_admin(start.group(1))] if start else []) + [strip_admin(x) for x in COMMUNE_RE.findall(r["place_text"] or "")]
        comms = list(dict.fromkeys(c for c in comms if c))
        for c in list(comms):
            if norm(c) in alias and alias[norm(c)] not in comms:
                comms.append(alias[norm(c)])
                flags.append(f"alias_new_commune:{c}->{alias[norm(c)]}")
        if not split_list(r["district"]) and dists:
            flags.append("district_from_note")
        strict = bool(OLD_DIST_RE.search(text))
        g = geo.geocode(provs, dists, comms, strict_district=strict)
        if strict and g.get("geo_level") == "district":
            flags.append("commune_not_in_old_district")
        if r["lat"] and r["lon"]:
            g.update(lat=float(r["lat"]), lon=float(r["lon"]), geo_level="given_coords", geo_err_km=1.0, geo_method="seed")
        key = r.pop("_rule_key")
        if key in NON_FOREST:
            flags.append("non_forest")
        if (key in MULTI_SITE or r["seed_id"] in MULTI_SITE_IDS or ";" in str(r["district"] or "")
                or ";" in str(r["province"] or "") or ";" in str(r["commune"] or "")):
            flags.append("multi_site")
        if str(r["date_precision"] or "").strip() == "approx":  # 25/12: ngày ước lượng (vd. Nà Tấu "khoảng 05/04")
            r["date_precision"], r["approx_date"] = "day", True
            flags.append("estimated_date")
        if r["date_precision"] == "month":
            fd = pd.Timestamp(r["fire_date"] + "-01")
            win = (fd, fd + pd.offsets.MonthEnd(0))
        else:
            fd = pd.Timestamp(r["fire_date"])
            win = (fd - timedelta(days=7), fd + timedelta(days=7)) if r.get("approx_date") else (fd, fd)
        ev.append({**r, "event_id": r["seed_id"], "origin": "manual_seed", "kind": "press",
                   "province_old_effective": provs[0] if provs else None,
                   "fire_date": fd, "date_method": "manual", "fire_date_source": "manual", "date_ref": fd,
                   "fire_date_window": f"{win[0].date()}/{win[1].date()}", "published_at": r.get("pub_date"),
                   "pub_time_known": False, "article_type": "report", "article_url": r["source_url"], "n_articles": 1,
                   "relevance_score": None, "review_status": "needs_review",
                   **{k: v for k, v in g.items() if k != "geo_flags"}, "flags": flags + g.get("geo_flags", [])})
    return ev


# ───────────────────────── nguồn 2: catalog cũ ─────────────────────────
def _win(a, b=None) -> str:
    a = pd.Timestamp(a)
    b = pd.Timestamp(b) if b is not None and not pd.isna(b) and str(b).strip() not in ("", "None", "nan") else a
    return f"{a.date()}/{max(a, b).date()}"


def catalog_events(grid_prov: dict) -> list[dict]:
    c = pd.read_parquet(CATALOG)
    ev = []
    for r in c.to_dict("records"):
        sat = r["source_type"] == "GFA_Satellite_Verified"
        gid = str(grid_id_010(np.array([r["lat"]]), np.array([r["lon"]]))[0])
        prov = r["province"] if not sat else grid_prov.get(gid)
        ev.append({"event_id": r["event_id"], "origin": "catalog", "kind": "satellite_gfa" if sat else "press",
                   "fire_date": pd.Timestamp(r["start_date"]), "end_date": r["end_date"], "date_precision": "day",
                   "approx_date": False, "date_method": "catalog", "fire_date_source": "catalog",
                   "date_ref": pd.Timestamp(r["start_date"]),
                   "fire_date_window": _win(r["start_date"], r["end_date"]),
                   "article_type": "report" if not sat else None, "province": prov, "province_old_effective": prov,
                   "district": r["district_or_park"], "place_text": r["event_name"], "lat": r["lat"], "lon": r["lon"],
                   "geo_level": "catalog_coords", "geo_err_km": 5.0 if not sat else 10.0, "geo_method": "catalog",
                   "area_ha": r["burned_area_ha"], "title": r["event_name"], "source_url": r["source_url"],
                   "article_url": r["source_url"], "source_name": r["source_type"], "n_articles": 1,
                   "review_status": "auto", "flags": [], "catalog_grid_025": r["grid_id"]})
    return ev


# ───────────────────────── nguồn 3: Google News (chỉ tiêu đề) ─────────────────────────
DATE_IN_TITLE = re.compile(r"(?:ngày|sáng|trưa|chiều|tối|đêm)?\s*(\d{1,2})[/-](\d{1,2})(?![/-]?\d)")


def pretty_name(x: str) -> str:
    """Tên GADM dính chữ ("ĐiệnBiên", "BàRịa-VũngTàu") → có dấu cách ("Điện Biên", "Bà Rịa-Vũng Tàu")."""
    out = []
    for i, ch in enumerate(x or ""):
        if i and ch.isupper() and x[i - 1].islower():
            out.append(" ")
        out.append(ch)
    return "".join(out)


def read_gnews() -> list[dict]:
    rows = []
    if not RAW.exists():
        return rows
    with RAW.open(encoding="utf-8") as f:  # chỉ đọc; dòng cuối có thể đang ghi dở
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def relevance(title: str) -> tuple[int, list[str]]:
    t = " " + title.lower().replace("rừng rực", "") + " "  # "cháy rừng rực" (nhà thờ...) không phải cháy rừng
    flags, s = [], 0
    if "cháy rừng" in t:
        s += 2
    elif "cháy" in t and any(w in t for w in ("rừng", "núi", "đồi", "thực bì", "tràm", "thông")):
        s += 1
    else:
        return -9, ["no_fire_forest"]
    if re.search(r"(\d+([,.]\d+)?|hàng (chục|trăm|nghìn|ngàn))\s*(ha|héc|hecta)", t):
        s += 1
    strong = any(w in t for w in STRONG_EVENT)
    if strong:
        s += 1
    if FOREIGN_RE.search(t):
        s -= 4
        flags.append("foreign")
    if re.search(r"phòng (chống )?cháy|pccc|phòng, chống", t) and not strong:
        s -= 2
        flags.append("prevention_only")
    if any(w in t for w in DRILL):
        s -= 2
        flags.append("drill_or_meeting")
    if any(w in t for w in WARNING_ONLY) and not strong:
        s -= 2
        flags.append("warning_only")
    if any(w in t for w in ADMIN_ONLY) and not strong:
        s -= 3
        flags.append("admin_or_prevention")
    if RETRO_RE.search(t):  # xét xử / giám định / tổng kết: ngày đăng không phải ngày cháy
        s -= 3
        flags.append("retrospective")
    if "nguy cơ" in t and not re.search(r"\d+([,.]\d+)?\s*(ha|héc|hecta)", t):
        s -= 2
        flags.append("risk_only")
    if any(w in t for w in AGGREGATE):
        s -= 3
        flags.append("aggregate_not_single_event")
    if any(w in t for w in URBAN):
        s -= 2
        flags.append("not_wildfire")
    return s, flags


BODY_DATE_RE = re.compile(r"\b(?:ngày|sáng|trưa|chiều|tối|đêm|hôm)\s+(\d{1,2})\s*[/-]\s*(\d{1,2})(?:[/-](\d{4}))?(?![/-]?\d)", re.I)
FIRE_CTX_RE = re.compile(r"cháy|bùng phát|ngọn lửa|khói", re.I)


def date_from_text(text: str | None, pub_d: pd.Timestamp, max_lag: int = 10) -> tuple[pd.Timestamp, str] | None:
    """Ngày cháy trong THÂN bài: mốc đầu tiên dạng "ngày/chiều/… D/M[/YYYY]" có chữ "cháy/lửa/khói" trong ±120 ký tự và
    nằm trong [ngày đăng − max_lag, ngày đăng]. Bài thường nêu ngày xảy ra ngay đoạn đầu. Trả (ngày, đoạn trích) hoặc None."""
    for m in BODY_DATE_RE.finditer(text or ""):
        d, mo = int(m.group(1)), int(m.group(2))
        y = int(m.group(3)) if m.group(3) else pub_d.year
        try:
            cand = pd.Timestamp(date(y, mo, d))
            if not m.group(3) and cand > pub_d + timedelta(days=1):
                cand = pd.Timestamp(date(y - 1, mo, d))
        except ValueError:
            continue
        if not timedelta(0) <= pub_d - cand <= timedelta(days=max_lag):
            continue
        ctx = text[max(0, m.start() - 120): m.end() + 120]
        if FIRE_CTX_RE.search(ctx):
            return cand, re.sub(r"\s+", " ", ctx).strip()
    return None


def _geo_detail(a: dict) -> int:
    return 2 * bool(a["comms"]) + bool(a["dists"])


def _places(a: dict) -> set[str]:
    return {fold(strip_admin(x)) for x in a["dists"] + a["comms"] if len(fold(strip_admin(x))) >= 3}


def _compatible(c: list[dict], a: dict) -> bool:
    """Cùng vụ được khi chưa biết xã/huyện ở một bên, hoặc trùng ít nhất một tên (Na Sang 03/04 ≠ Nà Tấu 05/04)."""
    pa, pc = _places(a), set().union(*(_places(x) for x in c))
    return not (pa and pc) or bool(pa & pc)


def gnews_events(geo: Geocoder, body_fetcher=None) -> tuple[list[dict], dict]:
    """Bài Google News → vụ cháy. Có tiêu đề, và thân bài nếu `body_fetcher(url) -> text | None` lấy được.

    Ngày cháy: tiêu đề ("chiều 3/4") → thân bài → từ tương đối ("hôm qua", "sáng nay") → KHÔNG BIẾT (để trống, không lấy
    ngày đăng). Gộp: bài báo cháy cùng tỉnh, ngày tham chiếu cách nhau ≤ 3 ngày, không mâu thuẫn xã/huyện. Bài hậu quả
    (tử vong, khởi tố, ghi công…) chỉ gắn vào vụ gốc cùng tỉnh đăng trước đó 0–30 ngày; không bao giờ làm bài chính."""
    arts = []
    stats = {"articles": 0, "relevant": 0, "with_province": 0, "followup": 0, "body_dates": 0}
    for r in read_gnews():
        stats["articles"] += 1
        title = re.sub(r"\s+-\s+[^-]+$", "", r["title"] or "")  # bỏ " - Tên báo"
        score, flags = relevance(title)
        if score < 2:
            continue
        stats["relevant"] += 1
        provs, dists = geo.find_in_text(title)
        if not provs:
            continue
        stats["with_province"] += 1
        pub_utc = email.utils.parsedate_to_datetime(r["pub_date"])
        pub = pub_utc + timedelta(hours=7)
        pub_d = pd.Timestamp(pub.date())
        kind = classify_article(title, flags)
        stats["followup"] += kind == "followup"
        fd, how, snippet = None, "none", None
        m = DATE_IN_TITLE.search(title)
        if m and kind != "followup":
            d, mo = int(m.group(1)), int(m.group(2))
            try:
                cand = pd.Timestamp(date(pub_d.year, mo, d))
                if cand > pub_d + timedelta(days=1):
                    cand = pd.Timestamp(date(pub_d.year - 1, mo, d))
                if timedelta(0) <= pub_d - cand <= timedelta(days=10):
                    fd, how = cand, "title_date"
            except ValueError:
                pass
        if fd is None and body_fetcher is not None and kind == "report":
            hit = date_from_text(body_fetcher(r["link"]), pub_d)
            if hit:
                fd, how, snippet = hit[0], "body_date", hit[1][:300]
                stats["body_dates"] += 1
        if fd is None and kind == "report":
            tl = title.lower()
            if any(w in tl for w in ("đêm qua", "hôm qua", "tối qua", "chiều qua")):
                fd, how = pub_d - timedelta(days=1), "relative_word"
            elif any(w in tl for w in ("sáng nay", "trưa nay", "chiều nay", "tối nay", "đang cháy")):
                fd, how = pub_d, "relative_word"
        w = r.get("window") or ["", ""]
        try:
            span = (date.fromisoformat(w[1]) - date.fromisoformat(w[0])).days
        except ValueError:
            span = 0
        arts.append({"title": title, "article_url": r["link"], "source_url": r.get("source_url"),
                     "source_name": r.get("source"), "pub_date": pub_d, "published_at": pub.isoformat(timespec="minutes"),
                     "pub_time_known": not (pub_utc.minute == 0 and pub_utc.second == 0),
                     "fire_date": fd, "fire_date_source": how, "date_snippet": snippet,
                     "ref": fd if fd is not None else pub_d, "article_type": kind,
                     "provs": provs, "dists": dists, "comms": [strip_admin(x) for x in COMMUNE_RE.findall(title)],
                     "score": score, "flags": flags, "origin": "gnews_B" if span > 40 else "gnews_A"})
    pk = lambda a: prov_key(a["provs"][0])  # noqa: E731
    # 1) gộp bài báo cháy → vụ
    clusters: list[list[dict]] = []
    for a in sorted((a for a in arts if a["article_type"] != "followup"), key=lambda a: (pk(a), a["ref"])):
        target = None
        for c in reversed(clusters):
            if pk(c[0]) != pk(a):
                break
            if (a["ref"] - max(x["ref"] for x in c)).days <= 3 and _compatible(c, a):
                target = c
                break
        (target.append(a) if target is not None else clusters.append([a]))
    # 2) bài hậu quả: gắn vào vụ gốc gần nhất đăng trước đó 0–30 ngày; không có thì gộp riêng, đánh dấu followup_only
    orphans = []
    for a in sorted((a for a in arts if a["article_type"] == "followup"), key=lambda a: a["pub_date"]):
        cand = [c for c in clusters if pk(c[0]) == pk(a) and _compatible(c, a)
                and 0 <= (a["pub_date"] - min(x["ref"] for x in c)).days <= 30]
        if cand:
            max(cand, key=lambda c: min(x["ref"] for x in c)).append(a)
        else:
            orphans.append(a)
    oc: list[list[dict]] = []
    for a in sorted(orphans, key=lambda a: (pk(a), a["pub_date"])):
        if oc and pk(oc[-1][0]) == pk(a) and (a["pub_date"] - oc[-1][-1]["pub_date"]).days <= 3 and _compatible(oc[-1], a):
            oc[-1].append(a)
        else:
            oc.append([a])
    ev = []
    for c in clusters + oc:
        reps = [a for a in c if a["article_type"] != "followup"]
        pool = reps or c
        # bài chính: bài báo cháy, đăng sớm nhất, định vị chi tiết nhất, có ngày cháy, điểm liên quan cao
        best = min(pool, key=lambda a: (a["pub_date"], -_geo_detail(a), a["fire_date"] is None, -a["score"]))
        provs = list(dict.fromkeys(p for a in pool for p in a["provs"]))
        dists = list(dict.fromkeys(d for a in c for d in a["dists"]))
        comms = list(dict.fromkeys(x for a in pool for x in a["comms"]))
        g = geo.geocode(provs[:1], dists, comms)
        known = [a for a in reps if a["fire_date"] is not None]
        src = min(known, key=lambda a: a["fire_date"]) if known else None
        fd = src["fire_date"] if src else None
        pub0 = min(a["pub_date"] for a in pool)
        win = (fd, fd) if fd is not None else (pub0 - timedelta(days=3 if reps else 30), pub0)
        flags = sorted({f for a in c for f in a["flags"]}) + g.get("geo_flags", [])
        if len(provs) > 1:
            flags.append("multi_site")
        if not reps:
            flags.append("followup_only")
        eid = "GN_" + hashlib.md5((best["article_url"] or best["title"]).encode()).hexdigest()[:10]
        ev.append({"event_id": eid, "origin": best["origin"], "kind": "press", "fire_date": fd, "date_precision": "day",
                   "approx_date": fd is None, "date_method": src["fire_date_source"] if src else "unknown",
                   "fire_date_source": src["fire_date_source"] if src else "none", "date_ref": fd if fd is not None else pub0,
                   "fire_date_window": f"{win[0].date()}/{win[1].date()}", "date_snippet": src["date_snippet"] if src else None,
                   "pub_date": pub0, "published_at": best["published_at"], "pub_time_known": best["pub_time_known"],
                   "article_type": "report" if reps else "followup_only", "n_followups": len(c) - len(reps),
                   "province": pretty_name(provs[0]), "province_old_effective": pretty_name(provs[0]),
                   "district": "; ".join(pretty_name(d) for d in dists) or None,
                   "commune": "; ".join(comms) or None,
                   "title": best["title"], "article_url": best["article_url"], "source_url": best["source_url"],
                   "source_name": best["source_name"], "n_articles": len(c), "relevance_score": best["score"],
                   "review_status": "needs_review", **{k: v for k, v in g.items() if k != "geo_flags"}, "flags": flags})
    stats["events"] = len(ev)
    return ev, stats


# ───────────────────────── kiểm tra link ─────────────────────────
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"


def _place_keys(e: dict) -> list[str]:
    """Địa danh của vụ (tỉnh, huyện, xã) để dò trong THÂN bài, không chỉ tiêu đề (vd. bài VTV gap_17 đặt tiêu đề
    về Lai Châu nhưng thân bài có vụ Điện Biên)."""
    out = []
    for c in ("province", "district", "commune"):
        out += [fold(strip_admin(x)) for x in split_list(e.get(c))]
    return sorted({k for k in out if len(k) >= 4})


def _fetch_text(url: str, skip_hosts: tuple[str, ...] = ()) -> str | None:
    """Chữ của trang (bỏ thẻ HTML, giữ dấu và dấu cách) để dò địa danh / ngày cháy trong thân bài. Trả None nếu lỗi
    hoặc trang cuối thuộc `skip_hosts` (link Google News chưa giải được về bài gốc)."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "vi"})
        with urllib.request.urlopen(req, timeout=10) as r:
            if any(h in r.geturl() for h in skip_hosts):
                return None
            body = r.read(1_500_000).decode("utf-8", "replace")
    except Exception:
        return None
    body = re.sub(r"<script.*?</script>|<style.*?</style>", " ", body, flags=re.S | re.I)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", body))).strip()


def _fetch_article_text(url: str) -> str | None:
    return _fetch_text(url, skip_hosts=("news.google.com",))


def _fetch_body(url: str) -> str | None:
    t = _fetch_text(url)
    return None if t is None else fold(t)


def _fetch(url: str) -> dict:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "vi"})
        with urllib.request.urlopen(req, timeout=7) as r:
            body = r.read(400_000).decode("utf-8", "replace")
            st, final = r.status, r.geturl()
    except urllib.error.HTTPError as e:
        return {"http_status": e.code, "page_title": None}
    except Exception as e:  # timeout, DNS, SSL…
        return {"http_status": None, "error": type(e).__name__, "page_title": None}
    m = re.search(r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)', body) or \
        re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:title', body) or \
        re.search(r"<title[^>]*>(.*?)</title>", body, re.S | re.I)
    return {"http_status": st, "final_url": final, "page_title": html.unescape(m.group(1)).strip() if m else None,
            "checked_at": datetime.now().isoformat(timespec="seconds")}


def check_urls(events: list[dict], recheck: bool, offline: bool) -> None:
    cache = json.loads(URL_CACHE.read_text(encoding="utf-8")) if URL_CACHE.exists() else {}
    want = [e for e in events if e["origin"] == "manual_seed" or (e["origin"] == "catalog" and e["kind"] == "press")]
    todo = [] if offline else sorted({e["source_url"] for e in want
                                      if e["source_url"] and (recheck or e["source_url"] not in cache)})
    if todo:
        print(f"  kiểm tra {len(todo)} link (timeout 7 s, 8 luồng)…", flush=True)
        with cf.ThreadPoolExecutor(8) as ex:
            for u, res in zip(todo, ex.map(_fetch, todo)):
                cache[u] = res
        URL_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    # thân bài: chỉ cho manual_seed, cache theo URL (khoá body_hits); địa danh nào xuất hiện trong thân bài
    seeds = [e for e in want if e["origin"] == "manual_seed" and e["source_url"]]
    todo_b = [] if offline else [e for e in seeds if recheck or "body_date" not in cache.get(e["source_url"], {})]
    if todo_b:
        print(f"  dò địa danh trong thân bài {len(todo_b)} link…", flush=True)
        with cf.ThreadPoolExecutor(6) as ex:
            for e, text in zip(todo_b, ex.map(_fetch_text, [e["source_url"] for e in todo_b])):
                ent = cache.setdefault(e["source_url"], {})
                body = None if text is None else fold(text)
                ent["body_hits"] = None if body is None else [k for k in _place_keys(e) if k in body]
                ent["body_keys"] = _place_keys(e)
                pub = pd.Timestamp(e.get("pub_date") or e["fire_date"])
                hit = date_from_text(text, pub) if text else None
                ent["body_date"] = None if hit is None else str(hit[0].date())
                ent["body_date_snippet"] = None if hit is None else hit[1][:300]
        URL_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    for e in want:
        res = cache.get(e["source_url"], {})
        if e["origin"] == "manual_seed":
            bh = res.get("body_hits")
            e["body_place_match"] = None if bh is None else ";".join(bh) or "none"
            e["body_fire_date"] = res.get("body_date")
            if res.get("body_date") and e.get("date_precision") == "day" and res["body_date"] != str(pd.Timestamp(e["fire_date"]).date()):
                e["flags"].append("body_date_mismatch")  # để người duyệt xem lại, không tự sửa ngày
        e["http_status"] = res.get("http_status")
        e["page_title"] = res.get("page_title")
        a, b = set(map(fold, re.findall(r"\w+", e.get("title") or ""))), set(map(fold, re.findall(r"\w+", res.get("page_title") or "")))
        e["title_match"] = round(len(a & b) / max(len(a), 1), 2) if res.get("page_title") else None


# ───────────────────────── đối chiếu vệ tinh ─────────────────────────
class SatIndex:
    def __init__(self, path: Path, name: str):
        d = pd.read_parquet(path, columns=["latitude", "longitude", "vn_date"])
        self.name, self.first = name, d["vn_date"].min()
        self.by = {k: v[["latitude", "longitude"]].to_numpy() for k, v in d.groupby("vn_date")}

    def query(self, lat: float, lon: float, d0: pd.Timestamp, d1: pd.Timestamp, km: float = 10.0):
        if d1 < self.first:
            return None, None
        pts = [self.by[d] for d in pd.date_range(d0, d1) if d in self.by]
        if not pts:
            return 0, None
        p = np.concatenate(pts)
        la1, lo1, la2, lo2 = map(np.radians, (lat, lon, p[:, 0], p[:, 1]))
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        dist = 2 * 6371 * np.arcsin(np.sqrt(h))
        return int((dist <= km).sum()), float(dist.min().round(1))


def sat_match(events: list[dict]) -> None:
    print("  nạp VIIRS/MODIS…", flush=True)
    sats = [SatIndex(VIIRS, "viirs"), SatIndex(MODIS, "modis")]
    for e in events:
        ok_geo = e.get("geo_level") in ("commune", "district", "given_coords", "catalog_coords")
        for s in sats:
            e[f"{s.name}_n_10km_pm1d"] = e[f"{s.name}_wide_n"] = e[f"{s.name}_nearest_km"] = None
            if not ok_geo or pd.isna(e.get("lat")):
                continue
            fd = e["date_ref"]
            if e.get("fire_date") is None or pd.isna(e.get("fire_date")):  # không biết ngày cháy: chỉ đếm trong cửa sổ
                w0, w1 = (pd.Timestamp(x) for x in e["fire_date_window"].split("/"))
            elif e["date_precision"] == "month":
                w0, w1 = fd, fd + pd.offsets.MonthEnd(0)
            else:
                n, near = s.query(e["lat"], e["lon"], fd - timedelta(days=1), fd + timedelta(days=1))
                e[f"{s.name}_n_10km_pm1d"], e[f"{s.name}_nearest_km"] = n, near
                w0, w1 = fd - timedelta(days=3), fd + timedelta(days=3)
            e[f"{s.name}_wide_n"] = s.query(e["lat"], e["lon"], w0, w1)[0]
        v, m = e["viirs_n_10km_pm1d"], e["modis_n_10km_pm1d"]
        e["sat_detected"] = None if v is None and m is None else bool((v or 0) + (m or 0) > 0)
        near = [x for x in (e["viirs_nearest_km"], e["modis_nearest_km"]) if x is not None]
        e["nearest_sat_km"] = min(near) if near else None


# ───────────────────────── gộp, khử trùng, split ─────────────────────────
def km(a, b) -> float:
    la1, lo1, la2, lo2 = map(np.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(2 * 6371 * np.arcsin(np.sqrt(h)))


def _name_overlap(a: dict, b: dict) -> bool:
    def names(e):
        return {fold(x) for x in (e.get("commune_gadm"), e.get("district_gadm")) if x and len(fold(x)) >= 4}

    def text(e):
        return fold(" ".join(str(e.get(c) or "") for c in ("event_id", "title", "place_text", "district")).replace("_", ""))
    return any(n in text(b) for n in names(a)) or any(n in text(a) for n in names(b))


def dedup(events: list[dict]) -> None:
    """Ưu tiên giữ: manual_seed > catalog báo chí > gnews > catalog GFA. Trùng = cùng tỉnh cũ & ±7 ngày (seed/catalog)
    hoặc ±3 ngày (gnews), hoặc ≤ 30 km & ±7 ngày nếu cả hai có toạ độ tốt."""
    pri = {"manual_seed": 0, "catalog": 1, "gnews_B": 2, "gnews_A": 2}
    order = sorted(range(len(events)), key=lambda i: (pri[events[i]["origin"]] + (2 if events[i]["kind"] == "satellite_gfa" else 0),
                                                      events[i]["date_ref"]))
    kept: list[dict] = []
    for i in order:
        e = events[i]
        e["dup_of_event_id"] = None
        for k in kept:
            dd = abs((e["date_ref"] - k["date_ref"]).days)
            win = 3 if e["origin"].startswith("gnews") else 7
            same_prov = prov_key(e.get("province_old_effective") or "") == prov_key(k.get("province_old_effective") or "")
            fine = ("commune", "catalog_coords", "given_coords")
            okgeo = fine + ("district",)
            both_fine = e.get("geo_level") in fine and k.get("geo_level") in fine
            near = e.get("geo_level") in okgeo and k.get("geo_level") in okgeo and km(e, k) <= (15 if both_fine else 30)
            if both_fine:  # cả hai có toạ độ tốt → gộp khi gần nhau, hoặc cùng tỉnh ±3 ngày VÀ trùng tên xã/huyện
                same_prov = same_prov and dd <= 3 and _name_overlap(e, k)  # (Bát Xát ≠ Sa Pa)
            if e["origin"] == "manual_seed" and k["origin"] == "manual_seed":
                continue  # các dòng seed do người dùng tuyển là vụ riêng
            if e["kind"] == "satellite_gfa" and k["kind"] == "satellite_gfa":
                continue  # các polygon GFA là vụ riêng, không gộp với nhau
            if e["kind"] == "satellite_gfa" or k["kind"] == "satellite_gfa":
                if not (near and dd <= 10):
                    continue
            elif not (dd <= win and (same_prov or near)):
                continue
            e["dup_of_event_id"] = k["event_id"]
            k.setdefault("merged_ids", []).append(e["event_id"])
            break
        if e["dup_of_event_id"] is None:
            kept.append(e)


def load_curation() -> dict:
    return json.loads(CURATION.read_text(encoding="utf-8")) if CURATION.exists() else {}


def apply_curation(events: list[dict], cur: dict | None = None) -> list[str]:
    """Sửa tay có lý do (curation_v6.json): "duplicates" {mã: mã vụ gốc}, "exclude" {mã: lý do}, "flags" {mã: [cờ]},
    "added_after_eval_freeze" [mã]. `flags`, `merged_ids` là list. Trả về cảnh báo (mã không có trong danh mục)."""
    cur = load_curation() if cur is None else cur
    by = {e["event_id"]: e for e in events}
    warn = []
    for e in events:
        e.setdefault("excluded_reason", None)
        e.setdefault("curated_after_freeze", False)
    for eid, canon in cur.get("duplicates", {}).items():
        if eid not in by or canon not in by:
            warn.append(f"curation.duplicates: không thấy {eid} hoặc {canon}")
            continue
        e, old = by[eid], by[eid].get("dup_of_event_id")
        if old and old != canon and old in by:
            by[old]["merged_ids"] = [x for x in by[old].get("merged_ids", []) if x != eid]
        e["dup_of_event_id"] = canon
        k = by[canon]
        k["merged_ids"] = list(dict.fromkeys(list(k.get("merged_ids") or []) + [eid] + list(e.get("merged_ids") or [])))
    for key in ("exclude", "flags"):
        for eid, v in cur.get(key, {}).items():
            if eid not in by:
                warn.append(f"curation.{key}: không thấy {eid}")
            elif key == "exclude":
                by[eid]["excluded_reason"] = v
            else:
                by[eid]["flags"] = list(dict.fromkeys(list(by[eid].get("flags") or []) + list(v)))
    for eid in cur.get("added_after_eval_freeze", []):
        if eid in by:
            by[eid]["curated_after_freeze"] = True
        else:
            warn.append(f"curation.added_after_eval_freeze: không thấy {eid}")
    return warn


def apply_review(df: pd.DataFrame, log_path: Path = REVIEW_LOG) -> pd.DataFrame:
    """Nhật ký duyệt tay (CSV: event_id, review_status, reviewer, reviewed_at, note). Chỉ nhận needs_review / accepted /
    rejected; dòng sau ghi đè dòng trước. rejected → excluded_reason = "rejected_in_review" (ẩn khỏi danh mục)."""
    for c in ("reviewed_by", "reviewed_at", "review_note", "excluded_reason"):
        if c not in df:
            df[c] = None
    if not log_path.exists():
        return df
    log = pd.read_csv(log_path, dtype=str, encoding="utf-8-sig").fillna("")
    bad = log[~log["review_status"].isin(REVIEW_STATES)]
    if len(bad):
        raise ValueError(f"review_log: trạng thái không hợp lệ {bad['review_status'].unique().tolist()}")
    for r in log.itertuples():
        m = df["event_id"] == r.event_id
        if not m.any():
            print(f"  ! review_log: không thấy {r.event_id}")
            continue
        df.loc[m, ["review_status", "reviewed_by", "reviewed_at", "review_note"]] = [r.review_status, r.reviewer, r.reviewed_at, r.note]
        if r.review_status == "rejected":
            df.loc[m, "excluded_reason"] = "rejected_in_review"
    return df


def split_of(d: pd.Timestamp) -> str:
    return ("archive_2000_2011" if d.year <= 2011 else "train_le2023" if d.year <= 2023
            else "val_2024" if d.year == 2024 else "test_2025plus")


def finalize(events: list[dict], grid: pd.DataFrame) -> pd.DataFrame:
    in_grid = set(grid["grid_id"])
    gprov = dict(zip(grid["grid_id"], grid["province_name"]))
    for e in events:
        e["split"] = split_of(e["date_ref"])
        if not pd.isna(e.get("lat")) and e.get("lat") is not None:
            gid = str(grid_id_010(np.array([e["lat"]]), np.array([e["lon"]]))[0])
            e["grid_id_010"], e["in_forest_grid"] = gid, gid in in_grid
        else:
            e["grid_id_010"], e["in_forest_grid"] = None, False
        e["region"] = region_of(e.get("province_old_effective")) or (
            REGION_OF.get(norm(gprov.get(e["grid_id_010"], ""))) if e["grid_id_010"] else None)
        fl = e["flags"]
        if e.get("approx_date"):
            fl.append("approx_date")
        if e["date_precision"] == "month":
            fl.append("month_only")
        if e.get("geo_level") == "province":
            fl.append("province_only_geo")
        good_geo = e.get("geo_level") in ("commune", "given_coords", "catalog_coords") or (
            e.get("geo_level") == "district" and (e.get("geo_err_km") or 99) <= 12)
        e["train_label_candidate"] = bool(
            e["kind"] == "press" and e["split"] == "train_le2023" and e["dup_of_event_id"] is None
            and e["date_precision"] == "day" and not e.get("approx_date") and good_geo and e["in_forest_grid"]
            and not {"non_forest", "multi_site", "foreign"} & set(fl))
        e["flags"] = ";".join(dict.fromkeys(fl))
        e["merged_ids"] = ";".join(e.get("merged_ids", []))
    df = pd.DataFrame(events)
    cols = ["event_id", "origin", "kind", "split", "fire_date", "date_method", "date_precision", "approx_date", "pub_date",
            "end_date", "province", "province_old_effective", "province_2025", "district", "commune", "place_text",
            "lat", "lon", "geo_level", "geo_err_km", "geo_method", "province_gadm", "district_gadm", "commune_gadm",
            "grid_id_010", "in_forest_grid", "region", "area_ha", "cause_if_known", "n_articles", "title",
            "article_url", "source_url", "source_name", "found_via", "http_status", "page_title", "title_match",
            "relevance_score", "body_place_match", "flags", "dup_of_event_id", "merged_ids", "viirs_n_10km_pm1d", "modis_n_10km_pm1d",
            "viirs_wide_n", "modis_wide_n", "nearest_sat_km", "sat_detected", "train_label_candidate",
            "review_status", "note", "date_ref", "fire_date_source", "fire_date_window", "date_snippet", "published_at",
            "pub_time_known", "article_type", "n_followups", "body_fire_date", "excluded_reason", "curated_after_freeze",
            "reviewed_by", "reviewed_at", "review_note"]
    for c in cols:
        if c not in df:
            df[c] = None
    df = df[cols].sort_values(["date_ref", "event_id"]).reset_index(drop=True)
    df["area_ha"] = pd.to_numeric(df["area_ha"], errors="coerce")
    for c in ("fire_date", "pub_date", "date_ref"):
        df[c] = pd.to_datetime(df[c]).dt.date.astype(str).replace("NaT", None)
    df["curated_after_freeze"] = df["curated_after_freeze"].fillna(False).astype(bool)
    df["end_date"] = df["end_date"].astype(str).replace({"None": None, "nan": None})
    return df


# ───────────────────────── báo cáo độ phủ ─────────────────────────
def coverage(df: pd.DataFrame, gstats: dict) -> dict:
    p = df[(df["kind"] == "press") & df["dup_of_event_id"].isna()].copy()
    p["geo_ok"] = p["geo_level"].isin(["commune", "district", "given_coords", "catalog_coords"])
    p["sat_hit"] = p["sat_detected"].eq(True)
    p["sat_miss"] = p["sat_detected"].eq(False)
    agg = lambda g: pd.Series({"press_events": len(g), "geo_le_district": int(g["geo_ok"].sum()),
                               "sat_detected": int(g["sat_hit"].sum()), "sat_missed": int(g["sat_miss"].sum()),
                               "train_candidates": int(g["train_label_candidate"].sum())})
    by_sr = p.groupby(["split", "region"], dropna=False).apply(agg, include_groups=False).reset_index()
    by_y = p.assign(year=p["date_ref"].str[:4]).groupby("year").apply(agg, include_groups=False).reset_index()
    by_m = p.assign(month=p["date_ref"].str[5:7]).groupby("month").size().to_dict()
    by_origin = p.groupby("origin").size().to_dict()
    sat = df[(df["kind"] == "satellite_gfa") & df["dup_of_event_id"].isna()]
    done = DONE.read_text(encoding="utf-8").splitlines() if DONE.exists() else []
    nA = sum(1 for q in done if len(q.split("|")) == 3 and _span(q) <= 40)
    return {"generated_at": datetime.now().isoformat(timespec="seconds"),
            "crawler_done_queries": {"A": nA, "B": len(done) - nA, "total": len(done), "of": 1680},
            "gnews": gstats, "press_by_origin": by_origin, "gfa_satellite_events": int(len(sat)),
            "by_split_region": by_sr.to_dict("records"), "by_year": by_y.to_dict("records"),
            "press_by_month": by_m,
            "seed_http": df[df["origin"] == "manual_seed"]["http_status"].value_counts(dropna=False).to_dict(),
            "catalog_press_http": df[(df["origin"] == "catalog") & (df["kind"] == "press")]["http_status"]
            .value_counts(dropna=False).to_dict()}


def _span(q: str) -> int:
    _, a, b = q.split("|")
    try:
        return (date.fromisoformat(b) - date.fromisoformat(a)).days
    except ValueError:
        return 0


def hindcast_note(df: pd.DataFrame) -> list[dict]:
    """CHỈ ghi nhận (test 2025+): hạng của ô vụ cháy trong các file hindcast có sẵn. Không dùng để chọn gì."""
    out = []
    for f in sorted(HINDCAST.glob("hindcast_*.csv")):
        as_of, target = f.stem.split("_")[1:3]
        h = pd.read_csv(f, encoding="utf-8-sig")
        n = len(h)
        for e in df[df["dup_of_event_id"].isna() & df["grid_id_010"].notna()].itertuples():
            dd = (pd.Timestamp(e.date_ref) - pd.Timestamp(target)).days
            if abs(dd) > 2 or e.kind != "press":
                continue
            la, lo = e.lat, e.lon
            nb = h[(abs(h["lat_center"] - round(la, 1)) <= 0.11) & (abs(h["lon_center"] - round(lo, 1)) <= 0.11)]
            cell = h[h["grid_id"] == e.grid_id_010]
            out.append({"event_id": e.event_id, "fire_date": e.fire_date, "place": e.place_text or e.title,
                        "file": f.name, "as_of": as_of, "target": target, "target_minus_fire_days": -dd,
                        "cell_rank": int(cell["rank"].iloc[0]) if len(cell) else None,
                        "cell_top_pct": round(100 * cell["rank"].iloc[0] / n, 1) if len(cell) else None,
                        "best_rank_3x3": int(nb["rank"].min()) if len(nb) else None,
                        "best_top_pct_3x3": round(100 * nb["rank"].min() / n, 1) if len(nb) else None,
                        "cell_p_fire": float(cell["p_fire"].iloc[0]) if len(cell) else None, "n_cells": n})
    return out


def md_tables(cov: dict, hc: list[dict]) -> str:
    sr = pd.DataFrame(cov["by_split_region"])
    y = pd.DataFrame(cov["by_year"])
    lines = ["# Chặng A: bảng độ phủ (tự sinh bởi scripts/press_events_extract.py)", "",
             f"Sinh lúc {cov['generated_at']}. Crawler: {cov['crawler_done_queries']}. Google News: {cov['gnews']}.", "",
             "## Split × vùng (vụ báo chí đã khử trùng)", "", sr.to_markdown(index=False), "",
             "## Theo năm", "", y.to_markdown(index=False), "", f"## Theo tháng: {cov['press_by_month']}", "",
             f"HTTP seed 50 vụ: {cov['seed_http']} · HTTP link báo chí trong catalog cũ: {cov['catalog_press_http']}", ""]
    if hc:
        lines += ["## Ghi nhận hindcast có sẵn (test 2025+, KHÔNG dùng để chọn)", "", pd.DataFrame(hc).to_markdown(index=False)]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-urls", action="store_true", help="không kiểm tra link (dùng cache nếu có)")
    ap.add_argument("--recheck-urls", action="store_true")
    ap.add_argument("--fetch-bodies", action="store_true",
                    help="tải thân bài Google News để tìm ngày cháy (chỉ khi link giải được về bài gốc)")
    args = ap.parse_args()
    grid = load_grid()
    gprov = dict(zip(grid["grid_id"], grid["province_name"]))
    print("geocoder GADM cấp 2/3…", flush=True)
    geo = Geocoder()
    ev = seed_events(geo)
    print(f"  seed: {len(ev)}", flush=True)
    cat = catalog_events(gprov)
    gn, gstats = gnews_events(geo, body_fetcher=_fetch_article_text if args.fetch_bodies else None)
    print(f"  catalog: {len(cat)} · gnews: {gstats}", flush=True)
    events = ev + cat + gn
    check_urls(events, recheck=args.recheck_urls, offline=args.no_urls)
    dedup(events)
    for w in apply_curation(events):
        print("  !", w)
    sat_match(events)
    df = apply_review(finalize(events, grid))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    df.to_csv(OUT.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    REP.mkdir(parents=True, exist_ok=True)
    cov = coverage(df, gstats)
    hc = hindcast_note(df)
    cov["hindcast_note"] = hc
    (REP / "stage_a_coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (REP / "stage_a_tables.md").write_text(md_tables(cov, hc), encoding="utf-8")
    print(f"→ {OUT.relative_to(ROOT)} ({len(df)} dòng, {int(df['dup_of_event_id'].isna().sum())} vụ sau khử trùng)")
    print(f"→ {(REP / 'stage_a_tables.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
