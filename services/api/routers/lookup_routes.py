"""services/api/routers/lookup_routes.py
-------------------------------------
v6 Chặng D: trang "Tra cứu vụ cháy". Nhập một vụ trong danh mục, hoặc địa phương / toạ độ / ô + ngày bất kỳ →
mô hình đã nói gì 1–3 ngày trước đó (hindcast strict, tính sẵn ở data/v4/lookup bởi vnfire/eval/lookup_v6.py),
vệ tinh thấy gì quanh đó, có tin báo nào trong danh mục nội bộ không, và thời tiết/cấp Nesterov tại ngày as-of.

Trung thực:
  * điểm = fire_core (không dùng dự báo thời tiết — không có lưu trữ dự báo trước 2024), chỉ dữ liệu tới ngày as-of
  * 2012-03 → 2023: năm HUẤN LUYỆN (điểm trong mẫu, lạc quan); 2024: val (chọn mô hình); 2025+: test (ngoài mẫu)
  * hạng kèm mốc ngẫu nhiên (ô chính xác: trung vị 50 %; ô tốt nhất 3×3: trung vị 7,4 %)
  * link báo của catalog cũ chưa kiểm chứng (HTTP ≠ 200) bị ẩn và ghi rõ
  * danh mục chia nhóm độ tin cậy (25/12/2026, `tier`): A = ngày + vị trí nhập tay/catalog, link mở được; B = nhập
    tay/catalog còn thiếu (link lỗi, vị trí thô, ngày ước lượng, cờ); C = tin Google News tự động chưa duyệt (ngày là
    ngày ĐĂNG BÁO, nhiều vụ chỉ định vị tới tâm tỉnh); GFA = vệ tinh. Chưa vụ nào được đánh dấu "đã duyệt tay".
  * tin bị loại khi sửa tay (`excluded_reason`, data/v4/raw/press_news/curation_v6.json) và tin trùng không hiển thị
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from services.api.core.security import v4_access
from vnfire.config import V4_DIR, V4_INTERIM, V4_STATIC

router = APIRouter(prefix="/api/v4/lookup", tags=["v6 Tra cứu vụ cháy"], dependencies=[Depends(v4_access)])

LOOKUP = V4_DIR / "lookup"
EVENTS = V4_INTERIM / "press_events_v6.parquet"
VIIRS, MODIS = V4_INTERIM / "firms_points.parquet", V4_INTERIM / "modis_points.parquet"
N_WATCH5, N_WATCH10 = 140, 279  # 5 % / 10 % của 2.793 ô (STAGE_B_PLAN.md mục 6)
BASELINE = {"exact_median_pct": 50.0, "best3x3_median_pct": 7.4, "best3x3_p_top5": 0.37}
MODEL_LABEL = {"v42": "v4.2", "v50": "v5.0", "v6": "v6"}
BAD_LINK_IDS = {"EV_2024_PHU_QUOC": "link trỏ tới bài phòng cháy chung, không phải bài về vụ này"}
TIERS = ("A", "B", "C", "GFA")
TIER_LABEL = {"A": "Ngày và vị trí nhập tay/catalog, link mở được",
              "B": "Nhập tay/catalog còn thiếu: link lỗi, vị trí thô, ngày ước lượng hoặc có cờ",
              "C": "Tin tự động chưa duyệt", "GFA": "Vệ tinh GFA"}
TIER_BAD_FLAGS = ("non_forest", "multi_site", "month_only", "approx_date", "estimated_date")
ALT_DAYS = 3  # nhóm C: ngày đăng báo có thể muộn hơn ngày cháy 1–3 ngày


def fold(s: Any) -> str:
    s = unicodedata.normalize("NFD", str(s or "").lower()).replace("đ", "d")
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in s if unicodedata.category(c) != "Mn"))


# ───────────────────────── dữ liệu (cache theo tiến trình) ─────────────────────────
@lru_cache(maxsize=1)
def _meta() -> dict:
    p = LOOKUP / "meta.json"
    if not p.is_file():
        raise HTTPException(503, "Chưa có dữ liệu tra cứu tính sẵn (data/v4/lookup). Xem docs/HANDOVER_V6.md.")
    m = json.loads(p.read_text(encoding="utf-8"))
    w = LOOKUP / "weather_meta.json"
    m["weather"] = json.loads(w.read_text(encoding="utf-8")) if w.is_file() else None
    gid = m.get("grid_ids")
    if gid is not None and list(map(str, gid)) != _cells()["grid_id"].tolist():
        raise HTTPException(500, "Thứ tự ô trong data/v4/lookup khác lưới hiện tại: cần tính lại bản tra cứu.")
    return m


@lru_cache(maxsize=16)
def _arr(name: str) -> np.ndarray:
    return np.load(LOOKUP / f"{name}.npy", mmap_mode="r")


@lru_cache(maxsize=1)
def _cells() -> pd.DataFrame:
    from vnfire.admin2025 import province_table
    from vnfire.grid import load_grid
    from vnfire.regions import region_names_of

    g = load_grid()[["grid_id", "lat_center", "lon_center", "is_forest_eligible"]].reset_index(drop=True)
    g["grid_id"] = g["grid_id"].astype(str)
    g["region"] = region_names_of(load_grid())
    pt = province_table()
    if pt is not None:
        pt = pt.set_index("grid_id")
        g["province"] = g["grid_id"].map(pt["province"])
        g["province_old"] = g["grid_id"].map(pt["province_old"])
    else:
        g["province"] = g["province_old"] = None
    g["la"] = np.round(g["lat_center"] * 10).astype(int)
    g["lo"] = np.round(g["lon_center"] * 10).astype(int)
    return g


def _tier(e: pd.DataFrame) -> pd.Series:
    """Nhóm độ tin cậy, tính từ chính các cột của danh mục (không tay chọn từng vụ)."""
    geo_ok = (e["geo_level"].isin(["commune", "catalog_coords", "given_coords"])
              | ((e["geo_level"] == "district") & (e["geo_err_km"] <= 12)))
    manual = e["origin"].isin(["manual_seed", "catalog"]) & (e["kind"] == "press")
    a = (manual & (e["date_precision"] == "day") & ~e["approx_date"].fillna(False).astype(bool) & geo_ok
         & (e["http_status"] == 200) & ~e["flags"].fillna("").str.contains("|".join(TIER_BAD_FLAGS))
         & ~e["event_id"].isin(list(BAD_LINK_IDS)))
    t = np.where(e["kind"] != "press", "GFA", np.where(e["origin"].fillna("").str.startswith("gnews"), "C",
                                                         np.where(a, "A", "B")))
    return pd.Series(t, index=e.index)


@lru_cache(maxsize=1)
def _all_events() -> pd.DataFrame:
    """Mọi dòng (kể cả tin trùng / bị loại) — chỉ để tra một mã cũ và chuyển sang vụ gốc."""
    if not EVENTS.is_file():
        return pd.DataFrame()
    e = pd.read_parquet(EVENTS)
    for c in ("excluded_reason", "date_ref", "fire_date_source", "curated_after_freeze", "note", "review_status"):
        if c not in e:
            e[c] = None
    e["date_ref"] = e["date_ref"].fillna(e["fire_date"])
    e["tier"] = _tier(e)
    return e


@lru_cache(maxsize=1)
def _events() -> pd.DataFrame:
    e = _all_events()
    if not len(e):
        return e
    return e[e["dup_of_event_id"].isna() & e["excluded_reason"].isna()].reset_index(drop=True)


def _tier_counts(e: pd.DataFrame) -> dict[str, int]:
    vc = e["tier"].value_counts() if len(e) else {}
    return {t: int(vc.get(t, 0)) for t in TIERS}


@lru_cache(maxsize=1)
def _sub005() -> pd.DataFrame | None:
    p = V4_STATIC / "sub005_map.parquet"
    return pd.read_parquet(p) if p.is_file() else None


@lru_cache(maxsize=2)
def _points(kind: str) -> pd.DataFrame | None:
    p = VIIRS if kind == "viirs" else MODIS
    if not p.is_file():
        return None
    cols = ["latitude", "longitude", "vn_date"] + (["fire_class", "satellite"] if kind == "viirs" else ["satellite"])
    d = pd.read_parquet(p, columns=cols)
    d["vn_date"] = pd.to_datetime(d["vn_date"]).dt.normalize()
    return d


@lru_cache(maxsize=1)
def _sat_last() -> pd.Timestamp | None:
    """Ngày cuối có dữ liệu điểm cháy (VIIRS hoặc MODIS) mà trang tra cứu dùng. Vụ sau ngày này: vệ tinh chưa có
    dữ liệu để đối chiếu, KHÔNG được ghi là "vệ tinh bỏ sót". Tự đúng khi nạp thêm dữ liệu mới (khởi động lại app)."""
    last = []
    for p in (VIIRS, MODIS):
        if p.is_file():
            last.append(pd.to_datetime(pd.read_parquet(p, columns=["vn_date"])["vn_date"]).max().normalize())
    return max(last) if last else None


def _sat_status(e: pd.Series) -> tuple[str, bool | None, str | None]:
    raw = e.get("sat_detected")
    det = None if raw is None or pd.isna(raw) else bool(raw)
    last = _sat_last()
    ref = e.get("date_ref") if isinstance(e.get("date_ref"), str) else e.get("fire_date")
    if last is not None and isinstance(ref, str) and pd.Timestamp(ref) > last:
        return "no_data", None, f"Ngoài thời gian có dữ liệu vệ tinh (VIIRS/MODIS hiện có tới {last:%d/%m/%Y})"
    if det is None:
        return "unknown", None, None
    return ("detected", True, None) if det else ("missed", False, "Vệ tinh không thấy điểm cháy trong 10 km ± 1 ngày")


@lru_cache(maxsize=1)
def _gazetteer() -> pd.DataFrame | None:
    p = LOOKUP / "gazetteer.parquet"
    if not p.is_file():
        return None
    g = pd.read_parquet(p)
    g["_k"] = g["name"].map(fold)
    return g


# ───────────────────────── tiện ích ─────────────────────────
def _km(la1, lo1, la2, lo2) -> np.ndarray:
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, np.asarray(la2, float), np.asarray(lo2, float)))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def _rank(v: np.ndarray, i: int) -> float:
    """Hạng (1 = rủi ro nhất), chia đều khi bằng điểm (float16 có thể trùng)."""
    x = v[i]
    return float(1 + (v > x).sum() + ((v == x).sum() - 1) / 2)


def _split(d: pd.Timestamp) -> tuple[str, str]:
    if d.year <= 2023:
        return "train", "Năm huấn luyện (2012–2023): mô hình đã học nhãn vệ tinh của chính giai đoạn này → điểm TRONG MẪU, lạc quan."
    if d.year == 2024:
        return "val", "Năm 2024 (val): mô hình không học năm này; chỉ dùng để dừng sớm và chọn ngưỡng."
    return "test", "2025 trở đi (test): hoàn toàn ngoài dữ liệu huấn luyện và chọn mô hình."


def _source(e: pd.Series) -> dict:
    url = e.get("source_url") or e.get("article_url")
    origin, http = e.get("origin"), e.get("http_status")
    if e.get("kind") == "satellite_gfa":
        return {"status": "satellite", "label": "Vụ từ vệ tinh (GFA), không có bài báo", "url": None}
    if e.get("event_id") in BAD_LINK_IDS:
        return {"status": "unverified", "label": "Catalog cũ: " + BAD_LINK_IDS[e["event_id"]] + " (đã ẩn link)", "url": None}
    if origin == "catalog" and http != 200:
        code = "lỗi mạng" if pd.isna(http) else f"HTTP {int(http)}"
        return {"status": "unverified", "label": f"Catalog cũ: link chưa kiểm chứng ({code}), đã ẩn — không dùng làm nguồn xác thực", "url": None}
    if origin and str(origin).startswith("gnews"):
        return {"status": "auto", "label": "Tin tự động (Google News), chưa duyệt tay", "url": url}
    if origin == "manual_seed":
        return {"status": "link_ok", "label": "Link mở được (HTTP 200); nội dung do người dùng tuyển, chưa duyệt tay",
                "url": url} if http == 200 else {"status": "unverified", "label": "Link chưa mở được", "url": None}
    return {"status": "link_ok", "label": "Link mở được (HTTP 200)", "url": url}


def _event_brief(e: pd.Series) -> dict:
    def s(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else v

    tier = e.get("tier")
    flags = s(e.get("flags")) or ""
    legacy_pub = tier == "C" and e.get("fire_date_source") in ("pub_date_legacy", "pub_date", None) \
        and e.get("date_method") == "pub_date"
    if legacy_pub:
        date_note = "Ngày đăng báo — ngày cháy thật có thể sớm hơn 1–3 ngày"
    elif "estimated_date" in flags or e.get("approx_date"):
        date_note = "Ngày ước lượng — các nguồn chưa thống nhất ngày cháy"
    else:
        date_note = None
    sat_status, sat_det, sat_note = _sat_status(e)
    geo_note = (f"Vị trí: tâm tỉnh, ±{e['geo_err_km']:.0f} km" if e.get("geo_level") == "province" and s(e.get("geo_err_km"))
                else None)
    return {"event_id": e["event_id"], "fire_date": e["fire_date"], "kind": e["kind"], "origin": e["origin"],
            "tier": tier, "tier_label": TIER_LABEL.get(tier), "date_basis": "pub_date" if legacy_pub else
            ("estimated" if date_note else "fire_date"), "date_note": date_note, "geo_note": geo_note,
            "review_status": s(e.get("review_status")),
            "added_after_freeze": bool(e.get("curated_after_freeze")) if s(e.get("curated_after_freeze")) is not None else False,
            "note": s(e.get("note")) if e.get("origin") == "manual_seed" else None,
            "province": s(e.get("province")) or s(e.get("province_old_effective")), "district": s(e.get("district")),
            "commune": s(e.get("commune")), "place_text": s(e.get("place_text")), "title": s(e.get("title")) or s(e.get("page_title")),
            "region": s(e.get("region")), "lat": s(e.get("lat")), "lon": s(e.get("lon")), "geo_level": s(e.get("geo_level")),
            "geo_err_km": s(e.get("geo_err_km")), "area_ha": s(e.get("area_ha")), "split": e.get("split"),
            "sat_detected": sat_det, "sat_status": sat_status, "sat_note": sat_note,
            "date_precision": e.get("date_precision"), "flags": flags, "source": _source(e),
            "grid_id": s(e.get("grid_id_010"))}


# ───────────────────────── API ─────────────────────────
@router.get("/meta", summary="Phạm vi dữ liệu tra cứu: ngày, mô hình, số vụ trong danh mục")
def meta() -> dict[str, Any]:
    m = _meta()
    e = _events()
    return {"t_start": m["t_start"], "t_end": m["t_end"], "leads": m["leads"], "model_kind": m["model"],
            "models": [{"key": k, "label": MODEL_LABEL.get(k, k), "release": v["release"], "trained_at_vn": v["trained_at_vn"]}
                       for k, v in m["models"].items()],
            "splits": m["splits"], "n_events": int(len(e)),
            "n_press": int((e["kind"] == "press").sum()) if len(e) else 0, "baseline": BASELINE,
            "tier_counts": _tier_counts(e), "tier_labels": TIER_LABEL,
            "no_data_before": m["t_start"],
            "note": f"Không có hindcast trước năm {m['t_start'][:4]} (bắt đầu {pd.Timestamp(m['t_start']):%d/%m/%Y}): "
                    "vệ tinh VIIRS (nhãn) bắt đầu 20/01/2012, mô hình cần ~40 ngày lịch sử cháy."}


@router.get("/events", summary="Tìm vụ cháy trong danh mục hợp nhất (báo chí + GFA vệ tinh), lọc theo nhóm tin cậy")
def events(q: str = "", year: int | None = None, kind: str = Query("press", pattern="^(press|satellite_gfa|all)$"),
           tier: str | None = Query(None, pattern="^(A|B|C|GFA|all)$",
                                    description="A/B/C/GFA/all. Bỏ trống: kind=press → A, satellite_gfa → GFA, all → mọi nhóm"),
           limit: int = Query(60, ge=1, le=400)) -> dict[str, Any]:
    e = _events()
    if tier is None:
        tier = {"press": "A", "satellite_gfa": "GFA"}.get(kind, "all")
    if not len(e):
        return {"items": [], "total": 0, "tier": tier, "tier_counts": {t: 0 for t in TIERS}}
    if kind != "all" and tier == "all":
        e = e[e["kind"] == kind]
    if year:
        e = e[e["fire_date"].str[:4] == str(year)]
    if q.strip():
        k = fold(q)
        txt = (e["event_id"].fillna("") + " " + e["province"].fillna("") + " " + e["province_old_effective"].fillna("")
               + " " + e["district"].fillna("") + " " + e["commune"].fillna("") + " " + e["place_text"].fillna("")
               + " " + e["title"].fillna("")).map(fold)
        e = e[txt.str.contains(k, regex=False)]
    counts = _tier_counts(e)  # theo từ khoá / năm, trước khi lọc nhóm: để biết nhóm khác có kết quả
    if tier != "all":
        e = e[e["tier"] == tier]
    e = e.sort_values("date_ref", ascending=False)
    return {"items": [_event_brief(r) for _, r in e.head(limit).iterrows()], "total": int(len(e)),
            "tier": tier, "tier_label": TIER_LABEL.get(tier), "tier_counts": counts}


@router.get("/places", summary="Gợi ý địa danh (tỉnh/huyện/xã, ranh giới trước 7/2025) → toạ độ")
def places(q: str = Query(..., min_length=2), limit: int = Query(12, ge=1, le=50)) -> dict[str, Any]:
    g = _gazetteer()
    if g is None:
        return {"items": [], "note": "Chưa có bảng địa danh"}
    k = fold(q)
    hit = g[g["_k"].str.contains(k, regex=False)].copy()
    hit["_exact"] = hit["_k"] == k
    hit = hit.sort_values(["_exact", "level_rank"], ascending=[False, True]).head(limit)
    return {"items": hit.drop(columns=["_k", "_exact"]).to_dict(orient="records")}


@router.get("/query", summary="Mô hình đã nói gì 1–3 ngày trước một ngày, tại một ô / toạ độ / vụ cháy")
def query(date: str | None = None, lat: float | None = None, lon: float | None = None, grid_id: str | None = None,
          event_id: str | None = None) -> dict[str, Any]:
    m = _meta()
    cells = _cells()
    ev, redirected = None, None
    if event_id:
        e = _events()
        hit = e[e["event_id"] == event_id]
        if not len(hit):  # mã cũ của một tin đã gộp vào vụ khác → trả vụ gốc
            a = _all_events()
            old = a[a["event_id"] == event_id]
            canon = old.iloc[0]["dup_of_event_id"] if len(old) and isinstance(old.iloc[0]["dup_of_event_id"], str) else None
            hit = e[e["event_id"] == canon] if canon else hit
            if not len(hit):
                raise HTTPException(404, f"Không có vụ {event_id} trong danh mục")
            redirected = event_id
        ev = hit.iloc[0]
        event_id = ev["event_id"]
        date = date or ev["fire_date"]
        if grid_id is None and lat is None:
            grid_id = ev.get("grid_id_010") if isinstance(ev.get("grid_id_010"), str) else None
            if not pd.isna(ev.get("lat")):
                lat, lon = float(ev["lat"]), float(ev["lon"])
    if not date:
        raise HTTPException(400, "Cần ngày (YYYY-MM-DD)")
    T = pd.Timestamp(date).normalize()
    # ---- ô
    snapped = None
    if grid_id:
        idx = np.nonzero(cells["grid_id"].to_numpy() == grid_id)[0]
        if not len(idx):
            raise HTTPException(404, f"Ô {grid_id} không thuộc lưới rừng 2.793 ô")
        c = int(idx[0])
        q_lat, q_lon = (lat, lon) if lat is not None else (float(cells.at[c, "lat_center"]), float(cells.at[c, "lon_center"]))
    elif lat is not None and lon is not None:
        d = _km(lat, lon, cells["lat_center"], cells["lon_center"])
        c = int(np.argmin(d))
        snapped = round(float(d[c]), 1)
        if snapped > 12:
            raise HTTPException(404, f"Toạ độ cách ô rừng gần nhất {snapped} km: ngoài lưới rừng của mô hình")
        q_lat, q_lon = lat, lon
    else:
        raise HTTPException(400, "Cần event_id, grid_id hoặc lat/lon")
    cell = cells.iloc[c]
    split, split_note = _split(T)
    out: dict[str, Any] = {
        "date": str(T.date()), "split": split, "split_note": split_note, "baseline": BASELINE,
        "cell": {"grid_id": cell["grid_id"], "lat": float(cell["lat_center"]), "lon": float(cell["lon_center"]),
                 "province": cell["province"], "province_old": cell["province_old"], "region": cell["region"],
                 "snapped_km": snapped, "query_lat": q_lat, "query_lon": q_lon},
        "event": _event_brief(ev) if ev is not None else None, "redirected_from": redirected,
        "model_kind": m["model"], "tiers": {"watch5": N_WATCH5, "watch10": N_WATCH10, "n_cells": m["n_cells"]},
    }
    t0d, t1d = pd.Timestamp(m["t_start"]), pd.Timestamp(m["t_end"])
    if T < t0d or T > t1d:
        out["available"] = False
        d0 = t0d.strftime("%d/%m/%Y")
        out["unavailable_reason"] = (
            (f"Không có hindcast trước năm {t0d.year} (dữ liệu bắt đầu {d0}; vệ tinh VIIRS dùng làm nhãn bắt đầu 20/01/2012)."
             if T.year < t0d.year else f"Không có hindcast trước {d0} (mô hình cần ~40 ngày lịch sử cháy VIIRS, bắt đầu 20/01/2012).")
            if T < t0d else f"Chưa có dữ liệu sau {t1d.strftime('%d/%m/%Y')} (ngày cuối của cube thời tiết).")
    else:
        out["available"] = True
        out.update(_scores(m, cells, c, T))
        out.update(_weather(m, c, T))
        if ev is not None and ev.get("tier") == "C":
            out["alt_dates"] = _alt_dates(m, cells, c, T)
    out["satellite"] = _satellite(q_lat, q_lon, T)
    out["events_near"] = _events_near(q_lat, q_lon, T, exclude=event_id)
    if ev is None and not out["events_near"]:
        out["press_note"] = "Chưa có tin báo trong catalog nội bộ cho nơi/ngày này (không có nghĩa là không có cháy)."
    return out


def _scores(m: dict, cells: pd.DataFrame, c: int, T: pd.Timestamp) -> dict:
    i = int((T - pd.Timestamp(m["t_start"])).days)
    prov = cells["province"].to_numpy()
    in_prov = prov == prov[c]
    nb = np.nonzero((np.abs(cells["la"] - cells.at[c, "la"]) <= 1) & (np.abs(cells["lo"] - cells.at[c, "lo"]) <= 1))[0]
    n = m["n_cells"]
    res = []
    for key, info in m["models"].items():
        leads = []
        for k in m["leads"]:
            v = np.asarray(_arr(f"p_{key}_l{k}")[i], dtype=np.float32)
            thr = np.asarray(info["thresholds"][str(k)], dtype=np.float32)
            r = _rank(v, c)
            rp = _rank(v[in_prov], int(np.nonzero(np.nonzero(in_prov)[0] == c)[0][0]))
            nb_r = {int(j): _rank(v, int(j)) for j in nb}
            jb = min(nb_r, key=nb_r.get)
            alert = bool(v[c] >= thr[c])
            tier = ("alert" if alert else "watch5" if r <= N_WATCH5 else "watch10" if r <= N_WATCH10 else "none")
            leads.append({"lead": k, "as_of": str((T - pd.Timedelta(days=k)).date()), "p": round(float(v[c]), 4),
                          "rank": r, "pct": round(100 * r / n, 1), "rank_prov": rp, "n_prov": int(in_prov.sum()),
                          "threshold": round(float(thr[c]), 4), "n_alerts_day": int((v >= thr).sum()), "tier": tier,
                          "best3x3_rank": nb_r[jb], "best3x3_pct": round(100 * nb_r[jb] / n, 1),
                          "best3x3_grid": cells.at[jb, "grid_id"], "n_3x3": int(len(nb))})
        res.append({"key": key, "label": MODEL_LABEL.get(key, key), "release": info["release"], "leads": leads})
    sub = _sub005()
    out = {"models": res}
    if sub is not None and res:
        key = "v50" if "v50" in m["models"] else res[-1]["key"]
        v = np.asarray(_arr(f"p_{key}_l1")[i], dtype=np.float32)
        p_sub = v[sub["cell_idx"].to_numpy()] * sub["g"].to_numpy(np.float32)
        mine = np.nonzero(sub["cell_idx"].to_numpy() == c)[0]
        out["sub005"] = {"model": MODEL_LABEL.get(key, key), "lead": 1, "n_sub": int(len(sub)),
                         "note": "P(ô con) = P(ô 0,1°) × g(độ nhạy 1 km). Bản đồ độ nhạy tính từ toàn bộ lịch sử cháy, nên "
                                 "lớp này chỉ để tham khảo, không phải hindcast strict.",
                         "cells": [{"sub_id": sub.at[j, "sub_id"], "lat": float(sub.at[j, "lat"]), "lon": float(sub.at[j, "lon"]),
                                    "p": round(float(p_sub[j]), 4), "rank": _rank(p_sub, int(j)),
                                    "pct": round(100 * _rank(p_sub, int(j)) / len(sub), 1)} for j in mine]}
    return out


def _alt_dates(m: dict, cells: pd.DataFrame, c: int, T: pd.Timestamp) -> dict:
    """Nhóm C: ngày trong danh mục là ngày ĐĂNG BÁO; ngày cháy thật có thể sớm hơn 1–3 ngày. Trả điểm mô hình chính,
    dự báo trước 1 ngày, cho ngày đăng − 3 … ngày đăng, ở ô của vụ, ô tốt nhất 3×3 và ô tốt nhất trong tỉnh."""
    key = "v50" if "v50" in m["models"] else list(m["models"])[-1]
    t0, t1, n = pd.Timestamp(m["t_start"]), pd.Timestamp(m["t_end"]), m["n_cells"]
    prov = cells["province"].to_numpy()
    in_prov = np.nonzero(prov == prov[c])[0]
    nb = np.nonzero((np.abs(cells["la"] - cells.at[c, "la"]) <= 1) & (np.abs(cells["lo"] - cells.at[c, "lo"]) <= 1))[0]
    thr = np.asarray(m["models"][key]["thresholds"]["1"], dtype=np.float32)
    rows = []
    for k in range(ALT_DAYS, -1, -1):
        d = T - pd.Timedelta(days=k)
        if d < t0 or d > t1:
            continue
        v = np.asarray(_arr(f"p_{key}_l1")[int((d - t0).days)], dtype=np.float32)
        order = (-v).argsort(kind="stable")
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(1, n + 1)
        r = _rank(v, c)
        best_nb = min(rank[nb])
        best_prov = min(rank[in_prov])
        rows.append({"date": str(d.date()), "offset": -k, "p": round(float(v[c]), 4), "pct": round(100 * r / n, 1),
                     "best3x3_pct": round(100 * float(best_nb) / n, 1), "best_prov_pct": round(100 * float(best_prov) / n, 1),
                     "alert": bool(v[c] >= thr[c])})
    return {"model": MODEL_LABEL.get(key, key), "lead": 1, "n_prov": int(len(in_prov)), "rows": rows,
            "note": "Ngày trong danh mục là ngày đăng báo. Bảng cho điểm dự báo trước 1 ngày của từng ngày từ "
                    f"{ALT_DAYS} ngày trước ngày đăng tới ngày đăng; hạng % càng nhỏ càng rủi ro (mốc ngẫu nhiên ô tốt nhất "
                    "3×3: 7,4 %). Không chọn ngày đẹp nhất làm kết quả."}


def _weather(m: dict, c: int, T: pd.Timestamp) -> dict:
    w = m.get("weather")
    if not w:
        return {"weather_asof": None, "reasons": []}
    as_of = T - pd.Timedelta(days=1)
    j = int((as_of - pd.Timestamp(w["w_start"])).days)
    if j < 0:
        return {"weather_asof": None, "reasons": []}
    get = lambda v: np.asarray(_arr(f"w_{v}")[j], dtype=np.float32)  # noqa: E731
    from vnfire.features.fwi import nesterov_class

    fwi = get("fwi")
    nest = float(np.expm1(get("nesterov_log")[c]))
    clim = np.asarray(_arr("clim_ff")[min(T.dayofyear - 1, 365)], dtype=np.float32)
    elig = _cells()["is_forest_eligible"].to_numpy(bool)
    wx = {"as_of": str(as_of.date()), "fwi": round(float(fwi[c]), 1),
          "fwi_pct_nat": round(float((fwi[elig] < fwi[c]).mean() * 100), 0),
          "nesterov": round(nest, 0), "nesterov_class": int(nesterov_class(np.array([nest]))[0]),
          "dry_days": int(get("dry_days")[c]), "rh_min": round(float(get("rh_min")[c]), 0),
          "wind_max": round(float(get("wind_max")[c]), 1), "t_max": round(float(get("t_max")[c]), 1),
          "rain24": round(float(get("rain24")[c]), 1), "ff_7d": int(get("ff_7d")[c]), "nb1_ff_7d": int(get("nb1_ff_7d")[c]),
          "days_since_ff": int(get("days_since_ff")[c]), "clim_ff_T": round(float(clim[c]), 4),
          "clim_pct_nat": round(float((clim[elig] < clim[c]).mean() * 100), 0)}
    R = []
    if wx["clim_pct_nat"] >= 90:
        R.append(("up", f"Lịch sử cháy cao: ô thuộc nhóm {100 - wx['clim_pct_nat']:.0f}% ô cháy nhiều nhất cả nước vào thời điểm này trong năm (2012–2023)."))
    elif wx["clim_pct_nat"] <= 50:
        R.append(("down", "Lịch sử cháy của ô vào mùa này thấp (nửa dưới cả nước). Mô hình dựa nhiều vào lịch sử cháy, nên dễ xếp ô này thấp."))
    if wx["ff_7d"] > 0 or wx["nb1_ff_7d"] > 0:
        R.append(("up", f"Vệ tinh đã thấy cháy rừng trong 7 ngày tới as-of: {wx['ff_7d']} ngày-ô tại ô này, {wx['nb1_ff_7d']} ở các ô kề."))
    if wx["dry_days"] >= 7:
        R.append(("up", f"{wx['dry_days']} ngày liên tiếp không mưa (≥ 1 mm) tính tới as-of."))
    if wx["rain24"] >= 5:
        R.append(("down", f"Mưa {wx['rain24']} mm trong ngày as-of."))
    if wx["rh_min"] <= 40:
        R.append(("up", f"Độ ẩm thấp nhất trong ngày {wx['rh_min']:.0f}%."))
    if wx["fwi_pct_nat"] >= 90:
        R.append(("up", f"Chỉ số thời tiết cháy FWI {wx['fwi']} thuộc 10% cao nhất cả nước hôm đó."))
    elif wx["fwi_pct_nat"] <= 50:
        R.append(("down", f"FWI {wx['fwi']} dưới trung vị cả nước hôm đó (thời tiết không quá khô)."))
    return {"weather_asof": wx, "reasons": [{"dir": d, "text": t} for d, t in R]}


def _satellite(lat: float, lon: float, T: pd.Timestamp, km: float = 10.0) -> dict:
    out = {"window": f"{(T - pd.Timedelta(days=1)).date()} → {(T + pd.Timedelta(days=1)).date()}", "radius_km": km}
    for kind in ("viirs", "modis"):
        d = _points(kind)
        if d is None:
            out[kind] = None
            continue
        first, last = d["vn_date"].min(), d["vn_date"].max()
        s = d[(d["vn_date"] >= T - pd.Timedelta(days=1)) & (d["vn_date"] <= T + pd.Timedelta(days=1))]
        s = s[(s["latitude"] - lat).abs() < 0.12]
        dist = _km(lat, lon, s["latitude"], s["longitude"]) if len(s) else np.array([])
        near = s[dist <= km].assign(km=dist[dist <= km].round(1)) if len(s) else s
        covered = first <= T <= last
        out[kind] = {"n": int(len(near)) if covered else None, "covered": bool(covered),
                     "coverage": f"{first.date()} → {last.date()}",
                     "nearest_km": round(float(dist.min()), 1) if len(dist) else None,
                     "points": [{"lat": float(r.latitude), "lon": float(r.longitude), "date": str(r.vn_date.date()),
                                 "km": float(r.km), "fire_class": str(getattr(r, "fire_class", "") or "")}
                                for r in near.nsmallest(40, "km").itertuples()] if len(near) else []}
    n = [out[k]["n"] for k in ("viirs", "modis") if out.get(k) and out[k]["n"] is not None]
    out["detected"] = (sum(n) > 0) if n else None
    out["note"] = ("Vệ tinh KHÔNG thấy điểm cháy nào trong 10 km ± 1 ngày. Vụ nhỏ, cháy dưới tán hoặc trời nhiều mây "
                   "thường bị bỏ sót; mô hình học từ nhãn vệ tinh nên cũng khó thấy những vụ này."
                   if out["detected"] is False else None)
    return out


def _events_near(lat: float, lon: float, T: pd.Timestamp, exclude: str | None, km: float = 15.0, days: int = 3) -> list[dict]:
    e = _events()
    if not len(e):
        return []
    d = pd.to_datetime(e["date_ref"])
    s = e[(abs((d - T).dt.days) <= days) & e["lat"].notna()]
    if not len(s):
        return []
    dist = _km(lat, lon, s["lat"], s["lon"])
    s = s[dist <= km].assign(km=dist[dist <= km].round(1))
    if exclude:
        s = s[s["event_id"] != exclude]
    return [dict(_event_brief(r), km=float(r["km"])) for _, r in s.sort_values("km").head(8).iterrows()]
