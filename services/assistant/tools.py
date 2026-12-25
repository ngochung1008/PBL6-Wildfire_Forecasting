"""4 công cụ chỉ đọc của trợ lý. Mỗi kết quả là JSON gọn: mọi con số người dùng được thấy phải nằm trong đó.

Trạng thái (`status`): ok | ambiguous | need_location | not_found | out_of_forest_mask | no_data | no_events | bad_date.
Chỉ `ok` mới có xác suất. Quy ước tên trường để verifier biết loại số: *_pct là phần trăm, *_km là km, rank là thứ hạng.
"""
from __future__ import annotations

import json
import re
from datetime import date, timedelta
from functools import lru_cache
from typing import Any, Callable

import numpy as np
import pandas as pd

from services.api.routers import lookup_routes as LR
from services.assistant import dates, places
from services.assistant.source import Day, Source
from services.assistant.textnorm import fold, words
from vnfire.admin2025 import NEW_TO_OLD
from vnfire.config import PROJECT_ROOT

EVAL_JSON = PROJECT_ROOT / "reports" / "v6" / "stage2" / "eval_summary_canonical.json"
RISK = {1: "Rất thấp", 2: "Thấp", 3: "Trung bình (cảnh báo)", 4: "Cao", 5: "Rất cao"}  # = vnfire.ops.daily.RISK_NAMES
MAX_DAYS, MAX_TOPK, MAX_EVENTS = 7, 10, 4
TOPICS = ("overview", "accuracy", "thresholds", "kiemlam", "regions", "press_events", "definitions")


def _fn(name: str, desc: str, props: dict, req: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


_S = {"type": "string"}
TOOL_SCHEMAS: list[dict] = [
    _fn("query_location_risk", "Nguy cơ cháy rừng tại một địa điểm trong một ngày hoặc vài ngày.",
        {"location_text_or_latlon": {**_S, "description": "Địa danh đúng như người dùng viết (kèm huyện/tỉnh nếu có) hoặc 'lat, lon'"},
         "date_or_horizon": {**_S, "description": "vd: hôm nay, ngày mai, 3 ngày tới, thứ 7, 27/12/2026"}},
        ["location_text_or_latlon", "date_or_horizon"]),
    _fn("query_top_risk_areas", "Các ô và tỉnh có nguy cơ cháy cao nhất cả nước, trong một vùng hoặc một tỉnh.",
        {"date_or_horizon": {**_S, "description": "như trên"},
         "region_or_province": {**_S, "description": "Vùng hoặc tỉnh; 'cả nước' nếu không nói"},
         "top_k": {"type": "integer", "description": "1-10, mặc định 5"}}, ["date_or_horizon", "region_or_province"]),
    _fn("lookup_historical_event", "Tra danh mục vụ cháy rừng đã xảy ra (báo chí, vệ tinh).",
        {"query_text": {**_S, "description": "Địa danh hoặc tên rừng"},
         "date_range": {**_S, "description": "vd: 2024, tháng 4/2024, 2019-2021, 19/02/2024; để trống = mọi thời gian"}}, ["query_text"]),
    _fn("get_system_metrics", "Số liệu đánh giá và định nghĩa chính thức của hệ thống VNFire.",
        {"topic": {**_S, "enum": list(TOPICS)}}, ["topic"]),
]


def pct(x: float) -> float | str:
    """Phần trăm 1 chữ số; nhỏ hơn 0,05 % ghi '<0.1' (không bao giờ thành 0)."""
    v = round(float(x) * 100, 1)
    return v if v >= 0.1 else "<0.1"


def _iso(d: date) -> str:
    return d.isoformat()


# ───────────────────────── 1. nguy cơ theo địa điểm ─────────────────────────
def _row(d: Day, cells: np.ndarray, area: bool) -> dict[str, Any]:
    j = int(cells[np.argmax(d.p[cells])])
    r: dict[str, Any] = {"date": _iso(d.target), "p_pct": pct(d.p[j]), "rank": int(1 + (d.p > d.p[j]).sum()),
                         "level": int(d.level[j]), "risk": RISK[int(d.level[j])], "alert": bool(d.alert[j]),
                         "threshold_pct": pct(d.thr)}
    if area:
        r["alert_cells"] = int(d.alert[cells].sum())
        r["hottest"] = places.near_label()[j]
    return r


def _span(src: Source, when: str, past: bool = False) -> tuple[list[date], dict | None, str | None]:
    """Các ngày cần trả (≤ MAX_DAYS), lỗi (nếu có), ghi chú."""
    r = dates.parse(when, src.today, past)
    if r is None:
        return [], {"status": "bad_date", "query_date": when,
                    "message": f"Chưa hiểu mốc thời gian. Có dự báo đến {src.horizon_end:%d/%m/%Y}."}, None
    a, b = r
    n = (b - a).days + 1
    ds = [a + timedelta(i) for i in range(min(n, 400))]
    ok = [t for t in ds if src.day(t) is not None] if n <= 400 else []
    if not ok:
        return [], {"status": "no_data", "from": _iso(a), "to": _iso(b), "message": src.why_missing(a if a > src.today or b < src.today else b),
                    "available_from": _iso(src.history[0]), "available_to": _iso(src.horizon_end)}, None
    note = None
    miss = [t for t in ds if t not in ok]
    if miss:
        note = f"Chưa có dữ liệu cho {miss[0]:%d/%m}" + (f"–{miss[-1]:%d/%m}" if len(miss) > 1 else "") + "."
    if len(ok) > MAX_DAYS:
        return [], {"status": "bad_date", "query_date": when, "message": f"Khoảng thời gian quá dài, mỗi lần tra tối đa {MAX_DAYS} ngày."}, None
    return ok, None, note


def query_location_risk(src: Source, location_text_or_latlon: str, date_or_horizon: str = "hôm nay") -> dict[str, Any]:
    r = places.resolve(location_text_or_latlon)
    if r["status"] in ("region", "nation"):
        return {"status": "use_top_risk", "message": f"'{r['name']}' là một vùng rộng: dùng query_top_risk_areas."}
    if r["status"] == "missing":
        return {"status": "need_location", "message": "Chưa có địa điểm."}
    if r["status"] == "outside":
        return {"status": "not_found", "query": r["query"], "suggestions": [], "message": "Toạ độ nằm ngoài phạm vi hệ thống."}
    if r["status"] == "ambiguous":
        return {"status": "ambiguous", "query": r["query"], "n_matches": r["n_matches"], "candidates": r["candidates"]}
    if r["status"] == "not_found":
        return {"status": "not_found", "query": r["query"], "suggestions": r["suggestions"],
                "message": "Không có trong bảng địa danh (ranh giới trước 07/2025)."}
    pl = r["place"]
    loc = {"name": pl["name"], "level": pl["level"]}
    if pl["province"] and fold(pl["province"]) not in fold(pl["name"]):
        loc["province_now"] = pl["province"]
    if pl.get("note"):
        loc["note"] = pl["note"]
    cells = pl["cells"]
    if not len(cells):
        _, j, km = places.cell_at(pl["lat"], pl["lon"])
        if km > places.OUTSIDE_KM and pl["level"] == "toạ độ":
            return {"status": "not_found", "query": pl["name"], "suggestions": [], "message": "Toạ độ nằm ngoài phạm vi hệ thống."}
        c = LR._cells().iloc[j]
        return {"status": "out_of_forest_mask", "location": loc, "message": "Nằm ngoài 2.793 ô rừng của hệ thống nên không có dự báo.",
                "nearest_forest_cell": {"near": places.near_label()[j], "distance_km": km,
                                        "lat": round(float(c["lat_center"]), 1), "lon": round(float(c["lon_center"]), 1)}}
    ds, err, note = _span(src, date_or_horizon)
    if err:
        return {**err, "location": loc}
    days = [src.day(t) for t in ds]
    area = len(cells) > 1
    out = {"status": "ok", "location": loc, "scope": f"ô cao nhất trong {len(cells)} ô rừng của khu vực" if area else "ô 0,1° (~11 km) chứa địa điểm",
           "n_cells": int(len(cells)), "total_cells": len(LR._cells()), "kind": days[-1].kind, "model": days[-1].model,
           "as_of": _iso(days[-1].as_of) if days[-1].kind == "forecast" else None,
           "days": [_row(d, cells, area) for d in days], "note": note}
    if days[-1].kind == "hindcast":
        out["note"] = " ".join(filter(None, [note, "Đây là điểm mô hình tính lại trước 1 ngày cho ngày đã qua, không phải xác nhận có cháy."]))
        if not area and len(ds) == 1 and days[0].model.startswith("v5.0 lõi"):
            w = LR._weather(LR._meta(), int(cells[0]), pd.Timestamp(ds[0])).get("weather_asof")
            if w:
                out["weather_before"] = {k: w[k] for k in ("fwi", "dry_days", "rh_min", "t_max")} | {"date": w["as_of"]}
    return {k: v for k, v in out.items() if v is not None}


# ───────────────────────── 2. nơi rủi ro cao nhất ─────────────────────────
def query_top_risk_areas(src: Source, date_or_horizon: str = "ngày mai", region_or_province: str = "cả nước", top_k: int = 5) -> dict[str, Any]:
    c = LR._cells()
    r = places.resolve(region_or_province) if words(region_or_province or "") else {"status": "nation", "name": "cả nước"}
    note0 = None
    if r["status"] == "nation":
        area, cells = "cả nước", np.arange(len(c))
    elif r["status"] == "region":
        cells = np.nonzero(c["region"].isin(r["regions"]).to_numpy())[0]
        area = " + ".join(r["regions"])
    elif r["status"] == "ok" and len(r["place"]["cells"]):
        area, cells, note0 = r["place"]["name"], r["place"]["cells"], r["place"].get("note")
    elif r["status"] == "ambiguous":
        return {"status": "ambiguous", "query": r["query"], "n_matches": r["n_matches"], "candidates": r["candidates"]}
    elif r["status"] == "ok":
        return query_location_risk(src, region_or_province, date_or_horizon)
    else:
        return {"status": "not_found", "query": region_or_province, "suggestions": r.get("suggestions", []),
                "message": "Không nhận ra vùng/tỉnh này."}
    ds, err, note = _span(src, date_or_horizon)
    if err:
        return {**err, "area": area}
    k = int(np.clip(int(top_k or 5), 1, MAX_TOPK))
    days = [src.day(t) for t in ds]
    P = np.stack([d.p[cells] for d in days])
    best = P.argmax(0)
    pm = P.max(0)
    A = np.stack([d.alert[cells] for d in days])
    order = np.argsort(-pm, kind="stable")[:k]
    near = places.near_label()
    top = [{"no": i + 1, "near": near[int(cells[j])], "lat": round(float(c["lat_center"].iat[int(cells[j])]), 1),
            "lon": round(float(c["lon_center"].iat[int(cells[j])]), 1), "date": _iso(ds[int(best[j])]), "p_pct": pct(pm[j]),
            "risk": RISK[int(days[int(best[j])].level[cells[j]])], "alert": bool(days[int(best[j])].alert[cells[j]])}
           for i, j in enumerate(order)]
    if len(ds) == 1:
        for t in top:
            t.pop("date")
    out = {"status": "ok", "area": area, "from": _iso(ds[0]), "to": _iso(ds[-1]), "kind": days[-1].kind, "model": days[-1].model,
           "as_of": _iso(days[-1].as_of), "n_cells": int(len(cells)), "alert_cells": int(A.any(0).sum()), "top_cells": top,
           "note": " ".join(filter(None, [note0, note])) or None}
    pv = c["province"].to_numpy()[cells]
    if len(set(pv)) > 1:
        g = pd.DataFrame({"p": pm, "a": A.any(0), "pv": pv}).groupby("pv").agg(p=("p", "max"), a=("a", "sum"))
        g = g.sort_values(["p", "a"], ascending=False, kind="stable").head(3)
        out["top_provinces"] = [{"province": n, "max_p_pct": pct(x.p), "alert_cells": int(x.a)} for n, x in g.iterrows()]
    return {a: b for a, b in out.items() if b is not None}


# ───────────────────────── 3. vụ cháy đã xảy ra ─────────────────────────
@lru_cache(maxsize=1)
def _ev() -> pd.DataFrame:
    e = LR._events().copy()
    e["pk"] = (e["province"].fillna("") + ";" + e["province_old_effective"].fillna("")).map(lambda s: {fold(x) for x in s.split(";") if x})
    cols = ["district", "commune", "place_text", "title"]
    e["txt"] = [f" {words(' | '.join(str(x) for x in r if isinstance(x, str)))} " for r in e[cols].itertuples(index=False)]
    e["d0"] = pd.to_datetime(e["date_ref"], errors="coerce").dt.date
    return e


def _brief(r: pd.Series) -> dict[str, Any]:
    b = LR._event_brief(r)
    place = b["place_text"] or ", ".join(x for x in (b["commune"], b["district"]) if x) or "không rõ địa điểm chi tiết"
    out = {"event_id": b["event_id"], "date": b["fire_date"], "date_note": b["date_note"], "tier": b["tier"],
           "place": re.sub(r"\s+", " ", place)[:90], "province": _prov_name(b["province"]), "area_ha": b["area_ha"],
           "satellite": {"no_data": "chưa có dữ liệu vệ tinh để đối chiếu", "detected": "vệ tinh có thấy điểm nhiệt",
                         "missed": "vệ tinh không thấy điểm nhiệt trong 10 km", "unknown": "chưa đối chiếu vệ tinh"}[b["sat_status"]],
           "source_status": b["source"]["status"]}
    return {k: v for k, v in out.items() if v is not None}


def _prov_name(s: str | None) -> str | None:
    if not s:
        return None
    k = fold(s.split(";")[0])
    pv = places._prov_old().get(k) or places._prov_new().get(k)
    return pv or s


def lookup_historical_event(src: Source, query_text: str, date_range: str = "") -> dict[str, Any]:
    e = _ev()
    e = e[e["d0"].notna()]
    e = e[[d <= src.today for d in e["d0"]]]
    q = words(query_text or "")
    area = query_text
    if q and q.replace(" ", "") not in places.NATION:
        r = places.resolve(query_text)
        if r["status"] == "ok" and r["place"]["level"] in ("tỉnh", "tỉnh cũ"):
            keys = {fold(r["place"]["name"])} | ({fold(o) for o in NEW_TO_OLD[r["place"]["name"]]} if r["place"]["level"] == "tỉnh" else set())
            e, area = e[[bool(x & keys) for x in e["pk"]]], r["place"]["name"]
        elif r["status"] == "region":
            c = LR._cells()
            keys = {fold(x) for x in c[c["region"].isin(r["regions"])]["province_old"].dropna().unique()}
            e = e[[bool(x & keys) for x in e["pk"]]]
        else:
            segs = places._segments(query_text)
            hit = None
            for i, s in enumerate(segs):
                _, raw, w = places._strip(s)
                pv = places._province(w.replace(" ", ""))
                if pv and (i > 0 or len(segs) == 1):
                    keys = {fold(pv["name"])} | {fold(o) for o in NEW_TO_OLD.get(pv["name"], ())}
                    m = pd.Series([bool(x & keys) for x in e["pk"]], index=e.index)
                else:
                    m = e["txt"].str.contains(f" {w} ", regex=False)
                hit = m if hit is None else hit & m
            e = e[hit] if hit is not None else e
    rng = None
    if words(date_range or "") and words(date_range) not in ("moi thoi gian", "tat ca", "tu truoc den nay"):
        rng = dates.parse(date_range, src.today, past=True)
        if rng is None:
            return {"status": "bad_date", "query_date": date_range, "message": "Chưa hiểu khoảng thời gian."}
        a, b = rng
        if a == b:  # hỏi đúng một ngày: nới ±3 ngày vì ngày trong danh mục có thể là ngày đăng báo
            a, b = a - timedelta(3), b + timedelta(3)
        e = e[[a <= d <= b for d in e["d0"]]]
    base = {"query": area, "from": _iso(rng[0]) if rng else None, "to": _iso(rng[1]) if rng else None}
    last = LR._sat_last()
    if last is not None and rng and rng[0] > last.date():
        base["satellite_note"] = f"Chưa có dữ liệu vệ tinh sau {last:%d/%m/%Y} để đối chiếu."
    if not len(e):
        return {k: v for k, v in {"status": "no_events", **base, "message": "Danh mục không có vụ nào khớp. Điều này không có nghĩa là không có cháy."}.items() if v is not None}
    e = e.assign(o=e["tier"].map({"A": 0, "B": 1, "C": 2, "GFA": 3})).sort_values(["o", "d0"], ascending=[True, False], kind="stable")
    out = {"status": "ok", **base, "total": int(len(e)), "by_tier": {t: n for t, n in LR._tier_counts(e).items() if n},
           "events": [_brief(r) for _, r in e.head(MAX_EVENTS).iterrows()],
           "tier_meaning": {t: LR.TIER_LABEL[t] for t in e["tier"].head(MAX_EVENTS).unique()}}
    return {k: v for k, v in out.items() if v is not None}


# ───────────────────────── 4. số liệu đánh giá ─────────────────────────
@lru_cache(maxsize=1)
def _canon() -> dict:
    return json.loads(EVAL_JSON.read_text(encoding="utf-8"))


def _p1(x: float) -> float:
    return round(100 * x, 1)


def get_system_metrics(src: Source, topic: str = "overview") -> dict[str, Any]:
    if topic not in TOPICS:
        return {"status": "bad_topic", "topics": list(TOPICS)}
    s = _canon()
    h, m = s["headline"]["test"], s["model"]
    test = {"test_from": m["splits"]["test"][0], "test_to": m["splits"]["test"][1], "test_days": h["n_days"]}
    f1, f2 = h["op_F1"], h["op_F2"]
    out: dict[str, Any] = {"status": "ok", "topic": topic, "model": f"{m['release']} + NWP"}
    if topic == "overview":
        out |= {"type": "LightGBM, hiệu chuẩn xác suất theo từng tầm dự báo", "lead_days": "1-7", "grid_cells": 2793, "cell_km": 11,
                "train": "2012-2023", "val": "2024", **test, "pr_auc": round(h["pr_auc_v50"], 3), "alert_threshold_pct": _p1(f1["thr"]),
                "limits": "Đúng khoảng 1/4 số ô cảnh báo; không khẳng định chắc chắn có hay không có cháy."}
    elif topic == "accuracy":
        out |= {**test, "pr_auc": round(h["pr_auc_v50"], 3), "pr_auc_climatology": round(h["pr_auc_clim"], 3),
                "pr_auc_random": round(h["base_rate"], 3), "roc_auc": round(h["roc_v50"], 3), "precision_pct": _p1(f1["P"]),
                "recall_pct": _p1(f1["R"]), "f1_pct": _p1(f1["F1"]), "alert_cells_per_day": round(f1["cells_day"]),
                "meaning": "precision: ô cảnh báo thật sự có điểm nhiệt rừng VIIRS; recall: ô cháy được cảnh báo trước"}
    elif topic == "thresholds":
        out |= {**test, "points": [{"name": n, "threshold_pct": _p1(o["thr"]), "precision_pct": _p1(o["P"]), "recall_pct": _p1(o["R"]),
                                    "alert_cells_per_day": round(o["cells_day"]), "use": u}
                                   for n, o, u in (("Max F1", f1, "đang dùng để cảnh báo"), ("Max F2", f2, "ưu tiên không bỏ sót"))]}
    elif topic == "kiemlam":
        out |= {**test, "baseline": "Kiểm lâm mô phỏng bằng chỉ số Nesterov, không phải bản tin chính thức", "same_area": [
            {"level": {">=III": "cấp III trở lên", ">=IV": "cấp IV trở lên", "V": "cấp V"}[r["level"]], "cells_per_day": round(r["kl_cells_day"]),
             "kiemlam_recall_pct": _p1(r["kl_R"]), "vnfire_recall_pct": _p1(r["v50_R"]), "vnfire_cells_to_match": r["v50_need"]}
            for r in s["kiemlam"]["test"]]}
    elif topic == "regions":
        r, n = s["region"]["test"]["v50"], s["region"]["test"]["n_pos"]
        out |= {**test, "metric": "tỷ lệ ô cháy nằm trong 5% ô rủi ro cao nhất mỗi ngày",
                "regions": [{"region": k, "recall_pct": _p1(v), "fire_cells": n[k]} for k, v in sorted(r.items(), key=lambda x: -x[1])]}
    elif topic == "press_events":
        p = s["press"]["summary"]["test_2025plus"]
        out |= {"n_events": p["n"], "period": "từ 2025", "median_rank_pct_best3x3": round(p["v50_3"]["median"], 1), "in_top5pct": p["v50_3"]["top5"],
                "in_top10pct": p["v50_3"]["top10"], "random_median_rank_pct": s["press"]["random_baseline"]["best3x3_median_pct"],
                "meaning": "hạng của ô tốt nhất trong 3x3 ô quanh vụ cháy; số nhỏ là tốt; kết quả này không tốt hơn chọn ngẫu nhiên"}
    else:
        out |= {"viirs_cell": "Ô điểm nhiệt rừng VIIRS: ô 0,1° có ít nhất 1 điểm nhiệt vệ tinh trên rừng trong ngày; là phát hiện của vệ tinh, chưa xác minh thực địa.",
                "press_event": "Vụ báo chí: vụ cháy có bài báo trong danh mục; ít hơn nhiều so với ô điểm nhiệt.",
                "kiemlam_sim": "Kiểm lâm mô phỏng: cấp I-V tính lại từ chỉ số Nesterov (khô hạn), không phải bản tin chính thức.",
                "probability": "Xác suất: khả năng ô có điểm nhiệt rừng trong ngày, không phải mức thiệt hại.",
                "alert": f"Cảnh báo khi xác suất từ {str(_p1(f1['thr'])).replace('.', ',')}% trở lên (tầm 1 ngày).",
                "tiers": "Nhóm A: ngày, vị trí, link đầy đủ; B: còn thiếu; C: tin tự động chưa duyệt; GFA: vụ từ vệ tinh."}
    return out


TOOLS: dict[str, Callable[..., dict]] = {f.__name__: f for f in (query_location_risk, query_top_risk_areas, lookup_historical_event, get_system_metrics)}
_ARGS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOL_SCHEMAS}


def call(src: Source, name: str, args: Any) -> dict[str, Any]:
    """Chạy một lời gọi do LLM sinh. Sai tên/tham số → lỗi có cấu trúc, không ném ngoại lệ ra người dùng."""
    if name not in TOOLS:
        return {"status": "bad_call", "message": f"Không có công cụ {name}"}
    if not isinstance(args, dict):
        return {"status": "bad_call", "message": "Tham số phải là object"}
    spec = _ARGS[name]
    if any(k not in args for k in spec["required"]) or any(k not in spec["properties"] for k in args):
        return {"status": "bad_call", "message": f"Tham số cần: {spec['required']}"}
    clean = {k: (v if k == "top_k" else str(v)[:200]) for k, v in args.items()}
    try:
        return TOOLS[name](src, **clean)
    except (ValueError, TypeError, KeyError) as exc:
        return {"status": "bad_call", "message": f"Lỗi tham số: {type(exc).__name__}"}
