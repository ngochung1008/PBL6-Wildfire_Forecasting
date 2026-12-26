"""Multi-source verification of a suspected forest fire at one place and time.

Given an optional image (upload or webcam), an optional IoT smoke-sensor reading, and a location + time (typed in,
from the browser, or from the photo's EXIF), every available source is checked independently and reported with its
own result, what it needed, and how reliable it has proven to be. A transparent rule then combines them.

Sources
  detection (does a fire exist now?)
    * image     : smoke cascade YOLO11s + ConvNeXt-Small (services/api/routers/forecast_routes.py)
    * satellite : VIIRS (S-NPP/NOAA-20/NOAA-21) and MODIS hotspots within RADIUS_KM and the time window
    * iot       : smoke-sensor ensemble (only if a reading is supplied)
    * aerosol   : CAMS PM2.5 / AOD anomaly for the 0.10° cell (weak evidence: smoke drifts, haze is common)
  context (is a fire plausible here?)
    * v4        : issued forecast for the cell and day (probability, risk level, province shortlist); "v4" is only the
                  API key, the model is read from the bulletin (now v5.0 + NWP)
    * landcover : ESA WorldCover / Hansen at the nearest ~1 km pixel (forest vs cropland)

There is no labelled set of (photo, place, time, truth) to train a fusion model, so the combination is a rule
(two independent detections = confirmed), not a learned model. Every input that is missing is listed.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from vnfire.config import MODELS_V4, REPORTS_V4, V4_INTERIM, V4_PRED, V4_STATIC

RADIUS_KM = 5.0
WINDOW_BEFORE_H = 24.0
WINDOW_AFTER_H = 6.0
VN_BBOX = (8.0, 24.0, 102.0, 110.0)  # lat_min, lat_max, lon_min, lon_max

# measured reliability, shown next to each result (source: reports/02a_smoke_real_check.md;
# the forecast model's numbers are read from the canonical evaluation JSON, see _forecast_reliability)
RELIABILITY = {
    "image": "Ảnh camera thật (200 ảnh Pyronear): bắt 70% ảnh có khói, báo nhầm 32% ảnh sạch ở mức CRITICAL.",
    "satellite": "VIIRS 375 m / MODIS 1 km, 2–4 lượt bay mỗi ngày: không thấy cháy nhỏ, cháy dưới tán, cháy khi có mây hoặc giữa hai lượt bay.",
    "iot": "Mô hình cảm biến khói train trên dữ liệu cảm biến trong nhà (phòng thí nghiệm); chưa kiểm chứng ngoài rừng.",
    "aerosol": "CAMS ~40 km, mô hình hoá: khói trôi xa và mù khô theo mùa đều làm PM2.5 tăng. Chỉ là bằng chứng yếu.",
    "landcover": "ESA WorldCover 2021 + Hansen treecover 2000, ô ~1 km gần nhất.",
}


@lru_cache(maxsize=1)
def _forecast_reliability() -> str:
    """Served forecast model, test set, lead 1. Numbers come from eval_summary_canonical.json (same file as the
    "Đánh giá mô hình" page), never typed in here; without the file no number is shown."""
    base = "Dự báo nguy cơ, không phải phát hiện."
    p = REPORTS_V4.parent / "v6" / "stage2" / "eval_summary_canonical.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        t, (a, b) = d["headline"]["test"], d["model"]["splits"]["test"]
        pr, rec, prec = (x.replace(".", ",") for x in (
            f"{t['pr_auc_v50']:.3f}", f"{t['op_F1']['R'] * 100:.1f}", f"{t['op_F1']['P'] * 100:.1f}"))
        return (f"{base} {d['model']['release']} + NWP, test {a[:4]}–{b[:4]}, trước 1 ngày: PR-AUC {pr}; "
                f"ngưỡng cảnh báo bắt {rec}% ô-ngày cháy, đúng {prec}%.")
    except (OSError, KeyError, TypeError, ValueError):
        return base


@dataclass
class Source:
    name: str
    kind: str  # detection | context
    status: str  # ran | missing_input | no_data | error
    finding: str  # positive | weak | negative | n/a
    summary_vi: str
    needs: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "status": self.status, "finding": self.finding,
                "summary_vi": self.summary_vi, "needs": self.needs,
                "reliability_vi": _forecast_reliability() if self.name == "v4" else RELIABILITY.get(self.name, ""),
                "details": self.details}


# ----------------------------------------------------------------------------- location / time helpers
def now_vn() -> datetime:
    return pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).to_pydatetime()


def in_vietnam(lat: float | None, lon: float | None) -> bool:
    return lat is not None and lon is not None and VN_BBOX[0] <= lat <= VN_BBOX[1] and VN_BBOX[2] <= lon <= VN_BBOX[3]


def exif_location_time(pil_img) -> tuple[float | None, float | None, datetime | None]:
    """GPS (decimal degrees) and DateTimeOriginal from a photo's EXIF; camera clocks are assumed to be VN local time."""
    lat = lon = None
    dt = None
    try:
        ex = pil_img.getexif()
    except Exception:  # noqa: BLE001
        return None, None, None
    try:
        gps = ex.get_ifd(0x8825)
        if gps and 2 in gps and 4 in gps:
            def deg(v):
                d, m, s = (float(x) for x in v)
                return d + m / 60.0 + s / 3600.0

            lat = deg(gps[2]) * (-1 if str(gps.get(1, "N")).upper().startswith("S") else 1)
            lon = deg(gps[4]) * (-1 if str(gps.get(3, "E")).upper().startswith("W") else 1)
    except Exception:  # noqa: BLE001
        lat = lon = None
    try:
        sub = ex.get_ifd(0x8769)
        raw = sub.get(36867) or ex.get(306)
        if raw:
            dt = datetime.strptime(str(raw).strip()[:19], "%Y:%m:%d %H:%M:%S")
    except Exception:  # noqa: BLE001
        dt = None
    return lat, lon, dt


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(np.asarray(lon2) - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def cell_of(lat: float, lon: float) -> str:
    return f"VN_010_{int(round(round(lat, 1) * 100)):04d}_{int(round(round(lon, 1) * 100)):05d}"


# ----------------------------------------------------------------------------- satellite hotspots
@lru_cache(maxsize=1)
def _archive_points() -> pd.DataFrame:
    frames = []
    for name, sensor in [("firms_points", "VIIRS"), ("firms_nrt_points", "VIIRS"), ("modis_points", "MODIS"), ("modis_nrt_points", "MODIS")]:
        p = V4_INTERIM / f"{name}.parquet"
        if not p.is_file():
            continue
        cols = ["latitude", "longitude", "satellite", "frp", "vn_datetime"]
        d = pd.read_parquet(p)
        keep = [c for c in cols + ["confidence", "fire_class", "wc_class"] if c in d.columns]
        d = d[keep].copy()
        d["sensor"] = sensor
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=["latitude", "longitude", "satellite", "frp", "vn_datetime", "sensor"])
    out = pd.concat(frames, ignore_index=True)
    out["vn_datetime"] = pd.to_datetime(out["vn_datetime"])
    return out.drop_duplicates(["latitude", "longitude", "vn_datetime", "sensor"])


_LIVE_CACHE: dict[str, Any] = {"t": 0.0, "df": None}


def _live_points() -> pd.DataFrame:
    """FIRMS public 7-day files (no key), refreshed at most every 10 minutes."""
    if _LIVE_CACHE["df"] is not None and time.time() - _LIVE_CACHE["t"] < 600:
        return _LIVE_CACHE["df"]
    import io

    import requests

    from vnfire.ingest.firms import MODIS_PUBLIC_7D, PUBLIC_7D

    frames = []
    for src, url in {**PUBLIC_7D, **MODIS_PUBLIC_7D}.items():
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            if not r.text.startswith("latitude"):
                continue
            d = pd.read_csv(io.StringIO(r.text))
            d = d[d["latitude"].between(VN_BBOX[0], VN_BBOX[1]) & d["longitude"].between(VN_BBOX[2], VN_BBOX[3])]
            if d.empty:
                continue
            hhmm = d["acq_time"].astype(int).astype(str).str.zfill(4)
            utc = pd.to_datetime(d["acq_date"].astype(str) + " " + hhmm.str[:2] + ":" + hhmm.str[2:])
            frames.append(pd.DataFrame({"latitude": d["latitude"], "longitude": d["longitude"],
                                        "satellite": d.get("satellite", src), "frp": d.get("frp"),
                                        "confidence": d.get("confidence"), "vn_datetime": utc + pd.Timedelta(hours=7),
                                        "sensor": "MODIS" if "MODIS" in src else "VIIRS"}))
        except Exception:  # noqa: BLE001  (offline / FIRMS down -> archive only)
            continue
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _LIVE_CACHE.update(t=time.time(), df=df)
    return df


def check_satellite(lat: float, lon: float, t_vn: datetime, radius_km: float = RADIUS_KM, use_live: bool = True) -> Source:
    a = pd.Timestamp(t_vn) - pd.Timedelta(hours=WINDOW_BEFORE_H)
    b = pd.Timestamp(t_vn) + pd.Timedelta(hours=WINDOW_AFTER_H)
    pts = _archive_points()
    live_used = False
    if use_live and pd.Timestamp(t_vn) >= pd.Timestamp(now_vn()) - pd.Timedelta(days=7):
        lv = _live_points()
        if len(lv):
            pts = pd.concat([pts, lv], ignore_index=True)
            live_used = True
    cover_end = pts["vn_datetime"].max() if len(pts) else None
    if cover_end is None or a > cover_end:
        return Source("satellite", "detection", "no_data", "n/a",
                      f"Chưa có dữ liệu điểm nóng cho thời điểm này (dữ liệu có đến {cover_end}).",
                      details={"data_until_vn": str(cover_end)})
    w = pts[(pts["vn_datetime"] >= a) & (pts["vn_datetime"] <= b)]
    deg = radius_km / 111.0 + 0.01  # cheap box prefilter before the exact distance
    w = w[((w["latitude"] - lat).abs() <= deg) & ((w["longitude"] - lon).abs() <= deg / max(math.cos(math.radians(lat)), 0.3))]
    if len(w):
        d = haversine_km(lat, lon, w["latitude"].to_numpy(), w["longitude"].to_numpy())
        w = w.assign(dist_km=d)[d <= radius_km].sort_values("dist_km")
    details = {"radius_km": radius_km, "window_vn": [str(a), str(b)], "live_feed_used": live_used,
               "data_until_vn": str(cover_end)}
    if len(w) == 0:
        return Source("satellite", "detection", "ran", "negative",
                      f"Không có điểm nóng VIIRS/MODIS trong bán kính {radius_km:g} km, từ {a:%d/%m %H:%M} đến {b:%d/%m %H:%M} (giờ VN). "
                      "Không thấy điểm nóng KHÔNG có nghĩa là không cháy (mây, cháy nhỏ, giữa hai lượt bay).", details=details)
    near = w.head(10)
    details["detections"] = [
        {"sensor": r.sensor, "satellite": str(r.satellite), "time_vn": str(r.vn_datetime), "dist_km": round(float(r.dist_km), 2),
         "frp_mw": None if pd.isna(r.frp) else round(float(r.frp), 1),
         "fire_class": getattr(r, "fire_class", None) if not pd.isna(getattr(r, "fire_class", np.nan)) else None}
        for r in near.itertuples()]
    n = len(w)
    sensors = sorted(set(w["sensor"]))
    return Source("satellite", "detection", "ran", "positive",
                  f"{n} điểm nóng ({', '.join(sensors)}) trong bán kính {radius_km:g} km; gần nhất {w['dist_km'].iloc[0]:.1f} km "
                  f"lúc {pd.Timestamp(w['vn_datetime'].iloc[0]):%d/%m %H:%M}.", details=details)


# ----------------------------------------------------------------------------- forecast context
def _bulletin_model(kind: str, lead: int, threshold: float) -> str | None:
    """Model that issued a bulletin row, e.g. "v5.0 + NWP"; None when its threshold is not the served model's
    (bulletins issued before v5.0 are kept as issued). cells.parquet stores thresholds rounded to 5 decimals."""
    try:
        meta = json.loads((MODELS_V4 / "meta.json").read_text(encoding="utf-8"))
        same = abs(float(meta["thresholds"][kind][str(lead)]) - threshold) < 2e-5
        return f"{meta['release']} {'+ NWP' if kind == 'fire_nwp' else 'lõi (không NWP)'}" if same else None
    except (OSError, KeyError, TypeError, ValueError):
        return None


def check_v4(lat: float, lon: float, day: pd.Timestamp) -> Source:
    gid = cell_of(lat, lon)
    day = pd.Timestamp(day).normalize()
    issued = sorted(pd.Timestamp(p.name) for p in V4_PRED.iterdir()
                    if p.is_dir() and (p / "cells.parquet").is_file()) if V4_PRED.is_dir() else []
    cand = [a for a in issued if 1 <= (day - a).days <= 90]
    if not cand:
        return Source("v4", "context", "no_data", "n/a",
                      f"Không có bản tin dự báo nào phát hành trước ngày {day:%d/%m/%Y} trong vòng 90 ngày.",
                      details={"grid_id": gid})
    a = max(cand)
    lead = int((day - a).days)
    from vnfire.admin2025 import new_province

    df = pd.read_parquet(V4_PRED / str(a.date()) / "cells.parquet")
    r = df[(df["grid_id"] == gid) & (df["lead"] == lead)]
    if r.empty:
        return Source("v4", "context", "no_data", "n/a", f"Ô {gid} không thuộc lưới đất liền của mô hình.", details={"grid_id": gid})
    if "rank_in_province" not in df.columns:
        from vnfire.ops.daily import add_province_topk

        if "province_old" not in df.columns:
            df["province_old"] = df["province"]
            df["province"] = df["province_old"].map(new_province)
        df = add_province_topk(df[df["lead"] == lead].copy())
        r = df[df["grid_id"] == gid]
    r = r.iloc[0]
    lvl = int(r["risk_level"])
    n_prov = int((df[(df["lead"] == lead) & (df["province"] == r["province"])]).shape[0])
    finding = "positive" if (lvl >= 4 or int(r.get("shortlist", 0)) == 1) else ("weak" if lvl >= 3 else "negative")
    model = _bulletin_model(str(r.get("model")), lead, float(r["threshold"]))
    p_txt = f"{float(r['p_fire']) * 100:.1f}".replace(".", ",")
    txt = (f"Bản tin phát hành {a:%d/%m} (dự báo trước {lead} ngày{'' if model else ', do bản mô hình cũ phát hành'}): "
           f"P(cháy) = {p_txt}%, mức rủi ro {lvl}/5, "
           f"hạng {int(r['rank_in_province'])}/{n_prov} trong tỉnh {r['province']}"
           + ("; nằm trong danh sách ưu tiên tuần tra." if int(r.get("shortlist", 0)) == 1 else "."))
    return Source("v4", "context", "ran", finding, txt, details={
        "grid_id": gid, "as_of": str(a.date()), "lead_days": lead, "model_label": model, "p_fire": round(float(r["p_fire"]), 5),
        "threshold": round(float(r["threshold"]), 5), "risk_level": lvl, "province": r["province"],
        "rank_in_province": int(r["rank_in_province"]), "cells_in_province": n_prov,
        "shortlist": int(r.get("shortlist", 0)), "climatology": round(float(r["climatology"]), 5),
        "nesterov_class": None if "nesterov_class" not in r or pd.isna(r["nesterov_class"]) else int(r["nesterov_class"])})


# ----------------------------------------------------------------------------- land cover context
@lru_cache(maxsize=1)
def _pixels() -> pd.DataFrame | None:
    p = V4_STATIC / "pixels_1km.parquet"
    if not p.is_file():
        return None
    return pd.read_parquet(p, columns=["lat", "lon", "wc_tree", "wc_shrub", "wc_grass", "wc_crop", "wc_built", "treecover2000"])


def check_landcover(lat: float, lon: float) -> Source:
    px = _pixels()
    if px is None:
        return Source("landcover", "context", "no_data", "n/a", "Thiếu lớp phủ 1 km (data/v4/static/pixels_1km.parquet).")
    sub = px[(px["lat"].sub(lat).abs() < 0.02) & (px["lon"].sub(lon).abs() < 0.02)]
    if sub.empty:
        return Source("landcover", "context", "no_data", "n/a", "Vị trí nằm ngoài lưới 1 km đất liền Việt Nam.")
    r = sub.iloc[int(np.argmin(haversine_km(lat, lon, sub["lat"].to_numpy(), sub["lon"].to_numpy())))]
    forest = float(r["wc_tree"]) + float(r["wc_shrub"])
    crop = float(r["wc_crop"])
    finding = "positive" if forest >= 0.4 else ("weak" if forest >= 0.15 else "negative")
    txt = (f"Ô ~1 km: cây gỗ {r['wc_tree'] * 100:.0f}%, cây bụi {r['wc_shrub'] * 100:.0f}%, ruộng/nương {crop * 100:.0f}%, "
           f"xây dựng {r['wc_built'] * 100:.0f}%.")
    if finding == "negative":
        txt += " Ít rừng: nếu có cháy, nhiều khả năng là cháy/đốt ngoài rừng."
    return Source("landcover", "context", "ran", finding, txt,
                  details={k: round(float(r[k]), 3) for k in ["wc_tree", "wc_shrub", "wc_grass", "wc_crop", "wc_built", "treecover2000"]})


# ----------------------------------------------------------------------------- aerosol (CAMS)
@lru_cache(maxsize=1)
def _cams_table() -> pd.DataFrame | None:
    from vnfire.config import DATA_DIR

    p = DATA_DIR / "02b_smoke_sensor_aerosol" / "processed" / "cams_aerosol_daily_010.parquet"
    if not p.is_file():
        return None
    d = pd.read_parquet(p, columns=["date", "grid_id", "pm2_5_max", "aod_max"])
    d["date"] = pd.to_datetime(d["date"])
    return d


def check_aerosol(lat: float, lon: float, day: pd.Timestamp, use_live: bool = True) -> Source:
    gid = cell_of(lat, lon)
    tab = _cams_table()
    hist = tab[tab["grid_id"] == gid] if tab is not None else pd.DataFrame()
    if hist.empty:
        return Source("aerosol", "detection", "no_data", "n/a", "Không có chuỗi CAMS cho ô này.", details={"grid_id": gid})
    day = pd.Timestamp(day).normalize()
    same_month = hist[hist["date"].dt.month == day.month]["pm2_5_max"]
    p90 = float(same_month.quantile(0.9)) if len(same_month) else float(hist["pm2_5_max"].quantile(0.9))
    p50 = float(same_month.median()) if len(same_month) else float(hist["pm2_5_max"].median())
    row = hist[hist["date"] == day]
    source = "CAMS lưu trữ"
    val = float(row["pm2_5_max"].iloc[0]) if len(row) else None
    if val is None and use_live:
        val, source = _cams_live(round(lat, 1), round(lon, 1), day), "CAMS (Open-Meteo, toạ độ làm tròn tới ô 0,1°)"
    if val is None:
        return Source("aerosol", "detection", "no_data", "n/a",
                      f"Chưa có PM2.5 CAMS cho ngày {day:%d/%m/%Y}.", details={"grid_id": gid})
    finding = "weak" if val >= max(p90, 1.5 * p50) else "negative"
    return Source("aerosol", "detection", "ran", finding,
                  f"PM2.5 cao nhất trong ngày {val:.0f} µg/m³ ({source}); bình thường tháng này ~{p50:.0f}, ngưỡng cao (p90) {p90:.0f}.",
                  details={"grid_id": gid, "pm2_5_max": round(val, 1), "month_p50": round(p50, 1), "month_p90": round(p90, 1),
                           "source": source})


def _cams_live(lat: float, lon: float, day: pd.Timestamp) -> float | None:
    import requests

    try:
        from vnfire.config import open_meteo

        url, params = open_meteo("https://air-quality-api.open-meteo.com/v1/air-quality", {
            "latitude": lat, "longitude": lon, "hourly": "pm2_5", "timezone": "Asia/Ho_Chi_Minh",
            "start_date": str(day.date()), "end_date": str(day.date())})
        r = requests.get(url, timeout=20, params=params)
        r.raise_for_status()
        v = [x for x in r.json().get("hourly", {}).get("pm2_5", []) if x is not None]
        return float(max(v)) if v else None
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------- combination rule
def combine(sources: list[Source]) -> dict:
    det = [s for s in sources if s.kind == "detection" and s.status == "ran"]
    strong = [s.name for s in det if s.finding == "positive"]
    weak = [s.name for s in det if s.finding == "weak"]
    ctx = {s.name: s for s in sources if s.kind == "context" and s.status == "ran"}
    risky = ctx.get("v4") is not None and ctx["v4"].finding in ("positive", "weak")
    forest = ctx.get("landcover")
    non_forest = forest is not None and forest.finding == "negative"
    names = {"image": "ảnh", "satellite": "vệ tinh", "iot": "cảm biến khói", "aerosol": "khí dung CAMS"}
    if len(strong) >= 2:
        level, title = "CONFIRMED", "XÁC NHẬN CÓ CHÁY"
        why = f"{len(strong)} nguồn phát hiện độc lập cùng dương tính: {', '.join(names[n] for n in strong)}."
    elif len(strong) == 1:
        level, title = "SUSPECTED", "NGHI CÓ CHÁY — cần xác minh"
        why = f"Chỉ 1 nguồn phát hiện dương tính ({names[strong[0]]})"
        why += (", tại nơi mô hình dự báo đánh giá nguy cơ cao: ưu tiên xác minh ngay." if risky else
                ". Các nguồn khác không xác nhận hoặc thiếu dữ liệu; có thể là báo nhầm.")
    elif weak:
        level, title = "WATCH", "THEO DÕI"
        why = f"Chỉ có bằng chứng yếu ({', '.join(names[n] for n in weak)})."
    elif det:
        level, title = "NO_EVIDENCE", "CHƯA CÓ BẰNG CHỨNG CHÁY"
        why = "Các nguồn đã chạy đều âm tính. Điều này không loại trừ cháy nhỏ hoặc cháy bị mây che."
    else:
        level, title = "INSUFFICIENT", "KHÔNG ĐỦ DỮ LIỆU"
        why = "Không nguồn phát hiện nào chạy được (thiếu ảnh, vị trí/thời gian, hoặc dữ liệu chưa có)."
    if level in ("CONFIRMED", "SUSPECTED") and non_forest:
        why += " Lưu ý: vị trí ít rừng, có thể là cháy/đốt ngoài rừng (ruộng, nương, khu dân cư)."
    missing = [{"source": s.name, "needs": s.needs} for s in sources if s.status == "missing_input"]
    return {"level": level, "title_vi": title, "explanation_vi": why, "positive_detections": strong, "weak_detections": weak,
            "missing_sources": missing,
            "rule_vi": "≥2 nguồn phát hiện độc lập dương tính = xác nhận; 1 nguồn = nghi (ưu tiên nếu dự báo nguy cơ cao); "
                       "chỉ bằng chứng yếu = theo dõi. Bối cảnh (dự báo, lớp phủ) không tự kết luận có cháy."}


def assess(*, image_result: dict | None, iot_result: dict | None, lat: float | None, lon: float | None,
           t_vn: datetime | None, location_source: str, time_source: str, use_live: bool = True) -> dict:
    """Run every source that has its inputs and combine. image_result / iot_result are computed by the API layer."""
    sources: list[Source] = []
    if image_result is None:
        sources.append(Source("image", "detection", "missing_input", "n/a", "Không có ảnh.", needs=["ảnh upload hoặc chụp từ camera"]))
    else:
        lvl = image_result["alert_level"]
        finding = {"CRITICAL": "positive", "WARNING": "weak"}.get(lvl, "negative")
        sources.append(Source("image", "detection", "ran", finding,
                              f"Mức {lvl}: P(khói) = {image_result['smoke_prob'] * 100:.1f}%"
                              f" (ngưỡng {image_result.get('smoke_threshold', 0.585) * 100:.1f}%).",
                              details=image_result))
    if iot_result is None:
        sources.append(Source("iot", "detection", "missing_input", "n/a", "Không có số đo cảm biến khói — bỏ qua.",
                              needs=["số đo cảm biến: nhiệt độ, độ ẩm, TVOC, eCO2, PM1.0, PM2.5"]))
    else:
        fired = bool(iot_result.get("fire_alarm_triggered"))
        sources.append(Source("iot", "detection", "ran", "positive" if fired else "negative",
                              f"P(khói) cảm biến = {iot_result['smoke_prob'] * 100:.1f}% ({iot_result['alert_level']}).", details=iot_result))
    have_loc = in_vietnam(lat, lon)
    if not have_loc:
        need = ["vị trí (vĩ độ, kinh độ) trong lãnh thổ Việt Nam"]
        for nm, kind in [("satellite", "detection"), ("aerosol", "detection"), ("v4", "context"), ("landcover", "context")]:
            sources.append(Source(nm, kind, "missing_input", "n/a", "Thiếu vị trí — không chạy được.", needs=need))
    else:
        t = t_vn or now_vn()
        for fn in (lambda: check_satellite(lat, lon, t, use_live=use_live), lambda: check_aerosol(lat, lon, pd.Timestamp(t), use_live),
                   lambda: check_v4(lat, lon, pd.Timestamp(t)), lambda: check_landcover(lat, lon)):
            try:
                sources.append(fn())
            except Exception as exc:  # noqa: BLE001  one broken source must not hide the others
                sources.append(Source("error", "context", "error", "n/a", f"Lỗi nguồn dữ liệu: {str(exc)[:160]}"))
    return {
        "input": {"lat": lat, "lon": lon, "time_vn": None if t_vn is None else str(t_vn), "location_source": location_source,
                  "time_source": time_source, "grid_id": cell_of(lat, lon) if have_loc else None},
        "verdict": combine(sources),
        "sources": [s.as_dict() for s in sources],
        "generated_at_vn": now_vn().isoformat(timespec="seconds"),
    }
