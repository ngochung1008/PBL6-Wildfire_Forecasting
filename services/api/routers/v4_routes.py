"""services/api/routers/v4_routes.py
---------------------------------
API của mô hình v4 (dự báo as-of, đa tầm 1–90 ngày, 1 km, hindcast "che dữ liệu").

Đọc trực tiếp đầu ra của ``vnfire.ops.daily`` (data/v4/predictions/<as_of>/) và báo cáo ``reports/v4``.
Mọi ngày giờ theo giờ Việt Nam (UTC+7).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from vnfire.config import MODELS_V4, OPS_MAX_LEAD as MAX_LEAD, REPORTS_V4, V4_PRED, now_vn  # sản phẩm: 1..7 ngày
from services.api.core.security import admin_area, v4_access

router = APIRouter(prefix="/api/v4", tags=["v4 Forecast (as-of, 1–90 ngày, 1 km)"], dependencies=[Depends(v4_access)])


def _read_json(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _as_of_dir(as_of: str | None) -> Path:
    if as_of is None:
        latest = _read_json(V4_PRED / "latest.json")
        if not latest:
            raise HTTPException(404, "Chưa có dự báo nào (chạy python -m vnfire.ops.daily)")
        as_of = latest["as_of"]
    d = V4_PRED / str(pd.Timestamp(as_of).date())
    if not (d / "cells.parquet").is_file():
        raise HTTPException(404, f"Không có dự báo phát hành cho as-of {as_of}; dùng /api/v4/hindcast để dự báo lại")
    return d


@lru_cache(maxsize=8)
def _cells(path: str, mtime: float) -> pd.DataFrame:  # mtime in the key -> reload when the file changes
    df = pd.read_parquet(path)
    if "province" in df and "province_old" not in df and "lead" in df:  # forecasts issued before the 2025 units
        from vnfire.admin2025 import new_province

        df["province_old"] = df["province"]
        df["province"] = df["province_old"].map(new_province)
    if "p_fire" in df and "lead" in df and "province" in df and "shortlist" not in df:
        from vnfire.ops.daily import add_province_topk

        df = add_province_topk(df)
    return df


@lru_cache(maxsize=1)
def _model_meta_cached(mtime: float) -> dict:
    return _read_json(MODELS_V4 / "meta.json") or {}


def _model_meta() -> dict:
    p = MODELS_V4 / "meta.json"
    return _model_meta_cached(p.stat().st_mtime) if p.is_file() else {}


@router.get("/status", summary="Trạng thái dự báo mới nhất, độ tươi dữ liệu, mô hình")
def status() -> dict[str, Any]:
    latest = _read_json(V4_PRED / "latest.json")
    ev = _read_json(REPORTS_V4 / "evaluation_v4.json")
    issued = sorted(p.name for p in V4_PRED.iterdir() if p.is_dir()) if V4_PRED.is_dir() else []
    meta = _model_meta()
    return {
        "model_release": meta.get("release"),  # "v5.0", "v4.2"… từ models/v4/meta.json
        "model_trained_at_vn": meta.get("trained_at_vn"),
        "latest": latest,
        "issued_as_of_days": issued[-60:],
        "local_sync": _read_json(V4_PRED / "sync_status.json"),  # vnfire.ops.sync_local (Task Scheduler)
        "evaluation_available": ev is not None,
        "test_period": (ev or {}).get("test_period"),
        "timezone": "Asia/Ho_Chi_Minh (UTC+7)",
    }


@router.get("/forecast", summary="Xác suất cháy rừng theo ô 0,1° cho một tầm dự báo")
def forecast(
    as_of: str | None = Query(None, description="YYYY-MM-DD, mặc định = bản mới nhất"),
    lead: int = Query(1, ge=1, le=MAX_LEAD),
    min_level: int = Query(1, ge=1, le=5, description="Chỉ trả các ô có mức rủi ro >= giá trị này"),
    top: int | None = Query(None, ge=1, le=2793),
) -> dict[str, Any]:
    d = _as_of_dir(as_of)
    p = d / "cells.parquet"
    df = _cells(str(p), p.stat().st_mtime)
    sub = df[(df["lead"] == lead) & (df["risk_level"] >= min_level)].sort_values("p_fire", ascending=False)
    if top:
        sub = sub.head(top)
    cols = [c for c in ["grid_id", "province", "province_old", "lat_center", "lon_center", "p_fire", "threshold", "alert",
                        "risk_level", "rank_in_province", "top_province", "shortlist", "nesterov_class", "p_rain_ge1mm", "climatology",
                        "model"] if c in sub]
    return {
        "as_of": d.name,
        "lead_days": lead,
        "target_date": str((pd.Timestamp(d.name) + pd.Timedelta(days=lead)).date()),
        "n": int(len(sub)),
        "alerts": int(sub["alert"].sum()),
        "note": None if lead <= 14 else "Tầm xa: xác suất có điều kiện (khí hậu + hạn hán + ENSO), không phải dự báo thời tiết tất định",
        "cells": sub[cols].replace({np.nan: None}).round(5).to_dict(orient="records"),
    }


@lru_cache(maxsize=4)
def _cells_005(day_dir: str, mtime: float) -> pd.DataFrame:
    """Bản tin 0,05° đã phát hành; bản tin cũ hơn (chưa có file) được dựng lại từ cells.parquet bằng cùng công thức."""
    from vnfire.models.grid005 import forecast_005

    d = Path(day_dir)
    if (d / "cells_005.parquet").is_file():
        return pd.read_parquet(d / "cells_005.parquet")
    return forecast_005(pd.read_parquet(d / "cells.parquet"))


@router.get("/forecast-005", summary="Xác suất cháy rừng theo ô 0,05° (~5,5 km), gộp từ lớp 1 km")
def forecast_005_route(
    as_of: str | None = Query(None, description="YYYY-MM-DD, mặc định = bản mới nhất"),
    lead: int = Query(1, ge=1, le=MAX_LEAD),
    min_level: int = Query(2, ge=1, le=5, description="Chỉ trả các ô có mức rủi ro >= giá trị này (mặc định bỏ mức 1)"),
    top: int | None = Query(None, ge=1, le=11172),
) -> dict[str, Any]:
    from vnfire.models.grid005 import META, SUB_MAP

    d = _as_of_dir(as_of)
    if not (d / "cells_005.parquet").is_file() and not (SUB_MAP.is_file() and META.is_file()):
        raise HTTPException(404, "Chưa có sản phẩm 0,05° (chạy python -m vnfire.models.grid005)")
    src = d / ("cells_005.parquet" if (d / "cells_005.parquet").is_file() else "cells.parquet")
    df = _cells_005(str(d), src.stat().st_mtime)
    sub = df[(df["lead"] == lead) & (df["risk_level"] >= min_level)].sort_values("p_fire", ascending=False)
    if top:
        sub = sub.head(top)
    return {
        "as_of": d.name, "lead_days": lead, "resolution_deg": 0.05,
        "target_date": str((pd.Timestamp(d.name) + pd.Timedelta(days=lead)).date()),
        "n": int(len(sub)), "alerts": int(sub["alert"].sum()),
        "method": "P(ô 0,05°) = P(ô 0,1°) × g(tỉ trọng 1 km), g hiệu chỉnh isotonic trên val 2024 — reports/v4/GRID005_EVAL.md",
        "cells": sub[["sub_id", "lat", "lon", "p_fire", "threshold", "alert", "risk_level"]]
        .astype({"lat": "float64", "lon": "float64", "p_fire": "float64", "threshold": "float64"}).round(5).to_dict(orient="records"),
    }


@router.get("/hotspots", summary="Điểm cháy vệ tinh gần đây (PHÁT HIỆN, không phải dự báo): VIIRS 375 m + MODIS 1 km")
def hotspots(
    hours: int = Query(48, ge=1, le=72, description="Lấy các điểm trong bấy nhiêu giờ trước thời điểm phát hiện mới nhất"),
    forest_only: bool = Query(False, description="Chỉ điểm VIIRS nằm trên rừng/thảm cây bụi (bỏ đốt đồng, công nghiệp)"),
) -> dict[str, Any]:
    from vnfire.ops.hotspots import OUT, OUT_META, build_recent

    if OUT.is_file():
        df = _cells(str(OUT), OUT.stat().st_mtime)
        meta = _read_json(OUT_META) or {}
    else:  # chưa đồng bộ từ Modal -> dựng từ kho NRT local (có thể cũ)
        df, meta = build_recent(72), {"generated_at_vn": None, "note": "dựng từ kho FIRMS NRT ở local"}
    if df.empty:
        return {"n": 0, "points": [], **meta}
    last = df["vn_datetime"].max()
    sub = df[df["vn_datetime"] >= last - pd.Timedelta(hours=hours)]
    if forest_only:
        sub = sub[sub["fire_class"].isin(["forest", "wildland"])]
    sub = sub[sub["fire_class"] != "industrial"]
    age_h = (last - sub["vn_datetime"]).dt.total_seconds() / 3600.0
    out = sub.assign(vn_datetime=sub["vn_datetime"].dt.strftime("%Y-%m-%d %H:%M"), age_hours=age_h.round(1))
    cols = ["lat", "lon", "vn_datetime", "age_hours", "sensor", "satellite", "frp", "confidence", "fire_class", "grid_id",
            "province", "forecast_level", "forecast_alert", "forecast_p"]
    by_prov = sub.groupby("province").size().sort_values(ascending=False)
    return {
        **meta, "hours": hours, "last_detection_vn": str(last), "n": int(len(sub)),
        "hours_since_last_detection": round((pd.Timestamp(now_vn().replace(tzinfo=None)) - last).total_seconds() / 3600, 1),
        "n_cells": int(sub["grid_id"].nunique()),
        "share_cells_forecast_alert": round(float(sub.drop_duplicates("grid_id")["forecast_alert"].mean()), 3) if len(sub) else None,
        "by_province": [{"province": k or "?", "n": int(v)} for k, v in by_prov.head(15).items()],
        "note": "Điểm cháy là phát hiện của vệ tinh (trễ ~3 giờ sau lượt bay), không phải dự báo. forecast_level = mức rủi ro "
                "bản tin tối hôm trước (lead 1) đã cho ô đó (-1: không có bản tin ở local).",
        "points": out[cols].astype({"lat": "float64", "lon": "float64", "frp": "float64", "forecast_p": "float64"})
        .round({"lat": 5, "lon": 5, "frp": 2, "forecast_p": 4}).replace({np.nan: None}).to_dict(orient="records"),
    }


@router.get("/pixels", summary="Điểm ảnh ~1 km rủi ro cao nhất (lead 1, 2, 3, 5, 7)")
def pixels(as_of: str | None = None, lead: int = Query(1, ge=1, le=7), top: int = Query(2000, ge=1, le=20000)) -> dict[str, Any]:
    d = _as_of_dir(as_of)
    p = d / "pixels.parquet"
    if not p.is_file():
        raise HTTPException(404, "Chưa có bản đồ 1 km (cần models/v4 downscale + pixel_q_1km.parquet)")
    df = _cells(str(p), p.stat().st_mtime)
    sub = df[df["lead"] == lead].nlargest(top, "p_fire_1km")
    if sub.empty:
        raise HTTPException(404, f"Không có lead {lead} trong bản đồ 1 km")
    return {"as_of": d.name, "lead_days": lead, "pixels": sub.round(6).to_dict(orient="records")}


@router.get("/province-summary", summary="Tổng hợp theo tỉnh: số ô cảnh báo, xác suất cao nhất")
def province_summary(as_of: str | None = None, lead: int = Query(1, ge=1, le=MAX_LEAD)) -> dict[str, Any]:
    d = _as_of_dir(as_of)
    p = d / "cells.parquet"
    df = _cells(str(p), p.stat().st_mtime)
    g = df[df["lead"] == lead].groupby("province").agg(
        cells=("grid_id", "size"), alerts=("alert", "sum"), province_shortlist=("top_province", "sum"),
        national_shortlist=("shortlist", "sum"), max_p=("p_fire", "max"),
        expected_fire_cells=("p_fire", "sum"))
    g = g.sort_values("expected_fire_cells", ascending=False).round(4).reset_index()
    return {"as_of": d.name, "lead_days": lead, "province_units": "34 tỉnh/thành sau sắp xếp 01/07/2025 (NQ 202/2025/QH15)",
            "provinces": g.to_dict(orient="records")}


@router.get("/province-topk", summary="Danh sách ưu tiên tuần tra theo từng tỉnh (5% ô rủi ro cao nhất của mỗi tỉnh)")
def province_topk(as_of: str | None = None, lead: int = Query(1, ge=1, le=MAX_LEAD),
                  province: str | None = Query(None, description="Tên tỉnh/thành (34 đơn vị mới); bỏ trống = tất cả")) -> dict[str, Any]:
    d = _as_of_dir(as_of)
    p = d / "cells.parquet"
    df = _cells(str(p), p.stat().st_mtime)
    sub = df[(df["lead"] == lead) & (df["top_province"] == 1)]
    if province:
        sub = sub[sub["province"] == province]
        if sub.empty:
            raise HTTPException(404, f"Không có tỉnh '{province}' (dùng tên 34 đơn vị mới, ví dụ 'Đắk Lắk', 'Lào Cai')")
    cols = [c for c in ["province", "rank_in_province", "grid_id", "province_old", "lat_center", "lon_center", "p_fire",
                        "risk_level", "alert", "nesterov_class", "climatology"] if c in sub]
    sub = sub.sort_values(["province", "rank_in_province"])[cols]
    return {
        "as_of": d.name, "lead_days": lead,
        "target_date": str((pd.Timestamp(d.name) + pd.Timedelta(days=lead)).date()),
        "rule": "Mỗi tỉnh: 5% số ô của tỉnh có xác suất cao nhất (ít nhất 1 ô). Tổng số ô bằng top 5% toàn quốc.",
        "n": int(len(sub)),
        "cells": sub.replace({np.nan: None}).round(5).to_dict(orient="records"),
    }


@lru_cache(maxsize=1)
def _store_and_model():
    from vnfire.features.samples import FeatureStore
    from vnfire.models.forecaster import Forecaster

    return FeatureStore(mmap=True), Forecaster()


@router.get("/hindcast", dependencies=[Depends(admin_area)], summary="Che dữ liệu: giả sử hôm nay là as_of, dự báo ngày target rồi so với thực tế")
def hindcast(as_of: str, target: str, top: int = Query(30, ge=1, le=500)) -> dict[str, Any]:
    from vnfire.eval.hindcast import hindcast as run

    gap = (pd.Timestamp(target) - pd.Timestamp(as_of)).days
    if not 1 <= gap <= MAX_LEAD:
        raise HTTPException(400, f"Ngày mục tiêu phải sau ngày as-of 1–{MAX_LEAD} ngày (sản phẩm chỉ dự báo tối đa {MAX_LEAD} ngày)")
    try:
        store, fc = _store_and_model()
    except FileNotFoundError as exc:
        raise HTTPException(503, f"Thiếu feature cube hoặc mô hình v4: {exc}") from exc
    try:
        out = run(as_of, target=target, top=top, strict=True, store=store, fc=fc)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    rel = fc.meta.get("release") or "v4"
    # Hindcast chỉ chạy mô hình LÕI (fire_core): không có lưu trữ dự báo thời tiết cho ngày quá khứ. Bản tin hằng ngày
    # (vnfire/ops/daily.py) dùng thêm NWP (fire_nwp) cho 1–7 ngày, nên điểm ở đây không trùng hẳn bản tin đã phát.
    out["model"] = {"release": rel, "component": "fire_core", "nwp": False, "label": f"{rel} lõi",
                    "note": f"Mô hình {rel} lõi (không dùng dự báo thời tiết NWP): ngày quá khứ không có lưu trữ dự báo "
                            "thời tiết. Bản tin hằng ngày dùng thêm NWP nên điểm có thể khác bản tin đã phát."}
    return out


@router.get("/verification", dependencies=[Depends(admin_area)], summary="Thành tích vận hành thật: dự báo đã phát hành được chấm bằng vệ tinh")
def verification(last_days: int = Query(90, ge=1, le=3650),
                 since: str | None = Query(None, description="YYYY-MM-DD: chấm từ ngày này (ví dụ đầu mùa khô); thay cho last_days")) -> dict[str, Any]:
    p = V4_PRED / "verification.csv"
    if not p.is_file():
        return {"rows": 0, "by_lead": []}
    v = pd.read_csv(p)
    start = (pd.Timestamp(since) if since else
             pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None) - pd.Timedelta(days=last_days))
    v = v[pd.to_datetime(v["target_date"]) >= start]
    agg = dict(forecasts=("as_of", "size"), fire_cells=("fire_cells", "sum"), hits_top1pct=("hits_top1pct", "sum"),
               alerts_hit=("alerts_hit", "sum"), alerts=("alerts", "sum"), pr_auc=("pr_auc", "mean"),
               pr_auc_climatology=("pr_auc_climatology", "mean"))
    for c in ["pr_auc_nesterov", "recall_top5pct", "recall_top5pct_by_province", "recall_top5pct_nesterov",
              "recall_top5pct_by_province_nesterov", "recall_shortlist"]:
        if c in v:
            agg[c] = (c, "mean")
    by = v.groupby("lead").agg(**agg).reset_index()
    by["recall_top1pct"] = (by["hits_top1pct"] / by["fire_cells"].clip(lower=1)).round(4)
    by["precision_alerts"] = (by["alerts_hit"] / by["alerts"].clip(lower=1)).round(4)
    return {"rows": int(len(v)), "since": str(start.date()),
            "note": "Song song với Nesterov (chỉ số chính thức, tính tại ngày phát hành) và khí hậu; recall_top5pct_by_province = danh sách 5% mỗi tỉnh; recall_shortlist = danh sách toàn quốc lai (mỗi tỉnh ≥1 ô)",
            "by_lead": by.replace({np.nan: None}).round(4).to_dict(orient="records")}


@router.get("/skill", dependencies=[Depends(admin_area)], summary="Kỹ năng theo tầm dự báo trên tập kiểm tra 2025→ (so với baseline, gồm Nesterov của Kiểm lâm)")
def skill() -> dict[str, Any]:
    ev = _read_json(REPORTS_V4 / "evaluation_v4.json")
    if ev is None:
        raise HTTPException(404, "Chưa có reports/v4/evaluation_v4.json (chạy stage evaluate)")
    return ev


@router.get("/province-matrix", summary="Mỗi tỉnh × 7 ngày tới: số ô cảnh báo, mức cao nhất; kèm cấp Nesterov kiểu Kiểm lâm tại ngày as-of")
def province_matrix(as_of: str | None = None) -> dict[str, Any]:
    d = _as_of_dir(as_of)
    p = d / "cells.parquet"
    df = _cells(str(p), p.stat().st_mtime)
    df = df[df["lead"] <= MAX_LEAD]
    g = df.groupby(["province", "lead"]).agg(alerts=("alert", "sum"), level=("risk_level", "max"), p_max=("p_fire", "max"))
    l1 = df[df["lead"] == 1].copy()
    from vnfire.grid import load_grid

    forest = load_grid().set_index("grid_id")["is_forest_eligible"].astype(bool)
    l1["nesterov_class"] = np.where(l1["grid_id"].map(forest).fillna(False).to_numpy(), l1["nesterov_class"], 1)  # như Kiểm lâm: chỉ ô có rừng
    nest = l1.groupby("province")["nesterov_class"].agg(n3=lambda x: int((x >= 3).sum()), n4=lambda x: int((x >= 4).sum()),
                                                        n5=lambda x: int((x >= 5).sum()))
    cells_per_prov = l1.groupby("province").size()
    rows = []
    for prov in sorted(df["province"].dropna().unique()):
        if not prov:
            continue
        days = []
        for lead in range(1, MAX_LEAD + 1):
            r = g.loc[(prov, lead)] if (prov, lead) in g.index else None
            days.append({"lead": lead, "alerts": int(r["alerts"]) if r is not None else 0,
                         "level": int(r["level"]) if r is not None else 1,
                         "p_max": round(float(r["p_max"]), 4) if r is not None else 0.0})
        n = nest.loc[prov] if prov in nest.index else None
        rows.append({"province": prov, "cells": int(cells_per_prov.get(prov, 0)), "days": days,
                     "alerts_7d": sum(x["alerts"] for x in days),
                     "nesterov_ge3": int(n["n3"]) if n is not None else 0, "nesterov_ge4": int(n["n4"]) if n is not None else 0,
                     "nesterov_5": int(n["n5"]) if n is not None else 0})
    rows.sort(key=lambda r: (-r["alerts_7d"], -max(x["p_max"] for x in r["days"])))
    dates = [str((pd.Timestamp(d.name) + pd.Timedelta(days=k)).date()) for k in range(1, MAX_LEAD + 1)]
    return {"as_of": d.name, "dates": dates, "provinces": rows,
            "totals": {"alerts_per_lead": [int(df[df["lead"] == k]["alert"].sum()) for k in range(1, MAX_LEAD + 1)],
                       # ô cảnh báo chia theo mức (3 = TB, 4 = Cao, 5 = Rất cao); mức ≥ 3 đúng bằng alert = 1
                       "levels_per_lead": [{str(lv): int(((df["lead"] == k) & (df["risk_level"] == lv)).sum()) for lv in (3, 4, 5)}
                                           for k in range(1, MAX_LEAD + 1)],
                       "nesterov_ge3": int((l1["nesterov_class"] >= 3).sum()), "nesterov_ge4": int((l1["nesterov_class"] >= 4).sum()),
                       "nesterov_5": int((l1["nesterov_class"] >= 5).sum()), "cells": int(len(l1))}}


@router.get("/limits", summary="Giới hạn của mô hình: vụ cháy có hồ sơ (báo chí, GFA) xếp hạng mấy, và chẩn đoán theo vùng (v5 Bước 0)")
def limits(lead: int = Query(1, ge=1, le=30)) -> dict[str, Any]:
    out: dict[str, Any] = {"events": [], "diagnosis": None, "release": _model_meta().get("release"), "by_region_compare": None}
    p = REPORTS_V4 / "events_backtest.csv"
    if p.is_file():
        ev = pd.read_csv(p, encoding="utf-8-sig")
        ev = ev[(ev["set"] == "test") & (ev["lead"] == lead)]
        ev = ev.assign(kind=np.where(ev["source_type"].astype(str).str.contains("GFA"), "gfa", "press"))
        cols = ["event_name", "province_2025", "source_type", "start_date", "kind", "p_fire", "alert", "rank_pct_v4",
                "rank_pct_nesterov", "rank_pct_climatology"]
        out["events"] = ev[cols].sort_values(["kind", "start_date"], ascending=[False, True]).replace({np.nan: None}).to_dict(orient="records")
    # chẩn đoán của bản đang phục vụ (reports/v4 = bản phát hành), không có thì bản chẩn đoán gốc trên v4.2
    d = _read_json(REPORTS_V4 / "diagnosis.json") or _read_json(REPORTS_V4.parent / "v5" / "diagnosis.json")
    # so sánh v4.2 → v5.0 của mô hình đang phục vụ tầm 1–7 ngày (fire_nwp), scripts/v5_nwp_by_region.py
    cmp_ = _read_json(REPORTS_V4 / "nwp_by_region.json") or _read_json(REPORTS_V4.parent / "v5" / "release" / "nwp_by_region.json")
    if cmp_:
        cl = 1 if lead < 3 else 3  # báo cáo có sẵn tầm 1 và 3 ngày
        out["by_region_compare"] = {k.split("/")[0]: v for k, v in cmp_.items() if k.endswith(f"/lead{cl}")}
        out["by_region_compare_lead"] = cl
    if d is not None:
        keep = ("recall_alert", "recall_top5_national", "recall_top5_in_region", "pr_auc_v4", "pr_auc_climatology",
                "share_of_cells", "share_of_fires", "alerts_per_day", "share_new", "recall_alert_new")
        out["diagnosis"] = {
            "test": d.get("test"), "national": {k: d["national"].get(k) for k in keep if k in d["national"]},
            "by_region": {r: {k: v.get(k) for k in keep} for r, v in d.get("by_region", {}).items()},
            "importance": {k: v.get("share_by_group") for k, v in d.get("importance", {}).items()},
            "cloud": {r: {k: v.get(k) for k in ("cloudy_share_jan_apr", "label_rate_2013_2024")}
                      for r, v in d.get("detection_and_cloud_by_region", {}).items()},
            "press_events_summary": d.get("press_events_summary"),
        }
    return out


REPORTS_WHITELIST = {"compare_kiemlam", "compare_kiemlam_nwp", "f1_explain", "fire_capture_check"}


def _report_model(name: str, r: dict) -> dict:
    """Báo cáo tính sẵn được chấm bằng mô hình NÀO? Không tin nhãn ghi trong file (f1_explain.json ghi cứng "v4.2");
    so con số của báo cáo với mô hình đang phục vụ: ngưỡng F1 lead 1 của fire_nwp (compare_kiemlam_nwp) hoặc fire_core
    (compare_kiemlam, fire_capture_check)
    hoặc F1 dòng A với F1 fire_core lead 1 trong evaluation_v4.json (f1_explain)."""
    meta = _model_meta()
    rel = meta.get("release") or "v4"
    nwp = name == "compare_kiemlam_nwp"
    try:
        thr_now = float(meta["thresholds"]["fire_nwp" if nwp else "fire_core"]["1"])
    except (KeyError, TypeError, ValueError):
        thr_now = None
    thr = (r.get("v4_nguong_F1") or {}).get("threshold") if name.startswith("compare_kiemlam") else r.get("threshold")
    match = None
    if thr is not None and thr_now is not None:
        match = abs(float(thr) - thr_now) < 5e-4
    elif name == "f1_explain":
        ev = _read_json(REPORTS_V4 / "evaluation_v4.json") or {}
        f1_now = ((ev.get("leads") or {}).get("1") or {}).get("v4_fire_core", {}).get("f1")
        rows = list((r.get("rows") or {}).values())
        if f1_now is not None and rows:
            match = abs(float(rows[0].get("f1", -1)) - float(f1_now)) < 1e-3 and ev.get("release") == rel
    if match and nwp:
        return {"release": rel, "label": f"{rel} + NWP", "verified": True,
                "note": f"Tính bằng mô hình {rel} + NWP (fire_nwp); đã đối chiếu với mô hình đang phục vụ."}
    if match:
        return {"release": rel, "label": f"{rel} lõi", "verified": True,
                "note": f"Tính bằng mô hình {rel} lõi (fire_core, không NWP); đã đối chiếu với mô hình đang phục vụ."}
    return {"release": None, "label": "mô hình cũ", "verified": False,
            "note": "Không khớp mô hình đang phục vụ: báo cáo có thể được tính bằng bản cũ, cần chạy lại."}


@router.get("/reports/{name}", dependencies=[Depends(admin_area)], summary="Báo cáo kiểm định đã tính sẵn (so với Kiểm lâm, giải thích F1, bắt cháy thật)")
def report(name: str) -> dict[str, Any]:
    if name not in REPORTS_WHITELIST:
        raise HTTPException(404, f"Không có báo cáo {name}")
    nwp = name == "compare_kiemlam_nwp"  # bản v5.0 + NWP nằm cạnh eval_summary_canonical.json
    r = _read_json((EVAL_DIR if nwp else REPORTS_V4) / f"{name}.json")
    if r is None:
        raise HTTPException(404, f"Chưa chạy scripts/{'stage3_build_compare_kiemlam' if nwp else name}.py")
    return {**r, "served_model": _report_model(name, r)}


# ───────── Giai đoạn 3: trang "Đánh giá mô hình" + "Bản đồ đánh giá" (chỉ đọc một nguồn số liệu chuẩn) ─────────
EVAL_DIR = REPORTS_V4.parent / "v6" / "stage2"  # reports/v6/stage2 (scripts/stage3_build_eval_json.py)


@lru_cache(maxsize=2)
def _eval_json(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _eval_summary() -> dict:
    p = EVAL_DIR / "eval_summary_canonical.json"
    if not p.is_file():
        raise HTTPException(404, "Chưa có reports/v6/stage2/eval_summary_canonical.json (chạy scripts/stage3_build_eval_json.py)")
    return _eval_json(str(p), p.stat().st_mtime)


@lru_cache(maxsize=1)
def _eval_grid() -> list[dict]:
    from vnfire.admin2025 import province_table
    from vnfire.grid import load_grid
    from vnfire.regions import region_names_of

    g = load_grid()
    pt = province_table()
    prov = g["grid_id"].astype(str).map(pt.set_index("grid_id")["province"]) if pt is not None else pd.Series([None] * len(g))
    reg = region_names_of(g)
    return [{"grid_id": str(gid), "lat": round(float(la), 4), "lon": round(float(lo), 4),
             "province": pv if isinstance(pv, str) else None, "region": str(rg)}
            for gid, la, lo, pv, rg in zip(g["grid_id"], g["lat_center"], g["lon_center"], prov, reg)]


@router.get("/eval/summary", summary="Số liệu đánh giá chuẩn (v5.0 + NWP, lead 1): điểm vận hành, PR/ROC/hiệu chuẩn, Kiểm lâm, vì sao giữ v5.0")
def eval_summary() -> dict[str, Any]:
    return _eval_summary()


@router.get("/eval/day", dependencies=[Depends(admin_area)], summary="Một ngày minh hoạ trong test: xác suất v5.0 + NWP từng ô, ô cháy VIIRS, điểm VIIRS, vụ báo chí")
def eval_day(date: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$")) -> dict[str, Any]:
    if date not in {p["date"] for p in _eval_summary().get("presets", [])}:
        raise HTTPException(404, f"{date} không nằm trong danh sách ngày minh hoạ")
    p = EVAL_DIR / "eval_days" / f"{date}.json"
    if not p.is_file():
        raise HTTPException(404, f"Thiếu {p.name} (chạy scripts/stage3_build_eval_json.py)")
    d = dict(_eval_json(str(p), p.stat().st_mtime))
    grid = _eval_grid()
    if len(grid) != len(d["p"]):
        raise HTTPException(500, "Lưới ô không khớp số ô của ngày minh hoạ")
    d["cells"] = grid
    return d
