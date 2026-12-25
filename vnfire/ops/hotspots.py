"""Điểm cháy vệ tinh gần đây (VIIRS 375 m + MODIS 1 km, NASA FIRMS NRT) — lớp "đang cháy" của bản đồ.

Đây là PHÁT HIỆN (cháy đã xảy ra, vệ tinh đã thấy), không phải dự báo. Mỗi lần chạy daily (07:15 và 18:30 giờ VN)
sau khi tải FIRMS NRT, hàm ``export_recent`` ghi ``data/v4/predictions/hotspots_recent.parquet`` (72 giờ gần nhất)
và ``hotspots_recent.json`` (thời điểm tạo, số điểm). Mỗi điểm được gắn ô 0,1°, tỉnh (tên sau sáp nhập 2025) và
mức rủi ro mà bản tin tối hôm trước (lead 1) đã dự báo cho ô đó — để thấy ngay "cháy này có được cảnh báo không".

    python -X utf8 -m vnfire.ops.hotspots            # dựng lại từ kho NRT ở local
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from vnfire.config import V4_INTERIM, V4_PRED, V4_STATIC, now_vn

OUT = V4_PRED / "hotspots_recent.parquet"
OUT_META = V4_PRED / "hotspots_recent.json"
VIIRS_NRT = V4_INTERIM / "firms_nrt_points.parquet"
MODIS_NRT = V4_INTERIM / "modis_nrt_points.parquet"
CLASSES = ["forest", "wildland", "agro", "other", "industrial"]


def _load(hours: int) -> pd.DataFrame:
    end = pd.Timestamp(now_vn().replace(tzinfo=None))
    start = end - pd.Timedelta(hours=hours)
    parts = []
    if VIIRS_NRT.is_file():
        v = pd.read_parquet(VIIRS_NRT)
        v = v[v["vn_datetime"] >= start]
        parts.append(pd.DataFrame({
            "lat": v["latitude"], "lon": v["longitude"], "vn_datetime": v["vn_datetime"], "sensor": "VIIRS",
            "satellite": v["satellite"].astype(str), "frp": v["frp"], "confidence": v["confidence"].astype(str),
            "daynight": v["daynight"].astype(str), "fire_class": v["fire_class"].astype(str), "cell_idx": v["cell_idx"],
        }))
    if MODIS_NRT.is_file():
        m = pd.read_parquet(MODIS_NRT)
        m = m[m["vn_datetime"] >= start]
        parts.append(pd.DataFrame({
            "lat": m["latitude"], "lon": m["longitude"], "vn_datetime": m["vn_datetime"], "sensor": "MODIS",
            "satellite": m["satellite"].astype(str), "frp": m["frp"], "confidence": "",
            "daynight": "", "fire_class": "", "cell_idx": m["cell_idx"],
        }))
    if not parts:
        return pd.DataFrame(columns=["lat", "lon", "vn_datetime", "sensor", "satellite", "frp", "confidence", "daynight",
                                     "fire_class", "cell_idx"])
    df = pd.concat(parts, ignore_index=True)
    return df[df["cell_idx"].notna() & (df["cell_idx"] >= 0)].reset_index(drop=True)


def _forecast_for(df: pd.DataFrame) -> pd.DataFrame:
    """Mức rủi ro mà bản tin as-of (ngày cháy − 1) đã cho ô đó ở lead 1 (nếu có bản tin ở local)."""
    df["forecast_p"] = np.nan
    df["forecast_level"] = -1
    df["forecast_alert"] = False
    for day, g in df.groupby(df["vn_datetime"].dt.normalize()):
        f = V4_PRED / str((day - pd.Timedelta(days=1)).date()) / "cells.parquet"
        if not f.is_file():
            continue
        c = pd.read_parquet(f, columns=["cell_idx", "lead", "p_fire", "alert", "risk_level"])
        c = c[c["lead"] == 1].set_index("cell_idx")
        idx = g["cell_idx"].astype(int).to_numpy()
        hit = c.reindex(idx)
        df.loc[g.index, "forecast_p"] = hit["p_fire"].to_numpy()
        df.loc[g.index, "forecast_level"] = hit["risk_level"].fillna(-1).astype(int).to_numpy()
        df.loc[g.index, "forecast_alert"] = hit["alert"].fillna(False).astype(bool).to_numpy()
    return df


def _attach_place(df: pd.DataFrame) -> pd.DataFrame:
    from vnfire.grid import load_grid

    gid = load_grid()["grid_id"].to_numpy()  # thứ tự hàng == cell_idx
    df["grid_id"] = gid[df["cell_idx"].astype(int).to_numpy()]
    df["province"] = ""
    osm = V4_STATIC / "cell_province_osm.parquet"
    if osm.is_file():
        prov = pd.read_parquet(osm, columns=["grid_id", "province"]).set_index("grid_id")["province"]
        df["province"] = df["grid_id"].map(prov).fillna("").to_numpy()
    return df


def build_recent(hours: int = 72) -> pd.DataFrame:
    df = _load(hours)
    if df.empty:
        return df
    df = _attach_place(df)
    df = _forecast_for(df)
    df["cell_idx"] = df["cell_idx"].astype(np.int32)
    return df.sort_values("vn_datetime", ascending=False).reset_index(drop=True)


def export_recent(hours: int = 72) -> dict:
    """Ghi lớp điểm cháy gần đây; không bao giờ làm hỏng bản tin (lỗi chỉ được ghi lại)."""
    try:
        df = build_recent(hours)
        V4_PRED.mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT, index=False)
        meta = {"generated_at_vn": now_vn().isoformat(timespec="minutes"), "hours": hours, "n_points": int(len(df)),
                "last_detection_vn": None if df.empty else str(df["vn_datetime"].max()),
                "n_forest": int((df["fire_class"] == "forest").sum()) if len(df) else 0,
                "source": "NASA FIRMS NRT: VIIRS S-NPP/NOAA-20/NOAA-21 375 m + MODIS 1 km"}
        OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return meta
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200]}


if __name__ == "__main__":
    print(json.dumps(export_recent(), ensure_ascii=False, indent=1))
