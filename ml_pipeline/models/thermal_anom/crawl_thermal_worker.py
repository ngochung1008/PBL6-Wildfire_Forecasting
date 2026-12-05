"""Worker Thu thập Dữ liệu Dị thường Nhiệt (Model 3 — Himawari-9 B07/B13 10m + NASA FIRMS VIIRS 375m).

Nhiệm vụ Giai đoạn 2:
1. Tải dữ liệu hồng ngoại Himawari-9 chu kỳ 10 phút (`B07 3.9µm` - `B13 10.4µm`, mảnh `S0410`, `S0510`)
   từ AWS Open Data (`s3://noaa-himawari9`, không cần API key).
2. Tải điểm dị nhiệt NASA FIRMS VIIRS 375m (Suomi-NPP & NOAA-20 NRT SEA 24h công khai, hoặc theo `FIRMS_MAP_KEY`).
3. Tính ngưỡng vật lý bối cảnh theo vùng sinh thái (`contextual_delta_bt_k = delta_bt - median_vùng`),
   loại bỏ nguồn nhiệt công nghiệp/giàn khoan (`CONFIRMED_NEGATIVE_SOURCES`), và xuất chuẩn `thermal_anom_10m`.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from ml_pipeline.core.config.settings import SYNCED_DATA_DIR, THERMAL_ANOM_DATA_DIR
from ml_pipeline.core.constants import DEFAULT_BBOX
from ml_pipeline.core.schemas.multimodal_schema import validate_multimodal_df
from ml_pipeline.ingestion.download_firms import FIRMSDownloader
from ml_pipeline.ingestion.himawari_hsd import (
    fetch_latest_slot_utc,
    fetch_vietnam_thermal_ir_patch,
    unpack_bbox,
)
from ml_pipeline.sync.temporal_aligner import (
    assign_causal_issue_date,
    assign_vietnam_grid_id,
    format_slot_id,
    load_grid_metadata,
    snap_to_10m_slot_utc,
    utc_to_ict,
)
from ml_pipeline.sync.build_cross_verified_labels import flag_confirmed_negative_pixels

PUBLIC_VIIRS_24H_URLS: tuple[str, ...] = (
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_SouthEast_Asia_24h.csv",
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_SouthEast_Asia_24h.csv",
)

# Ngưỡng sàng lọc mây lạnh (Kelvin) cho B13 (10.4µm)
CLOUD_SCREEN_BT13_MIN_K = 265.0


def fetch_firms_viirs_hotspots(
    bbox: tuple[float, float, float, float] | dict[str, float] = DEFAULT_BBOX,
    map_key: str | None = None,
    day_range: int = 1,
    timeout: int = 25,
) -> pd.DataFrame:
    """Tải điểm dị nhiệt VIIRS 375m gần thời gian thực từ NASA FIRMS và ánh xạ về 460 ô Việt Nam."""
    lon_min, lat_min, lon_max, lat_max = unpack_bbox(bbox)
    bbox_tuple = (lon_min, lat_min, lon_max, lat_max)
    frames: list[pd.DataFrame] = []
    api_key = map_key or os.getenv("FIRMS_MAP_KEY", "").strip()

    if api_key:
        dl = FIRMSDownloader(map_key=api_key, timeout=timeout)
        for src_name in ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"):
            try:
                tmp_csv = THERMAL_ANOM_DATA_DIR / f"_tmp_{src_name}_{day_range}d.csv"
                dl.download_nrt_area(source=src_name, bbox=bbox_tuple, day_range=day_range, out_csv=tmp_csv)
                df_src = pd.read_csv(tmp_csv)
                if not df_src.empty:
                    df_src["viirs_product"] = src_name
                    frames.append(df_src)
            except Exception:
                continue
    else:
        for url in PUBLIC_VIIRS_24H_URLS:
            try:
                resp = requests.get(url, timeout=timeout)
                resp.raise_for_status()
                df_src = pd.read_csv(StringIO(resp.text))
                if not df_src.empty:
                    df_src["viirs_product"] = Path(url).stem
                    frames.append(df_src)
            except Exception:
                continue

    if not frames:
        return pd.DataFrame(
            columns=[
                "grid_id",
                "lat",
                "lon",
                "acq_utc",
                "slot_10m_utc",
                "frp_mw",
                "conf_score",
                "is_negative_source",
            ]
        )

    raw = pd.concat(frames, ignore_index=True)
    raw["lat"] = pd.to_numeric(raw["latitude"], errors="coerce")
    raw["lon"] = pd.to_numeric(raw["longitude"], errors="coerce")
    raw = raw[
        (raw["lat"] >= lat_min)
        & (raw["lat"] <= lat_max)
        & (raw["lon"] >= lon_min)
        & (raw["lon"] <= lon_max)
    ].copy()

    if raw.empty:
        return raw.reindex(
            columns=[
                "grid_id",
                "lat",
                "lon",
                "acq_utc",
                "slot_10m_utc",
                "frp_mw",
                "conf_score",
                "is_negative_source",
            ]
        )

    raw["grid_id"] = assign_vietnam_grid_id(raw["lat"], raw["lon"])
    raw = raw.dropna(subset=["grid_id"]).copy()

    # Chuẩn hóa `acq_date` + `acq_time` (HHMM UTC) -> `slot_10m_utc`
    hhmm_str = raw["acq_time"].astype(str).str.zfill(4)
    dt_str = raw["acq_date"].astype(str) + " " + hhmm_str.str.slice(0, 2) + ":" + hhmm_str.str.slice(2, 4) + ":00"
    raw["acq_utc"] = pd.to_datetime(dt_str, utc=True, errors="coerce")
    raw["slot_10m_utc"] = snap_to_10m_slot_utc(raw["acq_utc"])
    raw["frp_mw"] = pd.to_numeric(raw["frp"], errors="coerce").fillna(0.0).clip(lower=0.0)

    # Chuẩn hóa cột `confidence` VIIRS (`high/h`, `nominal/n`, `low/l` hoặc số 0..100)
    conf_raw = raw["confidence"].astype(str).str.strip().str.lower()
    conf_map = {"h": 0.95, "high": 0.95, "n": 0.70, "nominal": 0.70, "l": 0.30, "low": 0.30}
    conf_num = pd.to_numeric(raw["confidence"], errors="coerce") / 100.0
    raw["conf_score"] = conf_raw.map(conf_map).fillna(conf_num).fillna(0.50).clip(0.0, 1.0)

    return flag_confirmed_negative_pixels(raw)


def _compute_baseline_thermal_score(
    contextual_delta_bt: float,
    viirs_frp_mw: float,
    is_neg_only: bool,
) -> float:
    """Tính điểm dị thường nhiệt chuẩn hóa [0, 1] kết hợp ngưỡng vật lý B07-B13 & FRP VIIRS."""
    if is_neg_only:
        return 0.0
    # Tín hiệu vật lý Himawari: vượt nền sinh thái >= 2K bắt đầu cảnh báo, >= 10K bão hòa 1.0
    himawari_sig = float(np.clip((contextual_delta_bt - 2.0) / 8.0, 0.0, 1.0)) if np.isfinite(contextual_delta_bt) else 0.0
    # Tín hiệu VIIRS FRP (MW): log1p(FRP) / log1p(80)
    viirs_sig = float(np.clip(np.log1p(max(0.0, viirs_frp_mw)) / np.log1p(80.0), 0.0, 1.0))
    return round(float(max(viirs_sig, 0.65 * himawari_sig + 0.35 * viirs_sig)), 4)


def run_thermal_worker_slot(
    slot_utc: datetime | str | None = None,
    viirs_window_hours: int = 12,
    map_key: str | None = None,
    cache_hsd: bool = False,
    out_dir: Path = THERMAL_ANOM_DATA_DIR,
    sync_out_path: Path = SYNCED_DATA_DIR / "thermal_10m.parquet",
) -> pd.DataFrame:
    """Chạy 1 chu kỳ thu thập 10 phút Himawari-9 B07/B13 kết hợp NASA FIRMS VIIRS 375m."""
    if slot_utc is None:
        slot_dt = fetch_latest_slot_utc(bands=("B07", "B13"))
    else:
        slot_dt = snap_to_10m_slot_utc(slot_utc)[0].to_pydatetime()

    slot_id = format_slot_id(slot_dt)
    cache_dir = (out_dir / "hsd_cache" / slot_id) if cache_hsd else None
    ir_npz = out_dir / "ir_patches" / f"H09_VN_IR_{slot_id}.npz"

    ir_patch = fetch_vietnam_thermal_ir_patch(
        slot_utc=slot_dt,
        bbox=DEFAULT_BBOX,
        step_deg=0.02,
        cache_dir=cache_dir,
        save_npz_path=ir_npz,
    )

    viirs_df = fetch_firms_viirs_hotspots(bbox=DEFAULT_BBOX, map_key=map_key, day_range=1)
    if not viirs_df.empty:
        viirs_raw_path = out_dir / "viirs" / f"viirs_{slot_id}.parquet"
        viirs_raw_path.parent.mkdir(parents=True, exist_ok=True)
        viirs_df.to_parquet(viirs_raw_path, index=False)

    grid_meta = load_grid_metadata()
    bt_b07 = ir_patch["bt_b07_k"]
    bt_b13 = ir_patch["bt_b13_k"]
    delta_bt = ir_patch["delta_bt_k"]
    lats = ir_patch["grid_lats"]
    lons = ir_patch["grid_lons"]

    # Bước 1: Tính chênh lệch nhiệt B07/B13 thô cho từng ô lưới (loại bỏ pixel mây lạnh BT13 < 265K)
    cell_raw_stats: list[dict[str, Any]] = []
    for rec in grid_meta.itertuples(index=False):
        r_mask = np.abs(lats - rec.lat_center) <= 0.125
        c_mask = np.abs(lons - rec.lon_center) <= 0.125
        sub_b07 = bt_b07[np.ix_(r_mask, c_mask)]
        sub_b13 = bt_b13[np.ix_(r_mask, c_mask)]
        sub_dbt = delta_bt[np.ix_(r_mask, c_mask)]

        clear = np.isfinite(sub_b07) & np.isfinite(sub_b13) & (sub_b13 >= CLOUD_SCREEN_BT13_MIN_K)
        if clear.any():
            b07_p95 = float(np.nanpercentile(sub_b07[clear], 95))
            b13_med = float(np.nanmedian(sub_b13[clear]))
            dbt_p95 = float(np.nanpercentile(sub_dbt[clear], 95))
        else:
            b07_p95 = float("nan")
            b13_med = float("nan")
            dbt_p95 = float("nan")

        cell_raw_stats.append(
            {
                "grid_id": rec.grid_id,
                "ecoregion": rec.ecoregion,
                "bt_b07_k": b07_p95,
                "bt_b13_k": b13_med,
                "delta_bt_k": dbt_p95,
            }
        )

    cell_df = pd.DataFrame(cell_raw_stats)
    # Bước 2: Contextual background median theo vùng sinh thái (khử chu kỳ nắng ban ngày)
    region_med = cell_df.groupby("ecoregion")["delta_bt_k"].transform("median")
    global_med = float(cell_df["delta_bt_k"].median()) if cell_df["delta_bt_k"].notna().any() else 0.0
    cell_df["contextual_delta_bt_k"] = (
        cell_df["delta_bt_k"] - region_med.fillna(global_med)
    ).astype(np.float32)

    # Bước 3: Lọc cửa sổ VIIRS đồng bộ (<= slot_utc, trong `viirs_window_hours`)
    ts_utc = pd.Timestamp(slot_dt).tz_convert("UTC")
    ts_ict = utc_to_ict(pd.DatetimeIndex([ts_utc]))[0]
    issue_date = str(assign_causal_issue_date(pd.DatetimeIndex([ts_utc])).iloc[0])

    v_win = pd.DataFrame()
    if not viirs_df.empty:
        t_lo = ts_utc - pd.Timedelta(hours=viirs_window_hours)
        v_win = viirs_df[(viirs_df["acq_utc"] >= t_lo) & (viirs_df["acq_utc"] <= ts_utc)].copy()

    viirs_by_grid: dict[str, dict[str, Any]] = {}
    if not v_win.empty:
        for gid, grp in v_win.groupby("grid_id"):
            clean_grp = grp[~grp["is_negative_source"]]
            neg_only = len(grp) > 0 and len(clean_grp) == 0
            viirs_by_grid[str(gid)] = {
                "viirs_frp_mw": float(clean_grp["frp_mw"].max()) if not clean_grp.empty else 0.0,
                "viirs_hotspot_count": int(len(clean_grp)),
                "viirs_max_conf": float(clean_grp["conf_score"].max()) if not clean_grp.empty else 0.0,
                "is_confirmed_negative_source": bool(neg_only),
            }

    out_rows: list[dict[str, Any]] = []
    for row in cell_df.itertuples(index=False):
        v_info = viirs_by_grid.get(
            row.grid_id,
            {
                "viirs_frp_mw": 0.0,
                "viirs_hotspot_count": 0,
                "viirs_max_conf": 0.0,
                "is_confirmed_negative_source": False,
            },
        )
        score = _compute_baseline_thermal_score(
            contextual_delta_bt=float(row.contextual_delta_bt_k),
            viirs_frp_mw=v_info["viirs_frp_mw"],
            is_neg_only=v_info["is_confirmed_negative_source"],
        )
        out_rows.append(
            {
                "grid_id": row.grid_id,
                "slot_10m_utc": ts_utc,
                "timestamp_10m_ict": ts_ict,
                "issue_date": issue_date,
                "bt_b07_k": row.bt_b07_k,
                "bt_b13_k": row.bt_b13_k,
                "delta_bt_k": row.delta_bt_k,
                "contextual_delta_bt_k": row.contextual_delta_bt_k,
                "viirs_frp_mw": v_info["viirs_frp_mw"],
                "viirs_hotspot_count": v_info["viirs_hotspot_count"],
                "viirs_max_conf": v_info["viirs_max_conf"],
                "thermal_anomaly_score": score,
                "is_confirmed_negative_source": v_info["is_confirmed_negative_source"],
                "source": "fused_thermal" if v_info["viirs_hotspot_count"] > 0 else "himawari9_hsd",
            }
        )

    out_df = validate_multimodal_df(pd.DataFrame(out_rows), "thermal_anom_10m", strict=True)
    sync_out_path.parent.mkdir(parents=True, exist_ok=True)
    if sync_out_path.is_file():
        prev = pd.read_parquet(sync_out_path)
        combined = pd.concat([prev[prev["slot_10m_utc"] != ts_utc], out_df], ignore_index=True)
        combined.to_parquet(sync_out_path, index=False)
    else:
        out_df.to_parquet(sync_out_path, index=False)
    return out_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model 3 Thermal Anomaly 10m Worker (Himawari-9 + VIIRS)")
    parser.add_argument("--slot-utc", type=str, default=None, help="ISO UTC (mặc định: lấy slot mới nhất trên S3)")
    parser.add_argument("--viirs-window-hours", type=int, default=12)
    parser.add_argument("--map-key", type=str, default=None, help="NASA FIRMS MAP_KEY (tùy chọn)")
    parser.add_argument("--cache-hsd", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = run_thermal_worker_slot(
        slot_utc=args.slot_utc,
        viirs_window_hours=args.viirs_window_hours,
        map_key=args.map_key,
        cache_hsd=args.cache_hsd,
    )
    slot_val = df["slot_10m_utc"].iloc[0] if not df.empty else "N/A"
    top = df.sort_values("thermal_anomaly_score", ascending=False).head(5)
    print(f"[Model 3 Thermal Worker] Slot UTC={slot_val}, cells={len(df)}, valid_bt07={df['bt_b07_k'].notna().sum()}")
    print(
        top[
            [
                "grid_id",
                "bt_b07_k",
                "bt_b13_k",
                "contextual_delta_bt_k",
                "viirs_frp_mw",
                "viirs_hotspot_count",
                "thermal_anomaly_score",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
