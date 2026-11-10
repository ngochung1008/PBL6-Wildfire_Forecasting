"""Dựng bảng feature ứng viên theo ô-ngày, trước khi lọc.

Mỗi dòng (grid_id, date) là dự báo phát lúc 16:00 giờ Việt Nam ngày `date`. Mọi feature phải có trước giờ đó,
và cùng một quy tắc cho mọi năm để feature đồng nhất theo thời gian:

    GFS            run 00 UTC ngày `date`, các bước +9h đến +33h (16:00 ngày `date` đến 16:00 hôm sau)
    Tích lũy, FWI  chuỗi dự báo GFS của các ngày phát trước, không dùng giá trị của ngày đang dự báo
    NDVI, EVI      kỳ 16 ngày kết thúc ngày e được coi là có từ e+8 (độ trễ thường gặp của bản gốc)
    ONI            giá trị tháng M-1 nếu đã qua ngày 10, nếu chưa thì tháng M-2
    Cháy gần đây   MODIS đến hết ngày UTC `date`-1 (07:00 giờ Việt Nam ngày `date`)
    Khí hậu cháy   GFA 2003-2020, trước toàn bộ giai đoạn dữ liệu
    Lớp tĩnh       WorldCover 2021, DEM, Hansen 2000 và mất rừng đến 2020, dân số, đường

    python -m src.features.build_dataset
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.ai.features import fwi as fwi_system

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import (
    CELL_VIETNAM_FRACTION_PATH,
    DATA_INTERIM_DIR,
    FEATURES_CANDIDATES_PATH,
    GFA_IGNITIONS_PATH,
    GFS_CELLS_DIR,
    HANSEN_CELLS_PATH,
    HUMAN_CELLS_PATH,
    MODIS_FIRE_PIXELS_PATH,
    MODIS_NDVI_CELLS_PATH,
    STATIC_CELLS_PATH,
)

OUT_PATH = FEATURES_CANDIDATES_PATH
GFS_DIR = GFS_CELLS_DIR
LEADS = (9, 18, 24, 30, 33)
NOON = LEADS.index(30)  # 13:00 giờ Việt Nam ngày hôm sau, gần đỉnh nóng và đáy ẩm
NDVI_DELAY_DAYS = 8
CLIMATE_YEARS = (2003, 2020)
FIRST_DAY = date(2021, 1, 1)  # Ngày đầu có GFS
DATASET_START = "2021-01-31"  # Đủ 30 ngày mưa tích lũy và 60 ngày lịch sử cháy (MODIS từ 2020-12-01)
# Số ngày để chỉ số FWI quên giá trị khởi tạo, đo bằng scripts/measure_fwi_spinup.py.
# Trước mốc này để NaN thay vì giữ giá trị phụ thuộc vào trạng thái ban đầu tùy ý.
FWI_SPINUP_DAYS = {"ffmc": 5, "isi": 5, "dmc": 79, "fwi": 81, "bui": 162, "dc": 223}


def vpd_kpa(temp_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Áp suất hơi nước thiếu hụt theo công thức Tetens."""
    return 0.61078 * np.exp(17.27 * temp_c / (temp_c + 237.3)) * (1.0 - np.clip(rh, 0, 100) / 100.0)


def daily_features(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    temp = d["tmp2m"] - 273.15
    rh = d["rh2m"]
    wind = np.hypot(d["ugrd10m"], d["vgrd10m"])  # Tốc độ tính ở từng bước rồi mới lấy mean, max
    vpd = vpd_kpa(temp, rh)
    return {
        "t2m_max": temp.max(axis=0),
        "t2m_mean": temp.mean(axis=0),
        "t2m_min": temp.min(axis=0),
        "t2m_range": temp.max(axis=0) - temp.min(axis=0),
        "rh_min": rh.min(axis=0),
        "rh_mean": rh.mean(axis=0),
        "vpd_max": vpd.max(axis=0),
        "vpd_mean": vpd.mean(axis=0),
        "wind_max": wind.max(axis=0),
        "wind_mean": wind.mean(axis=0),
        "u10_mean": d["ugrd10m"].mean(axis=0),
        "v10_mean": d["vgrd10m"].mean(axis=0),
        "gust_max": d["gust"].max(axis=0),
        "rain_24h": d["apcp_window"],
        "soilw": d["soilw"][0],
        "tcdc_mean": d["tcdc"].mean(axis=0),
        "dswrf": d["dswrf"][0],
    }


MIN_COVERAGE = 0.8


def rolling_past(history: list[np.ndarray], window: int, n_cells: int | None = None) -> np.ndarray:
    """Tổng của `window` ngày trước.

    Ngày thiếu không bị coi là 0: tổng được ước bằng trung bình các ngày có nhân với `window`, khi có ít nhất
    80% số ngày. Chưa đủ ngày lịch sử thì NaN.
    """
    if len(history) < window:
        size = n_cells if n_cells is not None else history[0].shape[0]
        return np.full(size, np.nan, dtype=np.float32)
    recent = np.stack(history[-window:])
    present = np.isfinite(recent).sum(axis=0)
    with np.errstate(invalid="ignore"):
        total = np.nanmean(np.where(np.isfinite(recent), recent, np.nan), axis=0) * window
    return np.where(present >= MIN_COVERAGE * window, total, np.nan).astype(np.float32)


def build(start: date, end: date, gfs_dir: Path = GFS_DIR) -> pd.DataFrame:
    """Feature thời tiết, tích lũy và FWI từ GFS."""
    cells = json.loads((gfs_dir / "cells.json").read_text(encoding="utf-8"))
    grid_ids = np.array(cells["grid_id"])
    n = len(grid_ids)

    frames = []
    state = fwi_system.FWIState.initial(n)
    history: dict[str, list[np.ndarray]] = {"rain_24h": [], "t2m_max": [], "vpd_max": [], "rh_min": [], "soilw": []}
    dry_days = np.zeros(n, dtype=np.float32)
    dry_known = np.zeros(n, dtype=bool)  # Chỉ biết số ngày khô sau khi đã thấy một ngày mưa không đứt chuỗi
    missing: list[str] = []

    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        path = gfs_dir / f"{day.isoformat()}.npz"
        if not path.exists():
            missing.append(day.isoformat())
            # Thiếu một ngày làm đứt chuỗi tích lũy: đánh dấu NaN thay vì coi là không mưa
            for values in history.values():
                values.append(np.full(n, np.nan, dtype=np.float32))
            dry_known[:] = False
            continue

        raw = np.load(path)
        data = {key: raw[key] for key in raw.files}
        row = daily_features(data)

        for window in (3, 7, 14, 30):
            row[f"rain_{window}d"] = rolling_past(history["rain_24h"], window, n)
        row["t2m_max_7d"] = rolling_past(history["t2m_max"], 7, n) / 7.0
        row["vpd_max_7d"] = rolling_past(history["vpd_max"], 7, n) / 7.0
        row["rh_min_7d"] = rolling_past(history["rh_min"], 7, n) / 7.0
        row["soilw_change_7d"] = row["soilw"] - history["soilw"][-7] if len(history["soilw"]) >= 7 else np.full(n, np.nan, np.float32)
        row["dry_days"] = np.where(dry_known, dry_days, np.nan).astype(np.float32)

        temp_noon = data["tmp2m"][NOON] - 273.15
        rh_noon = data["rh2m"][NOON]
        wind_noon_kmh = np.hypot(data["ugrd10m"][NOON], data["vgrd10m"][NOON]) * 3.6
        state, indices = fwi_system.step(state, temp_noon, rh_noon, wind_noon_kmh, data["apcp_window"], day.month)
        row.update(indices)

        doy = day.timetuple().tm_yday
        frame = pd.DataFrame({key: np.asarray(value, dtype=np.float32) for key, value in row.items()})
        frame.insert(0, "grid_id", grid_ids)
        frame.insert(1, "date", day.isoformat())
        frame["sin_doy"] = np.float32(np.sin(2 * np.pi * doy / 365.25))
        frame["cos_doy"] = np.float32(np.cos(2 * np.pi * doy / 365.25))
        frames.append(frame)

        for key, values in history.items():
            values.append(np.asarray(row[key], dtype=np.float32))
        wet = history["rain_24h"][-1] >= 1.0
        dry_days = np.where(wet, 0.0, dry_days + 1.0).astype(np.float32)
        dry_known |= wet

    if not frames:
        raise SystemExit("Chưa có file GFS trong khoảng đã chọn.")
    table = pd.concat(frames, ignore_index=True)
    print(f"Ngày có GFS: {table['date'].nunique()}, thiếu {len(missing)} ngày: {missing}", flush=True)
    return table


def static_features() -> pd.DataFrame:
    static = pd.read_parquet(STATIC_CELLS_PATH).drop(columns=["province", "worldcover_pixels"])
    for path in (HANSEN_CELLS_PATH, HUMAN_CELLS_PATH, CELL_VIETNAM_FRACTION_PATH):
        static = static.merge(pd.read_parquet(path), on="grid_id", how="left")
    return static


def ndvi_features(dates: pd.Series) -> pd.DataFrame:
    """Kỳ NDVI mới nhất đã có ở mỗi ngày phát dự báo, gộp Terra và Aqua.

    Mỗi kỳ lấy bản xử lý mới nhất, gộp các tile theo số pixel rừng hợp lệ. ndvi_change so với kỳ cùng vệ tinh
    16 ngày trước, để không lẫn chênh lệch giữa hai vệ tinh.
    """
    raw = pd.read_parquet(MODIS_NDVI_CELLS_PATH)
    raw = raw.sort_values("produced").drop_duplicates(["grid_id", "satellite", "start", "tile"], keep="last")
    weight = raw["n_forest_valid"].astype(float)
    raw = raw.assign(w=weight, ndvi_w=raw["ndvi_forest"].fillna(0) * weight, evi_w=raw["evi_forest"].fillna(0) * weight)
    comp = raw.groupby(["grid_id", "satellite", "start", "end"]).agg(
        w=("w", "sum"), ndvi_w=("ndvi_w", "sum"), evi_w=("evi_w", "sum"), ndvi_all=("ndvi_all", "mean")
    ).reset_index()
    comp["ndvi_forest"] = np.where(comp["w"] > 0, comp["ndvi_w"] / comp["w"].where(comp["w"] > 0), np.nan)
    comp["evi_forest"] = np.where(comp["w"] > 0, comp["evi_w"] / comp["w"].where(comp["w"] > 0), np.nan)
    comp = comp.sort_values(["grid_id", "satellite", "start"])
    previous = comp.groupby(["grid_id", "satellite"])[["ndvi_forest", "start"]].shift(1)
    gap = (pd.to_datetime(comp["start"]) - pd.to_datetime(previous["start"])).dt.days
    comp["ndvi_change"] = (comp["ndvi_forest"] - previous["ndvi_forest"]).where(gap == 16)
    comp["available"] = pd.to_datetime(comp["end"]) + pd.Timedelta(days=NDVI_DELAY_DAYS)
    comp = comp.sort_values("available")[["grid_id", "available", "end", "ndvi_forest", "evi_forest", "ndvi_all", "ndvi_change"]]

    query = pd.DataFrame({"date": pd.to_datetime(dates.unique())}).sort_values("date")
    out = []
    for grid_id, part in comp.groupby("grid_id"):
        # Kỳ có ngày kết thúc muộn nhất trong số kỳ đã có (hai vệ tinh lệch nhau 8 ngày nên thứ tự có sẵn trùng thứ tự kết thúc)
        merged = pd.merge_asof(query, part, left_on="date", right_on="available", direction="backward")
        merged["grid_id"] = grid_id
        out.append(merged)
    result = pd.concat(out, ignore_index=True)
    result["ndvi_age"] = (result["date"] - pd.to_datetime(result["end"])).dt.days.astype("float32")
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    return result[["grid_id", "date", "ndvi_forest", "evi_forest", "ndvi_all", "ndvi_change", "ndvi_age"]]


def oni_feature(dates: pd.Series) -> pd.DataFrame:
    rows = []
    for line in (ROOT / "data" / "raw" / "climate" / "oni.data").read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) == 13 and parts[0].isdigit():
            rows += [(int(parts[0]), month, float(value)) for month, value in enumerate(parts[1:], start=1)]
    oni = {(y, m): v for y, m, v in rows if v > -99}
    day = pd.to_datetime(pd.Series(dates.unique()))
    lag = np.where(day.dt.day >= 10, 1, 2)
    source = day.dt.to_period("M") - lag
    values = [oni.get((p.year, p.month), np.nan) for p in source]
    return pd.DataFrame({"date": day.dt.strftime("%Y-%m-%d"), "oni": np.asarray(values, dtype=np.float32)})


def fire_history(table: pd.DataFrame) -> pd.DataFrame:
    """Cháy gần đây từ MODIS, chỉ dùng ngày UTC trước ngày phát. Ngày không có vệ tinh không được tính là 0."""
    sys.path.insert(0, str(ROOT))
    from src.data.processing.build_labels import pixel_groups, satellite_days

    covered = satellite_days()
    both = covered["MOD"] & covered["MYD"]
    days = pd.date_range("2020-12-01", table["date"].max())
    observed = pd.Series(days.strftime("%Y-%m-%d").isin(sorted(both)), index=days)
    grid_ids = sorted(table["grid_id"].unique())
    groups = pixel_groups(pd.read_parquet(MODIS_FIRE_PIXELS_PATH))

    def daily(frame: pd.DataFrame) -> pd.DataFrame:
        hit = frame.drop_duplicates(["grid_id", "date"]).assign(v=1.0)
        wide = hit.pivot(index="date", columns="grid_id", values="v")
        wide.index = pd.to_datetime(wide.index)
        wide = wide.reindex(index=days, columns=grid_ids).fillna(0.0)
        return wide.where(observed, np.nan, axis=0)

    forest, nonforest = daily(groups["main"]), daily(groups["nonforest"])
    features = {}
    # Dịch 1 ngày: giá trị ở ngày phát d chỉ chứa đến ngày UTC d-1
    features["fire_prev_1d"] = forest.shift(1)
    for window in (7, 30):
        features[f"fire_prev_{window}d"] = forest.shift(1).rolling(window, min_periods=1).sum()
    features["nonforest_fire_prev_7d"] = nonforest.shift(1).rolling(7, min_periods=1).sum()
    seen = pd.DataFrame(np.repeat(np.arange(len(days), dtype=float)[:, None], len(grid_ids), axis=1), index=days, columns=grid_ids)  # Số ngày lịch sử trước ngày phát
    last = pd.DataFrame(np.where(forest.fillna(0.0) > 0, np.arange(len(days))[:, None], np.nan), index=days, columns=grid_ids).ffill().shift(1)
    since = np.arange(len(days))[:, None] - last
    # Chặn ở 60 để mọi năm cùng thang đo. Chưa thấy cháy nhưng đã đủ 60 ngày lịch sử thì là 60.
    features["days_since_fire"] = since.clip(upper=60).where(since.notna(), np.where(seen >= 60, 60.0, np.nan))

    stacked = [frame.stack(future_stack=True).rename(name) for name, frame in features.items()]
    result = pd.concat(stacked, axis=1).reset_index().rename(columns={"level_0": "date", "level_1": "grid_id"})
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    return result


def gfa_climatology(grid_ids: list[str]) -> pd.DataFrame:
    """Tần suất ngày có cháy rừng GFA theo ô và tháng, 2003-2020, làm trơn về tần suất chung của tháng."""
    gfa = pd.read_parquet(GFA_IGNITIONS_PATH)
    years = gfa["start_date"].dt.year
    gfa = gfa[gfa["in_forest_grid"] & gfa["forest_fire"] & years.between(*CLIMATE_YEARS)]
    hits = gfa.assign(day=gfa["start_date"].dt.normalize()).drop_duplicates(["grid_id", "day"])
    hits = hits.assign(month=hits["day"].dt.month).groupby(["grid_id", "month"]).size().rename("n")
    days_per_month = pd.Series(pd.date_range(f"{CLIMATE_YEARS[0]}-01-01", f"{CLIMATE_YEARS[1]}-12-31").month).value_counts()
    full = pd.MultiIndex.from_product([grid_ids, range(1, 13)], names=["grid_id", "month"]).to_frame(index=False)
    full = full.merge(hits.reset_index(), on=["grid_id", "month"], how="left").fillna({"n": 0})
    prior = full.groupby("month")["n"].sum() / (days_per_month * len(grid_ids))
    strength = 500.0
    full["gfa_climatology"] = ((full["n"] + strength * full["month"].map(prior)) / (full["month"].map(days_per_month) + strength)).astype(np.float32)
    return full[["grid_id", "month", "gfa_climatology"]]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    table = build(FIRST_DAY, date(2025, 12, 31))
    for column, days in FWI_SPINUP_DAYS.items():
        table.loc[table["date"] < (FIRST_DAY + timedelta(days=days)).isoformat(), column] = np.nan
    table = table.merge(static_features(), on="grid_id", how="left")
    print("Gắn NDVI...", flush=True)
    table = table.merge(ndvi_features(table["date"]), on=["grid_id", "date"], how="left")
    table = table.merge(oni_feature(table["date"]), on="date", how="left")
    print("Gắn lịch sử cháy...", flush=True)
    table = table.merge(fire_history(table), on=["grid_id", "date"], how="left")
    table["month"] = pd.to_datetime(table["date"]).dt.month
    table = table.merge(gfa_climatology(sorted(table["grid_id"].unique())), on=["grid_id", "month"], how="left").drop(columns="month")
    table = table[table["date"] >= DATASET_START]
    numeric = table.columns.difference(["grid_id", "date"])
    table[numeric] = table[numeric].astype(np.float32)
    table = table.sort_values(["date", "grid_id"], ignore_index=True)
    table.to_parquet(OUT_PATH, index=False)
    print(f"Đã ghi {OUT_PATH}: {len(table):,} dòng, {len(numeric)} feature ứng viên", flush=True)


if __name__ == "__main__":
    main()
