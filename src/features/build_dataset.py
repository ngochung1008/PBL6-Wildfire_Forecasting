"""Dựng bảng ô-ngày gồm đặc trưng GFS, lớp tĩnh và nhãn.

Mỗi dòng ứng với một ô và một ngày phát dự báo `date`. Đặc trưng thời tiết lấy từ run 00 UTC cùng ngày,
đặc trưng tích lũy chỉ dùng các ngày trước. Mọi đặc trưng đều có trước 16:00 giờ Việt Nam ngày `date`.

    python -m src.features.build_dataset
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import fwi as fwi_system

ROOT = Path(__file__).resolve().parent.parent.parent
GFS_DIR = ROOT / "data" / "raw" / "gfs_cells"
STATIC_PATH = ROOT / "data" / "processed" / "static_cells.parquet"
LABEL_PATH = ROOT / "data" / "processed" / "fire_labels_gfa.parquet"
OUT_PATH = ROOT / "data" / "processed" / "features.parquet"
LEADS = (9, 18, 24, 30, 33)
CLIMATE_END = "2020-12-31"  # Train bắt đầu từ 2021, nên khí hậu cháy không chứa dữ liệu train, validation và test
NOON = LEADS.index(30)  # 13:00 giờ Việt Nam ngày hôm sau, gần đỉnh nóng và đáy ẩm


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
        "rh_min": rh.min(axis=0),
        "rh_mean": rh.mean(axis=0),
        "vpd_max": vpd.max(axis=0),
        "wind_max": wind.max(axis=0),
        "wind_mean": wind.mean(axis=0),
        "gust_max": d["gust"].max(axis=0),
        "rain_24h": d["apcp_window"],
        "soilw_mean": d["soilw"][0],
        "tcdc_mean": d["tcdc"].mean(axis=0),
        "dswrf_mean": d["dswrf"][0],
    }


def rolling_past(history: list[np.ndarray], window: int, n_cells: int | None = None) -> np.ndarray:
    """Tổng của `window` ngày trước. NaN nếu chưa đủ ngày hoặc có ngày thiếu, không giả định là 0."""
    if len(history) < window:
        size = n_cells if n_cells is not None else history[0].shape[0]
        return np.full(size, np.nan, dtype=np.float32)
    return np.sum(history[-window:], axis=0)


def build(start: date, end: date, gfs_dir: Path = GFS_DIR) -> pd.DataFrame:
    cells = json.loads((gfs_dir / "cells.json").read_text(encoding="utf-8"))
    grid_ids = np.array(cells["grid_id"])
    n = len(grid_ids)

    frames = []
    state = fwi_system.FWIState.initial(n)
    rain_history: list[np.ndarray] = []
    temp_history: list[np.ndarray] = []
    vpd_history: list[np.ndarray] = []
    dry_days = np.zeros(n, dtype=np.float32)
    dry_known = np.zeros(n, dtype=bool)  # Chỉ biết số ngày khô sau khi đã thấy một ngày mưa không đứt chuỗi
    missing: list[str] = []

    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        path = gfs_dir / f"{day.isoformat()}.npz"
        if not path.exists():
            missing.append(day.isoformat())
            # Thiếu một ngày làm đứt chuỗi tích lũy: đánh dấu NaN thay vì coi là không mưa
            rain_history.append(np.full(n, np.nan, dtype=np.float32))
            temp_history.append(np.full(n, np.nan, dtype=np.float32))
            vpd_history.append(np.full(n, np.nan, dtype=np.float32))
            dry_known[:] = False
            continue

        raw = np.load(path)
        data = {key: raw[key] for key in raw.files}
        row = daily_features(data)

        row["rain_7d"] = rolling_past(rain_history, 7, n)
        row["rain_30d"] = rolling_past(rain_history, 30, n)
        row["t2m_max_7d"] = rolling_past(temp_history, 7, n) / 7.0
        row["vpd_max_7d"] = rolling_past(vpd_history, 7, n) / 7.0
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

        rain_history.append(np.asarray(row["rain_24h"], dtype=np.float32))
        temp_history.append(np.asarray(row["t2m_max"], dtype=np.float32))
        vpd_history.append(np.asarray(row["vpd_max"], dtype=np.float32))
        wet = rain_history[-1] >= 1.0
        dry_days = np.where(wet, 0.0, dry_days + 1.0).astype(np.float32)
        dry_known |= wet

    if not frames:
        raise SystemExit("Chưa có file GFS trong khoảng đã chọn.")
    table = pd.concat(frames, ignore_index=True)
    print(f"Ngày có GFS: {table['date'].nunique()}, thiếu {len(missing)} ngày")
    return table


def add_fire_history(table: pd.DataFrame, labels: pd.DataFrame, climate_end: str = CLIMATE_END) -> pd.DataFrame:
    """Thêm hai đặc trưng từ lịch sử cháy.

    fire_climatology: tần suất ô-ngày có cháy của ô theo tháng, chỉ tính từ 2002 đến trước giai đoạn train,
    có làm trơn với tần suất chung của tháng để ô ít dữ liệu không bị về 0.
    fires_prev_7d: số ngày có cháy trong 7 ngày phát dự báo trước. Nhãn ngày d-1 là cháy ngày d, nên đã xảy ra trước giờ phát của ngày d.
    """
    history = labels[(labels["date"] >= "2002-01-01") & (labels["date"] <= climate_end)].copy()
    history["month"] = pd.to_datetime(history["date"]).dt.month
    days_per_month = pd.Series(pd.date_range("2002-01-01", climate_end).month).value_counts()
    counts = history.groupby(["grid_id", "month"]).size().rename("n").reset_index()
    month_total = history.groupby("month").size()
    n_cells = table["grid_id"].nunique()
    prior = (month_total / (days_per_month * n_cells)).rename("prior")
    prior_strength = 500.0  # Tương đương 500 ô-ngày; xấp xỉ một tháng nhân 19 năm thì dữ liệu của ô đã chiếm ưu thế

    result = table.copy()
    result["month"] = pd.to_datetime(result["date"]).dt.month
    result = result.merge(counts, on=["grid_id", "month"], how="left")
    result["n"] = result["n"].fillna(0)
    result["fire_climatology"] = (
        (result["n"] + prior_strength * result["month"].map(prior)) / (result["month"].map(days_per_month) + prior_strength)
    ).astype(np.float32)
    result = result.drop(columns=["n", "month"])

    wide = result.pivot(index="date", columns="grid_id", values="fire_label").sort_index()
    past = wide.shift(1).rolling(7, min_periods=7).sum()
    stacked = past.stack(future_stack=True).rename("fires_prev_7d").reset_index()
    return result.merge(stacked, on=["date", "grid_id"], how="left")


def main() -> None:
    table = build(date(2021, 1, 1), date(2025, 12, 31))
    static = pd.read_parquet(STATIC_PATH).rename(columns={"crop_ratio": "cropland_ratio"})
    # forest_ratio: toàn ô 27 km, kể cả phần ngoài biên giới và mặt nước.
    # forest_ratio_vn: lấy từ lưới rừng, chỉ tính phần trong lãnh thổ Việt Nam.
    static["forest_ratio"] = static["tree_ratio"] + static["mangrove_ratio"]
    grid = json.loads((ROOT / "data" / "processed" / "vietnam_grid_025_forest.geojson").read_text(encoding="utf-8"))
    vn_ratio = pd.DataFrame(
        [{"grid_id": f["properties"]["grid_id"], "forest_ratio_vn": f["properties"]["forest_ratio"]} for f in grid["features"]]
    )
    static = static.merge(vn_ratio, on="grid_id", how="left")
    keep = ["grid_id", "forest_ratio", "forest_ratio_vn", "grass_ratio", "cropland_ratio", "urban_ratio", "water_ratio", "elevation_mean", "elevation_std", "slope_mean"]
    table = table.merge(static[keep], on="grid_id", how="left")
    table = table.merge(pd.read_parquet(ROOT / "data" / "processed" / "human_cells.parquet"), on="grid_id", how="left")

    labels = pd.read_parquet(LABEL_PATH)
    table = table.merge(labels, on=["grid_id", "date"], how="left")
    for column in labels.columns:
        if column not in ("grid_id", "date"):
            table[column] = table[column].fillna(0).astype(np.int16)

    table = add_fire_history(table, labels)

    table.to_parquet(OUT_PATH, index=False)
    print(f"Đã ghi {OUT_PATH}: {len(table):,} dòng, {table.shape[1]} cột")


if __name__ == "__main__":
    main()
