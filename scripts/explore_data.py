"""Tính số liệu khám phá dữ liệu và xuất docs/data_exploration.html.

Chỉ mô tả dữ liệu, không chọn feature và không chốt nhãn. So sánh thời tiết với cháy chỉ dùng 2021-2023 (train);
năm test 2025 chỉ được đếm số lượng và độ thiếu, không phân tích quan hệ với cháy.

    python scripts/explore_data.py

Cần: data/processed/*, data/raw/gfs_cells, data/raw/admin. Nếu pixel MODIS chưa có cột tree_cover_2000 thì cần thêm data/raw/hansen.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    ADMIN_RAW_DIR,
    CELL_VIETNAM_FRACTION_PATH,
    CLIMATE_RAW_DIR,
    DOCS_DIR,
    EXPLORATION_SUMMARY_PATH,
    FIRE_EVENTS_JSON_PATH,
    FIRE_LABELS_GFA_PATH,
    GFA_IGNITIONS_PATH,
    GFS_CELLS_DIR,
    GRID_GEOJSON_PATH,
    HANSEN_CELLS_PATH,
    HUMAN_CELLS_PATH,
    MODIS_FIRE_PIXELS_PATH,
    MODIS_FIRE_RAW_DIR,
    MODIS_NDVI_CELLS_PATH,
    STATIC_CELLS_PATH,
)
from scripts.match_fire_events import RADIUS_KM, USABLE_LEVELS, haversine_km
from src.features.build_dataset import build

GFS_DIR = GFS_CELLS_DIR
FIRE_ITEMS = MODIS_FIRE_RAW_DIR / "items.json"
GADM_ZIP = ADMIN_RAW_DIR / "gadm41_VNM_1.json.zip"
ONI_PATH = CLIMATE_RAW_DIR / "oni.data"
EVENTS_PATH = FIRE_EVENTS_JSON_PATH
TEMPLATE = ROOT / "scripts" / "data_exploration_template.html"
OUT_HTML = DOCS_DIR / "data_exploration.html"
FOREST_COVER = 30
YEARS = [2021, 2022, 2023, 2024, 2025]
REGIONS = [("Bắc Bộ", 20.0, 90.0), ("Bắc Trung Bộ", 16.0, 20.0), ("Nam Trung Bộ, Tây Nguyên", 11.5, 16.0), ("Nam Bộ", 0.0, 11.5)]
COMPARE = {
    "t2m_max": "Nhiệt độ cao nhất (°C)",
    "rh_min": "Độ ẩm thấp nhất (%)",
    "vpd_max": "VPD cao nhất (kPa)",
    "wind_max": "Gió mạnh nhất (m/s)",
    "gust_max": "Gió giật (m/s)",
    "rain_24h": "Mưa dự báo 24 giờ (mm)",
    "rain_7d": "Mưa 7 ngày trước (mm)",
    "rain_30d": "Mưa 30 ngày trước (mm)",
    "dry_days": "Số ngày khô liên tiếp",
    "soilw_mean": "Độ ẩm đất",
    "tcdc_mean": "Mây (%)",
    "dswrf_mean": "Bức xạ (W/m²)",
    "ffmc": "FFMC",
    "dc": "DC",
    "fwi": "FWI",
    "ndvi_forest": "NDVI rừng (Terra, đến 03/2023)",
}


def region_of(lat: np.ndarray) -> np.ndarray:
    result = np.empty(len(lat), dtype=object)
    for name, low, high in REGIONS:
        result[(lat >= low) & (lat < high)] = name
    return result


def enrich_fire_pixels(vietnam) -> pd.DataFrame:
    path = MODIS_FIRE_PIXELS_PATH
    table = pd.read_parquet(path)
    if {"in_vietnam", "tree_cover_2000"} <= set(table.columns):
        return table
    from src.data_ingestion.download_modis_ndvi import hansen_index, read_hansen

    print("Gắn cờ Việt Nam và độ che phủ cây cho pixel MODIS...", flush=True)
    table["in_vietnam"] = gpd.GeoSeries(gpd.points_from_xy(table["lon"], table["lat"]), crs=4326).within(vietnam).to_numpy()
    cover = read_hansen()["cover"]
    rows, cols = hansen_index(table["lat"].to_numpy(), table["lon"].to_numpy())
    table["tree_cover_2000"] = cover[rows, cols].astype(np.float32)
    table.to_parquet(path, index=False)
    return table


def fire_coverage() -> tuple[dict[str, set[str]], set[str]]:
    """Ngày có dữ liệu theo từng vệ tinh, suy từ danh sách file nguồn (mỗi file 8 ngày, không vượt qua năm)."""
    ids = json.loads(FIRE_ITEMS.read_text(encoding="utf-8"))
    covered: dict[str, set[str]] = {"MOD": set(), "MYD": set()}
    for item in ids:
        parts = item.split(".")
        first = date(int(parts[1][1:5]), 1, 1) + timedelta(days=int(parts[1][5:]) - 1)
        for offset in range(8):
            day = first + timedelta(days=offset)
            if day.year == first.year:
                covered[parts[0][:3]].add(day.isoformat())
    return covered, covered["MOD"] | covered["MYD"]


def missing_blocks(days: list[str]) -> list[dict]:
    blocks: list[list[date]] = []
    for value in sorted(days):
        day = date.fromisoformat(value)
        if blocks and (day - blocks[-1][1]).days == 1:
            blocks[-1][1] = day
        else:
            blocks.append([day, day])
    return [{"start": a.isoformat(), "end": b.isoformat(), "days": (b - a).days + 1} for a, b in blocks]


def month_coverage(ndvi: pd.DataFrame, covered: dict[str, set[str]]) -> dict:
    months = pd.period_range("2021-01", "2025-12", freq="M")
    all_days = pd.date_range("2021-01-01", "2025-12-31").strftime("%Y-%m-%d")
    gfs = {path.stem for path in GFS_DIR.glob("*.npz")}
    ndvi_periods = ndvi[["start", "end"]].drop_duplicates()
    ndvi_days = {d.strftime("%Y-%m-%d") for row in ndvi_periods.itertuples() for d in pd.date_range(row.start, row.end)}
    rows = {
        "GFS (thời tiết)": gfs,
        "GFA (điểm bắt đầu cháy)": set(all_days),
        "MODIS điểm cháy Terra": covered["MOD"],
        "MODIS điểm cháy Aqua": covered["MYD"],
        "NDVI, EVI (đã tải)": ndvi_days,
    }
    result = {"months": [str(m) for m in months], "rows": []}
    for name, days in rows.items():
        values = []
        for month in months:
            inside = [d for d in all_days if d.startswith(str(month))]
            values.append(round(sum(d in days for d in inside) / len(inside), 3))
        result["rows"].append({"name": name, "values": values})
    return result


def cell_table(vietnam) -> pd.DataFrame:
    grid = json.loads(GRID_GEOJSON_PATH.read_text(encoding="utf-8"))
    rows = []
    for feature in grid["features"]:
        p = feature["properties"]
        cell = box(p["min_lon"], p["min_lat"], p["max_lon"], p["max_lat"])
        rows.append(
            {
                "grid_id": p["grid_id"],
                "lat": p["lat_center"],
                "lon": p["lon_center"],
                "province": p["province"],
                "forest_ratio_vn": p["forest_ratio"],
                "vietnam_fraction": cell.intersection(vietnam).area / cell.area,
            }
        )
    table = pd.DataFrame(rows)
    table[["grid_id", "vietnam_fraction"]].to_parquet(CELL_VIETNAM_FRACTION_PATH, index=False)
    static = pd.read_parquet(STATIC_CELLS_PATH)[["grid_id", "elevation_mean", "slope_mean", "crop_ratio", "urban_ratio"]]
    human = pd.read_parquet(HUMAN_CELLS_PATH)
    hansen = pd.read_parquet(HANSEN_CELLS_PATH)[["grid_id", "tree_cover_mean", "forest_loss_ratio_2001_2020"]]
    return table.merge(static, on="grid_id").merge(human, on="grid_id").merge(hansen, on="grid_id")


def share_by_month(frame: pd.DataFrame) -> list[float]:
    counts = pd.to_datetime(frame["date"]).dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    return (counts / max(counts.sum(), 1)).round(4).tolist()


def add_ndvi(table: pd.DataFrame, ndvi: pd.DataFrame) -> pd.DataFrame:
    """Lấy kỳ NDVI mới nhất đã phát hành trước ngày phát dự báo; ô nằm trên hai mảnh được gộp theo số pixel hợp lệ."""
    valid = ndvi[ndvi["n_forest_valid"] > 0].copy()
    valid["weight"] = valid["ndvi_forest"] * valid["n_forest_valid"]
    period = valid.groupby(["grid_id", "start", "produced"], as_index=False).agg(weight=("weight", "sum"), n=("n_forest_valid", "sum"))
    period["ndvi_forest"] = period["weight"] / period["n"]
    period["day"] = pd.to_datetime(period["produced"])
    left = table.assign(day=pd.to_datetime(table["date"])).sort_values("day")
    merged = pd.merge_asof(left, period[["grid_id", "day", "ndvi_forest"]].sort_values("day"), on="day", by="grid_id", direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta(days=40))
    return merged.drop(columns="day")


def compare_fire(table: pd.DataFrame, label: str) -> list[dict]:
    """Chênh lệch giữa ô-ngày có cháy và không cháy, thô và sau khi loại ảnh hưởng của tháng (đơn vị độ lệch chuẩn)."""
    rows = []
    fire = table[label] == 1
    months = table["month"]
    for column, name in COMPARE.items():
        values = table[column]
        known = values.notna()
        std = values[known].std()
        if not known.any() or not std:
            continue
        deviation = values - values.groupby(months).transform("mean")
        rows.append(
            {
                "column": column,
                "name": name,
                "median_fire": round(float(values[fire & known].median()), 3),
                "median_none": round(float(values[~fire & known].median()), 3),
                "raw_sd": round(float((values[fire & known].mean() - values[~fire & known].mean()) / std), 3),
                "adjusted_sd": round(float((deviation[fire & known].mean() - deviation[~fire & known].mean()) / std), 3),
                "n_fire": int((fire & known).sum()),
                "missing": round(float(1 - known.mean()), 4),
            }
        )
    return rows


def validate_events(events: list[dict], gfa: pd.DataFrame, pixels: pd.DataFrame, available: set[str]) -> dict:
    """Mọi nguồn được so trên cùng các vụ từ 2021; mức trùng hợp là cùng vị trí và thời điểm trong năm, ở năm khác trong 2021-2025."""
    forest_gfa = gfa[gfa["forest_fire"]]
    vn = pixels[pixels["in_vietnam"]].assign(day=lambda f: pd.to_datetime(f["date"]))
    sources = {"GFA, nhãn rừng": forest_gfa, "GFA, mọi loại đất": gfa, "MODIS, trong Việt Nam": vn, "MODIS, có rừng": vn[vn["tree_cover_2000"] >= FOREST_COVER]}

    def hit(frame: pd.DataFrame, event: dict, radius: float, shift: int, modis: bool) -> bool:
        start = pd.Timestamp(event["date_start"]) + pd.DateOffset(years=shift) - pd.Timedelta(days=3)
        end = pd.Timestamp(event["date_end"]) + pd.DateOffset(years=shift) + pd.Timedelta(days=3)
        if modis:
            subset = frame[(frame["day"] >= start) & (frame["day"] <= end)]
        else:
            subset = frame[(frame["start_date"] <= end) & (frame["end_date"] >= start)]
        if subset.empty:
            return False
        return bool((haversine_km(event["lat"], event["lon"], subset["lat"].to_numpy(), subset["lon"].to_numpy()) <= radius).any())

    def window_ok(event: dict, shift: int) -> bool:
        start = pd.Timestamp(event["date_start"]) + pd.DateOffset(years=shift)
        end = pd.Timestamp(event["date_end"]) + pd.DateOffset(years=shift)
        days = pd.date_range(start - pd.Timedelta(days=3), end + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
        return all(day in available for day in days)

    used = []
    skipped = {"truoc_2021": 0, "khong_dinh_vi": 0, "vao_doan_thieu_modis": 0}
    for event in events:
        radius = RADIUS_KM.get(event.get("location_precision") or "")
        if event.get("lat") is None or radius is None or event["level"] not in USABLE_LEVELS:
            skipped["khong_dinh_vi"] += 1
        elif event["date_start"] < "2021-01-01":
            skipped["truoc_2021"] += 1
        elif not window_ok(event, 0):
            skipped["vao_doan_thieu_modis"] += 1
        else:
            used.append((event, radius))

    summary = []
    per_event = {event["id"]: {"id": event["id"], "date": event["date_start"], "province": event["province"], "area_ha": event.get("area_ha_max") or event.get("area_ha_min"), "radius_km": radius} for event, radius in used}
    for name, frame in sources.items():
        is_modis = name.startswith("MODIS")
        matched, control = [], []
        for event, radius in used:
            found = hit(frame, event, radius, 0, is_modis)
            matched.append(found)
            per_event[event["id"]][name] = found
            year = int(event["date_start"][:4])
            shifts = [y - year for y in YEARS if y != year and window_ok(event, y - year)]
            control.append(np.mean([hit(frame, event, radius, shift, is_modis) for shift in shifts]) if shifts else np.nan)
        summary.append({"source": name, "matched": round(float(np.mean(matched)), 3) if matched else None, "control": round(float(np.nanmean(control)), 3) if matched else None, "n": len(matched)})
    return {"summary": summary, "events": list(per_event.values()), "skipped": skipped, "total": len(events)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    vietnam = gpd.read_file(f"zip://{GADM_ZIP}").to_crs(4326).union_all()
    cells = cell_table(vietnam)
    cells["region"] = region_of(cells["lat"].to_numpy())
    pixels = enrich_fire_pixels(vietnam)
    gfa = pd.read_parquet(GFA_IGNITIONS_PATH)
    labels = pd.read_parquet(FIRE_LABELS_GFA_PATH)
    ndvi = pd.read_parquet(MODIS_NDVI_CELLS_PATH)
    events = json.loads(EVENTS_PATH.read_text(encoding="utf-8"))["events"]
    covered, available = fire_coverage()
    cell_ids = set(cells["grid_id"])
    all_days = pd.date_range("2021-01-01", "2025-12-31").strftime("%Y-%m-%d").tolist()

    data: dict = {"generated": date.today().isoformat(), "n_cells": len(cells)}
    data["coverage"] = month_coverage(ndvi, covered)
    data["gaps"] = {
        "none": missing_blocks([d for d in all_days if d not in available]),
        "terra": missing_blocks([d for d in all_days if d not in covered["MOD"]]),
        "aqua": missing_blocks([d for d in all_days if d not in covered["MYD"]]),
        "gfs": sorted(d for d in all_days if not (GFS_DIR / f"{d}.npz").exists()),
    }
    period = ndvi[["satellite", "start"]].drop_duplicates()
    data["ndvi"] = {"periods": len(period), "first": ndvi["start"].min(), "last": ndvi["start"].max(), "files": ndvi[["satellite", "start", "tile"]].drop_duplicates().shape[0], "cells": ndvi["grid_id"].nunique()}

    # Sự kiện cháy theo ngày phát dự báo cùng quy ước với nhãn GFA: cháy ngày d+1 gán cho ngày d
    vn_pixels = pixels[pixels["in_vietnam"]].copy()
    forest_pixels = vn_pixels[vn_pixels["tree_cover_2000"] >= FOREST_COVER]
    gfa_forest = gfa[gfa["forest_fire"] & gfa["in_forest_grid"]].assign(date=lambda f: pd.to_datetime(f["start_date"]).dt.strftime("%Y-%m-%d"))
    sources = {"gfa_forest": gfa_forest, "modis_vn": vn_pixels, "modis_forest": forest_pixels}
    data["pixels"] = {
        "total": len(pixels),
        "in_vietnam": int(pixels["in_vietnam"].sum()),
        "forest": len(forest_pixels),
        "share_vn": round(float(pixels["in_vietnam"].mean()), 4),
        "share_forest_of_vn": round(len(forest_pixels) / len(vn_pixels), 4),
    }
    data["gfa"] = {"total": len(gfa), "in_cells": int(gfa["in_forest_grid"].sum()), "forest": len(gfa_forest), "first": str(gfa["start_date"].min())[:10], "last": str(gfa["start_date"].max())[:10]}

    data["yearly"] = {}
    for key, frame in sources.items():
        rows = frame[frame["date"].str[:4].isin([str(y) for y in YEARS])].drop_duplicates(["grid_id", "date"])
        data["yearly"][key] = [int((rows["date"].str[:4] == str(y)).sum()) for y in YEARS]

    # Mùa và bản đồ chỉ dùng 2021-2024 để không xem phân bố cháy của năm test
    seen = {key: frame[(frame["date"] >= "2021-01-01") & (frame["date"] <= "2024-12-31")].drop_duplicates(["grid_id", "date"]) for key, frame in sources.items()}
    data["season"] = {key: share_by_month(frame) for key, frame in seen.items()}
    region_map = cells.set_index("grid_id")["region"]
    data["season_region"] = {}
    for key, frame in seen.items():
        data["season_region"][key] = {name: share_by_month(frame[frame["grid_id"].map(region_map) == name]) for name, _, _ in REGIONS}
        data["season_region"][key + "_n"] = {name: int((frame["grid_id"].map(region_map) == name).sum()) for name, _, _ in REGIONS}
    for key, frame in seen.items():
        cells[key] = cells["grid_id"].map(frame.groupby("grid_id").size()).fillna(0).astype(int)
    data["cells"] = json.loads(cells.round(4).to_json(orient="records", force_ascii=False))
    data["regions"] = {name: int((cells["region"] == name).sum()) for name, _, _ in REGIONS}
    data["border"] = {
        "full": int((cells["vietnam_fraction"] >= 0.99).sum()),
        "partial": int((cells["vietnam_fraction"] < 0.99).sum()),
        "under_half": int((cells["vietnam_fraction"] < 0.5).sum()),
        "mean": round(float(cells["vietnam_fraction"].mean()), 3),
    }

    # Độ trùng giữa hai nguồn, chỉ tính ngày MODIS có dữ liệu, 2021-2024
    days = [d for d in pd.date_range("2021-01-01", "2024-12-31").strftime("%Y-%m-%d") if d in available]
    a = {(r.grid_id, r.date) for r in seen["gfa_forest"].itertuples() if r.date in available}
    b = {(r.grid_id, r.date) for r in seen["modis_forest"].itertuples() if r.date in available}

    def near(item: tuple[str, str], pool: set) -> bool:
        day = date.fromisoformat(item[1])
        return any((item[0], (day + timedelta(days=k)).isoformat()) in pool for k in range(-3, 4))

    data["overlap"] = {
        "gfa": len(a),
        "modis": len(b),
        "gfa_same_day": round(len(a & b) / max(len(a), 1), 3),
        "gfa_within3": round(sum(near(x, b) for x in a) / max(len(a), 1), 3),
        "modis_same_day": round(len(a & b) / max(len(b), 1), 3),
        "modis_within3": round(sum(near(x, a) for x in b) / max(len(b), 1), 3),
        "days": len(days),
    }

    data["validation"] = validate_events(events, gfa, pixels, available)
    data["validation_all_time"] = pd.read_parquet(PROCESSED / "event_validation.parquet").assign(large=lambda f: f["area_ha"].fillna(0) >= 25).pipe(
        lambda f: {"n": len(f), "matched": round(float(f["matched_forest"].mean()), 3), "control": round(float(f["control_rate"].mean()), 3)}
    )

    print("Dựng bảng thời tiết 2021-2024...", flush=True)
    weather = build(date(2021, 1, 1), date(2024, 12, 31))
    weather = weather.merge(cells[["grid_id", "region"]], on="grid_id")
    weather["month"] = pd.to_datetime(weather["date"]).dt.month
    variables = {"t2m_max": "Nhiệt độ cao nhất (°C)", "rh_min": "Độ ẩm thấp nhất (%)", "rain_24h": "Mưa dự báo 24 giờ (mm)", "fwi": "Chỉ số cháy FWI"}
    data["weather"] = {
        "variables": variables,
        "by_region": {column: {name: group.groupby("month")[column].mean().round(2).tolist() for name, group in weather.groupby("region")} for column in variables},
    }
    data["weather_quality"] = {"rows": len(weather), "missing": {column: round(float(weather[column].isna().mean()), 4) for column in list(COMPARE)[:-1]}}

    # So sánh có cháy và không cháy: chỉ train 2021-2023. Cháy ngày d+1 gán cho ngày phát d.
    train = weather[weather["date"] <= "2023-12-31"].copy()
    train = add_ndvi(train, ndvi)
    train = train.merge(labels[["grid_id", "date", "fire_label"]], on=["grid_id", "date"], how="left")
    train["fire_label"] = train["fire_label"].fillna(0).astype(int)
    modis_days = forest_pixels.assign(date=lambda f: (pd.to_datetime(f["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))[["grid_id", "date"]].drop_duplicates().assign(modis_label=1)
    train = train.merge(modis_days, on=["grid_id", "date"], how="left")
    train["modis_label"] = train["modis_label"].fillna(0).astype(int)
    next_day = (pd.to_datetime(train["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    modis_table = train[next_day.isin(available)]
    data["compare"] = {"gfa": compare_fire(train, "fire_label"), "modis": compare_fire(modis_table, "modis_label")}
    data["balance"] = {
        "train_rows": len(train),
        "gfa_pos": int(train["fire_label"].sum()),
        "gfa_rate": round(float(train["fire_label"].mean()), 5),
        "modis_rows": len(modis_table),
        "modis_pos": int(modis_table["modis_label"].sum()),
        "modis_rate": round(float(modis_table["modis_label"].mean()), 5),
        "ndvi_known": round(float(train["ndvi_forest"].notna().mean()), 3),
    }

    oni = []
    for line in ONI_PATH.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 13 and parts[0] in {str(y) for y in YEARS}:
            oni += [{"month": f"{parts[0]}-{m + 1:02d}", "value": float(v)} for m, v in enumerate(parts[1:])]
    data["oni"] = oni

    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, default=str)
    EXPLORATION_SUMMARY_PATH.write_text(payload, encoding="utf-8")
    if TEMPLATE.exists():
        OUT_HTML.write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload.replace("</", "<\\/")), encoding="utf-8", newline="\n")
        print(f"Đã ghi {OUT_HTML}", flush=True)
    print("Xong", flush=True)


if __name__ == "__main__":
    main()
