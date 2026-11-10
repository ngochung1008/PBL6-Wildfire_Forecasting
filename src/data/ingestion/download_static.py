"""Tải lớp tĩnh và tổng hợp về lưới 460 ô rừng.

- ESA WorldCover 2021 (10 m): tỷ lệ cây gỗ, rừng ngập mặn, cây bụi, cỏ, đất canh tác, đô thị trong từng ô.
- Copernicus DEM GLO-90: độ cao trung bình và độ dốc trung bình.

    python -m src.data_ingestion.download_static

Kết quả: data/processed/static_cells.parquet. WorldCover được đọc theo overview của COG để không phải
tải toàn bộ 10 m; tỷ lệ trong ô 27 km vẫn đủ tin cậy ở mức này.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GRID_GEOJSON_PATH, STATIC_CELLS_PATH

GRID_PATH = GRID_GEOJSON_PATH
OUT_PATH = STATIC_CELLS_PATH
WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
DEM_URL = "https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif"
WC_CLASSES = {"tree": 10, "shrub": 20, "grass": 30, "crop": 40, "urban": 50, "bare": 60, "water": 80, "wetland": 90, "mangrove": 95}
HALF = 0.125
# Mỗi ô đọc khoảng 300 x 300 pixel, tương đương độ phân giải khoảng 90 m
READ_SIZE = 300


def read_window(url: str, bounds: tuple[float, float, float, float], size: int, resampling: Resampling) -> np.ndarray | None:
    """Đọc phần giao giữa ô và một tile; trả None khi không giao hoặc tile không tồn tại (ví dụ toàn biển)."""
    try:
        with rasterio.open(url) as src:
            left, bottom, right, top = src.bounds
            west, south, east, north = bounds
            west, east, south, north = max(west, left), min(east, right), max(south, bottom), min(north, top)
            if west >= east or south >= north:
                return None
            window = from_bounds(west, south, east, north, src.transform)
            scale_x = (east - west) / (2 * HALF)
            scale_y = (north - south) / (2 * HALF)
            shape = (max(1, int(size * scale_y)), max(1, int(size * scale_x)))
            return src.read(1, window=window, out_shape=shape, resampling=resampling)
    except rasterio.errors.RasterioIOError:
        return None


def corner_tiles(lat: float, lon: float, step: int) -> list[tuple[int, int]]:
    lats = {int((lat + d) // step * step) for d in (-HALF, HALF - 1e-9)}
    lons = {int((lon + d) // step * step) for d in (-HALF, HALF - 1e-9)}
    return [(a, o) for a in lats for o in lons]


def process_cell(props: dict) -> dict:
    lat, lon = props["lat_center"], props["lon_center"]
    bounds = (lon - HALF, lat - HALF, lon + HALF, lat + HALF)

    classes = []
    for tile_lat, tile_lon in corner_tiles(lat, lon, 3):
        url = WC_URL.format(tile=f"N{tile_lat:02d}E{tile_lon:03d}")
        part = read_window(url, bounds, READ_SIZE, Resampling.nearest)
        if part is not None:
            classes.append(part.ravel())
    row = {"grid_id": props["grid_id"], "lat_center": lat, "lon_center": lon, "province": props["province"]}
    all_classes = np.concatenate(classes) if classes else np.array([], dtype=np.uint8)
    valid = all_classes[all_classes > 0]
    for name, code in WC_CLASSES.items():
        row[f"{name}_ratio"] = float((valid == code).mean()) if valid.size else np.nan
    row["worldcover_pixels"] = int(valid.size)

    elevations, slopes = [], []
    for tile_lat, tile_lon in corner_tiles(lat, lon, 1):
        url = DEM_URL.format(ns="N", lat=tile_lat, ew="E", lon=tile_lon)
        part = read_window(url, bounds, READ_SIZE, Resampling.bilinear)
        if part is None or part.size < 9:
            continue
        data = part.astype(np.float64)
        # Kích thước pixel thật sau khi đọc lại để tính độ dốc theo mét
        dy = 2 * HALF * 110_574 / READ_SIZE
        dx = 2 * HALF * 111_320 * np.cos(np.radians(lat)) / READ_SIZE
        grad_y, grad_x = np.gradient(data, dy, dx)
        elevations.append(data.ravel())
        slopes.append(np.degrees(np.arctan(np.hypot(grad_x, grad_y))).ravel())
    row["elevation_mean"] = float(np.concatenate(elevations).mean()) if elevations else np.nan
    row["elevation_std"] = float(np.concatenate(elevations).std()) if elevations else np.nan
    row["slope_mean"] = float(np.concatenate(slopes).mean()) if slopes else np.nan
    return row


def main() -> None:
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    props = [f["properties"] for f in grid["features"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = []
        for count, row in enumerate(pool.map(process_cell, props), 1):
            rows.append(row)
            if count % 40 == 0:
                print(f"{count}/{len(props)} ô", flush=True)
    frame = pd.DataFrame(rows).sort_values("grid_id")
    frame.to_parquet(OUT_PATH, index=False)
    print(frame.describe().T[["count", "min", "mean", "max"]].round(3).to_string())
    print(f"Đã ghi {OUT_PATH}")


if __name__ == "__main__":
    main()
