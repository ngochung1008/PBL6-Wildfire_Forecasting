"""Tải NDVI, EVI MODIS 500 m (MOD13A1, MYD13A1) và gộp về lưới 460 ô, tính riêng phần có rừng.

Mặt nạ rừng lấy từ Hansen Global Forest Change: độ che phủ cây năm 2000 từ 30% trở lên, lấy mẫu về khoảng 440 m.
Chỉ tính pixel nằm trong lãnh thổ Việt Nam theo ranh giới GADM, nên ô giáp biên không lẫn rừng nước láng giềng.
Mỗi kỳ tổng hợp 16 ngày ghi một parquet riêng để chạy lại không phải tải lại. Cột `produced` lấy từ mã file,
dùng để bảo đảm khi dựng đặc trưng chỉ lấy kỳ đã phát hành trước ngày dự báo.

    python -m src.data_ingestion.download_modis_ndvi --start 2020-10-01 --end 2025-12-31

Kết quả: data/processed/hansen_cells.parquet, data/raw/modis_ndvi/*.parquet, data/processed/modis_ndvi_cells.parquet.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ingestion.download_modis_fire import API, CELL_SIZE, GRID_PATH, Token, get_json, pixel_to_lonlat
from src.core.config import (
    ADMIN_RAW_DIR,
    HANSEN_CELLS_PATH,
    HANSEN_RAW_DIR,
    MODIS_NDVI_CELLS_PATH,
    MODIS_NDVI_RAW_DIR,
)

HANSEN_DIR = HANSEN_RAW_DIR
GADM_ZIP = ADMIN_RAW_DIR / "gadm41_VNM_1.json.zip"
RAW_DIR = MODIS_NDVI_RAW_DIR
OUT_PATH = MODIS_NDVI_CELLS_PATH
HANSEN_OUT = HANSEN_CELLS_PATH
COLLECTION = "modis-13A1-061"
HANSEN_LATS = {10: "10N", 20: "20N", 30: "30N"}  # Tên mảnh Hansen là vĩ độ cạnh trên
HANSEN_SIZE = 2500  # Lấy mẫu mỗi mảnh 10 độ về 2500 pixel, khoảng 440 m
FOREST_COVER = 30.0
NDVI_FILL = -3000
SCALE = 0.0001
LOSS_END = 20  # Chỉ tính mất rừng đến 2020, trước giai đoạn train, để không lộ thông tin tương lai


def read_hansen() -> dict[str, np.ndarray]:
    """Ghép ba mảnh thành một lưới, dùng chung cho mặt nạ và thống kê theo ô. Hàng 0 là cạnh trên 30 độ Bắc."""
    cover, loss = [], []
    for top in (30, 20, 10):
        tag = HANSEN_LATS[top]
        with rasterio.open(HANSEN_DIR / f"Hansen_GFC-2024-v1.12_treecover2000_{tag}_100E.tif") as ds:
            cover.append(ds.read(1, out_shape=(HANSEN_SIZE, HANSEN_SIZE), resampling=Resampling.average).astype(np.float32))
        with rasterio.open(HANSEN_DIR / f"Hansen_GFC-2024-v1.12_lossyear_{tag}_100E.tif") as ds:
            loss.append(ds.read(1, out_shape=(HANSEN_SIZE, HANSEN_SIZE), resampling=Resampling.nearest))
    return {"cover": np.vstack(cover), "loss": np.vstack(loss)}


def hansen_index(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.floor((30.0 - lat) / 30.0 * (3 * HANSEN_SIZE)).astype(int)
    cols = np.floor((lon - 100.0) / 10.0 * HANSEN_SIZE).astype(int)
    return rows, cols


def build_hansen_cells(hansen: dict[str, np.ndarray], grid: dict) -> pd.DataFrame:
    step = 10.0 / HANSEN_SIZE
    lats = 30.0 - (np.arange(3 * HANSEN_SIZE) + 0.5) * step
    lons = 100.0 + (np.arange(HANSEN_SIZE) + 0.5) * step
    rows = []
    for feature in grid["features"]:
        props = feature["properties"]
        i = np.nonzero(np.abs(lats - props["lat_center"]) < CELL_SIZE / 2)[0]
        j = np.nonzero(np.abs(lons - props["lon_center"]) < CELL_SIZE / 2)[0]
        cover = hansen["cover"][np.ix_(i, j)]
        loss = hansen["loss"][np.ix_(i, j)]
        rows.append(
            {
                "grid_id": props["grid_id"],
                "tree_cover_mean": float(cover.mean()),
                "forest30_ratio": float((cover >= FOREST_COVER).mean()),
                "forest_loss_ratio_2001_2020": float(((loss >= 1) & (loss <= LOSS_END)).mean()),
                "forest_loss_ratio_2016_2020": float(((loss >= 16) & (loss <= LOSS_END)).mean()),
            }
        )
    return pd.DataFrame(rows)


def build_mask(transform, shape: tuple[int, int], cells: dict[tuple[int, int], int], hansen: dict[str, np.ndarray], vietnam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Với mỗi pixel MODIS, trả về chỉ số ô (hoặc -1 nếu ngoài lưới hoặc ngoài Việt Nam) và cờ có rừng."""
    rows, cols = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    lon, lat = pixel_to_lonlat(transform, rows, cols)
    cell_lat = np.rint(lat / CELL_SIZE).astype(np.int32).ravel()
    cell_lon = np.rint(lon / CELL_SIZE).astype(np.int32).ravel()
    keys = cell_lat.astype(np.int64) * 100000 + cell_lon
    known = np.array(sorted(a * 100000 + b for a, b in cells))
    values = np.array([cells[(key // 100000, key % 100000)] for key in known], dtype=np.int32)
    position = np.searchsorted(known, keys).clip(0, known.size - 1)
    cell = np.where(known[position] == keys, values[position], -1).reshape(shape)
    cell[~vietnam] = -1

    forest = np.zeros(shape, dtype=bool)
    inside = cell >= 0
    h_rows, h_cols = hansen_index(lat[inside], lon[inside])
    forest[inside] = hansen["cover"][h_rows, h_cols] >= FOREST_COVER
    return cell, forest


def search_items(start: date, end: date) -> list[dict]:
    found = {}
    cursor = start
    while cursor <= end:
        stop = min(cursor + timedelta(days=31), end)
        body = {"collections": [COLLECTION], "bbox": [101, 8, 110, 24], "datetime": f"{cursor}T00:00:00Z/{stop}T23:59:59Z", "limit": 200}
        page = get_json(urllib.request.Request(f"{API}/stac/v1/search", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}))
        if any(link.get("rel") == "next" for link in page.get("links", [])):
            raise SystemExit(f"Vượt giới hạn trang trong khoảng {cursor}..{stop}")
        for item in page["features"]:
            assets = item["assets"]
            found[item["id"]] = {
                "id": item["id"],
                "start": item["properties"]["start_datetime"][:10],
                "end": item["properties"]["end_datetime"][:10],
                "ndvi": assets["500m_16_days_NDVI"]["href"],
                "evi": assets["500m_16_days_EVI"]["href"],
                "reliability": assets["500m_16_days_pixel_reliability"]["href"],
            }
        cursor = stop + timedelta(days=1)
    return sorted(found.values(), key=lambda value: value["id"])


def extract(item: dict, token: str, masks: dict[str, tuple[np.ndarray, np.ndarray]], grid_ids: list[str]) -> pd.DataFrame:
    tile = item["id"].split(".")[2]
    cell, forest = masks[tile]
    n = len(grid_ids)
    with rasterio.open(f"{item['ndvi']}?{token}") as ds:
        ndvi = ds.read(1)
    with rasterio.open(f"{item['evi']}?{token}") as ds:
        evi = ds.read(1)
    with rasterio.open(f"{item['reliability']}?{token}") as ds:
        reliability = ds.read(1)
    usable = (cell >= 0) & (ndvi != NDVI_FILL) & np.isin(reliability, (0, 1))
    forest_ok = usable & forest
    rows = {"grid_id": grid_ids}
    total_forest = np.bincount(cell[forest & (cell >= 0)], minlength=n)
    count = np.bincount(cell[forest_ok], minlength=n)
    count_all = np.bincount(cell[usable], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        rows["ndvi_forest"] = np.where(count > 0, np.bincount(cell[forest_ok], weights=ndvi[forest_ok], minlength=n) / count * SCALE, np.nan)
        rows["evi_forest"] = np.where(count > 0, np.bincount(cell[forest_ok], weights=evi[forest_ok], minlength=n) / count * SCALE, np.nan)
        rows["ndvi_all"] = np.where(count_all > 0, np.bincount(cell[usable], weights=ndvi[usable], minlength=n) / count_all * SCALE, np.nan)
    rows["n_forest_valid"] = count
    rows["n_forest_total"] = total_forest
    frame = pd.DataFrame(rows)
    frame = frame[(frame["n_forest_total"] > 0) | frame["ndvi_all"].notna()].copy()
    produced = datetime.strptime(item["id"].split(".")[4][:7], "%Y%j").date().isoformat()
    frame.insert(1, "start", item["start"])
    frame.insert(2, "end", item["end"])
    frame.insert(3, "produced", produced)
    frame.insert(4, "satellite", item["id"][:3])
    frame.insert(5, "tile", tile)
    return frame


def merge(paths: list[Path]) -> None:
    table = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    table.to_parquet(OUT_PATH, index=False)
    print(f"Xong. Gộp {len(paths)} file, {len(table):,} dòng, kỳ {table['start'].min()}..{table['start'].max()}. Đã ghi {OUT_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-10-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--merge-only", action="store_true", help="Chỉ gộp các file đã tải, không tải thêm")
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        merge(sorted(RAW_DIR.glob("*.parquet")))
        return

    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    grid_ids = [f["properties"]["grid_id"] for f in grid["features"]]
    cells = {(round(f["properties"]["lat_center"] / CELL_SIZE), round(f["properties"]["lon_center"] / CELL_SIZE)): i for i, f in enumerate(grid["features"])}

    print("Đọc Hansen...", flush=True)
    hansen = read_hansen()
    build_hansen_cells(hansen, grid).to_parquet(HANSEN_OUT, index=False)
    print(f"Đã ghi {HANSEN_OUT}", flush=True)

    items = search_items(date.fromisoformat(args.start), date.fromisoformat(args.end))
    token = Token()
    masks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tile in sorted({item["id"].split(".")[2] for item in items}):
        sample = next(item for item in items if item["id"].split(".")[2] == tile)
        with rasterio.open(f"{sample['ndvi']}?{token.get()}") as ds:
            shapes = gpd.read_file(f"zip://{GADM_ZIP}").to_crs(ds.crs).geometry
            vietnam = rasterize(shapes, out_shape=ds.shape, transform=ds.transform, fill=0, default_value=1, dtype="uint8").astype(bool)
            cell, forest = build_mask(ds.transform, ds.shape, cells, hansen, vietnam)
        print(f"{tile}: {int((cell >= 0).sum()):,} pixel trong lưới, {int(forest.sum()):,} pixel rừng", flush=True)
        if (cell >= 0).any():
            masks[tile] = (cell, forest)
    del hansen
    items = [item for item in items if item["id"].split(".")[2] in masks]
    todo = [item for item in items if not (RAW_DIR / f"{item['id']}.parquet").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"Có {len(items)} file, cần tải {len(todo)}", flush=True)

    def run(item: dict) -> int:
        for attempt in range(4):
            try:
                frame = extract(item, token.get(), masks, grid_ids)
                temp = RAW_DIR / f"{item['id']}.tmp"
                frame.to_parquet(temp, index=False)
                temp.replace(RAW_DIR / f"{item['id']}.parquet")
                return len(frame)
            except Exception:
                if attempt == 3:
                    raise
                token.fetched = 0.0
                time.sleep(10 * (attempt + 1))
        return 0

    errors: dict[str, str] = {}
    began = time.time()
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run, item): item["id"] for item in todo}
        for future in as_completed(futures):
            done += 1
            try:
                future.result()
            except Exception as error:
                errors[futures[future]] = repr(error)[:300]
            if done % 30 == 0 or done == len(todo):
                left = (time.time() - began) / done * (len(todo) - done) / 60
                print(f"{done}/{len(todo)} file, còn khoảng {left:.0f} phút, lỗi {len(errors)}", flush=True)
    (RAW_DIR / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    merge(sorted(RAW_DIR.glob("*.parquet")))


if __name__ == "__main__":
    main()
