"""Tải điểm cháy vệ tinh MODIS MOD14A1 và MYD14A1 (Terra, Aqua, 1 km, bản 6.1) trong lưới 460 ô.

Mỗi file phủ 8 ngày, mỗi band là một ngày. Chỉ giữ pixel có lớp cháy 7, 8, 9 nên dữ liệu rất nhỏ.
Mỗi file nguồn ghi ra một parquet riêng (kể cả khi không có cháy) để chạy lại không phải tải lại.

    python -m src.data_ingestion.download_modis_fire --start 2020-12-01 --end 2026-01-02

Kết quả: data/raw/modis_fire/*.parquet và data/processed/modis_fire_pixels.parquet.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GRID_GEOJSON_PATH, MODIS_FIRE_PIXELS_PATH, MODIS_FIRE_RAW_DIR

GRID_PATH = GRID_GEOJSON_PATH
RAW_DIR = MODIS_FIRE_RAW_DIR
OUT_PATH = MODIS_FIRE_PIXELS_PATH
API = "https://planetarycomputer.microsoft.com/api"
COLLECTION = "modis-14A1-061"
EARTH_RADIUS = 6371007.181  # Bán kính của lưới sin MODIS
CELL_SIZE = 0.25
FIRE_CLASSES = (7, 8, 9)  # Thấp, vừa, cao
COLUMNS = ["date", "satellite", "lat", "lon", "grid_id", "fire_class", "frp_mw"]


def load_cells() -> dict[tuple[int, int], str]:
    """Ánh xạ chỉ số ô sang grid_id. Tâm ô là bội số của 0,25 độ nên chỉ số là tâm chia cho kích thước ô."""
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    cells = {}
    for feature in grid["features"]:
        props = feature["properties"]
        cells[(round(props["lat_center"] / CELL_SIZE), round(props["lon_center"] / CELL_SIZE))] = props["grid_id"]
    if len(cells) != len(grid["features"]):
        raise ValueError(f"Trùng chỉ số ô: {len(cells)} khác {len(grid['features'])}")
    return cells


def assign_cells(lat: np.ndarray, lon: np.ndarray, cells: dict[tuple[int, int], str]) -> np.ndarray:
    rows = np.rint(lat / CELL_SIZE).astype(int)
    cols = np.rint(lon / CELL_SIZE).astype(int)
    return np.array([cells.get((r, c)) for r, c in zip(rows, cols)], dtype=object)


def pixel_to_lonlat(transform, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Đổi từ lưới sin sang kinh vĩ độ bằng công thức của lưới, lấy tâm pixel."""
    x = transform.c + (cols + 0.5) * transform.a
    y = transform.f + (rows + 0.5) * transform.e
    lat = y / EARTH_RADIUS
    lon = x / (EARTH_RADIUS * np.cos(lat))
    return np.degrees(lon), np.degrees(lat)


def get_json(request, timeout: int = 60, tries: int = 6):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def search_items(start: date, end: date) -> list[dict]:
    """Liệt kê theo từng tháng để không chạm giới hạn phân trang. Lùi 8 ngày để lấy cả file bắt đầu trước `start`."""
    found: dict[str, dict] = {}
    cursor = start - timedelta(days=8)
    while cursor <= end:
        stop = min(cursor + timedelta(days=31), end)
        body = {"collections": [COLLECTION], "bbox": [101, 8, 110, 24], "datetime": f"{cursor}T00:00:00Z/{stop}T23:59:59Z", "limit": 200}
        page = get_json(urllib.request.Request(f"{API}/stac/v1/search", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}))
        if any(link.get("rel") == "next" for link in page.get("links", [])):
            raise SystemExit(f"Vượt giới hạn trang trong khoảng {cursor}..{stop}")
        for item in page["features"]:
            found[item["id"]] = {
                "id": item["id"],
                "start": item["properties"]["start_datetime"][:10],
                "fire_mask": item["assets"]["FireMask"]["href"],
                "max_frp": item["assets"]["MaxFRP"]["href"],
            }
        cursor = stop + timedelta(days=1)
    return sorted(found.values(), key=lambda value: value["id"])


class Token:
    """Mã truy cập SAS có hạn, lấy mới định kỳ."""

    def __init__(self, seconds: int = 1200):
        self.seconds = seconds
        self.value = ""
        self.fetched = 0.0

    def get(self) -> str:
        if time.time() - self.fetched > self.seconds:
            self.value = get_json(f"{API}/sas/v1/token/modiseuwest/modis-061-cogs")["token"]
            self.fetched = time.time()
        return self.value


def extract(item: dict, token: str, cells: dict[tuple[int, int], str], start: date, end: date) -> pd.DataFrame:
    frames = []
    with rasterio.open(f"{item['fire_mask']}?{token}") as mask_file, rasterio.open(f"{item['max_frp']}?{token}") as frp_file:
        first = date.fromisoformat(item["start"])
        if frp_file.count != mask_file.count:
            raise ValueError(f"Số band lệch: {mask_file.count} và {frp_file.count}")
        for band in range(1, mask_file.count + 1):
            day = first + timedelta(days=band - 1)
            if not start <= day <= end:
                continue
            mask = mask_file.read(band)
            rows, cols = np.nonzero(np.isin(mask, FIRE_CLASSES))
            if rows.size == 0:
                continue
            lon, lat = pixel_to_lonlat(mask_file.transform, rows, cols)
            grid_ids = assign_cells(lat, lon, cells)
            keep = np.array([value is not None for value in grid_ids])
            if not keep.any():
                continue
            frp = frp_file.read(band)[rows[keep], cols[keep]] * 0.1  # Hệ số của sản phẩm MxD14A1
            frames.append(
                pd.DataFrame(
                    {
                        "date": day.isoformat(),
                        "satellite": item["id"][:3],
                        "lat": lat[keep].astype(np.float32),
                        "lon": lon[keep].astype(np.float32),
                        "grid_id": grid_ids[keep],
                        "fire_class": mask[rows[keep], cols[keep]].astype(np.int8),
                        "frp_mw": frp.astype(np.float32),
                    }
                )
            )
    if not frames:
        return pd.DataFrame({column: pd.Series(dtype="float32" if column in ("lat", "lon", "frp_mw") else ("int8" if column == "fire_class" else "object")) for column in COLUMNS})
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2020-12-01")
    parser.add_argument("--end", default="2026-01-02")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Chỉ chạy n file đầu, để thử")
    args = parser.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    print(f"Lưới có {len(cells)} ô", flush=True)
    items = search_items(start, end)
    print(f"Tìm thấy {len(items)} file MODIS", flush=True)
    (RAW_DIR / "items.json").write_text(json.dumps([item["id"] for item in items]), encoding="utf-8")
    todo = [item for item in items if not (RAW_DIR / f"{item['id']}.parquet").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"Cần tải {len(todo)} file", flush=True)

    token = Token()
    errors: dict[str, str] = {}

    def run(item: dict) -> int:
        for attempt in range(4):
            try:
                frame = extract(item, token.get(), cells, start, end)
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

    began = time.time()
    done = fires = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run, item): item["id"] for item in todo}
        for future in as_completed(futures):
            done += 1
            try:
                fires += future.result()
            except Exception as error:
                errors[futures[future]] = repr(error)[:300]
            if done % 50 == 0 or done == len(todo):
                left = (time.time() - began) / done * (len(todo) - done) / 60
                print(f"{done}/{len(todo)} file, {fires:,} điểm cháy, còn khoảng {left:.0f} phút, lỗi {len(errors)}", flush=True)

    (RAW_DIR / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    parts = [pd.read_parquet(RAW_DIR / f"{item['id']}.parquet") for item in items if (RAW_DIR / f"{item['id']}.parquet").exists()]
    parts = [part for part in parts if len(part)]
    table = pd.concat(parts, ignore_index=True).drop_duplicates()
    table.to_parquet(OUT_PATH, index=False)
    print(f"Xong. {len(parts)} file có cháy, {len(table):,} điểm, lỗi {len(errors)} file. Đã ghi {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
