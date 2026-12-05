"""ml_pipeline/01_ingestion/crawl_forest_layers_vn.py
---------------------------------------------------
Tải tự động dữ liệu Rừng chuẩn 10m (ESA WorldCover 2021 v200) & Biến động rừng 2000-2024
(Hansen Global Forest Change GFC-2024-v1.12) phủ toàn lãnh thổ Việt Nam (không cần API Key).
Hỗ trợ cơ chế Resume (bỏ qua file đã tải hợp lệ).

Chạy thử 1 file:
    python -m ml_pipeline.01_ingestion.crawl_forest_layers_vn --test-one
Chạy tải toàn bộ:
    python -m ml_pipeline.01_ingestion.crawl_forest_layers_vn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests
from tqdm import tqdm

from ml_pipeline.core.config.settings import DATA_DIR

WORLDCOVER_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
HANSEN_BASE = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12"

FOREST_RAW_DIR = DATA_DIR / "01_forest_segmentation" / "raw"
WORLDCOVER_DIR = FOREST_RAW_DIR / "worldcover_10m"
HANSEN_DIR = FOREST_RAW_DIR / "hansen_gfc_2000_2025"


def _download_file(url: str, dst: Path) -> str:
    if dst.is_file() and dst.stat().st_size > 1024:
        return "skipped"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        if resp.status_code == 404:
            return "not_found"
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dst)
    return "downloaded"


def crawl_worldcover_vn(test_one: bool = False) -> dict[str, int]:
    WORLDCOVER_DIR.mkdir(parents=True, exist_ok=True)
    tiles = [
        f"N{lat:02d}E{lon:03d}"
        for lat in range(6, 24, 3)
        for lon in range(102, 111, 3)
    ]
    if test_one:
        tiles = ["N12E108"]

    stats = {"downloaded": 0, "skipped": 0, "not_found": 0}
    for tile in tqdm(tiles, desc="ESA WorldCover 10m"):
        fname = f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
        status = _download_file(f"{WORLDCOVER_BASE}/{fname}", WORLDCOVER_DIR / fname)
        stats[status] = stats.get(status, 0) + 1
    return stats


def crawl_hansen_vn(test_one: bool = False) -> dict[str, int]:
    HANSEN_DIR.mkdir(parents=True, exist_ok=True)
    coords = ["10N_100E", "20N_100E", "30N_100E"]
    layers = ["treecover2000", "lossyear", "gain"]
    if test_one:
        coords = ["20N_100E"]
        layers = ["gain"]

    stats = {"downloaded": 0, "skipped": 0, "not_found": 0}
    for c in tqdm(coords, desc="Hansen GFC 2000-2024"):
        for lyr in layers:
            fname = f"Hansen_GFC-2024-v1.12_{lyr}_{c}.tif"
            status = _download_file(f"{HANSEN_BASE}/{fname}", HANSEN_DIR / fname)
            stats[status] = stats.get(status, 0) + 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl ESA WorldCover 10m & Hansen GFC for Vietnam")
    parser.add_argument("--test-one", action="store_true", help="Chỉ tải thử 1 tile WorldCover + 1 layer Hansen.")
    args = parser.parse_args()

    wc_stats = crawl_worldcover_vn(test_one=args.test_one)
    hg_stats = crawl_hansen_vn(test_one=args.test_one)
    print(f"[WorldCover] {wc_stats} -> {WORLDCOVER_DIR}")
    print(f"[Hansen GFC] {hg_stats} -> {HANSEN_DIR}")


if __name__ == "__main__":
    main()
