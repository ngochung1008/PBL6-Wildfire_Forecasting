"""Kiểm tra máy đã có đủ dữ liệu sau khi tải từ Google Drive hay chưa.

    python scripts/check_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")

# Đường dẫn, số file tối thiểu, ghi chú. Thư mục được đếm số file bên trong.
REQUIRED = [
    ("data/processed/vietnam_grid_025_forest.geojson", 1, "lưới 460 ô, có sẵn trong git"),
    ("data/events/fire_events_vietnam.json", 1, "33 vụ cháy, có sẵn trong git"),
    ("data/processed/static_cells.parquet", 1, "WorldCover, DEM theo ô"),
    ("data/processed/human_cells.parquet", 1, "dân số, đường theo ô"),
    ("data/processed/hansen_cells.parquet", 1, "che phủ cây, mất rừng theo ô"),
    ("data/processed/cell_vietnam_fraction.parquet", 1, "phần ô nằm trong Việt Nam"),
    ("data/processed/gfa_vietnam_ignitions.parquet", 1, "điểm cháy GFA"),
    ("data/processed/fire_labels_gfa.parquet", 1, "nhãn ô-ngày từ GFA"),
    ("data/processed/modis_fire_pixels.parquet", 1, "điểm cháy MODIS"),
    ("data/processed/modis_ndvi_cells.parquet", 1, "NDVI, EVI theo ô"),
    ("data/raw/gfs_cells", 1824, "GFS theo ngày"),
    ("data/raw/modis_fire/items.json", 1, "danh sách file MODIS, dùng để biết ngày thiếu"),
    ("data/raw/modis_ndvi", 1129, "NDVI từng file"),
    ("data/raw/climate/oni.data", 1, "chỉ số ONI"),
    ("data/processed/labels.parquet", 1, "nhãn: python -m src.preprocessing.build_labels"),
    ("data/processed/dataset.parquet", 1, "bảng train: chạy các lệnh trong docs/FEATURE_SELECTION.md"),
    ("data/raw/admin/gadm41_VNM_1.json.zip", 1, "GADM: python -m src.data_ingestion.download_reference --only gadm"),
]


def main() -> int:
    missing = 0
    for relative, minimum, note in REQUIRED:
        path = ROOT / relative
        count = (sum(1 for item in path.iterdir() if item.is_file()) if path.is_dir() else 1) if path.exists() else 0
        ok = count >= minimum
        missing += not ok
        print(f"{'OK   ' if ok else 'THIẾU'} {relative} ({count}/{minimum}) - {note}")
    print("\nĐủ dữ liệu." if not missing else f"\nCòn thiếu {missing} mục, xem docs/DATA_GUIDE.md.")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
