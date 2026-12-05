"""Kiểm tra máy đã có đủ dữ liệu theo cấu trúc chuẩn hóa phân tầng hay chưa.

    python scripts/check_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Thêm PROJECT_ROOT vào sys.path để import ml_pipeline.core.config.settings
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pipeline.core.config.settings import (
    DATASET_PATH,
    GRID_GEOJSON_PATH,
    CELL_VIETNAM_FRACTION_PATH,
    STATIC_CELLS_PATH,
    HUMAN_CELLS_PATH,
    HANSEN_CELLS_PATH,
    MODIS_FIRE_PIXELS_PATH,
    MODIS_NDVI_CELLS_PATH,
    GFA_IGNITIONS_PATH,
    FIRE_LABELS_GFA_PATH,
    LABELS_PATH,
    FEATURES_CANDIDATES_PATH,
    FEATURE_SELECTION_DIR,
    FIRE_EVENTS_JSON_PATH,
    GFS_CELLS_DIR,
    MODIS_FIRE_RAW_DIR,
    MODIS_NDVI_RAW_DIR,
    CLIMATE_RAW_DIR,
    ADMIN_RAW_DIR,
)

sys.stdout.reconfigure(encoding="utf-8")

# Danh sách kiểm tra theo phân tầng chuẩn: (Path, số file tối thiểu, ghi chú)
REQUIRED = [
    # 1. Processed (Training-Ready & Grid)
    (DATASET_PATH, 1, "[processed] bảng train cuối cùng: 825,240 dòng x 27 cột"),
    (GRID_GEOJSON_PATH, 1, "[processed] lưới 460 ô rừng Việt Nam (0.25 độ)"),
    
    # 2. Interim (Dữ liệu trung gian theo ô)
    (STATIC_CELLS_PATH, 1, "[interim] WorldCover, DEM theo ô"),
    (HUMAN_CELLS_PATH, 1, "[interim] dân số, đường giao thông theo ô"),
    (HANSEN_CELLS_PATH, 1, "[interim] che phủ cây, mất rừng theo ô"),
    (CELL_VIETNAM_FRACTION_PATH, 1, "[interim] phần ô nằm trong lãnh thổ Việt Nam"),
    (GFA_IGNITIONS_PATH, 1, "[interim] điểm phát lửa GFA"),
    (FIRE_LABELS_GFA_PATH, 1, "[interim] nhãn ô-ngày từ GFA"),
    (MODIS_FIRE_PIXELS_PATH, 1, "[interim] điểm cháy MODIS"),
    (MODIS_NDVI_CELLS_PATH, 1, "[interim] NDVI, EVI tổng hợp theo ô"),
    (LABELS_PATH, 1, "[interim] nhãn chuẩn từ MODIS & GFA"),
    (FEATURES_CANDIDATES_PATH, 1, "[interim] 53 đặc trưng ứng viên tiền chọn lọc"),
    
    # 3. Reports & Feature Selection
    (FEATURE_SELECTION_DIR, 8, "[reports] 7 tệp CSV đánh giá + summary.json chọn đặc trưng"),
    
    # 4. Raw Source Data
    (GFS_CELLS_DIR, 1824, "[raw] GFS thời tiết theo ngày"),
    (MODIS_FIRE_RAW_DIR / "items.json", 1, "[raw] danh sách file MODIS, dùng để biết ngày thiếu"),
    (MODIS_NDVI_RAW_DIR, 1129, "[raw] MODIS NDVI từng file HDF/parquet"),
    (CLIMATE_RAW_DIR / "oni.data", 1, "[raw] chỉ số dao động ENSO / ONI"),
    (ADMIN_RAW_DIR / "gadm41_VNM_1.json.zip", 1, "[raw] ranh giới hành chính GADM"),
    
    # 5. Events
    (FIRE_EVENTS_JSON_PATH, 1, "[events] 33 vụ cháy thực địa kiểm chứng"),
]


def main() -> int:
    missing = 0
    print("=" * 80)
    print("KIỂM ĐỊNH TÍNH ĐẦY ĐỦ CỦA DỮ LIỆU DỰ ÁN (DATASET INTEGRITY AUDIT)")
    print("=" * 80)
    for path, minimum, note in REQUIRED:
        rel = path.relative_to(ROOT)
        count = (sum(1 for item in path.iterdir() if item.is_file()) if path.is_dir() else 1) if path.exists() else 0
        ok = count >= minimum
        missing += not ok
        status = "OK   " if ok else "THIẾU"
        print(f"{status} {str(rel):<48} ({count:>4}/{minimum:<4}) - {note}")
        
    print("-" * 80)
    if not missing:
        print("[THÀNH CÔNG] Toàn bộ dữ liệu 5 phân tầng (raw/interim/processed/reports/events) đều đầy đủ!")
    else:
        print(f"[CẢNH BÁO] Còn thiếu {missing} mục, xem hướng dẫn tải tại docs/DATA_GUIDE.md.")
    print("=" * 80)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
