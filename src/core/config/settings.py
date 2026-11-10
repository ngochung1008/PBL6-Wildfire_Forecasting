"""src/core/config/settings.py
---------------------------
[Central System Configuration: Hệ thống Cấu hình & Đường dẫn Chuẩn hóa Toàn Dự án]
Kiến trúc Clean Architecture - Quản lý tập trung:
- Project Root & Toàn bộ phân tầng Data Lakehouse (raw, interim, processed, reports, events)
- Storage & Export paths (checkpoints, figures, windy_satellite)
- Geographic metadata (Vietnam BBox, sovereign islands, forest provinces)
- Sensor & provider URLs (NASA FIRMS, NOAA GFS, MODIS)
"""

from pathlib import Path
import os

# ==============================================================================
# 1. PROJECT ROOT & DIRECTORY STRUCTURE
# ==============================================================================
# Gốc dự án (4 cấp thư mục từ src/core/config/settings.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# Các thư mục phân tầng dữ liệu (Data Lakehouse Tiers)
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_INTERIM_DIR = DATA_DIR / "interim"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_REPORTS_DIR = DATA_DIR / "reports"
DATA_EVENTS_DIR = DATA_DIR / "events"

# Bí danh tương thích cho settings cũ
RAW_DATA_DIR = DATA_RAW_DIR
INTERIM_DATA_DIR = DATA_INTERIM_DIR
PROCESSED_DATA_DIR = DATA_PROCESSED_DIR
REPORTS_DATA_DIR = DATA_REPORTS_DIR
EVENTS_DATA_DIR = DATA_EVENTS_DIR

# Cấu trúc lưu trữ phụ trợ / exports trong storage/
STORAGE_DIR = PROJECT_ROOT / "storage"
CHECKPOINTS_DIR = STORAGE_DIR / "checkpoints"
EXPORTS_DIR = STORAGE_DIR / "exports"
FIGURES_DIR = EXPORTS_DIR / "figures"
WINDY_OUTPUT_DIR = EXPORTS_DIR / "windy_satellite"
OUTPUTS_DIR = EXPORTS_DIR

# Thư mục tài liệu
DOCS_DIR = PROJECT_ROOT / "docs"
PRESENTATION_HTML_PATH = DOCS_DIR / "data_pipeline_presentation.html"

# Tự động khởi tạo thư mục cục bộ (an toàn trên cả container read-only mount như Modal/Docker)
_REQUIRED_DIRS = [
    DATA_DIR, DATA_RAW_DIR, DATA_INTERIM_DIR, DATA_PROCESSED_DIR, DATA_REPORTS_DIR, DATA_EVENTS_DIR,
    STORAGE_DIR, CHECKPOINTS_DIR, EXPORTS_DIR, FIGURES_DIR, WINDY_OUTPUT_DIR, DOCS_DIR
]
for _d in _REQUIRED_DIRS:
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

# ==============================================================================
# 2. KEY DATASET PATHS (PROCESSED / INTERIM / REPORTS / EVENTS)
# ==============================================================================
# Final ML-Ready Datasets & Spatial Grid
DATASET_PATH = DATA_PROCESSED_DIR / "dataset.parquet"
GRID_GEOJSON_PATH = DATA_PROCESSED_DIR / "vietnam_grid_025_forest.geojson"

# Interim Per-Cell Features & Labels
CELL_VIETNAM_FRACTION_PATH = DATA_INTERIM_DIR / "cell_vietnam_fraction.parquet"
STATIC_CELLS_PATH = DATA_INTERIM_DIR / "static_cells.parquet"
HUMAN_CELLS_PATH = DATA_INTERIM_DIR / "human_cells.parquet"
HANSEN_CELLS_PATH = DATA_INTERIM_DIR / "hansen_cells.parquet"
MODIS_FIRE_PIXELS_PATH = DATA_INTERIM_DIR / "modis_fire_pixels.parquet"
MODIS_NDVI_CELLS_PATH = DATA_INTERIM_DIR / "modis_ndvi_cells.parquet"
GFA_IGNITIONS_PATH = DATA_INTERIM_DIR / "gfa_vietnam_ignitions.parquet"
FIRE_LABELS_GFA_PATH = DATA_INTERIM_DIR / "fire_labels_gfa.parquet"
LABELS_PATH = DATA_INTERIM_DIR / "labels.parquet"
FEATURES_CANDIDATES_PATH = DATA_INTERIM_DIR / "features_candidates.parquet"

# Reports & Feature Selection
FEATURE_SELECTION_DIR = DATA_REPORTS_DIR / "feature_selection"
try:
    FEATURE_SELECTION_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass
EVENT_VALIDATION_PATH = DATA_REPORTS_DIR / "event_validation.parquet"
EXPLORATION_SUMMARY_PATH = DATA_REPORTS_DIR / "exploration_summary.json"

# Ground Truth Real Fire Events
FIRE_EVENTS_JSON_PATH = DATA_EVENTS_DIR / "fire_events_vietnam.json"

# Raw Source Ingestion Subdirectories
GFS_CELLS_DIR = DATA_RAW_DIR / "gfs_cells"
MODIS_FIRE_RAW_DIR = DATA_RAW_DIR / "modis_fire"
MODIS_NDVI_RAW_DIR = DATA_RAW_DIR / "modis_ndvi"
ADMIN_RAW_DIR = DATA_RAW_DIR / "admin"
CLIMATE_RAW_DIR = DATA_RAW_DIR / "climate"
GFA_RAW_DIR = DATA_RAW_DIR / "gfa"
HANSEN_RAW_DIR = DATA_RAW_DIR / "hansen"
HUMAN_RAW_DIR = DATA_RAW_DIR / "human"
FIRMS_DATA_DIR = DATA_RAW_DIR / "firms"
ERA5_DATA_DIR = DATA_RAW_DIR / "meteorology" / "ecmwf_era5"
GIS_DATA_DIR = DATA_RAW_DIR / "spatial_gis"
NWP_FORECAST_DIR = DATA_RAW_DIR / "meteorology" / "forecast_nwp"

# Tương thích ngược đường dẫn lưu trữ
EXISTING_ERA5_PATH = ERA5_DATA_DIR
EXISTING_GIS_PATH = GIS_DATA_DIR
DEFAULT_CHECKPOINT_FILE = CHECKPOINTS_DIR / "crawler_checkpoint_vietnam.json"

# ==============================================================================
# 3. GEOGRAPHICAL METADATA (VIETNAM & ISLANDS)
# ==============================================================================
VIETNAM_BBOX = {
    "min_lat": 8.0,
    "max_lat": 24.0,
    "min_lon": 102.0,
    "max_lon": 118.0,
    "center_lat": 16.0,
    "center_lon": 107.5,
    "country_code": "VNM",
    "name": "Vietnam"
}

SOVEREIGN_ISLANDS = {
    "hoang_sa": {
        "name": "Quần đảo Hoàng Sa",
        "administrative": "TP. Đà Nẵng",
        "bbox": [111.0, 15.5, 113.2, 17.5],
        "center": [16.5, 112.1]
    },
    "truong_sa": {
        "name": "Quần đảo Trường Sa",
        "administrative": "Tỉnh Khánh Hòa",
        "bbox": [111.5, 6.5, 117.5, 12.5],
        "center": [9.5, 114.5]
    },
    "phu_quoc": {
        "name": "TP. Phú Quốc",
        "administrative": "Tỉnh Kiên Giang",
        "bbox": [103.7, 9.8, 104.2, 10.5],
        "center": [10.15, 103.95]
    },
    "con_dao": {
        "name": "Huyện Côn Đảo",
        "administrative": "Tỉnh Bà Rịa - Vũng Tàu",
        "bbox": [106.5, 8.55, 106.75, 8.85],
        "center": [8.7, 106.6]
    }
}

VIETNAM_PROVINCES = {
    "dien_bien": {"name": "Điện Biên", "lat": 21.38, "lng": 103.02},
    "son_la": {"name": "Sơn La", "lat": 21.32, "lng": 103.91},
    "lai_chau": {"name": "Lai Châu", "lat": 22.40, "lng": 103.46},
    "lao_cai": {"name": "Lào Cai", "lat": 22.48, "lng": 103.97},
    "yen_bai": {"name": "Yên Bái", "lat": 21.72, "lng": 104.91},
    "hoa_binh": {"name": "Hòa Bình", "lat": 20.81, "lng": 105.33},
    "thanh_hoa": {"name": "Thanh Hóa", "lat": 19.80, "lng": 105.77},
    "nghe_an": {"name": "Nghệ An", "lat": 19.25, "lng": 104.85},
    "ha_tinh": {"name": "Hà Tĩnh", "lat": 18.34, "lng": 105.90},
    "quang_binh": {"name": "Quảng Bình", "lat": 17.47, "lng": 106.60},
    "quang_tri": {"name": "Quảng Trị", "lat": 16.75, "lng": 107.18},
    "thua_thien_hue": {"name": "Thừa Thiên Huế", "lat": 16.46, "lng": 107.59},
    "quang_nam": {"name": "Quảng Nam", "lat": 15.59, "lng": 108.00},
    "quang_ngai": {"name": "Quảng Ngãi", "lat": 15.12, "lng": 108.80},
    "binh_dinh": {"name": "Bình Định", "lat": 14.16, "lng": 109.05},
    "phu_yen": {"name": "Phú Yên", "lat": 13.09, "lng": 109.30},
    "khanh_hoa": {"name": "Khánh Hòa", "lat": 12.24, "lng": 109.19},
    "ninh_thuan": {"name": "Ninh Thuận", "lat": 11.56, "lng": 108.99},
    "binh_thuan": {"name": "Bình Thuận", "lat": 10.93, "lng": 108.10},
    "kon_tum": {"name": "Kon Tum", "lat": 14.35, "lng": 108.00},
    "gia_lai": {"name": "Gia Lai", "lat": 13.98, "lng": 108.00},
    "dak_lak": {"name": "Đắk Lắk", "lat": 12.67, "lng": 108.04},
    "dak_nong": {"name": "Đắk Nông", "lat": 12.00, "lng": 107.68},
    "lam_dong": {"name": "Lâm Đồng", "lat": 11.94, "lng": 108.44},
    "binh_phuoc": {"name": "Bình Phước", "lat": 11.75, "lng": 106.90},
    "tay_ninh": {"name": "Tây Ninh", "lat": 11.31, "lng": 106.10},
    "dong_nai": {"name": "Đồng Nai", "lat": 11.00, "lng": 107.18},
    "ba_ria_vung_tau": {"name": "Bà Rịa - Vũng Tàu", "lat": 10.50, "lng": 107.20},
    "an_giang": {"name": "An Giang", "lat": 10.52, "lng": 105.12},
    "kien_giang": {"name": "Kiên Giang", "lat": 10.01, "lng": 105.08},
    "ca_mau": {"name": "Cà Mau", "lat": 9.18, "lng": 105.15}
}

# ==============================================================================
# 4. REMOTE SENSING & FIRMS URL TEMPLATES
# ==============================================================================
SUPPORTED_YEARS = list(range(2012, 2026))
SUPPORTED_SENSORS = ["viirs-snpp", "modis"]

FIRMS_COUNTRY_URL_TEMPLATES = {
    "viirs-snpp": "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{year}/viirs-snpp_{year}_{country}.csv",
    "modis": "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{year}/modis_{year}_{country}.csv"
}
