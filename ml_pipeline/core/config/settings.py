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

# Thư mục tài liệu & đa mô hình AI (Multi-Modal Wildfire AI Fusion)
DOCS_DIR = PROJECT_ROOT / "docs"

MULTIMODAL_DIR = DATA_DIR / "05_multimodal_fusion"
FOREST_SEG_DATA_DIR = DATA_DIR / "01_forest_segmentation" / "processed"
SMOKE_DET_DATA_DIR = DATA_DIR / "02a_smoke_detection" / "raw"
SMOKE_SENSOR_DATA_DIR = DATA_DIR / "02b_smoke_sensor_aerosol" / "processed"
THERMAL_ANOM_DATA_DIR = DATA_DIR / "03_thermal_fire_detection" / "raw"
THERMAL_PROC_DATA_DIR = DATA_DIR / "03_thermal_fire_detection" / "processed"
WEATHER_RISK_DATA_DIR = DATA_DIR / "04_weather_risk_forecasting"
WEATHER_PROC_DATA_DIR = DATA_DIR / "04_weather_risk_forecasting" / "processed"
FUSION_PROC_DATA_DIR = MULTIMODAL_DIR / "processed"
FUSION_EVENTS_DATA_DIR = MULTIMODAL_DIR / "events"
SYNCED_DATA_DIR = MULTIMODAL_DIR / "synced"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_ARTIFACT_DIRS = {
    "forest_seg": MODELS_DIR / "forest_seg",
    "smoke_det": MODELS_DIR / "smoke_det",
    "smoke_sensor": MODELS_DIR / "smoke_sensor",
    "thermal_fire": MODELS_DIR / "thermal_fire",
    "weather_risk": MODELS_DIR / "weather_risk",
    "fusion": MODELS_DIR / "fusion",
}
REPORTS_DIR = PROJECT_ROOT / "reports"
CROSS_VERIFIED_LABELS_PATH = FUSION_PROC_DATA_DIR / "fusion_oot_dataset_2023_2026.parquet"

# 5 vùng sinh thái rừng trọng điểm Việt Nam (lon_min, lat_min, lon_max, lat_max)
VIETNAM_FOREST_ECOREGIONS = {
    "tay_bac": {
        "name": "Tây Bắc",
        "bbox": (102.1, 20.6, 105.0, 22.8),
        "sample_points": [(21.33, 103.91), (22.39, 103.47), (21.65, 104.25)],
    },
    "dong_bac": {
        "name": "Đông Bắc",
        "bbox": (104.8, 20.8, 108.1, 23.4),
        "sample_points": [(22.15, 105.83), (21.85, 106.76), (22.83, 104.98)],
    },
    "bac_trung_bo": {
        "name": "Bắc Trung Bộ",
        "bbox": (103.8, 16.0, 107.6, 20.7),
        "sample_points": [(19.35, 104.85), (17.55, 106.25), (16.45, 107.30)],
    },
    "tay_nguyen": {
        "name": "Tây Nguyên",
        "bbox": (107.2, 11.4, 109.1, 15.5),
        "sample_points": [(14.35, 107.98), (12.67, 108.05), (11.94, 108.44)],
    },
    "dong_nam_bo": {
        "name": "Đông Nam Bộ",
        "bbox": (105.8, 10.3, 107.6, 12.3),
        "sample_points": [(11.45, 107.35), (11.75, 106.90), (11.37, 106.10)],
    },
}

# Tự động khởi tạo thư mục cục bộ cho 6 nhánh chuẩn (không tạo lại các thư mục cũ đã dọn dẹp)
_REQUIRED_DIRS = [
    DATA_DIR,
    MULTIMODAL_DIR, FOREST_SEG_DATA_DIR, SMOKE_DET_DATA_DIR, SMOKE_SENSOR_DATA_DIR,
    THERMAL_ANOM_DATA_DIR, THERMAL_PROC_DATA_DIR, WEATHER_PROC_DATA_DIR,
    FUSION_PROC_DATA_DIR, FUSION_EVENTS_DATA_DIR, SYNCED_DATA_DIR,
    MODELS_DIR, *MODEL_ARTIFACT_DIRS.values(), REPORTS_DIR,
    STORAGE_DIR, CHECKPOINTS_DIR, EXPORTS_DIR, FIGURES_DIR, WINDY_OUTPUT_DIR, DOCS_DIR
]
for _d in _REQUIRED_DIRS:
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

# ==============================================================================
# 2. KEY DATASET PATHS (6-BRANCH PRODUCTION ARCHITECTURE — CANONICAL 0.10° GRID)
# ==============================================================================
GRID_GEOJSON_010_PATH = DATA_PROCESSED_DIR / "vietnam_grid_010_land.geojson"
FOREST_MASK_010_PATH = FOREST_SEG_DATA_DIR / "forest_mask_grid_010.parquet"
FOREST_GRID_010_PREDICTIONS_PATH = FOREST_SEG_DATA_DIR / "forest_model_predictions_grid_010.parquet"
SUBGRID_0025_FUEL_PATH = FOREST_SEG_DATA_DIR / "subgrid_0025_forest_fuel.parquet"
COMMERCIAL_ALERTS_010_PARQUET_PATH = FUSION_PROC_DATA_DIR / "vietnam_2793_commercial_alerts.parquet"
COMMERCIAL_ALERTS_010_JSON_PATH = FUSION_PROC_DATA_DIR / "vietnam_2793_commercial_alerts.json"
FUSION_OOT_010_DATASET_PATH = FUSION_PROC_DATA_DIR / "fusion_oot_dataset_010_2023_2026.parquet"
FUSION_OOT_010_COMPACT_PATH = FUSION_PROC_DATA_DIR / "fusion_oot_010_recent_compact.parquet"
STATIC_CELLS_010_PATH = WEATHER_PROC_DATA_DIR / "static_human_grid_010.parquet"
CLIMATOLOGY_010_PATH = WEATHER_PROC_DATA_DIR / "_cache_climatology_010_pre2023.parquet"

# Legacy 0.25° paths preserved for backward compatibility
FOREST_GRID_025_PREDICTIONS_PATH = FOREST_SEG_DATA_DIR / "forest_model_predictions_grid.parquet"
COMMERCIAL_ALERTS_025_PARQUET_PATH = FUSION_PROC_DATA_DIR / "vietnam_460_commercial_alerts.parquet"
COMMERCIAL_ALERTS_025_JSON_PATH = FUSION_PROC_DATA_DIR / "vietnam_460_commercial_alerts.json"
FUSION_OOT_025_DATASET_PATH = FUSION_PROC_DATA_DIR / "fusion_oot_dataset_2023_2026.parquet"

# Canonical default aliases -> 0.10° National Grid (2,793 cells)
FOREST_GRID_PREDICTIONS_PATH = FOREST_GRID_010_PREDICTIONS_PATH
COMMERCIAL_ALERTS_PARQUET_PATH = COMMERCIAL_ALERTS_010_PARQUET_PATH
COMMERCIAL_ALERTS_JSON_PATH = COMMERCIAL_ALERTS_010_JSON_PATH
FUSION_OOT_DATASET_PATH = FUSION_OOT_010_DATASET_PATH
REAL_WILDFIRE_CATALOG_JSON_PATH = FUSION_EVENTS_DATA_DIR / "vietnam_real_wildfire_catalog_2000_2026.json"
REAL_WILDFIRE_CATALOG_PARQUET_PATH = FUSION_EVENTS_DATA_DIR / "vietnam_real_wildfire_catalog_2000_2026.parquet"

# Final ML-Ready Datasets & Spatial Grid
# Note: `GRID_GEOJSON_010_PATH` is used by Production 0.10° API & Workers (2,793 cells);
# `GRID_GEOJSON_PATH` retains legacy 0.25° compatibility for Phase 1-3 unit tests.
DATASET_PATH = FUSION_OOT_010_DATASET_PATH
GRID_GEOJSON_PATH = FOREST_GRID_025_PREDICTIONS_PATH

# Interim Per-Cell Features & Labels
CELL_VIETNAM_FRACTION_PATH = DATA_INTERIM_DIR / "cell_vietnam_fraction.parquet"
STATIC_CELLS_PATH = STATIC_CELLS_010_PATH
HUMAN_CELLS_PATH = STATIC_CELLS_010_PATH
HANSEN_CELLS_PATH = FOREST_GRID_010_PREDICTIONS_PATH
MODIS_FIRE_PIXELS_PATH = THERMAL_PROC_DATA_DIR / "clean_forest_fires_vn_2000_2026.parquet"
MODIS_NDVI_CELLS_PATH = WEATHER_PROC_DATA_DIR / "weather_forecast_grid_features_010.parquet"
GFA_IGNITIONS_PATH = REAL_WILDFIRE_CATALOG_PARQUET_PATH
FIRE_LABELS_GFA_PATH = FUSION_OOT_010_DATASET_PATH
LABELS_PATH = FUSION_OOT_010_DATASET_PATH
FEATURES_CANDIDATES_PATH = WEATHER_PROC_DATA_DIR / "weather_forecast_grid_features_010.parquet"

# Reports & Feature Selection
FEATURE_SELECTION_DIR = REPORTS_DIR
EVENT_VALIDATION_010_PATH = REPORTS_DIR / "REAL_VN_FIRE_BACKTEST_010_2023_2026.json"
EVENT_VALIDATION_PATH = REPORTS_DIR / "REAL_VN_FIRE_BACKTEST_2000_2026.json"
GRID010_TRAINING_REPORT_PATH = REPORTS_DIR / "05_grid010_full_training_report.json"
EXPLORATION_SUMMARY_PATH = FUSION_PROC_DATA_DIR / "05_fusion_data_audit.json"

# Ground Truth Real Fire Events (đã chuyển về 05_multimodal_fusion/events/)
FIRE_EVENTS_JSON_PATH = FUSION_EVENTS_DATA_DIR / "fire_events_vietnam.json"

# Raw Source Ingestion Subdirectories
GFS_CELLS_DIR = WEATHER_RISK_DATA_DIR / "raw" / "gfs_cells"
MODIS_FIRE_RAW_DIR = DATA_DIR / "03_thermal_fire_detection" / "raw" / "modis_fire"
MODIS_NDVI_RAW_DIR = WEATHER_RISK_DATA_DIR / "raw" / "modis_ndvi"
ADMIN_RAW_DIR = WEATHER_RISK_DATA_DIR / "raw" / "admin"
CLIMATE_RAW_DIR = WEATHER_RISK_DATA_DIR / "raw" / "climate"
GFA_RAW_DIR = DATA_DIR / "03_thermal_fire_detection" / "raw" / "gfa"
HANSEN_RAW_DIR = DATA_DIR / "01_forest_segmentation" / "raw"
HUMAN_RAW_DIR = WEATHER_RISK_DATA_DIR / "raw" / "human"
FIRMS_DATA_DIR = DATA_DIR / "03_thermal_fire_detection" / "raw" / "viirs"
ERA5_DATA_DIR = WEATHER_RISK_DATA_DIR / "raw" / "era5_land_2000_2026"
GIS_DATA_DIR = WEATHER_RISK_DATA_DIR / "raw" / "admin"
NWP_FORECAST_DIR = WEATHER_RISK_DATA_DIR / "raw" / "gfs_cells"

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
