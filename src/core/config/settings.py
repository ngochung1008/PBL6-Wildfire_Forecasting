"""
src/core/config/settings.py
---------------------------
[Cụm Core > Config: Cấu hình trung tâm]
Quản lý toạ độ địa lý, danh sách năm, cảm biến viễn thám, tile bản đồ và đường dẫn lưu trữ.
"""

from pathlib import Path
import os

# Đường dẫn gốc dự án (4 bậc thư mục từ settings.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# Cấu trúc lưu trữ phân tầng trong storage/
STORAGE_DIR = PROJECT_ROOT / "storage"
RAW_DATA_DIR = STORAGE_DIR / "raw"
PROCESSED_DATA_DIR = STORAGE_DIR / "processed"
CHECKPOINTS_DIR = STORAGE_DIR / "checkpoints"
EXPORTS_DIR = STORAGE_DIR / "exports"
FIGURES_DIR = EXPORTS_DIR / "figures"
WINDY_OUTPUT_DIR = EXPORTS_DIR / "windy_satellite"
OUTPUTS_DIR = EXPORTS_DIR

# Tự động khởi tạo thư mục
for d in [STORAGE_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, CHECKPOINTS_DIR, EXPORTS_DIR, FIGURES_DIR, WINDY_OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Toạ độ địa lý Việt Nam & Biển Đông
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

# Quần đảo & Đảo khẳng định chủ quyền quốc gia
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

# Tọa độ trọng tâm các tỉnh thành có rừng trọng điểm Việt Nam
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

# Dải năm thu thập
SUPPORTED_YEARS = list(range(2012, 2026))

# Cảm biến vệ tinh
SUPPORTED_SENSORS = ["viirs-snpp", "modis"]

# URLs NASA FIRMS Open Data
FIRMS_COUNTRY_URL_TEMPLATES = {
    "viirs-snpp": "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{year}/viirs-snpp_{year}_{country}.csv",
    "modis": "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{year}/modis_{year}_{country}.csv"
}

# Kho dữ liệu tập trung nội bộ (Unified Data Lake bên trong storage/raw)
FIRMS_DATA_DIR = RAW_DATA_DIR / "firms"
ERA5_DATA_DIR = RAW_DATA_DIR / "meteorology" / "ecmwf_era5"
GIS_DATA_DIR = RAW_DATA_DIR / "spatial_gis"
NWP_FORECAST_DIR = RAW_DATA_DIR / "meteorology" / "forecast_nwp"

# Tương thích ngược (Backward compatibility)
EXISTING_ERA5_PATH = ERA5_DATA_DIR if ERA5_DATA_DIR.exists() else Path("d:/pbl6/Rainfall_Nowcasting/ERA5/era5_data")
EXISTING_GIS_PATH = GIS_DATA_DIR if GIS_DATA_DIR.exists() else Path("d:/pbl6/Rainfall_Nowcasting/ERA5/gis_data")

# File checkpoint mặc định
DEFAULT_CHECKPOINT_FILE = CHECKPOINTS_DIR / "crawler_checkpoint_vietnam.json"

