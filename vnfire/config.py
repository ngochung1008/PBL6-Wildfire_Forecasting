"""Central configuration for the v4 pipeline (paths, grid, splits, leads, time zone)."""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

# ----------------------------------------------------------------------------- paths
PROJECT_ROOT = Path(os.environ.get("VNFIRE_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("VNFIRE_DATA", PROJECT_ROOT / "data"))

V4_DIR = DATA_DIR / "v4"
V4_RAW = V4_DIR / "raw"
V4_INTERIM = V4_DIR / "interim"
V4_CUBE = V4_DIR / "cube"
V4_STATIC = V4_DIR / "static"
V4_PRED = V4_DIR / "predictions"
MODELS_V4 = Path(os.environ.get("VNFIRE_MODELS", PROJECT_ROOT / "models" / "v4"))
REPORTS_V4 = Path(os.environ.get("VNFIRE_REPORTS", PROJECT_ROOT / "reports" / "v4"))

# legacy inputs re-used by v4
GRID_010_TABLE = DATA_DIR / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid_010.parquet"
ERA5_LEGACY_DIR = DATA_DIR / "04_weather_risk_forecasting" / "raw" / "era5_land_2000_2026"  # 06/09 UTC
VIIRS_RAW = DATA_DIR / "03_thermal_fire_detection" / "raw" / "viirs_2012_2026" / "viirs_vnm_2012_2026.parquet"
MODIS_RAW = DATA_DIR / "03_thermal_fire_detection" / "raw" / "modis_2000_2026" / "modis_vnm_2000_2026.parquet"
WORLDCOVER_DIR = DATA_DIR / "01_forest_segmentation" / "raw" / "worldcover_10m"
HANSEN_DIR = DATA_DIR / "01_forest_segmentation" / "raw" / "hansen_gfc_2000_2025"
WORLDPOP_TIF = DATA_DIR / "04_weather_risk_forecasting" / "raw" / "human" / "vnm_ppp_2020.tif"
OSM_SHP_ZIP = DATA_DIR / "04_weather_risk_forecasting" / "raw" / "human" / "vietnam-free-shp.zip"
GADM_L1_ZIP = DATA_DIR / "04_weather_risk_forecasting" / "raw" / "admin" / "gadm41_VNM_1.json.zip"
ONI_FILE = DATA_DIR / "04_weather_risk_forecasting" / "raw" / "climate" / "oni.data"
REGIONS_YAML = PROJECT_ROOT / "configs" / "regions_vn.yaml"
EVENT_CATALOG = DATA_DIR / "05_multimodal_fusion" / "events" / "vietnam_real_wildfire_catalog_2000_2026.parquet"

# ----------------------------------------------------------------------------- time
# Vietnam has no daylight saving time -> a fixed +07:00 offset is exact (and needs no tzdata on Windows).
VN_TZ = timezone(timedelta(hours=7), name="Asia/Ho_Chi_Minh")
VN_TZ_NAME = "Asia/Ho_Chi_Minh"


def now_vn() -> datetime:
    return datetime.now(VN_TZ)


def today_vn() -> date:
    return now_vn().date()


# ----------------------------------------------------------------------------- calendar extents
CUBE_START = date(2000, 1, 1)  # ERA5-Land + MODIS era (climatology / spin-up only)
LABEL_START = date(2012, 1, 20)  # VIIRS S-NPP first light -> consistent labels from here
TRAIN_START = date(2012, 3, 1)  # allow 40 days of fire history after VIIRS start
TRAIN_END = date(2023, 12, 31)
VAL_START, VAL_END = date(2024, 1, 1), date(2024, 12, 31)
TEST_START = date(2025, 1, 1)  # test runs to the last labelled day

# ----------------------------------------------------------------------------- grid
GRID_RES = 0.10
PIXEL_RES = 0.01  # ~1.1 km downscaling grid
VN_BBOX = (102.0, 8.0, 110.0, 24.0)  # lon_min, lat_min, lon_max, lat_max (ERA5 request area)

# ----------------------------------------------------------------------------- forecasting
# Leads (days ahead of the as-of date) the core model is trained on; any lead in [1, MAX_LEAD] is served by
# interpolating the lead feature (the model is trained with lead as a numeric feature).
TRAIN_LEADS = (1, 2, 3, 4, 5, 6, 7, 10, 14, 21, 30, 45, 60, 75, 90)
MAX_LEAD = 90
NWP_MAX_LEAD = 7  # leads that may use numerical weather forecasts (Open-Meteo previous-runs calibration)
# Bản tin vận hành chỉ phát 1..7 ngày (quyết định 21/12/2026: "làm ít nhưng đúng"): đúng tầm có dự báo thời tiết
# số (fire_nwp). Mô hình vẫn huấn luyện tới MAX_LEAD để nghiên cứu/hindcast, nhưng sản phẩm không phát quá tầm này.
OPS_MAX_LEAD = 7

RANDOM_SEED = 2026
RELEASE = "v4.2"  # written into models/v4/meta.json by training; shown in reports


def ensure_dirs() -> None:
    for p in (V4_RAW, V4_INTERIM, V4_CUBE, V4_STATIC, V4_PRED, MODELS_V4, REPORTS_V4):
        p.mkdir(parents=True, exist_ok=True)


def open_meteo(url: str, params: dict) -> tuple[str, dict]:
    """Open-Meteo endpoint + params. The free API is for non-commercial use only; with a commercial subscription set
    ``OPEN_METEO_API_KEY`` and every call goes to the ``customer-*`` hosts with ``apikey`` (same response format)."""
    key = os.environ.get("OPEN_METEO_API_KEY", "").strip()
    if not key:
        return url, params
    return url.replace("https://", "https://customer-", 1), {**params, "apikey": key}
