"""src/backend/services/forecast/__init__.py
-------------------------------------------
Gói con chuyên trách dự báo cháy rừng: nạp dữ liệu, kiến tạo 51 đặc trưng,
giải thích TreeSHAP và phân tích giao cắt không gian tài sản.
"""

from .data_loader import DataQualityAudit, get_base_dataset, merge_weather_forecast_rows
from .geo_utils import GridSpatialIndex, get_grid_spatial_index
from .predictor import ScoredDailyForecast
from .service import WildfireForecastService, get_forecast_service

__all__ = [
    "DataQualityAudit",
    "GridSpatialIndex",
    "ScoredDailyForecast",
    "WildfireForecastService",
    "get_base_dataset",
    "get_forecast_service",
    "get_grid_spatial_index",
    "merge_weather_forecast_rows",
]
