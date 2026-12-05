# Bước 1 (`05_multimodal_fusion`): Kiểm kê Toàn vẹn & Đối chiếu Hợp nhất 5 Nhánh

## Mục tiêu
1. Quét toàn bộ thư mục con trong `data/05_multimodal_fusion/` (`synced/`, `events/`, `interim/`, `processed/`, `raw/`, `reports/`).
2. Xác minh tính đồng bộ **460 / 460 `grid_id`** giữa các nhánh đã hoàn thành (`01`, `02a`, `02b`, `03`, `04`).
3. Kiểm kê các nguồn nhãn cháy thực địa (`clean_forest_fires_vn_2000_2026.parquet`, `SHP_ignitions.zip`, `weather_forecast_grid_features.parquet`, `thermal_grid_features.parquet`, `satellite_aerosol_features.parquet`) để thiết kế pipeline xây dựng dữ liệu huấn luyện Meta-Learner ở Bước 2–3.

## Cách chạy
```bash
python ml_pipeline/05_multimodal_fusion/01_explore_and_validate_fusion_data.py
```
