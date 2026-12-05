# Bước 1 (`04_weather_risk_forecasting`): Kiểm kê & Kiểm tra Toàn vẹn Dữ liệu Khí tượng

## Mục tiêu
1. Quét toàn bộ 6 thư mục con trong `data/04_weather_risk_forecasting/raw/` (`era5_land_2000_2026`, `gfs_cells`, `modis_ndvi`, `climate`, `human`, `admin`).
2. Kiểm toán bảng `processed/vietnam_wildfire_features_2000_2026.parquet` (23.17M dòng) bằng đọc phân lô Arrow:
   - Đối chiếu `grid_id` với 460 ô lưới chuẩn của Nhánh 01 (`forest_model_predictions_grid.parquet`).
   - Kiểm tra đủ trường khí tượng tính **Canadian FWI**, NDVI/EVI, ONI, dân số/đường giao thông, nhãn cháy lịch sử.
   - Phát hiện cột rò rỉ tương lai (data leakage) hoặc tỷ lệ `null` cao.
3. Xuất báo cáo kiểm toán tại `data/04_weather_risk_forecasting/processed/04_weather_data_audit.json`.

## Cách chạy
```bash
python ml_pipeline/04_weather_risk_forecasting/01_explore_and_validate_weather_data.py
```
