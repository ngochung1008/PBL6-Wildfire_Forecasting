# Bước 2 (`04_weather_risk_forecasting`): Đồng bộ 460 Ô Lưới, Bổ sung 4 Nguồn Dữ liệu & Chống Rò rỉ

## Mục tiêu
1. **Đồng bộ 460 / 460 `grid_id` (`VN_010` → `VN_025`):** Đọc phân lô `vietnam_wildfire_features_2000_2026.parquet` (23.17M dòng), snap tọa độ về `0.25°` (`445` ô trực tiếp) và nội suy lân cận cùng vùng sinh thái cho `15` ô ven biển/đảo để đạt **460 / 460**.
2. **Bổ sung 4 nguồn dữ liệu còn thiếu:**
   - `ndvi_forest`, `evi_forest` (`raw/modis_ndvi/`) với nội suy tuyến tính khử null do mây và fallback theo tháng.
   - `oni` (`raw/climate/oni.data`) theo `(year, month)`.
   - `soil_moisture` (`soilw` từ `raw/gfs_cells/` giai đoạn 2021–2025 + fallback cân bằng ẩm theo tháng).
   - `population`, `road_dist_km` (`raw/human/vnm_ppp_2020.tif`, `vietnam-free-shp.zip`) kèm lớp phủ rừng từ Nhánh 01.
3. **Loại bỏ tuyệt đối Data Leakage & Tạo nhãn 24h / 48h / 72h:**
   - Không nạp `fire_count_next_day` vào pipeline.
   - Bổ sung xu hướng khí tượng nhân quả `delta_t2m_3d`, `delta_rh_3d`, `fwi_trend_3d`, `fwi_mean_7d`.
   - Sinh 3 nhãn mục tiêu `target_fire_24h`, `target_fire_48h`, `target_fire_72h`.

## Cách chạy
```bash
python ml_pipeline/04_weather_risk_forecasting/02_prepare_weather_features.py
```

## Đầu ra
- `data/04_weather_risk_forecasting/processed/weather_forecast_grid_features.parquet`
- `data/04_weather_risk_forecasting/processed/weather_features_summary.json`
