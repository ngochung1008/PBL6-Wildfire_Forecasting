# Bước 2 (`03_thermal_fire_detection`): Khôi phục Nhiệt độ Sáng & Tạo Đặc trưng Không-Thời gian

## Mục tiêu
1. **Khôi phục trường vật lý nhiệt:** Join ngược `clean_forest_fires_vn_2000_2026.parquet` với `raw/modis_2000_2026/modis_vnm_2000_2026.parquet` và `raw/viirs_2012_2026/viirs_vnm_2012_2026.parquet` theo `(latitude, longitude, acq_date, acq_time)` để khôi phục `brightness` / `bright_ti4` (`t4`) và `bright_t31` / `bright_ti5` (`t5`), tính $\Delta T = T_4 - T_5$ và tỷ số nhiệt chuẩn hóa.
2. **Đồng bộ 100% với 460 `grid_id` của Nhánh 01:** Snap tọa độ bằng `round(coord / 0.25) * 0.25` và lọc đúng tập 460 `grid_id` trong `data/01_forest_segmentation/processed/forest_model_predictions_grid.parquet`.
3. **Tổng hợp đặc trưng không-thời gian theo `(grid_id, date)`:**
   - `hotspot_count`, `frp_max`, `frp_sum`, `t4_max`, `delta_t_max`, `norm_thermal_ratio_max`, `night_fire_ratio`
   - `persistence_24h`, `persistence_72h`, `persistence_hours`, `neighbor_fire_count_3x3`
   - Ghép ngữ cảnh nhiên liệu từ Nhánh 01 (`forest_ratio`, `surface_fuel_ratio`, `fuel_ratio`, `fuel_prob_mean`)
   - Tạo nhãn mục tiêu `verified_wildfire_ignition` (không rò rỉ trường tương lai vào tập đầu vào).

## Cách chạy
```bash
python ml_pipeline/03_thermal_fire_detection/02_prepare_thermal_features.py
```

## Đầu ra
- `data/03_thermal_fire_detection/processed/thermal_grid_features.parquet`
- `data/03_thermal_fire_detection/processed/thermal_features_summary.json`
