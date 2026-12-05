# Bước 2 (`05_multimodal_fusion`): Tạo Tập Dữ liệu Hợp nhất Out-of-Time (`2023–2026`) & Nhãn Thực địa

## Mục tiêu
1. **Chống rò rỉ dữ liệu tuyệt đối (Out-of-Time `2023–2026`):** Chỉ trích xuất chuỗi `2023-01-01` → `2026-11-13` (ngoài tập Train `2000–2022` của Nhánh `03` và `04`) trên toàn bộ **460 / 460 `grid_id`** chuẩn (`VN_025`).
2. **Chạy suy luận các mô hình đã đóng băng:**
   - Nhánh `01`: `forest_prob`, `is_forest_eligible`, `fuel_ratio`.
   - Nhánh `02a` & `02b`: `smoke_visual_prob`, `smoke_sensor_prob`, kèm cờ ngữ cảnh (`is_night`, `has_iot_sensor`, `cloud_obscured`).
   - Nhánh `03`: `thermal_fire_prob`, `frp_max`, `delta_t_max`, `persistence_hours`.
   - Nhánh `04`: `weather_risk_24h`, `weather_risk_48h`, `weather_risk_72h`, `fwi`, `ndvi_forest`, `oni`.
3. **Xác thực nhãn thực địa (Ground Truth):** Đối chiếu chéo điểm nhiệt bền vững trong rừng với dữ liệu đám cháy Global Fire Atlas (`SHP_ignitions.zip` `2023–2026`) và mặt nạ rừng Nhánh `01` để tạo `gt_active_wildfire` và `gt_forecast_risk_24h/48h/72h`.

## Cách chạy
```bash
python ml_pipeline/05_multimodal_fusion/02_build_fusion_dataset.py
```

## Đầu ra
- `data/05_multimodal_fusion/processed/fusion_oot_dataset_2023_2026.parquet`
- `data/05_multimodal_fusion/processed/fusion_oot_summary.json`
