---
tags: [pbl6, wildfire, stage-02b, data-fetch]
step: 01
---

# Bước 1 (02b): Thu thập & Kiểm tra Dữ liệu Cảm biến IoT + Vệ tinh Khí dung

- **IoT Smoke Dataset (`smoke_detection_iot.csv`, 62,630 dòng):** Tự động tải từ GitHub mirror công khai về `data/02b_smoke_sensor_aerosol/raw/iot_smoke_sensor/` và kiểm tra đủ 13 cột thực đo (`Temperature[C]`, `Humidity[%]`, `TVOC[ppb]`, `eCO2[ppm]`, `PM1.0`, `PM2.5`, `Fire Alarm`...).
- **Vệ tinh Khí dung (`vietnam_satellite_aerosol_grid.parquet`):** Tổng hợp 460 `grid_id` × 24 tháng (`2024–2025`) với 3 kênh `co_column_density`, `aod_550nm`, `uv_aerosol_index`, đối chiếu nhãn cháy thực tế từ `clean_forest_fires_vn_2000_2026.parquet`.

## Lệnh chạy PowerShell
```powershell
python ml_pipeline/02b_smoke_sensor_aerosol/01_fetch_and_validate_sensor_data.py
```
