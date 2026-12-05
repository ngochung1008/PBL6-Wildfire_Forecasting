---
tags: [pbl6, wildfire, stage-02b, feature-engineering]
step: 02
---

# Bước 2 (02b): Chuẩn hóa Đặc trưng Cảm biến & Z-score Khí dung

- **IoT Features (`iot_features.parquet`):** Tính `pm25_pm10_ratio`, `nc_fine_ratio`, `tvoc_log1p`, `eco2_excess`, `delta_tvoc`, `delta_eco2`, `delta_pm25`; chia `train / val / test` theo trục thời gian `UTC`.
- **Satellite Aerosol Features (`satellite_aerosol_features.parquet`):** Tính Z-score anomaly (`co_z`, `aod_z`, `uvai_z`) theo nền `(ecoregion, is_dry_season)` chỉ fit trên tập `train`; chia `train / val / test` theo `grid_id`.
- **Fallback Logic (`merge_dual_or_fallback`):** Tự động chọn `dual_sat_iot` khi có trạm IoT và `satellite_only` khi ô lưới khuyết trạm.

## Lệnh chạy PowerShell
```powershell
python ml_pipeline/02b_smoke_sensor_aerosol/02_prepare_sensor_features.py
```
