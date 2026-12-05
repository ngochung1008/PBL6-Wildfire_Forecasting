---
tags: [pbl6, wildfire, stage-02b, training, lightgbm, calibration]
step: 03
---

# Bước 3 (02b): Huấn luyện Dual-Branch LightGBM + CatBoost/XGBoost & Calibration

- **IoT Branch:** Ensemble `LightGBM + XGBoost/CatBoost` trên 16 đặc trưng cảm biến thực đo (mục tiêu `ROC-AUC >= 0.98`, `Recall >= 0.95`, `ECE <= 0.02`).
- **Satellite Aerosol Branch:** Ensemble `LightGBM + XGBoost/CatBoost` trên 10 đặc trưng CO/AOD/UVAI Z-score (mục tiêu `ROC-AUC >= 0.88`, `Recall >= 0.90`, `ECE <= 0.02`).
- **Đầu ra:** `models/smoke_sensor/smoke_sensor_prod.joblib`, `models/smoke_sensor/metrics_smoke_sensor_prod.json` và bảng 460 ô lưới `data/02b_smoke_sensor_aerosol/processed/smoke_sensor_grid_predictions.parquet`.

## Lệnh chạy PowerShell
```powershell
python ml_pipeline/02b_smoke_sensor_aerosol/03_train_smoke_sensor_model.py
```
