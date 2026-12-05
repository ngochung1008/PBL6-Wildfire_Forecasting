# Bước 3 (`04_weather_risk_forecasting`): Huấn luyện Mô hình Dự báo Nguy cơ Cháy 24h / 48h / 72h

## Kiến trúc & Phương pháp
- **Temporal Split nghiêm ngặt:** `Train (2001–2022)` | `Val (2023–2024)` | `Test (2025–2026)`.
- **Mô hình:** Multi-Horizon `LightGBM + XGBoost Ensemble` cho 3 chân trời (`24h`, `48h`, `72h`) kèm **Isotonic Probability Calibration** trên tập Val.
- **Mục tiêu thương mại:** `ROC-AUC >= 0.85` cho cả 3 chân trời `24h`, `48h`, `72h` trên tập Test `2025–2026` và `ECE <= 0.02`.

## Cách chạy (CPU local, `$0 Modal`)
```bash
python ml_pipeline/04_weather_risk_forecasting/03_train_weather_forecaster.py
```

## Đầu ra
- `models/weather_risk/weather_forecaster_prod.joblib`
- `models/weather_risk/metrics_weather_prod.json`
- `data/04_weather_risk_forecasting/processed/weather_risk_grid_predictions.parquet`
