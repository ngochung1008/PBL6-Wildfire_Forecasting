# Bước 3 (`03_thermal_fire_detection`): Huấn luyện Ensemble Phân loại & Chấm điểm Dị nhiệt

## Kiến trúc & Phương pháp
- **Phân chia theo thời gian (Temporal Split):**
  - `Train`: `2000–2022`
  - `Val`: `2023–2024`
  - `Test`: `2025–2026`
- **Mô hình:** Ensemble `LightGBM + XGBoost` phân biệt **Điểm cháy rừng thật (`verified_wildfire_ignition = 1`)** vs **Nhiễu nhiệt thoáng qua (`0`)**.
- **Hiệu chỉnh xác suất:** Tự động đối chiếu `IsotonicRegression` và `Platt Scaling` trên tập `Val (2023–2024)` để đạt `ECE <= 0.02`.
- **Mục tiêu thương mại:** `ROC-AUC >= 0.92`, `Recall >= 0.90`, `ECE <= 0.02`.

## Cách chạy (CPU local, `$0 Modal`)
```bash
python ml_pipeline/03_thermal_fire_detection/03_train_thermal_detector.py
```

## Đầu ra
- `models/thermal_fire/thermal_detector_prod.joblib`
- `models/thermal_fire/metrics_thermal_prod.json`
- `data/03_thermal_fire_detection/processed/thermal_grid_predictions.parquet` (460 ô lưới chuẩn)
