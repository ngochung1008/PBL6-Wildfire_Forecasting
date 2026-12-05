# Tổng hợp Đánh giá Độc lập Tất cả Mô hình (`01`, `02a`, `02b`, `03`, `04`, `05`)

Báo cáo **Evaluation-Only** (100% Pure Real Data, Zero Simulation) trên tập Test độc lập của từng nhánh và chuẩn tác chiến Kiểm lâm của Nhánh `05_multimodal_fusion`.

## 1. Bảng Chỉ số Chính Các Nhánh Thành phần (`01`, `02a`, `02b`, `03`, `04`)

| Nhánh Mô hình | Tập Test (N) | Ngưỡng | Accuracy | Bal. Acc | Precision | Recall | Specificity | FPR | F1-Score | ROC-AUC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_forest_segmentation (Fuel Gate) | 4,410,012 | 0.455 | 0.8550 | 0.7098 | 0.8826 | 0.9462 | 0.4734 | 0.5265 | 0.9133 | N/A | N/A | N/A | 0.00618 |
| 02a_smoke_detection (YOLO11s + ConvNeXt) | 716 | 0.585 | 0.9036 | 0.9036 | 0.8753 | 0.9413 | 0.8659 | 0.1341 | 0.9071 | N/A | N/A | N/A | 0.05390 |
| 02b_smoke_sensor (IoT Branch) | 9,500 | 0.15 | 0.9990 | 0.9993 | 1.0000 | 0.9986 | 1.0000 | 0.0000 | 0.9993 | 0.9997 | 0.9999 | 0.0029 | 0.00422 |
| 02b_smoke_sensor (Satellite Aerosol) | 1,656 | 0.15 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.00025 |
| 03_thermal_fire_detection (MODIS/VIIRS Independent GT) | 24,509 | 0.35 | 0.6464 | 0.6747 | 0.5208 | 0.7901 | 0.5593 | 0.4407 | 0.6278 | 0.7614 | 0.6702 | 0.2177 | 0.12318 |
| 04_weather_risk (24h Horizon, 3-Model Ensemble) | 313,720 | 0.25 | 0.9190 | 0.7107 | 0.4173 | 0.4694 | 0.9520 | 0.0480 | 0.4419 | 0.8832 | 0.4347 | 0.0488 | 0.00615 |
| 04_weather_risk (48h Horizon, 3-Model Ensemble) | 313,720 | 0.28 | 0.8745 | 0.7311 | 0.4506 | 0.5463 | 0.9159 | 0.0841 | 0.4938 | 0.8663 | 0.5067 | 0.0738 | 0.01064 |
| 04_weather_risk (72h Horizon, 3-Model Ensemble) | 313,720 | 0.27 | 0.8350 | 0.7455 | 0.4573 | 0.6184 | 0.8726 | 0.1274 | 0.5258 | 0.8535 | 0.5474 | 0.0925 | 0.01517 |

## 2. Ma trận Nhầm lẫn (Confusion Matrix tại ngưỡng tối ưu)

| Nhánh Mô hình | TP | FP | TN | FN | Ghi chú |
|---|---:|---:|---:|---:|---|
| 01_forest_segmentation (Fuel Gate) | 3,367,648 | 448,091 | 402,911 | 191,362 | Fuel IoU=0.8404, mIoU=0.4781 |
| 02a_smoke_detection (YOLO11s + ConvNeXt) | 337 | 48 | 310 | 21 | YOLO mAP50=0.6621 |
| 02b_smoke_sensor (IoT Branch) | 6,990 | 0 | 2,500 | 10 | calibrator=isotonic |
| 02b_smoke_sensor (Satellite Aerosol) | 668 | 0 | 988 | 0 | calibrator=platt |
| 03_thermal_fire_detection (MODIS/VIIRS Independent GT) | 7,308 | 6,724 | 8,535 | 1,942 | calibrator=isotonic, LGB=0.25/XGB=0.35/CAT=0.4 |
| 04_weather_risk (24h Horizon, 3-Model Ensemble) | 10,057 | 14,040 | 278,256 | 11,367 | calibrator=isotonic, LGB=0.2/XGB=0.4/CAT=0.4 |
| 04_weather_risk (48h Horizon, 3-Model Ensemble) | 19,211 | 23,425 | 255,128 | 15,956 | calibrator=isotonic, LGB=0.4/XGB=0.2/CAT=0.4 |
| 04_weather_risk (72h Horizon, 3-Model Ensemble) | 28,703 | 34,059 | 233,248 | 17,710 | calibrator=isotonic, LGB=0.3/XGB=0.4/CAT=0.3 |

## 3. Đánh giá Chuẩn Tác chiến Kiểm lâm — Nhánh `05_multimodal_fusion` (100% Dữ liệu Thật, `Test 2025 H2–2026`, `N = 230,460`)

| Kênh & Hệ quy chiếu Đánh giá | Recall | Precision | False-Alert (`1-P`) | **F1-Score** | ROC-AUC | PR-AUC | Cảnh báo TB/ngày |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kênh A — Cell-Level (Tập Đầy đủ, Uncertain=0)** | 75.80% | 50.54% | 49.46% | **60.65%** | 0.9630 | 0.6354 | — |
| **Kênh A — Cell-Level (PU-Clean, loại Uncertain=-1)** | 75.80% | 63.93% | 36.07% | **69.36%** | 0.9676 | 0.7408 | — |
| **Kênh A — Event-Window 3×3 / ±24h (Toàn 460 ô, PU-Clean)** | 91.86% | 93.55% | 6.45% | **92.70%** | — | — | 15.39 ô/ngày |
| **Kênh A — Event-Window 3×3 / ±24h (Vùng Rừng >= 0.30)** | 92.18% | 93.51% | 6.49% | **92.84%** | — | — | 15.26 ô/ngày |
| **Kênh B +24h — Cell-Level (Toàn 460 ô)** | 39.26% | 44.66% | 55.34% | **41.78%** | 0.8880 | 0.4148 | — |
| **Kênh B +24h — Event-Window 3×3 / ±24h (Toàn 460 ô)** | 79.92% | 98.33% | 1.67% | **88.17%** | — | — | 22.2 ô/ngày |
| **Kênh B +24h — Event-Window 3×3 / ±24h (Vùng Rừng >= 0.30)** | 80.53% | 98.31% | 1.69% | **88.54%** | — | — | 22.04 ô/ngày |
| **Kênh B +48h — Cell-Level (Toàn 460 ô)** | 51.34% | 44.29% | 55.71% | **47.56%** | 0.8742 | 0.4792 | — |
| **Kênh B +48h — Event-Window 3×3 / ±24h (Toàn 460 ô)** | 84.94% | 94.80% | 5.20% | **89.59%** | — | — | 48.4 ô/ngày |
| **Kênh B +48h — Event-Window 3×3 / ±24h (Vùng Rừng >= 0.30)** | 85.33% | 94.77% | 5.24% | **89.80%** | — | — | 48.08 ô/ngày |
| **Kênh B +72h — Cell-Level (Toàn 460 ô)** | 57.00% | 44.70% | 55.30% | **50.11%** | 0.8629 | 0.5226 | — |
| **Kênh B +72h — Event-Window 3×3 / ±24h (Toàn 460 ô)** | 86.77% | 92.35% | 7.65% | **89.47%** | — | — | 70.61 ô/ngày |
| **Kênh B +72h — Event-Window 3×3 / ±24h (Vùng Rừng >= 0.30)** | 87.16% | 92.33% | 7.67% | **89.67%** | — | — | 70.15 ô/ngày |
