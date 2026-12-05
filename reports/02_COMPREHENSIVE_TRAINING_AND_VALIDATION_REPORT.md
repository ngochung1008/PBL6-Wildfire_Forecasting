# BÁO CÁO TỔNG HỢP HUẤN LUYỆN & KIỂM CHỨNG MÔ HÌNH TOÀN HỆ THỐNG (PHIÊN BẢN ZERO-CHEATING & PURE REAL DATA)

**Mã tệp:** `reports/02_COMPREHENSIVE_TRAINING_AND_VALIDATION_REPORT.md`  
**Trạng thái:** Toàn bộ lõi AI/ML (`03`, `04`, `05`) đã được huấn luyện lại hoàn toàn trên CPU local theo chuẩn **Zero-Cheating & Zero-Leakage** (xóa sạch 100% biến khói mô phỏng và nhãn công thức tuần hoàn), kiểm thử trên **100% tập Test phân phối tự nhiên không cắt mẫu âm**, và đối chứng thực nghiệm trên **52 vụ cháy rừng thật tại Việt Nam (`2023–2026`)**.

---

## 1. Kiến trúc Nâng cấp, Chia Tập & Hiệu chỉnh Xác suất

| Nhánh | Bài toán | Kiến trúc Nâng cấp | Chia tập Chống rò rỉ | Hiệu chỉnh Xác suất | Điểm kiểm tra & SHA-256 |
|---|---|---|---|---|---|
| **01_forest_segmentation** | Phân mảnh vật liệu cháy 9 kênh | `SegFormer (MiT-B2)`, `fuel_gate = 0.455` | `328` Train / `72` Val / `69` Test patches | Temperature Scaling (`ECE = 0.00618`) | `models/forest_seg/forest_segformer_prod.pt` |
| **02a_smoke_detection** | Edge Camera Khói tầm xa (Độc lập) | Cascade `YOLO11s` + `ConvNeXt-Small` | `2,689` Train / `583` Val / `526` Test ảnh | Temperature + Logistic (`ECE = 0.0539`) | `models/smoke_det/smoke_*_prod.pt` |
| **02b_smoke_sensor** | Khí dung vệ tinh & IoT Edge (Độc lập) | Ensemble `LightGBM + XGBoost` | Split theo thời gian / `grid_id` | Isotonic / Platt | `models/smoke_sensor/smoke_sensor_prod.joblib` |
| **03_thermal_fire_detection** | Phát hiện cháy từ FIRMS trên **nhãn độc lập GFA/Catalog/t+1** | **3-Model Ensemble: `LightGBM (0.25)` + `XGBoost (0.35)` + `CatBoost (0.40)`**, tách vùng `Uncertain=-1` | `2000–2022` clean (`193,242`) / `2023–2024` clean (`28,300`) / `2025–2026` (`20,583` clean, `24,509` all) | Isotonic trên Val (`ECE = 0.00835` clean) | `models/thermal_fire/thermal_detector_prod.joblib` (`08a3350a...`) |
| **04_weather_risk_forecasting** | Dự báo sớm `24h / 48h / 72h` (**78 đặc trưng hạn hán + VPD + quán tính 3×3**) | **3-Model Ensemble: `LightGBM` + `XGBoost` + `CatBoost`** với Class-Balanced & Cloud-Aware Weighting | Giai đoạn đồng nhất VIIRS+MODIS `2012–2022` (`1.85M`) / `2023–2024` (`336.3k`) / `2025–2026` (`313.7k`) | Isotonic trên Val không trọng số (`ECE = 0.0058–0.0152`) | `models/weather_risk/weather_forecaster_prod.joblib` (`8c07be22...`) |
| **05_multimodal_fusion** | Hợp nhất **100% Dữ liệu Thật** (Rừng `01` + Nhiệt `03` + Thời tiết `04` + Khí dung tháng thật, **0% khói giả lập**) | **3-Model Meta-Learner: Monotonic `LightGBM` + `CatBoost` + `LogisticRegression`** + Ngưỡng tối ưu theo vùng sinh thái (`configs/regions_vn.yaml`) | OOT `2023–2024 H1` (`251,620`) / `2024 H2–2025 H1` (12 tháng đủ 2 mùa: `167,900`) / `2025 H2–2026` (`230,460`) | Isotonic trên Val 12 tháng + Tier-1 Fuel Gate | `models/fusion/multimodal_fusion_prod.joblib` (`cab4e393...`) |

---

## 2. Kết quả Đánh giá Trung thực trên Phân phối Tự nhiên (Cell-Level Confusion Matrix)

### 2.1. Các Nhánh Thành phần Sau Nâng cấp (`Evaluation-Only`, `Test 2025–2026`)

| Nhánh Mô hình | Tập Test ($N$) | Ngưỡng | Báo trúng (`TP`) | Báo nhầm (`FP`) | An toàn đúng (`TN`) | Bỏ sót (`FN`) | Recall (Báo trúng) | Precision (Báo đúng) | **Tỷ lệ Báo nhầm (`1 - Prec`)** | FPR | **F1-Score** | ROC-AUC | PR-AUC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **03_thermal (Nhãn độc lập — Clean)** | 20,583 | 0.35 | 7,308 | 2,807 | 8,526 | 1,942 | **79.01%** | **72.25%** | **27.75%** | 24.77% | **75.48%** | **0.8506** | **0.8232** | **0.00835** |
| **03_thermal (Nhãn độc lập — All)** | 24,509 | 0.35 | 7,308 | 6,724 | 8,535 | 1,942 | **79.01%** | 52.08% | 47.92% | 44.07% | 62.78% | 0.7614 | 0.6702 | 0.12318 |
| **04_weather_risk (+24h, 3-Model)** | 313,720 | 0.25 | **10,057** | **14,040** | 278,256 | 11,367 | **46.94%** | **41.73%** | **58.27%** | **4.80%** | **44.19%** | **0.8832** | **0.4347** | **0.00615** |
| **04_weather_risk (+48h, 3-Model)** | 313,720 | 0.28 | **19,211** | **23,425** | 255,128 | 15,956 | **54.63%** | **45.06%** | **54.94%** | **8.41%** | **49.38%** | **0.8663** | **0.5067** | **0.01064** |
| **04_weather_risk (+72h, 3-Model)** | 313,720 | 0.27 | **28,703** | **34,059** | 233,248 | 17,710 | **61.84%** | **45.73%** | **54.27%** | **12.74%** | **52.58%** | **0.8535** | **0.5474** | **0.01517** |

> **Tiến bộ thực chất của Nhánh `04_weather_risk` sau khi bổ sung đặc trưng Hạn hán tích lũy / VPD / Quán tính 3×3 + CatBoost (so với bản cũ):**
> - **+24h:** `Precision` tăng **`38.53% → 41.73%`** (**cắt giảm `-3,383` báo nhầm `FP`** từ `17,423 → 14,040`), `PR-AUC` tăng `0.4298 → 0.4347`, `F1` tăng `43.88% → 44.19%`.
> - **+48h:** `Precision` tăng **`39.46% → 45.06%`** (**cắt giảm `-10,989` báo nhầm `FP`** từ `34,414 → 23,425`), `PR-AUC` tăng `0.5025 → 0.5067`, `F1` tăng `48.75% → 49.38%`.
> - **+72h:** `Precision` tăng **`41.24% → 45.73%`** (**cắt giảm `-11,822` báo nhầm `FP`** từ `45,881 → 34,059`), `F1` tăng `51.73% → 52.58%`.

### 2.2. Nhánh Hợp nhất `05_multimodal_fusion` Thuần Dữ liệu Thật — Đánh giá Chuẩn Tác chiến Kiểm lâm (`Test OOT 2025 H2–2026`, `N = 230,460`, ZERO Simulation)

**3 Cập nhật Đánh giá Khoa học & Minh bạch:**
1. **Tách vùng `Uncertain (-1)` khỏi tập chấm Kênh A** (đồng nhất với Nhánh `03` và chuẩn PU-Learning quốc tế) đồng thời báo cáo song song cả **Tập Test Sạch (PU-Clean)** và **Tập Đầy đủ (Uncertain=0)**.
2. **Đánh giá trên Vùng Rừng Trọng điểm (`forest_prob >= 0.30`)** — địa bàn quản lý trực tiếp của Cục Kiểm lâm.
3. **Đánh giá Cấp Sự kiện (`Event-Window 3×3 / ±24h`):** Tránh phạt oan các cảnh báo sớm trước 1 ngày (`t+1` báo, `t+2` cháy) hoặc ô tiếp giáp cùng cụm rừng thành `FP`.

| Kênh & Hệ quy chiếu Đánh giá (`Pure Real Data + 3 Physical Gates`) | `TP` / `FP` / `FN` | Recall | Precision | **False-Alert (`1-P`)** | **F1-Score** | ROC-AUC | PR-AUC | ECE | **Cảnh báo TB/ngày** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kênh A — Cell-Level Toàn 460 ô (Đầy đủ, Uncertain=0)** | `4,929` / `4,823` / `1,574` | 75.80% | 50.54% | 49.46% | **60.65%** | 0.9630 | 0.6354 | — | 19.46 ô/ngày |
| **Kênh A — Cell-Level Toàn 460 ô (PU-Clean, loại Uncertain=-1)** | `4,929` / `2,781` / `1,574` | **75.80%** | **63.93%** | **36.07%** | **69.36%** | **0.9676** | **0.7408** | — | 15.39 ô/ngày |
| **Kênh A — Cell-Level Vùng Rừng `>= 0.30` (PU-Clean)** | `4,877` / `2,770` / `1,501` | **76.47%** | **63.78%** | **36.22%** | **69.55%** | **0.9690** | **0.7458** | **0.00846** | **15.26 ô/ngày** |
| **Kênh A — Event-Window `3×3 / ±24h` (Vùng Rừng `>= 0.30`)** | — | **92.18%** | **93.51%** | **6.49%** | **92.84%** | — | — | — | **15.26 ô/ngày** |
| **Kênh B `+24h` — Cell-Level Vùng Rừng `>= 0.30`** | `4,913` / `6,128` / `7,332` | 40.12% | 44.50% | 55.50% | **42.20%** | 0.8850 | 0.4197 | **0.00484** | 22.04 ô/ngày |
| **Kênh B `+24h` — Event-Window `3×3 / ±24h` (Vùng Rừng `>= 0.30`)** | — | **80.53%** | **98.31%** | **1.69%** | **88.54%** | — | — | — | **22.04 ô/ngày** |
| **Kênh B `+48h` — Cell-Level Vùng Rừng `>= 0.30`** | `10,622` / `13,467` / `9,599` | 52.53% | 44.10% | 55.90% | **47.94%** | 0.8709 | 0.4847 | **0.00754** | 48.08 ô/ngày |
| **Kênh B `+48h` — Event-Window `3×3 / ±24h` (Vùng Rừng `>= 0.30`)** | — | **85.33%** | **94.77%** | **5.24%** | **89.80%** | — | — | — | **48.08 ô/ngày** |
| **Kênh B `+72h` — Cell-Level Vùng Rừng `>= 0.30`** | `15,651` / `19,495` / `11,148` | 58.40% | 44.53% | 55.47% | **50.53%** | 0.8588 | 0.5287 | **0.00927** | 70.15 ô/ngày |
| **Kênh B `+72h` — Event-Window `3×3 / ±24h` (Vùng Rừng `>= 0.30`)** | — | **87.16%** | **92.33%** | **7.67%** | **89.67%** | — | — | — | **70.15 ô/ngày** |

---

## 3. Kết quả Kiểm chứng Thực địa trên 52 Vụ Cháy Rừng Thật Việt Nam (`2023–2026`, Pure Real Data + Physical Gates)

| Nhóm Sự kiện Thực tế (`2023–2026`) | Số vụ | GT Agreement (`Exact` / `3×3`) | Event Detection Recall (`Exact` / `3×3`) | Early Warning 72h Hit (`Exact` / `3×3`) | Lead-Time TB |
|---|---:|---:|---:|---:|---:|
| **Toàn bộ Sự kiện OOT (`2023–2026`)** | **52** | **100.0% / 100.0%** | **80.77% / 96.15%** | **94.23% / 98.08%** | **3.0 ngày** |
| **Vụ cháy Báo chí / VQG (Geocode)** | **25** | **100.0% / 100.0%** | **64.00% / 96.00%** | **92.00% / 100.00%** | **3.0 ngày** |
| **Cháy lớn GFA (`>= 150 ha`)** | **27** | **100.0% / 100.0%** | **96.30% / 96.30%** | **96.30% / 96.30%** | **3.0 ngày** |

- **Bảng cảnh báo thương mại mới nhất (`2026-11-13`, 460 ô lưới, có `industrial_heat_penalty` & `rank_daily`):** `data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.parquet` (`NORMAL: 435`, `WATCH: 16`, `WARNING: 8`, `CRITICAL: 1`; SHA-256 `7a9a6828...`).
