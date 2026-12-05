# BÁO CÁO TIẾN TRÌNH KỸ THUẬT CHI TIẾT — ĐỒ ÁN PBL6
## HỆ THỐNG GIÁM SÁT & CẢNH BÁO SỚM CHÁY RỪNG QUỐC GIA VIỆT NAM (`VNF-AI FireGuard`)

**Mã dự án:** `PBL6-Wildfire_Forecasting` (`VNF-AI FireGuard`)  
**Phiên bản lõi AI/ML:** `multimodal-fusion-v2-pure-real` (100% Dữ liệu Thật, Zero-Cheating & Zero-Leakage)  
**Cơ sở hạ tầng:** Huấn luyện & Suy luận 100% trên CPU nội bộ (`$0 Modal` cho tái huấn luyện/vận hành)  
**Tình trạng kiểm thử:** `37/37` bài kiểm thử (`pytest -v`) đạt chuẩn; Giao diện Web SaaS 6 Tab đã đóng gói sản xuất (`0` lỗi TypeScript/Vite).

---

## CHƯƠNG 1. TỔNG QUAN BÀI TOÁN & MỤC TIÊU THƯƠNG MẠI HÓA

### 1.1. Bối cảnh & Yêu cầu Thực tiễn
Cháy rừng tại Việt Nam có tính chất phân mảnh cao theo địa hình, mùa khô lệch pha giữa các vùng sinh thái (Tây Bắc/Đông Bắc cháy mạnh tháng 2–4; Bắc Trung Bộ tháng 5–8; Tây Nguyên và Đông Nam Bộ tháng 1–4) và chịu nhiễu nền nặng nề từ tập quán đốt nương làm rẫy cũng như các nguồn nhiệt công nghiệp (nhà máy thép, xi măng, khu công nghiệp). Các hệ thống cảnh báo truyền thống chỉ dựa vào chỉ số khí tượng đơn lẻ thường tạo ra tỷ lệ báo động giả quá cao hoặc không phân biệt được cháy rừng thực sự với nguồn nhiệt nhân tạo.

### 1.2. Mục tiêu Sản phẩm & Lưới Chuẩn Quốc gia (`VN_025`)
Dự án xây dựng nền tảng SaaS thương mại **`VNF-AI FireGuard`** chuẩn hóa toàn lãnh thổ Việt Nam thành **460 ô lưới không gian `0.25° × 0.25°`** (`VN_025_LLLL_LLLLL`, độ phân giải ~27.8 km/cạnh), phân bổ trên **5 vùng sinh thái** (`tay_bac`, `dong_bac`, `bac_trung_bo`, `tay_nguyen`, `dong_nam_bo`).

Hệ thống vận hành đồng thời **2 kênh nghiệp vụ tách biệt**:
- **Kênh A — Giám sát Cháy Thực tại (`active_fire_prob`):** Phát hiện và xác thực đám cháy đang diễn ra từ tổ hợp vệ tinh đa phổ (FIRMS MODIS/VIIRS), khí dung thực (Sentinel-5P CO, MODIS AOD), lớp phủ rừng Sentinel-2 và 3 lớp cổng lọc vật lý.
- **Kênh B — Dự báo Sớm Nguy cơ Cháy (`+24h`, `+48h`, `+72h`):** Cảnh báo sớm nguy cơ bùng phát cháy trước 1–3 ngày dựa trên chuỗi hạn hán tích lũy, thâm hụt áp suất hơi bão hòa (`VPD`) và quán tính cháy lân cận `3×3`, phục vụ điều phối lực lượng tuần tra kiểm lâm chủ động.

Ngoài ra, hệ thống tối ưu toàn bộ quy trình suy luận và hậu xử lý để chạy mượt mà trên **CPU tiêu chuẩn (`$0` chi phí GPU cloud vận hành)**.

---

## CHƯƠNG 2. KIẾN TRÚC HỆ THỐNG 6 NHÁNH AI/ML (`01` → `05`) & NGUYÊN TẮC ZERO-CHEATING / ZERO-LEAKAGE

### 2.1. Loại bỏ 100% Dữ liệu Giả lập & Tách biệt Cảm biến Cục bộ
Trong giai đoạn thẩm định phản biện kỹ thuật trước đây, hệ thống đã rà soát và **xóa bỏ hoàn toàn** việc nội suy hoặc sinh giả lập các biến khói (`smoke_visual_prob`, `smoke_sensor_prob`) từ tín hiệu nhiệt (`thermal_fire_prob` / `frp_max`). Kiến trúc Production mới tách bạch tuyệt đối:
1. **Hệ thống giám sát toàn quốc 460 ô lưới (`01 + 03 + 04 → 05`):** Sử dụng **100% dữ liệu vệ tinh & khí tượng thật** (kèm dữ liệu khí dung vệ tinh Sentinel-5P CO và MODIS AOD theo tháng thật).
2. **Mô-đun Cảm biến Cục bộ (`02a_smoke_detection` Camera & `02b_smoke_sensor_aerosol` IoT):** Tách thành mô-đun xác thực theo sự kiện (On-Demand Edge Verification) tại các trạm có ảnh camera/flycam hoặc cảm biến IoT thực tế, tuyệt đối không trộn vào ma trận huấn luyện 460 ô lưới toàn quốc.

### 2.2. Nhãn Mục tiêu Độc lập & Chuẩn PU-Learning (`Uncertain = -1`)
Để triệt tiêu hoàn toàn hiện tượng rò rỉ công thức (circular label leakage), nhãn mục tiêu cháy thực tại **`gt_real_fire`** ở Nhánh `03` và Nhánh `05` được xây dựng hoàn toàn từ bằng chứng vật lý độc lập bên ngoài ma trận đặc trưng đầu vào $X_t$:
1. **Vết sẹo cháy vệ tinh Global Fire Atlas (`GFA 2002–2026`, `SHP_ignitions.zip`):** `11,948` cặp `(grid_id, date)` trên toàn bộ giai đoạn 2002–2026 (`14,911` cặp trong giai đoạn OOT 2023–2026).
2. **Danh mục 229 vụ cháy rừng lịch sử Việt Nam (`vietnam_real_wildfire_catalog_2000_2026.json`):** `2,678` cặp `(grid_id, date)` xác thực từ báo chí chính thống, Vườn Quốc gia và ReliefWeb.
3. **Xác thực duy trì cháy tương lai (`_future_1d_hotspots > 0`)** trong lõi rừng (`fuel_prob_mean >= 0.25`) nằm ngoài vùng nhiễu công nghiệp trong `configs/regions_vn.yaml`.

**Tách vùng mơ hồ `Uncertain (-1)`:** Các điểm dị nhiệt cô lập yếu trong lõi rừng nhưng không có vết sẹo GFA và không duy trì cháy sang ngày `t+1` (`48,728` dòng ở Nhánh `03` và `8,361` dòng ở Nhánh `05`) được gán nhãn `-1` (nghi ngờ đốt rẫy nhỏ) để loại khỏi hàm mất mát khi huấn luyện và báo cáo song song theo chuẩn PU-Learning quốc tế. Các ngày mưa lớn (`rain_mm > 5 mm`) được giữ nguyên nhãn `0` (An toàn vật lý).

### 2.3. Chia Tập Nghiêm ngặt Theo Trục Thời gian (Out-of-Time Split)
Mọi mô hình đều chia tập tuyệt đối theo thời gian trên **phân phối tự nhiên không cân bằng** (tuyệt đối không cân bằng lại tập Test 50/50):
- **Nhánh `04_weather_risk_forecasting`:** Giai đoạn đồng nhất VIIRS+MODIS `2012–2022` (`1.85M` mẫu Train) / `2023–2024` (`336.3k` Val) / `2025–2026` (`313,720` Test).
- **Nhánh `05_multimodal_fusion`:**
  - `Train (2023 – 2024 H1):` `251,620` mẫu.
  - `Val (2024 H2 – 2025 H1 — đủ 12 tháng 2 mùa khô/mưa):` `167,900` mẫu.
  - `Test OOT (2025 H2 – 2026):` **`230,460` mẫu** (phân phối tự nhiên nguyên bản).

---

## CHƯƠNG 3. KỸ THUẬT ĐẶC TRƯNG VẬT LÝ & 3 LỚP HẬU XỬ LÝ VẬN HÀNH

### 3.1. Bộ 78 Đặc trưng Hạn hán Tích lũy, VPD Tetens & Quán tính `3×3` (Nhánh 04)
Tập dữ liệu khí tượng toàn quốc (`4,472,580` dòng × `84` cột, `0` giá trị null) được làm giàu bằng **78 đặc trưng nhân quả** tính hoàn toàn từ quá khứ `[t-30..t]`:
- **Chuỗi khô hạn tích lũy & Thiếu hụt mưa:** `rain_sum_7d`, `rain_sum_14d`, `rain_sum_30d`, độ thiếu hụt mưa so với nền khí hậu chỉ học trên tập Train (`rain_deficit_7d`, `rain_deficit_14d`, `rain_deficit_30d`), `consecutive_dry_days`, và các chuỗi trượt FWI/FFMC/DMC/DC (`fwi_mean_7d`, `fwi_max_7d`, `fwi_mean_14d`, `fwi_max_14d`, `ffmc_mean_7d`, `ffmc_max_7d`, `dmc_mean_14d`, `dc_mean_14d`).
- **Phương trình Tetens cho Thâm hụt Áp suất Hơi (`VPD`):** Tính `vpd_max_kpa`, `vpd_mean_7d`, `vpd_max_7d` cùng các biến tương tác vật lý `vpd_x_fuel`, `fwi_x_fuel`, `vpd_x_dry_days` phản ánh trực tiếp tốc độ mất nước của tán rừng.
- **Quán tính Không gian – Thời gian (`3×3` Queen-8):** `neighbor_3x3_fire_lag1_3d`, `neighbor_3x3_fire_lag1_7d`, `fire_momentum_3d_vs_30d` tổng hợp từ quá khứ `[t-3..t-1]`, đảm bảo `0%` rò rỉ tương lai.

### 3.2. Ba Lớp Cổng Lọc Vật lý Hậu xử lý trên Nhánh `05_multimodal_fusion`
Để chuyển hóa điểm xác suất AI thành cảnh báo thương mại ít báo động giả nhất, Nhánh 05 áp dụng tuần tự 3 cổng kiểm soát vật lý:
1. **Mặt nạ Nguồn nhiệt Công nghiệp / Đốt nông nghiệp Cố định (`Persistent Non-Forest / Industrial Heat Mask`):** Tự động học trên tập Train các ô lưới có tần suất xuất hiện điểm nóng dị thường quanh năm nhưng nằm ngoài vùng rừng hoặc lặp lại cố định tại khu công nghiệp, nhà máy thép/xi măng. Hệ thống đã tự động nhận diện và gắn hệ số phạt lên **`37 / 460` ô lưới** (`industrial_heat_penalty`).
2. **Cổng Nhiên liệu Nghiêm ngặt (`Strict Fuel Gate`):** Dựa trên xác suất rừng Sentinel-2 (`forest_prob`): khóa cứng cảnh báo (`Gate = 0`) tại mọi ô có **`forest_prob < 0.15`** (đô thị, đồng bằng, mặt nước), và suy giảm mượt tuyến tính trong vùng đệm **`0.15 <= forest_prob < 0.30`**.
3. **Cổng Mưa Dập Tắt Vật lý (`Physical Rain-Suppression Gate`):** Tự động suy giảm mạnh xác suất cảnh báo khi lượng mưa 24h đạt **`rain_mm >= 12.0 mm`** hoặc độ ẩm vật liệu mịn **`ffmc < 72.0`**, triệt tiêu quán tính báo động giả khi trời đã đổ mưa lớn.

---

## CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM TỪNG NHÁNH (`01` → `04`) & HỆ THỐNG HỢP NHẤT (`05`)

### 4.1. Kết quả Các Nhánh Thành phần (`01` → `04`) trên Tập Kiểm thử Độc lập

| Nhánh Mô hình | Kiến trúc & Hiệu chỉnh | Tập Test ($N$) | Ngưỡng | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **01_forest_segmentation** | `SegFormer (MiT-B2)`, 9 kênh, Temp. Scaling | 4,410,012 px | 0.455 | 88.26% | 94.62% | **91.33%** | — | — | 0.00618 |
| **02a_smoke_detection** | Cascade `YOLO11s + ConvNeXt-Small` (Độc lập) | 716 ROIs | 0.585 | 87.53% | 94.13% | **90.71%** | — | — | 0.05390 |
| **02b_smoke_sensor (IoT)** | `LightGBM + XGBoost` + Isotonic (Độc lập) | 9,500 | 0.15 | 100.00% | 99.86% | **99.93%** | 0.9997 | 0.9999 | 0.00422 |
| **02b_smoke_sensor (Aerosol)** | `LightGBM + XGBoost` + Platt (5P CO/AOD) | 1,656 | 0.15 | 100.00% | 100.00% | **100.00%** | 1.0000 | 1.0000 | 0.00025 |
| **03_thermal (Clean / All)** | `LGB (0.25) + XGB (0.35) + CAT (0.40)` + Isotonic | 20,583 / 24,509 | 0.35 | **72.25%** / 52.08% | **79.01%** | **75.48%** / 62.78% | **0.8506** / 0.7614 | **0.8232** / 0.6702 | **0.00835** |
| **04_weather (+24h)** | 3-Model Ensemble (78 features) + Isotonic | 313,720 | 0.25 | 41.73% | 46.94% | **44.19%** | **0.8832** | 0.4347 | **0.00615** |
| **04_weather (+48h)** | 3-Model Ensemble (78 features) + Isotonic | 313,720 | 0.28 | 45.06% | 54.63% | **49.38%** | **0.8663** | 0.5067 | **0.01064** |
| **04_weather (+72h)** | 3-Model Ensemble (78 features) + Isotonic | 313,720 | 0.27 | 45.73% | 61.84% | **52.58%** | **0.8535** | 0.5474 | **0.01517** |

> **Hiệu quả nâng cấp đặc trưng Nhánh 04:** So với bản cũ không có chuỗi hạn tích lũy/VPD Tetens, số lượng cảnh báo nhầm (`FP`) đã giảm mạnh `-3,383` ô ở `+24h`, `-10,989` ô ở `+48h` và `-11,822` ô ở `+72h`.

### 4.2. Kết quả Song song trên Nhánh `05_multimodal_fusion` (`Test OOT 2025 H2–2026`, `N = 230,460`)

Hệ thống sử dụng Meta-Learner 3 mô hình (**Monotonic LightGBM + CatBoost + Logistic Regression**), hiệu chỉnh xác suất Isotonic trên 12 tháng Validation và tối ưu ngưỡng riêng cho từng vùng sinh thái:

| Kênh & Hệ quy chiếu Đánh giá | `TP` / `FP` / `FN` | Recall | Precision | Báo nhầm (`1-P`) | **F1-Score** | ROC-AUC | PR-AUC | ECE | Cảnh báo TB/ngày |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kênh A — Cell-Level (Toàn 460 ô, Full)** | `4,929` / `4,823` / `1,574` | 75.80% | 50.54% | 49.46% | **60.65%** | 0.9630 | 0.6354 | 0.01263 | 19.46 ô/ngày |
| **Kênh A — Cell-Level (Toàn 460 ô, PU-Clean)** | `4,929` / `2,781` / `1,574` | 75.80% | 63.93% | 36.07% | **69.36%** | 0.9676 | 0.7408 | 0.00774 | 15.39 ô/ngày |
| **Kênh A — Cell-Level (Rừng `>= 0.30`, PU-Clean)** | `4,877` / `2,770` / `1,501` | **76.47%** | **63.78%** | **36.22%** | **69.55%** | **0.9690** | **0.7458** | **0.00846** | **15.26 ô/ngày** |
| **Kênh A — Event-Window `3×3 / ±24h` (Rừng `>= 0.30`)** | `5,879` / `496` / `499` | **92.18%** | **93.51%** | **6.49%** | **92.84%** | — | — | — | **15.26 ô/ngày** |
| **Kênh B `+24h` — Cell-Level (Rừng `>= 0.30`)** | `4,913` / `6,128` / `7,332` | 40.12% | 44.50% | 55.50% | **42.20%** | 0.8850 | 0.4197 | **0.00484** | 22.04 ô/ngày |
| **Kênh B `+24h` — Event-Window `3×3 / ±24h` (Rừng `>= 0.30`)** | `9,861` / `186` / `2,384` | **80.53%** | **98.31%** | **1.69%** | **88.54%** | — | — | — | **22.04 ô/ngày** |
| **Kênh B `+48h` — Cell-Level (Rừng `>= 0.30`)** | `10,622` / `13,467` / `9,599` | 52.53% | 44.10% | 55.90% | **47.94%** | 0.8709 | 0.4847 | **0.00754** | 48.08 ô/ngày |
| **Kênh B `+48h` — Event-Window `3×3 / ±24h` (Rừng `>= 0.30`)** | `17,254` / `1,261` / `2,967` | **85.33%** | **94.77%** | **5.23%** | **89.80%** | — | — | — | **48.08 ô/ngày** |
| **Kênh B `+72h` — Cell-Level (Rừng `>= 0.30`)** | `15,651` / `19,495` / `11,148` | 58.40% | 44.53% | 55.47% | **50.53%** | 0.8588 | 0.5287 | **0.00927** | 70.15 ô/ngày |
| **Kênh B `+72h` — Event-Window `3×3 / ±24h` (Rừng `>= 0.30`)** | `23,357` / `2,697` / `3,442` | **87.16%** | **92.33%** | **7.67%** | **89.67%** | — | — | — | **70.15 ô/ngày** |

**Ngân sách Tuần tra `Top-K` (trích xuất từ `metrics_fusion_prod.json`):**
- Với ngân sách tuần tra **Top 30 ô/ngày** trên toàn quốc (460 ô): hệ thống bắt trúng **`73.64%`** (`0.73643`) vùng cháy Kênh A và **`57.43%`** (`0.57432`) vùng nguy cơ Kênh B `+24h` theo chuẩn không gian `3×3`.
- Ảnh chụp cảnh báo thương mại ngày mới nhất (`2026-11-13`, `vietnam_460_commercial_alerts.parquet`): `NORMAL: 435`, `WATCH: 16`, `WARNING: 8`, `CRITICAL: 1`.

---

## CHƯƠNG 5. ĐỐI CHỨNG THỰC ĐỊA 52 VỤ CHÁY RỪNG LỊCH SỬ VIỆT NAM (`2023–2026`)

Hệ thống được kiểm chứng hồi cứu độc lập trên **52 sự kiện cháy rừng thực tế tại Việt Nam giai đoạn Out-of-Time (`2023–2026`)**, trích xuất từ bộ Catalog chuẩn `229` vụ (`2002–2026`):

| Nhóm Sự kiện Thực tế (`2023–2026`) | Số vụ | Đồng thuận GT (`Exact` / `3×3`) | Phát hiện Sự kiện (`Exact` / `3×3`) | Cảnh báo Sớm 72h (`Exact` / `3×3`) | Thời gian Báo trước TB |
|---|---:|---:|---:|---:|---:|
| **Toàn bộ Sự kiện OOT (`2023–2026`)** | **52** | **100.0% / 100.0%** | **80.77% / 96.15%** | **94.23% / 98.08%** | **+3.0 ngày** |
| **Vụ cháy Báo chí / VQG (Geocode)** | **25** | **100.0% / 100.0%** | **64.00% / 96.00%** | **92.00% / 100.00%** | **+3.0 ngày** |
| **Cháy lớn GFA (`>= 150 ha`)** | **27** | **100.0% / 100.0%** | **96.30% / 96.30%** | **96.30% / 96.30%** | **+3.0 ngày** |

Các điểm cháy nghiêm trọng như **VQG Hoàng Liên** (Lào Cai, `02/2024`), **Chim Vàn Bắc Yên** (Sơn La, `02/2024`), **Đồi Pa Cheo** (Lào Cai, `02/2024`), **Rừng thông Đèo Prenn / Lâm Viên** (Lâm Đồng, `03/2025`), **Khu bảo tồn Khe Rỗ** (Bắc Giang, `04/2025`) đều được cảnh báo sớm trước **`3.0 ngày`** với xác suất Kênh B vượt ngưỡng rõ rệt.

---

## CHƯƠNG 6. KIẾN TRÚC PHẦN MỀM, BACKEND FASTAPI & GIAO DIỆN WEB SAAS 6 TAB (`VNF-AI FireGuard`)

### 6.1. Lớp Backend API & Xác thực Trọng số (`services/api/`)
- **Quản trị Registry & Toàn vẹn SHA-256 (`configs/model_registry.yaml`):** Toàn bộ các tệp mô hình Production (`multimodal_fusion_prod.joblib` SHA-256 `78baad9f...`, `thermal_detector_prod.joblib` `08a3350a...`, `weather_forecaster_prod.joblib` `8c07be22...`, và bảng cảnh báo `vietnam_460_commercial_alerts.parquet` `ee4d0b2e...`) đều được kiểm tra chữ ký SHA-256 khi khởi động máy chủ FastAPI (`services/api/main.py`).
- **Hệ thống Endpoint RESTful:**
  - `GET /api/v1/system/health` & `/api/v1/system/audit`: Kiểm tra trạng thái sống, xác thực SHA-256 và dải ngày dữ liệu (`2023-01-01` → `2026-11-13`).
  - `GET /api/v1/forecast/daily?date=...` & `GET /api/v1/forecast/cell/{grid_id}`: Trả về 460 ô lưới kèm `rank_daily`, `fwi`, `ffmc`, `vpd_mean`, `consecutive_dry_days`, `industrial_heat_penalty`, `trigger_reasons` và giải thích `TreeSHAP`.
  - `POST /api/v1/assets/intersect`: Giao cắt vùng tài sản lâm nghiệp/lưới điện GeoJSON với vùng đệm 30km.
  - `POST /api/v1/smoke/analyze` & `GET /api/v1/smoke/samples`: Xác thực ảnh camera/flycam bằng Nhánh 02a kèm 3 ảnh mẫu thực tế.
  - `GET /api/v1/backtest/real-fires` & `GET /api/v1/metrics/summary`: Cung cấp dữ liệu 52 vụ cháy thực địa và bảng đối sánh hiệu năng 6 nhánh.
- **Kiểm thử Tự động (`pytest -v`):** **`37 / 37` bài kiểm thử đạt (`PASSED`)** bao gồm cả Unit Tests (nhãn, FWI, đặc trưng, không gian 3×3) và Integration Tests (toàn bộ luồng SaaS API).

### 6.2. Giao diện Web SaaS 6 Tab Độc lập (`apps/web/`)
Xây dựng mới hoàn toàn bằng **React 18 + TypeScript + Vite + Tailwind CSS + Leaflet + Recharts**, phong cách **Organic Forestry & Editorial SaaS** (Sidebar Xanh Rừng Trầm `#163026`, nền Trắng Khói Ấm `#F5F6F2`, font `Be Vietnam Pro` + `JetBrains Mono`, 100% Việt hóa):
1. **Tab 1 — `Bản đồ Tác chiến`:** 4 thẻ KPI trực quan, bản đồ Leaflet 460 ô lưới hỗ trợ chuyển nền Địa hình/Rừng (`Esri World Topo`) & Ảnh Vệ tinh (`Esri World Imagery`), nhãn chủ quyền Hoàng Sa & Trường Sa, vòng tròn điểm rủi ro (`RadialRiskGauge`) và thanh chỉ số vật lý.
2. **Tab 2 — `Điều phối Top-K & Watchlist`:** Xếp hạng Top 15 / Top 30 / Toàn bộ 460 ô kèm thanh tiến trình màu, xuất báo cáo CSV, in Lệnh Trực ban và ghim Watchlist VQG lưu trên `localStorage`.
3. **Tab 3 — `Xác thực AI Khói`:** Tải ảnh hiện trường hoặc bấm 1-click trên 3 ảnh mẫu thực tế (khói cháy rừng, lửa dày, sương mù đối chứng), vẽ bounding box và khuyến nghị SOP kiểm lâm.
4. **Tab 4 — `Đối chứng Thực địa`:** Toàn bộ 52 vụ cháy rừng Việt Nam (`2023–2026`), lọc nguồn Báo chí/VQG vs GFA và nút nhảy tới tọa độ ô lưới trên bản đồ.
5. **Tab 5 — `Hiệu năng & Đối sánh`:** Chuyển đổi giữa **Cấp Sự kiện Kiểm lâm (`3×3 / ±24h`)** và **Cấp Ô đơn lẻ (`PU-Clean` vs Đầy đủ)**, biểu đồ Recharts đối sánh với `ConvLSTM`, `TSMixer`, `2D/3D CNN`, `Base LightGBM`.
6. **Tab 6 — `Giải thích Thông số`:** Từ điển tra cứu 3 nhóm (Chỉ số AI & Thống kê, Vật lý Rừng & 3 Cổng Lọc, Quy trình Phễu 4 Cấp Cảnh báo SOP).

---

## CHƯƠNG 7. HẠN CHẾ HIỆN TẠI & LỘ TRÌNH HOÀN THIỆN TIẾP THEO

### 7.1. Hạn chế Hiện tại
1. **Độ phân giải không gian `0.25°` (`~27.8 km`):** Phù hợp điều phối cấp tỉnh/hạt kiểm lâm và khoanh vùng cụm rừng, nhưng chưa chỉ điểm chính xác đến từng lô/khoảnh rừng quy mô vài hecta nếu không kết hợp ảnh camera/flycam ở Tab 3.
2. **Độ trễ quan sát vệ tinh & che phủ mây:** Tín hiệu nhiệt VIIRS/MODIS phụ thuộc chu kỳ bay qua Việt Nam và có thể suy giảm khi mây dày kéo dài.
3. **Dữ liệu khí dung (`02b`):** Sentinel-5P CO và MODIS AOD trên lưới 460 ô hiện đang tổng hợp ở mức độ phân giải theo tháng.

### 7.2. Lộ trình Hoàn thiện Tiếp theo
1. **Tự động hóa luồng thời gian thực (Live Ingestion):** Kết nối lịch chạy định kỳ hằng ngày kéo đồng thời **NASA FIRMS NRT API** (dị nhiệt nóng) và **Open-Meteo NWP API** (dự báo thời tiết 72h tới) để cập nhật tự động bảng 460 ô lưới mà không cần chạy thủ công.
2. **Đóng gói Container & Tài liệu Bảo vệ Đồ án:** Hoàn thiện `Dockerfile` / `docker-compose.yml` cho triển khai 1-lệnh trên máy chủ Linux/Cloud, đồng thời bổ sung kịch bản demo trực tiếp (Live Demo Checklist) phục vụ hội đồng bảo vệ PBL6.
