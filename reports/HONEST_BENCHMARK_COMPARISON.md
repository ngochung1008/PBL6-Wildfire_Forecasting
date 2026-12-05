# BÁO CÁO THẨM ĐỊNH KỸ THUẬT & PHẢN BIỆN ĐỘC LẬP: ĐỐI CHIẾU DỰ ÁN `PBL6-Wildfire_Forecasting` VÀ DỰ ÁN ĐỐI CHIẾU (`hh/`)

**Mã báo cáo:** `reports/HONEST_BENCHMARK_COMPARISON.md`  
**Vai trò thẩm định:** Chuyên gia Phản biện Kỹ thuật & Hội đồng Thẩm định Độc lập (Forensic ML Audit)  
**Nguyên tắc:** Nghiêm khắc, thẳng thắn, dựa 100% trên số liệu ma trận nhầm lẫn (`TP`, `FP`, `TN`, `FN`) và mã nguồn thực tế; không tô hồng bất kỳ bên nào.

---

## PHẦN 1. BÓC TÁCH SỰ THẬT ĐẰNG SAU CÁC CON SỐ CỦA DỰ ÁN BẠN (`hh (1).png` → `hh (4).png`)

### 1.1. Ảo ảnh F1-Score trên Tập Test Cân bằng Giả tạo (`1:1`, `2:1`, `6:1`) vs. Thực tế Phân phối Tự nhiên 360 Ngày
Khi nhìn vào bảng benchmark ở `hh (2).png`, các mô hình Deep Learning không-thời gian đạt F1 rất cao:
- **`Orion ConvLSTM`**: `F1 = 86.16%` (nhưng ghi rõ: **`test 2 âm : 1 dương`**, tức tỷ lệ cháy trong tập test bị đẩy lên **33.33%**)
- **`BCWildfire TSMixer`**: `AP = 87.69%`, `F1 = 76.98%` (ghi rõ: **`test 1:1`**, tức tỷ lệ cháy trong tập test là **50.00%**)
- **`LOAN 2D/3D CNN`**: `F1 = 74.31%`, `ROC-AUC = 92.96%` (ghi rõ: **`Data2 test 6:1`**, tức tỷ lệ cháy là **14.29%**)

**Sự thật toán học đằng sau cú tụt F1 từ `86.16%` xuống `30.81%` và `27.91%`:**
- Trong bài toán cháy rừng thực tế trên lưới toàn quốc, tỷ lệ mẫu dương tự nhiên ($\pi_{\text{nat}}$) chỉ dao động quanh **`0.5% – 3.0%`** (tỷ lệ âm:dương thực tế là **`30:1` đến `150:1`**, không phải `1:1` hay `2:1`).
- Khi cắt bỏ (undersample) 95%–98% số mẫu âm để ép tập Test về tỷ lệ `1:1` hoặc `2:1`, số lượng Báo nhầm (`FP`) bị chia nhỏ đi **30 đến 60 lần một cách nhân tạo**, làm `Precision` và `F1` phồng to ảo.
- Ngay khi dự án `hh/` đem mô hình chạy trên **phân phối tự nhiên cả năm 2024 (360 ngày, không cắt mẫu âm)** ở `hh (3).png` và `hh (4).png`, mặt thật của bài toán lộ diện hoàn toàn:

| Mô hình của dự án `hh/` | Tập chấm thực tế (Phân phối tự nhiên) | Báo trúng (`TP`) | Báo nhầm (`FP`) | Bỏ sót (`FN`) | Tỷ lệ Báo trúng (`Recall`) | Độ chuẩn xác khi hú còi (`Precision`) | **Tỷ lệ Báo nhầm khi hú còi (`1 - Precision`)** | **F1-Score Thực tế** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`LightGBM gốc`** (`hh (3).png`, 17 features) | Năm 2024, 360 ngày (`5,348` dương, `12,856` cảnh báo) | **2,804** | **10,052** | **2,544** | **52.43%** | **21.81%** | **78.19%** (Cứ 5 lần hú còi thì ~4 lần báo giả) | **30.81%** |
| **`Mô hình 2 tầng train lại`** (`hh (4).png`) | Quét trên tập thực tế (`2,706` dương, `7,060` cảnh báo) | **1,363** | **5,697** | **1,343** | **50.37%** | **19.31%** | **80.69%** (Cứ 5 lần hú còi thì >4 lần báo giả) | **27.91%** |

> **Nhận định thẳng thắn về kết quả của `hh/`:**
> 1. Trên dữ liệu thực tế cả năm, mô hình của bạn bạn **bỏ sót gần một nửa số vụ cháy** (`Recall` chỉ đạt `50.37% – 52.43%`, bỏ lọt `1,343 – 2,544` mẫu cháy) và **cứ hú còi báo động 100 lần thì có tới `78 – 81` lần là báo động giả** (`Precision` chỉ đạt `19.31% – 21.81%`).
> 2. Đáng chú ý, khi chuyển từ `LightGBM gốc` (1 tầng) sang `Mô hình 2 tầng train lại`, cả `Recall` (`52.43% → 50.37%`), `Precision` (`21.81% → 19.31%`) và `F1` (`30.81% → 27.91%`) đều **tụt lùi** khi so ở mặt bằng thực tế.
> 3. Tuy nhiên, ngay trong `hh (2).png`, khi họ chấm `Canada LightGBM` trên phân phối thực (AP có trọng số = `1.37%`) hoặc thêm mẫu âm khó 1 ngày trước cháy (`CalWildFire LOAN`: F1 tụt xuống `37.55%`, `Pourmohamad XGBoost AIM`: F1 tụt xuống `33.07%`), họ đã **rất trung thực về mặt học thuật** khi phơi bày sự sụp đổ của Precision khi gặp hard-negatives và mất cân bằng tự nhiên.

### 1.2. Hai Điểm Mạnh Rất Đáng Học Hỏi của Dự án Bạn (`hh/`)
1. **Thiết kế nhãn đa nguồn nghiêm ngặt và tách riêng vùng "Chưa rõ" (`hh (1).png`):**
   - Họ không tin mù quáng vào điểm nóng nhiệt MODIS đơn lẻ. Họ đối chiếu 3 nguồn độc lập: **`MODIS + PyroSight (Sentinel-2 optical fire) + Dynamic World (10m land cover)`**.
   - Đặc biệt, họ tách bạch rõ 3 tập: **`Nhãn 0` (`780,646`)**, **`Nhãn 1` (`1,888` giao nghiêm ngặt 3 nguồn, hoặc `14,047` khi bổ sung MODIS + Dynamic World ngày thiếu Sentinel-2)**, và **`Chưa rõ / Uncertain` (`30,547 – 91,080` mẫu)**. Việc giữ riêng tập *"Chưa rõ"* để áp dụng **PU Learning (`SAR-PU SAR-EM`, đạt `ROC-AUC = 90.05%` trên `Data2 strict`)** là cách tiếp cận rất bài bản về mặt nghiên cứu khoa học khi nhãn vệ tinh bị mây che.
2. **Độ rộng thực nghiệm mô hình SOTA (`hh (2).png`):**
   - Họ thực sự cài đặt và chạy đối sánh hơn 10 kiến trúc từ bài báo gốc (`Orion ConvLSTM`, `Mesogeos SimpleLSTM`, `BCWildfire TSMixer`, `LOAN 2D/3D CNN`, `Google CNN Autoencoder`, `SAR-PU`, `LibAUC SOPA`, `Pourmohamad XGBoost IM/AIM`), trong khi dự án `PBL6-Wildfire_Forecasting` của chúng ta ở các nhánh bảng (`02b`, `03`, `04`, `05`) chủ yếu dùng **`LightGBM + XGBoost + LogisticRegression`**.

---

## PHẦN 2. PHƠI BÀY TOÀN BỘ CHỈ SỐ "BÁO TRÚNG vs. BÁO NHẦM" & LỖ HỔNG DỮ LIỆU CỦA DỰ ÁN MÌNH (`PBL6-Wildfire_Forecasting`)

Dưới đây là toàn bộ số liệu trích xuất trực tiếp từ tập Test độc lập của dự án mình (`reports/all_models_evaluation_summary.json` và `models/fusion/metrics_fusion_prod.json`), kèm theo **kết quả mổ xẻ mã nguồn (`ml_pipeline/05_multimodal_fusion/02_build_fusion_dataset.py` và `ml_pipeline/03_thermal_fire_detection/02_prepare_thermal_features.py`)**.

### 2.1. Bảng Toàn bộ Ma trận Nhầm lẫn (`TP`, `FP`, `TN`, `FN`) của Dự án Mình trên Phân phối Tự nhiên

| Bài toán & Mô hình (Tập Test Độc lập) | Tổng mẫu Test ($N$) | Báo trúng (`TP`) | Báo nhầm (`FP`) | An toàn đúng (`TN`) | Bỏ sót cháy (`FN`) | Tỷ lệ Báo trúng (`Recall`) | Độ chuẩn xác khi hú còi (`Precision`) | **Tỷ lệ Báo nhầm khi hú còi (`1 - Precision`)** | Tỷ lệ Báo giả trên nền âm (`FPR`) | **F1-Score** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bài toán A: Phát hiện cháy đang xảy ra** | | | | | | | | | | |
| • `03_thermal_fire_detection` (Chỉ trên các ô đã có điểm nóng FIRMS, `2025–2026`) | 24,509 | 13,197 | 1,983 | 7,988 | 1,341 | **90.78%** | **86.94%** | **13.06%** | 19.89% | **88.81%** |
| • `03_thermal_only` (Quét toàn bộ 460 ô $\times$ ngày, `2025 H2–2026`) | 230,460 | 7,349 | 1,128 | 221,109 | 874 | **89.37%** | **86.69%** | **13.31%** | 0.51% | **88.01%** |
| • `05_multimodal_fusion` **Kênh A** (Có `02a`/`02b` trong tập OOT) | 230,460 | 6,859 | 139 | 222,098 | 1,364 | **83.41%** | **98.01%** | **1.99%** | 0.063% | **90.13%** |
| • `05_multimodal_fusion` **Kênh A (Khi TẮT khói mô phỏng `02a=0, 02b=0`)** | 230,460 | 6,716 | 31 | 222,206 | 1,507 | **81.67%** | **99.54%** | **0.46%** | 0.014% | **89.73%** |
| **Bài toán B: Dự báo sớm nguy cơ cháy tương lai (24h / 48h / 72h)** | | | | | | | | | | |
| • `04_weather_risk` **Dự báo +24h** (Toàn tập `2025–2026`) | 313,720 | **10,919** | **17,423** | 274,873 | **10,505** | **50.97%** | **38.53%** | **61.47%** | 5.96% | **43.88%** |
| • `04_weather_risk` **Dự báo +48h** (Toàn tập `2025–2026`) | 313,720 | **22,426** | **34,414** | 244,139 | **12,741** | **63.77%** | **39.46%** | **60.54%** | 12.36% | **48.75%** |
| • `04_weather_risk` **Dự báo +72h** (Toàn tập `2025–2026`) | 313,720 | **32,197** | **45,881** | 221,426 | **14,216** | **69.37%** | **41.24%** | **58.76%** | 17.16% | **51.73%** |
| • `05_multimodal_fusion` **Kênh B +24h** (Có `02b` trong tập OOT `2025 H2–2026`) | 230,460 | **5,212** | **6,611** | 211,194 | **7,443** | **41.19%** | **44.08%** | **55.92%** | 3.04% | **42.59%** |
| • `05_multimodal_fusion` **Kênh B +24h (Khi TẮT khói mô phỏng `02a=0, 02b=0`)** | 230,460 | **4,645** | **5,051** | 212,754 | **8,010** | **36.71%** | **47.91%** | **52.09%** | 2.32% | **41.56%** |
| • `05_multimodal_fusion` **Kênh B +48h (Khi TẮT khói mô phỏng `02a=0, 02b=0`)** | 230,460 | **8,850** | **8,583** | 200,955 | **12,072** | **42.30%** | **50.77%** | **49.23%** | 4.10% | **46.15%** |
| • `05_multimodal_fusion` **Kênh B +72h (Khi TẮT khói mô phỏng `02a=0, 02b=0`)** | 230,460 | **12,531** | **11,010** | 191,710 | **15,209** | **45.17%** | **53.23%** | **46.77%** | 5.43% | **48.87%** |

---

### 2.2. Vạch Trần 3 Điểm Yếu Chí Mạng Trong Dự Án Của Mình (Nếu Hội Đồng Chấm Khắt Khe Mở Code Ra Xem)

#### Điểm yếu chí mạng số 1: Dữ liệu khói hàng ngày (`02a` & `02b`) trong bảng Hợp nhất `05_multimodal_fusion` có tới **99.58% là dữ liệu mô phỏng neo theo điểm nóng FIRMS (`thermal_fire_prob`, `frp_max`)**
- Mặc dù mô hình **`02a_smoke_detection` (`YOLO11s + ConvNeXt`)** được train trên `3,798` ảnh khói camera thật (`Pyronear pyro-sdis` + `Himawari-9`), nhưng chúng ta **không hề có hệ thống camera lâm nghiệp phủ 460 ô lưới suốt 1,413 ngày (`2023–2026`)**. File `data/05_multimodal_fusion/synced/smoke_10m.parquet` chỉ có đúng **`2,760` dòng (`6` ngày trong năm 2024–04/2025)**, chiếm **`0.42%`** tổng số dòng (`649,980` dòng) và **chiếm `0.00%` trong tập Test `2025 H2 – 2026`**!
- Tương tự, ở nhánh **`02b_smoke_sensor_aerosol`**:
  - Tập `smoke_detection_iot.csv` (`62,630` mẫu) thực chất là **bộ dữ liệu cảm biến khói chuẩn trong phòng thí nghiệm (Kaggle Stefanini Smoke Detection IoT dataset 1Hz)** được gán giả định vào 15 ô lưới thí điểm, không phải trạm IoT lắp thật trong rừng Việt Nam.
  - Tập khí dung vệ tinh `vietnam_satellite_aerosol_grid.parquet` chỉ có độ phân giải **theo tháng (`11,040` dòng = `460` ô $\times$ `24` tháng)**.
  - Để có cột `smoke_sensor_prob` và `smoke_visual_prob` theo từng ngày cho `649,980` dòng ở Bước 2 của nhánh 05 (`ml_pipeline/05_multimodal_fusion/02_build_fusion_dataset.py`, dòng `232–276`), code đã **tổng hợp (simulate) xác suất khói hàng ngày từ chính đầu ra của mô hình nhiệt FIRMS (`thermal_fire_prob`, `frp_max`) cộng nhiễu chuẩn Gaussian**:
    ```python
    plume_signal = 0.55 * thermal_fire_prob + 0.25 * tanh(frp_max / 25.0) + ...
    vis_base     = 0.65 * thermal_fire_prob + 0.25 * tanh(frp_max / 20.0) + ...
    ```
- **Hậu quả khi gạt bỏ toàn bộ khói mô phỏng (`smoke_visual_prob = 0`, `smoke_sensor_prob = 0`) trên tập Test (`N = 230,460`):**
  - Ở **Kênh B Dự báo +24h**: Tỷ lệ báo trúng (`Recall`) **tụt từ `41.19%` xuống còn `36.71%`** (`TP` giảm từ `5,212` xuống `4,645`, bỏ sót tới **`8,010`** mẫu cháy!).
  - Ở **Kênh B Dự báo +48h**: `Recall` **tụt từ `46.35%` xuống `42.30%`**.
  - Ở **Kênh B Dự báo +72h**: `Recall` **tụt từ `50.29%` xuống `45.17%`**.

#### Điểm yếu chí mạng số 2: Tại sao Kênh A (`Active Fire`) và Nhánh `03_thermal` đạt `ROC-AUC = 0.998` và `Precision = 98.01%` cao bất thường? — Do "Định nghĩa nhãn bán tuần hoàn" (Semi-Tautological Rule Label)
- Nếu hội đồng hỏi: *"Tại sao dự án của bạn (`hh/`) dùng 3 nguồn vệ tinh cực kỳ vất vả mà Precision chỉ đạt `21.81%`, còn Kênh A của các em đạt `Precision = 98.01%`, `ROC-AUC = 0.99847`?"*
- Câu trả lời trung thực nằm ở `ml_pipeline/03_thermal_fire_detection/02_prepare_thermal_features.py` (dòng `284–294`) và `ml_pipeline/05_multimodal_fusion/02_build_fusion_dataset.py` (dòng `344–352`):
  - Nhãn `verified_wildfire_ignition` (nhãn $Y$ của Nhánh 03) và `gt_active_wildfire` (nhãn $Y$ của Kênh A Nhánh 05) được gán bằng **công thức logic tổ hợp từ chính các cột `persistence_24h`, `unique_sensors >= 2`, `conf_mean >= 65`, `night_fire_ratio > 0`, `frp_max >= 5`, `delta_t_max >= 15`, `fuel_ratio >= 0.30`, `fwi >= 2.0`, `rain_mm < 8.0`** (cộng thêm `_future_1d_hotspots > 0` và `gfa_fire_count > 0`).
  - Trong khi đó, **toàn bộ các biến thành phần trên lại được đưa nguyên vẹn vào ma trận đặc trưng đầu vào $X$ của mô hình cây quyết định (`LightGBM / XGBoost`)**!
  - Cây quyết định chỉ việc học lại chính các ngưỡng chia (`if forest_prob >= 0.15 and rain_mm < 8.0 and thermal_fire_prob >= ...`) đã dùng để tạo nhãn $Y$. Vì vậy `ROC-AUC = 0.99847` của Kênh A thực chất phản ánh khả năng **xấp xỉ lại công thức lọc điểm nóng FIRMS**, chứ không phải kiểm chứng độc lập trên một nguồn nhãn bên ngoài tách biệt hoàn toàn với tập đặc trưng $X$!
  - Tương tự, chỉ số `ROC-AUC = 1.0000`, `F1 = 1.0000` của nhánh `02b_smoke_sensor (Satellite Aerosol)` là kết quả của việc nhãn `smoke_aerosol_label` được sinh ra từ ngưỡng của chính các cột `co_column_density / aod_550nm / uv_aerosol_index`. Một con số `1.0000` tuyệt đối trong bài toán viễn thám thực địa là dấu hiệu chắc chắn sẽ bị hội đồng chất vấn về **Label-Feature Circularity**.

#### Điểm yếu chí mạng số 3: Ở Bài toán Dự báo Tương lai Thực sự (`04_weather_risk` & `05 Kênh B` 24h/48h/72h — nơi KHÔNG có rò rỉ nhãn tuần hoàn), Tỷ lệ Báo nhầm vẫn ở mức **`52% – 61%`**
- Khi chuyển sang dự báo tương lai (`target_fire_24h / 48h / 72h`, dự đoán ngày mai hoặc 3 ngày tới có điểm cháy FIRMS mới hay không dựa trên thời tiết hôm nay), nhãn $Y_{t+1..t+3}$ hoàn toàn độc lập với đặc trưng thời điểm $t$.
- Lúc này, bức tranh thực tế của dự án mình **khớp gần như hoàn toàn với quy luật vật lý của dự án bạn (`hh/`)**:
  - Ở **`04_weather_risk` (+24h, `N = 313,720`)**:
    - Báo trúng (`TP`) = **`10,919`** | Bỏ sót (`FN`) = **`10,505`** (`Recall = 50.97%`, tức bỏ sót gần 49% số vụ cháy ngày hôm sau).
    - Báo nhầm (`FP`) = **`17,423`** trên tổng số `28,342` lần phát cảnh báo (`Precision = 38.53%`, tức **cứ 10 lần hệ thống báo động nguy cơ cháy ngày mai thì có hơn 6 lần là báo nhầm — `61.47%` False Discovery Rate**).
  - Ở **`05_multimodal_fusion` Kênh B (+24h, `N = 230,460`, ngưỡng tối ưu F1 = `0.23`)**:
    - Nhờ có Cổng Rừng `01` (`forest_prob >= 0.15`) và đặc trưng dân sinh (`population_log`, `road_dist_km`), số lần báo nhầm giảm mạnh (`Precision` tăng lên `44.08%` khi có `02b`, hoặc `47.91%` khi tắt `02b`, cao hơn gấp đôi so với mức `19.31% – 21.81%` của dự án `hh/`), **nhưng đánh đổi lại là `Recall` bị giảm xuống còn `36.71% – 41.19%`** (bỏ sót `59% – 63%` số ngày-ô có điểm cháy ở quy mô điểm đơn lẻ!).

---

## PHẦN 3. BẢNG SO SÁNH ĐỐI ĐẦU TRỰC DIỆN 1-1 & CHẤM ĐIỂM DƯỚI GÓC NHÌN HỘI ĐỒNG / THƯƠNG MẠI

### 3.1. Bảng Đối sánh 1-1 trên 6 Tiêu chí Cốt lõi

| Tiêu chí Thẩm định | Dự án của bạn (`hh/`) | Dự án của mình (`PBL6-Wildfire_Forecasting`) | Bên nào làm tốt hơn? |
|---|---|---|---|
| **1. Thiết kế nhãn & Chống rò rỉ dữ liệu (Label Design & Leakage)** | **Rất nghiêm ngặt về mặt học thuật:** Gộp 3 nguồn độc lập (`MODIS + PyroSight Sentinel-2 + Dynamic World`), tách riêng tập `Chưa rõ` (`30.5k – 91k` mẫu) để chạy PU-Learning (`SAR-PU`), không dùng công thức từ $X$ để gán nhãn $Y$. | **Tốt ở chia thời gian (`Temporal/OOT Split` 2000–2022 / 2023–2024 / 2025–2026) và Nhánh 04**, nhưng **Nhánh 02b (Sat AUC=1.0), Nhánh 03 và Kênh A Nhánh 05 bị lỗi định nghĩa nhãn bán tuần hoàn** (dùng các biến đầu vào $X$ như `frp_max`, `delta_t`, `fwi`, `rain_mm`, `fuel_ratio` trong công thức gán nhãn $Y$). | **Dự án của bạn (`hh/`) thắng** về tính khách quan khoa học của nhãn cháy thực. |
| **2. Chiều sâu Kiến trúc Mô hình (Model Architecture Depth)** | **Rộng và sâu về Spatio-Temporal DL:** Thử nghiệm hơn 10 kiến trúc SOTA (`Orion ConvLSTM`, `BCWildfire TSMixer`, `Mesogeos SimpleLSTM`, `LOAN 2D/3D CNN`, `CNN Autoencoder`, `SAR-PU`, `LibAUC SOPA`, `XGBoost IM/AIM`). | **Mạnh ở Thị giác (`01 SegFormer-B2` 9 kênh, `02a YOLO11s + ConvNeXt`) và Hiệu chỉnh xác suất (`Isotonic / Platt / Temperature Scaling`, `ECE < 0.01`)**, nhưng các nhánh bảng (`02b`, `03`, `04`, `05`) đều chỉ dùng **cây quyết định `LightGBM + XGBoost + LogisticRegression`**, thiếu đối sánh Deep Spatio-Temporal (`ConvLSTM / TSMixer`) trên chuỗi lưới. | **Hòa (Mỗi bên mạnh 1 mảng):** `hh/` mạnh hơn hẳn về Spatio-Temporal DL & PU-Learning; dự án mình mạnh hơn về Computer Vision (`SegFormer`, `YOLO11s+ConvNeXt`) & Probability Calibration (`ECE`). |
| **3. Tỷ lệ Báo trúng (`Recall`) & Báo nhầm (`Precision`) trên Phân phối Tự nhiên** | Trên 360 ngày năm 2024 tự nhiên:<br>• `LightGBM gốc`: **Recall = `52.43%`**, **Precision = `21.81%`** (**`78.19%` báo nhầm**), **F1 = `30.81%`** (`TP=2,804`, `FP=10,052`, `FN=2,544`).<br>• `Mô hình 2 tầng`: **Recall = `50.37%`**, **Precision = `19.31%`** (**`80.69%` báo nhầm**), **F1 = `27.91%`** (`TP=1,363`, `FP=5,697`, `FN=1,343`). | Trên tập Test tự nhiên `2025–2026` (Dự báo sớm +24h không rò rỉ):<br>• `04_weather_risk (24h)`: **Recall = `50.97%`**, **Precision = `38.53%`** (**`61.47%` báo nhầm**), **F1 = `43.88%`** (`TP=10,919`, `FP=17,423`, `FN=10,505`).<br>• `05_fusion Kênh B (24h, tắt khói giả lập)`: **Recall = `36.71%`**, **Precision = `47.91%`** (**`52.09%` báo nhầm**), **F1 = `41.56%`**. | **Dự án của mình (`PBL6`) thắng về Precision & F1 trên phân phối tự nhiên** (`F1 = 41.56% – 43.88%` vs `27.91% – 30.81%`, giảm gần một nửa tỷ lệ báo giả nhờ Cổng Rừng `01` và `55` đặc trưng đa nguồn). |
| **4. Kiểm chứng Thực địa tại Việt Nam (Real Vietnam Event Backtest)** | Chưa có bảng đối chứng chi tiết từng sự kiện cháy rừng lịch sử theo danh mục báo chí / Vườn Quốc gia Việt Nam và thời gian cảnh báo sớm (`Lead-Time`). | **Có bộ kiểm chứng thực địa bài bản (`229` vụ cháy thật `2000–2026`, `52` vụ OOT `2023–2026`):** Đối chiếu rõ `25` vụ báo chí/VQG (Hoàng Liên, Hồng Lĩnh, Đèo Prenn, Yok Đôn, Tràm Chim...) và `27` vụ GFA `>=150 ha`, đo cả `Exact cell` (`48%–88%`) và lân cận `3x3` (`96.15%–98.08%`, báo trước `+3.0 ngày`). | **Dự án của mình (`PBL6`) thắng tuyệt đối** về tính thuyết phục thực tiễn tại Việt Nam. |
| **5. Độ tin cậy Dữ liệu (Thật vs. Mô phỏng / Nội suy)** | Dữ liệu đầu vào bám sát 17 đặc trưng vệ tinh/khí tượng thật (`MODIS`, `Sentinel-2 PyroSight`, `Dynamic World`), không trộn biến giả lập. | Nhánh `01` (Sentinel-2), `03` (FIRMS), `04` (ERA5/MODIS NDVI/WorldPop/OSM) là **dữ liệu thật 100%**, nhưng **nhánh `02b` dùng tập IoT phòng lab gán vào 15 ô lưới** và **nhánh `05` dùng công thức mô phỏng `smoke_visual_prob` & `smoke_sensor_prob` hàng ngày từ `thermal_fire_prob` cho 99.58% số dòng**. | **Dự án của bạn (`hh/`) thắng** về tính thuần khiết của dữ liệu (không pha trộn đặc trưng khói mô phỏng vào bảng hợp nhất). |
| **6. Mức độ Sẵn sàng Thương mại & Hệ thống Phần mềm (End-to-End Engineering)** | Chủ yếu ở mức **Notebook / Script nghiên cứu thực nghiệm mô hình**, chưa có hệ thống phần mềm hoàn chỉnh. | **Hoàn chỉnh kiến trúc End-to-End SaaS:** Có FastAPI Backend, kiểm tra SHA-256 Registry, giải thích nhân quả TreeSHAP, xuất CSV/JSON, giao cắt GeoJSON hành lang lưới điện/lô rừng và giao diện Web Command Center `VNF-AI FireGuard` cho 460 ô lưới. | **Dự án của mình (`PBL6`) thắng tuyệt đối** về kỹ thuật hệ thống phần mềm và giao diện vận hành. |

---

### 3.2. Câu Trả Lời Thẳng Thắn Cho 3 Câu Hỏi Cốt Lõi Của Hội Đồng

#### Câu hỏi 1: Cái nào làm tốt hơn ở phần nào?
- **Dự án của bạn (`hh/`) là một công trình Nghiên cứu Học thuật (Academic ML Research) sâu sắc hơn ở phần Lõi Mô hình & Nhãn:** Họ dám đối mặt trực diện với bài toán nhãn nhiễu/khuyết bằng cách kết hợp `MODIS + PyroSight + Dynamic World`, tách riêng nhãn `Chưa rõ` để dùng **PU-Learning (`SAR-PU`)**, và dày công cài đặt hơn 10 kiến trúc Deep Learning không-thời gian (`ConvLSTM`, `TSMixer`, `3D CNN`).
- **Dự án của mình (`PBL6-Wildfire_Forecasting`) là một Hệ thống Kỹ thuật & Sản phẩm Ứng dụng (Applied Engineering & Decision Support System) hoàn chỉnh hơn và có Feature Engineering thực용 tốt hơn:** Nhờ tích hợp Cổng lọc Vật liệu cháy Rừng `01` (`SegFormer-B2`), `NDVI/EVI`, `ONI`, `WorldPop` và khoảng cách đường giao thông `OSM`, trên phân phối tự nhiên không cân bằng giả tạo, mô hình dự báo thời tiết `04_weather_risk` của chúng ta đạt **`F1 = 43.88%` (`Precision = 38.53%`, `Recall = 50.97%`)**, vượt xa mức **`F1 = 27.91% – 30.81%` (`Precision = 19.31% – 21.81%`)** của dự án bạn. Đồng thời chúng ta có kiểm chứng trên 52 vụ cháy báo chí/VQG Việt Nam và hệ thống Web/API chạy thật.

#### Câu hỏi 2: Tại sao CẢ HAI dự án hiện tại đều CHƯA đạt chuẩn thương mại nếu mang đi bán cho Cục Kiểm lâm?
Nếu mang cả hai hệ thống này đi triển khai thực tế tại Cục Kiểm lâm Việt Nam ngày mai, cả hai sẽ bị từ chối nghiệm thu vì **3 lý do thực tế**:
1. **Tỷ lệ báo động giả (`False Alarm / False Discovery Rate`) ở kênh dự báo sớm vẫn quá cao (`52% – 61%` ở dự án mình và `78% – 81%` ở dự án bạn):**
   - Trong vận hành thực tế, mỗi lần hệ thống phát lệnh `WARNING / CRITICAL`, Hạt Kiểm lâm phải điều động cán bộ đi tuần tra thực địa. Nếu **cứ 10 lần điều quân đi tuần thì 5 đến 8 lần không có cháy**, chỉ sau 2 tuần lực lượng kiểm lâm sẽ rơi vào trạng thái **"Mệt mỏi vì báo động giả" (Alarm Fatigue)** và tắt còi cảnh báo.
2. **Độ phân giải ô lưới `0.25° × 0.25°` (~`27.5 km × 27.5 km` $\approx$ `750 km²` mỗi ô) quá thô để chỉ huy chữa cháy chiến thuật:**
   - Một ô lưới `0.25°` rộng bằng cả một huyện miền núi (ví dụ toàn bộ huyện Sa Pa hoặc huyện Hương Sơn). Báo động *"Ngày mai ô `VN_025_1925_10575` có nguy cơ cháy 45%"* chỉ có giá trị **cảnh báo cấp độ trực ban vĩ mô (cấp Tỉnh/Huyện)**, hoàn toàn chưa chỉ ra được **tiểu khu rừng nào, sườn đồi nào (100m – 500m)** sẽ bùng phát cháy để bố trí lực lượng.
3. **Bất khả thi về mặt vật lý của bài toán "Dự báo thời điểm khởi phát cháy (`Ignition Prediction`) chỉ từ Thời tiết":**
   - Tại Việt Nam, hơn **90% vụ cháy rừng xuất phát từ tác nhân con người** (đốt nương làm rẫy, đốt thực bì, xử lý rơm rạ ven rừng, du khách bất cẩn), chứ không phải do sét đánh tự nhiên như ở Canada hay Úc. Thời tiết khô hạn (`FWI`, `FFMC`, `VPD`) chỉ quyết định **"Điều kiện cần để rừng dễ bắt lửa (Flammability / Susceptibility)"**, không thể biết chính xác **"Hôm nào người dân châm lửa đốt nương (Human Ignition Trigger)"**. Khi ép mô hình dự báo nhãn nhị phân *"Ngày mai có cháy hay không"*, mọi ngày nắng nóng khô hạn mà người dân không châm lửa đều bị tính là **Báo nhầm (`FP`)**!

#### Câu hỏi 3: Cần sửa đúng 3 nút thắt kỹ thuật nào để vượt qua phản biện khó tính nhất của hội đồng?
Để biến dự án `PBL6-Wildfire_Forecasting` thành một báo cáo không thể bị bắt bẻ trước hội đồng thẩm định khó tính nhất:

1. **Nút thắt 1 — Cắt bỏ ngay lập tức "Đặc trưng khói mô phỏng" và "Nhãn bán tuần hoàn" trong báo cáo & mô hình Hợp nhất (`05_multimodal_fusion`):**
   - **Hành động:** Trong bảng `fusion_oot_dataset_2023_2026.parquet`, **tuyệt đối không dùng công thức lấy `0.55 * thermal_fire_prob` để giả lập `smoke_sensor_prob` và `smoke_visual_prob` hàng ngày**. Hãy công bố minh bạch trong báo cáo luận văn/hội đồng:
     - Nhánh `02a` (Camera Khói) và `02b` (Trạm IoT) là **2 mô-đun xác thực cục bộ theo sự kiện (On-Demand / Pilot Edge Verification Modules)** chỉ kích hoạt tại các trạm/camera có dữ liệu thật.
     - Trên lưới toàn quốc 460 ô, mô hình hợp nhất chỉ sử dụng **100% dữ liệu vệ tinh & khí tượng thật (`01 SegFormer Forest + 02b Monthly Sentinel-5P/MODIS Aerosol thật + 03 FIRMS Thermal + 04 ERA5/GFS/NDVI/WorldPop/OSM`)**.
   - Đồng thời, định nghĩa nhãn kiểm thử độc lập của Kênh A dựa hoàn toàn trên **Global Fire Atlas (`gfa_fire_count > 0`) + Danh mục 52 vụ cháy báo chí/VQG thực tế**, tách biệt 100% khỏi công thức ngưỡng của các biến đầu vào $X$.
2. **Nút thắt 2 — Học hỏi trực tiếp từ dự án của bạn (`hh/`): Tách vùng nhãn "Chưa rõ (Uncertain / Cloud-Obscured)" và bổ sung 1 baseline Deep Spatio-Temporal (`ConvLSTM` hoặc `TSMixer`):**
   - **Hành động:** Thay vì gán tất cả các ngày mây mù hoặc điểm nóng FIRMS đơn lẻ độ tin cậy thấp thành `Nhãn 0` (gây nhiễu mẫu âm), hãy áp dụng kỹ thuật lọc mẫu âm `Uncertain` (hoặc `SAR-PU` / `Focal Loss` với trọng số mẫu không chắc chắn) giống như cách dự án `hh/` đã làm ở `hh (1).png`. Điều này giải thích thuyết phục tại sao nhiều điểm `FP` thực chất là vùng nguy cơ cực cao hoặc điểm cháy bị mây che khuất vệ tinh quang học.
3. **Nút thắt 3 — Định nghĩa lại Đầu ra Thương mại theo "Chỉ số Nguy cơ Bắt lửa Phân tầng (Calibrated Flammability Index + Top-K Operational Quota)" thay vì phân loại nhị phân cứng:**
   - **Hành động:** Giải thích rõ với hội đồng rằng đối với Cục Kiểm lâm (tương tự hệ thống **EFFIS của Châu Âu** và **CWFIS của Canada**), dự báo `24h–72h` là **Dự báo Độ nhạy cảm Cháy rừng (`Fire Danger / Susceptibility Rating` từ Cấp I đến Cấp V)** chứ không phải bói toán hành vi đốt nương của con người.
   - Chấm điểm bổ sung theo chỉ số vận hành thực tế: **`Recall@Top-K` (ví dụ Top 10 hoặc Top 20 ô lưới nguy cơ cao nhất mỗi ngày bắt được bao nhiêu % số vụ cháy thật trong vùng lân cận `3x3`)** — nơi hệ thống của chúng ta đã chứng minh bắt trúng **`98.08%` (`51/52` vụ cháy rừng lớn tại Việt Nam giai đoạn `2023–2026`) trước `3.0 ngày`**.
