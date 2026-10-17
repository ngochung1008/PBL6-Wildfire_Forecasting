# KHẢO SÁT NGHIÊN CỨU KHOA HỌC: DỰ BÁO CHÁY RỪNG BẰNG HỌC MÁY & VIỄN THÁM
## Scientific Literature Survey & Methodology Formulation for Wildfire Forecasting

---

### 1. Giới thiệu & Định nghĩa Bài toán
Dự báo nguy cơ và điểm cháy rừng (Wildfire Occurrence & Susceptibility Forecasting) là bài toán cốt lõi trong khoa học môi trường và quản lý thảm họa. 

Dữ liệu viễn thám từ các cảm biến nhiệt vệ tinh NASA FIRMS (VIIRS và MODIS) cung cấp tập hợp các điểm phát hiện cháy thực tế (Active Fire Hotspots) đóng vai trò là **nhãn dương (Positive instances: $y = 1$)**. Tuy nhiên, để huấn luyện một mô hình học máy phân loại nguy cơ hoặc ước lượng xác suất cháy $P(\text{Fire} = 1 \mid \mathbf{x})$, bài toán cần được mô hình hóa theo dạng **Phân loại Không-Thời Gian Nhị phân (Spatio-Temporal Binary Classification)** hoặc **Ước lượng Nguy cơ (Hazard Probability Estimation)**.

$$\hat{y} = P(Y=1 \mid \mathbf{x}_{\text{spatial}}, \mathbf{x}_{\text{temporal}}, \mathbf{x}_{\text{meteo}}, \mathbf{x}_{\text{physics}})$$

Trong đó:
* $\mathbf{x}_{\text{spatial}}$: Tọa độ địa lý (Latitude, Longitude), vùng sinh thái/rừng, cự ly hành chính.
* $\mathbf{x}_{\text{temporal}}$: Yếu tố mùa vụ, ngày trong năm được mã hóa tuần hoàn ($sin(2\pi \cdot \text{DOY}/365)$, $cos(2\pi \cdot \text{DOY}/365)$).
* $\mathbf{x}_{\text{meteo}}$: Thông số khí tượng tái phân tích ECMWF ERA5 (Nhiệt độ $T_{2m}$, Độ ẩm tương đối $RH$, Tốc độ gió $U_{10m}$, Lượng mưa tích lũy $TP$, Áp suất khí quyển $P_{sfc}$, Thâm hụt áp suất hơi nước $VPD$).
* $\mathbf{x}_{\text{physics}}$: Hệ thống Chỉ số Thời tiết Cháy rừng Canada (Canadian FWI: FFMC, DMC, DC, ISI, BUI, FWI) và Cấp dự báo cháy rừng Việt Nam (Cục Kiểm Lâm cấp I - V).

---

### 2. Tổng hợp các Công trình Khoa học Tiêu biểu (Literature Review)

#### Bài báo 1: Khảo sát Tổng quan Quốc tế về AI trong Khoa học Cháy rừng
* **Tác giả & Năm:** *Piyush Jain, Sean C. P. Coogan, Sriram Ganapathi Subramanian, et al. (2020)*
* **Tạp chí:** *Environmental Reviews* (Canadian Science Publishing)
* **Tiêu đề:** *"A review of machine learning applications in wildfire science and management"*
* **Đóng góp chính:**
  * Khảo sát hơn 300 công trình quốc tế áp dụng Machine Learning trong dự báo cháy rừng.
  * Chỉ ra rằng các mô hình **Gradient Boosted Decision Trees (LightGBM, XGBoost, CatBoost)** và **Random Forest** vượt trội hơn mạng nơ-ron sâu truyền thống đối với dữ liệu dạng bảng (tabular) kết hợp không gian - thời gian, do khả năng kháng nhiễu và xử lý tốt các biến số phi tuyến tính có phân phối lệch (skewed features).
  * Khẳng định vai trò của việc kết hợp các chỉ số vật lý cháy (như Canadian FWI) vào vector đặc trưng để tăng tính giải thích được (explainability).

#### Bài báo 2: Xây dựng Tập dữ liệu và Thuật toán Dự đoán Cháy rừng
* **Tác giả & Năm:** *Youssef O. Sayad, Hajar Mousannif, & Hassan Al Moatassime (2019)*
* **Tạp chí:** *Fire Safety Journal* (Elsevier)
* **Tiêu đề:** *"Predictive modeling of wildfires: A new dataset and machine learning approach"*
* **Đóng góp chính:**
  * Đề xuất phương pháp luận **Sinh mẫu âm (Pseudo-Absence Generation)**: do vệ tinh chỉ ghi nhận điểm có cháy ($y=1$), việc chọn ngẫu nhiên có kiểm soát các tọa độ và thời điểm không xảy ra cháy ($y=0$) theo tỷ lệ $1:1$ hoặc $1:2$ là bắt buộc để tránh thiên lệch nhãn.
  * Đánh giá mô hình bằng **ROC-AUC** và **PR-AUC (Precision-Recall AUC)** thay vì Accuracy thông thường, vì dữ liệu cháy có tính mất cân bằng tự nhiên.

#### Bài báo 3: Phân vùng Nguy cơ Cháy rừng bằng Học máy
* **Tác giả & Năm:** *Marj Tonini, Michele D'Andrea, Gianni Biondi, et al. (2020)*
* **Tạp chí:** *Geosciences* (MDPI)
* **Tiêu đề:** *"A machine learning-based approach for wildfire susceptibility mapping"*
* **Đóng góp chính:**
  * Khẳng định tầm quan trọng của việc ngăn ngừa hiện tượng **Rò rỉ dữ liệu Không-Thời gian (Spatial & Temporal Data Leakage)**: Việc chia ngẫu nhiên K-Fold dẫn đến dữ liệu quá khứ "nhìn thấy" tương lai và các điểm lân cận nhau xuất hiện ở cả train và test.
  * Giải pháp chuẩn mực: Sử dụng **Phân chia theo dòng thời gian (Temporal Split)** (ví dụ: Train trên các năm trước, Validate trên năm trung gian, Test độc lập trên các năm gần nhất).

#### Bài báo 4: Hệ thống Chỉ số Khí tượng Cháy rừng Canada (Canadian FWI)
* **Tác giả & Năm:** *C. E. Van Wagner (1987)*
* **Tổ chức:** *Canadian Forestry Service, Forestry Technical Report 35*
* **Tiêu đề:** *"Development and structure of the Canadian Forest Fire Weather Index System"*
* **Đóng góp chính:**
  * Mô hình bán thực nghiệm chuẩn hóa quốc tế gồm 6 cấu phần:
    1. **FFMC (Fine Fuel Moisture Code):** Đo độ ẩm lớp mùn bã thực vật mặt đất mỏng (phản ứng nhanh trong 1 ngày).
    2. **DMC (Duff Moisture Code):** Độ ẩm lớp hữu cơ tầng trung (chu kỳ phân rã 12 ngày).
    3. **DC (Drought Code):** Chỉ số hạn hán tầng sâu (chu kỳ tích lũy 52 ngày).
    4. **ISI (Initial Spread Index):** Tốc độ lan truyền đám cháy ban đầu, kết hợp FFMC và tốc độ gió.
    5. **BUI (Build Up Index):** Tổng lượng nhiên liệu sẵn sàng bắt cháy, kết hợp DMC và DC.
    6. **FWI (Fire Weather Index):** Cường độ phát tán năng lượng cực đại của đám cháy.

---

### 3. Thiết kế Quy trình Mô hình Hóa (Modeling Pipeline Design)

Quy trình chuẩn hóa 6 bước được xây dựng trong dự án:

```mermaid
flowchart TD
    A["Raw FIRMS Hotspots (583,409 điểm)"] --> B["1. Làm sạch & Chuẩn hóa Không Gian (Cleaner)"]
    C["ERA5 Reanalysis (T2m, RH, Wind, Rain)"] --> D["2. Trích xuất Khí tượng & Vật lý FWI"]
    B --> E["3. Sinh Mẫu Âm (Pseudo-Absence Sampler, Ratio 1:1)"]
    D --> E
    E --> F["4. Phân chia Thời gian (Train: 2018-2022 | Val: 2023 | Test: 2024-2025)"]
    F --> G["5. Trực quan hóa Trước & Sau Xử lý (Distributions, Imbalance, Correlations)"]
    G --> H["6. Huấn luyện Mô hình Đa Tầng"]
    H --> I["Baseline: Logistic Regression & Random Forest"]
    H --> J["SOTA Tree Ensembles: LightGBM & XGBoost"]
    H --> K["Deep Learning: PyTorch Residual-MLP"]
    I --> L["7. Đánh giá Độc lập trên Test Set (ROC-AUC, PR-AUC, F1, SHAP)"]
    J --> L
    K --> L
```

### 4. Bảng Tiêu chí Đánh giá Mô hình (Benchmark Metrics)
1. **ROC-AUC (Receiver Operating Characteristic):** Đo khả năng phân biệt giữa điểm cháy và không cháy trên mọi ngưỡng xác suất.
2. **PR-AUC (Precision-Recall Curve / Average Precision):** Thước đo quyết định khi phát hiện sự kiện nguy cơ cao.
3. **F1-Score (Macro & Binary):** Trung hòa giữa sai số loại I (báo động giả) và sai số loại II (bỏ sót cháy).
4. **Brier Score:** Đo mức độ hiệu chuẩn (calibration) của xác suất dự báo so với thực tế ($0 \le \text{Brier} \le 1$, càng nhỏ càng tốt).
5. **SHAP (SHapley Additive exPlanations):** Giải thích mức độ đóng góp định lượng của từng yếu tố khí quyển, địa lý và độ ẩm mùn bã đối với từng quyết định dự báo cháy.
