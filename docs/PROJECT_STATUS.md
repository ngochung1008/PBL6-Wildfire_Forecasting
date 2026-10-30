# BÁO CÁO TOÀN DIỆN HIỆN TRẠNG DỰ ÁN & CHIẾN LƯỢC DỮ LIỆU
## DỰ ÁN: WILDFIRE FORECASTING (DỰ BÁO CHÁY RỪNG TẠI VIỆT NAM)
**Tác giả:** Senior AI Engineer & MLOps Architect  
**Thời điểm đánh giá:** 30/10/2026  
**Kho mã nguồn:** `d:/pbl6/Wildfire_Forecasting`  
**Phiên bản tài liệu:** v1.0-STABLE  

---

## MỤC LỤC
1. [Audit Git History & Đánh Giá Tiến Độ Thực Tế](#1-audit-git-history--đánh-giá-tiến-độ-thực-tế)
2. [Quét Cấu Trúc Thư Mục & Code Quality Flaws](#2-quét-cấu-trúc-thư-mục--code-quality-flaws)
3. [Kiểm Tra Hiện Trạng Dữ Liệu Nội Bộ (Storage Audit)](#3-kiểm-tra-hiện-trạng-dữ-liệu-nội-bộ-storage-audit)
4. [Chiến Lược Nguồn Dữ Liệu Chuẩn Quốc Tế Cho Việt Nam (2018 - Nay)](#4-chiến-lược-nguồn-dữ-liệu-chuẩn-quốc-tế-cho-việt-nam-2018---nay)
5. [Chiến Lược Gán Nhãn & Lấy Mẫu Không-Thời Gian (Labeling & Sampling)](#5-chiến-lược-gán-nhãn--lấy-mẫu-không-thời-gian-labeling--sampling)
6. [Kế Hoạch Tái Cấu Trúc Mã Nguồn (Clean Architecture Roadmap)](#6-kế-hoạch-tái-cấu-trúc-mã-nguồn-clean-architecture-roadmap)
7. [Checklist Các Đầu Việc Tiếp Theo Ưu Tiên (Actionable Next Steps)](#7-checklist-các-đầu-việc-tiếp-theo-ưu-tiên-actionable-next-steps)

---

## 1. AUDIT GIT HISTORY & ĐÁNH GIÁ TIẾN ĐỘ THỰC TẾ

### 1.1. Lịch sử Commit (`git log --stat`)
Repository hiện tại có 3 commits chính:

| Commit Hash | Tác giả | Thời gian | Nội dung tóm tắt & Khối lượng thay đổi |
|---|---|---|---|
| `7567993` | `ngochung1008` | 17/10/2026 10:48 | **Feat: [PBL6] Initial commit**: Khởi tạo 63 tệp (5,936 LOC). Dựng khung module `src/`, các CLI apps (`run_crawl`, `run_prepare_dataset`, `run_train`, `run_visualize`), WebGIS Windy viewer và các baseline models. |
| `c702419` | `incognito-tab` | 30/10/2026 15:32 | **new data**: Thêm 76 tệp (4,175 LOC). Tạo nhánh thử nghiệm 10 ngày `dataset_preview_10days_2026-10-30/`, tài liệu thiết kế mới `wildfire-implementation-plan.md`, OCR bài báo khoa học 21 trang tại Tây Bắc VN vào `tmp/pdfs/`. |
| `bd32458` | `incognito-tab` | 30/10/2026 15:45 | **fix not point in forest**: Vá lỗi logic lọc điểm cháy nằm ngoài vùng rừng trong ứng dụng preview Web Leaflet. |

Ngoài ra, working directory đang có **13 tệp bị modified** và **9 tệp/thư mục untracked** (chưa commit):
- `modified`: `settings.py`, `feature_pipeline.py`, `spatio_temporal_splitter.py`, `windy_satellite_map.py`, `geo_spatial.py`...
- `untracked`: `inspect_dataset.py`, `scripts/download_provinces_63.py`, `src/analytics/daily_forecast_pipeline.py`, `src/platforms/modal_cloud/modal_nwp_pipeline.py`, `storage/DATASET_CATALOG.md`...

---

### 1.2. Tổng hợp Tiến độ: Đồng Đội Đã Làm Được Gì & Đang Dừng Ở Đâu?

#### A. Những gì đồng đội đã làm được:
1. **Thu thập dữ liệu vệ tinh lịch sử:** Đã có kho điểm nhiệt NASA FIRMS (2015–2025) gồm 22 file CSV (~880k dòng), lọc ranh giới Việt Nam còn 583,409 điểm trong `vietnam_wildfire_cleaned_all.csv`.
2. **Kế thừa dữ liệu khí tượng NetCDF:** Đã mang 72 tệp NetCDF (1.46 GB) từ đề tài cũ `Rainfall_Nowcasting` về `storage/raw/meteorology/ecmwf_era5/` (chuỗi giờ lưới 81x81 giai đoạn 2023–2025).
3. **Xây dựng khung mô hình Baseline & SOTA:** Đã triển khai và lưu trọng số cho 5 mô hình: Logistic Regression, Random Forest, XGBoost, LightGBM, và PyTorch Residual-MLP trong `storage/checkpoints/models/`.
4. **Trực quan hóa & WebGIS:** Đã xây dựng giao diện HTML WebGIS Windy hiển thị bản đồ nhiệt độ, trường gió vector và cảnh báo cấp cháy Cục Kiểm Lâm.
5. **Định hướng lại sản phẩm suy luận thời gian thực (Operational Inference):** Thành viên `incognito-tab` đã phát hiện tính bất khả thi khi dùng ERA5 cho phục vụ thời gian thực (do ERA5 có độ trễ 5 ngày - 2 tháng), từ đó đề xuất dùng NOAA GFS 0.25° run 00 UTC kết hợp ESA WorldCover 2021 trong `wildfire-implementation-plan.md`.

#### B. Đồng đội đang dừng ở bước nào trong quy trình MLOps?
- **Đang dừng ở giai đoạn Tiền xử lý & Căn chỉnh dữ liệu (Data Preprocessing & Spatio-Temporal Alignment).**
- **Điểm nghẽn cốt tử:** Mô hình đã được dựng và chạy thử, nhưng **ROC-AUC và PR-AUC của TẤT CẢ mô hình chỉ đạt xấp xỉ ~0.50** (tương đương đoán ngẫu nhiên). Nguyên nhân do dữ liệu ghép nối giữa FIRMS và ERA5 bị xáo trộn ngẫu nhiên (`rng.choice`), làm mất tính tương quan nhân quả giữa điều kiện khí hậu và cháy rừng.

---

## 2. QUÉT CẤU TRÚC THƯ MỤC & CODE QUALITY FLAWS

### 2.1. Cây thư mục hiện tại
```text
Wildfire_Forecasting/
├── .vscode/                               # Cấu hình IDE
├── apps/                                  # Entrypoints ứng dụng
│   ├── cli/                               # run_crawl.py, run_prepare_dataset.py, run_train.py, run_visualize.py
│   └── web/                               # view_app.py
├── dataset_preview_10days_2026-10-30/     # Thư mục độc lập dựng web Leaflet test 10 ngày (cần dọn/hợp nhất)
│   ├── processed/                         # boundary.json, firms.json, forests.json, gfs.json, worldcover.json
│   ├── download_data.py                   # Script crawl GFS & WorldCover độc lập
│   └── index.html, app.js                 # UI Leaflet
├── docs/                                  # Tài liệu báo cáo
│   ├── WILDFIRE_DATASET_REPORT.md
│   └── dataset-source-verification-2026-10-30.json
├── scripts/                               # download_provinces_63.py
├── src/                                   # Source code lõi (Bị trùng lặp logic nghiêm trọng)
│   ├── analytics/                         # physics_fwi (FWIEngine), preprocessing, daily_forecast_pipeline.py
│   ├── core/                              # config (settings.py), utils (checkpoint_manager, geo_spatial)
│   ├── crawlers/                          # firms_crawler.py, scheduled_updater.py (Trùng với src/ingestion)
│   ├── features/                          # fwi_calculator.py (Trùng với src/analytics/physics_fwi)
│   ├── ingestion/                         # firms/firms_crawler.py, schedulers/scheduled_updater.py
│   ├── modeling/                          # architectures, datasets, evaluation, training, visualization
│   ├── platforms/                         # local_server, modal_cloud (modal_pipeline, modal_train, modal_nwp)
│   ├── presentation/                      # static_eda, webgis_windy
│   ├── utils/                             # geo_utils.py (Trùng với src/core/utils/geo_spatial.py)
│   └── visualization/                     # fire_visualizer.py (Trùng với presentation/static_eda)
├── storage/                               # Data Lake tập trung (1.6 GB)
│   ├── checkpoints/                       # Trọng số model & trạng thái crawler
│   ├── exports/                           # Biểu đồ EDA, ảnh 300 DPI, Windy WebGIS HTML
│   ├── processed/                         # vietnam_wildfire_cleaned_all.csv (75MB), splits/
│   └── raw/                               # firms/, meteorology/ecmwf_era5/ (72 file .nc), spatial_gis/
├── tests/                                 # Unit test & Integration test
├── tmp/                                   # TỆP RÁC: Chứa 21 ảnh PNG + 21 tệp TXT OCR bài báo khoa học
├── inspect_dataset.py                     # Script phân tích dữ liệu untracked
├── wildfire-implementation-plan.md        # Bản kế hoạch thay thế GFS
└── Wildfire_Forecasting_Colab_Walkthrough.ipynb # Notebook Colab thử nghiệm
```

---

### 2.2. Các điểm lỗi & Xung đột kiến trúc nghiêm trọng (Critical Code Flaws)

#### ⚠️ FLAW 1: Ghép nối dữ liệu giả tạo (Fake Spatio-Temporal Alignment)
- Tại file `src/platforms/modal_cloud/modal_nwp_pipeline.py` (dòng 411–418):
  ```python
  # Gán 100% dữ liệu quan trắc thật từ ERA5
  combined_df["t2m_celsius_ecmwf"] = rng.choice(real_t2m, size=n)
  combined_df["u10_wind_ecmwf"] = rng.choice(real_u10, size=n)
  combined_df["v10_wind_ecmwf"] = rng.choice(real_v10, size=n)
  combined_df["msl_pressure_hpa"] = rng.choice(real_msl, size=n)
  combined_df["tp_precip_mm"] = np.clip(rng.choice(real_tp, size=n), 0.0, 120.0)
  ```
  **Hậu quả:** Giá trị nhiệt độ, độ ẩm, gió thật trong ERA5 bị xáo trộn ngẫu nhiên vào các điểm cháy bất kể thời gian và tọa độ thực tế. Mô hình học trên dữ liệu nhiễu hoàn toàn $\rightarrow$ **ROC-AUC = 0.505, PR-AUC = 0.513** (Random Guessing).

#### ⚠️ FLAW 2: Trùng lặp mã nguồn diện rộng (Code Duplication)
1. **Thu thập dữ liệu FIRMS:** `src/crawlers/firms_crawler.py` (334 dòng) song song với `src/ingestion/firms/firms_crawler.py` (170 dòng). Cả hai đều có logic crawl tương đương nhưng một bên tự viết checkpoint, một bên dùng `CheckpointManager`.
2. **Tính toán chỉ số FWI:** `src/features/fwi_calculator.py` (chứa `FWICalculator`) trùng lặp với `src/analytics/physics_fwi/fwi_engine.py` (chứa `FWIEngine`). Các công thức FFMC, ISI, FWI giống hệt nhau.
3. **Xử lý GIS & Ranh giới:** `src/core/utils/geo_spatial.py` (tiếng Việt) trùng lặp với `src/utils/geo_utils.py` (tiếng Anh). Cả hai cùng định nghĩa Bounding Box và spatial join gán tỉnh.
4. **Trực quan hóa:** Phân mảnh tại 4 nơi: `src/visualization/fire_visualizer.py`, `src/presentation/static_eda/static_plots.py`, `src/modeling/visualization/modeling_eda.py`, và `src/presentation/webgis_windy/windy_satellite_map.py`.

#### ⚠️ FLAW 3: Phân mảnh dự án (Project Fragmentation)
- Thành viên thứ hai tạo một folder hoàn toàn tách biệt: `dataset_preview_10days_2026-10-30/`. Thư mục này có `.env.example`, `requirements.txt`, script tải dữ liệu riêng (`download_data.py`), không kết nối với bất kỳ class nào trong `src/`.

#### ⚠️ FLAW 4: Thư mục rác & Hardcoded Paths còn sót
- Thư mục `tmp/pdfs/`: Chứa 42 file ảnh PNG và TXT chụp scan bài báo khoa học 21 trang (chiếm dung lượng, không thuộc code sản phẩm).
- File `src/core/config/settings.py` vẫn còn fallback đường dẫn cứng máy cá nhân:
  ```python
  EXISTING_ERA5_PATH = ERA5_DATA_DIR if ERA5_DATA_DIR.exists() else Path("d:/pbl6/Rainfall_Nowcasting/ERA5/era5_data")
  ```

---

## 3. KIỂM TRA HIỆN TRẠNG DỮ LIỆU NỘI BỘ (STORAGE AUDIT)

Kết quả quét tự động toàn bộ 1.6 GB kho dữ liệu `storage/`:

| Tầng Dữ Liệu | Thư Mục / Tệp | Quy Mô | Định Dạng | Mô Tả Kỹ Thuật & Giới Hạn Hiện Tại |
|---|---|---|:---:|---|
| **Raw FIRMS** | `storage/raw/firms/` | 22 files (66.5 MB) | `.csv` | 11 năm (2015-2025) gồm MODIS (1km) và VIIRS S-NPP (375m). Đã có 880k điểm. **Chưa có VIIRS NOAA-20** (VJ114IMGTDL). |
| **Raw Climate** | `storage/raw/meteorology/ecmwf_era5/` | 72 files (1.46 GB) | `.nc` | Lưới 81x81 ($0.25^\circ$), chuỗi theo giờ các năm 2023–2025 ($u_{10}, v_{10}, t_{2m}, msl, tp$). Thiếu độ ẩm đất (Soil moisture) và bốc thoát hơi nước. |
| **GIS Ranh Giới** | `storage/raw/spatial_gis/` | 3 files (7.7 MB) | `.geojson` | Gồm `ne_countries.geojson`, `vietnam_provinces.geojson` (34 tỉnh cũ) và `vietnam_provinces_63.geojson` (63 tỉnh thành đầy đủ tọa độ tâm). |
| **Processed Fire** | `storage/processed/vietnam_wildfire_cleaned_all.csv` | 583,409 dòng (75.5 MB) | `.csv` | Dữ liệu điểm cháy 2018–2025 đã lọc theo BBOX Việt Nam, chuẩn hóa thời gian và gán tên tỉnh. **Chất lượng tốt, có thể dùng làm Ground Truth.** |
| **Processed Train** | `storage/processed/vietnam_wildfire_100pct_real_ecmwf_gfs_dataset.csv` | 30,000 dòng (5.1 MB) | `.csv` | Tập mẫu nhị phân 1:1. **BỊ LỖI:** Cột thời tiết bị ghép ngẫu nhiên không đúng ngày/giờ. |
| **Splits Train/Val/Test** | `storage/processed/splits/` | 30,000 dòng (10.8 MB) | `.csv` | Train (21k), Val (4.5k), Test (4.5k). Tạo ra từ file lỗi ở trên nên mô hình huấn luyện không đạt kết quả. |

---

## 4. CHIẾN LƯỢC NGUỒN DỮ LIỆU CHUẨN QUỐC TẾ CHO VIỆT NAM (2018 - NAY)

Để xây dựng hệ thống dự báo cháy rừng Spatio-Temporal đa phương thức đạt chuẩn quốc tế (đáp ứng cả bài toán nghiên cứu khoa học lẫn triển khai vận hành thực tế), hệ thống dữ liệu phải được phân tách thành 3 nhóm:

```mermaid
flowchart TD
    subgraph S1["1. GROUND TRUTH (TARGET Y)"]
        F1["NASA FIRMS VIIRS 375m<br/>(S-NPP & NOAA-20)"]
        F2["Lọc LULC Mask<br/>(Chỉ giữ vùng thảm thực vật)"]
        F1 --> F2
    end

    subgraph S2["2. DYNAMIC WEATHER (X_dynamic)"]
        W1["ERA5 / ERA5-Land (Historical)"]
        W2["NOAA GFS 0.25° (Operational Forecast)"]
        W3["Biến: T2m, RH, Wind Speed/Dir, Rain 24h, Soil Moisture, VPD"]
        W1 --> W3
        W2 --> W3
    end

    subgraph S3["3. STATIC & VEGETATION (X_static)"]
        T1["SRTM DEM 30m<br/>(Elevation, Slope, Aspect)"]
        T2["ESA WorldCover 10m / ESRI LULC<br/>(% Rừng, % Đô thị, % Mặt nước)"]
        T3["MODIS/Sentinel-2 16-day NDVI/EVI<br/>(Độ khô hạn sinh khối)"]
    end

    S1 --> M["SPATIO-TEMPORAL GRID ALIGNMENT<br/>(0.05° x 0.05° hoặc 0.25° x 0.25° theo ngày)"]
    S2 --> M
    S3 --> M
    M --> OUT["ML & Deep Learning Models<br/>(XGBoost, LightGBM, ConvLSTM, ST-GNN)"]
```

### 4.1. Ground Truth / Nhãn cháy (Target $Y$)
- **Nguồn chuẩn:** NASA FIRMS VIIRS 375m (Active Fire Products):
  - **Suomi-NPP (`VNP14IMGTDL`)** và **NOAA-20 / JPSS-1 (`VJ114IMGTDL`)**.
  - **Tại sao ưu tiên VIIRS 375m thay vì MODIS 1km?** MODIS có độ phân giải $1\text{km} \times 1\text{km}$ quá thô, thường bỏ lọt các đám cháy thực bì, cháy ngún dưới tán rừng nhiệt đới Việt Nam. VIIRS 375m nhạy hơn gấp 3 lần ở phát hiện điểm nhiệt nhỏ và ranh giới cháy chi tiết.
- **Bounding Box chuẩn Việt Nam:**
  - Latitude: $8.18^\circ\text{N} \to 23.39^\circ\text{N}$
  - Longitude: $102.14^\circ\text{E} \to 109.46^\circ\text{E}$
- **Cách thu thập:**
  - *Lịch sử (>= 2018):* Tải Bulk Country Archive định dạng CSV trực tiếp từ NASA Earthdata.
  - *Thời gian thực (Operational):* Gọi FIRMS Area API với `MAP_KEY` miễn phí (tần suất cập nhật 3 giờ/lần).

### 4.2. Đặc trưng khí quyển & Khí tượng (Dynamic Features)
Phải phân định rõ hai mục đích để tránh sai lệch dữ liệu (Train-Test Skew / Data Leakage):
1. **Huấn luyện Lịch sử & Nghiên cứu Khoa học (Offline Training):**
   - **ERA5-Land (ECMWF)**: Độ phân giải không gian $9\text{km}$ ($0.1^\circ$), độ phân giải thời gian theo giờ.
   - **Các biến cốt lõi:**
     - Nhiệt độ không khí 2m ($T_{2m}$, $^\circ\text{C}$) $\to$ Tính giá trị Max, Mean trong ngày.
     - Điểm sương $D_{2m}$ & Độ ẩm tương đối ($RH$, $\%$) $\to$ Tính giá trị Min, Mean trong ngày.
     - Thành phần gió 10m ($u_{10}, v_{10}$) $\to$ Tốc độ gió $WS = \sqrt{u^2 + v^2}$ (m/s) và hướng gió.
     - Lượng mưa tích lũy 24h ($TP$, mm).
     - Độ ẩm đất mặt ($0-7\text{cm}$ Volumetric Soil Water Layer 1) $\to$ Quyết định độ ẩm của lớp thảm mục rừng.
     - Áp suất hơi nước thiếu hụt (Vapor Pressure Deficit - $VPD$, kPa).
2. **Triển khai Dự báo Thực tế 24h–72h (Operational Inference):**
   - **NOAA GFS $0.25^\circ$**: Cập nhật 4 run/ngày (00, 06, 12, 18 UTC). Sử dụng run 00 UTC với forecast leads từ $+9\text{h} \to +33\text{h}$ để phát dự báo nguy cơ cháy trong 24 giờ tiếp theo.

### 4.3. Đặc trưng tĩnh & Sinh thái (Static / Semi-static Features)
Theo nghiên cứu của Đại học Lâm nghiệp Việt Nam (Pham et al. 2024 tại Tây Bắc VN):
1. **Địa hình (Topography) từ SRTM DEM 30m:**
   - **Elevation (Độ cao):** Cháy rừng VN tập trung nhiều ở độ cao $400\text{m} - 1200\text{m}$.
   - **Slope (Độ dốc):** Sườn càng dốc, ngọn lửa truyền nhiệt bức xạ lên phía trên càng nhanh (hiệu ứng ống khói).
   - **Aspect (Hướng phơi sườn dốc):** Sườn đón nắng phía Tây và Tây Nam hanh khô và có xác suất cháy cao vượt trội so với sườn Đông Bắc.
2. **Lớp phủ bề mặt (LULC) từ ESA WorldCover 10m (hoặc ESRI 10m):**
   - Lọc bỏ hoàn toàn các ô là mặt nước biển, hồ, đô thị, ruộng nước thâm canh.
   - Tính tỷ lệ phần trăm che phủ rừng (Tree Cover Fraction) trong từng ô lưới dự báo.
3. **Chỉ số sinh khối thực vật (Vegetation Indices):**
   - **NDVI / EVI** từ MODIS (MOD13A2 chu kỳ 16 ngày, 1km) hoặc Sentinel-2 (10m): Phản ánh tình trạng khô héo của lớp lá cây và khối lượng vật liệu cháy tích lũy trong mùa khô.

---

## 5. CHIẾN LƯỢC GÁN NHÃN & LẤY MẪU KHÔNG-THỜI GIAN (LABELING & SAMPLING)

### 5.1. Lưới Không-Thời Gian (Spatio-Temporal Grid)
- Chia lãnh thổ Việt Nam thành lưới tọa độ cố định:
  - *Mức độ vi mô (Nghiên cứu):* Ô lưới $0.05^\circ \times 0.05^\circ$ (~ $5.5\text{km} \times 5.5\text{km}$).
  - *Mức độ vĩ mô (Khí tượng GFS):* Ô lưới $0.25^\circ \times 0.25^\circ$ (~ $27\text{km} \times 27\text{km}$).
- Mỗi mẫu dữ liệu là một tuple $(s, t)$ đại diện cho ô không gian $s$ tại ngày $t$.

### 5.2. Quy tắc Gán nhãn Dương (Positive Label: $Y_{s,t} = 1$)
- Một ô $s$ trong ngày $t$ có nhãn $Y_{s,t} = 1$ khi và chỉ khi:
  1. Có ít nhất một điểm nhiệt VIIRS (S-NPP hoặc NOAA-20) rơi vào trong phạm vi ô $s$ trong khoảng thời gian của ngày $t$.
  2. Điểm nhiệt có độ tin cậy $\ge \text{nominal}$ (`confidence != 'low'`).
  3. Điểm nhiệt nằm trong vùng có lớp phủ thực bì/rừng (WorldCover class 10 - Tree cover hoặc 20 - Shrubland). Loại bỏ các điểm đốt rơm rạ ở đồng bằng hoặc đuốc khí ngoài khơi.

### 5.3. Chiến lược Lấy mẫu Âm Khắc phục Mất Cân Bằng (Hard Negative Sampling)
Trong thực tế, tỷ lệ ô có cháy chỉ chiếm $< 0.1\%$ tổng số ô $\times$ ngày (Extreme Imbalance).
Nếu lấy mẫu âm ngẫu nhiên toàn bộ, mô hình sẽ chỉ học được quy luật tầm thường (ví dụ: mùa mưa ở biển thì không cháy). Cần áp dụng chiến lược **Hard Negative Sampling phân tầng 3 cấp**:
1. **Ràng buộc Lớp phủ (Forest Presence):** Chỉ chọn mẫu âm tại các ô có tỷ lệ che phủ rừng $\ge 20\%$. Tuyệt đối không lấy mẫu âm ở giữa biển Đông hay vùng đô thị Hà Nội / TP.HCM.
2. **Mẫu âm cùng Mùa Khô (Temporal Hard Negatives):** Lấy mẫu âm tại các ô rừng trong cùng các tháng cao điểm mùa khô (tháng 12 đến tháng 5 năm sau). Điều này buộc mô hình phải học sự khác biệt vi mô về nhiệt độ cực trị, chuỗi ngày không mưa và độ ẩm đất thay vì chỉ phân biệt ngày mưa với ngày nắng.
3. **Mẫu âm Lân cận Không gian (Spatial Buffer Negatives):** Lấy mẫu âm tại các ô có rừng nằm cách tâm đám cháy từ $15\text{km} - 50\text{km}$ trong cùng ngày.
4. **Tỷ lệ Lấy mẫu (Negative-to-Positive Ratio):**
   - Đặt tỷ lệ $3:1$ hoặc $5:1$ (3 đến 5 mẫu âm cho 1 mẫu dương) để giữ sự cân bằng thực tế.
   - Khi huấn luyện GBDT/Neural Net, sử dụng tham số `scale_pos_weight` hoặc hàm tổn thất **Focal Loss** ($\gamma = 2.0, \alpha = 0.25$) để phạt nặng các trường hợp bỏ lọt đám cháy (False Negatives).

---

## 6. KẾ HOẠCH TÁI CẤU TRÚC MÃ NGUỒN (CLEAN ARCHITECTURE ROADMAP)

### 6.1. Cấu trúc thư mục đích chuẩn hóa
```text
Wildfire_Forecasting/
├── configs/                          # Cấu hình tập trung (YAML)
│   ├── coordinates_vietnam.yaml      # BBOX, 63 tỉnh thành, các vườn quốc gia
│   ├── data_sources.yaml             # API URLs, credentials placeholder
│   └── model_params.yaml             # XGBoost, LightGBM, Res-MLP hyperparams
├── data/                             # Dữ liệu phân tầng (theo gitignore)
│   ├── raw/                          # FIRMS csv, GFS grib2/nc, DEM geotiff
│   ├── processed/                    # Lưới không gian-thời gian đã merge & gán nhãn
│   └── external/                     # GeoJSON ranh giới, Shapefiles rừng
├── docs/                             # Tài liệu kỹ thuật dự án
│   ├── PROJECT_STATUS.md             # Báo cáo hiện trạng & tiến độ
│   ├── DATASET_CATALOG.md            # Danh mục dữ liệu chuẩn
│   └── SYSTEM_ARCHITECTURE.md        # Kiến trúc hệ thống & Luồng suy luận
├── notebooks/                        # Thử nghiệm EDA & PoC độc lập
│   ├── 01_firms_viirs_eda.ipynb
│   ├── 02_spatio_temporal_matching.ipynb
│   └── 03_model_prototyping.ipynb
├── src/                              # Mã nguồn chính chuẩn Clean Architecture
│   ├── data_ingestion/               # Thu thập dữ liệu từ các nguồn
│   │   ├── __init__.py
│   │   ├── download_firms.py         # [ĐÃ HOÀN THÀNH & KIỂM THỬ]
│   │   ├── download_gfs_aws.py       # Tải GFS forecast 0.25° từ NOAA S3
│   │   ├── download_worldcover.py    # Tải ESA WorldCover COG tiles
│   │   └── download_dem_srtm.py      # Tải SRTM DEM 30m
│   ├── preprocessing/                # Làm sạch, nội suy, lọc không gian
│   │   ├── __init__.py
│   │   ├── spatial_filter.py         # Lọc điểm trong ranh giới đất liền VN
│   │   ├── lulc_masker.py            # Lọc điểm cháy ngoài rừng bằng WorldCover
│   │   └── grid_builder.py           # Chia lưới 0.05° hoặc 0.25° toàn quốc
│   ├── features/                     # Kỹ thuật đặc trưng & Chỉ số vật lý
│   │   ├── __init__.py
│   │   ├── fwi_system.py             # Canadian FWI (FFMC, DMC, DC, ISI, BUI, FWI)
│   │   ├── topographical_features.py # Trích xuất Slope, Aspect, Elevation từ DEM
│   │   └── temporal_cyclical.py      # Mã hóa tuần hoàn Sin/Cos DOY, Month
│   ├── models/                       # Kiến trúc & Huấn luyện mô hình
│   │   ├── __init__.py
│   │   ├── baselines.py              # Logistic Regression, Random Forest
│   │   ├── gbdt_models.py            # LightGBM, XGBoost, CatBoost
│   │   ├── spatio_temporal_nn.py     # PyTorch Res-MLP / ConvLSTM
│   │   └── trainer.py                # Pipeline huấn luyện chuẩn Temporal Split
│   ├── evaluation/                   # Đánh giá & Báo cáo đối chuẩn
│   │   ├── __init__.py
│   │   ├── spatial_metrics.py        # Spatial F1, PR-AUC, ROC-AUC, Brier Score
│   │   └── visualizer.py             # ROC/PR curves, Confusion matrix, Maps
│   └── serving/                      # Serving & WebGIS
│       ├── __init__.py
│       ├── daily_worker.py           # Cron job tải GFS 00 UTC & suy luận 24h
│       └── app_api.py                # FastAPI trả GeoJSON dự báo cho WebGIS
└── tests/                            # Unit test kiểm thử tự động
```

### 6.2. Kế hoạch di dời & Hợp nhất mã nguồn (Code Migration Mapping)

| Module / File Cũ | Module Mới Chuẩn Hóa | Hành Động Xử Lý |
|---|---|---|
| `src/crawlers/firms_crawler.py`<br/>`src/ingestion/firms/firms_crawler.py` | `src/data_ingestion/download_firms.py` | **Đã hợp nhất và nâng cấp:** Hỗ trợ VIIRS SNPP + NOAA-20, chuẩn hóa BBOX, kiểm tra tính toàn vẹn, retry backoff. |
| `src/features/fwi_calculator.py`<br/>`src/analytics/physics_fwi/fwi_engine.py` | `src/features/fwi_system.py` | Hợp nhất thành 1 engine duy nhất, chuẩn hóa công thức FWI theo Canadian Forest Service. |
| `src/core/utils/geo_spatial.py`<br/>`src/utils/geo_utils.py` | `src/preprocessing/spatial_filter.py` | Hợp nhất, giữ nguyên xử lý chủ quyền Hoàng Sa & Trường Sa và 63 tỉnh thành. |
| `dataset_preview_10days_2026-10-30/download_data.py` | `src/data_ingestion/download_gfs_aws.py`<br/>`src/data_ingestion/download_worldcover.py` | Tách logic tải GFS AWS S3 và ESA WorldCover vào các module chuẩn trong `src/data_ingestion/`. |
| `dataset_preview_10days_2026-10-30/` | `src/serving/webgis/` | Di chuyển Leaflet web app vào thư mục serving, dùng chung API endpoint. |
| `tmp/pdfs/` | XÓA BỎ | Xóa 42 tệp ảnh scan và OCR text rác khỏi Git repository. Lưu trữ bài báo gốc dưới dạng 1 file PDF trong tài liệu tham khảo nếu cần. |

---

## 7. CHECKLIST CÁC ĐẦU VIỆC TIẾP THEO ƯU TIÊN (ACTIONABLE NEXT STEPS)

Checklist được phân kỳ theo phương pháp Agile/Scrum gồm 4 giai đoạn ưu tiên rõ ràng:

### 🔴 Giai đoạn 1: Dọn dẹp & Khắc phục Lỗi Cốt tử (Immediate Priority - 1 đến 2 ngày)
- [x] **Tạo báo cáo `docs/PROJECT_STATUS.md`** khảo sát toàn diện repo.
- [x] **Viết module chuẩn `src/data_ingestion/download_firms.py`** hỗ trợ tải VIIRS 375m (SNPP & NOAA-20) từ 2018 đến nay.
- [ ] **Xóa bỏ các file rác và thư mục trùng lặp:** Xóa `tmp/pdfs/`, xóa các file `src/crawlers/` trùng lặp, xóa logic `rng.choice` xáo trộn dữ liệu thời tiết.
- [ ] **Commit các thay đổi chưa commit:** Đưa các tệp đang `modified` và `untracked` hợp lệ vào một commit dọn dẹp thống nhất (`chore: cleanup and standardize architecture`).

### 🟡 Giai đoạn 2: Chuẩn hóa Pipeline Ghép nối Dữ liệu Không-Thời Gian (Sprint 1 - 3 đến 5 ngày)
- [ ] **Tạo module `src/preprocessing/grid_builder.py`:** Tạo lưới không gian chuẩn Việt Nam ($0.05^\circ \times 0.05^\circ$ hoặc $0.25^\circ \times 0.25^\circ$).
- [ ] **Tích hợp ESA WorldCover 10m:** Tải và ghép lớp mặt nạ rừng (Tree Cover Mask) để lọc triệt để các điểm ngoài thảm thực vật.
- [ ] **Ghép nối thời tiết chuẩn xác theo Tọa độ & Thời gian (Strict Spatial-Temporal Join):**
  - Sử dụng KD-Tree/cKDTree hoặc nội suy Bilinear để lấy đúng giá trị nhiệt độ, độ ẩm, gió của ô lưới tại đúng ngày phát sinh điểm cháy.
- [ ] **Triển khai Hard Negative Sampler:** Sinh mẫu âm $3:1$ trong các ô có rừng vào các ngày mùa khô.

### 🟢 Giai đoạn 3: Huấn luyện lại Benchmark & Khắc phục Metric ROC-AUC (Sprint 2 - 3 đến 5 ngày)
- [ ] **Phân chia tập dữ liệu chuẩn Temporal Split (Zero-Leakage):**
  - Train: 2018 – 2022
  - Validation: 2023
  - Test: 2024 – 2025
- [ ] **Huấn luyện lại Baseline & SOTA:** Huấn luyện lại LightGBM, XGBoost, CatBoost trên tập dữ liệu đã ghép đúng.
- [ ] **Mục tiêu KPI Metric:**
  - **ROC-AUC $\ge 0.82$**
  - **PR-AUC $\ge 0.65$**
  - **F1-Score (Positive Class) $\ge 0.60$**

### 🔵 Giai đoạn 4: Đóng gói Triển khai & Tự Động Hóa Vận Hành (Sprint 3 - 3 đến 5 ngày)
- [ ] **Tích hợp NOAA GFS 0.25° Operational Fetcher:** Tự động lấy bản tin dự báo 00 UTC hàng ngày lúc 09:00 UTC (16:00 giờ VN).
- [ ] **Xây dựng FastAPI Service:** Cung cấp API trả kết quả dự báo nguy cơ cháy 24h tới dạng GeoJSON.
- [ ] **Đồng bộ giao diện WebGIS Windy/Leaflet:** Hiển thị bản đồ phân vùng nguy cơ cháy rừng 5 cấp độ theo chuẩn Cục Kiểm Lâm Việt Nam.

