# PBL6 Wildfire Forecasting — Dự báo nguy cơ cháy rừng Việt Nam

*Cập nhật: 2026-12-25*

Dự án dự báo xác suất có cháy rừng trong **24h / 48h / 72h** tới, cho từng ô lưới trên toàn lãnh thổ Việt Nam.

Repo gồm hai phần:

| Phần | Lưới | Trạng thái | Mã nguồn chính |
|---|---|---|---|
| **Dự báo cháy lưới 0,1°: mô hình X5s** (mục 1) | 0,1° (≈ 11 km), 2.793 ô đất liền | Mô hình tốt nhất hiện tại. Có trên web (tab **Dự báo X5s**, chế độ chạy lại quá khứ, mục 1.4) | `ml_pipeline/06_grid010/`, `vnfire/` |
| Hệ thống đa phương thức 6 nhánh và bản demo web (mục 2) | 0,25°, 460 ô | Bản demo trước đây (FastAPI + dashboard) | `ml_pipeline/01_…` → `05_…`, `services/`, `models/` |

---

## 1. Mô hình X5s (lưới 0,1°)

### 1.1 Bài toán

- **Đầu vào tại ngày t0:**
  - thời tiết ERA5-Land, chỉ số nguy cơ cháy FWI Canada;
  - lịch sử điểm cháy NASA FIRMS;
  - thực vật và nhiệt bề mặt MODIS, gió và độ ẩm đất;
  - đặc trưng tĩnh: lớp phủ, độ che phủ cây, dân số, đường, độ cao;
  - dự báo thời tiết 3 ngày tới.
- **Đầu ra:** xác suất có cháy trong 3 khung: t0+1 (24h), t0+1..2 (48h), t0+1..3 (72h). Kèm theo 2 tầng cảnh báo (mục 1.2).
- **Nhãn LU:**
  - một ô-ngày được tính là có cháy khi có ít nhất 1 điểm VIIRS (S-NPP ∪ NOAA-20) có độ tin cậy nominal/high;
  - điểm cháy phải nằm trên đất rừng hoặc đất hoang, và không phải nguồn nhiệt công nghiệp;
  - tổng cộng 469.180 ô-ngày cháy, từ 2012 đến 2026-12-10.
- **Dự báo thời tiết khi huấn luyện là dự báo mô phỏng:** lấy thời tiết thật, cộng sai số thật của dự báo vận hành Open-Meteo. Nhờ vậy, khi chạy thật với dự báo có sai số, mô hình không bị bất ngờ.

### 1.2 Kiến trúc

```
dữ liệu ngày t0
  │
  ├─► (1) 6 LightGBM, từng ô, 201–213 đặc trưng           → trung bình → p_L2 ─┐
  ├─► (2) 9 CNN, cả bản đồ = ảnh 141 kênh 148×76          → trung bình → p_U9 ─┤
  └─► (3) 3 GNN, đồ thị 2.793 ô, gió 13h trên từng cạnh    → trung bình → p_G3 ─┤
                                                                               ▼
              trộn:        p = σ(a·logit p_L2 + b·logit p_U9 + g·logit p_G3 + c)
              hiệu chỉnh:  isotonic → xác suất p_cal
              tầng A:      p_cal ≥ ngưỡng → ô nóng
              tầng B:      40 vùng 3×3 mỗi ngày trên các ô chưa cháy trong 7 ngày qua (bắt cháy mới)
```

| Họ mô hình | Số mô hình | Kích thước | Vai trò |
|---|---|---|---|
| LightGBM (biến thể U-cond, U-2018) | 2 biến thể × 3 khung | 2.994 cây | Quan hệ phi tuyến giữa đặc trưng bảng và cháy, tại từng ô |
| CNN (`unet`, `unet:tol`, `m1s`; mỗi loại 3 seed) | 9 | 18,6 triệu tham số | Bối cảnh không gian trên cả bản đồ |
| GNN (GINE trên đồ thị 8 ô lân cận + lưới thô; 3 seed) | 3 | 0,79 triệu tham số | Truyền thông tin giữa các ô theo hướng gió và địa hình |
| Lớp trộn (hồi quy logistic) | 1 mỗi khung | 4 tham số | Học trên năm tune |

Mô tả chi tiết từng kiến trúc, cách học và trọng số trộn có trong [shared2/README.md](shared2/README.md), mục 3.

### 1.3 Kết quả

**Cách đánh giá:**
- Mỗi năm được chấm bằng một mô hình **chưa từng thấy năm đó**, ngưỡng chọn trên năm trước:
  - 2023: học đến 2021, tune 2022;
  - 2024: học đến 2022, tune 2023;
  - 2025–26: học đến 2023, tune 2024.
- Chấm theo đơn vị ô 0,1° × ngày: báo lệch sang ô bên cạnh vẫn tính là sai.
- Mô hình được chọn trên 2023–2024. Test 2025–26 chỉ dùng để tham khảo.

**Precision / Recall / PR-AUC của X5s** (tầng A, ngưỡng F1):

| Giai đoạn | 24h | 48h | 72h |
|---|---|---|---|
| 2023 | 0,374 / 0,518 / 0,4260 | 0,440 / 0,584 / 0,5248 | 0,484 / 0,608 / 0,5778 |
| 2024 | 0,389 / 0,454 / 0,4011 | 0,440 / 0,554 / 0,5074 | 0,491 / 0,586 / 0,5695 |
| 2025–26 (Test) | 0,369 / 0,416 / 0,3611 | 0,428 / 0,497 / 0,4600 | 0,458 / 0,556 / 0,5176 |
| Toàn bộ 2023–26 | 0,376 / 0,455 / 0,3912 | 0,435 / 0,538 / 0,4921 | 0,475 / 0,579 / 0,5495 |

Để đọc các số này:
- PR-AUC của một mô hình đoán ngẫu nhiên chỉ khoảng 0,02–0,04.
- Hai vệ tinh chỉ ghi được khoảng 50–60% số ô-ngày cháy thật, nên PR-AUC chấm từng ô khó vượt ~0,6.
- Nếu chấm theo khối 3×3 (≈ ±11 km), PR-AUC Test của X5s đạt 0,615 / 0,717 / 0,768 và precision của tầng A đạt 0,82–0,91.

**Các mô hình 0,1° qua từng phiên bản** (PR-AUC 24h / 48h / 72h, gộp 2023–26):

| Chỉ số | v3 | v5 | v5U | E9 | X5s |
|---|---|---|---|---|---|
| Toàn bộ ô cháy | 0,349 / 0,449 / 0,507 | 0,362 / 0,463 / 0,521 | 0,385 / 0,485 / 0,543 | 0,388 / 0,489 / 0,547 | **0,391 / 0,492 / 0,550** |
| Cháy mới | 0,085 / 0,168 / 0,233 | 0,093 / 0,178 / 0,244 | 0,109 / 0,201 / 0,270 | 0,112 / 0,207 / 0,277 | **0,114 / 0,209 / 0,279** |
| Cháy tiếp diễn | 0,379 / 0,491 / 0,556 | 0,393 / 0,504 / 0,568 | 0,416 / 0,526 / 0,589 | 0,419 / 0,530 / 0,593 | **0,422 / 0,533 / 0,595** |
| Độ phủ cháy mới của tầng B | 0,525 / 0,484 / 0,451 | 0,532 / 0,493 / 0,459 | 0,554 / 0,508 / 0,472 | 0,558 / 0,515 / 0,476 | **0,562 / 0,516 / 0,478** |

- **Các phiên bản:**
  - **v3:** chỉ LightGBM, học trên nhãn cũ L0 (một vệ tinh, chỉ rừng);
  - **v5:** 2 LightGBM, học trên nhãn LU;
  - **v5U:** v5 + 1 U-Net;
  - **E9:** v5 + 9 CNN;
  - **X5s:** E9 + 3 GNN.
- **Cháy mới:** ô cháy mà khối 3×3 quanh nó không cháy trong 7 ngày trước. Loại này chiếm 12–17% số ô cháy.
- **X5s so với E9:** cao hơn ở mọi năm. Khoảng tin cậy 95% (bootstrap theo ngày) đều > 0 cho toàn bộ và cháy tiếp diễn. Riêng cháy mới năm 2024 thì ngang.
- Chi tiết ở [reports/GRID010_MODEL_REVIEW_REPORT.md](reports/GRID010_MODEL_REVIEW_REPORT.md).

### 1.4 Chạy dự báo

Dữ liệu (≈ 10 GB) và mô hình **không có trong git**. Hai thứ này nằm trong gói `shared2` (chia sẻ riêng trong nhóm; file nén `shared.zip`). Hướng dẫn đầy đủ về gói ở [shared2/README.md](shared2/README.md).

Cần Python 3.11 trở lên:

```bash
git clone https://github.com/ngochung1008/PBL6-Wildfire_Forecasting.git
cd PBL6-Wildfire_Forecasting
python -m venv env && env/Scripts/activate        # Linux/macOS: source env/bin/activate
pip install -r requirements.txt

# chép dữ liệu và mô hình từ gói shared2 vào repo
cp -r <shared2>/data/* data/
cp -r <shared2>/models/x5s data/05_multimodal_fusion/g010/models_x5s
```

Sau đó, chạy từ thư mục gốc của repo:

```python
import sys; sys.path.insert(0, "ml_pipeline/06_grid010")
import x5s_infer as X
m = X.X5S()                          # nạp 6 LightGBM + 9 CNN + 3 GNN + ngưỡng từ manifest.json
df, info = m.predict("2024-03-15")   # mỗi ô một dòng: p_lgb, p_unet, p_gnn, p_x5s, p_cal, alert_A
```

Trên CPU, nạp mô hình mất khoảng 8 giây, dự báo 1 ngày mất 1–2 giây. Mặc định, dự báo thời tiết 3 ngày tới được lấy từ khối dữ liệu (tức là chạy lại quá khứ). Khi vận hành thật, truyền dự báo Open-Meteo qua tham số `fc=`.

**Xem trên web:** chạy `uvicorn services.api.main:app --port 8000`, mở http://localhost:8000. Tab đầu tiên là **Dự báo X5s (0,1°)**:
- bản đồ xác suất cháy 24h / 48h / 72h cho 2.793 ô, kèm tầng A, các vùng tầng B và ô cháy thật để đối chứng;
- chi tiết từng ô: xác suất của 3 họ mô hình, thời tiết, chuỗi 14 ngày;
- chọn được ngày phát bản tin từ 2012-03-01 đến 2026-12-07.

Cần biết:
- Đây là chế độ chạy lại quá khứ, nên thời tiết 3 ngày tới là dự báo hoàn hảo.
- Bản F5 đã học dữ liệu đến hết 2025, nên đối chứng chỉ phản ánh đúng năng lực ở các ngày sau 2026-07. Web có ghi rõ ngày đang xem thuộc giai đoạn nào.
- API: `/api/v1/x5s/meta`, `/api/v1/x5s/daily?date=…&op=fp_v5|f1`, `/api/v1/x5s/cell/{grid_id}?date=…` (mã trong `services/api/services/forecast/x5s_service.py`).
- Máy chủ tự nạp X5s ở luồng nền khi khởi động. Nếu thiếu dữ liệu, tab X5s báo thiếu gì, còn các tab khác vẫn chạy.

### 1.5 Huấn luyện lại

Chạy theo thứ tự sau, các script nằm trong `ml_pipeline/06_grid010/`:

| Bước | Script | Việc | Chạy ở | Thời gian / chi phí |
|---|---|---|---|---|
| 1 | `15_g010_v4_screen.py` | 6 LightGBM | CPU máy | 4–8 phút mỗi mô hình |
| 2 | `33_g010_arch_zoo_modal.py` | 9 CNN | Modal GPU T4 | ≈ 13 phút, ≈ 0,86 USD |
| 3 | `48_g010_v8_zoo_modal.py` | 3 GNN | Modal GPU T4 | ≈ 12 phút, ≈ 0,41 USD |
| 4 | `39_g010_e9_package.py` | Trộn LightGBM + CNN (bước trung gian) | CPU máy | ≈ 1,5 phút |
| 5 | `50_g010_x5s_package.py` | Trộn 3 họ, hiệu chỉnh, ngưỡng → `data/05_multimodal_fusion/g010/models_x5s/` | CPU máy | ≈ 2 phút |

Cần biết thêm:
- **Lệnh chạy đầy đủ, các fold A / B / T / F5 và nơi sửa từng phần:** xem [shared2/README.md](shared2/README.md), mục 4.
- **Khi thử một thay đổi:** huấn luyện trên fold A và B, rồi so với X5s gốc trên 2023 và 2024. Không chọn mô hình trên Test 2025–26.
- **Tải lại dữ liệu thô:**
  - các script tải dữ liệu thô đọc khoá trong file `.env` (không đưa lên git): `ERA5_API` cho Copernicus CDS và `FIRMS_MAP_KEY` cho NASA FIRMS;
  - dự báo bằng X5s và huấn luyện lại từ gói `shared2` thì không cần hai khoá này.

### 1.6 Hạn chế chính

1. **Nhãn chỉ lấy từ vệ tinh**, nên bỏ sót khoảng 40–50% số ô-ngày cháy thật. Riêng với cháy mới, tỷ lệ bỏ sót còn cao hơn.
2. **Dữ liệu thời tiết mới có đến 2026-12-10.** Muốn chạy hằng ngày thì phải nối dài khối ERA5-Land.
3. **Vệ tinh S-NPP ngừng từ 2026-11-02**, nên từ đó nhãn chỉ còn NOAA-20. Kế hoạch là thay bằng NOAA-21; việc này chưa áp dụng cho mô hình.
4. **Nhãn bị thiếu 53 ngày** (2026-07-30 → 09-23) do kho FIRMS bị hổng.
5. **Recall cháy mới của tầng A thấp** (≈ 0,08 ở 24h). Khi vận hành phải dùng **cả hai tầng**: riêng tầng B đã phủ được 56% số sự kiện cháy mới ở 24h.
6. **Đốt đồng ở Đồng bằng sông Cửu Long ít được cảnh báo**, vì nhãn chỉ tính đất rừng và đất hoang.

Danh sách đầy đủ và các gợi ý tiếp theo có ở [shared2/README.md](shared2/README.md), mục 6–7.

---

## 2. Hệ thống đa phương thức 6 nhánh (lưới 0,25°) và bản demo web

Đây là hệ thống trước đây, gồm 6 nhánh mô hình, hợp nhất qua kiến trúc phễu 3 tầng. Các tab còn lại của dashboard (bản đồ tác chiến, Top-K, khói, đối chứng thực địa, hiệu năng) vẫn dùng các mô hình của hệ thống này. Trọng số của chúng nằm trong `models/`.

| Nhánh (`ml_pipeline/`) | Nhiệm vụ | Mô hình |
|---|---|---|
| `01_forest_segmentation` | Phân đoạn 3 lớp vật liệu cháy (Sentinel-2, 9 kênh) | SegFormer (MiT-B2) |
| `02a_smoke_detection` | Nhận diện khói qua ảnh | YOLO11s + ConvNeXt-Small |
| `02b_smoke_sensor_aerosol` | Khói từ cảm biến IoT và khí dung vệ tinh (CO / AOD) | LightGBM + XGBoost |
| `03_thermal_fire_detection` | Phân biệt cháy rừng thật với nhiễu nhiệt FIRMS | LightGBM + XGBoost |
| `04_weather_risk_forecasting` | Nguy cơ cháy theo thời tiết và FWI, 24h / 48h / 72h | LightGBM + XGBoost |
| `05_multimodal_fusion` | Hợp nhất các nhánh (kênh thực tại + kênh dự báo) | LightGBM đơn điệu + hồi quy logistic |

- **Chỉ số của từng nhánh** có ở [reports/ALL_MODELS_EVALUATION_SUMMARY.md](reports/ALL_MODELS_EVALUATION_SUMMARY.md) và [reports/02_COMPREHENSIVE_TRAINING_AND_VALIDATION_REPORT.md](reports/02_COMPREHENSIVE_TRAINING_AND_VALIDATION_REPORT.md). Các chỉ số này được chấm trên tập test riêng của từng nhánh, với cách chia khác mục 1, nên **không so trực tiếp được** với PR-AUC của X5s.
- **Đối chứng với 52 vụ cháy thật 2023–2026:** xem [reports/REAL_VN_FIRE_BACKTEST_2000_2026.md](reports/REAL_VN_FIRE_BACKTEST_2000_2026.md).
- **Chạy bản demo:** xem [RUN_FOR_TEAMMATE.md](RUN_FOR_TEAMMATE.md) và [DEMO_SCRIPT_BAO_CAO.md](DEMO_SCRIPT_BAO_CAO.md). Giao diện web `apps/web/` không còn được theo dõi trong git ở nhánh này, nên muốn chạy demo thì lấy từ nhánh `report-candidate`.

---

## 3. Cấu trúc thư mục

```
PBL6-Wildfire_Forecasting/
├── ml_pipeline/
│   ├── 01_… → 05_…             6 nhánh của hệ thống 0,25°
│   ├── 06_grid010/              pipeline lưới 0,1°: script 00 → 56, x5s_infer.py, x5s_nets.py, e9_*.py
│   └── core/, fusion/, ingestion/, models/, scripts/, sync/   module dùng chung cho services/
├── vnfire/                      thư viện lưới 0,1°: lưới, lịch, đọc khối đặc trưng, FWI, nhãn, chỉ số, tải dữ liệu
├── configs/                     model_registry*.yaml, regions_vn*.yaml (0,25° và 0,1°)
├── data/                        dữ liệu (phần lớn bị .gitignore; chỉ vài bảng nhỏ và lưới vietnam_grid_010_land.geojson được commit)
├── models/                      trọng số của hệ thống 0,25°
├── reports/                     báo cáo: GRID010_* (lưới 0,1°), STAGE0x_* (hệ thống 0,25°), v4/, v5/
├── docs/                        tài liệu, docs/v4/ (bản đồ mã, nguồn dữ liệu, model card)
├── modal_apps/, scripts/        script huấn luyện Modal và script phân tích cũ (v4 / v5)
├── services/                    API FastAPI và workers của bản demo
├── infra/                       Dockerfile, docker-compose, nginx
├── tests/                       pytest
└── shared2/README.md            hướng dẫn gói dữ liệu + mô hình X5s (dữ liệu trong gói không lên git)
```

Những thứ **không đưa lên git** (xem [.gitignore](.gitignore)):
- dữ liệu thô và khối đặc trưng (`data/v4`, `data/v5`, `*.npy`, `*.parquet` …);
- checkpoint (`*.pt`, `*.pkl`), phần dữ liệu và mô hình của gói `shared*/`, file nén (`*.zip`);
- `.env`, `env/`, `catboost_info/`, `scratch/`, `experiments/`.

---

## 4. Báo cáo chính

| Báo cáo | Nội dung |
|---|---|
| [GRID010_MODEL_REVIEW_REPORT.md](reports/GRID010_MODEL_REVIEW_REPORT.md) | Tổng kết mọi mô hình 0,1°; so cháy mới và cháy tiếp diễn; lý do chọn X5s |
| [GRID010_V8_X1_X5_REPORT.md](reports/GRID010_V8_X1_X5_REPORT.md) | GNN, X5s, X5f (phương án dự phòng), chấm 3×3 |
| [GRID010_TEST_2025_26_REPORT.md](reports/GRID010_TEST_2025_26_REPORT.md) | Kết quả chi tiết trên Test 2025–26 |
| [GRID010_V7_SCREENING_REPORT.md](reports/GRID010_V7_SCREENING_REPORT.md) | Sàng lọc các kiến trúc CNN |
| [GRID010_V8_LONGRANGE_REPORT.md](reports/GRID010_V8_LONGRANGE_REPORT.md) | Thử nghiệm dự báo tầm xa 1–16 ngày |
| [GRID010_V5_RESULTS_REPORT.md](reports/GRID010_V5_RESULTS_REPORT.md), [GRID010_V5U_DETAILED_REPORT.md](reports/GRID010_V5U_DETAILED_REPORT.md) | Nhãn LU và U-Net đầu tiên |
| [PROJECT_EVOLUTION_MASTER_REPORT.md](reports/PROJECT_EVOLUTION_MASTER_REPORT.md) | Lịch sử hệ thống 0,25° |

---

## 5. Nguồn dữ liệu

| Nguồn | Dùng cho |
|---|---|
| ERA5-Land — Copernicus Climate Change Service (C3S) / CDS | Thời tiết, độ ẩm đất, gió |
| NASA FIRMS (VIIRS S-NPP / NOAA-20 375 m, MODIS C6.1) | Nhãn cháy, lịch sử cháy |
| NASA LP DAAC (MOD13A1, MYD13A1, MYD11A2), qua Microsoft Planetary Computer | Thực vật, nhiệt bề mặt |
| ESA WorldCover 2021; Hansen et al. Global Forest Change | Lớp phủ, độ che phủ cây |
| WorldPop 2020; © OpenStreetMap contributors (ODbL) | Dân số, đường |
| Open-Meteo (Previous Runs API) | Sai số dự báo thời tiết, dự báo khi vận hành |
| NOAA CPC (ONI) | ENSO |
| Global Fire Atlas (Andela et al., 2019) | Kiểm tra độc lập |
