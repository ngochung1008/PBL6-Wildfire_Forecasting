# Kịch Bản Thuyết Trình & Demo 6 Tab Web Dashboard (`PBL6-Wildfire_Forecasting`)

Thời lượng đề xuất: **7–10 phút** (3 phút giới thiệu kiến trúc + 5 phút bấm demo trực tiếp + trả lời phản biện).

---

## 1. Phần Mở Đầu: Giới thiệu Bài toán & Kiến trúc Hệ thống (2–3 phút)

- **Bài toán thực tiễn:** Xây dựng hệ thống đa phương thức (Multi-Modal) giám sát và cảnh báo sớm cháy rừng trên toàn lãnh thổ Việt Nam, chia theo **460 ô lưới không gian `0.25° × 0.25°`** (~27.7 km × 27.7 km/ô), bao phủ **5 vùng sinh thái rừng** (Đông Bắc, Tây Bắc, Bắc Trung Bộ, Tây Nguyên, Đông Nam Bộ) cùng **10 nguồn âm xác nhận phi-rừng** (khu công nghiệp, cụm nhiệt, đốt rơm rạ đồng bằng).
- **Kiến trúc 6 nhánh AI chuyên biệt hợp nhất 2 kênh tác chiến:**
  1. **Nhánh `01_forest_segmentation`:** SegFormer 9 kênh phân tách nền nhiên liệu rừng (`forest_fuel_fraction`) làm cổng chặn không gian (**Strict Fuel Gate**: cắt cảnh báo giả ở khu vực không phải rừng).
  2. **Nhánh `02a_smoke_detection`:** YOLO11s + ConvNeXt-Small ROI 1.8× + Cascade/Isotonic Calibration phát hiện cột khói & lửa từ Camera/Flycam hiện trường, lọc sương mù núi cao (Hard-Negative).
  3. **Nhánh `02b_smoke_sensor`:** Giám sát dị thường khói/son khí vệ tinh & cảm biến IoT.
  4. **Nhánh `03_thermal_fire_detection`:** Ensemble `LightGBM + XGBoost + CatBoost` + Isotonic Calibration chấm điểm dị thường nhiệt VIIRS/MODIS FIRMS, kết hợp chặn cụm nhiệt công nghiệp (**HeatMask / 37 ô công nghiệp**).
  5. **Nhánh `04_weather_risk_forecasting`:** Ensemble `LightGBM + XGBoost + CatBoost` sử dụng **78 đặc trưng khí tượng, mùa vụ, hạn hán (FFMC, VPD, rain_sum_7d/14d/30d, anom_t2m...)** dự báo rủi ro cháy rừng trước **24h / 48h / 72h**, kèm giải thích vật lý **TreeSHAP** cho từng ô lưới.
  6. **Nhánh `05_multimodal_fusion` (Meta-Fusion Stacker + Physical Gates):** Hợp nhất thành **2 kênh vận hành thương mại độc lập**:
     - **Kênh A (`channel_A_active_wildfire`):** Giám sát **thời gian thực** cháy đang bùng phát (nhiệt vệ tinh + khói + lớp phủ rừng + cổng triệt tiêu mưa/công nghiệp).
     - **Kênh B (`channel_B_forecast_horizons`):** Dự báo **cảnh báo sớm 24h / 48h / 72h** phục vụ điều phối lực lượng kiểm lâm trước khi lửa bùng phát.

---

## 2. Kịch Bản Bấm Demo Từng Tab (5 phút)

> **Chuẩn bị:** Mở `http://localhost:8000` (hoặc `http://localhost` nếu dùng Docker). Kiểm tra thanh trạng thái bên trái hiển thị kết nối Backend **`healthy`** và **`460 ô lưới`**.

### Tab 1: `Bản đồ Tác chiến` (`TacticalMapTab`) — *Trọng tâm 2 phút*
1. **Chứng minh tính động theo ngày thật (OOT `2023–2026`):**
   - Trên thanh **Header**, chọn ngày lịch sử có cháy lớn thực tế — ví dụ **`2024-02-19`** (đợt cháy VQG Hoàng Liên, Lào Cai & Bắc Yên, Sơn La) hoặc **`2025-04-12`** (đợt 18 điểm cháy Bắc Giang – Quảng Ninh).
   - Chỉ cho hội đồng thấy bản đồ Leaflet **tự động đổi màu các ô lưới theo đúng ngày được chọn** (không phải ảnh tĩnh một ngày), đồng thời chọn chuyển đổi qua lại giữa **Kênh A** và **Kênh B (+24h / +48h / +72h)**.
2. **Bấm vào ô lưới trọng điểm để xem XAI 78 đặc trưng:**
   - Bấm trực tiếp vào ô **`VN_025_2225_10375`** (VQG Hoàng Liên, Lào Cai ngày `2024-02-19`) hoặc **`VN_025_2125_10650`** (Bắc Giang ngày `2025-04-12`).
   - Mở panel chi tiết bên phải để trình bày:
     - Xác suất Kênh A và Kênh B (`24h / 48h / 72h`), độ phủ rừng (SegFormer), điểm nhiệt FIRMS.
     - **Biểu đồ TreeSHAP Top 4 nguyên nhân vật lý:** Giải thích chính xác các yếu tố đẩy rủi ro tăng cao trên toàn bộ **78 đặc trưng** (ví dụ: *Mùa vụ cháy địa phương*, *Thiếu hụt bão hòa hơi nước VPD*, *Chuỗi ngày không mưa liên tiếp*, *Nhiệt độ cao nhất `t2m_max`*, *Chỉ số FFMC khô vật liệu cháy*).
   - Có thể chuyển lớp bản đồ nền giữa **Địa hình (Topo)** và **Vệ tinh (Satellite)** hoặc thử lọc theo **Vùng sinh thái** (Tây Bắc / Đông Bắc / Tây Nguyên).

### Tab 2: `Điều phối Top-K & Watchlist` (`TopKWatchlistTab`) — *45 giây*
1. Chuyển sang tab **Điều phối Top-K & Watchlist**.
2. Giải thích bài toán thực tế kiểm lâm: lực lượng tuần tra không thể rải đều cho cả 460 ô mỗi ngày mà chỉ đủ nhân lực tập trung vào **Top-K (`K = 10 / 15 / 20` ô nguy cơ cao nhất)**.
3. Thêm 1–2 ô lưới từ bảng Top-K vào **Watchlist theo dõi ưu tiên** để minh họa quy trình giao ca trực chiến.

### Tab 3: `Xác thực AI Khói` (`SmokeVerifyTab`) — *45 giây*
1. Chuyển sang tab **Xác thực AI Khói**.
2. Bấm 1-click lần lượt các mẫu tích hợp (`Mẫu 1: Cột khói cháy rừng`, `Mẫu 2: Đám cháy rừng kèm lõi lửa`, và đặc biệt **`Mẫu 3: Sương mù núi cao (Hard-Negative lọc báo giả)`**) — hoặc tải lên 1 ảnh cháy rừng từ máy.
3. Nhấn mạnh: Ảnh đi qua pipeline **Stage 02a (`YOLO11s + ConvNeXt-Small ROI + Isotonic Calibration`)** chạy trực tiếp trên Backend (`inference_ms`, xác suất `P_khói`, `P_lửa`, mức cảnh báo & hành động kiểm lâm). Mẫu sương mù núi cao bị lọc thành `NORMAL / HARD_NEGATIVE_FILTERED`, minh họa khả năng chống báo giả sáng sớm vùng núi.

### Tab 4: `Đối chứng Thực địa` (`RealFireBacktestTab`) — *45 giây*
1. Chuyển sang tab **Đối chứng Thực địa**.
2. Trình bày bộ đối chứng **52 vụ cháy rừng thật giai đoạn OOT (`2023–2026`)** gồm `25 vụ từ báo chí / Vườn Quốc gia` + `27 vụ cháy lớn GFA (>= 150 ha)`:
   - **Khớp thực địa (GT Agreement):** `100.0%` (`52/52` vụ)
   - **Recall phát hiện sự kiện (3×3):** `96.15%` (`80.77%` khớp đúng tâm ô Exact)
   - **Tỷ lệ cảnh báo sớm 72h (3×3):** `98.08%` (`94.23%` Exact), **Lead-time trung bình `3.0 ngày`** (riêng nhóm 25 vụ báo chí/VQG đạt `100.0%` ở cửa sổ 3×3).
3. Lọc nhanh nhóm **Báo chí / VQG** (ví dụ gõ `Hoàng Liên` hoặc `Đèo Prenn` hoặc `Bắc Giang`) và bấm nhảy trực tiếp tới ô lưới trên bản đồ nếu cần.

### Tab 5: `Hiệu năng & Đối sánh` (`MetricsBenchmarkTab`) — *45 giây*
1. Chuyển sang tab **Hiệu năng & Đối sánh**.
2. Chỉ rõ 2 tầng góc nhìn đánh giá của **Nhánh 05 Fusion (`Test 2025 H2–2026`, `N = 230,460` mẫu tự nhiên, 100% dữ liệu thật — Zero Simulated Smoke)**:
   - **Góc nhìn Cell-Level (ô đơn lẻ 0.25° × đúng ngày):**
     - Kênh A: `ROC-AUC = 0.9630` (`0.9676` PU-Clean), `F1 = 60.65%` (`69.36%` PU-Clean), `Recall = 75.80%`, `Precision = 50.54%` (`63.93%` PU-Clean).
     - Kênh B (+24h / +48h / +72h): `ROC-AUC = 0.8880 / 0.8742 / 0.8629`; `F1 = 41.78% / 47.56% / 50.11%`.
   - **Góc nhìn Event-Window 3×3 / ±24h (chuẩn tác chiến Kiểm lâm khu vực):**
     - Kênh A: `Recall = 91.86%`, `Precision = 93.55%`, **`F1 = 92.70%`** (chỉ báo trung bình `15.39 ô/ngày` trên toàn quốc).
     - Kênh B (+24h / +48h / +72h): **`F1 = 88.17% / 89.59% / 89.47%`**, `Precision = 98.33% / 94.80% / 92.35%`.

### Tab 6: `Giải thích Thông số` (`GlossaryTab`) — *15 giây*
- Lướt nhanh để hội đồng thấy từ điển giải thích toàn bộ công thức khí tượng (`VPD`, `FFMC`, `FWI`), cổng vật lý (`HeatMask`, `Strict Fuel Gate`, `RainGate`) và quy trình SOP ứng phó cho cán bộ kiểm lâm không chuyên sâu AI.

---

## 3. Bộ 5 Câu Hỏi Phản Biện Thường Gặp & Cách Trả Lời Chuẩn Xác

### Câu 1: *Tại sao F1-Score ở Cell-Level của Kênh B (+24h/48h/72h) chỉ quanh 41.8%–50.1%, trong khi ở Event-Window 3×3 lại lên tới 88.2%–89.6%?*
> **Trả lời chuẩn theo `reports/ALL_MODELS_EVALUATION_SUMMARY.md` & `HONEST_BENCHMARK_COMPARISON.md`:**
> - Thứ nhất, nhóm đánh giá trên **phân phối tự nhiên hoàn toàn** (`N = 230,460` mẫu `2025 H2–2026`, tỷ lệ ngày-ô có cháy chỉ khoảng ~5–12% tùy horizon, không hề undersample tập Test về `1:1` hay `2:1` như nhiều benchmark làm đẹp F1). Khi giữ phân phối lệch tự nhiên, chỉ cần sai lệch 1 ngày sớm hơn (`±24h`) hoặc lệch sang ô kế cận (`0.25°` ~ 27 km), chỉ số Cell-Level sẽ phạt thành 1 `FP` và 1 `FN` kép.
> - Thứ hai, về bản chất vật lý, thời tiết thuận lợi cho cháy rừng (nóng khô, gió lớn, không mưa) xảy ra trên quy mô cụm vùng `3×3` chứ không khu trú tuyệt đối vào 1 ô đơn lẻ trước 24–72h, và thời điểm bùng phát cụ thể phụ thuộc vào tác nhân đánh lửa (đốt rẫy, sự cố người dân).
> - Khi chấm theo **chuẩn tác chiến Event-Window `3×3 / ±24h`**, Kênh B đạt `Recall = 79.9%–86.8%`, `Precision = 92.4%–98.3%`, **`F1 = 88.17%–89.59%`**, và đối chứng thực tế trên **52 vụ cháy OOT (2023–2026)** cho thấy **98.08%** vụ cháy nằm trong cảnh báo sớm 72h trước `3.0` ngày.

### Câu 2: *Làm sao đảm bảo hệ thống không "nhìn thấy tương lai" (Data Leakage) hay dùng dữ liệu khói giả lập để đánh lừa kết quả?*
> **Trả lời:**
> - **Chia tập theo thời gian nghiêm ngặt (Strict Temporal Split):** toàn bộ bộ Fusion dùng `Train: 2023–2024 H1` (`251,620` dòng), `Val: 2024 H2–2025 H1` (`167,900` dòng), `Test OOT: 2025 H2–2026` (`230,460` dòng). Các thông số khí hậu mùa vụ (`weather_grid_climatology_460.parquet`) được tính chỉ từ giai đoạn quá khứ (`year <= 2022`).
> - **100% Pure Real Data, Zero Simulated Smoke:** Toàn bộ đánh giá production của Nhánh 05 (`metrics_fusion_prod.json`) sử dụng **hoàn toàn dữ liệu vệ tinh & khí tượng thật** (VIIRS/MODIS FIRMS, ERA5-Land, SegFormer/WorldCover), bỏ hoàn toàn cột khói mô phỏng (`smoke_det = 0` trong dự báo lưới hàng ngày) để đảm bảo kết quả Kênh A (`F1 = 60.65%` Cell / `92.70%` 3×3) và Kênh B phản ánh đúng năng lực thực tế khi triển khai toàn quốc chưa phủ 100% camera rừng.

### Câu 3: *Việt Nam có rất nhiều điểm nóng nhiệt công nghiệp (nhà máy thép, xi măng, nhiệt điện) và đốt rơm rạ đồng bằng. Mô hình xử lý báo động giả (False Alarm) thế nào?*
> **Trả lời:**
> - Hệ thống áp dụng **3 lớp cổng vật lý (Physical Suppression Gates)** sau Meta-Learner:
>   1. **Strict Fuel Gate (từ Nhánh 01 SegFormer/WorldCover):** nếu tỷ lệ nhiên liệu rừng `< 0.15` thì bị chặn cứng (**hard veto**), và giảm mượt trong khoảng `0.15 – 0.30` — loại bỏ đốt rơm rạ vùng đồng bằng, đô thị.
>   2. **HeatMask Công nghiệp (`37` ô lưới có nguồn nhiệt tĩnh lặp lại & 10 nguồn âm xác nhận phi-rừng):** hạ trọng số / triệt tiêu điểm nóng cố định từ nhà máy, khu công nghiệp.
>   3. **Rain / FFMC Gate:** nếu lượng mưa 24h `>= 12.0 mm` hoặc chỉ số khô vật liệu cháy `FFMC < 72.0`, cảnh báo cháy rừng bị triệt tiêu theo cơ chế vật lý ẩm ướt.
> - Kết quả trên tập Test `2025 H2–2026`: Tỷ lệ báo giả nền âm (**FPR**) của Kênh A chỉ còn **`2.11%`** (ở ngưỡng chung `0.29`, Specificity `97.89%`).

### Câu 4: *Tại sao tách thành 2 kênh độc lập (Kênh A và Kênh B) mà không gộp chung thành 1 điểm rủi ro duy nhất?*
> **Trả lời:**
> - Về mặt bài toán ML và nghiệp vụ kiểm lâm, **phát hiện cháy đang diễn ra (Detection — Kênh A)** và **dự báo cháy sắp xảy ra trước 1–3 ngày (Forecasting — Kênh B)** có cấu trúc tín hiệu và hành động ứng phó khác nhau hoàn toàn:
>   - **Kênh A** dựa mạnh vào tín hiệu trực tiếp *đã xuất hiện nhiệt (`FIRMS/MODIS`) / khói* → dùng để **điều động chữa cháy khẩn cấp**. Nếu trộn nhãn cháy hiện tại vào dự báo 24h/48h/72h, mô hình sẽ học vẹt "hôm nay đang cháy → ngày mai chắc chắn cháy" và sụp đổ ở ngày đầu tiên lửa vừa bùng phát.
>   - **Kênh B** chủ động loại bỏ hoàn toàn nhãn hiện tại khỏi target tương lai và dự báo dựa trên **78 đặc trưng khí tượng – hạn hán – mùa vụ**, giúp kiểm lâm **chủ động trực chiến trước 24–72 giờ**.

### Câu 5: *Kiểm thử trực tiếp trên Web có chạy model thật hay chỉ đọc số liệu cứng (hardcoded)? Cây giải thích TreeSHAP hoạt động ra sao?*
> **Trả lời:**
> - Toàn bộ pipeline Backend (`services/api/`) nạp trực tiếp các trọng số thật đã kiểm định trong `configs/model_registry.yaml`: `weather_forecaster_prod.joblib` (78 features), `thermal_detector_prod.joblib` (37 features), `multimodal_fusion_prod.joblib` (Meta-Learner Kênh A + Kênh B 24/48/72h + Physical Gates + Isotonic Calibration), và `smoke_yolo_prod.pt` + `smoke_convnext_prod.pt` (cho tab Xác thực Khói).
> - Khi chọn bất kỳ ngày nào trong `2023–2026` hoặc bật chế độ khí tượng thời gian thực, `predictor.py` truy vấn đúng timestamp đó, đồng bộ **đầy đủ 78 cột đặc trưng** (không zero-pad) và gọi **`TreeExplainer` (TreeSHAP)** trực tiếp trên bộ cây LightGBM để trả về 4 nguyên nhân vật lý đóng góp dương/âm lớn nhất cho chính ô lưới được bấm.
