# Commercial Implementation Plan — PBL6 Wildfire Forecasting

Phiên bản: 2026-11-14 · Trạng thái: **đề xuất, chờ phê duyệt**. Chưa sửa code, chưa train lại, chưa đổi dataset, chưa commit.
Nhãn bằng chứng: **VERIFIED** (đã đọc code/dữ liệu hoặc chạy lệnh chỉ-đọc) · **REPORTED** (chỉ có trong log/JSON/tài liệu) · **INFERRED** (suy luận) · **UNKNOWN** (chưa đủ bằng chứng).

> [!IMPORTANT]
> **Tiết lộ quy trình.** [docs/DATA_GUIDE.md](../docs/DATA_GUIDE.md) L61 đặt quy tắc "không phân tích quan hệ giữa đầu vào và cháy trên năm 2025 trước bước đánh giá cuối". Trong lần audit trước tôi đã vi phạm quy tắc này: (a) in số Test khi so sánh cấu hình LightGBM, (b) tính baseline heuristic trên Test, (c) tính tỷ lệ dương theo tháng của 2025. **Test 2025 coi như đã bị dùng để thăm dò và không còn là tập kiểm định độc lập.** Không cấu hình nào từ các thí nghiệm đó được đưa vào repo. Ở Phase 0 dưới đây có giao thức đánh giá mới.

Các thao tác của lần làm việc này đều chỉ-đọc (đọc code, đọc `data/processed/dataset.parquet`, đọc artifact `models/`). Tôi không chạy inference trên Test.

---

## 1. Audit corrections & unresolved questions

### 1.1 "Hiệu năng đã chạm trần do giới hạn thông tin" — **kết luận quá mạnh, cần rút lại**

| Bằng chứng | Nội dung | Nhãn |
|---|---|---|
| Quét `scale_pos_weight`, `num_leaves`, `min_child_samples`, regularization trên 51 feature | Val PR-AUC chỉ dao động 0.279–0.281 | VERIFIED (scratch, phiên trước) |
| Thêm ~54 feature nhân quả (scratch) | Val PR-AUC 0.2875–0.2913, Test 0.2976–0.2999 (+~0.01 Val, +~0.02 Test) | VERIFIED (scratch) |
| Các mô hình khác họ LightGBM/NN, lịch sử dài hơn, chặn trên do nhiễu nhãn | Chưa thử | UNKNOWN |

**Có thể nói**: trong họ LightGBM + bộ 41 feature hiện tại, tuning siêu tham số không cải thiện đáng kể. **Không thể nói**: đã chạm trần thông tin — vì thêm feature vẫn nhích được, và chưa có thí nghiệm nào chặn trên được. Mọi chênh lệch ~0.01 chưa có khoảng tin cậy (1 seed, xem E8).

### 1.2 "117 false positive/ngày" — **là ô-ngày, không phải sự kiện độc lập**

- 117 = 25,940 FP ÷ 221 ngày, tính trên **ô-ngày** (chế độ safety của Hybrid, pointwise). VERIFIED số học; nguồn FP là REPORTED.
- Cấu trúc nhãn cho thấy ô-ngày kết tụ thành ít sự kiện hơn nhiều (VERIFIED, chỉ dùng nhãn Train/Val, không dùng Test): Val 2024 có **5,348 ô-ngày cháy → 1,157 sự kiện không-thời gian** (liên thông 26-lân cận; 3.21 sự kiện/ngày), trung vị 1 ô-ngày/sự kiện, **59.55% là sự kiện đơn ô đơn ngày**. Train 2021–2023: 12,397 ô-ngày → 3,124 sự kiện (3.08/ngày).
- Số cảnh báo sự kiện/ngày của mô hình **UNKNOWN** — chưa gom nhóm dự báo. Giao thức đo ở §4 (E0/E7).

**Định nghĩa đề xuất — alarm event**: tập ô-ngày có `score ≥ τ`, liên thông trong lưới 0.25° (Queen-8) và ±1 ngày (cùng quy tắc 26-lân cận đã dùng cho nhãn). Báo cáo `FA events/ngày/vùng` = số alarm event không khớp sự kiện cháy nào, theo tỉnh hoặc cụm vùng; kèm số ô trung bình/sự kiện cảnh báo để so sánh khối lượng công việc thực tế.

### 1.3 Test 2025 thiếu 39.45% nhãn — nguyên nhân, phân bố, selection bias

**Phân bố (VERIFIED, từ `data/processed/dataset.parquet`):**
- Thiếu là **cả ngày, cả 460 ô**: trong 1,794 ngày có 198 ngày thiếu hoàn toàn và **0 ngày thiếu một phần**. Mọi ô trong 2025 thiếu cùng tỷ lệ 39.5% → không có độ lệch theo vùng.
- 198 ngày = 160 ngày `n_satellites=0` (73,600 / 460) + 38 ngày `n_satellites=1` (17,480 / 460).
- 2025: một đoạn liền **2025-07-03 → 2025-11-23 (144 ngày)**. Các đoạn khác: 2022-12-02→17 (16 ngày), 2022-04-06→13, 2022-10-15→22, 2023-02-25→03-04, 2023-10-31→11-07 (8 ngày), 2024-12-25→30 (6 ngày).
- Thiếu theo tháng 2025: tháng 7 94%, tháng 8–10 100%, tháng 11 77%.

**Nguyên nhân:**
- `label` bị đặt NaN khi ngày `d+1` không có **cả Terra lẫn Aqua** ([src/data/processing/build_labels.py](../src/data/processing/build_labels.py) L9, L88, L95). VERIFIED.
- Nguồn MODIS không có dữ liệu: DATA_GUIDE L127 ghi "MODIS không có vệ tinh nào ... 04/07–16/11/2025", L76 "thiếu 160 ngày". `data/raw/modis_fire/errors.json` có nội dung `{}` → **không có lỗi tải ghi nhận**, nên nhiều khả năng là khoảng trống của nguồn, không phải lỗi pipeline (INFERRED). Nguyên nhân gốc ở phía NASA/nhà cung cấp: UNKNOWN.

**Selection bias:**
- Các tháng bị loại là mùa ít cháy: tỷ lệ dương nhãn Train+Val (2021–2024) tháng 7 1.24%, 8 2.11%, 9 1.18%, 10 1.04%, 11 1.83%, so với tháng 3 6.17% và tháng 4 6.22% (VERIFIED). Do đó Test chỉ còn 221 ngày thiên về mùa cháy cao (tháng 1–6, 12) và tỷ lệ dương 3.86% cao hơn cả năm (INFERRED). PR-AUC phụ thuộc tỷ lệ dương nên **không so sánh trực tiếp** giữa các năm.
- Mô hình **chưa từng được đo** ở tháng 8–10/2025 (UNKNOWN hiệu năng).
- 38 ngày chỉ có 1 vệ tinh bị loại có chủ đích để đồng nhất cách đo (build_labels.py L4–9). Đó là lựa chọn thiết kế, không phải lỗi.

### 1.4 NaN → 0: xảy ra ở đâu, và ba trạng thái dữ liệu

**Vị trí (VERIFIED):**

| Vị trí | Hành vi |
|---|---|
| [src/ai/features/build_dataset.py](../src/ai/features/build_dataset.py) L245–246 | Thượng nguồn **giữ NaN** cho ngày không quan sát (`wide.reindex(...).fillna(0.0)` rồi `.where(observed, np.nan)`) |
| build_dataset.py L128–130 | Thiếu một ngày GFS → NaN, "không coi là không mưa" |
| `src/ai/dataset.py` L356–360 | `n_pixels`, `label`, `frp_max`, `label_nonforest`, `label_lowconf` → `fillna(0.0)` |
| dataset.py L157, L175 (`_causal_past_sum_2d`, `_causal_past_max_2d`) | `np.nan_to_num(..., nan=0.0)` trước khi cộng/max cửa sổ |
| dataset.py L365 | `shift(SATELLITE_OBSERVATION_LAG_DAYS, fill_value=0.0)` |
| dataset.py L136, L482, L519 | `rain_3d` NaN → 0 |
| dataset.py L297 | `rh` NaN → 0 trong bước lấp theo láng giềng (có `fallback_median` từ Train) |
| dataset.py L863–866 | NaN còn lại → median **của Train** (ví dụ `fire_prev_30d` NaN ở 52,900 dòng 2025) |
| dataset.py L186–197 (`_weather_rolling_mean_2d`) | Trung bình trượt có **đếm ô hợp lệ**, không điền 0 — xử lý đúng |

**Feature chịu ảnh hưởng nhiều nhất** (suy từ nguồn L356–360): `fire_history_3d/7d`, `fire_days_3d/7d/14d`, `fire_frp_max_7d`, `nonforest_fire_7d`, `lowconf_fire_7d`, `neighbor_fire_*`, `neighbor_pixels_3d`, `regional_fire_7d` và hai tương tác dùng chúng (`active_fire_persistence`, `neighbor_spread_risk`) — chính nhóm gain cao nhất.

**Ba trạng thái cần phân biệt:**

| Trạng thái | Hiện tại trong dữ liệu train | Hệ quả |
|---|---|---|
| Quan sát được, không có cháy | `0` | đúng |
| Không quan sát (nguồn không có vệ tinh) | NaN thượng nguồn, rồi **thành 0** ở các tổng đã dựng; `fire_prev_30d`/`days_since_fire` giữ NaN → median | model thấy "không cháy" (VERIFIED hành vi; tác động chưa đo → UNKNOWN) |
| Chưa cập nhật (độ trễ hoặc nạp lỗi lúc phục vụ) | **Không có biểu diễn** trong train | khi phục vụ sẽ rơi vào trạng thái 2 → suy giảm im lặng (INFERRED) |

**Bẫy leakage cần ghi nhớ** (VERIFIED): `n_satellites` tại dòng ngày phát `d` mô tả độ phủ của ngày **`d+1`** (build_labels.py L88: map theo `target_day`). Nếu dùng nó làm cờ "đã quan sát" cho feature thì phải dịch (`d-1`, `d-2`), nếu không sẽ rò thông tin tương lai.

### 1.5 Công thức Spatial Precision/Recall/F1/Confusion Matrix

Trích từ [src/ai/training/train.py](../src/ai/training/train.py) L900–945 (`compute_spatial_neighborhood_fields`) và L1082–1153 (`evaluate_spatial_tolerance_predictions`) — VERIFIED:

- `y_true_dilated[i] = 1` nếu ô đó **hoặc bất kỳ ô trong 3×3** có cháy thật. `y_prob_dilated[i] = max` xác suất trong 3×3.
- `tp_pred = Σ(pred_i ∧ y_true_dilated_i)`; `fp_sp = Σ(pred_i ∧ ¬y_true_dilated_i)`; `tp_obs = Σ(y_true_i ∧ pred_dilated_i)`; `fn_sp = Σ(y_true_i ∧ ¬pred_dilated_i)`.
- `Spatial Precision = tp_pred / (tp_pred + fp_sp)` (đơn vị: **cảnh báo**). `Spatial Recall = tp_obs / n_pos` (đơn vị: **ô cháy**). F1 điều hòa hai đại lượng khác đơn vị.
- Ma trận nhầm lẫn xuất ra: `tp = tp_obs`, `fp = fp_sp`, `fn = fn_sp`, `tn = n_neg − fp_sp`. **TP và FP khác đơn vị**, nên TP + FP ≠ số cảnh báo. Ví dụ Hybrid max spatial-F1 (REPORTED): `tp=2831` nhưng `tp_verified_alarms=5219`; 5219 / (5219 + 3517) = 59.74% khớp precision.
- **Không one-to-one**: một vụ cháy có thể "xác thực" tới 9 cảnh báo (mỗi ô trong 3×3 đều có `y_true_dilated=1`); một cảnh báo có thể phủ tới 9 ô cháy. Tỷ lệ nền sau giãn nở: UNKNOWN.

**Đề xuất event-level (matching một-một) và báo cáo riêng cell-level coverage:**
1. Sự kiện cháy = thành phần liên thông 26-lân cận của nhãn (như §1.2); alarm event = thành phần liên thông của ô-ngày `score ≥ τ`.
2. Matching một-một giữa sự kiện cháy và alarm event, theo dung sai cấu hình (ví dụ r ∈ {0, 1} ô, ±0/±1 ngày); dùng ghép tham lam theo độ chồng lấn hoặc Hungarian; mỗi bên được ghép tối đa một lần.
3. Báo cáo: event recall, event precision, FA events/ngày/vùng, phân phối lead time và sai số định vị (khoảng cách ô gần nhất).
4. Báo cáo **riêng** cell-level coverage (độ phủ của cảnh báo lên ô cháy) và pointwise PR-AUC. Không trộn vào một F1 duy nhất.

### 1.6 Thời điểm phát hành, dữ liệu sẵn có, cửa sổ nhãn

| Mốc | Giá trị | Nguồn | Nhãn |
|---|---|---|---|
| Giờ phát hành | 16:00 ICT ngày `d` (09:00 UTC) | DATA_GUIDE L58; implementation_plan L31 | VERIFIED (tài liệu) |
| GFS dùng | Run 00 UTC ngày `d`, bước +9h…+33h = 16:00 `d` → 16:00 `d+1` ICT | `src/ai/features/build_dataset.py` L6; `src/data/ingestion/download_gfs.py` | VERIFIED |
| GFS là gì | URL `noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{stamp}/00/atmos/gfs.t00z.pgrb2.0p25.f{lead:03d}` → **kho lưu trữ file dự báo vận hành (forecast archive)**, không phải reanalysis/hindcast | `download_gfs.py` L36 | VERIFIED |
| GFS có sẵn trước 16:00? | Tài liệu nói "có từ khoảng 12:00 ngày d"; `dataset.py` L15 ghi chú tương tự. Chưa kiểm timestamp thật của đối tượng trên S3 | FEATURE_SELECTION L79 | REPORTED / UNKNOWN |
| Lịch sử cháy | Gồm tới ngày UTC `d-1` (`SATELLITE_OBSERVATION_LAG_DAYS = 2`, `dataset.py` L39) | dataset.py | VERIFIED |
| Nhãn | MODIS ngày **UTC `d+1`** (`target_day = date + 1`); chỉ khi có cả Terra và Aqua | build_labels.py L4–9, L84, L88, L95 | VERIFIED |
| Giờ quan sát của nhãn | Hai lượt bay ban ngày ~10:30 và ~13:30 ICT ngày `d+1` nằm trong cửa sổ dự báo; lượt đêm của `d+1` nằm ngoài, "chấp nhận lệch" | DATA_GUIDE L130 | REPORTED |

**Hiệu chỉnh so với báo cáo audit trước.** Tôi từng nêu lead time khoảng 15–39 giờ (suy từ ranh giới ngày UTC). Con số đúng hơn theo tài liệu là: từ 16:00 ICT `d` tới lượt bay ban ngày ~10:30/13:30 ICT `d+1` là **khoảng 18.5–21.5 giờ** (INFERRED từ giờ bay trong DATA_GUIDE, chưa đo bằng dữ liệu). Con số cũ không chính xác.

**Còn chưa rõ (UNKNOWN):**
- Bảng `pixels` đầu vào có giữ điểm đêm hay không (grep `build_labels.py` không thấy bộ lọc ngày/đêm). Nếu có, nhãn lẫn cả phát hiện ban đêm ngoài cửa sổ.
- `download_gfs.py` L101 ghi chú "GFS v15 chỉ có mây dạng trung bình": cho thấy phiên bản mô hình GFS có thể thay đổi trong 2021–2025 → khả năng drift giữa các năm (chưa kiểm).
- Độ trễ thực của MOD14A1 so với giờ phát hành khi chạy thật (dùng FIRMS NRT hay MOD14A1 khác nguồn train): chưa kiểm.

### 1.7 Phân loại phát hiện

**A. Lỗi / hành vi đã xác nhận (VERIFIED)**
1. Không có đường phục vụ mô hình (không file ngoài training nạp `joblib`/`torch.load`; server hiện có chỉ `/api/health`, `/api/stats`, `/`).
2. Ma trận nhầm lẫn spatial trộn đơn vị (§1.5) và đánh giá spatial không one-to-one.
3. Ngày không quan sát bị gộp thành "không cháy" trong các feature lịch sử cháy dựng ở `dataset.py` (§1.4). *Tác động lên chất lượng dự báo chưa đo.*
4. Số liệu "lead time 15–39 giờ" trong báo cáo audit trước sai (đã sửa ở §1.6).
5. Test 2025 đã bị dùng để thăm dò (quy tắc DATA_GUIDE L61 bị vi phạm bởi tôi).

**B. Hạn chế thiết kế**
- Ô 0.25° (~28 km); nhãn là điểm nhiệt MODIS (DATA_GUIDE L128: 15.9% điểm ngoài Việt Nam, 37.4% điểm còn lại có che phủ cây < 30% trước khi lọc), không phải cháy rừng đã xác nhận.
- Không có chia theo không gian; cùng 460 ô ở Train/Val/Test; `lat_center`, `lon_center` nằm trong feature.
- Lịch sử cháy trễ 2 ngày; 1 seed; DL checkpoint dừng ở epoch 8 (VERIFIED từ `st_cnn_bilstm_single_day_best.pt`).
- Test thiếu tháng 7–11/2025.

**C. Giả thuyết cần kiểm chứng (UNKNOWN)**
- Trần thông tin thật sự (§1.1).
- Hybrid thực sự tốt hơn LightGBM (không CI).
- Xác suất đã hiệu chỉnh có đáng tin trên năm mới (không có Brier/ECE).
- Drift do đổi phiên bản GFS; thiên lệch phát hiện do mây (cloud cover vừa là feature vừa ảnh hưởng khả năng MODIS thấy lửa).
- Việc ép NaN→0 thật sự làm giảm hiệu năng ở các dòng ngay sau khoảng trống.

---

## 2. Recommended commercial product positioning

### 2.1 So sánh ba phương án

Ghi chú: phân tích khách hàng/chi phí dưới đây là **giả thuyết cần xác nhận** bằng phỏng vấn khách hàng; repo không có dữ liệu khách hàng (UNKNOWN). Chi phí chỉ là mức tương đối.

| | A. Dashboard phân tích nguy cơ | B. Ưu tiên tuần tra & giám sát | C. Cảnh báo sớm hỗ trợ quyết định |
|---|---|---|---|
| Khách hàng mục tiêu | Nghiên cứu, tư vấn, đơn vị lập kế hoạch | Hạt kiểm lâm, vườn quốc gia, ban quản lý khu bảo tồn, doanh nghiệp lâm nghiệp | Trung tâm chỉ huy PCCC rừng, đơn vị quản lý tài sản/hạ tầng gần rừng |
| Nhu cầu thực tế (giả thuyết) | Hiểu mô hình rủi ro, xu hướng | Chọn nơi tuần tra có hạn nguồn lực mỗi ngày | Nhận cảnh báo kịp thời, ít báo giả |
| Giá trị nhận được | Bản đồ + thống kê | Danh sách ô/vùng ưu tiên ngày mai, giải thích | Cảnh báo có ngưỡng và lead time |
| Phù hợp mô hình hiện tại | Cao | Trung bình-khá: cần **xếp hạng** tốt (ROC 0.88), không cần xác suất tuyệt đối | Thấp: cần precision/FA đã chứng minh theo sự kiện |
| Yêu cầu dữ liệu & độ chính xác | Thấp | Metric xếp hạng top-k theo ngày, độ tươi dữ liệu | Event-level recall/precision, FA budget, calibration, lead time đã đo |
| MVP | Bản đồ, tra cứu theo ô/ngày, tải CSV | A + bảng xếp hạng theo tỉnh, chi tiết ô, cờ chất lượng dữ liệu, phản hồi "đúng/sai" | B + kênh thông báo, ngưỡng cấu hình, SLA |
| Chi phí phát triển | Thấp | Trung bình | Cao (SLA, giám sát, pháp lý) |
| Chi phí vận hành | Thấp | Thấp-trung bình (job hàng ngày + lưu lịch sử) | Cao (trực, hỗ trợ) |
| Rủi ro thương mại | Hiểu lầm số liệu thành dự báo chắc chắn | Tuần tra sai nơi; cần cam kết là "hỗ trợ ưu tiên" | Báo giả/bỏ sót ảnh hưởng uy tín và trách nhiệm |
| Tiêu chí nghiệm thu pilot | Người dùng truy cập, hiểu giới hạn | Hit-rate@k vượt baseline mạnh nhất với CI; FA events/ngày trong ngân sách khách chọn | Event recall/precision & lead time đạt mức khách xác nhận trong ≥1 mùa khô shadow |

### 2.2 Đề xuất

**Chọn B làm sản phẩm thương mại đầu tiên, phát hành dưới dạng "B-lite" có người giám sát (human-in-the-loop), dùng giao diện của A làm nền.**

Lý do:
- Xếp hạng tương đối phù hợp nhất với năng lực hiện tại (ROC ~0.88; precision/recall tuyệt đối còn yếu).
- Không cần xác suất tuyệt đối mà khách hàng có thể hiểu sai.
- Cho phép thu thập phản hồi và nhãn thật (shadow) mà không phát hành cam kết cảnh báo.

Ràng buộc an toàn (không hạ thấp để dễ bán):
- Hiển thị **mức rủi ro tương đối (tier)**, không hiển thị "xác suất %" cho tới khi calibration được kiểm trên dữ liệu mới.
- Không dùng từ "cảnh báo tự động"/"điều động"; có miễn trừ trách nhiệm rõ ràng.
- Luôn hiển thị độ tươi dữ liệu và cờ suy giảm; không phát dự báo của ngày mới khi thiếu đầu vào bắt buộc (khớp [docs/implementation_plan.md](../docs/implementation_plan.md) L61).
- C chỉ mở khi đạt các tiêu chí event-level ở §8.

---

## 3. Proposed ML serving architecture

### 3.1 Artifact hiện có (VERIFIED, đọc trực tiếp)

| Artifact | Nội dung đã kiểm |
|---|---|
| `models/artifact_manifest.json` | `schema_version=3`; khóa: `feature_names`, `feature_contract`, `lightgbm_training`, `log1p_cols`, `train_statistics`, `data_quality`, `artifacts` (12 mục có `path`, `kind`, `required`, `size_bytes`, `sha256`) |
| `models/lightgbm_single_day.joblib` | dict: `wrapper_params`, `models`, `feature_cols`, `platt_calibration`, `thresholds`, `scale_pos_weight`, `best_iterations`, `preprocessing` (`static_feature_cols`, `dynamic_feature_cols`, `lightgbm_feature_cols`, `dynamic_base_cols`, `seq_len`, `log1p_cols`, `impute_medians`, `scaler_mean`, `scaler_std`, `forecast_horizon_days`, `candidate_selection`) |
| `models/st_cnn_bilstm_single_day_best.pt` | dict: `model_state_dict`, `feature_cols`, `seq_len`, `hidden_dim`, `dropout`, `impute_medians`, `scaler_mean`, `scaler_std`, `platt`, `thresholds`, `spatial_thresholds`, `log1p_cols`, `preprocessing`, `config`, `epoch=8` |
| `models/hybrid_ensemble_single_day.json` | trọng số logit `w=0.6` (LGBM) / 0.4 (DL), Platt thành phần, Platt cuối, ngưỡng, `feature_schema`, `log1p_cols`. **Không** chứa scaler/median (nằm ở artifact thành phần) |
| `models/*_calibration.json` | Platt/ngưỡng riêng từng mô hình |

### 3.2 Những thứ **chưa tồn tại** (không thiết kế API dựa trên chúng)

- **Bộ dựng feature chạy được cho một ngày duy nhất.** `engineer_spatiotemporal_features` trong `src/ai/dataset.py` hoạt động trên panel đầy đủ `(460 ô × nhiều ngày)` cùng đồ thị Queen-8; `src/ai/features/build_dataset.py` là bộ dựng theo lô trên toàn lịch sử từ `data/raw/*`. Chưa có hàm "cho GFS run mới + lịch sử cháy → vector feature của hôm nay" (UNKNOWN khả năng tái dùng nguyên trạng).
- **Nguồn cháy gần thời gian thực.** Train dùng MOD14A1/MYD14A1; chưa có ingest nào cho phục vụ (UNKNOWN nguồn, độ trễ, khác biệt phân phối).
- **Code backend/frontend**: `src/backend/{api,services}` và `src/frontend` không có file trong liệt kê tôi đọc; server hiện có ở `src/platforms/local_server/server.py` và `src/presentation/web/server.py`.
- **Kho lưu lịch sử dự báo**, **model registry**, **giám sát**: không có.

### 3.3 Sơ đồ

```mermaid
flowchart LR
  G["GFS 00Z (AWS)"] --> V
  F["MODIS/FIRMS cháy"] --> V
  S["Static layer<br/>(rừng, độ dốc, lat/lon...)"] --> V
  V["Data Validation<br/>freshness, range, completeness"] --> P
  P["Feature Pipeline<br/>CÙNG module với train"] --> I
  I["Inference<br/>LightGBM (champion)<br/>DL (shadow)"] --> C
  C["Calibration + tiering<br/>(Platt/isotonic đã kiểm)"] --> R
  R["Risk Assessment<br/>score, tier, rank, flags"] --> A
  A["API v1"] --> W["Web Dashboard"]
  R --> H[("Lịch sử dự báo<br/>bất biến")]
  H --> M["Monitoring<br/>(khi có nhãn)"]
```

### 3.4 Quyết định kỹ thuật

| Chủ đề | Đề xuất |
|---|---|
| Nạp mô hình | Registry đọc `artifact_manifest.json`, kiểm `sha256` và `size_bytes` từng mục `required`, nạp `joblib` (LightGBM) và `torch.load` (DL) kèm `preprocessing` bên trong. |
| Hybrid có cần? | **Chưa chứng minh.** Hybrid chỉ hơn LightGBM ~0.010 PR-AUC từ 1 lần chạy, không CI; thêm DL làm tăng phụ thuộc (cần panel 14 ngày) và 3 lớp hiệu chỉnh. **Phục vụ LightGBM làm champion; DL/Hybrid chạy shadow** cho tới khi E8 cho thấy cận dưới CI của Δ > 0 và FA event tốt hơn. |
| Tái dùng schema/scaler | Đọc `static_feature_cols`, `impute_medians`, `scaler_mean/std`, `log1p_cols`, `seq_len` từ `preprocessing` trong artifact; không tính lại từ dữ liệu phục vụ. |
| Nhất quán train–serve | (1) Một module feature dùng chung cho train và serve; (2) **golden test**: dựng lại ≥100 (ô, ngày) từ Val bằng đường phục vụ và so với `x_scaled`/xác suất lúc train (dung sai cố định); (3) kiểm hash thứ tự feature với `feature_contract`; (4) replay lịch sử từ `data/raw` qua đường phục vụ và so khớp. |
| Phát hiện thiếu/lỗi/quá hạn | Mỗi nguồn có `last_updated`, `expected_by`; cờ `gfs_ok`, `fire_history_ok` (độ phủ vệ tinh của `d-1`, `d-2`), tỷ lệ ô đủ dữ liệu. Thiếu đầu vào bắt buộc → trạng thái `degraded`/`withheld`, **không điền 0**. Khớp thiết kế L61 của implementation_plan (giữ bản trước, ghi rõ thời hạn). |
| Version & rollback | Thư mục `models/{model_id}/` bất biến; con trỏ `active`; mỗi dự báo lưu `model_id`, `manifest_sha`, `feature_schema_hash`, `gfs_run_time`, `issued_at`, `pipeline_version` (đã có trong implementation_plan L44). Rollback = đổi con trỏ; so sánh shadow trước khi chuyển. |
| Dự báo theo ngày/ô | Job hàng ngày sau khi GFS 00Z sẵn sàng và trước 16:00 ICT; xuất bảng 460 ô: `raw_score`, `tier`, `rank`, `valid_window`, cờ chất lượng. |
| Lịch sử dự báo | Bảng bất biến phân vùng theo `issue_date`; sau này ghép nhãn thực để giám sát. |
| Hiển thị uncertainty | Tier gắn với **tần suất lịch sử đo được theo tier trên dữ liệu kiểm định**, không dùng xác suất mô hình thô; ghi rõ "nhãn = điểm nhiệt MODIS ban ngày ngày d+1, ô 28 km"; hiển thị khoảng tin cậy khi có. |
| ML vs FWI | `src/ai/pipelines/daily_forecast_pipeline.py` tính FWI theo tỉnh từ Open-Meteo (VERIFIED, không gọi mô hình ML). Hai lớp riêng, nhãn riêng ("Chỉ số vật lý FWI" và "Xếp hạng rủi ro ML"), không trộn điểm; có chế độ xem bất đồng. Lưu ý `ffmc` cũng là đầu vào của ML (tính bởi `src/ai/features/fwi*.py`), nên hai lớp không độc lập hoàn toàn. |

---

## 4. ML improvement experiment backlog

### 4.0 Giao thức đánh giá mới (thay vai trò của Test 2025)

Vì 2025 đã bị thăm dò và trong dữ liệu hiện có không còn năm nào chưa xem:

1. **Tuyên bố Test 2025 là "đã dùng"**: chỉ báo cáo như số tham chiếu lịch sử, không dùng để chọn mô hình/ngưỡng/siêu tham số.
2. **Rolling-origin temporal CV trên 2021–2025**, các fold tiến về phía trước (ví dụ train ≤2022 → val 2023; train ≤2023 → val 2024; train ≤2024 → val 2025). Mọi quyết định (feature, siêu tham số, mô hình, ngưỡng) dựa trên **trung bình các fold**; 2025 chỉ là một fold phát triển.
3. **Spatial leave-region-out** (theo dải vĩ độ/cụm tỉnh) có vùng đệm ≥1 ô vì feature Queen-8 đi qua biên.
4. **Tập niêm phong thật** = dữ liệu **tương lai** thu qua shadow deployment (Phase 3). Cấu hình champion, danh sách metric và quy tắc chấp nhận được **đăng ký trước** (commit hash cấu hình + file tiêu chí) trước khi dữ liệu đến; chỉ chạy đánh giá một lần.
5. **Quy tắc quyết định đăng ký trước**: metric chính (event recall @ ngân sách FA, PR-AUC, Brier), so sánh cặp bằng **block bootstrap theo khối 7 ngày** (vì tự tương quan không-thời gian); chấp nhận chỉ khi cận dưới 95% CI của Δ > 0 **và** không lát cắt mùa/vùng nào kém hơn quá ngưỡng đăng ký.
6. **Ghi nhật ký thí nghiệm** (số lần thử, cấu hình) để điều chỉnh đa so sánh.

### 4.1 Danh sách thí nghiệm theo ưu tiên

| # | Thí nghiệm | Giả thuyết | Dữ liệu cần | Thay đổi | Baseline | Đánh giá | Rủi ro leakage | Chi phí | Chấp nhận / bác bỏ |
|---|---|---|---|---|---|---|---|---|---|
| E0 | Bộ đánh giá event-level + CI | Metric hiện tại không phản ánh vận hành | Dự báo + nhãn (CV) | Module metric mới: gom nhóm sự kiện, matching 1-1, FA events/ngày/vùng, hit-rate@k, calibration, block-bootstrap | Metric pointwise/spatial hiện có | Kiểm thử đơn vị trên dữ liệu tổng hợp có đáp án biết trước | Thấp | Thấp | Pass test tổng hợp; báo cáo lại 3 mô hình hiện có |
| E1 | Baseline mạnh hơn | Mô hình hiện tại chưa vượt baseline đơn giản đủ rõ | Dataset hiện có, CV | Climatology ô-tháng (chỉ Train), persistence, logistic regression ~10 feature, LightGBM 17 feature gốc | LGBM 51 feature | PR-AUC, hit-rate@k, event metrics + CI | Climatology phải fit chỉ trên Train của fold | Thấp | Nếu LGBM 51 không vượt baseline mạnh nhất (CI) → giảm kỳ vọng thương mại |
| E2 | Ngữ nghĩa dữ liệu thiếu | Gộp "không quan sát" thành 0 làm hại dòng ngay sau khoảng trống | `n_satellites` (đã dịch `d-1`, `d-2`), panel | Thêm cờ quan sát; để NaN cho LightGBM; so với điền 0 | Hành vi hiện tại | PR-AUC/event metrics, tách riêng dòng gần khoảng trống | **Cao**: dùng nhầm `n_satellites[d]` (mô tả `d+1`) sẽ rò (§1.4) | Trung bình | Chấp nhận nếu cải thiện ở dòng gần khoảng trống mà không giảm tổng thể |
| E3 | Kiểm tra khả dụng GFS lịch sử | Một số run GFS có thể không có tại giờ phát hành | Thời điểm `LastModified` của đối tượng AWS; mẫu 2021–2025 | Kiểm sẵn có và độ trễ; kiểm drift theo năm (PSI) | — | Tỷ lệ run có trước 16:00 ICT; drift theo năm | Thấp | Thấp | Nếu có run không kịp → định nghĩa lại giờ phát hành hoặc fallback |
| E4 | Kiểm tra tính khả thi lag 2 → 1 ngày | Dữ liệu cháy mới hơn tăng tín hiệu | Dòng thời gian khả dụng của FIRMS NRT/MOD14A1 | Mô phỏng khả dụng thật; không dùng dữ liệu chưa có tại giờ phát hành | lag=2 | Δ PR-AUC dưới CV | **Rất cao** nếu bỏ qua độ trễ thật | Trung bình | Chấp nhận chỉ khi chứng minh khả dụng lúc phát hành |
| E5 | Spatial holdout | Mô hình dựa vào định danh ô (lat/lon, static) | Dataset hiện có | Leave-region-out; ablation `lat_center`, `lon_center` | Split thời gian hiện tại | PR-AUC/event metrics ở vùng chưa thấy | Vùng đệm cho Queen-8 | Trung bình | Nếu rơi mạnh ở vùng mới → chỉ bán cho vùng đã huấn luyện |
| E6 | Calibration | Xác suất không đáng tin khi prevalence đổi | Dự báo CV | Platt vs isotonic vs không; theo mùa; reliability, Brier, ECE | Platt hiện tại | ECE/Brier theo fold & mùa | Fit chỉ trên phần train/val của fold | Thấp | Chỉ hiển thị % nếu ECE trong mức đăng ký |
| E7 | Điểm vận hành & ngân sách FA | Ngưỡng max-F1 không hợp vận hành | Dự báo CV, nhãn | Chọn ngưỡng theo FA events/ngày/vùng và hit-rate@k | Ba ngưỡng hiện tại | Event metrics + CI | Ngưỡng fit trên fold-train | Thấp | Theo ngân sách khách xác nhận |
| E8 | LightGBM vs Hybrid | Hybrid không đáng độ phức tạp | CV | ≥5 seed mỗi mô hình; block bootstrap cặp | LGBM 1 seed | ΔPR-AUC, Δevent recall @FA, CI | Trọng số `w` và Platt chỉ fit trên fold-val | Trung bình | Giữ Hybrid chỉ khi cận dưới CI Δ > 0 và FA tốt hơn; ngược lại bỏ khỏi serving |
| E9 | Bộ feature nhân quả bổ sung | ~+0.01 PR-AUC trong scratch có thể lặp lại | Dataset hiện có | Các nhóm đã thử ở scratch (cửa sổ cháy 30/60/90/365 ngày, lag 2–4 đơn ngày, lân cận, dị thường thời tiết, cùng mùa năm trước) | LGBM 51 | CV + CI, **không** dùng số scratch cũ | Mọi cửa sổ phải dịch ≥2 ngày; prior theo ô chỉ từ Train của fold | Trung bình | Chấp nhận nếu CI Δ > 0 qua các fold |
| E10 | Độ nhạy định nghĩa nhãn | Nhãn ban ngày d+1 không khớp nhu cầu tuần tra | `label`, `label_lowconf`, `window_3d` | So nhãn: ban ngày, 3 ngày, có/không cháy ngoài rừng | `label` | Metric theo từng định nghĩa | Thấp | Thấp | Chọn nhãn khớp quyết định của khách hàng (cần phê duyệt) |
| E11 | Tổng quát hóa theo thời gian/mùa | Hiệu năng khác nhau giữa năm và mùa | CV | Lát cắt năm, tháng, mùa khô/ẩm | — | Bảng lát cắt + CI | Thấp | Thấp | Công bố lát yếu nhất |
| E12 | Độ bền khi đầu vào thiếu/trễ | Suy giảm im lặng | Dataset + mô phỏng | Mô phỏng khuyết GFS, MODIS trễ 1–3 ngày, mất vệ tinh | Không khuyết | Đường cong suy giảm | Thấp | Trung bình | Cờ `degraded` phải kích hoạt trước khi chất lượng rớt dưới sàn |
| E13 | Chẩn đoán trần thông tin | Còn dư địa hay đã chạm nhiễu nhãn | CV | Thử họ mô hình khác, lịch sử dài hơn; feature "oracle" chỉ để chẩn đoán (không triển khai) | LGBM 51 | So sánh độ cải thiện tối đa | Oracle dùng thông tin tương lai nên **cấm** đưa vào mô hình | Trung bình | Nếu mọi hướng hội tụ → chấp nhận trần và đầu tư vào vận hành |

---

## 5. API and dashboard MVP scope

Nền có sẵn (VERIFIED): `src/platforms/local_server/server.py` (FastAPI; `/api/health`, `/api/stats`, `/` phục vụ HTML bản đồ), `src/presentation/web/server.py`, bản đồ Leaflet tĩnh (`web/dataset_preview`, `src/presentation/maps/windy_satellite_map.py`).

**API v1 (đề xuất, chưa tồn tại)**

| Endpoint | Nội dung |
|---|---|
| `GET /api/v1/forecast?date=&bbox=&province=` | Bảng ô: `tier`, `rank`, `raw_score`, `valid_window`, cờ chất lượng, `model_id` |
| `GET /api/v1/cells/{grid_id}` | Chi tiết ô: lịch sử dự báo, lịch sử cháy gần đây, yếu tố đóng góp |
| `GET /api/v1/model` | `model_id`, `manifest_sha`, ngày huấn luyện, mô tả giới hạn |
| `GET /api/v1/health` | Độ tươi từng nguồn (GFS run, ngày MODIS gần nhất), trạng thái `ok/degraded/withheld` |
| `GET /api/v1/fwi` | Lớp FWI riêng, tách khỏi ML |

**Dashboard MVP (phương án B-lite):** bản đồ theo tier; bảng xếp hạng theo tỉnh; chi tiết ô (lịch sử, yếu tố đóng góp); banner chất lượng dữ liệu và độ tươi; lớp FWI có nhãn riêng; mô tả giới hạn (28 km, nhãn MODIS, lead ~18.5–21.5 giờ tới lượt bay); xuất CSV; nút phản hồi "đúng/sai/không rõ".

**Ngoài phạm vi MVP:** thông báo đẩy, tự động điều động, hiển thị xác suất %, SLA thương mại, đa tenant.

---

## 6. Data quality and model monitoring strategy

| Lớp | Kiểm tra | Hành động khi vi phạm |
|---|---|---|
| Nguồn | Độ tươi (GFS run, ngày MODIS), kích thước/lược đồ file | `degraded`/`withheld`, thông báo vận hành |
| Giá trị | Khoảng hợp lệ (RH 0–100, ...), số ô đủ dữ liệu, NaN theo cột | Chặn dự báo cột/ô lỗi; không điền 0 |
| Trạng thái vệ tinh | Máy trạng thái "có/không có nguồn cháy" (như đợt 2025-07→11) | Banner "không thể xác minh bằng quan sát"; không tính chỉ số hiệu năng cho giai đoạn đó |
| Drift đầu vào | PSI từng feature so với `train_statistics` trong manifest | Cảnh báo theo ngưỡng đăng ký từ CV |
| Drift dự báo | Phân phối score, tỷ lệ ô theo tier | Cảnh báo; so với shadow |
| Hiệu năng thực | Hit-rate@k, event recall/precision, FA events/ngày, theo mùa/vùng, sau khi nhãn khả dụng (trễ) | Mở sự cố, cân nhắc rollback |
| Calibration | Reliability/Brier trượt | Khi lệch → tạm ẩn tier dựa trên %, tái hiệu chỉnh trên dữ liệu mới |
| Vận hành | Latency, thành công job, chi phí | SLA nội bộ trước khi cam kết |

---

## 7. Phased implementation roadmap

Mọi tên file dưới đây là **đề xuất tạo mới** trừ khi ghi "đã có". Độ phức tạp: S/M/L tương đối.

### Phase 0 — Sửa vấn đề dữ liệu và đánh giá (ưu tiên: P0)
- Công việc: E0 (event metrics), E1 (baseline), E2 (ngữ nghĩa thiếu), E3 (khả dụng GFS), E6/E7 (calibration, ngưỡng), thiết lập CV + giao thức niêm phong (§4.0), `docs/data_contract.md` (nêu trong implementation_plan, chưa thấy tạo), kiểm giấy phép dữ liệu (GFS/MODIS/WorldCover...).
- File/module: `src/ai/evaluation/event_metrics.py`, `src/ai/evaluation/protocol.py`, `scripts/audit_missingness.py`, `tests/test_event_metrics.py`; chỉnh `src/ai/dataset.py` (chỉ sau phê duyệt).
- Phụ thuộc: không.
- Độ phức tạp: M.
- Acceptance: event metric qua test tổng hợp; bảng baseline + CI; báo cáo ngữ nghĩa thiếu và tác động E2; tỷ lệ run GFS khả dụng trước giờ phát hành; quyết định đăng ký trước.
- Rủi ro: baseline đơn giản gần bằng ML; E2 cho thấy cần làm lại dataset.
- Điều kiện sang Phase 1: kết quả E0–E3 được bạn xem xét; chốt champion (LightGBM) và định nghĩa nhãn (E10).

### Phase 1 — Inference pipeline chạy thực tế (P0)
- Công việc: dựng module feature dùng chung train/serve; registry nạp artifact bằng manifest + SHA; ingest cháy gần thời gian thực (sau E4); lưu lịch sử dự báo; replay lịch sử.
- File/module: `src/ai/serving/feature_builder.py`, `src/ai/serving/model_registry.py`, `src/ai/serving/predictor.py`, `src/ai/serving/validation.py`, `tests/test_serving_consistency.py` (golden test).
- Phụ thuộc: Phase 0 (schema, ngữ nghĩa thiếu), nguồn cháy được xác minh.
- Độ phức tạp: L.
- Acceptance: golden test khớp train (dung sai đăng ký); replay ≥ 90 ngày lịch sử cho kết quả tái lập; input thiếu → `degraded/withheld`.
- Rủi ro: nguồn cháy NRT khác phân phối train; trễ dữ liệu.
- Sang Phase 2: golden test và replay đạt.

### Phase 2 — API và dashboard MVP (P1)
- Công việc: các endpoint §5; dashboard B-lite; lớp FWI tách riêng; phản hồi người dùng.
- File/module: `src/backend/api/forecast.py`, `src/backend/services/forecast_service.py`, mở rộng `src/platforms/local_server/server.py`; frontend trong `src/frontend/`.
- Phụ thuộc: Phase 1.
- Độ phức tạp: M.
- Acceptance: hợp đồng API được kiểm thử; hiển thị đúng độ tươi/cờ suy giảm; không hiển thị % khi chưa qua E6.
- Rủi ro: người dùng hiểu tier là xác suất.
- Sang Phase 3: người dùng thử nội bộ xác nhận hiểu giới hạn.

### Phase 3 — Shadow deployment và pilot (P1)
- Công việc: chạy hàng ngày ≥ 1 mùa khô; thu nhãn thật làm tập niêm phong; giám sát §6; pilot với 1–2 đơn vị, có người duyệt; phỏng vấn khách hàng để xác nhận KPI.
- File/module: `src/monitoring/`, bảng lịch sử + job ghép nhãn.
- Phụ thuộc: Phase 2.
- Độ phức tạp: M–L.
- Acceptance: đánh giá niêm phong một lần theo tiêu chí đăng ký trước; pilot đạt tiêu chí §8.
- Rủi ro: nguồn MODIS lại thiếu dài ngày (như 2025-07→11) khiến không đo được hiệu năng.
- Sang Phase 4: đạt tiêu chí niêm phong và pilot.

### Phase 4 — Commercial readiness (P2)
- Công việc: SLA, quy trình retrain/rollback, hồ sơ giới hạn mô hình, rà soát pháp lý, định giá, hỗ trợ; cân nhắc mở rộng sang C chỉ khi đạt event-level.
- Độ phức tạp: L.
- Acceptance: §8, mục thương mại.
- Rủi ro: pháp lý/trách nhiệm; chi phí vận hành.

---

## 8. Acceptance criteria

Đây là **mục tiêu đề xuất, cần bạn và khách hàng xác nhận**; không có ngưỡng ngành nào được trích dẫn.

| Hạng mục | Tiêu chí đề xuất |
|---|---|
| Đánh giá | Mọi so sánh có CI block-bootstrap; quyết định đã đăng ký trước; tập niêm phong chạy một lần |
| Baseline | Mô hình phục vụ vượt baseline mạnh nhất (E1) với cận dưới CI > 0 trên metric chính |
| Event-level | Event recall và precision (matching 1-1) cùng FA events/ngày/vùng nằm trong mức khách xác nhận cho từng use case |
| Hit-rate@k | Báo cáo theo k của đơn vị tuần tra (khách chọn k) |
| Calibration | Chỉ hiển thị % khi ECE/Brier trong mức đăng ký trên fold mới |
| Dữ liệu thiếu | Mỗi trường hợp thiếu/trễ có cờ và hành vi định trước; không điền 0 im lặng |
| Nhất quán train–serve | Golden test pass; replay lịch sử tái lập |
| Vận hành | Độ tươi, latency, uptime theo SLA đã thỏa thuận trước pilot |
| Giải thích | Mỗi ô-ngày có yếu tố đóng góp và mô tả giới hạn |
| Pilot B | Hit-rate@k vượt baseline; FA trong ngân sách; người dùng xác nhận hữu ích |
| C (sau này) | Chỉ mở khi event recall/precision và lead time đo được trên ≥ 1 mùa khô shadow đạt mức khách xác nhận |

---

## 9. Risk register

| # | Rủi ro | Khả năng / tác động (đánh giá của tôi) | Giảm thiểu |
|---|---|---|---|
| R1 | ML không vượt baseline đơn giản đủ rõ | Trung bình / Cao | E1 sớm; điều chỉnh định vị |
| R2 | NaN→0 làm giảm chất lượng sau khoảng trống | Trung bình / Trung bình | E2; cờ quan sát |
| R3 | Nguồn MODIS thiếu dài ngày lần nữa | Cao / Cao (đã xảy ra 2025-07→11) | Máy trạng thái; không đo hiệu năng ở giai đoạn đó; nguồn dự phòng |
| R4 | Nguồn cháy lúc phục vụ khác train | Trung bình / Cao | E4; replay; kiểm drift |
| R5 | GFS drift do đổi phiên bản mô hình | Chưa biết / Trung bình | E3, PSI theo năm |
| R6 | Hiểu lầm tier là xác suất | Cao / Cao | Chỉ hiển thị tier; E6 trước khi hiển thị % |
| R7 | Báo giả quá tải vận hành | Cao / Cao | Ngân sách FA do khách xác nhận; event metrics |
| R8 | Tổng quát hóa kém sang vùng mới | Chưa biết / Cao | E5; chỉ bán cho vùng đã huấn luyện |
| R9 | Tối ưu quá mức theo Test đã dùng | Cao / Trung bình | Giao thức §4.0; tập niêm phong |
| R10 | Pháp lý/trách nhiệm khi bỏ sót | Trung bình / Cao | Định vị "hỗ trợ"; miễn trừ; human-in-the-loop |
| R11 | Giấy phép dữ liệu (GFS, MODIS, ...) cho dùng thương mại | Chưa biết / Cao | Rà soát trước pilot trả phí |
| R12 | Nhãn MODIS ≠ cháy rừng (đốt đồng trong ô rừng) | Trung bình / Trung bình | E10; đối chiếu số liệu kiểm lâm |
| R13 | Phức tạp Hybrid gây lỗi vận hành | Trung bình / Trung bình | Phục vụ LightGBM; Hybrid shadow |

---

## 10. Các quyết định cần bạn phê duyệt trước khi triển khai

1. Chấp nhận **Test 2025 đã bị dùng** và dùng giao thức §4.0 (rolling CV + tập niêm phong từ dữ liệu tương lai)?
2. Chọn **B-lite** làm sản phẩm đầu tiên (không hiển thị % xác suất, có người duyệt)?
3. Cho phép sửa `src/ai/dataset.py` (ngữ nghĩa dữ liệu thiếu, cờ quan sát) và **dựng lại `dataset.parquet`** khi E2 chứng minh cần thiết?
4. Cho phép train lại để chạy CV (thay thế kết quả Hybrid/LightGBM hiện tại)? Giới hạn tài nguyên (Modal/GPU)?
5. Champion phục vụ ban đầu là **LightGBM**, Hybrid/DL chạy shadow?
6. Định nghĩa nhãn mục tiêu cho sản phẩm (E10): ban ngày d+1, 3 ngày, hay có/không cháy ngoài rừng?
7. Nguồn cháy cho vận hành (MOD14A1 trễ hay FIRMS NRT) và chấp nhận rủi ro khác phân phối?
8. Khách hàng pilot đầu tiên, ngân sách FA và `k` tuần tra do ai xác nhận?
9. Có cho phép rà soát giấy phép dữ liệu và, nếu cần, thay nguồn?
10. Hạ tầng triển khai (nội bộ hay đám mây) và ngân sách vận hành cho shadow ≥ 1 mùa khô?

---

## Câu trả lời cuối: 5 việc quan trọng nhất, theo thứ tự

1. **Thiết lập giao thức đánh giá mới và bộ metric event-level.**
   *Vì sao đầu tiên:* Test 2025 đã bị dùng, metric spatial hiện tại trộn đơn vị, nên mọi cải tiến khác đều không thể được chứng minh nếu chưa có thước đo đáng tin. Việc này không cần train lại.
2. **Làm rõ và sửa ngữ nghĩa dữ liệu thiếu cùng hợp đồng dữ liệu (kể cả kiểm khả dụng GFS lịch sử).**
   *Vì sao:* "Không quan sát" đang bị gộp thành "không cháy" ở nhóm feature gain cao nhất (VERIFIED hành vi), và nguồn MODIS có khoảng trống dài (2025-07→11). Đây là lỗi chắc chắn có thể làm hỏng cả huấn luyện lẫn vận hành.
3. **Chạy baseline mạnh và so sánh LightGBM với Hybrid dưới CV có khoảng tin cậy.**
   *Vì sao:* quyết định thương mại phụ thuộc vào việc ML có vượt baseline đơn giản hay không (heuristic đã đạt PR-AUC 0.152 so với ~0.29), và Hybrid có đáng độ phức tạp không. Kết quả này quyết định cái gì được phục vụ.
4. **Dựng inference pipeline có kiểm tra nhất quán train–serve.**
   *Vì sao:* hiện không có đường phục vụ nào (VERIFIED). Không có pipeline này thì không có sản phẩm, và golden test là thứ duy nhất bảo đảm mô hình phục vụ chính là mô hình đã đánh giá.
5. **Triển khai B-lite ở chế độ shadow với giám sát và phản hồi người dùng.**
   *Vì sao:* tạo ra dữ liệu tương lai làm tập niêm phong, đo được lead time/FA thật, và kiểm chứng nhu cầu khách hàng mà repo hiện không có bằng chứng (UNKNOWN).

Tôi dừng tại đây và chờ phê duyệt trước khi sửa code, thay đổi dữ liệu hoặc train lại.

