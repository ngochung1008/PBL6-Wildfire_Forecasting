# Báo cáo chi tiết — Lưới 0,1°: từ v3 đến v5U (nhãn hợp nhất nhiều vệ tinh + U-Net)

*Phạm vi: toàn bộ chuỗi thí nghiệm S1 → R0–R5 → v5U trên lưới 0,1° (2.793 ô, 2011-01-01 → 2026-12-10). Ngày lập: 2026-12-23. Nhánh `feat/upgrade-model`, chưa commit.*

*Mọi bảng số trong báo cáo được sinh tự động từ các file kết quả JSON trong `data/05_multimodal_fusion/g010/` bằng script, không chép tay. Riêng ba con số được ghi rõ "(log)" lấy từ log chạy.*

---

## 0. Tóm tắt điều hành

**Mục tiêu (theo yêu cầu):** tăng **số lần báo đúng (TP)** sao cho **số lần báo giả (FP)** tăng ít nhất có thể.

**Kết quả chính:**

1. **Nhãn mới LU.** LU gộp mọi cảm biến VIIRS (S-NPP + NOAA-20), lấy cả rừng và đất hoang, và loại các nguồn nhiệt công nghiệp. Nhãn cũ L0 chỉ dùng một vệ tinh "chính" mỗi ngày.
   - Từ 2018, L0 bỏ sót khoảng 40% điểm cháy mà vệ tinh thứ hai thấy (tỷ lệ LU/L0 ≈ 1,8).
   - Huấn luyện trên LU làm PR-AUC(LU) tăng +0,014 → +0,020 ở **cả 2 fold × 3 cửa sổ**, khoảng tin cậy 95% đều > 0 (§5.2).
2. **Mô hình mới v5U.** v5U trộn LightGBM (v5) với một mạng **U-Net** không gian.
   - Ở **cùng số báo giả** với v5, v5U báo đúng thêm **+716 → +1.980 lần** mỗi năm đánh giá, khoảng tin cậy 95% đều > 0 (§5.5).
   - Để đạt **cùng số báo đúng** như v5, v5U cần **ít hơn 2.700 → 6.000 lần báo giả**.
3. **So với v3** (mô hình đang chạy), ở ngưỡng vận hành @FPv5 trên các năm đánh giá:

   | Fold | Năm đánh giá | Báo đúng | Báo giả |
   |---|---|---|---|
   | A | 2023 | **+877 → +2.123** | **−489 → −4.021** |
   | B | 2024 | +35 → +2.728 | 24h: −5.321; 48h: +2.001; 72h: −1.985 |

   PR-AUC(LU) tăng **+0,031 → +0,037** ở cả 6 trường hợp (§5.7).
4. **Cái giá phải trả** (trình bày trung thực ở §5.8 và §8):
   - Độ phủ đám cháy GFA (nguồn kiểm tra độc lập) giảm 4–9 điểm so với v5 khi tính tất cả GFA, nhưng chỉ giảm 1,7–2,9 điểm khi bỏ đất trồng trọt.
   - Phần giảm tập trung ở **Đồng bằng sông Cửu Long** (đốt đồng, không phải cháy rừng).
   - Recall cháy mới của riêng tầng A thấp hơn v3. Tuy vậy, độ phủ cháy mới **của cả hệ thống** (tầng A + B) cao hơn v3 ở 5 trên 6 trường hợp.
5. **Chi phí:** khoảng **0,3 USD Modal** cho toàn bộ phiên (U-Net chạy 3 fold × ~5 phút trên GPU T4). Phần còn lại chạy trên CPU máy.

**Bảng tóm tắt một dòng cho mỗi fold/cửa sổ.** TP/FP là của tầng A trên cả năm đánh giá; v5U dùng ngưỡng @FPv5.

| Fold (năm) | Cửa sổ | v3: TP / FP | v5: TP / FP | **v5U: TP / FP** | PR(LU) v3 → v5 → v5U |
|---|---|---:|---:|---:|---:|
| A (2023) | 24h | 18.675 / 37.596 | 18.400 / 33.282 | **19.552 / 34.561** | 0.383 → 0.398 → **0.420** |
| A (2023) | 48h | 34.918 / 50.113 | 34.977 / 47.140 | **37.041 / 49.624** | 0.480 → 0.496 → **0.517** |
| A (2023) | 72h | 50.209 / 62.406 | 49.794 / 56.930 | **52.244 / 58.385** | 0.534 → 0.550 → **0.570** |
| B (2024) | 24h | 16.563 / 32.144 | 15.993 / 27.304 | **16.598 / 26.823** | 0.363 → 0.377 → **0.396** |
| B (2024) | 48h | 31.970 / 43.154 | 33.868 / 46.278 | **34.698 / 45.155** | 0.469 → 0.482 → **0.501** |
| B (2024) | 72h | 48.532 / 57.980 | 49.390 / 57.140 | **50.589 / 55.995** | 0.532 → 0.544 → **0.563** |

---

## 1. Bài toán và đơn vị đánh giá

| Khái niệm | Định nghĩa |
|---|---|
| Ô | Ô lưới 0,1° × 0,1° (≈ 11 × 11 km) trên đất liền Việt Nam. Có 2.793 ô. Ánh xạ ô ↔ raster 148 × 76 do lớp `Raster` (script 11) đảm nhiệm |
| Ngày dự báo t0 | Ngày phát cảnh báo. Đặc trưng chỉ dùng dữ liệu ≤ t0 cộng dự báo thời tiết (NWP) cho t0+1..t0+k |
| Cửa sổ k | 24h ↔ k = 1, 48h ↔ k = 2, 72h ↔ k = 3. Nhãn cửa sổ: `y_win(t0, ô) = max(y(t0+1), …, y(t0+k))` — có cháy vào **bất kỳ** ngày nào trong k ngày tới |
| Một "lần báo" | Một cặp (t0, ô) có xác suất ≥ ngưỡng (tầng A). Đơn vị đếm TP/FP là **ô-ngày** |
| Hàng đánh giá | Mọi (t0, ô) hợp lệ trong năm đánh giá, chưa lấy mẫu lại (giữ đúng phân phối tự nhiên, tỷ lệ cháy ≈ 2–4%) |
| Hợp lệ | Ngày có nhãn đầy đủ trong toàn bộ cửa sổ (`label_valid`); ngày mất dữ liệu FIRMS bị loại |

**Các fold đánh giá.** Không fold nào nhìn thấy dữ liệu đánh giá khi huấn luyện hoặc chọn ngưỡng.

| Fold | Huấn luyện | Tune (chọn ngưỡng, hiệu chỉnh, trọng số trộn, early stop) | Đánh giá | Vai trò |
|---|---|---|---|---|
| A | 2012-03 → 2021 | 2022 | **2023** | Đánh giá chính 1 |
| B | 2012-03 → 2022 | 2023 | **2024** | Đánh giá chính 2 |
| F5 | 2012-03 → 2025 | 2026-01 → 07 | 2026-10-23 → 12-10 (sau đợt mất dữ liệu FIRMS) | Mô hình triển khai; số liệu chỉ để tham khảo |

*Tập Test 2025–26 đã dùng cho v3 nên không dùng lại để chọn mô hình (tránh rò rỉ).*

---

## 2. Dữ liệu và nhãn

### 2.1 Định nghĩa các nhãn

| Nhãn | Cảm biến | Lớp phủ | Lọc | Số ô-ngày cháy (2011–2026) | Vai trò |
|---|---|---|---|---:|---|
| **L0** (cũ) | Một cảm biến "chính" mỗi ngày (S-NPP, nếu thiếu thì NOAA-20) | Chỉ rừng | confidence n/h, type 0 | 317.160 | Nhãn của v3 |
| L1 | Như L0 | Rừng + đất hoang | như trên | — | Chỉ để kiểm toán |
| **LU** (= L2, mới) | **Mọi VIIRS** (S-NPP ∪ NOAA-20) | Rừng + đất hoang | confidence n/h, type 0, **trừ nguồn công nghiệp** | 469.180 | Nhãn huấn luyện và chấm điểm của v5/v5U |
| L3 | LU ∪ MODIS | Rừng + đất hoang | như trên | 519.110 | Chỉ để kiểm toán |
| GFA | Global Fire Atlas (từ MCD64A1, tới 2026-02-28) | Mọi lớp | Điểm bắt lửa (ignition) | 43.263 | **Kiểm tra độc lập** (không dùng để huấn luyện) |
| GFA không đất trồng | GFA với landcover ≠ "Cropland" | — | — | 30.504 | Kiểm tra độc lập, bỏ đốt đồng |

*Lưu ý: S-NPP ngừng từ 2026-11-02. NOAA-21 chưa được nạp, nên từ ngày đó nhãn chỉ còn một cảm biến (xem §8).*

### 2.2 Số ô-ngày cháy theo năm và nguồn

Cột LU/L0 cho thấy bước nhảy năm 2018, khi NOAA-20 bắt đầu hoạt động:

| Năm | Ngày hợp lệ | L0 | L1 | LU (L2) | L3 | LU/L0 | S-NPP rừng | NOAA-20 rừng | S-NPP nông nghiệp | MODIS rừng+hoang | GFA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2012 | 340 | 22.479 | 25.072 | 25.072 | 28.310 | 1.12 | 22.479 | 0 | 5.629 | 8.414 | 3.894 |
| 2013 | 357 | 24.351 | 27.309 | 27.309 | 30.783 | 1.12 | 24.351 | 0 | 7.132 | 8.095 | 3.408 |
| 2014 | 361 | 29.871 | 33.310 | 33.310 | 37.333 | 1.12 | 29.871 | 0 | 7.891 | 10.751 | 4.231 |
| 2015 | 362 | 30.059 | 33.373 | 33.373 | 37.687 | 1.11 | 30.059 | 0 | 9.030 | 10.204 | 4.748 |
| 2016 | 363 | 26.249 | 29.098 | 29.098 | 33.225 | 1.11 | 26.249 | 0 | 7.844 | 9.251 | 3.749 |
| 2017 | 358 | 15.123 | 17.095 | 17.095 | 19.847 | 1.13 | 15.123 | 0 | 4.266 | 5.296 | 1.938 |
| 2018 | 362 | 18.560 | 20.907 | 29.094 | 31.525 | 1.57 | 18.554 | 11.039 | 5.242 | 6.080 | 2.503 |
| 2019 | 365 | 22.818 | 25.491 | 41.790 | 44.603 | 1.83 | 22.802 | 23.677 | 6.531 | 8.493 | 3.392 |
| 2020 | 360 | 21.269 | 23.898 | 38.947 | 41.602 | 1.83 | 21.263 | 22.237 | 6.730 | 7.936 | 3.193 |
| 2021 | 361 | 18.716 | 21.083 | 35.012 | 37.621 | 1.87 | 18.701 | 19.278 | 5.266 | 6.956 | 2.157 |
| 2022 | 363 | 15.540 | 17.104 | 28.763 | 30.838 | 1.85 | 15.232 | 15.983 | 2.897 | 5.018 | 1.003 |
| 2023 | 365 | 20.410 | 22.756 | 37.267 | 40.343 | 1.83 | 20.352 | 20.458 | 4.788 | 7.972 | 3.054 |
| 2024 | 362 | 19.877 | 22.431 | 36.629 | 40.408 | 1.84 | 19.578 | 20.481 | 6.210 | 8.083 | 2.851 |
| 2025 | 357 | 15.484 | 17.346 | 28.072 | 32.151 | 1.81 | 15.466 | 15.729 | 4.323 | 7.236 | 1.845 |
| 2026 | 291 | 16.354 | 18.533 | 28.349 | 32.938 | 1.73 | 14.815 | 16.438 | 4.877 | 7.133 | 558 |

**Cách đọc:**
- Từ 2018, LU lớn hơn L0 khoảng 1,8 lần. Tức là L0 coi khoảng 45% ô-ngày có cháy thật (được vệ tinh thứ hai thấy) là "không cháy". Một mô hình bị phạt vì báo đúng những ô này sẽ học cách né chúng. (Khoảng 6–7 điểm phần trăm trong số đó là do LU tính thêm đất hoang; phần còn lại, khoảng 38 điểm, do vệ tinh thứ hai.)
- Năm 2012–2017 LU/L0 ≈ 1,12, phần chênh chỉ do thêm đất hoang. Đây là lý do cần đặc trưng `nsens_plan_win` hoặc mô hình chỉ học từ 2018 (§4.1).

### 2.3 Sự kiện cháy mới và độ khớp với nguồn độc lập (2019–2025)

| Nhãn | Số sự kiện cháy mới 2019–25 | Số ô thuộc sự kiện | Tỷ lệ ô được L0 thấy (3×3, ±1 ngày) | Tỷ lệ đám GFA khớp (3×3, ±1 ngày) |
|---|---:|---:|---:|---:|
| L0_primary_forest | 19.057 | 23.345 | 1.000 | 0.621 |
| L2_viirs_union_fw | 21.355 | 27.158 | 0.659 | 0.702 |
| L3_viirs+modis_fw | 21.421 | 27.508 | 0.627 | 0.714 |

**Cách đọc:**
- Chỉ 65,9% ô cháy mới theo LU được L0 thấy, kể cả khi nới ±1 ngày và 3×3 ô.
- GFA (nguồn độc lập, dựa trên ảnh vùng cháy) khớp với LU tốt hơn L0: 0,702 so với 0,621.
- Vì vậy LU gần với "sự thật" hơn.

### 2.4 Cùng một mô hình v3, chấm bằng các nhãn khác nhau (fold B, 2024, 24h)

| Nhãn dùng để chấm v3 | Tỷ lệ dương | PR-AUC | Precision top-N | Recall top-N |
|---|---:|---:|---:|---:|
| L0_primary_forest | 0.0197 | 0.2551 | 0.3095 | 0.3095 |
| L1_primary_forest+wild | 0.0222 | 0.2751 | 0.3415 | 0.3026 |
| L2_viirs_union_fw | 0.0362 | 0.3627 | 0.4895 | 0.2656 |
| L3_viirs+modis_fw | 0.0400 | 0.3780 | 0.5172 | 0.2544 |

**Cách đọc:**
- Precision top-N của v3 tăng từ 0,31 (chấm bằng L0) lên 0,49 (chấm bằng LU). Tức là nhiều "báo giả" của v3 thật ra là cháy mà L0 không ghi.
- Tỷ lệ báo giả của v3 thực chất là cháy theo L3: **30,1%**.

### 2.5 Mốc v3 theo hai nhãn (dùng làm tham chiếu)

| Fold/năm/cửa sổ | PR-AUC (L0) | PR-AUC (LU) | Cov40 (L0) | Cov40 (LU) | GFA40 |
|---|---:|---:|---:|---:|---:|
| A_2023_24h | 0.2895 | 0.3828 | 0.5071 | 0.5175 | 0.1428 |
| A_2023_72h | 0.4355 | 0.5342 | 0.4504 | 0.4423 | 0.1298 |
| B_2024_24h | 0.2551 | 0.3627 | 0.5238 | 0.5313 | 0.1296 |
| B_2024_72h | 0.4200 | 0.5323 | 0.4792 | 0.4741 | 0.1258 |

### 2.6 Kiểm toán dữ liệu đầu vào (script 17)

- Thời tiết và dữ liệu tĩnh đầy đủ; dữ liệu tĩnh không có NaN.
- Đặc trưng trôi mạnh nhất qua mốc 2018: `n_viirs` (1,55, do thêm vệ tinh) và `ff_rate_365d` (0,73).
- Các đoạn không có nhãn: 2025-11-17..19, **2026-08-01 → 09-22 (53 ngày)**, và 48 đoạn ngắn.
- MODIS `vi_age` (tuổi chỉ số thực vật) lên tới 117–133 ngày vào đầu tháng 11/2025. Có một ô biên lên tới 390 ngày.

---

## 3. Các hàm so sánh và thước đo (định nghĩa đầy đủ)

**Ký hiệu chung:**

| Ký hiệu | Ý nghĩa |
|---|---|
| D | Tập ngày đánh giá |
| C | Tập ô |
| y ∈ {0,1} | Nhãn cửa sổ (LU trừ khi ghi khác) |
| p ∈ [0,1] | Xác suất mô hình |
| a ∈ {0,1} | Quyết định báo động: a = 1 ⇔ p ≥ θ |
| 𝟙[·] | Hàm chỉ thị |

### 3.1 Ma trận nhầm lẫn: TP, FP, FN, Precision, Recall, F1

| Đại lượng | Công thức | Ý nghĩa thực tế |
|---|---|---|
| TP (báo đúng) | Σ 𝟙[a = 1 ∧ y = 1] | Ô được báo và thực sự có cháy trong cửa sổ |
| FP (báo giả) | Σ 𝟙[a = 1 ∧ y = 0] | Ô được báo nhưng không cháy |
| FN (bỏ sót) | Σ 𝟙[a = 0 ∧ y = 1] | Ô cháy nhưng không được báo |
| Precision | TP / (TP + FP) | Trong số lần báo, tỷ lệ đúng |
| Recall | TP / (TP + FN) = TP / Σ y | Trong số ô cháy, tỷ lệ được báo |
| F1 | 2·P·R / (P + R) | Cân bằng P và R; dùng để chọn ngưỡng |
| Cảnh báo/ngày | Σ a / \|D\| | Khối lượng công việc cho kiểm lâm |

- Code: `vnfire/eval/metrics.py::binary_report`. Trong `20_g010_v5_policy_eval.py`, các biến `A_tp`, `A_fp`, `A_prec_lu`, `A_recall_lu` tính trực tiếp như trên.
- `A_prec_l0` là cùng tập báo động nhưng chấm bằng nhãn cũ L0, để so với số đã báo cáo cho v3.

### 3.2 PR-AUC (Average Precision)

**Công thức:** sắp xếp các hàng theo p giảm dần, rồi tính

  AP = Σₙ (Rₙ − Rₙ₋₁) · Pₙ,

trong đó Pₙ và Rₙ là precision và recall khi báo n hàng đầu tiên.

- Code: `sklearn.metrics.average_precision_score`, gọi là `ap(y, p)`.
- **Ý nghĩa:** chất lượng xếp hạng ở **mọi** ngưỡng, không phụ thuộc ngưỡng đã chọn. Mô hình ngẫu nhiên có AP ≈ tỷ lệ cháy (0,02–0,04).
- Dùng PR-AUC thay vì ROC-AUC vì dữ liệu mất cân bằng nặng (≈ 97% âm). ROC-AUC che lấp khác biệt ở vùng ngưỡng cao, nơi thực sự phát cảnh báo.
- **PR(LU)** là PR-AUC chấm bằng LU (thước đo chính). **PR(L0)** là cùng điểm số chấm bằng L0, để kiểm tra mô hình không "mất" những gì v3 làm tốt.

### 3.3 Hiệu chỉnh isotonic và ngưỡng F1 (`best_f1_threshold`)

1. **Hiệu chỉnh:** `IsotonicRegression(out_of_bounds="clip").fit(p_tune, y_tune)` học hàm đơn điệu g sao cho g(p) ≈ P(y = 1 | p) trên năm tune.
2. **Ngưỡng F1** (`vnfire/eval/metrics.py::best_f1_threshold`): sắp xếp p_cal = g(p_tune) giảm dần, tính TP và FP cộng dồn và F1 tại mọi ranh giới điểm số **khác nhau**, rồi chọn θ\* = argmax F1.
3. **Áp dụng:** trên năm đánh giá, báo động khi g(p_eval) ≥ θ\*.
   - Ngưỡng được chọn **chỉ trên năm tune**, không nhìn dữ liệu đánh giá.
   - Vì vậy số cảnh báo/ngày ở năm đánh giá có thể lệch so với năm tune.

### 3.4 Ngưỡng "@FPv5" (cùng số báo giả với v5)

**Mục đích:** so sánh công bằng theo yêu cầu "báo đúng tăng, báo giả tăng ít nhất".

**Cách làm** (`20_g010_v5_policy_eval.py`, nhánh `name.endswith("@FPv5")`):
1. Trên năm tune, đếm FP của v5 tại ngưỡng F1 của v5. Gọi là FP_ref.
2. Sắp xếp p_tune của v5U giảm dần, rồi tìm điểm số θ tại đó FP cộng dồn = FP_ref.
3. Áp θ lên năm đánh giá.

**Ý nghĩa:** "nếu đội kiểm lâm chấp nhận đúng mức báo giả như v5 ở năm trước, v5U cho thêm bao nhiêu báo đúng ở năm sau?".

**Ngưỡng triển khai** (`models_v5u/manifest.json`) cho cả hai cách chọn:

| Cửa sổ | θ F1 (sau isotonic) | θ @FPv5 (xác suất trộn thô) |
|---|---:|---:|
| 24h | 0.1926 | 0.1980 |
| 48h | 0.2416 | 0.2248 |
| 72h | 0.2727 | 0.2534 |

### 3.5 dTP@FP và dFP@TP (hàm `tp_fp_at`)

```python
def tp_fp_at(y, p, fp_budget=None, tp_target=None):
    o = argsort(-p)                       # xếp hạng giảm dần
    tp, fp = cumsum(y[o]), cumsum(1 - y[o])
    if fp_budget is not None:             # TP tối đa khi FP ≤ fp_budget
        return tp[last index with fp ≤ fp_budget]
    return fp[first index with tp ≥ tp_target]   # FP tối thiểu để đạt tp_target
```

Mã đầy đủ ở `24_g010_v5_blend_eval.py::tp_fp_at`. Mốc tham chiếu (FP_ref, TP_ref) là số FP và TP của **L2 = v5** tại ngưỡng F1 năm tune, áp lên năm đánh giá.

| Thước đo | Công thức | Cách đọc |
|---|---|---|
| **dTP@FP** | tp_fp_at(y, p_cand, fp_budget = FP_ref) − tp_fp_at(y, p_v5, fp_budget = FP_ref) | Số **báo đúng thêm** khi giữ nguyên số báo giả. Dương là tốt |
| **dFP@TP** | tp_fp_at(y, p_cand, tp_target = TP_ref) − tp_fp_at(y, p_v5, tp_target = TP_ref) | Số **báo giả thay đổi** để đạt cùng số báo đúng. Âm là tốt |

Đây là hai thước đo trực tiếp nhất cho mục tiêu của dự án. Chúng không phụ thuộc vào việc ngưỡng năm tune có "trúng" năm đánh giá hay không.

### 3.6 Bootstrap ghép cặp theo ngày (khoảng tin cậy 95%)

Các ô trong cùng một ngày tương quan mạnh (thời tiết chung), nên **đơn vị lấy mẫu lại là ngày, không phải ô**.

Thuật toán:
1. Rút ngẫu nhiên có hoàn lại |D| ngày.
2. Lấy **tất cả** các hàng của những ngày đó, **cho cả hai mô hình cùng lúc** (ghép cặp, nên loại được biến động do năm khó hoặc dễ).
3. Tính hiệu số thước đo giữa hai mô hình.
4. Lặp lại R lần; CI95 = phân vị 2,5% và 97,5%.

| Hàm | File | R | Dùng cho |
|---|---|---:|---|
| `boot_pr` | `15_g010_v4_screen.py` | 100 | ΔPR-AUC (S1, R2) |
| `boot_ratio` | `15_g010_v4_screen.py` | 300 | ΔCov40, ΔGFA40 (tỷ lệ Σhit / Σn trên các ngày được rút) |
| vòng bootstrap trong `main` | `24_g010_v5_blend_eval.py` | 200 | dTP@FP, dFP@TP, dPR; ngân sách FP và TP được co giãn theo số hàng được rút: FP_ref · (\#hàng rút / \#hàng gốc) |

**Quy tắc đọc:** cận dưới CI > 0 nghĩa là cải thiện có ý nghĩa thống kê. CI cắt qua 0 nghĩa là chưa phân biệt được với nhiễu.

### 3.7 Sự kiện cháy mới và ô "sạch" (`Ctx.clean`, `events_by_day`)

- **Ô sạch tại t0:** trong khối 3×3 quanh ô không có cháy nào trong các ngày t0−6..t0. Công thức: `clean[t] = ¬ dilate(f7[t] > 0, 1)`, với f7 là tổng cháy 7 ngày.
- **Sự kiện cháy mới:** thành phần liên thông (liên thông 8 hướng, `scipy.ndimage.label` với cấu trúc 3×3) của các ô có `y_win = 1 ∧ clean`. Tức là các đám cháy **bùng lên ở nơi trước đó yên tĩnh**. Đây là thứ khó dự báo nhất và hữu ích nhất cho kiểm lâm.
- Một đám nhiều ô kề nhau tính là **1 sự kiện**.

### 3.8 Tầng B: chọn 40 vùng bằng NMS (`nms_order`) và Cov40

Hàm `11b_g010_fresh_coverage_curve.py::nms_order(score, clean, R, nmax = 40)`:
1. Chỉ xét các ô **sạch**, xếp theo xác suất giảm dần.
2. Lấy ô cao nhất làm tâm vùng, rồi **chặn** khối 3×3 quanh nó (non-maximum suppression, bán kính 1).
3. Lấy ô cao nhất tiếp theo chưa bị chặn. Lặp đến khi đủ 40 tâm.
4. Mỗi vùng = khối 3×3 quanh tâm, nên tối đa 360 ô/ngày.

**Cov40** (`coverage_per_day`): Cov40 = Σ_ngày \#{sự kiện mới có ít nhất một ô nằm trong dilate(tâm, 1)} / Σ_ngày \#sự kiện mới.

### 3.9 Độ phủ hệ thống (`cov_new_A`, `cov_new_B40`, `cov_new_system`)

Trong `20_g010_v5_policy_eval.py`, với mỗi ngày:

| Thước đo | Tập báo động | Một sự kiện "được phủ" khi |
|---|---|---|
| `cov_new_A` | A = các ô tầng A (p ≥ θ) | Có ô của sự kiện nằm trong dilate(A, 1) |
| `cov_new_B40` | Z = 40 tâm NMS | Có ô của sự kiện nằm trong dilate(Z, 1) |
| `cov_new_system` | warned = A ∪ dilate(Z, 1) | Có ô của sự kiện nằm trong dilate(warned, 1) |

- **Ô được cảnh báo/ngày** (`warned_cells_day`) = trung bình \|warned\|. Đây là **diện tích** mà hệ thống yêu cầu theo dõi.
- **Lưu ý:** dung sai 3×3 (≈ ±11 km) phản ánh sai số định vị điểm cháy VIIRS (375 m, nhưng có thể lệch ô) và phạm vi tuần tra thực tế.

### 3.10 Recall cháy mới và recall miền Bắc (tầng A)

| Thước đo | Công thức |
|---|---|
| `A_recall_new_lu` | Σ 𝟙[a ∧ y ∧ clean] / Σ 𝟙[y ∧ clean] (tính theo ô, không gộp sự kiện) |
| `A_recall_north_lu` | Σ 𝟙[a ∧ y ∧ ô ∈ NORTH] / Σ 𝟙[y ∧ ô ∈ NORTH], với NORTH là các vùng phía Bắc theo `vnfire.regions` |

### 3.11 Độ phủ GFA (kiểm tra độc lập: `gfa40`, `gfa_cov_system`)

- `gfa40` (`19_g010_v5_label_compare.py::gfa_cov`) = Σ \#{ô GFA nằm trong dilate(Z, 1)} / Σ \#ô GFA. Chỉ tính tầng B (40 vùng).
- `gfa_cov_system` (script 20) = Σ \#{ô GFA nằm trong dilate(warned, 1)} / Σ \#ô GFA. Tính cho cả hệ thống, với dung sai thêm 1 ô quanh vùng cảnh báo.
- Chạy với `G010_GFA=gfa_ign_noncrop.npy` để có bản "không đất trồng".
- **Vì sao quan trọng:** GFA **không** dùng để huấn luyện và dựa trên ảnh vùng cháy chứ không phải điểm nóng. Nếu mô hình chỉ "học thuộc" đặc thù của nhãn VIIRS, độ phủ GFA sẽ giảm. Đây là thước đo chống tự lừa mình.

### 3.12 Tiêu chí chấp nhận (đăng ký trước khi chạy)

| Bước | Ứng viên so với | Điều kiện chấp nhận | Code |
|---|---|---|---|
| R2 (nhãn) | T0 = v3 + đặc trưng v4, học trên L0 | Mỗi fold: ΔPR(LU) có cận dưới > 0 ở ≥ 2/3 cửa sổ **và** mọi cửa sổ có cận dưới ΔCov40 > −0,01 và cận dưới ΔGFA40 > −0,01 | `19_g010_v5_label_compare.py` (verdict) |
| Trộn U-Net | L2 = v5 | Cả 2 fold: dTP@FP có cận dưới > 0 ở ≥ 2/3 cửa sổ **và** dPR có cận dưới > 0 ở mọi cửa sổ | `24_g010_v5_blend_eval.py` (verdict) |
| S1 (đặc trưng) | A_base | ΔPR có cận dưới > 0 và không làm giảm Cov | `15_g010_v4_screen.py` |

---

## 4. Mô hình

### 4.1 LightGBM (v5 = trung bình 2 mô hình)

| Thành phần | Giá trị |
|---|---|
| Cấu hình | `CORE_CONFIGS["regularised"]`, learning rate 0,05, dừng sớm trên năm tune |
| Lấy mẫu âm | NEG_RATE 0,05 khi train, TUNE_RATE 0,102; trọng số vùng α = 0,5 |
| Đặc trưng | Bộ v3 + 33 đặc trưng v4 (lịch sử cháy, khoảng cách tới đám cháy, gió, đất, MODIS), gọi là `A_new` |
| NWP mô phỏng | Thời tiết ERA5 thật + sai số rút từ kho `error_pools_v3_2024`, điều kiện theo (lead, mùa khô, mức mưa). Mô phỏng đúng sai số dự báo khi vận hành |
| **U-cond** | Học trên LU từ 2012, thêm đặc trưng `nsens_plan_win` (= 1 trước 2018-04-01, = 2 sau đó; **đặt = 2 khi vận hành**) để mô hình biết nhãn cũ thiếu vệ tinh |
| **U-2018** | Chỉ học từ 2018-04-01 (giai đoạn đủ 2 vệ tinh) |
| v5 | p = (p_U-cond + p_U-2018) / 2 |

### 4.2 U-Net (mô hình không gian)

| Thành phần | Giá trị |
|---|---|
| Đầu vào | 141 kênh trên raster 148 × 76 (đệm từ 2.793 ô): 85 kênh theo ngày (thời tiết, chỉ số cháy, lịch sử cháy LU, MODIS…) + 18 kênh dự báo mô phỏng t0+1..3 + 3 kênh khí hậu cháy (LOYO) + 32 kênh tĩnh + sin/cos ngày trong năm + mặt nạ đất liền |
| Kiến trúc | U-Net 2D, độ rộng 64, khoảng 1,95 triệu tham số |
| Đầu ra | 3 logit / ô (24h, 48h, 72h), học đồng thời |
| Hàm mất mát | BCE có mặt nạ (chỉ ô đất liền và ngày hợp lệ) |
| Tối ưu | AdamW + OneCycle, lr 1e-3, tối đa 30 epoch, **dừng sớm theo AP trung bình trên năm tune** (patience 6) |
| Phần cứng | Modal T4, khoảng 5 phút mỗi fold |
| Tiền xử lý | log1p cho biến lệch phải; lst kẹp trong 0–60; fp16 trên đĩa (`data/v5/unet/`, 2,82 GB) |

**Lý do chọn U-Net:** LightGBM nhìn từng ô riêng rẽ (chỉ có vài đặc trưng hàng xóm làm sẵn). U-Net nhìn **cả bản đồ**, nên học được mẫu không gian như hướng lan, cụm cháy và ranh giới vùng khô. Hai mô hình sai theo những cách khác nhau, nên trộn có lợi.

### 4.3 Trộn (v5U)

  logit p_v5U = a · logit(p_v5) + b · logit(p_U-Net) + c

- a, b, c fitted bằng hồi quy logistic (C = 1) **trên năm tune**. Code: `24_…::main`, `25_g010_v5u_blend_build.py`.
- Trọng số học được:

| Fold_cửa sổ | a (logit LightGBM) | b (logit U-Net) | c (hệ số chặn) |
|---|---:|---:|---:|
| A_24h | 0.326 | 0.733 | +0.176 |
| A_48h | 0.315 | 0.700 | +0.028 |
| A_72h | 0.316 | 0.676 | +0.000 |
| B_24h | 0.339 | 0.700 | +0.126 |
| B_48h | 0.349 | 0.684 | +0.095 |
| B_72h | 0.375 | 0.660 | +0.066 |
| F5_24h | 0.273 | 0.740 | +0.047 |
| F5_48h | 0.293 | 0.711 | -0.012 |
| F5_72h | 0.341 | 0.658 | -0.068 |

**Cách đọc:**
- U-Net nhận trọng số khoảng 0,66–0,74, LightGBM khoảng 0,27–0,38. Trọng số ổn định giữa các fold, tức là không phải ngẫu nhiên.
- Tổng a + b ≈ 1, tức là hai mô hình được hiệu chỉnh tương đương nhau.

---

## 5. Thí nghiệm và kết quả

### 5.1 S1 — Sàng lọc đặc trưng v4 (học trên L0, fold B 2024)

| Cửa sổ | ΔPR-AUC A_new − A_base [CI95] | ΔTP@k/ngày | ΔCov sự kiện mới tầng A | Số vòng cây | Tỷ trọng gain của đặc trưng mới |
|---|---:|---:|---:|---:|---:|
| 24h (fold B, 2024) | +0.0023 [+0.0005, +0.0041] | +0.0016 [-0.0011, +0.0044] | +0.0092 [+0.0000, +0.0180] | 365 | 0.164 |
| 72h (fold B, 2024) | +0.0018 [+0.0008, +0.0029] | +0.0013 [-0.0007, +0.0030] | +0.0014 [-0.0045, +0.0073] | 467 | 0.093 |

Đặc trưng mới quan trọng nhất (24h):

| Đặc trưng mới (24h) | Tỷ trọng gain |
|---|---:|
| dist_ff_1d | 0.0733 |
| upw_ff_3d | 0.0252 |
| ep_since_start | 0.0151 |
| dist_any_3d | 0.0108 |
| ep_ratio | 0.0089 |
| dist_ff_7d | 0.0065 |

**Mô hình tầng B riêng.** Chúng tôi thử huấn luyện mô hình riêng trên nhãn khối 3×3 cho tầng B. Kết quả **kém hơn** dùng chung xác suất tầng A, ở mọi trường hợp:

| Mô hình tầng B riêng / số vùng | ΔCov sự kiện mới so với v3 [CI95] |
|---|---:|
| 24h B_base N=20 | -0.0353 [-0.0510, -0.0195] |
| 24h B_base N=40 | -0.0368 [-0.0506, -0.0226] |
| 24h B_base N=80 | -0.0461 [-0.0626, -0.0300] |
| 24h B_new N=20 | -0.0326 [-0.0473, -0.0177] |
| 24h B_new N=40 | -0.0357 [-0.0524, -0.0179] |
| 24h B_new N=80 | -0.0359 [-0.0514, -0.0209] |
| 72h B_base N=20 | -0.0307 [-0.0400, -0.0223] |
| 72h B_base N=40 | -0.0498 [-0.0590, -0.0412] |
| 72h B_base N=80 | -0.0465 [-0.0559, -0.0369] |
| 72h B_new N=20 | -0.0207 [-0.0289, -0.0125] |
| 72h B_new N=40 | -0.0502 [-0.0579, -0.0413] |
| 72h B_new N=80 | -0.0438 [-0.0530, -0.0353] |

**Kết luận S1:**
- Đặc trưng mới cho cải thiện nhỏ nhưng có ý nghĩa thống kê (+0,002 PR), nên được giữ.
- Bỏ gió dự báo (fcw) và mô hình tầng B riêng.
- Nút thắt nằm ở **nhãn**, không ở đặc trưng. Đó là lý do chuyển sang bước R2.

### 5.2 R2 — Đổi nhãn L0 → LU (tham chiếu T0 = `A_new` học trên L0; chấm bằng LU)

**Fold A (đánh giá 2023):**

| Ứng viên | Cửa sổ | PR(LU) ứng viên / T0 | ΔPR(LU) [CI95] | ΔPR(L0) [CI95] | Cov40 ứng viên / T0 | ΔCov40(LU) [CI95] | ΔGFA40 [CI95] |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-cond | 24h | 0.3947 / 0.3782 | +0.0165 [+0.0142, +0.0198] | +0.0024 [-0.0010, +0.0071] | 0.527 / 0.518 | +0.0090 [-0.0015, +0.0208] | +0.0037 [-0.0047, +0.0108] |
| U-cond | 48h | 0.4930 / 0.4775 | +0.0155 [+0.0133, +0.0181] | +0.0002 [-0.0025, +0.0033] | 0.480 / 0.471 | +0.0088 [+0.0010, +0.0157] | +0.0091 [+0.0031, +0.0152] |
| U-cond | 72h | 0.5482 / 0.5330 | +0.0152 [+0.0130, +0.0175] | -0.0007 [-0.0037, +0.0017] | 0.444 / 0.442 | +0.0016 [-0.0036, +0.0077] | +0.0128 [+0.0069, +0.0180] |
| U-2018 | 24h | 0.3918 / 0.3782 | +0.0136 [+0.0096, +0.0178] | +0.0003 [-0.0038, +0.0034] | 0.521 / 0.518 | +0.0038 [-0.0058, +0.0139] | +0.0187 [+0.0082, +0.0286] |
| U-2018 | 48h | 0.4910 / 0.4775 | +0.0135 [+0.0110, +0.0165] | -0.0026 [-0.0050, +0.0010] | 0.479 / 0.471 | +0.0083 [-0.0002, +0.0156] | +0.0163 [+0.0102, +0.0231] |
| U-2018 | 72h | 0.5449 / 0.5330 | +0.0119 [+0.0089, +0.0157] | -0.0046 [-0.0083, -0.0010] | 0.450 / 0.442 | +0.0081 [+0.0018, +0.0142] | +0.0185 [+0.0116, +0.0258] |
| v5 = TB(U-cond, U-2018) | 24h | 0.3977 / 0.3782 | +0.0195 [+0.0167, +0.0230] | +0.0054 [+0.0025, +0.0088] | 0.527 / 0.518 | +0.0097 [-0.0003, +0.0193] | +0.0111 [+0.0027, +0.0200] |
| v5 = TB(U-cond, U-2018) | 48h | 0.4960 / 0.4775 | +0.0184 [+0.0164, +0.0211] | +0.0027 [+0.0005, +0.0058] | 0.481 / 0.471 | +0.0098 [+0.0020, +0.0176] | +0.0139 [+0.0069, +0.0217] |
| v5 = TB(U-cond, U-2018) | 72h | 0.5500 / 0.5330 | +0.0170 [+0.0144, +0.0201] | +0.0008 [-0.0024, +0.0038] | 0.449 / 0.442 | +0.0067 [+0.0015, +0.0131] | +0.0164 [+0.0101, +0.0229] |

**Fold B (đánh giá 2024):**

| Ứng viên | Cửa sổ | PR(LU) ứng viên / T0 | ΔPR(LU) [CI95] | ΔPR(L0) [CI95] | Cov40 ứng viên / T0 | ΔCov40(LU) [CI95] | ΔGFA40 [CI95] |
|---|---:|---:|---:|---:|---:|---:|---:|
| U-cond | 24h | 0.3729 / 0.3596 | +0.0132 [+0.0101, +0.0160] | -0.0013 [-0.0041, +0.0018] | 0.548 / 0.536 | +0.0117 [+0.0009, +0.0228] | +0.0084 [+0.0030, +0.0144] |
| U-cond | 48h | 0.4786 / 0.4668 | +0.0118 [+0.0098, +0.0141] | -0.0002 [-0.0028, +0.0022] | 0.505 / 0.500 | +0.0054 [-0.0024, +0.0132] | +0.0049 [-0.0001, +0.0104] |
| U-cond | 72h | 0.5418 / 0.5299 | +0.0120 [+0.0103, +0.0138] | -0.0034 [-0.0061, -0.0018] | 0.483 / 0.478 | +0.0047 [-0.0015, +0.0104] | +0.0022 [-0.0022, +0.0059] |
| U-2018 | 24h | 0.3747 / 0.3596 | +0.0151 [+0.0098, +0.0183] | -0.0033 [-0.0086, +0.0010] | 0.543 / 0.536 | +0.0072 [-0.0061, +0.0193] | +0.0104 [+0.0037, +0.0161] |
| U-2018 | 48h | 0.4782 / 0.4668 | +0.0114 [+0.0088, +0.0138] | -0.0033 [-0.0065, -0.0004] | 0.512 / 0.500 | +0.0125 [+0.0038, +0.0228] | +0.0115 [+0.0051, +0.0176] |
| U-2018 | 72h | 0.5400 / 0.5299 | +0.0102 [+0.0080, +0.0124] | -0.0065 [-0.0092, -0.0040] | 0.488 / 0.478 | +0.0095 [+0.0031, +0.0163] | +0.0032 [-0.0022, +0.0077] |
| v5 = TB(U-cond, U-2018) | 24h | 0.3771 / 0.3596 | +0.0175 [+0.0133, +0.0204] | +0.0004 [-0.0037, +0.0043] | 0.544 / 0.536 | +0.0074 [-0.0039, +0.0177] | +0.0101 [+0.0043, +0.0163] |
| v5 = TB(U-cond, U-2018) | 48h | 0.4818 / 0.4668 | +0.0150 [+0.0127, +0.0172] | +0.0014 [-0.0014, +0.0042] | 0.512 / 0.500 | +0.0121 [+0.0046, +0.0210] | +0.0078 [+0.0030, +0.0129] |
| v5 = TB(U-cond, U-2018) | 72h | 0.5442 / 0.5299 | +0.0143 [+0.0125, +0.0161] | -0.0015 [-0.0039, +0.0002] | 0.484 / 0.478 | +0.0058 [+0.0004, +0.0112] | +0.0029 [-0.0014, +0.0072] |

**Kết quả theo tiêu chí §3.12:**

| Ứng viên | Đạt tiêu chí? |
|---|---:|
| U-cond | ĐẠT |
| U-2018 | ĐẠT |
| v5 = TB(U-cond, U-2018) | ĐẠT |

**Cách đọc:**
- Cả ba ứng viên đều đạt. Bản trung bình (v5) tốt nhất: ΔPR(LU) +0,014 → +0,020.
- PR(L0) gần như không đổi (−0,0015 → +0,0054). Tức là học trên nhãn đầy đủ **không làm hỏng** khả năng bắt những đám cháy mà nhãn cũ đã có.
- GFA40 tăng ở mọi trường hợp; cận dưới CI chỉ chạm nhẹ dưới 0 ở B 72h. Đây là bằng chứng độc lập rằng nhãn mới giúp mô hình tốt thật.

### 5.3 R3 — Thử 12 bộ siêu tham số (fold A, 24h, U-2018)

- 12 cấu hình (sinh với seed 2026) được chấm trên PR năm tune 2022.
- Tốt nhất là hp5 với 0,3194, so với hp0 (cấu hình `regularised` hiện tại) 0,3177; tệ nhất 0,3130.
- Chênh lệch < 0,002 PR, nhỏ hơn biến động bootstrap. Trên năm đánh giá 2023, hp0 lại đứng đầu (0,3918).
- **Quyết định:** giữ cấu hình `regularised`. LightGBM đã gần trần của nó; muốn tăng tiếp cần thông tin mới (không gian), nên chuyển sang U-Net.

### 5.4 Huấn luyện U-Net (run `u1`)

| Fold | Số epoch chạy | Epoch tốt nhất | AP tune 24h | AP tune 48h | AP tune 72h | AP tune TB | Thời gian (phút) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 13 | 6 | 0.3460 | 0.4484 | 0.5032 | 0.4326 | 4.5 |
| B | 13 | 6 | 0.4181 | 0.5142 | 0.5656 | 0.4993 | 5.1 |
| F5 | 12 | 5 | 0.3755 | 0.4849 | 0.5444 | 0.4683 | 5.6 |

Đường học đầy đủ ở Phụ lục A.

**Cách đọc:**
- AP năm tune đạt đỉnh ở epoch 5–6, sau đó giảm dù loss train vẫn giảm (quá khớp). Dừng sớm đã chọn đúng epoch tốt nhất.
- Tổng thời gian GPU khoảng 15 phút.

### 5.5 Trộn — so sánh các ứng viên với v5 (L2), cùng hàng đánh giá

| Ứng viên | Thành phần |
|---|---|
| L2 | v5 (tham chiếu) |
| L4 | Túi 4 LightGBM (L2 + 2 bản seed khác) |
| U | U-Net đơn |
| L2+U | **v5U** |
| L4+U | L4 trộn với U-Net |

**Hiệu số so với L2** (CI95, bootstrap 200 lần theo ngày):

| Fold | Cửa sổ | Ứng viên (so với L2) | dTP@FP [CI95] | dFP@TP [CI95] | dPR-AUC [CI95] |
|---|---:|---:|---:|---:|---:|
| A | 24h | L4 | +41 [-28, +105] | -249 [-548, +257] | +0.0013 [+0.0005, +0.0022] |
| A | 24h | U | +629 [+400, +877] | -2791 [-3920, -1789] | +0.0172 [+0.0126, +0.0220] |
| A | 24h | L2+U | +838 [+617, +1049] | -3492 [-5153, -2544] | +0.0224 [+0.0189, +0.0263] |
| A | 24h | L4+U | +820 [+612, +1054] | -3496 [-5077, -2588] | +0.0225 [+0.0191, +0.0263] |
| A | 48h | L4 | +43 [-10, +214] | -155 [-755, +45] | +0.0015 [+0.0009, +0.0021] |
| A | 48h | U | +966 [+725, +1329] | -3498 [-5327, -2233] | +0.0158 [+0.0122, +0.0208] |
| A | 48h | L2+U | +1355 [+1143, +1637] | -4429 [-6715, -3648] | +0.0214 [+0.0187, +0.0249] |
| A | 48h | L4+U | +1349 [+1139, +1676] | -4475 [-6816, -3753] | +0.0216 [+0.0187, +0.0251] |
| A | 72h | L4 | +77 [-48, +188] | -260 [-528, +378] | +0.0008 [+0.0004, +0.0012] |
| A | 72h | U | +1400 [+1016, +1891] | -4260 [-5618, -2904] | +0.0140 [+0.0107, +0.0181] |
| A | 72h | L2+U | +1980 [+1618, +2375] | -5976 [-7794, -4084] | +0.0202 [+0.0179, +0.0235] |
| A | 72h | L4+U | +1953 [+1594, +2341] | -5883 [-7794, -4090] | +0.0203 [+0.0180, +0.0235] |
| B | 24h | L4 | +123 [+7, +188] | -499 [-651, +33] | +0.0012 [+0.0007, +0.0018] |
| B | 24h | U | +627 [+444, +777] | -2354 [-3920, -1637] | +0.0160 [+0.0128, +0.0187] |
| B | 24h | L2+U | +716 [+556, +862] | -2721 [-4165, -2085] | +0.0191 [+0.0167, +0.0209] |
| B | 24h | L4+U | +738 [+582, +875] | -2796 [-4079, -2052] | +0.0193 [+0.0168, +0.0211] |
| B | 48h | L4 | +61 [-53, +163] | -226 [-657, +168] | +0.0012 [+0.0007, +0.0018] |
| B | 48h | U | +959 [+631, +1213] | -2881 [-5480, -2065] | +0.0162 [+0.0131, +0.0192] |
| B | 48h | L2+U | +1112 [+933, +1333] | -3778 [-6222, -3194] | +0.0197 [+0.0175, +0.0218] |
| B | 48h | L4+U | +1133 [+914, +1347] | -3758 [-6278, -3097] | +0.0196 [+0.0175, +0.0217] |
| B | 72h | L4 | +122 [+14, +238] | -456 [-633, +176] | +0.0012 [+0.0007, +0.0017] |
| B | 72h | U | +1103 [+775, +1358] | -3386 [-4785, -2441] | +0.0153 [+0.0132, +0.0179] |
| B | 72h | L2+U | +1590 [+1265, +1834] | -4777 [-5986, -3800] | +0.0190 [+0.0175, +0.0210] |
| B | 72h | L4+U | +1634 [+1294, +1857] | -4671 [-6083, -3843] | +0.0192 [+0.0178, +0.0211] |

**Kết quả theo tiêu chí §3.12:**

| Ứng viên | Chấp nhận thay L2? |
|---|---:|
| L4 | KHÔNG |
| L2+U | ĐẠT |
| L4+U | ĐẠT |
| U | ĐẠT |

**Cách đọc:**
- **Túi LightGBM (L4)** chỉ thêm +41 → +123 TP, và CI cắt qua 0 ở 4/6 trường hợp. Không đạt: thêm LightGBM không giúp gì.
- **U-Net đơn (U)** đã tốt hơn v5 (+627 → +1.400 TP ở cùng FP).
- **Trộn L2+U** tốt nhất: +716 → +1.980 TP ở cùng FP; để đạt cùng TP cần ít hơn 2.721 → 5.976 FP. Mọi cận dưới CI đều xa 0.
- L4+U ≈ L2+U nhưng tốn gấp đôi số mô hình, nên **chọn L2+U = v5U**.

**Điểm vận hành của từng ứng viên** (ngưỡng F1 năm tune, áp lên năm đánh giá):

| Fold | Cửa sổ | Mô hình | Cảnh báo/ngày | TP | FP | Precision | Recall | PR-AUC (LU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 24h | L2 | 141.6 | 18.400 | 33.282 | 0.3560 | 0.4937 | 0.3977 |
| A | 24h | L4 | 136.6 | 18.105 | 31.749 | 0.3632 | 0.4858 | 0.3991 |
| A | 24h | U | 133.3 | 18.352 | 30.318 | 0.3771 | 0.4924 | 0.4149 |
| A | 24h | L2+U | 145.6 | 19.372 | 33.769 | 0.3645 | 0.5198 | 0.4201 |
| A | 24h | L4+U | 135.5 | 18.640 | 30.800 | 0.3770 | 0.5002 | 0.4202 |
| A | 48h | L2 | 225.6 | 34.977 | 47.140 | 0.4259 | 0.5509 | 0.4960 |
| A | 48h | L4 | 235.1 | 35.822 | 49.751 | 0.4186 | 0.5642 | 0.4975 |
| A | 48h | U | 223.1 | 35.539 | 45.683 | 0.4376 | 0.5598 | 0.5117 |
| A | 48h | L2+U | 237.6 | 37.002 | 49.473 | 0.4279 | 0.5828 | 0.5174 |
| A | 48h | L4+U | 226.7 | 36.129 | 46.390 | 0.4378 | 0.5691 | 0.5175 |
| A | 72h | L2 | 294.0 | 49.794 | 56.930 | 0.4666 | 0.5813 | 0.5500 |
| A | 72h | L4 | 299.0 | 50.305 | 58.221 | 0.4635 | 0.5873 | 0.5508 |
| A | 72h | U | 287.0 | 50.257 | 53.925 | 0.4824 | 0.5867 | 0.5640 |
| A | 72h | L2+U | 299.8 | 51.826 | 57.016 | 0.4762 | 0.6050 | 0.5702 |
| A | 72h | L4+U | 275.6 | 49.602 | 50.455 | 0.4957 | 0.5791 | 0.5703 |
| B | 24h | L2 | 119.6 | 15.993 | 27.304 | 0.3694 | 0.4366 | 0.3771 |
| B | 24h | L4 | 115.4 | 15.768 | 25.994 | 0.3776 | 0.4305 | 0.3784 |
| B | 24h | U | 118.9 | 16.428 | 26.625 | 0.3816 | 0.4485 | 0.3932 |
| B | 24h | L2+U | 122.3 | 16.774 | 27.512 | 0.3788 | 0.4579 | 0.3963 |
| B | 24h | L4+U | 120.6 | 16.665 | 27.005 | 0.3816 | 0.4550 | 0.3964 |
| B | 48h | L2 | 224.5 | 33.868 | 46.278 | 0.4226 | 0.5397 | 0.4818 |
| B | 48h | L4 | 220.9 | 33.607 | 45.260 | 0.4261 | 0.5355 | 0.4830 |
| B | 48h | U | 220.0 | 34.202 | 44.336 | 0.4355 | 0.5450 | 0.4980 |
| B | 48h | L2+U | 202.5 | 32.917 | 39.380 | 0.4553 | 0.5245 | 0.5015 |
| B | 48h | L4+U | 220.8 | 34.463 | 44.374 | 0.4371 | 0.5492 | 0.5014 |
| B | 72h | L2 | 301.8 | 49.390 | 57.140 | 0.4636 | 0.5839 | 0.5442 |
| B | 72h | L4 | 301.7 | 49.483 | 57.027 | 0.4646 | 0.5850 | 0.5454 |
| B | 72h | U | 287.5 | 49.008 | 52.493 | 0.4828 | 0.5794 | 0.5595 |
| B | 72h | L2+U | 280.2 | 48.652 | 50.259 | 0.4919 | 0.5752 | 0.5632 |
| B | 72h | L4+U | 285.7 | 49.165 | 51.677 | 0.4875 | 0.5812 | 0.5634 |

*Lưu ý: ở ngưỡng F1, mỗi mô hình tự chọn khối lượng báo động riêng. Vì thế có trường hợp v5U báo **ít hơn** (B 48h/72h): TP giảm nhẹ nhưng FP giảm mạnh hơn nhiều, precision tăng 3–5 điểm. Để so sánh "cùng khối lượng", hãy dùng dTP@FP ở bảng trên hoặc điểm @FPv5 ở §5.6.*

### 5.6 Đánh giá chính sách đầy đủ: 5 mô hình × 2 fold × 3 cửa sổ

| Mô hình | Mô tả |
|---|---|
| v3 | Mô hình đang chạy |
| T0_newfeat_L0 | v3 + đặc trưng v4, nhãn L0 |
| v5_LU_avg | v5 |
| v5U_blend | v5U ở ngưỡng F1 |
| v5U_blend@FPv5 | v5U ở ngưỡng cùng FP với v5 năm tune |

Mọi mô hình được chấm bằng LU trên cùng hàng đánh giá.

#### 5.6.1 Tầng A (ô nóng), fold A (2023)

| Cửa sổ | Mô hình | PR(LU) | PR(L0) | Cảnh báo A/ngày | TP | FP | Precision (LU) | Precision (L0) | Recall (LU) | Recall cháy mới | Recall miền Bắc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24h | v3 | 0.3828 | 0.2895 | 154.2 | 18.675 | 37.596 | 0.332 | 0.204 | 0.501 | 0.151 | 0.559 |
| 24h | T0_newfeat_L0 | 0.3782 | 0.2834 | 152.3 | 18.592 | 36.999 | 0.334 | 0.206 | 0.499 | 0.153 | 0.563 |
| 24h | v5_LU_avg | 0.3977 | 0.2889 | 141.6 | 18.400 | 33.282 | 0.356 | 0.215 | 0.494 | 0.121 | 0.536 |
| 24h | v5U_blend | 0.4201 | 0.3075 | 142.4 | 19.132 | 32.831 | 0.368 | 0.222 | 0.513 | 0.137 | 0.561 |
| 24h | v5U_blend@FPv5 | 0.4201 | 0.3075 | 148.3 | 19.552 | 34.561 | 0.361 | 0.218 | 0.525 | 0.144 | 0.572 |
| 48h | v3 | 0.4803 | 0.3813 | 233.6 | 34.918 | 50.113 | 0.411 | 0.264 | 0.550 | 0.267 | 0.594 |
| 48h | T0_newfeat_L0 | 0.4775 | 0.3783 | 236.1 | 34.892 | 51.063 | 0.406 | 0.261 | 0.550 | 0.259 | 0.596 |
| 48h | v5_LU_avg | 0.4960 | 0.3810 | 225.6 | 34.977 | 47.140 | 0.426 | 0.269 | 0.551 | 0.224 | 0.572 |
| 48h | v5U_blend | 0.5174 | 0.4003 | 239.2 | 37.139 | 49.915 | 0.427 | 0.268 | 0.585 | 0.251 | 0.607 |
| 48h | v5U_blend@FPv5 | 0.5174 | 0.4003 | 238.1 | 37.041 | 49.624 | 0.427 | 0.269 | 0.583 | 0.249 | 0.606 |
| 72h | v3 | 0.5342 | 0.4355 | 310.2 | 50.209 | 62.406 | 0.446 | 0.294 | 0.586 | 0.338 | 0.623 |
| 72h | T0_newfeat_L0 | 0.5330 | 0.4343 | 316.2 | 50.607 | 64.172 | 0.441 | 0.290 | 0.591 | 0.338 | 0.630 |
| 72h | v5_LU_avg | 0.5500 | 0.4351 | 294.0 | 49.794 | 56.930 | 0.467 | 0.303 | 0.581 | 0.288 | 0.593 |
| 72h | v5U_blend | 0.5702 | 0.4548 | 300.7 | 51.901 | 57.248 | 0.476 | 0.308 | 0.606 | 0.305 | 0.613 |
| 72h | v5U_blend@FPv5 | 0.5702 | 0.4548 | 304.8 | 52.244 | 58.385 | 0.472 | 0.306 | 0.610 | 0.308 | 0.617 |

#### 5.6.2 Tầng A, fold B (2024)

| Cửa sổ | Mô hình | PR(LU) | PR(L0) | Cảnh báo A/ngày | TP | FP | Precision (LU) | Precision (L0) | Recall (LU) | Recall cháy mới | Recall miền Bắc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24h | v3 | 0.3627 | 0.2551 | 134.5 | 16.563 | 32.144 | 0.340 | 0.204 | 0.452 | 0.094 | 0.497 |
| 24h | T0_newfeat_L0 | 0.3596 | 0.2542 | 139.6 | 16.953 | 33.586 | 0.335 | 0.201 | 0.463 | 0.099 | 0.514 |
| 24h | v5_LU_avg | 0.3771 | 0.2546 | 119.6 | 15.993 | 27.304 | 0.369 | 0.218 | 0.437 | 0.072 | 0.482 |
| 24h | v5U_blend | 0.3963 | 0.2680 | 122.3 | 16.774 | 27.512 | 0.379 | 0.223 | 0.458 | 0.078 | 0.477 |
| 24h | v5U_blend@FPv5 | 0.3963 | 0.2680 | 119.9 | 16.598 | 26.823 | 0.382 | 0.225 | 0.453 | 0.077 | 0.473 |
| 48h | v3 | 0.4686 | 0.3575 | 210.4 | 31.970 | 43.154 | 0.426 | 0.271 | 0.509 | 0.177 | 0.532 |
| 48h | T0_newfeat_L0 | 0.4668 | 0.3543 | 212.3 | 32.096 | 43.680 | 0.424 | 0.268 | 0.511 | 0.180 | 0.537 |
| 48h | v5_LU_avg | 0.4818 | 0.3557 | 224.5 | 33.868 | 46.278 | 0.423 | 0.262 | 0.540 | 0.183 | 0.552 |
| 48h | v5U_blend | 0.5015 | 0.3701 | 215.9 | 34.070 | 42.992 | 0.442 | 0.274 | 0.543 | 0.173 | 0.531 |
| 48h | v5U_blend@FPv5 | 0.5015 | 0.3701 | 223.7 | 34.698 | 45.155 | 0.435 | 0.269 | 0.553 | 0.180 | 0.541 |
| 72h | v3 | 0.5323 | 0.4200 | 301.7 | 48.532 | 57.980 | 0.456 | 0.296 | 0.574 | 0.266 | 0.588 |
| 72h | T0_newfeat_L0 | 0.5299 | 0.4172 | 315.3 | 49.573 | 61.737 | 0.445 | 0.289 | 0.586 | 0.273 | 0.604 |
| 72h | v5_LU_avg | 0.5442 | 0.4156 | 301.8 | 49.390 | 57.140 | 0.464 | 0.296 | 0.584 | 0.250 | 0.583 |
| 72h | v5U_blend | 0.5632 | 0.4318 | 280.3 | 48.660 | 50.287 | 0.492 | 0.316 | 0.575 | 0.241 | 0.559 |
| 72h | v5U_blend@FPv5 | 0.5632 | 0.4318 | 301.9 | 50.589 | 55.995 | 0.475 | 0.303 | 0.598 | 0.261 | 0.582 |

#### 5.6.3 Độ phủ hệ thống (tầng A + tầng B), fold A (2023)

| Cửa sổ | Mô hình | Số sự kiện cháy mới | Cov tầng A | Cov tầng B (40 vùng) | Cov hệ thống | Cov GFA (tất cả) | Cov GFA (không phải đất trồng) | Ô được cảnh báo/ngày |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 24h | v3 | 3.314 | 0.259 | 0.518 | 0.656 | 0.673 | 0.760 | 433.5 |
| 24h | T0_newfeat_L0 | 3.314 | 0.267 | 0.518 | 0.651 | 0.684 | — | 432.2 |
| 24h | v5_LU_avg | 3.314 | 0.216 | 0.527 | 0.659 | 0.720 | 0.775 | 427.6 |
| 24h | v5U_blend | 3.314 | 0.216 | 0.546 | 0.667 | 0.626 | — | 421.1 |
| 24h | v5U_blend@FPv5 | 3.314 | 0.224 | 0.546 | 0.668 | 0.631 | 0.749 | 426.1 |
| 48h | v3 | 6.217 | 0.353 | 0.469 | 0.647 | 0.741 | 0.832 | 495.0 |
| 48h | T0_newfeat_L0 | 6.217 | 0.359 | 0.471 | 0.648 | 0.747 | — | 498.2 |
| 48h | v5_LU_avg | 6.217 | 0.321 | 0.481 | 0.643 | 0.778 | 0.838 | 494.4 |
| 48h | v5U_blend | 6.217 | 0.318 | 0.499 | 0.655 | 0.709 | — | 499.4 |
| 48h | v5U_blend@FPv5 | 6.217 | 0.317 | 0.499 | 0.655 | 0.709 | 0.816 | 498.5 |
| 72h | v3 | 8.719 | 0.422 | 0.442 | 0.641 | 0.767 | 0.859 | 553.7 |
| 72h | T0_newfeat_L0 | 8.719 | 0.428 | 0.442 | 0.649 | 0.778 | — | 561.0 |
| 72h | v5_LU_avg | 8.719 | 0.378 | 0.449 | 0.643 | 0.802 | 0.866 | 549.7 |
| 72h | v5U_blend | 8.719 | 0.357 | 0.465 | 0.640 | 0.737 | — | 548.8 |
| 72h | v5U_blend@FPv5 | 8.719 | 0.362 | 0.465 | 0.641 | 0.739 | 0.841 | 552.1 |

#### 5.6.4 Độ phủ hệ thống, fold B (2024)

| Cửa sổ | Mô hình | Số sự kiện cháy mới | Cov tầng A | Cov tầng B (40 vùng) | Cov hệ thống | Cov GFA (tất cả) | Cov GFA (không phải đất trồng) | Ô được cảnh báo/ngày |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 24h | v3 | 2.846 | 0.185 | 0.531 | 0.656 | 0.669 | 0.781 | 423.1 |
| 24h | T0_newfeat_L0 | 2.846 | 0.189 | 0.536 | 0.664 | 0.689 | — | 428.1 |
| 24h | v5_LU_avg | 2.846 | 0.145 | 0.544 | 0.675 | 0.693 | 0.775 | 411.7 |
| 24h | v5U_blend | 2.846 | 0.135 | 0.565 | 0.680 | 0.629 | — | 410.9 |
| 24h | v5U_blend@FPv5 | 2.846 | 0.132 | 0.565 | 0.680 | 0.627 | 0.746 | 408.7 |
| 48h | v3 | 5.314 | 0.267 | 0.502 | 0.639 | 0.729 | 0.832 | 486.1 |
| 48h | T0_newfeat_L0 | 5.314 | 0.271 | 0.500 | 0.645 | 0.738 | — | 487.6 |
| 48h | v5_LU_avg | 5.314 | 0.262 | 0.512 | 0.653 | 0.766 | 0.844 | 501.3 |
| 48h | v5U_blend | 5.314 | 0.231 | 0.523 | 0.645 | 0.712 | — | 493.0 |
| 48h | v5U_blend@FPv5 | 5.314 | 0.242 | 0.523 | 0.647 | 0.715 | 0.822 | 499.7 |
| 72h | v3 | 7.446 | 0.353 | 0.474 | 0.630 | 0.775 | 0.868 | 559.2 |
| 72h | T0_newfeat_L0 | 7.446 | 0.377 | 0.478 | 0.645 | 0.788 | — | 572.4 |
| 72h | v5_LU_avg | 7.446 | 0.331 | 0.484 | 0.640 | 0.799 | 0.870 | 565.7 |
| 72h | v5U_blend | 7.446 | 0.292 | 0.493 | 0.633 | 0.749 | — | 545.6 |
| 72h | v5U_blend@FPv5 | 7.446 | 0.315 | 0.493 | 0.638 | 0.759 | 0.853 | 563.3 |

*"—" nghĩa là không chạy bản GFA không đất trồng cho mô hình đó.*

### 5.7 Hiệu số v5U@FPv5 so với v5 và v3 (tầng A, cả năm đánh giá)

| Fold | Cửa sổ | ΔTP vs v5 | ΔFP vs v5 | TP thêm / FP thêm | ΔTP vs v3 | ΔFP vs v3 | ΔPR(LU) vs v5 | ΔPR(LU) vs v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 24h | +1.152 | +1.279 | 0.90 | +877 | -3.035 | +0.0224 | +0.0373 |
| A | 48h | +2.064 | +2.484 | 0.83 | +2.123 | -489 | +0.0214 | +0.0371 |
| A | 72h | +2.450 | +1.455 | 1.68 | +2.035 | -4.021 | +0.0202 | +0.0360 |
| B | 24h | +605 | -481 | FP giảm | +35 | -5.321 | +0.0192 | +0.0336 |
| B | 48h | +830 | -1.123 | FP giảm | +2.728 | +2.001 | +0.0197 | +0.0329 |
| B | 72h | +1.199 | -1.145 | FP giảm | +2.057 | -1.985 | +0.0190 | +0.0309 |

**Cách đọc theo đúng mục tiêu "báo đúng tăng, báo giả tăng tối thiểu":**

- **Fold B (2024):** v5U tăng báo đúng (+605 → +1.199) **và giảm** báo giả (−481 → −1.145) so với v5. Không phải đánh đổi gì.
- **Fold A (2023):** báo đúng tăng +1.152 → +2.450, báo giả tăng +1.279 → +2.484.
  - Mỗi báo động thêm đúng với tỷ lệ 0,83–1,68 TP trên 1 FP, tức precision biên 45–63%.
  - Mức này **cao hơn** precision trung bình hiện tại (36–47%), nên phần báo thêm "đáng giá" hơn phần đang có.
  - FP tăng ở đây là do ngưỡng chọn trên 2022 làm v5U báo nhiều hơn một chút ở 2023 (+7–13 ô/ngày). Ở cùng FP tuyệt đối (dTP@FP, §5.5), v5U vẫn hơn +838 → +1.980 TP.
- **So với v3:** báo đúng tăng ở 6/6 trường hợp (+35 → +2.728). Báo giả giảm ở 5/6 (−489 → −5.321), chỉ tăng ở B 48h (+2.001, đi kèm +2.728 TP).

### 5.8 Kiểm tra độc lập GFA và theo vùng

| Fold | Cửa sổ | GFA tất cả: v3 / v5 / v5U | GFA không đất trồng: v3 / v5 / v5U |
|---|---|---:|---:|
| A | 24h | 0.673 / 0.720 / 0.631 | 0.760 / 0.775 / 0.749 |
| A | 48h | 0.741 / 0.778 / 0.709 | 0.832 / 0.838 / 0.816 |
| A | 72h | 0.767 / 0.802 / 0.739 | 0.859 / 0.866 / 0.841 |
| B | 24h | 0.669 / 0.693 / 0.627 | 0.781 / 0.775 / 0.746 |
| B | 48h | 0.729 / 0.766 / 0.715 | 0.832 / 0.844 / 0.822 |
| B | 72h | 0.775 / 0.799 / 0.759 | 0.868 / 0.870 / 0.853 |

**Chẩn đoán theo vùng** (24h, độ phủ GFA bởi top-150 ô ∪ 40 vùng; phân tích riêng, số từ log):

| Vùng | v5 | v5U | Nhận xét |
|---|---:|---:|---|
| Đồng bằng sông Cửu Long (fold B) | 0,361 | 0,234 | Giảm mạnh nhất |
| Đồng bằng sông Cửu Long (fold A) | 0,347 | 0,166 | Giảm mạnh nhất |
| Tây Bắc (fold B) | 0,781 | 0,708 | Giảm vừa |
| Nam Trung Bộ, Tây Nguyên | — | +2 → +4 điểm | Tăng |

**Cách đọc:**
- Khoảng 30% điểm bắt lửa GFA nằm trên đất trồng trọt (16.025 / 53.047 trong cửa sổ phân tích), chủ yếu là đốt rơm rạ ở ĐBSCL.
- U-Net học rằng những đám này không phải "cháy rừng hay đất hoang" theo nhãn LU, nên ít cảnh báo ở đó. Đây là **hành vi đúng với định nghĩa nhãn**.
- Tuy vậy, nếu kiểm lâm ĐBSCL quan tâm tới cháy rừng tràm (U Minh), cần theo dõi riêng (§8).
- Khi bỏ đất trồng, mức giảm GFA so với v5 chỉ còn 1,7–2,9 điểm, và so với v3 chỉ còn 1,0–1,8 điểm (trừ B 24h: 3,5 điểm).

### 5.9 Sau đợt mất dữ liệu (fold F5, 2026-10-23 → 12-10, chỉ tham khảo)

| Cửa sổ | Số ngày | PR(LU) v5 (chỉ LightGBM) | **PR(LU) v5U** | v5U @F1: cảnh báo/ngày, TP, FP | v5U @FPv5: cảnh báo/ngày, TP, FP |
|---|---:|---:|---:|---|---|
| 24h | 49 | 0.210 | **0.259** | 35.3, 565, 1.167 | 36.7, 585, 1.211 |
| 48h | 48 | 0.285 | **0.333** | 63.4, 1.213, 1.832 | 72.9, 1.303, 2.198 |
| 72h | 47 | 0.313 | **0.363** | 90.0, 1.769, 2.459 | 97.4, 1.874, 2.704 |

*v3 trên cùng các ngày (log): PR(LU) 0,195 (24h), 0,304 (72h).*

**Cách đọc:**
- Mùa này ít cháy và từ 2026-11-02 nhãn chỉ còn NOAA-20, nên PR thấp hơn hẳn các năm đánh giá.
- Thứ tự giữa các mô hình vẫn giữ: v5U > v5 > v3, chênh +0,05 PR.
- Mô hình F5 chính là gói triển khai.

---

## 6. Chính sách cảnh báo vận hành (tầng A và tầng B)

| Tầng | Câu hỏi trả lời | Cách tạo | Khối lượng/ngày (đánh giá) | Đối tượng |
|---|---|---|---|---|
| **A — Ô nóng** | "Ô nào khả năng cháy cao nhất trong 24/48/72h tới?" | Mọi ô có xác suất ≥ θ (§3.3–3.4) | 120–150 ô (24h), 200–240 (48h), 280–305 (72h) | Tuần tra, chốt chặn tại chỗ |
| **B — Vùng cháy mới** | "Đám cháy **mới** dễ bùng ở đâu, nơi chưa có cháy 7 ngày qua?" | 40 vùng 3×3 chọn bằng NMS trên ô sạch (§3.8) | 40 vùng (≤ 360 ô) | Cảnh giác sớm ở nơi đang yên tĩnh |
| Hệ thống | — | Hợp của A và B | 410–570 ô | — |

- Tầng A thiên về nơi **đang** cháy hoặc vừa cháy (dễ đoán, precision cao). Tầng B bù phần cháy **mới**: Cov tầng B 0,46–0,57, so với tầng A 0,13–0,36 (v5U@FPv5).
- **Hiện không có tầng C.** Có thể bổ sung một tầng theo tỉnh hoặc vùng, ở thang mùa và tuần (chỉ số nguy cơ tổng hợp), để phục vụ lập kế hoạch nhân lực.

**Gói triển khai** `data/05_multimodal_fusion/g010/models_v5u/` gồm:
- 6 file LightGBM (U-cond và U-2018 × 3 cửa sổ).
- `unet_u1_F5.pt` và `unet_model_definition.py`.
- `manifest.json`: trọng số trộn, bảng isotonic, hai loại ngưỡng, thông số tầng B.

**Khi vận hành:**
- Đặt `nsens_plan_win = 2`.
- Tính lại các đặc trưng lịch sử cháy trên nhãn LU mỗi ngày.

---

## 7. Chi phí tính toán

| Hạng mục | Nơi chạy | Thời gian | Chi phí |
|---|---|---|---|
| Kiểm toán nhãn và dữ liệu, dựng nhãn LU, đặc trưng v4 trên LU | CPU máy | Vài chục phút | 0 |
| Huấn luyện LightGBM (U-cond, U-2018, seed, 12 HP) × fold A/B/F5 | CPU máy | Vài giờ | 0 |
| Xuất tensor U-Net (2,82 GB) và tải lên volume Modal | CPU máy → Modal | Khoảng 15 phút | Không đáng kể |
| Huấn luyện U-Net 3 fold | Modal T4 | Khoảng 15 phút GPU | Khoảng 0,15 USD |
| Thử nghiệm nhỏ (smoke) và các tác vụ Modal trước | Modal | — | Khoảng 0,15 USD |
| **Tổng phiên** | | | **Khoảng 0,3 USD (còn khoảng 5,2 USD)** |

---

## 8. Hạn chế và rủi ro

1. **Chỉ 2 năm đánh giá độc lập** (2023, 2024). Năm 2025–26 đã dùng cho v3, và giai đoạn sau đợt mất dữ liệu quá ngắn (≈ 49 ngày, mùa ít cháy).
2. **Mất cảm biến S-NPP từ 2026-11-02.** Nhãn LU hiện chỉ còn NOAA-20, nên tỷ lệ cháy được ghi nhận giảm, gây trôi nhãn và trôi đặc trưng lịch sử. Cần nạp NOAA-21 (đã có `FIRMS_MAP_KEY`).
3. **ĐBSCL và đất trồng:** độ phủ GFA giảm. Nếu mục tiêu mở rộng sang đốt đồng hoặc rừng tràm, cần nhãn hoặc tầng riêng.
4. **Recall cháy mới của riêng tầng A** của v5/v5U thấp hơn v3 (ví dụ 0,144 so với 0,151 ở A 24h; 0,077 so với 0,094 ở B 24h). Hệ thống bù lại nhờ tầng B. Vận hành cần dùng **cả hai tầng**.
5. **Ngưỡng chọn trên năm trước** có thể lệch khối lượng ±5–10% ở năm sau (§5.7, fold A). Nên theo dõi cảnh báo/ngày hằng tháng và hiệu chỉnh lại khi cần.
6. **Dự báo thời tiết là mô phỏng** (ERA5 + sai số). Sai số NWP thực có thể khác, nên cần chạy song song (shadow mode) để xác nhận.
7. U-Net mới chạy **một seed**. Ensemble nhiều seed có thể tăng thêm nhưng tốn GPU.

---

## 9. Bước tiếp theo đề xuất

| Ưu tiên | Việc | Nơi chạy | Ước chi phí |
|---|---|---|---|
| 1 | Nạp NOAA-21 NRT (từ 2026-11) vào nhãn LU | Modal CPU (I/O) | < 0,1 USD |
| 2 | Tích hợp v5U vào pipeline vận hành: đặc trưng LU hằng ngày, suy luận U-Net trên CPU (≈ 1 giây/ngày), `nsens_plan_win` = 2 | CPU | 0 |
| 3 | Chạy song song (shadow mode) từ 2027-01-01, so v3 và v5U hằng tuần bằng các hàm ở §3 | CPU | 0 |
| 4 | Theo dõi hằng tháng: cảnh báo/ngày, precision, Cov GFA không đất trồng, ĐBSCL | CPU | 0 |
| 5 | (Tuỳ chọn) U-Net 3 seed và trộn | Modal T4 | Khoảng 0,3 USD |
| 6 | (Tuỳ chọn) Tầng C theo tỉnh, thang tuần | CPU | 0 |

---

## Phụ lục A — Đường học U-Net theo epoch

★ = epoch được chọn (AP trung bình năm tune cao nhất).

| Fold | Epoch | Loss train | AP tune 24h | AP tune 48h | AP tune 72h | TB |
|---|---:|---:|---:|---:|---:|---:|
| A | 0 | 0.2025 | 0.2965 | 0.4048 | 0.4599 | 0.3871 |
| A | 1 | 0.1249 | 0.3295 | 0.4323 | 0.4869 | 0.4162 |
| A | 2 | 0.1210 | 0.3357 | 0.4375 | 0.4948 | 0.4227 |
| A | 3 | 0.1190 | 0.3423 | 0.4436 | 0.4994 | 0.4285 |
| A | 4 | 0.1179 | 0.3434 | 0.4431 | 0.4969 | 0.4278 |
| A | 5 | 0.1168 | 0.3368 | 0.4380 | 0.4939 | 0.4229 |
| A | 6 | 0.1156 | 0.3460 | 0.4484 | 0.5032 | 0.4326 ★ |
| A | 7 | 0.1145 | 0.3425 | 0.4408 | 0.4940 | 0.4258 |
| A | 8 | 0.1122 | 0.3358 | 0.4332 | 0.4875 | 0.4188 |
| A | 9 | 0.1091 | 0.3307 | 0.4242 | 0.4769 | 0.4106 |
| A | 10 | 0.1054 | 0.3247 | 0.4166 | 0.4691 | 0.4035 |
| A | 11 | 0.1003 | 0.3153 | 0.4002 | 0.4507 | 0.3887 |
| A | 12 | 0.0945 | 0.3073 | 0.3862 | 0.4323 | 0.3753 |
| B | 0 | 0.2141 | 0.3669 | 0.4697 | 0.5198 | 0.4521 |
| B | 1 | 0.1262 | 0.3997 | 0.4995 | 0.5511 | 0.4834 |
| B | 2 | 0.1210 | 0.4077 | 0.5060 | 0.5604 | 0.4914 |
| B | 3 | 0.1190 | 0.4143 | 0.5105 | 0.5630 | 0.4959 |
| B | 4 | 0.1181 | 0.4084 | 0.5084 | 0.5634 | 0.4934 |
| B | 5 | 0.1171 | 0.4132 | 0.5101 | 0.5643 | 0.4958 |
| B | 6 | 0.1160 | 0.4181 | 0.5142 | 0.5656 | 0.4993 ★ |
| B | 7 | 0.1145 | 0.4148 | 0.5112 | 0.5624 | 0.4961 |
| B | 8 | 0.1125 | 0.4112 | 0.5045 | 0.5567 | 0.4908 |
| B | 9 | 0.1097 | 0.4075 | 0.4986 | 0.5488 | 0.4850 |
| B | 10 | 0.1059 | 0.3949 | 0.4826 | 0.5319 | 0.4698 |
| B | 11 | 0.1012 | 0.3899 | 0.4736 | 0.5214 | 0.4617 |
| B | 12 | 0.0955 | 0.3824 | 0.4594 | 0.5055 | 0.4491 |
| F5 | 0 | 0.1826 | 0.3474 | 0.4607 | 0.5205 | 0.4428 |
| F5 | 1 | 0.1267 | 0.3666 | 0.4736 | 0.5335 | 0.4579 |
| F5 | 2 | 0.1239 | 0.3691 | 0.4768 | 0.5355 | 0.4605 |
| F5 | 3 | 0.1225 | 0.3687 | 0.4770 | 0.5379 | 0.4612 |
| F5 | 4 | 0.1219 | 0.3758 | 0.4827 | 0.5423 | 0.4669 |
| F5 | 5 | 0.1207 | 0.3755 | 0.4849 | 0.5444 | 0.4683 ★ |
| F5 | 6 | 0.1197 | 0.3744 | 0.4818 | 0.5426 | 0.4663 |
| F5 | 7 | 0.1185 | 0.3736 | 0.4813 | 0.5417 | 0.4656 |
| F5 | 8 | 0.1169 | 0.3735 | 0.4802 | 0.5382 | 0.4640 |
| F5 | 9 | 0.1145 | 0.3675 | 0.4723 | 0.5314 | 0.4571 |
| F5 | 10 | 0.1115 | 0.3666 | 0.4697 | 0.5271 | 0.4545 |
| F5 | 11 | 0.1078 | 0.3584 | 0.4585 | 0.5148 | 0.4439 |

## Phụ lục B — Script và file kết quả

| Bước | Script (`ml_pipeline/06_grid010/`) | Kết quả (`data/05_multimodal_fusion/g010/`) |
|---|---|---|
| Kiểm toán nguồn nhãn | `16_g010_label_sources_audit.py` | `g010_label_sources_audit.json` |
| Kiểm toán dữ liệu | `17_g010_data_inventory_audit.py` | `g010_data_inventory.json` |
| Dựng nhãn LU và đặc trưng lịch sử | `18_g010_build_lu_labels.py` | `data/v5/cube/feat_lu/`, `data/v5/cube/labels_lu/` |
| Đặc trưng v4 trên LU | `14_g010_v4_build_features.py` (`G010_LABEL=lu`) | `data/v5/cube/v4feat_lu/` |
| Huấn luyện và sàng lọc LightGBM | `15_g010_v4_screen.py` (`G010_LABEL`, `V4SCREEN_FOLD`, `G010_SAVE_MODEL`) | `runs_v4screen*/`, `g010_v4_screen.json` |
| So sánh nhãn (R2) | `19_g010_v5_label_compare.py` | `g010_v5_label_compare*.json` |
| Đánh giá chính sách | `20_g010_v5_policy_eval.py` (`G010_GFA`, `G010_POL_MODELS`, `G010_POL_OUT`) | `g010_v5_policy_eval*.json` |
| Đóng gói v5 | `21_g010_v5_package.py` | `models_v5/` |
| Xuất tensor U-Net | `22_g010_v5_unet_export.py` | `data/v5/unet/` |
| Huấn luyện U-Net (Modal) | `23_g010_v5_unet_modal.py` | `runs_unet/u1_{A,B,F5}.pkl/.pt` |
| Đánh giá trộn | `24_g010_v5_blend_eval.py` | `g010_v5_blend_eval.json` |
| Dựng trộn | `25_g010_v5u_blend_build.py` | `runs_*_lu/A_new+blendU_*.pkl`, `g010_v5u_blend_weights.json` |
| Đóng gói v5U | `26_g010_v5u_package.py` | `models_v5u/` |

**Lệnh tái lập chính:**

```bash
env/Scripts/python.exe -m modal run ml_pipeline/06_grid010/23_g010_v5_unet_modal.py --folds A,B,F5 --epochs 30 --tag u1
env/Scripts/python.exe ml_pipeline/06_grid010/24_g010_v5_blend_eval.py u1
env/Scripts/python.exe ml_pipeline/06_grid010/25_g010_v5u_blend_build.py
env/Scripts/python.exe ml_pipeline/06_grid010/20_g010_v5_policy_eval.py
env/Scripts/python.exe ml_pipeline/06_grid010/26_g010_v5u_package.py
```
