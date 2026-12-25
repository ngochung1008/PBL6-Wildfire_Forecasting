# Lưới 0,1° — Kết quả Test thật 2025–2026: E9 so với v5U, v5 và v3

Ngày 24/12/2026 · nhánh `feat/upgrade-model` · đơn vị chấm: **ô 0,1° × ngày** · nhãn chính LU (VIIRS S-NPP ∪ NOAA-20, rừng + đất hoang).
Scripts: `15_g010_v4_screen.py` và `33_g010_arch_zoo_modal.py` (fold T), `40_g010_test_2025_26_eval.py`, `41_g010_test_2025_26_detail.py`.
Báo cáo liên quan: [GRID010_V3_FINAL_TEST_REPORT.md](GRID010_V3_FINAL_TEST_REPORT.md) (lần chấm Test đầu tiên, của v3), [GRID010_V7_SCREENING_REPORT.md](GRID010_V7_SCREENING_REPORT.md) (chọn E9).

---

## 0. Tóm tắt

| Câu hỏi | Kết quả |
|---|---|
| E9 trên Test 2025–26 (Precision / Recall / PR-AUC, tầng A, ngưỡng F1) | 24h **0,377 / 0,399 / 0,359** · 48h **0,427 / 0,496 / 0,458** · 72h **0,458 / 0,552 / 0,516** |
| E9 trên toàn bộ 4 năm ngoài mẫu 2023–2026 | 24h **0,376 / 0,452 / 0,388** · 48h **0,439 / 0,529 / 0,489** · 72h **0,475 / 0,574 / 0,547** |
| E9 có hơn v5U không? | **Có, nhỏ nhưng chắc chắn.** PR-AUC +0,004 ở cả 3 cửa sổ, 2025 và 2026 tách riêng cũng vậy; cả 9 khoảng tin cậy 95% đều > 0. Ở cùng số báo giả với v5U: thêm **+276 / +438 / +623** lần báo đúng trong 2025–26 (+0,9% → +1,2%). |
| E9 so với v3 (mô hình cũ) | PR-AUC **+0,04** ở cả 3 cửa sổ. Ở cùng số báo giả với v3: thêm **+2.481 / +4.089 / +5.766** lần báo đúng (+7,9% → +10,7%). |
| Kết quả có khớp với 2023–2024 không? | Có. Mức tăng so với v5U trên Test (+0,0040..+0,0044) nằm trong khoảng đã thấy ở 2023–24 (+0,0019..+0,0049). |
| Vì sao PR-AUC 2025–26 thấp hơn 2023–24? | Chủ yếu vì **2025 ít cháy** (tỉ lệ ô-ngày cháy 2,8% so với 3,6%). Độ nâng so với đoán ngẫu nhiên (lift) vẫn giữ: 12,2× năm 2025, so với 11,6× năm 2023. |
| Tiêu chí bàn giao cũ (nhãn L0) | **Đạt**: PR-AUC 24h 0,247 (cần ≥ 0,207); precision 0,285 (cần ≥ 0,249). v3: 0,229 và 0,284. |
| Điểm yếu | Độ phủ GFA thấp nhất trong 4 mô hình (bỏ đất trồng: 61% so với 65% của v5U ở 24h). Tầng A gần như không báo ở Đông Nam Bộ và ĐBSCL. Mùa mưa (5–8) PR-AUC chỉ 0,15–0,20. Sau khi S-NPP ngừng (11/2026), PR-AUC giảm. |

---

## 1. Thiết lập

### 1.1 Chia dữ liệu

Bản E9 trong `shared/` (fold F5) đã học đến hết 2025 và dùng 2026-01..07 để tune, nên **không chấm được** trên 2025–26. Vì vậy dựng một fold riêng, **fold T**, chia đúng như lần chấm Test của v3:

| Fold | Học | Tune (dừng sớm, trọng số trộn, hiệu chỉnh, ngưỡng) | Chấm |
|---|---|---|---|
| A | 2012-03 → 2021 | 2022 | 2023 |
| B | 2012-03 → 2022 | 2023 | 2024 |
| **T** | **2012-03 → 2023** | **2024** | **2025-01-01 → 2026-12-10** (Test thật) |

- Ở fold T, Test chỉ được dự báo, không dùng để học hay chỉnh bất cứ gì.
- "Toàn bộ 2023–2026" = gộp năm chấm của A, B và T. Mỗi năm được chấm bằng một mô hình chưa từng thấy năm đó.

### 1.2 Mô hình so sánh

| Mô hình | Thành phần | Nhãn khi học |
|---|---|---|
| **v3** | LightGBM WBNnR (bản v3 đã chấm Test) | L0 (1 vệ tinh, chỉ rừng) |
| **v5** | Trung bình 2 LightGBM: U-cond + U-2018 | LU |
| **v5U** | v5 trộn logit với 1 U-Net (u1) | LU |
| **E9** | v5 trộn logit với trung bình 9 U-Net (unet ×3, unet:tol ×3, m1s ×3) | LU |

- u1 gốc chưa từng train trên fold T, nên v5U ở fold T dựng bằng U-Net `unet` seed 1 của script 33. Đây là bản tái tạo u1: cùng mã, cùng công thức; ở fold B, tune AP là 0,5000 so với 0,4993 của u1.
- Ở fold A và B dùng đúng v5U và E9 đã lưu.

### 1.3 Cách chấm

- **Nhãn:** LU theo cửa sổ: ô-ngày (t0, ô) là dương nếu có cháy LU trong t0+1..t0+k (k = 1, 2, 3). Có chấm thêm theo nhãn cũ L0.
- **Hàng chấm:** mọi ô × mọi ngày có nhãn hợp lệ. Bỏ 53 ngày FIRMS bị hổng (2026-07-30 → 09-23) và vài ngày lẻ không hợp lệ ở tháng 9–11/2025.
- **Quy mô** (24h): 2025 có 357 ngày, 28.083 ô-ngày cháy; 2026 có 290 ngày, 28.195 ô-ngày cháy; tổng 1,81 triệu hàng. Tỉ lệ cháy 3,12% (24h), 5,49% (48h), 7,56% (72h).
- **Tầng A:** hiệu chỉnh isotonic trên năm tune 2024, ngưỡng F1 chọn trên 2024 rồi giữ nguyên khi chấm Test.
- **Cháy mới:** chỉ chấm các ô mà vùng 3×3 quanh nó không có cháy trong 7 ngày trước (t0-6..t0).
- **Khoảng tin cậy:** bootstrap ghép cặp theo ngày, 200 lần.
- **Thời tiết tương lai** ở Test là thời tiết ERA5 thật cộng sai số dự báo thật rút từ kho sai số 2024 (mô phỏng dự báo vận hành), giống v3.

### 1.4 Huấn luyện fold T

**LightGBM** (CPU máy, 2 tiến trình song song, khoảng 20 phút):

| Mô hình | Đặc trưng 24h / 48h / 72h | Số vòng 24h / 48h / 72h | PR-AUC Test, riêng từng mô hình |
|---|---|---|---|
| U-cond | 201 / 207 / 213 | 523 / 706 / 722 | 0,328 / 0,428 / 0,487 |
| U-2018 | 200 / 206 / 212 | 475 / 429 / 401 | 0,326 / 0,427 / 0,485 |

**9 U-Net** (Modal, 9 GPU T4 song song, khoảng 11 phút, $0,76). AP trên năm tune 2024, trung bình 3 cửa sổ:

| Kiến trúc | seed 1 | seed 2 | seed 3 | Số epoch |
|---|---:|---:|---:|---|
| `unet` (u1) | 0,4841 | 0,4824 | 0,4834 | 13 / 13 / 14 |
| `unet:tol` | 0,4848 | 0,4824 | 0,4843 | 13 / 12 / 14 |
| `m1s` | 0,4847 | 0,4842 | 0,4843 | 13 / 10 / 10 |

**Trọng số trộn** p = σ(a·logit(LightGBM) + b·logit(U-Net) + c), chọn trên 2024:

| | 24h (a / b / c) | 48h | 72h |
|---|---|---|---|
| v5U | 0,345 / 0,609 / −0,076 | 0,332 / 0,596 / −0,125 | 0,360 / 0,555 / −0,099 |
| E9 | 0,135 / 0,865 / −0,045 | 0,075 / 0,898 / −0,095 | 0,086 / 0,885 / −0,072 |

Trọng số gần với bản F5 và các fold A/B. E9 dựa chủ yếu vào phần U-Net.

---

## 2. Kết quả chính trên Test 2025–2026

### 2.1 Precision / Recall / PR-AUC (tầng A, ngưỡng F1 chọn trên 2024)

| Giai đoạn | Cửa sổ | v3 | v5 | v5U | **E9** |
|---|---|---|---|---|---|
| 2025 | 24h | 0,307 / 0,397 / 0,3046 | 0,313 / 0,415 / 0,3166 | 0,343 / 0,412 / 0,3406 | **0,370 / 0,383 / 0,3445** |
| 2025 | 48h | 0,377 / 0,472 / 0,4013 | 0,363 / 0,515 / 0,4117 | 0,419 / 0,473 / 0,4369 | **0,420 / 0,478 / 0,4408** |
| 2025 | 72h | 0,407 / 0,532 / 0,4594 | 0,414 / 0,540 / 0,4701 | 0,461 / 0,516 / 0,4957 | **0,453 / 0,535 / 0,5001** |
| 2026 | 24h | 0,328 / 0,423 / 0,3295 | 0,338 / 0,435 / 0,3448 | 0,359 / 0,443 / 0,3680 | **0,384 / 0,415 / 0,3721** |
| 2026 | 48h | 0,391 / 0,509 / 0,4313 | 0,391 / 0,535 / 0,4494 | 0,433 / 0,506 / 0,4702 | **0,433 / 0,515 / 0,4750** |
| 2026 | 72h | 0,417 / 0,566 / 0,4900 | 0,443 / 0,554 / 0,5069 | 0,475 / 0,547 / 0,5278 | **0,464 / 0,569 / 0,5322** |
| **2025–26** | 24h | 0,317 / 0,410 / 0,3169 | 0,326 / 0,425 / 0,3306 | 0,351 / 0,427 / 0,3544 | **0,377 / 0,399 / 0,3585** |
| **2025–26** | 48h | 0,384 / 0,490 / 0,4163 | 0,377 / 0,525 / 0,4305 | 0,426 / 0,490 / 0,4536 | **0,427 / 0,496 / 0,4580** |
| **2025–26** | 72h | 0,412 / 0,549 / 0,4747 | 0,428 / 0,547 / 0,4884 | 0,468 / 0,531 / 0,5118 | **0,458 / 0,552 / 0,5162** |

Số cảnh báo/ngày trên 2025–26 (v3 / v5 / v5U / E9): 24h 112 / 114 / 106 / 92 · 48h 196 / 214 / 176 / 178 · 72h 281 / 270 / 240 / 254.

**Cách đọc bảng:**
- **PR-AUC** không phụ thuộc ngưỡng. E9 cao nhất ở cả 9 ô (3 giai đoạn × 3 cửa sổ).
- **Precision và recall** phụ thuộc ngưỡng chọn trên 2024, nên chúng đổi chỗ cho nhau. Ví dụ ở 24h, E9 báo ít hơn (92 so với 106 ô/ngày), nên precision cao hơn (+0,026) nhưng recall thấp hơn (−0,028). So sánh công bằng là giữ cùng số báo giả (mục 2.3), hoặc cùng số ô mỗi ngày (mục 2.4).
- **Lift** (PR-AUC chia tỉ lệ cháy) của E9 trên 2025–26: 11,5× / 8,3× / 6,8×.

### 2.2 Khoảng tin cậy 95% của Δ PR-AUC

| Giai đoạn | Cửa sổ | E9 − v5U | E9 − v5 | E9 − v3 |
|---|---|---|---|---|
| 2025 | 24h | +0,0040 [0,0026; 0,0055] | +0,0280 [0,0242; 0,0317] | +0,0399 [0,0346; 0,0455] |
| 2025 | 48h | +0,0039 [0,0025; 0,0058] | +0,0291 [0,0259; 0,0325] | +0,0395 [0,0359; 0,0449] |
| 2025 | 72h | +0,0044 [0,0028; 0,0060] | +0,0299 [0,0265; 0,0332] | +0,0406 [0,0368; 0,0447] |
| 2026 | 24h | +0,0041 [0,0029; 0,0053] | +0,0273 [0,0223; 0,0318] | +0,0426 [0,0375; 0,0476] |
| 2026 | 48h | +0,0048 [0,0036; 0,0060] | +0,0256 [0,0220; 0,0296] | +0,0436 [0,0402; 0,0482] |
| 2026 | 72h | +0,0044 [0,0034; 0,0060] | +0,0253 [0,0219; 0,0292] | +0,0422 [0,0391; 0,0463] |
| **2025–26** | 24h | **+0,0040** [0,0029; 0,0051] | +0,0279 [0,0243; 0,0314] | +0,0415 [0,0377; 0,0458] |
| **2025–26** | 48h | **+0,0044** [0,0033; 0,0054] | +0,0275 [0,0242; 0,0304] | +0,0417 [0,0385; 0,0449] |
| **2025–26** | 72h | **+0,0044** [0,0034; 0,0055] | +0,0278 [0,0250; 0,0302] | +0,0415 [0,0383; 0,0446] |

Tất cả khoảng tin cậy đều > 0. Trên 2023–24, E9 − v5U là +0,0019..+0,0049, nên **Test xác nhận kết quả chọn mô hình**: không có dấu hiệu lạc quan quá mức.

### 2.3 Cùng số báo giả (2025–26)

E9 được cắt ngưỡng sao cho có đúng số báo giả của mô hình đối chứng ở ngưỡng F1 của nó:

| Cửa sổ | Đối chứng | Số báo giả | Đối chứng: báo đúng | **E9: báo đúng** | Chênh [CI 95%] |
|---|---|---:|---:|---:|---|
| 24h | v5U | 44.424 | 24.060 | **24.336** | **+276** [198; 411] (+1,1%) |
| 48h | v5U | 64.618 | 48.052 | **48.490** | **+438** [271; 611] (+0,9%) |
| 72h | v5U | 80.796 | 71.069 | **71.692** | **+623** [349; 842] (+0,9%) |
| 24h | v3 | 49.662 | 23.096 | **25.577** | **+2.481** [2.175; 2.817] (+10,7%) |
| 48h | v3 | 77.152 | 48.132 | **52.221** | **+4.089** [3.632; 4.434] (+8,5%) |
| 72h | v3 | 104.568 | 73.457 | **79.223** | **+5.766** [5.212; 6.375] (+7,9%) |

### 2.4 Ngân sách cố định: mỗi ngày báo đúng N ô xác suất cao nhất (2025–26)

Precision / Recall:

| N ô/ngày | Cửa sổ | v3 | v5 | v5U | **E9** |
|---|---|---|---|---|---|
| 50 | 24h | 0,294 / 0,169 | 0,302 / 0,174 | 0,320 / 0,184 | **0,323 / 0,185** |
| 100 | 24h | 0,242 / 0,278 | 0,249 / 0,286 | 0,261 / 0,300 | **0,265 / 0,304** |
| 200 | 24h | 0,188 / 0,431 | 0,192 / 0,441 | 0,201 / 0,461 | **0,203 / 0,466** |
| 100 | 48h | 0,369 / 0,240 | 0,377 / 0,246 | 0,394 / 0,257 | **0,398 / 0,259** |
| 100 | 72h | 0,455 / 0,216 | 0,465 / 0,220 | 0,485 / 0,230 | **0,490 / 0,232** |

Ở mọi ngân sách, E9 đứng đầu. Thứ tự luôn là E9 > v5U > v5 > v3.

---

## 3. Toàn bộ 4 năm ngoài mẫu 2023–2026

### 3.1 Gộp cả 4 năm (1.375 ngày, 130.317 ô-ngày cháy ở 24h)

| Cửa sổ | v3 | v5 | v5U | **E9** | E9 − v5U [CI 95%] | E9 − v3 [CI 95%] |
|---|---|---|---|---|---|---|
| 24h | 0,327 / 0,449 / 0,3485 | 0,346 / 0,448 / 0,3620 | 0,363 / 0,462 / 0,3849 | **0,376 / 0,452 / 0,3882** | +0,0033 [0,0026; 0,0042] | +0,0397 [0,0377; 0,0430] |
| 48h | 0,403 / 0,512 / 0,4487 | 0,403 / 0,537 / 0,4626 | 0,435 / 0,526 / 0,4850 | **0,439 / 0,529 / 0,4892** | +0,0043 [0,0035; 0,0051] | +0,0406 [0,0385; 0,0424] |
| 72h | 0,434 / 0,566 / 0,5072 | 0,450 / 0,566 / 0,5206 | 0,477 / 0,564 / 0,5425 | **0,475 / 0,574 / 0,5474** | +0,0049 [0,0041; 0,0056] | +0,0402 [0,0382; 0,0421] |

(Precision / Recall / PR-AUC. Mỗi năm dùng ngưỡng chọn trên năm tune của fold đó.)

### 3.2 Từng năm

PR-AUC (24h / 48h / 72h):

| Năm | Ngày | Tỉ lệ cháy 24h | v3 | v5U | **E9** | Lift E9 24h |
|---|---:|---:|---|---|---|---:|
| 2023 | 365 | 3,66% | 0,383 / 0,480 / 0,534 | 0,420 / 0,517 / 0,570 | **0,423 / 0,522 / 0,575** | 11,6× |
| 2024 | 362 | 3,62% | 0,363 / 0,469 / 0,532 | 0,396 / 0,502 / 0,563 | **0,398 / 0,505 / 0,567** | 11,0× |
| 2025 | 357 | 2,82% | 0,305 / 0,401 / 0,459 | 0,341 / 0,437 / 0,496 | **0,345 / 0,441 / 0,500** | 12,2× |
| 2026 | 290 | 3,48% | 0,330 / 0,431 / 0,490 | 0,368 / 0,470 / 0,528 | **0,372 / 0,475 / 0,532** | 10,7× |

- E9 đứng đầu ở **4/4 năm × 3/3 cửa sổ**.
- PR-AUC giảm theo tỉ lệ cháy của năm: 2025 ít cháy nhất nên PR-AUC thấp nhất, nhưng lift lại cao nhất.
- Năm 2026 có thêm 2 yếu tố bất lợi: 53 ngày mất nhãn, và từ 02/11 nhãn chỉ còn NOAA-20 (mục 4).

---

## 4. Theo tháng (2025–26)

| Tháng | Ngày | Ô-ngày cháy/ngày (24h) | PR-AUC 24h: v3 / v5U / **E9** | PR-AUC 72h: v5U / **E9** | E9 24h: P / R / cảnh báo/ngày |
|---|---:|---:|---|---|---|
| 2025-01 | 31 | 143 | 0,322 / 0,365 / **0,369** | 0,536 / **0,540** | 0,364 / 0,444 / 174 |
| 2025-02 | 28 | 103 | 0,409 / 0,441 / **0,445** | 0,578 / **0,583** | 0,456 / 0,472 / 107 |
| 2025-03 | 31 | 222 | 0,451 / 0,479 / **0,482** | 0,645 / **0,647** | 0,397 / 0,594 / 332 |
| 2025-04 | 30 | 144 | 0,257 / 0,296 / **0,300** | 0,485 / **0,490** | 0,316 / 0,402 / 184 |
| 2025-05 | 31 | 63 | 0,151 / 0,169 / **0,176** | 0,348 / **0,361** | 0,273 / 0,152 / 35 |
| 2025-06 | 30 | 34 | 0,167 / 0,182 / **0,188** | 0,325 / **0,333** | 0,317 / 0,191 / 21 |
| 2025-07 | 31 | 23 | 0,115 / **0,153** / 0,153 | 0,256 / **0,266** | 0,328 / 0,114 / 8 |
| 2025-08 | 31 | 36 | 0,156 / 0,175 / **0,182** | 0,339 / **0,351** | 0,292 / 0,132 / 16 |
| 2025-09 | 29 | 39 | 0,182 / 0,236 / **0,243** | 0,404 / **0,417** | 0,364 / 0,206 / 22 |
| 2025-10 | 29 | 29 | 0,202 / 0,260 / **0,266** | 0,340 / **0,348** | 0,370 / 0,207 / 16 |
| 2025-11 | 25 | 54 | 0,222 / 0,242 / **0,243** | **0,428** / 0,427 | 0,349 / 0,240 / 37 |
| 2025-12 | 31 | 46 | 0,124 / 0,184 / **0,193** | 0,271 / **0,288** | 0,383 / 0,109 / 13 |
| 2026-01 | 31 | 121 | 0,291 / 0,340 / **0,345** | 0,517 / **0,522** | 0,383 / 0,379 / 119 |
| 2026-02 | 28 | 102 | 0,357 / 0,395 / **0,400** | 0,528 / **0,531** | 0,357 / 0,476 / 137 |
| 2026-03 | 31 | 188 | 0,422 / 0,451 / **0,452** | 0,645 / **0,647** | 0,392 / 0,586 / 281 |
| 2026-04 | 30 | 220 | 0,403 / 0,436 / **0,439** | 0,619 / **0,620** | 0,383 / 0,517 / 297 |
| 2026-05 | 31 | 90 | 0,187 / 0,220 / **0,232** | 0,384 / **0,396** | 0,337 / 0,210 / 56 |
| 2026-06 | 30 | 47 | 0,159 / 0,192 / **0,197** | 0,357 / **0,364** | 0,339 / 0,163 / 23 |
| 2026-07 | 30 | 27 | 0,164 / 0,197 / **0,202** | 0,366 / **0,371** | 0,360 / 0,121 / 9 |
| 2026-08 | — | — | không có nhãn (FIRMS bị hổng) | — | — |
| 2026-09 | 9 | 84 | 0,424 / 0,505 / **0,513** | 0,608 / **0,630** | 0,602 / 0,406 / 56 |
| 2026-10 | 31 | 67 | 0,303 / 0,380 / **0,386** | 0,474 / **0,488** | 0,460 / 0,350 / 51 |
| 2026-11 | 30 | 25 | 0,118 / **0,133** / 0,132 | 0,223 / **0,232** | 0,223 / 0,093 / 11 |
| 2026-12 | 9 | 63 | 0,181 / 0,201 / **0,204** | 0,365 / **0,365** | 0,319 / 0,159 / 31 |

- **Mùa khô (1–4)** chiếm phần lớn số ô-ngày cháy. PR-AUC 24h đạt 0,30–0,48, 72h đạt 0,49–0,65. Recall cao (0,40–0,59) vì ngưỡng cố định sinh nhiều cảnh báo trong mùa cháy.
- **Mùa mưa (5–8):** PR-AUC 24h chỉ 0,15–0,23. Mỗi ngày chỉ có 23–90 ô cháy, rải rác, khó đoán.
- **E9 ≥ v5U ở 21/23 tháng** (24h) và 22/23 tháng (72h). Những tháng E9 thua chỉ thua 0,0003–0,0012.
- **Tháng 11/2026** thấp nhất (0,13). Đây là tháng đầu tiên sau khi S-NPP ngừng: nhãn chỉ còn NOAA-20, mỗi ngày chỉ còn 25 ô cháy, trong khi mô hình học với 2 vệ tinh. Tính riêng 2026 đến 29/10, E9 đạt 0,382 / 0,487 / 0,545.

---

## 5. Theo vùng (2025–26)

**24h** · Precision / Recall / PR-AUC, kèm số cảnh báo/ngày của tầng A:

| Vùng | Số ô | Tỉ trọng cháy | v3 | v5U | **E9** |
|---|---:|---:|---|---|---|
| Tây Bắc | 322 | 16,2% | 0,418 / 0,547 / 0,474 (18) | 0,392 / 0,628 / 0,499 (23) | **0,413 / 0,607 / 0,503** (21) |
| Đông Bắc | 558 | 13,2% | 0,227 / 0,437 / 0,255 (22) | 0,303 / 0,357 / 0,278 (14) | **0,337 / 0,316 / 0,285** (11) |
| ĐB sông Hồng | 130 | 0,7% | 0,136 / 0,252 / 0,088 (1,1) | 0,230 / 0,085 / **0,102** (0,2) | 0,196 / 0,027 / 0,102 (0,1) |
| Bắc Trung Bộ | 438 | 15,2% | 0,256 / 0,402 / 0,249 (21) | 0,303 / 0,366 / 0,276 (16) | **0,337 / 0,313 / 0,279** (12) |
| Nam Trung Bộ | 362 | 21,9% | 0,341 / 0,361 / 0,309 (20) | 0,361 / 0,402 / 0,352 (21) | **0,376 / 0,381 / 0,354** (19) |
| Tây Nguyên | 455 | 24,2% | 0,386 / 0,459 / 0,390 (25) | 0,372 / 0,524 / 0,417 (30) | **0,389 / 0,514 / 0,421** (28) |
| Đông Nam Bộ | 193 | 5,3% | 0,162 / 0,042 / 0,081 (1,2) | 0,153 / 0,014 / 0,088 (0,4) | **0,168 / 0,007 / 0,090** (0,2) |
| ĐBSCL | 335 | 3,4% | 0,209 / 0,239 / 0,149 (3,4) | 0,265 / 0,171 / 0,166 (1,9) | **0,309 / 0,090 / 0,173** (0,9) |

**PR-AUC 72h** (v3 / v5U / E9): Tây Bắc 0,615 / 0,645 / **0,649** · Đông Bắc 0,364 / 0,395 / **0,400** · ĐBSH 0,193 / **0,224** / 0,223 · Bắc Trung Bộ 0,411 / 0,442 / **0,443** · Nam Trung Bộ 0,497 / 0,531 / **0,536** · Tây Nguyên 0,575 / 0,608 / **0,612** · Đông Nam Bộ 0,193 / 0,209 / **0,213** · ĐBSCL 0,299 / 0,333 / **0,343**.

- **E9 có PR-AUC cao nhất ở 7/8 vùng** (24h). Riêng ĐB sông Hồng ngang v5U (0,1016 so với 0,1021).
- **Tây Bắc, Tây Nguyên, Nam Trung Bộ** chiếm 62% số ô-ngày cháy và có PR-AUC cao nhất.
- **Tầng A dùng một ngưỡng chung cả nước**, nên gần như không báo ở các vùng ít cháy:
  - Đông Nam Bộ: 0,2 cảnh báo/ngày, recall 0,7%;
  - ĐBSCL: 0,9 cảnh báo/ngày, recall 9%;
  - ĐB sông Hồng: 0,1 cảnh báo/ngày, recall 3%.
  
  v3 báo nhiều hơn ở các vùng này, nhưng precision thấp hơn. Ba vùng này cộng lại chỉ chiếm 9,3% số ô-ngày cháy.
- **E9 báo chọn lọc hơn v5U** ở Đông Bắc và Bắc Trung Bộ (11–12 so với 14–16 cảnh báo/ngày): precision cao hơn khoảng 0,035, recall thấp hơn 0,04–0,05.

---

## 6. Cháy mới, hệ thống 2 tầng và kiểm tra độc lập GFA

### 6.1 PR-AUC chỉ trên ô "sạch" (cháy mới)

| Giai đoạn | v3 | v5 | v5U | **E9** |
|---|---|---|---|---|
| 2025 | 0,087 / 0,174 / 0,242 | 0,095 / 0,180 / 0,246 | 0,110 / 0,205 / 0,275 | **0,113 / 0,209 / 0,281** |
| 2026 | 0,077 / 0,147 / 0,210 | 0,084 / 0,162 / 0,218 | 0,096 / 0,180 / 0,244 | **0,100 / 0,184 / 0,250** |
| 2025–26 | 0,082 / 0,161 / 0,226 | 0,090 / 0,172 / 0,234 | 0,103 / 0,193 / 0,260 | **0,106 / 0,198 / 0,266** |

(24h / 48h / 72h.)

Ô sạch chiếm 56% số hàng của Test. Tỉ lệ cháy trên các ô này chỉ 0,71% / 1,58% / 2,49%.

Lift của E9 trên ô sạch là **14,9× / 12,5× / 10,7×**. So sánh: v5U 14,4× / 12,2× / 10,4×; v3 11,5× / 10,2× / 9,1×.

### 6.2 Độ phủ sự kiện cháy mới (sự kiện = cụm ô cháy mới liền nhau)

Một sự kiện được tính là "phủ" khi có ô cảnh báo trong phạm vi 3×3 quanh nó. Tầng B = 40 vùng 3×3 mỗi ngày, chọn bằng NMS trên các ô sạch.

| Cửa sổ | Số sự kiện | Chỉ tầng A: v3 / v5U / E9 | Chỉ 40 vùng tầng B: v3 / v5U / E9 | **Hệ thống A + B**: v3 / v5U / E9 | Ô cảnh báo/ngày: v3 / v5U / E9 |
|---|---:|---|---|---|---|
| 24h | 5.673 | 0,186 / 0,145 / 0,112 | 0,526 / 0,553 / **0,555** | 0,647 / **0,666** / 0,665 | 398 / 390 / 377 |
| 48h | 10.514 | 0,293 / 0,232 / 0,219 | 0,485 / 0,507 / **0,511** | 0,629 / **0,634** / 0,632 | 465 / 447 / 450 |
| 72h | 14.660 | 0,369 / 0,286 / 0,287 | 0,444 / 0,466 / **0,468** | **0,618** / 0,606 / 0,609 | 529 / 498 / 510 |

- **Hệ thống 2 tầng của E9 phủ 61–67% sự kiện cháy mới**, ngang v5U và v3 (chênh ±1–2 điểm), trong khi số ô cảnh báo bằng hoặc ít hơn.
- **40 vùng tầng B của E9 phủ tốt nhất** ở cả 3 cửa sổ.
- **Riêng tầng A của E9 phủ cháy mới kém nhất** (11% ở 24h, so với 19% của v3). E9 dồn cảnh báo vào các ô đang có cháy, nên **phải dùng cả hai tầng**.

### 6.3 GFA — điểm bắt lửa độc lập (2025-01 → 2026-02, khoảng 410 ngày)

Tỉ lệ điểm bắt lửa của Global Fire Atlas nằm trong vùng cảnh báo của hệ thống A + B:

| Cửa sổ | Số điểm (tất cả / bỏ đất trồng) | v3 | v5 | v5U | **E9** |
|---|---|---|---|---|---|
| 24h | 2.403 / 1.818 | 0,613 / 0,656 | 0,662 / **0,691** | 0,602 / 0,650 | 0,558 / 0,612 |
| 48h | 4.441 / 3.384 | 0,702 / 0,744 | 0,756 / **0,776** | 0,675 / 0,720 | 0,643 / 0,698 |
| 72h | 6.222 / 4.763 | 0,770 / 0,795 | 0,803 / **0,818** | 0,734 / 0,767 | 0,703 / 0,753 |

**Đây là điểm yếu rõ nhất của E9 trên Test.**
- E9 phủ GFA kém nhất. Bỏ đất trồng thì thấp hơn v5U 1,4–3,8 điểm và thấp hơn v5 6,5–8 điểm.
- Ở 2023–24 mức giảm so với v5U chỉ 0–2 điểm; trên Test lớn hơn.
- Nguyên nhân có thể: E9 dựa chủ yếu vào U-Net (trọng số b ≈ 0,87–0,90). U-Net học rất sát nhãn LU (VIIRS, rừng + đất hoang) và dồn cảnh báo vào các cụm cháy đã thấy trên VIIRS, trong khi GFA (MODIS) có nhiều điểm bắt lửa ở chỗ khác.
- GFA chỉ có đến 02/2026 và là tập nhỏ, nên chỉ dùng để tham khảo, không phải tiêu chí chính.

---

## 7. Báo lệch sang ô bên cạnh (chấm nới theo vùng 3×3)

| Cửa sổ | | v3 | v5 | v5U | **E9** |
|---|---|---|---|---|---|
| 24h | Precision chặt / nới 3×3 | 0,317 / 0,745 | 0,326 / 0,764 | 0,351 / 0,805 | **0,377 / 0,828** |
| 24h | Recall chặt / nới 3×3 | 0,409 / 0,641 | 0,424 / 0,637 | 0,426 / 0,619 | 0,399 / 0,587 |
| 48h | Precision chặt / nới | 0,384 / 0,819 | 0,377 / 0,821 | 0,427 / 0,873 | **0,427 / 0,877** |
| 48h | Recall chặt / nới | 0,490 / 0,721 | 0,525 / 0,746 | 0,490 / 0,687 | 0,496 / 0,684 |
| 72h | Precision chặt / nới | 0,413 / 0,844 | 0,428 / 0,860 | **0,468 / 0,901** | 0,459 / 0,900 |
| 72h | Recall chặt / nới | 0,549 / 0,777 | 0,547 / 0,770 | 0,531 / 0,728 | 0,552 / 0,738 |

- **83–90% cảnh báo của E9 có cháy ngay trong ô đó hoặc ô bên cạnh** (cách ±11 km). Chấm chặt theo đúng ô thì chỉ 38–46%. Phần lớn "báo giả" thực chất là lệch một ô.
- **Recall nới của E9 thấp hơn v3 và v5** vì E9 báo ít ô hơn (mục 2.1). Chấm ở cùng số báo giả thì E9 vẫn hơn (mục 2.3).

---

## 8. Nhãn cũ L0 và đối chiếu với lần chấm Test của v3

Lần chấm Test của v3 dùng nhãn L0 (S-NPP, chỉ rừng), ngưỡng chọn theo L0 trên 2024. Ở đây chấm lại cả 4 mô hình theo đúng cách đó:

| Cửa sổ | Mô hình | PR-AUC L0 | Precision L0 | Recall L0 | Cảnh báo/ngày |
|---|---|---:|---:|---:|---:|
| 24h | v3 | 0,229 | 0,284 | 0,286 | 49,5 |
| 24h | v5 | 0,225 | 0,263 | 0,318 | 59,4 |
| 24h | v5U | 0,244 | 0,306 | 0,295 | 47,4 |
| 24h | **E9** | **0,247** | **0,285** | **0,332** | 57,3 |
| 48h | v3 | 0,316 | 0,331 | 0,392 | 106,7 |
| 48h | v5U | 0,332 | 0,355 | 0,393 | 99,9 |
| 48h | **E9** | **0,335** | **0,356** | 0,392 | 99,1 |
| 72h | v3 | 0,372 | 0,361 | 0,453 | 159,5 |
| 72h | v5U | 0,389 | 0,392 | 0,437 | 141,7 |
| 72h | **E9** | **0,392** | 0,391 | 0,443 | 143,9 |

- **Tái tạo đúng:** v3 ra lại 0,229 / 0,284 / 0,286 với 49,5 cảnh báo/ngày, trùng báo cáo Test v3. Các hàng chấm và nhãn đã căn đúng.
- **Tiêu chí bàn giao của vnfire** (PR-AUC 24h có dự báo thời tiết ≥ 0,207; precision ở ngưỡng vận hành ≥ 0,249): **E9 đạt cả hai** (0,247 và 0,285), cao hơn v3 (0,229 và 0,284).
- Dù học trên nhãn LU, E9 vẫn hơn v3 khi chấm bằng chính nhãn L0 mà v3 đã học: +0,017 / +0,019 / +0,020.

---

## 9. Độ lệch giữa năm tune (2024) và Test

| Cửa sổ | Mô hình | Cảnh báo/ngày: tune 2024 → 2025 → 2026 | Xác suất trung bình so với tỉ lệ cháy thật, 2025 | 2026 |
|---|---|---|---|---|
| 24h | v3 | 127 → 102 → 126 | 0,018 / 0,028 (dự báo thấp) | 0,023 / 0,035 |
| 24h | v5 | 128 → 104 → 125 | 0,035 / 0,028 (dự báo cao) | 0,042 / 0,035 |
| 24h | v5U | 127 → 95 → 120 | 0,029 / 0,028 | 0,036 / 0,035 |
| 24h | **E9** | 113 → 82 → 105 | **0,029 / 0,028** | **0,036 / 0,035** |
| 72h | **E9** | 286 → 230 → 282 | 0,073 / 0,070 | 0,087 / 0,083 |

- **Xác suất của v5U và E9 khớp tốt với thực tế** (trung bình dự báo ≈ tỉ lệ cháy thật, lệch ≤ 0,005). v3 dự báo thấp vì học trên nhãn L0 ít cháy hơn; v5 dự báo cao.
- **Số cảnh báo/ngày tự giảm khoảng 28% trong năm 2025** vì năm đó ít cháy. Ngưỡng cố định vẫn hoạt động đúng chiều, không cần chỉnh lại.

---

## 10. Hạn chế và lưu ý

1. **Test 2025–26 nay đã chấm 2 lần** (v3, rồi E9). E9 được chọn trên 2023–24, không phải trên Test, nên số trong báo cáo này là ước lượng không thiên lệch cho công thức E9. Từ đây **không chọn hay chỉnh mô hình theo Test**. Năm đánh giá sạch tiếp theo bắt đầu từ 2027.
2. **Mô hình được chấm là bản fold T** (học đến 2023), **không phải bản F5 trong `shared/`** (học đến 2025). Hai bản cùng công thức. Bản F5 có thêm 2 năm dữ liệu nên nhiều khả năng tốt bằng hoặc hơn, nhưng chưa có năm nào để kiểm chứng.
3. **v5U ở fold T là bản dựng lại** bằng `unet` seed 1, cùng công thức u1, không phải đúng mạng u1 gốc. Ở 2023–24 hai bản tương đương (chênh tune AP < 0,001).
4. **Thời tiết tương lai là mô phỏng** (ERA5 thật + sai số thật 2024), giống lần chấm Test của v3. Báo cáo v3 cho thấy trên 64 ô, dùng dự báo thật cho kết quả gần như bằng mô phỏng.
5. **Nhãn 2026 có 2 vấn đề:** mất 53 ngày (30/07 → 23/09) và chỉ còn 1 vệ tinh từ 02/11. Tháng 11–12/2026 nên đọc thận trọng.
6. **GFA giảm** (mục 6.3) và **tầng A gần như không báo ở Đông Nam Bộ, ĐBSCL, ĐB sông Hồng** (mục 5). Đây là hạn chế đã biết từ v5U; E9 làm nặng thêm một chút.

---

## 11. Kết luận

1. **Test thật xác nhận E9 là mô hình tốt nhất hiện có.** PR-AUC cao nhất ở mọi năm (2023, 2024, 2025, 2026), mọi cửa sổ và 7/8 vùng. Cũng tốt nhất khi chấm theo nhãn cũ L0 và theo cháy mới.
2. **So với v5U:** +0,004 PR-AUC, khoảng +1% báo đúng ở cùng số báo giả. Nhỏ nhưng ổn định và có ý nghĩa thống kê ở mọi lát cắt.
3. **So với v3 (đang chạy):** +0,04 PR-AUC; ở cùng số báo giả, báo đúng thêm 8–11% (khoảng +2.500 → +5.800 ô-ngày cháy trong 2025–26).
4. **Mức thật đạt được trên Test:** precision 0,38 / 0,43 / 0,46 và recall 0,40 / 0,50 / 0,55 ở 24h / 48h / 72h, chấm chặt theo đúng ô 0,1°. Chấm nới theo vùng 3×3 thì precision là 0,83 / 0,88 / 0,90.
5. **Điểm cần theo dõi khi chạy song song từ 2027:** độ phủ GFA, các vùng phía Nam, mùa mưa, và chất lượng nhãn sau khi S-NPP ngừng (NOAA-21 vẫn chỉ là kế hoạch).

---

## 12. Tệp, cách chạy lại và chi phí

| Tệp | Nội dung |
|---|---|
| `15_g010_v4_screen.py` (thêm fold `T`) | `G010_LABEL=lu V4SCREEN_FOLD=T python … --runs A_new+cond_24h,…` → `runs_v4screen_foldT_lu/` |
| `33_g010_arch_zoo_modal.py` (thêm fold `T`) | `modal run … --runs "unet,…,m1s:s3" --folds T` → `runs_v7/*_T.pkl` |
| [40_g010_test_2025_26_eval.py](../ml_pipeline/06_grid010/40_g010_test_2025_26_eval.py) | chấm chính: từng năm, 2025–26, toàn bộ 2023–26, bootstrap → `g010_test_2025_26_eval.json` |
| [41_g010_test_2025_26_detail.py](../ml_pipeline/06_grid010/41_g010_test_2025_26_detail.py) | theo tháng, vùng, cùng số báo giả, top-N, chấm nới 3×3, hệ thống 2 tầng, GFA, độ lệch → `g010_test_2025_26_detail.json` |
| `data/05_multimodal_fusion/g010/g010_test_2025_26_l0.json` | nhãn L0 và ngưỡng chọn theo L0 (mục 8) |
| `data/05_multimodal_fusion/g010/logs_v7/{zoo_T, lgb_T_*, test_2025_26*}.log` | log |

| Hạng mục | Nơi chạy | Thời gian | Chi phí |
|---|---|---|---|
| 6 LightGBM fold T | CPU máy, 2 tiến trình | khoảng 20 phút | $0 |
| 9 U-Net fold T | Modal T4 ×9 song song | khoảng 11 phút | $0,76 |
| Chấm điểm (40) + chi tiết (41) + L0 | CPU máy | 18 + 2 + 2 phút | $0 |
