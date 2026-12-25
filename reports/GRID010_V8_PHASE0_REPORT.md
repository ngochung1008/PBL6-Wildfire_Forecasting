# Lưới 0,1° — v8 giai đoạn 0: kết quả đo

Ngày 25/12/2026. Kế hoạch gốc: `reports/GRID010_V8_PLAN.md`, mục 4.2.

- Toàn bộ chạy trên CPU máy, chi phí $0.
- Mô hình E9 không đổi. `shared/` không đổi. Các cube lúc train (`feat_lu/`, `labels_lu/`, `data/v4/cube/feat`, kho điểm FIRMS) không đổi: đã so kích thước và thời điểm sửa của cả 210 tệp trước và sau.
- Các số PR-AUC trong báo cáo này là chấm từng ô, cùng cách chấm với báo cáo E9.

---

## 0. Tóm tắt

| Bước | Kết quả | Kết luận |
|---|---|---|
| 0b Stacking | Bộ trộn tốt nhất chỉ hơn E9 **+0,0003**. Bộ trộn bằng LightGBM **kém hơn 0,005**. Không bộ nào đạt quy tắc chấp nhận. | Giữ hàm trộn 3 tham số của E9. Bước 1c chỉ còn ghép mạng mới, không có phần 0b. |
| 0a NOAA-21 | Thêm NOAA-21 vào nhãn làm số ô-ngày cháy tăng **25%**. Cùng mô hình E9, PR-AUC đo được tăng **+0,040 → +0,053** ở cả 9 ô (3 cửa sổ × 3 giai đoạn). | Phần tăng này là do **đáp án đầy đủ hơn**, không phải mô hình giỏi hơn. Mọi mô hình cũ đều tăng gần bằng nhau. Đề xuất: không train lại theo nhãn 3 vệ tinh (lý do ở mục 2.5). |
| 0c Vá nhãn | Vá được **52/53 ngày** trống (01/08 → 22/09/2026), thêm 1.402 ô-ngày cháy. Kiểm tra đều đạt. Kết quả nằm trong cube mới `feat_lu_gap/`, `labels_lu_gap/`. | Không ảnh hưởng F5 và E9 hiện tại, vì F5 train và tune chỉ tới 31/07/2026. Cần cho mọi lần train hay đánh giá về sau có dùng dữ liệu từ 08/2026, kể cả năm 2027. |
| 0d Himawari | Chưa chạy | Cần anh tự đăng ký tài khoản JAXA P-Tree. Theo kế hoạch, lợi ích tối đa khoảng 7% số ca bỏ sót. |

---

## 1. 0b — Stacking: hàm trộn của E9 đã tối ưu

Năm bộ trộn được thử. Tất cả được fit trên năm tune của từng fold và chấm trên năm đánh giá:

| Bộ trộn | Đầu vào |
|---|---|
| S1 | Hồi quy logistic (LR): logit L2, logit U9, chế độ lịch sử cháy, tương tác giữa chúng |
| S2 | S1, thêm vùng và mùa (sin/cos ngày trong năm) |
| S3 | LightGBM nhỏ: 15 lá, đơn điệu theo logit L2 và U9, có chế độ lịch sử và vùng |
| S4 | LR trên logit L2 và logit riêng của 3 họ U-Net |
| S5 | LightGBM như S3, thêm logit 3 họ U-Net |

**ΔPR-AUC so với E9:**

| Fold, cửa sổ | E9 | S2 | S4 |
|---|---|---|---|
| A 24h | 0,4232 | +0,0003 | 0,0000 |
| B 24h | 0,3982 | −0,0003 | +0,0001 |
| A 48h | 0,5216 | +0,0007 | +0,0002 |
| B 48h | 0,5045 | +0,0001 | +0,0001 |
| A 72h | 0,5750 | +0,0005 | +0,0002 |
| B 72h | 0,5673 | +0,0004 | 0,0000 |

**Đối chiếu quy tắc chấp nhận** (ΔPR ≥ 0 ở ≥ 4/6 ô; khoảng tin cậy 24h không âm ở cả hai fold; PR cháy mới và độ phủ 40 vùng không giảm):

| Bộ trộn | Số ô ΔPR ≥ 0 | ΔPR trung bình | Không đạt ở |
|---|---|---|---|
| S1 | 2/6 | −0,0001 | số ô, khoảng tin cậy, cháy mới, 40 vùng |
| S2 | 5/6 | +0,0003 | khoảng tin cậy 24h, cháy mới, 40 vùng |
| S3 | 0/6 | −0,0055 | mọi tiêu chí; khoảng tin cậy âm hoàn toàn |
| S4 | 6/6 | +0,0001 | khoảng tin cậy 24h, 40 vùng |
| S5 | 0/6 | −0,0047 | mọi tiêu chí |

**Nhận xét:**

- Thêm chế độ lịch sử, vùng hay mùa vào hàm trộn không giúp gì. LightGBM đã dùng các thông tin này bên trong rồi.
- Bộ trộn bằng LightGBM bị quá khớp trên năm tune. Một năm tune chỉ có khoảng 30.000 ô-ngày cháy.
- Tách 3 họ U-Net (S4) cho trọng số: unet 0,22–0,25, tol 0,27–0,34, m1s 0,38–0,45. Kết quả gần như bằng trung bình đều 9 mạng mà E9 đang dùng.

---

## 2. 0a — Nhãn 3 vệ tinh (thêm NOAA-21): chỉ đo, không đổi mô hình

### 2.1 Dữ liệu

- Lưu trữ chuẩn (SP) của FIRMS cho NOAA-21 có từ **01/03/2023**, sớm hơn mốc 17/01/2024 ghi trong kế hoạch. Vì vậy cả năm đánh giá của fold A (2023) cũng có 3 vệ tinh.
- Đã tải 166.025 điểm cháy trong Việt Nam, từ 01/03/2023 đến 30/09/2026. Sau ngày đó dùng dữ liệu gần thời gian thực (NRT) của NOAA-21.
- Có **1.207 ngày** đủ cả 3 vệ tinh, từ 01/03/2023 đến 02/11/2026 (ngày S-NPP ngừng).
- **Lưu ý về lớp phủ đất:** máy không có ảnh WorldCover/Hansen 10 m, nên lớp phủ của điểm mới được tra theo đa số pixel, rồi theo lớp phủ 1 km. Đã kiểm tra trên 01–07/2026, khi có lớp phủ chính xác để so:
  - Khớp nhãn LU (rừng + đất hoang) 89,5%.
  - Precision 0,94, recall 0,90.

  Vì vậy một phần nhỏ điểm NOAA-21 có thể bị xếp sai lớp.

### 2.2 NOAA-21 thấy giống hai vệ tinh kia đến đâu

- **Giờ bay qua** ban ngày, trung vị: S-NPP 13:16, NOAA-20 13:12, NOAA-21 13:14.

  Ba vệ tinh bay qua gần như cùng lúc. NOAA-21 không cho thêm thông tin về thời điểm, chỉ cho thêm một lần nhìn.
- **Độ nhạy ngang nhau:**
  - Xác suất một vệ tinh thấy đám cháy mà vệ tinh kia đã thấy là 0,37–0,41, ở cả 6 cặp.
  - NOAA-21 ghi được 92–98% số điểm so với S-NPP hay NOAA-20, tùy năm.

**Ô-ngày cháy (LU) trên các ngày đủ 3 vệ tinh:**

| Vệ tinh thấy | Số ô-ngày | Tỷ lệ |
|---|---|---|
| Chỉ S-NPP | 31.469 | 21,2% |
| Chỉ NOAA-20 | 34.906 | 23,5% |
| Chỉ NOAA-21 | 30.146 | 20,3% |
| S-NPP + NOAA-20 | 12.321 | 8,3% |
| S-NPP + NOAA-21 | 12.464 | 8,4% |
| NOAA-20 + NOAA-21 | 10.781 | 7,3% |
| Cả 3 | 16.534 | 11,1% |
| **Tổng (nhãn 3 vệ tinh, LU3)** | **148.621** | |

- **Nhãn hiện tại** (S-NPP ∪ NOAA-20, gọi là LU2) có 118.475 ô-ngày. **LU3 nhiều hơn 25,4%.**
  - Theo năm, mức tăng là 22,7% (2023), 24,7% (2024), 27,9% (2025), 26,9% (2026).
- **Phần chỉ NOAA-21 thấy nằm ở đâu:**
  - 61% có cháy LU2 trong ô 3×3 cùng ngày.
  - 34% có cháy LU2 ngay tại ô đó, lệch ±1 ngày.
  - 30% đứng riêng: không có gì trong 3×3, ±1 ngày.

  Hai nhóm đầu có thể trùng nhau.
- **Phần thêm chủ yếu là đám cháy nhỏ:**

| FRP | Xác suất NOAA-21 thấy khi LU2 đã thấy | Mức tăng ô-ngày |
|---|---|---|
| < 5 MW | 0,15 | +29% |
| 5–15 MW | 0,40 | +26% |
| 15–50 MW | 0,64 | +15% |
| ≥ 50 MW | 0,75 | +8% |

### 2.3 Nhãn ghi được bao nhiêu phần đám cháy

Ước tính theo kiểu bắt–thả, giữa từng cặp nguồn:

| Cách ước tính | LU2 ghi được | LU3 ghi được |
|---|---|---|
| Ghép cặp S-NPP với NOAA-20 | ≤ 63% | ≤ 79% |
| Ghép cặp LU2 với NOAA-21 | ≤ 57% | ≤ 71% |

- Đây đều là giới hạn trên, vì các vệ tinh có xu hướng cùng thấy hoặc cùng sót một đám cháy.
- Con số 57% thấp hơn 62% đã ước tính ở báo cáo trước. Nghĩa là trần nhãn còn thấp hơn đã nghĩ. Kết luận "E9 đang bị nhãn giới hạn" được củng cố.

### 2.4 Chấm lại cùng mô hình theo nhãn 3 vệ tinh

**Phạm vi chấm:**

- Chỉ dùng các ngày đủ 3 vệ tinh, nên số tuyệt đối hơi khác báo cáo E9.
- Năm 2023 tính từ 01/03.
- Test 2025–26 được chấm lại lần thứ ba, nhưng chỉ để đo, không dùng để chọn mô hình.

**E9, nhãn LU2 → LU3:**

| Cửa sổ | Giai đoạn | Tỷ lệ cháy nền | PR-AUC | Δ | Precision | Recall | PR-AUC cháy mới |
|---|---|---|---|---|---|---|---|
| 24h | 2023 (A) | 0,035 → 0,043 | 0,401 → 0,445 | **+0,044** | 0,358 → 0,424 | 0,490 → 0,472 | 0,109 → 0,131 |
| 24h | 2024 (B) | 0,038 → 0,048 | 0,402 → 0,450 | **+0,048** | 0,380 → 0,453 | 0,469 → 0,448 | 0,105 → 0,131 |
| 24h | 2025–26 (T) | 0,033 → 0,043 | 0,364 → 0,415 | **+0,052** | 0,379 → 0,457 | 0,407 → 0,385 | 0,109 → 0,140 |
| 48h | 2023 (A) | 0,061 → 0,074 | 0,503 → 0,545 | **+0,042** | 0,440 → 0,509 | 0,543 → 0,523 | 0,199 → 0,230 |
| 48h | 2024 (B) | 0,067 → 0,082 | 0,507 → 0,555 | **+0,047** | 0,446 → 0,520 | 0,548 → 0,525 | 0,201 → 0,240 |
| 48h | 2025–26 (T) | 0,060 → 0,075 | 0,466 → 0,519 | **+0,053** | 0,430 → 0,510 | 0,506 → 0,481 | 0,202 → 0,245 |
| 72h | 2023 (A) | 0,085 → 0,101 | 0,561 → 0,602 | **+0,040** | 0,466 → 0,534 | 0,600 → 0,580 | 0,266 → 0,303 |
| 72h | 2024 (B) | 0,092 → 0,111 | 0,570 → 0,615 | **+0,046** | 0,503 → 0,579 | 0,571 → 0,546 | 0,271 → 0,315 |
| 72h | 2025–26 (T) | 0,084 → 0,103 | 0,527 → 0,578 | **+0,052** | 0,463 → 0,543 | 0,564 → 0,539 | 0,275 → 0,322 |

**Các mô hình cũ cũng tăng gần bằng nhau (ΔPR-AUC 24h):**

| | v3 | v5 | v5U | E9 |
|---|---|---|---|---|
| 2023 | +0,038 | +0,040 | +0,043 | +0,044 |
| 2024 | +0,042 | +0,045 | +0,048 | +0,048 |
| 2025–26 | +0,045 | +0,048 | +0,050 | +0,052 |

**Cách đọc:**

- **Thứ tự các mô hình không đổi.** Mô hình nào tốt hơn theo nhãn cũ thì vẫn tốt hơn theo nhãn mới, khoảng cách gần như giữ nguyên.
- **Precision tăng rõ, recall giảm nhẹ.**
  - Khoảng **10–13% số "báo giả" của E9** thật ra là đám cháy mà chỉ NOAA-21 thấy.
  - Recall giảm vì đáp án có thêm nhiều đám cháy nhỏ, khó bắt.
- **Phần thêm khó hơn trung bình.**
  - Tỷ số PR-AUC chia cho tỷ lệ nền giảm nhẹ, ví dụ ở 24h năm 2023 từ 11,5 xuống 10,4.
  - Do đó mức tăng +0,04..+0,05 là do đáp án có thêm đám cháy mà mô hình vốn đã xếp cao, không phải do mô hình giỏi hơn.

### 2.5 Ý nghĩa cho quyết định 2a (có train lại theo nhãn 3 vệ tinh không)

Mức tăng đo được vượt ngưỡng +0,02 đặt ra trong kế hoạch. Tuy vậy, **tôi đề xuất không train lại theo LU3**, vì ba lý do:

1. **Không kiểm chứng được trên fold A và B.**
   - Fold A train tới 2021, fold B train tới 2022. Cả hai đều không có ngày nào có NOAA-21.
   - Train theo LU3 chỉ thực sự thay đổi tập train của F5 (khoảng 34 tháng có 3 vệ tinh) và Test.
   - Test thì không được dùng để chọn mô hình.
2. **Nhãn 3 vệ tinh chỉ tồn tại từ 03/2023 đến 02/11/2026.**
   - Từ khi S-NPP ngừng, chỉ còn NOAA-20 và NOAA-21, tức lại 2 vệ tinh.
   - Năm đánh giá sạch 2027 sẽ là 2 vệ tinh. Mô hình học theo 3 vệ tinh ở 3 năm gần nhất sẽ lệch so với năm 2027.
3. **NOAA-21 thay S-NPP gần như tương đương.**
   - Độ nhạy ngang nhau.
   - Nhãn NOAA-20 ∪ NOAA-21 có 117.152 ô-ngày, so với S-NPP ∪ NOAA-20 là 118.475 (−1,1%), trên cùng các ngày.

   Vậy từ 03/11/2026, chỉ cần dùng NOAA-21 thay chỗ S-NPP là nhãn vẫn là 2 vệ tinh như lúc train, và năm 2027 được đo cùng thước với các năm trước.
   - Script 18 đã có sẵn tùy chọn `G010_USE_N21=1` cho việc này.
   - Chỉ cần thêm bước đọc tệp điểm NOAA-21. Việc này nhỏ, làm ở giai đoạn 3.

**Có thể làm thêm, không tốn gì:** báo cáo PR-AUC theo LU3 như một số đo phụ cho 2023–2026, ghi rõ là "theo nhãn 3 vệ tinh" và không so với số cũ.

---

## 3. 0c — Vá 53 ngày nhãn trống (01/08 → 22/09/2026)

### 3.1 Dữ liệu vá

- Kho điểm lúc train không có điểm nào của S-NPP hay NOAA-20 trong 53 ngày từ 01/08 đến 22/09/2026.
  - Ngày 27–31/07, lưu trữ khớp từng điểm với SP. Đây là cách kiểm tra xem SP có đầy đủ không.
- Đã tải SP của FIRMS cho hai vệ tinh này. Lấy **4.238 điểm** (S-NPP 1.931, NOAA-20 2.307), trong đó rừng + đất hoang là 2.690 điểm.
- Lớp phủ đất được tra như mục 2.1, độ khớp nhãn LU 89,5%.

**Số ngày được vá:**

- 52 ngày được lấp.
- Ngày 19/08 vẫn trống: SP có 21 điểm trong khung tải, nhưng không điểm nào rơi vào ô Việt Nam.
- Ngày 23/09: SP có 42 điểm so với 39 trong lưu trữ, nên dùng SP.
- Số vệ tinh trên các ngày vá: 50 ngày có 2 vệ tinh, 3 ngày có 1 vệ tinh, 1 ngày (19/08) không có vệ tinh nào.

### 3.2 Kết quả và kiểm tra

| Kiểm tra | Kết quả |
|---|---|
| Số ngày nhãn hợp lệ | 5.327 → **5.379** (+52) |
| Ô-ngày cháy LU thêm vào | **+1.402** |
| Nhãn đổi ngoài vùng vá | **0 ngày**. Nhãn chỉ đổi trên 53 ngày từ 01/08 đến 23/09. |
| Đặc trưng lịch sử cháy LU (`ff_*`) | Đổi từ 01/08. Cửa sổ 7 ngày đổi tới 29/09, cửa sổ 30 ngày tới 22/10. `days_since_ff` và `ff_rate_365d` đổi tới cuối chuỗi (10/12), vì chúng nhìn xa về quá khứ. |
| Đặc trưng VIIRS mọi vệ tinh (`vall_*`, `anyf_3d`, `days_since_anyf`, `n_viirs`) | Trước khi vá, chạy lại công thức trên số đếm hiện có. Kết quả **khớp tuyệt đối** với cube trong 2014-01-01..2026-12-07. |
| Sai khác ở hai đầu chuỗi | Đầu chuỗi (2011–09/2013) lệch do cube gốc được dựng có ngày khởi động trước 2011. 3 ngày cuối lệch do dùng dữ liệu NRT khác. Không đụng vùng vá. |
| Thay đổi trước 01/08/2026 | Không có. Có `assert` trong script. |
| Cube lúc train | Không đổi: 210 tệp, so kích thước và thời điểm sửa. |

**Ô-ngày cháy trung bình mỗi ngày (sau vá):**

| | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|
| Tháng 8 | 31,7 | 40,4 | 49,1 | 48,7 | 45,7 | 57,7 | 37,2 | **23,2** |
| Tháng 9 | 45,5 | 42,9 | 42,5 | 43,7 | 41,5 | 35,8 | 37,1 | 42,6 |

- Tháng 8/2026 thấp nhất trong 8 năm.
- Kiểm tra bằng nguồn độc lập NOAA-21: tháng 8/2026 cũng thấp nhất, 17,4 so với 20,7–35,2 của 2023–2025.

  Vậy đây là một tháng ít cháy thật, không phải dữ liệu vá bị thiếu.
- Tháng 9/2026 ở mức bình thường.

### 3.3 Phạm vi ảnh hưởng

- **Không ảnh hưởng** E9 và F5 trong `shared/`. F5 train tới 12/2025 và tune 01–07/2026, đều trước khoảng trống.
- **Cần cho:**
  - Mọi lần train hay tune về sau có dùng dữ liệu từ 08/2026.
  - Đánh giá năm 2027. Các đặc trưng nhìn 365 ngày của năm 2027 vẫn chứa tháng 8–9/2026.
- **Còn lại cho giai đoạn 3:**
  - Xuất lại bảng hàng (script 14, 22) từ `feat_lu_gap/`, nếu lần chốt dùng dữ liệu sau 07/2026.
  - Khoảng trống MODIS (31/08 → 20/09/2026) chưa vá. Phần VIIRS của `anyf` đã được vá.

---

## 4. Việc tiếp theo và quyết định cần anh duyệt

1. **Giai đoạn 1 trên Modal GPU (≈ $4,7)**, tính theo bảng giá dùng khi lập kế hoạch:
   - 1a: M2b × 3 seed trên fold A và B (≈ $4,2, khoảng 1 giờ trên T4).
   - 1b: U-Net đa nhiệm × 3 seed (≈ $0,5).
   - Sau đó ghép với E9 qua hàm trộn 3 tham số, chấm theo quy tắc chấp nhận.
   - Kỳ vọng ΔPR-AUC 24h là +0,002 → +0,008.
   - **Anh xem lại số dư Modal trước khi chạy.**
2. **NOAA-21 (quyết định 2a).** Đề xuất:
   - Không train lại theo nhãn 3 vệ tinh.
   - Dùng NOAA-21 thay S-NPP từ 03/11/2026 để nhãn năm 2027 vẫn là 2 vệ tinh.
   - Có thể báo cáo thêm PR-AUC theo LU3 như số đo phụ.
3. **Himawari (0d):** bỏ qua, trừ khi anh muốn đăng ký JAXA P-Tree.

---

## 5. Tệp

**Script** (trong `ml_pipeline/06_grid010/`):

| Tệp | Nội dung |
|---|---|
| `43_g010_fetch_firms_sp.py` | Tải lưu trữ SP của FIRMS: NOAA-21 từ 01/03/2023, S-NPP và NOAA-20 cho khoảng trống. Kiểm tra cách tra lớp phủ đất. Tạo tệp điểm vá. Biến `G010_SP_PARTS` chọn phần cần chạy (`n21`, `gap`). |
| `44_g010_n21_label_measure.py` | 0a: độ trùng giữa 3 vệ tinh, mức tăng nhãn, chấm lại v3, v5, v5U, E9 theo LU2 và LU3 |
| `45_g010_stack_meta.py` | 0b: 5 bộ trộn, bootstrap theo ngày, quy tắc chấp nhận |
| `46_g010_gap_patch_build.py` | 0c: chạy script 18 với phần vá vào thư mục mới, vá đặc trưng VIIRS mọi vệ tinh, kiểm tra |
| `18_g010_build_lu_labels.py` (sửa) | Thêm `G010_GAP_PATCH=1` và `G010_LU_TAG`. Chạy mặc định thì không đổi gì. |

**Dữ liệu:**

| Tệp | Nội dung |
|---|---|
| `data/v4/raw/firms_sp/` | CSV tải về, mỗi tệp 5 ngày (bộ nhớ đệm) |
| `data/v4/interim/firms_n21_sp_points.parquet` | 166.025 điểm NOAA-21 SP trong Việt Nam |
| `data/v4/interim/firms_sp_gap_patch_points.parquet` | 4.238 điểm vá |
| `data/v5/cube/feat_lu_gap/`, `data/v5/cube/labels_lu_gap/` | Cube đã vá. Mảng được tính lại là tệp riêng; các mảng còn lại là liên kết cứng tới cube gốc. |

**Kết quả** (trong `data/05_multimodal_fusion/g010/`):

| Tệp | Bước |
|---|---|
| `g010_firms_sp_fetch.json` | Tải dữ liệu |
| `g010_n21_label_measure.json` | 0a |
| `g010_stack_meta.json` | 0b |
| `g010_gap_patch_build.json` | 0c |

Mỗi tệp có tệp `.log` đi kèm. Bước 0c có hai log: `g010_gap_patch_build.log` là lần chạy đầu (nhãn đạt, phần đặc trưng VIIRS dừng ở bước kiểm tra vì so cả hai đầu chuỗi), `g010_gap_patch_build_aux.log` là lần chạy đạt.

**Chạy lại:**

```
PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/43_g010_fetch_firms_sp.py
PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/44_g010_n21_label_measure.py
PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/45_g010_stack_meta.py
PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/46_g010_gap_patch_build.py
```

| Script | Thời gian chạy |
|---|---|
| 43 | Khoảng 30 phút khi tải lại từ đầu; khoảng 2 phút khi đã có bộ nhớ đệm |
| 44 | Khoảng 2 phút |
| 45 | Khoảng 23 phút |
| 46 | Khoảng 2 phút |
