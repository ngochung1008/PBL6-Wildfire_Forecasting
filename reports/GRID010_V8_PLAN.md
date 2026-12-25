# Lưới 0,1° — E9 sai ở đâu, trần còn bao xa, và kế hoạch đợt train mới (v8)

Ngày 2026-12-25. Chỉ phân tích, chưa train gì.

- Script: [42_g010_e9_error_review.py](../ml_pipeline/06_grid010/42_g010_e9_error_review.py), chạy trên CPU máy khoảng 7 phút, $0.
- Kết quả: `data/05_multimodal_fusion/g010/g010_e9_error_review.json`.

**Dữ liệu dùng để kết luận:**
- **2023 + 2024 (fold A + B).** Mọi kết luận và kế hoạch dựa trên hai năm này.
- **Test 2025–26 (fold T)** chỉ dùng để xác nhận các kiểu lỗi có lặp lại không, vì Test đã chấm 2 lần.

**Cách chấm:**
- Nhãn LU = điểm cháy VIIRS của S-NPP và NOAA-20, chỉ tính lửa trong rừng và đất hoang.
- Điểm vận hành là tầng A: isotonic cộng ngưỡng F1, chọn trên năm tune của từng fold.

---

## 0. Tóm tắt

1. **Lỗi của E9 có cùng kiểu với v5U, chỉ nhẹ hơn một chút.**
   - 74% báo giả (24h) là cháy ở ô kề, 12% là ô cháy muộn 1–3 ngày, 8,5% là ô vừa cháy rồi tắt.
   - Chỉ **3,1%** báo giả không có dấu hiệu cháy nào quanh đó (v5U: 4,0%), tức khoảng 2,6 ô mỗi ngày.
   - Bỏ sót nhiều nhất là **cháy tái phát** (52%), tức ô đã cháy 4–30 ngày trước rồi cháy lại.
2. **Trần nằm ở nhãn.**
   - Hai vệ tinh bay qua cùng ngày, cách nhau khoảng 50 phút, nhưng chỉ **24%** ô-ngày cháy được cả hai cùng thấy.
   - Mỗi vệ tinh chỉ thấy khoảng **38%** số ô-ngày cháy mà vệ tinh kia thấy.
   - Ước lượng theo kiểu "bắt – thả – bắt lại": nhãn 2 vệ tinh ghi được **nhiều nhất khoảng 49–62%** số ô-ngày có cháy mà VIIRS có thể thấy được.
3. **PR-AUC 0,6 ở 24h ngang mức của một "nhà tiên tri".** Nhà tiên tri ở đây là người biết chính xác ngày mai ô nào cháy.
   - Trên nhãn hiện tại, nhà tiên tri chỉ đạt PR-AUC khoảng **0,49–0,62**; nếu biết cả cỡ đám cháy thì khoảng **0,64**.
   - E9 đạt **0,41** (2023–24) và **0,36** (Test), tức khoảng 60–85% mức của nhà tiên tri (tùy cách ước lượng trần).
   - Vì vậy không thể đạt 0,6 bằng một mô hình dự báo, nếu vẫn chấm đúng từng ô 0,1° trên nhãn này.
4. **Những chỗ yếu đều là chỗ nhãn yếu.**
   - Cháy mới: nhãn chỉ ghi được ≤31%.
   - ĐB sông Hồng, ĐBSCL, Đông Nam Bộ: nhãn ghi được ≤25–40%.
   - Cháy nhỏ (FRP <5 MW, 47% số ô cháy): nhãn ghi được ≤35%.
   - Thứ tự 8 vùng xếp theo PR-AUC của E9 gần như trùng với thứ tự xếp theo chất lượng nhãn.
5. **Số vệ tinh trong nhãn quyết định PR-AUC đo được.**
   - Cùng mô hình E9, cùng các ô-ngày: chấm theo nhãn **một** vệ tinh cho PR-AUC 24h là **0,32**; chấm theo nhãn **hai** vệ tinh là **0,41** (+0,09).
   - Từ 02/11/2026 nhãn chỉ còn NOAA-20. Nếu không thêm NOAA-21 thì PR-AUC đo năm 2027 sẽ tụt khoảng 0,08–0,10, dù mô hình không kém đi.
6. **Thêm dữ liệu Himawari giúp rất ít cho bản tin 24h.**
   - 92% ca cháy mới chỉ được thấy ở lượt quét trưa 13:30 của ngày đích, tức bắt đầu sau lúc phát bản tin.
   - Chỉ khoảng **7%** số ca bỏ sót là đám cháy đã bùng lên trước 01:30 mà mô hình không biết. Đây là giới hạn trên của phần Himawari có thể giúp.
   - Vì vậy chỉ nên thử 1 tháng trước, không tải toàn bộ.
7. **Kế hoạch v8 có ba nhánh:**

   | Nhánh | Nội dung | Chi phí | Kỳ vọng |
   |---|---|---|---|
   | Mô hình | M2b, U-Net đa nhiệm, stacking | ≈ $5 Modal + CPU | +0,002 → +0,008 PR-AUC |
   | Nhãn và dữ liệu | Đo NOAA-21 trước, thử Himawari 1 tháng, bản đồ rừng trồng | $0 | NOAA-21 có thể làm PR-AUC đo được tăng vài phần trăm, nhưng phải đổi nhãn |
   | Cách đo | Chấm theo vùng 3×3 hoặc theo cháy lớn, làm KPI phụ | $0 | E9 đã đạt **0,66** (2023–24) / **0,61** (Test) khi chấm theo 3×3 |

---

## 1. Hạn chế hiện tại của E9 (nhắc lại)

| # | Hạn chế | Nguồn |
|---|---|---|
| 1 | PR-AUC 24h chấm đúng từng ô: 0,41 (2023–24), **0,36** (Test 2025–26) | Báo cáo Test, mục 2 |
| 2 | Hơn v5U rất ít (+0,004 PR-AUC), phải dùng 9 mạng | Báo cáo v7, mục 6 |
| 3 | Tầng A gần như không cảnh báo ở **Đông Nam Bộ** (recall 0,7–3%), **ĐB sông Hồng** (2–3%), **ĐBSCL** (9–15%) | Mục 2.6 |
| 4 | Mùa mưa (tháng 5–12) PR-AUC chỉ 0,12–0,28 | Mục 2.7 |
| 5 | Cháy mới (ô 3×3 sạch 7 ngày): PR-AUC 0,065 (24h), recall 2,8% | Mục 2.4 |
| 6 | Độ phủ GFA (điểm bắt lửa độc lập, bỏ đất trồng) thấp hơn v5U 1–4 điểm | Báo cáo Test, mục 6.3 |
| 7 | Từ 02/11/2026 nhãn chỉ còn 1 vệ tinh; mất nhãn 53 ngày (30/07 → 23/09/2026) | README `shared/` |
| 8 | Thời tiết tương lai khi train là mô phỏng (ERA5 cộng sai số thật) | README `shared/` |

---

## 2. E9 sai ở đâu

### 2.1 Tổng quan tại điểm vận hành (tầng A)

| Cửa sổ | Giai đoạn | E9 P / R / PR | E9 cảnh báo/ngày | v5U P / R / PR | v5U cảnh báo/ngày |
|---|---|---|---|---|---|
| 24h | 2023–24 | 0,375 / 0,492 / **0,411** | 133 | 0,371 / 0,489 / 0,408 | 134 |
| 24h | Test 25–26 | 0,377 / 0,399 / **0,358** | 92 | 0,351 / 0,426 / 0,354 | 106 |
| 48h | 2023–24 | 0,448 / 0,555 / **0,513** | 217 | 0,440 / 0,554 / 0,509 | 220 |
| 48h | Test 25–26 | 0,427 / 0,496 / **0,458** | 178 | 0,427 / 0,490 / 0,454 | 176 |
| 72h | 2023–24 | 0,487 / 0,592 / **0,571** | 289 | 0,484 / 0,590 / 0,566 | 290 |
| 72h | Test 25–26 | 0,459 / 0,552 / **0,516** | 254 | 0,468 / 0,531 / 0,512 | 240 |

24h, 2023–24 (đơn vị: ô-ngày):

| | Báo đúng (TP) | Báo giả (FP) | Bỏ sót (FN) |
|---|---|---|---|
| E9 | 36.364 | 60.602 | 37.532 |
| v5U | 36.146 | 61.281 | 37.750 |

### 2.2 Báo giả: vì sao?

Mỗi báo giả được xếp vào **một** nguyên nhân, xét theo thứ tự ưu tiên từ trên xuống. Số trong ngoặc là Test 2025–26.

| Nguyên nhân | 24h | 48h | 72h |
|---|---|---|---|
| 1. Cháy ở ô kề (3×3), cùng cửa sổ | **74,1%** (72,4%) | 81,1% (78,5%) | 84,0% (81,5%) |
| 2. Ô cháy muộn 1–3 ngày sau cửa sổ | 12,2% (12,2%) | 7,0% (6,9%) | 4,5% (4,7%) |
| 3. Ô có lửa khác loại (nông nghiệp / MODIS) | 0,6% (0,8%) | 0,7% (1,0%) | 0,8% (1,1%) |
| 4. Mây che ≥50% lúc vệ tinh bay qua | 1,6% (1,7%) | 2,6% (2,7%) | 3,4% (3,8%) |
| 5. Ô vừa cháy ≤7 ngày, đã tắt | 8,5% (9,6%) | 5,2% (6,5%) | 3,6% (4,6%) |
| 6. Báo giả "thật", không có dấu hiệu gì | **3,1%** (3,3%) | 3,4% (4,4%) | 3,6% (4,4%) |

- v5U ở 24h, 2023–24: báo giả "thật" 4,0%, ô kề 73,3%. E9 bớt được khoảng một phần tư số báo giả "thật".
- Kết luận: **cứ khoảng 97 trên 100 báo giả là ở ngay cạnh, ngay trước hoặc ngay sau một đám cháy thật.**

### 2.3 Bỏ sót: ở đâu?

Mỗi ca bỏ sót được xếp theo lịch sử cháy của ô tính đến ngày t0. "Có cảnh báo ô kề" là tỷ lệ ca bỏ sót có cảnh báo ở một ô ngay cạnh cùng ngày (suýt trúng).

| Chế độ lịch sử | 24h: tỷ lệ bỏ sót | 24h: có cảnh báo ô kề | 72h: tỷ lệ bỏ sót | Test 24h: tỷ lệ bỏ sót |
|---|---|---|---|---|
| 1. Đang cháy (≤3 ngày) | 20,4% | 42,3% | 12,0% | 21,0% |
| 2. **Tái phát (4–30 ngày)** | **51,6%** | 37,6% | **49,0%** | **49,0%** |
| 3. Lân cận cháy (ô kề cháy trong 7 ngày) | 17,9% | 36,5% | 22,1% | 18,5% |
| 4. Cháy mới (3×3 sạch 7 ngày) | 10,1% | 9,4% | 16,9% | 11,5% |
| **Tất cả** | 100% | **35,5%** | 100% | 100% (31,3% có cảnh báo ô kề) |

### 2.4 E9 tốt đến đâu ở từng chế độ (24h, 2023–24)

| Chế độ | Tỷ lệ trong số ô cháy | Tỷ lệ nền | PR-AUC | Recall | Precision | Tỷ lệ trong số cảnh báo |
|---|---|---|---|---|---|---|
| 1. Đang cháy | 46,1% | 19,9% | **0,585** | 0,775 | 0,418 | 65,1% |
| 2. Tái phát | 38,8% | 5,1% | 0,263 | 0,324 | 0,298 | 32,2% |
| 3. Lân cận | 9,9% | 1,95% | 0,124 | 0,081 | 0,272 | 2,2% |
| 4. Cháy mới | 5,3% | 0,42% | 0,065 | 0,028 | 0,254 | 0,4% |

Ở 72h, PR-AUC theo bốn chế độ lần lượt là 0,776 / 0,489 / 0,253 / 0,167.

Test 2025–26, 24h:

| Chế độ | PR-AUC | Recall |
|---|---|---|
| Đang cháy | 0,535 | 0,698 |
| Tái phát | 0,236 | 0,247 |
| Lân cận | 0,133 | 0,078 |
| Cháy mới | 0,076 | 0,020 |

### 2.5 Đám cháy nào bị bỏ sót: độ mạnh của nhãn (24h)

| Nhóm ô cháy | Tỷ lệ trong số ô cháy (2023–24) | Recall E9 (2023–24) | Recall E9 (Test) |
|---|---|---|---|
| 1 điểm VIIRS | 57,6% | 0,379 | 0,295 |
| 2–3 điểm | 30,4% | 0,570 | 0,467 |
| ≥4 điểm | 12,0% | **0,836** | 0,749 |
| FRP <5 MW | 46,6% | 0,414 | 0,328 |
| FRP 5–15 MW | 41,6% | 0,534 | 0,438 |
| FRP 15–50 MW | 10,4% | 0,643 | 0,568 |
| FRP ≥50 MW | 1,4% | 0,738 | 0,632 |
| Chỉ 1 trong 2 vệ tinh thấy | 75,6% | 0,430 | 0,342 |
| Cả 2 vệ tinh thấy | 23,2% | **0,704** | 0,590 |

Mô hình bắt tốt đám cháy lớn, rõ. Phần bị bỏ sót chủ yếu là đám cháy **nhỏ, một điểm, chỉ một vệ tinh thấy**. Mục 3.2 cho thấy chính loại này là loại nhãn ngẫu nhiên nhất.

### 2.6 Theo vùng (24h): mô hình yếu ở đâu thì nhãn cũng yếu ở đó

Cột "Nhãn ghi được ≤" là tỷ lệ ô-ngày cháy mà nhãn 2 vệ tinh ghi được, ước lượng trên 2018–2026 (mục 3.2).

| Vùng | Tỷ lệ trong số ô cháy | E9 PR-AUC 2023–24 | E9 recall 2023–24 | E9 PR-AUC Test | Nhãn ghi được ≤ |
|---|---|---|---|---|---|
| Tây Bắc | 20,2% | **0,613** | 0,740 | 0,503 | **0,70** |
| Tây Nguyên | 25,9% | 0,482 | 0,636 | 0,421 | 0,68 |
| Nam Trung Bộ | 18,9% | 0,313 | 0,428 | 0,354 | 0,62 |
| Bắc Trung Bộ | 13,0% | 0,302 | 0,363 | 0,279 | 0,55 |
| Đông Bắc | 12,8% | 0,286 | 0,334 | 0,285 | 0,56 |
| ĐBSCL | 3,1% | 0,173 | 0,154 | 0,173 | 0,28 |
| Đông Nam Bộ | 5,5% | 0,110 | 0,030 | 0,090 | 0,40 |
| ĐB sông Hồng | 0,5% | 0,071 | 0,022 | 0,102 | **0,25** |

Ba vùng yếu nhất cũng là ba vùng có nhãn yếu nhất. Ở đó đám cháy nhỏ: đốt đồng, đốt trong rừng trồng.

### 2.7 Theo mùa (24h, 2023–24)

| Tháng | E9 PR-AUC | Nhãn ghi được ≤ |
|---|---|---|
| 1 | 0,40 | 0,62 |
| 2–4 (mùa cháy chính) | **0,50–0,52** | **0,67–0,69** |
| 5 | 0,28 | 0,53 |
| 6–7 | 0,12–0,15 | 0,48–0,51 |
| 8–12 | 0,16–0,24 | 0,46–0,54 |

### 2.8 Muốn bắt được nhiều hơn thì phải trả bao nhiêu báo giả?

Xếp hạng theo xác suất E9 trên 2023–24. Dòng đầu là điểm vận hành hiện tại.

| Recall mong muốn | 24h: cảnh báo/ngày | 24h: precision | 72h: cảnh báo/ngày | 72h: precision |
|---|---|---|---|---|
| 0,49 (tầng A hiện tại) | 133 | 0,375 | — | — |
| 0,6 | 201 | 0,304 | 295 | 0,483 |
| 0,7 | 291 | 0,245 | 407 | 0,409 |
| 0,8 | 425 | 0,191 | 563 | 0,338 |
| 0,9 | 662 | 0,138 | 831 | 0,257 |

Muốn recall 24h đạt 0,8 thì phải phát khoảng 3,2 lần số cảnh báo hiện tại, và precision chỉ còn 0,19.

---

## 3. Còn bao nhiêu chỗ để tăng?

### 3.1 Nếu mô hình đúng hoàn toàn ở một nhóm thì PR-AUC lên bao nhiêu?

Cách tính: giữ nguyên dự báo của E9, chỉ "chữa" đúng một nhóm. Với nhóm ô cháy, đẩy chúng lên đầu bảng xếp hạng. Với nhóm báo giả, đẩy chúng xuống cuối. Đây là **giới hạn trên** của phần lợi có thể lấy từ nhóm đó.

| Nhóm được chữa hoàn toàn | ΔPR 24h (2023–24) | ΔPR 24h (Test) | ΔPR 72h (2023–24) |
|---|---|---|---|
| Ô cháy "đang cháy" | +0,220 | +0,226 | +0,109 |
| Ô cháy **tái phát** | **+0,330** | **+0,350** | **+0,245** |
| Ô cháy lân cận | +0,122 | +0,150 | +0,104 |
| Ô cháy mới | +0,074 | +0,100 | +0,081 |
| Báo giả do cháy ô kề (định vị hoàn hảo) | **+0,231** | +0,211 | +0,250 |
| Báo giả do cháy muộn (đúng thời điểm hoàn hảo) | +0,021 | +0,022 | +0,008 |
| Báo giả do ô vừa cháy đã tắt | +0,019 | +0,023 | +0,011 |
| Báo giả "thật" (không dấu hiệu) | **+0,016** | +0,020 | +0,018 |

PR-AUC gốc: 0,411 (24h, 2023–24) và 0,358 (24h, Test).

**Đọc bảng**
- Phần lợi lớn nằm ở **cháy tái phát** và **định vị đúng ô**. Mục 3.2 cho thấy cả hai gắn chặt với nhiễu nhãn: ô "tái phát" phần lớn là đám cháy chưa tắt nhưng bị vệ tinh bỏ sót vài ngày; lệch ô phần lớn là do chính nhãn lệch giữa các ô kề.
- Loại hết báo giả "thật" chỉ thêm được **+0,016**, nên không đáng nhắm vào.
- Cháy mới dù chữa hoàn toàn cũng chỉ thêm tối đa +0,07..+0,10.

### 3.2 Nhãn chắc đến đâu? So hai vệ tinh trong cùng một ngày

Dữ liệu: 2.942 ngày cả S-NPP và NOAA-20 cùng bay (04/2018 → 10/2026), lửa rừng và đất hoang. Cách tính:
- **q** = xác suất một vệ tinh thấy ô cháy, khi vệ tinh kia đã thấy.
- **Nhãn ghi được** = 1 − (1 − q₁)(1 − q₂), theo phương pháp bắt – thả – bắt lại (Lincoln–Petersen).
- Đây là **giới hạn trên**: hai lượt quét chỉ cách nhau khoảng 50 phút, dưới cùng một bầu trời, nên chúng hay cùng thấy và cùng bỏ sót. Phân tầng càng kỹ thì ước lượng càng thấp:

  | Cách tính | Nhãn ghi được ≤ |
  |---|---|
  | Gộp chung | 0,62 |
  | Phân tầng theo vùng × tháng | 0,56 |
  | Phân tầng theo FRP | 0,49 |

| Chỉ số | Giá trị |
|---|---|
| Ô-ngày cháy chỉ S-NPP thấy / chỉ NOAA-20 thấy / cả hai | 108.418 / 114.299 / 68.963 |
| Tỷ lệ cả hai cùng thấy | **23,6%** |
| q của S-NPP / NOAA-20 | 0,376 / 0,389 |
| Nhãn 2 vệ tinh ghi được ≤ | 0,49–0,62 |
| Nhãn 1 vệ tinh ghi được ≤ | 0,30–0,39 |
| F1 giữa hai vệ tinh | **0,38** |
| Chỉ lượt ngày 13:30: q / F1 | 0,35–0,36 / 0,36 |
| Chỉ lượt đêm 01:30: q / F1 | 0,42–0,44 / 0,43 |
| **Chấm nới theo 3×3:** q / nhãn ghi được / F1 | 0,68–0,70 / **0,90** / **0,69** |

**Ô-ngày chỉ S-NPP thấy thì NOAA-20 đã thấy gì?**
- 50,6%: NOAA-20 thấy cháy ở **ô kề** cùng ngày.
- 27,2%: NOAA-20 thấy chính ô đó **trước hoặc sau 1 ngày**.
- 40,7%: NOAA-20 không thấy gì trong 3×3, ±1 ngày.

Hai nhóm đầu có thể chồng nhau. Nghĩa là đến cả vệ tinh "thật" cũng hay "báo lệch ô" và "báo lệch ngày" so với vệ tinh kia, giống hệt kiểu báo giả của E9 (mục 2.2).

**Theo cỡ đám cháy và chế độ lịch sử:**

| Nhóm | q (S-NPP / NOAA-20) | Nhãn 2 vệ tinh ghi được ≤ |
|---|---|---|
| FRP <5 MW (47% ô cháy) | 0,19 / 0,20 | **0,35** |
| FRP 5–15 MW | 0,45 / 0,47 | 0,71 |
| FRP 15–50 MW | 0,66 / 0,68 | 0,89 |
| FRP ≥50 MW | 0,78 / 0,77 | 0,95 |
| Đang cháy (≤3 ngày) | 0,48 / 0,50 | 0,74 |
| Tái phát (4–30 ngày) | 0,30 / 0,31 | 0,52 |
| Lân cận | 0,22 / 0,23 | 0,40 |
| **Cháy mới** | 0,16 / 0,18 | **0,31** |

Theo năm, nhãn ghi được ổn định: 0,55–0,67 (2018 → 2026). Nhãn không xấu đi theo thời gian.

### 3.3 Trần của một "nhà tiên tri"

Giả sử có một mô hình biết chính xác ngày mai ô nào có cháy đủ lớn để VIIRS có thể thấy. Khi chấm trên nhãn, nó vẫn bị tính là "báo giả" ở mọi ô mà vệ tinh bỏ sót. Vì vậy:

| Nhà tiên tri biết… | PR-AUC 24h trên nhãn 2 vệ tinh |
|---|---|
| …ô nào cháy | ≈ nhãn ghi được ≈ **0,49–0,62** |
| …ô nào cháy và cháy lớn hay nhỏ | ≈ **0,64** |
| Để so sánh: E9 | 0,41 (2023–24), 0,36 (Test) |

**Kiểm chứng trực tiếp trên E9:** cùng dự báo, cùng ô-ngày (các ngày có đủ 2 vệ tinh), chỉ đổi nhãn.

| Nhãn dùng để chấm | 24h 2023–24 | 24h Test | 48h 2023–24 | 72h 2023–24 |
|---|---|---|---|---|
| Chỉ S-NPP | 0,319 | 0,279 | 0,421 | 0,483 |
| Chỉ NOAA-20 | 0,315 | 0,283 | 0,418 | 0,482 |
| **S-NPP ∪ NOAA-20 (nhãn hiện tại)** | **0,413** | **0,364** | **0,516** | **0,576** |

Thêm một vệ tinh vào nhãn làm PR-AUC đo được tăng **+0,08..+0,10**, mà mô hình không đổi gì. Nếu có thêm vệ tinh thứ ba (NOAA-21, có từ 17/01/2024) và ba vệ tinh độc lập nhau, nhãn sẽ ghi được khoảng 0,61, so với 0,49 hiện nay (cùng cách phân tầng theo FRP). Mức tăng sẽ nhỏ hơn bước từ 1 lên 2 vệ tinh.

### 3.4 Thời điểm: dữ liệu mới có giúp "thấy trước" không? (24h)

| Chỉ số (24h) | 2023–24 | Test |
|---|---|---|
| Ô cháy mà ngày t0 trong 3×3 chưa có lửa (mô hình "không thể biết") | 35,0% | 39,6% |
| …trong số đó, đã cháy lúc 01:30 ngày đích (lượt đêm) | 11,9% | 10,8% |
| Ca bỏ sót "không thể biết" **và** đã cháy trước 01:30 | **6,8%** số ca bỏ sót | 6,2% |
| Ô cháy có điểm lượt đêm 01:30 trong 3×3 ngày đích | 25,0% | 18,4% |
| Ca bỏ sót có điểm lượt đêm 01:30 trong 3×3 | 15,5% | 13,2% |
| Cháy mới chỉ được thấy ở lượt trưa 13:30 | 92,4% | 92,8% |

**Đọc bảng**
- **Himawari** (vệ tinh địa tĩnh, chụp 10 phút một lần) chỉ có ích nếu thấy được đám cháy bùng lên chiều tối ngày t0. Số ca như vậy tối đa khoảng **7%** số ca bỏ sót.
  - Thêm nữa, pixel 2 km của Himawari khó thấy đám cháy nhỏ (FRP <5 MW), mà đó là loại chiếm đa số.
  - Đám cháy lớn thì VIIRS đã thấy tốt (≥0,89).
  - Vì vậy chỉ nên **thử 1 tháng** để đo, không tải toàn bộ 2015–2026.
- **Phát bản tin sau lượt quét đêm 01:30** (đổi giờ phát, không cần dữ liệu mới) giúp tối đa khoảng 15% số ca bỏ sót, chủ yếu là đám cháy đang cháy. Nhưng làm vậy là đổi bài toán (mục tiêu chỉ còn lượt ngày 13:30), nên chỉ ghi nhận, không đưa vào v8.
- **Cháy mới** gần như luôn bùng lên trong buổi sáng hoặc trưa của chính ngày đích. Không vệ tinh nào thấy được trước lúc phát bản tin.

### 3.5 Các mốc so sánh (24h, 2023–24)

| Cách xếp hạng | PR-AUC |
|---|---|
| "Hôm nay ô có cháy thì mai cháy" | 0,109 |
| Xếp theo chế độ lịch sử (đang cháy > tái phát > lân cận > mới) | 0,201 |
| v3 / v5 / v5U / **E9** | 0,373 / 0,387 / 0,408 / **0,411** |
| E9, chấm nới theo 3×3 | **0,663** (Test 0,612; 48h 0,756; 72h 0,802) |
| E9, coi ô cháy yếu (1 điểm, 1 vệ tinh) là "không cháy" | 0,345 |

### 3.6 Kết luận: đã gần trần chưa?

1. **Với nhãn hiện tại và cách chấm đúng từng ô, E9 đã gần trần.**
   - E9 ≈ 60–85% mức của nhà tiên tri.
   - Mỗi bước sửa mạng trong v7 chỉ thêm vài phần nghìn: 9 mạng so với 1 mạng = +0,004.
   - Phần "chưa lấy được" chủ yếu là nhiễu của chính nhãn: lệch ô, lệch ngày, cháy nhỏ chỉ một vệ tinh thấy. Đó không phải lỗi học.
2. **Phần lợi thật còn lại trong mô hình khá nhỏ**, ước lượng +0,005..+0,01 PR-AUC 24h. Nó nằm ở:
   - cháy tái phát: chuỗi thời gian dài hơn;
   - phân biệt đám cháy lớn với đám cháy nhỏ: học đa nhiệm.
3. **Đòn bẩy lớn hơn là nhãn:**
   - số vệ tinh: NOAA-21 là cần thiết để giữ 2 vệ tinh sau khi S-NPP ngừng;
   - thang đo: chấm theo 3×3.
   Cả hai đều là quyết định về cách đo, không phải sửa mô hình.
4. **Dữ liệu mới cho bài toán 24h ít hứa hẹn:**
   - Himawari ≤7% số ca bỏ sót;
   - cháy mới do người đốt không có nguồn dữ liệu theo ngày.

---

## 4. Kế hoạch đợt train mới (v8)

### 4.1 Nguyên tắc

- **Chọn mô hình trên fold A (2023) và B (2024).** Không dùng Test 2025–26 để chọn hay chỉnh. Năm sạch tiếp theo là 2027, chạy song song.
- **Quy tắc chấp nhận** giống P2 của v7:
  - ΔPR-AUC ≥ 0 ở ít nhất 4/6 ô (2 fold × 3 cửa sổ);
  - khoảng tin cậy bootstrap theo ngày ở 24h không âm;
  - PR-AUC cháy mới và độ phủ 40 vùng không giảm.
- **Nơi chạy:**
  - Việc nhẹ chạy trên CPU máy: LightGBM, stacking, chấm điểm, tải dữ liệu nhỏ.
  - U-Net chạy trên Modal GPU.
  - Không tiến trình nào chạy quá khoảng 1 giờ.
- **Không đụng `shared/`** cho tới bước chốt (giai đoạn 3). Script 23 và 32 giữ nguyên. Không commit.

### 4.2 Giai đoạn 0 — đo trước, CPU máy, $0

| Bước | Việc | Thời gian | Đầu ra / tiêu chí đi tiếp |
|---|---|---|---|
| 0a | **Đo NOAA-21 (chỉ đo, không đổi mô hình).** Tải lưu trữ FIRMS NOAA-21 từ 17/01/2024 đến nay (dùng MAP_KEY trong `.env`; tải dữ liệu nhẹ, mở rộng script 27). Tính q của NOAA-21, độ trùng với S-NPP và NOAA-20. Chấm lại E9 (fold B 2024, fold T 2025–26) theo nhãn 3 vệ tinh. | ~30 phút | Biết nhãn 3 vệ tinh làm PR-AUC đo được tăng bao nhiêu. Là cơ sở cho quyết định 2a. |
| 0b | **Stacking có điều kiện:** thay hàm trộn LR 3 tham số bằng LR hoặc LightGBM nhỏ, đầu vào gồm logit L2, logit U9, chế độ lịch sử, vùng, tháng, số vệ tinh. Fit trên năm tune với cross-fit 2 nửa năm. | ~15 phút | ΔPR so với E9 trên A/B, theo quy tắc 4.1. Kỳ vọng 0 → +0,004. |
| 0c | **Vá 53 ngày nhãn thiếu** (30/07 → 23/09/2026) bằng dữ liệu chuẩn (SP) của FIRMS. | ~10 phút | Nhãn đủ cho lần train F5 cuối. |
| 0d | **Thử Himawari 1 tháng** (03/2024, vùng Việt Nam) từ JAXA P-Tree, sản phẩm L2 WLF: điểm cháy 10 phút, lưới 2 km, CSV. **Anh cần tự đăng ký tài khoản P-Tree** (miễn phí). Đo: (i) tỷ lệ ô-ngày cháy VIIRS mà Himawari cũng thấy; (ii) tỷ lệ ca "không thể biết lúc t0" mà Himawari thấy được ở chiều tối ngày t0. | ~1 giờ tải + 10 phút đo | Đi tiếp (bước 2c) chỉ khi Himawari thấy trước ≥10% số ca bỏ sót. Theo mục 3.4, khả năng thấp. |

**Kết quả giai đoạn 0 (25/12/2026):** xem `reports/GRID010_V8_PHASE0_REPORT.md`.

- 0b: không bộ trộn nào đạt.
- 0a: nhãn 3 vệ tinh làm PR-AUC đo được tăng +0,04..+0,05 do đáp án đầy đủ hơn. Lưu trữ SP của NOAA-21 có từ 01/03/2023, không phải 17/01/2024.
- 0c: đã vá 52/53 ngày, vào cube mới `feat_lu_gap/`.
- 0d: chưa chạy.

### 4.3 Giai đoạn 1 — mô hình, Modal GPU (≈ $5)

| Bước | Việc | Nhắm vào lỗi nào | Lượt / thời gian / chi phí | Kỳ vọng ΔPR 24h |
|---|---|---|---|---|
| 1a | **M2b × 3 seed** trên fold A, B: U-Net cộng transformer theo thời gian, cửa sổ 30 ngày. Đây là mạng đơn có tune AP cao nhất ở v7. Gộp với E9 thành **E12**. | Tái phát: 52% số ca bỏ sót, phần lợi tối đa +0,33 | 6 lượt song song, ~1 giờ trên T4, ≈ $4,2 (có thể thử GPU nhanh hơn để rút thời gian) | +0,001 → +0,004 |
| 1b | **U-Net đa nhiệm × 3 seed** trên A, B. Giữ 3 đầu cháy/không cháy, thêm đầu phụ: số điểm VIIRS (Poisson), FRP ≥5 MW, "cả 2 vệ tinh thấy". | Bỏ sót đám cháy nhỏ; tách tín hiệu chắc chắn khỏi phần nhãn ngẫu nhiên (mục 2.5, 3.2) | 6 lượt, ~15 phút, ≈ $0,5 | 0 → +0,003 |
| 1c | Ghép các mạng đạt của 1a, 1b với kết quả 0b. Chấm bằng script 38 theo quy tắc 4.1. | — | CPU, ~20 phút | Cộng dồn +0,002 → +0,008 |

### 4.4 Giai đoạn 2 — nhãn và dữ liệu mới (chỉ khi giai đoạn 0 cho tín hiệu và anh duyệt)

| Bước | Việc | Điều kiện | Ghi chú |
|---|---|---|---|
| 2a | **Nhãn LU3** = S-NPP ∪ NOAA-20 ∪ NOAA-21 (từ 17/01/2024). Đặc trưng lịch sử cháy cũng dùng 3 vệ tinh; mở rộng đặc trưng số vệ tinh `nsens` cho giá trị 3. Train lại LightGBM (CPU) và 9 U-Net (Modal, ≈ $1,5 cho A+B). | 0a cho thấy PR-AUC đo được tăng rõ, ví dụ ≥ +0,02 | **Đổi nhãn nên mọi số cũ phải chấm lại trên nhãn mới.** Chỉ năm 2024 có NOAA-21 trong các fold phát triển, nên bằng chứng sẽ mỏng. Lợi ích chắc chắn: sau khi S-NPP ngừng, nhãn vẫn là 2 vệ tinh (NOAA-20 + NOAA-21), giống lúc train, và năm 2027 được đo đúng. |
| 2b | **Bản đồ rừng trồng** (WRI SDPT v2.1) làm đặc trưng tĩnh. Nhãn giữ nguyên, theo quyết định trước của anh. | Luôn có thể làm; CPU, $0 | Nhắm vào Đông Nam Bộ (recall 3%). Tổng thể kỳ vọng ≈ 0. Cần kiểm tra Việt Nam có trong bộ dữ liệu không. |
| 2c | **Himawari toàn bộ** 2015–2026, đưa đặc trưng "lửa chiều tối t0" vào. | 0d đạt ngưỡng ≥10% | Dữ liệu lớn; tải qua Modal CPU nếu chậm |

### 4.5 Giai đoạn 3 — chốt

- Gộp các thay đổi đã đạt quy tắc, kèm phần vá nhãn của bước 0c.
- Train lại trên fold F5 (Modal, ≈ $1–3), đóng gói lại `shared/` như lần E9.
- Bắt đầu chạy song song từ 2027-01-01 để có năm đánh giá sạch.

### 4.6 Lịch và chi phí dự kiến

| Giai đoạn | Nơi chạy | Thời gian | Chi phí |
|---|---|---|---|
| 0a–0c | CPU máy | ~1 giờ (chia nhỏ) | $0 |
| 0d (Himawari 1 tháng) | CPU máy | ~1 giờ, sau khi anh có tài khoản | $0 |
| 1a | Modal T4 ×6 | ~1 giờ | ≈ $4,2 |
| 1b | Modal T4 ×6 | ~15 phút | ≈ $0,5 |
| 2a (nếu làm) | CPU + Modal | ~1 giờ | ≈ $1,5 |
| 3 (F5) | Modal | ~15–60 phút | ≈ $1–3 |
| **Tổng** | | | **≈ $5 (giai đoạn 1), tối đa ≈ $10 nếu làm hết** |

Tài khoản Modal mới đã dùng $5,10 trong tháng cho các dự án khác. Cần xem số dư thật trên trang quản lý của Modal trước khi chạy giai đoạn 1.

### 4.7 Kỳ vọng thực tế

| Hạng mục | PR-AUC 24h (2023–24) | Ghi chú |
|---|---|---|
| E9 hiện tại | 0,411 | |
| Sau giai đoạn 1 (cùng nhãn, cùng cách chấm) | **≈ 0,413 → 0,419** | Nhỏ, nhưng là phần lợi thật của mô hình |
| Nếu đổi sang nhãn 3 vệ tinh (2a) | Chưa biết, cần số từ 0a | Phần tăng do nhãn đầy đủ hơn, không so trực tiếp với số cũ |
| Nếu chấm theo 3×3 (KPI phụ) | 0,663 (đã có với E9) | Đã vượt mục tiêu 0,6 |

---

## 5. Không nên làm lại (đã thử, không có lợi)

| Đã thử | Kết quả | Ở đâu |
|---|---|---|
| Bỏ bớt đặc trưng (MODIS thực vật / nhiệt độ bề mặt, 15 đặc trưng không dùng, ENSO) | ≈ 0 hoặc giảm | v7, mục 2 |
| Đặc trưng mây, diện tích đã cháy MCD64A1 ở 0.1° | ≈ 0 | v7, mục 3 |
| Loss bỏ qua ô bị mây che | Giảm | v7, mục 4 |
| M1, M1c (CBAM), M3 (TransUNet), M4 (deformable conv theo gió), M5 (SegFormer) | Không hơn u1 | v7, mục 5 |
| Mô hình riêng cho cháy mới, đặc trưng "bắt lửa" | +1–2% tương đối, không đáng | Báo cáo cháy mới v6 |
| Giảm trọng số nhãn yếu (E3, lưới 0,25°) | Không giúp | Báo cáo E3 v6 |
| Ngưỡng riêng theo vùng | Giảm độ chính xác tổng | v3 |
| Loại cháy rừng trồng khỏi nhãn; quota cảnh báo riêng cho Đông Nam Bộ | Anh đã quyết định không làm | — |

---

## 6. Quyết định cần anh duyệt

1. **Chạy giai đoạn 0 (CPU máy, $0)**, gồm tải lưu trữ NOAA-21 2024–2026 **chỉ để đo** (0a), thử stacking (0b) và vá 53 ngày nhãn thiếu (0c). Đồng ý không?
2. **Thử Himawari 1 tháng (0d)?** Bước này cần anh tự đăng ký tài khoản JAXA P-Tree. Theo mục 3.4, lợi ích có thể chỉ ≤7% số ca bỏ sót, nên có thể bỏ qua.
3. **Giai đoạn 1 trên Modal (≈ $5): M2b × 3 seed và U-Net đa nhiệm.** Đồng ý không, sau khi anh kiểm tra số dư Modal?
4. **KPI phụ:** có báo cáo thêm PR-AUC, precision và recall **chấm theo 3×3** và **theo cháy lớn (FRP ≥5 MW)** cạnh KPI chính chấm từng ô không? Mô hình giữ nguyên, chỉ thêm cách đo.
5. **(Sau khi có số từ 0a) Có chuyển nhãn sang 3 vệ tinh từ 2024 không?** Câu hỏi này để sau, khi đã có số đo.

---

## 7. Tệp

| Tệp | Nội dung |
|---|---|
| `ml_pipeline/06_grid010/42_g010_e9_error_review.py` | Script phân tích của báo cáo này (CPU máy, khoảng 7 phút). Dùng lại `fold_models` của script 40 và các hàm khối dữ liệu của script 34. |
| `data/05_multimodal_fusion/g010/g010_e9_error_review.json` | Toàn bộ số liệu: giải phẫu lỗi (E9 và v5U), phần lợi tối đa từng nhóm, trần nhãn, thời điểm phát hiện, các mốc so sánh. Có cho 24h / 48h / 72h, giai đoạn 2023–24 và Test. |
| `data/05_multimodal_fusion/g010/g010_e9_error_review.log` | Nhật ký lần chạy |

Chạy lại:

```
PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/42_g010_e9_error_review.py
```

**Nguồn dữ liệu đề xuất:**
- NOAA-21 trong lưu trữ FIRMS, có từ 17/01/2024: https://firms.modaps.eosdis.nasa.gov/download/
- Himawari L2 WLF của JAXA P-Tree (toàn đĩa, 2 km, 10 phút, CSV): https://www.eorc.jaxa.jp/ptree/documents/README_H08_L2WLF.txt
- Bản đồ rừng trồng WRI SDPT v2.1: https://datasets.wri.org/datasets/spatial-database-of-planted-trees-sdpt-version-21
