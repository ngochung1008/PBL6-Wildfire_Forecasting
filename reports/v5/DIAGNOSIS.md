# Chẩn đoán mô hình v4.2 (Bước 0 của kế hoạch v5)

Ngày chạy: 21/12/2026. Script: `scripts/v5_diagnosis.py` (chỉ đọc dữ liệu và mô hình có sẵn, không huấn luyện). Số liệu
gốc: `reports/v5/diagnosis.json`, `by_region.csv`, `by_month.csv`, `press_events_detection.csv`.

**Giao thức.** Tập test 01/01/2025 → 10/12/2026 (648 ngày có dữ liệu vệ tinh, 2.793 ô, 1.809.864 ô-ngày, 31.838 ô-ngày
có cháy). Dự báo trước 1 ngày bằng `fire_core` (không dùng dự báo thời tiết NWP), ngưỡng cảnh báo toàn quốc 0,1457
(chọn trên 2024). Nhãn cháy = điểm VIIRS lớp rừng của một vệ tinh chính mỗi ngày. Vùng = 8 vùng kinh tế – xã hội theo
63 tỉnh cũ. "Cháy mới" = ô không có cháy 1–2 ngày trước ngày phát bản tin (biết được lúc dự báo).

Toàn quốc: PR-AUC **0,170** (khí hậu 0,102, Nesterov 0,043, FWI 0,051); 42 ô cảnh báo/ngày; precision 0,249; recall 21,3%.
Khớp với `reports/v4/fire_capture_check.json`.

---

## Kết luận ngắn

1. **Ngưỡng toàn quốc dồn gần hết cảnh báo vào Tây Nguyên và Tây Bắc.** Hai vùng này nhận 33,5 trên 42 ô cảnh báo mỗi
   ngày. Đông Bắc có 14,5% số đám cháy nhưng chỉ nhận **0,4 ô/ngày**, nên chỉ cảnh báo được **2,6%** số đám cháy. Bắc
   Trung Bộ nhận 1,7 ô/ngày và cảnh báo được 4,7%. Trong khi đó, khả năng **xếp hạng trong vùng** của mô hình ở Đông Bắc
   không tệ (PR-AUC 0,124, gấp 4,3 lần khí hậu). Vậy vấn đề nằm nhiều ở **cách phân bổ cảnh báo** hơn là ở mô hình.
   → Giả thuyết 5 (ngưỡng chung) **đúng, và là nguyên nhân lớn nhất**.
2. **Mô hình gần như chỉ dựa vào lịch sử cháy.** 86% tầm quan trọng (gain) của `fire_core_s` thuộc nhóm lịch sử cháy:
   43% là khí hậu cháy nhiều năm, 43% là cháy gần đây của ô và lân cận. Thời tiết chỉ chiếm 5%. Vì vậy mô hình không
   nhận ra **mùa cháy bất thường của cả một vùng**. Xuân 2025, VIIRS đo ở Đông Bắc 4.106 điểm (tháng 3–4), nhiều nhất
   trong 4 năm (2024: 2.433), nhưng mô hình bắt được **0%** cháy Đông Bắc tháng 3 ở top 5% toàn quốc.
   → Giả thuyết 1 (học "lịch sử cháy" thay vì điều kiện cháy) **đúng**.
3. **Cháy mới chiếm 73% số ô-ngày cháy** nhưng chỉ 11,3% được cảnh báo. Với cháy đang diễn ra con số là 48,6%.
   PR-AUC trên riêng cháy mới là 0,099, so với khí hậu 0,065.
4. **Thiếu nhãn ở miền Bắc có thật, nhưng không giải thích hết.**
   - Theo bức xạ ERA5 (ước lượng gián tiếp), tháng 1–4 Đông Bắc có **54%** ngày nhiều mây, ĐB sông Hồng 55%, Bắc Trung
     Bộ 40%. Tây Nguyên chỉ 8%, Đông Nam Bộ 3%.
   - Đúng mùa cháy miền Bắc, vệ tinh bị che phần lớn thời gian.
   - Trong 14 vụ báo chí ở tập test, **9 vụ không có điểm VIIRS nào trong 10 km, ±1 ngày**. Nới ra ±2 ngày và 25 km thì
     gần như vụ nào cũng có điểm lân cận.
   - Toạ độ vụ báo chí thường chỉ đến cấp xã, và đám cháy có thể ngắn, nằm giữa hai lần vệ tinh bay qua.
   → Giả thuyết 2 **đúng một phần**.
5. **Nhãn chỉ lấy một vệ tinh và chỉ lớp "rừng" là chọn lựa hợp lý.** Nếu dùng mọi vệ tinh và thêm lớp cây bụi thưa thì
   số ô-ngày cháy tăng 48%, nhưng tăng **đều ở mọi vùng** (1,4–1,5×; riêng ĐB sông Hồng 2,1×). Cách gán nhãn này không
   phải lý do khiến miền Bắc bị bỏ sót.

## A. Theo vùng (test, dự báo trước 1 ngày)

| Vùng | % ô | % đám cháy | PR-AUC v4 | khí hậu | FWI | Cảnh báo/ngày | Recall ở ngưỡng | Recall top 5% toàn quốc | Recall cháy mới |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tây Bắc | 11,5 | 14,6 | 0,270 | 0,149 | 0,165 | 13,2 | **46,1%** | 47,7% | 28,6% |
| Đông Bắc | 20,0 | 14,5 | 0,124 | 0,029 | 0,052 | **0,4** | **2,6%** | 16,8% | 0,2% |
| ĐB sông Hồng | 4,7 | 0,5 | 0,028 | 0,009 | 0,006 | 0 | 0% | 1,2% | 0% |
| Bắc Trung Bộ | 15,7 | 16,7 | 0,113 | 0,060 | 0,033 | 1,7 | **4,7%** | 26,5% | 2,2% |
| Nam Trung Bộ | 13,0 | 23,0 | 0,166 | 0,105 | 0,045 | 6,4 | 14,9% | 48,1% | 6,6% |
| Tây Nguyên | 16,3 | 23,4 | 0,230 | 0,156 | 0,091 | 20,2 | 42,5% | 47,9% | 26,6% |
| Đông Nam Bộ | 6,9 | 4,7 | 0,038 | 0,029 | 0,022 | 0 | 0% | 2,9% | 1,9% |
| ĐBSCL | 12,0 | 2,6 | 0,056 | 0,019 | 0,013 | 0 | 0% | 0,4% | 0,1% |

Ghi chú:
- PR-AUC giữa các vùng không so trực tiếp được vì tỉ lệ cháy nền khác nhau. Nên xem **v4 hơn khí hậu bao nhiêu lần**:
  Đông Bắc gấp 4,3 lần, Tây Bắc 1,8 lần.
- **Top 5% trong vùng** (mỗi vùng tự lấy 5% ô của mình) cho recall từ 17% (Đông Nam Bộ) đến 40% (ĐB sông Hồng). Nghĩa
  là ở mọi vùng, mô hình vẫn đẩy ô cháy lên đầu danh sách của vùng.

## B. Theo tháng

Toàn quốc, mùa cao điểm tháng 3–4: PR-AUC 0,22, recall 33–36%. Mùa mưa tháng 6–8: recall ở ngưỡng chỉ 1–6%, nhưng top
5% vẫn bắt được 47–59%. Lý do là xác suất mùa mưa thấp nên hầu như không ô nào vượt ngưỡng.

Recall top 5% toàn quốc theo vùng × tháng (ô trống: dưới 20 ô-ngày cháy):

| Vùng | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tây Bắc | 0,33 | 0,41 | 0,55 | 0,55 | 0,26 | 0,00 | | | 0,10 | 0,26 | 0,48 | 0,37 |
| Đông Bắc | 0,36 | 0,13 | **0,00** | **0,02** | 0,09 | 0,15 | 0,12 | 0,00 | 0,04 | 0,12 | 0,25 | 0,25 |
| Bắc Trung Bộ | 0,34 | 0,09 | **0,02** | 0,14 | 0,35 | 0,39 | 0,23 | 0,32 | 0,28 | 0,27 | 0,55 | 0,48 |
| Nam Trung Bộ | 0,25 | 0,32 | 0,15 | 0,24 | 0,58 | 0,71 | 0,77 | 0,80 | 0,80 | 0,76 | 0,49 | 0,16 |
| Tây Nguyên | 0,46 | 0,70 | 0,50 | 0,40 | 0,38 | 0,31 | 0,35 | 0,48 | 0,24 | 0,17 | 0,03 | 0,10 |

Tháng 3–4 là lúc Tây Bắc và Tây Nguyên cháy nhiều nhất. Danh sách 5% toàn quốc bị lấp đầy bởi hai vùng này, nên Đông Bắc
và Bắc Trung Bộ (cháy cùng thời điểm) bị đẩy ra ngoài. **Đây đúng là thời điểm của cụm vụ báo chí tháng 3–4/2025.**

## C. Mô hình dựa vào đâu (gain, `models/v4/*_importance.csv`)

| Nhóm đặc trưng | `fire_core_s` | `fire_nwp` |
|---|---:|---:|
| Khí hậu cháy / mùa (trung bình nhiều năm) | 42,9% | 63,2% |
| Lịch sử cháy gần đây của ô và lân cận | 42,9% | 12,1% |
| Thời tiết, độ ẩm nhiên liệu đến ngày as-of | 5,4% | 4,1% |
| Dự báo thời tiết ngày mục tiêu (NWP) | — | 10,9% |
| Lịch | 4,3% | 4,8% |
| Tĩnh (nhiên liệu, địa hình, con người) | 3,0% | 2,8% |

Đứng đầu: `T_clim_ff_nb1` (19,7%), `T_clim_vall` (8,8%), `T_clim_ff` (7,2%), `t0_clim_ff`, `ff_7d`, `ff_30d`.

## D. Giả thuyết 2 — thiếu nhãn

**Mây (ước lượng).** Tỉ lệ ngày nhiều mây, tính là ngày có bức xạ ERA5 dưới 60% mức trời quang của chính ô đó cùng tháng,
giai đoạn 2013–2024. Đây là **đại lượng gián tiếp**: bức xạ trung bình cả ngày, không phải ảnh mây lúc vệ tinh bay qua.

| Vùng | Tháng 1–4 | 5–8 | 9–12 | Tỉ lệ ô-ngày có nhãn cháy 2013–2024 |
|---|---:|---:|---:|---:|
| Đông Bắc | **54%** | 32% | 41% | 1,1% |
| ĐB sông Hồng | **55%** | 32% | 40% | 0,2% |
| Bắc Trung Bộ | 40% | 23% | 42% | 1,8% |
| Tây Bắc | 34% | 29% | 32% | 3,5% |
| Nam Trung Bộ | 15% | 12% | 26% | 3,5% |
| Tây Nguyên | 8% | 16% | 20% | 4,0% |

**Vụ báo chí** (từ 2024, không tính đa giác GFA; 27 vụ, trong đó 14 vụ ở tập test):

| | Test (14) | 2024 (13) |
|---|---:|---:|
| Có điểm VIIRS bất kỳ trong 10 km, ±1 ngày | 5 | 7 |
| … của vệ tinh dùng làm nhãn | 3 | 6 |
| … lớp rừng của vệ tinh dùng làm nhãn | 3 | 6 |
| Có điểm MODIS trong 10 km | 0 | 4 |
| Ô 0,1° của vụ có nhãn cháy | 1 | 3 |

Kiểm tra thêm:
- Dữ liệu VIIRS tháng 4/2025 **không bị khuyết**: mỗi ngày 140–850 điểm trên cả nước.
- Với cửa sổ ±2 ngày, 13/16 vụ báo chí 2025–2026 có điểm VIIRS trong 25 km.
- Vụ Lạng Sơn 01/03/2025 (5.700 ha theo báo) có 4 điểm trong 10 km và 51 điểm trong 25 km. Mô hình chỉ cho p = 0,003.
  Đây là ca bỏ sót do mô hình, không phải do thiếu nhãn.

## Hệ quả cho Bước 1 (đã đưa vào `vnfire/models/experiments_v5.py`)

| Thí nghiệm | Nhắm vào |
|---|---|
| Chính sách cảnh báo **cùng tổng diện tích, chia hạn mức theo vùng** (không cần huấn luyện lại) | Kết luận 1 |
| Ngưỡng F1 riêng từng vùng (chọn trên 2024) | Kết luận 1 |
| E1: trọng số mẫu dương theo vùng | Kết luận 1–2 |
| E2: 10 đặc trưng cấp vùng: hoạt động cháy cả vùng 7 ngày và dị thường so với khí hậu; vị trí thời tiết của ô trong vùng; chỉ số khô nóng (t_max_z − rh_min_7d_z); khí hậu cháy vùng | Kết luận 2 (mùa cháy bất thường của cả vùng) |
| E3: mô hình "điều kiện" không dùng lịch sử cháy, trộn với mô hình chính | Kết luận 3 (cháy mới) |
| E4: huấn luyện trên nhãn mở rộng (mọi vệ tinh, rừng + cây bụi thưa), chấm trên nhãn gốc | Kết luận 4–5 |
| E5: E2 + E1 | |

Chưa làm vì cần dữ liệu mới:
- chỉ số gió Lào (cube chưa có hướng gió);
- mây thật lúc vệ tinh bay qua (VIIRS cloud mask);
- lịch đốt thực bì theo địa phương.
