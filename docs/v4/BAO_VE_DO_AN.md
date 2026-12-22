# Tài liệu bảo vệ đồ án — Dự báo cháy rừng Việt Nam v4

> Chuẩn bị ngày 21/12/2026 (giờ VN). Mọi số liệu lấy từ `reports/v4/` và `docs/v4/MODEL_CARD_V4.md`. Không có số nào ước lượng tay.

---

## 1. Thông điệp chính (nói trong 60 giây)
1. Hệ thống trả lời câu hỏi: **"Đứng ở ngày t₀, chỉ dùng dữ liệu đến t₀, ngày t₀ + k (k = 1…90) ô 10 km nào có cháy rừng?"**, chi tiết tới 1 km.
2. Dữ liệu thật 100%:
   - ERA5-Land 2000 → 12/2026.
   - Điểm cháy vệ tinh VIIRS/MODIS của NASA.
   - DEM, lớp phủ, dân số, đường sá.
   - Lịch âm và tập quán đốt (có trích dẫn trong `DATA_SOURCES_AND_CITATIONS.md`).
   - Mọi thời gian theo giờ Việt Nam.
3. Kiểm tra "che dữ liệu" nghiêm ngặt:
   - Train 2012–2023, chọn ngưỡng trên 2024, test 01/01/2025 → 10/12/2026.
   - Có unit test chứng minh không rò rỉ.
4. Chạy thật mỗi ngày trên Modal (cron 18:30 giờ VN) và **tự chấm điểm chính nó** mỗi sáng (07:15).
5. Thắng chỉ số Nesterov (phương pháp Kiểm lâm đang dùng) ở mọi tầm dự báo trên lưới. Nói rõ những chỗ chưa thắng.

## 2. Vì sao số của bản cũ (v3) "cao hơn"? — câu hỏi chắc chắn sẽ bị hỏi
Mô hình cũ vẫn còn nguyên trong `models/fusion`, `models/weather_risk`, `models/thermal_fire`. Các bản v4.0, v4.1, v4.2 nằm ở `models/v4_0`, `models/v4_1`, `models/v4_2` (đang phục vụ = `models/v4`). **Không phiên bản nào bị mất.**

Các con số cao của v3 đo **bài toán khác**, không phải dự báo:

| Con số v3 | Thực chất | Có so được với dự báo không? |
|---|---|---|
| Kênh A "Active wildfire": PR-AUC 0,64–0,68, F1 0,51–0,66 | Đầu vào có **số điểm cháy, FRP, nhiệt độ sáng của chính ngày đó** (`hotspot_count`, `frp_max`, `delta_t_max`). Mô hình chỉ phân loại "điểm nóng đang thấy có phải cháy rừng không" | **Không.** Đây là phát hiện/xác minh, không phải dự báo trước |
| Thermal detector: F1 0,65–0,69 | Chỉ chạy trên các ô **đã có điểm nóng** (tỉ lệ dương 30%, không phải 1,8%) | **Không.** Như trên |
| Accuracy 0,97–0,998 | Có 98,2% ô-ngày không cháy. Mô hình luôn đoán "không cháy" cũng được accuracy 98,2% | **Không dùng accuracy** cho dữ liệu mất cân bằng |
| Kênh B 24h: PR-AUC 0,210, F1 0,285 | Dự báo thật 1 ngày, nhưng **nhãn riêng, tập test riêng** (07/2025 → 2026, nhãn từ mọi điểm nóng qua cổng rừng) | Chỉ so được khi chấm **cùng nhãn, cùng dòng** (xem dưới) |

**So cùng nhãn, cùng dòng** (bảng 4.3 trong Model Card):

| Tầm | v3 | **v4.2 (không dùng dự báo thời tiết)** | v4.2 + dự báo thời tiết |
|---:|---:|---:|---:|
| 1 ngày | 0,163 | **0,172** | 0,207 |
| 2 ngày | 0,146 | **0,149** | 0,183 |
| 3 ngày | 0,134 | **0,136** | 0,171 |

- Tiến trình v4.0 → v4.1 → v4.2 là đi lên liên tục, không có chuyện "bản tốt hơn bị mất":
  - v4.0 thua v3 ở tầm 1–3 ngày.
  - v4.1 sát v3.
  - v4.2 vượt v3.
- v3 chỉ dự báo được 1–3 ngày. v4 phát bản tin 1–7 ngày (tầm có dự báo thời tiết số), có xác suất đã hiệu chỉnh, chi tiết 1 km và chạy hằng ngày.

## 3. Bảng kết quả nên chiếu (test 01/01/2025 → 10/12/2026, tỉ lệ cháy 1,76%)
| Tầm | PR-AUC v4.2 | Nesterov | Khí hậu | F1 v4.2 | Recall@Top 5% ô |
|---:|---:|---:|---:|---:|---:|
| 1 | **0,170** (0,207 khi có dự báo thời tiết) | 0,043 | 0,102 | 0,230 | 0,363 |
| 7 | **0,123** | 0,035 | 0,102 | 0,196 | — |
| 30 | **0,115** | 0,032 | 0,102 | 0,191 | — |
| 90 | **0,108** | 0,021 | 0,102 | 0,188 | 0,306 |

Cách giải thích con số:
- PR-AUC ngẫu nhiên = 0,018 (bằng tỉ lệ cháy). v4.2 cao gấp khoảng 9 lần ở tầm 1 ngày.
- "Recall@Top 5%" = nếu mỗi ngày chỉ tuần tra 5% số ô mà mô hình xếp nguy hiểm nhất, sẽ bắt được 36% số ô có cháy.
- Mô hình mưa chứng minh giới hạn vật lý: Brier skill so với khí hậu +0,20 ở tầm 1 ngày, +0,04 ở tầm 2 ngày, ≤ 0 từ tầm 3 ngày. Vì vậy **dự báo tầm xa là xác suất theo mùa, không phải dự báo thời tiết tất định**. Đây là giới hạn của khí quyển, không phải của mô hình.

### 3b. Lưới 0,05° gộp từ lớp 1 km (`reports/v4/GRID005_EVAL.md`)
| Tầm | Tuần tra 5% diện tích, ô 0,1° | **Ô 0,05°** | 0,05° chia đều trong ô | Khí hậu 0,05° |
|---:|---:|---:|---:|---:|
| 1 | 36,3% | **42,9%** | 40,2% | 33,4% |
| 7 | 32,7% | **38,9%** | 36,0% | 33,4% |
| 30 | 31,5% | **37,4%** | 34,7% | 33,4% |
| 90 | 30,8% | **36,7%** | 33,9% | 33,4% |

- Cùng số km² tuần tra, ô 0,05° bắt thêm khoảng 6 điểm phần trăm số ô cháy.
- Xác suất vẫn đúng: trung bình dự báo 0,50% so với thực tế 0,51%.
- Nếu bị hỏi vì sao PR-AUC ở 0,05° (0,073) thấp hơn ở 0,1° (0,172): tỉ lệ cháy giảm từ 1,77% xuống 0,51%. Hai con số không so trực tiếp được.

### 3c. Khi cháy thật xảy ra, dự báo trước 1 ngày có bắt được không? (`scripts/fire_capture_check.py`, test 2025 → 20/11/2026, 31.121 ô-ngày cháy)
| Loại đám cháy | Số ô-ngày | Ô đó được cảnh báo | Ô đó nằm trong top 5% | Có cảnh báo trong vùng 3×3 (~30 km) |
|---|---:|---:|---:|---:|
| **Lớn (≥ 5 điểm VIIRS)** | 1.036 | **61%** | **74%** | **71%** |
| Vừa (2–4 điểm) | 9.414 | 29% | 46% | 43% |
| Nhỏ (1 điểm) | 20.671 | 17% | 30% | 31% |
| **Đang cháy dở (đã cháy 1–2 ngày trước)** | 8.385 | **49%** | **67%** | **63%** |
| Cháy mới bùng | 22.736 | 12% | 25% | 26% |
| Tất cả | 31.121 | 22% | 37% | 36% |

- Mô hình bắt tốt **cháy lớn** và **cháy kéo dài**, là những vụ gây thiệt hại.
- Mô hình bắt kém **cháy nhỏ mới bùng**, phần lớn do người đốt (đốt nương, đốt thực bì). Thời tiết chỉ cho biết "điều kiện có cho phép cháy không", không biết ai sẽ châm lửa.
- Vì sao F1 chỉ 0,23 (chấm đúng từng ô, đúng từng ngày, mức khắt khe nhất):
  - Ngẫu nhiên chỉ được F1 khoảng 0,035.
  - Nới sai số ra vùng 3×3 thì F1 = 0,45 (độ chính xác 62%); có dự báo thời tiết thì F1 = 0,55 (độ chính xác 67%).
  - Một phần "báo nhầm" thật ra là cháy nhỏ, cháy dưới tán hoặc cháy giữa hai lượt bay mà vệ tinh không thấy.

### 3d. Vì sao bản cũ ghi F1 0,44–0,53 mà v4 chỉ 0,23? (`scripts/f1_explain.py`, `reports/v4/f1_explain.json`)
Con số 0,44 / 0,49 / 0,53 nằm trong `reports/all_models_evaluation_summary.json`, mục `04_weather_risk` (24h / 48h / 72h). Nó được chấm theo cách dễ hơn nhiều:

| | Bản cũ `04_weather_risk` | v4 (cách chấm chính thức) |
|---|---|---|
| Ô lưới | **0,25° (~27 km, 460 ô)** | 0,1° (~11 km, 2.793 ô): mỗi ô cũ ≈ 6 ô mới |
| Nhãn "48h", "72h" | **có cháy ở bất kỳ ngày nào** trong 2 / 3 ngày tới | đúng **một** ngày đích |
| Tỉ lệ ô-ngày có cháy | 6,8% (24h) | 1,76% |
| F1 của đoán ngẫu nhiên | ≈ 0,13 | ≈ 0,035 |

F1 phụ thuộc rất mạnh vào tỉ lệ dương, nên **không so được hai con số chấm theo hai cách khác nhau**. Để so công bằng, giữ nguyên mô hình v4 (`fire_core`, không dùng dự báo thời tiết), chỉ đổi cách chấm. Ngưỡng chọn trên val 2024, chấm trên test 2025 → 10/12/2026:

| Cách chấm | Tỉ lệ dương | Ngẫu nhiên | **F1 v4** | Precision | Recall | PR-AUC | Bản cũ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. Ô 0,1°, đúng 1 ngày (chính thức) | 1,76% | 0,035 | **0,229** | 0,249 | 0,213 | 0,170 | 0,279* |
| B. Ô 0,1°, có cháy trong 3 ngày tới | 4,55% | 0,087 | **0,341** | 0,328 | 0,355 | 0,298 | 0,338* |
| C. Ô 0,25°, đúng 1 ngày (≈ "24h" cũ) | 6,61% | 0,124 | **0,402** | 0,355 | 0,463 | 0,371 | 0,442 |
| D. Ô 0,25°, trong 3 ngày (≈ "72h" cũ) | 14,7% | 0,256 | **0,530** | 0,477 | 0,597 | 0,541 | 0,526 |

\* Bản v3 ở lưới 0,1° (`models/weather_risk/metrics_weather_010_prod.json`). Nó dùng nhãn riêng (tỉ lệ dương 1,34%, không cùng nhãn với v4). Khi chấm **cùng nhãn, cùng dòng** thì v3 được 0,163, v4.2 được 0,172 (mục 2).

**Kết luận:**
- Từ 0,46 xuống 0,23 không phải vì mô hình kém đi. Nguyên nhân là **bài thi khó hơn**: ô nhỏ hơn 6 lần, phải đúng từng ngày.
- Chấm v4 theo cách cũ thì được 0,40–0,53, ngang bản cũ. Bản cũ chỉ dự báo được 1–3 ngày. v4 còn phát bản tin 1–7 ngày hằng ngày, có xác suất hiệu chỉnh và bản đồ 1 km.
- Báo cáo giữ cách chấm khắt khe (A) làm số chính, vì đó là độ phân giải mà Kiểm lâm cần để đi tuần tra. Các cách B, C, D và vùng 3×3 (F1 0,45) được trình bày như "độ chính xác ở quy mô vùng".
- Chọn cách chấm nào cho báo cáo là quyết định trình bày, không thay đổi mô hình.

### 3e. So với hệ thống cảnh báo của Kiểm lâm (pcccr.vn) (`scripts/compare_kiemlam.py`, `reports/v4/compare_kiemlam.json`)
pcccr.vn là hệ thống của Cục Lâm nghiệp và Kiểm lâm. Hệ thống có 3 phần:
- cấp nguy cơ III/IV/V theo xã cho **ngày hôm nay**;
- điểm cháy vệ tinh theo từng lượt bay;
- thống kê.

Bản tin ngày 21/12/2026: cảnh báo 518 xã (268 xã cấp III, 250 xã cấp IV), ghi nhận 47 điểm cháy, trong đó 21 điểm trong rừng. Bản tin viết "nhiều ngày không mưa, khô hanh kéo dài", tức là chỉ số Nesterov. Danh sách tỉnh cấp IV của họ (Lâm Đồng, Đồng Nai, Gia Lai, TP.HCM, Đắk Lắk, Quảng Ngãi, Tây Ninh…) trùng với Nesterov tái lập trong hệ thống này.

Cách so công bằng: tái lập cấp Nesterov trên ô 0,1° có rừng, cùng ngày as-of với v4. Mỗi ngày v4 cảnh báo **đúng bằng số ô** Kiểm lâm cảnh báo, rồi đếm số ô-ngày cháy rừng VIIRS mỗi bên bắt được. Tập test 01/01/2025 → 10/12/2026, gồm 648 ngày và 31.838 ô-ngày cháy, dự báo cho ngày mai:

| Kiểm lâm cảnh báo | Số ô/ngày (diện tích) | Kiểm lâm bắt | **v4 cùng số ô bắt** | v4 bắt thêm | v4 bắt bằng Kiểm lâm chỉ cần |
|---|---:|---:|---:|---:|---:|
| ≥ cấp III | 750 (27%) | 54% | **81%** | 1,50× | 293 ô/ngày (**39%** diện tích của họ) |
| ≥ cấp IV | 480 (17%) | 40% | **68%** | 1,69× | 167 ô/ngày (35%) |
| cấp V | 279 (10%) | 29% | **52%** | 1,82× | 93 ô/ngày (33%) |

- **Precision:** cảnh báo cấp ≥ III của Kiểm lâm đúng **3,5%** (96,5% ô-ngày được cảnh báo không cháy). v4 ở ngưỡng F1 đúng **25%**, với khoảng 42 ô/ngày.
- **Theo mùa:** tháng 12, Kiểm lâm cảnh báo khoảng 940 ô/ngày với độ đúng 1,5%. Đây là lý do bản đồ của họ "đỏ cả miền Nam" trong khi thực tế mỗi ngày chỉ khoảng 30 ô cháy.
- **Điểm yếu đã biết của v4:** tháng 11–1, ngưỡng F1 gần như không bật (0,2–1 ô/ngày) dù vẫn có khoảng 26–30 ô cháy/ngày. Cách khắc phục là **danh sách tuần tra**: 1% số ô rủi ro nhất mỗi ngày (khoảng 28 ô), luôn được phát hành, hiển thị bằng viền đen trên bản đồ.
- **Điểm cháy vệ tinh:** v4 dùng cùng nguồn NASA FIRMS như pcccr (VIIRS S-NPP/NOAA-20/NOAA-21 và MODIS Terra/Aqua). Ngoài ra v4 còn ghi với mỗi điểm cháy "bản tin tối hôm trước đã dự báo ô đó ở mức nào".
- **Giới hạn:** đây là tái lập phương pháp của họ, không phải bản đồ cấp của chính pcccr (họ không công bố lịch sử). Đơn vị so sánh là ô 0,1°, không phải xã.

## 4. Những chỗ chưa thắng (chủ động nói trước)
1. **Trên 24 vụ cháy thật 2025–2026**, thứ hạng trung vị của Nesterov tốt hơn v4.2 ở tầm 1, 3, 7 ngày. v4.2 tốt hơn ở tầm 14, 30.
   - Nguyên nhân: v4 rất tốt với cháy rừng khộp Tây Nguyên, Tây Bắc (vệ tinh thấy rõ), nhưng kém với cháy nhỏ, ngắn ở miền Bắc mà vệ tinh ít ghi nhận.
   - 24 vụ là mẫu nhỏ, không đủ ý nghĩa thống kê mạnh.
2. Ở tầm 21–90 ngày, v4.2 chỉ hơn khí hậu cháy khoảng 0,006–0,014 PR-AUC. Đây là đúng bản chất vật lý (xem mục 3), nên sản phẩm chỉ phát 1–7 ngày.
3. Bản tin vận hành chạy từ 15/12/2026, đúng mùa ít cháy (1–4 ô cháy/ngày). Cần qua mùa khô 2–4/2027 mới đủ số liệu đánh giá vận hành.
4. Chưa so được với Copernicus GWIS: máy chủ EWDS từ chối yêu cầu tải.

## 5. Kịch bản demo (5–7 phút) — mỗi tab vừa một màn hình
1. **Tổng quan hôm nay:**
   - Chỉ bản đồ ngày dự báo: ô cảnh báo, ô tuần tra (viền đen), điểm cháy 24 giờ qua.
   - 4 chỉ số: cảnh báo, 7 ngày tới, điểm cháy rừng 24 giờ, số ô cấp ≥ III kiểu Kiểm lâm.
2. **Dự báo 7 ngày:**
   - Bấm lần lượt từng ngày.
   - Đổi lưới 0,1° ↔ 0,05°, bật điểm ảnh 1 km.
   - Bấm một dòng trong danh sách để bản đồ bay tới ô đó.
3. **Điểm cháy vệ tinh:**
   - Lọc "chỉ trong rừng".
   - Xem theo lượt bay, theo tỉnh, và biểu đồ "điểm cháy này đã được dự báo chưa".
4. **So với Kiểm lâm:** cùng diện tích thì v4 bắt nhiều cháy hơn 1,5–1,8 lần; chỉ cần 39% diện tích là bắt bằng. Đây là câu chốt của buổi bảo vệ.
5. **Che dữ liệu:** bấm ví dụ "14→15/03/26".
   - Hệ thống cắt mọi dữ liệu sau 14/03/2026 rồi dự báo.
   - Kết quả: 51 ô cháy thật; 29/159 cảnh báo đúng (bắt 57% số ô cháy); PR-AUC trong ngày 0,234 so với khí hậu 0,117.
   - Cùng ngày, cấp ≥ III của Kiểm lâm cảnh báo 1.051 ô và bắt 42 ô cháy; v4 cảnh báo cùng 1.051 ô bắt 48 ô.
6. **Kiểm chứng số liệu:** bắt cháy thật theo cỡ đám cháy, giải thích F1, PR-AUC so với Nesterov/FWI, kết quả vận hành thật.
7. **Xác minh đa nguồn:** nhập vị trí (và ảnh nếu có) → 6 nguồn độc lập → kết luận theo quy tắc ≥ 2 nguồn.
8. Modal dashboard: app `vnfire-v4-daily` có 3 lịch theo giờ VN (18:30 dự báo, 07:15 chấm điểm, 03:00 ERA5).

Dự phòng khi mất mạng: chạy API và web local với `data/v4/predictions/` đã đồng bộ (`python -X utf8 -m vnfire.ops.sync_local` trước buổi bảo vệ).
Lần đầu bấm "Nhận diện khói", API nạp mô hình mất khoảng 2 phút. Hãy bấm thử một lần trước giờ bảo vệ.

## 6. Câu hỏi dự kiến và trả lời ngắn
| Câu hỏi | Trả lời |
|---|---|
| Bản cũ F1 0,46, sao giờ 0,23? | Bản cũ chấm trên ô 0,25° (27 km) và nhãn "cháy trong 2–3 ngày tới" (tỉ lệ dương 6,8–15%). Chấm v4 đúng như vậy được F1 0,40 (1 ngày) và 0,53 (3 ngày), ngang bản cũ 0,44 và 0,53 (mục 3d). Mô hình không kém đi; bài thi khó hơn |
| Sao F1 chỉ khoảng 0,23? | F1 chấm đúng từng ô 11 km, đúng từng ngày, trên tỉ lệ cháy 1,76%: ngẫu nhiên chỉ được 0,035. Cho sai số vùng 3×3 thì F1 = 0,45–0,55. Cháy lớn: 61% được cảnh báo trước 1 ngày, 74% nằm trong top 5%. Phần không bắt được chủ yếu là cháy nhỏ mới bùng do người đốt (mục 3c). Đầu ra là xác suất đã hiệu chỉnh, giống "70% khả năng mưa", không phải lời khẳng định |
| Sao pcccr.vn cảnh báo cả trăm xã mà v4 ít ô thế? | Kiểm lâm dùng Nesterov (đếm số ngày không mưa). Mùa khô thì gần như cả vùng đều "khô", nên cấp ≥ III phủ khoảng 27% diện tích nhưng chỉ đúng 3,5%. v4 cảnh báo ít ô hơn nhưng đúng 25%. Nếu cảnh báo cùng số ô, v4 bắt nhiều cháy hơn 1,5–1,8 lần (mục 3e). Mùa ít cháy thì dùng danh sách tuần tra 1% |
| Sao chỉ dự báo 7 ngày? | Quá khoảng 7–10 ngày thì không còn dự báo thời tiết tin cậy, kỹ năng chỉ còn từ khí hậu cháy (hơn khí hậu khoảng 0,01 PR-AUC). Sản phẩm chỉ phát tầm có dự báo thời tiết số (Open-Meteo). Mô hình vẫn huấn luyện tới 90 ngày để nghiên cứu |
| Có rò rỉ dữ liệu không? | Chia theo thời gian; khí hậu chỉ tính trên năm train (có bản leave-one-year-out); unit test che dữ liệu; hindcast cắt vật lý dữ liệu sau as-of; điểm cháy đầu vào cắt lúc 17:00 VN |
| Mô hình có dự báo xa hơn 7 ngày không? | Có huấn luyện tới 90 ngày (xác suất có điều kiện từ khí hậu cháy, khô hạn, ENSO, lịch tập quán), nhưng quá 7–10 ngày chỉ hơn khí hậu rất ít nên không đưa vào sản phẩm |
| Vệ tinh S-NPP ngừng thì sao? | Đã phát hiện NASA dừng S-NPP từ 02/11/2026. Hệ thống tự chuyển sang NOAA-20 → NOAA-21 (tỉ lệ đếm 0,986); ngày không có vệ tinh nào được đánh dấu không hợp lệ, không bị đếm là "không cháy" |
| Vì sao thua Nesterov trên 24 vụ? | Xem mục 4.1. Trên 1,81 triệu ô-ngày thì v4 hơn Nesterov 3,5–5 lần PR-AUC; trên 24 vụ báo chí miền Bắc thì vệ tinh ít thấy nên mô hình học ít. Hướng khắc phục: nhãn từ báo cáo Kiểm lâm |
| Chi phí vận hành? | Modal: một lần chạy hằng ngày khoảng 7–10 phút CPU. Dữ liệu đầu vào đều miễn phí (ERA5, FIRMS, Open-Meteo) |
| Sao không dùng ô nhỏ hơn 0,1°? | Thời tiết ERA5-Land gốc là 0,1°. Ô nhỏ hơn chỉ thêm thông tin tĩnh, và phần đó đã có ở lớp 1 km. Đã đo trên dữ liệu thật (`reports/v4/GRID_RESOLUTION_CHECK.md`): ở 0,05° tỉ lệ cháy giảm 1,60% → 0,46%, nên PR-AUC giảm theo; nhưng cùng 5% diện tích tuần tra thì bắt được nhiều cháy hơn (34,6% → 39,6%) |
| Có dùng thương mại được không? | Đạt mức thử nghiệm có kiểm soát (pilot). Đã xử lý giấy phép dữ liệu, xác thực, cảnh báo lỗi, tái lập. Còn cần hợp đồng dữ liệu thời tiết, một mùa khô kiểm chứng và thẩm định với Kiểm lâm (`docs/v4/COMMERCIAL_READINESS.md`) |
| Mô hình cũ có bị bỏ không? | Không. Nhánh phát hiện (ảnh khói, điểm nóng, kênh A) được dùng trong tab "Xác minh đa nguồn" để xác nhận cháy **đang** xảy ra; v4 làm phần **dự báo trước** |

## 7. Tài liệu nộp kèm
- `docs/v4/MODEL_CARD_V4.md`: hồ sơ mô hình, đầy đủ số liệu và giới hạn.
- `docs/v4/DATA_SOURCES_AND_CITATIONS.md`: nguồn dữ liệu, pháp lý, phong tục tập quán.
- `docs/v4/RUNBOOK_V4.md`: lệnh vận hành, tái lập.
- `reports/v4/EVALUATION_V4.md`, `skill_vs_lead.png`, `PROVINCE_POLICY.md`, `events_backtest.csv`.
- `reports/02a_smoke_real_check.md`: kiểm chứng nhánh ảnh khói trên ảnh thật.
