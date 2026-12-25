# Lưới 0.1° — Rà soát lỗi của v5U, kiểm tra dữ liệu và đề xuất

*Ngày 2026-12-23.*

- **Mô hình rà soát:** v5U, bản đang dùng.
- **Dữ liệu chấm:** năm chấm thử 2023 (fold A) và 2024 (fold B), nhãn LU (VIIRS S-NPP ∪ NOAA-20, rừng + đất hoang).
- **Điểm vận hành:** cảnh báo tầng A theo ngưỡng F1 chọn trên năm tune, giống cách chạy thật.
- **Cách chạy:** chỉ đọc dữ liệu, trên CPU máy, không train lại.
- **Mã:** [34_g010_v5u_error_review.py](../ml_pipeline/06_grid010/34_g010_v5u_error_review.py). Kết quả: `data/05_multimodal_fusion/g010/g010_v5u_error_review.json`.

## Tóm tắt

1. **Báo giả gần như luôn ở cạnh đám cháy thật.** Ở 24h:
   - 73,5% báo giả có cháy ngay ô kề cùng ngày;
   - 11,7% ô đó cháy 1–3 ngày sau;
   - 8,5% ô vừa cháy trong 7 ngày trước rồi tắt;
   - chỉ **3,9%** là báo giả "thật", không có dấu hiệu cháy nào quanh đó (khoảng 3 ô/ngày trên 132 ô cảnh báo/ngày).

   Nếu chấm theo **cụm 3×3** (~30×30 km), độ chính xác là **~83%** và tỷ lệ bắt được là **~67%**, so với 37% / 49% khi chấm từng ô.
2. **Bỏ sót nhiều nhất là cháy tái phát:** ô từng cháy 4–30 ngày trước rồi cháy lại chiếm **52%** số ca bỏ sót ở 24h. 36% ca bỏ sót có cảnh báo ngay ô kề. Cháy mới hoàn toàn chỉ chiếm 10% ca bỏ sót.
3. **Nhãn yếu và ngẫu nhiên:**
   - 58% ô cháy chỉ có **một điểm** phát hiện;
   - 76% ô cháy chỉ **một trong hai** vệ tinh thấy, dù cả hai cùng bay qua;
   - 40–51% ô có cháy ở ngày t−1 và t+1 nhưng ngày t không được ghi nhận.

   Mô hình bắt rất tốt đám cháy lớn (≥4 điểm: 83%) nhưng kém với đám cháy một điểm (37%).
4. **Dữ liệu sạch, nhất quán:**
   - nhãn khớp 100% với điểm FIRMS;
   - hai vệ tinh cân bằng qua mọi năm;
   - nguồn nhiệt công nghiệp lọt vào nhãn chỉ 0,2%.

   Có ba vấn đề:
   - nhóm MODIS thực vật / nhiệt độ bề mặt bị **thiếu dữ liệu năm 2025**, mà mô hình gần như không dùng (0,9% đóng góp);
   - 15 đặc trưng có đóng góp bằng 0;
   - từ 2026-11-02 nhãn vận hành chỉ còn **một vệ tinh**.
5. **Vùng yếu nhất là Đông Nam Bộ** (chỉ bắt được 3%): cháy chủ yếu trong **rừng trồng** (cao su, điều). Bản đồ lớp phủ xếp đó là "cây", nhưng thực chất là đốt quản lý của con người.

**Đề xuất:**
- **Bỏ:** nhóm MODIS thực vật / nhiệt độ bề mặt, 15 đặc trưng không dùng, thử bỏ chỉ số ENSO.
- **Thêm, theo thứ tự ưu tiên:**
  1. NOAA-21 cho nhãn vận hành;
  2. mây lúc vệ tinh bay qua (cho nhãn và dự báo);
  3. bản đồ rừng trồng;
  4. Himawari-9, cần nghiên cứu khả thi trước.
- **Mô hình:** không cần sửa vì báo giả. Nên nhắm vào **cháy tái phát** bằng mô hình chuỗi thời gian 30 ngày (M2 trong kế hoạch v7, nâng ưu tiên) cộng đặc trưng "nhiên liệu còn lại". Nên báo cáo thêm chỉ số theo cụm 3×3.

## 1. Rà soát các điểm dự đoán sai hoặc bỏ sót

### 1.1 Tổng quan tại điểm vận hành (2023 + 2024)

| Cửa sổ | Ô cháy | Cảnh báo/ngày | Báo đúng (TP) | Báo giả (FP) | Bỏ sót (FN) | Chính xác | Bắt được | PR-AUC | Chính xác theo cụm 3×3 | Bắt được theo cụm 3×3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 24h | 73.896 | 132 | 35.906 | 60.343 | 37.990 | 0,373 | 0,486 | 0,408 | **~0,83** | **~0,67** |
| 72h | 170.245 | 291 | 100.561 | 107.535 | 69.684 | 0,483 | 0,591 | 0,566 | **~0,91** | **~0,78** |

Cách tính theo cụm 3×3:
- Một cảnh báo được tính đúng nếu có cháy trong ô đó hoặc ô kề, cùng cửa sổ.
- Một ô cháy được tính là bắt được nếu có cảnh báo ở ô đó hoặc ô kề.

### 1.2 Báo giả: vì sao?

Mỗi báo giả được xếp vào một nguyên nhân duy nhất, theo thứ tự ưu tiên trong bảng:

| Nguyên nhân | 24h | % | 72h | % |
|---|---|---|---|---|
| 1. Có cháy ở ô kề (3×3) trong cùng cửa sổ, tức lệch ~10 km | 44.337 | **73,5%** | 89.197 | **82,9%** |
| 2. Ô cháy muộn hơn 1–3 ngày | 7.066 | 11,7% | 5.003 | 4,7% |
| 3. Ô có lửa loại khác (nông nghiệp theo VIIRS, hoặc MODIS thấy) mà nhãn không tính | 434 | 0,7% | 985 | 0,9% |
| 4. Mây che ≥50% lúc vệ tinh qua (MODIS Aqua 13:30, ô 0,25°) | 1.023 | 1,7% | 4.095 | 3,8% |
| 5. Ô vừa cháy ≤7 ngày trước rồi tắt (đoán cháy tiếp nhưng đã tắt) | 5.128 | 8,5% | 3.920 | 3,6% |
| 6. **Báo giả thật**, không có dấu hiệu nào | **2.355** | **3,9%** | 4.335 | 4,0% |

Khi không bắt phải chọn một nguyên nhân duy nhất, ở 72h có **25%** báo giả rơi vào ngày nhiều mây. Đó là những ngày vệ tinh khó thấy lửa, nên một phần "báo giả" có thể là cháy thật bị mây che.

### 1.3 Bỏ sót: ở đâu?

Phân theo lịch sử cháy của ô tại ngày phát bản tin:

| Lịch sử cháy của ô | Ô cháy (24h) | Tỷ lệ bắt (24h) | PR-AUC (24h) | Ca bỏ sót 24h | % ca bỏ sót | Ca bỏ sót có cảnh báo ở ô kề |
|---|---|---|---|---|---|---|
| Đang cháy (≤3 ngày) | 34.033 | 0,76 | 0,58 | 8.036 | 21% | 45% |
| **Tái phát (4–30 ngày)** | 28.671 | **0,32** | 0,26 | **19.578** | **52%** | 38% |
| Ô kề đang cháy (7 ngày) | 7.292 | 0,10 | 0,12 | 6.599 | 17% | 36% |
| Cháy mới (3×3 sạch 7 ngày) | 3.900 | 0,03 | 0,06 | 3.777 | 10% | 11% |

- Tổng cộng 36% ca bỏ sót ở 24h có cảnh báo ngay ô kề; con số này ở 72h là 47%.
- 37% ca bỏ sót có điểm ≥50% ngưỡng, tức chỉ hơi dưới ngưỡng. 14% ở dưới 10% ngưỡng, gần như mô hình không có tín hiệu gì.

### 1.4 Đám cháy nào bị bỏ sót (độ mạnh của nhãn, 24h)

| Nhóm | % số ô cháy | Tỷ lệ bắt |
|---|---|---|
| 1 điểm phát hiện | **57,6%** | 0,37 |
| 2–3 điểm | 30,4% | 0,56 |
| ≥4 điểm | 12,0% | **0,83** |
| FRP < 5 MW | 46,6% | 0,41 |
| FRP 5–15 MW | 41,6% | 0,53 |
| FRP 15–50 MW | 10,4% | 0,63 |
| FRP ≥ 50 MW | 1,4% | 0,73 |
| Chỉ 1 trong 2 vệ tinh thấy | **75,6%** | 0,42 |
| Cả 2 vệ tinh thấy | 23,2% | **0,70** |

Phần lớn ô cháy là đám cháy nhỏ, ngắn, chỉ một lần quét bắt được. Hai vệ tinh bay cách nhau khoảng 50 phút mà vẫn chỉ 1/4 số ô được cả hai thấy. Đây là nhiễu ngẫu nhiên của chính nhãn, không mô hình nào đoán được.

### 1.5 Theo vùng, mùa, lớp phủ và thời tiết ngày đích (24h)

| Vùng | % ô cháy | PR-AUC | Bắt được | Chính xác |
|---|---|---|---|---|
| Tây Bắc | 20,2% | **0,61** | 0,73 | 0,45 |
| Tây Nguyên | 25,9% | 0,48 | 0,61 | 0,41 |
| Nam Trung Bộ | 18,9% | 0,31 | 0,41 | 0,32 |
| Bắc Trung Bộ | 13,0% | 0,30 | 0,37 | 0,32 |
| Đông Bắc | 12,8% | 0,28 | 0,37 | 0,30 |
| ĐBSCL | 3,1% | 0,17 | 0,20 | 0,24 |
| **Đông Nam Bộ** | 5,5% | **0,11** | **0,03** | 0,23 |
| ĐB sông Hồng | 0,5% | 0,07 | 0,07 | 0,23 |

Đông Nam Bộ yếu vì cháy ở đây là lửa đốt trong rừng trồng:
- 71% điểm cháy nằm ở pixel có độ che phủ cây năm 2000 dưới 30%, nhưng bản đồ WorldCover hiện tại xếp 80% số đó là "cây". Đó là cao su, điều, keo trồng sau 2000, ở các tỉnh Bình Phước, Đồng Nai, Tây Ninh.
- 28% điểm cháy là ban đêm, trong khi Tây Bắc là 16%.
- Đã kiểm tra khả năng nhiễm nguồn nhiệt công nghiệp: pixel cháy lặp lại nhiều ngày, nhiều tháng chỉ chiếm 0,2%. Vậy không phải lỗi lọc công nghiệp.

Theo mùa, lớp phủ và thời tiết:
- **Mùa khô (tháng 2–4)** chiếm 59% số ô cháy, PR-AUC 0,49–0,51. **Mùa mưa (tháng 6–10)** chỉ chiếm ~16%, PR-AUC 0,12–0,23.
- **Ô có rừng < 10%:** PR-AUC 0,21. Ô có rừng 30–60%: 0,47.
- **Ngày đích nhiều mây** (trời quang < 25%): tỷ lệ cháy nền chỉ 1,1%, so với 4,75% khi trời quang ≥ 75%. PR-AUC tương ứng 0,30 và 0,42. **Ngày đích mưa ≥ 5 mm:** tỷ lệ nền 0,7%, PR-AUC 0,14.
- **Ngày chỉ có 1 vệ tinh:** tỷ lệ nền 0,8% (bình thường 3,8%), PR-AUC 0,25.

## 2. Kiểm tra dữ liệu và mô hình

### 2.1 Nhãn qua các năm

| Năm | Ngày hợp lệ | Ngày có 2 vệ tinh | Ô cháy/ngày | Tỷ lệ cả 2 vệ tinh thấy | Tỷ lệ nhấp nháy |
|---|---|---|---|---|---|
| 2012–2016 | 340–363 | 0 | 74–92 | — | 0,38–0,44 |
| 2017 | 358 | 0 | 48 (năm ít cháy) | — | 0,49 |
| 2018 | 362 | 268 | 80 | 0,14 | 0,46 |
| 2019–2021 | 355–365 | 351–359 | 97–115 | 0,22–0,26 | 0,40–0,45 |
| 2022 | 363 | 336 | 79 | 0,20 | 0,51 |
| 2023 | 365 | 351 | 102 | 0,23 | 0,45 |
| 2024 | 362 | 337 | 101 | 0,24 | 0,47 |
| 2025 | 357 | 350 | 79 | 0,25 | 0,51 |
| 2026 | 291 (thiếu nhãn 53 ngày) | 239 | 97 | 0,25 | 0,47 |

Kết luận về nhãn:
- **Nhãn khớp 100%** với điểm FIRMS: 73.896 / 73.896 ô cháy năm 2023–2024.
- **Hai vệ tinh cân bằng** mọi năm: số điểm S-NPP / NOAA-20 lệch ≤ 4%. Không có dấu hiệu vệ tinh xuống cấp.
- **Mức nhiễu nhãn ổn định:** tỷ lệ nhấp nháy 0,40–0,51 qua các năm.
- **Rủi ro vận hành:** S-NPP ngừng từ 2026-11-02, nên nhãn vận hành chỉ còn NOAA-20. Theo kết quả trên, ngày chỉ có 1 vệ tinh có tỷ lệ cháy nền thấp hơn nhiều. Nếu không bổ sung NOAA-21, mô hình (học với 2 vệ tinh) sẽ có vẻ "báo thừa" khi đối chiếu với nhãn mới.

### 2.2 Độ trôi của đặc trưng

Lấy 2013–2022 làm mốc, so với 2023/2024/2025/2026 cho 123 mảng đầu vào. Chỉ số PSI > 0,25 coi là trôi mạnh.

| Đặc trưng | Hiện tượng | Đánh giá |
|---|---|---|
| `oni_asof`, `oni_trend3m` (ENSO) | PSI 1,7–4,9 | Bản chất là chỉ số theo năm (El Niño / La Niña), nên mỗi năm một khác. Đóng góp nhỏ (không nằm trong top 30), nhưng có rủi ro mô hình "nhớ năm". **Thử bỏ.** |
| `region_ff_rate_365d`, `n_viirs` | PSI 0,6–2,4 | Do chuyển từ 1 sang 2 vệ tinh năm 2018. Đã được xử lý bởi U-cond (biết số vệ tinh) và U-2018 (chỉ học từ 2018). Giữ nguyên. |
| `vi_age`, `lst_age`, `ndvi/ndmi_chg32` (MODIS) | **2025**: tuổi dữ liệu tăng mạnh (SMD +5,6 đến +11,6), PSI 0,4–0,8 | **Thiếu dữ liệu MODIS năm 2025**; số đo mây MODIS cũng chỉ phủ 61% năm 2025. Mô hình gần như không dùng nhóm này, nên **bỏ**. |
| `ndmi_anom`, `lst_anom` | 2026: PSI 0,43–0,52 | Có thể do Terra/Aqua sắp dừng hoạt động. Cùng nhóm cần bỏ. |
| Thời tiết, FWI, mưa | PSI < 0,35 | Bình thường, chỉ dao động theo năm. |
| `ep_gap_med`, `ep_ratio`, `upcos_ff_7d` | NaN 18–28% | Là NaN có chủ ý (ô chưa từng có đợt cháy); LightGBM xử lý được. |

### 2.3 Mô hình dùng gì? (đóng góp gain trung bình của 6 mô hình LightGBM F5)

| Nhóm đặc trưng | Đóng góp |
|---|---|
| Lịch sử cháy (ff_*, khoảng cách tới lửa, đợt cháy…) | **41,7%** |
| Dự báo thời tiết ngày đích (chủ yếu **bức xạ mặt trời** `nwp_srad_*`) | **22,1%** |
| Lịch + khí hậu học cháy | 18,9% |
| Thời tiết hiện tại + FWI | 8,3% |
| Vùng | 5,5% |
| Tĩnh (rừng, dân số, đường, địa hình) | 3,4% |
| MODIS thực vật / nhiệt độ bề mặt | 0,9% |
| Độ ẩm đất | 0,5% |
| Hướng gió | 0,2% |

- **20 đặc trưng hàng đầu chiếm 66%** đóng góp.
- **Bức xạ dự báo ngày đích là đặc trưng thời tiết mạnh nhất.** Trời nắng vừa làm người ta đốt nhiều hơn, vừa giúp vệ tinh nhìn thấy lửa. Tức là mô hình đang đoán cả "vệ tinh có thấy được không", khớp với mục 1.5: trời nhiều mây thì tỷ lệ cháy nền giảm ~4 lần.
- **15 đặc trưng có đóng góp bằng 0:** `T_holiday_bridge`, `s_road_dist_km`, `nb1_modis_7d`, `nb2_agro_7d`, `nb2_ff_7d`, `nb_below_ff_3d`, `nwp_dry_run_end`, `vi_age`, `lst_age`, `nb1_wild_30d`, `wild_7d`, `dry_days`, `T_ram_thang_bay_window`, `ep_len_last`, `lead_days`.

## 3. Nên tải thêm hay bỏ bớt dữ liệu gì?

### 3.1 Bỏ bớt

Rủi ro thấp. Kiểm chứng bằng cách train lại 2 thành phần LightGBM trên fold A/B: khoảng 1 giờ CPU, không tốn Modal.

| Bỏ | Lý do | Kỳ vọng |
|---|---|---|
| Nhóm MODIS thực vật / nhiệt độ bề mặt (ndvi, evi, ndmi, lst, *_anom, *_chg32, vi_age, lst_age; cả kênh tương ứng trong U-Net) | Đóng góp 0,9%; thiếu dữ liệu 2025; Terra/Aqua sắp dừng hoạt động nên vận hành sẽ bị đứt | PR thay đổi ≈ 0; luồng vận hành bớt một nguồn dữ liệu dễ hỏng |
| 15 đặc trưng có đóng góp bằng 0 | Không dùng | ≈ 0; mô hình gọn hơn |
| ENSO (`oni_asof`, `oni_trend3m`), thử bỏ | Trôi mạnh theo năm, rủi ro "nhớ năm" | Có thể ≈ 0; nếu PR giảm thì giữ lại |
| Đặc trưng điểm cháy MODIS (modis_*) — **chuẩn bị thay** | Terra/Aqua sắp dừng hoạt động | Cần thay bằng đặc trưng chỉ dùng VIIRS trước khi MODIS ngừng |

Tiêu chí chấp nhận: PR-AUC giảm không quá 0,002 ở cả hai fold và cả 3 cửa sổ.

### 3.2 Tải thêm (xếp theo lợi ích / chi phí)

| Ưu tiên | Dữ liệu | Giải quyết lỗi nào | Nguồn và chi phí |
|---|---|---|---|
| 1 | **NOAA-21 cho nhãn vận hành và kiểm chứng từ 2026-11-03** | Nhãn vận hành rơi về 1 vệ tinh làm sai lệch việc đối chiếu kết quả | Đã tải sẵn (`firms_nrt_points_with_noaa21.parquet`); chỉ cần bật `G010_USE_N21=1` cho các ngày sau khi S-NPP ngừng. Theo quyết định trước của anh, chỉ áp dụng cho vận hành, **không** dùng để train lại. |
| 2 | **Mây lúc vệ tinh qua**, ở 0.1°, 2012–2026 (MOD14A1/MYD14A1 hoặc mặt nạ mây VIIRS) và **dự báo mây 13:30** (ERA5 tcc hằng giờ + sai số dự báo; Open-Meteo khi vận hành) | (a) Nhãn: ô-ngày nhiều mây coi là "không biết" thay vì "không cháy", vì ở đó tỷ lệ nền thấp 4 lần và 25% báo giả 72h rơi vào ngày nhiều mây. (b) Dự báo: thay hoặc bổ sung cho bức xạ, vốn đang là đặc trưng thời tiết mạnh nhất. | Planetary Computer: đã có script cho lưới 0.25° từ 2022, chỉ cần mở rộng. Chạy trên Modal CPU, khoảng $0,2–0,5. ERA5 qua CDS: miễn phí, khoá đã có. |
| 3 | **Bản đồ rừng trồng** (WRI Spatial Database of Planted Trees v2, hoặc bản đồ cao su / điều Đông Nam Á) | Đông Nam Bộ bắt được 3%: lửa trong rừng trồng là đốt quản lý, khác cháy rừng tự nhiên | Raster tĩnh một lần. **Cần anh quyết định:** loại cháy rừng trồng khỏi nhãn, hay chỉ thêm làm đặc trưng. |
| 4 | **Diện tích đã cháy MCD64A1** ở 0.1°, 2012–2026, làm đặc trưng "nhiên liệu còn lại" của ô | Cháy tái phát, 52% ca bỏ sót: ô đã cháy hết hay còn nhiên liệu | Planetary Computer: đã có script cho lưới 0.25°; Modal CPU, rẻ |
| 5 | **Himawari-9**, điểm cháy địa tĩnh 10 phút/lần (JAXA P-Tree), **cần nghiên cứu khả thi trước** | Cháy mới và tái phát: thấy lửa sau lượt quét 13:30 tới chiều tối ngày t0, nên trạng thái lúc phát bản tin mới hơn; lấp chỗ mây hoặc vệ tinh bỏ sót | Cần đăng ký JAXA (miễn phí); dữ liệu lớn, có từ 2015. Khảo sát trước: độ phủ, độ trễ, chất lượng ở Việt Nam. |

**Không nên tải thêm:**
- **Gió**: đóng góp 0,2%; dự báo gió đã thử và bị loại.
- **Dữ liệu tĩnh dân số / đường**: đã đủ; nhóm tĩnh chỉ đóng góp 3,4%.
- **Lớp MODIS mới**: vệ tinh sắp dừng hoạt động.

## 4. Mô hình có cần chỉnh gì?

1. **Không cần chỉnh vì báo giả.** ~94% báo giả nằm ngay cạnh, ngay trước hoặc ngay sau một đám cháy thật; thêm ~2% rơi vào ngày nhiều mây. Đó là lỗi lệch vị trí 10 km hoặc lệch 1–3 ngày, không phải mô hình "tưởng tượng". Nên **bổ sung chỉ số theo cụm 3×3** vào báo cáo (24h: chính xác ~83%, bắt được ~67%) và hiển thị cảnh báo theo cụm cho đội tuần tra.
2. **Nhắm vào cháy tái phát** (52% ca bỏ sót, PR 0,26):
   - Mô hình chuỗi thời gian (**M2 trong kế hoạch v7, nâng lên ưu tiên số 1**) với **cửa sổ 30 ngày** thay vì 14, để thấy chu kỳ "cháy → tắt → cháy lại".
   - Thêm đặc trưng nhiên liệu còn lại (MCD64A1, mục 3.2).
3. **Nhãn có tính đến mây:** khi có dữ liệu mây (mục 3.2), không phạt mô hình ở ô-ngày nhiều mây, tức là bỏ khỏi loss. Lưu ý: ở lưới 0.25° trước đây, việc giảm trọng số nhãn yếu (thử nghiệm E3) không giúp. Cách này khác ở chỗ dùng thông tin mây thật, nhưng vẫn phải kiểm chứng.
4. **Vận hành sau khi S-NPP ngừng:** bật NOAA-21 cho nhãn kiểm chứng, hoặc cho U-cond biết chỉ còn 1 vệ tinh (`nsens_plan` = 1). Thành phần U-2018 luôn giả định 2 vệ tinh.
5. **Đông Nam Bộ:** ngưỡng chung toàn quốc làm vùng này gần như không có cảnh báo (bắt được 3%). Ngưỡng riêng theo vùng đã thử ở v3 và bị loại vì giảm độ chính xác tổng. Nếu kiểm lâm Đông Nam Bộ cần có cảnh báo, có thể thêm một **quota tối thiểu** cho vùng như một chính sách. Đây là quyết định vận hành, không phải sửa mô hình.
6. **Ngưỡng:** 37% ca bỏ sót ở trên 50% ngưỡng. Nếu ưu tiên bắt được nhiều hơn chấp nhận báo giả, có thể chuyển từ ngưỡng F1 sang F2. Đây là lựa chọn vận hành.
7. **Điều chỉnh kế hoạch v7:**
   - M2 (chuỗi 30 ngày) đi trước, rồi M1, rồi M3.
   - **M4 (Wind-DCN) hạ ưu tiên**, vì hướng gió chỉ đóng góp 0,2% và cháy lan sang ô kề chỉ chiếm 17% ca bỏ sót.

## 5. Bước tiếp theo đề xuất (cần anh duyệt)

| Bước | Việc | Chạy ở đâu | Chi phí |
|---|---|---|---|
| a | Bỏ MODIS thực vật / nhiệt độ bề mặt + 15 đặc trưng không dùng (+ thử ENSO), train lại LightGBM trên fold A/B, so với v5U | CPU máy, ~1–1,5 giờ | $0 |
| b | Bật NOAA-21 cho nhãn vận hành / kiểm chứng sau 2026-11-02 | CPU máy | $0 |
| c | Tải mây MOD14A1/MYD14A1 ở 0.1° 2012–2026 + MCD64A1 ở 0.1° | Modal CPU | ~$0,3–0,6 |
| d | Kế hoạch v7: M2 với cửa sổ 30 ngày trước | Modal T4 | theo kế hoạch v7 |
| e | Khảo sát khả thi Himawari-9 (chỉ đọc tài liệu, thử tải 1 ngày) | CPU máy | $0 |
