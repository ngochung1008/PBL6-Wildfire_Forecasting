# MODEL CARD — VNFire v4 (dự báo cháy rừng Việt Nam theo ngày, tầm 1–90 ngày)

## 1. Mô hình làm gì
- **Đầu vào:** mọi thông tin có đến 17:00 (giờ VN) của ngày as-of *t₀*, cùng lịch văn hoá – thiên văn của ngày mục tiêu (biết trước chắc chắn). Từ v4.2, đầu vào gồm điểm cháy của mọi cảm biến VIIRS và MODIS (mục 4.0).
- **Đầu ra:** với mỗi ô lưới 0,1° (~11 km, 2.793 ô phủ toàn bộ đất liền Việt Nam) và mỗi ngày mục tiêu *T = t₀ + k* (k = 1…90):
  - P(có ít nhất một điểm cháy VIIRS trên lớp phủ rừng trong ô vào ngày *T*), đã hiệu chỉnh xác suất.
  - Cảnh báo theo ngưỡng F1 của từng tầm dự báo, và mức rủi ro 1–5.
  - P(mưa ≥ 1 mm) — mô hình phụ, dùng để chứng minh giới hạn dự báo thời tiết.
  - Với k ≤ 7: bản đồ điểm ảnh ~1 km (0,01°).
- **Các mô hình LightGBM:**
  - `fire_core`: không dùng dự báo thời tiết. Từ v4.1 gồm hai mô hình: `fire_core_s` cho lead ≤ 14 và `fire_core_l` cho lead > 14.
  - `fire_nwp` (k ≤ 7): thêm dự báo thời tiết của ngày mục tiêu. Khi huấn luyện có tiêm sai số dự báo thực nghiệm lấy từ lưu trữ Open-Meteo.
  - `rain_core`.

## 2. Dữ liệu và chia tập
| Tập | Ngày mục tiêu | Dùng để |
|---|---|---|
| Train | 01/03/2012 → 31/12/2023 | Học |
| Validation | 2024 | Early stopping, hiệu chỉnh isotonic, chọn ngưỡng F1 theo lead, ngưỡng của baseline |
| **Test** | 01/01/2025 → ngày có nhãn cuối cùng | **Chỉ dùng một lần để báo cáo** |

- Phân bố tự nhiên trên toàn lưới (không cắt mẫu âm) khi đánh giá.
- Các đại lượng khí hậu chỉ tính trên các năm train. Mẫu train dùng phiên bản bỏ-một-năm (leave-one-year-out) để nhãn của chính năm đó không rò vào đặc trưng.
- Nguồn dữ liệu chi tiết: [DATA_SOURCES_AND_CITATIONS.md](DATA_SOURCES_AND_CITATIONS.md).

## 3. Cam kết không rò rỉ ("che dữ liệu")
- Mọi đặc trưng trạng thái được đọc tại chỉ số *t₀*. Chỉ lịch và khí hậu (cố định) được đọc tại *T*.
- `python -m vnfire.eval.hindcast --as-of … --target …` mặc định **cắt vật lý** mọi mảng sau *t₀*.
- Unit test `test_no_future_information_in_features` khẳng định ma trận đặc trưng giống hệt nhau từng bit khi có hoặc không có dữ liệu tương lai.
- ENSO dùng tháng *t₀ − 2* (độ trễ công bố của NOAA).

## 4. Kết quả
Bảng đầy đủ: `reports/v4/EVALUATION_V4.md` và `evaluation_v4.json` (sinh tự động). Báo cáo các bản trước: `reports/v4_0`, `reports/v4_1`.

**Giao thức:**
- Test **01/01/2025 → 10/12/2026**, gồm mọi ô × mọi ngày, phân bố tự nhiên, 1,81 triệu ô-ngày mỗi lead.
- Tỉ lệ cháy **1,76%** ô-ngày.
- Mọi ngưỡng và mọi lựa chọn mô hình (của v4 và baseline) đều làm trên năm 2024, không bao giờ trên test.

### 4.0 Phiên bản đang phục vụ: v4.2 (16/12/2026, giờ VN)
| Mô hình | Phục vụ | Phiên bản | Lý do (PR-AUC trung bình trên val 2024) |
|---|---|---|---|
| `fire_core_s` | lead 1–14 khi không có NWP; lead 8–14 | **v4.2 mới** | 0,1739 so với 0,1711 của v4.1 (gộp với `fire_core_l`) |
| `fire_core_l` | lead 15–90 | **v4.2 mới** | như trên |
| `fire_nwp` | lead 1–7 khi có NWP | **v4.2 mới** | 0,2136 so với 0,2108 (bản v4.0 đang phục vụ ở v4.1) |
| `rain_core` | mọi lead | **giữ v4.0** | v4.2 kém hơn trên val (0,8753 so với 0,8777) |

Bản trước được lưu: v4.0 ở `models/v4_0`, v4.1 ở `models/v4_1` (và `models/v4_prev` trên Modal), v4.2 ở `models/v4_2`.

**Thay đổi của v4.2 so với v4.1: thêm đặc trưng điểm cháy từ mọi cảm biến.**
- Nhãn không đổi: vẫn là một cảm biến VIIRS mỗi ngày (S-NPP, thiếu thì NOAA-20, rồi NOAA-21), chỉ điểm trên rừng.
- Đặc trưng *đầu vào* mới lấy từ mọi cảm biến VIIRS (S-NPP + NOAA-20 + NOAA-21) và MODIS Terra/Aqua, trên mọi lớp phủ trừ điểm công nghiệp:
  - VIIRS mọi cảm biến: số điểm 1/7/30 ngày, lân cận 1 vòng 7 ngày, lân cận 2 vòng 30 ngày.
  - MODIS: số điểm 1/7/30 ngày, lân cận 1 vòng 7 ngày.
  - Có cháy bất kỳ trong 3 ngày qua, số ngày từ lần cháy gần nhất (mọi cảm biến).
  - Số cảm biến có dữ liệu (trung bình 7 ngày), để mô hình biết khi nào số đếm thấp vì thiếu vệ tinh.
  - Khí hậu cháy VIIRS mọi cảm biến của ngày mục tiêu (`T_clim_vall`).
- **Ngày đặc trưng kết thúc lúc 17:00 giờ VN** của ngày as-of: điểm cháy sau 17:00 tính sang ngày hôm sau, đúng với thời điểm phát hành bản tin (unit test `test_aux_features_cut_at_1700_vn`).
- Vận hành hằng ngày lấy MODIS NRT từ file công khai 7 ngày của FIRMS (khi chưa có secret `vnfire-firms`).
- Hai mô hình con của `fire_core` đều chọn cấu hình `regularised` theo val (v4.1: tầm ngắn chọn `base`).
- Trong 10 đặc trưng quan trọng nhất có `T_clim_vall` (cả hai mô hình) và `days_since_anyf` (mô hình tầm ngắn).

Thay đổi của v4.1 so với v4.0 (vẫn giữ trong v4.2):
1. Tách `fire_core` thành mô hình tầm ngắn (lead ≤ 14) và tầm xa (lead > 14), chọn cấu hình LightGBM theo val.
2. 8 đặc trưng dẫn xuất (độ lệch so với khí hậu, xu hướng mùa từ *t₀* tới *T*), chỉ dùng trạng thái tại *t₀* và khí hậu tính trên train.
3. Quy tắc chọn bản phát hành (`vnfire/models/release.py`): với từng mô hình, giữ bản tốt hơn trên val 2024.

### 4.1 Cháy rừng — PR-AUC trên test (cao hơn là tốt hơn)
| Lead | **v4.2 core** | v4.1 core | v4.0 core | v4.2 + NWP (sai số mô phỏng) | Nesterov P | FWI | Quán tính | Khí hậu | v3 cũ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0,170** | 0,160 | 0,149 | 0,207 | 0,043 | 0,058 | 0,129 | 0,102 | 0,163 |
| 2 | **0,147** | 0,139 | 0,133 | 0,183 | 0,040 | 0,052 | 0,108 | 0,102 | 0,146 |
| 3 | 0,134 | 0,127 | 0,125 | 0,171 | 0,038 | 0,047 | 0,096 | 0,102 | 0,134 |
| 7 | **0,123** | 0,119 | 0,116 | 0,153 | 0,035 | 0,042 | 0,084 | 0,102 | — |
| 14 | **0,121** | 0,115 | 0,115 | — | 0,033 | 0,038 | 0,072 | 0,102 | — |
| 21 | **0,116** | 0,112 | 0,113 | — | 0,032 | 0,035 | 0,068 | 0,102 | — |
| 30 | **0,115** | 0,110 | 0,110 | — | 0,032 | 0,033 | 0,048 | 0,102 | — |
| 60 | **0,114** | 0,110 | 0,108 | — | 0,029 | 0,030 | 0,038 | 0,102 | — |
| 90 | **0,108** | 0,107 | 0,101 | — | 0,021 | 0,022 | 0,033 | 0,102 | — |

(Cột v3 tính trên khoảng 96% ô-ngày mà v3 có dự báo. So sánh cùng dòng ở mục 4.3.)

**v4.2 so với v4.1 trên test (12 lead đánh giá, cùng tập dòng):**
- PR-AUC, F1, Recall@Top 5% và Brier skill đều tốt hơn ở **12/12 lead**.
- Mức tăng PR-AUC lớn nhất ở tầm ngắn (lead 1: 0,160 → 0,170), nhỏ nhất ở lead 90 (0,1068 → 0,1083).
- Lead 21, lead duy nhất v4.1 thua v4.0, nay vượt cả hai (0,1159).
- `fire_nwp` (sai số mô phỏng): tốt hơn bản cũ ở lead 1, 2, 3, 7; **kém một chút ở lead 5** (0,1626 so với 0,1629).

**F1** (ngưỡng chọn trên 2024):

| Lead | v4.2 core | v4.1 core | v4.2 + NWP | Nesterov | Khí hậu |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,230 | 0,222 | 0,273 | 0,084 | 0,184 |
| 7 | 0,196 | 0,191 | 0,222 | 0,074 | 0,184 |
| 30 | 0,191 | 0,187 | — | 0,073 | 0,184 |
| 90 | 0,188 | 0,187 | — | 0,046 | 0,184 |

Các chỉ số vận hành của v4.2 core:
- Recall@Top 5% ô/ngày: 0,363 ở lead 1 (v4.1: 0,352), còn 0,306 ở lead 90 (v4.1: 0,302).
- Brier skill so với khí hậu: dương ở mọi lead, từ 0,081 (lead 1) xuống 0,042 (lead 90).

### 4.2 So sánh trung thực với Nesterov P (phương pháp Cục Kiểm lâm)
- **Trên lưới ô-ngày (1,81 triệu mẫu/lead), v4.2 thắng Nesterov ở mọi lead 1–90.** PR-AUC cao gấp khoảng 3,5–5 lần. Nesterov là chỉ số khí tượng thuần, không biết vật liệu cháy, lịch sử cháy hay mùa vụ. Vì vậy nó còn thua cả baseline khí hậu.
- **Trên danh mục vụ cháy thật 2025–2026 (24 vụ, `events_backtest.json`), Nesterov vẫn thắng v4.2 ở thứ hạng trung vị lead 1, 3 và 7**, dù khoảng cách đã thu hẹp:

  | Che dữ liệu trước (ngày) | 1 | 3 | 7 | 14 | 30 |
  |---|---:|---:|---:|---:|---:|
  | Thứ hạng trung vị v4.2 (thấp hơn là tốt hơn) | 0,323 | 0,302 | 0,282 | **0,301** | **0,340** |
  | Thứ hạng trung vị v4.1 | 0,346 | 0,329 | 0,360 | 0,353 | 0,334 |
  | Thứ hạng trung vị v4.0 | 0,359 | 0,330 | 0,331 | 0,314 | 0,357 |
  | Thứ hạng trung vị Nesterov | **0,305** | **0,272** | **0,262** | 0,462 | 0,553 |
  | Tỉ lệ vụ nằm trong top 5% (v4.2 / Nesterov / khí hậu) | 33% / 13% / **38%** | 33% / 13% / **38%** | 33% / 13% / **38%** | 33% / 13% / **38%** | **38%** / 13% / **38%** |

  - v4.2 có thứ hạng trung vị tốt hơn v4.1 ở lead 1, 3, 7 và 14, kém một chút ở lead 30 (0,340 so với 0,334).
  - Số vụ vào top 5% gần như không đổi (8/24; lead 30 là 9/24, bằng khí hậu). **Khí hậu thuần vẫn tốt nhất hoặc ngang tốt nhất ở top 5%.**
  - **Chia theo nguồn tin** (từ v4.0, chưa đổi về bản chất):
    - Các vụ GFA vệ tinh (rừng khộp Tây Nguyên, Tây Bắc): v4 xếp hạng rất cao (0–0,6%), Nesterov 1–12%.
    - Các vụ báo chí miền Bắc tháng 4/2025 (Bắc Giang, Lạng Sơn, Vĩnh Phúc, Hà Nam, Quảng Ninh): v4 xếp hạng kém. Ở nhóm này Nesterov có lúc tốt hơn nhiều.
  - Lý do: nhãn huấn luyện là điểm cháy VIIRS trên rừng, tập trung ở Tây Nguyên và Tây Bắc. Các vụ cháy nhỏ, ngắn ở miền Bắc ít được vệ tinh ghi nhận, nên khí hậu cháy của các ô đó thấp. Thêm MODIS không giải quyết được điều này, vì MODIS còn thô hơn VIIRS.
  - Mẫu chỉ có 24 vụ nên chênh lệch không có ý nghĩa thống kê mạnh. Không được trình bày rằng v4 thắng tuyệt đối.
- Trên val 2024 (17 vụ), thứ hạng trung vị của v4.2 tốt hơn Nesterov ở mọi lead, nhưng **kém v4.1 ở lead 1, 3, 7** (ví dụ lead 1: 0,304 so với 0,268).

### 4.3 Những chỗ v4.2 chưa thắng (phải nói rõ với hội đồng)
1. **So với mô hình v3 cũ trên cùng tập dòng (v3 phủ khoảng 96% ô-ngày), v4.2 core nay đã vượt v3 ở cả lead 1–3, nhưng ở lead 2–3 chỉ hơn rất ít:**

   | Lead | v3 | **v4.2 core** | v4.1 core | v4.0 core | F1 v3 | F1 v4.2 |
   |---:|---:|---:|---:|---:|---:|---:|
   | 1 | 0,163 | **0,172** | 0,162 | 0,151 | 0,228 | **0,233** |
   | 2 | 0,146 | **0,149** | 0,141 | 0,135 | 0,198 | **0,219** |
   | 3 | 0,134 | **0,136** | 0,129 | 0,127 | 0,185 | **0,209** |

   - Trên toàn lưới (bảng 4.1), lead 3 của v4.2 core là 0,1340, **thấp hơn một chút** so với 0,1344 của v3 trên phần v3 phủ. Hai con số này không cùng tập dòng nên không so trực tiếp được. So cùng dòng thì v4.2 hơn.
   - Giả thuyết rò rỉ phía v3 đã được kiểm tra ở v4.1. Tập val của v3 (01/07/2024 → 30/06/2025) chồng lên nửa đầu năm 2025 của test. Nhưng chỉ tính phần sạch từ 01/07/2025, v3 vẫn hơn v4.0 core: 0,161 so với 0,150 ở lead 1. Vậy v3 thắng v4.0/v4.1 không phải do rò rỉ, và v4.2 thắng v3 là thắng thật.
2. **Backtest vụ cháy thật:** Nesterov vẫn có thứ hạng trung vị tốt hơn ở lead 1, 3, 7. Khí hậu vẫn ngang hoặc tốt hơn ở tỉ lệ top 5% (mục 4.2).
3. **Kỹ năng tầm xa phần lớn vẫn đến từ khí hậu cháy của ngày mục tiêu.** Ở lead 21–90, v4.2 chỉ hơn khí hậu khoảng 0,006–0,014 PR-AUC.
4. **`rain_core` train lại vẫn kém bản v4.0 trên val**, nên vẫn giữ v4.0. Mô hình mưa chưa được cải thiện.
5. **`fire_nwp` với dự báo thời tiết thật (16 ô, mục 4.6) kém bản cũ ở lead 2, 4 và 5**, dù tốt hơn trên val và trên toàn lưới với sai số mô phỏng.

### 4.4 Mô hình mưa (chứng minh giới hạn vật lý)
- P(mưa ≥ 1 mm) có Brier skill so với khí hậu là **+0,20 ở lead 1, +0,04 ở lead 2, và ≤ 0 từ lead 3 trở đi** (−0,003 đến −0,025).
- Không có NWP, trạng thái khí quyển tại as-of chỉ giúp được 1–2 ngày. Sau đó mô hình kém khí hậu một chút.

### 4.6 Kiểm chứng `fire_nwp` với dự báo thời tiết THẬT (16 ô mẫu, test 2025 → 05/12/2026, khoảng 217 ô-ngày cháy/lead)
| Lead | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PR-AUC v4.2 core | 0,171 | 0,134 | 0,117 | 0,112 | 0,106 | 0,110 | 0,111 |
| PR-AUC v4.2 + NWP thật | **0,221** | **0,186** | **0,169** | **0,163** | **0,171** | **0,172** | **0,156** |
| PR-AUC v4.1 core | 0,162 | 0,126 | 0,116 | 0,109 | 0,105 | 0,108 | 0,108 |
| PR-AUC v4.1 + NWP thật (`fire_nwp` v4.0) | 0,215 | 0,193 | 0,165 | 0,166 | 0,171 | 0,165 | 0,155 |

- Dự báo thời tiết thật cải thiện PR-AUC rõ ở cả 7 lead (v4.2: +0,05 đến +0,07).
- v4.2 core tốt hơn v4.1 core ở cả 7 lead trên 16 ô này.
- **`fire_nwp` v4.2 kém bản cũ ở lead 2 (0,186 so với 0,193) và lead 4 (0,163 so với 0,166), ngang ở lead 5**; tốt hơn ở lead 1, 3, 6, 7.
- Mẫu nhỏ (16 ô), nên chỉ dùng để xác nhận chiều hướng, không thay cho bảng toàn lưới ở 4.1.

### 4.7 Danh sách ưu tiên tuần tra theo 34 tỉnh (2025) — `reports/v4/PROVINCE_POLICY.md`
Mọi cách đều chọn **157 ô mỗi ngày** (khoảng 5,6% cả nước), test 2025 → 10/12/2026, mô hình `fire_core` v4.2:

| Lead | Toàn quốc (top-K) | **Lai: mỗi tỉnh ≥ 1 ô, còn lại theo thứ hạng toàn quốc** | 5% mỗi tỉnh | Nesterov, 5% mỗi tỉnh |
|---:|---|---|---|---|
| 1 | 39,0% · 7 tỉnh bỏ trắng | **36,9% · 0 tỉnh bỏ trắng** | 23,0% · 0 | 7,5% |
| 3 | 36,2% · 8 | **34,2% · 0** | 21,9% · 0 | 7,4% |
| 7 | 35,1% · 8 | **33,3% · 0** | 21,3% · 0 | 7,3% |
| 14 | 34,9% · 9 | **33,2% · 0** | 21,1% · 0 | 7,5% |
| 30 | 33,8% · 9 | **32,1% · 0** | 20,6% · 0 | 7,6% |

(Recall = tỉ lệ ô-ngày có cháy rừng nằm trong danh sách. "Tỉnh bỏ trắng" = tỉnh có cháy trong kỳ test mà danh sách không bắt được ô-ngày nào.)

- Bản tin hằng ngày dùng **cách lai** (`shortlist` trong `cells.parquet`), và cung cấp thêm danh sách riêng từng tỉnh (`top_province`, `rank_in_province`, API `/api/v4/province-topk`).
- Tên tỉnh theo 34 đơn vị sau ngày 01/07/2025 (NQ 202/2025/QH15), ánh xạ từ ranh giới GADM 63 tỉnh (`vnfire/admin2025.py`). Đợt sắp xếp này chỉ gộp nguyên tỉnh, nên ánh xạ là chính xác ở cấp tỉnh. Tên tỉnh cũ giữ ở `province_old`.
- **Backtest 24 vụ cháy thật, xếp hạng trong tỉnh:** tỉ lệ vụ nằm trong danh sách 5% của tỉnh ở lead 1 là v4 33%, **Nesterov 38%**, khí hậu 38%. Ở lead 3, thứ hạng trung vị trong tỉnh của Nesterov (12%) tốt hơn v4 (29%). Trên val 2024 (17 vụ) thì ngược lại: v4 24% so với Nesterov 12%. Như vậy, xét trong từng tỉnh, Nesterov **không thua** v4 trên các vụ cháy báo chí năm 2025–2026.

### 4.8 So sánh với chỉ số chính thức Copernicus CEMS / GWIS / EFFIS — **chưa chạy**
- Code: `vnfire/eval/gwis_compare.py` (stage `gwis`), so với FWI, FFDI McArthur, NFDRS ERC/BI, KBDI tính từ thời tiết thực đo (mức trần của dự báo GWIS 1–10 ngày), và với dự báo mùa GWIS (SEAS5) ở lead 14–90.
- Bị chặn: tài khoản Copernicus chưa đồng ý *Terms of use of the CEMS Early Warning Data Store*.

### 4.5 Hạ tỷ lệ 1 km (`reports/v4/downscale_1km.json`, test 2025 → 20/11/2026, 2.370 ô có cháy)
| Phương pháp | AUC trong ô | Tỉ lệ điểm cháy rơi vào 20% pixel xếp hạng cao nhất |
|---|---:|---:|
| **Mô hình 1 km** | **0,743** | **42,7%** |
| Chỉ lịch sử cháy | 0,703 | 40,2% |
| Độ che phủ cây | 0,490 | 17,5% |
| Phân bố đều | 0,5 | 20,0% |

Ngoài ra:
- `reports/v4/events_backtest.json`: thứ hạng của các vụ cháy có thật (báo chí, Global Fire Atlas) khi che dữ liệu 1/3/7/14/30 ngày trước.
- `data/v4/predictions/verification.csv`: thành tích vận hành thật, mỗi ngày tự chấm điểm.

### 4.9 Lưới 0,05° (~5,5 km) gộp từ lớp 1 km — `reports/v4/GRID005_EVAL.md` (21/12/2026)
- **Công thức:** P(ô 0,05°) = P(ô 0,1° của v4) × g(S).
  - S là tổng tỉ trọng 1 km của 25 pixel trong ô con.
  - g là hồi quy isotonic P(ô con cháy | ô cha cháy), fit trên val 2024 với lịch sử cháy 2012–2023.
  - Ngưỡng F1 cho từng tầm chọn trên val 2024. Mô hình thời tiết không train lại.
- **Kết quả test 01/01/2025 → 20/11/2026.** "Top 5% diện tích" = mỗi ngày chọn 5% số ô rủi ro nhất; cùng số km² tuần tra ở cả hai lưới.

  | Tầm | Top 5% diện tích, ô 0,1° | **Top 5%, ô 0,05° (v4 gộp 1 km)** | Top 5%, 0,05° chia đều | Top 5%, khí hậu 0,05° | PR-AUC 0,05° (v4 / chia đều / khí hậu) |
  |---:|---:|---:|---:|---:|---|
  | 1 | 36,3% | **42,9%** | 40,2% | 33,4% | 0,073 / 0,063 / 0,038 |
  | 7 | 32,7% | **38,9%** | 36,0% | 33,4% | 0,050 / 0,043 / 0,038 |
  | 30 | 31,5% | **37,4%** | 34,7% | 33,4% | 0,045 / 0,039 / 0,038 |
  | 90 | 30,8% | **36,7%** | 33,9% | 33,4% | 0,042 / 0,037 / 0,038 |

- Cùng diện tích tuần tra, ô 0,05° bắt thêm khoảng **6 điểm phần trăm** số ô cháy ở mọi tầm. Bản này thắng cả cách chia đều lẫn khí hậu.
- **Hiệu chỉnh xác suất đúng:** trung bình dự báo 0,50–0,52% so với tỉ lệ cháy thật 0,51%.
- PR-AUC ở 0,05° thấp hơn ở 0,1° vì cháy hiếm hơn khoảng 3,5 lần. Hai con số không so trực tiếp được.
- Vận hành: `cells_005.parquet` trong mỗi bản tin, API `/api/v4/forecast-005`, nút "Ô 0,05°" trên web.

## 5. Giới hạn (cần nói rõ với hội đồng)
1. **Giới hạn vật lý.** Thời tiết cụ thể chỉ dự báo được khoảng 10–15 ngày. Ở tầm 30–90 ngày, mô hình chỉ đưa ra *xác suất có điều kiện*: khí hậu của ngày mục tiêu, điều chỉnh theo độ hạn tích luỹ, ENSO và lịch tập quán. Đứng ở 31/07 không thể biết chắc 01/10 có mưa hay không. Mô hình `rain_core` (không dùng NWP) cho thấy kỹ năng về 0 ngay từ lead 3 (mục 4.4). Với NWP, giới hạn này kéo dài tới khoảng 10–15 ngày.
2. **Nhãn là "điểm cháy vệ tinh nhìn thấy", không phải mọi vụ cháy.**
   - VIIRS bỏ sót đám cháy nhỏ, cháy dưới tán và cháy khi có mây.
   - Hai lượt bay/ngày (~01:30 và ~13:30) không thấy cháy bắt đầu và tắt giữa hai lượt.
   - Có thể nhầm với đốt thực bì có kiểm soát gần mép rừng.
3. **Đổi cảm biến 2026.** S-NPP ngừng từ 02/11/2026, nên nhãn chuyển sang NOAA-20 (tỉ lệ đếm 0,986). Có thể có lệch nhỏ.
4. **Ngày tạm tính.** Các ngày chưa có ERA5 (~5–6 ngày gần nhất) dùng Open-Meteo đã hiệu chỉnh lệch, và được thay bằng ERA5 khi có.
5. **Độ phân giải 1 km** là *phân bổ* xác suất của ô 0,1° theo độ nhạy cảm tĩnh (lớp phủ, địa hình, khoảng cách tới đường/ruộng/dân cư), không phải mô hình thời tiết 1 km.
6. **Ranh giới tỉnh:** 34 đơn vị từ 01/07/2025, lấy từ ranh giới OpenStreetMap (ODbL), khớp 99,75% với cách ghép từ GADM 63 tỉnh cũ (7 ô sát ranh giới khác nhau). Tên tỉnh cũ (GADM, giấy phép phi thương mại) chỉ dùng cho thống kê nghiên cứu và bị bỏ khi `VNFIRE_COMMERCIAL=1`. Ranh giới cấp xã chưa có.
7. **Lưới 0,05°** cũng là phân bổ theo độ nhạy cảm tĩnh trong ô 0,1° (như lớp 1 km), không phải mô hình thời tiết 0,05°.

## 6. Sử dụng có trách nhiệm
- Đây là công cụ **hỗ trợ ưu tiên tuần tra**, không thay thế cấp dự báo chính thức của Kiểm lâm theo QĐ 127/2000 và NĐ 156/2018. Kết quả kèm cấp Nesterov tính theo đúng phương pháp chính thức để đối chiếu.
- Không dùng dữ liệu cá nhân. Dân số là raster WorldPop tổng hợp.
- Xác suất đã hiệu chỉnh: P = 5% nghĩa là khoảng 5/100 ô-ngày tương tự có điểm cháy. Tỉ lệ nền khoảng 1,8% ô-ngày trên tập test 2025–2026 (thay đổi mạnh theo mùa và vùng), nên P trên khoảng 5–10% đã là rủi ro cao.

## 7. Tái lập
[RUNBOOK_V4.md](RUNBOOK_V4.md). Seed 2026; mọi bước chạy được trên máy hoặc Modal với cùng code (`vnfire/`).
