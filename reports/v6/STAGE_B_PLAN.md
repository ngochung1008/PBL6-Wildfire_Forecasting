# Chặng B (v6): chẩn đoán dữ liệu ≤ 2024 và thiết kế thí nghiệm (22/12/2026, $0 Modal)

Chạy `scripts/v6_diagnosis_val.py` ở máy, mất 348 giây. Script chỉ đọc mô hình v5.0 (`models/v4`) và v4.2 (`models/v4_2`).
Bảng số tự sinh: `reports/v6/DIAGNOSIS_TABLES.md` và `reports/v6/diagnosis_val2024.json`.
Cache dự báo: `data/v4/diag/val_lead1_2024_v6.parquet`.

**Giao thức.**
- val 2024, lead 1, đủ 2.793 ô × 366 ngày (19.877 ô-ngày có cháy).
- Mô hình chỉ học dữ liệu ≤ 2023; năm 2024 chỉ dùng để dừng sớm và đặt ngưỡng, nên đây là đánh giá ngoài mẫu train.
- "Top k% diện tích" = k% số ô có điểm cao nhất cả nước trong từng ngày.
- `fire_nwp` dùng thời tiết dự báo = ERA5 thật + sai số Open-Meteo 2024 bốc mẫu ngẫu nhiên (seed 99, giống `evaluate.py`).
- Bản oracle dùng sai số dự báo = 0.

## 1. Kiểm toán nguồn gốc nhãn báo chí
| split | file 50 vụ (200 OK) | catalog, bài thật (200) | catalog, link lỗi/chưa kiểm chứng | Google News | tổng |
|---|---|---|---|---|---|
| train ≤ 2023 | 18 | 3 | 3 | 4 | 28 |
| val 2024 | 7 | 6 | 3 | 0 | 16 |
| test 2025+ | 11 | 7 | 3 | 0 | 21 |

- **Ứng viên nhãn train còn 13**: 10 vụ từ file 50 vụ và 3 vụ catalog có bài thật (Diễn Lợi 2020, Hương Thủy 2021, Thượng Tân Lộc 2023).
- 3 vụ bị loại vì link chưa kiểm chứng (chỉ giữ để báo cáo riêng):
  - `WEB_2016_EL_NINO_TAY_NGUYEN` (404);
  - `EV_2019_THANH_VINH` (429);
  - `EV_2020_MONG_GA` (lỗi mạng).
- Catalog có link 200 đều dẫn tới bài thật, trừ `EV_2024_PHU_QUOC`: link trỏ tới bài phòng cháy chung chung.
  `title_match` thấp chỉ vì catalog lưu tên vụ, không lưu tiêu đề bài.
- **Vì sao vệ tinh bỏ sót 50% vụ test (10/20)**, so với 35% ở train và 25% ở val. Nguyên nhân nằm ở thành phần bộ vụ, không phải ở mô hình:
  - 5/10 vụ bỏ sót là dòng catalog lấy từ **cùng một bài tổng hợp** "Miền Bắc liên tiếp xảy ra cháy rừng" (SGGP 4/2025).
    Tọa độ của chúng là ước lượng, và `EV_2025_LANG_SON_MUA` (5.700 ha) là **số cộng dồn cả mùa**, không phải một vụ trong một ngày.
  - 11/21 vụ test không có diện tích (thường là vụ nhỏ).
  - 8/10 vụ bỏ sót ở miền Bắc: mùa xuân 2025 (cháy dưới tán, nhiều mây/mù) và mùa hè 2026 ở Bắc Trung Bộ (vụ nhỏ, ví dụ 3,6 ha).
  - 2 vụ 2026 geocode qua tên xã mới (sai số lớn hơn).

  Đây chỉ là đọc kiểm tra; không dùng test để chọn đặc trưng hay ngưỡng.

## 2. val 2024, ô 0,1°, lead 1 (v5.0 `fire_nwp` là bản đang phục vụ)
| mô hình / nhóm | n | top 1% | top 2% | top 5% | top 10% | top 20% | top-% để bắt 50% | để bắt 80% | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| v5.0, tất cả | 19.877 | 11,7% | 20,1% | 37,1% | 54,8% | 73,7% | 8,5 | 25,6 | 0,2374 |
| v5.0, cháy mới bùng | 14.162 | 5,5% | 11,2% | 25,4% | 43,5% | 65,6% | 12,4 | 31,9 | |
| v5.0, cháy tiếp diễn | 5.715 | 27,1% | 42,1% | 66,3% | 82,8% | 93,9% | 2,7 | 8,8 | |
| v5.0 oracle (NWP hoàn hảo), tất cả | | 11,9% | 20,5% | 37,9% | 55,5% | 74,1% | 8,2 | 25,0 | 0,2436 |
| v4.2, tất cả | | 11,8% | 20,4% | **37,8%** | 54,9% | 73,8% | 8,2 | 25,4 | **0,2397** |
| v4.2, cháy mới bùng | | 5,5% | 11,6% | **26,4%** | 43,7% | 65,7% | 12,4 | 31,6 | |
| khí hậu cháy (`T_clim_ff`), tất cả | | 9,2% | 16,2% | 31,0% | 47,3% | 65,8% | 11,2 | 34,0 | 0,1613 |
| FWI, tất cả | | 3,0% | 5,9% | 13,1% | 22,8% | 37,7% | 30,4 | 59,5 | 0,0618 |

**Trên val 2024, v5.0 hơi kém v4.2 về tổng thể** (top 5%: 37,1% so với 37,8%; PR-AUC 0,2374 so với 0,2397).

**Theo vùng** (top 5%, v5.0 so với v4.2; trong ngoặc là top-% cần khoanh để bắt 50% của v5.0):
| vùng | n | v5.0 | v4.2 | chênh | cháy mới bùng v5.0 / v4.2 |
|---|---|---|---|---|---|
| Tây Bắc | 3.819 | 49,5% (5,1) | 52,1% | −2,6 | 30,9 / 34,3 |
| Đông Bắc | 2.371 | 24,6% (13,7) | 21,9% | +2,7 | 18,7 / 17,0 |
| ĐB sông Hồng | 74 | 18,9% (15,3) | 5,4% | +13,5 | 16,7 / 4,2 |
| Bắc Trung Bộ | 2.667 | 29,0% (11,4) | 25,0% | +4,0 | 23,4 / 20,0 |
| Nam Trung Bộ | 3.990 | 43,1% (6,6) | 46,8% | −3,8 | 35,3 / 39,6 |
| **Tây Nguyên** | 5.335 | **42,0%** (6,9) | **45,4%** | **−3,4** | 25,9 / 29,8 |
| Đông Nam Bộ | 978 | 5,9% (22,7) | 3,2% | +2,7 | 4,7 / 2,4 |
| ĐBSCL | 643 | 16,2% (16,5) | 2,8% | +13,4 | 11,9 / 1,5 |

Trọng số vùng của v5 đã **chuyển hạng từ các vùng cháy nhiều** (Tây Nguyên, Nam Trung Bộ, Tây Bắc) **sang miền Bắc và miền Nam ít cháy**.

**Lớp 0,05°** (`grid005`; g được khớp trên chính vụ cháy 2024 nên kết quả lạc quan nhẹ):
| | top 1% | top 2% | top 5% | top 10% | top 20% | để bắt 50% | để bắt 80% |
|---|---|---|---|---|---|---|---|
| v5.0, tất cả | 15,7% | 26,0% | 43,6% | 60,8% | 78,5% | 6,6 | 21,3 |
| v5.0, cháy mới bùng | 7,9% | 15,3% | 30,8% | 49,1% | 70,7% | 10,3 | 27,5 |
| v4.2, tất cả | 16,0% | 26,3% | 44,4% | 61,0% | 78,2% | 6,4 | 21,5 |

Theo vùng (v5.0, top 5%): Tây Bắc 54,5%; Tây Nguyên 49,8%; Nam Trung Bộ 49,6%; Bắc Trung Bộ 34,6%; Đông Bắc 30,3%; ĐB sông Hồng 28,4%; ĐBSCL 20,1%; Đông Nam Bộ 6,8%.

## 3. Phân loại ô-ngày cháy bị trượt (ngoài top 5% của v5.0: 12.497/19.877 = 62,9%)
Các nhóm xét theo thứ tự ưu tiên: (b) NWP → (c) vùng → (d) thời tiết bình thường → (a) còn lại.

| nhóm | tất cả | cháy mới bùng | cháy tiếp diễn |
|---|---|---|---|
| (a) thời tiết khô nhưng mô hình xếp thấp → thiếu tín hiệu đánh lửa/người đốt | **73,5%** | 73,9% | 71,3% |
| (b) bản NWP hoàn hảo bắt được → sai số dự báo thời tiết | 4,7% | 3,8% | 9,7% |
| (c) v4.2 bắt được, v5.0 thì không → đặc trưng/trọng số vùng làm lệch hạng | 4,2% | 3,6% | 7,7% |
| (d) FWI dưới trung vị cả nước và không khô bất thường → cháy ngày thời tiết bình thường | 17,5% | 18,6% | 11,4% |

- 64% ô-ngày thuộc nhóm (a) nằm ở ô có khí hậu cháy thấp: mô hình gần như chỉ "tin" vào lịch sử cháy.
- Mưa ≥ 1 mm vào ngày cháy chiếm 21% số vụ bị trượt và 20% số vụ bắt được; mưa không phân biệt được hai nhóm.
- Nhóm (d) theo vùng: Đông Bắc 37%, Bắc Trung Bộ 27%, Nam Trung Bộ 20%, Tây Nguyên 6%, ĐBSCL 3%.
- Nhóm (c) theo vùng: Tây Bắc 8,1%, Nam Trung Bộ 6,0%, Tây Nguyên 6,1%; ≤ 1% ở các vùng còn lại.
- Tác động của từng nhóm:
  - NWP: nâng trần thêm tối đa 0,8 điểm top 5% (37,1 → 37,9).
  - Trọng số vùng: làm mất 3–4 điểm ở Tây Nguyên và Nam Trung Bộ.
  - Thiếu tín hiệu đánh lửa: là nguyên nhân chính của lỗi.

**Vụ báo chí** (hạng ở lead 1). Mốc ngẫu nhiên: ô chính xác có trung vị 50%; ô tốt nhất trong 9 ô ngẫu nhiên có trung vị 7,4% và xác suất nằm trong top 5% là 37%.
| tập | n | trung vị ô chính xác | trung vị ô tốt nhất 3×3 | ô 3×3 trong top 5 / 10 / 20% |
|---|---|---|---|---|
| val 2024, vệ tinh thấy (sạch) | 9 | 24% | 6,5% (v4.2: 5,8%) | 22 / 67 / 89% |
| val 2024, vệ tinh bỏ sót (sạch) | 3 | 77% | 32% | 0 / 0 / 0% |
| train ≤ 2023, vệ tinh thấy (TRONG MẪU, lạc quan) | 17 | 27% | 8,7% | 35 / 65 / 88% |
| train ≤ 2023, vệ tinh bỏ sót (TRONG MẪU, bi quan) | 6 | 51% | 17% | 17 / 17 / 67% |

- Với các vụ báo chí, mô hình tốt hơn ngẫu nhiên ở ô chính xác, nhưng **ở mức 3×3 gần như không hơn ngẫu nhiên**.
- Vụ vệ tinh bỏ sót bị xếp rất thấp, kể cả khi FWI ngày đó rất cao (trung vị phân vị FWI 93% ở train). Đây là nhóm (a) điển hình: thiếu nhãn.

## 4. Bộ thí nghiệm v6
Tất cả chạy trên Modal `ngocthaodn0109`, máy preemptible, 8 nhân/32 GB, giá $0,633/giờ.
Mỗi thí nghiệm có **timeout 25 phút → tối đa $0,264** (các lần chạy v5 mất 5–10 phút).
Giao thức giống v5: train 2012-03 → 2023, lead 1–3, dừng sớm và đặt ngưỡng trên 2024, chấm lead 1.

| # | thí nghiệm | giả thuyết (nhắm vào nhóm lỗi) | thay đổi cụ thể | tối đa |
|---|---|---|---|---|
| X0 | `v5_base` | đối chứng, cùng code và seed | v5.0 (đặc trưng v5, trọng số vùng alpha 0,5) | $0,264 |
| X1 | `alpha_025` | (c) alpha 0,5 làm yếu Tây Nguyên/Nam Trung Bộ | alpha 0,25 | $0,264 |
| X2 | `regseason` | (a)/(d) mùa đốt khác nhau giữa các vùng | +6 đặc trưng tính từ VIIRS ≤ 2023: tỉ trọng cháy theo vùng × ngày trong năm, số ngày tới đỉnh mùa của vùng, `vùng mùa đốt × dry_days`, `× fwi_7d_z`, `× T_tet_window`, `× T_thanh_minh_term` | $0,264 |
| X3 | `extreme_counts` | (a)/(d) chuỗi ngày cực trị (gió Lào, nồm hanh) báo trước tốt hơn giá trị một ngày | +6 đặc trưng: số ngày trong 7/14/30 ngày qua có rh_min < p10, vpd > p90, wind > p90, t_max > p90 (ngưỡng theo ô × tháng từ ≤ 2023) và số ngày liên tiếp nóng-khô-gió | $0,264 |
| X4 | `new_specialist` | (a) cháy mới bùng cần mô hình riêng không bị lịch sử cháy át | mô hình phụ chỉ học các ô-ngày không cháy ở t0 và t0−1; dùng làm đầu vào cho stacking | $0,264 |
| X5 | `nwp_region` | (b) sai số dự báo khác nhau theo vùng | bốc mẫu sai số theo vùng × mùa (thay cho pool chung) + 2 đặc trưng RMSE dự báo của vùng. **Trần thấp (≤ +0,8 điểm)** | $0,264 |
| X6 | `combo` | cộng các thay đổi thắng | X2 + X3 + alpha tốt nhất | $0,264 |
| S1 | `stack_region` | ghép điểm mạnh của v4.2/X0 và X4/X6 theo vùng | hồi quy logistic theo vùng, khớp chéo trong 2024 (khớp tháng chẵn → chấm tháng lẻ và ngược lại); 4 nhân/24 GB, timeout 20 phút | $0,127 |
| S2 | `stack_global` | như S1 nhưng một bộ trọng số chung | | $0,127 |
| C1 | `calib_region` | hiệu chỉnh xác suất theo vùng để xếp hạng cả nước công bằng hơn | isotonic theo vùng, khớp chéo trong 2024. **Chạy ở máy, $0**, có thể thử ngay trên cache v5.0/v4.2 | $0 |
| — | smoke test (`--quick`) | kiểm tra code trước khi chạy thật | 300 vòng, timeout 10 phút | $0,105 |

- **Tổng thí nghiệm: tối đa $2,08** (7 × $0,264 + 2 × $0,127 + $0,105), trong ngân sách $3.
- Train bản phát hành: 16 nhân/64 GB, timeout 1,5 giờ → **tối đa $1,90**.
- **Lũy kế tối đa $3,98**, còn xa mức tự dừng $18. Phiên này chưa tiêu gì.
- **Nhãn báo chí: đề xuất KHÔNG train** (không chạy thí nghiệm trọng số).
  - Chỉ có 13 vụ sạch, so với 260.605 ô-ngày cháy VIIRS trong train (2012-03 → 2023); trọng số nào cũng sẽ không đo được tác động trên val.
  - Bản thân val chỉ có 12 vụ báo chí sạch, khoảng tin cậy quá rộng.
  - Tiền lệ: E4 mở rộng nhãn đã làm giảm PR-AUC.
  - Vụ báo chí vẫn là tập kiểm tra độc lập. Nếu bạn vẫn muốn thử, thêm X7 (w = 5, 3×3 ô, ±1 ngày) tốn thêm $0,264.
- Không thêm lại các đặc trưng v5 đã có (`T_*`, `s_px_dist_*`, `dry_days`, cực trị gió/độ ẩm/VPD trong ngày).
  X2/X3 chỉ thêm tương tác vùng × mùa và số ngày vượt ngưỡng.

## 5. Tiêu chí chọn và phát hành
**Chọn bản thắng trên val 2024**, lead 1, toàn lưới:
1. Chỉ số chính: trung bình recall ở top 1/2/5/10% cho tất cả ô-ngày cháy (gọi là R̄). Phải hơn X0, và cận dưới của khoảng tin cậy 90% (bootstrap theo khối 7 ngày) lớn hơn 0.
2. Ràng buộc:
   - Tây Nguyên recall top 5% ≥ X0, và mục tiêu ≥ v4.2 (45,4%);
   - recall top 5% cháy mới bùng ≥ X0 + 1 điểm;
   - PR-AUC ≥ X0 − 0,5%;
   - không vùng nào giảm quá 2 điểm top 5%;
   - số cảnh báo mỗi ngày nằm trong ±15% so với v5.0.
3. Vụ báo chí val (12 vụ sạch) chỉ dùng để kiểm tra không tệ hơn rõ rệt (trung vị hạng ô chính xác), không dùng làm tiêu chí chọn.

**Điều kiện phát hành v6** (test 2025+ chỉ kiểm tra một lần sau khi đã chọn xong; không quay lại chọn tiếp):
- không kém v5.0 trên các chỉ số chính trong `docs/v4/HANDOFF_MODEL_V5.md` mục 4;
- Tây Nguyên recall ≥ v5.0 (40,9%);
- đường recall top 1–10% và cháy mới bùng ≥ v5.0.

Nếu trượt, giữ v5.0 và chỉ công bố kết quả thí nghiệm.

## 6. Gợi ý tầng hiển thị cho web (Chặng D), dựa trên val 2024 của v5.0
| tầng | số ô (0,1°) | bắt được: tất cả / cháy mới | cách trình bày |
|---|---|---|---|
| Cảnh báo chính (ngưỡng F1 hiện tại) | khoảng 52 ô/ngày (≈ 2%) | khoảng 20% / 11% | màu đỏ, kèm độ chính xác khoảng 0,27 |
| Theo dõi (top 5%) | 140 ô | 37% / 25% | màu cam |
| Theo dõi mở rộng (top 10%) | 279 ô | 55% / 43% | viền vàng; ghi rõ "1/10 diện tích, bắt khoảng 1/2 ô cháy" |
| Lớp 0,05° (top 5% ô con) | 559 ô con | 44% / 31% | lớp phóng to, ghi rõ "tinh chỉnh theo độ nhạy 1 km" |

Trang "Tra cứu vụ cháy" nên:
- hiển thị phân vị hạng của ô chính xác kèm mốc ngẫu nhiên 50%;
- nếu hiển thị ô tốt nhất trong 3×3 thì ghi kèm mốc ngẫu nhiên 7,4%;
- ghi rõ "vệ tinh không thấy" khi `sat_detected = False`.
