# Quyết định phát hành v6 (Chặng C2)

**Kết luận: KHÔNG phát hành v6, giữ v5.0 làm bản phục vụ. Không đề xuất rollback về v4.2.** Job huấn luyện phát hành 16c/64GB ($1,90) không được gửi. `models/v4_2` và `models/v5` giữ nguyên.

## 1. Quy trình (đã chốt trước khi xem số)

- train ≤ 2023-12-31; val = 2024 (chỉ để chọn); test = 2025-01-01 → 2026-12-10, chỉ mở một lần sau khi chọn xong. Nhật ký mở: `reports/v6/exp/TEST_OPENED.log`.
- Chấm ở lead 1, toàn lưới 2.793 ô 0,1°, thời tiết dự báo = ERA5 + sai số Open-Meteo bốc mẫu (seed 99). Kiểm thử rò rỉ: `tests/unit/test_v6_leakage.py` (7 đạt).
- Tiêu chí so với X0 (v5 tái huấn luyện cùng giao thức), **tất cả phải đạt**:
  1. R̄ (TB recall top 1/2/5/10 %) > X0, CI 90 % block bootstrap 7 ngày không chứa 0;
  2. Tây Nguyên top 5 % ≥ X0;
  3. cháy mới top 5 % ≥ X0 + 1 điểm;
  4. PR-AUC ≥ X0 − 0,5 %;
  5. không vùng nào tụt > 2 điểm top 5 %;
  6. cảnh báo/ngày trong ±15 %.

## 2. Kết quả val 2024 (rút gọn; đầy đủ ở `C1_RESULTS.md`)

| biến thể | R̄ | ΔR̄ [CI 90 %] | top5 | cháy mới top5 | Tây Nguyên | tiêu chí trượt |
|---|---|---|---|---|---|---|
| v5.0 phát hành | 30.92 | −0,15 [−0,31; +0,02] | 37.1 | 25.4 | 42.0 | 1, 3, 4, 5 |
| v4.2 phát hành | 31.24 | +0,16 [−0,04; +0,40] | 37.8 | 26.4 | 45.4 | 1, 3, 4, 5 |
| X0 (mốc) | 31.07 | – | 37.5 | 25.5 | 40.8 | – |
| X1b α = 0 | 31.39 | +0,32 [+0,14; +0,48] | 38.1 | 26.5 | 45.0 | **chỉ 5** |
| X6 tổ hợp | 31.43 | +0,36 [+0,20; +0,56] | 37.9 | 26.1 | 43.3 | 3, 5 |
| S2 stacking | 31.60 | +0,53 [+0,36; +0,70] | 38.1 | 26.1 | 44.2 | 3, 5 |
| X2 / X3 / X4 / X5, C1 | ≈ X0 | CI chứa 0 | | | | nhiều |

Không biến thể nào đạt. Lý do chung: mọi bản tăng R̄ đều làm ĐB sông Hồng tụt 13–20 điểm (X0 25,7 → 5–12), ĐBSCL tụt 7–13 điểm, Bắc Trung Bộ tụt 2–5 điểm. Cỡ mẫu val 2024 (ô-ngày cháy, 0,1°, lead 1): ĐB sông Hồng n = 74, ĐBSCL n = 643 (lớp 0,05°: 74 / 676), theo `DIAGNOSIS_TABLES.md`. ĐB sông Hồng nhỏ nên mỗi ô-ngày ≈ 1,35 điểm; khi cân nhắc lại S2 cần xem CI theo vùng. Thực chất đây là kéo mô hình về hướng v4.2 (α thấp), đổi miền Bắc/ĐBSCL lấy Tây Nguyên. Đặc trưng mùa vụ theo vùng (X2), cực trị (X3), mô hình riêng cho cháy mới (X4), sai số NWP theo vùng (X5) và hiệu chỉnh vùng (C1) đều không thêm tín hiệu. Hai seed khác nhau (X0 với seed7) chỉ lệch 0,01 điểm R̄, nên các chênh lệch trên không phải nhiễu huấn luyện.

## 3. Test 2025-01-01 → 2026-12-10 (mở một lần, `TEST_ONCE.md`)

| mô hình | R̄ | top5 | cháy mới top5 | Tây Nguyên top5 | PR-AUC | cảnh báo/ngày | recall cảnh báo (Tây Nguyên) | 0,05° top5 (Tây Nguyên) |
|---|---|---|---|---|---|---|---|---|
| v4.2 | 31.38 | 37.7 | 26.8 | 46.9 | 0.2056 | 51.4 | 28.0 % (45.0) | 44.65 (54.9) |
| **v5.0** | 31.26 | 37.6 | 26.6 | 43.5 | 0.2050 | 52.2 | 28.3 % (41.0) | 44.63 (51.1) |
| S2 (ứng viên v6 tốt nhất) | 31.93 | 38.5 | 26.8 | 45.3 | 0.2197 | 53.4 | 29.6 % (43.1) | 45.50 (52.9) |

Top 5 % theo vùng trên test, v4.2 → v5.0: ĐB sông Hồng 0,6 → 16,8; ĐBSCL 1,8 → 11,8; Đông Bắc 22,4 → 27,7; Bắc Trung Bộ 28,3 → 33,2; Tây Nguyên 46,9 → 43,5; Tây Bắc 49,7 → 46,6; Nam Trung Bộ 48,6 → 44,4.

Vụ báo chí test (18 vụ sạch, vệ tinh thấy 9, bỏ sót 9). Trong 25 vụ test sau khử trùng, 1 vụ (G50_50, Đắk Lắk 25/08/2026) chỉ định vị được cấp tỉnh (±40 km) nên không xét vệ tinh thấy hay bỏ sót và không có trong 18 vụ sạch. Phân vị hạng: thấp = tốt; ngẫu nhiên = 50 % cho ô chính xác, 7,4 % cho ô tốt nhất 3×3.

| mô hình | trung vị ô chính xác | trung vị ô tốt nhất 3×3 | số vụ vào top 5 % (chính xác / 3×3) |
|---|---|---|---|
| v4.2 | 35,7 | 15,65 | 0 / 4 |
| v5.0 | 30,1 | 10,1 | 0 / 5 |
| S2 | 33,9 | 13,25 | 0 / 4 |

Với ô tốt nhất 3×3, mốc ngẫu nhiên đã có 37 % xác suất vào top 5 %, nên 5/18 vụ không khác ngẫu nhiên. Những vụ vệ tinh bỏ sót (cháy nhỏ, cháy dưới tán) gần như không dự báo được: trung vị 39–54.

## 4. Vì sao không phát hành, không rollback

- v6 trượt tiêu chí trên val. Dù S2 nhỉnh hơn trên test (+0,67 R̄), quy trình cấm dùng test để chọn lại, và S2 vẫn kéo ĐB sông Hồng xuống 16,8 → 7,2 và ĐBSCL xuống 11,8 → 6,7. Điều kiện "v6 rõ ràng hơn v5.0" không thoả.
- v5.0 so với v4.2: toàn quốc hoà (R̄ 31,26 so với 31,38; PR-AUC 0,2050 so với 0,2056; số cảnh báo/ngày bằng nhau). v5.0 tốt hơn nhiều ở miền Bắc và ĐBSCL, kém ở Tây Nguyên (43,5 so với 46,9) và Nam Trung Bộ. Rollback sẽ làm mất gần hết khả năng ở ĐB sông Hồng và ĐBSCL, nên không đề xuất rollback.
- Tây Nguyên test của v5.0: 43,5 % là recall ở mức top 5 % diện tích (140 ô/ngày). Ở mức cảnh báo chính (~52 ô/ngày, ~1,9 %) recall là 41,0 %, vừa đủ trên ngưỡng 40,9 % (ngưỡng này cũng tính ở mức cảnh báo).
- `VNFIRE_SELECT_MODELS=rain_core`: không bị ảnh hưởng vì không chạy `select/final` mới; cấu hình phục vụ v5.0 giữ nguyên.

## 5. Hướng tiếp (nếu muốn thử lại)

Dữ liệu cho thấy đánh đổi theo vùng chứ không phải thiếu đặc trưng. Hướng thử: mô hình theo vùng có cổng (gate) cố định trước, ví dụ dùng v4.2 cho Tây Nguyên và Nam Trung Bộ, v5.0 cho phần còn lại. Cổng phải được chốt trên val 2024 trước, rồi mới chấm test 2027 khi có dữ liệu mới, vì test 2025–2026 đã mở.

Chi phí Modal C1 + C2: $0,25 (sổ `modal_cost_ledger.json`).
