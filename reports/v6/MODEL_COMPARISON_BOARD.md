# Bảng so sánh mọi mô hình VNFire (v4.2 / v5.0 / ứng viên v6) — tổng hợp ở máy, $0 Modal (23/12/2026)

Nguồn: cache dự báo lead 1 có NWP (`data/v4/diag/val_lead1_2024_v6.parquet`, `v6_val_scores.parquet`, `test_lead1_nwp_…_release.parquet`, `v6_test_scores.parquet`), hindcast strict `data/v4/lookup/`, `press_events_v6.parquet` (392 vụ), `c1_val_scores.json`, `test_once.json`, `diagnosis_val2024.json`. Không chạy lại mô hình.

Quy ước: recall top k % = tỷ lệ ô-ngày cháy (VIIRS) nằm trong k % ô rủi ro nhất cả nước ngày đó (2.793 ô). **52 ô/ngày** = cắt CỐ ĐỊNH 52 ô hạng cao nhất mỗi ngày (≈1,86 %, so sánh công bằng giữa mô hình). **CB F1** = ngưỡng cảnh báo thật (isotonic + F1 khớp trên val 2024), số ô/ngày thay đổi theo mô hình. Cháy mới = ô-ngày cháy mà hôm trước ô đó không cháy. ΔR̄ so với **v5.0 phát hành**, CI 90 % block-bootstrap 7 ngày. Tiêu chí phát hành so với X0 (v5 huấn luyện lại cùng giao thức) như `RELEASE_V6.md`.

## 1a. Val 2024 (n = 19,877 ô-ngày cháy, trong đó 14,162 cháy mới; 362 ngày)

| mô hình | PR-AUC | top1 | top2 | top5 | top10 | top20 | R̄ | ΔR̄ vs v5.0 [CI 90 %] | 52 ô/ngày: recall / precision | CB F1 (ngưỡng thật): ô/ngày · recall · precision | cháy mới top5 / 52 ô | 0,05° top5 | tiêu chí phát hành |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v4.2 (phát hành) | 0.2397 | 11.8 | 20.4 | 37.8 | 54.9 | 73.8 | 31.23 | +0.31 [+0.14; +0.51] | 19.5 / 20.6 | 71.5 · 35.2 · 27.0 | 26.4 / 10.8 | 44.4* | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, PR-AUC thấp, vùng tụt >2đ |
| v5.0 (phát hành, đang chạy) | 0.2374 | 11.7 | 20.1 | 37.1 | 54.8 | 73.7 | 30.92 | mốc | 19.1 / 20.1 | 71.8 · 35.0 · 26.8 | 25.4 / 10.5 | 43.6* | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, PR-AUC thấp, vùng tụt >2đ |
| X0_v5base | 0.2497 | 11.6 | 20.2 | 37.5 | 55.0 | 74.0 | 31.07 | +0.15 [-0.02; +0.31] | 19.4 / 20.5 | 75.7 · 36.9 · 26.8 | 25.5 / 10.7 | chưa có | mốc so sánh (X0) |
| X0b_v42ref | 0.2525 | 12.0 | **20.7** | 38.0 | 55.5 | 74.5 | 31.54 | +0.61 [+0.43; +0.82] | **19.9** / **21.0** | 72.3 · 36.2 · 27.5 | 26.2 / **11.0** | chưa có | trượt: cháy mới < X0+1, vùng tụt >2đ |
| X1_alpha025 | **0.2533** | 11.8 | 20.5 | 37.9 | 55.5 | 74.3 | 31.42 | +0.50 [+0.33; +0.68] | 19.6 / 20.7 | 70.1 · 35.7 · 27.9 | 25.9 / 10.7 | chưa có | trượt: cháy mới < X0+1, vùng tụt >2đ |
| X1b_alpha0 | 0.2507 | 11.7 | 20.4 | 38.1 | 55.4 | 74.0 | 31.39 | +0.47 [+0.30; +0.64] | 19.6 / 20.7 | 70.3 · 35.5 · 27.7 | **26.5** / 11.0 | chưa có | trượt: vùng tụt >2đ |
| X2_regseason | 0.2485 | 11.7 | 20.2 | 37.4 | 55.0 | 73.9 | 31.09 | +0.16 [+0.01; +0.34] | 19.4 / 20.4 | 71.9 · 36.0 · 27.5 | 25.5 / 10.5 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, vùng tụt >2đ |
| X3_extreme | 0.2500 | 11.6 | 20.3 | 37.3 | 55.1 | 73.9 | 31.10 | +0.17 [+0.02; +0.35] | 19.6 / 20.7 | 72.1 · 36.0 · 27.4 | 25.4 / 10.9 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, vùng tụt >2đ |
| X4_newspec | 0.2463 | 11.5 | 20.0 | 37.3 | 55.0 | 73.8 | 30.97 | +0.05 [-0.09; +0.21] | 19.2 / 20.3 | 67.8 · 34.7 · 28.1 | 25.7 / 10.7 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, PR-AUC thấp, vùng tụt >2đ |
| X5_nwpregion | 0.2497 | 11.5 | 20.2 | 37.5 | 55.0 | 73.9 | 31.05 | +0.13 [-0.04; +0.29] | 19.3 / 20.4 | 74.1 · 36.4 · 27.0 | 25.5 / 10.4 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, vùng tụt >2đ |
| X6_combo | 0.2518 | 11.8 | 20.3 | 37.9 | 55.7 | 74.6 | 31.43 | +0.51 [+0.32; +0.72] | 19.6 / 20.7 | 69.6 · 35.4 · 27.9 | 26.1 / 10.8 | chưa có | trượt: cháy mới < X0+1, vùng tụt >2đ |
| X0_seed7 | 0.2498 | 11.5 | 20.3 | 37.5 | 55.0 | 73.9 | 31.06 | +0.14 [-0.03; +0.30] | 19.4 / 20.5 | 79.4 · 37.7 · 26.1 | 25.4 / 10.5 | chưa có | trượt: R̄ không hơn X0 rõ, Tây Nguyên < X0, cháy mới < X0+1, vùng tụt >2đ |
| X0_v5base@reginj | 0.2485 | 11.7 | 20.1 | 37.4 | 54.9 | 73.8 | 31.00 | +0.08 [-0.12; +0.28] | 19.2 / 20.3 | 65.3 · 33.8 · 28.4 | 25.4 / 10.4 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1 |
| X5_nwpregion@reginj | 0.2499 | 11.5 | 20.1 | 37.4 | 54.9 | 74.0 | 30.98 | +0.06 [-0.16; +0.23] | 19.3 / 20.3 | 71.4 · 35.7 · 27.4 | 25.3 / 10.4 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1 |
| X0_seed7@reginj | 0.2490 | 11.6 | 20.1 | 37.2 | 54.7 | 73.6 | 30.91 | -0.01 [-0.20; +0.18] | 19.3 / 20.4 | 65.0 · 33.6 · 28.4 | 25.2 / 10.3 | chưa có | trượt: R̄ không hơn X0 rõ, Tây Nguyên < X0, cháy mới < X0+1, vùng tụt >2đ |
| C1[R_v50] | 0.2372 | 11.7 | 20.0 | 37.2 | 54.4 | 73.6 | 30.83 | -0.09 [-0.22; +0.05] | 19.3 / 20.4 | 80.7 · 37.4 · 25.4 | 25.6 / 10.7 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, PR-AUC thấp, vùng tụt >2đ |
| C1[R_v42] | 0.2395 | 11.5 | 20.1 | 37.4 | 54.8 | 73.8 | 30.96 | +0.04 [-0.09; +0.22] | 19.3 / 20.4 | 73.2 · 35.5 · 26.6 | 26.0 / 10.7 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, PR-AUC thấp, vùng tụt >2đ |
| C1[X0_v5base] | 0.2469 | 11.6 | 20.4 | 37.7 | 55.1 | 74.2 | 31.20 | +0.28 [+0.10; +0.47] | 19.6 / 20.7 | 61.7 · 33.0 · 29.4 | 25.9 / 10.8 | chưa có | trượt: cháy mới < X0+1, PR-AUC thấp, vùng tụt >2đ |
| C1[X1b_alpha0] | 0.2437 | 11.6 | 20.2 | 37.8 | 55.0 | 74.0 | 31.13 | +0.21 [+0.03; +0.38] | 19.5 / 20.5 | 66.3 · 34.3 · 28.4 | 26.1 / 11.0 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, PR-AUC thấp, vùng tụt >2đ |
| C1[X6_combo] | 0.2455 | 11.7 | 20.2 | 37.6 | 55.3 | 74.2 | 31.20 | +0.28 [+0.08; +0.48] | 19.4 / 20.5 | 66.6 · 34.2 · 28.2 | 25.8 / 10.7 | chưa có | trượt: R̄ không hơn X0 rõ, cháy mới < X0+1, PR-AUC thấp, vùng tụt >2đ |
| S1_region[X6+X4+X0b] | 0.2511 | 11.9 | 20.5 | 37.8 | 55.5 | 74.5 | 31.42 | +0.50 [+0.30; +0.70] | 19.7 / 20.8 | 70.3 · 35.6 · 27.8 | 25.7 / 10.7 | chưa có | trượt: cháy mới < X0+1, vùng tụt >2đ |
| S2_global[X6+X4+X0b] | 0.2526 | **12.0** | 20.6 | **38.1** | **55.7** | **74.7** | **31.60** | +0.67 [+0.50; +0.87] | 19.8 / 20.9 | 72.1 · 36.4 · 27.7 | 26.1 / 11.0 | chưa có | trượt: cháy mới < X0+1, vùng tụt >2đ |

Đậm = cao nhất cột. pr_auc: X1_alpha025; rbar: S2_global[X6+X4+X0b]; top5: S2_global[X6+X4+X0b]; k52_recall: X0b_v42ref; new_top5: X1b_alpha0

`@reginj` = chấm với sai số NWP bốc theo vùng (kiểm tra độ nhạy, không phải mô hình riêng). C1[...] = hiệu chỉnh isotonic theo vùng; S1/S2 = stacking khớp chéo tháng chẵn↔lẻ trong 2024. * 0,05° val: g khớp trên chính 2024 → lạc quan nhẹ; chỉ có cho v4.2/v5.0.

## 1b. Test 2025-01-01 → 2026-12-10 (n = 31,838 ô-ngày cháy, 23,328 cháy mới; 648 ngày) — mở MỘT lần, không dùng để chọn

| mô hình | PR-AUC | top1 | top2 | top5 | top10 | top20 | R̄ | ΔR̄ vs v5.0 [CI 90 %] | 52 ô/ngày: recall / precision | CB F1 (ngưỡng thật): ô/ngày · recall · precision | cháy mới top5 / 52 ô | 0,05° top5 | tiêu chí phát hành |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v4.2 (phát hành) | 0.2056 | 12.3 | 20.6 | 37.7 | 54.9 | 73.6 | 31.38 | +0.12 [-0.11; +0.40] | 19.7 / 18.6 | 51.4 · 28.0 · 26.7 | 26.8 / 11.2 | 44.6 | bản phát hành |
| v5.0 (phát hành, đang chạy) | 0.2050 | 12.0 | 20.4 | 37.6 | 55.1 | 73.7 | 31.26 | mốc | 19.5 / 18.4 | 52.2 · 28.3 · 26.6 | 26.6 / 11.3 | 44.6 | bản phát hành |
| X0_v5base | 0.2149 | 12.0 | 20.5 | 37.7 | 55.0 | 73.9 | 31.31 | +0.05 [-0.10; +0.20] | 19.7 / 18.6 | 61.0 · 31.5 · 25.4 | 26.5 / 11.0 | chưa có | (chọn trên val) |
| X0b_v42ref | 0.2163 | 12.2 | 20.9 | 38.3 | 55.4 | 74.2 | 31.69 | +0.43 [+0.25; +0.64] | 20.1 / 19.0 | 54.6 · 29.5 · 26.6 | 27.2 / 11.4 | 45.2 | (chọn trên val) |
| X1b_alpha0 | 0.2151 | 12.1 | 20.8 | 38.1 | 55.2 | 73.9 | 31.55 | +0.29 [+0.09; +0.52] | 20.0 / 18.9 | 53.0 · 29.1 · 27.0 | 27.1 / **11.6** | chưa có | (chọn trên val) |
| X6_combo | 0.2185 | 12.2 | 20.8 | 38.4 | 55.8 | 74.4 | 31.79 | +0.53 [+0.40; +0.69] | 20.0 / 18.9 | 54.2 · 29.5 · 26.7 | **27.3** / 11.4 | chưa có | (chọn trên val) |
| S2_global[X6+X4+X0b] | **0.2197** | **12.3** | **21.0** | **38.5** | **55.8** | **74.5** | **31.93** | +0.67 [+0.54; +0.83] | **20.2** / **19.1** | 53.4 · 29.6 · 27.2 | 26.8 / 11.2 | 45.5 | (chọn trên val) |

Đậm = cao nhất cột. pr_auc: S2_global[X6+X4+X0b]; rbar: S2_global[X6+X4+X0b]; top5: S2_global[X6+X4+X0b]; k52_recall: S2_global[X6+X4+X0b]; new_top5: X6_combo

**Chưa chấm test:** X1_alpha025, X2_regseason, X3_extreme, X4_newspec, X5_nwpregion, X0_seed7, X0_v5base@reginj, X5_nwpregion@reginj, X0_seed7@reginj, C1[R_v50], C1[R_v42], C1[X0_v5base], C1[X1b_alpha0], C1[X6_combo], S1_region[X6+X4+X0b]. (Không có file dự báo test cho các bản này.)

## 2. Theo vùng: v4.2, v5.0, S2 và 3 ứng viên v6 kế tiếp (X0b, X6 theo R̄ val; X1b vì chỉ trượt 1 tiêu chí)

Mỗi ô: recall % (chênh số ô-ngày cháy bắt được so với v5.0). n = số ô-ngày cháy của vùng.

### Val 2024 — mức cảnh báo chính ~52 ô/ngày

| vùng | n | v4.2 (phát hành) | v5.0 (phát hành, đang chạy) | S2_global[X6+X4+X0b] | X0b_v42ref | X6_combo | X1b_alpha0 |
|---|---|---|---|---|---|---|---|
| Tây Bắc | 3,819 | 27.7 (+83) | 25.5 | 29.2 (+142) | 29.2 (+140) | 28.5 (+114) | 28.7 (+122) |
| Đông Bắc | 2,371 | 11.1 (-43) | 12.9 | 12.5 (-11) | 11.8 (-28) | 12.5 (-11) | 11.8 (-27) |
| ĐB sông Hồng | 74 | 1.4 (-6) | 9.5 | 5.4 (-3) | 1.4 (-6) | 4.1 (-4) | 1.4 (-6) |
| Bắc Trung Bộ | 2,667 | 9.3 (-109) | 13.4 | 11.7 (-46) | 10.6 (-73) | 11.8 (-43) | 9.3 (-109) |
| Nam Trung Bộ | 3,990 | 24.9 (+105) | 22.3 | 23.9 (+65) | 24.7 (+96) | 23.9 (+64) | 24.6 (+95) |
| Tây Nguyên | 5,335 | 24.4 (+93) | 22.7 | 23.3 (+33) | 24.0 (+71) | 22.7 (+0) | 24.0 (+68) |
| Đông Nam Bộ | 978 | 0.2 (-9) | 1.1 | 0.8 (-3) | 0.2 (-9) | 0.9 (-2) | 0.2 (-9) |
| ĐBSCL | 643 | 0.3 (-30) | 5.0 | 1.7 (-21) | 0.5 (-29) | 2.3 (-17) | 0.2 (-31) |
| **cả nước (số ô-ngày bắt được)** | 19,877 | 3,871 (+84) | 3,787 | 3,943 (+156) | 3,949 (+162) | 3,888 (+101) | 3,890 (+103) |

### Val 2024 — top 5 % (140 ô/ngày)

| vùng | n | v4.2 (phát hành) | v5.0 (phát hành, đang chạy) | S2_global[X6+X4+X0b] | X0b_v42ref | X6_combo | X1b_alpha0 |
|---|---|---|---|---|---|---|---|
| Tây Bắc | 3,819 | 52.1 (+97) | 49.5 | 52.3 (+105) | 53.2 (+141) | 51.5 (+74) | 53.2 (+142) |
| Đông Bắc | 2,371 | 21.9 (-63) | 24.6 | 24.5 (-1) | 22.6 (-46) | 24.9 (+7) | 22.7 (-44) |
| ĐB sông Hồng | 74 | 5.4 (-10) | 18.9 | 12.2 (-5) | 5.4 (-10) | 10.8 (-6) | 6.8 (-9) |
| Bắc Trung Bộ | 2,667 | 25.0 (-106) | 28.9 | 27.7 (-34) | 25.8 (-83) | 28.6 (-10) | 25.5 (-93) |
| Nam Trung Bộ | 3,990 | 46.8 (+151) | 43.1 | 45.2 (+85) | 46.6 (+143) | 45.1 (+83) | 46.9 (+153) |
| Tây Nguyên | 5,335 | 45.4 (+180) | 42.0 | 44.2 (+116) | 44.5 (+132) | 43.3 (+68) | 45.0 (+160) |
| Đông Nam Bộ | 978 | 3.2 (-27) | 5.9 | 4.2 (-17) | 3.3 (-26) | 4.0 (-19) | 3.0 (-29) |
| ĐBSCL | 643 | 2.8 (-86) | 16.2 | 7.5 (-56) | 3.7 (-80) | 8.6 (-49) | 2.5 (-88) |
| **cả nước (số ô-ngày bắt được)** | 19,877 | 7,516 (+136) | 7,380 | 7,573 (+193) | 7,551 (+171) | 7,528 (+148) | 7,572 (+192) |

### Test 2025+ — mức cảnh báo chính ~52 ô/ngày

| vùng | n | v4.2 (phát hành) | v5.0 (phát hành, đang chạy) | S2_global[X6+X4+X0b] | X0b_v42ref | X6_combo | X1b_alpha0 |
|---|---|---|---|---|---|---|---|
| Tây Bắc | 4,652 | 28.3 (+126) | 25.6 | 28.1 (+116) | 28.1 (+117) | 27.8 (+103) | 28.5 (+134) |
| Đông Bắc | 4,608 | 9.5 (-139) | 12.5 | 12.2 (-14) | 10.6 (-86) | 12.5 (+2) | 10.6 (-88) |
| ĐB sông Hồng | 167 | 0.0 (-14) | 8.4 | 1.2 (-12) | 0.0 (-14) | 1.8 (-11) | 0.0 (-14) |
| Bắc Trung Bộ | 5,307 | 12.2 (-186) | 15.7 | 14.3 (-76) | 12.9 (-152) | 14.9 (-42) | 12.6 (-164) |
| Nam Trung Bộ | 7,328 | 25.7 (+208) | 22.8 | 25.3 (+179) | 26.1 (+242) | 24.5 (+127) | 26.1 (+240) |
| Tây Nguyên | 7,461 | 26.6 (+120) | 25.0 | 25.7 (+51) | 26.4 (+108) | 24.9 (-6) | 26.1 (+83) |
| Đông Nam Bộ | 1,496 | 0.7 (-25) | 2.4 | 1.3 (-17) | 0.8 (-24) | 1.7 (-11) | 0.9 (-22) |
| ĐBSCL | 819 | 0.2 (-27) | 3.5 | 1.8 (-14) | 1.0 (-21) | 2.1 (-12) | 0.4 (-26) |
| **cả nước (số ô-ngày bắt được)** | 31,838 | 6,279 (+63) | 6,216 | 6,429 (+213) | 6,386 (+170) | 6,366 (+150) | 6,359 (+143) |

### Test 2025+ — top 5 % (140 ô/ngày)

| vùng | n | v4.2 (phát hành) | v5.0 (phát hành, đang chạy) | S2_global[X6+X4+X0b] | X0b_v42ref | X6_combo | X1b_alpha0 |
|---|---|---|---|---|---|---|---|
| Tây Bắc | 4,652 | 49.7 (+145) | 46.6 | 49.4 (+127) | 50.2 (+165) | 48.5 (+89) | 50.0 (+158) |
| Đông Bắc | 4,608 | 22.4 (-243) | 27.7 | 27.3 (-16) | 24.9 (-128) | 27.5 (-11) | 24.3 (-157) |
| ĐB sông Hồng | 167 | 0.6 (-27) | 16.8 | 7.2 (-16) | 3.0 (-23) | 7.8 (-15) | 2.4 (-24) |
| Bắc Trung Bộ | 5,307 | 28.3 (-259) | 33.2 | 31.7 (-83) | 29.3 (-206) | 32.4 (-43) | 29.1 (-219) |
| Nam Trung Bộ | 7,328 | 48.6 (+308) | 44.4 | 47.6 (+229) | 48.8 (+320) | 47.0 (+187) | 49.1 (+339) |
| Tây Nguyên | 7,461 | 46.9 (+259) | 43.5 | 45.3 (+136) | 46.3 (+215) | 44.8 (+102) | 46.0 (+189) |
| Đông Nam Bộ | 1,496 | 4.9 (-68) | 9.4 | 7.0 (-37) | 4.9 (-67) | 7.2 (-33) | 4.7 (-71) |
| ĐBSCL | 819 | 1.8 (-82) | 11.8 | 6.7 (-42) | 3.3 (-70) | 7.3 (-37) | 3.1 (-72) |
| **cả nước (số ô-ngày bắt được)** | 31,838 | 12,006 (+33) | 11,973 | 12,271 (+298) | 12,179 (+206) | 12,212 (+239) | 12,116 (+143) |

## 3. Theo tầm dự báo (lead 1 / 2 / 3)

Lead 1–3 chỉ có cho **v4.2 và v5.0** ở dạng hindcast strict của mô hình LÕI (không dùng dự báo thời tiết, như trang Tra cứu). Dòng 'lead 1 + NWP' là bản phục vụ thật (có dự báo thời tiết) để đối chiếu. **S2 và mọi ứng viên v6: chưa có lead 2–3** (thí nghiệm chỉ chấm lead 1; cần job Modal mới để có).

| tập | mô hình | lead | PR-AUC | top1 | top5 | top10 | R̄ | 52 ô/ngày recall / precision | cháy mới top5 |
|---|---|---|---|---|---|---|---|---|---|
| Val 2024 | v4.2 (phát hành) | 1 + NWP | 0.2397 | 11.8 | 37.8 | 54.9 | 31.23 | 19.5 / 20.6 | 26.4 |
| Val 2024 | v4.2 (phát hành) | 1 (lõi) | 0.2114 | 11.5 | 36.2 | 53.2 | 30.13 | 18.7 / 19.7 | 24.6 |
| Val 2024 | v4.2 (phát hành) | 2 (lõi) | 0.1923 | 10.8 | 34.8 | 51.5 | 28.85 | 17.6 / 18.6 | 24.8 |
| Val 2024 | v4.2 (phát hành) | 3 (lõi) | 0.1800 | 10.5 | 33.8 | 50.7 | 28.21 | 16.9 / 17.9 | 25.1 |
| Val 2024 | v5.0 (phát hành, đang chạy) | 1 + NWP | 0.2374 | 11.7 | 37.1 | 54.8 | 30.92 | 19.1 / 20.1 | 25.4 |
| Val 2024 | v5.0 (phát hành, đang chạy) | 1 (lõi) | 0.2149 | 11.3 | 35.9 | 53.2 | 29.95 | 18.4 / 19.4 | 24.3 |
| Val 2024 | v5.0 (phát hành, đang chạy) | 2 (lõi) | 0.1908 | 10.7 | 34.2 | 51.1 | 28.55 | 17.3 / 18.2 | 24.0 |
| Val 2024 | v5.0 (phát hành, đang chạy) | 3 (lõi) | 0.1773 | 10.2 | 33.1 | 50.0 | 27.70 | 16.7 / 17.6 | 24.5 |
| Val 2024 | S2 | 1 + NWP | 0.2526 | 12.0 | 38.1 | 55.7 | 31.60 | 19.8 / 20.9 | 26.1 |
| Val 2024 | S2 | 2, 3 | chưa có | | | | | | |
| Test 2025+ | v4.2 (phát hành) | 1 + NWP | 0.2056 | 12.3 | 37.7 | 54.9 | 31.38 | 19.7 / 18.6 | 26.8 |
| Test 2025+ | v4.2 (phát hành) | 1 (lõi) | 0.1697 | 11.8 | 36.2 | 52.6 | 30.17 | 19.3 / 18.2 | 25.2 |
| Test 2025+ | v4.2 (phát hành) | 2 (lõi) | 0.1470 | 10.9 | 34.5 | 50.4 | 28.67 | 17.9 / 16.9 | 25.2 |
| Test 2025+ | v4.2 (phát hành) | 3 (lõi) | 0.1340 | 10.5 | 33.4 | 49.3 | 27.85 | 17.4 / 16.4 | 25.5 |
| Test 2025+ | v5.0 (phát hành, đang chạy) | 1 + NWP | 0.2050 | 12.0 | 37.6 | 55.1 | 31.26 | 19.5 / 18.4 | 26.6 |
| Test 2025+ | v5.0 (phát hành, đang chạy) | 1 (lõi) | 0.1779 | 11.8 | 36.3 | 52.7 | 30.17 | 18.9 / 17.8 | 25.2 |
| Test 2025+ | v5.0 (phát hành, đang chạy) | 2 (lõi) | 0.1473 | 10.6 | 33.8 | 49.9 | 28.11 | 17.4 / 16.4 | 24.5 |
| Test 2025+ | v5.0 (phát hành, đang chạy) | 3 (lõi) | 0.1330 | 10.0 | 32.7 | 48.4 | 27.17 | 16.7 / 15.8 | 24.9 |
| Test 2025+ | S2 | 1 + NWP | 0.2197 | 12.3 | 38.5 | 55.8 | 31.93 | 20.2 / 19.1 | 26.8 |
| Test 2025+ | S2 | 2, 3 | chưa có | | | | | | |

## 4. Chấm lại vụ báo chí MỚI (press_events_v6, 392 vụ; chỉ vụ có ngày chính xác)

Test: 87 vụ báo chí có ngày chính xác; **38 vụ đủ địa bàn huyện/xã** để xét vệ tinh (22 thấy + 16 bỏ sót). 5 vụ trong số đó có ô nằm NGOÀI lưới rừng 2.793 ô của mô hình nên không có dự báo để chấm (gap_08, GN_80ff111e68, G50_47, EV_2026_BAC_TRACH, EV_2026_BAO_NINH) → **chấm được 33 vụ (20 thấy + 13 bỏ sót)**; bản '+ NWP' thiếu thêm 1 vụ (ngày ngoài cache nhãn). Vụ chỉ định vị cấp tỉnh (±40 km, gồm G50_50) KHÔNG chấm. 18 + 1 link catalog cũ chưa kiểm chứng vẫn gắn 'link chưa kiểm' (vụ của chúng vẫn chấm nếu đủ toạ độ). Val 2024: 25 vụ đủ địa bàn.

Phân vị hạng (%; thấp = tốt). Mốc ngẫu nhiên: ô chính xác trung vị 50,0; ô tốt nhất 3×3 trung vị 7,4 (xác suất lọt top 5 % = 37 %, top 10 % = 61 %). 'Tốt hơn NN' = % vụ có ô chính xác < 50 / ô 3×3 < 7,4.

| nhóm | n | mô hình | trung vị ô chính xác | trung vị ô 3×3 | ô chính xác ≤5 % / ≤10 % | 3×3 ≤5 % / ≤10 % | tốt hơn NN: chính xác / 3×3 |
|---|---|---|---|---|---|---|---|
| test · vệ tinh thấy | 20 | v4.2 lõi lead 1 | 24.8 | 10.8 | 2 / 3 | 6 / 9 | 80 % / 35 % |
| test · vệ tinh thấy | 20 | v4.2 lõi lead 2 | 25.1 | 11.2 | 0 / 3 | 4 / 9 | 80 % / 40 % |
| test · vệ tinh thấy | 20 | v4.2 lõi lead 3 | 24.2 | 10.3 | 1 / 3 | 5 / 9 | 80 % / 30 % |
| test · vệ tinh thấy | 20 | v5.0 lõi lead 1 | 20.5 | 7.2 | 1 / 6 | 7 / 12 | 85 % / 50 % |
| test · vệ tinh thấy | 20 | v5.0 lõi lead 2 | 21.2 | 11.8 | 1 / 3 | 6 / 8 | 80 % / 40 % |
| test · vệ tinh thấy | 20 | v5.0 lõi lead 3 | 23.5 | 10.8 | 2 / 4 | 6 / 10 | 85 % / 35 % |
| test · vệ tinh thấy | 19 | v4.2 lead 1 + NWP | 19.1 | 8.5 | 1 / 5 | 8 / 11 | 79 % / 47 % |
| test · vệ tinh thấy | 19 | v5.0 lead 1 + NWP | 19.2 | 4.1 | 2 / 3 | 10 / 12 | 84 % / 58 % |
| test · vệ tinh thấy | 19 | S2 lead 1 + NWP | 20.0 | 6.2 | 3 / 5 | 8 / 11 | 84 % / 53 % |
| test · vệ tinh bỏ sót | 13 | v4.2 lõi lead 1 | 46.8 | 21.8 | 0 / 0 | 0 / 2 | 54 % / 8 % |
| test · vệ tinh bỏ sót | 13 | v4.2 lõi lead 2 | 49.8 | 21.6 | 0 / 0 | 0 / 2 | 54 % / 8 % |
| test · vệ tinh bỏ sót | 13 | v4.2 lõi lead 3 | 40.5 | 16.1 | 0 / 0 | 0 / 2 | 62 % / 8 % |
| test · vệ tinh bỏ sót | 13 | v5.0 lõi lead 1 | 45.9 | 18.1 | 0 / 0 | 0 / 3 | 54 % / 15 % |
| test · vệ tinh bỏ sót | 13 | v5.0 lõi lead 2 | 45.6 | 17.1 | 0 / 0 | 0 / 2 | 62 % / 15 % |
| test · vệ tinh bỏ sót | 13 | v5.0 lõi lead 3 | 38.9 | 14.0 | 0 / 0 | 0 / 3 | 54 % / 0 % |
| test · vệ tinh bỏ sót | 13 | v4.2 lead 1 + NWP | 35.7 | 17.7 | 0 / 1 | 1 / 3 | 54 % / 15 % |
| test · vệ tinh bỏ sót | 13 | v5.0 lead 1 + NWP | 33.7 | 14.9 | 0 / 0 | 1 / 4 | 77 % / 23 % |
| test · vệ tinh bỏ sót | 13 | S2 lead 1 + NWP | 38.1 | 16.0 | 0 / 1 | 1 / 3 | 77 % / 15 % |
| test · cả 2 nhóm | 33 | v4.2 lõi lead 1 | 30.5 | 13.4 | 2 / 3 | 6 / 11 | 70 % / 24 % |
| test · cả 2 nhóm | 33 | v4.2 lõi lead 2 | 31.9 | 14.0 | 0 / 3 | 4 / 11 | 70 % / 27 % |
| test · cả 2 nhóm | 33 | v4.2 lõi lead 3 | 33.1 | 14.9 | 1 / 3 | 5 / 11 | 73 % / 21 % |
| test · cả 2 nhóm | 33 | v5.0 lõi lead 1 | 24.2 | 13.0 | 1 / 6 | 7 / 15 | 73 % / 36 % |
| test · cả 2 nhóm | 33 | v5.0 lõi lead 2 | 28.0 | 13.3 | 1 / 3 | 6 / 10 | 73 % / 30 % |
| test · cả 2 nhóm | 33 | v5.0 lõi lead 3 | 25.3 | 12.0 | 2 / 4 | 6 / 13 | 73 % / 21 % |
| test · cả 2 nhóm | 32 | v4.2 lead 1 + NWP | 24.1 | 13.6 | 1 / 6 | 9 / 14 | 69 % / 34 % |
| test · cả 2 nhóm | 32 | v5.0 lead 1 + NWP | 23.3 | 10.0 | 2 / 3 | 11 / 16 | 81 % / 44 % |
| test · cả 2 nhóm | 32 | S2 lead 1 + NWP | 22.6 | 11.4 | 3 / 6 | 9 / 14 | 81 % / 38 % |
| val 2024 · cả 2 nhóm | 25 | v4.2 lõi lead 1 | 43.3 | 19.9 | 1 / 4 | 5 / 10 | 60 % / 32 % |
| val 2024 · cả 2 nhóm | 25 | v4.2 lõi lead 2 | 45.8 | 23.1 | 2 / 3 | 6 / 9 | 52 % / 32 % |
| val 2024 · cả 2 nhóm | 25 | v4.2 lõi lead 3 | 46.9 | 22.2 | 1 / 2 | 5 / 9 | 52 % / 20 % |
| val 2024 · cả 2 nhóm | 25 | v5.0 lõi lead 1 | 32.0 | 11.3 | 3 / 5 | 8 / 11 | 68 % / 36 % |
| val 2024 · cả 2 nhóm | 25 | v5.0 lõi lead 2 | 33.7 | 10.1 | 2 / 5 | 6 / 12 | 68 % / 28 % |
| val 2024 · cả 2 nhóm | 25 | v5.0 lõi lead 3 | 36.1 | 10.9 | 1 / 4 | 5 / 12 | 64 % / 36 % |
| val 2024 · cả 2 nhóm | 25 | v4.2 lead 1 + NWP | 36.3 | 10.6 | 2 / 5 | 9 / 12 | 72 % / 48 % |
| val 2024 · cả 2 nhóm | 25 | v5.0 lead 1 + NWP | 29.3 | 7.3 | 3 / 3 | 9 / 14 | 68 % / 52 % |
| val 2024 · cả 2 nhóm | 25 | S2 lead 1 + NWP | 31.5 | 10.3 | 3 / 4 | 9 / 12 | 68 % / 44 % |

Ghi chú: cột 'lõi' đọc từ `data/v4/lookup/` (hindcast strict, không NWP) nên khác nhẹ cột '+ NWP'. Với val 2024, S2 là bản khớp chéo tháng chẵn↔lẻ; v4.2/v5.0 trong val là bản phát hành; PR-AUC lead 1 lõi tính lại (0,2149 / 0,2114) khớp `val_reports` trong `models/v4|v4_2/meta.json`.

## 5. Tóm tắt đánh đổi (trung lập, theo số liệu)

- **Cả nước gần như hoà.** Trên test, v4.2 / v5.0 / S2 có R̄ 31,38 / 31,26 / 31,93. Ở mức cố định 52 ô/ngày, S2 bắt thêm 213 ô-ngày cháy so với v5.0 (+0,7 điểm recall trên 31.838). ΔR̄ của S2 so với v5.0 = +0,67 [+0,54; +0,83] trên test và +0,67 [+0,50; +0,87] trên val, nên chênh lệch là thật nhưng nhỏ.
- **Chọn v4.2 khi** ưu tiên Tây Bắc, Nam Trung Bộ và Tây Nguyên. Test top 5 % so với v5.0: Tây Nguyên 46,9 so với 43,5 (+259 ô-ngày); Nam Trung Bộ +308; Tây Bắc +145. Đổi lại gần như mất ĐB sông Hồng (0,6 %) và ĐBSCL (1,8 %), và kém ở Đông Bắc (−243) và Bắc Trung Bộ (−259).
- **Giữ v5.0 khi** cần phủ đều các vùng. v5.0 cao nhất ở ĐB sông Hồng, ĐBSCL, Đông Nam Bộ, Bắc Trung Bộ và Đông Bắc. Với vụ báo chí test, v5.0 + NWP có trung vị ô 3×3 tốt nhất: 10,0 (11/32 vụ lọt top 5 %, 44 % vụ tốt hơn ngẫu nhiên). Tuy vậy, 11/32 vẫn chỉ ngang mức ngẫu nhiên (37 % khả năng lọt top 5 %).
- **Cân nhắc S2 (hoặc X6) khi** chấp nhận đánh đổi trung gian. Tổng thể S2 đứng đầu test (PR-AUC, mọi top-k, 52 ô/ngày). So với v5.0 vẫn mất ở ĐB sông Hồng (−16 ô-ngày ở top 5 %), ĐBSCL (−42), Bắc Trung Bộ (−83), Đông Nam Bộ (−37). X6 kém S2 một chút nhưng mất ít hơn ở miền Bắc. ĐB sông Hồng chỉ có n = 74 (val) và 167 (test), nên mỗi ô-ngày ở đây tương ứng khoảng 0,6–1,35 điểm %.
- **Quy trình:** S2 trượt tiêu chí đã chốt trên val (vùng tụt quá 2 điểm, cháy mới chưa tới X0 + 1). Nếu chọn S2 dựa trên test thì test 2025–2026 không còn là dữ liệu độc lập; cần một mốc kiểm định mới (ví dụ dữ liệu 2027) trước khi công bố con số.
- **Nếu chọn S2, việc còn phải làm.** Các con số dưới đây là trần tính theo timeout, profile `ngocthaodn0109`, chưa chạy.
  - Huấn luyện bản phát hành cho 3 thành phần X6, X4, X0b: tối đa khoảng 3 × $1,90 = $5,70. Nếu dùng cấu hình thí nghiệm 8c thì khoảng $0,03 mỗi mô hình, nhưng đó không phải bản phát hành đầy đủ.
  - Chấm lead 2–3: các thí nghiệm đã huấn luyện lead 1–3 nhưng chỉ lưu dự báo lead 1, nên phải chạy lại, khoảng $0,02–0,03 mỗi thành phần theo chi phí thí nghiệm cũ; precompute lookup cho S2: khoảng $0,12–0,25.
  - Code serving phải chạy 3 mô hình cộng lớp stacking; bản tin hằng ngày trên `phamngochung02122005` có thể tốn khoảng 3 lần (hiện ≈ $0,1/lần).
  - Tổng trần khoảng $6–6,5, vẫn dưới ngưỡng tự dừng $18 (đã tiêu $0,633).
- **Lead 2–3** (chỉ có cho v4.2 và v5.0 lõi): khi báo trước xa hơn, R̄ giảm 1,9–3,0 điểm từ lead 1 tới lead 3 (lõi; test: v4.2 30,17 → 27,85, v5.0 30,17 → 27,17). v5.0 giảm nhanh hơn v4.2 một chút.
- **Kiểm tra train 82 → 68:** không mất vụ nào từ `wildfires_vn_2000_2026.csv` (catalog 229/229; trong train vẫn 10 dòng, 6 vụ sau khử trùng) hay `manual_seed_events.csv` (73/73; trong train vẫn 32/32). Chênh −14 đến hoàn toàn từ tin Google News phase B: 18 tin bị bộ lọc siết loại, 4 tin mới vào.
