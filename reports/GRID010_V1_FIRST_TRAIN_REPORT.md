# LƯỚI 0,1° — LẦN TRAIN ĐẦU TIÊN: KIẾN TRÚC 0,25° (M1_v5 + REFIT E1) SO VỚI CÔNG THỨC v5.0

- **Nhãn:** cháy đúng vào ngày mục tiêu T = t0 + lead (định nghĩa của gói 0,1°). Lead 1–3. 2.793 ô, 153 đặc trưng v5.
- **Fold:** A = train 2012-03→2021, tinh chỉnh 2022, test giả 2023 · B = train →2022, tinh chỉnh 2023, test giả 2024. Test thật (2025→) **không dùng**. Khí hậu cháy luôn dùng bản bỏ năm của chính dòng (LOYO).
- **B0** = công thức v5.0 (một LightGBM cho lead 1–3, trọng số vùng 0,5). **S0/S1** = bộ trộn M1_v5 của 0,25° (LGBM + LGBM cháy mới ×2 + XGB + CatBoost + LR; hệ số trộn, alpha, Platt trên trọn năm tinh chỉnh), mỗi lead một bộ. S0: không có nền. S1: học phần sửa trên logit khí hậu cháy. **refit** = train lại trên train + tinh chỉnh với số vòng ×2 (E1).
- **KPI:** số ô đúng (TP) ở ngân sách FP = số FP mà B0 tạo ra trên năm test giả, tại ngưỡng F1 chọn trên năm tinh chỉnh. Bootstrap ghép cặp theo ngày, **gộp 2023 + 2024**. Chấp nhận khi CI ΔTP > 0 ở cả 3 lead.

**Kiểm tra tái lập v5.0:** B0 trên đúng cửa sổ của v5.0 (train →2023, val 2024) cho PR-AUC lead 1 = `0.23449` (isotonic) / `0.23722` (thô). Báo cáo gốc: `0.2321`. Số vòng: `1531`.

## Lead 1

**Fold A (test giả 2023)**: 20,410 ô-ngày cháy, ngân sách `25,748` FP (B0 ≈ 94.1 cảnh báo/ngày).

| Mô hình | PR-AUC | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|
| `B0_tuned` | 0.2566 | 0.1333 | 0.2815 | **8,590** | 94.1 · 0.25 · 0.421 · 0.226 · 0.424 |
| `S0_tuned` | 0.2690 | 0.1387 | 0.2944 | **8,689** | 91.4 · 0.256 · 0.419 · 0.219 · 0.446 |
| `S1_tuned` | 0.2635 | 0.1343 | 0.2882 | **8,518** | 91.0 · 0.252 · 0.411 · 0.209 · 0.446 |
| `B0_refit` | 0.2547 | 0.1331 | 0.2757 | **8,527** | 89.0 · 0.256 · 0.407 · 0.217 · 0.425 |
| `S0_refit` | 0.2670 | 0.1394 | 0.2928 | **8,660** | 90.1 · 0.258 · 0.415 · 0.222 · 0.45 |
| `S1_refit` | 0.2629 | 0.1367 | 0.2896 | **8,538** | 90.6 · 0.254 · 0.411 · 0.216 · 0.455 |

**Fold B (test giả 2024)**: 19,877 ô-ngày cháy, ngân sách `24,332` FP (B0 ≈ 88.6 cảnh báo/ngày).

| Mô hình | PR-AUC | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|
| `B0_tuned` | 0.2353 | 0.1333 | 0.2558 | **7,726** | 88.6 · 0.241 · 0.389 · 0.214 · 0.391 |
| `S0_tuned` | 0.2432 | 0.1384 | 0.2723 | **7,881** | 74.7 · 0.265 · 0.36 · 0.176 · 0.387 |
| `S1_tuned` | 0.2214 | 0.1108 | 0.2415 | **7,283** | 89.2 · 0.229 · 0.371 · 0.191 · 0.398 |
| `B0_refit` | 0.2379 | 0.1356 | 0.2595 | **7,781** | 92.7 · 0.237 · 0.4 · 0.228 · 0.406 |
| `S0_refit` | 0.2445 | 0.1390 | 0.2752 | **7,864** | 78.1 · 0.26 · 0.37 · 0.189 · 0.394 |
| `S1_refit` | 0.2235 | 0.1131 | 0.2449 | **7,298** | 93.0 · 0.225 · 0.381 · 0.203 · 0.404 |

**Gộp 2023 + 2024** (727 ngày, ngân sách 68.89 FP/ngày):

| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |
|---|---|---|
| Kiến trúc 0,25° (S0) so với công thức v5.0 (`S0_tuned` − `B0_tuned`) | +306 [+113, +490] ✅ | +0.0113 [+0.0066, +0.0161] |
| Kiến trúc 0,25° + nền khí hậu (S1) so với v5.0 (`S1_tuned` − `B0_tuned`) | -567 [-766, -346] ❌ | -0.0043 [-0.0093, +0.0008] |
| Nền khí hậu: S1 so với S0 (`S1_tuned` − `S0_tuned`) | -872 [-1016, -728] ❌ | -0.0156 [-0.0178, -0.0135] |
| Refit ×2 (E1) cho công thức v5.0 (`B0_refit` − `B0_tuned`) | -9 [-148, +121] ≈ | -0.0020 [-0.0048, +0.0004] |
| Refit ×2 (E1) cho S0 (`S0_refit` − `S0_tuned`) | -7 [-103, +81] ≈ | -0.0023 [-0.0044, -0.0001] |
| Refit ×2 (E1) cho S1 (`S1_refit` − `S1_tuned`) | -18 [-116, +75] ≈ | -0.0011 [-0.0032, +0.0008] |
| S0 so với v5.0, cả hai đều refit (`S0_refit` − `B0_refit`) | +308 [+139, +482] ✅ | +0.0111 [+0.0068, +0.0153] |
| S1 so với v5.0, cả hai đều refit (`S1_refit` − `B0_refit`) | -576 [-770, -389] ❌ | -0.0034 [-0.0082, +0.0011] |
| TỔNG: S0 refit so với công thức v5.0 hiện tại (`S0_refit` − `B0_tuned`) | +299 [+118, +471] ✅ | +0.0091 [+0.0051, +0.0129] |
| TỔNG: S1 refit so với công thức v5.0 hiện tại (`S1_refit` − `B0_tuned`) | -584 [-792, -381] ❌ | -0.0054 [-0.0101, -0.0005] |

## Lead 2

**Fold A (test giả 2023)**: 20,410 ô-ngày cháy, ngân sách `24,909` FP (B0 ≈ 88.7 cảnh báo/ngày).

| Mô hình | PR-AUC | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|
| `B0_tuned` | 0.2155 | 0.1307 | 0.2110 | **7,474** | 88.7 · 0.231 · 0.366 · 0.206 · 0.336 |
| `S0_tuned` | 0.2173 | 0.1308 | 0.2125 | **7,468** | 87.2 · 0.232 · 0.362 · 0.198 · 0.33 |
| `S1_tuned` | 0.2131 | 0.1290 | 0.2073 | **7,377** | 99.0 · 0.216 · 0.383 · 0.216 · 0.365 |
| `B0_refit` | 0.2114 | 0.1293 | 0.2046 | **7,395** | 79.5 · 0.24 · 0.341 · 0.189 · 0.321 |
| `S0_refit` | 0.2140 | 0.1304 | 0.2085 | **7,433** | 79.8 · 0.242 · 0.345 · 0.19 · 0.323 |
| `S1_refit` | 0.2086 | 0.1283 | 0.2013 | **7,299** | 93.3 · 0.221 · 0.369 · 0.209 · 0.364 |

**Fold B (test giả 2024)**: 19,877 ô-ngày cháy, ngân sách `22,171` FP (B0 ≈ 79.6 cảnh báo/ngày).

| Mô hình | PR-AUC | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|
| `B0_tuned` | 0.2029 | 0.1310 | 0.1991 | **6,635** | 79.6 · 0.23 · 0.334 · 0.188 · 0.307 |
| `S0_tuned` | 0.2016 | 0.1294 | 0.1979 | **6,628** | 86.8 · 0.222 · 0.35 · 0.196 · 0.314 |
| `S1_tuned` | 0.1694 | 0.0914 | 0.1544 | **5,741** | 117.7 · 0.169 · 0.362 · 0.212 · 0.33 |
| `B0_refit` | 0.2047 | 0.1324 | 0.2005 | **6,678** | 82.8 · 0.228 · 0.343 · 0.201 · 0.319 |
| `S0_refit` | 0.2044 | 0.1329 | 0.2018 | **6,714** | 91.1 · 0.219 · 0.363 · 0.212 · 0.334 |
| `S1_refit` | 0.1738 | 0.0958 | 0.1633 | **5,793** | 126.6 · 0.165 · 0.381 · 0.232 · 0.351 |

**Gộp 2023 + 2024** (727 ngày, ngân sách 64.76 FP/ngày):

| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |
|---|---|---|
| Kiến trúc 0,25° (S0) so với công thức v5.0 (`S0_tuned` − `B0_tuned`) | -68 [-212, +55] ≈ | -0.0043 [-0.0076, -0.0015] |
| Kiến trúc 0,25° + nền khí hậu (S1) so với v5.0 (`S1_tuned` − `B0_tuned`) | -1491 [-1709, -1279] ❌ | -0.0279 [-0.0321, -0.0242] |
| Nền khí hậu: S1 so với S0 (`S1_tuned` − `S0_tuned`) | -1423 [-1635, -1226] ❌ | -0.0236 [-0.0270, -0.0206] |
| Refit ×2 (E1) cho công thức v5.0 (`B0_refit` − `B0_tuned`) | -86 [-225, +67] ≈ | -0.0036 [-0.0068, -0.0006] |
| Refit ×2 (E1) cho S0 (`S0_refit` − `S0_tuned`) | -77 [-245, +61] ≈ | -0.0025 [-0.0052, +0.0001] |
| Refit ×2 (E1) cho S1 (`S1_refit` − `S1_tuned`) | -147 [-296, -23] ❌ | -0.0028 [-0.0055, -0.0002] |
| S0 so với v5.0, cả hai đều refit (`S0_refit` − `B0_refit`) | -59 [-211, +96] ≈ | -0.0032 [-0.0064, -0.0006] |
| S1 so với v5.0, cả hai đều refit (`S1_refit` − `B0_refit`) | -1552 [-1772, -1323] ❌ | -0.0271 [-0.0309, -0.0233] |
| TỔNG: S0 refit so với công thức v5.0 hiện tại (`S0_refit` − `B0_tuned`) | -145 [-327, +31] ≈ | -0.0068 [-0.0107, -0.0029] |
| TỔNG: S1 refit so với công thức v5.0 hiện tại (`S1_refit` − `B0_tuned`) | -1638 [-1896, -1372] ❌ | -0.0307 [-0.0357, -0.0255] |

## Lead 3

**Fold A (test giả 2023)**: 20,410 ô-ngày cháy, ngân sách `24,326` FP (B0 ≈ 85.2 cảnh báo/ngày).

| Mô hình | PR-AUC | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|
| `B0_tuned` | 0.1921 | 0.1251 | 0.1684 | **6,763** | 85.2 · 0.218 · 0.331 · 0.188 · 0.284 |
| `S0_tuned` | 0.1904 | 0.1250 | 0.1660 | **6,893** | 80.7 · 0.227 · 0.327 · 0.185 · 0.27 |
| `S1_tuned` | 0.1873 | 0.1220 | 0.1581 | **6,749** | 77.6 · 0.227 · 0.315 · 0.173 · 0.266 |
| `B0_refit` | 0.1917 | 0.1256 | 0.1686 | **6,737** | 75.9 · 0.228 · 0.31 · 0.174 · 0.275 |
| `S0_refit` | 0.1880 | 0.1232 | 0.1594 | **6,793** | 75.2 · 0.231 · 0.311 · 0.175 · 0.262 |
| `S1_refit` | 0.1796 | 0.1176 | 0.1454 | **6,518** | 75.3 · 0.222 · 0.299 · 0.167 · 0.256 |

**Fold B (test giả 2024)**: 19,877 ô-ngày cháy, ngân sách `24,304` FP (B0 ≈ 85.2 cảnh báo/ngày).

| Mô hình | PR-AUC | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|
| `B0_tuned` | 0.1804 | 0.1228 | 0.1585 | **6,535** | 85.2 · 0.212 · 0.329 · 0.191 · 0.284 |
| `S0_tuned` | 0.1823 | 0.1266 | 0.1613 | **6,594** | 101.7 · 0.197 · 0.365 · 0.223 · 0.298 |
| `S1_tuned` | 0.1811 | 0.1242 | 0.1609 | **6,582** | 92.0 · 0.207 · 0.346 · 0.209 · 0.281 |
| `B0_refit` | 0.1822 | 0.1252 | 0.1624 | **6,616** | 88.4 · 0.211 · 0.34 · 0.206 · 0.3 |
| `S0_refit` | 0.1819 | 0.1264 | 0.1607 | **6,612** | 108.2 · 0.192 · 0.378 · 0.236 · 0.319 |
| `S1_refit` | 0.1832 | 0.1269 | 0.1625 | **6,623** | 95.0 · 0.205 · 0.355 · 0.216 · 0.298 |

**Gộp 2023 + 2024** (727 ngày, ngân sách 66.89 FP/ngày):

| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |
|---|---|---|
| Kiến trúc 0,25° (S0) so với công thức v5.0 (`S0_tuned` − `B0_tuned`) | -181 [-500, +98] ≈ | -0.0084 [-0.0136, -0.0030] |
| Kiến trúc 0,25° + nền khí hậu (S1) so với v5.0 (`S1_tuned` − `B0_tuned`) | -158 [-396, +83] ≈ | -0.0065 [-0.0118, -0.0013] |
| Nền khí hậu: S1 so với S0 (`S1_tuned` − `S0_tuned`) | +23 [-114, +176] ≈ | +0.0020 [-0.0002, +0.0039] |
| Refit ×2 (E1) cho công thức v5.0 (`B0_refit` − `B0_tuned`) | +58 [-97, +234] ≈ | -0.0018 [-0.0051, +0.0012] |
| Refit ×2 (E1) cho S0 (`S0_refit` − `S0_tuned`) | -290 [-468, -108] ❌ | -0.0042 [-0.0066, -0.0020] |
| Refit ×2 (E1) cho S1 (`S1_refit` − `S1_tuned`) | -190 [-356, -27] ❌ | -0.0030 [-0.0054, -0.0008] |
| S0 so với v5.0, cả hai đều refit (`S0_refit` − `B0_refit`) | -528 [-820, -241] ❌ | -0.0108 [-0.0156, -0.0058] |
| S1 so với v5.0, cả hai đều refit (`S1_refit` − `B0_refit`) | -406 [-656, -166] ❌ | -0.0076 [-0.0125, -0.0029] |
| TỔNG: S0 refit so với công thức v5.0 hiện tại (`S0_refit` − `B0_tuned`) | -471 [-815, -144] ❌ | -0.0126 [-0.0184, -0.0067] |
| TỔNG: S1 refit so với công thức v5.0 hiện tại (`S1_refit` − `B0_tuned`) | -348 [-685, -55] ❌ | -0.0094 [-0.0149, -0.0039] |

## Ma trận chấp nhận (CI ΔTP > 0 ở cả 3 lead)

| So sánh | Lead 1 | Lead 2 | Lead 3 | Kết luận |
|---|---|---|---|---|
| Kiến trúc 0,25° (S0) so với công thức v5.0 | +306 ✅ | -68 ❌ | -181 ❌ | 1/3 |
| Kiến trúc 0,25° + nền khí hậu (S1) so với v5.0 | -567 ❌ | -1491 ❌ | -158 ❌ | 0/3 |
| Nền khí hậu: S1 so với S0 | -872 ❌ | -1423 ❌ | +23 ❌ | 0/3 |
| Refit ×2 (E1) cho công thức v5.0 | -9 ❌ | -86 ❌ | +58 ❌ | 0/3 |
| Refit ×2 (E1) cho S0 | -7 ❌ | -77 ❌ | -290 ❌ | 0/3 |
| Refit ×2 (E1) cho S1 | -18 ❌ | -147 ❌ | -190 ❌ | 0/3 |
| S0 so với v5.0, cả hai đều refit | +308 ✅ | -59 ❌ | -528 ❌ | 1/3 |
| S1 so với v5.0, cả hai đều refit | -576 ❌ | -1552 ❌ | -406 ❌ | 0/3 |
| TỔNG: S0 refit so với công thức v5.0 hiện tại | +299 ✅ | -145 ❌ | -471 ❌ | 1/3 |
| TỔNG: S1 refit so với công thức v5.0 hiện tại | -584 ❌ | -1638 ❌ | -348 ❌ | 0/3 |

## Thông số các lần chạy

| Job | Số vòng | Hệ số trộn (lgb, lgb_mới, xgb, cat, lr) | alpha | PR tinh chỉnh | Thời gian (s) |
|---|---|---|---|---|---|
| `B0_A_refit` | 1508 | — | — | — | 299.5 |
| `B0_A_tuned` | 754 | — | — | — | 142.3 |
| `B0_B_refit` | 2218 | — | — | — | 377.7 |
| `B0_B_tuned` | 1109 | — | — | — | 254.6 |
| `B0_R_tuned` | 1531 | — | — | — | 235.2 |
| `S0_A_L1_refit` | {'lgb': 2620, 'lgb_fresh': 3310, 'xgb': 3186, 'cat': 4658} | 0.45, 0.37, 0.10, 0.07, 0.00 | 1.0 | — | 521.6 |
| `S0_A_L1_tuned` | {'lgb': 1310, 'lgb_fresh': 1655, 'xgb': 1593, 'cat': 2329} | 0.45, 0.37, 0.10, 0.07, 0.00 | 1.0 | 0.19595 | 235.7 |
| `S0_A_L2_refit` | {'lgb': 1612, 'lgb_fresh': 1794, 'xgb': 1842, 'cat': 2632} | 0.38, 0.29, 0.28, 0.01, 0.00 | 1.0 | — | 297.3 |
| `S0_A_L2_tuned` | {'lgb': 806, 'lgb_fresh': 897, 'xgb': 921, 'cat': 1316} | 0.38, 0.29, 0.28, 0.01, 0.00 | 1.0 | 0.14967 | 233.4 |
| `S0_A_L3_refit` | {'lgb': 960, 'lgb_fresh': 1180, 'xgb': 1078, 'cat': 1326} | 0.47, 0.46, 0.00, 0.00, 0.00 | 1.0 | — | 213.5 |
| `S0_A_L3_tuned` | {'lgb': 480, 'lgb_fresh': 590, 'xgb': 539, 'cat': 663} | 0.47, 0.46, 0.00, 0.00, 0.00 | 1.0 | 0.12526 | 213.3 |
| `S0_B_L1_refit` | {'lgb': 1814, 'lgb_fresh': 3340, 'xgb': 4394, 'cat': 2506} | 0.00, 0.13, 0.73, 0.05, 0.11 | 1.0 | — | 485.8 |
| `S0_B_L1_tuned` | {'lgb': 907, 'lgb_fresh': 1670, 'xgb': 2197, 'cat': 1253} | 0.00, 0.13, 0.73, 0.05, 0.11 | 1.0 | 0.26816 | 295.4 |
| `S0_B_L2_refit` | {'lgb': 1660, 'lgb_fresh': 2302, 'xgb': 1460, 'cat': 1668} | 0.21, 0.64, 0.00, 0.06, 0.15 | 1.0 | — | 237.6 |
| `S0_B_L2_tuned` | {'lgb': 830, 'lgb_fresh': 1151, 'xgb': 730, 'cat': 834} | 0.21, 0.64, 0.00, 0.06, 0.15 | 1.0 | 0.21529 | 229.6 |
| `S0_B_L3_refit` | {'lgb': 1216, 'lgb_fresh': 1196, 'xgb': 888, 'cat': 1440} | 0.81, 0.00, 0.00, 0.00, 0.26 | 1.0 | — | 259.7 |
| `S0_B_L3_tuned` | {'lgb': 608, 'lgb_fresh': 598, 'xgb': 444, 'cat': 720} | 0.81, 0.00, 0.00, 0.00, 0.26 | 1.0 | 0.19198 | 226.9 |
| `S1_A_L1_refit` | {'lgb': 3276, 'lgb_fresh': 3760, 'xgb': 3778, 'cat': 4406} | 0.35, 0.42, 0.18, 0.00, 0.07 | 1.05 | — | 598.2 |
| `S1_A_L1_tuned` | {'lgb': 1638, 'lgb_fresh': 1880, 'xgb': 1889, 'cat': 2203} | 0.35, 0.42, 0.18, 0.00, 0.07 | 1.05 | 0.19602 | 385.2 |
| `S1_A_L2_refit` | {'lgb': 1532, 'lgb_fresh': 1574, 'xgb': 1306, 'cat': 2490} | 0.28, 0.65, 0.00, 0.09, 0.05 | 1.05 | — | 304.0 |
| `S1_A_L2_tuned` | {'lgb': 766, 'lgb_fresh': 787, 'xgb': 653, 'cat': 1245} | 0.28, 0.65, 0.00, 0.09, 0.05 | 1.05 | 0.14879 | 260.5 |
| `S1_A_L3_refit` | {'lgb': 1112, 'lgb_fresh': 1312, 'xgb': 1078, 'cat': 2522} | 0.32, 0.28, 0.05, 0.39, 0.09 | 1.05 | — | 234.0 |
| `S1_A_L3_tuned` | {'lgb': 556, 'lgb_fresh': 656, 'xgb': 539, 'cat': 1261} | 0.32, 0.28, 0.05, 0.39, 0.09 | 1.05 | 0.12972 | 183.7 |
| `S1_B_L1_refit` | {'lgb': 2650, 'lgb_fresh': 3330, 'xgb': 3782, 'cat': 2964} | 0.12, 0.11, 0.65, 0.00, 0.07 | 0.95 | — | 395.4 |
| `S1_B_L1_tuned` | {'lgb': 1325, 'lgb_fresh': 1665, 'xgb': 1891, 'cat': 1482} | 0.12, 0.11, 0.65, 0.00, 0.07 | 0.95 | 0.26758 | 418.3 |
| `S1_B_L2_refit` | {'lgb': 1498, 'lgb_fresh': 1440, 'xgb': 2156, 'cat': 2066} | 0.08, 0.00, 0.76, 0.00, 0.12 | 0.95 | — | 239.9 |
| `S1_B_L2_tuned` | {'lgb': 749, 'lgb_fresh': 720, 'xgb': 1078, 'cat': 1033} | 0.08, 0.00, 0.76, 0.00, 0.12 | 0.95 | 0.21552 | 265.8 |
| `S1_B_L3_refit` | {'lgb': 930, 'lgb_fresh': 1128, 'xgb': 878, 'cat': 1268} | 0.38, 0.35, 0.00, 0.00, 0.25 | 0.9 | — | 211.5 |
| `S1_B_L3_tuned` | {'lgb': 465, 'lgb_fresh': 564, 'xgb': 439, 'cat': 634} | 0.38, 0.35, 0.00, 0.00, 0.25 | 0.9 | 0.19218 | 160.8 |

## Kết luận (viết tay, 22/12/2026)

1. **Tái lập v5.0 đạt:** B0 trên đúng cửa sổ của v5.0 cho val 2024 lead 1 PR-AUC 0,2345, báo cáo gốc 0,2321.
2. **Kiến trúc 0,25° (S0) chỉ thắng ở lead 1:** +306 TP [+113, +490] ở cùng ngân sách FP, PR-AUC +0,011. Lead 2 hòa (−68 [−212, +55]). Lead 3 hơi kém (−181 [−500, +98]; PR −0,008 có ý nghĩa). → **Không đạt điều kiện 3/3 lead.**
3. **Nền khí hậu (S1) làm kém đi rõ rệt** (lead 2: −1.491 TP). Khí hậu cháy đã là một đặc trưng; neo phần dư vào nó chỉ làm mô hình cứng hơn. Bỏ S1.
4. **Refit ×2 (E1) không có lợi ở 0,1°** (B0: −9/−86/+58; S0: −7/−77/−290). Bên 0,25°, refit tăng gấp đôi lượng dữ liệu (1 → 2 năm). Ở đây chỉ thêm khoảng 10% (10 → 11 năm). Điều này khớp với cảnh báo đã ghi ở E1.
5. **Đề xuất tạm thời:** lead 1 dùng S0 (tuned). Lead 2–3 giữ công thức v5.0 (B0). Không refit ×2. Bước tiếp theo: S0 train chung lead 1–3 với lead là một đặc trưng, hoặc thêm B0 làm thành phần thứ 6 của bộ trộn. Sau đó mới thêm dữ liệu con người và NWP thật.

## So với mô hình 0,25° cũ (M1_v5, Test 2025-07 → 2026-11) — chỉ so được tương đối

| | 0,25° M1_v5 (24h, Test thật) | 0,1° S0 lead 1 (test giả 2023 / 2024) |
|---|---|---|
| Số ô | 438 ô rừng (mỗi ô ≈ 770 km²) | 2.793 ô (mỗi ô ≈ 123 km²) |
| Tỉ lệ ô-ngày cháy | 5,77% | 2,00% / 1,97% |
| PR-AUC | 0,476 | 0,269 / 0,243 |
| **Lift (PR-AUC / tỉ lệ cháy)** | **8,3×** | **13,4× / 12,3×** |
| Cảnh báo/ngày (% diện tích) | 31,6 ô (7,2%) ≈ 24.300 km² | 91 / 75 ô (3,3% / 2,7%) ≈ 11.200 / 9.200 km² |
| Precision · recall ở ngưỡng vận hành | 0,415 · 0,519 | 0,256 · 0,419 / 0,265 · 0,360 |

Lưu ý: khác giai đoạn chấm (Test thật so với test giả), khác nhãn (FIRMS sạch mọi VIIRS so với VIIRS vệ tinh chính lớp rừng), khác tập ô (có cổng rừng so với toàn bộ). 48h/72h bên 0,25° là "cháy trong k ngày", còn bên 0,1° là "cháy đúng ngày k", nên chỉ 24h ↔ lead 1 là gần tương đương.
