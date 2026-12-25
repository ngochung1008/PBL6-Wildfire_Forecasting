# LƯỚI 0,1° — v2: TRAIN THẲNG THEO NHÃN 24h/48h/72h (NHƯ 0,25°) + NWP + BỘ TRỘN

- **Nhãn** (giống 0,25°): 24h = cháy ngày t0+1; 48h = cháy bất kỳ ngày nào t0+1..t0+2; 72h = t0+1..t0+3. Chỉ dùng (t0, ô) có nhãn hợp lệ cả k ngày. **Mỗi khung một mô hình riêng.**
- **Fold:** A = train 2012-03→2021, tinh chỉnh 2022, test giả 2023 · B = train →2022, tinh chỉnh 2023, test giả 2024. Một cửa sổ chỉ thuộc một giai đoạn khi cả k ngày nằm trong đó. Test thật (2025→) không dùng.
- **NWP:** thời tiết dự báo cho từng ngày trong cửa sổ = ERA5-Land + sai số lấy từ dự báo Open-Meteo thật năm 2024 (16 ô; sai số t_max lead 1 ≈ 2,2°C). Mô phỏng giống nhau cho train / tinh chỉnh / test giả.
- **KPI:** TP ở ngân sách FP của WB0 (ngưỡng F1 trên năm tinh chỉnh), bootstrap ghép cặp theo ngày gộp 2023 + 2024, trên tập (t0, ô) chung của mọi mô hình.

| Mã | Mô hình |
|---|---|
| `H1` | v1: ghép từng ngày (S0 lead 1 + v5.0 lead 2–3) |
| `WB0` | v5.0 train thẳng theo cửa sổ (không NWP) |
| `WBC` | WB0 + khí hậu cháy của cả cửa sổ (W_clim_ff), không NWP |
| `WBN` | WBC + dự báo thời tiết NWP từng ngày |
| `WBNn` | WBN + gấp 3 mẫu âm (15%) |
| `WBNx` | WBN + gấp 6 mẫu âm (30%) |
| `WSN` | bộ trộn 0,25° + NWP (mẫu âm 5,1%) |

## 24h

**Fold A (test giả 2023)**: 1,013,859 ô-ngày, tỉ lệ cháy 2.01%, ngân sách `23,987` FP.

| Mô hình | PR-AUC | Lift | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · km²/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|---|
| `H1` | 0.2695 | 13.4× | 0.1390 | 0.2949 | **8,413** | 91.9 · 11,304 · 0.256 · 0.42 · 0.22 · 0.447 |
| `WB0` | 0.2672 | 13.3× | 0.1383 | 0.2925 | **8,388** | 89.2 · 10,970 · 0.259 · 0.412 · 0.211 · 0.439 |
| `WBC` | 0.2667 | 13.3× | 0.1377 | 0.2918 | **8,375** | 90.9 · 11,180 · 0.256 · 0.415 · 0.216 · 0.444 |
| `WBN` | 0.2814 | 14.0× | 0.1499 | 0.3143 | **8,650** | 90.9 · 11,186 · 0.264 · 0.428 · 0.241 · 0.478 |
| `WBNn` | 0.2840 | 14.1× | 0.1512 | 0.3172 | **8,709** | 95.7 · 11,768 · 0.259 · 0.442 · 0.251 · 0.491 |
| `WBNx` | 0.2830 | 14.1× | 0.1502 | 0.3165 | **8,727** | 94.5 · 11,619 · 0.26 · 0.438 · 0.249 · 0.487 |
| `WSN` | 0.2824 | 14.1× | 0.1499 | 0.3161 | **8,700** | 93.8 · 11,534 · 0.261 · 0.436 · 0.241 · 0.477 |

**Fold B (test giả 2024)**: 985,929 ô-ngày, tỉ lệ cháy 2.01%, ngân sách `19,664` FP.

| Mô hình | PR-AUC | Lift | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · km²/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|---|
| `H1` | 0.2442 | 12.2× | 0.1392 | 0.2739 | **7,137** | 76.4 · 9,393 · 0.266 · 0.362 · 0.176 · 0.389 |
| `WB0` | 0.2423 | 12.1× | 0.1368 | 0.2708 | **7,081** | 75.8 · 9,319 · 0.265 · 0.358 · 0.175 · 0.393 |
| `WBC` | 0.2428 | 12.1× | 0.1379 | 0.2722 | **7,085** | 77.1 · 9,482 · 0.263 · 0.361 · 0.18 · 0.396 |
| `WBN` | 0.2497 | 12.4× | 0.1419 | 0.2833 | **7,178** | 80.2 · 9,864 · 0.261 · 0.372 · 0.191 · 0.418 |
| `WBNn` | 0.2521 | 12.6× | 0.1436 | 0.2853 | **7,271** | 74.1 · 9,117 · 0.273 · 0.361 · 0.181 · 0.407 |
| `WBNx` | 0.2546 | 12.7× | 0.1462 | 0.2886 | **7,326** | 63.3 · 7,792 · 0.294 · 0.332 · 0.159 · 0.379 |
| `WSN` | 0.2524 | 12.6× | 0.1453 | 0.2873 | **7,292** | 73.7 · 9,062 · 0.275 · 0.362 · 0.182 · 0.402 |

**Gộp 2023 + 2024** (716 ngày, ngân sách 60.97 FP/ngày):

| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |
|---|---|---|
| Train thẳng theo cửa sổ so với ghép từng ngày (cùng đặc trưng, không NWP) (`WB0` − `H1`) | -23 [-145, +112] ≈ | -0.0012 [-0.0030, +0.0003] |
| Thêm khí hậu cháy của cả cửa sổ (`WBC` − `WB0`) | +4 [-104, +93] ≈ | -0.0005 [-0.0015, +0.0005] |
| Thêm dự báo thời tiết NWP (riêng phần NWP) (`WBN` − `WBC`) | +355 [+200, +535] ✅ | +0.0117 [+0.0084, +0.0156] |
| Gấp 3 mẫu âm (`WBNn` − `WBN`) | +124 [+37, +221] ✅ | +0.0023 [+0.0011, +0.0036] |
| Gấp 6 so với gấp 3 mẫu âm (`WBNx` − `WBNn`) | +71 [-10, +156] ≈ | -0.0001 [-0.0015, +0.0013] |
| Bộ trộn 0,25° + NWP so với LightGBM + NWP + gấp 3 mẫu âm (`WSN` − `WBNn`) | -31 [-153, +87] ≈ | -0.0009 [-0.0026, +0.0007] |
| TỔNG: WBNn so với v1 (bản đã báo trước) (`WBNn` − `H1`) | +461 [+282, +634] ✅ | +0.0122 [+0.0089, +0.0163] |
| TỔNG: WBNx so với v1 (`WBNx` − `H1`) | +533 [+365, +719] ✅ | +0.0122 [+0.0091, +0.0158] |
| TỔNG: WBNx so với v5.0 train thẳng (`WBNx` − `WB0`) | +555 [+400, +707] ✅ | +0.0134 [+0.0101, +0.0168] |

## 48h

**Fold A (test giả 2023)**: 1,013,859 ô-ngày, tỉ lệ cháy 3.58%, ngân sách `33,703` FP.

| Mô hình | PR-AUC | Lift | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · km²/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|---|
| `H1` | 0.3410 | 9.5× | 0.2134 | 0.3384 | **15,962** | 135.2 · 16,628 · 0.323 · 0.438 · 0.271 · 0.433 |
| `WB0` | 0.3381 | 9.5× | 0.2130 | 0.3373 | **16,086** | 137.2 · 16,871 · 0.323 · 0.444 · 0.284 · 0.435 |
| `WBC` | 0.3393 | 9.5× | 0.2129 | 0.3380 | **16,067** | 152.0 · 18,693 · 0.308 · 0.468 · 0.308 · 0.465 |
| `WBN` | 0.3698 | 10.3× | 0.2400 | 0.3867 | **17,120** | 159.4 · 19,610 · 0.316 · 0.505 · 0.357 · 0.533 |
| `WBNn` | 0.3719 | 10.4× | 0.2427 | 0.3893 | **17,221** | 150.2 · 18,471 · 0.327 · 0.492 · 0.346 · 0.519 |
| `WBNx` | 0.3717 | 10.4× | 0.2415 | 0.3888 | **17,189** | 158.1 · 19,444 · 0.319 · 0.504 · 0.359 · 0.534 |
| `WSN` | 0.3686 | 10.3× | 0.2381 | 0.3840 | **17,018** | 139.8 · 17,194 · 0.335 · 0.469 · 0.315 · 0.486 |

**Fold B (test giả 2024)**: 985,929 ô-ngày, tỉ lệ cháy 3.62%, ngân sách `34,266` FP.

| Mô hình | PR-AUC | Lift | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · km²/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|---|
| `H1` | 0.3290 | 9.1× | 0.2186 | 0.3287 | **15,803** | 146.9 · 18,072 · 0.31 · 0.45 · 0.299 · 0.434 |
| `WB0` | 0.3292 | 9.1× | 0.2187 | 0.3301 | **15,681** | 141.5 · 17,404 · 0.314 · 0.439 · 0.29 · 0.422 |
| `WBC` | 0.3299 | 9.1× | 0.2196 | 0.3318 | **15,687** | 133.1 · 16,373 · 0.323 · 0.426 · 0.277 · 0.412 |
| `WBN` | 0.3486 | 9.6× | 0.2386 | 0.3649 | **16,457** | 141.1 · 17,356 · 0.327 · 0.457 · 0.317 · 0.466 |
| `WBNn` | 0.3537 | 9.8× | 0.2423 | 0.3697 | **16,534** | 128.2 · 15,773 · 0.344 · 0.436 · 0.297 · 0.453 |
| `WBNx` | 0.3544 | 9.8× | 0.2423 | 0.3695 | **16,574** | 143.3 · 17,622 · 0.327 · 0.463 · 0.325 · 0.475 |
| `WSN` | 0.3490 | 9.6× | 0.2375 | 0.3653 | **16,424** | 128.4 · 15,795 · 0.342 · 0.435 · 0.29 · 0.442 |

**Gộp 2023 + 2024** (716 ngày, ngân sách 94.93 FP/ngày):

| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |
|---|---|---|
| Train thẳng theo cửa sổ so với ghép từng ngày (cùng đặc trưng, không NWP) (`WB0` − `H1`) | +31 [-153, +208] ≈ | -0.0000 [-0.0022, +0.0020] |
| Thêm khí hậu cháy của cả cửa sổ (`WBC` − `WB0`) | +61 [-70, +180] ≈ | +0.0007 [-0.0002, +0.0016] |
| Thêm dự báo thời tiết NWP (riêng phần NWP) (`WBN` − `WBC`) | +1816 [+1442, +2216] ✅ | +0.0237 [+0.0199, +0.0277] |
| Gấp 3 mẫu âm (`WBNn` − `WBN`) | +199 [+43, +361] ✅ | +0.0056 [+0.0040, +0.0070] |
| Gấp 6 so với gấp 3 mẫu âm (`WBNx` − `WBNn`) | -64 [-210, +63] ≈ | -0.0001 [-0.0010, +0.0007] |
| Bộ trộn 0,25° + NWP so với LightGBM + NWP + gấp 3 mẫu âm (`WSN` − `WBNn`) | -355 [-546, -183] ❌ | -0.0048 [-0.0064, -0.0032] |
| TỔNG: WBNn so với v1 (bản đã báo trước) (`WBNn` − `H1`) | +2106 [+1673, +2521] ✅ | +0.0299 [+0.0252, +0.0348] |
| TỔNG: WBNx so với v1 (`WBNx` − `H1`) | +2042 [+1634, +2465] ✅ | +0.0298 [+0.0251, +0.0345] |
| TỔNG: WBNx so với v5.0 train thẳng (`WBNx` − `WB0`) | +2011 [+1608, +2452] ✅ | +0.0298 [+0.0256, +0.0342] |

## 72h

**Fold A (test giả 2023)**: 1,013,859 ô-ngày, tỉ lệ cháy 4.97%, ngân sách `43,552` FP.

| Mô hình | PR-AUC | Lift | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · km²/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|---|
| `H1` | 0.3840 | 7.7× | 0.2643 | 0.3623 | **23,645** | 186.9 · 22,989 · 0.35 · 0.472 · 0.332 · 0.453 |
| `WB0` | 0.3857 | 7.8× | 0.2671 | 0.3661 | **23,772** | 185.5 · 22,812 · 0.353 · 0.472 · 0.332 · 0.451 |
| `WBC` | 0.3836 | 7.7× | 0.2648 | 0.3616 | **23,679** | 190.7 · 23,453 · 0.347 · 0.477 · 0.336 · 0.453 |
| `WBN` | 0.4212 | 8.5× | 0.2990 | 0.4256 | **25,635** | 198.7 · 24,438 · 0.362 · 0.519 · 0.396 · 0.542 |
| `WBNn` | 0.4243 | 8.5× | 0.3026 | 0.4285 | **25,769** | 200.3 · 24,637 · 0.363 · 0.524 · 0.402 · 0.547 |
| `WBNx` | 0.4243 | 8.5× | 0.3036 | 0.4287 | **25,773** | 201.6 · 24,802 · 0.361 · 0.525 · 0.402 · 0.546 |
| `WSN` | 0.4203 | 8.5× | 0.2984 | 0.4226 | **25,505** | 196.5 · 24,173 · 0.364 · 0.515 · 0.388 · 0.533 |

**Fold B (test giả 2024)**: 985,929 ô-ngày, tỉ lệ cháy 5.04%, ngân sách `46,072` FP.

| Mô hình | PR-AUC | Lift | PR cháy mới | PR miền Bắc | TP @ ngân sách | Vận hành: cảnh báo/ngày · km²/ngày · prec · recall · recall mới · recall Bắc |
|---|---|---|---|---|---|---|
| `H1` | 0.3792 | 7.5× | 0.2715 | 0.3529 | **23,936** | 199.5 · 24,541 · 0.341 · 0.483 · 0.353 · 0.447 |
| `WB0` | 0.3818 | 7.6× | 0.2740 | 0.3540 | **24,000** | 198.5 · 24,416 · 0.343 · 0.483 · 0.354 · 0.444 |
| `WBC` | 0.3816 | 7.6× | 0.2742 | 0.3551 | **24,041** | 196.3 · 24,149 · 0.345 · 0.481 · 0.349 · 0.441 |
| `WBN` | 0.4112 | 8.2× | 0.3053 | 0.4086 | **25,536** | 175.3 · 21,562 · 0.382 · 0.476 · 0.358 · 0.475 |
| `WBNn` | 0.4144 | 8.2× | 0.3081 | 0.4133 | **25,675** | 179.3 · 22,058 · 0.38 · 0.484 · 0.367 · 0.487 |
| `WBNx` | 0.4144 | 8.2× | 0.3085 | 0.4127 | **25,711** | 173.8 · 21,377 · 0.385 · 0.475 · 0.357 · 0.475 |
| `WSN` | 0.4126 | 8.2× | 0.3058 | 0.4110 | **25,513** | 182.6 · 22,460 · 0.376 · 0.487 · 0.364 · 0.482 |

**Gộp 2023 + 2024** (716 ngày, ngân sách 125.17 FP/ngày):

| So sánh | ΔTP [CI 95%] | ΔPR-AUC [CI 95%] |
|---|---|---|
| Train thẳng theo cửa sổ so với ghép từng ngày (cùng đặc trưng, không NWP) (`WB0` − `H1`) | +335 [+95, +563] ✅ | +0.0045 [+0.0026, +0.0063] |
| Thêm khí hậu cháy của cả cửa sổ (`WBC` − `WB0`) | -71 [-232, +86] ≈ | -0.0007 [-0.0015, +0.0001] |
| Thêm dự báo thời tiết NWP (riêng phần NWP) (`WBN` − `WBC`) | +3500 [+2934, +4110] ✅ | +0.0320 [+0.0275, +0.0369] |
| Gấp 3 mẫu âm (`WBNn` − `WBN`) | +281 [+102, +470] ✅ | +0.0053 [+0.0040, +0.0067] |
| Gấp 6 so với gấp 3 mẫu âm (`WBNx` − `WBNn`) | -10 [-152, +134] ≈ | +0.0004 [-0.0005, +0.0012] |
| Bộ trộn 0,25° + NWP so với LightGBM + NWP + gấp 3 mẫu âm (`WSN` − `WBNn`) | -422 [-633, -193] ❌ | -0.0037 [-0.0052, -0.0024] |
| TỔNG: WBNn so với v1 (bản đã báo trước) (`WBNn` − `H1`) | +4044 [+3397, +4762] ✅ | +0.0411 [+0.0359, +0.0464] |
| TỔNG: WBNx so với v1 (`WBNx` − `H1`) | +4033 [+3358, +4725] ✅ | +0.0415 [+0.0364, +0.0467] |
| TỔNG: WBNx so với v5.0 train thẳng (`WBNx` − `WB0`) | +3699 [+3096, +4285] ✅ | +0.0370 [+0.0323, +0.0420] |

## Ma trận chấp nhận (CI ΔTP > 0 ở cả 3 khung)

| So sánh | 24h | 48h | 72h | Kết luận |
|---|---|---|---|---|
| Train thẳng theo cửa sổ so với ghép từng ngày (cùng đặc trưng, không NWP) | -23 ≈ | +31 ≈ | +335 ✅ | 1/3 |
| Thêm khí hậu cháy của cả cửa sổ | +4 ≈ | +61 ≈ | -71 ≈ | 0/3 |
| Thêm dự báo thời tiết NWP (riêng phần NWP) | +355 ✅ | +1816 ✅ | +3500 ✅ | **ĐẠT** |
| Gấp 3 mẫu âm | +124 ✅ | +199 ✅ | +281 ✅ | **ĐẠT** |
| Gấp 6 so với gấp 3 mẫu âm | +71 ≈ | -64 ≈ | -10 ≈ | 0/3 |
| Bộ trộn 0,25° + NWP so với LightGBM + NWP + gấp 3 mẫu âm | -31 ≈ | -355 ❌ | -422 ❌ | 0/3 |
| TỔNG: WBNn so với v1 (bản đã báo trước) | +461 ✅ | +2106 ✅ | +4044 ✅ | **ĐẠT** |
| TỔNG: WBNx so với v1 | +533 ✅ | +2042 ✅ | +4033 ✅ | **ĐẠT** |
| TỔNG: WBNx so với v5.0 train thẳng | +555 ✅ | +2011 ✅ | +3699 ✅ | **ĐẠT** |

## So với 0,25° cũ (cùng định nghĩa nhãn)

0,25° = M1_v5 (có NWP) trên Test thật 2025-07 → 2026-11, 445 ô rừng. 0,1° = test giả 2023 / 2024.

| Khung | Mô hình | Tỉ lệ cháy | PR-AUC | Lift | PR cháy mới | Cảnh báo/ngày | km²/ngày | Precision | Recall |
|---|---|---|---|---|---|---|---|---|---|
| 24h | 0,25° M1_v5 | 5.68% | 0.476 | 8.4× | 0.215 | 31.6 | 24,320 | 0.415 | 0.519 |
| 24h | 0,1° H1 | 2.01% / 2.01% | 0.269 / 0.244 | 13.4× / 12.2× | 0.139 / 0.139 | 91.9 / 76.4 | 11,304 / 9,393 | 0.256 / 0.266 | 0.42 / 0.362 |
| 24h | 0,1° WBNn | 2.01% / 2.01% | 0.284 / 0.252 | 14.1× / 12.6× | 0.151 / 0.144 | 95.7 / 74.1 | 11,768 / 9,117 | 0.259 / 0.273 | 0.442 / 0.361 |
| 24h | 0,1° WBNx | 2.01% / 2.01% | 0.283 / 0.255 | 14.1× / 12.7× | 0.150 / 0.146 | 94.5 / 63.3 | 11,619 / 7,792 | 0.26 / 0.294 | 0.438 / 0.332 |
| 48h | 0,25° M1_v5 | 9.38% | 0.557 | 5.9× | 0.326 | 55.3 | 42,573 | 0.454 | 0.601 |
| 48h | 0,1° H1 | 3.58% / 3.62% | 0.341 / 0.329 | 9.5× / 9.1× | 0.213 / 0.219 | 135.2 / 146.9 | 16,628 / 18,072 | 0.323 / 0.31 | 0.438 / 0.45 |
| 48h | 0,1° WBNn | 3.58% / 3.62% | 0.372 / 0.354 | 10.4× / 9.8× | 0.243 / 0.242 | 150.2 / 128.2 | 18,471 / 15,773 | 0.327 / 0.344 | 0.492 / 0.436 |
| 48h | 0,1° WBNx | 3.58% / 3.62% | 0.372 / 0.354 | 10.4× / 9.8× | 0.242 / 0.242 | 158.1 / 143.3 | 19,444 / 17,622 | 0.319 / 0.327 | 0.504 / 0.463 |
| 72h | 0,25° M1_v5 | 12.44% | 0.598 | 4.8× | 0.393 | 68.6 | 52,844 | 0.495 | 0.613 |
| 72h | 0,1° H1 | 4.97% / 5.04% | 0.384 / 0.379 | 7.7× / 7.5× | 0.264 / 0.272 | 186.9 / 199.5 | 22,989 / 24,541 | 0.35 / 0.341 | 0.472 / 0.483 |
| 72h | 0,1° WBNn | 4.97% / 5.04% | 0.424 / 0.414 | 8.5× / 8.2× | 0.303 / 0.308 | 200.3 / 179.3 | 24,637 / 22,058 | 0.363 / 0.38 | 0.524 / 0.484 |
| 72h | 0,1° WBNx | 4.97% / 5.04% | 0.424 / 0.414 | 8.5× / 8.2× | 0.304 / 0.308 | 201.6 / 173.8 | 24,802 / 21,377 | 0.361 / 0.385 | 0.525 / 0.475 |

## Thông số các job

| Job | Số vòng | Hệ số trộn | PR tinh chỉnh | PR test giả | Thời gian (s) | Top 5 đặc trưng (gain) |
|---|---|---|---|---|---|---|
| `WB0_A_24h` | 834 | — | — | 0.26679 | 71.8 | anyf_3d 0.10, T_clim_ff 0.08, nb1_ff_1d 0.05, days_since_anyf 0.05, r_cell_vs_reg_clim 0.05 |
| `WBC_A_24h` | 887 | — | — | 0.26622 | 81.6 | anyf_3d 0.09, W_clim_ff 0.07, t0_clim_ff 0.06, days_since_anyf 0.05, frp_7d_log 0.05 |
| `WBN_A_24h` | 1443 | — | — | 0.2809 | 116.3 | anyf_3d 0.10, days_since_ff 0.06, T_clim_ff_nb1 0.06, nb1_ff_1d 0.05, ff_30d 0.05 |
| `WBNn_A_24h` | 1427 | — | — | 0.2835 | 320.3 | anyf_3d 0.09, T_clim_ff 0.07, T_clim_ff_nb1 0.05, t0_clim_ff 0.05, T_clim_vall 0.05 |
| `WBNx_A_24h` | 1727 | — | — | 0.2825 | 419.9 | anyf_3d 0.11, T_clim_vall 0.07, W_clim_ff 0.06, T_clim_ff 0.05, T_clim_ff_nb1 0.05 |
| `WSN_A_24h` | {'lgb': 1482, 'lgb_fresh': 2244, 'xgb': 1971, 'cat': 2541} | 0.14, 0.60, 0.25, 0.00, 0.00 | 0.20921 | 0.2819 | 253.9 | T_clim_ff 0.18, t0_clim_ff 0.14, days_since_anyf 0.09, W_clim_ff 0.09, nb1_ff_1d 0.06 |
| `WB0_B_24h` | 855 | — | — | 0.24131 | 104.9 | anyf_3d 0.10, t0_clim_ff 0.07, T_clim_ff 0.05, nb1_ff_1d 0.05, ff_7d 0.05 |
| `WBC_B_24h` | 1105 | — | — | 0.24175 | 113.8 | anyf_3d 0.09, ff_3d 0.06, T_clim_ff 0.06, W_clim_ff 0.05, T_clim_vall 0.05 |
| `WBN_B_24h` | 765 | — | — | 0.24886 | 90.2 | anyf_3d 0.10, t0_clim_ff 0.06, frp_7d_log 0.05, days_since_ff 0.04, r_cell_vs_reg_clim 0.04 |
| `WBNn_B_24h` | 842 | — | — | 0.2512 | 158.2 | anyf_3d 0.12, nb1_ff_1d 0.07, T_clim_ff 0.06, T_clim_ff_nb1 0.06, r_cell_vs_reg_clim 0.04 |
| `WBNx_B_24h` | 1455 | — | — | 0.25373 | 301.3 | anyf_3d 0.10, T_clim_ff_nb1 0.07, nb1_ff_1d 0.05, ff_30d 0.05, t0_clim_ff 0.04 |
| `WSN_B_24h` | {'lgb': 1425, 'lgb_fresh': 2088, 'xgb': 2037, 'cat': 2524} | 0.08, 0.66, 0.10, 0.04, 0.13 | 0.28321 | 0.25161 | 320.3 | T_clim_ff 0.19, t0_clim_ff 0.12, days_since_anyf 0.10, W_clim_ff 0.08, nb1_ff_1d 0.06 |
| `WB0_A_48h` | 965 | — | — | 0.33777 | 90.0 | T_clim_vall 0.12, anyf_3d 0.07, T_clim_ff 0.06, t0_clim_ff 0.05, r_cell_vs_reg_clim 0.04 |
| `WBC_A_48h` | 831 | — | — | 0.33899 | 130.1 | W_clim_ff 0.11, T_clim_ff 0.08, anyf_3d 0.07, t0_clim_ff 0.05, days_since_ff 0.05 |
| `WBN_A_48h` | 1133 | — | — | 0.36937 | 142.8 | W_clim_ff 0.09, t0_clim_ff 0.08, T_clim_vall 0.05, anyf_3d 0.04, T_clim_ff_nb1 0.04 |
| `WBNn_A_48h` | 1810 | — | — | 0.37155 | 304.3 | W_clim_ff 0.12, T_clim_ff_nb1 0.07, t0_clim_ff 0.05, anyf_3d 0.05, frp_7d_log 0.04 |
| `WBNx_A_48h` | 1737 | — | — | 0.37132 | 433.8 | W_clim_ff 0.11, t0_clim_ff 0.08, T_clim_ff_nb1 0.06, T_clim_vall 0.05, ff_30d 0.04 |
| `WSN_A_48h` | {'lgb': 1632, 'lgb_fresh': 1868, 'xgb': 1854, 'cat': 2184} | 0.49, 0.00, 0.50, 0.00, 0.00 | 0.29305 | 0.36826 | 610.9 | W_clim_ff 0.25, t0_clim_ff 0.14, T_clim_ff 0.06, T_clim_vall 0.05, days_since_anyf 0.05 |
| `WB0_B_48h` | 1208 | — | — | 0.32841 | 126.2 | T_clim_ff 0.10, T_clim_vall 0.09, T_clim_ff_nb1 0.07, anyf_3d 0.05, days_since_ff 0.05 |
| `WBC_B_48h` | 1327 | — | — | 0.32909 | 165.9 | W_clim_ff 0.12, T_clim_ff 0.07, anyf_3d 0.06, t0_clim_ff 0.05, T_clim_ff_nb1 0.04 |
| `WBN_B_48h` | 2684 | — | — | 0.34793 | 194.9 | T_clim_vall 0.08, W_clim_ff 0.07, days_since_ff 0.04, nb1_ff_1d 0.04, T_clim_ff_nb1 0.04 |
| `WBNn_B_48h` | 2134 | — | — | 0.35308 | 455.8 | W_clim_ff 0.12, ff_3d 0.05, T_clim_ff_nb1 0.05, T_clim_ff 0.05, t0_clim_ff 0.04 |
| `WBNx_B_48h` | 2397 | — | — | 0.35386 | 633.8 | t0_clim_ff 0.07, W_clim_ff 0.07, anyf_3d 0.05, T_clim_ff 0.05, T_clim_ff_nb1 0.04 |
| `WSN_B_48h` | {'lgb': 1670, 'lgb_fresh': 2864, 'xgb': 2577, 'cat': 2527} | 0.33, 0.38, 0.11, 0.09, 0.09 | 0.37163 | 0.34832 | 619.1 | W_clim_ff 0.22, t0_clim_ff 0.17, T_clim_ff 0.06, nb1_ff_1d 0.05, days_since_anyf 0.05 |
| `WB0_A_72h` | 510 | — | — | 0.38566 | 72.3 | T_clim_ff_nb1 0.09, r_cell_vs_reg_clim 0.06, T_clim_ff 0.06, t0_clim_ff 0.06, days_since_anyf 0.05 |
| `WBC_A_72h` | 442 | — | — | 0.38363 | 60.9 | W_clim_ff 0.16, t0_clim_ff 0.08, T_clim_vall 0.07, days_since_ff 0.05, r_cell_vs_reg_clim 0.05 |
| `WBN_A_72h` | 939 | — | — | 0.42124 | 123.4 | W_clim_ff 0.10, t0_clim_ff 0.09, T_clim_ff_nb1 0.08, anyf_3d 0.07, days_since_ff 0.05 |
| `WBNn_A_72h` | 1607 | — | — | 0.42425 | 323.5 | W_clim_ff 0.14, T_clim_ff_nb1 0.11, T_clim_vall 0.05, days_since_anyf 0.04, t0_clim_ff 0.04 |
| `WBNx_A_72h` | 1371 | — | — | 0.42434 | 386.5 | W_clim_ff 0.13, T_clim_ff_nb1 0.09, t0_clim_ff 0.05, T_clim_ff 0.05, T_clim_vall 0.05 |
| `WSN_A_72h` | {'lgb': 1059, 'lgb_fresh': 1690, 'xgb': 1194, 'cat': 1364} | 0.41, 0.49, 0.10, 0.00, 0.00 | 0.34207 | 0.42033 | 280.8 | W_clim_ff 0.26, t0_clim_ff 0.10, T_clim_vall 0.08, T_clim_ff 0.08, ff_30d 0.04 |
| `WB0_B_72h` | 1148 | — | — | 0.38183 | 110.1 | T_clim_vall 0.11, anyf_3d 0.07, t0_clim_ff 0.07, T_clim_ff_nb1 0.06, days_since_ff 0.06 |
| `WBC_B_72h` | 870 | — | — | 0.38165 | 117.0 | W_clim_ff 0.14, T_clim_ff_nb1 0.08, days_since_anyf 0.06, T_clim_vall 0.06, t0_clim_ff 0.06 |
| `WBN_B_72h` | 3054 | — | — | 0.41116 | 300.8 | W_clim_ff 0.09, T_clim_ff_nb1 0.08, anyf_3d 0.06, t0_clim_ff 0.05, T_clim_vall 0.04 |
| `WBNn_B_72h` | 1995 | — | — | 0.41442 | 405.1 | W_clim_ff 0.14, T_clim_vall 0.07, T_clim_ff_nb1 0.06, t0_clim_ff 0.05, T_clim_ff 0.04 |
| `WBNx_B_72h` | 2169 | — | — | 0.41441 | 646.7 | W_clim_ff 0.12, T_clim_ff_nb1 0.10, T_clim_ff 0.05, T_clim_vall 0.04, d_persist_x_season 0.04 |
| `WSN_B_72h` | {'lgb': 2722, 'lgb_fresh': 1118, 'xgb': 2488, 'cat': 2849} | 0.57, 0.00, 0.15, 0.21, 0.08 | 0.42634 | 0.41263 | 760.6 | W_clim_ff 0.23, t0_clim_ff 0.09, T_clim_vall 0.07, T_clim_ff 0.07, days_since_anyf 0.04 |

## Kế hoạch v2 (đặt ra trước khi chạy, 22/12/2026)

Mục tiêu: tăng số ô đúng ở cùng số ô báo nhầm, cho cả 3 khung, theo đúng kiểu train của 0,25°.

| # | Đòn bẩy | Loại | Lý do chọn | Kết quả |
|---|---|---|---|---|
| 1 | Train thẳng 3 mô hình trên nhãn cửa sổ 24h/48h/72h | Nhãn | Giống hệt cách 0,25°; mô hình tự học cấu trúc cửa sổ | Ngang cách ghép (1/3 khung) |
| 2 | Dự báo thời tiết NWP từng ngày trong cửa sổ (sai số thật của Open-Meteo 2024) | Dữ liệu | v1 chưa dùng NWP; 0,25° có NWP; model card vnfire: NWP +0,04–0,07 PR-AUC | **Thắng lớn cả 3 khung** |
| 3 | Khí hậu cháy của cả cửa sổ `W_clim_ff` | Dữ liệu | Nhãn cửa sổ có tỉ lệ cháy theo k ngày | Không tác dụng (đã có trong các đặc trưng khí hậu) |
| 4 | Gấp 3 / gấp 6 mẫu âm (5,1% → 15% / 30%) | Mô hình | Mỗi khung một mô hình nên dữ liệu ít hơn mô hình chung | Gấp 3 thắng cả 3 khung; gấp 6 không thêm gì |
| 5 | Bộ trộn 0,25° (5 thành phần) trên bộ đặc trưng có NWP | Mô hình | Bên 0,25° thắng; v1 thắng ở lead 1 | Thua một LightGBM gấp 3 mẫu âm ở 48h/72h |

Không thử lại (đã âm tính trước đó): nền khí hậu S1, refit ×2, nhãn mở rộng mọi vệ tinh (E4 vnfire), stacking L2 (E5).

## Kết luận (viết tay, 22/12/2026)

1. **Mô hình chọn cho v2: `WBNn`.** Gồm 3 LightGBM 'regularised' (một mô hình mỗi khung), train thẳng trên nhãn 24h/48h/72h, thêm NWP từng ngày, mẫu âm 15%. **Đạt điều kiện ở cả 3 khung** so với v1 và so với v5.0 train thẳng.
   - So với v1: **+461 / +2.106 / +4.044 ô đúng** ở cùng số ô báo nhầm, tương đương +3,0% / +6,6% / +8,5%.
   - PR-AUC: 24h 0,269/0,244 → **0,284/0,252**; 48h 0,341/0,329 → **0,372/0,354**; 72h 0,384/0,379 → **0,424/0,414**.
   - `WBNx` (gấp 6 mẫu âm) cho kết quả như nhau, nên chọn `WBNn` vì nhẹ hơn.
2. **Gần như toàn bộ phần tăng đến từ NWP:** +355 / +1.816 / +3.500 ô đúng. NWP giúp nhiều hơn ở khung dài, vì mưa hay nắng của 2–3 ngày tới quyết định lửa có bùng hay không. Thêm mẫu âm góp phần nhỏ nhưng chắc chắn: +124 / +199 / +281.
3. **Train thẳng theo cửa sổ không hơn cách ghép từng ngày** khi cùng đặc trưng (chỉ thắng ở 72h, +335). Cách train của 0,25° không phải lý do 0,25° mạnh hơn. Lý do là 0,25° có NWP, còn v1 thì chưa.
4. **Bộ trộn 5 thành phần không còn lợi khi đã có NWP:** thua 355–422 ô đúng ở 48h/72h. Vì vậy chọn mô hình đơn, nhanh và dễ triển khai hơn.
5. **So với 0,25° (cùng định nghĩa nhãn):** lift của 0,1° cao hơn ở cả 3 khung (14× / 10× / 8,4×, so với 8,4× / 5,9× / 4,8×). Diện tích cảnh báo mỗi ngày chỉ khoảng **40–45%** (9–12k / 16–18k / 22–25k km², so với 24k / 43k / 53k km²). Precision tuyệt đối vẫn thấp hơn (0,26–0,27 / 0,33–0,34 / 0,36–0,38, so với 0,42 / 0,45 / 0,50) do ô nhỏ có tỉ lệ cháy chỉ khoảng 2/5. Recall ở ngưỡng F1 là 0,36–0,44 / 0,44–0,49 / 0,48–0,52, so với 0,52 / 0,60 / 0,61.
6. **Giới hạn:** NWP trên test giả là **mô phỏng** (ERA5 + sai số thật lấy từ 16 ô năm 2024). Lần chấm trên dự báo thật của vnfire (16 ô, 2025–2026) cho thấy phần tăng giữ được, thậm chí lớn hơn. Dù vậy, cần kiểm lại trên Test thật với dự báo thật cho toàn bộ 2.793 ô.

## Bước tiếp theo đề xuất (theo thứ tự lợi ích dự kiến)

1. **Dự báo thời tiết thật cho toàn bộ 2.793 ô, thêm mây và bức xạ buổi chiều.** Ở 0,25°, nhóm `nwp_aft_cloud / swrad` chiếm khoảng 34% gain của mô hình 24h, mà NWP hiện tại chưa có nhóm này. Việc này cần tải lưu trữ dự báo lịch sử của Open-Meteo, là việc I/O nặng nên chạy trên Modal CPU.
2. **Bổ sung dữ liệu con người** cho 0,1°: điểm dân cư OSM, mép rừng WorldCover 10 m, cờ mùa đốt / sau Tết, các tương tác.
3. **Ngưỡng theo vùng** khi vận hành, để tăng recall miền Bắc và cháy mới.
4. **Chốt:** train lại `WBNn` trên dữ liệu ≤ 2024, chấm **một lần** trên Test thật 2025 → 2026-12 với NWP thật, rồi so với tiêu chí bàn giao.
