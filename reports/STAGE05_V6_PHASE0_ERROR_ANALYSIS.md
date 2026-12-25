# STAGE 05 v6 — PHASE 0: GIẢI PHẪU LỖI CỦA CHAMPION v5.6 (M1 FIRMS / M2 UNION)

- **Nguồn quan sát vệ tinh (phía nhãn):** MOD14A1/MYD14A1 FireMask clear fraction (max Terra, Aqua) — ô-ngày coi là *quan sát được* nếu tỷ lệ pixel quang ≥ `30%`.
- **Lưới:** `866` ngày × `460` ô (Val `2024-07-01..2025-06-30` + Test `2025-07-01..2026-11-13`).
- Prediction được **replay chính xác** từ `models/fusion_v56/multimodal_fusion_v56.joblib` (PR-AUC khớp metrics đã công bố, |Δ| < 2e-5).
- Phân tích trên Test chỉ dùng để **chẩn đoán**; mọi quyết định thiết kế v6 lấy trên Val/CV folds.
- **Giới hạn dữ liệu:** Planetary Computer thiếu granule `MOD14A1/MYD14A1` từ `2025-07` đến giữa `2025-11` (mùa mưa miền Bắc); ô-ngày thiếu dữ liệu được coi là *quan sát được* (thận trọng → nhóm `obscured` có thể bị đếm thiếu ở đầu Test, không bị thổi phồng).

## 1. Ảnh hưởng của khả năng quan sát lên chính nhãn FIRMS (24h)

| Split | Nhóm | Ngày đích | Mưa NWP t+1 | N | P(FIRMS=1) |
|---|---|---|---|---:|---:|
| `val` | persistent | observable | any_rain | 24,068 | 0.245 |
| `val` | persistent | observable | nwp_rain_t1_lt1mm | 16,888 | 0.2833 |
| `val` | persistent | obscured | any_rain | 1,197 | 0.0217 |
| `val` | persistent | obscured | nwp_rain_t1_lt1mm | 290 | 0.0172 |
| `val` | fresh | observable | any_rain | 116,675 | 0.0466 |
| `val` | fresh | observable | nwp_rain_t1_lt1mm | 63,763 | 0.0642 |
| `val` | fresh | obscured | any_rain | 17,930 | 0.0025 |
| `val` | fresh | obscured | nwp_rain_t1_lt1mm | 3,301 | 0.0036 |
| `val` | *tỷ lệ ô-ngày bị che* | | | | **12.0%** |
| `test` | persistent | observable | any_rain | 23,187 | 0.2691 |
| `test` | persistent | observable | nwp_rain_t1_lt1mm | 13,737 | 0.354 |
| `test` | persistent | obscured | any_rain | 771 | 0.0415 |
| `test` | persistent | obscured | nwp_rain_t1_lt1mm | 90 | 0.1 |
| `test` | fresh | observable | any_rain | 117,519 | 0.0412 |
| `test` | fresh | observable | nwp_rain_t1_lt1mm | 43,295 | 0.0736 |
| `test` | fresh | obscured | any_rain | 14,905 | 0.0023 |
| `test` | fresh | obscured | nwp_rain_t1_lt1mm | 707 | 0.0057 |
| `test` | *tỷ lệ ô-ngày bị che* | | | | **7.1%** |

## Horizon `24h`

*Kiểm tra định nghĩa nhãn (cửa sổ ngày ⇔ nhãn 24h): khớp `100.0000%`*

### M1_v5_CleanBase (FIRMS)

| Split | Tầng | Ngưỡng | Cảnh báo | TP | FP | FN | FP đang cháy / mới | Prec FIRMS | Prec dung sai* | Prec dung sai, bỏ ô bị che |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `val` | `WATCH` | 0.2285 | 14,240 | 5,929 | 8,311 | 5,470 | 5,373 / 2,938 | 41.64% | 89.84% | 90.07% |
| `val` | `WARNING` | 0.4941 | 3,823 | 2,486 | 1,337 | 8,913 | 1,168 / 169 | 65.03% | 96.49% | 96.6% |
| `val` | `CRITICAL` | 0.7135 | 1,309 | 1,048 | 261 | 10,351 | 252 / 9 | 80.06% | 98.7% | 98.7% |
| `test` | `WATCH` | 0.2285 | 15,824 | 6,573 | 9,251 | 6,082 | 5,868 / 3,383 | 41.54% | 90.39% | 90.55% |
| `test` | `WARNING` | 0.4941 | 4,560 | 3,086 | 1,474 | 9,569 | 1,337 / 137 | 67.68% | 98.22% | 98.27% |
| `test` | `CRITICAL` | 0.7135 | 1,765 | 1,507 | 258 | 11,148 | 255 / 3 | 85.38% | 99.77% | 99.77% |

**Phân rã FP tại WATCH (theo thứ tự ưu tiên, loại trừ lẫn nhau):**

| Split | `mcd_verified` | `late_fire` | `neighbor_fire` | `obscured` | `true_fp` |
|---|---:|---:|---:|---:|---:|
| `val` | 1,051 (12.65%) | 2,804 (33.74%) | 3,009 (36.21%) | 37 (0.45%) | 1,410 (16.97%) |
| `test` | 1,364 (14.74%) | 3,187 (34.45%) | 3,180 (34.37%) | 27 (0.29%) | 1,493 (16.14%) |

**Đối chứng: precision dung sai của model vs cảnh báo ngẫu nhiên (cùng nhóm, trong forest gate, WATCH):**

| Split | Nhóm | % mẫu âm có 'gần đúng' (nền) | % FP của model có 'gần đúng' | Prec dung sai — ngẫu nhiên | Prec dung sai — model |
|---|---|---:|---:|---:|---:|
| `val` | all | 27.5% | 82.6% | 32.7% | **89.8%** |
| `val` | persistent | 53.3% | 82.1% | 64.3% | **90.3%** |
| `val` | fresh | 23.6% | 83.4% | 26.7% | **88.8%** |
| `test` | all | 22.9% | 83.6% | 27.4% | **90.4%** |
| `test` | persistent | 53.5% | 85.4% | 64.7% | **92.3%** |
| `test` | fresh | 19.5% | 80.4% | 22.0% | **86.0%** |

**Phân rã FN tại WATCH:**

| Split | FN | đang cháy | mới | mới & cô lập (không tiền tố) | gần ngưỡng (p ≥ th/2) | p < 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| `val` | 5,470 | 1,399 | 4,071 | 182 | 2,641 | 1,122 |
| `test` | 6,082 | 1,478 | 4,604 | 247 | 2,779 | 1,389 |

**Hiệu chuẩn tổng (ô trong forest gate):**

- `val`: mean p = `0.0713` vs tỷ lệ cháy thật = `0.0713` → p/y = **`1.0`**
- `test`: mean p = `0.06301` vs tỷ lệ cháy thật = `0.05767` → p/y = **`1.093`**

### M2_v56_TrainUnion

| Split | Tầng | Ngưỡng | Cảnh báo | TP | FP | FN | FP đang cháy / mới | Prec FIRMS | Prec dung sai* | Prec dung sai, bỏ ô bị che |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `val` | `WATCH` | 0.2215 | 14,451 | 5,900 | 8,551 | 5,499 | 5,359 / 3,192 | 40.83% | 89.45% | 89.72% |
| `test` | `WATCH` | 0.2215 | 15,799 | 6,494 | 9,305 | 6,161 | 5,696 / 3,609 | 41.1% | 90.63% | 90.83% |

**Phân rã FP tại WATCH (theo thứ tự ưu tiên, loại trừ lẫn nhau):**

| Split | `mcd_verified` | `late_fire` | `neighbor_fire` | `obscured` | `true_fp` |
|---|---:|---:|---:|---:|---:|
| `val` | 1,302 (15.23%) | 2,772 (32.42%) | 2,952 (34.52%) | 44 (0.51%) | 1,481 (17.32%) |
| `test` | 1,680 (18.05%) | 3,098 (33.29%) | 3,046 (32.74%) | 36 (0.39%) | 1,445 (15.53%) |

**Đối chứng: precision dung sai của model vs cảnh báo ngẫu nhiên (cùng nhóm, trong forest gate, WATCH):**

| Split | Nhóm | % mẫu âm có 'gần đúng' (nền) | % FP của model có 'gần đúng' | Prec dung sai — ngẫu nhiên | Prec dung sai — model |
|---|---|---:|---:|---:|---:|
| `val` | all | 27.5% | 82.2% | 32.7% | **89.5%** |
| `val` | persistent | 53.3% | 82.1% | 64.3% | **90.3%** |
| `val` | fresh | 23.6% | 82.2% | 26.7% | **87.7%** |
| `test` | all | 22.9% | 84.1% | 27.4% | **90.6%** |
| `test` | persistent | 53.5% | 86.3% | 64.7% | **92.8%** |
| `test` | fresh | 19.5% | 80.6% | 22.0% | **85.9%** |

**Phân rã FN tại WATCH:**

| Split | FN | đang cháy | mới | mới & cô lập (không tiền tố) | gần ngưỡng (p ≥ th/2) | p < 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| `val` | 5,499 | 1,439 | 4,060 | 185 | 2,682 | 1,150 |
| `test` | 6,161 | 1,547 | 4,614 | 247 | 2,802 | 1,441 |

**Hiệu chuẩn tổng (ô trong forest gate):**

- `val`: mean p = `0.07129` vs tỷ lệ cháy thật = `0.0713` → p/y = **`1.0`**
- `test`: mean p = `0.06231` vs tỷ lệ cháy thật = `0.05767` → p/y = **`1.08`**

### Ngưỡng nhiễu (bootstrap theo ngày, Test FIRMS, `300` lần, FP budget = `18.47`/ngày)

- `M1` PR-AUC: `0.47434` [95% CI `0.44153`..`0.50628`] — TP@FP_ref: `6545` [`5818`..`7286`]
- Paired `M2 − M1`: ΔPR `-0.00731` [`-0.00953`..`-0.00498`], ΔTP `-102.5` [`-162`..`-39`]

## Horizon `48h`

*Kiểm tra định nghĩa nhãn (cửa sổ ngày ⇔ nhãn 48h): khớp `99.9957%`*

### M1_v5_CleanBase (FIRMS)

| Split | Tầng | Ngưỡng | Cảnh báo | TP | FP | FN | FP đang cháy / mới | Prec FIRMS | Prec dung sai* | Prec dung sai, bỏ ô bị che |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `val` | `WATCH` | 0.2543 | 24,723 | 11,676 | 13,047 | 7,223 | 6,341 / 6,706 | 47.23% | 91.72% | 91.79% |
| `val` | `WARNING` | 0.5695 | 6,569 | 4,725 | 1,844 | 14,174 | 1,390 / 454 | 71.93% | 97.81% | 97.82% |
| `val` | `CRITICAL` | 0.7017 | 3,650 | 2,923 | 727 | 15,976 | 607 / 120 | 80.08% | 98.88% | 98.88% |
| `test` | `WATCH` | 0.2543 | 27,700 | 12,582 | 15,118 | 8,340 | 6,696 / 8,422 | 45.42% | 90.12% | 90.18% |
| `test` | `WARNING` | 0.5695 | 7,570 | 5,605 | 1,965 | 15,317 | 1,487 / 478 | 74.04% | 98.73% | 98.78% |
| `test` | `CRITICAL` | 0.7017 | 4,534 | 3,775 | 759 | 17,147 | 669 / 90 | 83.26% | 99.36% | 99.4% |

**Phân rã FP tại WATCH (theo thứ tự ưu tiên, loại trừ lẫn nhau):**

| Split | `mcd_verified` | `late_fire` | `neighbor_fire` | `obscured` | `true_fp` |
|---|---:|---:|---:|---:|---:|
| `val` | 1,242 (9.52%) | 3,444 (26.4%) | 6,314 (48.39%) | 18 (0.14%) | 2,029 (15.55%) |
| `test` | 1,632 (10.8%) | 3,540 (23.42%) | 7,208 (47.68%) | 20 (0.13%) | 2,718 (17.98%) |

**Đối chứng: precision dung sai của model vs cảnh báo ngẫu nhiên (cùng nhóm, trong forest gate, WATCH):**

| Split | Nhóm | % mẫu âm có 'gần đúng' (nền) | % FP của model có 'gần đúng' | Prec dung sai — ngẫu nhiên | Prec dung sai — model |
|---|---|---:|---:|---:|---:|
| `val` | all | 34.1% | 84.3% | 41.9% | **91.7%** |
| `val` | persistent | 59.0% | 84.0% | 72.9% | **92.5%** |
| `val` | fresh | 30.7% | 84.6% | 36.1% | **90.8%** |
| `test` | all | 28.9% | 81.9% | 35.7% | **90.1%** |
| `test` | persistent | 58.1% | 84.5% | 72.6% | **93.0%** |
| `test` | fresh | 25.9% | 79.8% | 30.3% | **86.8%** |

**Phân rã FN tại WATCH:**

| Split | FN | đang cháy | mới | mới & cô lập (không tiền tố) | gần ngưỡng (p ≥ th/2) | p < 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| `val` | 7,223 | 1,329 | 5,894 | 448 | 3,760 | 1,112 |
| `test` | 8,340 | 1,431 | 6,909 | 572 | 4,169 | 1,386 |

**Hiệu chuẩn tổng (ô trong forest gate):**

- `val`: mean p = `0.11821` vs tỷ lệ cháy thật = `0.11821` → p/y = **`1.0`**
- `test`: mean p = `0.10378` vs tỷ lệ cháy thật = `0.09534` → p/y = **`1.089`**

### M2_v56_TrainUnion

| Split | Tầng | Ngưỡng | Cảnh báo | TP | FP | FN | FP đang cháy / mới | Prec FIRMS | Prec dung sai* | Prec dung sai, bỏ ô bị che |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `val` | `WATCH` | 0.245 | 25,343 | 11,760 | 13,583 | 7,139 | 6,409 / 7,174 | 46.4% | 91.3% | 91.39% |
| `test` | `WATCH` | 0.245 | 28,086 | 12,573 | 15,513 | 8,349 | 6,634 / 8,879 | 44.77% | 89.75% | 89.82% |

**Phân rã FP tại WATCH (theo thứ tự ưu tiên, loại trừ lẫn nhau):**

| Split | `mcd_verified` | `late_fire` | `neighbor_fire` | `obscured` | `true_fp` |
|---|---:|---:|---:|---:|---:|
| `val` | 1,601 (11.79%) | 3,540 (26.06%) | 6,237 (45.92%) | 24 (0.18%) | 2,181 (16.06%) |
| `test` | 2,055 (13.25%) | 3,544 (22.85%) | 7,036 (45.36%) | 22 (0.14%) | 2,856 (18.41%) |

**Đối chứng: precision dung sai của model vs cảnh báo ngẫu nhiên (cùng nhóm, trong forest gate, WATCH):**

| Split | Nhóm | % mẫu âm có 'gần đúng' (nền) | % FP của model có 'gần đúng' | Prec dung sai — ngẫu nhiên | Prec dung sai — model |
|---|---|---:|---:|---:|---:|
| `val` | all | 34.1% | 83.8% | 41.9% | **91.3%** |
| `val` | persistent | 59.0% | 83.8% | 72.9% | **92.4%** |
| `val` | fresh | 30.7% | 83.7% | 36.1% | **90.0%** |
| `test` | all | 28.9% | 81.5% | 35.7% | **89.8%** |
| `test` | persistent | 58.1% | 84.4% | 72.6% | **93.0%** |
| `test` | fresh | 25.9% | 79.2% | 30.3% | **86.2%** |

**Phân rã FN tại WATCH:**

| Split | FN | đang cháy | mới | mới & cô lập (không tiền tố) | gần ngưỡng (p ≥ th/2) | p < 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| `val` | 7,139 | 1,339 | 5,800 | 451 | 3,792 | 1,127 |
| `test` | 8,349 | 1,490 | 6,859 | 570 | 4,190 | 1,472 |

**Hiệu chuẩn tổng (ô trong forest gate):**

- `val`: mean p = `0.1182` vs tỷ lệ cháy thật = `0.11821` → p/y = **`1.0`**
- `test`: mean p = `0.1026` vs tỷ lệ cháy thật = `0.09534` → p/y = **`1.076`**

### Ngưỡng nhiễu (bootstrap theo ngày, Test FIRMS, `300` lần, FP budget = `30.18`/ngày)

- `M1` PR-AUC: `0.55511` [95% CI `0.52443`..`0.58234`] — TP@FP_ref: `12541` [`11263`..`13836`]
- Paired `M2 − M1`: ΔPR `-0.00423` [`-0.00596`..`-0.00276`], ΔTP `-130.1` [`-202`..`-58`]

## Horizon `72h`

*Kiểm tra định nghĩa nhãn (cửa sổ ngày ⇔ nhãn 72h): khớp `99.9854%`*

### M1_v5_CleanBase (FIRMS)

| Split | Tầng | Ngưỡng | Cảnh báo | TP | FP | FN | FP đang cháy / mới | Prec FIRMS | Prec dung sai* | Prec dung sai, bỏ ô bị che |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `val` | `WATCH` | 0.2851 | 30,947 | 16,220 | 14,727 | 8,930 | 5,998 / 8,729 | 52.41% | 93.29% | 93.32% |
| `val` | `WARNING` | 0.6869 | 6,569 | 5,284 | 1,285 | 19,866 | 898 / 387 | 80.44% | 98.93% | 98.93% |
| `val` | `CRITICAL` | 0.7985 | 3,648 | 3,169 | 479 | 21,981 | 376 / 103 | 86.87% | 99.37% | 99.37% |
| `test` | `WATCH` | 0.2851 | 34,383 | 17,017 | 17,366 | 10,723 | 6,177 / 11,189 | 49.49% | 90.91% | 90.93% |
| `test` | `WARNING` | 0.6869 | 7,113 | 5,964 | 1,149 | 21,776 | 813 / 336 | 83.85% | 99.4% | 99.4% |
| `test` | `CRITICAL` | 0.7985 | 4,323 | 3,914 | 409 | 23,826 | 340 / 69 | 90.54% | 99.7% | 99.7% |

**Phân rã FP tại WATCH (theo thứ tự ưu tiên, loại trừ lẫn nhau):**

| Split | `mcd_verified` | `late_fire` | `neighbor_fire` | `obscured` | `true_fp` |
|---|---:|---:|---:|---:|---:|
| `val` | 1,233 (8.37%) | 3,312 (22.49%) | 8,104 (55.03%) | 10 (0.07%) | 2,068 (14.04%) |
| `test` | 1,582 (9.11%) | 3,399 (19.57%) | 9,258 (53.31%) | 10 (0.06%) | 3,117 (17.95%) |

**Đối chứng: precision dung sai của model vs cảnh báo ngẫu nhiên (cùng nhóm, trong forest gate, WATCH):**

| Split | Nhóm | % mẫu âm có 'gần đúng' (nền) | % FP của model có 'gần đúng' | Prec dung sai — ngẫu nhiên | Prec dung sai — model |
|---|---|---:|---:|---:|---:|
| `val` | all | 39.1% | 85.9% | 48.7% | **93.3%** |
| `val` | persistent | 63.6% | 85.9% | 78.6% | **94.3%** |
| `val` | fresh | 36.0% | 85.9% | 43.1% | **92.3%** |
| `test` | all | 33.5% | 82.0% | 41.9% | **90.9%** |
| `test` | persistent | 61.8% | 85.5% | 77.6% | **94.4%** |
| `test` | fresh | 30.9% | 80.0% | 36.7% | **87.9%** |

**Phân rã FN tại WATCH:**

| Split | FN | đang cháy | mới | mới & cô lập (không tiền tố) | gần ngưỡng (p ≥ th/2) | p < 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| `val` | 8,930 | 1,486 | 7,444 | 753 | 4,786 | 991 |
| `test` | 10,723 | 1,691 | 9,032 | 1,017 | 5,652 | 1,413 |

**Hiệu chuẩn tổng (ô trong forest gate):**

- `val`: mean p = `0.15732` vs tỷ lệ cháy thật = `0.15732` → p/y = **`1.0`**
- `test`: mean p = `0.13565` vs tỷ lệ cháy thật = `0.12641` → p/y = **`1.073`**

### M2_v56_TrainUnion

| Split | Tầng | Ngưỡng | Cảnh báo | TP | FP | FN | FP đang cháy / mới | Prec FIRMS | Prec dung sai* | Prec dung sai, bỏ ô bị che |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `val` | `WATCH` | 0.2674 | 32,681 | 16,644 | 16,037 | 8,506 | 6,379 / 9,658 | 50.93% | 92.45% | 92.51% |
| `test` | `WATCH` | 0.2674 | 36,808 | 17,572 | 19,236 | 10,168 | 6,577 / 12,659 | 47.74% | 90.06% | 90.09% |

**Phân rã FP tại WATCH (theo thứ tự ưu tiên, loại trừ lẫn nhau):**

| Split | `mcd_verified` | `late_fire` | `neighbor_fire` | `obscured` | `true_fp` |
|---|---:|---:|---:|---:|---:|
| `val` | 1,614 (10.06%) | 3,462 (21.59%) | 8,494 (52.97%) | 20 (0.12%) | 2,447 (15.26%) |
| `test` | 2,034 (10.57%) | 3,639 (18.92%) | 9,904 (51.49%) | 12 (0.06%) | 3,647 (18.96%) |

**Đối chứng: precision dung sai của model vs cảnh báo ngẫu nhiên (cùng nhóm, trong forest gate, WATCH):**

| Split | Nhóm | % mẫu âm có 'gần đúng' (nền) | % FP của model có 'gần đúng' | Prec dung sai — ngẫu nhiên | Prec dung sai — model |
|---|---|---:|---:|---:|---:|
| `val` | all | 39.1% | 84.6% | 48.7% | **92.5%** |
| `val` | persistent | 63.6% | 84.9% | 78.6% | **93.8%** |
| `val` | fresh | 36.0% | 84.4% | 43.1% | **91.3%** |
| `test` | all | 33.5% | 81.0% | 41.9% | **90.1%** |
| `test` | persistent | 61.8% | 84.8% | 77.6% | **94.0%** |
| `test` | fresh | 30.9% | 79.0% | 36.7% | **86.9%** |

**Phân rã FN tại WATCH:**

| Split | FN | đang cháy | mới | mới & cô lập (không tiền tố) | gần ngưỡng (p ≥ th/2) | p < 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| `val` | 8,506 | 1,352 | 7,154 | 748 | 4,677 | 973 |
| `test` | 10,168 | 1,542 | 8,626 | 999 | 5,413 | 1,385 |

**Hiệu chuẩn tổng (ô trong forest gate):**

- `val`: mean p = `0.15731` vs tỷ lệ cháy thật = `0.15732` → p/y = **`1.0`**
- `test`: mean p = `0.13613` vs tỷ lệ cháy thật = `0.12641` → p/y = **`1.077`**

### Ngưỡng nhiễu (bootstrap theo ngày, Test FIRMS, `300` lần, FP budget = `34.66`/ngày)

- `M1` PR-AUC: `0.59624` [95% CI `0.56829`..`0.62242`] — TP@FP_ref: `16930` [`15432`..`18520`]
- Paired `M2 − M1`: ΔPR `-0.00255` [`-0.00402`..`-0.00108`], ΔTP `-69.6` [`-178`..`+30`]

## Kết luận Phase 0 (Test, `M1`, tầng WATCH) → điều chỉnh kế hoạch v6

1. **Mây KHÔNG phải nguồn FP chính.** FP mà mọi ngày đích đều bị mây che: `24h` 0.29%, `48h` 0.13%, `72h` 0.06%. → Hạ ưu tiên E2 (loss có tính khả năng quan sát); mây chỉ còn đáng kể ở mức nhãn trong nhóm đang cháy.
2. **Phần lớn FP là 'gần đúng'** (vết cháy MCD64A1 / cháy trễ 1–2 ngày / cháy ở ô lân cận 3×3): `24h` 83.6%, `48h` 81.9%, `72h` 82.0%, cao hơn hẳn mức nền của cảnh báo ngẫu nhiên (bảng đối chứng). FP thật sự (`true_fp`): `24h` 1,493 (16.14%), `48h` 2,718 (17.98%), `72h` 3,117 (17.95%). → Đòn bẩy lớn nhất để tăng TP ô-chính-xác & giảm FP là **định vị đúng ô trong cụm cháy và đúng ngày** (E5 stacking không gian–thời gian, đặc trưng vị trí điểm nóng trong ô × hướng gió, nhịp cháy ngắt quãng).
3. **Lệch prior trên Test:** mean p / tỷ lệ cháy thật = `24h` 1.093, `48h` 1.089, `72h` 1.073 (Val = 1.0 do Platt fit trên Val). → E1b/E1c (trọng số gần đây, hiệu chỉnh intercept cuốn chiếu) giúp ngưỡng chọn trên Val không báo dư.
4. **FN có tín hiệu học được:** FN gần ngưỡng (p ≥ th/2): `24h` 45.7%, `48h` 50.0%, `72h` 52.7%; FN cháy mới cô lập không tiền tố chỉ `24h` 4.1%, `48h` 6.9%, `72h` 9.5%. → Cải thiện xếp hạng (refit dữ liệu mới E1a, tuning E7) có thể lật được một phần lớn FN.
5. **Ngưỡng nhiễu so sánh cặp** (nửa độ rộng CI 95% của ΔTP@FP_ref, M2−M1): `24h` ±61 TP, `48h` ±72 TP, `72h` ±104 TP. → Tiêu chí nghiệm thu v6: ΔTP@FP_ref có CI 95% (bootstrap theo ngày, paired) không chứa 0.

---
*`Prec dung sai`: coi các FP thuộc `mcd_verified`, `late_fire`, `neighbor_fire` là đúng. Cột cuối loại thêm các cảnh báo mà mọi ngày đích đều bị mây che (không thể kiểm chứng bằng FIRMS).*
