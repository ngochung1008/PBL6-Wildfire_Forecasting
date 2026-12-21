# BÁO CÁO ABLATION STAGE 05 v4.6 — THÊM `Hansen GFC-2025-v1.13` (MẤT RỪNG & BÌA RỪNG ĐỘNG `y-1`)

- **Nguồn động theo năm (`2012..2026`, `30m`, nhân quả chặt `lossyear <= y - 2001`):** `hansen_gfc_annual_460grid_2012_2026.parquet` (`0` null, dự báo `2026` dùng dữ liệu mất rừng tới hết `2025`).
- **Val & Test:** giữ nguyên **100% `previous-runs-api`**, Test `2025-07-01..2026-11-13` (`501` ngày, `N = 230,460`). Không ghi đè production/`v2`/`v3`/`v4`/`v4.5`.

## 1. Tương quan Test `24h` của các đặc trưng Hansen động
- **Fresh (`24h`):** `{'hansen_forest_frac': -0.0039, 'hansen_loss_1y': 0.0417, 'hansen_loss_3y': 0.0462, 'hansen_loss_accel': 0.0013, 'hansen_edge_forest_recentloss': 0.0397, 'hansen_edge_forest_total': 0.0103, 'hansen_forest_frag': 0.0026, 'hansen_loss_1y_x_vpd': 0.1066, 'hansen_edge_recentloss_x_ffdi': 0.1326, 'hansen_loss_3y_x_eco_wave': 0.1489}`
- **Đông Nam Bộ (`24h`):** `{'hansen_forest_frac': 0.0242, 'hansen_loss_1y': 0.0752, 'hansen_loss_3y': 0.0783, 'hansen_loss_accel': 0.0343, 'hansen_edge_forest_recentloss': 0.0787, 'hansen_edge_forest_total': 0.0461, 'hansen_forest_frag': 0.0066, 'hansen_loss_1y_x_vpd': 0.1522, 'hansen_edge_recentloss_x_ffdi': 0.1712, 'hansen_loss_3y_x_eco_wave': 0.178}`

## 2. So sánh 1-1 `v4.5` vs `v4.6 (+Hansen Annual)`

### Horizon `24h`

| Cấu hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_v45` | 0.91002 | **0.47571** | +0.00000 | 0.46048 | 0.00568 | **0.21408** | **0.20912** | 18.3% | 14.8% |
| **`M1_v46_Hansen`** | 0.91016 | **0.47589** | **+0.00018** | 0.46095 | 0.00566 | **0.21400** | **0.20857** | 18.5% | 14.8% |

| Nhóm | Mô hình | Tổng báo (`/d`) | **Báo đúng (`TP`)** | **Báo giả (`FP`)** | **Còn thiếu (`FN`)** | `Prec` | `Rec` |
|---|---|---:|---:|---:|---:|---:|---:|
| ALL | `v4.5` | 15,776 (31.5/d) | **6,546** | 9,230 | 6,109 | 41.5% | 51.7% |
| ALL | **`v4.6 (+Hansen)`** | 15,066 (30.1/d) | **6,389** | 8,677 | 6,266 | 42.4% | 50.5% |
| ALL | `↳ v4.6 (cùng số báo v4.5)` | 15,776 (31.5/d) | **6,545** | 9,231 | 6,110 | 41.5% | 51.7% |
| Fresh | `v4.5` | 4,654 (9.3/d) | **1,319** | 3,335 | 4,641 | 28.3% | 22.1% |
| Fresh | **`v4.6 (+Hansen)`** | 4,255 (8.5/d) | **1,231** | 3,024 | 4,729 | 28.9% | 20.6% |
| Fresh | `↳ v4.6 (cùng số báo v4.5)` | 4,654 (9.3/d) | **1,311** | 3,343 | 4,649 | 28.2% | 22.0% |

- Top thứ hạng biến Hansen (`24h` LightGBM gain): `[{'rank': 16, 'feature': 'hansen_loss_1y_3x3', 'importance': 0.01108}, {'rank': 20, 'feature': 'hansen_loss_accel', 'importance': 0.01024}, {'rank': 46, 'feature': 'hansen_forest_frag', 'importance': 0.00532}, {'rank': 48, 'feature': 'hansen_loss_3y_3x3', 'importance': 0.00489}, {'rank': 53, 'feature': 'hansen_edge_recentloss_3x3', 'importance': 0.00455}]`

### Horizon `48h`

| Cấu hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_v45` | 0.89992 | **0.55412** | +0.00000 | 0.51659 | 0.00916 | **0.32129** | **0.32930** | 25.5% | 20.7% |
| **`M1_v46_Hansen`** | 0.89946 | **0.55227** | **-0.00185** | 0.51644 | 0.00814 | **0.31881** | **0.32850** | 25.0% | 20.9% |

| Nhóm | Mô hình | Tổng báo (`/d`) | **Báo đúng (`TP`)** | **Báo giả (`FP`)** | **Còn thiếu (`FN`)** | `Prec` | `Rec` |
|---|---|---:|---:|---:|---:|---:|---:|
| ALL | `v4.5` | 26,609 (53.1/d) | **12,277** | 14,332 | 8,645 | 46.1% | 58.7% |
| ALL | **`v4.6 (+Hansen)`** | 26,452 (52.8/d) | **12,233** | 14,219 | 8,689 | 46.2% | 58.5% |
| ALL | `↳ v4.6 (cùng số báo v4.5)` | 26,609 (53.1/d) | **12,271** | 14,338 | 8,651 | 46.1% | 58.7% |
| Fresh | `v4.5` | 12,108 (24.2/d) | **4,224** | 7,884 | 7,111 | 34.9% | 37.3% |
| Fresh | **`v4.6 (+Hansen)`** | 12,090 (24.1/d) | **4,214** | 7,876 | 7,121 | 34.9% | 37.2% |
| Fresh | `↳ v4.6 (cùng số báo v4.5)` | 12,108 (24.2/d) | **4,216** | 7,892 | 7,119 | 34.8% | 37.2% |

- Top thứ hạng biến Hansen (`48h` LightGBM gain): `[{'rank': 11, 'feature': 'hansen_loss_1y_3x3', 'importance': 0.01619}, {'rank': 20, 'feature': 'hansen_loss_accel', 'importance': 0.01085}, {'rank': 41, 'feature': 'hansen_edge_recentloss_3x3', 'importance': 0.00609}, {'rank': 42, 'feature': 'hansen_forest_frag', 'importance': 0.00573}, {'rank': 46, 'feature': 'hansen_edge_forest_total', 'importance': 0.00491}]`

### Horizon `72h`

| Cấu hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_v45` | 0.89039 | **0.59479** | +0.00000 | 0.54485 | 0.01099 | **0.38777** | **0.42118** | 30.1% | 24.9% |
| **`M1_v46_Hansen`** | 0.89038 | **0.59397** | **-0.00082** | 0.54387 | 0.01010 | **0.38703** | **0.42112** | 29.6% | 24.9% |

| Nhóm | Mô hình | Tổng báo (`/d`) | **Báo đúng (`TP`)** | **Báo giả (`FP`)** | **Còn thiếu (`FN`)** | `Prec` | `Rec` |
|---|---|---:|---:|---:|---:|---:|---:|
| ALL | `v4.5` | 34,743 (69.3/d) | **17,022** | 17,721 | 10,718 | 49.0% | 61.4% |
| ALL | **`v4.6 (+Hansen)`** | 35,514 (70.9/d) | **17,201** | 18,313 | 10,539 | 48.4% | 62.0% |
| ALL | `↳ v4.6 (cùng số báo v4.5)` | 34,743 (69.3/d) | **17,014** | 17,729 | 10,726 | 49.0% | 61.3% |
| Fresh | `v4.5` | 18,628 (37.2/d) | **7,190** | 11,438 | 9,051 | 38.6% | 44.3% |
| Fresh | **`v4.6 (+Hansen)`** | 19,223 (38.4/d) | **7,333** | 11,890 | 8,908 | 38.1% | 45.1% |
| Fresh | `↳ v4.6 (cùng số báo v4.5)` | 18,628 (37.2/d) | **7,190** | 11,438 | 9,051 | 38.6% | 44.3% |

- Top thứ hạng biến Hansen (`72h` LightGBM gain): `[{'rank': 11, 'feature': 'hansen_loss_1y_3x3', 'importance': 0.02185}, {'rank': 18, 'feature': 'hansen_loss_accel', 'importance': 0.01212}, {'rank': 33, 'feature': 'hansen_forest_frag', 'importance': 0.00707}, {'rank': 43, 'feature': 'hansen_edge_forest_total', 'importance': 0.00568}, {'rank': 45, 'feature': 'hansen_edge_recentloss_3x3', 'importance': 0.00547}]`

