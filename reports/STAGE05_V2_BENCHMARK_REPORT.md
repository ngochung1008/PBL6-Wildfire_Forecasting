# BÁO CÁO BENCHMARK STAGE 05 PURE REAL MULTIMODAL FUSION v2

- **Thuần dữ liệu thật 100%:** Đã gỡ bỏ hoàn toàn `aod_550nm`, `co_column_density`, `aerosol_x_thermal` (dữ liệu tổng hợp từ nhãn FIRMS 2024–2025).
- **Chống Stacking Leakage:** Sử dụng strictly causal expanding-window OOF từ Stage 03 v2 & Stage 04 v2 (smooth Platt).
- **Split cân bằng mùa vụ:** Train `2022-07-01..2024-06-30` (`336,260`), Val `2024-07-01..2025-06-30` (`167,900`), **Test `2025-07-01..2026-11-13` (`230,460`, trùng khớp 1-1 với Prod)**.

## 1. Kênh A — Phát hiện cháy rừng đang hoạt động (`gt_active_wildfire`)

| Tập | Mô hình | `ROC-AUC` | **`PR-AUC`** | **`F1`** | `Prec` | `Recall` | `Brier` | `ECE` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Test ALL | `Stage05_Prod_WithLeakedAerosol` | 0.96299 | **0.63934** | **0.60639** | 0.5083 | 0.7513 | 0.01641 | 0.01263 |
| Test ALL | `Stage05_Prod_NoAerosolAblated` | 0.96300 | **0.63311** | **0.60390** | 0.5415 | 0.6826 | 0.01608 | 0.00833 |
| Test ALL | `Stage05_v2_PureReal` | 0.96804 | **0.64981** | **0.59518** | 0.5096 | 0.7152 | 0.01725 | 0.01548 |
| Test CLEAN | `Stage05_Prod_WithLeakedAerosol` | 0.96764 | **0.74405** | **0.69433** | 0.6454 | 0.7513 | 0.01231 | 0.00774 |
| Test CLEAN | `Stage05_Prod_NoAerosolAblated` | 0.96777 | **0.73988** | **0.69983** | 0.7179 | 0.6826 | 0.01255 | 0.00621 |
| Test CLEAN | `Stage05_v2_PureReal` | 0.97267 | **0.74494** | **0.68483** | 0.6569 | 0.7152 | 0.01291 | 0.00930 |

- **Channel A v2 Event-Window `3x3/±24h`:** All-460 `Event-F1=0.9193` (`P=0.9221`, `R=0.9165`) | Forested>=0.30 `Event-F1=0.9220` (`Alerts/d=14.29`).

## 2. Kênh B — Dự báo nguy cơ cháy rừng (`24h`, `48h`, `72h`, Logit-Space Residual Stacking)

### Horizon `24h` (`alpha=1.0`, `coef={'lgbm': 0.5733, 'catboost': 0.0, 'lr': 0.5343}`)

| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`F1`** | `Prec` | `Recall` | `CSI` | `Brier` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stage05_Prod_WithLeakedAerosol` | 0.88804 | **0.41816** | **0.41239** | 0.4842 | 0.3592 | 0.2598 | 0.04007 | 0.00357 |
| `Stage05_Prod_NoAerosolAblated` | 0.88664 | **0.41326** | **0.39754** | 0.4940 | 0.3326 | 0.2481 | 0.04028 | 0.00374 |
| `Stage04_Prod_Standalone` | 0.89317 | **0.42811** | **0.42710** | 0.4631 | 0.3963 | 0.2715 | 0.03963 | 0.00409 |
| `Stage04_v2_Hybrid_Standalone` | 0.89315 | **0.43846** | **0.43457** | 0.3940 | 0.4844 | 0.2776 | 0.03957 | 0.00609 |
| `Stage05_v2_PureReal_Residual` | 0.89536 | **0.44226** | **0.43630** | 0.4086 | 0.4680 | 0.2790 | 0.03933 | 0.00380 |
| `Stage05_v2_PureReal_EcoTh` | 0.89536 | **0.44226** | **0.43501** | 0.3861 | 0.4981 | 0.2780 | 0.03933 | 0.00380 |

- **Top-K Daily Recall:** Top-10=`0.1322` | Top-20=`0.2301` | Top-30=`0.3103` | Event-Window Forested>=0.30 `Event-F1=0.9016` (`P=0.9768`, `R=0.8372`)

### Horizon `48h` (`alpha=1.0`, `coef={'lgbm': 0.3262, 'catboost': 0.0, 'lr': 0.6659}`)

| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`F1`** | `Prec` | `Recall` | `CSI` | `Brier` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stage05_Prod_WithLeakedAerosol` | 0.87413 | **0.48178** | **0.47462** | 0.4472 | 0.5056 | 0.3111 | 0.06154 | 0.00535 |
| `Stage05_Prod_NoAerosolAblated` | 0.87209 | **0.47872** | **0.46465** | 0.4852 | 0.4457 | 0.3026 | 0.06187 | 0.00634 |
| `Stage04_Prod_Standalone` | 0.87622 | **0.49185** | **0.47437** | 0.4307 | 0.5280 | 0.3109 | 0.06109 | 0.00773 |
| `Stage04_v2_Hybrid_Standalone` | 0.87665 | **0.49945** | **0.47636** | 0.4206 | 0.5491 | 0.3126 | 0.06138 | 0.01285 |
| `Stage05_v2_PureReal_Residual` | 0.87870 | **0.50528** | **0.47906** | 0.4209 | 0.5559 | 0.3150 | 0.06055 | 0.00666 |
| `Stage05_v2_PureReal_EcoTh` | 0.87870 | **0.50528** | **0.47924** | 0.4149 | 0.5671 | 0.3151 | 0.06055 | 0.00666 |

- **Top-K Daily Recall:** Top-10=`0.1079` | Top-20=`0.1931` | Top-30=`0.2651` | Event-Window Forested>=0.30 `Event-F1=0.9017` (`P=0.9394`, `R=0.8669`)

### Horizon `72h` (`alpha=1.0`, `coef={'lgbm': 0.1361, 'catboost': 0.0, 'lr': 0.4044}`)

| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`F1`** | `Prec` | `Recall` | `CSI` | `Brier` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stage05_Prod_WithLeakedAerosol` | 0.86290 | **0.52450** | **0.50151** | 0.4510 | 0.5648 | 0.3347 | 0.07765 | 0.00635 |
| `Stage05_Prod_NoAerosolAblated` | 0.85981 | **0.51959** | **0.49611** | 0.4921 | 0.5002 | 0.3299 | 0.07821 | 0.00798 |
| `Stage04_Prod_Standalone` | 0.86310 | **0.52585** | **0.50049** | 0.4484 | 0.5663 | 0.3338 | 0.07779 | 0.01163 |
| `Stage04_v2_Hybrid_Standalone` | 0.86471 | **0.53681** | **0.50472** | 0.4558 | 0.5653 | 0.3375 | 0.07813 | 0.01943 |
| `Stage05_v2_PureReal_Residual` | 0.86592 | **0.54009** | **0.50577** | 0.4393 | 0.5960 | 0.3385 | 0.07691 | 0.00910 |
| `Stage05_v2_PureReal_EcoTh` | 0.86592 | **0.54009** | **0.50722** | 0.4431 | 0.5929 | 0.3398 | 0.07691 | 0.00910 |

- **Top-K Daily Recall:** Top-10=`0.0951` | Top-20=`0.1728` | Top-30=`0.2376` | Event-Window Forested>=0.30 `Event-F1=0.8937` (`P=0.9165`, `R=0.8720`)

## 3. Top 12 Features Kênh A (`Stage 05 v2` — 0% Aerosol)

| # | Feature | Importance |
|---:|---|---:|
| 1 | `clim_fire24_tr` | 0.12109 |
| 2 | `dmc_mean_14d` | 0.06545 |
| 3 | `forest_prob` | 0.06298 |
| 4 | `surface_fuel_ratio` | 0.05594 |
| 5 | `forest_ratio` | 0.05375 |
| 6 | `fwi_max_7d` | 0.04911 |
| 7 | `dc_mean_14d` | 0.04633 |
| 8 | `fuel_ratio` | 0.04334 |
| 9 | `fire_prev_30d` | 0.03913 |
| 10 | `rain_deficit_14d` | 0.03783 |
| 11 | `ndvi_anom` | 0.02959 |
| 12 | `soil_water_bucket` | 0.02541 |