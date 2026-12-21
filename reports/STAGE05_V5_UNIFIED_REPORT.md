# BÁO CÁO STAGE 05 v5 UNIFIED — HƯỚNG 1 (`ERA5-Land SM + Fwd NWP t2/t3 + TeleViT-Lite + Fresh-13yr + Pillar 2 + Cascade`)

- **Kiểm chứng sạch:** Val (`2024 H2–2025 H1`) & Test (`2025-07-01..2026-11-13`, `501` ngày, `N = 230,460`) **100% pure `previous-runs-api`**; ERA5-Land Soil Moisture **lag-1 causal (`issue_date = obs_date + 1`)**; `TeleViT_VN_Lite` & `Fresh-13yr` dùng **OOF nhân quả tuyệt đối**.
- **Độ phủ dữ liệu:** `Rich NWP t+1` Val `100.0%` / Test `100.0%` | `Base NWP t2/t3` Test `99.6%` | `ERA5-SM` Val `100.0%` / Test `100.0%` | Đặc trưng `M1=165`, `M2=177`.
- **Ghi chú minh bạch:** Phần tải bổ sung biến giờ cao điểm `t+2/t+3` (`openmeteo_nwp_rich_t2_t3_2024_2026.parquet`) tạm bỏ qua do `previous-runs-api.open-meteo.com` bị `ReadTimeout` từ phía máy chủ; `v5` dùng đầy đủ biến tổng hợp `t2/t3` sẵn có (`100%` pure `previous-runs-api`).
- Cách ly hoàn toàn tại `models/fusion_v5/` — không ghi đè production / `v2` / `v3` / `v4` / `v4.5` / `v4.6` / `v5_fresh`.

## Horizon `24h`

| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | **`Δ vs Base`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline gốc` | 0.89317 | **0.42811** | -0.04760 | +0.00000 | 0.4278 | 0.00409 | **0.17103** | — | 16.3% | 12.8% |
| `M0_v45_Ref` | 0.91002 | **0.47571** | **+0.00000** | **+0.04760** | 0.4605 | 0.00568 | **0.21408** | **0.20912** | 18.3% | 14.8% |
| `M1_v5_ERA5SM_FwdT2T3_Pillar2` | 0.91075 | **0.47616** | **+0.00045** | **+0.04805** | 0.4616 | 0.00539 | **0.21538** | **0.20971** | 18.4% | 14.5% |
| `M2_v5_MultiSeed_Neural_Fresh13` | 0.91018 | **0.47585** | **+0.00014** | **+0.04774** | 0.4618 | 0.00634 | **0.21650** | **0.21127** | 18.3% | 14.3% |
| `M3_v5_Unified_Cascade` | 0.91028 | **0.47576** | **+0.00005** | **+0.04765** | 0.4617 | 0.00645 | **0.21609** | **0.21216** | 18.2% | 14.3% |

### So sánh tại ĐÚNG `FP` cố định (`0` tăng báo giả!) — `24h`

| Mô hình | `ALL TP @ FP=9,230` | `Δ ALL TP` | `Fresh TP @ FP=3,335` | `Δ Fresh TP` | `Fresh TP @ FP_Base=1,238` |
|---|---:|---:|---:|---:|---:|
| `M0_v45_Ref` | **6,546** (51.73%) | **+0** | **1,319** (22.13%) | **+0** | **698** (11.71%) |
| `M1_v5_ERA5SM_FwdT2T3_Pillar2` | **6,558** (51.82%) | **+12** | **1,336** (22.42%) | **+17** | **717** (12.03%) |
| `M2_v5_MultiSeed_Neural_Fresh13` | **6,567** (51.89%) | **+21** | **1,357** (22.77%) | **+38** | **707** (11.86%) |
| `M3_v5_Unified_Cascade` | **6,615** (52.27%) | **+69** | **1,382** (23.19%) | **+63** | **705** (11.83%) |

- `M2` init weights: `{'stgnn_v3': 0.4898, 'televit_lite': 0.3327, 'fresh13': 0.1775}` | `M2` stacker coefs: `{'lgb': 0.8179, 'lgb_fresh': 0.0, 'xgb': 0.0, 'cat': 0.0, 'lr': 0.0}` (`alpha=1.1`)
- `M3` cascade weights: `Fresh={'focal_lgb': 0.3, 'lambdarank_z': 0.08, 'hard_xgb': 0.45, 'val_ap_before': 0.25872, 'val_ap_after': 0.25968}` | `Cont={'focal_lgb': 0.45, 'lambdarank_z': 0.05, 'hard_xgb': 0.45, 'val_ap_before': 0.60993, 'val_ap_after': 0.61037}`

### Top 15 đặc trưng quan trọng nhất (`M2_v5` LightGBM gain share)

| # | Feature | Gain Share |
|---:|---|---:|
| 1 | `nwp_aft_cloud_mean_t1` | 0.14239 |
| 2 | `nwp_aft_swrad_mean_t1` | 0.13149 |
| 3 | `nwp_swrad_sum_t1` | 0.07873 |
| 4 | `fresh_clim_x_eco_wave` | 0.02271 |
| 5 | `days_to_tet` | 0.02226 |
| 6 | `nwp_et0_minus_rain_t1` | 0.02116 |
| 7 | `nwp_vpd_delta` | 0.01896 |
| 8 | `nwp_rain_delta` | 0.01695 |
| 9 | `era5_st07_max` | 0.01483 |
| 10 | `clim_fresh24_tr` | 0.01401 |
| 11 | `log1p_days_since_fire` | 0.01354 |
| 12 | `eco_fire_wave_ratio` | 0.01323 |
| 13 | `nwp_rain_t1_3x3` | 0.01143 |
| 14 | `nwp_et0_sum_t1_3x3` | 0.01122 |
| 15 | `fresh13_minus_w72` | 0.01098 |

## Horizon `48h`

| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | **`Δ vs Base`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline gốc` | 0.87622 | **0.49185** | -0.06227 | +0.00000 | 0.4746 | 0.00773 | **0.25711** | — | 20.1% | 15.8% |
| `M0_v45_Ref` | 0.89992 | **0.55412** | **+0.00000** | **+0.06227** | 0.5166 | 0.00916 | **0.32129** | **0.32930** | 25.5% | 20.7% |
| `M1_v5_ERA5SM_FwdT2T3_Pillar2` | 0.90098 | **0.55692** | **+0.00280** | **+0.06507** | 0.5175 | 0.00818 | **0.32548** | **0.33010** | 25.8% | 21.5% |
| `M2_v5_MultiSeed_Neural_Fresh13` | 0.89972 | **0.55468** | **+0.00056** | **+0.06283** | 0.5163 | 0.00925 | **0.32375** | **0.33107** | 25.7% | 20.8% |
| `M3_v5_Unified_Cascade` | 0.89966 | **0.55469** | **+0.00057** | **+0.06284** | 0.5161 | 0.00957 | **0.32318** | **0.33023** | 25.5% | 20.8% |

### So sánh tại ĐÚNG `FP` cố định (`0` tăng báo giả!) — `48h`

| Mô hình | `ALL TP @ FP=14,332` | `Δ ALL TP` | `Fresh TP @ FP=7,884` | `Δ Fresh TP` | `Fresh TP @ FP_Base=6,282` |
|---|---:|---:|---:|---:|---:|
| `M0_v45_Ref` | **12,277** (58.68%) | **+0** | **4,226** (37.28%) | **+0** | **3,727** (32.88%) |
| `M1_v5_ERA5SM_FwdT2T3_Pillar2` | **12,341** (58.99%) | **+64** | **4,281** (37.77%) | **+55** | **3,768** (33.24%) |
| `M2_v5_MultiSeed_Neural_Fresh13` | **12,298** (58.78%) | **+21** | **4,278** (37.74%) | **+52** | **3,740** (33.0%) |
| `M3_v5_Unified_Cascade` | **12,310** (58.84%) | **+33** | **4,284** (37.79%) | **+58** | **3,766** (33.22%) |

- `M2` init weights: `{'stgnn_v3': 0.3767, 'televit_lite': 0.3597, 'fresh13': 0.2635}` | `M2` stacker coefs: `{'lgb': 0.5912, 'lgb_fresh': 0.1071, 'xgb': 0.0558, 'cat': 0.0726, 'lr': 0.0}` (`alpha=1.15`)
- `M3` cascade weights: `Fresh={'focal_lgb': 0.0, 'lambdarank_z': 0.08, 'hard_xgb': 0.0, 'val_ap_before': 0.38793, 'val_ap_after': 0.38882}` | `Cont={'focal_lgb': 0.3, 'lambdarank_z': 0.08, 'hard_xgb': 0.45, 'val_ap_before': 0.71461, 'val_ap_after': 0.71506}`

### Top 15 đặc trưng quan trọng nhất (`M2_v5` LightGBM gain share)

| # | Feature | Gain Share |
|---:|---|---:|
| 1 | `nwp_aft_cloud_mean_t1` | 0.11178 |
| 2 | `nwp_et0_minus_rain_t1` | 0.07261 |
| 3 | `nwp_aft_swrad_mean_t1` | 0.06870 |
| 4 | `nwp_vpd_t2_3x3` | 0.04464 |
| 5 | `nwp_swrad_sum_t1` | 0.03221 |
| 6 | `nwp_rain_t2_3x3` | 0.03026 |
| 7 | `days_to_tet` | 0.02915 |
| 8 | `nwp_vpd_t2` | 0.02315 |
| 9 | `nwp_vpd_t2_minus_t1` | 0.02041 |
| 10 | `fresh_clim_x_eco_wave` | 0.01990 |
| 11 | `nwp_rain_t2` | 0.01788 |
| 12 | `era5_st07_max` | 0.01632 |
| 13 | `log1p_days_since_fire` | 0.01451 |
| 14 | `nwp_vpd_delta` | 0.01354 |
| 15 | `nwp_ffdi_proxy_t1` | 0.01334 |

## Horizon `72h`

| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | **`Δ vs Base`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Baseline gốc` | 0.86310 | **0.52585** | -0.06894 | +0.00000 | 0.5002 | 0.01163 | **0.31050** | — | 22.1% | 17.8% |
| `M0_v45_Ref` | 0.89039 | **0.59479** | **+0.00000** | **+0.06894** | 0.5448 | 0.01099 | **0.38777** | **0.42118** | 30.1% | 24.9% |
| `M1_v5_ERA5SM_FwdT2T3_Pillar2` | 0.89166 | **0.59804** | **+0.00325** | **+0.07219** | 0.5478 | 0.00918 | **0.39247** | **0.42416** | 30.2% | 25.1% |
| `M2_v5_MultiSeed_Neural_Fresh13` | 0.89097 | **0.59731** | **+0.00252** | **+0.07146** | 0.5473 | 0.00994 | **0.39265** | **0.42168** | 30.5% | 25.0% |
| `M3_v5_Unified_Cascade` | 0.89076 | **0.59715** | **+0.00236** | **+0.07130** | 0.5450 | 0.01040 | **0.39187** | **0.42104** | 30.6% | 25.0% |

### So sánh tại ĐÚNG `FP` cố định (`0` tăng báo giả!) — `72h`

| Mô hình | `ALL TP @ FP=17,721` | `Δ ALL TP` | `Fresh TP @ FP=11,438` | `Δ Fresh TP` | `Fresh TP @ FP_Base=10,002` |
|---|---:|---:|---:|---:|---:|
| `M0_v45_Ref` | **17,022** (61.36%) | **+0** | **7,190** (44.27%) | **+0** | **6,747** (41.54%) |
| `M1_v5_ERA5SM_FwdT2T3_Pillar2` | **17,124** (61.73%) | **+102** | **7,283** (44.84%) | **+93** | **6,773** (41.7%) |
| `M2_v5_MultiSeed_Neural_Fresh13` | **17,129** (61.75%) | **+107** | **7,295** (44.92%) | **+105** | **6,798** (41.86%) |
| `M3_v5_Unified_Cascade` | **17,108** (61.67%) | **+86** | **7,271** (44.77%) | **+81** | **6,786** (41.78%) |

- `M2` init weights: `{'stgnn_v3': 0.4422, 'televit_lite': 0.359, 'fresh13': 0.1988}` | `M2` stacker coefs: `{'lgb': 0.7726, 'lgb_fresh': 0.0, 'xgb': 0.0, 'cat': 0.0443, 'lr': 0.0}` (`alpha=1.2`)
- `M3` cascade weights: `Fresh={'focal_lgb': 0.45, 'lambdarank_z': 0.08, 'hard_xgb': 0.0, 'val_ap_before': 0.46812, 'val_ap_after': 0.46871}` | `Cont={'focal_lgb': 0.3, 'lambdarank_z': 0.08, 'hard_xgb': 0.45, 'val_ap_before': 0.76986, 'val_ap_after': 0.77049}`

### Top 15 đặc trưng quan trọng nhất (`M2_v5` LightGBM gain share)

| # | Feature | Gain Share |
|---:|---|---:|
| 1 | `nwp_aft_cloud_mean_t1` | 0.09457 |
| 2 | `nwp_vpd_t2_3x3` | 0.06127 |
| 3 | `nwp_vpd_t2` | 0.04401 |
| 4 | `nwp_et0_minus_rain_t1` | 0.03998 |
| 5 | `nwp_aft_swrad_mean_t1` | 0.03901 |
| 6 | `nwp_rain_t2_3x3` | 0.03246 |
| 7 | `days_to_tet` | 0.03199 |
| 8 | `nwp_vpd_t2_minus_t1` | 0.02713 |
| 9 | `nwp_rain_sum_3d_fwd` | 0.02464 |
| 10 | `nwp_rain_t2` | 0.02318 |
| 11 | `nwp_swrad_sum_t1` | 0.02121 |
| 12 | `era5_st07_max` | 0.01845 |
| 13 | `fresh_clim_x_eco_wave` | 0.01692 |
| 14 | `ecoregion_id` | 0.01685 |
| 15 | `nwp_rain_t3_3x3` | 0.01675 |

