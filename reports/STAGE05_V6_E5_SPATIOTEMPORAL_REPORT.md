# STAGE 05 v6 — E5: STACKING KHÔNG GIAN–THỜI GIAN (CHỌN ĐÚNG Ô & ĐÚNG NGÀY TRONG CỤM CHÁY)

- **L1 nền:** `P0` (protocol cũ) và `P1_m150` (refit đã chọn ở E1). **L2** = LightGBM residual trên `logit(p_L1)`.
- **L2 học** trên năm tinh chỉnh `2023H2–2024H1` (prediction OOF của P0), số vòng bằng CV 4 khối quý, Platt trên OOF. **L2 chấm** trên pseudo-test `2024H2–2025H1`. Test thật không dùng.
- `L2a_predgeom`: hình học prediction (ô lân cận 3×3/5×5, hôm qua, 3 horizon). `L2b_full`: + hình học điểm nóng VIIRS (vị trí trong ô, áp lực mép ô 5/10 km, chuỗi ngày cháy, xu hướng FRP) + ngữ cảnh. *NWP không có hướng gió → áp lực mép đẳng hướng.*
- KPI: TP @ ngân sách FP của E1, CI 95% bootstrap theo ngày, paired vs chính L1 nền.

## Horizon `24h` (ngân sách `7,277` FP)

| L2 @ L1 | PR-AUC | PR mới | PR đang cháy | PR ĐNB | TP @ ngân sách | ΔTP [CI 95%] | ΔPR [CI 95%] | FP: trễ / lân cận / thật |
|---|---|---|---|---|---|---|---|---|
| `L2a_predgeom@P0` | 0.4574→**0.4583** | 0.2504→0.2508 | 0.6035→0.6047 | 0.1820→0.1826 | 5,526→**5,523** | -3 [-32, +26] ❌ | +0.0009 [-0.0000, +0.0018] | 2,954/2,982/1,341 → 2,966/2,937/1,373 |
| `L2a_predgeom@P1_m150` | 0.4617→**0.4622** | 0.2539→0.2544 | 0.6079→0.6089 | 0.1865→0.1867 | 5,567→**5,586** | -1 [-37, +29] ❌ | +0.0006 [-0.0003, +0.0014] | 3,011/2,927/1,339 → 3,011/2,892/1,374 |
| `L2b_full@P0` | 0.4574→**0.4583** | 0.2504→0.2502 | 0.6035→0.6045 | 0.1820→0.1842 | 5,526→**5,528** | +16 [-32, +64] ❌ | +0.0009 [-0.0008, +0.0022] | 2,954/2,982/1,341 → 2,962/2,931/1,385 |
| `L2b_full@P1_m150` | 0.4617→**0.4609** | 0.2539→0.2522 | 0.6079→0.6076 | 0.1865→0.1872 | 5,567→**5,562** | -12 [-57, +29] ❌ | -0.0007 [-0.0024, +0.0006] | 3,011/2,927/1,339 → 3,011/2,897/1,369 |

Top feature của L2 (`L2a_predgeom@P1_m150`): `l1_nb5_max` 0.226, `l1_dz_lag1` 0.157, `l1_own_minus_nbmax` 0.109, `l1_z48` 0.063, `l1_nb3_mean` 0.061, `l1_z72_minus_z24` 0.057, `l1_nb3_max_lag1` 0.053, `l1_z72` 0.053, `l1_nb3_max` 0.051, `l1_n_nb_higher` 0.049

## Horizon `48h` (ngân sách `12,983` FP)

| L2 @ L1 | PR-AUC | PR mới | PR đang cháy | PR ĐNB | TP @ ngân sách | ΔTP [CI 95%] | ΔPR [CI 95%] | FP: trễ / lân cận / thật |
|---|---|---|---|---|---|---|---|---|
| `L2a_predgeom@P0` | 0.5514→**0.5521** | 0.3778→0.3788 | 0.7072→0.7077 | 0.2978→0.2983 | 11,533→**11,530** | +3 [-36, +48] ❌ | +0.0007 [+0.0004, +0.0010] | 3,963/6,842/2,178 → 3,959/6,783/2,240 |
| `L2a_predgeom@P1_m150` | 0.5577→**0.5581** | 0.3853→0.3859 | 0.7129→0.7132 | 0.3089→0.3091 | 11,631→**11,654** | +7 [-42, +46] ❌ | +0.0004 [+0.0000, +0.0007] | 3,978/6,814/2,192 → 3,978/6,745/2,259 |
| `L2b_full@P0` | 0.5514→**0.5531** | 0.3778→0.3782 | 0.7072→0.7094 | 0.2978→0.3032 | 11,533→**11,532** | +13 [-55, +95] ❌ | +0.0017 [-0.0003, +0.0034] | 3,963/6,842/2,178 → 3,960/6,763/2,260 |
| `L2b_full@P1_m150` | 0.5577→**0.5558** | 0.3853→0.3808 | 0.7129→0.7124 | 0.3089→0.3115 | 11,631→**11,614** | -33 [-117, +33] ❌ | -0.0019 [-0.0040, +0.0000] | 3,978/6,814/2,192 → 3,961/6,698/2,324 |

Top feature của L2 (`L2a_predgeom@P1_m150`): `l1_nb5_max` 0.350, `l1_own_minus_nbmax` 0.101, `l1_z72_minus_z24` 0.080, `l1_dz_lag1` 0.077, `l1_n_nb_higher` 0.065, `l1_nb3_max` 0.061, `l1_z24` 0.059, `l1_z72` 0.054, `l1_nb3_max_lag1` 0.039, `l1_z` 0.037

## Horizon `72h` (ngân sách `16,723` FP)

| L2 @ L1 | PR-AUC | PR mới | PR đang cháy | PR ĐNB | TP @ ngân sách | ΔTP [CI 95%] | ΔPR [CI 95%] | FP: trễ / lân cận / thật |
|---|---|---|---|---|---|---|---|---|
| `L2a_predgeom@P0` | 0.6051→**0.6070** | 0.4578→0.4595 | 0.7596→0.7612 | 0.3836→0.3860 | 16,764→**16,812** | +47 [-11, +97] ❌ | +0.0018 [+0.0012, +0.0025] | 4,116/9,773/2,834 → 4,083/9,793/2,848 |
| `L2a_predgeom@P1_m150` | 0.6110→**0.6120** | 0.4638→0.4646 | 0.7653→0.7664 | 0.3942→0.3956 | 16,951→**16,931** | -10 [-69, +49] ❌ | +0.0010 [+0.0003, +0.0016] | 4,124/9,767/2,830 → 4,096/9,764/2,862 |
| `L2b_full@P0` | 0.6051→**0.6097** | 0.4578→0.4615 | 0.7596→0.7645 | 0.3836→0.3912 | 16,764→**16,853** | +78 [-18, +178] ❌ | +0.0046 [+0.0023, +0.0065] | 4,116/9,773/2,834 → 4,085/9,775/2,863 |
| `L2b_full@P1_m150` | 0.6110→**0.6114** | 0.4638→0.4622 | 0.7653→0.7671 | 0.3942→0.3992 | 16,951→**16,867** | -84 [-186, +5] ❌ | +0.0004 [-0.0019, +0.0023] | 4,124/9,767/2,830 → 4,091/9,756/2,876 |

Top feature của L2 (`L2b_full@P0`): `ctx_nwp_gust_max_t1` 0.112, `l1_z72_minus_z24` 0.088, `ctx_eco_fire_1d` 0.078, `l1_nb5_max` 0.076, `ctx_nwp_aft_cloud_mean_t1` 0.075, `ctx_nwp_aft_vpd_max_t1` 0.060, `ctx_log1p_days_since_fire` 0.054, `ctx_nwp_rain_t2` 0.054, `ctx_ecoregion_id` 0.047, `ctx_nwp_rain_t1` 0.045

## Chẩn đoán: L2 có học được tín hiệu nào không?

Lợi ích PR-AUC **trong cùng năm** (OOF CV 4 khối quý trên năm tinh chỉnh). Đây là cận trên, chưa có chuyển dịch giữa các năm:

| Horizon | L2 | ΔPR OOF trong năm | Số vòng tốt nhất theo khối | Feature điểm nóng trong top-15 |
|---|---|---|---|---|
| 24h | `L2a_predgeom` | +0.00001 | [43, 41, 36, 1] | — |
| 24h | `L2b_full` | +0.00033 | [89, 108, 19, 7] | `hs_fire_days_7d` 0.024 |
| 48h | `L2a_predgeom` | +0.00013 | [9, 27, 22, 1] | — |
| 48h | `L2b_full` | +0.00075 | [175, 161, 13, 1] | `hs_fire_days_7d` 0.033 |
| 72h | `L2a_predgeom` | +0.00005 | [35, 13, 28, 2] | — |
| 72h | `L2b_full` | +0.00181 | [212, 201, 25, 1] | `hs_fire_days_7d` 0.039 |

## Kết luận E5

1. **Không chấp nhận E5.** Trên L1 đã chọn (`P1_m150`), số horizon có CI ΔTP > 0: L2a = 0/3, L2b = 0/3. Cần 3/3 mới chấp nhận. Các ΔTP đều nằm trong vùng nhiễu (±60–100 TP, Phase 0).
2. **Nguyên nhân không phải do chuyển dịch giữa các năm.** Ngay trong cùng năm, L2 chỉ thêm tối đa +0.0018 PR-AUC. Early-stopping dừng ở 1–40 vòng với feature hình học prediction. L1 đã có `neighbor_3x3_fire_lag1_3d`, `nb5x5_fire_1d`, `persistence_*` và `hotspot_count`, nên thông tin không gian–thời gian ở mức ô 0.25° **đã bão hoà**.
3. **Vị trí điểm nóng bên trong ô và áp lực mép ô không mang tín hiệu.** Feature `hs_dlat/dlon/rad` và `edge5/edge10` không lọt top-15. Chỉ có `hs_fire_days_7d` xuất hiện, và nó trùng với persistence. Lửa lan sang ô bên cạnh hay không gần như ngẫu nhiên khi chỉ biết vị trí điểm nóng hôm nay (NWP không có hướng gió).
4. **Cơ cấu FP gần như không đổi** (trễ / lân cận / thật). L2 chỉ đổi vài chục FP "lân cận" lấy FP "thật", nên không giảm FP về bản chất. Khoảng 80% FP còn lại là "cận trúng". Chúng là giới hạn của nhãn theo ô–ngày, không phải lỗi xếp hạng mà mô hình sửa được.
5. **Hệ quả cho kế hoạch:** không đầu tư CNN/ConvLSTM trên lưới (cùng đầu vào, tín hiệu OOF ≈ 0). Nên chuyển nỗ lực sang **E3/E4** (độ tin cậy nhãn, mô hình tách theo chế độ cháy) và **E6** (feature mới có thông tin độc lập, ví dụ hướng gió nếu lấy được từ ERA5 u10/v10). Pipeline cuối giữ **L1 = refit (E1) + ngưỡng theo ngân sách FP/ngày**, không có tầng L2.

