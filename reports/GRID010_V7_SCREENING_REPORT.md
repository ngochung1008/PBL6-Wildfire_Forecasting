# Lưới 0.1° — v7: sàng lọc kiến trúc, bộ đặc trưng và dữ liệu mới (fold A + B)

Ngày 24/12/2026 · nhánh `feat/upgrade-model` · nhãn LU (VIIRS S-NPP ∪ NOAA-20) · so sánh với mô hình đang dùng **v5U**.
Kế hoạch gốc: [GRID010_V7_ARCHITECTURE_PLAN.md](GRID010_V7_ARCHITECTURE_PLAN.md) và [GRID010_V5U_ERROR_DATA_REVIEW.md](GRID010_V5U_ERROR_DATA_REVIEW.md).
Test thật (2025–2026) **không** dùng ở đây. Mọi con số đều lấy trên năm đánh giá của fold A (2023) và fold B (2024).

---

## 0. Tóm tắt

| Câu hỏi | Kết quả |
|---|---|
| Bỏ nhóm MODIS (thực vật/LST) và 15 đặc trưng không đóng góp; bỏ thêm ENSO | **LightGBM: hòa** (±0.002 ở từng thành viên, ±0.0005 khi đã trộn). **U-Net: có hại**: fs2 làm PR-AUC giảm 0.0036–0.0041, cháy mới giảm 0.005–0.009. → Giữ nguyên bộ đặc trưng. |
| Thêm dữ liệu mây (MODIS FireMask) + diện tích đã cháy (MCD64A1) ở 0.1° | **LightGBM: hòa** (mô hình có dùng, chiếm 11–23% gain, nhưng PR-AUC không tăng). **U-Net: hòa hoặc hơi hại** (24h −0.0014). → Không thêm. |
| Loss bỏ qua ô âm bị mây che (cm) | **Có hại**: −0.0009 đến −0.0024, kể cả trên chỉ số đã bỏ ô mây. |
| Loss phụ chấm theo vùng 3×3 (tol) | Một mạng đơn: PR hòa, zones40 tăng +0.009 đến +0.013 (fold B). Khi gộp 3 seed: **cháy mới +0.002 đến +0.003** so với U-Net gộp 3 seed (fold A, có ý nghĩa). |
| Kiến trúc mới M1–M5 | Không kiến trúc nào **một mình** vượt v5U ổn định. M1s (SPPF) và M2b (transformer thời gian) tăng nhẹ ở 48–72h fold B. Biên độ tăng nhỏ hơn dao động do seed. |
| **Phát hiện chính** | Riêng việc đổi seed đã làm PR-AUC dao động ±0.003, lớn hơn mọi khác biệt kiến trúc. **Gộp nhiều seed (ensemble) mới là đòn bẩy thật.** |
| **Ứng viên tốt nhất: E9** | Trung bình 9 U-Net (u1 ×3 seed + u1 có loss 3×3 ×3 + M1s ×3), trộn với cặp LightGBM của v5U theo đúng công thức v5U. **PR-AUC tăng ở cả 6 ô (2 fold × 3 khung giờ), khoảng tin cậy 95% đều dương**: +0.0019 đến +0.0049. Cháy mới +0.000 đến +0.008. Số ca báo đúng ở cùng số báo giả tăng +148 đến +586 ca/năm. |
| **Đã đưa vào dùng (F5)** | E9 đã train trên F5 ($0,86) và thay v5U trong `shared/`. PR tune 2026 là 0,383 / 0,492 / 0,554, so với v5U 0,379 / 0,488 / 0,549. Chi tiết ở mục 7. |
| PR-AUC 0.6? | Chưa: E9 24h đạt 0.398–0.423, 72h đạt 0.567–0.575. Kết luận ở báo cáo trước vẫn đúng: trần nằm ở nhãn và dữ liệu, không ở kiến trúc mạng. |
| Chi phí | Modal ≈ $3,29 hôm nay (sàng lọc $2,05 · P2 $1,09 · tải dữ liệu $0,08 · thử nhanh $0,07). Thêm E9 F5 $0,86 → tổng hôm nay $4,15; credit tháng 12 còn ≈ $1,4. CPU máy: LightGBM 16 lượt (~1 h, 4 tiến trình song song) + chấm điểm. |

---

## 1. Thiết lập chung

**Fold**

| Fold | Train | Tune (chọn epoch, fit trộn, isotonic, ngưỡng) | Đánh giá |
|---|---|---|---|
| A | 2012-03 .. 2021 | 2022 | 2023 |
| B | 2012-03 .. 2022 | 2023 | 2024 |

**Công thức trộn (giống v5U):** p = σ(a·logit(L2) + b·logit(U) + c). Hệ số học bằng hồi quy logistic trên năm tune.
- L2 = trung bình 2 LightGBM (U-cond, U-2018).
- U = U-Net (hoặc trung bình các U-Net khi gộp).

Mọi ứng viên đều chấm trên **đúng các dòng (ngày × ô) của v5U**, khoảng 1,0 triệu dòng mỗi năm.

**Chỉ số**

| Tên | Ý nghĩa |
|---|---|
| PR-AUC | trên mọi dòng LU của năm đánh giá |
| PR-AUC cháy mới (new7) | chỉ trên ô "sạch" (vùng 3×3 không cháy trong t0-6..t0) |
| PR mây (pr_cloud) | bỏ các ô âm mà mọi ngày trong cửa sổ đều bị mây che lúc Aqua 13:30 (tỉ lệ quang < 0.25) |
| precision / recall (tầng A) | isotonic + ngưỡng F1 chọn trên năm tune |
| precision / recall 3×3 | báo trúng nếu có cháy trong vùng 3×3 / cháy được bắt nếu có cảnh báo trong vùng 3×3 |
| TP @ FP v5U | số ca báo đúng khi cho phép đúng bằng số báo giả của v5U |
| zones40 | tỉ lệ sự kiện cháy mới được phủ bởi 40 vùng canh/ngày (NMS trên ô sạch) |

**Kiểm định:** bootstrap 200 lần theo ngày, có ghép cặp: mọi ứng viên dùng chung các lần rút ngày. [lo, hi] là khoảng tin cậy 95%. ✓ = khoảng tin cậy nằm hẳn trên 0, ✗ = nằm hẳn dưới 0.

**Quy tắc**
- Loại ở vòng sàng lọc (P1): ΔPR < +0.002 **và** Δcháy mới < +0.002.
- Chấp nhận ở P2: ΔPR có CI dưới > 0 trên **cả 2 fold** ở ≥ 2/3 khung giờ; cháy mới và zones40 không giảm có ý nghĩa.

**Mốc v5U trên năm đánh giá**

| v5U | A 24h | A 48h | A 72h | B 24h | B 48h | B 72h |
|---|---|---|---|---|---|---|
| PR-AUC | 0.4201 | 0.5174 | 0.5702 | 0.3963 | 0.5015 | 0.5632 |
| PR-AUC cháy mới | 0.1250 | 0.2201 | 0.2904 | 0.1019 | 0.1940 | 0.2615 |
| precision (tầng A) | 0.365 | 0.428 | 0.476 | 0.379 | 0.455 | 0.492 |
| recall (tầng A) | 0.520 | 0.583 | 0.605 | 0.458 | 0.525 | 0.575 |
| precision 3×3 | 0.819 | 0.874 | 0.906 | 0.847 | 0.900 | 0.919 |
| recall 3×3 | 0.699 | 0.765 | 0.787 | 0.651 | 0.720 | 0.775 |
| cảnh báo / ngày | 146 | 238 | 300 | 122 | 203 | 280 |
| zones40 | 0.547 | 0.499 | 0.465 | 0.565 | 0.523 | 0.493 |

---

## 2. Bỏ / không bỏ đặc trưng

Bộ đặc trưng:

| Tên | Nội dung |
|---|---|
| fs0 | bộ gốc của v5U |
| fs1 | fs0 − nhóm MODIS (ndvi, evi, ndmi, lst, *_anom, *_chg32, vi_age, lst_age) − 15 đặc trưng không đóng góp ở cả 6 mô hình sản xuất (`T_holiday_bridge`, `s_road_dist_km`, `nb1_modis_7d`, `nb2_agro_7d`, `nb2_ff_7d`, `nb_below_ff_3d`, `nwp_dry_run_end`, `vi_age`, `lst_age`, `nb1_wild_30d`, `wild_7d`, `dry_days`, `T_ram_thang_bay_window`, `ep_len_last`, `lead_days`) |
| fs2 | fs1 − ENSO (`oni_asof`, `oni_trend3m`) |
| fs0ob | fs0 + 9 đặc trưng mây / diện tích đã cháy (mục 3) |

### 2.1 Từng thành viên LightGBM (PR-AUC năm đánh giá, trainer và tham số giữ nguyên)

| Fold | Thành viên | Khung | fs0 (v5U) | fs1 | fs2 | fs0ob |
|---|---|---|---|---|---|---|
| A | U-cond | 24h | 0.3947 | 0.3956 | 0.3935 | 0.3930 |
| A | U-cond | 48h | 0.4930 | 0.4919 | 0.4936 | 0.4918 |
| A | U-cond | 72h | 0.5482 | 0.5491 | 0.5485 | 0.5483 |
| A | U-2018 | 24h | 0.3918 | 0.3937 | 0.3932 | 0.3918 |
| A | U-2018 | 48h | 0.4910 | 0.4905 | 0.4927 | 0.4914 |
| A | U-2018 | 72h | 0.5449 | 0.5447 | 0.5439 | 0.5444 |
| B | U-cond | 24h | 0.3729 | 0.3735 | 0.3753 | 0.3752 |
| B | U-cond | 48h | 0.4786 | 0.4780 | 0.4788 | 0.4805 |
| B | U-cond | 72h | 0.5418 | 0.5397 | 0.5419 | 0.5418 |
| B | U-2018 | 24h | 0.3747 | 0.3742 | 0.3754 | 0.3741 |
| B | U-2018 | 48h | 0.4782 | 0.4769 | 0.4778 | 0.4790 |
| B | U-2018 | 72h | 0.5400 | 0.5403 | 0.5407 | 0.5411 |

Mọi chênh lệch đều nằm trong ±0.0025 và đổi dấu giữa hai fold. Không có xu hướng.

### 2.2 Cặp LightGBM trộn với U-Net u1 của v5U (ΔPR so với v5U)

| Ứng viên | A 24h | A 48h | A 72h | B 24h | B 48h | B 72h |
|---|---|---|---|---|---|---|
| L2 fs1 + u1 | −0.0000 | −0.0002 | +0.0002 | −0.0001 | −0.0005 ✗ | −0.0004 ✗ |
| L2 fs2 + u1 | −0.0002 | +0.0002 | −0.0001 | +0.0003 | −0.0002 | +0.0000 |
| L2 fs0ob + u1 | +0.0002 | −0.0002 | +0.0001 | +0.0001 | +0.0002 | +0.0001 |

Cháy mới thay đổi trong khoảng −0.0007 đến +0.0007, zones40 trong khoảng −0.001 đến +0.004, tất cả trong nhiễu. Kết luận cho LightGBM: **bỏ hay không bỏ đều như nhau**. fs2 nhẹ hơn 15 đặc trưng nhưng không chính xác hơn, nên không có lý do để đổi.

### 2.3 U-Net (fold B, 1 seed, đã trộn với L2 cùng bộ đặc trưng)

| Ứng viên | ΔPR 24h | ΔPR 48h | ΔPR 72h | Δcháy mới 24h | Δcháy mới 72h |
|---|---|---|---|---|---|
| `unet` (fs0, u1 chạy lại) | −0.0006 | +0.0001 | +0.0004 | −0.0002 | +0.0034 ✓ |
| `unet:fs1` | −0.0007 | −0.0010 ✗ | −0.0002 | −0.0017 | +0.0027 ✓ |
| `unet:fs2` | **−0.0037 ✗** | **−0.0041 ✗** | **−0.0036 ✗** | **−0.0071 ✗** | **−0.0053 ✗** |
| `m1:fs1` | −0.0038 ✗ | −0.0037 ✗ | −0.0032 ✗ | −0.0042 | −0.0020 |

U-Net dùng được ENSO (`oni_asof`) làm tín hiệu theo năm. Bỏ nó làm mất 0.004 PR-AUC, nên **giữ ENSO**. Bỏ MODIS + đặc trưng không đóng góp (fs1) gần như hòa ở `unet`, nhưng có hại ở M1.

---

## 3. Dữ liệu mới: mây và diện tích đã cháy ở 0.1°

**Nguồn**
- MOD14A1 / MYD14A1 FireMask: lớp quan sát được 3, 5, 7, 8, 9; lớp mây 4.
- MCD64A1: Burn_Date / Uncertainty / QA, lấy từ Planetary Computer.
- Gộp từ pixel lên ô 0.1° trên Modal CPU (61 giây, $0,08).

**9 đặc trưng as-of** (causal, diện tích đã cháy trễ 45 ngày):
- `obs_clear_1d/3d/7d`, `obs_cloudy_7d`, `obs_clear_nb1_3d`
- `ba_frac_365d_l45`, `ba_frac_nb2_365d_l45`, `ba_frac_3y_l45`, `ba_dsince_l45`

**Kết quả**

| Ứng viên | ΔPR 24h | ΔPR 48h | ΔPR 72h | Δcháy mới 24h | zones40 24h |
|---|---|---|---|---|---|
| LightGBM fs0ob + u1 (fold A) | +0.0002 | −0.0002 | +0.0001 | −0.0006 | +0.0006 |
| LightGBM fs0ob + u1 (fold B) | +0.0001 | +0.0002 | +0.0001 | +0.0007 | +0.0038 |
| U-Net `unet:ob` (fold B) | −0.0014 ✗ | −0.0005 | −0.0000 | −0.0035 | −0.0088 ✗ |
| `unet:ob` trộn với L2 fs0ob | −0.0014 ✗ | −0.0004 | −0.0001 | −0.0031 | −0.0085 ✗ |

LightGBM có dùng các đặc trưng mới, chiếm 11–23% tổng gain. Dù vậy PR-AUC không tăng, vì thông tin "ô có bị mây che không" đã có sẵn gián tiếp qua đặc trưng lịch sử cháy và mưa/độ ẩm. **Không thêm vào mô hình.** Dữ liệu vẫn được giữ ở `data/v5/cube/obs_burn/` và `obsfeat_lu/` để dùng cho chỉ số "PR mây" và phân tích lỗi.

---

## 4. Loss bỏ qua ô bị mây che (cm)

Ô âm bị bỏ khỏi loss nếu mọi ngày trong cửa sổ dự báo đều bị mây che lúc 13:30 (tỉ lệ quang < 0.25).

| Fold B | 24h | 48h | 72h |
|---|---|---|---|
| ΔPR (mọi dòng) | −0.0024 ✗ | −0.0016 ✗ | −0.0009 ✗ |
| ΔPR mây (đã bỏ ô âm bị mây) | −0.0020 ✗ | – | – |
| zones40 | +0.0052 | +0.0090 ✓ | – |

Mạng học "ô mây = không biết" nên đẩy xác suất lên ở vùng mây, làm tăng báo giả ở những nơi thực ra không cháy. **Không dùng.**

---

## 5. Vòng sàng lọc kiến trúc (P1, fold B, seed 1)

Mọi mạng dùng **cùng đầu vào, cùng dự báo NWP mô phỏng, cùng mục tiêu, cùng early-stopping** như u1 (script 23 giữ nguyên). Script: [33_g010_arch_zoo_modal.py](../ml_pipeline/06_grid010/33_g010_arch_zoo_modal.py).

**Kiểm tra tái tạo (P0):** `unet` chạy lại đạt tune AP 0.5000, u1 gốc là 0.4993, chênh +0.0007, đạt ngưỡng ±0.005.

| Mã | Kiến trúc | Tham số | s/epoch (T4) | Epoch | Tune AP TB | U-Net một mình: PR 24h | ΔPR 24h | ΔPR 48h | ΔPR 72h | Δcháy mới 72h | Δzones40 24h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unet | U-Net u1 (BatchNorm 64/128/256) | 1.95M | 19 | 13 | 0.5000 | 0.3928 | −0.0006 | +0.0001 | +0.0004 | +0.0034 ✓ | +0.0087 |
| m1 | ResSE (GroupNorm + SE có mùa) + ASPP + dilated refine | 2.63M | 45 | 10 | 0.4989 | 0.3907 | −0.0020 ✗ | −0.0007 | −0.0009 | −0.0005 | −0.0039 |
| **m1s** | m1 với SPPF (kiểu YOLO/Darknet) thay ASPP | 2.30M | 45 | 13 | **0.5023** | **0.3947** | +0.0002 | **+0.0011 ✓** | **+0.0015 ✓** | **+0.0042 ✓** | −0.0015 |
| m1c | m1 + CBAM không gian | 2.63M | 53 | 10 | 0.4979 | 0.3891 | −0.0034 ✗ | −0.0022 ✗ | −0.0017 ✗ | −0.0027 | −0.0036 |
| m1:tol | m1 + loss 3×3 | 2.63M | 46 | 10 | 0.4964 | 0.3871 | −0.0041 ✗ | −0.0025 ✗ | −0.0021 ✗ | −0.0030 | −0.0046 |
| m2a | u1 + TCN 30 ngày × 16 kênh | 1.98M | 39 | 13 | 0.5007 | 0.3931 | −0.0002 | +0.0002 | +0.0012 ✓ | +0.0059 ✓ | +0.0021 |
| **m2b** | u1 + transformer thời gian (2 lớp kiểu BertLayer, CLS) | 2.01M | **204** | 17 | **0.5041** | 0.3938 | +0.0004 | +0.0014 | **+0.0018 ✓** | +0.0035 | +0.0035 |
| m3 | TransUNet: ConvNeXt + 3 lớp transformer trên 37×19 token | 2.38M | 52 | 13 | 0.4992 | 0.3915 | −0.0016 | −0.0006 | −0.0007 | +0.0001 | −0.0032 |
| m4 | u1 + deformable conv theo gió/địa hình | 1.99M | 39 | 13 | 0.4969 | 0.3917 | −0.0013 ✗ | −0.0010 ✗ | −0.0004 | +0.0015 | −0.0011 |
| m5 | SegFormer-lite (attention hiệu quả, Mix-FFN) | 3.80M | 37 | 13 | 0.5010 | 0.3938 | −0.0001 | +0.0005 | +0.0007 | +0.0000 | +0.0045 |
| unet:tol | u1 + 3 đầu ra phụ trên mục tiêu 3×3 (trọng số 0.3) | 1.95M | 19 | 13 | 0.4998 | 0.3926 | −0.0005 | −0.0002 | +0.0000 | +0.0026 | **+0.0133 ✓** |

(Δ so với v5U; vùng 3×3 zones40: tol +0.013 / +0.011 / +0.009 ở 24/48/72h, đều ✓.)

**Đọc bảng**
- Không kiến trúc nào vượt quy tắc loại ở 24h. Ở 72h có M1s, M2a, M2b vượt nhẹ.
- Nhưng chính `unet`, tức u1 chạy lại với seed khác, cũng đạt +0.0034 cháy mới ở 72h. **Dao động do seed ngang với phần tăng**, nên phải kiểm lại bằng nhiều seed (mục 6).
- M3 (transformer không gian), M4 (deformable conv) và M5 (SegFormer) không thắng. Bối cảnh xa đã có sẵn trong đặc trưng LightGBM và trong NWP. CBAM và ResSE+GroupNorm còn kém hơn BatchNorm của u1.
- M2b là kiến trúc đơn tốt nhất theo tune AP, nhưng chậm gấp 10 lần (58 phút/lượt, ≈ $0,7). P2 cho M2b cần ≈ $3,5, vượt số credit còn lại, nên **tạm hoãn**.

---

## 6. P2: nhiều seed, cả hai fold

Chạy lại `unet`, `unet:tol` và `m1s` với seed 1, 2, 3 trên fold A và B, tổng 15 lượt mới ($1,09). Gộp = trung bình xác suất U-Net của các seed (và các kiến trúc), **rồi** trộn với L2 bằng công thức v5U.

### 6.1 Một seed thì dao động bao nhiêu?

| ΔPR so với v5U | A 24h | A 48h | A 72h | B 24h | B 48h | B 72h |
|---|---|---|---|---|---|---|
| unet s1 / s2 / s3 | −0.0016 / −0.0002 / −0.0029 | −0.0020 / +0.0000 / −0.0016 | −0.0020 / +0.0002 / −0.0009 | −0.0006 / −0.0036 / −0.0041 | +0.0001 / −0.0028 / −0.0033 | +0.0004 / −0.0022 / −0.0022 |
| m1s s1 / s2 / s3 | −0.0009 / −0.0013 / −0.0010 | −0.0010 / −0.0005 / +0.0002 | −0.0008 / +0.0005 / +0.0003 | +0.0002 / −0.0019 / −0.0045 | +0.0011 / −0.0020 / −0.0030 | +0.0015 / −0.0016 / −0.0024 |
| unet:tol s1 / s2 / s3 | −0.0004 / −0.0019 / −0.0028 | −0.0002 / −0.0024 / −0.0019 | +0.0000 / −0.0020 / −0.0016 | −0.0005 / −0.0014 / −0.0016 | −0.0002 / −0.0016 / −0.0014 | +0.0000 / −0.0014 / −0.0017 |

Một mạng đơn dao động khoảng **0.003–0.004 PR-AUC** chỉ vì seed. u1 trong v5U là một seed "may mắn" ở fold B. Vì vậy so sánh 1 seed với 1 seed giữa các kiến trúc là không đáng tin.

### 6.2 Gộp seed và gộp kiến trúc: ΔPR-AUC so với v5U

| Ứng viên (số U-Net) | A 24h | A 48h | A 72h | B 24h | B 48h | B 72h |
|---|---|---|---|---|---|---|
| unet ×3 (3) | +0.0018 | +0.0025 ✓ | +0.0030 ✓ | −0.0001 | +0.0011 | +0.0021 ✓ |
| m1s ×3 (3) | +0.0019 | +0.0031 ✓ | +0.0037 ✓ | +0.0004 | +0.0015 ✓ | +0.0024 ✓ |
| unet:tol ×3 (3) | +0.0016 | +0.0020 ✓ | +0.0024 ✓ | +0.0014 ✓ | +0.0019 ✓ | +0.0024 ✓ |
| unet ×3 + m1s ×3 (6) | +0.0029 ✓ | +0.0043 ✓ | +0.0049 ✓ | +0.0011 | +0.0023 ✓ | +0.0036 ✓ |
| unet ×3 + tol ×3 (6) | +0.0024 ✓ | +0.0031 ✓ | +0.0036 ✓ | +0.0015 | +0.0025 ✓ | +0.0035 ✓ |
| m1s ×3 + tol ×3 (6) = **E6** | +0.0028 ✓ | +0.0040 ✓ | +0.0046 ✓ | +0.0021 ✓ | +0.0030 ✓ | +0.0039 ✓ |
| unet ×3 + m1s ×3 + tol ×3 (9) = **E9** | **+0.0030 ✓** | **+0.0042 ✓** | **+0.0049 ✓** | **+0.0019 ✓** | **+0.0030 ✓** | **+0.0042 ✓** |

Khoảng tin cậy 95% của E9: A [+0.0008, +0.0051] / [+0.0025, +0.0060] / [+0.0035, +0.0063]; B [+0.0003, +0.0032] / [+0.0020, +0.0042] / [+0.0032, +0.0052].

### 6.3 PR-AUC cháy mới (Δ so với v5U)

| Ứng viên | A 24h | A 48h | A 72h | B 24h | B 48h | B 72h |
|---|---|---|---|---|---|---|
| unet ×3 | +0.0023 | +0.0040 | +0.0035 | −0.0002 | +0.0017 | +0.0054 ✓ |
| m1s ×3 | +0.0035 | +0.0053 ✓ | +0.0046 | −0.0033 | +0.0002 | +0.0048 |
| unet:tol ×3 | +0.0043 ✓ | +0.0064 ✓ | +0.0066 ✓ | −0.0006 | +0.0008 | +0.0050 |
| E6 | +0.0058 ✓ | +0.0086 ✓ | +0.0083 ✓ | −0.0009 | +0.0024 | +0.0075 ✓ |
| **E9** | **+0.0053 ✓** | **+0.0082 ✓** | **+0.0078 ✓** | **+0.0000** | **+0.0033** | **+0.0085 ✓** |

### 6.4 Phần lợi của kiến trúc sau khi đã gộp seed (Δ so với unet ×3)

| Ứng viên | ΔPR A 24/48/72h | ΔPR B 24/48/72h | Δcháy mới A 24/48/72h | Δcháy mới B 24/48/72h |
|---|---|---|---|---|
| m1s ×3 | +0.0001 / +0.0006 / +0.0007 | +0.0004 / +0.0004 / +0.0003 | +0.0012 / +0.0013 / +0.0012 | −0.0031 ✗ / −0.0015 / −0.0007 |
| unet:tol ×3 | −0.0002 / −0.0005 / −0.0006 | +0.0015 ✓ / +0.0008 / +0.0004 | +0.0020 / +0.0024 ✓ / +0.0032 ✓ | −0.0004 / −0.0009 / −0.0004 |
| **E9** | **+0.0013 ✓ / +0.0017 ✓ / +0.0019 ✓** | **+0.0020 ✓ / +0.0020 ✓ / +0.0021 ✓** | +0.0030 ✓ / +0.0043 ✓ / +0.0043 ✓ | +0.0002 / +0.0016 / +0.0030 ✓ |

Đọc bảng:
- Đổi riêng sang M1s (cùng 3 seed) gần như không thêm gì.
- **Trộn nhiều loại mạng với nhau** (u1, u1+tol, M1s) thêm +0.0013 đến +0.0021 PR-AUC trên nền gộp seed. Khoảng tin cậy dương ở cả 6 ô. Các mạng sai theo những kiểu khác nhau nên bù cho nhau.
- Loss 3×3 thêm phần cháy mới ở fold A.

### 6.5 E9 so với v5U: precision / recall / PR-AUC (tầng A, ngưỡng F1 chọn trên năm tune)

| Fold | Khung | Mô hình | PR-AUC | PR cháy mới | precision | recall | cảnh báo/ngày | precision 3×3 | recall 3×3 | zones40 | TP @ FP v5U |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 24h | v5U | 0.4201 | 0.1250 | 0.365 | 0.520 | 146 | 0.819 | 0.699 | 0.547 | 19,373 |
| A | 24h | **E9** | **0.4232** | **0.1304** | 0.373 | 0.517 | 142 | 0.830 | 0.692 | 0.555 | **19,569 (+196)** |
| A | 48h | v5U | 0.5174 | 0.2201 | 0.428 | 0.583 | 238 | 0.874 | 0.765 | 0.499 | 37,002 |
| A | 48h | **E9** | **0.5216** | **0.2283** | 0.452 | 0.563 | 217 | 0.893 | 0.741 | 0.506 | **37,588 (+586)** |
| A | 72h | v5U | 0.5702 | 0.2904 | 0.476 | 0.605 | 300 | 0.906 | 0.787 | 0.465 | 51,826 |
| A | 72h | **E9** | **0.5750** | **0.2982** | 0.474 | 0.616 | 307 | 0.908 | 0.793 | 0.471 | **52,348 (+522)** |
| B | 24h | v5U | 0.3963 | 0.1019 | 0.379 | 0.458 | 122 | 0.847 | 0.651 | 0.565 | 16,774 |
| B | 24h | **E9** | **0.3982** | 0.1019 | 0.378 | 0.467 | 125 | 0.847 | 0.652 | 0.570 | **16,922 (+148)** |
| B | 48h | v5U | 0.5015 | 0.1940 | 0.455 | 0.525 | 203 | 0.900 | 0.720 | 0.523 | 32,918 |
| B | 48h | **E9** | **0.5045** | **0.1973** | 0.444 | 0.546 | 216 | 0.899 | 0.729 | 0.531 | **33,108 (+190)** |
| B | 72h | v5U | 0.5632 | 0.2615 | 0.492 | 0.575 | 280 | 0.919 | 0.775 | 0.493 | 48,654 |
| B | 72h | **E9** | **0.5673** | **0.2700** | 0.503 | 0.568 | 271 | 0.930 | 0.756 | 0.500 | **48,938 (+284)** |

Precision và recall ở tầng A đổi chỗ cho nhau tùy ngưỡng F1 mà năm tune chọn. Chỉ số không phụ thuộc ngưỡng là **TP ở cùng số báo giả**: E9 luôn bắt thêm 148–586 ca/năm (khoảng +0.6% đến +1.6%), CI dương ở 5/6 ô. Ô B 24h có CI [−14, +232].

---

## 7. Kết luận và đề xuất

1. **Ứng viên v7 = E9.** Giữ cặp LightGBM của v5U (fs0); thay U-Net u1 bằng trung bình 9 U-Net: u1 ×3 seed + u1 có loss 3×3 ×3 seed + M1s ×3 seed. Trộn theo đúng công thức v5U.
   - E9 đạt quy tắc chấp nhận P2 ở **cả 6/6 ô** (cần ≥ 4/6). Cháy mới và zones40 không giảm ở ô nào.
   - Mức tăng là thật nhưng nhỏ: **PR-AUC +0.002 đến +0.005**, tức tương đối +0.5% đến +0.9%.
   - Lưu ý chọn lọc: đã thử 4 tổ hợp trên chính năm đánh giá. E9 là tổ hợp "dùng tất cả" nên ít phụ thuộc vào lựa chọn nhất. Muốn số đo cuối không thiên lệch thì cần test thật hoặc fold F5 (chỉ để tham khảo).
2. **Giữ nguyên bộ đặc trưng** (không bỏ MODIS, không bỏ ENSO), **không thêm** dữ liệu mây/diện tích cháy, **không dùng** loss bỏ ô mây.
3. **Hoãn M2b.** Nó là mạng đơn tốt nhất theo tune AP nhưng chậm gấp 10 lần. Có thể thử khi credit Modal được cấp lại (01/01): thêm M2b ×3 vào E9 sẽ tốn ≈ $2,1 cho fold A+B.
4. **PR-AUC 0.6 ở 24h vẫn ngoài tầm** với dữ liệu và nhãn hiện tại. Mọi thay đổi mạng chỉ dịch được vài phần nghìn. Như báo cáo rà soát lỗi đã chỉ ra:
   - 58% số điểm dương chỉ có 1 điểm VIIRS;
   - 76% chỉ được một trong hai vệ tinh thấy;
   - 73,5% báo giả là cháy ở ô bên cạnh.

   Muốn tăng mạnh phải đổi cách đo, ví dụ chấm theo vùng 3×3: precision ≈ 0.83–0.93 và recall ≈ 0.65–0.79 ngay với mô hình hiện tại.

**Đã đưa E9 vào dùng (2026-12-24, theo duyệt của người dùng):**
- 9 U-Net trên fold F5: một phiên Modal, 9 T4 song song, khoảng 13 phút, $0,86. AP tune 0,467–0,471 (u1: 0,468).
- Trộn và đóng gói bằng `39_g010_e9_package.py`. Trên fold A, B, script này cho PR trùng 6/6 với script 38.
- Kết quả trên F5:

  | | PR tune 2026-01..07 (24h / 48h / 72h) | PR sau đợt mất dữ liệu 2026-10-23..12-10 (tham khảo) |
  |---|---|---|
  | E9 | 0,383 / 0,492 / 0,554 | 0,260 / 0,336 / 0,367 |
  | v5U | 0,379 / 0,488 / 0,549 | 0,259 / 0,333 / 0,363 |

  ΔPR (E9 − v5U) sau đợt mất dữ liệu, CI 95%: [−0,004; 0,009], [−0,002; 0,006], [0,000; 0,008].
- Suy luận bằng `e9_infer.py` (kế thừa `v5u_infer.py`) và `e9_nets.py`. Hindcast so với lần chạy F5 đã lưu cho Spearman 0,993–0,995.
- Chính sách cảnh báo (script 20, `g010_e9_policy_eval*.json`):
  - cháy mới có cảnh báo trong 3×3: 63–68%, ngang v5U ±1 điểm;
  - 40 vùng tầng B: +0,5..+0,9 điểm ở 6/6 ô;
  - GFA bỏ đất trồng: giảm 0..2 điểm.
- `shared/models/v5u` được thay bằng `shared/models/e9` (23 file, 92 MB); README đã cập nhật.

---

## 8. Chi phí

| Hạng mục | Nơi chạy | Thời gian | Chi phí |
|---|---|---|---|
| Tải mây + diện tích cháy 2012–2026 | Modal CPU | 61 s (song song theo sản phẩm × năm) | $0,08 |
| Chạy thử nhanh 8 kiến trúc | Modal T4 | ~1 phút/lượt | $0,07 |
| P1 sàng lọc 16 lượt | Modal T4 ×16 song song | 63 phút (M2b dài nhất; còn lại 4–11 phút) | $2,05 |
| P2 15 lượt | Modal T4 ×15 song song | 13 phút | $1,09 |
| LightGBM fs1/fs2/fs0ob (36 lượt thành viên) | CPU máy, 4 tiến trình × 3 luồng | ~60 phút | $0 |
| Dựng đặc trưng (37) | CPU máy | 31 s | $0 |
| Chấm điểm (38), mỗi khung giờ | CPU máy, 3 tiến trình song song | 6–17 phút | $0 |
| E9 trên F5: 9 U-Net | Modal T4 ×9 song song | 13 phút | $0,86 |
| Trộn + đóng gói (39), QA hindcast, chính sách (20) | CPU máy | 2 + 5 + 2 × 10 phút | $0 |

---

## 9. Tệp

| Tệp | Nội dung |
|---|---|
| [35_g010_fetch_obs_burn_modal.py](../ml_pipeline/06_grid010/35_g010_fetch_obs_burn_modal.py) | tải MOD14A1/MYD14A1/MCD64A1 → `data/v5/cube/obs_burn/` |
| [37_g010_obs_burn_features.py](../ml_pipeline/06_grid010/37_g010_obs_burn_features.py) | 9 đặc trưng as-of → `data/v5/cube/obsfeat_lu/`; `labels_lu/clear_aqua.npy` |
| [36_g010_featsel_train.py](../ml_pipeline/06_grid010/36_g010_featsel_train.py) | LightGBM fs1/fs2/fs0ob → `runs_fs{_foldA}_lu/` |
| [33_g010_arch_zoo_modal.py](../ml_pipeline/06_grid010/33_g010_arch_zoo_modal.py) | U-Net / M1–M5 / tol / ob / cm / seed trên Modal → `runs_v7/` |
| [38_g010_v7_eval.py](../ml_pipeline/06_grid010/38_g010_v7_eval.py) | chấm điểm nhanh: trộn, ensemble (`--ens`, `--combos`), bootstrap ghép cặp, so với v5U và `--ref` |
| `data/05_multimodal_fusion/g010/g010_v7_eval_{A,B}_{24h,48h,72h}.json` | toàn bộ số liệu |
| `data/05_multimodal_fusion/g010/logs_v7/` | log từng lượt |
| [39_g010_e9_package.py](../ml_pipeline/06_grid010/39_g010_e9_package.py) | trộn E9 cho A/B/F5 (`A_new+blendE9_{h}.pkl`) + đóng gói `models_e9/` + `g010_e9_package_report.json` |
| [e9_nets.py](../ml_pipeline/06_grid010/e9_nets.py), [e9_infer.py](../ml_pipeline/06_grid010/e9_infer.py) | định nghĩa mạng (chép nguyên từ 33) và suy luận E9 (`--qa`) |
| `data/05_multimodal_fusion/g010/g010_e9_policy_eval{,_gfa_noncrop}.json` | chính sách tầng A + B cho E9 và v5U |

Script 23 (u1) và 32 (u2nf) giữ nguyên. `v5u_infer.py` được tách thành `_load_unet` / `unet_img` / `TAG`; kết quả v5U không đổi. Script 20 có thêm mục E9.
