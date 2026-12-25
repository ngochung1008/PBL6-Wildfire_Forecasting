# GRID 0.1° v5 — KẾT QUẢ GỘP NHÃN NHIỀU VỆ TINH VÀ TRAIN LẠI (23/12/2026)

Kế hoạch gốc: `reports/GRID010_V5_LABEL_UNION_RETRAIN_PLAN.md`. Các bước R0–R5 chạy hết trên CPU máy, **không dùng Modal**.

Năm dùng để chấm: fold A chấm năm 2023, fold B chấm năm 2024. Bộ Test 2025–26 đã dùng cho v3 nên không chấm lại.

## 1. Đã làm gì

| Bước | Script | Kết quả |
|---|---|---|
| R0 | `18_g010_build_lu_labels.py` | Nhãn **LU** = điểm VIIRS của mọi vệ tinh, lớp rừng + cây bụi: 469.180 ô-ngày cháy, so với 317.160 của nhãn cũ L0. Cùng 5.327 ngày hợp lệ. Có thêm các khối dùng để chấm: L0, L3 (LU ∪ MODIS), Global Fire Atlas, vụ cháy báo chí |
| R1 | `18_…` + `14_g010_v4_build_features.py` (G010_LABEL=lu) | Dựng lại 20 đặc trưng lịch sử cháy, 3 khí hậu và 16 đặc trưng v4 trên LU. Đã kiểm công thức: chạy trên nhãn cũ thì tái tạo cube gốc với sai khác **0** |
| R2 | `15_g010_v4_screen.py`, `19_g010_v5_label_compare.py` | So nhãn train, đủ 3 khung 24/48/72h, trên 2 fold |
| R3 | `15_…` (+hpN) | Tìm kiếm 12 cấu hình LightGBM, chọn theo năm tune 2022 |
| R4 | `20_g010_v5_policy_eval.py` | Chính sách cảnh báo đầy đủ: tầng A + 40 vùng tầng B |
| R5 | `15_…` (fold F5) + `21_g010_v5_package.py` | 6 mô hình cuối (train đến 2025, tune 01–07/2026) → `data/05_multimodal_fusion/g010/models_v5/` |

## 2. R2: train trên LU có tốt hơn không? (chấm trên cùng thước đo)

So mỗi cách với mô hình đối chứng T0 (cùng đặc trưng v4, train trên nhãn cũ L0). Khoảng tin cậy 95% tính bằng bootstrap ghép cặp theo ngày. Mọi tiêu chí đều được chốt trước khi chạy.

| Fold / cửa sổ | ΔPR-AUC (LU), U-cond | ΔPR-AUC (LU), U-2018 | ΔPR-AUC (LU), **trung bình 2 cách** | ΔĐộ phủ cháy mới, 40 vùng | ΔGFA 40 vùng (độc lập) | ΔPR-AUC trên nhãn cũ |
|---|---|---|---|---|---|---|
| B 2024 24h | +0,013 ✅ | +0,015 ✅ | **+0,018** ✅ | +0,7 điểm | +1,0 điểm ✅ | +0,000 |
| B 2024 48h | +0,012 ✅ | +0,011 ✅ | **+0,015** ✅ | +1,2 ✅ | +0,8 ✅ | +0,001 |
| B 2024 72h | +0,012 ✅ | +0,010 ✅ | **+0,014** ✅ | +0,6 ✅ | +0,3 | −0,002 |
| A 2023 24h | +0,017 ✅ | +0,014 ✅ | **+0,020** ✅ | +1,0 | +1,1 ✅ | +0,005 |
| A 2023 48h | +0,016 ✅ | +0,014 ✅ | **+0,018** ✅ | +1,0 ✅ | +1,4 ✅ | +0,003 |
| A 2023 72h | +0,015 ✅ | +0,012 ✅ | **+0,017** ✅ | +0,7 ✅ | +1,6 ✅ | +0,001 |

Chú thích: ✅ = cận dưới khoảng tin cậy > 0. U-cond và U-2018 đều đạt toàn bộ tiêu chí. Hai cột độ phủ và cột PR-AUC trên nhãn cũ là số của mô hình trung bình 2 cách.

- **Nhãn LU giúp thật**, mức tăng gấp khoảng 7 lần so với việc thêm đặc trưng v4 (+0,002).
- Thước đo độc lập **Global Fire Atlas** (vết cháy MCD64A1) cũng tăng, nên mức tăng này không phải chỉ do tự chấm bằng nhãn của mình.
- PR-AUC trên nhãn cũ L0 gần như không đổi. Vậy mô hình mới bắt thêm được các vụ cháy mà vệ tinh thứ hai thấy, mà không mất phần nhãn cũ đã có.
- Chọn **trung bình hai mô hình**:
  - U-cond: train 2012–2025, có biến "số vệ tinh theo lịch quỹ đạo".
  - U-2018: train từ 04/2018.
- Một phần nhỏ của mức tăng (khoảng +0,002–0,004) đến từ việc ghép 2 mô hình. Phần còn lại đến từ nhãn.

## 3. R3: tinh chỉnh tham số không giúp gì

12 cấu hình chỉ chênh nhau tối đa 0,006 PR-AUC trên năm tune 2022. Cấu hình đứng đầu (hp5, +0,0017) lại thua cấu hình gốc trên năm 2023. → Giữ cấu hình "regularised" của v3. LightGBM ở bài toán này đã chạm trần về tham số.

## 4. R4: chính sách cảnh báo (so với v3, cùng ngày, cùng ô)

**Cách đặt:**
- Tầng A: ngưỡng F1 toàn quốc, chọn trên năm tune.
- Tầng B: 40 vùng 3×3 mỗi ngày, đặt trên ô "sạch".
- Mọi chỉ số chấm theo LU, trừ cột "Prec L0" chấm theo nhãn cũ.

| Fold / cửa sổ / mô hình | PR-AUC LU | Cảnh báo A/ngày | Precision A (LU) | Recall A (LU) | Prec L0 | Phủ cháy mới: chỉ 40 vùng | Phủ cháy mới: **cả hệ thống** | Phủ GFA: cả hệ thống | Ô được cảnh báo/ngày |
|---|---|---|---|---|---|---|---|---|---|
| B 24h v3 | 0,363 | 134 | 0,340 | 0,452 | 0,204 | 53,1% | 65,6% | 66,9% | 423 |
| B 24h **v5** | **0,377** | 120 | **0,369** | 0,437 | 0,218 | 54,4% | **67,5%** | 69,3% | 412 |
| B 48h v3 | 0,469 | 210 | 0,426 | 0,509 | 0,271 | 50,2% | 63,9% | 72,9% | 486 |
| B 48h **v5** | **0,482** | 225 | 0,423 | **0,540** | 0,262 | 51,2% | **65,3%** | **76,6%** | 501 |
| B 72h v3 | 0,532 | 302 | 0,456 | 0,574 | 0,296 | 47,4% | 63,0% | 77,5% | 559 |
| B 72h **v5** | **0,544** | 302 | **0,464** | 0,584 | 0,296 | 48,4% | **64,0%** | **79,9%** | 566 |
| A 24h v3 | 0,383 | 154 | 0,332 | 0,501 | 0,204 | 51,8% | 65,6% | 67,3% | 434 |
| A 24h **v5** | **0,398** | 142 | **0,356** | 0,494 | 0,215 | 52,7% | 65,9% | **72,0%** | 428 |
| A 48h v3 | 0,480 | 234 | 0,411 | 0,550 | 0,264 | 46,9% | 64,7% | 74,1% | 495 |
| A 48h **v5** | **0,496** | 226 | **0,426** | 0,551 | 0,269 | 48,1% | 64,3% | **77,8%** | 494 |
| A 72h v3 | 0,534 | 310 | 0,446 | 0,586 | 0,294 | 44,2% | 64,1% | 76,7% | 554 |
| A 72h **v5** | **0,550** | 294 | **0,467** | 0,581 | 0,303 | 44,9% | 64,3% | **80,2%** | 550 |

**Nhận xét trung thực:**
- **Mô hình chính tốt lên rõ.**
  - PR-AUC tăng +0,013 đến +0,016 ở cả 6 phép so.
  - Precision tầng A tăng ở 5/6 phép so (+0,008 đến +0,029; riêng B 48h −0,003), với số cảnh báo tương đương hoặc ít hơn.
  - Thước đo độc lập GFA (độ phủ cả hệ thống) tăng +2,4 đến +4,7 điểm.
- **Yêu cầu "cháy mới phải có ô cảnh báo gần đó":**
  - Cả hệ thống (tầng A + 40 vùng) phủ được **64–68%** vụ cháy mới, bằng hoặc hơn v3 một chút (−0,4 đến +1,9 điểm).
  - Riêng 40 vùng phủ 45–54%.
  - Giá phải trả: khoảng 410–570 ô (15–20% số ô cả nước) có cảnh báo mỗi ngày, tính gộp cả tầng A và vùng 3×3.
- **Một điểm yếu mới:** tầng A của v5 bắt ít ô cháy mới hơn v3 ở 24h (0,121 so với 0,151 ở fold A; 0,072 so với 0,094 ở fold B). Lý do là v5 dồn cảnh báo tầng A vào vùng đang cháy. Phần thiếu này được tầng B bù lại, nên độ phủ cả hệ thống vẫn giữ.
- **Recall miền Bắc** của tầng A thấp hơn v3 ở 5/6 phép so (−0,5 đến −3 điểm), chỉ cao hơn ở 48h fold B (+2 điểm). Cần theo dõi khi chạy song song thực tế.

## 5. R5: mô hình cuối

Thư mục `data/05_multimodal_fusion/g010/models_v5/` gồm:
- 6 file LightGBM;
- `manifest.json`: tên đặc trưng, đường hiệu chỉnh isotonic, ngưỡng tầng A, quy tắc 40 vùng.

| Cửa sổ | PR-AUC LU (tune 01–07/2026) | Ngưỡng tầng A (sau hiệu chỉnh) |
|---|---|---|
| 24h | 0,359 | 0,187 |
| 48h | 0,469 | 0,235 |
| 72h | 0,531 | 0,261 |

**Giai đoạn sau đoạn mất dữ liệu FIRMS** (23/10 → 10/12/2026, khoảng 48 ngày, chỉ để tham khảo):

| | 24h | 72h |
|---|---|---|
| PR-AUC LU, v5 | 0,210 | 0,313 |
| PR-AUC LU, v3 (cùng ngày) | 0,195 | 0,304 |

Giai đoạn này khó hơn bình thường vì hai lý do:
- Cuối năm là mùa ít cháy.
- **Từ 02/11/2026 chỉ còn 1 vệ tinh** (trung bình 1,45, so với 1,8–1,9 các năm trước), vì S-NPP đã ngừng và hệ thống chưa nạp NOAA-21.

→ Cần nạp NOAA-21 càng sớm càng tốt.

## 6. Việc còn lại

1. **Vận hành (R6):**
   - Luồng hằng ngày phải dựng đặc trưng lịch sử cháy theo LU từ NOAA-20 + NOAA-21 NRT. Hiện kho NRT chỉ có NOAA-20, và `.env` chưa có `FIRMS_MAP_KEY`.
   - Đặt `nsens_plan_win = 2` khi suy luận.
   - Nạp 6 mô hình mới thay cho v3.
   - Chạy song song thực tế (shadow mode) từ 01/01/2027 làm Test sạch.
2. **R7 (tùy chọn, dùng Modal GPU):** mô hình không gian U-Net nhỏ học phần dư của LightGBM. Chi phí ước tính 1–2 $ trên 5,5 $ còn lại. Bằng chứng trước đây (xếp chồng không gian E5 ở 0.25°) là âm, nên chỉ đáng thử nếu chấp nhận rủi ro không có lợi.

---

## 7. v5U: thêm U-Net (Modal GPU) để tăng báo đúng mà không tăng báo giả (23/12/2026)

**Mục tiêu (yêu cầu mới):** tăng số lần báo đúng, còn số báo giả tăng càng ít càng tốt. Ngưỡng cảnh báo chỉ trượt dọc đường cong precision–recall, nên muốn có thêm báo đúng mà không thêm báo giả thì **mô hình phải xếp hạng tốt hơn**. Thước đo chính là ΔTP ở cùng số báo giả (dTP@FP) và ΔFP ở cùng số báo đúng (dFP@TP).

### 7.1 Thử những gì

| Phương án | Cách làm | Kết quả trên năm 2023 + 2024 (nhãn LU) |
|---|---|---|
| **L4** | Ghép 4 LightGBM: 2 mô hình v5 + 2 bản sao khác mẫu âm/seed (`15_… +s1`, CPU) | PR +0,001 (có ý nghĩa), dTP@FP +41 đến +123, chỉ có ý nghĩa ở 2/6 phép so → **không đạt** |
| **U** | U-Net trên toàn bản đồ 148×76: 85 kênh ngày + 32 tĩnh + dự báo mô phỏng t0+1..3 + khí hậu cháy; một mạng cho cả 24/48/72h (`22_…export`, `23_…unet_modal.py`, GPU T4) | Một mình đã hơn v5: PR +0,014 đến +0,017; dTP@FP +627 đến +1.400 |
| **L2+U** | Trộn logit của LightGBM v5 và U-Net, trọng số học trên năm tune (khoảng 0,3 / 0,7; ổn định qua các fold) | **PR +0,019 đến +0,022; dTP@FP +716 đến +1.980; dFP@TP −2.721 đến −5.976** → **đạt** đủ 6/6 |
| L4+U | Như trên, dùng L4 | Tương đương L2+U → chọn L2+U cho gọn |

Chi phí Modal cho cả vòng này khoảng **0,2–0,3 $** (3 fold × 5–6 phút trên T4, cộng 1 lần chạy thử).

### 7.2 Tầng A ở điểm vận hành mới: "cùng số báo giả với v5"

Ngưỡng được chọn trên **năm tune** sao cho số báo giả bằng v5, rồi áp nguyên lên năm chấm.

| Fold / cửa sổ | v3: TP / FP | v5: TP / FP | **v5U: TP / FP** | v5U so với v5 | v5U so với v3 |
|---|---|---|---|---|---|
| A 2023 24h | 18.675 / 37.596 | 18.400 / 33.282 | **19.552 / 34.561** | +1.152 TP / +1.279 FP | +877 TP / **−3.035 FP** |
| A 2023 48h | 34.918 / 50.113 | 34.977 / 47.140 | **37.041 / 49.624** | +2.064 / +2.484 | +2.123 / −489 |
| A 2023 72h | 50.209 / 62.406 | 49.794 / 56.930 | **52.244 / 58.385** | +2.450 / +1.455 | +2.035 / −4.021 |
| B 2024 24h | 16.563 / 32.144 | 15.993 / 27.304 | **16.598 / 26.823** | +605 / −481 | +35 / −5.321 |
| B 2024 48h | 31.970 / 43.154 | 33.868 / 46.278 | **34.698 / 45.155** | +830 / −1.123 | +2.728 / +2.001 |
| B 2024 72h | 48.532 / 57.980 | 49.390 / 57.140 | **50.589 / 55.995** | +1.199 / −1.145 | +2.057 / −1.985 |

**Kết luận:**
- So với v5: báo đúng tăng ở cả 6 phép so (+605 đến +2.450), còn báo giả lúc tăng lúc giảm (−1.145 đến +2.484).
- So với v3: báo đúng tăng ở cả 6, báo giả giảm ở 5/6.
- Độ phủ cháy mới của cả hệ thống (tầng A + 40 vùng) giữ nguyên hoặc tăng nhẹ: 64–68%.
- PR-AUC trên nhãn cũ L0 cũng tăng +0,013 đến +0,019, xác nhận thêm một lần bằng một nhãn không dùng khi train v5U.

### 7.3 Điểm đánh đổi phải nói rõ: Global Fire Atlas

| GFA được phủ bởi tầng A + 40 vùng | v5 | v5U |
|---|---|---|
| Mọi điểm bắt đầu cháy | 69–80% | 63–74% (**−5 đến −9 điểm**) |
| Chỉ điểm ngoài đất trồng trọt (rừng, savanna, cỏ) | 77,5–87% | 74,6–85,3% (**−1,6 đến −2,9 điểm**) |

- Phần giảm chủ yếu do **đốt rơm rạ ở ĐBSCL**: 30% điểm GFA nằm trên Croplands, và v5U (học theo nhãn LU, không gồm lớp nông nghiệp) cảnh báo ít ở đó hơn.
- Sau khi bỏ đất trồng trọt, vẫn còn giảm khoảng 2 điểm, ngang hoặc thấp hơn v3 1–3,5 điểm.
- Hai thước đo từ vệ tinh (LU, L0) đều tăng, chỉ thước đo vết cháy (GFA) giảm nhẹ. Vì vậy vẫn chọn v5U, nhưng đưa chỉ số GFA ngoài đất trồng trọt vào theo dõi hằng tháng khi chạy song song thực tế.

### 7.4 Mô hình cuối v5U

Thư mục `data/05_multimodal_fusion/g010/models_v5u/` gồm:
- 6 LightGBM;
- `unet_u1_F5.pt` (U-Net train 2012–2025, dừng sớm theo 01–07/2026);
- `manifest.json`: trọng số trộn, hiệu chỉnh isotonic, ngưỡng F1 và ngưỡng "cùng số báo giả với v5".

**Giai đoạn sau đoạn mất dữ liệu** (23/10 → 10/12/2026, chưa dùng cho việc gì, chỉ để tham khảo):

| Cửa sổ | PR-AUC LU, v5 | PR-AUC LU, v5U |
|---|---|---|
| 24h | 0,210 | **0,259** |
| 48h | 0,285 | **0,333** |
| 72h | 0,313 | **0,363** |

Ở 24h, ngưỡng "cùng số báo giả": 585 báo đúng / 1.211 báo giả, so với khoảng 540 / 1.390 của v5.

Script: `22_g010_v5_unet_export.py`, `23_g010_v5_unet_modal.py`, `24_g010_v5_blend_eval.py`, `25_g010_v5u_blend_build.py`, `26_g010_v5u_package.py`.
