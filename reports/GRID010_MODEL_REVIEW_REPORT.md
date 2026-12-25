# Lưới 0.1°: tổng kết các model đã thử và khuyến nghị chọn model

Ngày 25/12/2026. Chỉ gồm các model trên lưới 0.1° (2.793 ô đất liền). Chạy trên CPU máy, $0 Modal.

- Script: `ml_pipeline/06_grid010/56_g010_model_review.py` (≈ 52 phút).
- Kết quả: `data/05_multimodal_fusion/g010/g010_model_review.json`.
- Quy ước: **in đậm** = giá trị tốt nhất của hàng. Riêng hàng "số ô cảnh báo/ngày" không in đậm, vì nhiều hay ít chưa chắc đã tốt.

---

## 0. Tóm tắt

**Nên chọn X5s.**
- X5s gồm 6 LightGBM, 9 CNN thuộc 3 kiến trúc và 3 GNN theo gió.
- Ba họ model này được ghép bằng blend xếp tầng (stacked logit blend), rồi qua bước hiệu chỉnh xác suất (isotonic) và chính sách cảnh báo 2 tầng.
- **Dự phòng:** X5f, có cùng thành phần nhưng blend đơn giản hơn.

Lý do chọn X5s:

1. **Cháy tiếp diễn:** X5s tốt nhất ở cả 12 ô (4 giai đoạn × 3 khung giờ). Hơn E9 +0.0012..+0.0032 PR-AUC, khoảng tin cậy (CI) 95% luôn > 0.
2. **Cháy mới, xếp hạng (PR-AUC trên các dòng chưa cháy):** X5s tốt nhất ở năm 2023, ở Test 2025–26 và ở số gộp 2023–26. CI > 0 so với E9 ở 9/12 ô.
   - Năm 2024 thì ngang E9: −0.0003..−0.0007, không có ý nghĩa thống kê. Ở năm này X5f nhỉnh hơn một chút.
3. **Cháy mới, theo chính sách 40 vùng/ngày:**
   - X5s tốt nhất ở 24h và 72h.
   - X5f tốt nhất ở 48h, nhưng chỉ hơn X5s +0.0009.
4. **Tăng so với model đầu tiên (v3), số gộp 2023–26:**

   | Khung | PR-AUC cháy mới | PR-AUC cháy tiếp diễn |
   |---|---|---|
   | 24h | 0.085 → 0.114 (**+34%**) | 0.379 → 0.422 (+11%) |
   | 48h | +25% | +9% |
   | 72h | +20% | +7% |

5. **Độ phức tạp:** X5s có 3 họ model bổ sung cho nhau, nên có nhiều chuyện để trình bày hơn hẳn một U-Net đơn.
   - Cây quyết định (GBDT) trên đặc trưng bảng, CNN không gian, GNN trên đồ thị đất liền theo gió.
   - Mỗi họ thêm vào đều có kiểm định riêng: v5 → v5U → E9 → X5s, lần nào CI cũng > 0.
   - Kích thước vẫn vừa phải: 19.4 triệu tham số mạng, gói 99 MB, chạy được trên CPU.

**Lưu ý:**
- Mức hơn của X5s so với E9 là nhỏ (≈ +0.002–0.003 PR-AUC), nhưng nhất quán.
- Test 2025–26 đến nay đã được xem 5 lần, nên chỉ dùng để tham khảo. Việc chọn model dựa trên 2 fold A và B (năm 2023 và 2024).

---

## 1. Cách chấm

- **Dòng chấm:** giống script 40, tức mọi ô × mọi ngày của các năm ngoài mẫu.
  - 2023 dùng fold A, 2024 dùng fold B, Test 2025–26 dùng fold T.
  - Mỗi năm được dự báo bởi model chưa từng thấy năm đó.
  - Ngưỡng tầng A lấy từ năm tune của chính fold đó: hiệu chỉnh isotonic rồi chọn ngưỡng tối ưu F1.
- **Nhãn đúng (truth):** LU, tức VIIRS S-NPP ∪ NOAA-20, rừng và đất hoang. Mọi model, kể cả v3 (vốn train trên nhãn L0), đều được chấm bằng LU.
- **Cháy mới (dòng "sạch"):** ô cháy trong t0+1..t0+k, mà khối 3×3 quanh nó không cháy trong t0−6..t0. Định nghĩa giống script 11/31.
- **Cháy tiếp diễn:** khối 3×3 đã cháy trong 7 ngày qua. Gồm cháy lặp lại, cháy lan và cháy kéo dài.
- **Chỉ số:**
  - PR-AUC chung, PR-AUC trên dòng sạch (cháy mới) và PR-AUC trên dòng không sạch (cháy tiếp diễn).
  - Recall cháy mới và recall cháy tiếp diễn tại ngưỡng tầng A; precision; số ô cảnh báo/ngày.
  - zones40 = tỉ lệ sự kiện cháy mới được phủ bởi 40 vùng canh/ngày, chọn bằng NMS (tầng B).
- **Bootstrap:** ghép cặp theo ngày, 200 lần lặp, seed 7.
- **Ghi chú:** mỗi giai đoạn gồm cả t0 = 31/12 của năm trước, tức ngày dự báo cho 1/1. Vì vậy E9 Test 24h ra 0.3582, còn script 40 (lọc t0 ≥ 1/1/2025) ra 0.3585.

Số ô cháy (gộp 2023–26):

| Khung | Cháy mới | Cháy tiếp diễn | Tỉ lệ cháy mới |
|---|---|---|---|
| 24h | 15,099 | 115,218 | 11.6% |
| 48h | 32,921 | 191,478 | 14.7% |
| 72h | 51,519 | 252,513 | 17.0% |

---

## 2. Các model 0.1° đã thử, từ đầu đến nay

| Đợt | Model / thử nghiệm | Kiến trúc | Kết quả chính | Quyết định |
|---|---|---|---|---|
| v1 (22/12) | B0 (công thức vnfire v5.0), S0, S1 | Stacker 5 thành phần (LightGBM + LightGBM có trọng số "fresh" + XGBoost + CatBoost + LR) cho từng ngày dự báo; nhãn 1 ngày | S0 thắng ở ngày 1 (+306 TP), hòa ở ngày 2, thua nhẹ ở ngày 3. S1 (lấy khí hậu học làm nền) kém rõ. Refit ×2 không tăng | Không đạt 3/3. Bỏ |
| v2 | **WBNn** | LightGBM 'regularised' theo khung 24/48/72h (cộng dồn) + NWP mô phỏng + 15% mẫu âm | So với v1: TP +461/+2106/+4044. Gần như toàn bộ phần tăng đến từ NWP. Stacker 5 thành phần, W_clim_ff, neg ×6: trung tính hoặc kém | Chọn |
| v3 | **WBNnR** | WBNn + bức xạ dự báo + bể sai số NWP từ 64 ô thật | Test (L0): 0.229/0.316/0.372, đạt tiêu chí vnfire. Ngưỡng theo vùng: bị loại | Model gốc |
| v4 | 5 nhóm đặc trưng mới (đợt cháy, láng giềng có hướng, gió và độ ẩm đất ERA5-Land, MODIS VI/LST…) + model riêng cho tầng B | LightGBM | Chỉ +0.002 PR ở 72h. Gió dự báo: bị loại. Model tầng B riêng thua việc xếp hạng bằng p của tầng A | Giữ đặc trưng. Tầng B = 40 vùng NMS |
| v5 | Nhãn LU (S-NPP ∪ NOAA-20) | Trung bình U-cond + U-2018 (2 LightGBM/khung) | ΔPR +0.014..+0.020 trên cả 2 fold. Kiểm tra độc lập bằng GFA cũng tăng. Dò siêu tham số: không tăng | Chọn |
| v5U | v5 + U-Net u1 | LightGBM 0.3 + U-Net 0.7 (blend logit) | Ở cùng mức FP: TP +4–5%, PR +0.02. Bag 4 LightGBM: không tăng | Chọn |
| Cháy mới | N, 18 đặc trưng mồi lửa, v5Ui, u2nf | LightGBM chỉ train trên dòng sạch; U-Net có đầu ra riêng cho cháy mới | Đều ≤ +0.004 PR. Giới hạn nằm ở thông tin (lửa do người), không ở model | Không áp dụng |
| Rà dữ liệu | Bỏ MODIS + 15 đặc trưng có gain 0; đặc trưng mây / MCD64A1; loss che mây | LightGBM và U-Net | Trung tính hoặc có hại | Không áp dụng |
| v7 | M1 (ResSE-ASPP), **M1s** (SPPF), M1c (CBAM), M1:tol, M2a (TCN), M2b (transformer thời gian), M3 (TransUNet), M4 (deformable), M5 (SegFormer), **unet:tol** | CNN / Transformer | Mỗi mạng đơn chỉ chênh trong khoảng nhiễu do seed (±0.003). Gộp nhiều mạng (ensemble) mới là đòn bẩy thật | **E9** = LightGBM + 9 CNN. ΔPR so với v5U +0.002..+0.005 |
| v8 giai đoạn 0 | Kết hợp bằng LR/LightGBM; nhãn 3 cảm biến (LU3, có NOAA-21); vá khoảng trống dữ liệu | — | Kết hợp: không tăng. LU3 nâng PR +0.04–0.05 cho mọi model như nhau, tức là do nhãn đúng thay đổi, không phải model tốt hơn | Không train với LU3 |
| v8 X1–X4 | M2c (encoder thời gian dạng SSM), **GNN**, WCAB (attention theo gió), bỏ gió, multi-task | Temporal / GNN / attention | Chỉ GNN vượt cổng chọn (tune AP 0.5061 so với u1 0.5000). M2c chậm, WCAB tự tắt (gate ≈ 0) | GNN vào X5 |
| v8 X5 | **X5s**, X5f | LightGBM + 9 CNN + 3 GNN | Đều hơn E9 trên cả 2 fold. X5s hơn X5f | **X5s** (mục 3) |
| Dự báo dài hạn | Khối 8 ngày, tầm 1–8 ngày đến ~6 tháng | LightGBM / GNN / U-Net theo từng tầm | Hơn khí hậu học +0.034..+0.039 ở 1–8 ngày. Sau 1 tháng ≈ khí hậu học. ENSO ≈ 0 | Chỉ đáng làm cho tầm 1–2 tuần |

---

## 3. Sáu model chính: cháy mới và cháy tiếp diễn

### 3.1 Gộp 2023–2026 (cả 3 giai đoạn ngoài mẫu)

#### 24h

| Chỉ số | v3 | v5 | v5U | E9 | X5s | X5f |
|---|---|---|---|---|---|---|
| PR-AUC toàn bộ | 0.3485 | 0.3620 | 0.3849 | 0.3882 | **0.3912** | 0.3901 |
| PR-AUC cháy mới | 0.0850 | 0.0928 | 0.1090 | 0.1119 | **0.1136** | 0.1131 |
| PR-AUC cháy tiếp diễn | 0.3793 | 0.3925 | 0.4159 | 0.4191 | **0.4223** | 0.4211 |
| Cháy mới: phủ 40 vùng/ngày (tầng B) | 0.5246 | 0.5322 | 0.5541 | 0.5584 | **0.5618** | 0.5589 |
| Recall cháy mới @ tầng A | **0.1082** | 0.0878 | 0.0938 | 0.0811 | 0.0826 | 0.0814 |
| Recall cháy tiếp diễn @ tầng A | 0.4938 | 0.4952 | **0.5102** | 0.5002 | 0.5041 | 0.5039 |
| Precision @ tầng A | 0.3274 | 0.3459 | 0.3629 | 0.3758 | **0.3760** | 0.3753 |
| Recall chung @ tầng A | 0.4492 | 0.4480 | **0.4620** | 0.4516 | 0.4552 | 0.4549 |
| Số ô cảnh báo/ngày (tầng A) | 130.0 | 122.7 | 120.7 | 113.9 | 114.7 | 114.9 |

#### 48h

| Chỉ số | v3 | v5 | v5U | E9 | X5s | X5f |
|---|---|---|---|---|---|---|
| PR-AUC toàn bộ | 0.4487 | 0.4626 | 0.4850 | 0.4892 | **0.4921** | 0.4911 |
| PR-AUC cháy mới | 0.1677 | 0.1777 | 0.2014 | 0.2065 | **0.2089** | 0.2083 |
| PR-AUC cháy tiếp diễn | 0.4911 | 0.5040 | 0.5259 | 0.5300 | **0.5329** | 0.5319 |
| Cháy mới: phủ 40 vùng/ngày (tầng B) | 0.4844 | 0.4934 | 0.5082 | 0.5147 | 0.5155 | **0.5164** |
| Recall cháy mới @ tầng A | **0.2095** | 0.1991 | 0.1879 | 0.1795 | 0.1940 | 0.1960 |
| Recall cháy tiếp diễn @ tầng A | 0.5639 | 0.5950 | 0.5838 | 0.5892 | 0.5967 | **0.6063** |
| Precision @ tầng A | 0.4033 | 0.4026 | 0.4346 | **0.4392** | 0.4352 | 0.4290 |
| Recall chung @ tầng A | 0.5119 | 0.5369 | 0.5257 | 0.5291 | 0.5376 | **0.5461** |
| Số ô cảnh báo/ngày (tầng A) | 209.3 | 219.9 | 199.4 | 198.6 | 203.7 | 209.9 |

#### 72h

| Chỉ số | v3 | v5 | v5U | E9 | X5s | X5f |
|---|---|---|---|---|---|---|
| PR-AUC toàn bộ | 0.5072 | 0.5206 | 0.5425 | 0.5474 | **0.5495** | 0.5490 |
| PR-AUC cháy mới | 0.2333 | 0.2437 | 0.2696 | 0.2767 | **0.2788** | 0.2785 |
| PR-AUC cháy tiếp diễn | 0.5556 | 0.5679 | 0.5889 | 0.5933 | **0.5954** | 0.5948 |
| Cháy mới: phủ 40 vùng/ngày (tầng B) | 0.4505 | 0.4586 | 0.4724 | 0.4764 | **0.4782** | 0.4780 |
| Recall cháy mới @ tầng A | **0.2880** | 0.2565 | 0.2516 | 0.2550 | 0.2640 | 0.2579 |
| Recall cháy tiếp diễn @ tầng A | 0.6230 | 0.6289 | 0.6280 | 0.6395 | **0.6428** | 0.6384 |
| Precision @ tầng A | 0.4337 | 0.4495 | **0.4770** | 0.4747 | 0.4747 | **0.4770** |
| Recall chung @ tầng A | 0.5662 | 0.5658 | 0.5642 | 0.5743 | **0.5786** | 0.5739 |
| Số ô cảnh báo/ngày (tầng A) | 294.0 | 283.5 | 266.4 | 272.5 | 274.5 | 271.0 |

**Đọc bảng:**

- **Các chỉ số xếp hạng (PR-AUC, zones40):**
  - Không phụ thuộc ngưỡng. Ở đây X5s đứng đầu 11/12 hàng; hàng còn lại là zones40 48h, nơi X5f đứng đầu.
  - Thứ tự v3 < v5 < v5U < E9 < X5f ≤ X5s ổn định qua cả 3 khung giờ.
- **Chỉ số tại ngưỡng tầng A (recall, precision):**
  - Phụ thuộc số ô cảnh báo mỗi ngày, mà con số này lệch nhau tới 10–15%. Chẳng hạn v3 cảnh báo 130 ô/ngày so với 114 của X5s ở 24h. Vì vậy hàng này không so công bằng được.
  - v3 có recall cháy mới tại tầng A cao nhất. Lý do: v3 được train trên nhãn L0 (ít cháy lặp lại hơn LU), nên nó đẩy các ô sạch lên cao tương đối so với ô vừa cháy.
  - Tuy nhiên, PR-AUC cháy mới của v3 lại thấp nhất. Nghĩa là trong nhóm ô sạch, v3 xếp hạng kém nhất. Ngưỡng của v3 chỉ để lọt nhiều ô sạch hơn, chứ không chọn đúng ô sạch hơn.
- **Hai tầng cảnh báo:**
  - Tầng A của các model LU nghiêng về cháy tiếp diễn. Đây là thiết kế đã thống nhất từ v4: cháy mới do tầng B (40 vùng/ngày, chỉ chọn trên ô sạch) đảm nhiệm.
  - Ở tầng B, X5s phủ được nhiều cháy mới nhất.

### 3.2 Theo từng năm

#### PR-AUC cháy mới

| Năm | Khung | v3 | v5 | v5U | E9 | X5s | X5f |
|---|---|---|---|---|---|---|---|
| 2023 | 24h | 0.0945 | 0.1054 | 0.1250 | 0.1304 | **0.1328** | 0.1321 |
| 2023 | 48h | 0.1849 | 0.1947 | 0.2201 | 0.2283 | **0.2331** | 0.2315 |
| 2023 | 72h | 0.2507 | 0.2681 | 0.2904 | 0.2982 | **0.3019** | 0.3007 |
| 2024 | 24h | 0.0798 | 0.0853 | **0.1019** | **0.1019** | 0.1016 | **0.1019** |
| 2024 | 48h | 0.1582 | 0.1701 | 0.1940 | 0.1973 | 0.1970 | **0.1978** |
| 2024 | 72h | 0.2236 | 0.2357 | 0.2615 | 0.2700 | 0.2693 | **0.2703** |
| Test 2025–26 | 24h | 0.0824 | 0.0899 | 0.1033 | 0.1069 | **0.1091** | 0.1083 |
| Test 2025–26 | 48h | 0.1622 | 0.1725 | 0.1942 | 0.1986 | **0.2009** | 0.2003 |
| Test 2025–26 | 72h | 0.2276 | 0.2349 | 0.2615 | 0.2676 | **0.2701** | 0.2697 |
| Gộp 2023–26 | 24h | 0.0850 | 0.0928 | 0.1090 | 0.1119 | **0.1136** | 0.1131 |
| Gộp 2023–26 | 48h | 0.1677 | 0.1777 | 0.2014 | 0.2065 | **0.2089** | 0.2083 |
| Gộp 2023–26 | 72h | 0.2333 | 0.2437 | 0.2696 | 0.2767 | **0.2788** | 0.2785 |

#### PR-AUC cháy tiếp diễn

| Năm | Khung | v3 | v5 | v5U | E9 | X5s | X5f |
|---|---|---|---|---|---|---|---|
| 2023 | 24h | 0.4164 | 0.4305 | 0.4530 | 0.4557 | **0.4586** | 0.4575 |
| 2023 | 48h | 0.5263 | 0.5401 | 0.5607 | 0.5642 | **0.5674** | 0.5662 |
| 2023 | 72h | 0.5870 | 0.5994 | 0.6189 | 0.6231 | **0.6259** | 0.6249 |
| 2024 | 24h | 0.3901 | 0.4045 | 0.4235 | 0.4254 | **0.4285** | 0.4273 |
| 2024 | 48h | 0.5068 | 0.5190 | 0.5378 | 0.5406 | **0.5439** | 0.5426 |
| 2024 | 72h | 0.5764 | 0.5869 | 0.6049 | 0.6083 | **0.6107** | 0.6100 |
| Test 2025–26 | 24h | 0.3475 | 0.3610 | 0.3859 | 0.3900 | **0.3927** | 0.3918 |
| Test 2025–26 | 48h | 0.4587 | 0.4725 | 0.4956 | 0.4999 | **0.5018** | 0.5013 |
| Test 2025–26 | 72h | 0.5229 | 0.5367 | 0.5592 | 0.5633 | **0.5645** | 0.5643 |
| Gộp 2023–26 | 24h | 0.3793 | 0.3925 | 0.4159 | 0.4191 | **0.4223** | 0.4211 |
| Gộp 2023–26 | 48h | 0.4911 | 0.5040 | 0.5259 | 0.5300 | **0.5329** | 0.5319 |
| Gộp 2023–26 | 72h | 0.5556 | 0.5679 | 0.5889 | 0.5933 | **0.5954** | 0.5948 |

#### Phủ cháy mới bằng 40 vùng/ngày (tầng B)

| Năm | Khung | v3 | v5 | v5U | E9 | X5s | X5f |
|---|---|---|---|---|---|---|---|
| 2023 | 24h | 0.5175 | 0.5275 | 0.5465 | 0.5546 | **0.5616** | 0.5600 |
| 2023 | 48h | 0.4690 | 0.4809 | 0.4986 | 0.5062 | **0.5078** | 0.5047 |
| 2023 | 72h | 0.4423 | 0.4489 | 0.4652 | 0.4706 | 0.4712 | **0.4713** |
| 2024 | 24h | 0.5313 | 0.5436 | 0.5647 | 0.5696 | **0.5717** | 0.5696 |
| 2024 | 48h | 0.5023 | 0.5120 | 0.5226 | 0.5314 | 0.5327 | **0.5333** |
| 2024 | 72h | 0.4741 | 0.4840 | 0.4934 | **0.4996** | 0.4981 | 0.4992 |
| Test 2025–26 | 24h | 0.5255 | 0.5293 | 0.5533 | 0.5549 | **0.5570** | 0.5528 |
| Test 2025–26 | 48h | 0.4845 | 0.4913 | 0.5067 | 0.5112 | 0.5113 | **0.5146** |
| Test 2025–26 | 72h | 0.4435 | 0.4514 | 0.4660 | 0.4680 | **0.4723** | 0.4712 |
| Gộp 2023–26 | 24h | 0.5246 | 0.5322 | 0.5541 | 0.5584 | **0.5618** | 0.5589 |
| Gộp 2023–26 | 48h | 0.4844 | 0.4934 | 0.5082 | 0.5147 | 0.5155 | **0.5164** |
| Gộp 2023–26 | 72h | 0.4505 | 0.4586 | 0.4724 | 0.4764 | **0.4782** | 0.4780 |

### 3.3 Bootstrap so với E9 (PR-AUC; ✓ = CI 95% > 0, ≈ = CI chứa 0)

| Năm | Khung | X5s−E9 cháy mới | X5s−E9 tiếp diễn | X5f−E9 cháy mới | X5f−E9 tiếp diễn |
|---|---|---|---|---|---|
| 2023 | 24h | +0.0025 [+0.0005; +0.0047] ✓ | +0.0030 [+0.0019; +0.0041] ✓ | +0.0017 [+0.0006; +0.0031] ✓ | +0.0018 [+0.0013; +0.0023] ✓ |
| 2023 | 48h | +0.0047 [+0.0021; +0.0076] ✓ | +0.0032 [+0.0020; +0.0044] ✓ | +0.0032 [+0.0018; +0.0048] ✓ | +0.0020 [+0.0014; +0.0027] ✓ |
| 2023 | 72h | +0.0037 [+0.0009; +0.0061] ✓ | +0.0028 [+0.0017; +0.0038] ✓ | +0.0025 [+0.0011; +0.0038] ✓ | +0.0018 [+0.0013; +0.0024] ✓ |
| 2024 | 24h | −0.0003 [−0.0020; +0.0010] ≈ | +0.0032 [+0.0022; +0.0042] ✓ | +0.0001 [−0.0008; +0.0007] ≈ | +0.0019 [+0.0014; +0.0025] ✓ |
| 2024 | 48h | −0.0003 [−0.0023; +0.0014] ≈ | +0.0032 [+0.0024; +0.0040] ✓ | +0.0005 [−0.0005; +0.0014] ≈ | +0.0020 [+0.0015; +0.0025] ✓ |
| 2024 | 72h | −0.0007 [−0.0025; +0.0011] ≈ | +0.0025 [+0.0018; +0.0032] ✓ | +0.0003 [−0.0006; +0.0012] ≈ | +0.0017 [+0.0013; +0.0021] ✓ |
| Test 2025–26 | 24h | +0.0022 [+0.0007; +0.0035] ✓ | +0.0027 [+0.0020; +0.0034] ✓ | +0.0014 [+0.0006; +0.0021] ✓ | +0.0018 [+0.0014; +0.0021] ✓ |
| Test 2025–26 | 48h | +0.0023 [+0.0007; +0.0043] ✓ | +0.0019 [+0.0012; +0.0026] ✓ | +0.0017 [+0.0008; +0.0029] ✓ | +0.0014 [+0.0011; +0.0018] ✓ |
| Test 2025–26 | 72h | +0.0025 [+0.0008; +0.0042] ✓ | +0.0012 [+0.0007; +0.0018] ✓ | +0.0020 [+0.0010; +0.0032] ✓ | +0.0010 [+0.0007; +0.0014] ✓ |
| Gộp 2023–26 | 24h | +0.0017 [+0.0008; +0.0027] ✓ | +0.0032 [+0.0026; +0.0039] ✓ | +0.0012 [+0.0007; +0.0018] ✓ | +0.0020 [+0.0017; +0.0024] ✓ |
| Gộp 2023–26 | 48h | +0.0024 [+0.0011; +0.0039] ✓ | +0.0029 [+0.0023; +0.0036] ✓ | +0.0019 [+0.0011; +0.0027] ✓ | +0.0019 [+0.0016; +0.0023] ✓ |
| Gộp 2023–26 | 72h | +0.0020 [+0.0008; +0.0032] ✓ | +0.0022 [+0.0017; +0.0026] ✓ | +0.0018 [+0.0010; +0.0024] ✓ | +0.0016 [+0.0013; +0.0018] ✓ |

**Nhận xét:**
- Không ô nào bị giảm có ý nghĩa thống kê.
- X5f không bao giờ âm so với E9. Năm 2024 là năm X5s yếu nhất về cháy mới; ở năm này X5f "an toàn" hơn một chút.
- Ở mọi ô khác, X5s hơn X5f.

---

## 4. Độ phức tạp

| Model | Thành phần | Số họ model | Số kiến trúc | Tham số mạng | LightGBM | Tham số blend | Gói |
|---|---|---|---|---|---|---|---|
| v3 | 3 LightGBM (mỗi khung 1) | 1 (GBDT) | 1 | 0 | 3 model | 0 | — |
| v5 | 6 LightGBM (U-cond + U-2018 mỗi khung) | 1 | 1 | 0 | 2,994 cây, ~200–212 đặc trưng | 0 (trung bình) | — |
| v5U | v5 + 1 U-Net | 2 (GBDT, CNN) | 2 | 1.95M | như v5 | 3 | — |
| E9 | v5 + 9 CNN (unet, unet:tol, m1s × 3 seed) | 2 | 4 | 18.6M | như v5 | 3 | 92 MB |
| **X5s** | E9 + 3 GNN | **3 (GBDT, CNN, GNN)** | **5** | 19.4M | như v5 | 4 | 99 MB |
| X5f | như X5s; mạng gộp theo trọng số họ 0.75 CNN / 0.25 GNN | 3 | 5 | 19.4M | như v5 | 3 | 99 MB |

Số tham số từng loại mạng:

| Mạng | Tham số |
|---|---|
| unet | 1,945,027 |
| unet:tol | 1,945,222 |
| m1s | 2,299,839 |
| gnn | 262,089 |

### Những gì X5s có để trình bày (so với chỉ 1 U-Net)

1. **GBDT trên đặc trưng bảng** (LightGBM, 2 biến thể nhãn/thời gian).
   - Đặc trưng: NWP mô phỏng có bể sai số thật, bức xạ dự báo, lịch sử cháy, đợt cháy, láng giềng có hướng, ERA5-Land, con người, địa hình, ENSO.
   - Có bảng gain theo nhóm đặc trưng và các thử nghiệm bỏ bớt nhóm.
2. **Họ CNN, 3 kiến trúc × 3 seed:**
   - U-Net BatchNorm;
   - U-Net có đầu ra phụ trên mục tiêu 3×3 (học dung sai lệch ô);
   - ResSE + SPPF, kiểu YOLO/Darknet.
   - Điểm nghiên cứu: mạng đơn chỉ dao động ±0.003 theo seed, nên **ensemble nhiều mạng mới là đòn bẩy thật**. Có bảng zoo 10 kiến trúc (CBAM, ASPP, TransUNet, SegFormer, deformable, TCN, transformer thời gian) làm bằng chứng âm.
3. **GNN GINE trên đồ thị 8-láng giềng chỉ gồm ô đất liền, cộng lưới thô 4×4**, theo kiểu đa tỉ lệ của GraphCast.
   - Đặc trưng cạnh là gió chiếu lên hướng cạnh, nên vật lý lan truyền nằm ngay trong cạnh.
   - Chỉ 0.26M tham số (≈ 1/7 U-Net), nhưng là mạng đơn tốt nhất (tune AP 0.5061).
   - Có thử nghiệm bỏ gió (X4) cho thấy gió có đóng góp.
4. **Blend xếp tầng 3 cột logit, fit trên năm tune**, rồi hiệu chỉnh isotonic và chọn ngưỡng F1, cuối cùng là **chính sách 2 tầng**: tầng A = điểm nóng, tầng B = 40 vùng NMS cho cháy mới.
5. **Phân tích trần nhãn** (ước lượng Lincoln–Petersen): nhãn hợp 2 cảm biến chỉ ghi được ~0.49–0.62 số ô-ngày cháy thật. Điều này giải thích vì sao PR-AUC ô-chính-xác khó vượt ~0.6. Kèm theo là cách chấm 3×3 (X5s Test 3×3: 0.615/0.717/0.768).

---

## 5. Đánh giá và khuyến nghị

| Tiêu chí | Tốt nhất | Ghi chú |
|---|---|---|
| Cháy tiếp diễn (PR-AUC) | **X5s**, 12/12 ô | CI > 0 so với E9 ở mọi ô |
| Cháy mới (PR-AUC dòng sạch) | **X5s**, 9/12 ô | 2024: X5f/E9/v5U ngang nhau, X5s −0.0003..−0.0007 (≈) |
| Cháy mới (40 vùng/ngày) | X5s 24h, 72h; X5f 48h | Chênh lệch giữa X5s và X5f ≤ 0.004 |
| Tổng thể (PR-AUC, 3×3) | **X5s** | Đã có ở báo cáo X1–X5, mục 9–11 |
| Độ phong phú để trình bày | **X5s ≈ X5f** | 3 họ model, 5 kiến trúc |
| Ổn định khi nhãn chỉ còn 1 cảm biến (sau 02/11/2026) | X5f ≈ E9 ≥ X5s | Ngang nhau, không có ý nghĩa thống kê. GNN đơn yếu hơn U-Net 0.005–0.008 ở giai đoạn này |

**Khuyến nghị:**
1. **Model chính: X5s**, gói `data/05_multimodal_fusion/g010/models_x5s/`.
2. **Dự phòng: X5f**, gói `models_x5f/`. Dùng X5f nếu trong đợt chạy thử (shadow run) 2027 GNN tụt khi nhãn chỉ còn 1–2 cảm biến, vì X5f giới hạn GNN ở 25% phần mạng.
3. E9 hiện vẫn là model trong `shared/`. Chỉ thay bằng X5s ở giai đoạn cuối, khi anh đồng ý.

**Không nên chọn:**
- 1 U-Net đơn (v5U): kém E9 về cháy mới, gộp 2023–26 là −0.0029/−0.0050/−0.0071, CI < 0 ở 10/12 ô. Kém E9 về cháy tiếp diễn ở cả 12/12 ô.
- v3: kém nhất mọi chỉ số xếp hạng, dù có recall cháy mới cao nhất tại ngưỡng tầng A do cảnh báo nhiều ô hơn.

---

## 6. Hạn chế

- Mức hơn giữa các model mới nhất (E9 → X5s) chỉ ≈ +0.002–0.003 PR-AUC. Phần tăng lớn nằm ở các bước trước: NWP (v2), nhãn LU (v5), thêm U-Net (v5U).
- Recall tại tầng A không so công bằng được giữa các model, vì số ô cảnh báo/ngày khác nhau. Nếu cần so recall ở cùng một ngân sách cảnh báo, phải chấm thêm ở số ô/ngày cố định.
- Test 2025–26 đã được xem 5 lần. Đánh giá sạch tiếp theo là đợt chạy thử từ 01/2027.
- Cháy mới bị giới hạn bởi thông tin: lửa do người và trần nhãn chỉ ~0.31 với cháy mới. Model mới khó vượt xa hơn; cần dữ liệu mới, ví dụ Himawari hoặc lịch đốt.
