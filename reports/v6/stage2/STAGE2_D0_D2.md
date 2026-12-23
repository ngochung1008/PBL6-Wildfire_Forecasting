# Giai đoạn 2 — D0 / D1 / D2 (chạy ở máy, $0 Modal) — 23/12/2026

Không gửi job Modal nào, không sửa mã mô hình/web, không đổi bản đang phục vụ (v5.0). Mọi số đọc từ cache dự báo
lead 1 có sẵn: `data/v4/diag/val_lead1_2024_v6.parquet`, `v6_val_scores.parquet`,
`test_lead1_nwp_2025-01-01_2026-12-10_release.parquet`, `v6_test_scores.parquet`, `data/v4/lookup/p_*_l1.npy`.

| script | đầu ra |
|---|---|
| `scripts/stage2_local_d012.py` | `reports/v6/stage2/d012_results.json`, `press_ranks_d2.csv` |
| `scripts/stage2_d012_md.py` | `reports/v6/stage2/d012_tables.md` (bảng D0/D1/D2/báo chí bên dưới) |
| `scripts/stage2_region_check.py` | `reports/v6/stage2/d2_region_check.json`, `d2_region_tables.md` |
| `scripts/stage2_raw_nwp.py` | `data/v4/diag/raw_nwp_lead1_{val2024,test}.parquet` (điểm thô fire_nwp v5.0/v4.2; tái lập cache sai lệch 0) |
| `scripts/stage2_tiebreak_eval.py` | `reports/v6/stage2/tiebreak_results.json`, `tiebreak_tables.md` |

## 0. Giao thức chống rò rỉ

- Trọng số trộn, ngưỡng Max F1/F1.5/F2, hiệu chuẩn isotonic, ECDF cho trộn hạng: **chỉ khớp trên val 2024**.
  Test 2025+ chỉ được chấm sau khi người thắng đã chốt trên val (`winner = prob3` được chọn trong code trước khi tính bất
  kỳ số test nào). Test đã từng được mở ở v6 (`reports/v6/exp/TEST_OPENED.log`), nên số test ở đây là "đã từng xem".
- Độ ổn định thay cho 2023: **chưa có** dự báo ngoài mẫu 2023 (mô hình phát hành đã train ≤ 2023-12-31, nên 2023 là
  trong mẫu). Cần một job train ≤ 2022 trên Modal để có. Ở máy, thay bằng: chọn trọng số trên tháng chẵn → chấm tháng lẻ
  và ngược lại, cộng trọng số tốt nhất theo từng quý 2024.
- Trộn hạng (ECDF) và mọi điểm trộn đều được **hiệu chuẩn lại bằng isotonic khớp trên val** trước khi tính Brier hay đặt
  ngưỡng; xếp hạng dùng điểm thô.

## 1. Bảng tổng hợp trước – sau (lead 1, có NWP)

"Trước" = v5.0 + NWP đang phục vụ. Ngưỡng = Max F1 chọn trên val 2024.

| | PR-AUC val | PR-AUC test | ROC test | Brier test | P / R / F1 test @ ngưỡng val | ô/ngày test | top 5 % test | R̄ test |
|---|---|---|---|---|---|---|---|---|
| **v5.0 + NWP (trước)** | 0.237 | 0.205 | 0.904 | 0.0153 | 26.6 / 28.3 / 27.4 | 52 | 37.8 | 31.5 |
| v5.0 + NWP, xếp hạng phá hoà bằng điểm thô (mục 1b) | 0.243 | 0.210 | 0.904 | 0.0153 | 26.6 / 28.3 / 27.4 | 52 | 37.8 | 31.4 |
| v4.2 + NWP | 0.240 | 0.206 | 0.904 | 0.0153 | 26.7 / 28.0 / 27.3 | 51 | 37.9 | 31.6 |
| trộn v4.2 + v5.0 (xác suất 0,60/0,40) | 0.246 | 0.212 | 0.905 | 0.0153 | 26.4 / 29.3 / 27.8 | 55 | 38.2 | 31.8 |
| **trộn v4.2 + v5.0 + X6 (xác suất 0,2/0,1/0,7) — chọn trên val** | 0.253 | 0.219 | 0.908 | 0.0152 | 25.4 / 32.1 / 28.4 | 62 | 38.5 | 32.0 |
| trộn hạng v4.2 + v5.0 + X6 (0,1/0,1/0,8) | 0.252 | 0.219 | 0.908 | 0.0152 | 26.1 / 30.7 / 28.2 | 58 | 38.6 | 32.0 |
| S2 (stack v6, tham chiếu) | 0.253 | 0.220 | 0.908 | 0.0152 | 26.7 / 30.4 / 28.4 | 56 | 38.7 | 32.1 |

- Người thắng trên val hơn v5.0: ΔPR-AUC val +0,015 [CI 90 % +0,012; +0,019], test +0,014 [+0,012; +0,016];
  ΔR̄ test +0,51 điểm [+0,41; +0,64]. Chênh lệch có thật nhưng nhỏ.
- **Gần như toàn bộ lợi ích đến từ X6** (X6 đơn lẻ: val 0,252 / test 0,218). Trộn riêng v4.2 + v5.0 chỉ +0,007 PR-AUC test.
- Trộn xác suất, trộn logit và trộn hạng cho kết quả như nhau trong khoảng ±0,001 PR-AUC. Sau khi hiệu chuẩn isotonic,
  Brier của mọi ứng viên như nhau (0,0152–0,0153), nên trộn không cải thiện hiệu chuẩn.
- F1 tăng 27,4 → 28,4 một phần vì cảnh báo nhiều hơn (52 → 62 ô/ngày). Ở cùng ngân sách 52 ô/ngày, F1 chỉ tăng 19,1 → 19,5.
- **Trượt tiêu chí theo vùng (D2-c):** người thắng làm ĐB sông Hồng tụt −8,1 điểm top 5 % trên val (−10,2 trên test),
  ĐBSCL −9,2 (−6,0), Đông Nam Bộ −2,2 (−3,4). Cháy mới chỉ +0,9 điểm trên val (tiêu chí cần +1).
  Đây chính là sự đánh đổi đã khiến v6 không được phát hành (RELEASE_V6.md). Mọi bản trộn có v4.2 hoặc X6 đều mắc lỗi này.
  Trọng số của X6 cũng dao động 0,5–1,0 giữa các quý.

**Kết luận D2:** không có ứng viên trộn nào vượt qua bộ tiêu chí đã chốt từ v6. Không đề xuất thay bản phục vụ.

### 1b. Phát hiện phụ: PR-AUC của v5.0 bị kéo xuống vì đồng hạng sau isotonic

Xác suất phục vụ của v5.0 chỉ có 282 mức khác nhau trên 1.011.066 ô-ngày val (test: 375 mức), nên rất nhiều ô đồng
hạng. Isotonic là hàm không giảm, vì vậy xếp hạng theo điểm thô của chính LightGBM = xếp hạng phục vụ + phá hoà.

- **Không có tham số nào được khớp.** Xác suất hiển thị, ngưỡng và tập cảnh báo tại ngưỡng giữ nguyên.
- **Điểm thô được tái lập ở máy** bằng đúng giao thức của cache (NWP seed 99). Isotonic(điểm thô) trùng cache, sai lệch 0.

Kết quả:
- PR-AUC val 0,237 → 0,243 (+0,0057 [+0,0048; +0,0064]); test 0,205 → 0,210 (+0,0051 [+0,0046; +0,0055]).
- R̄, top 5 %, K = 52/140/293, so với Kiểm lâm, vụ báo chí và top 5 % theo vùng gần như không đổi: thay đổi ≤ 0,9 điểm,
  trừ ĐBSCL val −1,6 với n = 643.

Như vậy khoảng **0,005 trong mức chênh +0,014 PR-AUC** giữa người thắng D2 và v5.0 chỉ là do cách tính PR-AUC khi có đồng
hạng. Sau khi phá hoà, X6 hơn v5.0 thật sự khoảng +0,008 PR-AUC và +0,56 điểm R̄, nhưng đi kèm mức tụt theo vùng ở trên.
Đề xuất cho báo cáo: ghi PR-AUC chính thức như đang phục vụ, kèm chú thích "0,210 nếu phá hoà bằng điểm thô". Không cần
đổi gì trên web vì cảnh báo tại ngưỡng không đổi.

## 2. D1 — điểm vận hành và so sánh với Kiểm lâm

**Nguồn của `reports/v4_2/compare_kiemlam.json` (đã xác nhận):**
- Mô hình là **v4.2 `fire_core`**: không dùng dự báo thời tiết, ngưỡng 0,1457 trùng `models/v4_2/meta.json`.
- Lead 1, test 2025-01-01 → 2026-12-10: 648 ngày có nhãn, 31.838 ô-ngày cháy.
- Kiểm lâm được mô phỏng bằng chỉ số Nesterov tại ngày as-of (t0 = T − 1), chỉ trên các ô đủ điều kiện rừng.
- Script này dựng lại đúng các con số đó: 80,6 % / 5,3 %, cần 293 ô/ngày.

Bản đang phục vụ là v5.0 + NWP, nên bảng dưới có thêm dòng NWP để so sánh nhất quán.

| test 2025+, cùng số ô/ngày với Kiểm lâm | ≥ cấp III (750 ô/ngày): R / P | ô/ngày để bằng recall KL | ≥ IV (480): R / P | V (279): R / P |
|---|---|---|---|---|
| Kiểm lâm (mô phỏng) | 53,8 / 3,5 | 750 | 40,2 / 4,1 | 28,6 / 5,0 |
| v4.2 core (= compare_kiemlam.json) | 80,6 / 5,3 | 293 | 68,0 / 7,0 | 52,0 / 9,2 |
| v5.0 core (trang Tra cứu) | 80,7 / 5,3 | 291 | 68,1 / 7,0 | 52,2 / 9,2 |
| **v5.0 + NWP (đang phục vụ)** | 81,9 / 5,4 | 267 | 69,5 / 7,1 | 53,6 / 9,4 |

Trên val 2024, Kiểm lâm cảnh báo 823 ô/ngày ở cấp III và bắt được 66,0 %. Với cùng diện tích, v5.0 + NWP bắt 85,7 %,
và chỉ cần 424 ô/ngày để bằng Kiểm lâm.

**Ngưỡng và ngân sách cho v5.0 + NWP** (ngưỡng chọn trên val, test chấm một lần):

| điểm vận hành | ngưỡng | ô/ngày test | P / R / F1 test (%) |
|---|---|---|---|
| Max F1 | 0,155 | 52 | 26,6 / 28,3 / 27,4 |
| Max F1.5 | 0,105 | 90 | 21,2 / 38,6 / 27,3 (F1.5 = 30,8) |
| Max F2 | 0,084 | 143 | 16,9 / 49,3 / 25,2 (F2 = 35,6) |
| K = 52 ô/ngày | — | 52 | 18,6 / 19,7 / 19,1 |
| K = 140 (5 %) | — | 140 | 13,3 / 37,8 / 19,7 |
| K = 279 (10 %) | — | 279 | 9,7 / 55,1 / 16,5 |
| K = 293 | — | 293 | 9,4 / 56,3 / 16,2 |
| K = 750 (= diện tích KL cấp III) | — | 750 | 5,3 / 81,3 / 10,0 |

Ngưỡng ổn định khi chuyển từ val sang test: ngưỡng Max F1 cho 72 ô/ngày trên val và 52 trên test, vì năm 2025–26 ít
cháy hơn. Precision giữ nguyên khoảng 26,6–26,8 %.

## 3. D0 — chấm song song (a) chuẩn gốc và (b) dung sai cấp vụ cháy

**(a) Chuẩn gốc, giữ nguyên làm số chính:** một ô 0,1° vào một ngày được tính là đúng khi có cảnh báo và có ít nhất một
điểm VIIRS hợp lệ trên rừng.

**(b) Chuẩn dung sai, chỉ để bổ sung**, định nghĩa cố định trước khi chấm:
1. **Vụ cháy:** là thành phần liên thông của các ô-ngày cháy theo nhãn gốc. Hai ô-ngày được nối với nhau khi lệch nhau
   tối đa 1 ô theo mỗi chiều (lân cận 3×3, khoảng 33 km × 33 km) và tối đa 1 ngày lịch. Định nghĩa chỉ dùng nhãn, giống
   nhau cho mọi mô hình. Kết quả trên test: 31.838 ô-ngày gộp thành 9.517 vụ, trong đó 66,6 % vụ chỉ gồm 1 ô-ngày.
2. **Vụ được bắt:** khi có ít nhất một cảnh báo nằm trong 3×3 ô quanh bất kỳ ô-ngày nào của vụ, vào ngày t − 1, t,
   hoặc t + 1 nếu t + 1 vẫn thuộc vụ. **Không tính** cảnh báo sau ngày cuối của vụ.
3. **Precision dung sai:** tỷ lệ cảnh báo rơi vào vùng nói trên của một vụ thật.

Test 2025+, v5.0 + NWP so với hai mốc tham chiếu:

| bộ cảnh báo | ô/ngày | (a) F1 | (b) recall vụ | (b) recall vụ ≥ 3 ô-ngày | (b) precision dung sai | (b) F1 dung sai |
|---|---|---|---|---|---|---|
| v5.0 + NWP @ ngưỡng Max F1 | 52 | 27,4 | 24,4 | 61,4 | **85,3** | 38,0 |
| v5.0 + NWP @ 140 ô/ngày | 140 | 19,7 | 48,1 | 81,3 | 56,7 | 52,0 |
| persistence (ô cháy hôm qua) | 49 | 18,5 | 36,5 | 90,4 | 66,9 | 47,2 |
| ngẫu nhiên @ 52 | 52 | 1,9 | 36,1 | 66,6 | 16,6 | 22,8 |

Cách đọc trung thực:
- **Số nên dùng:** 85 % cảnh báo của VNFire rơi trong vòng khoảng ±1 ô và ±1 ngày quanh một đám cháy thật, so với 16,6 %
  nếu đặt cảnh báo ngẫu nhiên và 66,9 % nếu chỉ lặp lại ô cháy hôm qua.
- **Recall vụ dưới dung sai không phải thước đo tốt** ở dữ liệu này:
  - Cảnh báo ngẫu nhiên vẫn đạt 36 %, vì phần lớn "vụ" chỉ có 1 ô-ngày, và cửa sổ 3×3 × 3 ngày phủ khoảng 27 ô-ngày.
  - Persistence đương nhiên bắt mọi vụ kéo dài từ 2 ngày trở lên.
  - Mô hình dồn cảnh báo vào các cụm cháy nên bắt ít vụ nhỏ rời rạc.
- **(b) không làm F1 "đẹp" hơn một cách có ý nghĩa**, và không thay thế (a). Khi báo cáo (b), phải luôn kèm hai dòng
  persistence và ngẫu nhiên.

## 4. Vụ cháy báo chí — phân vị hạng (lead 1, có NWP)

Nhóm chính gồm các vụ có ngày chính xác, định vị tới xã/toạ độ hoặc huyện sai số ≤ 12 km, nằm trong lưới rừng, không
trùng và không có cờ xấu. Trong đó, `manual_seed` là các vụ thuộc `manual_seed_events.csv` và seed G50 đã được định vị.
Mỗi ô ghi: trung vị phân vị tốt nhất trong 3×3 · số vụ trong top 5 % · số vụ trong top 10 %.

| tập | nhóm | n | v4.2 + NWP | **v5.0 + NWP** | S2 | trộn v4.2+v5.0+X6 (chọn trên val) |
|---|---|---|---|---|---|---|
| val 2024 | chính | 18 | 8,2 · 6 · 9 | 7,1 · 6 · 11 | 9,0 · 7 · 9 | 8,1 · 7 · 11 |
| val 2024 | manual_seed | 10 | 5,7 · 4 · 6 | 6,2 · 3 · 8 | 6,7 · 4 · 6 | 7,2 · 4 · 8 |
| test 2025+ | chính | 16 | 14,4 · 4 · 6 | **8,7 · 5 · 9** | 11,9 · 3 · 7 | 11,6 · 4 · 6 |
| test 2025+ | manual_seed | 8 | 9,7 · 2 · 4 | **6,5 · 3 · 6** | 9,5 · 2 · 4 | 9,3 · 2 · 4 |
| test 2025+ | vệ tinh bỏ sót | 8 | 20,7 · 0 · 1 | 13,9 · 0 · 2 | 15,7 · 0 · 1 | 14,9 · 0 · 1 |

Trên các vụ báo chí ở test, v5.0 xếp hạng tốt nhất: trung vị 8,7 % so với 11,6 % của bản trộn. Điều này khớp với kết quả
theo vùng: vụ báo chí tập trung ở miền Bắc, đúng nơi các bản trộn tụt điểm. Chi tiết từng vụ:
`reports/v6/stage2/press_ranks_d2.csv`.

## 4b. Đối chiếu số liệu (chốt ngày 23/12/2026, nguồn chuẩn `eval_summary_canonical.json`)

**Recall 81,9 % hay 81,3 % ở mức "750 ô/ngày".** Cả hai đều chọn K ô điểm cao nhất theo từng ngày, không dùng
ngưỡng toàn cục. Khác nhau ở cách đặt K:

- **81,9 %:** mỗi ngày, K bằng đúng số ô Kiểm lâm (mô phỏng) xếp cấp ≥ III **ngày đó**. Trung bình là 750 ô/ngày;
  mùa khô nhiều ô hơn, mùa mưa ít hơn. Đây là số dùng khi so với Kiểm lâm, vì cùng diện tích cảnh báo từng ngày.
- **81,3 %:** K = 750 ô cố định mọi ngày. Đây là số dùng khi nói đến ngân sách cố định, gồm nút "Cùng diện tích
  Kiểm lâm" trên web.

**P/R/F1 ở ngưỡng Max F1 trên test: Stage 1 ghi 27,0 / 27,6 / 27,3, Stage 2 ghi 26,6 / 28,3 / 27,4.**

- Stage 1 so xác suất float32 với ngưỡng float64 0,1545253863134658. Ép sang float32, ngưỡng thành
  0,15452538430690765, nên có một bậc isotonic nằm đúng bằng ngưỡng.
- Phép so ở Stage 1 bỏ bậc đó ra: 1.336 ô-ngày, khoảng 2,1 ô/ngày. Kết quả 27,03 / 27,59 / 27,31 với 50,2 ô/ngày.
- Hệ thống phục vụ (`vnfire/ops/daily.py`, hàm `thresholds_for`) ép ngưỡng về float32 rồi so `p >= ngưỡng`. Bậc đó
  vì vậy được cảnh báo, cho 26,62 / 28,29 / 27,43 với 52,2 ô/ngày.
- **Số chính thức là 26,6 / 28,3 / 27,4, khoảng 52 ô/ngày**, vì nó khớp đúng cảnh báo hệ thống phát ra.

## 5. Đề xuất: có nên tốn Modal cho D3–D6 không?

**Đề xuất: KHÔNG chạy D3–D6. Đóng băng v5.0 + NWP làm mô hình cuối và chuyển sang Giai đoạn 3.** Lý do:

1. **Trần cải thiện của phía mô hình rất thấp, và đã đo được hai lần.**
   - 20 biến thể và tổ hợp ở v6 (X0–X6, seed7, C1, S1, S2) đều cho PR-AUC val trong khoảng 0,237–0,253. Các bản đã
     chấm test cho 0,205–0,220.
   - 6 kiểu trộn ở đây cũng nằm trong khoảng đó, và phần chênh so với v5.0 còn chưa tới +0,01 sau khi phá hoà (mục 1b).
   - Mọi mức tăng PR-AUC toàn quốc đều phải trả bằng ĐB sông Hồng, ĐBSCL và Đông Nam Bộ.
   - D4 (mất cân bằng lớp) và D6 (CatBoost/XGBoost) thay đổi đúng những thứ đã thử, nên kỳ vọng thêm dưới +0,01 PR-AUC
     và nhiều khả năng lặp lại đánh đổi theo vùng.
2. **D3 (làm sạch nhãn) đổi chính định nghĩa đúng/sai.** Số sau khi làm sạch không so được với số trước, và hội đồng dễ
   hiểu là "nới luật chấm". Nếu làm, phải báo cáo song song trên nhãn gốc, nên chi phí giải trình cao hơn lợi ích.
3. **D7 (train lại có cả 2024) xoá tập val sạch.** Sau D7 không còn tập nào chưa nhìn để chứng minh lợi ích, trừ dữ liệu
   NRT sau 10/12/2026. Trước buổi bảo vệ, không đáng đổi tính kiểm chứng lấy một mức tăng không đo được.
4. **Thứ đáng đưa ra hội đồng không nằm ở F1** mà ở 3 điểm:
   - so với Kiểm lâm cùng diện tích: 81,9 % so với 53,8 %, hoặc chỉ cần 267 ô so với 750 ô;
   - 85 % cảnh báo rơi gần một đám cháy thật;
   - thanh trượt điểm vận hành F1/F2/top-K.

   Tất cả đều đã có ở máy và dùng được ngay cho Giai đoạn 3.

**Phương án thay thế nếu vẫn muốn thử một lần, $0:** D2b, trộn theo vùng. Dùng X6 hoặc bản trộn cho Tây Bắc, Nam Trung Bộ
và Tây Nguyên, giữ nguyên v5.0 cho ĐB sông Hồng, ĐBSCL và Đông Nam Bộ, với việc chọn vùng cố định theo kết quả val.
Rủi ro là quá khớp (ĐB sông Hồng chỉ có n = 74 trên val). Muốn phục vụ trên web cũng phải triển khai thêm mô hình X6, nên
tôi không khuyến nghị làm trước buổi bảo vệ.

**Ghi chú cho chặng sau (chưa chạy):** trước bất kỳ D7 nào, phải đóng băng và lưu riêng toàn bộ bảng đánh giá tiền-2024
vào `reports/v6/frozen_pre2024/` kèm `sha256`, gồm:
- `STAGE1_DIAGNOSIS.md`, `MODEL_COMPARISON_BOARD.md`, `RELEASE_V6.md`;
- `reports/v6/stage2/*`, `reports/v4_2/compare_kiemlam.json`;
- danh sách và hash của các cache `data/v4/diag/*.parquet`.

---

# Phụ lục — bảng đầy đủ (sinh tự động)

### D2-a. Trọng số chọn trên val 2024 và kiểm tra ổn định (PR-AUC chặt, lead 1)

Trọng số theo thứ tự (v4.2, v5.0, X6). "Khớp chẵn → chấm lẻ": chọn trọng số chỉ trên các tháng chẵn 2024 rồi chấm trên tháng lẻ (và ngược lại) — đây là con số val ngoài mẫu của chính quy trình chọn trọng số.

| ứng viên | trọng số (toàn val) | PR val (trong mẫu chọn) | khớp chẵn → chấm lẻ | khớp lẻ → chấm chẵn | trọng số theo quý Q1 / Q2 / Q3 / Q4 |
|---|---|---|---|---|---|
| v4.2 + NWP | — | 0.240 | 0.215 | 0.260 | — |
| v5.0 + NWP (đang phục vụ) | — | 0.237 | 0.214 | 0.256 | — |
| X6_combo (thí nghiệm v6) | — | 0.252 | 0.224 | 0.274 | — |
| S2 (stack LR, thí nghiệm) | — | 0.253 | 0.226 | 0.277 | — |
| trộn xác suất v4.2+v5.0 | 0.60 / 0.40 / 0.00 | 0.246 | 0.222 (w 0.65 / 0.35 / 0.00) | 0.266 (w 0.55 / 0.45 / 0.00) | Q1: 0.55 / 0.45 / 0.00 (n=9070); Q2: 0.65 / 0.35 / 0.00 (n=6502); Q3: 0.40 / 0.60 / 0.00 (n=1922); Q4: 0.80 / 0.20 / 0.00 (n=2383) |
| trộn logit v4.2+v5.0 | 0.55 / 0.45 / 0.00 | 0.246 | 0.222 (w 0.65 / 0.35 / 0.00) | 0.266 (w 0.55 / 0.45 / 0.00) | Q1: 0.55 / 0.45 / 0.00 (n=9070); Q2: 0.65 / 0.35 / 0.00 (n=6502); Q3: 0.40 / 0.60 / 0.00 (n=1922); Q4: 0.80 / 0.20 / 0.00 (n=2383) |
| trộn hạng v4.2+v5.0 | 0.55 / 0.45 / 0.00 | 0.246 | 0.222 (w 0.65 / 0.35 / 0.00) | 0.266 (w 0.45 / 0.55 / 0.00) | Q1: 0.45 / 0.55 / 0.00 (n=9070); Q2: 0.70 / 0.30 / 0.00 (n=6502); Q3: 0.45 / 0.55 / 0.00 (n=1922); Q4: 0.65 / 0.35 / 0.00 (n=2383) |
| trộn xác suất v4.2+v5.0+X6 **← chọn trên val** | 0.20 / 0.10 / 0.70 | 0.253 | 0.224 (w 0.20 / 0.00 / 0.80) | 0.274 (w 0.20 / 0.30 / 0.50) | Q1: 0.30 / 0.20 / 0.50 (n=9070); Q2: 0.10 / 0.00 / 0.90 (n=6502); Q3: 0.00 / 0.00 / 1.00 (n=1922); Q4: 0.40 / 0.00 / 0.60 (n=2383) |
| trộn logit v4.2+v5.0+X6 | 0.20 / 0.10 / 0.70 | 0.253 | 0.224 (w 0.20 / 0.00 / 0.80) | 0.274 (w 0.20 / 0.30 / 0.50) | Q1: 0.20 / 0.30 / 0.50 (n=9070); Q2: 0.10 / 0.00 / 0.90 (n=6502); Q3: 0.00 / 0.00 / 1.00 (n=1922); Q4: 0.40 / 0.00 / 0.60 (n=2383) |
| trộn hạng v4.2+v5.0+X6 | 0.10 / 0.10 / 0.80 | 0.252 | 0.224 (w 0.20 / 0.00 / 0.80) | 0.273 (w 0.20 / 0.30 / 0.50) | Q1: 0.20 / 0.30 / 0.50 (n=9070); Q2: 0.00 / 0.00 / 1.00 (n=6502); Q3: 0.00 / 0.10 / 0.90 (n=1922); Q4: 0.30 / 0.00 / 0.70 (n=2383) |

Ghi chú S2: điểm val của S2 là logit khớp chéo theo tháng chẵn/lẻ ngay từ v6 (đã ngoài mẫu); cột "trong mẫu" của S2 vì vậy cũng là ngoài mẫu.

### D2-b. Trước – sau: val 2024 và test 2025+ (lead 1, có NWP)

Brier val = isotonic khớp trên nửa năm kia (tháng chẵn ↔ lẻ) cho MỌI ứng viên. Brier test: v4.2 / v5.0 dùng hiệu chuẩn phát hành, các ứng viên khác dùng isotonic khớp trên toàn val 2024. R̄ = trung bình recall@top 1/2/5/10 %.

| ứng viên | ROC val | PR val | Brier val | R̄ val | ROC test | PR test | Brier test | R̄ test | top 5 % test | top 10 % test |
|---|---|---|---|---|---|---|---|---|---|---|
| v4.2 + NWP | 0.910 | 0.240 | 0.0167 | 31.4 | 0.904 | 0.206 | 0.0153 | 31.6 | 37.9 | 55.0 |
| v5.0 + NWP (đang phục vụ) | 0.909 | 0.237 | 0.0167 | 31.1 | 0.904 | 0.205 | 0.0153 | 31.5 | 37.8 | 55.1 |
| X6_combo (thí nghiệm v6) | 0.913 | 0.252 | 0.0166 | 31.6 | 0.908 | 0.218 | 0.0152 | 32.0 | 38.5 | 55.8 |
| S2 (stack LR, thí nghiệm) | 0.914 | 0.253 | 0.0167 | 31.8 | 0.908 | 0.220 | 0.0152 | 32.1 | 38.7 | 55.8 |
| trộn xác suất v4.2+v5.0 | 0.911 | 0.246 | 0.0167 | 31.5 | 0.905 | 0.212 | 0.0153 | 31.8 | 38.2 | 55.3 |
| trộn hạng v4.2+v5.0 | 0.911 | 0.246 | 0.0167 | 31.5 | 0.905 | 0.212 | 0.0153 | 31.8 | 38.2 | 55.3 |
| trộn xác suất v4.2+v5.0+X6 **(chọn trên val)** | 0.913 | 0.253 | 0.0166 | 31.8 | 0.908 | 0.219 | 0.0152 | 32.0 | 38.5 | 55.7 |
| trộn hạng v4.2+v5.0+X6 | 0.913 | 0.252 | 0.0166 | 31.7 | 0.908 | 0.219 | 0.0152 | 32.0 | 38.6 | 55.7 |

Khoảng tin cậy 90 % (bootstrap khối 7 ngày, 200 lần) của chênh lệch người thắng trên val so với từng mô hình đơn:

| so sánh | ΔPR-AUC val | ΔPR-AUC test | ΔR̄ val (điểm %) | ΔR̄ test (điểm %) |
|---|---|---|---|---|
| trộn xác suất v4.2+v5.0+X6 − v5.0 + NWP (đang phục vụ) | +0.0153 [+0.0120; +0.0187] | +0.0140 [+0.0123; +0.0159] | +0.69 [+0.54; +0.88] | +0.51 [+0.41; +0.64] |
| trộn xác suất v4.2+v5.0+X6 − v4.2 + NWP | +0.0130 [+0.0098; +0.0162] | +0.0134 [+0.0102; +0.0162] | +0.38 [+0.23; +0.50] | +0.40 [+0.20; +0.58] |

### D1-a. Ngưỡng chọn trên val 2024 → áp nguyên lên test 2025+

| ứng viên | điểm vận hành | ngưỡng | P / R / F1 val (trong mẫu chọn ngưỡng) | ô/ngày val | P / R / F1 test | Fβ test | ô/ngày test |
|---|---|---|---|---|---|---|---|
| v4.2 + NWP | Max F1 | 0.1600 | 27.0 / 35.2 / 30.6 | 71 | 26.7 / 28.0 / 27.3 | F1 = 27.3 | 51 |
| v4.2 + NWP | Max F1.5 | 0.1006 | 21.5 / 46.1 / 29.3 | 118 | 21.0 / 38.9 / 27.3 | F1.5 = 30.8 | 91 |
| v4.2 + NWP | Max F2 | 0.0766 | 16.8 / 57.3 / 25.9 | 188 | 16.2 / 50.8 / 24.6 | F2 = 35.6 | 154 |
| v5.0 + NWP (đang phục vụ) | Max F1 | 0.1545 | 26.8 / 35.0 / 30.3 | 72 | 26.6 / 28.3 / 27.4 | F1 = 27.4 | 52 |
| v5.0 + NWP (đang phục vụ) | Max F1.5 | 0.1051 | 21.7 / 45.0 / 29.3 | 114 | 21.2 / 38.6 / 27.3 | F1.5 = 30.8 | 90 |
| v5.0 + NWP (đang phục vụ) | Max F2 | 0.0836 | 17.4 / 54.7 / 26.4 | 173 | 16.9 / 49.3 / 25.2 | F2 = 35.6 | 143 |
| S2 (stack LR, thí nghiệm) | Max F1 | 0.1610 | 27.7 / 36.4 / 31.5 | 72 | 26.7 / 30.4 / 28.4 | F1 = 28.4 | 56 |
| S2 (stack LR, thí nghiệm) | Max F1.5 | 0.1136 | 22.3 / 46.3 / 30.1 | 114 | 21.4 / 40.8 / 28.1 | F1.5 = 31.9 | 94 |
| S2 (stack LR, thí nghiệm) | Max F2 | 0.0827 | 18.4 / 55.3 / 27.6 | 165 | 17.5 / 50.2 / 26.0 | F2 = 36.6 | 141 |
| trộn xác suất v4.2+v5.0+X6 | Max F1 | 0.1567 | 26.3 / 38.3 / 31.2 | 80 | 25.4 / 32.1 / 28.4 | F1 = 28.4 | 62 |
| trộn xác suất v4.2+v5.0+X6 | Max F1.5 | 0.1123 | 21.1 / 49.0 / 29.5 | 128 | 20.2 / 43.0 / 27.5 | F1.5 = 31.9 | 105 |
| trộn xác suất v4.2+v5.0+X6 | Max F2 | 0.0803 | 18.3 / 55.1 / 27.5 | 165 | 17.5 / 49.7 / 25.9 | F2 = 36.4 | 139 |
| trộn hạng v4.2+v5.0+X6 | Max F1 | 0.1587 | 27.0 / 36.9 / 31.2 | 75 | 26.1 / 30.7 / 28.2 | F1 = 28.2 | 58 |
| trộn hạng v4.2+v5.0+X6 | Max F1.5 | 0.1092 | 21.0 / 49.1 / 29.5 | 128 | 20.1 / 43.2 / 27.4 | F1.5 = 31.9 | 106 |
| trộn hạng v4.2+v5.0+X6 | Max F2 | 0.0792 | 17.7 / 56.6 / 26.9 | 176 | 16.9 / 51.6 / 25.5 | F2 = 36.6 | 150 |
| trộn xác suất v4.2+v5.0 | Max F1 | 0.1566 | 26.7 / 36.4 / 30.8 | 75 | 26.4 / 29.3 / 27.8 | F1 = 27.8 | 55 |
| trộn xác suất v4.2+v5.0 | Max F1.5 | 0.1114 | 21.7 / 45.9 / 29.5 | 116 | 21.3 / 38.8 / 27.5 | F1.5 = 31.0 | 89 |
| trộn xác suất v4.2+v5.0 | Max F2 | 0.0804 | 17.7 / 55.2 / 26.8 | 172 | 17.1 / 49.0 / 25.4 | F2 = 35.7 | 141 |

### D1-b. Ngân sách cố định K ô/ngày (top-K mỗi ngày, không có ngưỡng nào để chọn)

K = 52 ≈ số ô cháy trung bình/ngày; 140 = 5 % lưới; 279 = 10 %; 293 = số ô VNFire cần để bắt bằng Kiểm lâm cấp III (theo compare_kiemlam.json); 750 ≈ diện tích Kiểm lâm cấp III/ngày. Ô: P / R / F1 (%).

| ứng viên | tập | K = 52 | K = 140 | K = 279 | K = 293 | K = 750 |
|---|---|---|---|---|---|---|
| v4.2 + NWP | val | 20.6 / 19.5 / 20.1 | 14.9 / 37.9 / 21.4 | 10.8 / 55.0 / 18.1 | 10.6 / 56.3 / 17.8 | 5.9 / 81.2 / 11.1 |
| v4.2 + NWP | test | 18.8 / 19.9 / 19.3 | 13.3 / 37.9 / 19.7 | 9.7 / 55.0 / 16.5 | 9.4 / 56.3 / 16.2 | 5.3 / 81.4 / 10.0 |
| v5.0 + NWP (đang phục vụ) | val | 20.4 / 19.3 / 19.8 | 14.6 / 37.2 / 21.0 | 10.8 / 54.9 / 18.1 | 10.5 / 56.1 / 17.7 | 5.9 / 81.2 / 11.1 |
| v5.0 + NWP (đang phục vụ) | test | 18.6 / 19.7 / 19.1 | 13.3 / 37.8 / 19.7 | 9.7 / 55.1 / 16.5 | 9.4 / 56.3 / 16.2 | 5.3 / 81.3 / 10.0 |
| S2 (stack LR, thí nghiệm) | val | 20.9 / 19.8 / 20.4 | 15.0 / 38.3 / 21.6 | 11.0 / 55.7 / 18.3 | 10.7 / 57.1 / 18.0 | 6.0 / 81.9 / 11.2 |
| S2 (stack LR, thí nghiệm) | test | 19.1 / 20.2 / 19.6 | 13.6 / 38.7 / 20.1 | 9.8 / 55.8 / 16.7 | 9.6 / 57.1 / 16.4 | 5.4 / 82.1 / 10.1 |
| trộn xác suất v4.2+v5.0+X6 | val | 20.7 / 19.6 / 20.1 | 15.0 / 38.3 / 21.6 | 11.0 / 55.7 / 18.3 | 10.7 / 57.1 / 18.0 | 6.0 / 81.9 / 11.2 |
| trộn xác suất v4.2+v5.0+X6 | test | 19.0 / 20.1 / 19.5 | 13.5 / 38.5 / 20.0 | 9.8 / 55.7 / 16.7 | 9.6 / 57.0 / 16.4 | 5.4 / 82.0 / 10.1 |
| trộn hạng v4.2+v5.0+X6 | val | 20.7 / 19.6 / 20.2 | 15.0 / 38.2 / 21.5 | 11.0 / 55.6 / 18.3 | 10.7 / 57.1 / 18.0 | 6.0 / 81.9 / 11.2 |
| trộn hạng v4.2+v5.0+X6 | test | 19.0 / 20.1 / 19.5 | 13.5 / 38.6 / 20.0 | 9.8 / 55.7 / 16.7 | 9.6 / 57.0 / 16.4 | 5.4 / 82.0 / 10.1 |
| trộn xác suất v4.2+v5.0 | val | 20.6 / 19.5 / 20.0 | 14.8 / 37.8 / 21.3 | 10.9 / 55.3 / 18.2 | 10.6 / 56.5 / 17.8 | 6.0 / 81.5 / 11.1 |
| trộn xác suất v4.2+v5.0 | test | 18.7 / 19.8 / 19.3 | 13.4 / 38.2 / 19.9 | 9.7 / 55.3 / 16.6 | 9.5 / 56.6 / 16.3 | 5.4 / 81.7 / 10.1 |

### D1-c. So với Kiểm lâm (Nesterov mô phỏng) — cùng lưới, cùng ngày, cùng nhãn, cùng số ô cảnh báo mỗi ngày

**val** — Kiểm lâm: ≥ III 823 ô/ngày, ≥ IV 594, V 411.

| hệ thống | >=III: R / P (%) | ô/ngày cần để bằng recall KL | >=IV: R / P (%) | ô/ngày cần để bằng recall KL | V: R / P (%) | ô/ngày cần để bằng recall KL |
|---|---|---|---|---|---|---|
| Kiểm lâm (mô phỏng) | 66.0 / 4.4 | 823 | 54.3 / 5.0 | 594 | 44.2 / 5.9 | 411 |
| v4.2 + NWP | 85.8 / 5.7 | 420 | 77.8 / 7.2 | 273 | 68.6 / 9.2 | 182 |
| v5.0 + NWP (đang phục vụ) | 85.7 / 5.7 | 424 | 77.6 / 7.2 | 274 | 68.8 / 9.2 | 190 |
| S2 (stack LR, thí nghiệm) | 86.3 / 5.8 | 410 | 78.4 / 7.3 | 265 | 69.4 / 9.3 | 180 |
| trộn xác suất v4.2+v5.0+X6 | 86.1 / 5.7 | 411 | 78.4 / 7.3 | 266 | 69.3 / 9.3 | 180 |
| trộn hạng v4.2+v5.0+X6 | 86.1 / 5.7 | 412 | 78.4 / 7.2 | 266 | 69.4 / 9.3 | 181 |

**test** — Kiểm lâm: ≥ III 750 ô/ngày, ≥ IV 480, V 279.

| hệ thống | >=III: R / P (%) | ô/ngày cần để bằng recall KL | >=IV: R / P (%) | ô/ngày cần để bằng recall KL | V: R / P (%) | ô/ngày cần để bằng recall KL |
|---|---|---|---|---|---|---|
| Kiểm lâm (mô phỏng) | 53.8 / 3.5 | 750 | 40.2 / 4.1 | 480 | 28.6 / 5.0 | 279 |
| v4.2 + NWP | 82.2 / 5.4 | 268 | 69.8 / 7.1 | 154 | 53.6 / 9.4 | 89 |
| v5.0 + NWP (đang phục vụ) | 81.9 / 5.4 | 267 | 69.5 / 7.1 | 155 | 53.6 / 9.4 | 91 |
| S2 (stack LR, thí nghiệm) | 82.6 / 5.4 | 259 | 70.2 / 7.2 | 149 | 54.1 / 9.5 | 87 |
| trộn xác suất v4.2+v5.0+X6 | 82.6 / 5.4 | 260 | 70.0 / 7.2 | 151 | 54.1 / 9.5 | 88 |
| trộn hạng v4.2+v5.0+X6 | 82.6 / 5.4 | 260 | 70.0 / 7.2 | 151 | 54.1 / 9.5 | 88 |
| core_v42 (như compare_kiemlam.json) | 80.6 / 5.3 | 293 | 68.0 / 7.0 | 167 | 52.0 / 9.2 | 94 |
| core_v50 | 80.7 / 5.3 | 291 | 68.1 / 7.0 | 166 | 52.2 / 9.2 | 96 |

### D0. Chấm song song: (a) chuẩn gốc ô-ngày chặt và (b) dung sai 3×3 ô / ±1 ngày cấp vụ cháy

**val** — 19877 ô-ngày cháy gộp thành **5385 vụ**; trung vị 1 ô-ngày/vụ, 66.5 % vụ chỉ 1 ô-ngày, 76.6 % vụ chỉ trong 1 ngày, p90 = 4, lớn nhất 1255; 960 vụ ≥ 3 ô-ngày, 203 vụ ≥ 10 ô-ngày, 1260 vụ kéo dài ≥ 2 ngày. Vùng "được tính đúng" của (b) chiếm 17.8 % ô-ngày → đó cũng là precision (b) kỳ vọng của cảnh báo ngẫu nhiên.

| bộ cảnh báo | ô/ngày | (a) P | (a) R ô-ngày | (a) F1 | R vụ (khớp đúng ô-ngày) | (b) R ô-ngày dung sai | (b) R vụ dung sai | (b) R vụ — ngày đầu | (b) R vụ ≥ 3 ô-ngày | (b) R vụ ≥ 10 ô-ngày | (b) R vụ ≥ 2 ngày | (b) P dung sai | (b) F1 dung sai |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence (cháy hôm qua) | 55 | 19.7 | 19.7 | 19.7 | 12.1 | 79.6 | 38.7 | 22.1 | 93.0 | 99.0 | 100.0 | 71.1 | 50.1 |
| random @ 52 | 52 | 2.0 | 1.9 | 1.9 | 4.5 | 33.8 | 36.0 | 29.6 | 66.8 | 93.1 | 62.1 | 18.0 | 24.0 |
| random @ 140 | 140 | 2.0 | 5.2 | 2.9 | 10.4 | 67.5 | 66.2 | 60.7 | 91.1 | 99.5 | 87.1 | 17.8 | 28.1 |
| v4.2 + NWP @ ngưỡng Max F1 (val) | 71 | 27.0 | 35.2 | 30.6 | 10.6 | 62.5 | 23.6 | 19.1 | 56.5 | 88.2 | 49.4 | 90.7 | 37.4 |
| v4.2 + NWP @ 52 | 52 | 20.6 | 19.5 | 20.1 | 11.1 | 49.6 | 23.4 | 19.9 | 51.0 | 74.9 | 44.6 | 69.2 | 35.0 |
| v4.2 + NWP @ 140 | 140 | 14.9 | 37.9 | 21.4 | 23.0 | 68.8 | 42.2 | 39.3 | 70.4 | 85.7 | 64.8 | 61.7 | 50.1 |
| v5.0 + NWP (đang phục vụ) @ ngưỡng Max F1 (val) | 72 | 26.8 | 35.0 | 30.3 | 12.1 | 64.4 | 26.8 | 21.9 | 62.4 | 93.1 | 54.7 | 88.5 | 41.1 |
| v5.0 + NWP (đang phục vụ) @ 52 | 52 | 20.4 | 19.3 | 19.8 | 11.8 | 50.8 | 25.1 | 21.2 | 53.9 | 79.8 | 47.6 | 67.4 | 36.6 |
| v5.0 + NWP (đang phục vụ) @ 140 | 140 | 14.6 | 37.2 | 21.0 | 23.3 | 71.1 | 45.4 | 41.8 | 74.9 | 93.1 | 69.4 | 60.0 | 51.7 |
| S2 (stack LR, thí nghiệm) @ ngưỡng Max F1 (val) | 72 | 27.7 | 36.4 | 31.5 | 11.7 | 64.4 | 25.3 | 20.4 | 61.4 | 93.6 | 53.7 | 90.6 | 39.6 |
| S2 (stack LR, thí nghiệm) @ 52 | 52 | 20.9 | 19.8 | 20.4 | 11.5 | 50.9 | 24.7 | 20.9 | 53.1 | 77.3 | 47.6 | 69.1 | 36.4 |
| S2 (stack LR, thí nghiệm) @ 140 | 140 | 15.0 | 38.3 | 21.6 | 23.8 | 70.6 | 44.2 | 40.5 | 73.2 | 90.6 | 68.5 | 61.3 | 51.4 |
| trộn xác suất v4.2+v5.0+X6 @ ngưỡng Max F1 (val) | 80 | 26.3 | 38.3 | 31.2 | 13.3 | 66.8 | 28.1 | 23.0 | 66.5 | 96.1 | 58.4 | 89.3 | 42.7 |
| trộn xác suất v4.2+v5.0+X6 @ 52 | 52 | 20.7 | 19.6 | 20.1 | 11.4 | 51.0 | 24.8 | 20.9 | 53.6 | 78.3 | 47.8 | 68.8 | 36.5 |
| trộn xác suất v4.2+v5.0+X6 @ 140 | 140 | 15.0 | 38.3 | 21.6 | 23.6 | 70.6 | 44.2 | 40.5 | 74.5 | 93.1 | 68.4 | 61.3 | 51.4 |
| trộn hạng v4.2+v5.0+X6 @ ngưỡng Max F1 (val) | 75 | 27.0 | 36.9 | 31.2 | 12.5 | 65.7 | 26.7 | 21.7 | 64.5 | 95.6 | 56.3 | 89.8 | 41.1 |
| trộn hạng v4.2+v5.0+X6 @ 52 | 52 | 20.7 | 19.6 | 20.2 | 11.5 | 51.1 | 24.8 | 21.0 | 53.3 | 77.8 | 47.5 | 68.9 | 36.5 |
| trộn hạng v4.2+v5.0+X6 @ 140 | 140 | 15.0 | 38.2 | 21.5 | 23.5 | 70.7 | 44.4 | 40.7 | 74.6 | 93.1 | 68.5 | 61.2 | 51.5 |

**test** — 31838 ô-ngày cháy gộp thành **9517 vụ**; trung vị 1 ô-ngày/vụ, 66.6 % vụ chỉ 1 ô-ngày, 77.1 % vụ chỉ trong 1 ngày, p90 = 4, lớn nhất 1890; 1721 vụ ≥ 3 ô-ngày, 362 vụ ≥ 10 ô-ngày, 2181 vụ kéo dài ≥ 2 ngày. Vùng "được tính đúng" của (b) chiếm 16.5 % ô-ngày → đó cũng là precision (b) kỳ vọng của cảnh báo ngẫu nhiên.

| bộ cảnh báo | ô/ngày | (a) P | (a) R ô-ngày | (a) F1 | R vụ (khớp đúng ô-ngày) | (b) R ô-ngày dung sai | (b) R vụ dung sai | (b) R vụ — ngày đầu | (b) R vụ ≥ 3 ô-ngày | (b) R vụ ≥ 10 ô-ngày | (b) R vụ ≥ 2 ngày | (b) P dung sai | (b) F1 dung sai |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence (cháy hôm qua) | 49 | 18.5 | 18.5 | 18.5 | 11.9 | 76.2 | 36.5 | 20.0 | 90.4 | 99.4 | 100.0 | 66.9 | 47.2 |
| random @ 52 | 52 | 1.8 | 1.9 | 1.9 | 4.6 | 33.1 | 36.1 | 30.0 | 66.6 | 95.0 | 60.6 | 16.6 | 22.8 |
| random @ 140 | 140 | 1.7 | 4.8 | 2.5 | 9.9 | 65.8 | 65.4 | 60.1 | 91.1 | 99.7 | 87.8 | 16.3 | 26.2 |
| v4.2 + NWP @ ngưỡng Max F1 (val) | 51 | 26.7 | 28.0 | 27.3 | 10.8 | 56.7 | 22.0 | 17.1 | 55.5 | 92.8 | 49.0 | 86.9 | 35.1 |
| v4.2 + NWP @ 52 | 52 | 18.8 | 19.9 | 19.3 | 11.6 | 50.9 | 24.9 | 20.8 | 56.0 | 87.0 | 48.9 | 66.2 | 36.2 |
| v4.2 + NWP @ 140 | 140 | 13.3 | 37.9 | 19.7 | 24.0 | 70.2 | 45.2 | 41.1 | 76.9 | 94.8 | 71.8 | 58.2 | 50.9 |
| v5.0 + NWP (đang phục vụ) @ ngưỡng Max F1 (val) | 52 | 26.6 | 28.3 | 27.4 | 12.0 | 59.5 | 24.4 | 18.7 | 61.4 | 94.2 | 55.1 | 85.3 | 38.0 |
| v5.0 + NWP (đang phục vụ) @ 52 | 52 | 18.6 | 19.7 | 19.1 | 12.0 | 52.3 | 26.9 | 22.3 | 58.9 | 89.5 | 52.2 | 64.6 | 38.0 |
| v5.0 + NWP (đang phục vụ) @ 140 | 140 | 13.3 | 37.8 | 19.7 | 24.9 | 72.2 | 48.1 | 43.5 | 81.3 | 98.9 | 75.5 | 56.7 | 52.0 |
| S2 (stack LR, thí nghiệm) @ ngưỡng Max F1 (val) | 56 | 26.7 | 30.4 | 28.4 | 12.2 | 61.1 | 24.7 | 18.8 | 62.0 | 95.3 | 55.6 | 87.1 | 38.4 |
| S2 (stack LR, thí nghiệm) @ 52 | 52 | 19.1 | 20.2 | 19.6 | 12.3 | 52.3 | 26.2 | 21.3 | 57.9 | 88.7 | 51.7 | 65.9 | 37.5 |
| S2 (stack LR, thí nghiệm) @ 140 | 140 | 13.6 | 38.7 | 20.1 | 24.9 | 71.6 | 46.1 | 41.5 | 79.5 | 97.8 | 74.7 | 58.1 | 51.4 |
| trộn xác suất v4.2+v5.0+X6 @ ngưỡng Max F1 (val) | 62 | 25.4 | 32.1 | 28.4 | 13.6 | 63.1 | 27.2 | 21.1 | 66.0 | 95.9 | 59.7 | 85.8 | 41.3 |
| trộn xác suất v4.2+v5.0+X6 @ 52 | 52 | 19.0 | 20.1 | 19.5 | 12.4 | 52.0 | 26.3 | 21.6 | 57.5 | 89.5 | 51.2 | 65.8 | 37.5 |
| trộn xác suất v4.2+v5.0+X6 @ 140 | 140 | 13.5 | 38.5 | 20.0 | 24.7 | 71.4 | 46.4 | 42.0 | 79.2 | 97.8 | 74.2 | 58.0 | 51.6 |
| trộn hạng v4.2+v5.0+X6 @ ngưỡng Max F1 (val) | 58 | 26.1 | 30.7 | 28.2 | 12.6 | 61.7 | 25.8 | 19.9 | 63.5 | 95.0 | 57.5 | 86.4 | 39.7 |
| trộn hạng v4.2+v5.0+X6 @ 52 | 52 | 19.0 | 20.1 | 19.5 | 12.4 | 52.1 | 26.4 | 21.8 | 57.7 | 89.2 | 51.6 | 65.8 | 37.7 |
| trộn hạng v4.2+v5.0+X6 @ 140 | 140 | 13.5 | 38.6 | 20.0 | 24.9 | 71.5 | 46.7 | 42.2 | 79.3 | 98.1 | 74.4 | 58.0 | 51.7 |

### Vụ cháy báo chí — phân vị hạng của ô vụ cháy trong ngày cháy (lead 1, có NWP; 0 % = rủi ro nhất cả nước)

Cột "ô" = phân vị của đúng ô 0,1°; "3×3" = phân vị tốt nhất trong 3×3 ô quanh vụ. Ô: trung vị % · số vụ trong top 5 % · top 10 %.

| tập | nhóm | n | v4.2 + NWP ô | v4.2 + NWP 3×3 | v5.0 + NWP (đang phục vụ) ô | v5.0 + NWP (đang phục vụ) 3×3 | S2 (stack LR, thí nghiệm) ô | S2 (stack LR, thí nghiệm) 3×3 | trộn xác suất v4.2+v5.0+X6 ô | trộn xác suất v4.2+v5.0+X6 3×3 | trộn hạng v4.2+v5.0+X6 ô | trộn hạng v4.2+v5.0+X6 3×3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val_2024 | geo_ok (chính) | 18 | 28.8 · 1 · 4 | 8.2 · 6 · 9 | 23.6 · 2 · 2 | 7.1 · 6 · 11 | 25.5 · 2 · 3 | 9.0 · 7 · 9 | 26.5 · 2 · 2 | 8.1 · 7 · 11 | 26.4 · 2 · 2 | 8.2 · 7 · 11 |
| val_2024 | geo_ok · manual_seed | 10 | 24.2 · 1 · 2 | 5.7 · 4 · 6 | 19.2 · 1 · 1 | 6.2 · 3 · 8 | 23.7 · 1 · 2 | 6.7 · 4 · 6 | 23.1 · 1 · 1 | 7.2 · 4 · 8 | 23.7 · 1 · 1 | 7.3 · 4 · 8 |
| val_2024 | geo_ok · vệ tinh bỏ sót | 4 | 60.0 · 0 · 0 | 27.6 · 0 · 0 | 67.0 · 0 · 0 | 26.4 · 0 · 0 | 58.5 · 0 · 0 | 23.0 · 0 · 0 | 58.8 · 0 · 0 | 24.1 · 0 · 0 | 58.5 · 0 · 0 | 24.1 · 0 · 0 |
| val_2024 | tham khảo: cả vụ định vị cấp tỉnh | 18 | 28.8 · 1 · 4 | 8.2 · 6 · 9 | 23.6 · 2 · 2 | 7.1 · 6 · 11 | 25.5 · 2 · 3 | 9.0 · 7 · 9 | 26.5 · 2 · 2 | 8.1 · 7 · 11 | 26.4 · 2 · 2 | 8.2 · 7 · 11 |
| test_2025plus | geo_ok (chính) | 16 | 31.6 · 0 · 1 | 14.4 · 4 · 6 | 26.2 · 0 · 0 | 8.7 · 5 · 9 | 27.0 · 0 · 1 | 11.9 · 3 · 7 | 28.0 · 0 · 1 | 11.6 · 4 · 6 | 27.6 · 0 · 1 | 11.6 · 4 · 6 |
| test_2025plus | geo_ok · manual_seed | 8 | 35.0 · 0 · 1 | 9.7 · 2 · 4 | 30.5 · 0 · 0 | 6.5 · 3 · 6 | 29.7 · 0 · 0 | 9.5 · 2 · 4 | 29.9 · 0 · 1 | 9.3 · 2 · 4 | 29.5 · 0 · 1 | 9.4 · 2 · 4 |
| test_2025plus | geo_ok · vệ tinh bỏ sót | 8 | 54.5 · 0 · 0 | 20.7 · 0 · 1 | 42.1 · 0 · 0 | 13.9 · 0 · 2 | 40.8 · 0 · 0 | 15.7 · 0 · 1 | 41.5 · 0 · 0 | 14.9 · 0 · 1 | 41.3 · 0 · 0 | 14.9 · 0 · 1 |
| test_2025plus | tham khảo: cả vụ định vị cấp tỉnh | 18 | 31.6 · 1 · 2 | 14.4 · 5 · 7 | 26.2 · 1 · 1 | 8.7 · 6 · 10 | 27.0 · 1 · 2 | 11.9 · 4 · 8 | 28.0 · 1 · 2 | 11.6 · 5 · 7 | 27.6 · 1 · 2 | 11.6 · 5 · 7 |

### D2-c. Theo vùng và cháy mới — top 5 % recall (%), Δ so với v5.0 + NWP [CI 90 %]

Tiêu chí (như RELEASE_V6): Tây Nguyên ≥ mốc; cháy mới ≥ mốc + 1 điểm; không vùng nào tụt > 2 điểm.

**val** — n ô-ngày cháy: Tây Bắc 3819, Đông Bắc 2371, ĐB sông Hồng 74, Bắc Trung Bộ 2667, Nam Trung Bộ 3990, Tây Nguyên 5335, Đông Nam Bộ 978, ĐBSCL 643

| ứng viên | tất cả | cháy mới | Tây Bắc | Đông Bắc | ĐB sông Hồng | Bắc Trung Bộ | Nam Trung Bộ | Tây Nguyên | Đông Nam Bộ | ĐBSCL | vùng tụt > 2 điểm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v42 | 37.9 | 26.5 (+1.1) | 51.5 (+2.5 [+1.2; +4.1]) | 21.6 (-2.9 [-4.4; -1.5]) | 5.4 (-13.5 [-17.6; -6.5]) | 24.8 (-3.9 [-4.6; -2.9]) | 47.3 (+3.7 [+2.5; +4.8]) | 46.1 (+3.8 [+3.1; +4.4]) | 3.4 (-2.8 [-4.4; -1.8]) | 3.0 (-14.3 [-19.4; -10.7]) | Đông Bắc -2.9, ĐB sông Hồng -13.5, Bắc Trung Bộ -3.9, Đông Nam Bộ -2.8, ĐBSCL -14.3 |
| v50 | 37.2 | 25.4 | 49.0 | 24.4 | 18.9 | 28.7 | 43.6 | 42.3 | 6.1 | 17.3 | — |
| X6 | 38.0 | 26.2 (+0.8) | 51.6 (+2.6 [+0.7; +4.8]) | 24.9 (+0.5 [-0.5; +1.5]) | 10.8 (-8.1 [-12.6; -3.4]) | 28.9 (+0.1 [-0.8; +1.3]) | 45.2 (+1.7 [+0.9; +2.6]) | 43.3 (+1.0 [-0.6; +2.3]) | 4.0 (-2.1 [-3.4; -1.1]) | 8.7 (-8.6 [-12.0; -6.3]) | ĐB sông Hồng -8.1, Đông Nam Bộ -2.1, ĐBSCL -8.6 |
| S2 | 38.3 | 26.2 (+0.8) | 52.5 (+3.5 [+1.7; +5.7]) | 24.6 (+0.2 [-0.8; +1.1]) | 12.2 (-6.8 [-11.8; -1.8]) | 27.9 (-0.9 [-1.7; +0.2]) | 45.4 (+1.8 [+0.9; +2.7]) | 44.3 (+2.0 [+0.6; +3.2]) | 4.3 (-1.8 [-3.1; -0.9]) | 7.5 (-9.8 [-13.1; -7.5]) | ĐB sông Hồng -6.8, ĐBSCL -9.8 |
| prob2 | 37.8 | 26.2 (+0.8) | 51.5 (+2.6 [+1.9; +3.4]) | 23.3 (-1.1 [-2.1; -0.1]) | 9.5 (-9.5 [-13.7; -4.1]) | 27.0 (-1.7 [-2.2; -1.0]) | 45.7 (+2.1 [+1.3; +2.9]) | 44.4 (+2.1 [+1.5; +2.7]) | 3.7 (-2.5 [-3.9; -1.5]) | 7.2 (-10.1 [-14.1; -7.6]) | ĐB sông Hồng -9.5, Đông Nam Bộ -2.5, ĐBSCL -10.1 |
| rank2 | 37.8 | 26.2 (+0.8) | 51.5 (+2.5 [+1.8; +3.4]) | 23.4 (-1.0 [-2.1; +0.0]) | 8.1 (-10.8 [-14.6; -5.0]) | 27.4 (-1.3 [-1.8; -0.5]) | 45.7 (+2.1 [+1.4; +3.0]) | 44.3 (+2.0 [+1.5; +2.5]) | 3.8 (-2.4 [-3.7; -1.4]) | 6.1 (-11.2 [-15.5; -8.4]) | ĐB sông Hồng -10.8, Đông Nam Bộ -2.4, ĐBSCL -11.2 |
| prob3 | 38.3 | 26.3 (+0.9) | 52.0 (+3.1 [+1.5; +4.8]) | 24.4 (+0.0 [-1.0; +0.9]) | 10.8 (-8.1 [-12.6; -3.4]) | 28.5 (-0.3 [-1.1; +0.8]) | 45.8 (+2.2 [+1.5; +3.2]) | 44.2 (+1.9 [+0.6; +2.9]) | 3.9 (-2.2 [-3.7; -1.3]) | 8.1 (-9.2 [-12.4; -6.8]) | ĐB sông Hồng -8.1, Đông Nam Bộ -2.2, ĐBSCL -9.2 |
| rank3 | 38.2 | 26.2 (+0.8) | 51.7 (+2.7 [+1.0; +4.6]) | 24.5 (+0.0 [-0.9; +0.9]) | 10.8 (-8.1 [-12.6; -3.4]) | 28.7 (-0.0 [-0.9; +1.1]) | 45.6 (+2.0 [+1.3; +2.9]) | 44.0 (+1.7 [+0.4; +2.7]) | 3.9 (-2.2 [-3.7; -1.3]) | 8.9 (-8.4 [-11.5; -6.3]) | ĐB sông Hồng -8.1, Đông Nam Bộ -2.2, ĐBSCL -8.4 |

**test** — n ô-ngày cháy: Tây Bắc 4652, Đông Bắc 4608, ĐB sông Hồng 167, Bắc Trung Bộ 5307, Nam Trung Bộ 7328, Tây Nguyên 7461, Đông Nam Bộ 1496, ĐBSCL 819

| ứng viên | tất cả | cháy mới | Tây Bắc | Đông Bắc | ĐB sông Hồng | Bắc Trung Bộ | Nam Trung Bộ | Tây Nguyên | Đông Nam Bộ | ĐBSCL | vùng tụt > 2 điểm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v42 | 37.9 | 27.0 (+0.2) | 49.4 (+3.4 [+2.4; +4.4]) | 21.8 (-5.5 [-7.6; -3.9]) | 0.6 (-16.8 [-21.2; -10.1]) | 28.5 (-4.8 [-5.6; -4.0]) | 49.3 (+4.2 [+3.4; +5.0]) | 47.5 (+3.4 [+2.7; +4.1]) | 5.6 (-4.7 [-5.9; -3.4]) | 2.2 (-10.3 [-14.4; -5.9]) | Đông Bắc -5.5, ĐB sông Hồng -16.8, Bắc Trung Bộ -4.8, Đông Nam Bộ -4.7, ĐBSCL -10.3 |
| v50 | 37.8 | 26.8 | 46.1 | 27.3 | 17.4 | 33.3 | 45.1 | 44.1 | 10.3 | 12.5 | — |
| X6 | 38.5 | 27.4 (+0.6) | 48.7 (+2.6 [+1.9; +3.7]) | 27.6 (+0.3 [-0.7; +1.1]) | 7.8 (-9.6 [-12.8; -4.9]) | 32.6 (-0.6 [-1.3; +0.2]) | 47.2 (+2.1 [+1.3; +3.1]) | 45.0 (+0.9 [-0.0; +1.5]) | 7.2 (-3.1 [-4.1; -2.1]) | 7.4 (-5.0 [-6.4; -3.3]) | ĐB sông Hồng -9.6, Đông Nam Bộ -3.1, ĐBSCL -5.0 |
| S2 | 38.7 | 27.0 (+0.2) | 49.5 (+3.4 [+2.6; +4.2]) | 27.5 (+0.2 [-0.7; +1.0]) | 7.2 (-10.2 [-13.4; -5.6]) | 31.8 (-1.5 [-2.1; -0.8]) | 47.7 (+2.7 [+1.9; +3.5]) | 45.4 (+1.3 [+0.5; +1.9]) | 7.1 (-3.2 [-4.1; -2.2]) | 6.7 (-5.7 [-7.3; -3.8]) | ĐB sông Hồng -10.2, Đông Nam Bộ -3.2, ĐBSCL -5.7 |
| prob2 | 38.2 | 27.3 (+0.5) | 49.2 (+3.1 [+2.5; +3.8]) | 25.1 (-2.3 [-3.7; -1.2]) | 9.6 (-7.8 [-10.2; -3.4]) | 30.7 (-2.5 [-3.0; -1.9]) | 47.7 (+2.6 [+2.0; +3.2]) | 46.1 (+2.0 [+1.5; +2.5]) | 7.2 (-3.1 [-4.0; -2.4]) | 5.7 (-6.7 [-9.2; -4.3]) | Đông Bắc -2.3, ĐB sông Hồng -7.8, Bắc Trung Bộ -2.5, Đông Nam Bộ -3.1, ĐBSCL -6.7 |
| rank2 | 38.2 | 27.3 (+0.5) | 49.2 (+3.1 [+2.5; +3.7]) | 25.2 (-2.1 [-3.6; -0.9]) | 5.4 (-12.0 [-15.7; -6.9]) | 31.1 (-2.2 [-2.7; -1.6]) | 47.5 (+2.4 [+1.8; +3.0]) | 46.1 (+2.0 [+1.5; +2.4]) | 7.2 (-3.1 [-3.9; -2.3]) | 4.5 (-7.9 [-10.8; -5.0]) | Đông Bắc -2.1, ĐB sông Hồng -12.0, Bắc Trung Bộ -2.2, Đông Nam Bộ -3.1, ĐBSCL -7.9 |
| prob3 | 38.5 | 27.4 (+0.6) | 49.0 (+2.9 [+2.3; +3.7]) | 26.9 (-0.4 [-1.5; +0.4]) | 7.2 (-10.2 [-13.3; -5.4]) | 32.3 (-1.0 [-1.7; -0.4]) | 47.5 (+2.4 [+1.7; +3.2]) | 45.4 (+1.3 [+0.6; +1.9]) | 6.9 (-3.4 [-4.4; -2.4]) | 6.5 (-6.0 [-7.6; -4.2]) | ĐB sông Hồng -10.2, Đông Nam Bộ -3.4, ĐBSCL -6.0 |
| rank3 | 38.6 | 27.4 (+0.6) | 49.0 (+2.9 [+2.2; +3.8]) | 27.1 (-0.2 [-1.2; +0.5]) | 7.2 (-10.2 [-13.3; -5.4]) | 32.4 (-0.8 [-1.5; -0.2]) | 47.3 (+2.3 [+1.6; +3.0]) | 45.4 (+1.3 [+0.7; +1.9]) | 7.2 (-3.1 [-4.2; -2.2]) | 6.8 (-5.6 [-7.2; -3.7]) | ĐB sông Hồng -10.2, Đông Nam Bộ -3.1, ĐBSCL -5.6 |

### Phá hoà xếp hạng bằng điểm thô (không khớp tham số nào; xác suất / ngưỡng / cảnh báo tại ngưỡng giữ nguyên)

| mô hình | PR val | PR test | ROC test | R̄ test | top 5 % test | K=52 R test | K=140 R test | K=293 R test |
|---|---|---|---|---|---|---|---|---|
| v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 0.237 | 0.205 | 0.904 | 31.5 | 37.8 | 19.7 | 37.8 | 56.3 |
| v5.0 + NWP phá hoà bằng điểm thô | 0.243 | 0.210 | 0.904 | 31.4 | 37.8 | 19.5 | 37.8 | 56.3 |
| v4.2 + NWP phục vụ | 0.240 | 0.206 | 0.904 | 31.6 | 37.9 | 19.9 | 37.9 | 56.3 |
| v4.2 + NWP phá hoà bằng điểm thô | 0.245 | 0.210 | 0.904 | 31.6 | 37.9 | 19.8 | 37.9 | 56.3 |
| X6_combo (thí nghiệm v6) | 0.252 | 0.218 | 0.908 | 32.0 | 38.5 | 20.0 | 38.5 | 57.0 |

CI 90 % (bootstrap khối 7 ngày, 100 lần):

| so sánh | ΔPR val | ΔPR test | ΔR̄ val (điểm) | ΔR̄ test (điểm) |
|---|---|---|---|---|
| v5.0 + NWP phá hoà bằng điểm thô − v5.0 + NWP phục vụ (isotonic, có đồng hạng) | +0.0057 [+0.0048; +0.0064] | +0.0051 [+0.0046; +0.0055] | -0.01 [-0.06; +0.06] | -0.07 [-0.10; -0.03] |
| X6_combo (thí nghiệm v6) − v5.0 + NWP phá hoà bằng điểm thô | +0.0088 [+0.0053; +0.0128] | +0.0084 [+0.0066; +0.0102] | +0.56 [+0.42; +0.76] | +0.56 [+0.46; +0.71] |

**Top 5 % theo vùng (%)** — phá hoà so với phục vụ:

| tập | mô hình | Tây Bắc (n=4652 test) | Đông Bắc (n=4608 test) | ĐB sông Hồng (n=167 test) | Bắc Trung Bộ (n=5307 test) | Nam Trung Bộ (n=7328 test) | Tây Nguyên (n=7461 test) | Đông Nam Bộ (n=1496 test) | ĐBSCL (n=819 test) |
|---|---|---|---|---|---|---|---|---|---|
| val | v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 49.0 | 24.4 | 18.9 | 28.7 | 43.6 | 42.3 | 6.1 | 17.3 |
| val | v5.0 + NWP phá hoà bằng điểm thô | 49.7 (+0.7) | 24.5 (+0.1) | 18.9 (+0.0) | 28.8 (+0.0) | 43.2 (-0.4) | 42.1 (-0.2) | 5.9 (-0.2) | 15.7 (-1.6) |
| val | X6_combo (thí nghiệm v6) | 51.6 (+2.6) | 24.9 (+0.5) | 10.8 (-8.1) | 28.9 (+0.1) | 45.2 (+1.7) | 43.3 (+1.0) | 4.0 (-2.1) | 8.7 (-8.6) |
| test | v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 46.1 | 27.3 | 17.4 | 33.3 | 45.1 | 44.1 | 10.3 | 12.5 |
| test | v5.0 + NWP phá hoà bằng điểm thô | 46.6 (+0.6) | 28.2 (+0.9) | 17.4 (+0.0) | 33.1 (-0.2) | 44.6 (-0.5) | 43.7 (-0.4) | 9.7 (-0.6) | 11.7 (-0.7) |
| test | X6_combo (thí nghiệm v6) | 48.7 (+2.6) | 27.6 (+0.3) | 7.8 (-9.6) | 32.6 (-0.6) | 47.2 (+2.1) | 45.0 (+0.9) | 7.2 (-3.1) | 7.4 (-5.0) |

**Kiểm lâm cùng diện tích (test)** — R / P (%), ô/ngày cần để bằng recall KL:

| | >=III | >=IV | V |
|---|---|---|---|
| Kiểm lâm (mô phỏng) | 53.8 / 3.5 · 750 ô | 40.2 / 4.1 · 480 ô | 28.6 / 5.0 · 279 ô |
| v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 81.9 / 5.4 · cần 267 ô | 69.5 / 7.1 · cần 155 ô | 53.6 / 9.4 · cần 91 ô |
| v5.0 + NWP phá hoà bằng điểm thô | 81.9 / 5.4 · cần 267 ô | 69.4 / 7.1 · cần 156 ô | 53.6 / 9.4 · cần 91 ô |

**D0 ở ngân sách cố định (test)**: (a) F1 · (b) R vụ dung sai · (b) P dung sai

| | K = 52 | K = 140 |
|---|---|---|
| v5.0 + NWP phục vụ (isotonic, có đồng hạng) | 19.1 · 26.9 · 64.6 | 19.7 · 48.1 · 56.7 |
| v5.0 + NWP phá hoà bằng điểm thô | 19.0 · 26.9 · 64.4 | 19.6 · 48.1 · 56.6 |

**Vụ báo chí (nhóm chính)** — trung vị phân vị 3×3 · top 5 % · top 10 %:

| tập | n | v5.0 + NWP phục vụ (isotonic, có đồng hạng) | v5.0 + NWP phá hoà bằng điểm thô | v4.2 + NWP phục vụ | v4.2 + NWP phá hoà bằng điểm thô |
|---|---|---|---|---|---|
| val | 18 | 7.1 · 6 · 11 | 6.9 · 6 · 11 | 8.2 · 6 · 9 | 8.2 · 7 · 9 |
| test | 16 | 8.7 · 5 · 9 | 8.5 · 5 · 9 | 14.4 · 4 · 6 | 14.2 · 4 · 6 |
