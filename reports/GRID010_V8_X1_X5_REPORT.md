# Lưới 0,1° — Kết quả thử X0–X5 (v8, các ý tưởng từ paper 2025–2026)

Ngày 25/12/2026. Thực hiện theo kế hoạch `reports/GRID010_V8_PAPER_METHODS_PLAN.md`. Mọi số liệu đều trên fold phát triển A (đánh giá năm 2023) và B (đánh giá năm 2024). **Không chấm trên Test 2025–26**, vì Test đã bị nhìn nhiều lần.

## 0. Tóm tắt

- **Có một kiến trúc mới thắng thật: X2, mạng đồ thị (GNN).**
  - Chi tiết kiến trúc: GINE trên đồ thị 8 ô kề của đất liền, thêm một lưới thô 4×4, có gió chiếu lên từng cạnh. Chỉ 0,26M tham số, ít hơn u1 7,5 lần; 32 giây/epoch.
  - Một mình đã có tune AP cao nhất trong mọi mạng đơn từng thử:
    - fold B: 0,5070 (3 seed), so với u1 0,4991 và M2b 0,5041;
    - fold A: 0,4384, so với u1 0,4308.
- **X5 = E9 + gnn ×3 vượt E9 ở cả 6/6 ô fold × khung giờ.** Cận dưới CI 95% đều > 0.
  - Bản ghép "stacked" (X5s): **ΔPR-AUC +0,0022 → +0,0032**, trung bình +0,0028. Tương đối là +0,5% → +0,8%.
  - Bản ghép chia đều 4 họ mạng (X5f): +0,0016 → +0,0021.
  - Cả hai **đạt quy tắc chấp nhận P2 của v7** như đã ghi trong báo cáo v7. Nhưng **không đạt bản chặt** (mọi điểm ≥ 0): zones40 giảm nhẹ trong nhiễu ở 1–2 ô, và với X5s thì PR cháy mới ở fold B −0,0003 → −0,0007, không có ý nghĩa.
- **Các ý tưởng còn lại đều trượt ở P1** (fold B, 1 seed):

  | Mã | Ý tưởng | Kết quả | ΔPR khi thêm vào E9 |
  |---|---|---|---|
  | X1 | SSM kiểu Mamba theo thời gian | Chậm gấp 7 lần u1, tune AP 0,4993, không hơn | +0,0001..+0,0002 |
  | X3 | attention theo gió/dốc (WCAB) | Mạng tự học tắt khối attention: cổng ≈ −0,03 | +0,0001..+0,0002 |
  | 1b | U-Net đa nhiệm | — | +0,0002..+0,0004 |

  **X4 (bỏ gió):** PR gần như không đổi (−0,0001 → −0,0005), nhưng PR cháy mới −0,0018 → −0,0023. Gió có ích chủ yếu cho cháy mới.
- **X0 (cách chấm):**
  - 83–85% cảnh báo của E9 có cháy thật trong vòng 1 ô.
  - E9 đạt PR 0,40–0,42 khi chấm từng ô, 0,66–0,67 khi chấm 3×3 (24h).
  - Chọn mô hình theo PR từng ô không làm lệch kết quả trên các chỉ số khác.
- **Chi phí Modal ≈ $1,63** (kế hoạch $2,2–3,1). Chưa commit gì. `shared/` và các cube lúc train không bị động tới.
- **Đề xuất:** ứng viên v8 = **X5s** (E9 + gnn ×3, stacked). Chi tiết ở mục 6.
- **Cập nhật (cùng ngày, anh đã duyệt):** đã train gnn ×3 trên F5 và dựng gói `models_x5s/`. Kết quả ở mục 8.
  - Năm tune 2026-01..07: X5s hơn E9 +0,0014..+0,0017.
  - Đoạn sau khoảng trống (47–49 ngày, chỉ tham khảo): X5s ≈ E9.
  - QA suy luận đạt: Spearman 0,992–0,995.


---

## 1. X0 — Chấm điểm theo nhiều luật khớp (CPU máy, $0)

Script `ml_pipeline/06_grid010/47_g010_eval_contract.py`. Kết quả nằm ở `data/05_multimodal_fusion/g010/g010_eval_contract_{A,B}.json`.

Bốn luật khớp "dự báo trúng":

| Luật | Ô được tính là có cháy |
|---|---|
| exact | đúng ô, đúng cửa sổ 24/48/72h (luật đang dùng) |
| tol3 | ô đó hoặc 1 trong 8 ô kề (3×3) |
| late1 | cửa sổ dài thêm 1 ngày (cháy trễ 1 ngày vẫn tính) |
| union | 3×3 và trễ 1 ngày |

### 1.1 E9 theo từng luật

| Fold, cửa sổ | PR exact | PR tol3 | PR late1 | PR union | PR cháy mới | zones40 |
|---|---|---|---|---|---|---|
| A 24h | 0,423 | 0,660 | 0,512 | 0,745 | 0,130 | 0,555 |
| A 48h | 0,522 | 0,750 | 0,568 | 0,792 | 0,228 | 0,506 |
| A 72h | 0,575 | 0,795 | 0,603 | 0,821 | 0,298 | 0,471 |
| B 24h | 0,398 | 0,667 | 0,498 | 0,757 | 0,102 | 0,570 |
| B 48h | 0,505 | 0,762 | 0,562 | 0,807 | 0,197 | 0,531 |
| B 72h | 0,567 | 0,810 | 0,605 | 0,835 | 0,270 | 0,500 |

Ở ngưỡng cảnh báo hiện tại, 24h:

| | Fold A | Fold B |
|---|---|---|
| Precision exact | 0,37 | 0,38 |
| Precision tol3 (cảnh báo có cháy ngay ô đó hoặc ô kề) | **0,83** | **0,85** |
| Recall exact | 0,52 | 0,47 |
| Recall tol3 | 0,69 | 0,65 |

**Ý nghĩa:**

- Khoảng 83–85% cảnh báo của E9 có cháy thật trong vòng 1 ô (≈ 11 km).
- Phần lớn "báo nhầm" là **trượt 1 ô**, không phải báo bừa.
- Đây đúng là hiện tượng WILDFIRE-FM mô tả: điểm số khớp chính xác thấp hơn nhiều so với điểm cho phép dung sai.

### 1.2 Lợi thế E9 so với v5U lớn hơn khi cho dung sai

| ΔPR E9 − v5U [CI 95%] | exact | tol3 | union | cháy mới |
|---|---|---|---|---|
| A 24h | +0,0031 [0,0008; 0,0051] | +0,0105 [0,0085; 0,0125] | +0,0147 [0,0129; 0,0164] | +0,0054 [0,0016; 0,0088] |
| B 24h | +0,0019 [0,0003; 0,0032] | +0,0101 [0,0086; 0,0117] | +0,0138 [0,0125; 0,0152] | +0,0000 [−0,0037; 0,0035] |
| B 72h | +0,0041 [0,0032; 0,0052] | +0,0124 [0,0113; 0,0137] | +0,0103 [0,0093; 0,0114] | +0,0085 [0,0044; 0,0123] |

Tổ hợp 9 U-Net của E9 chủ yếu giúp **đặt cảnh báo đúng chỗ hơn** (đúng ô hoặc ô bên cạnh). Luật exact đánh giá thấp phần lợi này.

### 1.3 Diện tích cảnh báo và hiệu chuẩn

- **Tỉ lệ diện tích** (số ô cảnh báo / số ô có cháy) của E9 là 1,13–1,39. Nghĩa là không "báo tràn" như các U-Net trong WildfireSpreadBench (gấp 4–5 lần).
- Tỉ lệ này lệch theo mùa và vùng (24h):

| | Fold A | Fold B |
|---|---|---|
| Tháng 2–4 (mùa khô) | 1,56–1,75 | 1,43–1,66 |
| Tháng 7 và tháng 10 | 0,53 / 0,61 | 0,33 / 0,56 |
| Tây Bắc | 1,70 | 1,68 |
| Tây Nguyên | 1,66 | 1,58 |
| Đông Nam Bộ | 0,16 | 0,10 |
| ĐB sông Hồng | 0,14 | 0,08 |

  Mùa khô và vùng núi bị báo dư. Đông Nam Bộ, ĐBSH và mùa mưa bị báo thiếu: đây là các đám cháy rải rác, chủ yếu ở rừng trồng và nông nghiệp.
- **Hiệu chuẩn tốt:**
  - ECE 0,0015–0,0038; xác suất trung bình ≈ tỉ lệ cháy thật (ví dụ A 24h: 0,038 so với 0,037).
  - Brier skill score 0,23–0,34.
  - Bảng độ tin cậy: ở mức p 0,7–1 thì tỉ lệ cháy thật là 0,76–0,81.

### 1.4 Cách chọn mô hình có đáng tin không?

So 17 ứng viên (fold A) và 30 ứng viên (fold B):

- **Chọn theo PR exact vẫn ổn.** Mô hình được chọn (E9, hoặc unet×3+m1s×3 gần như ngang) cũng là mô hình tốt nhất, hoặc chỉ kém ≤ 0,001, ở PR tol3 / late1 / union, PR cháy mới, Brier, log-loss và BSS.
- **Chỉ có 2 nhóm chỉ số "lệch" khỏi PR exact:**
  - F1 tol3 / F1 union: mô hình tốt nhất hơn E9 0,004–0,014. Kendall τ so với PR exact là âm (−0,4 → 0). Các chỉ số này thưởng cho việc **báo rộng hơn** (tỉ lệ diện tích cao), không phải xếp hạng tốt hơn. Nếu cần vận hành theo dung sai thì nên chỉnh ngưỡng riêng, không cần đổi mô hình.
  - zones40: tốt nhất hơn E9 0,002–0,008, thường là unet:tol.
- **Tune AP dự đoán được thứ hạng của eval PR ở mức vừa phải.** Kendall τ giữa các net đơn là 0,48–0,70 (fold A) và 0,56–0,59 (fold B). Với PR cháy mới thì yếu: τ = 0,08–0,43. Vì vậy chênh tune AP dưới 0,002 giữa hai net đơn chưa nói được gì.

**Kết luận X0:** không cần đổi tiêu chí chọn mô hình. Báo cáo sau này nên ghi thêm PR tol3 và precision tol3, vì chúng phản ánh đúng hơn chất lượng cảnh báo thực tế.

---

## 2. P1 — Sàng lọc X1–X4 và 1b (Modal T4, fold B, seed 1)

Script `ml_pipeline/06_grid010/48_g010_v8_zoo_modal.py`. Đây là bản sao của script 33, vì E9 phụ thuộc vào script 33 nên giữ nguyên bản gốc. Các phần đầu vào, fold, dự báo thời tiết mô phỏng, nhãn và dừng sớm đều giữ y như u1. Đánh giá bằng `49_g010_v8_eval.py`, chạy trên CPU máy. Mỗi mạng được thử theo 2 cách:

- **L2+net:** thay u1 bằng mạng mới trong công thức v5U. So với u1 seed 1, để so 1 seed với 1 seed.
- **E9+net:** thêm mạng mới thành họ thứ 4 trong trung bình U-Net của E9. Gate P1 là ≥ +0,001 so với E9.

### 2.1 Các mạng đã thử

| Mã | Lấy ý từ | Cấu trúc | Tham số | Giây/epoch | Tune AP (B) |
|---|---|---|---|---|---|
| u1 (mốc) | — | U-Net 3 tầng | 1,95M | 19 | 0,5000 |
| **X1 m2c** | LinU-Mamba | u1 + bộ mã hoá SSM chéo (2 lớp, có cổng, thang thời gian 1–60 ngày) chạy trên 30 ngày của từng ô | 1,97M | **133** | 0,4993 |
| X1 m2c:L60 | — | như trên nhưng 60 ngày | — | ≈ 270 (ước tính) | dừng sớm |
| **X2 gnn** | FireGraphNet, FireCastNet | GINE trên đồ thị 8 ô kề của đất liền: 2 lớp mịn → lưới thô 4×4 (2 lớp) → 2 lớp mịn. Cạnh mang hướng, chiều dài, chênh độ cao, chênh độ che phủ cây, cờ ven biển và **gió chiếu lên cạnh** | **0,26M** | 32 | **0,5061** |
| X3 wcab | 2609.17763 | u1 + window attention 7×7 ở 1/2 độ phân giải, cộng độ lệch theo gió (λ) và theo dốc Sobel (γ). λ, γ và cổng residual đều khởi tạo bằng 0 | 2,08M | 31 | 0,4993 |
| X4 unet:nowind | kiểm tra | u1 bỏ 6 kênh gió quan trắc và gió dự báo | 1,95M | 21 | 0,4983 |
| 1b mt | đa nhiệm | u1 + 9 đầu ra phụ: FRP ≥ 5 MW, cả 2 vệ tinh cùng thấy, số điểm cháy (Poisson) | 1,95M | 22 | 0,4989 |

### 2.2 Kết quả trên năm đánh giá 2024 (fold B)

| Mã | ΔPR E9+net so với E9 (24 / 48 / 72h) | Δ cháy mới (E9+net) | ΔPR L2+net so với u1 s1 (24h) | Kết luận |
|---|---|---|---|---|
| **gnn** | **+0,0017 / +0,0019 / +0,0017**, CI dưới ≥ +0,0012 | +0,0001 / +0,0008 / +0,0003 | **+0,0029** [0,0012; 0,0046] | **Qua → P2** |
| m2c | +0,0001 / +0,0002 / +0,0002 | −0,0004..−0,0006 | −0,0018 | Trượt |
| wcab | +0,0002 / +0,0002 / +0,0001 | +0,0009..+0,0015 | −0,0002 | Trượt |
| unet:nowind | +0,0004 / +0,0003 / +0,0003 | +0,0005..+0,0010 | −0,0001 | (kiểm tra) |
| mt | +0,0002 / +0,0004 / +0,0004 | +0,0007..+0,0014 | −0,0010 | Trượt |

**Ghi chú từng mạng:**

- **X1 (SSM):**
  - Lần chạy đầu mất 254 giây/epoch, do vòng lặp Python theo ngày.
  - Em viết lại thành tích chập nhân quả: một phép nhân ma trận L×L, kết quả trùng vòng lặp với sai số 5e-6. Rồi chạy fp16 với d=32. Vẫn mất 133 giây/epoch, bộ nhớ đỉnh chỉ 4,3 GB.
  - Như M2b (204 giây/epoch), bộ mã hoá chạy trên 22 nghìn chuỗi (8 ngày × 2.793 ô) mỗi batch, nên chậm sẵn trên T4.
  - Tune AP không hơn u1. Trượt cả 2 gate (≥ 0,504 và ≤ 2× thời gian của u1).
  - Bản 60 ngày bị dừng ngay sau khi bản 30 ngày cho thấy tốc độ, để khỏi tốn ≈ $0,8.
- **X3 (WCAB):**
  - Mạng học được λ = −0,26 → +0,09, nghĩa là attention nghiêng về phía ô ở đầu gió. γ = 0,02 → 0,28.
  - **Cổng residual chỉ ≈ −0,03**, tức mạng tự học cách gần như tắt khối attention.
  - Khớp với paper: trên nền U-Net, WCAB/SCAB cũng không đổi gì (0,346 → 0,346).
- **X4 (bỏ gió):**
  - So với u1: PR −0,0001 / −0,0005 / −0,0005, trong nhiễu.
  - Nhưng PR cháy mới −0,0018 / −0,0023 / −0,0023, và zones40 24h −0,0067.
  - Gió đóng góp ít cho việc xếp hạng chung, nhưng có ích cho cháy mới. Theo kế hoạch, điều này làm yếu lý do thử X3. Anh vẫn muốn thử X3, và kết quả xác nhận nó không giúp.
- **1b (đa nhiệm):** các mục tiêu phụ không làm mạng chính tốt hơn. Chỉ số khi đứng riêng thấp hơn u1 0,001.

---

## 3. P2 — gnn × 3 seed trên fold A và B

Có 5 lượt mới: seed 2 và 3 trên fold B, seed 1–3 trên fold A. Mỗi lượt khoảng 9–12 phút.

| Tune AP | Seed 1 | Seed 2 | Seed 3 | Trung bình | u1 ×3 (v7) |
|---|---|---|---|---|---|
| Fold A (tune 2022) | 0,4411 | 0,4358 | 0,4384 | **0,4384** | 0,4308 |
| Fold B (tune 2023) | 0,5061 | 0,5068 | 0,5082 | **0,5070** | 0,4991 |

Mạng **đứng riêng**, không có LightGBM (eval PR, gnn ×3 so với u1 seed 1):

| | 24h | 48h | 72h | PR cháy mới 24h |
|---|---|---|---|---|
| Fold A | 0,4254 vs 0,4134 | 0,5232 vs 0,5093 | 0,5755 vs 0,5613 | 0,1312 vs 0,1185 |
| Fold B | 0,4001 vs 0,3928 | 0,5062 vs 0,4986 | 0,5677 vs 0,5607 | 0,0984 vs 0,1007 |

Trừ cháy mới ở fold B, gnn ×3 đứng riêng đã ngang hoặc hơn cả E9, dù E9 gồm 6 LightGBM và 9 U-Net. **Ý nghĩa:** khi coi mỗi ô là một nút có láng giềng có hướng, mạng nắm được quan hệ "lửa ô bên cạnh + gió thổi về phía mình" tốt hơn conv 3×3. Đây đúng là chỗ yếu lớn nhất của E9: 74% báo giả của E9 là ô kề của đám cháy, và ở v5U 36% ca sót có cảnh báo ngay ô kề.

---

## 4. X5 — Tổ hợp E9 + gnn

Đánh giá trên các hàng tham chiếu của LightGBM, cả 2 fold × 3 khung giờ. Bootstrap ghép cặp theo ngày, 200 lần.

| Ứng viên | Cách ghép |
|---|---|
| E9 (mốc) | L2 + trung bình 9 U-Net (3 họ × 3 seed), hồi quy logistic trên năm tune. E9 dựng lại ở đây trùng tuyệt đối với E9 đã lưu. |
| **X5f** | L2 + trung bình 4 họ: u1, u1:tol, m1s, gnn. Vì họ nào cũng 3 seed nên chia đều theo họ hay theo mạng là một (X5f ≡ X5n). |
| **X5s** | stacked: L2, U9 và gnn ×3 là 3 cột logit riêng, trọng số học trên năm tune |
| L2+gnn | gnn ×3 thay hẳn 9 U-Net |

### 4.1 ΔPR-AUC so với E9 [CI 95%]

| Fold, khung | E9 | X5f | X5s | L2+gnn |
|---|---|---|---|---|
| A 24h | 0,4232 | +0,0017 [0,0012; 0,0022] | **+0,0028** [0,0018; 0,0039] | +0,0026 [0,0004; 0,0050] |
| A 48h | 0,5216 | +0,0021 [0,0015; 0,0027] | **+0,0032** [0,0020; 0,0044] | +0,0021 [−0,0002; 0,0040] |
| A 72h | 0,5750 | +0,0019 [0,0013; 0,0024] | **+0,0028** [0,0017; 0,0037] | +0,0010 [−0,0007; 0,0027] |
| B 24h | 0,3982 | +0,0018 [0,0013; 0,0023] | **+0,0029** [0,0020; 0,0038] | +0,0022 [0,0005; 0,0037] |
| B 48h | 0,5045 | +0,0018 [0,0014; 0,0023] | **+0,0029** [0,0021; 0,0037] | +0,0019 [0,0004; 0,0033] |
| B 72h | 0,5673 | +0,0016 [0,0012; 0,0019] | **+0,0022** [0,0016; 0,0028] | +0,0006 [−0,0009; 0,0018] |

### 4.2 Cháy mới và zones40 so với E9

| Fold, khung | X5f Δ cháy mới | X5f Δ zones40 | X5s Δ cháy mới | X5s Δ zones40 | L2+gnn Δ cháy mới |
|---|---|---|---|---|---|
| A 24h | +0,0017 ✓ | +0,0054 ✓ | +0,0025 ✓ | +0,0069 ✓ | +0,0012 |
| A 48h | +0,0032 ✓ | −0,0014 | +0,0047 ✓ | +0,0016 | +0,0024 |
| A 72h | +0,0025 ✓ | +0,0007 | +0,0037 ✓ | +0,0006 | +0,0015 |
| B 24h | +0,0001 | 0,0000 | −0,0003 | +0,0021 | −0,0032 ✗ |
| B 48h | +0,0005 | +0,0019 | −0,0003 | +0,0013 | −0,0052 ✗ |
| B 72h | +0,0003 | −0,0004 | −0,0007 | −0,0015 | −0,0081 ✗ |

✓ = CI nằm hẳn trên 0, ✗ = nằm hẳn dưới 0. Các ô không đánh dấu nằm trong nhiễu; CI của zones40 rộng khoảng ±0,004.

### 4.3 Theo quy tắc chấp nhận

| Ứng viên | ΔPR TB | Δ cháy mới TB | Δ zones40 TB | Quy tắc P2 của v7 | Bản chặt |
|---|---|---|---|---|---|
| X5f | +0,0018 | +0,0014 | +0,0010 | **Đạt**: CI dưới > 0 ở cả 2 fold × 3/3 khung; không giảm có ý nghĩa | Không đạt: zones40 −0,0014 ở A 48h, −0,0004 ở B 72h |
| **X5s** | **+0,0028** | +0,0016 | +0,0018 | **Đạt** | Không đạt: cháy mới fold B −0,0003..−0,0007; zones40 −0,0015 ở B 72h |
| L2+gnn | +0,0017 | −0,0019 | −0,0006 | Không đạt: cháy mới fold B giảm có ý nghĩa | — |

- Quy tắc P2 của v7: "ΔPR có CI dưới > 0 trên cả 2 fold ở ≥ 2/3 khung giờ; cháy mới và zones40 không giảm có ý nghĩa".
- Bản chặt: thêm điều kiện mọi điểm ước lượng cháy mới / zones40 ≥ 0. E9 hồi v7 đạt cả bản chặt.

### 4.4 Trọng số và hành vi cảnh báo

- **Trọng số trong X5s** (logit): L2 ≈ −0,04 → +0,05, U9 ≈ 0,48 → 0,55, gnn ≈ 0,44 → 0,51.
  - **LightGBM gần như không còn đóng góp.** Phần U-Net và GNN chia đôi.
  - Trong E9, L2 còn trọng số 0,05–0,14.
- **Diện tích cảnh báo** ở ngưỡng F1 hằng năm:
  - Diện tích của X5s gần với E9: tỉ lệ 1,17–1,38, so với 1,13–1,39.
  - Ở 48/72h fold B, X5s báo nhiều hơn E9 2–6% ô/ngày (221 so với 216, 286 so với 271), đổi lại recall cao hơn (0,554 so với 0,546; 0,586 so với 0,568).
- **PR khi chấm 3×3 (tol3)** cũng tăng: ví dụ B 24h là 0,6694 so với 0,6665.

---

## 5. Chi phí và sự cố

| Hạng mục | Modal (ước tính theo thời gian chạy) |
|---|---|
| P1: 4 mạng (gnn, wcab, nowind, mt) | ≈ $0,35 |
| X1 m2c: 3 lần chạy (vòng lặp → song song fp32 → fp16) + 2 lượt L60 bị dừng | ≈ $0,55 |
| P2: gnn × 5 lượt | ≈ $0,65 |
| Lưu trữ, mạng, tải dữ liệu lên | ≈ $0,08 |
| **Tổng (billing report hôm nay)** | **$1,63** |

Cả X0, P1, P2 và X5 đều được đánh giá trên CPU máy, mỗi lượt 4–11 phút.

**Sự cố đã xử lý:**

- **Upload sai chỗ:** Git Bash tự đổi đường dẫn `/unet_v5/` thành `C:/Program Files/Git/unet_v5`. Em đã chuyển file về đúng chỗ, đối chiếu kích thước từng file, rồi xoá bản sai.
- **Dừng riêng một lượt trong nhóm chạy song song:** `modal container stop` sẽ chạy lại lượt đó trên container mới. Để dừng riêng 2 lượt m2c chậm, em tạm cất `meta.json` khỏi volume cho chúng lỗi ngay khi khởi động lại, rồi trả file về (kích thước khớp bản gốc). 4 lượt khác không bị ảnh hưởng.
- Script 48 nay ghi kết quả ngay khi từng lượt xong, không chờ theo thứ tự.

---

## 6. Kết luận và đề xuất

1. **Ứng viên v8: X5s** = E9 + gnn ×3, ghép stacked (3 cột logit).
   - So với E9: PR-AUC +0,0022 → +0,0032 ở cả 6 ô, cận dưới CI ≥ +0,0016.
   - Cháy mới fold A +0,0025 → +0,0047 (có ý nghĩa); fold B −0,0003 → −0,0007 (trong nhiễu).
   - Đạt quy tắc P2 như đã ghi. Mức tăng tương đương bước v5U → E9 (+0,002 → +0,005).
   - **Phương án an toàn hơn cho cháy mới: X5f.** PR +0,0016 → +0,0021, cháy mới ≥ 0 ở cả 6 ô.
2. **Lưu ý chọn lọc:** đã so 4 cách ghép (X5f / X5n / X5s / L2+gnn) trên chính 2 năm đánh giá. Chênh giữa X5s và X5f (+0,001) không lớn hơn nhiều so với độ lệch do chọn. Test 2025–26 đã bị nhìn 2 lần, nên **không dùng để chọn**. Mốc sạch là chạy bóng từ 2027-01.
3. **Không làm tiếp** X1 (SSM theo thời gian), X3 (WCAB) và 1b (đa nhiệm). M2b vẫn là phương án dự phòng, nhưng hướng mã hoá chuỗi theo từng ô đều chậm và không hơn.
4. **Bước tiếp:**
   - (a) Train gnn ×3 trên F5: **đã xong** (mục 8).
   - (b) Dựng và đóng gói X5s: **đã xong**, gói `models_x5s/` (mục 8). `models_e9/` giữ nguyên.
   - (c) Chỉ cập nhật `shared/` ở giai đoạn cuối, như anh đã dặn. Chưa làm.
   - **Gợi ý thêm** (chưa nằm trong kế hoạch): gnn đạt tune AP tốt nhất ở epoch 15–20, muộn hơn u1 (epoch 6). Có thể nó còn hưởng lợi từ lưới thô sâu hơn hoặc nhiều epoch hơn. Một lượt thử d=128 hoặc 3 tầng lưới tốn khoảng $0,15/lượt.
5. **Trần do nhãn không đổi:** PR 0,6 ở 24h khi chấm từng ô vẫn ngoài tầm. Nếu chấm 3×3 thì đã ≈ 0,67.

---

## 7. File

| File | Nội dung |
|---|---|
| `ml_pipeline/06_grid010/47_g010_eval_contract.py` | X0: 4 luật khớp, hiệu chuẩn, diện tích, độ lệch khi chọn mô hình |
| `ml_pipeline/06_grid010/48_g010_v8_zoo_modal.py` | X1 m2c, X2 gnn, X3 wcab, X4 `:nowind`, 1b mt (Modal T4) |
| `ml_pipeline/06_grid010/49_g010_v8_eval.py` | Đánh giá P1/X5 và `--summary` (quy tắc chấp nhận) |
| `data/05_multimodal_fusion/g010/runs_v8/` | 12 lượt chạy (.pkl dự báo, .pt trọng số) và log |
| `data/v5/unet/aux_targets_v8.npz` | Nhãn phụ cho 1b (FRP ≥ 5, cả 2 vệ tinh) |
| `data/05_multimodal_fusion/g010/g010_eval_contract_{A,B}.json` | Kết quả X0 |
| `data/05_multimodal_fusion/g010/g010_v8_eval_B_p1.json` | Kết quả P1 (fold B, 1 seed) |
| `data/05_multimodal_fusion/g010/g010_v8_eval_{A,B}.json`, `g010_v8_eval_summary.json` | Kết quả X5 và quy tắc chấp nhận |

---

## 8. F5 + đóng gói X5s (cập nhật 25/12/2026, anh đã duyệt)

### 8.1 Train gnn ×3 trên F5 (Modal T4, ≈ $0,41)

Train 2012-03..2025-12, tune 2026-01..07. Fold, code và dữ liệu giống hệt lúc train E9 trên F5.

| | Seed 1 | Seed 2 | Seed 3 | Tham chiếu: các net của E9 trên F5 |
|---|---|---|---|---|
| Tune AP | 0,4728 | 0,4738 | 0,4724 | 0,4666–0,4712 (u1 0,4683) |
| Số epoch / thời gian | 18 / 644 s | 21 / 750 s | 17 / 622 s | — |

### 8.2 Ghép X5s

Script `ml_pipeline/06_grid010/50_g010_x5s_package.py`, CPU máy, khoảng 10 giây.

- **Fold A/B:** dựng lại X5s trùng tuyệt đối với script 49, cả trọng số lẫn PR (ví dụ A 24h 0,4260; B 24h 0,4011).
- **Trọng số F5:**

| Khung | LightGBM (a) | U9 (b) | GNN (g) | Hằng số (c) |
|---|---|---|---|---|
| 24h | 0,017 | 0,530 | 0,492 | −0,071 |
| 48h | 0,048 | 0,495 | 0,473 | −0,183 |
| 72h | 0,068 | 0,498 | 0,449 | −0,226 |

  Giống fold A/B: U-Net và GNN chia đôi, LightGBM gần bằng 0.

**PR-AUC (nhãn LU):**

| Giai đoạn | Khung | X5s | E9 | v5U | U9 riêng | GNN ×3 riêng |
|---|---|---|---|---|---|---|
| Tune 2026-01..07 (trọng số fit trên đây) | 24h | **0,3847** | 0,3830 | 0,3786 | 0,3828 | 0,3831 |
| | 48h | **0,4939** | 0,4923 | 0,4882 | 0,4918 | 0,4915 |
| | 72h | **0,5549** | 0,5535 | 0,5490 | 0,5526 | 0,5521 |
| Sau khoảng trống 2026-10-23..12-10 (47–49 ngày, chỉ tham khảo) | 24h | 0,2599 | 0,2600 | 0,2585 | 0,2607 | 0,2555 |
| | 48h | 0,3351 | 0,3357 | 0,3333 | 0,3363 | 0,3295 |
| | 72h | 0,3669 | 0,3672 | 0,3631 | 0,3685 | 0,3608 |

- **Đoạn sau khoảng trống, X5s − E9:** 24h −0,0001 [−0,0033; +0,0032], 48h −0,0006 [−0,0039; +0,0031], 72h −0,0003 [−0,0027; +0,0024]. Tức là **hoà**.
  - Ở đoạn này, GNN đứng riêng kém U9 khoảng 0,005–0,008.
  - Đoạn này chỉ có 7 tuần, lại rơi vào lúc S-NPP ngừng (02/11). Từ 03/11 nhãn chỉ còn 1 vệ tinh, khác hẳn lúc train.
  - Vì vậy không đủ để kết luận X5s kém hay hơn. Nhưng đây là dấu hiệu nên theo dõi khi chạy bóng từ 2027-01.
- **Cảnh báo ở đoạn sau khoảng trống (24h):** X5s báo ít hơn E9 (34,2 so với 38,4 ô/ngày ở ngưỡng F1). Precision cao hơn (0,342 so với 0,322), recall thấp hơn (0,268 so với 0,284).

### 8.3 Gói `models_x5s/` (99 MB)

- **Lấy nguyên từ `models_e9/`:** 6 LightGBM, 9 U-Net, `e9_nets.py`.
- **Thêm:**
  - 3 file `gnn*_F5.pt`, có kèm chuẩn hoá F5 của u1 (cùng code đầu vào, cùng ngày train);
  - `x5s_nets.py`, định nghĩa GNN để chạy trên CPU;
  - `manifest.json`, gồm blend 3 cột, isotonic, ngưỡng F1 và ngưỡng theo FP của v5.
- **Kiểm tra khi đóng gói:**
  - Đồ thị (14 buffer: cạnh, đặc trưng cạnh tĩnh, lưới thô) dựng lại từ raster và bảng tĩnh trùng tuyệt đối với bản lúc train.
  - State nạp được ở chế độ strict.
- **Suy luận:** `ml_pipeline/06_grid010/x5s_infer.py` (lớp `X5S`, kế thừa E9). Đầu ra có thêm cột `p_gnn` và `p_x5s`.
- **QA** (`--qa`): hindcast 10 ngày 2026-10-23..11-01 so với bản F5 đã lưu. Phần chênh là do hindcast dùng thời tiết thật, còn bản lưu dùng dự báo mô phỏng; QA của E9 cũng ra mức này (0,993–0,995).

  | Spearman | 24h | 48h | 72h |
  |---|---|---|---|
  | Blend | 0,9946 | 0,9931 | 0,9921 |
  | U9 (trùng QA của E9) | 0,9947 | 0,9935 | 0,9921 |
  | GNN | 0,9931 | 0,9910 | 0,9901 |

- `models_e9/` và `shared/` không bị động tới.
- **Chi phí Modal cả ngày cho đợt v8:** $2,04, gồm X1–X5 $1,63 và F5 $0,41.

| File mới | Nội dung |
|---|---|
| `ml_pipeline/06_grid010/50_g010_x5s_package.py` | Ghép X5s cho A/B/F5, đóng gói F5 |
| `ml_pipeline/06_grid010/x5s_nets.py` | GNN cho CPU (copy nguyên từ script 48) + dựng lại đồ thị |
| `ml_pipeline/06_grid010/x5s_infer.py` | Suy luận X5s cho 1 ngày, `--qa` |
| `data/05_multimodal_fusion/g010/models_x5s/` | Gói F5 |
| `runs_v4screen*/A_new+blendX5s_{h}.pkl`, `g010_x5s_blend_weights.json`, `g010_x5s_package_report.json`, `g010_x5s_infer_qa.json` | Kết quả |

## 9. Chỉ số train và Test của X5s (cập nhật 25/12/2026)

Script `ml_pipeline/06_grid010/51_g010_x5s_train_test_eval.py` (CPU máy, ~30 phút), kết quả `data/05_multimodal_fusion/g010/g010_x5s_train_test_eval.json`. Modal cho phần này ≈ $0,53 (gnn ×3 fold T $0,41 + chấm 12 mạng F5 trên giai đoạn train $0,12).

**Cách chấm**

- **Train (in-sample):** gói F5 (`models_x5s`, `models_e9`: blend, isotonic, ngưỡng F1 lấy nguyên từ manifest) chấm lại trên chính giai đoạn train 2012-03..2025-12, lấy 1/2 số ngày × toàn bộ 2.793 ô (~6,9 triệu dòng/khung).
  - LightGBM: dựng lại đặc trưng bằng code copy từ script 15; kiểm tra tái tạo đúng dự đoán F5 đã lưu (sai lệch 3e-8).
  - Mạng: script 48 thêm chế độ `--predict-train` (nạp trọng số F5, chỉ dự đoán).
  - Số in-sample thường lạc quan. U-2018 chỉ fit từ 2018-04, nên 2012..2018-03 là ngoài mẫu với nửa đó của L2.
- **Test 2025-01-01..2026-12-10:** fold T (train ..2023, tune 2024), đúng công thức script 40. Cần train thêm gnn ×3 trên fold T (tune AP 0,4898 / 0,4895 / 0,4904).
  - E9 dựng lại ở đây trùng tuyệt đối với script 40.
  - Test đã xem lần thứ 3: chỉ để báo cáo, không dùng để chọn mô hình.

**Bảng chính** — PR-AUC, precision, recall, số ô báo/ngày; ngưỡng F1 sau isotonic, nhãn LU:

| Tập | Khung | X5s PR-AUC | X5s P | X5s R | X5s báo/ngày | E9 PR-AUC | E9 P | E9 R | E9 báo/ngày |
|---|---|---|---|---|---|---|---|---|---|
| **Train** 2012-03..2025-12 (in-sample) | 24h | 0,4295 | 0,396 | 0,501 | 110 | 0,4289 | 0,396 | 0,501 | 110 |
| | 48h | 0,5339 | 0,494 | 0,532 | 161 | 0,5345 | 0,495 | 0,533 | 161 |
| | 72h | 0,5898 | 0,524 | 0,581 | 225 | 0,5909 | 0,533 | 0,572 | 218 |
| **Test** 2025-01..2026-12 (fold T) | 24h | **0,3611** | 0,369 | 0,416 | 98 | 0,3585 | 0,377 | 0,399 | 92 |
| | 48h | **0,4600** | 0,428 | 0,497 | 178 | 0,4580 | 0,427 | 0,496 | 178 |
| | 72h | **0,5176** | 0,458 | 0,556 | 256 | 0,5162 | 0,458 | 0,552 | 254 |

**X5s − E9 trên Test (PR-AUC, CI 95% bootstrap theo ngày, 200 lần):**

| Khung | 2025 | 2026 | 2025–26 | Gộp 2023–2026 (mỗi năm ngoài mẫu) |
|---|---|---|---|---|
| 24h | +0,0029 [+0,0017; +0,0043] | +0,0022 [+0,0014; +0,0031] | +0,0026 [+0,0020; +0,0034] | +0,0030 [+0,0024; +0,0037] |
| 48h | +0,0026 [+0,0016; +0,0037] | +0,0015 [+0,0007; +0,0024] | +0,0020 [+0,0013; +0,0026] | +0,0028 [+0,0023; +0,0035] |
| 72h | +0,0016 [+0,0008; +0,0025] | +0,0013 [+0,0007; +0,0021] | +0,0014 [+0,0008; +0,0020] | +0,0021 [+0,0016; +0,0026] |

PR-AUC trên ô sạch (cháy mới), Test 2025–26: X5s 0,1086 / 0,1999 / 0,2690 so với E9 0,1064 / 0,1977 / 0,2664.

**Tham khảo — tune F5 2026-01..07 và đoạn sau khoảng trống:**

| Giai đoạn | Khung | X5s PR / P / R | E9 PR / P / R |
|---|---|---|---|
| Tune 2026-01..07 (blend + ngưỡng fit ở đây) | 24h | 0,3847 / 0,353 / 0,484 | 0,3830 / 0,353 / 0,484 |
| | 48h | 0,4939 / 0,441 / 0,537 | 0,4923 / 0,440 / 0,536 |
| | 72h | 0,5549 / 0,470 / 0,600 | 0,5535 / 0,476 / 0,591 |
| Sau khoảng trống 2026-10-23..12-10 | 24h | 0,2599 / 0,342 / 0,268 | 0,2600 / 0,322 / 0,284 |
| | 48h | 0,3351 / 0,418 / 0,294 | 0,3357 / 0,406 / 0,317 |
| | 72h | 0,3669 / 0,433 / 0,345 | 0,3672 / 0,426 / 0,353 |

**Đọc kết quả**

- **Train chỉ cao hơn Test vừa phải** (24h: 0,43 so với 0,36–0,39). Mô hình không học thuộc giai đoạn train. Có lẽ là nhờ dừng sớm theo tune và dự báo thời tiết mô phỏng có nhiễu.
  - PR-AUC in-sample theo năm dao động 0,35–0,49 (24h). Năm 2017, 2022, 2025 thấp, nên phần lớn chênh lệch là do năm khó hay dễ.
- **Trên train, X5s ≈ E9** (24h +0,0006; 48h −0,0006; 72h −0,0011). GNN tự đứng khớp train kém hơn U9 (0,426 so với 0,429 ở 24h), nhưng lại thắng ngoài mẫu.
  - Phần lợi của X5s nằm ở khả năng tổng quát chứ không phải do khớp train tốt hơn.
- **Trên Test, X5s hơn E9 có ý nghĩa ở cả 3 khung, cả 2025 lẫn 2026** (CI dưới > 0 ở mọi ô của bảng). Ở 2025–26, recall cao hơn 0,1–1,6 điểm, precision gần như bằng.
  - Riêng 24h: X5s báo nhiều hơn khoảng 6 ô/ngày, precision thấp hơn 0,8 điểm.
- **Đoạn sau khoảng trống vẫn hoà.** Đây là đoạn duy nhất X5s không hơn E9; theo dõi tiếp khi chạy bóng.

## 10. X5f trên F5 và so sánh E9 / X5s / X5f (cập nhật 25/12/2026)

**Đã làm** (toàn bộ trên CPU máy, $0 Modal):

- **Ghép và đóng gói X5f:** script `ml_pipeline/06_grid010/52_g010_x5f_package.py`.
  - X5f = blend(L2, trung bình 12 mạng) = blend(L2, 0,75·U9 + 0,25·G3), logistic trên tune.
  - Ghép lại trên A/B trùng tuyệt đối với script 49.
  - Trọng số F5: 24h a = 0,030, b = 1,016, c = −0,057; 48h 0,063 / 0,957 / −0,187; 72h 0,087 / 0,928 / −0,223.
  - Gói `models_x5f/` = `models_x5s/` (cùng 12 mạng + 6 LightGBM) + manifest X5f.
- **Suy luận:** lớp `X5F` trong `x5s_infer.py` (`--x5f`).
  - QA hindcast Spearman 0,9949 / 0,9936 / 0,9925, ngang X5s.
  - Phần U9/GNN trùng QA cũ, nên chỗ sửa không đổi X5s.
- **Chấm điểm:** script 51 thêm X5f; dòng train được cache ở `runs_v8/train_pred/train_rows_{h}_s2.npz`.
  - Số E9/X5s chấm lại trùng mục 9.
  - Test của X5f dùng fold T (logistic trên 2024).
- Chữ **đậm** = giá trị cao nhất trong 3 mô hình ở hàng đó (bằng nhau thì đậm cả hai).

**PR-AUC**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| **Train** 2012-03..2025-12 (in-sample) | 24h | 0,4289 | 0,4295 | **0,4296** |
|  | 48h | 0,5345 | 0,5339 | **0,5347** |
|  | 72h | **0,5909** | 0,5898 | 0,5908 |
| Tune F5 2026-01..07 | 24h | 0,3830 | **0,3847** | 0,3842 |
|  | 48h | 0,4923 | **0,4939** | 0,4935 |
|  | 72h | 0,5535 | **0,5549** | 0,5545 |
| Sau khoảng trống 2026-10-23..12-10 | 24h | 0,2600 | 0,2599 | **0,2606** |
|  | 48h | 0,3357 | 0,3351 | **0,3361** |
|  | 72h | 0,3672 | 0,3669 | **0,3678** |
| **Test** 2025-01..2026-12-10 | 24h | 0,3585 | **0,3611** | 0,3602 |
|  | 48h | 0,4580 | **0,4600** | 0,4595 |
|  | 72h | 0,5162 | **0,5176** | 0,5174 |

**Precision**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| **Train** 2012-03..2025-12 (in-sample) | 24h | 0,396 | 0,396 | **0,397** |
|  | 48h | **0,495** | 0,494 | 0,494 |
|  | 72h | 0,533 | 0,524 | **0,547** |
| Tune F5 2026-01..07 | 24h | 0,353 | 0,353 | **0,354** |
|  | 48h | 0,440 | **0,441** | 0,440 |
|  | 72h | 0,476 | 0,470 | **0,490** |
| Sau khoảng trống 2026-10-23..12-10 | 24h | 0,322 | **0,342** | 0,333 |
|  | 48h | 0,406 | **0,418** | 0,412 |
|  | 72h | 0,426 | 0,432 | **0,447** |
| **Test** 2025-01..2026-12-10 | 24h | **0,377** | 0,369 | 0,368 |
|  | 48h | 0,427 | **0,428** | 0,415 |
|  | 72h | 0,458 | 0,458 | **0,471** |

**Recall**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| **Train** 2012-03..2025-12 (in-sample) | 24h | **0,501** | **0,501** | 0,500 |
|  | 48h | 0,533 | 0,532 | **0,534** |
|  | 72h | 0,572 | **0,581** | 0,554 |
| Tune F5 2026-01..07 | 24h | **0,484** | **0,484** | 0,483 |
|  | 48h | 0,536 | 0,537 | **0,538** |
|  | 72h | 0,591 | **0,600** | 0,572 |
| Sau khoảng trống 2026-10-23..12-10 | 24h | **0,284** | 0,268 | 0,275 |
|  | 48h | **0,317** | 0,294 | 0,306 |
|  | 72h | **0,353** | 0,344 | 0,323 |
| **Test** 2025-01..2026-12-10 | 24h | 0,399 | **0,415** | **0,415** |
|  | 48h | 0,496 | 0,497 | **0,517** |
|  | 72h | 0,552 | **0,556** | 0,535 |

**F1**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| **Train** 2012-03..2025-12 (in-sample) | 24h | 0,442 | **0,443** | **0,443** |
|  | 48h | **0,513** | 0,512 | **0,513** |
|  | 72h | **0,552** | 0,551 | 0,551 |
| Tune F5 2026-01..07 | 24h | **0,408** | **0,408** | **0,408** |
|  | 48h | 0,483 | **0,485** | 0,484 |
|  | 72h | 0,527 | 0,527 | **0,528** |
| Sau khoảng trống 2026-10-23..12-10 | 24h | **0,302** | 0,300 | 0,301 |
|  | 48h | **0,356** | 0,345 | 0,351 |
|  | 72h | **0,386** | 0,384 | 0,375 |
| **Test** 2025-01..2026-12-10 | 24h | 0,388 | **0,391** | 0,390 |
|  | 48h | 0,459 | **0,460** | **0,460** |
|  | 72h | 0,501 | **0,502** | 0,501 |

**PR-AUC — Test theo năm**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| Test 2025 | 24h | 0,3445 | **0,3475** | 0,3465 |
|  | 48h | 0,4408 | **0,4433** | 0,4426 |
|  | 72h | 0,5001 | **0,5017** | 0,5014 |
| Test 2026 | 24h | 0,3721 | **0,3743** | 0,3737 |
|  | 48h | 0,4750 | **0,4764** | 0,4761 |
|  | 72h | 0,5322 | **0,5336** | 0,5333 |
| Gộp 2023–2026 (ngoài mẫu) | 24h | 0,3882 | **0,3912** | 0,3901 |
|  | 48h | 0,4892 | **0,4921** | 0,4911 |
|  | 72h | 0,5474 | **0,5495** | 0,5490 |

**Precision — Test theo năm**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| Test 2025 | 24h | **0,370** | 0,362 | 0,362 |
|  | 48h | 0,420 | **0,422** | 0,409 |
|  | 72h | 0,453 | 0,454 | **0,466** |
| Test 2026 | 24h | **0,384** | 0,375 | 0,374 |
|  | 48h | 0,433 | **0,434** | 0,420 |
|  | 72h | 0,464 | 0,462 | **0,476** |
| Gộp 2023–2026 (ngoài mẫu) | 24h | **0,376** | **0,376** | 0,375 |
|  | 48h | **0,439** | 0,435 | 0,429 |
|  | 72h | 0,475 | 0,475 | **0,477** |

**Recall — Test theo năm**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| Test 2025 | 24h | 0,383 | **0,402** | 0,401 |
|  | 48h | 0,478 | 0,479 | **0,499** |
|  | 72h | 0,535 | **0,538** | 0,518 |
| Test 2026 | 24h | 0,415 | 0,429 | **0,430** |
|  | 48h | 0,515 | 0,516 | **0,536** |
|  | 72h | 0,569 | **0,574** | 0,552 |
| Gộp 2023–2026 (ngoài mẫu) | 24h | 0,452 | **0,455** | **0,455** |
|  | 48h | 0,529 | 0,538 | **0,546** |
|  | 72h | 0,574 | **0,579** | 0,574 |

**F1 — Test theo năm**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| Test 2025 | 24h | 0,376 | **0,381** | 0,380 |
|  | 48h | 0,447 | 0,449 | **0,450** |
|  | 72h | 0,490 | **0,492** | 0,491 |
| Test 2026 | 24h | 0,399 | **0,400** | **0,400** |
|  | 48h | 0,471 | **0,472** | 0,471 |
|  | 72h | 0,511 | **0,512** | 0,511 |
| Gộp 2023–2026 (ngoài mẫu) | 24h | 0,410 | **0,412** | 0,411 |
|  | 48h | 0,480 | **0,481** | 0,480 |
|  | 72h | 0,520 | **0,521** | **0,521** |

**Δ PR-AUC trên Test [CI 95%]**

| Khung | Giai đoạn | X5s − E9 | X5f − E9 | X5s − X5f |
|---|---|---|---|---|
| 24h | 2025 | +0,0029 [+0,0017; +0,0043] | +0,0019 [+0,0013; +0,0026] | +0,0010 [+0,0003; +0,0017] |
|  | 2026 | +0,0022 [+0,0014; +0,0031] | +0,0015 [+0,0011; +0,0020] | +0,0007 [+0,0002; +0,0012] |
|  | 2025-26 | +0,0026 [+0,0020; +0,0034] | +0,0017 [+0,0014; +0,0021] | +0,0009 [+0,0005; +0,0012] |
|  | gộp 2023–26 | +0,0030 [+0,0024; +0,0037] | +0,0019 [+0,0016; +0,0023] | +0,0011 [+0,0008; +0,0014] |
| 48h | 2025 | +0,0026 [+0,0016; +0,0037] | +0,0018 [+0,0013; +0,0024] | +0,0007 [+0,0002; +0,0013] |
|  | 2026 | +0,0015 [+0,0007; +0,0024] | +0,0012 [+0,0008; +0,0017] | +0,0003 [-0,0001; +0,0008] |
|  | 2025-26 | +0,0020 [+0,0013; +0,0026] | +0,0015 [+0,0011; +0,0018] | +0,0005 [+0,0001; +0,0008] |
|  | gộp 2023–26 | +0,0028 [+0,0023; +0,0035] | +0,0019 [+0,0016; +0,0022] | +0,0009 [+0,0007; +0,0012] |
| 72h | 2025 | +0,0016 [+0,0008; +0,0025] | +0,0014 [+0,0009; +0,0019] | +0,0003 [-0,0001; +0,0006] |
|  | 2026 | +0,0013 [+0,0007; +0,0021] | +0,0011 [+0,0007; +0,0016] | +0,0003 [-0,0000; +0,0006] |
|  | 2025-26 | +0,0014 [+0,0008; +0,0020] | +0,0012 [+0,0008; +0,0015] | +0,0002 [-0,0000; +0,0004] |
|  | gộp 2023–26 | +0,0021 [+0,0016; +0,0026] | +0,0016 [+0,0013; +0,0018] | +0,0005 [+0,0003; +0,0007] |

**Số ô báo/ngày (ngưỡng F1)**

| Tập | Khung | E9 | X5s | X5f |
|---|---|---|---|---|
| **Train** 2012-03..2025-12 (in-sample) | 24h | 110,1 | 110,0 | 109,8 |
|  | 48h | 160,7 | 161,0 | 161,4 |
|  | 72h | 218,2 | 225,2 | 205,8 |
| Tune F5 2026-01..07 | 24h | 156,5 | 156,2 | 155,8 |
|  | 48h | 239,5 | 239,6 | 240,7 |
|  | 72h | 331,7 | 341,4 | 311,5 |
| Sau khoảng trống 2026-10-23..12-10 | 24h | 38,4 | 34,2 | 36,0 |
|  | 48h | 61,0 | 55,0 | 58,1 |
|  | 72h | 88,5 | 85,1 | 77,4 |
| **Test** 2025-01..2026-12-10 | 24h | 92,1 | 98,0 | 98,1 |
|  | 48h | 178,3 | 178,0 | 191,2 |
|  | 72h | 253,8 | 255,9 | 239,5 |

**Đọc kết quả**

- **PR-AUC (không phụ thuộc ngưỡng, là tiêu chí chính):**
  - Trên Test, X5s cao nhất ở cả 3 khung, cả 2025, 2026 lẫn gộp 2023–26.
  - X5f đứng thứ 2, vẫn hơn E9 có ý nghĩa ở mọi ô.
  - X5s − X5f = +0,0002..+0,0011. Có ý nghĩa ở 24h (mọi giai đoạn) và 48h (2025, 2025–26, gộp). Ở 72h chỉ có ý nghĩa khi gộp 2023–26; các năm lẻ có CI chạm 0.
- **Train (in-sample):** 3 mô hình hoà, chênh ≤ 0,0011.
- **Sau khoảng trống:** X5f nhỉnh nhất ở cả 3 khung (+0,0006..+0,0010 so với E9), nhưng CI đều chứa 0 ([−0,0012; +0,0025] ở 24h). Đây là đoạn GNN yếu, mà X5f chỉ cho GNN 1/4 tỷ trọng.
- **Precision / recall** phụ thuộc chỗ ngưỡng F1 rơi trên năm tune:
  - 72h: X5f chọn ngưỡng cao hơn, nên báo ít ô hơn (Test 240 so với 256 ô/ngày), precision cao hơn, recall thấp hơn.
  - 48h thì ngược lại (191 ô/ngày).
  - F1 của 3 mô hình chỉ lệch ≤ 0,002. Khác biệt P/R chủ yếu là do điểm vận hành, không phải chất lượng xếp hạng.
- **Kết luận:**
  - X5s vẫn là ứng viên số 1 theo PR-AUC ngoài mẫu.
  - X5f là phương án dự phòng, chỉ kém X5s chút ít nhưng ít phụ thuộc GNN hơn.
  - Quyết định cuối nên dựa vào chạy bóng 2027.
  - Test 2025–26 đến nay đã xem 4 lần, chỉ để tham khảo.

## 11. E9 / X5s / X5f — chấm từng ô và chấm 3×3 (cập nhật 25/12/2026)

Script `ml_pipeline/06_grid010/53_g010_x5_rules_eval.py`, CPU máy (~9 phút, $0). Kết quả `data/05_multimodal_fusion/g010/g010_x5_rules_eval.json`.

**Luật chấm** (giống X0, script 47):

| | Từng ô | 3×3 |
|---|---|---|
| Nhãn của PR-AUC | Cháy đúng ô | Cháy bất kỳ đâu trong khối 3×3 quanh ô |
| Precision | Cảnh báo rơi đúng ô cháy | Cảnh báo có cháy trong khối 3×3 của nó |
| Recall | Ô cháy có cảnh báo đúng ô | Ô cháy có cảnh báo trong khối 3×3 của nó |

- Ngưỡng cảnh báo giữ nguyên như mục 9–10 (isotonic + F1 trên tune).
- Cột từng ô trùng tuyệt đối với mục 10.
- Chữ **đậm** = cao nhất trong 3 mô hình, tính riêng cho từng luật.

**PR-AUC**

| Tập | Khung | E9 từng ô | X5s từng ô | X5f từng ô | E9 3×3 | X5s 3×3 | X5f 3×3 |
|---|---|---|---|---|---|---|---|
| **Train** (in-sample) | 24h | 0,4289 | 0,4295 | **0,4296** | 0,6514 | **0,6536** | 0,6531 |
|  | 48h | 0,5345 | 0,5339 | **0,5347** | 0,7433 | **0,7448** | 0,7447 |
|  | 72h | **0,5909** | 0,5898 | 0,5908 | 0,7887 | 0,7893 | **0,7896** |
| Tune F5 2026-01..07 | 24h | 0,3830 | **0,3847** | 0,3842 | 0,6551 | **0,6575** | 0,6568 |
|  | 48h | 0,4923 | **0,4939** | 0,4935 | 0,7544 | **0,7562** | 0,7559 |
|  | 72h | 0,5535 | **0,5549** | 0,5545 | 0,8004 | **0,8018** | 0,8017 |
| Sau khoảng trống | 24h | 0,2600 | 0,2599 | **0,2606** | 0,4677 | 0,4669 | **0,4678** |
|  | 48h | 0,3357 | 0,3351 | **0,3361** | 0,5635 | 0,5633 | **0,5641** |
|  | 72h | 0,3672 | 0,3669 | **0,3678** | 0,6118 | 0,6115 | **0,6124** |
| **Test** 2025–26 | 24h | 0,3585 | **0,3611** | 0,3602 | 0,6115 | **0,6149** | 0,6138 |
|  | 48h | 0,4580 | **0,4600** | 0,4595 | 0,7137 | **0,7165** | 0,7156 |
|  | 72h | 0,5162 | **0,5176** | 0,5174 | 0,7656 | **0,7679** | 0,7673 |

**Precision**

| Tập | Khung | E9 từng ô | X5s từng ô | X5f từng ô | E9 3×3 | X5s 3×3 | X5f 3×3 |
|---|---|---|---|---|---|---|---|
| **Train** (in-sample) | 24h | 0,396 | 0,396 | **0,397** | 0,845 | **0,847** | **0,847** |
|  | 48h | **0,495** | 0,494 | 0,494 | 0,914 | **0,916** | 0,915 |
|  | 72h | 0,533 | 0,524 | **0,547** | 0,935 | 0,932 | **0,941** |
| Tune F5 2026-01..07 | 24h | 0,353 | 0,353 | **0,354** | 0,826 | 0,826 | **0,827** |
|  | 48h | 0,440 | **0,441** | 0,440 | **0,894** | **0,894** | **0,894** |
|  | 72h | 0,476 | 0,470 | **0,490** | 0,911 | 0,909 | **0,919** |
| Sau khoảng trống | 24h | 0,322 | **0,342** | 0,333 | 0,774 | **0,788** | 0,783 |
|  | 48h | 0,406 | **0,418** | 0,412 | 0,858 | **0,864** | 0,862 |
|  | 72h | 0,426 | 0,432 | **0,447** | 0,871 | 0,873 | **0,884** |
| **Test** 2025–26 | 24h | **0,377** | 0,369 | 0,368 | **0,828** | 0,822 | 0,822 |
|  | 48h | 0,427 | **0,428** | 0,415 | 0,877 | **0,878** | 0,870 |
|  | 72h | 0,458 | 0,458 | **0,471** | 0,899 | 0,900 | **0,906** |

**Recall**

| Tập | Khung | E9 từng ô | X5s từng ô | X5f từng ô | E9 3×3 | X5s 3×3 | X5f 3×3 |
|---|---|---|---|---|---|---|---|
| **Train** (in-sample) | 24h | **0,501** | **0,501** | 0,500 | **0,676** | **0,676** | **0,676** |
|  | 48h | 0,533 | 0,532 | **0,534** | 0,709 | 0,709 | **0,710** |
|  | 72h | 0,572 | **0,581** | 0,554 | 0,750 | **0,757** | 0,734 |
| Tune F5 2026-01..07 | 24h | **0,484** | **0,484** | 0,483 | **0,681** | 0,680 | 0,679 |
|  | 48h | 0,536 | 0,537 | **0,538** | **0,731** | **0,731** | **0,731** |
|  | 72h | 0,591 | **0,600** | 0,572 | 0,780 | **0,786** | 0,764 |
| Sau khoảng trống | 24h | **0,284** | 0,268 | 0,275 | **0,472** | 0,445 | 0,458 |
|  | 48h | **0,317** | 0,294 | 0,306 | **0,504** | 0,484 | 0,499 |
|  | 72h | **0,353** | 0,344 | 0,323 | **0,546** | 0,539 | 0,514 |
| **Test** 2025–26 | 24h | 0,399 | **0,415** | **0,415** | 0,588 | **0,604** | 0,603 |
|  | 48h | 0,496 | 0,497 | **0,517** | 0,684 | 0,684 | **0,701** |
|  | 72h | 0,552 | **0,556** | 0,535 | 0,738 | **0,739** | 0,722 |

**F1**

| Tập | Khung | E9 từng ô | X5s từng ô | X5f từng ô | E9 3×3 | X5s 3×3 | X5f 3×3 |
|---|---|---|---|---|---|---|---|
| **Train** (in-sample) | 24h | 0,442 | **0,443** | **0,443** | 0,751 | **0,752** | **0,752** |
|  | 48h | **0,513** | 0,512 | **0,513** | **0,799** | **0,799** | **0,799** |
|  | 72h | **0,552** | 0,551 | 0,551 | 0,832 | **0,835** | 0,825 |
| Tune F5 2026-01..07 | 24h | **0,408** | **0,408** | **0,408** | **0,746** | **0,746** | **0,746** |
|  | 48h | 0,483 | **0,485** | 0,484 | **0,804** | **0,804** | **0,804** |
|  | 72h | 0,527 | 0,527 | **0,528** | 0,840 | **0,843** | 0,834 |
| Sau khoảng trống | 24h | **0,302** | 0,300 | 0,301 | **0,586** | 0,569 | 0,578 |
|  | 48h | **0,356** | 0,345 | 0,351 | **0,635** | 0,620 | 0,632 |
|  | 72h | **0,386** | 0,384 | 0,375 | **0,671** | 0,666 | 0,650 |
| **Test** 2025–26 | 24h | 0,388 | **0,391** | 0,390 | 0,687 | **0,696** | 0,695 |
|  | 48h | 0,459 | **0,460** | **0,460** | 0,769 | 0,769 | **0,776** |
|  | 72h | 0,501 | **0,502** | 0,501 | 0,811 | **0,812** | 0,804 |

**PR-AUC — Test theo năm**

| Tập | Khung | E9 từng ô | X5s từng ô | X5f từng ô | E9 3×3 | X5s 3×3 | X5f 3×3 |
|---|---|---|---|---|---|---|---|
| Test 2025 | 24h | 0,3445 | **0,3475** | 0,3465 | 0,5943 | **0,5988** | 0,5971 |
|  | 48h | 0,4408 | **0,4433** | 0,4426 | 0,7021 | **0,7055** | 0,7044 |
|  | 72h | 0,5001 | **0,5017** | 0,5014 | 0,7590 | **0,7614** | 0,7608 |
| Test 2026 | 24h | 0,3721 | **0,3743** | 0,3737 | 0,6287 | **0,6309** | 0,6303 |
|  | 48h | 0,4750 | **0,4764** | 0,4761 | 0,7254 | **0,7276** | 0,7270 |
|  | 72h | 0,5322 | **0,5336** | 0,5333 | 0,7723 | **0,7747** | 0,7741 |

**Precision — Test theo năm**

| Tập | Khung | E9 từng ô | X5s từng ô | X5f từng ô | E9 3×3 | X5s 3×3 | X5f 3×3 |
|---|---|---|---|---|---|---|---|
| Test 2025 | 24h | **0,370** | 0,362 | 0,362 | **0,812** | 0,808 | 0,808 |
|  | 48h | 0,420 | **0,422** | 0,409 | 0,868 | **0,871** | 0,862 |
|  | 72h | 0,453 | 0,454 | **0,466** | 0,897 | 0,898 | **0,904** |
| Test 2026 | 24h | **0,384** | 0,375 | 0,374 | **0,843** | 0,836 | 0,835 |
|  | 48h | 0,433 | **0,434** | 0,420 | **0,885** | **0,885** | 0,877 |
|  | 72h | 0,464 | 0,462 | **0,476** | 0,902 | 0,901 | **0,909** |

**Recall — Test theo năm**

| Tập | Khung | E9 từng ô | X5s từng ô | X5f từng ô | E9 3×3 | X5s 3×3 | X5f 3×3 |
|---|---|---|---|---|---|---|---|
| Test 2025 | 24h | 0,383 | **0,402** | 0,401 | 0,567 | **0,585** | 0,583 |
|  | 48h | 0,478 | 0,479 | **0,499** | 0,662 | 0,662 | **0,679** |
|  | 72h | 0,535 | **0,538** | 0,518 | **0,722** | **0,722** | 0,705 |
| Test 2026 | 24h | 0,415 | 0,429 | **0,430** | 0,608 | **0,622** | **0,622** |
|  | 48h | 0,515 | 0,516 | **0,536** | 0,707 | 0,706 | **0,723** |
|  | 72h | 0,569 | **0,574** | 0,552 | 0,754 | **0,757** | 0,740 |

**Δ PR-AUC trên Test [CI 95%]: từng ô so với 3×3**

| Khung | Giai đoạn | X5s − E9 từng ô | X5s − E9 3×3 | X5f − E9 từng ô | X5f − E9 3×3 | X5s − X5f từng ô | X5s − X5f 3×3 |
|---|---|---|---|---|---|---|---|
| 24h | 2025 | +0,0029 [+0,0017; +0,0043] | +0,0046 [+0,0034; +0,0056] | +0,0019 [+0,0013; +0,0026] | +0,0029 [+0,0022; +0,0033] | +0,0010 [+0,0003; +0,0017] | +0,0017 [+0,0012; +0,0022] |
|  | 2026 | +0,0022 [+0,0014; +0,0031] | +0,0022 [+0,0015; +0,0030] | +0,0015 [+0,0011; +0,0020] | +0,0016 [+0,0013; +0,0021] | +0,0007 [+0,0002; +0,0012] | +0,0006 [+0,0003; +0,0010] |
|  | 2025-26 | +0,0026 [+0,0020; +0,0034] | +0,0034 [+0,0027; +0,0039] | +0,0017 [+0,0014; +0,0021] | +0,0022 [+0,0019; +0,0025] | +0,0009 [+0,0005; +0,0012] | +0,0011 [+0,0008; +0,0014] |
| 48h | 2025 | +0,0026 [+0,0016; +0,0037] | +0,0035 [+0,0027; +0,0044] | +0,0018 [+0,0013; +0,0024] | +0,0023 [+0,0019; +0,0028] | +0,0007 [+0,0002; +0,0013] | +0,0012 [+0,0008; +0,0015] |
|  | 2026 | +0,0015 [+0,0007; +0,0024] | +0,0022 [+0,0016; +0,0029] | +0,0012 [+0,0008; +0,0017] | +0,0016 [+0,0013; +0,0021] | +0,0003 [-0,0001; +0,0008] | +0,0006 [+0,0003; +0,0009] |
|  | 2025-26 | +0,0020 [+0,0013; +0,0026] | +0,0028 [+0,0023; +0,0034] | +0,0015 [+0,0011; +0,0018] | +0,0020 [+0,0017; +0,0023] | +0,0005 [+0,0001; +0,0008] | +0,0008 [+0,0006; +0,0011] |
| 72h | 2025 | +0,0016 [+0,0008; +0,0025] | +0,0024 [+0,0018; +0,0030] | +0,0014 [+0,0009; +0,0019] | +0,0018 [+0,0014; +0,0022] | +0,0003 [-0,0001; +0,0006] | +0,0006 [+0,0004; +0,0008] |
|  | 2026 | +0,0013 [+0,0007; +0,0021] | +0,0024 [+0,0019; +0,0029] | +0,0011 [+0,0007; +0,0016] | +0,0018 [+0,0015; +0,0021] | +0,0003 [-0,0000; +0,0006] | +0,0006 [+0,0004; +0,0008] |
|  | 2025-26 | +0,0014 [+0,0008; +0,0020] | +0,0024 [+0,0020; +0,0028] | +0,0012 [+0,0008; +0,0015] | +0,0018 [+0,0015; +0,0021] | +0,0002 [-0,0000; +0,0004] | +0,0006 [+0,0005; +0,0008] |

Tỷ lệ dương (base rate) của nhãn: Test 24h từng ô 0,0311, 3×3 0,1494; Test 48h từng ô 0,0549, 3×3 0,2295; Test 72h từng ô 0,0755, 3×3 0,2900

**Đọc kết quả**

- **PR-AUC 3×3:**
  - X5s cao nhất ở train (24h, 48h), tune và Test (mọi khung, cả 2025 lẫn 2026).
  - X5f cao nhất ở đoạn sau khoảng trống, nhưng chỉ hơn ≤ 0,0009.
- **Khi chấm 3×3, khoảng cách giữa các mô hình rộng ra:**
  - X5s − E9 trên Test 2025–26 là +0,0034 / +0,0028 / +0,0024, so với +0,0026 / +0,0020 / +0,0014 khi chấm từng ô.
  - X5s − X5f (3×3) có ý nghĩa ở cả 9 ô (CI dưới > 0). Khi chấm từng ô có 4 ô CI chạm 0.
  - Tức là phần GNN giúp X5s đặt điểm cháy gần đúng chỗ hơn, kể cả khi lệch 1 ô.
- **Precision 3×3 trên Test là 0,82–0,91:** 82–91% cảnh báo có cháy ngay trong khối 3×3. Recall 3×3 là 0,59–0,74.
- **Đoạn sau khoảng trống:**
  - E9 có recall và F1 cao nhất ở cả 2 luật, vì nó báo nhiều ô hơn.
  - X5s/X5f có precision cao hơn.
  - Cùng xu hướng với mục 9–10; đoạn này ngắn (47–49 ngày), chỉ để tham khảo.
