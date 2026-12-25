# Lưới 0,1° — Đối chiếu các paper 2025–2026 với project, và kế hoạch thử

Ngày 25/12/2026. Đây là kế hoạch. **Kết quả chạy X0–X5: xem `reports/GRID010_V8_X1_X5_REPORT.md`** (chỉ X2 GNN thắng; ứng viên v8 = E9 + gnn ×3). Báo cáo đi kèm `reports/GRID010_V8_PLAN.md` và `reports/GRID010_V8_PHASE0_REPORT.md`.

---

## 0. Tóm tắt

- **Đã đọc 14 đường link**, thêm 1 bài phải tìm lại.
  - Link 2602.13305 trỏ sai sang một bài khác (WildfireVLM, phát hiện khói/lửa bằng YOLO). Bài SwinUNETR thật là **arXiv 2609.17763**.
  - Vài mô tả trong bản tóm tắt gốc bị nói quá. Danh sách ở mục 1.2.
- **Phần lớn các paper giải bài toán khác với project:**
  - Các paper về lan cháy (bộ dữ liệu NDWS, WSTS): biết vùng đang cháy hôm nay ở độ phân giải 375 m–1 km, đoán ngày mai lửa lan tới đâu.
  - Các paper còn lại vẽ vùng đã cháy từ ảnh vệ tinh.
  - Project dự báo ô 11 km nào sẽ có cháy trong 24/48/72 giờ, kể cả đám cháy mới. 35% số ca có cháy không có dấu hiệu gì lúc t0.
- **Phần tăng do kiến trúc trong các paper nhỏ:** +0,005 → +0,012 AP, và đo trên bài toán của họ.
  - Ở project, riêng việc đổi seed đã làm PR-AUC dao động ±0,003.
  - Ở v7 đã thử những ý tương tự (transformer không gian M3, conv theo gió M4, SegFormer M5), không ý nào thắng.
- **Ba bài học dùng được:**
  1. Gộp nhiều loại mạng khác nhau. Mô hình tốt nhất của bài 2609.17763 là một tổ hợp như vậy, và E9 cũng đã cho thấy điều này.
  2. Cách chấm điểm chặt chẽ (WILDFIRE-FM, WildfireSpreadBench).
  3. Bộ mã hoá chuỗi thời gian rẻ hơn (kiểu Mamba / linear attention), để có phần lợi của M2b mà không chậm gấp 10 lần.
- **Kế hoạch:** 5 thử nghiệm (X0–X4), 1 bước ghép (X5), 1 thử nghiệm dữ liệu tuỳ chọn (X6), và 6 hướng không nên làm.
  - Tổng chi phí Modal ≈ $3, làm từng nấc nên có thể dừng sớm. So sánh: giai đoạn 1 của v8 là $4,7.
  - Kỳ vọng tổng cộng: PR-AUC 24h +0,002 → +0,008, cùng cỡ với giai đoạn 1 của v8. Đây là phần lợi do gộp mạng đa dạng, không phải bước nhảy vọt. **Trần do nhãn không đổi.**

---

## 1. Kiểm chứng từng paper

### 1.1 Nội dung thật của từng bài

**Mô hình nền tảng và LoRA**

| Paper | Bài toán thật | Kết quả chính | Liên hệ project |
|---|---|---|---|
| **WILDFIRE-FM** — "Does Your Wildfire Prediction Model Actually Work, or Just Score Well?" ([2605.18911](https://arxiv.org/abs/2605.18911), 05/2026) | Dự báo ô có cháy trước 12 giờ, lưới 5 km, California. Thời tiết HRRR, 16 kênh. Train 06–08/2024, test 10/2024. **"Foundation model" ở đây thực chất là một U-Net gọn.** | F1 occupancy: khớp chính xác 0,45%, cho dung sai (8 ô, 3 bước thời gian) 29,75%, gộp 59,07%. Mười FM thời tiết/Trái Đất để đóng băng (Aurora, Prithvi-WxC, ClimaX, Pangu…) cho F1 gần 0 khi khớp chính xác. | Cùng hiện tượng với project: E9 đạt PR 0,41 khi chấm từng ô, 0,66 khi chấm 3×3. Mẹo "nới mục tiêu + đầu ra phụ" của họ chính là `unet:tol`, đã có trong E9. Đầu vào HRRR và LANDFIRE không có ở Việt Nam, nên không dùng lại được trọng số. |
| **LoRA cho GFM** ([2605.04989](https://arxiv.org/abs/2605.04989), IGARSS 2026) | **Vẽ vùng đã cháy** từ cặp ảnh Sentinel-2 10 m trước/sau cháy (Mỹ, Canada). Không phải dự báo. | IoU: LoRA (hạng 8) 75,6–78,8; fine-tune toàn bộ 69,4–71,8. Bài ghi "<1% tham số", nhưng với Prithvi-v2 là 1,03%. | Chỉ tạo được bản đồ vùng đã cháy. Ở v7, dữ liệu vùng đã cháy MCD64A1 hoà với LightGBM và có hại với U-Net. |
| **Prithvi-EO-2.0** ([2412.02732](https://arxiv.org/abs/2412.02732)) | FM ảnh vệ tinh tổng quát: HLS 30 m, ViT 300M/600M, pre-train 21.000–58.000 giờ GPU. Với cháy rừng chỉ dùng để vẽ vết cháy. | Vết cháy: IoU 83,2 | Mỗi ô 0,1° tương đương khoảng 370×370 pixel HLS. Chạy hằng ngày cho 2.793 ô vượt xa ngân sách $5. |

**Attention có ràng buộc vật lý, và Mamba**

| Paper | Bài toán thật | Kết quả chính | Liên hệ project |
|---|---|---|---|
| **Link 2602.13305** | Bài khác: WildfireVLM (YOLOv12 phát hiện khói/lửa trên ảnh Landsat/GOES) | — | Không liên quan |
| **SwinUNETR + WCAB/SCAB** — "Modular Deep Learning Mechanisms for Auditable Next-Day Wildfire Spread Prediction" ([2609.17763](https://arxiv.org/abs/2609.17763), 09/2026) | Lan cháy ngày kế tiếp trên NDWS: 1 km, khung 64×64, 12 kênh, chỉ 1 ngày đầu vào. | Độ lệch theo gió W_ij = Δx·sin θ − Δy·cos θ được cộng vào logit attention, nhân hệ số λ khởi tạo bằng 0. Độ lệch theo dốc tính bằng bộ lọc Sobel trên độ cao. Kết quả AUC-PR: xem dưới bảng. | Conv theo gió/địa hình (M4) đã thử ở v7: −0,0013. Transformer không gian (M3): −0,0016. Bài học "gộp nhiều loại mạng" trùng với E9. |
| **LinU-Mamba** ([Remote Sensing 17(15) 2715](https://www.mdpi.com/2072-4292/17/15/2715), 2025) | Lan cháy trên NDWS, 1 ngày đầu vào | U-Net dùng khối Vision Mamba (VSS) cùng linear attention, khoảng 13M tham số. F1 42,2, so với 41,1 của mô hình tốt nhất trước đó (ASUFM). Chỉ báo P/R/F1, không có AP, không có code. | Lưới của project nhỏ: chỉ 239 token ở 1/4 độ phân giải, nên chi phí attention theo không gian không phải vấn đề. **Chỗ đáng dùng là trục thời gian:** M2b (transformer thời gian) mất 204 giây/epoch, so với 39 giây của TCN. |

Kết quả AUC-PR của bài SwinUNETR + WCAB/SCAB:

- Với SwinUNETR, thêm WCAB/SCAB tăng +0,005.
- Với U-Net: 0,346 trước và sau, không đổi.
- Ghép thêm attention vào các mạng CNN làm giảm 0,005–0,010.
- Bước truy hồi mẫu tương tự (retrieval) tăng điểm do có thêm năng lực hiệu chỉnh: dùng vật lý sai (đảo chiều gió) vẫn tăng bằng.
- Chỉ số "độ lệch học được trùng hướng gió ở 98% số khung" là đúng theo cách xây dựng, nên không chứng minh mô hình hiểu vật lý.
- **Tốt nhất là tổ hợp trộn mạng có cơ chế và mạng gốc:** AUC-PR 0,379, so với 0,367 của mô hình đơn tốt nhất (+0,012).

**Mạng đồ thị (GNN)**

| Paper | Bài toán thật | Kết quả chính | Liên hệ project |
|---|---|---|---|
| **FireGraphNet** ([2610.19191](https://arxiv.org/abs/2610.19191), 10/2026) | Lan cháy theo bước 12 giờ trên lưới lục giác H3 khoảng 1 km, 16 đám cháy ở California. Trọng số cạnh do mạng học từ 5 đặc trưng: hướng, cos(hướng − gió), chênh độ cao, độ liền nhiên liệu, rào cản. | PR-AUC: GNN (GINE) 0,071; mốc so sánh đơn giản theo khoảng cách 0,037; MLP không truyền tin 0,039. **U-Net raster train cùng mục tiêu đạt 0,077, cao hơn GNN.** | GNN không thắng U-Net. Giá trị nằm ở chỗ nó khác U-Net, nên hữu ích khi gộp. |
| **FireCastNet** ([2502.01550](https://arxiv.org/abs/2502.01550)) | Dự báo theo mùa: 0,25°, bước 8 ngày, dữ liệu SeasFire. Conv3D cùng GNN kiểu GraphCast, 12 lớp. | AUPRC ở bước đầu (8 ngày) 0,641, so với ConvLSTM 0,635 (+0,006). Ở bước 24 (khoảng 6 tháng): 0,633 so với 0,589. Không có phân tích riêng về ENSO. | Lợi thế nằm ở tầm dự báo dài, còn project chỉ dự báo 1–3 ngày. ENSO đã là đặc trưng (bỏ đi mất 0,004). |
| **GraphFire-X** ([2512.20813](https://arxiv.org/abs/2512.20813)) | Chuẩn bị ứng phó **ở cấp từng công trình** vùng giáp ranh đô thị–rừng (WUI), đám cháy Eaton 2025. GNN, XGBoost, rồi stacking logistic. | Phần tóm tắt không có số đo | Không có dữ liệu công trình. Cấu trúc "GNN + boosting + stacking logistic" giống E9 (U-Net + LightGBM + trộn logit). |

**Mô hình sinh (diffusion)**

| Paper | Bài toán thật | Kết quả chính | Liên hệ project |
|---|---|---|---|
| **Diffusion surrogate** ([2507.00761](https://arxiv.org/abs/2507.00761), GMD 2026) | Lan cháy 1 bước. **Train và test trên dữ liệu mô phỏng** (cellular automata) của 2 đám cháy, lưới 64×64. | Tạo 50 mẫu cho mỗi dự báo; MSE 0,0067 so với 0,0218 | Chưa có bằng chứng trên cháy thật |
| **MMFire** ([2603.20188](https://arxiv.org/abs/2603.20188)) | Tăng độ đa dạng mẫu của diffusion. Dữ liệu cũng là mô phỏng. | Chỉ số đa dạng tăng từ 0,638 lên 0,713 | Không phải dự báo cháy thật |
| **Tổng quan AI sinh** ([2506.02485](https://arxiv.org/abs/2506.02485)) | Tổng quan 11 nghiên cứu | Không phải benchmark | — |

**Benchmark và dữ liệu**

| Paper | Bài toán thật | Kết quả chính | Liên hệ project |
|---|---|---|---|
| **WSTS+** ([2502.12003](https://arxiv.org/abs/2502.12003), WACV 2026) | Benchmark lan cháy, 375 m | Dùng 5 ngày đầu vào thay vì 1 ngày: +0,010 AP trên WSTS (0,468 → 0,478). Trên WSTS+ chênh lệch nằm trong độ dao động (độ lệch chuẩn 0,10–0,13). | Khớp với project: M2a/M2b tăng +0,0002 → +0,0018. Chuỗi nhiều ngày giúp một ít, vì LightGBM đã có đặc trưng cửa sổ trượt. |
| **WildfireSpreadBench** ([2609.22191](https://arxiv.org/abs/2609.22191), workshop NeurIPS 2026) | So nhiều mô hình lan cháy trên WSTS | Mô hình có AP cao nhất (U-Net, AP 0,53–0,56) **dự báo vùng cháy rộng gấp 4–5 lần** thực tế. Mô hình sinh (flow matching) có AP thấp nhất (0,32–0,35), vùng dự báo bằng 0,82 lần thực tế. Khuyến nghị: AP, cộng precision/recall ở ngưỡng chọn trên tập validation, cộng tỷ lệ diện tích dự báo/thực tế. IoU thừa vì IoU = F1/(2 − F1). | Project đã báo AP cùng P/R ở ngưỡng chọn trên năm tune. **Tỷ lệ báo/thực tế của E9 ở tầng A là R/P = 1,31** (2023–24) và **1,06** (Test). Không bị phóng đại kiểu 4–5 lần. |
| **SeasFire** ([2312.07199](https://arxiv.org/abs/2312.07199)) | Bộ dữ liệu toàn cầu: 0,25°, bước 8 ngày, 2001–2021, 59 biến | — | Quá thô cho dự báo hằng ngày ở 0,1° |

### 1.2 Những chỗ bản tóm tắt gốc nói quá

| Bản tóm tắt nói | Thực tế |
|---|---|
| WILDFIRE-FM là "foundation model" | Là một U-Net gọn ở California. Đóng góp chính là cách chấm điểm. |
| Link 2602.13305 là bài SwinUNETR | Link sai. Bài đúng là 2609.17763. |
| WCAB/SCAB giúp mô hình "vật lý hơn" | Trên host U-Net không đổi gì. Trên SwinUNETR +0,005. Chỉ số "khớp hướng gió 98%" là do cách xây dựng. |
| FireCastNet bắt được ENSO | Không có phân tích riêng về ENSO |
| Diffusion dự báo lan cháy | Mới thử trên dữ liệu mô phỏng |
| Benchmark khuyên dùng "AP + F1 + IoU + calibration" | Khuyên dùng AP, P/R ở ngưỡng validation, và tỷ lệ diện tích. IoU bị coi là thừa. |
| LoRA dùng "<1% tham số" | Prithvi-v2 dùng 1,03% |

Một số số liệu của LinU-Mamba và bảng 4–9 của bài 2609.17763 được đọc qua bản tóm tắt tự động, không đọc nguyên văn. Cần đối chiếu PDF trước khi trích vào luận văn.

---

## 2. Vì sao phần tăng trong paper khó chuyển sang project

| | Các paper lan cháy (NDWS, WSTS) | Project |
|---|---|---|
| Câu hỏi | Biết vùng đang cháy hôm nay, đoán ngày mai lửa lan tới đâu | Ô 11 km nào sẽ có điểm cháy trong 24/48/72 giờ, kể cả đám cháy mới |
| Độ phân giải, phạm vi | 375 m–1 km, khung 64×64 quanh một đám cháy | 0,1° (khoảng 11 km), cả nước, 2.793 ô |
| Đầu vào quan trọng nhất | Mặt nạ cháy hôm trước. Bỏ nó đi, F1 giảm 0,25. | Lịch sử cháy cùng thời tiết. 35% số ca có cháy không có dấu hiệu gì lúc t0. |
| Phần lửa lan | Là toàn bộ bài toán | Phần lớn lửa lan nằm gọn trong một ô 11 km. Lan sang ô bên là nhóm "neighbour": 18% số ca bỏ sót, PR-AUC 0,124. |
| Trần | Nhãn MODIS/VIIRS | Nhãn chỉ ghi được khoảng 57–63% số ô-ngày cháy mà vệ tinh có thể thấy (xem báo cáo giai đoạn 0) |
| AP tốt nhất | 0,33–0,56 | 0,40 (24h) – 0,57 (72h) |

Hệ quả:

- Các cơ chế gắn với hướng lan (gió, dốc) chỉ nhắm vào nhóm "neighbour". Phần lợi tối đa của nhóm này là +0,122, nhưng thực tế M4 đã không lấy được phần đó.
- Nhóm lớn nhất là cháy tái phát: 52% số ca bỏ sót, phần lợi tối đa +0,33. Nhóm này cần trí nhớ theo thời gian dài, không cần attention theo không gian.

---

## 3. Bài học dùng được cho project

1. **Gộp nhiều loại mạng khác nhau**, mỗi mạng có thể yếu khi đứng một mình.
   - Bài 2609.17763: tổ hợp tăng +0,012 AUC-PR so với mạng đơn tốt nhất.
   - E9: trộn 3 họ U-Net tăng +0,0013 → +0,0021 so với gộp 3 seed của một họ.
   - → Mạng mới chỉ cần **khác** và **không quá yếu**, không cần thắng U-Net.
2. **Chấm điểm theo một "hợp đồng" cố định** (WILDFIRE-FM, WildfireSpreadBench):
   - báo song song điểm khớp chính xác và điểm có dung sai;
   - tỷ lệ diện tích báo/thực tế;
   - độ hiệu chuẩn;
   - kiểm tra xem các chỉ số có chọn cùng một mô hình không ("selection regret").
3. **Chuỗi thời gian dài cần bộ mã hoá rẻ.** Ý tưởng của Mamba/linear attention (chi phí tuyến tính) nên dùng theo trục thời gian, không phải không gian.
4. **Đồ thị có hướng trên lưới đất liền** (FireGraphNet, FireCastNet) là một kiểu mạng khác hẳn U-Net:
   - tự xử lý bờ biển;
   - có cạnh nhìn xa qua một lưới thô;
   - cạnh mang thông tin gió và địa hình.

   Nên dùng nó như một thành viên mới của tổ hợp.

---

## 4. Bảng kế hoạch thử

**Quy tắc chung (giữ như v7/v8):**

- Chọn mô hình trên fold A (đánh giá 2023) và fold B (đánh giá 2024). Không dùng Test 2025–26.
- Đạt khi: ΔPR ≥ 0 ở ít nhất 4/6 ô; khoảng tin cậy 24h không âm ở cả 2 fold; PR cháy mới và độ phủ 40 vùng không giảm.
- Mỗi mạng mới qua 2 nấc:
  - **P1:** fold B, 1 seed.
  - **P2:** fold A và B, 3 seed. Chỉ chạy nếu P1 đạt.
- Không tiến trình nào chạy quá khoảng 1 giờ. Không đụng `shared/`, script 23 và 32.

| Mã | Phương pháp (nguồn) | Làm gì trong project | Nhắm vào | Nơi chạy, thời gian, chi phí | Kỳ vọng ΔPR 24h | Đi tiếp khi | Ưu tiên |
|---|---|---|---|---|---|---|---|
| **X0** | Hợp đồng chấm điểm (WILDFIRE-FM, WildfireSpreadBench) | Thêm vào script 38: (a) PR/F1 khớp chính xác, dung sai 3×3, dung sai ±1 ngày, và gộp cả hai; (b) tỷ lệ báo/thực tế mỗi ngày; (c) ECE, Brier, biểu đồ hiệu chuẩn theo thập phân vị sau isotonic; (d) xếp hạng các mạng v7 và mạng mới theo AP, F1, độ phủ 40 vùng và PR cháy mới, xem có cùng thứ tự không. | Chọn mô hình cho đúng | CPU máy, khoảng 20 phút, $0 | 0 (không đổi mô hình) | Luôn làm, trước X1–X4 | **1** |
| **X1** | **M2c — mã hoá thời gian tuyến tính** (ý tưởng của LinU-Mamba, áp theo trục thời gian) | Thay 2 lớp transformer của M2b bằng SSM chéo (kiểu S4D/LRU, viết bằng PyTorch thuần, không cần kernel `mamba-ssm`) hoặc linear attention. Vẫn dùng 16 kênh `SEQ_CH`. Thử 2 độ dài: 30 và 60 ngày. | Cháy tái phát: 52% số ca bỏ sót, phần lợi tối đa +0,33 | Modal T4. P1 2 lượt khoảng 15 phút ≈ $0,25. P2 6 lượt chạy song song khoảng 15 phút ≈ $0,7. | +0,001 → +0,004 khi gộp vào E9 | P1: tune AP ≥ 0,504 (mức của M2b) và thời gian/epoch ≤ 2 lần u1. Nếu đạt thì **thay bước 1a** (M2b × 3, $4,2). | **2** |
| **1b** | U-Net đa nhiệm (đã có trong v8) | Giữ nguyên kế hoạch v8 | Đám cháy nhỏ, nhãn ngẫu nhiên | Modal ≈ $0,5 | 0 → +0,003 | Quy tắc chung | **2** |
| **X2** | **GNN trên đồ thị đất liền** (FireGraphNet, FireCastNet) | Đỉnh là 2.793 ô. Cạnh có hướng tới 8 ô kề, cộng một lưới thô 239 đỉnh (mức 1/4) giống lưới nhiều tầng của FireCastNet. Đặc trưng cạnh: hướng, cos(hướng − gió `u13`/`v13`), chênh độ cao, độ giống tán rừng, cờ bờ biển. Mỗi đỉnh có MLP mã hoá cùng các kênh như u1, rồi 4 lớp GINE. Cùng mục tiêu và cách dừng sớm như u1. | Cháy ô bên (18% số ca bỏ sót); bối cảnh xa qua lưới thô | Modal T4, hoặc CPU nếu đủ nhanh (đồ thị chỉ 2.793 đỉnh). P1 ≈ $0,1, P2 ≈ $0,6. | 0 → +0,002, nhờ khác U-Net | P1: tune AP ≥ 0,498 và gộp vào E9 tăng ≥ +0,001 trên fold B | **3** |
| **X3** | **Attention có độ lệch gió/dốc (WCAB/SCAB)** (2609.17763) | Thêm attention cửa sổ 7×7 ở mức 1/2 (74×37) vào u1. Logit cộng độ lệch tương đối, cộng λ·W(gió), cộng γ·S(dốc); λ và γ khởi tạo bằng 0. Ghi lại λ, γ học được để biết hướng gió có ý nghĩa ở ô 11 km không. | Cháy ô bên | Modal. P1 ≈ $0,15, P2 ≈ $0,9. | −0,001 → +0,001. Paper: không đổi trên host U-Net. M4 ở v7: −0,0013. | P1: λ hoặc γ khác 0 rõ, và gộp vào E9 tăng ≥ +0,001 | 4 (tuỳ ngân sách) |
| **X4** | Kiểm tra tách kênh gió | Train lại u1 bỏ `u13`/`v13`/`wind_max` (1 seed, fold B). Đo xem gió có vai trò gì trong U-Net trước khi đầu tư vào X3. | Quyết định có làm X3 không | Modal ≈ $0,1 | 0 | Nếu bỏ gió mà PR không đổi thì bỏ X3 | 4 |
| **X5** | **Tổ hợp trộn** (2609.17763, E9) | E-mới = E9 cộng các mạng đạt P2 (X1, X2, X3, 1b). Trung bình trong từng họ, rồi trộn logit với L2 như E9. So hai cách: cùng trọng số cho mỗi họ, và cùng trọng số cho mỗi mạng. | Mọi nhóm lỗi | CPU, khoảng 20 phút, $0 | Cộng dồn +0,002 → +0,008 | Quy tắc chung | Sau X1–X3 |
| X6 | Embedding của FM ảnh vệ tinh (tuỳ chọn) | Lấy embedding AlphaEarth hằng năm (10 m, 64 chiều, có từ 2017), lấy trung bình trên từng ô 0,1°, giảm còn 8 chiều bằng PCA, rồi thêm làm đặc trưng tĩnh cho LightGBM. Sàng lọc bằng script 36. | Loại thảm phủ, nhiên liệu, Đông Nam Bộ | CPU máy, khoảng 1 giờ, $0. **Cần tài khoản Google Earth Engine.** | ≈ 0. WILDFIRE-FM cho thấy FM đóng băng yếu; đặc trưng tĩnh đã có. | Chỉ khi anh có tài khoản GEE | 5 (tuỳ chọn) |

### 4.1 Không nên làm

| Phương pháp | Lý do |
|---|---|
| Fine-tune Prithvi-EO-2.0 / TerraMind bằng LoRA | Đây là bài toán vẽ vùng đã cháy từ ảnh Sentinel-2 trước/sau cháy, không phải dự báo. Ảnh 10–30 m: mỗi ô 0,1° tương đương khoảng 1.100×1.100 pixel 10 m. ViT 300M chạy hằng ngày vượt ngân sách. Vùng đã cháy (MCD64A1) đã thử ở v7 và không giúp. |
| Diffusion / flow matching | Bằng chứng mới có trên dữ liệu mô phỏng. Trên WildfireSpreadBench, mô hình sinh có AP thấp nhất (0,32–0,35, so với 0,53–0,56). Mỗi dự báo cần khoảng 50 mẫu × 50 bước. Nếu chỉ cần bản đồ độ bất định thì dùng độ lệch giữa 9 mạng của E9 (CPU, $0). |
| GraphFire-X | Bài toán ở cấp công trình, vùng giáp ranh đô thị; không có dữ liệu công trình. Phần cấu trúc dùng được (GNN + boosting + stacking) thì E9 đã có. |
| Truy hồi mẫu tương tự (PFRAOC) và cổng theo mặt nạ cháy | Chính paper cho thấy phần tăng đến từ năng lực hiệu chỉnh: dùng vật lý sai cũng tăng bằng. Việc này giống stacking ở bước 0b, đã không đạt. |
| Mamba / linear attention theo không gian | Lưới nhỏ (239 token ở mức 1/4). M3 và M5 (có attention hiệu quả) đã hoà hoặc kém. |
| Đặc trưng từ FM thời tiết (Aurora, ClimaX, Prithvi-WxC) | Theo WILDFIRE-FM, các FM này để đóng băng cho F1 gần 0 khi khớp chính xác. Project đã có NWP. |

### 4.2 Thứ tự và chi phí

| Nấc | Việc | Nơi chạy | Thời gian | Chi phí |
|---|---|---|---|---|
| 1 | X0: thêm cách chấm điểm | CPU | ~20 phút | $0 |
| 2 | P1 cho X1 (2 lượt), X2, X4 và 1b, chạy song song trong một phiên | Modal T4 | ~15–20 phút | ≈ $0,9 |
| 3 | P2 cho các mạng đạt P1, chạy song song | Modal T4 | ~15–20 phút | ≈ $1,3–2,2 |
| 4 | X5: ghép tổ hợp, chấm theo quy tắc | CPU | ~20 phút | $0 |
| — | **Tổng** | | | **≈ $2,2–3,1** |

- Ở v7, chi phí thật từng gấp 3 lần ước tính, vì M2b chậm và dùng 12 GB RAM. Nên dừng sau nấc 2 để xem chi phí thật trước khi chạy nấc 3.
- M2b × 3 ($4,2) chỉ chạy lại nếu X1 không đạt mức tune AP của nó.
- Phần F5 cho mô hình chốt (≈ $1–3) vẫn tính riêng như giai đoạn 3 của v8.

---

## 5. Quyết định cần anh duyệt

1. **Chạy X0 ngay** (CPU, $0)?
2. **Thay bước 1a (M2b × 3, $4,2) bằng X1 (M2c, ≈ $1)**, giữ M2b làm phương án dự phòng?
3. Thử **GNN (X2)** và **attention theo gió (X3)**, hay chỉ GNN? Đề xuất: GNN trước. X3 chỉ làm nếu X4 cho thấy gió có vai trò.
4. **X6 (embedding AlphaEarth):** chỉ làm nếu anh có tài khoản Google Earth Engine và muốn thử.

---

## 6. Nguồn

- WILDFIRE-FM: https://arxiv.org/abs/2605.18911
- LoRA cho GFM, Sentinel-2: https://arxiv.org/abs/2605.04989
- Prithvi-EO-2.0: https://arxiv.org/abs/2412.02732
- Link 2602.13305 (thực tế là WildfireVLM): https://arxiv.org/abs/2602.13305
- SwinUNETR + WCAB/SCAB (bài đúng): https://arxiv.org/abs/2609.17763
- LinU-Mamba: https://www.mdpi.com/2072-4292/17/15/2715
- FireGraphNet: https://arxiv.org/abs/2610.19191
- FireCastNet: https://arxiv.org/abs/2502.01550
- GraphFire-X: https://arxiv.org/abs/2512.20813
- Diffusion surrogate: https://arxiv.org/abs/2507.00761
- MMFire: https://arxiv.org/abs/2603.20188
- Tổng quan AI sinh: https://arxiv.org/abs/2506.02485
- WSTS+: https://arxiv.org/abs/2502.12003
- WildfireSpreadBench: https://arxiv.org/abs/2609.22191
- SeasFire: https://arxiv.org/abs/2312.07199
