# Lưới 0.1° — Kế hoạch v7: thử kiến trúc mạng sâu mới cho dữ liệu cháy rừng

*Ngày 2026-12-23. Đây là KẾ HOẠCH, chưa chạy gì. Mốc so sánh là v5U (LightGBM U-cond + U-2018, ghép với U-Net `u1`).*

## 0. Tóm tắt

**Bốn mô hình được chọn để custom theo dữ liệu**, thêm một mô hình đối chứng:

| Mã | Mô hình | Ý tưởng chính | Rủi ro | Ưu tiên |
|---|---|---|---|---|
| **M1** | **ResSE-ASPP U-Net** | U-Net hiện tại + khối residual + SE (chỉ tính trên đất liền) + ASPP thu nhỏ ở đáy + đầu ra dilated ở độ phân giải gốc | Thấp | 1 |
| **M2** | **Temporal U-Net** | Thêm bộ mã hoá chuỗi thời gian 14 ngày cho từng ô (TCN, hoặc BertLayer theo thời gian), rồi đưa vào U-Net | Trung bình | 1 |
| **M3** | **TransUNet-VN** | Encoder kiểu ConvNeXt/MobileNet (depthwise 7×7) + 2–4 BertLayer trên 239 "token đất liền" ở độ phân giải 1/4 (che biển bằng `attention_mask`) | Trung bình | 2 |
| **M4** | **Wind-DCN head** | Deformable conv có độ lệch (offset) học từ gió và địa hình, nhắm vào cháy lan sang ô bên | Cao | 3 (có điều kiện) |
| M5 | SegFormer-B0 tuỳ biến | Transformer thuần làm đối chứng | Cao (thiếu dữ liệu) | 4 (tuỳ chọn) |

- **Ngân sách GPU Modal:** dự kiến ~$2,5–3, trần cứng $3,5 (còn khoảng $5).
- **Thời gian:** khoảng 1–2 ngày, đa phần là đánh giá trên CPU máy.
- **Kỳ vọng:** kiến trúc mới có thể thêm khoảng +0,005..+0,015 PR-AUC toàn bộ và +0,002..+0,01 PR-AUC cháy mới. **Không thể** đưa 24h lên 0,6, vì phân tích mức trần trước đó cho thấy giới hạn nằm ở thông tin đầu vào và nhãn. Mục tiêu là vắt nốt phần còn lại một cách có kiểm chứng.

## 1. Đặc điểm dữ liệu quyết định kiến trúc

| Đặc điểm | Giá trị thực tế | Hệ quả cho thiết kế |
|---|---|---|
| Raster | 148×73 ô 0.1° (đệm thành 148×76); chỉ **2.793 ô đất liền ≈ 25%**; Việt Nam hẹp, dài hình chữ S | Mọi phép gộp, chuẩn hoá và attention phải **che biển**. Bình thường SE hay CBAM gộp cả ảnh, ở đây 75% là số 0. |
| Lưới thô | 1/2 → 74×37 (783 ô có đất); **1/4 → 37×19 (239 ô có đất)** | Transformer đặt ở mức 1/4 rất rẻ (239 token). Dilation rate kiểu DeepLab (6/12/18) là quá lớn cho lưới 37×19. |
| Kênh vào | 141 kênh: 85 kênh trạng thái ngày t0 + 18 kênh dự báo mô phỏng (6 biến × 3 ngày) + 3 kênh khí hậu học + 32 kênh tĩnh + 2 kênh lịch + 1 mặt nạ đất | Các nhóm kênh rất khác nhau (lịch sử cháy, thời tiết, tĩnh), nên channel attention (SE) và gate theo nhóm có lý do tồn tại. |
| Số mẫu | ~3.950 ngày train (fold B); mỗi ngày là **một ảnh**, có 2.793 nhãn | Rất ít ảnh. U-Net 1,95M tham số đã quá khớp sau 3–6 epoch, nên giữ mô hình ~1–4M tham số, điều chuẩn mạnh, và so sánh bằng **trung bình nhiều seed**. |
| Tăng cường dữ liệu | Không được lật hay xoay: địa lý cố định, gió có hướng | Chỉ dùng nhiễu dự báo thời tiết (đã có), thêm dropout theo nhóm kênh. |
| Nhãn | Tỷ lệ dương ~3,6% (24h); **46% nhấp nháy** (ô cháy ở t−1 và t+1 nhưng ngày t không thấy) | Dễ quá khớp vào nhiễu. Cân nhắc loss có dung sai không gian làm nhánh phụ. |
| Lỗi hiện tại | 77% báo giả lệch đúng một ô; 60% ca cháy là cháy tiếp diễn; cháy lan sang ô bên có PR 0,05; cháy mới chiếm ~10% | Cần giữ **độ phân giải gốc** (dilated thay vì gộp thêm). Hướng gió có thể giúp phần cháy lan. |
| U-Net hiện tại | 3 tầng, conv 3×3, receptive field ~41 ô ≈ 400 km; BatchNorm với batch 8 | Không nhìn được mức cả nước (dài ~148 ô); BatchNorm với batch nhỏ thì nhiễu, nên đổi sang GroupNorm. |
| Thời gian | Chỉ có trạng thái ngày t0, cộng các tổng hợp làm tay (ff_7d, rain_30d…). **Không có chuỗi ngày thô.** | Bộ mã hoá chuỗi thời gian là trục thông tin mới duy nhất mà kiến trúc có thể khai thác. Dữ liệu đã có sẵn trong `X_day` (index t0−13..t0), không cần xuất lại. |
| Thành phần mạnh nhất | U-Net (không gian) mạnh nhất cho cháy mới: 0,120 / 0,100, so với LightGBM 0,105 / 0,085 | Cải tiến phần không gian là đúng hướng cho mục tiêu cháy mới. |

## 2. Đánh giá từng kỹ thuật

| Nhóm | Kỹ thuật | Hợp với dữ liệu? | Quyết định |
|---|---|---|---|
| Đa tỷ lệ | Inception (nhiều nhánh 1×1, 3×3, 5×5) | Một phần: cháy lan ở quy mô 1 ô, khô hạn vùng ở quy mô 10–50 ô | Không dùng riêng. ASPP và kernel depthwise lớn đã phủ nhu cầu này với ít tham số hơn. |
| | FPN / PANet | Thấp: decoder U-Net đã là nhánh top-down kiểu FPN; nhánh bottom-up của PANet là cho bài toán phát hiện vật thể | Không dùng |
| | **Dilated conv** | **Cao:** mở rộng vùng nhìn mà không giảm độ phân giải, đúng chỗ đang lệch một ô | **Dùng trong M1:** khối refine ở độ phân giải gốc, rate 1-2-4 |
| | **ASPP** | **Cao nếu chỉnh rate:** lưới đáy chỉ 37×19 | **Dùng trong M1:** rate (1, 2, 4, 8) + một nhánh gộp toàn cục chỉ trên đất liền |
| Kết nối tắt | U-Net | Đang dùng, tốt nhất hiện tại | Giữ làm khung chung |
| | **Residual (ResNet)** | Cao: cho phép sâu hơn mà ổn định | **Dùng trong M1–M3** (pre-activation, GroupNorm, stochastic depth) |
| | DenseNet | Thấp: tốn RAM, ít ảnh thì dễ quá khớp | Không dùng |
| Attention cho CNN | **SE-block** | **Cao:** 141 kênh không đồng nhất; mùa khô và mùa mưa cần trọng số kênh khác nhau | **Dùng trong M1:** squeeze bằng trung bình *chỉ trên đất liền*, thêm cả mã mùa (sin/cos ngày trong năm) vào vector squeeze |
| | CBAM (spatial attention) | Trung bình: bản đồ chú ý không gian có thể trùng với chính bản đồ xác suất | Chỉ thử như một biến thể của M1 (phần không gian tính trên đất liền) |
| Tích chập thích nghi | **Deformable conv (DCN)** | Có cơ sở vật lý: cháy lan theo gió và thung lũng. Nhưng đặc trưng gió trong LightGBM chỉ giúp rất ít. | **M4, có điều kiện**, offset sinh từ gió u/v và độ dốc |
| Transformer | ViT thuần | Thấp: 3.950 ảnh là quá ít | Không dùng |
| | Swin / **SegFormer** | Trung bình: attention hiệu quả, nhiều tầng; vẫn đói dữ liệu | M5, chỉ làm đối chứng |
| | **BertLayer** (self-attention + FFN + LayerNorm + residual) | **Cao ở hai chỗ:** (a) trộn 239 token đất liền ở đáy, dùng `attention_mask` che biển; (b) mã hoá chuỗi 14 ngày của mỗi ô | **Dùng trong M3 (a) và M2-b (b).** Dùng pre-LN cho ổn định; vị trí mã hoá bằng sin/cos của lat/lon + embedding vùng, không dùng vị trí tuyệt đối 1D như BERT. |
| | Earthformer (cuboid attention không–thời gian) | Hợp về mặt bài toán, nhưng nặng và đói dữ liệu | Không chạy bây giờ; ghi làm hướng sau M2 |
| Mạng nhẹ | **MobileNet** (depthwise separable, inverted residual, SE, h-swish) | Tốc độ không phải nút thắt (suy luận 1,6 s/ngày trên CPU). Nhưng **depthwise kernel lớn** cho vùng nhìn rộng với ít tham số, tức là một dạng điều chuẩn. | **Mượn khối MBConv / ConvNeXt (depthwise 7×7) cho encoder M3** |
| YOLO | **DarknetConv** (Conv-BN-LeakyReLU/Mish), CSP, **SPPF** | Đầu ra hộp của YOLO không hợp: ta cần xác suất từng ô. **SPPF** (gộp max 5×5 nối tiếp 3 lần) là bản rẻ của ASPP; **CSP** (tách nửa kênh đi thẳng) giảm tham số. | SPPF làm **biến thể so sánh với ASPP** trong M1; CSP để tuỳ chọn |
| Không–thời gian | **ConvLSTM / TCN** | **Cao:** nắm được động lực vài ngày gần đây (số điểm cháy tăng dần, khô dần) | **M2:** bắt đầu bằng TCN nhân quả (rẻ); ConvLSTM và BertLayer theo thời gian làm biến thể |

## 3. Các mô hình chọn và cách custom

### Áp dụng chung cho mọi mô hình

- **Đầu vào:**
  - Cùng 141 kênh, cùng tensor trên volume Modal `wildfire-g010-data/unet_v5`, cùng cách bơm nhiễu dự báo thời tiết như v5U.
  - Không cần xuất dữ liệu mới. Riêng M2 đọc thêm `X_day[t0−13..t0]`, đã nằm sẵn trên GPU.
- **Mặt nạ biển:** mọi phép gộp (SE, ASPP-pool, LayerNorm của token) chỉ tính trên ô đất liền. Attention dùng `attention_mask` để loại token biển. Loss chỉ tính trên đất liền, như hiện tại.
- **Chuẩn hoá:** GroupNorm (8 nhóm) thay cho BatchNorm, vì batch chỉ 8 ảnh.
- **Đầu ra:**
  - 3 đầu xác suất cho 24/48/72h, như u1.
  - Thêm 3 đầu cháy mới học trên ô sạch, như u2nf. Đầu phụ này rẻ và cho đo trực tiếp KPI cháy mới.
- **Loss:**
  - BCE theo ô, như hiện tại.
  - Tuỳ chọn thêm nhánh phụ có dung sai: BCE trên nhãn đã gộp max 3×3, trọng số 0,3, nhắm vào 77% báo giả lệch một ô. Báo cáo riêng vì nó thay đổi thứ mô hình tối ưu. Chỉ số chính thức vẫn là nhãn từng ô.
- **Điều chuẩn:**
  - dropout theo nhóm kênh (ví dụ tắt cả nhóm MODIS hoặc nhóm gió với p = 0,1);
  - stochastic depth;
  - AdamW với weight decay 1e-4..1e-3;
  - EMA trọng số;
  - early stopping theo trung bình AP 3 cửa sổ trên năm tune.
- **Ghép:** giữ đúng công thức v5U, tức hồi quy logistic trên logit(L2) và logit(mạng mới), khớp trên năm tune. Chỉ thay U-Net bằng mạng mới.

### M1 — ResSE-ASPP U-Net (an toàn, chạy đầu tiên)

```
141 kênh ─► Stem 3×3 (64) ─► [ResSE ×2] ─────────────────────────────┐  148×76
                 └─► pool ─► [ResSE ×2] (128) ───────────────┐       │   74×38
                        └─► pool ─► [ResSE ×2] (256) ─► ASPP-lite ─► │   37×19
                                   rate 1,2,4,8 + gộp toàn cục (chỉ đất liền)
                        decoder U-Net (up + concat + ResSE) ◄────────┘
                 ─► khối refine dilated 1-2-4 ở độ phân giải gốc ─► 6 đầu (3 thường + 3 cháy mới)
ResSE = GN-GELU-Conv3×3-GN-GELU-Conv3×3 + SE(squeeze trên đất liền ⊕ sin/cos ngày trong năm) + residual
```

- **Tham số:** khoảng 2,5–3M.
- **Biến thể:** (a) ASPP ↔ SPPF kiểu Darknet; (b) có hoặc không có phần không gian của CBAM.
- **Giả thuyết:**
  - SE theo mùa giúp mô hình đổi cách dùng kênh giữa mùa khô và mùa mưa.
  - ASPP với gộp toàn cục cho mô hình biết bức tranh cả nước, ví dụ mùa đốt Tây Bắc đã bắt đầu.
  - Khối dilated ở độ phân giải gốc giảm lỗi lệch một ô.

### M2 — Temporal U-Net (trục thông tin mới)

```
Với mỗi ô đất liền: chuỗi 14 ngày × 16 kênh thô từ X_day[t0−13..t0]
  (ff_cnt_1d, vall_cnt_1d, modis_cnt_1d, n_viirs, t_max, rh_min, vpd13, wind_max, rain24,
   srad, swvl1, ffmc, isi, u13, v13, ndmi)
  ─► M2-a: TCN nhân quả (conv 1D dilation 1-2-4-8, 64 kênh, dùng chung cho mọi ô)
     M2-b: 2 BertLayer theo thời gian (14 token + token CLS, embedding thời gian học được,
           che các ngày nhãn không hợp lệ bằng attention_mask)
  ─► vector 32 chiều / ô ─► rải lên raster ─► nối với 141 kênh ─► U-Net (hoặc M1 nếu M1 thắng)
```

- **Tham số:** thêm khoảng 0,1M (TCN) hoặc 0,3M (BertLayer).
- **Bộ nhớ:** 8 ảnh × 2.793 ô × 14 × 16 = 5M số, rất nhẹ.
- **Giả thuyết:** các tổng hợp làm tay (ff_7d, rain_30d…) mất thông tin về **hình dạng** chuỗi, như đang tăng hay đang tắt, có mưa xen giữa hay không. Đây là nơi duy nhất kiến trúc có thể khai thác thông tin mà v5U chưa thấy. Mục tiêu là cháy tiếp diễn (60% số ca) và nhãn nhấp nháy.
- **Biến thể sau, nếu M2 thắng:** ConvLSTM 2 tầng ở mức 1/2.

### M3 — TransUNet-VN (ngữ cảnh toàn quốc)

```
141 kênh ─► encoder 3 tầng khối ConvNeXt/MBConv (depthwise 7×7, inverted bottleneck ×4, GN)
          ─► mức 1/4 (37×19): lấy 239 token có đất liền
          ─► + mã hoá vị trí sin/cos(lat, lon) + embedding 8 vùng + token CLS mang (ngày trong năm, ONI)
          ─► 2–4 BertLayer (d = 192, 4 đầu, FFN 384, pre-LN; attention_mask che biển và padding)
          ─► rải token về lưới 37×19 ─► decoder U-Net + skip ─► 6 đầu
```

- **Tham số:** khoảng 2–3,5M.
- **Tính toán:** attention trên 240 token là không đáng kể.
- **Giả thuyết:**
  - Cháy ở Việt Nam đồng bộ theo vùng (mùa đốt, đợt nắng nóng). Self-attention giữa các vùng xa nhau bắt được điều mà receptive field ~41 ô của U-Net không thấy hết.
  - Depthwise 7×7 cho vùng nhìn rộng mà vẫn ít tham số.
- Có thể dùng `transformers.BertLayer` của HuggingFace, hoặc `nn.TransformerEncoderLayer(norm_first=True)` tương đương để khỏi thêm thư viện vào image Modal.

### M4 — Wind-DCN head (chỉ chạy nếu có tín hiệu)

- **Cách làm:** thay khối cuối ở độ phân giải gốc bằng deformable conv 3×3 (`torchvision.ops.deform_conv2d`). Offset được sinh bởi một conv nhỏ từ: gió u13/v13 ngày t0 (dùng gió t0 thay vì gió ngày mai để không rò rỉ sự thật), độ dốc, độ cao, và đặc trưng ẩn.
- **Giả thuyết:** điểm lấy mẫu dịch về phía đầu gió và dọc thung lũng, giúp nhóm cháy lan sang ô bên (29% số ca, PR 0,05).
- **Điều kiện chạy:** M1–M3 cho thấy nhóm cháy lan có cải thiện, hoặc còn ngân sách. Lưu ý đặc trưng gió trong LightGBM trước đây chỉ giúp rất ít.

### M5 — SegFormer-B0 tuỳ biến (đối chứng, tuỳ chọn)

- **Cách làm:** Mix Transformer 4 tầng với patch-embed chồng lấn stride 2 (không phải 4, vì mỗi ô đã là 10 km), spatial-reduction attention có mặt nạ biển, Mix-FFN có depthwise conv, decoder MLP nhẹ.
- **Tham số:** khoảng 3,7M.
- **Mục đích:** kiểm tra xem transformer thuần có thua U-Net trên lượng dữ liệu này như dự đoán không.

## 4. Giao thức thí nghiệm (đăng ký trước)

| Giai đoạn | Việc | Chạy ở đâu | Điều kiện đi tiếp |
|---|---|---|---|
| **P0. Chuẩn bị** | Viết `33_g010_arch_zoo_modal.py`: registry `--arch unet / m1 / m2a / m2b / m3 / m4 / m5`, tách từ script 23/32 (giữ nguyên hai script cũ). Kiểm tra `--arch unet` tái tạo u1: AP tune lệch ≤ 0,005, 1 lượt fold B. | CPU máy (viết mã) + 1 lượt T4 | Tái tạo đạt |
| **P1. Sàng lọc** | Fold B, 1 seed, mỗi kiến trúc 1 lượt (thêm các biến thể của M1). Chấm bằng blend chuẩn với L2. Dùng `31_g010_newfire_eval.py` với số lần bootstrap giảm (30) để nhanh. | T4; chấm trên CPU | Loại nếu ΔPR toàn bộ < +0,002 **và** ΔPR cháy mới < +0,002 so với u1 cùng điều kiện |
| **P2. Xác nhận** | Tối đa 2 kiến trúc sống sót × fold A + B × 3 seed. So **trung bình 3 seed** với **u1 × 3 seed**. Công bằng: riêng việc lấy trung bình nhiều U-Net đã cho +0,001–0,002. Chấm bằng script 31 đầy đủ (100 lần bootstrap). | T4; chấm trên CPU | **Chấp nhận** khi đủ cả ba: (1) ΔPR toàn bộ có CI-dưới > 0 trên **cả hai fold** ở ≥ 2/3 cửa sổ; (2) ΔPR cháy mới không xấu đi có ý nghĩa; (3) độ phủ 40 khu không xấu đi có ý nghĩa. |
| **P3. Sản xuất** | Chỉ khi có mô hình được chấp nhận: train F5 × 3 seed; cập nhật `v5u_infer.py` để nạp kiến trúc mới; kiểm tra khớp; hỏi anh trước khi cập nhật `shared/`. | T4 + CPU | Anh duyệt |

**Điểm dừng sớm:** nếu sau P1 không kiến trúc nào qua ngưỡng, dừng lại và báo cáo. Kết luận khi đó là kiến trúc không còn là đòn bẩy, và chuyển hẳn sang hướng dữ liệu mới (Himawari, lịch đốt).

## 5. Ngân sách và thời gian

Ước tính theo lần chạy u1/u2nf: ~4–5 phút/fold trên T4, giá T4 trên Modal ≈ $0,6/giờ.

| Giai đoạn | Số lượt GPU | Phút/lượt (ước tính) | Tiền GPU |
|---|---|---|---|
| P0 | 1 | 5 | ~$0,05 |
| P1 | ~8 (M1 ×3 biến thể, M2-a, M2-b, M3, M4, M5) | 5–12 | ~$0,6 |
| P2 | 4 (u1 thêm 2 seed × 2 fold) + 2 kiến trúc × 6 | 5–12 | ~$1,2–1,6 |
| P3 | 3 | 8–12 | ~$0,3 |
| **Tổng** | | | **~$2,2–2,6, trần cứng $3,5** |

- **CPU máy:** sàng lọc ~20 phút cho mỗi kiến trúc; xác nhận ~80 phút cho mỗi lần đánh giá đầy đủ, chủ yếu do bootstrap.
- **Giới hạn mỗi container:** timeout 45 phút; mỗi lượt in tiến độ từng epoch.

## 6. Rủi ro và kỳ vọng thực tế

- **Mức trần:**
  - Cháy mới và cháy lan sang bị giới hạn bởi thông tin đầu vào.
  - 46% nhãn nhấp nháy đặt trần cho cả cháy tiếp diễn.
  - Kiến trúc mới chỉ dịch được vài phần nghìn đến ~1 phần trăm PR-AUC.
- **Phương sai giữa các seed** (~±0,003) có thể che mất mức tăng thật. Vì vậy P2 bắt buộc so trung bình 3 seed với 3 seed.
- **Quá khớp:** chỉ có ~3.950 ảnh. Transformer (M3, M5) dễ thua U-Net, đó cũng là thứ M5 sinh ra để kiểm tra. Năm tune được dùng cả cho early stopping lẫn khớp blend; v5U cũng làm vậy nên so sánh vẫn công bằng, nhưng con số tuyệt đối hơi lạc quan.
- **M4:** deformable conv có thể không ổn định khi train. Cách giảm rủi ro: khởi tạo offset bằng 0 và dùng learning rate riêng nhỏ hơn.
- **Không động vào mô hình đang dùng:** script 23 và 32 giữ nguyên; v5U và `shared/` không đổi trừ khi anh duyệt ở P3.

## 7. Cần anh quyết định

1. Có duyệt chạy P0 → P1 (khoảng $0,7 GPU) không?
2. Có đưa nhánh loss có dung sai 3×3 vào thử không? Nhánh này nhắm vào báo giả lệch một ô, nhưng thay đổi thứ mô hình tối ưu.
3. Có chạy M4 (Wind-DCN) và M5 (SegFormer) trong P1, hay chỉ chạy khi M1–M3 cho tín hiệu?
