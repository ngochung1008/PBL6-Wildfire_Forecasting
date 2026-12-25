# Lưới 0,1° — Thử dự báo dài hạn kiểu FireCastNet (25/12/2026)

Ý tưởng lấy từ FireCastNet (arXiv 2502.01550): dự báo theo bước 8 ngày, tầm xa tới khoảng 6 tháng.

- **Phạm vi:** fold A (đánh giá 2023) và fold B (đánh giá 2024). Không đụng Test 2025–26.
- **Chi phí:**
  - CPU máy khoảng 30 phút.
  - Modal ≈ $0,23 cho 4 mạng, 2–5 phút mỗi mạng (tổng v8 trong ngày là $2,80).

## 0. Tóm tắt

- **Dự báo dài hạn làm được, nhưng phần hơn so với "khí hậu cháy" (mùa cháy trung bình của từng ô) giảm rất nhanh theo tầm.**

  | Tầm | LightGBM − khí hậu cháy (PR-AUC) | Skill so với khí hậu |
  |---|---|---|
  | 1–8 ngày | +0,034..+0,039 | 9–10% |
  | 9–16 ngày | +0,015..+0,021 | 4–6% |
  | ~1 tháng | +0,010..+0,019 | 3–5% |
  | 2–6 tháng | +0,005..+0,010 | 2–3% |

  Khoảng tin cậy luôn > 0, nhưng từ 2 tháng trở đi mô hình gần như chỉ còn là mùa cháy trung bình.
- **Mạng nơ-ron (GNN kiểu FireCastNet, U-Net) không thắng ổn định:**
  - Mạng đứng riêng luôn kém hoặc bằng LightGBM.
  - Ghép mạng với LightGBM có hơn một chút (+0,002..+0,006) nhưng không nhất quán:
    - fold A: LGB+U-Net hơn LGB ở mọi tầm (CI > 0), còn LGB+GNN thì không;
    - fold B: LGB+GNN hơn ở 1–16 ngày, ~1 tháng và ~3 tháng, còn LGB+U-Net thì âm ở ~6 tháng.
  - Không bản ghép nào hơn ở cả 2 fold × mọi tầm.
  - Khác với bài toán 1–3 ngày, nơi GNN thắng ở cả 2 fold.
- **ENSO gần như không giúp, kể cả ở tầm 3–6 tháng:**
  - Bỏ ENSO làm PR thay đổi −0,0025..+0,0017.
  - Tỷ trọng gain của ENSO chỉ 0,2–1,8%.
- **Đề xuất:**
  - Nếu cần sản phẩm "triển vọng 1–2 tuần" thì LightGBM j1–j2 là đáng làm (skill 4–10%).
  - Triển vọng 1–6 tháng thì dùng thẳng khí hậu cháy của ô (có thể kèm LightGBM). Mạng nơ-ron chỉ thêm ≤ +0,006 và không ổn định.
  - Không nên đầu tư thêm GPU cho hướng này.

## 1. Thiết kế

| Mục | Cách làm |
|---|---|
| Mục tiêu | Có cháy (nhãn LU) trong ô ở **khối 8 ngày thứ j** sau ngày dự báo t0: ngày t0+8(j−1)+1 .. t0+8j |
| Các tầm | j = 1 (1–8 ngày), 2 (9–16), 4 (25–32, ~1 tháng), 8 (57–64, ~2 tháng), 12 (89–96, ~3 tháng), 24 (185–192, ~6 tháng) |
| Đầu vào | Chỉ thứ biết được tại t0, **không có dự báo thời tiết**: |
| | – đặc trưng trạng thái của A_new tại t0 (lịch sử cháy, thời tiết và hạn hán đến t0, đất, MODIS, gió, ENSO, hoạt động vùng); |
| | – lịch và khí hậu LOYO ở giữa khối mục tiêu; |
| | – khí hậu cháy của khối W_clim_block = 1 − Π(1 − clim_ff) trên 8 ngày; |
| | – số vệ tinh VIIRS theo lịch. |
| Chia giai đoạn | Một dòng thuộc giai đoạn P khi **cả khối mục tiêu nằm trong P**, nên dòng train không bao giờ thấy nhãn sau mốc kết thúc train. t0 lấy cách 2 ngày một lần, mọi ô. |
| Mô hình | **LGB:** 1 LightGBM cho mỗi tầm và mỗi fold (script 54, CPU). |
| | **GNN / U-Net:** script 48 chế độ `:lr` (Modal T4). Mỗi mạng có 6 đầu ra (một đầu cho mỗi tầm), thay 3 kênh khí hậu ngày bằng 6 kênh khí hậu khối, bỏ kênh dự báo; seed 1. |
| | **LGB+GNN:** ghép logit trên tune như E9. |
| Mốc so sánh | **CLIM** = W_clim_block (mùa cháy trung bình của ô). **PERS** = ff_rate_365d (tần suất cháy năm qua của ô). |
| Chấm điểm | PR-AUC từng ô và 3×3. Skill = (AP − AP_CLIM)/(1 − AP_CLIM). Precision/recall ở ngưỡng F1 sau isotonic trên tune. Bootstrap theo ngày, 200 lần. |

**Lưu ý về dừng sớm của LightGBM:**

- Ở tầm dài, AP trên năm tune đạt đỉnh rất sớm (20–60 vòng ở fold B), trong khi AP trên năm eval vẫn tăng đến ~300 vòng (thêm khoảng +0,004 ở ~1 tháng).
- Em giữ cách làm trung thực (dừng theo tune), nên số LGB ở đây hơi thấp hơn thực tế.
- Dừng sớm theo AP (`first_metric_only`), không theo logloss.

## 2. PR-AUC theo tầm và chênh lệch

Tỷ lệ dương của khối 8 ngày là 17,0% (fold A) và 17,5% (fold B). Theo luật 3×3 là khoảng 40%.

**PR-AUC chấm từng ô** (chữ **đậm** = cao nhất trong hàng)

| Fold | Tầm | CLIM | PERS | LGB | GNN | U-Net | LGB+GNN | LGB+U-Net | LGB+GNN+U-Net |
|---|---|---|---|---|---|---|---|---|---|
| A (2023) | 1–8 ngày | 0,5859 | 0,3051 | 0,6262 | 0,6172 | 0,6128 | 0,6235 | **0,6296** | 0,6263 |
|  | 9–16 ngày | 0,5859 | 0,3013 | 0,6088 | 0,6027 | 0,6030 | 0,6063 | **0,6143** | 0,6090 |
|  | ~1 tháng | 0,5859 | 0,2941 | 0,6062 | 0,5971 | 0,5917 | 0,6039 | **0,6086** | 0,6057 |
|  | ~2 tháng | 0,5859 | 0,2879 | 0,5928 | 0,5891 | 0,5803 | 0,5924 | **0,5983** | 0,5943 |
|  | ~3 tháng | 0,5859 | 0,2905 | 0,5929 | 0,5865 | 0,5774 | 0,5939 | **0,5975** | **0,5975** |
|  | ~6 tháng | 0,5859 | 0,3211 | 0,5935 | 0,5872 | 0,5751 | 0,5941 | **0,5952** | 0,5946 |
| B (2024) | 1–8 ngày | 0,6263 | 0,3455 | 0,6610 | 0,6582 | 0,6431 | 0,6635 | 0,6634 | **0,6645** |
|  | 9–16 ngày | 0,6263 | 0,3446 | 0,6422 | 0,6433 | 0,6269 | 0,6468 | 0,6452 | **0,6476** |
|  | ~1 tháng | 0,6263 | 0,3424 | 0,6368 | 0,6391 | 0,6209 | 0,6419 | 0,6389 | **0,6421** |
|  | ~2 tháng | 0,6263 | 0,3364 | **0,6357** | 0,6292 | 0,6128 | 0,6341 | **0,6357** | 0,6344 |
|  | ~3 tháng | 0,6263 | 0,3334 | 0,6337 | 0,6333 | 0,6042 | **0,6379** | 0,6334 | 0,6377 |
|  | ~6 tháng | 0,6263 | 0,3367 | **0,6368** | 0,6342 | 0,6065 | **0,6368** | 0,6344 | 0,6350 |

**PR-AUC chấm 3×3** (chữ **đậm** = cao nhất trong hàng)

| Fold | Tầm | CLIM | PERS | LGB | GNN | U-Net | LGB+GNN | LGB+U-Net | LGB+GNN+U-Net |
|---|---|---|---|---|---|---|---|---|---|
| A (2023) | 1–8 ngày | 0,7891 | 0,5826 | 0,8294 | 0,8197 | 0,8290 | 0,8249 | **0,8341** | 0,8277 |
|  | 9–16 ngày | 0,7891 | 0,5808 | 0,8195 | 0,8104 | 0,8181 | 0,8138 | **0,8237** | 0,8160 |
|  | ~1 tháng | 0,7891 | 0,5770 | 0,8207 | 0,8103 | 0,8091 | 0,8165 | **0,8213** | 0,8176 |
|  | ~2 tháng | 0,7891 | 0,5736 | 0,8146 | 0,8129 | 0,8017 | 0,8146 | **0,8155** | 0,8150 |
|  | ~3 tháng | 0,7891 | 0,5760 | 0,8162 | 0,8141 | 0,8003 | **0,8179** | 0,8171 | 0,8178 |
|  | ~6 tháng | 0,7891 | 0,6059 | 0,8173 | 0,8081 | 0,8133 | 0,8149 | **0,8200** | 0,8158 |
| B (2024) | 1–8 ngày | 0,8045 | 0,5954 | 0,8512 | 0,8469 | 0,8271 | **0,8515** | 0,8495 | 0,8505 |
|  | 9–16 ngày | 0,8045 | 0,5948 | 0,8290 | 0,8347 | 0,8130 | **0,8355** | 0,8279 | 0,8337 |
|  | ~1 tháng | 0,8045 | 0,5935 | 0,8297 | 0,8334 | 0,8105 | **0,8348** | 0,8264 | 0,8319 |
|  | ~2 tháng | 0,8045 | 0,5898 | **0,8316** | 0,8271 | 0,8173 | 0,8305 | 0,8314 | 0,8309 |
|  | ~3 tháng | 0,8045 | 0,5881 | 0,8273 | 0,8276 | 0,8246 | 0,8306 | 0,8328 | **0,8356** |
|  | ~6 tháng | 0,8045 | 0,5888 | 0,8305 | 0,8331 | 0,8260 | 0,8343 | 0,8354 | **0,8372** |

**Chênh lệch PR-AUC chấm từng ô [CI 95%]** (✓ = CI nằm hẳn trên 0, ✗ = hẳn dưới 0)

| Fold | Tầm | LGB − CLIM | GNN − LGB | LGB+GNN − LGB | LGB+U-Net − LGB | LGB+GNN+U-Net − LGB | LGB − LGB không ENSO |
|---|---|---|---|---|---|---|---|
| A | 1–8 ngày | +0,0387 [+0,0305; +0,0481] ✓ | -0,0089 [-0,0131; -0,0040] ✗ | -0,0026 [-0,0059; +0,0008] | +0,0034 [+0,0017; +0,0052] ✓ | +0,0001 [-0,0033; +0,0034] | -0,0025 [-0,0043; -0,0005] ✗ |
|  | 9–16 ngày | +0,0214 [+0,0171; +0,0262] ✓ | -0,0060 [-0,0096; -0,0026] ✗ | -0,0026 [-0,0057; +0,0002] | +0,0055 [+0,0038; +0,0071] ✓ | +0,0002 [-0,0031; +0,0030] | -0,0015 [-0,0035; +0,0004] |
|  | ~1 tháng | +0,0188 [+0,0150; +0,0227] ✓ | -0,0090 [-0,0131; -0,0050] ✗ | -0,0023 [-0,0049; +0,0002] | +0,0023 [+0,0010; +0,0037] ✓ | -0,0005 [-0,0029; +0,0017] | +0,0014 [-0,0002; +0,0027] |
|  | ~2 tháng | +0,0054 [+0,0007; +0,0113] ✓ | -0,0036 [-0,0082; -0,0002] ✗ | -0,0004 [-0,0043; +0,0024] | +0,0055 [+0,0035; +0,0074] ✓ | +0,0015 [-0,0022; +0,0042] | +0,0000 [-0,0023; +0,0024] |
|  | ~3 tháng | +0,0055 [+0,0002; +0,0111] ✓ | -0,0063 [-0,0107; -0,0021] ✗ | +0,0010 [-0,0003; +0,0023] | +0,0046 [+0,0031; +0,0061] ✓ | +0,0046 [+0,0028; +0,0065] ✓ | -0,0011 [-0,0044; +0,0025] |
|  | ~6 tháng | +0,0060 [+0,0024; +0,0103] ✓ | -0,0061 [-0,0118; -0,0011] ✗ | +0,0006 [-0,0030; +0,0038] | +0,0017 [+0,0010; +0,0024] ✓ | +0,0011 [-0,0025; +0,0043] | +0,0002 [-0,0028; +0,0033] |
| B | 1–8 ngày | +0,0337 [+0,0289; +0,0397] ✓ | -0,0027 [-0,0059; +0,0006] | +0,0025 [+0,0009; +0,0041] ✓ | +0,0024 [+0,0014; +0,0034] ✓ | +0,0035 [+0,0020; +0,0051] ✓ | -0,0017 [-0,0037; +0,0002] |
|  | 9–16 ngày | +0,0150 [+0,0120; +0,0182] ✓ | +0,0011 [-0,0025; +0,0056] | +0,0045 [+0,0023; +0,0077] ✓ | +0,0030 [+0,0013; +0,0053] ✓ | +0,0053 [+0,0031; +0,0087] ✓ | -0,0014 [-0,0024; -0,0005] ✗ |
|  | ~1 tháng | +0,0095 [+0,0073; +0,0123] ✓ | +0,0024 [-0,0004; +0,0066] | +0,0051 [+0,0031; +0,0080] ✓ | +0,0021 [+0,0004; +0,0042] ✓ | +0,0053 [+0,0034; +0,0083] ✓ | -0,0012 [-0,0021; -0,0004] ✗ |
|  | ~2 tháng | +0,0084 [+0,0064; +0,0107] ✓ | -0,0063 [-0,0100; -0,0030] ✗ | -0,0016 [-0,0044; +0,0009] | +0,0001 [-0,0011; +0,0017] | -0,0013 [-0,0038; +0,0008] | +0,0017 [+0,0009; +0,0025] ✓ |
|  | ~3 tháng | +0,0064 [+0,0049; +0,0080] ✓ | -0,0002 [-0,0036; +0,0033] | +0,0042 [+0,0022; +0,0065] ✓ | -0,0003 [-0,0031; +0,0028] | +0,0040 [+0,0014; +0,0068] ✓ | +0,0007 [-0,0006; +0,0016] |
|  | ~6 tháng | +0,0095 [+0,0081; +0,0109] ✓ | -0,0025 [-0,0047; -0,0004] ✗ | +0,0001 [-0,0015; +0,0017] | -0,0023 [-0,0042; -0,0007] ✗ | -0,0018 [-0,0041; +0,0004] | +0,0015 [+0,0006; +0,0022] ✓ |

**3×3 — chênh lệch so với LGB**

| Fold | Tầm | LGB − CLIM | LGB+GNN − LGB | LGB+U-Net − LGB | LGB+GNN+U-Net − LGB |
|---|---|---|---|---|---|
| A | 1–8 ngày | +0,0301 ✓ | -0,0045 ✗ | +0,0047 ✓ | -0,0017 |
|  | 9–16 ngày | +0,0203 ✓ | -0,0057 ✗ | +0,0042 ✓ | -0,0035 ✗ |
|  | ~1 tháng | +0,0215 ✓ | -0,0042 ✗ | +0,0006 | -0,0031 ✗ |
|  | ~2 tháng | +0,0154 ✓ | +0,0000 | +0,0009 | +0,0004 |
|  | ~3 tháng | +0,0170 ✓ | +0,0017 ✓ | +0,0009 | +0,0016 ✓ |
|  | ~6 tháng | +0,0180 ✓ | -0,0024 | +0,0027 ✓ | -0,0014 |
| B | 1–8 ngày | +0,0386 ✓ | +0,0003 | -0,0017 ✗ | -0,0007 |
|  | 9–16 ngày | +0,0164 ✓ | +0,0065 ✓ | -0,0011 | +0,0047 ✓ |
|  | ~1 tháng | +0,0170 ✓ | +0,0052 ✓ | -0,0032 ✗ | +0,0022 ✓ |
|  | ~2 tháng | +0,0190 ✓ | -0,0011 | -0,0002 | -0,0007 |
|  | ~3 tháng | +0,0147 ✓ | +0,0033 ✓ | +0,0055 ✓ | +0,0083 ✓ |
|  | ~6 tháng | +0,0178 ✓ | +0,0038 ✓ | +0,0049 ✓ | +0,0068 ✓ |

Trọng số ghép LGB+U-Net (a_lgb, b_unet, c), tham khảo: A 1–8 ngày [0.5985, 0.2954, -0.3529]; A ~6 tháng [0.6383, 0.1662, -0.5624]; B 1–8 ngày [0.7491, 0.2937, 0.1169]; B ~6 tháng [0.7602, 0.4304, 0.3807]

"LGB − LGB không ENSO" > 0 nghĩa là ENSO có ích.

## 3. Precision / recall ở ngưỡng F1 (LGB so với CLIM)

| Fold | Tầm | LGB P / R | CLIM P / R | LGB P / R 3×3 | Ô báo/ngày LGB (CLIM) |
|---|---|---|---|---|---|
| A | 1–8 ngày | 0,527 / 0,637 | 0,504 / 0,587 | 0,886 / 0,842 | 573 (553) |
| | ~1 tháng | 0,512 / 0,614 | 0,504 / 0,587 | 0,873 / 0,830 | 568 (553) |
| | ~6 tháng | 0,509 / 0,591 | 0,504 / 0,587 | 0,871 / 0,799 | 551 (553) |
| B | 1–8 ngày | 0,512 / 0,718 | 0,502 / 0,668 | 0,896 / 0,889 | 685 (650) |
| | ~1 tháng | 0,495 / 0,707 | 0,502 / 0,668 | 0,866 / 0,890 | 699 (650) |
| | ~6 tháng | 0,496 / 0,700 | 0,502 / 0,668 | 0,868 / 0,884 | 690 (650) |

**Diễn giải:**

- Ở ngưỡng F1, một khối 8 ngày báo khoảng 550–700 ô (20–25% số ô), vì 17% số ô-khối có cháy.
- Một bản "triển vọng dài hạn" vì vậy chỉ hợp để khoanh vùng mùa cháy, không phải để cảnh báo từng ô.

## 4. Mô hình dựa vào gì (tỷ trọng gain của LightGBM, fold B)

| Nhóm đặc trưng | 1–8 ngày | ~1 tháng | ~3 tháng | ~6 tháng |
|---|---|---|---|---|
| Khí hậu cháy / lịch của khối mục tiêu | 52% | 81% | 86% | 81% |
| Lịch sử cháy của ô | 35% | 13% | 8% | 11% |
| Thời tiết / hạn hán / thảm thực vật tại t0 | 8% | 3% | 2% | 3% |
| Tĩnh (rừng, địa hình, dân cư) | 3% | 2% | 3% | 4% |
| ENSO | 0,9% | 0,4% | 0,5% | 0,5% |

Càng xa, mô hình càng quay về mùa cháy trung bình. Thông tin hạn hán và ENSO ở thời điểm t0 không đủ để dời mùa cháy của từng ô một cách đáng kể.

## 5. So với FireCastNet

| | FireCastNet (SeasFire, 0,25°, toàn cầu) | Project (VN, 0,1°) |
|---|---|---|
| Suy giảm theo tầm | AUPRC 0,641 → 0,633 (8 ngày → 6 tháng) | LGB 0,661 → 0,637 (fold B), 0,626 → 0,594 (fold A) |
| Kiến trúc | GNN kiểu GraphCast hơn ConvLSTM | GNN/U-Net không hơn LightGBM khi đứng riêng; ghép thêm +0,002..+0,006 nhưng không nhất quán giữa 2 fold |
| Mốc khí hậu | Không báo cáo riêng | Khí hậu cháy đã đạt 0,586 / 0,626; phần mô hình thêm chỉ +0,005..+0,039 |

Bài báo cho thấy "suy giảm chậm" chủ yếu vì phần lớn độ chính xác ở tầm dài đến từ chu kỳ mùa. Project xác nhận điều này khi tách riêng mốc khí hậu.

## 6. File

| File | Nội dung |
|---|---|
| `ml_pipeline/06_grid010/54_g010_longrange_lgb.py` | LightGBM dài hạn theo khối 8 ngày, mỗi tầm × fold (`--drop enso` để bỏ ENSO) |
| `ml_pipeline/06_grid010/48_g010_v8_zoo_modal.py` | Thêm chế độ `:lr` (6 đầu ra theo tầm, không kênh dự báo) |
| `ml_pipeline/06_grid010/55_g010_longrange_eval.py` | Ghép và chấm CLIM / PERS / LGB / GNN / U-Net / 3 bản ghép, chấm từng ô và 3×3, bootstrap |
| `data/05_multimodal_fusion/g010/runs_lr/`, `runs_v8/{gnn,unet}_lr_{A,B}.*` | Dự đoán |
| `g010_longrange_lgb_{A,B}.json`, `g010_longrange_eval.json` | Kết quả |
