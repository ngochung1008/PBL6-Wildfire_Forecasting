# Lưới 0.1° — Đánh giá và mô hình riêng cho CHÁY MỚI

*Ngày 2026-12-23. Nhãn LU (VIIRS S-NPP ∪ NOAA-20). Đánh giá trên fold A (eval 2023) và B (eval 2024); không dùng tập Test.*

## 1. Mục tiêu

Dự báo cháy mới là phần chính của dự án. Báo cáo này làm hai việc:

1. **Bước 1:** đưa chỉ số cháy mới vào bộ đánh giá, tách riêng khỏi cháy tiếp diễn.
2. **Bước 2:** thử train mô hình riêng cho cháy mới, xem có vượt được v5U không.

## 2. Định nghĩa chỉ số cháy mới (bước 1)

- **Ô sạch** tại ngày phát bản tin t0: vùng 3×3 quanh ô không có điểm cháy nào trong t0−6..t0. Đây là cùng mặt nạ mà tầng A/B đang dùng.
- **Cháy mới:** ô sạch mà có cháy trong t0+1..t0+k (k = 1/2/3 cho 24/48/72h).
- **Ô sạch 30 ngày:** điều kiện chặt hơn, vùng 3×3 sạch trong 30 ngày.
- **Cách chấm:** chỉ xét các ô sạch. Ca dương là cháy mới; ca âm là ô sạch vẫn không cháy.
  - Không trộn với ô đang cháy, vì các ô đó được xếp điểm cao một cách hợp lý và sẽ làm PR-AUC cháy mới tụt về ~0,01, như con số sai đã đưa trước đây.
- **Các chỉ số:**
  - Tỷ lệ nền, PR-AUC, lift (= PR-AUC / tỷ lệ nền), ROC-AUC.
  - Tỷ lệ bắt được và độ chính xác khi cảnh báo 1/5/10/20% số ô sạch có điểm cao nhất.
  - Độ phủ **sự kiện** cháy mới (cụm ô cháy mới liền nhau). Tính cho 40 khu tầng B (NMS trên ô sạch) và cho cả hệ thống (cảnh báo tầng A + 40 khu).
- **Mốc so sánh:** khí hậu học, tức tần suất cháy theo ô × tháng trên các năm train.
- **Mã:** [31_g010_newfire_eval.py](../ml_pipeline/06_grid010/31_g010_newfire_eval.py). Kết quả: `data/05_multimodal_fusion/g010/g010_newfire_eval.json`.

## 3. v5U trên chỉ số cháy mới

| Fold | Cửa sổ | Ca cháy mới | Tỷ lệ nền | PR-AUC v5U | PR-AUC khí hậu học | Lift | ROC-AUC | Top 5%: bắt được / chính xác | Top 10%: bắt được | Ô sạch 30 ngày: PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| A (2023) | 24h | 4,273 | 0.78% | **0.125** | 0.032 | 16.1× | 0.910 | 53% / 8.2% | 70% | 0.060 |
| A (2023) | 48h | 9,395 | 1.71% | **0.220** | 0.071 | 12.9× | 0.908 | 51% / 17.4% | 68% | 0.115 |
| A (2023) | 72h | 14,831 | 2.70% | **0.290** | 0.114 | 10.7× | 0.904 | 48% / 25.8% | 66% | 0.139 |
| B (2024) | 24h | 3,578 | 0.64% | **0.102** | 0.030 | 15.8× | 0.907 | 53% / 6.8% | 69% | 0.040 |
| B (2024) | 48h | 7,781 | 1.43% | **0.194** | 0.070 | 13.6× | 0.905 | 51% / 14.7% | 68% | 0.077 |
| B (2024) | 72h | 12,137 | 2.26% | **0.262** | 0.109 | 11.6× | 0.903 | 49% / 22.2% | 66% | 0.107 |

Độ phủ sự kiện cháy mới khi vận hành:

| Fold | Cửa sổ | Sự kiện cháy mới | Tầng A (cảnh báo/ngày) | Tầng A bắt cháy mới | 40 khu tầng B | Hệ thống A + B |
|---|---|---|---|---|---|---|
| A (2023) | 24h | 3,314 | 146 | 14% | 54.6% | 56.9% |
| A (2023) | 48h | 6,217 | 238 | 25% | 49.9% | 56.5% |
| A (2023) | 72h | 8,719 | 300 | 30% | 46.5% | 55.5% |
| B (2024) | 24h | 2,846 | 122 | 8% | 56.5% | 57.8% |
| B (2024) | 48h | 5,314 | 202 | 16% | 52.3% | 54.8% |
| B (2024) | 72h | 7,446 | 280 | 24% | 49.3% | 54.9% |

Đọc bảng:

- **v5U không đoán mò cháy mới.**
  - PR-AUC cháy mới ở 24h là 0,10–0,125, gấp ~16 lần ngẫu nhiên và 3–4 lần khí hậu học.
  - Cảnh báo 5% ô sạch bắt được ~53% số ô cháy mới, gấp đôi khí hậu học (~27%).
- **Độ chính xác thấp:** ở 24h, top 5% đúng 7–8%, tức khoảng 1/12 ô cảnh báo có cháy.
- **Tầng A** (cảnh báo theo ngưỡng F1) chỉ bắt trực tiếp 8–14% cháy mới ở 24h, vì nó tập trung vào cháy tiếp diễn.
- **Cháy mới chủ yếu được phủ nhờ 40 khu tầng B:** 55–56% sự kiện ở 24h; cả hệ thống 57–58%.

## 4. Bước 2: mô hình riêng cho cháy mới

| Ứng viên | Nội dung | Tài nguyên |
|---|---|---|
| **N0** | LightGBM chỉ train trên ô sạch, nhãn là cháy tại chính ô. Cùng 201 đặc trưng với U-cond. Ghép vào v5U trên ô sạch bằng hồi quy logistic, khớp trên năm tune. | CPU máy |
| **N** | N0 + 18 đặc trưng ignition mới ([29_g010_newfire_features.py](../ml_pipeline/06_grid010/29_g010_newfire_features.py)): cháy theo vành 2–25 ô; số cháy mới gần đây trong bán kính 6/12/25 ô, trong tỉnh, trong vùng; xu hướng; lịch sử cháy mới cùng mùa các năm trước; số ngày từ lần cháy gần nhất trong vùng. | CPU máy |
| **v5Ui** | v5U dựng lại với 18 đặc trưng ignition trong cả hai thành phần LightGBM, ghép lại với U-Net cũ. | CPU máy |
| **UN** | U-Net mới, bản sao của U-Net v5U thêm 3 đầu ra cháy mới chỉ học trên ô sạch ([32_g010_newfire_unet_modal.py](../ml_pipeline/06_grid010/32_g010_newfire_unet_modal.py)). Ghép vào v5U trên ô sạch. | Modal T4, ~4 phút/fold |

Ghi chú: [30_g010_newfire_train.py](../ml_pipeline/06_grid010/30_g010_newfire_train.py) dùng lại trình train của v5 mà không sửa gì; 24 lượt LightGBM mất ~50 phút trên CPU.

**Chẩn đoán từng thành phần trên cháy mới 24h** (PR-AUC trên ô sạch):

| Fold | LightGBM U-cond | LightGBM U-2018 | N0 (chỉ ô sạch) | U-Net v5U | U-Net đầu cháy mới (UN) | v5U |
|---|---|---|---|---|---|---|
| A (2023) | 0,103 | 0,104 | 0,105 | **0,120** | 0,116 | 0,125 |
| B (2024) | 0,085 | 0,083 | 0,083 | **0,100** | 0,094 | 0,102 |

Ở cháy mới, U-Net (mô hình không gian) là thành phần mạnh nhất. Chuyên biệt hoá, dù với LightGBM hay U-Net, đều không vượt được nó.

**So với v5U** (bootstrap ghép cặp theo ngày, 100 lần; khoảng 95%; ✅ = chắc chắn tốt hơn, ❌ = chắc chắn kém hơn, ≈ = không phân biệt được):

| Ứng viên | Fold | Cửa sổ | Δ PR-AUC cháy mới | Δ độ phủ 40 khu (điểm %) | Δ độ phủ hệ thống (điểm %) | Δ PR-AUC toàn bộ |
|---|---|---|---|---|---|---|
| N0: LightGBM chỉ ô sạch | A | 24h | +0.0010 [+0.0001; +0.0022] ✅ | +0.5 [+0.1; +0.9] ✅ | +0.5 [+0.1; +1.0] ✅ | +0.0001 [+0.0000; +0.0002] ≈ |
| N0: LightGBM chỉ ô sạch | A | 48h | +0.0000 [-0.0009; +0.0011] ≈ | +0.2 [-0.2; +0.6] ≈ | -0.3 [-0.7; +0.0] ≈ | -0.0001 [-0.0002; +0.0001] ≈ |
| N0: LightGBM chỉ ô sạch | A | 72h | +0.0004 [-0.0007; +0.0017] ≈ | +0.0 [-0.4; +0.4] ≈ | -0.0 [-0.4; +0.3] ≈ | -0.0001 [-0.0003; +0.0002] ≈ |
| N0: LightGBM chỉ ô sạch | B | 24h | -0.0001 [-0.0006; +0.0006] ≈ | +0.0 [-0.4; +0.5] ≈ | -0.0 [-0.4; +0.5] ≈ | +0.0001 [+0.0000; +0.0002] ≈ |
| N0: LightGBM chỉ ô sạch | B | 48h | +0.0001 [-0.0004; +0.0005] ≈ | -0.1 [-0.4; +0.2] ≈ | +0.6 [+0.2; +0.8] ✅ | +0.0001 [-0.0001; +0.0002] ≈ |
| N0: LightGBM chỉ ô sạch | B | 72h | +0.0003 [-0.0002; +0.0007] ≈ | +0.1 [-0.1; +0.3] ≈ | +0.4 [+0.1; +0.6] ✅ | +0.0001 [-0.0001; +0.0004] ≈ |
| N: N0 + 18 đặc trưng ignition | A | 24h | +0.0006 [-0.0005; +0.0019] ≈ | +0.5 [+0.1; +1.0] ✅ | +0.5 [+0.2; +1.0] ✅ | +0.0001 [-0.0000; +0.0002] ≈ |
| N: N0 + 18 đặc trưng ignition | A | 48h | +0.0002 [-0.0010; +0.0016] ≈ | +0.3 [-0.1; +0.7] ≈ | -0.1 [-0.5; +0.2] ≈ | -0.0000 [-0.0002; +0.0001] ≈ |
| N: N0 + 18 đặc trưng ignition | A | 72h | +0.0003 [-0.0008; +0.0015] ≈ | -0.1 [-0.4; +0.3] ≈ | +0.0 [-0.3; +0.4] ≈ | -0.0001 [-0.0004; +0.0001] ≈ |
| N: N0 + 18 đặc trưng ignition | B | 24h | +0.0000 [-0.0006; +0.0006] ≈ | -0.0 [-0.5; +0.4] ≈ | -0.1 [-0.6; +0.4] ≈ | +0.0001 [+0.0000; +0.0002] ≈ |
| N: N0 + 18 đặc trưng ignition | B | 48h | +0.0001 [-0.0006; +0.0007] ≈ | +0.1 [-0.3; +0.3] ≈ | +0.7 [+0.4; +1.0] ✅ | +0.0001 [-0.0001; +0.0002] ≈ |
| N: N0 + 18 đặc trưng ignition | B | 72h | +0.0003 [-0.0002; +0.0009] ≈ | +0.2 [-0.1; +0.4] ≈ | +0.2 [-0.1; +0.4] ≈ | +0.0002 [-0.0000; +0.0004] ≈ |
| v5Ui: v5U với đặc trưng ignition | A | 24h | +0.0006 [-0.0004; +0.0015] ≈ | +0.0 [-0.4; +0.5] ≈ | -0.2 [-0.6; +0.3] ≈ | +0.0000 [-0.0003; +0.0004] ≈ |
| v5Ui: v5U với đặc trưng ignition | A | 48h | +0.0006 [-0.0003; +0.0014] ≈ | +0.0 [-0.3; +0.4] ≈ | -0.6 [-0.9; -0.2] ❌ | -0.0002 [-0.0004; +0.0001] ≈ |
| v5Ui: v5U với đặc trưng ignition | A | 72h | +0.0001 [-0.0005; +0.0006] ≈ | -0.1 [-0.4; +0.1] ≈ | -0.5 [-0.8; -0.2] ❌ | +0.0002 [-0.0000; +0.0003] ≈ |
| v5Ui: v5U với đặc trưng ignition | B | 24h | +0.0005 [-0.0003; +0.0010] ≈ | +0.0 [-0.5; +0.4] ≈ | +0.2 [-0.4; +0.6] ≈ | +0.0002 [-0.0002; +0.0004] ≈ |
| v5Ui: v5U với đặc trưng ignition | B | 48h | +0.0002 [-0.0007; +0.0010] ≈ | -0.1 [-0.5; +0.2] ≈ | +0.2 [-0.3; +0.6] ≈ | -0.0000 [-0.0003; +0.0002] ≈ |
| v5Ui: v5U với đặc trưng ignition | B | 72h | +0.0003 [-0.0004; +0.0008] ≈ | -0.1 [-0.3; +0.3] ≈ | +0.3 [-0.0; +0.7] ≈ | -0.0001 [-0.0003; +0.0001] ≈ |
| v5Ui + N | A | 24h | +0.0009 [-0.0005; +0.0025] ≈ | +0.1 [-0.3; +0.6] ≈ | +0.1 [-0.3; +0.7] ≈ | +0.0001 [-0.0003; +0.0005] ≈ |
| v5Ui + N | A | 48h | +0.0007 [-0.0005; +0.0025] ≈ | +0.2 [-0.2; +0.5] ≈ | -0.2 [-0.6; +0.2] ≈ | -0.0002 [-0.0005; +0.0001] ≈ |
| v5Ui + N | A | 72h | +0.0003 [-0.0011; +0.0016] ≈ | -0.0 [-0.4; +0.4] ≈ | +0.3 [+0.0; +0.6] ✅ | +0.0000 [-0.0003; +0.0004] ≈ |
| v5Ui + N | B | 24h | +0.0004 [-0.0006; +0.0012] ≈ | +0.2 [-0.4; +0.8] ≈ | +0.2 [-0.4; +0.8] ≈ | +0.0003 [-0.0001; +0.0006] ≈ |
| v5Ui + N | B | 48h | +0.0002 [-0.0008; +0.0010] ≈ | +0.1 [-0.4; +0.4] ≈ | +0.1 [-0.3; +0.5] ≈ | +0.0001 [-0.0003; +0.0004] ≈ |
| v5Ui + N | B | 72h | +0.0004 [-0.0004; +0.0012] ≈ | -0.2 [-0.5; +0.2] ≈ | +0.3 [-0.1; +0.6] ≈ | +0.0001 [-0.0002; +0.0003] ≈ |
| UN: U-Net đầu cháy mới | A | 24h | +0.0016 [+0.0002; +0.0027] ✅ | +0.6 [+0.1; +1.3] ✅ | +0.6 [-0.0; +1.3] ≈ | +0.0002 [+0.0001; +0.0003] ✅ |
| UN: U-Net đầu cháy mới | A | 48h | +0.0021 [+0.0011; +0.0032] ✅ | +0.3 [-0.2; +0.7] ≈ | -0.3 [-0.9; +0.1] ≈ | +0.0002 [+0.0001; +0.0003] ✅ |
| UN: U-Net đầu cháy mới | A | 72h | +0.0016 [+0.0004; +0.0026] ✅ | +0.0 [-0.3; +0.4] ≈ | -0.5 [-0.9; -0.1] ❌ | +0.0001 [-0.0000; +0.0003] ≈ |
| UN: U-Net đầu cháy mới | B | 24h | +0.0016 [-0.0000; +0.0030] ≈ | -0.1 [-0.9; +0.6] ≈ | +0.0 [-0.8; +0.8] ≈ | +0.0002 [+0.0001; +0.0004] ✅ |
| UN: U-Net đầu cháy mới | B | 48h | +0.0026 [+0.0005; +0.0044] ✅ | +0.3 [-0.1; +0.7] ≈ | +0.4 [-0.1; +0.7] ≈ | +0.0003 [-0.0000; +0.0005] ≈ |
| UN: U-Net đầu cháy mới | B | 72h | +0.0042 [+0.0014; +0.0061] ✅ | +0.4 [-0.1; +0.8] ≈ | +0.1 [-0.4; +0.5] ≈ | +0.0005 [+0.0001; +0.0009] ✅ |
| UN + N | A | 24h | +0.0023 [+0.0010; +0.0033] ✅ | +0.4 [-0.3; +1.2] ≈ | +0.4 [-0.3; +1.2] ≈ | +0.0002 [+0.0001; +0.0003] ✅ |
| UN + N | A | 48h | +0.0023 [+0.0011; +0.0041] ✅ | +0.6 [+0.1; +1.1] ✅ | +0.2 [-0.3; +0.7] ≈ | +0.0002 [-0.0001; +0.0004] ≈ |
| UN + N | A | 72h | +0.0019 [+0.0004; +0.0032] ✅ | +0.2 [-0.3; +0.7] ≈ | -0.1 [-0.6; +0.4] ≈ | +0.0001 [-0.0002; +0.0003] ≈ |
| UN + N | B | 24h | +0.0014 [-0.0001; +0.0026] ≈ | +0.0 [-0.9; +0.8] ≈ | +0.2 [-0.8; +1.1] ≈ | +0.0002 [+0.0001; +0.0004] ✅ |
| UN + N | B | 48h | +0.0024 [+0.0006; +0.0041] ✅ | +0.4 [-0.2; +0.8] ≈ | +0.4 [-0.0; +0.8] ≈ | +0.0003 [+0.0000; +0.0005] ≈ |
| UN + N | B | 72h | +0.0042 [+0.0013; +0.0061] ✅ | +0.3 [-0.2; +0.9] ≈ | +0.3 [-0.1; +0.7] ≈ | +0.0005 [+0.0001; +0.0009] ✅ |

## 5. Kết luận

1. **Không ứng viên nào tạo khác biệt có ý nghĩa thực tế.**
   - Tốt nhất là **UN** (U-Net đầu cháy mới): PR-AUC cháy mới +0,0016..+0,0042, có ý nghĩa thống kê ở 5/6 cấu hình. Đó chỉ là +1–2% tương đối.
   - Độ phủ 40 khu thay đổi trong khoảng ±0,6 điểm %, phần lớn không phân biệt được với 0.
   - Đặc trưng ignition và LightGBM chỉ train trên ô sạch gần như không thêm gì (Δ ≈ 0).
2. **Không có lỗi mô hình ở phần cháy mới.** Giới hạn nằm ở thông tin đầu vào. Cháy mới ở Việt Nam phần lớn do người đốt. Thời tiết, nhiên liệu, lịch sử và bối cảnh không gian chỉ cho biết vùng nào, mùa nào dễ cháy, không cho biết ô nào, ngày nào bị đốt. v5U đã khai thác gần hết phần thông tin này.
3. **Khuyến nghị:**
   - Giữ nguyên v5U, không đưa ứng viên mới vào sản xuất: lợi ích quá nhỏ so với độ phức tạp thêm và việc phải train lại cho fold F5.
   - Dùng chỉ số ở mục 2 làm KPI cháy mới chính thức, báo cáo cạnh PR-AUC tổng.
4. **Muốn cải thiện cháy mới thật sự thì cần nguồn dữ liệu mới, không phải mô hình mới:**
   - vệ tinh địa tĩnh Himawari-9 (điểm cháy mỗi 10 phút, phát hiện sớm trong ngày);
   - dữ liệu hoạt động con người theo ngày, như lịch đốt nương rẫy, mùa vụ thu hoạch theo tỉnh, báo cáo kiểm lâm;
   - phát bản tin sau lượt quét đêm.

## 6. Tệp và chi phí

- **Đặc trưng:** `data/v5/cube/ignfeat_lu/` (18 mảng; dựng trong ~80 giây trên CPU).
- **Lượt LightGBM:** `data/05_multimodal_fusion/g010/runs_newfire{_foldA}_lu/`.
- **U-Net:** `data/05_multimodal_fusion/g010/runs_unet/u2nf_{A,B}.{pkl,pt}`.
- **Log:** `data/05_multimodal_fusion/g010/logs_newfire/`.
- **Chi phí Modal:** ~$0,1 (smoke + 2 fold × ~4 phút T4).
- **Thời gian CPU:** train ~50 phút; đánh giá ~83 phút, chủ yếu do bootstrap.
- `shared/` và mô hình v5U không bị thay đổi.
