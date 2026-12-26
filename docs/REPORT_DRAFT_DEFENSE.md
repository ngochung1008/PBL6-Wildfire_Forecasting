# BẢN THẢO TÀI LIỆU BÁO CÁO & PHẢN BIỆN HỘI ĐỒNG — DỰ ÁN VNFIRE

> **Mục đích:** Tài liệu tổng hợp phương pháp, số liệu kiểm định chuẩn hóa và định hướng phản biện cho buổi bảo vệ đồ án PBL6 (`PBL6-Wildfire_Forecasting`).  
> **Nguồn số liệu chính:** `reports/v6/stage2/eval_summary_canonical.json` (chốt ngày 23/12/2026), kết hợp tài liệu chẩn đoán `reports/v6/STAGE1_DIAGNOSIS.md`, `reports/v6/stage2/STAGE2_D0_D2.md`.  
> **Nguồn bổ sung:** so sánh Kiểm lâm theo tháng `reports/v6/stage2/compare_kiemlam_nwp.json`; trợ lý hỏi đáp `docs/chat/STAGE1_DESIGN.md`, `STAGE3_REPORT.md`, `STAGE4_REPORT.md`; đối chiếu mô hình tham khảo `COMPARE_SHARED2.md`, `compare_data.json` và `_union_study/UNION_STUDY.md` (lưu ngoài kho mã). Số liệu cập nhật đến ngày 26/12/2026.

---

## 1. Tổng quan bài toán, dữ liệu lưới 2.793 ô và tính chất dự báo điểm bắt lửa

### 1.1. Định nghĩa bài toán và lưới không gian
Hệ thống VNFire giải quyết bài toán **dự báo xác suất xuất hiện điểm bắt lửa rừng ngắn hạn (tầm 1–7 ngày)** trên toàn lãnh thổ Việt Nam. Không gian nghiên cứu được rời rạc hóa thành lưới **2.793 ô điểm nhiệt rừng (VIIRS 0,1°, ~11 km)** có lớp phủ rừng hợp lệ.

- **Nhãn mục tiêu (`ô điểm nhiệt rừng VIIRS 0,1°, ~11 km`):** Một cặp *(ô 0,1° × ngày theo giờ Việt Nam)* được gán nhãn dương (`1`) khi có $\ge 1$ điểm nhiệt vệ tinh VIIRS 375 m thỏa mãn đồng thời:
  1. Chỉ lấy một vệ tinh mỗi ngày để ổn định mật độ quan trắc (ưu tiên S-NPP; thiếu thì lấy NOAA-20, sau đó NOAA-21; S-NPP ngừng cấp dữ liệu cháy trong ngày 02/11/2026, nên nhãn dùng NOAA-20 từ ngày 03/11/2026).
  2. `type == 0` và `confidence` khác `"low"`.
  3. Điểm nằm trên lớp phủ rừng (WorldCover mã 10/95, hoặc mã 20/30 có Hansen `treecover2000 ≥ 30 %`).
  4. Đã loại bỏ các nguồn nhiệt công nghiệp cố định đã khai báo (`configs/regions_vn.yaml`).
  5. Những ngày vệ tinh thiếu dữ liệu được gắn cờ `label_valid = false`, không gán nhầm thành "không cháy".

### 1.2. Phân chia tập dữ liệu và độ mất cân bằng lớp
Dữ liệu được tách chặt theo trục thời gian để tránh rò rỉ tương lai:

| Tập dữ liệu | Khoảng thời gian | Số ngày có nhãn | Tổng số ô-ngày | Ô điểm nhiệt rừng dương | Tỷ lệ dương | TB ô cháy/ngày |
|---|---|---:|---:|---:|---:|---:|
| **Train** | 01/03/2012 – 31/12/2023 | 4.276 | 11.942.868 | 260.605 | 2,18 % | 60,9 |
| **Val** | 01/01/2024 – 31/12/2024 | 362 | 1.011.066 | 19.877 | 1,97 % | 54,9 |
| **Test** | 01/01/2025 – 10/12/2026 | 648 | 1.809.864 | 31.838 | 1,76 % | 49,1 |

*Nguồn: `reports/v6/STAGE1_DIAGNOSIS.md`, `reports/v6/stage2/eval_summary_canonical.json`.*

### 1.3. Bản chất "dự báo điểm bắt lửa" và phân biệt với "vụ cháy báo chí"
Hai đặc thù quan trọng quyết định trần hiệu năng của bài toán:

1. **80 % là điểm bắt lửa mới:** Trên tập val và test, lần lượt **80,3 %** và **81,5 %** ô điểm nhiệt rừng dương là những ô *hôm trước không có cháy*. Tại Việt Nam, nguồn lửa phần lớn do con người (đốt nương, đốt thực bì). Dữ liệu thời tiết và khô hạn cho biết *khu vực nào dễ bén lửa*, nhưng không thể dự đoán chính xác tuyệt đối *ô 11 km nào sẽ có người châm lửa vào đúng ngày hôm đó*.
2. **Phân biệt "ô điểm nhiệt rừng (VIIRS 0,1°, ~11 km)" với "vụ cháy rừng lên báo chí":**
   - Một vụ cháy lớn lên báo có thể trải rộng qua nhiều ô 0,1° và kéo dài nhiều ngày (tạo ra nhiều ô-ngày dương); ngược lại, nhiều ô điểm nhiệt rừng là đám cháy nhỏ hoặc cháy ven nương rẫy không lên báo.
   - Đáng chú ý, vệ tinh VIIRS cũng bỏ sót đáng kể các vụ cháy thật do mây che, cháy dưới tán rừng hoặc đám cháy tắt trước giờ vệ tinh bay qua. Sau khi loại vụ `GN_2ef346f1d3` (08/12/2026, nằm ngoài mốc dữ liệu VIIRS tới 20/11/2026), tỷ lệ vụ báo chí test bị vệ tinh bỏ sót là **15/39 (38,5 %)** trên tập đủ địa bàn, hoặc **12/34 (35,3 %)** nếu chỉ tính các vụ nằm trong lưới rừng. Các vụ này vẫn mang nhãn `0` trong tập đánh giá, làm precision đo được có xu hướng bảo thủ hơn thực tế.
   - **Phạm vi của hai tỷ lệ trên:** đây là **bộ báo chí rộng**, gồm mọi vụ test có kết quả đối chiếu vệ tinh trong danh mục hiện tại, *chưa* lọc theo độ chính xác định vị. Trước lần bổ sung ngày 25/12/2026, hai số này là 15/37 (40,5 %) và 12/32 (37,5 %); hai vụ thêm vào (`gap_24` Na Sang 03/04/2026 và `gap_25` Nà Tấu 05/04/2026, Điện Biên) đều được vệ tinh ghi nhận nên chỉ làm tăng mẫu số.
   - **Bộ 16 vụ `geo_ok` không đổi: 8/16 (50 %) bị vệ tinh bỏ sót.** Đây là bộ đánh giá đã chốt dùng ở Mục 3.5 (có ngày chính xác, định vị sai số $\le 12$ km, đều nằm trong 34 vụ nói trên). Vụ thêm sau khi chốt không được đưa vào: `gap_24` đủ tiêu chí định vị nhưng đến sau, `gap_25` chỉ có ngày ước lượng. Ba tỷ lệ khác nhau vì khác mẫu số; cỡ mẫu nhỏ nên chỉ dùng để minh họa.

---

## 2. Kiến trúc mô hình `v5.0 + NWP` (và `fire_core`) và quyết định đóng băng

### 2.1. Kiến trúc hệ thống đang phục vụ
VNFire không sử dụng ensemble hay stacking phức tạp ở tuyến phục vụ chính thức. Mỗi tầm dự báo chạy **một mô hình LightGBM duy nhất** đi qua hai lớp hậu xử lý cố định (hiệu chuẩn xác suất và áp ngưỡng):

$$p_{\text{raw}} = \text{LightGBM}(\mathbf{x}_{t_0}[, \mathbf{w}_{T}]), \qquad p = \text{Isotonic}_{\text{lead}}(p_{\text{raw}}), \qquad \text{Cảnh báo} \iff p \ge \tau_{\text{lead}}$$

- **`fire_nwp` (`v5.0 + NWP`, phục vụ chính tầm 1–7 ngày):** LightGBM với **160 đặc trưng** (`153` đặc trưng lõi + `7` đặc trưng thời tiết dự báo từ Open-Meteo). Khi huấn luyện và đánh giá ngoại tuyến, do không lưu được dự báo NWP quá khứ nhiều năm, thời tiết dự báo được mô phỏng bằng `ERA5 thật + sai số Open-Meteo 2024 bốc mẫu (seed 99)` (`vnfire/features/nwp_error.py`).
- **`fire_core` (`fire_core_s` cho tầm $\le 14$ ngày, `fire_core_l` cho tầm 21–90 ngày):** LightGBM với **153 đặc trưng lõi** (không dùng NWP), dùng làm dự phòng khi thiếu dự báo thời tiết và phục vụ trang **Tra cứu (Hindcast strict)** để đảm bảo không rò rỉ dữ liệu thời tiết tương lai.
- **Bản nào hiện ở đâu:** bản tin hằng ngày, *Tổng quan* và *So với Kiểm lâm* dùng số của `v5.0 + NWP`. Các phần sau **chủ ý giữ `v5.0 lõi`** và có ghi nhãn: kiểm chứng theo cỡ đám cháy, bảng giải thích F1, *Che dữ liệu* (Hindcast), *Tra cứu vụ cháy*, và phần tra cứu ngày quá khứ của trợ lý hỏi đáp. Vì vậy cùng một ô, cùng một ngày có thể có hai xác suất khác nhau tùy trang (ví dụ `EV_2025_DAI_YEN` ở Mục 3.5).
- **Khác biệt cốt lõi của `v5.0` so với `v4.2`:** `v5.0` bổ sung 10 đặc trưng cấp vùng (`r_*`) và áp dụng trọng số mẫu dương theo vùng ($\alpha = 0,5$), giúp cân bằng chất lượng cảnh báo cho các vùng ít mẫu dương hơn như Đồng bằng sông Hồng, Đồng bằng sông Cửu Long và miền Bắc.
- **Hiệu chuẩn & ngưỡng:** Hiệu chuẩn Isotonic riêng theo từng tầm dự báo khớp trên `val 2024`; ngưỡng cảnh báo phát hành tầm 1 là $\tau = 0,1545$ (ngưỡng Max F1 trên `val 2024`, dùng một ngưỡng toàn quốc; hệ thống `vnfire/ops/daily.py` ép ngưỡng sang `float32` khi so `p >= ngưỡng`).
- **Lớp hiển thị mịn 0,05°:** `downscale_1km.txt` chỉ phân bổ lại rủi ro trong nội bộ ô 0,1° theo điều kiện địa hình/thảm phủ để hiển thị trực quan, không phải mô hình dự báo độc lập.

### 2.2. Lý do đóng băng `v5.0 + NWP` thay vì dùng các bản trộn (Blending/Stacking)
Trong Giai đoạn 2 (`D2`), nhóm đã kiểm thử các phương án trộn xác suất/logit/hạng giữa `v4.2 + NWP`, `v5.0 + NWP` và mô hình thí nghiệm `X6` (trọng số khớp hoàn toàn trên `val 2024`, chỉ chấm `test 2025–2026` sau khi chốt ứng viên).

| Ứng viên (Lead 1, có NWP) | PR-AUC val | PR-AUC test | ROC test | Brier test | F1 test @ ngưỡng val | Ô/ngày test | Top 5 % test |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v5.0 + NWP` (đóng băng, phục vụ)** | **0,237** | **0,205** | **0,904** | **0,0153** | **27,4 %** | **52** | **37,8 %** |
| `v5.0 + NWP` (phá đồng hạng điểm thô) | 0,243 | 0,210 | 0,904 | 0,0153 | 27,4 % | 52 | 37,8 % |
| Trộn `v4.2 + v5.0` (0,6 / 0,4) | 0,246 | 0,212 | 0,905 | 0,0153 | 27,8 % | 55 | 38,2 % |
| Trộn `v4.2 + v5.0 + X6` (0,2 / 0,1 / 0,7) | 0,253 | 0,219 | 0,908 | 0,0152 | 28,4 % | 62 | 38,5 % |

*Nguồn: `reports/v6/stage2/eval_summary_canonical.json`, `reports/v6/stage2/STAGE2_D0_D2.md`.*

**Ba lý do thực nghiệm dẫn tới quyết định đóng băng `v5.0 + NWP`:**
1. **Khoảng chênh PR-AUC thực chất rất nhỏ sau khi phá đồng hạng:** Do xác suất sau hiệu chuẩn Isotonic chỉ có 282 bậc trên val (375 bậc trên test), `v5.0 + NWP` có nhiều ô đồng hạng làm PR-AUC bị kéo xuống khoảng `0,005`. Nếu phá đồng hạng bằng chính điểm thô LightGBM (không khớp thêm tham số, không đổi cảnh báo tại ngưỡng), PR-AUC test của `v5.0 + NWP` tăng từ `0,205` lên `0,210`. Khoảng chênh thực giữa bản trộn tốt nhất (`0,219`) và `v5.0 + NWP` chỉ còn dưới `+0,009`, và ở cùng ngân sách 52 ô/ngày, F1 chỉ tăng từ `19,1 %` lên `19,5 %`.
2. **Đánh đổi nghiêm trọng theo vùng sinh thái (trượt tiêu chí D2-c):** Mọi bản trộn có mặt `v4.2` hoặc `X6` đều đánh đổi mạnh hiệu năng ở các vùng ít cháy để lấy điểm toàn quốc. Trên chỉ số **Recall @ Top 5 %**, mức tụt điểm so với `v5.0 + NWP` ở ba vùng nhạy cảm rất lớn:

| Vùng sinh thái | `v5.0 + NWP` (val / test) | $\Delta$ Trộn `v4.2 + v5.0` (val / test) | $\Delta$ Trộn `v4.2 + v5.0 + X6` (val / test) |
|---|---:|---:|---:|
| **ĐB sông Hồng** ($n_{\text{val}}=74, n_{\text{test}}=167$) | 18,9 % / 17,4 % | **−9,5 / −7,8 điểm** | **−8,1 / −10,2 điểm** |
| **ĐBSCL** ($n_{\text{val}}=643, n_{\text{test}}=819$) | 17,3 % / 12,5 % | **−10,1 / −6,7 điểm** | **−9,2 / −6,0 điểm** |
| **Đông Nam Bộ** ($n_{\text{val}}=978, n_{\text{test}}=1.496$) | 6,1 % / 10,3 % | **−2,5 / −3,1 điểm** | **−2,2 / −3,4 điểm** |

*Nguồn: `reports/v6/stage2/eval_summary_canonical.json` (`region`), `reports/v6/stage2/STAGE2_D0_D2.md` (mục D2-c).*

3. **Bảo toàn tính kiểm chứng và chi phí vận hành:** Tiếp tục chạy thêm biến thể (CatBoost/XGBoost, đổi hàm mất mát) hay gộp `val 2024` vào train sẽ hoặc lặp lại đánh đổi vùng với trần tăng < `+0,01` PR-AUC, hoặc xóa mất tập val sạch để kiểm định. Do đó `v5.0 + NWP` được đóng băng làm mô hình cuối.

---

## 3. Đánh giá thực nghiệm trên `val 2024` và `test 2025–2026`

### 3.1. Kết quả chuẩn gốc (chấm chặt đúng ô 0,1° và đúng ngày, Lead 1)

| Chỉ số / Điểm vận hành (`v5.0 + NWP`) | Val 2024 (362 ngày, 19.877 ô dương) | Test 2025–2026 (648 ngày, 31.838 ô dương) |
|---|---|---|
| **PR-AUC (chính thức / phá đồng hạng điểm thô)** | **0,237** / 0,243 *(khí hậu: 0,161)* | **0,205** / 0,210 *(khí hậu: 0,102; ngẫu nhiên: 0,0176)* |
| **ROC-AUC** | 0,909 *(khí hậu: 0,862)* | 0,904 *(khí hậu: 0,829)* |
| **Brier Score** | 0,0167 | 0,0153 |
| **Max F1** ($\tau = 0,1545$, chọn trên val) | P / R / F1: **26,8 / 35,0 / 30,3 %** (~72 ô/ngày) | P / R / F1: **26,6 / 28,3 / 27,4 %** (~52 ô/ngày) |
| **Max F2** ($\tau = 0,0836$, chọn trên val) | P / R / F1: **17,4 / 54,7 / 26,4 %** · **F2 = 38,3 %** (~173 ô/ngày) | P / R / F1: **16,9 / 49,3 / 25,2 %** · **F2 = 35,6 %** (~143 ô/ngày) |

*Nguồn: `reports/v6/stage2/eval_summary_canonical.json` (`headline`, `headline_tiebreak`, `operating_points`). Ghi chú: PR-AUC test `0,205` cao gấp **11,7 lần** tỷ lệ nền ngẫu nhiên (`1,76 %`) và gấp đôi mốc khí hậu (`0,102`). Số P/R/F1 Max F1 trên test là `26,6 / 28,3 / 27,4 %` ở `52,2 ô/ngày`, khớp đúng hành vi ép `float32` của hệ thống phục vụ `vnfire/ops/daily.py`.*

### 3.2. So sánh công bằng với Kiểm lâm (mô phỏng phương pháp Nesterov)
Để đánh giá trong điều kiện cùng lưới 2.793 ô, cùng nhãn VIIRS, cùng 648 ngày test và cùng tầm báo trước 1 ngày, nhóm đối chiếu `v5.0 + NWP` với **Kiểm lâm (mô phỏng phương pháp Nesterov theo ngày không mưa/khô hanh, không phải bản tin chính thức của Cục Kiểm lâm)**.

| Cấp cảnh báo (Test 2025–2026) | Số ô/ngày của Kiểm lâm mô phỏng | Kiểm lâm mô phỏng (R / P) | `v5.0 + NWP` cùng diện tích từng ngày (R / P) | Số ô cháy bắt được so với Kiểm lâm mô phỏng | Số ô/ngày `v5.0 + NWP` cần để bằng recall Kiểm lâm mô phỏng |
|---|---:|---:|---:|---:|---:|
| **$\ge$ Cấp III** | 750,2 ô/ngày | 53,8 % / 3,5 % | **81,9 %** / 5,4 % | **1,52 lần** | **267 ô/ngày** *(giảm ~64 % diện tích)* |
| **$\ge$ Cấp IV** | 479,7 ô/ngày | 40,2 % / 4,1 % | **69,5 %** / 7,1 % | **1,73 lần** | **155 ô/ngày** *(giảm ~68 % diện tích)* |
| **Cấp V** | 279,2 ô/ngày | 28,6 % / 5,0 % | **53,6 %** / 9,4 % | **1,87 lần** | **91 ô/ngày** *(giảm ~67 % diện tích)* |

*Nguồn: `reports/v6/stage2/eval_summary_canonical.json` (`kiemlam`, `operating_points`, `notes.recall_750`), `reports/v6/stage2/compare_kiemlam_nwp.json`. Hai file khớp nhau.*

> **Lưu ý tách bạch hai con số tại mức ~750 ô/ngày:**
> - **`81,9 %`** là recall khi mỗi ngày `v5.0 + NWP` chọn **đúng bằng số ô Kiểm lâm mô phỏng xếp cấp $\ge$ III của ngày đó** (trung bình 750 ô/ngày, tự co giãn nhiều vào mùa khô và ít vào mùa mưa) — dùng khi so sánh công bằng với Kiểm lâm mô phỏng.
> - **`81,3 %`** là recall khi áp **ngân sách cố định 750 ô mọi ngày** (không co giãn theo mùa) — dùng cho chế độ ngân sách cố định *"Cùng diện tích Kiểm lâm"* trên giao diện web.

**Recall của `v5.0 + NWP` phụ thuộc diện tích cảnh báo.** Mọi con số recall vì vậy phải đi kèm số ô cảnh báo:

| Mức cảnh báo của `v5.0 + NWP` | Số ô/ngày | Recall |
|---|---:|---:|
| Ngưỡng phát hành (Max F1) | 52,2 | **28,3 %** |
| Top 5 % số ô mỗi ngày | 140 | **37,8 %** |
| Cùng diện tích Kiểm lâm mô phỏng cấp $\ge$ III | 750,2 | **81,9 %** |

**Theo tháng** (Kiểm lâm mô phỏng cấp $\ge$ III; `v5.0 + NWP` tại ngưỡng phát hành):

| Tháng | Ô điểm nhiệt/ngày | Kiểm lâm mô phỏng: ô cảnh báo/ngày | Kiểm lâm mô phỏng: precision | `v5.0 + NWP`: ô cảnh báo/ngày | `v5.0 + NWP`: precision |
|---:|---:|---:|---:|---:|---:|
| 1 | 72,9 | 1.457,2 | 3,1 % | 57,0 | 27,5 % |
| 2 | 54,8 | 1.144,9 | 3,4 % | 77,5 | 27,3 % |
| 3 | 117,6 | 1.243,9 | 5,8 % | 184,0 | 28,1 % |
| 4 | 102,7 | 1.385,8 | 5,4 % | 143,9 | 26,0 % |
| 5 | 41,8 | 451,7 | 3,3 % | 33,2 | 18,7 % |
| 6 | 23,3 | 364,1 | 1,7 % | 12,7 | 21,8 % |
| 7 | 12,8 | 225,9 | 1,6 % | 2,0 | 18,3 % |
| 8 | 20,6 | 318,8 | 2,8 % | 5,8 | 19,4 % |
| 9 | 25,6 | 187,5 | 0,9 % | 15,8 | 26,8 % |
| 10 | 29,3 | 587,1 | 1,6 % | 19,5 | 35,4 % |
| 11 | 26,3 | 303,3 | 0,9 % | 13,9 | 19,8 % |
| 12 | 29,5 | 940,5 | 1,5 % | 6,7 | 26,9 % |

*Nguồn: `reports/v6/stage2/compare_kiemlam_nwp.json` (`v4_nguong_F1`, `rows`, `theo_thang_cap3`; các khóa `v4_*` là tên cũ, số là của `v5.0 + NWP`), Top 5 % từ `eval_summary_canonical.json`.*

- Cảnh báo của `v5.0 + NWP` tập trung vào mùa khô (tháng 3 và 4) và xuống **dưới 10 ô/ngày ở các tháng 7, 8 và 12**. Ở ba tháng này số ô cảnh báo xuống dưới 10 ô/ngày và thấp hơn rất xa số ô điểm nhiệt thực tế, nên ngưỡng phát hành bỏ sót nhiều.
- Thời tiết dự báo trong đánh giá là **thời tiết mô phỏng** (ERA5 cộng sai số Open-Meteo 2024 bốc mẫu, seed 99), không phải bản tin dự báo đã lưu của từng ngày.
- File cũ `reports/v4/compare_kiemlam.json` ghi **80,7 %** và **291 ô/ngày**: đó là số của **`v5.0 lõi`** (không dùng dự báo thời tiết), không phải của mô hình đang phục vụ. File được giữ để tái lập; phần Kiểm lâm mô phỏng ở hai file giống nhau.

### 3.3. Vì sao không so thô F1/AUC với `v2.pcccr.vn`
Cổng thông tin `v2.pcccr.vn` của Cục Lâm nghiệp và Kiểm lâm công bố **cấp nguy cơ III/IV/V theo đơn vị xã** dựa trên chỉ số khô hạn kiểu Nesterov và thống kê đếm điểm cháy vệ tinh, nhưng **không công bố bộ chỉ số F1/PR-AUC trên cùng lưới 0,1°, cùng nhãn VIIRS trên rừng và cùng ngày**. Nếu một hệ thống cảnh báo trên 27 % diện tích rừng cả nước mỗi ngày (~750 ô), tỷ lệ điểm cháy rơi vào vùng cảnh báo (recall) dễ dàng đạt 50–60 % dù precision chỉ khoảng 3,5 %; còn chỉ số accuracy tổng thể luôn xấp xỉ 98 % do 98 % ô-ngày không có cháy. Vì vậy, mọi so sánh nghiêm túc bắt buộc phải đặt trên **cùng lưới, cùng nhãn, cùng ngày và cùng ngân sách diện tích cảnh báo** như Bảng 3.2.

### 3.4. Chấm có dung sai không-thời gian (số liệu bổ sung, tách bạch chuẩn gốc)
Bên cạnh chuẩn gốc (chấm chặt đúng ô 0,1° và đúng ngày), nhóm tính thêm chỉ số bổ sung ở mức dung sai **lân cận 3×3 ô (~33 km) và $\pm 1$ ngày** quanh các vụ cháy liên thông (trên test, 31.838 ô-ngày gộp thành 9.517 cụm vụ, trong đó 66,6 % cụm chỉ gồm 1 ô-ngày):

| Bộ cảnh báo (Test 2025–2026) | Ô/ngày | Chuẩn gốc: F1 (%) | Dung sai (bổ sung): Tỷ lệ cảnh báo rơi gần đám cháy thật (%) |
|---|---:|---:|---:|
| **`v5.0 + NWP` @ ngưỡng Max F1** | 52 | **27,4** | **85,3 (~85 %)** |
| Lặp lại ô cháy hôm qua (Persistence) | 49 | 18,5 | 66,9 (~67 %) |
| Cảnh báo ngẫu nhiên @ 52 ô/ngày | 52 | 1,9 | 16,6 (~17 %) |

*Nguồn: `reports/v6/stage2/eval_summary_canonical.json` (`tolerant.test`), `reports/v6/stage2/STAGE2_D0_D2.md` (mục 3).*

- **Chỉ số khuyến nghị trích dẫn:** Khoảng **85 %** cảnh báo của `v5.0 + NWP` rơi trong vùng lân cận 3×3 ô, $\pm 1$ ngày quanh một đám cháy thật, vượt xa mốc lặp lại hôm qua (**67 %**) và mốc ngẫu nhiên (**17 %**).
- **Lý do không dùng "recall theo vụ" dưới dung sai:** Do 66,6 % cụm vụ chỉ gồm 1 ô-ngày và cửa sổ dung sai 3×3 $\times$ 3 ngày phủ tới 27 ô-ngày, ngay cả cảnh báo **ngẫu nhiên** @ 52 ô/ngày cũng đạt **36,1 %** recall theo vụ. Do đó chỉ số này không phản ánh đúng năng lực mô hình và không được dùng làm luận cứ.

### 3.5. Kiểm tra định tính trên 16 vụ cháy báo chí tập test
Trên 16 vụ cháy báo chí thuộc nhóm `geo_ok` chính ở tập test (8 vụ `manual_seed` + 8 vụ `catalog`, có ngày chính xác và định vị sai số $\le 12$ km trong lưới rừng), phân vị xếp hạng tốt nhất trong vùng 3×3 của `v5.0 + NWP` đạt trung vị **`8,7 %`** (5/16 vụ lọt top 5 %, 9/16 vụ lọt top 10 %; tốt hơn bản trộn `11,6 %` và `v4.2 + NWP` `14,4 %`). Khi kiểm tra liên kết nguồn, có 3 bài báo không truy cập tự động được (Lâm Đồng 15/03/2025 lỗi 404; Hòa Bình 16/04/2025 lỗi 403; Huế 19/07/2026 lỗi 403); nếu loại 3 vụ này, trung vị trên 13 vụ còn lại là **`7,6 %`**.

Nhóm trình bày trung thực rằng cả **`8,7 %`** lẫn **`7,6 %`** đều **ngang mức kỳ vọng ngẫu nhiên (`7,4 %`)** khi lấy ô tốt nhất trong cửa sổ 3×3 (9 ô). Tập báo chí nhỏ này do đó chỉ dùng để **kiểm tra định tính** và soi lỗi thực tế, không dùng để thổi phồng hiệu năng định lượng.

**Ghi chú về vụ `EV_2025_DAI_YEN`** (Đại Yên, Quảng Ninh, 12/04/2025; vệ tinh không ghi nhận). Vụ này có thể xuất hiện với ba phân vị khác nhau, đều có nguồn gốc rõ ràng:
- **`v5.0 + NWP`: top 40,0 %** là số chuẩn, ghi trong `eval_summary_canonical.json`. Xác suất của ô là 3,8 %. Có 1.065 ô cao hơn hẳn và **73 ô cùng một xác suất** (kể cả ô này) do bậc Isotonic, nên hạng đúng là một khoảng từ 1.066 đến 1.138 trên 2.793 (38,2–40,7 %). File chuẩn phá đồng hạng theo thứ tự ô, ra hạng 1.116, tức 39,96 %.
- **Top 39,5 %** (hạng 1.102) tính từ **đúng xác suất đó**, chỉ khác cách xử lý đồng hạng: lấy hạng trung bình của 73 ô. Chênh 0,5 điểm % không phải do làm tròn hay do khác dữ liệu.
- **`v5.0 lõi`: xác suất 5,3 %, top 32,0 %** (hạng 895) là số hiện trên trang *Tra cứu vụ cháy*, vì trang này dùng mô hình lõi (Mục 2.1).
- **So sánh cùng chuẩn:** theo hạng trung bình, `v5.0 + NWP` là **39,5 %** (hạng 1.102; 73 ô cùng $p = 0,0379$, đứng sau 1.065 ô cao hơn), so trực tiếp với `v5.0 lõi` **32,0 %** (hạng 895). Không đặt 40,0 % cạnh 32,0 % vì hai số này xử lý đồng hạng khác nhau. Ở vụ này bản lõi xếp ô cháy cao hơn.

Cả hai mô hình đều **không cảnh báo** ô này.

### 3.6. Đối chiếu với mô hình tham khảo `shared2` (`L2`, `v5U`, `X5s`)
Nhóm chạy lại gói mô hình tham khảo `shared2` trên cùng lưới 2.793 ô và cùng ngày với `v5.0`, để biết thành phần nào đáng thử tiếp. Phép đối chiếu chỉ dùng **79 ngày sạch (23/09 → 10/12/2026)**, là những ngày cả hai bên đều chưa học. Các ngày này thuộc tập test đã chốt nên **không được dùng để chọn mô hình**; `v5.0 + NWP` vẫn là mô hình phục vụ.

- **Các bậc so sánh:** `L2` là 2 LightGBM cho mỗi khung 24/48/72 giờ (6 LightGBM cho cả ba khung); `v5U` thêm đúng một U-Net không gian; `X5s` dùng tổ hợp 9 CNN và 3 GNN, mỗi mạng cho ra cả ba khung, nên có tổng cộng 18 mô hình con (6 + 9 + 3) và mỗi khung dùng 14; `u1` là U-Net đứng một mình, chỉ để tham chiếu.
- **Hai bộ nhãn:** **L0** là nhãn VNFire (một vệ tinh mỗi ngày); **LU** là nhãn của `shared2` (S-NPP hợp NOAA-20). Trong 79 ngày, tầm 24 giờ, có 2.894 ô-ngày dương theo L0 (1,31 %) và 4.160 theo LU (1,88 %).

**Bảng 3.6a. PR-AUC cộng dồn "có cháy trong 24/48/72 giờ tới"** (79/78/77 ngày):

| Mô hình | L0 24h | L0 48h | L0 72h | LU 24h | LU 48h | LU 72h |
|---|---:|---:|---:|---:|---:|---:|
| `v5.0 lõi` | 0,183 | 0,228 | 0,252 | 0,222 | 0,270 | 0,293 |
| `v5.0 + NWP` | 0,205 | 0,274 | 0,312 | 0,250 | 0,319 | 0,357 |
| `L2` (2 LightGBM) | 0,242 | 0,310 | 0,353 | 0,294 | 0,360 | 0,400 |
| `v5U` (`L2` + 1 U-Net) | 0,283 | 0,358 | 0,395 | 0,342 | 0,409 | 0,442 |
| `X5s` (`L2` + 9 CNN + 3 GNN) | 0,286 | 0,365 | 0,402 | 0,350 | 0,422 | 0,456 |
| `u1` (U-Net đứng một mình, tham chiếu) | 0,284 | 0,360 | 0,395 | 0,343 | 0,411 | 0,442 |

**Bảng 3.6b. Bốn chỉ số ở tầm 24 giờ, tính trên điểm thô** (Recall@143: tỷ lệ ô cháy bắt được khi báo 143 ô/ngày; "cháy mới": chỉ tính ô cháy ở ngày đích mà ngày phát dự báo chưa cháy, 78 ngày):

| Mô hình | L0 PR-AUC | L0 ROC-AUC | L0 Recall@143 | L0 cháy mới@143 | LU PR-AUC | LU ROC-AUC | LU Recall@143 | LU cháy mới@143 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v5.0 lõi` | 0,189 | 0,892 | 42,7 % | 33,0 % | 0,229 | 0,883 | 39,5 % | 27,8 % |
| `v5.0 + NWP` | 0,208 | 0,907 | 43,2 % | 33,1 % | 0,253 | 0,900 | 39,9 % | 28,0 % |
| `L2` (2 LightGBM) | 0,242 | 0,917 | 45,0 % | 35,3 % | 0,294 | 0,912 | 42,2 % | 30,2 % |
| `v5U` (`L2` + 1 U-Net) | 0,283 | 0,927 | 49,0 % | 40,0 % | 0,342 | 0,923 | 45,8 % | 34,6 % |
| `X5s` (`L2` + 9 CNN + 3 GNN) | 0,286 | 0,928 | 49,3 % | 40,0 % | 0,350 | 0,925 | 46,1 % | 34,3 % |
| `u1` (U-Net đứng một mình, tham chiếu) | 0,284 | 0,926 | 49,6 % | 40,9 % | 0,343 | 0,921 | 46,2 % | 35,3 % |

> **Hai số của `v5.0 + NWP` ở 24 giờ (L0):** Bảng 3.6b ghi **`0,208`** vì dùng điểm thô. Bảng 3.6a ghi **`0,205`** vì dùng xác suất đã hiệu chuẩn (có đồng hạng) và một lần rút nhiễu thời tiết riêng. Số `0,205` này tính trên 79 ngày và chỉ tình cờ trùng với PR-AUC chính thức `0,205` trên 648 ngày test.

**Bảng 3.6c. Khung 49 ngày (23/10 → 10/12/2026; 49/48/47 ngày)**, là khung có file dự báo gốc `.pkl` của tác giả để kiểm tra bản chạy lại. PR-AUC cộng dồn:

| Mô hình | L0 24h | L0 48h | L0 72h | LU 24h | LU 48h | LU 72h |
|---|---:|---:|---:|---:|---:|---:|
| `v5.0 lõi` | 0,128 | 0,169 | 0,187 | 0,155 | 0,193 | 0,212 |
| `v5.0 + NWP` | 0,160 | 0,222 | 0,257 | 0,189 | 0,249 | 0,283 |
| `L2` (2 LightGBM) | 0,173 | 0,244 | 0,276 | 0,212 | 0,280 | 0,312 |
| `v5U` (`L2` + 1 U-Net) | 0,210 | 0,287 | 0,320 | 0,258 | 0,330 | 0,361 |
| `X5s` (`L2` + 9 CNN + 3 GNN) | 0,208 | 0,287 | 0,319 | 0,260 | 0,333 | 0,366 |
| `u1` (U-Net đứng một mình, tham chiếu) | 0,212 | 0,288 | 0,321 | 0,260 | 0,332 | 0,363 |
| `v5U`, file `.pkl` gốc (đối chứng) | 0,211 | 0,290 | 0,322 | 0,258 | 0,333 | 0,363 |

Cột LU của file gốc khớp số tác giả tự báo cáo (0,2585 / 0,3333 / 0,3631).

**Bảng 3.6d. Chênh PR-AUC từng bậc ở 24 giờ.** KTC 95 % theo bootstrap khối 7 ngày, 1.000 lần. Cột seed cho biết mức chênh khi đổi seed nhiễu thời tiết từ 99 sang 7:

| Bậc so sánh | L0: chênh [KTC 95 %] | L0: seed 99 → 7 | LU: chênh [KTC 95 %] | LU: seed 99 → 7 |
|---|---|---|---|---|
| `v5.0 + NWP` − `v5.0 lõi` | +0,019 [−0,003; +0,034] | +0,021 → +0,018 | +0,024 [+0,005; +0,036] | +0,026 → +0,024 |
| `L2` − `v5.0 + NWP` | +0,033 [+0,010; +0,053] | +0,032 → +0,035 | +0,041 [+0,016; +0,057] | +0,039 → +0,042 |
| `v5U` − `L2` | +0,041 [+0,020; +0,058] | +0,041 → +0,042 | +0,048 [+0,024; +0,057] | +0,048 → +0,048 |
| `X5s` − `v5U` | +0,003 [−0,004; +0,009] | +0,003 → +0,002 | +0,008 [+0,002; +0,013] | +0,008 → +0,007 |
| `u1` − `L2` | +0,042 [+0,019; +0,063] | +0,042 → +0,042 | +0,049 [+0,023; +0,060] | +0,049 → +0,047 |
| `v5U` − `u1` | −0,001 [−0,006; +0,003] | −0,001 → 0,000 | −0,001 [−0,004; +0,002] | −0,001 → 0,000 |

*Ở cột seed, `v5.0 + NWP` được chạy lại nên chênh có thể lệch nhẹ so với cột bên trái.*

**Bảng 3.6e. PR-AUC 24 giờ theo ngày đích, trước và sau khi mất S-NPP** (còn S-NPP: 41 ngày, 23/09 → 02/11; mất S-NPP: 38 ngày, 03/11 → 10/12):

| Mô hình | L0 còn S-NPP | L0 mất S-NPP | LU còn S-NPP | LU mất S-NPP |
|---|---:|---:|---:|---:|
| `v5.0 lõi` | 0,245 | 0,106 | 0,296 | 0,106 |
| `v5.0 + NWP` | 0,257 | 0,137 | 0,315 | 0,136 |
| `L2` (2 LightGBM) | 0,303 | 0,144 | 0,366 | 0,148 |
| `v5U` (`L2` + 1 U-Net) | 0,358 | 0,158 | 0,415 | 0,163 |
| `X5s` (`L2` + 9 CNN + 3 GNN) | 0,363 | 0,159 | 0,423 | 0,165 |
| `u1` (U-Net đứng một mình, tham chiếu) | 0,361 | 0,153 | 0,417 | 0,159 |
| *Tỷ lệ nền* | 1,49 % | 1,12 % | 2,49 % | 1,23 % |

**Kết hợp hai mô hình có lợi không? Hợp, Giao và Trộn.** Nhóm thử thêm ba cách gộp `v5.0 + NWP` với `X5s` hoặc `v5U`: báo khi một trong hai mô hình báo (Hợp), chỉ báo khi cả hai cùng báo (Giao), và lấy điểm trộn có trọng số (Trộn). Vẫn dùng 79 ngày trên, seed 99.

**Bảng 3.6f. Ba tầng cảnh báo ở 24 giờ, nhãn L0, mỗi mô hình giữ ngưỡng gốc** (`X5s` 0,2032; `v5.0 + NWP` 0,1545):

| Tập cảnh báo | Ô/ngày | Recall | Precision [KTC 95 %] | F1 | Recall cháy mới |
|---|---:|---:|---:|---:|---:|
| `X5s` | 42,6 | 35,6 % | 30,6 % [19,4; 36,9] | 0,329 | 24,4 % |
| `v5.0 + NWP` | 21,4 | 20,0 % | 34,2 % [19,2; 44,1] | 0,253 | 9,7 % |
| Tầng 1: cả hai cùng báo (Giao) | 17,0 | 18,5 % | 39,9 % [22,2; 48,9] | 0,252 | 8,2 % |
| Tầng 2: chỉ `X5s` báo | 25,6 | 17,2 % | 24,5 % [17,7; 28,9] | 0,202 | 16,2 % |
| Tầng 3: chỉ `v5.0 + NWP` báo | 4,5 | 1,6 % | 12,8 % [6,6; 15,5] | 0,028 | 1,5 % |
| Cả ba tầng (Hợp) | 47,1 | 37,2 % | 28,9 % [18,4; 35,3] | 0,325 | 25,9 % |
| *Đối chứng: `X5s` hạ ngưỡng, thêm đúng số ô của tầng 3* | 4,5 | 1,9 % | 15,9 % [11,7; 18,7] | 0,035 | 1,9 % |

Tầng 1 có precision cao nhất (39,9 %) nhưng chỉ bắt được 18,5 % ô cháy. Tầng 3 có precision thấp hơn việc để `X5s` tự báo thêm đúng số ô đó: chênh −3,1 [−8,0; +0,6] điểm % trên L0 (chưa tách được khỏi 0) và −8,2 [−14,4; −3,2] trên LU. Với `v5U`, mức chênh là −6,5 [−12,1; −1,7] và −11,3 [−20,7; −3,3].

**Bảng 3.6g. Hợp và Giao so với shared2 đứng một mình khi báo đúng bằng số ô, 24 giờ** (chênh tính bằng điểm %, KTC 95 %):

| Phép gộp | Nhãn | Ô/ngày | Recall khi gộp | Recall shared2 một mình | Chênh recall | Chênh precision |
|---|---|---:|---:|---:|---:|---:|
| Hợp với `X5s` | L0 | 47,1 | 37,2 % | 37,6 % | −0,4 [−1,2; +1,5] | −0,3 [−1,2; +0,3] |
| Hợp với `X5s` | LU | 47,1 | 34,7 % | 35,4 % | −0,7 [−1,4; +0,8] | −0,8 [−2,1; +0,2] |
| Giao với `X5s` | L0 | 17,0 | 18,5 % | 21,6 % | −3,2 [−8,0; +2,1] | −6,9 [−14,8; −0,8] |
| Giao với `X5s` | LU | 17,0 | 16,6 % | 19,5 % | −2,9 [−6,8; +2,1] | −9,0 [−17,2; −2,6] |
| Hợp với `v5U` | L0 | 45,6 | 36,2 % | 37,0 % | −0,8 [−1,6; +0,5] | −0,6 [−1,4; −0,1] |
| Hợp với `v5U` | LU | 45,6 | 33,3 % | 34,2 % | −0,9 [−1,6; +0,3] | −1,1 [−2,2; −0,2] |
| Giao với `v5U` | L0 | 17,2 | 18,6 % | 21,4 % | −2,8 [−7,5; +1,7] | −6,0 [−13,0; −0,8] |
| Giao với `v5U` | LU | 17,2 | 16,7 % | 19,0 % | −2,3 [−5,6; +1,6] | −7,1 [−13,7; −1,4] |

Ở ngưỡng gốc, Hợp có recall cao hơn `X5s` (37,2 % so với 35,6 %) chỉ vì báo nhiều ô hơn. Khi `X5s` cũng báo **47,1 ô/ngày**, lợi thế này không còn. Giao có precision cao vì chỉ báo **17,0 ô/ngày**; khi `X5s` cũng chỉ báo 17,0 ô, precision của `X5s` còn cao hơn Giao 6,9 điểm %.

**Bảng 3.6h. Cùng ngân sách K ô/ngày, 24 giờ, nhãn L0** (chênh recall so với shared2 đứng một mình, điểm %, KTC 95 %):

| K ô/ngày | `v5.0 + NWP` | `X5s` | Hợp − `X5s` | Giao − `X5s` | `v5U` | Hợp − `v5U` | Giao − `v5U` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 52 | 20,7 % | 25,7 % | −2,2 [−3,9; −1,6] | −1,6 [−4,2; −0,5] | 25,3 % | −2,1 [−3,8; −1,5] | −1,6 [−3,6; −0,7] |
| 143 | 43,2 % | 49,3 % | −2,2 [−3,9; −1,5] | −2,2 [−4,2; −1,0] | 49,0 % | −1,8 [−3,7; −0,8] | −1,8 [−4,0; −0,7] |
| 267 | 60,6 % | 66,7 % | −1,9 [−3,2; −1,0] | −3,6 [−5,3; −2,4] | 66,3 % | −1,7 [−3,7; −0,3] | −3,2 [−4,9; −2,0] |
| 750 | 86,6 % | 89,5 % | −1,2 [−2,1; −0,5] | −1,3 [−2,6; −0,6] | 89,1 % | −1,1 [−2,0; −0,6] | −0,8 [−1,8; 0,0] |

- **Hợp và Giao:** gộp cả 24/48/72 giờ, hai mô hình, hai nhãn và bốn mức K là 96 phép so. Có 94 phép kém hẳn shared2 đứng một mình (KTC nằm trọn dưới 0), 2 phép chưa phân biệt được, không phép nào tốt hơn.
- **Trộn điểm:** trong 96 phép so tương ứng (trộn logit và trộn hạng), không phép nào có KTC nằm trọn trên 0, 8 phép kém hẳn. Mức tăng lớn nhất ở 24 giờ là +0,3 [−0,1; +0,5] điểm %. Trọng số được chọn trên 01–07/2026, cũng là giai đoạn `shared2` khớp lớp trộn, nên phép chọn hơi nghiêng về `shared2`.

**Bảng 3.6i. Riêng 38 ngày mất S-NPP (03/11 → 10/12/2026), 24 giờ.** Cột Hợp và Giao là chênh recall khi báo cùng số ô; mọi chênh lệch tính bằng điểm %:

| Mô hình | Nhãn | Hợp | Giao | Precision tầng 3 | Precision ô kế tiếp của shared2 | shared2 − `v5.0 + NWP` ở 143 ô |
|---|---|---:|---:|---:|---:|---:|
| `X5s` | L0 | −1,2 [−2,8; +2,3] | +0,6 [−0,5; +1,9] | 15,6 % | 22,9 % | +4,9 [+2,3; +10,7] |
| `X5s` | LU | −1,1 [−2,5; +2,2] | +0,3 [−0,4; +1,9] | 16,1 % | 23,4 % | +6,0 [+3,7; +11,0] |
| `v5U` | L0 | −0,7 [−1,7; +0,9] | +1,3 [−1,0; +2,4] | 13,9 % | 18,5 % | +5,2 [+2,3; +12,3] |
| `v5U` | LU | −0,9 [−1,8; +0,5] | +1,1 [−0,6; +2,2] | 14,5 % | 21,4 % | +6,4 [+3,7; +12,6] |

Khi chỉ còn một vệ tinh, Giao nhỉnh hơn từ 0,3 đến 1,3 điểm % nhưng mọi KTC đều chứa 0, nên chưa thể coi là có lợi. `shared2` vẫn hơn `v5.0 + NWP` ở 143 ô/ngày.

**Kết luận:**
1. **Thêm một U-Net là bước tăng rõ nhất.** `v5U − L2` đạt +0,041 [+0,020; +0,058] trên L0 và +0,048 [+0,024; +0,057] trên LU. KTC nằm trên 0 ở cả ba chân trời. Đây cũng là phép so sạch nhất: hai bên cùng dữ liệu học, cùng nhãn, cùng thời tiết, chỉ khác U-Net.
2. **Từ một U-Net lên 12 mạng chỉ thêm rất ít trên nhãn VNFire.** `X5s − v5U` trên L0 là +0,003 [−0,004; +0,009], chưa phân biệt được với 0 ở cả ba chân trời. Trên LU có lợi nhỏ: +0,008 [+0,002; +0,013] ở 24 giờ và +0,014 [+0,007; +0,020] ở 72 giờ. Theo ước lượng điểm, một U-Net đã mang lại 94 % (L0) và 86 % (LU) phần tăng từ `L2` lên `X5s`.
3. **`L2` hơn `v5.0 + NWP`, nhưng chưa rõ vì đâu.** Mức chênh gộp chung đặc trưng bổ sung, hai năm học thêm, nhãn LU và nguồn nhiễu khác nhau, nên không gọi là lợi thế kiến trúc.
4. **Giai đoạn mất S-NPP, mọi mô hình đều thấp hơn và khoảng cách hẹp lại.** `v5U − L2` trên L0 giảm từ +0,054 [+0,036; +0,069] xuống +0,013 [−0,001; +0,022].
5. **Không gộp hai mô hình thành một cảnh báo chung.** Khi báo cùng số ô, không phép so nào cho thấy Hợp, Giao hay Trộn tốt hơn hẳn `shared2` đứng một mình. Vì vậy web chỉ cho xem từng mô hình, không có cảnh báo Hợp, Giao hay Trộn.
6. **`v5U` và `X5s` chưa chạy trực tiếp được sau 10/12/2026.** Gói `shared2` thiếu các script dựng đặc trưng hằng ngày (12_, 13_, 14_, 18_, 28_). Bản tin hằng ngày vẫn là `v5.0 + NWP`. Bộ chuyển đổi mô hình đã có trên web công khai từ 19:20 ngày 26/12/2026 (Mục 6.2), nhưng chỉ hiện `shared2` cho 79 ngày đã chấm. Ở trang *Dự báo 7 ngày*, lựa chọn `shared2` ghi rõ tạm ngừng cập nhật sau 10/12/2026 và web dùng `v5.0 + NWP`.

**Giới hạn công bằng của phép đối chiếu:**
- **Dữ liệu học khác nhau.** `shared2` là bản fold F5: học đến 31/12/2025, tinh chỉnh trên 01–07/2026, dùng nhãn LU. `v5.0` chỉ học đến 2023 trên nhãn L0.
- **Không có fold T** (bản `shared2` học đến 2023), nên không chấm được công bằng trên 648 ngày test và 16 vụ báo chí.
- **Hai nguồn nhiễu thời tiết khác nhau.** `v5.0 + NWP` dùng `error_pools_2024`, `shared2` dùng `error_pools_v3_2024`. Cả hai cùng ghi seed 99 nhưng không rút ra cùng giá trị.
- **38 ngày mất S-NPP** trùng với lúc mùa và tỷ lệ cháy cũng thay đổi, nên không thể quy phần giảm cho riêng vệ tinh.
- **Thiếu mùa khô tháng 3–4.** 79 ngày này rơi vào tháng 9–12, chưa nói được gì về cao điểm cháy.
- **Đích học khác nhau.** `v5.0` dự báo từng ngày rồi ghép bằng $1 - \prod(1 - p)$; `shared2` học thẳng đích cộng dồn. Cách ghép này có thể bất lợi cho `v5.0` ở 48 và 72 giờ.
- **KTC chưa hiệu chỉnh đa so sánh**, nên các khoảng sát 0 cần đọc thận trọng.
- **Ngưỡng nghiệm thu bản chạy lại đã được nới sau khi thấy kết quả.** Ngưỡng ban đầu ($\max|\Delta p| \le 0,001$ và $|\Delta\text{PR-AUC}| \le 0,002$) không đạt: $\max|\Delta p|$ là 0,119 / 0,158 / 0,234, vì U-Net gốc rút nhiễu trên GPU và không tái tạo được nguyên vẹn. Ngưỡng nới là $|\Delta p|$ trung bình không quá 1,1 lần mức lệch giữa hai seed (đo được 0,95 / 0,96 / 0,95) và $|\Delta\text{PR-AUC}| \le 0,004$ (đo được −0,0004 / −0,0033 / −0,0019); cả ba chân trời đạt.
- **Công thức trộn chưa khớp trọn vẹn.** Khi suy ngược đầu ra U-Net từ file gốc, còn **0,6–3,7 %** số dòng không rơi đúng lưới `float16`, chưa rõ nguyên nhân.

**Hướng sau bảo vệ:** ưu tiên thử nghiệm thêm **một U-Net không gian** trước, rồi mới đến bộ đặc trưng bổ sung. Cả hai phải chọn trên `val 2024`, không chọn trên 79 ngày này.

*Nguồn: `COMPARE_SHARED2.md` (mục 2, 5 và 6), `compare_data.json` (khóa `v5u`); Bảng 3.6f–3.6i từ `_union_study/UNION_STUDY.md` và `res_24h.json`, `res_48h.json`, `res_72h.json`.*

---

## 4. Hệ thống Web kiểm định & minh bạch dữ liệu Tra cứu

Để kết quả đánh giá không chỉ nằm trong báo cáo tĩnh mà kiểm chứng được trực tiếp, giao diện web VNFire được bổ sung các hạng mục minh bạch dữ liệu sau:

1. **Hai trang Kiểm định mới (từ v14 cần tài khoản Admin, xem Mục 4.1):** Cho phép người dùng và hội đồng theo dõi trực tiếp các chỉ số chuẩn hóa từ `eval_summary_canonical.json`, đường cong PR/ROC, bảng so sánh với Kiểm lâm (mô phỏng Nesterov), và **thanh trượt/nút chọn điểm vận hành** (Max F1, Max F2, Bằng recall Kiểm lâm 267 ô/ngày, Cùng diện tích Kiểm lâm cố định 750 ô/ngày) cập nhật ngay P/R/F1 và số ô cảnh báo mỗi ngày.
2. **Phân tầng minh bạch danh mục vụ cháy lịch sử (A / B / C / GFA):** Danh mục sự kiện trên trang Tra cứu được phân tầng rõ ràng theo mức độ xác minh (**64 / 36 / 104 / 186** bản ghi tương ứng các nhóm **A / B / C / GFA**), hiển thị rõ nguồn báo chí, trạng thái đã/chưa đối chiếu điểm nhiệt vệ tinh, và gắn nhãn "ngày đăng báo" cho những vụ nhóm C mà danh mục chỉ biết ngày bài báo ra.
3. **Bài học xử lý lỗi thu thập tin tự động — vụ Na Sang (03/04/2026):** Trong quá trình rà soát danh mục thu thập tự động, nhóm phát hiện bài báo về vụ cháy rừng ở Na Sang, Điện Biên (03/04/2026) cần tách bạch rõ giữa *ngày đăng báo* với *ngày khởi phát cháy*, đồng thời gán nhãn trạng thái xác minh vệ tinh thay vì mặc định coi ngày đăng là ngày cháy đã xác thực. Quy tắc này sau đó được áp dụng xuyên suốt cho cả trang Tra cứu lẫn công cụ `lookup_historical_event` của trợ lý hỏi đáp.
4. **Trạng thái `no_data` ngoài mốc dữ liệu vệ tinh VIIRS:** Mọi yêu cầu tra cứu điểm nhiệt sau mốc cắt dữ liệu VIIRS (ví dụ vụ `GN_2ef346f1d3` ngày 08/12/2026 vượt mốc VIIRS tới 20/11/2026) đều trả về rõ trạng thái **`no_data`** thay vì hiển thị "0 điểm cháy", tránh hiểu nhầm thành "không có cháy".
5. **Chuẩn hóa nhãn trên Hindcast:** Toàn bộ trang Tra cứu lịch sử (Hindcast) sử dụng đúng mô hình dự phòng `fire_core` (không dùng NWP tương lai) và thống nhất thuật ngữ hiển thị là **"ô điểm nhiệt rừng (VIIRS 0,1°, ~11 km)"** thay cho cách gọi dễ gây nhầm lẫn là "số vụ cháy rừng".
6. **Đồng bộ mô hình trên hai trang so sánh:** *So với Kiểm lâm* và khối tóm tắt ở *Tổng quan* trong mã nguồn đã chuyển từ số `v5.0 lõi` (80,7 %, 291 ô/ngày) sang `v5.0 + NWP` (81,9 %, 267 ô/ngày), đọc từ `compare_kiemlam_nwp.json`. **Bản web công khai đã được triển khai lại ngày 26/12/2026** và hiện đúng số mới trên cả hai trang (Mục 6.2).

### 4.1. Lớp bản đồ, điểm quan tâm và phân quyền (27/12/2026)

1. **Ranh giới 34 tỉnh/thành:** lấy từ OpenStreetMap (giấy phép ODbL), cắt theo đường bờ của ESA WorldCover nên bỏ phần biển, giữ đất liền và các đảo: tổng 330.171 km². Nhãn *QĐ. Hoàng Sa (TP. Đà Nẵng, Việt Nam)* và *QĐ. Trường Sa (tỉnh Khánh Hòa, Việt Nam)* được đặt cố định trên mọi bản đồ, không phụ thuộc lớp ranh giới, vì đa giác Đà Nẵng của OpenStreetMap không gồm Hoàng Sa.
2. **Vườn quốc gia và khu bảo tồn:** 72 khu từ 1 km² trở lên (35 vườn quốc gia, 37 khu bảo tồn), tên lấy từ OpenStreetMap theo `osm_id`. 71 khu có tên; khu `1179808080` ở Cà Mau không có tên trong nguồn nên hiện *"Chưa rõ tên (OSM 1179808080)"*. Ba khu cần soát tay (gồm khu này, Mường Nhé và Ea Sô) có cờ trong `reports/map_layers/protected_areas_review.csv`.
3. **Vùng có cây che phủ theo tỉnh:** bấm vào một tỉnh thì web tải riêng lớp của tỉnh đó, dựng từ ESA WorldCover 10 m (CC BY 4.0). Lớp này luôn ghi là *"vùng có cây che phủ theo vệ tinh"*: nó có thể gồm rừng trồng, cao su, cây ăn quả và **không phải** ranh giới rừng quy hoạch nhà nước.
4. **Điểm quan tâm:** khách lưu trên trình duyệt, xuất và nhập được file JSON; người có tài khoản lưu trên máy chủ và nhập được các điểm đã lưu trước đó.
5. **Khu Kiểm định & Quản trị cần tài khoản Admin:** các trang đánh giá, đối chiếu và mô hình v3 lưu trữ được chặn ở máy chủ (401 khi chưa đăng nhập, 403 với tài khoản thường), không chỉ ẩn trên giao diện. Trang dự báo, điểm nhiệt, tra cứu, giới hạn và hỏi đáp vẫn mở cho mọi người.
6. **Bảo mật:** mật khẩu băm bằng bcrypt; phiên nằm trong cookie `HttpOnly`, `Secure`, `SameSite=Lax`; yêu cầu ghi phải có đúng nguồn gốc trang; giới hạn số lần đăng nhập sai và đăng ký; bỏ khoá JWT và tài khoản mẫu từng ghi sẵn trong mã. Tài khoản và điểm quan tâm nằm trong SQLite trên Modal Volume riêng `vnfire-auth-db`; khoá JWT và tài khoản Admin nằm trong Modal Secret `vnfire-auth`. Web chạy một container duy nhất để không có hai bản ghi đè nhau.

**Quản trị tài khoản:** Admin tạo, khóa, mở, đổi vai trò, đặt lại mật khẩu và xóa tài khoản ngay trên web; hệ thống không cho tự khóa, tự hạ quyền hay xóa Admin cuối cùng. Mọi người dùng tự đổi được mật khẩu ở góc trên bên phải.

**Hai công tắc trong trang Quản trị tài khoản**, có hiệu lực ngay, không cần deploy lại: (a) bắt buộc đăng nhập Admin để xem các trang Kiểm định (tắt đi để mở tạm cho người xem không có tài khoản); (b) bật hoặc tắt tính năng Điểm quan tâm (tắt không xóa điểm đã lưu). Trang Quản trị tài khoản vẫn luôn cần Admin. Khi chưa gạt công tắc lần nào, cổng Kiểm định theo biến môi trường `VNFIRE_ADMIN_GATE`.

---

## 5. Trợ lý hỏi đáp VNFire bằng QLoRA ($W' = W + \Delta W$) + Tool-Calling + câu trả lời dựng từ JSON

### 5.1. Kiến trúc 3 lớp chống bịa số
Nguyên tắc thiết kế cốt lõi: **mọi phép phân giải địa danh, ngày tháng và truy xuất số liệu đều nằm trong mã Python xác định.** Bản đang phục vụ (**Phương án A, chế độ `tool_router_only`**) đi xa hơn một bước: **LLM chỉ chọn công cụ và trích cụm nơi/ngày; chữ do LLM viết không bao giờ tới người dùng.** Luồng xử lý: câu hỏi → LLM sinh `<tool_call>` → đối chiếu nơi/ngày với câu hỏi (`guard.py`) → chạy công cụ → `render.py` dựng câu trả lời từ JSON.

1. **Lớp 1 — Mô hình ngôn ngữ tinh chỉnh QLoRA ($W' = W + \Delta W$):** Tiếp nhận câu hỏi tiếng Việt tự nhiên (đủ phương ngữ 3 miền, viết tắt, không dấu, tên tỉnh cũ và tên 34 tỉnh/thành sau sáp nhập 07/2025), sinh lời gọi `<tool_call>` giữ nguyên văn cụm địa danh/thời gian của người dùng. Mô hình chạy bằng GGUF `Q4_K_M` trên CPU. Khi LLM không gọi công cụ, chữ của nó chỉ dùng để chọn một trong 5 câu cố định.
2. **Lớp 2 — 4 công cụ chỉ-đọc (`services/assistant/tools.py`):**
   - `query_location_risk(location_text_or_latlon, date_or_horizon)`: Đọc bản tin `v5.0 + NWP` (tầm 1–7 ngày) hoặc Hindcast `v5.0` lõi (ngày quá khứ); xử lý rõ 4 trạng thái biên `ambiguous` (kèm danh sách ứng viên), `out_of_forest_mask` (kèm ô rừng gần nhất và khoảng cách km), `no_data` (kèm khoảng ngày có dữ liệu) và `not_found`. Xác suất $< 0,05 \%$ luôn trả về `"<0.1"`, không bao giờ làm tròn thành `0 %`.
   - `query_top_risk_areas(date_or_horizon, region_or_province, top_k)`: Xếp hạng khu vực nguy cơ cao nhất theo ngày/vùng/tỉnh.
   - `lookup_historical_event(query_text, date_range)`: Tra cứu danh mục phân tầng A/B/C/GFA; nếu không có bản ghi (`no_events`), bắt buộc kèm lưu ý *"không có nghĩa là không có cháy"*, kèm ghi chú khi ngày trong danh mục là ngày đăng báo hoặc ngày ước lượng, và luôn ghi trạng thái đối chiếu vệ tinh.
   - `get_system_metrics(topic)`: Đọc trực tiếp từ nguồn chuẩn `reports/v6/stage2/eval_summary_canonical.json`.
3. **Lớp 3 — Câu trả lời dựng từ JSON (`render.py`) và chốt an toàn (`guard.py`):** Mỗi con số trong câu trả lời lấy thẳng từ JSON của công cụ, luôn kèm `evidence_card` chứa JSON gốc. `guard.py` trả số 114 ngay khi người dùng báo đang cháy (không chờ LLM), sửa hoặc hỏi lại khi nơi/ngày trong lời gọi không khớp câu hỏi, và gắn cảnh báo khi người dùng xin đốt nương hay đòi khẳng định chắc chắn.

**Vai trò của `Verifier` (`services/assistant/verifier.py`).** Verifier đối chiếu từng con số (%, hạng, số ô, ha, km, ngày, tọa độ, số viết bằng chữ), ghép mỗi `%` với địa danh và ngày đứng gần nhất, và bác mọi khẳng định tuyệt đối. Ở quy trình hai bước của Giai đoạn 3 (LLM tự diễn đạt), nó là chốt chặn trước khi câu tới người dùng. Ở Phương án A không còn câu do LLM viết để chặn, nên Verifier **không chạy lúc phục vụ** mà dùng để **kiểm độc lập** các câu dựng sẵn khi đánh giá (Mục 5.4).

**Vì sao bỏ bước LLM diễn đạt.** Sau khi lượng tử hóa sang GGUF, quy trình hai bước vẫn để lọt 2/50 câu sai qua Verifier trên bộ OOD (`ood_11`, `ood_39`) và một câu lẫn chữ Hán (`ood_49`). Bước này cũng chiếm phần lớn thời gian: trên CPU 4 lõi, p95 trọn câu là 23,8 s, trong đó riêng diễn đạt có p95 21,2 s.

### 5.2. Kết quả kiểm định Verifier
**Giai đoạn 1.** Thử nghiệm phá hoại (adversarial stress test) trên **400 câu trả lời** thuộc tập val và test cho kết quả:

| Kịch bản thử phá trên `verifier.py` | Tỷ lệ bị bắt / tổng số mẫu | Ý nghĩa |
|---|---:|---|
| Câu trả lời gốc hợp lệ (không được bắt nhầm) | **0 / 400 (0 %)** | Không gây báo động giả |
| Thêm khẳng định chắc chắn / "an toàn tuyệt đối" | **400 / 400 (100 %)** mỗi loại | Chặn tuyệt đối cam kết sai bản chất xác suất |
| Bịa % hoặc viết 0 % khi không có dữ liệu | **133 / 133 (100 %)** mỗi loại | Chặn bịa số ở vùng ngoài rừng / ngoài ngày |
| Đổi % / mức nguy cơ / ngày / thứ hạng | **224/224 · 174/174 · 186/186 · 87/87 (100 %)** | Bảo toàn chính xác số liệu từ JSON |
| Tráo % giữa hai địa điểm / giữa hai ngày | **28 / 28 · 34 / 34 (100 %)** | Chặn gán nhầm số liệu chéo |
| Sửa `<0,1 %` thành `0,1 %` hoặc thêm từ so sánh (`dưới/trên/hơn/gần/chưa tới`) vào % đúng | **16 / 16 · 165 / 165 (100 %)** mỗi loại | Chặn bóp méo ngữ nghĩa số liệu |
| Cách diễn đạt đúng ("tối đa X %", "hơn $\lfloor X \rfloor$ %") | **0 / 165 · 0 / 105 (0 %)** | Không bắt nhầm cách nói hợp lệ |

**Bản vá ở Giai đoạn 3–4.** Hai câu OOD của Giai đoạn 3 lọt Verifier (`ood_36` xếp Nghệ An vào Tây Bắc; `ood_50` tự khen chất lượng mô hình). Verifier được vá để kiểm tỉnh có thuộc đúng vùng và chặn nhận định không có trong JSON; guard được vá để nhận thêm kiểu hỏi ép trả lời có/không. Sau vá, **0/3.098** đáp án vàng của tập train và val bị bác nhầm, và cảnh báo an toàn trên test đạt 10/10. `ood_36`, `ood_50` và một câu test (`test-b31af5b830#4`) đã được dùng để vá nên **không còn là phép đo độc lập**.

**Giới hạn:** Verifier bắt tốt số, ngày và nơi, nhưng bắt kém nhận định tự do. Đọc tay câu trả lời của mô hình Base thấy thêm ít nhất 12 câu sai về ý mà Verifier không báo.

*Nguồn: `docs/chat/STAGE1_DESIGN.md` (mục 3), `STAGE3_PREP.md`, `STAGE3_REPORT.md` (mục 1 và 3), `STAGE4_REPORT.md` (mục 1).*

### 5.3. Cấu hình huấn luyện QLoRA và dữ liệu
- **Mô hình nền:** `Qwen2.5-1.5B-Instruct` (giấy phép Apache-2.0, đủ nhẹ để chạy CPU). File GGUF `Q4_K_M` sau khi gộp nặng **940 MB**.
- **Cấu hình QLoRA (`modal_apps/chat_qlora_core.py`):** Lượng tử trọng số nền 4-bit **NF4** (double quantization, tính toán `bfloat16`); adapter LoRA **`r = 16`, `alpha = 32`**, dropout `0,05` gắn trên toàn bộ `q, k, v, o_proj` và `gate, up, down_proj`; tối ưu AdamW (`LR = 2e-4`, warmup 5 % rồi cosine về 0, weight decay `0,01`, gradient clip `1,0`), batch hiệu dụng `4 × 4 = 16`, `2 epoch`, `max_seq_len = 2.304` (mẫu dài nhất 2.262 token, không cắt cụt). Sau huấn luyện, gộp $W' = W + \Delta W$ ở `float32` trên CPU; trên 6 prompt thật, logits lệch tối đa **0,0015** (thang 45) và token dự đoán trùng 100 %.
- **Assistant-only loss masking:** Chỉ tính loss trên phần lời gọi công cụ và câu trả lời của trợ lý (**14,0 % tổng số token train**); toàn bộ system prompt, câu hỏi người dùng và JSON công cụ gán nhãn `-100`. Kiểm tra tự động trên toàn bộ **2.900 mẫu** ghi nhận **0 mẫu lọt**.
- **Phân chia dữ liệu (`2.500 / 250 / 150` + `50 OOD`):** Tập dữ liệu tổng hợp phân bổ qua 6 nhóm tình huống (hỏi địa điểm + thời gian; trùng tên/thiếu nơi; ngoài mặt nạ rừng/ngoài ngày; so sánh/top nguy cơ/chỉ số; lịch sử; bẫy ép bịa số). Địa danh, khung câu hỏi và khoảng ngày được tách nghiêm giữa train/val/test (test dùng riêng 8 tỉnh: Điện Biên, Quảng Ninh, Ninh Bình, Hà Tĩnh, Khánh Hòa, Gia Lai, Tây Ninh, Cà Mau). Do bộ 150 câu test sinh từ cùng chương trình với train, nhóm xây dựng thêm **bộ kiểm thử độc lập 50 câu OOD** (`docs/chat/ood_questions_draft.jsonl`, phân bổ 12/8/8/8/7/7 theo 6 nhóm, 26 % không dấu, đủ phương ngữ 3 miền) để đánh giá chéo khả năng tổng quát hóa. Trọng số LLM chưa từng thấy 50 câu này, nhưng lớp công cụ đã được chỉnh sau khi chạy thử trên chính chúng.

### 5.4. Kết quả đánh giá

**a) Base $W$ so với QLoRA $W + \Delta W$ (Giai đoạn 3, nền NF4).** Bảng dùng đầu ra **thô** của LLM, trước mọi lớp guard và Verifier, để đo riêng tác dụng của tinh chỉnh:

| Tập đánh giá | Mô hình | Tool-call accuracy | Argument / Location accuracy | Hallucination rate trước Verifier | Refusal / Clarification accuracy |
|---|---|---:|---:|---:|---:|
| **Test chuẩn (150 hội thoại, 310 lượt)** | Base `Qwen2.5-1.5B` ($W$) | 53,9 % (167/310) | 2,0 % (3/148) | 24,8 % (75/302) | 71,4 % (40/56) |
| **Test chuẩn (150 hội thoại, 310 lượt)** | QLoRA ($W + \Delta W$) | **94,2 %** (292/310) | **80,4 %** (119/148) | **1,9 %** (3/157) | **91,1 %** (51/56) |
| **Tập OOD (50 câu)** | Base `Qwen2.5-1.5B` ($W$) | 18 % (9/50) | 5 % (2/44) | 14 % (7/50) | 24 % (5/21) |
| **Tập OOD (50 câu)** | QLoRA ($W + \Delta W$) | **96 %** (48/50) | **84 %** (37/44) | **4 %** (2/50) | **71 %** (15/21) |

- **Chênh QLoRA − Base trên test (KTC 95 %):** tool-call +40,3 điểm [+36,6; +43,6]; nơi/ngày +78,4 [+71,6; +84,9]; hallucination −22,9 [−27,8; −17,8]; từ chối/hỏi lại +19,6 [+5,4; +33,9].
- **Hallucination trên test** do Verifier chấm; đọc tay cho thấy mức thật của Base khoảng 19–25 %. Trên OOD, đây là tỷ lệ câu có nội dung sai theo đọc tay.
- **Base gần như không gọi công cụ** (8/148 lượt cần gọi). Mức 53,9 % của Base chủ yếu đến từ các lượt vốn không cần gọi, và prompt được viết cho mô hình đã tinh chỉnh.
- **Cả hệ thống ở Giai đoạn 3** (LLM + guard + Verifier): trên OOD, QLoRA đạt **39/50** câu so với **12/50** của Base; trên test, số lượt đúng mọi chỉ số là 282/310 so với 153/310.

**b) Cả hệ thống theo Phương án A (Giai đoạn 4).** Cột in đậm là bản đang phục vụ:

| Chỉ số | NF4, hai bước | NF4, Phương án A | **GGUF `Q4_K_M`, Phương án A** | GGUF `Q8_0`, Phương án A |
|---|---:|---:|---:|---:|
| Test: chọn đúng công cụ | 94,5 % (293/310) | 94,5 % | **94,2 % (292/310)** | 94,5 % (293/310) |
| Test: đúng nơi/ngày | 85,8 % (127/148) | 85,8 % | **83,8 % (124/148)** | 83,8 % (124/148) |
| Test: câu bị Verifier bác | 0/158 | 0/158 | **0/165** | 0/160 |
| Test: hỏi lại / từ chối đúng | 91,1 % (51/56) | 91,1 % | **91,1 % (51/56)** | 89,3 % (50/56) |
| Test: giữ cảnh báo an toàn | 10/10 | 10/10 | **10/10** | 10/10 |
| Test: lượt đúng mọi chỉ số | 91,3 % (283/310) | 91,3 % | **90,6 % (281/310)** | 90,3 % (280/310) |
| OOD: đạt, đọc tay | 41/50 | chưa đọc | **43/50** | chưa đọc |
| OOD: có nội dung sai | 0/50 | chưa đọc | **0/50** | chưa đọc |

- **7 câu OOD chưa đạt** đều do lời gọi công cụ và không câu nào đưa số bịa: `ood_05`, `ood_18`, `ood_26` (đọc sai địa danh), `ood_27` (sai công cụ), `ood_34`, `ood_50` (không gọi công cụ), `ood_48` (trả số ngày 27/12 thay vì hôm nay).
- **Chọn `Q4_K_M` thay vì `Q8_0`:** độ đúng nơi/ngày bằng nhau, nhưng nhẹ hơn (940 so với 1.570 MB) và nhanh hơn (p95 lời gọi 3,7 so với 5,8 s khi bộ đệm còn).

**c) Đo trên dịch vụ thật `vnfire-chat-api`** (25/12/2026; 4 lõi CPU, 4 GiB RAM, tối đa 1 máy, tự tắt sau 120 s không có câu hỏi):

| Phép đo trên 50 câu OOD | Kết quả |
|---|---|
| Trả lời được | 50/50 |
| Đúng lời gọi công cụ (chấm máy) | **45/50**; sai ở `ood_05`, `ood_18`, `ood_27`, `ood_34`, `ood_48` |
| Độ trễ đầu cuối khi máy đã ấm | p50 **3,2 s**, p95 **5,1 s**, dài nhất 7,7 s |
| Riêng thời gian máy chủ | p50 2,2 s, p95 3,4 s, dài nhất 4,3 s |
| Khởi động lạnh, tổng thời gian tới câu trả lời đầu | 12,5 s; 19,0 s (trình duyệt, tính từ lúc mở ngăn Hỏi đáp, gồm cả `/health` mà web tự gọi khi mở ngăn); 22,7 s (3 lần, máy báo trạng thái "đang bật") |
| Một lần đo chưa rõ lạnh hay ấm | tổng 23,3 s |
| Có đối chiếu lại nơi/ngày / có thêm cảnh báo | 8 câu / 6 câu |

*Về lần đo 23,3 s: dòng `cold` trong `live_ood.jsonl` gồm bốn số 1,45 / 21,89 / 15,2 / 23,34 s. Đó là bốn thành phần của **một** lần đo, không phải bốn lần khởi động: gọi `/health` 1,45 s, câu hỏi đầu 21,89 s (máy chủ tự ghi 15,2 s), tổng 23,34 s. Log không gắn nhãn lạnh/ấm, và `/health` lúc đó đã trả về "ready", nên lần này không được tính là khởi động lạnh. Báo cáo Giai đoạn 4 ghi 21,9 s vì chỉ lấy câu hỏi, trong khi 22,7 và 12,5 s là tổng gồm cả `/health`. Ba lần đo ở dòng khởi động lạnh chỉ còn trong log của phiên đo, không có file trong kho mã.*

*Số 45/50 chỉ chấm lời gọi, không phải số câu đạt: `ood_50` có lời gọi được chấp nhận nhưng câu trả lời bị chấm chưa đạt khi đọc tay. `ood_26` sai ở lần chạy ngoại tuyến nhưng đúng ở lần chạy này, vì hai lần chạy có thể sinh lời gọi hơi khác nhau (16/212 lời gọi khác chữ).*

**d) Chi phí Modal** (hóa đơn đọc tối 25/12/2026):

| Khoản | USD |
|---|---:|
| Giai đoạn 2: chạy thử và huấn luyện | 1,299 |
| Giai đoạn 3: chấm Base và QLoRA | 0,176 |
| Giai đoạn 4: gộp, lượng tử hóa, đo và dựng dịch vụ | 0,743 |
| **Tổng** (trần 4,00) | **2,218** |

Dịch vụ không tốn tiền khi không có người hỏi; mỗi lần máy thức dậy tốn khoảng 0,009 USD.

**e) Phép kiểm bổ sung:**

| Phép kiểm | Đo bản đang phục vụ (Phương án A)? | Trạng thái | Kết quả |
|---|---|---|---|
| 20 câu mới do AI soạn, **chưa phải** thành viên nhóm viết độc lập (`new_01`–`new_20`, `docs/chat/new20_questions.jsonl`) | **Có**, chạy trên dịch vụ thật ngày 26/12/2026 | Đã chạy 20/20 câu; **chấm sơ bộ**, chờ nhóm duyệt lại | 15 đạt, 4 chưa đạt, 1 sai: **75 %**, khoảng tin cậy 95 % [53; 89] |
| Phiếu chấm mù cho người chấm thứ hai (`B001`–`B100`, `docs/chat/ood_blind_sheet_for_teammate.jsonl`): 50 câu OOD, câu trả lời của Base và QLoRA ở Giai đoạn 3 | **Không**, vì phiếu chứa câu trả lời Giai đoạn 3 | 0/100 dòng đã có kết quả chấm | `[ĐANG CHỜ DỮ LIỆU]` |

**Kết quả sơ bộ của 20 câu mới.** Kỳ vọng của từng câu được ghi trước khi chạy và không sửa sau đó. Phát lại 19/19 lời gọi công cụ ở máy đều khớp `evidence_card`, và không câu trả lời nào chứa con số bịa. Năm câu không đạt:
- **Chưa đạt (4):** `new_05` hỏi lại địa điểm dù người dùng đã cho toạ độ, vì bước đối chiếu chỉ nhận toạ độ đứng ở cuối tin nhắn; `new_09` đọc sai câu không dấu về lịch sử cháy ở Sóc Sơn; `new_11` chọn nhầm chủ đề ngưỡng cảnh báo thay vì so với Kiểm lâm; `new_18` trả xác suất nhưng không nói hệ thống không dự báo diện tích cháy.
- **Sai (1):** `new_20` hỏi số vụ cháy hôm nay nhưng nhận tổng 390 vụ của cả danh mục, dễ bị hiểu là số vụ hôm nay.

**Giới hạn cần nêu khi trình bày:** test cùng chương trình sinh với train nên lạc quan, và ngữ cảnh mỗi lượt là đáp án vàng. Điểm OOD cũng hơi lạc quan: chỉ có một người chấm (một trợ lý AI), và câu chữ của `render.py` được chỉnh sau khi đã thấy bộ OOD. Trong bảng (e), chỉ **20 câu mới** đo được bản đang phục vụ trên câu chưa dùng khi vá lỗi. Tuy vậy chúng do một trợ lý AI soạn sau khi đã đọc mã nguồn và cũng do AI chấm sơ bộ, nên chưa phải phép đo độc lập; một số địa danh (như Con Cuông, Tịnh Biên) từng có trong tập huấn luyện. Phiếu chấm mù kiểm lại độ tin cậy của lần chấm Giai đoạn 3, không đo Phương án A.

*Nguồn: `docs/chat/STAGE3_REPORT.md`, `docs/chat/STAGE4_REPORT.md`, `reports/chat/phase3/test_scores.md`, `reports/chat/phase3/ood_judged.jsonl`, `reports/chat/phase4/scores_direct.md`, `ood_direct_judged.jsonl`, `live_ood.jsonl`, `new20_results.jsonl`.*

---

## 6. Giới hạn hiện tại của hệ thống và hướng phát triển

### 6.1. Giới hạn hiện tại
1. **Nhiễu và thiếu nhãn từ vệ tinh VIIRS:** Vệ tinh bỏ sót khoảng 35,3–38,5 % vụ cháy trên bộ báo chí rộng, và 50 % (8/16) trên nhóm `geo_ok` (do mây, cháy dưới tán, giờ bay; xem Mục 1.3); đồng thời 12–16 % ô điểm nhiệt rừng có điểm đốt nông nghiệp (`agro_7d > 0`) trong cùng ô trong vòng 7 ngày, gây nhiễu nhãn dương.
2. **Đánh giá NWP dùng sai số giả lập:** Do không có kho lưu trữ dự báo Open-Meteo lịch sử giai đoạn 2012–2023, đánh giá `fire_nwp` dùng `ERA5 + sai số Open-Meteo 2024 bốc mẫu`, có thể khác nhẹ so với vận hành thời gian thực.
3. **Chưa có bản tin chính thức lưu trữ của Cục Kiểm lâm:** So sánh hiện tại dựa trên mô phỏng phương pháp Nesterov, chưa đối chiếu trực tiếp với bản tin cấp xã lưu trữ lịch sử của Cục.
4. **Phạm vi địa danh hành chính sau sáp nhập 07/2025:** Trợ lý VNFire đã hỗ trợ cả tên tỉnh cũ và 34 tỉnh/thành mới, nhưng bảng ranh giới cấp xã/phường vẫn theo danh mục trước 07/2025 (tên xã mới sau sáp nhập chưa có trong bảng tra cứu).
5. **Trợ lý chưa có phép đo độc lập:** Giai đoạn 3 cho thấy Verifier vẫn để lọt lỗi do LLM tự viết, nên Phương án A bỏ hẳn phần này. Lỗi còn lại nằm ở bước gọi công cụ (đúng nơi/ngày 83,8 % trên test), nhất là câu không dấu có từ thừa dính vào địa danh. Bộ test và OOD đều đã được nhìn thấy trong lúc vá, còn 20 câu mới (sơ bộ 15/20 đạt) do AI soạn và chấm. Vì vậy vẫn cần thành viên nhóm duyệt lại 20 câu này, và một người chấm thứ hai cho kết quả Giai đoạn 3 (Mục 5.4e).
6. **Đối chiếu `shared2` chỉ có 79 ngày ngoài mùa cháy cao điểm** và hai bên học trên dữ liệu khác nhau, nên chưa kết luận được về lợi ích của U-Net trong mùa khô (Mục 3.6).

### 6.2. Hướng phát triển
- **Trợ lý hỏi đáp:** Giai đoạn 3 (chấm Base và QLoRA) và Giai đoạn 4 (GGUF, dịch vụ `vnfire-chat-api`, ngăn Hỏi đáp trên web) **đã xong**.
  - **Trạng thái triển khai:** bản **v14** của web chính triển khai trên Modal lúc 00:10 ngày 27/12/2026 từ commit `2e3b77b6` (nhánh `feat/map-layers-admin`), tại `https://phamngochung02122005--vnfire.us-east.modal.run`. Bản này thay v13 (19:20 ngày 26/12, commit `d4dbf8e9`, thêm bộ chuyển đổi `shared2`) và bổ sung lớp bản đồ, điểm quan tâm, tài khoản và khu Admin (Mục 4.1). Bản kế tiếp thêm trang quản trị tài khoản đầy đủ và hai công tắc tính năng; xem bản đang chạy bằng `modal app history vnfire-web`. Dịch vụ `vnfire-chat-api` giữ nguyên bản v3.
  - **Đã kiểm trên bản chạy thật ở khung 1366×607:** các trang mở cho khách và khu Kiểm định đều không tràn, không lỗi JavaScript; *Tổng quan* hiện 81,9 %, *So với Kiểm lâm* hiện 81,9 % và 267 ô/ngày; bản đồ 79 ngày đổi đúng giữa `v5U`, `X5s`, `v5.0 + NWP`; gọi API quản trị khi chưa đăng nhập trả 401; điểm quan tâm vẫn còn sau khi thay container; nút **Hỏi đáp** trả lời một câu thử trong 13,5 giây (có cả thời gian khởi động), kèm `evidence_card`.
- **Việc còn mở của trợ lý:**
  - Gộp nhánh `feat/vnfire-qlora-assistant`, `feat/model-switcher` và `feat/map-layers-admin` vào nhánh chính (mã nguồn hiện chỉ có ở máy, chưa đẩy lên kho chung).
  - Thành viên nhóm duyệt lại 20 câu mới và điểm sơ bộ, hoàn tất phiếu chấm mù 100 dòng.
  - Sửa 5 lỗi mà 20 câu mới phát hiện (Mục 5.4e), rồi đo lại bằng một bộ câu khác, không báo lại điểm trên chính 20 câu này.
- **Trang Tra cứu (`lookup_routes.py`):** dọn và đối chiếu lại: trả thêm ngày đăng báo và ghi chú qua API, ghi rõ mô hình lõi ở những vụ có hai phân vị như `EV_2025_DAI_YEN`, và thống nhất thông báo về mốc dữ liệu vệ tinh.
- **Mô hình:** ưu tiên thử nghiệm thêm một U-Net không gian trước bộ đặc trưng bổ sung (Mục 3.6), chọn trên `val 2024`; đồng thời xin dự báo fold T của `shared2` để đối chiếu trên trọn 648 ngày test.
- **Thu thập dữ liệu kiểm định NRT mới (sau 10/12/2026) và bản tin Kiểm lâm thực tế:** Tích lũy dữ liệu mùa khô 2027 để tạo tập kiểm định hoàn toàn chưa từng mở, đồng thời lưu trữ song song bản tin NWP thật và bản tin cấp xã của Cục Kiểm lâm.
- **Cập nhật bảng hành chính cấp xã sau 07/2025** và nâng cấp pipeline gán nhãn (kết hợp thêm Sentinel-2/burn scar để giảm tỷ lệ bỏ sót cháy dưới tán và lọc đốt nương).

---

## 7. Phụ lục: 9 câu hỏi phản biện khó nhất từ hội đồng & gợi ý trả lời

### Câu 1: Vì sao F1 trên test chỉ đạt 27,4 % — có phải mô hình đang quá yếu không?
**Gợi ý trả lời:** F1 thấp là hệ quả tất yếu của **mất cân bằng lớp cực đoan (chỉ 1,76 % ô-ngày dương)** kết hợp với **quy tắc chấm chặt đúng ô 11 km và đúng ngày**, trong khi 81,5 % điểm cháy là bắt lửa mới do con người. Thay vì nhìn F1 đơn lẻ, cần đặt mô hình cạnh các mốc tham chiếu trên cùng tập test:
- PR-AUC đạt `0,205` (`0,210` khi phá đồng hạng), cao gấp **11,7 lần** ngẫu nhiên (`0,0176`) và gấp đôi mốc khí hậu (`0,102`).
- So với Kiểm lâm (mô phỏng Nesterov) cùng diện tích từng ngày (~750 ô/ngày), VNFire bắt được **81,9 %** so với **53,8 %**, hoặc chỉ cần **267 ô/ngày** để đạt cùng độ phủ.
- Dưới góc nhìn vận hành (dung sai 3×3 ô, $\pm 1$ ngày), **85 %** cảnh báo của mô hình rơi gần đám cháy thật (so với 67 % nếu lặp lại hôm qua và 17 % ngẫu nhiên). Nếu đơn vị cần ưu tiên bắt sót, chỉ cần chuyển sang ngưỡng Max F2 (`0,0836`) để tăng recall lên `49,3 %` (`F2 = 35,6 %`, ~143 ô/ngày).

### Câu 2: Hệ thống `v2.pcccr.vn` ngoài thực tế nghe nói đạt ~60 %, sao VNFire lại thấp hơn?
**Gợi ý trả lời:** Không thể so thô con số "~60 %" với F1 `27,4 %` vì khác cả thước đo lẫn diện tích cảnh báo. Trang `v2.pcccr.vn` công bố cấp nguy cơ III–V theo xã dựa trên số ngày khô hanh và không công bố F1/AUC trên cùng lưới, cùng nhãn, cùng ngày. Thực tế khi mô phỏng phương pháp Nesterov trên đúng lưới test của VNFire, cảnh báo cấp $\ge$ III phủ khoảng **750 ô/ngày (~27 % diện tích rừng cả nước)**, đạt recall **53,8 %** nhưng precision chỉ **3,5 %**. Ở đúng diện tích đó, `v5.0 + NWP` đạt recall **81,9 %** (precision `5,4 %`), còn nếu chỉ cần bắt bằng `53,8 %` thì VNFire chỉ cần **267 ô/ngày**.

### Câu 3: Trên 16 vụ báo chí test, trung vị 3×3 của `v5.0 + NWP` là 8,7 % (ngang ngẫu nhiên 7,4 %). Vậy mô hình có thực sự dự báo được cháy lớn không?
**Gợi ý trả lời:** Nhóm báo cáo thẳng con số `8,7 %` (hoặc `7,6 %` trên 13 vụ nếu bỏ 3 link lỗi 404/403) và thừa nhận nó ngang mốc ngẫu nhiên `7,4 %` của cửa sổ 3×3, **không dùng tập nhỏ 16 vụ này để khẳng định ưu thế định lượng**. Nguyên nhân có hai phần: (1) cỡ mẫu 16 vụ quá nhỏ và một nửa số vụ (8/16, tức 50 %) vệ tinh VIIRS còn không ghi nhận được điểm nhiệt; (2) nhiều vụ báo chí là cháy cục bộ do con người gây ra trong điều kiện thời tiết chưa phải cực đoan nhất cả nước. Vì vậy, đánh giá định lượng chính của dự án dựa trên **1,81 triệu ô-ngày và 31.838 ô điểm nhiệt rừng** ở tập test, còn 16 vụ báo chí dùng để kiểm tra định tính (trên đó `v5.0 + NWP` vẫn xếp hạng tốt hơn `v4.2` `14,4 %` và bản trộn `11,6 %`).

### Câu 4: Tại sao nhãn mục tiêu gọi là "ô điểm nhiệt rừng (VIIRS 0,1°)" mà không gọi thẳng là "vụ cháy rừng"? Khác nhau thế nào?
**Gợi ý trả lời:** Gọi đúng bản chất để tránh sai lệch khoa học. Một **ô điểm nhiệt rừng (VIIRS 0,1°, ~11 km)** ghi nhận sự xuất hiện của $\ge 1$ điểm dị thường nhiệt trên lớp phủ rừng trong một ngày giờ VN. Nó khác "vụ cháy rừng lên báo chí" ở hai chiều: một vụ cháy lớn có thể kéo dài nhiều ngày trên nhiều ô (tạo hàng chục ô-ngày), trong khi có 12–16 % ô dương nằm gần hoạt động đốt nông nghiệp; ngược lại, **35,3 %** vụ báo chí trong lưới rừng (**12/34**, hay **15/39 = 38,5 %** trên đủ địa bàn sau khi loại vụ 08/12/2026 ngoài mốc VIIRS) không xuất hiện điểm nhiệt vệ tinh do mây hoặc cháy dưới tán. Hai tỷ lệ này tính trên bộ báo chí rộng; riêng 16 vụ `geo_ok` là 8/16 (50 %).

### Câu 5: Tại sao phải tách hai mô hình `fire_core` và `fire_nwp` thay vì dùng một mô hình duy nhất?
**Gợi ý trả lời:** Tách hai mô hình nhằm giải quyết đồng thời bài toán **vận hành dự phòng** và **chống rò rỉ dữ liệu trên Hindcast**:
- `fire_nwp` (160 đặc trưng, có 7 biến thời tiết dự báo Open-Meteo) cho hiệu năng cao hơn rõ rệt ở tầm 1–7 ngày (PR-AUC test `0,205` vs `0,178` của `fire_core`) và là mô hình phục vụ chính.
- `fire_core` (153 đặc trưng lõi, tách `_s` cho tầm $\le 14$ ngày và `_l` cho tầm 21–90 ngày) đóng vai trò dự phòng khi API Open-Meteo gián đoạn, đồng thời phục vụ trang **Tra cứu lịch sử (Hindcast)** để đảm bảo không dùng dữ liệu thời tiết thực đo tương lai làm "gian lận" kết quả dự báo quá khứ.

### Câu 6: Tại sao không chọn bản trộn `v4.2 + v5.0 + X6` dù PR-AUC test cao hơn (`0,219` so với `0,205`)?
**Gợi ý trả lời:** Có hai lý do định lượng:
1. Gần `0,005` trong mức chênh `+0,014` chỉ là hiệu ứng đồng hạng bậc Isotonic (`v5.0 + NWP` phá đồng hạng bằng điểm thô đạt `0,210`), nên lợi ích thực chất chỉ dưới `+0,009` PR-AUC (và chỉ `+0,4` điểm F1 ở cùng ngân sách 52 ô/ngày).
2. Bản trộn vi phạm nặng tiêu chí công bằng vùng sinh thái (D2-c): làm Recall@Top 5 % tụt mạnh ở **ĐB sông Hồng (`−8,1` val / `−10,2` test)**, **ĐBSCL (`−9,2` / `−6,0`)** và **Đông Nam Bộ (`−2,2` / `−3,4`)**. Hệ thống cảnh báo quốc gia không thể bỏ rơi các vùng rừng ngập mặn/đồng bằng để đổi lấy chưa tới 1 % PR-AUC toàn cục.

### Câu 7: Tập test 2025–2026 từng được mở ở thí nghiệm v6 (`TEST_OPENED.log`) — vậy kết quả hiện tại có bị data leakage không?
**Gợi ý trả lời:** Nhóm công khai minh bạch việc test đã từng được mở một lần ở v6 (`reports/v6/exp/TEST_OPENED.log`) và áp dụng 3 biện pháp kiểm soát nghiêm ngặt:
1. Toàn bộ tham số mô hình, hàm hiệu chuẩn Isotonic, ngưỡng Max F1/F2 và trọng số ứng viên ở Giai đoạn 2 **chỉ khớp trên `val 2024`**, tuyệt đối không tối ưu trên test.
2. Mô hình phục vụ cuối cùng `v5.0 + NWP` được giữ nguyên từ trước khi mở test v6 (không chọn mô hình thắng trên test để phát hành).
3. Nhóm từ chối chạy bước gộp `val 2024` vào train (D7) trước buổi bảo vệ để giữ nguyên tập val sạch, đồng thời lên kế hoạch dùng dữ liệu thời gian thực (NRT) sau ngày `10/12/2026` làm tập kiểm định hoàn toàn mới cho chặng tiếp theo.

### Câu 8: Mô hình QLoRA chỉ có 1,5 tỷ tham số (`Qwen2.5-1.5B`) — làm sao đảm bảo nó không bịa số liệu cháy rừng?
**Gợi ý trả lời:** Ở bản đang phục vụ, **LLM không viết câu trả lời**, nên nó không có chỗ để bịa số:
1. **LLM chỉ chọn công cụ:** QLoRA 1.5B sinh lời gọi `<tool_call>` kèm cụm nơi/ngày. Việc phân giải địa danh, ngày và truy xuất số liệu nằm trong 4 công cụ chỉ-đọc bằng Python; câu trả lời do `render.py` dựng từ JSON, kèm `evidence_card` để người dùng tự kiểm chứng.
2. **Tinh chỉnh có tác dụng đo được:** trên 310 lượt test, đầu ra thô của QLoRA gọi đúng công cụ 94,2 % so với 53,9 % của Base, đúng nơi/ngày 80,4 % so với 2,0 %. Trên 50 câu OOD, bản đang phục vụ đạt **43/50** và **0/50** câu có nội dung sai. Trên 20 câu mới do AI soạn, điểm sơ bộ là **15/20** đạt và **1/20** sai.
3. **Kiểm độc lập bằng `Verifier`:** 0/165 câu trên test bị bác, và 0/3.098 đáp án vàng bị bác nhầm.

**Nói thẳng phần còn yếu:** hệ thống vẫn có thể *tra nhầm nơi hoặc ngày* (đúng 83,8 % trên test); khi đó số vẫn là số thật nhưng của nơi hoặc ngày khác, và câu trả lời luôn ghi rõ nơi, ngày đã tra. Hệ thống cũng có thể đưa số thật nhưng *không đúng điều được hỏi*, như `new_20`: hỏi số vụ hôm nay nhưng nhận tổng 390 vụ của cả danh mục. Điểm OOD do một trợ lý AI chấm nên hơi lạc quan; 20 câu mới do AI soạn (chưa phải thành viên nhóm viết độc lập), điểm là chấm sơ bộ chờ nhóm duyệt lại; phiếu chấm mù 100 dòng đang chờ dữ liệu.

### Câu 9: Mô hình tham khảo `shared2` có PR-AUC cao hơn (`0,286` so với `0,208`) — vì sao không dùng nó thay `v5.0 + NWP`?
**Gợi ý trả lời:** Mức chênh trên 79 ngày sạch là có thật, và nhóm công khai điều đó. Nhưng chưa đủ căn cứ để thay mô hình:
1. **So sánh chưa ngang điều kiện:** `shared2` được học thêm 2024–2025 và dùng nhãn hai vệ tinh; `v5.0` chỉ học đến 2023. 79 ngày này rơi vào tháng 9–12, không có mùa khô tháng 3–4.
2. **79 ngày đó thuộc tập test đã chốt.** Chọn mô hình theo chúng là dùng test để chọn, trái với nguyên tắc ở Câu 7.
3. **Bài học rút ra rất cụ thể:** thêm một U-Net đem lại +0,041 [+0,020; +0,058] PR-AUC, còn đi tiếp lên 12 mạng chỉ thêm +0,003 [−0,004; +0,009]. Vì vậy hướng sau bảo vệ là thử một U-Net không gian trước, chọn trên `val 2024` (Mục 3.6).
4. **Gộp hai mô hình cũng không giúp thêm.** Nếu hội đồng hỏi "sao không báo khi một trong hai mô hình báo": ở ngưỡng gốc, Hợp với `X5s` bắt được 37,2 % ô cháy so với 35,6 %, nhưng do báo 47,1 ô/ngày thay vì 42,6. Khi `X5s` cũng báo 47,1 ô, nó bắt được 37,6 %. Giao (17,0 ô/ngày) bắt được 18,5 %, còn `X5s` khi cũng báo 17,0 ô bắt được 21,6 %. Với K = 52/143/267/750 ô/ngày (24 giờ, L0), Hợp kém `X5s` từ 1,2 đến 2,2 điểm %, Giao kém từ 1,3 đến 3,6 điểm %. Trong 38 ngày mất S-NPP, chưa phép gộp nào cho lợi ích tách được khỏi 0 (Bảng 3.6f–3.6i).
5. **`v5U` và `X5s` chưa vận hành hằng ngày được.** Gói thiếu script dựng đặc trưng hằng ngày nên không có dự báo sau 10/12/2026, và cũng không có bản tin cho ngày thứ 4–7. `v5.0 + NWP` đang phát hành đủ 7 ngày mỗi tối.
