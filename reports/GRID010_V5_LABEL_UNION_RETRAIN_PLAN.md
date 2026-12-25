# GRID 0.1° — KẾ HOẠCH GỘP NHÃN NHIỀU VỆ TINH VÀ TRAIN LẠI TOÀN BỘ (v5, 23/12/2026)

Đã chốt: **tầng B (vùng theo dõi cháy mới) dùng 40 vùng 3×3 mỗi ngày**. Với v3, mức này phủ được 52–53% vụ cháy mới ở khung 24h.

Kế hoạch này dựa trên hai lần kiểm toán chạy trên CPU máy, không train:

| Script | Kết quả |
|---|---|
| `ml_pipeline/06_grid010/16_g010_label_sources_audit.py` | `data/05_multimodal_fusion/g010/g010_label_sources_audit.json` |
| `ml_pipeline/06_grid010/17_g010_data_inventory_audit.py` | `data/05_multimodal_fusion/g010/g010_data_inventory.json` |

Mốc so sánh (v3 chấm trên nhãn cũ và nhãn gộp) nằm trong `g010_v3_union_baseline.json`.

---

## 1. Nhãn hiện tại hẹp đến mức nào

Nhãn đang dùng (gọi là **L0**) là "ô có cháy rừng trong ngày", lấy theo quy tắc sau:
- **Chỉ một vệ tinh mỗi ngày.** Dùng S-NPP; ngày nào S-NPP không có dữ liệu thì thay bằng NOAA-20.
- **Chỉ lớp rừng.** Lớp rừng gồm ESA WorldCover cây gỗ và rừng ngập mặn, cộng cây bụi/cỏ có độ che phủ cây (Hansen) ≥ 30%.
- **Bỏ** điểm độ tin cậy thấp, nguồn nhiệt công nghiệp và đốt đồng.

Gói vnfire chọn một vệ tinh để nhãn không bị "trôi". Lý do: từ 04/2018 có thêm NOAA-20, số lần bay qua tăng gấp đôi, nên số điểm cháy tự tăng dù thực tế không cháy nhiều hơn.

Cái giá của lựa chọn đó, đo trên 0.1°:

| Đo | Kết quả |
|---|---|
| Ô-ngày cháy 2019–2025: nhãn gộp VIIRS (S-NPP ∪ NOAA-20, rừng + cây bụi) so với L0 | **+64%** (tỉ lệ 1,64 so với nhãn một vệ tinh cùng lớp) |
| Vụ cháy mới 2019–2025 | L0 có 19.057 vụ; nhãn gộp có 21.355 vụ |
| Ô cháy mới theo nhãn gộp mà L0 **không thấy gì** trong 3×3, ±1 ngày | **34%** |
| Điểm bắt đầu cháy của Global Fire Atlas (độc lập, suy từ vết cháy MCD64A1) khớp với nhãn trong 3×3, ±1 ngày | L0 **62%**; gộp VIIRS **70%**; gộp VIIRS + MODIS **71%** |
| **"Báo nhầm" của v3** (fold B 2024, 24h, top 19.877 ô) mà thực ra **có cháy** theo nhãn gộp | **30%** |
| Precision của v3 ở cùng số cảnh báo | 0,31 (L0) → **0,49** (gộp VIIRS) → 0,52 (gộp + MODIS) |

**Kết luận:** gần một phần ba số "báo nhầm" thực ra là cháy mà vệ tinh chính không thấy, còn vệ tinh kia thì thấy. Nhãn L0 vừa phạt oan mô hình, vừa dạy mô hình bỏ qua các ca cháy đó.

## 2. Bài học từ hai thí nghiệm nhãn trước

| Thí nghiệm | Làm gì | Kết quả | Vì sao kết luận cũ chưa đủ |
|---|---|---|---|
| vnfire E4 (0.1°) | Train trên nhãn mọi vệ tinh VIIRS + cây bụi | PR-AUC **chấm trên L0** giảm 0,234 → 0,215 | Chấm trên nhãn hẹp: mô hình học rộng hơn thì đương nhiên bị chấm thấp |
| v5.6 (0.25°) | Train trên nhãn gộp FIRMS ∪ MCD64A1 | FIRMS PR −0,007; **PR trên nhãn gộp +0,004** | Hướng đúng nhưng nhỏ; MCD64A1 trễ 1–2 tháng nên không dùng được khi vận hành |

**Bài học:** đổi nhãn tức là đổi thước đo. Phải **chốt nhãn đánh giá trước**, và phải có **một thước đo độc lập** với cả hai nhãn để tránh tự chấm cho mình. Ở đây thước đo độc lập là Global Fire Atlas và danh sách vụ cháy báo chí.

## 3. Kế hoạch gộp nhãn

### 3.1 Nhãn train mới **LU** (VIIRS 2 vệ tinh, rừng + cây bụi)

**Định nghĩa:** ô có ≥ 1 điểm VIIRS loại 0 (cháy thực vật), độ tin cậy n/h, lớp rừng **hoặc** cây bụi/cỏ, ngoài nguồn công nghiệp, trong ngày giờ Việt Nam.

**Nguồn theo giai đoạn:**

| Giai đoạn | Nguồn | Ghi chú |
|---|---|---|
| Đến 03/2018 | S-NPP | Chỉ có một vệ tinh |
| 04/2018 → 02/11/2026 | S-NPP ∪ NOAA-20 | |
| Sau 02/11/2026 (S-NPP ngừng) | **NOAA-20 ∪ NOAA-21** | |

Vận hành từ nay về sau có đúng **2 vệ tinh VIIRS**, cùng số vệ tinh với lịch sử 2018–2026. Vì vậy nhãn train từ 2018 khớp với nhãn vận hành, và **không cần tải lại NOAA-21 lịch sử**.

**Không đưa vào nhãn train:**
- **Đốt đồng (agro):** không phải cháy rừng. Lớp này vẫn giữ làm đặc trưng.
- **Độ tin cậy thấp:** quá nhiều nhiễu.

**Ngày hợp lệ:** có ít nhất 1 vệ tinh VIIRS trả dữ liệu. Thêm cờ `n_sensor_label` cho số vệ tinh trả dữ liệu ngày đó.

### 3.2 Xử lý "trôi" do số vệ tinh (2012–2017 có 1, 2018+ có 2)

Train thử hai cách rồi chọn bằng tiêu chí ở mục 3.6:

- **U-cond:** train toàn bộ 2012–2025, thêm đặc trưng "số vệ tinh sẽ bay qua trong cửa sổ nhãn".
  - Lịch quỹ đạo biết trước nên dùng đặc trưng này không rò rỉ.
  - Mô hình học được hiệu ứng "2 vệ tinh thấy nhiều hơn".
  - Khi vận hành, giá trị này luôn bằng 2.
- **U-2018:** chỉ train 04/2018–2025.
  - Mất 6 năm dữ liệu nhưng nhãn đồng nhất.
  - Bù lại, số dương mỗi năm nhiều hơn 1,64 lần.

### 3.3 MODIS (Terra/Aqua): không đưa vào nhãn train, chỉ dùng chấm phụ

- MODIS chỉ thêm khoảng **+9%** ô-ngày so với gộp VIIRS. Độ khớp với Global Fire Atlas chỉ tăng 70% → 71%.
- Terra và Aqua đã quá tuổi thọ và đang trôi quỹ đạo, khả năng còn dữ liệu lâu dài thấp. Kho hiện có dừng ở 19/11/2026.
- Nếu đưa vào nhãn train, nhãn vận hành sẽ lệch với nhãn lịch sử ngay khi MODIS ngừng.
- → Dùng làm **nhãn chấm phụ L3** (VIIRS ∪ MODIS) cho các năm lịch sử. Các đặc trưng MODIS đã có trong cube thì giữ.

### 3.4 Global Fire Atlas (MCD64A1): thước đo độc lập, không làm nhãn train

- Đã có sẵn trong máy: `raw/gfa/SHP_ignitions.zip`, 56.391 điểm bắt đầu cháy trong các ô, từ 07/2010 đến 02/2026.
- Dữ liệu này dựng từ **vết cháy** chứ không từ điểm nhiệt, nên nhìn thấy cả đám cháy bị mây che lúc vệ tinh bay qua.
- Ngày cháy suy từ vết cháy có sai số vài ngày, và sản phẩm ra trễ 1–2 tháng. Vì vậy chỉ dùng để chấm đối chứng.
- Chỉ tiêu: tỉ lệ điểm bắt đầu cháy nằm trong 40 vùng theo dõi/ngày.
  - Mốc v3: 13–14% ở 24h, 13% ở 72h.
  - Con số thấp vì điểm bắt đầu cháy GFA gồm cả cháy ở vùng đang cháy, còn 40 vùng chỉ đặt trên ô sạch.

### 3.5 Himawari-8/9 AHI: tùy chọn, giai đoạn sau

- Vệ tinh địa tĩnh, chụp 10 phút một lần, độ phân giải 2 km, có từ 07/2015. Sản phẩm điểm cháy (WLF) của JAXA P-Tree **cần đăng ký tài khoản miễn phí** (FTP).
- Ưu điểm: thấy được cháy trong khoảng 14–17h, giữa hai lần vệ tinh quỹ đạo cực bay qua.
- Nhược điểm: điểm cháy 2 km chỉ thấy đám lớn, báo giả nhiều.
- Nếu làm: chỉ nhận điểm AHI khi lặp lại ≥ 2 giờ, hoặc được VIIRS xác nhận trong 3×3, ±1 ngày. Dùng trước hết làm **nhãn chấm phụ** và **đặc trưng phát hiện sớm**, chưa đưa vào nhãn train.

### 3.6 Nhãn chấm và tiêu chí chấp nhận (chốt trước khi chạy)

**Nhãn chấm:**
- Chính: **LU** (gộp VIIRS).
- Phụ: L0 (để so được với v3), L3, Global Fire Atlas, vụ cháy báo chí cấp A/B (`data/events`).

So sánh mô hình train trên LU với mô hình đối chứng: cùng đặc trưng v4, nhưng train trên L0. Chấm trên fold A (2023) và fold B (2024), cửa sổ 24/48/72h, bootstrap ghép cặp theo ngày.

Mô hình mới được nhận khi đạt cả 3 tiêu chí sau:
1. PR-AUC trên LU tăng, cận dưới khoảng tin cậy > 0, trên **cả 2 fold** ở **≥ 2/3 cửa sổ**.
2. Độ phủ vụ cháy mới theo LU ở 40 vùng/ngày không giảm (cận dưới > −1 điểm).
3. **Thước đo độc lập:** độ phủ điểm bắt đầu cháy GFA ở 40 vùng/ngày không giảm (cận dưới > −1 điểm). Tiêu chí này chặn việc "tự chấm cho mình".

PR-AUC trên L0 chỉ để báo cáo. Nó gần như chắc chắn giảm nhẹ và không được dùng để quyết định.

**Mốc hiện tại của v3** (đã đo; 48h tính ở bước R2):

| Fold / cửa sổ | PR-AUC L0 | PR-AUC LU | Độ phủ 40 vùng (L0) | Độ phủ 40 vùng (LU) | GFA 40 vùng |
|---|---|---|---|---|---|
| A 2023 24h | 0,290 | 0,383 | 50,7% | 51,8% | 14,3% |
| A 2023 72h | 0,436 | 0,534 | 45,0% | 44,2% | 13,0% |
| B 2024 24h | 0,255 | 0,363 | 52,4% | 53,1% | 13,0% |
| B 2024 72h | 0,420 | 0,532 | 47,9% | 47,4% | 12,6% |

**Nói thẳng:**
- PR-AUC từ khoảng 0,26 lên 0,36 chủ yếu do **chấm lại bằng nhãn đầy đủ hơn**. Mô hình không giỏi lên.
- Phần mô hình thật sự tốt lên nhờ train trên LU chưa biết. Ở 0.25°, mức tăng tương tự chỉ khoảng +0,004–0,005.
- Khi báo cáo, phải tách rõ hai phần này.

---

## 4. Kiểm kê dữ liệu: kết quả và việc phải sửa

| Nhóm | Tình trạng | Việc phải làm khi train lại |
|---|---|---|
| Thời tiết ERA5-Land (t, rh, vpd, gió, mưa, srad, FWI, swvl1–3, u/v) | Đủ 2011-01-01 → 2026-12-10. Không thiếu ngày. Không trôi theo năm (độ lệch ≤ 0,15 sd) | Giữ |
| Tĩnh 0.1° (16 cột) | Đủ, không NaN, không cột hằng | Giữ |
| MODIS VI/LST | NaN 0,2–0,4%. **Thiếu composite 07–10/2025**: dùng giá trị cũ, `vi_age` tới khoảng 130 ngày đầu 11/2025 (riêng 1 ô biên tới 390 ngày) | Giữ; `vi_age`/`lst_age` cho mô hình biết dữ liệu đã cũ |
| Lịch sử cháy (`ff_*`, `nb*_ff_*`, `days_since_ff`, `ep_*`, `dist_*`, `upw_*`, `b3_ff_*`, `clim_ff`) | Dựng từ **L0**. Khi đổi nhãn train, các đặc trưng "cháy trong quá khứ" phải dựng lại cùng định nghĩa nhãn | **Dựng lại trên LU.** Giữ thêm bản L0 làm đặc trưng phụ nếu sàng lọc cho thấy có ích |
| Các đặc trưng mọi vệ tinh (`vall_*`, `anyf_3d`, `days_since_anyf`, `n_viirs`) | **Trôi rõ ở 2018**, mạnh nhất là `n_viirs` (độ lệch 1,55 sd) | Gần trùng với LU nên gộp lại. Giữ `n_viirs`/`n_modis` làm biến điều kiện |
| Ngày nhãn không hợp lệ | **01/08–22/09/2026 (53 ngày**, FIRMS mất dữ liệu), 17–19/11/2025, cộng 48 đoạn ngắn | Trong các đoạn này, đặc trưng lịch sử cháy đang đọc là "không cháy". Phải coi là **thiếu**: thêm `valid_frac_30d` và loại dòng train có t0 trong 30 ngày sau đoạn mất dài |
| Điểm cháy NRT vận hành | Kho NRT **chỉ có NOAA-20** (15/11 → 15/12/2026), **không có NOAA-21** | Sửa luồng NRT để lấy cả NOAA-21; nên có `FIRMS_MAP_KEY` (hiện `.env` chưa có) |
| Global Fire Atlas | Hết ở 02/2026 | Chỉ dùng chấm đến 2025 |
| Gió/mây dự báo Open-Meteo | 2024, 64 ô | Không dùng (sàng lọc S1 cho kết quả âm) |

---

## 5. Kế hoạch train lại toàn bộ

Tất cả chạy trên **CPU máy**. Ở bước sàng lọc S1, mỗi lần train mất 1,5–3 phút. **Không cần Modal**, trừ bước tùy chọn R7.

| Bước | Việc | Ở đâu | Thời gian ước tính |
|---|---|---|---|
| **R0** | Script 18: dựng nhãn LU, `label_valid_U`, `n_sensor_label`, cùng các khối chấm L3, GFA và vụ báo chí trên lưới. Đối chiếu số dương theo năm với bảng mục 1 | CPU | 15 phút |
| **R1** | Dựng lại đặc trưng lịch sử cháy trên LU vào một thư mục chồng (`data/v5/cube/feat_lu/`) mà không ghi đè cube cũ. Thêm `valid_frac_30d` và số vệ tinh trong cửa sổ nhãn. Ổ D còn 142 GB, đủ chỗ | CPU | 20–30 phút |
| **R2** | **Sàng lọc nhãn** (fold B, rồi xác nhận fold A, 24/48/72h): T0 = A_new trên L0 (đối chứng); T1 = A_new trên LU, U-cond; T2 = A_new trên LU, U-2018; T3 = T1 thêm bản đặc trưng L0. Chấm theo mục 3.6 | CPU | 2–3 giờ |
| **R3** | Tinh chỉnh nhẹ cho nhãn mới, vì tỉ lệ dương tăng 1,6 lần: Optuna khoảng 30 lần thử trên fold B 24h (num_leaves, min_data, tỉ lệ âm, alpha vùng), seed-bag 3. Chỉ nhận khi qua tiêu chí 3.6 trên fold A | CPU | 2–3 giờ |
| **R4** | Chính sách cảnh báo trên fold A+B. Tầng A: ngưỡng F1 toàn quốc chọn trên năm tune, chấm theo LU. Tầng B: **40 vùng/ngày**, NMS trên ô sạch theo LU. Báo cáo song song L0 và LU; so với Kiểm lâm như script 09 | CPU | 30 phút |
| **R5** | Train bản cuối trên toàn bộ dữ liệu sạch: train 2012 (hoặc 04/2018) → 2025, tune 01–07/2026 (trước đoạn mất dữ liệu FIRMS), mỗi cửa sổ một mô hình. Test 2025–26 đã dùng nên **không chấm lại Test** để chọn | CPU, âm mẫu 15% | khoảng 30 phút |
| **R6** | Vận hành: luồng NRT lấy NOAA-20 + NOAA-21, gán nhãn LU, xuất tầng A và 40 vùng tầng B. **Chạy bóng (shadow mode) từ 01/01/2027**, khóa mô hình, báo cáo tháng theo LU, L0 và vụ báo chí. Đây là Test sạch duy nhất còn lại | CPU | — |
| R7 (tùy chọn) | Mô hình không gian (U-Net nhỏ trên lưới 148×74, học phần dư của LightGBM). Chỉ làm nếu R2–R5 xong, còn credit Modal và anh/chị đồng ý; ở 0.25° cách xếp chồng không gian E5 cho kết quả âm | Modal GPU | 1 phiên |

**Giữ nguyên, không thử lại** (đã có bằng chứng âm):
- E3: hạ trọng số nhãn.
- E5: xếp chồng không gian kiểu L2.
- Mô hình riêng cho tầng B.
- Gió dự báo.
- Ngưỡng riêng từng vùng.
- Stacker 5 thành phần ở 48/72h.
- Refit ×2.

---

## 6. Rủi ro

| Rủi ro | Cách kiểm soát |
|---|---|
| Nhãn LU làm metric đẹp lên nhờ "đổi thước", không phải nhờ mô hình tốt hơn | Tiêu chí 3.6 so trên cùng nhãn chấm, có thêm thước đo độc lập GFA; báo cáo tách hai phần |
| U-cond học sai hiệu ứng số vệ tinh | So với U-2018; kiểm tra xác suất dự báo của năm 2016 so với 2019 trên cùng điều kiện thời tiết |
| Cây bụi/cỏ làm tăng cảnh báo ở vùng đốt nương | Báo cáo precision theo lớp rừng và cây bụi; nếu cây bụi kéo precision rừng xuống, thử LU-rừng (gộp vệ tinh, chỉ lớp rừng) |
| NOAA-21 khác S-NPP (độ nhạy, giờ bay) | Khi có NRT/archive NOAA-21, so tỉ lệ số điểm NOAA-21/NOAA-20 theo tháng, giống cách vnfire đã kiểm S-NPP/NOAA-20 (0,99) |
| Mất dữ liệu FIRMS như 08–09/2026 lặp lại | `valid_frac_30d` và loại dòng train sau đoạn mất dài; khi vận hành, báo cảnh báo kèm cờ "lịch sử cháy không đầy đủ" |

## 7. Việc cần anh/chị làm

1. **Đăng ký FIRMS MAP_KEY** (miễn phí, https://firms.modaps.eosdis.nasa.gov/api/map_key/) rồi thêm `FIRMS_MAP_KEY=...` vào `.env`. Cần để lấy NOAA-21 cho vận hành và kiểm tra NOAA-21 so với NOAA-20.
2. (Tùy chọn) Đăng ký JAXA P-Tree nếu muốn thêm Himawari ở giai đoạn sau.
3. Đồng ý chạy R0 → R5 trên máy. Không dùng Modal.
