# Bàn giao: hiện trạng VNFire v4.2 và kế hoạch cải tiến mô hình lớn (v5)

Ngày viết: 21/12/2026. Viết để một phiên làm việc mới (người hoặc Claude) đọc xong là làm tiếp được, không cần lịch sử chat.

---

## 1. Hiện trạng hệ thống

> **Cập nhật 22/12/2026: v5.0 đã lên sản phẩm.** Volume `vnfire-v4` (tài khoản `phamngochung02122005`): `/models/v4` = v5.0, `/models/v4_2` = v4.2 (bản sao lưu).
> Ở máy: `models/v4` = v5.0, `models/v4_2` = v4.2, `models/v4_2_old` = bản chụp v4.2 cũ hơn (thiếu `grid005.json`); `reports/v4` = báo cáo v5.0, `reports/v4_2` = báo cáo v4.2.
> Kết quả và đánh đổi: `reports/v5/RELEASE_V5.md`. Bảng dưới đây mô tả hạ tầng, vẫn đúng; chỗ nào ghi "v4.2" là mô hình đang phục vụ trước ngày 22/12.

| Thành phần | Ở đâu | Ghi chú |
|---|---|---|
| Web công khai | https://phamngochung02122005--vnfire.us-east.modal.run | App Modal `vnfire-web`, file `modal_apps/web_app.py`. Không cần đăng nhập. Tự tắt sau 10 phút không có ai, mở lại mất khoảng 20–30 giây. |
| Bản tin hằng ngày | App Modal `vnfire-v4-daily` (`modal_apps/daily_v4.py`) | 03:00 ERA5 · 07:15 điểm nhiệt + chấm điểm · 18:30 bản tin 1–7 ngày. Ghi vào volume `vnfire-v4`. |
| Huấn luyện v4 | `modal_apps/train_v4.py` | CPU 16 nhân, 64 GB. Các giai đoạn: era5, cube, labels, features, pools, snapshot, train, select, evaluate, events. |
| Dữ liệu và mô hình trên đám mây | Volume `vnfire-v4` của **tài khoản Modal `phamngochung02122005`** | Chứa `data/v4/...` (cube đặc trưng khoảng 5,4 GB, nhãn, điểm nhiệt, bản tin), `models/v4*`, `reports/v4*`. |
| Mô hình v4.2 ở máy | `models/v4/` (`fire_core_s/l.txt`, `fire_nwp.txt`, `rain_core.txt`, `calibrators.json`, `meta.json`) | LightGBM. Bản cũ hơn: `models/v4_0`, `v4_1`, `v4_prev`. |
| Báo cáo đánh giá | `reports/v4/` | `evaluation_v4.json`, `fire_capture_check.json`, `compare_kiemlam.json`, `events_backtest.{json,csv}`, `PROVINCE_POLICY.md`, `f1_explain.json`. |

**Tài khoản Modal.** CLI có 4 profile: `phamngochung02122005` (đang dùng; chứa volume, secret `cds-api`, `vnfire-web`), `workfast343`, `duongminh31082005`, `lionel15112005`. Người dùng có **một tài khoản Modal mới để huấn luyện**; khi bắt đầu, hỏi người dùng là profile nào. Lưu ý:
- Volume `vnfire-v4` và các secret **không tự có** ở tài khoản mới. Phải tạo lại secret `cds-api` (CDS_URL, CDS_KEY) và đưa dữ liệu lên.
- Có hai cách đưa dữ liệu: chạy lại `train_v4.py::main` từ đầu (tự upload input và tải ERA5 trong Modal), hoặc `modal volume get` từ tài khoản cũ rồi `modal volume put` sang tài khoản mới.
- Đổi profile: `modal profile activate <tên>`. **Nhớ đổi lại `phamngochung02122005`** trước khi deploy web hoặc đụng tới app hằng ngày.
- App hằng ngày và web vẫn chạy ở tài khoản cũ. Mô hình mới huấn luyện xong phải được chép vào volume `vnfire-v4` của tài khoản cũ (thư mục `models/v4`), thì bản tin và web mới dùng.

### Chạy web ở máy
```powershell
npm --prefix apps/web run build; if ($?) { python -m uvicorn services.api.main:app --port 8000 }   # mở http://127.0.0.1:8000
# hoặc khi đang sửa giao diện: cửa sổ 1 chạy API (bỏ phần build), cửa sổ 2: npm --prefix apps/web run dev  -> http://localhost:5173
```
### Deploy lại web
```powershell
npm --prefix apps/web run build
modal deploy modal_apps/web_app.py      # profile phamngochung02122005
```
`web_app.py` chỉ đóng vào image khoảng 25 file v3/xác minh (danh sách `BAKED_FILES`, đã đo bằng audit hook). Dữ liệu v4 đọc thẳng từ volume qua symlink `data/v4 -> /vol/data/v4`. Mô hình v4 đọc từ `VNFIRE_MODELS=/vol/models/v4`. **Báo cáo `reports/` lấy từ máy (đóng vào image)**: sửa báo cáo xong phải deploy lại.

---

## 2. Giao diện đã làm trong phiên 21/12/2026 (chưa commit)

- **Gộp v3 vào trang v4 cùng chủ đề.** Nút "Mô hình v4.2 / v3" ở thanh đầu trang (`apps/web/src/App.tsx`, `components/Sidebar.tsx`: `V3_EQUIVALENT`). Các cặp: Tổng quan ↔ Top-K; Dự báo 7 ngày ↔ Bản đồ tác chiến; Kiểm chứng số liệu ↔ Hiệu năng; Hindcast ↔ Đối chứng thực địa.
- **Bảng màu mới.** Xanh lục bảo, xanh mòng két, cam, đỏ hồng. Thang nguy cơ là dải màu liên tục xanh → vàng → cam → đỏ (`RISK_COLORS`, `RISK_GRADIENT` trong `lib/apiV4.ts`; `RiskScale` trong `v4/MapCanvas.tsx`).
- **"Điểm cháy" đổi thành "Điểm nhiệt vệ tinh".** Chấm to theo FRP. Thông tin khi rê chuột ghi loại thảm phủ bằng tiếng Việt, cường độ, và câu "chưa xác minh tại chỗ, điểm nhỏ thường là đốt rẫy".
- **Mỗi trang tự giải thích.**
  - Dòng "Mục đích" dưới tiêu đề.
  - Nút "Trang này để làm gì?" mở khung hướng dẫn (`apps/web/src/v4/guide.tsx`, `PAGE_GUIDES`).
  - Biểu tượng (i) cạnh mỗi khung và mỗi chỉ số. Khung giải thích vẽ bằng portal nên không bị cắt (`HelpTip` trong `v4/ui.tsx`).
- **Vừa màn hình thấp (1366×607).**
  - `useFitRows` tự tính số dòng danh sách theo chiều cao.
  - Thân khung cuộn mảnh khi thiếu chỗ; cả trang không có thanh trượt.
  - Chú giải nổi trên bản đồ (prop `legend` của `MapCanvas`).
- **Hindcast.**
  - Bảng "Ô cháy thật xếp hạng mấy?": mỗi ô cháy thật kèm trạng thái Đã cảnh báo / Top 30 / Trong vùng bằng Kiểm lâm / Bỏ sót, và cột KL.
  - Ví dụ có sẵn "21→22/06/26 · cháy núi Thiên Nhẫn — ca mô hình bỏ sót".
  - Backend: `vnfire/eval/hindcast.py` thêm `province`, `kiemlam_ge3` vào `map_cells`.
- **Trang vnforest.gov.vn.** Chỉ có tin tức và đường dây nóng (0986.668.333). Mục "Cảnh báo" và "Điểm cháy" chuyển sang v2.pcccr.vn, trang dựng bằng JavaScript, chưa đọc được dữ liệu. Không có API hay dữ liệu tải về.

Người dùng yêu cầu: **hội đồng và khách hàng mới nhìn vào phải hiểu ngay, không được có chỗ gây hiểu nhầm.** Mọi số liệu trên web phải trung thực, kể cả điểm yếu.

---

## 3. Phát hiện về chất lượng mô hình v4.2 (lý do cần cải tiến)

Tập kiểm tra 01/2025 → 11–12/2026, dự báo trước 1 ngày, lưới 0,1° (2.793 ô). Nhãn cháy = điểm nhiệt VIIRS trên rừng/cây bụi.

### 3a. Theo ô-ngày có cháy (`reports/v4/fire_capture_check.json`, 31.121 ô-ngày)
Ngưỡng cảnh báo F1 = 0,1457, trung bình **42 ô/ngày (1,5% diện tích)**, precision 0,249.

| Nhóm | n | Được cảnh báo | Trong top 5% | Cảnh báo vùng 3×3 |
|---|---:|---:|---:|---:|
| Tất cả | 31.121 | **21,8%** | 36,5% | 35,9% |
| Nhỏ (1 điểm) | 20.671 | 16,5% | 30,3% | 30,9% |
| Vừa (2–4) | 9.414 | 29,0% | 46,0% | 43,0% |
| Lớn (≥5) | 1.036 | **60,8%** | 73,9% | 71,1% |
| **Cháy mới** (2 ngày trước không cháy) | 22.736 | **11,6%** | 25,4% | 26,0% |
| Đang cháy dở | 8.385 | 49,4% | 66,5% | 62,6% |

→ Phần lớn khả năng "bắt" đến từ **cháy đang diễn ra hoặc cháy lặp lại**. Cháy mới bùng gần như không đoán được (12%).

### 3b. So với Kiểm lâm, cùng diện tích (`compare_kiemlam.json`, 648 ngày, 31.838 ô-ngày)
| Mức Kiểm lâm (Nesterov) | Ô/ngày | Kiểm lâm bắt | v4 cùng số ô bắt |
|---|---:|---:|---:|
| ≥ III | 750 (27%) | 53,8% | **80,6%** |
| ≥ IV | 480 (17%) | 40,2% | 68,0% |
| V | 279 (10%) | 28,6% | 52,0% |

Lưu ý: muốn bắt 81% thì phải cảnh báo 27% diện tích. Ở ngưỡng chặt (1,5%) chỉ bắt 21%.

### 3c. Vụ cháy có hồ sơ (`events_backtest.csv`, set=test, lead=1, 24 vụ) — **điểm yếu lớn nhất**
- **10 vụ vệ tinh GFA khoanh vùng** (9 vụ ở Đắk Lắk, 1 ở An Giang, 1 ở Đồng Tháp): v4 cảnh báo **7/10**, phần lớn hạng top 0,1–0,3%.
- **14 vụ báo chí** (VN_Press_Level_A/B/C, Tuổi Trẻ): v4 cảnh báo **0/14**, **không vụ nào trong top 5%**. Hạng phần trăm 14–88%, trung vị khoảng 45%. Nesterov và khí hậu cũng sót hết.

| Ngày | Tỉnh (2025) | Nguồn | p_fire | Hạng % v4 | Hạng % Nesterov | Hạng % khí hậu |
|---|---|---|---:|---:|---:|---:|
| 2025-03-01 | Lạng Sơn | Press C | 0,003 | 81,9 | 85,6 | 75,2 |
| 2025-03-15 | Lâm Đồng | Tuổi Trẻ | 0,088 | 14,0 | 64,6 | 13,2 |
| 2025-03-25 | Tuyên Quang | Press B | 0,036 | 38,7 | 63,8 | 73,4 |
| 2025-04-12 | Bắc Ninh | Press A | 0,029 | 43,7 | 48,4 | 41,8 |
| 2025-04-12 | Bắc Ninh | Press A | 0,002 | 88,2 | 10,9 | 83,0 |
| 2025-04-12 | Quảng Ninh | Press A | 0,051 | 29,7 | 70,5 | 39,8 |
| 2025-04-12 | Quảng Ninh | Press A | 0,044 | 34,9 | 30,8 | 47,9 |
| 2025-04-12 | Bắc Ninh | Press C | 0,013 | 62,6 | 27,9 | 75,3 |
| 2025-04-14 | Lạng Sơn | Press A | 0,009 | 62,9 | 41,1 | 67,3 |
| 2025-04-15 | Phú Thọ | Press A | 0,003 | 81,2 | 52,7 | 55,7 |
| 2025-04-15 | Cao Bằng | Press A | 0,028 | 34,9 | 30,1 | 40,0 |
| 2025-04-16 | Ninh Bình | Press A | 0,002 | 86,4 | 88,5 | 82,6 |
| 2025-04-16 | Phú Thọ | Press B | 0,024 | 45,3 | 64,0 | 51,0 |
| 2026-07-19 | Huế | Press A | 0,005 | 22,7 | 26,3 | 22,8 |

### 3d. Ca cụ thể đã kiểm: cháy núi Thiên Nhẫn 22/06/2026
- Ô `VN_010_1860_10550` (18,6°N 105,5°E). Tâm ô rơi phía Hà Tĩnh, núi nằm giáp Nghệ An.
- Hindcast as-of 21/06: p = 2,9%, hạng 223/2.793 (top 8%). Không cảnh báo, không top 30. Kiểm lâm (Nesterov) có xếp ô này cấp ≥ III.
- Cả ngày hôm đó: 33 ô cháy thật; top 30 trúng 7; cảnh báo đúng 1/8. PR-AUC 0,111, gần bằng khí hậu 0,109. Mô hình dồn rủi ro vào Quảng Ngãi và Đà Nẵng.

### 3e. Đọc kết quả
Mô hình giỏi ở **"nơi năm nào cũng cháy mùa khô"** (Tây Nguyên, Nam Bộ: cháy lặp lại, đang cháy dở). Mô hình **yếu ở cháy miền Bắc và Bắc Trung Bộ**, cháy mới bùng, và đúng các vụ lên báo (cụm tháng 3–4/2025 ở Đông Bắc; mùa gió Lào tháng 6–7 ở miền Trung).

Các giả thuyết **chưa kiểm chứng**, cần kiểm tra trước khi sửa:
1. **Mất cân bằng vùng.** Nhãn VIIRS dồn về Tây Nguyên và Nam Bộ, nên mô hình học "lịch sử cháy" (`ff_rate_365d`, `ff_7d`, `days_since_ff`…) thay vì điều kiện cháy.
2. **Thiếu nhãn ở miền Bắc.** Mây, rừng kín và đám cháy nhỏ ngắn làm VIIRS bỏ sót, nên mô hình học rằng miền Bắc "ít cháy".
3. **Thiếu đặc trưng hoạt động con người theo mùa.** Ví dụ đốt thực bì và đốt vàng mã quanh Thanh minh tháng 3–4, đốt rẫy theo lịch thời vụ từng vùng.
4. **Thiếu đặc trưng thời tiết cực đoan theo vùng.** Ví dụ gió Lào: gió tây nam khô nóng, VPD và nhiệt độ cực đại bất thường so với khí hậu địa phương (có `vpd13_7d_z`, `t_max_z` nhưng có thể chưa đủ).
5. **Ngưỡng chung toàn quốc.** `PROVINCE_POLICY.md` đã cho thấy chọn theo tỉnh hoặc lai làm recall trung vị các tỉnh tăng từ 0,107 lên 0,234.

---

## 4. Kế hoạch cải tiến lớn (v5)

### Bước 0 — Chẩn đoán (làm trước, rẻ, chạy ở máy hoặc Modal CPU)
- Đo recall và PR-AUC **theo vùng** (Tây Bắc, Đông Bắc, ĐB sông Hồng, Bắc Trung Bộ, Nam Trung Bộ, Tây Nguyên, Đông Nam Bộ, ĐBSCL), **theo tháng**, và theo cháy mới / cháy lặp lại. Có `ecoregion` trong `store.grid`, và `configs/regions_vn.yaml`.
- Tầm quan trọng đặc trưng (`models/v4/*_importance.csv`): tỉ trọng nhóm "lịch sử cháy" so với "thời tiết".
- Kiểm tra giả thuyết 2: so số điểm VIIRS/MODIS với các vụ báo chí (có điểm nhiệt gần vụ đó không?), và tỉ lệ ngày có mây (nếu có dữ liệu).
- Kết quả ghi vào `reports/v5/DIAGNOSIS.md`.

### Bước 1 — Thí nghiệm (mỗi thí nghiệm một thay đổi, so cùng giao thức)
Ứng viên, theo thứ tự rẻ đến đắt:
1. Huấn luyện có **trọng số theo vùng** hoặc cân bằng mẫu theo vùng và mùa.
2. **Mô hình hoặc ngưỡng theo vùng** (ít nhất Bắc / Trung / Nam + Tây Nguyên), hoặc thêm tương tác vùng × thời tiết.
3. **Mô hình "điều kiện" không dùng lịch sử cháy của chính ô**: chỉ thời tiết, nhiên liệu, con người. Rồi trộn với mô hình hiện tại (stacking). Mục tiêu: bắt cháy mới bùng.
4. **Đặc trưng mới:** dị thường thời tiết so với khí hậu địa phương (z-score theo ô × ngày-trong-năm), chỉ số gió Lào (hướng và tốc độ gió + VPD), lịch mùa đốt theo vùng, khoảng cách tới khu dân cư và đường (đã có `static_human_grid_010`), NDVI/độ khô nhiên liệu nếu lấy được.
5. **Nhãn bổ sung:** gộp MODIS + VIIRS; nhãn "vùng 3×3" hoặc "trong 3 ngày" cho huấn luyện phụ; xem xét dùng danh mục vụ cháy báo chí (`data/05_multimodal_fusion/events/`) làm **tập đánh giá riêng**, **không** dùng để huấn luyện.
6. Mô hình học sâu không–thời gian (ConvLSTM/U-Net trên lưới) chỉ thử nếu 1–5 chưa đủ. Tài khoản Modal mới dùng được GPU.

### Bước 2 — Tiêu chí chấp nhận v5 (trên tập test 2025→, cùng giao thức `strict`, không rò rỉ)
Không được kém v4.2 ở các chỉ số chính:
- PR-AUC toàn quốc lead 1 ≥ 0,207 (v4 + dự báo thời tiết).
- Cùng diện tích Kiểm lâm ≥ III bắt ≥ 80,6%.
- Precision ở ngưỡng ≥ 0,249.

Phải tốt hơn rõ ở:
- Recall và PR-AUC các vùng Bắc và Bắc Trung Bộ.
- Recall "cháy mới" (hiện 11,6% cảnh báo, 25,4% top 5%).
- Vụ báo chí trong top 5% (hiện 0/14). Báo cáo riêng, vì mẫu nhỏ.

Báo cáo **trung thực**: tập validation là 2024, tập test là 2025→. Không chọn mô hình theo tập test.

### Bước 3 — Phát hành
- `train_v4.py` đã có các giai đoạn `snapshot → train → select → evaluate → events`. Nên tạo `modal_apps/train_v5.py` hoặc thêm tham số để không ghi đè v4.
- Chép mô hình được chọn vào volume `vnfire-v4` của tài khoản cũ (`models/v4`, giữ bản cũ trong `models/v4_prev`). App hằng ngày tự dùng ở bản tin 18:30 kế tiếp.
- Cập nhật `reports/v4/*.json`, `apps/web/src/v4/guide.tsx` (số liệu trong lời giải thích), rồi deploy lại web.

---

## 5. Việc giao diện (đã làm xong 21–22/12/2026)
1. **Bảng "diện tích theo dõi → % cháy thật bắt được"** trong chú giải bản đồ, tự đọc từ báo cáo. Với v5.0: cảnh báo 1,8% diện tích bắt 25%; 5% rủi ro nhất bắt 37%; 27% (cùng diện tích Kiểm lâm cấp ≥ III) bắt 81%.
2. **Trang "Giới hạn của mô hình"**: 14 vụ báo chí + 10 vụ GFA; bảng theo vùng so v4.2 → v5.0 (mô hình đang phục vụ, `nwp_by_region.json`); khung "v5.0 đã sửa / đổi lại / chưa sửa được". Số đọc từ API `/api/v4/limits`, không ghi cứng.
3. Nhãn phiên bản ở thanh đầu trang và thanh bên lấy từ `/api/v4/status` → `model_release` (`models/v4/meta.json`).
4. `scripts/v5_diagnosis.py`: tầm quan trọng đặc trưng đọc `MODELS_V4` (trước đây cứng `models/v4`), thêm nhóm "đặc trưng cấp vùng (v5)" cho `r_*`.

## 6. Lưu ý kỹ thuật
- Windows + Git Bash: Python in tiếng Việt cần `PYTHONIOENCODING=utf-8`. `modal deploy` cũng cần biến này.
- Hindcast chạy lần đầu trên Modal mất khoảng 1 phút (đọc cube từ volume). Ở máy khoảng 5 giây.
- Phiên bản thư viện trong image web khớp với máy (scikit-learn 1.7.2, lightgbm 4.6.0…) vì mô hình v3 là pickle. Image huấn luyện v4 dùng bản mới hơn (lightgbm 4.7.0). Mô hình v4 lưu dạng text nên không bị ảnh hưởng.
- Chưa commit gì trong phiên này. Nhánh hiện tại: `report-candidate`.
