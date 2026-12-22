# KẾ HOẠCH NÂNG CẤP TOÀN DIỆN — VN FIRE FORECASTING v4

> File theo dõi tiến độ. Đánh dấu: `[x]` xong · `[~]` đang làm · `[ ]` chưa làm · `[!]` bị chặn (xem ghi chú).
> Mọi ngày giờ trong v4 dùng **giờ Việt Nam (UTC+7, Asia/Ho_Chi_Minh)**, trừ khi tên biến kết thúc bằng `_utc`.
> Code mới nằm trong package [`vnfire/`](vnfire/). Pipeline cũ (`ml_pipeline/`, model v3) giữ nguyên để so sánh cho tới khi API chuyển hẳn sang v4.

---

## 0. Mục tiêu và nguyên tắc

| Mục tiêu | Cách đo (trung thực) |
|---|---|
| Dự báo "ngày D, ô nào có cháy rừng" khi **che toàn bộ dữ liệu sau ngày as-of** | Hindcast as-of: mọi feature chỉ dùng dữ liệu `<= as_of`; chấm trên ngày thật bị che |
| Mọi tầm dự báo 1–90 ngày | Một mô hình duy nhất, có `lead_days` là feature; vẽ đường "kỹ năng theo tầm dự báo" |
| Thắng các baseline trên **cùng lưới, cùng nhãn, cùng tập test** | PR-AUC, Brier skill score, Recall@Top-K, F1 (ngưỡng chọn trên val) so với: khí hậu, quán tính, **Nesterov P (phương pháp Cục Kiểm lâm)**, FWI, model v3 |
| Cảnh báo ở mức ~1 km | Hạ tỷ lệ (downscale) xác suất 0.10° xuống lưới 0.01° bằng mô hình độ nhạy cảm tĩnh |
| Chạy hằng ngày tự động | Modal Cron theo giờ VN; trạng thái FWI lưu liên tục trong Modal Volume |

**Nguyên tắc chống rò rỉ:** (1) chia train/val/test theo thời gian; (2) mọi thống kê "khí hậu" chỉ tính trên tập train; (3) feature tại as-of `t0` chỉ dùng dữ liệu `<= t0`; (4) không dùng dữ liệu mô phỏng làm feature; (5) không dùng chính feature để sinh nhãn.

**Chia dữ liệu:** Train `2012-03-01 → 2023-12-31` (12 mùa khô) · Val `2024` · Test `2025-01-01 → ngày có nhãn mới nhất` (phân bố tự nhiên, không cắt mẫu âm).

### Giới hạn vật lý cần nói rõ với hội đồng
Thời tiết là hệ hỗn loạn. Giới hạn dự báo **tất định** (biết chính xác ngày nào mưa) vào khoảng **10–15 ngày**. Ví dụ, đứng ở 31/07 không thể biết chắc 01/10 có mưa hay không; không mô hình nào trên thế giới làm được. Thứ dự báo được ở tầm xa là **xác suất có điều kiện** (theo mùa, ENSO, độ hạn tích lũy, lịch canh tác). v4 xử lý đúng như vậy:
- tầm 1–7 ngày: dùng thêm dự báo thời tiết số (NWP), kỹ năng cao;
- tầm 8–90 ngày: chỉ dùng trạng thái tại as-of và các yếu tố biết trước (lịch, mùa, ENSO, lịch đốt nương). Kỹ năng giảm dần về mức khí hậu và được **đo, vẽ ra** (skill-vs-lead), không che giấu.
- Mô hình phụ "khả năng mưa ngày D" (`rain_outlook`) minh họa đúng điều này bằng số liệu thật.

---

## 1. Kết quả kiểm toán hệ thống cũ (v3) — lý do phải nâng cấp

- [x] **L1. Mưa ngày bị thiếu khoảng 15 giờ.** File ERA5-Land cũ chỉ có 06 và 09 UTC; `rain_mm` = mưa tích lũy 00→09 UTC (7h–16h giờ VN). Mất mưa chiều tối và đêm, kéo theo DC/DMC/FWI và các chỉ số hạn đều lệch.
- [x] **L2. Train 0.10° chỉ dùng 18 tháng** (2023-01 → 2024-06), dù có dữ liệu 2000–2026.
- [x] **L3. Không có thông tin ngày mục tiêu.** Dự báo t+1..t+3 chỉ bằng thời tiết hôm nay.
- [x] **L4. Dữ liệu live khác dữ liệu train.** Live lấy khoảng 52 cụm rộng 0,95° rồi nội suy IDW; DC khởi tạo 120 với 15 ngày spin-up.
- [x] **L5. Rò rỉ khi xếp chồng mô hình.** Fusion train trên `weather_risk` dự đoán ngay trên dữ liệu đã học (in-sample).
- [x] **L6. Nhãn trộn cảm biến.** MODIS và VIIRS S-NPP/NOAA-20/NOAA-21 trộn nhau, nên tần suất phát hiện tăng dần theo năm (drift); ngày theo UTC chứ không theo giờ VN.
- [x] **L7. Metric phóng đại.** Tính "uncertain" là trúng trong metric 3x3; nhãn kênh A tự tham chiếu (circular); 02b dùng dữ liệu IoT phòng lab; khói mô phỏng.
- [x] **L8. Thiếu yếu tố con người thay đổi theo thời gian:** lịch đốt nương, Tết, Thanh minh, mùa đốt rơm rạ.
- [x] **L9. (phát hiện 16/12/2026) Vệ tinh S-NPP ngừng cung cấp dữ liệu cháy từ 02/11/2026** (NASA FIRMS). Nếu giữ nhãn "chỉ S-NPP" thì lịch sử cháy vận hành bằng 0. Đã xử lý: mỗi ngày dùng một cảm biến (S-NPP → NOAA-20 → NOAA-21), tỉ lệ đếm S-NPP/NOAA-20 là 0,986.
- [x] **L10. Ngày mất dữ liệu vệ tinh bị coi là "không cháy".** Ví dụ 53 ngày từ 01/08/2026 cả hai vệ tinh đều trống. Nay các ngày này bị đánh dấu không hợp lệ.

---

## 2. Các giai đoạn và checklist

### Giai đoạn 1 — Dữ liệu thật, đúng giờ VN
- [x] 1.0 Package `vnfire/`, cấu hình trung tâm, múi giờ VN ([vnfire/config.py](vnfire/config.py))
- [x] 1.1 Tải lại ERA5-Land 00 UTC (chuyển sang tải **trên Modal** vì CDS → máy local chỉ ~10 KB/s) 2000–2026: mưa đủ 24h, độ ẩm đất `swvl1`, T/Td 7h sáng ([vnfire/ingest/era5_cds.py](vnfire/ingest/era5_cds.py))
- [x] 1.2 Khối dữ liệu ngày (cube) `ô × ngày × biến` cho 2.793 ô 0.10°, 2000 → nay ([vnfire/ingest/era5_cube.py](vnfire/ingest/era5_cube.py))
- [x] 1.3 FWI Canada chuẩn (thời tiết trưa + mưa 24h, chạy liên tục từ 2000) và **chỉ số Nesterov P cải tiến (phương pháp Cục Kiểm lâm VN)** ([vnfire/features/fwi.py](vnfire/features/fwi.py))
- [x] 1.4 Nhãn FIRMS: một cảm biến VIIRS mỗi ngày (S-NPP, dự phòng NOAA-20/21), ngày không có dữ liệu = không hợp lệ, `type=0`, bỏ độ tin cậy thấp, quy đổi **ngày giờ VN**, lọc theo lớp phủ rừng tại điểm; đếm riêng cháy đồng ruộng làm feature ([vnfire/ingest/firms.py](vnfire/ingest/firms.py))
- [x] 1.5 Lịch sử cháy nhân quả (chỉ dùng ngày `< t0`), khí hậu cháy theo ô và tháng (chỉ tính trên train)
- [x] 1.6 ENSO/ONI có độ trễ công bố (dùng tháng `<= as_of − 1 tháng`)
- [x] 1.7 **Lịch văn hóa và tập quán** ([vnfire/calendar_vn.py](vnfire/calendar_vn.py)): âm lịch (thuật toán Hồ Ngọc Đức), Tết, Thanh minh, Rằm tháng Bảy, mùa đốt nương theo vùng, lễ và cuối tuần; lịch đốt nông nghiệp học từ dữ liệu (điểm cháy đồng ruộng theo tỉnh và tháng) ([docs/v4/DATA_SOURCES_AND_CITATIONS.md](docs/v4/DATA_SOURCES_AND_CITATIONS.md))
- [x] 1.8 Feature tĩnh 0.10° (+ tên tỉnh chuẩn từ GADM: `data/v4/static/cell_province.parquet`): rừng/vật liệu cháy (SegFormer), độ cao, độ dốc, dân số, đường, vùng sinh thái

### Giai đoạn 2 — Mô hình v4 (as-of, đa tầm dự báo)
- [x] 2.1 Bộ dựng mẫu as-of (lấy ngày mục tiêu làm tâm, lead 1–90, lấy mẫu âm có trọng số bù) ([vnfire/features/samples.py](vnfire/features/samples.py))
- [x] 2.2 Mô hình lõi `core` (train trên Modal 16/12/2026, best_iter=79): LightGBM, có `lead_days`, không dùng bất kỳ dữ liệu nào sau as-of
- [x] 2.3 Mô hình tầm ngắn `nwp` (đã train; với NWP lưu trữ thật trên 16 ô: PR-AUC lead 1 0,163 → 0,215) (lead 1–7): thêm thời tiết ngày mục tiêu. Train theo "perfect prognosis", có cộng sai số dự báo lấy **từ thực nghiệm** (Open-Meteo Previous Runs so với ERA5)
- [x] 2.4 Mô hình `rain_outlook`: xác suất mưa ≥ 1 mm ngày D theo tầm dự báo
- [x] 2.5 Hiệu chỉnh xác suất (isotonic trên val, bù tỷ lệ lấy mẫu); ngưỡng theo lead chọn trên val
- [x] 2.6 Baseline: khí hậu, quán tính, Nesterov P, FWI, model v3

### Giai đoạn 3 — Hạ tỷ lệ xuống ~1 km
- [x] 3.1 Feature tĩnh 0.01° (DEM dựng lại 16/12: 114 tile, cao nhất 2.911 m, trung bình 391 m): WorldCover (tỷ lệ cây/bụi/cỏ/ruộng), Hansen (độ che phủ, mất rừng), DEM, đường OSM, dân số, ranh giới rừng–ruộng
- [x] 3.2 Mô hình độ nhạy cảm 1 km (AUC trong ô 0,743 so với chỉ lịch sử 0,703), train trên điểm VIIRS 375 m 2012–2023, kiểm tra 2025–2026 (xếp hạng điểm ảnh trong ô)
- [x] 3.3 `P(pixel, D) = P(ô, D) × tỷ phần độ nhạy cảm của pixel trong ô`

### Giai đoạn 4 — Đánh giá trung thực và hindcast
- [x] 4.1 Metric theo lead: PR-AUC, ROC-AUC, Brier/BSS, F1@ngưỡng-val, Recall@Top-K, sự kiện 3x3 trung thực
- [x] 4.2 Đường kỹ năng theo tầm dự báo (fire và rain)
- [x] 4.3 Backtest danh mục vụ cháy thật 2025–2026 (24 vụ test, 17 vụ val 2024) (as-of trước vụ cháy 1/3/7/30 ngày)
- [x] 4.4 CLI hindcast: `python -m vnfire.eval.hindcast --as-of 2026-07-31 --target 2026-10-01`
- [x] 4.5 Báo cáo `reports/v4/EVALUATION_V4.md` + JSON

### Giai đoạn 5 — Modal
- [x] 5.1 `modal_apps/train_v4.py`: tải dữ liệu lên Volume, dựng feature, train, đánh giá (chạy `modal run --detach`)
- [x] 5.2 `modal_apps/daily_v4.py` + `vnfire/ops/daily.py`: **18:30 VN** dự báo (FIRMS NRT, Open-Meteo 31 ngày qua + 16 ngày tới, hiệu chỉnh lệch theo ERA5, dự báo lead 1–90, 1 km, tự chấm điểm), **07:15 VN** chấm điểm sau lượt bay đêm, **03:00 VN** cập nhật ERA5
- [x] 5.3 Kéo dự báo mới nhất về máy: `modal run modal_apps/daily_v4.py::fetch_latest`

### Giai đoạn 6 — Tích hợp API/Web
- [x] 6.1 Endpoint `/api/v4/forecast?as_of=&lead=`, `/api/v4/hindcast`, `/api/v4/pixels` (1 km)
- [x] 6.2 Tab web: chọn ngày as-of và lead, bản đồ 0.10° và 1 km, đường kỹ năng

### Giai đoạn 7 — Tài liệu cho hội đồng
- [x] 7.1 [docs/v4/DATA_SOURCES_AND_CITATIONS.md](docs/v4/DATA_SOURCES_AND_CITATIONS.md): nguồn dữ liệu và tài liệu tham khảo (văn hóa, tập quán, pháp lý)
- [x] 7.2 `docs/v4/MODEL_CARD_V4.md`: phạm vi, giới hạn, đạo đức dữ liệu
- [x] 7.3 Hướng dẫn chạy: `docs/v4/RUNBOOK_V4.md`

---

## 3. Nhật ký tiến độ
| Ngày (giờ VN) | Việc | Kết quả |
|---|---|---|
| 2026-12-15 | Kiểm toán v3, dựng package `vnfire`, bắt đầu tải ERA5-Land 00 UTC | Phát hiện lỗi L1 (mưa thiếu khoảng 15h/ngày) |
| 2026-12-15 | FIRMS: 7,81 triệu điểm sau QC, 1,32 triệu điểm trong 2.793 ô; phân loại tại điểm: rừng 882 nghìn, nông nghiệp 234 nghìn | `data/v4/interim/firms_points.parquet` |
| 2026-12-16 | Bổ sung NRT 15/11 → 15/12/2026 (2.352 điểm NOAA-20; S-NPP = 0) | Phát hiện L9, L10 và đã sửa |
| 2026-12-16 | Luồng vận hành hằng ngày (Modal Cron giờ VN), Open-Meteo live đã thử OK (797 điểm lưới 0,2°) | `vnfire/ops/daily.py`, `modal_apps/daily_v4.py` |
| 2026-12-16 | 15 unit test (lịch âm, FWI chuẩn, giờ VN, cửa sổ mưa, cảm biến dự phòng, **không rò rỉ khi che ngày**) đều qua | `tests/unit/test_v4_core.py` |
| 2026-12-16 | ERA5 chuyển sang tải trên Modal (dùng secret `cds-api` sẵn có), upload 2,7 GB ERA5 cũ lên Volume `vnfire-v4` | đang chạy |
| 2026-12-16 | Modal: ERA5 00 UTC xong → cube 01/01/2000 → 10/12/2026 (9.841 ngày); nhãn: 5.332 ngày hợp lệ, 120 ngày NOAA-20 thay thế, 112 ngày không có dữ liệu | Mưa 7h→7h trung bình 5,63 mm/ngày (cách cũ 7h–16h: 2,90 mm/ngày) |
| 2026-12-16 | DEM 1 km dựng lại (114 tile), downscale 1 km | AUC trong ô 0,743; top 20% pixel bắt 42,7% điểm cháy (chỉ lịch sử: 40,2%) |
| 2026-12-16 | Train + evaluate + events trên Modal; test 01/01/2025 → 10/12/2026, tỉ lệ cháy 1,76% | PR-AUC v4 core 0,149 (lead 1) → 0,101 (lead 90). Thắng Nesterov ở mọi lead trên lưới. **Thua v3 cũ ở lead 1–3 (PR-AUC), thua khí hậu ở lead 90.** Trên 24 vụ cháy thật, thứ hạng trung vị của Nesterov tốt hơn v4 ở lead 1/3/7. Xem MODEL_CARD_V4 mục 4 |
| 2026-12-16 | `daily_v4.py` chuyển sang secret `cds-api`, đã deploy app `vnfire-v4-daily` (cron 18:30 / 07:15 / 03:00 giờ VN). Chạy thử `run_now` lúc 11:55 VN | OK trong 609 s. As-of 15/12/2026; 5 ngày tạm tính Open-Meteo; lead 1 có 0 cảnh báo (p lớn nhất 0,143 < ngưỡng `fire_nwp` 0,159). Lead 90 có 412 ô cảnh báo (mùa cao điểm tháng 3) |
| 2026-12-16 | Lưu trữ NWP valid 2025–2026 xong (128 phần) → upload, chạy lại `evaluate` | `nwp_real_check`: NWP thật cải thiện PR-AUC ở lead 1–7 trên 16 ô mẫu (lead 1: 0,163 → 0,215) |
| 2026-12-16 | Chẩn đoán vì sao v4.0 thua: (a) giả thuyết rò rỉ phía v3 (tập val của v3 chồng 01–06/2025) bị **bác bỏ**: trên phần sạch từ 07/2025, v3 vẫn hơn v4.0 core; (b) với vụ cháy thật, v4 rất tốt với cháy GFA Tây Nguyên/Tây Bắc nhưng kém với cháy báo chí miền Bắc | Ghi trong MODEL_CARD_V4 mục 4.2–4.3 |
| 2026-12-16 | **v4.1**: `fire_core` tách thành mô hình tầm ngắn (≤ 14) và tầm xa (> 14), thêm 8 đặc trưng dẫn xuất (độ lệch so với khí hậu, xu hướng mùa), chọn cấu hình theo val; thêm quy tắc chọn bản phát hành theo val (`vnfire/models/release.py`, stage `select`); bản v4.0 lưu ở `models/v4_0` | Test: PR-AUC `fire_core` tốt hơn v4.0 ở 11/12 lead (lead 1: 0,149 → 0,160; lead 90: 0,101 → 0,107, nay vượt khí hậu); thua ở lead 21 (0,113 → 0,112). Vẫn thua v3 ở lead 1–3 nhưng sát hơn (lead 1: 0,162 so với 0,163 trên cùng dòng). `fire_nwp`, `rain_core` giữ v4.0 (bản mới kém hơn trên val). Backtest 24 vụ: không cải thiện |
| 2026-12-16 | Deploy lại `vnfire-v4-daily` với code v4.1, chạy thử `run_now` | OK trong 422 s |
| 2026-12-16 | **v4.2**: thêm đặc trưng điểm cháy mọi cảm biến (VIIRS S-NPP/NOAA-20/NOAA-21 + MODIS Terra/Aqua, mọi lớp phủ trừ công nghiệp, ngày cắt lúc 17:00 VN, kèm số cảm biến có dữ liệu); nhãn giữ nguyên. MODIS lưu trữ 394.013 điểm (11/2000 → 19/11/2026) + NRT tới 16/12/2026. Bản v4.1 lưu ở `models/v4_1` | Val: `fire_core` 0,1739 so với 0,1711 (mới), `fire_nwp` 0,2136 so với 0,2108 (mới), `rain_core` giữ v4.0. Test: `fire_core` tốt hơn v4.1 ở 12/12 lead về PR-AUC, F1, Recall@Top 5%, Brier skill (lead 1: 0,160 → 0,170; lead 90: 0,107 → 0,108). Cùng dòng với v3: vượt v3 ở lead 1–3 (0,172 / 0,149 / 0,136 so với 0,163 / 0,146 / 0,134). Còn thua: Nesterov ở thứ hạng trung vị 24 vụ (lead 1, 3, 7); khí hậu ở tỉ lệ top 5%; `fire_nwp` với NWP thật trên 16 ô ở lead 2, 4; `fire_nwp` mô phỏng ở lead 5 |
| 2026-12-16 | Container Modal bị chiếm máy 3 lần khi train (mỗi lần chạy lại từ đầu chuỗi) | Chạy lại với `nonpreemptible=True` (Modal tính phí CPU/RAM gấp 3) cho hàm `pipeline`; sau khi xong đã bỏ lại về giá thường, có ghi chú trong `modal_apps/train_v4.py` |
| 2026-12-16 | Deploy lại `vnfire-v4-daily` với code v4.2 (thêm lấy MODIS NRT từ file công khai 7 ngày), chạy thử `run_now`, `fetch_latest` | OK trong 450 s; MODIS NRT 454 điểm trong file 7 ngày; dự báo as-of 16/12/2026 đã phát |
| 2026-12-16 | Tỉnh theo 34 đơn vị 2025 (`vnfire/admin2025.py`); danh sách ưu tiên tuần tra theo tỉnh và lai; Nesterov được chấm song song trong `verification.csv`; API `/api/v4/province-topk`, `/api/v4/verification?since=` | Test lead 1: toàn quốc 39,0% recall nhưng 7 tỉnh có cháy bị bỏ trắng; lai (mỗi tỉnh ≥1 ô) 36,9% và 0 tỉnh bỏ trắng; 5% mỗi tỉnh 23,0%. Bản tin dùng cách lai. Trên 24 vụ thật, xếp hạng trong tỉnh: Nesterov 38% trong danh sách tỉnh so với v4 33% |
| 2026-12-16 | So sánh với Copernicus CEMS/GWIS (`vnfire/eval/gwis_compare.py`, stage `gwis`) | **Bị chặn**: tài khoản chưa đồng ý điều khoản EWDS |
| 2026-12-16 | Kiểm chứng nhánh ảnh khói 02a trên 200 ảnh camera thật (pyro-sdis val) | Mức CRITICAL bắt 70% ảnh có khói, báo nhầm 32% ảnh sạch (hồ sơ mô hình ghi 94% / 13%). Ảnh mẫu trên web là ảnh vẽ tổng hợp, đã sửa nhãn. `reports/02a_smoke_real_check.md` |
| 2026-12-16 | Tài khoản đã đồng ý điều khoản EWDS (23:00). Secret `cds-api` trên Modal vẫn bị từ chối (khác tài khoản/khoá), nên tải dữ liệu GWIS bằng máy local rồi chấm trên Modal. Bộ `cems-fire-historical-v1` ngừng cập nhật từ 16/11/2026 | Đang tải (hàng đợi EWDS) |
| 2026-12-16 | **Xác minh đa nguồn**: `vnfire/ops/multisource.py`, API `POST /api/v4/verify`, tab web "Xác minh đa nguồn" (webcam/upload, vị trí từ máy/EXIF/nhập tay, cảm biến tuỳ chọn). Nguồn phát hiện: ảnh, điểm nóng VIIRS/MODIS (lưu trữ + file công khai 7 ngày), cảm biến, CAMS; bối cảnh: v4, lớp phủ 1 km. Quy tắc ≥2 nguồn độc lập = xác nhận | 22 unit test qua; kiểm tra trên trình duyệt: ảnh khói + vị trí có điểm nóng VIIRS → "XÁC NHẬN CÓ CHÁY". Chưa có tập dữ liệu (ảnh, vị trí, thời gian, sự thật) để đo độ chính xác của kết luận chung |
| 2026-12-21 | Kiểm tra sau khi máy tắt: cron `vnfire-v4-daily` vẫn chạy đều trên Modal (bản tin 15 → 20/12/2026, bản mới nhất phát 20/12 18:37 VN; `verification.csv` 17 dòng chấm điểm tới ngày 21/12). Tải GWIS bằng máy local **thất bại hoàn toàn** (0 file: EWDS từ chối yêu cầu "invalid request", cộng lỗi mạng) | GWIS vẫn `[!]`. Cần sửa tham số yêu cầu `cems-fire-historical-v1` rồi tải lại (không bắt buộc cho báo cáo) |
| 2026-12-21 | Chuẩn bị bảo vệ: `docs/v4/BAO_VE_DO_AN.md` (thông điệp, bảng kết quả, giải thích số "cao" của v3, kịch bản demo, câu hỏi dự kiến). Kiểm tra web và API với bản tin thật 20/12: mọi endpoint `/api/v4/*` trả 200, bản đồ đúng (lead 90 tập trung Tây Nguyên/Tây Bắc). Sửa web: ẩn bộ chọn ngày v3 trên tab v4, sửa chữ "v3" ở thanh bên, hindcast mặc định 31/07 → 01/10/2026. Tải feature cube 5,4 GB về máy để hindcast chạy local | HANDOFF cập nhật mục 3–4 |
| 2026-12-21 | **Tự động đồng bộ bản tin về máy:** `vnfire/ops/sync_local.py` kiểm tra định mức Modal (`modal billing summary`; dừng nếu đã bị tính tiền, cảnh báo nếu credit < 2 USD) rồi tải các ngày còn thiếu và ghi `sync_status.json` (API `/api/v4/status` → `local_sync`). Tác vụ Windows "VNFire v4 sync" (`scripts/register_v4_sync_task.ps1`) chạy lúc 19:15 hằng ngày và khi đăng nhập, có chạy bù | Chạy thử OK, tải bù 17–19/12. Chi phí app daily khoảng 0,14–0,15 USD/ngày; credit tháng 12 còn khoảng 8,69/30 USD (tài khoản có cả dự án khác) |
| 2026-12-21 | Đo lưới 0,05° so với 0,1° trên điểm cháy thật (`reports/v4/GRID_RESOLUTION_CHECK.md`) | Tỉ lệ cháy giảm 1,60% → 0,46%; PR-AUC khí hậu giảm 0,101 → 0,037, nhưng tuần tra 5% diện tích bắt được 34,6% → 39,6%. Chưa train lại ở 0,05° |
| 2026-12-21 | **Lưới 0,05°** gộp từ lớp 1 km (`vnfire/models/grid005.py`): P(ô con) = P(ô 0,1°) × g(S), g isotonic fit trên val 2024. Vận hành: `cells_005.parquet`, API `/api/v4/forecast-005`, nút "Ô 0,05°" trên web | Test 2025 → 20/11/2026: tuần tra 5% diện tích bắt 42,9% / 38,9% / 37,4% / 36,7% số ô cháy (lead 1/7/30/90), so với 36,3% / 32,7% / 31,5% / 30,8% ở 0,1°. Thắng chia đều và khí hậu ở mọi lead; trung bình dự báo 0,50% so với thực tế 0,51% |
| 2026-12-21 | **Chuẩn thương mại:** ranh giới 34 tỉnh từ OSM (ODbL, khớp 99,75% với GADM; `VNFIRE_COMMERCIAL=1` bỏ GADM); `OPEN_METEO_API_KEY`; bản đồ nền cấu hình được và ghi nguồn OSM; bộ hiệu chỉnh `calibrators.json` (trùng khớp 100% với pickle, không phụ thuộc scikit-learn); ghim phiên bản thư viện image Modal (`modal_apps/requirements-v4.lock.txt`); xác thực API v4 (`VNFIRE_API_AUTH=required`, từ chối JWT secret mặc định); cảnh báo lỗi qua webhook/Telegram (`vnfire/ops/notify.py`); CI `.github/workflows/v4-ci.yml`; sửa lỗi đồng bộ bỏ sót bản tin phát lại | 62 unit test qua; `vite build` OK. Deploy lại `vnfire-v4-daily`, `run_now` OK trong 410 s, có `cells_005.parquet`. Đánh giá trung thực: `docs/v4/COMMERCIAL_READINESS.md` (mức pilot; còn 4 việc ngoài code) |
| 2026-12-21 | Đo "cháy thật có được bắt không" (`scripts/fire_capture_check.py`, lead 1) | Cháy lớn ≥ 5 điểm: 61% ô được cảnh báo, 74% trong top 5%; cháy đang dở: 49% / 67%; cháy nhỏ mới bùng: 12% / 25%. F1 vùng 3×3: 0,45 (core), 0,55 (có NWP) |
| 2026-12-21 | Giải thích F1 0,23 so với 0,46 của bản cũ (`scripts/f1_explain.py`): chấm lại CÙNG mô hình v4 theo cách cũ (ô 0,25°, nhãn "trong 3 ngày") | A 0,1°/1 ngày 0,229 · B 0,1°/3 ngày 0,341 · C 0,25°/1 ngày 0,402 (cũ 0,442) · D 0,25°/3 ngày 0,530 (cũ 0,526). Không mất phiên bản nào; bài thi khó hơn. Ghi vào BAO_VE_DO_AN mục 3d |
| 2026-12-21 | Lớp **điểm đang cháy** (`vnfire/ops/hotspots.py`, `/api/v4/hotspots`, web: chấm tròn theo độ mới + thẻ tóm tắt); daily xuất lúc 07:15 và 18:30; Task Scheduler thêm 07:45; redeploy `vnfire-v4-daily`; hướng dẫn chạy `docs/v4/HUONG_DAN_CHAY.md` | 63/63 unit test, tsc OK, đã xem ảnh web |
| 2026-12-21 | **Sản phẩm chỉ còn 1–7 ngày** (`OPS_MAX_LEAD`, daily + API + hindcast). **So với Kiểm lâm** (pcccr.vn = Nesterov theo xã): `scripts/compare_kiemlam.py` | Cùng diện tích: v4 bắt 81% so với 54% (≥III), 68/40 (≥IV), 52/29 (V); bắt bằng chỉ cần 39% diện tích; precision 25% so với 3,5%. Điểm yếu: T11–1 ngưỡng gần như không bật → thêm danh sách tuần tra 1%/ngày |
| 2026-12-21 | **Giao diện mới không thanh cuộn**: 7 tab v4 (Tổng quan, Dự báo 7 ngày, Điểm cháy, Theo tỉnh, So với Kiểm lâm, Kiểm chứng, Che dữ liệu) + 2 tab xác minh dựng lại vừa một màn hình; v3 gập vào "Lưu trữ v3". API: `/province-matrix`, `/reports/{name}`; hindcast thêm map_cells + so với Kiểm lâm. Sửa: `/api/v4/verify` và nhận diện khói chặn cả API (async gọi tác vụ chặn) → threadpool | 64/64 unit test, build OK, đã chụp 1366×657 mọi tab: không cuộn, không bị cắt; redeploy daily |
