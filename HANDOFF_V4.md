# HANDOFF v4 — Trạng thái nâng cấp (cập nhật lần cuối 2026-12-21, giờ VN; mục 1–2 chụp lúc 2026-12-16)

> Dùng file này để mở context mới. Prompt gợi ý ở cuối file.
> Checklist chi tiết theo giai đoạn: [UPGRADE_PLAN_V4.md](UPGRADE_PLAN_V4.md). Lệnh vận hành: [docs/v4/RUNBOOK_V4.md](docs/v4/RUNBOOK_V4.md).

---

## 0. Mục tiêu (yêu cầu của chủ dự án)
- Đồ án tốt nghiệp nhưng phải đạt **chuẩn thương mại**. Được phép tái cấu trúc.
- **"Che dữ liệu":** che từ bất kỳ ngày nào, đứng ở ngày as-of vẫn dự báo được ngày mục tiêu có cháy rừng ở đâu. Ví dụ đứng 31/07/2026 dự báo 01/10/2026.
  - Đã nói rõ: dự báo **tất định** thời tiết quá ~10–15 ngày là bất khả thi về vật lý.
  - Tầm xa chỉ là xác suất có điều kiện (khí hậu + hạn hán + ENSO + lịch tập quán). Mô hình `rain_core` dùng để chứng minh điều này.
- Crawl thêm dữ liệu thật; có **nguồn trích dẫn** về phong tục, tập quán, pháp lý để trình bày với hội đồng.
- Dự báo tới **~1 km**.
- Train trên **Modal** (`--detach`). Có script **cập nhật hằng ngày**.
- **Mọi thời gian theo giờ Việt Nam (UTC+7).**
- Bảo mật:
  - Không in hoặc sao chép khoá (`~/.cdsapirc`, `FIRMS_MAP_KEY` trong `.env`).
  - Chỉ commit khi được yêu cầu (chưa yêu cầu).
  - Trên Modal dùng secret **`cds-api`** do chủ dự án tự tạo (biến `CDS_URL`, `CDS_KEY`).

## 1. Kiến trúc v4 (package `vnfire/`, code mới hoàn toàn, không đụng `ml_pipeline/` cũ)
| Module | Vai trò | Trạng thái |
|---|---|---|
| [vnfire/config.py](vnfire/config.py) | Đường dẫn (override bằng env `VNFIRE_DATA/MODELS/REPORTS`), giờ VN, chia tập, leads | xong |
| [vnfire/calendar_vn.py](vnfire/calendar_vn.py) | Âm lịch Hồ Ngọc Đức +7, Tết, Thanh minh, Rằm tháng Bảy, lễ, 24 tiết khí | xong, có test |
| [vnfire/grid.py](vnfire/grid.py) | Lưới 2.793 ô 0,1°, ma trận lân cận, pixel 0,01° | xong |
| [vnfire/ingest/era5_cds.py](vnfire/ingest/era5_cds.py) | Tải ERA5-Land 00 UTC (mưa 24h, swvl1, T/Td 7h) + 06/09 UTC từ 11/2026. Đọc `CDS_URL/CDS_KEY` hoặc `~/.cdsapirc` | xong |
| [vnfire/ingest/era5_cube.py](vnfire/ingest/era5_cube.py) | Cube cơ sở [ngày × ô] theo ngày VN; `derive_base()`, `update_tail()` (ghép vài tháng mới) | xong, chưa chạy thật |
| [vnfire/ingest/firms.py](vnfire/ingest/firms.py) | Điểm VIIRS → phân loại lớp phủ tại điểm → nhãn. NRT: `fetch_nrt`, `backfill_nrt`, `append_nrt`, `combined_points`. **Một cảm biến/ngày: S-NPP → NOAA-20 → NOAA-21; ngày không có dữ liệu = không hợp lệ** | xong, có test |
| [vnfire/ingest/openmeteo_live.py](vnfire/ingest/openmeteo_live.py) | Open-Meteo 31 ngày qua + 16 ngày tới trên lưới 0,2° (797 điểm), quy đổi đúng định nghĩa cube, hiệu chỉnh lệch theo ERA5 | xong, đã gọi API thật OK |
| [vnfire/ingest/static_1km.py](vnfire/ingest/static_1km.py) | Raster 0,01°: WorldCover, Hansen, DEM GLO-90, WorldPop, OSM → `pixels_1km.parquet`, `static_010_from_1km.parquet`. Có `--dem-only` | **đang chạy lại DEM** |
| [vnfire/ingest/admin.py](vnfire/ingest/admin.py) | Ô → tỉnh (GADM, 63 tỉnh) → `data/v4/static/cell_province.parquet` | xong |
| [vnfire/features/fwi.py](vnfire/features/fwi.py) | FWI Canada (Van Wagner, đã khớp bảng chuẩn), Nesterov P (QĐ 127/2000) | xong, có test |
| [vnfire/features/cube.py](vnfire/features/cube.py) | ~65 đặc trưng trạng thái, khí hậu chỉ tính trên năm train + bản LOYO. Tham số `base_dir`, `label_dir`, `reuse_clim_dir` | xong, smoke test OK |
| [vnfire/features/samples.py](vnfire/features/samples.py) | `FeatureStore` (as-of × lead), `make_X`, lấy mẫu, `mmap=True` cho vận hành | xong, có test chống rò rỉ |
| [vnfire/features/nwp_error.py](vnfire/features/nwp_error.py), [nwp_features.py](vnfire/features/nwp_features.py) | Sai số dự báo thật từ Open-Meteo Previous Runs → tiêm vào train `fire_nwp` | code xong, **đang tải lưu trữ** |
| [vnfire/models/train.py](vnfire/models/train.py) | `fire_core` (lead 1–90), `fire_nwp` (≤ 7), `rain_core`; isotonic + ngưỡng F1 theo lead trên 2024 | xong, smoke test OK |
| [vnfire/models/forecaster.py](vnfire/models/forecaster.py) | Nạp mô hình; **`bind(store)` căn cột theo tên** (sửa lỗi 108 ≠ 123 cột) | xong |
| [vnfire/models/downscale.py](vnfire/models/downscale.py) | Mô hình độ nhạy cảm 1 km trong ô, q-map `pixel_q_1km.parquet` | code xong, **chưa chạy** |
| [vnfire/eval/evaluate.py](vnfire/eval/evaluate.py) | Test 2025→: PR-AUC, F1, BSS, Top-K, 3×3 cùng ngày; baseline Nesterov/FWI/khí hậu/quán tính/v3 → `reports/v4/EVALUATION_V4.md` | xong, smoke test OK |
| [vnfire/eval/events.py](vnfire/eval/events.py) | Backtest vụ cháy thật 2024→ (báo chí + GFA), che 1/3/7/14/30 ngày | xong, smoke test OK |
| [vnfire/eval/hindcast.py](vnfire/eval/hindcast.py) | CLI che dữ liệu `--as-of --target`, cắt vật lý dữ liệu sau as-of | xong, smoke test OK |
| [vnfire/ops/daily.py](vnfire/ops/daily.py) | Vận hành hằng ngày: FIRMS NRT → Open-Meteo → base_ops → nhãn + đặc trưng → dự báo lead 1–90 + 1 km → tự chấm điểm | xong, **chưa chạy thật** (cần mô hình) |
| [vnfire/pipeline.py](vnfire/pipeline.py) | Stages: `era5, cube, labels, static, features, pools, train, evaluate, events, downscale` | xong |
| [modal_apps/train_v4.py](modal_apps/train_v4.py) | Upload thông minh (bỏ qua file cùng kích thước, retry từng file) → `orchestrate` chạy trên Modal: ERA5 → pipeline | **đang chạy** |
| [modal_apps/daily_v4.py](modal_apps/daily_v4.py) | Cron giờ VN: 18:30 dự báo, 07:15 chấm điểm, 03:00 ERA5 | xong, chưa deploy |
| [services/api/routers/v4_routes.py](services/api/routers/v4_routes.py) | `/api/v4/status, forecast, pixels, province-summary, hindcast, verification, skill` (đã gắn vào `services/api/main.py`) | xong, test bằng dữ liệu giả OK |
| [apps/web/src/tabs/ForecastV4Tab.tsx](apps/web/src/tabs/ForecastV4Tab.tsx) + [lib/apiV4.ts](apps/web/src/lib/apiV4.ts) | Tab "Dự báo v4": bản đồ lead 1–90, pixel 1 km, top ô/tỉnh, hindcast, bảng kỹ năng, thành tích vận hành (là tab mặc định) | xong, `tsc` và `vite build` OK |
| [tests/unit/test_v4_core.py](tests/unit/test_v4_core.py) | 15 test (lịch âm, FWI, Nesterov, giờ VN FIRMS, cảm biến dự phòng, cửa sổ mưa, không rò rỉ) | **15/15 qua** |
| Tài liệu | [DATA_SOURCES_AND_CITATIONS.md](docs/v4/DATA_SOURCES_AND_CITATIONS.md), [MODEL_CARD_V4.md](docs/v4/MODEL_CARD_V4.md), [RUNBOOK_V4.md](docs/v4/RUNBOOK_V4.md) | xong (Model Card cần thêm số liệu thật) |

## 2. Đã làm xong (có kết quả)
- **Kiểm toán v3.** Lỗi L1–L8 (chi tiết trong UPGRADE_PLAN). Quan trọng nhất là **L1**: mưa ngày cũ chỉ có 7h–16h.
- **Lỗi mới phát hiện trong quá trình làm:**
  - **L9:** NASA dừng S-NPP từ 13:00 UTC ngày 02/11/2026 (NRT S-NPP trả về 0 điểm). Đã thêm cơ chế dự phòng NOAA-20/21. Tỉ lệ đếm S-NPP/NOAA-20 2019–2025 là 0,986.
  - **L10:** ngày mất dữ liệu vệ tinh từng bị đếm là "không cháy". Ví dụ 53 ngày từ 01/08/2026; 15 ngày từ 27/07/2022.
  - **DEM hỏng:** lần dựng static đầu chỉ đọc được 17 tile, độ cao trung bình 2 m. Đang chạy lại.
  - **Cột độ cao cũ** chỉ phủ 2.383/2.793 ô. Nay bỏ khi đã có DEM 1 km.
- **FIRMS.**
  - 7,81 triệu điểm sau QC; 1,32 triệu điểm trong ô (rừng 882 nghìn, nông nghiệp 234 nghìn) → `data/v4/interim/firms_points.parquet` (34 MB).
  - NRT bù 15/11 → 15/12/2026: 2.352 điểm NOAA-20 → `data/v4/interim/firms_nrt_points.parquet`.
- **Dữ liệu tĩnh.**
  - `cell_province.parquet`: 63 tỉnh, tên đã tách dấu cách đúng.
  - `pixels_1km.parquet`: 279.300 pixel, nhưng **DEM sai** (đang làm lại).
- **Smoke test toàn chuỗi** trên cube tổng hợp 60 ô (script trong scratchpad, không thuộc repo): features → train quick → evaluate → events → hindcast đều chạy.

## 3. Trạng thái hiện tại (cập nhật 21/12/2026, giờ VN)
> Mục 1–2 ở trên là ảnh chụp ngày 16/12, một số chữ "đang chạy/chưa chạy" đã lỗi thời. Nhật ký chi tiết: mục 3 của [UPGRADE_PLAN_V4.md](UPGRADE_PLAN_V4.md).

- **Không có việc nền nào đang chạy trên Modal.** Train, evaluate, events và downscale đã xong từ 16/12.
- **Mô hình đang phục vụ: v4.2** (`models/v4` = `models/v4_2`). Bản cũ: `models/v4_0`, `models/v4_1`. Mô hình v3 cũ còn nguyên ở `models/fusion`, `models/weather_risk`, `models/thermal_fire`.
- **Kết quả:** [MODEL_CARD_V4.md](docs/v4/MODEL_CARD_V4.md) mục 4 và [EVALUATION_V4.md](reports/v4/EVALUATION_V4.md).
  - PR-AUC lead 1 là 0,170 (0,207 khi có dự báo thời tiết); lead 90 là 0,108.
  - Thắng Nesterov ở mọi lead trên lưới; vượt v3 ở lead 1–3 khi so cùng dòng.
  - Còn thua Nesterov ở thứ hạng trung vị trên 24 vụ cháy thật (lead 1, 3, 7).
- **Vận hành hằng ngày:** app `vnfire-v4-daily` đã deploy, chạy đều kể cả khi máy tắt.
  - Bản tin từ 15/12; bản mới nhất ra lúc 18:37 VN ngày 20/12.
  - `verification.csv` tự chấm lúc 07:15 mỗi sáng.
  - Lấy bản tin về máy: `modal run modal_apps/daily_v4.py::fetch_latest`.
- **Số liệu dễ gây nhầm (v3 "cao hơn"):** đã giải thích trong [docs/v4/BAO_VE_DO_AN.md](docs/v4/BAO_VE_DO_AN.md) mục 2.
  - Kênh A của v3 (PR-AUC 0,64) và thermal detector dùng điểm nóng *cùng ngày*: đó là phát hiện, không phải dự báo.
  - Accuracy 0,97+ vô nghĩa khi 98,2% ô-ngày không cháy.
- **Bị chặn:** so sánh GWIS. Tải bằng máy local thất bại hết (EWDS trả "invalid request"); cần sửa tham số yêu cầu. Không bắt buộc.
- **Web/API (21/12):**
  - Đã kiểm tra mọi endpoint `/api/v4/*` với dữ liệu thật.
  - Tab "Dự báo v4" hiển thị đúng.
  - Đã ẩn bộ chọn ngày của v3 trên tab v4, sửa chữ "v3" ở thanh bên, đặt hindcast mặc định 31/07 → 01/10/2026.
  - Hindcast cần `data/v4/cube/feat` (5,4 GB) trên máy, tải từ Volume bằng `modal volume get vnfire-v4 data/v4/cube/feat ...`.

- **Cập nhật 21/12 chiều:**
  - Thêm lưới 0,05° (`reports/v4/GRID005_EVAL.md`) và các hạng mục chuẩn thương mại (`docs/v4/COMMERCIAL_READINESS.md`).
  - Bản đồ mã nguồn để đọc: [docs/v4/CODE_MAP.md](docs/v4/CODE_MAP.md).
  - App daily đã deploy lại; tác vụ Windows "VNFire v4 sync" tự tải bản tin lúc 19:15.
- **Cập nhật 21/12 tối:**
  - F1 0,23 so với 0,46 của bản cũ: bản cũ chấm trên ô 0,25° với nhãn "trong 2–3 ngày". Chấm v4 theo cách đó được 0,40 (1 ngày) và 0,53 (3 ngày), xem [BAO_VE_DO_AN.md](docs/v4/BAO_VE_DO_AN.md) mục 3d và `scripts/f1_explain.py`.
  - Thêm lớp "điểm đang cháy" (`vnfire/ops/hotspots.py`, `/api/v4/hotspots`, web). Daily đã redeploy và xuất lớp này lúc 07:15 và 18:30. Tác vụ sync thêm lần chạy 07:45.
  - Hướng dẫn chạy cho chủ dự án: [docs/v4/HUONG_DAN_CHAY.md](docs/v4/HUONG_DAN_CHAY.md).
- **Cập nhật 21/12 tối (2):** quyết định của chủ dự án:
  - sản phẩm chỉ còn **1–7 ngày** ("làm ít nhưng đúng");
  - giao diện **không thanh cuộn**, chia nhiều tab;
  - mục tiêu "bắt tốt hơn Kiểm lâm (pcccr.vn)".
  - Đã làm: `OPS_MAX_LEAD=7`, 7 tab mới trong `apps/web/src/v4/`, so sánh `scripts/compare_kiemlam.py` (v4 bắt 1,5–1,8 lần khi cùng diện tích), danh sách tuần tra 1%. Xem BAO_VE_DO_AN mục 3e.

## 4. Việc tiếp theo
1. Chuẩn bị bảo vệ theo [docs/v4/BAO_VE_DO_AN.md](docs/v4/BAO_VE_DO_AN.md): slide, kịch bản demo, câu hỏi dự kiến.
2. Trước buổi bảo vệ: chạy `fetch_latest`, bật API (`python -m uvicorn services.api.main:app --port 8000`) và web (`npm run dev` trong `apps/web`), thử hindcast.
3. Tuỳ chọn: sửa yêu cầu GWIS; nhãn từ báo cáo Kiểm lâm để cải thiện cháy nhỏ miền Bắc; theo dõi `verification.csv` qua mùa khô 2–4/2027.
4. Commit khi chủ dự án yêu cầu (chưa commit; không commit `.env`).

## 5. Lưu ý kỹ thuật quan trọng cho người làm tiếp
- **Windows console:** luôn đặt `PYTHONIOENCODING=utf-8` (và `PYTHONUTF8=1` cho lệnh `modal`), nếu không sẽ lỗi `charmap`.
- **Lệnh Modal:**
  - Phải chỉ rõ entrypoint `modal_apps/train_v4.py::main` (file có 3 entrypoint: `main`, `upload`, `download`).
  - `--detach` an toàn vì việc điều phối chạy trong hàm remote `orchestrate`.
- **Thời gian:** ERA5 06 UTC = 13h VN, 09 UTC = 16h VN, 00 UTC = 7h VN; mưa 7h→7h. FIRMS UTC +7h rồi mới lấy ngày.
- **Nhãn:** đọc `label_sensor.npy` (0 không có dữ liệu, 1 S-NPP, 2 NOAA-20, 3 NOAA-21).
- **Bộ đặc trưng phụ thuộc file tĩnh có hay không.** Luôn dùng `Forecaster.bind(store)` trước khi predict, và index cột bằng `store.feature_names()`.
- **Open-Meteo miễn phí:** 10.000 lượt/ngày; mỗi lần chạy hằng ngày tốn khoảng 2.700 lượt.
- **Chi phí Modal ước tính:** dự báo hằng ngày CPU 8, RAM 48 GB, khoảng 15–20 phút/lần.
- **Thư mục chưa commit:** `vnfire/`, `modal_apps/`, `docs/v4/`, `tests/unit/test_v4_core.py`, `UPGRADE_PLAN_V4.md`, `HANDOFF_V4.md`, cùng các sửa đổi trong `services/api/` và `apps/web/`. Dữ liệu lớn nằm trong `data/v4/` (không commit).

---

## Prompt gợi ý cho context mới
```
Đọc HANDOFF_V4.md (mục 3–4), UPGRADE_PLAN_V4.md và docs/v4/BAO_VE_DO_AN.md. Hệ thống v4.2 đã train xong và chạy hằng ngày trên Modal. Tiếp tục chuẩn bị bảo vệ đồ án: <việc cụ thể>. Dùng giờ Việt Nam, không in khoá bí mật, chưa commit.
```
