# Bản đồ mã nguồn v4 — đọc theo thứ tự nào

> Viết ngày 21/12/2026 (giờ VN). Package `vnfire/` khoảng 6.400 dòng Python, độc lập với `ml_pipeline/` cũ (v3).
> Thứ tự dưới đây đi theo dòng dữ liệu: **cấu hình → thu thập → đặc trưng → mô hình → đánh giá → vận hành → API/web**.
> Mỗi file đều có docstring đầu file giải thích mục đích. Nên đọc docstring trước rồi mới đọc code.

## 1. Nền tảng (đọc trước, khoảng 500 dòng)
| File | Nội dung chính | Điểm cần hiểu |
|---|---|---|
| [vnfire/config.py](../../vnfire/config.py) | Đường dẫn, giờ VN (`now_vn`), chia tập train/val/test, danh sách lead, `open_meteo()` | Mọi ngày tháng theo UTC+7. Train 2012-03 → 2023, val 2024, test 2025 → |
| [vnfire/grid.py](../../vnfire/grid.py) | Lưới 2.793 ô 0,1°, ma trận lân cận | `cell_idx` là chỉ số dùng ở mọi nơi |
| [vnfire/calendar_vn.py](../../vnfire/calendar_vn.py) | Âm lịch, Tết, Thanh minh, Rằm tháng Bảy, tiết khí | Đặc trưng "tập quán" |
| [vnfire/admin2025.py](../../vnfire/admin2025.py) | 63 → 34 tỉnh; `province_table()` chọn nguồn OSM hoặc GADM | `VNFIRE_COMMERCIAL=1` bỏ cột GADM |

## 2. Thu thập dữ liệu — `vnfire/ingest/`
| File | Nội dung |
|---|---|
| [era5_cds.py](../../vnfire/ingest/era5_cds.py) → [era5_cube.py](../../vnfire/ingest/era5_cube.py) | Tải ERA5-Land, dựng cube [ngày × ô] theo ngày VN. Mưa 24h 7h→7h lấy từ 00 UTC |
| [firms.py](../../vnfire/ingest/firms.py) | Điểm cháy VIIRS/MODIS → phân loại lớp phủ → **nhãn**. Hàm `rasterize_labels`: một cảm biến mỗi ngày (S-NPP → NOAA-20 → NOAA-21); ngày không có vệ tinh = không hợp lệ |
| [openmeteo_live.py](../../vnfire/ingest/openmeteo_live.py) | Thời tiết các ngày chưa có ERA5 + dự báo 16 ngày, hiệu chỉnh lệch theo ERA5 |
| [static_1km.py](../../vnfire/ingest/static_1km.py), [rasters.py](../../vnfire/ingest/rasters.py) | Lớp tĩnh 0,01°: lớp phủ, DEM, dân số, đường |
| [admin_osm.py](../../vnfire/ingest/admin_osm.py) | Ranh giới 34 tỉnh từ OpenStreetMap. [admin.py](../../vnfire/ingest/admin.py) là bản GADM cũ (chỉ cho nghiên cứu) |

## 3. Đặc trưng — `vnfire/features/`
| File | Nội dung |
|---|---|
| [fwi.py](../../vnfire/features/fwi.py) | FWI Canada, Nesterov P (QĐ 127/2000) |
| [cube.py](../../vnfire/features/cube.py) | Khoảng 65 đặc trưng trạng thái theo ngày; khí hậu chỉ tính trên năm train (+ bản LOYO) |
| [samples.py](../../vnfire/features/samples.py) | **`FeatureStore.make_X(t0, cell, lead)`**: điểm mấu chốt chống rò rỉ. Mọi đặc trưng chỉ đọc tại ngày as-of `t0`; ngày mục tiêu chỉ dùng lịch và khí hậu |
| [nwp_error.py](../../vnfire/features/nwp_error.py), [nwp_features.py](../../vnfire/features/nwp_features.py) | Sai số dự báo thời tiết thật (Open-Meteo Previous Runs) để train `fire_nwp` |

## 4. Mô hình — `vnfire/models/`
| File | Nội dung |
|---|---|
| [train.py](../../vnfire/models/train.py) | LightGBM `fire_core` (tầm ngắn ≤ 14, tầm xa > 14), `fire_nwp` (≤ 7 ngày, có dự báo thời tiết), `rain_core`. Hiệu chỉnh isotonic và ngưỡng F1 theo lead, chọn trên 2024 |
| [release.py](../../vnfire/models/release.py) | Chỉ phát hành mô hình mới nếu tốt hơn bản cũ trên val |
| [forecaster.py](../../vnfire/models/forecaster.py) | Nạp mô hình, `bind(store)` căn cột theo tên, `predict()`. Bộ hiệu chỉnh đọc từ `calibrators.json` (không phụ thuộc phiên bản scikit-learn) |
| [downscale.py](../../vnfire/models/downscale.py) | Mô hình độ nhạy cảm 1 km trong ô |
| [grid005.py](../../vnfire/models/grid005.py) | Lưới 0,05° gộp từ lớp 1 km, đánh giá và bản đồ vận hành |

## 5. Đánh giá — `vnfire/eval/`
| File | Nội dung |
|---|---|
| [metrics.py](../../vnfire/eval/metrics.py) | PR-AUC, F1, Brier skill, Top-K |
| [evaluate.py](../../vnfire/eval/evaluate.py) | Test 2025 →, so với Nesterov/FWI/khí hậu/quán tính/v3 → `reports/v4/EVALUATION_V4.md` |
| [events.py](../../vnfire/eval/events.py) | Backtest 24 vụ cháy thật (báo chí + GFA) |
| [hindcast.py](../../vnfire/eval/hindcast.py) | "Che dữ liệu": cắt vật lý mọi dữ liệu sau as-of rồi dự báo |
| [province_policy.py](../../vnfire/eval/province_policy.py) | Danh sách ưu tiên tuần tra theo tỉnh |
| [gwis_compare.py](../../vnfire/eval/gwis_compare.py) | So với Copernicus GWIS (chưa chạy được: EWDS từ chối yêu cầu) |

## 6. Vận hành — `vnfire/ops/`, `modal_apps/`
| File | Nội dung |
|---|---|
| [pipeline.py](../../vnfire/pipeline.py) | Chạy cả chuỗi train theo stage: `era5, cube, labels, static, features, pools, train, evaluate, events, downscale` |
| [ops/daily.py](../../vnfire/ops/daily.py) | Bản tin hằng ngày: FIRMS NRT → Open-Meteo → đặc trưng → dự báo lead 1–90, lớp 1 km, lớp 0,05° → tự chấm điểm |
| [ops/sync_local.py](../../vnfire/ops/sync_local.py) | Máy local: kiểm tra định mức Modal rồi tải bản tin về (Task Scheduler 07:45, 19:15, khi đăng nhập) |
| [ops/hotspots.py](../../vnfire/ops/hotspots.py) | Lớp "điểm đang cháy" 72 giờ (VIIRS + MODIS NRT), gắn tỉnh và mức rủi ro bản tin tối hôm trước; API `/api/v4/hotspots` |
| [ops/notify.py](../../vnfire/ops/notify.py) | Gửi cảnh báo lỗi qua webhook/Telegram |
| [ops/multisource.py](../../vnfire/ops/multisource.py) | Xác minh đa nguồn (ảnh + điểm nóng + cảm biến + CAMS) |
| [modal_apps/train_v4.py](../../modal_apps/train_v4.py) | Train trên Modal (`--detach`) |
| [modal_apps/daily_v4.py](../../modal_apps/daily_v4.py) | Cron Modal giờ VN: 18:30 dự báo, 07:15 chấm điểm, 03:00 ERA5 |

## 7. API và web
| File | Nội dung |
|---|---|
| [services/api/routers/v4_routes.py](../../services/api/routers/v4_routes.py) | `/api/v4/status, forecast, forecast-005, pixels, province-summary, province-topk, hindcast, verification, skill` |
| [services/api/routers/verify_routes.py](../../services/api/routers/verify_routes.py) | `POST /api/v4/verify` (ảnh không được lưu xuống đĩa) |
| [services/api/core/security.py](../../services/api/core/security.py) | `v4_access`: mở khi demo, bắt buộc JWT/X-API-Key khi `VNFIRE_API_AUTH=required` |
| [apps/web/src/App.tsx](../../apps/web/src/App.tsx), [components/Sidebar.tsx](../../apps/web/src/components/Sidebar.tsx) | Khung cố định một màn hình (không thanh cuộn), menu nhóm; v3 gập vào "Lưu trữ v3" |
| [apps/web/src/v4/pagesMain.tsx](../../apps/web/src/v4/pagesMain.tsx) | Tổng quan · Dự báo 7 ngày (0,1°/0,05°/1 km, danh sách tuần tra 1%) · Điểm cháy vệ tinh · Theo tỉnh |
| [apps/web/src/v4/pagesEval.tsx](../../apps/web/src/v4/pagesEval.tsx) | So với Kiểm lâm · Kiểm chứng số liệu · Che dữ liệu (hindcast) |
| [apps/web/src/v4/MapCanvas.tsx](../../apps/web/src/v4/MapCanvas.tsx), [v4/ui.tsx](../../apps/web/src/v4/ui.tsx) | Bản đồ Leaflet dùng chung; thẻ, nút, bộ chia trang (`usePager`) |
| [scripts/compare_kiemlam.py](../../scripts/compare_kiemlam.py), [scripts/f1_explain.py](../../scripts/f1_explain.py), [scripts/fire_capture_check.py](../../scripts/fire_capture_check.py) | Kiểm định: so với Kiểm lâm cùng diện tích; giải thích F1; cháy thật có được bắt không |
| [apps/web/src/lib/apiV4.ts](../../apps/web/src/lib/apiV4.ts), [lib/basemap.ts](../../apps/web/src/lib/basemap.ts) | Client API; bản đồ nền cấu hình qua biến môi trường |

## 8. Kiểm thử
- [tests/unit/test_v4_core.py](../../tests/unit/test_v4_core.py): lịch âm, FWI chuẩn, giờ VN, cảm biến dự phòng, **không rò rỉ khi che ngày**, chọn bản phát hành.
- [tests/unit/test_v4_commercial.py](../../tests/unit/test_v4_commercial.py): lưới 0,05°, bộ hiệu chỉnh JSON, công tắc Open-Meteo/OSM/xác thực, phân tích định mức.
- Chạy: `python -m pytest -q tests/unit` (62 test). CI: [.github/workflows/v4-ci.yml](../../.github/workflows/v4-ci.yml).
