# RUNBOOK — Vận hành VNFire v4

Mọi lệnh chạy từ thư mục gốc của repo. Thời gian luôn theo **giờ Việt Nam (UTC+7)**. Trên Windows nên đặt `PYTHONIOENCODING=utf-8` trước các lệnh `modal`/`python` để in được tiếng Việt.

## 0. Chuẩn bị một lần
| Việc | Lệnh / ghi chú |
|---|---|
| Thư viện local | `pip install numpy pandas pyarrow scipy scikit-learn lightgbm joblib xarray netCDF4 rasterio geopandas cdsapi requests pyyaml modal` |
| Khoá CDS (ERA5) | Local: `~/.cdsapirc`. Modal: dùng secret **`cds-api`** đã có (biến `CDS_URL`, `CDS_KEY`) |
| Khoá FIRMS (tuỳ chọn) | `modal secret create vnfire-firms FIRMS_MAP_KEY=<khoá của bạn>` (không có thì dùng file công khai 7 ngày của FIRMS) |
| Modal | `modal token new` (đã cấu hình) |

## 1. Dựng dữ liệu và huấn luyện (một lần, hoặc khi đổi code)
```bash
# 1a. Bước local cần raster lớn (đã chạy): điểm cháy, lớp tĩnh 1 km, tên tỉnh, sai số dự báo NWP
python -m vnfire.ingest.firms                       # 8,8 triệu điểm VIIRS -> phân loại theo lớp phủ tại điểm
python -m vnfire.ingest.firms --backfill-nrt 2026-11-15   # bù NRT sau khi file lưu trữ kết thúc
python -m vnfire.ingest.static_1km                  # WorldCover/Hansen/DEM/OSM/WorldPop -> 0,01°
python -m vnfire.ingest.admin                       # ô -> tỉnh (GADM)
python -m vnfire.features.nwp_error --start 2024-01-01 --end 2024-12-31 --tag calib_2024
python -m vnfire.features.nwp_error --start 2025-01-01 --end 2026-12-05 --tag valid_2025_2026
python -m vnfire.models.downscale                   # mô hình 1 km (cần pixels_1km + firms_points)

# 1b. Trên Modal (có thể tắt máy):
modal run --detach modal_apps/train_v4.py::main --stages era5,cube,labels
modal run --detach modal_apps/train_v4.py::main --stages features,pools,train,evaluate
modal run modal_apps/train_v4.py::download          # kéo models/v4 và reports/v4 về máy
```
Theo dõi: Modal dashboard → Apps → `vnfire-v4-train`. Mỗi stage `vol.commit()` khi xong, nên chạy lại sẽ không mất phần đã làm. Upload bỏ qua file đã có cùng kích thước.

## 2. Vận hành hằng ngày
```bash
modal deploy modal_apps/daily_v4.py                 # bật lịch: 18:30 dự báo · 07:15 chấm điểm · 03:00 ERA5
modal run modal_apps/daily_v4.py::run_now           # chạy ngay một lần
modal run modal_apps/daily_v4.py::fetch_latest      # kéo dự báo mới nhất về data/v4/predictions/
```
Chạy trên máy local thay cho Modal (ví dụ đặt Windows Task Scheduler lúc 18:30):
```bash
python -m vnfire.ops.daily                          # as-of = hôm nay nếu sau 17:00, không thì hôm qua
python -m vnfire.ops.daily --verify-only            # chỉ chấm điểm dự báo cũ bằng dữ liệu vệ tinh mới
```
Kết quả trong `data/v4/predictions/<ngày as-of>/`:
- `cells.parquet`: 2.793 ô × 90 lead; xác suất cháy đã hiệu chỉnh, ngưỡng, cảnh báo, mức rủi ro 1–5, xác suất mưa, khí hậu.
- `pixels.parquet`: 20.000 điểm ảnh ~1 km rủi ro cao nhất cho các lead 1, 2, 3, 5, 7.
- `summary.json` và `latest.json`: thời điểm phát hành (giờ VN), độ tươi dữ liệu, số ngày tạm tính, top ô/tỉnh, phân bố cấp Nesterov.
- `verification.csv`: tự chấm mọi dự báo cũ khi có dữ liệu vệ tinh của ngày mục tiêu (**bằng chứng vận hành thật cho hội đồng**).

## 3. "Che dữ liệu" — dự báo lại một ngày trong quá khứ
```bash
python -m vnfire.eval.hindcast --as-of 2026-07-31 --target 2026-10-01 --top 30 --pixels
```
`--strict` (mặc định) **cắt vật lý** mọi mảng đặc trưng sau ngày as-of trước khi dự báo. Test `test_no_future_information_in_features` chứng minh kết quả giống hệt khi có hay không có dữ liệu tương lai. Lead > 90 ngày dùng chế độ khí hậu (ghi chú trong JSON).

## 4. Kiểm thử
```bash
python -m pytest tests/unit/test_v4_core.py -q
```

## 5. Sự cố thường gặp
| Hiện tượng | Nguyên nhân | Xử lý |
|---|---|---|
| CDS báo `Maximum number queued requests` | CDS giới hạn số job/người dùng | Để `workers` = 1–2; code tự lùi và thử lại |
| Tải ERA5 về máy rất chậm (~10 KB/s) | Đường truyền CDS → VN | Tải trên Modal (stage `era5`) |
| Open-Meteo HTTP 429 | Vượt hạn mức 600/phút, 5.000/giờ, 10.000/ngày | Code tự chờ; mỗi lần chạy hằng ngày dùng khoảng 2.700 lượt |
| `feature cube ends … but as-of is …` | ERA5 trễ hơn 92 ngày, Open-Meteo không bù được | Chạy `era5_refresh` hoặc `python -m vnfire.ops.daily --era5` |
| S-NPP không có dữ liệu | NASA dừng S-NPP từ 02/11/2026 | Đã tự chuyển sang NOAA-20/21 (`label_sensor.npy`) |

## Đồng bộ tự động bản tin về máy local (Windows)
- Đăng ký một lần: `powershell -ExecutionPolicy Bypass -File scripts\register_v4_sync_task.ps1`.
  - Tác vụ "VNFire v4 sync" chạy lúc 19:15 hằng ngày, chạy thêm khi đăng nhập Windows và chạy bù khi máy tắt lúc 19:15.
- Mỗi lần chạy, script kiểm tra định mức Modal trước khi tải:
  - Tháng này đã bị tính tiền: dừng, không tải.
  - Credit còn dưới 2 USD: vẫn tải nhưng ghi cảnh báo.
- Chạy tay: `python -X utf8 -m vnfire.ops.sync_local`. Gói không phải Starter thì thêm `--monthly-credit <USD>` hoặc đặt biến `VNFIRE_MODAL_MONTHLY_CREDIT`.
- Log: `data/v4/logs/sync_local.log`. Trạng thái: `data/v4/predictions/sync_status.json`, cũng xem được qua `/api/v4/status` → `local_sync`.
- Gỡ tác vụ: `Unregister-ScheduledTask -TaskName "VNFire v4 sync" -Confirm:$false`.

## Lớp điểm đang cháy (phát hiện, không phải dự báo)
- Mỗi lần daily chạy (07:15 và 18:30), sau khi tải FIRMS NRT, `vnfire.ops.hotspots.export_recent()` ghi `predictions/hotspots_recent.parquet` và `.json`. File chứa 72 giờ gần nhất, VIIRS 375 m + MODIS 1 km.
- Mỗi điểm được gắn: ô 0,1°, tỉnh, và mức rủi ro mà bản tin as-of (ngày cháy − 1) đã cho ô đó ở lead 1.
- `sync_local` tải hai file này về máy.
- API `GET /api/v4/hotspots?hours=48&forest_only=false`. Trường `hours_since_last_detection` cho biết dữ liệu ở máy đã cũ bao lâu.
- Dựng lại bằng tay từ kho NRT ở máy: `python -X utf8 -m vnfire.ops.hotspots`.

## Lưới 0,05° (gộp từ lớp 1 km)
- Dựng lại và đánh giá (khoảng 12 phút trên máy local, cần `data/v4/cube/feat`): `python -X utf8 -m vnfire.models.grid005 --leads 1,7,30,90`.
- Kết quả: `reports/v4/GRID005_EVAL.md`, `data/v4/static/sub005_map.parquet` (bảng tĩnh `g` cho 11.172 ô con), `models/v4/grid005.json` (ngưỡng theo lead).
- Sau khi dựng lại, tải 2 file vận hành lên Volume (trên Git Bash đặt `MSYS_NO_PATHCONV=1`, nếu không đường dẫn `/...` bị đổi thành `C:/Program Files/Git/...`):
  `modal volume put --force vnfire-v4 data/v4/static/sub005_map.parquet /data/v4/static/sub005_map.parquet` và tương tự cho `models/v4/grid005.json`.
- Bản tin hằng ngày tự ghi `cells_005.parquet`. API `/api/v4/forecast-005` tự dựng lại từ `cells.parquet` cho các bản tin cũ.

## Ranh giới tỉnh (OSM, dùng thương mại được)
- `python -X utf8 -m vnfire.ingest.admin_osm --download` → `data/v4/static/cell_province_osm.parquet`, in ra mức khớp với GADM. Overpass hay quá tải; script tự thử lại.
- Tải lên Volume: `modal volume put --force vnfire-v4 data/v4/static/cell_province_osm.parquet /data/v4/static/cell_province_osm.parquet`.

## Triển khai thương mại
Xem `docs/v4/COMMERCIAL_READINESS.md` mục 4 (biến môi trường). Cảnh báo lỗi: `vnfire/ops/notify.py`.
