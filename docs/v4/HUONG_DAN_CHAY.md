# Hướng dẫn chạy thử dự án VNFire v4

Tài liệu này giúp bạn tự kiểm tra từng phần của dự án trên máy Windows. Làm từ bước 1 đến bước 7; mỗi bước có lệnh và "dấu hiệu chạy đúng".

Ở mỗi bước có lệnh Python, mở **PowerShell tại thư mục gốc dự án** (`D:\Project\ngochung04\PBL6-Wildfire_Forecasting`) và đặt biến môi trường một lần:

```powershell
$env:PYTHONPATH = "."
```

## 0. Bức tranh tổng thể

```
Modal (đám mây, chạy cả khi tắt máy)
  ├── 03:00  tải ERA5 thời tiết
  ├── 07:15  tải điểm cháy vệ tinh đêm qua + chấm điểm bản tin cũ
  └── 18:30  bản tin dự báo 1–7 ngày (0,1° · 0,05° · 1 km) + lớp điểm đang cháy
        │
        ▼  (Task Scheduler "VNFire v4 sync": 07:45, 19:15, khi đăng nhập; kiểm tra định mức Modal trước)
Máy bạn: data/v4/predictions/
        │
        ▼
API FastAPI (cổng 8000)  →  Web React (cổng 5173)
```

## 1. Kiểm tra mã nguồn (khoảng 1 phút)

```powershell
python -X utf8 -m pytest -q tests/unit
```

Dấu hiệu chạy đúng: `63 passed`. Bộ test gồm:
- kiểm tra che dữ liệu (không rò rỉ tương lai);
- hiệu chỉnh xác suất;
- sản phẩm 0,05°;
- lớp điểm cháy;
- phân quyền API.

## 2. Lấy bản tin mới nhất từ Modal về máy

```powershell
python -X utf8 -m vnfire.ops.sync_local
```

Dấu hiệu chạy đúng:
- Dòng `credits_left_usd_est` cho biết số credit Modal còn lại.
- Có thư mục ngày mới nhất trong `data\v4\predictions\` (chứa `cells.parquet`, `cells_005.parquet`, `pixels.parquet`).
- Có file `hotspots_recent.parquet`.
- Nhật ký nằm ở `data\v4\logs\sync_local.log`.

Lưu ý:
- Bước này chạy tự động mỗi ngày, nên bình thường bạn không phải chạy tay.
- Lớp điểm cháy có từ bản tin 18:30 ngày 21/12/2026, vì app Modal vừa được cập nhật hôm đó.

## 3. Chạy API (cửa sổ PowerShell thứ nhất, để mở)

```powershell
python -m uvicorn services.api.main:app --port 8000
```

- Nếu báo cổng 8000 đang bận, có một API cũ đang chạy. Đóng cửa sổ đó, hoặc tìm tiến trình bằng `Get-NetTCPConnection -LocalPort 8000` rồi dừng nó, sau đó chạy lại.
- API cũ không có các route mới (`/api/v4/hotspots`).

Kiểm tra nhanh trong trình duyệt:
- http://127.0.0.1:8000/docs — danh sách toàn bộ API, có thể bấm "Try it out".
- http://127.0.0.1:8000/api/v4/status — bản tin mới nhất, độ tươi dữ liệu.
- http://127.0.0.1:8000/api/v4/hotspots?hours=48 — điểm đang cháy.

## 4. Chạy web (cửa sổ PowerShell thứ hai, để mở)

```powershell
cd apps\web
npm install        # chỉ lần đầu
npm run dev
```

Mở http://localhost:5173. Mỗi tab vừa đúng một màn hình, không có thanh cuộn; danh sách dài được chia trang (nút ‹ ›).

| Tab | Cần thấy |
|---|---|
| Tổng quan hôm nay | Bản đồ ngày dự báo (ô cảnh báo, ô tuần tra viền đen, điểm cháy 24 giờ), 4 chỉ số, cột cảnh báo 7 ngày, tỉnh nguy cơ |
| Dự báo 7 ngày | Bấm từng ngày; đổi Ô 0,1° / 0,05°; bật điểm ảnh 1 km; bấm một dòng để bản đồ bay tới ô đó |
| Điểm cháy vệ tinh | Điểm cháy NASA 12–72 giờ, mặc định chỉ trong rừng; theo lượt bay, theo tỉnh; "đã được dự báo chưa" |
| Theo tỉnh | 34 tỉnh × 7 ngày (số ô cảnh báo, màu = mức), cột KL ≥III = số ô cấp Nesterov ≥ III kiểu Kiểm lâm |
| So với Kiểm lâm | Cùng diện tích cảnh báo: v4 bắt 81% so với 54% của Kiểm lâm; bảng theo tháng |
| Kiểm chứng số liệu | Bắt cháy thật theo cỡ đám cháy, giải thích F1, PR-AUC 1–7 ngày, vận hành thật |
| Che dữ liệu (hindcast) | Bấm "14→15/03/26": khoảng 5 giây, 51 ô cháy thật, 29/159 cảnh báo đúng, so với Kiểm lâm cùng ngày |
| Xác minh đa nguồn | Nhập vĩ độ/kinh độ (hoặc ảnh) → 6 nguồn độc lập → kết luận |
| Nhận diện khói | Bấm một ảnh minh hoạ. Lần đầu mất khoảng 2 phút để nạp mô hình, sau đó khoảng 1 giây/ảnh |
| Lưu trữ v3 (gập sẵn) | Các trang của mô hình cũ, giữ để đối chiếu |

## 5. Tái lập các con số trong báo cáo (tùy chọn, chạy lâu)

Cần bộ dữ liệu `data\v4\cube\feat` (5,4 GB, đã có ở máy).

| Lệnh | Thời gian | Ra file | Dùng cho |
|---|---|---|---|
| `python -X utf8 scripts/f1_explain.py` | ~10 phút | `reports/v4/f1_explain.json` | Vì sao F1 0,23 so với 0,46 của bản cũ |
| `python -X utf8 scripts/fire_capture_check.py` | ~5 phút | `reports/v4/fire_capture_check.json` | Cháy thật có được bắt không |
| `python -X utf8 scripts/compare_kiemlam.py` | ~5 phút | `reports/v4/compare_kiemlam.json` | So với cách cảnh báo của Kiểm lâm |
| `python -X utf8 -m vnfire.models.grid005 --leads 1,7,30,90` | ~12 phút | `reports/v4/GRID005_EVAL.md` | Kết quả lưới 0,05° |
| `python -X utf8 -m vnfire.eval.hindcast --as-of 2026-03-14 --target 2026-03-15 --top 30` | ~1 phút | in ra màn hình | Demo "che dữ liệu" |

Bảng kết quả chính đã có sẵn trong `reports/v4/` (`EVALUATION_V4.md`, `evaluation_v4.json`), không cần chạy lại.

## 6. Xem phía Modal (đám mây)

```powershell
modal app list                                   # vnfire-v4-daily phải ở trạng thái "deployed"
modal billing summary                            # chi phí tháng này (bản tin khoảng 0,15 USD/ngày)
modal run modal_apps/daily_v4.py::run_now        # (tùy chọn) phát bản tin ngay, khoảng 7 phút, khoảng 0,15 USD
```

### Web công khai trên Modal (app `vnfire-web`)

```powershell
npm --prefix apps/web run build                  # build giao diện trước
modal deploy modal_apps/web_app.py               # URL: https://phamngochung02122005--vnfire.us-east.modal.run
```

- Web đọc thẳng bản tin mới nhất từ volume `vnfire-v4`, không cần đồng bộ về máy.
- Máy chủ tự tắt sau 10 phút không có ai truy cập; lần mở sau mất khoảng 20–30 giây để khởi động.
- Secret `vnfire-web` chứa `FIRMS_MAP_KEY` và `JWT_SECRET_KEY`.

Trang quản lý: https://modal.com/apps → `vnfire-v4-daily` có 3 lịch chạy theo giờ Việt Nam. Nếu một lần chạy lỗi, Modal gửi email cho bạn.

## 7. Đọc tài liệu theo thứ tự

1. `docs/v4/BAO_VE_DO_AN.md`: kịch bản bảo vệ, bảng số liệu, câu hỏi dự kiến. Mục 3d giải thích F1.
2. `docs/v4/MODEL_CARD_V4.md`: hồ sơ mô hình đầy đủ.
3. `docs/v4/CODE_MAP.md`: thứ tự đọc mã nguồn.
4. `docs/v4/DATA_SOURCES_AND_CITATIONS.md`: nguồn dữ liệu, trích dẫn, giấy phép.
5. `docs/v4/RUNBOOK_V4.md`: vận hành chi tiết.
6. `docs/v4/COMMERCIAL_READINESS.md`: mức độ sẵn sàng thương mại và những gì còn thiếu.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Web báo "Đang kết nối máy chủ…" mãi | API chưa chạy (bước 3) hoặc chạy sai cổng. Nếu API ở cổng khác: `$env:VNFIRE_API_URL="http://127.0.0.1:8001"; npm run dev` |
| `ModuleNotFoundError: vnfire` | Chưa đặt `$env:PYTHONPATH = "."`, hoặc không đứng ở thư mục gốc dự án |
| Thẻ "Đang cháy" báo dữ liệu cũ | Chạy bước 2. Nếu vẫn cũ, xem `data\v4\logs\sync_local.log` |
| Hindcast báo 503 | Thiếu `data\v4\cube\feat` (bộ dữ liệu 5,4 GB) |
| Tiếng Việt bị lỗi font trong terminal | Luôn chạy Python với `-X utf8` |
