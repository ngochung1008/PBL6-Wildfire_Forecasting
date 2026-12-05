# Hướng Dẫn Pull, Build & Chạy Demo Web Dashboard (Trong 3 Bước)

Tài liệu này dành cho thành viên trong nhóm kéo code từ nhánh `report-candidate` về chạy trực tiếp bản Demo Hệ thống Dự báo & Giám sát Cháy rừng Việt Nam (460 ô lưới `0.25°`).

---

## Yêu cầu môi trường tối thiểu
- **Git** + **Git LFS** (khuyên cài để tải trọn vẹn trọng số `models/smoke_det/smoke_convnext_prod.pt` 188.8 MB; nếu máy chưa cài LFS, Backend vẫn tự động kích hoạt chế độ fallback an toàn bằng `smoke_yolo_prod.pt` mà không lỗi crash).
- **Python 3.10+** (khuyên dùng 3.11)
- **Node.js 18+** & **npm**

---

## Bước 1: Kéo mã nguồn & trọng số mới nhất

```bash
git clone -b report-candidate <URL_REPO_CUA_NHOM>
cd PBL6-Wildfire_Forecasting

# Nếu đã clone từ trước, chỉ cần chạy:
git checkout report-candidate
git pull origin report-candidate

# Tải file trọng số lớn qua Git LFS (nếu máy có cài git-lfs)
git lfs install
git lfs pull
```

> **Kiểm tra nhanh:** File `data/05_multimodal_fusion/processed/fusion_oot_dataset_2023_2026.parquet` (~99.6 MB), `models/weather_risk/weather_forecaster_prod.joblib`, `models/thermal_fire/thermal_detector_prod.joblib`, `models/fusion/multimodal_fusion_prod.joblib` và `models/smoke_det/smoke_yolo_prod.pt` phải có mặt trên đĩa.

---

## Bước 2 & 3: Chọn 1 trong 2 cách khởi chạy

### Cách 1 (Khuyên dùng — Nhanh nhất để Demo Local)

#### 1. Cài đặt Backend Python (`uvicorn` + FastAPI)
Trên **Windows (PowerShell)**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Trên macOS/Linux dùng `source .venv/bin/activate` thay cho `Activate.ps1`.)*

#### 2. Build giao diện Web Frontend (`apps/web/dist`)
```powershell
cd apps\web
npm install
npm run build
cd ..\..
```

#### 3. Chạy máy chủ Web + API hợp nhất
```powershell
uvicorn services.api.main:app --host 0.0.0.0 --port 8000
```
Mở trình duyệt tại: **http://localhost:8000** (FastAPI tự phục vụ luôn giao diện React đã build từ `apps/web/dist/` và toàn bộ API `/api/v1/*`).

---

### Cách 2 (Chạy bằng Docker Compose)

Docker Compose sử dụng Nginx mount từ thư mục build tĩnh `apps/web/dist`, nên cần build frontend trước 1 lần (nếu chưa có):
```powershell
cd apps\web
npm install
npm run build
cd ..\..

docker compose -f infra/docker/docker-compose.yml up --build -d
```
- Giao diện Web Dashboard: **http://localhost** (cổng `80`)
- Backend FastAPI Swagger/API: **http://localhost:8000/docs**
- Tắt cụm container sau khi demo xong:
```powershell
docker compose -f infra/docker/docker-compose.yml down
```

---

## Xử lý các lỗi thường gặp

1. **Lỗi `[Errno 10048]` / Port `8000` đang bị chiếm:**
   - Có tiến trình cũ đang giữ cổng `8000`. Chạy lệnh tìm và tắt hoặc đổi sang cổng khác:
   - Windows PowerShell: `Get-NetTCPConnection -LocalPort 8000 | Select-Object OwningProcess` → `Stop-Process -Id <PID> -Force`, hoặc chạy tạm sang cổng `8001`:
     `uvicorn services.api.main:app --host 0.0.0.0 --port 8001` rồi mở `http://localhost:8001`.

2. **Mở `http://localhost:8000` chỉ thấy JSON `{"message": "..."}` hoặc lỗi `404` / trang trắng (thiếu `apps/web/dist`):**
   - Nguyên nhân: chưa chạy `npm run build` trong `apps/web`.
   - Cách sửa: chạy lại:
     ```powershell
     cd apps\web
     npm install
     npm run build
     cd ..\..
     ```
     sau đó restart `uvicorn`.

3. **Tab `Xác thực AI Khói` báo fallback hoặc lỗi khi tải `smoke_convnext_prod.pt`:**
   - Nguyên nhân: máy chưa cài `git-lfs` hoặc quên chạy `git lfs pull`, khiến `models/smoke_det/smoke_convnext_prod.pt` chỉ là file pointer vài trăm byte.
   - Cách sửa: cài Git LFS và chạy `git lfs pull`. Nếu không cài kịp lúc demo, Backend **tự động chuyển sang `YOLO11s Detector (ConvNeXt Missing Fallback)`** để tiếp tục chạy mà không sập server.

4. **Chọn ngày ngoài khoảng OOT trên Header:**
   - Tập dữ liệu OOT kiểm chứng lịch sử phủ từ **`2023-01-01` đến `2026-11-13`**. Khi chọn các ngày có cháy thật trong catalog (ví dụ `2024-02-19`, `2025-03-15`, `2025-04-12`), Backend sẽ chạy inference trực tiếp qua Production Adapters (`Weather + Thermal + Meta-Fusion + TreeSHAP 78 features`) và tô màu cảnh báo theo đúng ngày đó.
