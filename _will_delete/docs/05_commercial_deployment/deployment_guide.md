# Hướng dẫn Triển khai Thương mại (`05_commercial_deployment`)

## 1. Chạy Cục bộ (Development)
```bash
cp .env.example .env
uvicorn services.api.main:app --host 0.0.0.0 --port 8000
```
- Truy cập giao diện GIS B2B tại `http://localhost:8000` và tài liệu Swagger tại `http://localhost:8000/docs`.
- Tài khoản Demo mặc định: `demo@pyrosentinel.vn` / `PyroSentinel@2026`.

## 2. Chạy Production với Docker Compose (PostGIS + Redis + API + Worker + Nginx)
```bash
docker compose -f infra/docker/docker-compose.yml up -d --build
```
- **PostGIS (`postgis:16-3.4`)**: Lưu trữ đa giác tài sản (`MULTIPOLYGON 4326`), điểm dị nhiệt (`POINT 4326`) và lịch sử cảnh báo.
- **Redis (`redis:7-alpine`)**: Cache dự báo Open-Meteo hằng ngày & Pub/Sub sự kiện dị nhiệt 10 phút (`wildfire:hotspots:10m`).
- **Worker (`scheduler.py`)**: Chạy `ingest_10m_worker` mỗi 10 phút, `forecast_daily_worker` mỗi 6 giờ và `alert_dispatcher` (cooldown 60 phút/tài sản).
