# Tổng quan Kiến trúc Hệ thống Thương mại (`01_architecture_overview`)

Hệ thống **PyroSentinel VN** được thiết kế theo mô hình Monorepo tách biệt hoàn toàn 3 khối:
1. **`ml_pipeline/`**: Thu thập dữ liệu vệ tinh (`01_ingestion/`), chuẩn hóa không-thời gian (`sync/`), kỹ thuật đặc trưng 5 chuyên đề (`02_features/`), huấn luyện 4 nhánh nhận diện độc lập (`03_models/`), tầng trọng tài hợp nhất (`04_fusion/`) và đánh giá (`05_evaluation/`).
2. **`services/`**:
   - `services/api/`: FastAPI Backend (REST API, JWT/API Key RBAC, Multi-Modal Inference, TreeSHAP XAI, giao cắt tài sản PostGIS/Shapely).
   - `services/workers/`: Background workers chạy chu kỳ 10 phút (`ingest_10m_worker.py`), dự báo hằng ngày (`forecast_daily_worker.py`) và gửi cảnh báo đa kênh (`alert_dispatcher.py` qua Telegram/Webhook/Zalo OA/Email kèm cooldown 60 phút).
3. **`apps/web/` & `infra/docker/`**: Giao diện GIS Leaflet B2B và bộ Docker Compose (`postgis`, `redis`, `api`, `worker`, `web`).
