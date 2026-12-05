# Kiến trúc Mã nguồn `ml_pipeline/`

Thư mục `ml_pipeline/` được tổ chức thành **2 phần tách bạch rõ ràng**:
- **Phần A:** 6 phân nhánh huấn luyện, đánh giá & đối chứng Production (`01` → `05`).
- **Phần B:** Các module lõi & thư viện Runtime dùng chung được `services/api/`, `services/workers/` và `tests/` import trực tiếp.

---

## Phần A — 6 Phân nhánh Huấn luyện & Kiểm chứng Production

Mỗi bước trong 6 nhánh đều tuân thủ **quy chuẩn bộ 3 tệp đồng bộ**:
- `*.py` — Mã nguồn thực thi chính (chạy trực tiếp trên CPU local hoặc Modal Cloud GPU).
- `*.ipynb` — Notebook tương tác phục vụ kiểm tra từng bước và trực quan hóa.
- `*.md` — Tài liệu kỹ thuật mô tả mục tiêu, đầu vào, đầu ra và lệnh chạy.

| Phân nhánh | Quy trình Chuẩn (Bước 1 → Bước 3/4) | Trọng số Production (`models/`) |
|---|---|---|
| **`01_forest_segmentation/`** | `01_explore_and_validate_data` → `02_build_forest_mask_and_dataset` → `03_train_forest_segmentation` | `models/forest_seg/forest_segformer_prod.pt` |
| **`02a_smoke_detection/`** | `01_explore_and_validate_smoke_data` → `02_prepare_smoke_dataset` → `03_train_smoke_detector` | `models/smoke_det/smoke_yolo_prod.pt`, `smoke_convnext_prod.pt` |
| **`02b_smoke_sensor_aerosol/`** | `01_fetch_and_validate_sensor_data` → `02_prepare_sensor_features` → `03_train_smoke_sensor_model` | `models/smoke_sensor/smoke_sensor_prod.joblib` |
| **`03_thermal_fire_detection/`** | `01_explore_and_validate_thermal_data` → `02_prepare_thermal_features` → `03_train_thermal_detector` | `models/thermal_fire/thermal_detector_prod.joblib` |
| **`04_weather_risk_forecasting/`** | `01_explore_and_validate_weather_data` → `02_prepare_weather_features` → `03_train_weather_forecaster` | `models/weather_risk/weather_forecaster_prod.joblib` |
| **`05_multimodal_fusion/`** | `01_explore_and_validate_fusion_data` → `02_build_fusion_dataset` → `03_train_multimodal_fusion` → `04_crawl_and_verify_real_vn_fires` | `models/fusion/multimodal_fusion_prod.joblib` |

### Tệp điều phối & đánh giá chung tại gốc `ml_pipeline/`
- **`evaluate_all_models_summary.py`** — Script đánh giá độc lập (*Evaluation-Only*) xuất 11 chỉ số & Confusion Matrix của toàn bộ các nhánh ra `reports/ALL_MODELS_EVALUATION_SUMMARY.md` và `.json`.
- **`README_PIPELINE_MAP.md`** — Bản đồ trực quan (Mermaid) mô tả luồng dữ liệu giữa 6 nhánh.

---

## Phần B — Thư viện Lõi & Runtime Dùng chung (`services/` & `tests/`)

Các thư mục dưới đây **KHÔNG phải mã thử nghiệm dư thừa** mà là thư viện Python nội bộ đang được `services/api/`, `services/workers/` và `tests/` import trực tiếp để chạy hệ thống Web/API và kiểm thử:

| Thư mục | Vai trò chính | Các tệp `.py` quan trọng | Nơi đang import |
|---|---|---|---|
| **`core/`** | Cấu hình hệ thống, chuẩn lưới 460 ô, vật lý FWI & schema dữ liệu | `config/settings.py`, `constants.py`, `physics/fwi.py`, `physics/fwi_engine.py`, `physics/weather_utils.py`, `schemas/multimodal_schema.py`, `utils/checkpoint_manager.py`, `utils/geo_spatial.py` | `services/api/main.py`, `services/api/core/config.py`, `services/api/services/forecast/live_weather.py`, `tests/unit/test_fwi.py` |
| **`models/`** | Lớp wrapper suy luận, kiến trúc mạng và bộ tạo đặc trưng thời tiết/nhiệt cho runtime | `weather_risk/weather_features.py`, `thermal_anom/thermal_detector.py`, `thermal_anom/crawl_thermal_worker.py`, `forest_seg/model_unet.py`, `smoke_det/smoke_detector.py` | `services/api/core/model_registry.py`, `services/api/services/forecast/feature_builder.py`, `services/workers/ingest_10m_worker.py`, `tests/unit/` |
| **`fusion/`** | Hàm hợp nhất xác suất & đánh giá không gian cho API dự báo | `meta_fusion.py`, `spatial_eval.py`, `evaluate_multimodal.py` | `services/api/core/model_registry.py`, `tests/unit/test_multimodal_phase3.py` |
| **`ingestion/`** | Trình nạp dữ liệu vệ tinh FIRMS và Himawari-9 HSD | `download_firms.py`, `himawari_hsd.py` | `tests/unit/test_multimodal_phase1_2.py` |
| **`sync/`** | Đồng bộ khung thời gian 10 phút UTC và chuẩn hóa nhãn cháy | `temporal_aligner.py`, `build_cross_verified_labels.py`, `build_fire_labels.py` | `tests/unit/test_fire_labels.py`, `tests/unit/test_multimodal_phase1_2.py` |
| **`scripts/`** | Tiện ích kiểm tra đặc trưng, khớp sự kiện cháy & dữ liệu địa lý | `evaluate_features.py`, `match_fire_events.py`, `geocode_fire_events.py`, `validate_labels_with_events.py`, `check_data.py` | `tests/unit/test_feature_and_event_tools.py` |
