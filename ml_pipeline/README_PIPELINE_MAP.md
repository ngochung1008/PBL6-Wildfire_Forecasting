---
tags: [pbl6, wildfire, ml-pipeline, guide]
status: completed-all-5-stages
---

# Bản đồ Mã nguồn `ml_pipeline/` (`README_PIPELINE_MAP.md`)

> [!important] Kiến trúc đa nhánh hiện tại (Hoàn tất toàn bộ 5 Giai đoạn)
> - **Giai đoạn 01 (`01_forest_segmentation/`):** Mặt nạ rừng & vật liệu cháy 460 ô lưới Việt Nam (đã hoàn tất).
> - **Giai đoạn 02a (`02a_smoke_detection/`):** Nhận diện Khói **Thị giác** (`YOLO11` + `ConvNeXt` — giữ nguyên trọng số tại `models/smoke_det/`).
> - **Giai đoạn 02b (`02b_smoke_sensor_aerosol/`):** Nhận diện Khói **Cảm biến & Khí dung** (Sentinel-5P CO, MODIS AOD 550nm + Trạm IoT PM2.5/TVOC/eCO2 — đã hoàn tất trên CPU local).
> - **Giai đoạn 03 (`03_thermal_fire_detection/`):** Phát hiện & Xác thực Dị thường Nhiệt MODIS/VIIRS (`LightGBM + XGBoost Ensemble` + Isotonic Calibration — đã hoàn tất trên CPU local).
> - **Giai đoạn 04 (`04_weather_risk_forecasting/`):** Dự báo Nguy cơ Thời tiết & Canadian FWI đa chân trời 24h / 48h / 72h (`Multi-Horizon LightGBM + XGBoost Ensemble` — đã hoàn tất trên CPU local).
> - **Giai đoạn 05 (`05_multimodal_fusion/`):** Bộ não Hợp nhất Phễu 3 Tầng (`Three-Tier Context-Aware Monotonic Meta-Fusion` + Bảng cảnh báo thương mại 460 ô lưới `.parquet` & `.json` — đã hoàn tất trên CPU local).

---

## 1. Sơ đồ kiến trúc thư mục `ml_pipeline/`

```mermaid
flowchart TD
    ROOT["ml_pipeline/"] --> S1["01_forest_segmentation/<br/>(Lớp nền Rừng & Vật liệu cháy)"]
    ROOT --> S2A["02a_smoke_detection/<br/>(Khói Thị giác: YOLO + ConvNeXt)"]
    ROOT --> S2B["02b_smoke_sensor_aerosol/<br/>(Khói Cảm biến + Khí dung)"]
    ROOT --> S3["03_thermal_fire_detection/<br/>(Dị nhiệt MODIS/VIIRS)"]
    ROOT --> S4["04_weather_risk_forecasting/<br/>(Khí tượng FWI 24h/48h/72h)"]
    ROOT --> S5["05_multimodal_fusion/<br/>(Hợp nhất Phễu 3 Tầng 460 Ô Lưới)"]
    ROOT --> LIB["Thư viện dùng chung (Runtime)<br/>core/, models/, fusion/, ingestion/, sync/, scripts/"]

    S1 --> D1["data/01_forest_segmentation/"]
    S2A --> D2A["data/02a_smoke_detection/"]
    S2B --> D2B["data/02b_smoke_sensor_aerosol/"]
    S3 --> D3["data/03_thermal_fire_detection/"]
    S4 --> D4["data/04_weather_risk_forecasting/"]
    S5 --> D5["data/05_multimodal_fusion/"]
    S2A --> M2A["models/smoke_det/"]
    S2B --> M2B["models/smoke_sensor/"]
    S3 --> M3["models/thermal_fire/"]
    S4 --> M4["models/weather_risk/"]
    S5 --> M5["models/fusion/"]
```

---

## 2. Chức năng từng thư mục trong `ml_pipeline/`

| Thư mục | Trạng thái | Tác dụng |
| :--- | :---: | :--- |
| **`01_forest_segmentation/`** | Hoàn tất | Phân mảnh 3 lớp vật liệu cháy 9 kênh & xuất `forest_model_predictions_grid.parquet` (460 ô lưới). |
| **`02a_smoke_detection/`** | Hoàn tất | Phát hiện khói thị giác từ camera/vệ tinh (`smoke_yolo_prod.pt`, `smoke_convnext_prod.pt`). |
| **`02b_smoke_sensor_aerosol/`** | Hoàn tất | Dual-Branch LightGBM + Ensemble cho Vệ tinh Khí dung (CO/AOD) & Trạm IoT (PM2.5/TVOC/eCO2), chạy CPU local. |
| **`03_thermal_fire_detection/`** | Hoàn tất | Khôi phục nhiệt độ sáng (`t4`/`t5`), snap 460 ô lưới, huấn luyện LightGBM + XGBoost Ensemble (`thermal_detector_prod.joblib`) trên CPU local. |
| **`04_weather_risk_forecasting/`** | Hoàn tất | Tổng hợp 460 ô lưới, bổ sung NDVI/EVI, ONI, GFS `soilw`, WorldPop/OSM, huấn luyện Multi-Horizon Ensemble (`24h`/`48h`/`72h`) trên CPU local. |
| **`05_multimodal_fusion/`** | Hoàn tất | Hợp nhất Phễu 3 Tầng (`multimodal_fusion_prod.joblib`) trên tập Out-of-Time `2023–2026` & xuất bảng cảnh báo thương mại `vietnam_460_commercial_alerts.parquet`/`.json`. |
| `core/`, `models/`, `fusion/`, `ingestion/`, `sync/`, `scripts/` | Runtime backend | Thư viện dùng chung được `services/api/` và `tests/unit/` import trực tiếp. |
