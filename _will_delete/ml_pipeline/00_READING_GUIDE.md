# Bản đồ Hướng dẫn Đọc Mã nguồn `ml_pipeline/` (Reading Guide)

Tài liệu này giúp bạn đọc hiểu toàn bộ luồng xử lý dữ liệu và mô hình AI theo đúng thứ tự từ **Dữ liệu thô -> Đặc trưng -> 4 Nhánh Nhận diện -> Hợp nhất -> Đánh giá**.

---

## Thứ tự đọc đề xuất

### Bước 0: Cấu hình & Hằng số Lõi (`core/`)
1. [core/constants.py](core/constants.py) — BBox Việt Nam, lưới chuẩn 460 ô `0.25°`, danh sách 10 nguồn nhiễu nhiệt công nghiệp/đốt đồng.
2. [core/config/settings.py](core/config/settings.py) — Đường dẫn 5 miền dữ liệu độc lập (`data/01_...` đến `data/05_...`) và 5 vùng sinh thái rừng.
3. [core/schemas/multimodal_schema.py](core/schemas/multimodal_schema.py) — Hợp đồng schema chuẩn cho 4 nhánh và vector tương tác Fusion.

### Bước 1: Thu thập & Đồng bộ Dữ liệu (`01_ingestion/` & `sync/`)
1. [01_ingestion/himawari_hsd.py](01_ingestion/himawari_hsd.py) — Client AWS S3 `noaa-himawari9`, giải mã HSD nhị phân, chiếu GEOS & hiệu chuẩn Planck (B07/B13/RGB).
2. [01_ingestion/download_firms.py](01_ingestion/download_firms.py) — Client tải điểm cháy NASA FIRMS VIIRS 375m.
3. [sync/temporal_aligner.py](sync/temporal_aligner.py) — Chuẩn hóa slot 10 phút UTC và cắt nhân quả `16:00 ICT`.
4. [sync/build_cross_verified_labels.py](sync/build_cross_verified_labels.py) — Làm sạch nhãn giao cắt 3 điều kiện (Forest Mask + FFMC/Khói + Loại nhiễu).

### Bước 2: Kỹ thuật Tạo Đặc trưng (`02_features/`)
Đọc tuần tự theo đánh số chuyên đề từ 01 đến 05:
1. [02_features/01_temporal_cyclical_features.py](02_features/01_temporal_cyclical_features.py) — Chu kỳ `sin/cos(DOY)`, mùa khô Việt Nam, chu kỳ giờ.
2. [02_features/02_thermal_weather_features.py](02_features/02_thermal_weather_features.py) — Nhiệt độ, `rh_min`, `vpd_mean` (Magnus), `rain_3d`, `aridity_index`.
3. [02_features/03_fwi_physics_features.py](02_features/03_fwi_physics_features.py) — 6 chỉ số vật lý cháy rừng Canada (`FFMC`, `DMC`, `DC`, `ISI`, `BUI`, `FWI`).
4. [02_features/04_vegetation_topography_features.py](02_features/04_vegetation_topography_features.py) — `tree_cover_mean`, mất rừng, độ dốc, độ cao, tỷ lệ đất phủ.
5. [02_features/05_spatial_context_features.py](02_features/05_spatial_context_features.py) — Lân cận `Queen-8 (~30km)` và khoảng cách tới nguồn nhiễu công nghiệp.

### Bước 3: 4 Nhánh Nhận diện Độc lập (`03_models/`)
Mỗi nhánh có **>= 2 mô hình khẳng định chéo** và đi kèm bộ ba `.py` + `.ipynb` + `.md`:
1. **`01_forest_recognition/`**: Model A `U-Net ResNet34` + Model B `DeepLabV3+ / SegFormer` (`train_forest_seg.{py,ipynb,md}`).
2. **`02_smoke_recognition/`**: Model A `YOLOv8` + Model B `ConvNeXt` (`train_smoke_det.{py,ipynb,md}`).
3. **`03_fire_thermal_recognition/`**: Model A `Deep Autoencoder` + Model B `Isolation Forest` + quy tắc B07/B14 (`train_thermal_anom.{py,ipynb,md}`).
4. **`04_weather_risk_prediction/`**: Model A `LightGBM` + Model B `CatBoost` + Platt Calibration (`train_weather_risk.{py,ipynb,md}`).

### Bước 4: Tầng Trọng tài Hợp nhất (`04_fusion/`)
1. [04_fusion/meta_fusion.py](04_fusion/meta_fusion.py) — Logit-Residual Meta-Learner + Forest Veto (`< 0.20`) + Model Attribution.
2. [04_fusion/train_meta_fusion.py](04_fusion/train_meta_fusion.py) (+ `.ipynb` + `.md`).
3. [04_fusion/modal_train_all.py](04_fusion/modal_train_all.py) — Orchestrator chạy toàn bộ trên Modal T4 GPU.

### Bước 5: Đánh giá Đối chứng (`05_evaluation/`)
1. [05_evaluation/spatial_eval.py](05_evaluation/spatial_eval.py) — Đánh giá Rigid vs Spatial `r=1 (~30km)`.
2. [05_evaluation/evaluate_multimodal.py](05_evaluation/evaluate_multimodal.py) — So sánh Model 4 đơn lẻ vs Hợp nhất 4 nhánh trên Test Out-of-Time 2025.
