# DELETE MANIFEST — Dữ liệu Dư thừa Đã Chuyển vào `data/_will_delete/`

Các tệp và thư mục dưới đây từng nằm ngoài 6 nhánh chuẩn (`01_forest_segmentation`, `02a_smoke_detection`, `02b_smoke_sensor_aerosol`, `03_thermal_fire_detection`, `04_weather_risk_forecasting`, `05_multimodal_fusion`) và đã được **di chuyển an toàn** vào `data/_will_delete/` (giữ nguyên cấu trúc thư mục gốc để kiểm tra trước khi xóa vĩnh viễn).

> [!important] Bảo toàn Dữ liệu Sự kiện Thật
> Tệp `data/events/fire_events_vietnam.json` đã được sao chép bảo toàn sang `data/05_multimodal_fusion/events/fire_events_vietnam.json` trước khi chuyển thư mục `data/events/` cũ vào `data/_will_delete/`.

## 1. Kiểm tra Tham chiếu Đường dẫn Cũ trong `ml_pipeline/`
Toàn bộ 6 nhánh Production mới (`01`–`05`) **không còn tham chiếu** tới các thư mục cũ này. Chỉ có một số script/notebook nháp hoặc thư mục lưu trữ cũ còn nhắc tới:
- `ml_pipeline/01_forest_segmentation/01_explore_and_validate_data.ipynb` (`data/processed` trong ghi chú tham khảo)
- `ml_pipeline/fusion/modal_train_all.py` (`data/processed`, `data/interim`)
- `ml_pipeline/ingestion/download_firms.py` (`data/raw`)
- `ml_pipeline/scripts/evaluate_features.py` (`data/processed`)
- `ml_pipeline/scripts/geocode_fire_events.py` (`data/events`)
- `ml_pipeline/scripts/match_fire_events.py` (`data/raw`)
- `ml_pipeline/_archive_later_stages/01_ingestion/download_firms.py` (`data/raw`)
- `ml_pipeline/_archive_later_stages/04_fusion/modal_train_all.py` (`data/processed`, `data/interim`)

## 2. Danh sách 29 Tệp Đã Chuyển vào `data/_will_delete/` (~136.77 MB)

| Đường dẫn trong `data/_will_delete/` | Dung lượng (MB) | Lý do dư thừa |
|---|---:|---|
| `DATA_CATALOG.md` | 0.0082 | Catalog cũ trước khi tách 6 nhánh Obsidian |
| `events/fire_events_vietnam.json` | 0.0266 | Bản cũ (đã sao lưu sang `data/05_multimodal_fusion/events/`) |
| `interim/cell_vietnam_fraction.parquet` | 0.0073 | Bảng trung gian pipeline cũ |
| `interim/features_candidates.parquet` | 93.8138 | Bảng đặc trưng nháp cũ (đã thay bởi Nhánh `04`) |
| `interim/fire_labels_gfa.parquet` | 0.1118 | Nhãn GFA nháp cũ (đã thay bởi Nhánh `05`) |
| `interim/gfa_vietnam_ignitions.parquet` | 2.0627 | Chiết xuất GFA nháp cũ |
| `interim/hansen_cells.parquet` | 0.0213 | Hansen nháp cũ (đã thay bởi Nhánh `01`) |
| `interim/human_cells.parquet` | 0.0136 | WorldPop/OSM nháp cũ (đã thay bởi `static_human_grid_460.parquet`) |
| `interim/labels.parquet` | 0.3698 | Nhãn nháp cũ |
| `interim/modis_fire_pixels.parquet` | 1.3864 | MODIS nháp cũ (đã thay bởi Nhánh `03`) |
| `interim/modis_ndvi_cells.parquet` | 0.5694 | NDVI nháp cũ (đã thay bởi Nhánh `04`) |
| `interim/static_cells.parquet` | 0.0518 | Lưới tĩnh nháp cũ |
| `processed/README.md` | 0.0047 | Tài liệu cũ |
| `processed/cross_verified_labels.parquet` | 19.2415 | Nhãn chéo nháp cũ |
| `processed/cross_verified_labels_summary.json` | 0.0008 | Summary nhãn cũ |
| `processed/dataset.parquet` | 18.6001 | Dataset cũ trước khi chuẩn hóa 460 ô lưới |
| `processed/vietnam_grid_025_forest.geojson` | 0.2002 | GeoJSON lưới cũ |
| `reports/event_validation.parquet` | 0.0069 | Báo cáo đối chiếu sự kiện nháp cũ |
| `reports/exploration_summary.json` | 0.2271 | Summary khám phá dữ liệu cũ |
| `reports/feature_selection/1_quality.csv` | 0.0033 | Thử nghiệm chọn đặc trưng cũ |
| `reports/feature_selection/2_univariate.csv` | 0.0053 | Thử nghiệm chọn đặc trưng cũ |
| `reports/feature_selection/3_redundancy.csv` | 0.0003 | Thử nghiệm chọn đặc trưng cũ |
| `reports/feature_selection/4_elimination.csv` | 0.0018 | Thử nghiệm chọn đặc trưng cũ |
| `reports/feature_selection/4_importance.csv` | 0.0006 | Thử nghiệm chọn đặc trưng cũ |
| `reports/feature_selection/5_group_ablation.csv` | 0.0006 | Thử nghiệm chọn đặc trưng cũ |
| `reports/feature_selection/6_label_variants.csv` | 0.0005 | Thử nghiệm chọn đặc trưng cũ |
| `reports/feature_selection/summary.json` | 0.0016 | Thử nghiệm chọn đặc trưng cũ |
| `reports/training_summary_lgbm_window_3d.json` | 0.0162 | Kết quả train thử nghiệm cũ |
| `reports/training_summary_lightgbm.json` | 0.0040 | Kết quả train thử nghiệm cũ |
