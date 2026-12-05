# Bước 1 (`03_thermal_fire_detection`): Kiểm kê & Kiểm tra Toàn vẹn Dữ liệu Nhiệt

## Mục tiêu
Kiểm kê toàn diện dữ liệu thô (`data/03_thermal_fire_detection/raw/`) và dữ liệu đã xử lý (`data/03_thermal_fire_detection/processed/`) trước khi xây dựng pipeline đặc trưng và huấn luyện mô hình dị thường nhiệt (`thermal_anom`):
1. Thống kê số lượng file, dung lượng, số dòng, khoảng thời gian (`min`/`max` `acq_date`), biên tọa độ Việt Nam (`latitude`/`longitude`), tỷ lệ giá trị thiếu (`null`), và schema cột của cả 6 thư mục con trong `raw/`:
   - `gfa`
   - `ir_patches`
   - `modis_2000_2026`
   - `modis_fire`
   - `viirs`
   - `viirs_2012_2026`
2. Kiểm tra `processed/clean_forest_fires_vn_2000_2026.parquet` và `processed/clean_forest_fires_summary.json`:
   - Xác minh sự hiện diện hoặc thiếu hụt các trường vật lý nhiệt cốt lõi (`brightness`/`bright_ti4`, `bright_t31`/`bright_ti5`, `frp`, `confidence`, `daynight`, `acq_date`, `acq_time`).
   - Đối chiếu `grid_id` của bảng cháy rừng sạch với 460 ô lưới chuẩn của `data/01_forest_segmentation/processed/forest_model_predictions_grid.parquet` và kiểm thử phép snap tọa độ `0.25°` cho Bước 2.
3. Xuất báo cáo kiểm toán JSON chuẩn hóa tại `data/03_thermal_fire_detection/processed/03_thermal_data_audit.json`.

## Cách chạy
```bash
python ml_pipeline/03_thermal_fire_detection/01_explore_and_validate_thermal_data.py
```

## Đầu ra
- `data/03_thermal_fire_detection/processed/03_thermal_data_audit.json`
