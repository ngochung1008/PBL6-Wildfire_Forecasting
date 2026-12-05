---
tags: [pbl6, wildfire, stage-01, data-audit]
step: 01
---

# Bước 1: Khám phá & Kiểm tra dữ liệu (`01_explore_and_validate_data`)

> [!info] Mục tiêu Bước 1
> Trước khi tiền xử lý hay huấn luyện mô hình, script này kiểm tra toàn bộ **tính toàn vẹn**, **số lượng file**, **hệ tọa độ (CRS)** và phát hiện sớm các lỗi đường dẫn môi trường (như đường dẫn Linux `/tmp/...` trên Windows) trong `data/01_forest_segmentation/`.

---

## 1. Đầu vào & Đầu ra

| Thành phần | Đường dẫn | Nội dung |
| :--- | :--- | :--- |
| **Đầu vào Raw** | `data/01_forest_segmentation/raw/` | `deepglobe_landcover`, `EuroSAT_RGB`, `hansen_gfc_2000_2025`, `worldcover_10m` |
| **Đầu vào Processed** | `data/01_forest_segmentation/processed/` | `forest_mask_grid.parquet`, `sentinel2_worldcover_manifest.parquet` |
| **Đầu vào Config** | `configs/regions_vn.yaml`, `configs/model_registry.yaml` | BBox Việt Nam, 5 vùng sinh thái, ngưỡng `forest_veto = 0.20` |
| **Đầu ra** | `reports/01_forest_segmentation_data_audit.json` | Báo cáo JSON kiểm toán đầy đủ các tập dữ liệu |

---

## 2. Giải thích các hàm chính trong `01_explore_and_validate_data.py`

1. `audit_deepglobe()`: Đếm số lượng ảnh vệ tinh (`*_sat.jpg`) và nhãn (`*_mask.png`) trong `train/`, `valid/`, `test/`, đồng thời đọc bảng màu `class_dict.csv` (7 lớp).
2. `audit_eurosat()`: Quét 10 thư mục lớp trong `EuroSAT_RGB/` để xác nhận đủ 27,000 ảnh mẫu Sentinel-2 64×64.
3. `audit_geotiff_dir()`: Dùng `rasterio` mở thử file GeoTIFF trong `hansen_gfc_2000_2025/` (9 file) và `worldcover_10m/` (17 file) để kiểm tra hệ tọa độ (`EPSG:4326`), kích thước raster và dung lượng.
4. `audit_processed_parquets()`:
   - Kiểm tra `forest_mask_grid.parquet` đã có đủ `shrub_20_ratio` và `grass_30_ratio` chưa (`missing_shrub_grass`).
   - Kiểm tra `sentinel2_worldcover_manifest.parquet` xem có bao nhiêu dòng trong cột `patch_path` thực sự tồn tại trên ổ đĩa Windows (`local_patches_found` vs `missing_local_patches`).
5. `run_full_audit()`: Tổng hợp kết quả và ghi file `reports/01_forest_segmentation_data_audit.json`.

---

## 3. Lệnh chạy nhanh trên Windows PowerShell

```powershell
python ml_pipeline/01_forest_segmentation/01_explore_and_validate_data.py
```

Sau khi chạy xong, mở file `01_explore_and_validate_data.ipynb` để xem trực quan ảnh mẫu DeepGlobe, EuroSAT, WorldCover/Hansen và bản đồ 460 ô lưới Việt Nam.
