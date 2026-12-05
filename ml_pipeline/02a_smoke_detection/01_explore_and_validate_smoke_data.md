---
tags: [pbl6, wildfire, stage-02, data-audit]
step: 01
---

# Bước 1: Khám phá & Kiểm tra dữ liệu Khói (`01_explore_and_validate_smoke_data`)

> [!info] Mục tiêu Bước 1
> Kiểm tra toàn vẹn 3 nguồn dữ liệu thô trong `data/02a_smoke_detection/raw/` (`fasdd`, `figlib`, `himawari_rgb`) trước khi chuẩn hóa nhãn và huấn luyện detector.

## 1. Các hạng mục kiểm tra
1. **FASDD (`audit_fasdd`):** Đọc `data.yaml`, đếm số ảnh/nhãn `.txt` theo 3 split (`train`, `val`, `test`), kiểm tra ảnh lỗi (`Image.verify()`), độ khớp tên giữa ảnh và nhãn, và phân bố diện tích bounding box (`small < 1%`, `medium 1%–10%`, `large >= 10%`).
2. **FIgLib (`audit_figlib`):** Kiểm tra `figlib_manifest.parquet` (12 dòng, 3 chuỗi, tỷ lệ `has_smoke`, trạng thái tải file cục bộ).
3. **Himawari-9 RGB (`audit_himawari_rgb`):** Kiểm tra kích thước mảng `rgb`, dải tọa độ `grid_lats`/`grid_lons` và giá trị `NaN`.

## 2. Chạy trên Windows PowerShell
```powershell
python ml_pipeline/02a_smoke_detection/01_explore_and_validate_smoke_data.py
```
Kết quả JSON lưu tại `reports/02a_smoke_detection_data_audit.json`.
