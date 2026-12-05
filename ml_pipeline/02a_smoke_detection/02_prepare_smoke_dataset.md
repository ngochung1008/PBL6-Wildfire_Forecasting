---
tags: [pbl6, wildfire, stage-02, preprocessing, hard-negatives]
step: 02
---

# Bước 2: Chuẩn hóa Dataset Khói/Lửa & Hard Negatives (`02_prepare_smoke_dataset`)

> [!info] Mục tiêu Bước 2
> 1. **Chuẩn hóa nhãn YOLO thống nhất (`0: smoke`, `1: fire`):** Tự động hoán đổi từ nhãn gốc `0: fire, 1: smoke` của `fasdd/data.yaml`.
> 2. **Đường dẫn đa nền tảng:** Ghi `data.yaml` dùng `path: .` (tương thích cả Windows local và Linux container `/app` trên Modal).
> 3. **Tạo Hard Negatives:** Sinh và gắn nhãn rỗng (`.txt` trống) cho 4 nhóm gây báo nhầm phổ biến tại Việt Nam: `thick_cloud` (mây dày), `mountain_fog` (sương mù núi cao), `sunset_glare` (nắng chiều) và `clear_forest_canopy`.

## Chạy trên Windows PowerShell
```powershell
python ml_pipeline/02a_smoke_detection/02_prepare_smoke_dataset.py
```
Đầu ra được lưu tại `data/02a_smoke_detection/processed/` (`fasdd_unified/`, `hard_negatives_manifest.parquet`, `figlib_normalized_manifest.parquet`, `smoke_classifier_manifest.parquet`).
