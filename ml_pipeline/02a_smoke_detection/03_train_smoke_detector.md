---
tags: [pbl6, wildfire, stage-02, training, yolov8m, convnext-small, calibration]
step: 03
---

# Bước 3: Huấn luyện Hệ thống Phát hiện Khói 2 Tầng Thương mại (`03_train_smoke_detector`)

> [!info] Kiến trúc Thương mại 2 Tầng & Hiệu chỉnh Xác suất
> 1. **Tầng 1 — Object Detector (`YOLOv8m`, `imgsz=640`):** Phát hiện vùng khói/lửa cục bộ (`0: smoke, 1: fire`) với augmentation Mosaic, MixUp (`0.15`), HSV phù hợp ánh sáng rừng nhiệt đới.
> 2. **Tầng 2 — Scene & Sequence Classifier (`ConvNeXt-Small`):** Phân loại khói trên chuỗi khung hình và ảnh vệ tinh Himawari-9 (lọc mây/sương mù núi cao), áp dụng **Temperature Scaling (L-BFGS)** trên tập Validation để đạt `ECE < 0.02` và quét ngưỡng tối ưu đảm bảo **Smoke Recall >= 0.90**.
> 3. **Tự động tải dữ liệu thật trên Modal Volume (`wildfire-smoke-det-data`):** Lần đầu chạy `--mode modal-prod`, container tự tải bộ ảnh khói/lửa thật (`Simuletic/Long_Distance_Wildfire_Smoke_Detection_Dataset` + `Vertex-Test/FireSmokeDataset`) kèm Hard Negatives mây từ Himawari-9 Việt Nam, kiểm tra toàn vẹn ảnh/nhãn và lưu vĩnh viễn trên Volume (`commercial_valid = true`).

---

## 1. Quy ước File Đầu ra

| Chế độ | YOLO Checkpoint | ConvNeXt Checkpoint | Báo cáo Metrics |
| :--- | :--- | :--- | :--- |
| `local-test` (1 epoch CPU) | `models/smoke_det/local_yolo_smoke.pt` | `models/smoke_det/local_convnext_smoke.pt` | `models/smoke_det/local_metrics.json` |
| `modal-prod` (T4 GPU) | `models/smoke_det/smoke_yolo_prod.pt` | `models/smoke_det/smoke_convnext_prod.pt` | `models/smoke_det/metrics_smoke_prod.json` |

---

## 2. Lệnh chạy trên Windows PowerShell

```powershell
python ml_pipeline/02a_smoke_detection/03_train_smoke_detector.py --mode local-test
python ml_pipeline/02a_smoke_detection/03_train_smoke_detector.py --mode modal-prod
```
