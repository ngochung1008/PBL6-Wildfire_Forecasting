# Nhánh 2: Nhận diện Luồng Khói (`train_smoke_det.md`)

## 1. Mục tiêu bài toán
Phát hiện sớm các cột khói cháy rừng từ ảnh quang học ban ngày (HPWREN FIgLib, FASDD và Himawari-9 RGB `B03/B02/B01`).

## 2. Kiến trúc Ensemble 2 Mô hình
- **Model A (`YOLOv8n` Object Detector trên FASDD)**: Khoanh vùng bounding box luồng khói & ngọn lửa với tốc độ real-time.
- **Model B (`ConvNeXt-Tiny` Classifier trên FIgLib)**: Phân loại xác nhận khung hình có khói thực sự vs mây mù/sương núi nhiệt đới bằng xác suất nhị phân.
- **Solar Elevation Gate**: Chỉ kích hoạt suy luận quang học khi góc cao mặt trời $\ge 10^\circ$ (ban ngày).

## 3. Hàm mất mát
- **YOLOv8**: CIoU Box Loss + Distribution Focal Loss (DFL) + Binary Cross-Entropy (BCE) cho class.
- **ConvNeXt**: `BCEWithLogitsLoss(pos_weight)` để cân bằng mẫu khói/không khói.

## 4. Cách đọc chỉ số đánh giá
- **mAP@50 & mAP@50-95**: Độ chính xác định vị hộp khói ở ngưỡng IoU 0.50 và trung bình 0.50..0.95.
- **PR-AUC (Average Precision)**: Thước đo chuẩn cho bài toán mất cân bằng (lưu ý: `PR-AUC` cao quan trọng hơn `ROC-AUC`).
- **Trạng thái SaaS Pivot**: Mặc định tắt trong API (`ENABLE_SMOKE_MODEL=false`) cho đến khi bổ sung đủ dữ liệu khói Himawari-9 gắn nhãn tại Việt Nam.
