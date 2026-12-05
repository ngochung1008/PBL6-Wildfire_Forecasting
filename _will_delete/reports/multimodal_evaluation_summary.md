# Báo cáo Đánh giá Đa Mô hình AI Cảnh Báo Cháy Rừng (Test Out-of-Time 2025)

## 1. Hiệu năng từng mô hình thành phần
- **Model 1 (U-Net ResNet34 Sentinel-2):** Test IoU=`0.8074804891390812`, Dice=`0.8934873643075298`, PixelAcc=`0.8202921724553919`
- **Model 2 (YOLOv8n FASDD + ConvNeXt FIgLib):** YOLO mAP50=`0.7137`, YOLO F1=`0.6876`, FIgLib PR-AUC=`0.5022`, FIgLib F1=`0.6667`
- **Model 3 (Isolation Forest + Autoencoder):** Active Thermal PR-AUC=`0.7734`, ROC-AUC=`0.99`, F1=`0.6169` | Next-day Causal PR-AUC=`0.1452`
- **Model 4 (LightGBM + CatBoost + Platt Calibration):** Test PR-AUC=`0.2969`, ROC-AUC=`0.907`, Brier=`0.02884` (giảm từ uncalibrated `0.034`)

## 2. Đối chứng Test 2025: Model 4 Đơn lẻ vs Hợp nhất 4 Mô hình

| Phương pháp & Chuẩn | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | False Positives |
|---|---:|---:|---:|---:|---:|---:|
| **(a) Model 4 Đơn lẻ (Rigid, th=0.21)** | 0.3232 | 0.3446 | 0.3336 | 0.2969 | 0.9070 | 2592 |
| **(b) Hợp nhất 4 Mô hình (Rigid, th=0.21)** | 0.3357 | 0.3351 | 0.3354 | 0.2941 | 0.8965 | 2383 |
| **(a) Model 4 Đơn lẻ (Spatial r=1 ~30km)** | 0.6820 | 0.5683 | 0.6200 | 0.5077 | 0.8502 | 1218 |
| **(b) Hợp nhất 4 Mô hình (Spatial r=1 ~30km)** | 0.6861 | 0.5522 | 0.6119 | 0.5015 | 0.8386 | 1126 |

## 3. Hiệu quả Giảm Báo Động Giả & Đóng Góp Mô Hình (Model Attribution)
- **Tỷ lệ giảm False Positives (Rigid):** `8.06%` (2592 -> 2383)
- **Tỷ lệ giảm False Positives (Spatial r=1 ~30km):** `7.55%` (1218 -> 1126)
- **Số dòng ngoài vùng rừng bị Forest Mask phủ quyết (`< 0.20`):** `2873` (trong đó loại trực tiếp `17` điểm dị nhiệt phi rừng/công nghiệp)
- **Đóng góp trung bình trên các cảnh báo Test 2025:** Weather=`0.8573`, Thermal=`0.1395`, ForestMask=`0.0032`, Smoke=`0.0`
