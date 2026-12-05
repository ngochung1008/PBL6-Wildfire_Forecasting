# Tổng hợp Thực nghiệm & Benchmarks (Test Out-of-Time 2025)

Trích xuất từ `reports/multimodal_evaluation_report.json` trên tập Test Out-of-Time 2025 (`101,660` mẫu, cutoff `<= 16:00 ICT`):

| Nhánh / Mô hình | Chỉ số chính | Giá trị |
|---|---|---|
| **Model 1 (`U-Net ResNet34`)** | Test IoU / Dice / PixelAcc | `0.8075` / `0.8935` / `0.8203` (10 test patches) |
| **Model 2 (`YOLOv8n` + `ConvNeXt`)** | YOLO mAP50 / FIgLib PR-AUC | `0.7137` / `0.5022` (`attr_smoke_det = 0.0` trên Test VN) |
| **Model 3 (`Autoencoder` + `IsoForest`)** | Active ROC-AUC / Next-day PR-AUC | `0.9900` / `0.1452` |
| **Model 4 (`LightGBM` + `CatBoost` + `Platt`)** | Test PR-AUC / ROC-AUC / Brier | `0.2969` / `0.9070` / `0.02884` |
| **Fusion 4 Mô hình (Rigid `th=0.21`)** | Precision / Recall / F1 / FP | `0.3357` / `0.3351` / `0.3354` / `2,383` (**-8.06% FP**) |
| **Fusion 4 Mô hình (Spatial `r=1 ~30km`)** | Precision / Recall / F1 / Spatial FP | `0.6861` / `0.5522` / `0.6119` / `1,126` (**-7.55% FP**) |

- **Tỷ trọng đóng góp trung bình trên cảnh báo Test 2025:** Weather `85.73%`, Thermal `13.95%`, ForestMask `0.32%`, Smoke `0.0%`.
- **Hiệu quả Forest Veto:** Phủ quyết `2,873` dòng ngoài vùng rừng (`forest_density < 0.20`), loại trực tiếp `17` điểm dị nhiệt công nghiệp/phi rừng.
