# Lý thuyết 4 Nhánh Nhận diện Độc lập & Meta-Fusion (`03_models_and_theory`)

Mỗi nhánh sử dụng **từ 2 mô hình trở lên (Ensemble)** để khẳng định chéo trước khi đưa vào tầng Meta-Fusion:

1. **Nhánh 1 — Phân mảnh Rừng (`01_forest_recognition/`):**
   - Model A: `U-Net ResNet34` (bảo toàn biên chi tiết 10m).
   - Model B: `DeepLabV3+ / SegFormer MiT-B2` (khẳng định chéo ngữ cảnh & lọc nhiễu mây).
2. **Nhánh 2 — Nhận diện Khói (`02_smoke_recognition/`):**
   - Model A: `YOLOv8n` (định vị hộp bao khói trên FASDD).
   - Model B: `ConvNeXt-Tiny` (phân loại xác nhận khói vs mây trên FIgLib).
   - *Lưu ý vận hành:* Đang tắt mặc định trong API (`ENABLE_SMOKE_MODEL=false`) cho đến khi bổ sung đủ dữ liệu Himawari-9 gắn nhãn khói tại Việt Nam.
3. **Nhánh 3 — Dị nhiệt & Điểm cháy (`03_fire_thermal_recognition/`):**
   - Model A: `Deep Autoencoder` (đo lỗi tái tạo MSE nền nhiệt).
   - Model B: `Isolation Forest` (phát hiện ngoại lệ 7 chiều).
   - Quy tắc vật lý: `BT7 - BT13`, lọc mây lạnh `BT13 < 265K` & 10 nguồn nhiệt công nghiệp tĩnh.
4. **Nhánh 4 — Dự báo Khí tượng (`04_weather_risk_prediction/`):**
   - Model A: `LightGBM` + Model B: `CatBoost` + Hiệu chỉnh xác suất `Platt Calibration` trên 23 đặc trưng nhân quả.
5. **Tầng 5 — Trọng tài Meta-Fusion (`04_fusion/`):**
   - Logit-Residual Stacking (`LogisticRegression 0.85 + XGBoost 0.15`) + **Forest Veto (`forest_density < 0.20 -> 0.0`)** + **Temporal Persistence** đa khung hình 10 phút.
