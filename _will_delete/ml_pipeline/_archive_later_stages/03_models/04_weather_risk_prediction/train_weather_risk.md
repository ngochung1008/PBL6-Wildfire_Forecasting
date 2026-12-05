# Nhánh 4: Dự báo Nguy cơ Cháy theo Khí tượng & Nhiên liệu (`train_weather_risk.md`)

## 1. Mục tiêu bài toán
Dự báo xác suất cháy rừng ngày hôm sau ($d+1$, từ 16:00 ICT hôm nay đến 16:00 ICT ngày mai) cho 460 ô lưới `0.25°` Việt Nam trên 23 đặc trưng nhân quả (`WEATHER_CAUSAL_FEATURES`).

## 2. Kiến trúc Ensemble 2 Mô hình + Hiệu chỉnh Xác suất
- **Model A (`LightGBM Classifier`)**: Tree boosting theo lá (`num_leaves=47`, `max_depth=7`), xử lý tốt tương tác phi tuyến và tốc độ suy luận < 5ms.
- **Model B (`CatBoost Classifier`)**: Symmetric oblivious trees chống overfitting trên dữ liệu bảng khí tượng.
- **Blend & Platt Calibration**:
  $$p_{\text{raw}} = 0.5 \cdot P_{\text{LGBM}} + 0.5 \cdot P_{\text{CatBoost}}, \quad P_{\text{cal}} = \sigma\big(a \cdot \text{logit}(p_{\text{raw}}) + b\big)$$
  Hiệu chỉnh trên **Val 2024** giúp giảm `Brier Score` từ `0.034` xuống `0.02884` trên Test 2025.

## 3. Cách đọc chỉ số đánh giá (Split Out-of-Time: Train <=2023, Val 2024, Test 2025)
- **PR-AUC (`0.2969`)**: Thước đo quan trọng nhất vì tỷ lệ cháy dương chỉ ~2.6%.
- **ROC-AUC (`0.9070`)**: Khả năng xếp hạng ô nguy cơ cao hơn ô an toàn.
- **Brier Score (`0.02884`)**: Độ tin cậy của xác suất dự báo (càng gần 0 càng chính xác).
