# Nhánh 3: Nhận diện Dị nhiệt & Điểm cháy Hoạt động (`train_thermal_anom.md`)

## 1. Mục tiêu bài toán
Phát hiện dị thường nhiệt bề mặt chu kỳ **10 phút/lần** từ vệ tinh địa tĩnh Himawari-9 (`B07 3.9µm - B13/B14 10.4µm`) kết hợp NASA FIRMS VIIRS 375m (FRP), đồng thời lọc bỏ nhiễu công nghiệp tĩnh.

## 2. Kiến trúc Ensemble 2 Mô hình + Quy tắc Vật lý
- **Model A (`Deep Autoencoder`, 7 -> 24 -> 8 -> 24 -> 7)**: Học phân phối nền nhiệt bình thường; điểm cháy gây lỗi tái tạo $\text{MSE} = \frac{1}{d}\|x - \hat{x}\|_2^2$ tăng vọt.
- **Model B (`Isolation Forest`)**: Cây cô lập phát hiện ngoại lệ không gian 7 chiều (`log1p_frp_mw`, `cluster_pixel_count`, `frp_rolling_3d_max`, `contextual_delta_bt_k`, `fire_prev_30d`, `log1p_days_since_fire`, `vpd_mean`).
- **Quy tắc Vật lý & Lọc nhiễu**: Sàng lọc mây lạnh (`BT13 < 265K`), tính chênh lệch bối cảnh vùng `contextual_delta_bt_k` và gán `score = 0.0` cho 10 nguồn nhiệt công nghiệp (`CONFIRMED_NEGATIVE_SOURCES`).

## 3. Công thức hợp nhất điểm dị nhiệt
$$S_{\text{thermal}} = 0.55 \cdot \sigma\big(1.35(z_{\text{iso}} - 1.25)\big) + 0.45 \cdot \sigma\big(1.15(z_{\text{ae}} - 1.50)\big)$$

## 4. Cách đọc chỉ số đánh giá
- **Active Thermal Detection (`ROC-AUC = 0.99`, `PR-AUC = 0.7734`)**: Khả năng phát hiện đám cháy đang bùng phát tại thời điểm hiện tại.
- **Next-day Causal Signal (`PR-AUC = 0.1452`)**: Mức độ đóng góp của dị nhiệt hôm nay cho dự báo nguy cơ ngày mai.
