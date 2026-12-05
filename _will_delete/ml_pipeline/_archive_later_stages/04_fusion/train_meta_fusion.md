# Tầng 5: Trọng tài Hợp nhất Đa Mô hình (`train_meta_fusion.md`)

## 1. Mục tiêu bài toán
Kết hợp xác suất từ 4 nhánh độc lập thành **1 xác suất cảnh báo cuối cùng** kèm **Phân rã đóng góp (Model Attribution)** và **Luật Phủ quyết Không gian (Forest Veto)**.

## 2. Kiến trúc Logit-Residual Meta-Learner
- Chuyển xác suất Weather ($w$) và Thermal ($t$) sang không gian Log-Odds: $\ell_w = \text{logit}(w)$, $\ell_t = \text{logit}(t)$.
- Dựng ma trận tương tác 9 chiều kết hợp `forest_density` ($f$) và `smoke_prob` ($s$).
- Huấn luyện **OOF 5-Fold Time-Series CV chỉ trên Val 2024** với:
  - **Logistic Regression (`C=0.2`)** trọng số `0.85`.
  - **XGBoost Residual (`max_depth=2`, `base_margin=lw`)** trọng số `0.15`.
- **Luật Phủ quyết & Persistence**:
  - Nếu `forest_density < 0.20` (vùng đô thị/lúa/mặt nước): ép `fusion_wildfire_prob = 0.0` (loại bỏ `2,873` dòng ngoài rừng trên Test 2025, giảm `8.06%` False Positives).
  - Nếu có tín hiệu khói (`smoke_prob >= 0.50`) hoặc xác thực đa khung hình (`persistence >= 2`): kích hoạt cộng hưởng xác suất.

## 3. Đọc kết quả đối chứng Test 2025
- **Rigid (`th=0.21`)**: Precision `0.3357`, Recall `0.3351`, F1 `0.3354`, giảm FP từ `2,592 -> 2,383` (`-8.06%`).
- **Spatial `r=1 (~30km)`**: Precision `0.6861`, Recall `0.5522`, F1 `0.6119`, giảm Spatial FP từ `1,218 -> 1,126` (`-7.55%`).
