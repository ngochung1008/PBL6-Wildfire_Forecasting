# Chuyên đề 1: Đặc trưng Chu kỳ Thời gian (`01_temporal_cyclical_features.md`)
- **Mục tiêu:** Mã hóa tính mùa vụ liên tục bằng `sin_doy`, `cos_doy` và cờ mùa khô `is_dry_season_vn` riêng cho từng vùng sinh thái Việt Nam (Tây Nguyên/ĐNB: tháng 12–4; Tây Bắc/BTB: tháng 3–7; Đông Bắc: tháng 11–4).
- **Công thức:** $\theta = \frac{2\pi \cdot \text{DOY}}{365.25} \Rightarrow (\sin\theta, \cos\theta)$.
