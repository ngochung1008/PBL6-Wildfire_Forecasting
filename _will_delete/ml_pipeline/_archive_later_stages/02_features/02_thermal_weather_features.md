# Chuyên đề 2: Đặc trưng Khí tượng & Hạn hán (`02_thermal_weather_features.md`)
- **Mục tiêu:** Trích xuất `t2m_max`, `t2m_mean`, `rh_min` (Magnus-Tetens từ $T, T_d$), `vpd_mean` (kPa), `wind_kmh`, `ssrd_wm2`, `consecutive_dry_days` (ngày mưa < 1mm) và tổng mưa 3/7/14/30 ngày.
- **Công thức Magnus-Tetens:** $RH = 100 \cdot \frac{\exp(17.625 T_d / (243.04 + T_d))}{\exp(17.625 T / (243.04 + T))}$.
