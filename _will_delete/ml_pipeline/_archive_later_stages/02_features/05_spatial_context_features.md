# Chuyên đề 5: Ngữ cảnh Không gian Queen-8 & Biên giới 20km (`05_spatial_context_features.md`)
- **Mục tiêu:** Tính `fire_self_1d/3d/7d`, `fire_prev_30d`, `days_since_fire` và cháy lân cận `neighbor_fire_1d/3d/7d` trên lưới Queen-8 (bao gồm vùng đệm biên giới 20km để bắt tín hiệu cháy lan xuyên biên giới).
- **Chống Leakage:** `seasonal_fire_climatology` chỉ được tính trên tập Train (`2000–2022`).
