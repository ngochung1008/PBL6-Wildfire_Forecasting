# Bước 3 (`05_multimodal_fusion`): Huấn luyện Phễu 3 Tầng & Xuất Bảng Cảnh báo Thương mại 460 Ô Lưới

## Kiến trúc Phễu 3 Tầng (Three-Tier Meta-Fusion)
1. **Temporal Split trên tập Out-of-Time (`2023–2026`):**
   - `Train`: `2023-01-01` → `2024-12-31`
   - `Val`: `2025-01-01` → `2025-06-30`
   - `Test`: `2025-07-01` → `2026-11-13`
2. **3 Tầng Xử lý:**
   - **Tầng 1 (Fuel Gate):** Khóa/giảm mạnh trọng số tại các ô không có rừng (`forest_prob < 0.15`).
   - **Tầng 2 (Context-Aware Monotonic Meta-Learner):** Kết hợp `LightGBM` có ràng buộc đơn điệu (`monotone_constraints`) + `LogisticRegression` + `IsotonicRegression` cho **Kênh A (`active_fire_prob`)** và **Kênh B (`forecast_risk_24h/48h/72h`)**.
   - **Tầng 3 (Commercial Decision Engine):** Phân loại 4 cấp độ (`NORMAL`, `WATCH`, `WARNING`, `CRITICAL`) kèm mã giải thích `trigger_reasons`.

## Cách chạy (CPU local, `$0 Modal`)
```bash
python ml_pipeline/05_multimodal_fusion/03_train_multimodal_fusion.py
```

## Đầu ra
- `models/fusion/multimodal_fusion_prod.joblib`
- `models/fusion/metrics_fusion_prod.json`
- `data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.parquet`
- `data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.json`
