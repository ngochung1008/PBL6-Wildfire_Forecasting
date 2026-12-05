# PBL6 Wildfire Forecasting — Hệ thống Dự báo & Cảnh báo Cháy rừng Đa phương thức (Việt Nam)

Hệ thống AI thương mại dự báo nguy cơ cháy rừng (`24h`, `48h`, `72h`) và phát hiện cháy rừng thời gian thực trên **460 ô lưới chuẩn `0.25° × 0.25°` (`VN_025`)** toàn lãnh thổ Việt Nam, tích hợp 6 phân nhánh mô hình qua kiến trúc **Phễu 3 Tầng (Three-Tier Meta-Fusion)**.

---

## 1. Kiến trúc 6 Nhánh Production (`ml_pipeline/`)

| Nhánh | Nhiệm vụ | Mô hình & Hiệu chỉnh | Hiệu năng Test Độc lập |
|---|---|---|---|
| `01_forest_segmentation` | Phân mảnh 3 lớp vật liệu cháy (9 kênh Sentinel-2) | `SegFormer (MiT-B2)` + Temperature Scaling | Fuel Recall `0.9462`, Fuel IoU `0.8404`, ECE `0.0062` |
| `02a_smoke_detection` | Nhận diện khói thị giác tầm xa (`nc=1`) | `YOLO11s` + `ConvNeXt-Small` ROI | Recall `0.9413`, Acc `0.9036`, F1 `0.9071` |
| `02b_smoke_sensor_aerosol` | Khói cảm biến mặt đất (IoT) & Khí dung vệ tinh (CO/AOD) | Dual-Branch `LightGBM + XGBoost` + Isotonic/Platt | IoT AUC `0.9997` (ECE `0.0042`), Sat AUC `1.0000` (ECE `0.0003`) |
| `03_thermal_fire_detection` | Phân biệt cháy rừng thật vs nhiễu nhiệt FIRMS | `LightGBM + XGBoost` + Isotonic (`2000–2026`) | ROC-AUC `0.9525`, Recall `0.9078`, ECE `0.0090` |
| `04_weather_risk_forecasting` | Dự báo nguy cơ thời tiết & Canadian FWI `24h/48h/72h` | Multi-Horizon `LightGBM + XGBoost` + Isotonic | ROC-AUC `0.8824` (24h), `0.8664` (48h), `0.8544` (72h), ECE `<= 0.0103` |
| `05_multimodal_fusion` | Bộ não Hợp nhất Phễu 3 Tầng (Kênh A Thực tại + Kênh B Dự báo) | Monotonic `LightGBM + LogisticRegression` + Isotonic | Kênh A: ROC-AUC `0.9985`, F1 `0.9013`, FPR `0.00063`, ECE `0.0005` |

### Kết quả Kiểm chứng Thực địa trên 52 Vụ Cháy Rừng Việt Nam (`2023–2026`)
- **Độ đồng thuận Nhãn Thực địa (`3x3`):** `98.08%` (`100.0%` trên 25/25 vụ cháy báo chí/VQG).
- **Tỷ lệ Phát hiện Sự kiện (`3x3`):** `96.15%`.
- **Cảnh báo Sớm 72h trước khi cháy:** `98.08%` (`92.31%` khớp chính xác ô `VN_025`), Lead-time trung bình **`3.0 ngày`**.

---

## 2. Cấu trúc Dự án
- `configs/model_registry.yaml` — Danh bạ trọng số & ngưỡng vận hành Production.
- `ml_pipeline/` — 6 nhánh huấn luyện chuẩn (`.py`, `.ipynb`, `.md`) + module dùng chung (`core/`, `fusion/`, `ingestion/`, `models/`, `scripts/`, `sync/`).
- `data/` — Dữ liệu sạch & hệ thống ghi chú Obsidian theo 6 nhánh (`01` → `05`), kèm bảng cảnh báo thương mại `data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.parquet`/`.json`.
- `models/` — Trọng số Production (`*_prod.*`, `metrics_*_prod.json`).
- `reports/` — Báo cáo tổng hợp dữ liệu, huấn luyện, đánh giá độc lập và đối chứng thực địa.
- `services/` & `apps/web/` — FastAPI backend, workers & Web Dashboard.
- `tests/` — Kiểm thử đơn vị và tích hợp (`pytest`).
