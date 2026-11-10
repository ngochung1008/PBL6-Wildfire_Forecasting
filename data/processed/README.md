# HƯỚNG DẪN PHÂN LOẠI & SỬ DỤNG DỮ LIỆU TRONG `data/processed/`

Thư mục này chứa các dữ liệu đã được tiền xử lý và chuẩn hóa theo **lưới không gian 460 ô rừng của Việt Nam (độ phân giải 0.25°)** và chuỗi thời gian 2021–2025.

---

## 🟢 1. TỆP DUY NHẤT DÙNG ĐỂ HUẤN LUYỆN MÔ HÌNH (MASTER DATASET)

Nếu bạn đang viết code huấn luyện Machine Learning / Deep Learning, **bạn chỉ cần đọc duy nhất tệp này:**

### 👉 `dataset.parquet` (17.74 MB, 825,240 dòng × 27 cột)
* **Ý nghĩa:** Bảng dữ liệu cuối cùng, gồm **17 đặc trưng tinh chọn tốt nhất** + các cột nhãn mục tiêu (`label`, `label_train`, `frp_max`, `n_satellites`).
* **Cách sử dụng:**
```python
import pandas as pd

# 1. Đọc dữ liệu
df = pd.read_parquet("data/processed/dataset.parquet")

# 2. BẮT BUỘC: Lọc bỏ các ngày vệ tinh thiếu dữ liệu (91,080 dòng NaN)
df = df[df["label"].notna()]

# 3. Phân tách tập theo thời gian chuẩn của dự án:
train_df = df[df["date"] < "2024-01-01"]                                # 2021-2023 (Train)
val_df   = df[(df["date"] >= "2024-01-01") & (df["date"] < "2025-01-01")] # 2024 (Validation)
test_df  = df[df["date"] >= "2025-01-01"]                                # 2025 (Test)

# 4. Danh sách 17 features:
FEATURES = [
    "rh_min", "ffmc", "days_since_fire", "fire_prev_30d", "vpd_mean",
    "gfa_climatology", "tcdc_mean", "dswrf", "rain_3d", "forest_loss_ratio_2001_2020",
    "sin_doy", "tree_cover_mean", "t2m_max_7d", "slope_mean", "vietnam_fraction",
    "lon_center", "lat_center"
]

X_train, y_train = train_df[FEATURES], train_df["label"]
```

---

## 🟡 2. CÁC TỆP BƯỚC ĐỆM / TRUNG GIAN (KHÔNG DÙNG ĐỂ TRAIN TRỰC TIẾP)

Tất cả các tệp dưới đây là các mảnh ghép dữ liệu trung gian đã được gộp vào `dataset.parquet`. Lưới `vietnam_grid_025_forest.geojson` nằm ở `data/processed/`, `event_validation.parquet` và `exploration_summary.json` ở `data/reports/`, các tệp còn lại ở `data/interim/` (xem `src/core/config/settings.py`). Bạn **không cần nạp lại** trừ khi muốn nghiên cứu sâu từng thành phần:

| Tên Tệp | Định dạng | Nội dung |
|---|---|---|
| `vietnam_grid_025_forest.geojson` | GeoJSON | Lưới chuẩn 460 ô có rừng tại Việt Nam (dùng để vẽ bản đồ QGIS / Leaflet). |
| `cell_vietnam_fraction.parquet` | Parquet | Tỷ lệ diện tích nằm trong lãnh thổ Việt Nam của từng ô. |
| `static_cells.parquet` | Parquet | Tỷ lệ 10 lớp phủ WorldCover 2021 + độ cao, độ dốc địa hình DEM GLO-90. |
| `human_cells.parquet` | Parquet | Mật độ dân số WorldPop 2020 và mật độ đường giao thông OpenStreetMap. |
| `hansen_cells.parquet` | Parquet | Độ che phủ cây và lịch sử mất rừng 2001-2020 từ Hansen GFC. |
| `modis_fire_pixels.parquet` | Parquet | 150,525 điểm nhiệt vệ tinh MODIS kèm công suất FRP và che phủ cây. |
| `modis_ndvi_cells.parquet` | Parquet | Chuỗi chỉ số độ xanh NDVI / EVI chu kỳ 16 ngày của 460 ô. |
| `gfa_vietnam_ignitions.parquet`| Parquet | 98,199 đám cháy lớn từ Global Fire Atlas (2001-2026). |
| `fire_labels_gfa.parquet` | Parquet | Nhãn phụ từ Global Fire Atlas. |
| `labels.parquet` | Parquet | Bảng nhãn mục tiêu 839,960 dòng ô-ngày trước khi ghép với đặc trưng. |
| `features_candidates.parquet` | Parquet | Bảng tổng hợp thô 67 đặc trưng trước khi thực hiện lọc biến. |
| `event_validation.parquet` | Parquet | Đối chiếu kiểm tra với 25 vụ cháy rừng thực tế trên báo chí. |
| `exploration_summary.json` | JSON | Metadata tổng hợp phục vụ dashboard phân tích khám phá dữ liệu. |

---

## 🔵 3. THƯ MỤC `data/reports/feature_selection/` (BÁO CÁO AUDIT LỌC BIẾN)

Thư mục này **CHỈ CHỨA CÁC BÁO CÁO THỐNG KÊ (CSV & JSON)** ghi lại các bước chạy thuật toán lọc biến từ 67 đặc trưng xuống 17 đặc trưng. **KHÔNG CHỨA DỮ LIỆU ĐỂ TRAIN MÔ HÌNH**:

* `1_quality.csv`: Kiểm tra missing value và giá trị trội.
* `2_univariate.csv`: Đánh giá ROC-AUC đơn lẻ từng biến qua các năm 2021, 2022, 2023.
* `3_redundancy.csv`: Danh sách 10 cặp biến có tương quan Spearman \|r\| ≥ 0.9 bị loại bỏ.
* `4_elimination.csv` & `4_importance.csv`: Lịch sử loại trừ đệ quy (RFE) và trọng số tầm quan trọng của 17 đặc trưng được chọn.
* `5_group_ablation.csv`: Mức độ sụt giảm PR-AUC khi triệt tiêu từng nhóm đặc trưng.
* `6_label_variants.csv`: So sánh hiệu năng giữa các biến thể nhãn.
* `summary.json`: Tóm tắt metadata kết quả lựa chọn đặc trưng.

