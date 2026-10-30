# KHO DỮ LIỆU TẬP TRUNG ĐỒ ÁN DỰ BÁO CHÁY RỪNG (WILDFIRE DATA LAKE)
### Quản Lý, Kiểm Soát & Phân Loại Đa Miền Dữ Liệu Theo Nguồn, Thời Gian & Không Gian

> **Đường dẫn gốc:** `d:/pbl6/Wildfire_Forecasting/storage/`  
> **Tổng quy mô:** **125 tệp dữ liệu** (~1.60 GB)  
> **Trạng thái:** Toàn bộ dữ liệu từ project cũ `Rainfall_Nowcasting` (ERA5 NetCDF, GIS GeoJSON) đã được gom trọn vẹn về thư mục này. Hệ thống hoàn toàn độc lập, tự vận hành và không còn phụ thuộc vào bất kỳ đường dẫn bên ngoài nào.

---

## 🗂️ 1. CẤU TRÚC PHÂN CẤP KHO DỮ LIỆU THEO MIỀN (DATA DOMAINS)

```
d:/pbl6/Wildfire_Forecasting/storage/
│
├── 📂 raw/                                                # [TẦNG 1: DỮ LIỆU THÔ GỐC ĐA MIỀN]
│   │
│   ├── 📂 firms/                                         # [MIỀN 1: VIỄN THÁM ĐIỂM NHIỆT NASA FIRMS]
│   │   ├── README.md                                     # Chi tiết kỹ thuật cảm biến MODIS 1km & VIIRS 375m
│   │   ├── viirs-snpp_2015_vietnam.csv -> 2025.csv       # 11 file VIIRS 375m (2015 - 2025)
│   │   └── modis_2015_vietnam.csv -> 2025.csv            # 11 file MODIS 1km (2015 - 2025)
│   │   └── (Tổng: 22 file CSV, 880,331 điểm quan trắc thực tế, bao gồm El Niño 2015-2016)
│   │
│   ├── 📂 meteorology/                                   # [MIỀN 2: ĐỘNG LỰC HỌC KHÍ QUYỂN & KHÍ TƯỢNG]
│   │   │
│   │   ├── 📂 ecmwf_era5/                                # Khí tượng Lịch sử Châu Âu (NetCDF Gridded)
│   │   │   ├── README.md                                 # Chi tiết biến vật lý u10, v10, t2m, msl, tp
│   │   │   ├── vietnam_era5_2023_01_instant.nc -> 12.nc  # 24 file năm 2023 (Lưới 81x81 0.25°)
│   │   │   ├── vietnam_era5_2024_01_instant.nc -> 12.nc  # 24 file năm 2024 (Lưới 81x81 0.25°)
│   │   │   └── vietnam_era5_2025_01_instant.nc -> 12.nc  # 24 file năm 2025 (Tổng 72 file, 1.46 GB)
│   │   │
│   │   ├── 📂 historical_hourly_2015_2026/               # Khí tượng ERA5 Từng Giờ 2015-2026 (32 Trạm)
│   │   │   ├── README.md                                 # Chi tiết chuỗi 11 năm (96,400+ giờ/trạm)
│   │   │   └── vietnam_era5_hourly_2015_2026_stations.csv# Nhiệt độ, độ ẩm, gió, mưa, áp suất, VPD, FWI
│   │   │
│   │   └── 📂 forecast_nwp/                              # Dự Báo Số Trị Toàn Cầu Thời Gian Thực (Windy)
│   │       ├── README.md                                 # Đối chuẩn ECMWF IFS vs NOAA GFS, nội suy 30m-120m
│   │       ├── vietnam_ecmwf_gfs_real_forecast.json      # Dự báo 32 trạm & vườn quốc gia
│   │       └── vietnam_real_weather_windy_grid.json      # Lưới vector gió & nhiệt độ WebGIS Canvas
│   │
│   └── 📂 spatial_gis/                                   # [MIỀN 3: BẢN ĐỒ KHÔNG GIAN & CHỦ QUYỀN BIỂN ĐẢO]
│       ├── README.md                                     # Ranh giới WGS84, chủ quyền Hoàng Sa & Trường Sa
│       ├── vietnam_provinces.geojson                     # Ranh giới hành chính 63 Tỉnh/Thành Việt Nam
│       └── ne_countries.geojson                          # Ranh giới quốc tế khu vực Đông Nam Á
│
├── 📂 processed/                                          # [TẦNG 2: DỮ LIỆU ĐÃ LÀM SẠCH & HUẤN LUYỆN]
│   ├── README.md                                         # Quy trình làm sạch, cân bằng 1:1, phân chia Train/Val/Test
│   ├── vietnam_wildfire_100pct_real_ecmwf_gfs_dataset.csv# 30,000 dòng nối 100% thời tiết thật ERA5 & GFS
│   ├── vietnam_wildfire_cleaned_all.csv                  # 583,409 điểm cháy đã lọc bounding box & gán tỉnh
│   └── 📂 splits/                                        # Bộ chia mẫu Train / Val / Test chuẩn quốc tế
│       ├── train_dataset.csv                             # Train set độc lập (2018 - 2022, 31,089 mẫu)
│       ├── val_dataset.csv                               # Validation set (2023, 6,365 mẫu)
│       ├── test_dataset.csv                              # Test set độc lập (2024 - 2025, 12,546 mẫu)
│       └── dataset_metadata.json                         # Thống kê phân phối nhãn âm/dương 1:1
│
├── 📂 exports/                                            # [TẦNG 3: SẢN PHẨM TRỰC QUAN HÓA & MÔ HÌNH HÓA]
│   ├── README.md                                         # Hướng dẫn mở WebGIS Radar & tài liệu biểu đồ EDA
│   ├── 📂 windy_satellite/                               # Ứng dụng WebGIS Radar gió động Windy HTML
│   │   └── windy_satellite_vietnam.html
│   ├── 📂 figures/                                       # 5 biểu đồ EDA khoa học chất lượng cao 300 DPI
│   └── 📂 modeling/                                      # 9 biểu đồ ROC-AUC, PR-AUC, Confusion Matrix
│
└── 📂 checkpoints/                                        # [TẦNG 4: MODEL WEIGHTS & TRẠNG THÁI HỆ THỐNG]
    ├── README.md                                         # Quản lý checkpoint tải dữ liệu và trọng số model
    ├── 📂 models/                                        # File trọng số LightGBM, XGBoost, PyTorch Res-MLP
    └── crawler_checkpoint_vietnam.json                   # Checkpoint kiểm soát trạng thái tải dữ liệu
```

---

## 📊 2. BẢNG TỔNG HỢP CHI TIẾT CÁC MIỀN DỮ LIỆU

| Miền Dữ Liệu | Nguồn Thu Thập | Định Dạng | Thời Gian Bao Phủ | Phạm Vi Không Gian | Dung Lượng | Số Lượng Bản Ghi / Tệp |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **1. Viễn thám Điểm cháy** | NASA FIRMS (VIIRS & MODIS) | `.csv` | 2015 - 2025 (11 năm) | Toàn quốc ($8^\circ - 24^\circ\text{N}$) | 66.5 MB | 22 tệp (880,331 điểm nhiệt) |
| **2. Khí quyển Tái phân tích Lưới** | ECMWF ERA5 Reanalysis | `.nc` (NetCDF4) | 2023 - 2025 (36 tháng) | Lưới $81 \times 81$ ($0.25^\circ$) | 1,466 MB | 72 tệp (Hourly $u, v, t, p, r$) |
| **3. Khí tượng Từng giờ 11 Năm** | ECMWF ERA5 Climate Archive | `.csv / .json` | 2015 - 2026 (11 năm liên tục) | 32 Trạm & Vườn Quốc Gia | ~150 MB | Chuỗi $96,400+$ mốc giờ/trạm |
| **4. Dự báo Toàn cầu Live** | ECMWF IFS & NOAA GFS | `.json` | Hiện tại $\to$ 5 ngày tới | 32 Trạm & 101 Điểm lưới | 0.81 MB | Vector gió, nhiệt, FWI 72 giờ |
| **5. Bản đồ Không gian GIS** | Natural Earth & GADM | `.geojson` | Cập nhật hành chính | Toàn vẹn đất liền & hải đảo | 3.93 MB | 2 tệp (63 tỉnh & biên giới) |
| **6. Dataset Huấn luyện Thật** | Nối FIRMS + ERA5 + GFS | `.csv` | 2018 - 2025 | Tọa độ rừng Việt Nam | 2.65 MB | 30,000 dòng ($100\%$ thật) |
| **7. Bộ chia Train/Val/Test** | Cân bằng âm dương $1:1$ | `.csv` | Train: 18-22, Val: 23, Test: 24-25 | Toàn bộ các vùng sinh thái | 14.37 MB | 50,000 mẫu chuẩn |

---

## 💻 3. HƯỚNG DẪN TRUY XUẤT NHANH (QUICKSTART CODE SNIPPETS)

### Nạp tập dữ liệu huấn luyện 100% thời tiết thật (Pandas):
```python
import pandas as pd

df = pd.read_csv("storage/processed/vietnam_wildfire_100pct_real_ecmwf_gfs_dataset.csv")
print("Kích thước:", df.shape)
print("Các biến số thật:", list(df.columns))
# ['latitude', 'longitude', 'is_fire', 't2m_celsius_ecmwf', 'u10_wind_ecmwf', 
#  'v10_wind_ecmwf', 'wind_speed_ms_ecmwf', 'msl_pressure_hpa', 'tp_precip_mm', 
#  'rh_pct_ecmwf', 'fwi_ecmwf', 'danger_level']
```

### Đọc trường khí tượng NetCDF ERA5 (Xarray):
```python
import xarray as xr

# Đọc trường nhiệt độ và gió tháng 03/2024 (mùa khô đỉnh điểm)
ds_instant = xr.open_dataset("storage/raw/meteorology/ecmwf_era5/vietnam_era5_2024_03_instant.nc")
t2m = ds_instant["t2m"] - 273.15  # Đổi sang độ C
u10 = ds_instant["u10"]           # Gió thành phần U (m/s)
v10 = ds_instant["v10"]           # Gió thành phần V (m/s)

# Đọc trường mưa tích lũy
ds_accum = xr.open_dataset("storage/raw/meteorology/ecmwf_era5/vietnam_era5_2024_03_accum.nc")
tp = ds_accum["tp"] * 1000.0      # Đổi sang mm
```

### Đọc ranh giới không gian Tỉnh/Thành (GeoPandas):
```python
import geopandas as gpd

provinces = gpd.read_file("storage/raw/spatial_gis/vietnam_provinces.geojson")
print("Số đơn vị hành chính:", len(provinces))
```
