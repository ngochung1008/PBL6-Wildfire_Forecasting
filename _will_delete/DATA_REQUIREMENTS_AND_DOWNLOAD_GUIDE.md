# Hướng dẫn Yêu cầu Dữ liệu & Tải Dữ liệu Chuẩn Thương Mại (`DATA_REQUIREMENTS_AND_DOWNLOAD_GUIDE.md`)

Tài liệu này tổng hợp đầy đủ danh mục dữ liệu cần tải và khảo sát để nâng cấp hệ thống **PyroSentinel VN** từ mức nghiên cứu lên độ chính xác **SaaS Thương mại tại Việt Nam**.

---

## Bảng Tổng hợp 4 Cụm Nhận diện (8 Mô hình Thành phần + 1 Meta-Fusion)

| Cụm / Nhánh | Mô hình thành phần | Mục tiêu | Trạng thái dữ liệu hiện tại | Thư mục đích trong `data/` |
|---|---|---|---|---|
| **Nhánh 1: Phân mảnh Rừng** | Model A: `U-Net ResNet34`<br>Model B: `DeepLabV3+ / SegFormer` | Tạo Forest Mask 10m lọc nhiễu đô thị/lúa | Mới có 90 patch Sentinel-2 + DeepGlobe/EuroSAT/Hansen | `data/01_forest_segmentation/` |
| **Nhánh 2: Nhận diện Khói** | Model A: `YOLOv8n`<br>Model B: `ConvNeXt-Tiny` | Phát hiện luồng khói ban ngày trên ảnh quang học | Thiếu ảnh Himawari-9 RGB VN gắn nhãn khói | `data/02_smoke_detection/` |
| **Nhánh 3: Dị nhiệt & Điểm cháy** | Model A: `Deep Autoencoder`<br>Model B: `Isolation Forest` | Phát hiện điểm cháy 10 phút/lần & lọc nhiễu công nghiệp | Có MODIS Fire & mẫu Himawari-9/VIIRS; thiếu chuỗi dài IR | `data/03_thermal_fire_detection/` |
| **Nhánh 4: Dự báo Khí tượng** | Model A: `LightGBM`<br>Model B: `CatBoost` + `Platt` | Dự báo xác suất cháy ngày mai ($d+1$) | Có GFS 2021–2025, NDVI, Open-Meteo; cần ERA5-Land 0.1° | `data/04_weather_risk_forecasting/` |
| **Tầng 5: Meta-Fusion** | `SpatialMaskedMetaLearner` (LR + XGBoost) | Trọng tài hợp nhất 4 nhánh + Forest Veto + Persistence | Có `smoke_10m` & `thermal_10m` mẫu | `data/05_multimodal_fusion/` |

---

## Chi tiết Dữ liệu Cần tải cho Từng Cụm

### 1. Nhánh 1 — Nhận diện & Phân mảnh Rừng (`data/01_forest_segmentation/`)
- **Dataset cần tải:**
  1. **Sentinel-2 Level-2A (10m, 6 kênh: B02, B03, B04, B08, B11, B12 + SCL Cloud Mask)**
     - *Nguồn chính thức:* Copernicus Data Space Ecosystem (`https://dataspace.copernicus.eu/`) hoặc AWS Earth Search STAC (`https://earth-search.aws.element84.com/v1`).
     - *Vùng & Thời gian:* Toàn lãnh thổ Việt Nam (`lon 102.0–110.0, lat 8.0–23.6`), ưu tiên 5 vùng sinh thái rừng (Tây Bắc, Đông Bắc, Bắc Trung Bộ, Tây Nguyên, Đông Nam Bộ), mùa khô & mùa mưa `2023–2025` (cloud cover `< 15%`).
     - *Dung lượng ước tính:* `15 – 25 GB`.
  2. **ESA WorldCover 2021 v200 (10m Land Cover Labels)**
     - *Nguồn chính thức:* `https://esa-worldcover.org/` hoặc AWS `s3://esa-worldcover/v200/2021/map/`.
     - *Dung lượng ước tính:* `2 – 4 GB` cho các tile phủ Việt Nam.
- **Định dạng chuẩn & Đường dẫn đặt vào:**
  - GeoTIFF (`.tif`, `EPSG:4326`) đặt vào `data/01_forest_segmentation/raw/sentinel2_vn/` và `data/01_forest_segmentation/raw/worldcover_vn/`.

### 2. Nhánh 2 — Nhận diện Luồng Khói (`data/02_smoke_detection/`)
- **Dataset cần tải:**
  1. **FASDD (Fire and Smoke Detection Dataset - YOLO Format)**
     - *Nguồn chính thức:* HuggingFace `https://huggingface.co/datasets/seawsurf/fire_smoke_dataset_fasdd_cv` (`FASDD_CV.zip`).
     - *Dung lượng ước tính:* `~3.5 GB`.
  2. **HPWREN FIgLib (Fire Ignition Library Sequences)**
     - *Nguồn chính thức:* `https://hpwren.ucsd.edu/FIgLib/` (hoặc GitHub `FIgLib` metadata).
     - *Dung lượng ước tính:* `5 – 10 GB`.
  3. **Himawari-9 Optical RGB (B03/B02/B01) tại Việt Nam (Tự gắn nhãn khói vs mây)**
     - *Nguồn chính thức:* AWS Open Data `s3://noaa-himawari9/` (mảnh `S0410`, `S0510`, khung giờ ban ngày `01:00–09:00 UTC`).
     - *Vùng & Thời gian:* Việt Nam, các đợt cháy lớn mùa khô `2024–2025`.
     - *Dung lượng ước tính:* `5 – 15 GB`.
- **Định dạng chuẩn & Đường dẫn đặt vào:**
  - Ảnh `.jpg`/`.png` + nhãn YOLO `.txt` (`0: fire, 1: smoke`) đặt vào `data/02_smoke_detection/raw/fasdd/`, `data/02_smoke_detection/raw/figlib/`, `data/02_smoke_detection/raw/himawari_rgb_vn_labeled/`.

### 3. Nhánh 3 — Dị nhiệt & Điểm cháy Hoạt động (`data/03_thermal_fire_detection/`)
- **Dataset cần tải:**
  1. **Himawari-9 HSD Hồng ngoại B07 (3.9µm) & B13/B14 (10.4–11.2µm)**
     - *Nguồn chính thức:* AWS Open Data `https://noaa-himawari9.s3.amazonaws.com/` (không cần API Key, mảnh `S0410`, `S0510`, chu kỳ 10 phút).
     - *Vùng & Thời gian:* Việt Nam, tối thiểu 3–6 tháng mùa khô `2024–2025` để hiệu chỉnh nền nhiệt theo giờ.
     - *Dung lượng ước tính:* `10 – 30 GB` (sau khi cắt BBox VN & giải nén `.npz`).
  2. **NASA FIRMS VIIRS 375m (Suomi-NPP & NOAA-20) Archive & NRT**
     - *Nguồn chính thức:* `https://firms.modaps.eosdis.nasa.gov/active_fire/` & API `FIRMS_MAP_KEY`.
     - *Vùng & Thời gian:* `country/VNM`, `2021–2026`.
     - *Dung lượng ước tính:* `100 – 300 MB` (CSV/Parquet).
- **Định dạng chuẩn & Đường dẫn đặt vào:**
  - `.npz` (Brightness Temperature Kelvin) vào `data/03_thermal_fire_detection/raw/ir_patches/`, `.parquet`/`.csv` vào `data/03_thermal_fire_detection/raw/viirs/`.

### 4. Nhánh 4 — Dự báo Nguy cơ Khí tượng & FWI (`data/04_weather_risk_forecasting/`)
- **Dataset cần tải:**
  1. **Copernicus ERA5-Land Hourly/Daily (0.1° ~ 9km)**
     - *Nguồn chính thức:* Copernicus Climate Data Store `https://cds.climate.copernicus.eu/` (biến: `2m_temperature`, `2m_dewpoint_temperature`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, `total_precipitation`, `surface_solar_radiation_downwards`).
     - *Vùng & Thời gian:* Việt Nam (`24°N, 102°E, 8°S, 110°E`), `2021–2025`.
     - *Dung lượng ước tính:* `4 – 8 GB` (NetCDF `.nc`).
  2. **Open-Meteo Historical & Live NWP API**
     - *Nguồn chính thức:* `https://api.open-meteo.com/v1/forecast` (đã tích hợp tự động trong `services/api/services/forecast/live_weather.py`).
- **Định dạng chuẩn & Đường dẫn đặt vào:**
  - File `.nc` / `.parquet` đặt vào `data/04_weather_risk_forecasting/raw/era5_land/`.

### 5. Tầng 5 — Đồng bộ Hợp nhất (`data/05_multimodal_fusion/`)
- Không cần tải tay ngoài; chạy pipeline đồng bộ từ 4 nhánh trên qua `ml_pipeline/sync/temporal_aligner.py` để sinh `smoke_10m.parquet` và `thermal_10m.parquet` vào `data/05_multimodal_fusion/synced/`.
