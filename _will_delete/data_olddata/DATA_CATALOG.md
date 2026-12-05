# Sổ Cái Quản Trị Dữ Liệu Toàn Dự Án (`data/DATA_CATALOG.md`)

Tài liệu kiểm toán, phân loại và theo dõi nguồn gốc toàn bộ kho dữ liệu **PyroSentinel VN** (cập nhật: `2026-11-22`).

---

## 1. Bảng Thống Kê & Phân Loại Toàn Bộ Kho Dữ Liệu (`data/`)

### 01. Miền Phân Mảnh Rừng (`data/01_forest_segmentation/`)
| Đường dẫn | Dung lượng | Số file / dòng | Nguồn gốc | Trạng thái | Mô hình tiêu thụ |
|---|---:|---:|---|---|---|
| `raw/worldcover_10m/` | 1,026.56 MB | 17 GeoTIFF | Tự cào AWS ESA WorldCover 2021 v200 (10m) | `ACTIVE_PRODUCTION` | Model 1, `clean_forest_fire_labels`, Model 4 |
| `raw/hansen_gfc_2000_2025/` | 1,840.39 MB | 9 GeoTIFF | Tự cào Google Hansen GFC-2024-v1.12 (30m) | `ACTIVE_PRODUCTION` | Model 1, `clean_forest_fire_labels`, `04_vegetation_topography` |
| `raw/deepglobe_landcover/` | 2,820.90 MB | 1,951 files | Benchmark học thuật cũ (DeepGlobe) | `TRAINING_BENCHMARK` | Model 1 (`U-Net` / `DeepLabV3+` pretrain/eval) |
| `raw/EuroSAT_RGB/` | 87.59 MB | 27,000 files | Benchmark học thuật cũ (EuroSAT Sentinel-2) | `TRAINING_BENCHMARK` | Model 1 (phân loại lớp phủ Forest vs Crop/Urban) |
| `processed/forest_mask_grid.parquet` | 0.01 MB | 460 dòng | Tiền tính từ Model 1 & WorldCover | `PROCESSED_READY` | Meta-Fusion (Forest Veto) & FastAPI Backend |
| `processed/sentinel2_worldcover_manifest.parquet` | 0.02 MB | 90 dòng | Tự cào Earth Search STAC (5 vùng VN) | `PROCESSED_READY` | Model 1 (`train_forest_seg.py`) |

### 02. Miền Nhận Diện Khói (`data/02_smoke_detection/`)
| Đường dẫn | Dung lượng | Số file / dòng | Nguồn gốc | Trạng thái | Mô hình tiêu thụ |
|---|---:|---:|---|---|---|
| `raw/himawari_rgb/` | 1.78 MB | 2 files | Tự cào AWS `noaa-himawari9` (mẫu S0410/S0510) | `ACTIVE_PRODUCTION` | Model 2 (`smoke_detector.py`) |
| `raw/fasdd/` | 0.00 MB | 1 file (`data.yaml`) | Benchmark học thuật (FASDD YOLO) | `TRAINING_BENCHMARK` | Model 2A (`YOLOv8n`) |
| `raw/figlib/` | 0.01 MB | 1 file (manifest) | Benchmark học thuật (HPWREN FIgLib) | `TRAINING_BENCHMARK` | Model 2B (`ConvNeXt-Tiny`) |

### 03. Miền Dị Nhiệt & Điểm Cháy (`data/03_thermal_fire_detection/`)
| Đường dẫn | Dung lượng | Số file / dòng | Nguồn gốc | Trạng thái | Mô hình tiêu thụ |
|---|---:|---:|---|---|---|
| `raw/modis_2000_2026/` | 245.61 MB | 29 files (2,094,498 dòng) | Tự cào NASA FIRMS API (`MODIS_SP` + `NRT`) | `ACTIVE_PRODUCTION` | `clean_forest_fire_labels_2000_2026.py` |
| `raw/viirs_2012_2026/` | 1,196.35 MB | 17 files (8,796,016 dòng) | Tự cào NASA FIRMS API (`VIIRS_SNPP/NOAA20`) | `ACTIVE_PRODUCTION` | `clean_forest_fire_labels_2000_2026.py` |
| `raw/ir_patches/` & `raw/viirs/` | 1.36 MB | 2 files | Tự cào Himawari-9 B07/B13 & VIIRS NRT mẫu | `ACTIVE_PRODUCTION` | Model 3 (`crawl_thermal_worker.py`) |
| `raw/gfa/` | 812.45 MB | 1 file (`SHP_ignitions.zip`) | Benchmark lịch sử Global Fire Atlas | `UNUSED_LEGACY` | Đối chiếu học thuật cũ |
| `raw/modis_fire/` | 11.84 MB | 2,628 files | Dữ liệu MODIS cũ 2021–2025 | `UNUSED_LEGACY` | Đã thay thế bởi `modis_2000_2026/` |
| `processed/clean_forest_fires_vn_2000_2026.parquet` | 85.66 MB | **4,505,642 dòng** | Kết quả lọc chéo 4 tầng (2000–2026) | `PROCESSED_READY` | `05_spatial_context`, `build_vietnam_features_2000_2026` |

### 04. Miền Khí Tượng & Dự Báo Rủi Ro (`data/04_weather_risk_forecasting/`)
| Đường dẫn | Dung lượng | Số file / dòng | Nguồn gốc | Trạng thái | Mô hình tiêu thụ |
|---|---:|---:|---|---|---|
| `raw/era5_land_2000_2026/` | ~2,621 MB | 27 file hợp lệ (0 ngày khuyết) | Tự cào Copernicus CDS ERA5-Land `0.1°` | `ACTIVE_PRODUCTION` | `build_vietnam_features_2000_2026.py` |
| `raw/admin/` (`gadm41_VNM_1.json.zip`) | 0.22 MB | 1 file | Ranh giới hành chính GADM v4.1 Việt Nam | `ACTIVE_PRODUCTION` | `era5_grid_loader.py` (lọc đất liền + đệm 20km) |
| `raw/gfs_cells/` | 57.09 MB | 1,826 files | Dữ liệu GFS `0.25°` giai đoạn 2021–2025 | `UNUSED_LEGACY` | Pipeline `0.25°` cũ (giữ tương thích) |
| `raw/modis_ndvi/`, `raw/human/`, `raw/climate/` | 890.17 MB | 1,133 files | NDVI 16d, WorldPop/OSM, ONI cũ | `UNUSED_LEGACY` | Pipeline `0.25°` cũ |
| `processed/vietnam_wildfire_features_2000_2026.parquet` | 1,916.18 MB | **23,174,675 dòng** | Đầu ra 5 module Feature Engineering `0.1°` | `PROCESSED_READY` | **Model 4 (`LightGBM` + `CatBoost`)** & Model 3 |

### 05. Miền Hợp Nhất & Tham Chiếu Serving (`data/05_multimodal_fusion/` & `data/processed/`)
| Đường dẫn | Dung lượng | Số file / dòng | Nguồn gốc | Trạng thái | Mô hình tiêu thụ |
|---|---:|---:|---|---|---|
| `05_multimodal_fusion/synced/smoke_10m.parquet` | 0.01 MB | 2,760 dòng | Đồng bộ 10 phút slot UTC | `PROCESSED_READY` | Meta-Fusion (`evaluate_multimodal.py`) |
| `05_multimodal_fusion/synced/thermal_10m.parquet` | 0.02 MB | 460 dòng | Đồng bộ 10 phút slot UTC | `PROCESSED_READY` | Meta-Fusion (`evaluate_multimodal.py`) |
| `data/processed/dataset.parquet` & `vietnam_grid_025_forest.geojson` | ~36 MB | 460 ô `0.25°` | Tập phục vụ FastAPI Backend hiện tại | `ACTIVE_PRODUCTION` | `services/api/` (FastAPI live serving) |

> [!NOTE]
> **Trạng thái ERA5-Land 2000–2026:**
> Toàn bộ 27 file (`era5_land_vn_2000.nc` → `era5_land_vn_2026.nc`, bao gồm `era5_land_vn_2019.nc` dung lượng 99.9 MB vừa tải bù) đã được giải nén và hợp nhất thành công bằng **100% dữ liệu gốc ERA5-Land 2000–2026** (`9,817` ngày liên tục từ `2000-01-01` → `2026-11-16`, `era5_missing_raw_days = 0`, `era5_missing_years = []`).

---

## 2. Sơ Đồ Dọn Dẹp Rác Đã Thực Hiện
Đã kiểm tra và xóa bỏ các thư mục trùng lặp / không thuộc bài toán cháy rừng để tiết kiệm **~4.09 GB (`4,191.20 MB`)**:
- `data/01_forest_segmentation/raw/hansen/` (`6 files`, `1,766.59 MB`): Trùng lặp thiếu lớp `gain` so với `hansen_gfc_2000_2025/`.
- `data/01_forest_segmentation/raw/LEVIR CD/` (`1,911 files`, `2,357.90 MB`): Bộ ảnh phát hiện thay đổi nhà ở đô thị, không liên quan cháy rừng.
- `data/raw/PBL6_data_goi_nhe.zip` (`1 file`, `66.71 MB`): Gói nén dữ liệu cũ dư thừa.

---

## 3. Sơ Đồ Luồng Dữ Liệu End-to-End (Data Lineage Diagram)

```mermaid
flowchart LR
    subgraph RAW["1. Nguồn Dữ liệu Thô (raw/)"]
        R1["ESA WorldCover 10m + Hansen GFC 2000-2024<br/>+ DeepGlobe / EuroSAT"]
        R2["Himawari-9 RGB + FASDD + FIgLib"]
        R3["NASA FIRMS MODIS (2000-2026)<br/>+ VIIRS 375m (2012-2026) + Himawari IR"]
        R4["ERA5-Land 0.1° (2000-2026)<br/>+ GADM VNM + Open-Meteo Live"]
    end

    subgraph PIPE["2. Tiền xử lý & Feature Engineering (ml_pipeline/)"]
        P1["01_ingestion/crawl_forest_layers_vn.py<br/>+ model_unet.py"]
        P2["03_models/02_smoke_recognition/<br/>crawl_smoke_datasets.py"]
        P3["sync/clean_forest_fire_labels_2000_2026.py<br/>(4 tầng lọc chéo 10.89M -> 4.51M)"]
        P4["02_features/01..05_*.py<br/>+ build_vietnam_features_2000_2026.py"]
    end

    subgraph PROC["3. Dữ liệu Đã Xử Lý (processed/)"]
        D1["forest_mask_grid.parquet<br/>(460 ô / Forest Mask 10m)"]
        D3["clean_forest_fires_vn_2000_2026.parquet<br/>(4,505,642 điểm cháy rừng sạch)"]
        D4["vietnam_wildfire_features_2000_2026.parquet<br/>(23,174,675 dòng, 0% NaN)"]
        D5["05_multimodal_fusion/synced/<br/>smoke_10m & thermal_10m"]
    end

    subgraph MOD["4. Huấn luyện & Suy luận (Models & SaaS API)"]
        M1["Model 1: U-Net + DeepLabV3+"]
        M2["Model 2: YOLOv8 + ConvNeXt"]
        M3["Model 3: Autoencoder + IsoForest"]
        M4["Model 4: LightGBM + CatBoost + Platt"]
        M5["Meta-Fusion + Forest Veto + FastAPI/Workers"]
    end

    R1 --> P1 --> D1 --> M1 --> M5
    R2 --> P2 --> D5 --> M2 --> M5
    R1 --> P3
    R3 --> P3 --> D3 --> P4
    R3 --> M3 --> M5
    R4 --> P4 --> D4 --> M4 --> M5
    D5 --> M5
```
