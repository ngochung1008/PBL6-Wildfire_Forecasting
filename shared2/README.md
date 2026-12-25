# Dữ liệu, mã nguồn và mô hình tốt nhất (X5s) — dự báo cháy rừng Việt Nam, lưới 0,1°

*Cập nhật: 2026-12-25 · khoảng 10 GB · 211 file*

Thư mục này gồm 3 phần:
- **Dữ liệu** đã dùng khi huấn luyện mô hình tốt nhất X5s (bản triển khai, fold F5);
- **Chính mô hình X5s**;
- **Mã nguồn** cần để chạy, huấn luyện lại hoặc chỉnh sửa X5s.

Không có file nào khác, và không cần repo gốc.

X5s gồm **3 họ mô hình**:
- 6 LightGBM, 9 mạng CNN: giữ nguyên từ E9, mô hình tốt nhất trước đây;
- 3 mạng đồ thị (GNN) dùng gió: phần thêm vào.

Ba họ được trộn bằng hồi quy logistic, học trên năm tune. Kiến trúc chi tiết ở mục 3; cách huấn luyện lại và chỉnh sửa ở mục 4.

**Đã kiểm chứng:**
- **Tensor huấn luyện mạng** trùng từng byte với bản trên volume Modal đã dùng để huấn luyện 3 GNN của bản F5 (md5 khớp 9/9 file). 9 CNN của E9 cũng học từ chính các tensor này.
- **Chạy được độc lập:** đã dựng một thư mục làm việc mới chỉ từ `code/`, `data/` và `models/` của thư mục này (làm theo mục 1), rồi chạy thử:
  - **Dự báo X5s** trùng tuyệt đối với khi chạy từ repo (so 2 ngày, sai lệch 0). Mọi file dữ liệu được đọc đều nằm trong thư mục này.
  - **Huấn luyện lại 1 LightGBM bản F5** (`A_new+cond_24h`, CPU, 4 phút) ra **đúng từng byte** như bản gốc: cùng 455 cây, sai lệch dự đoán 0.
  - **Đóng gói lại** (script `39_…` rồi `50_…`) từ kết quả huấn luyện đã lưu ra gói trùng `models/x5s`: 26/27 file trùng md5, `manifest.json` trùng hoàn toàn. File thứ 27 chỉ khác một trường mô tả (`seed: 0`) trong file cấu hình LightGBM.
- **Chạy lại quá khứ bằng mã dự báo (hindcast)**, so với lần chạy F5 đã lưu, cho thứ hạng gần như trùng: Spearman 0,9946 / 0,9931 / 0,9921.
- **Chưa chạy thử từ thư mục này:** huấn luyện 12 mạng trên Modal (tốn tiền GPU; dữ liệu đầu vào đã trùng md5) và script xuất tensor `22_…`.

---

## 1. Nội dung và cách dùng

```
shared2/
├── README.md
├── code/                                    381 KB   mã nguồn (cùng cấu trúc thư mục với repo gốc)
│   ├── requirements.txt                              thư viện Python cần cài
│   ├── vnfire/                                       17 file: phần thư viện vnfire mà các script dùng (đọc khối đặc trưng, lưới, FWI, chỉ số)
│   └── ml_pipeline/06_grid010/                       13 script (vai trò từng file ở mục 4.1)
├── data/                                             cùng cấu trúc với thư mục data/ của repo
│   ├── v5/cube/feat_lu/            5,2 GB   97 file: khối đặc trưng chính [5.823 ngày 2011-01-01 → 2026-12-10 × 2.793 ô] + nhãn LU
│   ├── v5/cube/v4feat_lu/          2,0 GB   33 đặc trưng bổ sung dùng trong mô hình
│   ├── v5/cube/labels_lu/y_lu.npy   16 MB   nhãn LU dạng mảng ngày × ô (script đóng gói dùng để học trộn, hiệu chỉnh, ngưỡng)
│   ├── v5/unet/                    2,7 GB   9 file: tensor huấn luyện mạng (dùng cho cả 9 CNN và 3 GNN)
│   ├── v4/cube/extra/{u13,v13}.npy 125 MB   gió u/v 13h (script huấn luyện LightGBM đọc khi khởi tạo)
│   ├── v4/interim/nwp/error_pools_v3_2024.parquet   5 MB   kho sai số dự báo thời tiết thật
│   ├── v4/static/static_010_from_1km.parquet                đặc trưng tĩnh gộp từ lưới 1 km
│   ├── 01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet   bảng 2.793 ô + tỷ lệ rừng/nhiên liệu
│   ├── 04_weather_risk_forecasting/processed/{static_human_grid_010, _cache_climatology_010_pre2023}.parquet
│   └── 05_multimodal_fusion/g010/   32 MB   đầu vào phụ của script đóng gói (mục 2.3)
│       ├── runs_unet/u1_F5.pt                tham số chuẩn hoá đầu vào mạng của fold F5
│       ├── models_v5u/manifest.json          ngưỡng/hiệu chỉnh của v5U (chỉ để so sánh trong báo cáo đóng gói)
│       └── runs_v4screen_foldF5_lu/A_new+blendU_{24h,48h,72h}.pkl   dự đoán F5 của v5U (chỉ để so sánh)
└── models/x5s/                     99 MB    mô hình tốt nhất (27 file)
    ├── A_new+cond_{24h,48h,72h}.txt/.json   LightGBM "U-cond" (text model + tên đặc trưng, cấu hình)
    ├── A_new+y18_{24h,48h,72h}.txt/.json    LightGBM "U-2018"
    ├── unet{,_s2,_s3}_F5.pt                  CNN "unet", seed 1, 2, 3
    ├── unet_tol{,_s2,_s3}_F5.pt              CNN "unet:tol", seed 1, 2, 3
    ├── m1s{,_s2,_s3}_F5.pt                   CNN "m1s", seed 1, 2, 3
    ├── gnn{,_s2,_s3}_F5.pt                   GNN "gnn", seed 1, 2, 3
    ├── e9_nets.py                            mã định nghĩa 2 kiến trúc CNN, để nạp các file .pt
    ├── x5s_nets.py                           mã định nghĩa GNN và dựng lại đồ thị, để chạy trên CPU
    └── manifest.json                         danh sách 12 mạng, trọng số trộn, hiệu chỉnh isotonic, ngưỡng, thông số tầng B
```

Mỗi file `.pt` gồm trọng số mạng và tham số chuẩn hoá đầu vào của fold F5. 12 mạng dùng chung một bộ chuẩn hoá.

### Dựng thư mục làm việc

Cần Python 3.11 trở lên. Ví dụ đặt thư mục làm việc là `wildfire/`:

```bash
mkdir wildfire && cd wildfire
cp -r <shared2>/code/* .                                         # -> wildfire/vnfire, wildfire/ml_pipeline, wildfire/requirements.txt
cp -r <shared2>/data .                                           # -> wildfire/data/...
cp -r <shared2>/models/x5s data/05_multimodal_fusion/g010/models_x5s
python -m venv env && env/Scripts/activate                     # Linux/macOS: source env/bin/activate
pip install -r requirements.txt
```

Mỗi script tìm dữ liệu ở `<thư mục làm việc>/data/...`, dựa vào vị trí của chính file script. Vì vậy phải giữ đúng cấu trúc thư mục như trên. Đoạn mã Python dưới đây chạy từ thư mục làm việc.

### Dự báo bằng X5s

```python
import sys; sys.path.insert(0, "ml_pipeline/06_grid010")
import x5s_infer as X
m = X.X5S()                                    # nạp 6 LightGBM + 9 CNN + 3 GNN + ngưỡng từ manifest.json
df, info = m.predict("2024-03-15")             # mặc định op="fp_v5"; dùng op="f1" để khớp các bảng ở mục 5
```

- **Đầu ra:** mỗi ô một dòng, gồm các cột `p_lgb`, `p_unet`, `p_gnn`, `p_x5s`, `p_cal` và `alert_A`.
- **Thời tiết 3 ngày tới:** mặc định lấy từ khối dữ liệu (chạy lại quá khứ). Khi vận hành thật, truyền dự báo Open-Meteo qua tham số `fc=`.
- **Thời gian trên CPU:** nạp mô hình khoảng 8 giây; dự báo 1 ngày khoảng 1–2 giây.

---

## 2. Nguồn dữ liệu

**Chú thích:**
- **Có sẵn**: có trong gói `vnfire_grid010_core` / `vnfire_grid010_cube` của nhóm (nhật ký ở `data3/MOVED_TO_REPO.json`).
- **Bổ sung**: tải hoặc dựng thêm trong các đợt v3 → v5U.

### 2.1 `v5/cube/feat_lu/` — khối huấn luyện chính

| Nhóm mảng | Trạng thái | Nguồn |
|---|---|---|
| Thời tiết theo giờ Việt Nam: `t13`, `t07`, `t_max*`, `rh*`, `vpd13*`, `wind13`, `wind_max`, `rain*`, `dry_days`, `days_since_rain5`, `srad`, `swvl1*` | **Có sẵn** | ERA5-Land, Copernicus Climate Data Store (CDS) |
| Chỉ số nguy cơ cháy: `ffmc`, `dmc`, `dc`, `isi`, `bui`, `fwi*`, `nesterov_log`, các dị thường `*_z` | **Có sẵn** | Gói `vnfire` tính từ ERA5-Land (FWI Canada, Nesterov) |
| ENSO: `oni_asof`, `oni_trend3m` | **Có sẵn** | NOAA Climate Prediction Center |
| Hoạt động cháy mọi vệ tinh và MODIS (chỉ làm đặc trưng): `vall_*`, `nb*_vall_*`, `anyf_3d`, `days_since_anyf`, `n_viirs`, `modis_*`, `n_modis` | **Có sẵn** | NASA FIRMS (VIIRS, MODIS C6.1) |
| Khí hậu theo ngày trong năm: `clim/`, `clim_loyo/` (trừ 3 mảng bên dưới) | **Có sẵn** | Tính trên 2012–2023 |
| **Nhãn LU** `y_fire`, `label_valid` | **Bổ sung** (v5) | Dựng lại từ điểm cháy NASA FIRMS VIIRS (có sẵn trong gói): S-NPP 2012-01-20 → 2026-11-02 và NOAA-20 từ 2018-04-01; script `18_g010_build_lu_labels.py` |
| 20 đặc trưng lịch sử cháy tính lại trên LU: `ff_*`, `nb*_ff_*`, `days_since_ff`, `frp_7d_log`, `wild_7d`, `nb1_wild_30d`, `agro_7d`, `nb2_agro_*`, `region_ff_rate_365d`, `label_valid_7d`; và `clim/clim_ff`, `clim_ff_nb1`, `clim_agro_nb2` | **Bổ sung** (v5) | Cùng công thức `vnfire/features/cube.py`; script `18_…` |
| `y_rain`, `dates`, `meta.json` | Có sẵn (`meta.json` được cập nhật) | — |

**Nhãn LU:**
- Một ô-ngày có cháy khi có ít nhất 1 điểm VIIRS thoả các điều kiện: type 0, độ tin cậy nominal/high, lớp **rừng hoặc đất hoang**, không nằm trong bán kính nguồn nhiệt công nghiệp, tính theo ngày giờ Việt Nam.
- Điểm lấy từ **S-NPP ∪ NOAA-20**.
- Lớp phủ tại điểm cháy xác định theo ESA WorldCover 2021 và Hansen GFC treecover2000.
- Tổng cộng **469.180 ô-ngày cháy** trên 5.327 ngày hợp lệ. Nhãn cũ L0 (một vệ tinh, chỉ rừng) có 317.160 ô-ngày.

### 2.2 `v5/cube/v4feat_lu/` — 33 đặc trưng bổ sung (**bổ sung**, v4; script `14_g010_v4_build_features.py`, `G010_LABEL=lu`)

| Nhóm | Đặc trưng | Nguồn |
|---|---|---|
| Lịch sử đợt cháy | `ep_n90`, `ep_n365`, `ep_len_last`, `ep_since_start`, `ep_gap_med`, `ep_ratio`, `ff_ly_pm15`, `ff_2y_pm15` | Từ nhãn LU |
| Khoảng cách tới đám cháy | `dist_ff_1d`, `dist_ff_7d`, `dist_any_3d`, `n_ff_r3_7d` | Nhãn LU + điểm FIRMS (có sẵn) |
| Gió | `u13`, `v13`, `upw_ff_1d`, `upw_ff_3d`, `upcos_ff_7d`, `nb_below_ff_3d` | ERA5-Land 10 m u/v lúc 06 UTC, tải qua CDS (script `12_fetch_era5land_wind_soil.py`); độ cao từ DEM 1 km (có sẵn) |
| Đất sâu | `swvl2`, `swvl3`, `swvl2_chg30`, `swvl3_anom` | ERA5-Land độ ẩm đất tầng 2–3 lúc 00 UTC, tải qua CDS (script `12_…`) |
| Thực vật và nhiệt bề mặt | `ndvi`, `evi`, `ndmi`, `lst`, `ndvi_anom`, `ndmi_anom`, `lst_anom`, `ndvi_chg32`, `ndmi_chg32`, `vi_age`, `lst_age` | MODIS C6.1 MOD13A1 + MYD13A1 (16 ngày), MYD11A2 (LST 8 ngày), tải từ Microsoft Planetary Computer (script `13_fetch_modis_fuel.py`); chỉ dùng ảnh đã công bố trước t0 |

### 2.3 Các file còn lại

| File | Trạng thái | Nguồn / vai trò |
|---|---|---|
| `v5/unet/` (`X_day`, `nwp_truth`, `X_static`, `clim_ff`, `y_lu`, `valid`, `raster.npz`, `pools.npz`, `meta.json`) | **Bổ sung** (v5U) | Đóng gói từ `feat_lu` + `v4feat_lu` + kho sai số bằng script `22_g010_v5_unet_export.py`. Đây chính là đầu vào của `33_g010_arch_zoo_modal.py` (9 CNN) và `48_g010_v8_zoo_modal.py` (3 GNN). GNN dựng đồ thị từ `raster.npz` (vị trí ô) và `X_static` (độ cao, độ che phủ cây, tỷ lệ rừng), còn gió lấy từ kênh `u13`/`v13` của `X_day` |
| `v5/cube/labels_lu/y_lu.npy` | **Bổ sung** (v5) | Nhãn LU dạng [ngày × ô], dựng bằng script `18_…` cùng lúc với `feat_lu`. Script đóng gói `39_…` / `50_…` dùng nó để dựng nhãn 24/48/72h khi học trộn, hiệu chỉnh và ngưỡng |
| `05_multimodal_fusion/g010/runs_unet/u1_F5.pt` | **Bổ sung** (v5U) | U-Net u1 của v5U, bản F5 (cùng code, cùng ngày học với 12 mạng). Script đóng gói chỉ lấy tham số chuẩn hoá đầu vào của nó để ghi vào từng file `.pt` |
| `05_multimodal_fusion/g010/models_v5u/manifest.json`, `runs_v4screen_foldF5_lu/A_new+blendU_*.pkl` | **Bổ sung** (v5U) | Ngưỡng và dự đoán F5 của v5U. Script đóng gói chỉ dùng chúng để in so sánh với v5U, không ảnh hưởng mô hình; nhưng thiếu thì script dừng |
| `v4/cube/extra/{u13,v13}.npy` | **Bổ sung** (v4) | ERA5-Land qua CDS (script `12_…`). Script huấn luyện LightGBM `15_…` nạp hai mảng này khi khởi tạo |
| `v4/interim/nwp/error_pools_v3_2024.parquet` | **Bổ sung** (v3) | Sai số thật của dự báo thời tiết vận hành, theo lead 1–3 ngày, mùa và mức mưa: dự báo đã lưu trữ của **Open-Meteo Previous Runs API** cho 64 ô năm 2024, so với ERA5-Land (scripts `06_fetch_openmeteo_prevruns.py`, `06b_build_error_pools_v3.py`). Dùng để mô phỏng dự báo khi huấn luyện |
| `v4/static/static_010_from_1km.parquet` | **Có sẵn** | Gộp từ lưới 1 km: ESA WorldCover, Hansen GFC, WorldPop 2020, OpenStreetMap, DEM |
| `01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet` | **Có sẵn** | Bảng ô lưới chuẩn; tỷ lệ rừng/nhiên liệu từ mô hình phân đoạn rừng (SegFormer) của dự án |
| `04_weather_risk_forecasting/processed/static_human_grid_010.parquet` | **Có sẵn** | Dân số (WorldPop), mật độ và khoảng cách đường (OSM), giao diện rừng – đường |
| `04_weather_risk_forecasting/processed/_cache_climatology_010_pre2023.parquet` | **Có sẵn** | Độ cao, độ dốc (bị thay bằng DEM 1 km khi có) |

---

## 3. Kiến trúc X5s

### 3.1 Tổng quan

X5s dự báo, cho mỗi ô 0,1° và mỗi ngày t0, xác suất có cháy trong 3 khung: t0+1 (24h), t0+1..2 (48h) và t0+1..3 (72h).

Mô hình có 3 họ chạy song song trên cùng một ngày t0, rồi được trộn ở cuối:

```
dữ liệu ngày t0 = khối đặc trưng (feat_lu + v4feat_lu) + dự báo thời tiết t0+1..3 + khí hậu cháy + đặc trưng tĩnh
  │
  ├─► (1) LightGBM, từng ô, 201–213 đặc trưng:   U-cond, U-2018 → trung bình ───────────► p_L2 ─┐
  │
  ├─► (2) 9 CNN, cả bản đồ = ảnh 141 kênh 148×76:  unet ×3, unet:tol ×3, m1s ×3 → trung bình ─► p_U9 ─┤
  │
  └─► (3) 3 GNN, đồ thị 2.793 ô đất liền + lưới thô, gió 13h trên cạnh → trung bình ─────────► p_G3 ─┤
                                                                                                    ▼
                         trộn:        p_x5s = σ(a·logit p_L2 + b·logit p_U9 + g·logit p_G3 + c)
                                                                                                    ▼
                         hiệu chỉnh:  isotonic → p_cal
                                                                                                    ▼
                         tầng A: p ≥ ngưỡng → ô nóng      tầng B: 40 vùng 3×3/ngày (NMS) trên ô chưa cháy 7 ngày
```

**Mỗi họ đóng góp một cách nhìn khác:**
- **LightGBM:** quan hệ phi tuyến giữa đặc trưng bảng và cháy, tại từng ô.
- **CNN:** bối cảnh không gian trên cả bản đồ.
- **GNN:** truyền thông tin giữa các ô đất liền kề nhau theo hướng gió và địa hình.

**Tham số:**

| Phần | Số lượng | Tham số |
|---|---|---|
| LightGBM | 6 mô hình | 2.994 cây |
| CNN | 9 mạng | 18,6 triệu |
| GNN | 3 mạng | 0,79 triệu |
| Lớp trộn | — | 4 tham số mỗi khung |

### 3.2 Đầu vào

| Đầu vào | Dùng cho | Nội dung |
|---|---|---|
| Đặc trưng bảng của ô tại t0 | LightGBM | 153 đặc trưng gốc của `feat_lu`, 33 đặc trưng v4, 14 / 20 / 26 đặc trưng dự báo thời tiết cho 24h / 48h / 72h, cộng `nsens_plan_win` (số vệ tinh dự kiến; chỉ có ở U-cond) |
| Ảnh 141 kênh, kích thước 148 × 76 (lưới 0,1° có đệm; ô biển = 0) | CNN, GNN | 85 kênh trạng thái ngày t0, 18 kênh dự báo thời tiết t0+1..3 (6 biến × 3 ngày), 3 kênh khí hậu cháy của ngày đích, 32 kênh tĩnh, 2 kênh ngày trong năm (sin, cos), 1 mặt nạ đất liền |
| Gió 13h thô (u, v, m/s) tại t0 | GNN | Lấy từ kênh `u13`, `v13` của `X_day`, chưa chuẩn hoá. Dùng để tính gió dọc theo từng cạnh |
| Mùa (sin, cos của ngày t0+1) | CNN m1s, GNN | Đưa vào khối squeeze-excitation (m1s) và cộng vào trạng thái nút (GNN) |

**Dự báo thời tiết khi học** là dự báo **mô phỏng**: lấy thời tiết ERA5-Land thật của t0+j, cộng sai số rút ngẫu nhiên từ `error_pools_v3_2024`.
- Kho sai số là sai số thật của dự báo vận hành Open-Meteo trên 64 ô năm 2024.
- Sai số được rút theo lead 1–3 ngày, theo mùa khô/mưa và theo mức mưa thật.
- 6 biến được mô phỏng: nhiệt độ cao nhất, độ ẩm thấp nhất, VPD 13h, gió lớn nhất, mưa 24h, bức xạ.

Nhờ vậy mô hình quen với dự báo có sai số như khi vận hành.

### 3.3 LightGBM (2 biến thể × 3 khung = 6 mô hình)

| Thuộc tính | U-cond | U-2018 |
|---|---|---|
| Dữ liệu học | 2012-03 → 2025-12 | 2018-04 → 2025-12 (đủ 2 vệ tinh) |
| Đặc trưng | 201 / 207 / 213 | 200 / 206 / 212 (không có `nsens_plan_win`) |
| Số cây (24h / 48h / 72h) | 455 / 694 / 743 | 344 / 377 / 381 |

**Cấu hình chung:**
- Mục tiêu nhị phân, learning rate 0,05, 63 lá, tối thiểu 2.000 mẫu/lá.
- feature_fraction 0,45, bagging 0,7, L2 = 50, extra-trees.
- Dừng sớm sau 100 vòng không cải thiện trên năm tune (tối đa 3.000 vòng).
- Giữ mọi dòng dương; lấy mẫu 5% số dòng âm, với trọng số 1/0,05 = 20 để bù phần bị bỏ.

p_L2 là trung bình xác suất của U-cond và U-2018.

### 3.4 Ba kiến trúc CNN

**Khung chung:**
- Đầu vào là ảnh [141 × 148 × 76], đầu ra là 3 bản đồ logit (24h / 48h / 72h).
- Mạng đi qua 2 lần pooling: 148×76 → 74×38 → 37×19.
- Chỉ ô đất liền được tính trong loss và khi dự báo.

**`unet`: U-Net 3 tầng (= u1 của v5U), 1,95 triệu tham số**

```
x[141,148,76] ─ DC(141→64) ──────────────────────────────────── cat ─ DC(128→64) ─ Conv1×1(64→3)
                  │ maxpool 2                                    ▲ ConvT 2×2 (128→64)
                  DC(64→128) ─────────────────── cat ─ DC(256→128)
                    │ maxpool 2                   ▲ ConvT 2×2 (256→128)
                    DC(128→256) ─ Dropout2d 0,1 ──┘
DC = [Conv3×3 → BatchNorm → GELU] × 2
```

**`unet:tol`: như `unet`, có thêm 3 đầu ra phụ (1,95 triệu tham số)**
- Đầu phụ học nhãn "có cháy ở bất kỳ ô nào trong khối 3×3", tức nhãn sau max-pool 3×3.
- Loss = loss chính + 0,3 × loss phụ.
- Đầu phụ chỉ dùng khi học. Mục đích là dạy mạng rằng báo lệch 1 ô vẫn có ích.

**`m1s`: ResSE U-Net có SPPF, độ rộng w = 48, 2,30 triệu tham số**

```
stem Conv3×3(141→48)
 ├ e1: ResSE(48) × 2                          148×76
 ├ e2: ResSE(48→96), ResSE(96)                74×38   (sau maxpool 2)
 ├ e3: ResSE(96→192), ResSE(192)              37×19   (sau maxpool 2)
 │     SPPF(192): Conv1×1 → 3 lần max-pool 5×5 nối tiếp (chỉ trên đất liền) → cat → Conv1×1 → cộng dư
 ├ d2: ConvT 2×2 + nối tắt e2 → ResSE(192→96)
 ├ d1: ConvT 2×2 + nối tắt e1 → ResSE(96→48)
 ├ refine: ResSE giãn (dilation) 1, 2, 4
 └ head: GroupNorm → GELU → Conv1×1(48→3)
ResSE(i→o) = GroupNorm → GELU → Conv3×3 → GroupNorm → GELU → Dropout2d 0,05 → Conv3×3 → SE → + nối tắt (Conv1×1 nếu i≠o)
SE = trung bình kênh chỉ trên ô đất liền, nối thêm (sin, cos) mùa → MLP → sigmoid → nhân kênh
```

SPPF lấy từ YOLO/Darknet: 3 lần max-pool 5×5 nối tiếp ở độ phân giải 1/4 mở rộng vùng nhìn thêm ±6 điểm, tức khoảng ±24 ô (≈ ±2,4°), mà tốn rất ít tham số.

### 3.5 GNN (`gnn`, 0,26 triệu tham số)

**Đồ thị:**
- **Đồ thị mịn:** 2.793 nút (ô đất liền). Cạnh có hướng nối mỗi ô với tối đa 8 ô đất liền kề.
- **Lưới thô:** gộp các khối 4×4 ô có đất liền thành nút thô, nối 8 láng giềng giữa các nút thô. Đây là ý tưởng lưới đa tỉ lệ của GraphCast/FireCastNet.

**Đặc trưng cạnh mịn (9):**
- 7 đặc trưng tĩnh:
  - hướng đông và hướng bắc của cạnh (vector đơn vị);
  - độ dài cạnh trừ 1;
  - chênh độ cao (đích − nguồn);
  - |chênh độ che phủ cây|;
  - tỷ lệ rừng ở ô nguồn;
  - cờ ô đích ven biển (có ít hơn 8 láng giềng).
- 2 đặc trưng động: **gió 13h tại ô nguồn chiếu lên hướng cạnh** (u·hướng_đông + v·hướng_bắc, chia 5) và trị tuyệt đối của nó.

**Đặc trưng cạnh thô (5):** hướng, độ dài và gió trung bình khối chiếu lên cạnh.

**Luồng tính toán (d = 96):**

```
nút: 141 kênh của ô ─ MLP(141→96→96) + Linear(mùa sin,cos → 96)
  → 2 lớp GINE trên đồ thị mịn
  → gộp trung bình về nút thô → 2 lớp GINE trên lưới thô → trả về ô (Linear 96→96, cộng vào trạng thái ô)
  → 2 lớp GINE trên đồ thị mịn
  → LayerNorm → Linear(96→3)  = logit 24h / 48h / 72h
GINE: tin nhắn m = GELU(h_nguồn + Linear(đặc trưng cạnh));  agg = trung bình m theo số cạnh vào
      h ← h + MLP_{96→192→96}( LayerNorm((1+ε)·h + agg) ),  ε học được
```

Gió có đóng góp: khi bỏ mọi đầu vào gió khỏi U-Net, AP tune giảm 0,0017 (thử nghiệm X4). GNN đưa gió vào trực tiếp trên cạnh, và là mạng đơn có AP tune cao nhất.

### 3.6 Cách học các mạng (CNN và GNN giống nhau)

- **Mẫu học:** mỗi mẫu là 1 ngày t0 trên cả bản đồ; batch gồm 8 ngày.
- **Loss:**
  - BCE trên 3 khung, chỉ tính ở ô đất liền và ngày có nhãn hợp lệ;
  - nhãn khung k = có cháy trong t0+1..t0+k (nhãn LU);
  - `unet:tol` cộng thêm 0,3 × BCE trên nhãn 3×3.
- **Tối ưu:**
  - AdamW, learning rate 1e-3, weight decay 1e-4;
  - OneCycle (10% khởi động);
  - huấn luyện fp16 trên GPU T4;
  - cắt gradient ở 5 cho mọi mạng trừ `unet` (để tái tạo đúng u1).
- **Dừng sớm:** tối đa 30 epoch; dừng nếu AP trung bình 3 khung trên năm tune không tăng trong 6 epoch; giữ trọng số tốt nhất.
- **Dự báo thời tiết mô phỏng** được rút lại ở mỗi batch (mục 3.2).
- **Chuẩn hoá đầu vào:** z-score theo kênh, tính trên giai đoạn học. Lưu trong từng file `.pt`; cả 12 mạng dùng chung một bộ.

### 3.7 Trộn, hiệu chỉnh và chính sách cảnh báo

1. **Trộn (stacked):** p_x5s = σ(a·logit p_L2 + b·logit p_U9 + g·logit p_G3 + c). 4 tham số mỗi khung, học bằng hồi quy logistic trên năm tune 2026-01 → 07.

   | Khung | LightGBM (a) | CNN (b) | GNN (g) | Hằng số (c) |
   |---|---|---|---|---|
   | 24h | 0,017 | 0,530 | 0,492 | −0,071 |
   | 48h | 0,048 | 0,495 | 0,473 | −0,183 |
   | 72h | 0,068 | 0,498 | 0,449 | −0,226 |

   CNN và GNN chia gần đôi. Hệ số của LightGBM nhỏ, có lẽ vì mạng đã nhận gần như cùng các đặc trưng đó qua 85 kênh trạng thái ngày.
2. **Hiệu chỉnh:** isotonic học trên năm tune, biến p_x5s thành xác suất thật p_cal.
3. **Tầng A (ô nóng):** báo các ô có xác suất vượt ngưỡng. Có hai ngưỡng:
   - `fp_v5` (mặc định của `predict`): cùng số báo giả với v5 (chỉ LightGBM) trên năm tune;
   - `f1`: ngưỡng tối ưu F1 trên p_cal. Các bảng ở mục 5 dùng ngưỡng này.
4. **Tầng B (vùng cháy mới):**
   - Chỉ xét các ô mà khối 3×3 quanh nó không có cháy trong 7 ngày qua.
   - Chọn 40 vùng 3×3 mỗi ngày theo điểm cao nhất, bằng NMS bán kính 1 ô.
   - Tầng A ưu tiên ô đang cháy, nên tầng B mới là tầng bắt cháy mới.

---

## 4. Huấn luyện lại và chỉnh sửa

### 4.1 Các file mã nguồn

| File (`code/ml_pipeline/06_grid010/`) | Vai trò | Chạy ở |
|---|---|---|
| `15_g010_v4_screen.py` | Huấn luyện LightGBM (mọi fold), ghi dự đoán tune/eval vào `runs_v4screen*` và model vào `runs_*/models/` | CPU |
| `11_g010_fresh_event_coverage.py`, `11b_g010_fresh_coverage_curve.py` | Hàm phụ cho tầng B (sự kiện cháy mới, NMS); script 15 nạp | — |
| `22_g010_v5_unet_export.py` | Xuất 9 tensor `data/v5/unet/` từ khối đặc trưng (chỉ cần khi đổi đầu vào mạng) | CPU |
| `33_g010_arch_zoo_modal.py` | Huấn luyện 9 CNN (và các kiến trúc đã thử ở v7), ghi `runs_v7/` | Modal T4 |
| `48_g010_v8_zoo_modal.py` | Huấn luyện 3 GNN (và các kiến trúc đã thử ở v8), ghi `runs_v8/` | Modal T4 |
| `39_g010_e9_package.py` | Trộn E9 (LightGBM + 9 CNN), đóng gói `models_e9/`: bước trung gian, script 50 lấy 6 LightGBM + 9 CNN từ đây | CPU |
| `50_g010_x5s_package.py` | Trộn X5s, hiệu chỉnh, ngưỡng, đóng gói `models_x5s/`; in PR-AUC trên năm đánh giá của fold A/B | CPU |
| `v5u_infer.py`, `e9_infer.py`, `x5s_infer.py` | Dự báo 1 ngày (X5s kế thừa E9, E9 kế thừa v5U) | CPU |
| `e9_nets.py`, `x5s_nets.py` | Định nghĩa CNN và GNN để chạy trên CPU (chép nguyên từ script 33 / 48) | — |

**Các fold có sẵn trong code:**

| Fold | Học | Tune | Đánh giá | Ghi chú |
|---|---|---|---|---|
| A | 2012-03 → 2021 | 2022 | 2023 | |
| B | 2012-03 → 2022 | 2023 | 2024 | |
| T | 2012-03 → 2023 | 2024 | 2025-01 → 2026-12-10 | |
| F5 | 2012-03 → 2025-12 | 2026-01 → 07 | 2026-10-23 → 12-10 | Bản triển khai |

### 4.2 Huấn luyện lại bản F5 (ra lại `models/x5s`)

Chạy từ thư mục làm việc. Trên Git Bash (Windows), đặt `MSYS_NO_PATHCONV=1` trước các lệnh Modal.

```bash
export G010_LABEL=lu V4SCREEN_FOLD=F5 G010_SAVE_MODEL=1
python ml_pipeline/06_grid010/15_g010_v4_screen.py --runs A_new+cond_24h,A_new+cond_48h,A_new+cond_72h,A_new+y18_24h,A_new+y18_48h,A_new+y18_72h
                                                       # 6 LightGBM, CPU, khoảng 4–8 phút/mô hình
modal setup                                            # lần đầu: đăng nhập tài khoản Modal
python -m modal run ml_pipeline/06_grid010/33_g010_arch_zoo_modal.py --runs "unet,unet:s2,unet:s3,unet:tol,unet:tol:s2,unet:tol:s3,m1s,m1s:s2,m1s:s3" --folds F5
                                                       # 9 CNN song song, khoảng 13 phút, khoảng 0,86 USD
python -m modal run ml_pipeline/06_grid010/48_g010_v8_zoo_modal.py --runs "gnn,gnn:s2,gnn:s3" --folds F5
                                                       # 3 GNN song song, khoảng 11–13 phút, khoảng 0,41 USD
python ml_pipeline/06_grid010/39_g010_e9_package.py    # khoảng 1,5 phút
python ml_pipeline/06_grid010/50_g010_x5s_package.py   # khoảng 2 phút -> data/05_multimodal_fusion/g010/models_x5s/
```

- **Upload lên Modal:** lần chạy đầu, script 33 / 48 tự tải 9 tensor (2,7 GB) lên volume Modal `wildfire-g010-data`.
- **LightGBM ra đúng từng byte** như bản gốc (đã kiểm chứng ở đầu README).
- **Mạng trên GPU không tái tạo từng bit**, do cuDNN. AP tune của mỗi mạng có thể lệch khoảng ±0,003 so với bảng ở mục 5; bản gộp 9 + 3 mạng ổn định hơn nhiều.
- **Phiên bản thư viện:** ảnh Modal dùng torch 2.5.1 và numpy < 2.2 (khai báo trong script 33 / 48), độc lập với thư viện trên máy.

### 4.3 Chỉnh sửa và đánh giá

**Muốn biết một thay đổi có tốt hơn không,** hãy huấn luyện trên **fold A và B** rồi so PR-AUC trên năm 2023 và 2024 với X5s gốc. Không chọn mô hình trên Test 2025–26 hay trên bản F5.

```bash
for F in A B; do G010_LABEL=lu V4SCREEN_FOLD=$F python ml_pipeline/06_grid010/15_g010_v4_screen.py --runs A_new+cond_24h,A_new+cond_48h,A_new+cond_72h,A_new+y18_24h,A_new+y18_48h,A_new+y18_72h; done
python -m modal run ml_pipeline/06_grid010/33_g010_arch_zoo_modal.py --runs "<9 CNN như trên>" --folds A,B     # khoảng 1,7 USD
python -m modal run ml_pipeline/06_grid010/48_g010_v8_zoo_modal.py --runs "gnn,gnn:s2,gnn:s3" --folds A,B      # khoảng 0,8 USD
python ml_pipeline/06_grid010/50_g010_x5s_package.py   # in "A 24h weights [...] eval PR ..." cho từng fold và khung
```

**PR-AUC tham chiếu trên năm đánh giá** (nhãn LU, chấm từng ô; script 50 in ra đúng các số này với X5s gốc):

| | 2023 (fold A) 24h / 48h / 72h | 2024 (fold B) 24h / 48h / 72h |
|---|---|---|
| E9 (LightGBM + 9 CNN) | 0,4232 / 0,5216 / 0,5750 | 0,3982 / 0,5045 / 0,5673 |
| **X5s** | **0,4260 / 0,5248 / 0,5778** | **0,4011 / 0,5074 / 0,5695** |

Một seed mạng dao động khoảng ±0,003, nên một thay đổi chỉ đáng tin khi nó tăng ở cả 2 fold, với 3 seed.

**Muốn sửa gì thì sửa ở đâu:**

| Muốn thay đổi | Sửa ở | Ghi chú |
|---|---|---|
| Kiến trúc GNN, đặc trưng cạnh | `48_…`: lớp `GNN` / `GINE`, hàm `grid_edges`; rồi chép thay đổi sang `x5s_nets.py` để chạy trên CPU | Đặt tên kiến trúc mới (ví dụ `gnn2`) để không ghi đè kết quả cũ |
| Kiến trúc CNN, loss, số epoch, learning rate | `33_…` (CNN) hoặc `48_…` (GNN), hàm `train_run`; CNN mới cần thêm vào `e9_nets.py` | Script 48 chứa bản sao của mọi kiến trúc trong 33, nên cũng có thể thử CNN mới ở 48 |
| Cách trộn 3 họ | `50_…`: phần `LogisticRegression` trên cột logit | Đã thử trộn bằng LightGBM / nhiều tầng: không hơn |
| Siêu tham số, đặc trưng LightGBM | `15_…`: `CORE_CONFIGS["regularised"]`, danh sách nhóm đặc trưng | Đặc trưng mới cần được tính sẵn trong `feat_lu` / `v4feat_lu` |
| Kênh đầu vào của mạng | `22_…` rồi chạy lại 33 / 48 | Xem lưu ý dưới |
| Ngưỡng, số vùng tầng B | `50_…` (ngưỡng), `manifest.json` (`tier_b.zones_per_day`) | |

**Lưu ý khi chỉnh sửa:**
- **Script `22_…` ghi đè `data/v5/unet/`.** Nên chép một bản dự phòng trước khi chạy.
- **Script 33 / 48 chỉ tải lại tensor khi kích thước file thay đổi.** Nếu tensor mới có cùng kích thước (đổi giá trị, không đổi số kênh), phải xoá tensor cũ trên volume trước, ví dụ `modal volume rm wildfire-g010-data unet_v5/X_day.npy`. Nếu không, mạng sẽ học trên dữ liệu cũ.
- **Không có trong thư mục này:** dữ liệu thô dùng để dựng lại khối đặc trưng (điểm FIRMS, ERA5-Land thô, MODIS) và các script dựng khối (`12_…`, `13_…`, `14_…`, `18_…`). Vì vậy thêm đặc trưng hoàn toàn mới cần repo gốc (mục 7).

---

## 5. Kết quả

Đánh giá trên **4 năm ngoài mẫu**. Mỗi năm được chấm bằng một mô hình chưa từng thấy năm đó, ngưỡng chọn trên năm trước đó:

| Năm | Fold | Học đến | Tune |
|---|---|---|---|
| 2023 | A | 2021 | 2022 |
| 2024 | B | 2022 | 2023 |
| 2025–26 | T (Test) | 2023 | 2024 |

- Cả 3 fold dùng cùng công thức X5s: 6 LightGBM + 9 CNN + 3 GNN, trộn học trên năm tune.
- Chấm bằng nhãn LU, theo đơn vị **ô 0,1° × ngày**: báo lệch sang ô bên cạnh vẫn tính là sai (trừ mục 5.4).
- Tầng A dùng isotonic + ngưỡng F1.
- **X5s được chọn trên 2023–2024.** Test 2025–26 chỉ để tham khảo: đến nay đã được xem nhiều lần, nên không dùng để chọn mô hình.

### 5.1 Precision / Recall / PR-AUC của X5s (tầng A, ngưỡng F1)

| Giai đoạn | 24h | 48h | 72h |
|---|---|---|---|
| 2023 | 0,374 / 0,518 / 0,4260 | 0,440 / 0,584 / 0,5248 | 0,484 / 0,608 / 0,5778 |
| 2024 | 0,389 / 0,454 / 0,4011 | 0,440 / 0,554 / 0,5074 | 0,491 / 0,586 / 0,5695 |
| 2025 | 0,363 / 0,402 / 0,3475 | 0,422 / 0,479 / 0,4433 | 0,454 / 0,538 / 0,5017 |
| 2026 (đến 10/12) | 0,375 / 0,429 / 0,3743 | 0,434 / 0,516 / 0,4764 | 0,462 / 0,574 / 0,5336 |
| **2025–2026** | **0,369 / 0,416 / 0,3611** | **0,428 / 0,497 / 0,4600** | **0,458 / 0,556 / 0,5176** |
| **Toàn bộ 2023–2026** | **0,376 / 0,455 / 0,3912** | **0,435 / 0,538 / 0,4921** | **0,475 / 0,579 / 0,5495** |

PR-AUC của mô hình ngẫu nhiên chỉ khoảng 0,02–0,04.

### 5.2 So với các mô hình trước: cháy mới và cháy tiếp diễn (gộp 2023–2026, 24h / 48h / 72h)

- **Cháy mới:** ô cháy mà khối 3×3 quanh nó không cháy trong 7 ngày trước t0.
- **Cháy tiếp diễn:** khối 3×3 đã cháy trong 7 ngày qua.
- **zones40:** tỉ lệ sự kiện cháy mới được 40 vùng tầng B/ngày phủ trúng.

| Chỉ số | v3 | v5 | v5U | E9 | **X5s** |
|---|---|---|---|---|---|
| PR-AUC toàn bộ | 0,349 / 0,449 / 0,507 | 0,362 / 0,463 / 0,521 | 0,385 / 0,485 / 0,543 | 0,388 / 0,489 / 0,547 | **0,391 / 0,492 / 0,550** |
| PR-AUC cháy mới | 0,085 / 0,168 / 0,233 | 0,093 / 0,178 / 0,244 | 0,109 / 0,201 / 0,270 | 0,112 / 0,207 / 0,277 | **0,114 / 0,209 / 0,279** |
| PR-AUC cháy tiếp diễn | 0,379 / 0,491 / 0,556 | 0,393 / 0,504 / 0,568 | 0,416 / 0,526 / 0,589 | 0,419 / 0,530 / 0,593 | **0,422 / 0,533 / 0,595** |
| zones40 | 0,525 / 0,484 / 0,451 | 0,532 / 0,493 / 0,459 | 0,554 / 0,508 / 0,472 | 0,558 / 0,515 / 0,476 | **0,562 / 0,516 / 0,478** |

Giải thích các mô hình:
- **v3:** mô hình cũ, chỉ LightGBM, học trên nhãn L0.
- **v5:** 2 LightGBM, học trên nhãn LU.
- **v5U:** v5 + 1 U-Net.
- **E9:** v5 + 9 CNN.

Cháy mới chiếm 12% / 15% / 17% số ô cháy (24h / 48h / 72h).

So với v3, X5s tăng PR-AUC:

| Khung | Cháy mới | Cháy tiếp diễn |
|---|---|---|
| 24h | +34% | +11% |
| 48h | +25% | +9% |
| 72h | +20% | +7% |

### 5.3 X5s so với E9 (Δ PR-AUC, khoảng tin cậy 95%, bootstrap theo ngày 200 lần)

| Giai đoạn | Khung | Toàn bộ | Cháy mới | Cháy tiếp diễn |
|---|---|---:|---:|---:|
| 2023 | 24h | +0,0028 [0,0018; 0,0039] | +0,0025 [0,0005; 0,0047] | +0,0030 [0,0019; 0,0041] |
| 2023 | 48h | +0,0032 [0,0020; 0,0044] | +0,0047 [0,0021; 0,0076] | +0,0032 [0,0020; 0,0044] |
| 2023 | 72h | +0,0028 [0,0017; 0,0037] | +0,0037 [0,0009; 0,0061] | +0,0028 [0,0017; 0,0038] |
| 2024 | 24h | +0,0029 [0,0020; 0,0038] | −0,0003 [−0,0020; 0,0010] | +0,0032 [0,0022; 0,0042] |
| 2024 | 48h | +0,0029 [0,0021; 0,0037] | −0,0003 [−0,0023; 0,0014] | +0,0032 [0,0024; 0,0040] |
| 2024 | 72h | +0,0022 [0,0016; 0,0028] | −0,0007 [−0,0025; 0,0011] | +0,0025 [0,0018; 0,0032] |
| 2025–26 | 24h | +0,0026 [0,0020; 0,0032] | +0,0022 [0,0007; 0,0035] | +0,0027 [0,0020; 0,0034] |
| 2025–26 | 48h | +0,0020 [0,0013; 0,0026] | +0,0023 [0,0007; 0,0043] | +0,0019 [0,0012; 0,0026] |
| 2025–26 | 72h | +0,0014 [0,0009; 0,0020] | +0,0025 [0,0008; 0,0042] | +0,0012 [0,0007; 0,0018] |
| **Gộp 2023–26** | 24h | **+0,0030 [0,0024; 0,0037]** | **+0,0017 [0,0008; 0,0027]** | **+0,0032 [0,0026; 0,0039]** |
| **Gộp 2023–26** | 48h | **+0,0028 [0,0023; 0,0035]** | **+0,0024 [0,0011; 0,0039]** | **+0,0029 [0,0023; 0,0036]** |
| **Gộp 2023–26** | 72h | **+0,0021 [0,0016; 0,0026]** | **+0,0020 [0,0008; 0,0032]** | **+0,0022 [0,0017; 0,0026]** |

- **Toàn bộ và cháy tiếp diễn:** X5s hơn E9 ở 12/12 trường hợp, mọi khoảng tin cậy > 0.
- **Cháy mới:** X5s hơn E9 ở 2023, 2025–26 và khi gộp. Năm 2024 thì ngang (chênh trong khoảng nhiễu).
- **zones40:** X5s ≥ E9 ở 11/12 trường hợp. Trường hợp duy nhất thấp hơn là 2024 72h (−0,0015, trong khoảng nhiễu).
- Số liệu của bảng 5.2 và 5.3 lấy từ script `56_…`. Ở script này, giai đoạn 2025–26 gồm cả ngày t0 = 31/12/2024, nên E9 24h ra 0,3582 thay vì 0,3585 như ở script `40_…`.

### 5.4 Chấm theo ô 3×3 (Test 2025–26, PR-AUC 24h / 48h / 72h)

Một cảnh báo được tính là đúng nếu có cháy trong khối 3×3 quanh nó (≈ ±11 km). Một ô cháy được tính là bắt được nếu có cảnh báo trong khối 3×3 quanh nó.

| | Từng ô | 3×3 |
|---|---|---|
| E9 | 0,3585 / 0,4580 / 0,5162 | 0,6115 / 0,7137 / 0,7656 |
| **X5s** | **0,3611 / 0,4600 / 0,5176** | **0,6149 / 0,7165 / 0,7679** |

- Khi chấm 3×3, X5s hơn E9 nhiều hơn: +0,0034 / +0,0028 / +0,0024.
- Precision 3×3 của tầng A trên Test đạt 0,82–0,91, tức là phần lớn "báo giả" khi chấm từng ô thực ra là cháy ở ô bên cạnh.

### 5.5 Bản F5 (học đến 2025-12)

PR-AUC 24h / 48h / 72h:

| | Năm tune 2026-01 → 07 | Sau đợt mất dữ liệu 2026-10-23 → 12-10 (chỉ tham khảo, mùa ít cháy, 49 ngày) | Trên chính giai đoạn học 2012-03 → 2025-12 (in-sample, 1/2 số ngày) |
|---|---|---|---|
| **X5s** | **0,3847 / 0,4939 / 0,5549** | 0,2599 / 0,3351 / 0,3669 | 0,4295 / 0,5339 / 0,5898 |
| E9 | 0,3830 / 0,4923 / 0,5535 | **0,2600 / 0,3357 / 0,3672** | 0,4289 / 0,5345 / 0,5909 |
| v5U | 0,3786 / 0,4882 / 0,5490 | 0,2585 / 0,3333 / 0,3631 | — |

- **Sau đợt mất dữ liệu, X5s và E9 hoà:** −0,0001 [−0,0033; 0,0032], −0,0006 [−0,0039; 0,0031], −0,0003 [−0,0027; 0,0024].
  - Từ 03/11/2026 nhãn chỉ còn 1 vệ tinh. Ở giai đoạn này GNN đứng riêng kém CNN khoảng 0,005–0,008.
- **Trên giai đoạn học, X5s ≈ E9.** Phần lợi của X5s nằm ở khả năng tổng quát ngoài mẫu, không phải ở chỗ khớp dữ liệu học tốt hơn.
- Số lấy từ `models/x5s/manifest.json` và `g010_x5s_train_test_eval.json`.

Số liệu chi tiết (trong repo gốc, không kèm ở đây):
- `data/05_multimodal_fusion/g010/g010_model_review.json` (script `56_g010_model_review.py`);
- `g010_x5s_train_test_eval.json` (script `51_…`);
- `g010_x5_rules_eval.json` (script `53_…`);
- `g010_test_2025_26_eval.json` (script `40_…`).

---

## 6. Hạn chế

1. **Lợi ích so với E9 nhỏ:** PR-AUC +0,001 → +0,003, nhưng cùng chiều ở mọi năm. Phần tăng lớn của dự án nằm ở các bước trước: dự báo thời tiết (v2), nhãn LU (v5) và thêm CNN (v5U). Cái giá phải trả: 12 mạng thay vì 9; huấn luyện lại tốn khoảng 1,3 USD mỗi lần trên Modal.
2. **Cháy mới năm 2024 không tăng** so với E9 (−0,0003 → −0,0007, trong khoảng nhiễu).
3. **GNN yếu hơn khi nhãn chỉ còn 1 vệ tinh** (sau 02/11/2026, xem mục 5.5). Cần theo dõi khi chạy song song năm 2027.
4. **Dữ liệu thời tiết chỉ đến 2026-12-10.** Khối ERA5-Land gốc `data/v4/cube/base` dùng để nối dài không có trong gói, nên chưa phát được bản tin sau 10/12.
5. **S-NPP ngừng từ 2026-11-02.** Từ đó nhãn chỉ còn NOAA-20 (1 vệ tinh), trong khi mô hình học với 2 vệ tinh. Các đặc trưng lịch sử cháy khi vận hành sẽ thấp hơn thực tế.
6. **Thiếu nhãn 53 ngày** (2026-07-30 → 09-23) do kho lưu trữ FIRMS bị hổng. Bản F5 không bị ảnh hưởng vì học và tune đều kết thúc trước 2026-07.
7. **Trần của nhãn:** hai vệ tinh chỉ ghi được khoảng 0,49–0,62 số ô-ngày cháy thật (ước lượng Lincoln–Petersen), riêng cháy mới khoảng 0,31. Vì vậy PR-AUC chấm từng ô khó vượt ~0,6, dù mô hình tốt đến đâu.
8. **Đồng bằng sông Cửu Long và đất trồng trọt:** nhãn chỉ tính rừng và đất hoang, nên mô hình ít cảnh báo đốt đồng. Kiểm tra độc lập bằng Global Fire Atlas (GFA) chưa chạy lại cho X5s; với E9, độ phủ GFA thấp hơn v5U 0 → 2 điểm.
9. **Recall cháy mới của riêng tầng A thấp** (≈ 0,08 ở 24h), vì tầng A ưu tiên ô đang cháy. Khi vận hành phải dùng **cả hai tầng**: tầng B phủ được 56% sự kiện cháy mới ở 24h.
10. **Dự báo thời tiết khi huấn luyện là mô phỏng** (ERA5 cộng sai số thật đo trên 64 ô). Khi vận hành dùng Open-Meteo thật; API miễn phí của Open-Meteo chỉ cho mục đích phi thương mại.
11. **Ngưỡng chọn trên năm trước** có thể làm lệch khối lượng cảnh báo ±5–10% ở năm sau.

---

## 7. Gợi ý

1. **Phương án dự phòng X5f**, gói trong repo gốc tại `data/05_multimodal_fusion/g010/models_x5f/`.
   - X5f dùng cùng 18 thành phần nhưng trộn đơn giản hơn: p = σ(a·logit(LightGBM) + b·logit(0,75·p_U9 + 0,25·p_G3) + c).
   - X5f kém X5s rất ít (Test −0,0002 → −0,0011) và không bao giờ thấp hơn E9. Nó ít phụ thuộc GNN hơn.
   - Nên chuyển sang X5f nếu khi chạy song song GNN tụt với nhãn ít vệ tinh. Cách dùng: `X.X5F()`.
2. **Dùng NOAA-21 thay S-NPP từ 2026-11-03 (kế hoạch, chưa áp dụng cho mô hình này).** NOAA-21 mang cùng cảm biến VIIRS và có trên API FIRMS (`VIIRS_NOAA21_NRT`, `VIIRS_NOAA21_SP`).
   - Khi có đủ cả 3 vệ tinh, độ nhạy của chúng ngang nhau. Nhãn NOAA-20 ∪ NOAA-21 chỉ chênh −1,1% so với S-NPP ∪ NOAA-20, nên giữ được đúng 2 vệ tinh như lúc huấn luyện.
   - Không nên huấn luyện trên nhãn 3 vệ tinh, vì nhãn này chỉ có từ 2023-03.
   - Dữ liệu NOAA-21 đã tải được cất riêng trong repo gốc: `data/v4/interim/firms_nrt_points_with_noaa21.parquet`.
3. **Huấn luyện lại bản F5 với 53 ngày đã vá.** Phần vá bằng dữ liệu chuẩn FIRMS (SP) đã dựng sẵn trong repo gốc, ở `data/v5/cube/feat_lu_gap/` và `labels_lu_gap/` (script `18_…` với `G010_GAP_PATCH=1`).
4. **Nối dài dữ liệu thời tiết để chạy hằng ngày**, chọn một trong ba cách: xin lại khối `data/v4/cube/base`, tải lại ERA5-Land từ CDS, hoặc chỉ nối phần đuôi từ 2026-12-11. MODIS, độ ẩm đất và gió cũng cần cập nhật hằng ngày. Luồng chạy hằng ngày `ml_pipeline/06_grid010/28_g010_v5u_daily.py` đang gọi v5U; muốn chạy X5s thì đổi sang `x5s_infer.X5S`.
5. **Chạy song song (shadow mode) từ 2027-01-01** để có một năm đánh giá sạch. Theo dõi hằng tháng:
   - số cảnh báo/ngày, precision, độ phủ cháy mới của tầng B;
   - độ phủ GFA không tính đất trồng, riêng ĐBSCL;
   - chênh lệch giữa p_gnn và p_unet.
6. **Thêm tầng C: triển vọng 1–2 tuần theo tỉnh**, phục vụ lập kế hoạch nhân lực.
   - Thử nghiệm dự báo theo khối 8 ngày cho thấy LightGBM hơn khí hậu học +0,034 → +0,039 PR-AUC ở tầm 1–8 ngày và +0,015 → +0,021 ở 9–16 ngày.
   - Sau khoảng 1 tháng thì gần bằng khí hậu học; ENSO hầu như không giúp (báo cáo `reports/GRID010_V8_LONGRANGE_REPORT.md`).
7. **Có thể thử thêm M2b** (U-Net + transformer theo thời gian 30 ngày của từng ô). Đây là CNN đơn có AP tune cao nhất khi sàng lọc (0,504; GNN 0,506), nhưng chậm gấp 10 lần (khoảng 58 phút và 0,7 USD mỗi lần).
8. **Không cần thử lại** (đã thử, không có lợi):
   - bỏ nhóm MODIS thực vật/LST và 15 đặc trưng không đóng góp: ngang trên LightGBM; bỏ ENSO làm U-Net giảm 0,004;
   - thêm đặc trưng mây MODIS và diện tích đã cháy MCD64A1: ngang trên LightGBM, giảm trên U-Net;
   - bỏ qua ô mây khi tính loss: giảm;
   - các kiến trúc M1 (ASPP), M1c (CBAM), M3 (ConvNeXt + transformer), M4 (tích chập biến dạng theo gió), M5 (SegFormer): không hơn u1;
   - M2c (bộ mã hoá thời gian dạng SSM): chậm, không hơn u1;
   - attention theo gió WCAB: cổng tự tắt (≈ 0);
   - U-Net học thêm nhiệm vụ phụ (multi-task): không hơn u1;
   - trộn bằng LightGBM hoặc nhiều tầng hồi quy thay cho hồi quy logistic 4 tham số: không hơn.
9. **Dữ liệu và mã không kèm ở đây nhưng có trong repo gốc**, khi cần:
   - các nhãn đánh giá khác trong `data/v5/cube/labels_lu/` (L0, L3, GFA, sự kiện báo chí);
   - script dựng khối đặc trưng và nhãn (`12_…`, `13_…`, `14_…`, `18_…`), script đánh giá (`38_…`, `40_…`, `49_…`, `56_…`), phương án dự phòng X5f (`52_…`);
   - nguồn thô để dựng lại đặc trưng: `data/v4/interim/firms_points.parquet`, `modis/`, `data/v4/raw/era5_land_*`, GFA `SHP_ignitions.zip`;
   - kết quả từng lần chạy, dùng để trộn và chọn ngưỡng: `data/05_multimodal_fusion/g010/runs_*` (9 CNN ở `runs_v7/`, 3 GNN ở `runs_v8/`);
   - gói E9 cũ `data/05_multimodal_fusion/g010/models_e9/` (khi huấn luyện lại, script `39_…` tự dựng lại);
   - báo cáo chi tiết:
     - `reports/GRID010_MODEL_REVIEW_REPORT.md` (tổng kết các mô hình, cháy mới / cháy tiếp diễn);
     - `reports/GRID010_V8_X1_X5_REPORT.md` (GNN, X5s, X5f, chấm 3×3);
     - `reports/GRID010_V7_SCREENING_REPORT.md`;
     - `reports/GRID010_TEST_2025_26_REPORT.md`.

---

## 8. Ghi nguồn khi dùng lại

| Nguồn | Ghi nguồn |
|---|---|
| Thời tiết | ERA5-Land, Copernicus Climate Change Service (C3S) / CDS |
| Điểm cháy | NASA FIRMS (VIIRS S-NPP / NOAA-20 375 m, MODIS C6.1) |
| MODIS thực vật / LST | NASA LP DAAC (MOD13A1, MYD13A1, MYD11A2), truy cập qua Microsoft Planetary Computer |
| Lớp phủ | ESA WorldCover 2021; Hansen et al. Global Forest Change |
| Dân số / đường | WorldPop 2020; © OpenStreetMap contributors (ODbL) |
| Dự báo thời tiết | Open-Meteo (Previous Runs API) |
| ENSO | NOAA CPC (ONI) |
| Kiểm tra độc lập | Global Fire Atlas (Andela et al., 2019) |
