# Hướng dẫn dữ liệu cho nhóm

Biểu đồ và bản đồ xem trong [`data_exploration.html`](data_exploration.html), mở trực tiếp bằng trình duyệt.

**Trạng thái (06/11/2026):** đủ 12 bộ dữ liệu, NDVI, EVI đã tải đủ 1.129 file. Đã gán nhãn và lọc feature, bảng train là `data/processed/dataset.parquet` (xem [`FEATURE_SELECTION.md`](FEATURE_SELECTION.md)). Chưa chia train/test, chưa train.

## 1. Lấy dữ liệu về máy

Dữ liệu không nằm trong git. Tải từ Google Drive:

**https://drive.google.com/drive/folders/1UyoVcAqHRI8tfifu_k_tHAR-4F9bd_y4?usp=sharing**

Có hai cách, chọn một:

**Cách 1, gói nhẹ, đủ để phân tích (khuyên dùng):** tải `raw/PBL6_data_goi_nhe.zip` (67 MB) rồi giải nén tại thư mục gốc của repo. Trong zip đã có sẵn đường dẫn `data/...`. Gói này không có GADM, nên chạy thêm:

```bash
python -m src.data_ingestion.download_reference --only gadm
```

**Cách 2, tải theo thư mục:** chép thư mục `processed` và các thư mục con của `raw` trên Drive vào đúng `data/processed/` và `data/raw/`. Chỉ lấy thư mục lớn nào thực sự cần, theo bảng dưới.

Sau đó kiểm tra:

```bash
pip install -r requirements.txt
python scripts/check_data.py
```

### Có gì trên Drive

| Thư mục | Dung lượng | Trong gói nhẹ | Dùng khi nào |
|---|---:|---|---|
| `processed/` | 4,5 MB | Có | Các bảng đã gộp, đủ để phân tích |
| `raw/gfs_cells/` | 62 MB | Có | Thời tiết GFS, một file mỗi ngày |
| `raw/modis_fire/` | 19 MB | Có | Điểm cháy theo từng file nguồn, `items.json` |
| `raw/modis_ndvi/` | 15 MB | Có | NDVI theo từng file nguồn (1.129 file) |
| `raw/climate/` | 8 KB | Có | Chỉ số ONI |
| `raw/admin/` | 228 KB | Không | GADM, ranh giới tỉnh |
| `raw/hansen/` | 1,8 GB | Không | Tính lại NDVI, gắn lại độ che phủ cho MODIS |
| `raw/gfa/` | 813 MB | Không | Tính lại `gfa_vietnam_ignitions` |
| `raw/human/` | 879 MB | Không | Tính lại `human_cells` |

Nếu Drive không tải được, Hansen lấy bằng `python -m src.data_ingestion.download_reference --only hansen`, GFA là `SHP_ignitions.zip` ở Zenodo record 17669692, còn dân số và đường là WorldPop `vnm_ppp_2020.tif` và Geofabrik `vietnam-free-shp.zip`.

WorldCover và DEM được đọc trực tiếp từ S3 khi chạy `download_static`, không lưu file gốc.

## 2. NDVI, EVI

Đã tải đủ 1.129 file (Terra và Aqua, 21/09/2020 đến 27/12/2025). Nguồn không có kỳ nào từ 7/2025 đến 11/2025 cho cả hai vệ tinh, và thiếu vài kỳ Terra trong 2022–2024. 35 kỳ có hai phiên bản do NASA xử lý lại; khi dựng feature lấy bản mới nhất.

Tải lại trên máy khác: `python -m src.data_ingestion.download_modis_ndvi --start 2020-10-01 --end 2025-12-31 --workers 8` (cần `data/raw/hansen` và `data/raw/admin`). Máy chủ ở châu Âu nên mỗi luồng chờ lâu; 8 luồng được khoảng 150 file/giờ.

## 3. Lưới và quy ước thời gian

- **Lưới:** 460 ô 0,25 độ (khoảng 27 km), mã `VN_025_<vĩ độ x100>_<kinh độ x100>` là **tâm ô**.
- **Biên giới:** 312 ô gần trọn trong Việt Nam, 148 ô có phần ngoài Việt Nam, 54 ô dưới một nửa. Xem `cell_vietnam_fraction.parquet`.
- **Dự báo:** phát lúc 16:00 giờ Việt Nam ngày `d`, dự báo khoảng 16:00 ngày `d` đến 16:00 ngày `d+1` (GFS run 00 UTC, bước +9h đến +33h).
- **Chống lộ thông tin:** đầu vào chỉ được dùng cái đã có trước 16:00 ngày `d`.
- **Chia tập dự kiến (nhóm chốt sau):** train 2021–2023, validation 2024, test 2025. GFS trên AWS chỉ có từ 01/01/2021 nên không có 2020.
- **Giữ kỷ luật với test:** không phân tích quan hệ giữa đầu vào và cháy trên năm 2025 trước bước đánh giá cuối.

## 4. Các bộ dữ liệu

| # | Bộ dữ liệu | Vai trò | Cho biết gì | Thời gian | Trạng thái |
|---|---|---|---|---|---|
| 1 | GFS 0,25° (NOAA, AWS) | Đầu vào | Thời tiết dự báo | 2021–2025 | Thiếu 02/02/2021, 30/11/2022 |
| 2 | ESA WorldCover 2021 | Đầu vào | Rừng, cỏ, đất canh tác, đô thị, nước | Tĩnh | Đủ |
| 3 | Copernicus DEM GLO-90 | Đầu vào | Độ cao, độ dốc | Tĩnh | Đủ |
| 4 | WorldPop 2020 | Đầu vào | Mật độ dân số | Tĩnh | Đủ |
| 5 | OpenStreetMap | Đầu vào | Mật độ đường | Tĩnh | Đủ |
| 6 | Hansen GFC v1.12 | Đầu vào | Che phủ cây 2000, mất rừng | Tĩnh | Đủ |
| 7 | MODIS MOD13A1, MYD13A1 | Đầu vào | NDVI, EVI | Kỳ 16 ngày | Đủ, nguồn thiếu 7–11/2025 |
| 8 | Chỉ số ONI (NOAA) | Thử nghiệm | El Niño, La Niña | Theo tháng | Đủ |
| 9 | Global Fire Atlas | Nhãn phụ | Điểm bắt đầu đám cháy lớn | 2001 đến 02/2026 | Đủ |
| 10 | MODIS MOD14A1, MYD14A1 | **Nhãn chính** | Điểm cháy 1 km | 12/2020 đến 01/2026 | Thiếu 160 ngày |
| 11 | 33 vụ cháy trên báo | Đối chiếu | Kiểm tra nhãn, không dùng để train | 2019–2026 | 33 vụ |
| 12 | GADM 4.1 | Phụ trợ | Ranh giới tỉnh, lọc trong Việt Nam | Tĩnh | Đủ |

**Không có:** FIRMS và LAADS (không truy cập được khi tải), GFS 2020 (chỉ có ở GDEX, chứng chỉ máy chủ tải file không được tin cậy), ERA5 (có độ trễ nên không dùng được khi chạy thật), CHIRPS (khoảng 16 GB, đã bỏ vì quá nặng; có thể xem xét lại nếu cần mưa quan trắc).

## 5. Các file và cột

**`data/raw/gfs_cells/YYYY-MM-DD.npz`**: run 00 UTC của ngày phát. `cells.json` cho thứ tự 460 ô. Các lead là 9, 18, 24, 30, 33 giờ.

| Khóa | Kích thước | Đơn vị |
|---|---|---|
| `tmp2m` | 5 x 460 | K |
| `rh2m` | 5 x 460 | % |
| `ugrd10m`, `vgrd10m`, `gust` | 5 x 460 | m/s |
| `tcdc` | 2 x 460 (lead 18, 30) | % |
| `dswrf` | 1 x 460 (lead 30) | W/m² |
| `soilw` | 1 x 460 (lead 9) | Thể tích; **13 ô luôn trống** |
| `apcp_window` | 460 | mm, tích lũy từ lead 9 đến 33 |

**`data/interim/fire_labels_gfa.parquet`**: chỉ có các dòng có cháy. `grid_id`, `date` là **ngày phát dự báo** (cháy ngày `d+1` gán cho `d`), `n_fires`, `fire_label`.

**`data/interim/gfa_vietnam_ignitions.parquet`**: `fire_ID`, `lat`, `lon`, `size`, `start_date`, `end_date`, `landcover`, `wc_class`, `grid_id`, `in_forest_grid`, `forest_fire`.

**`data/interim/modis_fire_pixels.parquet`**: mỗi dòng là một điểm cháy.

| Cột | Ý nghĩa |
|---|---|
| `date` | **Ngày phát hiện**, chưa dời theo ngày phát dự báo |
| `satellite` | `MOD` là Terra, `MYD` là Aqua |
| `lat`, `lon`, `grid_id` | Tâm pixel và ô chứa nó |
| `fire_class` | 7 thấp, 8 vừa, 9 cao |
| `frp_mw` | Cường độ cháy (MW) |
| `in_vietnam` | Nằm trong ranh giới GADM |
| `tree_cover_2000` | Che phủ cây Hansen (%), lấy mẫu khoảng 440 m |

**`data/interim/modis_ndvi_cells.parquet`**: `grid_id`, `start`, `end`, `produced`, `satellite`, `tile`, `ndvi_forest`, `evi_forest`, `ndvi_all`, `n_forest_valid`, `n_forest_total`.

- Chỉ tính pixel trong Việt Nam, chất lượng tốt (`reliability` 0, 1). Rừng là Hansen từ 30%.
- Một ô có thể có nhiều dòng trong cùng kỳ khi nằm trên hai mảnh: gộp theo trọng số `n_forest_valid`.
- **Chỉ dùng kỳ có `produced` trước ngày phát dự báo** để không lộ thông tin. Xem `add_ndvi` trong `scripts/explore_data.py`.

**Bảng tĩnh theo ô (trong `data/interim/` và `data/processed/`)**, nối theo `grid_id`:

- `data/interim/static_cells.parquet`: `tree_ratio`, `mangrove_ratio`, `shrub_ratio`, `grass_ratio`, `crop_ratio`, `urban_ratio`, `bare_ratio`, `water_ratio`, `wetland_ratio`, `elevation_mean` (m), `elevation_std`, `slope_mean` (độ). Tính **toàn ô**, gồm cả phần ngoài biên giới.
- `data/processed/vietnam_grid_025_forest.geojson`: `forest_ratio` chỉ tính phần trong Việt Nam, `province`. Tên tỉnh viết liền, ví dụ `CàMau`.
- `data/interim/human_cells.parquet`: `population_density` (người/km²), `road_density` (km/km²). Nguồn chỉ có phần Việt Nam nhưng chia cho diện tích **cả ô**, nên ô giáp biên bị thấp hơn thực tế.
- `data/interim/hansen_cells.parquet`: `tree_cover_mean`, `forest30_ratio`, `forest_loss_ratio_2001_2020`, `forest_loss_ratio_2016_2020`. Tính toàn ô.

## 6. Những điều dễ làm sai

1. **Ngày thiếu không phải ngày không cháy.** MODIS không có vệ tinh nào trong: 11–18/12/2022, 26/02–05/03/2023, 01–08/11/2023, 04/07–16/11/2025. Ngoài ra còn những đợt chỉ có một vệ tinh. Tính ngày có dữ liệu từ `data/raw/modis_fire/items.json`, xem `fire_coverage` trong `scripts/explore_data.py`. Giai đoạn 07–11/2025 cũng không có NDVI.
2. **Điểm MODIS chưa phải cháy rừng.** Có 15,9% điểm ngoài Việt Nam, và trong số còn lại 37,4% có che phủ cây dưới 30%. Lọc bằng `in_vietnam`, `tree_cover_2000`. Hansen là số năm 2000 nên chưa phản ánh rừng đã mất.
3. **Nhãn GFA không có nghĩa là cháy rừng đã xác nhận.** GFA suy từ vùng cháy của MCD64A1, ngày có thể lệch. Trên 21 vụ từ 2021, GFA nhãn rừng khớp 1 vụ, mức trùng hợp 2%.
4. **Chia ngày phát và ngày cháy.** Trong `labels.parquet`, cột `date` là ngày phát; nhãn lấy điểm cháy MODIS ngày UTC d+1, hai lượt bay ban ngày (khoảng 10:30 và 13:30) nằm trong khoảng dự báo. Lượt ban đêm của ngày d+1 rơi ra sau khoảng dự báo, chấp nhận lệch này.
5. **Mất cân bằng lớn.** Trên 2021–2023, tỷ lệ dương 0,53% với GFA và 2,66% với nhãn chính MODIS. Dùng PR-AUC, không dùng accuracy.
6. **Hai ngày thiếu GFS.** Tổng tích lũy được ước bằng trung bình các ngày có nhân với độ dài cửa sổ, khi có ít nhất 80% số ngày.
7. **Độ ẩm đất thiếu ở 13 ô, gồm 12 ô nhiều nước và `VN_025_2175_10500`.** Chưa rõ lý do của ô cuối, vì ô này 85% rừng.

## 7. Bước tiếp theo

Đã gán nhãn và lọc feature, kết quả trong [`FEATURE_SELECTION.md`](FEATURE_SELECTION.md) và `feature_selection.html`. Việc còn lại:

1. Nhóm duyệt 17 feature và nhãn.
2. Chia train, validation, test từ `data/processed/dataset.parquet`, rồi train. Đánh giá bằng cột `label`.

## 8. Tính lại từng bước

| Lệnh | Kết quả |
|---|---|
| `python -m src.data_ingestion.download_gfs --start 2021-01-01 --end 2025-12-31` | `data/raw/gfs_cells/` |
| `python -m src.data_ingestion.download_static` | `data/interim/static_cells.parquet` |
| `python -m src.data_ingestion.build_human_features` | `data/interim/human_cells.parquet` |
| `python -m src.preprocessing.build_fire_labels` | `data/interim/gfa_vietnam_ignitions.parquet`, `data/interim/fire_labels_gfa.parquet` |
| `python -m src.data_ingestion.download_modis_fire --start 2020-12-01 --end 2026-01-02` | `data/interim/modis_fire_pixels.parquet` |
| `python -m src.data_ingestion.download_modis_ndvi --start 2020-10-01 --end 2025-12-31` | `data/interim/hansen_cells.parquet`, `data/interim/modis_ndvi_cells.parquet` |
| `python scripts/validate_labels_with_events.py` | `data/reports/event_validation.parquet` |
| `python scripts/explore_data.py` | `data/interim/cell_vietnam_fraction.parquet`, `docs/data_exploration.html` |
| `python -m src.preprocessing.build_labels` | `data/interim/labels.parquet`: nhãn chính MODIS và nhãn phụ |
| `python -m src.features.build_dataset` | `data/interim/features_candidates.parquet`: 67 feature ứng viên |
| `python scripts/select_features.py` | `data/reports/feature_selection/`: kết quả lọc, khoảng 1 giờ |
| `python scripts/report_feature_selection.py` | `data/processed/dataset.parquet`, `docs/FEATURE_SELECTION.md`, `docs/feature_selection.html` |

Đọc GRIB của GFS cần `eccodes`. Trên Windows đã chạy được với gói `cfgrib` và `eccodes` từ pip.

Dẫn nguồn khi dùng: Global Fire Atlas (CC-BY 4.0), WorldCover, Hansen et al. 2013, WorldPop, OpenStreetMap (ODbL), MODIS (NASA LP DAAC), GFS (NOAA).
