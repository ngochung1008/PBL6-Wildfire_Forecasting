# Gói dữ liệu VNFire — lưới 0,1° (2.793 ô), 22/12/2026

Gửi kèm để tiếp tục cải tiến mô hình dự báo cháy rừng (hướng v5). Đọc theo thứ tự:
1. `reports/v5/DIAGNOSIS.md` — vì sao v4.2 yếu ở miền Bắc, cháy mới, vụ báo chí (Bước 0).
2. `docs/v4/HANDOFF_MODEL_V5.md` — hiện trạng và kế hoạch v5 đầy đủ.
3. `reports/v5/EXPERIMENTS.md` (nếu có) — kết quả các thí nghiệm Bước 1.

## Cài đặt
Giải nén **cả hai** file vào cùng một thư mục (cấu trúc giống repo gốc):
- `vnfire_grid010_core.zip` — code, lưới, thuộc tính tĩnh, điểm nhiệt thô, mô hình v5.0, báo cáo (~82 MB).
- `vnfire_grid010_cube.zip` — cube đặc trưng hằng ngày `data/v4/cube/feat` (~5,495 MB khi giải nén).

```
pip install numpy pandas pyarrow scipy scikit-learn lightgbm joblib pyyaml
python -X utf8 scripts/v5_diagnosis.py           # Windows: đặt PYTHONPATH=. trước
```

## Dữ liệu
| Đường dẫn | Nội dung |
|---|---|
| `grid_cells_010.csv` | 2.793 ô: `cell_idx` (cột của cube), `grid_id`, tâm ô, tỉnh cũ (63), tỉnh 2025 (34), vùng (8), tỉ lệ rừng/nhiên liệu |
| `data/processed/vietnam_grid_010_land.geojson` | hình học các ô |
| `data/v4/cube/feat/<tên>.npy` | 78 đặc trưng trạng thái, mảng `[ngày, ô]` = `[5823, 2793]`, float32; ngày `dates.npy` từ 2011-01-01 đến 2026-12-10. Giá trị ngày t chỉ dùng thông tin ≤ t. |
| `data/v4/cube/feat/y_fire.npy` | **nhãn**: ô-ngày có điểm VIIRS lớp rừng của vệ tinh chính (S-NPP → NOAA-20 → NOAA-21), `[ngày, ô]` int8 |
| `data/v4/cube/feat/y_fire_ext.npy` | nhãn mở rộng (thí nghiệm E4): mọi vệ tinh VIIRS, lớp rừng + cây bụi thưa |
| `data/v4/cube/feat/label_valid.npy` | ngày có dữ liệu vệ tinh (ngày không có = KHÔNG phải "không cháy") |
| `data/v4/cube/feat/y_rain.npy` | mưa ≥ 1 mm |
| `data/v4/cube/feat/clim/*.npy`, `clim_loyo/*.npy` | khí hậu theo ngày-trong-năm × ô (2012–2023), bản LOYO bỏ từng năm để không rò rỉ khi huấn luyện |
| `data/v4/interim/firms_points.parquet` | điểm VIIRS thô 2012→ (vệ tinh, FRP, lớp thảm phủ `fire_class`, `cell_idx`) |
| `data/v4/interim/modis_points.parquet` | điểm MODIS thô |
| `data/05_multimodal_fusion/events/…catalog….parquet` | vụ cháy có hồ sơ (báo chí, GFA). **Chỉ dùng để đánh giá, không dùng huấn luyện.** |
| `models/v4/` | mô hình đang phục vụ, bản v5.0 (LightGBM dạng text) + `meta.json` (tên đặc trưng, ngưỡng, báo cáo validation) |

Ma trận đặc trưng đầy đủ (thêm lịch, khí hậu ngày mục tiêu, đặc trưng dẫn xuất, tĩnh, đặc trưng vùng v5):
```python
from vnfire.features.samples import FeatureStore
s = FeatureStore()                                   # mmap=True nếu máy ít RAM
rows = s.full_grid_rows("2025-01-01", "2025-03-31", lead=1)
X = s.make_X(rows["t0"], rows["cell"], rows["lead"], use_loyo=False); y = rows["y"]
names = s.feature_names()
```

## Giao thức (bắt buộc giữ để so sánh công bằng)
- Huấn luyện: ngày mục tiêu 2012-03 → 2023. Validation (chọn mô hình, ngưỡng, hiệu chỉnh): 2024. Test: 2025 → 2026-12-10, **chỉ để báo cáo**.
- Dự báo tại ngày as-of t0 cho ngày T = t0 + lead; mọi đặc trưng chỉ đọc dữ liệu ≤ t0.
- Mốc so sánh (lead 1, test): xem `reports/v5/diagnosis.json` (`national`) và `reports/v4/evaluation_v4.json`.

## Nguồn dữ liệu
NASA FIRMS (VIIRS/MODIS), ERA5-Land (Copernicus), ESA WorldCover, Hansen GFC, WorldPop, OpenStreetMap — chi tiết và
điều khoản trích dẫn trong `docs/v4/DATA_SOURCES_AND_CITATIONS.md`.

Tổng số file: core 145, cube 99. Mã kiểm tra SHA-256 trong `MANIFEST.json`.
