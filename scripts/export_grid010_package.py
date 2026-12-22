"""Đóng gói toàn bộ dữ liệu lưới 0,1° (2.793 ô) + code + mô hình v4.2 + chẩn đoán v5, để gửi cho người tiếp tục làm v5.

Giữ NGUYÊN cấu trúc thư mục của repo -> giải nén cả hai file vào cùng một thư mục là chạy được ngay
`vnfire.features.samples.FeatureStore`, `scripts/v5_diagnosis.py`, `vnfire.models.experiments_v5`…

Chạy:  python -X utf8 scripts/export_grid010_package.py            -> export/vnfire_grid010_core.zip, export/vnfire_grid010_cube.zip
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "export"

CORE: list[str] = [
    # code + cấu hình
    "vnfire", "configs", "scripts/v5_diagnosis.py", "scripts/fire_capture_check.py", "scripts/compare_kiemlam.py",
    "scripts/f1_explain.py", "scripts/v5_experiments_report.py", "modal_apps/train_v4.py", "modal_apps/train_v5.py", "requirements.txt", "pyproject.toml",
    # lưới 0,1° và thuộc tính tĩnh
    "data/processed/vietnam_grid_010_land.geojson",
    "data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet",
    "data/04_weather_risk_forecasting/processed/static_human_grid_010.parquet",
    "data/04_weather_risk_forecasting/processed/_cache_climatology_010_pre2023.parquet",
    "data/04_weather_risk_forecasting/raw/climate/oni.data",
    "data/v4/static/static_010_from_1km.parquet",
    "data/v4/static/cell_province.parquet",
    "data/v4/static/cell_province_osm.parquet",
    # điểm nhiệt vệ tinh thô (để dựng lại nhãn) + danh mục vụ cháy có hồ sơ
    "data/v4/interim/firms_points.parquet",
    "data/v4/interim/firms_nrt_points.parquet",
    "data/v4/interim/modis_points.parquet",
    "data/v4/interim/modis_nrt_points.parquet",
    "data/v4/interim/legacy_v3_weather_risk.parquet",
    "data/v4/interim/nwp/openmeteo_prevruns_calib_2024.parquet",
    "data/v4/interim/nwp/openmeteo_prevruns_valid_2025_2026.parquet",
    "data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.parquet",
    "data/v4/cube/labels",
    # mô hình đang chạy + báo cáo
    "models/v4", "reports/v4", "reports/v5",
    "docs/v4/HANDOFF_MODEL_V5.md", "docs/v4/MODEL_CARD_V4.md", "docs/v4/DATA_SOURCES_AND_CITATIONS.md",
    "docs/v4/CODE_MAP.md",
]
CUBE = ["data/v4/cube/feat"]
SKIP_PARTS = {"__pycache__", "feat_meta_only_bak", "hindcast"}
SKIP_SUFFIX = {".pyc", ".lock", ".part"}


def files_of(rel: str) -> list[Path]:
    p = ROOT / rel
    if not p.exists():
        print(f"  (thiếu, bỏ qua) {rel}")
        return []
    if p.is_file():
        return [p]
    return sorted(x for x in p.rglob("*") if x.is_file() and not (set(x.relative_to(ROOT).parts) & SKIP_PARTS)
                  and x.suffix not in SKIP_SUFFIX
                  # mô hình của từng thí nghiệm (~10–30 MB mỗi cái) không cần: JSON kết quả là đủ, chạy lại được bằng code
                  and not ("exp" in x.relative_to(ROOT).parts and x.suffix in {".txt", ".npz"}))


def cells_table() -> pd.DataFrame:
    from vnfire.admin2025 import province_table
    from vnfire.grid import load_grid
    from vnfire.regions import region_names_of

    g = load_grid()
    out = g[["cell_idx", "grid_id", "lat_center", "lon_center", "province_name", "ecoregion", "is_forest_eligible",
             "forest_ratio", "dense_forest_ratio", "fuel_ratio", "cell_area_km2"]].copy()
    out["region8"] = region_names_of(g)
    pt = province_table()
    if pt is not None:
        out["province_2025"] = out["grid_id"].map(pt.set_index("grid_id")["province"])
    return out


def readme(manifest: dict) -> str:
    meta = json.loads((ROOT / "data/v4/cube/feat/meta.json").read_text(encoding="utf-8"))
    rel = RELEASE or json.loads((ROOT / "models/v4/meta.json").read_text(encoding="utf-8")).get("release", "v4")
    return f"""# Gói dữ liệu VNFire — lưới 0,1° (2.793 ô), {datetime.now():%d/%m/%Y}

Gửi kèm để tiếp tục cải tiến mô hình dự báo cháy rừng (hướng v5). Đọc theo thứ tự:
1. `reports/v5/DIAGNOSIS.md` — vì sao v4.2 yếu ở miền Bắc, cháy mới, vụ báo chí (Bước 0).
2. `docs/v4/HANDOFF_MODEL_V5.md` — hiện trạng và kế hoạch v5 đầy đủ.
3. `reports/v5/EXPERIMENTS.md` (nếu có) — kết quả các thí nghiệm Bước 1.

## Cài đặt
Giải nén **cả hai** file vào cùng một thư mục (cấu trúc giống repo gốc):
- `vnfire_grid010_core.zip` — code, lưới, thuộc tính tĩnh, điểm nhiệt thô, mô hình {rel}, báo cáo (~{manifest['core_mb']:.0f} MB).
- `vnfire_grid010_cube.zip` — cube đặc trưng hằng ngày `data/v4/cube/feat` (~{manifest['cube_mb']:,.0f} MB khi giải nén).

```
pip install numpy pandas pyarrow scipy scikit-learn lightgbm joblib pyyaml
python -X utf8 scripts/v5_diagnosis.py           # Windows: đặt PYTHONPATH=. trước
```

## Dữ liệu
| Đường dẫn | Nội dung |
|---|---|
| `grid_cells_010.csv` | 2.793 ô: `cell_idx` (cột của cube), `grid_id`, tâm ô, tỉnh cũ (63), tỉnh 2025 (34), vùng (8), tỉ lệ rừng/nhiên liệu |
| `data/processed/vietnam_grid_010_land.geojson` | hình học các ô |
| `data/v4/cube/feat/<tên>.npy` | {len(meta['state_features'])} đặc trưng trạng thái, mảng `[ngày, ô]` = `[{meta['n_days']}, {meta['n_cells']}]`, float32; ngày `dates.npy` từ {meta['feat_start']} đến {meta['last_date']}. Giá trị ngày t chỉ dùng thông tin ≤ t. |
| `data/v4/cube/feat/y_fire.npy` | **nhãn**: ô-ngày có điểm VIIRS lớp rừng của vệ tinh chính (S-NPP → NOAA-20 → NOAA-21), `[ngày, ô]` int8 |
| `data/v4/cube/feat/y_fire_ext.npy` | nhãn mở rộng (thí nghiệm E4): mọi vệ tinh VIIRS, lớp rừng + cây bụi thưa |
| `data/v4/cube/feat/label_valid.npy` | ngày có dữ liệu vệ tinh (ngày không có = KHÔNG phải "không cháy") |
| `data/v4/cube/feat/y_rain.npy` | mưa ≥ 1 mm |
| `data/v4/cube/feat/clim/*.npy`, `clim_loyo/*.npy` | khí hậu theo ngày-trong-năm × ô (2012–2023), bản LOYO bỏ từng năm để không rò rỉ khi huấn luyện |
| `data/v4/interim/firms_points.parquet` | điểm VIIRS thô 2012→ (vệ tinh, FRP, lớp thảm phủ `fire_class`, `cell_idx`) |
| `data/v4/interim/modis_points.parquet` | điểm MODIS thô |
| `data/05_multimodal_fusion/events/…catalog….parquet` | vụ cháy có hồ sơ (báo chí, GFA). **Chỉ dùng để đánh giá, không dùng huấn luyện.** |
| `models/v4/` | mô hình đang phục vụ, bản {rel} (LightGBM dạng text) + `meta.json` (tên đặc trưng, ngưỡng, báo cáo validation) |

Ma trận đặc trưng đầy đủ (thêm lịch, khí hậu ngày mục tiêu, đặc trưng dẫn xuất, tĩnh, đặc trưng vùng v5):
```python
from vnfire.features.samples import FeatureStore
s = FeatureStore()                                   # mmap=True nếu máy ít RAM
rows = s.full_grid_rows("2025-01-01", "2025-03-31", lead=1)
X = s.make_X(rows["t0"], rows["cell"], rows["lead"], use_loyo=False); y = rows["y"]
names = s.feature_names()
```

## Giao thức (bắt buộc giữ để so sánh công bằng)
- Huấn luyện: ngày mục tiêu 2012-03 → 2023. Validation (chọn mô hình, ngưỡng, hiệu chỉnh): 2024. Test: 2025 → {meta['last_date']}, **chỉ để báo cáo**.
- Dự báo tại ngày as-of t0 cho ngày T = t0 + lead; mọi đặc trưng chỉ đọc dữ liệu ≤ t0.
- Mốc so sánh (lead 1, test): xem `reports/v5/diagnosis.json` (`national`) và `reports/v4/evaluation_v4.json`.

## Nguồn dữ liệu
NASA FIRMS (VIIRS/MODIS), ERA5-Land (Copernicus), ESA WorldCover, Hansen GFC, WorldPop, OpenStreetMap — chi tiết và
điều khoản trích dẫn trong `docs/v4/DATA_SOURCES_AND_CITATIONS.md`.

Tổng số file: core {manifest['core_files']}, cube {manifest['cube_files']}. Mã kiểm tra SHA-256 trong `MANIFEST.json`.
"""


def write_zip(path: Path, items: list[tuple[Path, str]], extra: dict[str, bytes], level: int) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=level, allowZip64=True) as z:
        for name, data in extra.items():
            z.writestr(name, data)
        for i, (f, arc) in enumerate(items, 1):
            z.write(f, arc)
            if i % 25 == 0 or i == len(items):
                print(f"  {path.name}: {i}/{len(items)}", flush=True)


def sha(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


RELEASE: str | None = None  # --release: ghi đè nhãn bản mô hình trong README (mặc định đọc models/v4/meta.json)


def main() -> None:
    global RELEASE
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["core", "cube"], help="chỉ đóng một gói (cube không phụ thuộc bản mô hình)")
    ap.add_argument("--release", help="nhãn bản mô hình ghi trong README, vd v5.0")
    args = ap.parse_args()
    RELEASE = args.release
    OUT.mkdir(exist_ok=True)
    core = [(f, f.relative_to(ROOT).as_posix()) for rel in CORE for f in files_of(rel)]
    cube = [(f, f.relative_to(ROOT).as_posix()) for rel in CUBE for f in files_of(rel)]
    cells = cells_table().to_csv(index=False).encode("utf-8-sig")
    manifest = {"created": datetime.now().isoformat(timespec="seconds"),
                "core_files": len(core) + 3, "cube_files": len(cube),
                "core_mb": sum(f.stat().st_size for f, _ in core) / 1e6,
                "cube_mb": sum(f.stat().st_size for f, _ in cube) / 1e6,
                "cube_sha256": {a: sha(f) for f, a in cube if f.suffix == ".npy" and f.parent.name == "feat"
                                and f.name.startswith("y_")}}
    extra = {"README.md": readme(manifest).encode("utf-8"), "grid_cells_010.csv": cells,
             "MANIFEST.json": json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")}
    print(f"core: {len(core)} file, {manifest['core_mb']:,.0f} MB · cube: {len(cube)} file, {manifest['cube_mb']:,.0f} MB")
    names = []
    if args.only in (None, "core"):
        write_zip(OUT / "vnfire_grid010_core.zip", core, extra, level=6)
        names.append("vnfire_grid010_core.zip")
    if args.only in (None, "cube"):
        write_zip(OUT / "vnfire_grid010_cube.zip", cube, {"README.md": extra["README.md"]}, level=1)
        names.append("vnfire_grid010_cube.zip")
    for z in names:
        print(f"{z}: {(OUT / z).stat().st_size / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
