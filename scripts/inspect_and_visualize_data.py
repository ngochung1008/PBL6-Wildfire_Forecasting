"""
scripts/inspect_and_visualize_data.py
-------------------------------------
[Data Inspection & Interactive Visualizer Generator]

Script doc lap danh cho Geospatial Data Analyst:
1. Quet toan bo kho du lieu trong `storage/` va `data/`.
2. Trich xuat schema, thong so vat ly, toa do bao phu va in ra Terminal dang bang Markdown.
3. Tu dong tao trang Dashboard truc quan hoa tuong tac doc lap (Single-file HTML):
   - Ban do diem chay Leaflet Map (lay mau 8,000 diem dai dien).
   - 3 Bieu do Chart.js: Tinh mua vu (Monthly), Xu huong nam (Yearly), Do khoc liet FRP.
   - Bang xem du lieu song (Live Data Preview).
4. Xuat file HTML ra `reports/data_visualizer.html`.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

# Dam bao terminal Windows in UTF-8 khong bi loi charmap
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

WORKSPACE = Path(__file__).resolve().parent.parent


def print_header(title: str):
    print("\n" + "=" * 80)
    print(f" {title.upper()}")
    print("=" * 80)


def inspect_fire_csv() -> dict:
    print_header("1. Phân Tích Dữ Liệu Điểm Cháy Vệ Tinh NASA FIRMS")

    csv_path = WORKSPACE / "storage" / "processed" / "vietnam_wildfire_cleaned_all.csv"
    if not csv_path.exists():
        csv_path = WORKSPACE / "storage" / "vietnam_wildfire_cleaned_all.csv"

    if not csv_path.exists():
        print(f"[!] Khong tim thay file: {csv_path}")
        return {}

    size_mb = csv_path.stat().st_size / (1024 * 1024)
    print(f"- Tệp dữ liệu: `{csv_path.name}` ({size_mb:.2f} MB)")

    df = pd.read_csv(csv_path)
    total_rows = len(df)
    print(f"- Tổng số quan trắc điểm nhiệt: **{total_rows:,}** dòng")

    # Thoi gian
    min_date = df["acq_date"].min()
    max_date = df["acq_date"].max()
    print(f"- Khoảng thời gian: từ **{min_date}** đến **{max_date}**")

    # Toa do
    min_lat, max_lat = df["latitude"].min(), df["latitude"].max()
    min_lon, max_lon = df["longitude"].min(), df["longitude"].max()
    print(f"- Phạm vi không gian (Bounding Box): Lat [{min_lat:.3f}, {max_lat:.3f}] N | Lon [{min_lon:.3f}, {max_lon:.3f}] E")

    # Y nghia vat ly tung cot
    col_descriptions = {
        "latitude": ("Vĩ độ WGS84 của tâm pixel quan trắc điểm nhiệt", "Tọa độ không gian (Độ N)"),
        "longitude": ("Kinh độ WGS84 của tâm pixel quan trắc điểm nhiệt", "Tọa độ không gian (Độ E)"),
        "brightness": ("Nhiệt độ sáng (Brightness temperature kênh 21/22 MODIS)", "Kelvin (K)"),
        "scan": ("Kích thước pixel theo chiều quét quét ngang", "km (0.375km VIIRS, 1km MODIS)"),
        "track": ("Kích thước pixel theo chiều dọc quỹ đạo bay", "km"),
        "acq_date": ("Ngày vệ tinh quét qua điểm nhiệt (YYYY-MM-DD)", "Ngày lịch"),
        "acq_time": ("Giờ UTC quét qua điểm nhiệt (HHMM)", "Giờ UTC (cộng 7h ra giờ VN)"),
        "satellite": ("Tên vệ tinh mang cảm biến viễn thám", "Terra, Aqua, Suomi-NPP"),
        "instrument": ("Loại thiết bị cảm biến viễn thám hồng ngoại", "MODIS, VIIRS"),
        "confidence": ("Độ tin cậy của thuật toán phát hiện điểm nhiệt", "VIIRS: l/n/h; MODIS: 0-100%"),
        "version": ("Phiên bản thuật toán xử lý dữ liệu của NASA", "Mã phiên bản (ví dụ: 1, 2)"),
        "bright_t31": ("Nhiệt độ sáng kênh nhiệt 31 (hồng ngoại nhiệt 11 µm)", "Kelvin (K)"),
        "frp": ("Fire Radiative Power - Năng lượng bức xạ nhiệt của đám cháy", "Megawatt (MW)"),
        "daynight": ("Thời điểm quan trắc là Ban ngày (D) hay Ban đêm (N)", "D: Day, N: Night"),
        "type": ("Loại nguồn phát nhiệt (0: Cháy thực bì rừng, 1: Núi lửa, 2: Cháy tĩnh, 3: Ngoài khơi)", "Mã phân loại NASA"),
        "sensor": ("Tên định danh cảm biến chuẩn hóa", "viirs-snpp, modis"),
        "archive_year": ("Năm phát hành tệp lưu trữ gốc", "Năm"),
        "bright_ti4": ("Nhiệt độ sáng kênh I-4 hồng ngoại nhiệt 3.74 µm (VIIRS)", "Kelvin (K)"),
        "bright_ti5": ("Nhiệt độ sáng kênh I-5 hồng ngoại nhiệt 11.45 µm (VIIRS)", "Kelvin (K)"),
        "brightness_temp": ("Nhiệt độ sáng hợp nhất đại diện cho đám cháy", "Kelvin (K)"),
        "year": ("Năm xảy ra sự kiện", "Năm (2018-2025)"),
        "month": ("Tháng xảy ra sự kiện", "Tháng (1-12)"),
        "day": ("Ngày xảy ra sự kiện trong tháng", "Ngày (1-31)"),
        "day_of_year": ("Thứ tự của ngày trong năm (DOY)", "1 đến 366"),
        "province": ("Tên Tỉnh/Thành phố xác định qua Spatial Join ranh giới VN", "Địa danh hành chính"),
    }

    print("\n### Bảng Chi Tiết Cấu Trúc Các Trường (Schema)")
    print("| STT | Tên Cột | Kiểu Dữ Liệu | Số Giá Trị Thiếu (NaN) | Đơn Vị / Miền | Ý Nghĩa Kỹ Thuật & Vật Lý |")
    print("|:---:|---|:---:|:---:|:---:|---|")
    for i, col in enumerate(df.columns, 1):
        dtype = str(df[col].dtype)
        null_cnt = int(df[col].isna().sum())
        null_pct = (null_cnt / total_rows) * 100
        desc, unit = col_descriptions.get(col, ("Trường dữ liệu quan trắc bổ trợ", "N/A"))
        print(f"| {i:2d} | `{col}` | `{dtype}` | {null_cnt:,} ({null_pct:.1f}%) | {unit} | {desc} |")

    # Phan bo confidence
    print("\n### Phân Bố Độ Tin Cậy (Confidence Distribution):")
    conf_counts = df["confidence"].astype(str).value_counts().head(8).to_dict()
    for k, v in conf_counts.items():
        print(f"  - `{k}`: {v:,} điểm ({v/total_rows*100:.1f}%)")

    # Phan bo ve tinh
    print("\n### Phân Bố Cảm Biến & Vệ Tinh:")
    if "sensor" in df.columns:
        for k, v in df["sensor"].value_counts().items():
            print(f"  - Sensor `{k}`: {v:,} điểm ({v/total_rows*100:.1f}%)")
    if "satellite" in df.columns:
        for k, v in df["satellite"].value_counts().items():
            print(f"  - Satellite `{k}`: {v:,} điểm ({v/total_rows*100:.1f}%)")

    # Phan bo loai diem nhiet
    if "type" in df.columns:
        print("\n### Phân Bố Loại Điểm Nhiệt (`type`):")
        type_meanings = {
            0: "Presumed vegetation fire (Cháy thực bì / Rừng)",
            1: "Active volcano (Núi lửa hoạt động)",
            2: "Other static land source (Nguồn nhiệt công nghiệp trên đất liền)",
            3: "Offshore (Mỏ khí / Dầu khí ngoài khơi)",
        }
        for k, v in df["type"].value_counts().items():
            label = type_meanings.get(k, "Không xác định")
            print(f"  - Type `{k}` ({label}): {v:,} điểm ({v/total_rows*100:.1f}%)")

    print("\n" + ">" * 3 + " KHẲNG ĐỊNH VỀ BẢN CHẤT NHÃN (GROUND TRUTH LABEL):")
    print("> Tệp CSV này HIỆN TẠI CHỈ CHỨA CÁC ĐIỂM CÓ CHÁY (POSITIVE SAMPLES Y = 1).")
    print("> Nó KHÔNG chứa các vùng không cháy (Negative Samples Y = 0).")
    print("> Để huấn luyện bài toán phân loại nhị phân (Binary Classification), bắt buộc phải sinh mẫu âm")
    print("> bằng thuật toán Hard Negative Sampling (đã xây dựng trong `src/preprocessing/target_labeler.py`).")

    return {
        "df": df,
        "total_rows": total_rows,
        "size_mb": size_mb,
        "min_date": min_date,
        "max_date": max_date,
        "bounds": [min_lat, max_lat, min_lon, max_lon],
    }


def inspect_netcdf() -> dict:
    print_header("2. Phân Tích Dữ Liệu Khí Tượng ECMWF ERA5 NetCDF")

    nc_dir = WORKSPACE / "storage" / "raw" / "meteorology" / "ecmwf_era5"
    if not nc_dir.exists():
        print(f"[!] Thư mục NetCDF không tồn tại: {nc_dir}")
        return {}

    nc_files = sorted(list(nc_dir.glob("*.nc")))
    total_size_mb = sum(f.stat().st_size for f in nc_files) / (1024 * 1024)
    print(f"- Tổng số tệp NetCDF4: **{len(nc_files)} tệp** (Tổng dung lượng: **{total_size_mb:.2f} MB** ~ {total_size_mb/1024:.2f} GB)")

    # Doc 2 file tieu bieu: instant va accum
    sample_instant = next((f for f in nc_files if "instant" in f.name), nc_files[0] if nc_files else None)
    sample_accum = next((f for f in nc_files if "accum" in f.name), None)

    var_info = []
    for sample_file in [sample_instant, sample_accum]:
        if not sample_file:
            continue
        print(f"\n* Tệp khảo sát: `{sample_file.name}` ({sample_file.stat().st_size / (1024*1024):.2f} MB)")
        try:
            ds = xr.open_dataset(sample_file)
            print(f"  - Kích thước không gian: **{len(ds.latitude)} vĩ độ x {len(ds.longitude)} kinh độ** (Bước lưới $0.25^\circ$)")
            print(f"  - Tọa độ: Lat [{float(ds.latitude.min()):.2f}, {float(ds.latitude.max()):.2f}] | Lon [{float(ds.longitude.min()):.2f}, {float(ds.longitude.max()):.2f}]")
            print(f"  - Số mốc thời gian (Time steps): **{len(ds.valid_time)} giờ** (Mỗi giờ 1 bản tin suốt cả tháng)")

            for v in ds.data_vars:
                var = ds[v]
                attrs = var.attrs
                lname = attrs.get("long_name", v)
                units = attrs.get("units", "N/A")
                vals = var.values
                vals_clean = vals[np.isfinite(vals)]
                vmin = float(vals_clean.min()) if len(vals_clean) > 0 else float("nan")
                vmax = float(vals_clean.max()) if len(vals_clean) > 0 else float("nan")
                vmean = float(vals_clean.mean()) if len(vals_clean) > 0 else float("nan")

                var_info.append({
                    "var": v,
                    "name": lname,
                    "units": units,
                    "min": vmin,
                    "max": vmax,
                    "mean": vmean,
                    "file": sample_file.name,
                })
            ds.close()
        except Exception as e:
            print(f"  [!] Lỗi đọc {sample_file.name}: {e}")

    print("\n### Bảng Thông Số Khí Tượng Động Lực Học ERA5:")
    print("| Tên Biến | Ý Nghĩa Vật Lý Khí Tượng | Đơn Vị Đo | Min | Max | Mean | Tệp Đại Diện |")
    print("|:---:|---|:---:|:---:|:---:|:---:|:---:|")
    for row in var_info:
        print(f"| `{row['var']}` | {row['name']} | `{row['units']}` | {row['min']:.2f} | {row['max']:.2f} | {row['mean']:.2f} | `{row['file']}` |")

    return {"files_count": len(nc_files), "total_size_mb": total_size_mb, "var_info": var_info}


def inspect_gis() -> dict:
    print_header("3. Phân Tích Dữ Liệu Bản Đồ Không Gian (Spatial GIS)")

    gis_dir = WORKSPACE / "storage" / "raw" / "spatial_gis"
    if not gis_dir.exists():
        print(f"[!] Thư mục GIS không tồn tại: {gis_dir}")
        return {}

    geo_files = list(gis_dir.glob("*.geojson"))
    print(f"- Số lượng tệp GeoJSON: **{len(geo_files)} tệp**")

    gis_summary = []
    for gf in geo_files:
        try:
            gdf = gpd.read_file(gf)
            gis_summary.append({
                "file": gf.name,
                "features": len(gdf),
                "crs": str(gdf.crs),
                "bounds": [round(float(x), 2) for x in gdf.total_bounds],
                "cols": list(gdf.columns)[:6],
            })
            print(f"\n* Tệp: `{gf.name}`")
            print(f"  - Số đối tượng hình học (Features / Polygons): **{len(gdf)}**")
            print(f"  - Hệ tọa độ (CRS): **{gdf.crs}**")
            print(f"  - Phạm vi [W, S, E, N]: {gdf.total_bounds}")
            print(f"  - Các trường thuộc tính: {list(gdf.columns)}")
        except Exception as e:
            print(f"  [!] Lỗi đọc {gf.name}: {e}")

    # Kiem tra luoi rung vua tao trong data/processed
    grid_pq = WORKSPACE / "data" / "processed" / "vietnam_grid_025_forest.parquet"
    if grid_pq.exists():
        df_grid = pd.read_parquet(grid_pq)
        print(f"\n* Lưới chuẩn rừng đã tạo: `{grid_pq.name}`")
        print(f"  - Số ô lưới 0.25° có rừng (>=15%): **{len(df_grid)} ô**")
        print(f"  - Tỷ lệ che phủ rừng trung bình: **{df_grid['forest_ratio'].mean()*100:.1f}%**")

    return {"summary": gis_summary}


def generate_interactive_html(fire_df: pd.DataFrame, output_path: Path):
    print_header("4. Sinh Trang Web Trực Quan Hóa Tương Tác (Interactive Dashboard)")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Tinh toan thong ke cho Bieu do Chart.js
    # Biểu đồ 1: Số điểm cháy theo tháng (Monthly Seasonality)
    month_counts = fire_df["month"].value_counts().sort_index()
    months_labels = ["Tháng 1", "Tháng 2", "Tháng 3", "Tháng 4", "Tháng 5", "Tháng 6",
                     "Tháng 7", "Tháng 8", "Tháng 9", "Tháng 10", "Tháng 11", "Tháng 12"]
    monthly_data = [int(month_counts.get(m, 0)) for m in range(1, 13)]

    # Biểu đồ 2: Số điểm cháy theo năm (Yearly Trend)
    year_counts = fire_df["year"].value_counts().sort_index()
    yearly_labels = [str(y) for y in year_counts.index]
    yearly_data = [int(v) for v in year_counts.values]

    # Biểu đồ 3: Phân bố mức độ khốc liệt FRP
    frp_bins = ["0 - 10 MW (Nhẹ)", "10 - 25 MW (Trung bình)", "25 - 50 MW (Mạnh)", "50 - 100 MW (Rất mạnh)", "> 100 MW (Đặc biệt nghiêm trọng)"]
    frp_vals = pd.to_numeric(fire_df["frp"], errors="coerce").fillna(5.0)
    frp_counts = [
        int((frp_vals <= 10).sum()),
        int(((frp_vals > 10) & (frp_vals <= 25)).sum()),
        int(((frp_vals > 25) & (frp_vals <= 50)).sum()),
        int(((frp_vals > 50) & (frp_vals <= 100)).sum()),
        int((frp_vals > 100).sum()),
    ]

    # 2. Lay mau ngau nhien 8,000 diem de hien thi tren Leaflet Map
    sample_size = min(8000, len(fire_df))
    sample_df = fire_df.sample(n=sample_size, random_state=42).copy()

    # Chuan bi du lieu map dang JSON nhe
    map_points = []
    for _, r in sample_df.iterrows():
        try:
            lat = round(float(r["latitude"]), 4)
            lon = round(float(r["longitude"]), 4)
            frp = round(float(r["frp"]), 1) if pd.notna(r.get("frp")) else 5.0
            date_str = str(r.get("acq_date", "N/A"))[:10]
            conf = str(r.get("confidence", "nominal")).strip()
            sat = str(r.get("sensor", r.get("satellite", "VIIRS")))
            prov = str(r.get("province", "Việt Nam"))

            # Chon mau theo FRP
            if frp > 50:
                color = "#dc2626"  # Red
                radius = 6
            elif frp > 25:
                color = "#ea580c"  # Orange
                radius = 5
            elif frp > 10:
                color = "#eab308"  # Yellow
                radius = 4
            else:
                color = "#3b82f6"  # Blue/Cyan
                radius = 3

            map_points.append([lat, lon, frp, date_str, conf, sat, prov, color, radius])
        except Exception:
            continue

    # 3. Mau 20 dong du lieu dau tien de xem Live Preview
    preview_cols = ["acq_date", "latitude", "longitude", "province", "sensor", "confidence", "frp", "brightness_temp", "daynight"]
    existing_preview_cols = [c for c in preview_cols if c in fire_df.columns]
    table_sample = fire_df[existing_preview_cols].head(20).to_dict(orient="records")

    # 4. Render HTML Template
    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Vietnam Wildfire Intelligence Dashboard</title>
  
  <!-- Leaflet CSS -->
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <!-- Google Fonts -->
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
  
  <style>
    :root {{
      --bg: #090d16;
      --card-bg: #111827;
      --card-border: #1f2937;
      --text: #f3f4f6;
      --text-muted: #9ca3af;
      --primary: #f97316;
      --primary-glow: rgba(249, 115, 22, 0.25);
      --accent: #ef4444;
      --success: #10b981;
      --blue: #3b82f6;
    }}
    
    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    
    body {{
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding-bottom: 50px;
    }}
    
    header {{
      background: linear-gradient(180deg, #1f2937 0%, #111827 100%);
      border-bottom: 1px solid var(--card-border);
      padding: 24px 32px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 16px;
    }}
    
    .brand {{
      display: flex;
      align-items: center;
      gap: 14px;
    }}
    
    .brand-icon {{
      width: 44px;
      height: 44px;
      background: linear-gradient(135deg, #ef4444, #f97316);
      border-radius: 12px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 22px;
      box-shadow: 0 0 20px var(--primary-glow);
    }}
    
    .brand h1 {{
      font-size: 22px;
      font-weight: 800;
      letter-spacing: -0.5px;
      color: #fff;
    }}
    
    .brand p {{
      font-size: 13px;
      color: var(--text-muted);
    }}
    
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 9999px;
      font-size: 12px;
      font-weight: 600;
      background: rgba(249, 115, 22, 0.15);
      color: var(--primary);
      border: 1px solid rgba(249, 115, 22, 0.3);
    }}
    
    .badge-success {{
      background: rgba(16, 185, 129, 0.15);
      color: var(--success);
      border-color: rgba(16, 185, 129, 0.3);
    }}
    
    .container {{
      max-width: 1400px;
      margin: 0 auto;
      padding: 28px 24px;
    }}
    
    /* KPI Cards */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 20px;
      margin-bottom: 28px;
    }}
    
    .kpi-card {{
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 20px;
      position: relative;
      overflow: hidden;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }}
    
    .kpi-card::before {{
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      width: 4px;
      height: 100%;
      background: var(--primary);
    }}
    
    .kpi-card.green::before {{ background: var(--success); }}
    .kpi-card.blue::before {{ background: var(--blue); }}
    .kpi-card.red::before {{ background: var(--accent); }}
    
    .kpi-label {{
      font-size: 13px;
      color: var(--text-muted);
      font-weight: 500;
      margin-bottom: 6px;
    }}
    
    .kpi-val {{
      font-size: 28px;
      font-weight: 800;
      color: #fff;
      letter-spacing: -0.5px;
    }}
    
    .kpi-sub {{
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 4px;
    }}
    
    /* Main Layout */
    .dashboard-grid {{
      display: grid;
      grid-template-columns: 1.4fr 1fr;
      gap: 24px;
      margin-bottom: 28px;
    }}
    
    @media (max-width: 1024px) {{
      .dashboard-grid {{ grid-template-columns: 1fr; }}
    }}
    
    .panel {{
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 20px;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }}
    
    .panel-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 18px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--card-border);
    }}
    
    .panel-title {{
      font-size: 16px;
      font-weight: 700;
      color: #fff;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    
    #map {{
      height: 580px;
      width: 100%;
      border-radius: 12px;
      background: #0b1120;
    }}
    
    /* Charts */
    .chart-box {{
      margin-bottom: 24px;
    }}
    
    .chart-box:last-child {{
      margin-bottom: 0;
    }}
    
    /* Table */
    .table-responsive {{
      overflow-x: auto;
      border-radius: 12px;
      border: 1px solid var(--card-border);
    }}
    
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      text-align: left;
    }}
    
    th {{
      background: #1f2937;
      color: var(--text-muted);
      padding: 12px 14px;
      font-weight: 600;
      border-bottom: 1px solid var(--card-border);
      white-space: nowrap;
    }}
    
    td {{
      padding: 10px 14px;
      border-bottom: 1px solid #1a2233;
      color: #e5e7eb;
      white-space: nowrap;
    }}
    
    tr:hover td {{
      background: #1e293b;
    }}
    
    .legend {{
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      margin-top: 12px;
      font-size: 12px;
    }}
    
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 6px;
    }}
    
    .legend-dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
    }}
  </style>
</head>
<body>

  <header>
    <div class="brand">
      <div class="brand-icon">🔥</div>
      <div>
        <h1>Bản Đồ Điểm Cháy & Khí Tượng Rừng Việt Nam</h1>
        <p>Hệ Thống Trực Quan Hóa & Phân Tích Dữ Liệu Lịch Sử 2018 - 2025</p>
      </div>
    </div>
    <div>
      <span class="badge badge-success">● CSDL Sẵn Sàng (583k Điểm)</span>
      <span class="badge">Lưới Chuẩn 0.25° GFS</span>
    </div>
  </header>

  <div class="container">
    <!-- KPI Overview -->
    <div class="kpi-grid">
      <div class="kpi-card red">
        <div class="kpi-label">TỔNG SỐ ĐIỂM CHÁY THỰC TẾ</div>
        <div class="kpi-val">{len(fire_df):,}</div>
        <div class="kpi-sub">NASA FIRMS VIIRS & MODIS (2018 - 2025)</div>
      </div>
      <div class="kpi-card green">
        <div class="kpi-label">Ô LƯỚI RỪNG CHUẨN ĐƯỢC GIỮ LẠI</div>
        <div class="kpi-val">460 Ô</div>
        <div class="kpi-sub">ESA WorldCover 2021 (Tree Cover ≥ 15%)</div>
      </div>
      <div class="kpi-card blue">
        <div class="kpi-label">KHO KHÍ TƯỢNG ECMWF ERA5</div>
        <div class="kpi-val">72 Tệp .NC</div>
        <div class="kpi-sub">1.46 GB dữ liệu theo giờ 2023 - 2025 (81x81)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">TRẠNG THÁI NHÃN MỤC TIÊU</div>
        <div class="kpi-val">100% Nhãn Y=1</div>
        <div class="kpi-sub">Cần Hard Negative Sampling để sinh Y=0</div>
      </div>
    </div>

    <!-- Main Section: Map & Analytics -->
    <div class="dashboard-grid">
      <!-- Left: Interactive Leaflet Map -->
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">
            <span>🗺️ Bản Đồ Điểm Cháy Thực Tế (Mẫu {sample_size:,} Điểm Quan Trắc)</span>
          </div>
          <span class="badge">Leaflet GIS</span>
        </div>
        <div id="map"></div>
        <div class="legend">
          <span style="color:var(--text-muted); font-weight:600;">Mức độ bức xạ nhiệt (FRP):</span>
          <div class="legend-item"><div class="legend-dot" style="background:#3b82f6;"></div> < 10 MW (Cháy nhẹ)</div>
          <div class="legend-item"><div class="legend-dot" style="background:#eab308;"></div> 10 - 25 MW (Trung bình)</div>
          <div class="legend-item"><div class="legend-dot" style="background:#ea580c;"></div> 25 - 50 MW (Mạnh)</div>
          <div class="legend-item"><div class="legend-dot" style="background:#dc2626;"></div> > 50 MW (Rất dữ dội)</div>
        </div>
      </div>

      <!-- Right: Charts -->
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">
            <span>📊 Xu Hướng & Tính Chu Kỳ Khí Hậu</span>
          </div>
          <span class="badge">Chart.js</span>
        </div>

        <!-- Chart 1: Seasonality -->
        <div class="chart-box">
          <div style="font-size: 13px; font-weight: 600; color: #cbd5e1; margin-bottom: 8px;">
            1. Phân Bố Theo Mùa (Đỉnh cao mùa khô tháng 12 - tháng 5)
          </div>
          <canvas id="seasonChart" height="150"></canvas>
        </div>

        <!-- Chart 2: Yearly -->
        <div class="chart-box">
          <div style="font-size: 13px; font-weight: 600; color: #cbd5e1; margin-bottom: 8px;">
            2. Xu Hướng Cháy Qua Các Năm (2018 - 2025)
          </div>
          <canvas id="yearChart" height="130"></canvas>
        </div>

        <!-- Chart 3: FRP -->
        <div class="chart-box">
          <div style="font-size: 13px; font-weight: 600; color: #cbd5e1; margin-bottom: 8px;">
            3. Phân Bố Năng Lượng Bức Xạ Nhiệt (FRP)
          </div>
          <canvas id="frpChart" height="130"></canvas>
        </div>
      </div>
    </div>

    <!-- Bottom: Live Preview Table -->
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">
          <span>📋 Mẫu Dữ Liệu Sống (20 Điểm Đầu Tiên Trong Kho Dữ Liệu Sạch)</span>
        </div>
        <span class="badge badge-success">Cleaned Dataset</span>
      </div>
      <div class="table-responsive">
        <table>
          <thead>
            <tr>
              {''.join(f'<th>{col.upper()}</th>' for col in existing_preview_cols)}
            </tr>
          </thead>
          <tbody>
            {''.join(
              '<tr>' + ''.join(
                f'<td><b style="color:var(--primary);">{row[c]}</b></td>' if c in ['frp', 'brightness_temp']
                else (f'<td><span class="badge badge-success">{row[c]}</span></td>' if c == 'confidence'
                else f'<td>{row[c]}</td>')
                for c in existing_preview_cols
              ) + '</tr>'
              for row in table_sample
            )}
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- Leaflet JS -->
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <!-- Chart.js -->
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

  <script>
    // 1. Initialize Map
    const map = L.map('map', {{
      center: [16.0, 107.5],
      zoom: 6,
      zoomControl: true,
      minZoom: 5,
      maxZoom: 14
    }});

    // Dark Map TileLayer
    L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
      attribution: '&copy; OpenStreetMap contributors &copy; CARTO',
      subdomains: 'abcd',
      maxZoom: 19
    }}).addTo(map);

    // Render Fire Points
    const pointsData = {json.dumps(map_points)};
    
    // Group layers
    const pointGroup = L.layerGroup().addTo(map);
    
    pointsData.forEach(p => {{
      const [lat, lon, frp, date, conf, sat, prov, color, radius] = p;
      const circle = L.circleMarker([lat, lon], {{
        radius: radius,
        fillColor: color,
        color: '#fff',
        weight: 0.5,
        opacity: 0.8,
        fillOpacity: 0.75
      }});
      
      const popupHtml = `
        <div style="font-family:sans-serif; font-size:12px; color:#111;">
          <b style="font-size:14px; color:#ef4444;">🔥 Điểm Cháy Rừng</b><br/>
          <b>Tỉnh/Thành:</b> ${{prov}}<br/>
          <b>Ngày phát hiện:</b> ${{date}}<br/>
          <b>Tọa độ:</b> ${{lat}}, ${{lon}}<br/>
          <b>Bức xạ FRP:</b> <b style="color:#f97316;">${{frp}} MW</b><br/>
          <b>Độ tin cậy:</b> ${{conf}}<br/>
          <b>Cảm biến:</b> ${{sat}}
        </div>
      `;
      circle.bindPopup(popupHtml);
      pointGroup.addLayer(circle);
    }});

    // 2. Chart.js Config
    Chart.defaults.color = '#9ca3af';
    Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";

    // Monthly Chart
    new Chart(document.getElementById('seasonChart'), {{
      type: 'bar',
      data: {{
        labels: {json.dumps(months_labels)},
        datasets: [{{
          label: 'Số đám cháy',
          data: {json.dumps(monthly_data)},
          backgroundColor: [
            '#ef4444', '#f97316', '#f97316', '#f59e0b', '#f59e0b', '#3b82f6',
            '#10b981', '#10b981', '#10b981', '#3b82f6', '#f59e0b', '#ef4444'
          ],
          borderRadius: 6
        }}]
      }},
      options: {{
        responsive: true,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{
          y: {{ grid: {{ color: '#1f2937' }} }},
          x: {{ grid: {{ display: false }} }}
        }}
      }}
    }});

    // Yearly Chart
    new Chart(document.getElementById('yearChart'), {{
      type: 'line',
      data: {{
        labels: {json.dumps(yearly_labels)},
        datasets: [{{
          label: 'Số vụ cháy',
          data: {json.dumps(yearly_data)},
          borderColor: '#f97316',
          backgroundColor: 'rgba(249, 115, 22, 0.1)',
          fill: true,
          tension: 0.35,
          pointBackgroundColor: '#ef4444',
          pointRadius: 4
        }}]
      }},
      options: {{
        responsive: true,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{
          y: {{ grid: {{ color: '#1f2937' }} }},
          x: {{ grid: {{ display: false }} }}
        }}
      }}
    }});

    // FRP Chart
    new Chart(document.getElementById('frpChart'), {{
      type: 'doughnut',
      data: {{
        labels: {json.dumps(frp_bins)},
        datasets: [{{
          data: {json.dumps(frp_counts)},
          backgroundColor: ['#3b82f6', '#eab308', '#ea580c', '#dc2626', '#7f1d1d'],
          borderWidth: 0
        }}]
      }},
      options: {{
        responsive: true,
        plugins: {{
          legend: {{ position: 'right', labels: {{ boxWidth: 12, font: {{ size: 10 }} }} }}
        }}
      }}
    }});
  </script>
</body>
</html>
"""

    output_path.write_text(html_content, encoding="utf-8")
    print(f"[OK] Xuất thành công Interactive Dashboard: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")


def main():
    print("=" * 80)
    print(" CÔNG CỤ PHÂN TÍCH SCHEMA VÀ TRỰC QUAN HÓA TOÀN BỘ DỮ LIỆU CHÁY RỪNG")
    print("=" * 80)

    # 1. Quet du lieu diem chay
    fire_result = inspect_fire_csv()

    # 2. Quet du lieu NetCDF
    nc_result = inspect_netcdf()

    # 3. Quet du lieu GIS
    gis_result = inspect_gis()

    # 4. Sinh web HTML truc quan hoa
    if "df" in fire_result:
        report_html = WORKSPACE / "reports" / "data_visualizer.html"
        generate_interactive_html(fire_result["df"], report_html)

    print("\n" + "=" * 80)
    print(" KHẢO SÁT & XUẤT BÁO CÁO HOÀN THÀNH!")
    print(f" Mở trực tiếp trình duyệt xem bản đồ tại: file:///{WORKSPACE / 'reports' / 'data_visualizer.html'}")
    print("=" * 80)


if __name__ == "__main__":
    main()

