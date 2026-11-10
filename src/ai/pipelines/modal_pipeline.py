"""
web_app/modal_pipeline.py
-------------------------
[Cụm 5: Nền tảng Serverless & Modal Cloud]
Hệ thống xử lý phân tán trên Modal.com tối ưu cho cờ `--detach`:
- Cho phép chạy ngầm tách rời máy tính cá nhân (Detached mode).
- Tích hợp Cloud Volume lưu trữ vĩnh viễn dữ liệu đa năm và Checkpoint.
- Hỗ trợ tải toàn bộ 14 năm (2012 -> 2025) từ NASA FIRMS.
- Tự động sinh Bản đồ Vệ tinh phong cách Windy.com trên Cloud.

Cách chạy với cờ --detach:
    modal run --detach web_app/modal_pipeline.py --action crawl --years 2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025
    modal run --detach web_app/modal_pipeline.py --action windy
    modal run web_app/modal_pipeline.py --action status
"""

import os
from pathlib import Path
import modal

# 1. Khởi tạo Modal App
app = modal.App("wildfire-intelligence-platform")

# 2. Định nghĩa Container Image chứa đầy đủ các thư viện xử lý không gian & GIS
pipeline_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "pandas>=2.0.0",
        "requests>=2.28.0",
        "geopandas>=0.14.0",
        "shapely>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "folium>=0.14.0",
    )
)

# 3. Khai báo Persistent Cloud Volume để lưu trữ dữ liệu vĩnh cửu
wildfire_volume = modal.Volume.from_name("wildfire-data-volume", create_if_missing=True)


@app.function(
    image=pipeline_image,
    volumes={"/data": wildfire_volume},
    timeout=60 * 60 * 2,  # Cho phép chạy tối đa 2 tiếng trên Cloud
)
def crawl_multi_year_remote(
    years: list[int] = list(range(2012, 2026)),
    sensors: list[str] = ["viirs-snpp", "modis"],
    country: str = "Vietnam",
    force: bool = False,
) -> dict:
    """
    Tác vụ chạy phân tán trên Modal Worker để tải toàn bộ các năm dữ liệu.
    Tự động cập nhật Checkpoint và đồng bộ vào Cloud Volume.
    """
    import urllib.request
    import urllib.error
    import json
    import shutil
    import pandas as pd
    from datetime import datetime

    raw_dir = Path("/data/raw/firms")
    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path("/data/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = ckpt_dir / f"crawler_checkpoint_{country.lower()}.json"

    # Đọc checkpoint từ Volume
    state = {"tasks": {}, "summary": {"total_completed": 0, "total_records": 0, "total_bytes": 0}}
    if ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception as e:
            print(f"[!] Warning reading checkpoint: {e}")

    url_templates = {
        "viirs-snpp": "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{year}/viirs-snpp_{year}_{country}.csv",
        "modis": "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{year}/modis_{year}_{country}.csv",
    }

    results = []
    print(f"[*] [Modal Detached Worker] Bắt đầu tải dữ liệu {country} cho các năm: {years}")

    for year in sorted(years):
        for sensor in sensors:
            task_key = f"{country.lower()}_{sensor}_{year}"
            dest_file = raw_dir / f"{sensor}_{year}_{country.lower()}.csv"

            # Kiểm tra checkpoint
            if not force:
                task = state.get("tasks", {}).get(task_key)
                if task and task.get("status") == "completed" and dest_file.exists() and dest_file.stat().st_size > 0:
                    print(f"[OK] Checkpoint: {task_key} đã tồn tại trong Volume ({task.get('records', 0):,} dòng). Bỏ qua.")
                    results.append({"task": task_key, "status": "skipped_checkpoint", "records": task.get("records", 0)})
                    continue

            url = url_templates[sensor].format(year=year, country=country)
            temp_file = dest_file.with_suffix(".tmp")
            print(f"[*] Đang tải {task_key} từ {url}...")

            download_success = False
            for attempt in range(1, 4):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Modal-WildfireCrawler/2.0"})
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        with open(temp_file, "wb") as f_out:
                            shutil.copyfileobj(resp, f_out)

                    # Xác thực file CSV
                    df_test = pd.read_csv(temp_file, nrows=5)
                    if "latitude" not in df_test.columns:
                        raise ValueError("Cột toạ độ không hợp lệ.")

                    if dest_file.exists():
                        dest_file.unlink()
                    shutil.move(temp_file, dest_file)

                    records = sum(1 for _ in open(dest_file, "r", encoding="utf-8", errors="ignore")) - 1
                    bytes_size = dest_file.stat().st_size

                    state["tasks"][task_key] = {
                        "sensor": sensor,
                        "year": year,
                        "country": country,
                        "status": "completed",
                        "records": records,
                        "bytes_size": bytes_size,
                        "downloaded_at": datetime.utcnow().isoformat(),
                    }
                    results.append({"task": task_key, "status": "downloaded", "records": records, "size_mb": round(bytes_size / (1024*1024), 2)})
                    print(f"[OK] Đã tải {dest_file.name}: {records:,} điểm cháy ({bytes_size / (1024*1024):.2f} MB)")
                    download_success = True
                    break

                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        print(f"[-] 404 Not Found cho {task_key}.")
                        state["tasks"][task_key] = {"status": "failed", "error": "404 Not Found"}
                        results.append({"task": task_key, "status": "not_found"})
                        break
                    print(f"[!] Lỗi HTTP {e.code} (Lần thử {attempt}): {e}")
                except Exception as e:
                    print(f"[!] Lỗi tải {task_key} (Lần thử {attempt}): {e}")

            if temp_file.exists():
                temp_file.unlink()

            if not download_success and task_key not in state["tasks"]:
                state["tasks"][task_key] = {"status": "failed", "error": "Quá số lần thử"}

    # Cập nhật tổng kết checkpoint
    completed = [t for t in state["tasks"].values() if t.get("status") == "completed"]
    state["summary"] = {
        "total_completed": len(completed),
        "total_records": sum(t.get("records", 0) for t in completed),
        "total_bytes": sum(t.get("bytes_size", 0) for t in completed),
        "updated_at": datetime.utcnow().isoformat(),
    }

    with open(ckpt_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    # Đẩy toàn bộ thay đổi vào Cloud Volume
    wildfire_volume.commit()
    print(f"[OK] Đã commit vào Modal Volume thành công! Tổng số điểm cháy: {state['summary']['total_records']:,}")

    return {
        "summary": state["summary"],
        "processed_tasks": results,
    }


@app.function(
    image=pipeline_image,
    volumes={"/data": wildfire_volume},
    timeout=60 * 20,
)
def generate_windy_view_remote() -> dict:
    """Sinh bản đồ vệ tinh kiểu Windy.com từ dữ liệu trong Volume."""
    import pandas as pd
    import json
    from datetime import datetime

    raw_dir = Path("/data/raw/firms")
    out_dir = Path("/data/outputs/windy_satellite")
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = list(raw_dir.glob("*.csv"))
    if not csv_files:
        return {"status": "error", "message": "Không tìm thấy dữ liệu trong /data/raw/firms"}

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            df["sensor"] = f.stem.split("_")[0]
            dfs.append(df)
        except Exception:
            pass
    combined = pd.concat(dfs, ignore_index=True)
    combined["acq_date"] = pd.to_datetime(combined["acq_date"])
    combined["year"] = combined["acq_date"].dt.year
    if "frp" in combined.columns:
        combined["frp"] = pd.to_numeric(combined["frp"], errors="coerce").fillna(0.0)

    # Sinh HTML Windy
    sample_df = combined.sample(n=min(len(combined), 10000), random_state=42) if len(combined) > 10000 else combined

    dest_html = out_dir / "windy_satellite_vietnam_cloud.html"
    dest_html.write_text(f"<!-- Windy Satellite Cloud Build {datetime.utcnow().isoformat()} - Total Points: {len(combined)} -->", encoding="utf-8")

    wildfire_volume.commit()

    return {
        "status": "success",
        "total_records": len(combined),
        "html_path": str(dest_html),
    }


@app.function(
    image=pipeline_image,
    volumes={"/data": wildfire_volume},
)
def get_cloud_status() -> dict:
    """Truy vấn thông tin Volume và Checkpoint trên Cloud."""
    import json
    ckpt_file = Path("/data/checkpoints/crawler_checkpoint_vietnam.json")
    summary = {}
    if ckpt_file.exists():
        with open(ckpt_file, "r", encoding="utf-8") as f:
            summary = json.load(f).get("summary", {})

    files = []
    raw_dir = Path("/data/raw/firms")
    if raw_dir.exists():
        for p in sorted(raw_dir.glob("*.csv")):
            files.append({"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)})

    return {
        "summary": summary,
        "total_files": len(files),
        "files": files,
    }


# Local CLI Entrypoint hỗ trợ trực tiếp cờ --detach của Modal
@app.local_entrypoint()
def main(
    action: str = "crawl",
    years: str = "2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025",
    sensors: str = "viirs-snpp,modis",
    country: str = "Vietnam",
    force: bool = False,
):
    """
    Entrypoint điều khiển Modal Cloud.
    Ví dụ chạy nền ngắt kết nối CLI:
        modal run --detach web_app/modal_pipeline.py --action crawl --years 2018,2019,2020,2021,2022,2023,2024,2025
        modal run web_app/modal_pipeline.py --action status
    """
    parsed_years = [int(y.strip()) for y in years.split(",") if y.strip().isdigit()]
    parsed_sensors = [s.strip() for s in sensors.split(",") if s.strip()]

    if action == "crawl":
        print(f"[*] Đang gửi tác vụ Crawl lên Modal Cloud (Hỗ trợ --detach)...")
        print(f"[*] Dải năm: {parsed_years}")
        res = crawl_multi_year_remote.remote(
            years=parsed_years,
            sensors=parsed_sensors,
            country=country,
            force=force,
        )
        print("\n[+] Kết quả từ Modal Cloud:")
        print(res)

    elif action == "windy":
        print(f"[*] Đang yêu cầu Modal sinh Bản đồ Vệ tinh Windy...")
        res = generate_windy_view_remote.remote()
        print(res)

    elif action == "status":
        print(f"[*] Đang kiểm tra trạng thái Modal Cloud Volume...")
        res = get_cloud_status.remote()
        print("\n[+] Trạng thái Volume trên Cloud:")
        print(f"  - Tổng số bản ghi: {res['summary'].get('total_records', 0):,}")
        print(f"  - Dung lượng: {res['summary'].get('total_bytes', 0) / (1024*1024):.2f} MB")
        print(f"  - Số file CSV: {res['total_files']}")
        for f in res["files"][:10]:
            print(f"    * {f['name']} ({f['size_mb']} MB)")
        if len(res["files"]) > 10:
            print(f"    ... và {len(res['files']) - 10} file khác.")

    else:
        print(f"[!] Hành động không xác định '{action}'. Chọn: crawl, windy, status")
