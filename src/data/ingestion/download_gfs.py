"""Tải dự báo GFS 0,25° run 00 UTC cho các ô rừng Việt Nam.

Chỉ tải những bản tin cần dùng bằng HTTP Range, cắt về đúng các ô trong lưới rừng rồi lưu thành
mỗi ngày một file `.npz`. GRIB toàn cầu không được lưu lại vì có thể tải lại từ NOAA theo manifest.

    python -m src.data_ingestion.download_gfs --start 2021-01-01 --end 2025-12-31 --workers 16

Bucket NOAA trên AWS chỉ có dữ liệu từ 01/01/2021.

Chạy lại sẽ bỏ qua ngày đã có. Ngày lỗi được ghi vào manifest, không bị coi là thành công.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import eccodes as ec
import numpy as np
import requests

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GFS_CELLS_DIR, GRID_GEOJSON_PATH

GRID_PATH = GRID_GEOJSON_PATH
OUT_DIR = GFS_CELLS_DIR
BASE_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{stamp}/00/atmos/gfs.t00z.pgrb2.0p25.f{lead:03d}"
FIRST_ATMOS_DAY = date(2021, 3, 23)

# Hợp đồng dự báo: phát 16:00 giờ Việt Nam (09 UTC), khoảng [+9h, +33h) của run 00 UTC.
# Giờ địa phương của các lead: 9=16h, 18=01h, 24=07h, 30=13h hôm sau, 33=16h hôm sau.
# Chọn 5 mốc này thay vì 9 mốc 3 giờ vì đường truyền chỉ khoảng 3 MB/s, vẫn bắt được đỉnh nóng và đáy ẩm.
LEADS = (9, 18, 24, 30, 33)
# tên biến -> (tham số GRIB, mức, kiểu bước thời gian, các lead cần lấy)
VARIABLES = {
    "tmp2m": ("TMP", "2 m above ground", "fcst", LEADS),
    "rh2m": ("RH", "2 m above ground", "fcst", LEADS),
    "ugrd10m": ("UGRD", "10 m above ground", "fcst", LEADS),
    "vgrd10m": ("VGRD", "10 m above ground", "fcst", LEADS),
    "gust": ("GUST", "surface", "fcst", LEADS),
    "soilw": ("SOILW", "0-0.1 m below ground", "fcst", (9,)),
    "tcdc": ("TCDC", "entire atmosphere", "instant", (18, 30)),
    "dswrf": ("DSWRF", "surface", "ave", (30,)),
}
APCP_LEADS = (9, 33)  # Lượng mưa của khoảng dự báo = APCP(0-33h) - APCP(0-9h)

_local = threading.local()


def load_cells(grid_path: Path = GRID_PATH) -> tuple[list[str], np.ndarray, np.ndarray]:
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    props = sorted((f["properties"] for f in grid["features"]), key=lambda p: p["grid_id"])
    return (
        [p["grid_id"] for p in props],
        np.array([p["lat_center"] for p in props]),
        np.array([p["lon_center"] for p in props]),
    )


def cell_indices(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Chỉ số điểm lưới GFS: 721 vĩ độ từ 90 xuống -90, 1440 kinh độ từ 0 đến 359,75."""
    rows = np.rint((90.0 - lats) * 4).astype(int)
    cols = np.rint(lons * 4).astype(int)
    return rows * 1440 + cols


def parse_idx(text: str) -> list[dict]:
    records = []
    for line in text.strip().splitlines():
        fields = line.split(":")
        records.append({"offset": int(fields[1]), "param": fields[3], "level": fields[4], "step": fields[5]})
    for current, following in zip(records, records[1:]):
        current["end"] = following["offset"] - 1
    return records


def pick_record(records: list[dict], param: str, level: str, kind: str) -> dict | None:
    """Chọn đúng bản tin. Một số biến có cả giá trị tức thời và trung bình trong cùng một file."""
    for record in records:
        # GFS v15 ghi "entire atmosphere (considered as a single layer)", v16 ghi "entire atmosphere"
        if record["param"] != param or record["level"].split(" (")[0] != level or "end" not in record:
            continue
        step = record["step"]
        if kind == "fcst" and step.endswith("hour fcst"):
            return record
        if kind == "instant" and step.endswith("hour fcst") and "ave" not in step:
            return record
        if kind == "ave" and "ave fcst" in step:
            return record
        if kind == "acc" and step.startswith("0-") and "acc" in step:
            return record
    # GFS v15 chỉ có mây dạng trung bình theo khoảng, nên dùng giá trị đó khi không có tức thời
    if kind == "instant":
        return pick_record(records, param, level, "ave")
    return None


def http_get(url: str, headers: dict | None = None) -> bytes:
    session = getattr(_local, "session", None)
    if session is None:
        session = _local.session = requests.Session()
        session.headers["User-Agent"] = "pbl6-wildfire-gfs/0.1"
    for attempt in range(5):
        try:
            response = session.get(url, headers=headers, timeout=(20, 120))
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(str(response.status_code))
            response.raise_for_status()
            return response.content
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_values(url: str, record: dict, indices: np.ndarray, verify: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    data = http_get(url, {"Range": f"bytes={record['offset']}-{record['end']}"})
    if len(data) != record["end"] - record["offset"] + 1:
        raise ValueError(f"Bản tin không đủ byte: {record}")
    message = ec.codes_new_from_message(data)
    try:
        values = ec.codes_get_values(message)
        if values.size != 721 * 1440:
            raise ValueError(f"Lưới GFS không đúng kích thước: {values.size}")
        if verify is not None:
            lats, lons = ec.codes_get_array(message, "latitudes"), ec.codes_get_array(message, "longitudes")
            if not (np.allclose(lats[indices], verify[0]) and np.allclose(lons[indices], verify[1])):
                raise ValueError("Chỉ số ô không khớp với tọa độ GFS")
        cropped = values[indices].astype(np.float32)
        # GRIB dùng 9999 cho ô không có giá trị, ví dụ độ ẩm đất trên mặt nước
        cropped[cropped >= 9998] = np.nan
        return cropped
    finally:
        ec.codes_release(message)


def download_day(day: date, indices: np.ndarray, out_dir: Path, verify=None) -> dict:
    stamp = day.strftime("%Y%m%d")
    path = out_dir / f"{day.isoformat()}.npz"
    arrays: dict[str, list[np.ndarray]] = {name: [] for name in VARIABLES}
    apcp: dict[int, np.ndarray] = {}
    missing: list[str] = []
    total_bytes = 0
    for lead in LEADS:
        # Trước 23/03/2021 (GFS v15), file nằm ngay trong thư mục 00, chưa có thư mục atmos
        url = BASE_URL.format(stamp=stamp, lead=lead)
        if day < FIRST_ATMOS_DAY:
            url = url.replace("/00/atmos/", "/00/")
        records = parse_idx(http_get(url + ".idx").decode("utf-8"))
        wanted = [(name, spec[:3]) for name, spec in VARIABLES.items() if lead in spec[3]]
        if lead in APCP_LEADS:
            wanted.append(("apcp", ("APCP", "surface", "acc")))
        for name, (param, level, kind) in wanted:
            record = pick_record(records, param, level, kind)
            if record is None:
                missing.append(f"{name}@f{lead:03d}")
                continue
            total_bytes += record["end"] - record["offset"] + 1
            values = fetch_values(url, record, indices, verify)
            if name == "apcp":
                apcp[lead] = values
            else:
                arrays[name].append(values)
    if missing:
        raise ValueError(f"Thiếu biến: {missing}")
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, apcp_window=np.maximum(apcp[33] - apcp[9], 0), **{k: np.stack(v) for k, v in arrays.items()})
    temp.replace(path)
    return {"date": day.isoformat(), "bytes": total_bytes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_ids, lats, lons = load_cells()
    indices = cell_indices(lats, lons)
    (out_dir / "cells.json").write_text(json.dumps({"grid_id": grid_ids, "leads": LEADS}), encoding="utf-8")

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    todo = [day for day in days if not (out_dir / f"{day.isoformat()}.npz").exists()]
    print(f"Tổng {len(days)} ngày, còn {len(todo)} ngày cần tải", flush=True)

    # Ngày đầu tiên kiểm tra chỉ số ô với tọa độ thật trong GRIB
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"done": {}, "errors": {}}
    verify = (lats, lons)
    started = time.time()
    done_bytes = 0
    # Dùng tiến trình riêng vì ecCodes không an toàn khi giải mã song song trong nhiều luồng
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_day, day, indices, out_dir, verify if i == 0 else None): day for i, day in enumerate(todo)}
        for count, future in enumerate(as_completed(futures), 1):
            day = futures[future].isoformat()
            try:
                result = future.result()
                manifest["done"][day] = result["bytes"]
                manifest["errors"].pop(day, None)
                done_bytes += result["bytes"]
            except Exception as exc:  # Ghi lại mọi lỗi của ngày đó rồi đi tiếp, lần chạy sau sẽ thử lại
                manifest["errors"][day] = str(exc)[:300]
                print(f"LỖI {day}: {exc}", flush=True)
            if count % 10 == 0 or count == len(todo):
                elapsed = time.time() - started
                rate = done_bytes / 1e6 / max(elapsed, 1)
                eta = (len(todo) - count) * elapsed / count / 60
                print(f"{count}/{len(todo)} ngày, {done_bytes/1e9:.1f} GB, {rate:.1f} MB/s, còn khoảng {eta:.0f} phút, lỗi {len(manifest['errors'])}", flush=True)
                manifest_path.write_text(json.dumps(manifest, indent=0), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=0), encoding="utf-8")
    print(f"Xong. Thành công {len(manifest['done'])} ngày, lỗi {len(manifest['errors'])} ngày", flush=True)


if __name__ == "__main__":
    main()
