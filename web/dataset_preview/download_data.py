"""Download and prepare a real, reproducible ten-day Vietnam data atlas."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".deps"))

import numpy as np
import requests
from PIL import Image
from shapely.geometry import box, shape
from shapely.ops import unary_union

START = date(2026, 10, 20)
END = date(2026, 10, 29)
DAYS = [(START + timedelta(days=i)).isoformat() for i in range(10)]
LEADS = list(range(9, 34, 3))
RAW = ROOT / "raw"
PROCESSED = ROOT / "processed"
ASSETS = ROOT / "assets"
for directory in (RAW, PROCESSED, ASSETS):
    directory.mkdir(exist_ok=True)
LOCAL = threading.local()
COLORS = {
    0: (0, 0, 0, 0), 10: (25, 106, 65, 215), 20: (210, 157, 58, 215),
    30: (216, 213, 96, 215), 40: (239, 175, 151, 215), 50: (202, 67, 58, 225),
    60: (185, 184, 178, 215), 70: (235, 241, 245, 215), 80: (57, 135, 197, 185),
    90: (69, 172, 172, 215), 95: (73, 160, 117, 215), 100: (202, 178, 124, 215),
}


def log(message):
    print(message, flush=True)


def session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.headers["User-Agent"] = "WildfireDataAtlas/1.0 (educational data inspection)"
    return LOCAL.session


def get(url, **kwargs):
    for attempt in range(4):
        response = session().get(url, timeout=(20, 120), **kwargs)
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
            response.raise_for_status()
            return response
        response.close()
        time.sleep(1 + attempt * 2)
    raise RuntimeError("Request did not complete")


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def download(url, path):
    if path.exists() and path.stat().st_size > 0:
        return
    response = get(url, stream=True)
    temp = path.with_suffix(path.suffix + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temp.open("wb") as output:
        for chunk in response.iter_content(1024 * 1024):
            output.write(chunk)
    temp.replace(path)


def boundary():
    meta_url = "https://www.geoboundaries.org/api/current/gbOpen/VNM/ADM0/"
    path = RAW / "boundaries" / "vietnam_adm0.geojson"
    metadata_path = path.with_name("source.json")
    if not path.exists():
        meta = get(meta_url).json()
        download(meta["gjDownloadURL"], path)
        dump(metadata_path, meta)
    data = json.loads(path.read_text(encoding="utf-8"))
    geometry = unary_union([shape(f["geometry"]) for f in data["features"]])
    dump(PROCESSED / "boundary.json", data)
    log(f"Boundary: {len(data['features'])} feature(s), bounds {geometry.bounds}")
    return data, geometry


def worldcover(geometry):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.merge import merge

    folder = RAW / "worldcover"
    folder.mkdir(exist_ok=True)
    grid_url = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/esa_worldcover_grid.geojson"
    grid_path = folder / "tile_grid.geojson"
    download(grid_url, grid_path)
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    tiles = []
    for feature in grid["features"]:
        if not shape(feature["geometry"]).intersects(geometry):
            continue
        props = feature["properties"]
        tile = props.get("ll_tile") or props.get("tile")
        if not tile:
            raise ValueError(f"Cannot identify WorldCover tile: {list(props)}")
        name = f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
        url = f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{name}"
        tiles.append({"tile": tile, "url": url, "path": str(folder / name)})
    log(f"WorldCover: downloading {len(tiles)} native 10 m tiles")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download, item["url"], Path(item["path"])): item for item in tiles}
        for future in as_completed(futures):
            future.result()
            log(f"WorldCover: {futures[future]['tile']} ready")
    dump(folder / "sources.json", tiles)
    bounds = geometry.bounds
    # The original tiles remain at native 10 m. Only the browser preview is reduced.
    res = 0.005
    sources = [rasterio.open(item["path"]) for item in tiles]
    try:
        mosaic, transform = merge(sources, bounds=bounds, res=res, resampling=Resampling.nearest)
    finally:
        for source in sources:
            source.close()
    classes = mosaic[0].astype(np.uint8)
    height, width = classes.shape
    east = bounds[0] + width * res
    south = bounds[3] - height * res
    from rasterio.features import geometry_mask
    mask = geometry_mask([geometry.__geo_interface__], (height, width), transform, invert=True)
    classes[~mask] = 0
    with rasterio.open(PROCESSED / "worldcover_preview.tif", "w", driver="GTiff", height=height,
                       width=width, count=1, dtype="uint8", crs="EPSG:4326", transform=transform,
                       compress="lzw", nodata=0) as output:
        output.write(classes, 1)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    counts = {}
    for code, color in COLORS.items():
        selected = classes == code
        rgba[selected] = color
        if code:
            counts[str(code)] = int(np.count_nonzero(selected))
    Image.fromarray(rgba).save(ASSETS / "worldcover.png", optimize=True)
    info = {"year": 2021, "version": "v200", "native_resolution_m": 10,
            "preview_resolution_degrees": res, "preview_shape": [height, width],
            "bounds": [[south, bounds[0]], [bounds[3], east]], "class_counts_preview": counts,
            "tiles": [{"tile": item["tile"], "file": str(Path(item["path"]).relative_to(ROOT)),
                       "bytes": Path(item["path"]).stat().st_size} for item in tiles]}
    dump(PROCESSED / "worldcover.json", info)
    log(f"WorldCover: preview {width} x {height}, {len(tiles)} original tiles preserved")


def index_records(text):
    records = []
    for line in text.splitlines():
        fields = line.split(":")
        if len(fields) >= 6:
            records.append({"offset": int(fields[1]), "parameter": fields[3], "level": fields[4],
                            "step": fields[5], "line": line})
    for current, following in pairwise(records):
        current["end"] = following["offset"] - 1
    return records


def gfs_download_one(day, lead):
    stamp = day.replace("-", "")
    folder = RAW / "gfs" / day / "00"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"gfs.t00z.pgrb2.0p25.f{lead:03d}"
    url = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{stamp}/00/atmos/{name}"
    destination = folder / f"{name}.selected.grib2"
    metadata_path = destination.with_suffix(".json")
    if destination.exists() and metadata_path.exists():
        return destination
    idx_path = folder / f"{name}.idx"
    download(url + ".idx", idx_path)
    records = index_records(idx_path.read_text(encoding="utf-8"))
    needed = [("temp", "TMP", "2 m above ground"), ("rh", "RH", "2 m above ground"),
              ("u", "UGRD", "10 m above ground"), ("v", "VGRD", "10 m above ground")]
    if lead in (9, 33):
        needed.append(("precip", "APCP", "surface"))
    selected = []
    for kind, parameter, level in needed:
        candidates = [item for item in records if item["parameter"] == parameter and item["level"] == level]
        if kind == "precip":
            candidates = [item for item in candidates if item["step"].startswith("0-")]
        if not candidates:
            raise ValueError(f"Missing {kind} for {day} f{lead:03d}")
        selected.append({**candidates[0], "kind": kind})
    selected.sort(key=lambda item: item["offset"])
    temp_path = destination.with_suffix(".part")
    with temp_path.open("wb") as output:
        for item in selected:
            response = get(url, headers={"Range": f"bytes={item['offset']}-{item['end']}"}, stream=True)
            if response.status_code != 206:
                response.close()
                raise ValueError("Server did not honor HTTP Range; full global download rejected")
            length = 0
            for chunk in response.iter_content(1024 * 1024):
                output.write(chunk)
                length += len(chunk)
            if length != item["end"] - item["offset"] + 1:
                raise ValueError("Incomplete GRIB record")
    temp_path.replace(destination)
    dump(metadata_path, {"source": url, "run_time": f"{day}T00:00:00Z", "forecast_step_hours": lead,
                         "records": selected, "bytes": destination.stat().st_size})
    return destination


def gfs(geometry):
    import eccodes as ec

    work = [(day, lead) for day in DAYS for lead in LEADS]
    log(f"GFS: downloading {len(work)} forecast files, selected GRIB messages only")
    errors = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(gfs_download_one, day, lead): (day, lead) for day, lead in work}
        for count, future in enumerate(as_completed(futures), 1):
            day, lead = futures[future]
            try:
                future.result()
            except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
                errors.append({"date": day, "lead": lead, "error": str(exc)})
                log(f"GFS ERROR {day} f{lead:03d}: {exc}")
            if count % 6 == 0:
                log(f"GFS downloads: {count}/{len(work)}, errors={len(errors)}")
    if errors:
        dump(PROCESSED / "gfs_errors.json", errors)
        raise RuntimeError(f"GFS has {len(errors)} incomplete files; rerun resumes downloads")
    selected_indices = None
    grid = None
    daily = []
    for day in DAYS:
        all_fields = {name: [] for name in ("temp", "rh", "u", "v")}
        rain = {}
        for lead in LEADS:
            path = RAW / "gfs" / day / "00" / f"gfs.t00z.pgrb2.0p25.f{lead:03d}.selected.grib2"
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            with path.open("rb") as stream:
                for record in metadata["records"]:
                    message = ec.codes_grib_new_from_file(stream)
                    if message is None:
                        raise ValueError("Missing GRIB message")
                    try:
                        if selected_indices is None:
                            latitudes = ec.codes_get_array(message, "latitudes")
                            longitudes = ec.codes_get_array(message, "longitudes")
                            west, south, east, north = geometry.bounds
                            candidates = np.flatnonzero((latitudes >= south - .125) & (latitudes <= north + .125)
                                                        & (longitudes >= west - .125) & (longitudes <= east + .125))
                            selected_indices = np.array([i for i in candidates if geometry.intersects(
                                box(longitudes[i] - .125, latitudes[i] - .125,
                                    longitudes[i] + .125, latitudes[i] + .125))], dtype=int)
                            grid = [[round(float(latitudes[i]), 3), round(float(longitudes[i]), 3)] for i in selected_indices]
                            dump(PROCESSED / "gfs_grid.json", grid)
                        values = ec.codes_get_values(message)[selected_indices]
                        if not np.all(np.isfinite(values)):
                            raise ValueError("Invalid numerical weather value")
                        if record["kind"] == "precip":
                            if int(ec.codes_get(message, "startStep")) != 0:
                                raise ValueError("Expected cumulative precipitation from forecast initialization")
                            rain[lead] = values
                        else:
                            all_fields[record["kind"]].append(values)
                    finally:
                        ec.codes_release(message)
        temp = np.array(all_fields["temp"]) - 273.15
        rh = np.array(all_fields["rh"])
        wind = np.hypot(all_fields["u"], all_fields["v"])
        precip = rain[33] - rain[9]
        if np.min(precip) < -.05:
            raise ValueError("Cumulative rain decreased within one run")
        def numbers(values):
            return [round(float(value), 2) for value in values]
        item = {"date": day, "run_time": f"{day}T00:00:00Z", "forecast_leads": LEADS,
                "valid_from": f"{day}T09:00:00Z",
                "valid_to": f"{(date.fromisoformat(day) + timedelta(days=1)).isoformat()}T09:00:00Z",
                "temp": numbers(temp.mean(axis=0)), "temp_max": numbers(temp.max(axis=0)),
                "rh": numbers(rh.mean(axis=0)), "wind": numbers(wind.mean(axis=0)),
                "rain": numbers(np.maximum(precip, 0))}
        daily.append(item)
        log(f"GFS decoded: {day}, {len(grid)} Vietnam grid cells")
    dump(PROCESSED / "gfs.json", {"status": "ready", "grid": grid, "days": daily,
                                  "resolution": .25, "files": len(work)})


def firms_key():
    key = os.environ.get("FIRMS_MAP_KEY") or os.environ.get("MAP_KEY")
    for path in (ROOT / ".env", ROOT / ".env.txt", ROOT.parent.parent / ".env", ROOT.parent.parent / ".env.txt"):
        if not key and path.exists():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                match = re.match(r"\s*(?:FIRMS_MAP_KEY|MAP_KEY)\s*=\s*(.+)", line)
                if match:
                    key = match[1].strip().strip("\"'")
    return key


def firms(geometry):
    key = firms_key()
    if not key:
        dump(PROCESSED / "firms.json", {"status": "missing_key", "sensors": {}, "message": "FIRMS_MAP_KEY chưa được cung cấp."})
        log("FIRMS pending: no local MAP_KEY found")
        return
    bounds = geometry.bounds
    area = ",".join(str(round(value, 3)) for value in bounds)
    results = {}
    for sensor, source in (("snpp", "VIIRS_SNPP_NRT"), ("noaa20", "VIIRS_NOAA20_NRT")):
        folder = RAW / "firms" / sensor
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        try:
            for start in (START, START + timedelta(days=5)):
                filename = folder / f"{source}_{start.isoformat()}_5days.csv"
                if not filename.exists():
                    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{area}/5/{start.isoformat()}"
                    response = get(url)
                    text = response.text
                    if "latitude,longitude" not in text[:200]:
                        raise ValueError("FIRMS did not return the expected CSV schema; check key and source availability")
                    filename.write_text(text, encoding="utf-8")
                with filename.open(encoding="utf-8-sig", newline="") as stream:
                    rows.extend(csv.DictReader(stream))
            points = []
            seen = set()
            for row in rows:
                lat, lon = float(row["latitude"]), float(row["longitude"])
                if not geometry.covers(shape({"type": "Point", "coordinates": [lon, lat]})):
                    continue
                day = row["acq_date"]
                if not START.isoformat() <= day <= END.isoformat():
                    continue
                stamp = str(row.get("acq_time", "0")).zfill(4)
                identity = (lat, lon, day, stamp, row.get("satellite"))
                if identity in seen:
                    continue
                seen.add(identity)
                points.append({"lat": lat, "lon": lon, "date": day, "time": stamp,
                               "frp": float(row.get("frp") or 0), "confidence": row.get("confidence", ""),
                               "bright": float(row.get("bright_ti4") or 0), "daynight": row.get("daynight", ""),
                               "satellite": row.get("satellite", ""), "source": source})
            output = folder / "vietnam_10days.csv"
            if rows:
                with output.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    for row in rows:
                        lat, lon = float(row["latitude"]), float(row["longitude"])
                        if START.isoformat() <= row["acq_date"] <= END.isoformat() and geometry.covers(
                            shape({"type": "Point", "coordinates": [lon, lat]})):
                            writer.writerow(row)
            results[sensor] = {"status": "ready", "source": source, "points": points,
                               "count": len(points), "raw_rows": len(rows), "days_requested": DAYS}
            log(f"FIRMS {sensor}: {len(points)} Vietnam observations")
        except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
            safe_error = str(exc).replace(key, "[REDACTED]")
            results[sensor] = {"status": "error", "message": safe_error, "points": []}
            log(f"FIRMS {sensor}: {safe_error}")
    dump(PROCESSED / "firms.json", {"status": "ready" if all(x["status"] == "ready" for x in results.values()) else "partial",
                                    "sensors": results})


def vendor_assets():
    for url, filename in (
        ("https://unpkg.com/leaflet@1.9.4/dist/leaflet.js", "leaflet.js"),
        ("https://unpkg.com/leaflet@1.9.4/dist/leaflet.css", "leaflet.css"),
    ):
        download(url, ASSETS / filename)


def assemble():
    data = {"dates": DAYS, "start": START.isoformat(), "end": END.isoformat(),
            "built_at": datetime.now(UTC).isoformat()}
    for name in ("boundary", "worldcover", "gfs", "firms", "forests"):
        path = PROCESSED / f"{name}.json"
        data[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "pending"}
    if (ASSETS / "worldcover.png").exists():
        data["worldcover"]["image"] = "assets/worldcover.png"
    (ROOT / "data.js").write_text("window.ATLAS_DATA=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";", encoding="utf-8")
    manifest = {"period": {"start": data["start"], "end": data["end"], "date_basis": "UTC acquisition/run dates"},
                "built_at": data["built_at"], "gfs": {"status": data["gfs"].get("status"), "files": data["gfs"].get("files"),
                "grid_cells": len(data["gfs"].get("grid", []))}, "firms": {"status": data["firms"].get("status"),
                "counts": {k: v.get("count") for k, v in data["firms"].get("sensors", {}).items()}},
                "worldcover": {"tiles": len(data["worldcover"].get("tiles", [])), "year": 2021},
                "forests": {"status": data["forests"].get("status"), "count": len(data["forests"].get("features", [])),
                            "source": data["forests"].get("source"), "province_source": data["forests"].get("province_source")},
                "files": []}
    for path in RAW.rglob("*"):
        if path.is_file() and path.suffix != ".part":
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            manifest["files"].append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                                      "sha256": digest})
    dump(ROOT / "manifest.json", manifest)
    log("Browser data.js and manifest.json assembled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "static", "gfs", "firms", "assemble"), default="all")
    args = parser.parse_args()
    _, geometry = boundary()
    if args.only in ("all", "static"):
        worldcover(geometry)
        vendor_assets()
        from download_forests import prepare_forests

        prepare_forests()
    if args.only in ("all", "gfs"):
        gfs(geometry)
    if args.only in ("all", "firms"):
        firms(geometry)
    assemble()


if __name__ == "__main__":
    main()
