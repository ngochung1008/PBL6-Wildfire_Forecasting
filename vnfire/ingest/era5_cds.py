"""Download the ERA5-Land fields the legacy pipeline was missing (Copernicus CDS, needs ~/.cdsapirc).

Why: the legacy files only contain 06:00 and 09:00 UTC. ERA5-Land precipitation is accumulated from 00 UTC,
so the legacy ``rain_mm`` only covered 07:00–16:00 Vietnam time and missed evening/night rain.

This module fetches, for every day, the 00:00 UTC step:
  * ``tp``    at 00 UTC of day D = total precipitation of UTC day D-1 (= 07:00 VN of D-1 -> 07:00 VN of D)
  * ``swvl1`` volumetric soil water layer 1 (0–7 cm) — strong fuel-dryness signal
  * ``t2m``, ``d2m`` at 07:00 VN — morning minimum temperature / maximum humidity

and, for the most recent months that the legacy archive lacks, the 06/09 UTC steps as well.

Usage:
    python -m vnfire.ingest.era5_cds --years 2000-2026 --workers 4
    python -m vnfire.ingest.era5_cds --recent   # refresh the current + previous month (daily ops)
"""

from __future__ import annotations

import argparse
import calendar
import concurrent.futures as cf
import time
from datetime import date, timedelta
from pathlib import Path

from vnfire.config import V4_RAW, today_vn

AREA = [24, 102, 8, 110]  # N, W, S, E
VARS_00 = ["total_precipitation", "volumetric_soil_water_layer_1", "2m_temperature", "2m_dewpoint_temperature"]
VARS_0609 = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation",
    "surface_solar_radiation_downwards",
]
OUT_00 = V4_RAW / "era5_land_00utc"
OUT_0609 = V4_RAW / "era5_land_0609utc"
ERA5_LAND_LATENCY_DAYS = 6


def _days(year: int, month: int, last: date) -> list[str]:
    n = calendar.monthrange(year, month)[1]
    return [f"{d:02d}" for d in range(1, n + 1) if date(year, month, d) <= last]


def _client(cdsapi):
    """~/.cdsapirc locally; on Modal the user's existing secret provides CDS_URL/CDS_KEY (or CDSAPI_URL/CDSAPI_KEY)."""
    import os

    url = os.environ.get("CDSAPI_URL") or os.environ.get("CDS_URL")
    key = os.environ.get("CDSAPI_KEY") or os.environ.get("CDS_KEY")
    if url and key:
        return cdsapi.Client(url=url, key=key, quiet=True, progress=False)
    return cdsapi.Client(quiet=True, progress=False)


def has_credentials() -> bool:
    import os

    return bool(os.environ.get("CDSAPI_KEY") or os.environ.get("CDS_KEY")) or (Path.home() / ".cdsapirc").is_file()


def _retrieve(req: dict, out: Path, retries: int = 8) -> str:
    import cdsapi

    out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.with_suffix(".lock")
    if out.is_file() and not out.name.endswith(f"_{today_vn().year}_{today_vn().month:02d}.nc"):
        return f"SKIP {out.name} (exists)"
    try:
        fd = lock.open("x")  # another worker process already owns this file
        fd.close()
    except FileExistsError:
        return f"SKIP {out.name} (locked by another process)"
    tmp = out.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            c = _client(cdsapi)
            c.retrieve("reanalysis-era5-land", req, str(tmp))
            tmp.replace(out)
            lock.unlink(missing_ok=True)
            return f"OK {out.name}"
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)[:300]
            if attempt == retries:
                lock.unlink(missing_ok=True)
                return f"FAIL {out.name}: {msg}"
            time.sleep(90 * attempt)  # CDS allows few queued jobs per user -> back off
    lock.unlink(missing_ok=True)
    return f"FAIL {out.name}"


def build_jobs(years: list[int], include_0609_after: date | None = None) -> list[tuple[dict, Path]]:
    last = today_vn() - timedelta(days=ERA5_LAND_LATENCY_DAYS)
    jobs: list[tuple[dict, Path]] = []
    for y in years:
        if y > last.year:
            continue
        # 00 UTC: tp of day D-1 is stored at D 00:00 -> also fetch Jan 1 of the following year.
        if y < last.year:
            out = OUT_00 / f"era5_land_00utc_{y}.nc"
            if not out.is_file():
                req = {
                    "variable": VARS_00,
                    "year": str(y),
                    "month": [f"{m:02d}" for m in range(1, 13)],
                    "day": [f"{d:02d}" for d in range(1, 32)],
                    "time": ["00:00"],
                    "data_format": "netcdf",
                    "download_format": "unarchived",
                    "area": AREA,
                }
                jobs.append((req, out))
        else:
            for m in range(1, last.month + 1):
                out = OUT_00 / f"era5_land_00utc_{y}_{m:02d}.nc"
                is_open_month = (y, m) == (last.year, last.month)
                if out.is_file() and not is_open_month:
                    continue
                req = {
                    "variable": VARS_00,
                    "year": str(y),
                    "month": f"{m:02d}",
                    "day": _days(y, m, last),
                    "time": ["00:00"],
                    "data_format": "netcdf",
                    "download_format": "unarchived",
                    "area": AREA,
                }
                jobs.append((req, out))
    if include_0609_after is not None:
        d0 = include_0609_after
        y, m = d0.year, d0.month
        while date(y, m, 1) <= last:
            out = OUT_0609 / f"era5_land_0609utc_{y}_{m:02d}.nc"
            is_open_month = (y, m) == (last.year, last.month)
            if not out.is_file() or is_open_month:
                req = {
                    "variable": VARS_0609,
                    "year": str(y),
                    "month": f"{m:02d}",
                    "day": _days(y, m, last),
                    "time": ["06:00", "09:00"],
                    "data_format": "netcdf",
                    "download_format": "unarchived",
                    "area": AREA,
                }
                jobs.append((req, out))
            m += 1
            if m == 13:
                y, m = y + 1, 1
    return jobs


def run(years: list[int], workers: int, include_0609_after: date | None, reverse: bool = False) -> list[str]:
    jobs = build_jobs(years, include_0609_after)
    if reverse:
        jobs = jobs[::-1]
    print(f"[ERA5 CDS] {len(jobs)} requests queued (workers={workers})", flush=True)
    results: list[str] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_retrieve, req, out): out for req, out in jobs}
        for f in cf.as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"[ERA5 CDS] {r}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2000-2026")
    ap.add_argument("--workers", type=int, default=1, help="CDS rejects many queued jobs; keep 1")
    ap.add_argument("--recent", action="store_true", help="only current+previous month (00 and 06/09 UTC)")
    ap.add_argument("--reverse", action="store_true", help="process newest requests first (run a 2nd process)")
    ap.add_argument("--with-0609-after", default="2026-11-01", help="also fetch 06/09 UTC from this date")
    a = ap.parse_args()
    if a.recent:
        t = today_vn()
        years = sorted({t.year, (t.replace(day=1) - timedelta(days=1)).year})
        start = (t.replace(day=1) - timedelta(days=1)).replace(day=1)
        run(years, a.workers, start)
        return
    y0, y1 = (int(x) for x in a.years.split("-"))
    after = date.fromisoformat(a.with_0609_after) if a.with_0609_after else None
    run(list(range(y0, y1 + 1)), a.workers, after, reverse=a.reverse)


if __name__ == "__main__":
    main()
