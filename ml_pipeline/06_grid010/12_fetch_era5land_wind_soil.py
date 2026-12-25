"""Grid 0.1° v4 — download ERA5-Land fields missing from the cube and map them to the 2,793 cells. Local CPU / I/O.

  * wind: 10m_u/v_component_of_wind at 06 and 09 UTC (= 13h / 16h Vietnam, same steps as cube wind13/wind16)
  * deep soil water: volumetric_soil_water_layer_2 (7–28 cm) and _3 (28–100 cm) at 00 UTC (= 07h VN, like swvl1)
Years 2011–2026 (cube starts 2011-01-01). One CDS request per year and field group (≈1.5k fields, ≈40 MB).
Key: ERA5_API in the repo's .env (never printed, never written elsewhere).

Outputs
  data/v4/raw/era5_land_wind0609/era5_land_wind_<year>.nc, data/v4/raw/era5_land_soil00/era5_land_soil_<year>.nc
  data/v4/cube/extra/{u13,v13,u16,v16,swvl2,swvl3}.npy  float32 [n_days, n_cells] on the cube's dates
Sanity check: hypot(u13, v13)·3.6 must reproduce the cube's wind13 (correlation ≈ 1).
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/12_fetch_era5land_wind_soil.py [--workers 4] [--build-only]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.config import V4_CUBE, V4_RAW  # noqa: E402

AREA = [24, 102, 8, 110]  # N, W, S, E
GROUPS = {
    "wind": (["10m_u_component_of_wind", "10m_v_component_of_wind"], ["06:00", "09:00"], V4_RAW / "era5_land_wind0609"),
    "soil": (["volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3"], ["00:00"], V4_RAW / "era5_land_soil00"),
}
YEARS = range(2011, 2027)
LAST = date(2026, 12, 10)  # cube last date
EXTRA = V4_CUBE / "extra"


def load_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("ERA5_API") and "=" in line:
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("ERA5_API not found in .env")


def chunks(year: int) -> list[tuple[str, list[str], list[str]]]:
    """(file tag, months, days); the last (open) year stops exactly at LAST so no unpublished date is requested."""
    alld = [f"{x:02d}" for x in range(1, 32)]
    if year < LAST.year:
        return [(str(year), [f"{m:02d}" for m in range(1, 13)], alld)]
    out = [(f"{year}a", [f"{m:02d}" for m in range(1, LAST.month)], alld)] if LAST.month > 1 else []
    return out + [(f"{year}b", [f"{LAST.month:02d}"], [f"{x:02d}" for x in range(1, LAST.day + 1)])]


def job(group: str, tag: str, months: list[str], days: list[str], key: str) -> str:
    import cdsapi

    variables, times, d = GROUPS[group]
    out = d / f"era5_land_{group}_{tag}.nc"
    if out.is_file():
        return f"SKIP {out.name}"
    d.mkdir(parents=True, exist_ok=True)
    req = {"variable": variables, "year": tag[:4], "month": months, "day": days, "time": times,
           "data_format": "netcdf", "download_format": "unarchived", "area": AREA}
    tmp = out.with_suffix(".part")
    for attempt in range(1, 7):
        try:
            t0 = time.time()
            cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=key, quiet=True, progress=False).retrieve(
                "reanalysis-era5-land", req, str(tmp))
            tmp.replace(out)
            return f"OK {out.name} {out.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s"
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).replace(key, "***")[:200]
            print(f"  retry {attempt} {out.name}: {msg}", flush=True)
            time.sleep(60 * attempt)
    return f"FAIL {out.name}"


def build() -> None:
    from vnfire.features.samples import FeatureStore
    from vnfire.ingest.era5_cube import CellSampler, _open_nc
    import tempfile

    S = FeatureStore(mmap=True)
    dates = pd.DatetimeIndex(S.dates)
    EXTRA.mkdir(parents=True, exist_ok=True)
    spec = {"wind": {"u10": ((6, "u13"), (9, "u16")), "v10": ((6, "v13"), (9, "v16"))},
            "soil": {"swvl2": ((0, "swvl2"),), "swvl3": ((0, "swvl3"),)}}
    for group, (_, _, d) in GROUPS.items():
        frames: dict[str, list[pd.DataFrame]] = {}
        sampler = None
        for p in sorted(d.glob("*.nc")):
            with tempfile.TemporaryDirectory() as td:
                ds = _open_nc(p, td)
            times = pd.DatetimeIndex(ds["time"].values)
            for v in spec[group]:
                arr = ds[v].values.astype(np.float32)
                if sampler is None:
                    sampler = CellSampler(ds["latitude"].values, ds["longitude"].values, np.isfinite(arr[0]))
                frames.setdefault(v, []).append(pd.DataFrame(sampler(arr), index=times))
        for v, outs in spec[group].items():
            df = pd.concat(frames[v]).sort_index()
            df = df[~df.index.duplicated(keep="last")]
            for hour, name in outs:
                a = df.reindex(dates + pd.Timedelta(hours=hour)).to_numpy(np.float32)
                miss = np.isnan(a).all(1)
                a = pd.DataFrame(a).ffill().bfill().to_numpy(np.float32)
                np.save(EXTRA / f"{name}.npy", a)
                print(f"[build] {name}: {a.shape}, missing days filled {int(miss.sum())}", flush=True)
    u, v = np.load(EXTRA / "u13.npy"), np.load(EXTRA / "v13.npy")
    w = np.asarray(S.F["wind13"], dtype=np.float32)
    sp = np.hypot(u, v) * 3.6
    m = np.isfinite(w) & np.isfinite(sp)
    print(f"[check] corr(hypot(u13,v13)*3.6, cube wind13) = {np.corrcoef(sp[m], w[m])[0, 1]:.4f}; "
          f"mean {sp[m].mean():.2f} vs {w[m].mean():.2f} km/h", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    if not a.build_only:
        key = load_key()
        jobs = [(g, *c) for y in YEARS for c in chunks(y) for g in GROUPS]
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for r in ex.map(lambda j: job(*j, key), jobs):
                print("[fetch]", r, flush=True)
    build()
    print("[era5] DONE", flush=True)


if __name__ == "__main__":
    main()
