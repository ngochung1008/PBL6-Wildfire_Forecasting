"""Grid 0.1° v4 — real Open-Meteo forecasts (Previous Runs API, issued 1–3 days ahead) of wind DIRECTION and cloud
at satellite overpass for the same 64 cells as v3 (data/v4/interim/nwp/v3_cells.csv). Local CPU / I/O, free tier.

Hourly (Asia/Ho_Chi_Minh): wind_speed_10m (m/s), wind_direction_10m (°, FROM), cloud_cover (%).
Daily per lead, for each Vietnam date D (definitions match the ERA5-Land extra cube of 12_fetch_era5land_wind_soil.py):
  u13, v13, u16, v16   wind components (m/s, toward east / north) at 13h and 16h  ← u = -s·sin(dir), v = -s·cos(dir)
  cc13                 total cloud at 13h (VIIRS day overpass ≈ 13:30)
  cc01                 total cloud at 01h of D (VIIRS night overpass ≈ 01:30)
  cc_day               mean total cloud 08–16h
Periods 2024-01-01 → 2026-12-10, quarterly requests (9 hourly fields → ≈6.5 weighted calls each; ≈5k in total).
Output: data/v4/interim/nwp/openmeteo_prevruns_v4_wind_cloud_64cells.parquet (+ parts cache parts_v4/).
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/06c_fetch_openmeteo_wind_cloud.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.config import open_meteo  # noqa: E402
from vnfire.features.nwp_error import PREV_URL  # noqa: E402

NWP_DIR = ROOT / "data" / "v4" / "interim" / "nwp"
PARTS = NWP_DIR / "parts_v4"
OUT = NWP_DIR / "openmeteo_prevruns_v4_wind_cloud_64cells.parquet"
LEADS = (1, 2, 3)
PERIOD = ("2024-01-01", "2026-12-10")
HOURLY = ["wind_speed_10m", "wind_direction_10m", "cloud_cover"]  # cloud_cover_low is empty in Previous Runs
SLEEP_S = 4.0  # ≈7.8 weighted calls/request, ~9 s/request incl. latency → ≈3.1k weighted calls/hour (< 5k)


def fetch(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(f"{v}_previous_day{k}" for v in HOURLY for k in LEADS),
              "start_date": start, "end_date": end, "timezone": "Asia/Ho_Chi_Minh", "wind_speed_unit": "ms"}
    for attempt in range(10):
        try:
            r = requests.get(*open_meteo(PREV_URL, params), timeout=300)
        except requests.exceptions.RequestException:
            time.sleep(30 * (attempt + 1))
            continue
        if r.status_code == 429:
            print(f"    429 rate limit, waiting {90 * (attempt + 1)} s", flush=True)
            time.sleep(90 * (attempt + 1))
            continue
        r.raise_for_status()
        df = pd.DataFrame(r.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        return df
    raise RuntimeError("Open-Meteo: too many retries")


def daily(df: pd.DataFrame, suf: str) -> pd.DataFrame:
    t = df["time"]
    day = t.dt.normalize()
    s = df[f"wind_speed_10m{suf}"].astype(float)
    rad = np.deg2rad(df[f"wind_direction_10m{suf}"].astype(float))
    u, v = -s * np.sin(rad), -s * np.cos(rad)
    cc = df[f"cloud_cover{suf}"].astype(float)

    def at(x: pd.Series, hour: int) -> pd.Series:
        m = t.dt.hour == hour
        return pd.Series(x[m].to_numpy(), index=day[m].to_numpy())

    m = t.dt.hour.between(8, 16)
    out = pd.DataFrame({"u13": at(u, 13), "v13": at(v, 13), "u16": at(u, 16), "v16": at(v, 16),
                        "cc13": at(cc, 13), "cc01": at(cc, 1)})
    g = cc[m].groupby(day[m])
    out["cc_day"] = g.mean().where(g.count() >= 6)
    return out


def one(c, a: pd.Timestamp, b: pd.Timestamp) -> tuple[pd.DataFrame, bool]:
    pp = PARTS / f"{c.cell_idx}_{a.date()}.parquet"
    if pp.is_file():
        return pd.read_parquet(pp), False
    raw = fetch(float(c.lat_center), float(c.lon_center), str(a.date()), str((b - pd.Timedelta(days=1)).date()))
    parts = []
    for k in LEADS:
        d = daily(raw, f"_previous_day{k}")
        d = d[(d.index >= a) & (d.index < b)]
        d.index.name = "date"
        d = d.reset_index()
        d["lead"], d["cell_idx"] = k, int(c.cell_idx)
        parts.append(d)
    chunk = pd.concat(parts, ignore_index=True)
    chunk.to_parquet(pp, index=False)
    time.sleep(SLEEP_S)
    return chunk, True


def main() -> None:
    import argparse
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)  # Dec 2026: ~3.5 min/request and 429s with 6 threads
    ap.add_argument("--end", default=PERIOD[1], help="last date; 2024-12-31 = only the error-pool year")
    args = ap.parse_args()
    t_start = time.time()
    PARTS.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(NWP_DIR / "v3_cells.csv")
    # round-robin over regions: if the fetch is stopped early, the finished cells are still balanced across regions
    cells["_rr"] = cells.groupby("region").cumcount()
    cells = cells.sort_values(["_rr", "region"]).drop(columns="_rr").reset_index(drop=True)
    edges = list(pd.date_range(PERIOD[0], args.end, freq="QS")) + [pd.Timestamp(args.end) + pd.Timedelta(days=1)]
    tasks = [(c, a, b) for _, c in cells.iterrows() for a, b in zip(edges[:-1], edges[1:])]
    frames, n_req, done = [], 0, 0
    with ThreadPoolExecutor(args.threads) as ex:
        futs = [ex.submit(one, *t) for t in tasks]
        for f in as_completed(futs):
            chunk, fetched = f.result()
            frames.append(chunk)
            n_req += fetched
            done += 1
            if fetched and n_req % 12 == 0:
                print(f"[fetch] {done}/{len(tasks)} parts · {n_req} requests · {time.time() - t_start:.0f}s", flush=True)
    out = pd.concat(frames, ignore_index=True).sort_values(["cell_idx", "lead", "date"])
    out["date"] = pd.to_datetime(out["date"])
    out_path = OUT if args.end == PERIOD[1] else OUT.with_name(OUT.stem + f"_to{args.end}.parquet")
    out.to_parquet(out_path, index=False)
    cols = ["u13", "v13", "u16", "v16", "cc13", "cc01", "cc_day"]
    summ = {"cells": int(out["cell_idx"].nunique()), "rows": int(len(out)), "requests": n_req,
            "nan_frac": {c: round(float(out[c].isna().mean()), 4) for c in cols},
            "date_range": [str(out["date"].min().date()), str(out["date"].max().date())], "elapsed_s": round(time.time() - t_start)}
    out_path.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(f"[fetch] DONE -> {out_path}\n{summ}", flush=True)


if __name__ == "__main__":
    main()
