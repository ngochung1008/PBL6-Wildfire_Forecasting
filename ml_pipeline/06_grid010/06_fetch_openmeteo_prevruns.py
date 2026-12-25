"""Grid 0.1° — fetch archived REAL operational forecasts (Open-Meteo Previous Runs API) for v3. Local CPU, I/O only.

Why: v2 used forecast errors measured on 16 cells (vnfire archive: t / td / wind / rain, no radiation). v3 adds
  * forecast solar radiation (proxy for midday/afternoon cloud; at 0.25° nwp_aft_cloud/swrad ≈ 34 % of 24h gain),
  * 48 more cells (6 per region, forest-eligible, top-quartile fire rate 2012–2024 = chosen WITHOUT looking at Test),
so that (a) error pools are measured on 64 cells and (b) the final model can be checked on the real Test with real
forecasts on 64 cells instead of 16.

Leads: previous_day1..3 (forecast issued 1–3 days before the target day) = the 24h/48h/72h windows.
Periods: 2024 (calibration → error pools) and 2025-01-01 → 2026-12-10 (validation on the real Test).
Daily aggregation identical to the cube: t/td/wind at 13h & 16h, rain 16h(D-1)→16h(D) (vnfire.nwp_error), and
srad = Σ hourly shortwave (W/m², mean of the preceding hour) for hours 08..16 → MJ/m² accumulated 07h→16h (= cube).

Free-API budget: ≈ 6.9k weighted calls in total (< 10k/day); 3–4 s pauses keep < 5k/hour. Resumable cache.
Run: PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/06_fetch_openmeteo_prevruns.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from vnfire.config import open_meteo  # noqa: E402
from vnfire.features.nwp_error import PREV_URL, daily_from_hourly  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402
from vnfire.regions import REGION_NAMES, region_codes_of  # noqa: E402

NWP_DIR = ROOT / "data" / "v4" / "interim" / "nwp"
PARTS = NWP_DIR / "parts_v3"
FEAT = ROOT / "data" / "v4" / "cube" / "feat"
OUT = NWP_DIR / "openmeteo_prevruns_v3_64cells.parquet"
LEADS = (1, 2, 3)
PERIODS = [("2024-01-01", "2024-12-31"), ("2025-01-01", "2026-12-10")]
BASE_VARS = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "precipitation"]
RAD = "shortwave_radiation"
SLEEP_S = {"old16": 3.0, "new48": 4.0}  # with ~4.7 s/request latency: ~3.1k / ~4.1k weighted calls per hour (< 5k)
PER_REGION = 6


def pick_cells() -> pd.DataFrame:
    old = sorted(pd.read_parquet(NWP_DIR / "openmeteo_prevruns_valid_2025_2026.parquet", columns=["cell_idx"])["cell_idx"].unique())
    g = load_grid()
    reg = region_codes_of(g)
    dates = pd.DatetimeIndex(np.load(FEAT / "dates.npy"))
    y = np.load(FEAT / "y_fire.npy", mmap_mode="r")
    lv = np.load(FEAT / "label_valid.npy")
    sel = lv & (dates <= pd.Timestamp("2024-12-31"))  # fire rate from train/tune years only
    rate = np.asarray(y[sel]).mean(axis=0)
    rng = np.random.default_rng(2026)
    new = []
    for r in range(len(REGION_NAMES)):
        m = (reg == r) & g["is_forest_eligible"].astype(bool).to_numpy() & ~np.isin(np.arange(len(g)), old)
        cand = np.nonzero(m)[0]
        if len(cand) == 0:
            continue
        q = np.quantile(rate[cand], 0.75)
        top = cand[rate[cand] >= q]
        new += list(rng.choice(top, size=min(PER_REGION, len(top)), replace=False))
    rows = [{"cell_idx": int(c), "kind": "old16"} for c in old] + [{"cell_idx": int(c), "kind": "new48"} for c in new]
    df = pd.DataFrame(rows)
    df = df.merge(g[["cell_idx", "grid_id", "lat_center", "lon_center"]], on="cell_idx", how="left")
    df["region"] = [REGION_NAMES[reg[c]] for c in df["cell_idx"]]
    df["fire_rate_le2024"] = rate[df["cell_idx"].to_numpy()]
    return df


def fetch(lat: float, lon: float, start: str, end: str, hourly: list[str]) -> pd.DataFrame:
    vars_ = [f"{v}_previous_day{k}" for v in hourly for k in LEADS]
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(vars_), "start_date": start, "end_date": end,
              "timezone": "Asia/Ho_Chi_Minh", "wind_speed_unit": "kmh"}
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


def srad_daily(df: pd.DataFrame, suffix: str) -> pd.Series:
    t = df["time"]
    v = df[f"{RAD}{suffix}"].astype(float)
    m = t.dt.hour.between(8, 16)
    s = (v[m] * 3600 / 1e6).groupby(t[m].dt.normalize()).sum(min_count=9)
    return s.clip(0, 40)


def main() -> None:
    t_start = time.time()
    PARTS.mkdir(parents=True, exist_ok=True)
    cells = pick_cells()
    cells.to_csv(NWP_DIR / "v3_cells.csv", index=False)
    print(f"[fetch] {len(cells)} cells ({(cells.kind == 'new48').sum()} new): " +
          ", ".join(f"{r}:{n}" for r, n in cells.groupby('region').size().items()), flush=True)
    frames, n_req = [], 0
    shuffle = [a for a in sys.argv if a.startswith("--shuffle-helper=")]
    helper = "--reverse-helper" in sys.argv or bool(shuffle)  # extra processes: same cache, other order, no assembly
    order = cells.iloc[::-1] if "--reverse-helper" in sys.argv else cells
    if shuffle:
        order = cells.sample(frac=1.0, random_state=int(shuffle[0].split("=")[1]))
    for _, c in order.iterrows():
        hourly = [RAD] if c.kind == "old16" else BASE_VARS + [RAD]
        for p0, p1 in PERIODS:
            edges = list(pd.date_range(p0, p1, freq="QS")) + [pd.Timestamp(p1) + pd.Timedelta(days=1)]
            if pd.Timestamp(p0) not in edges:
                edges = [pd.Timestamp(p0)] + edges
            for a, b in zip(edges[:-1], edges[1:]):
                pp = PARTS / f"{c.cell_idx}_{a.date()}.parquet"
                if pp.is_file():
                    frames.append(pd.read_parquet(pp))
                    continue
                raw = fetch(float(c.lat_center), float(c.lon_center), str((a - pd.Timedelta(days=1)).date()),
                            str((b - pd.Timedelta(days=1)).date()), hourly)
                n_req += 1
                parts = []
                for k in LEADS:
                    suf = f"_previous_day{k}"
                    d = daily_from_hourly(raw, suf) if c.kind == "new48" else pd.DataFrame(index=srad_daily(raw, suf).index)
                    d["srad"] = srad_daily(raw, suf).reindex(d.index)
                    d = d[(d.index >= a) & (d.index < b)]
                    d.index.name = "date"
                    d = d.reset_index()
                    d["lead"], d["cell_idx"] = k, int(c.cell_idx)
                    parts.append(d)
                chunk = pd.concat(parts, ignore_index=True)
                chunk.to_parquet(pp, index=False)
                frames.append(chunk)
                time.sleep(SLEEP_S[c.kind])
        print(f"[fetch] cell {c.cell_idx} ({c.kind}, {c.region}) done · {n_req} requests · {time.time() - t_start:.0f}s", flush=True)
    if helper:
        print(f"[fetch helper] DONE ({n_req} requests)", flush=True)
        return
    new = pd.concat(frames, ignore_index=True)
    new["date"] = pd.to_datetime(new["date"])
    # old 16 cells: base variables from the vnfire archives + new radiation
    old = pd.concat([pd.read_parquet(NWP_DIR / f) for f in ("openmeteo_prevruns_calib_2024.parquet", "openmeteo_prevruns_valid_2025_2026.parquet")])
    old["date"] = pd.to_datetime(old["date"])
    old = old[old["lead"].isin(LEADS)]
    o16 = new[new["cell_idx"].isin(cells.loc[cells.kind == "old16", "cell_idx"])][["date", "lead", "cell_idx", "srad"]]
    o16 = old.merge(o16, on=["date", "lead", "cell_idx"], how="left")
    n48 = new[new["cell_idx"].isin(cells.loc[cells.kind == "new48", "cell_idx"])]
    out = pd.concat([o16, n48[o16.columns]], ignore_index=True).sort_values(["cell_idx", "lead", "date"])
    out.to_parquet(OUT, index=False)
    summ = {"cells": int(out["cell_idx"].nunique()), "rows": int(len(out)), "requests": n_req,
            "nan_frac": {c: round(float(out[c].isna().mean()), 4) for c in ("t_max", "rh_min", "vpd13", "wind_max", "rain24", "srad")},
            "date_range": [str(out["date"].min().date()), str(out["date"].max().date())], "elapsed_s": round(time.time() - t_start)}
    (NWP_DIR / "openmeteo_prevruns_v3_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(f"[fetch] DONE -> {OUT}\n{summ}", flush=True)


if __name__ == "__main__":
    main()
