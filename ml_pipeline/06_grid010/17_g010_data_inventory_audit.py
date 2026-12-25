"""Grid 0.1° — inventory + sanity audit of every input array before the full retrain (local CPU, read-only).

For every [day, cell] array in data/v4/cube/feat, data/v4/cube/v4feat and data/v4/cube/extra:
  dtype, NaN share, min/mean/max, first/last day with data, "dead" days (all-NaN or constant over the whole grid),
  yearly mean, and a drift flag: |mean(2019-25) - mean(2013-17)| / std  (fire-history features built from all sensors
  jump when NOAA-20 starts in 2018 — they must be rebuilt consistently with the chosen label).
Static table: columns, NaN share, constant columns.
Output: data/05_multimodal_fusion/g010/g010_data_inventory.json + a sorted text table on stdout.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CUBE = ROOT / "data" / "v4" / "cube"
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_data_inventory.json"


def audit(path: Path, years: np.ndarray, nD: int) -> dict | None:
    a = np.load(path, mmap_mode="r")
    if a.ndim != 2 or a.shape[0] != nD:
        return {"shape": list(a.shape), "dtype": str(a.dtype), "skipped": "not [days, cells]"}
    r = {"dtype": str(a.dtype)}
    nan_day = np.zeros(nD)
    const_day = np.zeros(nD, bool)
    mean_day = np.full(nD, np.nan)
    mn, mx = np.inf, -np.inf
    for s in range(0, nD, 512):
        x = np.asarray(a[s: s + 512], dtype=np.float64)
        fin = np.isfinite(x)
        nan_day[s: s + 512] = 1 - fin.mean(1)
        with np.errstate(all="ignore"):
            mean_day[s: s + 512] = np.where(fin.any(1), np.nanmean(np.where(fin, x, np.nan), 1), np.nan)
            sd = np.nanstd(np.where(fin, x, np.nan), 1)
        const_day[s: s + 512] = fin.any(1) & (sd == 0)
        if fin.any():
            mn, mx = min(mn, float(x[fin].min())), max(mx, float(x[fin].max()))
    has = nan_day < 1
    r["nan_share"] = round(float(nan_day.mean()), 4)
    r["min"], r["max"] = round(mn, 4), round(mx, 4)
    r["mean"] = round(float(np.nanmean(mean_day)), 4)
    r["first_day"], r["last_day"] = (int(np.argmax(has)), int(nD - 1 - np.argmax(has[::-1]))) if has.any() else (None, None)
    r["dead_days_all_nan"] = int((~has).sum())
    r["const_days"] = int(const_day.sum())
    ym = pd.Series(mean_day).groupby(years).mean()
    r["year_mean"] = {int(k): round(float(v), 4) for k, v in ym.items()}
    sd_all = float(np.nanstd(mean_day)) or 1.0
    pre, post = ym.loc[2013:2017].mean(), ym.loc[2019:2025].mean()
    r["drift_2018"] = round(float(abs(post - pre) / sd_all), 2)
    return r


def main() -> None:
    from vnfire.features.samples import FeatureStore

    S = FeatureStore(mmap=True)
    dates = pd.DatetimeIndex(S.dates)
    nD = len(dates)
    years = dates.year.to_numpy()
    out = {"n_days": nD, "n_cells": S.n_cells, "first": str(dates[0].date()), "last": str(dates[-1].date()), "arrays": {}}
    t = time.time()
    for grp in ("feat", "v4feat", "extra"):
        for p in sorted((CUBE / grp).glob("*.npy")):
            r = audit(p, years, nD)
            if r is not None:
                out["arrays"][f"{grp}/{p.stem}"] = r
        print(f"[inv] {grp} done ({time.time() - t:.0f}s)", flush=True)
    st = pd.read_parquet(ROOT / "data" / "v4" / "static" / "static_010_from_1km.parquet")
    num = st.select_dtypes("number")
    out["static"] = {"rows": len(st), "cols": st.shape[1], "nan_cols": {c: round(float(v), 3) for c, v in num.isna().mean().items() if v > 0},
                     "constant_cols": [c for c in num.columns if num[c].nunique(dropna=True) <= 1]}
    lv = np.asarray(S.label_valid, bool)
    gaps = []
    i = 0
    while i < nD:
        if not lv[i] and dates[i] >= pd.Timestamp("2012-01-20"):
            j = i
            while j < nD and not lv[j]:
                j += 1
            gaps.append([str(dates[i].date()), str(dates[j - 1].date()), j - i])
            i = j
        else:
            i += 1
    out["label_invalid_runs"] = gaps
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    rows = []
    for k, r in out["arrays"].items():
        if "skipped" in r:
            continue
        rows.append([k, r["nan_share"], r["dead_days_all_nan"], r["const_days"], str(dates[r["first_day"]].date()) if r["first_day"] is not None else "-",
                     str(dates[r["last_day"]].date()) if r["last_day"] is not None else "-", r["min"], r["mean"], r["max"], r["drift_2018"]])
    df = pd.DataFrame(rows, columns=["array", "nan", "dead_d", "const_d", "first", "last", "min", "mean", "max", "drift18"])
    pd.set_option("display.width", 250, "display.max_rows", 500)
    print(df.sort_values("drift18", ascending=False).to_string(index=False))
    print("static:", out["static"])
    print("label-invalid runs (>=1 day):", [g for g in gaps if g[2] >= 3], f"(+{sum(1 for g in gaps if g[2] < 3)} short runs)")
    print("->", OUT)


if __name__ == "__main__":
    main()
