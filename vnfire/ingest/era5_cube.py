"""Build the daily ERA5-Land base cube (days x cells) on Vietnam local dates.

Time conventions (Vietnam = UTC+7), for Vietnam date D:
  * 13h obs  = ERA5-Land step D 06:00 UTC   (FWI "noon" weather, Nesterov 13h)
  * 16h obs  = ERA5-Land step D 09:00 UTC
  * 07h obs  = ERA5-Land step D 00:00 UTC   (morning min-T / max-RH, soil moisture)
  * ``tp`` is accumulated from 00 UTC, therefore
        rain_7to7(D)  = tp @ D 00 UTC   = rain from 07h (D-1) to 07h (D)  [VN hydromet daily convention]
        rain_7to13(D) = tp @ D 06 UTC   = rain from 07h to 13h of D
        rain_7to16(D) = tp @ D 09 UTC   = rain from 07h to 16h of D
    from which 24 h windows ending at 13h/16h are derived in ``vnfire.features``.
Everything in the cube is known by ~17:00 VN of day D (the daily as-of issue time).

Output: data/v4/cube/base/<var>.npy  (float32, shape [n_days, n_cells]) + dates.npy + cells.parquet
"""

from __future__ import annotations

import argparse
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from vnfire.config import CUBE_START, ERA5_LEGACY_DIR, V4_CUBE, V4_RAW
from vnfire.grid import load_grid

BASE_DIR = V4_CUBE / "base"
BASE_VARS = (
    "t13", "t16", "t07", "td13", "td16", "td07",
    "wind13", "wind16", "srad", "rain_7to7", "rain_7to13", "rain_7to16", "swvl1",
)


def _open_nc(path: Path, td: str):
    import xarray as xr  # lazy: training/serving only need the saved .npy cube

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            dss = [xr.open_dataset(zf.extract(n, td)) for n in names if n.endswith(".nc")]
        ds = xr.merge(dss, compat="override") if len(dss) > 1 else dss[0]
    else:
        ds = xr.open_dataset(path)
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    return ds.load()


class CellSampler:
    """Maps ERA5-Land (lat, lon) arrays to cube cells, filling sea/NaN points from the nearest land point."""

    def __init__(self, lats: np.ndarray, lons: np.ndarray, land_mask: np.ndarray) -> None:
        g = load_grid()
        self.lat_idx = np.round((lats[0] - g["lat_center"].to_numpy()) / (lats[0] - lats[1])).astype(int)
        self.lon_idx = np.round((g["lon_center"].to_numpy() - lons[0]) / (lons[1] - lons[0])).astype(int)
        ok = land_mask[self.lat_idx, self.lon_idx]
        if (~ok).any():
            lr, lc = np.nonzero(land_mask)
            tree = cKDTree(np.c_[lr, lc])
            _, nn = tree.query(np.c_[self.lat_idx[~ok], self.lon_idx[~ok]], k=1)
            self.lat_idx[~ok] = lr[nn]
            self.lon_idx[~ok] = lc[nn]
        self.n_filled = int((~ok).sum())

    def __call__(self, arr: np.ndarray) -> np.ndarray:  # arr: (T, lat, lon) -> (T, cells)
        return arr[:, self.lat_idx, self.lon_idx]


def _rh(t: np.ndarray, td: np.ndarray) -> np.ndarray:
    es = 6.1078 * np.exp(17.27 * t / (t + 237.3))
    ea = 6.1078 * np.exp(17.27 * td / (td + 237.3))
    return np.clip(100.0 * ea / es, 1.0, 100.0)


def collect_steps(paths: list[Path], hours: tuple[int, ...]) -> dict[str, pd.DataFrame]:
    """Read files -> per variable a DataFrame indexed by UTC timestamp with cell columns."""
    out: dict[str, list[pd.DataFrame]] = {}
    sampler: CellSampler | None = None
    for p in paths:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as td:
            ds = _open_nc(p, td)
        times = pd.to_datetime(ds["time"].values)
        keep = np.isin(times.hour, hours)
        if sampler is None:
            v0 = next(v for v in ("t2m", "tp") if v in ds)
            land = np.isfinite(ds[v0].values[0])
            sampler = CellSampler(ds["latitude"].values, ds["longitude"].values, land)
            print(f"  [cube] {sampler.n_filled} coastal cells filled from nearest land point", flush=True)
        for v in ds.data_vars:
            arr = ds[v].values[keep].astype(np.float32)
            out.setdefault(str(v), []).append(pd.DataFrame(sampler(arr), index=times[keep]))
        print(f"  [cube] read {p.name} ({keep.sum()} steps) in {time.perf_counter()-t0:.1f}s", flush=True)
    return {k: pd.concat(v).sort_index().loc[lambda d: ~d.index.duplicated(keep="last")] for k, v in out.items()}


def derive_base(s0609: dict[str, pd.DataFrame], s00: dict[str, pd.DataFrame], dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """ERA5-Land steps (UTC) -> base variables on Vietnam dates (see module docstring)."""
    def at(store: dict[str, pd.DataFrame], var: str, hour: int) -> np.ndarray:
        idx = dates + pd.Timedelta(hours=hour)
        df = store[var].reindex(idx)
        arr = df.to_numpy(dtype=np.float32)
        miss = np.isnan(arr).all(axis=1)
        if miss.any():
            print(f"  [cube] {var}@{hour:02d}UTC missing {int(miss.sum())} days -> forward-filled", flush=True)
            arr = pd.DataFrame(arr).ffill().bfill().to_numpy(dtype=np.float32)
        return arr

    k2c = lambda a: a - 273.15  # noqa: E731
    t13, t16 = k2c(at(s0609, "t2m", 6)), k2c(at(s0609, "t2m", 9))
    td13, td16 = k2c(at(s0609, "d2m", 6)), k2c(at(s0609, "d2m", 9))
    u13, v13 = at(s0609, "u10", 6), at(s0609, "v10", 6)
    u16, v16 = at(s0609, "u10", 9), at(s0609, "v10", 9)
    ssrd09 = at(s0609, "ssrd", 9)
    tp06, tp09 = at(s0609, "tp", 6), at(s0609, "tp", 9)
    t07, td07 = k2c(at(s00, "t2m", 0)), k2c(at(s00, "d2m", 0))
    tp00, sw = at(s00, "tp", 0), at(s00, "swvl1", 0)

    base = {
        "t13": t13,
        "t16": t16,
        "t07": t07,
        "td13": np.minimum(td13, t13),
        "td16": np.minimum(td16, t16),
        "td07": np.minimum(td07, t07),
        "wind13": np.hypot(u13, v13) * 3.6,
        "wind16": np.hypot(u16, v16) * 3.6,
        "srad": np.clip(ssrd09 / 1e6, 0, 40),  # MJ/m2 accumulated 07h->16h VN
        "rain_7to7": np.clip(tp00 * 1000.0, 0, 800),
        "rain_7to13": np.clip(tp06 * 1000.0, 0, 800),
        "rain_7to16": np.clip(tp09 * 1000.0, 0, 800),
        "swvl1": np.clip(sw, 0, 0.8),
    }
    return base


def build(end_date: str | None = None) -> None:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    g = load_grid()
    n_cells = len(g)

    legacy = sorted(ERA5_LEGACY_DIR.glob("era5_land_vn_*.nc"))
    ext0609 = sorted((V4_RAW / "era5_land_0609utc").glob("*.nc"))
    p00 = sorted((V4_RAW / "era5_land_00utc").glob("*.nc"))
    print(f"[cube] legacy 06/09 files={len(legacy)}, extra 06/09={len(ext0609)}, 00UTC files={len(p00)}", flush=True)

    s0609 = collect_steps(legacy + ext0609, (6, 9))
    s00 = collect_steps(p00, (0,))

    last_0609 = s0609["t2m"].index.max().normalize()
    last_00 = s00["tp"].index.max().normalize() if "tp" in s00 else last_0609
    last = min(last_0609, last_00)
    if end_date:
        last = min(last, pd.Timestamp(end_date))
    dates = pd.date_range(pd.Timestamp(CUBE_START), last, freq="D")
    n_days = len(dates)
    print(f"[cube] dates {dates[0].date()} -> {dates[-1].date()} ({n_days} days) x {n_cells} cells", flush=True)

    base = derive_base(s0609, s00, dates)
    for k, v in base.items():
        np.save(BASE_DIR / f"{k}.npy", v.astype(np.float32))
    np.save(BASE_DIR / "dates.npy", dates.values.astype("datetime64[D]"))
    g.to_parquet(BASE_DIR / "cells.parquet", index=False)
    print(
        "[cube] saved. mean rain_7to7={:.2f} mm/d, rain_7to16={:.2f} mm/d (legacy-style partial day)".format(
            float(base["rain_7to7"].mean()), float(base["rain_7to16"].mean())
        ),
        flush=True,
    )


def update_tail(months_back: int = 3) -> pd.DatetimeIndex:
    """Daily ops: re-derive only the last ``months_back`` months from the monthly CDS files and splice them into
    the existing base cube (overwrites provisional values, appends new days). Returns the new date index."""
    dates_old = load_dates()
    cut = (pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).normalize() - pd.DateOffset(months=months_back)).replace(day=1)

    def recent(paths: list[Path]) -> list[Path]:
        keep = []
        for p in paths:
            parts = p.stem.split("_")
            try:
                y, m = int(parts[-2]), int(parts[-1])
            except ValueError:  # yearly file -> only the current year matters
                y, m = int(parts[-1]), 12
            if pd.Timestamp(y, m, 1) >= cut - pd.DateOffset(months=1):
                keep.append(p)
        return keep

    p0609 = recent(sorted((V4_RAW / "era5_land_0609utc").glob("*.nc")))
    p00 = recent(sorted((V4_RAW / "era5_land_00utc").glob("*.nc")))
    if not p0609 or not p00:
        print("[cube] update_tail: no recent monthly ERA5 files -> nothing to do", flush=True)
        return dates_old
    s0609, s00 = collect_steps(p0609, (6, 9)), collect_steps(p00, (0,))
    last = min(s0609["t2m"].index.max().normalize(), s00["tp"].index.max().normalize())
    first = max(cut, s0609["t2m"].index.min().normalize(), s00["tp"].index.min().normalize())
    if last < first:
        return dates_old
    new_dates = pd.date_range(first, last, freq="D")
    fresh = derive_base(s0609, s00, new_dates)
    all_dates = pd.date_range(dates_old[0], max(dates_old[-1], last), freq="D")
    i0 = int((first - dates_old[0]).days)
    for k in BASE_VARS:
        old = np.load(BASE_DIR / f"{k}.npy")
        arr = np.empty((len(all_dates), old.shape[1]), dtype=np.float32)
        arr[: len(old)] = old
        arr[i0 : i0 + len(new_dates)] = fresh[k]
        np.save(BASE_DIR / f"{k}.npy", arr)
    np.save(BASE_DIR / "dates.npy", all_dates.values.astype("datetime64[D]"))
    print(f"[cube] update_tail: refreshed {first.date()}..{last.date()} (cube now ends {all_dates[-1].date()})", flush=True)
    return all_dates


def load_base(var: str, mmap: bool = True) -> np.ndarray:
    return np.load(BASE_DIR / f"{var}.npy", mmap_mode="r" if mmap else None)


def load_dates() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.load(BASE_DIR / "dates.npy"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-date", default=None)
    build(ap.parse_args().end_date)
