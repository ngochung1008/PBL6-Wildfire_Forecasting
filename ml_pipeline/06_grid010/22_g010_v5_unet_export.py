"""Grid 0.1° v5 — export the compact tensors for the spatial U-Net (local CPU, run once, then uploaded to Modal).

data/v5/unet/
  X_day.npy    float16 [T, C_day, cells]   as-of-day features (LU overlay cube + v4 features on LU), T from 2012-01-01
  X_static.npy float32 [C_static, cells]
  clim_ff.npy  float16 [T, cells]          target-day fire climatology (LOYO for climatology years) -> used at t0+j
  y_lu.npy     int8    [T, cells]          LU label (fire on that day);  valid.npy bool [T]
  raster.npz   i, j (cell -> pixel), shape, region
  pools.npz    NWP error pools (lead, dry season, truth-rain bin) -> residuals of t_max, rh_min, vpd13, wind_max, rain24, srad
  meta.json    channel names, dates, indices of the NWP truth channels
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.samples import FeatureStore  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ROOT / "data" / "v5" / "unet"
FEAT = ROOT / "data" / "v5" / "cube" / "feat_lu"
V4 = ROOT / "data" / "v5" / "cube" / "v4feat_lu"
POOLS = ROOT / "data" / "v4" / "interim" / "nwp" / "error_pools_v3_2024.parquet"
START = "2012-01-01"
DAY_STATE = [
    "ff_cnt_1d", "ff_3d", "ff_7d", "ff_30d", "ff_rate_90d", "ff_rate_365d", "days_since_ff", "frp_7d_log", "nb1_ff_1d", "nb1_ff_7d",
    "nb1_ff_30d", "nb2_ff_7d", "nb2_ff_rate_365d", "wild_7d", "agro_7d", "nb2_agro_7d", "vall_cnt_1d", "vall_7d", "vall_30d",
    "modis_cnt_1d", "modis_7d", "anyf_3d", "days_since_anyf", "region_ff_rate_365d", "n_viirs", "label_valid_7d",
    "t_max", "t13", "t07", "rh_min", "rh13", "rh07", "vpd13", "wind_max", "wind13", "rain24", "rain_3d", "rain_7d", "rain_30d",
    "rain_90d", "dry_days", "days_since_rain5", "srad", "swvl1", "ffmc", "dmc", "dc", "isi", "bui", "fwi", "fwi_7d", "nesterov_log",
    "t_max_z", "rain_30d_z", "rain_90d_z", "vpd13_7d_z", "dc_z", "fwi_7d_z", "rh_min_7d_z", "swvl1_z", "oni_asof"]
DAY_V4 = ["ep_n90", "ep_n365", "ep_len_last", "ep_since_start", "ff_ly_pm15", "dist_ff_1d", "dist_ff_7d", "dist_any_3d", "n_ff_r3_7d",
          "upw_ff_1d", "upw_ff_3d", "nb_below_ff_3d", "u13", "v13", "swvl2", "swvl3", "swvl3_anom", "ndvi", "ndmi", "lst",
          "ndvi_anom", "ndmi_anom", "lst_anom", "vi_age"]
LOG1P = {"days_since_ff", "days_since_anyf", "rain24", "rain_3d", "rain_7d", "rain_30d", "rain_90d", "dry_days", "days_since_rain5", "dmc",
         "dc", "bui", "fwi", "fwi_7d", "isi", "ep_since_start", "ep_n365", "ep_len_last", "n_ff_r3_7d", "upw_ff_1d", "upw_ff_3d", "vi_age",
         "nb1_ff_30d", "vall_30d", "ff_30d", "nb2_agro_7d"}
NWP_VARS = ["t_max", "rh_min", "vpd13", "wind_max", "rain24", "srad"]  # truth channels at t0+j (rain24 is REPLACED by the pool forecast)
RAIN_BINS = np.array([0.0, 0.1, 1.0, 5.0, 15.0, 40.0, np.inf])


def main() -> None:
    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    S = FeatureStore(feat_dir=FEAT, mmap=True)
    dates = pd.DatetimeIndex(S.dates)
    t0 = int(dates.get_loc(pd.Timestamp(START)))
    T, nC = len(dates) - t0, S.n_cells
    names = DAY_STATE + DAY_V4
    X = np.lib.format.open_memmap(OUT / "X_day.npy", mode="w+", dtype=np.float16, shape=(T, len(names), nC))
    raw_idx = {}
    for ci, n in enumerate(names):
        src = S.F[n] if n in S.F else np.load((FEAT if (FEAT / f"{n}.npy").is_file() else V4) / f"{n}.npy", mmap_mode="r")
        a = np.array(src[t0:], dtype=np.float32, copy=True)
        if n in LOG1P:
            a = np.log1p(np.maximum(a, 0))
        if n == "lst":
            a = np.clip(a, 0, 60)
        bad = ~np.isfinite(a)
        if bad.any():
            a[bad] = np.nanmean(np.where(bad, np.nan, a))
        X[:, ci, :] = a.astype(np.float16)
        if n in NWP_VARS:
            raw_idx[n] = ci
    X.flush()
    print(f"[unet-export] X_day {X.shape} ({time.time() - t_all:.0f}s)", flush=True)
    # NWP truth channels must stay in physical units for the residual injection -> keep separate raw copies
    raw = np.stack([np.asarray(S.F[n][t0:], np.float32) for n in NWP_VARS], axis=1).astype(np.float16)
    np.save(OUT / "nwp_truth.npy", raw)
    st = np.asarray(S.static, np.float32).T
    np.save(OUT / "X_static.npy", st)

    # target-day climatology of fire (LOYO for climatology years, else full) for every day
    spec = importlib.util.spec_from_file_location("sc", HERE / "15_g010_v4_screen.py")
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    clim = np.zeros((T, nC), np.float16)
    cells = np.arange(nC)
    for i in range(T):
        clim[i] = sc.clim_ff_at(S, np.full(nC, t0 + i), cells).astype(np.float16)
    np.save(OUT / "clim_ff.npy", clim)
    np.save(OUT / "y_lu.npy", np.asarray(S.y_fire[t0:], np.int8))
    np.save(OUT / "valid.npy", np.asarray(S.label_valid[t0:], bool))
    R = sc.cov.Raster(S.grid)
    np.savez(OUT / "raster.npz", i=R.i, j=R.j, shape=np.array(R.shape), region=np.asarray(S.region))

    P = pd.read_parquet(POOLS)
    cols = ["res_t_max", "res_rh_min", "res_vpd13", "res_wind_max", "rain24", "res_srad"]
    pools = {}
    for (lead, dry, rb), g in P.groupby(["lead", "dry_season", "rain_bin"]):
        pools[f"g_{int(lead)}_{int(dry)}_{int(rb)}"] = g[cols].to_numpy(np.float32)
    for lead, g in P.groupby("lead"):
        pools[f"f_{int(lead)}"] = g[cols].to_numpy(np.float32)
    np.savez(OUT / "pools.npz", **pools)
    meta = {"start": START, "dates": [str(d.date()) for d in dates[t0:]], "day_names": names, "static_names": S.static_names,
            "log1p": sorted(LOG1P), "nwp_vars": NWP_VARS, "rain_bins": RAIN_BINS[1:-1].tolist(), "dry_months": [11, 12, 1, 2, 3, 4],
            "raster_shape": list(map(int, R.shape))}
    (OUT / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.iterdir()) / 1e9
    print(f"[unet-export] done in {time.time() - t_all:.0f}s, {size:.2f} GB -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
