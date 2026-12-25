"""Grid 0.1° v7 — features + label-side masks from MODIS observability and MCD64A1 burned area (local CPU, ~1 min).

Input: data/v5/cube/obs_burn/ (35_g010_fetch_obs_burn_modal.py).
AS-OF FEATURES (known at issue time t0; data/v5/cube/obsfeat_lu/<name>.npy, float32 (T, C), NaN = no MODIS data):
  obs_clear_1d       clear-sky share of the cell on t0 (mean of Terra 10:30 and Aqua 13:30 FireMask)
  obs_clear_3d/_7d   mean over t0-2..t0 / t0-6..t0
  obs_cloudy_7d      days in t0-6..t0 with clear share < 0.5 (fire history may be incomplete)
  obs_clear_nb1_3d   3x3 mean of obs_clear_3d
  ba_frac_365d_l45   burned share of the cell (MCD64A1 500 m pixels / land pixels) with burn date in t0-365..t0-45
  ba_frac_nb2_365d_l45  same over the 5x5 neighbourhood
  ba_frac_3y_l45     burned share, burn date in t0-1095..t0-45
  ba_dsince_l45      days since the last mapped burn up to t0-45 (cap 1095)
  The 45-day lag mimics MCD64A1's real release delay: no burned-area information newer than ~6 weeks is used.
LABEL-SIDE ONLY (never a model input; data/v5/cube/labels_lu/):
  clear_aqua.npy     float16 (T, C) Aqua clear share on day t (same overpass time as VIIRS), NaN = no data
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.samples import FeatureStore  # noqa: E402

SRC = ROOT / "data" / "v5" / "cube" / "obs_burn"
OUT = ROOT / "data" / "v5" / "cube" / "obsfeat_lu"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
LAG = 45


def main() -> None:
    t0 = time.time()
    S = FeatureStore(feat_dir=ROOT / "data" / "v5" / "cube" / "feat_lu", mmap=True)
    g = S.grid
    i = np.rint(g["lat_center"].to_numpy() * 10).astype(int)
    j = np.rint(g["lon_center"].to_numpy() * 10).astype(int)
    i, j = i - i.min(), j - j.min()
    H, W = i.max() + 1, j.max() + 1
    L = lambda n: np.load(SRC / f"{n}.npy").astype(np.float32)  # noqa: E731
    tn, to, an, ao = L("terra_npx"), L("terra_obs"), L("aqua_npx"), L("aqua_obs")
    ct = np.where(tn > 0, to / np.maximum(tn, 1), np.nan)
    ca = np.where(an > 0, ao / np.maximum(an, 1), np.nan)
    clear = np.nanmean(np.stack([ct, ca]), axis=0)  # NaN only if both missing
    T, C = clear.shape

    def roll_mean(a, w):
        v = np.nan_to_num(a)
        n = np.isfinite(a).astype(np.float32)
        cv, cn = np.cumsum(v, 0), np.cumsum(n, 0)
        sv, sn = cv.copy(), cn.copy()
        sv[w:] -= cv[:-w]
        sn[w:] -= cn[:-w]
        return np.where(sn > 0, sv / np.maximum(sn, 1), np.nan).astype(np.float32)

    def box(a, rad):  # mean over the (2r+1)^2 neighbourhood of land cells with data
        r3 = np.zeros((T, H, W), np.float32)
        m3 = np.zeros((T, H, W), np.float32)
        r3[:, i, j] = np.nan_to_num(a)
        m3[:, i, j] = np.isfinite(a)
        s = 2 * rad + 1
        num = ndimage.uniform_filter(r3, size=(1, s, s), mode="constant")[:, i, j]
        den = ndimage.uniform_filter(m3, size=(1, s, s), mode="constant")[:, i, j]
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)

    out = {"obs_clear_1d": clear.astype(np.float32), "obs_clear_3d": roll_mean(clear, 3), "obs_clear_7d": roll_mean(clear, 7)}
    cl = np.where(np.isfinite(clear), (clear < 0.5).astype(np.float32), 0.0)
    cs = np.cumsum(cl, 0)
    c7 = cs.copy()
    c7[7:] -= cs[:-7]
    out["obs_cloudy_7d"] = c7.astype(np.float32)
    out["obs_clear_nb1_3d"] = box(out["obs_clear_3d"], 1)
    # burned area (lagged)
    bp = np.load(SRC / "mcd64_burn_px.npy").astype(np.float32)
    land = np.maximum(np.load(SRC / "mcd64_land_px.npy").astype(np.float32), 1)
    cb = np.zeros((T + 1, C), np.float32)
    cb[1:] = np.cumsum(bp, 0)

    def window_sum(a_days, b_days):  # burned px with date in [t-a, t-b]
        t = np.arange(T)
        hi = np.clip(t - b_days + 1, 0, T)
        lo = np.clip(t - a_days, 0, T)
        return cb[hi] - cb[lo]

    out["ba_frac_365d_l45"] = (window_sum(365, LAG) / land).astype(np.float32)
    out["ba_frac_3y_l45"] = (window_sum(1095, LAG) / land).astype(np.float32)
    w365 = window_sum(365, LAG)
    r3 = np.zeros((T, H, W), np.float32)
    l3 = np.zeros((H, W), np.float32)
    r3[:, i, j] = w365
    l3[i, j] = land
    out["ba_frac_nb2_365d_l45"] = (ndimage.uniform_filter(r3, size=(1, 5, 5), mode="constant")[:, i, j]
                                   / np.maximum(ndimage.uniform_filter(l3, size=5, mode="constant")[i, j], 1e-6)).astype(np.float32)
    last = np.full(C, -100000, np.int64)
    ds = np.empty((T, C), np.float32)
    burned = bp > 0
    for t in range(T):
        if t - LAG >= 0:
            last = np.where(burned[t - LAG], t - LAG, last)
        ds[t] = np.minimum(t - last, 1095)
    out["ba_dsince_l45"] = ds
    # the first year has no burned-area history yet: NaN rather than a misleading 0
    for n in ("ba_frac_365d_l45", "ba_frac_nb2_365d_l45", "ba_frac_3y_l45", "ba_dsince_l45"):
        out[n][:365] = np.nan
    OUT.mkdir(parents=True, exist_ok=True)
    names = list(out)
    stats = {}
    for n in names:
        np.save(OUT / f"{n}.npy", out[n])
        stats[n] = {"mean": round(float(np.nanmean(out[n])), 4), "nan": round(float(np.isnan(out[n]).mean()), 4)}
    (OUT / "meta.json").write_text(json.dumps({"names": names, "lag_days": LAG, "stats": stats}, indent=1), encoding="utf-8")
    np.save(LAB / "clear_aqua.npy", ca.astype(np.float16))
    print(json.dumps(stats, indent=0))
    print(f"-> {OUT} + {LAB / 'clear_aqua.npy'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
