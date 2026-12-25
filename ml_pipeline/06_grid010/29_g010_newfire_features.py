"""Grid 0.1° — NEW-FIRE (ignition) features, local CPU (~2-4 min). Input: the LU fire cube (data/v5/cube/feat_lu/y_fire.npy).

Everything is CAUSAL: a value at day t uses detections on days <= t only (same as-of convention as the other features).
Ignition at day t in cell c: the cell burns on t AND its 3x3 had no fire during t-7..t-1 (the 'new fire' definition used in
the evaluation, shifted one day so it is known on day t).

Features (float32 arrays (days, cells) in data/v5/cube/ignfeat_lu/<name>.npy):
  ring_{a}_{b}_{w}d    share of land cells with a fire in the ring a..b cells away (Chebyshev), last w days
  ign_r{r}_{w}d        number of ignition cells in the (2r+1)^2 box, last w days
  ign_r12_trend        ign_r12_7d minus the 7 days before
  ign_prov_7d          ignitions per cell in the cell's province, last 7 days
  ign_reg_7d           same in the cell's region (8 regions)
  ign_hist_pm15        cell's ignitions within +-15 days of this day-of-year in previous years, per year of history
  ign_hist_pm15_nb2    same, mean over the 5x5 neighbourhood
  ign_hist_rate        cell's ignitions per year over all history before t
  dsince_fire_r6       days since any fire in the 13x13 box (cap 400)
  dsince_ign_r12       days since any ignition in the 25x25 box (cap 400)
Run: PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/29_g010_newfire_features.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.samples import FeatureStore  # noqa: E402

FEAT = ROOT / "data" / "v5" / "cube" / "feat_lu"
OUT = ROOT / "data" / "v5" / "cube" / "ignfeat_lu"
NAMES = ["ring_2_3_1d", "ring_2_3_7d", "ring_4_6_1d", "ring_4_6_7d", "ring_7_12_7d", "ring_13_25_7d",
         "ign_r6_3d", "ign_r6_7d", "ign_r12_7d", "ign_r25_7d", "ign_r12_trend", "ign_prov_7d", "ign_reg_7d",
         "ign_hist_pm15", "ign_hist_pm15_nb2", "ign_hist_rate", "dsince_fire_r6", "dsince_ign_r12"]


def main() -> None:
    t_start = time.time()
    S = FeatureStore(feat_dir=FEAT, mmap=True)
    grid = S.grid
    i = np.rint(grid["lat_center"].to_numpy() * 10).astype(int)
    j = np.rint(grid["lon_center"].to_numpy() * 10).astype(int)
    i, j = i - i.min(), j - j.min()
    H, W = i.max() + 1, j.max() + 1
    Y = np.asarray(S.y_fire) > 0
    nD, nC = Y.shape
    land = np.zeros((H, W), np.float32)
    land[i, j] = 1

    def cube(a):  # (nD, nC) -> (nD, H, W)
        r = np.zeros((a.shape[0], H, W), np.float32)
        r[:, i, j] = a
        return r

    def box(r3, rad):  # sum over the (2rad+1)^2 box, per day
        s = 2 * rad + 1
        return ndimage.uniform_filter(r3, size=(1, s, s), mode="constant") * (s * s)

    def tsum(a, w):  # sum over the last w days, inclusive
        cs = np.cumsum(a, axis=0, dtype=np.float32)
        o = cs.copy()
        o[w:] -= cs[:-w]
        return o

    out: dict[str, np.ndarray] = {}
    F3 = cube(Y.astype(np.float32))
    lb = lambda r: box(land[None], r)[0] if r > 0 else land  # noqa: E731  (land cells in the box)
    F1 = F3 > 0
    F7 = tsum(F3, 7) > 0
    for (a, b, w) in ((2, 3, 1), (2, 3, 7), (4, 6, 1), (4, 6, 7), (7, 12, 7), (13, 25, 7)):
        src = (F1 if w == 1 else F7).astype(np.float32)
        ring = box(src, b) - box(src, a - 1)
        n = lb(b) - lb(a - 1)
        out[f"ring_{a}_{b}_{w}d"] = (ring[:, i, j] / np.maximum(n[i, j], 1)).astype(np.float32)
    print(f"rings done {time.time() - t_start:.0f}s", flush=True)
    # ignitions: burns on t, 3x3 fire-free on t-7..t-1
    prev7 = np.zeros_like(F3)
    prev7[1:] = tsum(F3, 7)[:-1]
    near = box((prev7 > 0).astype(np.float32), 1) > 0.5
    IG3 = (F1 & ~near).astype(np.float32)
    IG = IG3[:, i, j]
    print(f"ignitions: {int(IG.sum()):,} cell-days ({IG.sum() / max(Y.sum(), 1):.1%} of fire cell-days)", flush=True)
    for r, w in ((6, 3), (6, 7), (12, 7), (25, 7)):
        out[f"ign_r{r}_{w}d"] = box(tsum(IG3, w), r)[:, i, j].astype(np.float32)
    b12 = box(tsum(IG3, 7), 12)[:, i, j]
    prev = np.zeros_like(b12)
    prev[7:] = b12[:-7]
    out["ign_r12_trend"] = (b12 - prev).astype(np.float32)
    ig7 = tsum(IG, 7)
    for nm, codes in (("ign_prov_7d", pd.factorize(grid["province_name"].fillna("?"))[0]), ("ign_reg_7d", S.region)):
        codes = np.asarray(codes)
        onehot = np.zeros((nC, codes.max() + 1), np.float32)
        onehot[np.arange(nC), codes] = 1
        per = (ig7 @ onehot) / onehot.sum(0)
        out[nm] = per[:, codes].astype(np.float32)
    # seasonal ignition history (previous years, +-15 days)
    cs = np.zeros((nD + 1, nC), np.float32)
    cs[1:] = np.cumsum(IG, axis=0)
    tot, cnt = np.zeros((nD, nC), np.float32), np.zeros(nD, np.float32)
    t = np.arange(nD)
    for L in range(1, 16):
        c0 = t - int(round(365.25 * L))
        a, b = c0 - 15, c0 + 16
        ok = a >= 0
        if not ok.any():
            break
        tot[ok] += cs[b[ok]] - cs[a[ok]]
        cnt[ok] += 1
    hist = np.where(cnt[:, None] > 0, tot / np.maximum(cnt[:, None], 1), np.nan).astype(np.float32)
    out["ign_hist_pm15"] = hist
    h3 = np.nan_to_num(cube(hist))
    out["ign_hist_pm15_nb2"] = np.where(cnt[:, None] > 0, box(h3, 2)[:, i, j] / np.maximum(lb(2)[i, j], 1), np.nan).astype(np.float32)
    yrs = (t + 1) / 365.25
    out["ign_hist_rate"] = (cs[:-1] / yrs[:, None]).astype(np.float32)  # before t
    print(f"history done {time.time() - t_start:.0f}s", flush=True)

    def dsince(any3):
        last = np.full(nC, -10_000, np.int64)
        o = np.empty((nD, nC), np.float32)
        for d in range(nD):
            last = np.where(any3[d], d, last)
            o[d] = np.minimum(d - last, 400)
        return o

    out["dsince_fire_r6"] = dsince(box(F3, 6)[:, i, j] > 0.5)
    out["dsince_ign_r12"] = dsince(box(IG3, 12)[:, i, j] > 0.5)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for n in NAMES:
        a = out[n]
        assert a.shape == (nD, nC), n
        np.save(OUT / f"{n}.npy", a)
        stats[n] = {"mean": round(float(np.nanmean(a)), 5), "max": round(float(np.nanmax(a)), 3), "nan": round(float(np.isnan(a).mean()), 4)}
    (OUT / "meta.json").write_text(json.dumps({"names": NAMES, "source": str(FEAT / "y_fire.npy"), "n_ignitions": int(IG.sum()),
                                               "stats": stats}, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=0), flush=True)
    print(f"-> {OUT} ({time.time() - t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
