"""Grid 0.1° v4 — build the NEW as-of-t0 state features (days × cells, float32) for the v4 screening / training.
Local CPU, ~10–20 min. Every value at day t uses only information available on the evening of t
(ERA5-Land of day t like the cube; MODIS composites only if end + 10 days ≤ t; fire history ≤ t).

Groups (file prefix → data/v4/cube/v4feat/<name>.npy):
  hist  ep_n90, ep_n365, ep_len_last, ep_since_start, ep_gap_med, ep_ratio, ff_ly_pm15, ff_2y_pm15
        (burn episodes of the cell: an episode starts on a fire day after > 3 fire-free days)
  dist  dist_ff_1d, dist_ff_7d, dist_any_3d (km to nearest forest fire / any VIIRS detection, cap 150), n_ff_r3_7d
  wind  u13, v13 (ERA5-Land, m/s), upw_ff_1d, upw_ff_3d (fire in the 5×5 neighbourhood weighted by how much the cell
        is DOWNWIND of it × wind speed / distance), upcos_ff_7d (cos between wind and nearest-fire→cell vector),
        nb_below_ff_3d (neighbour cells lower than the cell by > 50 m that burned in 3 days: fire runs upslope)
  soil  swvl2, swvl3, swvl2_chg30, swvl3_anom (LOYO day-of-year climatology 2012–2023, ±15 days)
  modis ndvi, evi, ndmi (NIR-MIR), lst, ndvi_anom, ndmi_anom, lst_anom, ndvi_chg32, ndmi_chg32, vi_age, lst_age
  blk   b3_<x>: 3×3 block mean for x in ndvi, ndmi, lst, swvl2, fwi, vpd13, rh_min, nesterov_log, ff_rate_365d, rain_7d
        + static block means (b3s_*.npy, shape [cells]) of forest_ratio, fuel_ratio, px_pop_log_mean, road_density
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/14_g010_v4_build_features.py [--only hist,dist,...]
"""

from __future__ import annotations

import argparse
import os
import glob
import importlib.util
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

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cov", HERE / "11_g010_fresh_event_coverage.py")
cov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cov)

LABEL = os.environ.get("G010_LABEL", "l0")  # l0 = original cube/label; lu = v5 multi-sensor union (overlay cube from script 18)
FEAT_DIR = ROOT / "data" / "v5" / "cube" / "feat_lu" if LABEL == "lu" else None
OUT = ROOT / "data" / "v5" / "cube" / "v4feat_lu" if LABEL == "lu" else ROOT / "data" / "v4" / "cube" / "v4feat"
V4FEAT_L0 = ROOT / "data" / "v4" / "cube" / "v4feat"
EXTRA = ROOT / "data" / "v4" / "cube" / "extra"
MODIS = ROOT / "data" / "v4" / "interim" / "modis"
CLIM_YEARS = range(2012, 2024)
MODIS_LAG = 10
KM = 11.1  # one 0.1° cell ≈ 11 km (latitude); used for distances


def save(name: str, a: np.ndarray) -> None:
    a = np.asarray(a, dtype=np.float32)
    np.save(OUT / f"{name}.npy", a)
    fin = np.isfinite(a)
    print(f"  {name:16s} finite {fin.mean():.3f}  mean {np.nanmean(a):9.3f}  p5/p95 "
          f"{np.nanpercentile(a[::17], 5):8.3f} / {np.nanpercentile(a[::17], 95):8.3f}", flush=True)


def rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    """sum over days t-w+1..t (axis 0), for x (T, C)."""
    cs = np.cumsum(x, axis=0, dtype=np.int32)
    out = cs.copy()
    out[w:] -= cs[:-w]
    return out


def doy_anom(a: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """a - LOYO day-of-year climatology (2012–2023, ±15-day circular smoothing). Other years: all-year climatology."""
    doy = np.minimum(dates.dayofyear.to_numpy() - 1, 364)
    yrs = list(CLIM_YEARS)
    S = np.zeros((len(yrs), 365, a.shape[1]), np.float64)
    N = np.zeros((len(yrs), 365, a.shape[1]), np.float64)
    for i, y in enumerate(yrs):
        m = dates.year == y
        v = a[m].astype(np.float64)
        ok = np.isfinite(v)
        np.add.at(S[i], doy[m], np.where(ok, v, 0))
        np.add.at(N[i], doy[m], ok)
    k = np.ones(31)
    sm = lambda X: ndimage.convolve1d(X, k, axis=1, mode="wrap")  # noqa: E731
    S, N = sm(S), sm(N)
    St, Nt = S.sum(0), N.sum(0)
    out = np.empty_like(a, dtype=np.float32)
    yi = dates.year.to_numpy()
    for t in range(len(a)):
        y = yi[t]
        if y in CLIM_YEARS:
            i = y - CLIM_YEARS.start
            c = (St[doy[t]] - S[i, doy[t]]) / np.maximum(Nt[doy[t]] - N[i, doy[t]], 1)
        else:
            c = St[doy[t]] / np.maximum(Nt[doy[t]], 1)
        out[t] = a[t] - c
    return out


def raster_stack(R, A: np.ndarray) -> np.ndarray:
    """(T, C) → (T, H, W) with NaN outside the grid."""
    out = np.full((A.shape[0],) + R.shape, np.nan, np.float32)
    out[:, R.i, R.j] = A
    return out


def build_hist(S, YF) -> None:
    T, C = YF.shape
    last_fire = np.full(C, -10_000, np.int64)
    MAXS = 128
    starts = np.full((C, MAXS), -10_000, np.int64)  # ring buffer of episode start days
    ptr = np.zeros(C, np.int64)
    cur_start = np.full(C, -10_000, np.int64)
    names = ["ep_n90", "ep_n365", "ep_len_last", "ep_since_start", "ep_gap_med", "ep_ratio"]
    out = {n: np.full((T, C), np.nan, np.float32) for n in names}
    rows = np.arange(C)
    for t in range(T):
        f = YF[t] > 0
        new = f & (t - last_fire > 3)
        idx = np.nonzero(new)[0]
        starts[idx, ptr[idx] % MAXS] = t
        ptr[idx] += 1
        cur_start[idx] = t
        last_fire[f] = t
        age = t - starts
        out["ep_n90"][t] = (age < 90).sum(1)
        out["ep_n365"][t] = (age < 365).sum(1)
        has = cur_start > -10_000
        out["ep_len_last"][t] = np.where(has, last_fire - cur_start + 1, 0)
        out["ep_since_start"][t] = np.where(has, np.minimum(t - cur_start, 999), 999)
        if t % 7 == 0 or t == T - 1:  # median gap: weekly refresh is enough (slow-moving)
            s = np.where(age < 365, starts, np.nan).astype(np.float64)
            s.sort(axis=1)
            gaps = np.diff(s, axis=1)
            med = np.nanmedian(np.where(np.isfinite(gaps), gaps, np.nan), axis=1) if np.isfinite(gaps).any() else np.full(C, np.nan)
        out["ep_gap_med"][t] = med
    with np.errstate(invalid="ignore", divide="ignore"):
        out["ep_ratio"] = (out["ep_since_start"] / out["ep_gap_med"]).astype(np.float32)
    for n in names:
        save(n, out[n])
    cs = np.cumsum(YF, axis=0, dtype=np.int32)

    def window(a: int, b: int) -> np.ndarray:  # fire days in [t-a, t-b]
        o = np.full((T, C), np.nan, np.float32)
        t = np.arange(a, T)
        prev = np.where((t - a - 1 >= 0)[:, None], cs[np.maximum(t - a - 1, 0)], 0)
        o[t] = cs[t - b] - prev
        return o

    save("ff_ly_pm15", window(365 + 15, 365 - 15))
    save("ff_2y_pm15", window(730 + 15, 730 - 15))


def build_dist_wind(S, YF, R) -> None:
    T, C = YF.shape
    vall = (np.asarray(S.F["vall_cnt_1d"]) > 0).astype(np.int8)
    ff1, ff3, ff7, any3 = YF > 0, rolling_sum(YF, 3) > 0, rolling_sum(YF, 7) > 0, rolling_sum(vall, 3) > 0
    u = np.load(EXTRA / "u13.npy", mmap_mode="r")
    v = np.load(EXTRA / "v13.npy", mmap_mode="r")
    save("u13", u)
    save("v13", v)
    elev = S.static[:, S.static_names.index("px_elev_mean")]
    E2 = np.full(R.shape, np.nan, np.float32)
    E2[R.i, R.j] = elev
    names = ["dist_ff_1d", "dist_ff_7d", "dist_any_3d", "n_ff_r3_7d", "upw_ff_1d", "upw_ff_3d", "upcos_ff_7d", "nb_below_ff_3d"]
    out = {n: np.full((T, C), np.nan, np.float32) for n in names}
    offs = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if (di, dj) != (0, 0)]
    k7 = np.ones((7, 7), np.float32)
    for t in range(T):
        f1, f3, f7, a3 = (R.to2d(x[t]) for x in (ff1, ff3, ff7, any3))
        for name, m in (("dist_ff_1d", f1), ("dist_ff_7d", f7), ("dist_any_3d", a3)):
            if m.any():
                d = ndimage.distance_transform_edt(~m)
                out[name][t] = np.minimum(R.to1d(d) * KM, 150)
            else:
                out[name][t] = 150
        out["n_ff_r3_7d"][t] = R.to1d(ndimage.convolve(f7.astype(np.float32), k7, mode="constant"))
        U = np.zeros(R.shape, np.float32)
        V = np.zeros(R.shape, np.float32)
        U[R.i, R.j], V[R.i, R.j] = u[t], v[t]
        spd = np.hypot(U, V)
        p1 = np.zeros(R.shape, np.float32)
        p3 = np.zeros(R.shape, np.float32)
        below = np.zeros(R.shape, np.float32)
        H, W = R.shape
        for di, dj in offs:
            # neighbour j sits at (i+di, j+dj); vector neighbour→cell = (-di north, -dj east)
            dist = np.hypot(di, dj)
            cosv = ((-dj) * U + (-di) * V) / (dist * np.maximum(spd, 1e-6))
            wgt = np.maximum(cosv, 0) * spd / dist
            sh1 = np.zeros(R.shape, np.float32)
            sh3 = np.zeros(R.shape, np.float32)
            she = np.full(R.shape, np.nan, np.float32)
            ys, xs = slice(max(0, -di), H - max(0, di)), slice(max(0, -dj), W - max(0, dj))
            yn, xn = slice(max(0, di), H - max(0, -di)), slice(max(0, dj), W - max(0, -dj))
            sh1[ys, xs] = f1[yn, xn]
            sh3[ys, xs] = f3[yn, xn]
            she[ys, xs] = E2[yn, xn]
            p1 += wgt * sh1
            p3 += wgt * sh3
            if max(abs(di), abs(dj)) == 1:
                below += sh3 * (she < E2 - 50)
        out["upw_ff_1d"][t], out["upw_ff_3d"][t], out["nb_below_ff_3d"][t] = R.to1d(p1), R.to1d(p3), R.to1d(below)
        if f7.any():
            d, (fi, fj) = ndimage.distance_transform_edt(~f7, return_indices=True)
            I, J = np.indices(R.shape)
            dn, de = (I - fi).astype(np.float32), (J - fj).astype(np.float32)
            nrm = np.hypot(dn, de) * np.maximum(spd, 1e-6)
            with np.errstate(invalid="ignore", divide="ignore"):
                c = np.where((d > 0) & (d <= 15), (de * U + dn * V) / nrm, np.nan)
            out["upcos_ff_7d"][t] = R.to1d(c)
        if t % 1000 == 0:
            print(f"  [dist/wind] day {t}/{T}", flush=True)
    for n in names:
        save(n, out[n])


def build_soil(S, dates) -> None:
    s2 = np.load(EXTRA / "swvl2.npy")
    s3 = np.load(EXTRA / "swvl3.npy")
    save("swvl2", s2)
    save("swvl3", s3)
    chg = np.full_like(s2, np.nan)
    chg[30:] = s2[30:] - s2[:-30]
    save("swvl2_chg30", chg)
    save("swvl3_anom", doy_anom(s3, dates))


def modis_asof(prod: str, var_fn, dates: pd.DatetimeIndex, C: int, min_n: int = 1, clip=None):
    """daily as-of series (T, C) and age in days from composites (end + LAG ≤ t), per-cell forward-filled."""
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(MODIS / f"{prod}_*.parquet")))], ignore_index=True)
    d = d[d["n"] >= min_n]
    d["val"] = var_fn(d)
    if clip is not None:
        d.loc[(d["val"] < clip[0]) | (d["val"] > clip[1]), "val"] = np.nan
    d = d.dropna(subset=["val"])
    comp = d.groupby(["end", "start", "sat"]).ngroup()
    keys = d.groupby(["end", "start", "sat"]).size().reset_index()[["end", "start", "sat"]]
    K = len(keys)
    Vm = np.full((K, C), np.nan, np.float32)
    Vm[comp.to_numpy(), d["cell_idx"].to_numpy()] = d["val"].to_numpy()
    order = np.argsort(keys["end"].to_numpy(), kind="stable")
    Vm, ends = Vm[order], pd.DatetimeIndex(keys["end"].to_numpy()[order])
    # per-cell index of the last valid composite ≤ k
    idx = np.where(np.isfinite(Vm), np.arange(K)[:, None], -1)
    idx = np.maximum.accumulate(idx, axis=0)
    avail = (ends + pd.Timedelta(days=MODIS_LAG)).values
    kk = np.searchsorted(avail, dates.values, side="right") - 1
    T = len(dates)
    val = np.full((T, C), np.nan, np.float32)
    age = np.full((T, C), np.nan, np.float32)
    ok = kk >= 0
    used = np.where(ok[:, None], idx[np.maximum(kk, 0)], -1)
    good = used >= 0
    cols = np.broadcast_to(np.arange(C), used.shape)
    val[good] = Vm[used[good], cols[good]]
    endd = ends.values.astype("datetime64[D]").astype(np.int64)
    td = dates.values.astype("datetime64[D]").astype(np.int64)
    age[good] = (np.broadcast_to(td[:, None], used.shape)[good] - endd[used[good]]).astype(np.float32)
    return val, age


def build_modis(S, dates) -> None:
    C = S.n_cells
    ndvi, vage = modis_asof("vi", lambda d: d["ndvi"], dates, C)
    evi, _ = modis_asof("vi", lambda d: d["evi"], dates, C)
    ndmi, _ = modis_asof("vi", lambda d: (d["nir"] - d["mir"]) / (d["nir"] + d["mir"]), dates, C)
    lst, lage = modis_asof("lst", lambda d: d["lst_day"], dates, C, min_n=5, clip=(0, 60))
    for n, a in (("ndvi", ndvi), ("evi", evi), ("ndmi", ndmi), ("lst", lst), ("vi_age", vage), ("lst_age", lage)):
        save(n, a)
    for n, a in (("ndvi", ndvi), ("ndmi", ndmi), ("lst", lst)):
        save(f"{n}_anom", doy_anom(a, dates))
    for n, a in (("ndvi", ndvi), ("ndmi", ndmi)):
        c = np.full_like(a, np.nan)
        c[32:] = a[32:] - a[:-32]
        save(f"{n}_chg32", c)


def build_blk(S, R) -> None:
    k3 = np.ones((3, 3), np.float32)
    srcs = {n: (OUT / f"{n}.npy") for n in ("ndvi", "ndmi", "lst", "swvl2")}
    for n, p in srcs.items():
        A = np.load(p, mmap_mode="r")
        save(f"b3_{n}", block_mean(A, R, k3))
    for n in ("fwi", "vpd13", "rh_min", "nesterov_log", "ff_rate_365d", "rain_7d"):
        save(f"b3_{n}", block_mean(S.F[n], R, k3))
    for n in ("forest_ratio", "fuel_ratio", "px_pop_log_mean", "road_density_km_per_km2"):
        x = S.static[:, S.static_names.index(n)][None, :]
        b = block_mean(x, R, k3)[0]
        np.save(OUT / f"b3s_{n}.npy", b.astype(np.float32))
        print(f"  b3s_{n:14s} mean {np.nanmean(b):.3f}", flush=True)


def block_mean(A, R, k3) -> np.ndarray:
    T = A.shape[0]
    out = np.empty((T, len(R.i)), np.float32)
    for a in range(0, T, 500):
        X = raster_stack(R, np.asarray(A[a:a + 500], dtype=np.float32))
        ok = np.isfinite(X)
        s = ndimage.convolve(np.where(ok, X, 0), k3[None], mode="constant")
        n = ndimage.convolve(ok.astype(np.float32), k3[None], mode="constant")
        with np.errstate(invalid="ignore", divide="ignore"):
            out[a:a + 500] = (s / n)[:, R.i, R.j]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="hist,dist,soil,modis,blk")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    S = FeatureStore(mmap=True) if FEAT_DIR is None else FeatureStore(feat_dir=FEAT_DIR, mmap=True)
    if LABEL == "lu":  # label-independent groups (soil, MODIS, wind vectors) are hard-linked from the l0 build
        lab_dep = {"ep_n90", "ep_n365", "ep_len_last", "ep_since_start", "ep_gap_med", "ep_ratio", "ff_ly_pm15", "ff_2y_pm15",
                   "dist_ff_1d", "dist_ff_7d", "dist_any_3d", "n_ff_r3_7d", "upw_ff_1d", "upw_ff_3d", "upcos_ff_7d", "nb_below_ff_3d"}
        for src in V4FEAT_L0.glob("*.npy"):
            if src.stem not in lab_dep and not src.stem.startswith("b3"):
                dst = OUT / src.name
                if not dst.exists():
                    os.link(src, dst)
    YF = np.asarray(S.y_fire, dtype=np.int8)
    R = cov.Raster(S.grid)
    dates = pd.DatetimeIndex(S.dates)
    t0 = time.time()
    for g in a.only.split(","):
        print(f"[v4feat] {g} ...", flush=True)
        {"hist": lambda: build_hist(S, YF), "dist": lambda: build_dist_wind(S, YF, R), "soil": lambda: build_soil(S, dates),
         "modis": lambda: build_modis(S, dates), "blk": lambda: build_blk(S, R)}[g]()
        print(f"[v4feat] {g} done · {time.time() - t0:.0f}s", flush=True)
    names = sorted(p.stem for p in OUT.glob("*.npy"))
    (OUT / "manifest.json").write_text(json.dumps({"names": names, "modis_lag_days": MODIS_LAG, "clim_years": [2012, 2023],
                                                   "built": time.strftime("%Y-%m-%d %H:%M")}, indent=1), encoding="utf-8")
    print(f"[v4feat] DONE {len(names)} arrays -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
