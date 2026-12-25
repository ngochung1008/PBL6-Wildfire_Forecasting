"""Daily feature cube (days x cells) — every value at day D uses information available by ~17:00 VN of D.

Groups:
  weather   : 13h/16h/07h obs, 24h rain windows, VPD, soil moisture
  drought   : rolling rain sums, dry spells, Canadian FWI (continuous since 2000), Nesterov P (VN official)
  anomalies : z-scores vs. a TRAIN-ONLY (2012–2023) day-of-year climatology
  fire      : S-NPP forest / wildland / cropland fire history of the cell and its neighbours (<= D)
  climate   : ENSO (ONI) with a 2-month publication lag
Target-day climatologies (fire rate, cropland-burning calendar) are stored separately as [366, cells]
arrays (+ leave-one-year-out versions for training rows) because they are indexed by the *target* date.

Outputs (data/v4/cube/feat/): <name>.npy float32 [n_days_feat, n_cells], dates.npy, state_*.npy,
clim/<name>.npy [366, n_cells], clim_loyo/<name>.npy [n_years, 366, n_cells], meta.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vnfire.config import LABEL_START, ONI_FILE, TRAIN_END, TRAIN_START, V4_CUBE
from vnfire.features.fwi import run_fwi, run_nesterov, saturation_deficit_hpa
from vnfire.grid import load_grid, neighbor_matrix
from vnfire.ingest.era5_cube import BASE_DIR

FEAT_DIR = V4_CUBE / "feat"
LABEL_DIR = V4_CUBE / "labels"
FEAT_START = pd.Timestamp("2011-01-01")
CLIM_YEARS = list(range(TRAIN_START.year, TRAIN_END.year + 1))  # 2012..2023


# ----------------------------------------------------------------------------- small helpers
def rh_from(t: np.ndarray, td: np.ndarray) -> np.ndarray:
    es = 6.1078 * np.exp(17.27 * t / (t + 237.3))
    ea = 6.1078 * np.exp(17.27 * td / (td + 237.3))
    return np.clip(100.0 * ea / es, 1.0, 100.0).astype(np.float32)


def roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.nan_to_num(x, nan=0.0), axis=0, dtype=np.float64)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    return out.astype(np.float32)


def roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    n = np.minimum(np.arange(1, len(x) + 1), w)[:, None]
    return (roll_sum(x, w) / n).astype(np.float32)


def roll_max(x: np.ndarray, w: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(w, min_periods=1).max().to_numpy(dtype=np.float32)


def run_length(cond: np.ndarray, cap: int = 365, init: np.ndarray | None = None) -> np.ndarray:
    """Consecutive days (inclusive) where cond is True."""
    out = np.zeros(cond.shape, dtype=np.float32)
    cur = np.zeros(cond.shape[1], dtype=np.float32) if init is None else init.astype(np.float32)
    for d in range(cond.shape[0]):
        cur = np.where(cond[d], np.minimum(cur + 1, cap), 0.0)
        out[d] = cur
    return out


def days_since(event: np.ndarray, cap: int = 1000, init: np.ndarray | None = None) -> np.ndarray:
    out = np.zeros(event.shape, dtype=np.float32)
    cur = np.full(event.shape[1], cap, dtype=np.float32) if init is None else init.astype(np.float32)
    for d in range(event.shape[0]):
        cur = np.where(event[d], 0.0, np.minimum(cur + 1, cap))
        out[d] = cur
    return out


def spatial_sum(x: np.ndarray, adj) -> np.ndarray:
    return np.asarray(adj @ x.T).T.astype(np.float32) if x.ndim == 2 else x


def doy_index(dates: pd.DatetimeIndex) -> np.ndarray:
    return (dates.dayofyear.to_numpy() - 1).clip(0, 365)


def doy_climatology(x: np.ndarray, dates: pd.DatetimeIndex, years: list[int], half_window: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std per (doy, cell) over the given years, smoothed with a circular ±half_window box."""
    m = np.isin(dates.year, years)
    xs, di = x[m].astype(np.float64), doy_index(dates[m])
    n_c = x.shape[1]
    s1 = np.zeros((366, n_c))
    s2 = np.zeros((366, n_c))
    cnt = np.zeros((366, 1))
    np.add.at(s1, di, xs)
    np.add.at(s2, di, xs * xs)
    np.add.at(cnt, di, 1.0)
    k = 2 * half_window + 1
    def circ(a):
        ext = np.concatenate([a[-half_window:], a, a[:half_window]], axis=0)
        c = np.cumsum(ext, axis=0)
        c = np.vstack([np.zeros((1, a.shape[1])), c])
        return c[k:] - c[:-k]
    S1, S2, N = circ(s1), circ(s2), circ(cnt)
    mean = S1 / np.maximum(N, 1)
    std = np.sqrt(np.maximum(S2 / np.maximum(N, 1) - mean**2, 0.0))
    return mean.astype(np.float32), std.astype(np.float32)


def load_oni() -> pd.Series:
    """NOAA CPC ONI (ERSST) -> monthly series indexed by month start."""
    rows = []
    for line in ONI_FILE.read_text().splitlines():
        p = line.split()
        if len(p) < 13 or not p[0].isdigit():
            continue
        y = int(p[0])
        for m in range(12):
            v = float(p[1 + m])
            if v > -99:
                rows.append((pd.Timestamp(y, m + 1, 1), v))
    return pd.Series(dict(rows)).sort_index()


# ----------------------------------------------------------------------------- main build
def build(
    save_dir: Path = FEAT_DIR,
    max_cells: int | None = None,
    base_dir: Path = BASE_DIR,
    label_dir: Path = LABEL_DIR,
    reuse_clim_dir: Path | None = None,
    extra_meta: dict | None = None,
) -> dict:
    """max_cells: debug option -> only the first N cells (fast local test).
    base_dir/label_dir: daily ops build from an extended copy of the base cube (ERA5 + provisional days).
    reuse_clim_dir: copy the (train-years-only, hence fixed) target-day climatologies instead of recomputing."""
    t_all = time.perf_counter()
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "clim").mkdir(exist_ok=True)
    (save_dir / "clim_loyo").mkdir(exist_ok=True)
    g = load_grid()
    sl = slice(0, max_cells) if max_cells else slice(None)
    g = g.iloc[sl].reset_index(drop=True)
    n_c = len(g)
    dates = pd.DatetimeIndex(np.load(base_dir / "dates.npy"))
    B = {v: np.ascontiguousarray(np.load(base_dir / f"{v}.npy", mmap_mode="r")[:, sl]) for v in (
        "t13", "t16", "t07", "td13", "td16", "td07", "wind13", "wind16", "srad",
        "rain_7to7", "rain_7to13", "rain_7to16", "swvl1")}
    lat = g["lat_center"].to_numpy()
    months = dates.month.to_numpy()
    F: dict[str, np.ndarray] = {}

    # ---------------- weather
    F["t13"], F["t07"] = B["t13"], B["t07"]
    F["t_max"] = np.maximum(B["t13"], B["t16"])
    rh13, rh16 = rh_from(B["t13"], B["td13"]), rh_from(B["t16"], B["td16"])
    F["rh13"], F["rh_min"], F["rh07"] = rh13, np.minimum(rh13, rh16), rh_from(B["t07"], B["td07"])
    d13 = saturation_deficit_hpa(B["t13"], B["td13"]).astype(np.float32)
    F["vpd13"] = d13 / 10.0
    F["wind13"], F["wind_max"] = B["wind13"], np.maximum(B["wind13"], B["wind16"])
    F["srad"], F["swvl1"] = B["srad"], B["swvl1"]
    prev = lambda a: np.vstack([a[:1], a[:-1]])  # noqa: E731
    rain24 = np.clip(B["rain_7to7"] - prev(B["rain_7to16"]) + B["rain_7to16"], 0, None).astype(np.float32)
    rain_fwi = np.clip(B["rain_7to7"] - prev(B["rain_7to13"]) + B["rain_7to13"], 0, None).astype(np.float32)
    F["rain24"] = rain24
    print(f"[feat] weather done; mean 24h rain {rain24.mean():.2f} mm/day", flush=True)

    # ---------------- drought / fire-danger
    for w in (3, 7, 14, 30, 60, 90):
        F[f"rain_{w}d"] = roll_sum(rain24, w)
    F["dry_days"] = run_length(rain24 < 1.0)
    F["days_since_rain5"] = days_since(rain24 >= 5.0, cap=365)
    F["t_max_7d"] = roll_mean(F["t_max"], 7)
    F["vpd13_7d"] = roll_mean(F["vpd13"], 7)
    F["vpd13_max7d"] = roll_max(F["vpd13"], 7)
    F["rh_min_7d"] = roll_mean(F["rh_min"], 7)
    F["swvl1_chg7d"] = F["swvl1"] - np.vstack([F["swvl1"][:7], F["swvl1"][:-7]])
    t0 = time.perf_counter()
    fwi, fwi_state = run_fwi(B["t13"], rh13, B["wind13"], rain_fwi, months, lat)
    F.update(fwi)
    F["fwi_7d"] = roll_mean(F["fwi"], 7)
    F["fwi_max7d"] = roll_max(F["fwi"], 7)
    F["ffmc_3d"] = roll_mean(F["ffmc"], 3)
    P, nest_state = run_nesterov(B["t13"], d13, rain24)
    F["nesterov_log"] = np.log1p(P).astype(np.float32)
    print(f"[feat] FWI + Nesterov in {time.perf_counter()-t0:.0f}s", flush=True)

    # ---------------- anomalies vs train-only climatology
    for v in ("t_max", "rain_30d", "rain_90d", "swvl1", "vpd13_7d", "dc", "fwi_7d", "rh_min_7d"):
        mu, sd = doy_climatology(F[v], dates, CLIM_YEARS)
        di = doy_index(dates)
        F[f"{v}_z"] = ((F[v] - mu[di]) / np.maximum(sd[di], 1e-3 + 0.05 * np.abs(mu[di]))).astype(np.float32).clip(-8, 8)

    # ---------------- fire history (labels are counts on VN dates aligned to the weather cube)
    lab = {k: np.load(label_dir / f"{k}.npy", mmap_mode="r")[:, sl] for k in ("fire_forest", "fire_wild", "fire_agro", "frp_forest")}
    valid = np.load(label_dir / "label_valid.npy")
    n_lab = min(len(valid), len(dates))
    def pad(a):
        out = np.zeros((len(dates), n_c), dtype=np.float32)
        out[:n_lab] = a[:n_lab]
        return out
    ff_cnt = pad(lab["fire_forest"])
    ff = (ff_cnt > 0).astype(np.float32)
    wild = (pad(lab["fire_wild"]) > 0).astype(np.float32)
    agro_cnt = pad(lab["fire_agro"])
    agro = (agro_cnt > 0).astype(np.float32)
    vmask = np.zeros(len(dates), dtype=np.float32)
    vmask[:n_lab] = valid[:n_lab]
    vdays = {w: roll_sum(vmask[:, None], w)[:, 0] for w in (7, 30, 90, 365)}

    adj1 = neighbor_matrix(1, g=g)
    adj2 = neighbor_matrix(2, g=g)
    F["ff_cnt_1d"] = np.log1p(ff_cnt)
    F["ff_3d"] = roll_sum(ff, 3)
    F["ff_7d"] = roll_sum(ff, 7)
    F["ff_30d"] = roll_sum(ff, 30)
    F["ff_rate_90d"] = roll_sum(ff, 90) / np.maximum(vdays[90], 1)[:, None]
    F["ff_rate_365d"] = roll_sum(ff, 365) / np.maximum(vdays[365], 1)[:, None]
    F["days_since_ff"] = days_since(ff > 0, cap=1000)
    F["frp_7d_log"] = np.log1p(roll_sum(pad(lab["frp_forest"]), 7))
    ff7 = F["ff_7d"]
    F["nb1_ff_1d"] = spatial_sum(ff, adj1)
    F["nb1_ff_7d"] = spatial_sum(ff7, adj1)
    F["nb1_ff_30d"] = spatial_sum(F["ff_30d"], adj1)
    F["nb2_ff_7d"] = spatial_sum(ff7, adj2)
    F["nb2_ff_rate_365d"] = spatial_sum(F["ff_rate_365d"], adj2) / np.maximum(np.asarray(adj2.sum(axis=1)).ravel(), 1)[None, :]
    F["wild_7d"] = roll_sum(wild, 7)
    F["nb1_wild_30d"] = spatial_sum(roll_sum(wild, 30), adj1)
    F["agro_7d"] = roll_sum(agro, 7)
    F["nb2_agro_7d"] = spatial_sum(F["agro_7d"], adj2)
    F["nb2_agro_30d"] = spatial_sum(roll_sum(agro, 30), adj2)
    eco = g["ecoregion"].astype("category").cat.codes.to_numpy()
    reg = np.zeros((len(dates), n_c), dtype=np.float32)
    ff365 = roll_sum(ff, 365)
    for e in np.unique(eco):
        m = eco == e
        reg[:, m] = (ff365[:, m].mean(axis=1) / np.maximum(vdays[365], 1))[:, None]
    F["region_ff_rate_365d"] = reg
    F["label_valid_7d"] = np.repeat((vdays[7] / 7.0)[:, None], n_c, axis=1).astype(np.float32)

    # ---------------- v4.2 auxiliary "all sensors" fire activity (features only, never labels)
    # VIIRS of every sensor + every land cover (minus industrial) and MODIS Terra/Aqua, on feature days ending 17:00 VN
    # (see firms.rasterize_aux), plus how many sensors delivered data that day (constellation changes over time).
    vall = None
    if (label_dir / "aux_viirs_all.npy").is_file():
        aux = {k: np.load(label_dir / f"{k}.npy", mmap_mode="r") for k in ("aux_viirs_all", "aux_modis", "aux_n_viirs", "aux_n_modis")}
        vall_cnt = pad(aux["aux_viirs_all"][:, sl])
        mod_cnt = pad(aux["aux_modis"][:, sl])
        vall = (vall_cnt > 0).astype(np.float32)
        mod = (mod_cnt > 0).astype(np.float32)
        anyf = np.maximum(vall, mod)
        F["vall_cnt_1d"] = np.log1p(vall_cnt)
        F["vall_7d"] = roll_sum(vall, 7)
        F["vall_30d"] = roll_sum(vall, 30)
        F["nb1_vall_7d"] = spatial_sum(F["vall_7d"], adj1)
        F["nb2_vall_30d"] = spatial_sum(F["vall_30d"], adj2)
        F["modis_cnt_1d"] = np.log1p(mod_cnt)
        F["modis_7d"] = roll_sum(mod, 7)
        F["modis_30d"] = roll_sum(mod, 30)
        F["nb1_modis_7d"] = spatial_sum(F["modis_7d"], adj1)
        F["anyf_3d"] = roll_sum(anyf, 3)
        F["days_since_anyf"] = days_since(anyf > 0, cap=1000)
        for k in ("aux_n_viirs", "aux_n_modis"):
            n = np.zeros(len(dates), dtype=np.float32)
            n[:n_lab] = np.asarray(aux[k][:n_lab], dtype=np.float32)
            F[k.replace("aux_", "")] = np.repeat(roll_mean(n[:, None], 7), n_c, axis=1).astype(np.float32)  # n_viirs, n_modis
        print(f"[feat] all-sensor features: VIIRS-any cell-day rate={vall.mean():.4%}, MODIS cell-day rate={mod.mean():.4%}", flush=True)
    print("[feat] fire history done", flush=True)

    # ---------------- ENSO (ONI published ~10 days after month end -> use month-2 at as-of)
    oni = load_oni()
    m2 = (dates.to_period("M") - 2).to_timestamp()
    oni_v = oni.reindex(m2).ffill().fillna(0.0).to_numpy(dtype=np.float32)
    m5 = (dates.to_period("M") - 5).to_timestamp()
    oni_trend = oni_v - oni.reindex(m5).ffill().fillna(0.0).to_numpy(dtype=np.float32)
    F["oni_asof"] = np.repeat(oni_v[:, None], n_c, axis=1)
    F["oni_trend3m"] = np.repeat(oni_trend[:, None], n_c, axis=1)

    # ---------------- target-day climatologies (train years only) + leave-one-year-out versions
    clim_src = {
        "clim_ff": ff,
        "clim_ff_nb1": spatial_sum(ff, adj1) / np.maximum(np.asarray(adj1.sum(axis=1)).ravel(), 1)[None, :],
        "clim_agro_nb2": spatial_sum(agro, adj2) / np.maximum(np.asarray(adj2.sum(axis=1)).ravel(), 1)[None, :],
        "clim_rain24": rain24,
        "clim_rain_dayfrac": (rain24 >= 1.0).astype(np.float32),
        "clim_fwi": F["fwi"],
    }
    if vall is not None:
        clim_src["clim_vall"] = vall  # seasonality of *any* burning in the cell (train years only)
    clim_meta = {}
    if reuse_clim_dir is not None:
        import shutil

        for sub in ("clim", "clim_loyo"):
            for name in clim_src:
                shutil.copyfile(Path(reuse_clim_dir) / sub / f"{name}.npy", save_dir / sub / f"{name}.npy")
        clim_src = {name: None for name in clim_src}
    for name, x in clim_src.items():
        if x is None:
            continue
        mu, _ = doy_climatology(x, dates, CLIM_YEARS, half_window=10)
        np.save(save_dir / "clim" / f"{name}.npy", mu)
        loyo = np.zeros((len(CLIM_YEARS), 366, n_c), dtype=np.float32)
        for i, y in enumerate(CLIM_YEARS):
            mu_y, _ = doy_climatology(x, dates, [yy for yy in CLIM_YEARS if yy != y], half_window=10)
            loyo[i] = mu_y
        np.save(save_dir / "clim_loyo" / f"{name}.npy", loyo)
        clim_meta[name] = float(mu.mean())
    print("[feat] climatologies done", flush=True)

    # ---------------- save (from FEAT_START)
    keep = dates >= FEAT_START
    names = sorted(F)
    for k in names:
        np.save(save_dir / f"{k}.npy", np.asarray(F[k][keep], dtype=np.float32))
    np.save(save_dir / "dates.npy", dates[keep].values.astype("datetime64[D]"))
    # targets aligned with saved dates
    np.save(save_dir / "y_fire.npy", ff[keep].astype(np.int8))
    np.save(save_dir / "y_rain.npy", (rain24[keep] >= 1.0).astype(np.int8))
    np.save(save_dir / "label_valid.npy", vmask[keep].astype(bool))
    # operational state at the last day
    np.savez(save_dir / "state_last.npz", **{f"fwi_{k}": v for k, v in fwi_state.items()}, nesterov=nest_state,
             dry_days=F["dry_days"][-1], days_since_rain5=F["days_since_rain5"][-1], days_since_ff=F["days_since_ff"][-1])
    meta = {
        "built_at_vn": pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(),
        "feat_start": str(FEAT_START.date()),
        "last_date": str(dates[-1].date()),
        "n_days": int(keep.sum()),
        "n_cells": int(n_c),
        "state_features": names,
        "clim_features": list(clim_src),
        "clim_years": CLIM_YEARS,
        "label_start": str(LABEL_START),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        **(extra_meta or {}),
    }
    (save_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[feat] saved {len(names)} features x {keep.sum()} days -> {save_dir} ({meta['elapsed_s']}s)", flush=True)
    return meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(Path(a.out) if a.out else FEAT_DIR, a.max_cells)
