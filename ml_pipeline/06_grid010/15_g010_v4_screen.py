"""Grid 0.1° v4 — LOCAL screening of the new feature groups (fold B: train 2012-03..2022, tune 2023, eval 2024). CPU only.

Tier A (hotspot cells, label = fire in the cell in t0+1..t0+k), like WBNnR:
    A_base = 153 v5 features + simulated NWP with radiation (v3 pools)       A_new = A_base + all v4 groups
Tier B (new-fire watch zones): rows = CLEAN cells (no fire in their 3×3 during t0-6..t0),
    label = fire anywhere in the 3×3 block in t0+1..t0+k.
    B_base = same features as A_base                                         B_new = B_base + v4 groups + 3×3 block means
Extra tiers: B2 = block label on ALL rows (not only clean), Aw = tier A with new-fire positives weighted x3.
Group ablations: A_new-<group> / B_new-<group> drop one group (hist, dist, wind, soil, modis, blk).

Screening settings (cheaper than the Modal protocol, identical for every variant → paired comparisons are fair):
    negatives 5 % (weight 1/rate), LightGBM 'regularised' with learning_rate 0.05, 8 threads, early stop 100.
Not yet: FORECAST wind/cloud for the target days (needs the Open-Meteo error pools, still downloading).

Metrics on eval 2024 (paired day bootstrap, 300 reps):
    A: PR-AUC; TP at the base model's alerts/day; new-event 3×3 coverage at the same alerts/day.
    B: new-event 3×3 coverage with N = 20 / 40 / 80 zones/day (clean cells, non-max suppression), vs v3's p and B_base.
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/15_g010_v4_screen.py \
        --runs A_base_24h,A_new_24h,...   (then)  --report
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.features.cube import CLIM_YEARS  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402
from vnfire.models.train import CORE_CONFIGS  # noqa: E402

HERE = Path(__file__).resolve().parent


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


cov = _mod("cov", "11_g010_fresh_event_coverage.py")
curve = _mod("curve", "11b_g010_fresh_coverage_curve.py")

LABEL = os.environ.get("G010_LABEL", "l0")  # lu = v5 multi-sensor union label + overlay cube (script 18) + v4 features rebuilt on it
FEAT_DIR = ROOT / "data" / "v5" / "cube" / "feat_lu" if LABEL == "lu" else None
V4 = ROOT / "data" / "v5" / "cube" / "v4feat_lu" if LABEL == "lu" else ROOT / "data" / "v4" / "cube" / "v4feat"
POOLS_V4 = os.environ.get("V4SCREEN_POOLS", "v3") == "v4"  # v4 = pools joined with Open-Meteo wind (fewer rows): compare only within one pool set
RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / (("runs_v4screen_p4" if POOLS_V4 else "runs_v4screen") + ({"A": "_foldA", "F5": "_foldF5", "T": "_foldT"}.get(os.environ.get("V4SCREEN_FOLD", "B"), "")) + ("_lu" if LABEL == "lu" else ""))
V3RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v3"
POOLS = ROOT / "data" / "v4" / "interim" / "nwp" / ("error_pools_v4_2024.parquet" if POOLS_V4 else "error_pools_v3_2024.parquet")
EXTRA = ROOT / "data" / "v4" / "cube" / "extra"
REPORT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_v4_screen.json"
FOLD_ID = os.environ.get("V4SCREEN_FOLD", "B")  # A = train ..2021, tune 2022, eval 2023 (confirmation fold)
_FOLDS = {
    "A": {"train": ("2012-03-01", "2021-12-31"), "tune": ("2022-01-01", "2022-12-31"), "eval": ("2023-01-01", "2023-12-31")},
    "B": {"train": ("2012-03-01", "2022-12-31"), "tune": ("2023-01-01", "2023-12-31"), "eval": ("2024-01-01", "2024-12-31")},
    # F5 = v5 production fit: all data to 2025, early stopping + calibration on 2026-01..07 (before the FIRMS gap of
    # 2026-08-01..09-22); 'eval' = the days after the gap, information only (the 2025-26 Test was already spent by v3).
    "F5": {"train": ("2012-03-01", "2025-12-31"), "tune": ("2026-01-01", "2026-07-31"), "eval": ("2026-10-23", "2026-12-10")},
    # T = the real Test 2025-01-01..2026-12-10 with v3's final split (train ..2023, tune 2024): scored, never fitted
    "T": {"train": ("2012-03-01", "2023-12-31"), "tune": ("2024-01-01", "2024-12-31"), "eval": ("2025-01-01", "2026-12-10")},
}
FOLD = _FOLDS[FOLD_ID]
SAVE_MODELS = os.environ.get("G010_SAVE_MODEL", "") == "1"
NEG_RATE, TUNE_RATE, REGION_ALPHA = 0.05, 0.102, 0.5
CLEAN_W = 3.0
INJ_SEED = {"train": 0, "tune": 5, "eval": 12}
NWP_VARS = ("t_max", "rh_min", "vpd13", "wind_max", "rain24", "srad")
RAIN_BINS = np.array([0.0, 0.1, 1.0, 5.0, 15.0, 40.0, np.inf])
GROUPS = {
    "hist": ["ep_n90", "ep_n365", "ep_len_last", "ep_since_start", "ep_gap_med", "ep_ratio", "ff_ly_pm15", "ff_2y_pm15"],
    "dist": ["dist_ff_1d", "dist_ff_7d", "dist_any_3d", "n_ff_r3_7d"],
    "wind": ["u13", "v13", "upw_ff_1d", "upw_ff_3d", "upcos_ff_7d", "nb_below_ff_3d"],
    "soil": ["swvl2", "swvl3", "swvl2_chg30", "swvl3_anom"],
    "modis": ["ndvi", "evi", "ndmi", "lst", "ndvi_anom", "ndmi_anom", "lst_anom", "ndvi_chg32", "ndmi_chg32", "vi_age", "lst_age"],
    "blk": ["b3_ndvi", "b3_ndmi", "b3_lst", "b3_swvl2", "b3_fwi", "b3_vpd13", "b3_rh_min", "b3_nesterov_log", "b3_ff_rate_365d",
            "b3_rain_7d", "b3s_forest_ratio", "b3s_fuel_ratio", "b3s_px_pop_log_mean", "b3s_road_density_km_per_km2"],
}
K = {"24h": 1, "48h": 2, "72h": 3}
SENSOR2_START = "2018-04-01"
# R3 random search (fixed seed -> reproducible): overrides of CORE_CONFIGS["regularised"]; hp0 = the regularised config itself
_hr = np.random.default_rng(2026)
HP_GRID = [{}] + [dict(num_leaves=int(_hr.choice([31, 63, 127, 255])), min_data_in_leaf=int(_hr.choice([500, 1000, 2000, 4000])),
                       feature_fraction=float(_hr.choice([0.3, 0.45, 0.6, 0.8])), lambda_l2=float(_hr.choice([5.0, 20.0, 50.0, 150.0])),
                       extra_trees=bool(_hr.choice([True, False])), min_gain_to_split=float(_hr.choice([0.0, 0.0, 1.0])))
                  for _ in range(11)]  # NOAA-20 joins S-NPP; from 2026-11-02 NOAA-20 + NOAA-21 -> 2 VIIRS sensors in operations
B3 = np.ones((3, 3), bool)


def parse(name: str) -> dict:
    """A_base_24h | A_new_24h | A_new-wind_72h | A_new+fcw_24h | B_base_24h | B_new-blk_72h"""
    tier, fs, h = name.split("_")
    fcw = "+fcw" in fs
    cond = "+cond" in fs  # U-cond: scheduled number of VIIRS sensors over the label window (known in advance)
    y18 = "+y18" in fs    # U-2018: train only from 2018-04 (constant 2-sensor constellation)
    import re
    m_hp = re.search(r"\+hp(\d+)", fs)
    hp = int(m_hp.group(1)) if m_hp else None
    m_sd = re.search(r"\+s(\d+)", fs)  # bagging member: other negative sample, NWP-noise draw and LightGBM seed
    seed = int(m_sd.group(1)) if m_sd else 0
    fs = re.sub(r"\+s\d+", "", fs)
    fs = re.sub(r"\+hp\d+", "", fs).replace("+fcw", "").replace("+cond", "").replace("+y18", "")
    drop = fs.split("-")[1] if "-" in fs else None
    groups = [] if fs.startswith("base") else [g for g in GROUPS if g != drop and (tier.startswith("B") or g != "blk")]
    return {"name": name, "tier": tier, "k": K[h], "h": h, "groups": groups, "fcw": fcw, "cond": cond, "y18": y18, "hp": hp, "seed": seed}


def fcw_names(k: int) -> list[str]:
    return [f"nwp_{x}_d{j}" for j in range(1, k + 1) for x in ("u13", "v13")] + ["nwp_upw_ff3_d1", "nwp_upw_ff3_win"]


def nwp_names(k: int) -> list[str]:
    names = [f"nwp_{x}_d{j}" for j in range(1, k + 1) for x in NWP_VARS]
    return names + ["nwp_rain_sum_win", "nwp_dry_run_end", "nwp_vpd13_max_win", "nwp_rh_min_min_win", "nwp_wind_max_win",
                    "W_clim_ff", "nwp_srad_min_win", "nwp_srad_sum_win"]


class Injector:
    def __init__(self, pools: pd.DataFrame, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        cols = ["res_t_max", "res_rh_min", "res_vpd13", "res_wind_max", "rain24", "res_srad"] + (["res_u13", "res_v13"] if POOLS_V4 else [])
        self.groups = {tuple(int(x) for x in key): g[cols].to_numpy(np.float32) for key, g in pools.groupby(["lead", "dry_season", "rain_bin"])}
        self.ncol = len(cols)
        self.fallback = {int(k): g[cols].to_numpy(np.float32) for k, g in pools.groupby("lead")}

    def draw(self, lead: int, dry: np.ndarray, truth_rain: np.ndarray) -> np.ndarray:
        rb = np.digitize(truth_rain, RAIN_BINS[1:-1])
        out = np.zeros((len(truth_rain), self.ncol), np.float32)
        for d in (0, 1):
            for b in np.unique(rb):
                idx = np.nonzero((dry == d) & (rb == b))[0]
                if len(idx):
                    pool = self.groups.get((lead, d, int(b)))
                    if pool is None or len(pool) < 20:
                        pool = self.fallback[lead]
                    out[idx] = pool[self.rng.integers(0, len(pool), size=len(idx))]
        return out


class Ctx:
    def __init__(self) -> None:
        self.S = FeatureStore(mmap=True) if FEAT_DIR is None else FeatureStore(feat_dir=FEAT_DIR, mmap=True)
        self.R = cov.Raster(self.S.grid)
        self.nD, self.nC = len(self.S.dates), self.S.n_cells
        self.pools = pd.read_parquet(POOLS)
        self.v4 = {p.stem: np.load(p, mmap_mode="r") for p in V4.glob("*.npy")}
        YF = np.asarray(self.S.y_fire, dtype=np.int8)
        self.YF = YF
        # clean mask: no fire in the 3x3 during t-6..t
        cs = np.cumsum(YF, axis=0, dtype=np.int32)
        f7 = cs.copy()
        f7[7:] -= cs[:-7]
        self.clean = np.empty((self.nD, self.nC), bool)
        for t in range(self.nD):
            self.clean[t] = ~self.R.dilate(f7[t] > 0, 1)
        self._lab: dict = {}
        self.U13 = np.load(EXTRA / "u13.npy", mmap_mode="r")
        self.V13 = np.load(EXTRA / "v13.npy", mmap_mode="r")
        f3 = cs.copy()
        f3[3:] -= cs[:-3]
        self.ff3 = f3 > 0
        # 5x5 neighbour table: (cells, 24) indices (-1 outside the grid) and the neighbour→cell unit offsets
        lut = {(a, b): c for c, (a, b) in enumerate(zip(self.R.i, self.R.j))}
        self.offs = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if (di, dj) != (0, 0)]
        self.NB = np.array([[lut.get((a + di, b + dj), -1) for di, dj in self.offs] for a, b in zip(self.R.i, self.R.j)], np.int64)

    def labels(self, tier: str, k: int):
        key = (tier, k)
        if key not in self._lab:
            S, nD = self.S, self.nD
            Yw = np.zeros((nD, self.nC), np.int8)
            Vw = np.zeros(nD, bool)
            Vw[: nD - k] = True
            for j in range(1, k + 1):
                Yw[: nD - j] = np.maximum(Yw[: nD - j], S.y_fire[j:])
                Vw[: nD - j] &= S.label_valid[j:]
            if tier.startswith("B"):  # B (clean rows) and B2 (all rows): block label
                Yb = np.zeros_like(Yw)
                for t in range(nD):
                    Yb[t] = self.R.dilate(Yw[t] > 0, 1)
                Yw = Yb
            self._lab[key] = (Yw, Vw)
        return self._lab[key]


def clim_ff_at(S, T, cell):
    d = S.dates[0] + pd.to_timedelta(T, unit="D")
    doy = (d.dayofyear.to_numpy() - 1).clip(0, 365)
    yi = d.year.to_numpy() - CLIM_YEARS[0]
    v = S.clim["clim_ff"][doy, cell].astype(np.float64)
    m = (yi >= 0) & (yi < len(CLIM_YEARS))
    v[m] = S.clim_loyo["clim_ff"][yi[m], doy[m], cell[m]]
    return v


def run(spec: dict, ctx: Ctx) -> dict:
    import lightgbm as lgb

    t_all = time.time()
    S, k, tier = ctx.S, spec["k"], spec["tier"]
    log = lambda m: print(f"[{spec['name']} {time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    Yw, Vw = ctx.labels(tier, k)
    new = [n for g in spec["groups"] for n in GROUPS[g]]
    names = S.feature_names() + nwp_names(k) + (fcw_names(k) if spec["fcw"] else []) + new + (["nsens_plan_win"] if spec.get("cond") else [])
    nsens = np.where(pd.DatetimeIndex(S.dates) < pd.Timestamp(SENSOR2_START), 1.0, 2.0).astype(np.float32)
    nsens = np.concatenate([nsens, np.full(8, 2.0, np.float32)])
    train_win = (SENSOR2_START, FOLD["train"][1]) if spec.get("y18") else FOLD["train"]
    sd = spec.get("seed", 0)
    inj = {p: Injector(ctx.pools, s + (1000 * sd if p == "train" else 0)) for p, s in INJ_SEED.items()}
    F = S.F

    def t0_range(win, warm=0):
        a, b = S.date_index(win[0]), min(S.date_index(win[1]), ctx.nD - 1)
        t = np.arange(max(a - 1, warm), b - k + 1)
        return t[Vw[t]]

    def sample(win, rate, seed):
        rng = np.random.default_rng(seed)
        ts = t0_range(win, warm=60)
        Y = Yw[ts]
        M = ctx.clean[ts] if tier == "B" else np.ones_like(Y, bool)
        pi_, pc = np.nonzero((Y == 1) & M)
        n_neg = int(round(int(((Y == 0) & M).sum()) * rate))
        ri = rng.integers(0, len(ts), size=int(n_neg * 2.2) + 10)
        rc = rng.integers(0, ctx.nC, size=len(ri))
        ok = (Y[ri, rc] == 0) & M[ri, rc]
        ri, rc = ri[ok][:n_neg], rc[ok][:n_neg]
        return {"t0": np.concatenate([ts[pi_], ts[ri]]), "cell": np.concatenate([pc, rc]),
                "y": np.concatenate([np.ones(len(pi_)), np.zeros(len(ri))]).astype(np.int8),
                "w": np.concatenate([np.ones(len(pi_)), np.full(len(ri), 1.0 / rate)])}

    def grid(win):
        ts = t0_range(win)
        TT, CC = np.meshgrid(ts, np.arange(ctx.nC), indexing="ij")
        t, c = TT.ravel(), CC.ravel()
        if tier == "B":
            m = ctx.clean[t, c]
            t, c = t[m], c[m]
        return {"t0": t, "cell": c, "y": Yw[t, c].astype(np.int8)}

    def pos_factor(win):
        Y = Yw[t0_range(win, warm=60)] > 0
        rc, nat = Y.mean(0), Y.mean()
        rr = np.array([rc[m].mean() for m in S.region_members])
        f = (nat / np.maximum(rr, 1e-6)) ** REGION_ALPHA
        ppr = np.array([Y[:, m].sum() for m in S.region_members], dtype=np.float64)
        return (f / (np.sum(f * ppr) / ppr.sum()))[S.region]

    def nwp(t0, cell, ij: Injector):
        n = len(t0)
        cols, rain_sum = [], np.zeros(n, np.float32)
        run_ = F["dry_days"][t0, cell].astype(np.float32).copy()
        vmax, rmin, wmax = np.full(n, -np.inf, np.float32), np.full(n, np.inf, np.float32), np.full(n, -np.inf, np.float32)
        smin, ssum, wclim = np.full(n, np.inf, np.float32), np.zeros(n, np.float32), np.ones(n)
        wcols, usum, vsum, u1, v1 = [], np.zeros(n, np.float32), np.zeros(n, np.float32), None, None
        for j in range(1, k + 1):
            tj = t0 + j
            dry = np.isin(S.dates[tj].month.to_numpy(), [11, 12, 1, 2, 3, 4]).astype(np.int64)
            dr = ij.draw(j, dry, F["rain24"][tj, cell])
            tmax = F["t_max"][tj, cell] + dr[:, 0]
            rh = np.clip(F["rh_min"][tj, cell] + dr[:, 1], 1, 100)
            vpd = np.maximum(F["vpd13"][tj, cell] + dr[:, 2], 0)
            wind = np.maximum(F["wind_max"][tj, cell] + dr[:, 3], 0)
            rain = np.maximum(dr[:, 4], 0.0)
            sr = np.clip(F["srad"][tj, cell] + dr[:, 5], 0, 40)
            cols += [tmax, rh, vpd, wind, rain, sr]
            smin, ssum = np.minimum(smin, sr), ssum + sr
            rain_sum += rain
            run_ = np.where(rain < 1.0, run_ + 1.0, 0.0)
            vmax, rmin, wmax = np.maximum(vmax, vpd), np.minimum(rmin, rh), np.maximum(wmax, wind)
            wclim *= 1 - clim_ff_at(S, tj, cell)
            if spec["fcw"]:
                uf = ctx.U13[tj, cell] + dr[:, 6]
                vf = ctx.V13[tj, cell] + dr[:, 7]
                wcols += [uf, vf]
                usum, vsum = usum + uf, vsum + vf
                if j == 1:
                    u1, v1 = uf, vf
        cols += [rain_sum, run_, vmax, rmin, wmax, (1 - wclim).astype(np.float32), smin, ssum]
        if spec["fcw"]:
            nb = ctx.NB[cell]
            fire = np.where(nb >= 0, ctx.ff3[t0[:, None], np.maximum(nb, 0)], False)

            def upw(u, v):
                spd = np.hypot(u, v)
                tot = np.zeros(n, np.float32)
                for q, (di, dj) in enumerate(ctx.offs):
                    dist = np.hypot(di, dj)
                    cosv = ((-dj) * u + (-di) * v) / (dist * np.maximum(spd, 1e-6))
                    tot += fire[:, q] * np.maximum(cosv, 0) * spd / dist
                return tot

            cols += wcols + [upw(u1, v1), upw(usum / k, vsum / k)]
        return np.column_stack(cols).astype(np.float32)

    def X_of(d, part, sel=None):
        if sel is not None:
            d = {kk: v[sel] for kk, v in d.items()}
        out = np.empty((len(d["t0"]), len(names)), np.float32)
        for i in range(0, len(out), 200_000):
            s = slice(i, i + 200_000)
            t0, c = d["t0"][s].astype(np.int64), d["cell"][s].astype(np.int64)
            blocks = [S.make_X(t0, c, np.full(len(t0), k), use_loyo=True), nwp(t0, c, inj[part])]
            if new:
                blocks.append(np.column_stack([ctx.v4[n][c] if n.startswith("b3s_") else ctx.v4[n][t0, c] for n in new]).astype(np.float32))
            if spec.get("cond"):
                blocks.append(np.mean([nsens[t0 + j] for j in range(1, k + 1)], axis=0)[:, None])
            out[s] = np.hstack(blocks)
        return out

    tr = sample(train_win, NEG_RATE, 1 + 100 * sd)
    pf = pos_factor(train_win)
    tr["w"] = tr["w"].astype(np.float64)
    pos = tr["y"] > 0
    tr["w"][pos] *= pf[tr["cell"][pos]]
    if tier == "Aw":  # emphasise NEW fires: positives whose 3x3 was fire-free for 7 days get weight x CLEAN_W
        cl = ctx.clean[tr["t0"], tr["cell"]] & pos
        tr["w"][cl] *= CLEAN_W
    va = sample(FOLD["tune"], TUNE_RATE, 2)
    log(f"{len(names)} features ({len(new)} new); train rows {len(tr['y']):,} (pos {int(pos.sum()):,}); tune {len(va['y']):,}")
    params = dict(CORE_CONFIGS["regularised"], learning_rate=0.05, num_threads=8, verbose=-1, **({"seed": sd} if sd else {}))
    if spec.get("hp") is not None:
        params.update(HP_GRID[spec["hp"]])
        log(f"hp{spec['hp']}: {HP_GRID[spec['hp']]}")
    dtr = lgb.Dataset(X_of(tr, "train"), label=tr["y"], weight=tr["w"], feature_name=names, free_raw_data=True)
    dva = lgb.Dataset(X_of(va, "tune"), label=va["y"], weight=va["w"], feature_name=names, reference=dtr, free_raw_data=True)
    bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    del dtr, dva
    out = {"spec": spec, "names": names, "rounds": int(bst.best_iteration), "parts": {}}
    if SAVE_MODELS:
        mdir = RUNS / "models"
        mdir.mkdir(parents=True, exist_ok=True)
        bst.save_model(str(mdir / f"{spec['name']}.txt"), num_iteration=bst.best_iteration)
        (mdir / f"{spec['name']}.json").write_text(json.dumps({"spec": spec, "names": names, "rounds": int(bst.best_iteration), "params": params,
                                                               "fold": FOLD, "label": LABEL, "neg_rate": NEG_RATE, "pools": str(POOLS.name)},
                                                              indent=1, default=str), encoding="utf-8")
        log(f"model saved -> {mdir / (spec['name'] + '.txt')}")
    log(f"trained {out['rounds']} rounds ({time.time() - t_all:.0f}s)")
    for part in ("tune", "eval"):
        r = grid(FOLD[part])
        p = np.concatenate([bst.predict(X_of(r, part, slice(i, i + 200_000)), num_iteration=bst.best_iteration)
                            for i in range(0, len(r["y"]), 200_000)])
        out["parts"][part] = {"p": p.astype(np.float32), "y": r["y"], "t0": r["t0"].astype(np.int32), "cell": r["cell"].astype(np.int16)}
    imp = bst.feature_importance("gain")
    out["top_features"] = [[n, round(float(g / imp.sum()), 4)] for n, g in sorted(zip(names, imp), key=lambda x: -x[1])[:30]]
    newset = set(new) | (set(fcw_names(k)) if spec["fcw"] else set())
    out["new_gain_share"] = round(float(sum(g for n, g in zip(names, imp) if n in newset) / imp.sum()), 4)
    e = out["parts"]["eval"]
    out["eval_pr_auc"] = round(float(ap(e["y"], e["p"])), 5)
    out["elapsed_s"] = round(time.time() - t_all)
    log(f"eval PR-AUC {out['eval_pr_auc']} · new-feature gain share {out['new_gain_share']} · {out['elapsed_s']}s")
    return out


# ---------------------------------------------------------------------------------------------------------------- report
def day_frames(ctx: Ctx, part: dict) -> pd.DataFrame:
    return pd.DataFrame({"t0": part["t0"], "cell": part["cell"].astype(int), "p": part["p"], "y": part["y"].astype(bool)})


def events_by_day(ctx: Ctx, k: int, days: np.ndarray):
    """per t0: (label raster of new-fire events, n events) — identical definition to 11_g010_fresh_event_coverage."""
    Yw, _ = ctx.labels("A", k)
    out = {}
    for t0 in days:
        lab, n = ndimage.label(ctx.R.to2d((Yw[t0] > 0) & ctx.clean[t0]), structure=B3)
        out[int(t0)] = (lab, n)
    return out


def coverage_topk(ctx, ev, score_by_day: dict, kday: int) -> pd.DataFrame:
    """tier A: the day's top-k cells (no restriction) — new events with an alert inside their 3x3."""
    rows = []
    for t0, (lab, n) in ev.items():
        sc = score_by_day.get(t0)
        if n == 0 or sc is None:
            rows.append((t0, n, 0))
            continue
        a = np.zeros(ctx.nC, bool)
        a[np.argsort(-sc)[:kday]] = True
        hit = (np.asarray(ndimage.maximum(ctx.R.to2d(ctx.R.dilate(a, 1)), lab, np.arange(1, n + 1))) > 0).sum()
        rows.append((t0, n, int(hit)))
    return pd.DataFrame(rows, columns=["t0", "n", "hit"])


def coverage_per_day(ctx, ev, score_by_day: dict, n_zones: int) -> pd.DataFrame:
    rows = []
    for t0, (lab, n) in ev.items():
        if n == 0:
            rows.append((t0, 0, 0))
            continue
        sc = score_by_day.get(t0)
        if sc is None:
            rows.append((t0, n, 0))
            continue
        order = curve.nms_order(sc, ctx.clean[t0] & np.isfinite(sc), ctx.R, n_zones)
        a = np.zeros(ctx.nC, bool)
        a[order] = True
        hit = (np.asarray(ndimage.maximum(ctx.R.to2d(ctx.R.dilate(a, 1)), lab, np.arange(1, n + 1))) > 0).sum()
        rows.append((t0, n, int(hit)))
    return pd.DataFrame(rows, columns=["t0", "n", "hit"])


def scores_by_day(df: pd.DataFrame, n_cells: int) -> dict:
    out = {}
    for t0, d in df.groupby("t0"):
        s = np.full(n_cells, -np.inf)
        s[d["cell"].to_numpy()] = d["p"].to_numpy()
        out[int(t0)] = s
    return out


def boot_ratio(a: pd.DataFrame, b: pd.DataFrame, reps=300, seed=0):
    """paired day bootstrap of coverage(a) - coverage(b); a, b aligned on t0 with columns n, hit."""
    m = a.merge(b, on="t0", suffixes=("_a", "_b"))
    n, ha, hb = m["n_a"].to_numpy(), m["hit_a"].to_numpy(), m["hit_b"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), size=(reps, len(m)))
    d = ha[idx].sum(1) / np.maximum(n[idx].sum(1), 1) - hb[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return {"a": round(ha.sum() / n.sum(), 4), "b": round(hb.sum() / n.sum(), 4), "diff": round(float(d.mean()), 4),
            "lo": round(float(np.quantile(d, 0.025)), 4), "hi": round(float(np.quantile(d, 0.975)), 4)}


def boot_pr(df_a: pd.DataFrame, df_b: pd.DataFrame, reps=100, seed=0):
    m = df_a.merge(df_b, on=["t0", "cell"], suffixes=("_a", "_b"))
    days = m["t0"].unique()
    g = {t: i for i, t in enumerate(days)}
    di = m["t0"].map(g).to_numpy()
    order = np.argsort(di, kind="stable")
    m, di = m.iloc[order], di[order]
    starts = np.searchsorted(di, np.arange(len(days)))
    ends = np.append(starts[1:], len(di))
    y, pa, pb = m["y_a"].to_numpy(), m["p_a"].to_numpy(), m["p_b"].to_numpy()
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(reps):
        pick = rng.integers(0, len(days), len(days))
        ix = np.concatenate([np.arange(starts[i], ends[i]) for i in pick])
        ds.append(ap(y[ix], pa[ix]) - ap(y[ix], pb[ix]))
    ds = np.asarray(ds)
    return {"a": round(float(ap(y, pa)), 4), "b": round(float(ap(y, pb)), 4), "diff": round(float(ap(y, pa) - ap(y, pb)), 4),
            "lo": round(float(np.quantile(ds, 0.025)), 4), "hi": round(float(np.quantile(ds, 0.975)), 4)}


def tp_at_k(df: pd.DataFrame, kday: int) -> pd.DataFrame:
    r = df.groupby("t0")["p"].rank(ascending=False, method="first")
    a = r <= kday
    return df.assign(a=a).groupby("t0").apply(lambda d: pd.Series({"n": int(d["y"].sum()), "hit": int((d["a"] & d["y"]).sum())}),
                                             include_groups=False).reset_index()


def report(ctx: Ctx) -> None:
    res: dict = {}
    have = {p.stem: p for p in RUNS.glob("*.pkl")}
    load = lambda n: pickle.loads(have[n].read_bytes())  # noqa: E731
    for h, k in K.items():
        R: dict = {}
        v3 = pickle.loads((V3RUNS / f"WBNnR_B_{h}.pkl").read_bytes())
        v3e = day_frames(ctx, v3["parts"]["eval"])
        days = np.sort(v3e["t0"].unique())
        ev = events_by_day(ctx, k, days)
        sc_v3 = scores_by_day(v3e, ctx.nC)
        # ---- tier A
        if f"A_base_{h}" in have:
            base = load(f"A_base_{h}")
            be = day_frames(ctx, base["parts"]["eval"])
            tu = base["parts"]["tune"]
            iso = IsotonicRegression(out_of_bounds="clip").fit(tu["p"], tu["y"])
            th = best_f1_threshold(np.asarray(tu["y"]), iso.predict(tu["p"]))
            kday = int(round((iso.predict(be["p"]) >= th).sum() / len(days)))
            R["A_alerts_per_day"] = kday
            cb = tp_at_k(be, kday)
            fb = coverage_topk(ctx, ev, scores_by_day(be, ctx.nC), kday)
            R["A_base_new_event_cov"] = round(fb["hit"].sum() / max(fb["n"].sum(), 1), 4)
            for n in sorted(x for x in have if x.startswith("A_") and x.endswith(h) and x != f"A_base_{h}"):
                o = load(n)
                oe = day_frames(ctx, o["parts"]["eval"])
                R[n] = {"pr_auc_vs_base": boot_pr(oe, be), "tp_at_k_vs_base": boot_ratio(tp_at_k(oe, kday), cb),
                        "new_event_cov_vs_base": boot_ratio(coverage_topk(ctx, ev, scores_by_day(oe, ctx.nC), kday), fb),
                        "rounds": o["rounds"], "new_gain_share": o["new_gain_share"],
                        "top_new": [x for x in o["top_features"] if x[0] in sum(GROUPS.values(), [])][:10]}
                print(h, n, json.dumps(R[n], ensure_ascii=False), flush=True)
        # ---- tier B
        for nz in (20, 40, 80):
            cv3 = coverage_per_day(ctx, ev, sc_v3, nz)
            R[f"cov_v3_N{nz}"] = round(cv3["hit"].sum() / cv3["n"].sum(), 4)
            for n in sorted(x for x in have if x.startswith("B_") and x.endswith(h)):
                o = load(n)
                c = coverage_per_day(ctx, ev, scores_by_day(day_frames(ctx, o["parts"]["eval"]), ctx.nC), nz)
                R.setdefault(n, {"rounds": o["rounds"], "new_gain_share": o["new_gain_share"],
                                 "top": o["top_features"][:12]})[f"N{nz}_vs_v3"] = boot_ratio(c, cv3)
                if n != f"B_base_{h}" and f"B_base_{h}" in have:
                    cb_ = coverage_per_day(ctx, ev, scores_by_day(day_frames(ctx, load(f"B_base_{h}")["parts"]["eval"]), ctx.nC), nz)
                    R[n][f"N{nz}_vs_B_base"] = boot_ratio(c, cb_)
        res[h] = R
        print(h, json.dumps({k_: v for k_, v in R.items() if k_.startswith(("cov", "B_"))}, ensure_ascii=False), flush=True)
    REPORT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", REPORT, flush=True)


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--runs", default="")
    ap_.add_argument("--report", action="store_true")
    a = ap_.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    ctx = Ctx()
    for n in [x for x in a.runs.split(",") if x]:
        p = RUNS / f"{n}.pkl"
        if p.is_file():
            print(f"[screen] cached {n}", flush=True)
            continue
        p.write_bytes(pickle.dumps(run(parse(n), ctx)))
    if a.report:
        report(ctx)


if __name__ == "__main__":
    main()
