"""Grid 0.1° — v3 (ONE Modal session): validate the v3 NWP data package on the folds and train the final models.

Model = WBNn of v2 (reports/GRID010_V2_WINDOW_TRAIN_REPORT.md): one LightGBM 'regularised' per window (24h/48h/72h,
label = fire on ANY day t0+1..t0+k), v5 features + per-day forecast weather, negatives 15 %, region weights 0.5.

Variants:
  WBNn   v2 data: forecast error pools from 16 cells (vnfire archive), no radiation.               (pools v2)
  WBNnR  v3 data: error pools from 64 cells (06_fetch_openmeteo_prevruns.py) + forecast solar radiation per day
         (srad 07→16h, ≈ midday/afternoon cloudiness) + window min/sum of radiation.                (pools v3)

Jobs (12):
  WBNnR × folds A/B × 3 windows  → decide v3 vs v2 data on pseudo-test 2023/2024 (WBNn fold runs are cached in runs_win)
  WBNn, WBNnR × fold F × 3 windows → FINAL: train 2012-03 → 2023, early stopping on 2024, predict 2024 (threshold) and
         the real Test 2025-01-01 → 2026-12-10 with simulated NWP. The booster text is returned so the real-forecast
         check (64 cells) runs locally. Which final model is scored on Test is decided from the folds only (08_*.py).
LEAK GUARD: no train/tune day after 2024-12-31; the Test window is only predicted, never fitted.

Run: env/Scripts/python.exe ml_pipeline/06_grid010/07_g010_v3_final_modal.py [--smoke]
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v3"
VOL_NAME = "wildfire-g010-data"
POOLS = {"v2": "data/v4/interim/nwp/error_pools_2024.parquet", "v3": "data/v4/interim/nwp/error_pools_v3_2024.parquet"}
SMOKE = "--smoke" in sys.argv or "--local-smoke" in sys.argv
LAST_FIT = "2024-12-31"
FOLDS = {
    "A": {"train": ("2012-03-01", "2021-12-31"), "tune": ("2022-01-01", "2022-12-31"), "eval": ("2023-01-01", "2023-12-31")},
    "B": {"train": ("2012-03-01", "2022-12-31"), "tune": ("2023-01-01", "2023-12-31"), "eval": ("2024-01-01", "2024-12-31")},
    "F": {"train": ("2012-03-01", "2023-12-31"), "tune": ("2024-01-01", "2024-12-31"), "eval": ("2025-01-01", "2026-12-10")},
}
WINDOWS = {"24h": 1, "48h": 2, "72h": 3}
VARIANTS = {"WBNn": {"pools": "v2", "rad": False}, "WBNnR": {"pools": "v3", "rad": True}}
NEG_RATE = 0.15
REGION_ALPHA = 0.5
INJ_SEED = {"train": 0, "tune": 5, "eval": 12}
NWP_VARS = ("t_max", "rh_min", "vpd13", "wind_max", "rain24")
RAIN_BINS = np.array([0.0, 0.1, 1.0, 5.0, 15.0, 40.0, np.inf])

app = modal.App("wildfire-g010-v3-final")
VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
IMG = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgomp1")
    .pip_install("lightgbm==4.7.0", "scikit-learn==1.9.1", "scipy", "pandas==3.0.6", "pyarrow", "numpy", "pyyaml", "requests")
    .env({"VNFIRE_ROOT": "/root", "VNFIRE_DATA": "/vol/data", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("vnfire")
)


def nwp_names(k: int, rad: bool) -> list[str]:
    v = NWP_VARS + (("srad",) if rad else ())
    names = [f"nwp_{x}_d{j}" for j in range(1, k + 1) for x in v]
    names += ["nwp_rain_sum_win", "nwp_dry_run_end", "nwp_vpd13_max_win", "nwp_rh_min_min_win", "nwp_wind_max_win", "W_clim_ff"]
    if rad:
        names += ["nwp_srad_min_win", "nwp_srad_sum_win"]
    return names


class Injector:
    """Joint empirical forecast errors conditioned on (lead, dry season, truth-rain bin) — vnfire ErrorInjector + srad."""

    def __init__(self, pools, rad: bool, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        cols = ["res_t_max", "res_rh_min", "res_vpd13", "res_wind_max", "rain24"] + (["res_srad"] if rad else [])
        self.groups = {tuple(int(x) for x in key): g[cols].to_numpy(np.float32) for key, g in pools.groupby(["lead", "dry_season", "rain_bin"])}
        self.fallback = {int(k): g[cols].to_numpy(np.float32) for k, g in pools.groupby("lead")}

    def draw(self, lead: int, dry: np.ndarray, truth_rain: np.ndarray) -> np.ndarray:
        rb = np.digitize(truth_rain, RAIN_BINS[1:-1])
        out = None
        for d in (0, 1):
            for b in np.unique(rb):
                idx = np.nonzero((dry == d) & (rb == b))[0]
                if len(idx) == 0:
                    continue
                pool = self.groups.get((lead, d, int(b)))
                if pool is None or len(pool) < 20:
                    pool = self.fallback[lead]
                pick = pool[self.rng.integers(0, len(pool), size=len(idx))]
                if out is None:
                    out = np.zeros((len(truth_rain), pool.shape[1]), np.float32)
                out[idx] = pick
        return out


@app.function(image=IMG, cpu=16.0, memory=32768, timeout=4 * 3600, volumes={"/vol": VOL}, retries=0)
def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    import lightgbm as lgb
    import pandas as pd
    from sklearn.metrics import average_precision_score

    from vnfire.features.cube import CLIM_YEARS
    from vnfire.features.samples import FeatureStore
    from vnfire.models.train import CORE_CONFIGS

    t_all = time.time()
    log = lambda m: print(f"[{spec['name']} {time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    fold = FOLDS[spec["fold"]]
    assert fold["train"][1] <= LAST_FIT and fold["tune"][1] <= LAST_FIT, "LEAK GUARD"
    k, var = int(spec["k"]), VARIANTS[spec["variant"]]
    rad = var["rad"]
    store = FeatureStore(mmap=bool(spec.get("local")))  # local smoke test: memory-map the cube
    names = store.feature_names() + nwp_names(k, rad)
    vol_p = Path(f"/vol/{POOLS[var['pools']]}")
    pools = pd.read_parquet(vol_p if vol_p.is_file() else ROOT / POOLS[var["pools"]])
    injectors = {p: Injector(pools, rad, s) for p, s in INJ_SEED.items()}
    stride = 15 if spec.get("smoke") else 1
    nD, nC = len(store.dates), store.n_cells
    F = store.F
    log(f"store loaded ({time.time() - t_all:.0f}s); window {k}d; {len(names)} features; pools {var['pools']} ({len(pools):,})")

    Yw = np.zeros((nD, nC), dtype=np.int8)
    Vw = np.zeros(nD, dtype=bool)
    Vw[: nD - k] = True
    for j in range(1, k + 1):
        Yw[: nD - j] = np.maximum(Yw[: nD - j], store.y_fire[j:])
        Vw[: nD - j] &= store.label_valid[j:]

    def t0_range(win, warm: int = 0) -> np.ndarray:
        a, b = store.date_index(win[0]), min(store.date_index(win[1]), nD - 1)
        t = np.arange(max(a - 1, warm), b - k + 1)
        return t[Vw[t]]

    def thin(d):
        if stride == 1:
            return d
        m = d["cell"] % stride == 0
        return {kk: v[m] for kk, v in d.items()}

    def sample(win, rate: float, seed: int):
        rng = np.random.default_rng(seed)
        ts = t0_range(win, warm=60)
        Y = Yw[ts]
        pi_, pc = np.nonzero(Y == 1)
        n_neg = int(round(int((Y == 0).sum()) * rate))
        ri = rng.integers(0, len(ts), size=int(n_neg * 1.1) + 10)
        rc = rng.integers(0, nC, size=len(ri))
        ok = Y[ri, rc] == 0
        ri, rc = ri[ok][:n_neg], rc[ok][:n_neg]
        return thin({"t0": np.concatenate([ts[pi_], ts[ri]]), "cell": np.concatenate([pc, rc]),
                     "y": np.concatenate([np.ones(len(pi_)), np.zeros(len(ri))]).astype(np.int8),
                     "w": np.concatenate([np.ones(len(pi_)), np.full(len(ri), 1.0 / rate)])})

    def grid(win):
        ts = t0_range(win)
        TT, CC = np.meshgrid(ts, np.arange(nC), indexing="ij")
        t, c = TT.ravel(), CC.ravel()
        return thin({"t0": t, "cell": c, "y": Yw[t, c].astype(np.int8)})

    def region_pos_factor(win) -> np.ndarray:
        Y = Yw[t0_range(win, warm=60)] > 0
        rate_cell, nat = Y.mean(axis=0), Y.mean()
        rate_reg = np.array([rate_cell[m].mean() for m in store.region_members])
        f = (nat / np.maximum(rate_reg, 1e-6)) ** REGION_ALPHA
        ppr = np.array([Y[:, m].sum() for m in store.region_members], dtype=np.float64)
        f = f / (np.sum(f * ppr) / ppr.sum())
        return f[store.region]

    year0 = CLIM_YEARS[0]

    def clim_ff_at(T, cell):
        d = store.dates[0] + pd.to_timedelta(T, unit="D")
        doy = (d.dayofyear.to_numpy() - 1).clip(0, 365)
        yi = d.year.to_numpy() - year0
        v = store.clim["clim_ff"][doy, cell].astype(np.float64)
        m = (yi >= 0) & (yi < len(CLIM_YEARS))
        v[m] = store.clim_loyo["clim_ff"][yi[m], doy[m], cell[m]]
        return v

    def extra(t0, cell, inj: Injector):
        n = len(t0)
        cols = []
        rain_sum = np.zeros(n, np.float32)
        run = F["dry_days"][t0, cell].astype(np.float32).copy()
        vmax, rmin, wmax = np.full(n, -np.inf, np.float32), np.full(n, np.inf, np.float32), np.full(n, -np.inf, np.float32)
        smin, ssum = np.full(n, np.inf, np.float32), np.zeros(n, np.float32)
        wclim = np.ones(n)
        for j in range(1, k + 1):
            tj = t0 + j
            dry = np.isin(store.dates[tj].month.to_numpy(), [11, 12, 1, 2, 3, 4]).astype(np.int64)
            dr = inj.draw(j, dry, F["rain24"][tj, cell])
            tmax = F["t_max"][tj, cell] + dr[:, 0]
            rh = np.clip(F["rh_min"][tj, cell] + dr[:, 1], 1, 100)
            vpd = np.maximum(F["vpd13"][tj, cell] + dr[:, 2], 0)
            wind = np.maximum(F["wind_max"][tj, cell] + dr[:, 3], 0)
            rain = np.maximum(dr[:, 4], 0.0)
            cols += [tmax, rh, vpd, wind, rain]
            if rad:
                sr = np.clip(F["srad"][tj, cell] + dr[:, 5], 0, 40)
                cols.append(sr)
                smin, ssum = np.minimum(smin, sr), ssum + sr
            rain_sum += rain
            run = np.where(rain < 1.0, run + 1.0, 0.0)
            vmax, rmin, wmax = np.maximum(vmax, vpd), np.minimum(rmin, rh), np.maximum(wmax, wind)
            wclim *= 1 - clim_ff_at(tj, cell)
        cols += [rain_sum, run, vmax, rmin, wmax, (1 - wclim).astype(np.float32)]
        if rad:
            cols += [smin, ssum]
        return np.column_stack(cols).astype(np.float32)

    def X_of(d, part: str, sel=None):
        if sel is not None:
            d = {kk: v[sel] for kk, v in d.items()}
        out = np.empty((len(d["t0"]), len(names)), dtype=np.float32)
        for i in range(0, len(out), 400_000):
            s = slice(i, i + 400_000)
            t0, c = d["t0"][s].astype(np.int64), d["cell"][s].astype(np.int64)
            out[s] = np.hstack([store.make_X(t0, c, np.full(len(t0), k), use_loyo=True), extra(t0, c, injectors[part])])
        return out

    tr = sample(fold["train"], NEG_RATE, seed=1)
    pf = region_pos_factor(fold["train"])
    tr["w"] = tr["w"].astype(np.float64)
    pos = tr["y"] > 0
    tr["w"][pos] *= pf[tr["cell"][pos]]
    va = sample(fold["tune"], 0.102, seed=2)
    params = dict(CORE_CONFIGS["regularised"], num_threads=4 if spec.get("local") else 16)
    dtr = lgb.Dataset(X_of(tr, "train"), label=tr["y"], weight=tr["w"], feature_name=names, free_raw_data=True)
    dva = lgb.Dataset(X_of(va, "tune"), label=va["y"], weight=va["w"], feature_name=names, reference=dtr, free_raw_data=True)
    log(f"train rows {len(tr['y']):,} (pos {int(tr['y'].sum()):,}); tune-sample {len(va['y']):,}")
    bst = lgb.train(params, dtr, num_boost_round=60 if spec.get("smoke") else 4000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(250)])
    del dtr, dva
    out: dict[str, Any] = {"spec": spec, "names": names, "rounds": int(bst.best_iteration), "parts": {}}
    log(f"trained: rounds={out['rounds']}")
    for part in ("tune", "eval"):
        r = grid(fold[part])
        p = np.concatenate([bst.predict(X_of(r, part, slice(i, i + 300_000)), num_iteration=bst.best_iteration)
                            for i in range(0, len(r["y"]), 300_000)])
        out["parts"][part] = {"p": p.astype(np.float32), "y": r["y"], "t0": r["t0"].astype(np.int32), "cell": r["cell"].astype(np.int16)}
    if spec["fold"] == "F":
        out["model"] = bst.model_to_string(num_iteration=bst.best_iteration)
    imp = bst.feature_importance("gain")
    out["top_features"] = [[n, round(float(g / max(imp.sum(), 1e-9)), 4)] for n, g in sorted(zip(names, imp), key=lambda t: -t[1])[:25]]
    e = out["parts"]["eval"]
    out["eval_pr_auc"] = round(float(average_precision_score(e["y"], e["p"])), 5) if spec["fold"] != "F" else None
    out["elapsed_s"] = round(time.time() - t_all, 1)
    log(f"done in {out['elapsed_s']}s")
    return out


@app.function(image=IMG, volumes={"/vol": VOL}, timeout=600)
def put_file(rel: str, data: bytes) -> int:
    p = Path(f"/vol/{rel}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    VOL.commit()
    return len(data)


def job_path(name: str) -> Path:
    return OUT_DIR / (f"smoke_{name}.pkl" if SMOKE else f"{name}.pkl")


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SMOKE:
        specs = [{"name": f"{v}_F_72h", "variant": v, "fold": "F", "k": 3} for v in VARIANTS]
    else:
        specs = [{"name": f"WBNnR_{f}_{h}", "variant": "WBNnR", "fold": f, "k": k} for f in ("A", "B") for h, k in WINDOWS.items()]
        specs += [{"name": f"{v}_F_{h}", "variant": v, "fold": "F", "k": k} for v in VARIANTS for h, k in WINDOWS.items()]
    for s in specs:
        s["smoke"] = SMOKE
    if "--local-smoke" in sys.argv:  # validate the whole job locally (CPU, thinned) before spending Modal credits
        for s in specs:
            s.update(smoke=True, local=True)
            r = run_job.local(s)
            print(f"  [local smoke] {s['name']}: rounds={r['rounds']} feats={len(r['names'])} "
                  f"eval rows={len(r['parts']['eval']['y']):,} model={'model' in r} top={r['top_features'][:4]}", flush=True)
        return
    todo = [s for s in specs if not job_path(s["name"]).exists()]
    print(f"[v3] {len(specs)} jobs, {len(specs) - len(todo)} cached, launching {len(todo)} ...", flush=True)
    with app.run():
        for rel in POOLS.values():
            print(f"[v3] uploaded {rel}: {put_file.remote(rel, (ROOT / rel).read_bytes()):,} bytes", flush=True)
        for r in run_job.map(todo, order_outputs=False, return_exceptions=True):
            if isinstance(r, BaseException):
                print(f"  !! job failed: {r!r}", flush=True)
                continue
            job_path(r["spec"]["name"]).write_bytes(pickle.dumps(r))
            print(f"  saved {r['spec']['name']} rounds={r['rounds']} evalPR={r['eval_pr_auc']} {r['elapsed_s']}s", flush=True)
    print(f"[v3] DONE in {time.time() - t0:.0f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
