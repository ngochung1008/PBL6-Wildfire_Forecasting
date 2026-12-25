"""Grid 0.1° — v2 training: models trained DIRECTLY on the old 0.25° window labels (24h / 48h / 72h), with the
data/model levers of the v2 plan (reports/GRID010_V2_WINDOW_TRAIN_REPORT.md).

Label (= 0.25° target_fire_{24,48,72}h, verified 100%): y_k(t0, c) = 1 if a forest fire (vnfire y_fire) is detected in
cell c on ANY day t0+1 .. t0+k.  A row (t0, c) is used only if all k target days have a valid label (label_valid).
One model per window (as at 0.25°), features read at the as-of day t0 (make_X with lead = k).

Folds (target days; the real Test 2025-01-01 → is never touched — LEAK GUARD):
  A : train 2012-03 → 2021 | tune 2022 | pseudo-test 2023
  B : train 2012-03 → 2022 | tune 2023 | pseudo-test 2024
A window belongs to a period only if ALL its target days lie inside it (no train/tune overlap).

Variants (per window k ∈ {1,2,3}):
  WB0   v5.0 recipe (LightGBM 'regularised', region positive weights 0.5, neg 5.1 %), core features. Baseline.
  WBN   WB0 + forecast weather (NWP) for every day of the window: ERA5-Land truth + empirical forecast error drawn
        from real archived Open-Meteo forecasts (2024, 16 cells; vnfire nwp_error.ErrorInjector). Per-day
        t_max / rh_min / vpd13 / wind_max / rain24 + window aggregates (rain sum, dry-day run, max vpd, min rh,
        max wind). Window fire climatology W_clim_ff = 1 − Π(1 − clim_ff(t0+j)) added for every N variant.
  WBNn  WBN with 3x more negatives (neg 15 %).
  WSN   0.25° M1_v5 stacker (LGBM + fresh-weighted LGBM ×2 + XGB + CatBoost + LR; blend/alpha/Platt on the full tune
        year) on the WBN feature set.
NWP is simulated identically for train / tune / pseudo-test (different injector seeds). Real-forecast evaluation is
only possible from 2025 (archive valid_2025_2026), i.e. on the real Test — not used here.

Compute: Modal CPU 16 / 64 GB; cube + error pools on Volume `wildfire-g010-data`.
Run:  env/Scripts/python.exe ml_pipeline/06_grid010/04_g010_window_train_modal.py [--smoke]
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

OUT_DIR = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_win"
VOL_NAME = "wildfire-g010-data"
POOLS_REL = "data/v4/interim/nwp/error_pools_2024.parquet"
SMOKE = "--smoke" in sys.argv
LAST_ALLOWED = "2024-12-31"

FOLDS = {
    "A": {"train": ("2012-03-01", "2021-12-31"), "tune": ("2022-01-01", "2022-12-31"), "eval": ("2023-01-01", "2023-12-31")},
    "B": {"train": ("2012-03-01", "2022-12-31"), "tune": ("2023-01-01", "2023-12-31"), "eval": ("2024-01-01", "2024-12-31")},
}
WINDOWS = {"24h": 1, "48h": 2, "72h": 3}
VARIANTS = {  # name: (kind, nwp, neg_rate)
    "WB0": ("B", False, 0.051),
    "WBN": ("B", True, 0.051),
    "WBNn": ("B", True, 0.15),
    "WSN": ("S", True, 0.051),
    "WBC": ("B", "clim", 0.051),   # ablation: window fire climatology only, no NWP
    "WBNx": ("B", True, 0.30),     # WBN with 6x more negatives
}
REGION_ALPHA = 0.5
INJ_SEED = {"train": 0, "tune": 5, "eval": 12}
NWP_VARS = ("t_max", "rh_min", "vpd13", "wind_max", "rain24")
LIN_SPEC: list[tuple[str, str]] = [
    ("T_clim_ff", "logit"), ("t0_clim_ff", "logit"), ("ff_3d", "log1p"), ("ff_7d", "log1p"), ("ff_30d", "log1p"),
    ("nb1_ff_1d", "log1p"), ("nb1_ff_7d", "log1p"), ("nb2_ff_7d", "log1p"), ("vall_7d", "log1p"), ("agro_7d", "log1p"),
    ("days_since_ff", "log1p"), ("ff_rate_365d", "id"), ("fwi", "log1p"), ("fwi_7d_z", "id"), ("ffmc", "id"), ("dc_z", "id"),
    ("vpd13_max7d", "id"), ("vpd13_7d_z", "id"), ("rh_min_7d_z", "id"), ("t_max_z", "id"), ("rain_7d", "log1p"),
    ("rain_30d_z", "id"), ("swvl1_z", "id"), ("dry_days", "log1p"), ("wind_max", "id"), ("r_reg_ff7_log", "id"),
    ("r_reg_fwi7z", "id"), ("d_persist_x_season", "id"), ("d_season_ramp", "id"), ("s_forest_ratio", "id"),
    ("s_population_log", "id"), ("T_doy_sin", "id"), ("T_doy_cos", "id"),
    ("W_clim_ff", "logit"), ("nwp_rain_sum_win", "log1p"), ("nwp_dry_run_end", "log1p"), ("nwp_vpd13_max_win", "id"),
    ("nwp_rh_min_min_win", "id"), ("nwp_t_max_d1", "id"), ("nwp_wind_max_win", "id"),
]

app = modal.App("wildfire-g010-window-train")
VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
IMG = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgomp1")
    .pip_install("lightgbm==4.7.0", "xgboost==3.4.1", "catboost==1.2.10", "scikit-learn==1.9.1", "scipy",
                 "pandas==3.0.6", "pyarrow", "numpy", "joblib", "pyyaml", "requests")
    .env({"VNFIRE_ROOT": "/root", "VNFIRE_DATA": "/vol/data", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("vnfire")
)


def nwp_names(k: int) -> list[str]:
    return [f"nwp_{v}_d{j}" for j in range(1, k + 1) for v in NWP_VARS] + \
        ["nwp_rain_sum_win", "nwp_dry_run_end", "nwp_vpd13_max_win", "nwp_rh_min_min_win", "nwp_wind_max_win", "W_clim_ff"]


@app.function(image=IMG, cpu=16.0, memory=65536, timeout=4 * 3600, volumes={"/vol": VOL}, retries=0)
def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    import lightgbm as lgb
    import pandas as pd
    from scipy.special import expit, logit

    from vnfire.features.cube import CLIM_YEARS
    from vnfire.features.nwp_error import ErrorInjector
    from vnfire.features.samples import FeatureStore
    from vnfire.models.train import CORE_CONFIGS

    t_all = time.time()
    log = lambda m: print(f"[{spec['name']} {time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    fold = FOLDS[spec["fold"]]
    for part in ("train", "tune", "eval"):
        assert fold[part][1] <= LAST_ALLOWED, "LEAK GUARD"
    k = int(spec["k"])
    kind, use_nwp, neg_rate = VARIANTS[spec["variant"]]
    store = FeatureStore()
    base_names = store.feature_names()
    clim_only = use_nwp == "clim"
    names = base_names + (["W_clim_ff"] if clim_only else nwp_names(k) if use_nwp else [])
    pools = pd.read_parquet(f"/vol/{POOLS_REL}") if use_nwp is True else None
    stride = 15 if spec.get("smoke") else 1
    nD, nC = len(store.dates), store.n_cells
    log(f"store loaded ({time.time() - t_all:.0f}s): window {k}d, {len(names)} features")

    # ---- window labels on the issue-day axis: Yw[t0, c] = max y_fire[t0+1..t0+k]; Vw = all k days valid
    Yw = np.zeros((nD, nC), dtype=np.int8)
    Vw = np.zeros(nD, dtype=bool)
    Vw[: nD - k] = True
    for j in range(1, k + 1):
        Yw[: nD - j] = np.maximum(Yw[: nD - j], store.y_fire[j:])
        Vw[: nD - j] &= store.label_valid[j:]

    def t0_range(win: tuple[str, str], warm: int = 0) -> np.ndarray:
        a, b = store.date_index(win[0]), store.date_index(win[1])
        t = np.arange(max(a - 1, warm), b - k + 1)  # every target day t0+1..t0+k inside [a, b]
        return t[Vw[t]]

    def sample(win: tuple[str, str], rate: float, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        ts = t0_range(win, warm=60)
        Y = Yw[ts]
        pi_, pc = np.nonzero(Y == 1)
        n_neg = int(round(int((Y == 0).sum()) * rate))
        ri = rng.integers(0, len(ts), size=int(n_neg * 1.1) + 10)
        rc = rng.integers(0, nC, size=len(ri))
        ok = Y[ri, rc] == 0
        ri, rc = ri[ok][:n_neg], rc[ok][:n_neg]
        return {"t0": np.concatenate([ts[pi_], ts[ri]]), "cell": np.concatenate([pc, rc]),
                "y": np.concatenate([np.ones(len(pi_)), np.zeros(len(ri))]).astype(np.int8),
                "w": np.concatenate([np.ones(len(pi_)), np.full(len(ri), 1.0 / rate)])}

    def grid(win: tuple[str, str]) -> dict[str, np.ndarray]:
        ts = t0_range(win)
        TT, CC = np.meshgrid(ts, np.arange(nC), indexing="ij")
        t, c = TT.ravel(), CC.ravel()
        return {"t0": t, "cell": c, "y": Yw[t, c].astype(np.int8)}

    def thin(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if stride == 1:
            return d
        m = d["cell"] % stride == 0
        return {kk: v[m] for kk, v in d.items()}

    def region_pos_factor(win: tuple[str, str]) -> np.ndarray:
        ts = t0_range(win, warm=60)
        Y = Yw[ts] > 0
        rate_cell, nat = Y.mean(axis=0), Y.mean()
        rate_reg = np.array([rate_cell[m].mean() for m in store.region_members])
        f = (nat / np.maximum(rate_reg, 1e-6)) ** REGION_ALPHA
        ppr = np.array([Y[:, m].sum() for m in store.region_members], dtype=np.float64)
        f = f / (np.sum(f * ppr) / ppr.sum())
        return f[store.region]

    # ---- window fire climatology (LOYO for climatology years) and simulated NWP for days 1..k
    year0 = CLIM_YEARS[0]

    def clim_ff_at(T: np.ndarray, cell: np.ndarray) -> np.ndarray:
        d = store.dates[0] + pd.to_timedelta(T, unit="D")
        doy = (d.dayofyear.to_numpy() - 1).clip(0, 365)
        yi = d.year.to_numpy() - year0
        v = store.clim["clim_ff"][doy, cell].astype(np.float64)
        m = (yi >= 0) & (yi < len(CLIM_YEARS))
        v[m] = store.clim_loyo["clim_ff"][yi[m], doy[m], cell[m]]
        return v

    def extra(t0: np.ndarray, cell: np.ndarray, inj: ErrorInjector) -> np.ndarray:
        n = len(t0)
        F = store.F
        cols: list[np.ndarray] = []
        rain_sum = np.zeros(n, np.float32)
        run = F["dry_days"][t0, cell].astype(np.float32).copy()
        vmax = np.full(n, -np.inf, np.float32)
        rmin = np.full(n, np.inf, np.float32)
        wmax = np.full(n, -np.inf, np.float32)
        wclim = np.ones(n)
        for j in range(1, k + 1):
            tj = t0 + j
            truth_rain = F["rain24"][tj, cell]
            dry = np.isin(store.dates[tj].month.to_numpy(), [11, 12, 1, 2, 3, 4]).astype(np.int64)
            dr = inj.draw(np.full(n, j, dtype=np.int64), dry, truth_rain)
            tmax = F["t_max"][tj, cell] + dr[:, 0]
            rh = np.clip(F["rh_min"][tj, cell] + dr[:, 1], 1, 100)
            vpd = np.maximum(F["vpd13"][tj, cell] + dr[:, 2], 0)
            wind = np.maximum(F["wind_max"][tj, cell] + dr[:, 3], 0)
            rain = np.maximum(dr[:, 4], 0.0)
            cols += [tmax, rh, vpd, wind, rain]
            rain_sum += rain
            run = np.where(rain < 1.0, run + 1.0, 0.0)
            vmax, rmin, wmax = np.maximum(vmax, vpd), np.minimum(rmin, rh), np.maximum(wmax, wind)
            wclim *= 1 - clim_ff_at(tj, cell)
        cols += [rain_sum, run, vmax, rmin, wmax, (1 - wclim).astype(np.float32)]
        return np.column_stack(cols).astype(np.float32)

    injectors = {p: ErrorInjector(pools, seed=s) for p, s in INJ_SEED.items()} if pools is not None else {}

    def wclim_only(t0: np.ndarray, cell: np.ndarray) -> np.ndarray:
        w = np.ones(len(t0))
        for j in range(1, k + 1):
            w *= 1 - clim_ff_at(t0 + j, cell)
        return (1 - w).astype(np.float32)[:, None]

    def X_of(d: dict[str, np.ndarray], part: str, sel=None) -> np.ndarray:
        if sel is not None:
            d = {kk: v[sel] for kk, v in d.items()}
        inj = injectors.get(part)  # one RNG stream per part (chunks continue the stream)
        out = np.empty((len(d["t0"]), len(names)), dtype=np.float32)
        for i in range(0, len(out), 400_000):
            s = slice(i, i + 400_000)
            t0, c = d["t0"][s].astype(np.int64), d["cell"][s].astype(np.int64)
            Xb = store.make_X(t0, c, np.full(len(t0), k), use_loyo=True)
            out[s] = np.hstack([Xb, wclim_only(t0, c)]) if clim_only else np.hstack([Xb, extra(t0, c, inj)]) if use_nwp else Xb
        return out

    tr = thin(sample(fold["train"], neg_rate, seed=1))
    pf = region_pos_factor(fold["train"])
    tr["w"] = tr["w"].astype(np.float64)
    pos = tr["y"] > 0
    tr["w"][pos] *= pf[tr["cell"][pos]]
    va = thin(sample(fold["tune"], min(1.0, 0.051 * 2), seed=2))
    Xtr, Xva = X_of(tr, "train"), X_of(va, "tune")
    log(f"train rows {len(tr['y']):,} (pos {int(tr['y'].sum()):,}) tune-sample {len(va['y']):,}")
    out: dict[str, Any] = {"spec": spec, "parts": {}, "names": names}
    cap = 60 if spec.get("smoke") else 4000
    rows = {p: thin(grid(fold[p])) for p in ("tune", "eval")}

    def predict_rows(fn, part: str) -> np.ndarray:
        r = rows[part]
        return np.concatenate([fn(X_of(r, part, slice(i, i + 300_000))) for i in range(0, len(r["y"]), 300_000)])

    def save_part(part: str, key: str, v: np.ndarray) -> None:
        r = rows[part]
        out["parts"][part] = {key: v.astype(np.float32), "y": r["y"], "t0": r["t0"].astype(np.int32), "cell": r["cell"].astype(np.int16)}

    if kind == "B":
        params = dict(CORE_CONFIGS["regularised"], num_threads=16)
        dtr = lgb.Dataset(Xtr, label=tr["y"], weight=tr["w"], feature_name=names, free_raw_data=True)
        dva = lgb.Dataset(Xva, label=va["y"], weight=va["w"], feature_name=names, reference=dtr, free_raw_data=True)
        bst = lgb.train(params, dtr, num_boost_round=cap, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(250)])
        out["rounds"] = int(bst.best_iteration)
        del Xtr, Xva, dtr, dva
        log(f"trained: rounds={out['rounds']}")
        for part in ("tune", "eval"):
            save_part(part, "p", predict_rows(lambda X: bst.predict(X, num_iteration=bst.best_iteration or None), part))
        imp = bst.feature_importance("gain")
    else:
        import xgboost as xgb
        from catboost import CatBoostClassifier, Pool
        from scipy.optimize import minimize
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, log_loss
        from sklearn.preprocessing import StandardScaler

        i_ff3 = names.index("ff_3d")
        lin_idx = [(names.index(f), t) for f, t in LIN_SPEC]
        ytr, wtr = tr["y"].astype(np.int32), tr["w"]
        yva, wva = va["y"].astype(np.int32), va["w"].astype(np.float64)
        pi = float(np.sum(wtr * ytr) / np.sum(wtr))
        z0 = float(np.log(pi / (1 - pi)))

        def lin(X: np.ndarray) -> np.ndarray:
            cols = []
            for j, t in lin_idx:
                v = X[:, j].astype(np.float64)
                cols.append(logit(np.clip(v, 1e-4, 1 - 1e-4)) if t == "logit" else np.log1p(np.clip(v, 0, None)) if t == "log1p" else v)
            return np.nan_to_num(np.column_stack(cols))

        zb_tr, zb_va = np.full(len(Xtr), z0), np.full(len(Xva), z0)
        w_fr = wtr * np.where(Xtr[:, i_ff3] == 0, 2.0, 1.0)
        lgb_p = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 23, "max_depth": 5,
                 "min_child_samples": 1000, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
                 "lambda_l1": 4.0, "lambda_l2": 18.0, "seed": 42, "num_threads": 16, "verbose": -1}
        lgbf_p = dict(lgb_p, num_leaves=15, max_depth=4, min_child_samples=1100, lambda_l1=5.0, lambda_l2=20.0, seed=107)
        xgb_p = {"objective": "binary:logistic", "eval_metric": "logloss", "learning_rate": 0.02, "max_depth": 4,
                 "min_child_weight": 50, "subsample": 0.80, "colsample_bytree": 0.55, "reg_alpha": 4.0, "reg_lambda": 20.0,
                 "tree_method": "hist", "seed": 42, "nthread": 16}
        cat_kw = dict(learning_rate=0.03, depth=5, l2_leaf_reg=16.0, loss_function="Logloss", eval_metric="Logloss",
                      random_seed=42, verbose=0, thread_count=16)
        dtr = lgb.Dataset(Xtr, label=ytr, weight=wtr, init_score=zb_tr, free_raw_data=False)
        dtr_fr = lgb.Dataset(Xtr, label=ytr, weight=w_fr, init_score=zb_tr, free_raw_data=False)
        ml = lgb.train(lgb_p, dtr, num_boost_round=cap, valid_sets=[lgb.Dataset(Xva, label=yva, weight=wva, init_score=zb_va, reference=dtr)],
                       callbacks=[lgb.early_stopping(50, verbose=False)])
        mlf = lgb.train(lgbf_p, dtr_fr, num_boost_round=cap, valid_sets=[lgb.Dataset(Xva, label=yva, weight=wva, init_score=zb_va, reference=dtr_fr)],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
        mx = xgb.train(xgb_p, xgb.DMatrix(Xtr, label=ytr, weight=wtr, base_margin=zb_tr), num_boost_round=cap,
                       evals=[(xgb.DMatrix(Xva, label=yva, weight=wva, base_margin=zb_va), "va")], early_stopping_rounds=50, verbose_eval=False)
        mc = CatBoostClassifier(iterations=cap, **cat_kw)
        mc.fit(Pool(Xtr, label=ytr, weight=wtr, baseline=zb_tr), eval_set=Pool(Xva, label=yva, weight=wva, baseline=zb_va),
               early_stopping_rounds=50, verbose=False)
        sc = StandardScaler().fit(lin(Xtr))
        m_lr = LogisticRegression(C=0.5, max_iter=400).fit(sc.transform(lin(Xtr)), ytr, sample_weight=wtr)
        out["rounds"] = {"lgb": int(ml.best_iteration), "lgb_fresh": int(mlf.best_iteration), "xgb": int(mx.best_iteration) + 1,
                         "cat": int(mc.get_best_iteration()) + 1}
        log(f"components trained: {out['rounds']} (pi={pi:.4f})")
        del Xtr, Xva, dtr, dtr_fr
        xr = (0, int(mx.best_iteration) + 1)

        def comps(X: np.ndarray) -> np.ndarray:
            zb = np.full(len(X), z0)
            return np.column_stack([
                ml.predict(X, raw_score=True, num_iteration=ml.best_iteration),
                mlf.predict(X, raw_score=True, num_iteration=mlf.best_iteration),
                mx.predict(xgb.DMatrix(X, base_margin=zb), output_margin=True, iteration_range=xr) - zb,
                mc.predict(Pool(X, baseline=zb), prediction_type="RawFormulaVal") - zb,
                logit(np.clip(m_lr.predict_proba(sc.transform(lin(X)))[:, 1], 1e-6, 1 - 1e-6)) - zb])

        D_t = predict_rows(comps, "tune")
        y_t = rows["tune"]["y"].astype(np.float64)

        def nll(c):
            pp = np.clip(expit(z0 + D_t @ c), 1e-7, 1 - 1e-7)
            return -float(np.mean(y_t * np.log(pp) + (1 - y_t) * np.log(1 - pp)))
        co = minimize(nll, np.array([0.25, 0.20, 0.25, 0.20, 0.10]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 5).x
        base_ll = float(log_loss(y_t, np.full(len(y_t), expit(z0))))
        best_a, best_pr = 1.0, float(average_precision_score(y_t, D_t @ co))
        for a in np.linspace(0.6, 1.3, 15):
            zz = z0 + a * (D_t @ co)
            pr = float(average_precision_score(y_t, zz))
            if float(log_loss(y_t, np.clip(expit(zz), 1e-7, 1 - 1e-7))) <= base_ll + 0.005 and pr > best_pr:
                best_pr, best_a = pr, float(a)
        pl = LogisticRegression(C=10.0).fit((z0 + best_a * (D_t @ co)).reshape(-1, 1), y_t.astype(int))
        platt = (float(pl.coef_[0, 0]), float(pl.intercept_[0]))
        to_p = lambda D: expit(platt[0] * (z0 + best_a * (D @ co)) + platt[1])  # noqa: E731
        save_part("tune", "p", to_p(D_t))
        D_e = predict_rows(comps, "eval")
        save_part("eval", "p", to_p(D_e))
        out.update({"coefs": [float(x) for x in co], "alpha": best_a, "platt": platt, "tune_pr_auc": round(best_pr, 5),
                    "comp_tune_pr": [round(float(average_precision_score(y_t, D_t[:, j])), 5) for j in range(5)]})
        log(f"blend coefs={np.round(co, 3).tolist()} alpha={best_a} tune PR={best_pr:.5f} comps={out['comp_tune_pr']}")
        imp = ml.feature_importance("gain")
    out["top_features"] = [[n, round(float(g / max(imp.sum(), 1e-9)), 4)] for n, g in sorted(zip(names, imp), key=lambda t: -t[1])[:25]]
    from sklearn.metrics import average_precision_score as aps
    out["eval_pr_auc"] = round(float(aps(out["parts"]["eval"]["y"], out["parts"]["eval"]["p"])), 5)
    out["elapsed_s"] = round(time.time() - t_all, 1)
    log(f"eval PR-AUC={out['eval_pr_auc']} done in {out['elapsed_s']}s")
    return out


@app.function(image=IMG, volumes={"/vol": VOL}, timeout=600)
def put_pools(data: bytes) -> int:
    p = Path(f"/vol/{POOLS_REL}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    VOL.commit()
    return len(data)


def job_path(name: str) -> Path:
    return OUT_DIR / (f"smoke_{name}.pkl" if SMOKE else f"{name}.pkl")


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    folds = ("B",) if SMOKE else tuple(FOLDS)
    wins = {"72h": 3} if SMOKE else WINDOWS
    specs = [{"name": f"{v}_{f}_{h}", "variant": v, "fold": f, "k": k, "smoke": SMOKE}
             for v in VARIANTS for f in folds for h, k in wins.items()]
    todo = [s for s in specs if not job_path(s["name"]).exists()]
    print(f"[win] {len(specs)} jobs, {len(specs) - len(todo)} cached, launching {len(todo)} ...", flush=True)
    with app.run():
        print(f"[win] pools uploaded: {put_pools.remote((ROOT / POOLS_REL).read_bytes()):,} bytes", flush=True)
        for r in run_job.map(todo, order_outputs=False, return_exceptions=True):
            if isinstance(r, BaseException):
                print(f"  !! job failed: {r!r}", flush=True)
                continue
            job_path(r["spec"]["name"]).write_bytes(pickle.dumps(r))
            print(f"  saved {r['spec']['name']} rounds={r.get('rounds')} evalPR={r['eval_pr_auc']} {r['elapsed_s']}s", flush=True)
    print(f"[win] DONE in {time.time() - t0:.0f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
