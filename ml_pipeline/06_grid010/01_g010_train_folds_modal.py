"""Grid 0.1° — first training: port the best 0.25° model (M1_v5 residual stacker + E1 refit protocol) onto the
vnfire feature cube (2,793 cells, 153 v5 features) and compare it with the v5.0 recipe on IDENTICAL windows.

Label (decided 2026-12-22): fire in the cell ON the target day T = t0 + lead (vnfire definition). Leads 1–3.

Folds (target days; the real Test 2025-01-01 → is never touched, enforced by LEAK GUARD):
  A : train 2012-03 → 2021 | tune 2022 | pseudo-test 2023
  B : train 2012-03 → 2022 | tune 2023 | pseudo-test 2024
  R : train 2012-03 → 2023 | tune 2024 | —        (reproduction of v5.0 experiment E5_v5_regw: val lead-1 PR-AUC 0.2321)
Fire climatologies cover 2012–2023 → every prediction uses use_loyo=True (row's own year left out).

Variants:
  B0      vnfire v5.0 recipe: one LightGBM ("regularised") for leads 1–3 jointly, v5 features, region positive
          weights alpha 0.5, early stopping on a sampled tune set (average_precision). Isotonic is fitted locally.
  S0 / S1 0.25° M1_v5 stacker, one per lead: LGBM + fresh-weighted LGBM (x2 on ff_3d==0) + XGB + CatBoost + LR,
          residual on init score zb, blend coefs (L-BFGS) + alpha + Platt fitted on the FULL tune year.
          S0: zb = constant (weighted base rate) · S1: zb = logit(T_clim_ff), leave-one-year-out fire climatology.
  *_refit E1 protocol: refit on train+tune with rounds = tuned best_iter x 2.0; blend/alpha/Platt transferred.
Same training sample for every variant (vnfire `sample`, negatives 5.1 % weighted 1/rate, seed 1).

Compute: Modal CPU 16 / 64 GB; cube on Volume `wildfire-g010-data` (00_upload_cube_modal.py).
Results are cached per job in data/05_multimodal_fusion/g010/runs/ → reruns only launch missing jobs.
Run:  env/Scripts/python.exe ml_pipeline/06_grid010/01_g010_train_folds_modal.py [--smoke]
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

OUT_DIR = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs"
VOL_NAME = "wildfire-g010-data"
SMOKE = "--smoke" in sys.argv
LAST_ALLOWED = "2024-12-31"  # LEAK GUARD: no target day from the real Test is ever used

FOLDS: dict[str, dict[str, tuple[str, str] | None]] = {
    "A": {"train": ("2012-03-01", "2021-12-31"), "tune": ("2022-01-01", "2022-12-31"), "eval": ("2023-01-01", "2023-12-31")},
    "B": {"train": ("2012-03-01", "2022-12-31"), "tune": ("2023-01-01", "2023-12-31"), "eval": ("2024-01-01", "2024-12-31")},
    "R": {"train": ("2012-03-01", "2023-12-31"), "tune": ("2024-01-01", "2024-12-31"), "eval": None},
}
LEADS = (1, 2, 3)
NEG_RATE = 0.03 * 1.7      # = vnfire experiments_v5 / fire_core_s
REGION_ALPHA = 0.5         # v5.0 release config
REFIT_MULT = 2.0           # E1 decision
LIN_SPEC: list[tuple[str, str]] = [  # (feature, transform) for the LR component
    ("T_clim_ff", "logit"), ("t0_clim_ff", "logit"), ("ff_3d", "log1p"), ("ff_7d", "log1p"), ("ff_30d", "log1p"),
    ("nb1_ff_1d", "log1p"), ("nb1_ff_7d", "log1p"), ("nb2_ff_7d", "log1p"), ("vall_7d", "log1p"), ("agro_7d", "log1p"),
    ("days_since_ff", "log1p"), ("ff_rate_365d", "id"), ("fwi", "log1p"), ("fwi_7d_z", "id"), ("ffmc", "id"), ("dc_z", "id"),
    ("vpd13_max7d", "id"), ("vpd13_7d_z", "id"), ("rh_min_7d_z", "id"), ("t_max_z", "id"), ("rain_7d", "log1p"),
    ("rain_30d_z", "id"), ("swvl1_z", "id"), ("dry_days", "log1p"), ("wind_max", "id"), ("r_reg_ff7_log", "id"),
    ("r_reg_fwi7z", "id"), ("d_persist_x_season", "id"), ("d_season_ramp", "id"), ("s_forest_ratio", "id"),
    ("s_population_log", "id"), ("T_doy_sin", "id"), ("T_doy_cos", "id"),
]

app = modal.App("wildfire-g010-first-train")
VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
IMG = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgomp1")
    .pip_install("lightgbm==4.7.0", "xgboost==3.4.1", "catboost==1.2.10", "scikit-learn==1.9.1", "scipy",
                 "pandas==3.0.6", "pyarrow", "numpy", "joblib", "pyyaml")
    .env({"VNFIRE_ROOT": "/root", "VNFIRE_DATA": "/vol/data", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("vnfire")
)


# =============================================================================
# Remote worker
# =============================================================================
@app.function(image=IMG, cpu=16.0, memory=65536, timeout=4 * 3600, volumes={"/vol": VOL}, retries=0)
def run_job(spec: dict[str, Any]) -> dict[str, Any]:
    import lightgbm as lgb
    import pandas as pd
    from scipy.special import expit, logit

    from vnfire.features.samples import FeatureStore
    from vnfire.models.train import CORE_CONFIGS

    t_all = time.time()
    log = lambda m: print(f"[{spec['name']} {time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    fold = FOLDS[spec["fold"]]
    for part in ("train", "tune", "eval"):
        if fold[part] is not None:
            assert fold[part][1] <= LAST_ALLOWED, "LEAK GUARD: window reaches the real Test"
    store = FeatureStore()
    names = store.feature_names()
    stride = 15 if spec.get("smoke") else 1
    log(f"store loaded ({time.time() - t_all:.0f}s): {store.n_cells} cells, {len(names)} features")

    def region_pos_factor(a: str, b: str) -> np.ndarray:  # = experiments_v5.region_pos_weights on the fold's own window
        ia, ib = store.date_index(a), store.date_index(b)
        sel = np.zeros(len(store.dates), bool)
        sel[ia:ib + 1] = True
        sel &= store.label_valid
        Y = store.y_fire[sel] > 0
        rate_cell, nat = Y.mean(axis=0), Y.mean()
        rate_reg = np.array([rate_cell[m].mean() for m in store.region_members])
        f = (nat / np.maximum(rate_reg, 1e-6)) ** REGION_ALPHA
        ppr = np.array([Y[:, m].sum() for m in store.region_members], dtype=np.float64)
        f = f / (np.sum(f * ppr) / ppr.sum())
        return f[store.region]

    def thin(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if stride == 1:
            return d
        m = d["cell"] % stride == 0
        return {k: v[m] for k, v in d.items()}

    fit_end = fold["tune"][1] if spec["mode"] == "refit" else fold["train"][1]
    tr = thin(store.sample(fold["train"][0], fit_end, LEADS, NEG_RATE, "fire", seed=1))
    pf = region_pos_factor(fold["train"][0], fit_end)
    tr["w"] = tr["w"].astype(np.float64)
    pos = tr["y"] > 0
    tr["w"][pos] *= pf[tr["cell"][pos]]
    va = thin(store.sample(fold["tune"][0], fold["tune"][1], LEADS, min(1.0, NEG_RATE * 2), "fire", seed=2)) \
        if spec["mode"] == "tuned" else None

    def X_of(d: dict[str, np.ndarray], sel=None) -> np.ndarray:
        if sel is not None:
            d = {k: v[sel] for k, v in d.items()}
        out = np.empty((len(d["t0"]), len(names)), dtype=np.float32)
        for i in range(0, len(out), 400_000):
            s = slice(i, i + 400_000)
            out[s] = store.make_X(d["t0"][s], d["cell"][s], d["lead"][s], use_loyo=True)
        return out

    def grid_rows(win: tuple[str, str], lead: int) -> dict[str, np.ndarray]:
        return thin(store.full_grid_rows(win[0], win[1], lead))

    out: dict[str, Any] = {"spec": {k: v for k, v in spec.items() if k not in ("transfer",)}, "parts": {}}
    cap = 60 if spec.get("smoke") else int(spec.get("cap", 3000))

    # ------------------------------------------------------------------ B0: vnfire v5.0 recipe
    if spec["kind"] == "B0":
        params = dict(CORE_CONFIGS["regularised"], num_threads=16)
        Xtr = X_of(tr)
        dtr = lgb.Dataset(Xtr, label=tr["y"], weight=tr["w"], feature_name=names, free_raw_data=True)
        if spec["mode"] == "tuned":
            Xva = X_of(va)
            dva = lgb.Dataset(Xva, label=va["y"], weight=va["w"], feature_name=names, reference=dtr, free_raw_data=True)
            bst = lgb.train(params, dtr, num_boost_round=60 if spec.get("smoke") else 4000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(250)])
            out["rounds"] = int(bst.best_iteration)
            del Xva, dva
        else:
            bst = lgb.train(params, dtr, num_boost_round=int(spec["rounds"]))
            out["rounds"] = int(spec["rounds"])
        del Xtr, dtr
        log(f"B0 trained: rounds={out['rounds']} rows={len(tr['y']):,}")
        for lead in LEADS:
            for part in ("tune", "eval") if spec["mode"] == "tuned" else ("eval",):
                if fold[part] is None:
                    continue
                rows = grid_rows(fold[part], lead)
                p = np.concatenate([bst.predict(X_of(rows, slice(i, i + 400_000)), num_iteration=bst.best_iteration or None)
                                    for i in range(0, len(rows["y"]), 400_000)]).astype(np.float32)
                out["parts"][f"{part}_L{lead}"] = {"p": p, "y": rows["y"].astype(np.int8), "T": rows["T"].astype(np.int32),
                                                   "cell": rows["cell"].astype(np.int16)}
        imp = bst.feature_importance("gain")
        out["top_features"] = [[n, round(float(g / max(imp.sum(), 1e-9)), 4)] for n, g in sorted(zip(names, imp), key=lambda t: -t[1])[:20]]
        out["elapsed_s"] = round(time.time() - t_all, 1)
        log(f"done in {out['elapsed_s']}s")
        return out

    # ------------------------------------------------------------------ S: 0.25° M1_v5 stacker, one lead
    import xgboost as xgb
    from catboost import CatBoostClassifier, Pool
    from scipy.optimize import minimize
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, log_loss
    from sklearn.preprocessing import StandardScaler

    lead = int(spec["lead"])
    i_clim, i_ff3 = names.index("T_clim_ff"), names.index("ff_3d")
    lin_idx = [(names.index(f), t) for f, t in LIN_SPEC]
    mk = tr["lead"] == lead
    Xtr, ytr, wtr = X_of(tr, mk), tr["y"][mk].astype(np.int32), tr["w"][mk]
    pi = float(np.sum(wtr * ytr) / np.sum(wtr))

    def zb_of(X: np.ndarray) -> np.ndarray:
        if spec["base"] == "clim":
            return logit(np.clip(X[:, i_clim].astype(np.float64), 1e-4, 1 - 1e-4))
        return np.full(len(X), float(np.log(pi / (1 - pi))))

    def lin(X: np.ndarray) -> np.ndarray:
        cols = []
        for j, t in lin_idx:
            v = X[:, j].astype(np.float64)
            cols.append(logit(np.clip(v, 1e-4, 1 - 1e-4)) if t == "logit" else np.log1p(np.clip(v, 0, None)) if t == "log1p" else v)
        return np.nan_to_num(np.column_stack(cols))

    zb_tr = zb_of(Xtr)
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
    dx_tr = xgb.DMatrix(Xtr, label=ytr, weight=wtr, base_margin=zb_tr)
    cp_tr = Pool(Xtr, label=ytr, weight=wtr, baseline=zb_tr)
    if spec["mode"] == "tuned":
        mv = va["lead"] == lead
        Xva, yva, wva = X_of(va, mv), va["y"][mv].astype(np.int32), va["w"][mv].astype(np.float64)
        zb_va = zb_of(Xva)
        ml = lgb.train(lgb_p, dtr, num_boost_round=cap, valid_sets=[lgb.Dataset(Xva, label=yva, weight=wva, init_score=zb_va, reference=dtr)],
                       callbacks=[lgb.early_stopping(50, verbose=False)])
        log(f"lgb best={ml.best_iteration}")
        mlf = lgb.train(lgbf_p, dtr_fr, num_boost_round=cap, valid_sets=[lgb.Dataset(Xva, label=yva, weight=wva, init_score=zb_va, reference=dtr_fr)],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
        log(f"lgb_fresh best={mlf.best_iteration}")
        mx = xgb.train(xgb_p, dx_tr, num_boost_round=cap, evals=[(xgb.DMatrix(Xva, label=yva, weight=wva, base_margin=zb_va), "va")],
                       early_stopping_rounds=50, verbose_eval=False)
        log(f"xgb best={mx.best_iteration + 1}")
        mc = CatBoostClassifier(iterations=cap, **cat_kw)
        mc.fit(cp_tr, eval_set=Pool(Xva, label=yva, weight=wva, baseline=zb_va), early_stopping_rounds=50, verbose=False)
        rounds = {"lgb": int(ml.best_iteration), "lgb_fresh": int(mlf.best_iteration), "xgb": int(mx.best_iteration) + 1,
                  "cat": int(mc.get_best_iteration()) + 1}
        it_l, it_f = ml.best_iteration, mlf.best_iteration
        xgb_range = (0, int(mx.best_iteration) + 1)
        del Xva
    else:
        rounds = {k: max(50, int(round(v * REFIT_MULT))) for k, v in spec["transfer"]["rounds"].items()}
        if spec.get("smoke"):
            rounds = {k: 20 for k in rounds}
        ml = lgb.train(lgb_p, dtr, num_boost_round=rounds["lgb"])
        mlf = lgb.train(lgbf_p, dtr_fr, num_boost_round=rounds["lgb_fresh"])
        mx = xgb.train(xgb_p, dx_tr, num_boost_round=rounds["xgb"], verbose_eval=False)
        mc = CatBoostClassifier(iterations=rounds["cat"], **cat_kw)
        mc.fit(cp_tr, verbose=False)
        it_l = it_f = None
        xgb_range = (0, 0)
    sc = StandardScaler().fit(lin(Xtr))
    m_lr = LogisticRegression(C=0.5, max_iter=400).fit(sc.transform(lin(Xtr)), ytr, sample_weight=wtr)
    log(f"components trained: {rounds} (pi={pi:.4f})")
    del Xtr, dtr, dtr_fr, dx_tr, cp_tr

    def comps(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        zb = zb_of(X)
        d_l = ml.predict(X, raw_score=True, num_iteration=it_l)
        d_f = mlf.predict(X, raw_score=True, num_iteration=it_f)
        d_x = mx.predict(xgb.DMatrix(X, base_margin=zb), output_margin=True, iteration_range=xgb_range) - zb
        d_c = mc.predict(Pool(X, baseline=zb), prediction_type="RawFormulaVal") - zb
        d_r = logit(np.clip(m_lr.predict_proba(sc.transform(lin(X)))[:, 1], 1e-6, 1 - 1e-6)) - zb
        return zb, np.column_stack([d_l, d_f, d_x, d_c, d_r])

    def comps_rows(rows: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        zs, Ds = [], []
        for i in range(0, len(rows["y"]), 300_000):
            z, D = comps(X_of(rows, slice(i, i + 300_000)))
            zs.append(z)
            Ds.append(D)
        return np.concatenate(zs), np.vstack(Ds)

    if spec["mode"] == "tuned":
        rt = grid_rows(fold["tune"], lead)
        zb_t, D_t = comps_rows(rt)
        y_t = rt["y"].astype(np.float64)

        def nll(c):
            pp = np.clip(expit(zb_t + D_t @ c), 1e-7, 1 - 1e-7)
            return -float(np.mean(y_t * np.log(pp) + (1 - y_t) * np.log(1 - pp)))
        co = minimize(nll, np.array([0.25, 0.20, 0.25, 0.20, 0.10]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 5).x
        base_ll = float(log_loss(y_t, np.clip(expit(zb_t), 1e-7, 1 - 1e-7)))
        best_a, best_pr = 1.0, float(average_precision_score(y_t, zb_t + D_t @ co))
        for a in np.linspace(0.6, 1.3, 15):
            zz = zb_t + a * (D_t @ co)
            pr = float(average_precision_score(y_t, zz))
            if float(log_loss(y_t, np.clip(expit(zz), 1e-7, 1 - 1e-7))) <= base_ll + 0.005 and pr > best_pr:
                best_pr, best_a = pr, float(a)
        z_t = zb_t + best_a * (D_t @ co)
        pl = LogisticRegression(C=10.0).fit(z_t.reshape(-1, 1), y_t.astype(int))
        platt = (float(pl.coef_[0, 0]), float(pl.intercept_[0]))
        out["parts"][f"tune_L{lead}"] = {"z": z_t.astype(np.float32), "y": rt["y"].astype(np.int8), "T": rt["T"].astype(np.int32),
                                         "cell": rt["cell"].astype(np.int16)}
        out.update({"coefs": [float(x) for x in co], "alpha": best_a, "platt": platt, "tune_pr_auc": round(best_pr, 5),
                    "comp_tune_pr": [round(float(average_precision_score(y_t, zb_t + D_t[:, j])), 5) for j in range(5)],
                    "base_tune_pr": round(float(average_precision_score(y_t, zb_t)), 5)})
        log(f"blend coefs={np.round(co, 3).tolist()} alpha={best_a} tune PR-AUC={best_pr:.5f} comps={out['comp_tune_pr']}")
    else:
        tf = spec["transfer"]
        co, best_a, platt = np.asarray(tf["coefs"]), float(tf["alpha"]), tuple(tf["platt"])
        out.update({"coefs": tf["coefs"], "alpha": best_a, "platt": list(platt)})
    if fold["eval"] is not None:
        re_ = grid_rows(fold["eval"], lead)
        zb_e, D_e = comps_rows(re_)
        z_e = zb_e + best_a * (D_e @ co)
        out["parts"][f"eval_L{lead}"] = {"z": z_e.astype(np.float32), "y": re_["y"].astype(np.int8), "T": re_["T"].astype(np.int32),
                                         "cell": re_["cell"].astype(np.int16)}
        log(f"eval PR-AUC={average_precision_score(re_['y'], z_e):.5f}")
    out["rounds"] = rounds
    imp = ml.feature_importance("gain")
    out["top_features"] = [[n, round(float(g / max(imp.sum(), 1e-9)), 4)] for n, g in sorted(zip(names, imp), key=lambda t: -t[1])[:20]]
    out["elapsed_s"] = round(time.time() - t_all, 1)
    log(f"done in {out['elapsed_s']}s")
    return out


# =============================================================================
# Local orchestration
# =============================================================================
def job_path(name: str) -> Path:
    return OUT_DIR / (f"smoke_{name}.pkl" if SMOKE else f"{name}.pkl")


def run_stage(specs: list[dict[str, Any]]) -> None:
    todo = [s for s in specs if not job_path(s["name"]).exists()]
    print(f"[g010] {len(specs)} jobs, {len(specs) - len(todo)} cached, launching {len(todo)} ...", flush=True)
    if not todo:
        return
    for r in run_job.map(todo, order_outputs=False, return_exceptions=True):
        if isinstance(r, BaseException):
            print(f"  !! job failed: {r!r}", flush=True)
            continue
        job_path(r["spec"]["name"]).write_bytes(pickle.dumps(r))
        print(f"  saved {r['spec']['name']}  rounds={r.get('rounds')}  {r['elapsed_s']}s", flush=True)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    folds = ("B",) if SMOKE else ("A", "B")
    leads = (1,) if SMOKE else LEADS
    s1 = [{"name": "B0_R_tuned", "kind": "B0", "fold": "R", "mode": "tuned"}] if not SMOKE else []
    for f in folds:
        s1.append({"name": f"B0_{f}_tuned", "kind": "B0", "fold": f, "mode": "tuned"})
        for base, tag in (("none", "S0"), ("clim", "S1")):
            s1 += [{"name": f"{tag}_{f}_L{k}_tuned", "kind": "S", "fold": f, "lead": k, "base": base, "mode": "tuned"} for k in leads]
    for s in s1:
        s["smoke"] = SMOKE
    with app.run():
        run_stage(s1)
        s2 = []
        for s in s1:
            if s["fold"] == "R" or not job_path(s["name"]).exists():
                continue
            r = pickle.loads(job_path(s["name"]).read_bytes())
            name = s["name"].replace("_tuned", "_refit")
            if s["kind"] == "B0":
                s2.append({**s, "name": name, "mode": "refit", "rounds": max(50, int(round(r["rounds"] * REFIT_MULT)))})
            else:
                s2.append({**s, "name": name, "mode": "refit",
                           "transfer": {"rounds": r["rounds"], "coefs": r["coefs"], "alpha": r["alpha"], "platt": r["platt"]}})
        run_stage(s2)
    print(f"[g010] DONE in {time.time() - t0:.0f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
