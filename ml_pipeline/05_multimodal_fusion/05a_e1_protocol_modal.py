"""Phase 1 / E1 (Stage 05 v6): training-PROTOCOL experiments on a pseudo-test year — Modal.

Question: does the legacy protocol (train 2 y, tune everything on the next year, never refit) leave
accuracy on the table, and how should the final model be refit / weighted / calibrated?

Because the real Test (>= 2025-07-01) must be scored only once at the very end, E1 SIMULATES the whole
deployment one year earlier. Pseudo-test = 2024-07-01..2025-06-30 (legacy Val, never a test set).
NO ROW >= 2025-07-01 IS EVER UPLOADED.

Variants (identical M1_v5 architecture: 165 features, residual on logit(weather_risk_h), stacker of
LGBM + fresh-weighted LGBM + XGB + CatBoost + LR, legacy hyper-parameters):
  L_B            legacy protocol exactly as published M1 (train <=2024-06, tune ON the pseudo-test year)
                 -> reproduction check vs metrics_fusion_v5.json val_pr_auc (optimistic upper reference)
  P0             legacy protocol shifted 1 y back: train 2022H2-2023H1, tune 2023H2-2024H1, apply to pseudo-test
  P0cap          P0 with boosting cap 2500 (legacy LGBM hit the 900 cap)
  P1_m{100,125,150,175,200} E1a REFIT on 2022H2-2024H1 with fixed rounds = P0 best_iter x {1.00,1.25,1.50,1.75,2.00};
                          blend coefs / alpha / Platt transferred from P0 (no data from the pseudo-test year)
  P1_m125_w{365,180}      E1a + E1b recency weights 0.5**(age/half_life) (mean-normalised)
  P1c_m125[_w365]         refit using P0cap's rounds

Compute: Modal CPU containers (16 vCPU). LightGBM dominates and pip LightGBM has no CUDA; keeping XGB /
CatBoost on CPU preserves the legacy numerics needed by the L_B reproduction check. `--gpu` switches XGB
to CUDA (L4) if wanted.

Outputs:
  - data/05_multimodal_fusion/v6/e1_matrix_2022h2_2025h1.parquet   (local copy of what was uploaded)
  - data/05_multimodal_fusion/v6/e1_preds.parquet                   (tune + pseudo-test predictions, all variants)
  - data/05_multimodal_fusion/v6/e1_runs_meta.json                  (rounds, coefs, alpha, Platt, timings)
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent  # remote: /root/<file>.py
V6_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "v6"
MATRIX_PQ = V6_DIR / "e1_matrix_2022h2_2025h1.parquet"
PREDS_PQ = V6_DIR / "e1_preds.parquet"
RUNS_META = V6_DIR / "e1_runs_meta.json"
VOL_NAME = "wildfire-v6-data"
VOL_MATRIX = "/vol/e1_matrix_2022h2_2025h1.parquet"
VOL_FLAGS = "/vol/e3_negflags_2022h2_2025h1.parquet"  # E3 only (05d); row-aligned with VOL_MATRIX

LAST_DAY = "2025-06-30"  # hard cut: nothing from the real Test is uploaded
WIN = {
    "A_train": ("2022-07-01", "2023-06-30"),
    "A_tune": ("2023-07-01", "2024-06-30"),
    "B_train": ("2022-07-01", "2024-06-30"),
    "pseudo_test": ("2024-07-01", "2025-06-30"),
}
HORIZONS = ("24h", "48h", "72h")
USE_GPU = "--gpu" in sys.argv
SMOKE = "--smoke" in sys.argv          # 1 horizon, tiny caps: validates both code paths end-to-end
STAGE1_CACHE = V6_DIR / "e1_stage1_cache.pkl"

VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App("wildfire-v6-e1-protocol")
_IMG = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgomp1")
    .pip_install("lightgbm==4.7.0", "xgboost==3.4.1", "catboost==1.2.10", "scikit-learn==1.9.1",
                 "scipy", "pandas==3.0.6", "pyarrow", "numpy")
)
_FN_KW: dict[str, Any] = dict(image=_IMG, cpu=16.0, memory=32768, timeout=5400, volumes={"/vol": VOL}, retries=1)
if USE_GPU:
    _FN_KW["gpu"] = "L4"


# =============================================================================
# Remote worker
# =============================================================================
@app.function(**_FN_KW)
def run_variant(spec: dict[str, Any]) -> dict[str, Any]:
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier, Pool
    from scipy.optimize import minimize
    from scipy.special import expit, logit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, log_loss
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    h = spec["h"]
    df = pd.read_parquet(VOL_MATRIX)
    dates = df["issue_date"].astype(str).to_numpy()
    fcols, lcols = spec["feature_cols"], spec["lin_cols"]
    y_all = df[f"gt_forecast_risk_{h}"].to_numpy(dtype=np.int32)
    fresh_all = df["is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0

    def sl(p):
        return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5))

    def win(name):
        s, e = spec["windows"][name]
        return np.flatnonzero((dates >= s) & (dates <= e))

    ix_fit = win("fit")
    ix_eval = win("eval")
    ix_tune = win("tune") if "tune" in spec["windows"] else None

    def block(ix):
        X = df.iloc[ix][fcols].astype(np.float32)
        L = df.iloc[ix][lcols].astype(np.float32).to_numpy()
        zb = sl(df.iloc[ix][f"weather_risk_{h}"].to_numpy())
        return X, L, zb, y_all[ix]

    X_fit, L_fit, zb_fit, y_fit = block(ix_fit)
    w_base = np.ones(len(ix_fit), dtype=np.float32)
    if spec.get("half_life"):
        end = pd.Timestamp(spec["windows"]["fit"][1])
        age = (end - pd.to_datetime(dates[ix_fit])).days.to_numpy(dtype=np.float64)
        w_base = np.power(0.5, age / float(spec["half_life"])).astype(np.float32)
        w_base = (w_base / w_base.mean()).astype(np.float32)
    n_down = 0
    if spec.get("neg_w"):  # E3: down-weight unreliable NEGATIVES (row-aligned flag file, see 05d)
        fl = pd.read_parquet(VOL_FLAGS)
        assert len(fl) == len(df), "flag file is not row-aligned with the matrix"
        # rows whose flag window (k+2 days) could reach past the fit window are never touched
        safe = pd.to_datetime(dates[ix_fit]) <= pd.Timestamp(spec["windows"]["fit"][1]) - pd.Timedelta(days=5)
        mult = np.ones(len(ix_fit), dtype=np.float32)
        for flag, wv in spec["neg_w"].items():
            m = (fl[f"{flag}_{h}"].to_numpy()[ix_fit] == 1) & (y_fit == 0) & safe
            mult[m] = np.minimum(mult[m], float(wv))
        w_base = (w_base * mult).astype(np.float32)
        n_down = int((mult < 1).sum())
    w_fresh =w_base * np.where(fresh_all[ix_fit], 2.0, 1.0).astype(np.float32)

    cap = int(spec.get("cap", 900))
    fixed = spec.get("rounds")  # dict -> fixed-rounds refit (no validation data at all)
    lgb_p = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 23, "max_depth": 5,
             "min_child_samples": 220, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
             "lambda_l1": 4.0, "lambda_l2": 18.0, "seed": 42, "num_threads": 16, "verbose": -1}
    lgbf_p = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4,
              "min_child_samples": 240, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
              "lambda_l1": 5.0, "lambda_l2": 20.0, "seed": 107, "num_threads": 16, "verbose": -1}
    xgb_p = {"objective": "binary:logistic", "eval_metric": "logloss", "learning_rate": 0.02, "max_depth": 4,
             "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.55,
             "reg_alpha": 4.0, "reg_lambda": 20.0, "tree_method": "hist", "seed": 42, "nthread": 16}
    if spec.get("use_gpu"):
        xgb_p["device"] = "cuda"

    dtr = lgb.Dataset(X_fit, label=y_fit, weight=w_base, init_score=zb_fit, free_raw_data=False)
    dtr_fr = lgb.Dataset(X_fit, label=y_fit, weight=w_fresh, init_score=zb_fit, free_raw_data=False)
    dx_tr = xgb.DMatrix(X_fit, label=y_fit, weight=w_base, base_margin=zb_fit)
    cp_tr = Pool(X_fit, label=y_fit, weight=w_base, baseline=zb_fit)

    if fixed is None:  # tuned protocol: early stopping on the tune window
        X_tu, L_tu, zb_tu, y_tu = block(ix_tune)
        dva = lgb.Dataset(X_tu, label=y_tu, init_score=zb_tu, reference=dtr, free_raw_data=False)
        dva_fr = lgb.Dataset(X_tu, label=y_tu, init_score=zb_tu, reference=dtr_fr, free_raw_data=False)
        ml = lgb.train(lgb_p, dtr, num_boost_round=cap, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        mlf = lgb.train(lgbf_p, dtr_fr, num_boost_round=int(cap * 800 / 900), valid_sets=[dva_fr], callbacks=[lgb.early_stopping(50, verbose=False)])
        dx_va = xgb.DMatrix(X_tu, label=y_tu, base_margin=zb_tu)
        mx = xgb.train(xgb_p, dx_tr, num_boost_round=cap, evals=[(dx_va, "va")], early_stopping_rounds=50, verbose_eval=False)
        mc = CatBoostClassifier(iterations=cap, learning_rate=0.03, depth=5, l2_leaf_reg=16.0, loss_function="Logloss",
                                eval_metric="Logloss", random_seed=42, verbose=0, thread_count=16)
        mc.fit(cp_tr, eval_set=Pool(X_tu, label=y_tu, baseline=zb_tu), early_stopping_rounds=50, verbose=False)
        rounds = {"lgb": int(ml.best_iteration), "lgb_fresh": int(mlf.best_iteration),
                  "xgb": int(mx.best_iteration) + 1, "cat": int(mc.get_best_iteration()) + 1}
    else:
        ml = lgb.train(lgb_p, dtr, num_boost_round=int(fixed["lgb"]))
        mlf = lgb.train(lgbf_p, dtr_fr, num_boost_round=int(fixed["lgb_fresh"]))
        mx = xgb.train(xgb_p, dx_tr, num_boost_round=int(fixed["xgb"]), verbose_eval=False)
        mc = CatBoostClassifier(iterations=int(fixed["cat"]), learning_rate=0.03, depth=5, l2_leaf_reg=16.0,
                                loss_function="Logloss", random_seed=42, verbose=0, thread_count=16)
        mc.fit(cp_tr, verbose=False)
        rounds = {k: int(v) for k, v in fixed.items()}

    sc = StandardScaler().fit(L_fit)
    m_lr = LogisticRegression(C=0.5, max_iter=300, random_state=42).fit(sc.transform(L_fit), y_fit, sample_weight=w_base)

    def comps(X, L, zb):
        it_l = ml.best_iteration if fixed is None else None
        it_f = mlf.best_iteration if fixed is None else None
        d_l = ml.predict(X, raw_score=True, num_iteration=it_l)
        d_f = mlf.predict(X, raw_score=True, num_iteration=it_f)
        dm = xgb.DMatrix(X, base_margin=zb)
        d_x = mx.predict(dm, output_margin=True) - zb  # same call as legacy fit_stacker
        d_c = mc.predict(Pool(X, baseline=zb), prediction_type="RawFormulaVal") - zb
        d_r = sl(m_lr.predict_proba(sc.transform(L))[:, 1]) - zb
        return np.column_stack([d_l, d_f, d_x, d_c, d_r])

    out: dict[str, Any] = {"name": spec["name"], "h": h, "rounds": rounds, "n_down_weighted": n_down}
    X_ev, L_ev, zb_ev, y_ev = block(ix_eval)
    D_ev = comps(X_ev, L_ev, zb_ev)

    if fixed is None or spec.get("tune_blend"):  # tune_blend: fixed rounds, blend/alpha/Platt still fit on tune
        if fixed is not None:
            X_tu, L_tu, zb_tu, y_tu = block(ix_tune)
        D_tu = comps(X_tu, L_tu, zb_tu)

        def nll(c):
            pp = np.clip(expit(zb_tu + D_tu @ c), 1e-6, 1 - 1e-6)
            return -float(np.mean(y_tu * np.log(pp) + (1 - y_tu) * np.log(1 - pp)))
        co = minimize(nll, np.array([0.25, 0.20, 0.25, 0.20, 0.10]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 5).x
        base_ll = float(log_loss(y_tu, np.clip(expit(zb_tu), 1e-6, 1 - 1e-6)))
        best_a, best_pr = 1.0, float(average_precision_score(y_tu, expit(zb_tu + D_tu @ co)))
        for a in np.linspace(0.6, 1.3, 15):
            ptry = np.clip(expit(zb_tu + a * (D_tu @ co)), 1e-6, 1 - 1e-6)
            pr = float(average_precision_score(y_tu, ptry))
            if float(log_loss(y_tu, ptry)) <= base_ll + 0.005 and pr > best_pr:
                best_pr, best_a = pr, float(a)
        z_tu = zb_tu + best_a * (D_tu @ co)
        pl = LogisticRegression(C=10.0).fit(z_tu.reshape(-1, 1), y_tu)
        platt = (float(pl.coef_[0, 0]), float(pl.intercept_[0]))
        out.update({"coefs": [float(x) for x in co], "alpha": best_a, "tune_pr_auc": round(best_pr, 5), "platt": platt,
                    "tune_rows": ix_tune, "tune_z": z_tu.astype(np.float32)})
    else:
        co, best_a, platt = np.asarray(spec["coefs"]), float(spec["alpha"]), tuple(spec["platt"])
        out.update({"coefs": [float(x) for x in co], "alpha": best_a, "platt": list(platt)})

    z_ev = zb_ev + best_a * (D_ev @ np.asarray(co))
    p_ev = expit(platt[0] * z_ev + platt[1])
    imp = ml.feature_importance(importance_type="gain")
    imp = imp / (imp.sum() + 1e-12)
    out.update({
        "eval_rows": ix_eval, "eval_z": z_ev.astype(np.float32), "eval_p": p_ev.astype(np.float32),
        "eval_pr_auc": round(float(average_precision_score(y_ev, p_ev)), 5),
        "top_features": [[c, round(float(v), 5)] for c, v in sorted(zip(fcols, imp), key=lambda t: -t[1])[:15]],
        "n_fit": int(len(ix_fit)), "elapsed_s": round(time.time() - t0, 1),
    })
    print(f"[{spec['name']} {h}] rounds={rounds} eval PR-AUC={out['eval_pr_auc']} ({out['elapsed_s']}s)", flush=True)
    return out


# =============================================================================
# Local orchestration
# =============================================================================
def build_and_upload() -> tuple[list[str], list[str]]:
    sys.path.insert(0, str(_HERE.parent))
    import eval_v6 as ev
    import v6_data

    V6_DIR.mkdir(parents=True, exist_ok=True)
    fcols, lcols = v6_data.m1_feature_cols(), v6_data.lin_cols()
    if not MATRIX_PQ.exists():
        print("[E1] Building v5.6 feature frame locally (CPU) ...", flush=True)
        df, _, _ = v6_data.build_feature_frame(include_mcd=False)
        df = df[df["issue_date"].astype(str) <= LAST_DAY]
        df = df[ev.forest_gate(df)].reset_index(drop=True)
        keep = ["issue_date", "grid_id", "ecoregion", "is_fresh_regime"] + [f"gt_forecast_risk_{h}" for h in HORIZONS] \
            + [f"weather_risk_{h}" for h in HORIZONS]
        cols = list(dict.fromkeys(keep + fcols + lcols))
        out = df[cols].copy()
        for c in out.columns:
            if out[c].dtype == np.float64:
                out[c] = out[c].astype(np.float32)
        out.to_parquet(MATRIX_PQ, index=False, compression="zstd")
        print(f"  saved {len(out):,} gated rows x {out.shape[1]} cols -> {MATRIX_PQ}", flush=True)
    mx = pd.read_parquet(MATRIX_PQ, columns=["issue_date"])
    assert mx["issue_date"].astype(str).max() <= LAST_DAY, "LEAK GUARD: matrix contains real-Test rows!"
    print(f"[E1] Uploading matrix to Modal Volume '{VOL_NAME}' ...", flush=True)
    with VOL.batch_upload(force=True) as b:
        b.put_file(str(MATRIX_PQ), "/" + Path(VOL_MATRIX).name)
    return fcols, lcols


def main() -> None:
    t0 = time.time()
    fcols, lcols = build_and_upload()
    base = {"feature_cols": fcols, "lin_cols": lcols, "use_gpu": USE_GPU}
    w_tuned_A = {"fit": WIN["A_train"], "tune": WIN["A_tune"], "eval": WIN["pseudo_test"]}
    w_LB = {"fit": WIN["B_train"], "tune": WIN["pseudo_test"], "eval": WIN["pseudo_test"]}
    w_refit = {"fit": WIN["B_train"], "eval": WIN["pseudo_test"]}

    import pickle

    hs = ("24h",) if SMOKE else HORIZONS
    cap_l, cap_h = (30, 40) if SMOKE else (900, 2500)
    stage1 = []
    for h in hs:
        stage1 += [
            {**base, "name": "L_B", "h": h, "windows": w_LB, "cap": cap_l},
            {**base, "name": "P0", "h": h, "windows": w_tuned_A, "cap": cap_l},
            {**base, "name": "P0cap", "h": h, "windows": w_tuned_A, "cap": cap_h},
        ]
    results: list[dict[str, Any]] = []
    with app.run():
        if STAGE1_CACHE.exists() and not SMOKE:
            r1 = pickle.loads(STAGE1_CACHE.read_bytes())
            print(f"[E1] Stage 1: loaded {len(r1)} cached results from {STAGE1_CACHE}", flush=True)
        else:
            print(f"[E1] Stage 1: {len(stage1)} Modal jobs ...", flush=True)
            r1 = list(run_variant.map(stage1, order_outputs=True))
            if not SMOKE:
                STAGE1_CACHE.write_bytes(pickle.dumps(r1))
        results += r1
        by = {(r["name"], r["h"]): r for r in r1}
        stage2 = []
        for h in hs:
            for src, tag in (("P0", "P1"), ("P0cap", "P1c")):
                s = by[(src, h)]
                transfer = {"coefs": s["coefs"], "alpha": s["alpha"], "platt": s["platt"]}
                mults = (1.00, 1.25, 1.50, 1.75, 2.00) if tag == "P1" else (1.25,)
                for m in mults:
                    rd = {k: max(50, int(round(v * m))) for k, v in s["rounds"].items()}
                    stage2.append({**base, **transfer, "name": f"{tag}_m{int(m * 100)}", "h": h, "windows": w_refit, "rounds": rd})
                hls = (365, 180) if tag == "P1" else (365,)
                for hl in hls:
                    rd = {k: max(50, int(round(v * 1.25))) for k, v in s["rounds"].items()}
                    stage2.append({**base, **transfer, "name": f"{tag}_m125_w{hl}", "h": h, "windows": w_refit, "rounds": rd, "half_life": hl})
        if SMOKE:
            stage2 = [stage2[0]]
        print(f"[E1] Stage 2: {len(stage2)} Modal jobs ...", flush=True)
        results += list(run_variant.map(stage2, order_outputs=True))

    if SMOKE:
        for r in results:
            print(f"  [smoke] {r['name']} {r['h']}: rounds={r['rounds']} eval_pr={r['eval_pr_auc']} n_eval={len(r['eval_rows'])}")
        print("[E1] SMOKE OK (nothing written)")
        return
    # ---- Persist predictions (long format) + run metadata ----
    keys = pd.read_parquet(MATRIX_PQ, columns=["issue_date", "grid_id"])
    frames, meta = [], {"windows": WIN, "use_gpu": USE_GPU, "runs": []}
    for r in results:
        for part in ("eval", "tune"):
            if f"{part}_rows" not in r:
                continue
            ix = np.asarray(r[f"{part}_rows"], dtype=np.int64)
            z = np.asarray(r[f"{part}_z"], dtype=np.float32)
            a, b = r["platt"]
            frames.append(pd.DataFrame({
                "variant": r["name"], "h": r["h"], "part": part,
                "issue_date": keys["issue_date"].to_numpy()[ix], "grid_id": keys["grid_id"].to_numpy()[ix],
                "z": z, "p": (1.0 / (1.0 + np.exp(-(a * z + b)))).astype(np.float32),
            }))
        meta["runs"].append({k: v for k, v in r.items() if not k.endswith(("_rows", "_z", "_p"))})
    pd.concat(frames, ignore_index=True).to_parquet(PREDS_PQ, index=False, compression="zstd")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    RUNS_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[E1] DONE -> {PREDS_PQ}, {RUNS_META} ({meta['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
