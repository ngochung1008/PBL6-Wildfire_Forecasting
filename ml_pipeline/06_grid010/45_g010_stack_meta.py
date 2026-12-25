"""Grid 0.1° v8 phase 0b — conditional stacking of E9's parts (local CPU, no new base model).

E9 = LR(logit L2, logit U9) fit on the tune year (3 parameters). Here the combiner sees context, so the LightGBM / U-Net
weights may differ by fire-history regime, region and season, and the 3 U-Net families may get their own weights.
All combiners are fit on the fold's tune year only (as E9) and scored on its eval year (fold A = 2023, B = 2024).
Candidates
    E9        stored blend (reference)
    S1  LR    [lL2, lU9] + regime one-hot + their interactions with lL2 / lU9
    S2  LR    S1 + region one-hot + season (sin / cos of the target day)
    S3  LGB   small LightGBM on [lL2, lU9, regime, region, season], monotone in lL2 / lU9, rounds by 2-fold cross-fit
              inside the tune year (odd / even weeks), then refit on the whole tune year
    S4  LR    [lL2, l(unet x3), l(unet:tol x3), l(m1s x3)]  (U-Net families weighted separately)
    S5  LGB   S3 inputs + the 3 family logits
Metrics on the eval year: PR-AUC (LU window), PR-AUC on clean rows (new fires), tier A (isotonic + F1 threshold on the
tune year) precision / recall / alerts per day, new-event coverage of 40 NMS zones, paired day-bootstrap CI of the
PR-AUC difference vs E9 (200 reps). Acceptance (v7 P2 rule): dPR >= 0 in >= 4 of 6 fold x window cells, 24h CI lower
bound >= 0 in both folds, new-fire PR and zones40 not lower.
Output: data/05_multimodal_fusion/g010/g010_stack_meta.json
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/45_g010_stack_meta.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

os.environ.setdefault("G010_LABEL", "lu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ev40 = _mod("ev40", "40_g010_test_2025_26_eval.py")
scr, ev38 = ev40.scr, ev40.ev38
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
OUT = G / "g010_stack_meta.json"
K = {"24h": 1, "48h": 2, "72h": 3}
FOLDS = {"A": G / "runs_v4screen_foldA_lu", "B": G / "runs_v4screen_lu"}
FAM = {"unet": ["unet", "unet:s2", "unet:s3"], "tol": ["unet:tol", "unet:tol:s2", "unet:tol:s3"], "m1s": ["m1s", "m1s:s2", "m1s:s3"]}
CANDS = ["E9", "S1", "S2", "S3", "S4", "S5"]
REPS = 200
T0 = time.time()


def log(m):
    print(f"[stack {time.time() - T0:6.0f}s] {m}", flush=True)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def parts(path: Path) -> dict:
    return pickle.loads(path.read_bytes())["parts"]


def past(Y, w):
    cs = np.cumsum(Y, 0, dtype=np.int32)
    o = cs.copy()
    o[w:] -= cs[:-w]
    return o > 0


def onehot(v, n, drop_first=True):
    M = np.zeros((len(v), n), np.float64)
    M[np.arange(len(v)), v] = 1.0
    return M[:, 1:] if drop_first else M


def design(D: dict, kind: str) -> np.ndarray:
    lL, lU = D["lL2"], D["lU9"]
    reg = onehot(D["regime"], 4)
    base = [lL[:, None], lU[:, None]]
    if kind in ("S1", "S2"):
        cols = base + [reg, reg * lL[:, None], reg * lU[:, None]]
        if kind == "S2":
            cols += [onehot(D["region"], 8), D["season"]]
        return np.column_stack(cols)
    if kind == "S4":
        return np.column_stack([lL] + [D[f"l_{f}"] for f in FAM])
    if kind == "S3":
        return np.column_stack([lL, lU, D["regime"], D["region"], D["season"]])
    if kind == "S5":
        return np.column_stack([lL, lU, D["regime"], D["region"], D["season"]] + [D[f"l_{f}"] for f in FAM])
    raise KeyError(kind)


def fit_lgb(X, y, week, kind):
    import lightgbm as lgb

    mono = [1, 1, 0, 0, 0, 0] + ([1, 1, 1] if kind == "S5" else [])
    prm = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 2000, "feature_fraction": 1.0,
           "bagging_fraction": 1.0, "lambda_l2": 10.0, "monotone_constraints": mono, "verbose": -1, "num_threads": 6, "seed": 7}
    cat = [2, 3]
    best = []
    for half in (0, 1):  # 2-fold cross-fit inside the tune year: odd / even weeks
        tr, va = week % 2 != half, week % 2 == half
        dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=cat, free_raw_data=False)
        dva = lgb.Dataset(X[va], y[va], categorical_feature=cat, reference=dtr)
        b = lgb.train(prm, dtr, 600, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        best.append(b.best_iteration or 600)
    n = int(np.mean(best))
    return lgb.train(prm, lgb.Dataset(X, y, categorical_feature=cat), n), n


def tier_a(p_tu, y_tu, p_ev):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_tu, y_tu)
    th = best_f1_threshold(y_tu.astype(np.int8), iso.predict(p_tu))
    return iso.predict(p_ev) >= th


def main() -> None:
    ctx = scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    ylu = np.load(LAB / "y_lu.npy")
    Y = ylu > 0
    f3, f30 = past(Y, 3), past(Y, 30)
    f7 = past(Y, 7)
    D7 = np.zeros_like(f7)
    for t in range(len(dates)):
        D7[t] = ctx.R.dilate(f7[t], 1)
    region = np.asarray(ctx.S.region).astype(int)
    log("context ready")
    res: dict = {"note": __doc__.split("\n")[0], "windows": {}}
    for h, k in K.items():
        W = np.zeros_like(ylu)
        for j in range(1, k + 1):
            W[:-j] = np.maximum(W[:-j], ylu[j:])
        Rw: dict = {}
        for fold, d in FOLDS.items():
            ra, rb, bl = parts(d / f"A_new+cond_{h}.pkl"), parts(d / f"A_new+y18_{h}.pkl"), parts(d / f"A_new+blendE9_{h}.pkl")
            ref = {p: {"t0": ra[p]["t0"].astype(np.int64), "cell": ra[p]["cell"].astype(np.int64)} for p in ("tune", "eval")}
            fam = {f: ev40.unet_mean(s, fold, ref, k, dates) for f, s in FAM.items()}
            Dp = {}
            for p in ("tune", "eval"):
                t0, c = ref[p]["t0"], ref[p]["cell"]
                for x in (rb, bl):
                    assert (x[p]["t0"] == ra[p]["t0"]).all() and (x[p]["cell"] == ra[p]["cell"]).all()
                u9 = bl[p]["p_unet"].astype(np.float64)
                assert np.allclose(np.mean([fam[f][p] for f in FAM], axis=0), u9, atol=2e-6), (fold, h, p)
                doy = 2 * np.pi * np.asarray(dates[np.minimum(t0 + 1, len(dates) - 1)].dayofyear) / 365.25
                Dp[p] = {"t0": t0, "cell": c, "y": (W[t0, c] > 0), "E9": bl[p]["p"].astype(np.float64),
                         "lL2": logit((ra[p]["p"].astype(np.float64) + rb[p]["p"]) / 2), "lU9": logit(u9),
                         "regime": np.select([f3[t0, c], f30[t0, c], D7[t0, c]], [0, 1, 2], 3).astype(int),
                         "region": region[c], "season": np.column_stack([np.sin(doy), np.cos(doy)]),
                         **{f"l_{f}": logit(fam[f][p]) for f in FAM}}
            tu, ev = Dp["tune"], Dp["eval"]
            week = (tu["t0"] // 7).astype(int)
            P = {"E9": {"tune": tu["E9"], "eval": ev["E9"]}}
            info = {}
            for kind in CANDS[1:]:
                Xt, Xe = design(tu, kind), design(ev, kind)
                if kind in ("S3", "S5"):
                    m, n = fit_lgb(Xt, tu["y"].astype(int), week, kind)
                    P[kind] = {"tune": m.predict(Xt), "eval": m.predict(Xe)}
                    info[kind] = {"rounds": n}
                else:
                    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xt, tu["y"])
                    P[kind] = {"tune": lr.predict_proba(Xt)[:, 1], "eval": lr.predict_proba(Xe)[:, 1]}
                    info[kind] = {"coef": [round(float(v), 3) for v in lr.coef_[0][:8]], "n_par": int(lr.coef_.size + 1)}
            # ---- metrics on the eval year
            y, t0, c = ev["y"], ev["t0"], ev["cell"]
            cl = ctx.clean[t0, c]
            days = np.unique(t0)
            evs = scr.events_by_day(ctx, k, days)
            M = {}
            for nm in CANDS:
                pe = P[nm]["eval"]
                a = tier_a(P[nm]["tune"], tu["y"], pe)
                n_z, hit = ev38.zones_per_day(ctx, evs, t0, c, pe, days)
                M[nm] = {"pr_auc": round(float(ap(y, pe)), 4), "pr_new": round(float(ap(y[cl], pe[cl])), 4),
                         "precision": round(float((a & y).sum() / max(a.sum(), 1)), 4), "recall": round(float((a & y).sum() / max(y.sum(), 1)), 4),
                         "alerts_day": round(float(a.sum() / len(days)), 1), "zones40": round(float(hit.sum() / max(n_z.sum(), 1)), 4)}
            _, day = np.unique(t0, return_inverse=True)
            srt = {nm: ev38.Sorted(P[nm]["eval"], y, day) for nm in CANDS}
            rng = np.random.default_rng(7)
            Wb = [np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)).astype(np.float64) for _ in range(REPS)]
            one = np.ones(len(days))
            base = np.array([srt["E9"].ap(w) for w in Wb])
            for nm in CANDS[1:]:
                v = np.array([srt[nm].ap(w) for w in Wb]) - base
                M[nm]["d_pr"] = {"point": round(srt[nm].ap(one) - srt["E9"].ap(one), 4), "lo": round(float(np.percentile(v, 2.5)), 4),
                                 "hi": round(float(np.percentile(v, 97.5)), 4)}
                for q in ("pr_new", "zones40"):
                    M[nm][f"d_{q}"] = round(M[nm][q] - M["E9"][q], 4)
            Rw[fold] = {"metrics": M, "fit": info}
            log(f"{h} {fold}: " + " | ".join(f"{nm} PR {M[nm]['pr_auc']}" + (f" d {M[nm]['d_pr']['point']:+.4f} [{M[nm]['d_pr']['lo']:+.4f},{M[nm]['d_pr']['hi']:+.4f}]"
                                                                           if nm != "E9" else "") for nm in CANDS))
        res["windows"][h] = Rw
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # ---- acceptance (v7 P2 rule)
    acc = {}
    for nm in CANDS[1:]:
        cells = [(h, f) for h in K for f in FOLDS]
        pos = sum(res["windows"][h][f]["metrics"][nm]["d_pr"]["point"] >= 0 for h, f in cells)
        ci24 = all(res["windows"]["24h"][f]["metrics"][nm]["d_pr"]["lo"] >= 0 for f in FOLDS)
        new_ok = all(res["windows"][h][f]["metrics"][nm]["d_pr_new"] >= 0 for h, f in cells)
        zon_ok = all(res["windows"][h][f]["metrics"][nm]["d_zones40"] >= 0 for h, f in cells)
        acc[nm] = {"cells_dpr_ge0": f"{pos}/6", "ci24_ok": ci24, "newfire_ok": new_ok, "zones40_ok": zon_ok,
                   "accepted": bool(pos >= 4 and ci24 and new_ok and zon_ok),
                   "mean_dpr": round(float(np.mean([res["windows"][h][f]["metrics"][nm]["d_pr"]["point"] for h, f in cells])), 4)}
    res["acceptance"] = acc
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"acceptance {acc}")
    log(f"-> {OUT}")


if __name__ == "__main__":
    main()
