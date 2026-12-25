"""Grid 0.1° — score v3, v5, v5U and E9 on the real Test 2025-01-01..2026-12-10 and on all out-of-sample years (local CPU).

Fold T = v3's final split: train 2012-03..2023, tune 2024 (early stopping, blend weights, calibration, thresholds),
Test 2025-01-01..2026-12-10 only predicted. Models on fold T, all on the same rows (every cell x every valid day):
    v3   = WBNnR fold F (runs_v3, trained on the old label L0)
    v5   = L2 = mean(LightGBM U-cond, U-2018)                      runs_v4screen_foldT_lu (15_g010_v4_screen.py, V4SCREEN_FOLD=T)
    v5U  = L2 + U-Net 'unet' seed 1 (= the u1 recipe, 33_g010_arch_zoo_modal.py; u1 itself has no fold T run)
    E9   = L2 + mean of the 9 E9 nets                              runs_v7/*_T.pkl
'full' = every out-of-sample year pooled: 2023 (fold A), 2024 (fold B), 2025 + 2026 (fold T); on A/B v5U and E9 are the
stored blends (A_new+blendU / A_new+blendE9), each fold with its own tune-year thresholds.
Metrics (truth = LU window label; L0 = old one-sensor forest label): PR-AUC, tier A (isotonic + F1 threshold on the tune
year) precision / recall / alerts per day, PR-AUC on clean rows (new fires), paired day-bootstrap CI of E9 - v5U and E9 - v3.
Output: data/05_multimodal_fusion/g010/g010_test_2025_26_eval.json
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


scr = _mod("scr", "15_g010_v4_screen.py")
ev38 = _mod("ev38", "38_g010_v7_eval.py")
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
ZOO = G / "runs_v7"
K = {"24h": 1, "48h": 2, "72h": 3}
NETS = ["unet", "unet:s2", "unet:s3", "unet:tol", "unet:tol:s2", "unet:tol:s3", "m1s", "m1s:s2", "m1s:s3"]
LGB = {"A": G / "runs_v4screen_foldA_lu", "B": G / "runs_v4screen_lu", "T": G / "runs_v4screen_foldT_lu"}
V3 = {"A": "A", "B": "B", "T": "F"}
MODELS = ["v3", "v5", "v5U", "E9"]
REPS = 200


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def parts(path: Path) -> dict:
    return pickle.loads(path.read_bytes())["parts"]


def on_rows(src: dict, ref: dict, nD: int, nC: int) -> np.ndarray:
    """probabilities of a run on the reference rows (NaN where the run has no row)"""
    P = np.full((nD + 5, nC), np.nan, np.float32)
    P[src["t0"].astype(np.int64), src["cell"].astype(np.int64)] = src["p"]
    return P[ref["t0"], ref["cell"]].astype(np.float64)


def unet_mean(specs: list[str], fold: str, ref: dict, k: int, dates) -> dict:
    out = {}
    rs = [pickle.loads((ZOO / f"{s.replace(':', '_')}_{fold}.pkl").read_bytes()) for s in specs]
    for p in ("tune", "eval"):
        out[p] = np.mean([ev38.unet_on_rows(r, {q: ref[q] for q in ("tune", "eval")}, k, dates)[p] for r in rs], axis=0)
    return out


def blend(l2: dict, u: dict, y_tu) -> tuple[dict, list]:
    X = {p: np.column_stack([logit(l2[p]), logit(u[p])]) for p in ("tune", "eval")}
    lr = LogisticRegression(C=1.0, max_iter=500).fit(X["tune"], y_tu)
    return {p: lr.predict_proba(X[p])[:, 1] for p in X}, [round(float(v), 4) for v in (*lr.coef_[0], lr.intercept_[0])]


def fold_models(fold: str, h: str, k: int, ctx, dates, W, W0) -> dict:
    """scores of the 4 models on the reference rows (LightGBM grid) of one fold: tune + eval, labels, tier-A alerts"""
    ra, rb = parts(LGB[fold] / f"A_new+cond_{h}.pkl"), parts(LGB[fold] / f"A_new+y18_{h}.pkl")
    ref = {p: {"t0": ra[p]["t0"].astype(np.int64), "cell": ra[p]["cell"].astype(np.int64)} for p in ("tune", "eval")}
    for p in ("tune", "eval"):
        assert (rb[p]["t0"] == ra[p]["t0"]).all() and (rb[p]["cell"] == ra[p]["cell"]).all()
    nD, nC = ctx.nD, ctx.nC
    y_tu = W[ref["tune"]["t0"], ref["tune"]["cell"]].astype(np.int8)
    S = {"v5": {p: (ra[p]["p"].astype(np.float64) + rb[p]["p"]) / 2 for p in ("tune", "eval")}}
    v3 = parts(G / "runs_v3" / f"WBNnR_{V3[fold]}_{h}.pkl")
    S["v3"] = {p: on_rows(v3[p], ref[p], nD, nC) for p in ("tune", "eval")}
    wts = {}
    if fold == "T":
        S["v5U"], wts["v5U"] = blend(S["v5"], unet_mean(["unet"], "T", ref, k, dates), y_tu)
        S["E9"], wts["E9"] = blend(S["v5"], unet_mean(NETS, "T", ref, k, dates), y_tu)
    else:
        for nm, f in (("v5U", "blendU"), ("E9", "blendE9")):
            b = parts(LGB[fold] / f"A_new+{f}_{h}.pkl")
            S[nm] = {p: on_rows(b[p], ref[p], nD, nC) for p in ("tune", "eval")}
    ok = np.ones(len(ref["eval"]["t0"]), bool)
    for nm in MODELS:
        ok &= np.isfinite(S[nm]["eval"])
    okt = np.ones(len(ref["tune"]["t0"]), bool)
    for nm in MODELS:
        okt &= np.isfinite(S[nm]["tune"])
    t0, cell = ref["eval"]["t0"][ok], ref["eval"]["cell"][ok]
    out = {"t0": t0, "cell": cell, "y": W[t0, cell].astype(np.int8), "y0": W0[t0, cell].astype(np.int8), "clean": ctx.clean[t0, cell],
           "rows_dropped": int((~ok).sum()), "tune_rows_dropped": int((~okt).sum()), "weights": wts, "p": {}, "alert": {}}
    for nm in MODELS:
        ptu, pev = S[nm]["tune"][okt], S[nm]["eval"][ok]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(ptu, y_tu[okt])
        th = best_f1_threshold(y_tu[okt], iso.predict(ptu))
        out["p"][nm], out["alert"][nm] = pev, iso.predict(pev) >= th
        ndt = len(np.unique(ref["tune"]["t0"][okt]))
        out.setdefault("tune_stats", {})[nm] = {"alerts_day": round(float((iso.predict(ptu) >= th).sum() / ndt), 1), "mean_p": round(float(ptu.mean()), 4),
                                                "obs_rate": round(float(y_tu[okt].mean()), 4), "threshold_cal": round(float(th), 4)}
    return out


def metrics(d: dict, m: np.ndarray, nm: str) -> dict:
    y, p, a = d["y"][m] > 0, d["p"][nm][m], d["alert"][nm][m]
    cl = d["clean"][m]
    tp, fp = int((a & y).sum()), int((a & ~y).sum())
    nd = len(np.unique(d["t0"][m]))
    return {"pr_auc": round(float(ap(y, p)), 4), "pr_auc_l0": round(float(ap(d["y0"][m] > 0, p)), 4), "pr_auc_new": round(float(ap(y[cl], p[cl])), 4),
            "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(int(y.sum()), 1), 4), "alerts_day": round((tp + fp) / max(nd, 1), 1),
            "tp": tp, "fp": fp, "pos": int(y.sum()), "days": nd}


def boot(d: dict, m: np.ndarray, pairs, reps=REPS, seed=7) -> dict:
    days, day = np.unique(d["t0"][m], return_inverse=True)
    y = d["y"][m]
    srt = {nm: ev38.Sorted(d["p"][nm][m], y, day) for nm in {x for pr in pairs for x in pr}}
    rng = np.random.default_rng(seed)
    Wb = [np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)).astype(np.float64) for _ in range(reps)]
    val = {nm: np.array([s.ap(w) for w in Wb]) for nm, s in srt.items()}
    one = np.ones(len(days))
    return {f"{a}-{b}": {"point": round(srt[a].ap(one) - srt[b].ap(one), 4), "lo": round(float(np.percentile(val[a] - val[b], 2.5)), 4),
                         "hi": round(float(np.percentile(val[a] - val[b], 97.5)), 4)} for a, b in pairs}


def main() -> None:
    t_all = time.time()
    ctx = scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    ylu, y0 = np.load(LAB / "y_lu.npy"), np.load(LAB / "y_l0.npy")
    res: dict = {"note": __doc__.split("\n")[0], "windows": {}}
    yr = {"2025": ("2025-01-01", "2025-12-31"), "2026": ("2026-01-01", "2026-12-10"), "2026_before_snpp_end": ("2026-01-01", "2026-10-29"),
          "2025-26": ("2025-01-01", "2026-12-10")}
    for h, k in K.items():
        W = np.zeros_like(ylu)
        W0 = np.zeros_like(y0)
        for j in range(1, k + 1):
            W[:-j], W0[:-j] = np.maximum(W[:-j], ylu[j:]), np.maximum(W0[:-j], y0[j:])
        F = {f: fold_models(f, h, k, ctx, dates, W, W0) for f in ("A", "B", "T")}
        print(f"[test] {h}: models scored on the rows ({time.time() - t_all:.0f}s); dropped rows "
              f"{ {f: (F[f]['rows_dropped'], F[f]['tune_rows_dropped']) for f in F} }; T weights {F['T']['weights']}", flush=True)
        R: dict = {"weights_T": F["T"]["weights"], "periods": {}}
        dT = F["T"]
        dd = dates[dT["t0"]]
        for nm_p, (a, b) in yr.items():
            m = (dd >= pd.Timestamp(a)) & (dd <= pd.Timestamp(b))
            R["periods"][nm_p] = {"metrics": {nm: metrics(dT, m, nm) for nm in MODELS},
                                  "boot": boot(dT, m, [("E9", "v5U"), ("E9", "v3"), ("E9", "v5")])}
        # full = 2023 + 2024 + 2025-26 pooled (each year predicted by a model that never saw it)
        full = {"t0": np.concatenate([F[f]["t0"] for f in F]), "cell": np.concatenate([F[f]["cell"] for f in F]),
                "y": np.concatenate([F[f]["y"] for f in F]), "y0": np.concatenate([F[f]["y0"] for f in F]),
                "clean": np.concatenate([F[f]["clean"] for f in F]),
                "p": {nm: np.concatenate([F[f]["p"][nm] for f in F]) for nm in MODELS},
                "alert": {nm: np.concatenate([F[f]["alert"][nm] for f in F]) for nm in MODELS}}
        m = np.ones(len(full["t0"]), bool)
        R["periods"]["full_2023-2026"] = {"metrics": {nm: metrics(full, m, nm) for nm in MODELS},
                                          "boot": boot(full, m, [("E9", "v5U"), ("E9", "v3"), ("E9", "v5")])}
        for f, (a, b) in (("A", ("2023-01-01", "2023-12-31")), ("B", ("2024-01-01", "2024-12-31"))):
            R["periods"][a[:4]] = {"metrics": {nm: metrics(F[f], np.ones(len(F[f]["t0"]), bool), nm) for nm in MODELS}}
        res["windows"][h] = R
        for nm_p, v in R["periods"].items():
            print(f"[test] {h} {nm_p:22s} " + " | ".join(f"{nm} PR {v['metrics'][nm]['pr_auc']} P {v['metrics'][nm]['precision']} R {v['metrics'][nm]['recall']}"
                                                         for nm in MODELS) + (f" | E9-v5U {v['boot']['E9-v5U']}" if "boot" in v else ""), flush=True)
        (G / "g010_test_2025_26_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> g010_test_2025_26_eval.json ({time.time() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
