"""Grid 0.1° v8 LR — long-range outlook: LightGBM vs GNN vs U-Net vs climatology, folds A and B (local CPU, $0).

Rows = the eval / tune grids of 54_g010_longrange_lgb.py (every 2nd as-of day x all cells, target 8-day block j inside the
period). Candidates per fold x lead j:
    CLIM   block climatology (LOYO) = the seasonal cycle of the cell        PERS   ff_rate_365d
    LGB    54_g010_longrange_lgb.py                                         LGB-noENSO  same without oni_* (if run)
    GNN    48_g010_v8_zoo_modal.py gnn:lr (head j)                          UNET   unet:lr (head j)
    LGB+GNN, LGB+UNET, LGB+GNN+UNET   logit blends fitted on the tune blocks (logistic regression, as E9)
Metrics: PR-AUC exact and 3x3, skill vs CLIM = (AP - AP_clim) / (1 - AP_clim), tier A precision / recall (isotonic + F1
threshold on the tune blocks), paired day bootstrap (200, seed 7) of the main differences. Output g010_longrange_eval.json
"""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

os.environ["G010_LABEL"] = "lu"
HERE = Path(__file__).resolve().parent


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


lr54 = _mod("lr54", "54_g010_longrange_lgb.py")
scr, ev38 = lr54.scr, lr54.ev38
G = lr54.G
V8 = G / "runs_v8"
PAIRS = [("LGB", "CLIM"), ("GNN", "LGB"), ("UNET", "LGB"), ("LGB+GNN", "LGB"), ("LGB+UNET", "LGB"), ("LGB+GNN+UNET", "LGB"), ("LGB+GNN", "CLIM"), ("LGB", "LGB-noENSO")]


def net_rows(r: dict, part: str, t0, cell, q: int, off: int) -> np.ndarray:
    lut = np.full(int(t0.max()) + 10, -1, np.int64)
    tt = np.asarray(r[f"{part}_t0"], np.int64) + off
    ok = tt < len(lut)
    lut[tt[ok]] = np.arange(len(tt))[ok]
    rows = lut[t0]
    assert (rows >= 0).all(), part
    return r[f"{part}_p"][rows, q, cell].astype(np.float64)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(cols_tu, cols_ev, y_tu):
    from sklearn.linear_model import LogisticRegression
    Xt = np.column_stack([logit(c) for c in cols_tu])
    Xe = np.column_stack([logit(c) for c in cols_ev])
    lr = LogisticRegression(C=1.0, max_iter=500).fit(Xt, y_tu)
    return lr.predict_proba(Xt)[:, 1], lr.predict_proba(Xe)[:, 1], [round(float(v), 4) for v in (*lr.coef_[0], lr.intercept_[0])]


def main() -> None:
    t_all = time.time()
    ctx = scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    R = ctx.R
    res = {"note": __doc__.split("\n")[0], "folds": {}}
    for fold in ("A", "B"):
        nets = {}
        for nm, spec in (("GNN", "gnn_lr"), ("UNET", "unet_lr")):
            f = V8 / f"{spec}_{fold}.pkl"
            if f.is_file():
                nets[nm] = pickle.loads(f.read_bytes())
        off = {nm: int(dates.get_loc(pd.Timestamp(r["dates_start"]))) for nm, r in nets.items()}
        res["folds"][fold] = {"nets_tune_ap": {nm: round(float(r["best_tune_ap_mean"]), 4) for nm, r in nets.items()}, "leads": {}}
        for j in lr54.LEADS:
            pk = lr54.OUT / f"{fold}_j{j}.pkl"
            if not pk.is_file():
                continue
            parts = pickle.loads(pk.read_bytes())
            pne = lr54.OUT / f"{fold}_j{j}_noenso.pkl"
            pn = pickle.loads(pne.read_bytes()) if pne.is_file() else None
            S = {}
            for part in ("tune", "eval"):
                d = parts[part]
                t0, cell = d["t0"].astype(np.int64), d["cell"].astype(np.int64)
                S[part] = {"LGB": d["p_lgb"].astype(np.float64), "CLIM": d["p_clim"].astype(np.float64), "PERS": d["p_pers"].astype(np.float64)}
                if pn is not None:
                    assert (pn[part]["t0"] == d["t0"]).all()
                    S[part]["LGB-noENSO"] = pn[part]["p_lgb"].astype(np.float64)
                for nm, r in nets.items():
                    q = r["lr_leads"].index(j)
                    S[part][nm] = net_rows(r, part, t0, cell, q, off[nm])
            y_tu, y_ev = parts["tune"]["y"], parts["eval"]["y"]
            wts = {}
            for combo in (["LGB", "GNN"], ["LGB", "UNET"], ["LGB", "GNN", "UNET"]):
                if all(c in S["eval"] for c in combo):
                    nm = "+".join(combo)
                    S["tune"][nm], S["eval"][nm], wts[nm] = blend([S["tune"][c] for c in combo], [S["eval"][c] for c in combo], y_tu)
            ev = parts["eval"]
            t0, cell = ev["t0"].astype(np.int64), ev["cell"].astype(np.int64)
            y = y_ev > 0
            y3, day = lr54.dil(R, t0, cell, y)
            M = {}
            for nm in S["eval"]:
                ptu, pev = S["tune"][nm], S["eval"][nm]
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(ptu, y_tu)
                th = scr.best_f1_threshold(y_tu, iso.predict(ptu))
                al = iso.predict(pev) >= th
                a3, _ = lr54.dil(R, t0, cell, al)
                M[nm] = {"pr_auc": round(float(ap(y, pev)), 4), "pr_auc_3x3": round(float(ap(y3, pev)), 4),
                         "precision": round(float(y[al].mean()) if al.any() else 0.0, 4), "recall": round(float(al[y].mean()), 4),
                         "precision_3x3": round(float(y3[al].mean()) if al.any() else 0.0, 4), "recall_3x3": round(float(a3[y].mean()), 4),
                         "alerts_day": round(float(al.sum() / (day.max() + 1)), 1)}
            for nm in M:
                for rr in ("pr_auc", "pr_auc_3x3"):
                    c = M["CLIM"][rr]
                    M[nm][f"skill_{rr}"] = round((M[nm][rr] - c) / (1 - c), 4)
            rng = np.random.default_rng(7)
            nd = int(day.max()) + 1
            Wb = [np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(np.float64) for _ in range(200)]
            one = np.ones(nd)
            bo = {}
            for rule, truth in (("exact", y.astype(np.int8)), ("3x3", y3.astype(np.int8))):
                need = sorted({x for pr in PAIRS for x in pr if x in S["eval"]})
                srt = {nm: ev38.Sorted(S["eval"][nm], truth, day) for nm in need}
                val = {nm: np.array([s_.ap(w) for w in Wb]) for nm, s_ in srt.items()}
                for a_, b_ in PAIRS:
                    if a_ in srt and b_ in srt:
                        bo[f"{a_} - {b_} ({rule})"] = {"point": round(srt[a_].ap(one) - srt[b_].ap(one), 4),
                                                      "lo": round(float(np.percentile(val[a_] - val[b_], 2.5)), 4),
                                                      "hi": round(float(np.percentile(val[a_] - val[b_], 97.5)), 4)}
            res["folds"][fold]["leads"][str(j)] = {"days": f"{lr54.BLOCK * (j - 1) + 1}-{lr54.BLOCK * j}", "eval_days": nd,
                                                   "base_rate": round(float(y.mean()), 4), "base_rate_3x3": round(float(y3.mean()), 4),
                                                   "metrics": M, "blend_weights": wts, "boot": bo}
            print(f"[{fold} j{j}] base {y.mean():.3f} | " + " | ".join(f"{nm} {M[nm]['pr_auc']}/{M[nm]['pr_auc_3x3']}" for nm in M)
                  + f" | {({k: v['point'] for k, v in bo.items() if 'exact' in k})}", flush=True)
        (G / "g010_longrange_eval.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> g010_longrange_eval.json ({time.time() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
