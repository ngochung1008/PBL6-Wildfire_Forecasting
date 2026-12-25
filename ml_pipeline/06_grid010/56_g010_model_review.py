"""Grid 0.1° — final model review: new fires vs continuing fires for v3, v5, v5U, E9, X5s, X5f (local CPU, $0).

Rows = script 40's (all cells x valid days of the out-of-sample years): 2023 (fold A), 2024 (fold B), Test 2025-26
(fold T); each year predicted by models that never saw it, thresholds from its own tune year (tier A: isotonic + F1).
Split of the fire rows (truth W_k = LU fire in t0+1..t0+k):
    new fire        clean row: no fire in the cell's 3x3 during t0-6..t0 (script 11 / 31 definition)
    continuing      not clean: the 3x3 burned within the last 7 days (recurring / spreading / persisting fires)
Metrics per period x window x model:
    PR-AUC on all rows, on clean rows (new) and on non-clean rows (continuing); recall of new and of continuing fire
    cells at the tier-A threshold; overall precision and alerts per day; zones40 = share of new-fire events (connected
    clean fire cells) covered by 40 NMS watch zones/day (tier B). Paired day bootstrap (200, seed 7) vs E9.
Output: data/05_multimodal_fusion/g010/g010_model_review.json
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


e51 = _mod("e51", "51_g010_x5s_train_test_eval.py")
ev40, ev38, scr = e51.ev40, e51.ev38, e51.scr
G, K = e51.G, e51.K
MODELS = ["v3", "v5", "v5U", "E9", "X5s", "X5f"]
PERIODS = {"2023": "A", "2024": "B", "Test 2025-26": "T"}


def metrics(y, p, al, clean, t0) -> dict:
    y = y > 0
    new, cont = y & clean, y & ~clean
    tp, fp = int((al & y).sum()), int((al & ~y).sum())
    nd = len(np.unique(t0))
    return {"pr_all": round(float(ap(y, p)), 4), "pr_new": round(float(ap(y[clean], p[clean])), 4),
            "pr_cont": round(float(ap(y[~clean], p[~clean])), 4),
            "recall_new": round(float(al[new].mean()), 4), "recall_cont": round(float(al[cont].mean()), 4),
            "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(int(y.sum()), 1), 4), "alerts_day": round((tp + fp) / nd, 1),
            "fires_new": int(new.sum()), "fires_cont": int(cont.sum()), "share_new": round(float(new.sum() / max(y.sum(), 1)), 4)}


def boot(y, P: dict, clean, t0, reps=200, seed=7) -> dict:
    days, day = np.unique(t0, return_inverse=True)
    rng = np.random.default_rng(seed)
    Wb = [np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)).astype(np.float64) for _ in range(reps)]
    one = np.ones(len(days))
    out = {}
    for sub, m in (("all", np.ones(len(y), bool)), ("new", clean), ("cont", ~clean)):
        srt = {nm: ev38.Sorted(P[nm][m], (y[m] > 0).astype(np.int8), day[m]) for nm in MODELS}
        val = {nm: np.array([s.ap(w) for w in Wb]) for nm, s in srt.items()}
        for nm in MODELS:
            if nm != "E9":
                d = val[nm] - val["E9"]
                out[f"{nm}-E9 {sub}"] = {"point": round(srt[nm].ap(one) - srt["E9"].ap(one), 4),
                                         "lo": round(float(np.percentile(d, 2.5)), 4), "hi": round(float(np.percentile(d, 97.5)), 4)}
    return out


def main() -> None:
    t_all = time.time()
    ctx = scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    ylu, y0 = np.load(ev40.LAB / "y_lu.npy"), np.load(ev40.LAB / "y_l0.npy")
    res = {"note": __doc__.split("\n")[0], "windows": {}}
    for h, k in K.items():
        t_h = time.time()
        W = np.zeros_like(ylu)
        W0 = np.zeros_like(y0)
        for j in range(1, k + 1):
            W[:-j], W0[:-j] = np.maximum(W[:-j], ylu[j:]), np.maximum(W0[:-j], y0[j:])
        evs_all = {}
        D = {}
        for per, f in PERIODS.items():
            a = ev40.fold_models(f, h, k, ctx, dates, W, W0)          # v3, v5, v5U, E9
            b = e51.fold_rows(f, h, k, ctx, dates, W)                  # E9, X5s, X5f (same rows)
            assert (a["t0"] == b["t0"]).all() and (a["cell"] == b["cell"]).all()
            assert np.allclose(a["p"]["E9"], b["p"]["E9"]), (f, h)
            P = {**a["p"], "X5s": b["p"]["X5s"], "X5f": b["p"]["X5f"]}
            A = {**a["alert"], "X5s": b["alert"]["X5s"], "X5f": b["alert"]["X5f"]}
            D[per] = {"t0": a["t0"], "cell": a["cell"], "y": a["y"], "clean": a["clean"], "p": P, "alert": A}
        D["2023-2026 (pooled)"] = {q: np.concatenate([D[p][q] for p in PERIODS]) for q in ("t0", "cell", "y", "clean")}
        D["2023-2026 (pooled)"]["p"] = {nm: np.concatenate([D[p]["p"][nm] for p in PERIODS]) for nm in MODELS}
        D["2023-2026 (pooled)"]["alert"] = {nm: np.concatenate([D[p]["alert"][nm] for p in PERIODS]) for nm in MODELS}
        R = {}
        for per, d in D.items():
            R[per] = {"metrics": {nm: metrics(d["y"], d["p"][nm], d["alert"][nm], d["clean"], d["t0"]) for nm in MODELS},
                      "boot_vs_E9": boot(d["y"], d["p"], d["clean"], d["t0"])}
            if per in PERIODS:  # tier B: 40 NMS zones/day on clean cells
                days = np.unique(d["t0"])
                evs = scr.events_by_day(ctx, k, days)
                evs_all[per] = evs
                for nm in MODELS:
                    n, hit = ev38.zones_per_day(ctx, evs, d["t0"], d["cell"], d["p"][nm], days)
                    R[per]["metrics"][nm]["zones40"] = round(float(hit.sum() / max(n.sum(), 1)), 4)
                    R[per]["metrics"][nm]["_zn"] = [float(n.sum()), float(hit.sum())]
        for nm in MODELS:  # pooled zones40 = events pooled over the 3 periods
            n = sum(R[p]["metrics"][nm]["_zn"][0] for p in PERIODS)
            hit = sum(R[p]["metrics"][nm]["_zn"][1] for p in PERIODS)
            R["2023-2026 (pooled)"]["metrics"][nm]["zones40"] = round(hit / max(n, 1), 4)
        for per in R:
            for nm in MODELS:
                R[per]["metrics"][nm].pop("_zn", None)
        res["windows"][h] = R
        for per, v in R.items():
            print(f"[{h} {per}] " + " | ".join(f"{nm} all {v['metrics'][nm]['pr_all']} new {v['metrics'][nm]['pr_new']} cont {v['metrics'][nm]['pr_cont']} "
                                             f"z40 {v['metrics'][nm]['zones40']}" for nm in MODELS), flush=True)
        print(f"[{h}] done ({time.time() - t_h:.0f}s)", flush=True)
        (G / "g010_model_review.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> g010_model_review.json ({time.time() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
