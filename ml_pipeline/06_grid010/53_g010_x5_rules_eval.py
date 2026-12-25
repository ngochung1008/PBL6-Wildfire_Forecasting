"""Grid 0.1° v8 — E9 / X5s / X5f under two matching rules: exact cell and 3x3 tolerance (local CPU, $0).

Rules (= X0, 47_g010_eval_contract.py; truth W_k = LU fire in t0+1..t0+k):
    exact  PR-AUC vs W_k; precision = alerts on a fire cell; recall = fire cells with an alert on the cell
    tol3   PR-AUC vs W_k dilated to the 3x3 block; precision = alerts with a fire in their 3x3;
           recall = fire cells (exact) with an alert in their 3x3
Alerts = tier A (isotonic + F1 threshold of the tune period), exactly as in 51_g010_x5s_train_test_eval.py:
    Train (in-sample, F5 package, every 2nd day; cached rows of script 51), F5 tune 2026-01..07, post-gap 2026-10-23..12-10,
    Test 2025-01-01..2026-12-10 (fold T, logistic + thresholds on 2024; also per year). Paired day bootstrap (200, seed 7)
    of the PR-AUC differences under both rules on the Test periods.
Output: data/05_multimodal_fusion/g010/g010_x5_rules_eval.json
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


e51 = _mod("e51", "51_g010_x5s_train_test_eval.py")  # packaged, nets12, fold_rows, CAND, PAIRS, BLENDF, ev40, ev38, scr
G, V8, F5, K, CAND, PAIRS = e51.G, e51.V8, e51.F5, e51.K, e51.CAND, e51.PAIRS
B33 = np.ones((1, 3, 3), bool)  # 3x3 in space, not across days


class Grid:
    """day x cell rasters of the rows of one period (every period here is a full grid: all cells x its days)"""

    def __init__(self, R, t0, cell, nC):
        self.R, self.nC = R, nC
        self.days, self.day = np.unique(t0, return_inverse=True)
        self.cell = cell
        assert len(t0) == len(self.days) * nC, "rows are not a full grid"

    def dil(self, v: np.ndarray) -> np.ndarray:
        """per-row value of the 3x3 dilation (same day) of the boolean row vector v"""
        r = np.zeros((len(self.days), *self.R.shape), bool)
        r[self.day, self.R.i[self.cell], self.R.j[self.cell]] = v
        r = ndimage.binary_dilation(r, structure=B33)
        return r[self.day, self.R.i[self.cell], self.R.j[self.cell]]


def rules(g: Grid, y, p, alert) -> dict:
    y = y > 0
    y3 = g.dil(y)
    a3 = g.dil(alert)
    nd, nal = len(g.days), int(alert.sum())
    out = {}
    for r, truth, caught in (("exact", y, alert), ("tol3", y3, a3)):
        P = float(truth[alert].mean()) if nal else 0.0
        Rc = float(caught[y].mean())
        out[r] = {"pr_auc": round(float(ap(truth, p)), 4), "precision": round(P, 4), "recall": round(Rc, 4),
                  "f1": round(2 * P * Rc / max(P + Rc, 1e-12), 4), "base_rate": round(float(truth.mean()), 4)}
    out["alerts_day"] = round(nal / nd, 1)
    return out


def boot(g: Grid, y, P: dict, reps=200, seed=7) -> dict:
    y = (y > 0)
    y3 = g.dil(y)
    rng = np.random.default_rng(seed)
    nd = len(g.days)
    Wb = [np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(np.float64) for _ in range(reps)]
    one = np.ones(nd)
    res = {}
    for r, truth in (("exact", y), ("tol3", y3)):
        srt = {nm: e51.ev38.Sorted(P[nm], truth.astype(np.int8), g.day) for nm in CAND}
        val = {nm: np.array([s.ap(w) for w in Wb]) for nm, s in srt.items()}
        res[r] = {f"{a}-{b}": {"point": round(srt[a].ap(one) - srt[b].ap(one), 4), "lo": round(float(np.percentile(val[a] - val[b], 2.5)), 4),
                               "hi": round(float(np.percentile(val[a] - val[b], 97.5)), 4)} for a, b in PAIRS}
    return res


def main() -> None:
    t_all = time.time()
    ctx = e51.scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    R, nC = ctx.R, ctx.nC
    # check: the vectorised dilation = the per-day Raster.dilate of the screens
    rng = np.random.default_rng(0)
    v = rng.random((3, nC)) < 0.02
    g0 = Grid(R, np.repeat(np.arange(3), nC), np.tile(np.arange(nC), 3), nC)
    assert (g0.dil(v.ravel()).reshape(3, nC) == np.stack([R.dilate(v[i], 1) for i in range(3)])).all()
    MAN = {nm: json.loads((G / f"models_{nm.lower()}" / "manifest.json").read_text(encoding="utf-8")) for nm in CAND}
    res = {"note": __doc__.split("\n")[0], "train_F5_in_sample": {}, "F5_tune": {}, "F5_post_gap": {}, "test_fold_T": {}}
    ylu = np.load(e51.ev40.LAB / "y_lu.npy")
    for h, k in K.items():
        t_h = time.time()
        # ---- train (cached rows of script 51, stride 2)
        z = np.load(V8 / "train_pred" / f"train_rows_{h}_s2.npz")
        t0, cell, y = z["t0"].astype(np.int64), z["cell"].astype(np.int64), z["y"]
        g = Grid(R, t0, cell, nC)
        pl, u9, g3 = z["pl"], z["u9"].astype(np.float64), z["g3"].astype(np.float64)
        res["train_F5_in_sample"][h] = {nm: rules(g, y, *e51.packaged(MAN[nm], h, nm, pl, u9, g3)) for nm in CAND}
        res["train_F5_in_sample"][h]["days"] = int(len(g.days))
        # ---- F5 tune / post-gap (stored blend runs, packaged thresholds)
        B = {nm: pickle.loads((F5 / f"A_new+{e51.BLENDF[nm]}_{h}.pkl").read_bytes())["parts"] for nm in CAND}
        for part, key in (("tune", "F5_tune"), ("eval", "F5_post_gap")):
            d0 = B["X5s"][part]
            t0, cell, y = d0["t0"].astype(np.int64), d0["cell"].astype(np.int64), d0["y"]
            g = Grid(R, t0, cell, nC)
            res[key][h] = {}
            for nm in CAND:
                w = MAN[nm]["windows"][h]
                p = B[nm][part]["p"].astype(np.float64)
                al = np.interp(p, w["calibration"]["x"], w["calibration"]["y"]) >= w["threshold_f1_calibrated"]
                res[key][h][nm] = rules(g, y, p, al)
        # ---- Test (fold T)
        W = np.zeros_like(ylu)
        for j in range(1, k + 1):
            W[:-j] = np.maximum(W[:-j], ylu[j:])
        dT = e51.fold_rows("T", h, k, ctx, dates, W)
        assert dT["rows_dropped"] == 0
        dd = dates[dT["t0"]]
        res["test_fold_T"][h] = {}
        for nm_p, (a, b) in {"2025": ("2025-01-01", "2025-12-31"), "2026": ("2026-01-01", "2026-12-10"),
                             "2025-26": ("2025-01-01", "2026-12-10")}.items():
            m = np.asarray((dd >= pd.Timestamp(a)) & (dd <= pd.Timestamp(b)))
            g = Grid(R, dT["t0"][m], dT["cell"][m], nC)
            res["test_fold_T"][h][nm_p] = {nm: rules(g, dT["y"][m], dT["p"][nm][m], dT["alert"][nm][m]) for nm in CAND}
            res["test_fold_T"][h][nm_p]["boot"] = boot(g, dT["y"][m], {nm: dT["p"][nm][m] for nm in CAND})
        for key in ("train_F5_in_sample", "F5_tune", "F5_post_gap"):
            v = res[key][h]
            print(f"[{key}] {h} " + " | ".join(f"{nm} exact PR {v[nm]['exact']['pr_auc']} P {v[nm]['exact']['precision']} R {v[nm]['exact']['recall']}"
                                               f" · 3x3 PR {v[nm]['tol3']['pr_auc']} P {v[nm]['tol3']['precision']} R {v[nm]['tol3']['recall']}" for nm in CAND), flush=True)
        v = res["test_fold_T"][h]["2025-26"]
        print(f"[test 2025-26] {h} " + " | ".join(f"{nm} exact PR {v[nm]['exact']['pr_auc']} P {v[nm]['exact']['precision']} R {v[nm]['exact']['recall']}"
                                                  f" · 3x3 PR {v[nm]['tol3']['pr_auc']} P {v[nm]['tol3']['precision']} R {v[nm]['tol3']['recall']}" for nm in CAND)
              + f" | boot {v['boot']} ({time.time() - t_h:.0f}s)", flush=True)
        (G / "g010_x5_rules_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> g010_x5_rules_eval.json ({time.time() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
