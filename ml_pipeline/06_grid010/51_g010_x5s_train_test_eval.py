"""Grid 0.1° X5s / X5f (v8) — train / tune / Test metrics of X5s and X5f vs E9 (local CPU).

TRAIN (in-sample, optimistic): the packaged fold-F5 models (models_x5s, models_x5f, models_e9 manifests: blend weights, isotonic
    calibration, F1 threshold, all fitted on the F5 tune period) scored on the F5 TRAIN period 2012-03..2025-12,
    every STRIDE-th day x all 2,793 cells (an unbiased subsample of the days).
      LightGBM: the 6 F5 boosters on features rebuilt with script 15's code (nwp / X_of below are copies of the
                nested functions of 15_g010_v4_screen.run, tier A, fcw off), simulated forecasts drawn with the
                'train' injector seed 0. Checked: the copy reproduces the stored F5 post-gap predictions.
      nets:     runs_v8/train_pred/*_F5.pkl (48_g010_v8_zoo_modal.py --predict-train: stored F5 weights, seed 0 draws).
    Note: U-2018 was fitted on 2018-04..2025-12 only, so 2012-03..2018-03 is out-of-sample for that half of L2.
    The train rows (t0, cell, y, L2, U9, G3) are cached in runs_v8/train_pred/train_rows_{h}_s{stride}.npz.
TUNE F5 2026-01..07 and post-gap 2026-10-23..12-10 (info): stored blend runs (scripts 39 / 50 / 52), packaged thresholds.
TEST 2025-01-01..2026-12-10 = fold T (train ..2023, tune 2024), same recipe as 40_g010_test_2025_26_eval.py:
    E9 = blend(L2, mean 9 nets), X5s = blend(L2, mean 9 nets, mean 3 GNN), X5f = blend(L2, mean 12 nets), logistic on 2024; isotonic + F1 threshold
    on 2024; rows = those of script 40 (cells where v3 also has a score). Also 'full' 2023-2026 pooled (A, B, T).
    The Test was already read twice: these numbers are information, no model is selected on them.
Output: data/05_multimodal_fusion/g010/g010_x5s_train_test_eval.json
Run: PYTHONIOENCODING=utf-8 env/Scripts/python.exe ml_pipeline/06_grid010/51_g010_x5s_train_test_eval.py [--stride 3]
"""
from __future__ import annotations

import argparse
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
ROOT = HERE.parents[1]


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ev40 = _mod("ev40", "40_g010_test_2025_26_eval.py")  # also loads script 15 (ev40.scr) and 38 (ev40.ev38)
scr, ev38 = ev40.scr, ev40.ev38
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
V7, V8 = G / "runs_v7", G / "runs_v8"
F5 = G / "runs_v4screen_foldF5_lu"
K = {"24h": 1, "48h": 2, "72h": 3}
NETS9 = ev40.NETS
GNNS = ["gnn", "gnn:s2", "gnn:s3"]
TRAIN_WIN = ("2012-03-01", "2025-12-31")
POSTGAP = ("2026-10-23", "2026-12-10")
CAND = ["E9", "X5s", "X5f"]
PAIRS = [("X5s", "E9"), ("X5f", "E9"), ("X5s", "X5f")]
BLENDF = {"E9": "blendE9", "X5s": "blendX5s", "X5f": "blendX5f"}


def nets12(pu, pg):  # mean of the 12 nets = family-equal mean of unet, unet:tol, m1s, gnn (3 seeds each)
    return 0.75 * np.asarray(pu, np.float64) + 0.25 * np.asarray(pg, np.float64)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


# ------------------------------------------------------------------------------------------- LightGBM features (copy of 15)
class LgbF5:
    """the 6 F5 boosters + script 15's tier-A feature code (nested nwp / X_of of run(), copied, fcw off)"""

    def __init__(self, ctx) -> None:
        import lightgbm as lgb

        self.ctx, self.S = ctx, ctx.S
        nsens = np.where(pd.DatetimeIndex(self.S.dates) < pd.Timestamp(scr.SENSOR2_START), 1.0, 2.0).astype(np.float32)
        self.nsens = np.concatenate([nsens, np.full(8, 2.0, np.float32)])
        self.models = {}
        for h, k in K.items():
            for m in ("cond", "y18"):
                spec = scr.parse(f"A_new+{m}_{h}")
                assert spec["tier"] == "A" and not spec["fcw"] and spec["seed"] == 0
                new = [n for g in spec["groups"] for n in scr.GROUPS[g]]
                names = self.S.feature_names() + scr.nwp_names(k) + new + (["nsens_plan_win"] if spec["cond"] else [])
                js = json.loads((F5 / "models" / f"A_new+{m}_{h}.json").read_text(encoding="utf-8"))
                assert js["names"] == names, (m, h)
                self.models[(h, m)] = (lgb.Booster(model_file=str(F5 / "models" / f"A_new+{m}_{h}.txt")), names, new, spec["cond"])

    def nwp(self, t0, cell, k, ij):
        S, F = self.S, self.S.F
        n = len(t0)
        cols, rain_sum = [], np.zeros(n, np.float32)
        run_ = F["dry_days"][t0, cell].astype(np.float32).copy()
        vmax, rmin, wmax = np.full(n, -np.inf, np.float32), np.full(n, np.inf, np.float32), np.full(n, -np.inf, np.float32)
        smin, ssum, wclim = np.full(n, np.inf, np.float32), np.zeros(n, np.float32), np.ones(n)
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
            wclim *= 1 - scr.clim_ff_at(S, tj, cell)
        cols += [rain_sum, run_, vmax, rmin, wmax, (1 - wclim).astype(np.float32), smin, ssum]
        return np.column_stack(cols).astype(np.float32)

    def predict(self, h, t0_all, cell_all, ij) -> np.ndarray:
        """L2 = mean(U-cond, U-2018) on the rows; X built once (cond = y18 features + nsens), chunks of 200k as in 15"""
        k = K[h]
        bc, names_c, new, _ = self.models[(h, "cond")]
        by, names_y, _, _ = self.models[(h, "y18")]
        assert names_c[:-1] == names_y
        out = np.empty(len(t0_all), np.float64)
        for i in range(0, len(t0_all), 200_000):
            s = slice(i, i + 200_000)
            t0, c = t0_all[s].astype(np.int64), cell_all[s].astype(np.int64)
            blocks = [self.S.make_X(t0, c, np.full(len(t0), k), use_loyo=True), self.nwp(t0, c, k, ij)]
            if new:
                blocks.append(np.column_stack([self.ctx.v4[n][c] if n.startswith("b3s_") else self.ctx.v4[n][t0, c] for n in new]).astype(np.float32))
            blocks.append(np.mean([self.nsens[t0 + j] for j in range(1, k + 1)], axis=0)[:, None])
            X = np.hstack(blocks).astype(np.float32)  # = X_of's float32 buffer
            out[s] = (bc.predict(X) + by.predict(X[:, :-1])) / 2  # saved with num_iteration=best -> all trees of the file
        return out


def check_lgb(L: LgbF5) -> dict:
    """the copy must reproduce the stored F5 post-gap ('eval', injector seed 12, nothing drawn before) predictions"""
    res = {}
    for h in ("24h", "72h"):
        ra = pickle.loads((F5 / f"A_new+cond_{h}.pkl").read_bytes())["parts"]["eval"]
        rb = pickle.loads((F5 / f"A_new+y18_{h}.pkl").read_bytes())["parts"]["eval"]
        p = L.predict(h, ra["t0"], ra["cell"], scr.Injector(L.ctx.pools, scr.INJ_SEED["eval"]))
        ref = (ra["p"].astype(np.float64) + rb["p"]) / 2
        res[h] = float(np.abs(p - ref).max())
        print(f"[check] LightGBM F5 post-gap {h}: max |rebuilt - stored| = {res[h]:.2e} on {len(p):,} rows", flush=True)
        assert res[h] < 1e-5, res
    return res


# ------------------------------------------------------------------------------------------------- nets on the train days
def nets_train(specs: list[str], days_fs: np.ndarray, off: int) -> np.ndarray:
    """mean of the nets' train-period scores [len(days_fs), 3, N] on the given feature-store days"""
    acc = None
    for s in specs:
        r = pickle.loads((V8 / "train_pred" / f"{s.replace(':', '_')}_F5.pkl").read_bytes())
        lut = np.full(int(r["train_t0"].max()) + off + 10, -1, np.int64)
        lut[np.asarray(r["train_t0"], np.int64) + off] = np.arange(len(r["train_t0"]))
        rows = lut[days_fs]
        assert (rows >= 0).all(), s
        P = r["train_p"][rows].astype(np.float32)
        acc = P if acc is None else acc + P
    return acc / len(specs)


def op_metrics(y, p, alert, t0, clean=None) -> dict:
    y = y > 0
    tp, fp = int((alert & y).sum()), int((alert & ~y).sum())
    nd = len(np.unique(t0))
    out = {"pr_auc": round(float(ap(y, p)), 4), "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(int(y.sum()), 1), 4),
           "f1": round(2 * tp / max(2 * tp + fp + int(y.sum()) - tp, 1), 4), "alerts_day": round((tp + fp) / max(nd, 1), 1),
           "pos_day": round(int(y.sum()) / max(nd, 1), 1), "tp": tp, "fp": fp, "pos": int(y.sum()), "days": nd, "rows": int(len(y))}
    if clean is not None:
        out["pr_auc_new"] = round(float(ap(y[clean], p[clean])), 4)
    return out


def packaged(man: dict, h: str, nm: str, pl, pu, pg=None) -> tuple[np.ndarray, np.ndarray]:
    w = man["windows"][h]
    b = w["blend"]
    if nm == "X5s":
        p = sig(b["a_lgb"] * logit(pl) + b["b_unet9"] * logit(pu) + b["g_gnn"] * logit(pg) + b["c"])
    elif nm == "X5f":
        p = sig(b["a_lgb"] * logit(pl) + b["b_nets12"] * logit(nets12(pu, pg)) + b["c"])
    else:
        p = sig(b["a_lgb"] * logit(pl) + b["b_unet"] * logit(pu) + b["c"])
    cal = np.interp(p, w["calibration"]["x"], w["calibration"]["y"])
    return p, cal >= w["threshold_f1_calibrated"]


def train_part(ctx, L: LgbF5 | None, MAN: dict, stride: int, dates) -> dict:
    out = {}
    off = int(dates.get_loc(pd.Timestamp(pickle.loads((V8 / "train_pred" / "gnn_F5.pkl").read_bytes())["dates_start"])))
    S = ctx.S
    for h, k in K.items():
        t_h = time.time()
        Yw, Vw = ctx.labels("A", k)
        a, b = S.date_index(TRAIN_WIN[0]), min(S.date_index(TRAIN_WIN[1]), ctx.nD - 1)
        ts = np.arange(max(a - 1, 0), b - k + 1)
        ts = ts[Vw[ts]]  # = t0_range(train) of script 15
        days = ts[::stride]
        cache = V8 / "train_pred" / f"train_rows_{h}_s{stride}.npz"
        if cache.is_file():
            z = np.load(cache)
            assert (z["days"] == days).all(), cache
            t0, cell, y, pl = z["t0"].astype(np.int64), z["cell"].astype(np.int64), z["y"], z["pl"]
            u9, g3 = z["u9"].astype(np.float64), z["g3"].astype(np.float64)
        else:
            TT, CC = np.meshgrid(days, np.arange(ctx.nC), indexing="ij")
            t0, cell = TT.ravel(), CC.ravel()
            y = Yw[t0, cell].astype(np.int8)
            pl = L.predict(h, t0, cell, scr.Injector(ctx.pools, scr.INJ_SEED["train"]))
            di = np.repeat(np.arange(len(days)), ctx.nC)
            u9f = nets_train(NETS9, days, off)[di, k - 1, cell]
            g3f = nets_train(GNNS, days, off)[di, k - 1, cell]
            np.savez(cache, days=days, t0=t0.astype(np.int32), cell=cell.astype(np.int16), y=y, pl=pl, u9=u9f, g3=g3f)
            u9, g3 = u9f.astype(np.float64), g3f.astype(np.float64)
        clean = ctx.clean[t0, cell]
        R = {"days_used": int(len(days)), "days_in_period": int(len(ts)), "first": str(dates[days[0]].date()), "last": str(dates[days[-1]].date()),
             "metrics": {}, "components_pr_auc": {"L2_lgb": round(float(ap(y > 0, pl)), 4), "U9": round(float(ap(y > 0, u9)), 4),
                                                  "G3": round(float(ap(y > 0, g3)), 4), "N12": round(float(ap(y > 0, nets12(u9, g3))), 4)}}
        P = {}
        for nm in CAND:
            p, al = packaged(MAN[nm], h, nm, pl, u9, g3)
            P[nm] = p
            R["metrics"][nm] = op_metrics(y, p, al, t0, clean)
        # by year (in-sample everywhere for L2-cond and the nets)
        yrs = dates[t0].year
        R["by_year_pr_auc"] = {str(yy): {nm: round(float(ap(y[yrs == yy] > 0, P[nm][yrs == yy])), 4) for nm in CAND} for yy in np.unique(yrs)}
        out[h] = R
        print(f"[train] {h}: {len(days)} of {len(ts)} days, {len(y):,} rows, pos {int(y.sum()):,} ({time.time() - t_h:.0f}s) | "
              + " | ".join(f"{nm} PR {R['metrics'][nm]['pr_auc']} P {R['metrics'][nm]['precision']} R {R['metrics'][nm]['recall']} "
                           f"{R['metrics'][nm]['alerts_day']}/day" for nm in CAND) + f" | comp {R['components_pr_auc']}", flush=True)
    return out


def f5_parts(MAN: dict, ctx) -> dict:
    out = {}
    for h in K:
        B = {nm: pickle.loads((F5 / f"A_new+{BLENDF[nm]}_{h}.pkl").read_bytes())["parts"] for nm in CAND}
        out[h] = {}
        for part, nm_p in (("tune", "tune_2026-01..07"), ("eval", "post_gap_2026-10-23..12-10")):
            x5 = B["X5s"]
            for nm in CAND:
                assert (x5[part]["t0"] == B[nm][part]["t0"]).all() and (x5[part]["cell"] == B[nm][part]["cell"]).all()
            t0, cell, y = x5[part]["t0"].astype(np.int64), x5[part]["cell"].astype(np.int64), x5[part]["y"]
            clean = ctx.clean[t0, cell]
            out[h][nm_p] = {}
            for nm in CAND:
                d = B[nm][part]
                w = MAN[nm]["windows"][h]
                al = np.interp(d["p"].astype(np.float64), w["calibration"]["x"], w["calibration"]["y"]) >= w["threshold_f1_calibrated"]
                out[h][nm_p][nm] = op_metrics(y, d["p"].astype(np.float64), al, t0, clean)
        print(f"[F5] {h}: " + " | ".join(f"{p} " + " ".join(f"{nm} PR {v[nm]['pr_auc']} P {v[nm]['precision']} R {v[nm]['recall']}" for nm in CAND)
                                          for p, v in out[h].items()), flush=True)
    return out


# ------------------------------------------------------------------------------------------------------ Test (fold T) etc.
def g3_mean(fold: str, ref: dict, k: int, dates) -> dict:
    rs = [pickle.loads((V8 / f"{s.replace(':', '_')}_{fold}.pkl").read_bytes()) for s in GNNS]
    return {p: np.mean([ev38.unet_on_rows(r, ref, k, dates)[p] for r in rs], axis=0) for p in ("tune", "eval")}


def fold_rows(fold: str, h: str, k: int, ctx, dates, W) -> dict:
    """E9 and X5s on script 40's rows of one fold (tune + eval), tier-A alerts from isotonic + F1 threshold on tune"""
    D = ev40.LGB[fold]
    ra, rb = ev40.parts(D / f"A_new+cond_{h}.pkl"), ev40.parts(D / f"A_new+y18_{h}.pkl")
    ref = {p: {"t0": ra[p]["t0"].astype(np.int64), "cell": ra[p]["cell"].astype(np.int64)} for p in ("tune", "eval")}
    y_tu = W[ref["tune"]["t0"], ref["tune"]["cell"]].astype(np.int8)
    S, wts = {}, {}
    if fold == "T":
        l2 = {p: (ra[p]["p"].astype(np.float64) + rb[p]["p"]) / 2 for p in ("tune", "eval")}
        u9 = ev40.unet_mean(NETS9, "T", ref, k, dates)
        g3 = g3_mean("T", ref, k, dates)
        S["E9"], wts["E9"] = ev38.blend([l2, u9], y_tu)
        S["X5s"], wts["X5s"] = ev38.blend([l2, u9, g3], y_tu)
        S["X5f"], wts["X5f"] = ev38.blend([l2, {p: nets12(u9[p], g3[p]) for p in ("tune", "eval")}], y_tu)
    else:
        for nm in CAND:
            b = ev40.parts(D / f"A_new+{BLENDF[nm]}_{h}.pkl")
            S[nm] = {p: ev40.on_rows(b[p], ref[p], ctx.nD, ctx.nC) for p in ("tune", "eval")}
    v3 = ev40.parts(G / "runs_v3" / f"WBNnR_{ev40.V3[fold]}_{h}.pkl")  # only to keep script 40's rows
    v3r = {p: ev40.on_rows(v3[p], ref[p], ctx.nD, ctx.nC) for p in ("tune", "eval")}
    ok = np.isfinite(v3r["eval"]) & np.all([np.isfinite(S[nm]["eval"]) for nm in CAND], axis=0)
    okt = np.isfinite(v3r["tune"]) & np.all([np.isfinite(S[nm]["tune"]) for nm in CAND], axis=0)
    t0, cell = ref["eval"]["t0"][ok], ref["eval"]["cell"][ok]
    out = {"t0": t0, "cell": cell, "y": W[t0, cell].astype(np.int8), "clean": ctx.clean[t0, cell], "weights": wts, "p": {}, "alert": {},
           "rows_dropped": int((~ok).sum()), "tune_rows_dropped": int((~okt).sum()), "tune": {}}
    for nm in CAND:
        ptu, pev = S[nm]["tune"][okt], S[nm]["eval"][ok]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(ptu, y_tu[okt])
        th = ev40.best_f1_threshold(y_tu[okt], iso.predict(ptu))
        out["p"][nm], out["alert"][nm] = pev, iso.predict(pev) >= th
        out["tune"][nm] = op_metrics(y_tu[okt], ptu, iso.predict(ptu) >= th, ref["tune"]["t0"][okt], ctx.clean[ref["tune"]["t0"][okt], ref["tune"]["cell"][okt]])
    return out


def test_part(ctx, dates) -> dict:
    ylu = np.load(ev40.LAB / "y_lu.npy")
    ref40 = json.loads((G / "g010_test_2025_26_eval.json").read_text(encoding="utf-8"))["windows"]
    yr = {"2025": ("2025-01-01", "2025-12-31"), "2026": ("2026-01-01", "2026-12-10"), "2025-26": ("2025-01-01", "2026-12-10")}
    out = {}
    for h, k in K.items():
        t_h = time.time()
        W = np.zeros_like(ylu)
        for j in range(1, k + 1):
            W[:-j] = np.maximum(W[:-j], ylu[j:])
        F = {f: fold_rows(f, h, k, ctx, dates, W) for f in ("A", "B", "T")}
        dT = F["T"]
        R = {"weights_T": dT["weights"], "tune_2024": dT["tune"], "rows_dropped_T": [dT["rows_dropped"], dT["tune_rows_dropped"]], "periods": {}}
        dd = dates[dT["t0"]]
        for nm_p, (a, b) in yr.items():
            m = (dd >= pd.Timestamp(a)) & (dd <= pd.Timestamp(b))
            R["periods"][nm_p] = {"metrics": {nm: op_metrics(dT["y"][m], dT["p"][nm][m], dT["alert"][nm][m], dT["t0"][m], dT["clean"][m]) for nm in CAND},
                                  "boot": ev40.boot(dT, m, PAIRS)}
        full = {q: np.concatenate([F[f][q] for f in F]) for q in ("t0", "cell", "y", "clean")}
        full["p"] = {nm: np.concatenate([F[f]["p"][nm] for f in F]) for nm in CAND}
        full["alert"] = {nm: np.concatenate([F[f]["alert"][nm] for f in F]) for nm in CAND}
        m = np.ones(len(full["t0"]), bool)
        R["periods"]["full_2023-2026"] = {"metrics": {nm: op_metrics(full["y"], full["p"][nm], full["alert"][nm], full["t0"], full["clean"]) for nm in CAND},
                                          "boot": ev40.boot(full, m, PAIRS)}
        # cross-check: E9 here = E9 of script 40 (same rows, same recipe)
        R["cross_check_E9_vs_40"] = {p: {q: [R["periods"][p]["metrics"]["E9"][q], ref40[h]["periods"][p]["metrics"]["E9"][q]]
                                         for q in ("pr_auc", "precision", "recall", "alerts_day")} for p in ("2025", "2026", "2025-26", "full_2023-2026")}
        out[h] = R
        for nm_p, v in R["periods"].items():
            print(f"[test] {h} {nm_p:15s} " + " | ".join(f"{nm} PR {v['metrics'][nm]['pr_auc']} P {v['metrics'][nm]['precision']} "
                                                         f"R {v['metrics'][nm]['recall']} {v['metrics'][nm]['alerts_day']}/day" for nm in CAND)
                  + f" | {v['boot']}", flush=True)
        print(f"[test] {h}: T weights {dT['weights']}; E9 vs script 40 {R['cross_check_E9_vs_40']['2025-26']} ({time.time() - t_h:.0f}s)", flush=True)
    return out


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--stride", type=int, default=3, help="train period: every n-th day (all cells)")
    ap_.add_argument("--only", default="check,train,f5,test")
    ap_.add_argument("--out", default="g010_x5s_train_test_eval.json")
    a = ap_.parse_args()
    t_all = time.time()
    ctx = scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    print(f"[ctx] loaded ({time.time() - t_all:.0f}s)", flush=True)
    MAN = {nm: json.loads((G / f"models_{nm.lower()}" / "manifest.json").read_text(encoding="utf-8")) for nm in CAND}
    outp = G / a.out
    res = json.loads(outp.read_text(encoding="utf-8")) if outp.is_file() else {}
    res["note"] = __doc__.split("\n")[0]
    todo = a.only.split(",")
    L = LgbF5(ctx) if ("check" in todo or "train" in todo) else None
    if "check" in todo:
        res["check_lgb_rebuild_max_abs"] = check_lgb(L)
    if "train" in todo:
        res["train_F5_in_sample"] = {"stride_days": a.stride, "period": TRAIN_WIN, "windows": train_part(ctx, L, MAN, a.stride, dates)}
        outp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if "f5" in todo:
        res["F5_tune_postgap"] = f5_parts(MAN, ctx)
        outp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if "test" in todo:
        res["test_fold_T"] = test_part(ctx, dates)
    outp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> {outp.name} ({time.time() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
