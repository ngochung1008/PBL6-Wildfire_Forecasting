"""Grid 0.1° v8 X0 — evaluation contract (local CPU, $0). Folds A (eval 2023) and B (eval 2024) only; Test is not touched.

Ideas from WILDFIRE-FM (arXiv 2605.18911: the matching rule and the selection metric change conclusions) and
WildfireSpreadBench (2609.22191: precision / recall at the validation threshold + predicted/observed area ratio), plus
calibration. Nothing is retrained: every score comes from the stored runs.
Candidates per fold x window (same rows as scripts 38/40: all cells x eval days):
  v3, v5, v5U, E9   the recipes of script 40
  zoo specs         every U-Net run of the v7 zoo (runs_v7/*_<fold>.pkl) blended with its LightGBM pair (script 38 recipe),
                    seed ensembles '<spec>x3' and 'unetx3+m1sx3'
Matching rules (truth W_k = LU fire in t0+1..t0+k):
  exact  AP(W_k); tier A (tune isotonic + F1 threshold) precision / recall / F1
  tol3   truth dilated to the 3x3 block; F1 with precision = alerts with a fire in their 3x3 and recall = fires with an
         alert in their 3x3
  late1  truth W_{k+1} (a fire one day after the window counts); F1 with precision vs W_{k+1} and recall = fire caught
         by the cell's alert of the same day or of the day before (the mirror of the precision rule)
  union  tol3 and late1 together
Other metrics: new-fire PR (clean rows), zones40 (40 NMS zones on clean cells), area ratio = alerts / observed fire
cell-days at tier A (= recall / precision; by target month and region for the 4 main models), calibration of the
tier-A probability (isotonic fitted on the tune year): ECE (20 equal-count bins), Brier, Brier skill vs the tune base
rate, log loss, mean p / observed rate; reliability table for the 4 main models.
Selection regret: per metric, the candidate it would pick vs the one AP picks; Kendall tau between metric rankings; and
whether the U-Net tune AP (the P1 gate) ranks single nets like their eval PR.
Paired day bootstrap (200) of E9 - v5U and E9 - v3 under each matching rule.
Output: data/05_multimodal_fusion/g010/g010_eval_contract_<fold>.json
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/47_g010_eval_contract.py --fold B
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

os.environ.setdefault("G010_LABEL", "lu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.regions import REGION_NAMES  # noqa: E402


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ev40 = _mod("ev40", "40_g010_test_2025_26_eval.py")
ev38 = ev40.ev38
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
K = {"24h": 1, "48h": 2, "72h": 3}
MAIN = ["v3", "v5", "v5U", "E9"]
RULES = ["exact", "tol3", "late1", "union"]
UP = ["pr_exact", "pr_tol3", "pr_late1", "pr_union", "pr_new7", "f1_exact", "f1_tol3", "f1_late1", "f1_union", "zones40", "bss"]
DOWN = ["ece", "brier", "logloss"]
REL_EDGES = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001]
REPS = 200
T0 = time.time()


def log(m):
    print(f"[x0 {time.time() - T0:6.0f}s] {m}", flush=True)


def r4(x):
    return round(float(x), 4)


def f1(p, r):
    return 2 * p * r / max(p + r, 1e-9)


def main_models(fold: str, h: str, ctx) -> tuple[dict, dict]:
    """tune + eval scores of v3 / v5 / v5U / E9 on the LightGBM reference rows (script 40 recipes)"""
    ra, rb = ev40.parts(ev40.LGB[fold] / f"A_new+cond_{h}.pkl"), ev40.parts(ev40.LGB[fold] / f"A_new+y18_{h}.pkl")
    ref = {p: {"t0": ra[p]["t0"].astype(np.int64), "cell": ra[p]["cell"].astype(np.int64)} for p in ("tune", "eval")}
    for p in ("tune", "eval"):
        assert (rb[p]["t0"] == ra[p]["t0"]).all() and (rb[p]["cell"] == ra[p]["cell"]).all()
    nD, nC = ctx.nD, ctx.nC
    S = {"v5": {p: (ra[p]["p"].astype(np.float64) + rb[p]["p"]) / 2 for p in ("tune", "eval")}}
    v3 = ev40.parts(G / "runs_v3" / f"WBNnR_{ev40.V3[fold]}_{h}.pkl")
    S["v3"] = {p: ev40.on_rows(v3[p], ref[p], nD, nC) for p in ("tune", "eval")}
    for nm, f in (("v5U", "blendU"), ("E9", "blendE9")):
        b = ev40.parts(ev40.LGB[fold] / f"A_new+{f}_{h}.pkl")
        S[nm] = {p: ev40.on_rows(b[p], ref[p], nD, nC) for p in ("tune", "eval")}
    return ref, {nm: S[nm] for nm in MAIN}


def zoo_models(fold: str, h: str, k: int, ref: dict, dates, y_tu) -> tuple[dict, dict]:
    """every v7 zoo run (and its seed ensembles) blended with its LightGBM pair; also returns the U-Net tune AP"""
    zoo = {}
    for f in sorted(ev38.ZOO.glob(f"*_{fold}.pkl")):
        if "_smoke" not in f.name:
            r = pickle.loads(f.read_bytes())
            zoo[r["spec"]] = r
    groups: dict = {}
    for spec in zoo:
        groups.setdefault(re.sub(r":s\d+$", "", spec), []).append(spec)
    for base, specs in groups.items():
        if len(specs) >= 3:
            rs = [zoo[x] for x in sorted(specs)]
            e = dict(rs[0], spec=f"{base}x3", best_tune_ap_mean=float(np.mean([r["best_tune_ap_mean"] for r in rs])))
            for p in ("tune", "eval"):
                e[f"{p}_p"] = np.mean([r[f"{p}_p"].astype(np.float32) for r in rs], axis=0)
            zoo[f"{base}x3"] = e
    if "unetx3" in zoo and "m1sx3" in zoo:
        a, b = zoo["unetx3"], zoo["m1sx3"]
        zoo["unetx3+m1sx3"] = dict(a, spec="unetx3+m1sx3", best_tune_ap_mean=(a["best_tune_ap_mean"] + b["best_tune_ap_mean"]) / 2,
                                   **{f"{p}_p": (a[f"{p}_p"] + b[f"{p}_p"]) / 2 for p in ("tune", "eval")})
    L2: dict = {}
    for tg in sorted({f"fs{r['opts']['fs']}" for r in zoo.values()}):
        v = ev38.l2_pair(fold, tg, h, ref)
        if v is not None:
            L2[tg] = v
    C, tune_ap = {}, {}
    for spec, r in zoo.items():
        tg = f"fs{r['opts']['fs']}"
        if tg not in L2:
            continue
        pu = ev38.unet_on_rows(r, ref, k, dates)
        C[spec], _ = ev38.blend([L2[tg], pu], y_tu)
        tune_ap[spec] = float(r["best_tune_ap_mean"])
    return C, tune_ap


def calib(q: np.ndarray, y: np.ndarray, base_tu: float, raw: np.ndarray) -> dict:
    o = np.argsort(q, kind="stable")
    ece = sum(len(b) / len(q) * abs(q[b].mean() - y[b].mean()) for b in np.array_split(o, 20))
    o2 = np.argsort(raw, kind="stable")
    ece_raw = sum(len(b) / len(raw) * abs(raw[b].mean() - y[b].mean()) for b in np.array_split(o2, 20))
    bs = float(np.mean((q - y) ** 2))
    bs_ref = float(np.mean((base_tu - y) ** 2))
    qc = np.clip(q, 1e-6, 1 - 1e-6)
    return {"ece": ece, "ece_raw": ece_raw, "brier": bs, "bss": 1 - bs / bs_ref,
            "logloss": float(-np.mean(y * np.log(qc) + (1 - y) * np.log(1 - qc))),
            "mean_p": float(q.mean()), "obs_rate": float(y.mean()), "mean_p_raw": float(raw.mean())}


def reliability(q, y) -> list:
    out = []
    for a, b in zip(REL_EDGES[:-1], REL_EDGES[1:]):
        m = (q >= a) & (q < b)
        if m.any():
            out.append({"bin": f"{a:g}-{min(b, 1):g}", "n": int(m.sum()), "mean_p": r4(q[m].mean()), "obs_rate": r4(y[m].mean())})
    return out


def score_window(fold: str, h: str, ctx, dates) -> dict:
    k = K[h]
    nC = ctx.nC
    ref, S = main_models(fold, h, ctx)
    Wk, _ = ctx.labels("A", k)
    Wk1, _ = ctx.labels("A", k + 1)
    y_tu_all = Wk[ref["tune"]["t0"], ref["tune"]["cell"]].astype(np.int8)
    C, tune_ap = zoo_models(fold, h, k, ref, dates, y_tu_all)
    cands = {**S, **C}
    ok = np.ones(len(ref["eval"]["t0"]), bool)
    okt = np.ones(len(ref["tune"]["t0"]), bool)
    for c in cands.values():
        ok &= np.isfinite(c["eval"])
        okt &= np.isfinite(c["tune"])
    t0, cell = ref["eval"]["t0"][ok], ref["eval"]["cell"][ok]
    y_tu = y_tu_all[okt]
    days, day = np.unique(t0, return_inverse=True)
    nd = len(days)
    # truth rasters on the eval days
    Wd = Wk[days] > 0
    Wl = Wk1[days] > 0
    W3 = np.stack([ctx.R.dilate(Wd[i], 1) for i in range(nd)])
    Wl3 = np.stack([ctx.R.dilate(Wl[i], 1) for i in range(nd)])
    truth = {"exact": Wd[day, cell], "tol3": W3[day, cell], "late1": Wl[day, cell], "union": Wl3[day, cell]}
    y = truth["exact"]
    cl7 = ctx.clean[t0, cell]
    pos_i = {int(d): i for i, d in enumerate(days)}
    prev = np.array([pos_i.get(int(d) - 1, -1) for d in days])
    evs = ev38.scr.events_by_day(ctx, k, days)
    month = dates[np.minimum(t0 + 1, len(dates) - 1)].month.to_numpy()
    region = np.asarray(ctx.S.region)[cell]
    log(f"{fold} {h}: {len(cands)} candidates, {nd} eval days, rows {len(t0):,}, base rates "
        f"{ {r: r4(truth[r].mean()) for r in RULES} }")
    M, extra, srt = {}, {}, {}
    for nm, c in cands.items():
        ptu, pe = c["tune"][okt], c["eval"][ok]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(ptu, y_tu)
        th = best_f1_threshold(y_tu, iso.predict(ptu))
        q = iso.predict(pe)
        al = q >= th
        A = np.zeros((nd, nC), bool)
        A[day[al], cell[al]] = True
        Ap = np.zeros_like(A)
        Ap[prev >= 0] = A[prev[prev >= 0]]
        A3 = np.stack([ctx.R.dilate(A[i], 1) for i in range(nd)])
        Ap3 = np.zeros_like(A3)
        Ap3[prev >= 0] = A3[prev[prev >= 0]]
        caught = {"exact": A, "tol3": A3, "late1": A | Ap, "union": A3 | Ap3}
        m = {"pr_" + r: float(ap(truth[r], pe)) for r in RULES}
        m["pr_new7"] = float(ap(y[cl7], pe[cl7]))
        npos, nal = int(y.sum()), int(al.sum())
        for r in RULES:
            P = float(truth[r][al].mean()) if nal else 0.0
            R = float(caught[r][day, cell][y].mean())
            m[f"precision_{r}"], m[f"recall_{r}"], m[f"f1_{r}"] = P, R, f1(P, R)
        m["alerts_day"] = nal / nd
        m["area_ratio"] = nal / max(npos, 1)
        m.update(calib(q, y.astype(np.float64), float(y_tu.mean()), pe))
        zn = ev38.zones_per_day(ctx, evs, t0, cell, pe, days)
        m["zones40"] = float(zn[1].sum() / max(zn[0].sum(), 1))
        M[nm] = {kk: (r4(v) if isinstance(v, float) else v) for kk, v in m.items()}
        if nm in MAIN:
            mo = pd.DataFrame({"m": month, "a": al, "y": y}).groupby("m").agg(alerts=("a", "sum"), fires=("y", "sum"))
            rg = pd.DataFrame({"r": region, "a": al, "y": y}).groupby("r").agg(alerts=("a", "sum"), fires=("y", "sum"))
            extra[nm] = {"area_ratio_by_month": {int(i): r4(v.alerts / max(v.fires, 1)) for i, v in mo.iterrows()},
                         "area_ratio_by_region": {REGION_NAMES[int(i)]: r4(v.alerts / max(v.fires, 1)) for i, v in rg.iterrows()},
                         "fires_by_region": {REGION_NAMES[int(i)]: int(v.fires) for i, v in rg.iterrows()},
                         "reliability": reliability(q, y), "threshold_cal": r4(th)}
            srt[nm] = {r: ev38.Sorted(pe, truth[r].astype(np.int8), day) for r in RULES}
            srt[nm]["new7"] = ev38.Sorted(pe, y.astype(np.int8), day, cl7)
    log(f"{fold} {h}: point metrics done")
    # ---------------- paired day bootstrap: E9 - v5U and E9 - v3 under each matching rule
    rng = np.random.default_rng(7)
    Wb = np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(np.float64) for _ in range(REPS)])
    boot = {}
    for a_, b_ in (("E9", "v5U"), ("E9", "v3")):
        boot[f"{a_}-{b_}"] = {}
        for r in RULES + ["new7"]:
            d = np.array([srt[a_][r].ap(w) - srt[b_][r].ap(w) for w in Wb])
            pt = M[a_][f"pr_{r}"] - M[b_][f"pr_{r}"]
            boot[f"{a_}-{b_}"][r] = {"point": r4(pt), "lo": r4(np.percentile(d, 2.5)), "hi": r4(np.percentile(d, 97.5))}
    # ---------------- selection regret (candidates that blend a U-Net, i.e. the set models are chosen from)
    sel = [nm for nm in M if nm not in ("v3", "v5")]
    vals = {mt: np.array([M[nm][mt] for nm in sel], np.float64) for mt in UP + DOWN}
    pick_ap = sel[int(np.argmax(vals["pr_exact"]))]
    regret = {}
    for mt in UP + DOWN:
        v = vals[mt] if mt in UP else -vals[mt]
        best = sel[int(np.argmax(v))]
        tau = kendalltau(vals["pr_exact"], v).statistic
        top3 = [sel[i] for i in np.argsort(-v)[:3]]
        regret[mt] = {"best": best, "value_best": M[best][mt], "value_of_ap_pick": M[pick_ap][mt],
                      "regret": r4(abs(M[best][mt] - M[pick_ap][mt])), "kendall_tau_vs_pr_exact": r4(tau), "top3": top3}
    singles = [nm for nm in tune_ap if not nm.endswith("x3") and "+" not in nm]
    tau_tune = kendalltau([tune_ap[s] for s in singles], [M[s]["pr_exact"] for s in singles]).statistic if len(singles) > 3 else None
    tau_tune_new = kendalltau([tune_ap[s] for s in singles], [M[s]["pr_new7"] for s in singles]).statistic if len(singles) > 3 else None
    log(f"{fold} {h}: AP pick {pick_ap}; tune-AP vs eval PR tau {tau_tune}")
    return {"eval_days": nd, "rows": int(len(t0)), "base_rate": {r: r4(truth[r].mean()) for r in RULES},
            "metrics": M, "main_detail": extra, "boot": boot,
            "selection": {"candidates": sel, "pick_by_pr_exact": pick_ap, "regret": regret,
                          "unet_tune_ap": {s: r4(tune_ap[s]) for s in tune_ap},
                          "kendall_tune_ap_vs_eval_pr_single_nets": None if tau_tune is None else r4(tau_tune),
                          "kendall_tune_ap_vs_eval_pr_new_single_nets": None if tau_tune_new is None else r4(tau_tune_new),
                          "n_single_nets": len(singles)}}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--fold", default="B")
    a.add_argument("--windows", default="24h,48h,72h")
    args = a.parse_args()
    assert args.fold in ("A", "B"), "development folds only (Test is not scored here)"
    ctx = ev40.scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    out = G / f"g010_eval_contract_{args.fold}.json"
    res = {"note": __doc__.split("\n")[0], "fold": args.fold, "windows": {}}
    for h in args.windows.split(","):
        R = score_window(args.fold, h, ctx, dates)
        res["windows"][h] = R
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        M = R["metrics"]
        print(f"  {'candidate':<16}" + "".join(f"{c:>9}" for c in ("PR", "PRtol3", "PRlate1", "PRunion", "PRnew", "F1", "F1tol3",
                                                                    "F1union", "zones40", "area", "ECE", "BSS")), flush=True)
        for nm in MAIN + sorted(n for n in M if n not in MAIN):
            m = M[nm]
            print(f"  {nm:<16}" + "".join(f"{m[c]:>9.4f}" for c in ("pr_exact", "pr_tol3", "pr_late1", "pr_union", "pr_new7", "f1_exact",
                                                                   "f1_tol3", "f1_union", "zones40", "area_ratio", "ece", "bss")), flush=True)
        print(f"  boot {json.dumps(R['boot'])}", flush=True)
    log(f"-> {out}")


if __name__ == "__main__":
    main()
