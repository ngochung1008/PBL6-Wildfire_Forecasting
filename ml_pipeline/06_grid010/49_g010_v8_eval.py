"""Grid 0.1° v8 — evaluation of the X1..X4 / 1b nets (48_g010_v8_zoo_modal.py) and of the X5 mixed ensemble. Local CPU.

Every candidate is scored on the rows of the LightGBM reference (A_new+cond, as in 40 / 47) of a development fold (A or B).
U-Net families (mean probability of the seeds that exist):
    E9 families (runs_v7)  unet, unet:tol, m1s           (3 seeds each = E9's U9)
    v8 families (runs_v8)  m2c, m2c:L60, gnn, wcab, unet:nowind, mt, ...  (1 seed in P1, 3 seeds in P2)
Candidates per window:
    v5U, E9                    stored blends (A_new+blendU / A_new+blendE9)
    E9r                        E9 rebuilt here (L2 + mean of the 9 nets) -> must equal E9
    u1s1                       L2 + unet seed 1 (the single-seed baseline of a P1 net)
    L2+<f>                     L2 + family f alone (the v5U recipe with f in place of u1)
    E9+<f>                     L2 + mean(unetx3, unet:tolx3, m1sx3, f)       family-equal (P1 gate: >= +0.001 vs E9)
    X5f / X5n                  E9 + every family in --x5: family-equal / net-equal mean, then the logit blend with L2
    X5s                        stacked: L2, U9 and each --x5 family as separate logit columns of the tune-year logistic blend
Metrics: PR-AUC (exact), PR-AUC tol3 (3x3-dilated truth), PR new7 (clean rows), zones40, tier A (tune isotonic + F1 threshold)
alerts/day, precision, recall, area ratio; U-Net alone PR; paired day bootstrap (200 reps, rng 7) vs E9 and vs u1s1.
--summary: the v7 P2 acceptance rule on the X5 / E9+<f> candidates over folds A and B (needs both jsons).
Run:  env/Scripts/python.exe ml_pipeline/06_grid010/49_g010_v8_eval.py --fold B --new m2c,gnn,... [--x5 m2c,gnn]
Output: data/05_multimodal_fusion/g010/g010_v8_eval_<fold>.json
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
from sklearn.isotonic import IsotonicRegression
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
ev38 = ev40.ev38
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
V7, V8 = G / "runs_v7", G / "runs_v8"
K = {"24h": 1, "48h": 2, "72h": 3}
E9F = ["unet", "unet:tol", "m1s"]
REPS = 200
T0 = time.time()


def log(m):
    print(f"[v8eval {time.time() - T0:6.0f}s] {m}", flush=True)


def r4(x):
    return round(float(x), 4)


def load_runs(d: Path, fold: str) -> dict:
    out = {}
    for f in sorted(d.glob(f"*_{fold}.pkl")):
        if "_smoke" not in f.name:
            r = pickle.loads(f.read_bytes())
            out[r["spec"]] = r
    return out


def families(runs: dict) -> dict:
    g: dict = {}
    for s in runs:
        g.setdefault(re.sub(r":s\d+$", "", s), []).append(s)
    return {b: sorted(v) for b, v in g.items()}


def fam_mean(runs: dict, specs: list, ref, k, dates) -> dict:
    ps = [ev38.unet_on_rows(runs[s], ref, k, dates) for s in specs]
    return {p: np.mean([x[p] for x in ps], axis=0) for p in ("tune", "eval")}


def score(c, y_tu, y, ytol, cl7, ctx, evs, t0, cell, days, day) -> dict:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(c["tune"], y_tu)
    th = best_f1_threshold(y_tu, iso.predict(c["tune"]))
    al = iso.predict(c["eval"]) >= th
    tp, fp = int((al & (y == 1)).sum()), int((al & (y == 0)).sum())
    zn = ev38.zones_per_day(ctx, evs, t0, cell, c["eval"], days)
    return {"pr_all": float(ap(y, c["eval"])), "pr_tol3": float(ap(ytol, c["eval"])), "pr_new7": float(ap(y[cl7], c["eval"][cl7])),
            "zones40": float(zn[1].sum() / max(zn[0].sum(), 1)), "alerts_day": round(al.sum() / len(days), 1),
            "precision": r4(tp / max(tp + fp, 1)), "recall": r4(tp / max(int(y.sum()), 1)), "area_ratio": r4((tp + fp) / max(int(y.sum()), 1)),
            "_zn": zn}


def window(fold: str, h: str, ctx, dates, new: list, x5: list) -> dict:
    k = K[h]
    Yw, _ = ctx.labels("A", k)
    W = Yw > 0
    ra, rb = ev40.parts(ev40.LGB[fold] / f"A_new+cond_{h}.pkl"), ev40.parts(ev40.LGB[fold] / f"A_new+y18_{h}.pkl")
    ref = {p: {"t0": ra[p]["t0"].astype(np.int64), "cell": ra[p]["cell"].astype(np.int64)} for p in ("tune", "eval")}
    L2 = {p: (ra[p]["p"].astype(np.float64) + rb[p]["p"].astype(np.float64)) / 2 for p in ("tune", "eval")}
    y_tu = W[ref["tune"]["t0"], ref["tune"]["cell"]].astype(np.int8)
    r7, r8 = load_runs(V7, fold), load_runs(V8, fold)
    f7, f8 = families(r7), families(r8)
    U = {f: fam_mean(r7, f7[f], ref, k, dates) for f in E9F}
    assert all(len(f7[f]) == 3 for f in E9F)
    U8 = {f: fam_mean(r8, f8[f], ref, k, dates) for f in new if f in f8}
    C, wts, alone = {}, {}, {}
    for nm, f in (("v5U", "blendU"), ("E9", "blendE9")):
        b = ev40.parts(ev40.LGB[fold] / f"A_new+{f}_{h}.pkl")
        C[nm] = {p: ev40.on_rows(b[p], ref[p], ctx.nD, ctx.nC) for p in ("tune", "eval")}
    u9 = {p: np.mean([U[f][p] for f in E9F], axis=0) for p in ("tune", "eval")}
    C["E9r"], wts["E9r"] = ev40.blend(L2, u9, y_tu)
    u1 = fam_mean(r7, ["unet"], ref, k, dates)
    C["u1s1"], wts["u1s1"] = ev40.blend(L2, u1, y_tu)
    for f, u in U8.items():
        C[f"L2+{f}"], wts[f"L2+{f}"] = ev40.blend(L2, u, y_tu)
        uf = {p: np.mean([U[g][p] for g in E9F] + [u[p]], axis=0) for p in ("tune", "eval")}
        C[f"E9+{f}"], wts[f"E9+{f}"] = ev40.blend(L2, uf, y_tu)
    x5 = [f for f in x5 if f in U8]
    if x5:
        fam = [U[g] for g in E9F] + [U8[f] for f in x5]
        C["X5f"], wts["X5f"] = ev40.blend(L2, {p: np.mean([u[p] for u in fam], axis=0) for p in ("tune", "eval")}, y_tu)
        nets = [ev38.unet_on_rows(r7[s], ref, k, dates) for g in E9F for s in f7[g]] + \
               [ev38.unet_on_rows(r8[s], ref, k, dates) for f in x5 for s in f8[f]]
        C["X5n"], wts["X5n"] = ev40.blend(L2, {p: np.mean([u[p] for u in nets], axis=0) for p in ("tune", "eval")}, y_tu)
        # stacked: U9 and every new family as separate logit columns (weights chosen on the tune year)
        C["X5s"], wts["X5s"] = ev38.blend([L2, u9] + [U8[f] for f in x5], y_tu)
    ok = np.ones(len(ref["eval"]["t0"]), bool)
    okt = np.ones(len(ref["tune"]["t0"]), bool)
    for c in C.values():
        ok &= np.isfinite(c["eval"])
        okt &= np.isfinite(c["tune"])
    C = {nm: {"tune": c["tune"][okt], "eval": c["eval"][ok]} for nm, c in C.items()}
    y_tu = y_tu[okt]
    t0, cell = ref["eval"]["t0"][ok], ref["eval"]["cell"][ok]
    y = W[t0, cell].astype(np.int8)
    days, day = np.unique(t0, return_inverse=True)
    nd = len(days)
    W3 = np.stack([ctx.R.dilate(W[d], 1) for d in days])
    ytol = W3[day, cell].astype(np.int8)
    cl7 = ctx.clean[t0, cell]
    evs = ev38.scr.events_by_day(ctx, k, days)
    for f, u in {**{"u1s1": u1}, **U8}.items():
        pe = u["eval"][ok]
        alone[f] = {"pr_all": r4(ap(y, pe)), "pr_new7": r4(ap(y[cl7], pe[cl7]))}
    for f in U8:
        rs = [r8[s] for s in f8[f]]
        alone[f].update({"seeds": f8[f], "tune_ap": r4(np.mean([r["best_tune_ap_mean"] for r in rs])),
                         "epochs": [len(r["history"]) for r in rs], "s_per_epoch": r4(np.mean([np.mean([e["s"] for e in r["history"]]) for r in rs])),
                         "params_M": round(rs[0]["params"] / 1e6, 2), "elapsed_s": [r["elapsed_s"] for r in rs]})
        if "wcab" in rs[0]:
            alone[f]["wcab_learned"] = [r["wcab"] for r in rs]
    alone["u1s1"].update({"tune_ap": r4(r7["unet"]["best_tune_ap_mean"]), "s_per_epoch": r4(np.mean([e.get("s", np.nan) for e in r7["unet"]["history"]]))})
    log(f"{fold} {h}: {len(C)} candidates, {nd} days, rows {len(t0):,} (dropped {int((~ok).sum())} eval / {int((~okt).sum())} tune)")
    M = {nm: score(c, y_tu, y, ytol, cl7, ctx, evs, t0, cell, days, day) for nm, c in C.items()}
    # paired day bootstrap (same draws for every candidate)
    rng = np.random.default_rng(7)
    Wb = np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(np.float64) for _ in range(REPS)])
    stat = {}
    for nm, c in C.items():
        s0, s1 = ev38.Sorted(c["eval"], y, day), ev38.Sorted(c["eval"], y, day, cl7)
        n_, h_ = M[nm]["_zn"]
        stat[nm] = np.column_stack([[s0.ap(w) for w in Wb], [s1.ap(w) for w in Wb], (Wb @ h_) / np.maximum(Wb @ n_, 1)])
    keys = ["d_pr_all", "d_pr_new7", "d_zones40"]
    pts = lambda a, b: [M[a]["pr_all"] - M[b]["pr_all"], M[a]["pr_new7"] - M[b]["pr_new7"], M[a]["zones40"] - M[b]["zones40"]]  # noqa: E731
    vs = {}
    for refn, sel in (("E9", [n for n in C if n not in ("E9", "v5U", "u1s1")]),
                      ("u1s1", [n for n in C if n.startswith("L2+")]), ("v5U", ["E9", "E9r"])):
        vs[refn] = {}
        for nm in sel:
            d = stat[nm] - stat[refn]
            p_ = pts(nm, refn)
            vs[refn][nm] = {kk: {"point": r4(p_[i]), "lo": r4(np.percentile(d[:, i], 2.5)), "hi": r4(np.percentile(d[:, i], 97.5))} for i, kk in enumerate(keys)}
    for m in M.values():
        m.pop("_zn")
        for kk in ("pr_all", "pr_tol3", "pr_new7", "zones40"):
            m[kk] = r4(m[kk])
    return {"eval_days": nd, "rows": int(len(t0)), "pos": int(y.sum()), "metrics": M, "weights": wts, "unet_alone": alone, "vs": vs,
            "families": {"v7": {f: f7[f] for f in E9F}, "v8": {f: f8[f] for f in U8}}, "x5": x5}


def summary() -> dict:
    """acceptance vs E9 over the 6 fold x window cells.
    v7 P2 rule (reports/GRID010_V7_SCREENING_REPORT.md): dPR CI lower bound > 0 in BOTH folds in >= 2/3 windows;
    new-fire PR and zones40 not significantly lower (CI upper bound >= 0) in any cell.
    strict (also reported): in addition every point estimate of new-fire PR and zones40 >= 0."""
    R = {f: json.loads((G / f"g010_v8_eval_{f}.json").read_text(encoding="utf-8")) for f in ("A", "B")}
    names = sorted(set.intersection(*[set(R[f]["windows"][h]["vs"]["E9"]) for f in R for h in R[f]["windows"]]) - {"E9r"})
    out = {}
    for nm in names:
        cells = [(f, h, R[f]["windows"][h]["vs"]["E9"][nm]) for f in R for h in R[f]["windows"]]
        n_pos = sum(c[2]["d_pr_all"]["point"] >= 0 for c in cells)
        win_both = [h for h in R["A"]["windows"] if all(R[f]["windows"][h]["vs"]["E9"][nm]["d_pr_all"]["lo"] > 0 for f in R)]
        no_sig_drop = all(c[2][k]["hi"] >= 0 for c in cells for k in ("d_pr_new7", "d_zones40"))
        pts_ok = all(c[2][k]["point"] >= 0 for c in cells for k in ("d_pr_new7", "d_zones40"))
        lo24 = {f: R[f]["windows"]["24h"]["vs"]["E9"][nm]["d_pr_all"]["lo"] for f in R if "24h" in R[f]["windows"]}
        out[nm] = {"d_pr_all": {f"{f}{h}": c["d_pr_all"]["point"] for f, h, c in cells}, "n_nonneg": f"{n_pos}/{len(cells)}",
                   "windows_ci_lo_pos_both_folds": win_both, "lo24": lo24,
                   "d_new7": {f"{f}{h}": c["d_pr_new7"]["point"] for f, h, c in cells}, "d_zones40": {f"{f}{h}": c["d_zones40"]["point"] for f, h, c in cells},
                   "worst_new7": min((c[2]["d_pr_new7"] for c in cells), key=lambda d: d["point"]),
                   "worst_zones40": min((c[2]["d_zones40"] for c in cells), key=lambda d: d["point"]),
                   "mean_d_pr_all": r4(np.mean([c[2]["d_pr_all"]["point"] for c in cells])),
                   "mean_d_new7": r4(np.mean([c[2]["d_pr_new7"]["point"] for c in cells])),
                   "mean_d_zones40": r4(np.mean([c[2]["d_zones40"]["point"] for c in cells])),
                   "accepted_v7_rule": bool(len(win_both) >= 2 and no_sig_drop),
                   "accepted_strict": bool(len(win_both) >= 2 and no_sig_drop and pts_ok)}
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--fold", default="B")
    a.add_argument("--windows", default="24h,48h,72h")
    a.add_argument("--new", default="m2c,m2c:L60,gnn,wcab,unet:nowind,mt")
    a.add_argument("--x5", default="")
    a.add_argument("--summary", action="store_true")
    args = a.parse_args()
    if args.summary:
        s = summary()
        (G / "g010_v8_eval_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        for nm, v in s.items():
            print(f"  {nm:<16} mean dPR {v['mean_d_pr_all']:+.4f} dNew {v['mean_d_new7']:+.4f} dZone {v['mean_d_zones40']:+.4f}  nonneg {v['n_nonneg']}  "
                  f"CI-lo>0 both folds {v['windows_ci_lo_pos_both_folds']}  worst new7 {v['worst_new7']}  worst zones {v['worst_zones40']}  "
                  f"-> v7 rule {'ACCEPT' if v['accepted_v7_rule'] else 'reject'}, strict {'ACCEPT' if v['accepted_strict'] else 'reject'}", flush=True)
        return
    assert args.fold in ("A", "B"), "development folds only (Test is not scored here)"
    ctx = ev40.scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    out = G / f"g010_v8_eval_{args.fold}.json"
    res = {"note": __doc__.split("\n")[0], "fold": args.fold, "windows": {}}
    for h in args.windows.split(","):
        R = window(args.fold, h, ctx, dates, [f for f in args.new.split(",") if f], [f for f in args.x5.split(",") if f])
        res["windows"][h] = R
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"  {'candidate':<16}{'PR':>8}{'PRtol3':>8}{'PRnew':>8}{'zone40':>8}{'al/day':>8}{'prec':>7}{'rec':>7}{'area':>7}"
              f"{'dPR':>8}{'lo':>8}{'hi':>8}{'dNew':>8}{'dZone':>8}  vs", flush=True)
        for nm, m in R["metrics"].items():
            refn = next((r for r in R["vs"] if nm in R["vs"][r]), None)
            d = R["vs"][refn][nm] if refn else {}
            g = lambda kk, f="point": d.get(kk, {}).get(f, 0.0)  # noqa: E731
            print(f"  {nm:<16}{m['pr_all']:>8.4f}{m['pr_tol3']:>8.4f}{m['pr_new7']:>8.4f}{m['zones40']:>8.4f}{m['alerts_day']:>8.1f}"
                  f"{m['precision']:>7.3f}{m['recall']:>7.3f}{m['area_ratio']:>7.2f}{g('d_pr_all'):>8.4f}{g('d_pr_all', 'lo'):>8.4f}"
                  f"{g('d_pr_all', 'hi'):>8.4f}{g('d_pr_new7'):>8.4f}{g('d_zones40'):>8.4f}  {refn or ''}", flush=True)
        print(f"  alone {json.dumps(R['unet_alone'])}", flush=True)
    log(f"-> {out}")


if __name__ == "__main__":
    main()
