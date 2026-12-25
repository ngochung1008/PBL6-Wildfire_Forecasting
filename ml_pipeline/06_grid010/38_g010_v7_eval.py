"""Grid 0.1° v7 — fast evaluation of the screening runs (architecture zoo 33, feature-set LightGBM 36). Local CPU.

Every candidate is scored on the SAME rows as v5U (A_new+blendU, fold eval year) and compared to v5U with a paired day
bootstrap (weighted cumulative sums: one sort per candidate, ~10 ms per replicate, so REPS=200 stays in minutes).
Candidates (per window 24/48/72h):
  v5U              adopted model (L2 fs0 = mean(LightGBM U-cond, U-2018) + U-Net u1, logit blend fitted on the tune year)
  L2<tag>          LightGBM pair alone (fs0 = v5U's, fs1 = no MODIS VI/LST + zero-gain, fs2 = fs1 - ENSO, ...ob = + obs/burn)
  L2<tag>+u1       that pair blended with v5U's U-Net u1 (isolates the LightGBM feature change)
  <zoo spec>       U-Net run of 33 blended with the LightGBM pair of the same feature set (fs0/fs1/fs2) — the v5U recipe
  <zoo spec>|ob    an 'ob' net blended with the L2fs0ob pair (when it exists)
  <zoo spec>+T     tol runs: 3-input blend (L2, main head, 3x3-tolerant head)
Metrics on the eval year (all LU rows of v5U):
  pr_all, pr_new7 (clean rows: 3x3 fire-free t0-6..t0), pr_cloud (negatives whose window days were all cloudy at Aqua
  13:30 dropped), U-Net-alone pr_all; tier A (tune isotonic + F1 threshold): alerts/day, precision, recall, 3x3-tolerant
  precision / recall; TP at v5U's FP count; zones40 = new-event coverage of 40 NMS watch zones on clean cells.
Kill rule (screening): d_pr_all < +0.002 and d_pr_new7 < +0.002 vs v5U.
Run:  env/Scripts/python.exe ml_pipeline/06_grid010/38_g010_v7_eval.py --fold B [--reps 200] [--windows 24h,72h]
Output: data/05_multimodal_fusion/g010/g010_v7_eval_<fold>_<window>.json (one file per window: windows can run in parallel)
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
from scipy import ndimage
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
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
K = {"24h": 1, "48h": 2, "72h": 3}
V5 = {"A": G / "runs_v4screen_foldA_lu", "B": G / "runs_v4screen_lu"}
FS = {"A": G / "runs_fs_foldA_lu", "B": G / "runs_fs_lu"}
ZOO = G / "runs_v7"
CLEAR = ROOT / "data" / "v5" / "cube" / "labels_lu" / "clear_aqua.npy"
N_ZONES = 40
KILL = 0.002


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def parts_of(path: Path):
    return pickle.loads(path.read_bytes())["parts"] if path.is_file() else None


def l2_pair(fold: str, tag: str, h: str, ref):
    """mean(cond, y18) of a LightGBM feature set, on the reference rows."""
    d = V5[fold] if tag == "fs0" else FS[fold]
    nm = "A_new" if tag == "fs0" else f"A_{tag}"
    a, b = parts_of(d / f"{nm}+cond_{h}.pkl"), parts_of(d / f"{nm}+y18_{h}.pkl")
    if a is None or b is None:
        return None
    out = {}
    for p in ("tune", "eval"):
        for r in (a, b):
            assert len(r[p]["t0"]) == len(ref[p]["t0"]) and (r[p]["t0"] == ref[p]["t0"]).all() and (r[p]["cell"] == ref[p]["cell"]).all(), (tag, h, p)
        out[p] = (a[p]["p"].astype(np.float64) + b[p]["p"].astype(np.float64)) / 2
    return out


def unet_on_rows(u: dict, ref, k: int, dates, tol=False):
    """U-Net probabilities [rows] for window k on the reference rows (tune, eval)."""
    off = int(dates.get_loc(pd.Timestamp(u["dates_start"])))
    out = {}
    for p in ("tune", "eval"):
        t0, cell = ref[p]["t0"], ref[p]["cell"]
        lut = np.full(len(dates) + 5, -1, np.int64)
        lut[np.asarray(u[f"{p}_t0"], np.int64) + off] = np.arange(len(u[f"{p}_t0"]))
        rows = lut[t0]
        assert (rows >= 0).all(), p
        P = u[f"{p}_p_tol"] if tol else u[f"{p}_p"]
        out[p] = P[rows, k - 1, cell].astype(np.float64)
    return out


def blend(cols: list, y_tune):
    X = {p: np.column_stack([logit(c[p]) for c in cols]) for p in ("tune", "eval")}
    lr = LogisticRegression(C=1.0, max_iter=500).fit(X["tune"], y_tune)
    return {p: lr.predict_proba(X[p])[:, 1] for p in X}, [round(float(x), 4) for x in lr.coef_[0]] + [round(float(lr.intercept_[0]), 4)]


class Sorted:
    """one sort of a candidate; weighted AP / TP@FP for any day-weight vector."""

    def __init__(self, p, y, day, mask=None):
        idx = np.flatnonzero(mask) if mask is not None else np.arange(len(p))
        o = idx[np.argsort(-p[idx], kind="stable")]
        self.y = y[o].astype(np.float64)
        self.day = day[o].astype(np.int16)

    def ap(self, w):
        ws = w[self.day]
        tp = np.cumsum(ws * self.y)
        fp = np.cumsum(ws * (1 - self.y))
        prec = tp / np.maximum(tp + fp, 1e-9)
        return float((prec * ws * self.y).sum() / max(float((ws * self.y).sum()), 1e-9))

    def tp_at(self, w, budget):
        ws = w[self.day]
        fp = np.cumsum(ws * (1 - self.y))
        i = np.searchsorted(fp, budget, side="right") - 1
        return float(np.cumsum(ws * self.y)[i]) if i >= 0 else 0.0


def zones_per_day(ctx, evs, t0, cell, p, days):
    sc = scr.scores_by_day(pd.DataFrame({"t0": t0, "cell": cell, "p": p}), ctx.nC)
    df = scr.coverage_per_day(ctx, evs, sc, N_ZONES).set_index("t0").reindex(days).fillna(0)
    return df["n"].to_numpy(np.float64), df["hit"].to_numpy(np.float64)


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--fold", default="B")
    ap_.add_argument("--reps", type=int, default=200)
    ap_.add_argument("--windows", default="24h,48h,72h")
    ap_.add_argument("--runs", default="", help="zoo specs (default: every runs_v7/*_<fold>.pkl)")
    ap_.add_argument("--merge", action="store_true", help="keep the candidates already in the json, score only new ones (same bootstrap draws)")
    ap_.add_argument("--ens", action="store_true", help="add '<spec>x3' = mean probability of the seeds s1..s3 of a spec (P2)")
    ap_.add_argument("--ref", default="", help="second reference candidate for the bootstrap (e.g. unetx3)")
    ap_.add_argument("--combos", default="", help="'+'-joined seed ensembles averaged with equal weight, comma separated, e.g. unetx3+m1sx3")
    ap_.add_argument("--no-l2", action="store_true", help="skip the LightGBM-only / L2+u1 candidates")
    a = ap_.parse_args()
    fold, t_start = a.fold, time.time()
    out_of = lambda h: G / f"g010_v7_eval_{fold}_{h}.json"  # noqa: E731
    ctx = scr.Ctx()
    S, nC = ctx.S, ctx.nC
    dates = pd.DatetimeIndex(S.dates)
    clear = np.load(CLEAR).astype(np.float32)
    zoo = {}
    for f in sorted(ZOO.glob(f"*_{fold}.pkl")):
        if "_smoke" in f.name:
            continue
        r = pickle.loads(f.read_bytes())
        if a.runs and r["spec"] not in a.runs.split(","):
            continue
        zoo[r["spec"]] = r
    if a.ens:  # seed ensembles: mean U-Net probability over the seeds of one spec
        groups: dict = {}
        for spec in zoo:
            groups.setdefault(re.sub(r":s\d+$", "", spec), []).append(spec)
        for base, specs in groups.items():
            if len(specs) < 3:
                continue
            rs = [zoo[x] for x in sorted(specs)]
            e = dict(rs[0], spec=f"{base}x3", best_tune_ap_mean=float(np.mean([r["best_tune_ap_mean"] for r in rs])))
            for p in ("tune", "eval"):
                assert all((np.asarray(r[f"{p}_t0"]) == np.asarray(rs[0][f"{p}_t0"])).all() for r in rs)
                e[f"{p}_p"] = np.mean([r[f"{p}_p"].astype(np.float32) for r in rs], axis=0)
                if rs[0].get(f"{p}_p_tol") is not None:
                    e[f"{p}_p_tol"] = np.mean([r[f"{p}_p_tol"].astype(np.float32) for r in rs], axis=0)
            zoo[f"{base}x3"] = e
    for combo in [c for c in a.combos.split(",") if c]:
        ms = combo.split("+")
        rs = [zoo[m] for m in ms]
        e = dict(rs[0], spec=combo, opts=dict(rs[0]["opts"], tol=all(r["opts"]["tol"] for r in rs)),
                 best_tune_ap_mean=float(np.mean([r["best_tune_ap_mean"] for r in rs])))
        for p in ("tune", "eval"):
            e[f"{p}_p"] = np.mean([r[f"{p}_p"].astype(np.float32) for r in rs], axis=0)
            e[f"{p}_p_tol"] = None
        zoo[combo] = e
    u1 = pickle.loads((G / "runs_unet" / f"u1_{fold}.pkl").read_bytes())
    fs_tags = sorted({m.group(1) for f in FS[fold].glob("A_*+cond_*.pkl") if (m := re.match(r"A_(fs\w+?)\+cond_", f.name))})
    print(f"[v7eval] fold {fold}: zoo {list(zoo)} | LightGBM sets fs0 + {fs_tags} ({time.time() - t_start:.0f}s)", flush=True)
    res = {h: json.loads(out_of(h).read_text(encoding="utf-8")) for h in a.windows.split(",") if out_of(h).is_file()}
    for h in a.windows.split(","):
        k = K[h]
        Yw, _ = ctx.labels("A", k)
        W = Yw > 0
        ref = parts_of(V5[fold] / f"A_new+blendU_{h}.pkl")
        ref = {p: {"t0": ref[p]["t0"].astype(np.int64), "cell": ref[p]["cell"].astype(np.int64), "p": ref[p]["p"].astype(np.float64)} for p in ("tune", "eval")}
        y_tu = W[ref["tune"]["t0"], ref["tune"]["cell"]].astype(np.int8)
        t0, cell = ref["eval"]["t0"], ref["eval"]["cell"]
        y = W[t0, cell].astype(np.int8)
        days, day = np.unique(t0, return_inverse=True)
        nd = len(days)
        cl7 = ctx.clean[t0, cell]
        cloudy = np.ones(len(t0), bool)
        for j in range(1, k + 1):
            cloudy &= np.nan_to_num(clear[np.minimum(t0 + j, len(clear) - 1), cell], nan=1.0) < 0.25
        keep_cloud = ~(cloudy & (y == 0))
        # ---------------- candidates
        cands = {"v5U": {"tune": ref["tune"]["p"], "eval": ref["eval"]["p"]}}
        weights, alone = {}, {}
        L2 = {"fs0": l2_pair(fold, "fs0", h, ref)}
        for tg in fs_tags:
            v = l2_pair(fold, tg, h, ref)
            if v is not None:
                L2[tg] = v
        pu1 = unet_on_rows(u1, ref, k, dates)
        for tg, v in ({} if a.no_l2 else L2).items():
            cands[f"L2{tg}"] = v
            if tg != "fs0":
                cands[f"L2{tg}+u1"], weights[f"L2{tg}+u1"] = blend([v, pu1], y_tu)
        for spec, r in zoo.items():
            o = r["opts"]
            tg = f"fs{o['fs']}"
            pu = unet_on_rows(r, ref, k, dates)
            alone[spec] = {"pr_all": round(float(ap(y, pu["eval"])), 4), "pr_new7": round(float(ap(y[cl7], pu["eval"][cl7])), 4),
                           "best_tune_ap_mean": round(float(r["best_tune_ap_mean"]), 4), "epochs": len(r["history"]), "params_M": round(r["params"] / 1e6, 2)}
            if tg not in L2:
                print(f"[v7eval] {spec}: LightGBM set {tg} {h} missing -> skipped", flush=True)
                continue
            cands[spec], weights[spec] = blend([L2[tg], pu], y_tu)
            if o["ob"] and f"{tg}ob" in L2:
                cands[f"{spec}|ob"], weights[f"{spec}|ob"] = blend([L2[f"{tg}ob"], pu], y_tu)
            if o["tol"] and r.get("eval_p_tol") is not None:
                pt = unet_on_rows(r, ref, k, dates, tol=True)
                cands[f"{spec}+T"], weights[f"{spec}+T"] = blend([L2[tg], pu, pt], y_tu)
        old = res.get(h) if a.merge else None
        if old is not None:
            cands = {nm: c for nm, c in cands.items() if nm in ("v5U", a.ref) or nm not in old["metrics"]}
        print(f"[v7eval] {fold} {h}: {len(cands)} candidates to score ({time.time() - t_start:.0f}s)", flush=True)
        # ---------------- point metrics
        tu = ref["tune"]
        Wd = np.zeros((nd, nC), bool)
        for i, d in enumerate(days):
            Wd[i] = ctx.R.dilate(W[d], 1)
        ytol = Wd[day, cell]
        evs = scr.events_by_day(ctx, k, days)
        R: dict = {"eval_days": nd, "rows": int(len(y)), "pos": int(y.sum()), "weights": weights, "unet_alone": alone, "reps": a.reps}
        M, srt, zon = {}, {}, {}
        for nm, c in cands.items():
            pe = c["eval"]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(c["tune"], y_tu)
            th = best_f1_threshold(y_tu, iso.predict(c["tune"]))
            al = iso.predict(pe) >= th
            tp, fp = int((al & (y == 1)).sum()), int((al & (y == 0)).sum())
            A2 = np.zeros((nd, nC), bool)
            A2[day[al], cell[al]] = True
            near = np.stack([ctx.R.dilate(A2[i], 1) for i in range(nd)])[day, cell]
            m = {"pr_all": float(ap(y, pe)), "pr_new7": float(ap(y[cl7], pe[cl7])), "pr_cloud": float(ap(y[keep_cloud], pe[keep_cloud])),
                 "alerts_day": round(al.sum() / nd, 1), "tp": tp, "fp": fp, "precision": round(tp / max(tp + fp, 1), 4),
                 "recall": round(tp / max(int(y.sum()), 1), 4), "tol_precision": round(float(ytol[al].mean()) if al.any() else 0.0, 4),
                 "tol_recall": round(float(near[y == 1].mean()), 4)}
            srt[nm] = (Sorted(pe, y, day), Sorted(pe, y, day, cl7), Sorted(pe, y, day, keep_cloud))
            if not nm.startswith("L2") or nm.endswith("+u1"):
                zon[nm] = zones_per_day(ctx, evs, t0, cell, pe, days)
                m["zones40"] = round(float(zon[nm][1].sum() / max(zon[nm][0].sum(), 1)), 4)
            M[nm] = m
        budget = M["v5U"]["fp"]
        for nm in cands:
            M[nm]["tp_at_v5u_fp"] = int(srt[nm][0].tp_at(np.ones(nd), budget))
        print(f"[v7eval] {fold} {h}: point metrics done ({time.time() - t_start:.0f}s)", flush=True)
        # ---------------- paired day bootstrap vs v5U (same day draws for every candidate)
        rng = np.random.default_rng(7)
        Wb = np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(np.float64) for _ in range(a.reps)])
        def stats(nm):  # noqa: E306
            s0, s1, s2 = srt[nm]
            v = np.array([[s0.ap(w), s1.ap(w), s2.ap(w), s0.tp_at(w, budget * w.sum() / nd)] for w in Wb])
            if nm in zon:
                n_, h_ = zon[nm]
                v = np.column_stack([v, (Wb @ h_) / np.maximum(Wb @ n_, 1)])
            return v
        base = stats("v5U")
        cache = {"v5U": base}
        keys = ["d_pr_all", "d_pr_new7", "d_pr_cloud", "d_tp_at_fp", "d_zones40"]
        R["vs_v5U"] = {}
        for nm in cands:
            if nm == "v5U" or (nm.startswith("L2") and not nm.endswith("+u1")):  # LightGBM alone: far below, point metrics only
                continue
            v = cache[nm] = stats(nm)
            dd = {}
            for i, kk in enumerate(keys):
                if i >= v.shape[1]:
                    continue
                diff = v[:, i] - base[:, i]
                pt = {"d_pr_all": M[nm]["pr_all"] - M["v5U"]["pr_all"], "d_pr_new7": M[nm]["pr_new7"] - M["v5U"]["pr_new7"],
                      "d_pr_cloud": M[nm]["pr_cloud"] - M["v5U"]["pr_cloud"], "d_tp_at_fp": M[nm]["tp_at_v5u_fp"] - M["v5U"]["tp_at_v5u_fp"],
                      "d_zones40": M[nm].get("zones40", 0) - M["v5U"].get("zones40", 0)}[kk]
                dd[kk] = {"point": round(float(pt), 4), "lo": round(float(np.percentile(diff, 2.5)), 4), "hi": round(float(np.percentile(diff, 97.5)), 4)}
            dd["killed"] = bool(dd["d_pr_all"]["point"] < KILL and dd["d_pr_new7"]["point"] < KILL)
            R["vs_v5U"][nm] = dd
        if a.ref and a.ref in cache:  # paired deltas vs the second reference (same draws)
            R[f"vs_{a.ref}"] = {}
            for nm, v in cache.items():
                if nm in ("v5U", a.ref):
                    continue
                b2 = cache[a.ref]
                pts = [M[nm][q] - M[a.ref][q] for q in ("pr_all", "pr_new7", "pr_cloud", "tp_at_v5u_fp")] + \
                      ([M[nm]["zones40"] - M[a.ref]["zones40"]] if "zones40" in M[nm] and "zones40" in M[a.ref] else [])
                R[f"vs_{a.ref}"][nm] = {kk: {"point": round(float(pts[i]), 4), "lo": round(float(np.percentile(v[:, i] - b2[:, i], 2.5)), 4),
                                             "hi": round(float(np.percentile(v[:, i] - b2[:, i], 97.5)), 4)}
                                        for i, kk in enumerate(["d_pr_all", "d_pr_new7", "d_pr_cloud", "d_tp_at_fp", "d_zones40"][:v.shape[1]])}
        for nm in cands:
            if nm.startswith("L2") and not nm.endswith("+u1"):
                R["vs_v5U"][nm] = {"d_pr_all": {"point": round(M[nm]["pr_all"] - M["v5U"]["pr_all"], 4)},
                                   "d_pr_new7": {"point": round(M[nm]["pr_new7"] - M["v5U"]["pr_new7"], 4)}, "killed": True}
        for nm in M:
            for kk in ("pr_all", "pr_new7", "pr_cloud"):
                M[nm][kk] = round(M[nm][kk], 4)
        R["metrics"] = M
        if old is not None:
            assert old.get("reps", a.reps) == a.reps, "merge needs the same --reps (same bootstrap draws)"
            for kk in ("weights", "unet_alone", "vs_v5U", "metrics") + tuple(x for x in old if x.startswith("vs_") and x != "vs_v5U"):
                R[kk] = {**old.get(kk, {}), **R.get(kk, {})}
        res[h] = R
        out_of(h).write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"[v7eval] {fold} {h} done ({time.time() - t_start:.0f}s)", flush=True)
        print(f"  {'candidate':<22}{'PR':>8}{'dPR':>8}{'lo':>8}{'PRnew':>8}{'dNew':>8}{'lo':>8}{'PRcld':>8}{'zone40':>8}{'dTP@FP':>8}{'prec':>7}{'rec':>7}{'tolP':>7}{'tolR':>7}", flush=True)
        for nm, m in R["metrics"].items():
            d = R["vs_v5U"].get(nm, {})
            g = lambda kk, f="point": d.get(kk, {}).get(f, 0.0)  # noqa: E731
            print(f"  {nm:<22}{m['pr_all']:>8.4f}{g('d_pr_all'):>8.4f}{g('d_pr_all', 'lo'):>8.4f}{m['pr_new7']:>8.4f}{g('d_pr_new7'):>8.4f}"
                  f"{g('d_pr_new7', 'lo'):>8.4f}{m['pr_cloud']:>8.4f}{m.get('zones40', float('nan')):>8.4f}{g('d_tp_at_fp'):>8.0f}"
                  f"{m['precision']:>7.3f}{m['recall']:>7.3f}{m['tol_precision']:>7.3f}{m['tol_recall']:>7.3f}"
                  f"{'  x' if d.get('killed') else ''}", flush=True)
    print("->", [str(out_of(h)) for h in a.windows.split(",")], flush=True)


if __name__ == "__main__":
    main()
