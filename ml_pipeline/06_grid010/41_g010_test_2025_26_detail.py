"""Grid 0.1° — detailed breakdown of the real Test 2025-01-01..2026-12-10 (fold T) for v3, v5, v5U and E9 (local CPU).

Same rows, models and tier-A thresholds as 40_g010_test_2025_26_eval.py. Adds, per window:
  monthly        positives, PR-AUC per model, E9 precision / recall / alerts per day
  regions        8 regions: positives, precision / recall / PR-AUC per model
  same_fp        E9 true alarms at the false-alarm count of v5U and of v3 (paired day bootstrap)
  topk           fixed budget per day (top 50 / 100 / 200 cells): precision and recall per model
  tolerant       3x3-tolerant precision (alert has a fire in its 3x3) and recall (fire has an alert in its 3x3)
  system         new-fire events covered by tier A, by the 40 tier-B zones, by the system; warned cells per day
  gfa            GFA ignitions (to 2026-02) inside the warned area (all / non-crop)
  drift          tune 2024 vs Test: alerts per day, mean probability vs observed rate
Output: data/05_multimodal_fusion/g010/g010_test_2025_26_detail.json
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import average_precision_score as ap

os.environ.setdefault("G010_LABEL", "lu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.regions import REGION_NAMES  # noqa: E402


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


T40 = _mod("t40", "40_g010_test_2025_26_eval.py")
scr, ev38 = T40.scr, T40.ev38
G, LAB, K, MODELS = T40.G, T40.LAB, T40.K, T40.MODELS
N_ZONES, REPS = 40, 200


def r4(x):
    return round(float(x), 4)


def pr(y, p):
    return r4(ap(y, p)) if y.any() else None


def main() -> None:
    t_all = time.time()
    ctx = scr.Ctx()
    dates = pd.DatetimeIndex(ctx.S.dates)
    ylu, y0 = np.load(LAB / "y_lu.npy"), np.load(LAB / "y_l0.npy")
    gfa = {nm: np.load(LAB / f) for nm, f in (("all", "gfa_ign.npy"), ("noncrop", "gfa_ign_noncrop.npy"))}
    region = np.asarray(ctx.S.region)
    res: dict = {"windows": {}}
    for h, k in K.items():
        W, W0 = np.zeros_like(ylu), np.zeros_like(y0)
        Wg = {nm: np.zeros_like(g) for nm, g in gfa.items()}
        for j in range(1, k + 1):
            W[:-j], W0[:-j] = np.maximum(W[:-j], ylu[j:]), np.maximum(W0[:-j], y0[j:])
            for nm in gfa:
                Wg[nm][:-j] = np.maximum(Wg[nm][:-j], gfa[nm][j:])
        d = T40.fold_models("T", h, k, ctx, dates, W, W0)
        t0, cell, y = d["t0"], d["cell"], d["y"] > 0
        days, day = np.unique(t0, return_inverse=True)
        nd = len(days)
        dd = dates[t0]
        R: dict = {}
        # ---------------- monthly
        mon = dd.to_period("M")
        R["monthly"] = []
        for m_ in sorted(mon.unique()):
            m = mon == m_
            al = d["alert"]["E9"][m]
            tp, fp = int((al & y[m]).sum()), int((al & ~y[m]).sum())
            ndm = len(np.unique(t0[m]))
            R["monthly"].append({"month": str(m_), "days": ndm, "pos": int(y[m].sum()), "pos_day": round(float(y[m].sum() / ndm), 1),
                                 "pr": {nm: pr(y[m], d["p"][nm][m]) for nm in MODELS},
                                 "E9_precision": r4(tp / max(tp + fp, 1)), "E9_recall": r4(tp / max(int(y[m].sum()), 1)), "E9_alerts_day": round((tp + fp) / ndm, 1)})
        # ---------------- regions
        R["regions"] = []
        reg = region[cell]
        for ri, rn in enumerate(REGION_NAMES):
            m = reg == ri
            if not m.any():
                continue
            row = {"region": rn, "cells": int(np.sum(region == ri)), "pos": int(y[m].sum()), "pos_share": r4(y[m].sum() / y.sum())}
            for nm in MODELS:
                al = d["alert"][nm][m]
                tp, fp = int((al & y[m]).sum()), int((al & ~y[m]).sum())
                row[nm] = {"pr": pr(y[m], d["p"][nm][m]), "precision": r4(tp / max(tp + fp, 1)), "recall": r4(tp / max(int(y[m].sum()), 1)),
                           "alerts_day": round((tp + fp) / nd, 1)}
            R["regions"].append(row)
        # ---------------- same false alarms (E9 at the FP count of v5U / v3), paired day bootstrap
        srt = {nm: ev38.Sorted(d["p"][nm], d["y"], day) for nm in MODELS}
        rng = np.random.default_rng(7)
        Wb = [np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(np.float64) for _ in range(REPS)]
        one = np.ones(nd)
        R["same_fp"] = {}
        for ref in ("v5U", "v3"):
            fp_ref = int((d["alert"][ref] & ~y).sum())
            tp_ref = int((d["alert"][ref] & y).sum())
            tp_e9 = srt["E9"].tp_at(one, fp_ref)
            tp_r = srt[ref].tp_at(one, fp_ref)
            diff = [srt["E9"].tp_at(w, fp_ref * w.sum() / nd) - srt[ref].tp_at(w, fp_ref * w.sum() / nd) for w in Wb]
            R["same_fp"][ref] = {"fp": fp_ref, "tp_ref_alerts": tp_ref, "tp_ref_curve": int(tp_r), "tp_E9": int(tp_e9), "d_tp": int(tp_e9 - tp_r),
                                 "lo": int(np.percentile(diff, 2.5)), "hi": int(np.percentile(diff, 97.5)), "d_tp_pct": r4((tp_e9 - tp_r) / max(tp_r, 1))}
        # ---------------- fixed daily budget: top-n cells per day
        R["topk"] = {}
        P2 = {nm: np.full((nd, ctx.nC), -np.inf) for nm in MODELS}
        Y2 = np.zeros((nd, ctx.nC), bool)
        Y2[day, cell] = y
        for nm in MODELS:
            P2[nm][day, cell] = d["p"][nm]
        for n_ in (50, 100, 200):
            row = {}
            for nm in MODELS:
                top = np.argsort(-P2[nm], axis=1)[:, :n_]
                hit = np.take_along_axis(Y2, top, 1)
                row[nm] = {"precision": r4(hit.mean()), "recall": r4(hit.sum() / Y2.sum())}
            R["topk"][str(n_)] = row
        # ---------------- 3x3-tolerant precision / recall, system coverage, GFA
        A2 = {nm: np.zeros((nd, ctx.nC), bool) for nm in MODELS}
        for nm in MODELS:
            A2[nm][day[d["alert"][nm]], cell[d["alert"][nm]]] = True
        Yd = np.stack([ctx.R.dilate(Y2[i], 1) for i in range(nd)])
        evs = scr.events_by_day(ctx, k, days)
        gfa_days = days[dates[days] <= pd.Timestamp("2026-02-28") - pd.Timedelta(days=k)]
        gfa_set = {int(t) for t in gfa_days}
        R["tolerant"], R["system"], R["gfa"] = {}, {}, {}
        for nm in MODELS:
            Ad = np.stack([ctx.R.dilate(A2[nm][i], 1) for i in range(nd)])
            R["tolerant"][nm] = {"precision_3x3": r4(Yd[A2[nm]].mean()), "recall_3x3": r4(Ad[Y2].mean()),
                                 "precision_strict": r4(Y2[A2[nm]].mean()), "recall_strict": r4(A2[nm][Y2].mean())}
            n_ev = hA = hB = hS = 0
            area = []
            g_n = {g: 0 for g in gfa}
            g_hit = {g: 0 for g in gfa}
            for i, t in enumerate(days):
                s = P2[nm][i]
                order = scr.curve.nms_order(s, ctx.clean[t] & np.isfinite(s), ctx.R, N_ZONES)
                Z = np.zeros(ctx.nC, bool)
                Z[order] = True
                Bz = ctx.R.dilate(Z, 1)
                warned = A2[nm][i] | Bz
                area.append(int(warned.sum()))
                lab, n = evs[int(t)]
                if n:
                    idx = np.arange(1, n + 1)
                    f = lambda mm: int((np.asarray(ndimage.maximum(ctx.R.to2d(ctx.R.dilate(mm, 1)), lab, idx)) > 0).sum())  # noqa: E731
                    n_ev += n
                    hA += f(A2[nm][i])
                    hB += f(Z)
                    hS += f(warned)
                if int(t) in gfa_set:
                    near = ctx.R.dilate(warned, 1)
                    for g in gfa:
                        gg = Wg[g][t] > 0
                        g_n[g] += int(gg.sum())
                        g_hit[g] += int((gg & near).sum())
            R["system"][nm] = {"new_events": n_ev, "cov_A": r4(hA / max(n_ev, 1)), "cov_B40": r4(hB / max(n_ev, 1)), "cov_system": r4(hS / max(n_ev, 1)),
                               "warned_cells_day": round(float(np.mean(area)), 1)}
            R["gfa"][nm] = {g: {"ignition_cell_days": g_n[g], "covered": r4(g_hit[g] / max(g_n[g], 1))} for g in gfa}
            R["gfa"]["days"] = int(len(gfa_days))
        # ---------------- drift: tune 2024 vs Test
        R["drift"] = {}
        for nm in MODELS:
            row = {}
            for yr_ in ("2025", "2026"):
                m = dd.year == int(yr_)
                row[yr_] = {"mean_p": r4(d["p"][nm][m].mean()), "obs_rate": r4(y[m].mean()), "alerts_day": round(float(d["alert"][nm][m].sum() / len(np.unique(t0[m]))), 1)}
            R["drift"][nm] = row
        R["drift"]["tune_2024"] = d.get("tune_stats", {})
        res["windows"][h] = R
        print(f"[detail] {h} done ({time.time() - t_all:.0f}s): same_fp {R['same_fp']} | system E9 {R['system']['E9']} v5U {R['system']['v5U']} v3 {R['system']['v3']}", flush=True)
        (G / "g010_test_2025_26_detail.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"-> g010_test_2025_26_detail.json ({time.time() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
