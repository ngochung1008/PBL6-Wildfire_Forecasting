"""Grid 0.1° v5 — R2 decision: does training on the union label LU beat training on the old label L0? (local CPU)

Pre-registered (reports/GRID010_V5_LABEL_UNION_RETRAIN_PLAN.md §3.6). Every candidate is scored against the SAME truths:
  primary  LU      : PR-AUC on the window label; new-fire coverage with 40 NMS zones/day (LU-clean cells, LU events)
  independent GFA  : share of Global Fire Atlas ignition cells (t0+1..t0+k) inside the 3x3 of the 40 zones
  report   L0      : PR-AUC on the old label (expected to drop; not used to decide)
Accept candidate C over the reference T0 (A_new trained on L0) iff, on BOTH folds:
  ΔPR(LU) CI-low > 0 at >= 2 of 3 windows, ΔCov40(LU) CI-low > -0.01 and ΔGFA40 CI-low > -0.01 at every window.
Runs: T0 = runs_v4screen[_foldA]/A_new_{h}; candidates = runs_v4screen[_foldA]_lu/<name>_{h}.
Output: data/05_multimodal_fusion/g010/g010_v5_label_compare.json
"""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["G010_LABEL"] = "lu"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
OUT = G / "g010_v5_label_compare.json"
N_ZONES = 40


def load_screen(fold: str):
    os.environ["V4SCREEN_FOLD"] = fold
    spec = importlib.util.spec_from_file_location(f"sc_{fold}", HERE / "15_g010_v4_screen.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def window(Y: np.ndarray, k: int) -> np.ndarray:
    W = np.zeros_like(Y)
    for j in range(1, k + 1):
        W[:-j] = np.maximum(W[:-j], Y[j:])
    return W


def gfa_cov(sc, ctx, scores: dict, GW: np.ndarray, days) -> pd.DataFrame:
    rows = []
    for t0 in days:
        g = GW[t0] > 0
        n = int(g.sum())
        s = scores.get(int(t0))
        if n == 0 or s is None:
            rows.append((t0, n, 0))
            continue
        order = sc.curve.nms_order(s, ctx.clean[t0] & np.isfinite(s), ctx.R, N_ZONES)
        z = np.zeros(ctx.nC, bool)
        z[order] = True
        rows.append((t0, n, int((g & ctx.R.dilate(z, 1)).sum())))
    return pd.DataFrame(rows, columns=["t0", "n", "hit"])


def main() -> None:
    cands = [c for c in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["A_new+cond", "A_new+y18"])]
    y0 = np.load(LAB / "y_l0.npy")
    gfa = np.load(LAB / "gfa_ign.npy")
    res: dict = {}
    for fold in ("B", "A"):
        sc = load_screen(fold)
        ctx = sc.Ctx()  # LU store: ctx.clean and ctx.labels are LU-based
        ref_dir = G / ("runs_v4screen" + ("_foldA" if fold == "A" else ""))
        for h, k in sc.K.items():
            ref_p = ref_dir / f"A_new_{h}.pkl"
            if not ref_p.is_file():
                print(f"[cmp] missing reference {ref_p.name} (fold {fold})", flush=True)
                continue
            Ylu, _ = ctx.labels("A", k)
            Y0w, GW = window(y0, k), window(gfa, k)
            ref = sc.day_frames(ctx, pickle.loads(ref_p.read_bytes())["parts"]["eval"])
            days = np.sort(ref["t0"].unique())
            ev = sc.events_by_day(ctx, k, days)

            def metrics(df):
                d_lu = df.assign(y=Ylu[df.t0.to_numpy(), df.cell.to_numpy()] > 0)
                d_l0 = df.assign(y=Y0w[df.t0.to_numpy(), df.cell.to_numpy()] > 0)
                scores = sc.scores_by_day(df, ctx.nC)
                return d_lu, d_l0, sc.coverage_per_day(ctx, ev, scores, N_ZONES), gfa_cov(sc, ctx, scores, GW, days)

            R = metrics(ref)
            for c in cands:
                p = sc.RUNS / f"{c}_{h}.pkl"
                if not p.is_file():
                    print(f"[cmp] missing {p}", flush=True)
                    continue
                df = sc.day_frames(ctx, pickle.loads(p.read_bytes())["parts"]["eval"])
                assert len(df) == len(ref) and (df.t0.to_numpy() == ref.t0.to_numpy()).all() and (df.cell.to_numpy() == ref.cell.to_numpy()).all()
                M = metrics(df)
                r = {"pr_lu": sc.boot_pr(M[0], R[0]), "pr_l0": sc.boot_pr(M[1], R[1]),
                     "cov40_lu": sc.boot_ratio(M[2], R[2]), "gfa40": sc.boot_ratio(M[3], R[3])}
                res[f"{fold}_{h}_{c}"] = r
                print(f"[cmp] fold {fold} {h} {c:14s} PR(LU) {r['pr_lu']['a']:.4f} vs {r['pr_lu']['b']:.4f} "
                      f"d {r['pr_lu']['diff']:+.4f} [{r['pr_lu']['lo']:+.4f},{r['pr_lu']['hi']:+.4f}] | "
                      f"Cov40 {r['cov40_lu']['a']:.3f} vs {r['cov40_lu']['b']:.3f} d {r['cov40_lu']['diff']:+.4f} [{r['cov40_lu']['lo']:+.4f}] | "
                      f"GFA40 {r['gfa40']['a']:.3f} vs {r['gfa40']['b']:.3f} d {r['gfa40']['diff']:+.4f} [{r['gfa40']['lo']:+.4f}] | "
                      f"PR(L0) d {r['pr_l0']['diff']:+.4f}", flush=True)
    verdict = {}
    for c in cands:
        ok = True
        for fold in ("A", "B"):
            rr = [res.get(f"{fold}_{h}_{c}") for h in ("24h", "48h", "72h")]
            if any(r is None for r in rr):
                ok = None
                break
            ok &= sum(r["pr_lu"]["lo"] > 0 for r in rr) >= 2
            ok &= all(r["cov40_lu"]["lo"] > -0.01 and r["gfa40"]["lo"] > -0.01 for r in rr)
        verdict[c] = ok
    print("[cmp] verdict (accept over T0):", verdict, flush=True)
    OUT.write_text(json.dumps({"results": res, "verdict": verdict}, indent=1, default=float), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
