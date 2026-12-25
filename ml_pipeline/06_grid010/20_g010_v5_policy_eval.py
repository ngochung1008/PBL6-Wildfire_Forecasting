"""Grid 0.1° v5 — R4: full warning policy on folds A (eval 2023) and B (eval 2024), local CPU.

Models (same eval rows, paired): v3 = WBNnR (Modal runs), T0 = v3 + v4 features on the old label L0,
v5 = mean probability of two LU-trained models (U-cond: whole history + scheduled sensor count; U-2018: 2018-04 onwards).
Policy (chosen on the tune year only, judged against the LU truth):
  tier A: isotonic calibration on tune, national F1 threshold  -> hotspot cells
  tier B: 40 zones/day = NMS (3x3) over LU-clean cells ranked by the model probability
System new-fire coverage: share of LU new-fire events with a warned cell (tier A cell or tier-B 3x3 zone) within 3x3.
Output: data/05_multimodal_fusion/g010/g010_v5_policy_eval.json (+ printed table).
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
from scipy import ndimage
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

os.environ["G010_LABEL"] = "lu"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.regions import NORTH, REGION_NAMES  # noqa: E402

HERE = Path(__file__).resolve().parent
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
OUT = G / os.environ.get("G010_POL_OUT", "g010_v5_policy_eval.json")
N_ZONES = 40


def load_screen(fold: str):
    os.environ["V4SCREEN_FOLD"] = fold
    spec = importlib.util.spec_from_file_location(f"sc_{fold}", HERE / "15_g010_v4_screen.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def window(Y, k):
    W = np.zeros_like(Y)
    for j in range(1, k + 1):
        W[:-j] = np.maximum(W[:-j], Y[j:])
    return W


def parts(path_list):
    rs = [pickle.loads(Path(p).read_bytes())["parts"] for p in path_list]
    out = {}
    for part in ("tune", "eval"):
        d = dict(rs[0][part])
        d["p"] = np.mean([r[part]["p"] for r in rs], axis=0).astype(np.float32)
        out[part] = d
    return out


def main() -> None:
    y0, ylu, gfa = np.load(LAB / "y_l0.npy"), np.load(LAB / "y_lu.npy"), np.load(LAB / os.environ.get("G010_GFA", "gfa_ign.npy"))
    res = {}
    for fold in ("A", "B"):
        sc = load_screen(fold)
        ctx = sc.Ctx()
        north = np.isin(ctx.S.region, [REGION_NAMES.index(r) for r in NORTH])
        sfx = "_foldA" if fold == "A" else ""
        for h, k in sc.K.items():
            models = {
                "v3": [G / "runs_v3" / f"WBNnR_{fold}_{h}.pkl"],
                "T0_newfeat_L0": [G / f"runs_v4screen{sfx}" / f"A_new_{h}.pkl"],
                "v5_LU_avg": [G / f"runs_v4screen{sfx}_lu" / f"A_new+cond_{h}.pkl", G / f"runs_v4screen{sfx}_lu" / f"A_new+y18_{h}.pkl"],
                "v5U_blend": [G / f"runs_v4screen{sfx}_lu" / f"A_new+blendU_{h}.pkl"],
                "v5U_blend@FPv5": [G / f"runs_v4screen{sfx}_lu" / f"A_new+blendU_{h}.pkl"],
                "E9_blend": [G / f"runs_v4screen{sfx}_lu" / f"A_new+blendE9_{h}.pkl"],  # v7 E9 (39_g010_e9_package.py)
                "E9_blend@FPv5": [G / f"runs_v4screen{sfx}_lu" / f"A_new+blendE9_{h}.pkl"],
            }
            ref_fp_tune = None
            Wlu, W0, Wg = window(ylu, k), window(y0, k), window(gfa, k)
            keep = [m for m in os.environ.get("G010_POL_MODELS", "").split(",") if m]
            for name, paths in models.items():
                if keep and name not in keep:
                    continue
                if not all(Path(p).is_file() for p in paths):
                    print(f"[pol] skip {name} {fold} {h}", flush=True)
                    continue
                P = parts(paths)
                tu, ev = P["tune"], P["eval"]
                tt, tc, et, ec = tu["t0"].astype(int), tu["cell"].astype(int), ev["t0"].astype(int), ev["cell"].astype(int)
                y_tu, y_ev, y_ev0 = Wlu[tt, tc] > 0, Wlu[et, ec] > 0, W0[et, ec] > 0
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tu["p"], y_tu)
                th = best_f1_threshold(y_tu, iso.predict(tu["p"]))
                if name == "v5_LU_avg":
                    ref_fp_tune = int(((iso.predict(tu["p"]) >= th) & ~y_tu).sum())
                if name.endswith("@FPv5"):  # same false-alarm count as v5 on the TUNE year -> threshold, then applied to eval
                    o = np.argsort(-tu["p"], kind="stable")
                    fp_cum = np.cumsum(~y_tu[o])
                    i = max(int(np.searchsorted(fp_cum, ref_fp_tune, side="right")) - 1, 0)
                    a = ev["p"] >= tu["p"][o][i]
                else:
                    a = iso.predict(ev["p"]) >= th
                days = np.unique(et)
                nd = len(days)
                new_cell = ctx.clean[et, ec] & y_ev
                tp = int((a & y_ev).sum())
                r = {"pr_lu": round(float(ap(y_ev, ev["p"])), 4), "pr_l0": round(float(ap(y_ev0, ev["p"])), 4),
                     "A_alerts_day": round(float(a.sum() / nd), 1), "A_prec_lu": round(tp / max(int(a.sum()), 1), 3),
                     "A_prec_l0": round(float((a & y_ev0).sum() / max(int(a.sum()), 1)), 3), "A_recall_lu": round(tp / max(int(y_ev.sum()), 1), 3), "A_tp": tp, "A_fp": int((a & ~y_ev).sum()),
                     "A_recall_new_lu": round(float((a & new_cell).sum() / max(int(new_cell.sum()), 1)), 3),
                     "A_recall_north_lu": round(float((a & y_ev & north[ec]).sum() / max(int((y_ev & north[ec]).sum()), 1)), 3)}
                # per-day system coverage
                df = pd.DataFrame({"t0": et, "cell": ec, "p": ev["p"], "a": a})
                n_ev = hit_A = hit_B = hit_S = g_n = g_S = 0
                area = []
                for t0, d in df.groupby("t0", sort=False):
                    s = np.full(ctx.nC, -np.inf, np.float32)
                    s[d["cell"].to_numpy()] = d["p"].to_numpy()
                    A = np.zeros(ctx.nC, bool)
                    A[d["cell"].to_numpy()[d["a"].to_numpy()]] = True
                    order = sc.curve.nms_order(s, ctx.clean[t0] & np.isfinite(s), ctx.R, N_ZONES)
                    Z = np.zeros(ctx.nC, bool)
                    Z[order] = True
                    Bz = ctx.R.dilate(Z, 1)
                    warned = A | Bz
                    area.append(int(warned.sum()))
                    lab, n = ndimage.label(ctx.R.to2d((Wlu[t0] > 0) & ctx.clean[t0]), structure=np.ones((3, 3), bool))
                    if n:
                        idx = np.arange(1, n + 1)
                        f = lambda m: int((np.asarray(ndimage.maximum(ctx.R.to2d(ctx.R.dilate(m, 1)), lab, idx)) > 0).sum())  # noqa: E731
                        n_ev += n
                        hit_A += f(A)
                        hit_B += f(Z)
                        hit_S += f(warned)
                    g = Wg[t0] > 0
                    g_n += int(g.sum())
                    g_S += int((g & ctx.R.dilate(warned, 1)).sum())
                r.update({"new_events": n_ev, "cov_new_A": round(hit_A / max(n_ev, 1), 3), "cov_new_B40": round(hit_B / max(n_ev, 1), 3),
                          "cov_new_system": round(hit_S / max(n_ev, 1), 3), "gfa_cov_system": round(g_S / max(g_n, 1), 3),
                          "warned_cells_day": round(float(np.mean(area)), 1)})
                res[f"{fold}_{h}_{name}"] = r
                print(f"[pol] {fold} {h} {name:14s} " + " ".join(f"{kk}={vv}" for kk, vv in r.items()), flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
