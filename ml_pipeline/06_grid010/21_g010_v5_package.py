"""Grid 0.1° v5 — R5 packaging of the production models (local CPU).

Per window (24/48/72h): v5 = mean probability of two LightGBM models trained on the LU label
  U-cond (2012-03..2025, feature nsens_plan_win = scheduled VIIRS sensors over the window; set to 2 in operations)
  U-2018 (2018-04..2025)
Calibration (isotonic) and the tier-A national F1 threshold are fitted on the tune period 2026-01..07 against LU.
Tier B = 40 zones/day, NMS radius 1 (3x3) over LU-clean cells (no LU fire in the 3x3 during t-6..t), ranked by p.
'post-gap' metrics (2026-10-23..12-10) are information only: the 2025-26 Test was spent by v3, and after 2026-11-02
LU has a single sensor (S-NPP ended, NOAA-21 not yet ingested).
Output: data/05_multimodal_fusion/g010/models_v5/{manifest.json, *.txt}
"""

from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402

RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v4screen_foldF5_lu"
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "models_v5"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
K = {"24h": 1, "48h": 2, "72h": 3}


def window(Y, k):
    W = np.zeros_like(Y)
    for j in range(1, k + 1):
        W[:-j] = np.maximum(W[:-j], Y[j:])
    return W


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ylu = np.load(LAB / "y_lu.npy")
    man = {"version": "v5-LU", "label": "LU = VIIRS all sensors (S-NPP+NOAA-20; NOAA-20+NOAA-21 after 2026-11-02), forest+wildland, conf n/h, type 0",
           "feature_store": "data/v5/cube/feat_lu (overlay) + data/v5/cube/v4feat_lu + simulated/real NWP (nwp_names) ",
           "ops_note": "nsens_plan_win = 2.0 in operations; fire-history features must be rebuilt daily from the LU label (NOAA-20 + NOAA-21 NRT)",
           "tier_b": {"zones_per_day": 40, "nms_radius_cells": 1, "clean_rule": "no LU fire in 3x3 during t-6..t"}, "windows": {}}
    for h, k in K.items():
        ra = pickle.loads((RUNS / f"A_new+cond_{h}.pkl").read_bytes())
        rb = pickle.loads((RUNS / f"A_new+y18_{h}.pkl").read_bytes())
        W = window(ylu, k)
        info = {"models": [], "rounds": [ra["rounds"], rb["rounds"]]}
        for r in (ra, rb):
            src = RUNS / "models" / f"{r['spec']['name']}.txt"
            shutil.copyfile(src, OUT / src.name)
            shutil.copyfile(src.with_suffix(".json"), OUT / src.with_suffix(".json").name)
            info["models"].append({"file": src.name, "n_features": len(r["names"])})
        tu = {kk: ra["parts"]["tune"][kk] for kk in ("t0", "cell")}
        p_tu = (ra["parts"]["tune"]["p"] + rb["parts"]["tune"]["p"]) / 2
        y_tu = W[tu["t0"].astype(int), tu["cell"].astype(int)] > 0
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_tu, y_tu)
        th = float(best_f1_threshold(y_tu, iso.predict(p_tu)))
        info["calibration"] = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
        info["tier_a_threshold_calibrated"] = th
        info["tune_pr_auc_lu"] = round(float(ap(y_tu, p_tu)), 4)
        ev = ra["parts"]["eval"]
        p_ev = (ev["p"] + rb["parts"]["eval"]["p"]) / 2
        y_ev = W[ev["t0"].astype(int), ev["cell"].astype(int)] > 0
        a = iso.predict(p_ev) >= th
        nd = len(np.unique(ev["t0"]))
        info["post_gap_info"] = {"pr_auc_lu": round(float(ap(y_ev, p_ev)), 4), "alerts_per_day": round(float(a.sum() / nd), 1),
                                 "precision": round(float((a & y_ev).sum() / max(a.sum(), 1)), 3),
                                 "recall": round(float((a & y_ev).sum() / max(y_ev.sum(), 1)), 3), "days": nd}
        man["windows"][h] = info
        print(h, {kk: v for kk, v in info.items() if kk not in ("calibration",)}, flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
