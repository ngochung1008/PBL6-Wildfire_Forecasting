"""Grid 0.1° v5U — package the production blend (LightGBM L2 + U-Net), local CPU.

Per window: p = sigmoid(a*logit(mean(LGB U-cond, LGB U-2018)) + b*logit(U-Net) + c)  (weights: tune 2026-01..07)
Operating points on the tune period (LU truth):
  f1      : isotonic calibration + national F1 threshold
  fp_v5   : same number of false alarms as the LightGBM-only v5 at its F1 point (more true alarms, same false alarms)
Output: data/05_multimodal_fusion/g010/models_v5u/ (LightGBM text models, U-Net weights, manifest.json)
"""

from __future__ import annotations

import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402

G = ROOT / "data" / "05_multimodal_fusion" / "g010"
RUNS = G / "runs_v4screen_foldF5_lu"
OUT = G / "models_v5u"
K = {"24h": 1, "48h": 2, "72h": 3}


def main(tag: str = "u1") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w = json.loads((G / "g010_v5u_blend_weights.json").read_text(encoding="utf-8"))
    shutil.copyfile(G / "runs_unet" / f"{tag}_F5.pt", OUT / f"unet_{tag}_F5.pt")
    shutil.copyfile(ROOT / "ml_pipeline" / "06_grid010" / "23_g010_v5_unet_modal.py", OUT / "unet_model_definition.py")
    man = {"version": "v5U", "label": "LU (VIIRS all sensors, forest+wildland)", "unet": f"unet_{tag}_F5.pt",
           "unet_inputs": "data/v5/unet/meta.json (85 day channels, 32 static, simulated forecast t0+1..3, LOYO fire climatology, doy, land mask)",
           "tier_b": {"zones_per_day": 40, "nms_radius_cells": 1}, "windows": {}}
    for h, k in K.items():
        ra, rb = (pickle.loads((RUNS / f"A_new+{m}_{h}.pkl").read_bytes()) for m in ("cond", "y18"))
        bl = pickle.loads((RUNS / f"A_new+blendU_{h}.pkl").read_bytes())["parts"]
        for r in (ra, rb):
            src = RUNS / "models" / f"{r['spec']['name']}.txt"
            shutil.copyfile(src, OUT / src.name)
            shutil.copyfile(src.with_suffix(".json"), OUT / src.with_suffix(".json").name)
        tu, ev = bl["tune"], bl["eval"]
        y_tu, y_ev = tu["y"].astype(bool), ev["y"].astype(bool)
        # LightGBM-only v5 reference on the tune period -> its false-alarm count at the F1 point
        pl = (ra["parts"]["tune"]["p"] + rb["parts"]["tune"]["p"]) / 2
        iso_l = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pl, y_tu)
        al = iso_l.predict(pl) >= best_f1_threshold(y_tu, iso_l.predict(pl))
        fp_ref = int((al & ~y_tu).sum())
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tu["p"], y_tu)
        th_f1 = float(best_f1_threshold(y_tu, iso.predict(tu["p"])))
        o = np.argsort(-tu["p"], kind="stable")
        i = max(int(np.searchsorted(np.cumsum(~y_tu[o]), fp_ref, side="right")) - 1, 0)
        th_fp_raw = float(tu["p"][o][i])
        info = {"blend": w[f"F5_{h}"], "lgb_models": [f"A_new+cond_{h}.txt", f"A_new+y18_{h}.txt"],
                "calibration": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
                "threshold_f1_calibrated": th_f1, "threshold_fp_v5_raw_blend": th_fp_raw,
                "tune_pr_auc_lu": {"v5U": round(float(ap(y_tu, tu["p"])), 4), "v5_lgb_only": round(float(ap(y_tu, pl)), 4)}}
        nd = len(np.unique(ev["t0"]))
        pe = (ra["parts"]["eval"]["p"] + rb["parts"]["eval"]["p"]) / 2
        a_f1 = iso.predict(ev["p"]) >= th_f1
        a_fp = ev["p"] >= th_fp_raw
        info["post_gap_info"] = {"days": nd, "pr_auc_lu": {"v5U": round(float(ap(y_ev, ev["p"])), 4), "v5_lgb_only": round(float(ap(y_ev, pe)), 4)},
                                 "f1": {"alerts_day": round(float(a_f1.sum() / nd), 1), "tp": int((a_f1 & y_ev).sum()), "fp": int((a_f1 & ~y_ev).sum())},
                                 "fp_v5": {"alerts_day": round(float(a_fp.sum() / nd), 1), "tp": int((a_fp & y_ev).sum()), "fp": int((a_fp & ~y_ev).sum())}}
        man["windows"][h] = info
        print(h, {kk: v for kk, v in info.items() if kk != "calibration"}, flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
