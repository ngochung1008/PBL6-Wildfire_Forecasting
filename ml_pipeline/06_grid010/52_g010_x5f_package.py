"""Grid 0.1° X5f (v8) — blend for folds A, B, F5 and package of the production fold F5 (local CPU, ~1 min).

X5f = E9 + the GNN family, family-equal (reports/GRID010_V8_X1_X5_REPORT.md section 4; 49_g010_v8_eval.py 'X5f'):
    p_N12 = mean of the 4 net families (unet x3, unet:tol x3, m1s x3, gnn x3) = mean of the 12 nets = 0.75 p_U9 + 0.25 p_G3
    p     = sigmoid(a*logit(p_L2) + b*logit(p_N12) + c)          logistic regression on the TUNE period only (as E9)
The component scores (p_lgb, p_unet9, p_gnn) are those of the X5s run pickles (50_g010_x5s_package.py), same rows.
Outputs
    runs_v4screen*/A_new+blendX5f_{h}.pkl       run pickles (same format as A_new+blendX5s_{h}.pkl)
    g010_x5f_blend_weights.json
    models_x5f/                                 fold F5 package = models_x5s (6 LightGBM, 9 U-Nets, 3 GNN, code) + X5f manifest
    g010_x5f_package_report.json                A/B cross-check vs 49_g010_v8_eval (X5f), F5 tune + post-gap (info)
models_e9/, models_x5s/ and shared/ are not touched.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
X5SPKG, OUT = G / "models_x5s", G / "models_x5f"
K = {"24h": 1, "48h": 2, "72h": 3}
DIRS = {"A": "runs_v4screen_foldA_lu", "B": "runs_v4screen_lu", "F5": "runs_v4screen_foldF5_lu"}
W_U9, W_G3 = 9 / 12, 3 / 12  # mean of 12 nets = family-equal mean of the 4 families (3 seeds each)


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


e9p = _mod("e9p", "39_g010_e9_package.py")  # logit, best_f1_threshold, day_boot


def nets12(pu, pg):
    return W_U9 * np.asarray(pu, np.float64) + W_G3 * np.asarray(pg, np.float64)


def main() -> None:
    weights, report = {}, {"cross_check_vs_49": {}, "F5": {}}
    for fold, d in DIRS.items():
        j49 = G / f"g010_v8_eval_{fold}.json"
        ref49 = json.loads(j49.read_text(encoding="utf-8"))["windows"] if fold in ("A", "B") and j49.is_file() else {}
        for h in K:
            x5 = pickle.loads((G / d / f"A_new+blendX5s_{h}.pkl").read_bytes())["parts"]
            X = {p: np.column_stack([e9p.logit(x5[p]["p_lgb"]), e9p.logit(nets12(x5[p]["p_unet9"], x5[p]["p_gnn"]))]) for p in ("tune", "eval")}
            lr = LogisticRegression(C=1.0, max_iter=500).fit(X["tune"], x5["tune"]["y"])
            weights[f"{fold}_{h}"] = {"a_lgb": float(lr.coef_[0][0]), "b_nets12": float(lr.coef_[0][1]), "c": float(lr.intercept_[0])}
            out = {"spec": {"name": f"A_new+blendX5f_{h}", "blend": "L2(cond,y18) + mean of 12 nets (9 E9 nets + 3 GNN seeds)"}, "parts": {}}
            for p in ("tune", "eval"):
                out["parts"][p] = {kk: x5[p][kk] for kk in ("t0", "cell", "p_lgb", "p_unet9", "p_gnn", "y")}
                out["parts"][p]["p"] = lr.predict_proba(X[p])[:, 1].astype(np.float32)
            (G / d / f"A_new+blendX5f_{h}.pkl").write_bytes(pickle.dumps(out))
            ev = out["parts"]["eval"]
            pr = round(float(ap(ev["y"], ev["p"])), 4)
            msg = f"{fold} {h} weights {[round(v, 4) for v in weights[f'{fold}_{h}'].values()]} eval PR {pr}"
            if h in ref49:
                r49 = ref49[h]["metrics"].get("X5f", {}).get("pr_all")
                report["cross_check_vs_49"][f"{fold}_{h}"] = {"pr_all_here": pr, "pr_all_49": r49}
                msg += f" | 49_v8_eval {r49}"
            print(msg, flush=True)
    (G / "g010_x5f_blend_weights.json").write_text(json.dumps(weights, indent=1), encoding="utf-8")
    package(weights, report)
    (G / "g010_x5f_package_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


def package(weights: dict, report: dict) -> None:
    runs = G / DIRS["F5"]
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(X5SPKG, OUT, ignore=shutil.ignore_patterns("manifest.json", "__pycache__"))  # 6 LightGBM, 9 U-Nets, 3 GNN, code
    m5 = json.loads((X5SPKG / "manifest.json").read_text(encoding="utf-8"))
    man = {"version": "X5f (v8)", "label": m5["label"], "unet_ensemble": m5["unet_ensemble"], "unet_combine": m5["unet_combine"],
           "gnn_ensemble": m5["gnn_ensemble"], "gnn_combine": m5["gnn_combine"], "unet_inputs": m5["unet_inputs"], "tier_b": m5["tier_b"],
           "nets_combine": "p_N12 = (9 * p_U9 + 3 * p_G3) / 12 = mean of the 12 nets (family-equal: 4 families x 3 seeds)",
           "blend": "p = sigmoid(a_lgb*logit(p_L2) + b_nets12*logit(p_N12) + c), fitted on the tune period 2026-01..07",
           "windows": {}}
    for h in K:
        x5f = pickle.loads((runs / f"A_new+blendX5f_{h}.pkl").read_bytes())["parts"]
        x5s = pickle.loads((runs / f"A_new+blendX5s_{h}.pkl").read_bytes())["parts"]
        e9 = pickle.loads((runs / f"A_new+blendE9_{h}.pkl").read_bytes())["parts"]
        tu, ev = x5f["tune"], x5f["eval"]
        y_tu, y_ev = tu["y"].astype(bool), ev["y"].astype(bool)
        pl = tu["p_lgb"].astype(np.float64)  # fp threshold reference = v5 (L2 alone) at its F1 point, as E9 / X5s
        iso_l = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pl, y_tu)
        al = iso_l.predict(pl) >= e9p.best_f1_threshold(y_tu, iso_l.predict(pl))
        fp_ref = int((al & ~y_tu).sum())
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tu["p"], y_tu)
        th_f1 = float(e9p.best_f1_threshold(y_tu, iso.predict(tu["p"])))
        o = np.argsort(-tu["p"], kind="stable")
        i = max(int(np.searchsorted(np.cumsum(~y_tu[o]), fp_ref, side="right")) - 1, 0)
        th_fp_raw = float(tu["p"][o][i])
        w5 = m5["windows"][h]
        info = {"blend": weights[f"F5_{h}"], "lgb_models": w5["lgb_models"],
                "calibration": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
                "threshold_f1_calibrated": th_f1, "threshold_fp_v5_raw_blend": th_fp_raw,
                "tune_pr_auc_lu": {"X5f": round(float(ap(y_tu, tu["p"])), 4), "X5s": round(float(ap(y_tu, x5s["tune"]["p"])), 4),
                                   "E9": round(float(ap(y_tu, e9["tune"]["p"])), 4), "N12_alone": round(float(ap(y_tu, nets12(tu["p_unet9"], tu["p_gnn"]))), 4)},
                "post_gap_info": {"days": int(len(np.unique(ev["t0"]))), "fire_cell_days": int(y_ev.sum()),
                                  "pr_auc_lu": {"X5f": round(float(ap(y_ev, ev["p"])), 4), "X5s": round(float(ap(y_ev, x5s["eval"]["p"])), 4),
                                                "E9": round(float(ap(y_ev, e9["eval"]["p"])), 4)},
                                  "delta_pr_X5f_minus_E9_ci95": e9p.day_boot(y_ev, ev["p"].astype(np.float64), e9["eval"]["p"].astype(np.float64), ev["t0"]),
                                  "delta_pr_X5f_minus_X5s_ci95": e9p.day_boot(y_ev, ev["p"].astype(np.float64), x5s["eval"]["p"].astype(np.float64), ev["t0"])}}
        man["windows"][h] = info
        report["F5"][h] = {kk: v for kk, v in info.items() if kk != "calibration"}
        print(h, json.dumps(report["F5"][h]), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
