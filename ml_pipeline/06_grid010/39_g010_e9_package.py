"""Grid 0.1° E9 (v7) — blend for folds A, B, F5 and package of the production fold F5 (local CPU, ~2 min).

E9 = U-Net part: mean probability of 9 networks from 33_g010_arch_zoo_modal.py (main heads 24/48/72h only)
         unet (= u1) seeds 1..3,  unet:tol (u1 + 3x3-tolerant auxiliary heads) seeds 1..3,  m1s (ResSE + SPPF) seeds 1..3
     blended with L2 = mean(LightGBM U-cond, U-2018) exactly like v5U (25_g010_v5u_blend_build.py):
         p = sigmoid(a*logit(p_L2) + b*logit(p_U9) + c), logistic regression on the TUNE period only
Outputs
    runs_v4screen*/A_new+blendE9_{h}.pkl        run pickles (same format as A_new+blendU_{h}.pkl)
    g010_e9_blend_weights.json
    models_e9/                                  fold F5 package: 6 LightGBM, 9 nets (+ the F5 normalisation of u1, identical
                                                code / train days), e9_nets.py, manifest.json (blend, calibration, thresholds)
    g010_e9_package_report.json                 A/B cross-check vs 38_g010_v7_eval, F5 tune + post-gap (info) vs v5U
"""
from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
ZOO = G / "runs_v7"
OUT = G / "models_e9"
K = {"24h": 1, "48h": 2, "72h": 3}
DIRS = {"A": "runs_v4screen_foldA_lu", "B": "runs_v4screen_lu", "F5": "runs_v4screen_foldF5_lu"}
NETS = ["unet", "unet:s2", "unet:s3", "unet:tol", "unet:tol:s2", "unet:tol:s3", "m1s", "m1s:s2", "m1s:s3"]
E9_EVAL_NAME = "unetx3+m1sx3+unet:tolx3"  # name of the same ensemble in 38_g010_v7_eval.py


def window(Y, k):
    W = np.zeros_like(Y)
    for j in range(1, k + 1):
        W[:-j] = np.maximum(W[:-j], Y[j:])
    return W


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def best_f1_threshold(y, p):  # = 26_g010_v5u_package.best_f1_threshold
    o = np.argsort(-p, kind="stable")
    tp = np.cumsum(y[o])
    fp = np.cumsum(~y[o])
    f1 = 2 * tp / (tp + fp + y.sum())
    return p[o][int(np.argmax(f1))]


def zoo_name(spec: str, fold: str) -> str:
    return f"{spec.replace(':', '_')}_{fold}"


def mean_unet(fold: str) -> dict | None:
    fs = [ZOO / f"{zoo_name(s, fold)}.pkl" for s in NETS]
    if not all(f.is_file() for f in fs):
        return None
    rs = [pickle.loads(f.read_bytes()) for f in fs]
    e = {"dates_start": rs[0]["dates_start"], "runs": [{"spec": r["spec"], "best_tune_ap_mean": float(r["best_tune_ap_mean"]),
                                                       "epochs": len(r["history"]), "params": int(r["params"])} for r in rs]}
    for p in ("tune", "eval"):
        assert all((np.asarray(r[f"{p}_t0"]) == np.asarray(rs[0][f"{p}_t0"])).all() for r in rs), (fold, p)
        assert all(r["dates_start"] == rs[0]["dates_start"] for r in rs)
        e[f"{p}_t0"] = np.asarray(rs[0][f"{p}_t0"])
        e[f"{p}_p"] = np.mean([r[f"{p}_p"].astype(np.float32) for r in rs], axis=0)
    return e


def day_boot(y, pa, pb, t0, reps=500, seed=7):
    """paired day bootstrap of AP(a) - AP(b)"""
    days = np.unique(t0)
    idx = {d: np.flatnonzero(t0 == d) for d in days}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        r = np.concatenate([idx[d] for d in rng.choice(days, len(days))])
        out.append(ap(y[r], pa[r]) - ap(y[r], pb[r]))
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]


def main() -> None:
    ylu = np.load(LAB / "y_lu.npy")
    dates = pd.DatetimeIndex(np.load(ROOT / "data" / "v5" / "cube" / "feat_lu" / "dates.npy"))
    weights, report, U = {}, {"cross_check_vs_38": {}, "F5": {}}, {}
    for fold, d in DIRS.items():
        u = mean_unet(fold)
        if u is None:
            print(f"{fold}: the 9 runs are not all there -> skipped", flush=True)
            continue
        U[fold] = u
        off = int(dates.get_loc(pd.Timestamp(u["dates_start"])))
        for h, k in K.items():
            ra = pickle.loads((G / d / f"A_new+cond_{h}.pkl").read_bytes())["parts"]
            rb = pickle.loads((G / d / f"A_new+y18_{h}.pkl").read_bytes())["parts"]
            W = window(ylu, k)
            out = {"spec": {"name": f"A_new+blendE9_{h}", "blend": "L2(cond,y18)+mean(9 U-Nets: unet x3, unet:tol x3, m1s x3)"}, "parts": {}}
            feats = {}
            for part in ("tune", "eval"):
                t0, cell = ra[part]["t0"].astype(np.int64), ra[part]["cell"].astype(np.int64)
                pl = (ra[part]["p"] + rb[part]["p"]) / 2
                lut = np.full(len(dates) + 5, -1, np.int64)
                lut[u[f"{part}_t0"].astype(np.int64) + off] = np.arange(len(u[f"{part}_t0"]))
                rows = lut[t0]
                assert (rows >= 0).all(), (fold, h, part)
                pu = u[f"{part}_p"][rows, k - 1, cell].astype(np.float64)
                feats[part] = (t0, cell, pl, pu)
            t0, cell, pl, pu = feats["tune"]
            y = (W[t0, cell] > 0).astype(np.int8)
            lr = LogisticRegression(C=1.0, max_iter=500).fit(np.column_stack([logit(pl), logit(pu)]), y)
            weights[f"{fold}_{h}"] = {"a_lgb": float(lr.coef_[0][0]), "b_unet": float(lr.coef_[0][1]), "c": float(lr.intercept_[0])}
            for part, (t0, cell, pl, pu) in feats.items():
                out["parts"][part] = {"t0": t0.astype(np.int32), "cell": cell.astype(np.int16),
                                      "p": lr.predict_proba(np.column_stack([logit(pl), logit(pu)]))[:, 1].astype(np.float32),
                                      "p_unet": pu.astype(np.float32), "y": (W[t0, cell] > 0).astype(np.int8)}
            (G / d / f"A_new+blendE9_{h}.pkl").write_bytes(pickle.dumps(out))
            ev = out["parts"]["eval"]
            pr = round(float(ap(ev["y"], ev["p"])), 4)
            msg = f"{fold} {h} weights {[round(v, 4) for v in weights[f'{fold}_{h}'].values()]} eval PR {pr}"
            j38 = G / f"g010_v7_eval_{fold}_{h}.json"
            if fold in ("A", "B") and j38.is_file():
                ref = json.loads(j38.read_text(encoding="utf-8"))["metrics"].get(E9_EVAL_NAME, {}).get("pr_all")
                report["cross_check_vs_38"][f"{fold}_{h}"] = {"pr_all_here": pr, "pr_all_38": ref}
                msg += f" | 38_v7_eval {ref}"
            print(msg, flush=True)
    (G / "g010_e9_blend_weights.json").write_text(json.dumps(weights, indent=1), encoding="utf-8")
    if "F5" not in U:
        (G / "g010_e9_package_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return
    package(weights, U["F5"], report)


def package(weights: dict, u: dict, report: dict) -> None:
    import torch

    runs = G / DIRS["F5"]
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    # ---- the 9 nets, each with the F5 normalisation (u1 F5 = same code, same train days 2012-03..2025-12, every 7th day)
    u1 = torch.load(G / "runs_unet" / "u1_F5.pt", map_location="cpu", weights_only=False)
    nets = []
    for spec, info in zip(NETS, u["runs"]):
        ck = torch.load(ZOO / f"{zoo_name(spec, 'F5')}.pt", map_location="cpu", weights_only=False)
        o = ck["opts"]
        assert int(ck["cin"]) == int(u1["cin"]) and o["fs"] == 0 and not o["ob"] and not o["cm"], spec
        nout = 6 if o["tol"] else 3
        fn = f"{zoo_name(spec, 'F5')}.pt"
        torch.save({"state": ck["state"], "arch": o["arch"], "nout": nout, "spec": spec, "opts": o, "cin": int(ck["cin"]),
                    "mu": u1["mu"], "sd": u1["sd"], "cl_mu": u1["cl_mu"], "cl_sd": u1["cl_sd"], "raster": u1["raster"]}, OUT / fn)
        nets.append({"file": fn, "spec": spec, "arch": o["arch"], "seed": o["seed"], "tol_aux_heads": bool(o["tol"]), "nout": nout,
                     "best_tune_ap_mean": round(info["best_tune_ap_mean"], 4), "epochs": info["epochs"], "params_M": round(info["params"] / 1e6, 2)})
    shutil.copyfile(ROOT / "ml_pipeline" / "06_grid010" / "e9_nets.py", OUT / "e9_nets.py")
    man = {"version": "E9 (v7)", "label": "LU (VIIRS all sensors, forest+wildland)",
           "unet_ensemble": nets, "unet_combine": "mean of sigmoid(outputs[:3]) over the 9 nets (main heads 24/48/72h)",
           "unet_inputs": "data/v5/unet/meta.json (85 day channels, 32 static, simulated forecast t0+1..3, LOYO fire climatology, doy, land mask); "
                          "normalisation (mu, sd, cl_mu, cl_sd) of fold F5 stored in every .pt",
           "tier_b": {"zones_per_day": 40, "nms_radius_cells": 1}, "windows": {}}
    for h, k in K.items():
        ra, rb = (pickle.loads((runs / f"A_new+{m}_{h}.pkl").read_bytes()) for m in ("cond", "y18"))
        e9 = pickle.loads((runs / f"A_new+blendE9_{h}.pkl").read_bytes())["parts"]
        v5u = pickle.loads((runs / f"A_new+blendU_{h}.pkl").read_bytes())["parts"]
        for r in (ra, rb):
            src = runs / "models" / f"{r['spec']['name']}.txt"
            shutil.copyfile(src, OUT / src.name)
            shutil.copyfile(src.with_suffix(".json"), OUT / src.with_suffix(".json").name)
        tu, ev = e9["tune"], e9["eval"]
        for part in ("tune", "eval"):  # same rows, same label as the stored v5U run
            assert (v5u[part]["t0"] == e9[part]["t0"]).all() and (v5u[part]["cell"] == e9[part]["cell"]).all()
            report.setdefault("F5", {}).setdefault("label_mismatch_vs_v5U_run", {})[f"{h}_{part}"] = int((v5u[part]["y"] != e9[part]["y"]).sum())
        y_tu, y_ev = tu["y"].astype(bool), ev["y"].astype(bool)
        pl = (ra["parts"]["tune"]["p"] + rb["parts"]["tune"]["p"]) / 2
        iso_l = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pl, y_tu)
        al = iso_l.predict(pl) >= best_f1_threshold(y_tu, iso_l.predict(pl))
        fp_ref = int((al & ~y_tu).sum())
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tu["p"], y_tu)
        th_f1 = float(best_f1_threshold(y_tu, iso.predict(tu["p"])))
        o = np.argsort(-tu["p"], kind="stable")
        i = max(int(np.searchsorted(np.cumsum(~y_tu[o]), fp_ref, side="right")) - 1, 0)
        th_fp_raw = float(tu["p"][o][i])
        info = {"blend": weights[f"F5_{h}"], "lgb_models": [f"A_new+cond_{h}.txt", f"A_new+y18_{h}.txt"],
                "calibration": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
                "threshold_f1_calibrated": th_f1, "threshold_fp_v5_raw_blend": th_fp_raw,
                "tune_pr_auc_lu": {"E9": round(float(ap(y_tu, tu["p"])), 4), "v5U": round(float(ap(y_tu, v5u["tune"]["p"])), 4),
                                   "U9_alone": round(float(ap(y_tu, tu["p_unet"])), 4), "v5_lgb_only": round(float(ap(y_tu, pl)), 4)}}
        nd = len(np.unique(ev["t0"]))
        pe = (ra["parts"]["eval"]["p"] + rb["parts"]["eval"]["p"]) / 2
        man_v5u = json.loads((G / "models_v5u" / "manifest.json").read_text(encoding="utf-8"))["windows"][h]

        def ops(p, cal_x, cal_y, t_f1, t_fp):
            a_f1 = np.interp(p, cal_x, cal_y) >= t_f1
            a_fp = p >= t_fp
            res = {}
            for nm, a in (("f1", a_f1), ("fp_v5", a_fp)):
                tp, fp = int((a & y_ev).sum()), int((a & ~y_ev).sum())
                res[nm] = {"alerts_day": round(float(a.sum() / nd), 1), "tp": tp, "fp": fp, "precision": round(tp / max(tp + fp, 1), 4),
                           "recall": round(tp / max(int(y_ev.sum()), 1), 4)}
            return res

        info["post_gap_info"] = {"days": nd, "fire_cell_days": int(y_ev.sum()),
                                 "pr_auc_lu": {"E9": round(float(ap(y_ev, ev["p"])), 4), "v5U": round(float(ap(y_ev, v5u["eval"]["p"])), 4),
                                               "U9_alone": round(float(ap(y_ev, ev["p_unet"])), 4), "v5_lgb_only": round(float(ap(y_ev, pe)), 4)},
                                 "delta_pr_E9_minus_v5U_ci95": day_boot(y_ev, ev["p"].astype(np.float64), v5u["eval"]["p"].astype(np.float64), ev["t0"]),
                                 "E9": ops(ev["p"], info["calibration"]["x"], info["calibration"]["y"], th_f1, th_fp_raw),
                                 "v5U": ops(v5u["eval"]["p"], man_v5u["calibration"]["x"], man_v5u["calibration"]["y"],
                                            man_v5u["threshold_f1_calibrated"], man_v5u["threshold_fp_v5_raw_blend"])}
        man["windows"][h] = info
        report["F5"][h] = {kk: v for kk, v in info.items() if kk != "calibration"}
        print(h, json.dumps(report["F5"][h]), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    (G / "g010_e9_package_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
