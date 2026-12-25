"""Grid 0.1° X5s (v8) — blend for folds A, B, F5 and package of the production fold F5 (local CPU, ~3 min).

X5s = E9 + the GNN family, stacked (reports/GRID010_V8_X1_X5_REPORT.md section 4):
    p_L2  = mean(LightGBM U-cond, U-2018)                                   = v5U / E9
    p_U9  = mean of the 9 E9 nets (runs_v7: unet x3, unet:tol x3, m1s x3)   = E9
    p_G3  = mean of 3 GNN seeds (runs_v8: gnn, gnn:s2, gnn:s3; 48_g010_v8_zoo_modal.py, X2)
    p     = sigmoid(a*logit(p_L2) + b*logit(p_U9) + g*logit(p_G3) + c)    logistic regression on the TUNE period only
Outputs
    runs_v4screen*/A_new+blendX5s_{h}.pkl       run pickles (same format as A_new+blendE9_{h}.pkl, + p_unet9 / p_gnn)
    g010_x5s_blend_weights.json
    models_x5s/                                 fold F5 package = models_e9 (6 LightGBM, 9 nets, e9_nets.py) + 3 GNN
                                                (with the F5 normalisation of u1: same input code, same train days),
                                                x5s_nets.py, manifest.json (blend, calibration, thresholds)
    g010_x5s_package_report.json                A/B cross-check vs 49_g010_v8_eval (X5s), F5 tune + post-gap (info) vs E9 / v5U
models_e9/ and shared/ are not touched.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
UNET = ROOT / "data" / "v5" / "unet"
V7, V8 = G / "runs_v7", G / "runs_v8"
E9PKG, OUT = G / "models_e9", G / "models_x5s"
K = {"24h": 1, "48h": 2, "72h": 3}
DIRS = {"A": "runs_v4screen_foldA_lu", "B": "runs_v4screen_lu", "F5": "runs_v4screen_foldF5_lu"}
NETS9 = ["unet", "unet:s2", "unet:s3", "unet:tol", "unet:tol:s2", "unet:tol:s3", "m1s", "m1s:s2", "m1s:s3"]
GNNS = ["gnn", "gnn:s2", "gnn:s3"]


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


e9p = _mod("e9p", "39_g010_e9_package.py")  # window, logit, best_f1_threshold, day_boot, zoo_name (same helpers as E9)


def mean_runs(d: Path, specs: list[str], fold: str) -> dict | None:
    fs = [d / f"{e9p.zoo_name(s, fold)}.pkl" for s in specs]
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


def on_rows(u: dict, part: str, t0, cell, k: int, off: int) -> np.ndarray:
    lut = np.full(int(t0.max()) + 10, -1, np.int64)
    tt = u[f"{part}_t0"].astype(np.int64) + off
    lut[tt[tt < len(lut)]] = np.arange(len(tt))[tt < len(lut)]
    rows = lut[t0]
    assert (rows >= 0).all(), part
    return u[f"{part}_p"][rows, k - 1, cell].astype(np.float64)


def main() -> None:
    ylu = np.load(LAB / "y_lu.npy")
    dates = pd.DatetimeIndex(np.load(ROOT / "data" / "v5" / "cube" / "feat_lu" / "dates.npy"))
    weights, report, US = {}, {"cross_check_vs_49": {}, "F5": {}}, {}
    for fold, d in DIRS.items():
        u9, g3 = mean_runs(V7, NETS9, fold), mean_runs(V8, GNNS, fold)
        if u9 is None or g3 is None:
            print(f"{fold}: runs missing (U9 {u9 is not None}, G3 {g3 is not None}) -> skipped", flush=True)
            continue
        US[fold] = (u9, g3)
        assert u9["dates_start"] == g3["dates_start"]
        off = int(dates.get_loc(pd.Timestamp(u9["dates_start"])))
        j49 = G / f"g010_v8_eval_{fold}.json"
        ref49 = json.loads(j49.read_text(encoding="utf-8"))["windows"] if fold in ("A", "B") and j49.is_file() else {}
        for h, k in K.items():
            ra = pickle.loads((G / d / f"A_new+cond_{h}.pkl").read_bytes())["parts"]
            rb = pickle.loads((G / d / f"A_new+y18_{h}.pkl").read_bytes())["parts"]
            W = e9p.window(ylu, k)
            out = {"spec": {"name": f"A_new+blendX5s_{h}", "blend": "stacked: L2(cond,y18) + mean(9 E9 nets) + mean(3 GNN seeds)"}, "parts": {}}
            cols = {}
            for part in ("tune", "eval"):
                t0, cell = ra[part]["t0"].astype(np.int64), ra[part]["cell"].astype(np.int64)
                assert (rb[part]["t0"] == ra[part]["t0"]).all() and (rb[part]["cell"] == ra[part]["cell"]).all()
                pl = (ra[part]["p"].astype(np.float64) + rb[part]["p"].astype(np.float64)) / 2
                cols[part] = (t0, cell, pl, on_rows(u9, part, t0, cell, k, off), on_rows(g3, part, t0, cell, k, off))
            X = {p: np.column_stack([e9p.logit(c) for c in cols[p][2:]]) for p in cols}
            t0, cell = cols["tune"][:2]
            y = (W[t0, cell] > 0).astype(np.int8)
            lr = LogisticRegression(C=1.0, max_iter=500).fit(X["tune"], y)
            weights[f"{fold}_{h}"] = {"a_lgb": float(lr.coef_[0][0]), "b_unet9": float(lr.coef_[0][1]), "g_gnn": float(lr.coef_[0][2]),
                                      "c": float(lr.intercept_[0])}
            for part, (t0, cell, pl, pu, pg) in cols.items():
                out["parts"][part] = {"t0": t0.astype(np.int32), "cell": cell.astype(np.int16), "p": lr.predict_proba(X[part])[:, 1].astype(np.float32),
                                      "p_lgb": pl.astype(np.float32), "p_unet9": pu.astype(np.float32), "p_gnn": pg.astype(np.float32),
                                      "y": (W[t0, cell] > 0).astype(np.int8)}
            (G / d / f"A_new+blendX5s_{h}.pkl").write_bytes(pickle.dumps(out))
            ev = out["parts"]["eval"]
            pr = round(float(ap(ev["y"], ev["p"])), 4)
            msg = f"{fold} {h} weights {[round(v, 4) for v in weights[f'{fold}_{h}'].values()]} eval PR {pr}"
            if h in ref49:
                r49 = ref49[h]["metrics"].get("X5s", {}).get("pr_all")
                report["cross_check_vs_49"][f"{fold}_{h}"] = {"pr_all_here": pr, "pr_all_49": r49}
                msg += f" | 49_v8_eval {r49}"
            print(msg, flush=True)
    (G / "g010_x5s_blend_weights.json").write_text(json.dumps(weights, indent=1), encoding="utf-8")
    if "F5" in US:
        package(weights, US["F5"][1], report)
    (G / "g010_x5s_package_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


def package(weights: dict, g3: dict, report: dict) -> None:
    import sys

    import torch

    sys.path.insert(0, str(HERE))
    import x5s_nets

    runs = G / DIRS["F5"]
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(E9PKG, OUT, ignore=shutil.ignore_patterns("manifest.json", "__pycache__"))  # 6 LightGBM, 9 nets, e9_nets.py
    man9 = json.loads((E9PKG / "manifest.json").read_text(encoding="utf-8"))
    # ---- the 3 GNN nets with the F5 normalisation (u1 F5 = same input code, same train days 2012-03..2025-12, every 7th day)
    u1 = torch.load(G / "runs_unet" / "u1_F5.pt", map_location="cpu", weights_only=False)
    meta = json.loads((UNET / "meta.json").read_text(encoding="utf-8"))
    rz = np.load(UNET / "raster.npz")
    gb = x5s_nets.graph_buffers(rz["i"], rz["j"], int(rz["shape"][0]), int(rz["shape"][1]), np.load(UNET / "X_static.npy"), meta["static_names"])
    H, W = (int(v) for v in u1["raster"])
    pix = rz["i"] * W + rz["j"]
    gnets = []
    for spec, info in zip(GNNS, g3["runs"]):
        ck = torch.load(V8 / f"{e9p.zoo_name(spec, 'F5')}.pt", map_location="cpu", weights_only=False)
        o = ck["opts"]
        assert int(ck["cin"]) == int(u1["cin"]) and o["arch"] == "gnn" and o["fs"] == 0 and not (o["ob"] or o["cm"] or o["tol"] or o["nowind"]), spec
        for kk in x5s_nets.GRAPH_KEYS:  # the stored graph is the one rebuilt from the raster + static table
            assert torch.allclose(gb[kk].float(), ck["state"][kk].float().cpu(), atol=1e-5), (spec, kk)
        x5s_nets.build_gnn({kk: v.cpu() for kk, v in ck["state"].items()}, int(ck["cin"]), 3, pix, H, W)  # strict load check
        fn = f"{e9p.zoo_name(spec, 'F5')}.pt"
        torch.save({"state": {kk: v.cpu() for kk, v in ck["state"].items()}, "arch": "gnn", "nout": 3, "spec": spec, "opts": o, "cin": int(ck["cin"]),
                    "mu": u1["mu"], "sd": u1["sd"], "cl_mu": u1["cl_mu"], "cl_sd": u1["cl_sd"], "raster": u1["raster"],
                    "wind_channels": ["u13", "v13"]}, OUT / fn)
        gnets.append({"file": fn, "spec": spec, "arch": "gnn", "seed": o["seed"], "nout": 3, "best_tune_ap_mean": round(info["best_tune_ap_mean"], 4),
                      "epochs": info["epochs"], "params_M": round(info["params"] / 1e6, 2)})
    shutil.copyfile(HERE / "x5s_nets.py", OUT / "x5s_nets.py")
    man = {"version": "X5s (v8)", "label": man9["label"], "unet_ensemble": man9["unet_ensemble"], "unet_combine": man9["unet_combine"],
           "gnn_ensemble": gnets,
           "gnn_combine": "mean of sigmoid(outputs[:3]) over the 3 GNN seeds; input = the same 141-channel raster as the U-Nets "
                          "+ raw 13:00 wind (u13, v13 day channels, m/s, fp16 round trip) at t0",
           "unet_inputs": man9["unet_inputs"], "tier_b": man9["tier_b"],
           "blend": "p = sigmoid(a_lgb*logit(p_L2) + b_unet9*logit(p_U9) + g_gnn*logit(p_G3) + c), fitted on the tune period 2026-01..07",
           "windows": {}}
    for h in K:
        ra, rb = (pickle.loads((runs / f"A_new+{m}_{h}.pkl").read_bytes()) for m in ("cond", "y18"))
        x5 = pickle.loads((runs / f"A_new+blendX5s_{h}.pkl").read_bytes())["parts"]
        e9 = pickle.loads((runs / f"A_new+blendE9_{h}.pkl").read_bytes())["parts"]
        v5u = pickle.loads((runs / f"A_new+blendU_{h}.pkl").read_bytes())["parts"]
        for part in ("tune", "eval"):  # same rows, same label as the stored E9 run
            assert (e9[part]["t0"] == x5[part]["t0"]).all() and (e9[part]["cell"] == x5[part]["cell"]).all()
            assert (e9[part]["y"] == x5[part]["y"]).all(), (h, part)
        tu, ev = x5["tune"], x5["eval"]
        y_tu, y_ev = tu["y"].astype(bool), ev["y"].astype(bool)
        pl = tu["p_lgb"].astype(np.float64)
        iso_l = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pl, y_tu)
        al = iso_l.predict(pl) >= e9p.best_f1_threshold(y_tu, iso_l.predict(pl))
        fp_ref = int((al & ~y_tu).sum())
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tu["p"], y_tu)
        th_f1 = float(e9p.best_f1_threshold(y_tu, iso.predict(tu["p"])))
        o = np.argsort(-tu["p"], kind="stable")
        i = max(int(np.searchsorted(np.cumsum(~y_tu[o]), fp_ref, side="right")) - 1, 0)
        th_fp_raw = float(tu["p"][o][i])
        info = {"blend": weights[f"F5_{h}"], "lgb_models": man9["windows"][h]["lgb_models"],
                "calibration": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
                "threshold_f1_calibrated": th_f1, "threshold_fp_v5_raw_blend": th_fp_raw,
                "tune_pr_auc_lu": {"X5s": round(float(ap(y_tu, tu["p"])), 4), "E9": round(float(ap(y_tu, e9["tune"]["p"])), 4),
                                   "v5U": round(float(ap(y_tu, v5u["tune"]["p"])), 4), "U9_alone": round(float(ap(y_tu, tu["p_unet9"])), 4),
                                   "G3_alone": round(float(ap(y_tu, tu["p_gnn"])), 4), "v5_lgb_only": round(float(ap(y_tu, pl)), 4)}}
        nd = len(np.unique(ev["t0"]))
        m9 = man9["windows"][h]

        def ops(p, cal_x, cal_y, t_f1, t_fp):
            res = {}
            for nm, a in (("f1", np.interp(p, cal_x, cal_y) >= t_f1), ("fp_v5", p >= t_fp)):
                tp, fp = int((a & y_ev).sum()), int((a & ~y_ev).sum())
                res[nm] = {"alerts_day": round(float(a.sum() / nd), 1), "tp": tp, "fp": fp, "precision": round(tp / max(tp + fp, 1), 4),
                           "recall": round(tp / max(int(y_ev.sum()), 1), 4)}
            return res

        info["post_gap_info"] = {"days": nd, "fire_cell_days": int(y_ev.sum()),
                                 "pr_auc_lu": {"X5s": round(float(ap(y_ev, ev["p"])), 4), "E9": round(float(ap(y_ev, e9["eval"]["p"])), 4),
                                               "v5U": round(float(ap(y_ev, v5u["eval"]["p"])), 4), "U9_alone": round(float(ap(y_ev, ev["p_unet9"])), 4),
                                               "G3_alone": round(float(ap(y_ev, ev["p_gnn"])), 4)},
                                 "delta_pr_X5s_minus_E9_ci95": e9p.day_boot(y_ev, ev["p"].astype(np.float64), e9["eval"]["p"].astype(np.float64), ev["t0"]),
                                 "X5s": ops(ev["p"], info["calibration"]["x"], info["calibration"]["y"], th_f1, th_fp_raw),
                                 "E9": ops(e9["eval"]["p"], m9["calibration"]["x"], m9["calibration"]["y"], m9["threshold_f1_calibrated"],
                                           m9["threshold_fp_v5_raw_blend"])}
        man["windows"][h] = info
        report["F5"][h] = {kk: v for kk, v in info.items() if kk != "calibration"}
        print(h, json.dumps(report["F5"][h]), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
