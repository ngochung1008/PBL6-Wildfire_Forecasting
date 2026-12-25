"""Grid 0.1° v5 — more true alarms for (almost) the same false alarms: LightGBM bagging and the U-Net blend (local CPU).

Candidates (per fold A/B and window 24/48/72h, all on the same eval rows, truth = LU):
  L2      current v5: mean of LightGBM U-cond + U-2018                       (reference)
  L4      bag of 4: L2 members + their seed-1 twins (other negatives / NWP-noise draw / LightGBM seed)
  L2+U    logistic blend of logit(L2) and logit(U-Net), weights fitted on the TUNE year only
  L4+U    same with L4
KPIs (paired day bootstrap, 200 reps):
  dTP@FP  : true alarms at the reference's false-alarm count (reference alarms = isotonic + F1 threshold from the tune year)
  dFP@TP  : false alarms needed to reach the reference's true-alarm count
  dPR     : PR-AUC on LU
  operating: alarms/day, TP, FP, precision, recall at each candidate's own tune-year F1 threshold (no peeking at eval)
Pre-registered acceptance over L2: dTP@FP CI-low > 0 on BOTH folds at >= 2 of 3 windows, and dPR CI-low > 0 on both folds.
Output: data/05_multimodal_fusion/g010/g010_v5_blend_eval.json
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402

G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
OUT = G / "g010_v5_blend_eval.json"
K = {"24h": 1, "48h": 2, "72h": 3}
REPS = 200


def window(Y, k):
    W = np.zeros_like(Y)
    for j in range(1, k + 1):
        W[:-j] = np.maximum(W[:-j], Y[j:])
    return W


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def lgb_parts(fold: str, h: str, members: list[str]) -> dict:
    d = G / ("runs_v4screen" + ("_foldA" if fold == "A" else "") + "_lu")
    rs = [pickle.loads((d / f"{m}_{h}.pkl").read_bytes())["parts"] for m in members]
    out = {}
    for part in ("tune", "eval"):
        for r in rs[1:]:
            assert (r[part]["t0"] == rs[0][part]["t0"]).all() and (r[part]["cell"] == rs[0][part]["cell"]).all()
        out[part] = {"t0": rs[0][part]["t0"].astype(np.int64), "cell": rs[0][part]["cell"].astype(np.int64),
                     "p": np.mean([r[part]["p"] for r in rs], axis=0)}
    return out


def unet_lookup(fold: str, tag: str, cube_dates: pd.DatetimeIndex):
    p = G / "runs_unet" / f"{tag}_{fold}.pkl"
    if not p.is_file():
        return None
    r = pickle.loads(p.read_bytes())
    off = int(cube_dates.get_loc(pd.Timestamp(r["dates_start"])))
    look = {}
    for part in ("tune", "eval"):
        look[part] = {int(t) + off: i for i, t in enumerate(r[f"{part}_t0"])}, r[f"{part}_p"]
    return look


def u_for(look, part, t0, cell, k):
    m, P = look[part]
    rows = np.array([m.get(int(t), -1) for t in t0])
    assert (rows >= 0).all(), "U-Net predictions missing some t0"
    return P[rows, k - 1, cell].astype(np.float64)


def tp_fp_at(y, p, fp_budget=None, tp_target=None):
    o = np.argsort(-p, kind="stable")
    ys = y[o]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    if fp_budget is not None:
        i = np.searchsorted(fp, fp_budget, side="right") - 1
        return int(tp[i]) if i >= 0 else 0
    i = np.searchsorted(tp, tp_target, side="left")
    return int(fp[min(i, len(fp) - 1)])


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "u1"
    ylu = np.load(LAB / "y_lu.npy")
    cube_dates = pd.DatetimeIndex(np.load(ROOT / "data" / "v5" / "cube" / "feat_lu" / "dates.npy"))
    res = {}
    for fold in ("A", "B"):
        look = unet_lookup(fold, tag, cube_dates)
        for h, k in K.items():
            W = window(ylu, k)
            base2 = lgb_parts(fold, h, ["A_new+cond", "A_new+y18"])
            cands = {"L2": base2}
            try:
                cands["L4"] = lgb_parts(fold, h, ["A_new+cond", "A_new+y18", "A_new+cond+s1", "A_new+y18+s1"])
            except FileNotFoundError:
                pass
            tu, ev = base2["tune"], base2["eval"]
            y_tu, y_ev = (W[tu["t0"], tu["cell"]] > 0).astype(np.int8), (W[ev["t0"], ev["cell"]] > 0).astype(np.int8)
            if look is not None:
                ut, ue = u_for(look, "tune", tu["t0"], tu["cell"], k), u_for(look, "eval", ev["t0"], ev["cell"], k)
                cands["U"] = {"tune": {"p": ut}, "eval": {"p": ue}}
                for nm in [c for c in ("L2", "L4") if c in cands]:
                    Xt = np.column_stack([logit(cands[nm]["tune"]["p"]), logit(ut)])
                    lr = LogisticRegression(C=1.0, max_iter=500).fit(Xt, y_tu)
                    Xe = np.column_stack([logit(cands[nm]["eval"]["p"]), logit(ue)])
                    cands[f"{nm}+U"] = {"tune": {"p": lr.predict_proba(Xt)[:, 1]}, "eval": {"p": lr.predict_proba(Xe)[:, 1]},
                                        "w": [float(lr.coef_[0][0]), float(lr.coef_[0][1])]}
            days = ev["t0"]
            ud = np.unique(days)
            nd = len(ud)
            # operating points from the tune year (no peeking)
            ops = {}
            for nm, c in cands.items():
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(c["tune"]["p"], y_tu)
                th = best_f1_threshold(y_tu, iso.predict(c["tune"]["p"]))
                a = iso.predict(c["eval"]["p"]) >= th
                tp, fp = int((a & (y_ev == 1)).sum()), int((a & (y_ev == 0)).sum())
                ops[nm] = {"alerts_day": round(a.sum() / nd, 1), "tp": tp, "fp": fp, "precision": round(tp / max(tp + fp, 1), 4),
                           "recall": round(tp / max(int(y_ev.sum()), 1), 4), "pr_lu": round(float(ap(y_ev, c["eval"]["p"])), 4)}
            ref = ops["L2"]
            # paired day bootstrap of dTP@FP, dFP@TP, dPR vs L2
            rng = np.random.default_rng(7)
            day_rows = pd.Series(np.arange(len(days))).groupby(days).apply(lambda s: s.to_numpy())
            boots = {nm: {"dtp": [], "dfp": [], "dpr": []} for nm in cands if nm != "L2"}
            fp_rate, tp_rate = ref["fp"], ref["tp"]
            for _ in range(REPS):
                pick = rng.integers(0, nd, nd)
                rows = np.concatenate(day_rows.iloc[pick].to_list())
                y = y_ev[rows]
                pb = cands["L2"]["eval"]["p"][rows]
                fpb = tp_fp_at(y, pb, tp_target=tp_rate * len(rows) / len(days))
                fp_budget = fp_rate * len(rows) / len(days)
                tpb = tp_fp_at(y, pb, fp_budget=fp_budget)
                prb = ap(y, pb)
                for nm in boots:
                    pc = cands[nm]["eval"]["p"][rows]
                    boots[nm]["dtp"].append(tp_fp_at(y, pc, fp_budget=fp_budget) - tpb)
                    boots[nm]["dfp"].append(tp_fp_at(y, pc, tp_target=tp_rate * len(rows) / len(days)) - fpb)
                    boots[nm]["dpr"].append(ap(y, pc) - prb)
            out = {"ops": ops, "weights": {nm: c.get("w") for nm, c in cands.items() if "w" in c}}
            pb = cands["L2"]["eval"]["p"]
            for nm, b in boots.items():
                pc = cands[nm]["eval"]["p"]
                pt = {"dtp": tp_fp_at(y_ev, pc, fp_budget=ref["fp"]) - tp_fp_at(y_ev, pb, fp_budget=ref["fp"]),
                      "dfp": tp_fp_at(y_ev, pc, tp_target=ref["tp"]) - tp_fp_at(y_ev, pb, tp_target=ref["tp"]),
                      "dpr": round(float(ap(y_ev, pc) - ap(y_ev, pb)), 4)}
                out[nm] = {kk: {"point": pt[kk], "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))} for kk, v in b.items()}
                print(f"[blend] {fold} {h} {nm:6s} dTP@FP {pt['dtp']:+6d} [{out[nm]['dtp']['lo']:+.0f},{out[nm]['dtp']['hi']:+.0f}]  "
                      f"dFP@TP {pt['dfp']:+6d} [{out[nm]['dfp']['lo']:+.0f},{out[nm]['dfp']['hi']:+.0f}]  "
                      f"dPR {pt['dpr']:+.4f} [{out[nm]['dpr']['lo']:+.4f},{out[nm]['dpr']['hi']:+.4f}]  w={cands[nm].get('w')}", flush=True)
            print(f"[blend] {fold} {h} operating (tune-year F1): " + "; ".join(f"{nm}: {o['alerts_day']}/d TP {o['tp']} FP {o['fp']} P {o['precision']} R {o['recall']}" for nm, o in ops.items()), flush=True)
            res[f"{fold}_{h}"] = out
    verdict = {}
    for nm in ("L4", "L2+U", "L4+U", "U"):
        rr = [[res.get(f"{f}_{h}", {}).get(nm) for h in K] for f in ("A", "B")]
        if any(r is None for row in rr for r in row):
            continue
        verdict[nm] = all(sum(r["dtp"]["lo"] > 0 for r in row) >= 2 and all(r["dpr"]["lo"] > 0 for r in row) for row in rr)
    print("[blend] verdict (accept over L2):", verdict, flush=True)
    OUT.write_text(json.dumps({"tag": tag, "results": res, "verdict": verdict}, indent=1, default=float), encoding="utf-8")
    print("->", OUT, flush=True)


if __name__ == "__main__":
    main()
