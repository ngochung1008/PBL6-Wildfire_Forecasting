"""Grid 0.1° v5U — build the LightGBM(L2) + U-Net blend for folds A, B and the production fold F5 (local CPU).

Blend (per window): p = sigmoid(a*logit(p_L2) + b*logit(p_U) + c), weights fitted by logistic regression on the TUNE
period only (A: 2022, B: 2023, F5: 2026-01..07). The result is written as a run pickle 'A_new+blendU_{h}.pkl' next to the
LightGBM runs, so the comparison / policy scripts (19, 20) can score it like any other model.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
K = {"24h": 1, "48h": 2, "72h": 3}
DIRS = {"A": "runs_v4screen_foldA_lu", "B": "runs_v4screen_lu", "F5": "runs_v4screen_foldF5_lu"}


def window(Y, k):
    W = np.zeros_like(Y)
    for j in range(1, k + 1):
        W[:-j] = np.maximum(W[:-j], Y[j:])
    return W


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main(tag: str = "u1") -> None:
    ylu = np.load(LAB / "y_lu.npy")
    dates = pd.DatetimeIndex(np.load(ROOT / "data" / "v5" / "cube" / "feat_lu" / "dates.npy"))
    weights = {}
    for fold, d in DIRS.items():
        u = pickle.loads((G / "runs_unet" / f"{tag}_{fold}.pkl").read_bytes())
        off = int(dates.get_loc(pd.Timestamp(u["dates_start"])))
        for h, k in K.items():
            ra = pickle.loads((G / d / f"A_new+cond_{h}.pkl").read_bytes())["parts"]
            rb = pickle.loads((G / d / f"A_new+y18_{h}.pkl").read_bytes())["parts"]
            W = window(ylu, k)
            out = {"spec": {"name": f"A_new+blendU_{h}", "blend": f"L2(cond,y18)+{tag}"}, "parts": {}}
            feats = {}
            for part in ("tune", "eval"):
                t0, cell = ra[part]["t0"].astype(np.int64), ra[part]["cell"].astype(np.int64)
                pl = (ra[part]["p"] + rb[part]["p"]) / 2
                m = {int(t) + off: i for i, t in enumerate(u[f"{part}_t0"])}
                rows = np.array([m.get(int(t), -1) for t in t0])
                assert (rows >= 0).all(), (fold, h, part)
                pu = u[f"{part}_p"][rows, k - 1, cell].astype(np.float64)
                feats[part] = (t0, cell, np.column_stack([logit(pl), logit(pu)]))
            t0, cell, X = feats["tune"]
            y = (W[t0, cell] > 0).astype(np.int8)
            lr = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
            weights[f"{fold}_{h}"] = {"a_lgb": float(lr.coef_[0][0]), "b_unet": float(lr.coef_[0][1]), "c": float(lr.intercept_[0])}
            for part, (t0, cell, X) in feats.items():
                out["parts"][part] = {"t0": t0.astype(np.int32), "cell": cell.astype(np.int16), "p": lr.predict_proba(X)[:, 1].astype(np.float32),
                                      "y": (W[t0, cell] > 0).astype(np.int8)}
            (G / d / f"A_new+blendU_{h}.pkl").write_bytes(pickle.dumps(out))
            print(fold, h, weights[f"{fold}_{h}"], flush=True)
    (G / "g010_v5u_blend_weights.json").write_text(json.dumps(weights, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
