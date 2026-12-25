"""Grid 0.1° — error anatomy of v3 (WBNnR) on the pseudo-tests 2023 (fold A) + 2024 (fold B). Local CPU, no training.

Diagnosis for the v4 plan; the real Test is NOT used (it is spent). Operating point = isotonic on the fold's tune year
+ F1 threshold (same policy as v3). Writes data/05_multimodal_fusion/g010/g010_v3_error_analysis.json and prints tables.
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/10_g010_error_analysis_v3.py
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.features.fwi import nesterov_class  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402
from vnfire.regions import REGION_NAMES  # noqa: E402

RUNS = ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v3"
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_v3_error_analysis.json"
K = {"24h": 1, "72h": 3}


def neighbours(grid: pd.DataFrame) -> np.ndarray:
    """(n_cells, 8) indices of the 8 surrounding 0.1° cells, -1 if missing."""
    ij = np.c_[np.rint(grid["lat_center"].to_numpy() * 10), np.rint(grid["lon_center"].to_numpy() * 10)].astype(int)
    lut = {(a, b): i for i, (a, b) in enumerate(ij)}
    out = -np.ones((len(ij), 8), dtype=np.int64)
    offs = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]
    for i, (a, b) in enumerate(ij):
        for j, (di, dj) in enumerate(offs):
            out[i, j] = lut.get((a + di, b + dj), -1)
    return out


def safe_ap(y, p):
    return round(float(ap(y, p)), 4) if 0 < y.sum() < len(y) else None


def grp(df: pd.DataFrame, key: str) -> list[dict]:
    rows = []
    for g, d in df.groupby(key, observed=True):
        y, a = d["y"].to_numpy(bool), d["alert"].to_numpy(bool)
        rows.append({key: str(g), "n": len(d), "pos": int(y.sum()), "base": round(y.mean(), 4), "pr_auc": safe_ap(y, d["p"].to_numpy()),
                     "recall": round((a & y).sum() / max(y.sum(), 1), 3), "precision": round((a & y).sum() / max(a.sum(), 1), 3),
                     "share_of_pos": None, "share_of_alerts": None, "_a": int(a.sum())})
    P, A = sum(r["pos"] for r in rows), sum(r["_a"] for r in rows)
    for r in rows:
        r["share_of_pos"], r["share_of_alerts"] = round(r["pos"] / max(P, 1), 3), round(r.pop("_a") / max(A, 1), 3)
    return rows


def main() -> None:
    S = FeatureStore(mmap=True)
    YF = np.asarray(S.y_fire, dtype=np.int8)  # (T, C) fire on day t
    NB = neighbours(S.grid)
    nbv = np.where(NB >= 0, NB, 0)
    reg = np.asarray(S.region)
    forest = S.grid["is_forest_eligible"].to_numpy(bool)
    Fv = lambda name, t, c: np.asarray(S.F[name][t, c], dtype=np.float64)  # noqa: E731
    out: dict = {}
    for h, k in K.items():
        frames = []
        for fold in ("A", "B"):
            r = pickle.loads((RUNS / f"WBNnR_{fold}_{h}.pkl").read_bytes())
            e, tu = r["parts"]["eval"], r["parts"]["tune"]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tu["p"], tu["y"])
            th = best_f1_threshold(np.asarray(tu["y"]), iso.predict(tu["p"]))
            t0, c = e["t0"].astype(np.int64), e["cell"].astype(np.int64)
            pc = iso.predict(e["p"])
            d = pd.DataFrame({"fold": fold, "t0": t0, "cell": c, "p": e["p"].astype(float), "pc": pc, "alert": pc >= th,
                              "y": e["y"].astype(bool)})
            T = YF.shape[0]
            # label context
            late = np.zeros(len(d), bool)
            for j in range(k + 1, k + 4):
                late |= YF[np.minimum(t0 + j, T - 1), c] > 0
            nbfire = np.zeros(len(d), bool)
            for j in range(1, k + 1):
                tt = np.minimum(t0 + j, T - 1)
                nbfire |= ((YF[tt[:, None], nbv[c]] > 0) & (NB[c] >= 0)).any(1)
            d["late"], d["nbfire"] = late, nbfire
            d["ff_3d"], d["ff_30d"], d["nb1_ff_7d"] = Fv("ff_3d", t0, c), Fv("ff_30d", t0, c), Fv("nb1_ff_7d", t0, c)
            d["nb1_ff_30d"], d["nb2_ff_7d"], d["agro"] = Fv("nb1_ff_30d", t0, c), Fv("nb2_ff_7d", t0, c), Fv("nb2_agro_7d", t0, c)
            d["anyf_3d"], d["vall_7d"] = Fv("anyf_3d", t0, c), Fv("vall_7d", t0, c)
            d["ff_rate_365d"] = Fv("ff_rate_365d", t0, c)
            d["ncls"] = nesterov_class(np.expm1(Fv("nesterov_log", t0, c)))
            tt1 = np.minimum(t0 + 1, T - 1)
            d["srad_t1"], d["rain_t1"] = Fv("srad", tt1, c), Fv("rain24", tt1, c)
            d["cnt_t1"] = Fv("ff_cnt_1d", tt1, c)  # size proxy of the target-day fire (forest VIIRS detections)
            d["region"] = [REGION_NAMES[i] for i in reg[c]]
            d["forest"] = forest[c]
            d["month"] = pd.DatetimeIndex(S.dates[t0]).month
            frames.append(d)
        d = pd.concat(frames, ignore_index=True)
        y, a = d["y"].to_numpy(bool), d["alert"].to_numpy(bool)
        tp, fp, fn = a & y, a & ~y, ~a & y
        regime = np.select([d["ff_3d"] > 0, d["ff_30d"] > 0, (d["nb1_ff_7d"] + d["nb2_ff_7d"]) > 0],
                           ["dang_chay (ô cháy ≤3 ngày)", "tai_phat (ô cháy 4–30 ngày)", "lan_can (ô sạch, lân cận có lửa 7 ngày)"],
                           "moi_co_lap (không lửa quanh 30 ngày)")
        d["regime"] = pd.Categorical(regime)
        R: dict = {"n_rows": len(d), "pos": int(y.sum()), "alerts": int(a.sum()), "TP": int(tp.sum()), "FP": int(fp.sum()), "FN": int(fn.sum()),
                   "pr_auc_all": safe_ap(y, d["p"].to_numpy())}
        # trivial baselines (how much is persistence?)
        R["baseline_pr_auc"] = {"anyf_3d": safe_ap(y, d["anyf_3d"].to_numpy()), "ff_3d": safe_ap(y, d["ff_3d"].to_numpy()),
                                "vall_7d": safe_ap(y, d["vall_7d"].to_numpy()), "ff_rate_365d": safe_ap(y, d["ff_rate_365d"].to_numpy())}
        # FP anatomy (mutually exclusive, priority order)
        fpd = d[fp]
        cat = np.select([fpd["late"], fpd["nbfire"], fpd["ff_3d"] > 0], ["late (cháy 1–3 ngày sau)", "nb (ô kề cháy trong cửa sổ)",
                                                                         "tat (lửa ≤3 ngày trước, đã tắt)"], "that (không lửa gần)")
        R["fp_anatomy"] = {k_: int(v) for k_, v in pd.Series(cat).value_counts().items()}
        # FN anatomy
        fnd = d[fn]
        R["fn_by_regime"] = {k_: int(v) for k_, v in fnd["regime"].value_counts().items()}
        R["fn_near_threshold"] = int((fnd["alert"] == False).sum())  # noqa: E712
        R["fn_pc_hist"] = {f"<{b}": int((fnd["pc"] < b).sum()) for b in (0.01, 0.05, 0.1, 0.2)}
        # per-group
        R["by_regime"] = grp(d, "regime")
        R["by_region"] = grp(d, "region")
        R["by_month"] = grp(d, "month")
        d["size"] = pd.cut(d["cnt_t1"], [-1, 0, 1, 3, 1e9], labels=["0 (lửa chỉ ngày 2–3)", "1 điểm", "2–3 điểm", "≥4 điểm"])
        R["by_target_size"] = grp(d[y], "size")
        d["sradbin"] = pd.qcut(d["srad_t1"], 5, labels=["mây nhất", "q2", "q3", "q4", "nắng nhất"])
        R["by_srad_target_day"] = grp(d, "sradbin")
        R["by_nesterov"] = grp(d, "ncls")
        d["forest_cell"] = np.where(d["forest"], "ô rừng", "ô không rừng")
        R["by_forest"] = grp(d, "forest_cell")
        # concentration: how many cells hold the fires
        cp = d[y].groupby("cell").size().sort_values(ascending=False)
        R["cells_with_fire"] = int(len(cp))
        R["top10pct_cells_share_of_pos"] = round(cp.iloc[: max(1, int(0.1 * S.n_cells))].sum() / cp.sum(), 3)
        # daily alert stability: how many alerts were already alerts yesterday
        d = d.sort_values(["cell", "t0"])
        prev = d.groupby("cell")["alert"].shift(1).fillna(False).astype(bool)
        R["alert_repeat_rate"] = round(float((d["alert"] & prev).sum() / max(d["alert"].sum(), 1)), 3)
        out[h] = R
        print(f"\n===== {h} =====")
        for kk, vv in R.items():
            if isinstance(vv, list):
                print(kk)
                print(pd.DataFrame(vv).to_string(index=False))
            else:
                print(kk, vv)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
