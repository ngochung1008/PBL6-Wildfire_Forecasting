"""Grid 0.1° v8 phase 0a — what a third VIIRS sensor (NOAA-21) would change in the label. Measurement only (local CPU):
no model is trained or changed, and the training-time label stays S-NPP ∪ NOAA-20.

Points: S-NPP + NOAA-20 as script 18 reads them (archive + NRT after the archive end); NOAA-21 = FIRMS SP
(43_g010_fetch_firms_sp.py, 2023-03-01 .. last SP day) + the NOAA-21 NRT store after that day. LU class = forest + wildland.
Part 1 — sensor agreement on days with all three sensors: share of fire cell-days per sensor pattern, P(X sees | Y saw)
          for every pair, LU3 (= S-NPP ∪ NOAA-20 ∪ NOAA-21) vs LU2 growth, where the NOAA-21-only cell-days lie
          (3x3 / +-1 day of an LU2 fire, or isolated), per year / FRP class, and the overpass times.
Part 2 — the same models on the same rows (script 40's fold_models: v3, v5, v5U, E9; tier A thresholds from the tune year
          on LU2) scored against LU2 and against LU3: 2023 (fold A, from 2023-03), 2024 (fold B), 2025-26 (fold T, up
          to 2026-11-02). Only rows whose window days all have the three sensors.
Output: data/05_multimodal_fusion/g010/g010_n21_label_measure.json
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/44_g010_n21_label_measure.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

os.environ.setdefault("G010_LABEL", "lu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def _mod(name: str, file: str):
    s = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ev40 = _mod("ev40", "40_g010_test_2025_26_eval.py")
rv34 = _mod("rv34", "34_g010_v5u_error_review.py")
G = ROOT / "data" / "05_multimodal_fusion" / "g010"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
INTERIM = ROOT / "data" / "v4" / "interim"
OUT = G / "g010_n21_label_measure.json"
K = {"24h": 1, "48h": 2, "72h": 3}
PERIODS = {"2023 (A)": ("A", "2023-03-01", "2023-12-31"), "2024 (B)": ("B", "2024-01-01", "2024-12-31"),
           "2025-26 (T)": ("T", "2025-01-01", "2026-11-02")}
COLS = ["satellite", "vn_date", "vn_datetime", "cell_idx", "fire_class", "frp", "daynight"]
T0 = time.time()


def log(m):
    print(f"[n21m {time.time() - T0:6.0f}s] {m}", flush=True)


def r4(x):
    return round(float(x), 4)


def points() -> pd.DataFrame:
    p = pd.read_parquet(INTERIM / "firms_points.parquet", columns=COLS)
    nrt = pd.read_parquet(INTERIM / "firms_nrt_points.parquet")
    last = p.groupby("satellite")["vn_date"].max()
    nrt = nrt[(nrt["satellite"].isin(["N", "N20"])) & (nrt["vn_date"] > nrt["satellite"].map(last).fillna(pd.Timestamp("1900-01-01")))]
    n21 = pd.read_parquet(INTERIM / "firms_n21_sp_points.parquet", columns=COLS)
    n21n = pd.read_parquet(INTERIM / "firms_nrt_points_with_noaa21.parquet")
    n21n = n21n[(n21n["satellite"] == "N21") & (n21n["vn_date"] > n21["vn_date"].max())]
    out = pd.concat([p, nrt[COLS], n21, n21n[COLS]], ignore_index=True)
    out["fire_class"] = out["fire_class"].astype(str)
    return out


def main() -> None:
    ctx = ev40.scr.Ctx()
    S = ctx.S
    dates = pd.DatetimeIndex(S.dates)
    T, nC = len(dates), S.n_cells
    R = rv34.Raster(S.grid)
    p = points()
    t = (pd.to_datetime(p["vn_date"]) - dates[0]).dt.days.to_numpy()
    ok = (t >= 0) & (t < T)
    p, t = p[ok], t[ok]
    bit = p["satellite"].map({"N": 1, "N20": 2, "N21": 4}).fillna(0).astype(np.int8).to_numpy()
    has = np.zeros((T, 3), bool)  # sensor delivered any point (any class) over Vietnam that day
    for j, b in enumerate((1, 2, 4)):
        has[np.unique(t[bit == b]), j] = True
    lu = p["fire_class"].isin(["forest", "wildland"]).to_numpy()
    p, t, bit = p[lu], t[lu], bit[lu]
    B = np.zeros((T, nC), np.int8)
    np.bitwise_or.at(B, (t, p["cell_idx"].to_numpy()), bit)
    FRP = np.zeros((T, nC), np.float32)
    np.maximum.at(FRP, (t, p["cell_idx"].to_numpy()), p["frp"].fillna(0).to_numpy(np.float32))
    three = has.all(1)
    ylu = np.load(LAB / "y_lu.npy")
    chk = float((((B & 3) > 0) == (ylu > 0))[np.asarray(dates.year >= 2023)].mean())
    log(f"LU2 from points vs y_lu (2023+): agreement {chk:.5f}; days with all 3 sensors {int(three.sum())} "
        f"({dates[three].min().date()} .. {dates[three].max().date()})")
    res: dict = {"note": __doc__.split("\n")[0], "check_lu2_vs_y_lu": round(chk, 5), "three_sensor_days": int(three.sum())}

    # ------------------------------------------------------------------ part 1: agreement
    ti = np.nonzero(three)[0]
    Bt = B[ti]
    fire = Bt > 0
    pat = pd.Series(Bt[fire]).value_counts()
    name = {1: "chỉ S-NPP", 2: "chỉ NOAA-20", 4: "chỉ NOAA-21", 3: "S-NPP+NOAA-20", 5: "S-NPP+NOAA-21", 6: "NOAA-20+NOAA-21", 7: "cả 3"}
    tot = int(fire.sum())
    res["patterns"] = {name[int(k)]: {"n": int(v), "share": r4(v / tot)} for k, v in pat.sort_index().items()}
    sees = {"S-NPP": (Bt & 1) > 0, "NOAA-20": (Bt & 2) > 0, "NOAA-21": (Bt & 4) > 0}
    res["p_sees_given"] = {f"P({a} | {b})": r4((sees[a] & sees[b]).sum() / sees[b].sum()) for a in sees for b in sees if a != b}
    lu2, lu3 = (Bt & 3) > 0, Bt > 0
    res["lu3_vs_lu2_cell_days"] = {"lu2": int(lu2.sum()), "lu3": int(lu3.sum()), "growth": r4(lu3.sum() / lu2.sum() - 1)}
    only21 = lu3 & ~lu2
    L2 = (B & 3) > 0
    L2d = R.dilate_days(L2)
    L2x = L2 | np.roll(L2, 1, 0) | np.roll(L2, -1, 0)
    o = only21
    res["noaa21_only_where"] = {"LU2 fire in the 3x3 same day": r4((o & L2d[ti]).sum() / o.sum()),
                                "LU2 fire in the cell +-1 day": r4((o & L2x[ti]).sum() / o.sum()),
                                "isolated (nothing in 3x3, +-1 day)": r4((o & ~L2d[ti] & ~L2x[ti]).sum() / o.sum())}
    yr = np.asarray(dates.year)[ti]
    res["by_year"] = []
    for y in np.unique(yr):
        m = yr == y
        res["by_year"].append({"year": int(y), "days": int(m.sum()), "lu2": int(lu2[m].sum()), "lu3": int(lu3[m].sum()),
                               "growth": r4(lu3[m].sum() / max(lu2[m].sum(), 1) - 1),
                               "n21_over_snpp": r4(sees["NOAA-21"][m].sum() / max(sees["S-NPP"][m].sum(), 1)),
                               "n21_over_n20": r4(sees["NOAA-21"][m].sum() / max(sees["NOAA-20"][m].sum(), 1))})
    fr = FRP[ti][fire]
    cls = pd.cut(fr, [-1, 5, 15, 50, 1e9], labels=["FRP <5 MW", "5–15", "15–50", "≥50"])
    b = Bt[fire]
    res["by_frp"] = []
    for c in cls.categories:
        m = np.asarray(cls == c)
        l2, l3 = ((b[m] & 3) > 0), b[m] > 0
        res["by_frp"].append({"frp": c, "lu3": int(l3.sum()), "growth": r4(l3.sum() / max(l2.sum(), 1) - 1),
                              "P(N21 | S-NPP or N20)": r4(((b[m] & 4) > 0)[l2].mean())})
    hh = p[p["daynight"].astype(str) == "D"]
    res["day_overpass_vn_time_median"] = {s: str(pd.to_datetime(g["vn_datetime"]).dt.strftime("%H:%M").sort_values().iloc[len(g) // 2])
                                          for s, g in hh[hh["vn_date"] >= "2023-03-01"].groupby("satellite")}
    log(f"patterns {res['patterns']}")
    log(f"P(sees|saw) {res['p_sees_given']} | LU3 vs LU2 {res['lu3_vs_lu2_cell_days']} | N21-only {res['noaa21_only_where']}")
    log(f"overpass {res['day_overpass_vn_time_median']}")

    # ------------------------------------------------------------------ part 2: models against LU2 and LU3
    y0 = np.load(LAB / "y_l0.npy")
    Y2, Y3 = L2, B > 0
    res["windows"] = {}
    for h, k in K.items():
        W = np.zeros_like(ylu)
        W0 = np.zeros_like(y0)
        for j in range(1, k + 1):
            W[:-j], W0[:-j] = np.maximum(W[:-j], ylu[j:]), np.maximum(W0[:-j], y0[j:])
        W2, W3 = rv34.window_any(Y2, k), rv34.window_any(Y3, k)
        okw = np.ones(T, bool)
        for j in range(1, k + 1):
            okw[:-j] &= three[j:]
        okw[-k:] = False
        Rw = {}
        for per, (fold, a, b_) in PERIODS.items():
            F = ev40.fold_models(fold, h, k, ctx, dates, W, W0)
            t0, c = F["t0"], F["cell"]
            dd = dates[t0]
            m = (dd >= pd.Timestamp(a)) & (dd <= pd.Timestamp(b_)) & okw[t0]
            y2, y3 = W2[t0[m], c[m]], W3[t0[m], c[m]]
            assert (y2 == (F["y"][m] > 0)).mean() > 0.999, "LU2 from points must match y_lu"
            cl = ctx.clean[t0[m], c[m]]
            nd = len(np.unique(t0[m]))
            M = {"rows": int(m.sum()), "days": nd, "base_lu2": r4(y2.mean()), "base_lu3": r4(y3.mean()), "models": {}}
            for nm in ev40.MODELS:
                pp, al = F["p"][nm][m], F["alert"][nm][m]
                M["models"][nm] = {"pr_lu2": r4(ap(y2, pp)), "pr_lu3": r4(ap(y3, pp)),
                                   "pr_new_lu2": r4(ap(y2[cl], pp[cl])), "pr_new_lu3": r4(ap(y3[cl], pp[cl])),
                                   "precision_lu2": r4((al & y2).sum() / max(al.sum(), 1)), "precision_lu3": r4((al & y3).sum() / max(al.sum(), 1)),
                                   "recall_lu2": r4((al & y2).sum() / max(y2.sum(), 1)), "recall_lu3": r4((al & y3).sum() / max(y3.sum(), 1)),
                                   "alerts_day": round(float(al.sum() / nd), 1)}
            Rw[per] = M
            e = M["models"]["E9"]
            log(f"{h} {per}: rows {M['rows']} base {M['base_lu2']} -> {M['base_lu3']} | E9 PR {e['pr_lu2']} -> {e['pr_lu3']}, "
                f"P {e['precision_lu2']} -> {e['precision_lu3']}, R {e['recall_lu2']} -> {e['recall_lu3']} | v3 PR {M['models']['v3']['pr_lu2']} -> {M['models']['v3']['pr_lu3']}")
        res["windows"][h] = Rw
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"-> {OUT}")


if __name__ == "__main__":
    main()
