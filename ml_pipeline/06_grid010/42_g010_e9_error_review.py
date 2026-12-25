"""Grid 0.1° — error review of the adopted model E9 + ceiling analysis, to plan the next training round. Local CPU,
read-only, no training.

Rows = every cell x valid day of fold A eval (2023), fold B eval (2024) and fold T Test (2025-01-01..2026-12-10), scored by
script 40's fold_models (E9 and v5U; tier A = isotonic + F1 threshold on the fold's tune year). Plan decisions use A+B
("AB"); T only confirms the pattern (the Test has already been scored twice).
Part 1 — error anatomy of E9 (compact for v5U on the same rows), same taxonomy as script 34: FP causes, FN history regime x
          near miss, label strength of the positives, per region / month / sensors / cloud, alerts per day needed for a
          higher recall.
Part 2 — headroom: PR-AUC if E9 were perfect on one group (oracle substitution): the positives of one history regime moved
          to the top, or one kind of false alarm (neighbour fire, late fire, just burned) moved to the bottom.
Part 3 — label ceiling: on days when S-NPP and NOAA-20 both fly, LU fire cell-days seen by one / both sensors -> per-sensor
          detection rate q, union detection rate P_obs (Lincoln-Petersen, pooled and stratified by region x month; the two
          passes are ~50 min apart under the same clouds, so the dependence makes this an upper bound of P_obs), inter-sensor
          F1, by year / region / month / FRP / regime / pass; with 3x3 and +-1 day tolerance.
Part 4 — timing (24h): when the target-day fire was seen (night pass ~01:30 vs day pass ~13:30), per regime -> how much a
          geostationary sensor (Himawari, sees the afternoon / evening of t0) or a bulletin issued after the night pass
          could add.
Part 5 — the same rows under other truths (3x3 tolerant, strong positives only, one sensor only) and naive history baselines.
Output: data/05_multimodal_fusion/g010/g010_e9_error_review.json
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/42_g010_e9_error_review.py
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
from vnfire.regions import REGION_NAMES  # noqa: E402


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
OUT = G / "g010_e9_error_review.json"
K = {"24h": 1, "48h": 2, "72h": 3}
FOLDS = ("A", "B", "T")
GROUPS = {"AB": ("A", "B"), "T": ("T",)}
REG = ["1 đang cháy (≤3 ngày)", "2 tái phát (4–30 ngày)", "3 lân cận cháy (7 ngày)", "4 cháy mới (3×3 sạch 7 ngày)"]
T0 = time.time()


def log(m):
    print(f"[e9rev {time.time() - T0:6.0f}s] {m}", flush=True)


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def sap(y, p):
    y = np.asarray(y, bool)
    return r4(ap(y, p)) if 0 < y.sum() < len(y) else None


def dn_cube(dates: pd.DatetimeIndex, nC: int) -> np.ndarray:
    """(T, C) int8 bits of LU (forest + wildland) VIIRS detections: 1 S-NPP day, 2 NOAA-20 day, 4 S-NPP night, 8 NOAA-20 night."""
    T = len(dates)
    fr = []
    for f in ("firms_points.parquet", "firms_nrt_points.parquet"):
        if (INTERIM / f).is_file():
            x = pd.read_parquet(INTERIM / f)
            fr.append(x[[c for c in ("satellite", "vn_date", "vn_datetime", "daynight", "cell_idx", "fire_class") if c in x]])
    p = pd.concat(fr, ignore_index=True)
    p = p[p["fire_class"].astype(str).isin(["forest", "wildland"]) & (p["cell_idx"] >= 0) & (p["cell_idx"] < nC)]
    t = (pd.to_datetime(p["vn_date"]) - dates[0]).dt.days.to_numpy()
    night = (p["daynight"].astype(str) == "N").to_numpy() if "daynight" in p else (pd.to_datetime(p["vn_datetime"]).dt.hour < 6).to_numpy()
    sat = p["satellite"].astype(str).to_numpy()
    bit = np.where(sat == "N", 1, np.where(sat == "N20", 2, 0)) * np.where(night, 4, 1)
    ok = (t >= 0) & (t < T) & (bit > 0)
    out = np.zeros((T, nC), np.int8)
    np.bitwise_or.at(out, (t[ok], p["cell_idx"].to_numpy()[ok]), bit[ok].astype(np.int8))
    return out


def past(Y: np.ndarray, w: int) -> np.ndarray:
    """fire in the cell during t-w+1..t"""
    cs = np.cumsum(Y, 0, dtype=np.int32)
    o = cs.copy()
    o[w:] -= cs[:-w]
    return o > 0


def cube_from_rows(shape, t0, c, v) -> np.ndarray:
    A = np.zeros(shape, bool)
    A[t0[v], c[v]] = True
    return A


# ------------------------------------------------------------------ part 1 + 2 + 5 (one window, one group of folds)
def anatomy(d: dict, nm: str, m: np.ndarray, X: dict, full: bool) -> dict:
    t0, c = d["t0"][m], d["cell"][m]
    y, a, p = d["y"][m] > 0, d["alert"][nm][m], d["p"][nm][m]
    tp, fp, fn = a & y, a & ~y, ~a & y
    nd = len(np.unique(t0))  # the folds' eval years do not overlap
    R = {"rows": int(m.sum()), "pos": int(y.sum()), "alerts": int(a.sum()), "TP": int(tp.sum()), "FP": int(fp.sum()), "FN": int(fn.sum()),
         "precision": r4(tp.sum() / max(a.sum(), 1)), "recall": r4(tp.sum() / max(y.sum(), 1)), "pr_auc": sap(y, p),
         "alerts_per_day": round(float(a.sum() / nd), 1)}
    i = np.nonzero(fp)[0]
    cl = X["cloud"][m]
    fpc = np.select([X["Wd"][t0[i], c[i]], X["late"][t0[i], c[i]], X["other"][t0[i], c[i]], np.nan_to_num(cl[i], nan=1.0) < 0.5,
                     X["f7"][t0[i], c[i]]],
                    ["1 cháy ở ô kề (3×3) cùng cửa sổ", "2 cháy muộn 1–3 ngày sau cửa sổ", "3 có lửa khác loại (nông nghiệp/MODIS) trong ô",
                     "4 mây che ≥50% lúc vệ tinh qua", "5 ô vừa cháy ≤7 ngày, đã tắt"], "6 báo giả thật (không có dấu hiệu)")
    vc = pd.Series(fpc).value_counts().sort_index()
    R["fp_anatomy"] = {k: int(v) for k, v in vc.items()}
    R["fp_anatomy_share"] = {k: round(float(v / max(len(i), 1)), 3) for k, v in vc.items()}
    j = np.nonzero(fn)[0]
    reg = d["regime"][m]
    A3 = d["A3"][nm][m]
    R["fn_near_miss_share"] = round(float(A3[j].mean()), 3)
    R["fn_by_regime"] = {r: {"n": int((reg[j] == r).sum()), "share": round(float((reg[j] == r).mean()), 3),
                             "near_miss": round(float(A3[j][reg[j] == r].mean()), 3) if (reg[j] == r).any() else None} for r in REG}
    if not full:
        return R
    # regime table (PR / recall / precision of every history regime)
    rows = []
    for r in REG:
        q = reg == r
        rows.append({"regime": r, "rows": int(q.sum()), "pos": int(y[q].sum()), "share_pos": round(float(y[q].sum() / max(y.sum(), 1)), 3),
                     "base": r4(y[q].mean()), "pr_auc": sap(y[q], p[q]), "recall": r4((a & y)[q].sum() / max(y[q].sum(), 1)),
                     "precision": r4((a & y)[q].sum() / max(a[q].sum(), 1)), "share_alerts": round(float(a[q].sum() / max(a.sum(), 1)), 3)})
    R["by_regime"] = rows
    # label strength of positives (max over the window days)
    k = X["k"]
    tt = [np.minimum(t0 + s, X["T"] - 1) for s in range(1, k + 1)]
    npts = np.max(np.stack([X["npts"][u, c] for u in tt]), 0)
    frp = np.max(np.stack([X["frp"][u, c] for u in tt]), 0)
    sats = np.bitwise_or.reduce(np.stack([X["sats"][u, c] for u in tt]), 0)
    two = np.max(np.stack([X["nsens"][u] for u in tt]), 0) >= 2
    pos = np.nonzero(y)[0]
    lab = {"strength": pd.cut(npts[pos], [-1, 0, 1, 3, 1e9], labels=["0 điểm", "1 điểm", "2–3 điểm", "≥4 điểm"]),
           "frp": pd.cut(frp[pos], [-1, 5, 15, 50, 1e9], labels=["FRP <5 MW", "5–15", "15–50", "≥50"]),
           "seen_by": np.where(~two[pos], "ngày chỉ có 1 vệ tinh", np.where((sats[pos] & 3) == 3, "cả 2 vệ tinh thấy", "chỉ 1 trong 2 vệ tinh thấy"))}
    for key, g in lab.items():
        s = pd.Series(a[pos]).groupby(np.asarray(g, dtype=object))
        R[f"pos_by_{key}"] = [{key: str(kk), "pos": int(v.size), "share_pos": round(v.size / len(pos), 3), "recall": round(float(v.mean()), 3)}
                              for kk, v in s]
    # per region / month / sensors on the target day / cloud
    df = pd.DataFrame({"y": y, "alert": a, "p": p, "region": [REGION_NAMES[i] for i in X["region"][c]], "month": X["month"][np.minimum(t0 + 1, X["T"] - 1)],
                       "sensors": np.where(X["nsens"][np.minimum(t0 + 1, X["T"] - 1)] >= 2, "2 vệ tinh", "1 vệ tinh"),
                       "cloud": pd.cut(cl, [-0.01, 0.25, 0.5, 0.75, 1.01], labels=["trời quang <25%", "25–50%", "50–75%", "≥75%"])})
    for key in ("region", "month", "sensors", "cloud"):
        R[f"by_{key}"] = rv34.grp(df.dropna(subset=[key]) if key == "cloud" else df, key)
    # what a higher recall costs: alerts per day and precision at fixed recalls (per fold ranking, pooled counts)
    cost = {}
    for target in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        n_al, n_tp, n_d = 0, 0, 0
        for f in np.unique(d["fold"][m]):
            q = d["fold"][m] == f
            o = np.argsort(-p[q], kind="stable")
            cy = np.cumsum(y[q][o])
            ii = int(np.searchsorted(cy, target * cy[-1]))
            n_al += ii + 1
            n_tp += int(cy[min(ii, len(cy) - 1)])
            n_d += len(np.unique(t0[q]))
        cost[f"recall_{target}"] = {"alerts_per_day": round(n_al / n_d, 1), "precision": r4(n_tp / n_al)}
    R["recall_cost"] = cost
    return R


def headroom(d: dict, m: np.ndarray, X: dict) -> dict:
    """PR-AUC of E9 with one group made perfect (positives to the top / negatives to the bottom)."""
    t0, c = d["t0"][m], d["cell"][m]
    y, p = d["y"][m] > 0, d["p"]["E9"][m].astype(np.float64)
    reg = d["regime"][m]
    base = float(ap(y, p))
    out = {"base": r4(base)}

    def with_(sel_pos=None, sel_neg=None):
        q = p.copy()
        if sel_pos is not None:
            q[sel_pos & y] = 2.0
        if sel_neg is not None:
            q[sel_neg & ~y] = -1.0
        v = float(ap(y, q))
        return {"pr_auc": r4(v), "delta": r4(v - base)}

    for r in REG:
        out[f"pos {r}"] = with_(sel_pos=reg == r)
    out["pos 1+2 (cháy đang diễn ra + tái phát)"] = with_(sel_pos=(reg == REG[0]) | (reg == REG[1]))
    out["pos 3+4 (lân cận + cháy mới)"] = with_(sel_pos=(reg == REG[2]) | (reg == REG[3]))
    nb = X["Wd"][t0, c]
    late = X["late"][t0, c] & ~nb
    burnt = X["f7"][t0, c] & ~nb & ~late
    out["neg cháy ở ô kề (định vị hoàn hảo)"] = with_(sel_neg=nb)
    out["neg cháy muộn (đúng thời điểm hoàn hảo)"] = with_(sel_neg=late)
    out["neg vừa cháy đã tắt (biết khi nào tắt)"] = with_(sel_neg=burnt)
    out["neg cả 3 loại trên"] = with_(sel_neg=nb | late | burnt)
    out["neg báo giả còn lại (không dấu hiệu)"] = with_(sel_neg=~(nb | late | burnt))
    return out


def other_truths(d: dict, m: np.ndarray, X: dict) -> dict:
    t0, c = d["t0"][m], d["cell"][m]
    y, p = d["y"][m] > 0, d["p"]["E9"][m]
    k = X["k"]
    tt = [np.minimum(t0 + s, X["T"] - 1) for s in range(1, k + 1)]
    npts = np.max(np.stack([X["npts"][u, c] for u in tt]), 0)
    sats = np.bitwise_or.reduce(np.stack([X["sats"][u, c] for u in tt]), 0)
    weak = y & (npts <= 1) & ((sats & 3) != 3)
    reg = d["regime"][m]
    hist = np.select([reg == REG[0], reg == REG[1], reg == REG[2]], [3.0, 2.0, 1.0], 0.0)
    ff = X["ff_rate"][t0, c] if X["ff_rate"] is not None else 0.0
    # label completeness: the same scores against a one-sensor label (rows whose window days all had 2 sensors)
    two = np.min(np.stack([X["nsens"][u] for u in tt]), 0) >= 2
    return {"pr_auc": sap(y, p),
            "pr_auc_2sensor_days_union": sap(y[two], p[two]),
            "pr_auc_2sensor_days_snpp_only": sap(X["WS"][t0, c][two], p[two]),
            "pr_auc_2sensor_days_noaa20_only": sap(X["WN"][t0, c][two], p[two]),
            "base_rate_2sensor_days_union_snpp_noaa20": [r4(y[two].mean()), r4(X["WS"][t0, c][two].mean()), r4(X["WN"][t0, c][two].mean())],
            "pr_auc_truth_3x3": sap(X["Wd"][t0, c], p),
            "pr_auc_drop_weak_pos_rows": sap(y[~weak], p[~weak]),
            "pr_auc_weak_pos_as_neg": sap(y & ~weak, p),
            "weak_pos_share": round(float(weak.sum() / max(y.sum(), 1)), 3),
            "baseline_fire_today": sap(y, X["Y"][t0, c].astype(float)),
            "baseline_history_regime": sap(y, hist + 1e-3 * np.asarray(ff, float)),
            "v5U": sap(y, d["p"]["v5U"][m]), "v5": sap(y, d["p"]["v5"][m]), "v3": sap(y, d["p"]["v3"][m])}


# ------------------------------------------------------------------ part 3: label ceiling
def lp(nS: int, nN: int, nB: int) -> dict:
    """counts of fire cell-days seen by S-NPP only / NOAA-20 only / both -> detection rates (Lincoln-Petersen)."""
    if nB == 0:
        return {"nS_only": nS, "nN_only": nN, "both": nB}
    aS, aN = nS + nB, nN + nB  # all seen by S-NPP / by NOAA-20
    qS, qN = nB / aN, nB / aS  # P(S-NPP sees | NOAA-20 saw), P(NOAA-20 sees | S-NPP saw)
    return {"nS_only": int(nS), "nN_only": int(nN), "both": int(nB), "share_both": r4(nB / (nS + nN + nB)),
            "q_snpp": r4(qS), "q_noaa20": r4(qN), "p_obs_union": r4(1 - (1 - qS) * (1 - qN)), "f1_between_sensors": r4(2 * nB / (2 * nB + nS + nN))}


def label_ceiling(X: dict, R, dates) -> dict:
    T, nC = X["T"], X["nC"]
    bits = X["dn"]
    S = (bits & 5) > 0  # S-NPP day or night
    N = (bits & 10) > 0  # NOAA-20 day or night
    two = (X["nsens"] >= 2) & (dates >= pd.Timestamp("2018-04-01")) & (dates <= pd.Timestamp("2026-10-29"))
    ti = np.nonzero(two)[0]
    Sd, Nd = S[ti], N[ti]
    out = {"two_sensor_days": int(len(ti)), "pooled": lp(int((Sd & ~Nd).sum()), int((Nd & ~Sd).sum()), int((Sd & Nd).sum()))}
    # tolerance: the other sensor saw the 3x3 the same day / the cell the day before or after
    S3, N3 = R.dilate_days(S), R.dilate_days(N)
    Sx = S | np.roll(S, 1, 0) | np.roll(S, -1, 0)
    Nx = N | np.roll(N, 1, 0) | np.roll(N, -1, 0)
    so, no = Sd & ~Nd, Nd & ~Sd
    out["one_sensor_explained"] = {
        "S-only: NOAA-20 thấy ô kề cùng ngày": r4((so & N3[ti]).sum() / so.sum()),
        "S-only: NOAA-20 thấy chính ô ±1 ngày": r4((so & Nx[ti]).sum() / so.sum()),
        "S-only: không có gì từ NOAA-20 (3×3, ±1 ngày)": r4((so & ~N3[ti] & ~Nx[ti]).sum() / so.sum()),
        "N20-only: S-NPP thấy ô kề cùng ngày": r4((no & S3[ti]).sum() / no.sum()),
        "N20-only: S-NPP thấy chính ô ±1 ngày": r4((no & Sx[ti]).sum() / no.sum())}
    # 3x3 and +-1 day agreement (a coarser 'truth')
    out["tolerant_3x3"] = lp(int((Sd & ~N3[ti]).sum()), int((Nd & ~S3[ti]).sum()), int((Sd & N3[ti]).sum()))
    # by pass: day pass only / night pass only
    out["day_pass"] = lp(int(((bits[ti] & 1) > 0).sum() - ((bits[ti] & 3) == 3).sum()), int(((bits[ti] & 2) > 0).sum() - ((bits[ti] & 3) == 3).sum()),
                         int(((bits[ti] & 3) == 3).sum()))
    out["night_pass"] = lp(int(((bits[ti] & 4) > 0).sum() - ((bits[ti] & 12) == 12).sum()), int(((bits[ti] & 8) > 0).sum() - ((bits[ti] & 12) == 12).sum()),
                           int(((bits[ti] & 12) == 12).sum()))
    # strata
    yr = np.asarray(dates.year)[ti]
    mo = np.asarray(dates.month)[ti]
    regc = X["region"]
    fire = Sd | Nd
    tt, cc = np.nonzero(fire)
    sS, sN = Sd[tt, cc], Nd[tt, cc]
    frp = X["frp"][ti][tt, cc]
    # regime of the fire cell-day, as of the day before
    prev = np.maximum(ti[tt] - 1, 0)
    rg = np.select([X["f3"][prev, cc], X["f30"][prev, cc], X["D7"][prev, cc]], REG[:3], REG[3])
    fd = pd.DataFrame({"S": sS, "N": sN, "year": yr[tt], "month": mo[tt], "region": [REGION_NAMES[i] for i in regc[cc]],
                       "frp": pd.cut(frp, [-1, 5, 15, 50, 1e9], labels=["FRP <5 MW", "5–15", "15–50", "≥50"]).astype(str), "regime": rg})

    def by(key):
        res = []
        for g, q in fd.groupby(key):
            r = lp(int((q["S"] & ~q["N"]).sum()), int((q["N"] & ~q["S"]).sum()), int((q["S"] & q["N"]).sum()))
            r[key] = str(g)
            res.append(r)
        return res

    for key in ("year", "month", "region", "frp", "regime"):
        out[f"by_{key}"] = by(key)
    # stratified Lincoln-Petersen (region x month): heterogeneous detectability biases the pooled estimate
    Nhat, obs = 0.0, 0
    for _, q in fd.groupby(["region", "month"]):
        nS, nN, nB = int((q["S"] & ~q["N"]).sum()), int((q["N"] & ~q["S"]).sum()), int((q["S"] & q["N"]).sum())
        obs += nS + nN + nB
        Nhat += (nS + nB) * (nN + nB) / nB if nB >= 5 else nS + nN + nB
    out["p_obs_union_stratified_region_month"] = r4(obs / Nhat)
    # oracle ceiling on the union label: an oracle that knows every detectable fire cell-day ranks them on top ->
    # AP = P_obs (binary oracle); one that also knows the fire size ranks big fires (seen more often) first.
    # Strata = FRP class (max FRP of the cell-day; biased up for cells seen by both, so the ceiling is approximate).
    st = []
    for r in out["by_frp"]:
        nS, nN, nB = r["nS_only"], r["nN_only"], r["both"]
        Nh = (nS + nB) * (nN + nB) / nB
        st.append({"frp": r["frp"], "obs": nS + nN + nB, "N_hat": Nh, "p_obs": (nS + nN + nB) / Nh, "q1": nB / (nN + nB), "q2": nB / (nS + nB)})
    st.sort(key=lambda s: -s["p_obs"])
    tot_obs, tot_N = sum(s["obs"] for s in st), sum(s["N_hat"] for s in st)
    ap_size, cum_o, cum_n = 0.0, 0.0, 0.0
    for s in st:
        cum_o += s["obs"]
        cum_n += s["N_hat"]
        ap_size += s["obs"] / tot_obs * cum_o / cum_n
    q = {s["frp"]: (s["q1"] + s["q2"]) / 2 for s in st}
    out["oracle_ceiling"] = {
        "p_obs_union_stratified_frp": r4(tot_obs / tot_N),
        "ap_binary_oracle_union_label": r4(tot_obs / tot_N),
        "ap_size_aware_oracle_union_label": r4(ap_size),
        "p_obs_one_sensor": r4(sum(s["N_hat"] * q[s["frp"]] for s in st) / tot_N),
        "p_obs_three_sensors_if_independent": r4(sum(s["N_hat"] * (1 - (1 - q[s["frp"]]) ** 3) for s in st) / tot_N),
        "strata": [{kk: (r4(v) if isinstance(v, float) else v) for kk, v in s.items()} for s in st]}
    return out


# ------------------------------------------------------------------ part 4: timing (24h)
def timing(d: dict, m: np.ndarray, X: dict, nm: str = "E9") -> dict:
    t0, c = d["t0"][m], d["cell"][m]
    y, a = d["y"][m] > 0, d["alert"][nm][m]
    reg = d["regime"][m]
    t1 = np.minimum(t0 + 1, X["T"] - 1)
    b = X["dn"][t1, c]
    day, night = (b & 3) > 0, (b & 12) > 0
    # night detection in the 3x3 at t0+1 (known after the ~01:30 pass, before the day pass)
    n3 = X["night3"][t1, c]
    seen_t0 = X["Y3"][t0, c]  # LU fire in the 3x3 on day t0 (what the model already knew)
    pos = y
    cat = np.select([day & night, night], ["cả đêm và ngày", "chỉ lượt đêm 01:30"], "chỉ lượt ngày 13:30")
    rows = []
    for r in REG + ["tất cả"]:
        q = pos & ((reg == r) if r != "tất cả" else True)
        if not q.any():
            continue
        rows.append({"regime": r, "pos": int(q.sum()),
                     "share_night_only": r4((cat[q] == "chỉ lượt đêm 01:30").mean()), "share_day_only": r4((cat[q] == "chỉ lượt ngày 13:30").mean()),
                     "share_both": r4((cat[q] == "cả đêm và ngày").mean()), "share_night_any": r4(night[q].mean()),
                     "share_night_in_3x3": r4(n3[q].mean()),
                     "recall_E9": r4(a[q].mean()),
                     "recall_E9_if_night3": r4(a[q & n3].mean()) if (q & n3).any() else None,
                     "fn_with_night3": int((q & ~a & n3).sum())})
    # positives the model could not know at t0 (no LU fire in the 3x3 on t0) but burning at ~01:30 of t0+1 in the 3x3:
    # an upper bound of what a sensor watching the afternoon / evening of t0 (geostationary) could reveal
    unk = pos & ~seen_t0
    fn = pos & ~a
    res = {"by_regime": rows,
           "pos_unknown_at_t0_share": r4(unk.sum() / pos.sum()),
           "of_unknown_burning_by_0130_share": r4((unk & n3).sum() / max(unk.sum(), 1)),
           "fn_share_with_night3": r4((fn & n3).sum() / max(fn.sum(), 1)),
           "fn_unknown_at_t0_share": r4((fn & ~seen_t0).sum() / max(fn.sum(), 1)),
           "fn_unknown_and_burning_by_0130_share": r4((fn & ~seen_t0 & n3).sum() / max(fn.sum(), 1))}
    return res


def main() -> None:
    ctx = ev40.scr.Ctx()
    S = ctx.S
    dates = pd.DatetimeIndex(S.dates)
    T, nC = len(dates), S.n_cells
    R = rv34.Raster(S.grid)
    ylu, y0 = np.load(LAB / "y_lu.npy"), np.load(LAB / "y_l0.npy")
    Y = ylu > 0
    pc = rv34.point_cubes(dates, nC)
    dn = dn_cube(dates, nC)
    agree = float((((dn > 0) == Y)[np.asarray(dates.year >= 2023)]).mean())
    log(f"day/night cube vs y_lu agreement 2023+: {agree:.5f}")
    clear = rv34.cloud_cube(dates, S.grid)
    f3, f7, f30 = past(Y, 3), past(Y, 7), past(Y, 30)
    D7 = R.dilate_days(f7)
    X = {"T": T, "nC": nC, "Y": Y, "f3": f3, "f7": f7, "f30": f30, "D7": D7, "dn": dn, "npts": pc["lu_npts"], "frp": pc["lu_maxfrp"],
         "sats": pc["lu_sats"], "nsens": np.load(LAB / "n_sensor_label.npy"), "region": np.asarray(S.region), "month": np.asarray(dates.month),
         "Y3": R.dilate_days(Y), "night3": R.dilate_days((dn & 12) > 0),
         "ff_rate": np.asarray(S.F["ff_rate_365d"]) if "ff_rate_365d" in S.F else None}
    log("cubes ready")
    res: dict = {"note": __doc__.split("\n")[0], "check_dn_vs_label": round(agree, 5), "windows": {}}
    res["label_ceiling"] = label_ceiling(X, R, dates)
    pl = res["label_ceiling"]["pooled"]
    log(f"label ceiling: {pl} | stratified P_obs {res['label_ceiling']['p_obs_union_stratified_region_month']}")
    for h, k in K.items():
        W = np.zeros_like(ylu)
        W0 = np.zeros_like(y0)
        for j in range(1, k + 1):
            W[:-j], W0[:-j] = np.maximum(W[:-j], ylu[j:]), np.maximum(W0[:-j], y0[j:])
        Wb = W > 0
        X.update({"k": k, "Wd": R.dilate_days(Wb), "late": rv34.window_any(Y, 3, start=k + 1),
                  "WS": rv34.window_any((dn & 5) > 0, k), "WN": rv34.window_any((dn & 10) > 0, k),
                  "other": rv34.window_any(pc["other_fire"], k) | rv34.window_any(pc["modis_fire"], k)})
        F = {f: ev40.fold_models(f, h, k, ctx, dates, W, W0) for f in FOLDS}
        d = {"fold": np.concatenate([np.full(len(F[f]["t0"]), f) for f in FOLDS]),
             "t0": np.concatenate([F[f]["t0"] for f in FOLDS]), "cell": np.concatenate([F[f]["cell"] for f in FOLDS]),
             "y": np.concatenate([F[f]["y"] for f in FOLDS]),
             "p": {nm: np.concatenate([F[f]["p"][nm] for f in FOLDS]) for nm in ev40.MODELS},
             "alert": {nm: np.concatenate([F[f]["alert"][nm] for f in FOLDS]) for nm in ev40.MODELS}}
        t0, c = d["t0"], d["cell"]
        assert (d["y"] > 0).sum() == Wb[t0, c].sum()
        d["regime"] = np.select([f3[t0, c], f30[t0, c], D7[t0, c]], REG[:3], REG[3])
        cl = np.nanmin(np.stack([clear[np.minimum(t0 + j, T - 1), c] for j in range(1, k + 1)]), axis=0)
        X["cloud"] = np.full(len(t0), np.nan, np.float32)
        X["cloud"][:] = cl
        d["A3"] = {}
        for nm in ("E9", "v5U"):
            Ac = cube_from_rows((T, nC), t0, c, d["alert"][nm])
            d["A3"][nm] = R.dilate_days(Ac)[t0, c]
        log(f"{h}: rows scored ({len(t0)}), weights T {F['T']['weights']}")
        Rw: dict = {}
        for gname, fs in GROUPS.items():
            m = np.isin(d["fold"], fs)
            Xm = dict(X)
            Xm["cloud"] = X["cloud"]
            Rg = {"E9": anatomy(d, "E9", m, Xm, full=True), "v5U": anatomy(d, "v5U", m, Xm, full=False),
                  "headroom_E9": headroom(d, m, X), "other_truths_E9": other_truths(d, m, X)}
            if h == "24h":
                Rg["timing_E9"] = timing(d, m, X)
            Rw[gname] = Rg
            e = Rg["E9"]
            log(f"{h} {gname}: E9 PR {e['pr_auc']} P {e['precision']} R {e['recall']} TP {e['TP']} FP {e['FP']} FN {e['FN']} | FP "
                f"{e['fp_anatomy_share']} | FN near {e['fn_near_miss_share']}")
            log(f"{h} {gname}: headroom " + " | ".join(f"{kk}: {vv['delta']}" for kk, vv in Rg['headroom_E9'].items() if kk != 'base'))
            log(f"{h} {gname}: other truths {Rg['other_truths_E9']}")
            if h == "24h":
                log(f"{h} {gname}: timing {Rg['timing_E9']}")
        res["windows"][h] = Rw
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"-> {OUT}")


if __name__ == "__main__":
    main()
