"""Grid 0.1° — error review of the ADOPTED model v5U + data health check. Local CPU, read-only, no training.

Part 1 — errors of v5U on the pseudo-tests 2023 (fold A) and 2024 (fold B), windows 24h and 72h, LU truth.
  Operating point = tier A policy (isotonic on the fold's tune year + F1 threshold), as in operations.
  FN (missed fire cell-days) and FP (false alarms) are split into mutually exclusive causes (priority order):
    FP: neighbour fire (3x3, same window) > late fire (cell burns 1-3 days after the window) > other fire in the cell
        (VIIRS agro/other/industrial point or MODIS point on the target day(s): the label excludes them) > cloud on the
        target day (MODIS Aqua 13:30 overpass clear share of the 0.25° cell < 50%) > cell burned in the last 7 days
        (persistence that stopped) > 'pure' false alarm
    FN: near miss (alert in the 3x3) > by as-of history: burning (<=3 d) / recurring (4-30 d) / neighbour / new
  Plus: label strength of TP vs FN (points, sensors, FRP), how far FN are below the threshold, and per-region /
  month / land-cover / sensor-count / cloud tables (PR-AUC, recall, precision, shares).
Part 2 — data health:
  label per year (cell-days, per valid day, share seen by both sensors, flicker), MODIS per year,
  feature drift of every [day, cell] input array (yearly mean, PSI 2023/2024/2025/2026 vs 2013-2022, NaN share),
  LightGBM gain importance of the 6 F5 production models (top features, groups, never-used features).
Output: data/05_multimodal_fusion/g010/g010_v5u_error_review.json (+ printed tables).
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/34_g010_v5u_error_review.py
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402
from vnfire.regions import REGION_NAMES  # noqa: E402

G = ROOT / "data" / "05_multimodal_fusion" / "g010"
FEAT = ROOT / "data" / "v5" / "cube" / "feat_lu"
V4F = ROOT / "data" / "v5" / "cube" / "v4feat_lu"
LAB = ROOT / "data" / "v5" / "cube" / "labels_lu"
INTERIM = ROOT / "data" / "v4" / "interim"
OBS = ROOT / "data" / "04_weather_risk_forecasting" / "external" / "mod14a1_observability_daily_460grid_2022h2_2026.parquet"
MODELS = G / "models_v5u"
OUT = G / "g010_v5u_error_review.json"
RUNS = {"A": G / "runs_v4screen_foldA_lu", "B": G / "runs_v4screen_lu"}
K = {"24h": 1, "72h": 3}
B3 = np.ones((3, 3), bool)
T0 = time.time()


def log(m):
    print(f"[review {time.time() - T0:6.0f}s] {m}", flush=True)


def safe_ap(y, p):
    return round(float(ap(y, p)), 4) if 0 < y.sum() < len(y) else None


def grp(df: pd.DataFrame, key: str) -> list[dict]:
    rows = []
    P, A = int(df["y"].sum()), int(df["alert"].sum())
    for g, d in df.groupby(key, observed=True):
        y, a = d["y"].to_numpy(bool), d["alert"].to_numpy(bool)
        rows.append({key: str(g), "rows": len(d), "pos": int(y.sum()), "base": round(float(y.mean()), 4), "pr_auc": safe_ap(y, d["p"].to_numpy()),
                     "recall": round(float((a & y).sum() / max(y.sum(), 1)), 3), "precision": round(float((a & y).sum() / max(a.sum(), 1)), 3),
                     "share_pos": round(float(y.sum() / max(P, 1)), 3), "share_alerts": round(float(a.sum() / max(A, 1)), 3),
                     "share_fp": None})
    nfp = int((df["alert"] & ~df["y"]).sum())
    for r, (g, d) in zip(rows, df.groupby(key, observed=True)):
        r["share_fp"] = round(float((d["alert"] & ~d["y"]).sum() / max(nfp, 1)), 3)
    return rows


class Raster:
    def __init__(self, grid):
        i = np.rint(grid["lat_center"].to_numpy() * 10).astype(int)
        j = np.rint(grid["lon_center"].to_numpy() * 10).astype(int)
        self.i, self.j = i - i.min(), j - j.min()
        self.shape = (self.i.max() + 1, self.j.max() + 1)

    def dilate_days(self, A: np.ndarray) -> np.ndarray:
        """(T, C) bool -> 3x3 dilation per day."""
        out = np.zeros_like(A, dtype=bool)
        for t in range(A.shape[0]):
            r = np.zeros(self.shape, bool)
            r[self.i, self.j] = A[t]
            out[t] = ndimage.binary_dilation(r, structure=B3)[self.i, self.j]
        return out


def window_any(A: np.ndarray, k: int, start: int = 1) -> np.ndarray:
    """W[t] = any(A[t+start .. t+start+k-1])"""
    W = np.zeros_like(A, dtype=bool)
    for j in range(start, start + k):
        W[:-j] |= A[j:]
    return W


def point_cubes(dates: pd.DatetimeIndex, nC: int) -> dict:
    """dense (T, C) cubes from the FIRMS / MODIS points: LU points, sensors, max FRP, other-class fire, MODIS fire."""
    T = len(dates)
    d0 = dates[0]
    pts = pd.concat([pd.read_parquet(INTERIM / "firms_points.parquet",
                                     columns=["satellite", "confidence", "frp", "vn_date", "cell_idx", "fire_class"]),
                     pd.read_parquet(INTERIM / "firms_nrt_points.parquet",
                                     columns=["satellite", "confidence", "frp", "vn_date", "cell_idx", "fire_class"])
                     if (INTERIM / "firms_nrt_points.parquet").is_file() else None], ignore_index=True)
    pts = pts[(pts["cell_idx"] >= 0) & (pts["cell_idx"] < nC)]
    pts["t"] = (pd.to_datetime(pts["vn_date"]) - d0).dt.days.astype(int)
    pts = pts[(pts["t"] >= 0) & (pts["t"] < T)].drop_duplicates()
    cls = pts["fire_class"].astype(str)
    lu = pts[cls.isin(["forest", "wildland"])]
    oth = pts[cls.isin(["agro", "other", "industrial"])]
    out = {}
    g = lu.groupby(["t", "cell_idx"])
    n = g.size()
    out["lu_npts"] = np.zeros((T, nC), np.int16)
    out["lu_npts"][n.index.get_level_values(0), n.index.get_level_values(1)] = np.minimum(n.to_numpy(), 32000)
    fr = g["frp"].max()
    out["lu_maxfrp"] = np.zeros((T, nC), np.float32)
    out["lu_maxfrp"][fr.index.get_level_values(0), fr.index.get_level_values(1)] = fr.to_numpy()
    sb = lu.assign(s1=lu["satellite"] == "N", s2=lu["satellite"] == "N20", s4=lu["satellite"] == "N21").groupby(["t", "cell_idx"])[["s1", "s2", "s4"]].max()
    ns = sb["s1"].astype(int) + 2 * sb["s2"].astype(int) + 4 * sb["s4"].astype(int)
    out["lu_sats"] = np.zeros((T, nC), np.int8)
    out["lu_sats"][ns.index.get_level_values(0), ns.index.get_level_values(1)] = ns.to_numpy()
    hh = lu[lu["confidence"] == "h"].groupby(["t", "cell_idx"]).size()
    out["lu_high"] = np.zeros((T, nC), bool)
    out["lu_high"][hh.index.get_level_values(0), hh.index.get_level_values(1)] = True
    o = oth.groupby(["t", "cell_idx"]).size()
    out["other_fire"] = np.zeros((T, nC), bool)
    out["other_fire"][o.index.get_level_values(0), o.index.get_level_values(1)] = True
    m = pd.read_parquet(INTERIM / "modis_points.parquet", columns=["vn_date", "cell_idx"])
    m = m[(m["cell_idx"] >= 0) & (m["cell_idx"] < nC)]
    m["t"] = (pd.to_datetime(m["vn_date"]) - d0).dt.days.astype(int)
    m = m[(m["t"] >= 0) & (m["t"] < T)]
    out["modis_fire"] = np.zeros((T, nC), bool)
    out["modis_fire"][m["t"].to_numpy(), m["cell_idx"].to_numpy()] = True
    out["sat_year"] = pts.assign(y=pd.to_datetime(pts["vn_date"]).dt.year)[cls.isin(["forest", "wildland"])].groupby(["y", "satellite"]).size()
    return out


def cloud_cube(dates: pd.DatetimeIndex, grid: pd.DataFrame) -> np.ndarray:
    """(T, C) clear-sky share at the Aqua 13:30 overpass (MODIS 1 km FireMask, 0.25° cell), NaN where not fetched."""
    T, nC = len(dates), len(grid)
    o = pd.read_parquet(OBS, columns=["obs_date", "grid_id", "aqua_npx", "aqua_obs"])
    o["t"] = (pd.to_datetime(o["obs_date"]) - dates[0]).dt.days
    o = o[(o["t"] >= 0) & (o["t"] < T) & (o["aqua_npx"] > 0)]
    gid = o["grid_id"].str.split("_", expand=True)
    o["lat"], o["lon"] = gid[2].astype(int) / 100.0, gid[3].astype(int) / 100.0
    cells = o[["grid_id", "lat", "lon"]].drop_duplicates("grid_id").reset_index(drop=True)
    # nearest 0.25° cell centre for every 0.1° cell
    la, lo = grid["lat_center"].to_numpy(), grid["lon_center"].to_numpy()
    dd = (la[:, None] - cells["lat"].to_numpy()[None]) ** 2 + (lo[:, None] - cells["lon"].to_numpy()[None]) ** 2
    near = dd.argmin(1)
    gi = {g: i for i, g in enumerate(cells["grid_id"])}
    o["gi"] = o["grid_id"].map(gi)
    M = np.full((T, len(cells)), np.nan, np.float32)
    M[o["t"].to_numpy(), o["gi"].to_numpy()] = (o["aqua_obs"] / o["aqua_npx"]).to_numpy()
    return M[:, near]


def part1(S, R, pc, clear) -> dict:
    dates = pd.DatetimeIndex(S.dates)
    T, nC = len(dates), S.n_cells
    Y = np.load(LAB / "y_lu.npy") > 0
    nsens = np.load(LAB / "n_sensor_label.npy")
    reg = np.asarray(S.region)
    forest_ratio = S.grid["forest_ratio"].to_numpy(float) if "forest_ratio" in S.grid else np.zeros(nC)
    cs = np.cumsum(Y, 0, dtype=np.int32)

    def past(w):  # fire in the cell during t-w+1..t
        o = cs.copy()
        o[w:] -= cs[:-w]
        return o > 0

    f3, f7, f30 = past(3), past(7), past(30)
    D7 = R.dilate_days(f7)
    rain = np.asarray(S.F["rain24"])
    res = {}
    for h, k in K.items():
        W = window_any(Y, k)
        Wd = R.dilate_days(W)
        late = window_any(Y, 3, start=k + 1)
        other = window_any(pc["other_fire"], k) | window_any(pc["modis_fire"], k)
        frames = []
        for fold in ("A", "B"):
            r = pickle.loads((RUNS[fold] / f"A_new+blendU_{h}.pkl").read_bytes())["parts"]
            tu, ev = r["tune"], r["eval"]
            yt = W[tu["t0"].astype(int), tu["cell"].astype(int)]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tu["p"], yt)
            th = best_f1_threshold(yt.astype(np.int8), iso.predict(tu["p"]))
            t0, c = ev["t0"].astype(np.int64), ev["cell"].astype(np.int64)
            pcal = iso.predict(ev["p"])
            d = pd.DataFrame({"fold": fold, "t0": t0, "cell": c, "p": ev["p"].astype(float), "pc": pcal, "rel": pcal / th,
                              "alert": pcal >= th, "y": W[t0, c]})
            frames.append(d)
        d = pd.concat(frames, ignore_index=True)
        t0, c = d["t0"].to_numpy(), d["cell"].to_numpy()
        y, a = d["y"].to_numpy(bool), d["alert"].to_numpy(bool)
        # alert in the 3x3 of a cell, same day (near miss for FN)
        A3 = np.zeros(len(d), bool)
        for fold, dd in d.groupby("fold"):
            for tt, g in dd.groupby("t0"):
                fl = np.zeros(nC, bool)
                fl[g["cell"].to_numpy()[g["alert"].to_numpy()]] = True
                rr = np.zeros(R.shape, bool)
                rr[R.i, R.j] = fl
                A3[g.index.to_numpy()] = ndimage.binary_dilation(rr, structure=B3)[R.i, R.j][g["cell"].to_numpy()]
        tt1 = np.minimum(t0 + 1, T - 1)
        cl = np.nanmin(np.stack([clear[np.minimum(t0 + j, T - 1), c] for j in range(1, k + 1)]), axis=0)
        d["regime"] = np.select([f3[t0, c], f30[t0, c], D7[t0, c]], ["1 đang cháy (≤3 ngày)", "2 tái phát (4–30 ngày)", "3 lân cận cháy (7 ngày)"],
                                "4 cháy mới (3×3 sạch 7 ngày)")
        d["region"] = [REGION_NAMES[i] for i in reg[c]]
        d["month"] = dates[t0 + 1].month
        d["forest"] = pd.cut(forest_ratio[c], [-0.01, 0.1, 0.3, 0.6, 1.01], labels=["rừng <10%", "10–30%", "30–60%", "≥60%"])
        d["sensors"] = np.where(nsens[tt1] >= 2, "2 vệ tinh", "1 vệ tinh")
        d["cloud"] = pd.cut(cl, [-0.01, 0.25, 0.5, 0.75, 1.01], labels=["trời quang <25%", "25–50%", "50–75%", "≥75%"])
        d.loc[np.isnan(cl), "cloud"] = np.nan
        d["rain_t1"] = pd.cut(rain[tt1, c], [-1, 0.1, 5, 1e9], labels=["không mưa", "mưa nhẹ <5mm", "mưa ≥5mm"])
        tp, fp, fn = a & y, a & ~y, ~a & y
        R_ = {"rows": int(len(d)), "pos": int(y.sum()), "alerts": int(a.sum()), "TP": int(tp.sum()), "FP": int(fp.sum()), "FN": int(fn.sum()),
              "precision": round(float(tp.sum() / max(a.sum(), 1)), 4), "recall": round(float(tp.sum() / max(y.sum(), 1)), 4),
              "pr_auc": safe_ap(y, d["p"].to_numpy()), "alerts_per_day": round(float(a.sum() / d.groupby(['fold', 't0']).ngroups), 1)}
        # ---- FP anatomy
        idx = np.nonzero(fp)[0]
        fpc = np.select([Wd[t0[idx], c[idx]], late[t0[idx], c[idx]], other[t0[idx], c[idx]],
                         np.nan_to_num(cl[idx], nan=1.0) < 0.5, f7[t0[idx], c[idx]]],
                        ["1 cháy ở ô kề (3×3) cùng cửa sổ", "2 cháy muộn 1–3 ngày sau cửa sổ", "3 có lửa khác loại (nông nghiệp/MODIS) trong ô",
                         "4 mây che ≥50% lúc vệ tinh qua", "5 ô vừa cháy ≤7 ngày, đã tắt"], "6 báo giả thật (không có dấu hiệu)")
        R_["fp_anatomy"] = {kk: int(v) for kk, v in pd.Series(fpc).value_counts().sort_index().items()}
        # non-exclusive FP flags (how often each explanation applies)
        R_["fp_flags_share"] = {
            "cháy ô kề": round(float(Wd[t0[idx], c[idx]].mean()), 3), "cháy muộn": round(float(late[t0[idx], c[idx]].mean()), 3),
            "lửa khác loại": round(float(other[t0[idx], c[idx]].mean()), 3),
            "mây ≥50%": round(float((np.nan_to_num(cl[idx], nan=1.0) < 0.5).mean()), 3),
            "chỉ 1 vệ tinh": round(float((nsens[tt1[idx]] < 2).mean()), 3), "vừa cháy ≤7 ngày": round(float(f7[t0[idx], c[idx]].mean()), 3)}
        # ---- FN anatomy
        idx = np.nonzero(fn)[0]
        R_["fn_regime_x_nearmiss"] = pd.crosstab(d["regime"].to_numpy()[idx], np.where(A3[idx], "có cảnh báo ở ô kề", "không cảnh báo quanh")).to_dict()
        R_["fn_near_miss_share"] = round(float(A3[idx].mean()), 3)
        R_["fn_below_threshold"] = {"≥50% ngưỡng": round(float((d["rel"].to_numpy()[idx] >= 0.5).mean()), 3),
                                    "10–50%": round(float(((d["rel"].to_numpy()[idx] >= 0.1) & (d["rel"].to_numpy()[idx] < 0.5)).mean()), 3),
                                    "<10% ngưỡng": round(float((d["rel"].to_numpy()[idx] < 0.1).mean()), 3)}
        R_["by_regime"] = grp(d, "regime")
        # ---- label strength of positives (target day t0+1 only for 24h; whole window for 72h: max over days)
        pos = np.nonzero(y)[0]
        npts = np.max(np.stack([pc["lu_npts"][np.minimum(t0[pos] + j, T - 1), c[pos]] for j in range(1, k + 1)]), 0)
        frp = np.max(np.stack([pc["lu_maxfrp"][np.minimum(t0[pos] + j, T - 1), c[pos]] for j in range(1, k + 1)]), 0)
        sats = np.max(np.stack([pc["lu_sats"][np.minimum(t0[pos] + j, T - 1), c[pos]] for j in range(1, k + 1)]), 0)
        nsb = np.max(np.stack([nsens[np.minimum(t0[pos] + j, T - 1)] for j in range(1, k + 1)]), 0)
        dp = pd.DataFrame({"y": True, "alert": a[pos], "p": d["p"].to_numpy()[pos],
                           "strength": pd.cut(npts, [-1, 0, 1, 3, 1e9], labels=["0 điểm (chỉ NRT/khác)", "1 điểm", "2–3 điểm", "≥4 điểm"]),
                           "frp": pd.cut(frp, [-1, 5, 15, 50, 1e9], labels=["FRP <5 MW", "5–15", "15–50", "≥50"]),
                           "seen_by": np.where(nsb < 2, "ngày chỉ có 1 vệ tinh", np.where(sats == 3, "cả 2 vệ tinh thấy", "chỉ 1 trong 2 vệ tinh thấy"))})
        for key in ("strength", "frp", "seen_by"):
            rows = []
            for g, dd in dp.groupby(key, observed=True):
                rows.append({key: str(g), "pos": len(dd), "share_pos": round(len(dd) / len(dp), 3), "recall": round(float(dd["alert"].mean()), 3)})
            R_[f"pos_by_{key}"] = rows
        for key in ("region", "month", "forest", "sensors", "cloud", "rain_t1"):
            R_[f"by_{key}"] = grp(d.dropna(subset=[key]) if key == "cloud" else d, key)
        # weak-label check: PR-AUC if one-point / one-sensor positives were dropped from the truth (rows removed)
        weak = np.zeros(len(d), bool)
        weak[pos] = (npts <= 1) & (sats != 3)
        R_["pr_auc_without_weak_pos"] = safe_ap(y[~weak], d["p"].to_numpy()[~weak])
        R_["weak_pos_share"] = round(float(weak.sum() / max(y.sum(), 1)), 3)
        res[h] = R_
        log(f"{h}: TP {R_['TP']} FP {R_['FP']} FN {R_['FN']} | FP {R_['fp_anatomy']} | FN near-miss {R_['fn_near_miss_share']}")
    return res


def psi(base: np.ndarray, x: np.ndarray, bins: int = 10) -> float:
    base, x = base[np.isfinite(base)], x[np.isfinite(x)]
    if len(base) < 100 or len(x) < 100:
        return float("nan")
    q = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    q[0], q[-1] = -np.inf, np.inf
    pb = np.histogram(base, q)[0] / len(base) + 1e-4
    px = np.histogram(x, q)[0] / len(x) + 1e-4
    return float(np.sum((px - pb) * np.log(px / pb)))


def part2(S, pc) -> dict:
    dates = pd.DatetimeIndex(S.dates)
    yr = np.asarray(dates.year)
    Y = np.load(LAB / "y_lu.npy") > 0
    valid = np.asarray(S.label_valid)
    nsens = np.load(LAB / "n_sensor_label.npy")
    out: dict = {"label_by_year": []}
    for y_ in range(2012, 2027):
        m = (yr == y_) & valid
        if not m.any():
            continue
        both = (pc["lu_sats"][m] == 3)
        a, b, cc = Y[:-2][m[1:-1]], Y[1:-1][m[1:-1]], Y[2:][m[1:-1]]
        flick = float(((a & cc) & ~b).sum() / max((a & cc).sum(), 1))
        out["label_by_year"].append({"year": y_, "valid_days": int(m.sum()), "two_sensor_days": int((nsens[m] >= 2).sum()),
                                     "fire_cell_days": int(Y[m].sum()), "per_valid_day": round(float(Y[m].sum() / m.sum()), 1),
                                     "share_seen_by_both": round(float(both.sum() / max(Y[m].sum(), 1)), 3),
                                     "flicker": round(flick, 3), "modis_cell_days": int(pc["modis_fire"][yr == y_].sum()),
                                     "other_class_cell_days": int(pc["other_fire"][yr == y_].sum())})
    out["viirs_points_by_year_sat"] = {f"{a}_{b}": int(v) for (a, b), v in pc["sat_year"].items()}
    # ---- drift of every input array
    base_m = (yr >= 2013) & (yr <= 2022)
    rng = np.random.default_rng(0)
    rows = []
    arrays = sorted(FEAT.glob("*.npy")) + sorted(V4F.glob("*.npy"))
    for f in arrays:
        if f.stem in ("dates", "y_fire", "label_valid"):
            continue
        A = np.load(f, mmap_mode="r")
        if A.ndim != 2 or A.shape[0] != len(dates):
            continue
        bd = np.nonzero(base_m)[0]
        bs = np.asarray(A[np.sort(rng.choice(bd, 400, replace=False))], dtype=np.float64).ravel()
        sd = np.nanstd(bs) or 1.0
        r = {"name": f.stem, "src": f.parent.name, "base_mean": round(float(np.nanmean(bs)), 4), "base_nan": round(float(np.isnan(bs).mean()), 3)}
        for y_ in (2023, 2024, 2025, 2026):
            dd = np.nonzero(yr == y_)[0]
            xs = np.asarray(A[np.sort(rng.choice(dd, min(200, len(dd)), replace=False))], dtype=np.float64).ravel()
            r[f"psi_{y_}"] = round(psi(bs, xs), 3)
            r[f"smd_{y_}"] = round(float((np.nanmean(xs) - np.nanmean(bs)) / sd), 3)
            r[f"nan_{y_}"] = round(float(np.isnan(xs).mean()), 3)
        rows.append(r)
    out["drift"] = sorted(rows, key=lambda r: -np.nan_to_num(max(r["psi_2023"], r["psi_2024"], r["psi_2025"])))
    log(f"drift: {len(rows)} arrays")
    # ---- LightGBM importance of the production (F5) models
    import lightgbm as lgb
    imp: dict = {}
    for f in sorted(MODELS.glob("A_new+*.txt")):
        b = lgb.Booster(model_file=str(f))
        g = b.feature_importance("gain")
        for n, v in zip(b.feature_name(), g / g.sum()):
            imp.setdefault(n, []).append(float(v))
    mean = {n: float(np.mean(v)) for n, v in imp.items()}
    srt = sorted(mean.items(), key=lambda x: -x[1])
    out["importance_top30"] = [[n, round(v, 4)] for n, v in srt[:30]]
    out["importance_zero"] = [n for n, v in srt if v < 1e-4]
    out["importance_cum_top20"] = round(sum(v for _, v in srt[:20]), 3)

    def group(n):
        if n.startswith("nwp_") or n == "W_clim_ff":
            return "dự báo thời tiết (NWP mô phỏng)"
        if n.startswith("s_"):
            return "tĩnh (rừng, dân, đường, địa hình)"
        if n.startswith("T_") or n.startswith("t0_clim") or n == "lead_days":
            return "lịch + khí hậu học"
        if n.startswith("r_") or n.startswith("region"):
            return "vùng"
        if any(n.startswith(p) for p in ("ff_", "nb", "days_since", "frp", "wild", "agro", "vall", "anyf", "modis", "n_modis", "n_viirs", "ep_",
                                         "dist_", "upw", "upcos", "d_ff", "d_nb", "d_persist", "label_valid", "n_ff")):
            return "lịch sử cháy"
        if n in ("ndvi", "evi", "ndmi", "lst") or n.endswith(("_anom", "_chg32", "_age")) and not n.startswith("swvl"):
            return "MODIS thực vật / nhiệt độ bề mặt"
        if n.startswith("swvl"):
            return "độ ẩm đất"
        if n in ("u13", "v13"):
            return "gió (hướng)"
        if n.startswith("nsens"):
            return "số vệ tinh"
        return "thời tiết hiện tại + chỉ số FWI"

    gs: dict = {}
    for n, v in mean.items():
        gs[group(n)] = gs.get(group(n), 0.0) + v
    out["importance_by_group"] = {k_: round(v, 3) for k_, v in sorted(gs.items(), key=lambda x: -x[1])}
    return out


def main() -> None:
    S = FeatureStore(feat_dir=FEAT, mmap=True)
    R = Raster(S.grid)
    dates = pd.DatetimeIndex(S.dates)
    pc = point_cubes(dates, S.n_cells)
    # consistency check: LU from points == y_lu on 2023-2024 (both SP archive years)
    Y = np.load(LAB / "y_lu.npy") > 0
    m = np.asarray((dates.year == 2023) | (dates.year == 2024))
    agree = float(((pc["lu_npts"][m] > 0) == Y[m]).mean())
    log(f"points -> LU agreement on 2023-24: {agree:.5f} (fire cell-days pts {int((pc['lu_npts'][m] > 0).sum())} vs y_lu {int(Y[m].sum())})")
    clear = cloud_cube(dates, S.grid)
    log(f"cloud cube: share of 2023-24 cell-days with data {float(np.isfinite(clear[m]).mean()):.3f}")
    res = {"check_points_vs_label": round(agree, 5)}
    res["errors"] = part1(S, R, pc, clear)
    res["data"] = part2(S, pc)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"-> {OUT}")


if __name__ == "__main__":
    main()
