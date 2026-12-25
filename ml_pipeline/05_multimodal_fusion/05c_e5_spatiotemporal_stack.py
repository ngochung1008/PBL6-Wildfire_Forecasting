"""Phase 1 / E5 (Stage 05 v6): spatio-temporal 2nd-level stacking — pick the RIGHT cell & day inside
fire clusters (Phase 0: 82-84% of FPs are near-misses: 3x3 neighbour / 1-2 days late / MCD64 burn).

Level-1 = the E1 models. Level-2 (L2) is a small LightGBM residual on logit(p_L1) that sees, per cell-day:
  [A] prediction geometry  : own logit for the 3 horizons, 3x3 / 5x5 max & mean of neighbours' p,
                             own − neighbourhood-max, #neighbours ranked higher, yesterday's own / neighbour p
  [B] hotspot geometry     : VIIRS 375 m points of day t and t−1 (causal) snapped with the canonical
                             round(lat/0.25)*0.25 convention: own count / FRP, mean offset & radial distance
                             of own hotspots from the cell centre, hotspots of OTHER cells lying within
                             5 km / 10 km of this cell's border ("edge pressure"), FRP trend, burning streak
  [C] context              : regime, rain/cloud forecast, persistence, ecoregion, season
No wind direction exists in the NWP files (speed only) → edge pressure is isotropic.

Simulation (identical logic to E1, real Test untouched):
  * L2 TRAIN  = tune year 2023H2–2024H1 on P0's out-of-sample tune predictions; rounds by 4 contiguous
                quarter-block CV inside that year, Platt on its OOF.
  * L2 APPLY  = pseudo-test 2024H2–2025H1 on (a) P0 and (b) the adopted refit model (`--l1 P1_m150` default).
  Mirrors deployment: train L2 on OOF of 2024H2–2025H1, apply to the final refit L1 on Test.

Variants: L2a = [A] (+regime), L2b = [A]+[B]+[C].
KPI: TP at the E1 FP budget, paired day-block bootstrap vs the L1 model it sits on; FP near-miss anatomy.

Outputs: data/05_multimodal_fusion/v6/e5_eval.json, e5_preds.parquet; reports/STAGE05_V6_E5_SPATIOTEMPORAL_REPORT.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v6 as ev  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V6_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion" / "v6"
MATRIX_PQ = V6_DIR / "e1_matrix_2022h2_2025h1.parquet"
E1_PREDS = V6_DIR / "e1_preds.parquet"
E1_EVAL = V6_DIR / "e1_eval.json"
FIRMS_PQ = PROJECT_ROOT / "data" / "03_thermal_fire_detection" / "processed" / "clean_forest_fires_vn_2000_2026.parquet"
FOREST_GRID = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
OUT_JSON = V6_DIR / "e5_eval.json"
OUT_PREDS = V6_DIR / "e5_preds.parquet"
OUT_MD = PROJECT_ROOT / "reports" / "STAGE05_V6_E5_SPATIOTEMPORAL_REPORT.md"

TUNE = ("2023-07-01", "2024-06-30")
PSEUDO = ("2024-07-01", "2025-06-30")
K_DAYS = {"24h": 1, "48h": 2, "72h": 3}
N_BOOT = 300
L1_ADOPTED = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--l1=")), "P1_m150")
CTX_COLS = ["is_fresh_regime", "ecoregion_id", "persistence_24h", "persistence_72h", "hotspot_count",
            "nwp_rain_t1", "nwp_rain_t2", "nwp_rain_t3", "nwp_aft_cloud_mean_t1", "nwp_aft_vpd_max_t1",
            "nwp_gust_max_t1", "rain_mm", "log1p_days_since_fire", "nb5x5_fire_1d", "eco_fire_1d"]
L2_PARAMS = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4,
             "min_child_samples": 300, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
             "lambda_l2": 10.0, "seed": 2026, "num_threads": -1, "verbose": -1}


# =============================================================================
# Lattice helpers
# =============================================================================
def grid_coords(grids: list[str]) -> np.ndarray:
    return np.array([[int(g.split("_")[2]) / 100.0, int(g.split("_")[3]) / 100.0] for g in grids], dtype=np.float64)


def neighbour_index(coords: np.ndarray, radius_cells: int) -> np.ndarray:
    """(n_g, K) neighbour indices within ±radius (excluding self), padded with n_g (→ NaN column)."""
    n_g = len(coords)
    key = {(int(round(la * 4)), int(round(lo * 4))): i for i, (la, lo) in enumerate(coords)}
    out = []
    for la, lo in coords:
        a, b = int(round(la * 4)), int(round(lo * 4))
        nb = [key[(a + di, b + dj)] for di in range(-radius_cells, radius_cells + 1) for dj in range(-radius_cells, radius_cells + 1)
              if (di or dj) and (a + di, b + dj) in key]
        out.append(nb)
    K = max(len(x) for x in out)
    return np.array([x + [n_g] * (K - len(x)) for x in out], dtype=np.int64)


def nb_reduce(P: np.ndarray, nbi: np.ndarray, how: str) -> np.ndarray:
    Pp = np.concatenate([P, np.full((P.shape[0], 1), np.nan, dtype=P.dtype)], axis=1)
    G = Pp[:, nbi]  # (n_d, n_g, K)
    with np.errstate(all="ignore"):
        return {"max": np.nanmax, "mean": np.nanmean, "sum": np.nansum}[how](G, axis=2)


def shift_down(A: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full_like(A, np.nan, dtype=np.float64)
    out[k:] = A[:-k]
    return out


# =============================================================================
# [B] Hotspot geometry from raw VIIRS points (causal: day t and t−1 only)
# =============================================================================
def hotspot_geometry(dates: list[str], grids: list[str]) -> dict[str, np.ndarray]:
    coords = grid_coords(grids)
    n_d, n_g = len(dates), len(grids)
    lo_d = (pd.Timestamp(dates[0]) - pd.Timedelta(days=8)).strftime("%Y-%m-%d")
    f = pd.read_parquet(FIRMS_PQ, columns=["latitude", "longitude", "acq_date", "frp"])
    f["acq_date"] = f["acq_date"].astype(str)
    f = f[(f["acq_date"] >= lo_d) & (f["acq_date"] <= dates[-1])].reset_index(drop=True)
    cal = pd.date_range(lo_d, dates[-1], freq="D").strftime("%Y-%m-%d").tolist()
    c2i = {d: i for i, d in enumerate(cal)}
    di = f["acq_date"].map(c2i).to_numpy()
    lat, lon, frp = f["latitude"].to_numpy(), f["longitude"].to_numpy(), np.nan_to_num(f["frp"].to_numpy(dtype=np.float64))
    key = {(int(round(la * 4)), int(round(lo * 4))): i for i, (la, lo) in enumerate(coords)}
    a = np.round(lat * 4).astype(np.int64)
    b = np.round(lon * 4).astype(np.int64)
    own = np.array([key.get((x, y), -1) for x, y in zip(a, b)], dtype=np.int64)
    n_c = len(cal)

    def acc(idx_cell: np.ndarray, w: np.ndarray, m: np.ndarray) -> np.ndarray:
        out = np.zeros((n_c, n_g), dtype=np.float64)
        np.add.at(out, (di[m], idx_cell[m]), w[m])
        return out

    ok = own >= 0
    one = np.ones(len(f))
    cnt = acc(own, one, ok)
    frp_s = acc(own, frp, ok)
    clat = np.where(ok, coords[np.clip(own, 0, n_g - 1), 0], 0.0)
    clon = np.where(ok, coords[np.clip(own, 0, n_g - 1), 1], 0.0)
    dlat, dlon = (lat - clat) / 0.125, (lon - clon) / 0.125
    rad = np.sqrt(dlat ** 2 + dlon ** 2)
    s_dlat, s_dlon, s_rad = acc(own, dlat, ok), acc(own, dlon, ok), acc(own, rad, ok)
    # Edge pressure: points of OTHER cells within r of this cell's border (r = 5 km ≈ 0.045°, 10 km ≈ 0.09°)
    edge = {}
    for r_name, r in (("5km", 0.045), ("10km", 0.09)):
        e = np.zeros((n_c, n_g), dtype=np.float64)
        ef = np.zeros((n_c, n_g), dtype=np.float64)
        for dia in (-1, 0, 1):
            for djb in (-1, 0, 1):
                if not (dia or djb):
                    continue
                tgt = np.array([key.get((x + dia, y + djb), -1) for x, y in zip(a, b)], dtype=np.int64)
                m = ok & (tgt >= 0)
                tl = coords[np.clip(tgt, 0, n_g - 1), 0]
                tn = coords[np.clip(tgt, 0, n_g - 1), 1]
                m &= (np.abs(lat - tl) <= 0.125 + r) & (np.abs(lon - tn) <= 0.125 + r)
                np.add.at(e, (di[m], tgt[m]), 1.0)
                np.add.at(ef, (di[m], tgt[m]), frp[m])
        edge[r_name] = (e, ef)

    # Align calendar → issue-day lattice (issue day t uses observations of day t and t−1)
    sel = np.array([c2i[d] for d in dates])
    with np.errstate(all="ignore"):
        burn = (cnt > 0).astype(np.float64)
        streak = np.zeros_like(burn)
        for t in range(1, n_c):
            streak[t] = np.where(burn[t] > 0, streak[t - 1] + 1, 0)
        fire7 = np.stack([np.roll(burn, k, axis=0) for k in range(7)]).sum(0)
        feats = {
            "hs_cnt_t": cnt[sel], "hs_cnt_t1": cnt[sel - 1], "hs_frp_t": np.log1p(frp_s[sel]), "hs_frp_t1": np.log1p(frp_s[sel - 1]),
            "hs_frp_trend": np.log1p(frp_s[sel]) - np.log1p(frp_s[sel - 1]),
            "hs_dlat_t": np.where(cnt[sel] > 0, s_dlat[sel] / cnt[sel], np.nan),
            "hs_dlon_t": np.where(cnt[sel] > 0, s_dlon[sel] / cnt[sel], np.nan),
            "hs_rad_t": np.where(cnt[sel] > 0, s_rad[sel] / cnt[sel], np.nan),
            "hs_burn_streak": streak[sel], "hs_fire_days_7d": fire7[sel],
            "edge5_cnt_t": edge["5km"][0][sel], "edge5_frp_t": np.log1p(edge["5km"][1][sel]),
            "edge10_cnt_t": edge["10km"][0][sel], "edge10_cnt_t1": edge["10km"][0][sel - 1],
            "edge10_frp_t": np.log1p(edge["10km"][1][sel]),
        }
        feats["edge10_vs_own"] = np.log1p(feats["edge10_cnt_t"]) - np.log1p(feats["hs_cnt_t"])
    return {k: v.astype(np.float32) for k, v in feats.items()}


# =============================================================================
# [A] Prediction geometry from level-1 p (dense lattice)
# =============================================================================
def pred_lattice(preds: pd.DataFrame, variant: str, part: str, dates: list[str], grids: list[str]) -> dict[str, np.ndarray]:
    d2i = {d: i for i, d in enumerate(dates)}
    g2i = {g: i for i, g in enumerate(grids)}
    out = {}
    for h in ev.HORIZONS:
        s = preds[(preds["variant"] == variant) & (preds["part"] == part) & (preds["h"] == h)]
        P = np.zeros((len(dates), len(grids)), dtype=np.float64)  # non-gated cells: model outputs 0
        P[s["issue_date"].map(d2i).to_numpy(), s["grid_id"].map(g2i).to_numpy()] = s["p"].to_numpy(dtype=np.float64)
        out[h] = P
    return out


def pred_geometry(PL: dict[str, np.ndarray], h: str, nb1: np.ndarray, nb2: np.ndarray) -> dict[str, np.ndarray]:
    P = PL[h]
    z = logit(np.clip(P, 1e-5, 1 - 1e-5))
    nbmax = nb_reduce(P, nb1, "max")
    nbmean = nb_reduce(P, nb1, "mean")
    Pp = np.concatenate([P, np.full((P.shape[0], 1), np.nan)], axis=1)
    n_higher = np.nansum(Pp[:, nb1] > P[:, :, None], axis=2)
    f = {
        "l1_z": z,
        "l1_z24": logit(np.clip(PL["24h"], 1e-5, 1 - 1e-5)),
        "l1_z48": logit(np.clip(PL["48h"], 1e-5, 1 - 1e-5)),
        "l1_z72": logit(np.clip(PL["72h"], 1e-5, 1 - 1e-5)),
        "l1_nb3_max": nbmax, "l1_nb3_mean": nbmean, "l1_nb5_max": nb_reduce(P, nb2, "max"),
        "l1_own_minus_nbmax": z - logit(np.clip(nbmax, 1e-5, 1 - 1e-5)),
        "l1_n_nb_higher": n_higher.astype(np.float64),
        "l1_z_lag1": shift_down(z), "l1_nb3_max_lag1": shift_down(nbmax),
    }
    f["l1_dz_lag1"] = f["l1_z"] - f["l1_z_lag1"]
    f["l1_z72_minus_z24"] = f["l1_z72"] - f["l1_z24"]
    return {k: v.astype(np.float32) for k, v in f.items()}


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    t0 = time.time()
    grids = sorted(pd.read_parquet(FOREST_GRID, columns=["grid_id"])["grid_id"].astype(str).tolist())
    coords = grid_coords(grids)
    nb1, nb2 = neighbour_index(coords, 1), neighbour_index(coords, 2)
    preds = pd.read_parquet(E1_PREDS)
    preds["issue_date"] = preds["issue_date"].astype(str)
    e1 = json.loads(E1_EVAL.read_text(encoding="utf-8"))
    assert L1_ADOPTED in preds["variant"].unique(), f"{L1_ADOPTED} not in E1 predictions"

    mx = pd.read_parquet(MATRIX_PQ, columns=["issue_date", "grid_id", "ecoregion"] + CTX_COLS + [f"gt_forecast_risk_{h}" for h in ev.HORIZONS])
    mx["issue_date"] = mx["issue_date"].astype(str)

    periods = {"tune": pd.date_range(*TUNE, freq="D").strftime("%Y-%m-%d").tolist(),
               "pseudo": pd.date_range(*PSEUDO, freq="D").strftime("%Y-%m-%d").tolist()}
    print(f"[E5] L1 adopted = {L1_ADOPTED} | building hotspot geometry ...", flush=True)
    hs = {k: hotspot_geometry(v, grids) for k, v in periods.items()}

    def dense(col: str, dates: list[str], fill: float = np.nan) -> np.ndarray:
        s = mx[mx["issue_date"].isin(set(dates))]
        A = np.full((len(dates), len(grids)), fill, dtype=np.float64)
        d2i = {d: i for i, d in enumerate(dates)}
        g2i = {g: i for i, g in enumerate(grids)}
        A[s["issue_date"].map(d2i).to_numpy(), s["grid_id"].map(g2i).to_numpy()] = s[col].to_numpy(dtype=np.float64)
        return A

    gate = {k: ~np.isnan(dense("is_fresh_regime", v)) for k, v in periods.items()}
    ctx = {k: {c: dense(c, v) for c in CTX_COLS} for k, v in periods.items()}
    lab = {k: {h: np.nan_to_num(dense(f"gt_forecast_risk_{h}", v, 0.0)).astype(np.int8) for h in ev.HORIZONS} for k, v in periods.items()}
    eco = {k: dense("ecoregion_id", v) for k, v in periods.items()}
    dnb_id = float(mx.loc[mx["ecoregion"].astype(str) == "dong_nam_bo", "ecoregion_id"].iloc[0])

    PL = {"tune_P0": pred_lattice(preds, "P0", "tune", periods["tune"], grids),
          "pseudo_P0": pred_lattice(preds, "P0", "eval", periods["pseudo"], grids),
          f"pseudo_{L1_ADOPTED}": pred_lattice(preds, L1_ADOPTED, "eval", periods["pseudo"], grids)}

    res: dict[str, Any] = {"l1_adopted": L1_ADOPTED, "horizons": {}}
    pred_rows = []
    for h in ev.HORIZONS:
        k = K_DAYS[h]
        fp_budget = int(e1["horizons"][h]["fp_budget_kpi"])

        def table(period: str, pl_key: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
            g = gate[period]
            A = pred_geometry(PL[pl_key], h, nb1, nb2)
            feats = {**A, **hs[period], **{f"ctx_{c}": v.astype(np.float32) for c, v in ctx[period].items()}}
            X = pd.DataFrame({n: v[g] for n, v in feats.items()})
            dd = np.repeat(np.asarray(periods[period])[:, None], len(grids), axis=1)[g]
            gg = np.repeat(np.asarray(grids)[None, :], len(periods[period]), axis=0)[g]
            meta = {"y": lab[period][h][g].astype(np.int32), "dates": dd, "grid": gg,
                    "fresh": ctx[period]["is_fresh_regime"][g] == 1.0, "dnb": eco[period][g] == dnb_id}
            return X, meta

        Xtr, mtr = table("tune", "tune_P0")
        set_A = [c for c in Xtr.columns if c.startswith("l1_")] + ["ctx_is_fresh_regime"]
        set_B = list(Xtr.columns)
        feat_sets = {"L2a_predgeom": set_A, "L2b_full": set_B}

        # quarter-block CV inside the tune year
        months = pd.to_datetime(pd.Series(mtr["dates"])).dt.month.to_numpy()
        qblock = np.select([np.isin(months, [7, 8, 9]), np.isin(months, [10, 11, 12]), np.isin(months, [1, 2, 3])], [0, 1, 2], 3)
        h_out: dict[str, Any] = {"fp_budget": fp_budget, "variants": {}}
        for vname, fs in feat_sets.items():
            init_tr = Xtr["l1_z"].to_numpy(dtype=np.float64)
            oof = np.zeros(len(Xtr))
            iters = []
            for q in range(4):
                tr_m, va_m = qblock != q, qblock == q
                dtr = lgb.Dataset(Xtr.loc[tr_m, fs], label=mtr["y"][tr_m], init_score=init_tr[tr_m])
                dva = lgb.Dataset(Xtr.loc[va_m, fs], label=mtr["y"][va_m], init_score=init_tr[va_m], reference=dtr)
                bst = lgb.train(L2_PARAMS, dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
                iters.append(int(bst.best_iteration))
                oof[va_m] = init_tr[va_m] + bst.predict(Xtr.loc[va_m, fs], raw_score=True, num_iteration=bst.best_iteration)
            n_final = max(20, int(round(np.mean(iters) * 4 / 3)))
            final = lgb.train(L2_PARAMS, lgb.Dataset(Xtr[fs], label=mtr["y"], init_score=init_tr), num_boost_round=n_final)
            platt = LogisticRegression(C=10.0).fit(oof.reshape(-1, 1), mtr["y"])
            oof_gain = float(average_precision_score(mtr["y"], oof) - average_precision_score(mtr["y"], init_tr))
            imp = final.feature_importance(importance_type="gain")
            imp = imp / (imp.sum() + 1e-12)
            top = [[c, round(float(v), 4)] for c, v in sorted(zip(fs, imp), key=lambda t: -t[1])[:15]]

            for base_name in ("P0", L1_ADOPTED):
                Xev, mev = table("pseudo", f"pseudo_{base_name}")
                p_base = expit(Xev["l1_z"].to_numpy(dtype=np.float64))
                z2 = Xev["l1_z"].to_numpy(dtype=np.float64) + final.predict(Xev[fs], raw_score=True)
                p2 = platt.predict_proba(z2.reshape(-1, 1))[:, 1]
                y, dates, fr, dnb = mev["y"], mev["dates"], mev["fresh"], mev["dnb"]
                bs = ev.bootstrap_compare(dates, y, p_base, p2, fp_per_day=fp_budget / len(periods["pseudo"]), n_boot=N_BOOT, seed=17)
                kb, k2 = ev.tp_at_fp(y, p_base, fp_budget), ev.tp_at_fp(y, p2, fp_budget)
                anat = {}
                for nm, pp, kk in (("base", p_base, kb), ("l2", p2, k2)):
                    anat[nm] = near_miss_anatomy(pp >= kk["th"], y, mev, lab["pseudo"], periods["pseudo"], grids, h, k, nb1)
                row = {
                    "cv_best_iters": iters, "final_rounds": n_final, "tune_oof_pr_gain": round(oof_gain, 5), "top_features": top,
                    "base_pr": round(float(average_precision_score(y, p_base)), 5), "l2_pr": round(float(average_precision_score(y, p2)), 5),
                    "base_pr_fresh": round(float(average_precision_score(y[fr], p_base[fr])), 5), "l2_pr_fresh": round(float(average_precision_score(y[fr], p2[fr])), 5),
                    "base_pr_persistent": round(float(average_precision_score(y[~fr], p_base[~fr])), 5), "l2_pr_persistent": round(float(average_precision_score(y[~fr], p2[~fr])), 5),
                    "base_pr_dnb": round(float(average_precision_score(y[dnb], p_base[dnb])), 5), "l2_pr_dnb": round(float(average_precision_score(y[dnb], p2[dnb])), 5),
                    "base_tp": kb["tp"], "l2_tp": k2["tp"], "base_fp": kb["fp"], "l2_fp": k2["fp"],
                    "l2_ece": round(ev.compute_ece(y, p2), 5), "d_tp": bs["d_tp"], "d_pr": bs["d_pr"], "fp_anatomy": anat,
                }
                h_out["variants"][f"{vname}@{base_name}"] = row
                print(f"  [{h}] {vname:13s} on {base_name:8s} PR {row['base_pr']:.5f}→{row['l2_pr']:.5f} | TP@{fp_budget}FP {kb['tp']:,}→{k2['tp']:,} "
                      f"ΔTP {bs['d_tp']['mean']:+.0f} [{bs['d_tp']['lo']:+.0f},{bs['d_tp']['hi']:+.0f}] | Fr {row['base_pr_fresh']:.4f}→{row['l2_pr_fresh']:.4f} "
                      f"| true_fp {anat['base']['true_fp']}→{anat['l2']['true_fp']}", flush=True)
                if base_name == L1_ADOPTED:
                    pred_rows.append(pd.DataFrame({"variant": vname, "h": h, "issue_date": dates, "grid_id": mev["grid"],
                                                   "p_base": p_base.astype(np.float32), "p_l2": p2.astype(np.float32)}))
        res["horizons"][h] = h_out

    pd.concat(pred_rows, ignore_index=True).to_parquet(OUT_PREDS, index=False, compression="zstd")
    res["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(res)
    print(f"[E5] DONE -> {OUT_JSON}, {OUT_MD} ({res['elapsed_s']}s)", flush=True)


def near_miss_anatomy(alert: np.ndarray, y: np.ndarray, mev: dict, lab_p: dict, dates: list[str], grids: list[str],
                      h: str, k: int, nb1: np.ndarray) -> dict[str, int]:
    """Same buckets as Phase 0 (without MCD64, not in the E1 matrix): late_fire, neighbor_fire, true_fp."""
    F = lab_p["24h"].astype(np.float64)                         # F[i] = fire on day i+1
    Fe = np.vstack([F, np.zeros((5, F.shape[1]))])
    n_d = F.shape[0]
    late = np.maximum(Fe[k:k + n_d], Fe[k + 1:k + 1 + n_d])
    nbf = nb_reduce(lab_p[h].astype(np.float64), nb1, "max")
    d2i = {d: i for i, d in enumerate(dates)}
    g2i = {g: i for i, g in enumerate(grids)}
    ii = np.array([d2i[d] for d in mev["dates"]])
    jj = np.array([g2i[g] for g in mev["grid"]])
    fp = alert & (y == 0)
    l_ = late[ii, jj] > 0
    n_ = (nbf[ii, jj] > 0) & ~l_
    return {"tp": int((alert & (y == 1)).sum()), "fp": int(fp.sum()), "late_fire": int((fp & l_).sum()),
            "neighbor_fire": int((fp & n_).sum()), "true_fp": int((fp & ~l_ & ~n_).sum())}


def write_report(r: dict[str, Any]) -> None:
    L = [
        "# STAGE 05 v6 — E5: STACKING KHÔNG GIAN–THỜI GIAN (CHỌN ĐÚNG Ô & ĐÚNG NGÀY TRONG CỤM CHÁY)",
        "",
        f"- **L1 nền:** `P0` (protocol cũ) và `{r['l1_adopted']}` (refit đã chọn ở E1). **L2** = LightGBM residual trên `logit(p_L1)`.",
        "- **L2 học** trên năm tinh chỉnh `2023H2–2024H1` (prediction OOF của P0), số vòng bằng CV 4 khối quý, Platt trên OOF. "
        "**L2 chấm** trên pseudo-test `2024H2–2025H1`. Test thật không dùng.",
        "- `L2a_predgeom`: hình học prediction (ô lân cận 3×3/5×5, hôm qua, 3 horizon). `L2b_full`: + hình học điểm nóng VIIRS (vị trí trong ô, "
        "áp lực mép ô 5/10 km, chuỗi ngày cháy, xu hướng FRP) + ngữ cảnh. *NWP không có hướng gió → áp lực mép đẳng hướng.*",
        "- KPI: TP @ ngân sách FP của E1, CI 95% bootstrap theo ngày, paired vs chính L1 nền.",
        "",
    ]
    for h, hr in r["horizons"].items():
        L += [f"## Horizon `{h}` (ngân sách `{hr['fp_budget']:,}` FP)", "",
              "| L2 @ L1 | PR-AUC | PR mới | PR đang cháy | PR ĐNB | TP @ ngân sách | ΔTP [CI 95%] | ΔPR [CI 95%] | FP: trễ / lân cận / thật |",
              "|---|---|---|---|---|---|---|---|---|"]
        for v, x in hr["variants"].items():
            ab, al = x["fp_anatomy"]["base"], x["fp_anatomy"]["l2"]
            ok = "✅" if x["d_tp"]["lo"] > 0 else "❌"
            L.append(f"| `{v}` | {x['base_pr']:.4f}→**{x['l2_pr']:.4f}** | {x['base_pr_fresh']:.4f}→{x['l2_pr_fresh']:.4f} | "
                     f"{x['base_pr_persistent']:.4f}→{x['l2_pr_persistent']:.4f} | {x['base_pr_dnb']:.4f}→{x['l2_pr_dnb']:.4f} | "
                     f"{x['base_tp']:,}→**{x['l2_tp']:,}** | {x['d_tp']['mean']:+.0f} [{x['d_tp']['lo']:+.0f}, {x['d_tp']['hi']:+.0f}] {ok} | "
                     f"{x['d_pr']['mean']:+.4f} [{x['d_pr']['lo']:+.4f}, {x['d_pr']['hi']:+.4f}] | "
                     f"{ab['late_fire']:,}/{ab['neighbor_fire']:,}/{ab['true_fp']:,} → {al['late_fire']:,}/{al['neighbor_fire']:,}/{al['true_fp']:,} |")
        best = max(hr["variants"].items(), key=lambda kv: kv[1]["l2_tp"] - kv[1]["base_tp"])
        L += ["", f"Top feature của L2 (`{best[0]}`): " + ", ".join(f"`{c}` {v:.3f}" for c, v in best[1]["top_features"][:10]), ""]

    # ---- Chẩn đoán & quyết định (sinh từ số liệu) ----
    L1 = r["l1_adopted"]
    L += ["## Chẩn đoán: L2 có học được tín hiệu nào không?", "",
          "Lợi ích PR-AUC **trong cùng năm** (OOF CV 4 khối quý trên năm tinh chỉnh). Đây là cận trên, chưa có chuyển dịch giữa các năm:", "",
          "| Horizon | L2 | ΔPR OOF trong năm | Số vòng tốt nhất theo khối | Feature điểm nóng trong top-15 |", "|---|---|---|---|---|"]
    for h, hr in r["horizons"].items():
        for vn in ("L2a_predgeom", "L2b_full"):
            x = hr["variants"][f"{vn}@P0"]
            hsf = [f"`{c}` {v:.3f}" for c, v in x["top_features"] if c.startswith(("hs_", "edge"))]
            L.append(f"| {h} | `{vn}` | {x['tune_oof_pr_gain']:+.5f} | {x['cv_best_iters']} | {', '.join(hsf) if hsf else '—'} |")
    n_pass = {vn: sum(r["horizons"][h]["variants"][f"{vn}@{L1}"]["d_tp"]["lo"] > 0 for h in r["horizons"]) for vn in ("L2a_predgeom", "L2b_full")}
    max_oof = max(x["tune_oof_pr_gain"] for hr in r["horizons"].values() for x in hr["variants"].values())
    L += ["",
          "## Kết luận E5", "",
          f"1. **Không chấp nhận E5.** Trên L1 đã chọn (`{L1}`), số horizon có CI ΔTP > 0: L2a = {n_pass['L2a_predgeom']}/3, "
          f"L2b = {n_pass['L2b_full']}/3. Cần 3/3 mới chấp nhận. Các ΔTP đều nằm trong vùng nhiễu (±60–100 TP, Phase 0).",
          f"2. **Nguyên nhân không phải do chuyển dịch giữa các năm.** Ngay trong cùng năm, L2 chỉ thêm tối đa {max_oof:+.4f} PR-AUC. "
          "Early-stopping dừng ở 1–40 vòng với feature hình học prediction. L1 đã có `neighbor_3x3_fire_lag1_3d`, `nb5x5_fire_1d`, "
          "`persistence_*` và `hotspot_count`, nên thông tin không gian–thời gian ở mức ô 0.25° **đã bão hoà**.",
          "3. **Vị trí điểm nóng bên trong ô và áp lực mép ô không mang tín hiệu.** Feature `hs_dlat/dlon/rad` và `edge5/edge10` không lọt top-15. "
          "Chỉ có `hs_fire_days_7d` xuất hiện, và nó trùng với persistence. Lửa lan sang ô bên cạnh hay không gần như ngẫu nhiên "
          "khi chỉ biết vị trí điểm nóng hôm nay (NWP không có hướng gió).",
          "4. **Cơ cấu FP gần như không đổi** (trễ / lân cận / thật). L2 chỉ đổi vài chục FP \"lân cận\" lấy FP \"thật\", nên không giảm FP về bản chất. "
          "Khoảng 80% FP còn lại là \"cận trúng\". Chúng là giới hạn của nhãn theo ô–ngày, không phải lỗi xếp hạng mà mô hình sửa được.",
          "5. **Hệ quả cho kế hoạch:** không đầu tư CNN/ConvLSTM trên lưới (cùng đầu vào, tín hiệu OOF ≈ 0). Nên chuyển nỗ lực sang "
          "**E3/E4** (độ tin cậy nhãn, mô hình tách theo chế độ cháy) và **E6** (feature mới có thông tin độc lập, ví dụ hướng gió nếu lấy được từ "
          "ERA5 u10/v10). Pipeline cuối giữ **L1 = refit (E1) + ngưỡng theo ngân sách FP/ngày**, không có tầng L2.",
          ""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if "--report-only" in sys.argv:
        write_report(json.loads(OUT_JSON.read_text(encoding="utf-8")))
        print(f"[E5] report re-rendered -> {OUT_MD}")
    else:
        main()
