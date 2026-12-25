"""1 km downscaling: where inside a 0.10° cell will the fire be?

P(pixel, D) = P(cell, D) x q(pixel), q = expected share of the cell's fire pixels falling in the pixel.

Within-cell susceptibility model (LightGBM, pixel level, static + fire-history features):
  * development : history A = 2012–2017  -> label B = forest fire in pixel during 2018–2023
  * honest test : history A' = 2012–2024 -> label B' = forest fire in pixel during 2025 -> last day (never seen)
Only pixels of cells that burned in the label period are used (we model the *conditional* location).
Metrics: within-cell ROC-AUC (mean over cells), capture@20% (share of fire points in the top 20 % pixels of their
cell); baselines: uniform, tree-cover only, history only.
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from vnfire.config import MODELS_V4, REPORTS_V4, RANDOM_SEED, TEST_START, V4_INTERIM, V4_STATIC

N_ROWS, N_COLS = 1600, 800
STATIC_PX = ["wc_tree", "wc_shrub", "wc_grass", "wc_crop", "wc_built", "wc_bare", "wc_water", "wc_mangrove", "treecover2000",
             "loss_2001_2011", "elevation", "slope", "pop_log", "dist_road_km", "road_px", "dist_crop_km",
             "dist_settlement_km", "forest_crop_edge", "veg_frac", "ruggedness"]
REL = ["wc_tree", "elevation", "slope", "dist_road_km", "dist_crop_km", "dist_settlement_km", "treecover2000", "forest_crop_edge"]


def _log(m: str) -> None:
    print(f"[downscale {time.strftime('%H:%M:%S')}] {m}", flush=True)


def fire_raster(pts: pd.DataFrame, a: str, b: str) -> np.ndarray:
    m = (pts["vn_date"] >= pd.Timestamp(a)) & (pts["vn_date"] <= pd.Timestamp(b))
    r = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    s = pts[m]
    ok = (s["pix_r"] >= 0) & (s["pix_r"] < N_ROWS) & (s["pix_c"] >= 0) & (s["pix_c"] < N_COLS)
    np.add.at(r, (s["pix_r"][ok].to_numpy(), s["pix_c"][ok].to_numpy()), 1.0)
    return r


def features(px: pd.DataFrame, hist: np.ndarray, n_years: float) -> pd.DataFrame:
    X = px[STATIC_PX].copy()
    h = hist[px["pix_r"], px["pix_c"]] / n_years
    nb = ndimage.uniform_filter(hist, size=3)[px["pix_r"], px["pix_c"]] * 9 / n_years
    nb5 = ndimage.uniform_filter(hist, size=5)[px["pix_r"], px["pix_c"]] * 25 / n_years
    X["hist_px"] = np.log1p(h)
    X["hist_nb3"] = np.log1p(nb)
    X["hist_nb5"] = np.log1p(nb5)
    cell_tot = pd.Series(h).groupby(px["cell_idx"].to_numpy()).transform("sum").to_numpy()
    X["hist_share"] = h / np.maximum(cell_tot, 1e-6)
    for c in REL:
        X[f"rel_{c}"] = px[c] - px.groupby("cell_idx")[c].transform("mean")
    return X.astype(np.float32)


def within_cell_metrics(cell: np.ndarray, y_cnt: np.ndarray, score: np.ndarray) -> dict:
    df = pd.DataFrame({"cell": cell, "y": y_cnt, "s": score})
    aucs, cap = [], []
    tot_pts = 0.0
    for _, g in df.groupby("cell"):
        if g["y"].sum() == 0:
            continue
        yb = (g["y"] > 0).astype(int)
        if 0 < yb.sum() < len(g):
            aucs.append(roc_auc_score(yb, g["s"]))
        k = max(1, int(round(0.2 * len(g))))
        top = g.nlargest(k, "s")
        cap.append(top["y"].sum())
        tot_pts += g["y"].sum()
    return {"mean_within_cell_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "capture_top20pct": round(float(np.sum(cap) / max(tot_pts, 1)), 4), "cells": len(aucs)}


def main() -> dict:
    px = pd.read_parquet(V4_STATIC / "pixels_1km.parquet")
    pts = pd.read_parquet(V4_INTERIM / "firms_points.parquet", columns=["vn_date", "pix_r", "pix_c", "satellite", "fire_class"])
    pts = pts[pts["fire_class"] == "forest"]
    last_n = pts.loc[pts["satellite"] == "N", "vn_date"].max()  # S-NPP ended 2026-11-02 -> NOAA-20 afterwards
    pts = pts[(pts["satellite"] == "N") | ((pts["satellite"] == "N20") & (pts["vn_date"] > last_n))]
    last = pts["vn_date"].max()

    hA = fire_raster(pts, "2012-01-20", "2017-12-31")
    yB = fire_raster(pts, "2018-01-01", "2023-12-31")
    hA2 = fire_raster(pts, "2012-01-20", "2024-12-31")
    yB2 = fire_raster(pts, str(TEST_START), str(last.date()))

    def subset(y: np.ndarray) -> np.ndarray:
        cnt = y[px["pix_r"], px["pix_c"]]
        burned_cells = pd.Series(cnt).groupby(px["cell_idx"].to_numpy()).transform("sum").to_numpy() > 0
        return burned_cells

    m_dev = subset(yB)
    X_dev = features(px[m_dev].reset_index(drop=True), hA, 6.0)
    y_dev = (yB[px["pix_r"][m_dev], px["pix_c"][m_dev]] > 0).astype(int)
    cells_dev = px["cell_idx"][m_dev].to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    uc = np.unique(cells_dev)
    va_cells = set(rng.choice(uc, size=len(uc) // 5, replace=False))
    is_va = np.isin(cells_dev, list(va_cells))
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, metric="auc", verbose=-1, seed=RANDOM_SEED)
    dtr = lgb.Dataset(X_dev[~is_va], y_dev[~is_va])
    dva = lgb.Dataset(X_dev[is_va], y_dev[is_va], reference=dtr)
    bst = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)])
    _log(f"dev best_iter={bst.best_iteration}")

    # honest test on 2025->last
    m_te = subset(yB2)
    pxt = px[m_te].reset_index(drop=True)
    X_te = features(pxt, hA2, 13.0)
    s_te = bst.predict(X_te)
    y_te_cnt = yB2[pxt["pix_r"], pxt["pix_c"]]
    rep = {
        "test_period": [str(TEST_START), str(last.date())],
        "model": within_cell_metrics(pxt["cell_idx"].to_numpy(), y_te_cnt, s_te),
        "baseline_uniform_capture_top20pct": 0.2,
        "baseline_treecover": within_cell_metrics(pxt["cell_idx"].to_numpy(), y_te_cnt, pxt["wc_tree"].to_numpy() + 1e-6 * rng.random(len(pxt))),
        "baseline_history_only": within_cell_metrics(pxt["cell_idx"].to_numpy(), y_te_cnt, X_te["hist_nb3"].to_numpy() + 1e-6 * rng.random(len(pxt))),
    }
    _log(json.dumps(rep))

    # operational q-map from all labelled history
    hall = fire_raster(pts, "2012-01-20", str(last.date()))
    n_years = (last - pd.Timestamp("2012-01-20")).days / 365.25
    s_all = bst.predict(features(px, hall, n_years))
    share = s_all / pd.Series(s_all).groupby(px["cell_idx"].to_numpy()).transform("sum").to_numpy()
    # expected distinct fire pixels per cell fire-day (train years)
    tr = pts[(pts["vn_date"] <= "2023-12-31")].copy()
    tr["cell"] = px.set_index(["pix_r", "pix_c"])["cell_idx"].reindex(pd.MultiIndex.from_arrays([tr["pix_r"], tr["pix_c"]])).to_numpy()
    tr = tr.dropna(subset=["cell"])
    m_pix = float(tr.drop_duplicates(["vn_date", "pix_r", "pix_c"]).groupby(["vn_date", "cell"]).size().mean())
    out = px[["pix_r", "pix_c", "lat", "lon", "cell_idx"]].copy()
    out["share"] = share.astype(np.float32)
    out["q"] = np.minimum(1.0, share * m_pix).astype(np.float32)
    out.to_parquet(V4_STATIC / "pixel_q_1km.parquet", index=False)
    MODELS_V4.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(MODELS_V4 / "downscale_1km.txt"))
    rep["expected_fire_pixels_per_cell_fire_day"] = round(m_pix, 3)
    REPORTS_V4.mkdir(parents=True, exist_ok=True)
    (REPORTS_V4 / "downscale_1km.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def pixel_risk(cell_prob: np.ndarray, qmap: pd.DataFrame) -> np.ndarray:
    """cell_prob[cell_idx] -> P(fire in pixel)."""
    return np.clip(cell_prob[qmap["cell_idx"].to_numpy()] * qmap["q"].to_numpy(), 0.0, 1.0).astype(np.float32)


if __name__ == "__main__":
    main()
