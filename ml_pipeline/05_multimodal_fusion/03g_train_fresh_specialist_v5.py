"""Step 2 (Stage 05 v5_fresh): 4-Pillar Fresh Ignition Optimization targeting
MAX TP (MIN FN) AT FIXED FP (ZERO extra false positives vs v4.5 / Baseline!).

Pillars:
  - M0_v45_Fresh: exact `models/fusion_v45/multimodal_fusion_v45.joblib` Fresh predictions.
  - M1_Pillar1_Fresh13yr: Pure Fresh-Only Multi-GBDT residual stacker initialized from
    optimal blend(logit_weather_risk, logit_fresh13_oof) learned strictly on Val Fresh.
  - M2_Pillar2_CloudAniso: M1 + Cloud-Clearing features (targets 12.7% cloud-obscured FN rate!)
    + Anisotropic 3x3 features (upslope fire flux, forest-bridge weighted fire, N/S/E/W
    directional split, fire acceleration, relative dryness advantage).
  - M3_Pillar3_HardNeg_Cascade: M2 + Stage-2 Hard-Negative Re-Ranker trained ONLY on
    difficult Fresh candidates (p_M2 >= 0.04):
      * Stabilized Focal-Weighted LightGBM (gamma=1.5)
      * Pairwise LambdaRank LightGBM (grouped by issue_date, truncation=40)
      * Hard-Candidate XGBoost
    Blended on top of M2 optimizing Val Fresh PR-AUC / TP@Fixed-FP.
  - M4_Pillar4_NeymanPearson_EcoCalib: Regularized per-ecoregion Platt calibration on Val Fresh
    (equalizing marginal precision across ecoregions to shift FP budget from low-prec to high-prec
    regions). Accepted ONLY if it improves Val Fresh PR-AUC / TP@Fixed-FP.

Val & Test remain 100% pure `previous-runs-api`.
Isolated under models/fusion_v5_fresh/ and reports/STAGE05_V5_FRESH_OPTIMIZATION_REPORT.md.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("v45_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03e_train_multimodal_fusion_v45.py")
v45 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v45)

FRESH13_OOF_PATH = PROJECT_ROOT / "models" / "fusion_v5_fresh" / "stage04_fresh13_oof_2022h2_2026.parquet"
V45_MODEL_PATH = PROJECT_ROOT / "models" / "fusion_v45" / "multimodal_fusion_v45.joblib"
V45_METRICS_PATH = PROJECT_ROOT / "models" / "fusion_v45" / "metrics_fusion_v45.json"

OUT_DIR = PROJECT_ROOT / "models" / "fusion_v5_fresh"
MODEL_OUT = OUT_DIR / "fresh_specialist_v5.joblib"
METRICS_OUT = OUT_DIR / "metrics_v5_fresh.json"
REPORT_MD = PROJECT_ROOT / "reports" / "STAGE05_V5_FRESH_OPTIMIZATION_REPORT.md"

PILLAR2_COLS = [
    # Cloud-clearing (attacking 12.7% cloud-obscured FN!)
    "cloud_clearing_t1", "cloud_streak_3d", "cloud_obscured_x_nb5x5_fire",
    "cloud_obscured_x_eco_wave", "cloud_obscured_x_nwp_vpd", "cloud_obscured_x_fresh13",
    # Anisotropic 3x3 / terrain / forest-bridge / fire-accel / relative dryness
    "nb3x3_upslope_fire_1d", "nb3x3_forest_bridge_fire_1d",
    "nb3x3_dir_N_fire", "nb3x3_dir_S_fire", "nb3x3_dir_E_fire", "nb3x3_dir_W_fire",
    "nb3x3_active_cnt_1d", "nb3x3_fire_accel_1d",
    "nb3x3_vpd_adv", "nb3x3_rain_adv",
    "log1p_days_since_fire", "burned_4_to_14d_ago",
]


def sl(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def eval_at_fixed_fp(y: np.ndarray, p: np.ndarray, target_fp: int) -> dict[str, Any]:
    """Find highest threshold yielding FP <= target_fp, returning exact TP, FP, FN, Prec, Rec."""
    o = np.argsort(-p, kind="mergesort")
    ys = y[o].astype(np.int64)
    fps = np.cumsum(1 - ys)
    tps = np.cumsum(ys)
    ix = np.flatnonzero(fps <= target_fp)
    if ix.size == 0:
        return {"tp": 0, "fp": 0, "fn": int(ys.sum()), "alerts": 0, "prec": 0.0, "rec": 0.0, "th": 1.0}
    k = int(ix[-1])
    tp = int(tps[k])
    fp = int(fps[k])
    fn = int(ys.sum()) - tp
    tot = tp + fp
    return {
        "tp": tp, "fp": fp, "fn": fn, "alerts": tot,
        "prec": round(tp / max(tot, 1) * 100.0, 2),
        "rec": round(tp / max(tp + fn, 1) * 100.0, 2),
        "th": round(float(p[o[k]]), 5),
    }


def add_pillar2_features(df: pd.DataFrame, grids: list[str]) -> None:
    """Compute strictly causal Cloud-Clearing & Anisotropic 3x3 features on dense (n_d x n_g) grid."""
    n_g = len(grids)
    n_d = len(df) // n_g
    assert n_d * n_g == len(df), "Expected dense (n_d * n_g) grid!"

    coords = np.array([[int(g.split("_")[2]) / 100.0, int(g.split("_")[3]) / 100.0] for g in grids], dtype=np.float32)
    dlat = coords[:, 0:1] - coords[:, 0:1].T  # row i - col j (positive => i is North of j)
    dlon = coords[:, 1:2] - coords[:, 1:2].T  # positive => i is East of j
    is_nb = (np.abs(dlat) <= 0.26) & (np.abs(dlon) <= 0.26)
    np.fill_diagonal(is_nb, False)

    # Static cell attributes
    elev = df["elevation_mean"].to_numpy(dtype=np.float32).reshape(n_d, n_g)[0]
    fprob_mean = df["forest_prob"].to_numpy(dtype=np.float32).reshape(n_d, n_g).mean(axis=0)
    # Upslope weight matrix: j -> i where elev[i] > elev[j] (fire runs fast uphill!)
    slope_w = np.where(is_nb, np.clip((elev[:, None] - elev[None, :]) / 400.0, 0.0, 2.0), 0.0).astype(np.float32)
    # Forest bridge continuity matrix: min(forest_i, forest_j)
    bridge_w = np.where(is_nb, np.minimum(fprob_mean[:, None], fprob_mean[None, :]), 0.0).astype(np.float32)
    # 4 directional neighbor masks relative to target cell i (where fire neighbor j sits!)
    m_N = (is_nb & (dlat < -0.10)).astype(np.float32)  # j is North of i
    m_S = (is_nb & (dlat > 0.10)).astype(np.float32)   # j is South of i
    m_E = (is_nb & (dlon < -0.10)).astype(np.float32)  # j is East of i
    m_W = (is_nb & (dlon > 0.10)).astype(np.float32)   # j is West of i

    th = np.nan_to_num(df["thermal_fire_prob"].to_numpy(dtype=np.float32), nan=0.0).reshape(n_d, n_g)
    th_lag1 = np.nan_to_num(df["thermal_fire_prob_lag1d"].to_numpy(dtype=np.float32), nan=0.0).reshape(n_d, n_g)
    th_act = (th > 0.15).astype(np.float32)

    df["nb3x3_upslope_fire_1d"] = (th @ slope_w.T).reshape(-1).astype(np.float32)
    df["nb3x3_forest_bridge_fire_1d"] = (th @ bridge_w.T).reshape(-1).astype(np.float32)
    df["nb3x3_dir_N_fire"] = (th @ m_N.T).reshape(-1).astype(np.float32)
    df["nb3x3_dir_S_fire"] = (th @ m_S.T).reshape(-1).astype(np.float32)
    df["nb3x3_dir_E_fire"] = (th @ m_E.T).reshape(-1).astype(np.float32)
    df["nb3x3_dir_W_fire"] = (th @ m_W.T).reshape(-1).astype(np.float32)
    df["nb3x3_active_cnt_1d"] = (th_act @ is_nb.astype(np.float32).T).reshape(-1).astype(np.float32)

    deg = np.maximum(is_nb.sum(axis=1), 1.0).astype(np.float32)
    w_nb = is_nb.astype(np.float32) / deg[:, None]
    th_mean = th @ w_nb.T
    th_l1_mean = th_lag1 @ w_nb.T
    df["nb3x3_fire_accel_1d"] = (th_mean - th_l1_mean).reshape(-1).astype(np.float32)

    # Relative dryness advantage vs 3x3 neighbors tomorrow
    df["nb3x3_vpd_adv"] = (df["nwp_aft_vpd_max_t1"] - df["nwp_aft_vpd_max_t1_3x3"]).astype(np.float32)
    df["nb3x3_rain_adv"] = (df["nwp_rain_t1_3x3"] - df["nwp_rain_t1"]).astype(np.float32)

    # Cloud-clearing features (strictly causal: today's cloud_obscured + tomorrow's NWP cloud forecast)
    cl = df["cloud_obscured"].to_numpy(dtype=np.float32).reshape(n_d, n_g)
    cl_l1 = np.vstack([np.zeros((1, n_g), dtype=np.float32), cl[:-1]])
    cl_l2 = np.vstack([np.zeros((2, n_g), dtype=np.float32), cl[:-2]])
    # Consecutive cloudy streak up to 3 days
    streak = cl + cl * cl_l1 + cl * cl_l1 * cl_l2
    df["cloud_streak_3d"] = streak.reshape(-1).astype(np.float32)
    cl_flat = df["cloud_obscured"].to_numpy(dtype=np.float32)
    nwp_cl = np.clip(df["nwp_aft_cloud_mean_t1"].to_numpy(dtype=np.float32), 0.0, 100.0) / 100.0
    df["cloud_clearing_t1"] = (cl_flat * (1.0 - nwp_cl)).astype(np.float32)
    df["cloud_obscured_x_nb5x5_fire"] = (cl_flat * np.log1p(np.maximum(df["nb5x5_fire_1d"].to_numpy(dtype=np.float32), 0.0))).astype(np.float32)
    df["cloud_obscured_x_eco_wave"] = (cl_flat * np.log1p(np.maximum(df["eco_fire_1d"].to_numpy(dtype=np.float32), 0.0))).astype(np.float32)
    df["cloud_obscured_x_nwp_vpd"] = (cl_flat * df["nwp_aft_vpd_max_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["cloud_obscured_x_fresh13"] = (cl_flat * df["p_fresh13_24h"].to_numpy(dtype=np.float32)).astype(np.float32)

    dsf = np.maximum(df["days_since_fire"].to_numpy(dtype=np.float32), 0.0)
    df["log1p_days_since_fire"] = np.log1p(dsf).astype(np.float32)
    df["burned_4_to_14d_ago"] = ((dsf >= 4.0) & (dsf <= 14.0)).astype(np.float32)


def make_stabilized_focal_obj(gamma: float = 1.5):
    """Convex-stabilized Focal-weighted BCE objective (guaranteed positive hessian, zero NaN/inf)."""
    def _obj(preds: np.ndarray, train_data: lgb.Dataset):
        y = train_data.get_label()
        p = np.clip(expit(preds), 1e-5, 1.0 - 1e-5)
        pt = np.where(y == 1.0, p, 1.0 - p)
        w = np.power(np.clip(1.0 - pt, 1e-4, 1.0), gamma)
        grad = w * (p - y)
        hess = np.maximum(w * p * (1.0 - p), 1e-4)
        return grad, hess
    return _obj


def daily_zscore(scores: np.ndarray, dates: np.ndarray) -> np.ndarray:
    s = pd.Series(scores)
    grp = s.groupby(dates)
    mu = grp.transform("mean").to_numpy(dtype=np.float64)
    sd = grp.transform("std").fillna(1.0).to_numpy(dtype=np.float64)
    return np.clip((scores - mu) / np.maximum(sd, 1e-4), -4.0, 4.0)


def fit_fresh_residual_stacker(
    zb_tr: np.ndarray, zb_va: np.ndarray, zb_te: np.ndarray,
    X_tr: pd.DataFrame, y_tr: np.ndarray,
    X_va: pd.DataFrame, y_va: np.ndarray,
    X_te: pd.DataFrame,
    lin_tr: np.ndarray, lin_va: np.ndarray, lin_te: np.ndarray,
    fcols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    # 1) LightGBM residual
    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=zb_tr)
    dva = lgb.Dataset(X_va, label=y_va, init_score=zb_va, reference=dtr)
    m_lgb = lgb.train(
        {"objective": "binary", "metric": "average_precision", "learning_rate": 0.02, "num_leaves": 23, "max_depth": 5,
         "min_child_samples": 220, "feature_fraction": 0.60, "bagging_fraction": 0.80, "bagging_freq": 1,
         "lambda_l1": 4.0, "lambda_l2": 18.0, "seed": 42, "num_threads": -1, "verbose": -1},
        dtr, num_boost_round=800, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    dzv_l = m_lgb.predict(X_va, raw_score=True)
    dzt_l = m_lgb.predict(X_te, raw_score=True)
    dzr_l = m_lgb.predict(X_tr, raw_score=True)

    # 2) XGBoost residual
    dx_tr = xgb.DMatrix(X_tr, label=y_tr, base_margin=zb_tr)
    dx_va = xgb.DMatrix(X_va, label=y_va, base_margin=zb_va)
    dx_te = xgb.DMatrix(X_te, base_margin=zb_te)
    m_xgb = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "aucpr", "learning_rate": 0.02, "max_depth": 4,
         "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.60,
         "reg_alpha": 4.0, "reg_lambda": 20.0, "tree_method": "hist", "seed": 42, "nthread": -1},
        dx_tr, num_boost_round=800, evals=[(dx_va, "va")], early_stopping_rounds=50, verbose_eval=False,
    )
    dzr_x = m_xgb.predict(dx_tr, output_margin=True) - zb_tr
    dzv_x = m_xgb.predict(dx_va, output_margin=True) - zb_va
    dzt_x = m_xgb.predict(dx_te, output_margin=True) - zb_te

    # 3) CatBoost residual
    cp_tr = Pool(X_tr, label=y_tr, baseline=zb_tr)
    cp_va = Pool(X_va, label=y_va, baseline=zb_va)
    cp_te = Pool(X_te, baseline=zb_te)
    m_cat = CatBoostClassifier(
        iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=18.0,
        loss_function="Logloss", eval_metric="PRAUC", random_seed=42, verbose=0, thread_count=-1,
    )
    m_cat.fit(cp_tr, eval_set=cp_va, early_stopping_rounds=50, verbose=False)
    dzr_c = m_cat.predict(cp_tr, prediction_type="RawFormulaVal") - zb_tr
    dzv_c = m_cat.predict(cp_va, prediction_type="RawFormulaVal") - zb_va
    dzt_c = m_cat.predict(cp_te, prediction_type="RawFormulaVal") - zb_te

    # 4) Logistic Regression residual
    sc = StandardScaler()
    Xl_tr = sc.fit_transform(lin_tr)
    Xl_va = sc.transform(lin_va)
    Xl_te = sc.transform(lin_te)
    m_lr = LogisticRegression(C=0.5, max_iter=300, random_state=42).fit(Xl_tr, y_tr)
    dzr_r = sl(m_lr.predict_proba(Xl_tr)[:, 1]) - zb_tr
    dzv_r = sl(m_lr.predict_proba(Xl_va)[:, 1]) - zb_va
    dzt_r = sl(m_lr.predict_proba(Xl_te)[:, 1]) - zb_te

    Dr = np.column_stack([dzr_l, dzr_x, dzr_c, dzr_r])
    Dv = np.column_stack([dzv_l, dzv_x, dzv_c, dzv_r])
    Dt = np.column_stack([dzt_l, dzt_x, dzt_c, dzt_r])

    co = minimize(
        lambda c: -float(np.mean(y_va * np.log(np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)) + (1 - y_va) * np.log(1 - np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)))),
        np.array([0.3, 0.3, 0.3, 0.1]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 4,
    ).x
    # Fine-tune shrinkage scale on Val PR-AUC
    best_a, best_ap = 1.0, float(average_precision_score(y_va, expit(zb_va + Dv @ co)))
    for a in np.linspace(0.5, 1.3, 17):
        ap = float(average_precision_score(y_va, expit(zb_va + a * (Dv @ co))))
        if ap > best_ap:
            best_ap, best_a = ap, float(a)

    zr = zb_tr + best_a * (Dr @ co)
    zv = zb_va + best_a * (Dv @ co)
    zt = zb_te + best_a * (Dt @ co)
    imp = m_lgb.feature_importance(importance_type="gain")
    imp = imp / (imp.sum() + 1e-12)
    top_f = [{"feature": c, "importance": round(float(v), 5)} for c, v in sorted(zip(fcols, imp), key=lambda x: x[1], reverse=True)[:15]]
    return zr, zv, zt, {
        "coefs": {n: round(float(x), 4) for n, x in zip(("lgb", "xgb", "cat", "lr"), co)},
        "alpha": round(best_a, 3),
        "val_pr_auc": best_ap,
        "top_features": top_f,
        "bundle": {"lgbm": m_lgb, "xgb": m_xgb, "cat": m_cat, "lr": m_lr, "scaler": sc, "coefs": [float(x) for x in co], "alpha": best_a, "feature_cols": fcols},
    }


def fit_hard_neg_cascade(
    zr_m2: np.ndarray, zv_m2: np.ndarray, zt_m2: np.ndarray,
    X_tr: pd.DataFrame, y_tr: np.ndarray, d_tr: np.ndarray,
    X_va: pd.DataFrame, y_va: np.ndarray, d_va: np.ndarray,
    X_te: pd.DataFrame, d_te: np.ndarray,
    cand_th: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Stage-2 Hard-Negative Re-Ranker trained ONLY on hard Fresh candidates (p_M2 >= cand_th)."""
    p_tr_m2 = expit(zr_m2)
    p_va_m2 = expit(zv_m2)
    m_h = p_tr_m2 >= cand_th
    Xh_tr, yh_tr, zh_tr, dh_tr = X_tr.loc[m_h].reset_index(drop=True), y_tr[m_h], zr_m2[m_h], d_tr[m_h]
    # Also evaluate early-stop on Val hard candidates
    mv_h = p_va_m2 >= cand_th
    Xh_va, yh_va, zh_va = X_va.loc[mv_h].reset_index(drop=True), y_va[mv_h], zv_m2[mv_h]

    # 1) Stabilized Focal-Weighted LightGBM residual (gamma=1.5)
    dtr_f = lgb.Dataset(Xh_tr, label=yh_tr, init_score=zh_tr)
    dva_f = lgb.Dataset(Xh_va, label=yh_va, init_score=zh_va, reference=dtr_f)
    m_foc = lgb.train(
        {"objective": make_stabilized_focal_obj(1.5), "metric": "average_precision", "learning_rate": 0.015,
         "num_leaves": 15, "max_depth": 4, "min_child_samples": 180, "feature_fraction": 0.55,
         "bagging_fraction": 0.80, "bagging_freq": 1, "lambda_l1": 6.0, "lambda_l2": 25.0,
         "seed": 77, "num_threads": -1, "verbose": -1},
        dtr_f, num_boost_round=500, valid_sets=[dva_f], callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    dzv_f = m_foc.predict(X_va, raw_score=True)
    dzt_f = m_foc.predict(X_te, raw_score=True)

    # 2) Pairwise LambdaRank LightGBM (grouped by issue_date on hard candidates, keeping only days with >=1 pos)
    ord_tr = np.argsort(dh_tr, kind="mergesort")
    dh_s, yh_s = dh_tr[ord_tr], yh_tr[ord_tr]
    Xh_s = Xh_tr.iloc[ord_tr].reset_index(drop=True)
    df_grp = pd.DataFrame({"d": dh_s, "y": yh_s}).groupby("d", sort=False).agg(cnt=("y", "size"), pos=("y", "sum"))
    keep_days = set(df_grp.index[(df_grp["pos"] >= 1) & (df_grp["cnt"] >= 3)].tolist())
    km = np.array([d in keep_days for d in dh_s], dtype=bool)
    Xk_tr, yk_tr, dk_tr = Xh_s.loc[km].reset_index(drop=True), yh_s[km], dh_s[km]
    groups_tr = pd.Series(dk_tr).value_counts(sort=False).reindex(dict.fromkeys(dk_tr)).to_numpy(dtype=np.int32)

    ord_va = np.argsort(d_va[mv_h], kind="mergesort")
    dvh_s, yvh_s = d_va[mv_h][ord_va], yh_va[ord_va]
    Xvh_s = Xh_va.iloc[ord_va].reset_index(drop=True)
    df_gv = pd.DataFrame({"d": dvh_s, "y": yvh_s}).groupby("d", sort=False).agg(cnt=("y", "size"), pos=("y", "sum"))
    keep_dv = set(df_gv.index[(df_gv["pos"] >= 1) & (df_gv["cnt"] >= 3)].tolist())
    kmv = np.array([d in keep_dv for d in dvh_s], dtype=bool)
    Xk_va, yk_va, dk_va = Xvh_s.loc[kmv].reset_index(drop=True), yvh_s[kmv], dvh_s[kmv]
    groups_va = pd.Series(dk_va).value_counts(sort=False).reindex(dict.fromkeys(dk_va)).to_numpy(dtype=np.int32)

    dtr_rk = lgb.Dataset(Xk_tr, label=yk_tr, group=groups_tr)
    dva_rk = lgb.Dataset(Xk_va, label=yk_va, group=groups_va, reference=dtr_rk)
    m_rk = lgb.train(
        {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10, 25], "lambdarank_truncation_level": 40,
         "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4, "min_child_samples": 150,
         "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
         "lambda_l1": 5.0, "lambda_l2": 20.0, "seed": 99, "num_threads": -1, "verbose": -1},
        dtr_rk, num_boost_round=400, valid_sets=[dva_rk], callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    rk_va_raw = m_rk.predict(X_va)
    rk_te_raw = m_rk.predict(X_te)
    rk_va_z = daily_zscore(rk_va_raw, d_va)
    rk_te_z = daily_zscore(rk_te_raw, d_te)

    # 3) Hard-Candidate XGBoost residual
    dx_tr = xgb.DMatrix(Xh_tr, label=yh_tr, base_margin=zh_tr)
    dx_va = xgb.DMatrix(Xh_va, label=yh_va, base_margin=zh_va)
    m_hx = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "aucpr", "learning_rate": 0.015, "max_depth": 4,
         "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.55,
         "reg_alpha": 6.0, "reg_lambda": 25.0, "tree_method": "hist", "seed": 77, "nthread": -1},
        dx_tr, num_boost_round=500, evals=[(dx_va, "va")], early_stopping_rounds=40, verbose_eval=False,
    )
    dzv_hx = m_hx.predict(xgb.DMatrix(X_va, base_margin=zv_m2), output_margin=True) - zv_m2
    dzt_hx = m_hx.predict(xgb.DMatrix(X_te, base_margin=zt_m2), output_margin=True) - zt_m2

    # Grid search tiny shrinkage weights strictly on Val Fresh PR-AUC (0 peeking at Test!)
    best_ap = float(average_precision_score(y_va, expit(zv_m2)))
    best_w = (0.0, 0.0, 0.0)
    for wf in (0.0, 0.15, 0.30, 0.45):
        for wr in (0.0, 0.03, 0.06, 0.10):
            for wx in (0.0, 0.15, 0.30, 0.45):
                if wf == 0.0 and wr == 0.0 and wx == 0.0:
                    continue
                zt = zv_m2 + wf * dzv_f + wr * rk_va_z + wx * dzv_hx
                ap = float(average_precision_score(y_va, expit(zt)))
                if ap > best_ap + 1e-6:
                    best_ap, best_w = ap, (wf, wr, wx)

    wf, wr, wx = best_w
    zv_out = zv_m2 + wf * dzv_f + wr * rk_va_z + wx * dzv_hx
    zt_out = zt_m2 + wf * dzt_f + wr * rk_te_z + wx * dzt_hx
    return zv_out, zt_out, {
        "hard_train_n": int(m_h.sum()), "hard_train_pos": int(yh_tr.sum()),
        "weights": {"focal_lgb": wf, "lambdarank_z": wr, "hard_xgb": wx},
        "val_pr_auc": best_ap,
        "bundle": {"focal_lgb": m_foc, "lambdarank_lgb": m_rk, "hard_xgb": m_hx, "weights": best_w, "cand_th": cand_th},
    }


def apply_neyman_pearson_ecocalib(
    zv: np.ndarray, yv: np.ndarray, ev: np.ndarray,
    zt: np.ndarray, et: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Regularized per-ecoregion Platt calibration shrunk toward global Platt on Val Fresh."""
    pl_gl = LogisticRegression(C=10.0).fit(zv.reshape(-1, 1), yv)
    a_gl, b_gl = float(pl_gl.coef_[0, 0]), float(pl_gl.intercept_[0])
    pv_gl = expit(a_gl * zv + b_gl)
    pt_gl = expit(a_gl * zt + b_gl)
    ap_gl = float(average_precision_score(yv, pv_gl))

    best_lam, best_ap = 1.0, ap_gl
    best_params: dict[str, tuple[float, float]] = {}
    uniq_e = sorted(set(ev.tolist()))
    raw_params = {}
    for eco in uniq_e:
        me = ev == eco
        if me.sum() >= 300 and yv[me].sum() >= 25:
            p_e = LogisticRegression(C=2.0).fit(zv[me].reshape(-1, 1), yv[me])
            raw_params[eco] = (float(p_e.coef_[0, 0]), float(p_e.intercept_[0]))
        else:
            raw_params[eco] = (a_gl, b_gl)

    # Search shrinkage lam in [0=pure eco, 1=pure global] strictly on Val Fresh PR-AUC
    for lam in (0.0, 0.25, 0.5, 0.7, 0.85, 1.0):
        pv = np.zeros_like(pv_gl)
        cur_p = {}
        for eco in uniq_e:
            ae, be = raw_params[eco]
            a_s = lam * a_gl + (1.0 - lam) * ae
            b_s = lam * b_gl + (1.0 - lam) * be
            cur_p[eco] = (a_s, b_s)
            me = ev == eco
            pv[me] = expit(a_s * zv[me] + b_s)
        ap = float(average_precision_score(yv, pv))
        if ap > best_ap + 1e-6:
            best_ap, best_lam, best_params = ap, lam, cur_p

    if not best_params:
        return pv_gl.astype(np.float32), pt_gl.astype(np.float32), {"accepted": False, "lam": 1.0, "val_pr_auc": ap_gl}

    pv_out = np.zeros_like(pv_gl)
    pt_out = np.zeros_like(pt_gl)
    for eco in uniq_e:
        a_s, b_s = best_params[eco]
        pv_out[ev == eco] = expit(a_s * zv[ev == eco] + b_s)
        pt_out[et == eco] = expit(a_s * zt[et == eco] + b_s)
    return pv_out.astype(np.float32), pt_out.astype(np.float32), {
        "accepted": True, "lam": best_lam, "val_pr_auc": best_ap, "val_pr_global": ap_gl,
        "params": {k: [round(v[0], 4), round(v[1], 4)] for k, v in best_params.items()},
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)

    print("[v5_fresh] Loading v4.5 base + Stage 04 Fresh-13yr OOF ...")
    base = pd.read_parquet(v45.FUSION_V3_PATH)
    base["issue_date"] = base["issue_date"].astype(str)
    base["grid_id"] = base["grid_id"].astype(str)
    lunar = pd.read_parquet(v45.LUNAR_PATH)
    osm = pd.read_parquet(v45.OSM_PATH)
    wc = pd.read_parquet(v45.WC_PATH)
    base = base.merge(lunar, on="issue_date", how="left").merge(osm, on="grid_id", how="left").merge(wc, on="grid_id", how="left")
    base = base.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    nwp_base = pd.read_parquet(v45.NWP_BASE_PATH); nwp_base["issue_date"] = nwp_base["issue_date"].astype(str); nwp_base["grid_id"] = nwp_base["grid_id"].astype(str)
    nwp_rich = pd.read_parquet(v45.NWP_RICH_PATH); nwp_rich["issue_date"] = nwp_rich["issue_date"].astype(str); nwp_rich["grid_id"] = nwp_rich["grid_id"].astype(str)
    nwp_hist = pd.read_parquet(v45.NWP_HIST_PATH); nwp_hist["issue_date"] = nwp_hist["issue_date"].astype(str); nwp_hist["grid_id"] = nwp_hist["grid_id"].astype(str)

    grids = sorted(base["grid_id"].unique().tolist())
    n_g = len(grids)
    adj = v45.build_adj_3x3(grids)
    tr_mask_base = base["issue_date"] <= "2024-06-30"
    hm = v45.learn_heat_map(base.loc[tr_mask_base])
    eco_map = {e: i for i, e in enumerate(sorted(base["ecoregion"].astype(str).unique().tolist()))}

    df = v45.prepare_dataset(base, nwp_base, nwp_rich, nwp_hist, hm, eco_map, adj, n_g)
    fr13 = pd.read_parquet(FRESH13_OOF_PATH)
    fr13["issue_date"] = fr13["issue_date"].astype(str)
    fr13["grid_id"] = fr13["grid_id"].astype(str)
    df = df.merge(fr13, on=["issue_date", "grid_id"], how="left").sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert int(df["p_fresh13_24h"].isna().sum()) == 0, "Missing Fresh-13yr OOF!"

    add_pillar2_features(df, grids)

    # Load exact v4.5 artifact for apples-to-apples M0 baseline & hybrid system score
    art_v45 = joblib.load(V45_MODEL_PATH)
    m_v45 = json.loads(V45_METRICS_PATH.read_text(encoding="utf-8"))

    # Filter strictly to Fresh cells inside Train/Val/Test
    tr_m = df["issue_date"] <= "2024-06-30"
    va_m = (df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")
    te_m = df["issue_date"] >= "2025-07-01"
    tr_all, va_all, te_all = df.loc[tr_m].reset_index(drop=True), df.loc[va_m].reset_index(drop=True), df.loc[te_m].reset_index(drop=True)

    g_tr = (tr_all["forest_prob"].to_numpy() >= 0.15) & tr_all["is_forest_eligible"].to_numpy(dtype=bool) & (tr_all["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0)
    g_va = (va_all["forest_prob"].to_numpy() >= 0.15) & va_all["is_forest_eligible"].to_numpy(dtype=bool) & (va_all["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0)
    g_te_fr = (te_all["forest_prob"].to_numpy() >= 0.15) & te_all["is_forest_eligible"].to_numpy(dtype=bool) & (te_all["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0)
    fr_te_full = te_all["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
    g_te_full = (te_all["forest_prob"].to_numpy() >= 0.15) & te_all["is_forest_eligible"].to_numpy(dtype=bool)
    dnb_fr_te = (te_all.loc[fr_te_full, "ecoregion"].astype(str) == "dong_nam_bo").to_numpy()
    cld_fr_te = te_all.loc[fr_te_full, "cloud_obscured"].to_numpy(dtype=np.float32) == 1.0
    nb3_fr_te = te_all.loc[fr_te_full, "thermal_fire_prob_3x3_max"].to_numpy(dtype=np.float32) > 0.10

    f_p1 = [c for c in (v45.BASE_B_COLS + v45.HUMAN_COLS + v45.NWP_BASE_COLS + v45.NWP_RICH_COLS + ["p_fresh13_24h", "p_fresh13_48h", "p_fresh13_72h", "logit_fresh13_24h", "logit_fresh13_48h", "logit_fresh13_72h"]) if c in tr_all.columns]
    f_p2 = f_p1 + [c for c in PILLAR2_COLS if c in tr_all.columns]
    lin_cols = v45.LIN_COLS + ["logit_fresh13_24h", "logit_fresh13_48h", "logit_fresh13_72h"]

    # Pre-slice Fresh forest training/val/test frames
    Xtr1, Xva1, Xte1 = tr_all.loc[g_tr, f_p1].astype(np.float32), va_all.loc[g_va, f_p1].astype(np.float32), te_all.loc[g_te_fr, f_p1].astype(np.float32)
    Xtr2, Xva2, Xte2 = tr_all.loc[g_tr, f_p2].astype(np.float32), va_all.loc[g_va, f_p2].astype(np.float32), te_all.loc[g_te_fr, f_p2].astype(np.float32)
    L_tr = tr_all.loc[g_tr, lin_cols].astype(np.float32).to_numpy()
    L_va = va_all.loc[g_va, lin_cols].astype(np.float32).to_numpy()
    L_te = te_all.loc[g_te_fr, lin_cols].astype(np.float32).to_numpy()
    d_tr = tr_all.loc[g_tr, "issue_date"].to_numpy()
    d_va = va_all.loc[g_va, "issue_date"].to_numpy()
    d_te = te_all.loc[g_te_fr, "issue_date"].to_numpy()
    e_va = va_all.loc[g_va, "ecoregion"].astype(str).to_numpy()
    e_te = te_all.loc[g_te_fr, "ecoregion"].astype(str).to_numpy()

    results: dict[str, Any] = {"horizons": {}}
    saved_models: dict[str, Any] = {}

    for h in ("24h", "48h", "72h"):
        print(f"\n================ HORIZON {h} (FRESH ONLY) ================")
        tcol = f"gt_forecast_risk_{h}"
        y_tr = tr_all.loc[g_tr, tcol].to_numpy(dtype=np.int32)
        y_va = va_all.loc[g_va, tcol].to_numpy(dtype=np.int32)
        yt_full = te_all[tcol].to_numpy(dtype=np.int32)
        yt_fr = yt_full[fr_te_full]

        # Exact M0_v45 predictions on full Test (for M0 Fresh & Combined System ALL PR-AUC)
        b45 = art_v45["channel_B"][h]
        zb45 = sl(te_all.loc[g_te_full, f"weather_risk_{h}"].to_numpy())
        X45 = te_all.loc[g_te_full, b45["feature_cols"]].astype(np.float32)
        D45 = np.column_stack([
            b45["lgbm"].predict(X45, raw_score=True),
            b45["lgbm_fresh"].predict(X45, raw_score=True),
            b45["xgb"].predict(xgb.DMatrix(X45, base_margin=zb45), output_margin=True) - zb45,
            b45["cat"].predict(Pool(X45, baseline=zb45), prediction_type="RawFormulaVal") - zb45,
            sl(b45["lr"].predict_proba(b45["scaler"].transform(te_all.loc[g_te_full, v45.LIN_COLS].astype(np.float32)))[:, 1]) - zb45,
        ])
        p45_full = np.zeros(len(te_all), dtype=np.float32)
        p45_full[g_te_full] = np.clip(b45["platt"].predict_proba((zb45 + b45["alpha"] * (D45 @ np.array(b45["coefs"]))).reshape(-1, 1))[:, 1], 0.0, 1.0)
        p0_fr = p45_full[fr_te_full]

        # Fixed FP targets (v4.5 WATCH Fresh FP & Baseline Fresh FP — ZERO extra false positives!)
        fp_v45 = int(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["fresh"]["fp"])
        fp_base = int(m_v45["horizons"][h]["Baseline_prod"]["fresh"]["fp"])

        # Pillar 1: optimal init logit blend between weather_risk_{h} and Fresh-13yr OOF on Val Fresh
        lw_tr = sl(tr_all.loc[g_tr, f"weather_risk_{h}"].to_numpy())
        lw_va = sl(va_all.loc[g_va, f"weather_risk_{h}"].to_numpy())
        lw_te = sl(te_all.loc[g_te_fr, f"weather_risk_{h}"].to_numpy())
        lf_tr = tr_all.loc[g_tr, f"logit_fresh13_{h}"].to_numpy(dtype=np.float64)
        lf_va = va_all.loc[g_va, f"logit_fresh13_{h}"].to_numpy(dtype=np.float64)
        lf_te = te_all.loc[g_te_fr, f"logit_fresh13_{h}"].to_numpy(dtype=np.float64)
        best_wi, best_ap_i = 0.5, -1.0
        for wi in np.linspace(0.0, 1.0, 21):
            ap = float(average_precision_score(y_va, expit(wi * lw_va + (1.0 - wi) * lf_va)))
            if ap > best_ap_i:
                best_ap_i, best_wi = ap, float(wi)
        zb_tr = best_wi * lw_tr + (1.0 - best_wi) * lf_tr
        zb_va = best_wi * lw_va + (1.0 - best_wi) * lf_va
        zb_te = best_wi * lw_te + (1.0 - best_wi) * lf_te
        print(f"  Init blend weight w_weather={best_wi:.2f} / w_fresh13={1-best_wi:.2f} (init Val Fresh PR={best_ap_i:.5f})")

        # M1: Pure Fresh-Only Multi-GBDT on v4.5 + Fresh13yr
        _, zv1, zt1, inf1 = fit_fresh_residual_stacker(zb_tr, zb_va, zb_te, Xtr1, y_tr, Xva1, y_va, Xte1, L_tr, L_va, L_te, f_p1)
        pl1 = LogisticRegression(C=10.0).fit(zv1.reshape(-1, 1), y_va)
        p1_fr = np.zeros(len(yt_fr), dtype=np.float32)
        p1_fr[g_te_fr[fr_te_full]] = np.clip(pl1.predict_proba(zt1.reshape(-1, 1))[:, 1], 0.0, 1.0)

        # M2: M1 + Pillar 2 (Cloud-Clearing + Anisotropic 3x3)
        zr2, zv2, zt2, inf2 = fit_fresh_residual_stacker(zb_tr, zb_va, zb_te, Xtr2, y_tr, Xva2, y_va, Xte2, L_tr, L_va, L_te, f_p2)
        pl2 = LogisticRegression(C=10.0).fit(zv2.reshape(-1, 1), y_va)
        p2_fr = np.zeros(len(yt_fr), dtype=np.float32)
        p2_fr[g_te_fr[fr_te_full]] = np.clip(pl2.predict_proba(zt2.reshape(-1, 1))[:, 1], 0.0, 1.0)

        # M3: M2 + Pillar 3 (Hard-Negative Cascade: Focal + LambdaRank + Hard-XGB)
        zv3, zt3, inf3 = fit_hard_neg_cascade(zr2, zv2, zt2, Xtr2, y_tr, d_tr, Xva2, y_va, d_va, Xte2, d_te)
        pl3 = LogisticRegression(C=10.0).fit(zv3.reshape(-1, 1), y_va)
        p3_fr = np.zeros(len(yt_fr), dtype=np.float32)
        p3_fr[g_te_fr[fr_te_full]] = np.clip(pl3.predict_proba(zt3.reshape(-1, 1))[:, 1], 0.0, 1.0)

        # M4: M3 + Pillar 4 (Regularized Neyman-Pearson Ecoregion Calibration)
        _, p4_g, inf4 = apply_neyman_pearson_ecocalib(zv3, y_va, e_va, zt3, e_te)
        p4_fr = np.zeros(len(yt_fr), dtype=np.float32)
        p4_fr[g_te_fr[fr_te_full]] = np.clip(p4_g, 0.0, 1.0)

        # Build Combined System ALL PR-AUC (v5_fresh on Fresh + v4.5 on Continuing)
        p_best_full = p45_full.copy()
        p_best_full[fr_te_full] = p4_fr

        h_res: dict[str, Any] = {"fp_v45_target": fp_v45, "fp_base_target": fp_base, "models": {}}
        for nm, pf in (
            ("M0_v45_Fresh", p0_fr),
            ("M1_Pillar1_Fresh13yr", p1_fr),
            ("M2_Pillar2_CloudAniso", p2_fr),
            ("M3_Pillar3_HardNeg_Cascade", p3_fr),
            ("M4_Pillar4_NeymanPearson", p4_fr),
        ):
            at_v45 = eval_at_fixed_fp(yt_fr, pf, fp_v45)
            at_base = eval_at_fixed_fp(yt_fr, pf, fp_base)
            pr_all = float(average_precision_score(yt_fr, pf))
            roc_all = float(roc_auc_score(yt_fr, pf))
            pr_dnb = float(average_precision_score(yt_fr[dnb_fr_te], pf[dnb_fr_te]))
            pr_cld = float(average_precision_score(yt_fr[cld_fr_te], pf[cld_fr_te])) if yt_fr[cld_fr_te].sum() > 0 else 0.0
            pr_nb3 = float(average_precision_score(yt_fr[nb3_fr_te], pf[nb3_fr_te])) if yt_fr[nb3_fr_te].sum() > 0 else 0.0
            # Cloud FN recovered at fixed FP_v45
            cld_tp = int(((pf[cld_fr_te] >= at_v45["th"]) & (yt_fr[cld_fr_te] == 1)).sum())
            # 3x3 neighbor TP at fixed FP_v45
            nb3_tp = int(((pf[nb3_fr_te] >= at_v45["th"]) & (yt_fr[nb3_fr_te] == 1)).sum())
            h_res["models"][nm] = {
                "fresh_pr_auc": round(pr_all, 5),
                "fresh_roc_auc": round(roc_all, 5),
                "dnb_fresh_pr": round(pr_dnb, 5),
                "cloud_fresh_pr": round(pr_cld, 5),
                "nb3x3_fresh_pr": round(pr_nb3, 5),
                "at_fp_v45": at_v45,
                "at_fp_base": at_base,
                "cloud_tp_at_fp_v45": cld_tp,
                "nb3x3_tp_at_fp_v45": nb3_tp,
            }
            print(f"  {nm:28s} | FreshPR={pr_all:.5f} | DNB={pr_dnb:.4f} | CldPR={pr_cld:.4f} (TP={cld_tp}) | @FP_v45({fp_v45}): TP={at_v45['tp']} FN={at_v45['fn']} ({at_v45['rec']}%) | @FP_base({fp_base}): TP={at_base['tp']} ({at_base['rec']}%)")

        all_pr_v45 = float(average_precision_score(yt_full, p45_full))
        all_pr_v5 = float(average_precision_score(yt_full, p_best_full))
        h_res["combined_system_all_pr"] = {"v45": round(all_pr_v45, 5), "v5_fresh_plus_v45_cont": round(all_pr_v5, 5), "delta": round(all_pr_v5 - all_pr_v45, 5)}
        h_res["meta"] = {"init_w_weather": best_wi, "m1": {k: v for k, v in inf1.items() if k != "bundle"}, "m2": {k: v for k, v in inf2.items() if k != "bundle"}, "m3": {k: v for k, v in inf3.items() if k != "bundle"}, "m4": inf4}
        print(f"  -> Combined ALL PR-AUC: v4.5={all_pr_v45:.5f} -> v5_fresh+v4.5={all_pr_v5:.5f} (Δ={all_pr_v5-all_pr_v45:+.5f})")
        results["horizons"][h] = h_res
        saved_models[h] = {"init_w_weather": best_wi, "m2": inf2["bundle"], "m3": inf3["bundle"], "m4_ecocalib": inf4}

    joblib.dump({"stage": "05_fresh_specialist_v5", "horizons": saved_models, "heat_map": hm, "eco_map": eco_map}, MODEL_OUT, compress=3)
    METRICS_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown Report
    md = [
        "# BÁO CÁO TỐI ƯU CHUYÊN SÂU CHÁY MỚI (`STAGE 05 v5_fresh` — 4 TRỤ CỘT)",
        "",
        "- **Mục tiêu cốt lõi:** **TĂNG `TP` (giảm `FN`) của nhóm Cháy mới tại ĐÚNG `FP` CỐ ĐỊNH (`0` tăng báo giả!)** so với `v4.5` và `Baseline`.",
        "- **Kiểm chứng sạch:** Val & Test **100% `previous-runs-api`**; `Stage 04 Fresh-13yr OOF` Fold 3 dừng cứng tại `2024-06-30`; không đụng production / `v2` / `v3` / `v4` / `v4.5`.",
        "",
    ]
    for h in ("24h", "48h", "72h"):
        hr = results["horizons"][h]
        p0 = hr["models"]["M0_v45_Fresh"]["fresh_pr_auc"]
        tp0_v = hr["models"]["M0_v45_Fresh"]["at_fp_v45"]["tp"]
        tp0_b = hr["models"]["M0_v45_Fresh"]["at_fp_base"]["tp"]
        md += [
            f"## Horizon `{h}` (ALL System PR-AUC: `v4.5 = {hr['combined_system_all_pr']['v45']:.5f}` → `v5_fresh+v4.5 = {hr['combined_system_all_pr']['v5_fresh_plus_v45_cont']:.5f}`, `Δ = {hr['combined_system_all_pr']['delta']:+.5f}`)",
            "",
            f"| Trụ cột | **`Fresh PR`** | **`Δ vs v4.5`** | `DNB PR` | `Cloud PR` | `3×3 PR` | **`TP @ FP=v4.5 ({hr['fp_v45_target']:,})`** | **`ΔTP`** | `FN` | **`TP @ FP=Base ({hr['fp_base_target']:,})`** | **`ΔTP`** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for nm in ("M0_v45_Fresh", "M1_Pillar1_Fresh13yr", "M2_Pillar2_CloudAniso", "M3_Pillar3_HardNeg_Cascade", "M4_Pillar4_NeymanPearson"):
            d = hr["models"][nm]
            av, ab = d["at_fp_v45"], d["at_fp_base"]
            md.append(
                f"| `{nm}` | **{d['fresh_pr_auc']:.5f}** | **{d['fresh_pr_auc']-p0:+.5f}** | {d['dnb_fresh_pr']:.4f} | {d['cloud_fresh_pr']:.4f} | {d['nb3x3_fresh_pr']:.4f} | **{av['tp']:,}** ({av['rec']}%) | **{av['tp']-tp0_v:+d}** | {av['fn']:,} | **{ab['tp']:,}** ({ab['rec']}%) | **{ab['tp']-tp0_b:+d}** |"
            )
        md.append("")
        md.append(f"- Pillar 1 init weight `weather/fresh13`: `{hr['meta']['init_w_weather']:.2f} / {1-hr['meta']['init_w_weather']:.2f}` | Pillar 3 cascade weights: `{hr['meta']['m3']['weights']}` | Pillar 4 eco-calib: `accepted={hr['meta']['m4']['accepted']}, lam={hr['meta']['m4']['lam']}`")
        md.append("")

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[v5_fresh] ALL DONE in {time.time()-t0:.1f}s -> {MODEL_OUT}, {METRICS_OUT}, {REPORT_MD}")


if __name__ == "__main__":
    main()
