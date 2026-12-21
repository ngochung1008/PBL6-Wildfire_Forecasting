"""Step 3 (Stage 05 v5 Unified — Hướng 1):
Combines ALL verified ready high-signal upgrades into ONE strictly-causal, cleanly-ablated pipeline:
  1. Forward NWP t2/t3 composites engineered from the existing 100% pure `previous-runs-api`
     `t1..t3` forecasts (hourly rich `t2/t3` fetch skipped due to upstream Open-Meteo ReadTimeout)
  2. Real ERA5-Land Soil Moisture (0-7cm, 7-28cm, soil temp, 7d/14d deltas, DOY z-score fit on
     2018-2023, STRICT causal lag-1 shift: issue_date = obs_date + 1 day, 100% coverage 2022-2026)
  3. Pillar 2 Cloud-Clearing + Anisotropic 3x3 terrain/forest-bridge/directional features (18 cols)
  4. Strictly-causal `TeleViT_VN_Lite` OOF (431K params, 2-fold) + `Fresh-13yr` OOF
     with Val-tuned non-negative init-logit blend + 3-seed bagged Multi-GBDT residual stacker
  5. Stage-2 Hard-Negative Cascade (Stabilized Focal LGBM + Daily LambdaRank + Hard-XGB)
     with regime-specific Val-gated blending + smooth Platt calibration + monotonic 3-tier alerts.

Strictly isolated under `models/fusion_v5/` — NEVER touches production / v2 / v3 / v4 / v4.5 / v4.6 / v5_fresh.

Outputs:
  - models/fusion_v5/multimodal_fusion_v5.joblib
  - models/fusion_v5/metrics_fusion_v5.json
  - reports/STAGE05_V5_UNIFIED_REPORT.md
"""

from __future__ import annotations

import importlib.util
import json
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
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v45 = _load_mod("v45_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03e_train_multimodal_fusion_v45.py")
v5f = _load_mod("v5f_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03g_train_fresh_specialist_v5.py")

EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"
ERA5_SM_PATH = EXT_DIR / "era5_land_soil_moisture_2022h2_2026.parquet"
TV_LITE_OOF_PATH = PROJECT_ROOT / "models" / "fusion_v5" / "stage04_televit_lite_oof_2022h2_2026.parquet"
FRESH13_OOF_PATH = PROJECT_ROOT / "models" / "fusion_v5_fresh" / "stage04_fresh13_oof_2022h2_2026.parquet"
V45_MODEL_PATH = PROJECT_ROOT / "models" / "fusion_v45" / "multimodal_fusion_v45.joblib"
V45_METRICS_PATH = PROJECT_ROOT / "models" / "fusion_v45" / "metrics_fusion_v45.json"

OUT_DIR = PROJECT_ROOT / "models" / "fusion_v5"
MODEL_OUT = OUT_DIR / "multimodal_fusion_v5.joblib"
METRICS_OUT = OUT_DIR / "metrics_fusion_v5.json"
REPORT_MD = PROJECT_ROOT / "reports" / "STAGE05_V5_UNIFIED_REPORT.md"

NWP_T2T3_FWD_COLS = [
    "nwp_vpd_2d_max", "nwp_vpd_3d_max",
    "nwp_vpd_2d_mean", "nwp_vpd_3d_mean",
    "nwp_t2m_2d_max", "nwp_t2m_3d_max",
    "nwp_rain_2d_fwd", "nwp_dry_days_3d_fwd",
    "nwp_vpd_t2_minus_t1", "nwp_vpd_t3_minus_t1",
    "nwp_rain_t2_minus_t1", "nwp_rain_t3_minus_t1",
    "nwp_vpd_t2_3x3", "nwp_vpd_t3_3x3",
    "nwp_rain_t2_3x3", "nwp_rain_t3_3x3",
]

ERA5_SM_RAW_COLS = [
    "era5_sm07_mean", "era5_sm07_min", "era5_sm728_mean", "era5_st07_max",
    "era5_sm07_delta_7d", "era5_sm07_delta_14d", "era5_sm728_delta_14d", "era5_sm07_anom_z",
]
ERA5_SM_COLS = ERA5_SM_RAW_COLS + [
    "era5_dry_soil_x_vpd_t1", "era5_dry_soil_x_vpd_3d", "era5_dry_soil_x_et0_t1",
    "era5_sm07_mean_3x3", "era5_sm07_adv_vs_3x3",
]
OOF_NEURAL_COLS = [
    "logit_tv_24h", "logit_tv_48h", "logit_tv_72h",
    "tv_minus_w24", "tv_minus_w48", "tv_minus_w72",
    "logit_fresh13_24h", "logit_fresh13_48h", "logit_fresh13_72h",
    "fresh13_minus_w24", "fresh13_minus_w48", "fresh13_minus_w72",
]


def sl(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def eval_at_fp(y: np.ndarray, p: np.ndarray, target_fp: int) -> dict[str, Any]:
    return v5f.eval_at_fixed_fp(y, p, target_fp)


def add_v5_features(
    df: pd.DataFrame,
    era5_sm: pd.DataFrame,
    tv_oof: pd.DataFrame,
    f13_oof: pd.DataFrame,
    adj: np.ndarray,
    grids: list[str],
) -> pd.DataFrame:
    n_g = len(grids)
    # 1. Merge ERA5-Land Soil Moisture (already strictly lag-1 causal!)
    df = df.merge(era5_sm[["issue_date", "grid_id"] + ERA5_SM_RAW_COLS], on=["issue_date", "grid_id"], how="left")

    # 2. Merge strictly-causal TeleViT_VN_Lite OOF + Fresh-13yr OOF
    df = df.merge(tv_oof[["issue_date", "grid_id", "tv_lite_24h", "tv_lite_48h", "tv_lite_72h"]], on=["issue_date", "grid_id"], how="left")
    df = df.merge(f13_oof[["issue_date", "grid_id", "p_fresh13_24h", "logit_fresh13_24h", "p_fresh13_48h", "logit_fresh13_48h", "p_fresh13_72h", "logit_fresh13_72h"]], on=["issue_date", "grid_id"], how="left")
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    for c in ("tv_lite_24h", "tv_lite_48h", "tv_lite_72h", "p_fresh13_24h", "p_fresh13_48h", "p_fresh13_72h"):
        assert int(df[c].isna().sum()) == 0, f"Nulls found in OOF column {c}!"

    # 3. Forward NWP t2/t3 composites from existing 100%-pure previous-runs-api t1..t3 columns
    v1 = df["nwp_vpd_t1"].to_numpy(dtype=np.float32)
    v2 = df["nwp_vpd_t2"].to_numpy(dtype=np.float32)
    v3 = df["nwp_vpd_t3"].to_numpy(dtype=np.float32)
    t1 = df["nwp_t2m_t1"].to_numpy(dtype=np.float32)
    t2 = df["nwp_t2m_t2"].to_numpy(dtype=np.float32)
    t3 = df["nwp_t2m_t3"].to_numpy(dtype=np.float32)
    r1 = df["nwp_rain_t1"].to_numpy(dtype=np.float32)
    r2 = df["nwp_rain_t2"].to_numpy(dtype=np.float32)
    r3 = df["nwp_rain_t3"].to_numpy(dtype=np.float32)

    df["nwp_vpd_2d_max"] = np.fmax(v1, v2).astype(np.float32)
    df["nwp_vpd_3d_max"] = np.fmax(df["nwp_vpd_2d_max"].to_numpy(dtype=np.float32), v3).astype(np.float32)
    df["nwp_vpd_2d_mean"] = (0.5 * (v1 + v2)).astype(np.float32)
    df["nwp_vpd_3d_mean"] = ((v1 + v2 + v3) / 3.0).astype(np.float32)
    df["nwp_t2m_2d_max"] = np.fmax(t1, t2).astype(np.float32)
    df["nwp_t2m_3d_max"] = np.fmax(df["nwp_t2m_2d_max"].to_numpy(dtype=np.float32), t3).astype(np.float32)
    df["nwp_rain_2d_fwd"] = (r1 + r2).astype(np.float32)
    df["nwp_dry_days_3d_fwd"] = ((r1 < 1.0).astype(np.float32) + (r2 < 1.0).astype(np.float32) + (r3 < 1.0).astype(np.float32)).astype(np.float32)
    df["nwp_vpd_t2_minus_t1"] = (v2 - v1).astype(np.float32)
    df["nwp_vpd_t3_minus_t1"] = (v3 - v1).astype(np.float32)
    df["nwp_rain_t2_minus_t1"] = (r2 - r1).astype(np.float32)
    df["nwp_rain_t3_minus_t1"] = (r3 - r1).astype(np.float32)

    v45.add_spatial_3x3_means(
        df,
        ["nwp_vpd_t2", "nwp_vpd_t3", "nwp_rain_t2", "nwp_rain_t3", "era5_sm07_mean"],
        adj, n_g,
    )
    # 4. ERA5-Land Soil Moisture physical interactions
    dry_soil = np.clip(0.5 - df["era5_sm07_mean"].to_numpy(dtype=np.float32), 0.0, 0.5)
    df["era5_dry_soil_x_vpd_t1"] = (dry_soil * df["nwp_aft_vpd_max_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["era5_dry_soil_x_vpd_3d"] = (dry_soil * df["nwp_vpd_3d_max"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["era5_dry_soil_x_et0_t1"] = (dry_soil * df["nwp_et0_sum_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["era5_sm07_adv_vs_3x3"] = (df["era5_sm07_mean_3x3"] - df["era5_sm07_mean"]).astype(np.float32)

    # 5. Neural & Fresh-13yr OOF logit differentials
    for h, k in (("24h", "24"), ("48h", "48"), ("72h", "72")):
        df[f"logit_tv_{h}"] = sl(df[f"tv_lite_{h}"].to_numpy()).astype(np.float32)
        df[f"tv_minus_w{k}"] = (df[f"logit_tv_{h}"] - df[f"logit_w{k}"]).astype(np.float32)
        df[f"fresh13_minus_w{k}"] = (df[f"logit_fresh13_{h}"] - df[f"logit_w{k}"]).astype(np.float32)

    # 6. Exact Pillar 2 Cloud-Clearing + Anisotropic 3x3 features (18 cols)
    v5f.add_pillar2_features(df, grids)

    for c in NWP_T2T3_FWD_COLS + ERA5_SM_COLS + v5f.PILLAR2_COLS:
        df[c] = np.nan_to_num(df[c].to_numpy(dtype=np.float32), nan=0.0).astype(np.float32)
    return df


def predict_v45_ref(art_v45: dict, h: str, sub: pd.DataFrame, gm: np.ndarray) -> np.ndarray:
    b = art_v45["channel_B"][h]
    zb = sl(sub.loc[gm, f"weather_risk_{h}"].to_numpy())
    X = sub.loc[gm, b["feature_cols"]].astype(np.float32)
    D = np.column_stack([
        b["lgbm"].predict(X, raw_score=True),
        b["lgbm_fresh"].predict(X, raw_score=True),
        b["xgb"].predict(xgb.DMatrix(X, base_margin=zb), output_margin=True) - zb,
        b["cat"].predict(Pool(X, baseline=zb), prediction_type="RawFormulaVal") - zb,
        sl(b["lr"].predict_proba(b["scaler"].transform(sub.loc[gm, v45.LIN_COLS].astype(np.float32)))[:, 1]) - zb,
    ])
    p = np.zeros(len(sub), dtype=np.float32)
    p[gm] = np.clip(b["platt"].predict_proba((zb + b["alpha"] * (D @ np.array(b["coefs"]))).reshape(-1, 1))[:, 1], 0.0, 1.0)
    return p


def fit_bagged_residual_stacker(
    zb_tr: np.ndarray, zb_va: np.ndarray, zb_te: np.ndarray,
    X_tr: pd.DataFrame, y_tr: np.ndarray, is_fr_tr: np.ndarray,
    X_va: pd.DataFrame, y_va: np.ndarray,
    X_te: pd.DataFrame,
    Xl_tr_raw: np.ndarray, Xl_va_raw: np.ndarray, Xl_te_raw: np.ndarray,
    fcols: list[str],
    seeds: tuple[int, ...] = (42,),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    w_fresh = np.where(is_fr_tr == 1.0, 2.0, 1.0).astype(np.float32)

    m_lgbs, m_lfrs, m_xgbs, m_cats = [], [], [], []
    dr_l = dv_l = dt_l = 0.0
    dr_lf = dv_lf = dt_lf = 0.0
    dr_x = dv_x = dt_x = 0.0
    dr_c = dv_c = dt_c = 0.0

    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=zb_tr)
    dva = lgb.Dataset(X_va, label=y_va, init_score=zb_va, reference=dtr)
    dtr_fr = lgb.Dataset(X_tr, label=y_tr, weight=w_fresh, init_score=zb_tr)
    dva_fr = lgb.Dataset(X_va, label=y_va, init_score=zb_va, reference=dtr_fr)
    dx_tr = xgb.DMatrix(X_tr, label=y_tr, base_margin=zb_tr)
    dx_va = xgb.DMatrix(X_va, label=y_va, base_margin=zb_va)
    dx_te = xgb.DMatrix(X_te, base_margin=zb_te)
    cp_tr = Pool(X_tr, label=y_tr, baseline=zb_tr)
    cp_va = Pool(X_va, label=y_va, baseline=zb_va)
    cp_te = Pool(X_te, baseline=zb_te)

    for sd in seeds:
        # 1) LightGBM residual
        ml = lgb.train(
            {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 23, "max_depth": 5,
             "min_child_samples": 220, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
             "lambda_l1": 4.0, "lambda_l2": 18.0, "seed": sd, "num_threads": -1, "verbose": -1},
            dtr, num_boost_round=900, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        m_lgbs.append(ml)
        dr_l = dr_l + ml.predict(X_tr, raw_score=True) / len(seeds)
        dv_l = dv_l + ml.predict(X_va, raw_score=True) / len(seeds)
        dt_l = dt_l + ml.predict(X_te, raw_score=True) / len(seeds)

        # 2) Fresh-weighted LightGBM residual
        mlf = lgb.train(
            {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4,
             "min_child_samples": 240, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
             "lambda_l1": 5.0, "lambda_l2": 20.0, "seed": sd + 65, "num_threads": -1, "verbose": -1},
            dtr_fr, num_boost_round=800, valid_sets=[dva_fr], callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        m_lfrs.append(mlf)
        dr_lf = dr_lf + mlf.predict(X_tr, raw_score=True) / len(seeds)
        dv_lf = dv_lf + mlf.predict(X_va, raw_score=True) / len(seeds)
        dt_lf = dt_lf + mlf.predict(X_te, raw_score=True) / len(seeds)

        # 3) XGBoost residual
        mx = xgb.train(
            {"objective": "binary:logistic", "eval_metric": "logloss", "learning_rate": 0.02, "max_depth": 4,
             "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.55,
             "reg_alpha": 4.0, "reg_lambda": 20.0, "tree_method": "hist", "seed": sd, "nthread": -1},
            dx_tr, num_boost_round=900, evals=[(dx_va, "va")], early_stopping_rounds=50, verbose_eval=False,
        )
        m_xgbs.append(mx)
        dr_x = dr_x + (mx.predict(dx_tr, output_margin=True) - zb_tr) / len(seeds)
        dv_x = dv_x + (mx.predict(dx_va, output_margin=True) - zb_va) / len(seeds)
        dt_x = dt_x + (mx.predict(dx_te, output_margin=True) - zb_te) / len(seeds)

        # 4) CatBoost residual
        mc = CatBoostClassifier(
            iterations=900, learning_rate=0.03, depth=5, l2_leaf_reg=16.0,
            loss_function="Logloss", eval_metric="Logloss", random_seed=sd, verbose=0, thread_count=-1,
        )
        mc.fit(cp_tr, eval_set=cp_va, early_stopping_rounds=50, verbose=False)
        m_cats.append(mc)
        dr_c = dr_c + (mc.predict(cp_tr, prediction_type="RawFormulaVal") - zb_tr) / len(seeds)
        dv_c = dv_c + (mc.predict(cp_va, prediction_type="RawFormulaVal") - zb_va) / len(seeds)
        dt_c = dt_c + (mc.predict(cp_te, prediction_type="RawFormulaVal") - zb_te) / len(seeds)

    # 5) Linear residual stacker
    sc = StandardScaler()
    Xl_tr = sc.fit_transform(Xl_tr_raw)
    Xl_va = sc.transform(Xl_va_raw)
    Xl_te = sc.transform(Xl_te_raw)
    m_lr = LogisticRegression(C=0.5, max_iter=300, random_state=42).fit(Xl_tr, y_tr)
    dr_r = sl(m_lr.predict_proba(Xl_tr)[:, 1]) - zb_tr
    dv_r = sl(m_lr.predict_proba(Xl_va)[:, 1]) - zb_va
    dt_r = sl(m_lr.predict_proba(Xl_te)[:, 1]) - zb_te

    Dr = np.column_stack([dr_l, dr_lf, dr_x, dr_c, dr_r])
    Dv = np.column_stack([dv_l, dv_lf, dv_x, dv_c, dv_r])
    Dt = np.column_stack([dt_l, dt_lf, dt_x, dt_c, dt_r])
    names = ["lgb", "lgb_fresh", "xgb", "cat", "lr"]
    co = minimize(
        lambda c: -float(np.mean(y_tr[:1] * 0 + y_va * np.log(np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)) + (1 - y_va) * np.log(1 - np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)))),
        np.array([0.25, 0.20, 0.25, 0.20, 0.10]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 5,
    ).x

    base_ll = float(log_loss(y_va, np.clip(expit(zb_va), 1e-6, 1 - 1e-6)))
    best_a, best_pr = 1.0, float(average_precision_score(y_va, expit(zb_va + Dv @ co)))
    for a in np.linspace(0.6, 1.3, 15):
        ptry = np.clip(expit(zb_va + a * (Dv @ co)), 1e-6, 1 - 1e-6)
        pr = float(average_precision_score(y_va, ptry))
        if float(log_loss(y_va, ptry)) <= base_ll + 0.005 and pr > best_pr:
            best_pr, best_a = pr, float(a)

    zr = zb_tr + best_a * (Dr @ co)
    zv = zb_va + best_a * (Dv @ co)
    zt = zb_te + best_a * (Dt @ co)

    imp = np.mean([m.feature_importance(importance_type="gain") for m in m_lgbs], axis=0)
    imp = imp / (imp.sum() + 1e-12)
    top_f = [{"feature": c, "importance": round(float(v), 5)} for c, v in sorted(zip(fcols, imp), key=lambda x: x[1], reverse=True)[:18]]
    return zr, zv, zt, {
        "coefs": {n: round(float(x), 4) for n, x in zip(names, co)},
        "alpha": round(best_a, 3),
        "val_pr_auc": round(best_pr, 5),
        "n_seeds": len(seeds),
        "top_features": top_f,
        "bundle": {
            "lgbms": m_lgbs, "lgbms_fresh": m_lfrs, "xgbs": m_xgbs, "cats": m_cats,
            "lr": m_lr, "scaler": sc, "coefs": [float(x) for x in co], "alpha": best_a, "feature_cols": fcols,
        },
    }


def fit_regime_cascade(
    zr_m2: np.ndarray, zv_m2: np.ndarray, zt_m2: np.ndarray,
    X_tr: pd.DataFrame, y_tr: np.ndarray, d_tr: np.ndarray, fr_tr: np.ndarray,
    X_va: pd.DataFrame, y_va: np.ndarray, d_va: np.ndarray, fr_va: np.ndarray,
    X_te: pd.DataFrame, d_te: np.ndarray, fr_te: np.ndarray,
    cand_th: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    p_tr_m2, p_va_m2 = expit(zr_m2), expit(zv_m2)
    mh = p_tr_m2 >= cand_th
    mvh = p_va_m2 >= cand_th
    Xh_tr, yh_tr, zh_tr, dh_tr = X_tr.loc[mh].reset_index(drop=True), y_tr[mh], zr_m2[mh], d_tr[mh]
    Xh_va, yh_va, zh_va, dvh = X_va.loc[mvh].reset_index(drop=True), y_va[mvh], zv_m2[mvh], d_va[mvh]

    # 1) Stabilized Focal-Weighted LGBM (gamma=1.5)
    dtr_f = lgb.Dataset(Xh_tr, label=yh_tr, init_score=zh_tr)
    dva_f = lgb.Dataset(Xh_va, label=yh_va, init_score=zh_va, reference=dtr_f)
    m_foc = lgb.train(
        {"objective": v5f.make_stabilized_focal_obj(1.5), "metric": "average_precision", "learning_rate": 0.015,
         "num_leaves": 15, "max_depth": 4, "min_child_samples": 180, "feature_fraction": 0.50,
         "bagging_fraction": 0.80, "bagging_freq": 1, "lambda_l1": 6.0, "lambda_l2": 25.0,
         "seed": 77, "num_threads": -1, "verbose": -1},
        dtr_f, num_boost_round=500, valid_sets=[dva_f], callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    dzv_f = m_foc.predict(X_va, raw_score=True)
    dzt_f = m_foc.predict(X_te, raw_score=True)

    # 2) Daily Pairwise LambdaRank LGBM (truncation=40)
    ord_tr = np.argsort(dh_tr, kind="mergesort")
    dh_s, yh_s = dh_tr[ord_tr], yh_tr[ord_tr]
    Xh_s = Xh_tr.iloc[ord_tr].reset_index(drop=True)
    df_grp = pd.DataFrame({"d": dh_s, "y": yh_s}).groupby("d", sort=False).agg(cnt=("y", "size"), pos=("y", "sum"))
    keep_d = set(df_grp.index[(df_grp["pos"] >= 1) & (df_grp["cnt"] >= 3)].tolist())
    km = np.array([d in keep_d for d in dh_s], dtype=bool)
    Xk_tr, yk_tr, dk_tr = Xh_s.loc[km].reset_index(drop=True), yh_s[km], dh_s[km]
    grp_tr = pd.Series(dk_tr).value_counts(sort=False).reindex(dict.fromkeys(dk_tr)).to_numpy(dtype=np.int32)

    ord_va = np.argsort(dvh, kind="mergesort")
    dv_s, yv_s = dvh[ord_va], yh_va[ord_va]
    Xv_s = Xh_va.iloc[ord_va].reset_index(drop=True)
    df_gv = pd.DataFrame({"d": dv_s, "y": yv_s}).groupby("d", sort=False).agg(cnt=("y", "size"), pos=("y", "sum"))
    keep_dv = set(df_gv.index[(df_gv["pos"] >= 1) & (df_gv["cnt"] >= 3)].tolist())
    kmv = np.array([d in keep_dv for d in dv_s], dtype=bool)
    Xk_va, yk_va, dk_va = Xv_s.loc[kmv].reset_index(drop=True), yv_s[kmv], dv_s[kmv]
    grp_va = pd.Series(dk_va).value_counts(sort=False).reindex(dict.fromkeys(dk_va)).to_numpy(dtype=np.int32)

    m_rk = lgb.train(
        {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10, 25], "lambdarank_truncation_level": 40,
         "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4, "min_child_samples": 150,
         "feature_fraction": 0.50, "bagging_fraction": 0.80, "bagging_freq": 1,
         "lambda_l1": 5.0, "lambda_l2": 20.0, "seed": 99, "num_threads": -1, "verbose": -1},
        lgb.Dataset(Xk_tr, label=yk_tr, group=grp_tr),
        num_boost_round=400,
        valid_sets=[lgb.Dataset(Xk_va, label=yk_va, group=grp_va)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    rk_va_z = v5f.daily_zscore(m_rk.predict(X_va), d_va)
    rk_te_z = v5f.daily_zscore(m_rk.predict(X_te), d_te)

    # 3) Hard-Candidate XGBoost
    m_hx = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "aucpr", "learning_rate": 0.015, "max_depth": 4,
         "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.50,
         "reg_alpha": 6.0, "reg_lambda": 25.0, "tree_method": "hist", "seed": 77, "nthread": -1},
        xgb.DMatrix(Xh_tr, label=yh_tr, base_margin=zh_tr),
        num_boost_round=500,
        evals=[(xgb.DMatrix(Xh_va, label=yh_va, base_margin=zh_va), "va")],
        early_stopping_rounds=40, verbose_eval=False,
    )
    dzv_hx = m_hx.predict(xgb.DMatrix(X_va, base_margin=zv_m2), output_margin=True) - zv_m2
    dzt_hx = m_hx.predict(xgb.DMatrix(X_te, base_margin=zt_m2), output_margin=True) - zt_m2

    # Tune non-negative cascade weights SEPARATELY for Fresh vs Continuing strictly on Val PR-AUC!
    def _tune_regime(mask_va: np.ndarray, label: str) -> tuple[float, float, float, float, float]:
        yv_r = y_va[mask_va]
        zv_r = zv_m2[mask_va]
        base_ap = float(average_precision_score(yv_r, expit(zv_r)))
        best_ap, best_w = base_ap, (0.0, 0.0, 0.0)
        for wf in (0.0, 0.15, 0.30, 0.45):
            for wr in (0.0, 0.02, 0.05, 0.08):
                for wx in (0.0, 0.15, 0.30, 0.45):
                    if wf == 0.0 and wr == 0.0 and wx == 0.0:
                        continue
                    zt = zv_r + wf * dzv_f[mask_va] + wr * rk_va_z[mask_va] + wx * dzv_hx[mask_va]
                    ap = float(average_precision_score(yv_r, expit(zt)))
                    if ap > best_ap + 1e-5:
                        best_ap, best_w = ap, (wf, wr, wx)
        return best_w[0], best_w[1], best_w[2], base_ap, best_ap

    wf_fr, wr_fr, wx_fr, ap0_fr, ap1_fr = _tune_regime(fr_va, "fresh")
    wf_ct, wr_ct, wx_ct, ap0_ct, ap1_ct = _tune_regime(~fr_va, "cont")

    zv_out = zv_m2.copy()
    zt_out = zt_m2.copy()
    zv_out[fr_va] += wf_fr * dzv_f[fr_va] + wr_fr * rk_va_z[fr_va] + wx_fr * dzv_hx[fr_va]
    zv_out[~fr_va] += wf_ct * dzv_f[~fr_va] + wr_ct * rk_va_z[~fr_va] + wx_ct * dzv_hx[~fr_va]
    zt_out[fr_te] += wf_fr * dzt_f[fr_te] + wr_fr * rk_te_z[fr_te] + wx_fr * dzt_hx[fr_te]
    zt_out[~fr_te] += wf_ct * dzt_f[~fr_te] + wr_ct * rk_te_z[~fr_te] + wx_ct * dzt_hx[~fr_te]

    return zv_out, zt_out, {
        "hard_train_n": int(mh.sum()), "hard_train_pos": int(yh_tr.sum()),
        "fresh_weights": {"focal_lgb": wf_fr, "lambdarank_z": wr_fr, "hard_xgb": wx_fr, "val_ap_before": round(ap0_fr, 5), "val_ap_after": round(ap1_fr, 5)},
        "cont_weights": {"focal_lgb": wf_ct, "lambdarank_z": wr_ct, "hard_xgb": wx_ct, "val_ap_before": round(ap0_ct, 5), "val_ap_after": round(ap1_ct, 5)},
        "bundle": {
            "focal_lgb": m_foc, "lambdarank_lgb": m_rk, "hard_xgb": m_hx,
            "fresh_weights": (wf_fr, wr_fr, wx_fr), "cont_weights": (wf_ct, wr_ct, wx_ct), "cand_th": cand_th,
        },
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Stage 05 v5] Loading base + external datasets ...")

    art_v45 = joblib.load(V45_MODEL_PATH)
    m_v45 = json.loads(V45_METRICS_PATH.read_text(encoding="utf-8"))

    base = pd.read_parquet(v45.FUSION_V3_PATH)
    base["issue_date"] = base["issue_date"].astype(str)
    base["grid_id"] = base["grid_id"].astype(str)
    base = (
        base.merge(pd.read_parquet(v45.LUNAR_PATH), on="issue_date", how="left")
        .merge(pd.read_parquet(v45.OSM_PATH), on="grid_id", how="left")
        .merge(pd.read_parquet(v45.WC_PATH), on="grid_id", how="left")
        .sort_values(["issue_date", "grid_id"])
        .reset_index(drop=True)
    )
    nwp_b = pd.read_parquet(v45.NWP_BASE_PATH); nwp_b["issue_date"] = nwp_b["issue_date"].astype(str); nwp_b["grid_id"] = nwp_b["grid_id"].astype(str)
    nwp_r = pd.read_parquet(v45.NWP_RICH_PATH); nwp_r["issue_date"] = nwp_r["issue_date"].astype(str); nwp_r["grid_id"] = nwp_r["grid_id"].astype(str)
    nwp_h = pd.read_parquet(v45.NWP_HIST_PATH); nwp_h["issue_date"] = nwp_h["issue_date"].astype(str); nwp_h["grid_id"] = nwp_h["grid_id"].astype(str)

    era5_sm = pd.read_parquet(ERA5_SM_PATH); era5_sm["issue_date"] = era5_sm["issue_date"].astype(str); era5_sm["grid_id"] = era5_sm["grid_id"].astype(str)
    tv_oof = pd.read_parquet(TV_LITE_OOF_PATH); tv_oof["issue_date"] = tv_oof["issue_date"].astype(str); tv_oof["grid_id"] = tv_oof["grid_id"].astype(str)
    f13_oof = pd.read_parquet(FRESH13_OOF_PATH); f13_oof["issue_date"] = f13_oof["issue_date"].astype(str); f13_oof["grid_id"] = f13_oof["grid_id"].astype(str)

    grids = sorted(base["grid_id"].unique().tolist())
    adj = v45.build_adj_3x3(grids)
    df = v45.prepare_dataset(base, nwp_b, nwp_r, nwp_h, art_v45["heat_map"], art_v45["eco_map"], adj, len(grids))
    df = add_v5_features(df, era5_sm, tv_oof, f13_oof, adj, grids)

    tr = df[df["issue_date"] <= "2024-06-30"].reset_index(drop=True)
    va = df[(df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")].reset_index(drop=True)
    te = df[df["issue_date"] >= "2025-07-01"].reset_index(drop=True)
    val_days = int(va["issue_date"].nunique())
    test_days = int(te["issue_date"].nunique())

    g_tr = (tr["forest_prob"].to_numpy() >= 0.15) & tr["is_forest_eligible"].to_numpy(dtype=bool)
    g_va = (va["forest_prob"].to_numpy() >= 0.15) & va["is_forest_eligible"].to_numpy(dtype=bool)
    g_te = (te["forest_prob"].to_numpy() >= 0.15) & te["is_forest_eligible"].to_numpy(dtype=bool)

    fr_tr_g = tr.loc[g_tr, "is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
    fr_va_g = va.loc[g_va, "is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
    fr_te_g = te.loc[g_te, "is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
    fr_te_full = te["is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
    dnb_te_full = (te["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()

    d_tr_g = tr.loc[g_tr, "issue_date"].to_numpy()
    d_va_g = va.loc[g_va, "issue_date"].to_numpy()
    d_te_g = te.loc[g_te, "issue_date"].to_numpy()

    f_m1 = v45.BASE_B_COLS + v45.HUMAN_COLS + v45.NWP_BASE_COLS + v45.NWP_RICH_COLS + NWP_T2T3_FWD_COLS + ERA5_SM_COLS + v5f.PILLAR2_COLS
    f_m2 = f_m1 + OOF_NEURAL_COLS
    lin_m2_cols = v45.LIN_COLS + ["logit_tv_24h", "logit_tv_48h", "logit_tv_72h", "logit_fresh13_24h", "logit_fresh13_48h", "logit_fresh13_72h"]

    # Coverage audit
    cov = {
        "nwp_rich_t1_val_pct": round(float(nwp_r.loc[(nwp_r["issue_date"] >= "2024-07-01") & (nwp_r["issue_date"] <= "2025-06-30"), "nwp_aft_vpd_max_t1"].notna().mean()) * 100.0, 2),
        "nwp_rich_t1_test_pct": round(float(nwp_r.loc[nwp_r["issue_date"] >= "2025-07-01", "nwp_aft_vpd_max_t1"].notna().mean()) * 100.0, 2),
        "nwp_base_t2t3_test_pct": round(float(nwp_b.loc[nwp_b["issue_date"] >= "2025-07-01", "nwp_vpd_t2"].notna().mean()) * 100.0, 2),
        "nwp_rich_t2t3_hourly": "skipped_upstream_openmeteo_readtimeout",
        "era5_sm_val_pct": round(float(era5_sm.loc[(era5_sm["issue_date"] >= "2024-07-01") & (era5_sm["issue_date"] <= "2025-06-30"), "era5_sm07_mean"].notna().mean()) * 100.0, 2),
        "era5_sm_test_pct": round(float(era5_sm.loc[era5_sm["issue_date"] >= "2025-07-01", "era5_sm07_mean"].notna().mean()) * 100.0, 2),
        "n_feats_m1": len(f_m1),
        "n_feats_m2": len(f_m2),
    }
    print(f"[Stage 05 v5] Coverage & feature counts: {cov}")

    results: dict[str, Any] = {"coverage": cov, "test_days": test_days, "test_rows": int(len(te)), "horizons": {}}
    saved_models: dict[str, Any] = {}

    for h in ("24h", "48h", "72h"):
        print(f"\n==================== STAGE 05 v5 | HORIZON {h} ====================")
        tcol = f"gt_forecast_risk_{h}"
        y_tr = tr.loc[g_tr, tcol].to_numpy(dtype=np.int32)
        y_va_g = va.loc[g_va, tcol].to_numpy(dtype=np.int32)
        yv_full = va[tcol].to_numpy(dtype=np.int32)
        yt_full = te[tcol].to_numpy(dtype=np.int32)

        # M0: Exact v4.5 Reference
        pv0 = predict_v45_ref(art_v45, h, va, g_va)
        pt0 = predict_v45_ref(art_v45, h, te, g_te)
        expected_v45 = float(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["all"]["pr_auc"])
        got_v45 = float(average_precision_score(yt_full, pt0))
        assert abs(got_v45 - expected_v45) < 2e-5, f"M0 v4.5 mismatch on {h}: got {got_v45:.5f} vs expected {expected_v45:.5f}"
        print(f"  [Check] M0_v45_Ref exact match: {got_v45:.5f} == {expected_v45:.5f}")

        bm = m_v45["horizons"][h]["Baseline_prod"]
        fp_v45_all = int(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["all"]["fp"])
        fp_v45_fr = int(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["fresh"]["fp"])
        fp_base_fr = int(bm["fresh"]["fp"])

        # M1: v4.5 + Rich NWP t2/t3 + ERA5-Land SM + Pillar 2 (single seed, init=weather_risk)
        zb_tr1 = sl(tr.loc[g_tr, f"weather_risk_{h}"].to_numpy())
        zb_va1 = sl(va.loc[g_va, f"weather_risk_{h}"].to_numpy())
        zb_te1 = sl(te.loc[g_te, f"weather_risk_{h}"].to_numpy())
        Xtr1, Xva1, Xte1 = tr.loc[g_tr, f_m1].astype(np.float32), va.loc[g_va, f_m1].astype(np.float32), te.loc[g_te, f_m1].astype(np.float32)
        L1_tr = tr.loc[g_tr, v45.LIN_COLS].astype(np.float32).to_numpy()
        L1_va = va.loc[g_va, v45.LIN_COLS].astype(np.float32).to_numpy()
        L1_te = te.loc[g_te, v45.LIN_COLS].astype(np.float32).to_numpy()

        _, zv1, zt1, inf1 = fit_bagged_residual_stacker(
            zb_tr1, zb_va1, zb_te1, Xtr1, y_tr, fr_tr_g.astype(np.float32),
            Xva1, y_va_g, Xte1, L1_tr, L1_va, L1_te, f_m1, seeds=(42,),
        )
        pl1 = LogisticRegression(C=10.0).fit(zv1.reshape(-1, 1), y_va_g)
        pv1 = np.zeros(len(va), dtype=np.float32); pt1 = np.zeros(len(te), dtype=np.float32)
        pv1[g_va] = np.clip(pl1.predict_proba(zv1.reshape(-1, 1))[:, 1], 0.0, 1.0)
        pt1[g_te] = np.clip(pl1.predict_proba(zt1.reshape(-1, 1))[:, 1], 0.0, 1.0)

        # M2: + TeleViT_VN_Lite OOF + Fresh-13yr OOF + Val-tuned init blend + 3-seed bagging
        lw_tr, lw_va, lw_te = zb_tr1, zb_va1, zb_te1
        ltv_tr = tr.loc[g_tr, f"logit_tv_{h}"].to_numpy(dtype=np.float64)
        ltv_va = va.loc[g_va, f"logit_tv_{h}"].to_numpy(dtype=np.float64)
        ltv_te = te.loc[g_te, f"logit_tv_{h}"].to_numpy(dtype=np.float64)
        lf_tr = tr.loc[g_tr, f"logit_fresh13_{h}"].to_numpy(dtype=np.float64)
        lf_va = va.loc[g_va, f"logit_fresh13_{h}"].to_numpy(dtype=np.float64)
        lf_te = te.loc[g_te, f"logit_fresh13_{h}"].to_numpy(dtype=np.float64)

        Lv_i = np.column_stack([lw_va, ltv_va, lf_va])
        wi_raw = minimize(
            lambda w: -float(np.mean(y_va_g * np.log(np.clip(expit(Lv_i @ w), 1e-6, 1 - 1e-6)) + (1 - y_va_g) * np.log(1 - np.clip(expit(Lv_i @ w), 1e-6, 1 - 1e-6)))),
            np.array([0.65, 0.20, 0.15]), method="L-BFGS-B", bounds=[(0.0, 1.5)] * 3,
        ).x
        wi = wi_raw / max(float(wi_raw.sum()), 1e-8)
        zb_tr2 = wi[0] * lw_tr + wi[1] * ltv_tr + wi[2] * lf_tr
        zb_va2 = wi[0] * lw_va + wi[1] * ltv_va + wi[2] * lf_va
        zb_te2 = wi[0] * lw_te + wi[1] * ltv_te + wi[2] * lf_te
        print(f"  [M2 Init blend] w_stgnn_v3={wi[0]:.3f}, w_televit_lite={wi[1]:.3f}, w_fresh13={wi[2]:.3f}")

        Xtr2, Xva2, Xte2 = tr.loc[g_tr, f_m2].astype(np.float32), va.loc[g_va, f_m2].astype(np.float32), te.loc[g_te, f_m2].astype(np.float32)
        L2_tr = tr.loc[g_tr, lin_m2_cols].astype(np.float32).to_numpy()
        L2_va = va.loc[g_va, lin_m2_cols].astype(np.float32).to_numpy()
        L2_te = te.loc[g_te, lin_m2_cols].astype(np.float32).to_numpy()

        zr2, zv2, zt2, inf2 = fit_bagged_residual_stacker(
            zb_tr2, zb_va2, zb_te2, Xtr2, y_tr, fr_tr_g.astype(np.float32),
            Xva2, y_va_g, Xte2, L2_tr, L2_va, L2_te, f_m2, seeds=(42, 1024, 2025),
        )
        pl2 = LogisticRegression(C=10.0).fit(zv2.reshape(-1, 1), y_va_g)
        pv2 = np.zeros(len(va), dtype=np.float32); pt2 = np.zeros(len(te), dtype=np.float32)
        pv2[g_va] = np.clip(pl2.predict_proba(zv2.reshape(-1, 1))[:, 1], 0.0, 1.0)
        pt2[g_te] = np.clip(pl2.predict_proba(zt2.reshape(-1, 1))[:, 1], 0.0, 1.0)

        # M3: + Stage-2 Hard-Negative Cascade (regime-specific Val-gated)
        zv3, zt3, inf3 = fit_regime_cascade(
            zr2, zv2, zt2, Xtr2, y_tr, d_tr_g, fr_tr_g,
            Xva2, y_va_g, d_va_g, fr_va_g, Xte2, d_te_g, fr_te_g,
        )
        pl3 = LogisticRegression(C=10.0).fit(zv3.reshape(-1, 1), y_va_g)
        pv3 = np.zeros(len(va), dtype=np.float32); pt3 = np.zeros(len(te), dtype=np.float32)
        pv3[g_va] = np.clip(pl3.predict_proba(zv3.reshape(-1, 1))[:, 1], 0.0, 1.0)
        pt3[g_te] = np.clip(pl3.predict_proba(zt3.reshape(-1, 1))[:, 1], 0.0, 1.0)

        h_out: dict[str, Any] = {
            "baseline_prod": bm,
            "fp_v45_all": fp_v45_all,
            "fp_v45_fresh": fp_v45_fr,
            "fp_base_fresh": fp_base_fr,
            "models": {},
        }
        for nm, pv, pt in (
            ("M0_v45_Ref", pv0, pt0),
            ("M1_v5_ERA5SM_FwdT2T3_Pillar2", pv1, pt1),
            ("M2_v5_MultiSeed_Neural_Fresh13", pv2, pt2),
            ("M3_v5_Unified_Cascade", pv3, pt3),
        ):
            th = v45.opt_f1_th(yv_full, pv)
            ev_all = v45.eval_counts(yt_full, pt, th, test_days)
            ev_fr = v45.eval_counts(yt_full[fr_te_full], pt[fr_te_full], th, test_days)
            ev_dnb = v45.eval_counts(yt_full[dnb_te_full], pt[dnb_te_full], th, test_days)
            at_fp_v45_all = eval_at_fp(yt_full, pt, fp_v45_all)
            at_fp_v45_fr = eval_at_fp(yt_full[fr_te_full], pt[fr_te_full], fp_v45_fr)
            at_fp_base_fr = eval_at_fp(yt_full[fr_te_full], pt[fr_te_full], fp_base_fr)
            h_out["models"][nm] = {
                "all": ev_all, "fresh": ev_fr, "dnb": ev_dnb,
                "all_at_fp_v45": at_fp_v45_all,
                "fresh_at_fp_v45": at_fp_v45_fr,
                "fresh_at_fp_base": at_fp_base_fr,
            }
            print(
                f"  {nm:30s} | PR={ev_all['pr_auc']:.5f} (Δv45={ev_all['pr_auc']-got_v45:+.5f}) | "
                f"ROC={ev_all['roc_auc']:.5f} | F1={ev_all['f1']:.4f} | FreshPR={ev_fr['pr_auc']:.5f} | DNB={ev_dnb['pr_auc']:.5f} | "
                f"@FP_v45(ALL TP={at_fp_v45_all['tp']}, Fr TP={at_fp_v45_fr['tp']})"
            )

        # Monotonic 3-tier alerts on M3_v5_Unified_Cascade
        th_wa = v45.opt_f1_th(yv_full, pv3)
        th_wn = v45.find_tier_th(yv_full, pv3, val_days, min_prec=0.65, max_ad=18.0, floor_th=th_wa + 0.05)
        th_cr = v45.find_tier_th(yv_full, pv3, val_days, min_prec=0.80, max_ad=10.0, floor_th=th_wn + 0.05)
        h_out["tiers_m3"] = {"watch": th_wa, "warning": th_wn, "critical": th_cr}
        h_out["tier_eval_m3"] = {
            tname: {
                "all": v45.eval_counts(yt_full, pt3, tval, test_days),
                "fresh": v45.eval_counts(yt_full[fr_te_full], pt3[fr_te_full], tval, test_days),
            }
            for tname, tval in (("watch", th_wa), ("warning", th_wn), ("critical", th_cr))
        }
        h_out["meta"] = {
            "m2_init_weights": {"stgnn_v3": round(float(wi[0]), 4), "televit_lite": round(float(wi[1]), 4), "fresh13": round(float(wi[2]), 4)},
            "m1": {k: v for k, v in inf1.items() if k != "bundle"},
            "m2": {k: v for k, v in inf2.items() if k != "bundle"},
            "m3": {k: v for k, v in inf3.items() if k != "bundle"},
        }
        results["horizons"][h] = h_out
        saved_models[h] = {
            "m2_init_weights": [float(x) for x in wi],
            "m2": inf2["bundle"],
            "m2_platt": pl2,
            "m3": inf3["bundle"],
            "m3_platt": pl3,
            "tiers": h_out["tiers_m3"],
        }

    joblib.dump({"stage": "05_multimodal_fusion_v5_unified", "horizons": saved_models, "heat_map": art_v45["heat_map"], "eco_map": art_v45["eco_map"], "lin_m2_cols": lin_m2_cols}, MODEL_OUT, compress=3)
    METRICS_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate concise Vietnamese Markdown Report
    md = [
        "# BÁO CÁO STAGE 05 v5 UNIFIED — HƯỚNG 1 (`ERA5-Land SM + Fwd NWP t2/t3 + TeleViT-Lite + Fresh-13yr + Pillar 2 + Cascade`)",
        "",
        f"- **Kiểm chứng sạch:** Val (`2024 H2–2025 H1`) & Test (`2025-07-01..2026-11-13`, `{test_days}` ngày, `N = {len(te):,}`) **100% pure `previous-runs-api`**; ERA5-Land Soil Moisture **lag-1 causal (`issue_date = obs_date + 1`)**; `TeleViT_VN_Lite` & `Fresh-13yr` dùng **OOF nhân quả tuyệt đối**.",
        f"- **Độ phủ dữ liệu:** `Rich NWP t+1` Val `{cov['nwp_rich_t1_val_pct']}%` / Test `{cov['nwp_rich_t1_test_pct']}%` | `Base NWP t2/t3` Test `{cov['nwp_base_t2t3_test_pct']}%` | `ERA5-SM` Val `{cov['era5_sm_val_pct']}%` / Test `{cov['era5_sm_test_pct']}%` | Đặc trưng `M1={cov['n_feats_m1']}`, `M2={cov['n_feats_m2']}`.",
        "- **Ghi chú minh bạch:** Phần tải bổ sung biến giờ cao điểm `t+2/t+3` (`openmeteo_nwp_rich_t2_t3_2024_2026.parquet`) tạm bỏ qua do `previous-runs-api.open-meteo.com` bị `ReadTimeout` từ phía máy chủ; `v5` dùng đầy đủ biến tổng hợp `t2/t3` sẵn có (`100%` pure `previous-runs-api`).",
        "- Cách ly hoàn toàn tại `models/fusion_v5/` — không ghi đè production / `v2` / `v3` / `v4` / `v4.5` / `v4.6` / `v5_fresh`.",
        "",
    ]
    for h in ("24h", "48h", "72h"):
        hr = results["horizons"][h]
        bm = hr["baseline_prod"]
        r0 = hr["models"]["M0_v45_Ref"]
        md += [
            f"## Horizon `{h}`",
            "",
            "| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | **`Δ vs Base`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** | `Rec@P75` | `Rec@P80` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `Baseline gốc` | {bm['all']['roc_auc']:.5f} | **{bm['all']['pr_auc']:.5f}** | {bm['all']['pr_auc']-r0['all']['pr_auc']:+.5f} | +0.00000 | {bm['all']['f1']:.4f} | {bm['all']['ece']:.5f} | **{bm['fresh']['pr_auc']:.5f}** | — | {bm['all']['rec_p75']*100:.1f}% | {bm['all']['rec_p80']*100:.1f}% |",
        ]
        for nm in ("M0_v45_Ref", "M1_v5_ERA5SM_FwdT2T3_Pillar2", "M2_v5_MultiSeed_Neural_Fresh13", "M3_v5_Unified_Cascade"):
            d = hr["models"][nm]
            a, fr, dn = d["all"], d["fresh"], d["dnb"]
            rp75 = f"{a['rec_p75']*100:.1f}%" if a["rec_p75"] is not None else "—"
            rp80 = f"{a['rec_p80']*100:.1f}%" if a["rec_p80"] is not None else "—"
            md.append(
                f"| `{nm}` | {a['roc_auc']:.5f} | **{a['pr_auc']:.5f}** | **{a['pr_auc']-r0['all']['pr_auc']:+.5f}** | **{a['pr_auc']-bm['all']['pr_auc']:+.5f}** | "
                f"{a['f1']:.4f} | {a['ece']:.5f} | **{fr['pr_auc']:.5f}** | **{dn['pr_auc']:.5f}** | {rp75} | {rp80} |"
            )
        md += [
            "",
            f"### So sánh tại ĐÚNG `FP` cố định (`0` tăng báo giả!) — `{h}`",
            "",
            f"| Mô hình | `ALL TP @ FP={hr['fp_v45_all']:,}` | `Δ ALL TP` | `Fresh TP @ FP={hr['fp_v45_fresh']:,}` | `Δ Fresh TP` | `Fresh TP @ FP_Base={hr['fp_base_fresh']:,}` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        tp0_a = r0["all_at_fp_v45"]["tp"]
        tp0_f = r0["fresh_at_fp_v45"]["tp"]
        for nm in ("M0_v45_Ref", "M1_v5_ERA5SM_FwdT2T3_Pillar2", "M2_v5_MultiSeed_Neural_Fresh13", "M3_v5_Unified_Cascade"):
            d = hr["models"][nm]
            aa, ff, fb = d["all_at_fp_v45"], d["fresh_at_fp_v45"], d["fresh_at_fp_base"]
            md.append(f"| `{nm}` | **{aa['tp']:,}** ({aa['rec']}%) | **{aa['tp']-tp0_a:+d}** | **{ff['tp']:,}** ({ff['rec']}%) | **{ff['tp']-tp0_f:+d}** | **{fb['tp']:,}** ({fb['rec']}%) |")
        md += [
            "",
            f"- `M2` init weights: `{hr['meta']['m2_init_weights']}` | `M2` stacker coefs: `{hr['meta']['m2']['coefs']}` (`alpha={hr['meta']['m2']['alpha']}`)",
            f"- `M3` cascade weights: `Fresh={hr['meta']['m3']['fresh_weights']}` | `Cont={hr['meta']['m3']['cont_weights']}`",
            "",
            "### Top 15 đặc trưng quan trọng nhất (`M2_v5` LightGBM gain share)",
            "",
            "| # | Feature | Gain Share |",
            "|---:|---|---:|",
        ]
        for idx, item in enumerate(hr["meta"]["m2"]["top_features"][:15], 1):
            md.append(f"| {idx} | `{item['feature']}` | {item['importance']:.5f} |")
        md.append("")

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Stage 05 v5] ALL DONE in {time.time()-t0:.1f}s -> {MODEL_OUT}, {METRICS_OUT}, {REPORT_MD}")


if __name__ == "__main__":
    main()
