"""Step 2 (Stage 05 v5.5): Strict ablation adding REAL MODIS 8-day `NDMI/NBR/NMDI (SWIR)` + `LST`
(`MOD09A1`+`MYD09A1` + `MOD11A2`+`MYD11A2`, 2018-2026, strictly causal `avail_date = end_date + 1`)
AND testing zero-auth **PU-Cloud-Debiased negative weighting** (mitigating tropical cloud FN bias
while JAXA P-Tree Himawari-8/9 WLF requires manual account registration).

5-way ablation on exact Test `2025-07-01..2026-11-13` (501 days, N=230,460, forest-gated):
  - M0_v45_Ref: exact `models/fusion_v45/multimodal_fusion_v45.joblib` (0.47571 / 0.55412 / 0.59479)
  - M1_v5_Base: exact `M1_v5_ERA5SM_FwdT2T3_Pillar2` (165 feats, 1-seed)
  - M2_v55_Plus_MODIS_NDMI_LST: M1_v5 + MODIS canopy-moisture & LST features (1-seed)
  - M3_v55_PU_Cloud_Debias: M2_v55 + PU negative down-weighting on cloudy days
    (w_neg_cloud tuned strictly on Val from {0.50, 0.70, 0.85})
  - M4_v55_Final_3Seed: 3-seed bagged Multi-GBDT of Val winner (M2 vs M3) + Platt + 3-tier alerts.

Isolated under `models/fusion_v55/` — NEVER touches production / v2 / v3 / v4 / v4.5 / v4.6 / v5 / v5_fresh.

Outputs:
  - models/fusion_v55/multimodal_fusion_v55.joblib
  - models/fusion_v55/metrics_fusion_v55.json
  - reports/STAGE05_V55_MODIS_NDMI_LST_REPORT.md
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
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v45 = _load_mod("v45_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03e_train_multimodal_fusion_v45.py")
v5f = _load_mod("v5f_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03g_train_fresh_specialist_v5.py")
v5 = _load_mod("v5_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03h_train_multimodal_fusion_v5.py")

MODIS_PATH = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external" / "modis_ndmi_lst_8day_460grid_2022h2_2026.parquet"
MODIS_META = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external" / "modis_ndmi_lst_8day_meta.json"
OUT_DIR = PROJECT_ROOT / "models" / "fusion_v55"
MODEL_OUT = OUT_DIR / "multimodal_fusion_v55.joblib"
METRICS_OUT = OUT_DIR / "metrics_fusion_v55.json"
REPORT_MD = PROJECT_ROOT / "reports" / "STAGE05_V55_MODIS_NDMI_LST_REPORT.md"

MODIS_BASE_COLS = [
    "modis_ndmi", "modis_nbr", "modis_ndvi", "modis_nmdi",
    "modis_lst_day_c", "modis_lst_night_c", "modis_lst_day_aqua_c",
    "modis_lst_diurnal_c", "modis_tvdi_proxy",
    "modis_ndmi_age_days", "modis_lst_age_days",
    "modis_ndmi_delta_16d", "modis_ndmi_delta_32d",
    "modis_nbr_delta_16d", "modis_nmdi_delta_16d",
    "modis_lst_day_delta_16d", "modis_lst_day_delta_32d",
    "modis_ndmi_anom_z", "modis_nbr_anom_z", "modis_nmdi_anom_z",
    "modis_lst_day_anom_z", "modis_tvdi_anom_z",
]
MODIS_DERIVED_COLS = [
    "modis_ndmi_3x3", "modis_lst_day_c_3x3",
    "modis_ndmi_adv_vs_3x3", "modis_lst_adv_vs_3x3",
    "modis_dry_canopy_x_vpd_t1", "modis_lst_anom_x_et0_t1", "modis_dry_canopy_x_eco_wave",
]
MODIS_ALL_COLS = MODIS_BASE_COLS + MODIS_DERIVED_COLS


def sl(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps))


def fit_stacker(
    zb_tr: np.ndarray, zb_va: np.ndarray, zb_te: np.ndarray,
    X_tr: pd.DataFrame, y_tr: np.ndarray, w_base: np.ndarray, is_fr_tr: np.ndarray,
    X_va: pd.DataFrame, y_va: np.ndarray,
    X_te: pd.DataFrame,
    Xl_tr_raw: np.ndarray, Xl_va_raw: np.ndarray, Xl_te_raw: np.ndarray,
    fcols: list[str],
    seeds: tuple[int, ...] = (42,),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    w_fresh = w_base * np.where(is_fr_tr == 1.0, 2.0, 1.0).astype(np.float32)

    m_lgbs, m_lfrs, m_xgbs, m_cats = [], [], [], []
    dv_l = dt_l = dv_lf = dt_lf = dv_x = dt_x = dv_c = dt_c = 0.0

    dtr = lgb.Dataset(X_tr, label=y_tr, weight=w_base, init_score=zb_tr, free_raw_data=False)
    dva = lgb.Dataset(X_va, label=y_va, init_score=zb_va, reference=dtr, free_raw_data=False)
    dtr_fr = lgb.Dataset(X_tr, label=y_tr, weight=w_fresh, init_score=zb_tr, free_raw_data=False)
    dva_fr = lgb.Dataset(X_va, label=y_va, init_score=zb_va, reference=dtr_fr, free_raw_data=False)
    dx_tr = xgb.DMatrix(X_tr, label=y_tr, weight=w_base, base_margin=zb_tr)
    dx_va = xgb.DMatrix(X_va, label=y_va, base_margin=zb_va)
    dx_te = xgb.DMatrix(X_te, base_margin=zb_te)
    cp_tr = Pool(X_tr, label=y_tr, weight=w_base, baseline=zb_tr)
    cp_va = Pool(X_va, label=y_va, baseline=zb_va)
    cp_te = Pool(X_te, baseline=zb_te)

    for sd in seeds:
        ml = lgb.train(
            {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 23, "max_depth": 5,
             "min_child_samples": 220, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
             "lambda_l1": 4.0, "lambda_l2": 18.0, "seed": sd, "num_threads": -1, "verbose": -1},
            dtr, num_boost_round=900, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        m_lgbs.append(ml)
        dv_l = dv_l + ml.predict(X_va, raw_score=True) / len(seeds)
        dt_l = dt_l + ml.predict(X_te, raw_score=True) / len(seeds)

        mlf = lgb.train(
            {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4,
             "min_child_samples": 240, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
             "lambda_l1": 5.0, "lambda_l2": 20.0, "seed": sd + 65, "num_threads": -1, "verbose": -1},
            dtr_fr, num_boost_round=800, valid_sets=[dva_fr], callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        m_lfrs.append(mlf)
        dv_lf = dv_lf + mlf.predict(X_va, raw_score=True) / len(seeds)
        dt_lf = dt_lf + mlf.predict(X_te, raw_score=True) / len(seeds)

        mx = xgb.train(
            {"objective": "binary:logistic", "eval_metric": "logloss", "learning_rate": 0.02, "max_depth": 4,
             "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.55,
             "reg_alpha": 4.0, "reg_lambda": 20.0, "tree_method": "hist", "seed": sd, "nthread": -1},
            dx_tr, num_boost_round=900, evals=[(dx_va, "va")], early_stopping_rounds=50, verbose_eval=False,
        )
        m_xgbs.append(mx)
        dv_x = dv_x + (mx.predict(dx_va, output_margin=True) - zb_va) / len(seeds)
        dt_x = dt_x + (mx.predict(dx_te, output_margin=True) - zb_te) / len(seeds)

        mc = CatBoostClassifier(
            iterations=900, learning_rate=0.03, depth=5, l2_leaf_reg=16.0,
            loss_function="Logloss", eval_metric="Logloss", random_seed=sd, verbose=0, thread_count=-1,
        )
        mc.fit(cp_tr, eval_set=cp_va, early_stopping_rounds=50, verbose=False)
        m_cats.append(mc)
        dv_c = dv_c + (mc.predict(cp_va, prediction_type="RawFormulaVal") - zb_va) / len(seeds)
        dt_c = dt_c + (mc.predict(cp_te, prediction_type="RawFormulaVal") - zb_te) / len(seeds)

    sc = StandardScaler()
    Xl_tr = sc.fit_transform(Xl_tr_raw)
    Xl_va = sc.transform(Xl_va_raw)
    Xl_te = sc.transform(Xl_te_raw)
    m_lr = LogisticRegression(C=0.5, max_iter=300, random_state=42).fit(Xl_tr, y_tr, sample_weight=w_base)
    dv_r = sl(m_lr.predict_proba(Xl_va)[:, 1]) - zb_va
    dt_r = sl(m_lr.predict_proba(Xl_te)[:, 1]) - zb_te

    Dv = np.column_stack([dv_l, dv_lf, dv_x, dv_c, dv_r])
    Dt = np.column_stack([dt_l, dt_lf, dt_x, dt_c, dt_r])
    names = ["lgb", "lgb_fresh", "xgb", "cat", "lr"]
    co = minimize(
        lambda c: -float(np.mean(y_va * np.log(np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)) + (1 - y_va) * np.log(1 - np.clip(expit(zb_va + Dv @ c), 1e-6, 1 - 1e-6)))),
        np.array([0.25, 0.20, 0.25, 0.20, 0.10]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * 5,
    ).x

    base_ll = float(log_loss(y_va, np.clip(expit(zb_va), 1e-6, 1 - 1e-6)))
    best_a, best_pr = 1.0, float(average_precision_score(y_va, expit(zb_va + Dv @ co)))
    for a in np.linspace(0.6, 1.3, 15):
        ptry = np.clip(expit(zb_va + a * (Dv @ co)), 1e-6, 1 - 1e-6)
        pr = float(average_precision_score(y_va, ptry))
        if float(log_loss(y_va, ptry)) <= base_ll + 0.005 and pr > best_pr:
            best_pr, best_a = pr, float(a)

    zv = zb_va + best_a * (Dv @ co)
    zt = zb_te + best_a * (Dt @ co)
    imp = np.mean([m.feature_importance(importance_type="gain") for m in m_lgbs], axis=0)
    imp = imp / (imp.sum() + 1e-12)
    top_f = [{"feature": c, "importance": round(float(v), 5)} for c, v in sorted(zip(fcols, imp), key=lambda x: x[1], reverse=True)[:18]]
    return zv, zt, {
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


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Stage 05 v5.5] Loading base + ERA5-SM + MODIS 8-day NDMI/LST ...", flush=True)

    art_v45 = joblib.load(v5.V45_MODEL_PATH)
    m_v45 = json.loads(v5.V45_METRICS_PATH.read_text(encoding="utf-8"))
    modis_meta = json.loads(MODIS_META.read_text(encoding="utf-8"))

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
    era5_sm = pd.read_parquet(v5.ERA5_SM_PATH); era5_sm["issue_date"] = era5_sm["issue_date"].astype(str); era5_sm["grid_id"] = era5_sm["grid_id"].astype(str)
    tv_oof = pd.read_parquet(v5.TV_LITE_OOF_PATH); tv_oof["issue_date"] = tv_oof["issue_date"].astype(str); tv_oof["grid_id"] = tv_oof["grid_id"].astype(str)
    f13_oof = pd.read_parquet(v5.FRESH13_OOF_PATH); f13_oof["issue_date"] = f13_oof["issue_date"].astype(str); f13_oof["grid_id"] = f13_oof["grid_id"].astype(str)

    modis = pd.read_parquet(MODIS_PATH)
    modis["issue_date"] = modis["issue_date"].astype(str)
    modis["grid_id"] = modis["grid_id"].astype(str)

    grids = sorted(base["grid_id"].unique().tolist())
    adj = v45.build_adj_3x3(grids)
    df = v45.prepare_dataset(base, nwp_b, nwp_r, nwp_h, art_v45["heat_map"], art_v45["eco_map"], adj, len(grids))
    df = v5.add_v5_features(df, era5_sm, tv_oof, f13_oof, adj, grids)

    # Merge MODIS 8-day NDMI/NBR/NMDI + LST
    df = df.merge(modis[["issue_date", "grid_id"] + MODIS_BASE_COLS], on=["issue_date", "grid_id"], how="left")
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    null_m = int(df[MODIS_BASE_COLS].isna().sum().sum())
    assert null_m == 0, f"Nulls found after MODIS merge: {null_m}"

    v45.add_spatial_3x3_means(df, ["modis_ndmi", "modis_lst_day_c"], adj, len(grids))
    df["modis_ndmi_adv_vs_3x3"] = (df["modis_ndmi_3x3"] - df["modis_ndmi"]).astype(np.float32)
    df["modis_lst_adv_vs_3x3"] = (df["modis_lst_day_c"] - df["modis_lst_day_c_3x3"]).astype(np.float32)
    log_eco = np.log1p(np.maximum(df["eco_fire_1d"].to_numpy(dtype=np.float32), 0.0))
    df["modis_dry_canopy_x_vpd_t1"] = ((-df["modis_ndmi_anom_z"].to_numpy(dtype=np.float32)) * df["nwp_aft_vpd_max_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["modis_lst_anom_x_et0_t1"] = (df["modis_lst_day_anom_z"].to_numpy(dtype=np.float32) * df["nwp_et0_sum_t1"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["modis_dry_canopy_x_eco_wave"] = ((-df["modis_ndmi_anom_z"].to_numpy(dtype=np.float32)) * log_eco).astype(np.float32)
    for c in MODIS_ALL_COLS:
        df[c] = np.nan_to_num(df[c].to_numpy(dtype=np.float32), nan=0.0).astype(np.float32)

    tr = df[df["issue_date"] <= "2024-06-30"].reset_index(drop=True)
    va = df[(df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")].reset_index(drop=True)
    te = df[df["issue_date"] >= "2025-07-01"].reset_index(drop=True)
    val_days, test_days = int(va["issue_date"].nunique()), int(te["issue_date"].nunique())

    g_tr = (tr["forest_prob"].to_numpy() >= 0.15) & tr["is_forest_eligible"].to_numpy(dtype=bool)
    g_va = (va["forest_prob"].to_numpy() >= 0.15) & va["is_forest_eligible"].to_numpy(dtype=bool)
    g_te = (te["forest_prob"].to_numpy() >= 0.15) & te["is_forest_eligible"].to_numpy(dtype=bool)
    fr_tr_g = tr.loc[g_tr, "is_fresh_regime"].to_numpy(dtype=np.float32)
    fr_te_full = te["is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
    dnb_te_full = (te["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()

    cloudy_tr_g = (
        (tr.loc[g_tr, "nwp_aft_cloud_mean_t1"].to_numpy(dtype=np.float32) >= 75.0)
        | (tr.loc[g_tr, "cloud_obscured"].to_numpy(dtype=np.float32) == 1.0)
    )

    f_m1 = v45.BASE_B_COLS + v45.HUMAN_COLS + v45.NWP_BASE_COLS + v45.NWP_RICH_COLS + v5.NWP_T2T3_FWD_COLS + v5.ERA5_SM_COLS + v5f.PILLAR2_COLS
    f_m2 = f_m1 + MODIS_ALL_COLS
    print(f"[Stage 05 v5.5] Features: M1={len(f_m1)}, M2(+MODIS)={len(f_m2)} | Cloudy train rows={int(cloudy_tr_g.sum()):,}/{int(g_tr.sum()):,} ({cloudy_tr_g.mean()*100:.1f}%)", flush=True)

    results: dict[str, Any] = {
        "modis_coverage_before_doy_fallback_pct": modis_meta.get("coverage_before_doy_fallback_pct", {}),
        "n_feats_m1": len(f_m1), "n_feats_m2": len(f_m2),
        "test_days": test_days, "test_rows": int(len(te)), "horizons": {},
    }
    saved_models: dict[str, Any] = {}

    for h in ("24h", "48h", "72h"):
        print(f"\n==================== STAGE 05 v5.5 | HORIZON {h} ====================", flush=True)
        tcol = f"gt_forecast_risk_{h}"
        y_tr = tr.loc[g_tr, tcol].to_numpy(dtype=np.int32)
        y_va_g = va.loc[g_va, tcol].to_numpy(dtype=np.int32)
        yv_full = va[tcol].to_numpy(dtype=np.int32)
        yt_full = te[tcol].to_numpy(dtype=np.int32)

        zb_tr = sl(tr.loc[g_tr, f"weather_risk_{h}"].to_numpy())
        zb_va = sl(va.loc[g_va, f"weather_risk_{h}"].to_numpy())
        zb_te = sl(te.loc[g_te, f"weather_risk_{h}"].to_numpy())
        L_tr = tr.loc[g_tr, v45.LIN_COLS].astype(np.float32).to_numpy()
        L_va = va.loc[g_va, v45.LIN_COLS].astype(np.float32).to_numpy()
        L_te = te.loc[g_te, v45.LIN_COLS].astype(np.float32).to_numpy()
        w_one = np.ones(len(y_tr), dtype=np.float32)

        # M0: Exact v4.5 Ref
        pv0 = v5.predict_v45_ref(art_v45, h, va, g_va)
        pt0 = v5.predict_v45_ref(art_v45, h, te, g_te)
        expected_v45 = float(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["all"]["pr_auc"])
        got_v45 = float(average_precision_score(yt_full, pt0))
        assert abs(got_v45 - expected_v45) < 2e-5, f"M0 mismatch {h}: {got_v45:.5f} vs {expected_v45:.5f}"

        bm = m_v45["horizons"][h]["Baseline_prod"]
        fp_v45_all = int(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["all"]["fp"])
        fp_v45_fr = int(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["fresh"]["fp"])
        fp_base_fr = int(bm["fresh"]["fp"])

        def _cal_full(zv, zt):
            pl = LogisticRegression(C=10.0).fit(zv.reshape(-1, 1), y_va_g)
            pv = np.zeros(len(va), dtype=np.float32); pt = np.zeros(len(te), dtype=np.float32)
            pv[g_va] = np.clip(pl.predict_proba(zv.reshape(-1, 1))[:, 1], 0.0, 1.0)
            pt[g_te] = np.clip(pl.predict_proba(zt.reshape(-1, 1))[:, 1], 0.0, 1.0)
            return pv, pt, pl

        # M1: Exact M1_v5_Base (165 feats, 1-seed)
        Xtr1, Xva1, Xte1 = tr.loc[g_tr, f_m1].astype(np.float32), va.loc[g_va, f_m1].astype(np.float32), te.loc[g_te, f_m1].astype(np.float32)
        zv1, zt1, inf1 = fit_stacker(zb_tr, zb_va, zb_te, Xtr1, y_tr, w_one, fr_tr_g, Xva1, y_va_g, Xte1, L_tr, L_va, L_te, f_m1, seeds=(42,))
        pv1, pt1, pl1 = _cal_full(zv1, zt1)

        # M2: M1 + MODIS 8-day NDMI/NBR/NMDI + LST (1-seed)
        Xtr2, Xva2, Xte2 = tr.loc[g_tr, f_m2].astype(np.float32), va.loc[g_va, f_m2].astype(np.float32), te.loc[g_te, f_m2].astype(np.float32)
        zv2, zt2, inf2 = fit_stacker(zb_tr, zb_va, zb_te, Xtr2, y_tr, w_one, fr_tr_g, Xva2, y_va_g, Xte2, L_tr, L_va, L_te, f_m2, seeds=(42,))
        pv2, pt2, pl2 = _cal_full(zv2, zt2)

        # M3: PU-Cloud-Debiased negative weighting (fast LightGBM screening on Val across {0.50, 0.70, 0.85}, then full stacker!)
        best_wc, best_wpr = 1.0, -1.0
        for wc in (0.50, 0.70, 0.85):
            w_try = np.where((y_tr == 0) & cloudy_tr_g, wc, 1.0).astype(np.float32)
            dtr_s = lgb.Dataset(Xtr2, label=y_tr, weight=w_try, init_score=zb_tr)
            dva_s = lgb.Dataset(Xva2, label=y_va_g, init_score=zb_va, reference=dtr_s)
            ms = lgb.train(
                {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.025, "num_leaves": 23, "max_depth": 5,
                 "min_child_samples": 220, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
                 "lambda_l1": 4.0, "lambda_l2": 18.0, "seed": 42, "num_threads": -1, "verbose": -1},
                dtr_s, num_boost_round=600, valid_sets=[dva_s], callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            pr_s = float(average_precision_score(y_va_g, expit(zb_va + ms.predict(Xva2, raw_score=True))))
            if pr_s > best_wpr:
                best_wpr, best_wc = pr_s, wc
        w_pu = np.where((y_tr == 0) & cloudy_tr_g, best_wc, 1.0).astype(np.float32)
        print(f"  [M3 PU-Cloud] Val-chosen w_neg_cloud={best_wc}", flush=True)
        zv3, zt3, inf3 = fit_stacker(zb_tr, zb_va, zb_te, Xtr2, y_tr, w_pu, fr_tr_g, Xva2, y_va_g, Xte2, L_tr, L_va, L_te, f_m2, seeds=(42,))
        pv3, pt3, pl3 = _cal_full(zv3, zt3)

        # M4: 3-seed bagged Multi-GBDT of Val winner (M2 vs M3)!
        ap_v2 = float(average_precision_score(yv_full, pv2))
        ap_v3 = float(average_precision_score(yv_full, pv3))
        if ap_v3 > ap_v2 + 1e-5:
            win_name, win_w = f"M3_PU_Cloud(w={best_wc})", w_pu
        else:
            win_name, win_w = "M2_MODIS_Clean", w_one
        print(f"  [M4 3-Seed] Val winner: {win_name} (val_ap M2={ap_v2:.5f} vs M3={ap_v3:.5f})", flush=True)
        zv4, zt4, inf4 = fit_stacker(zb_tr, zb_va, zb_te, Xtr2, y_tr, win_w, fr_tr_g, Xva2, y_va_g, Xte2, L_tr, L_va, L_te, f_m2, seeds=(42, 1024, 2025))
        pv4, pt4, pl4 = _cal_full(zv4, zt4)

        h_out: dict[str, Any] = {
            "baseline_prod": bm, "fp_v45_all": fp_v45_all, "fp_v45_fresh": fp_v45_fr, "fp_base_fresh": fp_base_fr,
            "m3_w_neg_cloud": best_wc, "m4_val_winner": win_name, "models": {},
        }
        pr1_ref = float(average_precision_score(yt_full, pt1))
        for nm, pv, pt in (
            ("M0_v45_Ref", pv0, pt0),
            ("M1_v5_Base", pv1, pt1),
            ("M2_v55_Plus_MODIS_NDMI_LST", pv2, pt2),
            ("M3_v55_PU_Cloud_Debias", pv3, pt3),
            ("M4_v55_Final_3Seed", pv4, pt4),
        ):
            th = v45.opt_f1_th(yv_full, pv)
            ev_all = v45.eval_counts(yt_full, pt, th, test_days)
            ev_fr = v45.eval_counts(yt_full[fr_te_full], pt[fr_te_full], th, test_days)
            ev_dnb = v45.eval_counts(yt_full[dnb_te_full], pt[dnb_te_full], th, test_days)
            at_a = v5f.eval_at_fixed_fp(yt_full, pt, fp_v45_all)
            at_f = v5f.eval_at_fixed_fp(yt_full[fr_te_full], pt[fr_te_full], fp_v45_fr)
            at_b = v5f.eval_at_fixed_fp(yt_full[fr_te_full], pt[fr_te_full], fp_base_fr)
            h_out["models"][nm] = {
                "all": ev_all, "fresh": ev_fr, "dnb": ev_dnb,
                "all_at_fp_v45": at_a, "fresh_at_fp_v45": at_f, "fresh_at_fp_base": at_b,
            }
            print(
                f"  {nm:28s} | PR={ev_all['pr_auc']:.5f} (Δv45={ev_all['pr_auc']-got_v45:+.5f}, Δv5={ev_all['pr_auc']-pr1_ref:+.5f}) | "
                f"ROC={ev_all['roc_auc']:.5f} | F1={ev_all['f1']:.4f} | FreshPR={ev_fr['pr_auc']:.5f} | DNB={ev_dnb['pr_auc']:.5f} | "
                f"@FP_v45(ALL TP={at_a['tp']}, Fr TP={at_f['tp']})",
                flush=True,
            )

        th_wa = v45.opt_f1_th(yv_full, pv4)
        th_wn = v45.find_tier_th(yv_full, pv4, val_days, min_prec=0.65, max_ad=18.0, floor_th=th_wa + 0.05)
        th_cr = v45.find_tier_th(yv_full, pv4, val_days, min_prec=0.80, max_ad=10.0, floor_th=th_wn + 0.05)
        h_out["tiers_m4"] = {"watch": th_wa, "warning": th_wn, "critical": th_cr}
        h_out["meta"] = {
            "m1": {k: v for k, v in inf1.items() if k != "bundle"},
            "m2": {k: v for k, v in inf2.items() if k != "bundle"},
            "m3": {k: v for k, v in inf3.items() if k != "bundle"},
            "m4": {k: v for k, v in inf4.items() if k != "bundle"},
        }
        results["horizons"][h] = h_out
        saved_models[h] = {"m4": inf4["bundle"], "m4_platt": pl4, "tiers": h_out["tiers_m4"], "m4_val_winner": win_name}

    joblib.dump({"stage": "05_multimodal_fusion_v55_modis_ndmi_lst", "horizons": saved_models, "heat_map": art_v45["heat_map"], "eco_map": art_v45["eco_map"]}, MODEL_OUT, compress=3)
    METRICS_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# BÁO CÁO STAGE 05 v5.5 — `MODIS 8-day NDMI (SWIR) + NBR + NMDI + LST` & `PU-Cloud Debiasing`",
        "",
        f"- **Nguồn mới:** Planetary Computer STAC `modis-09A1-061` + `modis-11A2-061` (`Terra+Aqua`, `2018–2026`, `5` tile phủ toàn Việt Nam, **strictly causal `avail_date = end_date + 1`**, DOY clim/std fit `2018–2023`).",
        f"- **Độ phủ quang mây thực trước DOY fallback (`<=32d` causal ffill):** `{results['modis_coverage_before_doy_fallback_pct']}`",
        f"- **Đặc trưng:** `M1_v5 = {len(f_m1)}` | `M2_v55 (+MODIS) = {len(f_m2)}` (`+{len(MODIS_ALL_COLS)}` biến `NDMI/NBR/NMDI/LST`).",
        f"- **Test độc lập:** `2025-07-01..2026-11-13` (`{test_days}` ngày, `N = {len(te):,}`). Cách ly hoàn toàn tại `models/fusion_v55/`.",
        "",
    ]
    for h in ("24h", "48h", "72h"):
        hr = results["horizons"][h]
        bm = hr["baseline_prod"]
        r0 = hr["models"]["M0_v45_Ref"]
        r1 = hr["models"]["M1_v5_Base"]
        md += [
            f"## Horizon `{h}`",
            "",
            "| Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v5`** | **`Δ vs v4.5`** | **`Δ vs Base`** | `F1` | `ECE` | **`Fresh PR`** | **`ĐNB PR`** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `Baseline gốc` | {bm['all']['roc_auc']:.5f} | **{bm['all']['pr_auc']:.5f}** | {bm['all']['pr_auc']-r1['all']['pr_auc']:+.5f} | {bm['all']['pr_auc']-r0['all']['pr_auc']:+.5f} | +0.00000 | {bm['all']['f1']:.4f} | {bm['all']['ece']:.5f} | **{bm['fresh']['pr_auc']:.5f}** | — |",
        ]
        for nm in ("M0_v45_Ref", "M1_v5_Base", "M2_v55_Plus_MODIS_NDMI_LST", "M3_v55_PU_Cloud_Debias", "M4_v55_Final_3Seed"):
            d = hr["models"][nm]
            a, fr, dn = d["all"], d["fresh"], d["dnb"]
            md.append(
                f"| `{nm}` | {a['roc_auc']:.5f} | **{a['pr_auc']:.5f}** | **{a['pr_auc']-r1['all']['pr_auc']:+.5f}** | **{a['pr_auc']-r0['all']['pr_auc']:+.5f}** | **{a['pr_auc']-bm['all']['pr_auc']:+.5f}** | "
                f"{a['f1']:.4f} | {a['ece']:.5f} | **{fr['pr_auc']:.5f}** | **{dn['pr_auc']:.5f}** |"
            )
        md += [
            "",
            f"### So sánh tại ĐÚNG `FP` cố định (`0` tăng báo giả!) — `{h}`",
            "",
            f"| Mô hình | `ALL TP @ FP={hr['fp_v45_all']:,}` | `Δ vs v4.5` | `Fresh TP @ FP={hr['fp_v45_fresh']:,}` | `Δ vs v4.5` |",
            "|---|---:|---:|---:|---:|",
        ]
        tp0a, tp0f = r0["all_at_fp_v45"]["tp"], r0["fresh_at_fp_v45"]["tp"]
        for nm in ("M0_v45_Ref", "M1_v5_Base", "M2_v55_Plus_MODIS_NDMI_LST", "M3_v55_PU_Cloud_Debias", "M4_v55_Final_3Seed"):
            d = hr["models"][nm]
            aa, ff = d["all_at_fp_v45"], d["fresh_at_fp_v45"]
            md.append(f"| `{nm}` | **{aa['tp']:,}** ({aa['rec']}%) | **{aa['tp']-tp0a:+d}** | **{ff['tp']:,}** ({ff['rec']}%) | **{ff['tp']-tp0f:+d}** |")
        md += [
            "",
            f"- `M3` `w_neg_cloud={hr['m3_w_neg_cloud']}` | `M4` Val winner: **`{hr['m4_val_winner']}`** | `M4` coefs: `{hr['meta']['m4']['coefs']}` (`alpha={hr['meta']['m4']['alpha']}`)",
            "",
            "### Top 18 đặc trưng quan trọng nhất (`M4_v55` LightGBM gain share)",
            "",
            "| # | Feature | Gain Share |",
            "|---:|---|---:|",
        ]
        for idx, it in enumerate(hr["meta"]["m4"]["top_features"][:18], 1):
            md.append(f"| {idx} | `{it['feature']}` | {it['importance']:.5f} |")
        md.append("")

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Stage 05 v5.5] ALL DONE in {time.time()-t0:.1f}s -> {MODEL_OUT}, {METRICS_OUT}, {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
