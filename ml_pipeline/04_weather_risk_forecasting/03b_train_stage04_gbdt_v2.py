"""Step 3b (Stage 04 v2 — CPU Local): Exact Baseline Extraction & Full-Data GBDT v2 Training.

Does NOT overwrite any production artifacts in `models/weather_risk/`.
Saves all new artifacts to `models/weather_risk_v2/`:
  - baseline_preds.npz (exact Val 2023-2024 & Test 2025-2026 predictions from prod model)
  - gbdt_v2_preds_{h}.npz (val/test predictions for LGBM, XGB, CatBoost, LGBM-Ignition)
  - gbdt_v2_{h}.joblib (trained bundles + feature importances + metadata)

Run on Windows PowerShell:
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/03b_train_stage04_gbdt_v2.py --horizons 24h
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/03b_train_stage04_gbdt_v2.py --horizons 48h 72h
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEATHER_PROC_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed"
PROD_FEATURES_PATH = WEATHER_PROC_DIR / "weather_forecast_grid_features.parquet"
V2_FEATURES_PATH = WEATHER_PROC_DIR / "weather_forecast_grid_features_v2.parquet"

PROD_MODEL_PATH = PROJECT_ROOT / "models" / "weather_risk" / "weather_forecaster_prod.joblib"
PROD_METRICS_PATH = PROJECT_ROOT / "models" / "weather_risk" / "metrics_weather_prod.json"

OUT_DIR = PROJECT_ROOT / "models" / "weather_risk_v2"
BASELINE_NPZ = OUT_DIR / "baseline_preds.npz"

HORIZON_TARGET = {
    "24h": "target_fire_24h",
    "48h": "target_fire_48h",
    "72h": "target_fire_72h",
}

NON_FEATURE_COLS = {
    "grid_id",
    "issue_date",
    "year",
    "ecoregion",
    "target_fire_24h",
    "target_fire_48h",
    "target_fire_72h",
}


def extract_baseline_predictions(force: bool = False) -> dict[str, Any]:
    """Run frozen production model on exact Val (2023-2024) & Test (2025-2026) sorted by [issue_date, grid_id]."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if BASELINE_NPZ.exists() and not force:
        print(f"[Baseline] Reusing existing {BASELINE_NPZ}")
        data = np.load(BASELINE_NPZ, allow_pickle=True)
        for h in ("24h", "48h", "72h"):
            yt = data[f"y_test_{h}"]
            pt = data[f"test_{h}"]
            print(
                f"  [Baseline {h} Test] ROC-AUC={roc_auc_score(yt, pt):.5f} | "
                f"PR-AUC={average_precision_score(yt, pt):.5f} | Brier={brier_score_loss(yt, pt):.5f}"
            )
        return {"reused": True}

    print("[Baseline] Loading production model & v1 features (year >= 2023)...")
    bundle = joblib.load(PROD_MODEL_PATH)
    df = pd.read_parquet(PROD_FEATURES_PATH, filters=[("year", ">=", 2023)])
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    df["ecoregion_id"] = (
        df["ecoregion"].astype(str).map(bundle["ecoregion_map"]).fillna(-1).astype(np.float32)
    )
    feat_cols = list(bundle["feature_cols"])
    val_mask = (df["year"] >= 2023) & (df["year"] <= 2024)
    test_mask = df["year"] >= 2025

    X_val = df.loc[val_mask, feat_cols].astype(np.float32)
    X_test = df.loc[test_mask, feat_cols].astype(np.float32)

    payload: dict[str, Any] = {
        "val_year": df.loc[val_mask, "year"].to_numpy(dtype=np.int16),
        "test_year": df.loc[test_mask, "year"].to_numpy(dtype=np.int16),
        "val_ecoregion": df.loc[val_mask, "ecoregion"].astype(str).to_numpy(),
        "test_ecoregion": df.loc[test_mask, "ecoregion"].astype(str).to_numpy(),
        "val_fire_self_1d": df.loc[val_mask, "fire_self_1d"].to_numpy(dtype=np.float32),
        "val_fire_self_3d": df.loc[val_mask, "fire_self_3d"].to_numpy(dtype=np.float32),
        "test_fire_self_1d": df.loc[test_mask, "fire_self_1d"].to_numpy(dtype=np.float32),
        "test_fire_self_3d": df.loc[test_mask, "fire_self_3d"].to_numpy(dtype=np.float32),
        "val_issue_date": df.loc[val_mask, "issue_date"].to_numpy(),
        "val_grid_id": df.loc[val_mask, "grid_id"].to_numpy(),
        "test_issue_date": df.loc[test_mask, "issue_date"].to_numpy(),
        "test_grid_id": df.loc[test_mask, "grid_id"].to_numpy(),
    }

    prod_metrics = json.loads(PROD_METRICS_PATH.read_text(encoding="utf-8"))
    for h_name, t_col in HORIZON_TARGET.items():
        hb = bundle["horizons"][h_name]
        ew = hb["ensemble_weights"]
        p_va_raw = (
            float(ew["lgbm"]) * hb["lgbm_model"].predict_proba(X_val)[:, 1]
            + float(ew["xgb"]) * hb["xgb_model"].predict_proba(X_val)[:, 1]
            + float(ew["catboost"]) * hb["cat_model"].predict_proba(X_val)[:, 1]
        )
        p_te_raw = (
            float(ew["lgbm"]) * hb["lgbm_model"].predict_proba(X_test)[:, 1]
            + float(ew["xgb"]) * hb["xgb_model"].predict_proba(X_test)[:, 1]
            + float(ew["catboost"]) * hb["cat_model"].predict_proba(X_test)[:, 1]
        )
        p_va = np.clip(hb["calibrator"].predict(p_va_raw), 0.0, 1.0).astype(np.float32)
        p_te = np.clip(hb["calibrator"].predict(p_te_raw), 0.0, 1.0).astype(np.float32)
        y_va = df.loc[val_mask, t_col].to_numpy(dtype=np.int8)
        y_te = df.loc[test_mask, t_col].to_numpy(dtype=np.int8)

        payload[f"val_{h_name}"] = p_va
        payload[f"test_{h_name}"] = p_te
        payload[f"y_val_{h_name}"] = y_va
        payload[f"y_test_{h_name}"] = y_te

        roc_te = roc_auc_score(y_te, p_te)
        pr_te = average_precision_score(y_te, p_te)
        brier_te = brier_score_loss(y_te, p_te)
        ref = prod_metrics["horizons"][h_name]["test_calibrated"]
        print(
            f"  [Baseline {h_name} Test] ROC={roc_te:.5f} (ref {ref['roc_auc']:.5f}) | "
            f"PR-AUC={pr_te:.5f} (ref {ref['pr_auc']:.5f}) | Brier={brier_te:.5f} (ref {ref['brier']:.5f})"
        )
        assert abs(roc_te - float(ref["roc_auc"])) < 1e-3, f"Baseline {h_name} ROC mismatch!"
        assert abs(pr_te - float(ref["pr_auc"])) < 1e-3, f"Baseline {h_name} PR-AUC mismatch!"

    np.savez_compressed(BASELINE_NPZ, **payload)
    print(f"[Baseline] Saved verified baseline predictions -> {BASELINE_NPZ}")
    del df, X_val, X_test, bundle
    gc.collect()
    return {"reused": False}


def _norm_imp(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a / (a.sum() + 1e-12)


def train_horizon(
    h_name: str,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    cloud_train: np.ndarray,
    fresh_train_mask: np.ndarray,
    feature_cols: list[str],
    eco_map: dict[str, int],
    n_jobs: int = 12,
    skip_catboost: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n================ TRAINING STAGE 04 v2 HORIZON: {h_name} ================", flush=True)
    print(
        f"  Full Train={len(X_train):,} (pos={y_train.mean():.4f}) | "
        f"Val={len(X_val):,} (pos={y_val.mean():.4f}) | "
        f"Test={len(X_test):,} (pos={y_test.mean():.4f}) | features={len(feature_cols)}",
        flush=True,
    )
    sw_tr = np.where((y_train == 0) & (cloud_train == 1), 0.75, 1.0).astype(np.float32)

    # 1. LightGBM v2 (Full data, categorical ecoregion_id)
    ts = time.time()
    lgbm_model = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=95,
        max_bin=255,
        min_child_samples=100,
        colsample_bytree=0.70,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=2.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=n_jobs,
        verbose=-1,
    )
    lgbm_model.fit(
        X_train,
        y_train,
        sample_weight=sw_tr,
        eval_set=[(X_val, y_val)],
        categorical_feature=["ecoregion_id"],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    val_lgb = lgbm_model.predict_proba(X_val)[:, 1].astype(np.float32)
    test_lgb = lgbm_model.predict_proba(X_test)[:, 1].astype(np.float32)
    print(
        f"  [LGBM v2 {h_name}] best_iter={lgbm_model.best_iteration_} ({time.time()-ts:.1f}s) | "
        f"Val PR-AUC={average_precision_score(y_val, val_lgb):.5f} | "
        f"Test ROC={roc_auc_score(y_test, test_lgb):.5f} PR-AUC={average_precision_score(y_test, test_lgb):.5f} "
        f"Brier={brier_score_loss(y_test, test_lgb):.5f}",
        flush=True,
    )

    # 2. XGBoost v2 (Full data, lossguide)
    ts = time.time()
    xgb_model = xgb.XGBClassifier(
        tree_method="hist",
        grow_policy="lossguide",
        max_leaves=63,
        max_depth=0,
        max_bin=256,
        n_estimators=1500,
        learning_rate=0.03,
        min_child_weight=30,
        colsample_bytree=0.70,
        subsample=0.80,
        reg_alpha=2.0,
        reg_lambda=5.0,
        eval_metric="logloss",
        early_stopping_rounds=60,
        random_state=42,
        n_jobs=n_jobs,
    )
    xgb_model.fit(
        X_train,
        y_train,
        sample_weight=sw_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    val_xgb = xgb_model.predict_proba(X_val)[:, 1].astype(np.float32)
    test_xgb = xgb_model.predict_proba(X_test)[:, 1].astype(np.float32)
    print(
        f"  [XGB  v2 {h_name}] best_iter={xgb_model.best_iteration} ({time.time()-ts:.1f}s) | "
        f"Val PR-AUC={average_precision_score(y_val, val_xgb):.5f} | "
        f"Test ROC={roc_auc_score(y_test, test_xgb):.5f} PR-AUC={average_precision_score(y_test, test_xgb):.5f} "
        f"Brier={brier_score_loss(y_test, test_xgb):.5f}",
        flush=True,
    )

    # 3. CatBoost v2 (Full data, 100% Train)
    cat_model = None
    val_cat = np.zeros_like(val_lgb)
    test_cat = np.zeros_like(test_lgb)
    if not skip_catboost:
        ts = time.time()
        cat_model = CatBoostClassifier(
            iterations=1200,
            learning_rate=0.05,
            depth=7,
            border_count=128,
            l2_leaf_reg=6.0,
            eval_metric="Logloss",
            random_seed=42,
            thread_count=n_jobs,
            verbose=False,
        )
        cat_model.fit(
            X_train,
            y_train,
            sample_weight=sw_tr,
            eval_set=(X_val, y_val),
            early_stopping_rounds=60,
            verbose=False,
        )
        val_cat = cat_model.predict_proba(X_val)[:, 1].astype(np.float32)
        test_cat = cat_model.predict_proba(X_test)[:, 1].astype(np.float32)
        print(
            f"  [CAT  v2 {h_name}] best_iter={cat_model.get_best_iteration()} ({time.time()-ts:.1f}s) | "
            f"Val PR-AUC={average_precision_score(y_val, val_cat):.5f} | "
            f"Test ROC={roc_auc_score(y_test, test_cat):.5f} PR-AUC={average_precision_score(y_test, test_cat):.5f} "
            f"Brier={brier_score_loss(y_test, test_cat):.5f}",
            flush=True,
        )

    # 4. Specialized LightGBM-Ignition head trained strictly on fresh regime (fire_self_3d == 0)
    ts = time.time()
    X_ign = X_train.loc[fresh_train_mask]
    y_ign = y_train[fresh_train_mask]
    sw_ign = sw_tr[fresh_train_mask]
    val_fresh_mask = X_val["fire_self_3d"].to_numpy() == 0.0
    lgb_ign = lgb.LGBMClassifier(
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=63,
        max_bin=255,
        min_child_samples=120,
        colsample_bytree=0.70,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=3.0,
        reg_lambda=8.0,
        random_state=123,
        n_jobs=n_jobs,
        verbose=-1,
    )
    lgb_ign.fit(
        X_ign,
        y_ign,
        sample_weight=sw_ign,
        eval_set=[(X_val.loc[val_fresh_mask], y_val[val_fresh_mask])],
        categorical_feature=["ecoregion_id"],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    val_lgb_ign = lgb_ign.predict_proba(X_val)[:, 1].astype(np.float32)
    test_lgb_ign = lgb_ign.predict_proba(X_test)[:, 1].astype(np.float32)
    test_fresh_mask = X_test["fire_self_3d"].to_numpy() == 0.0
    print(
        f"  [LGB-IGN {h_name}] best_iter={lgb_ign.best_iteration_} ({time.time()-ts:.1f}s) | "
        f"Fresh Test PR-AUC={average_precision_score(y_test[test_fresh_mask], test_lgb_ign[test_fresh_mask]):.5f} "
        f"(vs LGBv2={average_precision_score(y_test[test_fresh_mask], test_lgb[test_fresh_mask]):.5f})",
        flush=True,
    )

    # Save predictions
    preds_path = OUT_DIR / f"gbdt_v2_preds_{h_name}.npz"
    np.savez_compressed(
        preds_path,
        val_lgb=val_lgb,
        val_xgb=val_xgb,
        val_cat=val_cat,
        val_lgb_ign=val_lgb_ign,
        test_lgb=test_lgb,
        test_xgb=test_xgb,
        test_cat=test_cat,
        test_lgb_ign=test_lgb_ign,
        y_val=y_val.astype(np.int8),
        y_test=y_test.astype(np.int8),
    )

    # Blended feature importance
    imp_l = _norm_imp(lgbm_model.booster_.feature_importance(importance_type="gain"))
    imp_x = _norm_imp(xgb_model.feature_importances_)
    if cat_model is not None:
        imp_c = _norm_imp(cat_model.get_feature_importance())
        imp_blend = (imp_l + imp_x + imp_c) / 3.0
    else:
        imp_blend = 0.5 * (imp_l + imp_x)

    top_features = [
        {"feature": c, "importance": round(float(v), 5)}
        for c, v in sorted(zip(feature_cols, imp_blend), key=lambda x: x[1], reverse=True)[:25]
    ]

    # Quick unweighted blend print
    if cat_model is not None:
        p_te_b = (test_lgb + test_xgb + test_cat) / 3.0
    else:
        p_te_b = 0.5 * (test_lgb + test_xgb)
    print(
        f"  [EQUAL BLEND {h_name} Test] ROC={roc_auc_score(y_test, p_te_b):.5f} | "
        f"PR-AUC={average_precision_score(y_test, p_te_b):.5f} | Brier={brier_score_loss(y_test, p_te_b):.5f} | "
        f"elapsed={time.time()-t0:.1f}s",
        flush=True,
    )

    bundle_path = OUT_DIR / f"gbdt_v2_{h_name}.joblib"
    joblib.dump(
        {
            "horizon": h_name,
            "feature_cols": feature_cols,
            "ecoregion_map": eco_map,
            "lgbm_model": lgbm_model,
            "xgb_model": xgb_model,
            "cat_model": cat_model,
            "lgb_ign_model": lgb_ign,
            "top_features": top_features,
        },
        bundle_path,
        compress=3,
    )
    print(f"  Saved -> {preds_path.name} & {bundle_path.name}", flush=True)

    # Free memory
    del lgbm_model, xgb_model, cat_model, lgb_ign
    gc.collect()
    return {"horizon": h_name, "top_features": top_features}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 04 v2 GBDT Full-Data trainer")
    ap.add_argument("--horizons", nargs="+", default=["24h", "48h", "72h"], choices=["24h", "48h", "72h"])
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--force-baseline", action="store_true")
    ap.add_argument("--skip-catboost", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    extract_baseline_predictions(force=args.force_baseline)

    print("\n[v2] Loading weather_forecast_grid_features_v2.parquet...", flush=True)
    df = pd.read_parquet(V2_FEATURES_PATH)
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    eco_categories = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {name: idx for idx, name in enumerate(eco_categories)}
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    print(f"  Total rows={len(df):,} | feature_cols={len(feature_cols)}", flush=True)

    train_mask = (df["year"] >= 2012) & (df["year"] <= 2022)
    val_mask = (df["year"] >= 2023) & (df["year"] <= 2024)
    test_mask = df["year"] >= 2025

    X_train = df.loc[train_mask, feature_cols].copy()
    X_val = df.loc[val_mask, feature_cols].copy()
    X_test = df.loc[test_mask, feature_cols].copy()

    # Keep numeric float32 except categorical ecoregion_id as int32
    for frame in (X_train, X_val, X_test):
        for c in frame.columns:
            if c == "ecoregion_id":
                frame[c] = frame[c].astype(np.int32)
            else:
                frame[c] = frame[c].astype(np.float32)

    cloud_train = df.loc[train_mask, "cloud_obscured"].to_numpy(dtype=np.int8)
    fresh_train_mask = df.loc[train_mask, "fire_self_3d"].to_numpy(dtype=np.float32) == 0.0

    # Verify exact alignment against baseline_preds.npz
    base = np.load(BASELINE_NPZ, allow_pickle=True)
    y_targets = {}
    for h_name in args.horizons:
        t_col = HORIZON_TARGET[h_name]
        yv = df.loc[val_mask, t_col].to_numpy(dtype=np.int8)
        yt = df.loc[test_mask, t_col].to_numpy(dtype=np.int8)
        assert np.array_equal(yv, base[f"y_val_{h_name}"]), f"Val target misalignment on {h_name}!"
        assert np.array_equal(yt, base[f"y_test_{h_name}"]), f"Test target misalignment on {h_name}!"
        y_targets[h_name] = (df.loc[train_mask, t_col].to_numpy(dtype=np.int8), yv, yt)

    del df
    gc.collect()

    for h_name in args.horizons:
        y_tr, y_va, y_te = y_targets[h_name]
        train_horizon(
            h_name=h_name,
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train=y_tr,
            y_val=y_va,
            y_test=y_te,
            cloud_train=cloud_train,
            fresh_train_mask=fresh_train_mask,
            feature_cols=feature_cols,
            eco_map=eco_map,
            n_jobs=args.n_jobs,
            skip_catboost=args.skip_catboost,
        )


if __name__ == "__main__":
    main()
