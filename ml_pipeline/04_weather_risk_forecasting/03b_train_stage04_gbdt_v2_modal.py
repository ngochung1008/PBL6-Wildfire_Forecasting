"""Step 3b-Modal (Stage 04 v2 — Modal GPU L4): Fast Full-Data GBDT v2 Training for 48h & 72h.

Reuses the exact `weather_forecast_grid_features_v2.parquet` already uploaded to
Modal Volume `wildfire-stage04-v2-data`, saving exact matching outputs:
  - models/weather_risk_v2/gbdt_v2_preds_{h}.npz
  - models/weather_risk_v2/gbdt_v2_{h}.joblib

Run:
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/03b_train_stage04_gbdt_v2_modal.py --horizons 48h 72h
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
LOCAL_OUT_DIR = PROJECT_ROOT / "models" / "weather_risk_v2"
VOL_MOUNT = "/vol"
VOL_DATA_PATH = f"{VOL_MOUNT}/weather_forecast_grid_features_v2.parquet"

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

try:
    import modal

    app = modal.App("wildfire-stage04-gbdt-v2")
    vol = modal.Volume.from_name("wildfire-stage04-v2-data", create_if_missing=True)
except ImportError:
    modal, app, vol = None, None, None


def _norm_imp(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a / (a.sum() + 1e-12)


if app is not None:
    _IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgomp1")
        .pip_install("numpy", "pandas", "pyarrow", "scikit-learn", "joblib", "lightgbm", "xgboost", "catboost")
    )

    @app.function(image=_IMAGE, gpu="L4", cpu=8.0, memory=32768, timeout=3600, volumes={VOL_MOUNT: vol})
    def remote_train_gbdt(horizons: list[str]) -> dict[str, bytes]:
        import lightgbm as lgb
        import xgboost as xgb
        from catboost import CatBoostClassifier
        from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

        print(f"[GBDT-Modal] Loading {VOL_DATA_PATH} for horizons={horizons} ...", flush=True)
        df = pd.read_parquet(VOL_DATA_PATH)
        df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

        eco_categories = sorted(df["ecoregion"].astype(str).unique().tolist())
        eco_map = {name: idx for idx, name in enumerate(eco_categories)}
        df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).fillna(-1).astype(np.int32)
        feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

        train_mask = (df["year"] >= 2012) & (df["year"] <= 2022)
        val_mask = (df["year"] >= 2023) & (df["year"] <= 2024)
        test_mask = df["year"] >= 2025

        X_train = df.loc[train_mask, feature_cols].copy()
        X_val = df.loc[val_mask, feature_cols].copy()
        X_test = df.loc[test_mask, feature_cols].copy()
        for frame in (X_train, X_val, X_test):
            for c in frame.columns:
                frame[c] = frame[c].astype(np.int32 if c == "ecoregion_id" else np.float32)

        cloud_train = df.loc[train_mask, "cloud_obscured"].to_numpy(dtype=np.int8)
        fresh_train_mask = df.loc[train_mask, "fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
        val_fresh_mask = X_val["fire_self_3d"].to_numpy() == 0.0
        test_fresh_mask = X_test["fire_self_3d"].to_numpy() == 0.0

        y_targets = {
            h: (
                df.loc[train_mask, HORIZON_TARGET[h]].to_numpy(dtype=np.int8),
                df.loc[val_mask, HORIZON_TARGET[h]].to_numpy(dtype=np.int8),
                df.loc[test_mask, HORIZON_TARGET[h]].to_numpy(dtype=np.int8),
            )
            for h in horizons
        }
        del df
        gc.collect()

        out_bundle: dict[str, bytes] = {}
        for h_name in horizons:
            t0 = time.time()
            y_train, y_val, y_test = y_targets[h_name]
            sw_tr = np.where((y_train == 0) & (cloud_train == 1), 0.75, 1.0).astype(np.float32)
            print(
                f"\n================ MODAL GBDT v2 HORIZON: {h_name} ================\n"
                f"  Train={len(X_train):,} (pos={y_train.mean():.4f}) | Val={len(X_val):,} | Test={len(X_test):,} | F={len(feature_cols)}",
                flush=True,
            )

            # 1. LightGBM v2 (CPU 8 cores on Modal)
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
                n_jobs=8,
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
                f"Val PR={average_precision_score(y_val, val_lgb):.5f} | "
                f"Test ROC={roc_auc_score(y_test, test_lgb):.5f} PR={average_precision_score(y_test, test_lgb):.5f} "
                f"Brier={brier_score_loss(y_test, test_lgb):.5f}",
                flush=True,
            )

            # 2. XGBoost v2 (CUDA GPU L4)
            ts = time.time()
            xgb_model = xgb.XGBClassifier(
                tree_method="hist",
                device="cuda",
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
            )
            xgb_model.fit(X_train, y_train, sample_weight=sw_tr, eval_set=[(X_val, y_val)], verbose=False)
            val_xgb = xgb_model.predict_proba(X_val)[:, 1].astype(np.float32)
            test_xgb = xgb_model.predict_proba(X_test)[:, 1].astype(np.float32)
            xgb_model.set_params(device="cpu")
            print(
                f"  [XGB  v2 {h_name}] best_iter={xgb_model.best_iteration} ({time.time()-ts:.1f}s) | "
                f"Val PR={average_precision_score(y_val, val_xgb):.5f} | "
                f"Test ROC={roc_auc_score(y_test, test_xgb):.5f} PR={average_precision_score(y_test, test_xgb):.5f} "
                f"Brier={brier_score_loss(y_test, test_xgb):.5f}",
                flush=True,
            )

            # 3. CatBoost v2 (CUDA GPU L4)
            ts = time.time()
            cat_model = CatBoostClassifier(
                iterations=1200,
                learning_rate=0.05,
                depth=7,
                border_count=128,
                l2_leaf_reg=6.0,
                eval_metric="Logloss",
                task_type="GPU",
                random_seed=42,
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
                f"Val PR={average_precision_score(y_val, val_cat):.5f} | "
                f"Test ROC={roc_auc_score(y_test, test_cat):.5f} PR={average_precision_score(y_test, test_cat):.5f} "
                f"Brier={brier_score_loss(y_test, test_cat):.5f}",
                flush=True,
            )

            # 4. LightGBM-Ignition head (fresh regime fire_self_3d == 0)
            ts = time.time()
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
                n_jobs=8,
                verbose=-1,
            )
            lgb_ign.fit(
                X_train.loc[fresh_train_mask],
                y_train[fresh_train_mask],
                sample_weight=sw_tr[fresh_train_mask],
                eval_set=[(X_val.loc[val_fresh_mask], y_val[val_fresh_mask])],
                categorical_feature=["ecoregion_id"],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            val_lgb_ign = lgb_ign.predict_proba(X_val)[:, 1].astype(np.float32)
            test_lgb_ign = lgb_ign.predict_proba(X_test)[:, 1].astype(np.float32)
            print(
                f"  [LGB-IGN {h_name}] best_iter={lgb_ign.best_iteration_} ({time.time()-ts:.1f}s) | "
                f"Fresh Test PR={average_precision_score(y_test[test_fresh_mask], test_lgb_ign[test_fresh_mask]):.5f} "
                f"(vs LGBv2={average_precision_score(y_test[test_fresh_mask], test_lgb[test_fresh_mask]):.5f})",
                flush=True,
            )

            preds_p = Path(f"/tmp/gbdt_v2_preds_{h_name}.npz")
            np.savez_compressed(
                preds_p,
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
            imp_l = _norm_imp(lgbm_model.booster_.feature_importance(importance_type="gain"))
            imp_x = _norm_imp(xgb_model.feature_importances_)
            imp_c = _norm_imp(cat_model.get_feature_importance())
            imp_blend = (imp_l + imp_x + imp_c) / 3.0
            top_features = [
                {"feature": c, "importance": round(float(v), 5)}
                for c, v in sorted(zip(feature_cols, imp_blend), key=lambda x: x[1], reverse=True)[:25]
            ]

            jb_p = Path(f"/tmp/gbdt_v2_{h_name}.joblib")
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
                jb_p,
                compress=3,
            )
            p_b = (test_lgb + test_xgb + test_cat) / 3.0
            print(
                f"  [EQUAL BLEND {h_name} Test] ROC={roc_auc_score(y_test, p_b):.5f} | "
                f"PR-AUC={average_precision_score(y_test, p_b):.5f} | Brier={brier_score_loss(y_test, p_b):.5f} | "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
            out_bundle[f"gbdt_v2_preds_{h_name}.npz"] = preds_p.read_bytes()
            out_bundle[f"gbdt_v2_{h_name}.joblib"] = jb_p.read_bytes()
            del lgbm_model, xgb_model, cat_model, lgb_ign
            gc.collect()

        return out_bundle


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 04 v2 GBDT Modal GPU trainer")
    ap.add_argument("--horizons", nargs="+", default=["48h", "72h"], choices=["24h", "48h", "72h"])
    args = ap.parse_args()
    if app is None:
        sys.exit("Modal package not available.")
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with modal.enable_output():
        with app.run():
            bundle = remote_train_gbdt.remote(args.horizons)
    for fname, content in bundle.items():
        (LOCAL_OUT_DIR / fname).write_bytes(content)
        print(f"[Saved] {LOCAL_OUT_DIR / fname} ({len(content) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
