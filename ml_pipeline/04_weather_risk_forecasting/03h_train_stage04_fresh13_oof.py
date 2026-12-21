"""Step 1 (v5_fresh Pillar 1): Strictly causal 3-fold Expanding-Window Fresh-Only
Stage 04 Base Model trained on 13 years of fire-free forest cells (2012..2024, ~2.2M rows).

Why:
  In the joint model, Continuing-fire cells (base rate ~23.6%) have 7-8x larger BCE Hessian
  p*(1-p) than Fresh cells (~2.95%), dominating tree splits and early stopping.
  Training exclusively on `fire_self_3d == 0` over 13 years gives a 6x larger Fresh training
  sample (~35,000+ fresh ignitions) with strictly causal out-of-fold predictions for 2022H2-2026.

Folds (STRICTLY ZERO FUTURE LEAKAGE):
  - Fold 1 predicts 2022-07-01..2023-06-30 | train 2012..2021-06-30 | early-stop 2021-07-01..2022-06-30
  - Fold 2 predicts 2023-07-01..2024-06-30 | train 2012..2022-06-30 | early-stop 2022-07-01..2023-06-30
  - Fold 3 predicts 2024-07-01..2026-11-16 | train 2012..2023-06-30 | early-stop 2023-07-01..2024-06-30
    (NEVER touches Val 2024H2-2025H1 or Test 2025H2-2026!)

Outputs:
  - models/fusion_v5_fresh/stage04_fresh13_oof_2022h2_2026.parquet
  - models/fusion_v5_fresh/stage04_fresh13_oof_meta.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import logit
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IN_V4 = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "processed" / "weather_forecast_grid_features_v4.parquet"
OUT_DIR = PROJECT_ROOT / "models" / "fusion_v5_fresh"
OUT_PQ = OUT_DIR / "stage04_fresh13_oof_2022h2_2026.parquet"
OUT_META = OUT_DIR / "stage04_fresh13_oof_meta.json"

DROP_COLS = {
    "issue_date", "grid_id", "ecoregion", "year",
    "target_fire_24h", "target_fire_48h", "target_fire_72h",
    "fire_self_1d", "fire_self_3d",
}

FOLDS = [
    # (name, tr_end, es_start, es_end, pr_start, pr_end)
    ("fold1_2022h2_2023h1", "2021-06-30", "2021-07-01", "2022-06-30", "2022-07-01", "2023-06-30"),
    ("fold2_2023h2_2024h1", "2022-06-30", "2022-07-01", "2023-06-30", "2023-07-01", "2024-06-30"),
    ("fold3_2024h2_2026",   "2023-06-30", "2023-07-01", "2024-06-30", "2024-07-01", "2026-12-31"),
]


def safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)).astype(np.float32)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Fresh13 OOF] Loading {IN_V4} ...")
    df = pd.read_parquet(IN_V4)
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    # Encode ecoregion cleanly as numeric id
    eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
    eco_map = {e: i for i, e in enumerate(eco_cats)}
    df["ecoregion_id"] = df["ecoregion"].astype(str).map(eco_map).astype(np.float32)

    feat_cols = [c for c in df.columns if c not in DROP_COLS and pd.api.types.is_numeric_dtype(df[c])]
    print(f"[Fresh13 OOF] Total rows={len(df):,} | num features={len(feat_cols)}")

    # Output slice covers 2022-07-01 onward (all 460 grids per date for easy alignment)
    out_mask = df["issue_date"] >= "2022-07-01"
    out_df = df.loc[out_mask, ["issue_date", "grid_id"]].reset_index(drop=True)
    out_idx_dates = out_df["issue_date"].to_numpy()

    # Keep only eligible forested rows for training/early-stop Fresh models
    fp_col = "forest_prob" if "forest_prob" in df.columns else "forest_cover_ratio_year"
    is_forest = df[fp_col].to_numpy(dtype=np.float32) >= 0.15
    is_fresh = df["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0
    train_pool_mask = is_fresh & is_forest

    # Pre-extract arrays once to keep memory & CPU super fast
    dates_all = df["issue_date"].to_numpy()
    X_all = df[feat_cols].to_numpy(dtype=np.float32)

    meta: dict = {"folds": {}, "feat_count": len(feat_cols), "forest_filter_col": fp_col}
    for h in ("24h", "48h", "72h"):
        tcol = f"target_fire_{h}"
        y_all = df[tcol].to_numpy(dtype=np.int32)
        p_out = np.zeros(len(out_df), dtype=np.float32)
        meta["folds"][h] = {}

        for fname, tr_end, es_s, es_e, pr_s, pr_e in FOLDS:
            tf = time.time()
            m_tr = train_pool_mask & (dates_all <= tr_end)
            m_es = train_pool_mask & (dates_all >= es_s) & (dates_all <= es_e)
            # Predict ALL rows in forecast window (so merge is dense 100%, non-fresh ignored downstream)
            m_pr = (dates_all >= pr_s) & (dates_all <= pr_e)
            m_out = (out_idx_dates >= pr_s) & (out_idx_dates <= pr_e)

            X_tr, y_tr = X_all[m_tr], y_all[m_tr]
            X_es, y_es = X_all[m_es], y_all[m_es]
            X_pr = X_all[m_pr]

            dtr = lgb.Dataset(X_tr, label=y_tr)
            des = lgb.Dataset(X_es, label=y_es, reference=dtr)
            m_lgb = lgb.train(
                {
                    "objective": "binary", "metric": "average_precision",
                    "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6,
                    "min_child_samples": 300, "feature_fraction": 0.65,
                    "bagging_fraction": 0.80, "bagging_freq": 1,
                    "lambda_l1": 3.0, "lambda_l2": 12.0,
                    "seed": 42, "num_threads": -1, "verbose": -1,
                },
                dtr, num_boost_round=900, valid_sets=[des],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            p_es_l = m_lgb.predict(X_es)
            p_pr_l = m_lgb.predict(X_pr)

            dx_tr = xgb.DMatrix(X_tr, label=y_tr)
            dx_es = xgb.DMatrix(X_es, label=y_es)
            dx_pr = xgb.DMatrix(X_pr)
            m_xgb = xgb.train(
                {
                    "objective": "binary:logistic", "eval_metric": "aucpr",
                    "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 50,
                    "subsample": 0.80, "colsample_bytree": 0.60,
                    "reg_alpha": 3.0, "reg_lambda": 15.0,
                    "tree_method": "hist", "seed": 42, "nthread": -1,
                },
                dx_tr, num_boost_round=900, evals=[(dx_es, "es")],
                early_stopping_rounds=50, verbose_eval=False,
            )
            p_es_x = m_xgb.predict(dx_es)
            p_pr_x = m_xgb.predict(dx_pr)

            # Pick blend weight strictly on fold's own early-stop window (ZERO future leak)
            best_w, best_ap = 0.5, -1.0
            for w in np.linspace(0.0, 1.0, 21):
                ap = float(average_precision_score(y_es, w * p_es_l + (1.0 - w) * p_es_x))
                if ap > best_ap:
                    best_ap, best_w = ap, float(w)
            p_blend = (best_w * p_pr_l + (1.0 - best_w) * p_pr_x).astype(np.float32)
            p_out[m_out] = p_blend

            # Audit Fresh PR on forecast window (for logging only — never used for tuning!)
            m_pr_fr = m_pr & train_pool_mask
            m_out_fr = m_out & train_pool_mask[out_mask]
            pr_audit = float(average_precision_score(y_all[m_pr_fr], p_out[m_out_fr]))
            meta["folds"][h][fname] = {
                "n_tr": int(m_tr.sum()), "pos_tr": int(y_tr.sum()),
                "es_pr_auc": round(best_ap, 5), "w_lgb": round(best_w, 3),
                "pred_fresh_pr_audit": round(pr_audit, 5),
                "elapsed_s": round(time.time() - tf, 1),
            }
            print(f"  [{h} {fname}] tr={m_tr.sum():,} (pos={y_tr.sum():,}) | es_PR={best_ap:.5f} (w_lgb={best_w:.2f}) | pred_Fresh_PR={pr_audit:.5f} ({time.time()-tf:.1f}s)", flush=True)

        out_df[f"p_fresh13_{h}"] = p_out
        out_df[f"logit_fresh13_{h}"] = safe_logit(p_out)

    nulls = int(out_df.isna().sum().sum())
    assert nulls == 0, f"Unexpected nulls: {nulls}"
    out_df.to_parquet(OUT_PQ, index=False, compression="zstd")
    meta["rows"] = int(len(out_df))
    meta["elapsed_s"] = round(time.time() - t0, 1)
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Fresh13 OOF] SAVED {len(out_df):,} x {len(out_df.columns)} -> {OUT_PQ} ({meta['elapsed_s']}s)")


if __name__ == "__main__":
    main()
