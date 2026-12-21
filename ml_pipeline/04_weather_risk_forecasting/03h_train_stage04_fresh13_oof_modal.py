"""Step 1 (v5_fresh Pillar 1 - Modal L4 GPU): 3 parallel containers (24h, 48h, 72h)
training strictly causal 3-fold Expanding-Window Fresh-Only Stage 04 Base Model
on 13 years of fire-free forest cells (2012..2024) from /vol/weather_forecast_grid_features_v4.parquet.

Outputs (local):
  - models/fusion_v5_fresh/stage04_fresh13_oof_2022h2_2026.parquet
  - models/fusion_v5_fresh/stage04_fresh13_oof_meta.json
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import modal
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
OUT_DIR = PROJECT_ROOT / "models" / "fusion_v5_fresh"
OUT_PQ = OUT_DIR / "stage04_fresh13_oof_2022h2_2026.parquet"
OUT_META = OUT_DIR / "stage04_fresh13_oof_meta.json"

VOL = modal.Volume.from_name("wildfire-stage04-v2-data")
app = modal.App("wildfire-v5-fresh13-oof")
_IMG = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install("lightgbm", "xgboost", "numpy", "pandas", "pyarrow", "scikit-learn", "scipy")
)

DROP_COLS = {
    "issue_date", "grid_id", "ecoregion", "year",
    "target_fire_24h", "target_fire_48h", "target_fire_72h",
    "fire_self_1d", "fire_self_3d",
}

FOLDS = [
    ("fold1_2022h2_2023h1", "2021-06-30", "2021-07-01", "2022-06-30", "2022-07-01", "2023-06-30"),
    ("fold2_2023h2_2024h1", "2022-06-30", "2022-07-01", "2023-06-30", "2023-07-01", "2024-06-30"),
    ("fold3_2024h2_2026",   "2023-06-30", "2023-07-01", "2024-06-30", "2024-07-01", "2026-12-31"),
]


@app.function(image=_IMG, gpu="L4", cpu=8.0, memory=32768, timeout=900, volumes={"/vol": VOL})
def train_fresh13_horizon(h: str) -> dict:
    import lightgbm as lgb
    import xgboost as xgb
    from scipy.special import logit
    from sklearn.metrics import average_precision_score

    t0 = time.time()
    print(f"[Fresh13 {h}] Reading /vol/weather_forecast_grid_features_v4.parquet ...", flush=True)
    df = pd.read_parquet("/vol/weather_forecast_grid_features_v4.parquet")
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    df["grid_id"] = df["grid_id"].astype(str)
    eco_cats = sorted(df["ecoregion"].astype(str).unique().tolist())
    df["ecoregion_id"] = df["ecoregion"].astype(str).map({e: i for i, e in enumerate(eco_cats)}).astype(np.float32)

    feat_cols = [c for c in df.columns if c not in DROP_COLS and pd.api.types.is_numeric_dtype(df[c])]
    out_mask = df["issue_date"] >= "2022-07-01"
    out_df = df.loc[out_mask, ["issue_date", "grid_id"]].reset_index(drop=True)
    out_idx_dates = out_df["issue_date"].to_numpy()

    fp_col = "forest_prob" if "forest_prob" in df.columns else "forest_cover_ratio_year"
    train_pool = (df["fire_self_3d"].to_numpy(dtype=np.float32) == 0.0) & (df[fp_col].to_numpy(dtype=np.float32) >= 0.15)
    dates_all = df["issue_date"].to_numpy()
    X_all = df[feat_cols].to_numpy(dtype=np.float32)
    y_all = df[f"target_fire_{h}"].to_numpy(dtype=np.int32)

    p_out = np.zeros(len(out_df), dtype=np.float32)
    fold_meta: dict = {}

    for fname, tr_end, es_s, es_e, pr_s, pr_e in FOLDS:
        tf = time.time()
        m_tr = train_pool & (dates_all <= tr_end)
        m_es = train_pool & (dates_all >= es_s) & (dates_all <= es_e)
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
                "seed": 42, "num_threads": 8, "verbose": -1,
            },
            dtr, num_boost_round=1000, valid_sets=[des],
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
                "tree_method": "hist", "device": "cuda", "seed": 42,
            },
            dx_tr, num_boost_round=1000, evals=[(dx_es, "es")],
            early_stopping_rounds=50, verbose_eval=False,
        )
        p_es_x = m_xgb.predict(dx_es)
        p_pr_x = m_xgb.predict(dx_pr)

        best_w, best_ap = 0.5, -1.0
        for w in np.linspace(0.0, 1.0, 21):
            ap = float(average_precision_score(y_es, w * p_es_l + (1.0 - w) * p_es_x))
            if ap > best_ap:
                best_ap, best_w = ap, float(w)

        p_out[m_out] = (best_w * p_pr_l + (1.0 - best_w) * p_pr_x).astype(np.float32)
        m_pr_fr = m_pr & train_pool
        m_out_fr = m_out & train_pool[out_mask]
        pr_audit = float(average_precision_score(y_all[m_pr_fr], p_out[m_out_fr]))
        fold_meta[fname] = {
            "n_tr": int(m_tr.sum()), "pos_tr": int(y_tr.sum()),
            "es_pr_auc": round(best_ap, 5), "w_lgb": round(best_w, 3),
            "pred_fresh_pr_audit": round(pr_audit, 5),
            "elapsed_s": round(time.time() - tf, 1),
        }
        print(f"  [{h} {fname}] es_PR={best_ap:.5f} (w_lgb={best_w:.2f}) | pred_Fresh_PR={pr_audit:.5f} ({time.time()-tf:.1f}s)", flush=True)

    out_df[f"p_fresh13_{h}"] = p_out
    out_df[f"logit_fresh13_{h}"] = logit(np.clip(p_out.astype(np.float64), 1e-5, 1.0 - 1e-5)).astype(np.float32)
    buf = io.BytesIO()
    out_df.to_parquet(buf, index=False, compression="zstd")
    return {"h": h, "parquet_bytes": buf.getvalue(), "fold_meta": fold_meta, "feat_count": len(feat_cols), "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with app.run():
        res_list = list(train_fresh13_horizon.map(["24h", "48h", "72h"]))

    merged: pd.DataFrame | None = None
    meta: dict = {"folds": {}, "feat_count": res_list[0]["feat_count"], "horizon_elapsed_s": {}}
    for res in sorted(res_list, key=lambda x: x["h"]):
        h = res["h"]
        d = pd.read_parquet(io.BytesIO(res["parquet_bytes"]))
        merged = d if merged is None else merged.merge(d, on=["issue_date", "grid_id"], how="inner")
        meta["folds"][h] = res["fold_meta"]
        meta["horizon_elapsed_s"][h] = res["elapsed_s"]

    assert merged is not None
    nulls = int(merged.isna().sum().sum())
    assert nulls == 0, f"Unexpected nulls: {nulls}"
    merged = merged.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    merged.to_parquet(OUT_PQ, index=False, compression="zstd")
    meta["rows"] = int(len(merged))
    meta["nulls"] = nulls
    meta["total_elapsed_s"] = round(time.time() - t0, 1)
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Fresh13 Modal] ALL DONE in {meta['total_elapsed_s']}s -> {OUT_PQ} ({len(merged):,} x {len(merged.columns)})")
    for h in ("24h", "48h", "72h"):
        print(f"  {h}: {meta['folds'][h]}")


if __name__ == "__main__":
    main()
