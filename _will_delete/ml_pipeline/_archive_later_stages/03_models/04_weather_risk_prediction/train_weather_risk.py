"""Huấn luyện Model 4 (LightGBM + CatBoost + Platt Calibration) trên `cross_verified_labels.parquet`."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from ml_pipeline.core.config.settings import CROSS_VERIFIED_LABELS_PATH, DATA_INTERIM_DIR, MODEL_ARTIFACT_DIRS
from ml_pipeline.models.weather_risk.weather_features import (
    WEATHER_CAUSAL_FEATURES,
    prepare_weather_splits,
    probs_to_logit,
)


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pr = float(average_precision_score(y_true, y_prob))
    roc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    p, r, f1, _ = precision_recall_fscore_support(y_true, (y_prob >= threshold).astype(int), average="binary", zero_division=0)
    return {
        "pr_auc": round(pr, 4),
        "roc_auc": round(roc, 4),
        "brier_score": round(brier, 5),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
    }


def _find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.05, 0.85, 81):
        _, _, f1, _ = precision_recall_fscore_support(y_true, (y_prob >= th).astype(int), average="binary", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return round(best_th, 3)


def train_weather_risk_ensemble(
    cv_path: Path = CROSS_VERIFIED_LABELS_PATH,
    static_cells_path: Path = DATA_INTERIM_DIR / "static_cells.parquet",
    out_dir: Path = MODEL_ARTIFACT_DIRS["weather_risk"],
    allow_lgbm_only: bool = False,
) -> dict[str, Any]:
    """Huấn luyện LightGBM + CatBoost trên Train <= 2023 và hiệu chỉnh Platt trên Val 2024."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = prepare_weather_splits(cv_path=cv_path, static_cells_path=static_cells_path)
    X_tr, y_tr, _ = splits["train"]
    X_va, y_va, meta_va = splits["val"]
    X_te, y_te, meta_te = splits["test"]

    pos_cnt = max(1, int(y_tr.sum()))
    neg_cnt = max(1, int((y_tr == 0).sum()))
    spw = float(min(12.0, np.sqrt(neg_cnt / pos_cnt)))

    lgbm = lgb.LGBMClassifier(
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=47,
        max_depth=7,
        min_child_samples=60,
        subsample_freq=1,
        subsample=0.85,
        colsample_bytree=0.80,
        scale_pos_weight=spw,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )
    p_lgb_va = lgbm.predict_proba(X_va)[:, 1]
    p_lgb_te = lgbm.predict_proba(X_te)[:, 1]

    cat_model = None
    blend_w = (1.0, 0.0)
    try:
        from catboost import CatBoostClassifier

        cat_model = CatBoostClassifier(
            iterations=1200,
            learning_rate=0.04,
            depth=6,
            scale_pos_weight=spw,
            eval_metric="PRAUC",
            random_seed=42,
            verbose=False,
        )
        cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=80, verbose=False)
        p_cb_va = cat_model.predict_proba(X_va)[:, 1]
        p_cb_te = cat_model.predict_proba(X_te)[:, 1]
        blend_w = (0.5, 0.5)
        p_raw_va = 0.5 * p_lgb_va + 0.5 * p_cb_va
        p_raw_te = 0.5 * p_lgb_te + 0.5 * p_cb_te
        cat_model.save_model(str(out_dir / "catboost_model.cbm"))
    except ImportError as exc:
        if not allow_lgbm_only:
            raise RuntimeError(
                "Thiếu `catboost` cục bộ. Hãy chạy trên Modal Cloud GPU/Cloud hoặc cài `pip install catboost`."
            ) from exc
        p_raw_va, p_raw_te = p_lgb_va, p_lgb_te

    # Platt Calibration được fit STRICTLY trên Val 2024 out-of-sample (không fit trên Train hay Test 2025)
    platt = LogisticRegression(C=1.0, solver="lbfgs")
    platt.fit(probs_to_logit(p_raw_va), y_va)
    p_cal_va = platt.predict_proba(probs_to_logit(p_raw_va))[:, 1].astype(np.float32)
    p_cal_te = platt.predict_proba(probs_to_logit(p_raw_te))[:, 1].astype(np.float32)

    best_th = _find_best_f1_threshold(y_va, p_cal_va)

    with open(out_dir / "lgbm_model.pkl", "wb") as f:
        pickle.dump(lgbm, f)
    with open(out_dir / "platt_calibrator.pkl", "wb") as f:
        pickle.dump(platt, f)

    val_preds = meta_va.assign(weather_risk_prob=p_cal_va, p_raw_blend=p_raw_va.astype(np.float32))
    test_preds = meta_te.assign(weather_risk_prob=p_cal_te, p_raw_blend=p_raw_te.astype(np.float32))
    val_preds.to_parquet(out_dir / "weather_preds_val2024.parquet", index=False)
    test_preds.to_parquet(out_dir / "weather_preds_test2025.parquet", index=False)

    metrics = {
        "model": "Model 4 (LightGBM + CatBoost + Platt Calibration)",
        "features": list(WEATHER_CAUSAL_FEATURES),
        "blend_weights": list(blend_w),
        "has_catboost": cat_model is not None,
        "platt_intercept": round(float(platt.intercept_[0]), 4),
        "platt_coef": round(float(platt.coef_[0][0]), 4),
        "val_optimal_threshold": best_th,
        "splits": {"train_rows": int(len(X_tr)), "val_rows": int(len(X_va)), "test_rows": int(len(X_te))},
        "val_2024_metrics": _compute_metrics(y_va, p_cal_va, threshold=best_th),
        "test_2025_metrics": _compute_metrics(y_te, p_cal_te, threshold=best_th),
        "test_2025_uncalibrated_brier": round(float(brier_score_loss(y_te, p_raw_te)), 5),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 4 LightGBM + CatBoost + Platt")
    parser.add_argument("--allow-lgbm-only", action="store_true")
    args = parser.parse_args()
    metrics = train_weather_risk_ensemble(allow_lgbm_only=args.allow_lgbm_only)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
