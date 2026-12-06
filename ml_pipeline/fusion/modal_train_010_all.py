"""Modal Cloud GPU (NVIDIA L4) End-to-End Training Pipeline for Grid 0.10° (2,793 Mainland Cells).

Stages executed remotely on Modal L4 (24GB VRAM, 8 CPU, 32GB RAM, timeout=3600s) with ZERO Data Leakage:
  1. Stage 03 (Thermal Fire Detection 0.10°):
     - LightGBM + XGBoost (GPU) + CatBoost (GPU) + Isotonic Calibration on Val (2023-2024).
     - Temporal split: Train <= 2022, Val 2023-2024, Test 2025-2026 (clean + natural).
  2. Stage 04 (Weather Risk Forecasting 0.10° — Hybrid Temporal DL + GBDT):
     - PyTorch 1D-CNN + BiGRU + Temporal Attention (seq_len=14 days, AMP FP16, Asymmetric Focal Loss)
       trained strictly on Train <= 2024-06-30 (scaler fit on Train only, natural Val/Test).
     - LightGBM + XGBoost (GPU) + CatBoost (GPU) stacked on Val with Temporal DL for +24h, +48h, +72h.
  3. Stage 05 (Multimodal Fusion 0.10° + Conformal Uncertainty + 52 Real Fire Backtest):
     - Pure real OOT dataset (3,946,509 cell-days: Train 2023-2024 H1, Val 2024 H2-2025 H1, Test 2025 H2-2026).
     - Monotonic LightGBM + CatBoost (GPU) + LogisticRegression + 3 Physical Gates (Fuel/Rain/HeatMask)
       + Isotonic Calibration + Split Conformal Prediction (`uncertainty_score`, `confidence_level`).
     - Dual evaluation: Cell-Level 0.10° AND Event-Window 3x3 / ±24h + 52 Real VN Fire Backtest.

Run from workspace root:
    modal run ml_pipeline/fusion/modal_train_010_all.py
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import modal

_SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = _SCRIPT_PATH.parents[2] if len(_SCRIPT_PATH.parents) > 2 else _SCRIPT_PATH.parent
VOL_NAME = "wildfire-grid010-data"
VOL_MOUNT = "/vol"

app = modal.App("wildfire-grid010-train-prod")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

GPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "pyarrow>=15.0.0",
        "scipy>=1.12.0",
        "scikit-learn>=1.4.0",
        "torch>=2.3.0",
        "lightgbm>=4.3.0",
        "xgboost>=2.1.0",
        "catboost>=1.2.5",
        "PyYAML>=6.0",
        "joblib>=1.4.0",
    )
    .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8"})
)

INPUT_UPLOAD_MAP: dict[str, str] = {
    "data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet": "inputs/forest_model_predictions_grid_010.parquet",
    "data/02b_smoke_sensor_aerosol/processed/cams_aerosol_features_010.parquet": "inputs/cams_aerosol_features_010.parquet",
    "data/03_thermal_fire_detection/processed/thermal_grid_features_010.parquet": "inputs/thermal_grid_features_010.parquet",
    "data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_010.parquet": "inputs/weather_forecast_grid_features_010.parquet",
    "data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.parquet": "inputs/vietnam_real_wildfire_catalog_2000_2026.parquet",
    "configs/regions_vn.yaml": "inputs/regions_vn.yaml",
}

OUTPUT_DOWNLOAD_MAP: dict[str, str] = {
    "outputs/models/thermal_fire/thermal_detector_010_prod.joblib": "models/thermal_fire/thermal_detector_010_prod.joblib",
    "outputs/models/thermal_fire/metrics_thermal_010_prod.json": "models/thermal_fire/metrics_thermal_010_prod.json",
    "outputs/models/weather_risk/weather_temporal_dl_010.pt": "models/weather_risk/weather_temporal_dl_010.pt",
    "outputs/models/weather_risk/weather_forecaster_010_prod.joblib": "models/weather_risk/weather_forecaster_010_prod.joblib",
    "outputs/models/weather_risk/metrics_weather_010_prod.json": "models/weather_risk/metrics_weather_010_prod.json",
    "outputs/models/fusion/multimodal_fusion_010_prod.joblib": "models/fusion/multimodal_fusion_010_prod.joblib",
    "outputs/models/fusion/metrics_fusion_010_prod.json": "models/fusion/metrics_fusion_010_prod.json",
    "outputs/data/vietnam_2793_commercial_alerts.parquet": "data/05_multimodal_fusion/processed/vietnam_2793_commercial_alerts.parquet",
    "outputs/data/vietnam_2793_commercial_alerts.json": "data/05_multimodal_fusion/processed/vietnam_2793_commercial_alerts.json",
    "outputs/reports/05_grid010_full_training_report.json": "reports/05_grid010_full_training_report.json",
    "outputs/reports/REAL_VN_FIRE_BACKTEST_010_2023_2026.json": "reports/REAL_VN_FIRE_BACKTEST_010_2023_2026.json",
}


# =====================================================================================
# REMOTE GPU TRAINING PIPELINE (L4, 24GB VRAM, 8 CPU, 32GB RAM)
# =====================================================================================
@app.function(
    image=GPU_IMAGE,
    gpu="L4",
    cpu=8.0,
    memory=32768,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
)
def run_full_010_training_pipeline(
    dl_epochs: int = 12,
    dl_batch_size: int = 4096,
) -> dict[str, Any]:
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import xgboost as xgb
    import yaml
    from catboost import CatBoostClassifier
    from scipy.sparse import csr_matrix
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, Dataset

    t_global = time.perf_counter()
    vol.reload()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Modal GPU] Running on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    torch.manual_seed(42)
    np.random.seed(42)

    in_dir = Path(VOL_MOUNT) / "inputs"
    out_root = Path(VOL_MOUNT) / "outputs"
    for sub in ("models/thermal_fire", "models/weather_risk", "models/fusion", "data", "reports"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ Shared Metrics
    def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = max(1, len(y_true))
        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
            if np.any(mask):
                ece += (float(mask.sum()) / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
        return float(ece)

    def eval_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
        y_pred = (y_prob >= threshold).astype(np.int32)
        tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        has_both = len(np.unique(y_true)) > 1
        return {
            "threshold": round(float(threshold), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 5),
            "precision": round(prec, 5),
            "false_alert_share": round(1.0 - prec, 5),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
            "specificity": round(float(spec), 5),
            "fpr": round(float(fpr), 5),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5) if has_both else 0.0,
            "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5) if has_both else 0.0,
            "brier": round(float(brier_score_loss(y_true, y_prob)), 5),
            "ece": round(compute_ece(y_true, y_prob), 5),
            "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        }

    def tune_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        best_th, best_f1 = 0.30, -1.0
        for th in np.linspace(0.05, 0.85, 81):
            f1 = float(f1_score(y_true, (y_prob >= th).astype(np.int32), zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
        return round(best_th, 4)

    ECO_MAP = {"tay_bac": 0, "dong_bac": 1, "bac_trung_bo": 2, "tay_nguyen": 3, "dong_nam_bo": 4, "other": 5}

    # =================================================================================
    # STAGE 03: THERMAL FIRE DETECTION 0.10° (LightGBM + XGBoost GPU + CatBoost GPU)
    # =================================================================================
    t_s3 = time.perf_counter()
    print("\n" + "=" * 78)
    print("[STAGE 03 — 0.10°] Training Thermal Fire Detection Ensemble (LGB+XGB+CAT)")
    print("=" * 78)

    th_df = pd.read_parquet(in_dir / "thermal_grid_features_010.parquet")
    th_df["ecoregion_code"] = th_df["ecoregion"].astype(str).map(ECO_MAP).fillna(5).astype(np.int8)

    TH_FEATURE_COLS = [
        "hotspot_count", "frp_max", "frp_sum", "frp_mean",
        "t4_max", "t4_mean", "t5_mean", "delta_t_max", "delta_t_mean", "norm_thermal_ratio_max",
        "night_fire_ratio", "viirs_ratio", "conf_mean", "conf_max",
        "unique_sensors", "unique_acq_slots", "treecover2000_mean",
        "prev_1d_hotspots", "prev_2d_hotspots", "prev_3d_hotspots",
        "prev_7d_active_days", "prev_14d_active_days",
        "persistence_24h", "persistence_72h", "persistence_hours",
        "neighbor_fire_count_3x3", "neighbor_active_cells_3x3",
        "forest_ratio", "dense_forest_ratio", "surface_fuel_ratio", "fuel_ratio", "fuel_prob_mean",
        "grid_lat", "grid_lon", "month", "sin_doy", "cos_doy", "ecoregion_code",
    ]
    TH_FEATURE_COLS = [c for c in TH_FEATURE_COLS if c in th_df.columns]

    tr_mask_th = (th_df["year"] <= 2022) & (th_df["gt_real_fire"] != -1)
    va_mask_th = (th_df["year"].isin([2023, 2024])) & (th_df["gt_real_fire"] != -1)
    te_clean_th = (th_df["year"] >= 2025) & (th_df["gt_real_fire"] != -1)
    te_all_th = th_df["year"] >= 2025

    X_tr_th = th_df.loc[tr_mask_th, TH_FEATURE_COLS].astype(np.float32)
    y_tr_th = (th_df.loc[tr_mask_th, "gt_real_fire"] == 1).astype(np.int32).to_numpy()
    X_va_th = th_df.loc[va_mask_th, TH_FEATURE_COLS].astype(np.float32)
    y_va_th = (th_df.loc[va_mask_th, "gt_real_fire"] == 1).astype(np.int32).to_numpy()
    X_te_clean_th = th_df.loc[te_clean_th, TH_FEATURE_COLS].astype(np.float32)
    y_te_clean_th = (th_df.loc[te_clean_th, "gt_real_fire"] == 1).astype(np.int32).to_numpy()
    X_te_all_th = th_df.loc[te_all_th, TH_FEATURE_COLS].astype(np.float32)
    y_te_all_th = (th_df.loc[te_all_th, "gt_real_fire"] == 1).astype(np.int32).to_numpy()

    pos_w_th = float((y_tr_th == 0).sum() / max(1, (y_tr_th == 1).sum()))
    print(f"  Thermal splits: Train={len(X_tr_th):,}, Val={len(X_va_th):,}, TestClean={len(X_te_clean_th):,}, TestAll={len(X_te_all_th):,}")

    th_lgb = lgb.LGBMClassifier(
        n_estimators=700, learning_rate=0.04, num_leaves=63, min_child_samples=40,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        scale_pos_weight=pos_w_th, random_state=42, n_jobs=8, verbose=-1,
    )
    th_lgb.fit(X_tr_th, y_tr_th, eval_set=[(X_va_th, y_va_th)], callbacks=[lgb.early_stopping(50, verbose=False)])

    th_xgb = xgb.XGBClassifier(
        n_estimators=700, learning_rate=0.04, max_depth=6, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        scale_pos_weight=pos_w_th, tree_method="hist", device="cuda",
        eval_metric="aucpr", early_stopping_rounds=50, random_state=42,
    )
    th_xgb.fit(X_tr_th, y_tr_th, eval_set=[(X_va_th, y_va_th)], verbose=False)

    th_cat = CatBoostClassifier(
        iterations=900, depth=6, learning_rate=0.05, l2_leaf_reg=5.0,
        scale_pos_weight=pos_w_th, eval_metric="Logloss", task_type="GPU",
        random_seed=42, verbose=0,
    )
    th_cat.fit(X_tr_th, y_tr_th, eval_set=(X_va_th, y_va_th), early_stopping_rounds=60, verbose=False)

    p_va_l = th_lgb.predict_proba(X_va_th)[:, 1]
    p_va_x = th_xgb.predict_proba(X_va_th)[:, 1]
    p_va_c = th_cat.predict_proba(X_va_th)[:, 1]

    best_w_th = (0.34, 0.33, 0.33)
    best_ap_th = -1.0
    for wl in (0.20, 0.30, 0.40, 0.50):
        for wx in (0.20, 0.30, 0.40):
            wc = round(1.0 - wl - wx, 2)
            if wc < 0.15:
                continue
            ap = float(average_precision_score(y_va_th, wl * p_va_l + wx * p_va_x + wc * p_va_c))
            if ap > best_ap_th:
                best_ap_th = ap
                best_w_th = (wl, wx, wc)

    p_va_raw_th = best_w_th[0] * p_va_l + best_w_th[1] * p_va_x + best_w_th[2] * p_va_c
    th_iso = IsotonicRegression(out_of_bounds="clip")
    th_iso.fit(p_va_raw_th, y_va_th)
    p_va_cal_th = th_iso.predict(p_va_raw_th)
    th_opt_thr = tune_best_f1_threshold(y_va_th, p_va_cal_th)

    def _pred_th(X_in: pd.DataFrame) -> np.ndarray:
        raw = (
            best_w_th[0] * th_lgb.predict_proba(X_in)[:, 1]
            + best_w_th[1] * th_xgb.predict_proba(X_in)[:, 1]
            + best_w_th[2] * th_cat.predict_proba(X_in)[:, 1]
        )
        return np.clip(th_iso.predict(raw), 0.0, 1.0).astype(np.float32)

    p_te_clean_th = _pred_th(X_te_clean_th)
    p_te_all_th = _pred_th(X_te_all_th)

    th_metrics = {
        "stage": "03_thermal_fire_detection_010",
        "resolution_deg": 0.10,
        "feature_cols": TH_FEATURE_COLS,
        "ensemble_weights": {"lgb": best_w_th[0], "xgb": best_w_th[1], "cat": best_w_th[2]},
        "threshold": th_opt_thr,
        "splits": {
            "train_pre2023": int(len(X_tr_th)),
            "val_2023_2024": int(len(X_va_th)),
            "test_2025_2026_clean": int(len(X_te_clean_th)),
            "test_2025_2026_all": int(len(X_te_all_th)),
        },
        "val_metrics": eval_binary(y_va_th, p_va_cal_th, th_opt_thr),
        "test_metrics_clean": eval_binary(y_te_clean_th, p_te_clean_th, th_opt_thr),
        "test_metrics_full_natural": eval_binary(y_te_all_th, p_te_all_th, th_opt_thr),
        "elapsed_seconds": round(time.perf_counter() - t_s3, 2),
    }
    print(
        f"  [Stage 03 Done in {th_metrics['elapsed_seconds']}s] "
        f"Test Clean ROC-AUC={th_metrics['test_metrics_clean']['roc_auc']} "
        f"PR-AUC={th_metrics['test_metrics_clean']['pr_auc']} "
        f"F1={th_metrics['test_metrics_clean']['f1']} | "
        f"Test Full F1={th_metrics['test_metrics_full_natural']['f1']}"
    )

    joblib.dump(
        {
            "lgb": th_lgb,
            "xgb": th_xgb,
            "cat": th_cat,
            "calibrator": th_iso,
            "weights": {"lgb": best_w_th[0], "xgb": best_w_th[1], "cat": best_w_th[2]},
            "feature_cols": TH_FEATURE_COLS,
            "threshold": th_opt_thr,
            "eco_map": ECO_MAP,
            "resolution_deg": 0.10,
        },
        out_root / "models/thermal_fire/thermal_detector_010_prod.joblib",
        compress=3,
    )
    (out_root / "models/thermal_fire/metrics_thermal_010_prod.json").write_text(
        json.dumps(th_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Score all 2023-2026 thermal rows for Stage 05 Fusion
    th_2326 = th_df.loc[th_df["date"] >= pd.Timestamp("2023-01-01")].copy()
    th_2326["thermal_fire_prob"] = _pred_th(th_2326[TH_FEATURE_COLS].astype(np.float32))
    th_for_fusion = th_2326[
        [
            "grid_id", "date", "hotspot_count", "frp_max", "delta_t_max",
            "persistence_24h", "persistence_72h", "persistence_hours",
            "neighbor_fire_count_3x3", "night_fire_ratio", "gt_real_fire", "thermal_fire_prob",
        ]
    ].rename(columns={"date": "issue_date"}).copy()
    del th_df, th_2326, X_tr_th, X_va_th, X_te_clean_th, X_te_all_th
    gc.collect()

    # =================================================================================
    # STAGE 04: WEATHER RISK 0.10° — PyTorch 1D-CNN + BiGRU + Attention + GBDT Stacking
    # =================================================================================
    t_s4 = time.perf_counter()
    print("\n" + "=" * 78)
    print("[STAGE 04 — 0.10°] Hybrid Temporal DL (1D-CNN + BiGRU + Attention) + GBDT")
    print("=" * 78)

    w_df = pd.read_parquet(in_dir / "weather_forecast_grid_features_010.parquet")
    w_df["issue_date"] = pd.to_datetime(w_df["issue_date"])
    w_df["ecoregion_code"] = w_df["ecoregion"].astype(str).map(ECO_MAP).fillna(5).astype(np.int8)
    w_df = w_df.sort_values(["grid_id", "issue_date"]).reset_index(drop=True)

    unique_grids = sorted(w_df["grid_id"].unique().tolist())
    unique_dates = pd.DatetimeIndex(sorted(w_df["issue_date"].unique()))
    n_g = len(unique_grids)
    n_d = len(unique_dates)
    assert len(w_df) == n_g * n_d, f"Expected dense grid {n_g}x{n_d}={n_g*n_d}, got {len(w_df)}"

    # Train/Val/Test day index cutoffs (strictly temporal, ZERO leakage)
    train_day_end = int((unique_dates <= pd.Timestamp("2024-06-30")).sum())
    val_day_end = int((unique_dates <= pd.Timestamp("2025-06-30")).sum())
    print(f"  Grid: {n_g:,} cells x {n_d:,} days = {len(w_df):,} rows | Train days={train_day_end}, Val days={val_day_end-train_day_end}, Test days={n_d-val_day_end}")

    DL_SEQ_FEATURES = [
        "t2m_max", "t2m_mean", "rh_min", "wind_kmh", "ssrd_wm2", "rain_mm", "vpd_mean", "vpd_max_kpa",
        "ffmc", "dmc", "dc", "isi", "bui", "fwi",
        "rain_3d", "rain_sum_7d", "rain_sum_14d", "rain_sum_30d", "consecutive_dry_days", "aridity_index",
        "rain_deficit_7d", "rain_deficit_14d", "rain_deficit_30d",
        "fire_self_1d", "fire_self_3d", "fire_self_7d", "fire_prev_30d",
        "neighbor_3x3_fire_lag1_3d", "neighbor_3x3_fire_lag1_7d",
        "seasonal_fire_climatology", "oni_lag1m", "sin_doy", "cos_doy",
        "forest_ratio", "surface_fuel_ratio", "fuel_prob_mean",
        "elevation_mean", "slope_mean", "population_log",
        "road_density_km_per_km2", "forest_edge_road_density", "road_dist_km",
        "pm2_5_mean", "pm10_mean", "co_ugm3_mean", "aod_mean", "pm25_pm10_ratio", "cams_smoke_index",
    ]
    DL_SEQ_FEATURES = [c for c in DL_SEQ_FEATURES if c in w_df.columns]
    n_dl_f = len(DL_SEQ_FEATURES)
    seq_len = 14

    # Build contiguous (n_g, n_d, n_dl_f) float32 tensor in RAM (~700 MB) and fit scaler STRICTLY on Train days!
    raw_seq = w_df[DL_SEQ_FEATURES].to_numpy(dtype=np.float32).reshape(n_g, n_d, n_dl_f)
    tr_slice = raw_seq[:, :train_day_end, :]
    feat_mean = tr_slice.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    feat_std = tr_slice.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    feat_std = np.where(feat_std < 1e-5, 1.0, feat_std).astype(np.float32)

    norm_seq = np.clip((raw_seq - feat_mean) / feat_std, -8.0, 8.0).astype(np.float32)
    del raw_seq, tr_slice
    gc.collect()

    # Edge-replicate left pad of (seq_len - 1) days so day t window is strictly [t-13 .. t] (zero future lookahead)
    pad_left = np.repeat(norm_seq[:, :1, :], seq_len - 1, axis=1)
    seq_padded = np.concatenate([pad_left, norm_seq], axis=1)  # (n_g, n_d + 13, n_dl_f)
    del pad_left, norm_seq
    gc.collect()

    y_seq_all = w_df[["target_fire_24h", "target_fire_48h", "target_fire_72h"]].to_numpy(dtype=np.float32).reshape(n_g, n_d, 3)

    class GridSequenceDataset(Dataset):
        def __init__(self, x_pad: np.ndarray, y_mat: np.ndarray, day_start: int, day_end: int) -> None:
            self.x_pad = x_pad
            self.y_mat = y_mat
            self.n_grids = x_pad.shape[0]
            self.day_start = day_start
            self.n_days = day_end - day_start

        def __len__(self) -> int:
            return self.n_grids * self.n_days

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            gi = idx // self.n_days
            dt = self.day_start + (idx % self.n_days)
            return torch.from_numpy(self.x_pad[gi, dt : dt + seq_len]), torch.from_numpy(self.y_mat[gi, dt])

    class TemporalFireCNNBiGRUAttn(nn.Module):
        """1D-CNN + BiGRU + Additive Temporal Attention for 14-day multi-horizon wildfire forecasting."""

        def __init__(self, in_features: int, conv_ch: int = 96, gru_hidden: int = 96, dropout: float = 0.15) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(in_features, conv_ch, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm1d(conv_ch)
            self.conv2 = nn.Conv1d(conv_ch, conv_ch, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(conv_ch)
            self.drop = nn.Dropout(dropout)
            self.bigru = nn.GRU(
                input_size=conv_ch,
                hidden_size=gru_hidden,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            gru_out = gru_hidden * 2
            self.attn_fc = nn.Sequential(
                nn.Linear(gru_out, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
            )
            self.head = nn.Sequential(
                nn.LayerNorm(gru_out * 2),
                nn.Linear(gru_out * 2, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 3),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T=14, F)
            xc = x.transpose(1, 2)  # (B, F, T)
            h1 = F.gelu(self.bn1(self.conv1(xc)))
            h2 = F.gelu(self.bn2(self.conv2(self.drop(h1))) + h1)
            seq_h, _ = self.bigru(h2.transpose(1, 2))  # (B, T, 2*H)
            attn_w = torch.softmax(self.attn_fc(seq_h), dim=1)  # (B, T, 1)
            ctx = (seq_h * attn_w).sum(dim=1)  # (B, 2*H)
            last_h = seq_h[:, -1, :]
            return self.head(torch.cat([ctx, last_h], dim=-1))

    class AsymmetricFocalBCE(nn.Module):
        """Asymmetric Focal Loss tailored for severe class imbalance (~2-5% natural fire prevalence)."""

        def __init__(self, gamma_neg: float = 2.0, gamma_pos: float = 0.0, pos_weight: float = 3.0) -> None:
            super().__init__()
            self.gamma_neg = gamma_neg
            self.gamma_pos = gamma_pos
            self.pos_weight = pos_weight

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            probs = torch.sigmoid(logits)
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            pt = torch.where(targets > 0.5, probs, 1.0 - probs)
            gamma = torch.where(targets > 0.5, self.gamma_pos, self.gamma_neg)
            w_cls = torch.where(targets > 0.5, self.pos_weight, 1.0)
            loss = w_cls * ((1.0 - pt).clamp(min=1e-6) ** gamma) * bce
            return loss.mean()

    t_dl = time.perf_counter()
    train_ds = GridSequenceDataset(seq_padded, y_seq_all, 0, train_day_end)
    val_ds = GridSequenceDataset(seq_padded, y_seq_all, train_day_end, val_day_end)
    train_loader = DataLoader(train_ds, batch_size=dl_batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=dl_batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)

    dl_model = TemporalFireCNNBiGRUAttn(in_features=n_dl_f, conv_ch=96, gru_hidden=96, dropout=0.15).to(device)
    criterion = AsymmetricFocalBCE(gamma_neg=2.0, gamma_pos=0.0, pos_weight=3.0)
    optimizer = torch.optim.AdamW(dl_model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=dl_epochs, eta_min=1e-4)
    scaler_amp = torch.amp.GradScaler("cuda")

    best_val_ap = -1.0
    best_state = None
    for epoch in range(1, dl_epochs + 1):
        dl_model.train()
        tr_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = dl_model(xb)
                loss = criterion(logits, yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(dl_model.parameters(), 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
            tr_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Evaluate on natural Val
        dl_model.eval()
        val_preds_list = []
        with torch.no_grad():
            for xb, _ in val_loader:
                xb = xb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pr = torch.sigmoid(dl_model(xb)).float().cpu().numpy()
                val_preds_list.append(pr)
        val_preds = np.concatenate(val_preds_list, axis=0)
        y_val_flat = y_seq_all[:, train_day_end:val_day_end, :].reshape(-1, 3)
        aps = [float(average_precision_score(y_val_flat[:, h], val_preds[:, h])) for h in range(3)]
        aucs = [float(roc_auc_score(y_val_flat[:, h], val_preds[:, h])) for h in range(3)]
        mean_ap = float(np.mean(aps))
        print(
            f"  [DL Epoch {epoch:02d}/{dl_epochs}] loss={tr_loss/max(1,n_batches):.4f} "
            f"Val PR-AUC(24/48/72)={[round(a,4) for a in aps]} ROC-AUC={[round(a,4) for a in aucs]} ({time.perf_counter()-t_dl:.1f}s)"
        )
        if mean_ap > best_val_ap:
            best_val_ap = mean_ap
            best_state = {k: v.detach().cpu().clone() for k, v in dl_model.state_dict().items()}

    assert best_state is not None
    dl_model.load_state_dict(best_state)
    dl_model.eval()

    # Predict DL probabilities for ALL 3,946,509 rows (strictly ordered by grid_id, issue_date!)
    full_ds = GridSequenceDataset(seq_padded, y_seq_all, 0, n_d)
    full_loader = DataLoader(full_ds, batch_size=dl_batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)
    all_dl_probs_list = []
    with torch.no_grad():
        for xb, _ in full_loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                all_dl_probs_list.append(torch.sigmoid(dl_model(xb)).float().cpu().numpy())
    all_dl_raw = np.concatenate(all_dl_probs_list, axis=0)  # (n_g * n_d, 3)

    # Fit per-horizon Isotonic calibrators STRICTLY on Val for standalone DL outputs
    is_tr_w = (w_df["split"] == "train").to_numpy()
    is_va_w = (w_df["split"] == "val").to_numpy()
    is_te_w = (w_df["split"] == "test").to_numpy()

    dl_calibrators = {}
    dl_standalone_metrics = {}
    for h_idx, h_name in enumerate(("24h", "48h", "72h")):
        tgt_col = f"target_fire_{h_name}"
        y_va_h = w_df.loc[is_va_w, tgt_col].to_numpy(dtype=np.int32)
        y_te_h = w_df.loc[is_te_w, tgt_col].to_numpy(dtype=np.int32)
        iso_dl = IsotonicRegression(out_of_bounds="clip")
        iso_dl.fit(all_dl_raw[is_va_w, h_idx], y_va_h)
        p_all_cal = np.clip(iso_dl.predict(all_dl_raw[:, h_idx]), 0.0, 1.0).astype(np.float32)
        w_df[f"dl_temporal_risk_{h_name}"] = p_all_cal
        dl_calibrators[h_name] = iso_dl
        th_dl = tune_best_f1_threshold(y_va_h, p_all_cal[is_va_w])
        dl_standalone_metrics[h_name] = {
            "val": eval_binary(y_va_h, p_all_cal[is_va_w], th_dl),
            "test": eval_binary(y_te_h, p_all_cal[is_te_w], th_dl),
        }
        print(
            f"  [DL Standalone {h_name}] Test ROC-AUC={dl_standalone_metrics[h_name]['test']['roc_auc']} "
            f"PR-AUC={dl_standalone_metrics[h_name]['test']['pr_auc']} F1={dl_standalone_metrics[h_name]['test']['f1']}"
        )

    torch.save(
        {
            "arch": "TemporalFireCNNBiGRUAttn",
            "seq_len": seq_len,
            "in_features": n_dl_f,
            "feature_cols": DL_SEQ_FEATURES,
            "scaler_mean": feat_mean,
            "scaler_std": feat_std,
            "state_dict": best_state,
            "dl_standalone_metrics": dl_standalone_metrics,
        },
        out_root / "models/weather_risk/weather_temporal_dl_010.pt",
    )
    del seq_padded, y_seq_all, all_dl_raw, dl_model, train_loader, val_loader, full_loader
    torch.cuda.empty_cache()
    gc.collect()

    # ------------------------------------------------------------------ Part B2: GBDT + DL Stacking
    EXCLUDE_W_COLS = {
        "grid_id", "issue_date", "year", "split", "ecoregion",
        "target_fire_24h", "target_fire_48h", "target_fire_72h",
        "dl_temporal_risk_24h", "dl_temporal_risk_48h", "dl_temporal_risk_72h",
    }
    W_TAB_FEATURES = [c for c in w_df.columns if c not in EXCLUDE_W_COLS and pd.api.types.is_numeric_dtype(w_df[c])]
    print(f"  Stage 04 Tabular Features ({len(W_TAB_FEATURES)} cols) + Val-level Stacking with Temporal DL")

    X_tr_w = w_df.loc[is_tr_w, W_TAB_FEATURES].astype(np.float32)
    X_va_w = w_df.loc[is_va_w, W_TAB_FEATURES].astype(np.float32)
    X_te_w = w_df.loc[is_te_w, W_TAB_FEATURES].astype(np.float32)

    weather_models_bundle: dict[str, Any] = {
        "resolution_deg": 0.10,
        "feature_cols": W_TAB_FEATURES,
        "dl_seq_features": DL_SEQ_FEATURES,
        "eco_map": ECO_MAP,
        "horizons": {},
    }
    weather_metrics_report: dict[str, Any] = {
        "stage": "04_weather_risk_forecasting_010",
        "resolution_deg": 0.10,
        "n_tabular_features": len(W_TAB_FEATURES),
        "n_dl_seq_features": len(DL_SEQ_FEATURES),
        "dl_seq_len": seq_len,
        "splits": {"train": int(is_tr_w.sum()), "val": int(is_va_w.sum()), "test": int(is_te_w.sum())},
        "dl_standalone": dl_standalone_metrics,
        "horizons": {},
    }

    for h_name in ("24h", "48h", "72h"):
        t_h = time.perf_counter()
        tgt_col = f"target_fire_{h_name}"
        y_tr_h = w_df.loc[is_tr_w, tgt_col].to_numpy(dtype=np.int32)
        y_va_h = w_df.loc[is_va_w, tgt_col].to_numpy(dtype=np.int32)
        y_te_h = w_df.loc[is_te_w, tgt_col].to_numpy(dtype=np.int32)

        spw = min(20.0, float((y_tr_h == 0).sum() / max(1, (y_tr_h == 1).sum())))

        m_lgb = lgb.LGBMClassifier(
            n_estimators=750, learning_rate=0.04, num_leaves=63, min_child_samples=80,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0,
            scale_pos_weight=spw, random_state=42, n_jobs=8, verbose=-1,
        )
        m_lgb.fit(X_tr_w, y_tr_h, eval_set=[(X_va_w, y_va_h)], callbacks=[lgb.early_stopping(50, verbose=False)])

        m_xgb = xgb.XGBClassifier(
            n_estimators=750, learning_rate=0.04, max_depth=6, min_child_weight=20,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0,
            scale_pos_weight=spw, tree_method="hist", device="cuda",
            eval_metric="aucpr", early_stopping_rounds=50, random_state=42,
        )
        m_xgb.fit(X_tr_w, y_tr_h, eval_set=[(X_va_w, y_va_h)], verbose=False)

        m_cat = CatBoostClassifier(
            iterations=900, depth=6, learning_rate=0.05, l2_leaf_reg=6.0,
            scale_pos_weight=spw, eval_metric="Logloss", task_type="GPU",
            random_seed=42, verbose=0,
        )
        m_cat.fit(X_tr_w, y_tr_h, eval_set=(X_va_w, y_va_h), early_stopping_rounds=60, verbose=False)

        # Predict on Val & Test
        p_va_l = m_lgb.predict_proba(X_va_w)[:, 1]
        p_va_x = m_xgb.predict_proba(X_va_w)[:, 1]
        p_va_c = m_cat.predict_proba(X_va_w)[:, 1]
        p_va_d = w_df.loc[is_va_w, f"dl_temporal_risk_{h_name}"].to_numpy(dtype=np.float64)

        p_te_l = m_lgb.predict_proba(X_te_w)[:, 1]
        p_te_x = m_xgb.predict_proba(X_te_w)[:, 1]
        p_te_c = m_cat.predict_proba(X_te_w)[:, 1]
        p_te_d = w_df.loc[is_te_w, f"dl_temporal_risk_{h_name}"].to_numpy(dtype=np.float64)

        # Optimize convex Stacking weights (LGB, XGB, CAT, Temporal-DL) STRICTLY on Val PR-AUC
        best_w = (0.30, 0.30, 0.25, 0.15)
        best_ap = -1.0
        for wd in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30):
            rem = round(1.0 - wd, 2)
            for wl_f in (0.25, 0.35, 0.45):
                for wx_f in (0.25, 0.35, 0.45):
                    wc_f = round(1.0 - wl_f - wx_f, 2)
                    if wc_f < 0.15:
                        continue
                    wl, wx, wc = round(rem * wl_f, 4), round(rem * wx_f, 4), round(rem * wc_f, 4)
                    blend_v = wl * p_va_l + wx * p_va_x + wc * p_va_c + wd * p_va_d
                    ap = float(average_precision_score(y_va_h, blend_v))
                    if ap > best_ap:
                        best_ap = ap
                        best_w = (wl, wx, wc, wd)

        p_va_blend = best_w[0] * p_va_l + best_w[1] * p_va_x + best_w[2] * p_va_c + best_w[3] * p_va_d
        p_te_blend = best_w[0] * p_te_l + best_w[1] * p_te_x + best_w[2] * p_te_c + best_w[3] * p_te_d

        iso_w = IsotonicRegression(out_of_bounds="clip")
        iso_w.fit(p_va_blend, y_va_h)
        p_va_cal = np.clip(iso_w.predict(p_va_blend), 0.0, 1.0).astype(np.float32)
        p_te_cal = np.clip(iso_w.predict(p_te_blend), 0.0, 1.0).astype(np.float32)
        th_w = tune_best_f1_threshold(y_va_h, p_va_cal)

        # Also score Train rows for Stage 05 Fusion input (using chunked inference to keep RAM low)
        p_tr_blend = (
            best_w[0] * m_lgb.predict_proba(X_tr_w)[:, 1]
            + best_w[1] * m_xgb.predict_proba(X_tr_w)[:, 1]
            + best_w[2] * m_cat.predict_proba(X_tr_w)[:, 1]
            + best_w[3] * w_df.loc[is_tr_w, f"dl_temporal_risk_{h_name}"].to_numpy(dtype=np.float64)
        )
        p_tr_cal = np.clip(iso_w.predict(p_tr_blend), 0.0, 1.0).astype(np.float32)

        full_p = np.zeros(len(w_df), dtype=np.float32)
        full_p[is_tr_w] = p_tr_cal
        full_p[is_va_w] = p_va_cal
        full_p[is_te_w] = p_te_cal
        w_df[f"weather_risk_{h_name}"] = full_p

        # Report GBDT-only vs Hybrid (GBDT + Temporal DL) on Test
        p_va_gbdt_only = (p_va_l + p_va_x + p_va_c) / 3.0
        p_te_gbdt_only = (p_te_l + p_te_x + p_te_c) / 3.0
        iso_g = IsotonicRegression(out_of_bounds="clip").fit(p_va_gbdt_only, y_va_h)
        p_te_gbdt_cal = np.clip(iso_g.predict(p_te_gbdt_only), 0.0, 1.0)
        th_g = tune_best_f1_threshold(y_va_h, np.clip(iso_g.predict(p_va_gbdt_only), 0.0, 1.0))

        m_val_h = eval_binary(y_va_h, p_va_cal, th_w)
        m_te_h = eval_binary(y_te_h, p_te_cal, th_w)
        m_te_g = eval_binary(y_te_h, p_te_gbdt_cal, th_g)
        print(
            f"  [Stage 04 {h_name} in {time.perf_counter()-t_h:.1f}s] weights(LGB/XGB/CAT/DL)={best_w} | "
            f"GBDT-Only Test ROC={m_te_g['roc_auc']} PR={m_te_g['pr_auc']} F1={m_te_g['f1']} | "
            f"Hybrid DL+GBDT Test ROC={m_te_h['roc_auc']} PR={m_te_h['pr_auc']} F1={m_te_h['f1']} ECE={m_te_h['ece']}"
        )

        weather_models_bundle["horizons"][h_name] = {
            "lgb": m_lgb,
            "xgb": m_xgb,
            "cat": m_cat,
            "calibrator": iso_w,
            "dl_calibrator": dl_calibrators[h_name],
            "weights": {"lgb": best_w[0], "xgb": best_w[1], "cat": best_w[2], "dl": best_w[3]},
            "threshold": th_w,
        }
        weather_metrics_report["horizons"][h_name] = {
            "weights": {"lgb": best_w[0], "xgb": best_w[1], "cat": best_w[2], "dl": best_w[3]},
            "threshold": th_w,
            "val_metrics": m_val_h,
            "test_metrics_hybrid_dl_gbdt": m_te_h,
            "test_metrics_gbdt_only": m_te_g,
            "test_metrics_dl_only": dl_standalone_metrics[h_name]["test"],
        }

    weather_metrics_report["elapsed_seconds"] = round(time.perf_counter() - t_s4, 2)
    joblib.dump(weather_models_bundle, out_root / "models/weather_risk/weather_forecaster_010_prod.joblib", compress=3)
    (out_root / "models/weather_risk/metrics_weather_010_prod.json").write_text(
        json.dumps(weather_metrics_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    del X_tr_w, X_va_w, X_te_w, weather_models_bundle
    gc.collect()

    # =================================================================================
    # STAGE 05: MULTIMODAL FUSION 0.10° + PHYSICAL GATES + CONFORMAL UNCERTAINTY
    # =================================================================================
    t_s5 = time.perf_counter()
    print("\n" + "=" * 78)
    print("[STAGE 05 — 0.10°] Multimodal Fusion + Physical Gates + Conformal + Backtest")
    print("=" * 78)

    oot = w_df.merge(th_for_fusion, on=["grid_id", "issue_date"], how="left")
    del w_df, th_for_fusion
    gc.collect()

    zero_fill_cols = [
        "hotspot_count", "frp_max", "delta_t_max", "persistence_24h", "persistence_72h",
        "persistence_hours", "neighbor_fire_count_3x3", "night_fire_ratio", "thermal_fire_prob",
    ]
    for c in zero_fill_cols:
        oot[c] = oot[c].fillna(0.0).astype(np.float32)
    oot["gt_real_fire"] = oot["gt_real_fire"].fillna(0).astype(np.int8)
    oot["gt_active_wildfire"] = (oot["gt_real_fire"] == 1).astype(np.int8)
    oot["gt_active_uncertain"] = (oot["gt_real_fire"] == -1).astype(np.int8)
    oot["forest_prob"] = oot["fuel_prob_mean"].astype(np.float32)

    # Learn Persistent Industrial / Agricultural Heat Mask STRICTLY on Train (<= 2024-06-30) + regions_vn.yaml
    regions_cfg = yaml.safe_load((in_dir / "regions_vn.yaml").read_text(encoding="utf-8")) or {}
    neg_sources = regions_cfg.get("confirmed_negative_sources", [])

    df_tr_only = oot.loc[oot["split"] == "train"]
    heat_penalty_map: dict[str, float] = {}
    for gid, grp in df_tr_only.groupby("grid_id", sort=False):
        gid_s = str(gid)
        la = float(grp["lat_center"].iloc[0])
        lo = float(grp["lon_center"].iloc[0])

        yaml_pen = 0.0
        for src in neg_sources:
            dist_km = math.hypot((la - float(src["lat"])) * 111.0, (lo - float(src["lon"])) * 105.0)
            if dist_km <= max(float(src.get("radius_km", 8.0)), 8.0):
                yaml_pen = 0.65
                break

        hs = grp["hotspot_count"].to_numpy() > 0
        n_hs = int(hs.sum())
        if n_hs == 0:
            heat_penalty_map[gid_s] = round(yaml_pen, 4)
            continue

        wet_or_lowfuel = (
            (grp["rain_mm"].to_numpy() >= 5.0)
            | (grp["ffmc"].to_numpy() < 75.0)
            | (grp["forest_prob"].to_numpy() < 0.30)
        )
        no_real = grp["gt_active_wildfire"].to_numpy() == 0
        wet_fp_hs = int((hs & wet_or_lowfuel & no_real).sum())
        total_fp_hs = int((hs & no_real).sum())
        real_days = int((grp["gt_active_wildfire"].to_numpy() == 1).sum())

        data_pen = 0.0
        if real_days <= 1 and wet_fp_hs >= 5:
            data_pen = min(0.75, 0.35 + 0.55 * (wet_fp_hs / (n_hs + 5.0)))
        elif real_days <= 2 and total_fp_hs >= 12 and (total_fp_hs / (n_hs + 5.0)) >= 0.70:
            data_pen = min(0.65, 0.30 + 0.45 * (total_fp_hs / (n_hs + 5.0)))

        heat_penalty_map[gid_s] = round(float(max(yaml_pen, data_pen)), 4)

    n_penalized_cells = sum(1 for v in heat_penalty_map.values() if v > 0.0)
    print(f"  Learned Industrial/Agro Heat Mask on Train only: {n_penalized_cells:,} penalized 0.10° cells.")

    # Tier 1 + Tier 2 Real-Data Context Features
    fp_arr = oot["forest_prob"].to_numpy(dtype=np.float32)
    elig_arr = oot["is_forest_eligible"].to_numpy(dtype=bool)
    oot["tier1_fuel_gate"] = np.where(
        (fp_arr < 0.15) | (~elig_arr),
        0.0,
        np.where(fp_arr < 0.30, 0.25 + 0.75 * ((fp_arr - 0.15) / 0.15), 1.0),
    ).astype(np.float32)
    oot["industrial_heat_penalty"] = oot["grid_id"].astype(str).map(heat_penalty_map).fillna(0.0).astype(np.float32)
    oot["rain_suppressed_flag"] = ((oot["rain_mm"] >= 12.0) | (oot["ffmc"] < 72.0)).astype(np.float32)
    oot["thermal_x_gate"] = (oot["thermal_fire_prob"] * oot["tier1_fuel_gate"]).astype(np.float32)
    oot["thermal_x_fwi"] = (oot["thermal_fire_prob"] * np.tanh(oot["fwi"] / 8.0)).astype(np.float32)
    oot["thermal_x_vpd"] = (oot["thermal_fire_prob"] * np.tanh(oot["vpd_max_kpa"] / 2.5)).astype(np.float32)
    oot["thermal_clean_score"] = (
        oot["thermal_fire_prob"] * oot["tier1_fuel_gate"] * (1.0 - 0.60 * oot["industrial_heat_penalty"])
    ).astype(np.float32)
    oot["weather24_x_gate"] = (oot["weather_risk_24h"] * oot["tier1_fuel_gate"]).astype(np.float32)
    oot["weather48_x_gate"] = (oot["weather_risk_48h"] * oot["tier1_fuel_gate"]).astype(np.float32)
    oot["weather72_x_gate"] = (oot["weather_risk_72h"] * oot["tier1_fuel_gate"]).astype(np.float32)
    oot["dl24_x_gate"] = (oot["dl_temporal_risk_24h"] * oot["tier1_fuel_gate"]).astype(np.float32)
    oot["cams_x_thermal"] = (np.clip(oot["cams_smoke_index"], 0.0, 10.0) * oot["thermal_fire_prob"]).astype(np.float32)

    def apply_physical_gates(probs: np.ndarray, df_in: pd.DataFrame, channel_type: str) -> np.ndarray:
        p = np.clip(probs.astype(np.float64), 0.0, 1.0)
        fp = df_in["forest_prob"].to_numpy(dtype=np.float64)
        el = df_in["is_forest_eligible"].to_numpy(dtype=bool)
        rain = df_in["rain_mm"].to_numpy(dtype=np.float64)
        ffmc = df_in["ffmc"].to_numpy(dtype=np.float64)
        ipen = df_in["industrial_heat_penalty"].to_numpy(dtype=np.float64)

        fuel_mult = np.where((fp < 0.15) | (~el), 0.0, np.where(fp < 0.30, 0.25 + 0.75 * ((fp - 0.15) / 0.15), 1.0))
        if channel_type == "active":
            rain_mult = np.where(rain >= 12.0, 0.12, np.where(ffmc < 72.0, 0.40, 1.0))
            heat_mult = np.clip(1.0 - 0.60 * ipen, 0.20, 1.0)
        elif channel_type == "24h":
            rain_mult = np.where(rain >= 12.0, 0.25, np.where(ffmc < 72.0, 0.55, 1.0))
            heat_mult = np.clip(1.0 - 0.25 * ipen, 0.65, 1.0)
        else:
            rain_mult = np.where(rain >= 12.0, 0.45, np.where(ffmc < 72.0, 0.75, 1.0))
            heat_mult = np.clip(1.0 - 0.15 * ipen, 0.75, 1.0)
        return np.clip(p * fuel_mult * rain_mult * heat_mult, 0.0, 1.0).astype(np.float32)

    ACTIVE_SPEC = [
        ("tier1_fuel_gate", 1), ("industrial_heat_penalty", -1), ("rain_suppressed_flag", -1),
        ("thermal_clean_score", 1), ("forest_prob", 1), ("fuel_ratio", 1),
        ("thermal_fire_prob", 1), ("thermal_x_gate", 1), ("thermal_x_fwi", 1), ("thermal_x_vpd", 1),
        ("cams_x_thermal", 1), ("weather_risk_24h", 1), ("dl_temporal_risk_24h", 1),
        ("hotspot_count", 1), ("frp_max", 1), ("delta_t_max", 1),
        ("persistence_24h", 1), ("persistence_72h", 1), ("persistence_hours", 1),
        ("neighbor_fire_count_3x3", 1), ("neighbor_3x3_fire_lag1_3d", 1),
        ("vpd_max_kpa", 1), ("vpd_mean_7d", 1), ("vpd_x_fuel", 1),
        ("fwi", 1), ("fwi_max_7d", 1), ("ffmc", 1), ("ffmc_mean_7d", 1), ("dmc_mean_14d", 1), ("dc_mean_14d", 1),
        ("t2m_max", 1), ("rh_min", -1), ("rain_mm", -1), ("rain_sum_7d", -1), ("rain_deficit_14d", 1),
        ("consecutive_dry_days", 1), ("forest_edge_road_density", 1),
        ("pm2_5_mean", 0), ("co_ugm3_mean", 0), ("aod_mean", 0), ("cams_smoke_index", 1),
        ("night_fire_ratio", 0), ("cloud_obscured", 0),
    ]

    FORECAST_SPEC = [
        ("tier1_fuel_gate", 1), ("industrial_heat_penalty", -1), ("rain_suppressed_flag", -1),
        ("forest_prob", 1), ("forest_ratio", 1), ("surface_fuel_ratio", 1), ("fuel_ratio", 1),
        ("weather_risk_24h", 1), ("weather_risk_48h", 1), ("weather_risk_72h", 1),
        ("dl_temporal_risk_24h", 1), ("dl_temporal_risk_48h", 1), ("dl_temporal_risk_72h", 1),
        ("weather24_x_gate", 1), ("weather48_x_gate", 1), ("weather72_x_gate", 1), ("dl24_x_gate", 1),
        ("thermal_fire_prob", 1), ("hotspot_count", 1), ("persistence_24h", 1), ("persistence_72h", 1),
        ("neighbor_fire_count_3x3", 1), ("neighbor_3x3_fire_lag1_3d", 1), ("neighbor_3x3_fire_lag1_7d", 1),
        ("fire_momentum_3d_vs_30d", 1), ("vpd_max_kpa", 1), ("vpd_mean_7d", 1), ("vpd_max_7d", 1),
        ("vpd_x_fuel", 1), ("fwi_x_fuel", 1), ("vpd_x_dry_days", 1),
        ("fwi", 1), ("fwi_mean_7d", 1), ("fwi_max_7d", 1), ("fwi_mean_14d", 1),
        ("ffmc", 1), ("ffmc_mean_7d", 1), ("dmc", 1), ("dc", 1),
        ("t2m_max", 1), ("t2m_max_7d", 1), ("rh_min", -1), ("wind_kmh", 1),
        ("rain_mm", -1), ("rain_sum_7d", -1), ("rain_sum_14d", -1), ("rain_sum_30d", -1),
        ("rain_deficit_7d", 1), ("rain_deficit_14d", 1), ("rain_deficit_30d", 1),
        ("consecutive_dry_days", 1), ("aridity_index", 1), ("seasonal_fire_climatology", 1),
        ("oni_lag1m", 0), ("sin_doy", 0), ("cos_doy", 0),
        ("forest_edge_road_density", 1), ("road_edge_x_vpd", 1), ("population_log", 0),
        ("pm2_5_mean", 0), ("aod_mean", 0), ("cams_smoke_index", 1), ("pm2_5_anom_7d", 0),
    ]

    # Build sparse 0.10° 3x3 Queen-8 adjacency matrix for fast Event-Window 3x3 / ±24h evaluation
    gid_to_i = {g: i for i, g in enumerate(unique_grids)}
    ci_map = {}
    ci_list = []
    for i, g in enumerate(unique_grids):
        parts = g.split("_")
        li, lo_i = int(parts[2]), int(parts[3])
        ci_map[(li, lo_i)] = i
        ci_list.append((li, lo_i))
    ar, ac = [], []
    for i, (li, lo_i) in enumerate(ci_list):
        for dl in (-10, 0, 10):
            for do in (-10, 0, 10):
                j = ci_map.get((li + dl, lo_i + do))
                if j is not None:
                    ar.append(i)
                    ac.append(j)
    adj_3x3_incl_self = csr_matrix((np.ones(len(ar), dtype=np.float32), (ar, ac)), shape=(n_g, n_g))

    def eval_event_window_3x3(
        df_te: pd.DataFrame,
        y_true_col: str,
        y_pred_bin: np.ndarray,
        uncertain_mask: np.ndarray | None = None,
        forest_only: bool = False,
    ) -> dict[str, Any]:
        """Vectorized Event-Window 3x3 (±0.10°) & ±24h operational evaluation on Test OOT."""
        sub = df_te[["issue_date", "grid_id", y_true_col, "forest_prob"]].copy()
        sub["_pred"] = y_pred_bin.astype(np.int8)
        sub["_unc"] = uncertain_mask.astype(np.int8) if uncertain_mask is not None else np.int8(0)
        if forest_only:
            fmask = (sub["forest_prob"] >= 0.30).to_numpy()
            sub.loc[~fmask, y_true_col] = 0
            sub.loc[~fmask, "_pred"] = 0

        te_days = pd.DatetimeIndex(sorted(sub["issue_date"].unique()))
        Y = sub.pivot(index="issue_date", columns="grid_id", values=y_true_col).reindex(index=te_days, columns=unique_grids).fillna(0).to_numpy(dtype=np.float32)
        P = sub.pivot(index="issue_date", columns="grid_id", values="_pred").reindex(index=te_days, columns=unique_grids).fillna(0).to_numpy(dtype=np.float32)
        U = sub.pivot(index="issue_date", columns="grid_id", values="_unc").reindex(index=te_days, columns=unique_grids).fillna(0).to_numpy(dtype=np.float32)

        # Dilate spatially (3x3 Queen-8 including self) and temporally (±1 day)
        def _dilate(M: np.ndarray) -> np.ndarray:
            sp = (M @ adj_3x3_incl_self.T) > 0
            out = sp.copy()
            out[1:] |= sp[:-1]
            out[:-1] |= sp[1:]
            return out

        P_dil = _dilate(P)
        Y_dil = _dilate(Y)
        Y_or_U_dil = _dilate(((Y > 0) | (U > 0)).astype(np.float32))

        pos_mask = Y > 0
        pred_mask = P > 0
        tp_rec = int((pos_mask & P_dil).sum())
        tot_pos = int(pos_mask.sum())
        tp_prec = int((pred_mask & Y_or_U_dil).sum())
        tot_pred = int(pred_mask.sum())

        rec = tp_rec / max(1, tot_pos)
        prec = tp_prec / max(1, tot_pred)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return {
            "event_recall_3x3_24h": round(float(rec), 5),
            "event_precision_3x3_24h": round(float(prec), 5),
            "event_f1_3x3_24h": round(float(f1), 5),
            "false_alert_share_3x3": round(float(1.0 - prec), 5),
            "avg_alerts_per_day": round(float(tot_pred / max(1, len(te_days))), 2),
            "total_positives": tot_pos,
            "total_alerts": tot_pred,
        }

    is_tr_f = (oot["split"] == "train").to_numpy()
    is_va_f = (oot["split"] == "val").to_numpy()
    is_te_f = (oot["split"] == "test").to_numpy()
    df_tr_f = oot.loc[is_tr_f].reset_index(drop=True)
    df_va_f = oot.loc[is_va_f].reset_index(drop=True)
    df_te_f = oot.loc[is_te_f].reset_index(drop=True)

    def train_fusion_channel(
        name: str,
        target_col: str,
        feat_spec: list[tuple[str, int]],
        channel_type: str,
        exclude_uncertain: bool = False,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        t_ch = time.perf_counter()
        valid_spec = [(c, m) for c, m in feat_spec if c in oot.columns]
        f_cols = [c for c, _ in valid_spec]
        mono = [m for _, m in valid_spec]

        tr_sub = df_tr_f.loc[df_tr_f["gt_active_uncertain"] == 0] if exclude_uncertain else df_tr_f
        va_sub = df_va_f.loc[df_va_f["gt_active_uncertain"] == 0] if exclude_uncertain else df_va_f

        X_tr = tr_sub[f_cols].astype(np.float32)
        y_tr = tr_sub[target_col].to_numpy(dtype=np.int32)
        X_va = va_sub[f_cols].astype(np.float32)
        y_va = va_sub[target_col].to_numpy(dtype=np.int32)
        X_te = df_te_f[f_cols].astype(np.float32)
        y_te = df_te_f[target_col].to_numpy(dtype=np.int32)

        spw = min(20.0, float((y_tr == 0).sum() / max(1, (y_tr == 1).sum())))

        lgbm_m = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.04, num_leaves=47, min_child_samples=100,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=4.0,
            monotone_constraints=mono, scale_pos_weight=spw,
            random_state=42, n_jobs=8, verbose=-1,
        )
        lgbm_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])

        cat_m = CatBoostClassifier(
            iterations=700, depth=6, learning_rate=0.05, l2_leaf_reg=6.0,
            scale_pos_weight=spw, eval_metric="Logloss", task_type="GPU",
            random_seed=42, verbose=0,
        )
        cat_m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_te_s = scaler.transform(X_te)
        lr_m = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced")
        lr_m.fit(X_tr_s, y_tr)

        pv_l = lgbm_m.predict_proba(X_va)[:, 1]
        pv_c = cat_m.predict_proba(X_va)[:, 1]
        pv_r = lr_m.predict_proba(X_va_s)[:, 1]

        pt_l = lgbm_m.predict_proba(X_te)[:, 1]
        pt_c = cat_m.predict_proba(X_te)[:, 1]
        pt_r = lr_m.predict_proba(X_te_s)[:, 1]

        # Blend weights tuned on Val PR-AUC
        wl, wc, wr = 0.45, 0.45, 0.10
        best_ap = -1.0
        for cand in [(0.50, 0.40, 0.10), (0.40, 0.50, 0.10), (0.35, 0.55, 0.10), (0.55, 0.35, 0.10), (0.45, 0.40, 0.15)]:
            p_raw = cand[0] * pv_l + cand[1] * pv_c + cand[2] * pv_r
            p_g = apply_physical_gates(p_raw, va_sub, channel_type)
            ap = float(average_precision_score(y_va, p_g))
            if ap > best_ap:
                best_ap = ap
                wl, wc, wr = cand

        pv_phys = apply_physical_gates(wl * pv_l + wc * pv_c + wr * pv_r, va_sub, channel_type)
        pt_phys = apply_physical_gates(wl * pt_l + wc * pt_c + wr * pt_r, df_te_f, channel_type)

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(pv_phys, y_va)

        hard_va = (va_sub["forest_prob"].to_numpy() >= 0.15) & (va_sub["is_forest_eligible"].to_numpy(dtype=bool))
        hard_te = (df_te_f["forest_prob"].to_numpy() >= 0.15) & (df_te_f["is_forest_eligible"].to_numpy(dtype=bool))
        pv_cal = np.where(hard_va, np.clip(iso.predict(pv_phys), 0.0, 1.0), 0.0).astype(np.float32)
        pt_cal = np.where(hard_te, np.clip(iso.predict(pt_phys), 0.0, 1.0), 0.0).astype(np.float32)

        best_th = tune_best_f1_threshold(y_va, pv_cal)
        tier_ths = {
            "watch": round(max(0.06, best_th * 0.50), 4),
            "warning": best_th,
            "critical": round(min(0.85, max(best_th + 0.16, 0.45)), 4),
        }

        # Split Conformal Prediction calibrated STRICTLY on Val (non-conformity score |y - p|)
        va_scores = np.abs(y_va.astype(np.float32) - pv_cal)
        q_level = math.ceil((len(va_scores) + 1) * 0.90) / len(va_scores)
        conformal_q90_global = float(np.quantile(va_scores, min(1.0, q_level)))
        # Stratified conformal quantile for active-risk regime (p >= watch) vs background
        active_va = pv_cal >= tier_ths["watch"]
        q90_active = float(np.quantile(va_scores[active_va], 0.90)) if active_va.sum() >= 50 else conformal_q90_global
        q90_bg = float(np.quantile(va_scores[~active_va], 0.90)) if (~active_va).sum() >= 50 else conformal_q90_global

        # Per-sample epistemic disagreement (std of LGB/CAT/LR) + conformal interval
        te_std = np.std(np.vstack([pt_l, pt_c, pt_r]), axis=0).astype(np.float32)
        te_radius = np.where(pt_cal >= tier_ths["watch"], q90_active, q90_bg).astype(np.float32)
        # Adaptive local uncertainty combining epistemic std & Bernoulli variance scaled by conformal radius
        te_unc = np.clip(0.55 * (te_std / 0.25) + 0.45 * (2.0 * np.sqrt(np.clip(pt_cal * (1.0 - pt_cal), 0.0, 0.25))), 0.0, 1.0).astype(np.float32)
        te_lo = np.clip(pt_cal - te_radius, 0.0, 1.0).astype(np.float32)
        te_hi = np.clip(pt_cal + te_radius, 0.0, 1.0).astype(np.float32)
        empirical_cov_90 = float(((y_te >= te_lo) & (y_te <= te_hi)).mean())

        y_pred_te = (pt_cal >= best_th).astype(np.int32)
        unc_te_mask = df_te_f["gt_active_uncertain"].to_numpy(dtype=bool) if exclude_uncertain else None

        te_m_all = eval_binary(y_te, pt_cal, best_th)
        if unc_te_mask is not None:
            clean_m = ~unc_te_mask
            te_m_clean = eval_binary(y_te[clean_m], pt_cal[clean_m], best_th)
        else:
            te_m_clean = te_m_all

        ew_all = eval_event_window_3x3(df_te_f, target_col, y_pred_te, uncertain_mask=unc_te_mask, forest_only=False)
        ew_for = eval_event_window_3x3(df_te_f, target_col, y_pred_te, uncertain_mask=unc_te_mask, forest_only=True)

        print(
            f"  [Fusion {name} in {time.perf_counter()-t_ch:.1f}s] Cell Test ROC={te_m_all['roc_auc']} "
            f"PR={te_m_all['pr_auc']} F1={te_m_all['f1']} (PU-Clean F1={te_m_clean['f1']}) | "
            f"3x3/24h F1={ew_all['event_f1_3x3_24h']} (Prec={ew_all['event_precision_3x3_24h']}, Rec={ew_all['event_recall_3x3_24h']}, "
            f"Alerts/d={ew_all['avg_alerts_per_day']}) | Conformal90 Cov={empirical_cov_90:.4f}"
        )

        # Score FULL OOT (2023-2026) for backtesting & commercial snapshot
        X_full = oot[f_cols].astype(np.float32)
        X_full_s = scaler.transform(X_full)
        pf_l = lgbm_m.predict_proba(X_full)[:, 1]
        pf_c = cat_m.predict_proba(X_full)[:, 1]
        pf_r = lr_m.predict_proba(X_full_s)[:, 1]
        pf_phys = apply_physical_gates(wl * pf_l + wc * pf_c + wr * pf_r, oot, channel_type)
        hard_full = (oot["forest_prob"].to_numpy() >= 0.15) & (oot["is_forest_eligible"].to_numpy(dtype=bool))
        pf_cal = np.where(hard_full, np.clip(iso.predict(pf_phys), 0.0, 1.0), 0.0).astype(np.float32)
        pf_std = np.std(np.vstack([pf_l, pf_c, pf_r]), axis=0).astype(np.float32)
        pf_unc = np.clip(0.55 * (pf_std / 0.25) + 0.45 * (2.0 * np.sqrt(np.clip(pf_cal * (1.0 - pf_cal), 0.0, 0.25))), 0.0, 1.0).astype(np.float32)

        model_dict = {
            "lgbm_meta": lgbm_m,
            "cat_meta": cat_m,
            "lr_meta": lr_m,
            "scaler": scaler,
            "ensemble_weights": {"lgbm": wl, "catboost": wc, "lr": wr},
            "calibrator": iso,
            "feature_cols": f_cols,
            "channel_type": channel_type,
            "threshold": best_th,
            "tier_thresholds": tier_ths,
            "conformal": {
                "alpha": 0.10,
                "q90_global": round(conformal_q90_global, 5),
                "q90_active": round(q90_active, 5),
                "q90_background": round(q90_bg, 5),
                "empirical_test_coverage": round(empirical_cov_90, 5),
            },
        }
        info_dict = {
            "channel": name,
            "ensemble_weights": {"lgbm": wl, "catboost": wc, "lr": wr},
            "threshold": best_th,
            "tier_thresholds": tier_ths,
            "conformal_90": model_dict["conformal"],
            "val_metrics": eval_binary(y_va, pv_cal, best_th),
            "test_metrics_cell_all": te_m_all,
            "test_metrics_cell_pu_clean": te_m_clean,
            "test_metrics_event_window_3x3_all": ew_all,
            "test_metrics_event_window_3x3_forested": ew_for,
        }
        return model_dict, pf_cal, pf_unc, te_unc, info_dict

    chA_mod, oot_pA, oot_uA, _, chA_info = train_fusion_channel(
        "channel_A_active_wildfire", "gt_active_wildfire", ACTIVE_SPEC, "active", exclude_uncertain=True
    )
    ch24_mod, oot_p24, oot_u24, _, ch24_info = train_fusion_channel(
        "channel_B_24h", "target_fire_24h", FORECAST_SPEC, "24h", exclude_uncertain=False
    )
    ch48_mod, oot_p48, oot_u48, _, ch48_info = train_fusion_channel(
        "channel_B_48h", "target_fire_48h", FORECAST_SPEC, "48h", exclude_uncertain=False
    )
    ch72_mod, oot_p72, oot_u72, _, ch72_info = train_fusion_channel(
        "channel_B_72h", "target_fire_72h", FORECAST_SPEC, "72h", exclude_uncertain=False
    )

    oot["active_fire_prob"] = oot_pA
    oot["forecast_risk_24h"] = oot_p24
    oot["forecast_risk_48h"] = oot_p48
    oot["forecast_risk_72h"] = oot_p72
    oot["uncertainty_score"] = np.clip(np.maximum.reduce([oot_uA, oot_u24, oot_u48, oot_u72]), 0.0, 1.0).astype(np.float32)
    oot["confidence_level"] = np.where(
        oot["uncertainty_score"] < 0.25, "HIGH", np.where(oot["uncertainty_score"] < 0.55, "MEDIUM", "LOW")
    )

    # Save full OOT dataset on Volume (persisted for downstream inspection)
    oot.to_parquet(out_root / "data/fusion_oot_dataset_010_2023_2026.parquet", index=False)

    # ------------------------------------------------------------------ 52 Real VN Fire Backtest (2023-2026)
    print("\n[STAGE 05 Backtest] Evaluating 52 Real Vietnam Wildfire Events (2023-2026) on Grid 0.10°...")
    cat_df = pd.read_parquet(in_dir / "vietnam_real_wildfire_catalog_2000_2026.parquet")
    cat_df["start_dt"] = pd.to_datetime(cat_df["start_date"], errors="coerce")
    cat_df["end_dt"] = pd.to_datetime(cat_df["end_date"], errors="coerce").fillna(cat_df["start_dt"])
    cat_oot = cat_df.loc[cat_df["start_dt"] >= pd.Timestamp("2023-01-01")].copy()

    chA_watch = float(chA_info["tier_thresholds"]["watch"])
    chB_watch = float(ch72_info["tier_thresholds"]["watch"])

    # Fast lookup dict for 2023-2026 OOT by (grid_id, issue_date)
    oot_bt = oot[
        ["grid_id", "issue_date", "active_fire_prob", "forecast_risk_24h", "forecast_risk_48h", "forecast_risk_72h", "hotspot_count"]
    ].copy()
    oot_bt_idx = oot_bt.set_index(["grid_id", "issue_date"])

    def _neighbors_010(lat: float, lon: float) -> tuple[str, list[str]]:
        la0 = int(round(round(lat / 0.10) * 10))
        lo0 = int(round(round(lon / 0.10) * 10))
        center = f"VN_010_{la0:04d}_{lo0:05d}"
        nb = [f"VN_010_{la0 + dl:04d}_{lo0 + do:05d}" for dl in (-10, 0, 10) for do in (-10, 0, 10)]
        return center, nb

    bt_events = []
    for ev in cat_oot.itertuples(index=False):
        center_gid, nb_gids = _neighbors_010(float(ev.lat), float(ev.lon))
        s_dt = ev.start_dt
        e_dt = min(ev.end_dt, s_dt + pd.Timedelta(days=14))

        # Active window: [start-1d .. end+1d]
        act_days = pd.date_range(s_dt - pd.Timedelta(days=1), e_dt + pd.Timedelta(days=1), freq="D")
        # Early warning window: [start-3d .. start-1d]
        ew_days = pd.date_range(s_dt - pd.Timedelta(days=3), s_dt - pd.Timedelta(days=1), freq="D")

        def _max_over(gids_l: list[str], days_l: pd.DatetimeIndex, col: str) -> float:
            keys = [(g, d) for g in gids_l for d in days_l if (g, d) in oot_bt_idx.index]
            if not keys:
                return 0.0
            return float(oot_bt_idx.loc[keys, col].max())

        pA_exact = _max_over([center_gid], act_days, "active_fire_prob")
        pA_3x3 = _max_over(nb_gids, act_days, "active_fire_prob")
        hs_3x3 = _max_over(nb_gids, act_days, "hotspot_count")
        p72_exact = _max_over([center_gid], ew_days, "forecast_risk_72h")
        p72_3x3 = _max_over(nb_gids, ew_days, "forecast_risk_72h")

        # Lead time (earliest day before start_dt with 3x3 forecast >= watch)
        lead_days = 0
        for lead_k in (3, 2, 1):
            d_k = s_dt - pd.Timedelta(days=lead_k)
            if _max_over(nb_gids, pd.DatetimeIndex([d_k]), "forecast_risk_72h") >= chB_watch:
                lead_days = lead_k
                break

        bt_events.append(
            {
                "event_id": str(ev.event_id),
                "event_name": str(ev.event_name),
                "province": str(ev.province),
                "source_type": str(ev.source_type),
                "grid_id_010": center_gid,
                "start_date": str(s_dt.date()),
                "end_date": str(e_dt.date()),
                "gt_hotspot_detected_3x3": bool(hs_3x3 > 0),
                "chA_prob_exact": round(pA_exact, 4),
                "chA_prob_3x3": round(pA_3x3, 4),
                "detected_exact": bool(pA_exact >= chA_watch),
                "detected_3x3": bool(pA_3x3 >= chA_watch),
                "ew72_prob_exact": round(p72_exact, 4),
                "ew72_prob_3x3": round(p72_3x3, 4),
                "ew72_hit_exact": bool(p72_exact >= chB_watch),
                "ew72_hit_3x3": bool(p72_3x3 >= chB_watch),
                "lead_time_days": int(lead_days),
            }
        )

    bt_df = pd.DataFrame(bt_events)
    backtest_summary = {
        "resolution_deg": 0.10,
        "n_events_2023_2026": int(len(bt_df)),
        "detection_recall_exact": round(float(bt_df["detected_exact"].mean()), 4) if len(bt_df) else 0.0,
        "detection_recall_3x3": round(float(bt_df["detected_3x3"].mean()), 4) if len(bt_df) else 0.0,
        "early_warning_72h_hit_exact": round(float(bt_df["ew72_hit_exact"].mean()), 4) if len(bt_df) else 0.0,
        "early_warning_72h_hit_3x3": round(float(bt_df["ew72_hit_3x3"].mean()), 4) if len(bt_df) else 0.0,
        "mean_lead_time_days": round(float(bt_df.loc[bt_df["ew72_hit_3x3"], "lead_time_days"].mean()), 2) if bt_df["ew72_hit_3x3"].any() else 0.0,
        "events": bt_events,
    }
    print(
        f"  [Backtest 0.10° ({len(bt_df)} events)] Det Recall Exact={backtest_summary['detection_recall_exact']*100:.1f}% / "
        f"3x3={backtest_summary['detection_recall_3x3']*100:.1f}% | "
        f"EW-72h Hit Exact={backtest_summary['early_warning_72h_hit_exact']*100:.1f}% / "
        f"3x3={backtest_summary['early_warning_72h_hit_3x3']*100:.1f}% | "
        f"Lead-time={backtest_summary['mean_lead_time_days']}d"
    )
    (out_root / "reports/REAL_VN_FIRE_BACKTEST_010_2023_2026.json").write_text(
        json.dumps(backtest_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ------------------------------------------------------------------ Commercial Snapshot (2,793 cells on latest date)
    latest_date = oot["issue_date"].max()
    snap = oot.loc[oot["issue_date"] == latest_date].copy()
    chA_t = chA_info["tier_thresholds"]
    chB_t = ch24_info["tier_thresholds"]

    levels, reasons_list = [], []
    for row in snap.itertuples(index=False):
        if float(row.forest_prob) < 0.15 or not bool(row.is_forest_eligible):
            levels.append("NORMAL")
            reasons_list.append("NON_FOREST_FUEL_GATE_VETO")
            continue
        if float(row.rain_mm) >= 12.0:
            levels.append("NORMAL")
            reasons_list.append("PHYSICAL_HEAVY_RAIN_SUPPRESSION")
            continue
        pA = float(row.active_fire_prob)
        pMax = max(float(row.forecast_risk_24h), float(row.forecast_risk_48h), float(row.forecast_risk_72h))
        if pA >= chA_t["critical"] or pMax >= chB_t["critical"]:
            lv = "CRITICAL"
        elif pA >= chA_t["warning"] or pMax >= chB_t["warning"]:
            lv = "WARNING"
        elif pA >= chA_t["watch"] or pMax >= chB_t["watch"]:
            lv = "WATCH"
        else:
            lv = "NORMAL"
        rs = []
        if float(row.thermal_fire_prob) >= 0.40:
            rs.append("THERMAL_ANOMALY_ACTIVE")
        if float(row.dl_temporal_risk_24h) >= 0.25:
            rs.append("TEMPORAL_DL_RISK_ELEVATED")
        if float(row.cams_smoke_index) >= 1.5:
            rs.append("CAMS_AEROSOL_SMOKE_SPIKE")
        if float(row.forest_edge_road_density) >= 2.0 and float(row.vpd_max_kpa) >= 1.5:
            rs.append("FOREST_EDGE_ROAD_IGNITION_RISK")
        if not rs:
            rs.append("BASELINE_WEATHER_MONITORING")
        levels.append(lv)
        reasons_list.append("|".join(rs))

    snap["alert_level"] = levels
    snap["trigger_reasons"] = reasons_list
    snap["timestamp"] = snap["issue_date"].dt.strftime("%Y-%m-%d")
    snap["composite_score"] = np.maximum(snap["active_fire_prob"], snap[["forecast_risk_24h", "forecast_risk_48h", "forecast_risk_72h"]].max(axis=1)).astype(np.float32)
    snap["rank_daily"] = snap["composite_score"].rank(ascending=False, method="first").astype(np.int32)

    q90_24 = float(ch24_info["conformal_90"]["q90_active"])
    snap["pred_interval_low_24h"] = np.clip(snap["forecast_risk_24h"] - q90_24, 0.0, 1.0).astype(np.float32)
    snap["pred_interval_high_24h"] = np.clip(snap["forecast_risk_24h"] + q90_24, 0.0, 1.0).astype(np.float32)

    snap_cols = [
        "grid_id", "timestamp", "lat_center", "lon_center", "ecoregion",
        "forest_ratio", "dense_forest_ratio", "surface_fuel_ratio", "fuel_prob_mean", "is_forest_eligible",
        "thermal_fire_prob", "hotspot_count", "weather_risk_24h", "weather_risk_48h", "weather_risk_72h",
        "dl_temporal_risk_24h", "dl_temporal_risk_48h", "dl_temporal_risk_72h",
        "pm2_5_mean", "aod_mean", "cams_smoke_index", "forest_edge_road_density",
        "active_fire_prob", "forecast_risk_24h", "forecast_risk_48h", "forecast_risk_72h",
        "uncertainty_score", "confidence_level", "pred_interval_low_24h", "pred_interval_high_24h",
        "alert_level", "trigger_reasons", "rank_daily",
    ]
    snap_out = snap[snap_cols].sort_values("rank_daily").reset_index(drop=True)
    snap_out.to_parquet(out_root / "data/vietnam_2793_commercial_alerts.parquet", index=False)
    (out_root / "data/vietnam_2793_commercial_alerts.json").write_text(
        json.dumps(
            {
                "resolution_deg": 0.10,
                "timestamp": str(latest_date.date()),
                "n_cells": int(len(snap_out)),
                "alert_counts": {str(k): int(v) for k, v in snap_out["alert_level"].value_counts().to_dict().items()},
                "top_25_cells": snap_out.head(25).to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Save Fusion model & metrics
    fusion_bundle = {
        "resolution_deg": 0.10,
        "channel_A_active_wildfire": chA_mod,
        "channel_B_forecast_horizons": {
            "24h": ch24_mod,
            "48h": ch48_mod,
            "72h": ch72_mod,
        },
        "heat_penalty_map": heat_penalty_map,
        "physical_gates": {
            "strict_fuel_hard_veto": 0.15,
            "strict_fuel_smooth_ramp_upper": 0.30,
            "rain_suppression_mm_24h": 12.0,
            "ffmc_suppression_threshold": 72.0,
            "penalized_industrial_grids": n_penalized_cells,
        },
    }
    joblib.dump(fusion_bundle, out_root / "models/fusion/multimodal_fusion_010_prod.joblib", compress=3)

    fusion_metrics = {
        "stage": "05_multimodal_fusion_010",
        "resolution_deg": 0.10,
        "architecture": "Grid 0.10° Monotonic LightGBM + CatBoost GPU + LR + 1D-CNN/BiGRU Temporal DL + Real Daily CAMS + Physical Gates + Split Conformal",
        "data_integrity": "100% Real Satellite, ERA5-Land 0.10°, CAMS Daily Aerosol & OSM Forest-Edge Roads (ZERO simulation, ZERO leakage)",
        "splits": {
            "train_2023_2024_h1": int(is_tr_f.sum()),
            "val_2024_h2_2025_h1": int(is_va_f.sum()),
            "test_2025_h2_2026": int(is_te_f.sum()),
        },
        "physical_gates": fusion_bundle["physical_gates"],
        "channel_A_active_wildfire": chA_info,
        "channel_B_forecast_horizons": {
            "24h": ch24_info,
            "48h": ch48_info,
            "72h": ch72_info,
        },
        "real_fire_backtest_2023_2026": {k: v for k, v in backtest_summary.items() if k != "events"},
        "commercial_snapshot": {
            "timestamp": str(latest_date.date()),
            "n_cells": int(len(snap_out)),
            "alert_counts": {str(k): int(v) for k, v in snap_out["alert_level"].value_counts().to_dict().items()},
            "confidence_counts": {str(k): int(v) for k, v in snap_out["confidence_level"].value_counts().to_dict().items()},
        },
        "elapsed_seconds": round(time.perf_counter() - t_s5, 2),
    }
    (out_root / "models/fusion/metrics_fusion_010_prod.json").write_text(
        json.dumps(fusion_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    full_report = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_elapsed_seconds": round(time.perf_counter() - t_global, 2),
        "stage_03_thermal": th_metrics,
        "stage_04_weather": weather_metrics_report,
        "stage_05_fusion": fusion_metrics,
    }
    (out_root / "reports/05_grid010_full_training_report.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    vol.commit()
    print(f"\n[Modal GPU ALL DONE] Committed all artifacts to volume '{VOL_NAME}' in {full_report['total_elapsed_seconds']}s.")
    return {
        "total_elapsed_seconds": full_report["total_elapsed_seconds"],
        "thermal_test_clean_roc_auc": th_metrics["test_metrics_clean"]["roc_auc"],
        "weather_24h_test_roc_auc": weather_metrics_report["horizons"]["24h"]["test_metrics_hybrid_dl_gbdt"]["roc_auc"],
        "fusion_chA_cell_f1": chA_info["test_metrics_cell_all"]["f1"],
        "fusion_chA_3x3_f1": chA_info["test_metrics_event_window_3x3_all"]["event_f1_3x3_24h"],
        "backtest_ew72_3x3": backtest_summary["early_warning_72h_hit_3x3"],
    }


# =====================================================================================
# LOCAL ENTRYPOINT: UPLOAD -> RUN L4 GPU -> DOWNLOAD ARTIFACTS
# =====================================================================================
def _ensure_inputs_uploaded() -> None:
    existing_sizes: dict[str, int] = {}
    try:
        for entry in vol.listdir("/inputs", recursive=True):
            p = str(entry.path).lstrip("/")
            existing_sizes[p] = int(getattr(entry, "size", -1))
    except Exception:
        pass

    to_upload: list[tuple[Path, str]] = []
    for local_rel, remote_rel in INPUT_UPLOAD_MAP.items():
        local_p = PROJECT_ROOT / local_rel
        if not local_p.is_file():
            raise FileNotFoundError(f"Missing required local input: {local_p}")
        sz = local_p.stat().st_size
        if existing_sizes.get(remote_rel) == sz:
            print(f"  [Volume cached] {remote_rel} ({sz / 1048576:.2f} MB)")
        else:
            to_upload.append((local_p, remote_rel))

    if to_upload:
        print(f"[Upload] Uploading {len(to_upload)} files individually with retry to Modal Volume '{VOL_NAME}'...")
        t0 = time.perf_counter()
        for local_p, remote_rel in to_upload:
            mb = local_p.stat().st_size / 1048576
            for attempt in range(1, 5):
                try:
                    t_f = time.perf_counter()
                    print(f"  -> [{attempt}/4] {local_p.relative_to(PROJECT_ROOT).as_posix()} ({mb:.2f} MB) -> /{remote_rel}")
                    with vol.batch_upload(force=True) as batch:
                        batch.put_file(str(local_p), f"/{remote_rel}")
                    print(f"     OK uploaded /{remote_rel} in {time.perf_counter() - t_f:.1f}s")
                    break
                except Exception as exc:
                    if attempt == 4:
                        raise
                    wait_s = 5.0 * attempt
                    print(f"     [Upload retry {attempt}/4] {exc} -> sleep {wait_s:.0f}s")
                    time.sleep(wait_s)
        print(f"[Upload] Completed all uploads in {time.perf_counter() - t0:.1f}s.")
    else:
        print(f"[Upload] All {len(INPUT_UPLOAD_MAP)} input files already cached on Volume '{VOL_NAME}'.")


def _download_artifacts() -> dict[str, str]:
    print(f"\n[Download] Pulling trained 0.10° artifacts from Modal Volume '{VOL_NAME}' to local workspace...")
    sha_map: dict[str, str] = {}
    for remote_rel, local_rel in OUTPUT_DOWNLOAD_MAP.items():
        dst = PROJECT_ROOT / local_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        total_b = 0
        with dst.open("wb") as fh:
            for chunk in vol.read_file(f"/{remote_rel}"):
                fh.write(chunk)
                h.update(chunk)
                total_b += len(chunk)
        sha_map[local_rel] = h.hexdigest()
        print(f"  <- {local_rel} ({total_b / 1048576:.2f} MB, sha256={sha_map[local_rel][:12]}...)")
    return sha_map


@app.local_entrypoint()
def main(dl_epochs: int = 12, dl_batch_size: int = 4096, download_only: bool = False) -> None:
    if not download_only:
        _ensure_inputs_uploaded()
        print("\n[Modal] Launching remote L4 GPU training job (Stages 03 -> 04 DL+GBDT -> 05 Fusion)...")
        summary = run_full_010_training_pipeline.remote(dl_epochs=dl_epochs, dl_batch_size=dl_batch_size)
        print("\n[Modal Remote Summary]", json.dumps(summary, indent=2, ensure_ascii=False))
    shas = _download_artifacts()
    print(f"\n[Done] Downloaded {len(shas)} production 0.10° artifacts to local workspace.")
