"""Đặc trưng khí tượng nhân quả & bộ suy luận Model 4 (LightGBM + CatBoost + Platt)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_pipeline.core.config.settings import CROSS_VERIFIED_LABELS_PATH, DATA_INTERIM_DIR

WEATHER_CAUSAL_FEATURES: tuple[str, ...] = (
    "rh_min",
    "ffmc",
    "days_since_fire",
    "fire_prev_30d",
    "vpd_mean",
    "gfa_climatology",
    "tcdc_mean",
    "dswrf",
    "rain_3d",
    "forest_loss_ratio_2001_2020",
    "sin_doy",
    "cos_doy",
    "tree_cover_mean",
    "t2m_max_7d",
    "slope_mean",
    "vietnam_fraction",
    "lon_center",
    "lat_center",
    "crop_ratio",
    "urban_ratio",
    "shrub_ratio",
    "grass_ratio",
    "elevation_mean",
)


def build_weather_feature_matrix(
    df: pd.DataFrame,
    static_cells_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Trích ma trận đặc trưng nhân quả thuần túy (tuyệt đối không chạm cột nhãn tương lai)."""
    out = df.copy()
    if static_cells_df is not None and not static_cells_df.empty:
        extra_cols = [c for c in ("crop_ratio", "urban_ratio", "shrub_ratio", "grass_ratio", "elevation_mean") if c in static_cells_df.columns and c not in out.columns]
        if extra_cols:
            out = out.merge(static_cells_df[["grid_id", *extra_cols]].drop_duplicates("grid_id"), on="grid_id", how="left")

    if "cos_doy" not in out.columns:
        dcol = "issue_date" if "issue_date" in out.columns else "date"
        doy = pd.to_datetime(out[dcol]).dt.dayofyear.to_numpy(dtype=np.float32)
        out["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)

    X = pd.DataFrame(index=out.index)
    for col in WEATHER_CAUSAL_FEATURES:
        if col in out.columns:
            X[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
        else:
            X[col] = np.float32(0.0)
    return X.fillna(0.0)


def prepare_weather_splits(
    cv_path: Path = CROSS_VERIFIED_LABELS_PATH,
    static_cells_path: Path = DATA_INTERIM_DIR / "static_cells.parquet",
) -> dict[str, tuple[pd.DataFrame, np.ndarray, pd.DataFrame]]:
    """Chia tập theo đúng trình tự thời gian: `Train <= 2023`, `Val 2024`, `Test Out-of-Time 2025`."""
    df = pd.read_parquet(cv_path)
    df = df[df["label_clean"].notna()].copy()
    df["issue_date"] = pd.to_datetime(df["issue_date"]).dt.strftime("%Y-%m-%d")
    static_df = pd.read_parquet(static_cells_path) if static_cells_path.is_file() else None

    splits = {
        "train": df[df["issue_date"] < "2024-01-01"].copy(),
        "val": df[(df["issue_date"] >= "2024-01-01") & (df["issue_date"] < "2025-01-01")].copy(),
        "test": df[df["issue_date"] >= "2025-01-01"].copy(),
    }
    prepared: dict[str, tuple[pd.DataFrame, np.ndarray, pd.DataFrame]] = {}
    for name, part in splits.items():
        X = build_weather_feature_matrix(part, static_df)
        y = part["label_clean"].astype(np.int32).to_numpy()
        meta_cols = [c for c in ("grid_id", "issue_date", "target_date", "label_clean", "label_raw", "label_gfa", "ecoregion") if c in part.columns]
        prepared[name] = (X, y, part[meta_cols].reset_index(drop=True))
    return prepared


def probs_to_logit(probs: np.ndarray) -> np.ndarray:
    """Chuyển xác suất `[0, 1]` sang không gian log-odds phục vụ Platt Calibration."""
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


class WeatherRiskInference:
    """Bộ suy luận Model 4 từ bộ trọng số LightGBM + CatBoost + Platt Calibrator."""

    def __init__(
        self,
        lgbm_model: Any,
        catboost_model: Any | None,
        platt_calibrator: Any,
        blend_weights: tuple[float, float] = (0.5, 0.5),
    ) -> None:
        self.lgbm_model = lgbm_model
        self.catboost_model = catboost_model
        self.platt_calibrator = platt_calibrator
        self.blend_weights = blend_weights

    @classmethod
    def load(cls, model_dir: Path) -> "WeatherRiskInference":
        with open(model_dir / "lgbm_model.pkl", "rb") as f:
            lgb_m = pickle.load(f)
        with open(model_dir / "platt_calibrator.pkl", "rb") as f:
            platt = pickle.load(f)
        if not hasattr(platt, "multi_class"):
            platt.multi_class = "auto"

        cb_m = None
        cb_path = model_dir / "catboost_model.cbm"
        if cb_path.is_file():
            try:
                from catboost import CatBoostClassifier

                cb_m = CatBoostClassifier()
                cb_m.load_model(str(cb_path))
            except ImportError:
                cb_m = None

        meta = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8")) if (model_dir / "metrics.json").is_file() else {}
        bw = tuple(meta.get("blend_weights", [0.5, 0.5] if cb_m is not None else [1.0, 0.0]))
        return cls(lgbm_model=lgb_m, catboost_model=cb_m, platt_calibrator=platt, blend_weights=(float(bw[0]), float(bw[1])))

    def predict_proba(self, df: pd.DataFrame, static_cells_df: pd.DataFrame | None = None) -> np.ndarray:
        """Trả về xác suất cháy rừng khí tượng đã hiệu chỉnh Platt `[0, 1]`."""
        X = df[list(WEATHER_CAUSAL_FEATURES)] if all(c in df.columns for c in WEATHER_CAUSAL_FEATURES) else build_weather_feature_matrix(df, static_cells_df)
        p_lgb = self.lgbm_model.predict_proba(X)[:, 1]
        if self.catboost_model is not None:
            p_cb = self.catboost_model.predict_proba(X)[:, 1]
            w0, w1 = self.blend_weights
            p_raw = w0 * p_lgb + w1 * p_cb
        else:
            p_raw = p_lgb
        return self.platt_calibrator.predict_proba(probs_to_logit(p_raw))[:, 1].astype(np.float32)
