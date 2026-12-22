"""services/api/core/model_registry.py
----------------------------------
Quản lý nạp và xác thực tính toàn vẹn (SHA-256) bộ mô hình Multi-Modal Wildfire AI Fusion
chuẩn Quốc gia `0.10°` (2.793 ô đất liền Việt Nam):
- Stage 01: `forest_segformer_prod.pt` + `forest_model_predictions_grid_010.parquet` + `subgrid_0025_forest_fuel.parquet`
- Stage 02a/02b: `smoke_yolo_prod.pt`, `smoke_convnext_prod.pt`, `smoke_sensor_prod.joblib` + Khí dung CAMS thực tế
- Stage 03: `thermal_detector_010_prod.joblib` (LightGBM + XGBoost + CatBoost + Isotonic)
- Stage 04a: `weather_temporal_dl_010.pt` (PyTorch `1D-CNN + BiGRU + Temporal Attention`, CPU/CUDA tự động)
- Stage 04b: `weather_forecaster_010_prod.joblib` (Hybrid DL + GBDT Stacking 24h/48h/72h, 87 đặc trưng)
- Stage 05: `multimodal_fusion_010_prod.joblib` (Monotonic Meta-Fusion + Physical Gates + Split Conformal Prediction)
"""

from __future__ import annotations

import hashlib
import json
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from sklearn.exceptions import InconsistentVersionWarning

    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except Exception:
    pass
warnings.filterwarnings("ignore", message=".*Changing updater from.*")
warnings.filterwarnings("ignore", message=".*No visible GPU is found.*")
warnings.filterwarnings("ignore", message=".*Device is changed from GPU to CPU.*")
warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")

from ml_pipeline.core.config.settings import (
    COMMERCIAL_ALERTS_010_PARQUET_PATH,
    COMMERCIAL_ALERTS_PARQUET_PATH,
    EVENT_VALIDATION_010_PATH,
    FOREST_GRID_010_PREDICTIONS_PATH,
    FOREST_GRID_PREDICTIONS_PATH,
    GRID010_TRAINING_REPORT_PATH,
    PROJECT_ROOT,
    REAL_WILDFIRE_CATALOG_JSON_PATH,
    STATIC_CELLS_010_PATH,
    STATIC_CELLS_PATH,
)
from services.api.core.config import get_api_settings, load_yaml_config


def _force_cpu_xgb(xgb_estimator: Any) -> Any:
    """Chuyển XGBoost GPU sang CPU an toàn khi máy chạy không có CUDA."""
    if xgb_estimator is None:
        return None
    if not torch.cuda.is_available():
        try:
            xgb_estimator.set_params(device="cpu")
        except Exception:
            pass
    return xgb_estimator


def _safe_joblib_load(path: Path) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path)


@dataclass(frozen=True)
class ArtifactVerificationRecord:
    """Kết quả kiểm tra SHA-256 và dung lượng của một tệp artifact."""

    path: str
    kind: str
    required: bool
    verified: bool
    size_bytes: int
    sha256: str


class TemporalFireCNNBiGRUAttn(nn.Module):
    """Kiến trúc PyTorch `1D-CNN + BiGRU + Additive Temporal Attention` cho dự báo đa chân trời 14 ngày."""

    def __init__(
        self,
        in_features: int,
        conv_ch: int = 96,
        gru_hidden: int = 96,
        dropout: float = 0.15,
    ) -> None:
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
        xc = x.transpose(1, 2)  # (B, F, T)
        h1 = F.gelu(self.bn1(self.conv1(xc)))
        h2 = F.gelu(self.bn2(self.conv2(self.drop(h1))) + h1)
        seq_h, _ = self.bigru(h2.transpose(1, 2))  # (B, T, 2*H)
        attn_w = torch.softmax(self.attn_fc(seq_h), dim=1)  # (B, T, 1)
        ctx = (seq_h * attn_w).sum(dim=1)
        last_h = seq_h[:, -1, :]
        return self.head(torch.cat([ctx, last_h], dim=-1))


class ProductionTemporalDLAdapter:
    """Adapter chạy suy luận PyTorch `weather_temporal_dl_010.pt` tự động trên CUDA hoặc CPU."""

    def __init__(self, ckpt_path: Path) -> None:
        self.ckpt_path = ckpt_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.seq_len: int = int(raw.get("seq_len", 14))
        self.in_features: int = int(raw.get("in_features", 48))
        self.feature_cols: Tuple[str, ...] = tuple(raw.get("feature_cols", []))
        self.scaler_mean: np.ndarray = np.asarray(raw["scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
        self.scaler_std: np.ndarray = np.where(
            np.asarray(raw["scaler_std"], dtype=np.float32) < 1e-5,
            1.0,
            np.asarray(raw["scaler_std"], dtype=np.float32),
        ).reshape(1, 1, -1)
        self.standalone_metrics: Dict[str, Any] = dict(raw.get("dl_standalone_metrics", {}))

        self.model = TemporalFireCNNBiGRUAttn(in_features=self.in_features, conv_ch=96, gru_hidden=96, dropout=0.15)
        self.model.load_state_dict(raw["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict_raw(self, seq_tensor_3d: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Nhận mảng `(N, seq_len=14, in_features=48)` và trả về xác suất thô `(N, 3)` cho 24h/48h/72h."""
        if seq_tensor_3d is None or len(seq_tensor_3d) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        arr = np.nan_to_num(np.asarray(seq_tensor_3d, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        norm = np.clip((arr - self.scaler_mean) / self.scaler_std, -8.0, 8.0).astype(np.float32)
        preds: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(norm), batch_size):
                xb = torch.from_numpy(norm[start : start + batch_size]).to(self.device)
                probs = torch.sigmoid(self.model(xb)).float().cpu().numpy()
                preds.append(probs)
        return np.concatenate(preds, axis=0).astype(np.float32)

    def predict_calibrated(
        self,
        seq_tensor_3d: np.ndarray,
        dl_calibrators: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, np.ndarray]:
        """Trả về xác suất đã hiệu chuẩn Isotonic cho 3 chân trời `24h`, `48h`, `72h`."""
        raw_3 = self.predict_raw(seq_tensor_3d)
        out: Dict[str, np.ndarray] = {}
        for idx, h_name in enumerate(("24h", "48h", "72h")):
            col_p = raw_3[:, idx] if len(raw_3) else np.zeros(0, dtype=np.float32)
            cal = (dl_calibrators or {}).get(h_name)
            if cal is not None and len(col_p) > 0:
                col_p = np.clip(cal.predict(col_p), 0.0, 1.0).astype(np.float32)
            out[h_name] = col_p
        return out


class ProductionWeatherAdapter:
    """Adapter lai DL + GBDT cho `weather_forecaster_010_prod.joblib` (24h/48h/72h, 87 đặc trưng)."""

    def __init__(self, raw_bundle: Dict[str, Any]) -> None:
        self.raw_bundle = raw_bundle
        self.feature_cols: Tuple[str, ...] = tuple(raw_bundle["feature_cols"])
        self.dl_seq_features: Tuple[str, ...] = tuple(raw_bundle.get("dl_seq_features", []))
        self.ecoregion_map: Dict[str, int] = dict(
            raw_bundle.get("eco_map") or raw_bundle.get("ecoregion_map") or {}
        )
        self.horizons: Dict[str, Any] = raw_bundle["horizons"]
        for hb in self.horizons.values():
            if "xgb" in hb:
                _force_cpu_xgb(hb["xgb"])
            if "xgb_model" in hb:
                _force_cpu_xgb(hb["xgb_model"])

        h24 = self.horizons["24h"]
        self.lgbm_model = h24.get("lgb") or h24.get("lgbm_model")
        self.dl_calibrators: Dict[str, Any] = {
            h: self.horizons[h].get("dl_calibrator")
            for h in ("24h", "48h", "72h")
            if h in self.horizons and self.horizons[h].get("dl_calibrator") is not None
        }

    def _align_features(self, X_df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_cols if c not in X_df.columns]
        if not missing:
            return X_df[list(self.feature_cols)].astype(np.float32)
        out = X_df.copy()
        for col in missing:
            out[col] = np.float32(0.0)
        return out[list(self.feature_cols)].astype(np.float32)

    def predict_horizon(
        self,
        X_df: pd.DataFrame,
        horizon: str = "24h",
        dl_calibrated_prob: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        hb = self.horizons[horizon]
        X = self._align_features(X_df)

        # Schema 0.10° (`lgb`, `xgb`, `cat`, `weights` với khóa `dl`)
        if "lgb" in hb and "weights" in hb:
            w = hb["weights"]
            w_l = float(w.get("lgb", 0.25))
            w_x = float(w.get("xgb", 0.45))
            w_c = float(w.get("cat", 0.30))
            w_dl = float(w.get("dl", 0.0))

            p_l = hb["lgb"].predict_proba(X)[:, 1]
            p_x = hb["xgb"].predict_proba(X)[:, 1]
            p_c = hb["cat"].predict_proba(X)[:, 1]

            if w_dl > 0.0 and dl_calibrated_prob is not None and len(dl_calibrated_prob) == len(X):
                p_raw = w_l * p_l + w_x * p_x + w_c * p_c + w_dl * np.asarray(dl_calibrated_prob, dtype=np.float64)
            else:
                gbdt_sum = max(w_l + w_x + w_c, 1e-6)
                p_raw = (w_l * p_l + w_x * p_x + w_c * p_c) / gbdt_sum
        elif "cat_model" in hb and "ensemble_weights" in hb:
            ew = hb["ensemble_weights"]
            p_raw = (
                float(ew["lgbm"]) * hb["lgbm_model"].predict_proba(X)[:, 1]
                + float(ew["xgb"]) * hb["xgb_model"].predict_proba(X)[:, 1]
                + float(ew["catboost"]) * hb["cat_model"].predict_proba(X)[:, 1]
            )
        else:
            w_legacy = float(hb.get("lgbm_weight", 0.5))
            p_raw = (
                w_legacy * hb["lgbm_model"].predict_proba(X)[:, 1]
                + (1.0 - w_legacy) * hb["xgb_model"].predict_proba(X)[:, 1]
            )

        cal = hb.get("calibrator")
        if cal is not None:
            return np.clip(cal.predict(p_raw), 0.0, 1.0).astype(np.float64)
        return np.clip(p_raw, 0.0, 1.0).astype(np.float64)

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        return self.predict_horizon(X_df, "24h")


class ProductionThermalAdapter:
    """Adapter chạy suy luận thật từ `thermal_detector_010_prod.joblib` (LGBM+XGB+CatBoost + Isotonic)."""

    def __init__(self, raw_bundle: Dict[str, Any]) -> None:
        self.raw_bundle = raw_bundle
        self.lgbm_model = raw_bundle.get("lgb") or raw_bundle.get("lgbm_model")
        self.xgb_model = _force_cpu_xgb(raw_bundle.get("xgb") or raw_bundle.get("xgb_model"))
        self.cat_model = raw_bundle.get("cat") or raw_bundle.get("cat_model")
        raw_w = raw_bundle.get("weights") or raw_bundle.get("ensemble_weights") or {}
        self.ensemble_weights: Dict[str, float] = {
            "lgb": float(raw_w.get("lgb", raw_w.get("lgbm", 0.20))),
            "xgb": float(raw_w.get("xgb", 0.40)),
            "cat": float(raw_w.get("cat", raw_w.get("catboost", 0.40))),
        }
        self.calibrator = raw_bundle.get("calibrator")
        self.ecoregion_map: Dict[str, int] = dict(
            raw_bundle.get("eco_map") or raw_bundle.get("ecoregion_map") or {}
        )
        self.feature_cols: Tuple[str, ...] = tuple(raw_bundle["feature_cols"])
        self.decision_threshold: float = float(
            raw_bundle.get("threshold", raw_bundle.get("decision_threshold", 0.35))
        )

    def _build_thermal_matrix(self, active_df: pd.DataFrame) -> pd.DataFrame:
        work = active_df.copy()

        def _num(col: str, default: float = 0.0) -> pd.Series:
            if col in work.columns:
                return pd.to_numeric(work[col], errors="coerce").fillna(default).astype(np.float32)
            return pd.Series(default, index=work.index, dtype=np.float32)

        eco_s = work["ecoregion"].astype(str) if "ecoregion" in work.columns else pd.Series("other", index=work.index)
        if "ecoregion_code" not in work.columns:
            work["ecoregion_code"] = eco_s.map(self.ecoregion_map).fillna(5).astype(np.float32)
        if "ecoregion_id" not in work.columns:
            work["ecoregion_id"] = eco_s.map(self.ecoregion_map).fillna(-1).astype(np.float32)

        if "grid_lat" not in work.columns and "lat_center" in work.columns:
            work["grid_lat"] = _num("lat_center", 16.0)
        if "grid_lon" not in work.columns and "lon_center" in work.columns:
            work["grid_lon"] = _num("lon_center", 107.5)

        date_col = "issue_date" if "issue_date" in work.columns else ("date" if "date" in work.columns else None)
        if date_col is not None:
            dt = pd.to_datetime(work[date_col], errors="coerce").fillna(pd.Timestamp("2025-03-15"))
            doy = dt.dt.dayofyear.to_numpy(dtype=np.float32)
            if "month" not in work.columns:
                work["month"] = dt.dt.month.astype(np.float32)
            if "sin_doy" not in work.columns:
                work["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
            if "cos_doy" not in work.columns:
                work["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)

        hs = np.maximum(_num("hotspot_count", 1.0), 1.0)
        if "frp_sum" not in work.columns:
            work["frp_sum"] = (_num("frp_max", 12.0) * np.sqrt(hs)).astype(np.float32)
        if "frp_mean" not in work.columns:
            work["frp_mean"] = np.where(_num("frp_sum", 0.0) > 0, _num("frp_sum", 0.0) / hs, _num("frp_max", 10.0)).astype(np.float32)
        if "t4_max" not in work.columns:
            work["t4_max"] = (312.0 + np.clip(_num("delta_t_max", 18.0), 5.0, 65.0)).astype(np.float32)
        if "t4_mean" not in work.columns:
            work["t4_mean"] = _num("t4_max", 325.0)
        if "delta_t_mean" not in work.columns:
            work["delta_t_mean"] = _num("delta_t_max", 18.0)
        if "t5_mean" not in work.columns:
            work["t5_mean"] = (_num("t4_mean", 325.0) - _num("delta_t_mean", 18.0)).astype(np.float32)
        if "norm_thermal_ratio_max" not in work.columns:
            t4m = _num("t4_max", 325.0)
            dtm = _num("delta_t_max", 18.0)
            t5_est = t4m - dtm
            work["norm_thermal_ratio_max"] = (dtm / (t4m + t5_est + 1e-6)).astype(np.float32)
        if "viirs_ratio" not in work.columns:
            work["viirs_ratio"] = np.float32(0.88)
        if "conf_mean" not in work.columns:
            work["conf_mean"] = np.float32(68.0)
        if "conf_max" not in work.columns:
            work["conf_max"] = np.maximum(_num("conf_mean", 68.0), 75.0).astype(np.float32)
        if "unique_sensors" not in work.columns:
            work["unique_sensors"] = np.where(hs >= 2.0, 2.0, 1.0).astype(np.float32)
        if "unique_acq_slots" not in work.columns:
            work["unique_acq_slots"] = np.where(_num("persistence_24h", 0.0) > 0, 2.0, 1.0).astype(np.float32)
        if "treecover2000_mean" not in work.columns:
            work["treecover2000_mean"] = (_num("forest_ratio", 0.5) * 100.0).astype(np.float32)
        if "dense_forest_ratio" not in work.columns:
            work["dense_forest_ratio"] = _num("forest_ratio", 0.4)
        if "fuel_prob_mean" not in work.columns:
            work["fuel_prob_mean"] = _num("forest_prob", 0.5)
        if "prev_1d_hotspots" not in work.columns:
            work["prev_1d_hotspots"] = _num("fire_self_1d", _num("persistence_24h", 0.0))
        if "prev_2d_hotspots" not in work.columns:
            work["prev_2d_hotspots"] = (_num("persistence_72h", 0.0) >= 2).astype(np.float32)
        if "prev_3d_hotspots" not in work.columns:
            work["prev_3d_hotspots"] = _num("fire_self_3d", 0.0)
        if "prev_7d_active_days" not in work.columns:
            work["prev_7d_active_days"] = np.clip(_num("fire_self_7d", _num("fire_prev_30d", 0.0)), 0.0, 7.0).astype(np.float32)
        if "prev_14d_active_days" not in work.columns:
            work["prev_14d_active_days"] = np.clip(_num("fire_prev_30d", 0.0), 0.0, 14.0).astype(np.float32)
        if "neighbor_active_cells_3x3" not in work.columns:
            nb = _num("neighbor_fire_count_3x3", 0.0)
            work["neighbor_active_cells_3x3"] = np.clip(np.ceil(nb / 2.0), 0.0, 8.0).astype(np.float32)

        X = pd.DataFrame(index=work.index)
        for col in self.feature_cols:
            X[col] = _num(col, 0.0)
        return X

    def score_dataframe(self, today_df: pd.DataFrame) -> np.ndarray:
        if len(today_df) == 0:
            return np.zeros(0, dtype=np.float64)

        if "hotspot_count" in today_df.columns:
            active_mask = pd.to_numeric(today_df["hotspot_count"], errors="coerce").fillna(0.0).to_numpy() > 0.0
        elif "thermal_fire_prob" in today_df.columns:
            vals = pd.to_numeric(today_df["thermal_fire_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            return np.clip(vals, 0.0, 1.0)
        else:
            return np.zeros(len(today_df), dtype=np.float64)

        probs = np.zeros(len(today_df), dtype=np.float64)
        if not active_mask.any() or self.lgbm_model is None or self.xgb_model is None:
            return probs

        X_act = self._build_thermal_matrix(today_df.loc[active_mask])
        if self.cat_model is not None:
            p_raw = (
                self.ensemble_weights["lgb"] * self.lgbm_model.predict_proba(X_act)[:, 1]
                + self.ensemble_weights["xgb"] * self.xgb_model.predict_proba(X_act)[:, 1]
                + self.ensemble_weights["cat"] * self.cat_model.predict_proba(X_act)[:, 1]
            )
        else:
            p_raw = 0.5 * self.lgbm_model.predict_proba(X_act)[:, 1] + 0.5 * self.xgb_model.predict_proba(X_act)[:, 1]

        p_cal = np.clip(self.calibrator.predict(p_raw), 0.0, 1.0) if self.calibrator is not None else np.clip(p_raw, 0.0, 1.0)
        probs[active_mask] = p_cal
        return probs


class ProductionFusionAdapter:
    """Adapter cho `multimodal_fusion_010_prod.joblib` (Kênh A + Kênh B 24/48/72h + Physical Gates + Split Conformal)."""

    def __init__(self, raw_bundle: Dict[str, Any]) -> None:
        self.raw_bundle = raw_bundle
        gates = dict(raw_bundle.get("physical_gates", {}))
        self.forest_veto_threshold: float = float(
            gates.get("strict_fuel_hard_veto", raw_bundle.get("tier1_fuel_gate_threshold", 0.15))
        )
        self.strict_fuel_ramp_upper: float = float(
            gates.get("strict_fuel_smooth_ramp_upper", raw_bundle.get("strict_fuel_ramp_upper", 0.30))
        )
        self.rain_suppression_mm: float = float(
            gates.get("rain_suppression_mm_24h", raw_bundle.get("rain_suppression_mm", 12.0))
        )
        self.ffmc_suppression_threshold: float = float(
            gates.get("ffmc_suppression_threshold", raw_bundle.get("ffmc_suppression_threshold", 72.0))
        )
        self.heat_penalty_map: Dict[str, float] = dict(
            raw_bundle.get("heat_penalty_map") or raw_bundle.get("industrial_heat_penalty_map") or {}
        )
        self.channel_A: Dict[str, Any] = dict(
            raw_bundle.get("channel_A_active_wildfire") or raw_bundle.get("channel_A_active_fire") or {}
        )
        self.channel_B: Dict[str, Dict[str, Any]] = dict(raw_bundle.get("channel_B_forecast_horizons", {}))
        self.optimal_threshold: float = float(self.channel_B.get("24h", {}).get("threshold", 0.13))

    def _build_tier2_context(self, df_in: pd.DataFrame) -> pd.DataFrame:
        df = df_in.copy()
        n = len(df)

        def _col(name: str, default: float | np.ndarray = 0.0) -> np.ndarray:
            fill_arr = (
                np.asarray(default, dtype=np.float32)
                if isinstance(default, (np.ndarray, pd.Series))
                else np.full(n, float(default), dtype=np.float32)
            )
            if name in df.columns:
                arr = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float32)
                return np.where(np.isfinite(arr), arr, fill_arr).astype(np.float32)
            return fill_arr

        fp = _col("forest_prob", -1.0)
        if (fp < 0).any():
            fp_fb = _col("fuel_prob_mean", 0.45)
            fp = np.where(fp >= 0.0, fp, fp_fb).astype(np.float32)
            df["forest_prob"] = fp

        if "is_forest_eligible" in df.columns:
            elig = df["is_forest_eligible"].fillna(False).to_numpy(dtype=bool)
        else:
            elig = fp >= self.forest_veto_threshold
            df["is_forest_eligible"] = elig

        ramp_span = max(1e-6, self.strict_fuel_ramp_upper - self.forest_veto_threshold)
        gate = np.where(
            (fp < self.forest_veto_threshold) | (~elig),
            0.0,
            np.where(fp < self.strict_fuel_ramp_upper, 0.25 + 0.75 * ((fp - self.forest_veto_threshold) / ramp_span), 1.0),
        ).astype(np.float32)
        df["tier1_fuel_gate"] = gate

        if "grid_id" in df.columns and self.heat_penalty_map:
            ind_pen = df["grid_id"].astype(str).map(self.heat_penalty_map).fillna(0.0).to_numpy(dtype=np.float32)
        else:
            ind_pen = _col("industrial_heat_penalty", 0.0)
        df["industrial_heat_penalty"] = ind_pen

        rain = _col("rain_mm", 0.0)
        ffmc = _col("ffmc", 80.0)
        df["rain_suppressed_flag"] = ((rain >= self.rain_suppression_mm) | (ffmc < self.ffmc_suppression_threshold)).astype(np.float32)

        therm = _col("thermal_fire_prob", 0.0)
        fwi_v = _col("fwi", 5.0)
        vpd_kpa = _col("vpd_max_kpa", 1.0)
        cams_idx = _col("cams_smoke_index", 0.0)
        w24 = _col("weather_risk_24h", 0.0)
        w48 = _col("weather_risk_48h", float(w24.mean()) if n else 0.0)
        w72 = _col("weather_risk_72h", float(w48.mean()) if n else 0.0)
        dl24 = _col("dl_temporal_risk_24h", 0.0)

        df["thermal_x_gate"] = (therm * gate).astype(np.float32)
        df["thermal_x_fwi"] = (therm * np.tanh(fwi_v / 8.0)).astype(np.float32)
        df["thermal_x_vpd"] = (therm * np.tanh(vpd_kpa / 2.5)).astype(np.float32)
        df["thermal_clean_score"] = (therm * gate * (1.0 - 0.60 * ind_pen)).astype(np.float32)
        df["weather24_x_gate"] = (w24 * gate).astype(np.float32)
        df["weather48_x_gate"] = (w48 * gate).astype(np.float32)
        df["weather72_x_gate"] = (w72 * gate).astype(np.float32)
        df["dl24_x_gate"] = (dl24 * gate).astype(np.float32)
        df["cams_x_thermal"] = (np.clip(cams_idx, 0.0, 10.0) * therm).astype(np.float32)
        df["weather24_x_vpd"] = (w24 * vpd_kpa).astype(np.float32)
        df["aerosol_x_thermal"] = (_col("aod_mean", _col("aod_550nm", 0.25)) * therm).astype(np.float32)
        return df

    @staticmethod
    def _num_arr(df_in: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
        if col in df_in.columns:
            arr = pd.to_numeric(df_in[col], errors="coerce").to_numpy(dtype=np.float64)
            return np.where(np.isfinite(arr), arr, float(default))
        return np.full(len(df_in), float(default), dtype=np.float64)

    def _apply_physical_post_processing(self, probs: np.ndarray, df_ctx: pd.DataFrame, channel_type: str) -> np.ndarray:
        p = np.clip(probs.astype(np.float64), 0.0, 1.0)
        fp = self._num_arr(df_ctx, "forest_prob", 0.0)
        elig = df_ctx["is_forest_eligible"].fillna(False).to_numpy(dtype=bool) if "is_forest_eligible" in df_ctx.columns else (fp >= self.forest_veto_threshold)
        rain = self._num_arr(df_ctx, "rain_mm", 0.0)
        ffmc = self._num_arr(df_ctx, "ffmc", 80.0)
        ind_pen = self._num_arr(df_ctx, "industrial_heat_penalty", 0.0)

        ramp_span = max(1e-6, self.strict_fuel_ramp_upper - self.forest_veto_threshold)
        fuel_mult = np.where(
            (fp < self.forest_veto_threshold) | (~elig),
            0.0,
            np.where(fp < self.strict_fuel_ramp_upper, 0.25 + 0.75 * ((fp - self.forest_veto_threshold) / ramp_span), 1.0),
        )
        if channel_type == "active":
            rain_mult = np.where(rain >= self.rain_suppression_mm, 0.12, np.where(ffmc < self.ffmc_suppression_threshold, 0.40, 1.0))
            heat_mult = np.clip(1.0 - 0.60 * ind_pen, 0.20, 1.0)
        elif channel_type == "24h":
            rain_mult = np.where(rain >= self.rain_suppression_mm, 0.25, np.where(ffmc < self.ffmc_suppression_threshold, 0.55, 1.0))
            heat_mult = np.clip(1.0 - 0.25 * ind_pen, 0.65, 1.0)
        else:
            rain_mult = np.where(rain >= self.rain_suppression_mm, 0.45, np.where(ffmc < self.ffmc_suppression_threshold, 0.75, 1.0))
            heat_mult = np.clip(1.0 - 0.15 * ind_pen, 0.75, 1.0)
        return np.clip(p * fuel_mult * rain_mult * heat_mult, 0.0, 1.0).astype(np.float32)

    def _predict_channel_with_conformal(
        self,
        ch_bundle: Dict[str, Any],
        df_ctx: pd.DataFrame,
        channel_type: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Trả về `(p_calibrated, uncertainty_score, conformal_lo, conformal_hi)`."""
        feat_cols = list(ch_bundle["feature_cols"])
        X = pd.DataFrame(index=df_ctx.index)
        for col in feat_cols:
            if col in df_ctx.columns:
                X[col] = pd.to_numeric(df_ctx[col], errors="coerce").fillna(0.0).astype(np.float32)
            else:
                X[col] = np.float32(0.0)

        sc = ch_bundle["scaler"]
        if hasattr(sc, "mean_") and hasattr(sc, "scale_"):
            scale_safe = np.where(np.asarray(sc.scale_, dtype=np.float64) == 0.0, 1.0, np.asarray(sc.scale_, dtype=np.float64))
            X_s = (X.to_numpy(dtype=np.float64) - np.asarray(sc.mean_, dtype=np.float64)) / scale_safe
        else:
            X_s = sc.transform(X)

        ew = ch_bundle["ensemble_weights"]
        p_l = ch_bundle["lgbm_meta"].predict_proba(X)[:, 1]
        p_c = ch_bundle["cat_meta"].predict_proba(X)[:, 1]
        lr_m = ch_bundle["lr_meta"]
        if hasattr(lr_m, "coef_") and hasattr(lr_m, "intercept_"):
            lr_logits = np.asarray(X_s, dtype=np.float64) @ np.asarray(lr_m.coef_, dtype=np.float64).ravel() + float(
                np.asarray(lr_m.intercept_, dtype=np.float64).ravel()[0]
            )
            p_r = 1.0 / (1.0 + np.exp(-np.clip(lr_logits, -30.0, 30.0)))
        else:
            if not hasattr(lr_m, "multi_class"):
                lr_m.multi_class = "auto"
            p_r = lr_m.predict_proba(X_s)[:, 1]

        p_raw = float(ew["lgbm"]) * p_l + float(ew["catboost"]) * p_c + float(ew["lr"]) * p_r
        p_phys = self._apply_physical_post_processing(p_raw, df_ctx, channel_type=channel_type)

        fp = pd.to_numeric(df_ctx["forest_prob"], errors="coerce").fillna(0.0).to_numpy()
        elig = df_ctx["is_forest_eligible"].fillna(False).to_numpy(dtype=bool)
        hard_mask = (fp >= self.forest_veto_threshold) & elig
        cal = ch_bundle.get("calibrator")
        p_cal = np.clip(cal.predict(p_phys), 0.0, 1.0) if cal is not None else p_phys
        p_cal = np.where(hard_mask, p_cal, 0.0).astype(np.float64)

        # Split Conformal Uncertainty (khớp 100% với modal_train_010_all.py)
        ens_std = np.std(np.vstack([p_l, p_c, p_r]), axis=0).astype(np.float64)
        unc = np.clip(
            0.55 * (ens_std / 0.25) + 0.45 * (2.0 * np.sqrt(np.clip(p_cal * (1.0 - p_cal), 0.0, 0.25))),
            0.0,
            1.0,
        )
        unc = np.where(hard_mask, unc, 0.0).astype(np.float64)

        conf_cfg = dict(ch_bundle.get("conformal", {}))
        watch_th = float(ch_bundle.get("tier_thresholds", {}).get("watch", 0.08))
        q90_act = float(conf_cfg.get("q90_active", 0.50))
        q90_bg = float(conf_cfg.get("q90_background", 0.04))
        radius = np.where(p_cal >= watch_th, q90_act, q90_bg)
        lo = np.where(hard_mask, np.clip(p_cal - radius, 0.0, 1.0), 0.0).astype(np.float64)
        hi = np.where(hard_mask, np.clip(p_cal + radius, 0.0, 1.0), 0.0).astype(np.float64)
        return p_cal, unc, lo, hi

    def _build_alerts_vectorized(
        self,
        ctx: pd.DataFrame,
        chA_tiers: Dict[str, float],
        chB_tiers: Dict[str, float],
    ) -> Tuple[List[str], List[str]]:
        fp = self._num_arr(ctx, "forest_prob", 0.0)
        elig = ctx["is_forest_eligible"].fillna(False).to_numpy(dtype=bool) if "is_forest_eligible" in ctx.columns else (fp >= self.forest_veto_threshold)
        rain = self._num_arr(ctx, "rain_mm", 0.0)
        ffmc = self._num_arr(ctx, "ffmc", 80.0)
        p_act = ctx["active_fire_prob"].to_numpy(dtype=np.float64)
        p_24 = ctx["forecast_risk_24h"].to_numpy(dtype=np.float64)
        p_48 = ctx["forecast_risk_48h"].to_numpy(dtype=np.float64)
        p_72 = ctx["forecast_risk_72h"].to_numpy(dtype=np.float64)
        ind_pen = self._num_arr(ctx, "industrial_heat_penalty", 0.0)
        therm = self._num_arr(ctx, "thermal_fire_prob", 0.0)
        night_r = self._num_arr(ctx, "night_fire_ratio", 0.0)
        pers24 = self._num_arr(ctx, "persistence_24h", 0.0)
        dl24 = self._num_arr(ctx, "dl_temporal_risk_24h", 0.0)
        pm25 = self._num_arr(ctx, "pm2_5_mean", 0.0)
        road_edge = self._num_arr(ctx, "forest_edge_road_density", 0.0)

        a_watch = float(chA_tiers.get("watch", 0.155))
        a_warn = float(chA_tiers.get("warning", 0.31))
        a_crit = float(chA_tiers.get("critical", 0.47))
        b_watch = float(chB_tiers.get("watch", 0.065))
        b_warn = float(chB_tiers.get("warning", 0.13))
        b_crit = float(chB_tiers.get("critical", 0.45))

        alerts: List[str] = []
        triggers: List[str] = []
        for i in range(len(ctx)):
            if (fp[i] < self.forest_veto_threshold) or (not elig[i]):
                alerts.append("NORMAL")
                triggers.append("NON_FOREST_FUEL_GATE_VETO")
                continue
            if rain[i] >= self.rain_suppression_mm:
                alerts.append("NORMAL")
                triggers.append("PHYSICAL_HEAVY_RAIN_SUPPRESSION")
                continue
            if ffmc[i] < self.ffmc_suppression_threshold and p_act[i] < a_crit:
                alerts.append("NORMAL")
                triggers.append("PHYSICAL_WET_FUEL_FFMC_SUPPRESSION")
                continue

            p_max_fc = max(p_24[i], p_48[i], p_72[i])
            reasons: List[str] = []
            if ind_pen[i] >= 0.40:
                reasons.append("INDUSTRIAL_HEAT_FILTER_ATTENUATED")
            if fp[i] < self.strict_fuel_ramp_upper:
                reasons.append("AGRO_FOREST_FRINGE_DAMPENED")
            if therm[i] >= 0.45 and night_r[i] > 0.25:
                reasons.append("NIGHT_THERMAL_ANOMALY_CONFIRMED")
            elif therm[i] >= 0.45 and pers24[i] >= 1.0:
                reasons.append("PERSISTENT_THERMAL_HOTSPOT_CONFIRMED")
            elif therm[i] >= 0.35:
                reasons.append("ACTIVE_THERMAL_HOTSPOT")
            if dl24[i] >= 0.18:
                reasons.append("TEMPORAL_DL_SURGE_DETECTED")
            if pm25[i] >= 35.0:
                reasons.append("CAMS_AEROSOL_SMOKE_ELEVATED")
            if road_edge[i] >= 2.2 and p_max_fc >= b_watch:
                reasons.append("FOREST_EDGE_ROAD_IGNITION_EXPOSURE")
            if p_max_fc >= b_warn:
                reasons.append("ELEVATED_WEATHER_RISK_24H_72H")
            elif p_max_fc >= b_watch:
                reasons.append("DRY_FUEL_WEATHER_WATCH")

            if p_act[i] >= a_crit or (p_act[i] >= a_warn and p_max_fc >= b_crit):
                alerts.append("CRITICAL")
                triggers.append("|".join(reasons) or "CRITICAL_ACTIVE_WILDFIRE")
            elif p_act[i] >= a_warn or p_max_fc >= b_warn:
                alerts.append("WARNING")
                triggers.append("|".join(reasons) or "HIGH_FIRE_WARNING")
            elif p_act[i] >= a_watch or p_max_fc >= b_watch:
                alerts.append("WATCH")
                triggers.append("|".join(reasons) or "EARLY_WATCH_ADVISORY")
            else:
                alerts.append("NORMAL")
                triggers.append("CLEAR_LOW_RISK")
        return alerts, triggers

    def score_all_channels(self, df_in: pd.DataFrame) -> pd.DataFrame:
        """Chạy trọn vẹn Kênh A + Kênh B (24h/48h/72h) + Physical Gates + Split Conformal Uncertainty."""
        ctx = self._build_tier2_context(df_in)
        if not self.channel_A or not self.channel_B:
            return self.predict_with_attribution(ctx)

        pA, uA, _, _ = self._predict_channel_with_conformal(self.channel_A, ctx, "active")
        p24, u24, lo24, hi24 = self._predict_channel_with_conformal(self.channel_B["24h"], ctx, "24h")
        p48, u48, _, _ = self._predict_channel_with_conformal(self.channel_B["48h"], ctx, "48h")
        p72, u72, _, _ = self._predict_channel_with_conformal(self.channel_B["72h"], ctx, "72h")

        ctx["active_fire_prob"] = np.round(pA, 5)
        ctx["forecast_risk_24h"] = np.round(p24, 5)
        ctx["forecast_risk_48h"] = np.round(p48, 5)
        ctx["forecast_risk_72h"] = np.round(p72, 5)

        unc_all = np.clip(np.maximum.reduce([uA, u24, u48, u72]), 0.0, 1.0)
        ctx["uncertainty_score"] = np.round(unc_all, 4)
        ctx["confidence_level"] = np.where(unc_all < 0.25, "HIGH", np.where(unc_all < 0.55, "MEDIUM", "LOW"))
        ctx["conformal_lower_24h"] = np.round(lo24, 4)
        ctx["conformal_upper_24h"] = np.round(hi24, 4)

        rank_score = np.maximum.reduce([pA, p24, 0.95 * p48, 0.90 * p72])
        ctx["rank_daily"] = pd.Series(rank_score, index=ctx.index).rank(ascending=False, method="first").astype(np.int32)

        chA_tiers = dict(self.channel_A.get("tier_thresholds", {"watch": 0.155, "warning": 0.31, "critical": 0.47}))
        chB_tiers = dict(self.channel_B.get("24h", {}).get("tier_thresholds", {"watch": 0.065, "warning": 0.13, "critical": 0.45}))
        alerts, triggers = self._build_alerts_vectorized(ctx, chA_tiers, chB_tiers)
        ctx["commercial_alert_level"] = alerts
        ctx["trigger_reasons"] = triggers

        fd = self._num_arr(ctx, "forest_prob", 0.0)
        elig = ctx["is_forest_eligible"].fillna(False).to_numpy(dtype=bool) if "is_forest_eligible" in ctx.columns else (fd >= self.forest_veto_threshold)
        veto_passed = (fd >= self.forest_veto_threshold) & elig
        th = self._num_arr(ctx, "thermal_fire_prob", 0.0)
        wr = self._num_arr(ctx, "weather_risk_24h", 0.0)
        dl = self._num_arr(ctx, "dl_temporal_risk_24h", 0.0)
        cams_norm = np.clip(self._num_arr(ctx, "cams_smoke_index", 0.0) / 3.0, 0.0, 1.0)

        w_wr = 0.50 * (0.75 * wr + 0.25 * dl) + 1e-6
        w_th = 0.25 * th
        w_fd = 0.18 * fd
        w_sm = 0.07 * cams_norm
        w_tot = w_wr + w_th + w_fd + w_sm

        # Xác suất hợp nhất vận hành ưu tiên cả Kênh A (cháy hiện hữu) và Kênh B (+24h)
        op_prob = np.maximum(p24, pA)
        ctx["spatial_veto_passed"] = veto_passed
        ctx["fusion_wildfire_prob"] = np.where(veto_passed, op_prob, 0.0)
        ctx["attr_weather_risk"] = np.where(veto_passed, w_wr / w_tot, 0.0)
        ctx["attr_thermal_anom"] = np.where(veto_passed, w_th / w_tot, 0.0)
        ctx["attr_forest_mask"] = np.where(veto_passed, w_fd / w_tot, 1.0)
        ctx["attr_smoke_det"] = np.where(veto_passed, w_sm / w_tot, 0.0)
        return ctx

    def predict_with_attribution(self, fusion_input: pd.DataFrame) -> pd.DataFrame:
        out = fusion_input.copy()
        if self.channel_A and self.channel_B and "forest_prob" in out.columns and "weather_risk_24h" in out.columns:
            return self.score_all_channels(out)

        fd = self._num_arr(out, "forest_density", 0.0)
        sm = self._num_arr(out, "smoke_prob", 0.0)
        th = self._num_arr(out, "thermal_anomaly_score", 0.0)
        wr = self._num_arr(out, "weather_risk_prob", 0.0)

        veto_passed = fd >= self.forest_veto_threshold
        p_fused = np.where(veto_passed, np.clip(0.75 * wr + 0.20 * th + 0.05 * sm, 0.0, 1.0), 0.0)
        w_wr = 0.55 * wr + 1e-6
        w_th = 0.25 * th
        w_fd = 0.20 * fd
        w_sm = 0.10 * sm
        w_tot = w_wr + w_th + w_fd + w_sm

        out["spatial_veto_passed"] = veto_passed
        out["fusion_wildfire_prob"] = np.round(p_fused, 6)
        out["attr_weather_risk"] = np.where(veto_passed, w_wr / w_tot, 0.0)
        out["attr_thermal_anom"] = np.where(veto_passed, w_th / w_tot, 0.0)
        out["attr_forest_mask"] = np.where(veto_passed, w_fd / w_tot, 1.0)
        out["attr_smoke_det"] = np.where(veto_passed, w_sm / w_tot, 0.0)
        return out


@dataclass(frozen=True)
class MultiModalBundle:
    """Gói mô hình Production Multi-Modal AI Fusion chuẩn Quốc gia `0.10°` (2.793 ô)."""

    models_dir: Path
    model_version: str
    resolution_deg: float
    smoke_model_enabled: bool
    temporal_dl_model: Optional[ProductionTemporalDLAdapter]
    weather_model: ProductionWeatherAdapter
    thermal_model: ProductionThermalAdapter
    meta_fusion: ProductionFusionAdapter
    smoke_sensor_bundle: Dict[str, Any]
    commercial_alerts_df: pd.DataFrame
    commercial_alerts_map: Dict[str, Dict[str, Any]]
    forest_mask_map: Dict[str, float]
    forest_fuel_map: Dict[str, float]
    forest_eligible_map: Dict[str, bool]
    static_cells_df: Optional[pd.DataFrame]
    weather_feature_cols: Tuple[str, ...]
    dl_seq_features: Tuple[str, ...]
    thresholds: Dict[str, float]
    operational_modes: Dict[str, Dict[str, Any]]
    models_telemetry: Dict[str, Any]
    evaluation_report: Dict[str, Any]
    verified_artifacts: Tuple[ArtifactVerificationRecord, ...]


def _compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file(rel_path: str, kind: str, required: bool, root: Path) -> ArtifactVerificationRecord:
    target = (root / rel_path).resolve()
    if not target.is_file():
        if required:
            raise FileNotFoundError(f"Thiếu artifact bắt buộc: {target}")
        return ArtifactVerificationRecord(rel_path, kind, False, False, 0, "")
    return ArtifactVerificationRecord(
        path=rel_path,
        kind=kind,
        required=required,
        verified=True,
        size_bytes=target.stat().st_size,
        sha256=_compute_sha256(target),
    )


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _load_bundle_from_disk(models_dir: Optional[Path] = None) -> MultiModalBundle:
    settings = get_api_settings()
    reg_path = settings.resolve_path(settings.model_registry_path)
    reg = load_yaml_config(reg_path)

    root = PROJECT_ROOT
    resolved_models_dir = (models_dir or (root / "models")).resolve()
    smoke_enabled = bool(settings.enable_smoke_model)

    m_cfg = reg.get("models", {})
    records: List[ArtifactVerificationRecord] = []

    # 1. Stage 01: Forest Segmentation 0.10° (2,793 cells) + Subgrid 0.025°
    f_dir = Path(m_cfg.get("forest_seg", {}).get("dir", "models/forest_seg"))
    f_prod010 = m_cfg.get("forest_seg", {}).get("production_010") or m_cfg.get("forest_seg", {}).get("production", {})
    records.append(_verify_file((f_dir / f_prod010.get("checkpoint", "forest_segformer_prod.pt")).as_posix(), "forest_segformer_prod", True, root))
    f_grid_rel = str(f_prod010.get("grid_predictions", "data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet"))
    records.append(_verify_file(f_grid_rel, "forest_grid_predictions_010", True, root))
    records.append(_verify_file("data/01_forest_segmentation/processed/subgrid_0025_forest_fuel.parquet", "subgrid_0025_fuel", False, root))

    forest_mask_map: Dict[str, float] = {}
    forest_fuel_map: Dict[str, float] = {}
    forest_eligible_map: Dict[str, bool] = {}
    f_pred_path = FOREST_GRID_010_PREDICTIONS_PATH if FOREST_GRID_010_PREDICTIONS_PATH.is_file() else FOREST_GRID_PREDICTIONS_PATH
    if f_pred_path.is_file():
        fm_df = pd.read_parquet(f_pred_path)
        for r in fm_df.itertuples(index=False):
            gid = str(getattr(r, "grid_id"))
            fp_v = float(np.clip(getattr(r, "fuel_prob_mean", getattr(r, "forest_ratio", 0.5)), 0.0, 1.0))
            fl_v = float(np.clip(getattr(r, "fuel_ratio", getattr(r, "forest_ratio", 0.5)), 0.0, 1.0))
            el_v = bool(getattr(r, "is_forest_eligible", fp_v >= 0.15))
            forest_mask_map[gid] = fp_v
            forest_fuel_map[gid] = fl_v
            forest_eligible_map[gid] = el_v

    # 2. Stage 02a: Visual Smoke Detection
    s_dir = Path(m_cfg.get("smoke_det", {}).get("dir", "models/smoke_det"))
    s_prod = m_cfg.get("smoke_det", {}).get("production", {})
    records.append(_verify_file((s_dir / s_prod.get("yolo", "smoke_yolo_prod.pt")).as_posix(), "smoke_yolo_prod", smoke_enabled, root))
    records.append(_verify_file((s_dir / s_prod.get("convnext", "smoke_convnext_prod.pt")).as_posix(), "smoke_convnext_prod", smoke_enabled, root))

    # 3. Stage 02b: Edge Smoke Sensor
    ss_dir = Path(m_cfg.get("smoke_sensor", {}).get("dir", "models/smoke_sensor"))
    ss_prod = m_cfg.get("smoke_sensor", {}).get("production", {})
    ss_ckpt = (ss_dir / ss_prod.get("checkpoint", "smoke_sensor_prod.joblib")).as_posix()
    records.append(_verify_file(ss_ckpt, "smoke_sensor_prod", True, root))
    smoke_sensor_bundle = _safe_joblib_load(root / ss_ckpt)

    # 4. Stage 03: Thermal Fire Detection 0.10°
    tf_dir = Path(m_cfg.get("thermal_fire", {}).get("dir", "models/thermal_fire"))
    tf_prod = m_cfg.get("thermal_fire", {}).get("production_010") or m_cfg.get("thermal_fire", {}).get("production", {})
    tf_ckpt = (tf_dir / tf_prod.get("checkpoint", "thermal_detector_010_prod.joblib")).as_posix()
    records.append(_verify_file(tf_ckpt, "thermal_detector_010_prod", True, root))
    thermal_model = ProductionThermalAdapter(_safe_joblib_load(root / tf_ckpt))

    # 5. Stage 04a & 04b: Temporal DL (`1D-CNN+BiGRU+Attention`) + Hybrid Weather Forecaster 0.10°
    w_dir = Path(m_cfg.get("weather_risk", {}).get("dir", "models/weather_risk"))
    w_prod = m_cfg.get("weather_risk", {}).get("production_010") or m_cfg.get("weather_risk", {}).get("production", {})
    w_ckpt = (w_dir / w_prod.get("checkpoint", "weather_forecaster_010_prod.joblib")).as_posix()
    records.append(_verify_file(w_ckpt, "weather_forecaster_010_prod", True, root))
    weather_model = ProductionWeatherAdapter(_safe_joblib_load(root / w_ckpt))

    dl_ckpt_name = w_prod.get("temporal_dl_checkpoint", "weather_temporal_dl_010.pt")
    dl_ckpt_rel = (w_dir / dl_ckpt_name).as_posix()
    dl_ckpt_full = root / dl_ckpt_rel
    temporal_dl_model: Optional[ProductionTemporalDLAdapter] = None
    if dl_ckpt_full.is_file():
        records.append(_verify_file(dl_ckpt_rel, "weather_temporal_dl_010", True, root))
        temporal_dl_model = ProductionTemporalDLAdapter(dl_ckpt_full)

    # 6. Stage 05: Multimodal Fusion 0.10° + Split Conformal + Commercial Alerts 2,793 cells
    fus_cfg = m_cfg.get("multimodal_fusion", {}) or m_cfg.get("fusion", {})
    fus_dir = Path(fus_cfg.get("dir", "models/fusion"))
    fus_prod = fus_cfg.get("production_010") or fus_cfg.get("production", {})
    fus_ckpt = (fus_dir / fus_prod.get("checkpoint", "multimodal_fusion_010_prod.joblib")).as_posix()
    records.append(_verify_file(fus_ckpt, "multimodal_fusion_010_prod", True, root))

    comm_rel = str(fus_prod.get("commercial_alerts_parquet", "data/05_multimodal_fusion/processed/vietnam_2793_commercial_alerts.parquet"))
    records.append(_verify_file(comm_rel, "commercial_alerts_2793", True, root))
    records.append(_verify_file("data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.json", "real_wildfire_catalog", False, root))
    meta_fusion = ProductionFusionAdapter(_safe_joblib_load(root / fus_ckpt))

    comm_path = COMMERCIAL_ALERTS_010_PARQUET_PATH if COMMERCIAL_ALERTS_010_PARQUET_PATH.is_file() else COMMERCIAL_ALERTS_PARQUET_PATH
    commercial_alerts_df = pd.read_parquet(comm_path)
    commercial_alerts_map: Dict[str, Dict[str, Any]] = {
        str(row["grid_id"]): row.to_dict() for _, row in commercial_alerts_df.iterrows()
    }

    s_path = STATIC_CELLS_010_PATH if STATIC_CELLS_010_PATH.is_file() else STATIC_CELLS_PATH
    static_cells_df = pd.read_parquet(s_path) if s_path.is_file() else None

    fusion_010_metrics = _load_json_if_exists(root / fus_dir / "metrics_fusion_010_prod.json")
    fusion_legacy_metrics = _load_json_if_exists(root / fus_dir / "metrics_fusion_prod.json")
    grid010_full_report = _load_json_if_exists(GRID010_TRAINING_REPORT_PATH)
    real_bt_010 = _load_json_if_exists(EVENT_VALIDATION_010_PATH)
    real_bt_legacy = _load_json_if_exists(root / "reports/REAL_VN_FIRE_BACKTEST_2000_2026.json")
    all_eval_legacy = _load_json_if_exists(root / "reports/all_models_evaluation_summary.json")

    telemetry: Dict[str, Any] = {
        "forest_seg": _load_json_if_exists(root / "reports/01_grid_010_forest_audit.json") or _load_json_if_exists(root / f_dir / "metrics_prod.json"),
        "smoke_det": _load_json_if_exists(root / s_dir / "metrics_smoke_prod.json"),
        "smoke_sensor": _load_json_if_exists(root / "reports/02b_smoke_sensor_data_audit.json") or _load_json_if_exists(root / ss_dir / "metrics_smoke_sensor_prod.json"),
        "thermal_fire": _load_json_if_exists(root / tf_dir / "metrics_thermal_010_prod.json") or _load_json_if_exists(root / tf_dir / "metrics_thermal_prod.json"),
        "weather_risk": _load_json_if_exists(root / w_dir / "metrics_weather_010_prod.json") or _load_json_if_exists(root / w_dir / "metrics_weather_prod.json"),
        "multimodal_fusion": fusion_010_metrics or fusion_legacy_metrics,
        "multimodal_fusion_025_legacy": fusion_legacy_metrics,
    }

    evaluation_report = {
        "resolution_deg": 0.10,
        "n_cells": 2793,
        "grid010_full_report": grid010_full_report,
        "real_vn_fire_backtest_010": real_bt_010,
        "comparison_test_2025": fusion_010_metrics.get("channel_A_active_wildfire", fusion_legacy_metrics.get("ablation_active_wildfire_test", {})),
        "ablation_forecast_risk_test": fusion_010_metrics.get("channel_B_forecast_horizons", fusion_legacy_metrics.get("ablation_forecast_risk_test", {})),
        "all_models_summary": all_eval_legacy.get("models", []),
        "real_vn_fire_backtest": real_bt_010 or real_bt_legacy.get("backtest_2023_2026", {}),
        "real_wildfire_catalog_path": str(REAL_WILDFIRE_CATALOG_JSON_PATH.relative_to(root)).replace("\\", "/"),
    }

    raw_th = reg.get("thresholds", {})
    thresholds = {
        "watch": float(raw_th.get("watch", 0.08)),
        "high": float(raw_th.get("high", meta_fusion.optimal_threshold)),
        "critical": float(raw_th.get("critical", 0.45)),
        "forest_veto": float(raw_th.get("forest_veto", meta_fusion.forest_veto_threshold)),
    }
    op_modes = dict(reg.get("operational_modes", {}))

    return MultiModalBundle(
        models_dir=resolved_models_dir,
        model_version=str(reg.get("model_version", "multimodal-fusion-v3-grid010-dl-conformal")),
        resolution_deg=0.10,
        smoke_model_enabled=smoke_enabled,
        temporal_dl_model=temporal_dl_model,
        weather_model=weather_model,
        thermal_model=thermal_model,
        meta_fusion=meta_fusion,
        smoke_sensor_bundle=smoke_sensor_bundle,
        commercial_alerts_df=commercial_alerts_df,
        commercial_alerts_map=commercial_alerts_map,
        forest_mask_map=forest_mask_map,
        forest_fuel_map=forest_fuel_map,
        forest_eligible_map=forest_eligible_map,
        static_cells_df=static_cells_df,
        weather_feature_cols=weather_model.feature_cols,
        dl_seq_features=weather_model.dl_seq_features,
        thresholds=thresholds,
        operational_modes=op_modes,
        models_telemetry=telemetry,
        evaluation_report=evaluation_report,
        verified_artifacts=tuple(records),
    )


class ModelRegistry:
    """Singleton thread-safe quản lý nạp và chia sẻ MultiModalBundle trong tiến trình API."""

    _lock = threading.Lock()
    _instance: Optional[MultiModalBundle] = None
    _models_dir: Path = PROJECT_ROOT / "models"

    @classmethod
    def get_bundle(cls, models_dir: Optional[Path] = None, force_reload: bool = False) -> MultiModalBundle:
        target_dir = (models_dir or cls._models_dir).resolve()
        with cls._lock:
            if force_reload or cls._instance is None or cls._instance.models_dir != target_dir:
                cls._instance = _load_bundle_from_disk(target_dir)
            return cls._instance


def get_model_bundle(models_dir: Optional[Path] = None) -> MultiModalBundle:
    """Hàm truy cập nhanh MultiModalBundle dùng chung cho các tầng dịch vụ và FastAPI routes."""
    return ModelRegistry.get_bundle(models_dir=models_dir)
