"""services/api/core/model_registry.py
----------------------------------
Quản lý nạp và xác thực tính toàn vẹn (SHA-256) bộ 6 mô hình Multi-Modal Wildfire AI Fusion
chuẩn Production dựa trên `configs/model_registry.yaml`, `models/*/*_prod.*` và
bảng cảnh báo thương mại `data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.parquet`.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from ml_pipeline.core.config.settings import (
    COMMERCIAL_ALERTS_PARQUET_PATH,
    FOREST_GRID_PREDICTIONS_PATH,
    PROJECT_ROOT,
    REAL_WILDFIRE_CATALOG_JSON_PATH,
    STATIC_CELLS_PATH,
)
from services.api.core.config import get_api_settings, load_yaml_config


@dataclass(frozen=True)
class ArtifactVerificationRecord:
    """Kết quả kiểm tra SHA-256 và dung lượng của một tệp artifact."""

    path: str
    kind: str
    required: bool
    verified: bool
    size_bytes: int
    sha256: str


class ProductionWeatherAdapter:
    """Adapter tương thích CPU cho `weather_forecaster_prod.joblib` (24h/48h/72h)."""

    def __init__(self, raw_bundle: Dict[str, Any]) -> None:
        self.raw_bundle = raw_bundle
        self.feature_cols: Tuple[str, ...] = tuple(raw_bundle["feature_cols"])
        self.ecoregion_map: Dict[str, int] = dict(raw_bundle.get("ecoregion_map", {}))
        self.horizons: Dict[str, Any] = raw_bundle["horizons"]
        self.lgbm_model = self.horizons["24h"]["lgbm_model"]

    def _align_features(self, X_df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_cols if c not in X_df.columns]
        if not missing:
            return X_df[list(self.feature_cols)].astype(np.float32)
        out = X_df.copy()
        for col in missing:
            out[col] = np.float32(0.0)
        return out[list(self.feature_cols)].astype(np.float32)

    def predict_horizon(self, X_df: pd.DataFrame, horizon: str = "24h") -> np.ndarray:
        hb = self.horizons[horizon]
        X = self._align_features(X_df)
        if "cat_model" in hb and "ensemble_weights" in hb:
            ew = hb["ensemble_weights"]
            p_raw = (
                float(ew["lgbm"]) * hb["lgbm_model"].predict_proba(X)[:, 1]
                + float(ew["xgb"]) * hb["xgb_model"].predict_proba(X)[:, 1]
                + float(ew["catboost"]) * hb["cat_model"].predict_proba(X)[:, 1]
            )
        else:
            w = float(hb["lgbm_weight"])
            p_raw = (
                w * hb["lgbm_model"].predict_proba(X)[:, 1]
                + (1.0 - w) * hb["xgb_model"].predict_proba(X)[:, 1]
            )
        return np.clip(hb["calibrator"].predict(p_raw), 0.0, 1.0).astype(np.float64)

    def predict_proba(self, X_df: pd.DataFrame) -> np.ndarray:
        return self.predict_horizon(X_df, "24h")


class ProductionThermalAdapter:
    """Adapter chạy inference thật từ `thermal_detector_prod.joblib` (LGBM+XGB+CatBoost + Isotonic)."""

    def __init__(self, raw_bundle: Dict[str, Any]) -> None:
        self.raw_bundle = raw_bundle
        self.lgbm_model = raw_bundle.get("lgbm_model")
        self.xgb_model = raw_bundle.get("xgb_model")
        self.cat_model = raw_bundle.get("cat_model")
        self.ensemble_weights: Dict[str, float] = dict(
            raw_bundle.get("ensemble_weights", {"lgbm": 0.25, "xgb": 0.35, "catboost": 0.40})
        )
        self.lgbm_weight: float = float(raw_bundle.get("lgbm_weight", 0.5))
        self.calibrator = raw_bundle.get("calibrator")
        self.ecoregion_map: Dict[str, int] = dict(raw_bundle.get("ecoregion_map", {}))
        self.feature_cols: Tuple[str, ...] = tuple(raw_bundle["feature_cols"])
        self.decision_threshold: float = float(raw_bundle.get("decision_threshold", 0.35))

    def _build_thermal_matrix(self, active_df: pd.DataFrame) -> pd.DataFrame:
        work = active_df.copy()

        def _num(col: str, default: float = 0.0) -> pd.Series:
            if col in work.columns:
                return pd.to_numeric(work[col], errors="coerce").fillna(default).astype(np.float32)
            return pd.Series(default, index=work.index, dtype=np.float32)

        if "ecoregion_id" not in work.columns:
            eco_s = work["ecoregion"].astype(str) if "ecoregion" in work.columns else pd.Series("other", index=work.index)
            work["ecoregion_id"] = eco_s.map(self.ecoregion_map).fillna(-1).astype(np.float32)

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
        if "frp_mean" not in work.columns:
            frp_sum = _num("frp_sum", 0.0)
            frp_max = _num("frp_max", 0.0)
            work["frp_mean"] = np.where(frp_sum > 0, frp_sum / hs, frp_max).astype(np.float32)
        if "t4_mean" not in work.columns:
            work["t4_mean"] = _num("t4_max", 320.0)
        if "delta_t_mean" not in work.columns:
            work["delta_t_mean"] = _num("delta_t_max", 15.0)
        if "t5_mean" not in work.columns:
            work["t5_mean"] = (_num("t4_mean", 320.0) - _num("delta_t_mean", 15.0)).astype(np.float32)
        if "norm_thermal_ratio_max" not in work.columns:
            t4m = _num("t4_max", 320.0)
            dtm = _num("delta_t_max", 15.0)
            t5_est = t4m - dtm
            work["norm_thermal_ratio_max"] = (dtm / (t4m + t5_est + 1e-6)).astype(np.float32)
        if "viirs_ratio" not in work.columns:
            work["viirs_ratio"] = np.float32(0.85)
        if "conf_max" not in work.columns:
            work["conf_max"] = _num("conf_mean", 65.0)
        if "unique_acq_slots" not in work.columns:
            work["unique_acq_slots"] = np.where(_num("persistence_24h", 0.0) > 0, 2.0, 1.0).astype(np.float32)
        if "treecover2000_mean" not in work.columns:
            work["treecover2000_mean"] = (_num("forest_ratio", 0.5) * 100.0).astype(np.float32)
        if "fuel_prob_mean" not in work.columns:
            work["fuel_prob_mean"] = _num("forest_prob", _num("fuel_ratio", 0.5).mean())
        if "prev_1d_hotspots" not in work.columns:
            work["prev_1d_hotspots"] = _num("persistence_24h", 0.0)
        if "prev_2d_hotspots" not in work.columns:
            work["prev_2d_hotspots"] = (_num("persistence_72h", 0.0) >= 2).astype(np.float32)
        if "prev_3d_hotspots" not in work.columns:
            work["prev_3d_hotspots"] = (_num("persistence_72h", 0.0) >= 3).astype(np.float32)
        if "prev_7d_active_days" not in work.columns:
            work["prev_7d_active_days"] = np.clip(_num("fire_prev_30d", 0.0), 0.0, 7.0).astype(np.float32)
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
            if "thermal_fire_prob" in today_df.columns:
                vals = pd.to_numeric(today_df["thermal_fire_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                return np.clip(vals, 0.0, 1.0)
            return probs

        X_act = self._build_thermal_matrix(today_df.loc[active_mask])
        if self.cat_model is not None:
            w_l = float(self.ensemble_weights.get("lgbm", 0.25))
            w_x = float(self.ensemble_weights.get("xgb", 0.35))
            w_c = float(self.ensemble_weights.get("catboost", 0.40))
            p_raw = (
                w_l * self.lgbm_model.predict_proba(X_act)[:, 1]
                + w_x * self.xgb_model.predict_proba(X_act)[:, 1]
                + w_c * self.cat_model.predict_proba(X_act)[:, 1]
            )
        else:
            p_raw = (
                self.lgbm_weight * self.lgbm_model.predict_proba(X_act)[:, 1]
                + (1.0 - self.lgbm_weight) * self.xgb_model.predict_proba(X_act)[:, 1]
            )
        if self.calibrator is not None:
            p_cal = np.clip(self.calibrator.predict(p_raw), 0.0, 1.0)
        else:
            p_cal = np.clip(p_raw, 0.0, 1.0)
        probs[active_mask] = p_cal
        return probs


class ProductionFusionAdapter:
    """Adapter chạy inference thật từ `multimodal_fusion_prod.joblib` (Phễu 3 Tầng + Physical Gates)."""

    def __init__(self, raw_bundle: Dict[str, Any]) -> None:
        self.raw_bundle = raw_bundle
        self.forest_veto_threshold: float = float(raw_bundle.get("tier1_fuel_gate_threshold", 0.15))
        self.strict_fuel_ramp_upper: float = float(raw_bundle.get("strict_fuel_ramp_upper", 0.30))
        self.rain_suppression_mm: float = float(raw_bundle.get("rain_suppression_mm", 12.0))
        self.ffmc_suppression_threshold: float = float(raw_bundle.get("ffmc_suppression_threshold", 72.0))
        self.heat_penalty_map: Dict[str, float] = dict(raw_bundle.get("industrial_heat_penalty_map", {}))
        self.channel_A: Dict[str, Any] = dict(raw_bundle.get("channel_A_active_fire", {}))
        self.channel_B: Dict[str, Dict[str, Any]] = dict(raw_bundle.get("channel_B_forecast_horizons", {}))
        self.optimal_threshold: float = float(
            self.channel_B.get("24h", {}).get("threshold", 0.27)
        )

    def _build_tier2_context(self, df_in: pd.DataFrame) -> pd.DataFrame:
        df = df_in.copy()

        def _col(name: str, default: float = 0.0) -> np.ndarray:
            if name in df.columns:
                return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=np.float32)
            return np.full(len(df), default, dtype=np.float32)

        fp = _col("forest_prob", -1.0)
        if (fp < 0).any():
            fp_fb = _col("forest_density", _col("forest_ratio", 0.5).mean())
            fp = np.where(fp >= 0.0, fp, fp_fb).astype(np.float32)
            df["forest_prob"] = fp
        if "is_forest_eligible" in df.columns:
            elig = df["is_forest_eligible"].fillna(False).to_numpy(dtype=bool)
        else:
            elig = fp >= self.forest_veto_threshold
            df["is_forest_eligible"] = elig

        gate = np.where(
            (fp < self.forest_veto_threshold) | (~elig),
            0.0,
            np.where(
                fp < self.strict_fuel_ramp_upper,
                0.25 + 0.75 * ((fp - self.forest_veto_threshold) / max(1e-6, self.strict_fuel_ramp_upper - self.forest_veto_threshold)),
                1.0,
            ),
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
        aod = _col("aod_550nm", 0.25)
        w24 = _col("weather_risk_24h", 0.0)
        w48 = _col("weather_risk_48h", w24.mean() if len(w24) else 0.0)
        w72 = _col("weather_risk_72h", w48.mean() if len(w48) else 0.0)

        df["thermal_x_gate"] = (therm * gate).astype(np.float32)
        df["thermal_x_fwi"] = (therm * np.tanh(fwi_v / 8.0)).astype(np.float32)
        df["thermal_x_vpd"] = (therm * np.tanh(vpd_kpa / 2.5)).astype(np.float32)
        df["thermal_clean_score"] = (therm * gate * (1.0 - 0.60 * ind_pen)).astype(np.float32)
        df["weather24_x_gate"] = (w24 * gate).astype(np.float32)
        df["weather48_x_gate"] = (w48 * gate).astype(np.float32)
        df["weather72_x_gate"] = (w72 * gate).astype(np.float32)
        df["weather24_x_vpd"] = (w24 * vpd_kpa).astype(np.float32)
        df["aerosol_x_thermal"] = (aod * therm).astype(np.float32)
        return df

    def _apply_physical_post_processing(self, probs: np.ndarray, df_ctx: pd.DataFrame, channel_type: str) -> np.ndarray:
        p = np.clip(probs.astype(np.float64), 0.0, 1.0)
        fp = pd.to_numeric(df_ctx["forest_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        elig = df_ctx["is_forest_eligible"].fillna(False).to_numpy(dtype=bool)
        rain = pd.to_numeric(df_ctx.get("rain_mm", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        ffmc = pd.to_numeric(df_ctx.get("ffmc", 80.0), errors="coerce").fillna(80.0).to_numpy(dtype=np.float64)
        ind_pen = pd.to_numeric(df_ctx.get("industrial_heat_penalty", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        fuel_mult = np.where(
            (fp < self.forest_veto_threshold) | (~elig),
            0.0,
            np.where(fp < self.strict_fuel_ramp_upper, 0.25 + 0.75 * ((fp - self.forest_veto_threshold) / max(1e-6, self.strict_fuel_ramp_upper - self.forest_veto_threshold)), 1.0),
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

    def _predict_channel(self, ch_bundle: Dict[str, Any], df_ctx: pd.DataFrame, channel_type: str) -> np.ndarray:
        feat_cols = list(ch_bundle["feature_cols"])
        X = pd.DataFrame(index=df_ctx.index)
        for col in feat_cols:
            if col in df_ctx.columns:
                X[col] = pd.to_numeric(df_ctx[col], errors="coerce").fillna(0.0).astype(np.float32)
            else:
                X[col] = np.float32(0.0)

        X_s = ch_bundle["scaler"].transform(X)
        ew = ch_bundle["ensemble_weights"]
        p_raw = (
            float(ew["lgbm"]) * ch_bundle["lgbm_meta"].predict_proba(X)[:, 1]
            + float(ew["catboost"]) * ch_bundle["cat_meta"].predict_proba(X)[:, 1]
            + float(ew["lr"]) * ch_bundle["lr_meta"].predict_proba(X_s)[:, 1]
        )
        p_phys = self._apply_physical_post_processing(p_raw, df_ctx, channel_type=channel_type)
        fp = pd.to_numeric(df_ctx["forest_prob"], errors="coerce").fillna(0.0).to_numpy()
        elig = df_ctx["is_forest_eligible"].fillna(False).to_numpy(dtype=bool)
        hard_mask = (fp >= self.forest_veto_threshold) & elig
        cal = ch_bundle["calibrator"]
        p_cal = np.clip(cal.predict(p_phys), 0.0, 1.0) if cal is not None else p_phys
        return np.where(hard_mask, p_cal, 0.0).astype(np.float64)

    def _decide_commercial_alert(
        self,
        row: pd.Series,
        chA_tiers: Dict[str, float],
        chB_tiers: Dict[str, float],
    ) -> Tuple[str, str]:
        fp = float(row.get("forest_prob", 0.0) or 0.0)
        elig = bool(row.get("is_forest_eligible", fp >= self.forest_veto_threshold))
        if (fp < self.forest_veto_threshold) or (not elig):
            return "NORMAL", "NON_FOREST_FUEL_GATE_VETO"
        if float(row.get("rain_mm", 0.0) or 0.0) >= self.rain_suppression_mm:
            return "NORMAL", "PHYSICAL_HEAVY_RAIN_SUPPRESSION"
        p_act = float(row["active_fire_prob"])
        if float(row.get("ffmc", 80.0) or 80.0) < self.ffmc_suppression_threshold and p_act < chA_tiers.get("critical", 0.45):
            return "NORMAL", "PHYSICAL_WET_FUEL_FFMC_SUPPRESSION"

        p_24 = float(row["forecast_risk_24h"])
        p_48 = float(row["forecast_risk_48h"])
        p_72 = float(row["forecast_risk_72h"])
        p_max_fc = max(p_24, p_48, p_72)
        ind_pen = float(row.get("industrial_heat_penalty", 0.0) or 0.0)
        therm = float(row.get("thermal_fire_prob", 0.0) or 0.0)
        is_night = int(row.get("is_night", 0) or 0)
        pers24 = float(row.get("persistence_24h", 0.0) or 0.0)

        reasons: List[str] = []
        if ind_pen >= 0.40:
            reasons.append("INDUSTRIAL_HEAT_FILTER_ATTENUATED")
        if fp < self.strict_fuel_ramp_upper:
            reasons.append("AGRO_FOREST_FRINGE_DAMPENED")
        if therm >= 0.45 and is_night == 1:
            reasons.append("NIGHT_THERMAL_ANOMALY_CONFIRMED")
        elif therm >= 0.45 and pers24 >= 1:
            reasons.append("PERSISTENT_THERMAL_HOTSPOT_CONFIRMED")
        elif therm >= 0.38:
            reasons.append("ACTIVE_THERMAL_HOTSPOT")
        if p_max_fc >= chB_tiers.get("warning", 0.27):
            reasons.append("ELEVATED_WEATHER_RISK_24H_72H")
        elif p_max_fc >= chB_tiers.get("watch", 0.135):
            reasons.append("DRY_FUEL_WEATHER_WATCH")

        if p_act >= chA_tiers.get("critical", 0.45) or (
            p_act >= chA_tiers.get("warning", 0.29) and p_max_fc >= chB_tiers.get("critical", 0.4455)
        ):
            return "CRITICAL", "|".join(reasons) or "CRITICAL_ACTIVE_WILDFIRE"
        if p_act >= chA_tiers.get("warning", 0.29) or p_max_fc >= chB_tiers.get("warning", 0.27):
            return "WARNING", "|".join(reasons) or "HIGH_FIRE_WARNING"
        if p_act >= chA_tiers.get("watch", 0.14) or p_max_fc >= chB_tiers.get("watch", 0.135):
            return "WATCH", "|".join(reasons) or "EARLY_WATCH_ADVISORY"
        return "NORMAL", "CLEAR_LOW_RISK"

    def score_all_channels(self, df_in: pd.DataFrame) -> pd.DataFrame:
        """Chạy đầy đủ Kênh A + Kênh B (24h/48h/72h) từ `multimodal_fusion_prod.joblib` + 3 Physical Gates."""
        ctx = self._build_tier2_context(df_in)
        if not self.channel_A or not self.channel_B:
            return self.predict_with_attribution(ctx)

        ctx["active_fire_prob"] = np.round(self._predict_channel(self.channel_A, ctx, "active"), 5)
        ctx["forecast_risk_24h"] = np.round(self._predict_channel(self.channel_B["24h"], ctx, "24h"), 5)
        ctx["forecast_risk_48h"] = np.round(self._predict_channel(self.channel_B["48h"], ctx, "48h"), 5)
        ctx["forecast_risk_72h"] = np.round(self._predict_channel(self.channel_B["72h"], ctx, "72h"), 5)

        rank_score = np.maximum.reduce(
            [
                ctx["active_fire_prob"].to_numpy(),
                ctx["forecast_risk_24h"].to_numpy(),
                0.95 * ctx["forecast_risk_48h"].to_numpy(),
                0.90 * ctx["forecast_risk_72h"].to_numpy(),
            ]
        )
        ctx["rank_daily"] = pd.Series(rank_score, index=ctx.index).rank(ascending=False, method="first").astype(np.int32)

        chA_tiers = dict(self.channel_A.get("tier_thresholds", {"watch": 0.14, "warning": 0.29, "critical": 0.45}))
        chB_tiers = dict(self.channel_B.get("24h", {}).get("tier_thresholds", {"watch": 0.135, "warning": 0.27, "critical": 0.4455}))
        decisions = [self._decide_commercial_alert(row, chA_tiers, chB_tiers) for _, row in ctx.iterrows()]
        ctx["commercial_alert_level"] = [d[0] for d in decisions]
        ctx["trigger_reasons"] = [d[1] for d in decisions]

        fd = pd.to_numeric(ctx["forest_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        elig = ctx["is_forest_eligible"].fillna(False).to_numpy(dtype=bool)
        veto_passed = (fd >= self.forest_veto_threshold) & elig
        th = pd.to_numeric(ctx.get("thermal_fire_prob", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        wr = pd.to_numeric(ctx.get("weather_risk_24h", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        sm = pd.to_numeric(ctx.get("smoke_sensor_prob", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        w_wr = 0.55 * wr + 1e-6
        w_th = 0.25 * th
        w_fd = 0.20 * fd
        w_sm = 0.10 * sm
        w_tot = w_wr + w_th + w_fd + w_sm

        ctx["spatial_veto_passed"] = veto_passed
        ctx["fusion_wildfire_prob"] = np.where(veto_passed, ctx["forecast_risk_24h"].to_numpy(dtype=np.float64), 0.0)
        ctx["attr_weather_risk"] = np.where(veto_passed, w_wr / w_tot, 0.0)
        ctx["attr_thermal_anom"] = np.where(veto_passed, w_th / w_tot, 0.0)
        ctx["attr_forest_mask"] = np.where(veto_passed, w_fd / w_tot, 1.0)
        ctx["attr_smoke_det"] = np.where(veto_passed, w_sm / w_tot, 0.0)
        return ctx

    def predict_with_attribution(self, fusion_input: pd.DataFrame) -> pd.DataFrame:
        out = fusion_input.copy()
        if self.channel_A and self.channel_B and "forest_prob" in out.columns and "weather_risk_24h" in out.columns:
            return self.score_all_channels(out)

        fd = pd.to_numeric(out.get("forest_density", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        sm = pd.to_numeric(out.get("smoke_prob", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        th = pd.to_numeric(out.get("thermal_anomaly_score", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        wr = pd.to_numeric(out.get("weather_risk_prob", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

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
    """Gói 6 mô hình Production Multi-Modal AI Fusion sẵn sàng phục vụ suy luận."""

    models_dir: Path
    model_version: str
    smoke_model_enabled: bool
    weather_model: ProductionWeatherAdapter
    thermal_model: ProductionThermalAdapter
    meta_fusion: ProductionFusionAdapter
    smoke_sensor_bundle: Dict[str, Any]
    commercial_alerts_df: pd.DataFrame
    commercial_alerts_map: Dict[str, Dict[str, Any]]
    forest_mask_map: Dict[str, float]
    forest_fuel_map: Dict[str, float]
    static_cells_df: Optional[pd.DataFrame]
    weather_feature_cols: Tuple[str, ...]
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

    # 1. Stage 01: Forest Segmentation Production
    f_dir = Path(m_cfg.get("forest_seg", {}).get("dir", "models/forest_seg"))
    f_prod = m_cfg.get("forest_seg", {}).get("production", {})
    records.append(_verify_file((f_dir / f_prod.get("checkpoint", "forest_segformer_prod.pt")).as_posix(), "forest_segformer_prod", True, root))
    records.append(_verify_file("data/01_forest_segmentation/processed/forest_model_predictions_grid.parquet", "forest_grid_predictions", True, root))

    forest_mask_map: Dict[str, float] = {}
    forest_fuel_map: Dict[str, float] = {}
    if FOREST_GRID_PREDICTIONS_PATH.is_file():
        fm_df = pd.read_parquet(FOREST_GRID_PREDICTIONS_PATH)
        for _, r in fm_df.iterrows():
            gid = str(r["grid_id"])
            forest_mask_map[gid] = float(np.clip(r.get("fuel_prob_mean", r.get("forest_ratio", 0.5)), 0.0, 1.0))
            forest_fuel_map[gid] = float(np.clip(r.get("fuel_ratio", r.get("forest_ratio", 0.5)), 0.0, 1.0))

    # 2. Stage 02a: Visual Smoke Detection Production
    s_dir = Path(m_cfg.get("smoke_det", {}).get("dir", "models/smoke_det"))
    s_prod = m_cfg.get("smoke_det", {}).get("production", {})
    records.append(_verify_file((s_dir / s_prod.get("yolo", "smoke_yolo_prod.pt")).as_posix(), "smoke_yolo_prod", smoke_enabled, root))
    records.append(_verify_file((s_dir / s_prod.get("convnext", "smoke_convnext_prod.pt")).as_posix(), "smoke_convnext_prod", smoke_enabled, root))

    # 3. Stage 02b: Smoke Sensor & Aerosol Production
    ss_dir = Path(m_cfg.get("smoke_sensor", {}).get("dir", "models/smoke_sensor"))
    ss_prod = m_cfg.get("smoke_sensor", {}).get("production", {})
    ss_ckpt = (ss_dir / ss_prod.get("checkpoint", "smoke_sensor_prod.joblib")).as_posix()
    records.append(_verify_file(ss_ckpt, "smoke_sensor_prod", True, root))
    smoke_sensor_bundle = joblib.load(root / ss_ckpt)

    # 4. Stage 03: Thermal Fire Detection Production
    tf_dir = Path(m_cfg.get("thermal_fire", {}).get("dir", "models/thermal_fire"))
    tf_prod = m_cfg.get("thermal_fire", {}).get("production", {})
    tf_ckpt = (tf_dir / tf_prod.get("checkpoint", "thermal_detector_prod.joblib")).as_posix()
    records.append(_verify_file(tf_ckpt, "thermal_detector_prod", True, root))
    thermal_model = ProductionThermalAdapter(joblib.load(root / tf_ckpt))

    # 5. Stage 04: Weather Risk Forecasting Production
    w_dir = Path(m_cfg.get("weather_risk", {}).get("dir", "models/weather_risk"))
    w_prod = m_cfg.get("weather_risk", {}).get("production", {})
    w_ckpt = (w_dir / w_prod.get("checkpoint", "weather_forecaster_prod.joblib")).as_posix()
    records.append(_verify_file(w_ckpt, "weather_forecaster_prod", True, root))
    weather_model = ProductionWeatherAdapter(joblib.load(root / w_ckpt))

    # 6. Stage 05: Multimodal Fusion Production & Commercial Alerts
    fus_dir = Path(m_cfg.get("fusion", {}).get("dir", "models/fusion"))
    fus_prod = m_cfg.get("fusion", {}).get("production", {})
    fus_ckpt = (fus_dir / fus_prod.get("checkpoint", "multimodal_fusion_prod.joblib")).as_posix()
    records.append(_verify_file(fus_ckpt, "multimodal_fusion_prod", True, root))
    records.append(_verify_file("data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.parquet", "commercial_alerts_460", True, root))
    records.append(_verify_file("data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.json", "real_wildfire_catalog", False, root))
    meta_fusion = ProductionFusionAdapter(joblib.load(root / fus_ckpt))

    commercial_alerts_df = pd.read_parquet(COMMERCIAL_ALERTS_PARQUET_PATH)
    commercial_alerts_map: Dict[str, Dict[str, Any]] = {
        str(row["grid_id"]): row.to_dict() for _, row in commercial_alerts_df.iterrows()
    }

    static_cells_df = pd.read_parquet(STATIC_CELLS_PATH) if STATIC_CELLS_PATH.is_file() else None

    fusion_metrics = _load_json_if_exists(root / fus_dir / "metrics_fusion_prod.json")
    telemetry: Dict[str, Any] = {
        "forest_seg": _load_json_if_exists(root / f_dir / "metrics_prod.json"),
        "smoke_det": _load_json_if_exists(root / s_dir / "metrics_smoke_prod.json"),
        "smoke_sensor": _load_json_if_exists(root / ss_dir / "metrics_smoke_sensor_prod.json"),
        "thermal_fire": _load_json_if_exists(root / tf_dir / "metrics_thermal_prod.json"),
        "weather_risk": _load_json_if_exists(root / w_dir / "metrics_weather_prod.json"),
        "multimodal_fusion": fusion_metrics,
    }

    all_eval = _load_json_if_exists(root / "reports/all_models_evaluation_summary.json")
    real_bt = _load_json_if_exists(root / "reports/REAL_VN_FIRE_BACKTEST_2000_2026.json")
    evaluation_report = {
        "comparison_test_2025": fusion_metrics.get("ablation_active_wildfire_test", {}),
        "ablation_forecast_risk_test": fusion_metrics.get("ablation_forecast_risk_test", {}),
        "all_models_summary": all_eval.get("models", []),
        "real_vn_fire_backtest": real_bt.get("backtest_2023_2026", {}),
        "real_wildfire_catalog_path": str(REAL_WILDFIRE_CATALOG_JSON_PATH.relative_to(root)).replace("\\", "/"),
    }

    raw_th = reg.get("thresholds", {})
    thresholds = {
        "watch": float(raw_th.get("watch", 0.08)),
        "high": float(raw_th.get("high", 0.21)),
        "critical": float(raw_th.get("critical", 0.45)),
        "forest_veto": float(raw_th.get("forest_veto", meta_fusion.forest_veto_threshold)),
    }
    op_modes = dict(reg.get("operational_modes", {}))

    return MultiModalBundle(
        models_dir=resolved_models_dir,
        model_version=str(reg.get("model_version", "multimodal-fusion-v1")),
        smoke_model_enabled=smoke_enabled,
        weather_model=weather_model,
        thermal_model=thermal_model,
        meta_fusion=meta_fusion,
        smoke_sensor_bundle=smoke_sensor_bundle,
        commercial_alerts_df=commercial_alerts_df,
        commercial_alerts_map=commercial_alerts_map,
        forest_mask_map=forest_mask_map,
        forest_fuel_map=forest_fuel_map,
        static_cells_df=static_cells_df,
        weather_feature_cols=weather_model.feature_cols,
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
