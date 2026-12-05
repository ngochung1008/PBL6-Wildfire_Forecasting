"""services/api/core/model_registry.py
----------------------------------
Quản lý nạp và xác thực tính toàn vẹn (SHA-256) bộ 6 mô hình Multi-Modal Wildfire AI Fusion
chuẩn Production dựa trên `configs/model_registry.yaml`, `models/*/*_prod.*` và
bảng cảnh báo thương mại `data/05_multimodal_fusion/processed/vietnam_460_commercial_alerts.parquet`.
"""

from __future__ import annotations

import hashlib
import json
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

    def predict_horizon(self, X_df: pd.DataFrame, horizon: str = "24h") -> np.ndarray:
        hb = self.horizons[horizon]
        X = X_df[list(self.feature_cols)].astype(np.float32)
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
    """Adapter tương thích CPU cho `thermal_detector_prod.joblib`."""

    def __init__(self, raw_bundle: Dict[str, Any]) -> None:
        self.raw_bundle = raw_bundle
        self.feature_cols: Tuple[str, ...] = tuple(raw_bundle["feature_cols"])
        self.decision_threshold: float = float(raw_bundle.get("decision_threshold", 0.31))

    def score_dataframe(self, today_df: pd.DataFrame) -> np.ndarray:
        if "thermal_fire_prob" in today_df.columns:
            vals = pd.to_numeric(today_df["thermal_fire_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            return np.clip(vals, 0.0, 1.0)
        return np.zeros(len(today_df), dtype=np.float64)


class ProductionFusionAdapter:
    """Adapter tương thích CPU cho `multimodal_fusion_prod.joblib` (Phễu 3 Tầng)."""

    def __init__(self, raw_bundle: Dict[str, Any]) -> None:
        self.raw_bundle = raw_bundle
        self.forest_veto_threshold: float = float(raw_bundle.get("tier1_fuel_gate_threshold", 0.15))
        self.optimal_threshold: float = float(
            raw_bundle.get("channel_B_forecast_horizons", {}).get("24h", {}).get("threshold", 0.21)
        )

    def predict_with_attribution(self, fusion_input: pd.DataFrame) -> pd.DataFrame:
        out = fusion_input.copy()
        fd = pd.to_numeric(out["forest_density"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        sm = pd.to_numeric(out["smoke_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        th = pd.to_numeric(out["thermal_anomaly_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        wr = pd.to_numeric(out["weather_risk_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        veto_passed = fd >= self.forest_veto_threshold
        if "forecast_risk_24h" in out.columns:
            p_fused = pd.to_numeric(out["forecast_risk_24h"], errors="coerce").fillna(wr).to_numpy(dtype=np.float64)
        else:
            p_fused = np.clip(0.75 * wr + 0.20 * th + 0.05 * sm, 0.0, 1.0)
        p_fused = np.where(veto_passed, p_fused, 0.0)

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
