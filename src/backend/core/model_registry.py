"""src/backend/core/model_registry.py
----------------------------------
Quản lý nạp và xác thực tính toàn vẹn (SHA-256) bộ mô hình từ `models/artifact_manifest.json`.

Luồng dữ liệu:
1. Đọc `models/artifact_manifest.json` (schema v3), kiểm tra phiên bản và đường dẫn.
2. Tính SHA-256 và `size_bytes` cho mọi artifact bắt buộc trước khi nạp.
3. Nạp `lightgbm_single_day.joblib`, `lightgbm_single_day_calibration.json` và `training_summary_all_single_day.json`.
4. Đối chiếu hợp đồng 51 đặc trưng (41 static + 10 dynamic), 20 cột log1p, vector chuẩn hóa và Platt calibration.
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

from src.core.config.settings import PROJECT_ROOT


@dataclass(frozen=True)
class ArtifactVerificationRecord:
    """Kết quả kiểm tra chữ ký SHA-256 và dung lượng của một tệp artifact."""

    path: str
    kind: str
    required: bool
    verified: bool
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ModelBundle:
    """Gói mô hình đã được xác thực SHA-256 và sẵn sàng phục vụ suy luận."""

    models_dir: Path
    manifest: Dict[str, Any]
    calibration: Dict[str, Any]
    training_summary: Dict[str, Any]
    models: Tuple[Any, ...]
    platt_a: float
    platt_b: float
    thresholds: Dict[str, Dict[str, Any]]
    spatial_thresholds: Dict[str, Dict[str, Any]]
    static_feature_cols: Tuple[str, ...]
    dynamic_feature_cols: Tuple[str, ...]
    lightgbm_feature_cols: Tuple[str, ...]
    dynamic_base_cols: Tuple[str, ...]
    seq_len: int
    log1p_cols: Tuple[str, ...]
    log1p_indices: Tuple[int, ...]
    impute_medians: np.ndarray
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    verified_artifacts: Tuple[ArtifactVerificationRecord, ...]


def _compute_sha256(file_path: Path) -> str:
    """Tính mã băm SHA-256 theo từng khối 1 MiB để tiết kiệm bộ nhớ."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_manifest_artifacts(
    models_dir: Path,
    manifest: Dict[str, Any],
) -> Tuple[ArtifactVerificationRecord, ...]:
    """Xác thực toàn bộ artifact trong manifest; ném lỗi ngay nếu artifact bắt buộc sai hash."""
    records: List[ArtifactVerificationRecord] = []
    for entry in manifest.get("artifacts", []):
        rel_path = str(entry["path"])
        required = bool(entry.get("required", True))
        expected_size = int(entry["size_bytes"])
        expected_hash = str(entry["sha256"]).lower()
        target_path = models_dir / rel_path

        if not target_path.is_file():
            if required:
                raise FileNotFoundError(f"Thiếu artifact bắt buộc trong models/: {target_path}")
            records.append(
                ArtifactVerificationRecord(rel_path, str(entry.get("kind", "")), False, False, 0, "")
            )
            continue

        actual_size = target_path.stat().st_size
        actual_hash = _compute_sha256(target_path)
        if actual_size != expected_size or actual_hash.lower() != expected_hash:
            if required:
                raise RuntimeError(
                    f"Artifact không khớp SHA-256 hoặc dung lượng ({rel_path}): "
                    f"size={actual_size}/{expected_size}, sha256={actual_hash}"
                )
            records.append(
                ArtifactVerificationRecord(rel_path, str(entry.get("kind", "")), False, False, actual_size, actual_hash)
            )
            continue

        records.append(
            ArtifactVerificationRecord(
                rel_path, str(entry.get("kind", "")), required, True, actual_size, actual_hash
            )
        )
    return tuple(records)


def _validate_feature_contract(
    manifest: Dict[str, Any],
    joblib_payload: Dict[str, Any],
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """Đảm bảo thứ tự 41 đặc trưng tĩnh, 10 động học, 51 LightGBM và 20 log1p khớp hoàn toàn."""
    prep = joblib_payload.get("preprocessing", {})
    m_feats = manifest.get("feature_names", {})

    static_cols = tuple(prep["static_feature_cols"])
    dynamic_cols = tuple(prep["dynamic_feature_cols"])
    lgbm_cols = tuple(prep["lightgbm_feature_cols"])
    log1p_cols = tuple(prep["log1p_cols"])

    if static_cols != tuple(m_feats.get("static_41", [])) or len(static_cols) != 41:
        raise ValueError("Hợp đồng 41 đặc trưng tĩnh giữa joblib và manifest không khớp.")
    if dynamic_cols != tuple(m_feats.get("dynamic_10", [])) or len(dynamic_cols) != 10:
        raise ValueError("Hợp đồng 10 đặc trưng động học giữa joblib và manifest không khớp.")
    if lgbm_cols != tuple(m_feats.get("lightgbm_51", [])) or len(lgbm_cols) != 51:
        raise ValueError("Hợp đồng 51 đặc trưng LightGBM giữa joblib và manifest không khớp.")
    if log1p_cols != tuple(manifest.get("log1p_cols", [])):
        raise ValueError("Danh sách log1p_cols giữa joblib và manifest không khớp.")
    if tuple(joblib_payload["feature_cols"]) != lgbm_cols:
        raise ValueError("Cột feature_cols trong LightGBM joblib lệch với preprocessing.")

    return static_cols, dynamic_cols, lgbm_cols, log1p_cols


def _load_bundle_from_disk(models_dir: Path) -> ModelBundle:
    """Đọc manifest, xác thực SHA-256 và dựng đối tượng ModelBundle hoàn chỉnh."""
    manifest_path = models_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp manifest mô hình: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("schema_version", 0)) != 3:
        raise ValueError(f"Chỉ hỗ trợ artifact_manifest schema_version=3, nhận được: {manifest.get('schema_version')}")

    verified_records = _verify_manifest_artifacts(models_dir, manifest)
    joblib_payload = joblib.load(models_dir / "lightgbm_single_day.joblib")
    calibration = json.loads((models_dir / "lightgbm_single_day_calibration.json").read_text(encoding="utf-8"))
    summary = json.loads((models_dir / "training_summary_all_single_day.json").read_text(encoding="utf-8"))

    static_cols, dynamic_cols, lgbm_cols, log1p_cols = _validate_feature_contract(manifest, joblib_payload)
    prep = joblib_payload["preprocessing"]
    train_stats = manifest["train_statistics"]

    impute_medians = np.asarray(prep["impute_medians"], dtype=np.float32)
    scaler_mean = np.asarray(prep["scaler_mean"], dtype=np.float32)
    scaler_std = np.asarray(prep["scaler_std"], dtype=np.float32)

    if not np.allclose(impute_medians, np.asarray(train_stats["impute_medians"], dtype=np.float32), atol=1e-5):
        raise ValueError("Vector impute_medians giữa joblib và manifest không đồng nhất.")
    if not np.allclose(scaler_mean, np.asarray(train_stats["mean"], dtype=np.float32), atol=1e-5):
        raise ValueError("Vector scaler_mean giữa joblib và manifest không đồng nhất.")
    if not np.allclose(scaler_std, np.asarray(train_stats["std"], dtype=np.float32), atol=1e-5):
        raise ValueError("Vector scaler_std giữa joblib và manifest không đồng nhất.")

    platt = joblib_payload.get("platt_calibration") or calibration["platt"]
    log1p_indices = tuple(static_cols.index(col) for col in log1p_cols)

    return ModelBundle(
        models_dir=models_dir,
        manifest=manifest,
        calibration=calibration,
        training_summary=summary,
        models=tuple(joblib_payload["models"]),
        platt_a=float(platt["a"]),
        platt_b=float(platt["b"]),
        thresholds=dict(calibration.get("thresholds") or joblib_payload["thresholds"]),
        spatial_thresholds=dict(calibration.get("spatial_thresholds", {})),
        static_feature_cols=static_cols,
        dynamic_feature_cols=dynamic_cols,
        lightgbm_feature_cols=lgbm_cols,
        dynamic_base_cols=tuple(prep["dynamic_base_cols"]),
        seq_len=int(prep.get("seq_len", 14)),
        log1p_cols=log1p_cols,
        log1p_indices=log1p_indices,
        impute_medians=impute_medians,
        scaler_mean=scaler_mean,
        scaler_std=np.where(scaler_std > 1e-6, scaler_std, 1.0).astype(np.float32),
        verified_artifacts=verified_records,
    )


class ModelRegistry:
    """Singleton thread-safe quản lý nạp và chia sẻ ModelBundle trong tiến trình API."""

    _lock = threading.Lock()
    _instance: Optional[ModelBundle] = None
    _models_dir: Path = PROJECT_ROOT / "models"

    @classmethod
    def get_bundle(cls, models_dir: Optional[Path] = None, force_reload: bool = False) -> ModelBundle:
        """Trả về gói mô hình đã xác thực; tự động nạp lười ở lần gọi đầu tiên."""
        target_dir = (models_dir or cls._models_dir).resolve()
        with cls._lock:
            if force_reload or cls._instance is None or cls._instance.models_dir != target_dir:
                cls._instance = _load_bundle_from_disk(target_dir)
            return cls._instance


def get_model_bundle(models_dir: Optional[Path] = None) -> ModelBundle:
    """Hàm truy cập nhanh ModelBundle dùng chung cho các tầng dịch vụ và FastAPI routes."""
    return ModelRegistry.get_bundle(models_dir=models_dir)

